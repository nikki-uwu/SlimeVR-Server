package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

enum class Topology {
	T6,
	T7,
	T9,
}

enum class BoneTier {
	CHEST,
	WAIST,
	HIP,
	THIGH,
	SHIN,
	UPPER_ARM,
}

data class SwapCandidate(
	val roleA: Int,
	val roleB: Int,
	val label: String,
	val gapScore: Double,
	val reason: String,
)

data class AutoIdResult(
	val ok: Boolean,
	val topology: Topology,
	val predictedRoles: IntArray,
	val boneTiers: Array<BoneTier>,
	val lrConfident: Boolean,
	val armLrConfident: Boolean,
	val snrLr: Double,
	val wSignedCm: Double,
	val snrUa: Double,
	val wUaCm: Double,
	val treeScore: Double,
	val promptMessage: String?,
	val swapCandidates: List<SwapCandidate>,
)

data class SwapAlert(
	val candidates: List<SwapCandidate>,
	val primary: SwapCandidate,
	val message: String,
	val timestampS: Double,
	val snrLr: Double,
	val wSignedCm: Double,
	val snrUa: Double,
	val wUaCm: Double,
	val treeGapScore: Double,
)

/**
 * Pure-physics SO(3)- and world-yaw-invariant blind tracker role identification and
 * swap verification across 6T, 7T, and 9T (with or without controllers) topologies.
 */
class BlindTrackerAutoId {

	private class PairFit(
		val ok: Boolean,
		val rms: Double,
		val normRes: Double,
		val uiX: Double,
		val uiY: Double,
		val uiZ: Double,
		val ujX: Double,
		val ujY: Double,
		val ujZ: Double,
		val uSum: Double,
		val th: Double,
	)

	private class HmdFit(
		val ok: Boolean,
		val rms: Double,
		val normRes: Double,
		val uHmdX: Double,
		val uHmdY: Double,
		val uHmdZ: Double,
		val th: Double,
	)

	private class HandFit(
		val ok: Boolean,
		val stdCm: Double,
		val excCm: Double,
	)

	private class LrLockEval(
		val wSignedCm: Double,
		val sUDotCm: Double,
		val snrLr: Double,
		val scoreBIsRight: Double,
	)

	private class UaLockEval(
		val wUaCm: Double,
		val snrUa: Double,
	)

	internal class SwapEvalResult(
		val autoId: AutoIdResult,
		val bestTreeGap: Double,
		val bestNormResDrop: Double,
		val assignedTreeScore: Double = Double.NaN,
	)

	companion object {
		private const val SVF_FC_HZ = 4.2
		private const val GAP_RESET_S = 0.15
		private const val EDGE_TRIM_S = 0.40
		private const val TARGET_SAMPLE_DT_S = 0.025
		private const val MAX_SUBSAMPLED_FRAMES = 6_000
		private const val MIN_FIT_SAMPLES = 25
		private const val MAX_PAIR_FIT_SAMPLES = 700
		private const val MIN_HAND_FIT_SAMPLES = 30
		private const val MAX_HAND_FIT_SAMPLES = 300
		private const val N_YAW_GRID = 18
		private const val PROMPT_LOW_TURN = "Take 2 steps or turn slightly"

		private const val SNR_LR_CONFIDENT = 15.0
		private const val SWAP_W_SIGNED_MIN_CM = 8.0
		private const val SWAP_SNR_UA_MIN = 20.0
		private const val SWAP_W_UA_MIN_CM = 12.0
		private const val SWAP_TREE_GAP_MIN = 0.45
		private const val SWAP_NORM_RES_DROP_MIN = 0.15
		private const val SWAP_HIP_WAIST_GAP_MIN = 0.35
		private const val SWAP_STRONG_TREE_GAP_MIN = 1.50
		private const val SWAP_STRONG_NORM_RES_DROP_MIN = 0.08
		private const val SWAP_TURN_TREE_GAP_FLOOR = -0.35
		private const val SWAP_ARM_HAND_NORM_DROP_MIN = 0.08
		private const val HMD_UPRIGHT_Y_MIN = 0.45

		private val SLOTS_6T = intArrayOf(
			IkDefaults.IMU_HIP,
			IkDefaults.IMU_CHEST,
			IkDefaults.IMU_L_THIGH,
			IkDefaults.IMU_R_THIGH,
			IkDefaults.IMU_L_SHIN,
			IkDefaults.IMU_R_SHIN,
		)
		private val SLOTS_7T = intArrayOf(
			IkDefaults.IMU_HIP,
			IkDefaults.IMU_WAIST,
			IkDefaults.IMU_CHEST,
			IkDefaults.IMU_L_THIGH,
			IkDefaults.IMU_R_THIGH,
			IkDefaults.IMU_L_SHIN,
			IkDefaults.IMU_R_SHIN,
		)
		private val SLOTS_9T = intArrayOf(
			IkDefaults.IMU_HIP,
			IkDefaults.IMU_WAIST,
			IkDefaults.IMU_CHEST,
			IkDefaults.IMU_L_THIGH,
			IkDefaults.IMU_R_THIGH,
			IkDefaults.IMU_L_SHIN,
			IkDefaults.IMU_R_SHIN,
			IkDefaults.IMU_L_UA,
			IkDefaults.IMU_R_UA,
		)

		private val DFS_ORDER_ALL = intArrayOf(
			IkDefaults.IMU_CHEST,
			IkDefaults.IMU_WAIST,
			IkDefaults.IMU_HIP,
			IkDefaults.IMU_L_THIGH,
			IkDefaults.IMU_R_THIGH,
			IkDefaults.IMU_L_SHIN,
			IkDefaults.IMU_R_SHIN,
			IkDefaults.IMU_L_UA,
			IkDefaults.IMU_R_UA,
		)

		private val TH_GRID = DoubleArray(N_YAW_GRID) { i ->
			-PI + i * (2.0 * PI / N_YAW_GRID)
		}
		private val COS_GRID = DoubleArray(N_YAW_GRID) { i -> cos(TH_GRID[i]) }
		private val SIN_GRID = DoubleArray(N_YAW_GRID) { i -> sin(TH_GRID[i]) }
		private val HAND_DIAG_REG = doubleArrayOf(15.0, 15.0, 15.0, 3.0, 3.0, 3.0, 1.0)

		fun roleToBoneTier(role: Int): BoneTier = when (role) {
			IkDefaults.IMU_HIP -> BoneTier.HIP
			IkDefaults.IMU_WAIST -> BoneTier.WAIST
			IkDefaults.IMU_CHEST -> BoneTier.CHEST
			IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH -> BoneTier.THIGH
			IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN -> BoneTier.SHIN
			IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA -> BoneTier.UPPER_ARM
			else -> throw IllegalArgumentException("Invalid role index: $role")
		}

		fun roleLabel(role: Int): String = when (role) {
			IkDefaults.IMU_HIP -> "HIP"
			IkDefaults.IMU_WAIST -> "WAIST"
			IkDefaults.IMU_CHEST -> "CHEST"
			IkDefaults.IMU_L_THIGH -> "L_TH"
			IkDefaults.IMU_R_THIGH -> "R_TH"
			IkDefaults.IMU_L_SHIN -> "L_SH"
			IkDefaults.IMU_R_SHIN -> "R_SH"
			IkDefaults.IMU_L_UA -> "L_UA"
			IkDefaults.IMU_R_UA -> "R_UA"
			else -> "ROLE_$role"
		}

		fun slotsForTopology(topology: Topology): IntArray = when (topology) {
			Topology.T6 -> SLOTS_6T.copyOf()
			Topology.T7 -> SLOTS_7T.copyOf()
			Topology.T9 -> SLOTS_9T.copyOf()
		}

		@JvmStatic
		fun isLeftSlot(slot: Int): Boolean = slot == IkDefaults.IMU_L_THIGH ||
			slot == IkDefaults.IMU_L_SHIN ||
			slot == IkDefaults.IMU_L_UA ||
			slot == UnifiedCalibrationSolver.SLOT_L_FOOT

		@JvmStatic
		fun isRightSlot(slot: Int): Boolean = slot == IkDefaults.IMU_R_THIGH ||
			slot == IkDefaults.IMU_R_SHIN ||
			slot == IkDefaults.IMU_R_UA ||
			slot == UnifiedCalibrationSolver.SLOT_R_FOOT

		@JvmStatic
		fun hasLrMirrorSwap(candidates: List<SwapCandidate>): Boolean {
			for (i in 0 until candidates.size) {
				val c = candidates[i]
				val aL = isLeftSlot(c.roleA)
				val aR = isRightSlot(c.roleA)
				val bL = isLeftSlot(c.roleB)
				val bR = isRightSlot(c.roleB)
				if ((aL && bR) || (aR && bL)) return true
			}
			return false
		}

		@JvmStatic
		@JvmOverloads
		fun defaultApplySwapsForCandidates(
			candidates: List<SwapCandidate>,
			snrLr: Double,
			hasUnassigned: Boolean = false,
		): Boolean {
			if (hasUnassigned) return snrLr >= SNR_LR_CONFIDENT
			if (candidates.isEmpty()) return false
			return (snrLr >= SNR_LR_CONFIDENT) || !hasLrMirrorSwap(candidates)
		}

		/**
		 * Reusable evaluation scratch workspace owned by [LiveSwapMonitor] under `evalLock`.
		 *
		 * Eliminates ~28 MB of transient heap churn on every 5-second swap check while keeping peak
		 * memory compact (~4 MB for `CAP = 1800, k = 9`) by aliasing full-rate HMD buffers with
		 * per-tracker extraction buffers and freeing the entire workspace on `reset`/`dismiss`/`shutdown`.
		 */
		internal class EvalWorkspace(val minCap: Int = 0) {
			// Full-rate n-length buffers shared sequentially across prepareHmdSubsampled -> extractTrackersSubsampled
			var tmpN3A = DoubleArray(0)
			var tmpN3B = DoubleArray(0)
			var tmpN3C = DoubleArray(0)
			var tmpN3D = DoubleArray(0)
			var tmpN9A = DoubleArray(0)
			var tmpN9B = DoubleArray(0)
			var tmpN9C = DoubleArray(0)
			var dpH = DoubleArray(0)
			var dqH = DoubleArray(0)
			var dts = DoubleArray(0)
			var tmpNBoolA = BooleanArray(0)
			var frStep = BooleanArray(0)
			var hFrozen = BooleanArray(0)
			var hOk = BooleanArray(0)
			var ivScratch = IntArray(0)
			var idxBuf = IntArray(0)
			var polBackupSlotA = FloatArray(0)
			var polBackupSlotQ = FloatArray(0)

			// Subsampled ns-length HMD and tracker arrays
			var ts = DoubleArray(0)
			var dtSub = DoubleArray(0)
			var ahS = DoubleArray(0)
			var khS = DoubleArray(0)
			var phS = DoubleArray(0)
			var rhS = DoubleArray(0)
			var vhS = BooleanArray(0)
			var pnkS = DoubleArray(0)
			var phYBuf = DoubleArray(0)
			var upS = BooleanArray(0)
			val aS = Array(IkDefaults.NUM_IMUS) { DoubleArray(0) }
			val rS = Array(IkDefaults.NUM_IMUS) { DoubleArray(0) }
			val kS = Array(IkDefaults.NUM_IMUS) { DoubleArray(0) }
			val vS = Array(IkDefaults.NUM_IMUS) { BooleanArray(0) }
			var lhPosS = DoubleArray(0)
			var lhValidS = BooleanArray(0)
			var rhPosS = DoubleArray(0)
			var rhValidS = BooleanArray(0)
			var handValidI = BooleanArray(0)

			// Zero-phase filter, SO(3) projection, and pairwise coupling scratch
			val zpScratch = IkMath.ZpFilterScratch(minCap)
			val so3MtM9 = DoubleArray(9)
			val so3A9 = DoubleArray(9)
			val so3V9 = DoubleArray(9)
			val so3Eigs3 = DoubleArray(3)
			val so3Tmp9 = DoubleArray(9)
			var rawIdx = IntArray(0)
			var actIdx = IntArray(0)
			val subIdx = IntArray(MAX_PAIR_FIT_SAMPLES)
			val ata = DoubleArray(36)
			val aty = DoubleArray(6)
			val lFlat = DoubleArray(36)
			val uCur = DoubleArray(6)
			val bestU = DoubleArray(6)
			val aRow = DoubleArray(18)
			val out9 = DoubleArray(9)
			var p1x = DoubleArray(0)
			var p1z = DoubleArray(0)
			var p2x = DoubleArray(0)
			var p2z = DoubleArray(0)
			var cwArr = DoubleArray(0)
			var rn = DoubleArray(0)
			var rnSorted = DoubleArray(0)
			var huberActIdx = IntArray(0)
			var huberW = DoubleArray(0)

			// Hand active-sphere fit scratch (reused across up to 18 hand fits per eval)
			var handIdx0 = IntArray(0)
			var handIdxDesp = IntArray(0)
			var handActLocal = IntArray(0)
			var handSelIdx = IntArray(0)
			val handSubIdx = IntArray(MAX_HAND_FIT_SAMPLES)
			var handRelAll = DoubleArray(0)
			var handRxBuf = DoubleArray(0)
			var handRyBuf = DoubleArray(0)
			var handRzBuf = DoubleArray(0)
			var handSelRel = DoubleArray(0)
			val handSubRel = DoubleArray(MAX_HAND_FIT_SAMPLES * 3)
			val handRcW = DoubleArray(MAX_HAND_FIT_SAMPLES * 9)
			val handRi = DoubleArray(MAX_HAND_FIT_SAMPLES * 9)
			val handHFlat = DoubleArray(49)
			val handLFlat = DoubleArray(49)
			val handGVec = DoubleArray(7)
			val handStOut = DoubleArray(7)
			val handJRow = DoubleArray(7)
			val handResCm = DoubleArray(MAX_HAND_FIT_SAMPLES)
			val handResSorted = DoubleArray(MAX_HAND_FIT_SAMPLES)

			// Turning L/R lock scratch (reused across leg and arm turning locks)
			var xRightHmd = DoubleArray(0)
			var lockMaskA = BooleanArray(0)
			var lockMaskB = BooleanArray(0)
			var lockGVec = DoubleArray(0)
			var lockYDiff = DoubleArray(0)
			var lockValidIdx = IntArray(0)
			var lockResBuf = DoubleArray(0)
			var lockWWt = DoubleArray(0)

			fun ensureFull(n: Int) {
				val cap = max(n, minCap)
				val n3 = cap * 3
				val n9 = cap * 9
				val nDts = max(1, cap - 1)
				if (tmpN3A.size < n3) tmpN3A = DoubleArray(n3)
				if (tmpN3B.size < n3) tmpN3B = DoubleArray(n3)
				if (tmpN3C.size < n3) tmpN3C = DoubleArray(n3)
				if (tmpN3D.size < n3) tmpN3D = DoubleArray(n3)
				if (tmpN9A.size < n9) tmpN9A = DoubleArray(n9)
				if (tmpN9B.size < n9) tmpN9B = DoubleArray(n9)
				if (tmpN9C.size < n9) tmpN9C = DoubleArray(n9)
				if (dpH.size < cap) dpH = DoubleArray(cap)
				if (dqH.size < cap) dqH = DoubleArray(cap)
				if (dts.size < nDts) dts = DoubleArray(nDts)
				if (tmpNBoolA.size < cap) tmpNBoolA = BooleanArray(cap)
				if (frStep.size < cap) frStep = BooleanArray(cap)
				if (hFrozen.size < cap) hFrozen = BooleanArray(cap)
				if (hOk.size < cap) hOk = BooleanArray(cap)
				if (ivScratch.size < cap) ivScratch = IntArray(cap)
				if (idxBuf.size < cap) idxBuf = IntArray(cap)
				if (polBackupSlotA.size < n3) polBackupSlotA = FloatArray(n3)
				if (polBackupSlotQ.size < n3) polBackupSlotQ = FloatArray(n3)
			}

			fun ensureSubsampledHmd(ns: Int) {
				val cap = max(ns, minCap)
				val ns3 = cap * 3
				val ns9 = cap * 9
				val nDt = max(1, cap - 1)
				if (ts.size < cap) ts = DoubleArray(cap)
				if (dtSub.size < nDt) dtSub = DoubleArray(nDt)
				if (ahS.size < ns3) ahS = DoubleArray(ns3)
				if (khS.size < ns9) khS = DoubleArray(ns9)
				if (phS.size < ns3) phS = DoubleArray(ns3)
				if (rhS.size < ns9) rhS = DoubleArray(ns9)
				if (vhS.size < cap) vhS = BooleanArray(cap)
				if (pnkS.size < ns3) pnkS = DoubleArray(ns3)
				if (phYBuf.size < cap) phYBuf = DoubleArray(cap)
				if (upS.size < cap) upS = BooleanArray(cap)
			}

			fun ensureSubsampledTrackers(k: Int, ns: Int) {
				val cap = max(ns, minCap)
				val ns3 = cap * 3
				val ns9 = cap * 9
				for (bi in 0 until k) {
					if (aS[bi].size < ns3) aS[bi] = DoubleArray(ns3)
					if (rS[bi].size < ns9) rS[bi] = DoubleArray(ns9)
					if (kS[bi].size < ns9) kS[bi] = DoubleArray(ns9)
					if (vS[bi].size < cap) vS[bi] = BooleanArray(cap)
				}
			}

			fun ensureHands(ns: Int) {
				val cap = max(ns, minCap)
				val ns3 = cap * 3
				if (lhPosS.size < ns3) lhPosS = DoubleArray(ns3)
				if (lhValidS.size < cap) lhValidS = BooleanArray(cap)
				if (rhPosS.size < ns3) rhPosS = DoubleArray(ns3)
				if (rhValidS.size < cap) rhValidS = BooleanArray(cap)
				if (handValidI.size < cap) handValidI = BooleanArray(cap)
			}

			fun ensurePairIndex(ns: Int) {
				val cap = max(ns, minCap)
				if (rawIdx.size < cap) rawIdx = IntArray(cap)
				if (actIdx.size < cap) actIdx = IntArray(cap)
			}

			fun ensurePairSamples(m: Int) {
				val cap = if (minCap > 0) max(m, MAX_PAIR_FIT_SAMPLES) else m
				if (p1x.size < cap) p1x = DoubleArray(cap)
				if (p1z.size < cap) p1z = DoubleArray(cap)
				if (p2x.size < cap) p2x = DoubleArray(cap)
				if (p2z.size < cap) p2z = DoubleArray(cap)
				if (cwArr.size < cap) cwArr = DoubleArray(cap)
				if (rn.size < cap) rn = DoubleArray(cap)
				if (rnSorted.size < cap) rnSorted = DoubleArray(cap)
				if (huberActIdx.size < cap) huberActIdx = IntArray(cap)
				if (huberW.size < cap) huberW = DoubleArray(cap)
			}

			fun ensureHandFit(ns: Int) {
				val cap = max(ns, minCap)
				val ns3 = cap * 3
				if (handIdx0.size < cap) handIdx0 = IntArray(cap)
				if (handIdxDesp.size < cap) handIdxDesp = IntArray(cap)
				if (handActLocal.size < cap) handActLocal = IntArray(cap)
				if (handSelIdx.size < cap) handSelIdx = IntArray(cap)
				if (handRelAll.size < ns3) handRelAll = DoubleArray(ns3)
				if (handRxBuf.size < cap) handRxBuf = DoubleArray(cap)
				if (handRyBuf.size < cap) handRyBuf = DoubleArray(cap)
				if (handRzBuf.size < cap) handRzBuf = DoubleArray(cap)
				if (handSelRel.size < ns3) handSelRel = DoubleArray(ns3)
			}

			fun ensureTurnLock(ns: Int) {
				val cap = max(ns, minCap)
				val ns3 = cap * 3
				if (xRightHmd.size < ns3) xRightHmd = DoubleArray(ns3)
				if (lockMaskA.size < cap) lockMaskA = BooleanArray(cap)
				if (lockMaskB.size < cap) lockMaskB = BooleanArray(cap)
				if (lockGVec.size < ns3) lockGVec = DoubleArray(ns3)
				if (lockYDiff.size < ns3) lockYDiff = DoubleArray(ns3)
				if (lockValidIdx.size < cap) lockValidIdx = IntArray(cap)
				if (lockResBuf.size < cap) lockResBuf = DoubleArray(cap)
				if (lockWWt.size < cap) lockWWt = DoubleArray(cap)
			}
		}

		private fun paceMaybeYield(
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): Boolean = if (pacer == null) {
			false
		} else if (paceEpochSource != null) {
			pacer.maybeYield(paceEpochSource)
		} else {
			pacer.maybeYield(paceEpoch)
		}

		private fun paceShouldAbort(
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): Boolean = if (pacer == null) {
			false
		} else if (paceEpochSource != null) {
			pacer.shouldAbort(paceEpochSource)
		} else {
			pacer.shouldAbort(paceEpoch)
		}

		private class PreparedHmdSubsampled(
			val ns: Int,
			val idxList: IntArray,
			val dtS: Double,
			val useHmdMaskForImus: Boolean,
			val ahS: DoubleArray,
			val khS: DoubleArray,
			val phS: DoubleArray,
			val rhS: DoubleArray,
			val vhS: BooleanArray,
			val pnkS: DoubleArray,
		)

		@JvmOverloads
		fun solveFromCapture(
			n: Int,
			k: Int,
			tSec: DoubleArray,
			ph: FloatArray,
			hmdRot: FloatArray,
			qBlind: FloatArray,
			aBlind: FloatArray,
			freshBlind: BooleanArray,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			yFloorM: Double = 0.0,
			assignedRoles: IntArray? = null,
		): AutoIdResult {
			val topology = topologyForCount(k) ?: return failResult(Topology.T7, "Unsupported tracker count: $k")
			if (n < 25 ||
				tSec.size < n ||
				ph.size < n * 3 ||
				hmdRot.size < n * 4 ||
				qBlind.size < n * k * 4 ||
				aBlind.size < n * k * 3 ||
				freshBlind.size < n * k
			) {
				return failResult(topology, "Insufficient capture frames: $n")
			}

			return solveCore(
				n = n,
				k = k,
				topology = topology,
				tSec = tSec,
				extractHmd = { phOut, rhOut, hmdValidOut ->
					for (i in 0 until n) {
						val po = i * 3
						val ho = i * 4
						val px = ph[po + 0].toDouble()
						val py = ph[po + 1].toDouble()
						val pz = ph[po + 2].toDouble()
						val qx = hmdRot[ho + 0].toDouble()
						val qy = hmdRot[ho + 1].toDouble()
						val qz = hmdRot[ho + 2].toDouble()
						val qw = hmdRot[ho + 3].toDouble()
						val qNorm2 = qx * qx + qy * qy + qz * qz + qw * qw
						val pOk = px.isFinite() && py.isFinite() && pz.isFinite()
						val qOk = qx.isFinite() && qy.isFinite() && qz.isFinite() && qw.isFinite() && qNorm2 > 1e-12
						hmdValidOut[i] = pOk && qOk
						if (pOk && qOk) {
							phOut[po + 0] = px
							phOut[po + 1] = py
							phOut[po + 2] = pz
							IkMath.quatToMat3(qx, qy, qz, qw, rhOut, i * 9)
						} else {
							val ro = i * 9
							rhOut[ro + 0] = 1.0
							rhOut[ro + 1] = 0.0
							rhOut[ro + 2] = 0.0
							rhOut[ro + 3] = 0.0
							rhOut[ro + 4] = 1.0
							rhOut[ro + 5] = 0.0
							rhOut[ro + 6] = 0.0
							rhOut[ro + 7] = 0.0
							rhOut[ro + 8] = 1.0
							phOut[po + 0] = 0.0
							phOut[po + 1] = 0.0
							phOut[po + 2] = 0.0
						}
					}
				},
				extractTracker = { bi, outR9, outA3, outFresh ->
					var allFresh = true
					for (i in 0 until n) {
						val idx = i * k + bi
						val qo = idx * 4
						val qx = qBlind[qo + 0].toDouble()
						val qy = qBlind[qo + 1].toDouble()
						val qz = qBlind[qo + 2].toDouble()
						val qw = qBlind[qo + 3].toDouble()
						val ao = idx * 3
						val ax = aBlind[ao + 0].toDouble()
						val ay = aBlind[ao + 1].toDouble()
						val az = aBlind[ao + 2].toDouble()
						val qNorm2 = qx * qx + qy * qy + qz * qz + qw * qw
						val isOk = freshBlind[idx] &&
							qx.isFinite() &&
							qy.isFinite() &&
							qz.isFinite() &&
							qw.isFinite() &&
							qNorm2 > 1e-12 &&
							ax.isFinite() &&
							ay.isFinite() &&
							az.isFinite()
						outFresh[i] = isOk
						val rOff = i * 9
						val aDst = i * 3
						if (isOk) {
							IkMath.quatToMat3(qx, qy, qz, qw, outR9, rOff)
							outA3[aDst + 0] = ax
							outA3[aDst + 1] = ay
							outA3[aDst + 2] = az
						} else {
							allFresh = false
							outR9.fill(0.0, rOff, rOff + 9)
							outR9[rOff + 0] = 1.0
							outR9[rOff + 4] = 1.0
							outR9[rOff + 8] = 1.0
							outA3[aDst + 0] = 0.0
							outA3[aDst + 1] = 0.0
							outA3[aDst + 2] = 0.0
						}
					}
					allFresh
				},
				hasHandL = if (hasHandL != null && handPosL != null && hasHandL.size >= n && handPosL.size >= n * 3) hasHandL else null,
				handPosLFloat = handPosL,
				handPosLDouble = null,
				hasHandR = if (hasHandR != null && handPosR != null && hasHandR.size >= n && handPosR.size >= n * 3) hasHandR else null,
				handPosRFloat = handPosR,
				handPosRDouble = null,
				assignedRoles = assignedRoles,
			)?.autoId ?: failResult(topology, "Solve aborted")
		}

		@JvmOverloads
		fun solveFromCaptureRotMats(
			n: Int,
			k: Int,
			tSec: DoubleArray,
			ph: DoubleArray,
			rh: DoubleArray,
			rBlind: DoubleArray,
			aBlind: DoubleArray,
			freshBlind: BooleanArray,
			hasHandL: BooleanArray? = null,
			handPosL: DoubleArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: DoubleArray? = null,
			yFloorM: Double = 0.0,
			assignedRoles: IntArray? = null,
		): AutoIdResult {
			val topology = topologyForCount(k) ?: return failResult(Topology.T7, "Unsupported tracker count: $k")
			if (n < 25 ||
				tSec.size < n ||
				ph.size < n * 3 ||
				rh.size < n * 9 ||
				rBlind.size < n * k * 9 ||
				aBlind.size < n * k * 3 ||
				freshBlind.size < n * k
			) {
				return failResult(topology, "Insufficient capture frames: $n")
			}
			return solveCore(
				n = n,
				k = k,
				topology = topology,
				tSec = tSec,
				extractHmd = { phOut, rhOut, hmdValidOut ->
					for (i in 0 until n) {
						val po = i * 3
						val ro = i * 9
						var ok = ph[po + 0].isFinite() && ph[po + 1].isFinite() && ph[po + 2].isFinite()
						if (ok) {
							for (c in 0 until 9) {
								if (!rh[ro + c].isFinite()) {
									ok = false
									break
								}
							}
						}
						hmdValidOut[i] = ok
						if (ok) {
							System.arraycopy(ph, po, phOut, po, 3)
							System.arraycopy(rh, ro, rhOut, ro, 9)
						} else {
							phOut[po + 0] = 0.0
							phOut[po + 1] = 0.0
							phOut[po + 2] = 0.0
							rhOut.fill(0.0, ro, ro + 9)
							rhOut[ro + 0] = 1.0
							rhOut[ro + 4] = 1.0
							rhOut[ro + 8] = 1.0
						}
					}
				},
				extractTracker = { bi, outR9, outA3, outFresh ->
					var allFresh = true
					for (i in 0 until n) {
						val idx = i * k + bi
						val ao = idx * 3
						val ro = idx * 9
						var ok = freshBlind[idx] &&
							aBlind[ao + 0].isFinite() &&
							aBlind[ao + 1].isFinite() &&
							aBlind[ao + 2].isFinite()
						if (ok) {
							for (c in 0 until 9) {
								if (!rBlind[ro + c].isFinite()) {
									ok = false
									break
								}
							}
						}
						outFresh[i] = ok
						val dstR = i * 9
						val dstA = i * 3
						if (ok) {
							System.arraycopy(rBlind, ro, outR9, dstR, 9)
							System.arraycopy(aBlind, ao, outA3, dstA, 3)
						} else {
							allFresh = false
							outR9.fill(0.0, dstR, dstR + 9)
							outR9[dstR + 0] = 1.0
							outR9[dstR + 4] = 1.0
							outR9[dstR + 8] = 1.0
							outA3[dstA + 0] = 0.0
							outA3[dstA + 1] = 0.0
							outA3[dstA + 2] = 0.0
						}
					}
					allFresh
				},
				hasHandL = if (hasHandL != null && handPosL != null && hasHandL.size >= n && handPosL.size >= n * 3) hasHandL else null,
				handPosLFloat = null,
				handPosLDouble = handPosL,
				hasHandR = if (hasHandR != null && handPosR != null && hasHandR.size >= n && handPosR.size >= n * 3) hasHandR else null,
				handPosRFloat = null,
				handPosRDouble = handPosR,
				assignedRoles = assignedRoles,
			)?.autoId ?: failResult(topology, "Solve aborted")
		}

		@JvmOverloads
		fun checkAssignedSwapsFromSoa(
			n: Int,
			tSec: DoubleArray,
			ph: FloatArray,
			hmdRot: FloatArray,
			connMask: IntArray,
			freshMask: IntArray,
			qRaw: FloatArray,
			aRaw: FloatArray,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			yFloorM: Double = 0.0,
		): List<SwapCandidate> = checkAssignedSwapsFromSoaDetailed(
			n = n,
			tSec = tSec,
			ph = ph,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = freshMask,
			qRaw = qRaw,
			aRaw = aRaw,
			hasHandL = hasHandL,
			handPosL = handPosL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			yFloorM = yFloorM,
		)?.autoId?.swapCandidates ?: emptyList()

		internal fun checkAssignedSwapsFromSoaDetailed(
			n: Int,
			tSec: DoubleArray,
			ph: FloatArray,
			hmdRot: FloatArray,
			connMask: IntArray,
			freshMask: IntArray,
			qRaw: FloatArray,
			aRaw: FloatArray,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			yFloorM: Double = 0.0,
			workspace: EvalWorkspace? = null,
			pacer: CooperativePacer? = null,
			paceEpoch: Long = 0L,
			paceEpochSource: AtomicLong? = null,
		): SwapEvalResult? {
			if (n < 25 ||
				tSec.size < n ||
				ph.size < n * 3 ||
				hmdRot.size < n * 4 ||
				connMask.size < n ||
				freshMask.size < n ||
				qRaw.size < n * 36 ||
				aRaw.size < n * 27
			) {
				return null
			}

			val slotCounts = IntArray(IkDefaults.NUM_IMUS)
			for (i in 0 until n) {
				val cm = connMask[i] and freshMask[i]
				for (s in 0 until IkDefaults.NUM_IMUS) {
					if ((cm and (1 shl s)) != 0) slotCounts[s]++
				}
			}
			val minPresent = min(25, max(1, n / 20))
			val present = BooleanArray(IkDefaults.NUM_IMUS) { s -> slotCounts[s] >= minPresent }
			if (!present[IkDefaults.IMU_HIP] ||
				!present[IkDefaults.IMU_CHEST] ||
				!present[IkDefaults.IMU_L_THIGH] ||
				!present[IkDefaults.IMU_R_THIGH] ||
				!present[IkDefaults.IMU_L_SHIN] ||
				!present[IkDefaults.IMU_R_SHIN]
			) {
				return null
			}

			val slots = when {
				present[IkDefaults.IMU_WAIST] && present[IkDefaults.IMU_L_UA] && present[IkDefaults.IMU_R_UA] -> SLOTS_9T
				present[IkDefaults.IMU_WAIST] -> SLOTS_7T
				else -> SLOTS_6T
			}
			val k = slots.size
			val topology = topologyForCount(k) ?: return null

			return solveCore(
				n = n,
				k = k,
				topology = topology,
				tSec = tSec,
				extractHmd = { phOut, rhOut, hmdValidOut ->
					for (i in 0 until n) {
						val po = i * 3
						val ho = i * 4
						val px = ph[po + 0].toDouble()
						val py = ph[po + 1].toDouble()
						val pz = ph[po + 2].toDouble()
						val qx = hmdRot[ho + 0].toDouble()
						val qy = hmdRot[ho + 1].toDouble()
						val qz = hmdRot[ho + 2].toDouble()
						val qw = hmdRot[ho + 3].toDouble()
						val qNorm2 = qx * qx + qy * qy + qz * qz + qw * qw
						val pOk = px.isFinite() && py.isFinite() && pz.isFinite()
						val qOk = qx.isFinite() && qy.isFinite() && qz.isFinite() && qw.isFinite() && qNorm2 > 1e-12
						hmdValidOut[i] = pOk && qOk
						if (pOk && qOk) {
							phOut[po + 0] = px
							phOut[po + 1] = py
							phOut[po + 2] = pz
							IkMath.quatToMat3(qx, qy, qz, qw, rhOut, i * 9)
						} else {
							val ro = i * 9
							rhOut[ro + 0] = 1.0
							rhOut[ro + 1] = 0.0
							rhOut[ro + 2] = 0.0
							rhOut[ro + 3] = 0.0
							rhOut[ro + 4] = 1.0
							rhOut[ro + 5] = 0.0
							rhOut[ro + 6] = 0.0
							rhOut[ro + 7] = 0.0
							rhOut[ro + 8] = 1.0
							phOut[po + 0] = 0.0
							phOut[po + 1] = 0.0
							phOut[po + 2] = 0.0
						}
					}
				},
				extractTracker = { bi, outR9, outA3, outFresh ->
					val slot = slots[bi]
					val slotBit = 1 shl slot
					var allFresh = true
					for (i in 0 until n) {
						val activeMask = connMask[i] and freshMask[i]
						val qo = i * 36 + slot * 4
						val ao = i * 27 + slot * 3
						val qx = qRaw[qo + 0].toDouble()
						val qy = qRaw[qo + 1].toDouble()
						val qz = qRaw[qo + 2].toDouble()
						val qw = qRaw[qo + 3].toDouble()
						val ax = aRaw[ao + 0].toDouble()
						val ay = aRaw[ao + 1].toDouble()
						val az = aRaw[ao + 2].toDouble()
						val qNorm2 = qx * qx + qy * qy + qz * qz + qw * qw
						val isFresh = ((activeMask and slotBit) != 0) &&
							qx.isFinite() &&
							qy.isFinite() &&
							qz.isFinite() &&
							qw.isFinite() &&
							qNorm2 > 1e-12 &&
							ax.isFinite() &&
							ay.isFinite() &&
							az.isFinite()
						outFresh[i] = isFresh
						val rOff = i * 9
						val aDst = i * 3
						if (isFresh) {
							IkMath.quatToMat3(qx, qy, qz, qw, outR9, rOff)
							outA3[aDst + 0] = ax
							outA3[aDst + 1] = ay
							outA3[aDst + 2] = az
						} else {
							allFresh = false
							outR9.fill(0.0, rOff, rOff + 9)
							outR9[rOff + 0] = 1.0
							outR9[rOff + 4] = 1.0
							outR9[rOff + 8] = 1.0
							outA3[aDst + 0] = 0.0
							outA3[aDst + 1] = 0.0
							outA3[aDst + 2] = 0.0
						}
					}
					allFresh
				},
				hasHandL = if (hasHandL != null && handPosL != null && hasHandL.size >= n && handPosL.size >= n * 3) hasHandL else null,
				handPosLFloat = handPosL,
				handPosLDouble = null,
				hasHandR = if (hasHandR != null && handPosR != null && hasHandR.size >= n && handPosR.size >= n * 3) hasHandR else null,
				handPosRFloat = handPosR,
				handPosRDouble = null,
				assignedRoles = slots,
				workspace = workspace,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			)
		}

		private fun topologyForCount(k: Int): Topology? = when (k) {
			6 -> Topology.T6
			7 -> Topology.T7
			9 -> Topology.T9
			else -> null
		}

		private fun failResult(topology: Topology, msg: String): AutoIdResult = AutoIdResult(
			ok = false,
			topology = topology,
			predictedRoles = IntArray(0),
			boneTiers = emptyArray(),
			lrConfident = false,
			armLrConfident = false,
			snrLr = 0.0,
			wSignedCm = 0.0,
			snrUa = 0.0,
			wUaCm = 0.0,
			treeScore = 0.0,
			promptMessage = msg,
			swapCandidates = emptyList(),
		)

		private fun prepareHmdSubsampled(
			n: Int,
			tSec: DoubleArray,
			extractHmd: (phOut: DoubleArray, rhOut: DoubleArray, hmdValidOut: BooleanArray) -> Unit,
			workspace: EvalWorkspace?,
			zpScratch: IkMath.ZpFilterScratch,
			so3MtM9: DoubleArray,
			so3A9: DoubleArray,
			so3V9: DoubleArray,
			so3Eigs3: DoubleArray,
			so3Tmp9: DoubleArray,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): PreparedHmdSubsampled? {
			workspace?.ensureFull(n)
			val phRaw = workspace?.tmpN3A ?: DoubleArray(n * 3)
			val rhRaw = workspace?.tmpN9A ?: DoubleArray(n * 9)
			val hmdValidInput = workspace?.tmpNBoolA ?: BooleanArray(n)
			extractHmd(phRaw, rhRaw, hmdValidInput)

			// 1. HMD freeze (>= 3 consecutive zero-delta steps) & jump masking
			val dpH = workspace?.dpH ?: DoubleArray(n)
			val dqH = workspace?.dqH ?: DoubleArray(n)
			val frStep = workspace?.frStep ?: BooleanArray(n)
			if (workspace != null) {
				dpH.fill(0.0, 0, n)
				dqH.fill(0.0, 0, n)
				frStep.fill(false, 0, n)
			}
			frStep[0] = hmdValidInput[0]
			for (i in 1 until n) {
				if ((i and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				if (!hmdValidInput[i] || !hmdValidInput[i - 1]) continue
				val p0 = (i - 1) * 3
				val p1 = i * 3
				val dx = phRaw[p1 + 0] - phRaw[p0 + 0]
				val dy = phRaw[p1 + 1] - phRaw[p0 + 1]
				val dz = phRaw[p1 + 2] - phRaw[p0 + 2]
				val dp = sqrt(dx * dx + dy * dy + dz * dz)
				val dq = geodesicDeg(rhRaw, i * 9, rhRaw, (i - 1) * 9)
				dpH[i] = dp
				dqH[i] = dq
				frStep[i] = dp < 1e-7 && dq < 1e-7
			}
			val hFrozen = workspace?.hFrozen ?: BooleanArray(n)
			if (workspace != null) hFrozen.fill(false, 0, n)
			if (n >= 3) {
				for (i in 0 until n - 2) {
					if (frStep[i] && frStep[i + 1] && frStep[i + 2]) {
						hFrozen[i] = true
						hFrozen[i + 1] = true
						hFrozen[i + 2] = true
					}
				}
			}
			val hOk = workspace?.hOk ?: BooleanArray(n)
			var hOkCount = 0
			var allHmdFinite = true
			for (i in 0 until n) {
				if (!hmdValidInput[i]) allHmdFinite = false
				val ok = hmdValidInput[i] && !hFrozen[i] && dpH[i] <= 0.25 && dqH[i] <= 30.0
				hOk[i] = ok
				if (ok) hOkCount++
			}
			val useHmdMaskForImus = (hOkCount >= MIN_FIT_SAMPLES) || !allHmdFinite

			val ivScratch = workspace?.ivScratch ?: IntArray(n)
			if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
			interpolateGapsVecInPlace(n, 3, tSec, phRaw, hOk, ivScratch)
			interpolateGapsSo3InPlace(n, tSec, rhRaw, hOk, ivScratch, so3Tmp9, so3MtM9, so3A9, so3V9, so3Eigs3)
			if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null

			// 3. Neck position & 4.2 Hz zero-phase filtering
			val pNk = workspace?.tmpN3B ?: DoubleArray(n * 3)
			for (i in 0 until n) {
				val po = i * 3
				val ro = i * 9
				pNk[po + 0] = phRaw[po + 0] + 0.13 * rhRaw[ro + 2] - 0.08 * rhRaw[ro + 1]
				pNk[po + 1] = phRaw[po + 1] + 0.13 * rhRaw[ro + 5] - 0.08 * rhRaw[ro + 4]
				pNk[po + 2] = phRaw[po + 2] + 0.13 * rhRaw[ro + 8] - 0.08 * rhRaw[ro + 7]
			}

			val pnkF = workspace?.tmpN3C ?: DoubleArray(n * 3)
			val ahF = workspace?.tmpN3D ?: DoubleArray(n * 3)
			if (!IkMath.zpSvf4AndAccelWithScratch(pNk, n, 3, tSec, SVF_FC_HZ, GAP_RESET_S, pnkF, ahF, zpScratch, pacer, paceEpoch, paceEpochSource)) {
				return null
			}

			val rhFilt = workspace?.tmpN9B ?: DoubleArray(n * 9)
			val tau42 = 1.0 / (2.0 * PI * SVF_FC_HZ)
			if (!IkMath.zpFiltFiltExactWithScratch(rhRaw, n, 9, tSec, tau42, 0.7071067811865476, GAP_RESET_S, rhFilt, zpScratch, pacer, paceEpoch, paceEpochSource)) {
				return null
			}
			for (i in 0 until n) {
				if ((i and 7) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val ro = i * 9
				IkMath.projectToSo3InPlace(rhFilt, ro, rhFilt, ro, so3MtM9, so3A9, so3V9, so3Eigs3)
			}
			val kHmd = workspace?.tmpN9C ?: DoubleArray(n * 9)
			IkMath.centralDiff2NonUniform(rhFilt, n, 9, tSec, GAP_RESET_S, kHmd)
			if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null

			// 4. 0.40 s interior trim & ~40 Hz strided subsampling
			val dts = workspace?.dts ?: DoubleArray(max(1, n - 1))
			for (i in 0 until n - 1) {
				dts[i] = max(1e-4, tSec[i + 1] - tSec[i])
			}
			val dtMed = if (n >= 2) IkMath.medianInPlace(dts, n - 1) else 0.00625
			val stride = max(1, (TARGET_SAMPLE_DT_S / max(dtMed, 1e-4)).roundToInt())
			val tStart = tSec[0]
			val tEnd = tSec[n - 1]
			val idxBuf = workspace?.idxBuf ?: IntArray(n)
			var ns = 0
			run {
				var i = 0
				while (i < n) {
					if (tSec[i] >= tStart + EDGE_TRIM_S && tSec[i] <= tEnd - EDGE_TRIM_S) {
						idxBuf[ns++] = i
						i += stride
					} else {
						i++
					}
				}
			}
			if (ns < MIN_FIT_SAMPLES) {
				ns = 0
				var i = 0
				while (i < n) {
					idxBuf[ns++] = i
					i += stride
				}
			}
			if (ns > MAX_SUBSAMPLED_FRAMES) {
				val step = (ns + MAX_SUBSAMPLED_FRAMES - 1) / MAX_SUBSAMPLED_FRAMES
				var outNs = 0
				var s = 0
				while (s < ns) {
					idxBuf[outNs++] = idxBuf[s]
					s += step
				}
				ns = outNs
			}
			val idxList = if (workspace != null) idxBuf else idxBuf.copyOf(ns)
			workspace?.ensureSubsampledHmd(ns)
			val ts = workspace?.ts ?: DoubleArray(ns)
			for (s in 0 until ns) ts[s] = tSec[idxList[s]]
			val dtSub = workspace?.dtSub ?: DoubleArray(max(1, ns - 1))
			for (s in 0 until ns - 1) dtSub[s] = max(1e-4, ts[s + 1] - ts[s])
			val dtS = if (ns >= 2) IkMath.medianInPlace(dtSub, ns - 1) else 0.025

			val ahS = workspace?.ahS ?: DoubleArray(ns * 3)
			val khS = workspace?.khS ?: DoubleArray(ns * 9)
			val phS = workspace?.phS ?: DoubleArray(ns * 3)
			val rhS = workspace?.rhS ?: DoubleArray(ns * 9)
			val vhS = workspace?.vhS ?: BooleanArray(ns)
			val pnkS = workspace?.pnkS ?: DoubleArray(ns * 3)
			for (s in 0 until ns) {
				val src = idxList[s]
				vhS[s] = hOk[src]
				System.arraycopy(ahF, src * 3, ahS, s * 3, 3)
				System.arraycopy(kHmd, src * 9, khS, s * 9, 9)
				System.arraycopy(phRaw, src * 3, phS, s * 3, 3)
				System.arraycopy(rhFilt, src * 9, rhS, s * 9, 9)
				System.arraycopy(pnkF, src * 3, pnkS, s * 3, 3)
			}
			return PreparedHmdSubsampled(ns, idxList, dtS, useHmdMaskForImus, ahS, khS, phS, rhS, vhS, pnkS)
		}

		private fun extractTrackersSubsampled(
			n: Int,
			k: Int,
			ns: Int,
			idxList: IntArray,
			tSec: DoubleArray,
			useHmdMaskForImus: Boolean,
			vhS: BooleanArray,
			extractTracker: (bi: Int, outR9: DoubleArray, outA3: DoubleArray, outFresh: BooleanArray) -> Boolean,
			aS: Array<DoubleArray>,
			rS: Array<DoubleArray>,
			kS: Array<DoubleArray>,
			vS: Array<BooleanArray>,
			workspace: EvalWorkspace?,
			zpScratch: IkMath.ZpFilterScratch,
			so3MtM9: DoubleArray,
			so3A9: DoubleArray,
			so3V9: DoubleArray,
			so3Eigs3: DoubleArray,
			so3Tmp9: DoubleArray,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): Boolean {
			val rTrackerTmp = workspace?.tmpN9A ?: DoubleArray(n * 9)
			val aTrackerTmp = workspace?.tmpN3A ?: DoubleArray(n * 3)
			val rFiltTmp = workspace?.tmpN9B ?: DoubleArray(n * 9)
			val kOutTmp = workspace?.tmpN9C ?: DoubleArray(n * 9)
			val validTrackerCol = workspace?.tmpNBoolA ?: BooleanArray(n)
			val ivScratch = workspace?.ivScratch ?: IntArray(n)
			for (bi in 0 until k) {
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return false
				val allFresh = extractTracker(bi, rTrackerTmp, aTrackerTmp, validTrackerCol)
				if (!allFresh) {
					interpolateGapsSo3InPlace(n, tSec, rTrackerTmp, validTrackerCol, ivScratch, so3Tmp9, so3MtM9, so3A9, so3V9, so3Eigs3)
					interpolateGapsVecInPlace(n, 3, tSec, aTrackerTmp, validTrackerCol, ivScratch)
				}
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return false
				if (!IkMath.zpSvf4AndAccelWithScratch(aTrackerTmp, n, 3, tSec, SVF_FC_HZ, GAP_RESET_S, outFilt = aTrackerTmp, outD2 = null, scratch = zpScratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) {
					return false
				}
				if (!IkMath.zpSvf4AndAccelWithScratch(rTrackerTmp, n, 9, tSec, SVF_FC_HZ, GAP_RESET_S, outFilt = rFiltTmp, outD2 = kOutTmp, scratch = zpScratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) {
					return false
				}
				val aDst = aS[bi]
				val rDst = rS[bi]
				val kDst = kS[bi]
				val vDst = vS[bi]
				for (s in 0 until ns) {
					val src = idxList[s]
					vDst[s] = validTrackerCol[src] && (!useHmdMaskForImus || vhS[s])
					System.arraycopy(aTrackerTmp, src * 3, aDst, s * 3, 3)
					System.arraycopy(rFiltTmp, src * 9, rDst, s * 9, 9)
					System.arraycopy(kOutTmp, src * 9, kDst, s * 9, 9)
				}
			}
			return true
		}

		private fun solveCore(
			n: Int,
			k: Int,
			topology: Topology,
			tSec: DoubleArray,
			extractHmd: (phOut: DoubleArray, rhOut: DoubleArray, hmdValidOut: BooleanArray) -> Unit,
			extractTracker: (bi: Int, outR9: DoubleArray, outA3: DoubleArray, outFresh: BooleanArray) -> Boolean,
			hasHandL: BooleanArray?,
			handPosLFloat: FloatArray?,
			handPosLDouble: DoubleArray?,
			hasHandR: BooleanArray?,
			handPosRFloat: FloatArray?,
			handPosRDouble: DoubleArray?,
			assignedRoles: IntArray?,
			workspace: EvalWorkspace? = null,
			pacer: CooperativePacer? = null,
			paceEpoch: Long = 0L,
			paceEpochSource: AtomicLong? = null,
		): SwapEvalResult? {
			val zpScratch = workspace?.zpScratch ?: IkMath.ZpFilterScratch()
			val so3MtM9 = workspace?.so3MtM9 ?: DoubleArray(9)
			val so3A9 = workspace?.so3A9 ?: DoubleArray(9)
			val so3V9 = workspace?.so3V9 ?: DoubleArray(9)
			val so3Eigs3 = workspace?.so3Eigs3 ?: DoubleArray(3)
			val so3Tmp9 = workspace?.so3Tmp9 ?: DoubleArray(9)

			val prep = prepareHmdSubsampled(
				n = n,
				tSec = tSec,
				extractHmd = extractHmd,
				workspace = workspace,
				zpScratch = zpScratch,
				so3MtM9 = so3MtM9,
				so3A9 = so3A9,
				so3V9 = so3V9,
				so3Eigs3 = so3Eigs3,
				so3Tmp9 = so3Tmp9,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			) ?: return null
			val ns = prep.ns
			if (ns < MIN_FIT_SAMPLES) {
				return SwapEvalResult(failResult(topology, "Too few interior samples: $ns"), 0.0, 0.0)
			}
			val idxList = prep.idxList
			val dtS = prep.dtS
			val useHmdMaskForImus = prep.useHmdMaskForImus
			val ahS = prep.ahS
			val khS = prep.khS
			val phS = prep.phS
			val rhS = prep.rhS
			val vhS = prep.vhS
			val pnkS = prep.pnkS

			// Extract subsampled arrays one tracker at a time in tracker-major layout (k * ns * dim)
			val aS: Array<DoubleArray>
			val rS: Array<DoubleArray>
			val kS: Array<DoubleArray>
			val vS: Array<BooleanArray>
			if (workspace != null) {
				workspace.ensureSubsampledTrackers(k, ns)
				aS = workspace.aS
				rS = workspace.rS
				kS = workspace.kS
				vS = workspace.vS
			} else {
				aS = Array(k) { DoubleArray(ns * 3) }
				rS = Array(k) { DoubleArray(ns * 9) }
				kS = Array(k) { DoubleArray(ns * 9) }
				vS = Array(k) { BooleanArray(ns) }
			}
			if (!extractTrackersSubsampled(
					n = n,
					k = k,
					ns = ns,
					idxList = idxList,
					tSec = tSec,
					useHmdMaskForImus = useHmdMaskForImus,
					vhS = vhS,
					extractTracker = extractTracker,
					aS = aS,
					rS = rS,
					kS = kS,
					vS = vS,
					workspace = workspace,
					zpScratch = zpScratch,
					so3MtM9 = so3MtM9,
					so3A9 = so3A9,
					so3V9 = so3V9,
					so3Eigs3 = so3Eigs3,
					so3Tmp9 = so3Tmp9,
					pacer = pacer,
					paceEpoch = paceEpoch,
					paceEpochSource = paceEpochSource,
				)
			) {
				return null
			}

			// 5. Floor-shift-invariant upright mask for gravity order penalty (with <10 fallback)
			val phYBuf = workspace?.phYBuf ?: DoubleArray(ns)
			var phYCount = 0
			for (s in 0 until ns) {
				if (vhS[s] && rhS[s * 9 + 4] >= HMD_UPRIGHT_Y_MIN) {
					phYBuf[phYCount++] = phS[s * 3 + 1]
				}
			}
			if (phYCount < 10) {
				phYCount = 0
				for (s in 0 until ns) {
					if (vhS[s]) phYBuf[phYCount++] = phS[s * 3 + 1]
				}
			}
			if (phYCount == 0) {
				for (s in 0 until ns) phYBuf[phYCount++] = phS[s * 3 + 1]
			}
			IkMath.sortInPlace(phYBuf, phYCount)
			val hyThr = IkMath.percentileSorted(phYBuf, phYCount, 85.0) - 0.12
			val upS = workspace?.upS ?: BooleanArray(ns)
			if (workspace != null) upS.fill(false, 0, ns)
			var nUp = 0
			for (s in 0 until ns) {
				val phy = phS[s * 3 + 1]
				val rhY = rhS[s * 9 + 4]
				if (vhS[s] && phy >= hyThr && rhY >= HMD_UPRIGHT_Y_MIN) {
					upS[s] = true
					nUp++
				}
			}
			if (nUp < 10) {
				nUp = 0
				for (s in 0 until ns) {
					val phy = phS[s * 3 + 1]
					val ok = (!useHmdMaskForImus || vhS[s]) && phy >= hyThr
					upS[s] = ok
					if (ok) nUp++
				}
			}

			// 6. Pairwise SO(3) coupling + gravity order penalty
			val pairWs = workspace ?: EvalWorkspace()
			val pairFits = Array(k * k) {
				PairFit(false, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
			}
			val costMat = DoubleArray(k * k) { 99.0 }
			val normResMat = DoubleArray(k * k) { 9.9 }
			val uDotG = DoubleArray(k * k)

			val gMean = DoubleArray(k * 3)
			if (nUp >= 10) {
				for (bi in 0 until k) {
					var gx = 0.0
					var gy = 0.0
					var gz = 0.0
					var cnt = 0
					val rArr = rS[bi]
					for (s in 0 until ns) {
						if (upS[s]) {
							val ro = s * 9
							// World +Y in sensor bi frame is row 1 of rS[bi]
							gx += rArr[ro + 3]
							gy += rArr[ro + 4]
							gz += rArr[ro + 5]
							cnt++
						}
					}
					if (cnt > 0) {
						val inv = 1.0 / cnt
						gMean[bi * 3 + 0] = gx * inv
						gMean[bi * 3 + 1] = gy * inv
						gMean[bi * 3 + 2] = gz * inv
					}
				}
			}

			for (i in 0 until k) {
				for (j in i + 1 until k) {
					val fit = fitPairCoupling(ns, aS[i], kS[i], aS[j], kS[j], vS[i], vS[j], pairWs, pacer, paceEpoch, paceEpochSource)
						?: return null
					pairFits[i * k + j] = fit
					pairFits[j * k + i] = PairFit(
						ok = fit.ok,
						rms = fit.rms,
						normRes = fit.normRes,
						uiX = fit.ujX,
						uiY = fit.ujY,
						uiZ = fit.ujZ,
						ujX = fit.uiX,
						ujY = fit.uiY,
						ujZ = fit.uiZ,
						uSum = fit.uSum,
						th = -fit.th,
					)
					if (fit.ok) {
						val cIj = fit.rms + 0.6 * fit.normRes + 0.35 * max(0.0, fit.uSum - 0.35)
						costMat[i * k + j] = cIj
						costMat[j * k + i] = cIj
						normResMat[i * k + j] = fit.normRes
						normResMat[j * k + i] = fit.normRes
						if (nUp >= 10) {
							uDotG[i * k + j] = fit.uiX *
								gMean[i * 3 + 0] +
								fit.uiY *
								gMean[i * 3 + 1] +
								fit.uiZ *
								gMean[i * 3 + 2]
							uDotG[j * k + i] = fit.ujX *
								gMean[j * 3 + 0] +
								fit.ujY *
								gMean[j * 3 + 1] +
								fit.ujZ *
								gMean[j * 3 + 2]
						}
					}
				}
			}

			// 7. HMD coupling
			val hmdFits = Array(k) { HmdFit(false, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0) }
			for (i in 0 until k) {
				hmdFits[i] = fitHmdCoupling(ns, ahS, khS, aS[i], kS[i], vhS, vS[i], pairWs, pacer, paceEpoch, paceEpochSource)
					?: return null
			}
			val hmdCosts = DoubleArray(k) { i ->
				val hf = hmdFits[i]
				if (!hf.ok) {
					99.0
				} else {
					hf.rms + 0.6 * hf.normRes + (if (hf.uHmdY > 0.02) 1.0 else 0.0)
				}
			}
			var chestPrelim = 0
			for (i in 1 until k) {
				if (hmdCosts[i] < hmdCosts[chestPrelim]) chestPrelim = i
			}
			val psiChPrelim = hmdFits[chestPrelim].th

			// 8. Active-motion hand sphere fit (9T with hands)
			val hasArms = (topology == Topology.T9)
			val lhFits = Array(k) { HandFit(false, 99.0, 0.0) }
			val rhFits = Array(k) { HandFit(false, 99.0, 0.0) }
			var hasLhExc = false
			var hasRhExc = false
			val hasHandsL = hasHandL != null && (handPosLFloat != null || handPosLDouble != null)
			val hasHandsR = hasHandR != null && (handPosRFloat != null || handPosRDouble != null)
			if (hasArms && (hasHandsL || hasHandsR)) {
				workspace?.ensureHands(ns)
			}
			if (hasArms && hasHandsL && hasHandL != null) {
				val lhPosS = workspace?.lhPosS ?: DoubleArray(ns * 3)
				val lhValidS = workspace?.lhValidS ?: BooleanArray(ns)
				var validCountL = 0
				for (s in 0 until ns) {
					val src = idxList[s]
					val po = src * 3
					val hx = handPosLFloat?.get(po + 0)?.toDouble() ?: handPosLDouble!![po + 0]
					val hy = handPosLFloat?.get(po + 1)?.toDouble() ?: handPosLDouble!![po + 1]
					val hz = handPosLFloat?.get(po + 2)?.toDouble() ?: handPosLDouble!![po + 2]
					val ok = vhS[s] &&
						hasHandL[src] &&
						hx.isFinite() &&
						hy.isFinite() &&
						hz.isFinite() &&
						(hx * hx + hy * hy + hz * hz) > 1e-8
					lhValidS[s] = ok
					if (ok) {
						validCountL++
						lhPosS[s * 3 + 0] = hx
						lhPosS[s * 3 + 1] = hy
						lhPosS[s * 3 + 2] = hz
					}
				}
				if (validCountL >= MIN_HAND_FIT_SAMPLES) {
					val validI = workspace?.handValidI ?: BooleanArray(ns)
					for (i in 0 until k) {
						for (s in 0 until ns) validI[s] = lhValidS[s] && vS[i][s]
						val fit = fitHandActiveSphere(ns, pnkS, rS[chestPrelim], rS[i], lhPosS, validI, psiChPrelim, dtS, pairWs, pacer, paceEpoch, paceEpochSource)
							?: return null
						lhFits[i] = fit
						if (fit.ok && fit.excCm >= 6.0) hasLhExc = true
					}
				}
			}
			if (hasArms && hasHandsR && hasHandR != null) {
				val rhPosS = workspace?.rhPosS ?: DoubleArray(ns * 3)
				val rhValidS = workspace?.rhValidS ?: BooleanArray(ns)
				var validCountR = 0
				for (s in 0 until ns) {
					val src = idxList[s]
					val po = src * 3
					val hx = handPosRFloat?.get(po + 0)?.toDouble() ?: handPosRDouble!![po + 0]
					val hy = handPosRFloat?.get(po + 1)?.toDouble() ?: handPosRDouble!![po + 1]
					val hz = handPosRFloat?.get(po + 2)?.toDouble() ?: handPosRDouble!![po + 2]
					val ok = vhS[s] &&
						hasHandR[src] &&
						hx.isFinite() &&
						hy.isFinite() &&
						hz.isFinite() &&
						(hx * hx + hy * hy + hz * hz) > 1e-8
					rhValidS[s] = ok
					if (ok) {
						validCountR++
						rhPosS[s * 3 + 0] = hx
						rhPosS[s * 3 + 1] = hy
						rhPosS[s * 3 + 2] = hz
					}
				}
				if (validCountR >= MIN_HAND_FIT_SAMPLES) {
					val validI = workspace?.handValidI ?: BooleanArray(ns)
					for (i in 0 until k) {
						for (s in 0 until ns) validI[s] = rhValidS[s] && vS[i][s]
						val fit = fitHandActiveSphere(ns, pnkS, rS[chestPrelim], rS[i], rhPosS, validI, psiChPrelim, dtS, pairWs, pacer, paceEpoch, paceEpochSource)
							?: return null
						rhFits[i] = fit
						if (fit.ok && fit.excCm >= 6.0) hasRhExc = true
					}
				}
			}

			// 9. Pruned DFS over topology tree
			val slots = slotsForTopology(topology)
			val roleToLocal = IntArray(IkDefaults.NUM_IMUS) { -1 }
			for (li in 0 until k) roleToLocal[slots[li]] = li
			val orderRoles = IntArray(k)
			var ordLen = 0
			for (r in DFS_ORDER_ALL) {
				if (roleToLocal[r] >= 0) orderRoles[ordLen++] = r
			}
			val chL = roleToLocal[IkDefaults.IMU_CHEST]
			val hpL = roleToLocal[IkDefaults.IMU_HIP]
			val waL = roleToLocal[IkDefaults.IMU_WAIST]
			val lthL = roleToLocal[IkDefaults.IMU_L_THIGH]
			val rthL = roleToLocal[IkDefaults.IMU_R_THIGH]
			val lshL = roleToLocal[IkDefaults.IMU_L_SHIN]
			val rshL = roleToLocal[IkDefaults.IMU_R_SHIN]
			val luaL = roleToLocal[IkDefaults.IMU_L_UA]
			val ruaL = roleToLocal[IkDefaults.IMU_R_UA]

			val sortedByHmd = IntArray(k) { it }
			for (i in 0 until k - 1) {
				for (j in i + 1 until k) {
					if (hmdCosts[sortedByHmd[j]] < hmdCosts[sortedByHmd[i]]) {
						val tmp = sortedByHmd[i]
						sortedByHmd[i] = sortedByHmd[j]
						sortedByHmd[j] = tmp
					}
				}
			}
			val nTopHmd = min(4, k)

			var bestScore = 1e18
			val bestAssign = IntArray(k)
			val assign = IntArray(k) { -1 }
			val used = BooleanArray(k)
			var dfsNodes = 0
			var dfsAborted = false

			fun dfs(depth: Int, curSc: Double) {
				if (dfsAborted) return
				if ((++dfsNodes and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) {
					dfsAborted = true
					return
				}
				if (curSc >= bestScore) return
				if (depth == k) {
					bestScore = curSc
					System.arraycopy(assign, 0, bestAssign, 0, k)
					return
				}
				val rId = orderRoles[depth]
				val rL = roleToLocal[rId]
				val nCands = if (rId == IkDefaults.IMU_CHEST) nTopHmd else k
				for (ci in 0 until nCands) {
					val bi = if (rId == IkDefaults.IMU_CHEST) sortedByHmd[ci] else ci
					if (used[bi]) continue
					if (rId == IkDefaults.IMU_R_THIGH && bi < assign[lthL]) continue
					if (rId == IkDefaults.IMU_R_UA && bi < assign[luaL]) continue

					var addSc = 0.0
					when (rId) {
						IkDefaults.IMU_CHEST -> addSc += hmdCosts[bi] * 1.4

						IkDefaults.IMU_WAIST -> {
							val par = assign[chL]
							addSc += costMat[par * k + bi]
							if (uDotG[par * k + bi] > 0.02) addSc += 0.35
							if (uDotG[bi * k + par] < -0.02) addSc += 0.35
						}

						IkDefaults.IMU_HIP -> {
							val par = if (waL >= 0) assign[waL] else assign[chL]
							addSc += costMat[par * k + bi]
							if (uDotG[par * k + bi] > 0.02) addSc += 0.35
							if (uDotG[bi * k + par] < -0.02) addSc += 0.35
						}

						IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH -> {
							val par = assign[hpL]
							addSc += costMat[par * k + bi]
							if (uDotG[par * k + bi] > 0.02) addSc += 0.35
							if (uDotG[bi * k + par] < -0.02) addSc += 0.35
						}

						IkDefaults.IMU_L_SHIN -> {
							val par = assign[lthL]
							addSc += costMat[par * k + bi]
							if (uDotG[par * k + bi] > 0.02) addSc += 0.35
							if (uDotG[bi * k + par] < -0.02) addSc += 0.35
						}

						IkDefaults.IMU_R_SHIN -> {
							val par = assign[rthL]
							addSc += costMat[par * k + bi]
							if (uDotG[par * k + bi] > 0.02) addSc += 0.35
							if (uDotG[bi * k + par] < -0.02) addSc += 0.35
						}

						IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA -> {
							val par = assign[chL]
							addSc += costMat[par * k + bi]
							if (hasLhExc || hasRhExc) {
								val scL = if (hasLhExc) lhFits[bi].stdCm else 99.0
								val scR = if (hasRhExc) rhFits[bi].stdCm else 99.0
								addSc += 0.12 * min(30.0, min(scL, scR))
							}
						}
					}
					if (curSc + addSc >= bestScore) continue
					used[bi] = true
					assign[rL] = bi
					dfs(depth + 1, curSc + addSc)
					used[bi] = false
					assign[rL] = -1
				}
			}

			dfs(0, 0.0)
			if (dfsAborted) return null

			// 10. Precompute HMD yaw & right-axis trajectory for symmetry breaking
			pairWs.ensureTurnLock(ns)
			val xRightHmd = pairWs.xRightHmd
			for (s in 0 until ns) {
				val ro = s * 9
				val fx = -rhS[ro + 2]
				val fz = -rhS[ro + 8]
				val hn = hypot(fx, fz)
				val hy = if (hn >= 0.25) {
					atan2(-fx, -fz)
				} else if (-rhS[ro + 5] > 0.0) {
					atan2(rhS[ro + 1], rhS[ro + 7])
				} else {
					atan2(-rhS[ro + 1], -rhS[ro + 7])
				}
				xRightHmd[s * 3 + 0] = cos(hy)
				xRightHmd[s * 3 + 1] = 0.0
				xRightHmd[s * 3 + 2] = -sin(hy)
			}

			val bHip = bestAssign[hpL]
			val bCh = bestAssign[chL]
			val psiCh = hmdFits[bCh].th
			val psiHip = if (waL >= 0) {
				val bWa = bestAssign[waL]
				psiCh + pairFits[bCh * k + bWa].th + pairFits[bWa * k + bHip].th
			} else {
				psiCh + pairFits[bCh * k + bHip].th
			}

			// Turning L/R symmetry lock for legs
			val bThA = bestAssign[lthL]
			val bThB = bestAssign[rthL]
			val bShA = bestAssign[lshL]
			val bShB = bestAssign[rshL]
			val legEval = evalLegTurningLock(
				ns = ns,
				k = k,
				bHip = bHip,
				bThL = bThA,
				bThR = bThB,
				psiHip = psiHip,
				rS = rS,
				kS = kS,
				aS = aS,
				vS = vS,
				vhS = vhS,
				phS = phS,
				rhS = rhS,
				hyThr = hyThr,
				xRightHmd = xRightHmd,
				pairFits = pairFits,
				ws = pairWs,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			) ?: return null
			var wSignedCmOut = legEval.wSignedCm
			val snrLrOut = legEval.snrLr
			if (legEval.scoreBIsRight < 0.0) {
				bestAssign[lthL] = bThB
				bestAssign[rthL] = bThA
				bestAssign[lshL] = bShB
				bestAssign[rshL] = bShA
				wSignedCmOut = -wSignedCmOut
			}

			// Shoulder turning lock + active hand-sphere lock for arms (9T)
			var wUaCmOut = 0.0
			var snrUaOut = 0.0
			var armLrConfidentOut = false
			if (hasArms) {
				val bUaA = bestAssign[luaL]
				val bUaB = bestAssign[ruaL]
				val armEval = evalArmTurningLock(
					ns = ns,
					k = k,
					bCh = bCh,
					bUaL = bUaA,
					bUaR = bUaB,
					psiCh = psiCh,
					rS = rS,
					kS = kS,
					aS = aS,
					vS = vS,
					vhS = vhS,
					phS = phS,
					rhS = rhS,
					hyThr = hyThr,
					xRightHmd = xRightHmd,
					pairFits = pairFits,
					ws = pairWs,
					pacer = pacer,
					paceEpoch = paceEpoch,
					paceEpochSource = paceEpochSource,
				) ?: return null
				wUaCmOut = armEval.wUaCm
				snrUaOut = armEval.snrUa

				var handMarginAB = 0.0
				var minHandStd = 99.0
				if (hasLhExc) {
					handMarginAB += lhFits[bUaB].stdCm - lhFits[bUaA].stdCm
					minHandStd = min(minHandStd, min(lhFits[bUaA].stdCm, lhFits[bUaB].stdCm))
				}
				if (hasRhExc) {
					handMarginAB += rhFits[bUaA].stdCm - rhFits[bUaB].stdCm
					minHandStd = min(minHandStd, min(rhFits[bUaA].stdCm, rhFits[bUaB].stdCm))
				}
				val strongShoulderTurn = (snrUaOut >= SWAP_SNR_UA_MIN && abs(wUaCmOut) >= SWAP_W_UA_MIN_CM)
				val strongHandSphere = ((hasLhExc || hasRhExc) && minHandStd < 6.0 && abs(handMarginAB) > 0.5)
				armLrConfidentOut = strongShoulderTurn || strongHandSphere
				val swapArms = when {
					strongShoulderTurn -> wUaCmOut < 0.0
					strongHandSphere -> handMarginAB < 0.0
					else -> wUaCmOut < 0.0
				}
				if (swapArms) {
					bestAssign[luaL] = bUaB
					bestAssign[ruaL] = bUaA
					wUaCmOut = -wUaCmOut
				}
			}

			// 11. Build physics tree score definition (top-down anatomical edges matching DFS)
			val edgeUList = ArrayList<Int>(8)
			val edgeVList = ArrayList<Int>(8)
			val edgeGravList = ArrayList<Boolean>(8)
			if (waL >= 0) {
				edgeUList.add(chL)
				edgeVList.add(waL)
				edgeGravList.add(true)
				edgeUList.add(waL)
				edgeVList.add(hpL)
				edgeGravList.add(true)
			} else {
				edgeUList.add(chL)
				edgeVList.add(hpL)
				edgeGravList.add(true)
			}
			edgeUList.add(hpL)
			edgeVList.add(lthL)
			edgeGravList.add(true)
			edgeUList.add(hpL)
			edgeVList.add(rthL)
			edgeGravList.add(true)
			edgeUList.add(lthL)
			edgeVList.add(lshL)
			edgeGravList.add(true)
			edgeUList.add(rthL)
			edgeVList.add(rshL)
			edgeGravList.add(true)
			if (hasArms) {
				edgeUList.add(chL)
				edgeVList.add(luaL)
				edgeGravList.add(false)
				edgeUList.add(chL)
				edgeVList.add(ruaL)
				edgeGravList.add(false)
			}
			val nTreeEdges = edgeUList.size
			val treeEdgeU = IntArray(nTreeEdges) { edgeUList[it] }
			val treeEdgeV = IntArray(nTreeEdges) { edgeVList[it] }
			val treeEdgeGrav = BooleanArray(nTreeEdges) { edgeGravList[it] }

			val bestTreeScore = physTreeScore(
				aByRl = bestAssign,
				k = k,
				chL = chL,
				hasArms = hasArms,
				luaL = luaL,
				ruaL = ruaL,
				hasLhExc = hasLhExc,
				hasRhExc = hasRhExc,
				nTreeEdges = nTreeEdges,
				treeEdgeU = treeEdgeU,
				treeEdgeV = treeEdgeV,
				treeEdgeGrav = treeEdgeGrav,
				hmdCosts = hmdCosts,
				costMat = costMat,
				uDotG = uDotG,
				lhFits = lhFits,
				rhFits = rhFits,
			)

			// 12. Predicted role per blind tracker & BoneTiers
			val predictedRoles = IntArray(k)
			for (rl in 0 until k) {
				predictedRoles[bestAssign[rl]] = slots[rl]
			}
			val boneTiers = Array(k) { bi -> roleToBoneTier(predictedRoles[bi]) }

			// 13. Swap verification when assignedRoles is provided
			val swapCandidates = ArrayList<SwapCandidate>()
			var bestReportedGap = 0.0
			var bestReportedNormResDrop = 0.0
			var reportedAssignedTreeScore = Double.NaN
			var reportedSnrLr = snrLrOut
			var reportedWSignedCm = wSignedCmOut
			var reportedSnrUa = snrUaOut
			var reportedWUaCm = wUaCmOut

			if (assignedRoles != null && assignedRoles.size == k) {
				val swapMetrics = doubleArrayOf(
					bestReportedGap,
					bestReportedNormResDrop,
					reportedAssignedTreeScore,
					reportedSnrLr,
					reportedWSignedCm,
					reportedSnrUa,
					reportedWUaCm,
				)
				val verifyOk = verifyAssignedSwapCandidates(
					assignedRoles = assignedRoles,
					ns = ns,
					k = k,
					roleToLocal = roleToLocal,
					bestAssign = bestAssign,
					chL = chL,
					waL = waL,
					hpL = hpL,
					lthL = lthL,
					rthL = rthL,
					lshL = lshL,
					rshL = rshL,
					luaL = luaL,
					ruaL = ruaL,
					bCh = bCh,
					hasArms = hasArms,
					hasLhExc = hasLhExc,
					hasRhExc = hasRhExc,
					nTreeEdges = nTreeEdges,
					treeEdgeU = treeEdgeU,
					treeEdgeV = treeEdgeV,
					treeEdgeGrav = treeEdgeGrav,
					hmdFits = hmdFits,
					hmdCosts = hmdCosts,
					pairFits = pairFits,
					costMat = costMat,
					normResMat = normResMat,
					uDotG = uDotG,
					lhFits = lhFits,
					rhFits = rhFits,
					rS = rS,
					kS = kS,
					aS = aS,
					vS = vS,
					vhS = vhS,
					phS = phS,
					rhS = rhS,
					hyThr = hyThr,
					xRightHmd = xRightHmd,
					pairWs = pairWs,
					pacer = pacer,
					paceEpoch = paceEpoch,
					paceEpochSource = paceEpochSource,
					outSwapCandidates = swapCandidates,
					outMetrics7 = swapMetrics,
				)
				if (!verifyOk) return null
				bestReportedGap = swapMetrics[0]
				bestReportedNormResDrop = swapMetrics[1]
				reportedAssignedTreeScore = swapMetrics[2]
				reportedSnrLr = swapMetrics[3]
				reportedWSignedCm = swapMetrics[4]
				reportedSnrUa = swapMetrics[5]
				reportedWUaCm = swapMetrics[6]
			}

			val lrConfident = reportedSnrLr >= SNR_LR_CONFIDENT
			val promptMsg = if (!lrConfident) PROMPT_LOW_TURN else null

			val result = AutoIdResult(
				ok = true,
				topology = topology,
				predictedRoles = predictedRoles,
				boneTiers = boneTiers,
				lrConfident = lrConfident,
				armLrConfident = armLrConfidentOut,
				snrLr = reportedSnrLr,
				wSignedCm = reportedWSignedCm,
				snrUa = reportedSnrUa,
				wUaCm = reportedWUaCm,
				treeScore = bestTreeScore,
				promptMessage = promptMsg,
				swapCandidates = swapCandidates,
			)
			return SwapEvalResult(result, bestReportedGap, bestReportedNormResDrop, reportedAssignedTreeScore)
		}

		private fun physTreeScore(
			aByRl: IntArray,
			k: Int,
			chL: Int,
			hasArms: Boolean,
			luaL: Int,
			ruaL: Int,
			hasLhExc: Boolean,
			hasRhExc: Boolean,
			nTreeEdges: Int,
			treeEdgeU: IntArray,
			treeEdgeV: IntArray,
			treeEdgeGrav: BooleanArray,
			hmdCosts: DoubleArray,
			costMat: DoubleArray,
			uDotG: DoubleArray,
			lhFits: Array<HandFit>,
			rhFits: Array<HandFit>,
		): Double {
			val chB = aByRl[chL]
			var sVal = -1.5 * min(12.0, hmdCosts[chB])
			for (ei in 0 until nTreeEdges) {
				val bu = aByRl[treeEdgeU[ei]]
				val bv = aByRl[treeEdgeV[ei]]
				val cClamped = min(12.0, costMat[bu * k + bv])
				sVal -= 2.5 * ln1p(cClamped)
				if (treeEdgeGrav[ei] && uDotG[bu * k + bv] > 0.02) {
					sVal -= 0.50
				}
			}
			if (hasArms) {
				val luB = aByRl[luaL]
				val ruB = aByRl[ruaL]
				if (hasLhExc) sVal -= 0.30 * min(30.0, lhFits[luB].stdCm)
				if (hasRhExc) sVal -= 0.30 * min(30.0, rhFits[ruB].stdCm)
			}
			return sVal
		}

		private fun maxAffectedNormResDrop(
			aCur: IntArray,
			aAlt: IntArray,
			rlA: Int,
			rlB: Int,
			k: Int,
			chL: Int,
			nTreeEdges: Int,
			treeEdgeU: IntArray,
			treeEdgeV: IntArray,
			hmdFits: Array<HmdFit>,
			normResMat: DoubleArray,
		): Double {
			var maxDrop = -99.0
			if (rlA == chL || rlB == chL) {
				val hfCur = hmdFits[aCur[chL]]
				val hfAlt = hmdFits[aAlt[chL]]
				val nrCur = if (hfCur.ok) min(4.0, hfCur.normRes) else 4.0
				val nrAlt = if (hfAlt.ok) min(4.0, hfAlt.normRes) else 4.0
				maxDrop = max(maxDrop, nrCur - nrAlt)
			}
			for (ei in 0 until nTreeEdges) {
				val uL = treeEdgeU[ei]
				val vL = treeEdgeV[ei]
				if (uL == rlA || vL == rlA || uL == rlB || vL == rlB) {
					val nrCur = min(4.0, normResMat[aCur[uL] * k + aCur[vL]])
					val nrAlt = min(4.0, normResMat[aAlt[uL] * k + aAlt[vL]])
					maxDrop = max(maxDrop, nrCur - nrAlt)
				}
			}
			return if (maxDrop > -90.0) maxDrop else 0.0
		}

		private fun countGravityViolations(
			aByRl: IntArray,
			k: Int,
			nTreeEdges: Int,
			treeEdgeU: IntArray,
			treeEdgeV: IntArray,
			treeEdgeGrav: BooleanArray,
			uDotG: DoubleArray,
		): Int {
			var cnt = 0
			for (ei in 0 until nTreeEdges) {
				if (treeEdgeGrav[ei]) {
					val bu = aByRl[treeEdgeU[ei]]
					val bv = aByRl[treeEdgeV[ei]]
					if (uDotG[bu * k + bv] > 0.02) cnt++
					if (uDotG[bv * k + bu] < -0.02) cnt++
				}
			}
			return cnt
		}

		private fun verifyAssignedSwapCandidates(
			assignedRoles: IntArray,
			ns: Int,
			k: Int,
			roleToLocal: IntArray,
			bestAssign: IntArray,
			chL: Int,
			waL: Int,
			hpL: Int,
			lthL: Int,
			rthL: Int,
			lshL: Int,
			rshL: Int,
			luaL: Int,
			ruaL: Int,
			bCh: Int,
			hasArms: Boolean,
			hasLhExc: Boolean,
			hasRhExc: Boolean,
			nTreeEdges: Int,
			treeEdgeU: IntArray,
			treeEdgeV: IntArray,
			treeEdgeGrav: BooleanArray,
			hmdFits: Array<HmdFit>,
			hmdCosts: DoubleArray,
			pairFits: Array<PairFit>,
			costMat: DoubleArray,
			normResMat: DoubleArray,
			uDotG: DoubleArray,
			lhFits: Array<HandFit>,
			rhFits: Array<HandFit>,
			rS: Array<DoubleArray>,
			kS: Array<DoubleArray>,
			aS: Array<DoubleArray>,
			vS: Array<BooleanArray>,
			vhS: BooleanArray,
			phS: DoubleArray,
			rhS: DoubleArray,
			hyThr: Double,
			xRightHmd: DoubleArray,
			pairWs: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
			outSwapCandidates: ArrayList<SwapCandidate>,
			outMetrics7: DoubleArray,
		): Boolean {
			val invAssigned = IntArray(k) { -1 }
			var validAssigned = true
			for (bi in 0 until k) {
				val r = assignedRoles[bi]
				val rl = if (r in 0 until IkDefaults.NUM_IMUS) roleToLocal[r] else -1
				if (rl < 0 || invAssigned[rl] >= 0) {
					validAssigned = false
					break
				}
				invAssigned[rl] = bi
			}
			if (!validAssigned) return true

			val scAssigned = physTreeScore(
				aByRl = invAssigned,
				k = k,
				chL = chL,
				hasArms = hasArms,
				luaL = luaL,
				ruaL = ruaL,
				hasLhExc = hasLhExc,
				hasRhExc = hasRhExc,
				nTreeEdges = nTreeEdges,
				treeEdgeU = treeEdgeU,
				treeEdgeV = treeEdgeV,
				treeEdgeGrav = treeEdgeGrav,
				hmdCosts = hmdCosts,
				costMat = costMat,
				uDotG = uDotG,
				lhFits = lhFits,
				rhFits = rhFits,
			)
			outMetrics7[2] = scAssigned
			val gravViolAssigned = countGravityViolations(
				aByRl = invAssigned,
				k = k,
				nTreeEdges = nTreeEdges,
				treeEdgeU = treeEdgeU,
				treeEdgeV = treeEdgeV,
				treeEdgeGrav = treeEdgeGrav,
				uDotG = uDotG,
			)

			// Evaluate L/R turning locks directly on the assigned thigh & arm trackers
			val bHipUse = bestAssign[hpL]
			val psiHipUse = if (waL >= 0) {
				val bWaUse = bestAssign[waL]
				hmdFits[bCh].th + pairFits[bCh * k + bWaUse].th + pairFits[bWaUse * k + bHipUse].th
			} else {
				hmdFits[bCh].th + pairFits[bCh * k + bHipUse].th
			}
			val legAssignedEval = evalLegTurningLock(
				ns = ns,
				k = k,
				bHip = bHipUse,
				bThL = invAssigned[lthL],
				bThR = invAssigned[rthL],
				psiHip = psiHipUse,
				rS = rS,
				kS = kS,
				aS = aS,
				vS = vS,
				vhS = vhS,
				phS = phS,
				rhS = rhS,
				hyThr = hyThr,
				xRightHmd = xRightHmd,
				pairFits = pairFits,
				ws = pairWs,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			) ?: return false
			val reportedSnrLr = legAssignedEval.snrLr
			val reportedWSignedCm = legAssignedEval.wSignedCm
			outMetrics7[3] = reportedSnrLr
			outMetrics7[4] = reportedWSignedCm

			var reportedSnrUa = outMetrics7[5]
			var reportedWUaCm = outMetrics7[6]
			var armHandMarginAssigned = 0.0
			var armMinHandStd = 99.0
			if (hasArms) {
				val armAssignedEval = evalArmTurningLock(
					ns = ns,
					k = k,
					bCh = bCh,
					bUaL = invAssigned[luaL],
					bUaR = invAssigned[ruaL],
					psiCh = hmdFits[bCh].th,
					rS = rS,
					kS = kS,
					aS = aS,
					vS = vS,
					vhS = vhS,
					phS = phS,
					rhS = rhS,
					hyThr = hyThr,
					xRightHmd = xRightHmd,
					pairFits = pairFits,
					ws = pairWs,
					pacer = pacer,
					paceEpoch = paceEpoch,
					paceEpochSource = paceEpochSource,
				) ?: return false
				reportedSnrUa = armAssignedEval.snrUa
				reportedWUaCm = armAssignedEval.wUaCm
				outMetrics7[5] = reportedSnrUa
				outMetrics7[6] = reportedWUaCm
				if (hasLhExc) {
					armHandMarginAssigned += lhFits[invAssigned[ruaL]].stdCm - lhFits[invAssigned[luaL]].stdCm
					armMinHandStd = min(armMinHandStd, min(lhFits[invAssigned[luaL]].stdCm, lhFits[invAssigned[ruaL]].stdCm))
				}
				if (hasRhExc) {
					armHandMarginAssigned += rhFits[invAssigned[luaL]].stdCm - rhFits[invAssigned[ruaL]].stdCm
					armMinHandStd = min(armMinHandStd, min(rhFits[invAssigned[luaL]].stdCm, rhFits[invAssigned[ruaL]].stdCm))
				}
			}

			val sameThighPair = (
				(invAssigned[lthL] == bestAssign[lthL] && invAssigned[rthL] == bestAssign[rthL]) ||
					(invAssigned[lthL] == bestAssign[rthL] && invAssigned[rthL] == bestAssign[lthL])
				)
			val sameShinPair = (
				(invAssigned[lshL] == bestAssign[lshL] && invAssigned[rshL] == bestAssign[rshL]) ||
					(invAssigned[lshL] == bestAssign[rshL] && invAssigned[rshL] == bestAssign[lshL])
				)
			val sameArmPair = hasArms &&
				(
					(invAssigned[luaL] == bestAssign[luaL] && invAssigned[ruaL] == bestAssign[ruaL]) ||
						(invAssigned[luaL] == bestAssign[ruaL] && invAssigned[ruaL] == bestAssign[luaL])
					)

			// Decompose DFS permutation (invAssigned -> bestAssign) into disjoint cycles so cross-body
			// 2-cycles (e.g. CHEST<->L_SH) are tested directly while >=3-cycles never emit bogus pairs.
			val localToRole = IntArray(k) { -1 }
			for (r in 0 until IkDefaults.NUM_IMUS) {
				val rl = roleToLocal[r]
				if (rl in 0 until k) localToRole[rl] = r
			}
			val bestRlForB = IntArray(k) { -1 }
			for (rl in 0 until k) {
				val b = bestAssign[rl]
				if (b in 0 until k) bestRlForB[b] = rl
			}
			val permRl = IntArray(k) { rl ->
				val b = invAssigned[rl]
				if (b in 0 until k) bestRlForB[b] else -1
			}
			val inMultiCycle = BooleanArray(k)
			val visited = BooleanArray(k)
			val checkRoleA = IntArray(16)
			val checkRoleB = IntArray(16)
			var nCheckRoles = 0
			fun addCheckPair(r0: Int, r1: Int) {
				if (r0 < 0 || r1 < 0 || r0 == r1) return
				val ra = min(r0, r1)
				val rb = max(r0, r1)
				for (i in 0 until nCheckRoles) {
					if (checkRoleA[i] == ra && checkRoleB[i] == rb) return
				}
				if (nCheckRoles < checkRoleA.size) {
					checkRoleA[nCheckRoles] = ra
					checkRoleB[nCheckRoles] = rb
					nCheckRoles++
				}
			}
			val cycBuf = IntArray(k)
			for (rl in 0 until k) {
				if (visited[rl]) continue
				var cycLen = 0
				var cur = rl
				while (cur in 0 until k && !visited[cur]) {
					visited[cur] = true
					cycBuf[cycLen++] = cur
					cur = permRl[cur]
				}
				if (cycLen == 2) {
					addCheckPair(localToRole[cycBuf[0]], localToRole[cycBuf[1]])
				} else if (cycLen >= 3) {
					for (ci in 0 until cycLen) inMultiCycle[cycBuf[ci]] = true
				}
			}
			val legsMulti = inMultiCycle[lthL] || inMultiCycle[rthL] || inMultiCycle[lshL] || inMultiCycle[rshL]
			if (sameThighPair && sameShinPair && !legsMulti) {
				addCheckPair(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
				addCheckPair(IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN)
			}
			if (sameArmPair && !(inMultiCycle[luaL] || inMultiCycle[ruaL])) {
				addCheckPair(IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA)
			}
			val sameHipWaist = waL >= 0 &&
				(
					(invAssigned[hpL] == bestAssign[hpL] && invAssigned[waL] == bestAssign[waL]) ||
						(invAssigned[hpL] == bestAssign[waL] && invAssigned[waL] == bestAssign[hpL])
					)
			if (sameHipWaist && !(inMultiCycle[hpL] || inMultiCycle[waL])) {
				addCheckPair(IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST)
			}
			// Keep (L_TH, R_TH) before (L_SH, R_SH) when both are present for paired full-leg swap ordering.
			var idxThPair = -1
			var idxShPair = -1
			for (i in 0 until nCheckRoles) {
				if (checkRoleA[i] == IkDefaults.IMU_L_THIGH && checkRoleB[i] == IkDefaults.IMU_R_THIGH) idxThPair = i
				if (checkRoleA[i] == IkDefaults.IMU_L_SHIN && checkRoleB[i] == IkDefaults.IMU_R_SHIN) idxShPair = i
			}
			if (idxThPair >= 0 && idxShPair >= 0 && idxThPair > idxShPair) {
				val ta = checkRoleA[idxShPair]
				val tb = checkRoleB[idxShPair]
				checkRoleA[idxShPair] = checkRoleA[idxThPair]
				checkRoleB[idxShPair] = checkRoleB[idxThPair]
				checkRoleA[idxThPair] = ta
				checkRoleB[idxThPair] = tb
			}

			var bestReportedGap = outMetrics7[0]
			var bestReportedNormResDrop = outMetrics7[1]
			var lthRthTriggered = false
			val thighConfirmedSwapped = (reportedSnrLr >= SNR_LR_CONFIDENT && reportedWSignedCm < -SWAP_W_SIGNED_MIN_CM)
			val thighConfirmedRight = (reportedSnrLr >= SNR_LR_CONFIDENT && reportedWSignedCm > SWAP_W_SIGNED_MIN_CM)
			val shoulderConfirmedRight = (reportedSnrUa >= 12.0 && reportedWUaCm > SWAP_W_UA_MIN_CM)
			val shinsMatchBest = (invAssigned[lshL] == bestAssign[lshL] && invAssigned[rshL] == bestAssign[rshL])
			val candWork = invAssigned.copyOf()
			var kneeCrossAmbig = false
			if (sameThighPair && sameShinPair && !legsMulti) {
				System.arraycopy(invAssigned, 0, candWork, 0, k)
				candWork[lthL] = invAssigned[rthL]
				candWork[rthL] = invAssigned[lthL]
				val gapThPre = physTreeScore(
					aByRl = candWork,
					k = k,
					chL = chL,
					hasArms = hasArms,
					luaL = luaL,
					ruaL = ruaL,
					hasLhExc = hasLhExc,
					hasRhExc = hasRhExc,
					nTreeEdges = nTreeEdges,
					treeEdgeU = treeEdgeU,
					treeEdgeV = treeEdgeV,
					treeEdgeGrav = treeEdgeGrav,
					hmdCosts = hmdCosts,
					costMat = costMat,
					uDotG = uDotG,
					lhFits = lhFits,
					rhFits = rhFits,
				) -
					scAssigned
				System.arraycopy(invAssigned, 0, candWork, 0, k)
				candWork[lshL] = invAssigned[rshL]
				candWork[rshL] = invAssigned[lshL]
				val gapShPre = physTreeScore(
					aByRl = candWork,
					k = k,
					chL = chL,
					hasArms = hasArms,
					luaL = luaL,
					ruaL = ruaL,
					hasLhExc = hasLhExc,
					hasRhExc = hasRhExc,
					nTreeEdges = nTreeEdges,
					treeEdgeU = treeEdgeU,
					treeEdgeV = treeEdgeV,
					treeEdgeGrav = treeEdgeGrav,
					hmdCosts = hmdCosts,
					costMat = costMat,
					uDotG = uDotG,
					lhFits = lhFits,
					rhFits = rhFits,
				) -
					scAssigned
				kneeCrossAmbig = gapThPre >= SWAP_TREE_GAP_MIN &&
					gapShPre >= SWAP_TREE_GAP_MIN &&
					abs(gapThPre - gapShPre) < 0.15
			}
			for (ci in 0 until nCheckRoles) {
				val ra0 = checkRoleA[ci]
				val rb0 = checkRoleB[ci]
				val ra = min(ra0, rb0)
				val rb = max(ra0, rb0)
				val rlA = roleToLocal[ra]
				val rlB = roleToLocal[rb]
				if (rlA < 0 || rlB < 0) continue

				System.arraycopy(invAssigned, 0, candWork, 0, k)
				candWork[rlA] = invAssigned[rlB]
				candWork[rlB] = invAssigned[rlA]

				val scAlt = physTreeScore(
					aByRl = candWork,
					k = k,
					chL = chL,
					hasArms = hasArms,
					luaL = luaL,
					ruaL = ruaL,
					hasLhExc = hasLhExc,
					hasRhExc = hasRhExc,
					nTreeEdges = nTreeEdges,
					treeEdgeU = treeEdgeU,
					treeEdgeV = treeEdgeV,
					treeEdgeGrav = treeEdgeGrav,
					hmdCosts = hmdCosts,
					costMat = costMat,
					uDotG = uDotG,
					lhFits = lhFits,
					rhFits = rhFits,
				)
				val gap = scAlt - scAssigned
				val normResDrop = maxAffectedNormResDrop(
					aCur = invAssigned,
					aAlt = candWork,
					rlA = rlA,
					rlB = rlB,
					k = k,
					chL = chL,
					nTreeEdges = nTreeEdges,
					treeEdgeU = treeEdgeU,
					treeEdgeV = treeEdgeV,
					hmdFits = hmdFits,
					normResMat = normResMat,
				)

				var suppressedAmbig = false
				val label = "${roleLabel(ra)}<->${roleLabel(rb)}"
				if (ra == IkDefaults.IMU_L_THIGH && rb == IkDefaults.IMU_R_THIGH) {
					val lrLock = sameThighPair &&
						thighConfirmedSwapped &&
						gap >= SWAP_TURN_TREE_GAP_FLOOR
					if (kneeCrossAmbig) {
						if (lrLock) {
							lthRthTriggered = true
							val reason = "Turning L/R lock (snrLr=${"%.1f".format(reportedSnrLr)}, wSigned=${"%.1f".format(reportedWSignedCm)} cm, treeGap=${"%.2f".format(gap)})"
							outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
						} else {
							suppressedAmbig = true
						}
					} else {
						val treeSwap = gap >= SWAP_TREE_GAP_MIN &&
							normResDrop >= SWAP_NORM_RES_DROP_MIN &&
							!(thighConfirmedRight && !shinsMatchBest)
						if (lrLock || treeSwap) {
							lthRthTriggered = true
							val reason = if (lrLock) {
								"Turning L/R lock (snrLr=${"%.1f".format(reportedSnrLr)}, wSigned=${"%.1f".format(reportedWSignedCm)} cm, treeGap=${"%.2f".format(gap)})"
							} else {
								"Kinematic tree gap=${"%.2f".format(gap)}, normResDrop=${"%.2f".format(normResDrop)}"
							}
							outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
						}
					}
				} else if (ra == IkDefaults.IMU_L_SHIN && rb == IkDefaults.IMU_R_SHIN) {
					val pairedFullLegSwap = lthRthTriggered &&
						invAssigned[lshL] == bestAssign[rshL] &&
						invAssigned[rshL] == bestAssign[lshL]
					if (kneeCrossAmbig) {
						if (thighConfirmedRight && gap >= SWAP_TREE_GAP_MIN && normResDrop >= SWAP_NORM_RES_DROP_MIN) {
							val reason = "Turning-verified shin swap (snrLr=${"%.1f".format(reportedSnrLr)}, wSigned=${"%.1f".format(reportedWSignedCm)} cm, treeGap=${"%.2f".format(gap)})"
							outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
						} else {
							suppressedAmbig = true
						}
					} else {
						val treeSwap = gap >= SWAP_TREE_GAP_MIN &&
							normResDrop >= SWAP_NORM_RES_DROP_MIN &&
							!(lthRthTriggered && shinsMatchBest)
						if (treeSwap || pairedFullLegSwap) {
							val reason = if (pairedFullLegSwap) {
								"Paired full-leg L/R swap with thighs (snrLr=${"%.1f".format(reportedSnrLr)})"
							} else {
								"Kinematic tree gap=${"%.2f".format(gap)}, normResDrop=${"%.2f".format(normResDrop)}"
							}
							outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
						}
					}
				} else if (ra == IkDefaults.IMU_L_UA && rb == IkDefaults.IMU_R_UA) {
					val shoulderLock = sameArmPair &&
						reportedSnrUa >= SWAP_SNR_UA_MIN &&
						reportedWUaCm < -SWAP_W_UA_MIN_CM &&
						gap >= SWAP_TURN_TREE_GAP_FLOOR
					val handSphereLock = sameArmPair &&
						!shoulderConfirmedRight &&
						(hasLhExc || hasRhExc) &&
						armMinHandStd < 6.0 &&
						armHandMarginAssigned < -0.5 &&
						gap >= 0.35 &&
						normResDrop >= SWAP_ARM_HAND_NORM_DROP_MIN
					if (shoulderLock || handSphereLock) {
						val reason = if (shoulderLock) {
							"Shoulder turning lock (snrUa=${"%.1f".format(reportedSnrUa)}, wUa=${"%.1f".format(reportedWUaCm)} cm, treeGap=${"%.2f".format(gap)})"
						} else {
							"Active hand-sphere L/R mismatch (minStd=${"%.2f".format(armMinHandStd)} cm, treeGap=${"%.2f".format(gap)})"
						}
						outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
					}
				} else if (ra == IkDefaults.IMU_HIP && rb == IkDefaults.IMU_WAIST) {
					val gravImproved = countGravityViolations(
						aByRl = candWork,
						k = k,
						nTreeEdges = nTreeEdges,
						treeEdgeU = treeEdgeU,
						treeEdgeV = treeEdgeV,
						treeEdgeGrav = treeEdgeGrav,
						uDotG = uDotG,
					) < gravViolAssigned
					if ((gap >= SWAP_TREE_GAP_MIN && normResDrop >= SWAP_NORM_RES_DROP_MIN) ||
						(gap >= SWAP_HIP_WAIST_GAP_MIN && gravImproved)
					) {
						val reason = "Kinematic tree gap=${"%.2f".format(gap)}, normResDrop=${"%.2f".format(normResDrop)}, gravImproved=$gravImproved"
						outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
					}
				} else {
					val gravImproved = countGravityViolations(
						aByRl = candWork,
						k = k,
						nTreeEdges = nTreeEdges,
						treeEdgeU = treeEdgeU,
						treeEdgeV = treeEdgeV,
						treeEdgeGrav = treeEdgeGrav,
						uDotG = uDotG,
					) < gravViolAssigned
					val clearDrop = gap >= SWAP_TREE_GAP_MIN && normResDrop >= SWAP_NORM_RES_DROP_MIN
					val strongGapConfirm = gap >= SWAP_STRONG_TREE_GAP_MIN &&
						(normResDrop >= SWAP_STRONG_NORM_RES_DROP_MIN || gravImproved)
					if (clearDrop || strongGapConfirm) {
						val reason = "Kinematic tree gap=${"%.2f".format(gap)}, normResDrop=${"%.2f".format(normResDrop)}"
						outSwapCandidates.add(SwapCandidate(ra, rb, label, gap, reason))
					}
				}
				if (!suppressedAmbig && gap > bestReportedGap) {
					bestReportedGap = gap
					bestReportedNormResDrop = normResDrop
				}
			}

			if (outSwapCandidates.size > 1) {
				outSwapCandidates.sortByDescending { it.gapScore }
			}
			outMetrics7[0] = bestReportedGap
			outMetrics7[1] = bestReportedNormResDrop
			return true
		}

		private fun evalLegTurningLock(
			ns: Int,
			k: Int,
			bHip: Int,
			bThL: Int,
			bThR: Int,
			psiHip: Double,
			rS: Array<DoubleArray>,
			kS: Array<DoubleArray>,
			aS: Array<DoubleArray>,
			vS: Array<BooleanArray>,
			vhS: BooleanArray,
			phS: DoubleArray,
			rhS: DoubleArray,
			hyThr: Double,
			xRightHmd: DoubleArray,
			pairFits: Array<PairFit>,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): LrLockEval? {
			ws.ensureTurnLock(ns)
			val fitHipL = pairFits[bHip * k + bThL]
			val fitHipR = pairFits[bHip * k + bThR]
			val psiThL = psiHip + fitHipL.th
			val psiThR = psiHip + fitHipR.th

			val cHip = cos(psiHip)
			val sHip = sin(psiHip)
			val cL = cos(psiThL)
			val sL = sin(psiThL)
			val cR = cos(psiThR)
			val sR = sin(psiThR)

			val rHipArr = rS[bHip]
			val kHipArr = kS[bHip]
			val aLArr = aS[bThL]
			val kLArr = kS[bThL]
			val aRArr = aS[bThR]
			val kRArr = kS[bThR]
			val vHip = vS[bHip]
			val vL = vS[bThL]
			val vR = vS[bThR]

			val mLeg = ws.lockMaskA
			val upLeg = ws.lockMaskB
			upLeg.fill(false, 0, ns)
			var nMLeg = 0
			var nUpLeg = 0
			for (s in 0 until ns) {
				if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val m = vhS[s] && vHip[s] && vL[s] && vR[s]
				mLeg[s] = m
				if (m) {
					nMLeg++
					val phy = phS[s * 3 + 1]
					val rhY = rhS[s * 9 + 4]
					if (phy >= hyThr && rhY >= HMD_UPRIGHT_Y_MIN) {
						upLeg[s] = true
						nUpLeg++
					}
				}
			}

			val useMask = if (nUpLeg >= 12) upLeg else mLeg
			val useCount = if (nUpLeg >= 12) nUpLeg else nMLeg
			var xr0 = 1.0
			var xr1 = 0.0
			var xr2 = 0.0
			if (useCount >= 12) {
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				for (s in 0 until ns) {
					if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					if (!useMask[s]) continue
					val po = s * 3
					val hx = xRightHmd[po + 0]
					val hz = xRightHmd[po + 2]
					val ro = s * 9
					// (Ry(psiHip) * R_hip)^T * x_right_hmd = R_hip^T * (Ry(-psiHip) * x_right_hmd)
					val rx = cHip * hx - sHip * hz
					val rz = sHip * hx + cHip * hz
					sx += rHipArr[ro + 0] * rx + rHipArr[ro + 6] * rz
					sy += rHipArr[ro + 1] * rx + rHipArr[ro + 7] * rz
					sz += rHipArr[ro + 2] * rx + rHipArr[ro + 8] * rz
				}
				val nrm = sqrt(sx * sx + sy * sy + sz * sz)
				if (nrm > 1e-6) {
					xr0 = sx / nrm
					xr1 = sy / nrm
					xr2 = sz / nrm
				}
			}

			val sUDot = (fitHipR.uiX - fitHipL.uiX) *
				xr0 +
				(fitHipR.uiY - fitHipL.uiY) *
				xr1 +
				(fitHipR.uiZ - fitHipL.uiZ) *
				xr2

			val gVec = ws.lockGVec
			val yDiff = ws.lockYDiff
			val validIdx = ws.lockValidIdx
			var nValid = 0
			for (s in 0 until ns) {
				if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				if (!mLeg[s]) continue
				val ro = s * 9
				var kf2 = 0.0
				for (c in 0 until 9) {
					val v = kHipArr[ro + c]
					kf2 += v * v
				}
				if (kf2 <= 0.25) continue

				// g = (Ry(psiHip) * kHip) * xHipRight
				val gxL = kHipArr[ro + 0] * xr0 + kHipArr[ro + 1] * xr1 + kHipArr[ro + 2] * xr2
				val gyL = kHipArr[ro + 3] * xr0 + kHipArr[ro + 4] * xr1 + kHipArr[ro + 5] * xr2
				val gzL = kHipArr[ro + 6] * xr0 + kHipArr[ro + 7] * xr1 + kHipArr[ro + 8] * xr2
				val go = nValid * 3
				gVec[go + 0] = cHip * gxL + sHip * gzL
				gVec[go + 1] = gyL
				gVec[go + 2] = -sHip * gxL + cHip * gzL

				val ao = s * 3
				val pAxL = aLArr[ao + 0] + kLArr[ro + 0] * fitHipL.ujX + kLArr[ro + 1] * fitHipL.ujY + kLArr[ro + 2] * fitHipL.ujZ
				val pAyL = aLArr[ao + 1] + kLArr[ro + 3] * fitHipL.ujX + kLArr[ro + 4] * fitHipL.ujY + kLArr[ro + 5] * fitHipL.ujZ
				val pAzL = aLArr[ao + 2] + kLArr[ro + 6] * fitHipL.ujX + kLArr[ro + 7] * fitHipL.ujY + kLArr[ro + 8] * fitHipL.ujZ
				val pAxW = cL * pAxL + sL * pAzL
				val pAzW = -sL * pAxL + cL * pAzL

				val pBxL = aRArr[ao + 0] + kRArr[ro + 0] * fitHipR.ujX + kRArr[ro + 1] * fitHipR.ujY + kRArr[ro + 2] * fitHipR.ujZ
				val pByL = aRArr[ao + 1] + kRArr[ro + 3] * fitHipR.ujX + kRArr[ro + 4] * fitHipR.ujY + kRArr[ro + 5] * fitHipR.ujZ
				val pBzL = aRArr[ao + 2] + kRArr[ro + 6] * fitHipR.ujX + kRArr[ro + 7] * fitHipR.ujY + kRArr[ro + 8] * fitHipR.ujZ
				val pBxW = cR * pBxL + sR * pBzL
				val pBzW = -sR * pBxL + cR * pBzL

				yDiff[go + 0] = pBxW - pAxW
				yDiff[go + 1] = pByL - pAyL
				yDiff[go + 2] = pBzW - pAzW
				validIdx[nValid++] = s
			}

			var wSigned = 0.0
			var snrLr = 0.0
			if (nValid >= 10) {
				val resBuf = ws.lockResBuf
				val wWt = ws.lockWWt
				wWt.fill(1.0, 0, nValid)
				var gSumSq = 0.0
				for (m in 0 until nValid) {
					val mo = m * 3
					gSumSq += gVec[mo + 0] *
						gVec[mo + 0] +
						gVec[mo + 1] *
						gVec[mo + 1] +
						gVec[mo + 2] *
						gVec[mo + 2]
				}
				for (iter in 0 until 5) {
					if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					var num = 0.0
					var den = 1e-6
					for (m in 0 until nValid) {
						val mo = m * 3
						val gx = gVec[mo + 0]
						val gy = gVec[mo + 1]
						val gz = gVec[mo + 2]
						val yx = yDiff[mo + 0]
						val yy = yDiff[mo + 1]
						val yz = yDiff[mo + 2]
						val wt = wWt[m]
						num += wt * (gx * yx + gy * yy + gz * yz)
						den += wt * (gx * gx + gy * gy + gz * gz)
					}
					wSigned = num / den
					for (m in 0 until nValid) {
						val mo = m * 3
						val rx = yDiff[mo + 0] - wSigned * gVec[mo + 0]
						val ry = yDiff[mo + 1] - wSigned * gVec[mo + 1]
						val rz = yDiff[mo + 2] - wSigned * gVec[mo + 2]
						val rn = sqrt(rx * rx + ry * ry + rz * rz)
						resBuf[m] = rn
						wWt[m] = 1.0 / max(0.5, rn)
					}
				}
				val medRes = IkMath.medianInPlace(resBuf, nValid)
				snrLr = abs(wSigned) * sqrt(gSumSq) / max(0.3, medRes)
			}

			val scoreBIsRight = if (abs(wSigned) > 1e-3) wSigned else sUDot
			return LrLockEval(
				wSignedCm = wSigned * 100.0,
				sUDotCm = sUDot * 100.0,
				snrLr = snrLr,
				scoreBIsRight = scoreBIsRight,
			)
		}

		private fun evalArmTurningLock(
			ns: Int,
			k: Int,
			bCh: Int,
			bUaL: Int,
			bUaR: Int,
			psiCh: Double,
			rS: Array<DoubleArray>,
			kS: Array<DoubleArray>,
			aS: Array<DoubleArray>,
			vS: Array<BooleanArray>,
			vhS: BooleanArray,
			phS: DoubleArray,
			rhS: DoubleArray,
			hyThr: Double,
			xRightHmd: DoubleArray,
			pairFits: Array<PairFit>,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): UaLockEval? {
			ws.ensureTurnLock(ns)
			val fitChL = pairFits[bCh * k + bUaL]
			val fitChR = pairFits[bCh * k + bUaR]
			val psiUaL = psiCh + fitChL.th
			val psiUaR = psiCh + fitChR.th

			val cCh = cos(psiCh)
			val sCh = sin(psiCh)
			val cL = cos(psiUaL)
			val sL = sin(psiUaL)
			val cR = cos(psiUaR)
			val sR = sin(psiUaR)

			val rChArr = rS[bCh]
			val kChArr = kS[bCh]
			val aLArr = aS[bUaL]
			val kLArr = kS[bUaL]
			val aRArr = aS[bUaR]
			val kRArr = kS[bUaR]
			val vCh = vS[bCh]
			val vL = vS[bUaL]
			val vR = vS[bUaR]

			val mCh = ws.lockMaskA
			val upCh = ws.lockMaskB
			upCh.fill(false, 0, ns)
			var nMCh = 0
			var nUpCh = 0
			for (s in 0 until ns) {
				if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val m = vhS[s] && vCh[s] && vL[s] && vR[s]
				mCh[s] = m
				if (m) {
					nMCh++
					val phy = phS[s * 3 + 1]
					val rhY = rhS[s * 9 + 4]
					if (phy >= hyThr && rhY >= HMD_UPRIGHT_Y_MIN) {
						upCh[s] = true
						nUpCh++
					}
				}
			}

			val useMask = if (nUpCh >= 12) upCh else mCh
			val useCount = if (nUpCh >= 12) nUpCh else nMCh
			var xr0 = 1.0
			var xr1 = 0.0
			var xr2 = 0.0
			if (useCount >= 12) {
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				for (s in 0 until ns) {
					if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					if (!useMask[s]) continue
					val po = s * 3
					val hx = xRightHmd[po + 0]
					val hz = xRightHmd[po + 2]
					val ro = s * 9
					val rx = cCh * hx - sCh * hz
					val rz = sCh * hx + cCh * hz
					sx += rChArr[ro + 0] * rx + rChArr[ro + 6] * rz
					sy += rChArr[ro + 1] * rx + rChArr[ro + 7] * rz
					sz += rChArr[ro + 2] * rx + rChArr[ro + 8] * rz
				}
				val nrm = sqrt(sx * sx + sy * sy + sz * sz)
				if (nrm > 1e-6) {
					xr0 = sx / nrm
					xr1 = sy / nrm
					xr2 = sz / nrm
				}
			}

			val uUaDot = (fitChR.uiX - fitChL.uiX) *
				xr0 +
				(fitChR.uiY - fitChL.uiY) *
				xr1 +
				(fitChR.uiZ - fitChL.uiZ) *
				xr2

			val gVec = ws.lockGVec
			val yDiff = ws.lockYDiff
			var nValid = 0
			for (s in 0 until ns) {
				if ((s and 63) == 0 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				if (!mCh[s]) continue
				val ro = s * 9
				var kf2 = 0.0
				for (c in 0 until 9) {
					val v = kChArr[ro + c]
					kf2 += v * v
				}
				if (kf2 <= 0.25) continue

				val gxL = kChArr[ro + 0] * xr0 + kChArr[ro + 1] * xr1 + kChArr[ro + 2] * xr2
				val gyL = kChArr[ro + 3] * xr0 + kChArr[ro + 4] * xr1 + kChArr[ro + 5] * xr2
				val gzL = kChArr[ro + 6] * xr0 + kChArr[ro + 7] * xr1 + kChArr[ro + 8] * xr2
				val go = nValid * 3
				gVec[go + 0] = cCh * gxL + sCh * gzL
				gVec[go + 1] = gyL
				gVec[go + 2] = -sCh * gxL + cCh * gzL

				val ao = s * 3
				val pAxL = aLArr[ao + 0] + kLArr[ro + 0] * fitChL.ujX + kLArr[ro + 1] * fitChL.ujY + kLArr[ro + 2] * fitChL.ujZ
				val pAyL = aLArr[ao + 1] + kLArr[ro + 3] * fitChL.ujX + kLArr[ro + 4] * fitChL.ujY + kLArr[ro + 5] * fitChL.ujZ
				val pAzL = aLArr[ao + 2] + kLArr[ro + 6] * fitChL.ujX + kLArr[ro + 7] * fitChL.ujY + kLArr[ro + 8] * fitChL.ujZ
				val pAxW = cL * pAxL + sL * pAzL
				val pAzW = -sL * pAxL + cL * pAzL

				val pBxL = aRArr[ao + 0] + kRArr[ro + 0] * fitChR.ujX + kRArr[ro + 1] * fitChR.ujY + kRArr[ro + 2] * fitChR.ujZ
				val pByL = aRArr[ao + 1] + kRArr[ro + 3] * fitChR.ujX + kRArr[ro + 4] * fitChR.ujY + kRArr[ro + 5] * fitChR.ujZ
				val pBzL = aRArr[ao + 2] + kRArr[ro + 6] * fitChR.ujX + kRArr[ro + 7] * fitChR.ujY + kRArr[ro + 8] * fitChR.ujZ
				val pBxW = cR * pBxL + sR * pBzL
				val pBzW = -sR * pBxL + cR * pBzL

				yDiff[go + 0] = pBxW - pAxW
				yDiff[go + 1] = pByL - pAyL
				yDiff[go + 2] = pBzW - pAzW
				nValid++
			}

			var wUa = 0.0
			var snrUa = 0.0
			if (nValid >= 10) {
				val resBuf = ws.lockResBuf
				val wWt = ws.lockWWt
				wWt.fill(1.0, 0, nValid)
				var gSumSq = 0.0
				for (m in 0 until nValid) {
					val mo = m * 3
					gSumSq += gVec[mo + 0] *
						gVec[mo + 0] +
						gVec[mo + 1] *
						gVec[mo + 1] +
						gVec[mo + 2] *
						gVec[mo + 2]
				}
				for (iter in 0 until 5) {
					if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					var num = 0.0
					var den = 1e-6
					for (m in 0 until nValid) {
						val mo = m * 3
						val gx = gVec[mo + 0]
						val gy = gVec[mo + 1]
						val gz = gVec[mo + 2]
						val yx = yDiff[mo + 0]
						val yy = yDiff[mo + 1]
						val yz = yDiff[mo + 2]
						val wt = wWt[m]
						num += wt * (gx * yx + gy * yy + gz * yz)
						den += wt * (gx * gx + gy * gy + gz * gz)
					}
					wUa = num / den
					for (m in 0 until nValid) {
						val mo = m * 3
						val rx = yDiff[mo + 0] - wUa * gVec[mo + 0]
						val ry = yDiff[mo + 1] - wUa * gVec[mo + 1]
						val rz = yDiff[mo + 2] - wUa * gVec[mo + 2]
						val rn = sqrt(rx * rx + ry * ry + rz * rz)
						resBuf[m] = rn
						wWt[m] = 1.0 / max(0.5, rn)
					}
				}
				val medRes = IkMath.medianInPlace(resBuf, nValid)
				snrUa = abs(wUa) * sqrt(gSumSq) / max(0.3, medRes)
			}

			val wUaSig = if (abs(wUa) > 1e-3) wUa else uUaDot
			return UaLockEval(
				wUaCm = wUaSig * 100.0,
				snrUa = snrUa,
			)
		}

		private fun fitPairCoupling(
			ns: Int,
			ai: DoubleArray,
			ki: DoubleArray,
			aj: DoubleArray,
			kj: DoubleArray,
			vi: BooleanArray,
			vj: BooleanArray,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): PairFit? {
			ws.ensurePairIndex(ns)
			val rawIdx = ws.rawIdx
			var nRaw = 0
			for (s in 0 until ns) {
				if (vi[s] && vj[s]) rawIdx[nRaw++] = s
			}
			if (nRaw < MIN_FIT_SAMPLES) {
				return PairFit(false, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
			}

			val actIdx = ws.actIdx
			var nAct = 0
			for (idxPos in 0 until nRaw) {
				val s = rawIdx[idxPos]
				val ao = s * 3
				val ko = s * 9
				val na1 = ai[ao + 0] * ai[ao + 0] + ai[ao + 1] * ai[ao + 1] + ai[ao + 2] * ai[ao + 2]
				val na2 = aj[ao + 0] * aj[ao + 0] + aj[ao + 1] * aj[ao + 1] + aj[ao + 2] * aj[ao + 2]
				var fk1 = 0.0
				var fk2 = 0.0
				for (c in 0 until 9) {
					val v1 = ki[ko + c]
					val v2 = kj[ko + c]
					fk1 += v1 * v1
					fk2 += v2 * v2
				}
				val eSig = max(sqrt(na1 + na2), 0.15 * sqrt(max(fk1, fk2)))
				if (eSig > 0.25) actIdx[nAct++] = s
			}

			val useSrc = if (nAct >= MIN_FIT_SAMPLES) actIdx else rawIdx
			val useCount = if (nAct >= MIN_FIT_SAMPLES) nAct else nRaw
			val m: Int
			val idx: IntArray
			if (useCount > MAX_PAIR_FIT_SAMPLES) {
				m = MAX_PAIR_FIT_SAMPLES
				idx = ws.subIdx
				for (q in 0 until m) {
					idx[q] = useSrc[(q.toLong() * (useCount - 1) / (MAX_PAIR_FIT_SAMPLES - 1)).toInt()]
				}
			} else {
				m = useCount
				idx = useSrc
			}

			val lam = 0.02 * m
			val out = solve6DofYawCoupling(
				m = m,
				idx = idx,
				a1Src = ai,
				k1Src = ki,
				a2Src = aj,
				k2Src = kj,
				lam = lam,
				leverMax1 = 0.45,
				leverMax2 = 0.45,
				dScaleBase = 0.20,
				dScaleSlope = 0.20,
				isHmd = false,
				ws = ws,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			) ?: return null
			val uSum = hypot3(out[2], out[3], out[4]) + hypot3(out[5], out[6], out[7])
			return PairFit(
				ok = true,
				rms = out[0],
				normRes = out[1],
				uiX = out[2],
				uiY = out[3],
				uiZ = out[4],
				ujX = out[5],
				ujY = out[6],
				ujZ = out[7],
				uSum = uSum,
				th = out[8],
			)
		}

		private fun fitHmdCoupling(
			ns: Int,
			aHmd: DoubleArray,
			kHmd: DoubleArray,
			aj: DoubleArray,
			kj: DoubleArray,
			vHmd: BooleanArray,
			vj: BooleanArray,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): HmdFit? {
			ws.ensurePairIndex(ns)
			val rawIdx = ws.rawIdx
			var nRaw = 0
			for (s in 0 until ns) {
				if (vHmd[s] && vj[s]) rawIdx[nRaw++] = s
			}
			if (nRaw < MIN_FIT_SAMPLES) {
				return HmdFit(false, 99.0, 9.9, 0.0, 0.0, 0.0, 0.0)
			}

			val actIdx = ws.actIdx
			var nAct = 0
			for (idxPos in 0 until nRaw) {
				val s = rawIdx[idxPos]
				val ao = s * 3
				val ko = s * 9
				val nah = sqrt(aHmd[ao + 0] * aHmd[ao + 0] + aHmd[ao + 1] * aHmd[ao + 1] + aHmd[ao + 2] * aHmd[ao + 2])
				var fkh = 0.0
				var fkj = 0.0
				for (c in 0 until 9) {
					val v1 = kHmd[ko + c]
					val v2 = kj[ko + c]
					fkh += v1 * v1
					fkj += v2 * v2
				}
				val eSig = max(nah, 0.15 * sqrt(max(fkh, fkj)))
				if (eSig > 0.25) actIdx[nAct++] = s
			}

			val useSrc = if (nAct >= MIN_FIT_SAMPLES) actIdx else rawIdx
			val useCount = if (nAct >= MIN_FIT_SAMPLES) nAct else nRaw
			val m: Int
			val idx: IntArray
			if (useCount > MAX_PAIR_FIT_SAMPLES) {
				m = MAX_PAIR_FIT_SAMPLES
				idx = ws.subIdx
				for (q in 0 until m) {
					idx[q] = useSrc[(q.toLong() * (useCount - 1) / (MAX_PAIR_FIT_SAMPLES - 1)).toInt()]
				}
			} else {
				m = useCount
				idx = useSrc
			}

			val lam = 0.03 * m
			val out = solve6DofYawCoupling(
				m = m,
				idx = idx,
				a1Src = aHmd,
				k1Src = kHmd,
				a2Src = aj,
				k2Src = kj,
				lam = lam,
				leverMax1 = 0.35,
				leverMax2 = 0.35,
				dScaleBase = 0.25,
				dScaleSlope = 0.25,
				isHmd = true,
				ws = ws,
				pacer = pacer,
				paceEpoch = paceEpoch,
				paceEpochSource = paceEpochSource,
			) ?: return null
			return HmdFit(
				ok = true,
				rms = out[0],
				normRes = out[1],
				uHmdX = out[2],
				uHmdY = out[3],
				uHmdZ = out[4],
				th = out[8],
			)
		}

		private fun solve6DofYawCoupling(
			m: Int,
			idx: IntArray,
			a1Src: DoubleArray,
			k1Src: DoubleArray,
			a2Src: DoubleArray,
			k2Src: DoubleArray,
			lam: Double,
			leverMax1: Double,
			leverMax2: Double,
			dScaleBase: Double,
			dScaleSlope: Double,
			isHmd: Boolean,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): DoubleArray? {
			ws.ensurePairSamples(m)
			val ata = ws.ata
			val aty = ws.aty
			val lFlat = ws.lFlat
			val uCur = ws.uCur
			val bestU = ws.bestU
			val aRow = ws.aRow

			val p1x = ws.p1x
			val p1z = ws.p1z
			val p2x = ws.p2x
			val p2z = ws.p2z

			var bestCost = 1e18
			var bestTh = 0.0

			// 18-yaw coarse grid + 6x6 ridge
			for (ti in 0 until N_YAW_GRID) {
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val c = COS_GRID[ti]
				val s = SIN_GRID[ti]
				ata.fill(0.0)
				aty.fill(0.0)
				for (i in 0 until 6) ata[i * 6 + i] = lam

				for (p in 0 until m) {
					if ((p and 255) == 255 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					val fIdx = idx[p]
					val ao = fIdx * 3
					val ko = fIdx * 9

					val a10 = a1Src[ao + 0]
					val a11 = a1Src[ao + 1]
					val a12 = a1Src[ao + 2]
					val a20 = a2Src[ao + 0]
					val a21 = a2Src[ao + 1]
					val a22 = a2Src[ao + 2]
					val y0 = (c * a20 + s * a22) - a10
					val y1 = a21 - a11
					val y2 = (-s * a20 + c * a22) - a12

					// Row 0..2 of 3x6 matrix A = [k1, -R_y(th) * k2]
					aRow[0] = k1Src[ko + 0]
					aRow[1] = k1Src[ko + 1]
					aRow[2] = k1Src[ko + 2]
					aRow[6] = k1Src[ko + 3]
					aRow[7] = k1Src[ko + 4]
					aRow[8] = k1Src[ko + 5]
					aRow[12] = k1Src[ko + 6]
					aRow[13] = k1Src[ko + 7]
					aRow[14] = k1Src[ko + 8]

					aRow[3] = -(c * k2Src[ko + 0] + s * k2Src[ko + 6])
					aRow[4] = -(c * k2Src[ko + 1] + s * k2Src[ko + 7])
					aRow[5] = -(c * k2Src[ko + 2] + s * k2Src[ko + 8])

					aRow[9] = -k2Src[ko + 3]
					aRow[10] = -k2Src[ko + 4]
					aRow[11] = -k2Src[ko + 5]

					aRow[15] = -(-s * k2Src[ko + 0] + c * k2Src[ko + 6])
					aRow[16] = -(-s * k2Src[ko + 1] + c * k2Src[ko + 7])
					aRow[17] = -(-s * k2Src[ko + 2] + c * k2Src[ko + 8])

					for (r in 0 until 6) {
						val a0 = aRow[r]
						val a1v = aRow[6 + r]
						val a2v = aRow[12 + r]
						aty[r] += a0 * y0 + a1v * y1 + a2v * y2
						for (col in r until 6) {
							ata[r * 6 + col] += a0 * aRow[col] + a1v * aRow[6 + col] + a2v * aRow[12 + col]
						}
					}
				}
				for (r in 0 until 6) {
					for (col in 0 until r) ata[r * 6 + col] = ata[col * 6 + r]
				}
				IkMath.solveSpdCholeskyInPlace(6, ata, aty, uCur, lFlat)
				clampLeverVec3(uCur, 0, leverMax1)
				clampLeverVec3(uCur, 3, leverMax2)

				var sumRes2 = 0.0
				for (p in 0 until m) {
					if ((p and 255) == 255 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					val fIdx = idx[p]
					val ao = fIdx * 3
					val ko = fIdx * 9
					val a1x = a1Src[ao + 0] + k1Src[ko + 0] * uCur[0] + k1Src[ko + 1] * uCur[1] + k1Src[ko + 2] * uCur[2]
					val a1y = a1Src[ao + 1] + k1Src[ko + 3] * uCur[0] + k1Src[ko + 4] * uCur[1] + k1Src[ko + 5] * uCur[2]
					val a1z = a1Src[ao + 2] + k1Src[ko + 6] * uCur[0] + k1Src[ko + 7] * uCur[1] + k1Src[ko + 8] * uCur[2]

					val p2xL = a2Src[ao + 0] + k2Src[ko + 0] * uCur[3] + k2Src[ko + 1] * uCur[4] + k2Src[ko + 2] * uCur[5]
					val p2yL = a2Src[ao + 1] + k2Src[ko + 3] * uCur[3] + k2Src[ko + 4] * uCur[4] + k2Src[ko + 5] * uCur[5]
					val p2zL = a2Src[ao + 2] + k2Src[ko + 6] * uCur[3] + k2Src[ko + 7] * uCur[4] + k2Src[ko + 8] * uCur[5]

					val dx = (c * p2xL + s * p2zL) - a1x
					val dy = p2yL - a1y
					val dz = (-s * p2xL + c * p2zL) - a1z
					sumRes2 += dx * dx + dy * dy + dz * dz
				}
				val cost = sumRes2 / m
				if (cost < bestCost) {
					bestCost = cost
					bestTh = TH_GRID[ti]
					System.arraycopy(uCur, 0, bestU, 0, 6)
				}
			}

			// 4x Cauchy-4 IRLS + zero-alloc huber2dYawAlignInto
			var th = bestTh
			System.arraycopy(bestU, 0, uCur, 0, 6)
			val cwArr = ws.cwArr

			for (iter in 0 until 4) {
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val c = cos(th)
				val s = sin(th)
				for (p in 0 until m) {
					if ((p and 255) == 255 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					val fIdx = idx[p]
					val ao = fIdx * 3
					val ko = fIdx * 9

					val a10 = a1Src[ao + 0]
					val a11 = a1Src[ao + 1]
					val a12 = a1Src[ao + 2]
					val a20 = a2Src[ao + 0]
					val a21 = a2Src[ao + 1]
					val a22 = a2Src[ao + 2]
					val y0 = (c * a20 + s * a22) - a10
					val y1 = a21 - a11
					val y2 = (-s * a20 + c * a22) - a12

					val p1xL = a10 + k1Src[ko + 0] * uCur[0] + k1Src[ko + 1] * uCur[1] + k1Src[ko + 2] * uCur[2]
					val p1yL = a11 + k1Src[ko + 3] * uCur[0] + k1Src[ko + 4] * uCur[1] + k1Src[ko + 5] * uCur[2]
					val p1zL = a12 + k1Src[ko + 6] * uCur[0] + k1Src[ko + 7] * uCur[1] + k1Src[ko + 8] * uCur[2]

					val p2xL = a20 + k2Src[ko + 0] * uCur[3] + k2Src[ko + 1] * uCur[4] + k2Src[ko + 2] * uCur[5]
					val p2yL = a21 + k2Src[ko + 3] * uCur[3] + k2Src[ko + 4] * uCur[4] + k2Src[ko + 5] * uCur[5]
					val p2zL = a22 + k2Src[ko + 6] * uCur[3] + k2Src[ko + 7] * uCur[4] + k2Src[ko + 8] * uCur[5]

					val rx = (c * p2xL + s * p2zL) - p1xL
					val ry = p2yL - p1yL
					val rz = (-s * p2xL + c * p2zL) - p1zL
					val rn2 = rx * rx + ry * ry + rz * rz
					val dSc = dScaleBase + dScaleSlope * sqrt(y0 * y0 + y1 * y1 + y2 * y2)
					val ratio = rn2 / (dSc * dSc)
					cwArr[p] = 1.0 / (1.0 + ratio * ratio)
				}

				ata.fill(0.0)
				aty.fill(0.0)
				for (i in 0 until 6) ata[i * 6 + i] = lam

				for (p in 0 until m) {
					if ((p and 255) == 255 && paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					val fIdx = idx[p]
					val ao = fIdx * 3
					val ko = fIdx * 9
					val wt = cwArr[p]

					val y0 = (c * a2Src[ao + 0] + s * a2Src[ao + 2]) - a1Src[ao + 0]
					val y1 = a2Src[ao + 1] - a1Src[ao + 1]
					val y2 = (-s * a2Src[ao + 0] + c * a2Src[ao + 2]) - a1Src[ao + 2]

					aRow[0] = k1Src[ko + 0]
					aRow[1] = k1Src[ko + 1]
					aRow[2] = k1Src[ko + 2]
					aRow[6] = k1Src[ko + 3]
					aRow[7] = k1Src[ko + 4]
					aRow[8] = k1Src[ko + 5]
					aRow[12] = k1Src[ko + 6]
					aRow[13] = k1Src[ko + 7]
					aRow[14] = k1Src[ko + 8]

					aRow[3] = -(c * k2Src[ko + 0] + s * k2Src[ko + 6])
					aRow[4] = -(c * k2Src[ko + 1] + s * k2Src[ko + 7])
					aRow[5] = -(c * k2Src[ko + 2] + s * k2Src[ko + 8])

					aRow[9] = -k2Src[ko + 3]
					aRow[10] = -k2Src[ko + 4]
					aRow[11] = -k2Src[ko + 5]

					aRow[15] = -(-s * k2Src[ko + 0] + c * k2Src[ko + 6])
					aRow[16] = -(-s * k2Src[ko + 1] + c * k2Src[ko + 7])
					aRow[17] = -(-s * k2Src[ko + 2] + c * k2Src[ko + 8])

					for (r in 0 until 6) {
						val a0 = aRow[r]
						val a1v = aRow[6 + r]
						val a2v = aRow[12 + r]
						aty[r] += wt * (a0 * y0 + a1v * y1 + a2v * y2)
						for (col in r until 6) {
							ata[r * 6 + col] += wt * (a0 * aRow[col] + a1v * aRow[6 + col] + a2v * aRow[12 + col])
						}
					}
				}
				for (r in 0 until 6) {
					for (col in 0 until r) ata[r * 6 + col] = ata[col * 6 + r]
				}
				IkMath.solveSpdCholeskyInPlace(6, ata, aty, uCur, lFlat)
				clampLeverVec3(uCur, 0, leverMax1)
				clampLeverVec3(uCur, 3, leverMax2)

				for (p in 0 until m) {
					val fIdx = idx[p]
					val ao = fIdx * 3
					val ko = fIdx * 9
					p1x[p] = a1Src[ao + 0] + k1Src[ko + 0] * uCur[0] + k1Src[ko + 1] * uCur[1] + k1Src[ko + 2] * uCur[2]
					p1z[p] = a1Src[ao + 2] + k1Src[ko + 6] * uCur[0] + k1Src[ko + 7] * uCur[1] + k1Src[ko + 8] * uCur[2]
					p2x[p] = a2Src[ao + 0] + k2Src[ko + 0] * uCur[3] + k2Src[ko + 1] * uCur[4] + k2Src[ko + 2] * uCur[5]
					p2z[p] = a2Src[ao + 2] + k2Src[ko + 6] * uCur[3] + k2Src[ko + 7] * uCur[4] + k2Src[ko + 8] * uCur[5]
				}
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				th = IkMath.wrapRad(
					IkMath.huber2dYawAlignInto(
						tx = p1x,
						tz = p1z,
						sx = p2x,
						sz = p2z,
						count = m,
						actIdx = ws.huberActIdx,
						w = ws.huberW,
						deltaHub = 0.4,
						nIter = 4,
						magThresh = 0.10,
						outInfo2 = null,
					),
				)
			}

			val cF = cos(th)
			val sF = sin(th)
			val rn = ws.rn
			var sumP1Sq = 0.0
			var sumP2Sq = 0.0
			for (p in 0 until m) {
				val fIdx = idx[p]
				val ao = fIdx * 3
				val ko = fIdx * 9

				val p10 = a1Src[ao + 0] + k1Src[ko + 0] * uCur[0] + k1Src[ko + 1] * uCur[1] + k1Src[ko + 2] * uCur[2]
				val p11 = a1Src[ao + 1] + k1Src[ko + 3] * uCur[0] + k1Src[ko + 4] * uCur[1] + k1Src[ko + 5] * uCur[2]
				val p12 = a1Src[ao + 2] + k1Src[ko + 6] * uCur[0] + k1Src[ko + 7] * uCur[1] + k1Src[ko + 8] * uCur[2]

				val p2xL = a2Src[ao + 0] + k2Src[ko + 0] * uCur[3] + k2Src[ko + 1] * uCur[4] + k2Src[ko + 2] * uCur[5]
				val p2yL = a2Src[ao + 1] + k2Src[ko + 3] * uCur[3] + k2Src[ko + 4] * uCur[4] + k2Src[ko + 5] * uCur[5]
				val p2zL = a2Src[ao + 2] + k2Src[ko + 6] * uCur[3] + k2Src[ko + 7] * uCur[4] + k2Src[ko + 8] * uCur[5]

				val p20 = cF * p2xL + sF * p2zL
				val p22 = -sF * p2xL + cF * p2zL

				val dx = p10 - p20
				val dy = p11 - p2yL
				val dz = p12 - p22
				rn[p] = sqrt(dx * dx + dy * dy + dz * dz)
				sumP1Sq += p10 * p10 + p11 * p11 + p12 * p12
				sumP2Sq += p20 * p20 + p2yL * p2yL + p22 * p22
			}
			val rnSorted = ws.rnSorted
			System.arraycopy(rn, 0, rnSorted, 0, m)
			IkMath.sortInPlace(rnSorted, m)
			val q85 = max(1e-6, IkMath.percentileSorted(rnSorted, m, 85.0))
			var inSq = 0.0
			var inCnt = 0
			var allSq = 0.0
			for (p in 0 until m) {
				val v2 = rn[p] * rn[p]
				allSq += v2
				if (rn[p] <= q85) {
					inSq += v2
					inCnt++
				}
			}
			val rms = if (inCnt > 0) sqrt(inSq / inCnt) else sqrt(allSq / m)
			val refScale = if (isHmd) {
				max(0.30, sqrt(sumP1Sq / m))
			} else {
				max(0.30, sqrt(0.5 * (sumP1Sq + sumP2Sq) / m))
			}
			val normRes = rms / refScale
			val out9 = ws.out9
			out9[0] = rms
			out9[1] = normRes
			out9[2] = uCur[0]
			out9[3] = uCur[1]
			out9[4] = uCur[2]
			out9[5] = uCur[3]
			out9[6] = uCur[4]
			out9[7] = uCur[5]
			out9[8] = th
			return out9
		}

		private fun fitHandActiveSphere(
			ns: Int,
			pnkS: DoubleArray,
			rcBlind: DoubleArray,
			riBlind: DoubleArray,
			pHandS: DoubleArray,
			valid: BooleanArray,
			psiC: Double,
			dtS: Double,
			ws: EvalWorkspace,
			pacer: CooperativePacer?,
			paceEpoch: Long,
			paceEpochSource: AtomicLong?,
		): HandFit? {
			ws.ensureHandFit(ns)
			val idx0 = ws.handIdx0
			var n0 = 0
			for (s in 0 until ns) {
				if (valid[s]) idx0[n0++] = s
			}
			if (n0 < MIN_HAND_FIT_SAMPLES) return HandFit(false, 99.0, 0.0)

			// Despike optical hand tracking jumps (< 0.08 m per step)
			val idxDesp = ws.handIdxDesp
			var nDesp = 0
			idxDesp[nDesp++] = idx0[0]
			for (k in 1 until n0) {
				val sPrev = idx0[k - 1] * 3
				val sCur = idx0[k] * 3
				val dx = pHandS[sCur + 0] - pHandS[sPrev + 0]
				val dy = pHandS[sCur + 1] - pHandS[sPrev + 1]
				val dz = pHandS[sCur + 2] - pHandS[sPrev + 2]
				if (sqrt(dx * dx + dy * dy + dz * dz) < 0.08) {
					idxDesp[nDesp++] = idx0[k]
				}
			}
			if (nDesp < MIN_HAND_FIT_SAMPLES) return HandFit(false, 99.0, 0.0)

			val relAll = ws.handRelAll
			val rxBuf = ws.handRxBuf
			val ryBuf = ws.handRyBuf
			val rzBuf = ws.handRzBuf
			for (k in 0 until nDesp) {
				val s3 = idxDesp[k] * 3
				val rx = pHandS[s3 + 0] - pnkS[s3 + 0]
				val ry = pHandS[s3 + 1] - pnkS[s3 + 1]
				val rz = pHandS[s3 + 2] - pnkS[s3 + 2]
				relAll[k * 3 + 0] = rx
				relAll[k * 3 + 1] = ry
				relAll[k * 3 + 2] = rz
				rxBuf[k] = rx
				ryBuf[k] = ry
				rzBuf[k] = rz
			}
			val medX = IkMath.medianInPlace(rxBuf, nDesp)
			val medY = IkMath.medianInPlace(ryBuf, nDesp)
			val medZ = IkMath.medianInPlace(rzBuf, nDesp)

			val dtSafe = max(dtS, 0.01)
			val actLocal = ws.handActLocal
			var nAct = 0
			for (k in 0 until nDesp) {
				val k3 = k * 3
				val drel = if (k == 0) {
					0.0
				} else {
					val p3 = (k - 1) * 3
					val ddx = relAll[k3 + 0] - relAll[p3 + 0]
					val ddy = relAll[k3 + 1] - relAll[p3 + 1]
					val ddz = relAll[k3 + 2] - relAll[p3 + 2]
					sqrt(ddx * ddx + ddy * ddy + ddz * ddz) / dtSafe
				}
				val ox = relAll[k3 + 0] - medX
				val oy = relAll[k3 + 1] - medY
				val oz = relAll[k3 + 2] - medZ
				val dev = sqrt(ox * ox + oy * oy + oz * oz)
				if (drel > 0.15 || dev > 0.09) {
					actLocal[nAct++] = k
				}
			}

			val selIdx: IntArray
			val selRel: DoubleArray
			val selN: Int
			if (nAct >= 25) {
				selN = nAct
				selIdx = ws.handSelIdx
				selRel = ws.handSelRel
				for (q in 0 until selN) {
					selIdx[q] = idxDesp[actLocal[q]]
					System.arraycopy(relAll, actLocal[q] * 3, selRel, q * 3, 3)
				}
			} else {
				selN = nDesp
				selIdx = idxDesp
				selRel = relAll
			}

			val m: Int
			val idx: IntArray
			val rel: DoubleArray
			if (selN > MAX_HAND_FIT_SAMPLES) {
				m = MAX_HAND_FIT_SAMPLES
				idx = ws.handSubIdx
				rel = ws.handSubRel
				for (q in 0 until m) {
					val src = (q.toLong() * (selN - 1) / (MAX_HAND_FIT_SAMPLES - 1)).toInt()
					idx[q] = selIdx[src]
					System.arraycopy(selRel, src * 3, rel, q * 3, 3)
				}
			} else {
				m = selN
				idx = selIdx
				rel = selRel
			}

			var meanX = 0.0
			var meanY = 0.0
			var meanZ = 0.0
			for (q in 0 until m) {
				meanX += rel[q * 3 + 0]
				meanY += rel[q * 3 + 1]
				meanZ += rel[q * 3 + 2]
			}
			meanX /= m
			meanY /= m
			meanZ /= m
			var varSum = 0.0
			for (q in 0 until m) {
				val dx = rel[q * 3 + 0] - meanX
				val dy = rel[q * 3 + 1] - meanY
				val dz = rel[q * 3 + 2] - meanZ
				varSum += dx * dx + dy * dy + dz * dz
			}
			val excCm = sqrt(varSum / m) * 100.0
			if (excCm < 5.0) return HandFit(false, 99.0, excCm)
			if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null

			val cC = cos(psiC)
			val sC = sin(psiC)
			val rcW = ws.handRcW
			for (q in 0 until m) {
				val srcO = idx[q] * 9
				val dstO = q * 9
				for (col in 0 until 3) {
					val m0 = rcBlind[srcO + 0 + col]
					val m1 = rcBlind[srcO + 3 + col]
					val m2 = rcBlind[srcO + 6 + col]
					rcW[dstO + 0 + col] = cC * m0 + sC * m2
					rcW[dstO + 3 + col] = m1
					rcW[dstO + 6 + col] = -sC * m0 + cC * m2
				}
			}

			val ri = ws.handRi
			val hFlat = ws.handHFlat
			val lFlat = ws.handLFlat
			val gVec = ws.handGVec
			val stOut = ws.handStOut
			val jRow = ws.handJRow
			val resCm = ws.handResCm
			val resSorted = ws.handResSorted
			val diagReg = HAND_DIAG_REG

			var bestStd = 999.0
			for (ti in 0 until N_YAW_GRID) {
				if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
				val cP = COS_GRID[ti]
				val sP = SIN_GRID[ti]
				var md0 = 0.0
				var md1 = 0.0
				var md2 = 0.0
				for (q in 0 until m) {
					val srcO = idx[q] * 9
					val dstO = q * 9
					for (col in 0 until 3) {
						val m0 = riBlind[srcO + 0 + col]
						val m1 = riBlind[srcO + 3 + col]
						val m2 = riBlind[srcO + 6 + col]
						ri[dstO + 0 + col] = cP * m0 + sP * m2
						ri[dstO + 3 + col] = m1
						ri[dstO + 6 + col] = -sP * m0 + cP * m2
					}
					val rx = rel[q * 3 + 0]
					val ry = rel[q * 3 + 1]
					val rz = rel[q * 3 + 2]
					md0 += ri[dstO + 0] * rx + ri[dstO + 3] * ry + ri[dstO + 6] * rz
					md1 += ri[dstO + 1] * rx + ri[dstO + 4] * ry + ri[dstO + 7] * rz
					md2 += ri[dstO + 2] * rx + ri[dstO + 5] * ry + ri[dstO + 8] * rz
				}
				md0 /= m
				md1 /= m
				md2 /= m
				val mdNorm = max(sqrt(md0 * md0 + md1 * md1 + md2 * md2), 1e-6)

				var vc0 = 0.0
				var vc1 = 0.0
				var vc2 = 0.0
				var vi0 = 0.25 * md0 / mdNorm
				var vi1 = 0.25 * md1 / mdNorm
				var vi2 = 0.25 * md2 / mdNorm
				var lLa = 0.28

				for (iter in 0 until 10) {
					if (paceMaybeYield(pacer, paceEpoch, paceEpochSource)) return null
					hFlat.fill(0.0)
					for (d in 0 until 7) hFlat[d * 7 + d] = diagReg[d]
					gVec[0] = 15.0 * vc0
					gVec[1] = 15.0 * vc1
					gVec[2] = 15.0 * vc2
					gVec[3] = 0.0
					gVec[4] = 0.0
					gVec[5] = 0.0
					gVec[6] = 1.0 * (lLa - 0.28)

					for (q in 0 until m) {
						val q3 = q * 3
						val q9 = q * 9
						val df0 = rel[q3 + 0] -
							(rcW[q9 + 0] * vc0 + rcW[q9 + 1] * vc1 + rcW[q9 + 2] * vc2) -
							(ri[q9 + 0] * vi0 + ri[q9 + 1] * vi1 + ri[q9 + 2] * vi2)
						val df1 = rel[q3 + 1] -
							(rcW[q9 + 3] * vc0 + rcW[q9 + 4] * vc1 + rcW[q9 + 5] * vc2) -
							(ri[q9 + 3] * vi0 + ri[q9 + 4] * vi1 + ri[q9 + 5] * vi2)
						val df2 = rel[q3 + 2] -
							(rcW[q9 + 6] * vc0 + rcW[q9 + 7] * vc1 + rcW[q9 + 8] * vc2) -
							(ri[q9 + 6] * vi0 + ri[q9 + 7] * vi1 + ri[q9 + 8] * vi2)
						val dist = max(sqrt(df0 * df0 + df1 * df1 + df2 * df2), 1e-4)
						val invD = 1.0 / dist
						val ud0 = df0 * invD
						val ud1 = df1 * invD
						val ud2 = df2 * invD
						val res = dist - lLa

						jRow[0] = -(ud0 * rcW[q9 + 0] + ud1 * rcW[q9 + 3] + ud2 * rcW[q9 + 6])
						jRow[1] = -(ud0 * rcW[q9 + 1] + ud1 * rcW[q9 + 4] + ud2 * rcW[q9 + 7])
						jRow[2] = -(ud0 * rcW[q9 + 2] + ud1 * rcW[q9 + 5] + ud2 * rcW[q9 + 8])
						jRow[3] = -(ud0 * ri[q9 + 0] + ud1 * ri[q9 + 3] + ud2 * ri[q9 + 6])
						jRow[4] = -(ud0 * ri[q9 + 1] + ud1 * ri[q9 + 4] + ud2 * ri[q9 + 7])
						jRow[5] = -(ud0 * ri[q9 + 2] + ud1 * ri[q9 + 5] + ud2 * ri[q9 + 8])
						jRow[6] = -1.0

						for (r in 0 until 7) {
							val jr = jRow[r]
							gVec[r] += jr * res
							for (c in r until 7) {
								hFlat[r * 7 + c] += jr * jRow[c]
							}
						}
					}
					for (r in 0 until 7) {
						for (c in 0 until r) hFlat[r * 7 + c] = hFlat[c * 7 + r]
					}
					for (d in 0 until 7) gVec[d] = -gVec[d]
					IkMath.solveSpdCholeskyInPlace(7, hFlat, gVec, stOut, lFlat)

					vc0 += stOut[0].coerceIn(-0.05, 0.05)
					vc1 += stOut[1].coerceIn(-0.05, 0.05)
					vc2 += stOut[2].coerceIn(-0.05, 0.05)
					vi0 += stOut[3].coerceIn(-0.05, 0.05)
					vi1 += stOut[4].coerceIn(-0.05, 0.05)
					vi2 += stOut[5].coerceIn(-0.05, 0.05)
					lLa = (lLa + stOut[6].coerceIn(-0.05, 0.05)).coerceIn(0.14, 0.42)

					val nVc = sqrt(vc0 * vc0 + vc1 * vc1 + vc2 * vc2)
					if (nVc > 0.35) {
						val sc = 0.35 / nVc
						vc0 *= sc
						vc1 *= sc
						vc2 *= sc
					}
					val nVi = sqrt(vi0 * vi0 + vi1 * vi1 + vi2 * vi2)
					if (nVi > 0.42) {
						val sc = 0.42 / nVi
						vi0 *= sc
						vi1 *= sc
						vi2 *= sc
					}
				}

				for (q in 0 until m) {
					val q3 = q * 3
					val q9 = q * 9
					val df0 = rel[q3 + 0] -
						(rcW[q9 + 0] * vc0 + rcW[q9 + 1] * vc1 + rcW[q9 + 2] * vc2) -
						(ri[q9 + 0] * vi0 + ri[q9 + 1] * vi1 + ri[q9 + 2] * vi2)
					val df1 = rel[q3 + 1] -
						(rcW[q9 + 3] * vc0 + rcW[q9 + 4] * vc1 + rcW[q9 + 5] * vc2) -
						(ri[q9 + 3] * vi0 + ri[q9 + 4] * vi1 + ri[q9 + 5] * vi2)
					val df2 = rel[q3 + 2] -
						(rcW[q9 + 6] * vc0 + rcW[q9 + 7] * vc1 + rcW[q9 + 8] * vc2) -
						(ri[q9 + 6] * vi0 + ri[q9 + 7] * vi1 + ri[q9 + 8] * vi2)
					val dist = sqrt(df0 * df0 + df1 * df1 + df2 * df2)
					resCm[q] = abs(dist - lLa) * 100.0
				}
				System.arraycopy(resCm, 0, resSorted, 0, m)
				IkMath.sortInPlace(resSorted, m)
				val q90 = max(1.0, IkMath.percentileSorted(resSorted, m, 90.0))
				var inSq = 0.0
				var inCnt = 0
				var allSq = 0.0
				for (q in 0 until m) {
					val v2 = resCm[q] * resCm[q]
					allSq += v2
					if (resCm[q] <= q90) {
						inSq += v2
						inCnt++
					}
				}
				val rmsCm = if (inCnt > 0) sqrt(inSq / inCnt) else sqrt(allSq / m)
				if (rmsCm < bestStd) {
					bestStd = rmsCm
				}
			}
			return HandFit(true, bestStd, excCm)
		}

		private fun clampLeverVec3(u: DoubleArray, off: Int, maxNorm: Double) {
			val x = u[off + 0]
			val y = u[off + 1]
			val z = u[off + 2]
			val n = sqrt(x * x + y * y + z * z)
			if (n > maxNorm) {
				val sc = maxNorm / n
				u[off + 0] = x * sc
				u[off + 1] = y * sc
				u[off + 2] = z * sc
			}
		}

		private fun hypot3(x: Double, y: Double, z: Double): Double = sqrt(x * x + y * y + z * z)

		private fun geodesicDeg(ra: DoubleArray, offA: Int, rb: DoubleArray, offB: Int): Double {
			var tr = 0.0
			for (c in 0 until 9) tr += ra[offA + c] * rb[offB + c]
			return acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
		}

		private fun interpolateGapsVecInPlace(
			n: Int,
			d: Int,
			t: DoubleArray,
			v: DoubleArray,
			valid: BooleanArray,
			iv: IntArray,
		) {
			var nValid = 0
			for (i in 0 until n) {
				if (valid[i]) iv[nValid++] = i
			}
			if (nValid == n || nValid < 2) return

			var curK = 0
			for (i in 0 until n) {
				if (valid[i]) continue
				val dstO = i * d
				val ti = t[i]
				if (i <= iv[0] || ti <= t[iv[0]]) {
					System.arraycopy(v, iv[0] * d, v, dstO, d)
					continue
				}
				if (i >= iv[nValid - 1] || ti >= t[iv[nValid - 1]]) {
					System.arraycopy(v, iv[nValid - 1] * d, v, dstO, d)
					continue
				}
				while (curK + 1 < nValid && t[iv[curK + 1]] < ti) curK++
				val i0 = iv[curK]
				val i1 = iv[min(nValid - 1, curK + 1)]
				val dt = t[i1] - t[i0]
				val alpha = if (dt > 1e-12) ((ti - t[i0]) / dt).coerceIn(0.0, 1.0) else 0.0
				val o0 = i0 * d
				val o1 = i1 * d
				for (c in 0 until d) {
					v[dstO + c] = v[o0 + c] + alpha * (v[o1 + c] - v[o0 + c])
				}
			}
		}

		private fun interpolateGapsSo3InPlace(
			n: Int,
			t: DoubleArray,
			r: DoubleArray,
			valid: BooleanArray,
			iv: IntArray,
			mTmp: DoubleArray,
			so3MtM9: DoubleArray,
			so3A9: DoubleArray,
			so3V9: DoubleArray,
			so3Eigs3: DoubleArray,
		) {
			var nValid = 0
			for (i in 0 until n) {
				if (valid[i]) iv[nValid++] = i
			}
			if (nValid == n || nValid < 2) return

			var curK = 0
			for (i in 0 until n) {
				if (valid[i]) continue
				val dstO = i * 9
				val ti = t[i]
				if (i <= iv[0] || ti <= t[iv[0]]) {
					System.arraycopy(r, iv[0] * 9, r, dstO, 9)
					continue
				}
				if (i >= iv[nValid - 1] || ti >= t[iv[nValid - 1]]) {
					System.arraycopy(r, iv[nValid - 1] * 9, r, dstO, 9)
					continue
				}
				while (curK + 1 < nValid && t[iv[curK + 1]] < ti) curK++
				val i0 = iv[curK]
				val i1 = iv[min(nValid - 1, curK + 1)]
				val dt = t[i1] - t[i0]
				val alpha = if (dt > 1e-12) ((ti - t[i0]) / dt).coerceIn(0.0, 1.0) else 0.0
				val o0 = i0 * 9
				val o1 = i1 * 9
				for (c in 0 until 9) {
					mTmp[c] = r[o0 + c] + alpha * (r[o1 + c] - r[o0 + c])
				}
				IkMath.projectToSo3InPlace(mTmp, 0, r, dstO, so3MtM9, so3A9, so3V9, so3Eigs3)
			}
		}
	}
}

/**
 * Lightweight sliding-window swap monitor for non-blocking background UI alerts.
 *
 * Hot path [ingestSample] and [ingestFromSkeleton] perform ZERO heap allocations,
 * decimating incoming streams to ~40 Hz (`minDtS = 0.024`) into a fixed 45-second
 * (`CAP = 1800`) ring buffer.
 */
class LiveSwapMonitor(
	private val minDtS: Double = DEFAULT_MIN_DT_S,
) {
	companion object {
		const val CAP = 1800 // 45 s at 40 Hz
		const val DEFAULT_MIN_DT_S = 0.024
		const val DEFAULT_MIN_EVAL_INTERVAL_S = 5.0
		const val DEFAULT_MIN_MOTION_FRAMES = 400
		const val NUM_TRACKERS = IkDefaults.NUM_IMUS
		internal const val DEFAULT_PACE_BUDGET_NS = 400_000L
		internal const val DEFAULT_PACE_PARK_NS = 6_000_000L

		// Inner loops stride their own checkpoints, so checkStride=1 avoids 4x overshoot on coarse solver loops
		internal const val DEFAULT_PACE_CHECK_STRIDE = 1
		private const val STALE_IMU_NS = 100_000_000L
		private const val SNR_LR_ALERT = 15.0
		private const val W_SIGNED_ALERT_CM = 8.0
		private const val TREE_GAP_ALERT = 0.45
		private const val NORM_RES_DROP_ALERT = 0.15
		private const val STRONG_TREE_GAP_ALERT = 1.50
		private const val STRONG_NORM_RES_DROP_ALERT = 0.08
		private const val HIP_WAIST_GAP_ALERT = 0.35
		private const val SNR_UA_ALERT = 20.0
		private const val W_UA_ALERT_CM = 12.0
		private const val CORE_MASK_6T =
			(1 shl IkDefaults.IMU_HIP) or
				(1 shl IkDefaults.IMU_CHEST) or
				(1 shl IkDefaults.IMU_L_THIGH) or
				(1 shl IkDefaults.IMU_R_THIGH) or
				(1 shl IkDefaults.IMU_L_SHIN) or
				(1 shl IkDefaults.IMU_R_SHIN)
	}

	// Fixed-capacity ~40 Hz ring buffers
	private val ringTSec = DoubleArray(CAP)
	private val ringPh = FloatArray(CAP * 3)
	private val ringHmdRot = FloatArray(CAP * 4)
	private val ringConnMask = IntArray(CAP)
	private val ringFreshMask = IntArray(CAP)
	private val ringQRaw = FloatArray(CAP * 36)
	private val ringARaw = FloatArray(CAP * 27)
	private val ringHasHandL = BooleanArray(CAP)
	private val ringHandPosL = FloatArray(CAP * 3)
	private val ringHasHandR = BooleanArray(CAP)
	private val ringHandPosR = FloatArray(CAP * 3)
	private val ringMotion = BooleanArray(CAP)

	// Pre-allocated contiguous evaluation workspace (CAP frames)
	private val evalTSec = DoubleArray(CAP)
	private val evalPh = FloatArray(CAP * 3)
	private val evalHmdRot = FloatArray(CAP * 4)
	private val evalConnMask = IntArray(CAP)
	private val evalFreshMask = IntArray(CAP)
	private val evalQRaw = FloatArray(CAP * 36)
	private val evalARaw = FloatArray(CAP * 27)
	private val evalHasHandL = BooleanArray(CAP)
	private val evalHandPosL = FloatArray(CAP * 3)
	private val evalHasHandR = BooleanArray(CAP)
	private val evalHandPosR = FloatArray(CAP * 3)

	// Pre-allocated motion tracking state (zero alloc on hot path)
	private var hasPrevMotionSample: Boolean = false
	private val prevMotionHmdPos = FloatArray(3)
	private val prevMotionHmdRot = FloatArray(4)
	private val prevMotionQRaw = FloatArray(NUM_TRACKERS * 4)

	// Pre-allocated skeleton scratch buffers (zero alloc on ingestFromSkeleton)
	private val scratchTrackers = arrayOfNulls<Tracker>(NUM_TRACKERS)
	private val scratchQRaw36 = FloatArray(NUM_TRACKERS * 4)
	private val scratchARaw27 = FloatArray(NUM_TRACKERS * 3)
	private val handCache = HandFallbackCache()
	private var startNs: Long = 0L
	private var lastSkeletonIngestNs: Long = 0L

	private val ringLock = Any()
	private val evalLock = ReentrantLock()

	@Volatile
	private var evalWorkspace: BlindTrackerAutoId.Companion.EvalWorkspace? = null

	@Volatile
	private var workspaceReleaseRequested: Boolean = false

	/** Cooperative pacer used when [evaluateIfDue] runs with `paceEnabled = true`. */
	internal val evalPacer = CooperativePacer(
		budgetNs = DEFAULT_PACE_BUDGET_NS,
		parkNs = DEFAULT_PACE_PARK_NS,
		checkStride = DEFAULT_PACE_CHECK_STRIDE,
	)

	@Volatile
	private var head: Int = 0

	@Volatile
	private var count: Int = 0

	@Volatile
	private var motionCount: Int = 0

	private val stateGenAtomic = AtomicLong(0L)

	@Volatile
	private var ringSeq: Long = 0L

	private var lastEvalSeq: Long = -1L
	private var lastEvalEpoch: Long = -1L
	private var lastEvalFloorY: Double = Double.NaN
	private var lastIngestS: Double = -1e9
	private var lastEvalS: Double = -1e9

	@Volatile
	var isDismissed: Boolean = false
		private set

	@Volatile
	var activeAlert: SwapAlert? = null
		private set

	@Volatile
	private var quarantinedSlotMask: Int = 0

	val sampleCount: Int
		get() = count

	val motionSampleCount: Int
		get() = motionCount

	internal fun hasAllocatedWorkspace(): Boolean = evalWorkspace != null

	/**
	 * Releases the reusable evaluation scratch workspace (~4 MB when active) so memory returns
	 * cleanly on shutdown, reset, or alert dismissal (`-Xmx128M` safe).
	 */
	fun releaseWorkspace() {
		workspaceReleaseRequested = true
		evalLock.lock()
		try {
			evalWorkspace = null
			workspaceReleaseRequested = false
		} finally {
			evalLock.unlock()
		}
	}

	private fun tryReleaseWorkspaceNonBlocking() {
		workspaceReleaseRequested = true
		if (evalLock.tryLock()) {
			try {
				evalWorkspace = null
				workspaceReleaseRequested = false
			} finally {
				evalLock.unlock()
			}
		}
	}

	private fun resetStateLocked() {
		stateGenAtomic.incrementAndGet()
		ringSeq++
		head = 0
		count = 0
		motionCount = 0
		lastIngestS = -1e9
		lastEvalS = -1e9
		isDismissed = false
		activeAlert = null
		quarantinedSlotMask = 0
		hasPrevMotionSample = false
		startNs = 0L
		lastSkeletonIngestNs = 0L
		handCache.clear()
	}

	fun reset() {
		synchronized(ringLock) {
			resetStateLocked()
		}
		tryReleaseWorkspaceNonBlocking()
	}

	fun dismiss() {
		synchronized(ringLock) {
			stateGenAtomic.incrementAndGet()
			activeAlert = null
			isDismissed = true
		}
		tryReleaseWorkspaceNonBlocking()
	}

	fun ingestSample(
		tSec: Double,
		phX: Float,
		phY: Float,
		phZ: Float,
		qhX: Float,
		qhY: Float,
		qhZ: Float,
		qhW: Float,
		connMask: Int,
		freshMask: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		hasHandL: Boolean = false,
		lhX: Float = 0f,
		lhY: Float = 0f,
		lhZ: Float = 0f,
		hasHandR: Boolean = false,
		rhX: Float = 0f,
		rhY: Float = 0f,
		rhZ: Float = 0f,
	): Boolean {
		synchronized(ringLock) {
			return ingestSampleLocked(
				tSec = tSec,
				phX = phX,
				phY = phY,
				phZ = phZ,
				qhX = qhX,
				qhY = qhY,
				qhZ = qhZ,
				qhW = qhW,
				connMask = connMask,
				freshMask = freshMask,
				qRaw36 = qRaw36,
				aRaw27 = aRaw27,
				hasHandL = hasHandL,
				lhX = lhX,
				lhY = lhY,
				lhZ = lhZ,
				hasHandR = hasHandR,
				rhX = rhX,
				rhY = rhY,
				rhZ = rhZ,
			)
		}
	}

	private fun ingestSampleLocked(
		tSec: Double,
		phX: Float,
		phY: Float,
		phZ: Float,
		qhX: Float,
		qhY: Float,
		qhZ: Float,
		qhW: Float,
		connMask: Int,
		freshMask: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		hasHandL: Boolean = false,
		lhX: Float = 0f,
		lhY: Float = 0f,
		lhZ: Float = 0f,
		hasHandR: Boolean = false,
		rhX: Float = 0f,
		rhY: Float = 0f,
		rhZ: Float = 0f,
	): Boolean {
		if (!tSec.isFinite() || qRaw36.size < 36 || aRaw27.size < 27) return false
		if (count > 0) {
			if (tSec < lastIngestS - 0.1) {
				resetStateLocked()
			} else if ((tSec - lastIngestS) < minDtS) {
				return false
			}
		}

		val slot = head
		if (count == CAP && ringMotion[slot]) {
			motionCount--
		}

		ringTSec[slot] = tSec
		val s3 = slot * 3
		ringPh[s3 + 0] = phX
		ringPh[s3 + 1] = phY
		ringPh[s3 + 2] = phZ
		val s4 = slot * 4
		ringHmdRot[s4 + 0] = qhX
		ringHmdRot[s4 + 1] = qhY
		ringHmdRot[s4 + 2] = qhZ
		ringHmdRot[s4 + 3] = qhW
		ringConnMask[slot] = connMask
		ringFreshMask[slot] = freshMask
		System.arraycopy(qRaw36, 0, ringQRaw, slot * 36, 36)
		System.arraycopy(aRaw27, 0, ringARaw, slot * 27, 27)

		ringHasHandL[slot] = hasHandL
		ringHandPosL[s3 + 0] = lhX
		ringHandPosL[s3 + 1] = lhY
		ringHandPosL[s3 + 2] = lhZ
		ringHasHandR[slot] = hasHandR
		ringHandPosR[s3 + 0] = rhX
		ringHandPosR[s3 + 1] = rhY
		ringHandPosR[s3 + 2] = rhZ

		val isMoving = detectMotionFrame(phX, phY, phZ, qhX, qhY, qhZ, qhW, connMask, freshMask, qRaw36, aRaw27)
		ringMotion[slot] = isMoving
		if (isMoving) motionCount++

		head = if (slot + 1 >= CAP) 0 else slot + 1
		if (count < CAP) count++
		lastIngestS = tSec
		ringSeq++
		return true
	}

	@JvmOverloads
	fun ingestSample(
		tSec: Double,
		ph: FloatArray,
		hmdRot: FloatArray,
		connMask: Int,
		freshMask: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		hasHandL: Boolean = false,
		handPosL: FloatArray? = null,
		hasHandR: Boolean = false,
		handPosR: FloatArray? = null,
	): Boolean {
		if (ph.size < 3 || hmdRot.size < 4) return false
		val lOk = hasHandL && handPosL != null && handPosL.size >= 3
		val rOk = hasHandR && handPosR != null && handPosR.size >= 3
		return ingestSample(
			tSec = tSec,
			phX = ph[0],
			phY = ph[1],
			phZ = ph[2],
			qhX = hmdRot[0],
			qhY = hmdRot[1],
			qhZ = hmdRot[2],
			qhW = hmdRot[3],
			connMask = connMask,
			freshMask = freshMask,
			qRaw36 = qRaw36,
			aRaw27 = aRaw27,
			hasHandL = lOk,
			lhX = if (lOk) handPosL[0] else 0f,
			lhY = if (lOk) handPosL[1] else 0f,
			lhZ = if (lOk) handPosL[2] else 0f,
			hasHandR = rOk,
			rhX = if (rOk) handPosR[0] else 0f,
			rhY = if (rOk) handPosR[1] else 0f,
			rhZ = if (rOk) handPosR[2] else 0f,
		)
	}

	@JvmOverloads
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
	): Boolean {
		synchronized(ringLock) {
			val minDtNs = (minDtS * 1e9).toLong()
			if (lastSkeletonIngestNs != 0L && (nowNs - lastSkeletonIngestNs) < minDtNs) {
				return false
			}
			val headTracker = skeleton.headTracker ?: return false
			if (!headTracker.status.sendData || !headTracker.hasPosition || !headTracker.hasRotation) return false
			val headTickNs = headTracker.lastDataTickNs
			if (headTickNs != 0L && (nowNs - headTickNs) > STALE_IMU_NS) return false

			ContinuousMountingCalibrator.fillSkeletonTrackers(skeleton, scratchTrackers)
			handCache.resolve(skeleton, nowNs)
			val lHand = handCache.resolvedL
			val rHand = handCache.resolvedR

			if (startNs == 0L) startNs = nowNs
			lastSkeletonIngestNs = nowNs
			val tS = (nowNs - startNs) * 1e-9

			var connMask = 0
			var freshMask = 0
			var qMask = 0
			for (k in 0 until NUM_TRACKERS) {
				val tr = scratchTrackers[k]
				val qOff = k * 4
				val aOff = k * 3
				if (tr != null &&
					tr.status.sendData &&
					!IkDefaults.isExternal6DofOptical(tr) &&
					IkDefaults.isPhysicalImuWithAccel(tr)
				) {
					if (!tr.accelPolarityTrusted) {
						qMask = qMask or (1 shl k)
					}
					connMask = connMask or (1 shl k)
					val tickNs = tr.lastDataTickNs
					val maxAgeNs = max(STALE_IMU_NS, (IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0).toLong())
					if (tickNs == 0L || (nowNs - tickNs) <= maxAgeNs) {
						freshMask = freshMask or (1 shl k)
					}
					val qr = tr.getRawRotation()
					scratchQRaw36[qOff + 0] = qr.x
					scratchQRaw36[qOff + 1] = qr.y
					scratchQRaw36[qOff + 2] = qr.z
					scratchQRaw36[qOff + 3] = qr.w
					val acc = tr.getAcceleration()
					scratchARaw27[aOff + 0] = acc.x
					scratchARaw27[aOff + 1] = acc.y
					scratchARaw27[aOff + 2] = acc.z
				} else {
					scratchQRaw36[qOff + 0] = 0f
					scratchQRaw36[qOff + 1] = 0f
					scratchQRaw36[qOff + 2] = 0f
					scratchQRaw36[qOff + 3] = 1f
					scratchARaw27[aOff + 0] = 0f
					scratchARaw27[aOff + 1] = 0f
					scratchARaw27[aOff + 2] = 0f
				}
			}
			quarantinedSlotMask = qMask

			val ph = headTracker.position
			val qh = headTracker.getRotation()
			val hasL = lHand != null && lHand.hasPosition && lHand.status.sendData
			val lhX: Float
			val lhY: Float
			val lhZ: Float
			if (hasL) {
				val p = lHand.position
				lhX = p.x
				lhY = p.y
				lhZ = p.z
			} else {
				lhX = 0f
				lhY = 0f
				lhZ = 0f
			}
			val hasR = rHand != null && rHand.hasPosition && rHand.status.sendData
			val rhX: Float
			val rhY: Float
			val rhZ: Float
			if (hasR) {
				val p = rHand.position
				rhX = p.x
				rhY = p.y
				rhZ = p.z
			} else {
				rhX = 0f
				rhY = 0f
				rhZ = 0f
			}

			return ingestSampleLocked(
				tSec = tS,
				phX = ph.x,
				phY = ph.y,
				phZ = ph.z,
				qhX = qh.x,
				qhY = qh.y,
				qhZ = qh.z,
				qhW = qh.w,
				connMask = connMask,
				freshMask = freshMask,
				qRaw36 = scratchQRaw36,
				aRaw27 = scratchARaw27,
				hasHandL = hasL,
				lhX = lhX,
				lhY = lhY,
				lhZ = lhZ,
				hasHandR = hasR,
				rhX = rhX,
				rhY = rhY,
				rhZ = rhZ,
			)
		}
	}

	@JvmOverloads
	fun evaluateIfDue(
		nowS: Double,
		minEvalIntervalS: Double = DEFAULT_MIN_EVAL_INTERVAL_S,
		minMotionFrames: Int = DEFAULT_MIN_MOTION_FRAMES,
		yFloorM: Double = 0.0,
		paceEnabled: Boolean = false,
	): SwapAlert? {
		evalLock.lock()
		try {
			val n: Int
			val epoch: Long
			val curSeq: Long
			val qMaskSnapshot: Int
			synchronized(ringLock) {
				if (isDismissed) {
					evalWorkspace = null
					workspaceReleaseRequested = false
					return null
				}
				qMaskSnapshot = quarantinedSlotMask
				if ((qMaskSnapshot and (qMaskSnapshot - 1)) != 0) {
					activeAlert = null
					lastEvalS = nowS
					return null
				}
				if (lastEvalS > -1e8 && (nowS - lastEvalS) < minEvalIntervalS) return activeAlert
				if (count < minMotionFrames || motionCount < minMotionFrames) return activeAlert

				curSeq = ringSeq
				epoch = stateGenAtomic.get()
				if (lastEvalEpoch == epoch && lastEvalSeq == curSeq && lastEvalFloorY == yFloorM) {
					lastEvalS = nowS
					return activeAlert
				}

				lastEvalS = nowS
				n = count
				val startIdx = if (count < CAP) 0 else head
				val firstLen = min(n, CAP - startIdx)
				val secondLen = n - firstLen

				System.arraycopy(ringTSec, startIdx, evalTSec, 0, firstLen)
				System.arraycopy(ringPh, startIdx * 3, evalPh, 0, firstLen * 3)
				System.arraycopy(ringHmdRot, startIdx * 4, evalHmdRot, 0, firstLen * 4)
				System.arraycopy(ringConnMask, startIdx, evalConnMask, 0, firstLen)
				System.arraycopy(ringFreshMask, startIdx, evalFreshMask, 0, firstLen)
				System.arraycopy(ringQRaw, startIdx * 36, evalQRaw, 0, firstLen * 36)
				System.arraycopy(ringARaw, startIdx * 27, evalARaw, 0, firstLen * 27)
				System.arraycopy(ringHasHandL, startIdx, evalHasHandL, 0, firstLen)
				System.arraycopy(ringHandPosL, startIdx * 3, evalHandPosL, 0, firstLen * 3)
				System.arraycopy(ringHasHandR, startIdx, evalHasHandR, 0, firstLen)
				System.arraycopy(ringHandPosR, startIdx * 3, evalHandPosR, 0, firstLen * 3)

				if (secondLen > 0) {
					System.arraycopy(ringTSec, 0, evalTSec, firstLen, secondLen)
					System.arraycopy(ringPh, 0, evalPh, firstLen * 3, secondLen * 3)
					System.arraycopy(ringHmdRot, 0, evalHmdRot, firstLen * 4, secondLen * 4)
					System.arraycopy(ringConnMask, 0, evalConnMask, firstLen, secondLen)
					System.arraycopy(ringFreshMask, 0, evalFreshMask, firstLen, secondLen)
					System.arraycopy(ringQRaw, 0, evalQRaw, firstLen * 36, secondLen * 36)
					System.arraycopy(ringARaw, 0, evalARaw, firstLen * 27, secondLen * 27)
					System.arraycopy(ringHasHandL, 0, evalHasHandL, firstLen, secondLen)
					System.arraycopy(ringHandPosL, 0, evalHandPosL, firstLen * 3, secondLen * 3)
					System.arraycopy(ringHasHandR, 0, evalHasHandR, firstLen, secondLen)
					System.arraycopy(ringHandPosR, 0, evalHandPosR, firstLen * 3, secondLen * 3)
				}
			}

			// Pre-size workspace arrays to ring capacity CAP so ring fill (400 -> 1800 frames) never triggers reallocations.
			// Never clear workspaceReleaseRequested here: only clear it after evalWorkspace = null is actually performed
			// (e.g., in finally) so a concurrent reset/release request between ringLock exit and eval start is never lost.
			val ws = evalWorkspace ?: BlindTrackerAutoId.Companion.EvalWorkspace(minCap = CAP).also { evalWorkspace = it }
			val pacer = if (paceEnabled) evalPacer else null
			pacer?.beginPass(epoch)

			// Heavy BlindTrackerAutoId solve runs completely outside ringLock so VRServer never stalls
			var candidateAlert: SwapAlert? = null
			var detailed: BlindTrackerAutoId.SwapEvalResult? = null
			var aborted = false
			var qSlot = -1
			if (qMaskSnapshot != 0 && (qMaskSnapshot and (qMaskSnapshot - 1)) == 0) {
				for (s in 0 until NUM_TRACKERS) {
					if ((qMaskSnapshot and (1 shl s)) != 0) {
						qSlot = s
						break
					}
				}
			}
			var qBackedUp = false
			try {
				if (qSlot >= 0) {
					ws.ensureFull(n)
					val qBak = ws.polBackupSlotQ
					for (i in 0 until n) {
						val src = i * 27 + qSlot * 3
						val dst = i * 3
						qBak[dst + 0] = evalARaw[src + 0]
						qBak[dst + 1] = evalARaw[src + 1]
						qBak[dst + 2] = evalARaw[src + 2]
					}
					qBackedUp = true
					var bestDet = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
						n = n,
						tSec = evalTSec,
						ph = evalPh,
						hmdRot = evalHmdRot,
						connMask = evalConnMask,
						freshMask = evalFreshMask,
						qRaw = evalQRaw,
						aRaw = evalARaw,
						hasHandL = evalHasHandL,
						handPosL = evalHandPosL,
						hasHandR = evalHasHandR,
						handPosR = evalHandPosR,
						yFloorM = yFloorM,
						workspace = ws,
						pacer = pacer,
						paceEpoch = epoch,
						paceEpochSource = if (pacer != null) stateGenAtomic else null,
					)
					var bestOp = 0
					var bestTreeSc = if (bestDet != null && bestDet.autoId.ok && bestDet.autoId.treeScore.isFinite()) {
						bestDet.autoId.treeScore
					} else {
						-1e18
					}
					for (opIdx in 0..2) {
						if (pacer != null && pacer.shouldAbort(stateGenAtomic)) {
							bestDet = null
							break
						}
						val op = when (opIdx) {
							0 -> IkDefaults.O24_RZ_180
							1 -> IkDefaults.O24_RZ_90
							else -> IkDefaults.O24_RZ_270
						}
						applyInPlaceSlotRzOp(n, qSlot, op, qBak)
						val altDet = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
							n = n,
							tSec = evalTSec,
							ph = evalPh,
							hmdRot = evalHmdRot,
							connMask = evalConnMask,
							freshMask = evalFreshMask,
							qRaw = evalQRaw,
							aRaw = evalARaw,
							hasHandL = evalHasHandL,
							handPosL = evalHandPosL,
							hasHandR = evalHasHandR,
							handPosR = evalHandPosR,
							yFloorM = yFloorM,
							workspace = ws,
							pacer = pacer,
							paceEpoch = epoch,
							paceEpochSource = if (pacer != null) stateGenAtomic else null,
						)
						if (altDet == null) {
							bestDet = null
							break
						}
						if (altDet.autoId.ok && altDet.autoId.treeScore.isFinite() && altDet.autoId.treeScore > bestTreeSc + 0.15) {
							bestTreeSc = altDet.autoId.treeScore
							bestOp = op
							bestDet = altDet
						}
					}
					if (bestOp == 0) {
						for (i in 0 until n) {
							val src = i * 3
							val dst = i * 27 + qSlot * 3
							evalARaw[dst + 0] = qBak[src + 0]
							evalARaw[dst + 1] = qBak[src + 1]
							evalARaw[dst + 2] = qBak[src + 2]
						}
					} else {
						applyInPlaceSlotRzOp(n, qSlot, bestOp, qBak)
					}
					detailed = bestDet
				} else {
					detailed = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
						n = n,
						tSec = evalTSec,
						ph = evalPh,
						hmdRot = evalHmdRot,
						connMask = evalConnMask,
						freshMask = evalFreshMask,
						qRaw = evalQRaw,
						aRaw = evalARaw,
						hasHandL = evalHasHandL,
						handPosL = evalHandPosL,
						hasHandR = evalHasHandR,
						handPosR = evalHandPosR,
						yFloorM = yFloorM,
						workspace = ws,
						pacer = pacer,
						paceEpoch = epoch,
						paceEpochSource = if (pacer != null) stateGenAtomic else null,
					)
				}
				aborted = pacer != null && pacer.shouldAbort(stateGenAtomic)
				val det = detailed
				if (det != null && !aborted) {
					val res = det.autoId
					val filteredCands = if (qMaskSnapshot == 0 || res.swapCandidates.isEmpty()) {
						res.swapCandidates
					} else {
						res.swapCandidates.filter { cand ->
							(qMaskSnapshot and ((1 shl cand.roleA) or (1 shl cand.roleB))) == 0
						}
					}
					if (res.ok && filteredCands.isNotEmpty()) {
						val lrSwapFlag = res.snrLr >= SNR_LR_ALERT &&
							res.wSignedCm < -W_SIGNED_ALERT_CM &&
							filteredCands.any { it.roleA == IkDefaults.IMU_L_THIGH && it.roleB == IkDefaults.IMU_R_THIGH }
						val uaSwapFlag = res.snrUa >= SNR_UA_ALERT &&
							res.wUaCm < -W_UA_ALERT_CM &&
							filteredCands.any { it.roleA == IkDefaults.IMU_L_UA && it.roleB == IkDefaults.IMU_R_UA }
						val effGap = if (qMaskSnapshot != 0) filteredCands[0].gapScore else det.bestTreeGap
						val treeSwapFlag = (effGap >= TREE_GAP_ALERT && det.bestNormResDrop >= NORM_RES_DROP_ALERT) ||
							(effGap >= STRONG_TREE_GAP_ALERT && det.bestNormResDrop >= STRONG_NORM_RES_DROP_ALERT)
						val handArmSwap = filteredCands.any { it.roleA == IkDefaults.IMU_L_UA && it.roleB == IkDefaults.IMU_R_UA } &&
							res.snrLr >= 12.0 &&
							det.bestNormResDrop >= STRONG_NORM_RES_DROP_ALERT
						val hipWaistGravitySwap = filteredCands.any {
							it.roleA == IkDefaults.IMU_HIP && it.roleB == IkDefaults.IMU_WAIST && it.gapScore >= HIP_WAIST_GAP_ALERT
						}

						if (lrSwapFlag || uaSwapFlag || treeSwapFlag || handArmSwap || hipWaistGravitySwap) {
							val primary = filteredCands[0]
							// In-place R_z(k*90) accel-polarity discriminator: suppress false swap alerts
							// caused by an inverted sensor accelerometer rather than physically swapped trackers.
							val isPolarityBug = isExplainedByInPlaceAccelPolarity(
								n = n,
								yFloorM = yFloorM,
								ws = ws,
								pacer = pacer,
								epoch = epoch,
								detailed = det,
								primary = primary,
								lrSwapFlag = lrSwapFlag,
								uaSwapFlag = uaSwapFlag,
							)
							aborted = pacer != null && pacer.shouldAbort(stateGenAtomic)
							if (!aborted && !isPolarityBug) {
								val msg = "Possible tracker swap detected: ${primary.label}"
								candidateAlert = SwapAlert(
									candidates = filteredCands,
									primary = primary,
									message = msg,
									timestampS = nowS,
									snrLr = res.snrLr,
									wSignedCm = res.wSignedCm,
									snrUa = res.snrUa,
									wUaCm = res.wUaCm,
									treeGapScore = effGap,
								)
							}
						}
					}
				}
			} finally {
				if (qBackedUp && qSlot >= 0) {
					val qBak = ws.polBackupSlotQ
					for (i in 0 until n) {
						val src = i * 3
						val dst = i * 27 + qSlot * 3
						evalARaw[dst + 0] = qBak[src + 0]
						evalARaw[dst + 1] = qBak[src + 1]
						evalARaw[dst + 2] = qBak[src + 2]
					}
				}
				pacer?.endPass()
			}

			if (detailed == null || aborted) {
				synchronized(ringLock) {
					if (stateGenAtomic.get() == epoch && !isDismissed) {
						if (!aborted) {
							lastEvalEpoch = epoch
							lastEvalSeq = curSeq
							lastEvalFloorY = yFloorM
						}
						return activeAlert
					}
					return null
				}
			}

			synchronized(ringLock) {
				if (stateGenAtomic.get() != epoch || isDismissed) {
					return null
				}
				lastEvalEpoch = epoch
				lastEvalSeq = curSeq
				lastEvalFloorY = yFloorM
				activeAlert = candidateAlert
				return candidateAlert
			}
		} finally {
			if (workspaceReleaseRequested || isDismissed) {
				evalWorkspace = null
				workspaceReleaseRequested = false
			}
			evalLock.unlock()
			// Close the narrow window where tryReleaseWorkspaceNonBlocking() sets workspaceReleaseRequested = true
			// and misses tryLock() just before evalLock.unlock() above.
			if (workspaceReleaseRequested && evalLock.tryLock()) {
				try {
					if (workspaceReleaseRequested || isDismissed) {
						evalWorkspace = null
						workspaceReleaseRequested = false
					}
				} finally {
					evalLock.unlock()
				}
			}
		}
	}

	/**
	 * Tests whether rotating sensor-local acceleration of [primary.roleA] or [primary.roleB]
	 * in-place by `R_z(k*90)` (`k = 2, 1, 3`) WITHOUT swapping body slots eliminates the swap
	 * candidate while strongly improving the unswapped kinematic tree fit above the putative swap.
	 * Uses pre-allocated [ws.polBackupSlotA] and restores [evalARaw] cleanly in a `finally` block.
	 */
	private fun isExplainedByInPlaceAccelPolarity(
		n: Int,
		yFloorM: Double,
		ws: BlindTrackerAutoId.Companion.EvalWorkspace,
		pacer: CooperativePacer?,
		epoch: Long,
		detailed: BlindTrackerAutoId.SwapEvalResult,
		primary: SwapCandidate,
		lrSwapFlag: Boolean,
		uaSwapFlag: Boolean,
	): Boolean {
		val scAssigned0 = detailed.assignedTreeScore
		if (!scAssigned0.isFinite()) return false
		val roleA = primary.roleA
		val roleB = primary.roleB
		if (roleA !in 0 until NUM_TRACKERS || roleB !in 0 until NUM_TRACKERS) return false
		val scSwapped0 = scAssigned0 + primary.gapScore
		ws.ensureFull(n)
		val backup = ws.polBackupSlotA

		for (slotIdx in 0..1) {
			val slot = if (slotIdx == 0) roleA else roleB
			if (slotIdx == 1 && slot == roleA) continue
			for (i in 0 until n) {
				val src = i * 27 + slot * 3
				val dst = i * 3
				backup[dst + 0] = evalARaw[src + 0]
				backup[dst + 1] = evalARaw[src + 1]
				backup[dst + 2] = evalARaw[src + 2]
			}
			try {
				for (opIdx in 0..2) {
					val op = when (opIdx) {
						0 -> IkDefaults.O24_RZ_180
						1 -> IkDefaults.O24_RZ_90
						else -> IkDefaults.O24_RZ_270
					}
					applyInPlaceSlotRzOp(n, slot, op, backup)
					val alt = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
						n = n,
						tSec = evalTSec,
						ph = evalPh,
						hmdRot = evalHmdRot,
						connMask = evalConnMask,
						freshMask = evalFreshMask,
						qRaw = evalQRaw,
						aRaw = evalARaw,
						hasHandL = evalHasHandL,
						handPosL = evalHandPosL,
						hasHandR = evalHasHandR,
						handPosR = evalHandPosR,
						yFloorM = yFloorM,
						workspace = ws,
						pacer = pacer,
						paceEpoch = epoch,
						paceEpochSource = if (pacer != null) stateGenAtomic else null,
					) ?: return false
					val scAlt = alt.assignedTreeScore
					if (!alt.autoId.ok || !scAlt.isFinite()) continue
					if ((scAlt - scAssigned0) < 0.35 || scAlt < (scSwapped0 - 0.15)) continue
					var stillHasPair = false
					val cands = alt.autoId.swapCandidates
					for (ci in 0 until cands.size) {
						val c = cands[ci]
						if ((c.roleA == roleA && c.roleB == roleB) || (c.roleA == roleB && c.roleB == roleA)) {
							stillHasPair = true
							break
						}
					}
					if (stillHasPair) continue
					if (lrSwapFlag && alt.autoId.snrLr >= SNR_LR_ALERT && alt.autoId.wSignedCm < -W_SIGNED_ALERT_CM) {
						continue
					}
					if (uaSwapFlag && alt.autoId.snrUa >= SNR_UA_ALERT && alt.autoId.wUaCm < -W_UA_ALERT_CM) {
						continue
					}
					return true
				}
			} finally {
				for (i in 0 until n) {
					val src = i * 3
					val dst = i * 27 + slot * 3
					evalARaw[dst + 0] = backup[src + 0]
					evalARaw[dst + 1] = backup[src + 1]
					evalARaw[dst + 2] = backup[src + 2]
				}
			}
		}
		return false
	}

	private fun applyInPlaceSlotRzOp(
		n: Int,
		slot: Int,
		op: Int,
		backupSlotA: FloatArray,
	) {
		val slotQOff = slot * 4
		val slotAOff = slot * 3
		for (i in 0 until n) {
			val bOff = i * 3
			val ax = backupSlotA[bOff + 0].toDouble()
			val ay = backupSlotA[bOff + 1].toDouble()
			val az = backupSlotA[bOff + 2].toDouble()
			val qOff = i * 36 + slotQOff
			val aDst = i * 27 + slotAOff
			var qx = evalQRaw[qOff + 0].toDouble()
			var qy = evalQRaw[qOff + 1].toDouble()
			var qz = evalQRaw[qOff + 2].toDouble()
			var qw = evalQRaw[qOff + 3].toDouble()
			val qNorm2 = qx * qx + qy * qy + qz * qz + qw * qw
			if (!qNorm2.isFinite() || qNorm2 <= 1e-12 || !ax.isFinite() || !ay.isFinite() || !az.isFinite()) {
				evalARaw[aDst + 0] = backupSlotA[bOff + 0]
				evalARaw[aDst + 1] = backupSlotA[bOff + 1]
				evalARaw[aDst + 2] = backupSlotA[bOff + 2]
				continue
			}
			val inv = 1.0 / sqrt(qNorm2)
			qx *= inv
			qy *= inv
			qz *= inv
			qw *= inv

			// a_sens = q_raw^-1 * a_raw
			val ix = -qx
			val iy = -qy
			val iz = -qz
			val t1x = 2.0 * (iy * az - iz * ay)
			val t1y = 2.0 * (iz * ax - ix * az)
			val t1z = 2.0 * (ix * ay - iy * ax)
			val sx = ax + qw * t1x + (iy * t1z - iz * t1y)
			val sy = ay + qw * t1y + (iz * t1x - ix * t1z)
			val sz = az + qw * t1z + (ix * t1y - iy * t1x)

			// Apply R_z(k*90) in sensor frame
			val rx: Double
			val ry: Double
			when (op) {
				IkDefaults.O24_RZ_180 -> {
					rx = -sx
					ry = -sy
				}

				IkDefaults.O24_RZ_90 -> {
					rx = -sy
					ry = sx
				}

				else -> {
					rx = sy
					ry = -sx
				}
			}

			// Rotate back to raw-world: a_raw' = q_raw * (rx, ry, sz)
			val t2x = 2.0 * (qy * sz - qz * ry)
			val t2y = 2.0 * (qz * rx - qx * sz)
			val t2z = 2.0 * (qx * ry - qy * rx)
			evalARaw[aDst + 0] = (rx + qw * t2x + (qy * t2z - qz * t2y)).toFloat()
			evalARaw[aDst + 1] = (ry + qw * t2y + (qz * t2x - qx * t2z)).toFloat()
			evalARaw[aDst + 2] = (sz + qw * t2z + (qx * t2y - qy * t2x)).toFloat()
		}
	}

	private fun detectMotionFrame(
		phX: Float,
		phY: Float,
		phZ: Float,
		qhX: Float,
		qhY: Float,
		qhZ: Float,
		qhW: Float,
		connMask: Int,
		freshMask: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
	): Boolean {
		var moving = false
		if (hasPrevMotionSample) {
			val dx = phX - prevMotionHmdPos[0]
			val dy = phY - prevMotionHmdPos[1]
			val dz = phZ - prevMotionHmdPos[2]
			if (dx * dx + dy * dy + dz * dz > 1.6e-5f) {
				moving = true
			}
			val hDot = abs(
				qhX *
					prevMotionHmdRot[0] +
					qhY *
					prevMotionHmdRot[1] +
					qhZ *
					prevMotionHmdRot[2] +
					qhW *
					prevMotionHmdRot[3],
			)
			if (1.0f - hDot > 5.0e-6f) {
				moving = true
			}
		}

		val activeMask = connMask and freshMask
		for (k in 0 until NUM_TRACKERS) {
			val qo = k * 4
			val qx = qRaw36[qo + 0]
			val qy = qRaw36[qo + 1]
			val qz = qRaw36[qo + 2]
			val qw = qRaw36[qo + 3]
			if ((activeMask and (1 shl k)) != 0) {
				val ao = k * 3
				val ax = aRaw27[ao + 0]
				val ay = aRaw27[ao + 1]
				val az = aRaw27[ao + 2]
				if (ax * ax + ay * ay + az * az > 0.09f) {
					moving = true
				}
				if (hasPrevMotionSample) {
					val dot = abs(
						qx *
							prevMotionQRaw[qo + 0] +
							qy *
							prevMotionQRaw[qo + 1] +
							qz *
							prevMotionQRaw[qo + 2] +
							qw *
							prevMotionQRaw[qo + 3],
					)
					if (1.0f - dot > 5.0e-6f) {
						moving = true
					}
				}
			}
			prevMotionQRaw[qo + 0] = qx
			prevMotionQRaw[qo + 1] = qy
			prevMotionQRaw[qo + 2] = qz
			prevMotionQRaw[qo + 3] = qw
		}

		prevMotionHmdPos[0] = phX
		prevMotionHmdPos[1] = phY
		prevMotionHmdPos[2] = phZ
		prevMotionHmdRot[0] = qhX
		prevMotionHmdRot[1] = qhY
		prevMotionHmdRot[2] = qhZ
		prevMotionHmdRot[3] = qhW
		hasPrevMotionSample = true
		return moving
	}
}

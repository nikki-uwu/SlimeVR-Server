package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Asynchronous 50 Hz / 5-minute / 5-15 s-lag Background Reference Estimator.
 *
 * Runs a non-causal sliding-window zero-phase physics reconstructor (8th-order `zpSVF4`,
 * 6-DOF Cauchy-4 strap lever-arm solver with zero-alloc 6x6 cyclic Jacobi, 9x9 circular `S^1`
 * factor graph + forward-backward Markov smoother, Reference v3 Fix A unified pure-yaw reset
 * gauge, Reference v3 Fix B 6-DOF VR controller arm closure, and Cue A/C/B mounting with
 * circular Fisher continuity) on a dedicated low-impact daemon thread (`ThreadRole.BACKGROUND_SMOOTHER`)
 * micro-sliced via [CooperativePacer].
 *
 * Design invariants:
 * - Total lazily allocated arena strictly `<= 6.50 MiB` (`6,815,744 B`), freed on disable/shutdown.
 * - `0 B/tick` on the 200 Hz pose thread (`< 3 us/tick` active, `< 0.05 us/tick` disabled).
 * - `0 B/slice` on the background worker thread across all `CooperativePacer` micro-slices.
 * - Strictly causal publication with zero upstream feedback into raw sensor fusion.
 * - Pure ASCII, Android API 26 safe (`:server:core` zero desktop/JNA/HTTP/Stream dependencies).
 */
class BackgroundReferenceEstimator @JvmOverloads constructor(
	internal val startBackgroundWorker: Boolean = true,
	internal val pacerBudgetNs: Long = CooperativePacer.DEFAULT_BUDGET_NS,
	internal val pacerParkNs: Long = CooperativePacer.DEFAULT_PARK_NS,
	internal val pacerCheckStride: Int = CooperativePacer.DEFAULT_CHECK_STRIDE,
) {
	/** Reset event categories preserving pure-yaw continuity vs full/mounting hard splits. */
	enum class ResetType(val code: Int) {
		START(0),
		YAW(1),
		MOUNTING(2),
		FULL(3),
		RECENTER(4),
		STRAP_SLIP(5),
		MOUNTING_ONLY(6),
	}

	/**
	 * Pre-allocated double-buffered publication snapshot consumed lock-free by live modules
	 * (`AutoHeadingRecovery`, `OnlineTrackerPositionEstimator`, `OnlineMountingEstimator`).
	 */
	class BackgroundReferenceResult {
		@JvmField var valid: Boolean = false

		@JvmField var solveSeq: Long = 0L

		@JvmField var rc: Int = 0

		@JvmField var mountEpoch: Int = 0

		@JvmField var tPubSec: Double = 0.0

		@JvmField var tSolveSec: Double = 0.0

		/** End session timestamp (s) of the solved window (equal to [tSolveSec]). */
		@JvmField var windowEndTSec: Double = 0.0

		/** Effective duration (s) of the latest mounting epoch inside the solved window. */
		@JvmField var windowDurSec: Double = 0.0

		@JvmField var topologyMode6T: Boolean = false

		@JvmField var hasLeftArm: Boolean = false

		@JvmField var hasRightArm: Boolean = false

		/** Smoothed heading yaw correction at [tPubSec] (deg, left-multiplied `R_y(+psi)`). */
		@JvmField val psiBgDeg = DoubleArray(NUM_IMUS)

		/** Exact 9x9 smoothed information matrix at [tPubSec] (`rad^-2`, row-major). */
		@JvmField val lsPub9x9 = DoubleArray(NUM_IMUS * NUM_IMUS)

		/** Marginal smoothed 1-sigma heading uncertainty at [tPubSec] (deg). */
		@JvmField val sigmaBgDeg = DoubleArray(NUM_IMUS) { 90.0 }

		/** Per-slot observability state (`0=UNOBSERVABLE`, `1=BRIDGED`, `2=OBSERVED`). */
		@JvmField val obsState = IntArray(NUM_IMUS)

		/** 3D strap lever arms in raw unmounted `r_adj` frame (`9 edges x [up3, uc3]` m). */
		@JvmField val uBg = Array(NUM_EDGES_TOTAL) { DoubleArray(6) }

		/** Total 6x6 strap Gram matrix per edge (`9 x 36`, row-major, raw `r_adj` frame). */
		@JvmField val gBg = Array(NUM_EDGES_TOTAL) { DoubleArray(36) }

		/** Total 6-DOF unbiased strap normal-equation RHS per edge (`9 x 6`, raw `r_adj` frame). */
		@JvmField val rhsBg = Array(NUM_EDGES_TOTAL) { DoubleArray(6) }

		/** True iff [rhsBg] contains valid unbiased data normal-equation RHS for direct Bayesian fusion. */
		@JvmField val hasRhsBg = BooleanArray(NUM_EDGES_TOTAL)

		/** Minimum eigenvalue of total 6x6 Gram matrix per edge (GREEN requires `>= 12.0`). */
		@JvmField val minEigBg = DoubleArray(NUM_EDGES_TOTAL)

		/** True iff no strap slip was detected on parent or child of edge `e` in this window. */
		@JvmField val slipCleanBg = BooleanArray(NUM_EDGES_TOTAL)

		/** Mounting yaw offsets for body/leg slots `0..6` (deg, right-multiplied `R_y(-m)`). */
		@JvmField val mBgDeg = DoubleArray(MOUNT_SLOTS)

		/** Circular Fisher information for body/leg slots `0..6` (`rad^-2`; `<= 0` means no pull). */
		@JvmField val mountFisher = DoubleArray(MOUNT_SLOTS)

		/** Per-arm VR controller circular-HMM active bitmask at [tPubSec] (`bit 0 = L_UA`, `bit 1 = R_UA`). */
		@JvmField var armCtrlActiveMask: Int = 0

		/** A held first acquisition still has its raw HMM result; only the heading consumer receives this override. */
		@JvmField var armGuardHeldMask: Int = 0

		@JvmField var armGuardHeldYawDeg: Double = 0.0

		@JvmField var armSolveEpoch: Long = -1L

		/** Per-arm estimated effective forearm+grip length `d_eff` (m; index `0 = L_UA`, `1 = R_UA`). */
		@JvmField val armCtrlDeffM = FloatArray(2)

		/** Per-arm circular-HMM local posterior 1-sigma uncertainty at [tPubSec] (deg; index `0 = L_UA`, `1 = R_UA`). */
		@JvmField val armCtrlSigmaDeg = FloatArray(2) { 90f }

		/** Pure current-window strap lever arms (`9 edges x 6`, m; `E0..E5` populated for M4a re-anchor). */
		@JvmField val uWinBg = DoubleArray(NUM_EDGES_TOTAL * 6)

		/** True iff pure current-window strap estimate passed EIV + bounce + residual clean gate (`E0..E5`). */
		@JvmField val windowStrapClean = BooleanArray(NUM_EDGES_TOTAL)

		/** Bitmask of edges (`bit e` for `e in 0..5`) passing the M4a window strap-clean gate. */
		@JvmField var windowStrapCleanMask: Int = 0

		fun clear() {
			valid = false
			solveSeq = 0L
			rc = 0
			mountEpoch = 0
			tPubSec = 0.0
			tSolveSec = 0.0
			windowEndTSec = 0.0
			windowDurSec = 0.0
			topologyMode6T = false
			hasLeftArm = false
			hasRightArm = false
			psiBgDeg.fill(0.0)
			lsPub9x9.fill(0.0)
			sigmaBgDeg.fill(90.0)
			obsState.fill(OBS_UNOBSERVABLE)
			for (e in 0 until NUM_EDGES_TOTAL) {
				uBg[e].fill(0.0)
				gBg[e].fill(0.0)
				rhsBg[e].fill(0.0)
				hasRhsBg[e] = false
				minEigBg[e] = 0.0
				slipCleanBg[e] = false
			}
			mBgDeg.fill(0.0)
			mountFisher.fill(0.0)
			armCtrlActiveMask = 0
			armGuardHeldMask = 0
			armGuardHeldYawDeg = 0.0
			armSolveEpoch = -1L
			armCtrlDeffM.fill(0f)
			armCtrlSigmaDeg.fill(90f)
			uWinBg.fill(0.0)
			windowStrapClean.fill(false)
			windowStrapCleanMask = 0
		}

		fun copyFrom(src: BackgroundReferenceResult) {
			valid = src.valid
			solveSeq = src.solveSeq
			rc = src.rc
			mountEpoch = src.mountEpoch
			tPubSec = src.tPubSec
			tSolveSec = src.tSolveSec
			windowEndTSec = src.windowEndTSec
			windowDurSec = src.windowDurSec
			topologyMode6T = src.topologyMode6T
			hasLeftArm = src.hasLeftArm
			hasRightArm = src.hasRightArm
			System.arraycopy(src.psiBgDeg, 0, psiBgDeg, 0, NUM_IMUS)
			System.arraycopy(src.lsPub9x9, 0, lsPub9x9, 0, NUM_IMUS * NUM_IMUS)
			System.arraycopy(src.sigmaBgDeg, 0, sigmaBgDeg, 0, NUM_IMUS)
			System.arraycopy(src.obsState, 0, obsState, 0, NUM_IMUS)
			for (e in 0 until NUM_EDGES_TOTAL) {
				System.arraycopy(src.uBg[e], 0, uBg[e], 0, 6)
				System.arraycopy(src.gBg[e], 0, gBg[e], 0, 36)
				System.arraycopy(src.rhsBg[e], 0, rhsBg[e], 0, 6)
				hasRhsBg[e] = src.hasRhsBg[e]
				minEigBg[e] = src.minEigBg[e]
				slipCleanBg[e] = src.slipCleanBg[e]
			}
			System.arraycopy(src.mBgDeg, 0, mBgDeg, 0, MOUNT_SLOTS)
			System.arraycopy(src.mountFisher, 0, mountFisher, 0, MOUNT_SLOTS)
			armCtrlActiveMask = src.armCtrlActiveMask
			armGuardHeldMask = src.armGuardHeldMask
			armGuardHeldYawDeg = src.armGuardHeldYawDeg
			armSolveEpoch = src.armSolveEpoch
			System.arraycopy(src.armCtrlDeffM, 0, armCtrlDeffM, 0, 2)
			System.arraycopy(src.armCtrlSigmaDeg, 0, armCtrlSigmaDeg, 0, 2)
			System.arraycopy(src.uWinBg, 0, uWinBg, 0, NUM_EDGES_TOTAL * 6)
			System.arraycopy(src.windowStrapClean, 0, windowStrapClean, 0, NUM_EDGES_TOTAL)
			windowStrapCleanMask = src.windowStrapCleanMask
		}

		internal fun approxBytes(): Long = (
			NUM_IMUS *
				8L +
				NUM_IMUS *
				NUM_IMUS *
				8L +
				NUM_IMUS *
				8L +
				NUM_IMUS *
				4L +
				NUM_EDGES_TOTAL *
				(6L * 8L + 36L * 8L + 6L * 8L + 1L + 8L + 1L + 6L * 8L + 1L) +
				MOUNT_SLOTS *
				16L +
				80L
			)
	}

	/** Lightweight telemetry snapshot for status API and diagnostics. */
	data class BackgroundReferenceSnapshot(
		val enabled: Boolean,
		val running: Boolean,
		val buffersAllocated: Boolean,
		val allocatedBytes: Long,
		val valid: Boolean,
		val solveSeq: Long,
		val solvesCompleted: Long,
		val solvesSkippedIdle: Long,
		val solvesAborted: Long,
		val lastSolveCpuMs: Double,
		val lastSolveWallMs: Double,
		val lastDutyCycle: Double,
		val ringFrames: Int,
		val ringSeconds: Double,
		val lastPubLagSec: Double,
		val rc: Int,
		val mountEpoch: Int,
		val obsSlots: Int,
		val greenStrapEdges: Int,
		val mountObservedSlots: Int,
	)

	/** Internal solver diagnostic summary for unit test verification. */
	internal data class DiagSummary(
		val segmentsSolved: Int,
		val yawChainsSmoothed: Int,
		val armFixBActiveMask: Int,
		val slipCount: Int,
		val bumpCount: Int,
		val exitingStrapFrames: Int,
		val abortedByOverwrite: Boolean,
		val abortedByEpoch: Boolean,
	)

	/**
	 * Single lazily allocated primitive arena (`<= 6.50 MiB` total, zero object arrays).
	 * Allocated on first active ingest and released cleanly on `shutdown()` or disable.
	 */
	internal class Arena {
		init {
			check(ArmAcquisitionGuard.SCRATCH_DOUBLES <= HMM_BIN_META_OFF)
			check(LOCW_ARM_SNAP_META_CH1 + 6 <= MAX_GRID * GRID_LOCW_STRIDE)
		}

		// Lock-free SPSC ring (RING_CAP = 16,384, 280 B/frame = 4,587,520 B)
		val ringTSec = DoubleArray(RING_CAP)
		val ringImuQ3 = FloatArray(RING_CAP * 27)
		val ringImuAcc = FloatArray(RING_CAP * 27)
		val ringHmdPos = FloatArray(RING_CAP * 3)
		val ringHmdQ3 = FloatArray(RING_CAP * 3)
		val ringHandPos = FloatArray(RING_CAP * 6)
		val ringRc = IntArray(RING_CAP)
		val ringFlags = IntArray(RING_CAP)

		// Per-window frame metadata & quantized zp4 up-vectors (225,000 B)
		val segFlags = ByteArray(MAX_WIN)
		val segUpY7 = ShortArray(MAX_WIN * MOUNT_SLOTS)

		// Zero-alloc 1-channel zero-phase filter buffers (366,144 B)
		val filtTExt = DoubleArray(MAX_WIN + 2 * MAX_PAD)
		val filtXExt = DoubleArray(MAX_WIN + 2 * MAX_PAD)
		val filtFwd = DoubleArray(MAX_WIN + 2 * MAX_PAD)

		// Streaming 25 Hz 2-tracker edge-pair cache + HMD ah_f (810,000 B; reused by Fix B & Mount)
		val trkBufA = FloatArray(MAX_CACHE * 12)
		val trkBufB = FloatArray(MAX_CACHE * 12)
		val hmdAhf = FloatArray(MAX_CACHE * 3)

		// 0.5 s grid arrays covering all segments in window (MAX_GRID = 610, 749,080 B)
		val gridTG = DoubleArray(MAX_GRID)
		val gridObs = DoubleArray(MAX_GRID * GRID_OBS_STRIDE)
		val armGuard = ArmAcquisitionGuard(gridObs)
		var snapHeldArmPair: Long = 0L
		var snapArmStateFlags: Int = 0
		var armHoldCandidates = 0
		val gridLocW = DoubleArray(MAX_GRID * GRID_LOCW_STRIDE)
		val gridLf = DoubleArray(MAX_GRID * GRID_LF_STRIDE)
		val gridVec64 = DoubleArray(MAX_GRID * GRID_VEC64_STRIDE)
		val gridDiag32 = FloatArray(MAX_GRID * GRID_DIAG32_STRIDE)
		val gridByte = ByteArray(MAX_GRID * GRID_BYTE_STRIDE)

		// Pose-thread 12 Hz Butterworth AA LPF state (70 scalar channels + 10 hemisphere prev quats)
		val aaY = DoubleArray(AA_CHANNELS)
		val aaV = DoubleArray(AA_CHANNELS)
		val aaPrevX = DoubleArray(AA_CHANNELS)
		val aaPrevQ = DoubleArray(10 * 4)

		// Zero-alloc Huber 2D alignment scratch (11,264 B)
		val huberTx = DoubleArray(HUBER_CAP)
		val huberTz = DoubleArray(HUBER_CAP)
		val huberSx = DoubleArray(HUBER_CAP)
		val huberSz = DoubleArray(HUBER_CAP)
		val huberW = DoubleArray(HUBER_CAP)
		val huberActIdx = IntArray(HUBER_CAP)

		// Zero-alloc 9x9 and 6x6 linear algebra scratch (8,064 B)
		val mat9A = DoubleArray(81)
		val mat9B = DoubleArray(81)
		val mat9C = DoubleArray(81)
		val mat9D = DoubleArray(81)
		val mat9E = DoubleArray(81)
		val mat9F = DoubleArray(81)
		val mat9G = DoubleArray(81)
		val mat9H = DoubleArray(81)
		val vec9A = DoubleArray(9)
		val vec9B = DoubleArray(9)
		val vec9C = DoubleArray(9)
		val vec9D = DoubleArray(9)
		val vec9E = DoubleArray(9)
		val vec9F = DoubleArray(9)
		val vec9G = DoubleArray(9)
		val vec9H = DoubleArray(9)
		val vec9I = DoubleArray(9)
		val vec9J = DoubleArray(9)
		val mat6A = DoubleArray(36)
		val mat6B = DoubleArray(36)
		val mat6C = DoubleArray(36)
		val mat6D = DoubleArray(36)
		val vec6A = DoubleArray(6)
		val vec6B = DoubleArray(6)
		val vec6C = DoubleArray(6)
		val vec6D = DoubleArray(6)

		// Strap solver working buffers & persistent exiting-only prior (13,392 B)
		val uPass0 = DoubleArray(NUM_EDGES_TOTAL * 6)
		val uPass1 = DoubleArray(NUM_EDGES_TOTAL * 6)
		val uChPass0 = DoubleArray(3)
		val uChPass1 = DoubleArray(3)
		val gDataSeg = DoubleArray(NUM_EDGES_TOTAL * 36)
		val rhsDataSeg = DoubleArray(NUM_EDGES_TOTAL * 6)
		val gRun = DoubleArray(NUM_EDGES_TOTAL * 36)
		val rhsRun = DoubleArray(NUM_EDGES_TOTAL * 6)
		val gExitNext = DoubleArray(NUM_EDGES_TOTAL * 36)
		val rhsExitNext = DoubleArray(NUM_EDGES_TOTAL * 6)
		val gPrior = DoubleArray(NUM_EDGES_TOTAL * 36)
		val rhsPrior = DoubleArray(NUM_EDGES_TOTAL * 6)
		val segMinEig = DoubleArray(NUM_EDGES_TOTAL)
		val segSlipFound = BooleanArray(NUM_IMUS)
		val calEdgeYaw = DoubleArray(NUM_EDGES_TOTAL)
		val calEdgeLocked = BooleanArray(NUM_EDGES_TOTAL)

		// Segment & Fix A chain scratch (MAX_SEGS = 8, ~7.4 KB)
		val segStartIdx = IntArray(MAX_SEGS)
		val segEndIdx = IntArray(MAX_SEGS)
		val segRc = IntArray(MAX_SEGS)
		val segRstType = IntArray(MAX_SEGS)
		val segAtRcStart = BooleanArray(MAX_SEGS)
		val segValid = BooleanArray(MAX_SEGS)
		val segGridOff = IntArray(MAX_SEGS)
		val segGridLen = IntArray(MAX_SEGS)
		val segTSess0 = DoubleArray(MAX_SEGS)
		val segTSess1 = DoubleArray(MAX_SEGS)
		val segDtMed = DoubleArray(MAX_SEGS)
		val chainId = IntArray(MAX_SEGS)
		val chainDhw = DoubleArray(MAX_SEGS * NUM_IMUS)
		val chainLDiff = DoubleArray(MAX_SEGS * NUM_IMUS)
		val chainQRob = DoubleArray(MAX_SEGS * NUM_IMUS)
		val chainMuPre = DoubleArray(MAX_SEGS * NUM_IMUS)
		val chainLPre = DoubleArray(MAX_SEGS * 81)
		val chainMuPost = DoubleArray(MAX_SEGS * NUM_IMUS)
		val chainLPost = DoubleArray(MAX_SEGS * 81)

		// Reference v3.1 circular-HMM exiting priors, solve-local outputs & sort scratch (~4.0 KB)
		val logPExitArm = DoubleArray(2 * ARM_HMM_K)
		val armPriorValid = BooleanArray(2)
		val armPriorRc = IntArray(2) { -1 }
		val armPriorTSec = DoubleArray(2)
		val logPExitArmCh1 = DoubleArray(2 * ARM_HMM_K)
		val armPriorValidCh1 = BooleanArray(2)
		val armPriorRcCh1 = IntArray(2) { -1 }
		val armPriorTSecCh1 = DoubleArray(2)
		val armDeffPrev = DoubleArray(2)
		val armDeffAccLoss = FloatArray(2 * ARM_DEFF_GRID_MAX)
		val armDeffAccW = DoubleArray(2)
		val armCh2MRad = DoubleArray(2)
		val armCh2MValid = DoubleArray(2)
		val armCh2MN = DoubleArray(2)
		val armCh2MT = DoubleArray(2) { -1e9 }
		val armCh2CandMRad = DoubleArray(2)
		val armCh2CandMValid = DoubleArray(2)
		val armCh2CandMN = DoubleArray(2)
		val armCh2CandMT = DoubleArray(2) { -1e9 }
		val armCh2Stats = DoubleArray(7)
		val armCandValid = BooleanArray(2)
		val armCandRc = IntArray(2) { -1 }
		val armCandTSec = DoubleArray(2)
		val armCandValidCh1 = BooleanArray(2)
		val armCandRcCh1 = IntArray(2) { -1 }
		val armCandTSecCh1 = DoubleArray(2)
		val armCandDeff = DoubleArray(2)
		val armOutDeff = FloatArray(2)
		val armOutSigmaDeg = FloatArray(2)
		var armOutActiveMask: Int = 0
		val sortBuf = DoubleArray(SORT_BUF_CAP)

		// ResetEventRing (32 recent reset transitions for exact Fix A Delta_hw, ~5.2 KB)
		val rstRcOld = IntArray(RESET_RING_CAP)
		val rstRcNew = IntArray(RESET_RING_CAP)
		val rstType = IntArray(RESET_RING_CAP)
		val rstTSec = DoubleArray(RESET_RING_CAP)
		val rstDeltaHw = DoubleArray(RESET_RING_CAP * NUM_IMUS)
		val rstLDiff = DoubleArray(RESET_RING_CAP * NUM_IMUS)

		// Atomic solve-local snapshots of persistent priors (1,593 B; freed on releaseBuffers)
		var snapUseWarmStart: Boolean = true
		var snapMountEpoch: Int = 0
		var snapLastExitedTSec: Double = -1e9
		var snapLastSolveTSec: Double = -1e9
		var snapSolveStrideS: Double = STRIDE_S
		var snapCausalStandHmdY: Double = 1.62
		var snapCausalStandCount: Int = 0
		var snapYawPriorValid: Boolean = false
		var snapYawPriorRc: Int = -1
		var snapYawPriorTSec: Double = 0.0
		val snapYawPriorMu = DoubleArray(NUM_IMUS)
		val snapYawPriorL = DoubleArray(NUM_IMUS * NUM_IMUS)
		val snapMountPriorC = DoubleArray(MOUNT_SLOTS)
		val snapMountPriorS = DoubleArray(MOUNT_SLOTS)
		val snapMountPriorF = DoubleArray(MOUNT_SLOTS)
		val snapCalPriorRc = IntArray(CAL_PRIOR_HIST_CAP) { -1 }
		var snapCalPriorWriteIdx: Int = 0
		var snapCalPriorLastSlot: Int = -1
		val snapCalPriorEdgeYaw = DoubleArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
		val snapCalPriorEdgeLocked = BooleanArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)

		fun exactBytes(): Long {
			var b = 0L
			// Ring
			b += ringTSec.size * 8L + ringImuQ3.size * 4L + ringImuAcc.size * 4L
			b += ringHmdPos.size * 4L + ringHmdQ3.size * 4L + ringHandPos.size * 4L
			b += ringRc.size * 4L + ringFlags.size * 4L
			// Seg + Filter + Cache
			b += segFlags.size.toLong() + segUpY7.size * 2L
			b += (filtTExt.size + filtXExt.size + filtFwd.size) * 8L
			b += (trkBufA.size + trkBufB.size + hmdAhf.size) * 4L
			// Grid
			b += (gridTG.size + gridObs.size + gridLocW.size + gridLf.size + gridVec64.size) * 8L
			b += gridDiag32.size * 4L + gridByte.size.toLong()
			// AA + Huber
			b += (aaY.size + aaV.size + aaPrevX.size + aaPrevQ.size) * 8L
			b += (huberTx.size + huberTz.size + huberSx.size + huberSz.size + huberW.size) * 8L + huberActIdx.size * 4L
			// LinAlg
			b += (8L * 81L + 10L * 9L + 4L * 36L + 4L * 6L) * 8L
			// Strap + Seg/Chain + Arm + ResetRing
			b += (
				uPass0.size +
					uPass1.size +
					uChPass0.size +
					uChPass1.size +
					gDataSeg.size +
					rhsDataSeg.size +
					gRun.size +
					rhsRun.size +
					gExitNext.size +
					rhsExitNext.size +
					gPrior.size +
					rhsPrior.size +
					segMinEig.size +
					calEdgeYaw.size
				) *
				8L +
				segSlipFound.size +
				calEdgeLocked.size
			b += (
				segStartIdx.size +
					segEndIdx.size +
					segRc.size +
					segRstType.size +
					segGridOff.size +
					segGridLen.size +
					chainId.size
				) *
				4L +
				segAtRcStart.size +
				segValid.size +
				(
					segTSess0.size +
						segTSess1.size +
						segDtMed.size +
						chainDhw.size +
						chainLDiff.size +
						chainQRob.size +
						chainMuPre.size +
						chainLPre.size +
						chainMuPost.size +
						chainLPost.size
					) *
				8L
			b += (
				logPExitArm.size +
					armPriorTSec.size +
					logPExitArmCh1.size +
					armPriorTSecCh1.size +
					armDeffPrev.size +
					armDeffAccW.size +
					armCh2MRad.size +
					armCh2MValid.size +
					armCh2MN.size +
					armCh2MT.size +
					armCh2CandMRad.size +
					armCh2CandMValid.size +
					armCh2CandMN.size +
					armCh2CandMT.size +
					armCh2Stats.size +
					armCandTSec.size +
					armCandTSecCh1.size +
					armCandDeff.size +
					sortBuf.size
				) *
				8L +
				(
					armPriorRc.size +
						armPriorRcCh1.size +
						armDeffAccLoss.size +
						armCandRc.size +
						armCandRcCh1.size +
						armOutDeff.size +
						armOutSigmaDeg.size +
						1
					) *
				4L +
				armPriorValid.size +
				armPriorValidCh1.size +
				armCandValid.size +
				armCandValidCh1.size
			b += (rstRcOld.size + rstRcNew.size + rstType.size) *
				4L +
				(rstTSec.size + rstDeltaHw.size + rstLDiff.size) *
				8L
			b += (
				snapYawPriorMu.size +
					snapYawPriorL.size +
					snapMountPriorC.size +
					snapMountPriorS.size +
					snapMountPriorF.size +
					snapCalPriorEdgeYaw.size
				) *
				8L +
				snapCalPriorRc.size *
				4L +
				snapCalPriorEdgeLocked.size +
				41L
			return b + 44L // dispatch snapshot, arm state flags, candidate mask and scalar acquisition-guard workspace
		}
	}

	// Control flags & configuration
	@Volatile
	var enabled: Boolean = true
		private set

	@Volatile
	var pausedForCalibration: Boolean = false
		private set

	@Volatile
	var pausedForTracking: Boolean = false
		private set

	@Volatile
	var hmdStabilizing: Boolean = false
		private set

	@Volatile
	var nominalLagS: Double = LAG_NOMINAL_S

	@Volatile
	var solveStrideS: Double = STRIDE_S

	internal fun safeSolveStrideS(): Double {
		val s = solveStrideS
		return if (s.isFinite()) max(1.0, s) else STRIDE_S
	}

	@Volatile
	var runMountingPass: Boolean = true

	@Volatile
	var runArmFixB: Boolean = true

	@Volatile
	var runArmCh2: Boolean = resolveArmCh2Enabled()

	@Volatile
	var warmStartEnabled: Boolean = true

	@Volatile
	var useCalDebias: Boolean = true

	@Volatile
	internal var calibratedMountingMode: Boolean = false

	fun isCalibratedMountingMode(): Boolean = calibratedMountingMode

	/**
	 * Configures whether the current mounting epoch came from SHARK mounting calibration
	 * (`ContinuousAutoMount`, `FirstTimeSetup`, `PhysicsProportions(applyMounting=true)`, or
	 * unified calibration). When `true`, disables `[R, R+60s]` `cal_debias` on calibrated
	 * pure-`YAW` / mounting segments and activates Corroborated Causal Continuity Fix A.
	 */
	fun setCalibratedMountingMode(calibrated: Boolean) {
		if (calibratedMountingMode == calibrated) return
		calibratedMountingMode = calibrated
	}

	// Lock-free SPSC ring sequence counters & abort epoch
	internal val writeStartSeq = AtomicLong(0L)
	internal val writeCommitSeq = AtomicLong(0L)
	internal val validFloorSeq = AtomicLong(0L)
	internal val solveEpoch = AtomicLong(0L)
	internal var curSolveEpoch: Long = 0L
	internal var curSolveStartSeq: Long = 0L
	internal var curSolvePaced: Boolean = false
	internal val arenaLock = Any()

	@Volatile
	internal var arena: Arena? = null

	// Reset & epoch state (pose-thread owned writes, volatile reads)
	@Volatile
	internal var currentRc: Int = 0

	@Volatile
	internal var currentMountEpoch: Int = 0

	@Volatile
	internal var resetRingWriteIdx: Int = 0
	internal var resetRingCount: Int = 0
	internal var pendingRcJump: Boolean = false
	internal var pendingYawDeltaHwCapture: Boolean = false
	internal var pendingResetSlotIdx: Int = -1
	internal var lastFreshValidMask: Int = 0
	internal val lastFreshQ4 = DoubleArray(NUM_IMUS * 4)
	internal val lastFreshAcc3 = DoubleArray(NUM_IMUS * 3)
	internal val preResetQ4 = DoubleArray(NUM_IMUS * 4)
	internal var preResetValidMask: Int = 0
	internal val lastFreshHmdPos = DoubleArray(3)
	internal val lastFreshHmdQ4 = DoubleArray(4)
	internal var hasLastFreshHmd: Boolean = false
	internal val prevRawHmdPos = DoubleArray(3)
	internal val prevRawHmdQ4 = DoubleArray(4)
	internal var hasPrevRawHmd: Boolean = false
	internal var hmdFrozenAccumS: Double = 0.0

	@Volatile
	internal var latestOpticalSlotMask: Int = 0
	internal val handFreezeStreak = IntArray(2)
	internal val prevRawHandPos = DoubleArray(6)
	internal val hasPrevRawHand = BooleanArray(2)
	internal val prevArmQ4ForFreeze = DoubleArray(8)
	internal val hasPrevArmQ4ForFreeze = BooleanArray(2)
	internal val prevHmdPosForFreeze = DoubleArray(3)
	internal var hasPrevHmdPosForFreeze: Boolean = false
	internal var prevHandPushNs: Long = 0L

	// Pose-thread timing & decimation state
	@Volatile
	internal var firstTickNs: Long = 0L

	@Volatile
	internal var prevTickNs: Long = 0L

	@Volatile
	internal var lastIngestNs: Long = 0L
	internal var pendingResetTimeSlotIdx: Int = -1
	internal var pendingResetTimeRc: Int = -1
	internal var lastPushNs: Long = 0L
	internal var lastUnparkedRefNs: Long = -1L

	@Volatile
	internal var workerAnchorNs: Long = 0L

	@Volatile
	internal var lastSolveStartNs: Long = 0L
	internal var aaNeedReset: Boolean = true
	internal var lastAaDtC: Double = -1.0
	internal var cachedCEe: Double = 0.0
	internal var cachedCEv: Double = 0.0
	internal var cachedCVe: Double = 0.0
	internal var cachedCVv: Double = 0.0
	internal var poolBadBase: Boolean = false
	internal var poolDiscont: Boolean = false
	internal var poolPause: Boolean = false
	internal var lastTopology6T: Boolean = false
	internal var lastHasLeftArm: Boolean = false
	internal var lastHasRightArm: Boolean = false

	// Cached fallback controller resolution (<= 1 Hz so 200 Hz ingest allocates 0 B/tick)
	internal var cachedLeftHand: Tracker? = null
	internal var cachedRightHand: Tracker? = null
	internal var lastCtrlResolveNs: Long = 0L
	internal val ingQ4Scratch = DoubleArray(NUM_IMUS * 4)
	internal val ingAccScratch = DoubleArray(NUM_IMUS * 3)
	internal val ingFreshScratch = BooleanArray(NUM_IMUS)
	internal val ingHandPosScratch = DoubleArray(6)
	internal val ingHmdPosScratch = DoubleArray(3)
	internal val ingHmdQ4Scratch = DoubleArray(4)
	internal val ingXNow70 = DoubleArray(AA_CHANNELS)

	// Skeleton bone geometry & nominal strap priors (updated on skeleton bind)
	@Volatile internal var headShiftM: Double = DEFAULT_HEAD_SHIFT

	@Volatile internal var neckLengthM: Double = DEFAULT_NECK_LENGTH

	@Volatile internal var boneHipLen: Double = 0.041122817

	@Volatile internal var boneWaistLen: Double = 0.18464

	@Volatile internal var boneLCh: Double = 0.39982

	@Volatile internal var boneUpperLegLen: Double = 0.41781

	@Volatile internal var boneLowerLegLen: Double = 0.50828

	@Volatile internal var boneHipsWidth: Double = 0.26

	@Volatile internal var boneShouldersWidth: Double = 0.35

	@Volatile internal var boneShouldersDist: Double = 0.08

	@Volatile internal var boneUpperArmLen: Double = 0.26

	@Volatile internal var boneLowerArmLen: Double = 0.25

	@Volatile internal var expectedBodyHeightM: Double = 1.65

	internal val uNom = DoubleArray(NUM_EDGES_TOTAL * 6)
	internal val uChNom = DoubleArray(3)

	// Persistent cross-window warm-start priors (guarded atomically by arenaLock)
	internal var yawPriorValid: Boolean = false
	internal var yawPriorRc: Int = -1
	internal var yawPriorTSec: Double = 0.0
	internal val yawPriorMu = DoubleArray(NUM_IMUS)
	internal val yawPriorL = DoubleArray(NUM_IMUS * NUM_IMUS)

	// Solve-local forward exiting yaw prior candidate (single-solve scratch, never mutated on pose thread)
	internal var yawCandValid: Boolean = false
	internal var yawCandRc: Int = -1
	internal var yawCandSeg: Int = -1
	internal var yawCandTSec: Double = -1e9
	internal val yawCandMu = DoubleArray(NUM_IMUS)
	internal val yawCandL = DoubleArray(NUM_IMUS * NUM_IMUS)

	internal var strapPriorHasData: Boolean = false
	internal val calPriorRc = IntArray(CAL_PRIOR_HIST_CAP) { -1 }
	internal var calPriorWriteIdx: Int = 0
	internal var calPriorLastSlot: Int = -1
	internal val calPriorEdgeYaw = DoubleArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
	internal val calPriorEdgeLocked = BooleanArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
	internal val mountPriorC = DoubleArray(MOUNT_SLOTS)
	internal val mountPriorS = DoubleArray(MOUNT_SLOTS)
	internal val mountPriorF = DoubleArray(MOUNT_SLOTS)
	internal var lastExitedTSec: Double = -1e9
	internal var lastSolveTSec: Double = -1e9
	internal var causalStandHmdY: Double = 1.55
	internal var causalStandCount: Int = 0

	// Wave 4B M3/M4a: frozen online strap anchors (guarded by arenaLock), pending re-anchor mask, and
	// solve-local EIV/bounce/residual quality accumulators (0 B Arena growth, 0 B/tick, 0 B/slice)
	internal val frozenOnlineU = DoubleArray(NUM_EDGES_TOTAL * 6)
	internal var frozenOnlineLockedMask: Int = 0
	internal var hasFrozenOnlineU: Boolean = false
	internal val snapFrozenOnlineU = DoubleArray(NUM_EDGES_TOTAL * 6)
	internal var snapFrozenOnlineLockedMask: Int = 0
	internal var snapHasFrozenOnlineU: Boolean = false
	internal val omYcRc = IntArray(CAL_PRIOR_HIST_CAP) { -1 }
	internal val omYcRad = DoubleArray(CAL_PRIOR_HIST_CAP * MOUNT_SLOTS)
	internal var omYcWriteIdx: Int = 0

	@Volatile
	internal var hasOmYawComp: Boolean = false
	internal val snapOmYcRc = IntArray(CAL_PRIOR_HIST_CAP) { -1 }
	internal val snapOmYcRad = DoubleArray(CAL_PRIOR_HIST_CAP * MOUNT_SLOTS)
	internal var snapHasOmYawComp: Boolean = false
	internal val pendingStrapPriorReanchorMask = AtomicInteger(0)
	internal val winTrkBpSqSum = DoubleArray(NUM_IMUS)
	internal val winTrkLoSqSum = DoubleArray(NUM_IMUS)
	internal val winTrkKfrobSum = DoubleArray(NUM_IMUS)
	internal val winTrkUpCnt = IntArray(NUM_IMUS)
	internal val winTrkExitKfrobSum = DoubleArray(NUM_IMUS)
	internal val winTrkExitUpCnt = IntArray(NUM_IMUS)
	internal val winEdgeRelRmsNum = DoubleArray(NUM_EDGES_TOTAL)
	internal val winEdgeRelRmsDen = DoubleArray(NUM_EDGES_TOTAL)
	internal val winEdgeRelRmsCnt = IntArray(NUM_EDGES_TOTAL)
	internal val winEdgeExitGateOk = BooleanArray(NUM_EDGES_TOTAL)
	internal val winEdgeStrapClean = BooleanArray(NUM_EDGES_TOTAL)
	internal val winEdgeUWin = DoubleArray(NUM_EDGES_TOTAL * 6)
	internal var winEpochDurSec: Double = 0.0

	// Double-buffered publish slots + deterministic causal replay queue
	internal val publishLock = Any()
	internal val publishSlots = arrayOf(BackgroundReferenceResult(), BackgroundReferenceResult())
	internal var nextPublishSlotIdx: Int = 1

	@Volatile
	internal var liveResult: BackgroundReferenceResult = publishSlots[0]

	internal val pendingReplayResult = BackgroundReferenceResult()

	@Volatile
	internal var pendingReplayValid: Boolean = false
	internal var pendingReplayPublishAtNs: Long = 0L
	internal var pendingReplayEpoch: Long = 0L

	// Optional deterministic test hook invoked right before atomic arenaLock prior commit
	@Volatile
	internal var onBeforePriorCommitForTest: (() -> Unit)? = null

	// Worker thread & CooperativePacer state
	private val pacer = CooperativePacer(pacerBudgetNs, pacerParkNs, pacerCheckStride)
	internal val workerRunning = AtomicBoolean(false)
	internal val workerStopRequested = AtomicBoolean(false)
	internal val workerSeenSchedGen = AtomicInteger(-1)

	@Volatile
	internal var workerThread: Thread? = null

	@Volatile
	internal var solveSeqCounter: Long = 0L

	@Volatile
	internal var acquiredArmEpoch = -1L

	// One atomic pair across pose and solver threads. Float precision is finer than the arm pose inputs.
	@Volatile
	internal var appliedArmPair = 0L

	@Volatile
	internal var appliedArmStateFlags = 0

	fun setAppliedArmHeading(leftDeg: Double, rightDeg: Double) {
		appliedArmPair = (leftDeg.toFloat().toRawBits().toLong() shl 32) or
			(rightDeg.toFloat().toRawBits().toLong() and 0xffffffffL)
	}

	fun setAppliedArmState(leftDeg: Double, rightDeg: Double, leftAnchored: Boolean, rightAnchored: Boolean) {
		appliedArmPair = (leftDeg.toFloat().toRawBits().toLong() shl 32) or
			(rightDeg.toFloat().toRawBits().toLong() and 0xffffffffL)
		appliedArmStateFlags = APPLIED_ARM_STATE_VALID or
			(if (leftAnchored) 1 else 0) or
			(if (rightAnchored) 2 else 0)
	}

	fun clearAppliedArmState() {
		appliedArmStateFlags = 0
		appliedArmPair = 0L
	}

	internal fun heldArmYaw(pair: Long, side: Int): Double = Float.fromBits(if (side == 0) (pair ushr 32).toInt() else pair.toInt()).toDouble()

	internal val paceArmGuard = ::checkAbortActiveNow

	@Volatile
	internal var solvesCompleted: Long = 0L

	@Volatile
	internal var solvesSkippedIdle: Long = 0L

	@Volatile
	internal var solvesAborted: Long = 0L

	@Volatile
	internal var lastSolveCpuMs: Double = 0.0

	@Volatile
	internal var lastSolveWallMs: Double = 0.0

	@Volatile
	internal var lastDutyCycle: Double = 0.0

	@Volatile
	internal var lastPubLagSec: Double = 0.0

	// Primitive diagnostic counters (0 B/slice; DiagSummary materialized only in getLastDiagSummary)
	@Volatile internal var diagSegmentsSolved: Int = 0

	@Volatile internal var diagYawChainsSmoothed: Int = 0

	@Volatile internal var diagArmFixBActiveMask: Int = 0

	@Volatile internal var diagSlipCount: Int = 0

	@Volatile internal var diagBumpCount: Int = 0

	@Volatile internal var diagExitingStrapFrames: Int = 0

	@Volatile internal var diagAbortedByOverwrite: Boolean = false

	@Volatile internal var diagAbortedByEpoch: Boolean = false

	init {
		resetNominalPriorsToDefault()
		for (k in 0 until NUM_IMUS) {
			lastFreshQ4[k * 4 + 3] = 1.0
			preResetQ4[k * 4 + 3] = 1.0
		}
		lastFreshHmdQ4[3] = 1.0
		prevRawHmdQ4[3] = 1.0
	}

	internal fun resetNominalPriorsToDefault() {
		updateAnatColdNominalPriors()
		uChNom[0] = DEFAULT_CHEST_HEAD_U[0]
		uChNom[1] = DEFAULT_CHEST_HEAD_U[1]
		uChNom[2] = DEFAULT_CHEST_HEAD_U[2]
	}

	internal fun updateAnatColdNominalPriors() {
		// Exact anatomical cold strap priors matching OnlineTrackerPositionEstimator.fillAnatColdPriors
		val wh = 0.5 * boneHipsWidth
		val ws = 0.5 * boneShouldersWidth
		val lCh = max(0.10, boneLCh)
		val lWa = max(0.05, boneWaistLen)
		val lHp = max(0.02, boneHipLen)
		val lTh = max(0.10, boneUpperLegLen)
		val lSn = max(0.10, boneLowerLegLen)
		val lUa = max(0.10, boneUpperArmLen)
		// E0: HIP -> WAIST
		uNom[0 * 6 + 0] = 0.0
		uNom[0 * 6 + 1] = 0.032
		uNom[0 * 6 + 2] = -0.032
		uNom[0 * 6 + 3] = 0.0
		uNom[0 * 6 + 4] = -0.062
		uNom[0 * 6 + 5] = -0.025
		// E1: WAIST -> CHEST
		uNom[1 * 6 + 0] = 0.0
		uNom[1 * 6 + 1] = 0.5 * lWa
		uNom[1 * 6 + 2] = -0.055
		uNom[1 * 6 + 3] = 0.0
		uNom[1 * 6 + 4] = -0.5 * lCh
		uNom[1 * 6 + 5] = 0.115
		// E2/E3: HIP -> L/R_THIGH
		uNom[2 * 6 + 0] = -0.9 * wh
		uNom[2 * 6 + 1] = -0.065
		uNom[2 * 6 + 2] = -0.105
		uNom[2 * 6 + 3] = -0.015
		uNom[2 * 6 + 4] = 0.65 * lTh
		uNom[2 * 6 + 5] = 0.040
		uNom[3 * 6 + 0] = 0.9 * wh
		uNom[3 * 6 + 1] = -0.065
		uNom[3 * 6 + 2] = -0.105
		uNom[3 * 6 + 3] = 0.015
		uNom[3 * 6 + 4] = 0.65 * lTh
		uNom[3 * 6 + 5] = 0.040
		// E4/E5: L/R_THIGH -> L/R_SHIN
		uNom[4 * 6 + 0] = -0.015
		uNom[4 * 6 + 1] = -0.26 * lTh
		uNom[4 * 6 + 2] = 0.055
		uNom[4 * 6 + 3] = 0.0
		uNom[4 * 6 + 4] = 0.70 * lSn
		uNom[4 * 6 + 5] = -0.045
		uNom[5 * 6 + 0] = 0.015
		uNom[5 * 6 + 1] = -0.26 * lTh
		uNom[5 * 6 + 2] = 0.055
		uNom[5 * 6 + 3] = 0.0
		uNom[5 * 6 + 4] = 0.70 * lSn
		uNom[5 * 6 + 5] = -0.045
		// E6/E7: CHEST -> L/R_UA
		uNom[6 * 6 + 0] = -0.9 * ws
		uNom[6 * 6 + 1] = 0.22 * lCh
		uNom[6 * 6 + 2] = 0.130
		uNom[6 * 6 + 3] = 0.055
		uNom[6 * 6 + 4] = 0.48 * lUa
		uNom[6 * 6 + 5] = -0.025
		uNom[7 * 6 + 0] = 0.9 * ws
		uNom[7 * 6 + 1] = 0.22 * lCh
		uNom[7 * 6 + 2] = 0.130
		uNom[7 * 6 + 3] = -0.055
		uNom[7 * 6 + 4] = 0.48 * lUa
		uNom[7 * 6 + 5] = -0.025
		// E8: HIP -> CHEST direct
		uNom[8 * 6 + 0] = 0.0
		uNom[8 * 6 + 1] = min(0.40, 0.5 * (lHp + lWa))
		uNom[8 * 6 + 2] = -0.080
		uNom[8 * 6 + 3] = 0.0
		uNom[8 * 6 + 4] = -min(0.40, 0.62 * lCh)
		uNom[8 * 6 + 5] = 0.100
	}

	/** Lazily allocates the `<= 6.50 MiB` primitive arena on first active ingest. */
	fun ensureBuffersAllocated(): Boolean {
		if (arena != null) return true
		synchronized(arenaLock) {
			if (arena == null) {
				arena = Arena()
			}
		}
		return true
	}

	/** Releases the `<= 6.50 MiB` primitive arena so GC reclaims 100% when disabled or shut down. */
	fun releaseBuffers() {
		clearAppliedArmState()
		solveEpoch.incrementAndGet()
		workerThread?.let { LockSupport.unpark(it) }
		synchronized(arenaLock) {
			arena = null
			writeStartSeq.set(0L)
			writeCommitSeq.set(0L)
			validFloorSeq.set(0L)
			resetRingCount = 0
			resetRingWriteIdx = 0
			lastIngestNs = 0L
			workerAnchorNs = 0L
			lastSolveStartNs = 0L
			lastUnparkedRefNs = -1L
			pendingResetTimeSlotIdx = -1
			pendingResetTimeRc = -1
			latestOpticalSlotMask = 0
			pendingStrapPriorReanchorMask.set(0)
			frozenOnlineU.fill(0.0)
			frozenOnlineLockedMask = 0
			hasFrozenOnlineU = false
			clearHmdFreezeState()
			clearHandFreezeState()
			clearPersistentPriorsLocked()
		}
		synchronized(publishLock) {
			publishSlots[0].clear()
			publishSlots[1].clear()
			pendingReplayResult.clear()
			pendingReplayValid = false
			liveResult = publishSlots[0]
			nextPublishSlotIdx = 1
		}
	}

	fun isBuffersAllocated(): Boolean = arena != null

	/** Exact primitive byte count currently held by the lazily allocated arena (`0` when released). */
	fun allocatedArenaBytes(): Long = arena?.exactBytes() ?: 0L

	/** Exact primitive byte count of arena + double-buffered publish results (`<= 6.50 MiB`). */
	fun totalAllocatedBytes(): Long = allocatedArenaBytes() +
		publishSlots[0].approxBytes() +
		publishSlots[1].approxBytes() +
		pendingReplayResult.approxBytes()

	/** Starts the dedicated low-impact daemon worker (`ThreadRole.BACKGROUND_SMOOTHER`) if enabled. */
	fun startWorker() {
		if (!startBackgroundWorker) return
		if (!workerRunning.compareAndSet(false, true)) return
		workerStopRequested.set(false)
		val t = Thread({ workerLoop() }, "BackgroundRef-Worker")
		t.isDaemon = true
		t.priority = Thread.MIN_PRIORITY
		workerThread = t
		t.start()
	}

	/** Stops the worker thread cleanly, bumps epoch, and frees the arena. */
	fun shutdown() {
		workerStopRequested.set(true)
		solveEpoch.incrementAndGet()
		val t = workerThread
		if (t != null) {
			LockSupport.unpark(t)
			try {
				t.join(1000L)
			} catch (_: InterruptedException) {
				Thread.currentThread().interrupt()
			}
			workerThread = null
		}
		workerRunning.set(false)
		releaseBuffers()
	}

	fun setEnabledState(enable: Boolean) {
		if (enabled == enable) return
		enabled = enable
		if (!enable) {
			aaNeedReset = true
			releaseBuffers()
		} else {
			aaNeedReset = true
			if (startBackgroundWorker) startWorker()
		}
	}

	fun setPausedForCalibrationState(paused: Boolean) {
		if (pausedForCalibration == paused) return
		pausedForCalibration = paused
		aaNeedReset = true
		clearHmdFreezeState()
		if (paused) {
			solveEpoch.incrementAndGet()
			workerThread?.let { LockSupport.unpark(it) }
		} else {
			prevTickNs = 0L
		}
	}

	fun setPausedForTrackingState(paused: Boolean) {
		if (pausedForTracking == paused) return
		if (paused) onPauseTracking() else onUnpauseTracking()
	}

	fun setHmdStabilizingState(stabilizing: Boolean) {
		if (hmdStabilizing == stabilizing) return
		hmdStabilizing = stabilizing
		aaNeedReset = true
		clearHmdFreezeState()
		if (stabilizing) {
			solveEpoch.incrementAndGet()
			workerThread?.let { LockSupport.unpark(it) }
		} else {
			prevTickNs = 0L
		}
	}

	fun onPauseTracking() {
		pausedForTracking = true
		aaNeedReset = true
		poolPause = true
		clearHmdFreezeState()
		clearHandFreezeState()
		solveEpoch.incrementAndGet()
		workerThread?.let { LockSupport.unpark(it) }
	}

	fun onUnpauseTracking() {
		pausedForTracking = false
		aaNeedReset = true
		prevTickNs = 0L
		clearHmdFreezeState()
		clearHandFreezeState()
	}

	/**
	 * Records or clears latched per-`rc` `OnlineMountingEstimator` `om_yaw_comp` (rad, slots `0..6`)
	 * for `Event C` `calEdgeYaw` parity (`0 B` Arena growth, `0 B/tick` primitive copy).
	 * Pass `rc < 0` and `yc7 == null` to clear the entire ring; pass `rc >= 0` and `yc7 == null`
	 * (or all `|v| <= 1e-9`) to clear only that `rc` entry.
	 */
	fun setOmYawCompRad7(rc: Int, yc7: DoubleArray?) {
		synchronized(arenaLock) {
			if (rc < 0) {
				if (yc7 == null) clearOmYawCompLocked()
				return
			}
			var slot = -1
			for (i in 0 until CAL_PRIOR_HIST_CAP) {
				if (omYcRc[i] == rc) {
					slot = i
					break
				}
			}
			if (yc7 == null) {
				if (slot >= 0) {
					omYcRc[slot] = -1
					omYcRad.fill(0.0, slot * MOUNT_SLOTS, (slot + 1) * MOUNT_SLOTS)
					recomputeHasOmYawCompLocked()
				}
				return
			}
			var anyNz = false
			val n = min(MOUNT_SLOTS, yc7.size)
			for (k in 0 until n) {
				val v = yc7[k]
				if (v.isFinite() && abs(v) > 1e-9) {
					anyNz = true
					break
				}
			}
			if (!anyNz) {
				if (slot >= 0) {
					omYcRc[slot] = -1
					omYcRad.fill(0.0, slot * MOUNT_SLOTS, (slot + 1) * MOUNT_SLOTS)
					recomputeHasOmYawCompLocked()
				}
				return
			}
			if (slot < 0) {
				slot = omYcWriteIdx % CAL_PRIOR_HIST_CAP
				omYcWriteIdx = (slot + 1) % CAL_PRIOR_HIST_CAP
			}
			omYcRc[slot] = rc
			val base = slot * MOUNT_SLOTS
			for (k in 0 until MOUNT_SLOTS) {
				val v = if (k < n) yc7[k] else 0.0
				omYcRad[base + k] = if (v.isFinite() && abs(v) > 1e-9) v else 0.0
			}
			hasOmYawComp = true
		}
	}

	/** Convenience overload recording `om_yaw_comp` (rad, slots `0..6`) for [currentRc]. */
	fun setOmYawCompRad7(yc7: DoubleArray?) {
		setOmYawCompRad7(currentRc, yc7)
	}

	internal fun clearOmYawCompLocked() {
		omYcRc.fill(-1)
		omYcRad.fill(0.0)
		omYcWriteIdx = 0
		hasOmYawComp = false
	}

	private fun recomputeHasOmYawCompLocked() {
		var any = false
		for (i in 0 until CAL_PRIOR_HIST_CAP) {
			if (omYcRc[i] >= 0) {
				any = true
				break
			}
		}
		hasOmYawComp = any
	}

	/** Hard split on full reset: clears yaw, strap, and mounting priors & invalidates live results. */
	fun onFullReset() {
		clearAppliedArmState()
		val oldRc = currentRc
		val newRc = oldRc + 1
		currentRc = newRc
		currentMountEpoch++
		pendingRcJump = true
		pendingYawDeltaHwCapture = false
		aaNeedReset = true
		clearHmdFreezeState()
		clearHandFreezeState()
		solveEpoch.incrementAndGet()
		recordResetEvent(oldRc, newRc, ResetType.FULL, currentSimTimeSec())
		invalidateLiveResults()
		synchronized(arenaLock) { clearPersistentPriorsLocked() }
		workerThread?.let { LockSupport.unpark(it) }
	}

	/**
	 * Hard split on mounting reset: clears strap, mounting, and yaw priors & invalidates live results.
	 * When [yawResetIncluded] is false (pure manual stock resetMounting / clearMounting, which does
	 * not reset hardware yawFix), records [ResetType.MOUNTING_ONLY] so strap/mount/arm priors split
	 * cleanly without anchoring yaw to zero or baking un-reset drift into calEdgeYaw.
	 */
	@JvmOverloads
	fun onMountingReset(yawResetIncluded: Boolean = true) {
		clearAppliedArmState()
		val oldRc = currentRc
		val newRc = oldRc + 1
		currentRc = newRc
		currentMountEpoch++
		pendingRcJump = true
		pendingYawDeltaHwCapture = false
		aaNeedReset = true
		clearHmdFreezeState()
		clearHandFreezeState()
		solveEpoch.incrementAndGet()
		val resetType = if (yawResetIncluded) ResetType.MOUNTING else ResetType.MOUNTING_ONLY
		recordResetEvent(oldRc, newRc, resetType, currentSimTimeSec())
		invalidateLiveResults()
		synchronized(arenaLock) { clearPersistentPriorsLocked() }
		workerThread?.let { LockSupport.unpark(it) }
	}

	/**
	 * Pure yaw reset (Reference v3 Fix A): increments `rc` and invalidates live heading publication
	 * for the old `rc`, captures exact `Delta_hw` on the next fresh frame, and PRESERVES strap
	 * `G_prior` and mounting Fisher prior across the same mounting epoch!
	 */
	fun onYawReset() {
		clearAppliedArmState()
		val oldRc = currentRc
		val newRc = oldRc + 1
		currentRc = newRc
		pendingRcJump = true
		aaNeedReset = true
		clearHmdFreezeState()
		clearHandFreezeState()
		System.arraycopy(lastFreshQ4, 0, preResetQ4, 0, NUM_IMUS * 4)
		preResetValidMask = lastFreshValidMask
		solveEpoch.incrementAndGet()
		pendingResetSlotIdx = recordResetEvent(oldRc, newRc, ResetType.YAW, currentSimTimeSec())
		pendingYawDeltaHwCapture = true
		invalidateLiveResults()
		workerThread?.let { LockSupport.unpark(it) }
	}

	/** Playspace recenter shift: marks filter discontinuity without clearing mounting/strap priors. */
	fun onRecenterShift() {
		aaNeedReset = true
		poolDiscont = true
		clearHmdFreezeState()
		clearHandFreezeState()
		solveEpoch.incrementAndGet()
		workerThread?.let { LockSupport.unpark(it) }
	}

	/** Cold strap reset ("I moved my straps"): clears strap priors & invalidates live results while preserving epochs. */
	fun onStrapColdReset() {
		solveEpoch.incrementAndGet()
		pendingStrapPriorReanchorMask.set(0)
		invalidateLiveResults()
		synchronized(arenaLock) {
			strapPriorHasData = false
			frozenOnlineLockedMask = 0
			hasFrozenOnlineU = false
			frozenOnlineU.fill(0.0)
			arena?.let { a ->
				a.gPrior.fill(0.0)
				a.rhsPrior.fill(0.0)
			}
		}
		workerThread?.let { LockSupport.unpark(it) }
	}

	/**
	 * Copies frozen causal online strap lever-arm estimates (`uOnlineHat`, 54 doubles) and locked edge
	 * bitmask for Wave 4B M4a pure-window anchoring (`lam = 20.0` toward frozen `uOnlineHat`, `0 B/tick`).
	 */
	fun setFrozenOnlineStrapEstimates(uOnline54: DoubleArray, lockedMask: Int) {
		val copyLen = min(NUM_EDGES_TOTAL * 6, uOnline54.size)
		if (copyLen < 6) return
		synchronized(arenaLock) {
			for (i in 0 until copyLen) {
				val v = uOnline54[i]
				frozenOnlineU[i] = if (v.isFinite()) v else uNom[i]
			}
			for (i in copyLen until NUM_EDGES_TOTAL * 6) {
				frozenOnlineU[i] = uNom[i]
			}
			frozenOnlineLockedMask = lockedMask
			hasFrozenOnlineU = true
		}
	}

	/**
	 * Requests atomic per-edge `a.gPrior[e]` / `a.rhsPrior[e]` reset on the next solve snapshot or
	 * commit after a confirmed M4a 2-window strap re-anchor (`E0..E5` only, lock-free `0 B/tick`).
	 */
	fun requestStrapPriorReanchor(edgeMask: Int) {
		val cleanMask = edgeMask and M4A_EDGE_MASK
		if (cleanMask == 0) return
		var prev: Int
		var next: Int
		do {
			prev = pendingStrapPriorReanchorMask.get()
			next = prev or cleanMask
			if (next == prev) return
		} while (!pendingStrapPriorReanchorMask.compareAndSet(prev, next))
	}

	internal fun invalidateLiveResults() {
		synchronized(publishLock) {
			pendingReplayValid = false
			val nextSlot = publishSlots[nextPublishSlotIdx]
			nextSlot.clear()
			nextSlot.rc = currentRc
			nextSlot.mountEpoch = currentMountEpoch
			liveResult = nextSlot
			nextPublishSlotIdx = 1 - nextPublishSlotIdx
		}
	}

	internal fun clearHmdFreezeState() {
		hmdFrozenAccumS = 0.0
		hasPrevRawHmd = false
	}

	internal fun clearHandFreezeState() {
		handFreezeStreak[0] = 0
		handFreezeStreak[1] = 0
		hasPrevRawHand[0] = false
		hasPrevRawHand[1] = false
		hasPrevArmQ4ForFreeze[0] = false
		hasPrevArmQ4ForFreeze[1] = false
		hasPrevHmdPosForFreeze = false
		prevHandPushNs = 0L
	}

	internal fun clearPersistentPriorsLocked() {
		yawPriorValid = false
		yawPriorRc = -1
		yawPriorTSec = 0.0
		yawPriorMu.fill(0.0)
		yawPriorL.fill(0.0)
		strapPriorHasData = false
		pendingStrapPriorReanchorMask.set(0)
		frozenOnlineLockedMask = 0
		hasFrozenOnlineU = false
		frozenOnlineU.fill(0.0)
		calPriorRc.fill(-1)
		calPriorWriteIdx = 0
		calPriorLastSlot = -1
		calPriorEdgeYaw.fill(0.0)
		calPriorEdgeLocked.fill(false)
		clearOmYawCompLocked()
		arena?.let { a ->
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
			a.armCh2CandMT.fill(-1e9)
		}
		mountPriorC.fill(0.0)
		mountPriorS.fill(0.0)
		mountPriorF.fill(0.0)
		lastExitedTSec = -1e9
		lastSolveTSec = -1e9
	}

	internal fun isEdgeActiveForTopology(
		e: Int,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	): Boolean = IkDefaults.isEdgeActiveForTopology(e, !mode6T, hasLeftArm, hasRightArm)

	internal fun isSlotActiveForTopology(
		k: Int,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	): Boolean = when (k) {
		1 -> !mode6T
		7 -> hasLeftArm
		8 -> hasRightArm
		else -> true
	}

	internal fun findCalPriorSlot(rcArr: IntArray, targetRc: Int): Int {
		if (targetRc < 0) return -1
		for (i in 0 until CAL_PRIOR_HIST_CAP) {
			if (rcArr[i] == targetRc) return i
		}
		return -1
	}

	internal fun putCalPriorInSnap(a: Arena, targetRc: Int, yaw9: DoubleArray, locked9: BooleanArray) {
		if (targetRc < 0) return
		var slot = findCalPriorSlot(a.snapCalPriorRc, targetRc)
		val isNewSlot = slot < 0
		if (isNewSlot) {
			slot = a.snapCalPriorWriteIdx % CAL_PRIOR_HIST_CAP
			a.snapCalPriorWriteIdx = (slot + 1) % CAL_PRIOR_HIST_CAP
			a.snapCalPriorRc[slot] = targetRc
		}
		val off = slot * NUM_EDGES_TOTAL
		if (isNewSlot) {
			System.arraycopy(yaw9, 0, a.snapCalPriorEdgeYaw, off, NUM_EDGES_TOTAL)
			System.arraycopy(locked9, 0, a.snapCalPriorEdgeLocked, off, NUM_EDGES_TOTAL)
		} else {
			for (e in 0 until NUM_EDGES_TOTAL) {
				if (e != 6 && e != 7 && a.snapCalPriorEdgeLocked[off + e] && !locked9[e]) continue
				a.snapCalPriorEdgeYaw[off + e] = yaw9[e]
				a.snapCalPriorEdgeLocked[off + e] = locked9[e]
			}
		}
		a.snapCalPriorLastSlot = slot
	}

	internal fun clearInactiveEdgeBuffers(
		a: Arena,
		e: Int,
		passIdx: Int,
		mOff: Int,
		mLen: Int,
		uDst: DoubleArray,
	) {
		System.arraycopy(uNom, e * 6, uDst, e * 6, 6)
		if (passIdx == 1) {
			a.gDataSeg.fill(0.0, e * 36, e * 36 + 36)
			a.rhsDataSeg.fill(0.0, e * 6, e * 6 + 6)
			a.gRun.fill(0.0, e * 36, e * 36 + 36)
			a.rhsRun.fill(0.0, e * 6, e * 6 + 6)
			a.segMinEig[e] = 0.0
			a.calEdgeYaw[e] = 0.0
			a.calEdgeLocked[e] = false
		}
		for (lm in 0 until mLen) {
			val oOff = (mOff + lm) * GRID_OBS_STRIDE
			a.gridObs[oOff + GOBS_DNET + e] = 0.0
			a.gridObs[oOff + GOBS_INFE + e] = 0.0
			a.gridObs[oOff + GOBS_RE + e] = 0.0
		}
	}

	/** Returns elapsed session time in seconds on the exact same clock as [BackgroundReferenceResult.tPubSec]. */
	fun getSimTimeSec(nowNs: Long): Double {
		val t0 = firstTickNs
		return if (t0 != 0L && nowNs >= t0) (nowNs - t0) * 1e-9 else 0.0
	}

	internal fun currentSimTimeSec(): Double {
		val t0 = firstTickNs
		val tp = lastIngestNs
		return if (t0 != 0L && tp >= t0) (tp - t0) * 1e-9 else 0.0
	}

	internal fun recordResetEvent(oldRc: Int, newRc: Int, type: ResetType, tSec: Double): Int {
		// Pre-allocation (cold-start / disabled-period) resets have zero prior samples to split
		// and no valid session clock; buffering them would fabricate a frame-0 ResetType.FULL
		// zero-drift anchor (isResetAnchor=true) and bake pre-existing t=0 drift into calEdgeYaw.
		// Once arena != null during an active session, lastIngestNs + pendingResetTimeSlotIdx +
		// volatile resetRingWriteIdx record every reset cleanly across pauses and calibrations.
		val a = arena ?: return -1
		val wr = resetRingWriteIdx
		val slot = wr and (RESET_RING_CAP - 1)
		a.rstRcOld[slot] = oldRc
		a.rstRcNew[slot] = newRc
		a.rstType[slot] = type.code
		a.rstTSec[slot] = tSec
		val base = slot * NUM_IMUS
		for (k in 0 until NUM_IMUS) {
			a.rstDeltaHw[base + k] = 0.0
			a.rstLDiff[base + k] = 0.0
		}
		if (resetRingCount < RESET_RING_CAP) resetRingCount++
		// Volatile release after writing a.rst* arrays and resetRingCount
		resetRingWriteIdx = wr + 1
		pendingResetTimeSlotIdx = slot
		pendingResetTimeRc = newRc
		return slot
	}

	/** Updates cervical pivot and bone-length priors from [HumanSkeleton]. */
	fun setBoneOffsetsFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		setBoneOffsets(
			headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
			upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble(),
			chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble(),
			waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble(),
			hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble(),
			hipsWidth = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble(),
			upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble(),
			lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble(),
			shouldersWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble(),
			shouldersDistance = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble(),
			upperArmLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble(),
			lowerArmLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble(),
		)
	}

	/** Direct primitive bone-offset setter for unit tests and replay harnesses. */
	@JvmOverloads
	fun setBoneOffsets(
		headShift: Double = DEFAULT_HEAD_SHIFT,
		neckLength: Double = DEFAULT_NECK_LENGTH,
		upperChestLen: Double = 0.19991,
		chestLen: Double = 0.19991,
		waistLen: Double = 0.18464,
		hipLen: Double = 0.041122817,
		hipsWidth: Double = 0.26,
		upperLegLen: Double = 0.41781,
		lowerLegLen: Double = 0.50828,
		shouldersWidth: Double = 0.35,
		shouldersDistance: Double = 0.08,
		upperArmLen: Double = 0.26,
		lowerArmLen: Double = 0.25,
	) {
		headShiftM = max(0.0, headShift)
		neckLengthM = max(0.0, neckLength)
		boneHipLen = max(0.02, hipLen)
		boneWaistLen = max(0.05, waistLen)
		boneLCh = max(0.10, upperChestLen + chestLen)
		boneUpperLegLen = max(0.10, upperLegLen)
		boneLowerLegLen = max(0.10, lowerLegLen)
		boneHipsWidth = max(0.10, hipsWidth)
		boneShouldersWidth = max(0.20, shouldersWidth)
		boneShouldersDist = max(0.02, shouldersDistance)
		boneUpperArmLen = max(0.12, upperArmLen)
		boneLowerArmLen = max(0.12, lowerArmLen)
		expectedBodyHeightM = (
			boneUpperLegLen + boneLowerLegLen + boneHipLen + boneWaistLen + boneLCh + neckLengthM + 0.02
			).coerceIn(1.10, 2.20)
		updateAnatColdNominalPriors()
		uChNom[0] = 0.0
		uChNom[1] = max(0.15, 0.75 * boneLCh)
		uChNom[2] = 0.0
	}

	/**
	 * Pose-thread 200 Hz live ingest from [HumanSkeleton] (`0 B/tick`, `< 3 us/tick`).
	 * Called strictly BEFORE downstream heading/mounting/spine application.
	 */
	@JvmOverloads
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		hasCleanResetFlag: Boolean = true,
		hmdStabilizingFlag: Boolean = false,
	): Boolean {
		if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing || hmdStabilizingFlag || skeleton.getPauseTracking()) {
			aaNeedReset = true
			return false
		}
		if (!hasCleanResetFlag) return false

		val hipLive = IkDefaults.liveTracker(skeleton.hipTracker)
		val waistLive = IkDefaults.liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val waist = if (hipLive != null) waistLive else null
		val chestLive = IkDefaults.liveTracker(skeleton.chestTracker)
		val upperChestLive = IkDefaults.liveTracker(skeleton.upperChestTracker)
		val chest = chestLive ?: upperChestLive ?: skeleton.chestTracker ?: skeleton.upperChestTracker ?: return false
		val lTh = skeleton.leftUpperLegTracker ?: return false
		val rTh = skeleton.rightUpperLegTracker ?: return false
		val lSh = skeleton.leftLowerLegTracker ?: return false
		val rSh = skeleton.rightLowerLegTracker ?: return false
		val head = skeleton.headTracker ?: return false
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker

		val hasSeparateWaist = (waist != null)
		if ((pelvis.status.sendData && !IkDefaults.isExternal6DofOptical(pelvis) && pelvis.needReset) ||
			(hasSeparateWaist && !IkDefaults.isExternal6DofOptical(waist) && waist.needReset) ||
			(chest.status.sendData && !IkDefaults.isExternal6DofOptical(chest) && chest.needReset) ||
			(lTh.status.sendData && !IkDefaults.isExternal6DofOptical(lTh) && lTh.needReset) ||
			(rTh.status.sendData && !IkDefaults.isExternal6DofOptical(rTh) && rTh.needReset) ||
			(lSh.status.sendData && !IkDefaults.isExternal6DofOptical(lSh) && lSh.needReset) ||
			(rSh.status.sendData && !IkDefaults.isExternal6DofOptical(rSh) && rSh.needReset)
		) {
			return false
		}
		val hasL = (lUa != null && !lUa.needReset && lUa.status.sendData)
		val hasR = (rUa != null && !rUa.needReset && rUa.status.sendData)

		var optMask = 0
		if (IkDefaults.isExternal6DofOptical(pelvis)) optMask = optMask or (1 shl 0)
		if (hasSeparateWaist) {
			if (IkDefaults.isExternal6DofOptical(waist)) optMask = optMask or (1 shl 1)
		} else if ((optMask and (1 shl 0)) != 0) {
			optMask = optMask or (1 shl 1)
		}
		if (IkDefaults.isExternal6DofOptical(chest)) optMask = optMask or (1 shl 2)
		if (IkDefaults.isExternal6DofOptical(lTh)) optMask = optMask or (1 shl 3)
		if (IkDefaults.isExternal6DofOptical(rTh)) optMask = optMask or (1 shl 4)
		if (IkDefaults.isExternal6DofOptical(lSh)) optMask = optMask or (1 shl 5)
		if (IkDefaults.isExternal6DofOptical(rSh)) optMask = optMask or (1 shl 6)
		if (hasL && IkDefaults.isExternal6DofOptical(lUa)) optMask = optMask or (1 shl 7)
		if (hasR && IkDefaults.isExternal6DofOptical(rUa)) optMask = optMask or (1 shl 8)
		latestOpticalSlotMask = optMask

		// Pack 9 physical IMU slots without allocating arrays or lists
		packSkeletonTracker(0, pelvis, nowNs)
		packSkeletonTracker(1, if (hasSeparateWaist) waist else pelvis, nowNs)
		packSkeletonTracker(2, chest, nowNs)
		packSkeletonTracker(3, lTh, nowNs)
		packSkeletonTracker(4, rTh, nowNs)
		packSkeletonTracker(5, lSh, nowNs)
		packSkeletonTracker(6, rSh, nowNs)
		if (hasL) packSkeletonTracker(7, lUa, nowNs) else mirrorSlotToAbsent(7, 2)
		if (hasR) packSkeletonTracker(8, rUa, nowNs) else mirrorSlotToAbsent(8, 2)

		// HMD pose + freshness
		val hmdAgeMs = trackerAgeMs(head, nowNs)
		val ph = head.position
		val qh = head.getRotation()
		val natOk = head.status.sendData &&
			head.hasPosition &&
			head.hasRotation &&
			hmdAgeMs <= IkDefaults.hardPacketAgeMs(head) &&
			IkMath.isFiniteVec3(ph) &&
			IkMath.isFiniteNonZeroQuat(qh)
		if (natOk) {
			ingHmdPosScratch[0] = ph.x.toDouble()
			ingHmdPosScratch[1] = ph.y.toDouble()
			ingHmdPosScratch[2] = ph.z.toDouble()
			ingHmdQ4Scratch[0] = qh.x.toDouble()
			ingHmdQ4Scratch[1] = qh.y.toDouble()
			ingHmdQ4Scratch[2] = qh.z.toDouble()
			ingHmdQ4Scratch[3] = qh.w.toDouble()
		}

		// Controller XYZ for Fix B (only pushed at 50 Hz; refresh unassigned fallback <= 1 Hz for 0 B/tick hot path)
		val duePushNow = pendingRcJump || lastPushNs == 0L || (nowNs - lastPushNs) >= PUSH_INTERVAL_NS
		var lHandOk = false
		var rHandOk = false
		if (duePushNow) {
			var lHand = skeleton.leftHandTracker
			var rHand = skeleton.rightHandTracker
			if (cachedLeftHand?.status?.sendData != true) cachedLeftHand = null
			if (cachedRightHand?.status?.sendData != true) cachedRightHand = null
			if ((lHand == null || rHand == null) && (lastCtrlResolveNs == 0L || (nowNs - lastCtrlResolveNs) >= 1_000_000_000L)) {
				lastCtrlResolveNs = nowNs
				if (skeleton.highRateRecorder.fallbackTrackersOverride != null || skeleton.humanPoseManager.server != null) {
					val resolvedL = if (lHand == null) {
						HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = rHand)
					} else {
						null
					}
					cachedLeftHand = resolvedL
					val resolvedR = if (rHand == null) {
						HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand ?: resolvedL)
					} else {
						null
					}
					cachedRightHand = resolvedR
				}
			}
			if (lHand == null) lHand = cachedLeftHand
			if (rHand == null) rHand = cachedRightHand
			if (lHand != null && lHand === rHand) rHand = null
			lHandOk = packHandPos(0, lHand, nowNs)
			rHandOk = packHandPos(3, rHand, nowNs)
		}

		return ingestInternal(
			nowNs = nowNs,
			mode6T = !hasSeparateWaist,
			hasLeftArm = hasL,
			hasRightArm = hasR,
			natOk = natOk,
			lHandOk = lHandOk,
			rHandOk = rHandOk,
			pauseFlag = false,
		)
	}

	internal fun trackerAgeMs(tracker: Tracker, nowNs: Long): Double {
		val ldt = tracker.lastDataTickNs
		return if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
	}

	internal fun packSkeletonTracker(slot: Int, tracker: Tracker, nowNs: Long) {
		if (!tracker.status.sendData ||
			!IkDefaults.isPhysicalImuWithAccel(tracker) ||
			!tracker.accelPolarityTrusted
		) {
			ingFreshScratch[slot] = false
			return
		}
		val q = tracker.getPhysicsRotation()
		val aW = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
		val ageMs = trackerAgeMs(tracker, nowNs)
		val ok = ageMs <= IkDefaults.hardPacketAgeMs(tracker) &&
			IkMath.isFiniteNonZeroQuat(q) &&
			IkMath.isFiniteVec3(aW)
		ingFreshScratch[slot] = ok
		if (ok) {
			val qOff = slot * 4
			ingQ4Scratch[qOff + 0] = q.x.toDouble()
			ingQ4Scratch[qOff + 1] = q.y.toDouble()
			ingQ4Scratch[qOff + 2] = q.z.toDouble()
			ingQ4Scratch[qOff + 3] = q.w.toDouble()
			val aOff = slot * 3
			ingAccScratch[aOff + 0] = aW.x.toDouble()
			ingAccScratch[aOff + 1] = aW.y.toDouble()
			ingAccScratch[aOff + 2] = aW.z.toDouble()
		}
	}

	internal fun mirrorSlotToAbsent(dstSlot: Int, srcSlot: Int) {
		ingFreshScratch[dstSlot] = true
		System.arraycopy(ingQ4Scratch, srcSlot * 4, ingQ4Scratch, dstSlot * 4, 4)
		System.arraycopy(ingAccScratch, srcSlot * 3, ingAccScratch, dstSlot * 3, 3)
	}

	internal fun packHandPos(dstOff: Int, tracker: Tracker?, nowNs: Long): Boolean {
		if (tracker == null || !tracker.status.sendData || !tracker.hasPosition) {
			ingHandPosScratch[dstOff] = 0.0
			ingHandPosScratch[dstOff + 1] = 0.0
			ingHandPosScratch[dstOff + 2] = 0.0
			return false
		}
		val p = tracker.position
		val ageMs = trackerAgeMs(tracker, nowNs)
		if (ageMs > IkDefaults.hardPacketAgeMs(tracker) || !IkMath.isFiniteVec3(p)) {
			ingHandPosScratch[dstOff] = 0.0
			ingHandPosScratch[dstOff + 1] = 0.0
			ingHandPosScratch[dstOff + 2] = 0.0
			return false
		}
		val px = p.x.toDouble()
		val py = p.y.toDouble()
		val pz = p.z.toDouble()
		if (px * px + py * py + pz * pz <= 1e-8) {
			ingHandPosScratch[dstOff] = 0.0
			ingHandPosScratch[dstOff + 1] = 0.0
			ingHandPosScratch[dstOff + 2] = 0.0
			return false
		}
		ingHandPosScratch[dstOff] = px
		ingHandPosScratch[dstOff + 1] = py
		ingHandPosScratch[dstOff + 2] = pz
		return true
	}

	/**
	 * Zero-allocation direct primitive ingest for unit tests and synthetic physics verification.
	 * `qImuXyzw9x4` has length 36, `aWorld9x3` length 27, `pHmd3` length 3, `qHmdXyzw4` length 4.
	 */
	@JvmOverloads
	fun ingestDirect(
		nowNs: Long,
		qImuXyzw9x4: DoubleArray,
		aWorld9x3: DoubleArray,
		pHmd3: DoubleArray,
		qHmdXyzw4: DoubleArray,
		fresh9: BooleanArray? = null,
		natOk: Boolean = true,
		pLeftHand3: DoubleArray? = null,
		lHandOk: Boolean = false,
		pRightHand3: DoubleArray? = null,
		rHandOk: Boolean = false,
		mode6T: Boolean = false,
		hasLeftArm: Boolean = true,
		hasRightArm: Boolean = true,
		pauseFlag: Boolean = false,
	): Boolean {
		if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing || pauseFlag) {
			aaNeedReset = true
			return false
		}
		latestOpticalSlotMask = 0
		for (k in 0 until NUM_IMUS) {
			val ok = (fresh9 == null || fresh9[k]) &&
				isFiniteQuat4(qImuXyzw9x4, k * 4) &&
				IkMath.isFiniteVec3Arr(aWorld9x3, k * 3)
			ingFreshScratch[k] = ok
			if (ok) {
				System.arraycopy(qImuXyzw9x4, k * 4, ingQ4Scratch, k * 4, 4)
				System.arraycopy(aWorld9x3, k * 3, ingAccScratch, k * 3, 3)
			}
		}
		if (mode6T) mirrorSlotToAbsent(1, 0)
		if (!hasLeftArm) mirrorSlotToAbsent(7, 2)
		if (!hasRightArm) mirrorSlotToAbsent(8, 2)

		val hOk = natOk && IkMath.isFiniteVec3Arr(pHmd3, 0) && isFiniteQuat4(qHmdXyzw4, 0)
		if (hOk) {
			ingHmdPosScratch[0] = pHmd3[0]
			ingHmdPosScratch[1] = pHmd3[1]
			ingHmdPosScratch[2] = pHmd3[2]
			System.arraycopy(qHmdXyzw4, 0, ingHmdQ4Scratch, 0, 4)
		}
		val lhValid = if (lHandOk &&
			pLeftHand3 != null &&
			IkMath.isFiniteVec3Arr(pLeftHand3, 0) &&
			(pLeftHand3[0] * pLeftHand3[0] + pLeftHand3[1] * pLeftHand3[1] + pLeftHand3[2] * pLeftHand3[2]) > 1e-8
		) {
			ingHandPosScratch[0] = pLeftHand3[0]
			ingHandPosScratch[1] = pLeftHand3[1]
			ingHandPosScratch[2] = pLeftHand3[2]
			true
		} else {
			ingHandPosScratch[0] = 0.0
			ingHandPosScratch[1] = 0.0
			ingHandPosScratch[2] = 0.0
			false
		}
		val rhValid = if (rHandOk &&
			pRightHand3 != null &&
			IkMath.isFiniteVec3Arr(pRightHand3, 0) &&
			(pRightHand3[0] * pRightHand3[0] + pRightHand3[1] * pRightHand3[1] + pRightHand3[2] * pRightHand3[2]) > 1e-8
		) {
			ingHandPosScratch[3] = pRightHand3[0]
			ingHandPosScratch[4] = pRightHand3[1]
			ingHandPosScratch[5] = pRightHand3[2]
			true
		} else {
			ingHandPosScratch[3] = 0.0
			ingHandPosScratch[4] = 0.0
			ingHandPosScratch[5] = 0.0
			false
		}
		return ingestInternal(nowNs, mode6T, hasLeftArm, hasRightArm, hOk, lhValid, rhValid, pauseFlag)
	}

	internal fun ingestInternal(
		nowNs: Long,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		natOk: Boolean,
		lHandOk: Boolean,
		rHandOk: Boolean,
		pauseFlag: Boolean,
	): Boolean {
		val a = arena ?: run {
			ensureBuffersAllocated()
			arena ?: return false
		}
		if (firstTickNs == 0L) firstTickNs = nowNs
		val dt = if (prevTickNs == 0L) 0.0 else (nowNs - prevTickNs) * 1e-9
		val gapJump = (prevTickNs == 0L || dt <= 0.0 || dt > GAP_RESET_S)
		prevTickNs = nowNs
		lastIngestNs = nowNs

		// Causal HMD freeze & jump checks (wall-clock duration so 500-950 Hz server loops never false-latch)
		var hmdJump = false
		if (natOk) {
			if (hasPrevRawHmd) {
				val dx = ingHmdPosScratch[0] - prevRawHmdPos[0]
				val dy = ingHmdPosScratch[1] - prevRawHmdPos[1]
				val dz = ingHmdPosScratch[2] - prevRawHmdPos[2]
				val dp = sqrt(dx * dx + dy * dy + dz * dz)
				val dq = IkMath.quatAngleDeg(
					ingHmdQ4Scratch[0],
					ingHmdQ4Scratch[1],
					ingHmdQ4Scratch[2],
					ingHmdQ4Scratch[3],
					prevRawHmdQ4[0],
					prevRawHmdQ4[1],
					prevRawHmdQ4[2],
					prevRawHmdQ4[3],
				)
				if (dp < 1e-7 && dq < 1e-7) {
					hmdFrozenAccumS = if (!gapJump && dt > 0.0) min(10.0, hmdFrozenAccumS + dt) else 0.0
				} else {
					hmdFrozenAccumS = 0.0
				}
				if (dp > 0.25 || dq > 30.0) hmdJump = true
			} else {
				hmdFrozenAccumS = 0.0
			}
			System.arraycopy(ingHmdPosScratch, 0, prevRawHmdPos, 0, 3)
			System.arraycopy(ingHmdQ4Scratch, 0, prevRawHmdQ4, 0, 4)
			hasPrevRawHmd = true
		} else {
			hmdFrozenAccumS = 0.0
			hasPrevRawHmd = false
		}
		val hmdFrozen = (hmdFrozenAccumS >= HMD_FROZEN_MIN_S)
		val badBase = hmdFrozen || !natOk || pauseFlag || hmdStabilizing
		val discont = gapJump || pendingRcJump || hmdJump

		// Causal ZOH hold on stale/frozen HMD and IMUs
		if (natOk && !hmdFrozen) {
			System.arraycopy(ingHmdPosScratch, 0, lastFreshHmdPos, 0, 3)
			normalizeQuat4Into(ingHmdQ4Scratch, 0, lastFreshHmdQ4, 0)
			hasLastFreshHmd = true
		}
		var freshMask = 0
		for (k in 0 until NUM_IMUS) {
			if (ingFreshScratch[k]) {
				freshMask = freshMask or (1 shl k)
				normalizeQuat4Into(ingQ4Scratch, k * 4, lastFreshQ4, k * 4)
				System.arraycopy(ingAccScratch, k * 3, lastFreshAcc3, k * 3, 3)
			}
		}
		lastFreshValidMask = freshMask
		lastTopology6T = mode6T
		lastHasLeftArm = hasLeftArm
		lastHasRightArm = hasRightArm

		// Capture exact Fix A pure-yaw hardware step Delta_hw on first fresh post-reset frame
		if (pendingYawDeltaHwCapture && pendingResetSlotIdx >= 0 && freshMask != 0) {
			val base = pendingResetSlotIdx * NUM_IMUS
			for (k in 0 until NUM_IMUS) {
				val bit = 1 shl k
				if ((freshMask and bit) != 0 && (preResetValidMask and bit) != 0) {
					a.rstDeltaHw[base + k] = computeYawStepBetweenQuats(
						preResetQ4,
						k * 4,
						lastFreshQ4,
						k * 4,
					)
				}
			}
			pendingYawDeltaHwCapture = false
			pendingResetSlotIdx = -1
		}

		// Pack 70 scalar AA channels (27 acc + 3 hmdPos + 36 hemisphere-aligned imuQ + 4 hmdQ)
		System.arraycopy(lastFreshAcc3, 0, ingXNow70, 0, 27)
		System.arraycopy(lastFreshHmdPos, 0, ingXNow70, 27, 3)
		val resetFilter = discont || aaNeedReset
		for (k in 0 until NUM_IMUS) {
			val qOff = k * 4
			var qx = lastFreshQ4[qOff + 0]
			var qy = lastFreshQ4[qOff + 1]
			var qz = lastFreshQ4[qOff + 2]
			var qw = lastFreshQ4[qOff + 3]
			if (!resetFilter) {
				val dot = qx *
					a.aaPrevQ[qOff + 0] +
					qy *
					a.aaPrevQ[qOff + 1] +
					qz *
					a.aaPrevQ[qOff + 2] +
					qw *
					a.aaPrevQ[qOff + 3]
				if (dot < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
			}
			a.aaPrevQ[qOff + 0] = qx
			a.aaPrevQ[qOff + 1] = qy
			a.aaPrevQ[qOff + 2] = qz
			a.aaPrevQ[qOff + 3] = qw
			val dst = 30 + qOff
			ingXNow70[dst + 0] = qx
			ingXNow70[dst + 1] = qy
			ingXNow70[dst + 2] = qz
			ingXNow70[dst + 3] = qw
		}
		var hqx = lastFreshHmdQ4[0]
		var hqy = lastFreshHmdQ4[1]
		var hqz = lastFreshHmdQ4[2]
		var hqw = lastFreshHmdQ4[3]
		if (!resetFilter) {
			val dot = hqx * a.aaPrevQ[36] + hqy * a.aaPrevQ[37] + hqz * a.aaPrevQ[38] + hqw * a.aaPrevQ[39]
			if (dot < 0.0) {
				hqx = -hqx
				hqy = -hqy
				hqz = -hqz
				hqw = -hqw
			}
		}
		a.aaPrevQ[36] = hqx
		a.aaPrevQ[37] = hqy
		a.aaPrevQ[38] = hqz
		a.aaPrevQ[39] = hqw
		ingXNow70[66] = hqx
		ingXNow70[67] = hqy
		ingXNow70[68] = hqz
		ingXNow70[69] = hqw

		// Step exact 12 Hz 2nd-order Butterworth AA LPF (only 1 exp, 1 cos, 1 sin per tick!)
		if (resetFilter) {
			System.arraycopy(ingXNow70, 0, a.aaY, 0, AA_CHANNELS)
			a.aaV.fill(0.0)
			System.arraycopy(ingXNow70, 0, a.aaPrevX, 0, AA_CHANNELS)
			aaNeedReset = false
		} else {
			val dtC = dt.coerceIn(1e-6, GAP_RESET_S)
			if (abs(dtC - lastAaDtC) > 1e-9) {
				val ex = exp(-AA_SIG * dtC)
				val cd = cos(AA_WD * dtC)
				val sd = sin(AA_WD * dtC)
				cachedCEe = ex * (cd + AA_SIG_OVER_WD * sd)
				cachedCEv = ex * (sd * AA_INV_WD)
				cachedCVe = ex * (AA_NEG_WN2_OVER_WD * sd)
				cachedCVv = ex * (cd - AA_SIG_OVER_WD * sd)
				lastAaDtC = dtC
			}
			val cEe = cachedCEe
			val cEv = cachedCEv
			val cVe = cachedCVe
			val cVv = cachedCVv
			for (c in 0 until AA_CHANNELS) {
				val xNew = ingXNow70[c]
				val uk = 0.5 * (a.aaPrevX[c] + xNew)
				val e0 = a.aaY[c] - uk
				val v0 = a.aaV[c]
				a.aaY[c] = uk + cEe * e0 + cEv * v0
				a.aaV[c] = cVe * e0 + cVv * v0
				a.aaPrevX[c] = xNew
			}
		}

		poolBadBase = poolBadBase || badBase
		poolDiscont = poolDiscont || discont
		poolPause = poolPause || pauseFlag

		// Decimated 50 Hz lock-free Seqlock SPSC push (always push first frame of a new rc cleanly)
		val duePush = pendingRcJump || lastPushNs == 0L || (nowNs - lastPushNs) >= PUSH_INTERVAL_NS
		if (duePush) {
			pushToSpscRing(a, nowNs, freshMask, natOk, lHandOk, rHandOk, mode6T, hasLeftArm, hasRightArm)
			lastPushNs = nowNs
			poolBadBase = false
			poolDiscont = false
			poolPause = false
			pendingRcJump = false

			if (workerAnchorNs == 0L) workerAnchorNs = nowNs
			if (startBackgroundWorker && workerRunning.get()) {
				val minStrideNs = (safeSolveStrideS() * 1e9).toLong()
				val prevStartNs = lastSolveStartNs
				val refNs = if (prevStartNs != 0L) prevStartNs else workerAnchorNs
				if (refNs != 0L && (nowNs - refNs) >= minStrideNs && lastUnparkedRefNs != refNs) {
					lastUnparkedRefNs = refNs
					workerThread?.let { LockSupport.unpark(it) }
				}
			}
		}
		return true
	}

	internal fun pushToSpscRing(
		a: Arena,
		nowNs: Long,
		freshMask: Int,
		natOk: Boolean,
		lHandOk: Boolean,
		rHandOk: Boolean,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	) {
		val seq = writeCommitSeq.get()
		writeStartSeq.set(seq + 1L)
		val idx = (seq and RING_MASK).toInt()
		val tSim = (nowNs - firstTickNs) * 1e-9
		a.ringTSec[idx] = tSim
		val accBase = idx * 27
		for (c in 0 until 27) {
			a.ringImuAcc[accBase + c] = a.aaY[c].toFloat()
		}
		val qBase = idx * 27
		for (k in 0 until NUM_IMUS) {
			val src = 30 + k * 4
			var qx = a.aaY[src + 0]
			var qy = a.aaY[src + 1]
			var qz = a.aaY[src + 2]
			var qw = a.aaY[src + 3]
			val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (n > 1e-12) {
				val inv = 1.0 / n
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
			} else {
				qx = 0.0
				qy = 0.0
				qz = 0.0
				qw = 1.0
			}
			if (qw < 0.0) {
				qx = -qx
				qy = -qy
				qz = -qz
			}
			val dst = qBase + k * 3
			a.ringImuQ3[dst + 0] = qx.toFloat()
			a.ringImuQ3[dst + 1] = qy.toFloat()
			a.ringImuQ3[dst + 2] = qz.toFloat()
		}
		val hBase = idx * 3
		a.ringHmdPos[hBase + 0] = a.aaY[27].toFloat()
		a.ringHmdPos[hBase + 1] = a.aaY[28].toFloat()
		a.ringHmdPos[hBase + 2] = a.aaY[29].toFloat()
		var hqx = a.aaY[66]
		var hqy = a.aaY[67]
		var hqz = a.aaY[68]
		var hqw = a.aaY[69]
		val hn = sqrt(hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw)
		if (hn > 1e-12) {
			val inv = 1.0 / hn
			hqx *= inv
			hqy *= inv
			hqz *= inv
			hqw *= inv
		} else {
			hqx = 0.0
			hqy = 0.0
			hqz = 0.0
			hqw = 1.0
		}
		if (hqw < 0.0) {
			hqx = -hqx
			hqy = -hqy
			hqz = -hqz
		}
		a.ringHmdQ3[hBase + 0] = hqx.toFloat()
		a.ringHmdQ3[hBase + 1] = hqy.toFloat()
		a.ringHmdQ3[hBase + 2] = hqz.toFloat()

		val handBase = idx * 6
		for (c in 0 until 6) {
			a.ringHandPos[handBase + c] = ingHandPosScratch[c].toFloat()
		}

		// G1: Per-hand 50 Hz bit-identical optical freeze detector (0 B/tick)
		val dtHandS = if (prevHandPushNs > 0L && nowNs > prevHandPushNs) (nowNs - prevHandPushNs) * 1e-9 else 0.0
		if (dtHandS <= 0.0 || dtHandS > 0.25) {
			clearHandFreezeState()
		}
		prevHandPushNs = nowNs
		var vHmdMs = 0.0
		if (natOk) {
			if (hasPrevHmdPosForFreeze && dtHandS > 1e-4) {
				val dx = lastFreshHmdPos[0] - prevHmdPosForFreeze[0]
				val dy = lastFreshHmdPos[1] - prevHmdPosForFreeze[1]
				val dz = lastFreshHmdPos[2] - prevHmdPosForFreeze[2]
				vHmdMs = sqrt(dx * dx + dy * dy + dz * dz) / dtHandS
			}
			prevHmdPosForFreeze[0] = lastFreshHmdPos[0]
			prevHmdPosForFreeze[1] = lastFreshHmdPos[1]
			prevHmdPosForFreeze[2] = lastFreshHmdPos[2]
			hasPrevHmdPosForFreeze = true
		} else {
			hasPrevHmdPosForFreeze = false
		}
		var lHandFrozen = false
		var rHandFrozen = false
		for (side in 0 until 2) {
			val armSlot = 7 + side
			val hasArmSide = if (side == 0) hasLeftArm else hasRightArm
			val handOkSide = if (side == 0) lHandOk else rHandOk
			val qOff = armSlot * 4
			val pqOff = side * 4
			var wUaDegS = 0.0
			if (hasArmSide && (freshMask and (1 shl armSlot)) != 0) {
				if (hasPrevArmQ4ForFreeze[side] && dtHandS > 1e-4) {
					wUaDegS = IkMath.quatAngleDeg(
						lastFreshQ4[qOff],
						lastFreshQ4[qOff + 1],
						lastFreshQ4[qOff + 2],
						lastFreshQ4[qOff + 3],
						prevArmQ4ForFreeze[pqOff],
						prevArmQ4ForFreeze[pqOff + 1],
						prevArmQ4ForFreeze[pqOff + 2],
						prevArmQ4ForFreeze[pqOff + 3],
					) /
						dtHandS
				}
				prevArmQ4ForFreeze[pqOff] = lastFreshQ4[qOff]
				prevArmQ4ForFreeze[pqOff + 1] = lastFreshQ4[qOff + 1]
				prevArmQ4ForFreeze[pqOff + 2] = lastFreshQ4[qOff + 2]
				prevArmQ4ForFreeze[pqOff + 3] = lastFreshQ4[qOff + 3]
				hasPrevArmQ4ForFreeze[side] = true
			} else {
				hasPrevArmQ4ForFreeze[side] = false
			}
			if (!handOkSide) {
				handFreezeStreak[side] = 0
				hasPrevRawHand[side] = false
				continue
			}
			val hOff = side * 3
			val hx = ingHandPosScratch[hOff]
			val hy = ingHandPosScratch[hOff + 1]
			val hz = ingHandPosScratch[hOff + 2]
			if (hasPrevRawHand[side]) {
				val dx = hx - prevRawHandPos[hOff]
				val dy = hy - prevRawHandPos[hOff + 1]
				val dz = hz - prevRawHandPos[hOff + 2]
				if (sqrt(dx * dx + dy * dy + dz * dz) < 1e-6) {
					handFreezeStreak[side] = handFreezeStreak[side] + 1
				} else {
					handFreezeStreak[side] = 0
				}
			} else {
				handFreezeStreak[side] = 0
				hasPrevRawHand[side] = true
			}
			prevRawHandPos[hOff] = hx
			prevRawHandPos[hOff + 1] = hy
			prevRawHandPos[hOff + 2] = hz
			val frozenSide = handFreezeStreak[side] >= HAND_FREEZE_STREAK_STATIC ||
				(handFreezeStreak[side] >= HAND_FREEZE_STREAK_MOVING && (wUaDegS > 10.0 || vHmdMs > 0.05))
			if (frozenSide) {
				if (side == 0) lHandFrozen = true else rHandFrozen = true
			}
		}
		a.ringRc[idx] = currentRc

		var flags = freshMask and 0x1FF
		if (natOk) flags = flags or RFLAG_NAT_OK
		if (lHandOk && !lHandFrozen) flags = flags or RFLAG_LHAND_OK
		if (rHandOk && !rHandFrozen) flags = flags or RFLAG_RHAND_OK
		if (lHandFrozen) flags = flags or RFLAG_LHAND_FROZEN
		if (rHandFrozen) flags = flags or RFLAG_RHAND_FROZEN
		if (poolBadBase) flags = flags or RFLAG_BAD_BASE
		if (poolDiscont) flags = flags or RFLAG_DISCONT
		if (poolPause) flags = flags or RFLAG_PAUSE
		if (mode6T) flags = flags or RFLAG_MODE_6T
		if (hasLeftArm) flags = flags or RFLAG_HAS_L_ARM
		if (hasRightArm) flags = flags or RFLAG_HAS_R_ARM
		a.ringFlags[idx] = flags

		val prSlot = pendingResetTimeSlotIdx
		if (prSlot >= 0 && currentRc == pendingResetTimeRc) {
			a.rstTSec[prSlot] = tSim
			pendingResetTimeSlotIdx = -1
			pendingResetTimeRc = -1
		}

		writeCommitSeq.set(seq + 1L)
	}

	internal fun workerLoop() {
		try {
			var lastSolveEndSeq = 0L
			var lastSolveEpoch = -1L
			while (!workerStopRequested.get()) {
				val curSchedGen = IkThreadSchedulerHook.configGeneration.get()
				if (curSchedGen != workerSeenSchedGen.get()) {
					workerSeenSchedGen.set(curSchedGen)
					// Runs BackgroundReferenceEstimator under OS EcoQoS / SCHED_IDLE / IDLE priority
					IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
				}
				if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
					LockSupport.parkNanos(200_000_000L)
					continue
				}
				val epoch = solveEpoch.get()
				if (epoch != lastSolveEpoch) {
					lastSolveEpoch = epoch
					lastSolveEndSeq = 0L
				}
				val endSeq = writeCommitSeq.get()
				val floorSeq = validFloorSeq.get()
				val nowNs = lastIngestNs
				val prevStartNs = lastSolveStartNs
				val refNs = if (prevStartNs != 0L) prevStartNs else workerAnchorNs
				if (nowNs == 0L || refNs == 0L || endSeq <= lastSolveEndSeq || (endSeq - floorSeq) < 25L) {
					LockSupport.parkNanos(200_000_000L)
					continue
				}
				val minStrideNs = (safeSolveStrideS() * 1e9).toLong()
				val elapsedNs = nowNs - refNs
				if (elapsedNs < minStrideNs) {
					LockSupport.parkNanos(min(minStrideNs - elapsedNs, 200_000_000L))
					continue
				}
				// Throttled free-run with minStrideS floor and ZERO catch-up: anchor inside arenaLock.
				val tNow = currentSimTimeSec()
				val armFlags = appliedArmStateFlags
				val armPair = appliedArmPair
				executeWindowSolve(
					endSeq,
					tNow,
					epoch,
					paced = true,
					lagS = nominalLagS,
					publishDirect = true,
					armStateFlags = armFlags,
					heldArmPair = armPair,
					workerStartNs = nowNs,
				)
				if (lastSolveStartNs == nowNs) {
					lastSolveEndSeq = endSeq
				}
			}
		} catch (t: Throwable) {
			LogManager.warning("[BackgroundReferenceEstimator] Worker loop error: ${t.message}")
		} finally {
			workerRunning.set(false)
		}
	}

	/**
	 * Deterministic headless replay solver (`EtalonReplayRunner.java` & unit tests).
	 * Runs synchronously with zero sleeps using ONLY ring frames `<= nowNs`, scheduling causal
	 * publication at `nowNs + publishDelayS` (zero future peeking).
	 */
	@JvmOverloads
	fun solveWindowSyncForReplay(nowNs: Long, publishDelayS: Double = DEFAULT_REPLAY_LATENCY_S): Boolean {
		if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) return false
		val epoch = solveEpoch.get()
		val endSeq = writeCommitSeq.get()
		val tNow = if (firstTickNs != 0L) (nowNs - firstTickNs) * 1e-9 else 0.0
		val publishAtNs = nowNs + (max(0.0, publishDelayS) * 1e9).toLong()
		val ok = executeWindowSolve(
			endSeq,
			tNow,
			epoch,
			paced = false,
			lagS = nominalLagS,
			publishDirect = false,
			replayPublishAtNs = publishAtNs,
		)
		if (!ok) {
			synchronized(publishLock) {
				if (pendingReplayEpoch == epoch) pendingReplayValid = false
			}
			return false
		}
		if (publishDelayS <= 0.0) {
			return advanceReplayPublish(nowNs)
		}
		return true
	}

	/** Commits a scheduled deterministic replay result once simulation clock reaches `publishAtNs`. */
	fun advanceReplayPublish(nowNs: Long): Boolean {
		if (!pendingReplayValid) return false
		if (nowNs < pendingReplayPublishAtNs) return false
		synchronized(publishLock) {
			if (!pendingReplayValid) return false
			if (solveEpoch.get() != pendingReplayEpoch || pendingReplayResult.rc != currentRc) {
				pendingReplayValid = false
				return false
			}
			val dst = publishSlots[nextPublishSlotIdx]
			dst.copyFrom(pendingReplayResult)
			markArmAcquired(dst)
			liveResult = dst
			nextPublishSlotIdx = 1 - nextPublishSlotIdx
			pendingReplayValid = false
			return true
		}
	}

	internal fun solveOnceForTest(paced: Boolean = false, overrideLagS: Double = nominalLagS): Boolean {
		val epoch = solveEpoch.get()
		val endSeq = writeCommitSeq.get()
		val tNow = currentSimTimeSec()
		return executeWindowSolve(endSeq, tNow, epoch, paced = paced, lagS = overrideLagS, publishDirect = true)
	}

	// -------------------------------------------------------------------------
	// Package-Private Split Forwarding Members (preserve test & caller API)
	// -------------------------------------------------------------------------

	internal fun runArmControllerHmmV31(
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
	): Int = runArmControllerHmmV31Impl(
		a, epSegStart, nSegs, startSeq, tWinEnd, lagS, tNextStartSess,
		useWarmStart, hasLeftArm, hasRightArm, mBgOut, mFishOut, epoch, paced,
	)

	internal fun armCh1FisherSchurPair(a: Arena, nBins: Int, lUa: Double, out2: DoubleArray) = armCh1FisherSchurPairImpl(a, nBins, lUa, out2)

	internal fun armCh1FisherSchur(a: Arena, nBins: Int, lUa: Double): Double = armCh1FisherSchurImpl(a, nBins, lUa)

	internal fun armG8GatePasses(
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
	): Boolean = armG8GatePassesImpl(ab, useEp, ch2BinsUsed, sb, sloc, sg, mfar, schG, schBlk, medRes)

	internal fun maybeApplyArmCh1SchurGuard(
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
	): Int = maybeApplyArmCh1SchurGuardImpl(
		a, side, armSlot, lastSeg, nBins, abCh1, ch2BinsUsed, pubPass, pubThRad, lUa,
		isFirstResetAnchor, canUseExitPrior, snapPriorTSec, tNextStartSess, useWarmStart,
		epoch, paced, startSeq,
	)

	internal fun runArmCircularHmm1d(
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
		snapOff: Int = LOCW_ARM_PRIOR_SNAP,
		candOff: Int = LOCW_ARM_PRIOR_CAND,
		candValid: BooleanArray = a.armCandValid,
		candRc: IntArray = a.armCandRc,
		candTSec: DoubleArray = a.armCandTSec,
	): Boolean = runArmCircularHmm1dImpl(
		a, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior,
		snapPriorTSec, tNextStartSess, useWarmStart, epoch, paced, startSeq,
		snapOff, candOff, candValid, candRc, candTSec,
	)

	internal fun interpArmBinYawRad(a: Arena, bin0: Int, bin1: Int, tRel: Double): Double = interpArmBinYawRadImpl(a, bin0, bin1, tRel)

	internal fun nearestGridLocal(a: Arena, mOff: Int, mLen: Int, tRel: Double): Int = nearestGridLocalImpl(a, mOff, mLen, tRel)

	// -------------------------------------------------------------------------
	// Public Query & Unit-Test Hooks
	// -------------------------------------------------------------------------

	/** Lock-free read of the latest published [BackgroundReferenceResult]. */
	fun getLatestResult(): BackgroundReferenceResult = liveResult

	internal fun markArmAcquired(result: BackgroundReferenceResult) {
		if (result.armCtrlActiveMask != 0 && result.armGuardHeldMask == 0) acquiredArmEpoch = result.armSolveEpoch
	}

	fun armEpoch(): Long = solveEpoch.get()

	fun getCurrentRc(): Int = currentRc

	fun getCurrentMountEpoch(): Int = currentMountEpoch

	fun getSnapshot(): BackgroundReferenceSnapshot {
		val res = liveResult
		val frames = (writeCommitSeq.get() - validFloorSeq.get()).coerceIn(0L, MAX_WIN.toLong()).toInt()
		var obsSlots = 0
		var greenEdges = 0
		var mountObs = 0
		if (res.valid) {
			for (k in 0 until NUM_IMUS) {
				if (isSlotActiveForTopology(k, res.topologyMode6T, res.hasLeftArm, res.hasRightArm) && res.obsState[k] > 0) {
					obsSlots++
				}
			}
			for (e in 0 until NUM_EDGES_TOTAL) {
				if (isEdgeActiveForTopology(e, res.topologyMode6T, res.hasLeftArm, res.hasRightArm) &&
					res.slipCleanBg[e] &&
					res.minEigBg[e] >= GREEN_MIN_EIG_BG
				) {
					greenEdges++
				}
			}
			for (k in 0 until MOUNT_SLOTS) {
				if (!(res.topologyMode6T && k == 1) && res.mountFisher[k] > 0.0) mountObs++
			}
		}
		return BackgroundReferenceSnapshot(
			enabled = enabled,
			running = workerRunning.get(),
			buffersAllocated = arena != null,
			allocatedBytes = totalAllocatedBytes(),
			valid = res.valid,
			solveSeq = res.solveSeq,
			solvesCompleted = solvesCompleted,
			solvesSkippedIdle = solvesSkippedIdle,
			solvesAborted = solvesAborted,
			lastSolveCpuMs = lastSolveCpuMs,
			lastSolveWallMs = lastSolveWallMs,
			lastDutyCycle = lastDutyCycle,
			ringFrames = frames,
			ringSeconds = frames * 0.02,
			lastPubLagSec = lastPubLagSec,
			rc = currentRc,
			mountEpoch = currentMountEpoch,
			obsSlots = obsSlots,
			greenStrapEdges = greenEdges,
			mountObservedSlots = mountObs,
		)
	}

	internal fun getPacer(): CooperativePacer = pacer

	internal fun getLastDiagSummary(): DiagSummary = DiagSummary(
		segmentsSolved = diagSegmentsSolved,
		yawChainsSmoothed = diagYawChainsSmoothed,
		armFixBActiveMask = diagArmFixBActiveMask,
		slipCount = diagSlipCount,
		bumpCount = diagBumpCount,
		exitingStrapFrames = diagExitingStrapFrames,
		abortedByOverwrite = diagAbortedByOverwrite,
		abortedByEpoch = diagAbortedByEpoch,
	)

	internal fun getRingWriteCommitSeqForTest(): Long = writeCommitSeq.get()

	internal fun getCausalStandHmdYForTest(): Double = causalStandHmdY

	internal fun readRingAccForTest(seq: Long, slot: Int, out3: DoubleArray): Boolean {
		val a = arena ?: return false
		if (seq < validFloorSeq.get() || seq >= writeCommitSeq.get() || slot !in 0 until NUM_IMUS) return false
		val off = ringIdx(seq) * 27 + slot * 3
		out3[0] = a.ringImuAcc[off + 0].toDouble()
		out3[1] = a.ringImuAcc[off + 1].toDouble()
		out3[2] = a.ringImuAcc[off + 2].toDouble()
		return true
	}

	internal fun readAaYForTest(channel: Int): Double = arena?.aaY?.get(channel) ?: Double.NaN

	internal fun getLastArmSwapBinCountForTest(): Int {
		val a = arena ?: return 0
		var cnt = 0
		for (m in 0 until ARM_HMM_MAX_BINS) {
			if (a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) cnt++
		}
		return cnt
	}

	internal fun runZpSvf4AndD2ForTest(
		tSec: DoubleArray,
		x: DoubleArray,
		fcHz: Double = SVF4_FC_HZ,
		gapResetS: Double = GAP_RESET_S,
		outY: DoubleArray,
		outD2: DoubleArray,
	): Boolean {
		val n = tSec.size
		if (n <= 0 || n > MAX_WIN || x.size < n || outY.size < n || outD2.size < n) return false
		ensureBuffersAllocated()
		val a = arena ?: return false
		for (i in 0 until n) {
			a.ringTSec[i] = tSec[i]
			a.filtFwd[i] = x[i]
		}
		validFloorSeq.set(0L)
		writeStartSeq.set(n.toLong())
		writeCommitSeq.set(n.toLong())
		val dtMed = estimateSegDtMed(a, 0L, n)
		val epoch = solveEpoch.get()
		if (!zpSvf41ChPaced(a, 0L, n, dtMed, fcHz, gapResetS, epoch, paced = false, startSeq = 0L)) return false
		centralD2NonUniform1Ch(a, 0L, n, gapResetS)
		System.arraycopy(a.filtFwd, 0, outY, 0, n)
		System.arraycopy(a.filtXExt, 0, outD2, 0, n)
		return true
	}

	internal fun runStreamTrackerToCacheForTest(
		tSec: DoubleArray,
		accFlat3: FloatArray,
		q3Flat: FloatArray,
		slot: Int,
		outCache12: FloatArray,
	): Int {
		val n = tSec.size
		if (n <= 0 || n > MAX_WIN || slot !in 0 until NUM_IMUS) return -1
		val nCache = (n + 1) ushr 1
		if (accFlat3.size < n * 3 || q3Flat.size < n * 3 || outCache12.size < nCache * 12) return -1
		ensureBuffersAllocated()
		val a = arena ?: return -1
		val slotOff = slot * 3
		for (i in 0 until n) {
			a.ringTSec[i] = tSec[i]
			val base = i * 27 + slotOff
			a.ringImuAcc[base + 0] = accFlat3[i * 3 + 0]
			a.ringImuAcc[base + 1] = accFlat3[i * 3 + 1]
			a.ringImuAcc[base + 2] = accFlat3[i * 3 + 2]
			a.ringImuQ3[base + 0] = q3Flat[i * 3 + 0]
			a.ringImuQ3[base + 1] = q3Flat[i * 3 + 1]
			a.ringImuQ3[base + 2] = q3Flat[i * 3 + 2]
		}
		validFloorSeq.set(0L)
		writeStartSeq.set(n.toLong())
		writeCommitSeq.set(n.toLong())
		val dtMed = estimateSegDtMed(a, 0L, n)
		val epoch = solveEpoch.get()
		curSolveEpoch = epoch
		curSolveStartSeq = 0L
		curSolvePaced = false
		if (!streamTrackerToCache(a, 0L, n, dtMed, slot, a.trkBufA, epoch, paced = false, startSeq = 0L)) return -1
		System.arraycopy(a.trkBufA, 0, outCache12, 0, nCache * 12)
		return nCache
	}

	internal fun copyYawPriorForTest(outMu9: DoubleArray, outL81: DoubleArray): Boolean = synchronized(arenaLock) {
		if (!yawPriorValid) return false
		System.arraycopy(yawPriorMu, 0, outMu9, 0, NUM_IMUS)
		System.arraycopy(yawPriorL, 0, outL81, 0, 81)
		return true
	}

	internal fun copyStrapPriorForTest(edgeIdx: Int, outG36: DoubleArray, outRhs6: DoubleArray): Boolean = synchronized(arenaLock) {
		val a = arena ?: return false
		if (!strapPriorHasData || edgeIdx !in 0 until NUM_EDGES_TOTAL) return false
		System.arraycopy(a.gPrior, edgeIdx * 36, outG36, 0, 36)
		System.arraycopy(a.rhsPrior, edgeIdx * 6, outRhs6, 0, 6)
		return true
	}

	internal fun copyMountPriorForTest(outC7: DoubleArray, outS7: DoubleArray, outF7: DoubleArray) {
		synchronized(arenaLock) {
			System.arraycopy(mountPriorC, 0, outC7, 0, MOUNT_SLOTS)
			System.arraycopy(mountPriorS, 0, outS7, 0, MOUNT_SLOTS)
			System.arraycopy(mountPriorF, 0, outF7, 0, MOUNT_SLOTS)
		}
	}

	internal fun copyCalEdgePriorForTest(outYaw9: DoubleArray, outLocked9: BooleanArray): Int = synchronized(arenaLock) {
		val slot = calPriorLastSlot
		if (slot !in 0 until CAL_PRIOR_HIST_CAP || calPriorRc[slot] < 0) {
			outYaw9.fill(0.0)
			outLocked9.fill(false)
			return -1
		}
		val off = slot * NUM_EDGES_TOTAL
		System.arraycopy(calPriorEdgeYaw, off, outYaw9, 0, NUM_EDGES_TOTAL)
		System.arraycopy(calPriorEdgeLocked, off, outLocked9, 0, NUM_EDGES_TOTAL)
		return calPriorRc[slot]
	}

	internal fun copyCalEdgePriorForRcForTest(targetRc: Int, outYaw9: DoubleArray, outLocked9: BooleanArray): Boolean = synchronized(arenaLock) {
		val slot = findCalPriorSlot(calPriorRc, targetRc)
		if (slot < 0) {
			outYaw9.fill(0.0)
			outLocked9.fill(false)
			return false
		}
		val off = slot * NUM_EDGES_TOTAL
		System.arraycopy(calPriorEdgeYaw, off, outYaw9, 0, NUM_EDGES_TOTAL)
		System.arraycopy(calPriorEdgeLocked, off, outLocked9, 0, NUM_EDGES_TOTAL)
		return true
	}

	internal fun getLastExitedTSecForTest(): Double = synchronized(arenaLock) { lastExitedTSec }

	internal fun getLastSolveStartNsForTest(): Long = lastSolveStartNs

	internal fun copyArmCh2MForTest(outRad2: DoubleArray, outValid2: DoubleArray, outN2: DoubleArray, outT2: DoubleArray): Boolean = synchronized(arenaLock) {
		val a = arena ?: return@synchronized false
		outRad2[0] = a.armCh2MRad[0]
		outRad2[1] = a.armCh2MRad[1]
		outValid2[0] = a.armCh2MValid[0]
		outValid2[1] = a.armCh2MValid[1]
		outN2[0] = a.armCh2MN[0]
		outN2[1] = a.armCh2MN[1]
		outT2[0] = a.armCh2MT[0]
		outT2[1] = a.armCh2MT[1]
		true
	}

	internal fun forceRingSeqForTest(writeStart: Long, writeCommit: Long, validFloor: Long) {
		validFloorSeq.set(validFloor)
		writeStartSeq.set(writeStart)
		writeCommitSeq.set(writeCommit)
	}

	internal fun copyUNomForTest(edgeIdx: Int, out6: DoubleArray) {
		if (edgeIdx !in 0 until NUM_EDGES_TOTAL || out6.size < 6) return
		System.arraycopy(uNom, edgeIdx * 6, out6, 0, 6)
	}

	internal fun getAppliedArmStateForTest(outDeg2: DoubleArray): Int {
		val flags = appliedArmStateFlags
		val pair = appliedArmPair
		if (outDeg2.size >= 2) {
			outDeg2[0] = heldArmYaw(pair, 0)
			outDeg2[1] = heldArmYaw(pair, 1)
		}
		return flags
	}

	internal fun prepareArenaForTest(useAppliedArmState: Boolean = true): Arena {
		ensureBuffersAllocated()
		val a = arena!!
		curSolveEpoch = solveEpoch.get()
		curSolveStartSeq = 0L
		curSolvePaced = false
		if (useAppliedArmState) {
			val flags = appliedArmStateFlags
			val pair = appliedArmPair
			a.snapArmStateFlags = flags
			a.snapHeldArmPair = pair
		} else {
			a.snapArmStateFlags = 0
			a.snapHeldArmPair = 0L
		}
		return a
	}

	internal fun setLiveResultForTest(valid: Boolean, rc: Int, armSlot: Int, obsState: Int, armMask: Int, psiDeg: Double) {
		val dst = publishSlots[0]
		dst.clear()
		dst.valid = valid
		dst.rc = rc
		if (armSlot in 0 until NUM_IMUS) {
			dst.obsState[armSlot] = obsState
			dst.psiBgDeg[armSlot] = psiDeg
		}
		dst.armCtrlActiveMask = armMask
		liveResult = dst
	}

	companion object {
		const val NUM_IMUS = IkDefaults.NUM_IMUS
		const val NUM_EDGES_TOTAL = IkDefaults.TOTAL_EDGE_SLOTS
		const val MOUNT_SLOTS = 7
		const val EDGE_HIP_CHEST_DIRECT = IkDefaults.EDGE_HIP_CHEST_DIRECT
		const val CAL_PRIOR_HIST_CAP = 8
		internal const val CAL_WINDOW_MAX_S = 60.0

		const val OBS_UNOBSERVABLE = 0
		const val OBS_BRIDGED = 1
		const val OBS_OBSERVED = 2

		const val MAX_ARENA_BYTES: Long = 6_815_744L // 6.50 MiB hard ceiling
		const val RING_CAP = 16_384
		const val RING_MASK: Long = (RING_CAP - 1).toLong()
		const val GUARD_SLOTS = 64L
		const val MAX_WIN = 15_000
		const val MAX_CACHE = 7_500
		const val MAX_GRID = 610
		const val MAX_PAD = 128
		const val MAX_SEGS = 8
		const val RESET_RING_CAP = 32
		const val HUBER_CAP = 256
		const val SORT_BUF_CAP = 256
		const val ARM_HMM_K = 180
		const val ARM_HMM_MAX_BINS = 46
		const val AA_CHANNELS = 70

		const val DEG_TO_RAD = IkDefaults.DEG_TO_RAD
		const val RAD_TO_DEG = IkDefaults.RAD_TO_DEG
		const val Z_BUTTER = 0.7071067811865476
		const val INV_I16 = 1.0 / 32767.0
		internal val SQRT_4P5 = sqrt(4.5)
		internal val COS_20_DEG = cos(20.0 * DEG_TO_RAD)
		internal val COS_25_DEG = cos(25.0 * DEG_TO_RAD)
		internal val COS_40_DEG = cos(40.0 * DEG_TO_RAD)
		internal val COS_82_DEG = cos(82.0 * DEG_TO_RAD)

		// Reference v3.1 circular-HMM VR controller arm solver constants & static precomputed tables
		internal const val HAND_FREEZE_STREAK_STATIC = 25 // 0.50 s @ 50 Hz
		internal const val HAND_FREEZE_STREAK_MOVING = 10 // 0.20 s @ 50 Hz while UA or HMD moves
		internal const val ARM_MIN_CLEAN_SUBSEG = 25 // 0.50 s @ 50 Hz
		internal const val ARM_PACK_STRIDE = 12
		internal const val ARM_HMM_DT_BIN_S = 8.0
		internal const val ARM_HMM_TILT_MIN_DEG = 22.0
		internal const val ARM_HMM_D_SPAN_MIN_M = 0.08
		internal const val ARM_HMM_D_REACH_MARGIN_M = 0.03
		internal const val ARM_HMM_CAUCHY_DELTA_M = 0.055
		internal const val ARM_HMM_SIGMA_GEOM_M = 0.040
		internal const val ARM_HMM_TAU_CORR_S = 8.0
		internal const val ARM_HMM_Q_DEG_RT_S = 0.30
		internal const val ARM_HMM_RST_CONT_SIG_DEG = 0.50
		internal const val ARM_HMM_RST_P_SLIP = 0.005
		internal const val ARM_HMM_RST_SLIP_SIG_DEG = 45.0
		internal const val ARM_HMM_RST_PRIOR_SIG_DEG = 35.0
		internal const val ARM_HMM_GRIP_CTRL_M = 0.095
		internal const val ARM_HMM_GRIP_CTRL_SIG_M = 0.025
		internal const val ARM_HMM_GRIP_HAND_M = 0.015
		internal const val ARM_HMM_GRIP_HAND_SIG_M = 0.025
		internal const val ARM_HMM_MAX_HAND_SPD_MS = 4.5
		internal const val ARM_HMM_SIG_MIN_DEG = 2.5
		internal const val ARM_HMM_SIG_MAX_DEG = 45.0
		internal const val ARM_HMM_PUB_SIG_FLOOR_DEG = 3.5
		internal const val ARM_HMM_UNIF_SLIP = 1e-4
		internal const val ARM_HMM_LOC_HALF_CELLS = 15 // +-30 deg @ 2.0 deg/cell
		internal const val ARM_HMM_FAR_CELLS = 22 // > 45 deg @ 2.0 deg/cell (23 * 2 = 46 deg)
		internal const val ARM_HMM_G8_SLOC_MIN = 0.85
		internal const val ARM_HMM_G8_SIG_MAX_DEG = 10.0
		internal const val ARM_HMM_G8_MFAR_MIN_NATS = 3.0

		// Meter-space bent-elbow Channel 2 arm yaw likelihood constants (exact SHARK @ c271c26 parity)
		internal const val ARM_CH2_SIGMA_PLANE_M = 0.08
		internal const val ARM_CH2_BETA_EXT_RAD = 15.0 * DEG_TO_RAD
		internal const val ARM_CH2_PHI0_RAD = 115.0 * DEG_TO_RAD
		internal const val ARM_CH2_PHI_MIN_RAD = 45.0 * DEG_TO_RAD
		internal const val ARM_CH2_PHI_FULL_RAD = 90.0 * DEG_TO_RAD
		internal const val ARM_CH2_TILT_FULL_DEG = 22.0
		internal const val ARM_CH2_TILT_MAX_DEG = 45.0
		internal const val ARM_CH2_M_CLAMP_RAD = 35.0 * DEG_TO_RAD
		internal const val ARM_CH2_MIN_STD_M = 0.015
		internal const val ARM_CH2_SIG_CAL_MAX_DEG = 8.0
		internal const val ARM_CH2_NEAR_C1_S = 60.0
		internal const val ARM_CH2_PHI_CAL_MIN_RAD = 55.0 * DEG_TO_RAD
		internal const val ARM_CH2_TILT_CAL_MAX_DEG = 45.0
		internal const val ARM_CH1_SCHUR_GUARD_MAX = 0.25
		internal const val ARM_CH1_SCHUR_GUARD_DPSI_DEG = 10.0

		// Exact (M+1)x(M+1) block-Schur mirage guard and non-collinear Ch1-only G8_NC publish thresholds
		internal const val ARM_CH1_MIRAGE_SCH_G_MIN = 0.45
		internal const val ARM_CH1_MIRAGE_SCH_BLK_MAX = 0.095
		internal const val ARM_G8_NC_SIG_MAX_DEG = 13.0
		internal const val ARM_G8_NC_SCH_G_MIN = 0.45
		internal const val ARM_G8_NC_SCH_BLK_MIN = 0.095
		internal const val ARM_G8_NC_SLOC_MIN = 0.92
		internal const val ARM_G8_NC_MFAR_MIN_NATS = 3.5
		internal const val ARM_G8_NC_AB_MIN = 4
		internal const val ARM_G8_NC_MED_RES_MAX_M = 0.025
		internal const val APPLIED_ARM_STATE_VALID = 1 shl 2

		internal fun resolveArmCh2Enabled(): Boolean {
			val raw = System.getProperty("shark.arm.ch2") ?: System.getenv("SHARK_ARM_CH2") ?: return true
			val v = raw.trim().lowercase()
			return v != "0" && v != "false" && v != "no" && v != "off"
		}

		internal val ARM_HMM_PHI = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_COS = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_SIN = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_LP_RST = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_K7_STEP = DoubleArray(7)

		init {
			val dphi = 2.0 * PI / ARM_HMM_K
			val sigRst = ARM_HMM_RST_PRIOR_SIG_DEG * DEG_TO_RAD
			var maxLpRst = -1e30
			for (k in 0 until ARM_HMM_K) {
				val phi = -PI + k * dphi
				ARM_HMM_PHI[k] = phi
				ARM_HMM_COS[k] = cos(phi)
				ARM_HMM_SIN[k] = sin(phi)
				val lp = -0.5 * (phi / sigRst) * (phi / sigRst)
				ARM_HMM_LP_RST[k] = lp
				if (lp > maxLpRst) maxLpRst = lp
			}
			var sumRst = 0.0
			for (k in 0 until ARM_HMM_K) sumRst += exp(ARM_HMM_LP_RST[k] - maxLpRst)
			val lseRst = maxLpRst + ln(max(sumRst, 1e-300))
			for (k in 0 until ARM_HMM_K) ARM_HMM_LP_RST[k] -= lseRst

			val sigStep = max(ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD * sqrt(ARM_HMM_DT_BIN_S), 0.25 * dphi)
			val inv2s2 = 0.5 / (sigStep * sigStep)
			var sumK = 0.0
			for (d in -3..3) {
				val x = d * dphi
				val w = exp(-(x * x) * inv2s2)
				ARM_HMM_K7_STEP[d + 3] = w
				sumK += w
			}
			val invK = 1.0 / max(sumK, 1e-300)
			for (i in 0 until 7) ARM_HMM_K7_STEP[i] *= invK
		}

		const val MAX_AGE_MS = 50.0
		internal const val HMD_FROZEN_MIN_S = 0.060
		const val GAP_RESET_S = 0.15
		const val PUSH_INTERVAL_NS = 19_800_000L // ~50.0 Hz decimated SPSC push
		const val DISCONT_PAD_FRAMES = 18 // +-0.35 s at 50 Hz
		const val WINDOW_S = 300.0
		const val STRIDE_S = 15.0
		internal val STAND_Y_TAU_S = -30.0 / ln(0.7)
		internal val ARM_CH2_M_TAU_S = -30.0 / ln(0.75)
		const val LAG_NOMINAL_S = 15.0
		const val DEFAULT_REPLAY_LATENCY_S = 0.5
		const val SVF4_FC_HZ = 4.2
		const val GRID_STEP_S = 0.5
		const val WIN_HALF_S = 2.0
		const val OVERLAP_DIV = 8.0
		const val MIN_EDGE_INFO_BG = 35.0
		const val STRAP_LAM = 20.0
		const val STRAP_WARM_LAM = 150.0
		const val STRAP_N_IRLS = 4
		internal const val CH_LEV_ERR_HMD_M = 0.030
		internal const val CH_LEV_ERR_CHEST_M = 0.030
		internal const val CH_VNECK_FLOOR_MS = 0.030
		internal const val CH_OBS_MIN_EQUIV = 5.0
		internal const val CH_COM_RHO_HALF = 0.15
		internal const val CH_COM_SOLO_MAX_RHO = 0.18
		internal const val CH_SIG_ROT_REF_DEG = 5.0
		internal const val CH_RHO_REF = 0.20
		internal const val CH_TRANS_ETA_V_MS = 0.100
		internal const val CH_GAZE_COUPLE_GAIN = 2.0
		internal const val CH_SIG_TRANS_REF_DEG = 4.0
		const val STRAP_PRIOR_TAU_S = 1800.0 // Wave 4B M3: 30-min finite-horizon gPrior decay
		const val M4A_EDGE_COUNT = 6 // E0..E5 only (E6/E7 arms & E8 excluded from M4a re-anchor)
		internal const val M4A_EDGE_MASK = 0x3F
		const val M4A_MIN_EIG_WIN = 25.0
		const val M4A_MIN_MEAN_KFROB = 1.2
		const val M4A_MAX_REL_RMS = 0.35
		const val M4A_MAX_REL_RMS_E0 = 0.55
		const val M4A_BOUNCE_RMS_TORSO_MAX = 0.60
		const val M4A_BOUNCE_RMS_LEG_MAX = 1.35
		const val M4A_BOUNCE_RATIO_MAX = 0.95
		const val M4A_MIN_WINDOW_DUR_S = 239.0
		internal const val M4A_FALLBACK_LAM = 2.0
		internal const val BOUNCE_BP_LO_HZ = 5.0
		internal const val BOUNCE_BP_HI_HZ = 14.0
		const val GREEN_MIN_EIG_BG = 12.0

		// 12 Hz 2nd-order Butterworth AA LPF precomputed constants
		internal const val AA_FC_HZ = 12.0
		internal const val AA_WN = 2.0 * PI * AA_FC_HZ
		internal const val AA_SIG = Z_BUTTER * AA_WN
		internal val AA_WD = AA_WN * sqrt(1.0 - Z_BUTTER * Z_BUTTER)
		internal val AA_INV_WD = 1.0 / AA_WD
		internal val AA_SIG_OVER_WD = AA_SIG / AA_WD
		internal val AA_NEG_WN2_OVER_WD = -AA_SIG * AA_SIG / AA_WD - AA_WD

		// S^1 Markov process noise & Reference v3 Fix A robust continuity constants
		internal const val Q_ACT_VAR = (0.70 * DEG_TO_RAD) * (0.70 * DEG_TO_RAD)
		internal const val Q_DEAD_VAR = (1.50 * DEG_TO_RAD) * (1.50 * DEG_TO_RAD)
		internal const val YAW_CONT_SIGMA_RAD = 0.25 * DEG_TO_RAD
		internal const val YAW_CONT_CAUCHY_RAD = 3.0 * DEG_TO_RAD
		internal const val YAW_CONT_SLIP_RAD = 35.0 * DEG_TO_RAD
		internal const val YAW_CONT_P_SLIP = 0.04
		internal const val YAW_CONT_CONF_INFO_RAD2 = 1.0 / ((10.0 * DEG_TO_RAD) * (10.0 * DEG_TO_RAD))

		// Wave 4A F4_G45_acc24_halfLR per-arm streaming d_eff accumulation & 0.5x L+R pooling constants
		internal const val ARM_DEFF_GRID_MAX = 25 // <=21 1-cm grid points + slot 24 dLo tag
		internal const val ARM_DEFF_ACC_W_MAX = 24.0
		internal const val ARM_DEFF_ACC_DECAY = 0.98
		internal val ARM_DEFF_ACC_TAU_S = -30.0 / ln(ARM_DEFF_ACC_DECAY)
		internal const val ARM_DEFF_DIV_GUARD_M = 0.055
		internal const val ARM_DEFF_DIV_GUARD_MIN_WIN_W = 6.0
		internal const val ARM_DEFF_LR_GATE_M = 0.035
		internal const val ARM_DEFF_LR_MIN_G45_BINS = 4
		internal const val ARM_DEFF_LR_WEIGHT = 0.5
		internal const val ARM_DEFF_META_STRIDE = 11
		internal const val ADM_NOK = 0
		internal const val ADM_NBINS = 1
		internal const val ADM_HOTPLUG = 2
		internal const val ADM_CLEAN_G45_BINS = 3
		internal const val ADM_WIN_W = 4
		internal const val ADM_EXIT_W = 5
		internal const val ADM_COMB_W = 6
		internal const val ADM_SINGLE_D = 7
		internal const val ADM_CLEAN_OK = 8
		internal const val ADM_ACC_CLEARED = 9
		internal const val ADM_ORIG_D = 10

		const val DEFAULT_HEAD_SHIFT = 0.08
		const val DEFAULT_NECK_LENGTH = 0.145
		internal val DEFAULT_CHEST_HEAD_U = doubleArrayOf(0.0, 0.30, 0.0)
		internal val WIDE_RESET_PRIOR_SIGMA_DEG = doubleArrayOf(6.0, 6.0, 6.0, 15.0, 15.0, 15.0, 15.0, 20.0, 20.0)

		internal val EDGE_PARENT = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2, 0)
		internal val EDGE_CHILD = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 2)
		internal val GROUP1_EDGES = intArrayOf(0, 2, 3, 8)
		internal val GROUP2_CHEST_PARENT_EDGES = intArrayOf(6, 7)
		internal val LEG_EDGES = intArrayOf(4, 5)
		internal val TORSO_CHECK_EDGES = intArrayOf(0, 1, 8)

		// Ring flag bits (bits 0..8 = IMU fresh mask)
		internal const val RFLAG_NAT_OK = 1 shl 9
		internal const val RFLAG_LHAND_OK = 1 shl 10
		internal const val RFLAG_RHAND_OK = 1 shl 11
		internal const val RFLAG_BAD_BASE = 1 shl 12
		internal const val RFLAG_DISCONT = 1 shl 13
		internal const val RFLAG_PAUSE = 1 shl 14
		internal const val RFLAG_MODE_6T = 1 shl 15
		internal const val RFLAG_HAS_L_ARM = 1 shl 16
		internal const val RFLAG_HAS_R_ARM = 1 shl 17
		internal const val RFLAG_LHAND_FROZEN = 1 shl 18
		internal const val RFLAG_RHAND_FROZEN = 1 shl 19

		// Per-window segment flag bits
		internal const val SFLAG_BAD_GLOBAL = 1 shl 0
		internal const val SFLAG_ALL_VALID = 1 shl 1
		internal const val SFLAG_UPRIGHT_ACT = 1 shl 2
		internal const val SFLAG_SIT = 1 shl 3
		internal const val SFLAG_KNEEL = 1 shl 4
		internal const val SFLAG_LIE = 1 shl 5
		internal const val SFLAG_EXIT_SLICE = 1 shl 6
		internal const val SFLAG_STRICT_UP = 1 shl 7

		// Compact grid array strides & offsets (gridTG stored separately so Mounting cannot clobber timestamps)
		internal const val GRID_OBS_STRIDE = 30
		internal const val GOBS_DNET = 0
		internal const val GOBS_INFE = 9
		internal const val GOBS_RE = 18
		internal const val GOBS_DCH = 27
		internal const val GOBS_INFCH = 28
		internal const val GOBS_RCH = 29

		// Dead gridObs (18,300 doubles) reuse layout inside Step 10 circular-HMM arm solver (17,832 used)
		internal const val HMM_LL_OFF = 0
		internal const val HMM_ALPHA_OFF = ARM_HMM_MAX_BINS * ARM_HMM_K // 8,280
		internal const val HMM_BETA_CUR_OFF = 2 * ARM_HMM_MAX_BINS * ARM_HMM_K // 16,560
		internal const val HMM_BETA_NEXT_OFF = HMM_BETA_CUR_OFF + ARM_HMM_K // 16,740
		internal const val HMM_WORK_A_OFF = HMM_BETA_NEXT_OFF + ARM_HMM_K // 16,920
		internal const val HMM_WORK_B_OFF = HMM_WORK_A_OFF + ARM_HMM_K // 17,100
		internal const val HMM_BIN_META_OFF = HMM_WORK_B_OFF + ARM_HMM_K // 17,280
		internal const val HMM_BIN_META_STRIDE = 12
		internal const val BM_TSESS = 0
		internal const val BM_TREL = 1
		internal const val BM_WEFF = 2
		internal const val BM_SEG = 3
		internal const val BM_Q0 = 4
		internal const val BM_Q1 = 5
		internal const val BM_MED_RES = 6
		internal const val BM_MAD_RES = 7
		internal const val BM_THSM = 8
		internal const val BM_SIGLOC = 9
		internal const val BM_SLOC = 10
		internal const val BM_MFAR = 11

		// Dead gridLocW (6,100 doubles) reuse layout inside Step 10 circular-HMM arm solver (~1,498 used)
		internal const val LOCW_ARM_PRIOR_SNAP = 0
		internal const val LOCW_ARM_PRIOR_CAND = 2 * ARM_HMM_K // 360
		internal const val LOCW_DEFF_SCORES = 4 * ARM_HMM_K // 720
		internal const val LOCW_KERN_WORK = LOCW_DEFF_SCORES + 64 // 784
		internal const val LOCW_SEG_OK_START = LOCW_KERN_WORK + ARM_HMM_K // 964
		internal const val LOCW_SEG_OK_END = LOCW_SEG_OK_START + MAX_SEGS // 972
		internal const val LOCW_BIN_SWAP = LOCW_SEG_OK_END + MAX_SEGS // 980
		internal const val LOCW_BIN_HAS_RES = LOCW_BIN_SWAP + ARM_HMM_MAX_BINS // 1,026
		internal const val LOCW_ARM_SNAP_META = LOCW_BIN_HAS_RES + ARM_HMM_MAX_BINS // 1,072 (8 doubles)
		internal const val LOCW_BIN_MED_ABS = LOCW_ARM_SNAP_META + 8 // 1,080 (46 doubles)
		internal const val LOCW_BIN_G45_OK = LOCW_BIN_MED_ABS + ARM_HMM_MAX_BINS // 1,126 (46 doubles)
		internal const val LOCW_ARM_ACC_SNAP_LOSS = LOCW_BIN_G45_OK + ARM_HMM_MAX_BINS // 1,172 (50 doubles)
		internal const val LOCW_ARM_ACC_SNAP_W = LOCW_ARM_ACC_SNAP_LOSS + 2 * ARM_DEFF_GRID_MAX // 1,222 (2 doubles)
		internal const val LOCW_ARM_WIN_CURVE = LOCW_ARM_ACC_SNAP_W + 2 // 1,224 (50 doubles)
		internal const val LOCW_ARM_EXIT_CURVE = LOCW_ARM_WIN_CURVE + 2 * ARM_DEFF_GRID_MAX // 1,274 (50 doubles)
		internal const val LOCW_ARM_COMB_NUM = LOCW_ARM_EXIT_CURVE + 2 * ARM_DEFF_GRID_MAX // 1,324 (50 doubles)
		internal const val LOCW_ARM_ACC_CAND_LOSS = LOCW_ARM_COMB_NUM + 2 * ARM_DEFF_GRID_MAX // 1,374 (50 doubles)
		internal const val LOCW_ARM_ACC_CAND_W = LOCW_ARM_ACC_CAND_LOSS + 2 * ARM_DEFF_GRID_MAX // 1,424 (2 doubles)
		internal const val LOCW_ARM_ACC_CAND_ACT = LOCW_ARM_ACC_CAND_W + 2 // 1,426 (2 doubles)
		internal const val LOCW_ARM_DEFF_META = LOCW_ARM_ACC_CAND_ACT + 2 // 1,428 (22 doubles)
		internal const val LOCW_ARM_SEG_ACC = LOCW_ARM_DEFF_META + 2 * ARM_DEFF_META_STRIDE // 1,450 (25 doubles)
		internal const val LOCW_ARM_SUB_CURVE = LOCW_ARM_SEG_ACC + ARM_DEFF_GRID_MAX // 1,475 (25 doubles)
		internal const val LOCW_ARM_PACKED_SIDE = LOCW_ARM_SUB_CURVE + ARM_DEFF_GRID_MAX // 1,500 (1 double)
		internal const val LOCW_ARM_DEFF_BINS = LOCW_ARM_PACKED_SIDE + 1 // 1,501 (46 doubles)
		internal const val LOCW_ARM_CH1_WEFF = LOCW_ARM_DEFF_BINS + ARM_HMM_MAX_BINS // 1,547 (46 doubles)
		internal const val LOCW_ARM_CH2_PSI_C = LOCW_ARM_CH1_WEFF + ARM_HMM_MAX_BINS // 1,593 (46 doubles)
		internal const val LOCW_ARM_CH2_MSK_C = LOCW_ARM_CH2_PSI_C + ARM_HMM_MAX_BINS // 1,639 (46 doubles)
		internal const val LOCW_ARM_CH2_BIN_MEDS = LOCW_ARM_CH2_MSK_C + ARM_HMM_MAX_BINS // 1,685 (46 doubles)
		internal const val LOCW_ARM_CH2_SNAP_M_RAD = LOCW_ARM_CH2_BIN_MEDS + ARM_HMM_MAX_BINS // 1,731 (2 doubles)
		internal const val LOCW_ARM_CH2_SNAP_M_VALID = LOCW_ARM_CH2_SNAP_M_RAD + 2 // 1,733 (2 doubles)
		internal const val LOCW_ARM_CH2_SNAP_M_N = LOCW_ARM_CH2_SNAP_M_VALID + 2 // 1,735 (2 doubles)
		internal const val LOCW_ARM_CH2_SNAP_M_T = LOCW_ARM_CH2_SNAP_M_N + 2 // 1,737 (2 doubles)
		internal const val LOCW_ARM_CH2_USE_W = LOCW_ARM_CH2_SNAP_M_T + 2 // 1,739 (256 doubles; HUBER_CAP = 256)
		internal const val LOCW_ARM_CH2_USE_XT = LOCW_ARM_CH2_USE_W + HUBER_CAP // 1,993 (256 doubles)
		internal const val LOCW_ARM_CH2_CA = LOCW_ARM_CH2_USE_XT + HUBER_CAP // 2,249 (256 doubles)
		internal const val LOCW_ARM_CH2_CB = LOCW_ARM_CH2_CA + HUBER_CAP // 2,505 (256 doubles)
		internal const val LOCW_ARM_CH2_CC = LOCW_ARM_CH2_CB + HUBER_CAP // 2,761 (256 doubles)
		internal const val LOCW_ARM_CH2_ZA = LOCW_ARM_CH2_CC + HUBER_CAP // 3,017 (256 doubles)
		internal const val LOCW_ARM_CH2_ZB = LOCW_ARM_CH2_ZA + HUBER_CAP // 3,273 (256 doubles)
		internal const val LOCW_ARM_CH2_ZC = LOCW_ARM_CH2_ZB + HUBER_CAP // 3,529 (256 doubles; end 3,785 <= 6,100)
		internal const val LOCW_ARM_SNAP_LOGP_CH1 = LOCW_ARM_CH2_ZC + HUBER_CAP // 3,785 (360 doubles)
		internal const val LOCW_ARM_CAND_LOGP_CH1 = LOCW_ARM_SNAP_LOGP_CH1 + 2 * ARM_HMM_K // 4,145 (360 doubles)
		internal const val LOCW_ARM_SNAP_META_CH1 = LOCW_ARM_CAND_LOGP_CH1 + 2 * ARM_HMM_K // 4,505 (6 doubles; end 4,511 <= 6,100)

		internal const val GRID_LOCW_STRIDE = 10
		internal const val GRID_LF_STRIDE = 45
		internal const val GRID_VEC64_STRIDE = 36
		internal const val GV_THLOC = 0
		internal const val GV_MUF = 9
		internal const val GV_THSM = 18
		internal const val GV_QDIAG = 27
		internal const val GRID_DIAG32_STRIDE = 58
		internal const val GD_MUFP = 0
		internal const val GD_MUBP = 9
		internal const val GD_PFD = 18
		internal const val GD_PBD = 27
		internal const val GD_SIGSM = 27 // shares slot with PBD after slip pass finishes!
		internal const val GD_LFPD = 36
		internal const val GD_LBPD = 45
		internal const val GD_UP_F = 54
		internal const val GD_SIT_F = 55
		internal const val GD_KNEEL_F = 56
		internal const val GD_LIE_F = 57
		internal const val GRID_BYTE_STRIDE = 20
		internal const val GB_WIN_ACT = 0
		internal const val GB_OBSLOC = 1
		internal const val GB_OBSST = 10
		internal const val GB_HIP_OK = 19

		// Buffer-reuse offsets inside trkBufA / trkBufB (90,000 floats each)
		internal const val COM_ACH_OFF = 22_500
		internal const val COM_WHMD_OFF = 45_000
		internal const val COM_SPARE_OFF = 52_500
		internal const val COM_VNECK_OFF = 67_500
		internal const val COM_WCH_OFF = 75_000
		internal const val COM_GAZE_OFF = 82_500
		internal const val ARM_CH_COL1_OFF = 22_500
		internal const val ARM_PHF_OFF = 45_000
		internal const val ARM_UARM_OFF = 67_500
		internal const val MNT_HY_OFF = 45_000
		internal const val MNT_SPD_OFF = 60_000
		internal const val MNT_WDIR_OFF = 75_000
		internal const val MNT_HRAT_OFF = 15_000
		internal const val MNT_BOUTC_OFF = 30_000
		internal const val MNT_BOUTZ0_OFF = 45_000
		internal const val MNT_BOUTZ1_OFF = 60_000
		internal const val MNT_DISTUP_OFF = 75_000

		/** Packed upper-triangle index `(r, c)` (`0 <= r <= c < 9`) in `gridLf`. */
		@JvmStatic
		fun sym9Index(r: Int, c: Int): Int {
			val rr = min(r, c)
			val cc = max(r, c)
			return rr * NUM_IMUS - (rr * (rr - 1)) / 2 + (cc - rr)
		}

		/**
		 * Zero-allocation 6x6 symmetric cyclic Jacobi eigensolver (`0 B` heap, ~2 us).
		 * Writes ascending eigenvalues to [outEigs6] and returns `max(0.0, minEig)`.
		 */
		@JvmStatic
		fun cyclicJacobi6x6Eigenvalues(
			a6x6: DoubleArray,
			aOff: Int,
			outEigs6: DoubleArray,
			workA36: DoubleArray,
		): Double {
			var diagScale = 0.0
			for (r in 0 until 6) {
				val rOff = r * 6
				for (c in r until 6) {
					val v = 0.5 * (a6x6[aOff + rOff + c] + a6x6[aOff + c * 6 + r])
					if (!v.isFinite()) {
						outEigs6.fill(0.0, 0, 6)
						return 0.0
					}
					workA36[rOff + c] = v
					workA36[c * 6 + r] = v
				}
				diagScale = max(diagScale, abs(workA36[rOff + r]))
			}
			val eps = max(1e-14, 1e-12 * diagScale)
			for (sweep in 0 until 15) {
				var maxOff = 0.0
				for (p in 0 until 5) {
					for (q in (p + 1) until 6) {
						val apq = workA36[p * 6 + q]
						val absApq = abs(apq)
						if (absApq > maxOff) maxOff = absApq
						if (absApq <= eps) continue
						val app = workA36[p * 6 + p]
						val aqq = workA36[q * 6 + q]
						val tau = (aqq - app) / (2.0 * apq)
						val t = if (tau >= 0.0) 1.0 / (tau + hypot(1.0, tau)) else -1.0 / (-tau + hypot(1.0, tau))
						val c = 1.0 / hypot(1.0, t)
						val s = t * c
						workA36[p * 6 + p] = app - t * apq
						workA36[q * 6 + q] = aqq + t * apq
						workA36[p * 6 + q] = 0.0
						workA36[q * 6 + p] = 0.0
						for (r in 0 until 6) {
							if (r == p || r == q) continue
							val arp = workA36[r * 6 + p]
							val arq = workA36[r * 6 + q]
							val nrp = c * arp - s * arq
							val nrq = s * arp + c * arq
							workA36[r * 6 + p] = nrp
							workA36[p * 6 + r] = nrp
							workA36[r * 6 + q] = nrq
							workA36[q * 6 + r] = nrq
						}
					}
				}
				if (maxOff <= eps) break
			}
			for (i in 0 until 6) outEigs6[i] = workA36[i * 6 + i]
			IkMath.sortInPlace(outEigs6, 6)
			return max(0.0, outEigs6[0])
		}

		/**
		 * Exact zero-allocation symmetric SPD Woodbury information prediction for diagonal `Q >= 0`:
		 * `L_pred = L_post @ inv(I + Q @ L_post) = L_post - Y^T Y`, where `M = I + D L_post D = L_m L_m^T`,
		 * `D = diag(sqrt(qDiag))`, and `L_m Y = D L_post`. Works cleanly even if `q_k == 0`.
		 */
		@JvmStatic
		fun woodburyInfoPredict9x9(
			lPost81: DoubleArray,
			qDiag9: DoubleArray,
			outLPred81: DoubleArray,
			workM81: DoubleArray,
			workLm81: DoubleArray,
			workY81: DoubleArray,
		) {
			var maxL = 0.0
			for (i in 0 until 81) {
				val v = abs(lPost81[i])
				if (v > maxL) maxL = v
			}
			if (maxL < 1e-12) {
				outLPred81.fill(0.0, 0, 81)
				return
			}
			// Build symmetric SPD M = I + D * L_post * D and B = D * L_post (stored in workY81)
			for (i in 0 until 9) {
				val di = sqrt(max(0.0, qDiag9[i]))
				val iOff = i * 9
				for (j in 0 until 9) {
					val dj = sqrt(max(0.0, qDiag9[j]))
					val lij = 0.5 * (lPost81[iOff + j] + lPost81[j * 9 + i])
					workY81[iOff + j] = di * lij
					workM81[iOff + j] = (if (i == j) 1.0 else 0.0) + di * lij * dj
				}
			}
			// Factor M = L_m L_m^T (guaranteed SPD with eigenvalues >= 1.0)
			workLm81.fill(0.0, 0, 81)
			for (i in 0 until 9) {
				val iOff = i * 9
				var diagSum = 0.0
				for (k in 0 until i) {
					val lik = workLm81[iOff + k]
					diagSum += lik * lik
				}
				val d = max(1e-12, workM81[iOff + i] - diagSum)
				val lii = sqrt(d)
				workLm81[iOff + i] = lii
				val invL = 1.0 / lii
				for (j in (i + 1) until 9) {
					val jOff = j * 9
					var s = 0.0
					for (k in 0 until i) s += workLm81[jOff + k] * workLm81[iOff + k]
					workLm81[jOff + i] = (0.5 * (workM81[jOff + i] + workM81[iOff + j]) - s) * invL
				}
			}
			// Forward-substitute L_m * Y = B in-place over each of the 9 columns of workY81
			for (col in 0 until 9) {
				for (i in 0 until 9) {
					val iOff = i * 9
					var s = workY81[iOff + col]
					for (k in 0 until i) s -= workLm81[iOff + k] * workY81[k * 9 + col]
					workY81[iOff + col] = s / workLm81[iOff + i]
				}
			}
			// L_pred = L_post - Y^T * Y (guaranteed symmetric)
			for (i in 0 until 9) {
				val iOff = i * 9
				for (j in i until 9) {
					var dot = 0.0
					for (k in 0 until 9) dot += workY81[k * 9 + i] * workY81[k * 9 + j]
					val v = 0.5 * (lPost81[iOff + j] + lPost81[j * 9 + i]) - dot
					outLPred81[iOff + j] = v
					outLPred81[j * 9 + i] = v
				}
			}
		}

		/** Zero-allocation Huber-IRLS 2D yaw alignment writing `[thetaRad, info25Hz, r2Pearson]` to [out3]. */
		@JvmStatic
		fun huber2dYawAlign3Out(
			tx: DoubleArray,
			tz: DoubleArray,
			sx: DoubleArray,
			sz: DoubleArray,
			count: Int,
			actIdx: IntArray,
			w: DoubleArray,
			deltaHub: Double,
			nIter: Int,
			magThresh: Double,
			fsScale: Double,
			out3: DoubleArray,
		) {
			val magSq = magThresh * magThresh
			var nAct = 0
			for (i in 0 until count) {
				val txi = tx[i]
				val tzi = tz[i]
				val sxi = sx[i]
				val szi = sz[i]
				if (!txi.isFinite() || !tzi.isFinite() || !sxi.isFinite() || !szi.isFinite()) continue
				if (txi * txi + tzi * tzi + sxi * sxi + szi * szi > magSq) actIdx[nAct++] = i
			}
			if (nAct < 8) {
				out3[0] = 0.0
				out3[1] = 0.0
				out3[2] = 0.0
				return
			}
			for (k in 0 until nAct) w[k] = 1.0
			var th = 0.0
			for (it in 0 until nIter) {
				var dot = 0.0
				var crs = 0.0
				for (k in 0 until nAct) {
					val i = actIdx[k]
					val wk = w[k]
					dot += wk * (tx[i] * sx[i] + tz[i] * sz[i])
					crs += wk * (sz[i] * tx[i] - sx[i] * tz[i])
				}
				if (dot * dot + crs * crs < 1e-18) {
					th = 0.0
					break
				}
				th = atan2(crs, dot)
				val c = cos(th)
				val s = sin(th)
				for (k in 0 until nAct) {
					val i = actIdx[k]
					val rx = (c * sx[i] + s * sz[i]) - tx[i]
					val rz = (-s * sx[i] + c * sz[i]) - tz[i]
					w[k] = 1.0 / max(deltaHub, hypot(rx, rz))
				}
			}
			val c = cos(th)
			val s = sin(th)
			var info = 0.0
			var num = 0.0
			var sT = 0.0
			var sR = 0.0
			for (k in 0 until nAct) {
				val i = actIdx[k]
				val rx = c * sx[i] + s * sz[i]
				val rz = -s * sx[i] + c * sz[i]
				val d = tx[i] * rx + tz[i] * rz
				info += w[k] * d
				num += d
				sT += tx[i] * tx[i] + tz[i] * tz[i]
				sR += rx * rx + rz * rz
			}
			out3[0] = IkMath.wrapRad(th)
			out3[1] = max(0.0, info / max(fsScale, 1e-6))
			out3[2] = num / (sqrt(sT * sR) + 1e-12)
		}

		/** Frobenius vertical yaw extraction with `s*s + c*c < 1e-12 -> 0.0` singularity guard. */
		@JvmStatic
		fun verticalYawRadFromMat3(r: DoubleArray, off: Int = 0): Double = IkMath.verticalYawRadFromMat3(r, off)

		/** HMD yaw extraction matching `OnlineMountingEstimator.hmdYawRadFromMat3` (`-r[5] > 0` zenith guard). */
		@JvmStatic
		fun hmdYawRadFromMat3(r: DoubleArray, off: Int = 0): Double = IkMath.hmdYawRadFromMat3(r, off)

		internal fun isFiniteQuat4(q: DoubleArray, off: Int): Boolean = IkMath.isFiniteNonZeroQuat4(q, off, 1e-24)

		internal fun normalizeQuat4Into(src: DoubleArray, sOff: Int, dst: DoubleArray, dOff: Int) {
			val x = src[sOff]
			val y = src[sOff + 1]
			val z = src[sOff + 2]
			val w = src[sOff + 3]
			val n = sqrt(x * x + y * y + z * z + w * w)
			if (n > 1e-12) {
				val inv = 1.0 / n
				dst[dOff] = x * inv
				dst[dOff + 1] = y * inv
				dst[dOff + 2] = z * inv
				dst[dOff + 3] = w * inv
			} else {
				dst[dOff] = 0.0
				dst[dOff + 1] = 0.0
				dst[dOff + 2] = 0.0
				dst[dOff + 3] = 1.0
			}
		}
	}
}

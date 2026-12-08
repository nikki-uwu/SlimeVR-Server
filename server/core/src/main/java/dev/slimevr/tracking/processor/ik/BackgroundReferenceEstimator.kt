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
	private val startBackgroundWorker: Boolean = true,
	private val pacerBudgetNs: Long = CooperativePacer.DEFAULT_BUDGET_NS,
	private val pacerParkNs: Long = CooperativePacer.DEFAULT_PARK_NS,
	private val pacerCheckStride: Int = CooperativePacer.DEFAULT_CHECK_STRIDE,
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
			check(LOCW_ARM_CH2_ZC + HUBER_CAP <= MAX_GRID * GRID_LOCW_STRIDE)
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

		// Reference v3.1 circular-HMM exiting priors, solve-local outputs & sort/slip scratch (~4.1 KB)
		val logPExitArm = DoubleArray(2 * ARM_HMM_K)
		val armPriorValid = BooleanArray(2)
		val armPriorRc = IntArray(2) { -1 }
		val armPriorTSec = DoubleArray(2)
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
		val armCandDeff = DoubleArray(2)
		val armOutDeff = FloatArray(2)
		val armOutSigmaDeg = FloatArray(2)
		var armOutActiveMask: Int = 0
		val sortBuf = DoubleArray(SORT_BUF_CAP)
		val slipCandIdx = IntArray(MAX_GRID)
		val slipUsed = BooleanArray(MAX_GRID)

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
					armCandDeff.size +
					sortBuf.size
				) *
				8L +
				(
					armPriorRc.size +
						armDeffAccLoss.size +
						armCandRc.size +
						armOutDeff.size +
						armOutSigmaDeg.size +
						slipCandIdx.size +
						1
					) *
				4L +
				armPriorValid.size +
				armCandValid.size +
				slipUsed.size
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

	private fun safeSolveStrideS(): Double {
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
	private var calibratedMountingMode: Boolean = false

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
	private val writeStartSeq = AtomicLong(0L)
	private val writeCommitSeq = AtomicLong(0L)
	private val validFloorSeq = AtomicLong(0L)
	private val solveEpoch = AtomicLong(0L)
	private val arenaLock = Any()

	@Volatile
	private var arena: Arena? = null

	// Reset & epoch state (pose-thread owned writes, volatile reads)
	@Volatile
	private var currentRc: Int = 0

	@Volatile
	private var currentMountEpoch: Int = 0

	@Volatile
	private var resetRingWriteIdx: Int = 0
	private var resetRingCount: Int = 0
	private var pendingRcJump: Boolean = false
	private var pendingYawDeltaHwCapture: Boolean = false
	private var pendingResetSlotIdx: Int = -1
	private var lastFreshValidMask: Int = 0
	private val lastFreshQ4 = DoubleArray(NUM_IMUS * 4)
	private val lastFreshAcc3 = DoubleArray(NUM_IMUS * 3)
	private val preResetQ4 = DoubleArray(NUM_IMUS * 4)
	private var preResetValidMask: Int = 0
	private val lastFreshHmdPos = DoubleArray(3)
	private val lastFreshHmdQ4 = DoubleArray(4)
	private var hasLastFreshHmd: Boolean = false
	private val prevRawHmdPos = DoubleArray(3)
	private val prevRawHmdQ4 = DoubleArray(4)
	private var hasPrevRawHmd: Boolean = false
	private var hmdFrozenAccumS: Double = 0.0

	@Volatile
	private var latestOpticalSlotMask: Int = 0
	private val handFreezeStreak = IntArray(2)
	private val prevRawHandPos = DoubleArray(6)
	private val hasPrevRawHand = BooleanArray(2)
	private val prevArmQ4ForFreeze = DoubleArray(8)
	private val hasPrevArmQ4ForFreeze = BooleanArray(2)
	private val prevHmdPosForFreeze = DoubleArray(3)
	private var hasPrevHmdPosForFreeze: Boolean = false
	private var prevHandPushNs: Long = 0L

	// Pose-thread timing & decimation state
	@Volatile
	private var firstTickNs: Long = 0L

	@Volatile
	private var prevTickNs: Long = 0L

	@Volatile
	private var lastIngestNs: Long = 0L
	private var pendingResetTimeSlotIdx: Int = -1
	private var pendingResetTimeRc: Int = -1
	private var lastPushNs: Long = 0L
	private var lastUnparkedRefNs: Long = -1L

	@Volatile
	private var workerAnchorNs: Long = 0L

	@Volatile
	private var lastSolveStartNs: Long = 0L
	private var aaNeedReset: Boolean = true
	private var lastAaDtC: Double = -1.0
	private var cachedCEe: Double = 0.0
	private var cachedCEv: Double = 0.0
	private var cachedCVe: Double = 0.0
	private var cachedCVv: Double = 0.0
	private var poolBadBase: Boolean = false
	private var poolDiscont: Boolean = false
	private var poolPause: Boolean = false
	private var lastTopology6T: Boolean = false
	private var lastHasLeftArm: Boolean = false
	private var lastHasRightArm: Boolean = false

	// Cached fallback controller resolution (<= 1 Hz so 200 Hz ingest allocates 0 B/tick)
	private var cachedLeftHand: Tracker? = null
	private var cachedRightHand: Tracker? = null
	private var lastCtrlResolveNs: Long = 0L
	private val ingQ4Scratch = DoubleArray(NUM_IMUS * 4)
	private val ingAccScratch = DoubleArray(NUM_IMUS * 3)
	private val ingFreshScratch = BooleanArray(NUM_IMUS)
	private val ingHandPosScratch = DoubleArray(6)
	private val ingHmdPosScratch = DoubleArray(3)
	private val ingHmdQ4Scratch = DoubleArray(4)
	private val ingXNow70 = DoubleArray(AA_CHANNELS)

	// Skeleton bone geometry & nominal strap priors (updated on skeleton bind)
	@Volatile private var headShiftM: Double = DEFAULT_HEAD_SHIFT

	@Volatile private var neckLengthM: Double = DEFAULT_NECK_LENGTH

	@Volatile private var boneHipLen: Double = 0.041122817

	@Volatile private var boneWaistLen: Double = 0.18464

	@Volatile private var boneLCh: Double = 0.39982

	@Volatile private var boneUpperLegLen: Double = 0.41781

	@Volatile private var boneLowerLegLen: Double = 0.50828

	@Volatile private var boneHipsWidth: Double = 0.26

	@Volatile private var boneShouldersWidth: Double = 0.35

	@Volatile private var boneShouldersDist: Double = 0.08

	@Volatile private var boneUpperArmLen: Double = 0.26

	@Volatile private var boneLowerArmLen: Double = 0.25

	@Volatile private var expectedBodyHeightM: Double = 1.65

	private val uNom = DoubleArray(NUM_EDGES_TOTAL * 6)
	private val uChNom = DoubleArray(3)

	// Persistent cross-window warm-start priors (guarded atomically by arenaLock)
	private var yawPriorValid: Boolean = false
	private var yawPriorRc: Int = -1
	private var yawPriorTSec: Double = 0.0
	private val yawPriorMu = DoubleArray(NUM_IMUS)
	private val yawPriorL = DoubleArray(NUM_IMUS * NUM_IMUS)

	// Solve-local forward exiting yaw prior candidate (single-solve scratch, never mutated on pose thread)
	private var yawCandValid: Boolean = false
	private var yawCandRc: Int = -1
	private var yawCandSeg: Int = -1
	private var yawCandTSec: Double = -1e9
	private val yawCandMu = DoubleArray(NUM_IMUS)
	private val yawCandL = DoubleArray(NUM_IMUS * NUM_IMUS)

	private var strapPriorHasData: Boolean = false
	private val calPriorRc = IntArray(CAL_PRIOR_HIST_CAP) { -1 }
	private var calPriorWriteIdx: Int = 0
	private var calPriorLastSlot: Int = -1
	private val calPriorEdgeYaw = DoubleArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
	private val calPriorEdgeLocked = BooleanArray(CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
	private val mountPriorC = DoubleArray(MOUNT_SLOTS)
	private val mountPriorS = DoubleArray(MOUNT_SLOTS)
	private val mountPriorF = DoubleArray(MOUNT_SLOTS)
	private var lastExitedTSec: Double = -1e9
	private var lastSolveTSec: Double = -1e9
	private var causalStandHmdY: Double = 1.55
	private var causalStandCount: Int = 0

	// Wave 4B M3/M4a: frozen online strap anchors (guarded by arenaLock), pending re-anchor mask, and
	// solve-local EIV/bounce/residual quality accumulators (0 B Arena growth, 0 B/tick, 0 B/slice)
	private val frozenOnlineU = DoubleArray(NUM_EDGES_TOTAL * 6)
	private var frozenOnlineLockedMask: Int = 0
	private var hasFrozenOnlineU: Boolean = false
	private val snapFrozenOnlineU = DoubleArray(NUM_EDGES_TOTAL * 6)
	private var snapFrozenOnlineLockedMask: Int = 0
	private var snapHasFrozenOnlineU: Boolean = false
	private val pendingStrapPriorReanchorMask = AtomicInteger(0)
	private val winTrkBpSqSum = DoubleArray(NUM_IMUS)
	private val winTrkLoSqSum = DoubleArray(NUM_IMUS)
	private val winTrkKfrobSum = DoubleArray(NUM_IMUS)
	private val winTrkUpCnt = IntArray(NUM_IMUS)
	private val winTrkExitKfrobSum = DoubleArray(NUM_IMUS)
	private val winTrkExitUpCnt = IntArray(NUM_IMUS)
	private val winEdgeRelRmsNum = DoubleArray(NUM_EDGES_TOTAL)
	private val winEdgeRelRmsDen = DoubleArray(NUM_EDGES_TOTAL)
	private val winEdgeRelRmsCnt = IntArray(NUM_EDGES_TOTAL)
	private val winEdgeExitGateOk = BooleanArray(NUM_EDGES_TOTAL)
	private val winEdgeStrapClean = BooleanArray(NUM_EDGES_TOTAL)
	private val winEdgeUWin = DoubleArray(NUM_EDGES_TOTAL * 6)
	private var winEpochDurSec: Double = 0.0

	// Double-buffered publish slots + deterministic causal replay queue
	private val publishLock = Any()
	private val publishSlots = arrayOf(BackgroundReferenceResult(), BackgroundReferenceResult())
	private var nextPublishSlotIdx: Int = 1

	@Volatile
	private var liveResult: BackgroundReferenceResult = publishSlots[0]

	private val pendingReplayResult = BackgroundReferenceResult()

	@Volatile
	private var pendingReplayValid: Boolean = false
	private var pendingReplayPublishAtNs: Long = 0L
	private var pendingReplayEpoch: Long = 0L

	// Optional deterministic test hook invoked right before atomic arenaLock prior commit
	@Volatile
	internal var onBeforePriorCommitForTest: (() -> Unit)? = null

	// Worker thread & CooperativePacer state
	private val pacer = CooperativePacer(pacerBudgetNs, pacerParkNs, pacerCheckStride)
	private val workerRunning = AtomicBoolean(false)
	private val workerStopRequested = AtomicBoolean(false)
	private val workerSeenSchedGen = AtomicInteger(-1)

	@Volatile
	private var workerThread: Thread? = null

	@Volatile
	private var solveSeqCounter: Long = 0L

	@Volatile
	private var acquiredArmEpoch = -1L

	// One atomic pair across pose and solver threads. Float precision is finer than the arm pose inputs.
	@Volatile
	private var appliedArmPair = 0L

	@Volatile
	private var appliedArmStateFlags = 0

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

	private fun heldArmYaw(pair: Long, side: Int): Double = Float.fromBits(if (side == 0) (pair ushr 32).toInt() else pair.toInt()).toDouble()

	private val paceArmGuard = ::checkAbortActiveNow

	@Volatile
	private var solvesCompleted: Long = 0L

	@Volatile
	private var solvesSkippedIdle: Long = 0L

	@Volatile
	private var solvesAborted: Long = 0L

	@Volatile
	private var lastSolveCpuMs: Double = 0.0

	@Volatile
	private var lastSolveWallMs: Double = 0.0

	@Volatile
	private var lastDutyCycle: Double = 0.0

	@Volatile
	private var lastPubLagSec: Double = 0.0

	// Primitive diagnostic counters (0 B/slice; DiagSummary materialized only in getLastDiagSummary)
	@Volatile private var diagSegmentsSolved: Int = 0

	@Volatile private var diagYawChainsSmoothed: Int = 0

	@Volatile private var diagArmFixBActiveMask: Int = 0

	@Volatile private var diagSlipCount: Int = 0

	@Volatile private var diagBumpCount: Int = 0

	@Volatile private var diagExitingStrapFrames: Int = 0

	@Volatile private var diagAbortedByOverwrite: Boolean = false

	@Volatile private var diagAbortedByEpoch: Boolean = false

	init {
		resetNominalPriorsToDefault()
		for (k in 0 until NUM_IMUS) {
			lastFreshQ4[k * 4 + 3] = 1.0
			preResetQ4[k * 4 + 3] = 1.0
		}
		lastFreshHmdQ4[3] = 1.0
		prevRawHmdQ4[3] = 1.0
	}

	private fun resetNominalPriorsToDefault() {
		updateAnatColdNominalPriors()
		uChNom[0] = DEFAULT_CHEST_HEAD_U[0]
		uChNom[1] = DEFAULT_CHEST_HEAD_U[1]
		uChNom[2] = DEFAULT_CHEST_HEAD_U[2]
	}

	private fun updateAnatColdNominalPriors() {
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

	private fun invalidateLiveResults() {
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

	private fun clearHmdFreezeState() {
		hmdFrozenAccumS = 0.0
		hasPrevRawHmd = false
	}

	private fun clearHandFreezeState() {
		handFreezeStreak[0] = 0
		handFreezeStreak[1] = 0
		hasPrevRawHand[0] = false
		hasPrevRawHand[1] = false
		hasPrevArmQ4ForFreeze[0] = false
		hasPrevArmQ4ForFreeze[1] = false
		hasPrevHmdPosForFreeze = false
		prevHandPushNs = 0L
	}

	private fun clearPersistentPriorsLocked() {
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
		arena?.let { a ->
			a.gPrior.fill(0.0)
			a.rhsPrior.fill(0.0)
			a.logPExitArm.fill(0.0)
			a.armPriorValid.fill(false)
			a.armPriorRc.fill(-1)
			a.armPriorTSec.fill(0.0)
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

	private fun isEdgeActiveForTopology(
		e: Int,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	): Boolean = when (e) {
		0, 1 -> !mode6T
		6 -> hasLeftArm
		7 -> hasRightArm
		else -> true
	}

	private fun isSlotActiveForTopology(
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

	private fun findCalPriorSlot(rcArr: IntArray, targetRc: Int): Int {
		if (targetRc < 0) return -1
		for (i in 0 until CAL_PRIOR_HIST_CAP) {
			if (rcArr[i] == targetRc) return i
		}
		return -1
	}

	private fun putCalPriorInSnap(a: Arena, targetRc: Int, yaw9: DoubleArray, locked9: BooleanArray) {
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

	private fun clearInactiveEdgeBuffers(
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

	private fun currentSimTimeSec(): Double {
		val t0 = firstTickNs
		val tp = lastIngestNs
		return if (t0 != 0L && tp >= t0) (tp - t0) * 1e-9 else 0.0
	}

	private fun recordResetEvent(oldRc: Int, newRc: Int, type: ResetType, tSec: Double): Int {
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

	private fun liveTracker(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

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

		val hipLive = liveTracker(skeleton.hipTracker)
		val waistLive = liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val waist = if (hipLive != null) waistLive else null
		val chestLive = liveTracker(skeleton.chestTracker)
		val upperChestLive = liveTracker(skeleton.upperChestTracker)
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

	private fun trackerAgeMs(tracker: Tracker, nowNs: Long): Double {
		val ldt = tracker.lastDataTickNs
		return if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
	}

	private fun packSkeletonTracker(slot: Int, tracker: Tracker, nowNs: Long) {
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

	private fun mirrorSlotToAbsent(dstSlot: Int, srcSlot: Int) {
		ingFreshScratch[dstSlot] = true
		System.arraycopy(ingQ4Scratch, srcSlot * 4, ingQ4Scratch, dstSlot * 4, 4)
		System.arraycopy(ingAccScratch, srcSlot * 3, ingAccScratch, dstSlot * 3, 3)
	}

	private fun packHandPos(dstOff: Int, tracker: Tracker?, nowNs: Long): Boolean {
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
				isFiniteVec3Arr(aWorld9x3, k * 3)
			ingFreshScratch[k] = ok
			if (ok) {
				System.arraycopy(qImuXyzw9x4, k * 4, ingQ4Scratch, k * 4, 4)
				System.arraycopy(aWorld9x3, k * 3, ingAccScratch, k * 3, 3)
			}
		}
		if (mode6T) mirrorSlotToAbsent(1, 0)
		if (!hasLeftArm) mirrorSlotToAbsent(7, 2)
		if (!hasRightArm) mirrorSlotToAbsent(8, 2)

		val hOk = natOk && isFiniteVec3Arr(pHmd3, 0) && isFiniteQuat4(qHmdXyzw4, 0)
		if (hOk) {
			ingHmdPosScratch[0] = pHmd3[0]
			ingHmdPosScratch[1] = pHmd3[1]
			ingHmdPosScratch[2] = pHmd3[2]
			System.arraycopy(qHmdXyzw4, 0, ingHmdQ4Scratch, 0, 4)
		}
		val lhValid = if (lHandOk &&
			pLeftHand3 != null &&
			isFiniteVec3Arr(pLeftHand3, 0) &&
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
			isFiniteVec3Arr(pRightHand3, 0) &&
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

	private fun ingestInternal(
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

	private fun pushToSpscRing(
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

	private fun workerLoop() {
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
	// Zero-Copy SPSC Reader, Paced ZP Filter, 25 Hz Cache, Jacobi & Strap Solver
	// -------------------------------------------------------------------------

	private var curSolveEpoch: Long = 0L
	private var curSolveStartSeq: Long = 0L
	private var curSolvePaced: Boolean = false

	private fun checkAbortActive(): Boolean = checkAbort(curSolvePaced, curSolveEpoch, curSolveStartSeq)

	private fun checkAbortActiveNow(): Boolean = checkAbortNow(curSolvePaced, curSolveEpoch, curSolveStartSeq)

	private fun isRingOverwritten(startSeq: Long): Boolean = (writeStartSeq.get() - startSeq) >= (RING_CAP - GUARD_SLOTS)

	/**
	 * Direct-clock abort and cooperative pacing check for strided tight loops (e.g. `(k and 63) == 0`).
	 * Because tight loops already stride calls by 64 samples, calling `pacer.maybeYieldNow(solveEpoch)`
	 * avoids accidental `64 * 64 = 4,096`-sample double-striding (which otherwise overshoots the
	 * `0.35 ms` slice budget by `0.11-0.19 ms`), while keeping volatile reads 64x lower than per-sample
	 * checking and re-checking SPSC ring overwrite only if the thread actually parked.
	 */
	private fun checkAbort(paced: Boolean, epoch: Long, startSeq: Long): Boolean {
		if (!paced) {
			return solveEpoch.get() != epoch ||
				Thread.currentThread().isInterrupted ||
				isRingOverwritten(startSeq)
		}
		if (isRingOverwritten(startSeq)) return true
		val yieldsBefore = pacer.yieldCount
		if (pacer.maybeYieldNow(solveEpoch)) return true
		return pacer.yieldCount != yieldsBefore && isRingOverwritten(startSeq)
	}

	/**
	 * Direct-clock abort and cooperative pacing check (`pacer.maybeYieldNow`) for heavy outer-loop
	 * iterations (9x9 Woodbury/Cholesky, arm sphere grid angles, mounting feature/window ticks) so
	 * active compute slices stay tightly bounded near the 0.35 ms budget.
	 */
	private fun checkAbortNow(paced: Boolean, epoch: Long, startSeq: Long): Boolean {
		if (!paced) {
			return solveEpoch.get() != epoch ||
				Thread.currentThread().isInterrupted ||
				isRingOverwritten(startSeq)
		}
		if (isRingOverwritten(startSeq)) return true
		val yieldsBefore = pacer.yieldCount
		if (pacer.maybeYieldNow(solveEpoch)) return true
		return pacer.yieldCount != yieldsBefore && isRingOverwritten(startSeq)
	}

	private fun ringIdx(seq: Long): Int = (seq and RING_MASK).toInt()

	private fun unpackQuat3ToMat3(q3: FloatArray, off: Int, out9: DoubleArray, dstOff: Int = 0) {
		val qx = q3[off].toDouble()
		val qy = q3[off + 1].toDouble()
		val qz = q3[off + 2].toDouble()
		val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
		val xx = qx * qx
		val yy = qy * qy
		val zz = qz * qz
		val xy = qx * qy
		val xz = qx * qz
		val yz = qy * qz
		val xw = qx * qw
		val yw = qy * qw
		val zw = qz * qw
		out9[dstOff + 0] = 1.0 - 2.0 * (yy + zz)
		out9[dstOff + 1] = 2.0 * (xy - zw)
		out9[dstOff + 2] = 2.0 * (xz + yw)
		out9[dstOff + 3] = 2.0 * (xy + zw)
		out9[dstOff + 4] = 1.0 - 2.0 * (xx + zz)
		out9[dstOff + 5] = 2.0 * (yz - xw)
		out9[dstOff + 6] = 2.0 * (xz - yw)
		out9[dstOff + 7] = 2.0 * (yz + xw)
		out9[dstOff + 8] = 1.0 - 2.0 * (xx + yy)
	}

	private fun unpackQuat3MatElem(q3: FloatArray, off: Int, elem: Int): Double {
		val qx = q3[off].toDouble()
		val qy = q3[off + 1].toDouble()
		val qz = q3[off + 2].toDouble()
		// Diagonal elements (0, 4, 8) do not depend on qw, avoiding sqrt on 1/3 of all channels.
		return when (elem) {
			0 -> 1.0 - 2.0 * (qy * qy + qz * qz)

			4 -> 1.0 - 2.0 * (qx * qx + qz * qz)

			1 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qx * qy - qz * qw)
			}

			2 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qx * qz + qy * qw)
			}

			3 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qx * qy + qz * qw)
			}

			5 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qy * qz - qx * qw)
			}

			6 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qx * qz - qy * qw)
			}

			7 -> {
				val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
				2.0 * (qy * qz + qx * qw)
			}

			else -> 1.0 - 2.0 * (qx * qx + qy * qy)
		}
	}

	private fun unpackQuat3UpY(q3: FloatArray, off: Int): Double {
		val qx = q3[off].toDouble()
		val qz = q3[off + 2].toDouble()
		return 1.0 - 2.0 * (qx * qx + qz * qz)
	}

	private fun quatAngleDegFromUnit3(q3: FloatArray, offA: Int, offB: Int): Double {
		val ax = q3[offA].toDouble()
		val ay = q3[offA + 1].toDouble()
		val az = q3[offA + 2].toDouble()
		val aw = sqrt(max(0.0, 1.0 - ax * ax - ay * ay - az * az))
		val bx = q3[offB].toDouble()
		val by = q3[offB + 1].toDouble()
		val bz = q3[offB + 2].toDouble()
		val bw = sqrt(max(0.0, 1.0 - bx * bx - by * by - bz * bz))
		val rw = abs(aw * bw + ax * bx + ay * by + az * bz)
		val rx = aw * bx - ax * bw - ay * bz + az * by
		val ry = aw * by + ax * bz - ay * bw - az * bx
		val rz = aw * bz - ax * by + ay * bx - az * bw
		return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG
	}

	private fun computeYawStepBetweenQuats(qPre: DoubleArray, preOff: Int, qPost: DoubleArray, postOff: Int): Double {
		val a = arena ?: return 0.0
		IkMath.quatToMat3(qPre[preOff], qPre[preOff + 1], qPre[preOff + 2], qPre[preOff + 3], a.vec9A, 0)
		IkMath.quatToMat3(qPost[postOff], qPost[postOff + 1], qPost[postOff + 2], qPost[postOff + 3], a.vec9B, 0)
		// dR = R_post @ R_pre^T
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				var s = 0.0
				for (k in 0 until 3) s += a.vec9B[r * 3 + k] * a.vec9A[c * 3 + k]
				a.vec9C[r * 3 + c] = s
			}
		}
		return verticalYawRadFromMat3(a.vec9C, 0)
	}

	/**
	 * Zero-alloc 1-channel zero-phase continuous-time `filtfilt` operating in-place on `a.filtFwd[0..nSeg-1]`
	 * using timestamps `ringTSec[startSeq + segOff .. + nSeg]`, reflection-padded per contiguous gap sub-segment.
	 * Runs forward and backward passes directly in-place (zero array reversal) and writes the filtered
	 * result back to `a.filtFwd[0..nSeg-1]`.
	 */
	private fun zpFiltFilt1ChPaced(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nSeg < 4 || tauS <= 1e-6) return true
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var subStart = 0
		while (subStart < nSeg) {
			if (checkAbort(paced, epoch, startSeq)) return false
			var subEnd = subStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			while (subEnd < nSeg) {
				if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > gapResetS) break
				prevT = curT
				subEnd++
			}
			val m = subEnd - subStart
			if (m >= 8) {
				val pad = (3.0 * tauS / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, m - 1))
				val nExt = m + 2 * pad
				val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
				val xFirst = a.filtFwd[subStart]
				for (i in 0 until pad) {
					val j = subStart + pad - i
					val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
					a.filtTExt[i] = tFirst - (tj - tFirst)
					a.filtXExt[i] = 2.0 * xFirst - a.filtFwd[j]
				}
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
					a.filtXExt[pad + i] = a.filtFwd[subStart + i]
				}
				val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
				val xLast = a.filtFwd[subEnd - 1]
				for (i in 0 until pad) {
					val j = subEnd - 2 - i
					val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
					a.filtTExt[pad + m + i] = tLast + (tLast - tj)
					a.filtXExt[pad + m + i] = 2.0 * xLast - a.filtFwd[j]
				}
				if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
					return false
				}
				if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
					return false
				}
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtFwd[subStart + i] = a.filtXExt[pad + i]
				}
			}
			subStart = subEnd
		}
		return true
	}

	/**
	 * Zero-alloc masked 1-channel zero-phase `filtfilt` operating strictly per clean contiguous
	 * sub-segment (`maskBuf[maskOff + i] != 0`, `len >= minSubLen`, `dt <= gapResetS`).
	 * Never filters across invalid `(0, 0, 0)` sentinels, freezes, or teleport jumps.
	 */
	private fun zpFiltFiltMasked1ChPaced(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		maskBuf: ShortArray,
		maskOff: Int,
		minSubLen: Int,
		dtMed: Double,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nSeg < minSubLen || tauS <= 1e-6) return true
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var subStart = 0
		while (subStart < nSeg) {
			if (checkAbort(paced, epoch, startSeq)) return false
			while (subStart < nSeg && maskBuf[maskOff + subStart].toInt() == 0) {
				if ((subStart and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				subStart++
			}
			if (subStart >= nSeg) break
			var subEnd = subStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			while (subEnd < nSeg && maskBuf[maskOff + subEnd].toInt() != 0) {
				if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > gapResetS) break
				prevT = curT
				subEnd++
			}
			val m = subEnd - subStart
			if (m >= minSubLen) {
				val pad = (3.0 * tauS / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, m - 1))
				val nExt = m + 2 * pad
				val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
				val xFirst = a.filtFwd[subStart]
				for (i in 0 until pad) {
					val j = subStart + pad - i
					val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
					a.filtTExt[i] = tFirst - (tj - tFirst)
					a.filtXExt[i] = 2.0 * xFirst - a.filtFwd[j]
				}
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
					a.filtXExt[pad + i] = a.filtFwd[subStart + i]
				}
				val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
				val xLast = a.filtFwd[subEnd - 1]
				for (i in 0 until pad) {
					val j = subEnd - 2 - i
					val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
					a.filtTExt[pad + m + i] = tLast + (tLast - tj)
					a.filtXExt[pad + m + i] = 2.0 * xLast - a.filtFwd[j]
				}
				if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
					return false
				}
				if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
					return false
				}
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtFwd[subStart + i] = a.filtXExt[pad + i]
				}
			}
			subStart = subEnd
		}
		return true
	}

	/** In-place exact continuous-time ZOH forward pass (`x` overwritten cleanly with `y`). */
	private fun damp2ExactForwardInPlace1ChPaced(
		x: DoubleArray,
		t: DoubleArray,
		nExt: Int,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nExt <= 1 || tauS <= 1e-6) return true
		val wn = 1.0 / tauS
		val wn2 = wn * wn
		val sig = zeta * wn
		val underdamped = zeta < 0.999
		val wd = if (underdamped) wn * sqrt(max(1e-8, 1.0 - zeta * zeta)) else 0.0
		val invWd = if (underdamped) 1.0 / wd else 0.0
		val sigOverWd = if (underdamped) sig * invWd else 0.0
		val negWn2OverWd = if (underdamped) (-sig * sig * invWd - wd) else 0.0
		var y = x[0]
		var v = 0.0
		var prevRaw = x[0]
		for (k in 0 until nExt - 1) {
			if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val dt = t[k + 1] - t[k]
			val curRaw = x[k + 1]
			if (dt <= 0.0 || dt > gapResetS) {
				y = curRaw
				v = 0.0
				x[k + 1] = curRaw
				prevRaw = curRaw
				continue
			}
			val dtC = dt.coerceIn(1e-6, gapResetS)
			val uk = 0.5 * (prevRaw + curRaw)
			val e0 = y - uk
			val cEe: Double
			val cEv: Double
			val cVe: Double
			val cVv: Double
			if (underdamped) {
				val ex = exp(-sig * dtC)
				val cd = cos(wd * dtC)
				val sd = sin(wd * dtC)
				cEe = ex * (cd + sigOverWd * sd)
				cEv = ex * (sd * invWd)
				cVe = ex * (negWn2OverWd * sd)
				cVv = ex * (cd - sigOverWd * sd)
			} else {
				val ex = exp(-wn * dtC)
				cEe = ex * (1.0 + wn * dtC)
				cEv = ex * dtC
				cVe = ex * (-wn2 * dtC)
				cVv = ex * (1.0 - wn * dtC)
			}
			y = uk + cEe * e0 + cEv * v
			v = cVe * e0 + cVv * v
			x[k + 1] = y
			prevRaw = curRaw
		}
		return true
	}

	/**
	 * In-place exact continuous-time ZOH backward pass (`k = nExt-2 downTo 0`), avoiding array
	 * reversal. Mathematically bit-identical to reversing `(x, -t)` and running forward because
	 * `(-t[k]) - (-t[k + 1]) == t[k + 1] - t[k]`.
	 */
	private fun damp2ExactBackwardInPlace1ChPaced(
		x: DoubleArray,
		t: DoubleArray,
		nExt: Int,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nExt <= 1 || tauS <= 1e-6) return true
		val wn = 1.0 / tauS
		val wn2 = wn * wn
		val sig = zeta * wn
		val underdamped = zeta < 0.999
		val wd = if (underdamped) wn * sqrt(max(1e-8, 1.0 - zeta * zeta)) else 0.0
		val invWd = if (underdamped) 1.0 / wd else 0.0
		val sigOverWd = if (underdamped) sig * invWd else 0.0
		val negWn2OverWd = if (underdamped) (-sig * sig * invWd - wd) else 0.0
		var y = x[nExt - 1]
		var v = 0.0
		var prevRaw = y
		for (k in (nExt - 2) downTo 0) {
			if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val dt = t[k + 1] - t[k]
			val curRaw = x[k]
			if (dt <= 0.0 || dt > gapResetS) {
				y = curRaw
				v = 0.0
				x[k] = curRaw
				prevRaw = curRaw
				continue
			}
			val dtC = dt.coerceIn(1e-6, gapResetS)
			val uk = 0.5 * (prevRaw + curRaw)
			val e0 = y - uk
			val cEe: Double
			val cEv: Double
			val cVe: Double
			val cVv: Double
			if (underdamped) {
				val ex = exp(-sig * dtC)
				val cd = cos(wd * dtC)
				val sd = sin(wd * dtC)
				cEe = ex * (cd + sigOverWd * sd)
				cEv = ex * (sd * invWd)
				cVe = ex * (negWn2OverWd * sd)
				cVv = ex * (cd - sigOverWd * sd)
			} else {
				val ex = exp(-wn * dtC)
				cEe = ex * (1.0 + wn * dtC)
				cEv = ex * dtC
				cVe = ex * (-wn2 * dtC)
				cVv = ex * (1.0 - wn * dtC)
			}
			y = uk + cEe * e0 + cEv * v
			v = cVe * e0 + cVv * v
			x[k] = y
			prevRaw = curRaw
		}
		return true
	}

	/**
	 * Precomputes reflection-padded step durations `dtC[0..nExt-2]` into `a.filtTExt` (with `-1.0`
	 * marking any gap reset) and critically-damped decay factors `exp(-wn * dtC)` into `a.filtFwd`
	 * ONCE for contiguous sub-segment `[subStart..subStart+m)`. Reused across all 4 sweeps of
	 * `zpSVF4` and across all channels sharing this sub-segment (`0 B` added to `Arena`).
	 */
	private fun precomputeCrit2SubsegDtAndExp(
		a: Arena,
		segSeq0: Long,
		subStart: Int,
		m: Int,
		pad: Int,
		t0Abs: Double,
		wn: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		val subEnd = subStart + m
		val nExt = m + (pad shl 1)
		val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
		for (i in 0 until pad) {
			val j = subStart + pad - i
			val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
			a.filtTExt[i] = tFirst - (tj - tFirst)
		}
		for (i in 0 until m) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
		}
		val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
		for (i in 0 until pad) {
			val j = subEnd - 2 - i
			val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
			a.filtTExt[pad + m + i] = tLast + (tLast - tj)
		}
		// Convert extended timestamps in-place to step durations dtC[k] (in a.filtTExt) and
		// exp(-wn * dtC[k]) (in a.filtFwd); reading [k + 1] before writing [k] is strictly safe.
		val dtArr = a.filtTExt
		val exArr = a.filtFwd
		for (k in 0 until nExt - 1) {
			if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val dt = dtArr[k + 1] - dtArr[k]
			if (dt <= 0.0 || dt > gapResetS) {
				dtArr[k] = -1.0
				exArr[k] = 0.0
			} else {
				val dtC = dt.coerceIn(1e-6, gapResetS)
				dtArr[k] = dtC
				exArr[k] = exp(-wn * dtC)
			}
		}
		return true
	}

	/** Fills odd-reflection left `[0..pad-1]` and right `[pad+m..pad+m+pad-1]` pads around `x[pad..pad+m-1]`. */
	private fun reflectionPadXInPlace(x: DoubleArray, pad: Int, m: Int) {
		val xFirst = x[pad]
		val twoPad = pad shl 1
		for (i in 0 until pad) {
			x[i] = 2.0 * xFirst - x[twoPad - i]
		}
		val rBase = pad + m
		val xLast = x[rBase - 1]
		for (i in 0 until pad) {
			x[rBase + i] = 2.0 * xLast - x[rBase - 2 - i]
		}
	}

	/**
	 * Runs one zero-phase critically-damped (`zeta = 1.0`) forward + backward pass in-place on
	 * `x[0..nExt-1]` using precomputed `dtArr[k]` (`a.filtTExt`) and `exArr[k]` (`a.filtFwd`).
	 */
	private fun crit2PrecomputedFwdBwdInPlace(
		x: DoubleArray,
		dtArr: DoubleArray,
		exArr: DoubleArray,
		nExt: Int,
		wn: Double,
		wn2: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nExt <= 1) return true
		var y = x[0]
		var v = 0.0
		var prevRaw = y
		for (k in 0 until nExt - 1) {
			if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curRaw = x[k + 1]
			val dtC = dtArr[k]
			if (dtC <= 0.0) {
				y = curRaw
				v = 0.0
				x[k + 1] = curRaw
				prevRaw = curRaw
				continue
			}
			val uk = 0.5 * (prevRaw + curRaw)
			val e0 = y - uk
			val ex = exArr[k]
			val wnDt = wn * dtC
			val cEe = ex * (1.0 + wnDt)
			val cEv = ex * dtC
			val cVe = ex * (-wn2 * dtC)
			val cVv = ex * (1.0 - wnDt)
			y = uk + cEe * e0 + cEv * v
			v = cVe * e0 + cVv * v
			x[k + 1] = y
			prevRaw = curRaw
		}
		y = x[nExt - 1]
		v = 0.0
		prevRaw = y
		for (k in (nExt - 2) downTo 0) {
			if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curRaw = x[k]
			val dtC = dtArr[k]
			if (dtC <= 0.0) {
				y = curRaw
				v = 0.0
				x[k] = curRaw
				prevRaw = curRaw
				continue
			}
			val uk = 0.5 * (prevRaw + curRaw)
			val e0 = y - uk
			val ex = exArr[k]
			val wnDt = wn * dtC
			val cEe = ex * (1.0 + wnDt)
			val cEv = ex * dtC
			val cVe = ex * (-wn2 * dtC)
			val cVv = ex * (1.0 - wnDt)
			y = uk + cEe * e0 + cEv * v
			v = cVe * e0 + cVv * v
			x[k] = y
			prevRaw = curRaw
		}
		return true
	}

	/** Executes both zero-phase `Crit2` stages (`zpSVF4`) on `a.filtXExt[pad..pad+m-1]` using precomputed `(dtC, ex)`. */
	private fun runPrecomputedZpSvf4Subseg(
		a: Arena,
		pad: Int,
		m: Int,
		wn: Double,
		wn2: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		val nExt = m + (pad shl 1)
		reflectionPadXInPlace(a.filtXExt, pad, m)
		if (!crit2PrecomputedFwdBwdInPlace(a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq)) {
			return false
		}
		reflectionPadXInPlace(a.filtXExt, pad, m)
		return crit2PrecomputedFwdBwdInPlace(a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq)
	}

	/**
	 * Emits 2:1 decimated non-uniform central 2nd derivative (`d2`) for even 50 Hz indices inside
	 * contiguous sub-segment `[subStart..subStart+m)` from filtered values in `a.filtXExt[pad..pad+m-1]`
	 * directly into `dstBuf[(i / 2) * dstStride + dstChanOff]`, matching `centralD2NonUniform1Ch`
	 * endpoint replication (`d2[st] = d2[st + 1]`, `d2[en - 1] = d2[en - 2]`).
	 */
	private fun emitSubsegD2Decimated2(
		a: Arena,
		segSeq0: Long,
		subStart: Int,
		m: Int,
		pad: Int,
		usePrecomputedDt: Boolean,
		dstBuf: FloatArray,
		dstStride: Int,
		dstChanOff: Int,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		val subEnd = subStart + m
		val firstEven = (subStart + 1) and 1.inv()
		if (m < 3) {
			var i = firstEven
			while (i < subEnd) {
				dstBuf[(i ushr 1) * dstStride + dstChanOff] = 0f
				i += 2
			}
			return true
		}
		val x = a.filtXExt
		val dtArr = a.filtTExt
		var i = firstEven
		while (i < subEnd) {
			if ((i and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val ic = when (i) {
				subStart -> subStart + 1
				subEnd - 1 -> subEnd - 2
				else -> i
			}
			val loc = pad + (ic - subStart)
			val h1: Double
			val h2: Double
			if (usePrecomputedDt) {
				h1 = max(1e-4, dtArr[loc - 1])
				h2 = max(1e-4, dtArr[loc])
			} else {
				val tCur = a.ringTSec[ringIdx(segSeq0 + ic)]
				h1 = max(1e-4, tCur - a.ringTSec[ringIdx(segSeq0 + ic - 1)])
				h2 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + ic + 1)] - tCur)
			}
			val y0 = x[loc]
			val d2 = 2.0 * ((x[loc + 1] - y0) / h2 - (y0 - x[loc - 1]) / h1) / (h1 + h2)
			dstBuf[(i ushr 1) * dstStride + dstChanOff] = d2.toFloat()
			i += 2
		}
		return true
	}

	/** Two zero-phase `Crit2` passes (`zpSVF4`, `fc = 4.2 Hz` default) in-place on `a.filtFwd[0..nSeg-1]`. */
	private fun zpSvf41ChPaced(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		fcHz: Double,
		gapResetS: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		val tau = 1.0 / (2.0 * PI * fcHz)
		if (nSeg < 4 || tau <= 1e-6) return true
		// Fast path for contiguous segments without gaps (99.9% of windows): copy input to filtXExt,
		// precompute (dtC, exp) once across all 4 sweeps in filtTExt/filtFwd, then copy result back.
		if (nSeg >= 8) {
			val t0Abs = a.ringTSec[ringIdx(segSeq0)]
			var prevT = 0.0
			var hasGap = false
			for (i in 1 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + i)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > gapResetS) {
					hasGap = true
					break
				}
				prevT = curT
			}
			if (!hasGap) {
				val pad = (3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, nSeg - 1))
				val wn = 1.0 / tau
				val wn2 = wn * wn
				System.arraycopy(a.filtFwd, 0, a.filtXExt, pad, nSeg)
				if (!precomputeCrit2SubsegDtAndExp(a, segSeq0, 0, nSeg, pad, t0Abs, wn, gapResetS, epoch, paced, startSeq)) {
					return false
				}
				if (!runPrecomputedZpSvf4Subseg(a, pad, nSeg, wn, wn2, epoch, paced, startSeq)) {
					return false
				}
				System.arraycopy(a.filtXExt, pad, a.filtFwd, 0, nSeg)
				return true
			}
		}
		if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq)) return false
		return zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq)
	}

	/**
	 * Non-uniform 3-point central 2nd derivative of `a.filtFwd[0..nSeg-1]` written into `a.filtXExt[0..nSeg-1]`,
	 * respecting `gapResetS = 0.15 s` with endpoint replication matching `forensic_reconstruct.py`.
	 */
	private fun centralD2NonUniform1Ch(a: Arena, segSeq0: Long, nSeg: Int, gapResetS: Double) {
		if (nSeg < 3) {
			a.filtXExt.fill(0.0, 0, nSeg)
			return
		}
		var st = 0
		while (st < nSeg) {
			var en = st + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + st)]
			while (en < nSeg) {
				if (curSolvePaced && (en and 63) == 0 && checkAbortActive()) return
				val curT = a.ringTSec[ringIdx(segSeq0 + en)]
				val dt = curT - prevT
				if (dt <= 0.0 || dt > gapResetS) break
				prevT = curT
				en++
			}
			val m = en - st
			if (m < 3) {
				a.filtXExt.fill(0.0, st, en)
			} else {
				for (i in (st + 1) until (en - 1)) {
					if (curSolvePaced && (i and 63) == 0 && checkAbortActive()) return
					val tCur = a.ringTSec[ringIdx(segSeq0 + i)]
					val h1 = max(1e-4, tCur - a.ringTSec[ringIdx(segSeq0 + i - 1)])
					val h2 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + i + 1)] - tCur)
					val y0 = a.filtFwd[i]
					a.filtXExt[i] = 2.0 * ((a.filtFwd[i + 1] - y0) / h2 - (y0 - a.filtFwd[i - 1]) / h1) / (h1 + h2)
				}
				a.filtXExt[st] = a.filtXExt[st + 1]
				a.filtXExt[en - 1] = a.filtXExt[en - 2]
			}
			st = en
		}
	}

	/**
	 * Streams one tracker (`slot in 0..8`) from the 50 Hz SPSC ring through 4.2 Hz `zpSVF4` + `d2`,
	 * downsampling 2:1 into 25 Hz cache `dstBuf` (`12 floats/sample`: `a_f[3] + k_f[9]`).
	 * Loops by contiguous gap sub-segment first so `(dtC, exp(-wn * dtC))` is precomputed ONCE
	 * across all 12 channels (48x fewer `exp()` calls, zero array reversals, `0 B` Arena growth).
	 */
	private fun streamTrackerToCache(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		slot: Int,
		dstBuf: FloatArray,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nSeg <= 0) return true
		val tau = 1.0 / (2.0 * PI * SVF4_FC_HZ)
		val wn = 1.0 / tau
		val wn2 = wn * wn
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		val accSlotOff = slot * 3
		val qSlotOff = slot * 3

		var subStart = 0
		while (subStart < nSeg) {
			if (checkAbort(paced, epoch, startSeq)) return false
			var subEnd = subStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			while (subEnd < nSeg) {
				if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > GAP_RESET_S) break
				prevT = curT
				subEnd++
			}
			val m = subEnd - subStart
			val doFilter = (nSeg >= 4 && m >= 8)
			val pad = if (doFilter) {
				(3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, m - 1))
			} else {
				0
			}
			if (doFilter) {
				if (!precomputeCrit2SubsegDtAndExp(
						a, segSeq0, subStart, m, pad, t0Abs, wn, GAP_RESET_S, epoch, paced, startSeq,
					)
				) {
					return false
				}
			}
			val firstEven = (subStart + 1) and 1.inv()

			// 3 world accel channels -> zpSVF4(4.2 Hz) -> 2:1 decimated dstBuf[j*12 + 0..2]
			for (c in 0 until 3) {
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtXExt[pad + i] = a.ringImuAcc[ringIdx(segSeq0 + subStart + i) * 27 + accSlotOff + c].toDouble()
				}
				if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
					return false
				}
				var ie = firstEven
				while (ie < subEnd) {
					if ((ie and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
					dstBuf[(ie ushr 1) * 12 + c] = a.filtXExt[pad + (ie - subStart)].toFloat()
					ie += 2
				}
			}

			// 9 rotation matrix entries -> zpSVF4(4.2 Hz) -> inline 2:1 d2 -> dstBuf[j*12 + 3..11]
			for (elem in 0 until 9) {
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtXExt[pad + i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + subStart + i) * 27 + qSlotOff, elem)
				}
				if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
					return false
				}
				if (!emitSubsegD2Decimated2(
						a, segSeq0, subStart, m, pad, doFilter, dstBuf, 12, 3 + elem, epoch, paced, startSeq,
					)
				) {
					return false
				}
			}
			subStart = subEnd
		}
		return true
	}

	/** Streams cervical neck pivot `p_nk` through 4.2 Hz `zpSVF4` + inline 2:1 `d2` -> 25 Hz `a.hmdAhf[j*3 + 0..2]`. */
	private fun streamHmdToCache(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (nSeg <= 0) return true
		val tau = 1.0 / (2.0 * PI * SVF4_FC_HZ)
		val wn = 1.0 / tau
		val wn2 = wn * wn
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		val hs = headShiftM
		val nl = neckLengthM

		var subStart = 0
		while (subStart < nSeg) {
			if (checkAbort(paced, epoch, startSeq)) return false
			var subEnd = subStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			while (subEnd < nSeg) {
				if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > GAP_RESET_S) break
				prevT = curT
				subEnd++
			}
			val m = subEnd - subStart
			val doFilter = (nSeg >= 4 && m >= 8)
			val pad = if (doFilter) {
				(3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, m - 1))
			} else {
				0
			}
			if (doFilter) {
				if (!precomputeCrit2SubsegDtAndExp(
						a, segSeq0, subStart, m, pad, t0Abs, wn, GAP_RESET_S, epoch, paced, startSeq,
					)
				) {
					return false
				}
			}
			for (axis in 0 until 3) {
				val rCol2 = axis * 3 + 2
				val rCol1 = axis * 3 + 1
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					val rIdx = ringIdx(segSeq0 + subStart + i)
					val ph = a.ringHmdPos[rIdx * 3 + axis].toDouble()
					val r2 = unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol2)
					val r1 = unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol1)
					a.filtXExt[pad + i] = ph + hs * r2 - nl * r1
				}
				if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
					return false
				}
				if (!emitSubsegD2Decimated2(
						a, segSeq0, subStart, m, pad, doFilter, a.hmdAhf, 3, axis, epoch, paced, startSeq,
					)
				) {
					return false
				}
			}
			subStart = subEnd
		}
		return true
	}

	/**
	 * Streams `[0.25, 0.90] Hz` CoM bandpass (`ah_com[3]` -> `trkBufB[0..22500)`,
	 * `ach_com[3]` = `a_com_ch + k_com_ch * uCh` -> `trkBufB[22500..45000)`) and 3 Hz `w_hmd_f`
	 * (`trkBufB[45000..52500)`) without allocating any extra arrays.
	 */
	private fun streamComAndWhmdToBufB(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		uCh3: DoubleArray,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		val nCache = (nSeg + 1) ushr 1
		val tau09 = 1.0 / (2.0 * PI * 0.90)
		val tau025 = 1.0 / (2.0 * PI * 0.25)
		val hs = headShiftM
		val nl = neckLengthM

		// Zero ach_com accumulator region
		a.trkBufB.fill(0f, COM_ACH_OFF, COM_ACH_OFF + nCache * 3)

		// 1. ah_com[0..2] from p_nk -> zpSVF4(4.2) -> (LP0.90 - LP0.25) -> d2
		for (axis in 0 until 3) {
			val rCol2 = axis * 3 + 2
			val rCol1 = axis * 3 + 1
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val rIdx = ringIdx(segSeq0 + i)
				a.filtFwd[i] = a.ringHmdPos[rIdx * 3 + axis].toDouble() +
					hs *
					unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol2) -
					nl *
					unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol1)
			}
			if (!zpSvf41ChPaced(a, segSeq0, nSeg, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq)) return false
			if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
			centralD2NonUniform1Ch(a, segSeq0, nSeg, GAP_RESET_S)
			for (j in 0 until nCache) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[j * 3 + axis] = a.filtXExt[j shl 1].toFloat()
			}
		}

		// 2. a_com_ch[0..2] from a_w[CHEST=2] -> (LP0.90 - LP0.25) -> add into ach_com
		val chAccOff = 2 * 3
		for (axis in 0 until 3) {
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = a.ringImuAcc[ringIdx(segSeq0 + i) * 27 + chAccOff + axis].toDouble()
			}
			if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
			for (j in 0 until nCache) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[COM_ACH_OFF + j * 3 + axis] += a.filtFwd[j shl 1].toFloat()
			}
		}

		// 3. k_com_ch[r,c] * uCh[c] -> (LP0.90 - LP0.25) -> d2 -> add into ach_com[r]
		val chQOff = 2 * 3
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				val uc = uCh3[c]
				if (abs(uc) < 1e-9) continue
				val elem = r * 3 + c
				for (i in 0 until nSeg) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtFwd[i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + chQOff, elem)
				}
				if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
				centralD2NonUniform1Ch(a, segSeq0, nSeg, GAP_RESET_S)
				for (j in 0 until nCache) {
					if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.trkBufB[COM_ACH_OFF + j * 3 + r] += (a.filtXExt[j shl 1] * uc).toFloat()
				}
			}
		}

		// 4. w_hmd_f (3.0 Hz ZP Butterworth of HMD angular speed deg/s) -> trkBufB[COM_WHMD_OFF..]
		a.filtFwd[0] = 0.0
		for (i in 1 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val rCur = ringIdx(segSeq0 + i)
			val rPrv = ringIdx(segSeq0 + i - 1)
			val dt = (a.ringTSec[rCur] - a.ringTSec[rPrv]).coerceIn(1e-4, 0.25)
			val dq = quatAngleDegFromUnit3(a.ringHmdQ3, rCur * 3, rPrv * 3)
			a.filtFwd[i] = dq / dt
		}
		if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, 1.0 / (2.0 * PI * 3.0), Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) {
			return false
		}
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.trkBufB[COM_WHMD_OFF + j] = a.filtFwd[j shl 1].toFloat()
		}
		return true
	}

	/** Replaces `a.filtFwd[0..nSeg-1]` with `LP(0.90 Hz) - LP(0.25 Hz)` using zero extra heap. */
	private fun bandpass09Minus025InPlace(
		a: Arena,
		segSeq0: Long,
		nSeg: Int,
		dtMed: Double,
		tau09: Double,
		tau025: Double,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.trkBufB[COM_SPARE_OFF + i] = a.filtFwd[i].toFloat()
		}
		if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau09, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return false
		// Swap lp09 into COM_SPARE_OFF and restore raw into filtFwd
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val raw = a.trkBufB[COM_SPARE_OFF + i].toDouble()
			a.trkBufB[COM_SPARE_OFF + i] = a.filtFwd[i].toFloat()
			a.filtFwd[i] = raw
		}
		if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau025, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return false
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.filtFwd[i] = a.trkBufB[COM_SPARE_OFF + i].toDouble() - a.filtFwd[i]
		}
		return true
	}

	/**
	 * Zero-allocation 6x6 Cauchy-4 IRLS strap lever-arm solver on 25 Hz cached edge `(trkBufA=p, trkBufB=c)`.
	 * Optionally applies continuous yaw pre-alignment from `thGridRad` (Pass 1) and fuses `gPrior / rhsPrior`.
	 */
	private fun solveEdgeStrapFromCache(
		a: Arena,
		edgeIdx: Int,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		useAlign: Boolean,
		mOff: Int,
		mLen: Int,
		usePrior: Boolean,
		outU6: DoubleArray,
		outUOff: Int,
		outG36: DoubleArray?,
		outGOff: Int,
		outRhs6: DoubleArray?,
		outRhsOff: Int,
	): Double {
		val uPrOff = edgeIdx * 6
		val gPrOff = edgeIdx * 36
		val p = EDGE_PARENT[edgeIdx]
		val c = EDGE_CHILD[edgeIdx]

		// Count upright-active 25 Hz samples
		var nAct = 0
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbortActive()) return -1.0
			val fl = a.segFlags[segOff + (j shl 1)].toInt()
			if ((fl and SFLAG_UPRIGHT_ACT) != 0) nAct++
		}
		if (nAct < 12) {
			if (usePrior) {
				for (i in 0 until 36) a.mat6A[i] = a.gRun[gPrOff + i]
				for (i in 0 until 6) {
					a.mat6A[i * 6 + i] += STRAP_LAM
					a.vec6A[i] = a.rhsRun[uPrOff + i] + STRAP_LAM * uNom[uPrOff + i]
				}
				if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
					clampEdgeAnatomical(edgeIdx, a.vec6B)
					System.arraycopy(a.vec6B, 0, outU6, outUOff, 6)
				} else {
					System.arraycopy(uNom, uPrOff, outU6, outUOff, 6)
				}
				return cyclicJacobi6x6Eigenvalues(a.gRun, gPrOff, a.vec6C, a.mat6C)
			} else {
				System.arraycopy(uNom, uPrOff, outU6, outUOff, 6)
				return 0.0
			}
		}

		// Initialize u from nominal prior
		for (i in 0 until 6) a.vec6B[i] = uNom[uPrOff + i]
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]

		for (it in 0 until STRAP_N_IRLS) {
			a.mat6A.fill(0.0)
			a.vec6A.fill(0.0)
			for (j in 0 until nCache) {
				if ((j and 31) == 0 && checkAbortActiveNow()) return -1.0
				val i50 = j shl 1
				val fl = a.segFlags[segOff + i50].toInt()
				if ((fl and SFLAG_UPRIGHT_ACT) == 0) continue
				val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
				val bOff = j * 12

				var apx = a.trkBufA[bOff + 0].toDouble()
				var apy = a.trkBufA[bOff + 1].toDouble()
				var apz = a.trkBufA[bOff + 2].toDouble()
				var acx = a.trkBufB[bOff + 0].toDouble()
				var acy = a.trkBufB[bOff + 1].toDouble()
				var acz = a.trkBufB[bOff + 2].toDouble()

				var cp = 1.0
				var sp = 0.0
				var cc = 1.0
				var sc = 0.0
				if (useAlign) {
					val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
					val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
					val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
					cp = cos(thP)
					sp = sin(thP)
					cc = cos(thC)
					sc = sin(thC)
					val napx = cp * apx + sp * apz
					val napz = -sp * apx + cp * apz
					apx = napx
					apz = napz
					val nacx = cc * acx + sc * acz
					val nacz = -sc * acx + cc * acz
					acx = nacx
					acz = nacz
				}
				val yx = acx - apx
				val yy = acy - apy
				val yz = acz - apz

				// Build 3x6 row A = [R_y(thP) K_p, -R_y(thC) K_c] directly in scalars
				val kp00 = a.trkBufA[bOff + 3].toDouble()
				val kp01 = a.trkBufA[bOff + 4].toDouble()
				val kp02 = a.trkBufA[bOff + 5].toDouble()
				val kp10 = a.trkBufA[bOff + 6].toDouble()
				val kp11 = a.trkBufA[bOff + 7].toDouble()
				val kp12 = a.trkBufA[bOff + 8].toDouble()
				val kp20 = a.trkBufA[bOff + 9].toDouble()
				val kp21 = a.trkBufA[bOff + 10].toDouble()
				val kp22 = a.trkBufA[bOff + 11].toDouble()
				val kc00 = a.trkBufB[bOff + 3].toDouble()
				val kc01 = a.trkBufB[bOff + 4].toDouble()
				val kc02 = a.trkBufB[bOff + 5].toDouble()
				val kc10 = a.trkBufB[bOff + 6].toDouble()
				val kc11 = a.trkBufB[bOff + 7].toDouble()
				val kc12 = a.trkBufB[bOff + 8].toDouble()
				val kc20 = a.trkBufB[bOff + 9].toDouble()
				val kc21 = a.trkBufB[bOff + 10].toDouble()
				val kc22 = a.trkBufB[bOff + 11].toDouble()

				// Rotational excitation (kFrob) gate matching OnlineTrackerPositionEstimator (zero-sqrt fast path)
				val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
				val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
				val kMaxSq = max(kpFrobSq, kcFrobSq)
				val kRamp = if (edgeIdx == 6 || edgeIdx == 7) {
					if (kMaxSq < 16.0) continue
					1.0
				} else {
					if (kMaxSq < 1.44) continue
					if (kMaxSq >= 7.84) {
						1.0
					} else {
						(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
							(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
					}
				}

				val a00 = cp * kp00 + sp * kp20
				val a01 = cp * kp01 + sp * kp21
				val a02 = cp * kp02 + sp * kp22
				val a03 = -(cc * kc00 + sc * kc20)
				val a04 = -(cc * kc01 + sc * kc21)
				val a05 = -(cc * kc02 + sc * kc22)
				val a10 = kp10
				val a11 = kp11
				val a12 = kp12
				val a13 = -kc10
				val a14 = -kc11
				val a15 = -kc12
				val a20 = -sp * kp00 + cp * kp20
				val a21 = -sp * kp01 + cp * kp21
				val a22 = -sp * kp02 + cp * kp22
				val a23 = -(-sc * kc00 + cc * kc20)
				val a24 = -(-sc * kc01 + cc * kc21)
				val a25 = -(-sc * kc02 + cc * kc22)

				val u0 = a.vec6B[0]
				val u1 = a.vec6B[1]
				val u2 = a.vec6B[2]
				val u3 = a.vec6B[3]
				val u4 = a.vec6B[4]
				val u5 = a.vec6B[5]
				val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
				val ry = yy - (a10 * u0 + a11 * u1 + a12 * u2 + a13 * u3 + a14 * u4 + a15 * u5)
				val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
				val rSq = rx * rx + ry * ry + rz * rz
				val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
				val rat = rSq / (dSc * dSc)
				val wt = (dtEff * kRamp) / (1.0 + rat * rat)

				a.vec6C[0] = a00
				a.vec6C[1] = a01
				a.vec6C[2] = a02
				a.vec6C[3] = a03
				a.vec6C[4] = a04
				a.vec6C[5] = a05
				accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yx, wt)
				a.vec6C[0] = a10
				a.vec6C[1] = a11
				a.vec6C[2] = a12
				a.vec6C[3] = a13
				a.vec6C[4] = a14
				a.vec6C[5] = a15
				accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yy, wt)
				a.vec6C[0] = a20
				a.vec6C[1] = a21
				a.vec6C[2] = a22
				a.vec6C[3] = a23
				a.vec6C[4] = a24
				a.vec6C[5] = a25
				accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yz, wt)
			}

			// Accumulate final iteration pure-window (G_data, rhs_data) before adding prior + ridge
			val isFinalIter = (it == STRAP_N_IRLS - 1)
			if (isFinalIter) {
				if (outG36 != null) {
					for (i in 0 until 36) outG36[outGOff + i] += a.mat6A[i]
				}
				if (outRhs6 != null) {
					for (i in 0 until 6) outRhs6[outRhsOff + i] += a.vec6A[i]
				}
			}
			for (i in 0 until 36) {
				a.mat6C[i] = a.mat6A[i] + if (usePrior) a.gRun[gPrOff + i] else 0.0
			}
			System.arraycopy(a.mat6C, 0, a.mat6D, 0, 36)
			for (i in 0 until 6) {
				a.mat6C[i * 6 + i] += STRAP_LAM
				a.vec6D[i] = a.vec6A[i] + (if (usePrior) a.rhsRun[uPrOff + i] else 0.0) + STRAP_LAM * uNom[uPrOff + i]
			}
			if (isFinalIter) {
				if (outG36 != null) {
					for (i in 0 until 36) a.gRun[gPrOff + i] += a.mat6A[i]
				}
				if (outRhs6 != null) {
					for (i in 0 until 6) a.rhsRun[uPrOff + i] += a.vec6A[i]
				}
			}
			if (!IkMath.solveSpdCholeskyInPlace(6, a.mat6C, a.vec6D, a.vec6B, a.mat6B)) {
				System.arraycopy(uNom, uPrOff, a.vec6B, 0, 6)
				break
			}
		}

		clampEdgeAnatomical(edgeIdx, a.vec6B)
		System.arraycopy(a.vec6B, 0, outU6, outUOff, 6)
		return cyclicJacobi6x6Eigenvalues(a.mat6D, 0, a.vec6C, a.mat6B)
	}

	/** Accumulates strictly exiting-slice Cauchy-4 `(G_exit, rhs_exit)` (zero overlap double-counting). */
	private fun accumulateExitingEdgeGram(
		a: Arena,
		edgeIdx: Int,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		mOff: Int,
		mLen: Int,
		uFullOff: Int,
	): Int {
		val p = EDGE_PARENT[edgeIdx]
		val c = EDGE_CHILD[edgeIdx]
		val gOff = edgeIdx * 36
		val rOff = edgeIdx * 6
		val u0 = a.uPass1[uFullOff + 0]
		val u1 = a.uPass1[uFullOff + 1]
		val u2 = a.uPass1[uFullOff + 2]
		val u3 = a.uPass1[uFullOff + 3]
		val u4 = a.uPass1[uFullOff + 4]
		val u5 = a.uPass1[uFullOff + 5]
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var count = 0
		a.mat6A.fill(0.0)
		a.vec6A.fill(0.0)
		for (j in 0 until nCache) {
			if ((j and 31) == 0 && checkAbortActiveNow()) return -1
			val i50 = j shl 1
			val fl = a.segFlags[segOff + i50].toInt()
			if ((fl and SFLAG_UPRIGHT_ACT) == 0 || (fl and SFLAG_EXIT_SLICE) == 0) continue
			val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
			val bOff = j * 12
			val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
			val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
			val cp = cos(thP)
			val sp = sin(thP)
			val cc = cos(thC)
			val sc = sin(thC)

			val apx0 = a.trkBufA[bOff + 0].toDouble()
			val apy = a.trkBufA[bOff + 1].toDouble()
			val apz0 = a.trkBufA[bOff + 2].toDouble()
			val acx0 = a.trkBufB[bOff + 0].toDouble()
			val acy = a.trkBufB[bOff + 1].toDouble()
			val acz0 = a.trkBufB[bOff + 2].toDouble()
			val yx = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
			val yy = acy - apy
			val yz = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)

			val kp00 = a.trkBufA[bOff + 3].toDouble()
			val kp01 = a.trkBufA[bOff + 4].toDouble()
			val kp02 = a.trkBufA[bOff + 5].toDouble()
			val kp10 = a.trkBufA[bOff + 6].toDouble()
			val kp11 = a.trkBufA[bOff + 7].toDouble()
			val kp12 = a.trkBufA[bOff + 8].toDouble()
			val kp20 = a.trkBufA[bOff + 9].toDouble()
			val kp21 = a.trkBufA[bOff + 10].toDouble()
			val kp22 = a.trkBufA[bOff + 11].toDouble()
			val kc00 = a.trkBufB[bOff + 3].toDouble()
			val kc01 = a.trkBufB[bOff + 4].toDouble()
			val kc02 = a.trkBufB[bOff + 5].toDouble()
			val kc10 = a.trkBufB[bOff + 6].toDouble()
			val kc11 = a.trkBufB[bOff + 7].toDouble()
			val kc12 = a.trkBufB[bOff + 8].toDouble()
			val kc20 = a.trkBufB[bOff + 9].toDouble()
			val kc21 = a.trkBufB[bOff + 10].toDouble()
			val kc22 = a.trkBufB[bOff + 11].toDouble()

			// Rotational excitation (kFrob) gate matching solveEdgeStrapFromCache (zero-sqrt fast path)
			val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
			val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
			val kMaxSq = max(kpFrobSq, kcFrobSq)
			val kRamp = if (edgeIdx == 6 || edgeIdx == 7) {
				if (kMaxSq < 16.0) continue
				1.0
			} else {
				if (kMaxSq < 1.44) continue
				if (kMaxSq >= 7.84) {
					1.0
				} else {
					(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
						(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
				}
			}
			count++

			val a00 = cp * kp00 + sp * kp20
			val a01 = cp * kp01 + sp * kp21
			val a02 = cp * kp02 + sp * kp22
			val a03 = -(cc * kc00 + sc * kc20)
			val a04 = -(cc * kc01 + sc * kc21)
			val a05 = -(cc * kc02 + sc * kc22)
			val a20 = -sp * kp00 + cp * kp20
			val a21 = -sp * kp01 + cp * kp21
			val a22 = -sp * kp02 + cp * kp22
			val a23 = -(-sc * kc00 + cc * kc20)
			val a24 = -(-sc * kc01 + cc * kc21)
			val a25 = -(-sc * kc02 + cc * kc22)

			val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
			val ry = yy - (kp10 * u0 + kp11 * u1 + kp12 * u2 - kc10 * u3 - kc11 * u4 - kc12 * u5)
			val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
			val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
			val rat = (rx * rx + ry * ry + rz * rz) / (dSc * dSc)
			val wt = (dtEff * kRamp) / (1.0 + rat * rat)

			a.vec6C[0] = a00
			a.vec6C[1] = a01
			a.vec6C[2] = a02
			a.vec6C[3] = a03
			a.vec6C[4] = a04
			a.vec6C[5] = a05
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yx, wt)
			a.vec6C[0] = kp10
			a.vec6C[1] = kp11
			a.vec6C[2] = kp12
			a.vec6C[3] = -kc10
			a.vec6C[4] = -kc11
			a.vec6C[5] = -kc12
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yy, wt)
			a.vec6C[0] = a20
			a.vec6C[1] = a21
			a.vec6C[2] = a22
			a.vec6C[3] = a23
			a.vec6C[4] = a24
			a.vec6C[5] = a25
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yz, wt)
		}
		for (i in 0 until 36) a.gExitNext[gOff + i] += a.mat6A[i]
		for (i in 0 until 6) a.rhsExitNext[rOff + i] += a.vec6A[i]
		return count
	}

	private fun resetWindowStrapQualityStats() {
		winTrkBpSqSum.fill(0.0)
		winTrkLoSqSum.fill(0.0)
		winTrkKfrobSum.fill(0.0)
		winTrkUpCnt.fill(0)
		winTrkExitKfrobSum.fill(0.0)
		winTrkExitUpCnt.fill(0)
		winEdgeRelRmsNum.fill(0.0)
		winEdgeRelRmsDen.fill(0.0)
		winEdgeRelRmsCnt.fill(0)
		winEdgeExitGateOk.fill(false)
		winEdgeStrapClean.fill(false)
	}

	/** Decays body/leg strap normal matrices (`E0..E5, E8`; `E6/E7` untouched) with `< 1e-20` FTZ flush. */
	private fun decayStrapGramBodyLegs(gArr: DoubleArray, rhsArr: DoubleArray, decay: Double) {
		for (e in 0 until NUM_EDGES_TOTAL) {
			if (e == 6 || e == 7) continue
			val gOff = e * 36
			val rOff = e * 6
			for (i in 0 until 36) {
				val v = gArr[gOff + i] * decay
				gArr[gOff + i] = if (abs(v) < 1e-20) 0.0 else v
			}
			for (i in 0 until 6) {
				val v = rhsArr[rOff + i] * decay
				rhsArr[rOff + i] = if (abs(v) < 1e-20) 0.0 else v
			}
		}
	}

	/**
	 * Accumulates per-tracker 25 Hz `kFrob` / low-band accel RMS (from hot `dstBuf`) and 50 Hz
	 * `[5.0, 14.0] Hz` zero-phase Butterworth bounce power (`LP(14 Hz) - LP(5 Hz)` from `ringImuAcc`,
	 * `0 B` Arena growth) once per active body/leg tracker (`0..6`) per segment on Pass 1.
	 */
	private fun accumulateTrackerQualityStatsForSeg(
		a: Arena,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		dtMed: Double,
		slot: Int,
		dstBuf: FloatArray,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		if (slot !in 0 until MOUNT_SLOTS || nSeg <= 0 || nCache <= 0) return true
		var loSq = 0.0
		var kfSum = 0.0
		var upCnt = 0
		var exKfSum = 0.0
		var exCnt = 0
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val fl = a.segFlags[segOff + (j shl 1)].toInt()
			if ((fl and SFLAG_UPRIGHT_ACT) == 0) continue
			val bOff = j * 12
			val ax = dstBuf[bOff + 0].toDouble()
			val ay = dstBuf[bOff + 1].toDouble()
			val az = dstBuf[bOff + 2].toDouble()
			loSq += ax * ax + ay * ay + az * az
			var kSq = 0.0
			for (m in 3 until 12) {
				val kv = dstBuf[bOff + m].toDouble()
				kSq += kv * kv
			}
			val kf = sqrt(kSq)
			kfSum += kf
			upCnt++
			if ((fl and SFLAG_EXIT_SLICE) != 0) {
				exKfSum += kf
				exCnt++
			}
		}
		winTrkLoSqSum[slot] += loSq
		winTrkKfrobSum[slot] += kfSum
		winTrkUpCnt[slot] += upCnt
		winTrkExitKfrobSum[slot] += exKfSum
		winTrkExitUpCnt[slot] += exCnt

		if (upCnt == 0 || nSeg < 8) return true
		val tauHi = 1.0 / (2.0 * PI * BOUNCE_BP_HI_HZ)
		val tauLo = 1.0 / (2.0 * PI * BOUNCE_BP_LO_HZ)
		val accSlotOff = slot * 3
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var bpSq = 0.0
		for (c in 0 until 3) {
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = a.ringImuAcc[ringIdx(segSeq0 + i) * 27 + accSlotOff + c].toDouble()
			}
			if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tauHi, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) {
				return false
			}
			var subStart = 0
			while (subStart < nSeg) {
				if (checkAbort(paced, epoch, startSeq)) return false
				var subEnd = subStart + 1
				var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
				while (subEnd < nSeg) {
					if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
					val dt = curT - prevT
					if (dt <= 0.0 || dt > GAP_RESET_S) break
					prevT = curT
					subEnd++
				}
				val m = subEnd - subStart
				if (m >= 8) {
					val pad = (3.0 * tauLo / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(MAX_PAD, m - 1))
					val nExt = m + 2 * pad
					val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
					val xFirst = a.ringImuAcc[ringIdx(segSeq0 + subStart) * 27 + accSlotOff + c].toDouble()
					for (i in 0 until pad) {
						val j = subStart + pad - i
						val rj = ringIdx(segSeq0 + j)
						val tj = a.ringTSec[rj] - t0Abs
						a.filtTExt[i] = tFirst - (tj - tFirst)
						a.filtXExt[i] = 2.0 * xFirst - a.ringImuAcc[rj * 27 + accSlotOff + c].toDouble()
					}
					for (i in 0 until m) {
						if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
						val ri = ringIdx(segSeq0 + subStart + i)
						a.filtTExt[pad + i] = a.ringTSec[ri] - t0Abs
						a.filtXExt[pad + i] = a.ringImuAcc[ri * 27 + accSlotOff + c].toDouble()
					}
					val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
					val xLast = a.ringImuAcc[ringIdx(segSeq0 + subEnd - 1) * 27 + accSlotOff + c].toDouble()
					for (i in 0 until pad) {
						val j = subEnd - 2 - i
						val rj = ringIdx(segSeq0 + j)
						val tj = a.ringTSec[rj] - t0Abs
						a.filtTExt[pad + m + i] = tLast + (tLast - tj)
						a.filtXExt[pad + m + i] = 2.0 * xLast - a.ringImuAcc[rj * 27 + accSlotOff + c].toDouble()
					}
					if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauLo, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) {
						return false
					}
					if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauLo, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) {
						return false
					}
					var ie = (subStart + 1) and 1.inv()
					while (ie < subEnd) {
						if ((ie and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
						if ((a.segFlags[segOff + ie].toInt() and SFLAG_UPRIGHT_ACT) != 0) {
							val bp = a.filtFwd[ie] - a.filtXExt[pad + (ie - subStart)]
							bpSq += bp * bp
						}
						ie += 2
					}
				}
				subStart = subEnd
			}
		}
		winTrkBpSqSum[slot] += bpSq
		return true
	}

	/**
	 * Accumulates unweighted `w_e = dtEff * kRamp` pure-window residual `rel_rms` numerator/denominator
	 * for `E0..E5` directly from hot `trkBufA`/`trkBufB` evaluated at the pure-window solution `uPure`
	 * (`lam = 2.0`, unbiased by decayed `gPrior`, matching Stage D `bgref_streaming_core.py`).
	 */
	private fun accumulateEdgeRelRmsForSeg(
		a: Arena,
		edgeIdx: Int,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		mOff: Int,
		mLen: Int,
	): Boolean {
		if (edgeIdx !in 0 until M4A_EDGE_COUNT || nCache < 12) return true
		val gOff = edgeIdx * 36
		val rOff = edgeIdx * 6
		for (r in 0 until 6) {
			val r6 = r * 6
			for (c in 0 until 6) {
				a.mat6A[r6 + c] = 0.5 * (a.gDataSeg[gOff + r6 + c] + a.gDataSeg[gOff + c * 6 + r])
			}
			a.mat6A[r6 + r] += M4A_FALLBACK_LAM
			a.vec6A[r] = a.rhsDataSeg[rOff + r] + M4A_FALLBACK_LAM * uNom[rOff + r]
		}
		if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
			clampEdgeAnatomical(edgeIdx, a.vec6B)
		} else {
			System.arraycopy(uNom, rOff, a.vec6B, 0, 6)
		}
		val u0 = a.vec6B[0]
		val u1 = a.vec6B[1]
		val u2 = a.vec6B[2]
		val u3 = a.vec6B[3]
		val u4 = a.vec6B[4]
		val u5 = a.vec6B[5]
		val p = EDGE_PARENT[edgeIdx]
		val c = EDGE_CHILD[edgeIdx]
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var num = 0.0
		var den = 0.0
		var selCnt = 0
		for (j in 0 until nCache) {
			if ((j and 31) == 0 && checkAbortActiveNow()) return false
			val i50 = j shl 1
			if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) == 0) continue
			val bOff = j * 12
			val kp00 = a.trkBufA[bOff + 3].toDouble()
			val kp01 = a.trkBufA[bOff + 4].toDouble()
			val kp02 = a.trkBufA[bOff + 5].toDouble()
			val kp10 = a.trkBufA[bOff + 6].toDouble()
			val kp11 = a.trkBufA[bOff + 7].toDouble()
			val kp12 = a.trkBufA[bOff + 8].toDouble()
			val kp20 = a.trkBufA[bOff + 9].toDouble()
			val kp21 = a.trkBufA[bOff + 10].toDouble()
			val kp22 = a.trkBufA[bOff + 11].toDouble()
			val kc00 = a.trkBufB[bOff + 3].toDouble()
			val kc01 = a.trkBufB[bOff + 4].toDouble()
			val kc02 = a.trkBufB[bOff + 5].toDouble()
			val kc10 = a.trkBufB[bOff + 6].toDouble()
			val kc11 = a.trkBufB[bOff + 7].toDouble()
			val kc12 = a.trkBufB[bOff + 8].toDouble()
			val kc20 = a.trkBufB[bOff + 9].toDouble()
			val kc21 = a.trkBufB[bOff + 10].toDouble()
			val kc22 = a.trkBufB[bOff + 11].toDouble()
			val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
			val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
			val kMaxSq = max(kpFrobSq, kcFrobSq)
			if (kMaxSq < 1.44) continue
			val kRamp = if (kMaxSq >= 7.84) {
				1.0
			} else {
				(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
					(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
			}
			val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
			val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
			val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
			val cp = cos(thP)
			val sp = sin(thP)
			val cc = cos(thC)
			val sc = sin(thC)
			val apx0 = a.trkBufA[bOff + 0].toDouble()
			val apy = a.trkBufA[bOff + 1].toDouble()
			val apz0 = a.trkBufA[bOff + 2].toDouble()
			val acx0 = a.trkBufB[bOff + 0].toDouble()
			val acy = a.trkBufB[bOff + 1].toDouble()
			val acz0 = a.trkBufB[bOff + 2].toDouble()
			val yx = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
			val yy = acy - apy
			val yz = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)
			val a00 = cp * kp00 + sp * kp20
			val a01 = cp * kp01 + sp * kp21
			val a02 = cp * kp02 + sp * kp22
			val a03 = -(cc * kc00 + sc * kc20)
			val a04 = -(cc * kc01 + sc * kc21)
			val a05 = -(cc * kc02 + sc * kc22)
			val a20 = -sp * kp00 + cp * kp20
			val a21 = -sp * kp01 + cp * kp21
			val a22 = -sp * kp02 + cp * kp22
			val a23 = -(-sc * kc00 + cc * kc20)
			val a24 = -(-sc * kc01 + cc * kc21)
			val a25 = -(-sc * kc02 + cc * kc22)
			val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
			val ry = yy - (kp10 * u0 + kp11 * u1 + kp12 * u2 - kc10 * u3 - kc11 * u4 - kc12 * u5)
			val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
			val w = dtEff * kRamp
			num += w * (rx * rx + ry * ry + rz * rz)
			den += w * (yx * yx + yy * yy + yz * yz)
			selCnt++
		}
		winEdgeRelRmsNum[edgeIdx] += num
		winEdgeRelRmsDen[edgeIdx] += den
		winEdgeRelRmsCnt[edgeIdx] += selCnt
		return true
	}

	/**
	 * Finalizes per-edge M3 exiting EIV/bounce gates (`E0..E5, E8`; `E6/E7` untouched) and M4a
	 * pure-window `uWinBg` + `windowStrapClean` (`E0..E5` ONLY) outside locks (`0 B` alloc).
	 * Uses free scratch `a.vec9A..D` (`vec9E..J` mounting state preserved untouched).
	 */
	private fun finalizeWindowStrapMetricsAndM4a(
		a: Arena,
		winEpochDurS: Double,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		epoch: Long,
		paced: Boolean,
		startSeq: Long,
	): Boolean {
		winEpochDurSec = winEpochDurS
		for (k in 0 until NUM_IMUS) {
			if (k < MOUNT_SLOTS && winTrkUpCnt[k] >= 12) {
				val invN = 1.0 / winTrkUpCnt[k]
				val bpRms = sqrt(max(0.0, winTrkBpSqSum[k] * invN))
				val loRms = sqrt(max(0.0, winTrkLoSqSum[k] * invN))
				a.vec9A[k] = bpRms
				a.vec9B[k] = bpRms / max(loRms, 0.15)
				a.vec9C[k] = winTrkKfrobSum[k] * invN
			} else {
				a.vec9A[k] = 0.0
				a.vec9B[k] = 0.0
				a.vec9C[k] = 0.0
			}
			a.vec9D[k] = if (k < MOUNT_SLOTS && winTrkExitUpCnt[k] >= 8) {
				winTrkExitKfrobSum[k] / winTrkExitUpCnt[k]
			} else {
				0.0
			}
		}

		for (e in 0 until NUM_EDGES_TOTAL) {
			if (checkAbortNow(paced, epoch, startSeq)) return false
			winEdgeExitGateOk[e] = false
			winEdgeStrapClean[e] = false
			System.arraycopy(uNom, e * 6, winEdgeUWin, e * 6, 6)
			if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) continue
			if (e == 6 || e == 7) {
				// Keep E6/E7 arms untouched for M3 exiting prior and excluded from M4a re-anchor
				winEdgeExitGateOk[e] = true
				continue
			}
			val p = EDGE_PARENT[e]
			val c = EDGE_CHILD[e]
			val isTorso = (e == 0 || e == 1 || e == 8)
			val bpLim = if (isTorso) M4A_BOUNCE_RMS_TORSO_MAX else M4A_BOUNCE_RMS_LEG_MAX
			val bpMax = max(a.vec9A[p], a.vec9A[c])
			val brMax = max(a.vec9B[p], a.vec9B[c])
			val bounceOk = bpMax <= bpLim && brMax <= M4A_BOUNCE_RATIO_MAX
			val exitKfrob = 0.5 * (a.vec9D[p] + a.vec9D[c])
			winEdgeExitGateOk[e] = bounceOk && (exitKfrob >= M4A_MIN_MEAN_KFROB)

			if (e !in 0 until M4A_EDGE_COUNT) continue
			val gOff = e * 36
			val rOff = e * 6
			val minEigWin = cyclicJacobi6x6Eigenvalues(a.gDataSeg, gOff, a.vec6C, a.mat6B)
			val meanKfrob = 0.5 * (a.vec9C[p] + a.vec9C[c])
			val relRms = if (winEdgeRelRmsCnt[e] >= 8 && winEdgeRelRmsDen[e] > 1e-9) {
				sqrt(max(0.0, winEdgeRelRmsNum[e] / max(winEdgeRelRmsDen[e], 1e-12)))
			} else {
				1.0
			}
			val relLim = if (e == 0) M4A_MAX_REL_RMS_E0 else M4A_MAX_REL_RMS
			val slipClean = !a.segSlipFound[p] && !a.segSlipFound[c]
			val clean = (winEpochDurS >= M4A_MIN_WINDOW_DUR_S) &&
				slipClean &&
				bounceOk &&
				(minEigWin >= M4A_MIN_EIG_WIN) &&
				(meanKfrob >= M4A_MIN_MEAN_KFROB) &&
				(relRms <= relLim)

			// Anchor pure-window solve weakly at lam=20 toward frozen uOnlineHat when locked for this edge
			// (exact Stage D M4a_on50); fallback to lam=2 toward uNom if edge is unlocked or no snapshot supplied yet.
			val useFrozenAnchor = snapHasFrozenOnlineU && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
			val anchorArr = if (useFrozenAnchor) snapFrozenOnlineU else uNom
			val lam = if (useFrozenAnchor) STRAP_LAM else M4A_FALLBACK_LAM
			for (r in 0 until 6) {
				val r6 = r * 6
				for (col in 0 until 6) {
					a.mat6A[r6 + col] = 0.5 * (a.gDataSeg[gOff + r6 + col] + a.gDataSeg[gOff + col * 6 + r])
				}
				a.mat6A[r6 + r] += lam
				a.vec6A[r] = a.rhsDataSeg[rOff + r] + lam * anchorArr[rOff + r]
			}
			if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
				var allFinite = true
				for (i in 0 until 6) {
					if (!a.vec6B[i].isFinite()) {
						allFinite = false
						break
					}
				}
				if (allFinite) {
					clampEdgeAnatomical(e, a.vec6B)
					System.arraycopy(a.vec6B, 0, winEdgeUWin, rOff, 6)
					winEdgeStrapClean[e] = clean
				} else {
					System.arraycopy(anchorArr, rOff, winEdgeUWin, rOff, 6)
				}
			} else {
				System.arraycopy(anchorArr, rOff, winEdgeUWin, rOff, 6)
			}
		}
		return true
	}

	/** Zero-alloc 3-DOF CHEST->HMD lever-arm solver using `trkBufA` (CHEST=2) + `hmdAhf`. */
	private fun solveChestHeadUFromCache(
		a: Arena,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		useAlign: Boolean,
		mOff: Int,
		mLen: Int,
		outUCh3: DoubleArray,
	): Boolean {
		val lamCh = max(STRAP_LAM, 120.0)
		var u0 = uChNom[0]
		var u1 = uChNom[1]
		var u2 = uChNom[2]
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		for (it in 0 until STRAP_N_IRLS) {
			a.vec9A.fill(0.0) // 3x3 G3
			a.vec9B[0] = 0.0
			a.vec9B[1] = 0.0
			a.vec9B[2] = 0.0
			for (j in 0 until nCache) {
				if ((j and 31) == 0 && checkAbortActiveNow()) return false
				val i50 = j shl 1
				if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) == 0) continue
				val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
				val bOff = j * 12
				var ax = a.trkBufA[bOff + 0].toDouble()
				val ay = a.trkBufA[bOff + 1].toDouble()
				var az = a.trkBufA[bOff + 2].toDouble()
				var c2 = 1.0
				var s2 = 0.0
				if (useAlign) {
					val th2 = interpGridYawRad(a, mOff, mLen, a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs, 2)
					c2 = cos(th2)
					s2 = sin(th2)
					val nax = c2 * ax + s2 * az
					val naz = -s2 * ax + c2 * az
					ax = nax
					az = naz
				}
				val yx = a.hmdAhf[j * 3 + 0].toDouble() - ax
				val yy = a.hmdAhf[j * 3 + 1].toDouble() - ay
				val yz = a.hmdAhf[j * 3 + 2].toDouble() - az
				val k00 = a.trkBufA[bOff + 3].toDouble()
				val k01 = a.trkBufA[bOff + 4].toDouble()
				val k02 = a.trkBufA[bOff + 5].toDouble()
				val k10 = a.trkBufA[bOff + 6].toDouble()
				val k11 = a.trkBufA[bOff + 7].toDouble()
				val k12 = a.trkBufA[bOff + 8].toDouble()
				val k20 = a.trkBufA[bOff + 9].toDouble()
				val k21 = a.trkBufA[bOff + 10].toDouble()
				val k22 = a.trkBufA[bOff + 11].toDouble()
				val a00 = c2 * k00 + s2 * k20
				val a01 = c2 * k01 + s2 * k21
				val a02 = c2 * k02 + s2 * k22
				val a20 = -s2 * k00 + c2 * k20
				val a21 = -s2 * k01 + c2 * k21
				val a22 = -s2 * k02 + c2 * k22
				val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2)
				val ry = yy - (k10 * u0 + k11 * u1 + k12 * u2)
				val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2)
				val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
				val rat = (rx * rx + ry * ry + rz * rz) / (dSc * dSc)
				val wt = dtEff / (1.0 + rat * rat)
				accumulateRank13(a.vec9A, a.vec9B, a00, a01, a02, yx, wt)
				accumulateRank13(a.vec9A, a.vec9B, k10, k11, k12, yy, wt)
				accumulateRank13(a.vec9A, a.vec9B, a20, a21, a22, yz, wt)
			}
			a.vec9A[0] += lamCh
			a.vec9A[4] += lamCh
			a.vec9A[8] += lamCh
			a.vec9B[0] += lamCh * uChNom[0]
			a.vec9B[1] += lamCh * uChNom[1]
			a.vec9B[2] += lamCh * uChNom[2]
			if (!IkMath.solveSpdCholeskyInPlace(3, a.vec9A, a.vec9B, a.vec9C, a.vec9D)) {
				u0 = uChNom[0]
				u1 = uChNom[1]
				u2 = uChNom[2]
				break
			}
			u0 = a.vec9C[0]
			u1 = a.vec9C[1]
			u2 = a.vec9C[2]
		}
		val nrm = sqrt(u0 * u0 + u1 * u1 + u2 * u2)
		if (nrm > 0.45 && nrm > 1e-12) {
			val s = 0.45 / nrm
			u0 *= s
			u1 *= s
			u2 *= s
		}
		outUCh3[0] = u0
		outUCh3[1] = u1
		outUCh3[2] = u2
		return true
	}

	private fun accumulateRank1(g36: DoubleArray, rhs6: DoubleArray, row6: DoubleArray, y: Double, wt: Double) {
		for (r in 0 until 6) {
			val wr = wt * row6[r]
			rhs6[r] += wr * y
			val rOff = r * 6
			for (c in r until 6) {
				val v = wr * row6[c]
				g36[rOff + c] += v
				if (c != r) g36[c * 6 + r] += v
			}
		}
	}

	private fun accumulateRank13(g9: DoubleArray, rhs3: DoubleArray, a0: Double, a1: Double, a2: Double, y: Double, wt: Double) {
		val w0 = wt * a0
		val w1 = wt * a1
		val w2 = wt * a2
		rhs3[0] += w0 * y
		rhs3[1] += w1 * y
		rhs3[2] += w2 * y
		g9[0] += w0 * a0
		g9[1] += w0 * a1
		g9[2] += w0 * a2
		g9[3] += w1 * a0
		g9[4] += w1 * a1
		g9[5] += w1 * a2
		g9[6] += w2 * a0
		g9[7] += w2 * a1
		g9[8] += w2 * a2
	}

	private fun clampEdgeAnatomical(e: Int, u6: DoubleArray) {
		val frac = 0.15
		when (e) {
			0 -> {
				u6[1] = u6[1].coerceIn(-0.02, boneHipLen)
				u6[4] = min(u6[4], 0.02)
			}

			1, EDGE_HIP_CHEST_DIRECT -> {
				u6[1] = max(u6[1], -0.02)
				u6[4] = min(u6[4], -frac * boneLCh)
			}

			2, 3 -> {
				u6[4] = max(u6[4], frac * boneUpperLegLen)
			}

			4, 5 -> {
				u6[1] = min(u6[1], -frac * boneUpperLegLen)
				u6[4] = max(u6[4], frac * boneLowerLegLen)
			}

			6, 7 -> {
				u6[4] = max(u6[4], frac * boneUpperArmLen)
			}
		}
		val np = sqrt(u6[0] * u6[0] + u6[1] * u6[1] + u6[2] * u6[2])
		if (np > 0.35 && np > 1e-12) {
			val s = 0.35 / np
			u6[0] *= s
			u6[1] *= s
			u6[2] *= s
		}
		val nc = sqrt(u6[3] * u6[3] + u6[4] * u6[4] + u6[5] * u6[5])
		if (nc > 0.45 && nc > 1e-12) {
			val s = 0.45 / nc
			u6[3] *= s
			u6[4] *= s
			u6[5] *= s
		}
	}

	private fun cacheStepDt(a: Arena, segSeq0: Long, nSeg: Int, j: Int): Double {
		val i0 = j shl 1
		val i1 = min(nSeg - 1, i0 + 2)
		val dt = if (i1 > i0) a.ringTSec[ringIdx(segSeq0 + i1)] - a.ringTSec[ringIdx(segSeq0 + i0)] else 0.04
		return dt.coerceIn(1e-4, 0.25)
	}

	/** Optional quality-gated `cal_edge_yaw` extraction on an already-cached edge pair. */
	private fun computeCalEdgeYawFromCache(
		a: Arena,
		edgeIdx: Int,
		segOff: Int,
		segSeq0: Long,
		nSeg: Int,
		nCache: Int,
		durS: Double,
		u6Off: Int,
	) {
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		val calEndS = min(CAL_WINDOW_MAX_S, max(20.0, 0.45 * durS))
		val u0 = a.uPass1[u6Off + 0]
		val u1 = a.uPass1[u6Off + 1]
		val u2 = a.uPass1[u6Off + 2]
		val u3 = a.uPass1[u6Off + 3]
		val u4 = a.uPass1[u6Off + 4]
		val u5 = a.uPass1[u6Off + 5]
		var nCal = 0
		var jEnd = 0
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbortActive()) return
			val i50 = j shl 1
			val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			if (tRel > calEndS) break
			jEnd = j + 1
			if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) != 0) nCal++
		}
		if (nCal < 40) return
		val stride = max(1, (nCal + HUBER_CAP - 1) / HUBER_CAP)
		var cnt = 0
		var seen = 0
		for (j in 0 until jEnd) {
			if ((j and 63) == 0 && checkAbortActive()) return
			val i50 = j shl 1
			if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) == 0) continue
			if ((seen++ % stride) != 0) continue
			if (cnt >= HUBER_CAP) break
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
		huber2dYawAlign3Out(
			a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
			a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0 / stride.toDouble(), a.vec9A,
		)
		val minCalInf = (12.0 * (nCal / 25.0)).coerceIn(120.0, 180.0)
		if (a.vec9A[1] >= minCalInf && a.vec9A[2] >= 0.80) {
			a.calEdgeYaw[edgeIdx] = a.vec9A[0]
			a.calEdgeLocked[edgeIdx] = true
		}
	}

	// -------------------------------------------------------------------------
	// Spatial 9x9 S^1 Factor Graph, Edge Streaming, Fix A & Fix B
	// -------------------------------------------------------------------------

	private fun markHipWindowRmsGate(a: Arena, segOff: Int, segSeq0: Long, nCache: Int, mOff: Int, mLen: Int) {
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
			var j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - WIN_HALF_S)
			while (j < nCache) {
				if ((j and 63) == 0 && checkAbortActive()) return
				val i50 = j shl 1
				val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
				if (tr > tc + WIN_HALF_S) break
				val fl = a.segFlags[segOff + i50].toInt()
				nWin++
				if ((fl and SFLAG_SIT) != 0) nSit++
				if ((fl and SFLAG_KNEEL) != 0) nKneel++
				if ((fl and SFLAG_LIE) != 0) nLie++
				if ((fl and SFLAG_UPRIGHT_ACT) != 0) {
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
			val dOff = gm * GRID_DIAG32_STRIDE
			val invN = if (nWin > 0) 1.0f / nWin.toFloat() else 0.0f
			a.gridDiag32[dOff + GD_UP_F] = nUp * invN
			a.gridDiag32[dOff + GD_SIT_F] = nSit * invN
			a.gridDiag32[dOff + GD_KNEEL_F] = nKneel * invN
			a.gridDiag32[dOff + GD_LIE_F] = nLie * invN
			var pass = 0
			if (nWin >= 5 && nUp >= 6 && (nUp * invN) >= 0.45f) {
				val acRms = sqrt(sumA2 / nUp)
				val ayRms = sqrt(sumAy2 / nUp)
				val axzRms = sqrt(sumAxz2 / nUp)
				if (acRms in 0.16..2.40 && ayRms <= 2.0 * max(axzRms, 0.05)) {
					pass = 1
				}
			}
			a.gridByte[gm * GRID_BYTE_STRIDE + GB_HIP_OK] = pass.toByte()
		}
	}

	private fun extractEdgeWindowObsFromCache(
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
				val oOff = (mOff + lm) * GRID_OBS_STRIDE
				a.gridObs[oOff + GOBS_DNET + edgeIdx] = 0.0
				a.gridObs[oOff + GOBS_INFE + edgeIdx] = 0.0
				a.gridObs[oOff + GOBS_RE + edgeIdx] = 0.0
			}
			return true
		}
		val calYaw = if (applyCalDebias && a.calEdgeLocked[edgeIdx]) a.calEdgeYaw[edgeIdx] else 0.0
		for (lm in 0 until mLen) {
			if (checkAbortActiveNow()) return false
			val gm = mOff + lm
			val oOff = gm * GRID_OBS_STRIDE
			if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_HIP_OK].toInt() == 0) {
				a.gridObs[oOff + GOBS_DNET + edgeIdx] = 0.0
				a.gridObs[oOff + GOBS_INFE + edgeIdx] = 0.0
				a.gridObs[oOff + GOBS_RE + edgeIdx] = 0.0
				continue
			}
			val tc = a.gridTG[gm]
			var cnt = 0
			var j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - WIN_HALF_S)
			while (j < nCache && cnt < HUBER_CAP) {
				if ((j and 63) == 0 && checkAbortActive()) return false
				val i50 = j shl 1
				val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
				if (tr > tc + WIN_HALF_S) break
				if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) != 0) {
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
			huber2dYawAlign3Out(
				a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
				a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0, a.vec9A,
			)
			a.gridObs[oOff + GOBS_DNET + edgeIdx] = IkMath.wrapRad(a.vec9A[0] - calYaw)
			a.gridObs[oOff + GOBS_INFE + edgeIdx] = a.vec9A[1]
			a.gridObs[oOff + GOBS_RE + edgeIdx] = a.vec9A[2]
		}
		return true
	}

	private fun extractChestWindowObsFromCache(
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
			val oOff = gm * GRID_OBS_STRIDE
			val bOff = gm * GRID_BYTE_STRIDE
			if (a.gridByte[bOff + GB_HIP_OK].toInt() == 0) {
				a.gridByte[bOff + GB_WIN_ACT] = 0
				a.gridObs[oOff + GOBS_DCH] = 0.0
				a.gridObs[oOff + GOBS_INFCH] = 0.0
				a.gridObs[oOff + GOBS_RCH] = 0.0
				continue
			}
			// Torso coherence gate across active {E0, E1, E8} with inf >= 20 (exclude E0/E1 on 6T)
			var torsoCnt = 0
			var torsoMinR = 1.0
			for (te in TORSO_CHECK_EDGES) {
				if (mode6T && (te == 0 || te == 1)) continue
				if (a.gridObs[oOff + GOBS_INFE + te] >= 20.0) {
					torsoCnt++
					torsoMinR = min(torsoMinR, a.gridObs[oOff + GOBS_RE + te])
				}
			}
			if (torsoCnt >= 2 && torsoMinR < 0.70) {
				a.gridByte[bOff + GB_WIN_ACT] = 0
				continue
			}
			a.gridByte[bOff + GB_WIN_ACT] = 1
			val tc = a.gridTG[gm]
			var cnt = 0
			var j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - WIN_HALF_S)
			while (j < nCache && cnt < HUBER_CAP) {
				if ((j and 63) == 0 && checkAbortActive()) return false
				val i50 = j shl 1
				val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
				if (tr > tc + WIN_HALF_S) break
				if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) != 0 &&
					a.trkBufB[COM_WHMD_OFF + j] <= 180.0f
				) {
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
				j++
			}
			var effD = 0.0
			var effI = 0.0
			var effR = 0.0
			if (cnt >= 5) {
				huber2dYawAlign3Out(
					a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
					a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0, a.vec9A,
				)
				val dch = a.vec9A[0]
				val ich = a.vec9A[1]
				val rch = a.vec9A[2]
				// CoM [0.25, 0.90] Hz anchor fusion from trkBufB
				var cntC = 0
				j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - WIN_HALF_S)
				while (j < nCache && cntC < HUBER_CAP) {
					if ((j and 63) == 0 && checkAbortActive()) return false
					val i50 = j shl 1
					val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
					if (tr > tc + WIN_HALF_S) break
					if ((a.segFlags[segOff + i50].toInt() and SFLAG_UPRIGHT_ACT) != 0 &&
						a.trkBufB[COM_WHMD_OFF + j] <= 180.0f
					) {
						a.huberTx[cntC] = a.trkBufB[j * 3 + 0].toDouble()
						a.huberTz[cntC] = a.trkBufB[j * 3 + 2].toDouble()
						a.huberSx[cntC] = a.trkBufB[COM_ACH_OFF + j * 3 + 0].toDouble()
						a.huberSz[cntC] = a.trkBufB[COM_ACH_OFF + j * 3 + 2].toDouble()
						cntC++
					}
					j++
				}
				huber2dYawAlign3Out(
					a.huberTx, a.huberTz, a.huberSx, a.huberSz, cntC,
					a.huberActIdx, a.huberW, 0.15, 6, 0.10, 1.0, a.vec9B,
				)
				val dcom = a.vec9B[0]
				val icom = a.vec9B[1]
				val rcom = a.vec9B[2]
				effD = dch
				effI = ich
				effR = rch
				if (icom >= 15.0 && rcom >= 0.90) {
					val wl = 2.0 * icom
					if (ich >= 0.5 * MIN_EDGE_INFO_BG) {
						val diffDeg = abs(IkMath.wrapDeg((dcom - dch) * RAD_TO_DEG))
						if (diffDeg <= 12.0) {
							effD = IkMath.wrapRad(dch + (wl / (ich + wl)) * IkMath.wrapRad(dcom - dch))
							effI = ich + wl
						}
					} else if (rcom >= 0.94 && icom >= 25.0) {
						effD = dcom
						effI = wl
						effR = rcom
					}
				}
			}
			a.gridObs[oOff + GOBS_DCH] = effD
			a.gridObs[oOff + GOBS_INFCH] = effI
			a.gridObs[oOff + GOBS_RCH] = effR
		}
		return true
	}

	/**
	 * Streams the 4 cache-reusing edge groups (11 tracker passes instead of 18!) to solve strap `u`
	 * and populate `gridObs` for either Pass 0 (`passIdx == 0`) or Pass 1 (`passIdx == 1`).
	 */
	private fun runEdgeGroupsForPass(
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
		val skipUnlockedBodyInCalWindow = doComputeCal && (durS <= CAL_WINDOW_MAX_S)
		var exitFrames = 0
		var segTrkStatsMask = 0

		// Group 1: parent HIP=0 in trkBufA -> E0(0,1), E2(0,3), E3(0,4), E8(0,2)
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, 0, a.trkBufA, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && (segTrkStatsMask and 1) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, 0, a.trkBufA, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or 1
		}
		if (passIdx == 0) markHipWindowRmsGate(a, segOff, segSeq0, nCache, mOff, mLen)
		for (e in GROUP1_EDGES) {
			if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
				clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
				continue
			}
			val child = EDGE_CHILD[e]
			if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
			if (passIdx == 1 && child < MOUNT_SLOTS && (segTrkStatsMask and (1 shl child)) == 0) {
				if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
				segTrkStatsMask = segTrkStatsMask or (1 shl child)
			}
			val eig = solveEdgeStrapFromCache(
				a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
				uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			)
			if (eig < 0.0) return -1
			if (passIdx == 1) {
				a.segMinEig[e] = eig
				if (e < M4A_EDGE_COUNT && !accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
				if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6)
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
				val eig = solveEdgeStrapFromCache(
					a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
					uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
				)
				if (eig < 0.0) return -1
				if (passIdx == 1) {
					a.segMinEig[e] = eig
					if (!accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
					if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6)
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
		for (e in GROUP2_CHEST_PARENT_EDGES) {
			if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
				clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
				continue
			}
			val child = EDGE_CHILD[e]
			if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
			val eig = solveEdgeStrapFromCache(
				a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
				uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			)
			if (eig < 0.0) return -1
			if (passIdx == 1) {
				a.segMinEig[e] = eig
				if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6)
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
		for (e in LEG_EDGES) {
			val pSlot = EDGE_PARENT[e]
			val cSlot = EDGE_CHILD[e]
			if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, pSlot, a.trkBufA, epoch, paced, startSeq)) return -1
			if (passIdx == 1 && pSlot < MOUNT_SLOTS && (segTrkStatsMask and (1 shl pSlot)) == 0) {
				if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, pSlot, a.trkBufA, epoch, paced, startSeq)) return -1
				segTrkStatsMask = segTrkStatsMask or (1 shl pSlot)
			}
			if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, cSlot, a.trkBufB, epoch, paced, startSeq)) return -1
			if (passIdx == 1 && cSlot < MOUNT_SLOTS && (segTrkStatsMask and (1 shl cSlot)) == 0) {
				if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, cSlot, a.trkBufB, epoch, paced, startSeq)) return -1
				segTrkStatsMask = segTrkStatsMask or (1 shl cSlot)
			}
			val eig = solveEdgeStrapFromCache(
				a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
				uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			)
			if (eig < 0.0) return -1
			if (passIdx == 1) {
				a.segMinEig[e] = eig
				if (!accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
				if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6)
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
	private fun solveSpatialFactorGraph(
		a: Arena,
		gm: Int,
		calArmL: Boolean,
		calArmR: Boolean,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	) {
		val oOff = gm * GRID_OBS_STRIDE
		val wOff = gm * GRID_LOCW_STRIDE
		val vOff = gm * GRID_VEC64_STRIDE
		val bOff = gm * GRID_BYTE_STRIDE
		for (i in 0 until GRID_LOCW_STRIDE) a.gridLocW[wOff + i] = 0.0
		for (k in 0 until NUM_IMUS) {
			a.gridVec64[vOff + GV_THLOC + k] = 0.0
			a.gridByte[bOff + GB_OBSLOC + k] = 0
		}
		if (a.gridByte[bOff + GB_WIN_ACT].toInt() == 0) return

		val infCh = a.gridObs[oOff + GOBS_INFCH]
		val rCh = a.gridObs[oOff + GOBS_RCH]
		val dChNet = a.gridObs[oOff + GOBS_DCH]
		if (infCh < 0.5 * MIN_EDGE_INFO_BG || rCh < 0.72) return

		val qCh = max(0.15, (min(0.999, rCh) - 0.50) / 0.50)
		val varCh = (
			(1.5 * DEG_TO_RAD) *
				(1.5 * DEG_TO_RAD) +
				(180.0 / max(infCh, 1.0)) *
				(2.2 * DEG_TO_RAD) *
				(2.2 * DEG_TO_RAD)
			) /
			(qCh * qCh) *
			OVERLAP_DIV
		val wCh = 1.0 / varCh

		// Edge weights & eligibility
		for (e in 0 until NUM_EDGES_TOTAL) {
			a.vec9A[e] = 0.0 // wEdge
			if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) continue
			if ((e == 6 && !calArmL) || (e == 7 && !calArmR)) continue
			val ie = a.gridObs[oOff + GOBS_INFE + e]
			val re = a.gridObs[oOff + GOBS_RE + e]
			if (ie >= MIN_EDGE_INFO_BG && re >= 0.70) {
				val qr = max(0.10, (min(0.999, re) - 0.50) / 0.50)
				val varE = (
					(1.2 * DEG_TO_RAD) *
						(1.2 * DEG_TO_RAD) +
						(300.0 / max(ie, 1.0)) *
						(2.0 * DEG_TO_RAD) *
						(2.0 * DEG_TO_RAD)
					) /
					(qr * qr) *
					OVERLAP_DIV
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

		for (step in 0 until NUM_IMUS) {
			var uBest = -1
			var vBest = 0.0
			for (k in 0 until NUM_IMUS) {
				if ((visitedMask and (1 shl k)) == 0 && bestBot[k] > vBest) {
					vBest = bestBot[k]
					uBest = k
				}
			}
			if (uBest < 0) break
			visitedMask = visitedMask or (1 shl uBest)
			for (e in 0 until NUM_EDGES_TOTAL) {
				if (a.vec9A[e] <= 0.0) continue
				val p = EDGE_PARENT[e]
				val c = EDGE_CHILD[e]
				val cand = min(vBest, a.gridObs[oOff + GOBS_INFE + e])
				val dn = a.gridObs[oOff + GOBS_DNET + e]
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
		val deltaC = 7.0 * DEG_TO_RAD
		val invDeltaC = 1.0 / deltaC
		val invChScale = 1.0 / (10.0 * DEG_TO_RAD)
		for (it in 0 until 8) {
			a.mat9A.fill(0.0)
			a.vec9D.fill(0.0) // rhs
			for (k in 0 until NUM_IMUS) {
				if ((nodeOkMask and (1 shl k)) == 0) a.mat9A[k * 9 + k] = 1.0
			}
			val resCh = IkMath.wrapRad(th[2] - dChNet)
			val uCh = resCh * invChScale
			val wc = wCh / (1.0 + uCh * uCh)
			a.mat9A[2 * 9 + 2] += wc
			a.vec9D[2] -= wc * resCh
			for (e in 0 until NUM_EDGES_TOTAL) {
				val we = a.vec9A[e]
				if (we <= 0.0) continue
				val p = EDGE_PARENT[e]
				val c = EDGE_CHILD[e]
				if ((nodeOkMask and (1 shl p)) == 0 || (nodeOkMask and (1 shl c)) == 0) continue
				val res = IkMath.wrapRad(th[c] - th[p] - a.gridObs[oOff + GOBS_DNET + e])
				val u = res * invDeltaC
				val rw = we / (1.0 + u * u)
				a.mat9A[c * 9 + c] += rw
				a.mat9A[p * 9 + p] += rw
				a.mat9A[p * 9 + c] -= rw
				a.mat9A[c * 9 + p] -= rw
				a.vec9D[c] -= rw * res
				a.vec9D[p] += rw * res
			}
			for (k in 0 until NUM_IMUS) a.mat9A[k * 9 + k] += 1e-9
			if (!IkMath.solveSpdCholeskyInPlace(9, a.mat9A, a.vec9D, a.vec9E, a.mat9B)) break
			var maxDx = 0.0
			for (k in 0 until NUM_IMUS) {
				if ((nodeOkMask and (1 shl k)) != 0) {
					val dx = a.vec9E[k].coerceIn(-0.35, 0.35)
					th[k] = IkMath.wrapRad(th[k] + dx)
					maxDx = max(maxDx, abs(dx))
				}
			}
			if (maxDx < 1e-6) break
		}

		// Store final thetaLoc and exact 10 Cauchy weights
		for (k in 0 until NUM_IMUS) {
			a.gridVec64[vOff + GV_THLOC + k] = th[k]
			a.gridByte[bOff + GB_OBSLOC + k] = if ((nodeOkMask and (1 shl k)) != 0) 1 else 0
		}
		val resChF = IkMath.wrapRad(th[2] - dChNet)
		val uChF = resChF * invChScale
		a.gridLocW[wOff + 0] = wCh / (1.0 + uChF * uChF)
		for (e in 0 until NUM_EDGES_TOTAL) {
			val we = a.vec9A[e]
			val p = EDGE_PARENT[e]
			val c = EDGE_CHILD[e]
			if (we > 0.0 && (nodeOkMask and (1 shl p)) != 0 && (nodeOkMask and (1 shl c)) != 0) {
				val res = IkMath.wrapRad(th[c] - th[p] - a.gridObs[oOff + GOBS_DNET + e])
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
	private fun computeRobustContinuityQ(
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
		val qv = if (stepActive) Q_ACT_VAR else Q_DEAD_VAR
		val dtClamped = if (dtGapS.isFinite()) dtGapS.coerceIn(0.0, 300.0) else 0.0
		val qInVar = YAW_CONT_SIGMA_RAD * YAW_CONT_SIGMA_RAD + qv * dtClamped
		val cRad = YAW_CONT_CAUCHY_RAD
		val slipVar = YAW_CONT_SLIP_RAD * YAW_CONT_SLIP_RAD
		val maxQVar = max(qInVar, slipVar)
		val logPriorOdds = ln(YAW_CONT_P_SLIP / (1.0 - YAW_CONT_P_SLIP))

		// Marginal info & variance of L_pre and L_post via zero-alloc Cholesky diag inverse
		marginalVar9x9(a.chainLPre, lPreOff, a.vec9A, a.mat9A, a.mat9B, a.vec9E) // vPre
		marginalVar9x9(a.chainLPost, lPostOff, a.vec9B, a.mat9A, a.mat9B, a.vec9E) // vPost

		for (k in 0 until NUM_IMUS) {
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
				val alpha = iPost / (iPost + YAW_CONT_CONF_INFO_RAD2)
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
	private fun snapshotArmPriorsLocked(a: Arena, epoch: Long): Boolean = synchronized(arenaLock) {
		if (solveEpoch.get() != epoch || arena !== a || !enabled || pausedForCalibration || pausedForTracking) {
			return@synchronized false
		}
		System.arraycopy(a.logPExitArm, 0, a.gridLocW, LOCW_ARM_PRIOR_SNAP, 2 * ARM_HMM_K)
		a.gridLocW[LOCW_ARM_SNAP_META + 0] = if (a.armPriorValid[0]) 1.0 else 0.0
		a.gridLocW[LOCW_ARM_SNAP_META + 1] = if (a.armPriorValid[1]) 1.0 else 0.0
		a.gridLocW[LOCW_ARM_SNAP_META + 2] = a.armPriorRc[0].toDouble()
		a.gridLocW[LOCW_ARM_SNAP_META + 3] = a.armPriorRc[1].toDouble()
		a.gridLocW[LOCW_ARM_SNAP_META + 4] = a.armPriorTSec[0]
		a.gridLocW[LOCW_ARM_SNAP_META + 5] = a.armPriorTSec[1]
		a.gridLocW[LOCW_ARM_SNAP_META + 6] = a.armDeffPrev[0]
		a.gridLocW[LOCW_ARM_SNAP_META + 7] = a.armDeffPrev[1]
		for (i in 0 until 2 * ARM_DEFF_GRID_MAX) {
			a.gridLocW[LOCW_ARM_ACC_SNAP_LOSS + i] = a.armDeffAccLoss[i].toDouble()
		}
		a.gridLocW[LOCW_ARM_ACC_SNAP_W + 0] = a.armDeffAccW[0]
		a.gridLocW[LOCW_ARM_ACC_SNAP_W + 1] = a.armDeffAccW[1]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_RAD + 0] = a.armCh2MRad[0]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_RAD + 1] = a.armCh2MRad[1]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_VALID + 0] = a.armCh2MValid[0]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_VALID + 1] = a.armCh2MValid[1]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_N + 0] = a.armCh2MN[0]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_N + 1] = a.armCh2MN[1]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_T + 0] = a.armCh2MT[0]
		a.gridLocW[LOCW_ARM_CH2_SNAP_M_T + 1] = a.armCh2MT[1]
		true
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
	): Int {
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
		a.armCandDeff[0] = 0.0
		a.armCandDeff[1] = 0.0
		a.gridLocW[LOCW_ARM_ACC_CAND_ACT + 0] = 0.0
		a.gridLocW[LOCW_ARM_ACC_CAND_ACT + 1] = 0.0
		a.armCh2CandMRad[0] = 0.0
		a.armCh2CandMRad[1] = 0.0
		a.armCh2CandMValid[0] = 0.0
		a.armCh2CandMValid[1] = 0.0
		a.armCh2CandMN[0] = 0.0
		a.armCh2CandMN[1] = 0.0
		a.armCh2CandMT[0] = -1e9
		a.armCh2CandMT[1] = -1e9
		a.gridLocW[LOCW_ARM_PACKED_SIDE] = -1.0
		val ch2Enabled = runArmCh2
		if (ch2Enabled) a.armCh2Stats[0] += 1.0
		for (i in 0 until 2 * ARM_DEFF_META_STRIDE) a.gridLocW[LOCW_ARM_DEFF_META + i] = 0.0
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
		val chObsPub = a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + 2].toInt()
		val chSigPub = a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + 2].toDouble()
		if (chObsPub == OBS_UNOBSERVABLE || !chSigPub.isFinite() || chSigPub > 15.0) return 0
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
				if ((rfl and RFLAG_PAUSE) != 0) continue
				if (hasLeftArm && (rfl and RFLAG_HAS_L_ARM) != 0 && (rfl and RFLAG_LHAND_OK) != 0 && (rfl and RFLAG_LHAND_FROZEN) == 0) {
					anyLeftHand = true
				}
				if (hasRightArm && (rfl and RFLAG_HAS_R_ARM) != 0 && (rfl and RFLAG_RHAND_OK) != 0 && (rfl and RFLAG_RHAND_FROZEN) == 0) {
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
		val chMountRadLatest = if (mFishOut[2] > 1e-6) mBgOut[2] * DEG_TO_RAD else 0.0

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
				if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return -1
				for (j in jStart until jEnd) {
					if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
					a.hmdAhf[j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
				}
			}

			// 2. Shared 4 Hz ZP post-mount CHEST col0 -> trkBufB[0..22500), col1 -> trkBufB[22500..45000)
			//    R_ch_postmount = R_y(+psi_ch) * R_ch_raw * R_y(-m_ch)
			for (colIdx in 0 until 2) {
				val dstBase = if (colIdx == 0) 0 else ARM_CH_COL1_OFF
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
					if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return -1
					for (j in jStart until jEnd) {
						if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
						a.trkBufB[dstBase + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
					}
				}
			}
		}

		val dLo = max(0.05, lLa - 0.06)
		val dHi = lLa + 0.145
		val nGrid = min(ARM_DEFF_GRID_MAX - 1, (((dHi - dLo) / 0.01) + 1e-6).toInt() + 1)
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
			val metaOff = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
			val nOk = a.gridLocW[metaOff + ADM_NOK].roundToInt()
			val nBins = a.gridLocW[metaOff + ADM_NBINS].roundToInt()
			val hotPlugInChain = a.gridLocW[metaOff + ADM_HOTPLUG] > 0.5
			val snapPriorValid = a.gridLocW[LOCW_ARM_SNAP_META + side] > 0.5
			val snapPriorRc = a.gridLocW[LOCW_ARM_SNAP_META + 2 + side].roundToInt()
			val canUseExitPrior = useWarmStart &&
				chainHead == 0 &&
				snapPriorValid &&
				snapPriorRc == a.segRc[0] &&
				!isFirstResetAnchor &&
				!hotPlugInChain
			val snapAccW = a.gridLocW[LOCW_ARM_ACC_SNAP_W + side]
			if (snapAccW > 0.0) {
				val snapDLo = a.gridLocW[LOCW_ARM_ACC_SNAP_LOSS + side * ARM_DEFF_GRID_MAX + ARM_DEFF_GRID_MAX - 1]
				val dLoMismatch = useWarmStart && !isFirstResetAnchor && (!snapDLo.isFinite() || abs(snapDLo - dLo) > 0.002)
				if (hotPlugInChain || dLoMismatch) {
					a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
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
			val otherHandFlag = if (side == 0) RFLAG_RHAND_OK else RFLAG_LHAND_OK
			val otherHandFrozenFlag = if (side == 0) RFLAG_RHAND_FROZEN else RFLAG_LHAND_FROZEN
			val otherHandOff = (1 - side) * 3
			val sgn = if (side == 0) -1.0 else 1.0

			val snapPriorValid = a.gridLocW[LOCW_ARM_SNAP_META + side] > 0.5
			val snapPriorRc = a.gridLocW[LOCW_ARM_SNAP_META + 2 + side].roundToInt()
			val snapPriorTSec = a.gridLocW[LOCW_ARM_SNAP_META + 4 + side]
			val snapDeffPrev = a.gridLocW[LOCW_ARM_SNAP_META + 6 + side]

			val metaOff = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
			val nOk = a.gridLocW[metaOff + ADM_NOK].roundToInt()
			val nBins = a.gridLocW[metaOff + ADM_NBINS].roundToInt()
			val hotPlugInChain = a.gridLocW[metaOff + ADM_HOTPLUG] > 0.5
			val canUseExitPrior = useWarmStart &&
				chainHead == 0 &&
				snapPriorValid &&
				snapPriorRc == a.segRc[0] &&
				!isFirstResetAnchor &&
				!hotPlugInChain
			if ((nOk < 10 && !canUseExitPrior) || nBins == 0) continue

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
			a.gridLocW[metaOff + ADM_ORIG_D] = dEff
			for (m in 0 until nBins) a.gridLocW[LOCW_ARM_DEFF_BINS + m] = dEff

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
				val hasRes = a.gridLocW[LOCW_BIN_HAS_RES + m]
				if (hasRes < 0.5 || a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) {
					stepStreak = 0
					stepSign = 0
					absStreak = 0
					absSign = 0
					continue
				}
				val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
				val medR = a.gridObs[bmOff + BM_MED_RES]
				val madR = a.gridObs[bmOff + BM_MAD_RES]
				val medAbsR = a.gridLocW[LOCW_BIN_MED_ABS + m]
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
				val swQ0 = a.gridObs[HMM_BIN_META_OFF + switchBin * HMM_BIN_META_STRIDE + BM_Q0].roundToInt()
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
						if (a.gridLocW[LOCW_BIN_HAS_RES + m] > 0.5 && a.gridLocW[LOCW_BIN_SWAP + m] < 0.5) {
							a.sortBuf[nOrigPost++] = a.gridLocW[LOCW_BIN_MED_ABS + m]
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
						if (a.gridLocW[LOCW_BIN_HAS_RES + m] > 0.5 && a.gridLocW[LOCW_BIN_SWAP + m] < 0.5) {
							a.sortBuf[nPostRes++] = a.gridLocW[LOCW_BIN_MED_ABS + m]
						}
					}
					val postMedAbs = if (nPostRes >= 2) IkMath.medianInPlace(a.sortBuf, nPostRes) else 1.0
					if (postMedAbs < 0.035 && postMedAbs < origPostMedAbs - 0.010) {
						dEff = dEffPost
						g6Switched = true
						for (m in switchBin until nBins) a.gridLocW[LOCW_ARM_DEFF_BINS + m] = dEffPost
						if (switchBin > 0 && abs(dEffPre - dEffOrig) > 0.015) {
							for (m in 0 until switchBin) {
								a.gridLocW[LOCW_ARM_DEFF_BINS + m] = dEffPre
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
				val w1 = a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_WEFF]
				a.gridLocW[LOCW_ARM_CH1_WEFF + m] = w1
				if (w1 > 0.0) abCh1++
				if (a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) sbCh1++
			}
			var ch2BinsUsed = 0
			if (ch2Enabled) {
				ch2BinsUsed = runArmCh2Pass(
					a, side, armSlot, chainHead, nSegs, nBins, nOk, startSeq, sgn, ws, sd, lUa, tau4,
					isFirstResetAnchor, hotPlugInChain, snapPriorTSec, tNextStartSess, tWinEnd,
					otherHandFlag, otherHandFrozenFlag, abCh1, sbCh1, epoch, paced,
				)
				if (ch2BinsUsed < 0) return -1
			}

			// Count active passing bins and check G7 persistent swapped-hand guard
			var activeBins = 0
			var swappedBins = 0
			for (m in 0 until nBins) {
				if (a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) swappedBins++
				if (a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_WEFF] > 0.0) activeBins++
			}
			val swappedGuardTripped = swappedBins >= 1 && swappedBins >= activeBins
			if (swappedGuardTripped || (activeBins == 0 && !canUseExitPrior)) continue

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
				val bSeg = a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_SEG].roundToInt()
				if (bSeg == lastSeg) {
					if (lastSegBin0 < 0) lastSegBin0 = m
					lastSegBin1 = m + 1
				}
			}
			if (lastSegBin0 < 0) continue

			var mPub = lastSegBin0
			var bestDtPub = 1e9
			for (m in lastSegBin0 until lastSegBin1) {
				val dt = abs(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TREL] - tRelPub)
				if (dt < bestDtPub) {
					bestDtPub = dt
					mPub = m
				}
			}

			val pubMetaOff = HMM_BIN_META_OFF + mPub * HMM_BIN_META_STRIDE
			var pubSLoc = a.gridObs[pubMetaOff + BM_SLOC]
			var pubSigLoc = a.gridObs[pubMetaOff + BM_SIGLOC]
			var pubMFar = a.gridObs[pubMetaOff + BM_MFAR]
			var pubWEff = a.gridObs[pubMetaOff + BM_WEFF]
			var pubThRad = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelPub)

			var pubPass = (activeBins >= 2 || canUseExitPrior) &&
				pubSLoc >= ARM_HMM_G8_SLOC_MIN &&
				pubSigLoc <= ARM_HMM_G8_SIG_MAX_DEG &&
				pubMFar >= ARM_HMM_G8_MFAR_MIN_NATS

			val schGuardRes = maybeApplyArmCh1SchurGuard(
				a, side, armSlot, lastSeg, nBins, abCh1, ch2BinsUsed, pubPass, pubThRad, lUa,
				isFirstResetAnchor, canUseExitPrior, snapPriorTSec, tNextStartSess, useWarmStart,
				epoch, paced, startSeq,
			)
			if (schGuardRes < 0) return -1
			if (schGuardRes > 0) {
				pubSLoc = a.gridObs[pubMetaOff + BM_SLOC]
				pubSigLoc = a.gridObs[pubMetaOff + BM_SIGLOC]
				pubMFar = a.gridObs[pubMetaOff + BM_MFAR]
				pubWEff = a.gridObs[pubMetaOff + BM_WEFF]
				pubThRad = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelPub)
				pubPass = (activeBins >= 2 || canUseExitPrior) &&
					pubSLoc >= ARM_HMM_G8_SLOC_MIN &&
					pubSigLoc <= ARM_HMM_G8_SIG_MAX_DEG &&
					pubMFar >= ARM_HMM_G8_MFAR_MIN_NATS
			}

			// Interpolate smoothed arm yaw onto lastSeg 0.5 s grid & write exact gmPub publication entry
			for (lm in 0 until mLenPub) {
				if ((lm and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
				val gm = mOffPub + lm
				val tRelG = a.gridTG[gm]
				val thG = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelG)
				var nearM = lastSegBin0
				var nearDt = 1e9
				for (m in lastSegBin0 until lastSegBin1) {
					val dt = abs(a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TREL] - tRelG)
					if (dt < nearDt) {
						nearDt = dt
						nearM = m
					}
				}
				val nOff = HMM_BIN_META_OFF + nearM * HMM_BIN_META_STRIDE
				val nPass = (activeBins >= 2 || canUseExitPrior) &&
					a.gridObs[nOff + BM_SLOC] >= ARM_HMM_G8_SLOC_MIN &&
					a.gridObs[nOff + BM_SIGLOC] <= ARM_HMM_G8_SIG_MAX_DEG &&
					a.gridObs[nOff + BM_MFAR] >= ARM_HMM_G8_MFAR_MIN_NATS
				val vOff = gm * GRID_VEC64_STRIDE
				val dOff = gm * GRID_DIAG32_STRIDE
				val bOff = gm * GRID_BYTE_STRIDE
				val lfDiagIdx = sym9Index(armSlot, armSlot)
				if (nPass) {
					val sigG = a.gridObs[nOff + BM_SIGLOC]
					val sigFloorRad = max(sigG, ARM_HMM_PUB_SIG_FLOOR_DEG) * DEG_TO_RAD
					a.gridVec64[vOff + GV_THSM + armSlot] = thG
					a.gridDiag32[dOff + GD_SIGSM + armSlot] = sigG.toFloat()
					a.gridByte[bOff + GB_OBSST + armSlot] = (if (a.gridObs[nOff + BM_WEFF] > 0.0) OBS_OBSERVED else OBS_BRIDGED).toByte()
					a.gridLf[gm * GRID_LF_STRIDE + lfDiagIdx] = 1.0 / (sigFloorRad * sigFloorRad)
				} else {
					a.gridDiag32[dOff + GD_SIGSM + armSlot] = 90f
					a.gridByte[bOff + GB_OBSST + armSlot] = OBS_UNOBSERVABLE.toByte()
					a.gridLf[gm * GRID_LF_STRIDE + lfDiagIdx] = 0.0
				}
			}

			val gmLfDiag = gmPub * GRID_LF_STRIDE + sym9Index(armSlot, armSlot)
			if (pubPass) {
				val sigFloorRad = max(pubSigLoc, ARM_HMM_PUB_SIG_FLOOR_DEG) * DEG_TO_RAD
				a.gridVec64[gmPub * GRID_VEC64_STRIDE + GV_THSM + armSlot] = pubThRad
				a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + armSlot] = pubSigLoc.toFloat()
				a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + armSlot] = (if (pubWEff > 0.0) OBS_OBSERVED else OBS_BRIDGED).toByte()
				a.gridLf[gmLfDiag] = 1.0 / (sigFloorRad * sigFloorRad)
				a.armOutActiveMask = a.armOutActiveMask or (1 shl side)
				a.armOutDeff[side] = dEff.toFloat()
				a.armOutSigmaDeg[side] = pubSigLoc.toFloat()
				a.armCandDeff[side] = dEff
				val exitW = a.gridLocW[metaOff + ADM_EXIT_W]
				val accCleared = a.gridLocW[metaOff + ADM_ACC_CLEARED] > 0.5
				if (g6Switched) {
					a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
				} else if (useWarmStart && exitW > 0.0) {
					val base = side * ARM_DEFF_GRID_MAX
					val snapBase = LOCW_ARM_ACC_SNAP_LOSS + base
					val exitBase = LOCW_ARM_EXIT_CURVE + base
					val candBase = LOCW_ARM_ACC_CAND_LOSS + base
					val prevW = a.gridLocW[LOCW_ARM_ACC_SNAP_W + side]
					val snapExA = a.snapLastExitedTSec
					val strideA = max(1.0, a.snapSolveStrideS)
					val exitDtA = if (snapExA > -1e8 && tNextStartSess > snapExA + 1e-6) {
						tNextStartSess - snapExA
					} else {
						strideA
					}
					val accDecay = exp(-exitDtA / ARM_DEFF_ACC_TAU_S)
					var nextW = prevW * accDecay + exitW
					for (di in 0 until nGrid) {
						a.gridLocW[candBase + di] = a.gridLocW[snapBase + di] *
							accDecay +
							exitW *
							a.gridLocW[exitBase + di]
					}
					if (nextW > ARM_DEFF_ACC_W_MAX) {
						val sc = ARM_DEFF_ACC_W_MAX / nextW
						for (di in 0 until nGrid) a.gridLocW[candBase + di] *= sc
						nextW = ARM_DEFF_ACC_W_MAX
					}
					for (di in nGrid until ARM_DEFF_GRID_MAX - 1) a.gridLocW[candBase + di] = 0.0
					a.gridLocW[candBase + ARM_DEFF_GRID_MAX - 1] = dLo
					a.gridLocW[LOCW_ARM_ACC_CAND_W + side] = nextW
					a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side] = 1.0
				} else if (accCleared) {
					a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
				}
				if (a.armOutActiveMask == (1 shl side) &&
					acquiredArmEpoch != epoch &&
					abs(originalDeff - dEff) <= 1e-7 &&
					holdFirstArm(a, side, nBins, lastSeg, dEff, pubThRad * RAD_TO_DEG, pubSigLoc, lUa, lLa, sgn * ws, sd)
				) {
					a.armHoldCandidates = a.armHoldCandidates or (1 shl side)
				}
			} else {
				a.gridDiag32[gmPub * GRID_DIAG32_STRIDE + GD_SIGSM + armSlot] = 90f
				a.gridByte[gmPub * GRID_BYTE_STRIDE + GB_OBSST + armSlot] = OBS_UNOBSERVABLE.toByte()
				a.gridLf[gmLfDiag] = 0.0
				a.armOutActiveMask = a.armOutActiveMask and (1 shl side).inv()
				a.armOutDeff[side] = 0f
				a.armOutSigmaDeg[side] = 90f
			}
		}
		a.gridLocW[LOCW_ARM_PACKED_SIDE] = packedSide.toDouble()
		return a.armOutActiveMask
	}

	/**
	 * Per-arm `G2` despike/pad/4 Hz ZP filter, 25 Hz geometry pack into `trkBufA`, `8.0 s` bin
	 * partition into `HMM_BIN_META_OFF`, and lightweight `G4` + `G5(b)` bin pre-check cached in
	 * `LOCW_BIN_G45_OK`. Extracted from `runArmControllerHmmV31` to stay well below HotSpot C2's
	 * `8,000 B` `HugeMethodLimit` at `0 B/slice` allocation.
	 */
	private fun packArmGeometryAndBins(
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
		val handFlag = if (side == 0) RFLAG_LHAND_OK else RFLAG_RHAND_OK
		val handFrozenFlag = if (side == 0) RFLAG_LHAND_FROZEN else RFLAG_RHAND_FROZEN
		val hasArmFlag = if (side == 0) RFLAG_HAS_L_ARM else RFLAG_HAS_R_ARM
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
		for (s in 0 until MAX_SEGS) {
			a.gridLocW[LOCW_SEG_OK_START + s] = 0.0
			a.gridLocW[LOCW_SEG_OK_END + s] = 0.0
		}
		for (s in chainHead until nSegs) {
			a.gridLocW[LOCW_SEG_OK_START + s] = nOk.toDouble()
			if (!a.segValid[s]) {
				a.gridLocW[LOCW_SEG_OK_END + s] = nOk.toDouble()
				continue
			}
			val segOff = a.segStartIdx[s]
			val segEnd = a.segEndIdx[s]
			val nSeg = segEnd - segOff
			if (nSeg < 25) {
				a.gridLocW[LOCW_SEG_OK_END + s] = nOk.toDouble()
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
					(rfl and RFLAG_PAUSE) == 0
				if (rawOk) {
					val hx = a.ringHandPos[rIdx * 6 + handOff + 0].toDouble()
					val hy = a.ringHandPos[rIdx * 6 + handOff + 1].toDouble()
					val hz = a.ringHandPos[rIdx * 6 + handOff + 2].toDouble()
					val n2 = hx * hx + hy * hy + hz * hz
					if (!n2.isFinite() || n2 <= 1e-8) rawOk = false
				}
				if (rawOk && hotPlugInChain && a.ringTSec[rIdx] < hotPlugTSess) rawOk = false
				a.segUpY7[segOff + i] = if (rawOk) 1 else 0
				a.segUpY7[MAX_WIN + segOff + i] = 0
			}

			// Pass B: detect transitions (0 <-> 1), freeze/hot-plug edges, dt gaps, and raw teleports > max(0.08, 4.5*dt)
			for (i in 1 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curOk = a.segUpY7[segOff + i].toInt() != 0
				val prevOk = a.segUpY7[segOff + i - 1].toInt() != 0
				if (curOk != prevOk) {
					a.segUpY7[MAX_WIN + segOff + i] = 1
				} else if (curOk) {
					val rIdx = ringIdx(segSeq0 + i)
					val pIdx = ringIdx(segSeq0 + i - 1)
					val dt = a.ringTSec[rIdx] - a.ringTSec[pIdx]
					if (dt <= 0.0 || dt > GAP_RESET_S) {
						a.segUpY7[MAX_WIN + segOff + i] = 1
					} else {
						val dx = a.ringHandPos[rIdx * 6 + handOff + 0].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 0].toDouble()
						val dy = a.ringHandPos[rIdx * 6 + handOff + 1].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 1].toDouble()
						val dz = a.ringHandPos[rIdx * 6 + handOff + 2].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 2].toDouble()
						val dp = sqrt(dx * dx + dy * dy + dz * dz)
						if (dp > max(0.08, ARM_HMM_MAX_HAND_SPD_MS * dt)) {
							a.segUpY7[MAX_WIN + segOff + i] = 1
						}
					}
				}
			}

			// Pass C: pad +-18 frames (+-0.35 s) around every discontinuity
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				if (a.segUpY7[MAX_WIN + segOff + i].toInt() != 0) {
					val lo = max(0, i - DISCONT_PAD_FRAMES)
					val hi = min(nSeg - 1, i + DISCONT_PAD_FRAMES)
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
					if (dt <= 0.0 || dt > GAP_RESET_S) break
					prevT = curT
					runEnd++
				}
				val runLen = runEnd - runStart
				if (runLen < ARM_MIN_CLEAN_SUBSEG) {
					for (kClr in runStart until runEnd) a.segUpY7[segOff + kClr] = 0
				} else {
					cleanCount += runLen
				}
				runStart = runEnd
			}
			if (cleanCount < ARM_MIN_CLEAN_SUBSEG) {
				a.gridLocW[LOCW_SEG_OK_END + s] = nOk.toDouble()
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
						a, segSeq0, nSeg, a.segUpY7, segOff, ARM_MIN_CLEAN_SUBSEG,
						dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq,
					)
				) {
					return false
				}
				for (j in jStart until jEnd) {
					if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.trkBufB[ARM_PHF_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
				}
			}

			// Filter raw R_ua col 1 (up-axis -> u_arm = -col1) -> trkBufB[ARM_UARM_OFF..]
			for (axis in 0 until 3) {
				val elem = axis * 3 + 1
				for (i in 0 until nSeg) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtFwd[i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + armSlot * 3, elem)
				}
				if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return false
				for (j in jStart until jEnd) {
					if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.trkBufB[ARM_UARM_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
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
				if ((sfl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) != 0) continue

				val pnkx = a.hmdAhf[j * 3 + 0].toDouble()
				val pnky = a.hmdAhf[j * 3 + 1].toDouble()
				val pnkz = a.hmdAhf[j * 3 + 2].toDouble()
				val phx = a.trkBufB[ARM_PHF_OFF + j * 3 + 0].toDouble()
				val phy = a.trkBufB[ARM_PHF_OFF + j * 3 + 1].toDouble()
				val phz = a.trkBufB[ARM_PHF_OFF + j * 3 + 2].toDouble()
				val dnx = phx - pnkx
				val dny = phy - pnky
				val dnz = phz - pnkz
				if (sqrt(dnx * dnx + dny * dny + dnz * dnz) > maxNeckReach) continue

				val pshx = pnkx + (sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
				val pshy = pnky + (sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
				val pshz = pnkz + (sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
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
					if (sqrt(sdx * sdx + sdy * sdy + sdz * sdz) / dtH > ARM_HMM_MAX_HAND_SPD_MS) okSpd = false
				}
				prevValidT = tAbs
				prevPhx = phx
				prevPhy = phy
				prevPhz = phz
				if (!okSpd) continue

				var ux = a.trkBufB[ARM_UARM_OFF + j * 3 + 0].toDouble()
				var uy = a.trkBufB[ARM_UARM_OFF + j * 3 + 1].toDouble()
				var uz = a.trkBufB[ARM_UARM_OFF + j * 3 + 2].toDouble()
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
				val tiltDeg = acos(uy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				val uax = -ux
				val uay = -uy
				val uaz = -uz
				val aVal = hrx * uax + hrz * uaz
				val bVal = hrx * uaz - hrz * uax
				val cVal = hrx * hrx + hry * hry + hrz * hrz + lUa * lUa - 2.0 * lUa * (hry * uay)
				val rAmp = hypot(aVal, bVal)
				val dMin = sqrt(max(1e-12, cVal - 2.0 * lUa * rAmp))
				val dMax = sqrt(max(1e-12, cVal + 2.0 * lUa * rAmp))

				if (nOk < MAX_CACHE) {
					val dst = nOk * ARM_PACK_STRIDE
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
			a.gridLocW[LOCW_SEG_OK_END + s] = nOk.toDouble()
		}

		// Partition latest chain segments into non-overlapping dt_bin = 8.0 s bins (M <= 46)
		var nBins = 0
		for (s in chainHead until nSegs) {
			if (!a.segValid[s] || nBins >= ARM_HMM_MAX_BINS) continue
			val segT0 = a.segTSess0[s]
			val segT1 = a.segTSess1[s]
			val dur = max(0.0, segT1 - segT0)
			val rawBins = max(1, ceil(max(dur, ARM_HMM_DT_BIN_S) / ARM_HMM_DT_BIN_S).toInt())
			val nBinsSeg = min(rawBins, ARM_HMM_MAX_BINS - nBins)
			val binW = if (dur > 1e-6) dur / nBinsSeg else ARM_HMM_DT_BIN_S
			val sOk0 = a.gridLocW[LOCW_SEG_OK_START + s].roundToInt()
			val sOk1 = a.gridLocW[LOCW_SEG_OK_END + s].roundToInt()
			var qCursor = sOk0
			for (b in 0 until nBinsSeg) {
				val tEdgeHi = (segT0 - tWinStart) + (b + 1) * binW
				val q0 = qCursor
				if (b == nBinsSeg - 1) {
					qCursor = sOk1
				} else {
					while (qCursor < sOk1 && a.trkBufA[qCursor * ARM_PACK_STRIDE].toDouble() < tEdgeHi) {
						qCursor++
					}
				}
				val q1 = qCursor
				val tRelMid = (b + 0.5) * binW
				val bmOff = HMM_BIN_META_OFF + nBins * HMM_BIN_META_STRIDE
				a.gridObs[bmOff + BM_TSESS] = segT0 + tRelMid
				a.gridObs[bmOff + BM_TREL] = tRelMid
				a.gridObs[bmOff + BM_WEFF] = 0.0
				a.gridObs[bmOff + BM_SEG] = s.toDouble()
				a.gridObs[bmOff + BM_Q0] = q0.toDouble()
				a.gridObs[bmOff + BM_Q1] = q1.toDouble()
				a.gridObs[bmOff + BM_MED_RES] = 0.0
				a.gridObs[bmOff + BM_MAD_RES] = 0.0
				a.gridObs[bmOff + BM_THSM] = 0.0
				a.gridObs[bmOff + BM_SIGLOC] = 90.0
				a.gridObs[bmOff + BM_SLOC] = 0.0
				a.gridObs[bmOff + BM_MFAR] = 0.0
				a.gridLocW[LOCW_BIN_SWAP + nBins] = 0.0
				a.gridLocW[LOCW_BIN_HAS_RES + nBins] = 0.0
				a.gridLocW[LOCW_BIN_MED_ABS + nBins] = 0.0
				a.gridLocW[LOCW_BIN_G45_OK + nBins] = 0.0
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
				a.gridLocW[LOCW_BIN_G45_OK + m] = 1.0
			} else {
				a.gridLocW[LOCW_BIN_G45_OK + m] = 0.0
			}
		}

		val metaOff = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
		a.gridLocW[metaOff + ADM_NOK] = nOk.toDouble()
		a.gridLocW[metaOff + ADM_NBINS] = nBins.toDouble()
		a.gridLocW[metaOff + ADM_HOTPLUG] = if (hotPlugInChain) 1.0 else 0.0
		a.gridLocW[metaOff + ADM_CLEAN_G45_BINS] = cleanG45Bins.toDouble()
		return true
	}

	/**
	 * Lightweight `d_eff`-independent `G4` (desk/stomach rest + sub-mm lock) and `G5(b)`
	 * (IMU-vs-controller motion coherence) bin pre-check. Returns `1` on pass, `0` on fail,
	 * `-1` on cooperative abort.
	 */
	private fun evalArmBinG45Precheck(
		a: Arena,
		m: Int,
		startSeq: Long,
		armSlot: Int,
		epoch: Long,
		paced: Boolean,
		minStd: Double = 0.04,
	): Int {
		val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
		val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
		val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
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
			val o = q * ARM_PACK_STRIDE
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
			val o = q * ARM_PACK_STRIDE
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
			val tS = a.trkBufA[qs * ARM_PACK_STRIDE].toDouble()
			var qe = qs + 1
			while (qe < q1 && (a.trkBufA[qe * ARM_PACK_STRIDE].toDouble() - tS) < 1.5) qe++
			if (qe < q1 && (qe - qs) >= 10) {
				var minX = 1e9
				var maxX = -1e9
				var minY = 1e9
				var maxY = -1e9
				var minZ = 1e9
				var maxZ = -1e9
				for (q in qs..qe) {
					val o = q * ARM_PACK_STRIDE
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
					val j0 = a.trkBufA[qs * ARM_PACK_STRIDE + 9].toInt()
					val j1 = a.trkBufA[qe * ARM_PACK_STRIDE + 9].toInt()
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
			val t0 = a.trkBufA[qm * ARM_PACK_STRIDE].toDouble()
			var q2 = qm + 1
			while (q2 < q1 && (a.trkBufA[q2 * ARM_PACK_STRIDE].toDouble() - t0) < 2.0) q2++
			if (q2 < q1 && (q2 - qm) >= 8) {
				val o0 = qm * ARM_PACK_STRIDE
				val o1 = q2 * ARM_PACK_STRIDE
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
							val jP = a.trkBufA[(qStep - 1) * ARM_PACK_STRIDE + 9].toInt()
							val jC = a.trkBufA[qStep * ARM_PACK_STRIDE + 9].toInt()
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
	private fun evalArmDeffSubsetCurve(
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
		val delta = ARM_HMM_CAUCHY_DELTA_M
		val d2 = delta * delta
		val invD2 = 1.0 / d2
		val twoLua = 2.0 * lUa
		val invNSub = 1.0 / nSub
		var k = 0
		while (k < ARM_HMM_K) {
			if (checkAbortNow(paced, epoch, startSeq)) return false
			val cg = ARM_HMM_COS[k]
			val sg = ARM_HMM_SIN[k]
			for (u in 0 until nSub) {
				val o = a.huberActIdx[u] * ARM_PACK_STRIDE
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
	private fun computeArmDeffCurveFromBins(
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
		val dRef = lLa + ARM_HMM_GRIP_CTRL_M
		val dMaxFixed = sqrt(lUa * lUa + dRef * dRef + 2.0 * lUa * dRef * COS_40_DEG)
		val dMinFixed = max(0.10, abs(lUa - lLa) + 0.04)
		val maxSub = min(HUBER_CAP, SORT_BUF_CAP)

		var nPassTotal = 0
		var nSegWithPass = 0
		var lastCountedSeg = -1
		for (m in 0 until nBins) {
			if (onlyG45 && a.gridLocW[LOCW_BIN_G45_OK + m] < 0.5) continue
			val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
			val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
			val bSeg = a.gridObs[bmOff + BM_SEG].roundToInt()
			for (q in q0 until q1) {
				if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
				val o = q * ARM_PACK_STRIDE
				val tq = a.trkBufA[o + 0].toDouble()
				if (tq < tMinRel || tq >= tMaxRel) continue
				val tilt = a.trkBufA[o + 4].toDouble()
				val dSh = a.trkBufA[o + 5].toDouble()
				val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
				if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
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
			for (di in 0 until nGrid) a.gridLocW[LOCW_ARM_SEG_ACC + di] = 0.0
			var wTot = 0.0
			var durTot = 0.0
			for (s in chainHead until nSegs) {
				var nPassSeg = 0
				var firstTSeg = 0.0
				var lastTSeg = 0.0
				for (m in 0 until nBins) {
					if (onlyG45 && a.gridLocW[LOCW_BIN_G45_OK + m] < 0.5) continue
					val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
					if (a.gridObs[bmOff + BM_SEG].roundToInt() != s) continue
					val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
					val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
					for (q in q0 until q1) {
						if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
						val o = q * ARM_PACK_STRIDE
						val tq = a.trkBufA[o + 0].toDouble()
						if (tq < tMinRel || tq >= tMaxRel) continue
						val tilt = a.trkBufA[o + 4].toDouble()
						val dSh = a.trkBufA[o + 5].toDouble()
						val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
						if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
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
					if (onlyG45 && a.gridLocW[LOCW_BIN_G45_OK + m] < 0.5) continue
					val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
					if (a.gridObs[bmOff + BM_SEG].roundToInt() != s) continue
					val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
					val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
					for (q in q0 until q1) {
						if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
						val o = q * ARM_PACK_STRIDE
						val tq = a.trkBufA[o + 0].toDouble()
						if (tq < tMinRel || tq >= tMaxRel) continue
						val tilt = a.trkBufA[o + 4].toDouble()
						val dSh = a.trkBufA[o + 5].toDouble()
						val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
						if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
							if ((seen % stride) == 0 && nSub < maxSub) a.huberActIdx[nSub++] = q
							seen++
						}
					}
				}
				if (nSub < 10) continue
				if (!evalArmDeffSubsetCurve(a, nSub, lUa, dLo, nGrid, LOCW_ARM_SUB_CURVE, epoch, paced, startSeq)) {
					return Double.NaN
				}
				val durS = max(0.0, lastTSeg - firstTSeg)
				val wS = max(1.0, durS / 8.0)
				for (di in 0 until nGrid) {
					a.gridLocW[LOCW_ARM_SEG_ACC + di] += wS * a.gridLocW[LOCW_ARM_SUB_CURVE + di]
				}
				wTot += wS
				durTot += durS
			}
			if (wTot > 0.0) {
				val invW = 1.0 / wTot
				for (di in 0 until nGrid) a.gridLocW[outCurveOff + di] = a.gridLocW[LOCW_ARM_SEG_ACC + di] * invW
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
			if (onlyG45 && a.gridLocW[LOCW_BIN_G45_OK + m] < 0.5) continue
			val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
			val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
			for (q in q0 until q1) {
				if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
				val o = q * ARM_PACK_STRIDE
				val tq = a.trkBufA[o + 0].toDouble()
				if (tq < tMinRel || tq >= tMaxRel) continue
				val tilt = a.trkBufA[o + 4].toDouble()
				val dSh = a.trkBufA[o + 5].toDouble()
				val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
				if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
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

	private fun minimizeDeffGridParabolic(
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

	private fun minimizeCombinedDeffWithPrior(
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
		val sigG2 = ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M
		val priorScale = 2.0 * sigG2 / max(wUse, 1.0)
		val invW = 1.0 / max(wUse, 1e-12)
		for (di in 0 until nGrid) {
			val dC = dLo + di * 0.01
			val gOff = dC - lLa
			val zCtrl = (gOff - ARM_HMM_GRIP_CTRL_M) / ARM_HMM_GRIP_CTRL_SIG_M
			val zHand = (gOff - ARM_HMM_GRIP_HAND_M) / ARM_HMM_GRIP_HAND_SIG_M
			val priorPen = min(0.5 * zCtrl * zCtrl, 0.5 * zHand * zHand + 2.5) * priorScale
			val numDi = if (addOtherCombOff >= 0) {
				a.gridLocW[numBufOff + di] + otherWeight * a.gridLocW[addOtherCombOff + di]
			} else {
				a.gridLocW[numBufOff + di]
			}
			a.gridLocW[LOCW_DEFF_SCORES + di] = numDi * invW + priorPen
		}
		return minimizeDeffGridParabolic(a.gridLocW, LOCW_DEFF_SCORES, nGrid, dLo, dHi, 1.0)
	}

	/**
	 * Wave 4A `F4_G45_acc24_halfLR` per-arm `d_eff` curve builder: evaluates `G45`-clean per-segment
	 * `winCurve` and exiting-slice `exitCurve`, guards accumulated history against resets/hot-plugs/
	 * `> 5.5 cm` mode switches, and computes single-arm combined curves + `singleD` into `gridLocW`.
	 */
	private fun computeArmDeffWindowCurves(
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
		val base = side * ARM_DEFF_GRID_MAX
		val snapBase = LOCW_ARM_ACC_SNAP_LOSS + base
		val winBase = LOCW_ARM_WIN_CURVE + base
		val exitBase = LOCW_ARM_EXIT_CURVE + base
		val combBase = LOCW_ARM_COMB_NUM + base
		val metaOff = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
		val cleanG45Bins = a.gridLocW[metaOff + ADM_CLEAN_G45_BINS].roundToInt()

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
		var accW = a.gridLocW[LOCW_ARM_ACC_SNAP_W + side]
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
			val snapDLo = a.gridLocW[snapBase + ARM_DEFF_GRID_MAX - 1]
			if (!snapDLo.isFinite() || abs(snapDLo - dLo) > 0.002) {
				accW = 0.0
				accCleared = true
				hardClear = true
				for (di in 0 until nGrid) a.gridLocW[snapBase + di] = 0.0
			}
		}

		var winW = 0.0
		var combW = 0.0
		var singleD = lLa + ARM_HMM_GRIP_CTRL_M
		var armCleanOk = false
		if (hasWinCurve) {
			winW = max(1.0, min(120.0, winDur) / 10.0)
			armCleanOk = cleanG45Bins >= ARM_DEFF_LR_MIN_G45_BINS && hasG45Curve
			if (accW > 0.5 && hasG45Curve && winW >= ARM_DEFF_DIV_GUARD_MIN_WIN_W) {
				val dAcc = minimizeDeffGridParabolic(a.gridLocW, snapBase, nGrid, dLo, dHi, 1.0 / accW)
				for (di in 0 until nGrid) {
					a.gridLocW[combBase + di] = winW * a.gridLocW[winBase + di]
				}
				val dCurReg = minimizeCombinedDeffWithPrior(a, combBase, winW, -1, 0.0, lLa, dLo, dHi, nGrid)
				if (abs(dCurReg - dAcc) > ARM_DEFF_DIV_GUARD_M) {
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

		a.gridLocW[LOCW_ARM_ACC_SNAP_W + side] = accW
		a.gridLocW[metaOff + ADM_WIN_W] = winW
		a.gridLocW[metaOff + ADM_EXIT_W] = exitW
		a.gridLocW[metaOff + ADM_COMB_W] = combW
		a.gridLocW[metaOff + ADM_SINGLE_D] = singleD
		a.gridLocW[metaOff + ADM_CLEAN_OK] = if (armCleanOk) 1.0 else 0.0
		a.gridLocW[metaOff + ADM_ACC_CLEARED] = if (accCleared) 1.0 else 0.0
		if (hardClear) {
			a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side] = -1.0
		}
		return true
	}

	private fun selectArmFinalDeff(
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
		val dRef = lLa + ARM_HMM_GRIP_CTRL_M
		val metaOff = LOCW_ARM_DEFF_META + side * ARM_DEFF_META_STRIDE
		val combW = a.gridLocW[metaOff + ADM_COMB_W]
		if (combW <= 0.0) {
			return if (useWarmStart && !isFirstResetAnchor && !hotPlugInChain && snapDeffPrev > 0.0) {
				snapDeffPrev.coerceIn(dLo, dHi)
			} else {
				dRef
			}
		}
		val other = 1 - side
		val otherMetaOff = LOCW_ARM_DEFF_META + other * ARM_DEFF_META_STRIDE
		val useLrPool = hasLeftArm &&
			hasRightArm &&
			a.gridLocW[metaOff + ADM_CLEAN_OK] > 0.5 &&
			a.gridLocW[otherMetaOff + ADM_CLEAN_OK] > 0.5 &&
			a.gridLocW[otherMetaOff + ADM_COMB_W] >= 1.0 &&
			abs(a.gridLocW[metaOff + ADM_SINGLE_D] - a.gridLocW[otherMetaOff + ADM_SINGLE_D]) <= ARM_DEFF_LR_GATE_M
		val combBase = LOCW_ARM_COMB_NUM + side * ARM_DEFF_GRID_MAX
		val otherCombBase = if (useLrPool) LOCW_ARM_COMB_NUM + other * ARM_DEFF_GRID_MAX else -1
		val wUse = if (useLrPool) combW + ARM_DEFF_LR_WEIGHT * a.gridLocW[otherMetaOff + ADM_COMB_W] else combW
		return minimizeCombinedDeffWithPrior(
			a, combBase, wUse, otherCombBase, ARM_DEFF_LR_WEIGHT, lLa, dLo, dHi, nGrid,
		)
	}

	/**
	 * Continuous per-arm `d_eff` estimation matching `ref_v3_1` `_estimate_arm_chain_d_eff`
	 * from `max(0.05, L_la - 0.06)` to `L_la + 0.145` (`1 cm` grid + parabolic interpolation,
	 * Cauchy loss `delta = 0.055 m`, dual controller/optical prior + optional gentle continuity anchor).
	 * Returns `Double.NaN` on cooperative abort.
	 */
	private fun estimateArmDeff(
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
		val dRef = lLa + ARM_HMM_GRIP_CTRL_M
		val dLo = max(0.05, lLa - 0.06)
		val dHi = lLa + 0.145
		val dMaxFixed = sqrt(lUa * lUa + dRef * dRef + 2.0 * lUa * dRef * COS_40_DEG)
		val dMinFixed = max(0.10, abs(lUa - lLa) + 0.04)

		var nPass = 0
		var firstT = 0.0
		var lastT = 0.0
		for (q in qStart until qEnd) {
			if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
			val o = q * ARM_PACK_STRIDE
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
			if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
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
			val o = q * ARM_PACK_STRIDE
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
			if (tilt >= ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= ARM_HMM_D_SPAN_MIN_M) {
				if ((seen % stride) == 0 && nSub < HUBER_CAP) {
					a.huberActIdx[nSub++] = q
				}
				seen++
			}
		}
		if (nSub < 10) return if (useContinuity && dEffPrev > 0.0) dEffPrev.coerceIn(dLo, dHi) else dRef

		val durEff = min(120.0, max(0.0, lastT - firstT))
		val wSum = max(1.0, durEff / 10.0)
		val delta = ARM_HMM_CAUCHY_DELTA_M
		val d2 = delta * delta
		val invD2 = 1.0 / d2
		val twoLua = 2.0 * lUa
		val sigG2 = ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M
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
			while (k < ARM_HMM_K) {
				if ((g and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return Double.NaN
				val cg = ARM_HMM_COS[k]
				val sg = ARM_HMM_SIN[k]
				var sumRho = 0.0
				for (u in 0 until nSub) {
					val o = a.huberActIdx[u] * ARM_PACK_STRIDE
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
			val zCtrl = (gOff - ARM_HMM_GRIP_CTRL_M) / ARM_HMM_GRIP_CTRL_SIG_M
			val zHand = (gOff - ARM_HMM_GRIP_HAND_M) / ARM_HMM_GRIP_HAND_SIG_M
			val priorCtrl = 0.5 * zCtrl * zCtrl
			val priorHand = 0.5 * zHand * zHand + (if (useContinuity) 2.5 else 0.0)
			val priorScale = (if (useContinuity) 2.0 else 0.5) * sigG2 / wSum
			var priorPen = min(priorCtrl, priorHand) * priorScale
			if (useContinuity && dEffPrev > 0.0) {
				val zPrev = (dC - dEffPrev) / 0.030
				priorPen += 0.5 * zPrev * zPrev * priorScale
			}
			val score = minLoss + priorPen
			a.gridLocW[LOCW_DEFF_SCORES + di] = score
			if (score < bestScore) {
				bestScore = score
				bestIdx = di
			}
		}

		var dBest = dLo + bestIdx * 0.01
		if (bestIdx > 0 && bestIdx < nGridClamped - 1) {
			val y0 = a.gridLocW[LOCW_DEFF_SCORES + bestIdx - 1]
			val y1 = a.gridLocW[LOCW_DEFF_SCORES + bestIdx]
			val y2 = a.gridLocW[LOCW_DEFF_SCORES + bestIdx + 1]
			val denom = y0 - 2.0 * y1 + y2
			if (denom > 1e-12) {
				dBest += (0.5 * (y0 - y2) / denom).coerceIn(-0.5, 0.5) * 0.01
			}
		}
		return dBest.coerceIn(dLo, dHi)
	}

	private fun selectArmBinSamples(a: Arena, q0: Int, q1: Int, lUa: Double, dEff: Double): Int {
		// G3: Per-frame physical arm reach, bent elbow (>= 40 deg), UA tilt (>= 22 deg), span >= 0.08 m, sphere intersection
		val dMaxReach = lUa + dEff + 0.15
		val dMaxBend = sqrt(lUa * lUa + dEff * dEff + 2.0 * lUa * dEff * COS_40_DEG)
		val dHiAllowed = min(dMaxBend, dMaxReach)
		val dMinBend = max(0.10, abs(lUa - dEff) + 0.04)
		var nPass = 0
		for (q in q0 until q1) {
			val o = q * ARM_PACK_STRIDE
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dMin = a.trkBufA[o + 10].toDouble()
			val dMax = a.trkBufA[o + 11].toDouble()
			if (tilt >= ARM_HMM_TILT_MIN_DEG &&
				dSh >= dMinBend &&
				dSh <= dHiAllowed &&
				(dMax - dMin) >= ARM_HMM_D_SPAN_MIN_M &&
				dMin <= dEff + ARM_HMM_D_REACH_MARGIN_M &&
				dMax >= dEff - ARM_HMM_D_REACH_MARGIN_M
			) {
				nPass++
			}
		}
		if (nPass < 5) return nPass

		val stride = max(1, nPass / 60)
		var nUse = 0
		var seen = 0
		for (q in q0 until q1) {
			val o = q * ARM_PACK_STRIDE
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dMin = a.trkBufA[o + 10].toDouble()
			val dMax = a.trkBufA[o + 11].toDouble()
			if (tilt >= ARM_HMM_TILT_MIN_DEG &&
				dSh >= dMinBend &&
				dSh <= dHiAllowed &&
				(dMax - dMin) >= ARM_HMM_D_SPAN_MIN_M &&
				dMin <= dEff + ARM_HMM_D_REACH_MARGIN_M &&
				dMax >= dEff - ARM_HMM_D_REACH_MARGIN_M
			) {
				if ((seen % stride) == 0 && nUse < HUBER_CAP) {
					a.huberActIdx[nUse++] = q
				}
				seen++
			}
		}
		return nPass
	}

	private fun selectedSampleCount(nPass: Int): Int {
		val stride = max(1, nPass / 60)
		return min(HUBER_CAP, (nPass + stride - 1) / stride)
	}

	/**
	 * Effective 2D Fisher Schur complement `1 - I_{psi,d}^2 / (I_{psi,psi} * I_{d,d})` across
	 * non-swapped Ch1 bins at each bin's smoothed MAP angle `BM_THSM`. Strictly `0 B/slice`.
	 */
	internal fun armCh1FisherSchur(a: Arena, nBins: Int, lUa: Double): Double {
		val d2 = ARM_HMM_CAUCHY_DELTA_M * ARM_HMM_CAUCHY_DELTA_M
		val id2 = 1.0 / d2
		val t2u = 2.0 * lUa
		var ipp = 0.0
		var ipd = 0.0
		var idd = 0.0
		for (m in 0 until nBins) {
			val wm = a.gridLocW[LOCW_ARM_CH1_WEFF + m]
			if (wm <= 0.0 || a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) continue
			val bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val q0 = a.gridObs[bmo + BM_Q0].roundToInt()
			val q1 = a.gridObs[bmo + BM_Q1].roundToInt()
			if (q1 - q0 < 5) continue
			val dM = a.gridLocW[LOCW_ARM_DEFF_BINS + m]
			val nPass = selectArmBinSamples(a, q0, q1, lUa, dM)
			if (nPass < 5) continue
			val nUse = selectedSampleCount(nPass)
			if (nUse < 5) continue
			val psiM = a.gridObs[bmo + BM_THSM]
			val ca = cos(psiM)
			val sa = sin(psiM)
			val sc = wm / nUse.toDouble()
			for (i in 0 until nUse) {
				val bo = a.huberActIdx[i] * ARM_PACK_STRIDE
				val av = a.trkBufA[bo + 1].toDouble()
				val bv = a.trkBufA[bo + 2].toDouble()
				val cv = a.trkBufA[bo + 3].toDouble()
				val r = sqrt(max(1e-12, cv - t2u * (av * ca + bv * sa)))
				val g = lUa * (av * sa - bv * ca) / r
				val res = r - dM
				val wc = 1.0 / (1.0 + res * res * id2)
				val w = sc * wc
				ipp += w * g * g
				ipd -= w * g
				idd += w
			}
		}
		if (ipp > 1e-18 && idd > 1e-18) {
			val v = 1.0 - (ipd * ipd) / (ipp * idd)
			return if (v > 0.0) v else 0.0
		}
		return 1.0
	}

	/**
	 * Event B (`V_SCH25_SCL`) 2D collinearity + magnitude cold-arm Ch1 guard.
	 * Scales non-swapped Ch1 bin log-likelihoods by `schG` and re-runs `runArmCircularHmm1d`
	 * when Ch2 contributed 0 bins, an unanchored arm proposes a `< 10 deg` step, and Ch1
	 * `(psi, d_eff)` Schur complement is `< 0.25`.
	 * Returns `1` if re-ran, `0` if untouched, `-1` on cooperative abort.
	 */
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
	): Int {
		if (ch2BinsUsed != 0 || abCh1 < 1 || !pubPass) return 0
		val psiPrevDeg: Double
		val isAnch: Boolean
		if ((a.snapArmStateFlags and APPLIED_ARM_STATE_VALID) != 0) {
			psiPrevDeg = heldArmYaw(a.snapHeldArmPair, side)
			isAnch = (a.snapArmStateFlags and (1 shl side)) != 0
		} else {
			val pub = liveResult
			val pubHas = pub.valid &&
				pub.rc == a.segRc[lastSeg] &&
				((pub.armCtrlActiveMask and (1 shl side)) != 0 || pub.obsState[armSlot] != OBS_UNOBSERVABLE)
			psiPrevDeg = if (pubHas) pub.psiBgDeg[armSlot] else 0.0
			isAnch = pubHas
		}
		if (isAnch) return 0
		val psiCandDeg = IkMath.wrapDeg(pubThRad * RAD_TO_DEG)
		if (abs(IkMath.wrapDeg(psiCandDeg - psiPrevDeg)) >= ARM_CH1_SCHUR_GUARD_DPSI_DEG) return 0
		val schG = armCh1FisherSchur(a, nBins, lUa)
		if (schG >= ARM_CH1_SCHUR_GUARD_MAX) return 0
		for (m in 0 until nBins) {
			if (a.gridLocW[LOCW_ARM_CH1_WEFF + m] > 0.0 && a.gridLocW[LOCW_BIN_SWAP + m] < 0.5) {
				val lloM = HMM_LL_OFF + m * ARM_HMM_K
				for (kk in 0 until ARM_HMM_K) {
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
	private fun possibleGripSwitch(a: Arena, bins: Int): Boolean {
		var firstClean = Double.NaN
		var previousAbsolute = 0
		var previousRelative = 0
		for (i in 0 until bins) {
			val off = HMM_BIN_META_OFF + i * HMM_BIN_META_STRIDE
			val quality = a.gridLocW[LOCW_BIN_HAS_RES + i]
			if (quality < 0.5 || a.gridLocW[LOCW_BIN_SWAP + i] > 0.5 || a.gridObs[off + BM_MAD_RES] > 0.015) {
				previousAbsolute = 0
				previousRelative = 0
				continue
			}
			val med = a.gridObs[off + BM_MED_RES]
			val failed = a.gridLocW[LOCW_BIN_MED_ABS + i] > 0.055 || quality >= 1.5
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

	private fun excursionSign(failed: Boolean, shift: Double): Int = when {
		!failed -> 0
		shift > 0.05 -> 1
		shift < -0.05 -> -1
		else -> 0
	}

	/** Runs after this side's HMM has finished using its likelihood/forward scratch. */
	private fun holdFirstArm(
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
			val off = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val weight = a.gridObs[off + BM_WEFF]
			val seg = a.gridObs[off + BM_SEG].roundToInt()
			if (weight <= 0.0 || a.segRc[seg] != a.segRc[lastSeg]) continue
			val q0 = a.gridObs[off + BM_Q0].roundToInt()
			val q1 = a.gridObs[off + BM_Q1].roundToInt()
			val passed = selectArmBinSamples(a, q0, q1, length, radius)
			guard.addBin(
				a.trkBufA, a.trkBufB, a.hmdAhf, ARM_CH_COL1_OFF, ARM_PACK_STRIDE, a.huberActIdx,
				selectedSampleCount(passed), weight, signedWidth, shoulderDistance, length, held,
			)
		}
		return guard.prefersHolding(
			a.trkBufA,
			length,
			forearm,
			held,
			target,
			ARM_HMM_CAUCHY_DELTA_M,
			ARM_HMM_SIGMA_GEOM_M,
			paceArmGuard,
		)
	}

	/**
	 * Evaluates one `dt_bin = 8.0 s` bin's circular Cauchy log-likelihood (`K = 180`) with full
	 * `G3` (reach/bent/tilt/span), `G5(a)` (best-fit residual/inlier), and `G7` (swapped hand),
	 * reusing the `G4` + `G5(b)` bin pre-check cached in `LOCW_BIN_G45_OK`.
	 * Returns `false` on cooperative abort.
	 */
	private fun evalArmBinLogLik(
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
		val llOff = HMM_LL_OFF + m * ARM_HMM_K
		val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
		for (k in 0 until ARM_HMM_K) a.gridObs[llOff + k] = 0.0
		a.gridObs[bmOff + BM_WEFF] = 0.0
		a.gridObs[bmOff + BM_MED_RES] = 0.0
		a.gridObs[bmOff + BM_MAD_RES] = 0.0
		a.gridLocW[LOCW_BIN_SWAP + m] = 0.0
		a.gridLocW[LOCW_BIN_HAS_RES + m] = 0.0
		a.gridLocW[LOCW_BIN_MED_ABS + m] = 0.0

		if (a.gridLocW[LOCW_BIN_G45_OK + m] < 0.5) return true
		val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
		val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
		if (q1 - q0 < 5) return true

		val nPass = selectArmBinSamples(a, q0, q1, lUa, dEff)
		if (nPass < 5) return true
		val nUse = selectedSampleCount(nPass)
		if (nUse < 5) return true

		// Exact ref_v3_1 Cauchy log-likelihood across K = 180 angles (2.0 deg step)
		val delta = ARM_HMM_CAUCHY_DELTA_M
		val d2 = delta * delta
		val invD2 = 1.0 / d2
		val inv2Sig2 = 0.5 / (ARM_HMM_SIGMA_GEOM_M * ARM_HMM_SIGMA_GEOM_M)
		val twoLua = 2.0 * lUa
		val nFullBin = max(10.0, 0.35 * ARM_HMM_DT_BIN_S * 25.0)
		val wb = (ARM_HMM_DT_BIN_S / ARM_HMM_TAU_CORR_S) * min(1.0, nPass / nFullBin)
		val invUse = 1.0 / nUse
		val dLoDeff = max(0.05, boneLowerArmLen - 0.06)
		val dHiDeff = boneLowerArmLen + 0.145
		var kMap = 0
		var maxLL = -1e30
		var kMinVar = -1
		var minVarD = 1e30
		for (k in 0 until ARM_HMM_K) {
			if ((k and 7) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val cg = ARM_HMM_COS[k]
			val sg = ARM_HMM_SIN[k]
			var sumRho = 0.0
			var sumD = 0.0
			var sumD2 = 0.0
			for (u in 0 until nUse) {
				val o = a.huberActIdx[u] * ARM_PACK_STRIDE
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
		val cMap = ARM_HMM_COS[kMap]
		val sMap = ARM_HMM_SIN[kMap]
		var inlCnt = 0
		var closerOtherCnt = 0
		var otherValidCnt = 0
		for (u in 0 until nUse) {
			val o = a.huberActIdx[u] * ARM_PACK_STRIDE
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
				val pShOtherX = a.hmdAhf[j * 3 + 0].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
				val pShOtherY = a.hmdAhf[j * 3 + 1].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
				val pShOtherZ = a.hmdAhf[j * 3 + 2].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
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
			val cMv = ARM_HMM_COS[kMinVar]
			val sMv = ARM_HMM_SIN[kMinVar]
			for (u in 0 until nUse) {
				val o = a.huberActIdx[u] * ARM_PACK_STRIDE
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
		a.gridObs[bmOff + BM_MED_RES] = medSignedRes
		a.gridObs[bmOff + BM_MAD_RES] = madRes
		a.gridLocW[LOCW_BIN_MED_ABS + m] = medAbsRes
		a.gridLocW[LOCW_BIN_HAS_RES + m] = if (kMinVarUsed) 2.0 else 1.0

		// G7: Swapped L/R controller guard (persistent cross-shoulder proximity OR cross-hand residual fit < 0.04 m when own > 0.07 m)
		var binSwapped = otherValidCnt >= 5 && (closerOtherCnt * 10 >= otherValidCnt * 6)
		if (!binSwapped && medAbsRes > 0.07 && otherValidCnt >= 5) {
			var bestCrossMed = 1e9
			var kC = 0
			while (kC < ARM_HMM_K) {
				if ((kC and 7) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
				val cc = ARM_HMM_COS[kC]
				val sc = ARM_HMM_SIN[kC]
				var nCross = 0
				for (u in 0 until nUse) {
					val o = a.huberActIdx[u] * ARM_PACK_STRIDE
					val j = a.trkBufA[o + 9].toInt()
					val rIdx = ringIdx(startSeq + (j shl 1))
					val rfl = a.ringFlags[rIdx]
					if ((rfl and otherHandFlag) == 0 || (rfl and otherHandFrozenFlag) != 0) continue
					val ohx = a.ringHandPos[rIdx * 6 + otherHandOff + 0].toDouble()
					val ohy = a.ringHandPos[rIdx * 6 + otherHandOff + 1].toDouble()
					val ohz = a.ringHandPos[rIdx * 6 + otherHandOff + 2].toDouble()
					if (!ohx.isFinite() || !ohy.isFinite() || !ohz.isFinite() || (ohx * ohx + ohy * ohy + ohz * ohz) <= 1e-8) continue
					val pShOwnX = a.hmdAhf[j * 3 + 0].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
					val pShOwnY = a.hmdAhf[j * 3 + 1].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
					val pShOwnZ = a.hmdAhf[j * 3 + 2].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
					var ux = a.trkBufB[ARM_UARM_OFF + j * 3 + 0].toDouble()
					var uy = a.trkBufB[ARM_UARM_OFF + j * 3 + 1].toDouble()
					var uz = a.trkBufB[ARM_UARM_OFF + j * 3 + 2].toDouble()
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
					if (nCross < SORT_BUF_CAP) a.sortBuf[nCross++] = abs(sqrt(dx * dx + dy * dy + dz * dz) - dEff)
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
			a.gridLocW[LOCW_BIN_SWAP + m] = 1.0
			for (k in 0 until ARM_HMM_K) a.gridObs[llOff + k] = 0.0
			return true
		}

		if (medAbsRes > 0.055 || inlFrac < 0.60) {
			for (k in 0 until ARM_HMM_K) a.gridObs[llOff + k] = 0.0
			return true
		}

		for (k in 0 until ARM_HMM_K) a.gridObs[llOff + k] -= maxLL
		a.gridObs[bmOff + BM_WEFF] = wb
		return true
	}

	/**
	 * Meter-space bent-elbow Channel 2 pass: Pass-1 zero-feedback Ch1-only `m_ua_eff` calibration
	 * (`sig_cal <= 8.0 deg`, `tilt_cal < 45.0 deg`, `phi_cal >= 55.0 deg`, `near_c1 <= 60.0 s`)
	 * followed by forward-only meter-space plane residual log-likelihood addition (`sigma_plane = 0.08 m`).
	 * Split into private zero-alloc helpers to keep hot methods well below 8,000 B bytecode.
	 * Returns `ch2BinsUsed >= 0`, or `-1` on cooperative abort.
	 */
	private fun runArmCh2Pass(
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
		snapPriorTSec: Double,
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
		var mCur = a.gridLocW[LOCW_ARM_CH2_SNAP_M_RAD + side]
		var mVal = a.gridLocW[LOCW_ARM_CH2_SNAP_M_VALID + side]
		var mN = a.gridLocW[LOCW_ARM_CH2_SNAP_M_N + side]
		var mT = a.gridLocW[LOCW_ARM_CH2_SNAP_M_T + side]
		if (hotPlugInChain) {
			mCur = 0.0
			mVal = 0.0
			mN = 0.0
			mT = -1e9
		}

		if (abCh1 >= 2 && nOk > 0) {
			// Pass-1 zero-feedback Ch1-only HMM (useExitPrior = false, useWarmStart = false; leaves HMM_LL_OFF intact)
			if (!runArmCircularHmm1d(
					a, side, armSlot, nBins, isFirstResetAnchor,
					canUseExitPrior = false,
					snapPriorTSec = snapPriorTSec,
					tNextStartSess = tNextStartSess,
					useWarmStart = false,
					epoch = epoch,
					paced = paced,
					startSeq = startSeq,
				)
			) {
				return -1
			}
			for (m in 0 until nBins) {
				a.gridLocW[LOCW_ARM_CH2_PSI_C + m] = 0.0
				a.gridLocW[LOCW_ARM_CH2_MSK_C + m] = 0.0
				if (a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) continue
				val bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
				if (a.gridObs[bmo + BM_SIGLOC] <= ARM_CH2_SIG_CAL_MAX_DEG &&
					a.gridObs[bmo + BM_SLOC] >= ARM_HMM_G8_SLOC_MIN &&
					a.gridObs[bmo + BM_MFAR] >= ARM_HMM_G8_MFAR_MIN_NATS
				) {
					val tMm = a.gridObs[bmo + BM_TSESS]
					var nearC1 = false
					for (j1 in 0 until nBins) {
						if (a.gridLocW[LOCW_ARM_CH1_WEFF + j1] > 0.0 &&
							abs(a.gridObs[HMM_BIN_META_OFF + j1 * HMM_BIN_META_STRIDE + BM_TSESS] - tMm) <= ARM_CH2_NEAR_C1_S
						) {
							nearC1 = true
							break
						}
					}
					if (nearC1) {
						a.gridLocW[LOCW_ARM_CH2_PSI_C + m] = a.gridObs[bmo + BM_THSM]
						a.gridLocW[LOCW_ARM_CH2_MSK_C + m] = 1.0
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
						val alpSs = 1.0 - exp(-dtEff / ARM_CH2_M_TAU_S)
						val alp = if (mN < 3.0) max(alpSs, dn / (mN + dn)) else alpSs
						mCur = IkMath.wrapRad(mCur + alp * IkMath.wrapRad(mWin - mCur))
						if (mCur > ARM_CH2_M_CLAMP_RAD) {
							mCur = ARM_CH2_M_CLAMP_RAD
						} else if (mCur < -ARM_CH2_M_CLAMP_RAD) {
							mCur = -ARM_CH2_M_CLAMP_RAD
						}
						mN += dn
						mT = tWinEnd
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
				if (a.gridLocW[LOCW_BIN_SWAP + m] > 0.5) continue
				val wbP = evalArmBinCh2LogLik(
					a, m, startSeq, armSlot, sgn, ws, sd, lUa,
					a.gridLocW[LOCW_ARM_DEFF_BINS + m], mCur,
					otherHandFlag, otherHandFrozenFlag,
					a.gridLocW[LOCW_ARM_CH1_WEFF + m] > 0.0,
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
	private fun filterArmCh2Col0(
		a: Arena,
		armSlot: Int,
		chainHead: Int,
		nSegs: Int,
		startSeq: Long,
		tau4: Double,
		epoch: Long,
		paced: Boolean,
	): Boolean {
		a.trkBufB.fill(0f, ARM_PHF_OFF, ARM_UARM_OFF)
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
				if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return false
				for (j in jStart until jEnd) {
					if (j < MAX_CACHE) {
						a.trkBufB[ARM_PHF_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
					}
				}
			}
		}
		return true
	}

	/** Computes the 6 meter-space Channel 2 frame coefficients for packed sample `q` into `out6[0..5]` (zero alloc). */
	private fun computeArmCh2Frame(
		a: Arena,
		q: Int,
		signedWs: Double,
		sd: Double,
		out6: DoubleArray,
	) {
		val bo = q * ARM_PACK_STRIDE
		val j = a.trkBufA[bo + 9].toInt()
		val j3 = j * 3
		var ux = a.trkBufB[ARM_UARM_OFF + j3 + 0].toDouble()
		var uy = a.trkBufB[ARM_UARM_OFF + j3 + 1].toDouble()
		var uz = a.trkBufB[ARM_UARM_OFF + j3 + 2].toDouble()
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
		var jx = a.trkBufB[ARM_PHF_OFF + j3 + 0].toDouble()
		var jy = a.trkBufB[ARM_PHF_OFF + j3 + 1].toDouble()
		var jz = a.trkBufB[ARM_PHF_OFF + j3 + 2].toDouble()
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
		val sx = a.hmdAhf[j3 + 0].toDouble() + signedWs * a.trkBufB[j3 + 0].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 0].toDouble()
		val sy = a.hmdAhf[j3 + 1].toDouble() + signedWs * a.trkBufB[j3 + 1].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 1].toDouble()
		val sz = a.hmdAhf[j3 + 2].toDouble() + signedWs * a.trkBufB[j3 + 2].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 2].toDouble()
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
	private fun calArmCh2M(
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
			if (a.gridLocW[LOCW_ARM_CH2_MSK_C + m] < 0.5) continue
			val bmo = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val q0 = a.gridObs[bmo + BM_Q0].roundToInt()
			val q1 = a.gridObs[bmo + BM_Q1].roundToInt()
			if (q1 - q0 < 10) continue
			val dEff = a.gridLocW[LOCW_ARM_DEFF_BINS + m]
			val inv2ld = 1.0 / max(1e-6, 2.0 * lUa * dEff)
			val l2d2 = lUa * lUa + dEff * dEff
			val psi = a.gridLocW[LOCW_ARM_CH2_PSI_C + m]
			val cs = cos(psi)
			val sn = sin(psi)
			var na = 0
			for (q in q0 until q1) {
				if ((q and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -999.0
				val bo = q * ARM_PACK_STRIDE
				val tl = a.trkBufA[bo + 4].toDouble()
				val dSh = a.trkBufA[bo + 5].toDouble()
				val dMin = a.trkBufA[bo + 10].toDouble()
				val dMax = a.trkBufA[bo + 11].toDouble()
				if (tl >= ARM_CH2_TILT_CAL_MAX_DEG || dSh < 0.12 || dSh > lUa + dEff + 0.08) continue
				if (dMin > min(0.45, dEff + 0.08) || dMax < max(0.16, dEff - 0.08)) continue
				val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
				val phi = acos(cPhi)
				if (phi < ARM_CH2_PHI_CAL_MIN_RAD) continue
				computeArmCh2Frame(a, q, signedWs, sd, f6)
				val xn = f6[0] * cs + f6[1] * sn + f6[2]
				val zn = f6[3] * cs + f6[4] * sn + f6[5]
				if (zn <= 0.05) continue
				val rp = hypot(xn, zn)
				if (rp < 0.12) continue
				val beta = sgn * ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / ARM_CH2_PHI0_RAD)
				val xt = dEff * sin(beta)
				val rat = (xt / rp).coerceIn(-0.90, 0.90)
				if (na < a.filtTExt.size) {
					a.filtTExt[na++] = IkMath.wrapRad(atan2(xn, zn) - asin(rat))
				}
			}
			if (na >= 10) {
				a.gridLocW[LOCW_ARM_CH2_BIN_MEDS + nB] = armCircMedRad(a, a.filtTExt, 0, na)
				nB++
				totF += na
			}
		}
		if (nB < 2 && totF < 40) return Double.NaN
		var mv = armCircMedRad(a, a.gridLocW, LOCW_ARM_CH2_BIN_MEDS, nB)
		if (mv > ARM_CH2_M_CLAMP_RAD) {
			mv = ARM_CH2_M_CLAMP_RAD
		} else if (mv < -ARM_CH2_M_CLAMP_RAD) {
			mv = -ARM_CH2_M_CLAMP_RAD
		}
		return mv
	}

	/**
	 * Evaluates one bin's meter-space bent-elbow Channel 2 circular log-likelihood and adds it
	 * onto `gridObs[HMM_LL_OFF + m * ARM_HMM_K ..]` and `BM_WEFF`.
	 * Returns `wb_p >= 0.0`, or `-1.0` on cooperative abort.
	 */
	private fun evalArmBinCh2LogLik(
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
		val llOff = HMM_LL_OFF + m * ARM_HMM_K
		val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
		val q0 = a.gridObs[bmOff + BM_Q0].roundToInt()
		val q1 = a.gridObs[bmOff + BM_Q1].roundToInt()
		if (q1 - q0 < 5) return 0.0

		val g45 = evalArmBinG45Precheck(a, m, startSeq, armSlot, epoch, paced, ARM_CH2_MIN_STD_M)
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
			val bo = q * ARM_PACK_STRIDE
			val tl = a.trkBufA[bo + 4].toDouble()
			val dSh = a.trkBufA[bo + 5].toDouble()
			val dMin = a.trkBufA[bo + 10].toDouble()
			val dMax = a.trkBufA[bo + 11].toDouble()
			if (tl >= ARM_CH2_TILT_MAX_DEG || dSh < 0.12 || dSh > maxReach) continue
			if (dMin > maxDMin || dMax < minDMax) continue
			val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
			val phi = acos(cPhi)
			if (phi <= ARM_CH2_PHI_MIN_RAD) continue
			val wp = armSmoothstep(phi, ARM_CH2_PHI_MIN_RAD, ARM_CH2_PHI_FULL_RAD)
			val wt = 1.0 - armSmoothstep(tl, ARM_CH2_TILT_FULL_DEG, ARM_CH2_TILT_MAX_DEG)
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
			val bo = q * ARM_PACK_STRIDE
			val tl = a.trkBufA[bo + 4].toDouble()
			val dSh = a.trkBufA[bo + 5].toDouble()
			val dMin = a.trkBufA[bo + 10].toDouble()
			val dMax = a.trkBufA[bo + 11].toDouble()
			if (tl >= ARM_CH2_TILT_MAX_DEG || dSh < 0.12 || dSh > maxReach) continue
			if (dMin > maxDMin || dMax < minDMax) continue
			val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
			val phi = acos(cPhi)
			if (phi <= ARM_CH2_PHI_MIN_RAD) continue
			val wp = armSmoothstep(phi, ARM_CH2_PHI_MIN_RAD, ARM_CH2_PHI_FULL_RAD)
			val wt = 1.0 - armSmoothstep(tl, ARM_CH2_TILT_FULL_DEG, ARM_CH2_TILT_MAX_DEG)
			val wi = wp * wt
			if (wi <= 0.01) continue
			if ((seen % st) == 0 && nu < HUBER_CAP) {
				val beta = sgn * ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / ARM_CH2_PHI0_RAD)
				a.huberActIdx[nu] = q
				a.gridLocW[LOCW_ARM_CH2_USE_W + nu] = wi
				a.gridLocW[LOCW_ARM_CH2_USE_XT + nu] = dEff * sin(beta)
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
				val bo = a.huberActIdx[i] * ARM_PACK_STRIDE
				val ju = a.trkBufA[bo + 9].toInt()
				val flr = a.ringFlags[ringIdx(startSeq + (ju shl 1))]
				if ((flr and otherHandFlag) != 0 && (flr and otherHandFrozenFlag) == 0) {
					ov++
					val j3 = ju * 3
					val sx = a.hmdAhf[j3 + 0].toDouble() + osw * a.trkBufB[j3 + 0].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 0].toDouble()
					val sy = a.hmdAhf[j3 + 1].toDouble() + osw * a.trkBufB[j3 + 1].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 1].toDouble()
					val sz = a.hmdAhf[j3 + 2].toDouble() + osw * a.trkBufB[j3 + 2].toDouble() - sd * a.trkBufB[ARM_CH_COL1_OFF + j3 + 2].toDouble()
					val dx = a.trkBufA[bo + 6].toDouble() - sx
					val dy = a.trkBufA[bo + 7].toDouble() - sy
					val dz = a.trkBufA[bo + 8].toDouble() - sz
					if (a.trkBufA[bo + 5].toDouble() > sqrt(dx * dx + dy * dy + dz * dz) + 0.15) co++
				}
			}
			if (ov >= 5 && co * 10 >= ov * 6) {
				a.gridLocW[LOCW_BIN_SWAP + m] = 1.0
				return 0.0
			}
		}

		val cm = cos(mRad)
		val sm = sin(mRad)
		val signedWs = sgn * ws
		val f6 = a.vec6A
		for (i in 0 until nu) {
			computeArmCh2Frame(a, a.huberActIdx[i], signedWs, sd, f6)
			a.gridLocW[LOCW_ARM_CH2_CA + i] = cm * f6[0] - sm * f6[3]
			a.gridLocW[LOCW_ARM_CH2_CB + i] = cm * f6[1] - sm * f6[4]
			a.gridLocW[LOCW_ARM_CH2_CC + i] = cm * f6[2] - sm * f6[5]
			a.gridLocW[LOCW_ARM_CH2_ZA + i] = sm * f6[0] + cm * f6[3]
			a.gridLocW[LOCW_ARM_CH2_ZB + i] = sm * f6[1] + cm * f6[4]
			a.gridLocW[LOCW_ARM_CH2_ZC + i] = sm * f6[2] + cm * f6[5]
		}

		val dp = 1.2 * ARM_CH2_SIGMA_PLANE_M
		val dp2 = dp * dp
		val invDp2 = 1.0 / dp2
		val inv2s2 = 0.5 / (ARM_CH2_SIGMA_PLANE_M * ARM_CH2_SIGMA_PLANE_M)
		val invSw = 1.0 / swSub
		val wbP = (ARM_HMM_DT_BIN_S / ARM_HMM_TAU_CORR_S) *
			min(1.0, sumWAll / max(10.0, 0.35 * ARM_HMM_DT_BIN_S * 25.0))
		var mxll = -1e30
		for (k in 0 until ARM_HMM_K) {
			if ((k and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1.0
			val cs = ARM_HMM_COS[k]
			val sn = ARM_HMM_SIN[k]
			var sr = 0.0
			for (i in 0 until nu) {
				val xc = a.gridLocW[LOCW_ARM_CH2_CA + i] * cs + a.gridLocW[LOCW_ARM_CH2_CB + i] * sn + a.gridLocW[LOCW_ARM_CH2_CC + i]
				val zc = a.gridLocW[LOCW_ARM_CH2_ZA + i] * cs + a.gridLocW[LOCW_ARM_CH2_ZB + i] * sn + a.gridLocW[LOCW_ARM_CH2_ZC + i]
				val rl = xc - a.gridLocW[LOCW_ARM_CH2_USE_XT + i]
				val rb = if (zc < 0.0) -zc else 0.0
				sr += a.gridLocW[LOCW_ARM_CH2_USE_W + i] * dp2 * ln1p((rl * rl + rb * rb) * invDp2)
			}
			val llTot = a.gridObs[llOff + k] - wbP * inv2s2 * (sr * invSw)
			a.gridObs[llOff + k] = llTot
			if (llTot > mxll) mxll = llTot
		}
		for (k in 0 until ARM_HMM_K) a.gridObs[llOff + k] -= mxll
		a.gridObs[bmOff + BM_WEFF] += wbP
		return wbP
	}

	private fun armSmoothstep(x: Double, lo: Double, hi: Double): Double {
		if (hi <= lo) return if (x >= hi) 1.0 else 0.0
		val t = (x - lo) / (hi - lo)
		if (t <= 0.0) return 0.0
		if (t >= 1.0) return 1.0
		return t * t * (3.0 - 2.0 * t)
	}

	private fun armCircMedRad(a: Arena, src: DoubleArray, srcOff: Int, n: Int): Double {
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
	): Boolean {
		val qRad = ARM_HMM_Q_DEG_RT_S * DEG_TO_RAD
		val slipSigRad = ARM_HMM_RST_SLIP_SIG_DEG * DEG_TO_RAD
		val unifLogP = -ln(ARM_HMM_K.toDouble())
		val workA = HMM_WORK_A_OFF
		val workB = HMM_WORK_B_OFF

		// 1. Forward pass (m = 0 until nBins)
		for (m in 0 until nBins) {
			if ((m and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val curSeg = a.gridObs[bmOff + BM_SEG].roundToInt()
			val llOff = HMM_LL_OFF + m * ARM_HMM_K
			val alphaOff = HMM_ALPHA_OFF + m * ARM_HMM_K

			if (m == 0) {
				if (canUseExitPrior) {
					val dtGap = max(0.0, a.gridObs[bmOff + BM_TSESS] - snapPriorTSec)
					val sigGap = qRad * sqrt(min(300.0, max(dtGap, 0.1)))
					for (k in 0 until ARM_HMM_K) a.gridObs[workB + k] = a.gridLocW[LOCW_ARM_PRIOR_SNAP + side * ARM_HMM_K + k]
					if (dtGap <= 0.1) {
						for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[workB + k]
					} else if (sigGap <= 2.5 * DEG_TO_RAD) {
						buildArm7TapKernel(sigGap, a.vec9A)
						convolveArmLog7Tap(a, a.gridObs, workB, a.vec9A, a.gridObs, workA)
					} else {
						buildArmWrappedGaussianKernel(0.0, sigGap, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
						convolveArmLogFull(a, a.gridObs, workB, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workA)
					}
				} else if (isFirstResetAnchor) {
					for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = ARM_HMM_LP_RST[k]
				} else {
					for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = unifLogP
				}
			} else {
				val prevBmOff = HMM_BIN_META_OFF + (m - 1) * HMM_BIN_META_STRIDE
				val prevSeg = a.gridObs[prevBmOff + BM_SEG].roundToInt()
				val prevAlphaOff = HMM_ALPHA_OFF + (m - 1) * ARM_HMM_K
				val dtM = max(0.1, a.gridObs[bmOff + BM_TSESS] - a.gridObs[prevBmOff + BM_TSESS])
				if (curSeg != prevSeg) {
					// Pure-yaw reset boundary: exact Delta_hw shift + slip mixture + wide reset prior
					val dhw = a.chainDhw[curSeg * NUM_IMUS + armSlot]
					val lDiff = a.chainLDiff[curSeg * NUM_IMUS + armSlot]
					val sigC = hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * sqrt(min(300.0, dtM)))
					if (lDiff >= 5.0) {
						buildArmWrappedGaussianKernel(-dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
					} else {
						buildArmWrappedGaussianKernel(-dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
					}
					if (checkAbortNow(paced, epoch, startSeq)) return false
					convolveArmLogFull(a, a.gridObs, prevAlphaOff, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workA)
					for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] += ARM_HMM_LP_RST[k]
					normalizeLogDistInPlace(a.gridObs, workA)
				} else if (abs(dtM - ARM_HMM_DT_BIN_S) < 0.05) {
					convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, ARM_HMM_K7_STEP, a.gridObs, workA)
				} else {
					buildArm7TapKernel(qRad * sqrt(min(300.0, dtM)), a.vec9A)
					convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, a.vec9A, a.gridObs, workA)
				}
			}
			for (k in 0 until ARM_HMM_K) a.gridObs[alphaOff + k] = a.gridObs[workA + k] + a.gridObs[llOff + k]
			normalizeLogDistInPlace(a.gridObs, alphaOff)
		}

		// Capture strictly exiting-only forward logAlpha prior for next 30 s stride (zero double-counting!)
		if (useWarmStart) {
			var mExit = -1
			for (m in 0 until nBins) {
				if (a.gridObs[HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE + BM_TSESS] < tNextStartSess) {
					mExit = m
				}
			}
			if (mExit >= 0) {
				val exitOff = HMM_ALPHA_OFF + mExit * ARM_HMM_K
				val exitBmOff = HMM_BIN_META_OFF + mExit * HMM_BIN_META_STRIDE
				var exitSeg = a.gridObs[exitBmOff + BM_SEG].roundToInt()
				var exitT = a.gridObs[exitBmOff + BM_TSESS]
				for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[exitOff + k]
				// If a pure-yaw reset lies inside [exitT, tNextStartSess), transport forward to match next window's segRc[0]
				if (mExit + 1 < nBins) {
					val nextSeg = a.gridObs[HMM_BIN_META_OFF + (mExit + 1) * HMM_BIN_META_STRIDE + BM_SEG].roundToInt()
					if (nextSeg != exitSeg && a.segTSess0[nextSeg] <= tNextStartSess) {
						val dhw = a.chainDhw[nextSeg * NUM_IMUS + armSlot]
						val lDiff = a.chainLDiff[nextSeg * NUM_IMUS + armSlot]
						val dtGap = max(0.0, a.segTSess0[nextSeg] - exitT)
						val sigC = hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * sqrt(min(300.0, dtGap)))
						if (lDiff >= 5.0) {
							buildArmWrappedGaussianKernel(-dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
						} else {
							buildArmWrappedGaussianKernel(-dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
						}
						convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, LOCW_KERN_WORK, a.gridObs, workB)
						for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[workB + k] + ARM_HMM_LP_RST[k]
						normalizeLogDistInPlace(a.gridObs, workA)
						exitSeg = nextSeg
						exitT = a.segTSess0[nextSeg]
					}
				}
				System.arraycopy(a.gridObs, workA, a.gridLocW, LOCW_ARM_PRIOR_CAND + side * ARM_HMM_K, ARM_HMM_K)
				a.armCandValid[side] = true
				a.armCandRc[side] = a.segRc[exitSeg]
				a.armCandTSec[side] = exitT
			}
		}

		// 2. Streaming backward pass (2-row logBetaCur / logBetaNext) + marginal posterior stats
		var betaCurOff = HMM_BETA_CUR_OFF
		var betaNextOff = HMM_BETA_NEXT_OFF
		for (k in 0 until ARM_HMM_K) a.gridObs[betaCurOff + k] = 0.0

		for (m in (nBins - 1) downTo 0) {
			if ((m and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val bmOff = HMM_BIN_META_OFF + m * HMM_BIN_META_STRIDE
			val alphaOff = HMM_ALPHA_OFF + m * ARM_HMM_K

			// Combine logAlpha + logBetaCur -> normalized posterior logPost in workA
			var maxLp = -1e30
			var kMap = 0
			for (k in 0 until ARM_HMM_K) {
				val lp = a.gridObs[alphaOff + k] + a.gridObs[betaCurOff + k]
				a.gridObs[workA + k] = lp
				if (lp > maxLp) {
					maxLp = lp
					kMap = k
				}
			}
			var sumExp = 0.0
			for (k in 0 until ARM_HMM_K) {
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
			for (d in -ARM_HMM_LOC_HALF_CELLS..ARM_HMM_LOC_HALF_CELLS) {
				var idx = kMap + d
				if (idx < 0) {
					idx += ARM_HMM_K
				} else if (idx >= ARM_HMM_K) {
					idx -= ARM_HMM_K
				}
				val pk = a.gridObs[workB + idx] * invSum
				sLoc += pk
				cLoc += pk * ARM_HMM_COS[idx]
				sLocSin += pk * ARM_HMM_SIN[idx]
			}
			val phiMap = ARM_HMM_PHI[kMap]
			val rLocHyp = hypot(cLoc, sLocSin)
			val thSm = if (sLoc > 0.1 && rLocHyp > 1e-12) atan2(sLocSin, cLoc) else phiMap
			val rLocNorm = (rLocHyp / max(sLoc, 1e-12)).coerceIn(1e-12, 1.0 - 1e-12)
			val sigLoc = (sqrt(max(0.0, -2.0 * ln(rLocNorm))) * RAD_TO_DEG).coerceIn(ARM_HMM_SIG_MIN_DEG, ARM_HMM_SIG_MAX_DEG)

			// Far-mode (|psi - psi_MAP| > 45 deg -> cell distance > 22) log-odds margin in nats
			var maxFarLp = -1e30
			for (k in 0 until ARM_HMM_K) {
				var distCell = abs(k - kMap)
				if (distCell > ARM_HMM_K - distCell) distCell = ARM_HMM_K - distCell
				if (distCell > ARM_HMM_FAR_CELLS) {
					val lp = a.gridObs[workA + k]
					if (lp > maxFarLp) maxFarLp = lp
				}
			}
			val mFar = (a.gridObs[workA + kMap] - lse) - (maxFarLp - lse)

			a.gridObs[bmOff + BM_THSM] = thSm
			a.gridObs[bmOff + BM_SIGLOC] = sigLoc
			a.gridObs[bmOff + BM_SLOC] = sLoc
			a.gridObs[bmOff + BM_MFAR] = mFar

			// Step backward from m to m - 1
			if (m > 0) {
				val curSeg = a.gridObs[bmOff + BM_SEG].roundToInt()
				val prevBmOff = HMM_BIN_META_OFF + (m - 1) * HMM_BIN_META_STRIDE
				val prevSeg = a.gridObs[prevBmOff + BM_SEG].roundToInt()
				val llOff = HMM_LL_OFF + m * ARM_HMM_K
				val dtM = max(0.1, a.gridObs[bmOff + BM_TSESS] - a.gridObs[prevBmOff + BM_TSESS])
				if (curSeg != prevSeg) {
					for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[betaCurOff + k] + a.gridObs[llOff + k] + ARM_HMM_LP_RST[k]
					normalizeLogDistInPlace(a.gridObs, workA)
					val dhw = a.chainDhw[curSeg * NUM_IMUS + armSlot]
					val lDiff = a.chainLDiff[curSeg * NUM_IMUS + armSlot]
					val sigC = hypot(ARM_HMM_RST_CONT_SIG_DEG * DEG_TO_RAD, qRad * sqrt(min(300.0, dtM)))
					if (lDiff >= 5.0) {
						buildArmWrappedGaussianKernel(+dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
					} else {
						buildArmWrappedGaussianKernel(+dhw, sigC, ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, LOCW_KERN_WORK)
					}
					if (checkAbortNow(paced, epoch, startSeq)) return false
					convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, LOCW_KERN_WORK, a.gridObs, betaNextOff)
				} else {
					for (k in 0 until ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[betaCurOff + k] + a.gridObs[llOff + k]
					normalizeLogDistInPlace(a.gridObs, workA)
					if (abs(dtM - ARM_HMM_DT_BIN_S) < 0.05) {
						convolveArmLog7Tap(a, a.gridObs, workA, ARM_HMM_K7_STEP, a.gridObs, betaNextOff)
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

	internal fun interpArmBinYawRad(a: Arena, bin0: Int, bin1: Int, tRel: Double): Double {
		if (bin1 <= bin0) return 0.0
		if (bin1 - bin0 == 1) return a.gridObs[HMM_BIN_META_OFF + bin0 * HMM_BIN_META_STRIDE + BM_THSM]
		var lo = bin0
		var hi = bin1 - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (a.gridObs[HMM_BIN_META_OFF + mid * HMM_BIN_META_STRIDE + BM_TREL] < tRel) lo = mid + 1 else hi = mid
		}
		if (lo == bin0) return a.gridObs[HMM_BIN_META_OFF + bin0 * HMM_BIN_META_STRIDE + BM_THSM]
		val off0 = HMM_BIN_META_OFF + (lo - 1) * HMM_BIN_META_STRIDE
		val off1 = HMM_BIN_META_OFF + lo * HMM_BIN_META_STRIDE
		val t0 = a.gridObs[off0 + BM_TREL]
		val t1 = a.gridObs[off1 + BM_TREL]
		val th0 = a.gridObs[off0 + BM_THSM]
		val th1 = a.gridObs[off1 + BM_THSM]
		val frac = ((tRel - t0) / max(1e-6, t1 - t0)).coerceIn(0.0, 1.0)
		return IkMath.wrapRad(th0 + frac * IkMath.wrapRad(th1 - th0))
	}

	private fun normalizeLogDistInPlace(buf: DoubleArray, off: Int) {
		var m = -1e30
		for (k in 0 until ARM_HMM_K) {
			val v = buf[off + k]
			if (v > m) m = v
		}
		if (!m.isFinite()) {
			val u = -ln(ARM_HMM_K.toDouble())
			for (k in 0 until ARM_HMM_K) buf[off + k] = u
			return
		}
		var sum = 0.0
		for (k in 0 until ARM_HMM_K) sum += exp(buf[off + k] - m)
		val lse = m + ln(max(sum, 1e-300))
		for (k in 0 until ARM_HMM_K) buf[off + k] -= lse
	}

	private fun buildArm7TapKernel(sigmaRad: Double, out7: DoubleArray) {
		val dphi = 2.0 * PI / ARM_HMM_K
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

	private fun convolveArmLog7Tap(
		a: Arena,
		srcBuf: DoubleArray,
		srcOff: Int,
		k7: DoubleArray,
		dstBuf: DoubleArray,
		dstOff: Int,
	) {
		var m = -1e30
		for (k in 0 until ARM_HMM_K) {
			val v = srcBuf[srcOff + k]
			if (v > m) m = v
		}
		if (!m.isFinite()) {
			val u = -ln(ARM_HMM_K.toDouble())
			for (k in 0 until ARM_HMM_K) dstBuf[dstOff + k] = u
			return
		}
		var sumP = 0.0
		for (k in 0 until ARM_HMM_K) {
			val p = exp(srcBuf[srcOff + k] - m)
			a.huberTx[k] = p
			sumP += p
		}
		val invSum = 1.0 / max(sumP, 1e-300)
		for (k in 0 until ARM_HMM_K) a.huberTx[k] *= invSum
		val keep = 1.0 - ARM_HMM_UNIF_SLIP
		val slipUnif = ARM_HMM_UNIF_SLIP / ARM_HMM_K
		for (k in 0 until ARM_HMM_K) {
			var conv = 0.0
			for (d in -3..3) {
				var idx = k - d
				if (idx < 0) {
					idx += ARM_HMM_K
				} else if (idx >= ARM_HMM_K) {
					idx -= ARM_HMM_K
				}
				conv += k7[d + 3] * a.huberTx[idx]
			}
			dstBuf[dstOff + k] = ln(max(keep * conv + slipUnif, 1e-300))
		}
		normalizeLogDistInPlace(dstBuf, dstOff)
	}

	private fun buildArmWrappedGaussianKernel(
		shiftRad: Double,
		sigmaRad: Double,
		pSlip: Double,
		slipSigRad: Double,
		outBuf: DoubleArray,
		outOff: Int,
	) {
		val dphi = 2.0 * PI / ARM_HMM_K
		val sEff = max(sigmaRad, 0.25 * dphi)
		val inv2s2 = 0.5 / (sEff * sEff)
		val twoPi = 2.0 * PI
		var sumG = 0.0
		for (k in 0 until ARM_HMM_K) {
			val d1 = IkMath.wrapRad(k * dphi - shiftRad)
			val d2 = d1 + twoPi
			val d3 = d1 - twoPi
			val g = exp(-(d1 * d1) * inv2s2) + exp(-(d2 * d2) * inv2s2) + exp(-(d3 * d3) * inv2s2)
			outBuf[outOff + k] = g
			sumG += g
		}
		val invG = 1.0 / max(sumG, 1e-300)
		for (k in 0 until ARM_HMM_K) outBuf[outOff + k] *= invG
		if (pSlip > 0.0) {
			val ssEff = max(slipSigRad, dphi)
			val inv2ss2 = 0.5 / (ssEff * ssEff)
			var sumS = 0.0
			for (k in 0 until ARM_HMM_K) {
				val d1 = IkMath.wrapRad(k * dphi - shiftRad)
				val d2 = d1 + twoPi
				val d3 = d1 - twoPi
				sumS += exp(-(d1 * d1) * inv2ss2) + exp(-(d2 * d2) * inv2ss2) + exp(-(d3 * d3) * inv2ss2)
			}
			val invS = 1.0 / max(sumS, 1e-300)
			var sumTot = 0.0
			for (k in 0 until ARM_HMM_K) {
				val d1 = IkMath.wrapRad(k * dphi - shiftRad)
				val d2 = d1 + twoPi
				val d3 = d1 - twoPi
				val gs = (exp(-(d1 * d1) * inv2ss2) + exp(-(d2 * d2) * inv2ss2) + exp(-(d3 * d3) * inv2ss2)) * invS
				val v = (1.0 - pSlip) * outBuf[outOff + k] + pSlip * gs
				outBuf[outOff + k] = v
				sumTot += v
			}
			val invTot = 1.0 / max(sumTot, 1e-300)
			for (k in 0 until ARM_HMM_K) outBuf[outOff + k] *= invTot
		}
	}

	private fun convolveArmLogFull(
		a: Arena,
		srcBuf: DoubleArray,
		srcOff: Int,
		kernBuf: DoubleArray,
		kernOff: Int,
		dstBuf: DoubleArray,
		dstOff: Int,
	) {
		var m = -1e30
		for (k in 0 until ARM_HMM_K) {
			val v = srcBuf[srcOff + k]
			if (v > m) m = v
		}
		if (!m.isFinite()) {
			val u = -ln(ARM_HMM_K.toDouble())
			for (k in 0 until ARM_HMM_K) dstBuf[dstOff + k] = u
			return
		}
		var sumP = 0.0
		for (k in 0 until ARM_HMM_K) {
			val p = exp(srcBuf[srcOff + k] - m)
			a.huberTx[k] = p
			sumP += p
		}
		val invSum = 1.0 / max(sumP, 1e-300)
		for (j in 0 until ARM_HMM_K) a.huberTx[j] *= invSum
		for (k in 0 until ARM_HMM_K) {
			var conv = 0.0
			for (j in 0 until ARM_HMM_K) {
				var d = k - j
				if (d < 0) d += ARM_HMM_K
				conv += kernBuf[kernOff + d] * a.huberTx[j]
			}
			dstBuf[dstOff + k] = ln(max(conv, 1e-300))
		}
		normalizeLogDistInPlace(dstBuf, dstOff)
	}

	// -------------------------------------------------------------------------
	// Mounting Pass (Cue A/C/B + Circular Fisher Prior)
	// -------------------------------------------------------------------------

	/**
	 * Non-causal Cue A (full-torso bends) + Cue C (drift-separated walk torso) + Cue B (indoor walk legs)
	 * mounting estimator on slots `0..6` ONLY (NO parked knee-hinge!), fused with strictly exiting-only
	 * circular Fisher prior (`f_scale = (1 / 0.20) / (3.5 deg)^2`).
	 */
	private fun runMountingPassForLatestEpoch(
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
			if (!zpFiltFilt1ChPaced(a, epSeq0, ns, dtMed, tau3, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) return -1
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
			if (!zpSvf41ChPaced(a, epSeq0, ns, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq)) return -1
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
		if (!zpSvf41ChPaced(a, epSeq0, ns, dtMed, SVF4_FC_HZ, GAP_RESET_S, epoch, paced, startSeq)) return -1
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
			a.trkBufA[MNT_HY_OFF + i] = hmdYawRadFromMat3(a.vec9A, 0).toFloat()
			val fl = a.segFlags[epOff + i].toInt()
			val rfl = a.ringFlags[rIdx]
			val hmdOk = (fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) == 0 &&
				(rfl and RFLAG_NAT_OK) != 0 &&
				(rfl and RFLAG_PAUSE) == 0 &&
				(rfl and reqAllMountMask) == reqAllMountMask
			var minRy = 1.0
			var maxOmDeg = 0.0
			if (hmdOk) {
				for (k in 0 until MOUNT_SLOTS) {
					if (mode6T && k == 1) continue
					minRy = min(minRy, a.segUpY7[(epOff + i) * MOUNT_SLOTS + k].toDouble() * INV_I16)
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
				a.segFlags[epOff + i] = (fl or SFLAG_STRICT_UP).toByte()
			} else {
				a.segFlags[epOff + i] = (fl and SFLAG_STRICT_UP.inv()).toByte()
			}
		}
		val yStandRef = if (nStandY >= 15) sumStandY / nStandY else max(0.85, standHmdY)
		val bodyH = expectedBodyHeightM.coerceIn(1.00, 2.20)
		for (i in 0 until ns) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			val py = a.trkBufA[i * 3 + 1].toDouble()
			a.trkBufB[MNT_HRAT_OFF + i] = (1.0 - (yStandRef - py) / bodyH).toFloat()
		}
		// Nearest upright distance (forward + backward) -> trkBufB[MNT_DISTUP_OFF..]
		var lastUpT = -1e9
		for (i in 0 until ns) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			val ti = a.ringTSec[ringIdx(epSeq0 + i)] - t0Abs
			if ((a.segFlags[epOff + i].toInt() and SFLAG_STRICT_UP) != 0) lastUpT = ti
			a.trkBufB[MNT_DISTUP_OFF + i] = (ti - lastUpT).toFloat()
		}
		var nextUpT = 1e9
		for (i in (ns - 1) downTo 0) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			val ti = a.ringTSec[ringIdx(epSeq0 + i)] - t0Abs
			if ((a.segFlags[epOff + i].toInt() and SFLAG_STRICT_UP) != 0) nextUpT = ti
			val bwd = (nextUpT - ti).toFloat()
			if (bwd < a.trkBufB[MNT_DISTUP_OFF + i]) a.trkBufB[MNT_DISTUP_OFF + i] = bwd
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
				a.trkBufA[MNT_SPD_OFF + i] = hypot(vx, vz).toFloat()
				a.trkBufA[MNT_WDIR_OFF + i] = atan2(-vx, -vz).toFloat()
				a.hmdAhf[i] = vy.toFloat()
			} else {
				a.trkBufA[MNT_SPD_OFF + i] = 0f
				a.trkBufA[MNT_WDIR_OFF + i] = 0f
				a.hmdAhf[i] = 0f
			}
		}

		// Compute Cue C and Cue B contiguous walk bout durations into trkBufB
		computeMountWalkBouts(a, epOff, epSeq0, ns, hLag)
		if (checkAbortNow(paced, epoch, startSeq)) return -1

		// Evaluate Cue A + Cue C (slots 0..2) and Cue B (slots 3..6) every 0.20 s -> pool via Cauchy IRLS + Fisher
		val sigWRad = 3.5 * DEG_TO_RAD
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
			val thCos = if (k == 2) COS_20_DEG else COS_25_DEG
			val limAz = if (k == 1) 22.0 else 12.0
			for (ti in 0 until nTicks) {
				if (checkAbortActiveNow()) return -1
				val tc = ti * 0.20
				val cIdx = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
				val isExit = (a.segFlags[epOff + cIdx].toInt() and SFLAG_EXIT_SLICE) != 0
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
				if (a.trkBufB[MNT_BOUTC_OFF + cIdx] >= 0.80f &&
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
							a.gridObs[cueCBase + nObsC * 3 + 2] = 4.5 * DEG_TO_RAD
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
				val mClampedRad = muRad.coerceIn(-30.0 * DEG_TO_RAD, 30.0 * DEG_TO_RAD)
				val fWin = (nUse * 0.20) * fScale
				fuseMountWithPrior(a, k, mClampedRad, fWin, nExUse * 0.20 * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
			} else if (useMp && a.snapMountPriorF[k] > 1e-6) {
				outMountFisher[k] = a.snapMountPriorF[k]
				outMBgDeg[k] = atan2(a.snapMountPriorS[k], a.snapMountPriorC[k]) * RAD_TO_DEG
			}
		}

		// Leg zones (3,5) and (4,6): Cue B indoor forward walk + knee-roll & calm-stance knee-yaw guards
		for (zIdx in 0 until 2) {
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			val thK = if (zIdx == 0) 3 else 4
			val shK = if (zIdx == 0) 5 else 6
			val boutOff = if (zIdx == 0) MNT_BOUTZ0_OFF else MNT_BOUTZ1_OFF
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
				val isExit = (a.segFlags[epOff + cIdx].toInt() and SFLAG_EXIT_SLICE) != 0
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
				val muTh = rampDeadbandRad(cauchyPoolMountRad(a, 0, nTh), 5.5, 4.0).coerceIn(-30.0 * DEG_TO_RAD, 30.0 * DEG_TO_RAD)
				if (checkAbortNow(paced, epoch, startSeq)) return -1
				val thRollOk = abs(muTh * RAD_TO_DEG) <= 5.5 || validateThighKneeRoll(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, thK, shK, muTh)
				if (checkAbortNow(paced, epoch, startSeq)) return -1
				if (thRollOk) {
					fuseMountWithPrior(a, thK, muTh, (nTh * 0.20) * fScale, (nExTh * 0.20) * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
				} else if (useMp && a.snapMountPriorF[thK] > 1e-6) {
					outMountFisher[thK] = a.snapMountPriorF[thK]
					outMBgDeg[thK] = atan2(a.snapMountPriorS[thK], a.snapMountPriorC[thK]) * RAD_TO_DEG
				}
			} else if (useMp && a.snapMountPriorF[thK] > 1e-6) {
				outMountFisher[thK] = a.snapMountPriorF[thK]
				outMBgDeg[thK] = atan2(a.snapMountPriorS[thK], a.snapMountPriorC[thK]) * RAD_TO_DEG
			}
			// Shin validation: deadband 10.0 deg + calm-stance vs walk knee-yaw guard (<= 6.5 deg)
			if (nSh >= 10 && nSh * 0.20 >= 2.00) {
				val muSh = rampDeadbandRad(cauchyPoolMountRad(a, shBase, nSh), 10.0, 4.0).coerceIn(-30.0 * DEG_TO_RAD, 30.0 * DEG_TO_RAD)
				if (checkAbortNow(paced, epoch, startSeq)) return -1
				val shCalmOk = abs(muSh * RAD_TO_DEG) <= 5.0 ||
					validateShinCalmVsWalkYaw(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, thK, shK, mode6T, shBase, nSh, t0Abs)
				if (checkAbortNow(paced, epoch, startSeq)) return -1
				if (shCalmOk) {
					fuseMountWithPrior(a, shK, muSh, (nSh * 0.20) * fScale, (nExSh * 0.20) * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
				} else if (useMp && a.snapMountPriorF[shK] > 1e-6) {
					outMountFisher[shK] = a.snapMountPriorF[shK]
					outMBgDeg[shK] = atan2(a.snapMountPriorS[shK], a.snapMountPriorC[shK]) * RAD_TO_DEG
				}
			} else if (useMp && a.snapMountPriorF[shK] > 1e-6) {
				outMountFisher[shK] = a.snapMountPriorF[shK]
				outMBgDeg[shK] = atan2(a.snapMountPriorS[shK], a.snapMountPriorC[shK]) * RAD_TO_DEG
			}
		}

		// Persistent mountPriorC/S/F update is deferred to Step 13 atomic arenaLock commit!
		return 1
	}

	private fun fuseMountWithPrior(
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
		outDeg[k] = if (fTot > 1e-6) atan2(sPr + fWin * sin(mRad), cPr + fWin * cos(mRad)) * RAD_TO_DEG else 0.0
		if (fEx > 1e-6) {
			exF[k] = fEx
			exC[k] = fEx * cos(mRad)
			exS[k] = fEx * sin(mRad)
		}
	}

	private fun computeMountWalkBouts(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int) {
		for (z in 0 until 3) {
			val dstOff = when (z) {
				0 -> MNT_BOUTC_OFF
				1 -> MNT_BOUTZ0_OFF
				else -> MNT_BOUTZ1_OFF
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

	private fun isMountWalkSoft(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int, i: Int): Boolean {
		val fl = a.segFlags[epOff + i].toInt()
		val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
		if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) != 0) return false
		if ((rfl and RFLAG_NAT_OK) == 0 || (rfl and RFLAG_PAUSE) != 0) return false
		if (a.trkBufA[MNT_SPD_OFF + i] < 0.38f) return false
		return abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) <= 26.0
	}

	private fun isMountWalkStep(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int, i: Int, mode: Int, thK: Int): Boolean {
		val fl = a.segFlags[epOff + i].toInt()
		val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
		if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) != 0) return false
		if ((rfl and RFLAG_NAT_OK) == 0 || (rfl and RFLAG_PAUSE) != 0) return false
		if ((rfl and (1 shl 0)) == 0 || (rfl and (1 shl 2)) == 0) return false
		if (a.trkBufB[MNT_HRAT_OFF + i] < 0.80f) return false
		val vy = a.hmdAhf[i]
		if (vy < -0.15f || abs(vy) > 0.25f) return false
		val acXz = a.trkBufB[i]
		val acY = a.filtFwd[i]
		if (acXz < 0.12f || acXz > 1.35f || acY > 2.8) return false
		if (a.trkBufA[MNT_SPD_OFF + i] < 0.48f) return false
		if (abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 26.0) return false
		if (abs(centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 34.0) return false
		val hpY = a.segUpY7[(epOff + i) * MOUNT_SLOTS + 0] * INV_I16
		val chY = a.segUpY7[(epOff + i) * MOUNT_SLOTS + 2] * INV_I16
		if (hpY < 0.80 || chY < 0.78) return false
		val dw = abs(IkMath.wrapDeg((a.trkBufA[MNT_WDIR_OFF + i] - a.trkBufA[MNT_HY_OFF + i]) * RAD_TO_DEG))
		if (mode == 0) {
			return dw <= 16.0 || dw >= 164.0
		}
		if (dw > 16.0 || (rfl and (1 shl thK)) == 0) return false
		return (a.segUpY7[(epOff + i) * MOUNT_SLOTS + thK] * INV_I16) >= 0.58
	}

	private fun centeredHmdTurnRateDeg(a: Arena, epSeq0: Long, ns: Int, hLag: Int, i: Int): Double {
		val i0 = max(0, i - hLag)
		val i1 = min(ns - 1, i + hLag)
		val dt = a.ringTSec[ringIdx(epSeq0 + i1)] - a.ringTSec[ringIdx(epSeq0 + i0)]
		if (dt < 0.15) return 999.0
		return IkMath.wrapRad((a.trkBufA[MNT_HY_OFF + i1] - a.trkBufA[MNT_HY_OFF + i0]).toDouble()) * RAD_TO_DEG / dt
	}

	private fun centeredHipTurnRateDeg(a: Arena, epSeq0: Long, ns: Int, hLag: Int, i: Int): Double {
		val i0 = max(0, i - hLag)
		val i1 = min(ns - 1, i + hLag)
		val dt = a.ringTSec[ringIdx(epSeq0 + i1)] - a.ringTSec[ringIdx(epSeq0 + i0)]
		if (dt < 0.15) return 999.0
		unpackQuat3ToMat3(a.ringImuQ3, ringIdx(epSeq0 + i0) * 27, a.vec9H, 0)
		val y0 = verticalYawRadFromMat3(a.vec9H, 0)
		unpackQuat3ToMat3(a.ringImuQ3, ringIdx(epSeq0 + i1) * 27, a.vec9H, 0)
		val y1 = verticalYawRadFromMat3(a.vec9H, 0)
		return IkMath.wrapRad(y1 - y0) * RAD_TO_DEG / dt
	}

	private fun slotOmMagDegAt(a: Arena, epSeq0: Long, i: Int, k: Int): Double {
		if (i <= 0) return 0.0
		val rIdx = ringIdx(epSeq0 + i)
		val pIdx = ringIdx(epSeq0 + i - 1)
		val dt = a.ringTSec[rIdx] - a.ringTSec[pIdx]
		if (dt <= 1e-4 || dt > 0.12) return 0.0
		return quatAngleDegFromUnit3(a.ringImuQ3, pIdx * 27 + k * 3, rIdx * 27 + k * 3) / dt
	}

	private fun slotWorldOmegaAt(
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

	private fun torsoEdgeOmegaDiffDegAt(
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
			best = sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
		}
		if (k == 1 && !mode6T) {
			if (slotWorldOmegaAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, 2, a.vec6B, 3)) {
				val dx = a.vec6B[0] - a.vec6B[3]
				val dy = a.vec6B[1] - a.vec6B[4]
				val dz = a.vec6B[2] - a.vec6B[5]
				val d2 = sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
				if (d2 < best) best = d2
			}
		}
		return if (best < 1e8) best else 0.0
	}

	private fun isCueAFrameValid(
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
		if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) != 0) return false
		if ((rfl and RFLAG_NAT_OK) == 0 || (rfl and RFLAG_PAUSE) != 0 || (rfl and reqMask) != reqMask) return false
		if (a.trkBufB[MNT_DISTUP_OFF + i] > 5.0f) return false
		val hr = a.trkBufB[MNT_HRAT_OFF + i]
		if (hr < 0.52f || hr > 0.87f) return false
		if (abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 35.0) return false
		if (abs(centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 40.0) return false
		val uBase = (epOff + i) * MOUNT_SLOTS
		if (a.segUpY7[uBase + 5] * INV_I16 <= 0.84 || a.segUpY7[uBase + 6] * INV_I16 <= 0.84) return false
		if (a.segUpY7[uBase + 3] * INV_I16 <= 0.45 || a.segUpY7[uBase + 4] * INV_I16 <= 0.45) return false
		val ryHp = a.segUpY7[uBase + 0] * INV_I16
		val ryWa = a.segUpY7[uBase + 1] * INV_I16
		val ryCh = a.segUpY7[uBase + 2] * INV_I16
		val ryK = a.segUpY7[uBase + k] * INV_I16
		if (ryHp >= COS_25_DEG || (!mode6T && ryWa >= COS_25_DEG) || ryCh >= COS_20_DEG) return false
		if (ryK <= COS_82_DEG || ryK >= thCos) return false
		if (slotOmMagDegAt(a, epSeq0, i, k) > 150.0) return false
		if (torsoEdgeOmegaDiffDegAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, k, mode6T) > 55.0) return false

		val hy = a.trkBufA[MNT_HY_OFF + i].toDouble()
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 0, a.vec9C)
		val azHp = atan2(-a.vec9C[1], -a.vec9C[7])
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 2, a.vec9D)
		val azCh = atan2(-a.vec9D[1], -a.vec9D[7])
		if (abs(IkMath.wrapDeg((azCh - azHp) * RAD_TO_DEG)) > 12.0) return false
		if (abs(IkMath.wrapDeg((azCh - hy) * RAD_TO_DEG)) > 12.0) return false
		val rk = if (k == 0) {
			a.vec9C
		} else if (k == 2) {
			a.vec9D
		} else {
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 1, a.vec9B)
			a.vec9B
		}
		val azK = atan2(-rk[1], -rk[7])
		return abs(IkMath.wrapDeg((azK - hy) * RAD_TO_DEG)) <= limAz
	}

	private fun evalCueATorsoWindow(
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
			val ryK = a.segUpY7[(epOff + i) * MOUNT_SLOTS + k] * INV_I16
			val rk = if (k == 0) {
				a.vec9C
			} else if (k == 2) {
				a.vec9D
			} else {
				a.vec9B
			}
			val oyK = verticalYawRadFromMat3(rk, 0)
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
		svd2x2MountAxis(sxx, sxz, szz, a.vec6A)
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
		if (abs(mA) > 40.0 * DEG_TO_RAD) return false
		val meanSin = sumSin / cnt
		val baseSig = if (meanSin >= 0.5) 2.0 else 3.0
		out2[0] = mA
		out2[1] = (baseSig * DEG_TO_RAD) / max(0.40, meanSin)
		return true
	}

	private fun evalCueCWalkTorsoWindow(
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
			val hy = a.trkBufA[MNT_HY_OFF + i].toDouble()
			val ch = cos(-hy)
			val sh = sin(-hy)
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 3, a.vec9C)
			val lxh = ch * a.vec9C[1] + sh * a.vec9C[7]
			val lzh = -sh * a.vec9C[1] + ch * a.vec9C[7]
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 4, a.vec9D)
			val rxh = ch * a.vec9D[1] + sh * a.vec9D[7]
			val rzh = -sh * a.vec9D[1] + ch * a.vec9D[7]
			if (nL < HUBER_CAP) {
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
			val oyK = verticalYawRadFromMat3(a.vec9B, 0)
			if (nDiff < SORT_BUF_CAP) a.sortBuf[nDiff++] = IkMath.wrapRad(oyK - hy)
		}
		if (nL < nBMin || nDiff < nBMin) return false
		val angL = thighSwingAxisAngle(a.huberTx, a.huberTz, nL, sLx / nL, sLz / nL, a.vec6A)
		val angR = thighSwingAxisAngle(a.huberSx, a.huberSz, nR, sRx / nR, sRz / nR, a.vec6A)
		if (!angL.isFinite() || !angR.isFinite()) return false
		if (abs(IkMath.wrapDeg((angL - angR) * RAD_TO_DEG)) > 12.0) return false
		val thBias = 0.5 * (angL + angR)
		val medDiff = IkMath.medianInPlace(a.sortBuf, nDiff)
		val mc = IkMath.wrapRad(medDiff - thBias)
		if (abs(mc) > 40.0 * DEG_TO_RAD) return false
		out2[0] = mc
		return true
	}

	private fun thighSwingAxisAngle(xs: DoubleArray, zs: DoubleArray, n: Int, mx: Double, mz: Double, scratch6: DoubleArray): Double {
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
		svd2x2MountAxis(sxx, sxz, szz, scratch6)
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
		return if (abs(ang * RAD_TO_DEG) <= 22.0) ang else Double.NaN
	}

	private fun evalCueBLegZoneWindow(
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
			(a.segUpY7[(epOff + cIdx) * MOUNT_SLOTS + shK] * INV_I16) >= 0.65
		var mask = 0
		var wAngTh = Double.NaN
		var wAngSh = Double.NaN
		val wdirC = a.trkBufA[MNT_WDIR_OFF + cIdx].toDouble()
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
					if ((rfl and (1 shl shK)) == 0 || a.segUpY7[(epOff + i) * MOUNT_SLOTS + shK] * INV_I16 < 0.65) continue
				}
				val dt = (a.ringTSec[ringIdx(epSeq0 + i)] - a.ringTSec[ringIdx(epSeq0 + i - 1)]).coerceIn(1e-3, 0.25)
				if (dt > 0.12) continue
				alignedMat3At(a, epSegStart, nSegs, epOff + i - 1, startSeq, k, a.vec9C)
				alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9D)
				// dR = R_prev^T @ R_cur
				val invDt = 1.0 / dt
				val omx = 0.5 * (mat3TransMulElem(a.vec9C, a.vec9D, 2, 1) - mat3TransMulElem(a.vec9C, a.vec9D, 1, 2)) * invDt
				val omy = 0.5 * (mat3TransMulElem(a.vec9C, a.vec9D, 0, 2) - mat3TransMulElem(a.vec9C, a.vec9D, 2, 0)) * invDt
				val omz = 0.5 * (mat3TransMulElem(a.vec9C, a.vec9D, 1, 0) - mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)) * invDt
				if (sqrt(omx * omx + omy * omy + omz * omz) * RAD_TO_DEG > 520.0) continue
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

				val oy = verticalYawRadFromMat3(a.vec9D, 0)
				val cOy = cos(-oy)
				val sOy = sin(-oy)
				val vox = cOy * a.vec9D[1] + sOy * a.vec9D[7]
				val voz = -sOy * a.vec9D[1] + cOy * a.vec9D[7]
				if (cnt < HUBER_CAP) {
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
			svd2x2MountAxis(sxx * invC, sxz * invC, szz * invC, a.vec6A)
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
			if (planOm < SQRT_4P5 || l1Sqrt < minL1 || wyRat > maxWy) continue
			val angOm = atan2(vz, vx)

			val nV = min(cnt, HUBER_CAP)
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
			svd2x2MountAxis(vSxx, vSxz, vSzz, a.vec6A)
			var ux = a.vec6A[0]
			var uz = a.vec6A[1]
			val planV = a.vec6A[2]
			if (ux * sin(angOm) + uz * (-cos(angOm)) < 0.0) {
				ux = -ux
				uz = -uz
			}
			if (planV < 2.2) continue
			val angVown = atan2(ux, -uz)
			if (abs(IkMath.wrapDeg((angVown - angOm) * RAD_TO_DEG)) > 12.0) continue
			val mRaw = IkMath.wrapRad(0.70 * angOm + 0.30 * angVown)
			if (abs(mRaw) > 40.0 * DEG_TO_RAD) continue

			svd2x2MountAxis(wSxx * invC, wSxz * invC, wSzz * invC, a.vec6A)
			var wvx = a.vec6A[0]
			var wvz = a.vec6A[1]
			if (wvx * rxDir + wvz * rzDir < 0.0) {
				wvx = -wvx
				wvz = -wvz
			}
			val wAng = atan2(wvz, wvx)
			val sigB = (3.8 * DEG_TO_RAD) * sqrt(6.0 / min(planOm * planOm, 25.0))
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
			if (!wAngTh.isFinite() || abs(IkMath.wrapDeg((wAngSh - wAngTh) * RAD_TO_DEG)) > 14.0) {
				mask = mask and 1
			}
		}
		return mask
	}

	private fun validateThighKneeRoll(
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
		val st = max(1, ns / SORT_BUF_CAP)
		var i = 0
		while (i < ns && nFl < SORT_BUF_CAP) {
			if ((nFl and 15) == 0 && checkAbortActiveNow()) return false
			val fl = a.segFlags[epOff + i].toInt()
			if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) == 0) {
				alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, thK, a.vec9C)
				alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, shK, a.vec9D)
				val r01 = mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)
				val r11 = mat3TransMulElem(a.vec9C, a.vec9D, 1, 1)
				val r21 = mat3TransMulElem(a.vec9C, a.vec9D, 2, 1)
				val pitch = atan2(-r21, r11) * RAD_TO_DEG
				if (abs(pitch) > 22.0) {
					a.sortBuf[nFl] = abs(atan2(r01, r11) * RAD_TO_DEG)
					// Apply R_th * R_y(-mThRad) -> col 0 & 2 mix; (R_th*Ry(-m))^T @ R_sh col 1
					val x01 = cm * r01 - sm * r21
					a.huberTx[nFl] = abs(atan2(x01, r11) * RAD_TO_DEG)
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

	private fun validateShinCalmVsWalkYaw(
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
		val st = max(1, ns / SORT_BUF_CAP)
		var i = 0
		while (i < ns && nSt < SORT_BUF_CAP) {
			if ((i and 31) == 0 && checkAbortActiveNow()) return false
			val fl = a.segFlags[epOff + i].toInt()
			if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) == 0) {
				val rIdx = ringIdx(epSeq0 + i)
				val rfl = a.ringFlags[rIdx]
				val hmdOk = (rfl and RFLAG_NAT_OK) != 0 && (rfl and RFLAG_PAUSE) == 0
				val reqMask = if (mode6T) 0x7D else 0x7F
				val allTkOk = (rfl and reqMask) == reqMask
				var minUp = 1.0
				if (hmdOk && allTkOk) {
					val uBase = (epOff + i) * MOUNT_SLOTS
					for (k in 0 until MOUNT_SLOTS) {
						if (mode6T && k == 1) continue
						val uy = a.segUpY7[uBase + k] * INV_I16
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
					a.sortBuf[nSt++] = IkMath.wrapDeg((verticalYawRadFromMat3(a.vec9D, 0) - verticalYawRadFromMat3(a.vec9C, 0)) * RAD_TO_DEG)
				}
			}
			i += st
		}
		// Sample walk knee-yaw directly across the nSh walk ticks (never striding ns/256 and dropping 80% of walk!)
		var nWk = 0
		val wkStep = max(1, nSh / HUBER_CAP)
		var wi = 0
		while (wi < nSh && nWk < HUBER_CAP) {
			if ((nWk and 15) == 0 && checkAbortActiveNow()) return false
			val tc = a.gridObs[shBase + wi * 3 + 0]
			val cIdx = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
			val fl = a.segFlags[epOff + cIdx].toInt()
			if ((fl and (SFLAG_BAD_GLOBAL or SFLAG_SIT or SFLAG_KNEEL or SFLAG_LIE)) == 0) {
				alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, thK, a.vec9C)
				alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, shK, a.vec9D)
				a.huberTx[nWk++] = IkMath.wrapDeg((verticalYawRadFromMat3(a.vec9D, 0) - verticalYawRadFromMat3(a.vec9C, 0)) * RAD_TO_DEG)
			}
			wi += wkStep
		}
		if (nSt < 10 || nWk < 8) return true
		val kSt = IkMath.medianInPlace(a.sortBuf, nSt)
		val kWk = IkMath.medianInPlace(a.huberTx, nWk)
		return abs(IkMath.wrapDeg(kWk - kSt)) <= 6.5
	}

	private fun cauchyPoolMountRad(a: Arena, baseOff: Int, nObs: Int): Double {
		if (nObs <= 0) return 0.0
		var sw = 0.0
		var cw = 0.0
		val minSig = 1.5 * DEG_TO_RAD
		for (i in 0 until nObs) {
			if ((i and 63) == 0 && checkAbortActive()) return 0.0
			val th = a.gridObs[baseOff + i * 3 + 1]
			val sg = max(a.gridObs[baseOff + i * 3 + 2], minSig)
			val w0 = 1.0 / (sg * sg)
			sw += w0 * sin(th)
			cw += w0 * cos(th)
		}
		var mu = if (sw * sw + cw * cw > 1e-12) atan2(sw, cw) else 0.0
		val invSc = 1.0 / (6.0 * DEG_TO_RAD)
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

	private fun rampDeadbandRad(mRaw: Double, dbDeg: Double, widthDeg: Double): Double {
		if (dbDeg <= 0.0) return mRaw
		val aDeg = abs(mRaw * RAD_TO_DEG)
		if (aDeg <= dbDeg) return 0.0
		if (aDeg >= dbDeg + widthDeg) return mRaw
		val s = (aDeg - dbDeg) / widthDeg
		val mag = (aDeg * s) * DEG_TO_RAD
		return if (mRaw >= 0.0) mag else -mag
	}

	private fun emaSmoothFwdBwdInPlace(a: Arena, segSeq0: Long, ns: Int, tauS: Double) {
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

	private fun isGridObsAndSharp(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int): Boolean {
		for (s in epSegStart until nSegs) {
			if (winIdx >= a.segStartIdx[s] && winIdx < a.segEndIdx[s]) {
				val mOff = a.segGridOff[s]
				val mLen = a.segGridLen[s]
				if (mLen <= 0) return false
				val tRel = a.ringTSec[ringIdx(startSeq + winIdx)] - a.ringTSec[ringIdx(startSeq + a.segStartIdx[s])]
				val gm = mOff + nearestGridLocal(a, mOff, mLen, tRel)
				val st = a.gridByte[gm * GRID_BYTE_STRIDE + GB_OBSST + k].toInt()
				val sig = a.gridDiag32[gm * GRID_DIAG32_STRIDE + GD_SIGSM + k]
				return st == OBS_OBSERVED && sig <= 6.0f
			}
		}
		return false
	}

	private fun alignedMat3At(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int, out9: DoubleArray) {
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

	private fun interpWindowYawRad(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int): Double {
		for (s in epSegStart until nSegs) {
			if (winIdx >= a.segStartIdx[s] && winIdx < a.segEndIdx[s]) {
				val tRel = a.ringTSec[ringIdx(startSeq + winIdx)] - a.ringTSec[ringIdx(startSeq + a.segStartIdx[s])]
				return interpGridYawRad(a, a.segGridOff[s], a.segGridLen[s], tRel, k)
			}
		}
		return 0.0
	}

	// -------------------------------------------------------------------------
	// 9x9 S^1 Forward-Backward Smoother, Fix A Chain & Solve Pipeline
	// -------------------------------------------------------------------------

	private fun snapshotPriorsForSolveLocked(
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
		System.arraycopy(yawPriorMu, 0, a.snapYawPriorMu, 0, NUM_IMUS)
		System.arraycopy(yawPriorL, 0, a.snapYawPriorL, 0, NUM_IMUS * NUM_IMUS)
		System.arraycopy(mountPriorC, 0, a.snapMountPriorC, 0, MOUNT_SLOTS)
		System.arraycopy(mountPriorS, 0, a.snapMountPriorS, 0, MOUNT_SLOTS)
		System.arraycopy(mountPriorF, 0, a.snapMountPriorF, 0, MOUNT_SLOTS)
		System.arraycopy(calPriorRc, 0, a.snapCalPriorRc, 0, CAL_PRIOR_HIST_CAP)
		a.snapCalPriorWriteIdx = calPriorWriteIdx
		a.snapCalPriorLastSlot = calPriorLastSlot
		System.arraycopy(calPriorEdgeYaw, 0, a.snapCalPriorEdgeYaw, 0, CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
		System.arraycopy(calPriorEdgeLocked, 0, a.snapCalPriorEdgeLocked, 0, CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
		val pendingReanchor = pendingStrapPriorReanchorMask.getAndSet(0)
		if (pendingReanchor != 0) {
			for (e in 0 until M4A_EDGE_COUNT) {
				if ((pendingReanchor and (1 shl e)) != 0) {
					a.gPrior.fill(0.0, e * 36, e * 36 + 36)
					a.rhsPrior.fill(0.0, e * 6, e * 6 + 6)
				}
			}
			strapPriorHasData = hasNonZeroGram(a.gPrior)
		}
		System.arraycopy(frozenOnlineU, 0, snapFrozenOnlineU, 0, NUM_EDGES_TOTAL * 6)
		snapFrozenOnlineLockedMask = frozenOnlineLockedMask
		snapHasFrozenOnlineU = hasFrozenOnlineU
		if (a.snapUseWarmStart && strapPriorHasData) {
			System.arraycopy(a.gPrior, 0, a.gRun, 0, NUM_EDGES_TOTAL * 36)
			System.arraycopy(a.rhsPrior, 0, a.rhsRun, 0, NUM_EDGES_TOTAL * 6)
		} else {
			a.gRun.fill(0.0)
			a.rhsRun.fill(0.0)
		}
		a
	}

	private fun commitIdlePriorsLocked(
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

	private fun publishIdleCarryLocked(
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

	private fun commitFullSolvePriorsLocked(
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
				System.arraycopy(a.snapCalPriorRc, 0, calPriorRc, 0, CAL_PRIOR_HIST_CAP)
				calPriorWriteIdx = a.snapCalPriorWriteIdx
				calPriorLastSlot = a.snapCalPriorLastSlot
				System.arraycopy(a.snapCalPriorEdgeYaw, 0, calPriorEdgeYaw, 0, CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
				System.arraycopy(a.snapCalPriorEdgeLocked, 0, calPriorEdgeLocked, 0, CAL_PRIOR_HIST_CAP * NUM_EDGES_TOTAL)
			}
			if (yawCandValid) {
				System.arraycopy(yawCandMu, 0, yawPriorMu, 0, NUM_IMUS)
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
				for (k in 0 until MOUNT_SLOTS) {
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
					val decay = exp(-exitDurS / STRAP_PRIOR_TAU_S)
					decayStrapGramBodyLegs(a.gPrior, a.rhsPrior, decay)
				}
			}
			if (pendingReanchor != 0) {
				for (e in 0 until M4A_EDGE_COUNT) {
					if ((pendingReanchor and (1 shl e)) != 0) {
						a.gPrior.fill(0.0, e * 36, e * 36 + 36)
						a.rhsPrior.fill(0.0, e * 6, e * 6 + 6)
					}
				}
			}
			if (totalExitStrapFrames > 0) {
				var addedAny = false
				for (e in 0 until NUM_EDGES_TOTAL) {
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
					System.arraycopy(a.gridLocW, LOCW_ARM_PRIOR_CAND + side * ARM_HMM_K, a.logPExitArm, side * ARM_HMM_K, ARM_HMM_K)
					a.armPriorValid[side] = true
					a.armPriorRc[side] = a.armCandRc[side]
					a.armPriorTSec[side] = a.armCandTSec[side]
				}
				if (a.armCandDeff[side] > 0.0) {
					a.armDeffPrev[side] = a.armCandDeff[side]
				}
				val accAct = a.gridLocW[LOCW_ARM_ACC_CAND_ACT + side]
				if (accAct > 0.5) {
					val base = side * ARM_DEFF_GRID_MAX
					for (di in 0 until ARM_DEFF_GRID_MAX) {
						a.armDeffAccLoss[base + di] = a.gridLocW[LOCW_ARM_ACC_CAND_LOSS + base + di].toFloat()
					}
					a.armDeffAccW[side] = a.gridLocW[LOCW_ARM_ACC_CAND_W + side]
				} else if (accAct < -0.5) {
					val base = side * ARM_DEFF_GRID_MAX
					a.armDeffAccLoss.fill(0f, base, base + ARM_DEFF_GRID_MAX)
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

	private fun publishFullSolveResultLocked(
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

	private fun executeWindowSolve(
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
		if (paced) pacer.beginPass(epoch)
		try {
			val floorSeq = validFloorSeq.get()
			if (endSeq <= floorSeq) return false
			val minSeq = max(floorSeq, endSeq - MAX_WIN)
			val tWinEnd = a.ringTSec[ringIdx(endSeq - 1L)]
			val tWinTarget = tWinEnd - WINDOW_S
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
			val tNextStartSess = max(0.0, tWinEnd + strideS - WINDOW_S)
			val lastRfl = a.ringFlags[ringIdx(endSeq - 1L)]
			val mode6T = (lastRfl and RFLAG_MODE_6T) != 0
			val hasLeftArm = (lastRfl and RFLAG_HAS_L_ARM) != 0
			val hasRightArm = (lastRfl and RFLAG_HAS_R_ARM) != 0

			// 1. Causal discontinuity padding (+-18 frames) & conservative upright candidate scan
			a.segFlags.fill(0, 0, nWin)
			val padLoSeq = max(floorSeq, startSeq - DISCONT_PAD_FRAMES)
			for (seq in padLoSeq until endSeq) {
				if ((seq and 63L) == 0L && checkAbort(paced, epoch, startSeq)) {
					recordAbort(startSeq, epoch)
					return false
				}
				if ((a.ringFlags[ringIdx(seq)] and RFLAG_DISCONT) != 0) {
					val rel = (seq - startSeq).toInt()
					val lo = max(0, rel - DISCONT_PAD_FRAMES)
					val hi = min(nWin - 1, rel + DISCONT_PAD_FRAMES)
					for (i in lo..hi) {
						a.segFlags[i] = (a.segFlags[i].toInt() or SFLAG_BAD_GLOBAL).toByte()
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
				if ((rfl and RFLAG_BAD_BASE) != 0) fl = fl or SFLAG_BAD_GLOBAL
				val reqMask = if (mode6T) 0x7D else 0x7F
				val allFresh = (rfl and reqMask) == reqMask
				if ((fl and SFLAG_BAD_GLOBAL) == 0 && allFresh) fl = fl or SFLAG_ALL_VALID
				val tFrame = a.ringTSec[rIdx]
				if (tFrame >= snapLastExitedTSec && tFrame < tNextStartSess) fl = fl or SFLAG_EXIT_SLICE
				a.segFlags[i] = fl.toByte()
				if ((rfl and RFLAG_BAD_BASE) == 0 && (rfl and RFLAG_NAT_OK) != 0) {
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
					val alphaSt = 1.0 - exp(-dtSt / STAND_Y_TAU_S)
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
				if ((a.segFlags[i].toInt() and SFLAG_BAD_GLOBAL) != 0) continue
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
					for (k in 0 until NUM_IMUS) a.vec9B[k] = Q_DEAD_VAR * dtPub
					woodburyInfoPredict9x9(a.snapYawPriorL, a.vec9B, a.mat9F, a.mat9C, a.mat9D, a.mat9E)
					marginalVar9x9(a.mat9F, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
					if (tNextStartSess > a.snapYawPriorTSec) {
						val dtAdv = tNextStartSess - a.snapYawPriorTSec
						for (k in 0 until NUM_IMUS) a.vec9B[k] = Q_DEAD_VAR * dtAdv
						woodburyInfoPredict9x9(a.snapYawPriorL, a.vec9B, a.mat9H, a.mat9C, a.mat9D, a.mat9E)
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
				val rawM = if (nSeg < 10) 0 else max(1, ((max(GRID_STEP_S, durS) - 0.5 * GRID_STEP_S) / GRID_STEP_S).toInt() + 1)
				val mLen = min(rawM, MAX_GRID - gridCursor)
				a.segGridOff[s] = gridCursor
				a.segGridLen[s] = mLen
				a.segValid[s] = (nSeg >= 10 && mLen > 0)
				for (lm in 0 until mLen) {
					val gm = gridCursor + lm
					val tc = if (mLen == 1 && durS < GRID_STEP_S) 0.5 * durS else (0.5 + lm) * GRID_STEP_S
					a.gridTG[gm] = tc
				}
				gridCursor += mLen
			}

			// 6. Initialize intra-window exiting accumulators & solve-local candidates
			//    (a.gRun / a.rhsRun were already snapshotted atomically from a.gPrior / a.rhsPrior under arenaLock)
			if (useWarmStart && snapLastExitedTSec > -1e8 && tWinStart > snapLastExitedTSec + 1e-6) {
				val priorGapS = tWinStart - snapLastExitedTSec
				decayStrapGramBodyLegs(a.gRun, a.rhsRun, exp(-priorGapS / STRAP_PRIOR_TAU_S))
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
					winEpochStartTSec = a.segTSess0[s]
					if (a.segTSess0[s] < tNextStartSess) {
						strapClearedInExit = true
						a.gExitNext.fill(0.0)
						a.rhsExitNext.fill(0.0)
					}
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
					val cOff = calSlot * NUM_EDGES_TOTAL
					for (e in 0 until NUM_EDGES_TOTAL) {
						if (e == 6 || e == 7) continue
						if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm) && a.snapCalPriorEdgeLocked[cOff + e]) {
							hasCalPriorForSeg = true
							break
						}
					}
				}
				if (hasCalPriorForSeg) {
					val cOff = calSlot * NUM_EDGES_TOTAL
					for (e in 0 until NUM_EDGES_TOTAL) {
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

				// Pass 0: unaligned strap -> spatial FG -> FB pre-alignment
				if (runEdgeGroupsForPass(
						a, s, 0, useStrapPrior, false, false, false,
						mode6T, hasLeftArm, hasRightArm, epoch, paced, startSeq,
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
				runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = false, captureExitPrior = false, tNextStartSess = tNextStartSess)
				if (checkAbortNow(paced, epoch, startSeq)) {
					recordAbort(startSeq, epoch)
					return false
				}

				// Pass 1: aligned strap + exiting Gram + spatial FG + Pass 1/2 FB with slip/bump Q_adapt
				val accumExit = useWarmStart && tNextStartSess > tWinStart + 1e-6
				val exF = runEdgeGroupsForPass(
					a, s, 1, useStrapPrior, accumExit, applyCalForSeg, recomputeCal,
					mode6T, hasLeftArm, hasRightArm, epoch, paced, startSeq,
				)
				if (exF < 0) {
					recordAbort(startSeq, epoch)
					return false
				}
				totalExitStrapFrames += exF
				if (applyCalForSeg && useWarmStart && recomputeCal) {
					var anyLocked = false
					for (e in 0 until NUM_EDGES_TOTAL) {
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
				runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = true, captureExitPrior = false, tNextStartSess = tNextStartSess)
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
					runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = false, captureExitPrior = useWarmStart, tNextStartSess = tNextStartSess)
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
			for (e in 0 until NUM_EDGES_TOTAL) {
				if (checkAbortNow(paced, epoch, startSeq)) {
					recordAbort(startSeq, epoch)
					return false
				}
				a.segMinEig[e] = if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
					cyclicJacobi6x6Eigenvalues(a.gRun, e * 36, a.vec6C, a.mat6B)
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
			if (paced) pacer.endPass()
		}
	}

	private fun splitWindowSegments(a: Arena, startSeq: Long, nWin: Int): Int {
		var nSegs = 0
		var s0 = 0
		while (s0 < nWin && nSegs < MAX_SEGS) {
			if (checkAbortActiveNow()) return 0
			val rcVal = a.ringRc[ringIdx(startSeq + s0)]
			var s1 = s0 + 1
			while (s1 < nWin && a.ringRc[ringIdx(startSeq + s1)] == rcVal) {
				if ((s1 and 63) == 0 && checkAbortActive()) return 0
				s1++
			}
			// If we hit MAX_SEGS - 1, merge remaining frames into the last segment boundary
			if (nSegs == MAX_SEGS - 1) s1 = nWin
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
			val dhwOff = nSegs * NUM_IMUS
			for (k in 0 until NUM_IMUS) {
				a.chainDhw[dhwOff + k] = 0.0
				a.chainLDiff[dhwOff + k] = 0.0
			}
			// Volatile acquire on resetRingWriteIdx before reading resetRingCount and a.rst* arrays
			val wr = resetRingWriteIdx
			val maxWr = if (wr >= RESET_RING_CAP) RESET_RING_CAP else max(0, wr)
			val cnt = min(resetRingCount, maxWr)
			for (ri in 0 until cnt) {
				val slot = (wr - 1 - ri) and (RESET_RING_CAP - 1)
				if (a.rstRcNew[slot] == rcVal) {
					rType = a.rstType[slot]
					atStart = abs(t0 - a.rstTSec[slot]) <= 3.0
					val src = slot * NUM_IMUS
					for (k in 0 until NUM_IMUS) {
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

	private fun classifyWindowPosture(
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
			for (k in 0 until MOUNT_SLOTS) {
				val qOff = k * 3
				for (i in 0 until nSeg) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					a.filtFwd[i] = unpackQuat3UpY(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + qOff)
				}
				if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, Z_BUTTER, GAP_RESET_S, epoch, paced, startSeq)) {
					return false
				}
				for (i in 0 until nSeg) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					val qv = (a.filtFwd[i].coerceIn(-1.0, 1.0) * 32767.0).roundToInt().coerceIn(-32767, 32767)
					a.segUpY7[(segOff + i) * MOUNT_SLOTS + k] = qv.toShort()
				}
			}
			// Estimate segment standHmdY (80th pct on upright_leg frames, else 95th pct)
			var nUpLeg = 0
			val st = max(1, (nSeg + SORT_BUF_CAP - 1) / SORT_BUF_CAP)
			var si = 0
			while (si < nSeg) {
				if ((nUpLeg and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val uB = (segOff + si) * MOUNT_SLOTS
				val cy = a.segUpY7[uB + 2] * INV_I16
				val tl = a.segUpY7[uB + 3] * INV_I16
				val tr = a.segUpY7[uB + 4] * INV_I16
				val sl = a.segUpY7[uB + 5] * INV_I16
				val sr = a.segUpY7[uB + 6] * INV_I16
				if (cy > 0.72 && tl > 0.70 && tr > 0.70 && sl > 0.70 && sr > 0.70 && nUpLeg < SORT_BUF_CAP) {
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
				val uB = (segOff + i) * MOUNT_SLOTS
				val hpY = a.segUpY7[uB + 0] * INV_I16
				val waY = a.segUpY7[uB + 1] * INV_I16
				val chY = a.segUpY7[uB + 2] * INV_I16
				val tlY = a.segUpY7[uB + 3] * INV_I16
				val trY = a.segUpY7[uB + 4] * INV_I16
				val slY = a.segUpY7[uB + 5] * INV_I16
				val srY = a.segUpY7[uB + 6] * INV_I16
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
				if (isLie) fl = fl or SFLAG_LIE
				if (isKneel) fl = fl or SFLAG_KNEEL
				if (isSit) fl = fl or SFLAG_SIT
				if (isUp && (fl and SFLAG_ALL_VALID) != 0) fl = fl or SFLAG_UPRIGHT_ACT
				a.segFlags[segOff + i] = fl.toByte()
			}
		}
		return true
	}

	private fun buildBaseQStepsForSeg(a: Arena, mOff: Int, mLen: Int) {
		for (lm in 0 until max(0, mLen - 1)) {
			val gm = mOff + lm
			val dtM = max(0.0, a.gridTG[gm + 1] - a.gridTG[gm])
			val act = a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0 ||
				a.gridByte[(gm + 1) * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0
			val qv = (if (act) Q_ACT_VAR else Q_DEAD_VAR) * dtM
			val vOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
			for (k in 0 until NUM_IMUS) a.gridVec64[vOff + k] = qv
		}
	}

	private fun captureForwardExitYawPriorCandidate(a: Arena, segIdx: Int, tNextStartSess: Double) {
		if (!a.segValid[segIdx]) return
		val mOff = a.segGridOff[segIdx]
		val mLen = a.segGridLen[segIdx]
		val tSeg0 = a.segTSess0[segIdx]
		for (lm in 0 until mLen) {
			val gm = mOff + lm
			val tSessG = tSeg0 + a.gridTG[gm]
			if (tSessG < tNextStartSess && (!yawCandValid || tSessG >= yawCandTSec)) {
				System.arraycopy(a.gridVec64, gm * GRID_VEC64_STRIDE + GV_MUF, yawCandMu, 0, NUM_IMUS)
				unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, yawCandL)
				yawCandRc = a.segRc[segIdx]
				yawCandSeg = segIdx
				yawCandTSec = tSessG
				yawCandValid = true
			}
		}
	}

	private fun runBackwardFuseOnlyForSeg(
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
				val qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
				for (k in 0 until NUM_IMUS) {
					a.vec9B[k] = a.gridVec64[qOff + k]
				}
				woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
			fusePairToGrid(a, gm, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_MUF, a.mat9G, curMu, curL, writeSig = true)
			if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0) {
				reconstructLocPrecision9x9(a, gm, a.mat9F)
				assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a)
			}
		}
	}

	private fun runFbPassesSingleSeg(
		a: Arena,
		segIdx: Int,
		isResetAnchor: Boolean,
		useYawPrior: Boolean,
		saveDiag: Boolean,
		captureExitPrior: Boolean,
		tNextStartSess: Double,
	) {
		val mOff = a.segGridOff[segIdx]
		val mLen = a.segGridLen[segIdx]
		val curMu = a.vec9A
		val curL = a.mat9A
		if (useYawPrior) {
			System.arraycopy(a.snapYawPriorMu, 0, curMu, 0, NUM_IMUS)
			System.arraycopy(a.snapYawPriorL, 0, curL, 0, 81)
			val dtGap = max(0.25, a.segTSess0[segIdx] + 0.25 - a.snapYawPriorTSec)
			for (k in 0 until NUM_IMUS) a.vec9B[k] = Q_DEAD_VAR * dtGap
			woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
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
				val qOff = (gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG
				for (k in 0 until NUM_IMUS) {
					a.vec9B[k] = a.gridVec64[qOff + k]
				}
				woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			if (saveDiag) {
				val dOff = gm * GRID_DIAG32_STRIDE
				marginalVar9x9(curL, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
				for (k in 0 until NUM_IMUS) {
					a.gridDiag32[dOff + GD_MUFP + k] = curMu[k].toFloat()
					a.gridDiag32[dOff + GD_PFD + k] = a.vec9C[k].toFloat()
					a.gridDiag32[dOff + GD_LFPD + k] = curL[k * 9 + k].toFloat()
				}
			}
			if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0) {
				reconstructLocPrecision9x9(a, gm, a.mat9F)
				assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a)
			}
			val vOff = gm * GRID_VEC64_STRIDE
			System.arraycopy(curMu, 0, a.gridVec64, vOff + GV_MUF, NUM_IMUS)
			packSym9(curL, a.gridLf, gm * GRID_LF_STRIDE)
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
				val qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
				for (k in 0 until NUM_IMUS) {
					a.vec9B[k] = a.gridVec64[qOff + k]
				}
				woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			if (saveDiag) {
				val dOff = gm * GRID_DIAG32_STRIDE
				marginalVar9x9(curL, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
				for (k in 0 until NUM_IMUS) {
					a.gridDiag32[dOff + GD_MUBP + k] = curMu[k].toFloat()
					a.gridDiag32[dOff + GD_PBD + k] = a.vec9C[k].toFloat()
					a.gridDiag32[dOff + GD_LBPD + k] = curL[k * 9 + k].toFloat()
				}
			}
			// Fuse forward posterior (gridLf[gm], GV_MUF) with backward predictive (curL, curMu)
			unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
			fusePairToGrid(a, gm, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_MUF, a.mat9G, curMu, curL, writeSig = !saveDiag)

			if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0) {
				reconstructLocPrecision9x9(a, gm, a.mat9F)
				assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a)
			}
		}
	}

	private fun detectSlipsAndBumpsAndInflateQ(
		a: Arena,
		mOff: Int,
		mLen: Int,
		calArmL: Boolean,
		calArmR: Boolean,
		mode6T: Boolean,
	): Int {
		if (mLen < 6) return 0
		val kSep = max(1, (WIN_HALF_S / GRID_STEP_S).roundToInt())
		val sep = max(1, (12.0 / GRID_STEP_S).roundToInt())
		val wRad = max(1, (2.5 / GRID_STEP_S).roundToInt())
		val wBump = max(1, (4.0 / GRID_STEP_S).roundToInt())
		var nSlips = 0
		var nBumps = 0

		for (k in 0 until NUM_IMUS) {
			if ((mode6T && k == 1) || (k == 7 && !calArmL) || (k == 8 && !calArmR)) continue
			var nCand = 0
			for (lm in 0 until mLen) {
				val ml = mOff + max(0, lm - kSep)
				val mr = mOff + min(mLen - 1, lm + kSep)
				val dL = ml * GRID_DIAG32_STRIDE
				val dR = mr * GRID_DIAG32_STRIDE
				if (a.gridDiag32[dL + GD_LFPD + k] > 35.0f && a.gridDiag32[dR + GD_LBPD + k] > 35.0f) {
					val dtSpan = max(0.0, a.gridTG[mr] - a.gridTG[ml])
					val diff = IkMath.wrapDeg((a.gridDiag32[dR + GD_MUBP + k] - a.gridDiag32[dL + GD_MUFP + k]) * RAD_TO_DEG)
					val sigSum = sqrt(a.gridDiag32[dL + GD_PFD + k] + a.gridDiag32[dR + GD_PBD + k] + Q_ACT_VAR * dtSpan) * RAD_TO_DEG
					val z = abs(diff) / max(2.0, sigSum)
					if (z >= 2.15 && abs(diff) >= 4.5) {
						a.slipCandIdx[nCand++] = lm
					}
				}
			}
			a.slipUsed.fill(false, 0, mLen)
			// Greedy peak picking by |diff| * z
			for (pass in 0 until nCand) {
				var bestP = -1
				var bestScore = -1.0
				var bestDiff = 0.0
				for (ci in 0 until nCand) {
					val lm = a.slipCandIdx[ci]
					if (a.slipUsed[lm]) continue
					val ml = mOff + max(0, lm - kSep)
					val mr = mOff + min(mLen - 1, lm + kSep)
					val dL = ml * GRID_DIAG32_STRIDE
					val dR = mr * GRID_DIAG32_STRIDE
					val dtSpan = max(0.0, a.gridTG[mr] - a.gridTG[ml])
					val diff = IkMath.wrapDeg((a.gridDiag32[dR + GD_MUBP + k] - a.gridDiag32[dL + GD_MUFP + k]) * RAD_TO_DEG)
					val sigSum = sqrt(a.gridDiag32[dL + GD_PFD + k] + a.gridDiag32[dR + GD_PBD + k] + Q_ACT_VAR * dtSpan) * RAD_TO_DEG
					val sc = abs(diff) * (abs(diff) / max(2.0, sigSum))
					if (sc > bestScore) {
						bestScore = sc
						bestP = lm
						bestDiff = diff
					}
				}
				if (bestP < 0) break
				val uLo = max(0, bestP - sep)
				val uHi = min(mLen - 1, bestP + sep)
				for (u in uLo..uHi) a.slipUsed[u] = true

				val tc = a.gridTG[mOff + bestP]
				var nPre = 0
				var nPst = 0
				for (lm2 in 0 until mLen) {
					if ((lm2 and 63) == 0 && checkAbortActive()) return 0
					val gm2 = mOff + lm2
					if (a.gridByte[gm2 * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() == 0) continue
					val dt2 = a.gridTG[gm2] - tc
					val thDeg = IkMath.wrapDeg(a.gridVec64[gm2 * GRID_VEC64_STRIDE + GV_THLOC + k] * RAD_TO_DEG)
					if (dt2 in -14.0..-3.0 && nPre < SORT_BUF_CAP) {
						a.sortBuf[nPre++] = thDeg
					} else if (dt2 in 3.0..14.0 && nPst < HUBER_CAP) {
						a.huberTx[nPst++] = thDeg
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
					val jv = (max(abs(bestDiff), 8.0) * DEG_TO_RAD)
					val addQ = (jv * jv) / (j1 - j0 + 1)
					for (j in j0..j1) a.gridVec64[(mOff + j) * GRID_VEC64_STRIDE + GV_QDIAG + k] += addQ
				}
			}

			// Bump check (|pre - post| < 3 deg && |exc| >= 5.5 deg)
			var lastBumpT = -1e9
			for (lm in 0 until mLen) {
				val gm = mOff + lm
				if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() == 0) continue
				val lkk = locDiagPrecision(a, gm, k)
				val sigK = if (lkk > 1e-6) (1.0 / sqrt(lkk)) * RAD_TO_DEG else 99.0
				if (sigK > 4.5) continue
				val tc = a.gridTG[gm]
				if (tc - lastBumpT <= 8.0) continue
				var nPre = 0
				var nPst = 0
				for (lm2 in 0 until mLen) {
					if ((lm2 and 63) == 0 && checkAbortActive()) return 0
					val gm2 = mOff + lm2
					if (a.gridByte[gm2 * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() == 0) continue
					val l2 = locDiagPrecision(a, gm2, k)
					if (l2 <= 1e-6 || (1.0 / sqrt(l2)) * RAD_TO_DEG > 5.5) continue
					val dt2 = a.gridTG[gm2] - tc
					val thDeg = IkMath.wrapDeg(a.gridVec64[gm2 * GRID_VEC64_STRIDE + GV_THLOC + k] * RAD_TO_DEG)
					if (dt2 in -22.0..-6.5 && nPre < SORT_BUF_CAP) {
						a.sortBuf[nPre++] = thDeg
					} else if (dt2 in 6.5..22.0 && nPst < HUBER_CAP) {
						a.huberTx[nPst++] = thDeg
					}
				}
				if (nPre < 5 || nPst < 5) continue
				val vPre = IkMath.medianInPlace(a.sortBuf, nPre)
				val vPst = IkMath.medianInPlace(a.huberTx, nPst)
				if (abs(IkMath.wrapDeg(vPst - vPre)) >= 3.0) continue
				val baseMid = 0.5 * (vPre + vPst)
				val vCur = IkMath.wrapDeg(a.gridVec64[gm * GRID_VEC64_STRIDE + GV_THLOC + k] * RAD_TO_DEG)
				val exc = IkMath.wrapDeg(vCur - baseMid)
				if (abs(exc) < 5.5) continue
				var nNb = 0
				for (lm2 in 0 until mLen) {
					val gm2 = mOff + lm2
					if (a.gridByte[gm2 * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() == 0) continue
					val l2 = locDiagPrecision(a, gm2, k)
					if (l2 <= 1e-6 || (1.0 / sqrt(l2)) * RAD_TO_DEG > 5.0) continue
					if (abs(a.gridTG[gm2] - tc) <= 2.5 && nNb < SORT_BUF_CAP) {
						a.sortBuf[nNb++] = IkMath.wrapDeg(a.gridVec64[gm2 * GRID_VEC64_STRIDE + GV_THLOC + k] * RAD_TO_DEG - baseMid)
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
							val bv = max(abs(exc), 6.0) * DEG_TO_RAD
							val addQ = (bv * bv) / (j1 - j0 + 1)
							for (j in j0..j1) a.gridVec64[(mOff + j) * GRID_VEC64_STRIDE + GV_QDIAG + k] += addQ
						}
					}
				}
			}
		}
		return (nSlips shl 16) or (nBumps and 0xFFFF)
	}

	/** Reference v3 Fix A: 2-pass chained `Q_rob` + unified `S^1` FB smoothing across pure yaw resets. */
	private fun smoothPureYawChainFixA(
		a: Arena,
		sHead: Int,
		sTail: Int,
		lastValidSeg: Int,
		tNextStartSess: Double,
		useWarmStart: Boolean,
	) {
		val slipVar = YAW_CONT_SLIP_RAD * YAW_CONT_SLIP_RAD
		for (s in (sHead + 1) until sTail) {
			for (k in 0 until NUM_IMUS) a.chainQRob[s * NUM_IMUS + k] = slipVar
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
				val act = a.gridByte[mPrevEnd * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0 ||
					a.gridByte[mCurStart * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0
				computeRobustContinuityQ(
					a, (s - 1) * NUM_IMUS, (s - 1) * 81, s * NUM_IMUS, s * 81,
					s * NUM_IMUS, s * NUM_IMUS, dtGap, act, s == lastValidSeg, s * NUM_IMUS,
				)
			}
		}
		// Final unified pass with WIDE_RESET_PRIOR_SIGMA_DEG (no 1.5 deg pull-to-zero ramp!)
		runUnifiedChainFb(a, sHead, sTail, useResetPrior = true, writeSmooth = true, tNextStartSess = tNextStartSess, useWarmStart = useWarmStart)
		for (s in sHead until sTail) {
			if (a.segValid[s]) recomputeObsStateForSeg(a, a.segGridOff[s], a.segGridLen[s])
		}
	}

	private fun runUnifiedChainFb(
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
					System.arraycopy(a.snapYawPriorMu, 0, curMu, 0, NUM_IMUS)
					System.arraycopy(a.snapYawPriorL, 0, curL, 0, 81)
					val dtGap = max(0.25, a.segTSess0[sHead] + 0.25 - a.snapYawPriorTSec)
					for (k in 0 until NUM_IMUS) a.vec9B[k] = Q_DEAD_VAR * dtGap
					woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
					System.arraycopy(a.mat9B, 0, curL, 0, 81)
				} else {
					curMu.fill(0.0)
					if (useResetPrior) fillResetPriorDiag(curL, firstRst) else curL.fill(0.0)
				}
			} else {
				val dhwOff = s * NUM_IMUS
				for (k in 0 until NUM_IMUS) {
					curMu[k] = IkMath.wrapRad(a.chainMuPre[(s - 1) * NUM_IMUS + k] - a.chainDhw[dhwOff + k])
					a.vec9B[k] = a.chainQRob[dhwOff + k]
				}
				System.arraycopy(a.chainLPre, (s - 1) * 81, a.mat9G, 0, 81)
				woodburyInfoPredict9x9(a.mat9G, a.vec9B, curL, a.mat9C, a.mat9D, a.mat9E)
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
					val qOff = (gm - 1) * GRID_VEC64_STRIDE + GV_QDIAG
					for (k in 0 until NUM_IMUS) {
						a.vec9B[k] = a.gridVec64[qOff + k]
					}
					woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
					System.arraycopy(a.mat9B, 0, curL, 0, 81)
				}
				if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0) {
					reconstructLocPrecision9x9(a, gm, a.mat9F)
					assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a)
				}
				if (writeSmooth) {
					System.arraycopy(curMu, 0, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_MUF, NUM_IMUS)
					packSym9(curL, a.gridLf, gm * GRID_LF_STRIDE)
				}
			}
			System.arraycopy(curMu, 0, a.chainMuPre, s * NUM_IMUS, NUM_IMUS)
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
				System.arraycopy(a.chainMuPost, (s + 1) * NUM_IMUS, curMu, 0, NUM_IMUS)
				System.arraycopy(a.chainLPost, (s + 1) * 81, curL, 0, 81)
				if (useResetPrior) {
					fillResetPriorDiag(a.mat9F, isResetAnchor = true)
					a.vec9G.fill(0.0)
					assimilateInfoLinear9x9(curMu, curL, a.vec9G, 0, a.mat9F, a)
				}
				val dhwOff = (s + 1) * NUM_IMUS
				for (k in 0 until NUM_IMUS) {
					curMu[k] = IkMath.wrapRad(curMu[k] + a.chainDhw[dhwOff + k])
					a.vec9B[k] = a.chainQRob[dhwOff + k]
				}
				woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			for (lm in (mLen - 1) downTo 0) {
				if (checkAbortActiveNow()) return
				val gm = mOff + lm
				if (lm < mLen - 1) {
					val qOff = gm * GRID_VEC64_STRIDE + GV_QDIAG
					for (k in 0 until NUM_IMUS) {
						a.vec9B[k] = a.gridVec64[qOff + k]
					}
					woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
					System.arraycopy(a.mat9B, 0, curL, 0, 81)
				}
				if (writeSmooth) {
					unpackSym9(a.gridLf, gm * GRID_LF_STRIDE, a.mat9G)
					fusePairToGrid(a, gm, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_MUF, a.mat9G, curMu, curL, writeSig = true)
				}
				if (a.gridByte[gm * GRID_BYTE_STRIDE + GB_WIN_ACT].toInt() != 0) {
					reconstructLocPrecision9x9(a, gm, a.mat9F)
					assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * GRID_VEC64_STRIDE + GV_THLOC, a.mat9F, a)
				}
			}
			System.arraycopy(curMu, 0, a.chainMuPost, s * NUM_IMUS, NUM_IMUS)
			System.arraycopy(curL, 0, a.chainLPost, s * 81, 81)
		}
	}

	// -------------------------------------------------------------------------
	// S^1 Helpers, Publication, Idle Carry, Queries & Companion Math
	// -------------------------------------------------------------------------

	private fun zeroInactiveResultSlots(
		outRes: BackgroundReferenceResult,
		mode6T: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
	) {
		for (k in 0 until NUM_IMUS) {
			if (!isSlotActiveForTopology(k, mode6T, hasLeftArm, hasRightArm)) {
				for (j in 0 until NUM_IMUS) {
					outRes.lsPub9x9[k * NUM_IMUS + j] = 0.0
					outRes.lsPub9x9[j * NUM_IMUS + k] = 0.0
				}
				outRes.psiBgDeg[k] = 0.0
				outRes.sigmaBgDeg[k] = 90.0
				outRes.obsState[k] = OBS_UNOBSERVABLE
			}
		}
	}

	/** Populates precomputed idle-carry result under `publishLock` (`O(1)` copy, zero math). */
	private fun populateIdleCarryResult(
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
		System.arraycopy(a.mat9F, 0, outRes.lsPub9x9, 0, NUM_IMUS * NUM_IMUS)
		for (k in 0 until NUM_IMUS) {
			outRes.psiBgDeg[k] = IkMath.wrapDeg(a.snapYawPriorMu[k] * RAD_TO_DEG)
			outRes.sigmaBgDeg[k] = sqrt(max(0.0, a.vec9C[k])) * RAD_TO_DEG
			outRes.obsState[k] = OBS_UNOBSERVABLE
		}
		zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)
		for (k in 0 until MOUNT_SLOTS) {
			if (!(mode6T && k == 1) && a.snapMountPriorF[k] > 1e-6) {
				outRes.mountFisher[k] = a.snapMountPriorF[k]
				outRes.mBgDeg[k] = atan2(a.snapMountPriorS[k], a.snapMountPriorC[k]) * RAD_TO_DEG
			}
		}
		zeroOpticalResultSlots(outRes, latestOpticalSlotMask)
		outRes.solveSeq = ++solveSeqCounter
		outRes.valid = true
	}

	/** Populates final solved result under `publishLock` (`O(1)` copy using precomputed `a.segMinEig`). */
	private fun populatePublishedResult(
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

		val vOff = gmPub * GRID_VEC64_STRIDE
		val dOff = gmPub * GRID_DIAG32_STRIDE
		val bOff = gmPub * GRID_BYTE_STRIDE
		unpackSym9(a.gridLf, gmPub * GRID_LF_STRIDE, outRes.lsPub9x9)
		for (k in 0 until NUM_IMUS) {
			outRes.psiBgDeg[k] = IkMath.wrapDeg(a.gridVec64[vOff + GV_THSM + k] * RAD_TO_DEG)
			outRes.sigmaBgDeg[k] = a.gridDiag32[dOff + GD_SIGSM + k].toDouble()
			outRes.obsState[k] = a.gridByte[bOff + GB_OBSST + k].toInt()
		}
		// Require CHEST (slot 2) to be observed/bridged with credible uncertainty before publishing controller arms
		val chestCredible = outRes.obsState[2] != OBS_UNOBSERVABLE &&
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
				for (j in 0 until NUM_IMUS) {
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
					for (j in 0 until NUM_IMUS) {
						outRes.lsPub9x9[ak * 9 + j] = 0.0
						outRes.lsPub9x9[j * 9 + ak] = 0.0
					}
					outRes.sigmaBgDeg[ak] = 90.0
					outRes.obsState[ak] = OBS_UNOBSERVABLE
				}
			}
		}
		zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)

		// Publish raw unmounted r_adj strap lever arms + unbiased total Gram/RHS + precomputed GREEN minEig + slipClean + M4a uWinBg
		var cleanMask = 0
		for (e in 0 until NUM_EDGES_TOTAL) {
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
			val minEig = a.segMinEig[e]
			outRes.minEigBg[e] = minEig
			outRes.hasRhsBg[e] = (minEig >= GREEN_MIN_EIG_BG)
			val p = EDGE_PARENT[e]
			val c = EDGE_CHILD[e]
			outRes.slipCleanBg[e] = !a.segSlipFound[p] && !a.segSlipFound[c] && (minEig >= GREEN_MIN_EIG_BG)
			System.arraycopy(winEdgeUWin, e * 6, outRes.uWinBg, e * 6, 6)
			val wClean = (e in 0 until M4A_EDGE_COUNT) && winEdgeStrapClean[e]
			outRes.windowStrapClean[e] = wClean
			if (wClean) cleanMask = cleanMask or (1 shl e)
		}
		outRes.windowStrapCleanMask = cleanMask

		// Publish mounting offsets (slots 0..6 ONLY)
		for (k in 0 until MOUNT_SLOTS) {
			outRes.mBgDeg[k] = if (mode6T && k == 1) 0.0 else mBgOut[k]
			outRes.mountFisher[k] = if (mode6T && k == 1) 0.0 else mFishOut[k]
		}
		zeroOpticalResultSlots(outRes, latestOpticalSlotMask)
	}

	private fun zeroOpticalResultSlots(outRes: BackgroundReferenceResult, optMask: Int) {
		if (optMask == 0) return
		for (k in 0 until NUM_IMUS) {
			if ((optMask and (1 shl k)) == 0) continue
			outRes.psiBgDeg[k] = 0.0
			outRes.sigmaBgDeg[k] = 90.0
			outRes.obsState[k] = OBS_UNOBSERVABLE
			for (j in 0 until NUM_IMUS) {
				outRes.lsPub9x9[k * NUM_IMUS + j] = 0.0
				outRes.lsPub9x9[j * NUM_IMUS + k] = 0.0
			}
			if (k in 7..8) {
				val armIdx = k - 7
				outRes.armCtrlActiveMask = outRes.armCtrlActiveMask and (1 shl armIdx).inv()
				outRes.armCtrlDeffM[armIdx] = 0f
				outRes.armCtrlSigmaDeg[armIdx] = 90f
			}
			if (k < MOUNT_SLOTS) {
				outRes.mBgDeg[k] = 0.0
				outRes.mountFisher[k] = 0.0
			}
		}
		for (e in 0 until NUM_EDGES_TOTAL) {
			val p = EDGE_PARENT[e]
			val c = EDGE_CHILD[e]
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

	private fun recomputeObsStateForSeg(a: Arena, mOff: Int, mLen: Int) {
		for (k in 0 until NUM_IMUS) {
			var anyObs = false
			for (lm in 0 until mLen) {
				if (a.gridByte[(mOff + lm) * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() != 0) {
					anyObs = true
					break
				}
			}
			for (lm in 0 until mLen) {
				val gm = mOff + lm
				val bOff = gm * GRID_BYTE_STRIDE
				if (!anyObs) {
					a.gridByte[bOff + GB_OBSST + k] = OBS_UNOBSERVABLE.toByte()
					continue
				}
				if (a.gridByte[bOff + GB_OBSLOC + k].toInt() != 0) {
					a.gridByte[bOff + GB_OBSST + k] = OBS_OBSERVED.toByte()
					continue
				}
				val tc = a.gridTG[gm]
				var dMin = 1e9
				for (lm2 in 0 until mLen) {
					if ((lm2 and 63) == 0 && checkAbortActive()) return
					val gm2 = mOff + lm2
					if (a.gridByte[gm2 * GRID_BYTE_STRIDE + GB_OBSLOC + k].toInt() != 0) {
						val d = abs(a.gridTG[gm2] - tc)
						if (d < dMin) dMin = d
					}
				}
				val dOff = gm * GRID_DIAG32_STRIDE
				val sig = a.gridDiag32[dOff + GD_SIGSM + k]
				val st = if (dMin <= 10.0 &&
					sig <= 6.0f &&
					a.gridDiag32[dOff + GD_SIT_F] < 0.45f &&
					a.gridDiag32[dOff + GD_LIE_F] < 0.25f &&
					a.gridDiag32[dOff + GD_KNEEL_F] < 0.45f
				) {
					OBS_BRIDGED
				} else {
					OBS_UNOBSERVABLE
				}
				a.gridByte[bOff + GB_OBSST + k] = st.toByte()
			}
		}
	}

	private fun fillResetPriorDiag(mat81: DoubleArray, isResetAnchor: Boolean) {
		mat81.fill(0.0)
		for (k in 0 until NUM_IMUS) {
			val sigDeg = if (isResetAnchor) WIDE_RESET_PRIOR_SIGMA_DEG[k] else 120.0
			val sigRad = sigDeg * DEG_TO_RAD
			mat81[k * 9 + k] = 1.0 / (sigRad * sigRad)
		}
	}

	private fun reconstructLocPrecision9x9(a: Arena, gm: Int, out81: DoubleArray) {
		out81.fill(0.0)
		val wOff = gm * GRID_LOCW_STRIDE
		out81[2 * 9 + 2] += a.gridLocW[wOff + 0]
		for (e in 0 until NUM_EDGES_TOTAL) {
			val rw = a.gridLocW[wOff + 1 + e]
			if (rw <= 0.0) continue
			val p = EDGE_PARENT[e]
			val c = EDGE_CHILD[e]
			out81[p * 9 + p] += rw
			out81[c * 9 + c] += rw
			out81[p * 9 + c] -= rw
			out81[c * 9 + p] -= rw
		}
	}

	private fun locDiagPrecision(a: Arena, gm: Int, k: Int): Double {
		val wOff = gm * GRID_LOCW_STRIDE
		var s = if (k == 2) a.gridLocW[wOff + 0] else 0.0
		for (e in 0 until NUM_EDGES_TOTAL) {
			if (EDGE_PARENT[e] == k || EDGE_CHILD[e] == k) s += a.gridLocW[wOff + 1 + e]
		}
		return s
	}

	private fun assimilateInfoLinear9x9(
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
		for (k in 0 until NUM_IMUS) {
			trPred += curL[k * 9 + k]
			trLoc += lLoc81[k * 9 + k]
		}
		for (i in 0 until 81) a.mat9H[i] = curL[i] + lLoc81[i]
		if (maxLoc < 1e-12) {
			System.arraycopy(a.mat9H, 0, curL, 0, 81)
			return
		}
		val basePred = trPred >= trLoc
		for (k in 0 until NUM_IMUS) {
			a.vec9H[k] = if (basePred) {
				IkMath.wrapRad(thLocArr[thLocOff + k] - curMu[k])
			} else {
				IkMath.wrapRad(curMu[k] - thLocArr[thLocOff + k])
			}
		}
		val weightMat = if (basePred) lLoc81 else curL
		for (r in 0 until NUM_IMUS) {
			var s = 0.0
			val rOff = r * 9
			for (c in 0 until NUM_IMUS) s += weightMat[rOff + c] * a.vec9H[c]
			a.vec9I[r] = s
		}
		System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
		for (k in 0 until NUM_IMUS) a.mat9B[k * 9 + k] += 1e-9
		if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C)) {
			for (k in 0 until NUM_IMUS) {
				val base = if (basePred) curMu[k] else thLocArr[thLocOff + k]
				curMu[k] = IkMath.wrapRad(base + a.vec9J[k])
			}
		}
		System.arraycopy(a.mat9H, 0, curL, 0, 81)
	}

	private fun fusePairToGrid(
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
		for (k in 0 until NUM_IMUS) {
			trF += lFwd81[k * 9 + k]
			trB += lBwd81[k * 9 + k]
		}
		for (i in 0 until 81) a.mat9H[i] = lFwd81[i] + lBwd81[i]
		// Pack smoothed Ls into gridLf[gm] once backward pass finishes!
		if (writeSig) packSym9(a.mat9H, a.gridLf, gm * GRID_LF_STRIDE)
		val useFwdBase = trF >= trB
		for (k in 0 until NUM_IMUS) {
			a.vec9H[k] = if (useFwdBase) {
				IkMath.wrapRad(muBwd[k] - muFwdArr[muFwdOff + k])
			} else {
				IkMath.wrapRad(muFwdArr[muFwdOff + k] - muBwd[k])
			}
		}
		val wMat = if (useFwdBase) lBwd81 else lFwd81
		for (r in 0 until NUM_IMUS) {
			var s = 0.0
			val rOff = r * 9
			for (c in 0 until NUM_IMUS) s += wMat[rOff + c] * a.vec9H[c]
			a.vec9I[r] = s
		}
		System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
		for (k in 0 until NUM_IMUS) a.mat9B[k * 9 + k] += 1e-4
		val vOff = gm * GRID_VEC64_STRIDE + GV_THSM
		if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C)) {
			for (k in 0 until NUM_IMUS) {
				val base = if (useFwdBase) muFwdArr[muFwdOff + k] else muBwd[k]
				a.gridVec64[vOff + k] = IkMath.wrapRad(base + a.vec9J[k])
			}
		} else {
			for (k in 0 until NUM_IMUS) a.gridVec64[vOff + k] = if (useFwdBase) muFwdArr[muFwdOff + k] else muBwd[k]
		}
		if (writeSig) {
			System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
			val sigReg = 1.0 / ((90.0 * DEG_TO_RAD) * (90.0 * DEG_TO_RAD))
			for (k in 0 until NUM_IMUS) a.mat9B[k * 9 + k] += sigReg
			a.vec9H.fill(0.0)
			if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9H, a.vec9I, a.mat9C)) {
				IkMath.invertSpdDiagFromCholesky(9, a.mat9C, a.vec9J, a.vec9H)
				val dOff = gm * GRID_DIAG32_STRIDE + GD_SIGSM
				for (k in 0 until NUM_IMUS) {
					a.gridDiag32[dOff + k] = (sqrt(max(0.0, a.vec9J[k])) * RAD_TO_DEG).toFloat()
				}
			}
		}
	}

	private fun marginalVar9x9(
		lArr: DoubleArray,
		lOff: Int,
		outVar9: DoubleArray,
		work81A: DoubleArray,
		work81L: DoubleArray,
		scratch9: DoubleArray,
	) {
		for (i in 0 until 81) work81A[i] = lArr[lOff + i]
		for (k in 0 until NUM_IMUS) work81A[k * 9 + k] += 1e-4
		scratch9.fill(0.0)
		if (IkMath.solveSpdCholeskyInPlace(9, work81A, scratch9, outVar9, work81L)) {
			IkMath.invertSpdDiagFromCholesky(9, work81L, outVar9, scratch9)
		} else {
			outVar9.fill(1e4)
		}
	}

	private fun packSym9(m81: DoubleArray, dst: DoubleArray, off: Int) {
		var idx = off
		for (r in 0 until NUM_IMUS) {
			val rOff = r * 9
			for (c in r until NUM_IMUS) {
				dst[idx++] = 0.5 * (m81[rOff + c] + m81[c * 9 + r])
			}
		}
	}

	private fun unpackSym9(src: DoubleArray, off: Int, dst81: DoubleArray) {
		var idx = off
		for (r in 0 until NUM_IMUS) {
			val rOff = r * 9
			for (c in r until NUM_IMUS) {
				val v = src[idx++]
				dst81[rOff + c] = v
				dst81[c * 9 + r] = v
			}
		}
	}

	private fun recordAbort(startSeq: Long, epoch: Long) {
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

	private fun finishTelemetry(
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
		lastSolveCpuMs = if (paced) pacer.totalWorkNs * 1e-6 else wallMs
		lastDutyCycle = if (paced) pacer.dutyCycle() else 1.0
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

	private fun estimateSegDtMed(a: Arena, segSeq0: Long, nSeg: Int): Double {
		if (nSeg < 2) return 0.02
		val nSamp = min(SORT_BUF_CAP, nSeg - 1)
		val st = max(1, (nSeg - 1) / nSamp)
		var cnt = 0
		var i = 0
		while (i < nSeg - 1 && cnt < SORT_BUF_CAP) {
			val d = a.ringTSec[ringIdx(segSeq0 + i + 1)] - a.ringTSec[ringIdx(segSeq0 + i)]
			if (d in 1e-4..0.15) a.sortBuf[cnt++] = d
			i += st
		}
		return if (cnt > 0) IkMath.medianInPlace(a.sortBuf, cnt) else 0.02
	}

	private fun hasNonZeroGram(g: DoubleArray): Boolean {
		for (i in g.indices) if (abs(g[i]) > 1e-12) return true
		return false
	}

	private fun findCacheStartIdx(a: Arena, segSeq0: Long, nCache: Int, t0Abs: Double, targetRel: Double): Int {
		var lo = 0
		var hi = nCache
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			val tr = a.ringTSec[ringIdx(segSeq0 + (mid shl 1))] - t0Abs
			if (tr < targetRel) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun lowerBoundRingT(a: Arena, seq0: Long, n: Int, t0Abs: Double, targetRel: Double): Int {
		var lo = 0
		var hi = n
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if ((a.ringTSec[ringIdx(seq0 + mid)] - t0Abs) < targetRel) lo = mid + 1 else hi = mid
		}
		return lo.coerceIn(0, max(0, n - 1))
	}

	private fun upperBoundRingT(a: Arena, seq0: Long, n: Int, t0Abs: Double, targetRel: Double): Int {
		var lo = 0
		var hi = n
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if ((a.ringTSec[ringIdx(seq0 + mid)] - t0Abs) <= targetRel) lo = mid + 1 else hi = mid
		}
		return lo
	}

	internal fun nearestGridLocal(a: Arena, mOff: Int, mLen: Int, tRel: Double): Int {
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

	private fun interpGridYawRad(a: Arena, mOff: Int, mLen: Int, tRel: Double, k: Int): Double {
		if (mLen <= 0) return 0.0
		if (mLen == 1) return a.gridVec64[mOff * GRID_VEC64_STRIDE + GV_THSM + k]
		var lo = 0
		var hi = mLen - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (a.gridTG[mOff + mid] < tRel) lo = mid + 1 else hi = mid
		}
		if (lo == 0) return a.gridVec64[mOff * GRID_VEC64_STRIDE + GV_THSM + k]
		val t0 = a.gridTG[mOff + lo - 1]
		val t1 = a.gridTG[mOff + lo]
		val th0 = a.gridVec64[(mOff + lo - 1) * GRID_VEC64_STRIDE + GV_THSM + k]
		val th1 = a.gridVec64[(mOff + lo) * GRID_VEC64_STRIDE + GV_THSM + k]
		val frac = ((tRel - t0) / max(1e-6, t1 - t0)).coerceIn(0.0, 1.0)
		return IkMath.wrapRad(th0 + frac * IkMath.wrapRad(th1 - th0))
	}

	private fun mat3TransMulElem(a9: DoubleArray, b9: DoubleArray, r: Int, c: Int): Double = a9[0 * 3 + r] * b9[0 * 3 + c] + a9[1 * 3 + r] * b9[1 * 3 + c] + a9[2 * 3 + r] * b9[2 * 3 + c]

	private fun svd2x2MountAxis(sxx: Double, sxz: Double, szz: Double, out4: DoubleArray) {
		val tr = sxx + szz
		val diff = sxx - szz
		val disc = hypot(0.5 * diff, sxz)
		val l1 = 0.5 * tr + disc
		val l2 = max(1e-12, 0.5 * tr - disc)
		var vx = 1.0
		var vz = 0.0
		if (abs(sxz) > 1e-12 || abs(sxx - l1) > 1e-12) {
			val nrm = hypot(sxz, l1 - sxx)
			if (nrm > 1e-12) {
				vx = sxz / nrm
				vz = (l1 - sxx) / nrm
			}
		}
		out4[0] = vx
		out4[1] = vz
		out4[2] = if (l1 > 1e-12) sqrt(max(l1, 0.0) / l2) else 0.0
		out4[3] = l1
	}

	// -------------------------------------------------------------------------
	// Public Query & Unit-Test Hooks
	// -------------------------------------------------------------------------

	/** Lock-free read of the latest published [BackgroundReferenceResult]. */
	fun getLatestResult(): BackgroundReferenceResult = liveResult

	private fun markArmAcquired(result: BackgroundReferenceResult) {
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

	internal fun getSolveEpoch(): AtomicLong = solveEpoch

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
		private const val CAL_WINDOW_MAX_S = 60.0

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
		private val SQRT_4P5 = sqrt(4.5)
		private val COS_20_DEG = cos(20.0 * DEG_TO_RAD)
		private val COS_25_DEG = cos(25.0 * DEG_TO_RAD)
		private val COS_40_DEG = cos(40.0 * DEG_TO_RAD)
		private val COS_82_DEG = cos(82.0 * DEG_TO_RAD)

		// Reference v3.1 circular-HMM VR controller arm solver constants & static precomputed tables
		private const val HAND_FREEZE_STREAK_STATIC = 25 // 0.50 s @ 50 Hz
		private const val HAND_FREEZE_STREAK_MOVING = 10 // 0.20 s @ 50 Hz while UA or HMD moves
		private const val ARM_MIN_CLEAN_SUBSEG = 25 // 0.50 s @ 50 Hz
		internal const val ARM_PACK_STRIDE = 12
		internal const val ARM_HMM_DT_BIN_S = 8.0
		private const val ARM_HMM_TILT_MIN_DEG = 22.0
		private const val ARM_HMM_D_SPAN_MIN_M = 0.08
		private const val ARM_HMM_D_REACH_MARGIN_M = 0.03
		internal const val ARM_HMM_CAUCHY_DELTA_M = 0.055
		internal const val ARM_HMM_SIGMA_GEOM_M = 0.040
		private const val ARM_HMM_TAU_CORR_S = 8.0
		private const val ARM_HMM_Q_DEG_RT_S = 0.30
		private const val ARM_HMM_RST_CONT_SIG_DEG = 0.50
		private const val ARM_HMM_RST_P_SLIP = 0.005
		private const val ARM_HMM_RST_SLIP_SIG_DEG = 45.0
		private const val ARM_HMM_RST_PRIOR_SIG_DEG = 35.0
		private const val ARM_HMM_GRIP_CTRL_M = 0.095
		private const val ARM_HMM_GRIP_CTRL_SIG_M = 0.025
		private const val ARM_HMM_GRIP_HAND_M = 0.015
		private const val ARM_HMM_GRIP_HAND_SIG_M = 0.025
		private const val ARM_HMM_MAX_HAND_SPD_MS = 4.5
		private const val ARM_HMM_SIG_MIN_DEG = 2.5
		private const val ARM_HMM_SIG_MAX_DEG = 45.0
		private const val ARM_HMM_PUB_SIG_FLOOR_DEG = 3.5
		private const val ARM_HMM_UNIF_SLIP = 1e-4
		private const val ARM_HMM_LOC_HALF_CELLS = 15 // +-30 deg @ 2.0 deg/cell
		private const val ARM_HMM_FAR_CELLS = 22 // > 45 deg @ 2.0 deg/cell (23 * 2 = 46 deg)
		internal const val ARM_HMM_G8_SLOC_MIN = 0.85
		internal const val ARM_HMM_G8_SIG_MAX_DEG = 10.0
		internal const val ARM_HMM_G8_MFAR_MIN_NATS = 3.0

		// Meter-space bent-elbow Channel 2 arm yaw likelihood constants (exact SHARK @ c271c26 parity)
		private const val ARM_CH2_SIGMA_PLANE_M = 0.08
		private const val ARM_CH2_BETA_EXT_RAD = 15.0 * DEG_TO_RAD
		private const val ARM_CH2_PHI0_RAD = 115.0 * DEG_TO_RAD
		private const val ARM_CH2_PHI_MIN_RAD = 45.0 * DEG_TO_RAD
		private const val ARM_CH2_PHI_FULL_RAD = 90.0 * DEG_TO_RAD
		private const val ARM_CH2_TILT_FULL_DEG = 22.0
		private const val ARM_CH2_TILT_MAX_DEG = 45.0
		private const val ARM_CH2_M_CLAMP_RAD = 35.0 * DEG_TO_RAD
		private const val ARM_CH2_MIN_STD_M = 0.015
		private const val ARM_CH2_SIG_CAL_MAX_DEG = 8.0
		private const val ARM_CH2_NEAR_C1_S = 60.0
		private const val ARM_CH2_PHI_CAL_MIN_RAD = 55.0 * DEG_TO_RAD
		private const val ARM_CH2_TILT_CAL_MAX_DEG = 45.0
		internal const val ARM_CH1_SCHUR_GUARD_MAX = 0.25
		internal const val ARM_CH1_SCHUR_GUARD_DPSI_DEG = 10.0
		private const val APPLIED_ARM_STATE_VALID = 1 shl 2

		private fun resolveArmCh2Enabled(): Boolean {
			val raw = System.getProperty("shark.arm.ch2") ?: System.getenv("SHARK_ARM_CH2") ?: return true
			val v = raw.trim().lowercase()
			return v != "0" && v != "false" && v != "no" && v != "off"
		}

		private val ARM_HMM_PHI = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_COS = DoubleArray(ARM_HMM_K)
		internal val ARM_HMM_SIN = DoubleArray(ARM_HMM_K)
		private val ARM_HMM_LP_RST = DoubleArray(ARM_HMM_K)
		private val ARM_HMM_K7_STEP = DoubleArray(7)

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
		private const val HMD_FROZEN_MIN_S = 0.060
		const val GAP_RESET_S = 0.15
		const val PUSH_INTERVAL_NS = 19_800_000L // ~50.0 Hz decimated SPSC push
		const val DISCONT_PAD_FRAMES = 18 // +-0.35 s at 50 Hz
		const val WINDOW_S = 300.0
		const val STRIDE_S = 15.0
		private val STAND_Y_TAU_S = -30.0 / ln(0.7)
		private val ARM_CH2_M_TAU_S = -30.0 / ln(0.75)
		const val LAG_NOMINAL_S = 15.0
		const val DEFAULT_REPLAY_LATENCY_S = 0.5
		const val SVF4_FC_HZ = 4.2
		const val GRID_STEP_S = 0.5
		const val WIN_HALF_S = 2.0
		const val OVERLAP_DIV = 8.0
		const val MIN_EDGE_INFO_BG = 35.0
		const val STRAP_LAM = 20.0
		const val STRAP_N_IRLS = 4
		const val STRAP_PRIOR_TAU_S = 1800.0 // Wave 4B M3: 30-min finite-horizon gPrior decay
		const val M4A_EDGE_COUNT = 6 // E0..E5 only (E6/E7 arms & E8 excluded from M4a re-anchor)
		private const val M4A_EDGE_MASK = 0x3F
		const val M4A_MIN_EIG_WIN = 25.0
		const val M4A_MIN_MEAN_KFROB = 1.2
		const val M4A_MAX_REL_RMS = 0.35
		const val M4A_MAX_REL_RMS_E0 = 0.55
		const val M4A_BOUNCE_RMS_TORSO_MAX = 0.60
		const val M4A_BOUNCE_RMS_LEG_MAX = 1.35
		const val M4A_BOUNCE_RATIO_MAX = 0.95
		const val M4A_MIN_WINDOW_DUR_S = 239.0
		private const val M4A_FALLBACK_LAM = 2.0
		private const val BOUNCE_BP_LO_HZ = 5.0
		private const val BOUNCE_BP_HI_HZ = 14.0
		const val GREEN_MIN_EIG_BG = 12.0

		// 12 Hz 2nd-order Butterworth AA LPF precomputed constants
		private const val AA_FC_HZ = 12.0
		private const val AA_WN = 2.0 * PI * AA_FC_HZ
		private const val AA_SIG = Z_BUTTER * AA_WN
		private val AA_WD = AA_WN * sqrt(1.0 - Z_BUTTER * Z_BUTTER)
		private val AA_INV_WD = 1.0 / AA_WD
		private val AA_SIG_OVER_WD = AA_SIG / AA_WD
		private val AA_NEG_WN2_OVER_WD = -AA_SIG * AA_SIG / AA_WD - AA_WD

		// S^1 Markov process noise & Reference v3 Fix A robust continuity constants
		private const val Q_ACT_VAR = (0.70 * DEG_TO_RAD) * (0.70 * DEG_TO_RAD)
		private const val Q_DEAD_VAR = (1.50 * DEG_TO_RAD) * (1.50 * DEG_TO_RAD)
		private const val YAW_CONT_SIGMA_RAD = 0.25 * DEG_TO_RAD
		private const val YAW_CONT_CAUCHY_RAD = 3.0 * DEG_TO_RAD
		private const val YAW_CONT_SLIP_RAD = 35.0 * DEG_TO_RAD
		private const val YAW_CONT_P_SLIP = 0.04
		private const val YAW_CONT_CONF_INFO_RAD2 = 1.0 / ((10.0 * DEG_TO_RAD) * (10.0 * DEG_TO_RAD))

		// Wave 4A F4_G45_acc24_halfLR per-arm streaming d_eff accumulation & 0.5x L+R pooling constants
		private const val ARM_DEFF_GRID_MAX = 25 // <=21 1-cm grid points + slot 24 dLo tag
		private const val ARM_DEFF_ACC_W_MAX = 24.0
		private const val ARM_DEFF_ACC_DECAY = 0.98
		private val ARM_DEFF_ACC_TAU_S = -30.0 / ln(ARM_DEFF_ACC_DECAY)
		private const val ARM_DEFF_DIV_GUARD_M = 0.055
		private const val ARM_DEFF_DIV_GUARD_MIN_WIN_W = 6.0
		private const val ARM_DEFF_LR_GATE_M = 0.035
		private const val ARM_DEFF_LR_MIN_G45_BINS = 4
		private const val ARM_DEFF_LR_WEIGHT = 0.5
		private const val ARM_DEFF_META_STRIDE = 11
		private const val ADM_NOK = 0
		private const val ADM_NBINS = 1
		private const val ADM_HOTPLUG = 2
		private const val ADM_CLEAN_G45_BINS = 3
		private const val ADM_WIN_W = 4
		private const val ADM_EXIT_W = 5
		private const val ADM_COMB_W = 6
		private const val ADM_SINGLE_D = 7
		private const val ADM_CLEAN_OK = 8
		private const val ADM_ACC_CLEARED = 9
		private const val ADM_ORIG_D = 10

		const val DEFAULT_HEAD_SHIFT = 0.08
		const val DEFAULT_NECK_LENGTH = 0.145
		private val DEFAULT_CHEST_HEAD_U = doubleArrayOf(0.0, 0.30, 0.0)
		private val WIDE_RESET_PRIOR_SIGMA_DEG = doubleArrayOf(6.0, 6.0, 6.0, 15.0, 15.0, 15.0, 15.0, 20.0, 20.0)

		private val EDGE_PARENT = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2, 0)
		private val EDGE_CHILD = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 2)
		private val GROUP1_EDGES = intArrayOf(0, 2, 3, 8)
		private val GROUP2_CHEST_PARENT_EDGES = intArrayOf(6, 7)
		private val LEG_EDGES = intArrayOf(4, 5)
		private val TORSO_CHECK_EDGES = intArrayOf(0, 1, 8)

		private val DEFAULT_NOMINAL_EDGE_U = doubleArrayOf(
			0.0, 0.0205, 0.0, 0.0, -0.0923, 0.0,
			0.0, 0.0923, 0.0, 0.0, -0.1999, 0.0,
			-0.13, -0.0205, 0.0, 0.0, 0.2089, 0.0,
			0.13, -0.0205, 0.0, 0.0, 0.2089, 0.0,
			0.0, -0.2089, 0.0, 0.0, 0.2541, 0.0,
			0.0, -0.2089, 0.0, 0.0, 0.2541, 0.0,
			-0.175, 0.10, 0.0, 0.0, 0.1585, 0.0,
			0.175, 0.10, 0.0, 0.0, 0.1585, 0.0,
			0.0, 0.1129, 0.0, 0.0, -0.2922, 0.0,
		)

		// Ring flag bits (bits 0..8 = IMU fresh mask)
		private const val RFLAG_NAT_OK = 1 shl 9
		private const val RFLAG_LHAND_OK = 1 shl 10
		internal const val RFLAG_RHAND_OK = 1 shl 11
		private const val RFLAG_BAD_BASE = 1 shl 12
		private const val RFLAG_DISCONT = 1 shl 13
		private const val RFLAG_PAUSE = 1 shl 14
		private const val RFLAG_MODE_6T = 1 shl 15
		private const val RFLAG_HAS_L_ARM = 1 shl 16
		internal const val RFLAG_HAS_R_ARM = 1 shl 17
		private const val RFLAG_LHAND_FROZEN = 1 shl 18
		private const val RFLAG_RHAND_FROZEN = 1 shl 19

		// Per-window segment flag bits
		private const val SFLAG_BAD_GLOBAL = 1 shl 0
		private const val SFLAG_ALL_VALID = 1 shl 1
		private const val SFLAG_UPRIGHT_ACT = 1 shl 2
		private const val SFLAG_SIT = 1 shl 3
		private const val SFLAG_KNEEL = 1 shl 4
		private const val SFLAG_LIE = 1 shl 5
		private const val SFLAG_EXIT_SLICE = 1 shl 6
		private const val SFLAG_STRICT_UP = 1 shl 7

		// Compact grid array strides & offsets (gridTG stored separately so Mounting cannot clobber timestamps)
		private const val GRID_OBS_STRIDE = 30
		private const val GOBS_DNET = 0
		private const val GOBS_INFE = 9
		private const val GOBS_RE = 18
		private const val GOBS_DCH = 27
		private const val GOBS_INFCH = 28
		private const val GOBS_RCH = 29

		// Dead gridObs (18,300 doubles) reuse layout inside Step 10 circular-HMM arm solver (17,832 used)
		internal const val HMM_LL_OFF = 0
		private const val HMM_ALPHA_OFF = ARM_HMM_MAX_BINS * ARM_HMM_K // 8,280
		private const val HMM_BETA_CUR_OFF = 2 * ARM_HMM_MAX_BINS * ARM_HMM_K // 16,560
		private const val HMM_BETA_NEXT_OFF = HMM_BETA_CUR_OFF + ARM_HMM_K // 16,740
		private const val HMM_WORK_A_OFF = HMM_BETA_NEXT_OFF + ARM_HMM_K // 16,920
		private const val HMM_WORK_B_OFF = HMM_WORK_A_OFF + ARM_HMM_K // 17,100
		internal const val HMM_BIN_META_OFF = HMM_WORK_B_OFF + ARM_HMM_K // 17,280
		internal const val HMM_BIN_META_STRIDE = 12
		internal const val BM_TSESS = 0
		internal const val BM_TREL = 1
		internal const val BM_WEFF = 2
		internal const val BM_SEG = 3
		internal const val BM_Q0 = 4
		internal const val BM_Q1 = 5
		private const val BM_MED_RES = 6
		private const val BM_MAD_RES = 7
		internal const val BM_THSM = 8
		internal const val BM_SIGLOC = 9
		internal const val BM_SLOC = 10
		internal const val BM_MFAR = 11

		// Dead gridLocW (6,100 doubles) reuse layout inside Step 10 circular-HMM arm solver (~1,498 used)
		private const val LOCW_ARM_PRIOR_SNAP = 0
		internal const val LOCW_ARM_PRIOR_CAND = 2 * ARM_HMM_K // 360
		private const val LOCW_DEFF_SCORES = 4 * ARM_HMM_K // 720
		private const val LOCW_KERN_WORK = LOCW_DEFF_SCORES + 64 // 784
		private const val LOCW_SEG_OK_START = LOCW_KERN_WORK + ARM_HMM_K // 964
		private const val LOCW_SEG_OK_END = LOCW_SEG_OK_START + MAX_SEGS // 972
		internal const val LOCW_BIN_SWAP = LOCW_SEG_OK_END + MAX_SEGS // 980
		private const val LOCW_BIN_HAS_RES = LOCW_BIN_SWAP + ARM_HMM_MAX_BINS // 1,026
		private const val LOCW_ARM_SNAP_META = LOCW_BIN_HAS_RES + ARM_HMM_MAX_BINS // 1,072 (8 doubles)
		private const val LOCW_BIN_MED_ABS = LOCW_ARM_SNAP_META + 8 // 1,080 (46 doubles)
		private const val LOCW_BIN_G45_OK = LOCW_BIN_MED_ABS + ARM_HMM_MAX_BINS // 1,126 (46 doubles)
		private const val LOCW_ARM_ACC_SNAP_LOSS = LOCW_BIN_G45_OK + ARM_HMM_MAX_BINS // 1,172 (50 doubles)
		private const val LOCW_ARM_ACC_SNAP_W = LOCW_ARM_ACC_SNAP_LOSS + 2 * ARM_DEFF_GRID_MAX // 1,222 (2 doubles)
		private const val LOCW_ARM_WIN_CURVE = LOCW_ARM_ACC_SNAP_W + 2 // 1,224 (50 doubles)
		private const val LOCW_ARM_EXIT_CURVE = LOCW_ARM_WIN_CURVE + 2 * ARM_DEFF_GRID_MAX // 1,274 (50 doubles)
		private const val LOCW_ARM_COMB_NUM = LOCW_ARM_EXIT_CURVE + 2 * ARM_DEFF_GRID_MAX // 1,324 (50 doubles)
		private const val LOCW_ARM_ACC_CAND_LOSS = LOCW_ARM_COMB_NUM + 2 * ARM_DEFF_GRID_MAX // 1,374 (50 doubles)
		private const val LOCW_ARM_ACC_CAND_W = LOCW_ARM_ACC_CAND_LOSS + 2 * ARM_DEFF_GRID_MAX // 1,424 (2 doubles)
		private const val LOCW_ARM_ACC_CAND_ACT = LOCW_ARM_ACC_CAND_W + 2 // 1,426 (2 doubles)
		private const val LOCW_ARM_DEFF_META = LOCW_ARM_ACC_CAND_ACT + 2 // 1,428 (22 doubles)
		private const val LOCW_ARM_SEG_ACC = LOCW_ARM_DEFF_META + 2 * ARM_DEFF_META_STRIDE // 1,450 (25 doubles)
		private const val LOCW_ARM_SUB_CURVE = LOCW_ARM_SEG_ACC + ARM_DEFF_GRID_MAX // 1,475 (25 doubles)
		private const val LOCW_ARM_PACKED_SIDE = LOCW_ARM_SUB_CURVE + ARM_DEFF_GRID_MAX // 1,500 (1 double)
		internal const val LOCW_ARM_DEFF_BINS = LOCW_ARM_PACKED_SIDE + 1 // 1,501 (46 doubles)
		internal const val LOCW_ARM_CH1_WEFF = LOCW_ARM_DEFF_BINS + ARM_HMM_MAX_BINS // 1,547 (46 doubles)
		private const val LOCW_ARM_CH2_PSI_C = LOCW_ARM_CH1_WEFF + ARM_HMM_MAX_BINS // 1,593 (46 doubles)
		private const val LOCW_ARM_CH2_MSK_C = LOCW_ARM_CH2_PSI_C + ARM_HMM_MAX_BINS // 1,639 (46 doubles)
		private const val LOCW_ARM_CH2_BIN_MEDS = LOCW_ARM_CH2_MSK_C + ARM_HMM_MAX_BINS // 1,685 (46 doubles)
		private const val LOCW_ARM_CH2_SNAP_M_RAD = LOCW_ARM_CH2_BIN_MEDS + ARM_HMM_MAX_BINS // 1,731 (2 doubles)
		private const val LOCW_ARM_CH2_SNAP_M_VALID = LOCW_ARM_CH2_SNAP_M_RAD + 2 // 1,733 (2 doubles)
		private const val LOCW_ARM_CH2_SNAP_M_N = LOCW_ARM_CH2_SNAP_M_VALID + 2 // 1,735 (2 doubles)
		private const val LOCW_ARM_CH2_SNAP_M_T = LOCW_ARM_CH2_SNAP_M_N + 2 // 1,737 (2 doubles)
		private const val LOCW_ARM_CH2_USE_W = LOCW_ARM_CH2_SNAP_M_T + 2 // 1,739 (256 doubles; HUBER_CAP = 256)
		private const val LOCW_ARM_CH2_USE_XT = LOCW_ARM_CH2_USE_W + HUBER_CAP // 1,993 (256 doubles)
		private const val LOCW_ARM_CH2_CA = LOCW_ARM_CH2_USE_XT + HUBER_CAP // 2,249 (256 doubles)
		private const val LOCW_ARM_CH2_CB = LOCW_ARM_CH2_CA + HUBER_CAP // 2,505 (256 doubles)
		private const val LOCW_ARM_CH2_CC = LOCW_ARM_CH2_CB + HUBER_CAP // 2,761 (256 doubles)
		private const val LOCW_ARM_CH2_ZA = LOCW_ARM_CH2_CC + HUBER_CAP // 3,017 (256 doubles)
		private const val LOCW_ARM_CH2_ZB = LOCW_ARM_CH2_ZA + HUBER_CAP // 3,273 (256 doubles)
		private const val LOCW_ARM_CH2_ZC = LOCW_ARM_CH2_ZB + HUBER_CAP // 3,529 (256 doubles; end 3,785 <= 6,100)

		private const val GRID_LOCW_STRIDE = 10
		private const val GRID_LF_STRIDE = 45
		internal const val GRID_VEC64_STRIDE = 36
		private const val GV_THLOC = 0
		private const val GV_MUF = 9
		internal const val GV_THSM = 18
		private const val GV_QDIAG = 27
		internal const val GRID_DIAG32_STRIDE = 58
		private const val GD_MUFP = 0
		private const val GD_MUBP = 9
		private const val GD_PFD = 18
		private const val GD_PBD = 27
		internal const val GD_SIGSM = 27 // shares slot with PBD after slip pass finishes!
		private const val GD_LFPD = 36
		private const val GD_LBPD = 45
		private const val GD_UP_F = 54
		private const val GD_SIT_F = 55
		private const val GD_KNEEL_F = 56
		private const val GD_LIE_F = 57
		internal const val GRID_BYTE_STRIDE = 20
		private const val GB_WIN_ACT = 0
		private const val GB_OBSLOC = 1
		internal const val GB_OBSST = 10
		private const val GB_HIP_OK = 19

		// Buffer-reuse offsets inside trkBufA / trkBufB (90,000 floats each)
		private const val COM_ACH_OFF = 22_500
		private const val COM_WHMD_OFF = 45_000
		private const val COM_SPARE_OFF = 52_500
		private const val ARM_CH_COL1_OFF = 22_500
		private const val ARM_PHF_OFF = 45_000
		private const val ARM_UARM_OFF = 67_500
		private const val MNT_HY_OFF = 45_000
		private const val MNT_SPD_OFF = 60_000
		private const val MNT_WDIR_OFF = 75_000
		private const val MNT_HRAT_OFF = 15_000
		private const val MNT_BOUTC_OFF = 30_000
		private const val MNT_BOUTZ0_OFF = 45_000
		private const val MNT_BOUTZ1_OFF = 60_000
		private const val MNT_DISTUP_OFF = 75_000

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
		fun verticalYawRadFromMat3(r: DoubleArray, off: Int = 0): Double {
			val s = r[off + 2] - r[off + 6]
			val c = r[off + 0] + r[off + 8]
			return if (s * s + c * c < 1e-12) 0.0 else atan2(s, c)
		}

		/** HMD yaw extraction matching `OnlineMountingEstimator.hmdYawRadFromMat3` (`-r[5] > 0` zenith guard). */
		@JvmStatic
		fun hmdYawRadFromMat3(r: DoubleArray, off: Int = 0): Double {
			val fx = -r[off + 2]
			val fz = -r[off + 8]
			val hn = hypot(fx, fz)
			val ux = r[off + 1]
			val uz = r[off + 7]
			val yf = atan2(-fx, -fz)
			val yb = if (-r[off + 5] > 0.0) atan2(ux, uz) else atan2(-ux, -uz)
			return IkMath.wrapRad(if (hn >= 0.25) yf else yb)
		}

		private fun isFiniteVec3Arr(v: DoubleArray, off: Int): Boolean = v.size >= off + 3 && v[off].isFinite() && v[off + 1].isFinite() && v[off + 2].isFinite()

		private fun isFiniteQuat4(q: DoubleArray, off: Int): Boolean {
			if (q.size < off + 4) return false
			val n2 = q[off] * q[off] + q[off + 1] * q[off + 1] + q[off + 2] * q[off + 2] + q[off + 3] * q[off + 3]
			return n2.isFinite() && n2 > 1e-24
		}

		private fun normalizeQuat4Into(src: DoubleArray, sOff: Int, dst: DoubleArray, dOff: Int) {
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

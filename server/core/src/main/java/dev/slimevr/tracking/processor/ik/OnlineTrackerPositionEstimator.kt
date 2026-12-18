package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonProperty
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Clean-room causal online 3D tracker position/offset estimator (`alpha/v2`).
 *
 * Consumes pre-heading 3.0 Hz SVF4 signals from [FrontEndSignalBus] and posture/standing state
 * from [PostureAndStandingState], runs the `[0.25, 0.90] Hz` HMD-to-chest CoM band-pass filter,
 * accumulates rate-invariant `dt`-weighted 6x6 Gram systems across active torso+leg edges
 * (`E0..E5` plus `E8` loop chord; zero per-tick allocations), and solves at 1 Hz via zero-alloc
 * [IkMath] Cholesky/Jacobi with quiet-calibrated BCLS debiasing, Cauchy-4 poke rejection,
 * `0.25x` non-upright `E0` bootstrap, `EB_VER` verify-instead-of-wipe, 2-bout yaw-aligned slip
 * detection, full `R_right` mount transport, `BgRef` capped fusion, and Wave 4B `M4a` re-anchor.
 */
class OnlineTrackerPositionEstimator(
	private var onAllGreenPersist: ((Map<String, List<Double>>) -> Unit)? = null,
) {
	// =========================================================================
	// 1. Data Types, Companion Constants & Static Priors / Geometry
	// =========================================================================

	data class EdgeDef(val index: Int, val parent: Int, val child: Int, val name: String)

	data class EdgeStatusSnapshot(
		val name: String,
		val green: Boolean,
		val minEig: Double,
		val stabCm: Double,
		val up: DoubleArray,
		val uc: DoubleArray,
	)

	data class StrapSnapshot(
		val enabled: Boolean,
		val warmStarted: Boolean,
		val waitingForReset: Boolean,
		val allGreen: Boolean,
		@get:JsonProperty("nGreen")
		val nGreen: Int,
		@get:JsonProperty("tAccumS")
		val tAccumS: Double,
		val warmupRemainingS: Double,
		val edges: List<EdgeStatusSnapshot>,
		val suspectedSlipEdges: List<String> = emptyList(),
	)

	companion object {
		const val NUM_TRACKERS = 9
		const val NUM_EDGES = 8
		const val FC_HZ = 3.0
		const val WC = 2.0 * PI * FC_HZ
		const val WC2 = WC * WC
		const val COM_LP_FC_HZ = 0.90
		const val COM_LP_WC = 2.0 * PI * COM_LP_FC_HZ
		const val COM_LP_WC2 = COM_LP_WC * COM_LP_WC
		const val COM_HP_FC_HZ = 0.25
		const val COM_HP_WC = 2.0 * PI * COM_HP_FC_HZ
		const val COM_WARMUP_S = 2.0
		const val AUX_E8_POST_LOCK_GRACE_S = 5.0
		const val E0_NON_UPRIGHT_WEIGHT = 0.25
		const val RESET_WARMUP_S = 1.5
		const val STALE_RECOVERY_WARMUP_S = 0.25
		const val MAX_DT_S = 0.15
		const val MAX_ACC_MPS2 = FrontEndSignalBus.MAX_ACC_MPS2
		const val MIN_EDGE_K_FROB = 4.0
		const val BATCH_MIN_K_FROB = 2.0
		const val TORSO_K_FROB_MIN = 1.2
		const val TORSO_CO_MOVE_K_MIN = 0.85
		const val TORSO_K_FROB_FULL = 2.8
		const val CAUCHY_FLOOR_MPS2 = 0.30
		const val CAUCHY_EDGE_LEN_COEFF = 0.85
		const val CAUCHY_Y_ALPHA = 0.25
		const val ANAT_AXIAL_FRAC = 0.15
		const val MAX_AGE_MS = 50.0
		const val MAX_LEVER_M = 0.45
		const val COLD_LAMBDA = 20.0
		const val WARM_LAMBDA = 150.0
		const val SIGMA_MIN_THRESH = 40.0
		const val TORSO_SIGMA_MIN_THRESH = 16.0
		const val TORSO_EIG1_MIN_THRESH = 22.0
		const val TORSO_EIG3_MIN_THRESH = 80.0
		const val BCLS_QUIET_K_FROB_MAX = 0.8
		const val BCLS_MIN_QUIET_DT_S = 2.0
		const val BCLS_DEFAULT_SIGMA_K = 0.045
		const val BCLS_RAW_FLOOR_FRAC = 0.35
		const val STAB_THRESH_M = 0.008
		const val STAB_WINDOW_S = 10.0
		const val HIST_CAP = 16
		const val VERIFY_MIN_EXC_S = 3.0
		const val VERIFY_MIN_Y2 = 1.5
		const val VERIFY_MIN_Y_MPS2 = 0.20
		const val VERIFY_MIN_EIG = 12.0
		const val VERIFY_MAX_REL_RMS = 0.95
		const val VERIFY_MAX_DU_M = 0.065
		const val MOUNT_ROT_APPLY_MIN_DEG = 0.5
		const val MOUNT_ROT_INVALIDATE_DEG = 75.0
		const val STRAP_GAMMA_OVERWRITE_THRESH = 0.65
		const val VERIFY_REL_DU_GATE_M = 0.055
		const val SLIP_BOUT_EXC_S = 3.0
		const val SLIP_BOUT_MIN_Y2 = 1.5
		const val SLIP_BOUT_SEP_S = 10.0
		const val SLIP_MAX_REL_RMS = 0.65
		const val SLIP_MIN_REL_RMS_FOR_DU = 0.30
		const val SLIP_MAX_DU_M = 0.090
		const val SLIP_CONSECUTIVE_BOUTS = 2
		const val M4A_EDGE_COUNT = 6 // E0..E5 only (E6/E7 arms & E8 excluded)
		const val M4A_SHIFT_THRESH_M = 0.050
		const val M4A_DISJOINT_SEP_S = 300.0
		private const val M4A_DISJOINT_TOL_S = 0.05
		const val M4A_COS_THRESH = 0.70
		const val UCH_SIGMA_MIN_THRESH = 40.0
		const val UCH_STAB_THRESH_M = 0.015
		const val UCH_MEASURED_MIN_EIG = 10.0
		const val UCH_PIVOT_SHIFT_THRESH_M = 0.005
		const val UCH_MAX_W_HMD_DEG_S = FrontEndSignalBus.MAX_W_HMD_DEG_S
		const val UCH_MAX_W_CHEST_DEG_S = 220.0
		const val UCH_MAX_ACH_MPS2 = 6.0
		const val UCH_OMEGA_EMA_TAU_S = 0.05
		const val UCH_CAUCHY_FLOOR_MPS2 = 0.80
		const val UCH_CAUCHY_Y_ALPHA = 0.35
		const val UCH_MAX_X_M = 0.18
		const val UCH_MIN_Y_M = 0.05
		const val UCH_MAX_Y_M = 0.35
		const val UCH_MAX_Z_M = 0.22

		val ROLE_NAMES = arrayOf("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")

		val EDGES = arrayOf(
			EdgeDef(0, 0, 1, "HIP->WAIST"),
			EdgeDef(1, 1, 2, "WAIST->CHEST"),
			EdgeDef(2, 0, 3, "HIP->L_TH"),
			EdgeDef(3, 0, 4, "HIP->R_TH"),
			EdgeDef(4, 3, 5, "L_TH->L_SH"),
			EdgeDef(5, 4, 6, "R_TH->R_SH"),
			EdgeDef(6, 2, 7, "CH->L_UA"),
			EdgeDef(7, 2, 8, "CH->R_UA"),
		)

		val EDGE_HIP_CHEST = EdgeDef(IkDefaults.EDGE_HIP_CHEST_DIRECT, 0, 2, "HIP->CHEST")
		val ALL_EDGES = EDGES + EDGE_HIP_CHEST

		internal fun armMaskOf(offsets: Map<String, *>): Int {
			var mask = 0
			for (e in 6..7) if (offsets.containsKey(EDGES[e].name)) mask = mask or (1 shl e)
			return mask
		}

		/** Builds `9 x 6` anatomical cold strap priors `[upx, upy, upz, ucx, ucy, ucz]` in meters. */
		fun buildAnatColdPriors(
			upperChestLen: Double = 0.16,
			chestLen: Double = 0.16,
			waistLen: Double = 0.20,
			hipLen: Double = 0.04,
			upperLegLen: Double = 0.42,
			lowerLegLen: Double = 0.50,
			upperArmLen: Double = 0.26,
			hipsWidth: Double = 0.26,
			shouldersWidth: Double = 0.35,
		): Array<DoubleArray> {
			val priors = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
			fillAnatColdPriors(priors, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen, upperArmLen, hipsWidth, shouldersWidth)
			return priors
		}

		private fun setRow6(dst: DoubleArray, a: Double, b: Double, c: Double, d: Double, e: Double, f: Double) {
			dst[0] = a
			dst[1] = b
			dst[2] = c
			dst[3] = d
			dst[4] = e
			dst[5] = f
		}

		private fun fillNominal50Priors(
			dst: Array<DoubleArray>,
			upperChestLen: Double,
			chestLen: Double,
			waistLen: Double,
			hipLen: Double,
			upperLegLen: Double,
			lowerLegLen: Double,
			upperArmLen: Double,
			hipsWidth: Double,
			shouldersWidth: Double,
		) {
			val wh = 0.5 * hipsWidth
			val ws = 0.5 * shouldersWidth
			val lCh = upperChestLen + chestLen
			setRow6(dst[0], 0.0, +0.5 * hipLen, 0.0, 0.0, -0.5 * waistLen, 0.0)
			setRow6(dst[1], 0.0, +0.5 * waistLen, 0.0, 0.0, -0.5 * lCh, 0.0)
			setRow6(dst[2], -wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
			setRow6(dst[3], +wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
			setRow6(dst[4], 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
			setRow6(dst[5], 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
			setRow6(dst[6], -ws, +0.25 * lCh, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
			setRow6(dst[7], +ws, +0.25 * lCh, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
			setRow6(
				dst[IkDefaults.EDGE_HIP_CHEST_DIRECT],
				0.0,
				min(0.40, 0.5 * (hipLen + waistLen)),
				0.0,
				0.0,
				-min(0.40, 0.5 * (waistLen + lCh)),
				0.0,
			)
		}

		private fun fillAnatColdPriors(
			dst: Array<DoubleArray>,
			upperChestLen: Double,
			chestLen: Double,
			waistLen: Double,
			hipLen: Double,
			upperLegLen: Double,
			lowerLegLen: Double,
			upperArmLen: Double,
			hipsWidth: Double,
			shouldersWidth: Double,
		) {
			val wh = 0.5 * hipsWidth
			val ws = 0.5 * shouldersWidth
			val lCh = max(0.10, upperChestLen + chestLen)
			val lWa = max(0.05, waistLen)
			val lHp = max(0.02, hipLen)
			val lTh = max(0.10, upperLegLen)
			val lSn = max(0.10, lowerLegLen)
			val lUa = max(0.10, upperArmLen)
			setRow6(dst[0], 0.0, 0.032, -0.032, 0.0, -0.062, -0.025)
			setRow6(dst[1], 0.0, 0.5 * lWa, -0.055, 0.0, -0.5 * lCh, +0.115)
			setRow6(dst[2], -0.9 * wh, -0.065, -0.105, -0.015, 0.65 * lTh, +0.040)
			setRow6(dst[3], +0.9 * wh, -0.065, -0.105, +0.015, 0.65 * lTh, +0.040)
			setRow6(dst[4], -0.015, -0.26 * lTh, +0.055, 0.0, 0.70 * lSn, -0.045)
			setRow6(dst[5], +0.015, -0.26 * lTh, +0.055, 0.0, 0.70 * lSn, -0.045)
			setRow6(dst[6], -0.9 * ws, +0.22 * lCh, +0.130, +0.055, 0.48 * lUa, -0.025)
			setRow6(dst[7], +0.9 * ws, +0.22 * lCh, +0.130, -0.055, 0.48 * lUa, -0.025)
			setRow6(
				dst[IkDefaults.EDGE_HIP_CHEST_DIRECT],
				0.0,
				min(0.40, 0.5 * (lHp + lWa)),
				-0.080,
				0.0,
				-min(0.40, 0.62 * lCh),
				+0.100,
			)
		}

		internal fun isValidSingleEdgeGeometry(
			e: Int,
			v0: Double,
			v1: Double,
			v2: Double,
			v3: Double,
			v4: Double,
			v5: Double,
		): Boolean {
			if (!v0.isFinite() ||
				!v1.isFinite() ||
				!v2.isFinite() ||
				!v3.isFinite() ||
				!v4.isFinite() ||
				!v5.isFinite()
			) {
				return false
			}
			val normP = sqrt(v0 * v0 + v1 * v1 + v2 * v2)
			val normC = sqrt(v3 * v3 + v4 * v4 + v5 * v5)
			val radP = hypot(v0, v2)
			val radC = hypot(v3, v5)
			if (normP > IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M ||
				normC > IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M
			) {
				return false
			}
			if (radP > IkHeadingConfigManager.MAX_SAVED_RADIAL_M ||
				radC > IkHeadingConfigManager.MAX_SAVED_RADIAL_M
			) {
				return false
			}
			when (e) {
				1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> if (v4 >= 0.0) return false
				2, 3 -> if (v4 <= 0.0) return false
				4, 5 -> if (v1 >= 0.0 || v4 <= 0.0) return false
				6, 7 -> if (v4 <= 0.0) return false
			}
			return true
		}
	}

	// =========================================================================
	// 2. State Fields, Snapshots & Query Accessors
	// =========================================================================

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var warmStarted: Boolean = false
		private set

	@Volatile
	var hasCleanReset: Boolean = false
		private set

	private var sessionLockedGreen: Boolean = false

	@Volatile
	private var autocalVerifiedMask: Int = 0
	private var persistedAllGreen: Boolean = false
	private var loggedPersistReject: Boolean = false

	// Low-pass common-mode CoM band [0.25, 0.90] Hz state (15 channels: aCh(3), pNeck(3), rCh(9))
	private val comChCount = 15
	private val comXNow = DoubleArray(comChCount)
	private val comXPrev = DoubleArray(comChCount)
	private val comY1 = DoubleArray(comChCount)
	private val comY2 = DoubleArray(comChCount)
	private val comY3 = DoubleArray(comChCount)
	private val comY4 = DoubleArray(comChCount)
	private val comHp1 = DoubleArray(comChCount)
	private val comHp2 = DoubleArray(comChCount)

	// CoM band-pass outputs owned by OTPE (consumed directly by Svf4FastObserver)
	val aComCh = DoubleArray(3)
	val ahCom = DoubleArray(3)
	val kComCh = DoubleArray(9)

	@Volatile
	var comValid: Boolean = false
		private set

	private var svfInitialized: Boolean = false
	private var comInitialized: Boolean = false
	private var warmupRemainingS: Double = RESET_WARMUP_S
	private var comWarmupRemainingS: Double = COM_WARMUP_S
	private var auxE8PostLockRemainingS: Double = AUX_E8_POST_LOCK_GRACE_S
	private var lastTickNs: Long = 0L
	private var elapsedS: Double = 0.0
	private var nextSolveAtS: Double = 1.0

	var tAccumS: Double = 0.0
		private set
	var nUpdates: Long = 0L
		private set

	// Per-slot warmup guard for standalone resetEdgesTouchingSlot calls + per-tick scratch masks
	private val slotWarmupRemainingS = DoubleArray(NUM_TRACKERS)
	private val slotFreshScratch = BooleanArray(NUM_TRACKERS)
	private val slotUsableScratch = BooleanArray(NUM_TRACKERS)

	// Per-edge 6x6 Gram systems, nominal/minimax/prior/solved estimates (0..7 + 8 direct HIP->CHEST)
	private val totalEdges = IkDefaults.TOTAL_EDGE_SLOTS
	private val gram = Array(totalEdges) { DoubleArray(36) }
	private val rhs = Array(totalEdges) { DoubleArray(6) }
	private val uNominal = Array(totalEdges) { DoubleArray(6) }
	private val uMinimax = Array(totalEdges) { DoubleArray(6) }
	private val uPrior = Array(totalEdges) { DoubleArray(6) }
	private val uOnlineHat = Array(totalEdges) { DoubleArray(6) }
	private val uHat = Array(totalEdges) { DoubleArray(6) }
	private var lastUseAnatColdPriors: Boolean = true
	private val edgeLambda = DoubleArray(totalEdges) { COLD_LAMBDA }
	private val edgeGreen = BooleanArray(totalEdges)
	private val edgeOnlineMinEig = DoubleArray(totalEdges)
	private val edgeMinEig = DoubleArray(totalEdges)
	private val edgeStabCm = DoubleArray(totalEdges) { 999.0 }

	// Background Reference Estimator strap fusion cache & scratch (raw unmounted r_adj frame)
	@Volatile
	var currentMountEpoch: Int = 0
		private set
	private var lastAppliedBgSeq: Long = -1L
	private var minAllowedBgSeq: Long = 0L
	private var bgHasCachedRes: Boolean = false
	private var bgCachedMountEpoch: Int = -1
	private val bgLastUBg = Array(totalEdges) { DoubleArray(6) }
	private val bgLastGBg = Array(totalEdges) { DoubleArray(36) }
	private val bgLastRhsBg = Array(totalEdges) { DoubleArray(6) }
	private val bgLastHasRhs = BooleanArray(totalEdges)
	private val bgLastMinEig = DoubleArray(totalEdges)
	private val bgLastSlipClean = BooleanArray(totalEdges)
	private val bgLastPrevU = Array(totalEdges) { DoubleArray(6) }
	private val bgHasPrevU = BooleanArray(totalEdges)
	private val bgFuseMat6 = DoubleArray(36)
	private val bgFuseL6 = DoubleArray(36)
	private val bgFuseRhs6 = DoubleArray(6)
	private val bgFuseSol6 = DoubleArray(6)
	private val bgUClamped = DoubleArray(6)

	// Wave 4B M4a: 2-window disjoint pure-window strap re-anchor state (E0..E5 only)
	@Volatile
	private var onlineStrapVersion: Long = 1L
	private var lastProcessedM4aSeq: Long = -1L
	private val m4aHasPending = BooleanArray(M4A_EDGE_COUNT)
	private val m4aPendingT1Sec = DoubleArray(M4A_EDGE_COUNT)
	private val m4aPendingDv = Array(M4A_EDGE_COUNT) { DoubleArray(6) }

	@Volatile
	private var pendingBgPriorReanchorMask: Int = 0

	@Volatile
	var m4aReanchorCount: Int = 0
		private set

	// EB_VER verification & post-GREEN 2-bout yaw-aligned slip monitor state
	private val edgeVerifying = BooleanArray(totalEdges)
	private val edgeVerifiedLock = BooleanArray(totalEdges)
	private val edgeWarmTrusted = BooleanArray(totalEdges)
	private val edgeKeptInLastMerge = BooleanArray(totalEdges)
	private val verSumY2 = DoubleArray(totalEdges)
	private val verExcS = DoubleArray(totalEdges)
	private val verNextEigCheckS = DoubleArray(totalEdges)
	private val lastVerifyRelRms = DoubleArray(totalEdges) { Double.NaN }
	private val lastVerifyDuM = DoubleArray(totalEdges) { Double.NaN }
	private val lastVerifyMinEig = DoubleArray(totalEdges) { Double.NaN }

	private val slipSumY2 = DoubleArray(totalEdges)
	private val slipExcS = DoubleArray(totalEdges)
	private val slipBadBouts = IntArray(totalEdges)
	private val slipLastBoutClockS = DoubleArray(totalEdges) { -1e9 }
	private val edgeSuspectedSlip = BooleanArray(totalEdges)

	private val boutPpp = Array(totalEdges) { DoubleArray(16) }
	private val boutPcc = Array(totalEdges) { DoubleArray(16) }
	private val boutBy = Array(totalEdges) { DoubleArray(16) }
	private val boutBxz = Array(totalEdges) { DoubleArray(16) }
	private val boutBjxz = Array(totalEdges) { DoubleArray(16) }

	// Coherence-gated rolling 2D parent-child yaw alignment active during re-learn
	private val coldYawAlignActive = BooleanArray(totalEdges)
	private val edgeEmaAc = DoubleArray(totalEdges)
	private val edgeEmaAs = DoubleArray(totalEdges)
	private val edgeEmaEpp = DoubleArray(totalEdges)
	private val edgeEmaEcc = DoubleArray(totalEdges)
	private val edgeCos = DoubleArray(totalEdges) { 1.0 }
	private val edgeSin = DoubleArray(totalEdges) { 0.0 }

	@Volatile
	var hasWaist: Boolean = true
		private set

	@Volatile
	var hasLeftArm: Boolean = true
		private set

	@Volatile
	var hasRightArm: Boolean = true
		private set

	// CHEST->HEAD 3x3 Gram for room anchor (independent VA_Decouple lifecycle; unpersisted)
	private val gramCh = DoubleArray(9)
	private val rhsCh = DoubleArray(3)
	private val uChPrior = doubleArrayOf(0.0, 0.18, 0.0)
	val uChHat = doubleArrayOf(0.0, 0.18, 0.0)
	private var uChLocked: Boolean = false
	private var uChAnchorIsMeasured: Boolean = false
	private var uChGramDirty: Boolean = false
	private var uChMinEig: Double = 0.0
	private var uChStabCm: Double = 999.0
	private var uChLastHeadShiftM: Double = Double.NaN
	private var uChLastNeckLengthM: Double = Double.NaN
	private val uChHistTime = DoubleArray(HIST_CAP) { -1e9 }
	private val uChHistU = DoubleArray(HIST_CAP * 3)
	private var uChHistWrite: Int = 0
	private var uChHistCount: Int = 0
	private val uChEigs3 = DoubleArray(3)
	private val uChWorkA9 = DoubleArray(9)
	private val uChPrevQ4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var uChOmegaState: Int = 0 // 0=unseeded, 1=prevQ seeded, 2=EMA active
	private var uChOmegaEmaDegS: Double = 0.0

	// Leaf snapshot lock (O(1) arraycopy only; zero capturing of mutable vars -> 0 Ref$ boxes)
	private val headingSnapshotLock = Any()
	private val headingEdgesSnap = Array(totalEdges) { DoubleArray(6) }
	private val uChSnap = doubleArrayOf(0.0, 0.18, 0.0)
	private val snapshotEdgeMinEigIfNotSlip = DoubleArray(totalEdges)

	// Per-slot last observed right-side mount rotation R_right (x, y, z, w) for uHat transport
	private val lastMountRotFixQ4 = DoubleArray(NUM_TRACKERS * 4).apply {
		for (k in 0 until NUM_TRACKERS) this[k * 4 + 3] = 1.0
	}
	private val hasLastMountRotFix = BooleanArray(NUM_TRACKERS)
	private val mountDeltaMat9 = DoubleArray(NUM_TRACKERS * 9)
	private val mountDeltaDeg = DoubleArray(NUM_TRACKERS)
	private val mountDeltaValid = BooleanArray(NUM_TRACKERS)
	private val rightMountTmpQ4 = DoubleArray(4)

	// 1 Hz stability ring buffer (16 snapshots x 9*6 doubles)
	private val histTime = DoubleArray(HIST_CAP) { -1e9 }
	private val histU = Array(HIST_CAP) { DoubleArray(totalEdges * 6) }
	private var histWrite = 0
	private var histCount = 0

	// Zero-alloc per-tick & 1 Hz solve scratch
	private val aEdge = DoubleArray(18)
	private val yEdge = DoubleArray(3)
	private val solveMat6Flat = DoubleArray(36)
	private val solveL6Flat = DoubleArray(36)
	private val solveX6 = DoubleArray(6)
	private val solveRhs6 = DoubleArray(6)
	private val solveMat3Flat = DoubleArray(9)
	private val solveL3Flat = DoubleArray(9)
	private val solveX3 = DoubleArray(3)
	private val solveRhs3 = DoubleArray(3)
	private val quietDt = DoubleArray(NUM_TRACKERS)
	private val quietKtk = Array(NUM_TRACKERS) { DoubleArray(9) }
	private val edgeWeightedDt = DoubleArray(totalEdges)
	private val bclsSigK = Array(NUM_TRACKERS) { DoubleArray(9) }
	private val bclsBias6 = DoubleArray(36)
	private val bclsDiff6Flat = DoubleArray(36)
	private val bclsWorkA36 = DoubleArray(36)
	private val bclsV36 = DoubleArray(36)
	private val bclsEigs6 = DoubleArray(6)
	private val bclsG6 = DoubleArray(36)
	private val bclsEigTmp = DoubleArray(6)
	private val bclsEvalAsc = DoubleArray(6)
	private val bclsRawDiag = DoubleArray(6)
	private val boutXp = DoubleArray(12)
	private val boutXc = DoubleArray(12)
	private val boutG6 = DoubleArray(36)
	private val boutB6 = DoubleArray(6)
	private val boutU6 = DoubleArray(6)
	private var boutLastRelRms = 0.0
	private var boutLastDuM = 0.0
	private var boutLastMinEig = 0.0
	private var boutLastCos = 1.0
	private var boutLastSin = 0.0

	// Bone lengths for anatomical bounds & Cauchy-4 edge scale
	private var boneHipLen: Double = 0.04
	private var boneLCh: Double = 0.40
	private var boneWaistLen: Double = 0.18
	private var boneUpperLegLen: Double = 0.42
	private var boneLowerLegLen: Double = 0.50
	private var boneUpperArmLen: Double = 0.30
	private val edgeCharLen = doubleArrayOf(
		0.5 * (0.04 + 0.18),
		0.5 * (0.18 + 0.40),
		0.42,
		0.42,
		0.5 * (0.42 + 0.50),
		0.5 * (0.42 + 0.50),
		0.30,
		0.30,
		0.5 * (0.04 + 0.18 + 0.40),
	)

	@Volatile
	var lastSnapshot: StrapSnapshot = buildSnapshot()
		private set

	init {
		setNominalPriors(
			upperChestLen = 0.16,
			chestLen = 0.16,
			waistLen = 0.20,
			hipLen = 0.04,
			upperLegLen = 0.42,
			lowerLegLen = 0.50,
			upperArmLen = 0.26,
			hipsWidth = 0.26,
			shouldersWidth = 0.35,
		)
	}

	internal fun refreshSnapshot(): StrapSnapshot {
		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
	}

	fun setPersistCallback(cb: ((Map<String, List<Double>>) -> Unit)?) {
		onAllGreenPersist = cb
	}

	fun copyEdgeU(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
	}

	@Volatile
	var headingRevision: Long = 0L
		private set

	private fun measuredStrength(e: Int): Double {
		// During verification only the new, yaw-aligned bout can contribute.
		val strength = if (edgeVerifying[e]) lastVerifyMinEig[e] else edgeMinEig[e]
		return if (!isEdgeSolved(e) || edgeSuspectedSlip[e] || !strength.isFinite() || strength <= 0.0) 0.0 else strength
	}

	private fun publishHeadingSnapshot() {
		synchronized(headingSnapshotLock) {
			for (e in 0 until totalEdges) {
				if (e in 6..7) continue
				System.arraycopy(uHat[e], 0, headingEdgesSnap[e], 0, 6)
				snapshotEdgeMinEigIfNotSlip[e] = measuredStrength(e)
			}
			System.arraycopy(uChHat, 0, uChSnap, 0, 3)
			headingRevision++
		}
	}

	/** The worker receives one complete geometry and confidence revision, including the direct E8 chord. */
	fun copyHeadingSnapshot(
		dstEdges6: Array<DoubleArray>,
		dstUCh3: DoubleArray,
		dstMinEig9: DoubleArray,
	): Long = synchronized(headingSnapshotLock) {
		for (e in 0 until totalEdges) {
			if (e in 6..7) continue
			System.arraycopy(headingEdgesSnap[e], 0, dstEdges6[e], 0, 6)
		}
		System.arraycopy(uChSnap, 0, dstUCh3, 0, 3)
		System.arraycopy(snapshotEdgeMinEigIfNotSlip, 0, dstMinEig9, 0, totalEdges)
		headingRevision
	}

	fun copyEdgePrior(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uPrior[edgeIndex], 0, dst6, 0, 6)
	}

	fun isEdgeGreen(edgeIndex: Int): Boolean = edgeGreen[edgeIndex]

	fun isEdgeWarmTrusted(edgeIndex: Int): Boolean = edgeWarmTrusted[edgeIndex]

	internal fun isEdgeKeptInLastMerge(edgeIndex: Int): Boolean = edgeKeptInLastMerge[edgeIndex]

	fun isEdgeVerifying(edgeIndex: Int): Boolean = edgeVerifying[edgeIndex]

	fun getLastVerifyRelRms(edgeIndex: Int): Double = lastVerifyRelRms[edgeIndex]

	fun getLastVerifyDuM(edgeIndex: Int): Double = lastVerifyDuM[edgeIndex]

	fun getLastVerifyMinEig(edgeIndex: Int): Double = lastVerifyMinEig[edgeIndex]

	fun isEdgeSuspectedSlip(edgeIndex: Int): Boolean = edgeSuspectedSlip[edgeIndex]

	fun getEdgeMinEig(edgeIndex: Int): Double = edgeMinEig[edgeIndex]

	fun getEdgeOnlineMinEig(edgeIndex: Int): Double = edgeOnlineMinEig[edgeIndex]

	fun isUChLocked(): Boolean = uChLocked

	fun getUChMinEig(): Double = uChMinEig

	fun getUChStabCm(): Double = uChStabCm

	private fun uChNominalY(): Double = max(0.14, boneLCh * 0.45)

	private fun isUChAtNominal(nomY: Double): Boolean = abs(uChHat[0]) <= 1e-6 &&
		abs(uChHat[1] - nomY) <= 1e-6 &&
		abs(uChHat[2]) <= 1e-6

	private fun uChHasMeasuredState(nomY: Double = uChNominalY()): Boolean = uChLocked ||
		uChAnchorIsMeasured ||
		uChMinEig > 0.0 ||
		!isUChAtNominal(nomY)

	private fun isValidUChVec(v: DoubleArray): Boolean {
		if (v.size < 3) return false
		val x = v[0]
		val y = v[1]
		val z = v[2]
		if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return false
		val n = sqrt(x * x + y * y + z * z)
		return n.isFinite() && n <= MAX_LEVER_M && y >= UCH_MIN_Y_M
	}

	private fun clearUChOmegaState() {
		uChOmegaState = 0
		uChOmegaEmaDegS = 0.0
	}

	private fun clearUChAccumAndStability() {
		gramCh.fill(0.0)
		rhsCh.fill(0.0)
		uChHistCount = 0
		uChHistWrite = 0
		uChMinEig = 0.0
		uChStabCm = 999.0
		uChGramDirty = false
		clearUChOmegaState()
	}

	private fun resetUChCold() {
		clearUChAccumAndStability()
		uChLocked = false
		uChAnchorIsMeasured = false
		uChPrior[0] = 0.0
		uChPrior[1] = uChNominalY()
		uChPrior[2] = 0.0
		System.arraycopy(uChPrior, 0, uChHat, 0, 3)
	}

	private fun reopenUChKeepingValidAnchor(oldNomY: Double = uChNominalY()) {
		val hadMeasured = uChHasMeasuredState(oldNomY)
		clearUChAccumAndStability()
		uChLocked = false
		if (nextSolveAtS < elapsedS) {
			nextSolveAtS = elapsedS + 1.0
		}
		if (hadMeasured && isValidUChVec(uChHat)) {
			System.arraycopy(uChHat, 0, uChPrior, 0, 3)
			uChAnchorIsMeasured = true
		} else {
			uChAnchorIsMeasured = false
			uChPrior[0] = 0.0
			uChPrior[1] = uChNominalY()
			uChPrior[2] = 0.0
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
	}

	private fun checkHeadNeckPivotShift(headShiftM: Double, neckLengthM: Double): Boolean {
		if (!headShiftM.isFinite() || !neckLengthM.isFinite()) return false
		if (!uChLastHeadShiftM.isFinite() || !uChLastNeckLengthM.isFinite()) {
			uChLastHeadShiftM = headShiftM
			uChLastNeckLengthM = neckLengthM
			return false
		}
		if (abs(headShiftM - uChLastHeadShiftM) > UCH_PIVOT_SHIFT_THRESH_M ||
			abs(neckLengthM - uChLastNeckLengthM) > UCH_PIVOT_SHIFT_THRESH_M
		) {
			uChLastHeadShiftM = headShiftM
			uChLastNeckLengthM = neckLengthM
			reopenUChKeepingValidAnchor()
			return true
		}
		return false
	}

	fun copyOnlineGreenMinEig9(dst9: DoubleArray) {
		val n = min(dst9.size, totalEdges)
		for (e in 0 until n) {
			dst9[e] = if (edgeGreen[e]) measuredStrength(e) else 0.0
		}
	}

	fun getAutoCalVerifiedMask(): Int = autocalVerifiedMask

	fun copyLastMountRotQ4(dst36: DoubleArray) {
		val n = min(dst36.size, lastMountRotFixQ4.size)
		System.arraycopy(lastMountRotFixQ4, 0, dst36, 0, n)
	}

	fun copyHasMountFlags(dst9: BooleanArray) {
		val n = min(dst9.size, hasLastMountRotFix.size)
		System.arraycopy(hasLastMountRotFix, 0, dst9, 0, n)
	}

	fun isEdgeActive(e: Int): Boolean = IkDefaults.isEdgeActiveForTopology(
		e = e,
		hasWaist = hasWaist,
		hasLeftArm = hasLeftArm,
		hasRightArm = hasRightArm,
		includeLoopChord = false,
	)

	/**
	 * Kinematic edges solved by online accel Grams: torso+leg active edges (`E0..E5` in 7T/9T,
	 * `E2..E5+E8` in 6T) plus the auxiliary `E8` loop chord. Upper-arm edges `E6/E7` are excluded.
	 */
	fun isEdgeSolved(e: Int): Boolean = when (e) {
		IkDefaults.EDGE_HIP_CHEST_DIRECT -> true
		6, 7 -> false
		else -> isEdgeActive(e)
	}

	private fun isActiveSolvedEdge(e: Int): Boolean = isEdgeActive(e) && isEdgeSolved(e)

	fun setActiveTopology(waist: Boolean, leftArm: Boolean, rightArm: Boolean) {
		hasWaist = waist
		hasLeftArm = leftArm
		hasRightArm = rightArm
		lastSnapshot = buildSnapshot()
	}

	fun activeEdgeCount(): Int {
		var c = 0
		for (e in 0 until totalEdges) if (isEdgeActive(e)) c++
		return c
	}

	fun nGreenEdges(): Int {
		var c = 0
		for (e in 0 until totalEdges) if (isEdgeActive(e) && edgeGreen[e]) c++
		return c
	}

	fun anyActiveEdgeVerifying(): Boolean {
		for (e in 0 until totalEdges) {
			if (isActiveSolvedEdge(e) && edgeVerifying[e]) return true
		}
		return false
	}

	/** True iff every active solved torso+leg edge (`E0..E5` in 7T/9T, `E2..E5+E8` in 6T) is GREEN. */
	fun isAllGreen(): Boolean {
		var any = false
		for (e in 0 until totalEdges) {
			if (isActiveSolvedEdge(e)) {
				any = true
				if (!edgeGreen[e]) return false
			}
		}
		return any
	}

	/** True iff every active torso+leg edge is GREEN and not pending `EB_VER` verification. */
	fun isTorsoLegAllGreen(): Boolean {
		var any = false
		for (e in 0 until totalEdges) {
			if (isActiveSolvedEdge(e)) {
				any = true
				if (!edgeGreen[e] || edgeVerifying[e]) return false
			}
		}
		return any
	}

	fun isLockedGreen(): Boolean = sessionLockedGreen && isAllGreen() && !anyActiveEdgeVerifying()

	fun getOnlineStrapVersion(): Long = onlineStrapVersion

	/**
	 * Copies frozen `uOnlineHat` (`totalEdges * 6` doubles) into [dst54] and returns the bitmask of
	 * locked solved edges (`0 B/tick`).
	 */
	fun copyOnlineStrapSnapshot(dst54: DoubleArray): Int {
		val allLockedNow = isLockedGreen()
		var lockedMask = 0
		val n = min(totalEdges, dst54.size / 6)
		for (e in 0 until n) {
			System.arraycopy(uOnlineHat[e], 0, dst54, e * 6, 6)
			if (isEdgeSolved(e) &&
				edgeGreen[e] &&
				!edgeVerifying[e] &&
				!edgeSuspectedSlip[e] &&
				(edgeVerifiedLock[e] || (allLockedNow && edgeOnlineMinEig[e] >= greenMinEigThresh(e)))
			) {
				lockedMask = lockedMask or (1 shl e)
			}
		}
		return lockedMask
	}

	/** Returns the bitmask of measured upper-arm strap edges (`1 shl 6` = L_UA `E6`, `1 shl 7` = R_UA `E7`). */
	fun getArmStrapMeasuredMask(): Int = (if (edgeWarmTrusted[6]) (1 shl 6) else 0) or
		(if (edgeWarmTrusted[7]) (1 shl 7) else 0)

	/** Returns and clears the bitmask of edges (`E0..E5`) re-anchored by M4a since the last consumption. */
	fun consumePendingBgPriorReanchorMask(): Int {
		val m = pendingBgPriorReanchorMask
		pendingBgPriorReanchorMask = 0
		return m
	}

	/**
	 * Seeds converged locked-GREEN strap state for reference-seeded Equalize replay (`RefSeededReplayRunner`),
	 * replacing fragile reflection across private fields.
	 */
	fun seedConvergedStrapsForReplay(
		uHat9x6: Array<DoubleArray>,
		uMinEig9: DoubleArray,
		uChVec3: DoubleArray,
	) {
		clearBackgroundState()
		for (e in 0 until totalEdges) {
			clearEdgeTransient(e)
			if (!isEdgeSolved(e) && !isEdgeActive(e)) continue
			if (e >= uHat9x6.size || uHat9x6[e].size < 6) continue
			setEdgeVectors(e, uHat9x6[e])
			val rawEig = if (e < uMinEig9.size && uMinEig9[e].isFinite()) uMinEig9[e] else 45.0
			val eig = rawEig.coerceIn(45.0, 200.0)
			edgeLambda[e] = WARM_LAMBDA
			edgeMinEig[e] = eig
			edgeOnlineMinEig[e] = eig
			edgeStabCm[e] = 0.0
			edgeGreen[e] = true
			edgeVerifiedLock[e] = true
			edgeWarmTrusted[e] = true
			edgeVerifying[e] = false
			edgeSuspectedSlip[e] = false
		}
		clearUChAccumAndStability()
		if (uChVec3.size >= 3 && uChVec3[0].isFinite() && uChVec3[1].isFinite() && uChVec3[2].isFinite()) {
			System.arraycopy(uChVec3, 0, uChPrior, 0, 3)
			System.arraycopy(uChVec3, 0, uChHat, 0, 3)
			uChLocked = true
			uChAnchorIsMeasured = true
			uChMinEig = UCH_SIGMA_MIN_THRESH
			uChStabCm = 0.0
		} else {
			resetUChCold()
		}
		sessionLockedGreen = true
		persistedAllGreen = true
		warmStarted = true
		hasCleanReset = true
		autocalVerifiedMask = 0
		onlineStrapVersion++
		publishHeadingSnapshot()
		refreshSnapshot()
	}

	private fun buildSnapshot(): StrapSnapshot {
		val list = ArrayList<EdgeStatusSnapshot>(totalEdges)
		val slipList = ArrayList<String>(2)
		var ng = 0
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeActive(e)) continue
			if (edgeGreen[e]) ng++
			if (edgeSuspectedSlip[e]) slipList.add(ed.name)
			list.add(
				EdgeStatusSnapshot(
					name = ed.name,
					green = edgeGreen[e],
					minEig = edgeMinEig[e],
					stabCm = edgeStabCm[e],
					up = doubleArrayOf(uHat[e][0], uHat[e][1], uHat[e][2]),
					uc = doubleArrayOf(uHat[e][3], uHat[e][4], uHat[e][5]),
				),
			)
		}
		return StrapSnapshot(
			enabled = enabled,
			warmStarted = warmStarted,
			waitingForReset = !hasCleanReset,
			allGreen = isAllGreen(),
			nGreen = ng,
			tAccumS = tAccumS,
			warmupRemainingS = warmupRemainingS,
			edges = list,
			suspectedSlipEdges = slipList,
		)
	}

	// =========================================================================
	// 3. Priors, Single Unified Warm-Start Merge & Persistence
	// =========================================================================

	@JvmOverloads
	fun setNominalPriorsFromSkeleton(skeleton: HumanSkeleton, useAnatomicalColdPriors: Boolean = true) {
		val hpm = skeleton.humanPoseManager
		val hasPelvis = (skeleton.hipTracker != null || skeleton.waistTracker != null)
		val hasChest = (skeleton.chestTracker != null || skeleton.upperChestTracker != null)
		val hasLegs = (
			skeleton.leftUpperLegTracker != null &&
				skeleton.rightUpperLegTracker != null &&
				skeleton.leftLowerLegTracker != null &&
				skeleton.rightLowerLegTracker != null
			)
		if (hasPelvis && hasChest && hasLegs) {
			hasWaist = skeleton.hipTracker != null && skeleton.waistTracker != null
			hasLeftArm = (skeleton.leftUpperArmTracker != null)
			hasRightArm = (skeleton.rightUpperArmTracker != null)
		}
		setNominalPriors(
			upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble(),
			chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble(),
			waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble(),
			hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble(),
			upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble(),
			lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble(),
			upperArmLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble(),
			hipsWidth = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble(),
			shouldersWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble(),
			useAnatomicalColdPriors = useAnatomicalColdPriors,
		)
		val hs = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val nl = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		if (checkHeadNeckPivotShift(hs, nl)) {
			publishHeadingSnapshot()
		}
	}

	@JvmOverloads
	fun setNominalPriors(
		upperChestLen: Double,
		chestLen: Double,
		waistLen: Double,
		hipLen: Double,
		upperLegLen: Double,
		lowerLegLen: Double,
		upperArmLen: Double,
		hipsWidth: Double,
		shouldersWidth: Double,
		useAnatomicalColdPriors: Boolean = false,
	) {
		val oldUChNomY = uChNominalY()
		boneHipLen = max(0.02, hipLen)
		boneWaistLen = max(0.05, waistLen)
		boneUpperLegLen = max(0.10, upperLegLen)
		boneLowerLegLen = max(0.10, lowerLegLen)
		boneUpperArmLen = max(0.10, upperArmLen)
		val lCh = upperChestLen + chestLen
		boneLCh = max(0.10, lCh)
		edgeCharLen[0] = 0.5 * (boneHipLen + boneWaistLen)
		edgeCharLen[1] = 0.5 * (boneWaistLen + boneLCh)
		edgeCharLen[2] = boneUpperLegLen
		edgeCharLen[3] = boneUpperLegLen
		edgeCharLen[4] = 0.5 * (boneUpperLegLen + boneLowerLegLen)
		edgeCharLen[5] = 0.5 * (boneUpperLegLen + boneLowerLegLen)
		edgeCharLen[6] = boneUpperArmLen
		edgeCharLen[7] = boneUpperArmLen
		edgeCharLen[IkDefaults.EDGE_HIP_CHEST_DIRECT] = 0.5 * (boneHipLen + boneWaistLen + boneLCh)
		lastUseAnatColdPriors = useAnatomicalColdPriors
		fillNominal50Priors(uMinimax, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen, upperArmLen, hipsWidth, shouldersWidth)
		if (useAnatomicalColdPriors) {
			fillAnatColdPriors(uNominal, upperChestLen, chestLen, waistLen, hipLen, upperLegLen, lowerLegLen, upperArmLen, hipsWidth, shouldersWidth)
		} else {
			for (e in 0 until totalEdges) {
				System.arraycopy(uMinimax[e], 0, uNominal[e], 0, 6)
			}
		}
		var updatedAny = false
		for (e in 0 until totalEdges) {
			if (!warmStarted && !edgeGreen[e] && !edgeVerifying[e] && !edgeVerifiedLock[e]) {
				setEdgeVectors(e, uNominal[e])
				updatedAny = true
			}
		}
		if (!uChHasMeasuredState(oldUChNomY)) {
			uChPrior[0] = 0.0
			uChPrior[1] = uChNominalY()
			uChPrior[2] = 0.0
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
		publishHeadingSnapshot()
		if (updatedAny) {
			onlineStrapVersion++
			lastSnapshot = buildSnapshot()
		}
	}

	private fun isEdgeWithinNominalDev(
		e: Int,
		v0: Double,
		v1: Double,
		v2: Double,
		v3: Double,
		v4: Double,
		v5: Double,
	): Boolean {
		val nom = uNominal[e]
		val dradP = hypot(v0 - nom[0], v2 - nom[2])
		val dradC = hypot(v3 - nom[3], v5 - nom[5])
		val daxP = abs(v1 - nom[1])
		val daxC = abs(v4 - nom[4])
		val maxRadP = if (e == 6 || e == 7) IkHeadingConfigManager.MAX_SAVED_RADIAL_M else 0.16
		val maxRadC = if (e == 1 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) 0.24 else 0.16
		val maxAxP: Double
		val maxAxC: Double
		when (e) {
			4, 5 -> {
				maxAxP = max(0.24, 0.65 * boneUpperLegLen)
				maxAxC = max(0.24, 0.65 * boneLowerLegLen)
			}

			2, 3 -> {
				maxAxP = 0.24
				maxAxC = max(0.24, 0.65 * boneUpperLegLen)
			}

			6, 7 -> {
				maxAxP = max(0.24, 0.65 * boneLCh)
				maxAxC = max(0.24, 0.65 * boneUpperArmLen)
			}

			1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
				maxAxP = 0.24
				maxAxC = max(0.26, 0.65 * boneLCh)
			}

			else -> {
				maxAxP = 0.24
				maxAxC = 0.24
			}
		}
		return dradP <= maxRadP && dradC <= maxRadC && daxP <= maxAxP && daxC <= maxAxC
	}

	private fun isValidCandidate6(e: Int, v: DoubleArray?): Boolean = v != null &&
		v.size == 6 &&
		isValidSingleEdgeGeometry(e, v[0], v[1], v[2], v[3], v[4], v[5]) &&
		isEdgeWithinNominalDev(e, v[0], v[1], v[2], v[3], v[4], v[5])

	private fun clearVerifyFields(e: Int) {
		verSumY2[e] = 0.0
		verExcS[e] = 0.0
		verNextEigCheckS[e] = 0.0
		lastVerifyRelRms[e] = Double.NaN
		lastVerifyDuM[e] = Double.NaN
		lastVerifyMinEig[e] = Double.NaN
	}

	private fun clearEdgeGram(e: Int) {
		gram[e].fill(0.0)
		rhs[e].fill(0.0)
		edgeWeightedDt[e] = 0.0
	}

	private fun clearEdgeTransient(e: Int) {
		clearEdgeGram(e)
		clearVerifyFields(e)
		resetSlipStateForEdge(e)
		resetEdgeYawAlign(e)
	}

	private fun setEdgeVectors(e: Int, src6: DoubleArray) {
		if (uPrior[e] !== src6) System.arraycopy(src6, 0, uPrior[e], 0, 6)
		if (uOnlineHat[e] !== src6) System.arraycopy(src6, 0, uOnlineHat[e], 0, 6)
		if (uHat[e] !== src6) System.arraycopy(src6, 0, uHat[e], 0, 6)
	}

	private fun resetEdgeCold(e: Int) {
		clearEdgeTransient(e)
		edgeLambda[e] = COLD_LAMBDA
		edgeGreen[e] = false
		edgeVerifying[e] = false
		edgeVerifiedLock[e] = false
		edgeWarmTrusted[e] = false
		edgeKeptInLastMerge[e] = false
		edgeOnlineMinEig[e] = 0.0
		edgeMinEig[e] = 0.0
		edgeStabCm[e] = 999.0
		clearBgCacheForEdge(e)
		clearM4aStateForEdge(e)
		setEdgeVectors(e, uNominal[e])
	}

	private fun applyTrustedEdgeInMerge(e: Int, t6: DoubleArray, lockVerified: Boolean) {
		edgeKeptInLastMerge[e] = true
		setEdgeVectors(e, t6)
		clearEdgeTransient(e)
		edgeLambda[e] = WARM_LAMBDA
		edgeStabCm[e] = 0.0
		val meVal = max(edgeOnlineMinEig[e], greenMinEigThresh(e))
		edgeOnlineMinEig[e] = meVal
		edgeMinEig[e] = meVal
		edgeWarmTrusted[e] = true
		edgeGreen[e] = true
		val lockNow = lockVerified || !isEdgeSolved(e)
		edgeVerifying[e] = !lockNow
		edgeVerifiedLock[e] = lockNow
	}

	private fun tryTransportTrustedEdge(
		e: Int,
		ps: Int,
		cs: Int,
		hasSkeleton: Boolean,
		out6: DoubleArray,
	): Boolean {
		val dp = if (hasSkeleton && mountDeltaValid[ps]) mountDeltaDeg[ps] else 0.0
		val dc = if (hasSkeleton && mountDeltaValid[cs]) mountDeltaDeg[cs] else 0.0
		val maxD = max(dp, dc)
		if (maxD <= MOUNT_ROT_APPLY_MIN_DEG) {
			System.arraycopy(uHat[e], 0, out6, 0, 6)
			return isValidSingleEdgeGeometry(e, out6[0], out6[1], out6[2], out6[3], out6[4], out6[5])
		}
		if (maxD <= MOUNT_ROT_INVALIDATE_DEG) {
			System.arraycopy(uHat[e], 0, out6, 0, 6)
			if (dp > MOUNT_ROT_APPLY_MIN_DEG) IkMath.rotateVec3InPlace(mountDeltaMat9, ps * 9, out6, 0)
			if (dc > MOUNT_ROT_APPLY_MIN_DEG) IkMath.rotateVec3InPlace(mountDeltaMat9, cs * 9, out6, 3)
			return isValidSingleEdgeGeometry(e, out6[0], out6[1], out6[2], out6[3], out6[4], out6[5]) &&
				isEdgeWithinNominalDev(e, out6[0], out6[1], out6[2], out6[3], out6[4], out6[5])
		}
		return false
	}

	/**
	 * Single unified per-edge guarded warm-start loader & Wave 3 Auto-Mount merger.
	 *
	 * - When `strapGamma == null && verifiedMask == 0 && shiftedMask == 0`: validates and loads each
	 *   edge independently from [savedOffsets] against geometry + nominal-deviation bounds, falling
	 *   invalid/missing edges back to `uNominal` at `COLD_LAMBDA`.
	 * - Otherwise: rejects [shiftedMask] edges cold, locks [verifiedMask] edges GREEN into
	 *   `autocalVerifiedMask`, keeps trusted edges with `strapGamma[e] < 0.65` (transported by
	 *   `R_new^-1 * R_old`), and falls remaining edges back to validated [savedOffsets] or `uNominal`.
	 */
	@JvmOverloads
	fun mergeWarmStartPerEdgeGuarded(
		savedOffsets: Map<String, DoubleArray>?,
		strapGamma: DoubleArray? = null,
		skeleton: HumanSkeleton? = null,
		allowKeepMask: BooleanArray? = null,
		verifiedMask: Int = 0,
		shiftedMask: Int = 0,
		measuredArmMask: Int = 0,
	): Int {
		val mergeMode = (strapGamma != null || verifiedMask != 0 || shiftedMask != 0)
		edgeKeptInLastMerge.fill(false)
		if (mergeMode && skeleton != null) {
			computeMountRotFixDeltas(skeleton)
		} else {
			mountDeltaDeg.fill(0.0)
			mountDeltaValid.fill(false)
		}

		val t6 = DoubleArray(6)
		var loadedCount = 0
		var anyKept = false
		var latchedVmask = 0

		for (ed in ALL_EDGES) {
			val e = ed.index
			val ps = ed.parent
			val cs = ed.child
			if (mergeMode) {
				val wasTrusted = edgeGreen[e] || edgeWarmTrusted[e]
				val canKeep = if (allowKeepMask != null && e < allowKeepMask.size) allowKeepMask[e] else true
				val gamE = if (strapGamma != null && e < strapGamma.size && strapGamma[e].isFinite()) strapGamma[e] else 0.0
				val isVer = (verifiedMask and (1 shl e)) != 0
				val isShf = ((shiftedMask and (1 shl e)) != 0) && !isVer

				if (isShf) {
					resetEdgeCold(e)
					continue
				}
				if (isVer) {
					val vCand = savedOffsets?.get(ed.name)
					val okVer = if (isValidCandidate6(e, vCand)) {
						System.arraycopy(vCand!!, 0, t6, 0, 6)
						true
					} else {
						wasTrusted && canKeep && tryTransportTrustedEdge(e, ps, cs, skeleton != null, t6)
					}
					if (okVer) {
						anyKept = true
						loadedCount++
						latchedVmask = latchedVmask or (1 shl e)
						applyTrustedEdgeInMerge(e, t6, lockVerified = true)
						continue
					}
				}
				if (wasTrusted &&
					canKeep &&
					gamE < STRAP_GAMMA_OVERWRITE_THRESH &&
					tryTransportTrustedEdge(e, ps, cs, skeleton != null, t6)
				) {
					anyKept = true
					loadedCount++
					applyTrustedEdgeInMerge(e, t6, lockVerified = false)
					continue
				}
			}

			val vals = savedOffsets?.get(ed.name)
			val useV = isValidCandidate6(e, vals)
			setEdgeVectors(e, if (useV) vals!! else uNominal[e])
			edgeLambda[e] = if (useV) WARM_LAMBDA else COLD_LAMBDA
			val armMeasured = (measuredArmMask and (1 shl e)) != 0 ||
				(strapGamma != null && e < strapGamma.size && strapGamma[e] >= STRAP_GAMMA_OVERWRITE_THRESH)
			edgeWarmTrusted[e] = useV && (e !in 6..7 || armMeasured)
			if (useV) loadedCount++
			edgeMinEig[e] = 0.0
			edgeOnlineMinEig[e] = 0.0
			clearEdgeTransient(e)
			edgeGreen[e] = false
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
		}

		autocalVerifiedMask = latchedVmask
		sessionLockedGreen = (latchedVmask != 0) && allActiveSolvedVerifiedLocked()

		if (mergeMode) {
			val chestCanKeep = allowKeepMask == null ||
				(
					(1 < allowKeepMask.size && allowKeepMask[1]) ||
						(IkDefaults.EDGE_HIP_CHEST_DIRECT < allowKeepMask.size && allowKeepMask[IkDefaults.EDGE_HIP_CHEST_DIRECT]) ||
						(6 < allowKeepMask.size && allowKeepMask[6]) ||
						(7 < allowKeepMask.size && allowKeepMask[7])
					)
			val chestShifted = ((shiftedMask and (1 shl 1)) != 0 && (verifiedMask and (1 shl 1)) == 0) ||
				(
					(shiftedMask and (1 shl IkDefaults.EDGE_HIP_CHEST_DIRECT)) != 0 &&
						(verifiedMask and (1 shl IkDefaults.EDGE_HIP_CHEST_DIRECT)) == 0
					)
			if (!chestCanKeep) {
				resetUChCold()
			} else {
				val chD = if (skeleton != null && mountDeltaValid[2]) mountDeltaDeg[2] else 0.0
				if (chD > MOUNT_ROT_APPLY_MIN_DEG) {
					transportChestHeadVec(chD)
				} else if (chestShifted) {
					reopenUChKeepingValidAnchor()
				}
			}
		}
		if (skeleton != null) {
			captureCurrentMountRotFix(skeleton)
		}

		warmStarted = loadedCount > 0
		clearM4aState()
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
		return loadedCount
	}

	private fun allActiveSolvedVerifiedLocked(): Boolean {
		var anyActive = false
		for (e in 0 until totalEdges) {
			if (isActiveSolvedEdge(e)) {
				anyActive = true
				if (!(edgeGreen[e] && !edgeVerifying[e] && edgeVerifiedLock[e])) return false
			}
		}
		return anyActive
	}

	private fun transportChestHeadVec(chMountDeg: Double) {
		val hadMeasured = uChHasMeasuredState()
		clearUChAccumAndStability()
		uChLocked = false
		if (!hadMeasured) {
			resetUChCold()
			return
		}
		if (chMountDeg <= MOUNT_ROT_INVALIDATE_DEG) {
			System.arraycopy(uChHat, 0, solveX3, 0, 3)
			IkMath.rotateVec3InPlace(mountDeltaMat9, 2 * 9, solveX3, 0)
			if (isValidUChVec(solveX3)) {
				System.arraycopy(solveX3, 0, uChHat, 0, 3)
				System.arraycopy(solveX3, 0, uChPrior, 0, 3)
				uChAnchorIsMeasured = true
				return
			}
		}
		resetUChCold()
	}

	fun exportOffsetsMap(): Map<String, List<Double>> {
		val out = LinkedHashMap<String, List<Double>>(activeEdgeCount())
		for (ed in ALL_EDGES) {
			if (isEdgeActive(ed.index) && (ed.index !in 6..7 || edgeWarmTrusted[ed.index])) {
				out[ed.name] = uHat[ed.index].toList()
			}
		}
		return out
	}

	// =========================================================================
	// 4. Reset Lifecycle & Full R_right Mount Transport
	// =========================================================================

	private fun resetFilterAndComState(warmupS: Double) {
		svfInitialized = false
		warmupRemainingS = warmupS
		comValid = false
		comInitialized = false
		comWarmupRemainingS = COM_WARMUP_S
		slotWarmupRemainingS.fill(0.0)
		lastTickNs = 0L
		aComCh.fill(0.0)
		ahCom.fill(0.0)
		kComCh.fill(0.0)
		clearUChOmegaState()
	}

	/**
	 * Called on Yaw reset or playspace discontinuity: reset warmup only, keep solved lever arms
	 * and GREEN state intact.
	 */
	@JvmOverloads
	fun onYawReset(warmupS: Double = RESET_WARMUP_S) {
		resetFilterAndComState(warmupS)
		var changed = false
		for (e in 0 until totalEdges) {
			resetEdgeYawAlign(e)
			if (edgeVerifying[e]) {
				if (measuredStrength(e) > 0.0) changed = true
				clearVerifyFields(e)
				clearEdgeBoutStats(e)
			} else if (edgeGreen[e]) {
				slipSumY2[e] = 0.0
				slipExcS[e] = 0.0
				verNextEigCheckS[e] = 0.0
				clearEdgeBoutStats(e)
			}
		}
		if (changed) publishHeadingSnapshot()
	}

	private fun readUnitRightMountQ4(tr: Tracker, out4: DoubleArray, canonicalize: Boolean) {
		tr.resetsHandler.copyRightMountRotD(out4)
		var qx = out4[0]
		var qy = out4[1]
		var qz = out4[2]
		var qw = out4[3]
		val n2 = qx * qx + qy * qy + qz * qz + qw * qw
		if (!n2.isFinite() || n2 < 1e-12) {
			qx = 0.0
			qy = 0.0
			qz = 0.0
			qw = 1.0
		} else {
			val inv = 1.0 / sqrt(n2)
			qx *= inv
			qy *= inv
			qz *= inv
			qw *= inv
			if (canonicalize && qw < 0.0) {
				qx = -qx
				qy = -qy
				qz = -qz
				qw = -qw
			}
		}
		out4[0] = qx
		out4[1] = qy
		out4[2] = qz
		out4[3] = qw
	}

	private fun captureSlotMountRotFix(slot: Int, tr: Tracker) {
		readUnitRightMountQ4(tr, rightMountTmpQ4, canonicalize = true)
		System.arraycopy(rightMountTmpQ4, 0, lastMountRotFixQ4, slot * 4, 4)
		hasLastMountRotFix[slot] = true
	}

	private fun ensureSlotMountRotFixCaptured(idx: Int, tracker: Tracker) {
		if (!hasLastMountRotFix[idx] && tracker.status.sendData) {
			captureSlotMountRotFix(idx, tracker)
		}
	}

	/**
	 * Snapshots each mounted/connected tracker's current right-side mount rotation `R_right`.
	 * On cold boot (`!hasCleanReset`), unmounted slots (`!resetsHandler.hasResetApplied`) are masked
	 * out (holding `dM = I`) so Day-2 Auto-Mount never computes a bogus delta against random power-on
	 * VQF yaw (`0/160` wipes).
	 */
	fun captureCurrentMountRotFix(skeleton: HumanSkeleton) {
		val hasClean = hasCleanReset
		for (k in 0 until NUM_TRACKERS) {
			val tr = IkDefaults.sensor(skeleton, k)
			if (tr != null && (hasClean || tr.resetsHandler.hasResetApplied)) {
				captureSlotMountRotFix(k, tr)
			} else {
				hasLastMountRotFix[k] = false
				val off = k * 4
				lastMountRotFixQ4[off + 0] = 0.0
				lastMountRotFixQ4[off + 1] = 0.0
				lastMountRotFixQ4[off + 2] = 0.0
				lastMountRotFixQ4[off + 3] = 1.0
			}
		}
	}

	private fun computeMountRotFixDeltas(skeleton: HumanSkeleton) {
		mountDeltaDeg.fill(0.0)
		mountDeltaValid.fill(false)
		for (k in 0 until NUM_TRACKERS) {
			if (!hasLastMountRotFix[k]) continue
			val tr = IkDefaults.sensor(skeleton, k) ?: continue
			readUnitRightMountQ4(tr, rightMountTmpQ4, canonicalize = false)
			val nx = rightMountTmpQ4[0]
			val ny = rightMountTmpQ4[1]
			val nz = rightMountTmpQ4[2]
			val nw = rightMountTmpQ4[3]
			val qOff = k * 4
			val ox = lastMountRotFixQ4[qOff + 0]
			val oy = lastMountRotFixQ4[qOff + 1]
			val oz = lastMountRotFixQ4[qOff + 2]
			val ow = lastMountRotFixQ4[qOff + 3]
			// R_new * u_new == R_old * u_old => dM = R_new.inv() * R_old
			val ix = -nx
			val iy = -ny
			val iz = -nz
			val iw = nw
			var dx = iw * ox + ix * ow + iy * oz - iz * oy
			var dy = iw * oy - ix * oz + iy * ow + iz * ox
			var dz = iw * oz + ix * oy - iy * ox + iz * ow
			var dw = iw * ow - ix * ox - iy * oy - iz * oz
			val dn = sqrt(dx * dx + dy * dy + dz * dz + dw * dw)
			if (dn > 1e-12) {
				val invD = 1.0 / dn
				dx *= invD
				dy *= invD
				dz *= invD
				dw *= invD
			} else {
				dx = 0.0
				dy = 0.0
				dz = 0.0
				dw = 1.0
			}
			if (dw < 0.0) {
				dx = -dx
				dy = -dy
				dz = -dz
				dw = -dw
			}
			val sinHalf = sqrt(dx * dx + dy * dy + dz * dz)
			mountDeltaDeg[k] = 2.0 * atan2(sinHalf, dw) * IkDefaults.RAD_TO_DEG
			mountDeltaValid[k] = true
			IkMath.quatToMat3(dx, dy, dz, dw, mountDeltaMat9, k * 9)
		}
	}

	/**
	 * Called on Mounting or Full reset: enables ingestion (`hasCleanReset = true`), transports or
	 * invalidates previously trusted edges across `dM = R_new.inv() * R_old`, consumes one-shot
	 * `autocalVerifiedMask`, and puts retained solved edges into non-destructive `EB_VER` verification.
	 */
	@JvmOverloads
	fun onMountingOrFullReset(skeleton: HumanSkeleton? = null) {
		val hadCleanReset = hasCleanReset
		hasCleanReset = true
		val vmask = autocalVerifiedMask
		autocalVerifiedMask = 0
		currentMountEpoch++
		clearAllBgCache()
		clearM4aState()
		resetFilterAndComState(RESET_WARMUP_S)
		auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
		histCount = 0
		histWrite = 0
		sessionLockedGreen = false
		persistedAllGreen = false
		loggedPersistReject = false

		if (skeleton != null) {
			setNominalPriorsFromSkeleton(skeleton, lastUseAnatColdPriors)
			computeMountRotFixDeltas(skeleton)
		} else {
			mountDeltaDeg.fill(0.0)
			mountDeltaValid.fill(false)
		}

		var anyTrusted = false
		for (e in 0 until totalEdges) {
			var trusted = edgeWarmTrusted[e] || (hadCleanReset && edgeGreen[e] && edgeOnlineMinEig[e] >= greenMinEigThresh(e))
			val pSlot = ALL_EDGES[e].parent
			val cSlot = ALL_EDGES[e].child
			val dpDeg = if (mountDeltaValid[pSlot]) mountDeltaDeg[pSlot] else 0.0
			val dcDeg = if (mountDeltaValid[cSlot]) mountDeltaDeg[cSlot] else 0.0
			val maxMountDeg = max(dpDeg, dcDeg)
			if (trusted && maxMountDeg > MOUNT_ROT_APPLY_MIN_DEG) {
				if (maxMountDeg > MOUNT_ROT_INVALIDATE_DEG) {
					trusted = false
					edgeWarmTrusted[e] = false
				} else {
					System.arraycopy(uHat[e], 0, solveX6, 0, 6)
					if (dpDeg > MOUNT_ROT_APPLY_MIN_DEG) IkMath.rotateVec3InPlace(mountDeltaMat9, pSlot * 9, solveX6, 0)
					if (dcDeg > MOUNT_ROT_APPLY_MIN_DEG) IkMath.rotateVec3InPlace(mountDeltaMat9, cSlot * 9, solveX6, 3)
					if (isValidSingleEdgeGeometry(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5]) &&
						isEdgeWithinNominalDev(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5])
					) {
						System.arraycopy(solveX6, 0, uHat[e], 0, 6)
					} else {
						trusted = false
						edgeWarmTrusted[e] = false
					}
				}
			}
			clearEdgeTransient(e)
			edgeVerifiedLock[e] = false
			if (trusted) {
				if (isEdgeActive(e)) anyTrusted = true
				setEdgeVectors(e, uHat[e])
				edgeLambda[e] = WARM_LAMBDA
				edgeGreen[e] = true
				val verEdge = !isEdgeSolved(e) || (((vmask and (1 shl e)) != 0) && (maxMountDeg <= MOUNT_ROT_APPLY_MIN_DEG))
				if (verEdge) {
					edgeVerifying[e] = false
					edgeVerifiedLock[e] = true
					edgeSuspectedSlip[e] = false
					slipBadBouts[e] = 0
					slipLastBoutClockS[e] = -SLIP_BOUT_SEP_S
				} else {
					edgeVerifiedLock[e] = false
					edgeVerifying[e] = true
				}
				val eigReq = greenMinEigThresh(e)
				if (edgeOnlineMinEig[e] < eigReq) edgeOnlineMinEig[e] = eigReq
				edgeMinEig[e] = edgeOnlineMinEig[e]
				edgeStabCm[e] = 0.0
			} else {
				edgeLambda[e] = COLD_LAMBDA
				edgeGreen[e] = false
				edgeVerifying[e] = false
				edgeOnlineMinEig[e] = 0.0
				edgeMinEig[e] = 0.0
				edgeStabCm[e] = 999.0
				setEdgeVectors(e, uNominal[e])
			}
		}

		if (vmask != 0 && allActiveSolvedVerifiedLocked()) {
			sessionLockedGreen = true
		}

		if (anyTrusted) {
			nextSolveAtS = elapsedS + 1.0
		} else {
			tAccumS = 0.0
			nUpdates = 0L
			elapsedS = 0.0
			nextSolveAtS = 1.0
		}

		val chMountDeg = if (mountDeltaValid[2]) mountDeltaDeg[2] else 0.0
		val chestVerifiedMask = (1 shl 1) or (1 shl IkDefaults.EDGE_HIP_CHEST_DIRECT)
		if (!uChHasMeasuredState()) {
			resetUChCold()
		} else if (chMountDeg > MOUNT_ROT_APPLY_MIN_DEG) {
			transportChestHeadVec(chMountDeg)
		} else if ((vmask and chestVerifiedMask) == 0) {
			reopenUChKeepingValidAnchor()
		} else {
			// Auto-Mount/Proportions/Setup already transported/checked u_ch in mergeWarmStartPerEdgeGuarded.
			uChHistCount = 0
			uChHistWrite = 0
			clearUChOmegaState()
		}
		if (skeleton != null) {
			captureCurrentMountRotFix(skeleton)
		}
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	/** Full cold reset ("I moved my straps" button). */
	@JvmOverloads
	fun resetCold(skeleton: HumanSkeleton? = null) {
		resetFilterAndComState(RESET_WARMUP_S)
		auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
		warmStarted = false
		tAccumS = 0.0
		nUpdates = 0L
		elapsedS = 0.0
		nextSolveAtS = 1.0
		histCount = 0
		histWrite = 0
		sessionLockedGreen = false
		autocalVerifiedMask = 0
		persistedAllGreen = false
		loggedPersistReject = false
		if (lastAppliedBgSeq >= 0L) {
			minAllowedBgSeq = max(minAllowedBgSeq, lastAppliedBgSeq + 1L)
		}
		clearAllBgCache()
		clearM4aState()
		quietDt.fill(0.0)
		for (t in 0 until NUM_TRACKERS) quietKtk[t].fill(0.0)
		for (e in 0 until totalEdges) {
			resetEdgeCold(e)
		}
		uChLastHeadShiftM = Double.NaN
		uChLastNeckLengthM = Double.NaN
		resetUChCold()
		if (skeleton != null) {
			setNominalPriorsFromSkeleton(skeleton, lastUseAnatColdPriors)
			captureCurrentMountRotFix(skeleton)
		}
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Resets ONLY warmup, quiet BCLS floor, and learned edge state touching [slot].
	 *
	 * - [preservePrior] `= true` (polarity quarantine/confirm): preserves valid warm/verified edges
	 *   into `EB_VER` verification (`edgeVerifying = true`, `edgeVerifiedLock = false` on solved edges)
	 *   while wiping corrupted Gram/RHS/BgRef/bout accumulations.
	 * - [preservePrior] `= false` (role swap): hard-wipes all touching edges to nominal cold state.
	 */
	@JvmOverloads
	fun resetEdgesTouchingSlot(slot: Int, preservePrior: Boolean = false) {
		if (slot !in 0 until NUM_TRACKERS) return
		slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
		quietDt[slot] = 0.0
		quietKtk[slot].fill(0.0)
		val hadClean = hasCleanReset
		for (ed in ALL_EDGES) {
			if (ed.parent != slot && ed.child != slot) continue
			val e = ed.index
			val uS = if (edgeVerifying[e] || (edgeWarmTrusted[e] && !edgeVerifiedLock[e])) uPrior[e] else uHat[e]
			val canPreserve = preservePrior &&
				(
					edgeWarmTrusted[e] ||
						(hadClean && edgeGreen[e] && (edgeVerifiedLock[e] || edgeVerifying[e]) && edgeOnlineMinEig[e] >= greenMinEigThresh(e))
					) &&
				isValidSingleEdgeGeometry(e, uS[0], uS[1], uS[2], uS[3], uS[4], uS[5]) &&
				isEdgeWithinNominalDev(e, uS[0], uS[1], uS[2], uS[3], uS[4], uS[5])
			if (canPreserve) {
				clearEdgeTransient(e)
				clearBgCacheForEdge(e)
				clearM4aStateForEdge(e)
				setEdgeVectors(e, uS)
				edgeLambda[e] = WARM_LAMBDA
				edgeStabCm[e] = 0.0
				edgeGreen[e] = true
				val solved = isEdgeSolved(e)
				edgeVerifying[e] = solved
				edgeVerifiedLock[e] = !solved
				edgeSuspectedSlip[e] = false
				val meVal = max(edgeOnlineMinEig[e], greenMinEigThresh(e))
				edgeOnlineMinEig[e] = meVal
				edgeMinEig[e] = meVal
			} else {
				resetEdgeCold(e)
			}
		}
		if (slot == 2) {
			val hadMeasured = uChHasMeasuredState()
			clearUChAccumAndStability()
			uChLocked = false
			if (preservePrior && hadMeasured && isValidUChVec(uChHat)) {
				System.arraycopy(uChHat, 0, uChPrior, 0, 3)
				uChAnchorIsMeasured = true
			} else {
				resetUChCold()
			}
			comInitialized = false
			comValid = false
			comWarmupRemainingS = COM_WARMUP_S
			aComCh.fill(0.0)
			ahCom.fill(0.0)
			kComCh.fill(0.0)
		}
		sessionLockedGreen = false
		persistedAllGreen = false
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	internal fun onSensorBindingsChanged(changedMask: Int) {
		bumpMountEpochForPolarityFix()
		for (slot in 0 until NUM_TRACKERS) {
			if (changedMask and (1 shl slot) == 0) continue
			hasLastMountRotFix[slot] = false
			resetEdgesTouchingSlot(slot)
		}
	}

	/** Advances [currentMountEpoch] in lockstep with `BackgroundReferenceEstimator` on polarity transitions. */
	fun bumpMountEpochForPolarityFix() {
		currentMountEpoch++
		lastAppliedBgSeq = -1L
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
	}

	// =========================================================================
	// 5. 200 Hz Bus Ingestion, CoM Band-Pass & Gram Accumulation
	// =========================================================================

	/** Live 200 Hz tick called from `IkHeadingManager` (mandatory [sharedBus] & [sharedPosture]). */
	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long,
		sharedBus: FrontEndSignalBus,
		sharedPosture: PostureAndStandingState,
	): Boolean {
		if (skeleton.getPauseTracking()) return false
		hasWaist = sharedBus.hasWaist
		hasLeftArm = sharedBus.hasLeftArm
		hasRightArm = sharedBus.hasRightArm
		for (i in 0 until NUM_TRACKERS) {
			val tr = sharedBus.sensor(i)
			if (hasCleanReset && tr != null && !tr.needReset && tr.status.sendData) {
				ensureSlotMountRotFixCaptured(i, tr)
			}
		}
		if (!hasCleanReset) return false
		val dt = if (lastTickNs == 0L) 0.0 else (nowNs - lastTickNs) * 1e-9
		lastTickNs = nowNs
		return stepFromBus(sharedBus, sharedPosture, dt, enforceLiveGuard = true)
	}

	/**
	 * Deterministic 200 Hz tick consuming [FrontEndSignalBus] and [PostureAndStandingState] directly
	 * (zero allocations, zero private body SVF4 or duplicate `yStand`).
	 */
	@JvmOverloads
	fun stepFromBus(
		bus: FrontEndSignalBus,
		posture: PostureAndStandingState,
		dt: Double,
		enforceLiveGuard: Boolean = true,
	): Boolean {
		if (!dt.isFinite() || dt < 0.0) {
			resetFilterAndComState(RESET_WARMUP_S)
			return false
		}
		System.arraycopy(bus.slotFresh, 0, slotFreshScratch, 0, NUM_TRACKERS)
		System.arraycopy(bus.slotUsable, 0, slotUsableScratch, 0, NUM_TRACKERS)

		// Validity belongs to each endpoint. A radio gap never buys extra Gram weight on return.
		val stepDt = dt
		if (!svfInitialized || stepDt <= 0.0 || stepDt > MAX_DT_S) {
			if (bus.hmdFresh && slotFreshScratch[2]) {
				packComInputs(bus)
				seedComBandpassState()
			} else {
				clearComState()
			}
			clearUChOmegaState()
			svfInitialized = true
			warmupRemainingS = if (stepDt > MAX_DT_S) STALE_RECOVERY_WARMUP_S else RESET_WARMUP_S
			return false
		}

		for (t in 0 until NUM_TRACKERS) {
			if (slotWarmupRemainingS[t] > 0.0) {
				if (slotFreshScratch[t]) {
					slotWarmupRemainingS[t] = max(0.0, slotWarmupRemainingS[t] - stepDt)
				}
				if (slotWarmupRemainingS[t] > 0.0) {
					slotUsableScratch[t] = false
				}
			}
		}
		val hmdUsable = bus.hmdSvfUsable && bus.hmdFresh
		stepComBandpassGuarded(bus, slotUsableScratch[2] && hmdUsable, stepDt)

		if (!bus.anyCoreFresh) {
			clearUChOmegaState()
			return false
		}
		elapsedS += stepDt
		var omegaUpdatedThisTick = false
		if (warmupRemainingS > 0.0) {
			if (enabled && !uChLocked) {
				updateChestAngularSpeed(bus, stepDt)
				omegaUpdatedThisTick = true
			}
			warmupRemainingS = max(0.0, warmupRemainingS - stepDt)
			if (warmupRemainingS > 0.0) {
				return false
			}
		}

		if (!enabled) return true
		if (checkHeadNeckPivotShift(bus.headShiftM, bus.neckLengthM)) {
			publishHeadingSnapshot()
		}
		val allLockedNow = isLockedGreen()

		val postureMode = evaluatePostureMode(posture, enforceLiveGuard)
		if (postureMode == 0) {
			clearUChOmegaState()
			return true
		}
		val uprightPostureOk = (postureMode == 2)

		accumulateQuietBclsAndEdges(bus, stepDt, uprightPostureOk, allLockedNow)

		// Defer 1 Hz solves, stability history, and CHEST->HEAD updates until upright resumes.
		if (!uprightPostureOk) {
			clearUChOmegaState()
			return true
		}

		if (allLockedNow && auxE8PostLockRemainingS > 0.0) {
			auxE8PostLockRemainingS = max(0.0, auxE8PostLockRemainingS - stepDt)
		}
		val dirEdgeIdx = IkDefaults.EDGE_HIP_CHEST_DIRECT
		val auxE8NeedsSolve = !isEdgeActive(dirEdgeIdx) &&
			isEdgeSolved(dirEdgeIdx) &&
			(!edgeGreen[dirEdgeIdx] || edgeVerifying[dirEdgeIdx]) &&
			(auxE8PostLockRemainingS > 0.0)
		val uChNeedsLearn = !uChLocked
		if (allLockedNow && !auxE8NeedsSolve && !uChNeedsLearn) return true

		if (uChNeedsLearn) {
			if (!omegaUpdatedThisTick) {
				updateChestAngularSpeed(bus, stepDt)
			}
			if (uChOmegaState >= 2) {
				accumulateChestHeadGram(bus, stepDt, hmdUsable)
			}
		}
		if (!allLockedNow) {
			tAccumS += stepDt
			nUpdates++
		}

		if (elapsedS >= nextSolveAtS) {
			if (!allLockedNow || auxE8NeedsSolve) {
				solveAndCheckGreen(elapsedS)
			} else if (uChGramDirty || uChMinEig >= UCH_SIGMA_MIN_THRESH) {
				solveAndCheckUCh(elapsedS)
				publishHeadingSnapshot()
			}
			nextSolveAtS = elapsedS + 1.0
		}
		return true
	}

	private fun clearComState() {
		comInitialized = false
		comWarmupRemainingS = COM_WARMUP_S
		comValid = false
		aComCh.fill(0.0)
		ahCom.fill(0.0)
		kComCh.fill(0.0)
	}

	private fun packComInputs(bus: FrontEndSignalBus) {
		val chBase = 2 * FrontEndSignalBus.CHANNELS_PER_SLOT
		for (i in 0 until 3) {
			val av = bus.xNow[chBase + i]
			comXNow[i] = if (av.isFinite()) av else 0.0
			comXNow[3 + i] = bus.pNeck[i]
		}
		System.arraycopy(bus.xNow, chBase + 3, comXNow, 6, 9)
	}

	private fun seedComBandpassState() {
		System.arraycopy(comXNow, 0, comXPrev, 0, comChCount)
		System.arraycopy(comXNow, 0, comY1, 0, comChCount)
		System.arraycopy(comXNow, 0, comY2, 0, comChCount)
		System.arraycopy(comXNow, 0, comY3, 0, comChCount)
		System.arraycopy(comXNow, 0, comY4, 0, comChCount)
		for (i in 0 until 3) {
			comHp1[i] = comXNow[i]
			comHp2[i] = 0.0
		}
		for (i in 3 until comChCount) {
			comHp1[i] = 0.0
			comHp2[i] = 0.0
		}
		aComCh.fill(0.0)
		ahCom.fill(0.0)
		kComCh.fill(0.0)
		comInitialized = true
		comWarmupRemainingS = COM_WARMUP_S
		comValid = false
	}

	private fun stepComBandpassGuarded(bus: FrontEndSignalBus, comReady: Boolean, stepDt: Double) {
		if (!comReady) {
			if (comInitialized) clearComState()
			return
		}
		packComInputs(bus)
		if (!comInitialized) {
			seedComBandpassState()
			return
		}
		stepComBandpass(stepDt)
		if (comWarmupRemainingS > 0.0) {
			comWarmupRemainingS = max(0.0, comWarmupRemainingS - stepDt)
		}
		comValid = (comWarmupRemainingS <= 0.0)
	}

	private fun stepComBandpass(stepDt: Double) {
		val ac = COM_LP_WC * stepDt
		val ec = exp(-ac)
		val ac2 = 0.5 * ac * ac
		val ac3 = ac2 * ac / 3.0
		DspFilters.stepSvf4ChannelRange(comXNow, comXPrev, comY1, comY2, comY3, comY4, 0, comChCount, ac, ec, ac2, ac3)
		val eh = exp(-COM_HP_WC * stepDt)
		val oneMinusEh = 1.0 - eh
		for (i in 0 until comChCount) {
			val ny4 = comY4[i]
			val hpIn = if (i < 3) ny4 else COM_LP_WC2 * (comY2[i] - 2.0 * comY3[i] + ny4)
			val hp1 = DspFilters.flushDenormal(eh * comHp1[i] + oneMinusEh * hpIn)
			val h1 = hpIn - hp1
			val hp2 = DspFilters.flushDenormal(eh * comHp2[i] + oneMinusEh * h1)
			comHp1[i] = hp1
			comHp2[i] = hp2
			val bp = DspFilters.flushDenormal(h1 - hp2)
			when {
				i < 3 -> aComCh[i] = bp
				i < 6 -> ahCom[i - 3] = bp
				else -> kComCh[i - 6] = bp
			}
		}
	}

	/**
	 * Reads acyclic [PostureAndStandingState] to classify Gram admission:
	 * `0` = skip, `1` = `0.25x` non-upright `E0` bootstrap only, `2` = full upright learning.
	 */
	private fun evaluatePostureMode(posture: PostureAndStandingState, enforceLiveGuard: Boolean): Int {
		if (!enforceLiveGuard) return 2
		if (!posture.hmdLive || posture.hmdOffHead) return 0
		if (posture.uprightOtpe) return 2
		val rHipY = posture.rUpY[0]
		val rWaistY = posture.rUpY[1]
		val rChY = posture.rUpY[2]
		val rLthY = posture.rUpY[3]
		val rRthY = posture.rUpY[4]
		val e0Ok = isEdgeSolved(0) &&
			!edgeVerifying[0] &&
			!edgeGreen[0] &&
			!posture.hmdOffHead &&
			rHipY >= 0.40 &&
			rWaistY >= 0.35 &&
			rChY >= 0.50 &&
			(max(rLthY, rRthY) >= 0.65 || min(rLthY, rRthY) >= 0.35)
		return if (e0Ok) 1 else 0
	}

	private fun accumulateQuietBclsAndEdges(bus: FrontEndSignalBus, stepDt: Double, uprightPostureOk: Boolean, allLockedNow: Boolean) {
		val aF = bus.aF
		val kF = bus.kF
		val kFrob = bus.kNorm
		if (uprightPostureOk && !allLockedNow) {
			for (t in 0 until NUM_TRACKERS) {
				if (!slotUsableScratch[t] || kFrob[t] >= BCLS_QUIET_K_FROB_MAX) continue
				quietDt[t] += stepDt
				val kOff = t * 9
				val qk = quietKtk[t]
				for (i in 0 until 3) {
					val k0i = kF[kOff + i]
					val k1i = kF[kOff + 3 + i]
					val k2i = kF[kOff + 6 + i]
					for (j in i until 3) {
						val v = stepDt * (k0i * kF[kOff + j] + k1i * kF[kOff + 3 + j] + k2i * kF[kOff + 6 + j])
						qk[i * 3 + j] += v
						if (j != i) qk[j * 3 + i] += v
					}
				}
			}
		}

		for (ed in ALL_EDGES) {
			val edgeIdx = ed.index
			if (!uprightPostureOk && edgeIdx != 0) continue
			if (!isEdgeSolved(edgeIdx)) continue
			if (!slotUsableScratch[ed.parent] || !slotUsableScratch[ed.child]) continue
			val isReportedEdge = isEdgeActive(edgeIdx)
			if (!isReportedEdge && allLockedNow && auxE8PostLockRemainingS <= 0.0 && !edgeVerifying[edgeIdx]) continue
			val lockedEdge = !edgeVerifying[edgeIdx] && edgeGreen[edgeIdx] && (edgeVerifiedLock[edgeIdx] || allLockedNow)
			val kp = kFrob[ed.parent]
			val kc = kFrob[ed.child]
			val kMax = max(kp, kc)
			val kMin = min(kp, kc)
			val snrWeight: Double
			if (!lockedEdge && !edgeVerifying[edgeIdx] && isTorsoEdge(edgeIdx)) {
				if (kMin < TORSO_CO_MOVE_K_MIN || kMax < TORSO_K_FROB_MIN) continue
				val uRamp = ((kMax - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN)).coerceIn(0.0, 1.0)
				snrWeight = uRamp * uRamp
			} else if (!lockedEdge && edgeVerifying[edgeIdx] && isTorsoEdge(edgeIdx)) {
				if (kMin < TORSO_CO_MOVE_K_MIN || kMax < BATCH_MIN_K_FROB) continue
				snrWeight = 1.0
			} else {
				if (kMax < MIN_EDGE_K_FROB) continue
				if ((edgeIdx in 2..5) && kc < MIN_EDGE_K_FROB) continue
				snrWeight = 1.0
			}
			val pOff = ed.parent * 9
			val cOff = ed.child * 9
			val apOff = ed.parent * 3
			val acOff = ed.child * 3
			val uCur = uHat[edgeIdx]

			if (lockedEdge || edgeVerifying[edgeIdx]) {
				stepEdgeBoutSlipOrVerify(bus, ed, edgeIdx, lockedEdge, isReportedEdge, pOff, cOff, apOff, acOff, uCur, stepDt)
				continue
			}

			if (coldYawAlignActive[edgeIdx]) {
				val vp0 = aF[apOff + 0] + kF[pOff + 0] * uCur[0] + kF[pOff + 1] * uCur[1] + kF[pOff + 2] * uCur[2]
				val vp1 = aF[apOff + 1] + kF[pOff + 3] * uCur[0] + kF[pOff + 4] * uCur[1] + kF[pOff + 5] * uCur[2]
				val vp2 = aF[apOff + 2] + kF[pOff + 6] * uCur[0] + kF[pOff + 7] * uCur[1] + kF[pOff + 8] * uCur[2]
				val vc0 = aF[acOff + 0] + kF[cOff + 0] * uCur[3] + kF[cOff + 1] * uCur[4] + kF[cOff + 2] * uCur[5]
				val vc1 = aF[acOff + 1] + kF[cOff + 3] * uCur[3] + kF[cOff + 4] * uCur[4] + kF[cOff + 5] * uCur[5]
				val vc2 = aF[acOff + 2] + kF[cOff + 6] * uCur[3] + kF[cOff + 7] * uCur[4] + kF[cOff + 8] * uCur[5]
				updateColdYawAlign(edgeIdx, vp0, vp1, vp2, vc0, vc1, vc2, stepDt)
			}
			val ce = edgeCos[edgeIdx]
			val se = edgeSin[edgeIdx]

			for (j in 0 until 3) {
				aEdge[j] = kF[pOff + j]
				aEdge[6 + j] = kF[pOff + 3 + j]
				aEdge[12 + j] = kF[pOff + 6 + j]
				val kc0j = kF[cOff + j]
				val kc2j = kF[cOff + 6 + j]
				aEdge[3 + j] = -(ce * kc0j + se * kc2j)
				aEdge[6 + 3 + j] = -kF[cOff + 3 + j]
				aEdge[12 + 3 + j] = -(-se * kc0j + ce * kc2j)
			}
			val ac0 = aF[acOff + 0]
			val ac2 = aF[acOff + 2]
			yEdge[0] = (ce * ac0 + se * ac2) - aF[apOff + 0]
			yEdge[1] = aF[acOff + 1] - aF[apOff + 1]
			yEdge[2] = (-se * ac0 + ce * ac2) - aF[apOff + 2]

			val ySq = yEdge[0] * yEdge[0] + yEdge[1] * yEdge[1] + yEdge[2] * yEdge[2]
			val dScale = max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * edgeCharLen[edgeIdx]) + CAUCHY_Y_ALPHA * sqrt(ySq)
			val postureWeight = if (uprightPostureOk) 1.0 else E0_NON_UPRIGHT_WEIGHT
			val dtW = computeCauchy4Weight(uCur, dScale, stepDt * snrWeight * postureWeight)
			edgeWeightedDt[edgeIdx] += dtW
			accumulateEdgeGram6(gram[edgeIdx], rhs[edgeIdx], dtW)
		}
	}

	private fun updateChestAngularSpeed(bus: FrontEndSignalBus, stepDt: Double) {
		val qOff = 2 * 4
		if (!slotFreshScratch[2] || !IkMath.isFiniteNonZeroQuat4(bus.qAdjLatest, qOff)) {
			clearUChOmegaState()
			return
		}
		val qx = bus.qAdjLatest[qOff + 0]
		val qy = bus.qAdjLatest[qOff + 1]
		val qz = bus.qAdjLatest[qOff + 2]
		val qw = bus.qAdjLatest[qOff + 3]
		if (uChOmegaState == 0) {
			uChPrevQ4[0] = qx
			uChPrevQ4[1] = qy
			uChPrevQ4[2] = qz
			uChPrevQ4[3] = qw
			uChOmegaState = 1
			uChOmegaEmaDegS = 0.0
			return
		}
		if (stepDt > 1e-4) {
			val wInst = min(
				2000.0,
				IkMath.quatAngleDeg(
					qx,
					qy,
					qz,
					qw,
					uChPrevQ4[0],
					uChPrevQ4[1],
					uChPrevQ4[2],
					uChPrevQ4[3],
				) /
					stepDt,
			)
			uChPrevQ4[0] = qx
			uChPrevQ4[1] = qy
			uChPrevQ4[2] = qz
			uChPrevQ4[3] = qw
			if (wInst.isFinite()) {
				uChOmegaEmaDegS = if (uChOmegaState == 1) {
					uChOmegaState = 2
					DspFilters.flushDenormal(wInst)
				} else {
					val alpha = stepDt / (UCH_OMEGA_EMA_TAU_S + stepDt)
					DspFilters.flushDenormal(uChOmegaEmaDegS + alpha * (wInst - uChOmegaEmaDegS))
				}
			}
		}
	}

	private fun accumulateChestHeadGram(bus: FrontEndSignalBus, stepDt: Double, hmdUsable: Boolean) {
		if (!slotUsableScratch[2] || !hmdUsable) return
		if (bus.wHmdEmaDegS > UCH_MAX_W_HMD_DEG_S || uChOmegaEmaDegS > UCH_MAX_W_CHEST_DEG_S) return
		val aF = bus.aF
		val kF = bus.kF
		val ahF = bus.ahF
		val chKOff = 2 * 9
		val chAOff = 2 * 3
		val ach0 = aF[chAOff + 0]
		val ach1 = aF[chAOff + 1]
		val ach2 = aF[chAOff + 2]
		val aChSq = ach0 * ach0 + ach1 * ach1 + ach2 * ach2
		if (!aChSq.isFinite() || aChSq > UCH_MAX_ACH_MPS2 * UCH_MAX_ACH_MPS2) return
		val yh0 = ahF[0] - ach0
		val yh1 = ahF[1] - ach1
		val yh2 = ahF[2] - ach2
		val ySq = yh0 * yh0 + yh1 * yh1 + yh2 * yh2
		if (!ySq.isFinite() || ySq >= MAX_ACC_MPS2 * MAX_ACC_MPS2) return

		val ux = uChHat[0]
		val uy = uChHat[1]
		val uz = uChHat[2]
		val r0 = yh0 - (kF[chKOff + 0] * ux + kF[chKOff + 1] * uy + kF[chKOff + 2] * uz)
		val r1 = yh1 - (kF[chKOff + 3] * ux + kF[chKOff + 4] * uy + kF[chKOff + 5] * uz)
		val r2 = yh2 - (kF[chKOff + 6] * ux + kF[chKOff + 7] * uy + kF[chKOff + 8] * uz)
		val rSq = r0 * r0 + r1 * r1 + r2 * r2
		val dScale = UCH_CAUCHY_FLOOR_MPS2 + UCH_CAUCHY_Y_ALPHA * sqrt(ySq)
		val t2 = rSq / (dScale * dScale)
		val dtW = stepDt / (1.0 + t2 * t2)
		if (!dtW.isFinite() || dtW <= 0.0) return

		for (i in 0 until 3) {
			val k0i = kF[chKOff + i]
			val k1i = kF[chKOff + 3 + i]
			val k2i = kF[chKOff + 6 + i]
			rhsCh[i] += dtW * (k0i * yh0 + k1i * yh1 + k2i * yh2)
			for (j in i until 3) {
				val v = dtW * (k0i * kF[chKOff + j] + k1i * kF[chKOff + 3 + j] + k2i * kF[chKOff + 6 + j])
				gramCh[i * 3 + j] += v
				if (j != i) gramCh[j * 3 + i] += v
			}
		}
		uChGramDirty = true
	}

	// =========================================================================
	// 6. 1 Hz BCLS Solve, EB_VER Verification & 2-Bout Yaw-Aligned Slip Monitor
	// =========================================================================

	private fun clearEdgeBoutStats(e: Int) {
		boutPpp[e].fill(0.0)
		boutPcc[e].fill(0.0)
		boutBy[e].fill(0.0)
		boutBxz[e].fill(0.0)
		boutBjxz[e].fill(0.0)
	}

	private fun resetEdgeYawAlign(
		e: Int,
		c: Double = 1.0,
		s: Double = 0.0,
		weight: Double = 0.0,
		active: Boolean = false,
	) {
		coldYawAlignActive[e] = active
		edgeCos[e] = c
		edgeSin[e] = s
		edgeEmaAc[e] = weight * c
		edgeEmaAs[e] = weight * s
		edgeEmaEpp[e] = weight
		edgeEmaEcc[e] = weight
	}

	private fun resetSlipStateForEdge(e: Int) {
		slipSumY2[e] = 0.0
		slipExcS[e] = 0.0
		slipBadBouts[e] = 0
		slipLastBoutClockS[e] = -1e9
		edgeSuspectedSlip[e] = false
		clearEdgeBoutStats(e)
	}

	private fun updateColdYawAlign(
		e: Int,
		vp0: Double,
		vp1: Double,
		vp2: Double,
		vc0: Double,
		vc1: Double,
		vc2: Double,
		dt: Double,
	) {
		val vpXzSq = vp0 * vp0 + vp2 * vp2
		val vcXzSq = vc0 * vc0 + vc2 * vc2
		if (vpXzSq < 0.16 || vcXzSq < 0.16) return
		val vpMag = sqrt(vpXzSq + vp1 * vp1)
		val vcMag = sqrt(vcXzSq + vc1 * vc1)
		val dYawScale = max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * edgeCharLen[e]) +
			CAUCHY_Y_ALPHA *
			0.5 *
			(vpMag + vcMag)
		val rMag = abs(vpMag - vcMag) / dYawScale
		if (rMag > 1.5) return
		val wYaw = dt / (1.0 + rMag * rMag * rMag * rMag)
		val decay = exp(-wYaw * (vpXzSq + vcXzSq) / 36.0)
		edgeEmaAc[e] = decay * edgeEmaAc[e] + wYaw * (vp0 * vc0 + vp2 * vc2)
		edgeEmaAs[e] = decay * edgeEmaAs[e] + wYaw * (vp0 * vc2 - vp2 * vc0)
		edgeEmaEpp[e] = decay * edgeEmaEpp[e] + wYaw * vpXzSq
		edgeEmaEcc[e] = decay * edgeEmaEcc[e] + wYaw * vcXzSq
		val emaDen = sqrt(edgeEmaEpp[e] * edgeEmaEcc[e])
		val emaNum = hypot(edgeEmaAc[e], edgeEmaAs[e])
		if (emaDen >= 1.2 && emaNum > 1e-6 && (emaNum / emaDen) >= 0.80) {
			val rawCos = edgeEmaAc[e] / emaNum
			val rawSin = edgeEmaAs[e] / emaNum
			val isZero = (edgeCos[e] == 1.0 && edgeSin[e] == 0.0)
			if (!isZero || rawCos < 0.97815) {
				if (!isZero && rawCos > 0.99452) {
					edgeCos[e] = 1.0
					edgeSin[e] = 0.0
				} else {
					edgeCos[e] = rawCos
					edgeSin[e] = rawSin
				}
			}
		}
	}

	private fun stepEdgeBoutSlipOrVerify(
		bus: FrontEndSignalBus,
		ed: EdgeDef,
		edgeIdx: Int,
		lockedEdge: Boolean,
		isReportedEdge: Boolean,
		pOff: Int,
		cOff: Int,
		apOff: Int,
		acOff: Int,
		uCur: DoubleArray,
		stepDt: Double,
	) {
		if (lockedEdge && !isReportedEdge) return
		val aF = bus.aF
		val kF = bus.kF
		val y0 = aF[acOff + 0] - aF[apOff + 0]
		val y1Raw = aF[acOff + 1] - aF[apOff + 1]
		val y2Raw = aF[acOff + 2] - aF[apOff + 2]
		val ySqRaw = y0 * y0 + y1Raw * y1Raw + y2Raw * y2Raw
		if (ySqRaw < VERIFY_MIN_Y_MPS2 * VERIFY_MIN_Y_MPS2 ||
			(lockedEdge && (elapsedS - slipLastBoutClockS[edgeIdx]) < SLIP_BOUT_SEP_S)
		) {
			return
		}
		if ((lockedEdge && slipExcS[edgeIdx] == 0.0) || (!lockedEdge && verExcS[edgeIdx] == 0.0)) {
			clearEdgeBoutStats(edgeIdx)
		}
		for (row in 0 until 3) {
			val xpOff = row * 4
			val kpRow = pOff + row * 3
			val kcRow = cOff + row * 3
			boutXp[xpOff + 0] = aF[apOff + row]
			boutXp[xpOff + 1] = kF[kpRow + 0]
			boutXp[xpOff + 2] = kF[kpRow + 1]
			boutXp[xpOff + 3] = kF[kpRow + 2]
			boutXc[xpOff + 0] = aF[acOff + row]
			boutXc[xpOff + 1] = kF[kcRow + 0]
			boutXc[xpOff + 2] = kF[kcRow + 1]
			boutXc[xpOff + 3] = kF[kcRow + 2]
		}
		accumulateBoutStats(edgeIdx, stepDt)
		if (lockedEdge) {
			handleLockedSlipBout(ed, edgeIdx, ySqRaw, uCur, stepDt)
		} else {
			handleVerifyBout(ed, edgeIdx, isReportedEdge, ySqRaw, uCur, stepDt)
		}
	}

	private fun handleLockedSlipBout(ed: EdgeDef, edgeIdx: Int, ySqRaw: Double, uCur: DoubleArray, stepDt: Double) {
		slipSumY2[edgeIdx] += stepDt * ySqRaw
		slipExcS[edgeIdx] += stepDt
		if (slipExcS[edgeIdx] < SLIP_BOUT_EXC_S || slipSumY2[edgeIdx] < SLIP_BOUT_MIN_Y2 || elapsedS < verNextEigCheckS[edgeIdx]) return
		verNextEigCheckS[edgeIdx] = elapsedS + 1.0
		if (!evaluateBoutInnovation(edgeIdx, SLIP_BOUT_MIN_Y2, uCur)) return
		val boutRelRms = boutLastRelRms
		val boutDuM = boutLastDuM
		slipSumY2[edgeIdx] = 0.0
		slipExcS[edgeIdx] = 0.0
		slipLastBoutClockS[edgeIdx] = elapsedS
		var relearned = false
		val slipBoutBad = (boutRelRms >= SLIP_MIN_REL_RMS_FOR_DU && boutDuM > SLIP_MAX_DU_M) ||
			(boutRelRms > SLIP_MAX_REL_RMS && boutDuM > VERIFY_MAX_DU_M)
		if (slipBoutBad) {
			slipBadBouts[edgeIdx]++
			if (slipBadBouts[edgeIdx] >= SLIP_CONSECUTIVE_BOUTS) {
				edgeSuspectedSlip[edgeIdx] = true
				sessionLockedGreen = false
				persistedAllGreen = false
				slipBadBouts[edgeIdx] = 0
				relearned = true
				resetEdgeForYawAlignedRelearn(edgeIdx, boutLastCos, boutLastSin)
				nextSolveAtS = elapsedS + 1.0
				LogManager.warning(
					"[OnlineTrackerPositionEstimator] Strap slip suspected on ${ed.name} " +
						"(2 consecutive bouts relRms=${"%.3f".format(boutRelRms)}, du=${"%.1f".format(boutDuM * 100.0)} cm); re-learning from nominal",
				)
				lastSnapshot = buildSnapshot()
			}
		} else {
			slipBadBouts[edgeIdx] = 0
		}
		if (!relearned) clearEdgeGram(edgeIdx)
	}

	private fun handleVerifyBout(
		ed: EdgeDef,
		edgeIdx: Int,
		isReportedEdge: Boolean,
		ySqRaw: Double,
		uCur: DoubleArray,
		stepDt: Double,
	) {
		verSumY2[edgeIdx] += stepDt * ySqRaw
		verExcS[edgeIdx] += stepDt
		if (verExcS[edgeIdx] < VERIFY_MIN_EXC_S || verSumY2[edgeIdx] < VERIFY_MIN_Y2 || elapsedS < verNextEigCheckS[edgeIdx]) return
		verNextEigCheckS[edgeIdx] = elapsedS + 1.0
		val oldStrength = measuredStrength(edgeIdx)
		lastVerifyMinEig[edgeIdx] = Double.NaN
		if (!evaluateBoutInnovation(edgeIdx, VERIFY_MIN_Y2, uCur)) {
			if (oldStrength != measuredStrength(edgeIdx)) publishHeadingSnapshot()
			return
		}
		val relRms = boutLastRelRms
		val duMaxM = boutLastDuM
		val verMinEig = boutLastMinEig
		lastVerifyRelRms[edgeIdx] = relRms
		lastVerifyDuM[edgeIdx] = duMaxM
		lastVerifyMinEig[edgeIdx] = verMinEig
		verSumY2[edgeIdx] = 0.0
		verExcS[edgeIdx] = 0.0
		if (boutMatchesPrior()) {
			edgeVerifying[edgeIdx] = false
			edgeVerifiedLock[edgeIdx] = true
			edgeGreen[edgeIdx] = true
			edgeSuspectedSlip[edgeIdx] = false
			val eigReq = greenMinEigThresh(edgeIdx)
			if (edgeMinEig[edgeIdx] < eigReq) edgeMinEig[edgeIdx] = eigReq
			edgeStabCm[edgeIdx] = 0.0
			onlineStrapVersion++
			publishHeadingSnapshot()
			clearEdgeGram(edgeIdx)
			if (isReportedEdge) {
				LogManager.info(
					"[OnlineTrackerPositionEstimator] Edge ${ed.name} verified unchanged " +
						"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)})",
				)
			}
		} else {
			resetEdgeForYawAlignedRelearn(edgeIdx, boutLastCos, boutLastSin)
			if (isReportedEdge) {
				LogManager.info(
					"[OnlineTrackerPositionEstimator] Edge ${ed.name} strap movement detected " +
						"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)}); re-learning from nominal",
				)
			}
		}
		if (isReportedEdge) {
			lastSnapshot = buildSnapshot()
		}
	}

	private fun solveReg6(
		g: DoubleArray,
		r: DoubleArray,
		lam: Double,
		prior: DoubleArray,
		out6: DoubleArray,
	): Boolean {
		for (i in 0 until 6) {
			solveRhs6[i] = r[i] + lam * prior[i]
			val rowOff = i * 6
			for (j in 0 until 6) {
				solveMat6Flat[rowOff + j] = g[rowOff + j] + if (i == j) lam else 0.0
			}
		}
		return IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, out6, solveL6Flat)
	}

	private fun solveAndCheckUCh(tNowS: Double) {
		for (i in 0 until 3) {
			solveRhs3[i] = rhsCh[i] + COLD_LAMBDA * uChPrior[i]
			val rowOff = i * 3
			for (j in 0 until 3) {
				solveMat3Flat[rowOff + j] = gramCh[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
			}
		}
		val okCh = IkMath.solveSpdCholeskyInPlace(3, solveMat3Flat, solveRhs3, solveX3, solveL3Flat)
		if (okCh && isFiniteArray(solveX3, 3)) {
			System.arraycopy(solveX3, 0, uChHat, 0, 3)
		} else {
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
		uChHat[0] = uChHat[0].coerceIn(-UCH_MAX_X_M, UCH_MAX_X_M)
		uChHat[1] = uChHat[1].coerceIn(UCH_MIN_Y_M, UCH_MAX_Y_M)
		uChHat[2] = uChHat[2].coerceIn(-UCH_MAX_Z_M, UCH_MAX_Z_M)
		IkDefaults.clampVec3Norm(uChHat, 0, MAX_LEVER_M)
		uChGramDirty = false

		val eigOk = IkMath.cyclicJacobiSymmetric(3, gramCh, 0, uChEigs3, uChWorkA9, null, ascending = true)
		val minEig = if (eigOk && uChEigs3[0].isFinite()) max(0.0, uChEigs3[0]) else 0.0
		uChMinEig = minEig
		if (minEig >= UCH_MEASURED_MIN_EIG) {
			uChAnchorIsMeasured = true
		}

		val slot = uChHistWrite % HIST_CAP
		uChHistTime[slot] = tNowS
		val hOff = slot * 3
		uChHistU[hOff + 0] = uChHat[0]
		uChHistU[hOff + 1] = uChHat[1]
		uChHistU[hOff + 2] = uChHat[2]
		uChHistWrite++
		if (uChHistCount < HIST_CAP) uChHistCount++

		var prevSlot = -1
		for (back in 1 until uChHistCount) {
			val idx = (uChHistWrite - 1 - back + HIST_CAP * 16) % HIST_CAP
			if (tNowS - uChHistTime[idx] >= STAB_WINDOW_S - 0.5) {
				prevSlot = idx
				break
			}
		}
		val dUChM = if (prevSlot >= 0) {
			normDiff3(uChHat, 0, uChHistU, prevSlot * 3)
		} else {
			9.99
		}
		uChStabCm = dUChM * 100.0

		if (minEig >= UCH_SIGMA_MIN_THRESH && dUChM < UCH_STAB_THRESH_M) {
			uChLocked = true
			uChAnchorIsMeasured = true
		}
	}

	/** Solves active and auxiliary edges via zero-alloc Cholesky + cyclic Jacobi and updates GREEN flags. */
	@JvmOverloads
	fun solveAndCheckGreen(tNowS: Double = elapsedS): StrapSnapshot {
		val allLockedNow = isLockedGreen()
		var anyOnlineStateChanged = false
		refreshBclsNoiseMatrices()
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			if (edgeVerifying[e] || (edgeGreen[e] && (edgeVerifiedLock[e] || allLockedNow))) continue
			prepareBclsDebiasedGram(ed)
			val ok = solveReg6(bclsG6, rhs[e], edgeLambda[e], uPrior[e], solveX6)
			val dstOn = uOnlineHat[e]
			System.arraycopy(if (ok) solveX6 else uPrior[e], 0, dstOn, 0, 6)
			clampEdgeAnatomical(e, dstOn)
			anyOnlineStateChanged = true
			fuseEdgeWithCachedBg(e)
		}

		// Solve CHEST->HEAD 3x3 independently of body-edge session lock (unpersisted -> always COLD_LAMBDA)
		if (!uChLocked && (uChGramDirty || uChMinEig >= UCH_SIGMA_MIN_THRESH)) {
			solveAndCheckUCh(tNowS)
		}

		// Store stability ring snapshot & find most recent entry >= (STAB_WINDOW_S - 0.5) ago
		val slot = histWrite % HIST_CAP
		histTime[slot] = tNowS
		val hBuf = histU[slot]
		for (e in 0 until totalEdges) {
			System.arraycopy(uHat[e], 0, hBuf, e * 6, 6)
		}
		histWrite++
		if (histCount < HIST_CAP) histCount++

		var prevSlot = -1
		for (back in 1 until histCount) {
			val idx = (histWrite - 1 - back + HIST_CAP * 16) % HIST_CAP
			if (tNowS - histTime[idx] >= STAB_WINDOW_S - 0.5) {
				prevSlot = idx
				break
			}
		}

		var allG = true
		var anyRep = false
		var anyVerifying = false
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			val isRep = isEdgeActive(e)
			if (isRep) anyRep = true
			if (edgeVerifying[e]) {
				if (isRep) anyVerifying = true
				continue
			}
			if (edgeGreen[e] && (edgeVerifiedLock[e] || allLockedNow)) {
				continue
			}
			computeBclsCheckEigenvalues(ed)
			val minEig = max(0.0, bclsEvalAsc[0])
			edgeOnlineMinEig[e] = minEig
			fuseEdgeWithCachedBg(e)
			val dMaxM = if (prevSlot >= 0) {
				val prev = histU[prevSlot]
				val cur = uHat[e]
				val off = e * 6
				max(normDiff3(cur, 0, prev, off), normDiff3(cur, 3, prev, off + 3))
			} else {
				9.99
			}
			edgeStabCm[e] = dMaxM * 100.0
			val condOk = if (isTorsoEdge(e)) {
				bclsEvalAsc[0] >= TORSO_SIGMA_MIN_THRESH &&
					bclsEvalAsc[1] >= TORSO_EIG1_MIN_THRESH &&
					bclsEvalAsc[3] >= TORSO_EIG3_MIN_THRESH
			} else {
				bclsEvalAsc[0] >= SIGMA_MIN_THRESH
			}
			if (!edgeGreen[e] && condOk && dMaxM < STAB_THRESH_M) {
				edgeGreen[e] = true
				edgeSuspectedSlip[e] = false
				anyOnlineStateChanged = true
			}
			if (isRep && !edgeGreen[e]) allG = false
		}

		if (anyRep && allG && !anyVerifying) {
			if (!sessionLockedGreen) anyOnlineStateChanged = true
			sessionLockedGreen = true
			if (!persistedAllGreen) {
				val exported = exportOffsetsMap()
				if (IkHeadingConfigManager.isValidSavedStrapOffsets(exported)) {
					persistedAllGreen = true
					loggedPersistReject = false
					onAllGreenPersist?.invoke(exported)
				} else if (!loggedPersistReject) {
					loggedPersistReject = true
					LogManager.warning(
						"[OnlineTrackerPositionEstimator] All edges GREEN, but saved strap offset validation rejected persistence",
					)
				}
			}
		}
		if (anyOnlineStateChanged) {
			onlineStrapVersion++
		}

		publishHeadingSnapshot()
		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
	}

	private fun boutMatchesPrior(): Boolean = boutLastDuM <= VERIFY_MAX_DU_M &&
		boutLastRelRms <= VERIFY_MAX_REL_RMS &&
		!(boutLastRelRms > SLIP_MAX_REL_RMS && boutLastDuM > VERIFY_REL_DU_GATE_M)

	private fun evaluateBoutInnovation(e: Int, minY2: Double, uCur: DoubleArray): Boolean {
		val hatTheta = solveBoutOptimalYaw(e, uNominal[e], uCur)
		val cHat = cos(hatTheta)
		val sHat = sin(hatTheta)
		val alignedY2 = evalAlignedY2(e, cHat, sHat)
		if (alignedY2 < minY2) return false
		buildAlignedGram6(e, cHat, sHat, boutG6)
		val minEig = max(0.0, symmetricExtremeEigenvalue6(boutG6, wantMax = false))
		if (minEig < VERIFY_MIN_EIG && !edgeVerifying[e]) return false
		val alignedR2 = evalAlignedR2(e, cHat, sHat, uCur)
		boutLastRelRms = sqrt(alignedR2 / alignedY2)
		buildAlignedColdRhs6(e, cHat, sHat, boutB6)
		for (i in 0 until 6) {
			val rowOff = i * 6
			var gu = 0.0
			for (j in 0 until 6) {
				val gij = boutG6[rowOff + j]
				solveMat6Flat[rowOff + j] = gij + if (i == j) COLD_LAMBDA else 0.0
				gu += gij * uCur[j]
			}
			solveRhs6[i] = boutB6[i] - gu
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat)) return false
		val duP = sqrt(solveX6[0] * solveX6[0] + solveX6[1] * solveX6[1] + solveX6[2] * solveX6[2])
		val duC = sqrt(solveX6[3] * solveX6[3] + solveX6[4] * solveX6[4] + solveX6[5] * solveX6[5])
		boutLastDuM = max(duP, duC)
		if (minEig < VERIFY_MIN_EIG) {
			// A partial bout may support a weak heading update. Preserve all samples
			// until the entire lever is observable before certifying or rejecting it.
			if (boutMatchesPrior()) lastVerifyMinEig[e] = minEig
			return false
		}
		boutLastMinEig = minEig
		boutLastCos = cHat
		boutLastSin = sHat

		var rrBu = 999.0
		if (solveReg6(boutG6, boutB6, COLD_LAMBDA, uNominal[e], boutU6) && isFiniteArray(boutU6, 6)) {
			clampEdgeAnatomical(e, boutU6)
			rrBu = sqrt(evalAlignedR2(e, cHat, sHat, boutU6) / alignedY2)
		}
		clearEdgeBoutStats(e)
		val gE = gram[e]
		val rE = rhs[e]
		if (rrBu <= VERIFY_MAX_REL_RMS) {
			val scG = min(1.0, VERIFY_MIN_EIG / max(minEig, VERIFY_MIN_EIG))
			for (i in 0 until 36) gE[i] = scG * boutG6[i]
			for (i in 0 until 6) rE[i] = scG * boutB6[i]
			edgeWeightedDt[e] = VERIFY_MIN_EXC_S
		} else {
			clearEdgeGram(e)
		}
		return true
	}

	private fun resetEdgeForYawAlignedRelearn(e: Int, cHat: Double, sHat: Double) {
		edgeVerifying[e] = false
		edgeVerifiedLock[e] = false
		edgeGreen[e] = false
		edgeWarmTrusted[e] = false
		edgeKeptInLastMerge[e] = false
		edgeOnlineMinEig[e] = 0.0
		edgeMinEig[e] = 0.0
		edgeStabCm[e] = 999.0
		edgeLambda[e] = COLD_LAMBDA
		clearBgCacheForEdge(e)
		clearM4aStateForEdge(e)
		setEdgeVectors(e, uNominal[e])
		if (edgeWeightedDt[e] > 0.0) {
			if (solveReg6(gram[e], rhs[e], COLD_LAMBDA, uNominal[e], solveX6) && isFiniteArray(solveX6, 6)) {
				clampEdgeAnatomical(e, solveX6)
				System.arraycopy(solveX6, 0, uOnlineHat[e], 0, 6)
				System.arraycopy(solveX6, 0, uHat[e], 0, 6)
			} else {
				clearEdgeGram(e)
			}
		}
		if (cHat < 0.97815) {
			resetEdgeYawAlign(e, cHat, sHat, weight = 4.0, active = true)
		} else {
			resetEdgeYawAlign(e, active = true)
		}
		onlineStrapVersion++
		publishHeadingSnapshot()
	}

	private fun accumulateBoutStats(e: Int, dt: Double) {
		val ppp = boutPpp[e]
		val pcc = boutPcc[e]
		val by = boutBy[e]
		val bxz = boutBxz[e]
		val bjxz = boutBjxz[e]
		val xp = boutXp
		val xc = boutXc
		for (i in 0 until 4) {
			val px0 = xp[i]
			val py0 = xp[4 + i]
			val pz0 = xp[8 + i]
			val cx0 = xc[i]
			val cy0 = xc[4 + i]
			val cz0 = xc[8 + i]
			for (j in i until 4) {
				val vpp = dt * (px0 * xp[j] + py0 * xp[4 + j] + pz0 * xp[8 + j])
				val vcc = dt * (cx0 * xc[j] + cy0 * xc[4 + j] + cz0 * xc[8 + j])
				ppp[i * 4 + j] += vpp
				if (j != i) ppp[j * 4 + i] += vpp
				pcc[i * 4 + j] += vcc
				if (j != i) pcc[j * 4 + i] += vcc
			}
			for (j in 0 until 4) {
				val cxj = xc[j]
				val cyj = xc[4 + j]
				val czj = xc[8 + j]
				val idx = i * 4 + j
				by[idx] += dt * (py0 * cyj)
				bxz[idx] += dt * (px0 * cxj + pz0 * czj)
				bjxz[idx] += dt * (px0 * czj - pz0 * cxj)
			}
		}
	}

	private fun bilinear4(
		m: DoubleArray,
		u0: Double,
		u1: Double,
		u2: Double,
		u3: Double,
		v0: Double,
		v1: Double,
		v2: Double,
		v3: Double,
	): Double = u0 *
		(m[0] * v0 + m[1] * v1 + m[2] * v2 + m[3] * v3) +
		u1 *
		(m[4] * v0 + m[5] * v1 + m[6] * v2 + m[7] * v3) +
		u2 *
		(m[8] * v0 + m[9] * v1 + m[10] * v2 + m[11] * v3) +
		u3 *
		(m[12] * v0 + m[13] * v1 + m[14] * v2 + m[15] * v3)

	private fun evalAlignedY2(e: Int, c: Double, s: Double): Double = max(0.0, boutPpp[e][0] + boutPcc[e][0] - 2.0 * (boutBy[e][0] + c * boutBxz[e][0] + s * boutBjxz[e][0]))

	private fun evalAlignedR2(e: Int, c: Double, s: Double, u: DoubleArray): Double {
		val pp = bilinear4(boutPpp[e], 1.0, u[0], u[1], u[2], 1.0, u[0], u[1], u[2])
		val cc = bilinear4(boutPcc[e], 1.0, u[3], u[4], u[5], 1.0, u[3], u[4], u[5])
		val cy = bilinear4(boutBy[e], 1.0, u[0], u[1], u[2], 1.0, u[3], u[4], u[5])
		val cxz = bilinear4(boutBxz[e], 1.0, u[0], u[1], u[2], 1.0, u[3], u[4], u[5])
		val cjxz = bilinear4(boutBjxz[e], 1.0, u[0], u[1], u[2], 1.0, u[3], u[4], u[5])
		return max(0.0, pp + cc - 2.0 * (cy + c * cxz + s * cjxz))
	}

	private fun buildAlignedGram6(e: Int, c: Double, s: Double, gOut: DoubleArray) {
		val ppp = boutPpp[e]
		val pcc = boutPcc[e]
		val by = boutBy[e]
		val bxz = boutBxz[e]
		val bjxz = boutBjxz[e]
		for (a in 0 until 3) {
			val ar = a + 1
			for (b in 0 until 3) {
				val br = b + 1
				gOut[a * 6 + b] = ppp[ar * 4 + br]
				gOut[(3 + a) * 6 + (3 + b)] = pcc[ar * 4 + br]
				val idx = ar * 4 + br
				val pc = -(by[idx] + c * bxz[idx] + s * bjxz[idx])
				gOut[a * 6 + (3 + b)] = pc
				gOut[(3 + b) * 6 + a] = pc
			}
		}
	}

	private fun buildAlignedColdRhs6(e: Int, c: Double, s: Double, rOut: DoubleArray) {
		val ppp = boutPpp[e]
		val pcc = boutPcc[e]
		val by = boutBy[e]
		val bxz = boutBxz[e]
		val bjxz = boutBjxz[e]
		for (a in 0 until 3) {
			val pIdx = (a + 1) * 4
			rOut[a] = (by[pIdx] + c * bxz[pIdx] + s * bjxz[pIdx]) - ppp[pIdx]
			val cIdx = a + 1
			rOut[3 + a] = (by[cIdx] + c * bxz[cIdx] + s * bjxz[cIdx]) - pcc[cIdx]
		}
	}

	private fun solveBoutOptimalYaw(e: Int, uNomE: DoubleArray, uCurE: DoubleArray): Double {
		var bestObj = Double.POSITIVE_INFINITY
		var bestC = 1.0
		var bestS = 0.0
		for (seedIdx in 0 until 2) {
			val uSeed = if (seedIdx == 0) uNomE else uCurE
			val a0 = bilinear4(boutBxz[e], 1.0, uSeed[0], uSeed[1], uSeed[2], 1.0, uSeed[3], uSeed[4], uSeed[5])
			val b0 = bilinear4(boutBjxz[e], 1.0, uSeed[0], uSeed[1], uSeed[2], 1.0, uSeed[3], uSeed[4], uSeed[5])
			val n0 = hypot(a0, b0)
			var c = if (n0 > 1e-9) a0 / n0 else 1.0
			var s = if (n0 > 1e-9) b0 / n0 else 0.0
			for (it in 0 until 4) {
				buildAlignedGram6(e, c, s, boutG6)
				buildAlignedColdRhs6(e, c, s, boutB6)
				val okSol = solveReg6(boutG6, boutB6, COLD_LAMBDA, uNomE, solveX6)
				System.arraycopy(if (okSol) solveX6 else uNomE, 0, boutU6, 0, 6)
				clampEdgeAnatomical(e, boutU6)
				val a1 = bilinear4(boutBxz[e], 1.0, boutU6[0], boutU6[1], boutU6[2], 1.0, boutU6[3], boutU6[4], boutU6[5])
				val b1 = bilinear4(boutBjxz[e], 1.0, boutU6[0], boutU6[1], boutU6[2], 1.0, boutU6[3], boutU6[4], boutU6[5])
				val n1 = hypot(a1, b1)
				if (n1 > 1e-9) {
					c = a1 / n1
					s = b1 / n1
				}
			}
			var priSq = 0.0
			for (i in 0 until 6) {
				val d = boutU6[i] - uNomE[i]
				priSq += d * d
			}
			val obj = evalAlignedR2(e, c, s, boutU6) + COLD_LAMBDA * priSq
			if (obj < bestObj) {
				bestObj = obj
				bestC = c
				bestS = s
			}
		}
		return atan2(bestS, bestC)
	}

	private fun isTorsoEdge(e: Int): Boolean = e == 0 || e == 1 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT

	private fun greenMinEigThresh(e: Int): Double = if (isTorsoEdge(e)) TORSO_SIGMA_MIN_THRESH else SIGMA_MIN_THRESH

	private fun refreshBclsNoiseMatrices() {
		for (t in 0 until NUM_TRACKERS) {
			val dst = bclsSigK[t]
			val qd = quietDt[t]
			if (qd >= BCLS_MIN_QUIET_DT_S) {
				val src = quietKtk[t]
				for (i in 0 until 9) dst[i] = src[i] / qd
			} else {
				for (i in 0 until 9) {
					dst[i] = if (i == 0 || i == 4 || i == 8) BCLS_DEFAULT_SIGMA_K else 0.0
				}
			}
		}
	}

	private fun computeCauchy4Weight(uVec: DoubleArray, dScale: Double, snrDt: Double): Double {
		var rSq = 0.0
		for (row in 0 until 3) {
			val aRow = row * 6
			val yPred = aEdge[aRow + 0] *
				uVec[0] +
				aEdge[aRow + 1] *
				uVec[1] +
				aEdge[aRow + 2] *
				uVec[2] +
				aEdge[aRow + 3] *
				uVec[3] +
				aEdge[aRow + 4] *
				uVec[4] +
				aEdge[aRow + 5] *
				uVec[5]
			val dr = yEdge[row] - yPred
			rSq += dr * dr
		}
		val ratioSq = rSq / (dScale * dScale)
		return snrDt / (1.0 + ratioSq * ratioSq)
	}

	private fun accumulateEdgeGram6(g: DoubleArray, r: DoubleArray, dtW: Double) {
		for (i in 0 until 6) {
			val a0i = aEdge[i]
			val a1i = aEdge[6 + i]
			val a2i = aEdge[12 + i]
			r[i] += dtW * (a0i * yEdge[0] + a1i * yEdge[1] + a2i * yEdge[2])
			for (j in i until 6) {
				val v = dtW * (a0i * aEdge[j] + a1i * aEdge[6 + j] + a2i * aEdge[12 + j])
				g[i * 6 + j] += v
				if (j != i) g[j * 6 + i] += v
			}
		}
	}

	private fun buildEdgeNoiseBias6(ed: EdgeDef, wDt: Double = edgeWeightedDt[ed.index]) {
		bclsBias6.fill(0.0)
		val sigP = bclsSigK[ed.parent]
		val sigC = bclsSigK[ed.child]
		for (i in 0 until 3) {
			for (j in 0 until 3) {
				bclsBias6[i * 6 + j] = wDt * sigP[i * 3 + j]
				bclsBias6[(3 + i) * 6 + (3 + j)] = wDt * sigC[i * 3 + j]
			}
		}
	}

	private fun decomposeRawMinusBias(g: DoubleArray): Boolean {
		for (idx in 0 until 36) {
			bclsDiff6Flat[idx] = g[idx] - bclsBias6[idx]
		}
		if (!IkMath.cyclicJacobiSymmetric(6, bclsDiff6Flat, 0, bclsEigs6, bclsWorkA36, bclsV36, ascending = true)) {
			return false
		}
		for (k in 0 until 6) {
			var rawD = 0.0
			for (i in 0 until 6) {
				val vi = bclsV36[i * 6 + k]
				var gvj = 0.0
				for (j in 0 until 6) {
					gvj += g[i * 6 + j] * bclsV36[j * 6 + k]
				}
				rawD += vi * gvj
			}
			bclsRawDiag[k] = max(0.0, rawD)
		}
		return true
	}

	private fun prepareBclsDebiasedGram(ed: EdgeDef) {
		val g = gram[ed.index]
		val wDt = edgeWeightedDt[ed.index]
		if (wDt <= 1e-6) {
			System.arraycopy(g, 0, bclsG6, 0, 36)
			return
		}
		buildEdgeNoiseBias6(ed, wDt)
		val meRaw = symmetricExtremeEigenvalue6(g, wantMax = false)
		val meBias = symmetricExtremeEigenvalue6(bclsBias6, wantMax = true)
		if (meRaw <= 2.0 * meBias || !decomposeRawMinusBias(g)) {
			System.arraycopy(g, 0, bclsG6, 0, 36)
			return
		}
		for (k in 0 until 6) {
			bclsEigTmp[k] = max(bclsEigs6[k], BCLS_RAW_FLOOR_FRAC * bclsRawDiag[k])
		}
		for (i in 0 until 6) {
			for (j in i until 6) {
				var sum = 0.0
				for (k in 0 until 6) {
					sum += bclsEigTmp[k] * bclsV36[i * 6 + k] * bclsV36[j * 6 + k]
				}
				bclsG6[i * 6 + j] = sum
				bclsG6[j * 6 + i] = sum
			}
		}
	}

	private fun computeBclsCheckEigenvalues(ed: EdgeDef) {
		val g = gram[ed.index]
		if (edgeWeightedDt[ed.index] <= 1e-6) {
			if (IkMath.cyclicJacobiSymmetric(6, g, 0, bclsEigs6, bclsWorkA36, outVFlat = null, ascending = true)) {
				for (k in 0 until 6) bclsEvalAsc[k] = max(0.0, bclsEigs6[k])
			} else {
				bclsEvalAsc.fill(0.0)
			}
			return
		}
		buildEdgeNoiseBias6(ed)
		if (!decomposeRawMinusBias(g)) {
			bclsEvalAsc.fill(0.0)
			return
		}
		for (k in 0 until 6) {
			bclsEvalAsc[k] = bclsEigs6[k].coerceIn(0.0, bclsRawDiag[k])
		}
		for (i in 1 until 6) {
			val key = bclsEvalAsc[i]
			var j = i - 1
			while (j >= 0 && bclsEvalAsc[j] > key) {
				bclsEvalAsc[j + 1] = bclsEvalAsc[j]
				j--
			}
			bclsEvalAsc[j + 1] = key
		}
	}

	private fun symmetricExtremeEigenvalue6(sym: DoubleArray, wantMax: Boolean): Double {
		if (!IkMath.cyclicJacobiSymmetric(6, sym, 0, bclsEigs6, bclsWorkA36, outVFlat = null, ascending = true)) {
			return 0.0
		}
		return if (wantMax) bclsEigs6[5] else bclsEigs6[0]
	}

	private fun clampEdgeAnatomical(e: Int, u: DoubleArray) = IkDefaults.clampEdgeAnatomical(
		e = e,
		u6 = u,
		boneHipLen = boneHipLen,
		boneLCh = boneLCh,
		boneUpperLegLen = boneUpperLegLen,
		boneLowerLegLen = boneLowerLegLen,
		boneUpperArmLen = boneUpperArmLen,
		maxLeverM = MAX_LEVER_M,
		anatAxialFrac = ANAT_AXIAL_FRAC,
	)

	private fun normDiff3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		val dx = a[aOff] - b[bOff]
		val dy = a[aOff + 1] - b[bOff + 1]
		val dz = a[aOff + 2] - b[bOff + 2]
		return sqrt(dx * dx + dy * dy + dz * dz)
	}

	private fun isFiniteArray(arr: DoubleArray, n: Int): Boolean {
		if (arr.size < n) return false
		for (i in 0 until n) {
			if (!arr[i].isFinite()) return false
		}
		return true
	}

	// =========================================================================
	// 7. Background Reference Capped 6x6 Fusion & Wave 4B M4a Re-Anchor
	// =========================================================================

	private fun clearBgCacheForEdge(e: Int) {
		bgLastSlipClean[e] = false
		bgLastHasRhs[e] = false
		bgLastMinEig[e] = 0.0
		bgHasPrevU[e] = false
	}

	private fun clearAllBgCache() {
		lastAppliedBgSeq = -1L
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
		bgLastSlipClean.fill(false)
		bgLastHasRhs.fill(false)
		bgLastMinEig.fill(0.0)
		bgHasPrevU.fill(false)
	}

	private fun clearM4aState() {
		lastProcessedM4aSeq = -1L
		m4aHasPending.fill(false)
		m4aPendingT1Sec.fill(0.0)
		for (e in 0 until M4A_EDGE_COUNT) m4aPendingDv[e].fill(0.0)
		pendingBgPriorReanchorMask = 0
	}

	private fun clearM4aStateForEdge(e: Int) {
		if (e in 0 until M4A_EDGE_COUNT) {
			m4aHasPending[e] = false
			m4aPendingT1Sec[e] = 0.0
			m4aPendingDv[e].fill(0.0)
			pendingBgPriorReanchorMask = pendingBgPriorReanchorMask and (1 shl e).inv()
		}
	}

	/**
	 * Fuses validated GREEN [BackgroundReferenceEstimator] lever arms (`uBg` + `gBg` in raw unmounted
	 * `r_adj` frame) with decoupled causal [uOnlineHat] via zero-alloc 6x6 SPD Cholesky.
	 * Guards strictly on `mountEpoch` and post-GREEN slip status, excludes `E6/E7`, and keeps `0 B/tick`
	 * on unchanged `solveSeq`.
	 */
	fun applyBackgroundStrapEstimate(bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult?): Boolean {
		if (bgRes == null || !bgRes.valid) return false
		if (bgRes.mountEpoch != currentMountEpoch || bgRes.solveSeq < minAllowedBgSeq) return false
		if (bgRes.solveSeq == lastAppliedBgSeq) return false
		lastAppliedBgSeq = bgRes.solveSeq
		bgHasCachedRes = true
		bgCachedMountEpoch = bgRes.mountEpoch

		var anyUpdated = false
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			val minEig = bgRes.minEigBg[e]
			val bgOk = bgRes.slipCleanBg[e] &&
				minEig.isFinite() &&
				minEig >= greenMinEigThresh(e) &&
				!edgeSuspectedSlip[e] &&
				!edgeVerifying[e] &&
				isFiniteArray(bgRes.uBg[e], 6) &&
				isFiniteArray(bgRes.gBg[e], 36)
			if (bgOk) {
				val uBgSrc = bgRes.uBg[e]
				val duBg = if (bgHasPrevU[e]) {
					max(normDiff3(uBgSrc, 0, bgLastPrevU[e], 0), normDiff3(uBgSrc, 3, bgLastPrevU[e], 3))
				} else {
					9.99
				}
				System.arraycopy(uBgSrc, 0, bgLastUBg[e], 0, 6)
				System.arraycopy(bgRes.gBg[e], 0, bgLastGBg[e], 0, 36)
				val rhsOk = bgRes.hasRhsBg[e] && isFiniteArray(bgRes.rhsBg[e], 6)
				if (rhsOk) {
					System.arraycopy(bgRes.rhsBg[e], 0, bgLastRhsBg[e], 0, 6)
				}
				bgLastHasRhs[e] = rhsOk
				bgLastMinEig[e] = minEig
				bgLastSlipClean[e] = true
				fuseEdgeWithCachedBg(e)
				if (!edgeGreen[e] && bgHasPrevU[e] && duBg < STAB_THRESH_M && minEig >= greenMinEigThresh(e)) {
					edgeGreen[e] = true
					edgeSuspectedSlip[e] = false
					edgeStabCm[e] = min(edgeStabCm[e], duBg * 100.0)
					onlineStrapVersion++
				}
				System.arraycopy(uBgSrc, 0, bgLastPrevU[e], 0, 6)
				bgHasPrevU[e] = true
				anyUpdated = true
			} else {
				bgLastSlipClean[e] = false
				bgLastHasRhs[e] = false
				bgLastMinEig[e] = 0.0
				if (!edgeVerifying[e]) {
					System.arraycopy(uOnlineHat[e], 0, uHat[e], 0, 6)
					edgeMinEig[e] = edgeOnlineMinEig[e]
				}
			}
		}

		if (evaluateM4aReanchor(bgRes)) {
			anyUpdated = true
		}

		publishHeadingSnapshot()
		if (anyUpdated) {
			lastSnapshot = buildSnapshot()
		}
		return anyUpdated
	}

	/**
	 * Wave 4B M4a: 2-window disjoint pure-window strap re-anchor (`E0..E5` only).
	 * Two disjoint clean windows (`>= 300 s` apart) with `>= 5.0 cm` shift on the same side (`cos >= 0.70`)
	 * re-anchor `uOnlineHat[e]` and `uPrior[e]` and flag `pendingBgPriorReanchorMask`.
	 */
	private fun evaluateM4aReanchor(bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult): Boolean {
		if (bgRes.solveSeq == lastProcessedM4aSeq) return false
		lastProcessedM4aSeq = bgRes.solveSeq
		val tEnd = if (bgRes.windowEndTSec > 0.0) bgRes.windowEndTSec else bgRes.tSolveSec
		if (!tEnd.isFinite()) return false
		val allLockedNow = isLockedGreen()
		var anyReanchored = false

		for (e in 0 until M4A_EDGE_COUNT) {
			if (!isEdgeSolved(e)) {
				clearM4aStateForEdge(e)
				continue
			}
			val lockedEdge = edgeGreen[e] && !edgeVerifying[e] && (edgeVerifiedLock[e] || allLockedNow)
			if (!lockedEdge) {
				clearM4aStateForEdge(e)
				continue
			}
			if (!bgRes.windowStrapClean[e]) continue
			val uOff = e * 6
			if (bgRes.uWinBg.size < uOff + 6) continue
			var finiteWin = true
			for (i in 0 until 6) {
				if (!bgRes.uWinBg[uOff + i].isFinite()) {
					finiteWin = false
					break
				}
			}
			if (!finiteWin) continue

			val uOn = uOnlineHat[e]
			val dvP0 = bgRes.uWinBg[uOff + 0] - uOn[0]
			val dvP1 = bgRes.uWinBg[uOff + 1] - uOn[1]
			val dvP2 = bgRes.uWinBg[uOff + 2] - uOn[2]
			val dvC0 = bgRes.uWinBg[uOff + 3] - uOn[3]
			val dvC1 = bgRes.uWinBg[uOff + 4] - uOn[4]
			val dvC2 = bgRes.uWinBg[uOff + 5] - uOn[5]
			val normP2 = sqrt(dvP0 * dvP0 + dvP1 * dvP1 + dvP2 * dvP2)
			val normC2 = sqrt(dvC0 * dvC0 + dvC1 * dvC1 + dvC2 * dvC2)
			if (max(normP2, normC2) < M4A_SHIFT_THRESH_M) {
				m4aHasPending[e] = false
				continue
			}
			if (!m4aHasPending[e] || tEnd < m4aPendingT1Sec[e]) {
				val dstDv = m4aPendingDv[e]
				dstDv[0] = dvP0
				dstDv[1] = dvP1
				dstDv[2] = dvP2
				dstDv[3] = dvC0
				dstDv[4] = dvC1
				dstDv[5] = dvC2
				m4aPendingT1Sec[e] = tEnd
				m4aHasPending[e] = true
				continue
			}
			if (tEnd - m4aPendingT1Sec[e] < M4A_DISJOINT_SEP_S - M4A_DISJOINT_TOL_S) {
				continue
			}

			val prevDv = m4aPendingDv[e]
			val normP1 = sqrt(prevDv[0] * prevDv[0] + prevDv[1] * prevDv[1] + prevDv[2] * prevDv[2])
			val normC1 = sqrt(prevDv[3] * prevDv[3] + prevDv[4] * prevDv[4] + prevDv[5] * prevDv[5])
			val parentOk = normP1 >= M4A_SHIFT_THRESH_M &&
				normP2 >= M4A_SHIFT_THRESH_M &&
				((prevDv[0] * dvP0 + prevDv[1] * dvP1 + prevDv[2] * dvP2) / max(normP1 * normP2, 1e-12)) >= M4A_COS_THRESH
			val childOk = normC1 >= M4A_SHIFT_THRESH_M &&
				normC2 >= M4A_SHIFT_THRESH_M &&
				((prevDv[3] * dvC0 + prevDv[4] * dvC1 + prevDv[5] * dvC2) / max(normC1 * normC2, 1e-12)) >= M4A_COS_THRESH

			if (parentOk || childOk) {
				System.arraycopy(bgRes.uWinBg, uOff, uOn, 0, 6)
				clampEdgeAnatomical(e, uOn)
				System.arraycopy(uOn, 0, uPrior[e], 0, 6)
				clearEdgeGram(e)
				edgeLambda[e] = WARM_LAMBDA
				edgeVerifiedLock[e] = true
				clearEdgeBoutStats(e)
				if (edgeOnlineMinEig[e] < SIGMA_MIN_THRESH) {
					edgeOnlineMinEig[e] = SIGMA_MIN_THRESH
				}
				edgeSuspectedSlip[e] = false
				slipBadBouts[e] = 0
				slipExcS[e] = 0.0
				slipSumY2[e] = 0.0
				m4aHasPending[e] = false
				clearBgCacheForEdge(e)
				fuseEdgeWithCachedBg(e)
				pendingBgPriorReanchorMask = pendingBgPriorReanchorMask or (1 shl e)
				m4aReanchorCount++
				onlineStrapVersion++
				anyReanchored = true
			} else {
				prevDv[0] = dvP0
				prevDv[1] = dvP1
				prevDv[2] = dvP2
				prevDv[3] = dvC0
				prevDv[4] = dvC1
				prevDv[5] = dvC2
				m4aPendingT1Sec[e] = tEnd
			}
		}
		return anyReanchored
	}

	/** Clears cached [BackgroundReferenceEstimator] fusion state and reverts edges back to causal [uOnlineHat]. */
	fun clearBackgroundState() {
		clearAllBgCache()
		clearM4aState()
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (isEdgeSolved(e) && !edgeVerifying[e]) {
				fuseEdgeWithCachedBg(e)
			}
		}
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	private fun fuseEdgeWithCachedBg(e: Int) {
		val canFuse = isEdgeSolved(e) &&
			bgHasCachedRes &&
			bgCachedMountEpoch == currentMountEpoch &&
			bgLastSlipClean[e] &&
			bgLastMinEig[e] >= greenMinEigThresh(e) &&
			!edgeSuspectedSlip[e] &&
			!edgeVerifying[e]
		if (!canFuse) {
			System.arraycopy(uOnlineHat[e], 0, uHat[e], 0, 6)
			edgeMinEig[e] = edgeOnlineMinEig[e]
			return
		}
		val eigLv = max(0.0, edgeOnlineMinEig[e])
		val gBg = bgLastGBg[e]
		val uBg = bgLastUBg[e]
		val useRhs = edgeWarmTrusted[e] && bgLastHasRhs[e]
		val rhsBg = bgLastRhsBg[e]
		val isLegEdge = e in 2..5
		val wOnline = when {
			useRhs -> max(eigLv, WARM_LAMBDA)
			e == 0 -> max(eigLv, 15.0)
			isLegEdge -> max(eigLv, 20.0)
			else -> eigLv
		}
		// Anisotropic leg cap (Sec 16.2): cap max diagonal of (gBg * bgScale) <= 0.5 * eigLv when GREEN.
		val bgScale = if (isLegEdge && eigLv >= SIGMA_MIN_THRESH) {
			var maxDiag = bgLastMinEig[e]
			for (i in 0 until 6) {
				val d = gBg[i * 6 + i]
				if (d.isFinite() && d > maxDiag) maxDiag = d
			}
			if (maxDiag > 0.5 * eigLv) (0.5 * eigLv) / maxDiag else 1.0
		} else {
			1.0
		}
		if (solvePrecisionWeighted6(uOnlineHat[e], wOnline, uBg, gBg, useRhs, rhsBg, bgUClamped, bgScale)) {
			clampEdgeAnatomical(e, bgUClamped)
			System.arraycopy(bgUClamped, 0, uHat[e], 0, 6)
			edgeMinEig[e] = eigLv + bgLastMinEig[e] * bgScale
		} else {
			System.arraycopy(uOnlineHat[e], 0, uHat[e], 0, 6)
			edgeMinEig[e] = edgeOnlineMinEig[e]
		}
	}

	private fun solvePrecisionWeighted6(
		uOn: DoubleArray,
		wOn: Double,
		uBg: DoubleArray,
		gBg: DoubleArray,
		useRhs: Boolean,
		rhsBg: DoubleArray,
		out6: DoubleArray,
		bgScale: Double = 1.0,
	): Boolean {
		for (i in 0 until 6) {
			var rhsVal = wOn * uOn[i]
			val iOff = i * 6
			if (useRhs) {
				for (j in 0 until 6) {
					val gij = 0.5 * (gBg[iOff + j] + gBg[j * 6 + i]) * bgScale
					bgFuseMat6[iOff + j] = gij + if (i == j) (wOn + 1e-4) else 0.0
				}
				rhsVal += rhsBg[i] * bgScale
			} else {
				for (j in 0 until 6) {
					val gij = 0.5 * (gBg[iOff + j] + gBg[j * 6 + i]) * bgScale
					bgFuseMat6[iOff + j] = gij + if (i == j) (wOn + 1e-4) else 0.0
					rhsVal += gij * uBg[j]
				}
			}
			bgFuseRhs6[i] = rhsVal
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, bgFuseMat6, bgFuseRhs6, bgFuseSol6, bgFuseL6)) {
			return false
		}
		if (!isFiniteArray(bgFuseSol6, 6)) return false
		System.arraycopy(bgFuseSol6, 0, out6, 0, 6)
		return true
	}
}

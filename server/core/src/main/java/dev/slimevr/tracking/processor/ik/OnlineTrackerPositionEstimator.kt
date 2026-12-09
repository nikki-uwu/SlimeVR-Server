package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonProperty
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-math causal online 3D tracker position/offset estimation on each limb from raw motion.
 *
 * Uses exact variable-dt 4-pole critically-damped State-Variable Filtering (fc = 3.0 Hz)
 * on world-frame linear acceleration `a_world` and bone-aligned rotation matrices `R_adj`,
 * yielding phase-matched `a_f = H[a_world]` and `K_f = (s^2 H)[R_adj]`, plus `ah_f = (s^2 H)[p_hmd]`.
 *
 * Accumulates rate-invariant `dt`-weighted 6x6 Gram systems across active kinematic edges
 * (zero per-tick heap allocations) and solves at 1 Hz via 6x6 Cholesky/SVD + EigenDecomposition
 * GREEN/READY gating (quiet-calibrated BCLS debiasing, `minEig >= 40.0` on limbs,
 * `minEig >= 16.0` with `eig1 >= 22.0` and `eig3 >= 80.0` on torso edges, plus 10s stability `< 0.8 cm`).
 */
class OnlineTrackerPositionEstimator(
	private var onAllGreenPersist: ((Map<String, List<Double>>) -> Unit)? = null,
) {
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
		const val CHANNELS_PER_TRACKER = 12 // 3 accel + 9 rot matrix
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
		const val E0_DISTURB_COOLDOWN_S = 0.60
		const val E0_NON_UPRIGHT_WEIGHT = 0.25
		const val RESET_WARMUP_S = 1.5
		const val STALE_RECOVERY_WARMUP_S = 0.25
		const val MAX_DT_S = 0.15
		const val MAX_ACC_MPS2 = 35.0
		const val MAX_K_FROB = 250.0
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

		val ROLE_NAMES = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"L_THIGH",
			"R_THIGH",
			"L_SHIN",
			"R_SHIN",
			"L_UA",
			"R_UA",
		)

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
			fillAnatColdPriors(
				dst = priors,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				upperArmLen = upperArmLen,
				hipsWidth = hipsWidth,
				shouldersWidth = shouldersWidth,
			)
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

		private fun isEdgeActiveForTopology(
			e: Int,
			hasWaist: Boolean,
			hasLeftArm: Boolean,
			hasRightArm: Boolean,
		): Boolean = IkDefaults.isEdgeActiveForTopology(
			e = e,
			hasWaist = hasWaist,
			hasLeftArm = hasLeftArm,
			hasRightArm = hasRightArm,
			includeLoopChord = false,
		)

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

		private fun clampVec3Static(v: DoubleArray, off: Int, maxNorm: Double) = IkDefaults.clampVec3Norm(v, off, maxNorm)

		private fun clampEdgeAnatomicalStatic(
			e: Int,
			u: DoubleArray,
			lHp: Double,
			lCh: Double,
			lTh: Double,
			lSn: Double,
			lUa: Double,
		) = IkDefaults.clampEdgeAnatomical(
			e = e,
			u6 = u,
			boneHipLen = lHp,
			boneLCh = lCh,
			boneUpperLegLen = lTh,
			boneLowerLegLen = lSn,
			boneUpperArmLen = lUa,
			maxLeverM = MAX_LEVER_M,
			anatAxialFrac = ANAT_AXIAL_FRAC,
		)
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var warmStarted: Boolean = false
		private set

	@Volatile
	var hasCleanReset: Boolean = false
		private set

	private var lambdaPrior: Double = COLD_LAMBDA
	private var sessionLockedGreen: Boolean = false

	@Volatile
	private var autocalVerifiedMask: Int = 0
	private var persistedAllGreen: Boolean = false
	private var loggedPersistReject: Boolean = false

	// Upright + live-HMD Gram accumulation guard state (live & guarded replay)
	private var yStandRef: Double = 0.0
	private var yStandRefSamples: Int = 0
	private var activeSharedPosture: PostureAndStandingState? = null
	private var yStandStepDwellS: Double = 0.0
	private var yStandStepFrozenS: Double = 0.0
	private var yStandStepSumY: Double = 0.0
	private var yStandStepCount: Int = 0

	@Volatile
	private var externalHmdOffHead: Boolean = false

	@Volatile
	private var externalE0Disturbed: Boolean = false
	private var e0DisturbCooldownS: Double = 0.0

	internal fun getExternalHmdOffHeadForTest(): Boolean = externalHmdOffHead

	internal fun getExternalE0DisturbedForTest(): Boolean = externalE0Disturbed

	internal fun getE0DisturbCooldownSForTest(): Double = e0DisturbCooldownS
	private var hasHmdVelAnchor: Boolean = false
	private val hmdVelAnchorPos = DoubleArray(3)
	private val hmdVelAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var hmdVelAnchorClockS: Double = 0.0
	private var hmdSpdLatest: Double = 0.0
	private var hmdRotDegSLatest: Double = 0.0
	private var hasPrevHmdOmegaQ: Boolean = false
	private val prevHmdOmegaQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

	@Volatile
	var hmdInstOmegaDegS: Double = 0.0
		private set

	// SVF4 state for 9 trackers x 12 channels (108 doubles each, zero per-tick alloc)
	private val totalCh = NUM_TRACKERS * CHANNELS_PER_TRACKER
	private val xNow = DoubleArray(totalCh)
	private val xPrev = DoubleArray(totalCh)
	private val y1 = DoubleArray(totalCh)
	private val y2 = DoubleArray(totalCh)
	private val y3 = DoubleArray(totalCh)
	private val y4 = DoubleArray(totalCh)

	// SVF4 state for HMD position (3 channels -> ah_f = (s^2 H)[p_hmd])
	private val phPrev = DoubleArray(3)
	private val py1 = DoubleArray(3)
	private val py2 = DoubleArray(3)
	private val py3 = DoubleArray(3)
	private val py4 = DoubleArray(3)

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

	// Latest filtered outputs (reused by AutoHeadingRecovery)
	val aF = DoubleArray(NUM_TRACKERS * 3)
	val kF = DoubleArray(NUM_TRACKERS * 9)
	val rAdjLatest = DoubleArray(NUM_TRACKERS * 9)
	val ahF = DoubleArray(3)
	val pHmdLatest = DoubleArray(3)
	val aComCh = DoubleArray(3)
	val ahCom = DoubleArray(3)
	val kComCh = DoubleArray(9)

	@Volatile
	var svfValid: Boolean = false
		private set

	@Volatile
	var comValid: Boolean = false
		private set

	private var svfInitialized: Boolean = false
	private var warmupRemainingS: Double = RESET_WARMUP_S
	private var comWarmupRemainingS: Double = COM_WARMUP_S
	private var staleHoldDtS: Double = 0.0
	private var auxE8PostLockRemainingS: Double = AUX_E8_POST_LOCK_GRACE_S
	private var lastTickNs: Long = 0L
	private var elapsedS: Double = 0.0
	private var nextSolveAtS: Double = 1.0

	var tAccumS: Double = 0.0
		private set
	var nUpdates: Long = 0L
		private set

	// Per-edge 6x6 Gram matrices, rhs, nominal/active prior, solved u_hat (0..7 standard + 8 direct HIP->CHEST when WAIST absent)
	private val totalEdges = IkDefaults.TOTAL_EDGE_SLOTS
	private val gram = Array(totalEdges) { DoubleArray(36) }
	private val rhs = Array(totalEdges) { DoubleArray(6) }
	private val uNominal = Array(totalEdges) { DoubleArray(6) }
	private val uMinimax = Array(totalEdges) { DoubleArray(6) }
	private val uPrior = Array(totalEdges) { DoubleArray(6) }
	private val uOnlineHat = Array(totalEdges) { DoubleArray(6) }
	private val uHat = Array(totalEdges) { DoubleArray(6) }
	private val uHeadingArmOnlineHat = Array(2) { DoubleArray(6) }
	private val uHeadingArmHat = Array(2) { DoubleArray(6) }
	private val armGram = Array(2) { DoubleArray(36) }
	private val armRhs = Array(2) { DoubleArray(6) }
	private val armWeightedDt = DoubleArray(2)
	private var lastUseAnatColdPriors: Boolean = true
	private val edgeLambda = DoubleArray(totalEdges) { COLD_LAMBDA }
	private val edgeGreen = BooleanArray(totalEdges)
	private val edgeOnlineMinEig = DoubleArray(totalEdges)
	private val edgeMinEig = DoubleArray(totalEdges)
	private val edgeStabCm = DoubleArray(totalEdges) { 999.0 }

	// Background Reference Estimator strap fusion state & zero-alloc scratch (raw unmounted r_adj frame)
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

	// Wave 4B M4a: 2-window disjoint pure-window strap re-anchor state (`E0..E5` only, `0 B/tick`)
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

	// Lightweight post-GREEN multi-bout slip monitor state (zero per-tick heap allocations)
	private val slipSumY2 = DoubleArray(totalEdges)
	private val slipExcS = DoubleArray(totalEdges)
	private val slipBadBouts = IntArray(totalEdges)
	private val slipLastBoutClockS = DoubleArray(totalEdges) { -1e9 }
	private val edgeSuspectedSlip = BooleanArray(totalEdges)

	// Bout-local 2D horizontal yaw-invariant sufficient statistics for locked slip monitor & verification (mutually exclusive)
	private val boutPpp = Array(totalEdges) { DoubleArray(16) }
	private val boutPcc = Array(totalEdges) { DoubleArray(16) }
	private val boutBy = Array(totalEdges) { DoubleArray(16) }
	private val boutBxz = Array(totalEdges) { DoubleArray(16) }
	private val boutBjxz = Array(totalEdges) { DoubleArray(16) }

	// Coherence-gated rolling 2D parent-child yaw alignment active during post-slip / post-verify-fail re-learning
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

	// Per-slot RF-dropout hold/warmup tracking so a single stale/offline/optical/quarantined tracker
	// isolates ONLY its own slot and incident edges without collapsing healthy edges or CoM.
	private val slotStaleHoldDtS = DoubleArray(NUM_TRACKERS)
	private val slotWarmupRemainingS = DoubleArray(NUM_TRACKERS)
	private val slotInitialized = BooleanArray(NUM_TRACKERS)
	private val slotMaxAgeMs = DoubleArray(NUM_TRACKERS) { MAX_AGE_MS }
	private val slotFreshScratch = BooleanArray(NUM_TRACKERS)
	private val slotUsableScratch = BooleanArray(NUM_TRACKERS)
	private val slotExcludedFromRigStale = BooleanArray(NUM_TRACKERS)
	private var hmdMaxAgeMs: Double = MAX_AGE_MS
	private var hmdStaleHoldDtS: Double = 0.0
	private var hmdWarmupRemainingS: Double = 0.0
	private var hmdSvfInitialized: Boolean = false
	private var comStaleHoldDtS: Double = 0.0
	private var comInitialized: Boolean = false

	/** 10-bit mask: bits 0..8 = SVF4-usable IMU slots, bit 9 = SVF4-usable HMD. */
	@Volatile
	var svfUsableSlotMask: Int = 0
		private set

	// CHEST->HEAD 3x3 Gram for AutoHeadingRecovery room anchor
	private val gramCh = DoubleArray(9)
	private val rhsCh = DoubleArray(3)
	private val uChPrior = doubleArrayOf(0.0, 0.329, 0.0)
	val uChHat = doubleArrayOf(0.0, 0.329, 0.0)

	// Synchronized heading snapshot for concurrent AutoHeadingRecovery worker reads
	private val headingSnapshotLock = Any()
	private val headingEdgesSnap = Array(totalEdges) { DoubleArray(6) }
	private val uChSnap = doubleArrayOf(0.0, 0.329, 0.0)
	private val snapshotEdgeMinEigIfNotSlip = DoubleArray(totalEdges)

	// Per-slot last observed TrackerResetsHandler.mountRotFix quaternion (x,y,z,w) for frame-exact uHat transport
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

	// Scratch arrays (zero per-tick and 1 Hz solve heap allocations)
	private val aEdge = DoubleArray(18) // 3x6 row-major
	private val yEdge = DoubleArray(3)
	private val rEdge = DoubleArray(3)
	private val solveMat6Flat = DoubleArray(36)
	private val solveL6Flat = DoubleArray(36)
	private val solveX6 = DoubleArray(6)
	private val solveRhs6 = DoubleArray(6)
	private val solveMat3Flat = DoubleArray(9)
	private val solveL3Flat = DoubleArray(9)
	private val solveX3 = DoubleArray(3)
	private val solveRhs3 = DoubleArray(3)
	private val ageScratch = DoubleArray(NUM_TRACKERS)
	private val kFrob = DoubleArray(NUM_TRACKERS)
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

	// Bone lengths for anatomical axial bounds & Cauchy-4 edge scale (updated by setNominalPriors)
	private var boneHipLen: Double = 0.04
	private var boneLCh: Double = 0.40
	private var boneWaistLen: Double = 0.18
	private var boneUpperLegLen: Double = 0.42
	private var boneLowerLegLen: Double = 0.50
	private var boneUpperArmLen: Double = 0.30
	private var headShiftM: Double = 0.10
	private var neckLengthM: Double = 0.10
	private val pHmdSvf = DoubleArray(3)
	private val rHmdScratch = DoubleArray(9)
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

	internal fun refreshSnapshot(): StrapSnapshot {
		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
	}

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

	// =========================================================================
	// 1. Configuration, Anatomical Priors & Warm-Start Persistence
	// =========================================================================

	fun setPersistCallback(cb: ((Map<String, List<Double>>) -> Unit)?) {
		onAllGreenPersist = cb
	}

	/** Sets HMD-to-head (`HEAD`) and neck (`NECK`) bone offsets so SVF4 tracks the cervical neck base. */
	fun setHeadNeckOffsets(headShift: Double, neckLength: Double) {
		headShiftM = max(0.0, headShift)
		neckLengthM = max(0.0, neckLength)
	}

	@JvmOverloads
	fun setNominalPriorsFromSkeleton(skeleton: HumanSkeleton, useAnatomicalColdPriors: Boolean = true) {
		val hpm = skeleton.humanPoseManager
		setHeadNeckOffsets(
			headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
		)
		val hasPelvis = (skeleton.hipTracker != null || skeleton.waistTracker != null)
		val hasChest = (skeleton.chestTracker != null || skeleton.upperChestTracker != null)
		val hasLegs = (
			skeleton.leftUpperLegTracker != null &&
				skeleton.rightUpperLegTracker != null &&
				skeleton.leftLowerLegTracker != null &&
				skeleton.rightLowerLegTracker != null
			)
		if (hasPelvis && hasChest && hasLegs) {
			val hipLive = IkDefaults.liveTracker(skeleton.hipTracker)
			val waistLive = IkDefaults.liveTracker(skeleton.waistTracker)
			hasWaist = (hipLive != null && waistLive != null)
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
		fillNominal50Priors(
			dst = uMinimax,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			upperArmLen = upperArmLen,
			hipsWidth = hipsWidth,
			shouldersWidth = shouldersWidth,
		)
		if (useAnatomicalColdPriors) {
			fillAnatColdPriors(
				dst = uNominal,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				upperArmLen = upperArmLen,
				hipsWidth = hipsWidth,
				shouldersWidth = shouldersWidth,
			)
		} else {
			for (e in 0 until totalEdges) {
				System.arraycopy(uMinimax[e], 0, uNominal[e], 0, 6)
			}
		}
		uChPrior[0] = 0.0
		uChPrior[1] = max(0.14, boneLCh * 0.45)
		uChPrior[2] = 0.0
		var updatedAny = false
		for (e in 0 until totalEdges) {
			if (!warmStarted && !edgeGreen[e] && !edgeVerifying[e] && !edgeVerifiedLock[e]) {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				if (e == 6 || e == 7) {
					System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[e - 6], 0, 6)
					System.arraycopy(uMinimax[e], 0, uHeadingArmHat[e - 6], 0, 6)
				}
				updatedAny = true
			}
		}
		if (!warmStarted) {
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
		// Check radial (XZ) and axial (Y) deviations separately so realistic straps anywhere along
		// [0.10*L, 0.95*L] are accepted while radial YAML outliers are still rejected.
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

	private fun applyWarmStartEdges(
		savedOffsets: Map<String, List<Double>>,
		edgeOk: BooleanArray,
		loadedCount: Int,
	) {
		edgeWarmTrusted.fill(false)
		edgeKeptInLastMerge.fill(false)
		for (ed in ALL_EDGES) {
			val e = ed.index
			val vals = if (edgeOk[e]) savedOffsets[ed.name] else null
			if (vals != null && vals.size == 6) {
				for (i in 0 until 6) {
					uPrior[e][i] = vals[i]
					uOnlineHat[e][i] = vals[i]
					uHat[e][i] = vals[i]
				}
				edgeLambda[e] = WARM_LAMBDA
				edgeWarmTrusted[e] = true
				if (e == 6 || e == 7) {
					val aIdx = e - 6
					System.arraycopy(uHat[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
					System.arraycopy(uHat[e], 0, uHeadingArmHat[aIdx], 0, 6)
					armGram[aIdx].fill(0.0)
					armRhs[aIdx].fill(0.0)
					armWeightedDt[aIdx] = 0.0
				}
			} else {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				if (e == 6 || e == 7) {
					val aIdx = e - 6
					System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
					System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
					armGram[aIdx].fill(0.0)
					armRhs[aIdx].fill(0.0)
					armWeightedDt[aIdx] = 0.0
				}
				edgeLambda[e] = COLD_LAMBDA
			}
			edgeGreen[e] = false
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
			verSumY2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			resetSlipStateForEdge(e)
			resetEdgeYawAlign(e)
		}
		warmStarted = loadedCount > 0
		lambdaPrior = if (loadedCount > 0) WARM_LAMBDA else COLD_LAMBDA
		sessionLockedGreen = false
		autocalVerifiedMask = 0
		clearM4aState()
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	fun loadWarmStart(savedOffsets: Map<String, List<Double>>): Boolean {
		if (!IkHeadingConfigManager.isValidSavedStrapOffsets(savedOffsets)) {
			return false
		}
		val edgeOk = BooleanArray(totalEdges)
		var loadedCount = 0
		for (ed in ALL_EDGES) {
			val e = ed.index
			val vals = savedOffsets[ed.name] ?: continue
			if (isEdgeWithinNominalDev(e, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])) {
				edgeOk[e] = true
				loadedCount++
			}
		}
		if (loadedCount == 0) {
			return false
		}
		applyWarmStartEdges(savedOffsets, edgeOk, loadedCount)
		return true
	}

	/**
	 * Validates and loads each edge independently against finite, norm `<= 0.45 m`, radial `<= 0.30 m`,
	 * anatomical signs, and per-edge deviation vs `uNominal`, falling invalid/missing edges back to `uNominal`.
	 */
	fun loadWarmStartPerEdgeGuarded(savedOffsets: Map<String, List<Double>>): Int {
		val edgeOk = BooleanArray(totalEdges)
		var loadedCount = 0
		for (ed in ALL_EDGES) {
			val e = ed.index
			val vals = savedOffsets[ed.name] ?: continue
			if (vals.size != 6) continue
			if (isValidSingleEdgeGeometry(e, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]) &&
				isEdgeWithinNominalDev(e, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
			) {
				edgeOk[e] = true
				loadedCount++
			}
		}
		applyWarmStartEdges(savedOffsets, edgeOk, loadedCount)
		return loadedCount
	}

	@JvmOverloads
	fun loadWarmStartDoubleArrays(
		savedOffsets: Map<String, DoubleArray>,
		strapGamma: DoubleArray? = null,
		skeleton: HumanSkeleton? = null,
		allowKeepMask: BooleanArray? = null,
		verifiedMask: Int = 0,
		shiftedMask: Int = 0,
	): Int {
		if (strapGamma != null || verifiedMask != 0 || shiftedMask != 0) {
			return mergeWarmStartPerEdgeGuarded(
				savedOffsets = savedOffsets,
				strapGamma = strapGamma,
				skeleton = skeleton,
				allowKeepMask = allowKeepMask,
				verifiedMask = verifiedMask,
				shiftedMask = shiftedMask,
			)
		}
		val asLists = LinkedHashMap<String, List<Double>>(savedOffsets.size)
		for ((k, v) in savedOffsets) {
			asLists[k] = v.toList()
		}
		return loadWarmStartPerEdgeGuarded(asLists)
	}

	private fun resetEdgeCold(e: Int) {
		gram[e].fill(0.0)
		rhs[e].fill(0.0)
		edgeWeightedDt[e] = 0.0
		edgeLambda[e] = COLD_LAMBDA
		edgeGreen[e] = false
		edgeVerifying[e] = false
		edgeVerifiedLock[e] = false
		edgeWarmTrusted[e] = false
		edgeKeptInLastMerge[e] = false
		edgeOnlineMinEig[e] = 0.0
		edgeMinEig[e] = 0.0
		edgeStabCm[e] = 999.0
		bgLastSlipClean[e] = false
		bgLastHasRhs[e] = false
		bgLastMinEig[e] = 0.0
		bgHasPrevU[e] = false
		if (e in 0 until M4A_EDGE_COUNT) {
			m4aHasPending[e] = false
			m4aPendingT1Sec[e] = 0.0
			m4aPendingDv[e].fill(0.0)
		}
		verSumY2[e] = 0.0
		verExcS[e] = 0.0
		verNextEigCheckS[e] = 0.0
		lastVerifyRelRms[e] = Double.NaN
		lastVerifyDuM[e] = Double.NaN
		lastVerifyMinEig[e] = Double.NaN
		resetSlipStateForEdge(e)
		resetEdgeYawAlign(e)
		System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
		System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
		System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
		if (e == 6 || e == 7) {
			val aIdx = e - 6
			armGram[aIdx].fill(0.0)
			armRhs[aIdx].fill(0.0)
			armWeightedDt[aIdx] = 0.0
			System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
			System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
		}
	}

	private fun applyVerifiedEdgeInMerge(e: Int, t6: DoubleArray) {
		edgeKeptInLastMerge[e] = true
		System.arraycopy(t6, 0, uPrior[e], 0, 6)
		System.arraycopy(t6, 0, uOnlineHat[e], 0, 6)
		System.arraycopy(t6, 0, uHat[e], 0, 6)
		if (e == 6 || e == 7) {
			val aIdx = e - 6
			System.arraycopy(t6, 0, uHeadingArmOnlineHat[aIdx], 0, 6)
			System.arraycopy(t6, 0, uHeadingArmHat[aIdx], 0, 6)
			armGram[aIdx].fill(0.0)
			armRhs[aIdx].fill(0.0)
			armWeightedDt[aIdx] = 0.0
		}
		gram[e].fill(0.0)
		rhs[e].fill(0.0)
		edgeWeightedDt[e] = 0.0
		edgeLambda[e] = WARM_LAMBDA
		edgeStabCm[e] = 0.0
		val meVal = max(edgeOnlineMinEig[e], greenMinEigThresh(e))
		edgeOnlineMinEig[e] = meVal
		edgeMinEig[e] = meVal
		edgeWarmTrusted[e] = true
		edgeGreen[e] = true
		edgeVerifying[e] = false
		edgeVerifiedLock[e] = true
		verSumY2[e] = 0.0
		verExcS[e] = 0.0
		verNextEigCheckS[e] = 0.0
		lastVerifyRelRms[e] = Double.NaN
		lastVerifyDuM[e] = Double.NaN
		lastVerifyMinEig[e] = Double.NaN
		resetSlipStateForEdge(e)
		resetEdgeYawAlign(e)
	}

	/**
	 * Per-edge guarded warm-start merge gated by Wave 3 [strapGamma] and Rao-score verification masks.
	 *
	 * - Edges in [shiftedMask] (and not in [verifiedMask]) reject stale priors and reset cold.
	 * - Edges in [verifiedMask] load resolved (or transported trusted) straps, lock GREEN with
	 *   `edgeVerifying = false` / `edgeVerifiedLock = true`, and latch into `autocalVerifiedMask`
	 *   for one-shot preservation across the immediately following [onMountingOrFullReset].
	 * - Other trusted edges with `strapGamma[e] < STRAP_GAMMA_OVERWRITE_THRESH` (0.65) keep their
	 *   existing learned strap (transported by `R_new^-1 * R_old` when [skeleton] has mounted `R_right`)
	 *   and arm `edgeVerifying` instead of being overwritten by a weak Auto-Mount solve.
	 */
	@JvmOverloads
	fun mergeWarmStartPerEdgeGuarded(
		savedOffsets: Map<String, DoubleArray>?,
		strapGamma: DoubleArray?,
		skeleton: HumanSkeleton? = null,
		allowKeepMask: BooleanArray? = null,
		verifiedMask: Int = 0,
		shiftedMask: Int = 0,
	): Int {
		if (strapGamma == null && verifiedMask == 0 && shiftedMask == 0) {
			return loadWarmStartDoubleArrays(savedOffsets ?: emptyMap())
		}
		edgeKeptInLastMerge.fill(false)
		if (skeleton != null) {
			computeMountRotFixDeltas(skeleton)
		} else {
			mountDeltaDeg.fill(0.0)
			mountDeltaValid.fill(false)
		}

		val t6 = DoubleArray(6)
		val a6 = DoubleArray(6)
		var loadedCount = 0
		var anyKept = false
		var latchedVmask = 0

		for (ed in ALL_EDGES) {
			val e = ed.index
			val ps = ed.parent
			val cs = ed.child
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
				var okVer = false
				if (vCand != null &&
					vCand.size == 6 &&
					isValidSingleEdgeGeometry(e, vCand[0], vCand[1], vCand[2], vCand[3], vCand[4], vCand[5]) &&
					isEdgeWithinNominalDev(e, vCand[0], vCand[1], vCand[2], vCand[3], vCand[4], vCand[5])
				) {
					System.arraycopy(vCand, 0, t6, 0, 6)
					okVer = true
				}
				if (!okVer && wasTrusted && canKeep) {
					val dp = if (skeleton != null && mountDeltaValid[ps]) mountDeltaDeg[ps] else 0.0
					val dc = if (skeleton != null && mountDeltaValid[cs]) mountDeltaDeg[cs] else 0.0
					val maxD = max(dp, dc)
					if (maxD <= MOUNT_ROT_APPLY_MIN_DEG) {
						System.arraycopy(uHat[e], 0, t6, 0, 6)
						okVer = isValidSingleEdgeGeometry(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5])
					} else if (maxD <= MOUNT_ROT_INVALIDATE_DEG) {
						System.arraycopy(uHat[e], 0, t6, 0, 6)
						if (dp > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, ps * 9, t6, 0)
						if (dc > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, cs * 9, t6, 3)
						okVer = isValidSingleEdgeGeometry(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5]) &&
							isEdgeWithinNominalDev(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5])
					}
				}
				if (okVer) {
					anyKept = true
					loadedCount++
					latchedVmask = latchedVmask or (1 shl e)
					applyVerifiedEdgeInMerge(e, t6)
					continue
				}
			}

			var kept = false
			if (wasTrusted && canKeep && gamE < STRAP_GAMMA_OVERWRITE_THRESH) {
				val dp = if (skeleton != null && mountDeltaValid[ps]) mountDeltaDeg[ps] else 0.0
				val dc = if (skeleton != null && mountDeltaValid[cs]) mountDeltaDeg[cs] else 0.0
				val maxD = max(dp, dc)
				val okKeep = when {
					maxD <= MOUNT_ROT_APPLY_MIN_DEG -> {
						System.arraycopy(uHat[e], 0, t6, 0, 6)
						isValidSingleEdgeGeometry(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5])
					}

					maxD <= MOUNT_ROT_INVALIDATE_DEG -> {
						System.arraycopy(uHat[e], 0, t6, 0, 6)
						if (dp > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, ps * 9, t6, 0)
						if (dc > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, cs * 9, t6, 3)
						isValidSingleEdgeGeometry(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5]) &&
							isEdgeWithinNominalDev(e, t6[0], t6[1], t6[2], t6[3], t6[4], t6[5])
					}

					else -> false
				}
				if (okKeep) {
					kept = true
					anyKept = true
					edgeKeptInLastMerge[e] = true
					loadedCount++
					System.arraycopy(t6, 0, uPrior[e], 0, 6)
					System.arraycopy(t6, 0, uOnlineHat[e], 0, 6)
					System.arraycopy(t6, 0, uHat[e], 0, 6)
					if (e == 6 || e == 7) {
						val aIdx = e - 6
						if (edgeWarmTrusted[e] || maxD <= MOUNT_ROT_APPLY_MIN_DEG) {
							System.arraycopy(t6, 0, uHeadingArmOnlineHat[aIdx], 0, 6)
							System.arraycopy(t6, 0, uHeadingArmHat[aIdx], 0, 6)
						} else {
							System.arraycopy(uHeadingArmHat[aIdx], 0, a6, 0, 6)
							if (dp > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, ps * 9, a6, 0)
							if (dc > MOUNT_ROT_APPLY_MIN_DEG) rotateVec3InPlace(mountDeltaMat9, cs * 9, a6, 3)
							if (isValidSingleEdgeGeometry(e, a6[0], a6[1], a6[2], a6[3], a6[4], a6[5]) &&
								isEdgeWithinNominalDev(e, a6[0], a6[1], a6[2], a6[3], a6[4], a6[5])
							) {
								System.arraycopy(a6, 0, uHeadingArmOnlineHat[aIdx], 0, 6)
								System.arraycopy(a6, 0, uHeadingArmHat[aIdx], 0, 6)
							} else {
								System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
								System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
							}
						}
						armGram[aIdx].fill(0.0)
						armRhs[aIdx].fill(0.0)
						armWeightedDt[aIdx] = 0.0
					}
					gram[e].fill(0.0)
					rhs[e].fill(0.0)
					edgeWeightedDt[e] = 0.0
					edgeLambda[e] = WARM_LAMBDA
					edgeStabCm[e] = 0.0
					val meVal = max(edgeOnlineMinEig[e], greenMinEigThresh(e))
					edgeOnlineMinEig[e] = meVal
					edgeMinEig[e] = meVal
					edgeWarmTrusted[e] = true
					edgeGreen[e] = true
					edgeVerifying[e] = true
					edgeVerifiedLock[e] = false
					verSumY2[e] = 0.0
					verExcS[e] = 0.0
					verNextEigCheckS[e] = 0.0
					lastVerifyRelRms[e] = Double.NaN
					lastVerifyDuM[e] = Double.NaN
					lastVerifyMinEig[e] = Double.NaN
					resetSlipStateForEdge(e)
					resetEdgeYawAlign(e)
				}
			}

			if (kept) continue

			val vals = savedOffsets?.get(ed.name)
			val useV = vals != null &&
				vals.size == 6 &&
				isValidSingleEdgeGeometry(e, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]) &&
				isEdgeWithinNominalDev(e, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
			if (useV) {
				System.arraycopy(vals, 0, uPrior[e], 0, 6)
				System.arraycopy(vals, 0, uOnlineHat[e], 0, 6)
				System.arraycopy(vals, 0, uHat[e], 0, 6)
				edgeLambda[e] = WARM_LAMBDA
				edgeWarmTrusted[e] = true
				loadedCount++
			} else {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				edgeLambda[e] = COLD_LAMBDA
				edgeWarmTrusted[e] = false
			}
			if (e == 6 || e == 7) {
				val aIdx = e - 6
				val srcArm = if (useV) uHat[e] else uMinimax[e]
				System.arraycopy(srcArm, 0, uHeadingArmOnlineHat[aIdx], 0, 6)
				System.arraycopy(srcArm, 0, uHeadingArmHat[aIdx], 0, 6)
				armGram[aIdx].fill(0.0)
				armRhs[aIdx].fill(0.0)
				armWeightedDt[aIdx] = 0.0
			}
			gram[e].fill(0.0)
			rhs[e].fill(0.0)
			edgeWeightedDt[e] = 0.0
			edgeGreen[e] = false
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
			verSumY2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			resetSlipStateForEdge(e)
			resetEdgeYawAlign(e)
		}

		autocalVerifiedMask = latchedVmask
		if (latchedVmask != 0) {
			var allVerLocked = true
			var anyActive = false
			for (e in 0 until totalEdges) {
				if (isEdgeActive(e)) {
					anyActive = true
					if (!(edgeGreen[e] && !edgeVerifying[e] && edgeVerifiedLock[e])) {
						allVerLocked = false
						break
					}
				}
			}
			sessionLockedGreen = anyActive && allVerLocked
		} else {
			sessionLockedGreen = false
		}

		if (skeleton != null) {
			val chD = if (mountDeltaValid[2]) mountDeltaDeg[2] else 0.0
			if (anyKept && chD > MOUNT_ROT_APPLY_MIN_DEG) {
				gramCh.fill(0.0)
				rhsCh.fill(0.0)
				System.arraycopy(uChHat, 0, solveX3, 0, 3)
				rotateVec3InPlace(mountDeltaMat9, 2 * 9, solveX3, 0)
				val chNorm = sqrt(solveX3[0] * solveX3[0] + solveX3[1] * solveX3[1] + solveX3[2] * solveX3[2])
				if (chD <= MOUNT_ROT_INVALIDATE_DEG && chNorm.isFinite() && chNorm <= MAX_LEVER_M && solveX3[1] >= 0.05) {
					System.arraycopy(solveX3, 0, uChHat, 0, 3)
				} else {
					System.arraycopy(uChPrior, 0, uChHat, 0, 3)
				}
			}
			captureCurrentMountRotFix(skeleton)
		}

		warmStarted = loadedCount > 0
		lambdaPrior = if (loadedCount > 0) WARM_LAMBDA else COLD_LAMBDA
		clearM4aState()
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
		return loadedCount
	}

	fun exportOffsetsMap(): Map<String, List<Double>> {
		val out = LinkedHashMap<String, List<Double>>(activeEdgeCount())
		for (ed in ALL_EDGES) {
			if (isEdgeActive(ed.index)) {
				out[ed.name] = uHat[ed.index].toList()
			}
		}
		return out
	}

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
		// Require dynamic horizontal excitation (> 0.40 m/s^2) on both endpoints so sensor bias/sway never drifts alignment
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
			// Engage for coherent horizontal drift > 12 deg (cos < 0.97815) during re-learn; release < 6 deg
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

	private fun resetSlipStateForEdge(e: Int) {
		slipSumY2[e] = 0.0
		slipExcS[e] = 0.0
		slipBadBouts[e] = 0
		slipLastBoutClockS[e] = -1e9
		edgeSuspectedSlip[e] = false
		clearEdgeBoutStats(e)
	}

	fun copyEdgeU(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
	}

	/**
	 * Returns minimax [uMinimax] on completely unexcited cold edges, smoothly blending to [uHat]
	 * once real dynamic motion begins adapting the edge (`edgeMinEig` & `edgeWeightedDt`), so cold
	 * sessions avoid off-axis prior false damping while partially learned edges do not revert to nominal.
	 */
	fun copyEdgeUForDisturbanceFilter(edgeIndex: Int, dst6: DoubleArray) {
		if (edgeGreen[edgeIndex] || edgeWarmTrusted[edgeIndex]) {
			System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
			return
		}
		if (!hasCleanReset) {
			System.arraycopy(uMinimax[edgeIndex], 0, dst6, 0, 6)
			return
		}
		val wEig = ((edgeMinEig[edgeIndex] - 2.0) / 8.0).coerceIn(0.0, 1.0)
		val wDt = ((edgeWeightedDt[edgeIndex] - 1.0) / 2.0).coerceIn(0.0, 1.0)
		val alpha = min(wEig, wDt)
		if (alpha <= 0.0) {
			System.arraycopy(uMinimax[edgeIndex], 0, dst6, 0, 6)
			return
		}
		if (alpha >= 1.0) {
			System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
			return
		}
		val nom = uMinimax[edgeIndex]
		val hat = uHat[edgeIndex]
		val oneMinusAlpha = 1.0 - alpha
		for (i in 0 until 6) {
			dst6[i] = oneMinusAlpha * nom[i] + alpha * hat[i]
		}
	}

	/**
	 * Returns [uHat] for torso/legs and warm-trusted upper arms, and centerline-prior [uHeadingArmHat]
	 * on cold-started upper arms (6, 7) to avoid radial `anat_cold` bias while adapting smoothly.
	 */
	fun copyEdgeUForHeading(edgeIndex: Int, dst6: DoubleArray) {
		if ((edgeIndex == 6 || edgeIndex == 7) && !edgeWarmTrusted[edgeIndex]) {
			System.arraycopy(uHeadingArmHat[edgeIndex - 6], 0, dst6, 0, 6)
			return
		}
		System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
	}

	private fun publishHeadingSnapshot() {
		synchronized(headingSnapshotLock) {
			for (e in 0 until totalEdges) {
				val src = if ((e == 6 || e == 7) && !edgeWarmTrusted[e]) uHeadingArmHat[e - 6] else uHat[e]
				System.arraycopy(src, 0, headingEdgesSnap[e], 0, 6)
				val me = edgeMinEig[e]
				snapshotEdgeMinEigIfNotSlip[e] = if (edgeSuspectedSlip[e] || !me.isFinite() || me <= 0.0) 0.0 else me
			}
			System.arraycopy(uChHat, 0, uChSnap, 0, 3)
		}
	}

	/** Thread-safe atomic copy of active heading lever edges and CHEST->HEAD vector. */
	fun copyHeadingSnapshot(dstEdges6: Array<DoubleArray>, dstUCh3: DoubleArray) {
		synchronized(headingSnapshotLock) {
			val edgeCount = min(dstEdges6.size, totalEdges)
			for (e in 0 until edgeCount) {
				System.arraycopy(headingEdgesSnap[e], 0, dstEdges6[e], 0, 6)
			}
			val chLen = min(dstUCh3.size, 3)
			if (chLen > 0) {
				System.arraycopy(uChSnap, 0, dstUCh3, 0, chLen)
			}
		}
	}

	/**
	 * Thread-safe, zero-allocation copy of per-edge `edgeMinEig` (`0.0` when suspected-slip,
	 * non-finite, or `<= 0.0`) captured atomically under [headingSnapshotLock].
	 */
	fun copyEdgeMinEigIfNotSlipSnapshot(out: DoubleArray) {
		synchronized(headingSnapshotLock) {
			val n = min(out.size, snapshotEdgeMinEigIfNotSlip.size)
			if (n > 0) {
				System.arraycopy(snapshotEdgeMinEigIfNotSlip, 0, out, 0, n)
			}
			for (e in n until out.size) {
				out[e] = 0.0
			}
		}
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

	/**
	 * Zero-allocation copy of per-edge fused min eigenvalue for edges that are GREEN and not
	 * suspected-slip (`0.0` otherwise), used by [AutoHeadingRecovery] `effMe` strap certainty gating.
	 */
	fun copyOnlineGreenMinEig9(dst9: DoubleArray) {
		val n = min(dst9.size, totalEdges)
		for (e in 0 until n) {
			dst9[e] = if (edgeGreen[e] && !edgeSuspectedSlip[e]) edgeMinEig[e] else 0.0
		}
	}

	fun getAutoCalVerifiedMask(): Int = autocalVerifiedMask

	/**
	 * Zero-allocation copy of cached `R_right` mount quaternions (`[qx, qy, qz, qw]` per slot, 36 doubles).
	 */
	fun copyLastMountRotQ4(dst36: DoubleArray) {
		val n = min(dst36.size, lastMountRotFixQ4.size)
		System.arraycopy(lastMountRotFixQ4, 0, dst36, 0, n)
	}

	/**
	 * Zero-allocation copy of per-slot `hasLastMountRotFix` flags (9 booleans).
	 */
	fun copyHasMountFlags(dst9: BooleanArray) {
		val n = min(dst9.size, hasLastMountRotFix.size)
		System.arraycopy(hasLastMountRotFix, 0, dst9, 0, n)
	}

	fun anyActiveEdgeVerifying(): Boolean {
		for (e in 0 until totalEdges) {
			if (isEdgeActive(e) && edgeVerifying[e]) return true
		}
		return false
	}

	fun isEdgeActive(e: Int): Boolean = isEdgeActiveForTopology(e, hasWaist, hasLeftArm, hasRightArm)

	/**
	 * All kinematic edges solved online: activates direct `HIP->CHEST` (`E8`) as an auxiliary loop chord
	 * even when `WAIST` is connected (`7T`/`9T`), without altering [isEdgeActive] `8/8` / YAML / reporting parity.
	 */
	fun isEdgeSolved(e: Int): Boolean = when (e) {
		IkDefaults.EDGE_HIP_CHEST_DIRECT -> true
		else -> isEdgeActive(e)
	}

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

	fun isAllGreen(): Boolean = nGreenEdges() == activeEdgeCount()

	/**
	 * Returns true iff all active torso and leg edges (`E0..E5`, `E8` per active topology, excluding optional
	 * upper-arm edges `E6`/`E7`) are GREEN and not currently pending verification (`!edgeVerifying`).
	 * Used by [AutoHeadingRecovery] `strapAllGreen` so a resting or disconnected arm tracker never degrades
	 * torso/leg heading fusion while unverified polarity/re-mount priors do not suppress `TinyOri`.
	 */
	fun isTorsoLegAllGreen(): Boolean {
		for (e in 0 until totalEdges) {
			if (e == 6 || e == 7) continue
			if (isEdgeActive(e) && (!edgeGreen[e] || edgeVerifying[e])) return false
		}
		return true
	}

	fun isLockedGreen(): Boolean = sessionLockedGreen && isAllGreen() && !anyActiveEdgeVerifying()

	internal fun getExpectedEyeHeightM(): Double = (boneUpperLegLen + boneLowerLegLen + boneHipLen + boneWaistLen + boneLCh + neckLengthM + 0.02).coerceIn(1.10, 2.20)

	internal fun getYStandRefForTest(): Double = yStandRef

	internal fun getEdgeOnlineMinEigForTest(edgeIndex: Int): Double = edgeOnlineMinEig[edgeIndex]

	internal fun isEdgeVerifiedLockForTest(edgeIndex: Int): Boolean = edgeVerifiedLock[edgeIndex]

	internal fun isColdYawAlignActiveForTest(edgeIndex: Int): Boolean = coldYawAlignActive[edgeIndex]

	internal fun getEdgeWeightedDtForTest(edgeIndex: Int): Double = edgeWeightedDt[edgeIndex]

	internal fun getEdgeGramMaxAbsForTest(edgeIndex: Int): Double {
		var m = 0.0
		for (v in gram[edgeIndex]) {
			val a = abs(v)
			if (a > m) m = a
		}
		return m
	}

	internal fun getEdgeRhsMaxAbsForTest(edgeIndex: Int): Double {
		var m = 0.0
		for (v in rhs[edgeIndex]) {
			val a = abs(v)
			if (a > m) m = a
		}
		return m
	}

	internal fun getBgLastHasRhsForTest(edgeIndex: Int): Boolean = bgLastHasRhs[edgeIndex]

	internal fun copyNominalUForTest(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uNominal[edgeIndex], 0, dst6, 0, 6)
	}

	internal fun seedDirtyEdgeAccumForTest(edgeIndex: Int, gramVal: Double, rhsVal: Double, wdtVal: Double, bgDirty: Boolean) {
		gram[edgeIndex].fill(gramVal)
		rhs[edgeIndex].fill(rhsVal)
		edgeWeightedDt[edgeIndex] = wdtVal
		bgLastSlipClean[edgeIndex] = bgDirty
		bgLastHasRhs[edgeIndex] = bgDirty
		bgHasPrevU[edgeIndex] = bgDirty
	}

	internal fun evalBoutInnovationForTest(e: Int, minY2: Double, bPpp16: DoubleArray, bPcc16: DoubleArray): Double {
		clearEdgeBoutStats(e)
		System.arraycopy(bPpp16, 0, boutPpp[e], 0, 16)
		System.arraycopy(bPcc16, 0, boutPcc[e], 0, 16)
		return if (evaluateBoutInnovation(e, minY2, uHat[e])) boutLastRelRms else Double.NaN
	}

	private fun resetYStandStepCandidate() {
		yStandStepDwellS = 0.0
		yStandStepFrozenS = 0.0
		yStandStepSumY = 0.0
		yStandStepCount = 0
	}

	private fun resetFilterState(warmupS: Double) {
		svfInitialized = false
		svfValid = false
		svfUsableSlotMask = 0
		warmupRemainingS = warmupS
		comValid = false
		comInitialized = false
		comWarmupRemainingS = COM_WARMUP_S
		comStaleHoldDtS = 0.0
		staleHoldDtS = 0.0
		slotStaleHoldDtS.fill(0.0)
		slotWarmupRemainingS.fill(0.0)
		slotInitialized.fill(false)
		slotExcludedFromRigStale.fill(false)
		hmdStaleHoldDtS = 0.0
		hmdWarmupRemainingS = 0.0
		hmdSvfInitialized = false
		lastTickNs = 0L
		hasHmdVelAnchor = false
		hmdSpdLatest = 0.0
		hmdRotDegSLatest = 0.0
		hasPrevHmdOmegaQ = false
		hmdInstOmegaDegS = 0.0
		resetYStandStepCandidate()
		// Zero cached tracker rotation matrices so pre-heading ingest falls back cleanly on tick 0 after resets.
		rAdjLatest.fill(0.0)
		aComCh.fill(0.0)
		ahCom.fill(0.0)
		kComCh.fill(0.0)
	}

	/**
	 * Called on Yaw reset or playspace discontinuity: reset SVF4 warmup only, keep solved lever arms and GREEN state intact.
	 */
	@JvmOverloads
	fun onYawReset(warmupS: Double = RESET_WARMUP_S) {
		resetFilterState(warmupS)
		externalHmdOffHead = false
		externalE0Disturbed = false
		e0DisturbCooldownS = 0.0
		for (e in 0 until totalEdges) {
			resetEdgeYawAlign(e)
			if (edgeGreen[e] && !edgeVerifying[e]) {
				slipSumY2[e] = 0.0
				slipExcS[e] = 0.0
				verNextEigCheckS[e] = 0.0
				clearEdgeBoutStats(e)
			}
		}
	}

	// =========================================================================
	// 2. Reset Lifecycle & Right-Side Mounting Transport
	// =========================================================================

	private fun resolveSlotTracker(skeleton: HumanSkeleton, slot: Int): dev.slimevr.tracking.trackers.Tracker? = when (slot) {
		0 -> IkDefaults.liveTracker(skeleton.hipTracker) ?: IkDefaults.liveTracker(skeleton.waistTracker) ?: skeleton.hipTracker ?: skeleton.waistTracker

		1 -> if (IkDefaults.liveTracker(skeleton.hipTracker) != null && IkDefaults.liveTracker(skeleton.waistTracker) != null) {
			skeleton.waistTracker
		} else {
			IkDefaults.liveTracker(skeleton.hipTracker) ?: IkDefaults.liveTracker(skeleton.waistTracker) ?: skeleton.hipTracker ?: skeleton.waistTracker
		}

		2 -> skeleton.chestTracker ?: skeleton.upperChestTracker

		3 -> skeleton.leftUpperLegTracker

		4 -> skeleton.rightUpperLegTracker

		5 -> skeleton.leftLowerLegTracker

		6 -> skeleton.rightLowerLegTracker

		7 -> skeleton.leftUpperArmTracker

		8 -> skeleton.rightUpperArmTracker

		else -> null
	}

	private fun captureSlotMountRotFix(slot: Int, tr: dev.slimevr.tracking.trackers.Tracker) {
		// Full right-side sensor-to-bone frame R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix.
		// Composed in FP64 to avoid float intermediate rounding and eliminate gyroFix room-turn leak.
		tr.resetsHandler.copyRightMountRotD(rightMountTmpQ4)
		var qx = rightMountTmpQ4[0]
		var qy = rightMountTmpQ4[1]
		var qz = rightMountTmpQ4[2]
		var qw = rightMountTmpQ4[3]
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
			if (qw < 0.0) {
				qx = -qx
				qy = -qy
				qz = -qz
				qw = -qw
			}
		}
		val off = slot * 4
		lastMountRotFixQ4[off + 0] = qx
		lastMountRotFixQ4[off + 1] = qy
		lastMountRotFixQ4[off + 2] = qz
		lastMountRotFixQ4[off + 3] = qw
		hasLastMountRotFix[slot] = true
	}

	/**
	 * Snapshots each mounted/connected tracker's current right-side mount rotation so freshly loaded
	 * warm-starts are never double-rotated by a subsequent [onMountingOrFullReset] call.
	 *
	 * On cold boot (`!hasCleanReset`), trackers with `!resetsHandler.hasResetApplied` are masked out
	 * (holding `dM = I`) so Day-2 Auto-Mount never computes a bogus delta against random power-on
	 * VQF yaw and wipes valid saved straps. Once a clean reset has run in the session, same-day
	 * room-turn and mount transport remains active for all connected trackers.
	 */
	fun captureCurrentMountRotFix(skeleton: HumanSkeleton) {
		val hasClean = hasCleanReset
		for (k in 0 until NUM_TRACKERS) {
			val tr = resolveSlotTracker(skeleton, k)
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

	private inline fun rotateVec3InPlace(mat9: DoubleArray, matOff: Int, vec: DoubleArray, vecOff: Int) = IkMath.rotateVec3InPlace(mat9, matOff, vec, vecOff)

	private fun computeMountRotFixDeltas(skeleton: HumanSkeleton) {
		mountDeltaDeg.fill(0.0)
		mountDeltaValid.fill(false)
		for (k in 0 until NUM_TRACKERS) {
			if (!hasLastMountRotFix[k]) continue
			val tr = resolveSlotTracker(skeleton, k) ?: continue
			tr.resetsHandler.copyRightMountRotD(rightMountTmpQ4)
			var nx = rightMountTmpQ4[0]
			var ny = rightMountTmpQ4[1]
			var nz = rightMountTmpQ4[2]
			var nw = rightMountTmpQ4[3]
			val nn2 = nx * nx + ny * ny + nz * nz + nw * nw
			if (!nn2.isFinite() || nn2 < 1e-12) {
				nx = 0.0
				ny = 0.0
				nz = 0.0
				nw = 1.0
			} else {
				val inv = 1.0 / sqrt(nn2)
				nx *= inv
				ny *= inv
				nz *= inv
				nw *= inv
			}
			val qOff = k * 4
			val ox = lastMountRotFixQ4[qOff + 0]
			val oy = lastMountRotFixQ4[qOff + 1]
			val oz = lastMountRotFixQ4[qOff + 2]
			val ow = lastMountRotFixQ4[qOff + 3]
			// Rigid-body invariance under R_old -> R_new (R_right = mount_ori * attach_fix * mount_fix * tpose_fix)
			// requires R_new * u_new == R_old * u_old, so dM = R_new.inv() * R_old and u_new = R(dM) * u_old.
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
			mountDeltaDeg[k] = 2.0 * atan2(sinHalf, dw) * (180.0 / PI)
			mountDeltaValid[k] = true
			val mOff = k * 9
			val xx = dx * dx
			val yy = dy * dy
			val zz = dz * dz
			val xy = dx * dy
			val xz = dx * dz
			val yz = dy * dz
			val xw = dx * dw
			val yw = dy * dw
			val zw = dz * dw
			mountDeltaMat9[mOff + 0] = 1.0 - 2.0 * (yy + zz)
			mountDeltaMat9[mOff + 1] = 2.0 * (xy - zw)
			mountDeltaMat9[mOff + 2] = 2.0 * (xz + yw)
			mountDeltaMat9[mOff + 3] = 2.0 * (xy + zw)
			mountDeltaMat9[mOff + 4] = 1.0 - 2.0 * (xx + zz)
			mountDeltaMat9[mOff + 5] = 2.0 * (yz - xw)
			mountDeltaMat9[mOff + 6] = 2.0 * (xz - yw)
			mountDeltaMat9[mOff + 7] = 2.0 * (yz + xw)
			mountDeltaMat9[mOff + 8] = 1.0 - 2.0 * (xx + yy)
		}
	}

	/**
	 * Called on Mounting or Full reset: enables session ingestion (`hasCleanReset = true`),
	 * resets SVF4 warmup, transforms or invalidates previously trusted edges when tracker
	 * `mountRotFix` changed (`dM = qMountNew.inv() * qMountOld`), and puts retained trusted edges
	 * into non-destructive residual verification instead of keeping stale-frame vectors locked GREEN.
	 * Untrusted edges start cleanly from nominal at `COLD_LAMBDA`.
	 */
	@JvmOverloads
	fun onMountingOrFullReset(skeleton: HumanSkeleton? = null) {
		val hadCleanReset = hasCleanReset
		hasCleanReset = true
		val vmask = autocalVerifiedMask
		autocalVerifiedMask = 0
		currentMountEpoch++
		lastAppliedBgSeq = -1L
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
		bgLastSlipClean.fill(false)
		bgLastHasRhs.fill(false)
		bgLastMinEig.fill(0.0)
		bgHasPrevU.fill(false)
		clearM4aState()
		resetFilterState(RESET_WARMUP_S)
		externalHmdOffHead = false
		externalE0Disturbed = false
		e0DisturbCooldownS = 0.0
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
					if (dpDeg > MOUNT_ROT_APPLY_MIN_DEG) {
						rotateVec3InPlace(mountDeltaMat9, pSlot * 9, solveX6, 0)
					}
					if (dcDeg > MOUNT_ROT_APPLY_MIN_DEG) {
						rotateVec3InPlace(mountDeltaMat9, cSlot * 9, solveX6, 3)
					}
					if (isValidSingleEdgeGeometry(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5]) &&
						isEdgeWithinNominalDev(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5])
					) {
						System.arraycopy(solveX6, 0, uHat[e], 0, 6)
						if (e == 6 || e == 7) {
							val aIdx = e - 6
							if (edgeWarmTrusted[e]) {
								System.arraycopy(uHat[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
								System.arraycopy(uHat[e], 0, uHeadingArmHat[aIdx], 0, 6)
							} else {
								System.arraycopy(uHeadingArmHat[aIdx], 0, solveX6, 0, 6)
								if (dpDeg > MOUNT_ROT_APPLY_MIN_DEG) {
									rotateVec3InPlace(mountDeltaMat9, pSlot * 9, solveX6, 0)
								}
								if (dcDeg > MOUNT_ROT_APPLY_MIN_DEG) {
									rotateVec3InPlace(mountDeltaMat9, cSlot * 9, solveX6, 3)
								}
								if (isValidSingleEdgeGeometry(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5]) &&
									isEdgeWithinNominalDev(e, solveX6[0], solveX6[1], solveX6[2], solveX6[3], solveX6[4], solveX6[5])
								) {
									System.arraycopy(solveX6, 0, uHeadingArmOnlineHat[aIdx], 0, 6)
									System.arraycopy(solveX6, 0, uHeadingArmHat[aIdx], 0, 6)
								} else {
									System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
									System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
								}
							}
						}
					} else {
						trusted = false
						edgeWarmTrusted[e] = false
					}
				}
			}
			gram[e].fill(0.0)
			rhs[e].fill(0.0)
			edgeWeightedDt[e] = 0.0
			if (e == 6 || e == 7) {
				val aIdx = e - 6
				armGram[aIdx].fill(0.0)
				armRhs[aIdx].fill(0.0)
				armWeightedDt[aIdx] = 0.0
			}
			verSumY2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			edgeVerifiedLock[e] = false
			resetSlipStateForEdge(e)
			resetEdgeYawAlign(e)
			if (trusted) {
				if (isEdgeActive(e)) anyTrusted = true
				System.arraycopy(uHat[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uHat[e], 0, uOnlineHat[e], 0, 6)
				edgeLambda[e] = WARM_LAMBDA
				edgeGreen[e] = true
				val verEdge = ((vmask and (1 shl e)) != 0) && (maxMountDeg <= MOUNT_ROT_APPLY_MIN_DEG)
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
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				if (e == 6 || e == 7) {
					val aIdx = e - 6
					System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
					System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
				}
			}
		}

		if (vmask != 0) {
			var allVerLocked = true
			var anyActive = false
			for (e in 0 until totalEdges) {
				if (isEdgeActive(e)) {
					anyActive = true
					if (!(edgeGreen[e] && !edgeVerifying[e] && edgeVerifiedLock[e])) {
						allVerLocked = false
						break
					}
				}
			}
			if (anyActive && allVerLocked) {
				sessionLockedGreen = true
			}
		}

		val chMountDeg = if (mountDeltaValid[2]) mountDeltaDeg[2] else 0.0
		if (anyTrusted) {
			if (chMountDeg > MOUNT_ROT_APPLY_MIN_DEG) {
				gramCh.fill(0.0)
				rhsCh.fill(0.0)
				if (chMountDeg <= MOUNT_ROT_INVALIDATE_DEG) {
					System.arraycopy(uChHat, 0, solveX3, 0, 3)
					rotateVec3InPlace(mountDeltaMat9, 2 * 9, solveX3, 0)
					val chNorm = sqrt(solveX3[0] * solveX3[0] + solveX3[1] * solveX3[1] + solveX3[2] * solveX3[2])
					if (chNorm.isFinite() && chNorm <= MAX_LEVER_M && solveX3[1] >= 0.05) {
						System.arraycopy(solveX3, 0, uChHat, 0, 3)
					} else {
						System.arraycopy(uChPrior, 0, uChHat, 0, 3)
					}
				} else {
					System.arraycopy(uChPrior, 0, uChHat, 0, 3)
				}
			} else {
				for (i in 0 until 9) gramCh[i] *= 0.25
				for (i in 0 until 3) rhsCh[i] *= 0.25
			}
			nextSolveAtS = elapsedS + 1.0
		} else {
			tAccumS = 0.0
			nUpdates = 0L
			elapsedS = 0.0
			nextSolveAtS = 1.0
			gramCh.fill(0.0)
			rhsCh.fill(0.0)
			lambdaPrior = COLD_LAMBDA
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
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
		resetFilterState(RESET_WARMUP_S)
		auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
		yStandRef = 0.0
		yStandRefSamples = 0
		resetYStandStepCandidate()
		externalHmdOffHead = false
		externalE0Disturbed = false
		e0DisturbCooldownS = 0.0
		warmStarted = false
		lambdaPrior = COLD_LAMBDA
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
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
		bgLastSlipClean.fill(false)
		bgLastHasRhs.fill(false)
		bgLastMinEig.fill(0.0)
		bgHasPrevU.fill(false)
		clearM4aState()
		if (lastAppliedBgSeq >= 0L) {
			minAllowedBgSeq = max(minAllowedBgSeq, lastAppliedBgSeq + 1L)
		}
		quietDt.fill(0.0)
		for (t in 0 until NUM_TRACKERS) quietKtk[t].fill(0.0)
		for (e in 0 until totalEdges) {
			gram[e].fill(0.0)
			rhs[e].fill(0.0)
			edgeWeightedDt[e] = 0.0
			edgeLambda[e] = COLD_LAMBDA
			edgeGreen[e] = false
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
			edgeWarmTrusted[e] = false
			edgeKeptInLastMerge[e] = false
			verSumY2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			edgeOnlineMinEig[e] = 0.0
			edgeMinEig[e] = 0.0
			edgeStabCm[e] = 999.0
			resetSlipStateForEdge(e)
			resetEdgeYawAlign(e)
		}
		for (aIdx in 0 until 2) {
			armGram[aIdx].fill(0.0)
			armRhs[aIdx].fill(0.0)
			armWeightedDt[aIdx] = 0.0
		}
		gramCh.fill(0.0)
		rhsCh.fill(0.0)
		if (skeleton != null) {
			setNominalPriorsFromSkeleton(skeleton, lastUseAnatColdPriors)
			captureCurrentMountRotFix(skeleton)
		} else {
			for (e in 0 until totalEdges) {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
			}
			System.arraycopy(uMinimax[6], 0, uHeadingArmOnlineHat[0], 0, 6)
			System.arraycopy(uMinimax[7], 0, uHeadingArmOnlineHat[1], 0, 6)
			System.arraycopy(uMinimax[6], 0, uHeadingArmHat[0], 0, 6)
			System.arraycopy(uMinimax[7], 0, uHeadingArmHat[1], 0, 6)
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
		onlineStrapVersion++
		publishHeadingSnapshot()
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Resets ONLY SVF4 filter state, quiet BCLS floor, and learned edge Gram/GREEN state touching
	 * [slot] (used when [TrackerAccelPolarityMonitor] quarantines or commits a polarity fix on a
	 * single tracker without discarding healthy unrelated edges, or when role swaps move [slot]).
	 *
	 * When [preservePrior] is true (polarity fix on the same physical strap), clean warm/verified
	 * edges keep their prior into verification (`edgeVerifying = true`, `edgeVerifiedLock = false`)
	 * while clearing all corrupted Gram/RHS/BgRef/bout accumulations. Swap callers leave
	 * [preservePrior] at `false` to hard-wipe moved edges to nominal.
	 */
	@JvmOverloads
	fun resetEdgesTouchingSlot(slot: Int, preservePrior: Boolean = false) {
		if (slot !in 0 until NUM_TRACKERS) return
		slotInitialized[slot] = false
		slotStaleHoldDtS[slot] = 0.0
		slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
		svfUsableSlotMask = svfUsableSlotMask and (1 shl slot).inv()
		aF[slot * 3 + 0] = 0.0
		aF[slot * 3 + 1] = 0.0
		aF[slot * 3 + 2] = 0.0
		kF.fill(0.0, slot * 9, (slot + 1) * 9)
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
				gram[e].fill(0.0)
				rhs[e].fill(0.0)
				edgeWeightedDt[e] = 0.0
				if (e == 6 || e == 7) {
					val aIdx = e - 6
					armGram[aIdx].fill(0.0)
					armRhs[aIdx].fill(0.0)
					armWeightedDt[aIdx] = 0.0
				}
				bgLastSlipClean[e] = false
				bgLastHasRhs[e] = false
				bgLastMinEig[e] = 0.0
				bgHasPrevU[e] = false
				clearM4aStateForEdge(e)
				verSumY2[e] = 0.0
				verExcS[e] = 0.0
				verNextEigCheckS[e] = 0.0
				lastVerifyRelRms[e] = Double.NaN
				lastVerifyDuM[e] = Double.NaN
				lastVerifyMinEig[e] = Double.NaN
				resetSlipStateForEdge(e)
				resetEdgeYawAlign(e)
				if (uPrior[e] !== uS) System.arraycopy(uS, 0, uPrior[e], 0, 6)
				System.arraycopy(uS, 0, uOnlineHat[e], 0, 6)
				if (uHat[e] !== uS) System.arraycopy(uS, 0, uHat[e], 0, 6)
				edgeLambda[e] = WARM_LAMBDA
				edgeStabCm[e] = 0.0
				edgeGreen[e] = true
				edgeVerifying[e] = true
				edgeVerifiedLock[e] = false
				edgeSuspectedSlip[e] = false
				val meVal = max(edgeOnlineMinEig[e], greenMinEigThresh(e))
				edgeOnlineMinEig[e] = meVal
				edgeMinEig[e] = meVal
			} else {
				gram[e].fill(0.0)
				rhs[e].fill(0.0)
				edgeWeightedDt[e] = 0.0
				if (e == 6 || e == 7) {
					val aIdx = e - 6
					armGram[aIdx].fill(0.0)
					armRhs[aIdx].fill(0.0)
					armWeightedDt[aIdx] = 0.0
					System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
					System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
				}
				edgeLambda[e] = COLD_LAMBDA
				edgeGreen[e] = false
				edgeVerifying[e] = false
				edgeVerifiedLock[e] = false
				edgeWarmTrusted[e] = false
				edgeKeptInLastMerge[e] = false
				verSumY2[e] = 0.0
				verExcS[e] = 0.0
				verNextEigCheckS[e] = 0.0
				lastVerifyRelRms[e] = Double.NaN
				lastVerifyDuM[e] = Double.NaN
				lastVerifyMinEig[e] = Double.NaN
				edgeOnlineMinEig[e] = 0.0
				edgeMinEig[e] = 0.0
				edgeStabCm[e] = 999.0
				bgLastSlipClean[e] = false
				bgLastHasRhs[e] = false
				bgLastMinEig[e] = 0.0
				bgHasPrevU[e] = false
				clearM4aStateForEdge(e)
				resetSlipStateForEdge(e)
				resetEdgeYawAlign(e)
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
			}
		}
		if (slot == 2) {
			gramCh.fill(0.0)
			rhsCh.fill(0.0)
			val c0 = uChHat[0]
			val c1 = uChHat[1]
			val c2 = uChHat[2]
			val cn = sqrt(c0 * c0 + c1 * c1 + c2 * c2)
			if (!(preservePrior && warmStarted && cn.isFinite() && cn <= MAX_LEVER_M && c1 >= 0.05)) {
				System.arraycopy(uChPrior, 0, uChHat, 0, 3)
			}
			comInitialized = false
			comValid = false
			comStaleHoldDtS = 0.0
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

	/**
	 * Advances [currentMountEpoch] in lockstep with [BackgroundReferenceEstimator.onMountingReset]
	 * when an accelerometer polarity transition splits the background reference window.
	 */
	fun bumpMountEpochForPolarityFix() {
		currentMountEpoch++
		lastAppliedBgSeq = -1L
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
	}

	// =========================================================================
	// 3. 200 Hz Skeleton Ingestion & Causal SVF4 / CoM Filtering
	// =========================================================================

	/** Live tick called from `HumanSkeleton.updatePose()` (supports 6, 7, or 9 physical IMUs). */
	@JvmOverloads
	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		sharedBus: FrontEndSignalBus? = null,
		sharedPosture: PostureAndStandingState? = null,
	): Boolean {
		activeSharedPosture = if (sharedPosture != null && sharedPosture.stepSeq > 0L) sharedPosture else null
		if (skeleton.getPauseTracking()) return false
		val hipLive = IkDefaults.liveTracker(skeleton.hipTracker)
		val waistLive = IkDefaults.liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val waist = if (hipLive != null) waistLive else null
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return false
		val lTh = skeleton.leftUpperLegTracker ?: return false
		val rTh = skeleton.rightUpperLegTracker ?: return false
		val lSh = skeleton.leftLowerLegTracker ?: return false
		val rSh = skeleton.rightLowerLegTracker ?: return false
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker
		val head = skeleton.headTracker

		val hasSeparateWaist = (hipLive != null && waistLive != null)
		val lUaReady = (lUa != null && !lUa.needReset && lUa.status.sendData)
		val rUaReady = (rUa != null && !rUa.needReset && rUa.status.sendData)
		hasWaist = hasSeparateWaist
		hasLeftArm = lUaReady
		hasRightArm = rUaReady

		// Never ingest unmounted/unreset live core trackers into OnlineTrackerPositionEstimator;
		// offline (!status.sendData) trackers isolate per-slot in packTracker without aborting healthy edges.
		if (!hasCleanReset ||
			(pelvis.status.sendData && pelvis.needReset) ||
			(hasSeparateWaist && waist != null && waist.status.sendData && waist.needReset) ||
			(chest.status.sendData && chest.needReset) ||
			(lTh.status.sendData && lTh.needReset) ||
			(rTh.status.sendData && rTh.needReset) ||
			(lSh.status.sendData && lSh.needReset) ||
			(rSh.status.sendData && rSh.needReset)
		) {
			return false
		}

		val dt = if (lastTickNs == 0L) {
			lastTickNs = nowNs
			0.0
		} else {
			val d = (nowNs - lastTickNs) * 1e-9
			lastTickNs = nowNs
			d
		}

		externalHmdOffHead = activeSharedPosture?.hmdOffHead ?: skeleton.ikHeadingManager.autoHeading.isHmdOffHeadLatest()
		val hd = skeleton.ikHeadingManager.highDisturbanceFilter
		externalE0Disturbed = hd.enabled &&
			!hd.pausedForCalibration &&
			(
				hd.isSlotDisturbed(0) ||
					hd.isSlotDisturbed(1) ||
					hd.getSlotWeight(0) < 0.95 ||
					hd.getSlotWeight(1) < 0.95 ||
					hd.getLyingProb() >= 0.15
				)

		if (sharedBus != null && sharedBus.stepSeq > 0L) {
			ensureSlotMountRotFixCaptured(0, pelvis)
			ensureSlotMountRotFixCaptured(1, if (hasSeparateWaist && waist != null) waist else pelvis)
			ensureSlotMountRotFixCaptured(2, chest)
			ensureSlotMountRotFixCaptured(3, lTh)
			ensureSlotMountRotFixCaptured(4, rTh)
			ensureSlotMountRotFixCaptured(5, lSh)
			ensureSlotMountRotFixCaptured(6, rSh)
			if (lUaReady && lUa != null) ensureSlotMountRotFixCaptured(7, lUa)
			if (rUaReady && rUa != null) ensureSlotMountRotFixCaptured(8, rUa)
			return stepFromSharedBus(sharedBus, dt)
		}

		// Pack connected trackers (when WAIST absent, mirror pelvis into slot 1; absent/unreset arms get identity/0)
		packTracker(0, pelvis, nowNs)
		packTracker(1, if (hasSeparateWaist && waist != null) waist else pelvis, nowNs)
		packTracker(2, chest, nowNs)
		packTracker(3, lTh, nowNs)
		packTracker(4, rTh, nowNs)
		packTracker(5, lSh, nowNs)
		packTracker(6, rSh, nowNs)
		if (lUaReady) packTracker(7, lUa, nowNs) else packAbsentTracker(7)
		if (rUaReady) packTracker(8, rUa, nowNs) else packAbsentTracker(8)

		hmdMaxAgeMs = if (head != null) IkDefaults.hardPacketAgeMs(head) else MAX_AGE_MS
		val hasPositionalHmd = (head != null && head.status.sendData && head.hasPosition && head.hasRotation)
		var hmdAgeMs = if (hasPositionalHmd) {
			val ldt = head.lastDataTickNs
			if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
		} else {
			1e9
		}
		var hasQHmd = false
		var qhX = 0.0
		var qhY = 0.0
		var qhZ = 0.0
		var qhW = 1.0
		var hasInvalidInput = false
		// Check head != null before reading value-class position/rotation to avoid nullable boxing on the 200 Hz hot path.
		if (head != null) {
			val ph = head.position
			val qh = head.getRotation()
			val phValid = IkMath.isFiniteVec3(ph)
			val qhValid = IkMath.isFiniteNonZeroQuat(qh)
			if (qhValid) {
				hasQHmd = true
				qhX = qh.x.toDouble()
				qhY = qh.y.toDouble()
				qhZ = qh.z.toDouble()
				qhW = qh.w.toDouble()
			}
			if (hasPositionalHmd) {
				if (!phValid || !qhValid) {
					hmdAgeMs = 1e9
					hasInvalidInput = true
				} else {
					pHmdLatest[0] = ph.x.toDouble()
					pHmdLatest[1] = ph.y.toDouble()
					pHmdLatest[2] = ph.z.toDouble()
				}
			} else {
				if (!phValid || !qhValid) {
					hasInvalidInput = true
				} else {
					pHmdLatest[0] = ph.x.toDouble()
					pHmdLatest[1] = ph.y.toDouble()
					pHmdLatest[2] = ph.z.toDouble()
				}
			}
		} else {
			pHmdLatest[0] = 0.0
			pHmdLatest[1] = 0.0
			pHmdLatest[2] = 0.0
		}

		return stepPacked(
			dt = dt,
			agesMs = ageScratch,
			enforceLiveGuard = true,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeMs = hmdAgeMs,
			hasPositionalHmd = hasPositionalHmd,
			hasInvalidInput = hasInvalidInput,
			inputsPrevalidated = !hasInvalidInput,
		)
	}

	private fun ensureSlotMountRotFixCaptured(idx: Int, tracker: dev.slimevr.tracking.trackers.Tracker) {
		if (!hasLastMountRotFix[idx] && tracker.status.sendData) {
			captureSlotMountRotFix(idx, tracker)
		}
	}

	private fun stepFromSharedBus(bus: FrontEndSignalBus, dt: Double): Boolean {
		if (!dt.isFinite() || dt < 0.0) {
			resetFilterState(RESET_WARMUP_S)
			return false
		}
		System.arraycopy(bus.rAdjLatest, 0, rAdjLatest, 0, NUM_TRACKERS * 9)
		System.arraycopy(bus.pHmd, 0, pHmdLatest, 0, 3)
		System.arraycopy(bus.pNeck, 0, pHmdSvf, 0, 3)
		System.arraycopy(bus.xNow, 2 * CHANNELS_PER_TRACKER, xNow, 2 * CHANNELS_PER_TRACKER, CHANNELS_PER_TRACKER)
		System.arraycopy(bus.slotFresh, 0, slotFreshScratch, 0, NUM_TRACKERS)
		System.arraycopy(bus.slotUsable, 0, slotUsableScratch, 0, NUM_TRACKERS)
		hmdInstOmegaDegS = bus.wHmdEmaDegS
		hmdMaxAgeMs = bus.hmdMaxAgeMs

		val anyActiveHmdStale = bus.hasPositionalHmd && !bus.hmdFresh
		if (bus.hasInvalidInput || !bus.anyCoreFresh || bus.anyActiveCoreStale || anyActiveHmdStale) {
			if (svfInitialized && dt > 0.0) {
				staleHoldDtS = min(MAX_DT_S + 1.0, staleHoldDtS + dt)
			}
			svfValid = false
			comValid = false
			svfUsableSlotMask = 0
			return false
		}

		val stepDt = if (svfInitialized) dt + staleHoldDtS else dt
		val isStaleGapReset = svfInitialized && dt > 0.0 && dt <= MAX_DT_S && stepDt > MAX_DT_S
		staleHoldDtS = 0.0
		val resetFilter = !svfInitialized || dt <= 0.0 || stepDt <= 0.0 || stepDt > MAX_DT_S
		if (resetFilter) {
			if (bus.hmdFresh && slotFreshScratch[2]) {
				packComInputs()
				seedComBandpassState()
			} else {
				comInitialized = false
				comStaleHoldDtS = 0.0
				comWarmupRemainingS = COM_WARMUP_S
				comValid = false
				aComCh.fill(0.0)
				ahCom.fill(0.0)
				kComCh.fill(0.0)
			}
			svfInitialized = true
			svfValid = false
			svfUsableSlotMask = 0
			hasHmdVelAnchor = false
			hmdSpdLatest = 0.0
			hmdRotDegSLatest = 0.0
			warmupRemainingS = if (isStaleGapReset) STALE_RECOVERY_WARMUP_S else RESET_WARMUP_S
			return false
		}

		System.arraycopy(bus.aF, 0, aF, 0, NUM_TRACKERS * 3)
		System.arraycopy(bus.kF, 0, kF, 0, NUM_TRACKERS * 9)
		System.arraycopy(bus.ahF, 0, ahF, 0, 3)
		var usableMask = bus.svfUsableSlotMask
		for (t in 0 until NUM_TRACKERS) {
			if (slotWarmupRemainingS[t] > 0.0) {
				if (slotFreshScratch[t]) {
					slotWarmupRemainingS[t] = max(0.0, slotWarmupRemainingS[t] - stepDt)
				}
				if (slotWarmupRemainingS[t] > 0.0) {
					slotUsableScratch[t] = false
					usableMask = usableMask and (1 shl t).inv()
					aF[t * 3 + 0] = 0.0
					aF[t * 3 + 1] = 0.0
					aF[t * 3 + 2] = 0.0
					kF.fill(0.0, t * 9, (t + 1) * 9)
				}
			}
		}
		val hmdUsable = bus.hmdSvfUsable && bus.hmdFresh
		stepComBandpassGuarded(slotUsableScratch[2] && hmdUsable, stepDt)
		return finishStepPostSvf(
			stepDt = stepDt,
			usableMask = usableMask,
			hmdUsable = hmdUsable,
			enforceLiveGuard = true,
			hasQHmd = bus.hasQHmd,
			qhX = bus.qHmd[0],
			qhY = bus.qHmd[1],
			qhZ = bus.qHmd[2],
			qhW = bus.qHmd[3],
			hmdAgeMs = bus.hmdAgeMs,
		)
	}

	private fun packAbsentTracker(idx: Int) {
		val base = idx * CHANNELS_PER_TRACKER
		xNow[base + 0] = 0.0
		xNow[base + 1] = 0.0
		xNow[base + 2] = 0.0
		for (i in 0 until 9) {
			val v = if (i == 0 || i == 4 || i == 8) 1.0 else 0.0
			xNow[base + 3 + i] = v
			rAdjLatest[idx * 9 + i] = v
		}
		slotMaxAgeMs[idx] = MAX_AGE_MS
		slotExcludedFromRigStale[idx] = true
		ageScratch[idx] = 0.0
	}

	private fun packTracker(idx: Int, tracker: dev.slimevr.tracking.trackers.Tracker, nowNs: Long) {
		val off = idx * 9
		val maxAge = IkDefaults.hardPacketAgeMs(tracker)
		slotMaxAgeMs[idx] = maxAge
		if (!tracker.status.sendData) {
			slotExcludedFromRigStale[idx] = true
			rAdjLatest.fill(0.0, off, off + 9)
			ageScratch[idx] = 1e9
			return
		}
		val excluded = !IkDefaults.isPhysicalImuWithAccel(tracker) || !tracker.accelPolarityTrusted
		slotExcludedFromRigStale[idx] = excluded
		if (!hasLastMountRotFix[idx]) {
			captureSlotMountRotFix(idx, tracker)
		}
		val q = tracker.getPhysicsRotation()
		if (!IkMath.isFiniteNonZeroQuat(q)) {
			// Zero this slot's cached rotation so pre-heading ingest falls back cleanly instead of reading stale pre-dropout data.
			rAdjLatest.fill(0.0, off, off + 9)
			ageScratch[idx] = 1e9
			return
		}
		val ldt = tracker.lastDataTickNs
		val ageMs = if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
		if (excluded) {
			// External 6-DoF optical tracker or Stage-1 quarantined accel polarity:
			// keep rAdjLatest populated for posture/gaze checks while masking this slot out of SVF4 accel edges.
			if (ageMs <= maxAge) {
				IkMath.quatToMat3(q, rAdjLatest, off)
			} else {
				rAdjLatest.fill(0.0, off, off + 9)
			}
			ageScratch[idx] = 1e9
			return
		}
		val aW = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
		if (!IkMath.isFiniteVec3(aW)) {
			rAdjLatest.fill(0.0, off, off + 9)
			ageScratch[idx] = 1e9
			return
		}
		ageScratch[idx] = ageMs
		if (!(ageMs <= maxAge)) {
			// Zero stale RF-dropout slot cache so recovery tick 0 reads fresh rotation instead of frozen pre-dropout yaw.
			rAdjLatest.fill(0.0, off, off + 9)
			return
		}
		val base = idx * CHANNELS_PER_TRACKER
		xNow[base + 0] = aW.x.toDouble()
		xNow[base + 1] = aW.y.toDouble()
		xNow[base + 2] = aW.z.toDouble()
		IkMath.quatToMat3(q, xNow, base + 3)
		System.arraycopy(xNow, base + 3, rAdjLatest, off, 9)
	}

	private fun rateAdaptiveHardAgeMs(dtS: Double): Double {
		if (!dtS.isFinite() || dtS <= 0.0 || dtS > MAX_DT_S) return MAX_AGE_MS
		return (3.0 * (dtS * 1000.0) + 20.0).coerceIn(MAX_AGE_MS, 120.0)
	}

	/**
	 * Deterministic offline/test tick taking world-frame linear accelerations `aWorld9x3` (27),
	 * bone-aligned rotation matrices `rAdj9x9` (81), HMD position `pHmd3` (3), and optional packet ages `ageMs9` (9).
	 */
	@JvmOverloads
	fun stepDirect(
		dt: Double,
		aWorld9x3: DoubleArray,
		rAdj9x9: DoubleArray,
		pHmd3: DoubleArray? = null,
		ageMs9: DoubleArray? = null,
		extHmdOffHead: Boolean = false,
		extE0Disturbed: Boolean = false,
	): Boolean {
		activeSharedPosture = null
		val effMaxAgeMs = rateAdaptiveHardAgeMs(dt)
		slotMaxAgeMs.fill(effMaxAgeMs)
		slotExcludedFromRigStale.fill(false)
		hmdMaxAgeMs = effMaxAgeMs
		externalHmdOffHead = extHmdOffHead
		externalE0Disturbed = extE0Disturbed
		var hasInvalid = false
		if (pHmd3 != null && (!pHmd3[0].isFinite() || !pHmd3[1].isFinite() || !pHmd3[2].isFinite())) {
			hasInvalid = true
		}
		if (!hasInvalid) {
			for (i in 0 until NUM_TRACKERS * 3) {
				if (!aWorld9x3[i].isFinite()) {
					hasInvalid = true
					break
				}
			}
		}
		if (!hasInvalid) {
			for (i in 0 until NUM_TRACKERS * 9) {
				if (!rAdj9x9[i].isFinite()) {
					hasInvalid = true
					break
				}
			}
		}
		if (hasInvalid) {
			rAdjLatest.fill(0.0)
			return stepPacked(
				dt = dt,
				agesMs = ageScratch,
				enforceLiveGuard = false,
				hasQHmd = false,
				qhX = 0.0,
				qhY = 0.0,
				qhZ = 0.0,
				qhW = 1.0,
				hmdAgeMs = 0.0,
				hasPositionalHmd = false,
				hasInvalidInput = true,
			)
		}
		for (i in 0 until NUM_TRACKERS) {
			val base = i * CHANNELS_PER_TRACKER
			val aOff = i * 3
			val rOff = i * 9
			xNow[base + 0] = aWorld9x3[aOff + 0]
			xNow[base + 1] = aWorld9x3[aOff + 1]
			xNow[base + 2] = aWorld9x3[aOff + 2]
			System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
			val ageMs = ageMs9?.get(i) ?: 0.0
			ageScratch[i] = ageMs
			if (!(ageMs <= slotMaxAgeMs[i])) {
				rAdjLatest.fill(0.0, rOff, rOff + 9)
			} else {
				System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			}
		}
		if (pHmd3 != null) {
			pHmdLatest[0] = pHmd3[0]
			pHmdLatest[1] = pHmd3[1]
			pHmdLatest[2] = pHmd3[2]
		} else {
			pHmdLatest[0] = 0.0
			pHmdLatest[1] = 0.0
			pHmdLatest[2] = 0.0
		}
		return stepPacked(
			dt = dt,
			agesMs = ageScratch,
			enforceLiveGuard = false,
			hasQHmd = false,
			qhX = 0.0,
			qhY = 0.0,
			qhZ = 0.0,
			qhW = 1.0,
			hmdAgeMs = 0.0,
			hasPositionalHmd = false,
			inputsPrevalidated = true,
		)
	}

	/**
	 * Deterministic offline/test tick with the full live upright + active-HMD Gram guard enabled.
	 */
	@JvmOverloads
	fun stepDirectGuarded(
		dt: Double,
		aWorld9x3: DoubleArray,
		rAdj9x9: DoubleArray,
		pHmd3: DoubleArray,
		qHmd: Quaternion,
		hmdAgeMs: Double = 0.0,
		ageMs9: DoubleArray? = null,
		extHmdOffHead: Boolean = false,
		extE0Disturbed: Boolean = false,
	): Boolean {
		activeSharedPosture = null
		val effMaxAgeMs = rateAdaptiveHardAgeMs(dt)
		slotMaxAgeMs.fill(effMaxAgeMs)
		slotExcludedFromRigStale.fill(false)
		hmdMaxAgeMs = effMaxAgeMs
		externalHmdOffHead = extHmdOffHead
		externalE0Disturbed = extE0Disturbed
		var hasInvalid = !IkMath.isFiniteNonZeroQuat(qHmd) ||
			!pHmd3[0].isFinite() ||
			!pHmd3[1].isFinite() ||
			!pHmd3[2].isFinite()
		if (!hasInvalid) {
			for (i in 0 until NUM_TRACKERS * 3) {
				if (!aWorld9x3[i].isFinite()) {
					hasInvalid = true
					break
				}
			}
		}
		if (!hasInvalid) {
			for (i in 0 until NUM_TRACKERS * 9) {
				if (!rAdj9x9[i].isFinite()) {
					hasInvalid = true
					break
				}
			}
		}
		if (hasInvalid) {
			rAdjLatest.fill(0.0)
			return stepPacked(
				dt = dt,
				agesMs = ageScratch,
				enforceLiveGuard = true,
				hasQHmd = false,
				qhX = 0.0,
				qhY = 0.0,
				qhZ = 0.0,
				qhW = 1.0,
				hmdAgeMs = 1e9,
				hasPositionalHmd = true,
				hasInvalidInput = true,
			)
		}
		for (i in 0 until NUM_TRACKERS) {
			val base = i * CHANNELS_PER_TRACKER
			val aOff = i * 3
			val rOff = i * 9
			xNow[base + 0] = aWorld9x3[aOff + 0]
			xNow[base + 1] = aWorld9x3[aOff + 1]
			xNow[base + 2] = aWorld9x3[aOff + 2]
			System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
			val ageMs = ageMs9?.get(i) ?: 0.0
			ageScratch[i] = ageMs
			if (!(ageMs <= slotMaxAgeMs[i])) {
				rAdjLatest.fill(0.0, rOff, rOff + 9)
			} else {
				System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			}
		}
		pHmdLatest[0] = pHmd3[0]
		pHmdLatest[1] = pHmd3[1]
		pHmdLatest[2] = pHmd3[2]
		return stepPacked(
			dt = dt,
			agesMs = ageScratch,
			enforceLiveGuard = true,
			hasQHmd = true,
			qhX = qHmd.x.toDouble(),
			qhY = qHmd.y.toDouble(),
			qhZ = qHmd.z.toDouble(),
			qhW = qHmd.w.toDouble(),
			hmdAgeMs = hmdAgeMs,
			hasPositionalHmd = true,
			inputsPrevalidated = true,
		)
	}

	private fun setHmdVelAnchor(hasQ: Boolean, qx: Double, qy: Double, qz: Double, qw: Double) {
		hmdVelAnchorPos[0] = pHmdLatest[0]
		hmdVelAnchorPos[1] = pHmdLatest[1]
		hmdVelAnchorPos[2] = pHmdLatest[2]
		if (hasQ) {
			val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			val inv = if (n > 1e-8) 1.0 / n else 1.0
			hmdVelAnchorQ[0] = qx * inv
			hmdVelAnchorQ[1] = qy * inv
			hmdVelAnchorQ[2] = qz * inv
			hmdVelAnchorQ[3] = qw * inv
		} else {
			hmdVelAnchorQ[0] = 0.0
			hmdVelAnchorQ[1] = 0.0
			hmdVelAnchorQ[2] = 0.0
			hmdVelAnchorQ[3] = 1.0
		}
		hmdVelAnchorClockS = elapsedS
		hasHmdVelAnchor = true
	}

	private fun evaluateSlotAndHmdFreshness(
		agesMs: DoubleArray,
		enforceLiveGuard: Boolean,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeMs: Double,
		hasPositionalHmd: Boolean,
		inputsPrevalidated: Boolean,
	): Int {
		var anyCoreFresh = false
		var anyActiveCoreStale = false
		for (t in 0 until NUM_TRACKERS) {
			val active = (t < 7) || (t == 7 && hasLeftArm) || (t == 8 && hasRightArm)
			var fresh = active && (agesMs[t] <= slotMaxAgeMs[t])
			if (fresh && !inputsPrevalidated) {
				val base = t * CHANNELS_PER_TRACKER
				for (i in base until base + CHANNELS_PER_TRACKER) {
					if (!xNow[i].isFinite()) {
						fresh = false
						break
					}
				}
			}
			slotFreshScratch[t] = fresh
			if (t < 7 && (hasWaist || t != 1)) {
				if (fresh) {
					anyCoreFresh = true
				} else if (!slotExcludedFromRigStale[t]) {
					anyActiveCoreStale = true
				}
			}
		}
		var hmdFresh = (!enforceLiveGuard || !hasPositionalHmd || (hmdAgeMs <= hmdMaxAgeMs)) &&
			pHmdLatest[0].isFinite() &&
			pHmdLatest[1].isFinite() &&
			pHmdLatest[2].isFinite()
		if (hmdFresh && hasQHmd) {
			val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
			if (!qhX.isFinite() || !qhY.isFinite() || !qhZ.isFinite() || !qhW.isFinite() || qn2 <= 1e-24) {
				hmdFresh = false
			}
		}
		return (if (anyCoreFresh) 1 else 0) or
			(if (hmdFresh) 2 else 0) or
			(if (anyActiveCoreStale) 4 else 0)
	}

	private fun stepPacked(
		dt: Double,
		agesMs: DoubleArray,
		enforceLiveGuard: Boolean,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeMs: Double,
		hasPositionalHmd: Boolean = hasQHmd,
		hasInvalidInput: Boolean = false,
		inputsPrevalidated: Boolean = false,
	): Boolean {
		if (!dt.isFinite() || dt < 0.0) {
			resetFilterState(RESET_WARMUP_S)
			return false
		}
		val freshBits = evaluateSlotAndHmdFreshness(
			agesMs = agesMs,
			enforceLiveGuard = enforceLiveGuard,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeMs = hmdAgeMs,
			hasPositionalHmd = hasPositionalHmd,
			inputsPrevalidated = inputsPrevalidated,
		)
		val anyCoreFresh = (freshBits and 1) != 0
		val hmdFresh = (freshBits and 2) != 0
		val anyActiveCoreStale = (freshBits and 4) != 0
		val anyActiveHmdStale = enforceLiveGuard && hasPositionalHmd && !hmdFresh

		// Hold rig-wide SVF4/CoM on global invalid input, transient RF stale packet on any active online core IMU,
		// or stale live positional HMD; offline/optical/quarantined slots isolate per-slot via svfUsableSlotMask.
		if (hasInvalidInput || !anyCoreFresh || anyActiveCoreStale || anyActiveHmdStale) {
			if (svfInitialized && dt > 0.0) {
				staleHoldDtS = min(MAX_DT_S + 1.0, staleHoldDtS + dt)
			}
			svfValid = false
			comValid = false
			svfUsableSlotMask = 0
			return false
		}

		val stepDt = if (svfInitialized) dt + staleHoldDtS else dt
		val isStaleGapReset = svfInitialized && dt > 0.0 && dt <= MAX_DT_S && stepDt > MAX_DT_S
		staleHoldDtS = 0.0
		val resetFilter = !svfInitialized || dt <= 0.0 || stepDt <= 0.0 || stepDt > MAX_DT_S

		if (resetFilter) {
			resetSvfAndComState(isStaleGapReset, hmdFresh, hasQHmd, qhX, qhY, qhZ, qhW)
			return false
		}

		// Exact 4-pole critically-damped SVF step (zero allocations; per-slot stale isolation across all 9 slots)
		val a = WC * stepDt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0

		val activeSlots = when {
			hasLeftArm && hasRightArm -> 9
			hasLeftArm -> 8
			!hasRightArm -> 7
			else -> -1
		}
		var contiguousSteady = activeSlots > 0
		if (contiguousSteady) {
			for (t in 0 until activeSlots) {
				if (!slotFreshScratch[t] || !slotInitialized[t] || slotStaleHoldDtS[t] > 0.0 || slotWarmupRemainingS[t] > 0.0) {
					contiguousSteady = false
					break
				}
			}
		}

		val slotMask: Int
		if (contiguousSteady) {
			for (t in activeSlots until NUM_TRACKERS) {
				if (slotInitialized[t]) {
					slotStaleHoldDtS[t] = min(MAX_DT_S + 1.0, slotStaleHoldDtS[t] + stepDt)
				}
			}
			slotMask = stepContiguousSteadySvf4(activeSlots, a, e, a2, a3)
		} else {
			for (t in 0 until NUM_TRACKERS) {
				stepSlotSvf4(t, slotFreshScratch[t], stepDt, a, e, a2, a3)
			}
			for (t in 0 until NUM_TRACKERS) {
				slotUsableScratch[t] = slotFreshScratch[t] && slotInitialized[t] && (slotWarmupRemainingS[t] <= 0.0)
			}
			slotMask = extractSvfOutputsAndMask(false)
		}
		stepHmdSvf4(hmdFresh, stepDt, a, e, a2, a3, hasQHmd, qhX, qhY, qhZ, qhW)
		val hmdUsable = hmdFresh && hmdSvfInitialized && (hmdWarmupRemainingS <= 0.0)

		// Exact [0.25, 0.90] Hz CoM bandpass step (runs only when CHEST and HMD are both fresh and warmed)
		stepComBandpassGuarded(slotUsableScratch[2] && hmdUsable, stepDt)

		val usableMask = slotMask or (if (hmdUsable) (1 shl 9) else 0)
		return finishStepPostSvf(
			stepDt = stepDt,
			usableMask = usableMask,
			hmdUsable = hmdUsable,
			enforceLiveGuard = enforceLiveGuard,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeMs = hmdAgeMs,
		)
	}

	private fun finishStepPostSvf(
		stepDt: Double,
		usableMask: Int,
		hmdUsable: Boolean,
		enforceLiveGuard: Boolean,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeMs: Double,
	): Boolean {
		elapsedS += stepDt
		if (warmupRemainingS > 0.0) {
			warmupRemainingS = max(0.0, warmupRemainingS - stepDt)
			if (warmupRemainingS > 0.0) {
				svfValid = false
				svfUsableSlotMask = 0
				return false
			}
		}
		svfUsableSlotMask = usableMask
		svfValid = (usableMask and 0x1FF) != 0

		if (!enabled) return true
		val allLockedNow = isLockedGreen()

		// Upright + live-HMD guard for Gram accumulation (keeps SVF4 filter above always warm for AutoHeading!)
		var uprightPostureOk = true
		if (enforceLiveGuard) {
			val guardMode = evaluateLiveUprightGuard(stepDt, hasQHmd, qhX, qhY, qhZ, qhW, hmdAgeMs)
			if (guardMode == 0) return true
			uprightPostureOk = (guardMode == 2)
		}

		// Per-slot outlier magnitude gates: isolate ONLY the offending slot without aborting healthy edges.
		for (t in 0 until NUM_TRACKERS) {
			if (!slotUsableScratch[t]) {
				kFrob[t] = 0.0
				continue
			}
			val aOff = t * 3
			val aSq = aF[aOff] * aF[aOff] + aF[aOff + 1] * aF[aOff + 1] + aF[aOff + 2] * aF[aOff + 2]
			val kOff = t * 9
			var kSq = 0.0
			for (m in 0 until 9) {
				val v = kF[kOff + m]
				kSq += v * v
			}
			val badOutlier = !aSq.isFinite() ||
				aSq > MAX_ACC_MPS2 * MAX_ACC_MPS2 ||
				!kSq.isFinite() ||
				kSq > MAX_K_FROB * MAX_K_FROB
			if (badOutlier) {
				slotUsableScratch[t] = false
				kFrob[t] = 0.0
				svfUsableSlotMask = svfUsableSlotMask and (1 shl t).inv()
				continue
			}
			kFrob[t] = sqrt(kSq)
		}

		// Accumulate causal quiet rotational noise floor (||K_f||_F < 0.8) for online BCLS debiasing
		if (uprightPostureOk && !allLockedNow) {
			for (t in 0 until NUM_TRACKERS) {
				if (!slotUsableScratch[t]) continue
				if (kFrob[t] < BCLS_QUIET_K_FROB_MAX) {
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
		}

		// Rate-invariant dt-weighted Gram updates across solved edges (including auxiliary HIP->CHEST chord)
		for (ed in ALL_EDGES) {
			val edgeIdx = ed.index
			if (!uprightPostureOk && edgeIdx != 0) continue
			if (!isEdgeSolved(edgeIdx)) continue
			if (!slotUsableScratch[ed.parent] || !slotUsableScratch[ed.child]) continue
			val isReportedEdge = isEdgeActive(edgeIdx)
			if (!isReportedEdge && allLockedNow && auxE8PostLockRemainingS <= 0.0) continue
			val lockedEdge = edgeGreen[edgeIdx] && (edgeVerifiedLock[edgeIdx] || allLockedNow)
			val kp = kFrob[ed.parent]
			val kc = kFrob[ed.child]
			val kMax = max(kp, kc)
			val kMin = min(kp, kc)
			val torsoLearning = !lockedEdge && !edgeVerifying[edgeIdx] && isTorsoEdge(edgeIdx)
			val torsoVerifying = !lockedEdge && edgeVerifying[edgeIdx] && isTorsoEdge(edgeIdx)
			val snrWeight: Double
			if (torsoLearning) {
				// Require co-moving parent+child torso segments to reject single-strap hand pokes while accepting gentle walking/bending
				if (kMin < TORSO_CO_MOVE_K_MIN || kMax < TORSO_K_FROB_MIN) continue
				val uRamp = ((kMax - TORSO_K_FROB_MIN) / (TORSO_K_FROB_FULL - TORSO_K_FROB_MIN)).coerceIn(0.0, 1.0)
				snrWeight = uRamp * uRamp
			} else if (torsoVerifying) {
				if (kMin < TORSO_CO_MOVE_K_MIN || kMax < BATCH_MIN_K_FROB) continue
				snrWeight = 1.0
			} else {
				if (kMax < MIN_EDGE_K_FROB) continue
				// Require child rotational excitation on thigh/shin edges so quiet planted-foot squats
				// do not EIV-shrink lower-leg lever arms toward the knee/hip joint.
				if ((edgeIdx == 2 || edgeIdx == 3 || edgeIdx == 4 || edgeIdx == 5) && kc < MIN_EDGE_K_FROB) continue
				snrWeight = 1.0
			}
			val pOff = ed.parent * 9
			val cOff = ed.child * 9
			val apOff = ed.parent * 3
			val acOff = ed.child * 3
			val uCur = uHat[edgeIdx]

			// Bout-local 2D yaw-invariant post-GREEN slip monitor & mounting verification
			if (lockedEdge || edgeVerifying[edgeIdx]) {
				stepEdgeBoutSlipOrVerify(ed, edgeIdx, lockedEdge, isReportedEdge, pOff, cOff, apOff, acOff, uCur, stepDt)
				continue
			}

			// Track parent-child horizontal yaw drift during post-slip / post-verify-fail re-learning (initial cold starts stay unrotated)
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
			val snrDt = stepDt * snrWeight * postureWeight
			val dtW = computeCauchy4Weight(uCur, dScale, snrDt, writeResidual = true)
			edgeWeightedDt[edgeIdx] += dtW
			accumulateEdgeGram6(gram[edgeIdx], rhs[edgeIdx], dtW)
			if ((edgeIdx == 6 || edgeIdx == 7) && !edgeWarmTrusted[edgeIdx]) {
				val aIdx = edgeIdx - 6
				val dtWArm = computeCauchy4Weight(uHeadingArmHat[aIdx], dScale, snrDt, writeResidual = false)
				armWeightedDt[aIdx] += dtWArm
				accumulateEdgeGram6(armGram[aIdx], armRhs[aIdx], dtWArm)
			}
		}

		// Defer 1 Hz solves, stability history, and CHEST->HEAD updates until upright posture resumes
		if (!uprightPostureOk) return true

		// When all active edges are locked GREEN, bound auxiliary E8 solves to a short grace window, then short-circuit!
		if (allLockedNow && auxE8PostLockRemainingS > 0.0) {
			auxE8PostLockRemainingS = max(0.0, auxE8PostLockRemainingS - stepDt)
		}
		val dirEdgeIdx = IkDefaults.EDGE_HIP_CHEST_DIRECT
		val auxE8NeedsSolve = !isEdgeActive(dirEdgeIdx) &&
			isEdgeSolved(dirEdgeIdx) &&
			(!edgeGreen[dirEdgeIdx] || edgeVerifying[dirEdgeIdx]) &&
			(auxE8PostLockRemainingS > 0.0)
		if (allLockedNow && !auxE8NeedsSolve) return true

		// Also accumulate CHEST(2)->HEAD 3x3 Gram while active edges are still learning (requires CHEST and HMD usable)
		if (!allLockedNow) {
			if (slotUsableScratch[2] && hmdUsable) {
				val chKOff = 2 * 9
				val chAOff = 2 * 3
				val yh0 = ahF[0] - aF[chAOff + 0]
				val yh1 = ahF[1] - aF[chAOff + 1]
				val yh2 = ahF[2] - aF[chAOff + 2]
				if (hmdInstOmegaDegS <= 180.0 && yh0.isFinite() && yh1.isFinite() && yh2.isFinite() && (yh0 * yh0 + yh1 * yh1 + yh2 * yh2) < MAX_ACC_MPS2 * MAX_ACC_MPS2) {
					for (i in 0 until 3) {
						val k0i = kF[chKOff + i]
						val k1i = kF[chKOff + 3 + i]
						val k2i = kF[chKOff + 6 + i]
						rhsCh[i] += stepDt * (k0i * yh0 + k1i * yh1 + k2i * yh2)
						for (j in i until 3) {
							val v = stepDt * (k0i * kF[chKOff + j] + k1i * kF[chKOff + 3 + j] + k2i * kF[chKOff + 6 + j])
							gramCh[i * 3 + j] += v
							if (j != i) gramCh[j * 3 + i] += v
						}
					}
				}
			}

			tAccumS += stepDt
			nUpdates++
		}

		if (elapsedS >= nextSolveAtS) {
			solveAndCheckGreen(elapsedS)
			nextSolveAtS = elapsedS + 1.0
		}
		return true
	}

	private fun extractSvfOutputsAndMask(hmdUsable: Boolean): Int {
		var mask = if (hmdUsable) (1 shl 9) else 0
		for (t in 0 until NUM_TRACKERS) {
			val aOff = t * 3
			val kOff = t * 9
			if (!slotUsableScratch[t]) {
				aF[aOff + 0] = 0.0
				aF[aOff + 1] = 0.0
				aF[aOff + 2] = 0.0
				for (m in 0 until 9) kF[kOff + m] = 0.0
				continue
			}
			mask = mask or (1 shl t)
			val base = t * CHANNELS_PER_TRACKER
			aF[aOff + 0] = y4[base + 0]
			aF[aOff + 1] = y4[base + 1]
			aF[aOff + 2] = y4[base + 2]
			for (m in 0 until 9) {
				val c = base + 3 + m
				kF[kOff + m] = WC2 * (y2[c] - 2.0 * y3[c] + y4[c])
			}
		}
		return mask
	}

	private fun stepSvf4ChannelRange(
		startCh: Int,
		endCh: Int,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
	) {
		for (i in startCh until endCh) {
			val xn = xNow[i]
			val u = 0.5 * (xPrev[i] + xn)
			xPrev[i] = xn
			val e1 = y1[i] - u
			val e2 = y2[i] - u
			val e3 = y3[i] - u
			val e4 = y4[i] - u
			y1[i] = u + e * e1
			y2[i] = u + e * (e2 + a * e1)
			y3[i] = u + e * (e3 + a * e2 + a2 * e1)
			y4[i] = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
		}
	}

	private fun stepContiguousSteadySvf4(
		activeSlots: Int,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
	): Int {
		stepSvf4ChannelRange(0, activeSlots * CHANNELS_PER_TRACKER, a, e, a2, a3)
		for (t in 0 until activeSlots) {
			slotUsableScratch[t] = true
			val base = t * CHANNELS_PER_TRACKER
			val aOff = t * 3
			val kOff = t * 9
			aF[aOff + 0] = y4[base + 0]
			aF[aOff + 1] = y4[base + 1]
			aF[aOff + 2] = y4[base + 2]
			for (m in 0 until 9) {
				val c = base + 3 + m
				kF[kOff + m] = WC2 * (y2[c] - 2.0 * y3[c] + y4[c])
			}
		}
		for (t in activeSlots until NUM_TRACKERS) {
			slotUsableScratch[t] = false
			val aOff = t * 3
			val kOff = t * 9
			aF[aOff + 0] = 0.0
			aF[aOff + 1] = 0.0
			aF[aOff + 2] = 0.0
			for (m in 0 until 9) kF[kOff + m] = 0.0
		}
		return (1 shl activeSlots) - 1
	}

	private fun updateHmdNeckPivot(hasQHmd: Boolean, qhX: Double, qhY: Double, qhZ: Double, qhW: Double) {
		if (hasQHmd) {
			IkMath.quatToMat3(qhX, qhY, qhZ, qhW, rHmdScratch, 0)
			pHmdSvf[0] = pHmdLatest[0] + headShiftM * rHmdScratch[2] - neckLengthM * rHmdScratch[1]
			pHmdSvf[1] = pHmdLatest[1] + headShiftM * rHmdScratch[5] - neckLengthM * rHmdScratch[4]
			pHmdSvf[2] = pHmdLatest[2] + headShiftM * rHmdScratch[8] - neckLengthM * rHmdScratch[7]
		} else {
			pHmdSvf[0] = pHmdLatest[0]
			pHmdSvf[1] = pHmdLatest[1]
			pHmdSvf[2] = pHmdLatest[2]
		}
	}

	private fun packComInputs() {
		val chBase = 2 * CHANNELS_PER_TRACKER
		for (i in 0 until 3) {
			val av = xNow[chBase + i]
			comXNow[i] = if (av.isFinite()) av else 0.0
			comXNow[3 + i] = pHmdSvf[i]
		}
		System.arraycopy(xNow, chBase + 3, comXNow, 6, 9)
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
		comStaleHoldDtS = 0.0
		comWarmupRemainingS = COM_WARMUP_S
		comValid = false
	}

	private fun resetSvfAndComState(
		isStaleGapReset: Boolean,
		hmdFresh: Boolean,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
	) {
		for (t in 0 until NUM_TRACKERS) {
			val base = t * CHANNELS_PER_TRACKER
			if (slotFreshScratch[t]) {
				System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_TRACKER)
				System.arraycopy(xNow, base, y1, base, CHANNELS_PER_TRACKER)
				System.arraycopy(xNow, base, y2, base, CHANNELS_PER_TRACKER)
				System.arraycopy(xNow, base, y3, base, CHANNELS_PER_TRACKER)
				System.arraycopy(xNow, base, y4, base, CHANNELS_PER_TRACKER)
				slotInitialized[t] = true
			} else {
				slotInitialized[t] = false
			}
			slotStaleHoldDtS[t] = 0.0
			slotWarmupRemainingS[t] = 0.0
		}
		if (hmdFresh) {
			updateHmdNeckPivot(hasQHmd, qhX, qhY, qhZ, qhW)
			if (hasQHmd) {
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				hasPrevHmdOmegaQ = true
			} else {
				hasPrevHmdOmegaQ = false
			}
			hmdInstOmegaDegS = 0.0
			for (i in 0 until 3) {
				val v = pHmdSvf[i]
				phPrev[i] = v
				py1[i] = v
				py2[i] = v
				py3[i] = v
				py4[i] = v
				ahF[i] = 0.0
			}
			hmdSvfInitialized = true
		} else {
			hasPrevHmdOmegaQ = false
			hmdInstOmegaDegS = 0.0
			hmdSvfInitialized = false
		}
		hmdStaleHoldDtS = 0.0
		hmdWarmupRemainingS = 0.0

		if (hmdFresh && slotFreshScratch[2]) {
			packComInputs()
			seedComBandpassState()
		} else {
			comInitialized = false
			comStaleHoldDtS = 0.0
			comWarmupRemainingS = COM_WARMUP_S
			comValid = false
			aComCh.fill(0.0)
			ahCom.fill(0.0)
			kComCh.fill(0.0)
		}
		svfInitialized = true
		svfValid = false
		svfUsableSlotMask = 0
		hasHmdVelAnchor = false
		hmdSpdLatest = 0.0
		hmdRotDegSLatest = 0.0
		warmupRemainingS = if (isStaleGapReset) STALE_RECOVERY_WARMUP_S else RESET_WARMUP_S
	}

	private fun stepSlotSvf4(
		slot: Int,
		slotFresh: Boolean,
		stepDt: Double,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
	) {
		val base = slot * CHANNELS_PER_TRACKER
		if (!slotFresh) {
			if (slotInitialized[slot]) {
				slotStaleHoldDtS[slot] = min(MAX_DT_S + 1.0, slotStaleHoldDtS[slot] + stepDt)
			}
			return
		}
		if (!slotInitialized[slot]) {
			System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y1, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y2, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y3, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y4, base, CHANNELS_PER_TRACKER)
			slotInitialized[slot] = true
			slotStaleHoldDtS[slot] = 0.0
			slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
			return
		}
		val holdDt = slotStaleHoldDtS[slot]
		slotStaleHoldDtS[slot] = 0.0
		val slotDt = if (holdDt > 0.0) stepDt + holdDt else stepDt
		if (holdDt > 0.0 && slotDt > MAX_DT_S) {
			System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y1, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y2, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y3, base, CHANNELS_PER_TRACKER)
			System.arraycopy(xNow, base, y4, base, CHANNELS_PER_TRACKER)
			slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
			return
		}
		val aa: Double
		val ee: Double
		val aa2: Double
		val aa3: Double
		if (holdDt > 0.0) {
			aa = WC * slotDt
			ee = exp(-aa)
			aa2 = 0.5 * aa * aa
			aa3 = aa2 * aa / 3.0
		} else {
			aa = a
			ee = e
			aa2 = a2
			aa3 = a3
		}
		stepSvf4ChannelRange(base, base + CHANNELS_PER_TRACKER, aa, ee, aa2, aa3)
		if (slotWarmupRemainingS[slot] > 0.0) {
			slotWarmupRemainingS[slot] = max(0.0, slotWarmupRemainingS[slot] - stepDt)
		}
	}

	private fun stepHmdSvf4(
		hmdFresh: Boolean,
		stepDt: Double,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
	) {
		if (!hmdFresh) {
			if (hmdSvfInitialized) {
				hmdStaleHoldDtS = min(MAX_DT_S + 1.0, hmdStaleHoldDtS + stepDt)
			}
			return
		}
		updateHmdNeckPivot(hasQHmd, qhX, qhY, qhZ, qhW)
		val holdDt = hmdStaleHoldDtS
		hmdStaleHoldDtS = 0.0
		val hmdDt = if (holdDt > 0.0) stepDt + holdDt else stepDt
		val needSeed = !hmdSvfInitialized || (holdDt > 0.0 && hmdDt > MAX_DT_S)
		if (hasQHmd) {
			if (needSeed || !hasPrevHmdOmegaQ) {
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				hasPrevHmdOmegaQ = true
				hmdInstOmegaDegS = 0.0
			} else if (hmdDt > 1e-4) {
				val instDegS = min(
					2000.0,
					IkMath.quatAngleDeg(
						qhX,
						qhY,
						qhZ,
						qhW,
						prevHmdOmegaQ[0],
						prevHmdOmegaQ[1],
						prevHmdOmegaQ[2],
						prevHmdOmegaQ[3],
					) /
						hmdDt,
				)
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				val alpha = hmdDt / (0.04 + hmdDt)
				hmdInstOmegaDegS += alpha * (instDegS - hmdInstOmegaDegS)
			}
		} else {
			hasPrevHmdOmegaQ = false
			hmdInstOmegaDegS = 0.0
		}
		if (needSeed) {
			for (i in 0 until 3) {
				val v = pHmdSvf[i]
				phPrev[i] = v
				py1[i] = v
				py2[i] = v
				py3[i] = v
				py4[i] = v
				ahF[i] = 0.0
			}
			hmdSvfInitialized = true
			hmdWarmupRemainingS = STALE_RECOVERY_WARMUP_S
			return
		}
		val aa: Double
		val ee: Double
		val aa2: Double
		val aa3: Double
		if (holdDt > 0.0) {
			aa = WC * hmdDt
			ee = exp(-aa)
			aa2 = 0.5 * aa * aa
			aa3 = aa2 * aa / 3.0
		} else {
			aa = a
			ee = e
			aa2 = a2
			aa3 = a3
		}
		for (i in 0 until 3) {
			val pn = pHmdSvf[i]
			val pu = 0.5 * (phPrev[i] + pn)
			phPrev[i] = pn
			val pe1 = py1[i] - pu
			val pe2 = py2[i] - pu
			val pe3 = py3[i] - pu
			val pe4 = py4[i] - pu
			py1[i] = pu + ee * pe1
			py2[i] = pu + ee * (pe2 + aa * pe1)
			py3[i] = pu + ee * (pe3 + aa * pe2 + aa2 * pe1)
			py4[i] = pu + ee * (pe4 + aa * pe3 + aa2 * pe2 + aa3 * pe1)
			ahF[i] = WC2 * (py2[i] - 2.0 * py3[i] + py4[i])
		}
		if (hmdWarmupRemainingS > 0.0) {
			hmdWarmupRemainingS = max(0.0, hmdWarmupRemainingS - stepDt)
		}
	}

	private fun stepComBandpassGuarded(comReady: Boolean, stepDt: Double) {
		if (!comReady) {
			if (comInitialized) {
				comStaleHoldDtS = min(MAX_DT_S + 1.0, comStaleHoldDtS + stepDt)
			}
			comValid = false
			return
		}
		packComInputs()
		val holdDt = comStaleHoldDtS
		comStaleHoldDtS = 0.0
		val comDt = if (holdDt > 0.0) stepDt + holdDt else stepDt
		if (!comInitialized || (holdDt > 0.0 && comDt > MAX_DT_S)) {
			seedComBandpassState()
			return
		}
		stepComBandpass(comDt)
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
		val eh = exp(-COM_HP_WC * stepDt)
		val oneMinusEh = 1.0 - eh
		for (i in 0 until comChCount) {
			val xn = comXNow[i]
			val u = 0.5 * (comXPrev[i] + xn)
			comXPrev[i] = xn
			val e1 = comY1[i] - u
			val e2 = comY2[i] - u
			val e3 = comY3[i] - u
			val e4 = comY4[i] - u
			val ny1 = u + ec * e1
			val ny2 = u + ec * (e2 + ac * e1)
			val ny3 = u + ec * (e3 + ac * e2 + ac2 * e1)
			val ny4 = u + ec * (e4 + ac * e3 + ac2 * e2 + ac3 * e1)
			comY1[i] = ny1
			comY2[i] = ny2
			comY3[i] = ny3
			comY4[i] = ny4

			val hpIn = if (i < 3) ny4 else COM_LP_WC2 * (ny2 - 2.0 * ny3 + ny4)
			val hp1 = eh * comHp1[i] + oneMinusEh * hpIn
			val h1 = hpIn - hp1
			val hp2 = eh * comHp2[i] + oneMinusEh * h1
			comHp1[i] = hp1
			comHp2[i] = hp2
			val bp = h1 - hp2
			when {
				i < 3 -> aComCh[i] = bp
				i < 6 -> ahCom[i - 3] = bp
				else -> kComCh[i - 6] = bp
			}
		}
	}

	/**
	 * Evaluates live HMD motion, protected standing height reference, and upright posture gate.
	 * Returns `0` to skip Gram updates on this tick, `1` for non-upright E0-only learning,
	 * or `2` for full upright posture learning.
	 */
	private fun evaluateLiveUprightGuard(
		stepDt: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeMs: Double,
	): Int {
		val sp = activeSharedPosture
		val hmdLive: Boolean
		val uprightPostureOk: Boolean
		val rHipY: Double
		val rChY: Double
		val rLthY: Double
		val rRthY: Double
		val rLshY: Double
		val rRshY: Double
		if (sp != null) {
			yStandRef = sp.yStandM
			yStandRefSamples = sp.yStandSamples
			hmdSpdLatest = sp.hmdSpdLatest
			hmdRotDegSLatest = sp.hmdRotDegSLatest
			hmdLive = sp.hmdLive
			uprightPostureOk = sp.uprightOtpe
			rHipY = sp.rUpY[0]
			rChY = sp.rUpY[2]
			rLthY = sp.rUpY[3]
			rRthY = sp.rUpY[4]
			rLshY = sp.rUpY[5]
			rRshY = sp.rUpY[6]
		} else {
			if (!hasHmdVelAnchor) {
				setHmdVelAnchor(hasQHmd, qhX, qhY, qhZ, qhW)
				hmdSpdLatest = 0.0
				hmdRotDegSLatest = 0.0
			} else {
				val dWin = elapsedS - hmdVelAnchorClockS
				if (dWin >= 0.20) {
					val dx = pHmdLatest[0] - hmdVelAnchorPos[0]
					val dy = pHmdLatest[1] - hmdVelAnchorPos[1]
					val dz = pHmdLatest[2] - hmdVelAnchorPos[2]
					hmdSpdLatest = sqrt(dx * dx + dy * dy + dz * dz) / dWin
					hmdRotDegSLatest = if (hasQHmd) {
						IkMath.quatAngleDeg(
							qhX,
							qhY,
							qhZ,
							qhW,
							hmdVelAnchorQ[0],
							hmdVelAnchorQ[1],
							hmdVelAnchorQ[2],
							hmdVelAnchorQ[3],
						) /
							dWin
					} else {
						0.0
					}
					setHmdVelAnchor(hasQHmd, qhX, qhY, qhZ, qhW)
				}
			}

			rHipY = rAdjLatest[0 * 9 + 4]
			rChY = rAdjLatest[2 * 9 + 4]
			rLthY = rAdjLatest[3 * 9 + 4]
			rRthY = rAdjLatest[4 * 9 + 4]
			rLshY = rAdjLatest[5 * 9 + 4]
			rRshY = rAdjLatest[6 * 9 + 4]
			hmdLive = (hmdAgeMs <= hmdMaxAgeMs) && (hmdRotDegSLatest > 0.8 || hmdSpdLatest > 0.015)
			val expectedEyeH = getExpectedEyeHeightM()
			val phY = pHmdLatest[1]
			val hmdPosValid = phY.isFinite() &&
				(pHmdLatest[0] * pHmdLatest[0] + phY * phY + pHmdLatest[2] * pHmdLatest[2] > 1e-6) &&
				(phY > 0.25 || hmdLive)
			val strictUpright = (rHipY > 0.90 && rChY > 0.90 && rLthY > 0.88 && rRthY > 0.88 && rLshY > 0.80 && rRshY > 0.80)
			val veryUpright = (rHipY > 0.92 && rChY > 0.92 && rLthY > 0.92 && rRthY > 0.92 && rLshY > 0.85 && rRshY > 0.85)

			// Protected standing height reference (rate-invariant tau=15s EMA, immune to HMD-on-table collapse)
			if (hmdLive && !externalHmdOffHead && hmdPosValid && veryUpright) {
				if (yStandRefSamples < 50) {
					yStandRef = if (yStandRefSamples == 0) phY else 0.9 * yStandRef + 0.1 * phY
					yStandRefSamples++
				} else if (phY >= yStandRef - 0.12 * expectedEyeH) {
					val alpha = (1.0 - exp(-stepDt / 15.0)).coerceIn(0.0, 0.05)
					yStandRef += alpha * (phY - yStandRef)
				}
			}

			// Sustained step-shift re-anchor (e.g. mid-session +-50 cm floor jump while worn & upright)
			if (yStandRefSamples >= 5) {
				if (!hmdPosValid || !strictUpright || externalHmdOffHead || abs(phY - yStandRef) <= 0.12 * expectedEyeH) {
					resetYStandStepCandidate()
				} else if (!hmdLive) {
					yStandStepFrozenS += stepDt
					if (yStandStepFrozenS > 1.0) {
						resetYStandStepCandidate()
					}
				} else {
					yStandStepFrozenS = 0.0
					if (veryUpright) {
						if (yStandStepCount > 0 && abs(phY - yStandStepSumY / yStandStepCount) > 0.12) {
							yStandStepDwellS = stepDt
							yStandStepSumY = phY
							yStandStepCount = 1
						} else {
							yStandStepDwellS += stepDt
							yStandStepSumY += phY
							yStandStepCount += 1
						}
						if (yStandStepDwellS >= 2.5 && yStandStepCount > 0) {
							yStandRef = yStandStepSumY / yStandStepCount
							yStandRefSamples = max(yStandRefSamples, 50)
							resetYStandStepCandidate()
						}
					}
				}
			} else {
				resetYStandStepCandidate()
			}

			val heightOk = (yStandRefSamples < 5) || (phY >= yStandRef - 0.16 * expectedEyeH)
			val minUpperUp = min(min(rHipY, rChY), min(rLthY, rRthY))
			val maxShinUp = max(rLshY, rRshY)
			uprightPostureOk = heightOk && minUpperUp >= 0.65 && maxShinUp >= 0.45
		}

		if (externalE0Disturbed) {
			e0DisturbCooldownS = E0_DISTURB_COOLDOWN_S
		} else if (e0DisturbCooldownS > 0.0) {
			e0DisturbCooldownS = max(0.0, e0DisturbCooldownS - stepDt)
		}

		if (!hmdLive) {
			return 0
		}
		if (!uprightPostureOk) {
			val rWaistY = rAdjLatest[1 * 9 + 4]
			val e0NeedsLearn = isEdgeSolved(0) &&
				!edgeVerifying[0] &&
				!edgeGreen[0]
			val e0BendCrouchKneelOk = e0NeedsLearn &&
				!externalHmdOffHead &&
				!externalE0Disturbed &&
				e0DisturbCooldownS <= 0.0 &&
				rHipY >= 0.40 &&
				rWaistY >= 0.35 &&
				rChY >= 0.50 &&
				(max(rLthY, rRthY) >= 0.65 || min(rLthY, rRthY) >= 0.35)
			return if (e0BendCrouchKneelOk) 1 else 0
		}
		return 2
	}

	// =========================================================================
	// 4. 1 Hz BCLS Edge Solve, Verification & Slip Detection
	// =========================================================================

	private fun stepEdgeBoutSlipOrVerify(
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
		val y0 = aF[acOff + 0] - aF[apOff + 0]
		val y1Raw = aF[acOff + 1] - aF[apOff + 1]
		val y2Raw = aF[acOff + 2] - aF[apOff + 2]
		val ySqRaw = y0 * y0 + y1Raw * y1Raw + y2Raw * y2Raw
		if (ySqRaw < VERIFY_MIN_Y_MPS2 * VERIFY_MIN_Y_MPS2 ||
			(lockedEdge && (elapsedS - slipLastBoutClockS[edgeIdx]) < SLIP_BOUT_SEP_S)
		) {
			return
		}
		if (lockedEdge && slipExcS[edgeIdx] == 0.0) {
			clearEdgeBoutStats(edgeIdx)
		} else if (!lockedEdge && verExcS[edgeIdx] == 0.0) {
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
			slipSumY2[edgeIdx] += stepDt * ySqRaw
			slipExcS[edgeIdx] += stepDt
			if (slipExcS[edgeIdx] >= SLIP_BOUT_EXC_S &&
				slipSumY2[edgeIdx] >= SLIP_BOUT_MIN_Y2 &&
				elapsedS >= verNextEigCheckS[edgeIdx]
			) {
				verNextEigCheckS[edgeIdx] = elapsedS + 1.0
				if (evaluateBoutInnovation(edgeIdx, SLIP_BOUT_MIN_Y2, uCur)) {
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
					if (!relearned) {
						gram[edgeIdx].fill(0.0)
						rhs[edgeIdx].fill(0.0)
						edgeWeightedDt[edgeIdx] = 0.0
					}
				}
			}
		} else {
			verSumY2[edgeIdx] += stepDt * ySqRaw
			verExcS[edgeIdx] += stepDt
			if (verExcS[edgeIdx] >= VERIFY_MIN_EXC_S &&
				verSumY2[edgeIdx] >= VERIFY_MIN_Y2 &&
				elapsedS >= verNextEigCheckS[edgeIdx]
			) {
				verNextEigCheckS[edgeIdx] = elapsedS + 1.0
				if (evaluateBoutInnovation(edgeIdx, VERIFY_MIN_Y2, uCur)) {
					val relRms = boutLastRelRms
					val duMaxM = boutLastDuM
					val verMinEig = boutLastMinEig
					lastVerifyRelRms[edgeIdx] = relRms
					lastVerifyDuM[edgeIdx] = duMaxM
					lastVerifyMinEig[edgeIdx] = verMinEig
					verSumY2[edgeIdx] = 0.0
					verExcS[edgeIdx] = 0.0
					var relearned = false
					val verifyPassed = (duMaxM <= VERIFY_MAX_DU_M) &&
						(relRms <= VERIFY_MAX_REL_RMS) &&
						!(relRms > SLIP_MAX_REL_RMS && duMaxM > VERIFY_REL_DU_GATE_M)
					if (verifyPassed) {
						edgeVerifying[edgeIdx] = false
						edgeVerifiedLock[edgeIdx] = true
						edgeGreen[edgeIdx] = true
						edgeSuspectedSlip[edgeIdx] = false
						val eigReq = greenMinEigThresh(edgeIdx)
						if (edgeMinEig[edgeIdx] < eigReq) edgeMinEig[edgeIdx] = eigReq
						edgeStabCm[edgeIdx] = 0.0
						onlineStrapVersion++
						publishHeadingSnapshot()
						if (isReportedEdge) {
							LogManager.info(
								"[OnlineTrackerPositionEstimator] Edge ${ed.name} verified unchanged " +
									"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)})",
							)
						}
					} else {
						relearned = true
						resetEdgeForYawAlignedRelearn(edgeIdx, boutLastCos, boutLastSin)
						if (isReportedEdge) {
							LogManager.info(
								"[OnlineTrackerPositionEstimator] Edge ${ed.name} strap movement detected " +
									"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)}); re-learning from nominal",
							)
						}
					}
					if (!relearned) {
						gram[edgeIdx].fill(0.0)
						rhs[edgeIdx].fill(0.0)
						edgeWeightedDt[edgeIdx] = 0.0
					}
					if (isReportedEdge) {
						lastSnapshot = buildSnapshot()
					}
				}
			}
		}
	}

	/** Solves active and auxiliary edges via zero-alloc in-place Cholesky & cyclic Jacobi and updates GREEN flags. */
	@JvmOverloads
	fun solveAndCheckGreen(tNowS: Double = elapsedS): StrapSnapshot {
		val allLockedNow = isLockedGreen()
		var anyOnlineStateChanged = false
		refreshBclsNoiseMatrices()
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			if (edgeVerifying[e] || (edgeGreen[e] && (edgeVerifiedLock[e] || allLockedNow))) continue
			val r = rhs[e]
			val pr = uPrior[e]
			val lam = edgeLambda[e]
			prepareBclsDebiasedGram(ed)
			for (i in 0 until 6) {
				solveRhs6[i] = r[i] + lam * pr[i]
				val rowOff = i * 6
				for (j in 0 until 6) {
					solveMat6Flat[rowOff + j] = bclsG6[rowOff + j] + if (i == j) lam else 0.0
				}
			}
			val ok = IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat)
			val dstOn = uOnlineHat[e]
			System.arraycopy(if (ok) solveX6 else pr, 0, dstOn, 0, 6)
			clampEdgeAnatomical(e, dstOn)
			anyOnlineStateChanged = true
			if ((e == 6 || e == 7) && !edgeWarmTrusted[e]) {
				val aIdx = e - 6
				val armNom = uMinimax[e]
				val armR = armRhs[aIdx]
				prepareBclsDebiasedGram(ed, armGram[aIdx], armWeightedDt[aIdx])
				for (i in 0 until 6) {
					solveRhs6[i] = armR[i] + COLD_LAMBDA * armNom[i]
					val rowOff = i * 6
					for (j in 0 until 6) {
						solveMat6Flat[rowOff + j] = bclsG6[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
					}
				}
				val okArm = IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat)
				val armDst = uHeadingArmOnlineHat[aIdx]
				System.arraycopy(if (okArm) solveX6 else armNom, 0, armDst, 0, 6)
				clampEdgeAnatomical(e, armDst)
			}
			fuseEdgeWithCachedBg(e)
		}

		// Solve CHEST->HEAD 3x3 (uChHat is unpersisted so always use COLD_LAMBDA even on warmStart)
		if (!allLockedNow) {
			for (i in 0 until 3) {
				solveRhs3[i] = rhsCh[i] + COLD_LAMBDA * uChPrior[i]
				val rowOff = i * 3
				for (j in 0 until 3) {
					solveMat3Flat[rowOff + j] = gramCh[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
				}
			}
			val okCh = IkMath.solveSpdCholeskyInPlace(3, solveMat3Flat, solveRhs3, solveX3, solveL3Flat)
			System.arraycopy(if (okCh) solveX3 else uChPrior, 0, uChHat, 0, 3)
			clampVec3(uChHat, 0, 0.55)
		}
		publishHeadingSnapshot()

		// Store snapshot in ring buffer
		val slot = histWrite % HIST_CAP
		histTime[slot] = tNowS
		val hBuf = histU[slot]
		for (e in 0 until totalEdges) {
			System.arraycopy(uHat[e], 0, hBuf, e * 6, 6)
		}
		histWrite++
		if (histCount < HIST_CAP) histCount++

		// Find most recent snapshot at least (STAB_WINDOW_S - 0.5) ago
		var prevSlot = -1
		for (back in 1 until histCount) {
			val idx = (histWrite - 1 - back + HIST_CAP * 16) % HIST_CAP
			if (tNowS - histTime[idx] >= STAB_WINDOW_S - 0.5) {
				prevSlot = idx
				break
			}
		}

		var allG = true
		var anyVerifying = false
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			val isRep = isEdgeActive(e)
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
				val dp = normDiff3(cur, 0, prev, off)
				val dc = normDiff3(cur, 3, prev, off + 3)
				max(dp, dc)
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

		if (allG && !anyVerifying) {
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

	private fun bgFusionMinEigThresh(e: Int): Double = if (e == 0 || e == 1 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) {
		TORSO_SIGMA_MIN_THRESH
	} else {
		SIGMA_MIN_THRESH
	}

	/**
	 * Fuses validated GREEN (`minEigBg >= bgFusionMinEigThresh(e) && slipCleanBg`) [BackgroundReferenceEstimator]
	 * lever arms `uBg` + `gBg` (in raw unmounted `r_adj` frame!) with decoupled causal [uOnlineHat]
	 * via zero-alloc 6x6 SPD Cholesky. Guards strictly on `mountEpoch` and post-GREEN slip status,
	 * excludes upper-arm edges `E6/E7` cleanly, never double-counts repeated 30 s publications, and
	 * keeps `0 B/tick` on unchanged `solveSeq`.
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
			if (e == 6 || e == 7) {
				bgLastSlipClean[e] = false
				bgLastHasRhs[e] = false
				bgLastMinEig[e] = 0.0
				if (!edgeVerifying[e]) {
					System.arraycopy(uOnlineHat[e], 0, uHat[e], 0, 6)
					edgeMinEig[e] = edgeOnlineMinEig[e]
					if (!edgeWarmTrusted[e]) {
						System.arraycopy(uHeadingArmOnlineHat[e - 6], 0, uHeadingArmHat[e - 6], 0, 6)
					}
				}
				continue
			}
			val minEig = bgRes.minEigBg[e]
			val bgOk = bgRes.slipCleanBg[e] &&
				minEig.isFinite() &&
				minEig >= bgFusionMinEigThresh(e) &&
				!edgeSuspectedSlip[e] &&
				!edgeVerifying[e] &&
				isFiniteArray(bgRes.uBg[e], 6) &&
				isFiniteArray(bgRes.gBg[e], 36)
			if (bgOk) {
				val uBgSrc = bgRes.uBg[e]
				val duBg = if (bgHasPrevU[e]) {
					val dp = normDiff3(uBgSrc, 0, bgLastPrevU[e], 0)
					val dc = normDiff3(uBgSrc, 3, bgLastPrevU[e], 3)
					max(dp, dc)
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
					if ((e == 6 || e == 7) && !edgeWarmTrusted[e]) {
						System.arraycopy(uHeadingArmOnlineHat[e - 6], 0, uHeadingArmHat[e - 6], 0, 6)
					}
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
	 * Wave 4B M4a: 2-window disjoint pure-window strap re-anchor (`E0..E5` ONLY; `E6/E7` arms and
	 * `E8` excluded). Compares BgRef pure-window `uWinBg[e]` against frozen `uOnlineHat[e]`; two
	 * disjoint clean windows (`>= 300 s` apart) with `>= 5.0 cm` shift on the same side (`cos >= 0.70`)
	 * cleanly re-anchor `uOnlineHat[e]`, immediately update `uHat[e]`, and flag `gPrior[e]` reset.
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
			val mag2 = max(normP2, normC2)

			if (mag2 < M4A_SHIFT_THRESH_M) {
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
				gram[e].fill(0.0)
				rhs[e].fill(0.0)
				edgeWeightedDt[e] = 0.0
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
				// Clear stale pre-wipe BgRef fusion for this edge so uHat immediately tracks re-anchored uOnlineHat
				bgLastSlipClean[e] = false
				bgLastHasRhs[e] = false
				bgLastMinEig[e] = 0.0
				bgHasPrevU[e] = false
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

	/** Monotonic version bumped whenever frozen online strap estimates or edge lock flags change (`0 B/tick`). */
	fun getOnlineStrapVersion(): Long = onlineStrapVersion

	/**
	 * Copies frozen `uOnlineHat` (`totalEdges * 6` doubles) into [dst54] and returns the bitmask of
	 * locked edges (`0 B/tick`).
	 */
	fun copyOnlineStrapSnapshot(dst54: DoubleArray): Int {
		val allLockedNow = isLockedGreen()
		var lockedMask = 0
		val n = min(totalEdges, dst54.size / 6)
		for (e in 0 until n) {
			System.arraycopy(uOnlineHat[e], 0, dst54, e * 6, 6)
			if (isEdgeSolved(e) && edgeGreen[e] && !edgeVerifying[e] && (edgeVerifiedLock[e] || allLockedNow)) {
				lockedMask = lockedMask or (1 shl e)
			}
		}
		return lockedMask
	}

	/** Returns and clears the bitmask of edges (`E0..E5`) re-anchored by M4a since the last consumption. */
	fun consumePendingBgPriorReanchorMask(): Int {
		val m = pendingBgPriorReanchorMask
		pendingBgPriorReanchorMask = 0
		return m
	}

	internal fun isM4aPendingForTest(edgeIndex: Int): Boolean = edgeIndex in 0 until M4A_EDGE_COUNT && m4aHasPending[edgeIndex]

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

	// =========================================================================
	// 5. Background Reference Estimator Strap Fusion
	// =========================================================================

	/**
	 * Clears cached [BackgroundReferenceEstimator] strap fusion state (e.g. when the background
	 * reference estimator is disabled) and reverts active edges cleanly back to decoupled causal
	 * online estimates.
	 */
	fun clearBackgroundState() {
		lastAppliedBgSeq = -1L
		bgHasCachedRes = false
		bgCachedMountEpoch = -1
		bgLastSlipClean.fill(false)
		bgLastHasRhs.fill(false)
		bgLastMinEig.fill(0.0)
		bgHasPrevU.fill(false)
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
		val canFuse = e != 6 &&
			e != 7 &&
			bgHasCachedRes &&
			bgCachedMountEpoch == currentMountEpoch &&
			bgLastSlipClean[e] &&
			bgLastMinEig[e] >= bgFusionMinEigThresh(e) &&
			!edgeSuspectedSlip[e] &&
			!edgeVerifying[e]
		if (!canFuse) {
			System.arraycopy(uOnlineHat[e], 0, uHat[e], 0, 6)
			edgeMinEig[e] = edgeOnlineMinEig[e]
			if ((e == 6 || e == 7) && !edgeWarmTrusted[e]) {
				System.arraycopy(uHeadingArmOnlineHat[e - 6], 0, uHeadingArmHat[e - 6], 0, 6)
			}
			return
		}
		val eigLv = max(0.0, edgeOnlineMinEig[e])
		val gBg = bgLastGBg[e]
		val uBg = bgLastUBg[e]
		// Warm-trusted edges use unbiased (gBg, rhsBg) with WARM_LAMBDA to prevent z=0 shrinkage;
		// cold edges use exp3 fusion with a modest E0 torso cold-prior floor (15.0) so marginal E0
		// blends smoothly with anatomical uOnlineHat while well-excited edges converge fully to uBg.
		val useRhs = edgeWarmTrusted[e] && bgLastHasRhs[e]
		val rhsBg = bgLastRhsBg[e]
		val isLegEdge = e in 2..5
		val wOnline = if (useRhs) {
			max(eigLv, WARM_LAMBDA)
		} else if (e == 0) {
			max(eigLv, 15.0)
		} else if (isLegEdge) {
			max(eigLv, 20.0)
		} else {
			eigLv
		}
		// Keep already-GREEN online leg edges conservative across ALL axes (especially high-stiffness axial Y):
		// wOnline is scalar isotropic eigLv while gBg is anisotropic (axial Y diagonal ~10-20x minEigBg), so cap
		// max diagonal of (gBg * bgScale) to <= 0.5 * eigLv (at most 33% bg weight on any axis when already GREEN).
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
		if ((e == 6 || e == 7) && !edgeWarmTrusted[e]) {
			val aIdx = e - 6
			if (solvePrecisionWeighted6(uHeadingArmOnlineHat[aIdx], wOnline, uBg, gBg, useRhs, rhsBg, bgUClamped)) {
				clampEdgeAnatomical(e, bgUClamped)
				System.arraycopy(bgUClamped, 0, uHeadingArmHat[aIdx], 0, 6)
			} else {
				System.arraycopy(uHeadingArmOnlineHat[aIdx], 0, uHeadingArmHat[aIdx], 0, 6)
			}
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
		for (i in 0 until 6) {
			if (!bgFuseSol6[i].isFinite()) return false
		}
		System.arraycopy(bgFuseSol6, 0, out6, 0, 6)
		return true
	}

	private fun isFiniteArray(arr: DoubleArray, n: Int): Boolean {
		if (arr.size < n) return false
		for (i in 0 until n) {
			if (!arr[i].isFinite()) return false
		}
		return true
	}

	private fun buildSnapshot(): StrapSnapshot {
		val list = ArrayList<EdgeStatusSnapshot>(totalEdges)
		val slipList = ArrayList<String>(2)
		var ng = 0
		var nActive = 0
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeActive(e)) continue
			nActive++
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
			allGreen = (nActive > 0 && ng == nActive),
			nGreen = ng,
			tAccumS = tAccumS,
			warmupRemainingS = warmupRemainingS,
			edges = list,
			suspectedSlipEdges = slipList,
		)
	}

	private fun clampEdgeAnatomical(e: Int, u: DoubleArray) = clampEdgeAnatomicalStatic(
		e,
		u,
		boneHipLen,
		boneLCh,
		boneUpperLegLen,
		boneLowerLegLen,
		boneUpperArmLen,
	)

	private fun clampVec3(v: DoubleArray, off: Int, maxNorm: Double) = clampVec3Static(v, off, maxNorm)

	private fun normDiff3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		val dx = a[aOff] - b[bOff]
		val dy = a[aOff + 1] - b[bOff + 1]
		val dz = a[aOff + 2] - b[bOff + 2]
		return sqrt(dx * dx + dy * dy + dz * dz)
	}

	// =========================================================================
	// 6. Bout Yaw Alignment & BCLS Linear Algebra
	// =========================================================================

	private fun evaluateBoutInnovation(e: Int, minY2: Double, uCur: DoubleArray): Boolean {
		val hatTheta = solveBoutOptimalYaw(e, uNominal[e], uCur)
		val cHat = cos(hatTheta)
		val sHat = sin(hatTheta)
		val alignedY2 = evalAlignedY2(e, cHat, sHat)
		if (alignedY2 < minY2) return false
		buildAlignedGram6(e, cHat, sHat, boutG6)
		val minEig = max(0.0, symmetricMinEigenvalue6(boutG6))
		if (minEig < VERIFY_MIN_EIG) return false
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
		// solveSpdCholeskyInPlace zeroes solveX6 on failure, matching the zero6 fallback.
		IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat)
		val duP = sqrt(solveX6[0] * solveX6[0] + solveX6[1] * solveX6[1] + solveX6[2] * solveX6[2])
		val duC = sqrt(solveX6[3] * solveX6[3] + solveX6[4] * solveX6[4] + solveX6[5] * solveX6[5])
		boutLastDuM = max(duP, duC)
		boutLastMinEig = minEig
		boutLastCos = cHat
		boutLastSin = sHat
		val uNomE = uNominal[e]
		for (i in 0 until 6) {
			val rowOff = i * 6
			for (j in 0 until 6) {
				solveMat6Flat[rowOff + j] = boutG6[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
			}
			solveRhs6[i] = boutB6[i] + COLD_LAMBDA * uNomE[i]
		}
		var rrBu = 999.0
		if (IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, boutU6, solveL6Flat) &&
			boutU6[0].isFinite() &&
			boutU6[1].isFinite() &&
			boutU6[2].isFinite() &&
			boutU6[3].isFinite() &&
			boutU6[4].isFinite() &&
			boutU6[5].isFinite()
		) {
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
			gE.fill(0.0)
			rE.fill(0.0)
			edgeWeightedDt[e] = 0.0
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
		bgLastSlipClean[e] = false
		bgLastHasRhs[e] = false
		bgLastMinEig[e] = 0.0
		bgHasPrevU[e] = false
		clearM4aStateForEdge(e)
		System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
		System.arraycopy(uNominal[e], 0, uOnlineHat[e], 0, 6)
		System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
		if (edgeWeightedDt[e] > 0.0) {
			val gE = gram[e]
			val rE = rhs[e]
			val uNomE = uNominal[e]
			for (i in 0 until 6) {
				val rowOff = i * 6
				for (j in 0 until 6) {
					solveMat6Flat[rowOff + j] = gE[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
				}
				solveRhs6[i] = rE[i] + COLD_LAMBDA * uNomE[i]
			}
			if (IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat) &&
				solveX6[0].isFinite() &&
				solveX6[1].isFinite() &&
				solveX6[2].isFinite() &&
				solveX6[3].isFinite() &&
				solveX6[4].isFinite() &&
				solveX6[5].isFinite()
			) {
				clampEdgeAnatomical(e, solveX6)
				System.arraycopy(solveX6, 0, uOnlineHat[e], 0, 6)
				System.arraycopy(solveX6, 0, uHat[e], 0, 6)
			} else {
				gE.fill(0.0)
				rE.fill(0.0)
				edgeWeightedDt[e] = 0.0
			}
		}
		if (e == 6 || e == 7) {
			val aIdx = e - 6
			System.arraycopy(uMinimax[e], 0, uHeadingArmOnlineHat[aIdx], 0, 6)
			System.arraycopy(uMinimax[e], 0, uHeadingArmHat[aIdx], 0, 6)
			armGram[aIdx].fill(0.0)
			armRhs[aIdx].fill(0.0)
			armWeightedDt[aIdx] = 0.0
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

	private fun evalAlignedY2(e: Int, c: Double, s: Double): Double {
		val sumY2 = boutPpp[e][0] + boutPcc[e][0] - 2.0 * (boutBy[e][0] + c * boutBxz[e][0] + s * boutBjxz[e][0])
		return max(0.0, sumY2)
	}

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
				for (i in 0 until 6) {
					solveRhs6[i] = boutB6[i] + COLD_LAMBDA * uNomE[i]
					val rowOff = i * 6
					for (j in 0 until 6) {
						solveMat6Flat[rowOff + j] = boutG6[rowOff + j] + if (i == j) COLD_LAMBDA else 0.0
					}
				}
				val okSol = IkMath.solveSpdCholeskyInPlace(6, solveMat6Flat, solveRhs6, solveX6, solveL6Flat)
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

	/** Evaluates Cauchy-4 robust weight for residual `(yEdge - aEdge * uVec)` against `dScale`. */
	private fun computeCauchy4Weight(
		uVec: DoubleArray,
		dScale: Double,
		snrDt: Double,
		writeResidual: Boolean,
	): Double {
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
			if (writeResidual) rEdge[row] = dr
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

	/**
	 * Zero-allocation eigendecomposition of `(g - bclsBias6)` into `bclsEigs6` / `bclsV36`,
	 * recording non-negative raw Rayleigh diagonals `v_k^T G v_k` into `bclsRawDiag`.
	 */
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

	private fun prepareBclsDebiasedGram(
		ed: EdgeDef,
		g: DoubleArray = gram[ed.index],
		wDt: Double = edgeWeightedDt[ed.index],
	) {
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
		// Clamping to bclsRawDiag can reorder adjacent eigenvalues, so sort ascending in place.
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

	private fun symmetricMinEigenvalue6(sym: DoubleArray): Double = symmetricExtremeEigenvalue6(sym, wantMax = false)
}

package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonProperty
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.EigenDecomposition
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-math causal online 3D strap placement self-identification.
 *
 * Uses exact variable-dt 4-pole critically-damped State-Variable Filtering (fc = 3.0 Hz)
 * on world-frame linear acceleration `a_world` and bone-aligned rotation matrices `R_adj`,
 * yielding phase-matched `a_f = H[a_world]` and `K_f = (s^2 H)[R_adj]`, plus `ah_f = (s^2 H)[p_hmd]`.
 *
 * Accumulates rate-invariant `dt`-weighted 6x6 Gram systems across active kinematic edges
 * (zero per-tick heap allocations) and solves at 1 Hz via 6x6 Cholesky + Jacobi min-eigenvalue
 * GREEN/READY gating (`minEig >= 40.0` AND 10s stability `< 0.8 cm`).
 */
class OnlineStrapSelfID(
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
		const val RESET_WARMUP_S = 1.5
		const val MAX_DT_S = 0.15
		const val MAX_ACC_MPS2 = 35.0
		const val MAX_K_FROB = 250.0
		const val MIN_EDGE_K_FROB = 4.0
		const val CAUCHY_FLOOR_MPS2 = 0.30
		const val CAUCHY_EDGE_LEN_COEFF = 0.85
		const val CAUCHY_Y_ALPHA = 0.25
		const val ANAT_AXIAL_FRAC = 0.15
		const val MAX_AGE_MS = 50.0
		const val MAX_LEVER_M = 0.45
		const val COLD_LAMBDA = 20.0
		const val WARM_LAMBDA = 150.0
		const val SIGMA_MIN_THRESH = 40.0
		const val STAB_THRESH_M = 0.008
		const val STAB_WINDOW_S = 10.0
		const val HIST_CAP = 16
		const val VERIFY_MIN_EXC_S = 3.0
		const val VERIFY_MIN_Y2 = 1.5
		const val VERIFY_MIN_Y_MPS2 = 0.20
		const val VERIFY_MIN_EIG = 12.0
		const val VERIFY_MAX_REL_RMS = 0.95
		const val VERIFY_MAX_DU_M = 0.065
		const val VERIFY_REL_DU_GATE_M = 0.055
		const val SLIP_BOUT_EXC_S = 3.0
		const val SLIP_BOUT_MIN_Y2 = 1.5
		const val SLIP_BOUT_SEP_S = 10.0
		const val SLIP_MAX_REL_RMS = 0.65
		const val SLIP_MIN_REL_RMS_FOR_DU = 0.30
		const val SLIP_MAX_DU_M = 0.090
		const val SLIP_CONSECUTIVE_BOUTS = 2
		private const val RAD_TO_DEG = 180.0 / PI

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

		fun quatToRowMajor3x3(q: Quaternion, out: DoubleArray, offset: Int) = IkMath.quatToMat3(q, out, offset)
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
	private var persistedAllGreen: Boolean = false
	private var loggedPersistReject: Boolean = false

	// Upright + live-HMD Gram accumulation guard state (live & guarded replay)
	private var yStandRef: Double = 0.0
	private var yStandRefSamples: Int = 0
	private var hasHmdVelAnchor: Boolean = false
	private val hmdVelAnchorPos = DoubleArray(3)
	private val hmdVelAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var hmdVelAnchorClockS: Double = 0.0
	private var hmdSpdLatest: Double = 0.0
	private var hmdRotDegSLatest: Double = 0.0
	private var hasPrevHmdOmegaQ: Boolean = false
	private var prevHmdOmegaQ: Quaternion = Quaternion.IDENTITY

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
	private val uPrior = Array(totalEdges) { DoubleArray(6) }
	private val uHat = Array(totalEdges) { DoubleArray(6) }
	private val edgeLambda = DoubleArray(totalEdges) { COLD_LAMBDA }
	private val edgeGreen = BooleanArray(totalEdges)
	private val edgeMinEig = DoubleArray(totalEdges)
	private val edgeStabCm = DoubleArray(totalEdges) { 999.0 }
	private val edgeVerifying = BooleanArray(totalEdges)
	private val edgeVerifiedLock = BooleanArray(totalEdges)
	private val edgeWarmTrusted = BooleanArray(totalEdges)
	private val verSumY2 = DoubleArray(totalEdges)
	private val verSumR2 = DoubleArray(totalEdges)
	private val verExcS = DoubleArray(totalEdges)
	private val verNextEigCheckS = DoubleArray(totalEdges)
	private val lastVerifyRelRms = DoubleArray(totalEdges) { Double.NaN }
	private val lastVerifyDuM = DoubleArray(totalEdges) { Double.NaN }
	private val lastVerifyMinEig = DoubleArray(totalEdges) { Double.NaN }

	// Lightweight post-GREEN multi-bout slip monitor state (zero per-tick heap allocations)
	private val slipSumY2 = DoubleArray(totalEdges)
	private val slipSumR2 = DoubleArray(totalEdges)
	private val slipExcS = DoubleArray(totalEdges)
	private val slipBadBouts = IntArray(totalEdges)
	private val slipLastBoutClockS = DoubleArray(totalEdges) { -1e9 }
	private val edgeSuspectedSlip = BooleanArray(totalEdges)

	@Volatile
	var hasWaist: Boolean = true
		private set

	@Volatile
	var hasLeftArm: Boolean = true
		private set

	@Volatile
	var hasRightArm: Boolean = true
		private set

	// CHEST->HEAD 3x3 Gram for AutoHeadingRecovery room anchor
	private val gramCh = DoubleArray(9)
	private val rhsCh = DoubleArray(3)
	private val uChPrior = doubleArrayOf(0.0, 0.329, 0.0)
	val uChHat = doubleArrayOf(0.0, 0.329, 0.0)

	// 1 Hz stability ring buffer (16 snapshots x 9*6 doubles)
	private val histTime = DoubleArray(HIST_CAP) { -1e9 }
	private val histU = Array(HIST_CAP) { DoubleArray(totalEdges * 6) }
	private var histWrite = 0
	private var histCount = 0

	// Scratch arrays (zero per-tick heap allocations)
	private val aEdge = DoubleArray(18) // 3x6 row-major
	private val yEdge = DoubleArray(3)
	private val rEdge = DoubleArray(3)
	private val zero6 = DoubleArray(6)
	private val solveMat6 = Array(6) { DoubleArray(6) }
	private val solveRhs6 = DoubleArray(6)
	private val eigMat6 = Array(6) { DoubleArray(6) }
	private val solveMat3 = Array(3) { DoubleArray(3) }
	private val solveRhs3 = DoubleArray(3)
	private val ageScratch = DoubleArray(NUM_TRACKERS)
	private val kFrob = DoubleArray(NUM_TRACKERS)

	// Bone lengths for anatomical axial bounds & Cauchy-4 edge scale (updated by setNominalPriors)
	private var boneHipLen: Double = 0.04
	private var boneChestLen: Double = 0.20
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

	fun setPersistCallback(cb: ((Map<String, List<Double>>) -> Unit)?) {
		onAllGreenPersist = cb
	}

	/** Sets HMD-to-head (`HEAD`) and neck (`NECK`) bone offsets so SVF4 tracks the cervical neck base. */
	fun setHeadNeckOffsets(headShift: Double, neckLength: Double) {
		headShiftM = max(0.0, headShift)
		neckLengthM = max(0.0, neckLength)
	}

	fun setNominalPriorsFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		setHeadNeckOffsets(
			headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
		)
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
		)
	}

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
	) {
		boneHipLen = max(0.02, hipLen)
		boneChestLen = max(0.05, chestLen)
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
		val wh = 0.5 * hipsWidth
		val ws = 0.5 * shouldersWidth
		setEdgePrior(0, 0.0, +0.5 * hipLen, 0.0, 0.0, -0.5 * waistLen, 0.0)
		setEdgePrior(1, 0.0, +0.5 * waistLen, 0.0, 0.0, -0.5 * lCh, 0.0)
		setEdgePrior(2, -wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
		setEdgePrior(3, +wh, -0.5 * hipLen, 0.0, 0.0, +0.5 * upperLegLen, 0.0)
		setEdgePrior(4, 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
		setEdgePrior(5, 0.0, -0.5 * upperLegLen, 0.0, 0.0, +0.5 * lowerLegLen, 0.0)
		setEdgePrior(6, -ws, +0.25 * lCh, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
		setEdgePrior(7, +ws, +0.25 * lCh, 0.0, 0.0, +0.5 * upperArmLen, 0.0)
		setEdgePrior(
			IkDefaults.EDGE_HIP_CHEST_DIRECT,
			0.0,
			min(0.40, 0.5 * (hipLen + waistLen)),
			0.0,
			0.0,
			-min(0.40, 0.5 * (waistLen + lCh)),
			0.0,
		)
		uChPrior[0] = 0.0
		uChPrior[1] = max(0.14, lCh * 0.45)
		uChPrior[2] = 0.0
		var updatedAny = false
		for (e in 0 until totalEdges) {
			if (!warmStarted && !edgeGreen[e] && !edgeVerifying[e] && !edgeVerifiedLock[e]) {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				updatedAny = true
			}
		}
		if (!warmStarted) {
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
		if (updatedAny) {
			lastSnapshot = buildSnapshot()
		}
	}

	private fun setEdgePrior(e: Int, upx: Double, upy: Double, upz: Double, ucx: Double, ucy: Double, ucz: Double) {
		val nom = uNominal[e]
		nom[0] = upx
		nom[1] = upy
		nom[2] = upz
		nom[3] = ucx
		nom[4] = ucy
		nom[5] = ucz
		if (!warmStarted && !edgeGreen[e] && !edgeVerifying[e] && !edgeVerifiedLock[e]) {
			System.arraycopy(nom, 0, uPrior[e], 0, 6)
		}
	}

	fun loadWarmStart(savedOffsets: Map<String, List<Double>>): Boolean {
		if (!IkHeadingConfigManager.isValidSavedStrapOffsets(savedOffsets)) {
			return false
		}
		// Reject corrupted pre-reset warm-start offsets that deviate beyond anatomical prior bounds
		// (CH->L/R_UA parent endpoint spans front-chest strap to shoulder joint, so allow MAX_SAVED_RADIAL_M = 0.30 m;
		// WAIST->CHEST and direct HIP->CHEST child endpoints span front sternum, so allow 0.24 m).
		for (ed in ALL_EDGES) {
			val vals = savedOffsets[ed.name] ?: continue
			val nom = uNominal[ed.index]
			val dp = sqrt(
				(vals[0] - nom[0]) *
					(vals[0] - nom[0]) +
					(vals[1] - nom[1]) *
					(vals[1] - nom[1]) +
					(vals[2] - nom[2]) *
					(vals[2] - nom[2]),
			)
			val dc = sqrt(
				(vals[3] - nom[3]) *
					(vals[3] - nom[3]) +
					(vals[4] - nom[4]) *
					(vals[4] - nom[4]) +
					(vals[5] - nom[5]) *
					(vals[5] - nom[5]),
			)
			val maxDevP = if (ed.index == 6 || ed.index == 7) IkHeadingConfigManager.MAX_SAVED_RADIAL_M else 0.16
			val maxDevC = if (ed.index == 1 || ed.index == IkDefaults.EDGE_HIP_CHEST_DIRECT) 0.24 else 0.16
			if (dp > maxDevP || dc > maxDevC) {
				return false
			}
		}
		edgeWarmTrusted.fill(false)
		for (ed in ALL_EDGES) {
			val e = ed.index
			val vals = savedOffsets[ed.name]
			if (vals != null) {
				for (i in 0 until 6) {
					uPrior[e][i] = vals[i]
					uHat[e][i] = vals[i]
				}
				edgeLambda[e] = WARM_LAMBDA
				edgeWarmTrusted[e] = true
			} else {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
				edgeLambda[e] = COLD_LAMBDA
			}
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
			verSumY2[e] = 0.0
			verSumR2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			resetSlipStateForEdge(e)
		}
		warmStarted = true
		lambdaPrior = WARM_LAMBDA
		lastSnapshot = buildSnapshot()
		return true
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

	private fun resetSlipStateForEdge(e: Int) {
		slipSumY2[e] = 0.0
		slipSumR2[e] = 0.0
		slipExcS[e] = 0.0
		slipBadBouts[e] = 0
		slipLastBoutClockS[e] = -1e9
		edgeSuspectedSlip[e] = false
	}

	fun copyEdgeU(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uHat[edgeIndex], 0, dst6, 0, 6)
	}

	fun copyEdgePrior(edgeIndex: Int, dst6: DoubleArray) {
		System.arraycopy(uPrior[edgeIndex], 0, dst6, 0, 6)
	}

	fun isEdgeGreen(edgeIndex: Int): Boolean = edgeGreen[edgeIndex]

	fun isEdgeVerifying(edgeIndex: Int): Boolean = edgeVerifying[edgeIndex]

	fun getLastVerifyRelRms(edgeIndex: Int): Double = lastVerifyRelRms[edgeIndex]

	fun getLastVerifyDuM(edgeIndex: Int): Double = lastVerifyDuM[edgeIndex]

	fun getLastVerifyMinEig(edgeIndex: Int): Double = lastVerifyMinEig[edgeIndex]

	fun isEdgeSuspectedSlip(edgeIndex: Int): Boolean = edgeSuspectedSlip[edgeIndex]

	fun anyActiveEdgeVerifying(): Boolean {
		for (e in 0 until totalEdges) {
			if (isEdgeActive(e) && edgeVerifying[e]) return true
		}
		return false
	}

	fun isEdgeActive(e: Int): Boolean = when (e) {
		0, 1 -> hasWaist
		2, 3, 4, 5 -> true
		6 -> hasLeftArm
		7 -> hasRightArm
		IkDefaults.EDGE_HIP_CHEST_DIRECT -> !hasWaist
		else -> false
	}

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

	fun isLockedGreen(): Boolean = sessionLockedGreen && isAllGreen() && !anyActiveEdgeVerifying()

	private fun resetFilterState(warmupS: Double) {
		svfInitialized = false
		svfValid = false
		warmupRemainingS = warmupS
		comValid = false
		comWarmupRemainingS = COM_WARMUP_S
		hasHmdVelAnchor = false
		hmdSpdLatest = 0.0
		hmdRotDegSLatest = 0.0
		hasPrevHmdOmegaQ = false
		hmdInstOmegaDegS = 0.0
		aComCh.fill(0.0)
		ahCom.fill(0.0)
		kComCh.fill(0.0)
	}

	/**
	 * Called on Yaw reset or playspace discontinuity: reset SVF4 warmup only, keep solved lever arms and GREEN state intact.
	 */
	fun onYawReset(warmupS: Double = RESET_WARMUP_S) {
		resetFilterState(warmupS)
	}

	/**
	 * Called on Mounting or Full reset: enables session ingestion (`hasCleanReset = true`),
	 * resets SVF4 warmup, and puts previously trusted edges (per-edge warm-start or post-reset GREEN)
	 * into non-destructive residual verification instead of wiping them back to nominal.
	 * Untrusted edges start cleanly from nominal at `COLD_LAMBDA`.
	 */
	fun onMountingOrFullReset(skeleton: HumanSkeleton? = null) {
		val hadCleanReset = hasCleanReset
		hasCleanReset = true
		resetFilterState(RESET_WARMUP_S)
		auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
		histCount = 0
		histWrite = 0
		sessionLockedGreen = false
		persistedAllGreen = false
		loggedPersistReject = false

		if (skeleton != null) {
			setNominalPriorsFromSkeleton(skeleton)
		}

		var anyTrusted = false
		for (e in 0 until totalEdges) {
			val trusted = edgeWarmTrusted[e] || (hadCleanReset && edgeGreen[e])
			gram[e].fill(0.0)
			rhs[e].fill(0.0)
			verSumY2[e] = 0.0
			verSumR2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			edgeVerifiedLock[e] = false
			resetSlipStateForEdge(e)
			if (trusted) {
				anyTrusted = true
				System.arraycopy(uHat[e], 0, uPrior[e], 0, 6)
				edgeLambda[e] = WARM_LAMBDA
				edgeGreen[e] = true
				edgeVerifying[e] = true
				if (edgeMinEig[e] < SIGMA_MIN_THRESH) edgeMinEig[e] = SIGMA_MIN_THRESH
				edgeStabCm[e] = 0.0
			} else {
				edgeLambda[e] = COLD_LAMBDA
				edgeGreen[e] = false
				edgeVerifying[e] = false
				edgeMinEig[e] = 0.0
				edgeStabCm[e] = 999.0
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
			}
		}

		if (anyTrusted) {
			for (i in 0 until 9) gramCh[i] *= 0.25
			for (i in 0 until 3) rhsCh[i] *= 0.25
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
		lastSnapshot = buildSnapshot()
	}

	/** Full cold reset ("I moved my straps" button). */
	fun resetCold(skeleton: HumanSkeleton? = null) {
		resetFilterState(RESET_WARMUP_S)
		auxE8PostLockRemainingS = AUX_E8_POST_LOCK_GRACE_S
		yStandRef = 0.0
		yStandRefSamples = 0
		warmStarted = false
		lambdaPrior = COLD_LAMBDA
		tAccumS = 0.0
		nUpdates = 0L
		elapsedS = 0.0
		nextSolveAtS = 1.0
		histCount = 0
		histWrite = 0
		sessionLockedGreen = false
		persistedAllGreen = false
		loggedPersistReject = false
		for (e in 0 until totalEdges) {
			gram[e].fill(0.0)
			rhs[e].fill(0.0)
			edgeLambda[e] = COLD_LAMBDA
			edgeGreen[e] = false
			edgeVerifying[e] = false
			edgeVerifiedLock[e] = false
			edgeWarmTrusted[e] = false
			verSumY2[e] = 0.0
			verSumR2[e] = 0.0
			verExcS[e] = 0.0
			verNextEigCheckS[e] = 0.0
			lastVerifyRelRms[e] = Double.NaN
			lastVerifyDuM[e] = Double.NaN
			lastVerifyMinEig[e] = Double.NaN
			edgeMinEig[e] = 0.0
			edgeStabCm[e] = 999.0
			resetSlipStateForEdge(e)
		}
		gramCh.fill(0.0)
		rhsCh.fill(0.0)
		if (skeleton != null) {
			setNominalPriorsFromSkeleton(skeleton)
		} else {
			for (e in 0 until totalEdges) {
				System.arraycopy(uNominal[e], 0, uPrior[e], 0, 6)
				System.arraycopy(uNominal[e], 0, uHat[e], 0, 6)
			}
			System.arraycopy(uChPrior, 0, uChHat, 0, 3)
		}
		lastSnapshot = buildSnapshot()
	}

	/** Live tick called from `HumanSkeleton.updatePose()` (supports 6, 7, or 9 physical IMUs). */
	fun updateFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()): Boolean {
		val pelvis = skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return false
		val lTh = skeleton.leftUpperLegTracker ?: return false
		val rTh = skeleton.rightUpperLegTracker ?: return false
		val lSh = skeleton.leftLowerLegTracker ?: return false
		val rSh = skeleton.rightLowerLegTracker ?: return false
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker
		val head = skeleton.headTracker

		val hasSeparateWaist = (skeleton.hipTracker != null && waist != null)
		hasWaist = hasSeparateWaist
		hasLeftArm = (lUa != null)
		hasRightArm = (rUa != null)

		// Never ingest unmounted/unreset connected trackers into OnlineStrapSelfID
		if (!hasCleanReset ||
			pelvis.needReset ||
			(hasSeparateWaist && waist.needReset) ||
			chest.needReset ||
			lTh.needReset ||
			rTh.needReset ||
			lSh.needReset ||
			rSh.needReset ||
			(lUa != null && lUa.needReset) ||
			(rUa != null && rUa.needReset)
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

		// Pack connected trackers (when WAIST absent, mirror pelvis into slot 1; absent arms get identity/0)
		packTracker(0, pelvis, nowNs)
		packTracker(1, if (hasSeparateWaist) waist else pelvis, nowNs)
		packTracker(2, chest, nowNs)
		packTracker(3, lTh, nowNs)
		packTracker(4, rTh, nowNs)
		packTracker(5, lSh, nowNs)
		packTracker(6, rSh, nowNs)
		if (lUa != null) packTracker(7, lUa, nowNs) else packAbsentTracker(7)
		if (rUa != null) packTracker(8, rUa, nowNs) else packAbsentTracker(8)

		val ph = head?.position ?: Vector3.NULL
		pHmdLatest[0] = ph.x.toDouble()
		pHmdLatest[1] = ph.y.toDouble()
		pHmdLatest[2] = ph.z.toDouble()
		val hmdAgeMs = if (head != null && head.hasPosition && head.hasRotation) {
			val ldt = head.lastDataTickNs
			if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
		} else {
			1e9
		}

		return stepPacked(
			dt = dt,
			agesMs = ageScratch,
			enforceLiveGuard = true,
			qHmd = head?.getRotation(),
			hmdAgeMs = hmdAgeMs,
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
		ageScratch[idx] = 0.0
	}

	private fun packTracker(idx: Int, tracker: dev.slimevr.tracking.trackers.Tracker, nowNs: Long) {
		val q = tracker.getRotation()
		val aW = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
		val base = idx * CHANNELS_PER_TRACKER
		xNow[base + 0] = aW.x.toDouble()
		xNow[base + 1] = aW.y.toDouble()
		xNow[base + 2] = aW.z.toDouble()
		quatToRowMajor3x3(q, xNow, base + 3)
		System.arraycopy(xNow, base + 3, rAdjLatest, idx * 9, 9)
		val ldt = tracker.lastDataTickNs
		ageScratch[idx] = if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
	}

	/**
	 * Deterministic offline/test tick taking world-frame linear accelerations `aWorld9x3` (27),
	 * bone-aligned rotation matrices `rAdj9x9` (81), HMD position `pHmd3` (3), and optional packet ages `ageMs9` (9).
	 */
	fun stepDirect(
		dt: Double,
		aWorld9x3: DoubleArray,
		rAdj9x9: DoubleArray,
		pHmd3: DoubleArray? = null,
		ageMs9: DoubleArray? = null,
	): Boolean {
		for (i in 0 until NUM_TRACKERS) {
			val base = i * CHANNELS_PER_TRACKER
			val aOff = i * 3
			val rOff = i * 9
			xNow[base + 0] = aWorld9x3[aOff + 0]
			xNow[base + 1] = aWorld9x3[aOff + 1]
			xNow[base + 2] = aWorld9x3[aOff + 2]
			System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
			System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			ageScratch[i] = ageMs9?.get(i) ?: 0.0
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
		return stepPacked(dt, ageScratch, enforceLiveGuard = false, qHmd = null, hmdAgeMs = 0.0)
	}

	/**
	 * Deterministic offline/test tick with the full live upright + active-HMD Gram guard enabled.
	 */
	fun stepDirectGuarded(
		dt: Double,
		aWorld9x3: DoubleArray,
		rAdj9x9: DoubleArray,
		pHmd3: DoubleArray,
		qHmd: Quaternion,
		hmdAgeMs: Double = 0.0,
		ageMs9: DoubleArray? = null,
	): Boolean {
		for (i in 0 until NUM_TRACKERS) {
			val base = i * CHANNELS_PER_TRACKER
			val aOff = i * 3
			val rOff = i * 9
			xNow[base + 0] = aWorld9x3[aOff + 0]
			xNow[base + 1] = aWorld9x3[aOff + 1]
			xNow[base + 2] = aWorld9x3[aOff + 2]
			System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
			System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			ageScratch[i] = ageMs9?.get(i) ?: 0.0
		}
		pHmdLatest[0] = pHmd3[0]
		pHmdLatest[1] = pHmd3[1]
		pHmdLatest[2] = pHmd3[2]
		return stepPacked(dt, ageScratch, enforceLiveGuard = true, qHmd = qHmd, hmdAgeMs = hmdAgeMs)
	}

	private fun quatAngleDegToAnchor(q: Quaternion): Double {
		val x0 = q.x.toDouble()
		val y0 = q.y.toDouble()
		val z0 = q.z.toDouble()
		val w0 = q.w.toDouble()
		val n0 = sqrt(x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0)
		val inv0 = if (n0 > 1e-8) 1.0 / n0 else 1.0
		val dot = abs(
			(x0 * inv0) *
				hmdVelAnchorQ[0] +
				(y0 * inv0) *
				hmdVelAnchorQ[1] +
				(z0 * inv0) *
				hmdVelAnchorQ[2] +
				(w0 * inv0) *
				hmdVelAnchorQ[3],
		).coerceIn(0.0, 1.0)
		return 2.0 * acos(dot) * RAD_TO_DEG
	}

	private fun setHmdVelAnchor(q: Quaternion?) {
		hmdVelAnchorPos[0] = pHmdLatest[0]
		hmdVelAnchorPos[1] = pHmdLatest[1]
		hmdVelAnchorPos[2] = pHmdLatest[2]
		if (q != null) {
			val x = q.x.toDouble()
			val y = q.y.toDouble()
			val z = q.z.toDouble()
			val w = q.w.toDouble()
			val n = sqrt(x * x + y * y + z * z + w * w)
			val inv = if (n > 1e-8) 1.0 / n else 1.0
			hmdVelAnchorQ[0] = x * inv
			hmdVelAnchorQ[1] = y * inv
			hmdVelAnchorQ[2] = z * inv
			hmdVelAnchorQ[3] = w * inv
		} else {
			hmdVelAnchorQ[0] = 0.0
			hmdVelAnchorQ[1] = 0.0
			hmdVelAnchorQ[2] = 0.0
			hmdVelAnchorQ[3] = 1.0
		}
		hmdVelAnchorClockS = elapsedS
		hasHmdVelAnchor = true
	}

	private fun stepPacked(
		dt: Double,
		agesMs: DoubleArray,
		enforceLiveGuard: Boolean,
		qHmd: Quaternion?,
		hmdAgeMs: Double,
	): Boolean {
		val resetFilter = !svfInitialized || dt <= 0.0 || dt > MAX_DT_S

		// Shift HMD position to cervical neck base when qHmd is available so pure head rotation does not create fake linear acceleration
		if (qHmd != null) {
			quatToRowMajor3x3(qHmd, rHmdScratch, 0)
			pHmdSvf[0] = pHmdLatest[0] + headShiftM * rHmdScratch[2] - neckLengthM * rHmdScratch[1]
			pHmdSvf[1] = pHmdLatest[1] + headShiftM * rHmdScratch[5] - neckLengthM * rHmdScratch[4]
			pHmdSvf[2] = pHmdLatest[2] + headShiftM * rHmdScratch[8] - neckLengthM * rHmdScratch[7]
			if (resetFilter || !hasPrevHmdOmegaQ) {
				prevHmdOmegaQ = qHmd
				hasPrevHmdOmegaQ = true
				hmdInstOmegaDegS = 0.0
			} else if (dt > 1e-4) {
				val instDegS = min(2000.0, IkMath.quatAngleDeg(qHmd, prevHmdOmegaQ) / dt)
				prevHmdOmegaQ = qHmd
				val alpha = dt / (0.04 + dt)
				hmdInstOmegaDegS += alpha * (instDegS - hmdInstOmegaDegS)
			}
		} else {
			pHmdSvf[0] = pHmdLatest[0]
			pHmdSvf[1] = pHmdLatest[1]
			pHmdSvf[2] = pHmdLatest[2]
			hasPrevHmdOmegaQ = false
			hmdInstOmegaDegS = 0.0
		}

		// Pack 15 CoM bandpass inputs: world CHEST(2) accel, cervical p_neck(HMD), and CHEST R_adj
		val chBase = 2 * CHANNELS_PER_TRACKER
		for (i in 0 until 3) {
			val av = xNow[chBase + i]
			comXNow[i] = if (av.isFinite()) av else 0.0
			comXNow[3 + i] = pHmdSvf[i]
		}
		System.arraycopy(xNow, chBase + 3, comXNow, 6, 9)

		if (resetFilter) {
			System.arraycopy(xNow, 0, xPrev, 0, totalCh)
			System.arraycopy(xNow, 0, y1, 0, totalCh)
			System.arraycopy(xNow, 0, y2, 0, totalCh)
			System.arraycopy(xNow, 0, y3, 0, totalCh)
			System.arraycopy(xNow, 0, y4, 0, totalCh)
			for (i in 0 until 3) {
				val v = pHmdSvf[i]
				phPrev[i] = v
				py1[i] = v
				py2[i] = v
				py3[i] = v
				py4[i] = v
				ahF[i] = 0.0
			}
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
			svfInitialized = true
			svfValid = false
			comValid = false
			warmupRemainingS = RESET_WARMUP_S
			comWarmupRemainingS = COM_WARMUP_S
			return false
		}

		// Exact 4-pole critically-damped SVF step (zero allocations)
		val a = WC * dt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0

		for (i in 0 until totalCh) {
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

		for (i in 0 until 3) {
			val pn = pHmdSvf[i]
			val pu = 0.5 * (phPrev[i] + pn)
			phPrev[i] = pn
			val pe1 = py1[i] - pu
			val pe2 = py2[i] - pu
			val pe3 = py3[i] - pu
			val pe4 = py4[i] - pu
			py1[i] = pu + e * pe1
			py2[i] = pu + e * (pe2 + a * pe1)
			py3[i] = pu + e * (pe3 + a * pe2 + a2 * pe1)
			py4[i] = pu + e * (pe4 + a * pe3 + a2 * pe2 + a3 * pe1)
			ahF[i] = WC2 * (py2[i] - 2.0 * py3[i] + py4[i])
		}

		// Exact [0.25, 0.90] Hz CoM bandpass step (LP4 @ 0.90 Hz + HP2 @ 0.25 Hz, zero allocations)
		val ac = COM_LP_WC * dt
		val ec = exp(-ac)
		val ac2 = 0.5 * ac * ac
		val ac3 = ac2 * ac / 3.0
		val eh = exp(-COM_HP_WC * dt)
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

		// Extract a_f and K_f
		for (t in 0 until NUM_TRACKERS) {
			val base = t * CHANNELS_PER_TRACKER
			val aOff = t * 3
			aF[aOff + 0] = y4[base + 0]
			aF[aOff + 1] = y4[base + 1]
			aF[aOff + 2] = y4[base + 2]
			val kOff = t * 9
			for (m in 0 until 9) {
				val c = base + 3 + m
				kF[kOff + m] = WC2 * (y2[c] - 2.0 * y3[c] + y4[c])
			}
		}

		elapsedS += dt
		if (comWarmupRemainingS > 0.0) {
			comWarmupRemainingS = max(0.0, comWarmupRemainingS - dt)
		}
		comValid = (comWarmupRemainingS <= 0.0)
		if (warmupRemainingS > 0.0) {
			warmupRemainingS = max(0.0, warmupRemainingS - dt)
			if (warmupRemainingS > 0.0) {
				svfValid = false
				return false
			}
		}
		svfValid = true

		if (!enabled) return true
		val allLockedNow = isLockedGreen()

		// Upright + live-HMD guard for Gram accumulation (keeps SVF4 filter above always warm for AutoHeading!)
		if (enforceLiveGuard) {
			if (!hasHmdVelAnchor) {
				setHmdVelAnchor(qHmd)
				hmdSpdLatest = 0.0
				hmdRotDegSLatest = 0.0
			} else {
				val dWin = elapsedS - hmdVelAnchorClockS
				if (dWin >= 0.20) {
					val dx = pHmdLatest[0] - hmdVelAnchorPos[0]
					val dy = pHmdLatest[1] - hmdVelAnchorPos[1]
					val dz = pHmdLatest[2] - hmdVelAnchorPos[2]
					hmdSpdLatest = sqrt(dx * dx + dy * dy + dz * dz) / dWin
					hmdRotDegSLatest = if (qHmd != null) quatAngleDegToAnchor(qHmd) / dWin else 0.0
					setHmdVelAnchor(qHmd)
				}
			}

			val rHipY = rAdjLatest[0 * 9 + 4]
			val rChY = rAdjLatest[2 * 9 + 4]
			val rLthY = rAdjLatest[3 * 9 + 4]
			val rRthY = rAdjLatest[4 * 9 + 4]
			val rLshY = rAdjLatest[5 * 9 + 4]
			val rRshY = rAdjLatest[6 * 9 + 4]
			val hmdLive = (hmdAgeMs <= MAX_AGE_MS) && (hmdRotDegSLatest > 0.8 || hmdSpdLatest > 0.015)

			// Protected standing height reference (rate-invariant tau=15s EMA, immune to HMD-on-table collapse)
			if (hmdLive &&
				pHmdLatest[1] > 0.8 &&
				rHipY > 0.92 &&
				rChY > 0.92 &&
				rLthY > 0.92 &&
				rRthY > 0.92 &&
				rLshY > 0.85 &&
				rRshY > 0.85
			) {
				if (yStandRefSamples < 50) {
					yStandRef = if (yStandRefSamples == 0) pHmdLatest[1] else 0.9 * yStandRef + 0.1 * pHmdLatest[1]
					yStandRefSamples++
				} else if (pHmdLatest[1] >= 0.88 * yStandRef) {
					val alpha = (1.0 - exp(-dt / 15.0)).coerceIn(0.0, 0.05)
					yStandRef += alpha * (pHmdLatest[1] - yStandRef)
				}
			}

			val heightOk = (yStandRefSamples < 5) || (pHmdLatest[1] >= 0.84 * yStandRef)
			val minUpperUp = min(min(rHipY, rChY), min(rLthY, rRthY))
			val maxShinUp = max(rLshY, rRshY)
			if (!hmdLive || !heightOk || minUpperUp < 0.65 || maxShinUp < 0.45) {
				return true
			}
		}

		// Outlier & packet-age gates
		for (t in 0 until NUM_TRACKERS) {
			if (agesMs[t] > MAX_AGE_MS) return true
			val aOff = t * 3
			val aSq = aF[aOff] * aF[aOff] + aF[aOff + 1] * aF[aOff + 1] + aF[aOff + 2] * aF[aOff + 2]
			if (!aSq.isFinite() || aSq > MAX_ACC_MPS2 * MAX_ACC_MPS2) return true
			val kOff = t * 9
			var kSq = 0.0
			for (m in 0 until 9) {
				val v = kF[kOff + m]
				kSq += v * v
			}
			if (!kSq.isFinite() || kSq > MAX_K_FROB * MAX_K_FROB) return true
			kFrob[t] = sqrt(kSq)
		}

		// Rate-invariant dt-weighted Gram updates across solved edges (including auxiliary HIP->CHEST chord)
		for (ed in ALL_EDGES) {
			val edgeIdx = ed.index
			if (!isEdgeSolved(edgeIdx)) continue
			val isReportedEdge = isEdgeActive(edgeIdx)
			if (!isReportedEdge && allLockedNow && auxE8PostLockRemainingS <= 0.0) continue
			val lockedEdge = edgeGreen[edgeIdx] && (edgeVerifiedLock[edgeIdx] || allLockedNow)
			val kp = kFrob[ed.parent]
			val kc = kFrob[ed.child]
			if (max(kp, kc) < MIN_EDGE_K_FROB) continue
			// Require child rotational excitation on thigh/shin edges so quiet planted-foot squats
			// do not EIV-shrink lower-leg lever arms toward the knee/hip joint.
			if ((edgeIdx == 2 || edgeIdx == 3 || edgeIdx == 4 || edgeIdx == 5) && kc < MIN_EDGE_K_FROB) continue
			val pOff = ed.parent * 9
			val cOff = ed.child * 9
			val apOff = ed.parent * 3
			val acOff = ed.child * 3
			for (row in 0 until 3) {
				val aRow = row * 6
				val pRow = pOff + row * 3
				val cRow = cOff + row * 3
				aEdge[aRow + 0] = kF[pRow + 0]
				aEdge[aRow + 1] = kF[pRow + 1]
				aEdge[aRow + 2] = kF[pRow + 2]
				aEdge[aRow + 3] = -kF[cRow + 0]
				aEdge[aRow + 4] = -kF[cRow + 1]
				aEdge[aRow + 5] = -kF[cRow + 2]
				yEdge[row] = aF[acOff + row] - aF[apOff + row]
			}
			val uCur = uHat[edgeIdx]
			var rSq = 0.0
			var ySq = 0.0
			for (row in 0 until 3) {
				val aRow = row * 6
				val yPred = aEdge[aRow + 0] *
					uCur[0] +
					aEdge[aRow + 1] *
					uCur[1] +
					aEdge[aRow + 2] *
					uCur[2] +
					aEdge[aRow + 3] *
					uCur[3] +
					aEdge[aRow + 4] *
					uCur[4] +
					aEdge[aRow + 5] *
					uCur[5]
				val dr = yEdge[row] - yPred
				rEdge[row] = dr
				rSq += dr * dr
				ySq += yEdge[row] * yEdge[row]
			}

			// Lightweight post-GREEN multi-bout slip monitor (reuses idle gram/rhs during separated 3s bouts; zero per-tick allocs)
			if (lockedEdge) {
				if (!isReportedEdge) continue
				if (ySq >= VERIFY_MIN_Y_MPS2 * VERIFY_MIN_Y_MPS2 && (elapsedS - slipLastBoutClockS[edgeIdx]) >= SLIP_BOUT_SEP_S) {
					val g = gram[edgeIdx]
					val r = rhs[edgeIdx]
					// Clear stale cold-solved Gram on first sample of a new bout
					if (slipExcS[edgeIdx] == 0.0) {
						g.fill(0.0)
						r.fill(0.0)
					}
					for (i in 0 until 6) {
						val a0i = aEdge[i]
						val a1i = aEdge[6 + i]
						val a2i = aEdge[12 + i]
						r[i] += dt * (a0i * rEdge[0] + a1i * rEdge[1] + a2i * rEdge[2])
						for (j in i until 6) {
							val v = dt * (a0i * aEdge[j] + a1i * aEdge[6 + j] + a2i * aEdge[12 + j])
							g[i * 6 + j] += v
							if (j != i) g[j * 6 + i] += v
						}
					}
					slipSumY2[edgeIdx] += dt * ySq
					slipSumR2[edgeIdx] += dt * rSq
					slipExcS[edgeIdx] += dt
					if (slipExcS[edgeIdx] >= SLIP_BOUT_EXC_S &&
						slipSumY2[edgeIdx] >= SLIP_BOUT_MIN_Y2 &&
						elapsedS >= verNextEigCheckS[edgeIdx]
					) {
						verNextEigCheckS[edgeIdx] = elapsedS + 1.0
						val boutMinEig = max(0.0, symmetricMinEigenvalue6(g))
						if (boutMinEig >= VERIFY_MIN_EIG) {
							val boutRelRms = sqrt(slipSumR2[edgeIdx] / slipSumY2[edgeIdx])
							for (i in 0 until 6) {
								for (j in 0 until 6) {
									solveMat6[i][j] = g[i * 6 + j] + if (i == j) COLD_LAMBDA else 0.0
								}
							}
							val du = IkMath.solveLinearSystem(solveMat6, r, zero6)
							val duP = sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2])
							val duC = sqrt(du[3] * du[3] + du[4] * du[4] + du[5] * du[5])
							val boutDuM = max(duP, duC)
							g.fill(0.0)
							r.fill(0.0)
							slipSumY2[edgeIdx] = 0.0
							slipSumR2[edgeIdx] = 0.0
							slipExcS[edgeIdx] = 0.0
							slipLastBoutClockS[edgeIdx] = elapsedS
							val slipBoutBad = (boutRelRms >= SLIP_MIN_REL_RMS_FOR_DU && boutDuM > SLIP_MAX_DU_M) ||
								(boutRelRms > SLIP_MAX_REL_RMS && boutDuM > VERIFY_MAX_DU_M)
							if (slipBoutBad) {
								slipBadBouts[edgeIdx]++
								if (slipBadBouts[edgeIdx] >= SLIP_CONSECUTIVE_BOUTS) {
									edgeVerifiedLock[edgeIdx] = false
									edgeGreen[edgeIdx] = false
									edgeWarmTrusted[edgeIdx] = false
									edgeSuspectedSlip[edgeIdx] = true
									sessionLockedGreen = false
									persistedAllGreen = false
									edgeMinEig[edgeIdx] = 0.0
									edgeStabCm[edgeIdx] = 999.0
									edgeLambda[edgeIdx] = COLD_LAMBDA
									System.arraycopy(uNominal[edgeIdx], 0, uPrior[edgeIdx], 0, 6)
									System.arraycopy(uNominal[edgeIdx], 0, uHat[edgeIdx], 0, 6)
									slipBadBouts[edgeIdx] = 0
									nextSolveAtS = elapsedS + 1.0
									LogManager.warning(
										"[OnlineStrapSelfID] Strap slip suspected on ${ed.name} " +
											"(2 consecutive bouts relRms=${"%.3f".format(boutRelRms)}, du=${"%.1f".format(boutDuM * 100.0)} cm); re-learning from nominal",
									)
									lastSnapshot = buildSnapshot()
								}
							} else {
								slipBadBouts[edgeIdx] = 0
							}
						}
					}
				}
				continue
			}

			if (edgeVerifying[edgeIdx]) {
				// Unweighted residual + 6-DOF Gram innovation with min-eigenvalue conditioning gate (>= 12.0)
				// so real strap slips are never masked by Cauchy-4 down-weighting or 1-axis motion.
				if (ySq >= VERIFY_MIN_Y_MPS2 * VERIFY_MIN_Y_MPS2) {
					val g = gram[edgeIdx]
					val r = rhs[edgeIdx]
					for (i in 0 until 6) {
						val a0i = aEdge[i]
						val a1i = aEdge[6 + i]
						val a2i = aEdge[12 + i]
						r[i] += dt * (a0i * rEdge[0] + a1i * rEdge[1] + a2i * rEdge[2])
						for (j in i until 6) {
							val v = dt * (a0i * aEdge[j] + a1i * aEdge[6 + j] + a2i * aEdge[12 + j])
							g[i * 6 + j] += v
							if (j != i) g[j * 6 + i] += v
						}
					}
					verSumY2[edgeIdx] += dt * ySq
					verSumR2[edgeIdx] += dt * rSq
					verExcS[edgeIdx] += dt
					if (verExcS[edgeIdx] >= VERIFY_MIN_EXC_S &&
						verSumY2[edgeIdx] >= VERIFY_MIN_Y2 &&
						elapsedS >= verNextEigCheckS[edgeIdx]
					) {
						verNextEigCheckS[edgeIdx] = elapsedS + 1.0
						val verMinEig = max(0.0, symmetricMinEigenvalue6(g))
						if (verMinEig >= VERIFY_MIN_EIG) {
							val relRms = sqrt(verSumR2[edgeIdx] / verSumY2[edgeIdx])
							for (i in 0 until 6) {
								for (j in 0 until 6) {
									solveMat6[i][j] = g[i * 6 + j] + if (i == j) COLD_LAMBDA else 0.0
								}
							}
							val du = IkMath.solveLinearSystem(solveMat6, r, zero6)
							val duP = sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2])
							val duC = sqrt(du[3] * du[3] + du[4] * du[4] + du[5] * du[5])
							val duMaxM = max(duP, duC)
							lastVerifyRelRms[edgeIdx] = relRms
							lastVerifyDuM[edgeIdx] = duMaxM
							lastVerifyMinEig[edgeIdx] = verMinEig
							g.fill(0.0)
							r.fill(0.0)
							val verifyPassed = (duMaxM <= VERIFY_MAX_DU_M) &&
								(relRms <= VERIFY_MAX_REL_RMS) &&
								!(relRms > SLIP_MAX_REL_RMS && duMaxM > VERIFY_REL_DU_GATE_M)
							if (verifyPassed) {
								edgeVerifying[edgeIdx] = false
								edgeVerifiedLock[edgeIdx] = true
								edgeGreen[edgeIdx] = true
								edgeSuspectedSlip[edgeIdx] = false
								if (edgeMinEig[edgeIdx] < SIGMA_MIN_THRESH) edgeMinEig[edgeIdx] = SIGMA_MIN_THRESH
								edgeStabCm[edgeIdx] = 0.0
								if (isReportedEdge) {
									LogManager.info(
										"[OnlineStrapSelfID] Edge ${ed.name} verified unchanged " +
											"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)})",
									)
								}
							} else {
								edgeVerifying[edgeIdx] = false
								edgeVerifiedLock[edgeIdx] = false
								edgeGreen[edgeIdx] = false
								edgeWarmTrusted[edgeIdx] = false
								edgeMinEig[edgeIdx] = 0.0
								edgeStabCm[edgeIdx] = 999.0
								edgeLambda[edgeIdx] = COLD_LAMBDA
								System.arraycopy(uNominal[edgeIdx], 0, uPrior[edgeIdx], 0, 6)
								System.arraycopy(uNominal[edgeIdx], 0, uHat[edgeIdx], 0, 6)
								if (isReportedEdge) {
									LogManager.info(
										"[OnlineStrapSelfID] Edge ${ed.name} strap movement detected " +
											"(relRms=${"%.3f".format(relRms)}, du=${"%.1f".format(duMaxM * 100.0)} cm, minEig=${"%.1f".format(verMinEig)}); re-learning from nominal",
									)
								}
							}
							if (isReportedEdge) {
								lastSnapshot = buildSnapshot()
							}
						}
					}
				}
				continue
			}

			// Continuous Cauchy-4 residual down-weighting (rejects in-place pokes/impacts without losing rigid motion):
			// w = 1 / (1 + (r / d)^4), d = max(0.30, 0.85 * L_edge) + 0.25 * ||y||
			val dScale = max(CAUCHY_FLOOR_MPS2, CAUCHY_EDGE_LEN_COEFF * edgeCharLen[edgeIdx]) + CAUCHY_Y_ALPHA * sqrt(ySq)
			val ratioSq = rSq / (dScale * dScale)
			val dtW = dt / (1.0 + ratioSq * ratioSq)

			val g = gram[edgeIdx]
			val r = rhs[edgeIdx]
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

		// When all active edges are locked GREEN, bound auxiliary E8 solves to a short grace window, then short-circuit!
		if (allLockedNow && auxE8PostLockRemainingS > 0.0) {
			auxE8PostLockRemainingS = max(0.0, auxE8PostLockRemainingS - dt)
		}
		val dirEdgeIdx = IkDefaults.EDGE_HIP_CHEST_DIRECT
		val auxE8NeedsSolve = !isEdgeActive(dirEdgeIdx) &&
			isEdgeSolved(dirEdgeIdx) &&
			(!edgeGreen[dirEdgeIdx] || edgeVerifying[dirEdgeIdx]) &&
			(auxE8PostLockRemainingS > 0.0)
		if (allLockedNow && !auxE8NeedsSolve) return true

		// Also accumulate CHEST(2)->HEAD 3x3 Gram while active edges are still learning
		if (!allLockedNow) {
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
					rhsCh[i] += dt * (k0i * yh0 + k1i * yh1 + k2i * yh2)
					for (j in i until 3) {
						val v = dt * (k0i * kF[chKOff + j] + k1i * kF[chKOff + 3 + j] + k2i * kF[chKOff + 6 + j])
						gramCh[i * 3 + j] += v
						if (j != i) gramCh[j * 3 + i] += v
					}
				}
			}

			tAccumS += dt
			nUpdates++
		}

		if (elapsedS >= nextSolveAtS) {
			solveAndCheckGreen(elapsedS)
			nextSolveAtS = elapsedS + 1.0
		}
		return true
	}

	/** Solves active and auxiliary edges via stock `commons-math3` Cholesky & EigenDecomposition and updates GREEN flags. */
	fun solveAndCheckGreen(tNowS: Double = elapsedS): StrapSnapshot {
		val allLockedNow = isLockedGreen()
		for (ed in ALL_EDGES) {
			val e = ed.index
			if (!isEdgeSolved(e)) continue
			if (edgeVerifying[e] || (edgeGreen[e] && (edgeVerifiedLock[e] || allLockedNow))) continue
			val g = gram[e]
			val r = rhs[e]
			val pr = uPrior[e]
			val lam = edgeLambda[e]
			for (i in 0 until 6) {
				solveRhs6[i] = r[i] + lam * pr[i]
				for (j in 0 until 6) {
					solveMat6[i][j] = g[i * 6 + j] + if (i == j) lam else 0.0
				}
			}
			val sol = IkMath.solveLinearSystem(solveMat6, solveRhs6, pr)
			val dst = uHat[e]
			System.arraycopy(sol, 0, dst, 0, 6)
			clampEdgeAnatomical(e, dst)
			clampVec3(dst, 0, MAX_LEVER_M)
			clampVec3(dst, 3, MAX_LEVER_M)
		}

		// Solve CHEST->HEAD 3x3 (uChHat is unpersisted so always use COLD_LAMBDA even on warmStart)
		if (!allLockedNow) {
			for (i in 0 until 3) {
				solveRhs3[i] = rhsCh[i] + COLD_LAMBDA * uChPrior[i]
				for (j in 0 until 3) {
					solveMat3[i][j] = gramCh[i * 3 + j] + if (i == j) COLD_LAMBDA else 0.0
				}
			}
			val solCh = IkMath.solveLinearSystem(solveMat3, solveRhs3, uChPrior)
			System.arraycopy(solCh, 0, uChHat, 0, 3)
			clampVec3(uChHat, 0, 0.55)
		}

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
			val minEig = max(0.0, symmetricMinEigenvalue6(gram[e]))
			edgeMinEig[e] = minEig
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
			if (!edgeGreen[e] && minEig >= SIGMA_MIN_THRESH && dMaxM < STAB_THRESH_M) {
				edgeGreen[e] = true
				edgeSuspectedSlip[e] = false
			}
			if (isRep && !edgeGreen[e]) allG = false
		}

		if (allG && !anyVerifying) {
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
						"[OnlineStrapSelfID] All edges GREEN, but saved strap offset validation rejected persistence",
					)
				}
			}
		}

		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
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

	private fun clampEdgeAnatomical(e: Int, u: DoubleArray) {
		when (e) {
			0 -> {
				// HIP->WAIST: hip sits below/near hip-waist joint (capped at hipLength so E0 never slides below hip sockets)
				u[1] = u[1].coerceIn(-0.02, boneHipLen)
				u[4] = min(u[4], 0.02)
			}

			1 -> {
				// WAIST->CHEST: waist sits below/near waist-chest joint, chest strap sits above it
				u[1] = max(u[1], -0.02)
				u[4] = min(u[4], -ANAT_AXIAL_FRAC * boneChestLen)
			}

			2, 3 -> {
				// HIP->L/R_TH: thigh strap sits on limb below hip joint
				u[4] = max(u[4], ANAT_AXIAL_FRAC * boneUpperLegLen)
			}

			4, 5 -> {
				// L/R_TH->L/R_SH: thigh strap sits above knee joint, shin strap sits below knee joint
				u[1] = min(u[1], -ANAT_AXIAL_FRAC * boneUpperLegLen)
				u[4] = max(u[4], ANAT_AXIAL_FRAC * boneLowerLegLen)
			}

			6, 7 -> {
				// CH->L/R_UA: upper-arm strap sits on limb below shoulder joint
				u[4] = max(u[4], ANAT_AXIAL_FRAC * boneUpperArmLen)
			}

			IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
				// Direct HIP->CHEST shortcut when WAIST absent
				u[1] = max(u[1], -0.02)
				u[4] = min(u[4], -ANAT_AXIAL_FRAC * boneChestLen)
			}
		}
	}

	private fun clampVec3(v: DoubleArray, off: Int, maxNorm: Double) {
		val n = sqrt(v[off] * v[off] + v[off + 1] * v[off + 1] + v[off + 2] * v[off + 2])
		if (n > maxNorm && n > 1e-12) {
			val s = maxNorm / n
			v[off] *= s
			v[off + 1] *= s
			v[off + 2] *= s
		}
	}

	private fun normDiff3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		val dx = a[aOff] - b[bOff]
		val dy = a[aOff + 1] - b[bOff + 1]
		val dz = a[aOff + 2] - b[bOff + 2]
		return sqrt(dx * dx + dy * dy + dz * dz)
	}

	private fun symmetricMinEigenvalue6(sym: DoubleArray): Double {
		for (i in 0 until 6) {
			for (j in 0 until 6) {
				eigMat6[i][j] = sym[i * 6 + j]
			}
		}
		val eigs = EigenDecomposition(Array2DRowRealMatrix(eigMat6, false)).realEigenvalues
		var mn = eigs[0]
		for (i in 1 until eigs.size) {
			if (eigs[i] < mn) mn = eigs[i]
		}
		return mn
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.expm1
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Loose high-disturbance tracker filter using causal (`0 ms` lag) 4-Step DCS + `0.75 s`
 * (`V2`/`D2_B2`) sphere disagreement.
 *
 * Strictly downstream pose-level filter sitting AFTER `AutoHeadingRecovery.applyDownstreamToSkeleton`
 * and BEFORE extended knee/spine recompute + `AnalyticalSmoothSpine`:
 *   - Enforces Hard Law #1 (`0.000000 mm` bone stretch: unit-quaternion `setRotation` writes only).
 *   - Enforces Hard Law #4 (never mutates raw trackers, `OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`,
 *     `HmdRecenterGuard`, or `PhysicsProportionsCalibrator`).
 *   - Zero per-tick heap allocations on the 200+ Hz `VRServer` hot loop, 100% Android API 26 safe.
 *
 * Architecture:
 *   1. Step 1 (Physical Contradiction Signals):
 *      - Variable-dt causal `3.0 Hz` SVF4 joint-center acceleration residuals across 10 edges -> L1 star-graph `r_acc`.
 *      - `V2` strictly upstream kinematic-DAG clean-parent velocity (`0.000000 m/s` self-feedback)
 *        driving a `4.2 s` Butterworth-2 VQF tilt-error observer and free-integral stream.
 *      - Rolling `0.75 s` (`0.375 s` half-step) non-uniform divided second-difference `D2_B2` sphere-vs-FK
 *        contradiction across 13 graph edges -> L1 star-graph `d_node`.
 *      - Twist-free pure bone Y-axis swing joint cones (`66/51/87/130/165` deg + `th_cerv - 85` deg)
 *        and dynamic-gated thoracic curvature strain (`35..50` deg).
 *   2. Step 2 & 3 (Continuous DCS Weight & Hold-Release Memory):
 *      - Combined dimensionless score `S_i(t)` mapped to continuous trust `w_i(t) = 1 / (1 + S_eff / Phi)^2`.
 *      - Bounded motionless shock hold (`s_mem_cap = 12.0`, `tau_mem = 4.0 s`) with continuous release
 *        when clean translation, clean rotation (`omega > 18 deg/s`), or pose settlement persists.
 *   3. Step 4 (Zero-Stretch `SO(3)` Fallback + Trust Blend):
 *      - Body-consistent `R_body_i`: 3D spine tangent interpolation (with prone horizontal `stand_torso`
 *        guard) and rigid 2-bone leg IK from clean hip socket through landed sphere `p_landed[SH]`.
 *      - Applies `slerp(R_body_i, R_meas_i, w_i)` strictly downstream on active damped bones.
 */
class HighDisturbanceTrackerFilter {

	companion object {
		const val NUM_NODES = 9
		const val NUM_SVF_CH = 111 // 3 (p_c7) + 27 (aw) + 81 (R_meas)
		const val NUM_LPF_CH = 30 // 3 (ph) + 27 (p_raw_joints)
		const val NUM_ACC_EDGES = 10
		const val NUM_SPH_EDGES = 13

		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		// Verified Causal V2 / D2_B2 DCS solver constants
		const val D_0 = 0.105
		const val D_S = 0.055
		const val A_0 = 1.10
		const val A_S = 0.55
		const val CONE_0 = 1.0
		const val CONE_S = 8.0
		const val THOR_0 = 35.0
		const val THOR_HARD = 50.0
		const val THOR_S = 10.0
		const val PHI = 1.0
		const val TAU_POS = 0.25
		const val TAU_UP = 0.08
		const val S_MEM_CAP = 12.0
		const val TAU_MEM_C = 4.0
		const val TAU_UPSTREAM_HOLD = 2.5

		private const val SVF4_FC_HZ = 3.0
		private const val SVF4_WN = 2.0 * PI * SVF4_FC_HZ
		private const val SVF4_WN2 = SVF4_WN * SVF4_WN

		private const val LPF2_FC_HZ = 8.0
		private const val LPF2_WN = 2.0 * PI * LPF2_FC_HZ
		private const val LPF2_ZETA = 0.7071067811865476
		private const val LPF2_SIG = LPF2_ZETA * LPF2_WN
		private val LPF2_WD = LPF2_WN * sqrt(1.0 - LPF2_ZETA * LPF2_ZETA)

		private const val VQF_TAU_ACC = 4.2
		private val VQF_W0 = sqrt(2.0) / VQF_TAU_ACC
		private val VQF_W02 = VQF_W0 * VQF_W0
		private val VQF_DAMP = sqrt(2.0) * VQF_W0

		private const val LEAKY_TAU = 0.5
		private const val FREE_TAU = 1_000_000.0
		private const val WINDOW_S = 0.75
		private const val HALF_WINDOW_S = 0.375
		private const val H2_WINDOW = HALF_WINDOW_S * HALF_WINDOW_S
		private const val GAP_RESET_S = 0.15
		private const val MAX_PACKET_AGE_MS = 50.0
		private const val RING_CAP = 1024
		private const val RING_MIN_PUSH_DT_S = 0.0019

		// Body acceleration edge topology (0..7 kinematic edges, 8 HIP->CHEST, 9 CHEST->C7)
		private val ACC_EDGE_P = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2, 0, 2)
		private val ACC_EDGE_C = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 2, -1)
		private val ACC_SCALE = doubleArrayOf(1.0, 1.0, 1.0, 1.0, 1.20, 1.20, 1.75, 1.75, 1.0, 1.0)

		// Sphere graph edge topology (13 edges; parent = -1 means HMD/C7 anchor index 9; mid = intermediate chain node)
		private val SPH_EDGE_P = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2, 0, -1, -1, 0, 0)
		private val SPH_EDGE_M = intArrayOf(-1, -1, -1, -1, -1, -1, -1, -1, 1, -1, 2, 3, 4)
		private val SPH_EDGE_C = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 2, 2, 1, 5, 6)
		private val SPH_EDGE_W = doubleArrayOf(
			1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.35, 0.35, 0.70, 1.0, 0.85, 0.85, 0.85,
		)

		// Generous human_max + 10 deg Y-swing ROM limits (deg)
		private const val CONE_01 = 66.0
		private const val CONE_12 = 51.0
		private const val CONE_02 = 87.0
		private const val CONE_03 = 130.0
		private const val CONE_04 = 130.0
		private const val CONE_35 = 165.0
		private const val CONE_46 = 165.0

		// Nominal proportions fallback (meters)
		private const val DEF_HEAD_SHIFT = 0.14266
		private const val DEF_NECK_LEN = 0.07949
		private const val DEF_UCH_LEN = 0.19991
		private const val DEF_CH_LEN = 0.19991
		private const val DEF_WA_LEN = 0.18464
		private const val DEF_HI_LEN = 0.041122817
		private const val DEF_HIPS_W = 0.26
		private const val DEF_SH_W = 0.35
		private const val DEF_SH_DIST = 0.10
		private const val DEF_UL_LEN = 0.41781
		private const val DEF_LL_LEN = 0.50828
		private const val DEF_UA_LEN = 0.31701
	}

	@Volatile
	var enabled: Boolean = true
		set(value) {
			if (field != value) {
				field = value
				if (!value) {
					reset()
				}
			}
		}

	@Volatile
	var pausedForCalibration: Boolean = false
		set(value) {
			if (field != value) {
				field = value
				if (value) {
					reset()
				}
			}
		}

	@Volatile
	var isActive: Boolean = false
		private set

	@Volatile
	var latestMinW: Double = 1.0
		private set

	@Volatile
	var latestDampedCount: Int = 0
		private set

	@Volatile
	var latestDampedSlot: Int = -1
		private set

	// Per-tick timing and epoch state
	private var lastUpdateNs: Long = 0L
	private var clockS: Double = 0.0
	private var epochId: Int = 0
	private var filtersInitialized: Boolean = false

	// Topology flags & tracker references
	private var lastHasSeparateWaist: Boolean = true
	private var hasSeparateWaist: Boolean = true
	private var hasLeftArm: Boolean = true
	private var hasRightArm: Boolean = true

	// Body proportions (meters)
	private var headShift = DEF_HEAD_SHIFT
	private var neckLen = DEF_NECK_LEN
	private var ucLen = DEF_UCH_LEN
	private var chLen = DEF_CH_LEN
	private var waLen = DEF_WA_LEN
	private var hiLen = DEF_HI_LEN
	private var hipsWidth = DEF_HIPS_W
	private var shWidth = DEF_SH_W
	private var shDist = DEF_SH_DIST
	private var ulLen = DEF_UL_LEN
	private var llLen = DEF_LL_LEN
	private var uaLen = DEF_UA_LEN

	// Strap lever arms & local offsets (zero alloc)
	private val uEdge = DoubleArray(9 * 6)
	private val u6Tmp = DoubleArray(6)
	private val uChTop = DoubleArray(3)
	private val localOffs = DoubleArray(NUM_NODES * 3)

	// Input buffers for current frame
	private val curPh = DoubleArray(3)
	private val curRh = DoubleArray(9)
	private val curRNk = DoubleArray(9)
	private val curAw = DoubleArray(NUM_NODES * 3)
	private val curRmeas = DoubleArray(NUM_NODES * 9)
	private val prevRmeas = DoubleArray(NUM_NODES * 9)
	private val curFresh = BooleanArray(NUM_NODES)
	private var curHmdFresh = true
	private var curFreshMask = 0

	// Raw FK positions (imu centers + c7 + raw joints)
	private val curPc7 = DoubleArray(3)
	private val curPfk = DoubleArray(NUM_NODES * 3)
	private val curJointsRaw = DoubleArray(NUM_NODES * 3) // [L5, T12, C7, LHip, RHip, LK, RK, LSh, RSh]

	// Causal SVF4 (111 channels)
	private val svfXNow = DoubleArray(NUM_SVF_CH)
	private val svfXPrev = DoubleArray(NUM_SVF_CH)
	private val svfY1 = DoubleArray(NUM_SVF_CH)
	private val svfV1 = DoubleArray(NUM_SVF_CH)
	private val svfY2 = DoubleArray(NUM_SVF_CH)
	private val svfV2 = DoubleArray(NUM_SVF_CH)
	private val svfOut = DoubleArray(NUM_SVF_CH)
	private val svfD2 = DoubleArray(NUM_SVF_CH)

	// Accel edge & IRLS node fault state
	private val accEdgeRes = DoubleArray(NUM_ACC_EDGES)
	private val accEdgeActive = BooleanArray(NUM_ACC_EDGES)
	private val curRAcc = DoubleArray(NUM_NODES)

	// Causal 8 Hz Butterworth-2 LPF + velocity (30 channels: ph(3) + pRawJoints(27))
	private val lpfXNow = DoubleArray(NUM_LPF_CH)
	private val lpfXPrev = DoubleArray(NUM_LPF_CH)
	private val lpfY = DoubleArray(NUM_LPF_CH)
	private val lpfV = DoubleArray(NUM_LPF_CH)

	// V2 Pass-1 (HMD anchor) VQF + free integral
	private val vqfHmdY = DoubleArray(2)
	private val vqfHmdZ = DoubleArray(2)
	private val vFreeH = DoubleArray(NUM_NODES * 3)
	private val pFreeH = DoubleArray(NUM_NODES * 3)
	private val aFreeH = DoubleArray(NUM_NODES * 3)
	private val prevVhmd = DoubleArray(3)
	private val prevAFreeH = DoubleArray(NUM_NODES * 3)
	private val sphEdgeDH = DoubleArray(NUM_SPH_EDGES)
	private val sphEdgeActive = BooleanArray(NUM_SPH_EDGES)
	private val upstreamHoldS = DoubleArray(5) // ch, wa, hp, lth, rth
	private val vAnchor = DoubleArray(NUM_NODES * 3)
	private val prevVAnchor = DoubleArray(NUM_NODES * 3)

	// V2 Pass-2 (Clean-Parent anchor) VQF + leaky/free/shin streams
	private val vqfNodeY = DoubleArray(NUM_NODES * 2)
	private val vqfNodeZ = DoubleArray(NUM_NODES * 2)
	private val aCorr = DoubleArray(NUM_NODES * 3)
	private val prevACorr = DoubleArray(NUM_NODES * 3)
	private val pSph = DoubleArray(NUM_NODES * 3)
	private val vSph = DoubleArray(NUM_NODES * 3)
	private val pFree = DoubleArray(NUM_NODES * 3)
	private val vFree = DoubleArray(NUM_NODES * 3)
	private val vSphSh = DoubleArray(6) // L_SH(0..2), R_SH(3..5) anchored to hip socket
	private val vSphLnd = DoubleArray(NUM_NODES * 3)
	private val prevVSph = DoubleArray(NUM_NODES * 3)
	private val prevVSphLnd = DoubleArray(NUM_NODES * 3)

	// Ring buffer for causal 0.75 s D2_B2 lookback and displacement checks
	private val ringT = DoubleArray(RING_CAP)
	private val ringEpoch = IntArray(RING_CAP)
	private val ringFreshMask = IntArray(RING_CAP)
	private val ringPc7 = DoubleArray(RING_CAP * 3)
	private val ringPfk = DoubleArray(RING_CAP * NUM_NODES * 3)
	private val ringPfreeH = DoubleArray(RING_CAP * NUM_NODES * 3)
	private val ringPfree = DoubleArray(RING_CAP * NUM_NODES * 3)
	private val ringPsph = DoubleArray(RING_CAP * NUM_NODES * 3)
	private var ringWrite = 0
	private var ringCount = 0
	private var lastRingPushClockS = -1e9

	// Sphere disagreement & geometry strain arrays
	private val sphEdgeD = DoubleArray(NUM_SPH_EDGES)
	private val curDNode = DoubleArray(NUM_NODES)
	private val coneNode = DoubleArray(NUM_NODES)
	private var curThThor = 0.0
	private var curResCh = 0.0
	private var curResWa = 0.0

	// DCS score, hold-release memory, weights, landed spheres
	private val zD = DoubleArray(NUM_NODES)
	private val zA = DoubleArray(NUM_NODES)
	private val zCone = DoubleArray(NUM_NODES)
	private val zSp = DoubleArray(NUM_NODES)
	private val sInst = DoubleArray(NUM_NODES)
	private val sEff = DoubleArray(NUM_NODES)
	private val wInst = DoubleArray(NUM_NODES) { 1.0 }
	private val curW = DoubleArray(NUM_NODES) { 1.0 }
	private val mShock = DoubleArray(NUM_NODES)
	private val omegaEma = DoubleArray(NUM_NODES)
	private val pSphDispNorm = DoubleArray(NUM_NODES)
	private val motAgreeEma = DoubleArray(NUM_NODES)
	private val poseAgreeEma = DoubleArray(NUM_NODES)
	private val angBodyDeg = DoubleArray(NUM_NODES)
	private val pLandedPre = DoubleArray(NUM_NODES * 3)
	private val pLanded = DoubleArray(NUM_NODES * 3)
	private val wChain = DoubleArray(NUM_NODES)

	// R_body & final qEst output (both matrices + quaternions; zero allocs on readback)
	private val rBodyPre = DoubleArray(NUM_NODES * 9)
	private val rBody = DoubleArray(NUM_NODES * 9)
	private val rEst = DoubleArray(NUM_NODES * 9)
	private val qMeasX = DoubleArray(NUM_NODES)
	private val qMeasY = DoubleArray(NUM_NODES)
	private val qMeasZ = DoubleArray(NUM_NODES)
	private val qMeasW = DoubleArray(NUM_NODES) { 1.0 }
	private val qEstX = DoubleArray(NUM_NODES)
	private val qEstY = DoubleArray(NUM_NODES)
	private val qEstZ = DoubleArray(NUM_NODES)
	private val qEstW = DoubleArray(NUM_NODES) { 1.0 }
	private val slotDamped = BooleanArray(NUM_NODES)

	// IRLS 9x9 Cholesky scratch (reused cleanly for both acc & sph star-graph solves)
	private val irlsBtWB = DoubleArray(81)
	private val irlsRhs = DoubleArray(9)
	private val irlsS = DoubleArray(9)
	private val irlsSPrev = DoubleArray(9)
	private val irlsL = DoubleArray(81)
	private val irlsPred = DoubleArray(13)
	private val irlsW = DoubleArray(13)
	private val irlsBw = DoubleArray(13 * 9)
	private val irlsRw = DoubleArray(13)

	// Vector/SO(3) scratch helpers
	private val vTmpA = DoubleArray(3)
	private val vTmpB = DoubleArray(3)
	private val vTmpC = DoubleArray(3)
	private val rTmp9 = DoubleArray(9)
	private val rTmp2_9 = DoubleArray(9)
	private val qTmp4A = DoubleArray(4)
	private val qTmp4B = DoubleArray(4)

	init {
		reset()
	}

	fun reset() {
		lastUpdateNs = 0L
		resetContinuousState(incrementEpoch = true)
	}

	fun onYawOrRecenterReset() {
		lastUpdateNs = 0L
		resetContinuousState(incrementEpoch = true)
	}

	private fun resetContinuousState(incrementEpoch: Boolean) {
		if (incrementEpoch) {
			epochId++
		}
		filtersInitialized = false
		ringWrite = 0
		ringCount = 0
		lastRingPushClockS = -1e9
		svfXNow.fill(0.0)
		svfXPrev.fill(0.0)
		svfY1.fill(0.0)
		svfV1.fill(0.0)
		svfY2.fill(0.0)
		svfV2.fill(0.0)
		svfOut.fill(0.0)
		svfD2.fill(0.0)
		lpfXNow.fill(0.0)
		lpfXPrev.fill(0.0)
		lpfY.fill(0.0)
		lpfV.fill(0.0)
		vqfHmdY.fill(0.0)
		vqfHmdZ.fill(0.0)
		vqfNodeY.fill(0.0)
		vqfNodeZ.fill(0.0)
		vFreeH.fill(0.0)
		pFreeH.fill(0.0)
		aFreeH.fill(0.0)
		prevAFreeH.fill(0.0)
		prevVhmd.fill(0.0)
		upstreamHoldS.fill(0.0)
		vAnchor.fill(0.0)
		prevVAnchor.fill(0.0)
		aCorr.fill(0.0)
		prevACorr.fill(0.0)
		pSph.fill(0.0)
		vSph.fill(0.0)
		pFree.fill(0.0)
		vFree.fill(0.0)
		vSphSh.fill(0.0)
		vSphLnd.fill(0.0)
		prevVSph.fill(0.0)
		prevVSphLnd.fill(0.0)
		omegaEma.fill(0.0)
		pSphDispNorm.fill(0.0)
		motAgreeEma.fill(0.0)
		poseAgreeEma.fill(0.0)
		mShock.fill(0.0)
		sInst.fill(0.0)
		sEff.fill(0.0)
		curRAcc.fill(0.0)
		curDNode.fill(0.0)
		coneNode.fill(0.0)
		wInst.fill(1.0)
		curW.fill(1.0)
		slotDamped.fill(false)
		for (k in 0 until NUM_NODES) {
			qMeasX[k] = 0.0
			qMeasY[k] = 0.0
			qMeasZ[k] = 0.0
			qMeasW[k] = 1.0
			qEstX[k] = 0.0
			qEstY[k] = 0.0
			qEstZ[k] = 0.0
			qEstW[k] = 1.0
		}
		isActive = false
		latestMinW = 1.0
		latestDampedCount = 0
		latestDampedSlot = -1
	}

	fun isSlotDamped(slot: Int): Boolean = enabled && !pausedForCalibration && slot in 0 until NUM_NODES && slotDamped[slot]

	fun getSlotWeight(slot: Int): Double = if (slot in 0 until NUM_NODES) curW[slot] else 1.0

	fun copyWeights(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		for (k in 0 until len) dst9[k] = curW[k]
	}

	fun copyDNodes(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		for (k in 0 until len) dst9[k] = curDNode[k]
	}

	fun copyRAccs(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		for (k in 0 until len) dst9[k] = curRAcc[k]
	}

	internal fun copyVAnchorForTest(dst27: DoubleArray) {
		val len = min(NUM_NODES * 3, dst27.size)
		System.arraycopy(vAnchor, 0, dst27, 0, len)
	}

	internal fun copyDiagDebugForTest(coneDst9: DoubleArray, zSpDst9: DoubleArray, metaDst4: DoubleArray) {
		val len = min(NUM_NODES, coneDst9.size)
		System.arraycopy(coneNode, 0, coneDst9, 0, len)
		System.arraycopy(zSp, 0, zSpDst9, 0, min(NUM_NODES, zSpDst9.size))
		if (metaDst4.size >= 4) {
			metaDst4[0] = curThThor
			metaDst4[1] = curResCh
			metaDst4[2] = curResWa
			metaDst4[3] = sphEdgeD[9]
		}
	}

	fun getEffectiveSlotQuat(slot: Int): Quaternion {
		if (slot !in 0 until NUM_NODES) return Quaternion.IDENTITY
		return Quaternion(
			qEstW[slot].toFloat(),
			qEstX[slot].toFloat(),
			qEstY[slot].toFloat(),
			qEstZ[slot].toFloat(),
		).unit()
	}

	fun getResolvedSlotRotation(slot: Int, fallbackTracker: Tracker?, ah: AutoHeadingRecovery?): Quaternion {
		if (slot in 0 until NUM_NODES && isSlotDamped(slot)) {
			return getEffectiveSlotQuat(slot)
		}
		if (fallbackTracker == null) return Quaternion.IDENTITY
		val base = fallbackTracker.getRotation()
		val yawSlot = if (slot == 1 && !hasSeparateWaist) 0 else slot
		val yawRad = ah?.getAppliedYawRad(yawSlot) ?: 0f
		return if (abs(yawRad) > 1e-5f) {
			val h = 0.5 * yawRad
			val qYaw = Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
			(qYaw * base).unit()
		} else {
			base
		}
	}

	/**
	 * Live 200+ Hz entry point called from `HumanSkeleton.updatePose()` strictly AFTER
	 * `AutoHeadingRecovery.applyDownstreamToSkeleton` and BEFORE extended model recompute +
	 * `AnalyticalSmoothSpine`.
	 */
	fun update(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		autoHeading: AutoHeadingRecovery?,
		nowNs: Long = System.nanoTime(),
	) {
		if (!enabled || pausedForCalibration || skeleton.getPauseTracking()) {
			slotDamped.fill(false)
			isActive = false
			latestMinW = 1.0
			latestDampedCount = 0
			latestDampedSlot = -1
			return
		}

		val head = skeleton.headTracker
		val pelvis = skeleton.hipTracker ?: skeleton.waistTracker
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker
		val lTh = skeleton.leftUpperLegTracker
		val rTh = skeleton.rightUpperLegTracker
		val lSh = skeleton.leftLowerLegTracker
		val rSh = skeleton.rightLowerLegTracker

		if (head == null ||
			!head.hasPosition ||
			!head.hasRotation ||
			pelvis == null ||
			chest == null ||
			lTh == null ||
			rTh == null ||
			lSh == null ||
			rSh == null
		) {
			if (filtersInitialized) reset()
			return
		}

		val sepWaist = (skeleton.hipTracker != null && waist != null)
		val lUa = if (!skeleton.isTrackingLeftArmFromController) skeleton.leftUpperArmTracker else null
		val rUa = if (!skeleton.isTrackingRightArmFromController) skeleton.rightUpperArmTracker else null

		// Wait safely until active trackers have completed initial reset
		if (pelvis.needReset ||
			(sepWaist && waist.needReset) ||
			chest.needReset ||
			lTh.needReset ||
			rTh.needReset ||
			lSh.needReset ||
			rSh.needReset ||
			(lUa != null && lUa.needReset) ||
			(rUa != null && rUa.needReset)
		) {
			if (filtersInitialized) reset()
			return
		}

		val ph = head.position
		val qh = head.getRotation()
		if (!ph.x.isFinite() ||
			!ph.y.isFinite() ||
			!ph.z.isFinite() ||
			!qh.w.isFinite() ||
			!qh.x.isFinite() ||
			!qh.y.isFinite() ||
			!qh.z.isFinite()
		) {
			return
		}

		val dtS = advanceClockAndCheckDt(nowNs)
		if (dtS < 0.0) {
			// Duplicate exact nanosecond tick: apply existing state cleanly without double-stepping
			applyToSkeletonBones(skeleton)
			return
		}

		hasSeparateWaist = sepWaist
		hasLeftArm = (lUa != null)
		hasRightArm = (rUa != null)
		if (lastHasSeparateWaist != hasSeparateWaist) {
			lastHasSeparateWaist = hasSeparateWaist
			resetContinuousState(incrementEpoch = true)
		}

		loadProportionsFromSkeleton(skeleton)
		loadEdgeLeversFromEstimator(trackerPositionEstimator)

		curPh[0] = ph.x.toDouble()
		curPh[1] = ph.y.toDouble()
		curPh[2] = ph.z.toDouble()
		IkMath.quatToMat3(qh, curRh, 0)
		val neckT = skeleton.neckTracker
		if (neckT != null && isFreshTracker(neckT, nowNs)) {
			IkMath.quatToMat3(neckT.getRotation(), curRNk, 0)
		} else {
			System.arraycopy(curRh, 0, curRNk, 0, 9)
		}
		curHmdFresh = isFreshTracker(head, nowNs)

		packSlotFromTracker(0, pelvis, autoHeading, 0, nowNs)
		if (hasSeparateWaist && waist != null) {
			packSlotFromTracker(1, waist, autoHeading, 1, nowNs)
		} else {
			copySlotFrom(1, 0)
			curFresh[1] = false
		}
		packSlotFromTracker(2, chest, autoHeading, 2, nowNs)
		packSlotFromTracker(3, lTh, autoHeading, 3, nowNs)
		packSlotFromTracker(4, rTh, autoHeading, 4, nowNs)
		packSlotFromTracker(5, lSh, autoHeading, 5, nowNs)
		packSlotFromTracker(6, rSh, autoHeading, 6, nowNs)
		if (lUa != null) {
			packSlotFromTracker(7, lUa, autoHeading, 7, nowNs)
		} else {
			packAbsentSlot(7, copyOrientationSlot = 2)
		}
		if (rUa != null) {
			packSlotFromTracker(8, rUa, autoHeading, 8, nowNs)
		} else {
			packAbsentSlot(8, copyOrientationSlot = 2)
		}

		stepCore(dtS)
		isActive = true
		applyToSkeletonBones(skeleton)
	}

	/**
	 * Deterministic direct step entry point for JUnit parity & real-capture verification.
	 */
	fun stepDirect(
		dtS: Double,
		pHmd: Vector3,
		qHmd: Quaternion,
		qImu9: Array<Quaternion>,
		aWorld9x3: DoubleArray,
		fresh9: BooleanArray? = null,
		hmdFresh: Boolean = true,
		hasSeparateWaistFlag: Boolean = true,
		hasLeftArmFlag: Boolean = true,
		hasRightArmFlag: Boolean = true,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		proportions12: DoubleArray? = null,
	) {
		if (!enabled || pausedForCalibration) {
			slotDamped.fill(false)
			isActive = false
			latestMinW = 1.0
			latestDampedCount = 0
			latestDampedSlot = -1
			return
		}

		if (proportions12 != null && proportions12.size >= 12) {
			headShift = proportions12[0]
			neckLen = proportions12[1]
			ucLen = proportions12[2]
			chLen = proportions12[3]
			waLen = proportions12[4]
			hiLen = proportions12[5]
			hipsWidth = proportions12[6]
			shWidth = proportions12[7]
			shDist = proportions12[8]
			ulLen = proportions12[9]
			llLen = proportions12[10]
			uaLen = proportions12[11]
		}

		val resetDueToGap = !filtersInitialized || dtS <= 0.0 || dtS > GAP_RESET_S || lastHasSeparateWaist != hasSeparateWaistFlag
		hasSeparateWaist = hasSeparateWaistFlag
		hasLeftArm = hasLeftArmFlag
		hasRightArm = hasRightArmFlag
		if (resetDueToGap) {
			if (filtersInitialized) {
				resetContinuousState(incrementEpoch = true)
			}
		}
		lastHasSeparateWaist = hasSeparateWaist

		loadEdgeLeversFromEstimator(trackerPositionEstimator)

		val dtUse = if (!filtersInitialized) 0.0 else dtS.coerceIn(1e-6, GAP_RESET_S)
		clockS += dtUse

		curPh[0] = pHmd.x.toDouble()
		curPh[1] = pHmd.y.toDouble()
		curPh[2] = pHmd.z.toDouble()
		IkMath.quatToMat3(qHmd, curRh, 0)
		System.arraycopy(curRh, 0, curRNk, 0, 9)
		curHmdFresh = hmdFresh

		for (k in 0 until NUM_NODES) {
			val qk = qImu9[k]
			val nrm = sqrt(
				qk.x.toDouble() * qk.x + qk.y.toDouble() * qk.y + qk.z.toDouble() * qk.z + qk.w.toDouble() * qk.w,
			)
			val inv = if (nrm > 1e-12) 1.0 / nrm else 1.0
			qMeasX[k] = qk.x.toDouble() * inv
			qMeasY[k] = qk.y.toDouble() * inv
			qMeasZ[k] = qk.z.toDouble() * inv
			qMeasW[k] = qk.w.toDouble() * inv
			IkMath.quatToMat3(qMeasX[k], qMeasY[k], qMeasZ[k], qMeasW[k], curRmeas, k * 9)

			val f = if (fresh9 != null) fresh9[k] else true
			val active = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			curFresh[k] = active && f
			val aOff = k * 3
			if (curFresh[k]) {
				curAw[aOff] = aWorld9x3[aOff]
				curAw[aOff + 1] = aWorld9x3[aOff + 1]
				curAw[aOff + 2] = aWorld9x3[aOff + 2]
			} else {
				curAw[aOff] = 0.0
				curAw[aOff + 1] = 0.0
				curAw[aOff + 2] = 0.0
			}
		}
		if (!hasSeparateWaist) {
			copySlotFrom(1, 0)
			curFresh[1] = false
		}
		if (!hasLeftArm) packAbsentSlot(7, copyOrientationSlot = 2)
		if (!hasRightArm) packAbsentSlot(8, copyOrientationSlot = 2)

		stepCore(dtUse)
		isActive = true
	}

	private fun advanceClockAndCheckDt(nowNs: Long): Double {
		if (lastUpdateNs == 0L) {
			lastUpdateNs = nowNs
			return 0.0
		}
		val rawDt = (nowNs - lastUpdateNs) * 1e-9
		if (rawDt < 0.0 || rawDt > GAP_RESET_S) {
			resetContinuousState(incrementEpoch = true)
			lastUpdateNs = nowNs
			return 0.0
		}
		if (rawDt < 1e-6) {
			return -1.0
		}
		lastUpdateNs = nowNs
		clockS += rawDt
		return rawDt
	}

	private fun isFreshTracker(tracker: Tracker, nowNs: Long): Boolean {
		if (tracker.status != TrackerStatus.OK) return false
		val ldt = tracker.lastDataTickNs
		return ldt <= 0L || (nowNs - ldt) * 1e-6 <= MAX_PACKET_AGE_MS
	}

	private fun packSlotFromTracker(
		slot: Int,
		tracker: Tracker,
		ah: AutoHeadingRecovery?,
		yawSlot: Int,
		nowNs: Long,
	) {
		val f = isFreshTracker(tracker, nowNs)
		curFresh[slot] = f
		val qBase = tracker.getRotation()
		val yawRad = if (ah != null && ah.isApplyingLive()) ah.getAppliedYawRad(yawSlot) else 0f
		val qFinal = if (abs(yawRad) > 1e-5f) {
			val h = 0.5 * yawRad
			val qYaw = Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
			(qYaw * qBase).unit()
		} else {
			qBase
		}
		val nrm = sqrt(
			qFinal.x.toDouble() *
				qFinal.x +
				qFinal.y.toDouble() *
				qFinal.y +
				qFinal.z.toDouble() *
				qFinal.z +
				qFinal.w.toDouble() *
				qFinal.w,
		)
		val inv = if (nrm > 1e-12 && nrm.isFinite()) 1.0 / nrm else 1.0
		qMeasX[slot] = qFinal.x.toDouble() * inv
		qMeasY[slot] = qFinal.y.toDouble() * inv
		qMeasZ[slot] = qFinal.z.toDouble() * inv
		qMeasW[slot] = qFinal.w.toDouble() * inv
		IkMath.quatToMat3(qMeasX[slot], qMeasY[slot], qMeasZ[slot], qMeasW[slot], curRmeas, slot * 9)

		val aOff = slot * 3
		if (f) {
			val aw = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
			var ax = aw.x.toDouble()
			val ay = aw.y.toDouble()
			var az = aw.z.toDouble()
			if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) {
				curFresh[slot] = false
				curAw[aOff] = 0.0
				curAw[aOff + 1] = 0.0
				curAw[aOff + 2] = 0.0
			} else {
				if (abs(yawRad) > 1e-5f) {
					val c = cos(yawRad.toDouble())
					val s = sin(yawRad.toDouble())
					val rx = c * ax + s * az
					val rz = -s * ax + c * az
					ax = rx
					az = rz
				}
				curAw[aOff] = ax
				curAw[aOff + 1] = ay
				curAw[aOff + 2] = az
			}
		} else {
			curAw[aOff] = 0.0
			curAw[aOff + 1] = 0.0
			curAw[aOff + 2] = 0.0
		}
	}

	private fun copySlotFrom(dst: Int, src: Int) {
		qMeasX[dst] = qMeasX[src]
		qMeasY[dst] = qMeasY[src]
		qMeasZ[dst] = qMeasZ[src]
		qMeasW[dst] = qMeasW[src]
		System.arraycopy(curRmeas, src * 9, curRmeas, dst * 9, 9)
		System.arraycopy(curAw, src * 3, curAw, dst * 3, 3)
	}

	private fun packAbsentSlot(slot: Int, copyOrientationSlot: Int) {
		curFresh[slot] = false
		qMeasX[slot] = qMeasX[copyOrientationSlot]
		qMeasY[slot] = qMeasY[copyOrientationSlot]
		qMeasZ[slot] = qMeasZ[copyOrientationSlot]
		qMeasW[slot] = qMeasW[copyOrientationSlot]
		System.arraycopy(curRmeas, copyOrientationSlot * 9, curRmeas, slot * 9, 9)
		val aOff = slot * 3
		curAw[aOff] = 0.0
		curAw[aOff + 1] = 0.0
		curAw[aOff + 2] = 0.0
	}

	private fun loadProportionsFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		headShift = max(0.0, hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble())
		neckLen = max(0.0, hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble())
		ucLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble())
		chLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble())
		waLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble())
		hiLen = max(0.01, hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble())
		hipsWidth = max(0.05, hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble())
		shWidth = max(0.05, hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble())
		shDist = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		ulLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble())
		llLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble())
		uaLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble())
	}

	private fun loadEdgeLeversFromEstimator(estimator: OnlineTrackerPositionEstimator?) {
		val lCh = ucLen + chLen
		val wh = 0.5 * hipsWidth
		val ws = 0.5 * shWidth
		if (estimator != null) {
			for (e in 0 until 8) {
				estimator.copyEdgeU(e, u6Tmp)
				System.arraycopy(u6Tmp, 0, uEdge, e * 6, 6)
			}
			val e8 = IkDefaults.EDGE_HIP_CHEST_DIRECT
			if (!hasSeparateWaist || estimator.isEdgeGreen(e8)) {
				estimator.copyEdgeU(e8, u6Tmp)
				System.arraycopy(u6Tmp, 0, uEdge, 8 * 6, 6)
			} else {
				val o0 = 0
				val o1 = 6
				val o8 = 8 * 6
				uEdge[o8 + 0] = uEdge[o0 + 0]
				uEdge[o8 + 1] = uEdge[o0 + 1] + 0.5 * waLen
				uEdge[o8 + 2] = uEdge[o0 + 2]
				uEdge[o8 + 3] = uEdge[o1 + 3]
				uEdge[o8 + 4] = uEdge[o1 + 4] - 0.5 * waLen
				uEdge[o8 + 5] = uEdge[o1 + 5]
			}
		} else {
			setNominalEdge(0, 0.0, 0.5 * hiLen, 0.0, 0.0, -0.5 * waLen, 0.0)
			setNominalEdge(1, 0.0, 0.5 * waLen, 0.0, 0.0, -0.5 * lCh, 0.0)
			setNominalEdge(2, -wh, -0.5 * hiLen, 0.0, 0.0, 0.5 * ulLen, 0.0)
			setNominalEdge(3, wh, -0.5 * hiLen, 0.0, 0.0, 0.5 * ulLen, 0.0)
			setNominalEdge(4, 0.0, -0.5 * ulLen, 0.0, 0.0, 0.5 * llLen, 0.0)
			setNominalEdge(5, 0.0, -0.5 * ulLen, 0.0, 0.0, 0.5 * llLen, 0.0)
			setNominalEdge(6, -ws, 0.25 * lCh, 0.0, 0.0, 0.5 * uaLen, 0.0)
			setNominalEdge(7, ws, 0.25 * lCh, 0.0, 0.0, 0.5 * uaLen, 0.0)
			setNominalEdge(
				8,
				0.0,
				min(0.40, 0.5 * (hiLen + waLen)),
				0.0,
				0.0,
				-min(0.40, 0.5 * (waLen + lCh)),
				0.0,
			)
		}

		// Local offsets relative to each bone's proximal head joint (exact corpus_calibration match)
		val u1Off = 6
		val u2Off = 12
		val u3Off = 18
		localOffs[0] = 0.5 * ((-wh - uEdge[u2Off + 0]) + (wh - uEdge[u3Off + 0]))
		localOffs[1] = 0.5 * ((-hiLen - uEdge[u2Off + 1]) + (-hiLen - uEdge[u3Off + 1]))
		localOffs[2] = 0.5 * (-uEdge[u2Off + 2] - uEdge[u3Off + 2])

		localOffs[3] = -uEdge[u1Off + 0]
		localOffs[4] = -uEdge[u1Off + 1]
		localOffs[5] = -uEdge[u1Off + 2]

		val chUx: Double
		val chUy: Double
		val chUz: Double
		if (hasSeparateWaist) {
			chUx = uEdge[u1Off + 3]
			chUy = uEdge[u1Off + 4]
			chUz = uEdge[u1Off + 5]
		} else {
			val u8Off = 8 * 6
			chUx = uEdge[u8Off + 3]
			chUy = uEdge[u8Off + 4] + 0.5 * waLen
			chUz = uEdge[u8Off + 5]
		}
		localOffs[6] = -chUx
		localOffs[7] = -chLen - chUy
		localOffs[8] = -chUz

		// Exact CHEST IMU -> C7 top-neck joint center vector
		uChTop[0] = chUx
		uChTop[1] = lCh + chUy
		uChTop[2] = chUz

		for (k in 3 until NUM_NODES) {
			val uOff = (k - 1) * 6 + 3
			val dstOff = k * 3
			localOffs[dstOff + 0] = -uEdge[uOff + 0]
			localOffs[dstOff + 1] = -uEdge[uOff + 1]
			localOffs[dstOff + 2] = -uEdge[uOff + 2]
		}
	}

	private fun setNominalEdge(e: Int, px: Double, py: Double, pz: Double, cx: Double, cy: Double, cz: Double) {
		val o = e * 6
		uEdge[o + 0] = px
		uEdge[o + 1] = py
		uEdge[o + 2] = pz
		uEdge[o + 3] = cx
		uEdge[o + 4] = cy
		uEdge[o + 5] = cz
	}

	private fun stepCore(dtS: Double) {
		curFreshMask = 0
		for (k in 0 until NUM_NODES) {
			if (curFresh[k]) curFreshMask = curFreshMask or (1 shl k)
		}
		if (curHmdFresh) curFreshMask = curFreshMask or (1 shl 9)

		// 1. Raw strict FK joint centers & IMU world positions
		computeStrictRawFk()

		// Pack SVF4 input (p_c7 + aw + R_meas) and 8 Hz LPF input (ph + raw_joints)
		System.arraycopy(curPc7, 0, svfXNow, 0, 3)
		System.arraycopy(curAw, 0, svfXNow, 3, NUM_NODES * 3)
		System.arraycopy(curRmeas, 0, svfXNow, 30, NUM_NODES * 9)

		System.arraycopy(curPh, 0, lpfXNow, 0, 3)
		System.arraycopy(curJointsRaw, 0, lpfXNow, 3, NUM_NODES * 3)

		if (!filtersInitialized) {
			initializeFiltersAndBuffers()
			filtersInitialized = true
			return
		}

		// 2. Step continuous variable-dt causal SVF4 (fc = 3.0 Hz) -> r_acc[0..8]
		stepSvf4(dtS)
		computeJointCenterRAcc()

		// 3. Step 8 Hz causal Butterworth-2 LPF + analytical velocities
		stepLpf2AndVel(dtS)

		// 4. V2 Pass-1 HMD-anchor VQF -> free stream -> push/eval D2_B2 -> upstream hold DAG v_anchor
		stepB2VqfHmd(dtS)
		for (k in 0 until NUM_NODES) {
			val o = k * 3
			if (curFresh[k]) {
				// run_b2_vqf_observer returns g_err = -z, so a_free_h = aw - g_err = aw + z
				aFreeH[o] = curAw[o] + vqfHmdZ[0]
				aFreeH[o + 1] = curAw[o + 1]
				aFreeH[o + 2] = curAw[o + 2] + vqfHmdZ[1]
			} else {
				aFreeH[o] = 0.0
				aFreeH[o + 1] = 0.0
				aFreeH[o + 2] = 0.0
			}
		}
		stepLeakyVelStream(
			dtS = dtS,
			tauLeak = FREE_TAU,
			nStreams = NUM_NODES,
			aCur = aFreeH,
			aPrev = prevAFreeH,
			vAnchorCur = lpfV, // v_hmd across all 9 nodes for Pass-1 DAG evaluation
			vAnchorPrev = prevVhmd,
			broadcastAnchor = true,
			vState = vFreeH,
			pState = pFreeH,
			vPrevOut = null,
		)
		System.arraycopy(aFreeH, 0, prevAFreeH, 0, NUM_NODES * 3)

		// Lookup 0.375 s & 0.75 s lags from ring before pushing current sample
		val lagIdx375 = findLagIndex(HALF_WINDOW_S)
		val lagIdx750 = findLagIndex(WINDOW_S)
		val vOkD2 = checkD2Validity(lagIdx375, lagIdx750)

		// Compute D2_B2 Pass-1 edge contradictions for strictly upstream DAG weights
		if (vOkD2) {
			evalD2SphereEdges(lagIdx375, lagIdx750, usePass1FreeH = true, outEdges = sphEdgeDH)
		} else {
			sphEdgeDH.fill(0.0)
		}
		computeVAnchorDag(dtS)

		// 5. V2 Pass-2 Clean-Parent VQF -> sphere, free, and thigh-immune shin streams
		stepB2VqfMulti(dtS)
		for (k in 0 until NUM_NODES) {
			val o = k * 3
			val zo = k * 2
			if (curFresh[k]) {
				aCorr[o] = curAw[o] + vqfNodeZ[zo]
				aCorr[o + 1] = curAw[o + 1]
				aCorr[o + 2] = curAw[o + 2] + vqfNodeZ[zo + 1]
			} else {
				aCorr[o] = 0.0
				aCorr[o + 1] = 0.0
				aCorr[o + 2] = 0.0
			}
		}
		// Note: run_b2_vqf_observer returns g_err = -z, and a_corr = aw - g_err = aw + z (see dcs_sphere_solver.py line 235!)
		stepLeakyVelStream(
			dtS = dtS,
			tauLeak = LEAKY_TAU,
			nStreams = NUM_NODES,
			aCur = aCorr,
			aPrev = prevACorr,
			vAnchorCur = vAnchor,
			vAnchorPrev = prevVAnchor,
			broadcastAnchor = false,
			vState = vSph,
			pState = pSph,
			vPrevOut = prevVSph,
		)
		stepLeakyVelStream(
			dtS = dtS,
			tauLeak = FREE_TAU,
			nStreams = NUM_NODES,
			aCur = aCorr,
			aPrev = prevACorr,
			vAnchorCur = vAnchor,
			vAnchorPrev = prevVAnchor,
			broadcastAnchor = false,
			vState = vFree,
			pState = pFree,
			vPrevOut = null,
		)
		stepShinHipAnchoredVelocity(dtS)

		// Evaluate Pass-2 D2_B2 sphere disagreement & displacement magnitude over 0.75 s
		if (vOkD2) {
			evalD2SphereEdges(lagIdx375, lagIdx750, usePass1FreeH = false, outEdges = sphEdgeD)
			sphEdgeD[6] = max(0.0, sphEdgeD[6] - 0.05)
			sphEdgeD[7] = max(0.0, sphEdgeD[7] - 0.05)
			solveNodeSphereDisagreement()
		} else {
			sphEdgeD.fill(0.0)
			curDNode.fill(0.0)
		}

		// p_sph_disp_norm over 0.75 s lookback in same epoch
		val dispLag = findSameEpochLagOrEarliest(lagIdx750)
		if (dispLag >= 0) {
			val pOff = dispLag * NUM_NODES * 3
			for (k in 0 until NUM_NODES) {
				val o = k * 3
				val dx = pSph[o] - ringPsph[pOff + o]
				val dy = pSph[o + 1] - ringPsph[pOff + o + 1]
				val dz = pSph[o + 2] - ringPsph[pOff + o + 2]
				pSphDispNorm[k] = sqrt(dx * dx + dy * dy + dz * dz)
			}
		} else {
			pSphDispNorm.fill(0.0)
		}

		// Push current sample to ring buffer if >= 1.9 ms elapsed since last push
		if (clockS - lastRingPushClockS >= RING_MIN_PUSH_DT_S || ringCount == 0) {
			pushRingSample()
		}

		// Update angular speed EMA
		val aOm = 1.0 - exp(-dtS / 0.12)
		val invDtO = 1.0 / max(dtS, 1e-3)
		for (k in 0 until NUM_NODES) {
			val omInst = geodesicDegMat3(curRmeas, k * 9, prevRmeas, k * 9) * invDtO
			omegaEma[k] += aOm * (omInst - omegaEma[k])
		}

		// 6. Step 2: Geometry cones + spine curvature + instantaneous score S_inst -> w_inst
		computeGeometryAndConeStrain()
		computeInstantaneousScoresAndWeights(dtS)

		// First pass landed sphere + R_body_pre (no hold-memory feedback) for pose settlement check
		System.arraycopy(vSph, 0, vSphLnd, 0, NUM_NODES * 3)
		updateLandedSphere(dtS, wInst, vSphLnd, prevVSph, pLandedPre)
		solveRBody(pLandedPre, wInst, rBodyPre)
		for (k in 0 until NUM_NODES) {
			angBodyDeg[k] = geodesicDegMat3(curRmeas, k * 9, rBodyPre, k * 9)
		}

		// 7. Step 3: Hold-release memory & final DCS trust weights w[0..8]
		computeHoldWeights(dtS)

		// 8. Step 4: Thigh-immune landed sphere + R_body + slerp(R_body, R_meas, w)
		System.arraycopy(vSph, 0, vSphLnd, 0, NUM_NODES * 3)
		val w3Sq = curW[3] * curW[3]
		val w4Sq = curW[4] * curW[4]
		val o5 = 5 * 3
		val o6 = 6 * 3
		for (c in 0 until 3) {
			vSphLnd[o5 + c] = w3Sq * vSph[o5 + c] + (1.0 - w3Sq) * vSphSh[c]
			vSphLnd[o6 + c] = w4Sq * vSph[o6 + c] + (1.0 - w4Sq) * vSphSh[3 + c]
		}
		updateLandedSphere(dtS, curW, vSphLnd, prevVSphLnd, pLanded)
		solveRBody(pLanded, curW, rBody)

		var minW = 1.0
		var dampedCnt = 0
		var worstSlot = -1
		for (k in 0 until NUM_NODES) {
			val activeSlot = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			val wk = if (activeSlot) curW[k] else 1.0
			curW[k] = wk
			if (wk < minW) {
				minW = wk
				worstSlot = k
			}
			if (activeSlot && wk < 1.0 - 1e-6) {
				dampedCnt++
				slotDamped[k] = true
				slerpMat3ToEst(k, wk)
			} else {
				slotDamped[k] = false
				System.arraycopy(curRmeas, k * 9, rEst, k * 9, 9)
				qEstX[k] = qMeasX[k]
				qEstY[k] = qMeasY[k]
				qEstZ[k] = qMeasZ[k]
				qEstW[k] = qMeasW[k]
			}
		}
		latestMinW = minW
		latestDampedCount = dampedCnt
		latestDampedSlot = if (dampedCnt > 0 && minW < 0.999) worstSlot else -1

		// Save previous-step arrays
		System.arraycopy(curRmeas, 0, prevRmeas, 0, NUM_NODES * 9)
		System.arraycopy(aFreeH, 0, prevAFreeH, 0, NUM_NODES * 3)
		System.arraycopy(lpfV, 0, prevVhmd, 0, 3)
		System.arraycopy(vAnchor, 0, prevVAnchor, 0, NUM_NODES * 3)
		System.arraycopy(aCorr, 0, prevACorr, 0, NUM_NODES * 3)
		System.arraycopy(vSph, 0, prevVSph, 0, NUM_NODES * 3)
		System.arraycopy(vSphLnd, 0, prevVSphLnd, 0, NUM_NODES * 3)
	}

	private fun initializeFiltersAndBuffers() {
		computeStrictRawFk()
		System.arraycopy(curPc7, 0, svfXNow, 0, 3)
		System.arraycopy(curAw, 0, svfXNow, 3, NUM_NODES * 3)
		System.arraycopy(curRmeas, 0, svfXNow, 30, NUM_NODES * 9)
		System.arraycopy(svfXNow, 0, svfXPrev, 0, NUM_SVF_CH)
		System.arraycopy(svfXNow, 0, svfY1, 0, NUM_SVF_CH)
		System.arraycopy(svfXNow, 0, svfY2, 0, NUM_SVF_CH)
		System.arraycopy(svfXNow, 0, svfOut, 0, NUM_SVF_CH)
		svfV1.fill(0.0)
		svfV2.fill(0.0)
		svfD2.fill(0.0)

		System.arraycopy(curPh, 0, lpfXNow, 0, 3)
		System.arraycopy(curJointsRaw, 0, lpfXNow, 3, NUM_NODES * 3)
		System.arraycopy(lpfXNow, 0, lpfXPrev, 0, NUM_LPF_CH)
		System.arraycopy(lpfXNow, 0, lpfY, 0, NUM_LPF_CH)
		lpfV.fill(0.0)

		vqfHmdY[0] = 0.0
		vqfHmdY[1] = 0.0
		vqfHmdZ.fill(0.0)
		vqfNodeY.fill(0.0)
		vqfNodeZ.fill(0.0)

		vFreeH.fill(0.0)
		System.arraycopy(curPfk, 0, pFreeH, 0, NUM_NODES * 3)
		aFreeH.fill(0.0)
		prevAFreeH.fill(0.0)
		prevVhmd.fill(0.0)
		upstreamHoldS.fill(0.0)
		vAnchor.fill(0.0)
		prevVAnchor.fill(0.0)
		aCorr.fill(0.0)
		prevACorr.fill(0.0)
		System.arraycopy(curPfk, 0, pSph, 0, NUM_NODES * 3)
		vSph.fill(0.0)
		System.arraycopy(curPfk, 0, pFree, 0, NUM_NODES * 3)
		vFree.fill(0.0)
		vSphSh.fill(0.0)
		vSphLnd.fill(0.0)
		prevVSph.fill(0.0)
		prevVSphLnd.fill(0.0)
		System.arraycopy(curPfk, 0, pLandedPre, 0, NUM_NODES * 3)
		System.arraycopy(curPfk, 0, pLanded, 0, NUM_NODES * 3)
		System.arraycopy(curRmeas, 0, prevRmeas, 0, NUM_NODES * 9)

		omegaEma.fill(0.0)
		pSphDispNorm.fill(0.0)
		motAgreeEma.fill(0.0)
		poseAgreeEma.fill(0.0)
		mShock.fill(0.0)
		curRAcc.fill(0.0)
		curDNode.fill(0.0)
		wInst.fill(1.0)
		curW.fill(1.0)
		slotDamped.fill(false)
		System.arraycopy(curRmeas, 0, rEst, 0, NUM_NODES * 9)
		System.arraycopy(qMeasX, 0, qEstX, 0, NUM_NODES)
		System.arraycopy(qMeasY, 0, qEstY, 0, NUM_NODES)
		System.arraycopy(qMeasZ, 0, qEstZ, 0, NUM_NODES)
		System.arraycopy(qMeasW, 0, qEstW, 0, NUM_NODES)
		latestMinW = 1.0
		latestDampedCount = 0
		latestDampedSlot = -1

		pushRingSample()
	}

	private fun computeStrictRawFk() {
		// p_c7 = ph + rh * (0,0,headShift) - r_nk[:, 1] * neckLen
		curPc7[0] = curPh[0] + curRh[2] * headShift - curRNk[1] * neckLen
		curPc7[1] = curPh[1] + curRh[5] * headShift - curRNk[4] * neckLen
		curPc7[2] = curPh[2] + curRh[8] * headShift - curRNk[7] * neckLen

		val c7x = curPc7[0]
		val c7y = curPc7[1]
		val c7z = curPc7[2]

		val r2 = 2 * 9
		val lTotCh = ucLen + chLen
		val t12x = c7x - lTotCh * curRmeas[r2 + 1]
		val t12y = c7y - lTotCh * curRmeas[r2 + 4]
		val t12z = c7z - lTotCh * curRmeas[r2 + 7]

		val jchx = c7x - ucLen * curRmeas[r2 + 1]
		val jchy = c7y - ucLen * curRmeas[r2 + 4]
		val jchz = c7z - ucLen * curRmeas[r2 + 7]

		val r1 = 1 * 9
		val l5x = t12x - waLen * curRmeas[r1 + 1]
		val l5y = t12y - waLen * curRmeas[r1 + 4]
		val l5z = t12z - waLen * curRmeas[r1 + 7]

		val r0 = 0
		val hptx = l5x - hiLen * curRmeas[r0 + 1]
		val hpty = l5y - hiLen * curRmeas[r0 + 4]
		val hptz = l5z - hiLen * curRmeas[r0 + 7]

		val hw = 0.5 * hipsWidth
		val lhx = hptx - hw * curRmeas[r0 + 0]
		val lhy = hpty - hw * curRmeas[r0 + 3]
		val lhz = hptz - hw * curRmeas[r0 + 6]

		val rhx = hptx + hw * curRmeas[r0 + 0]
		val rhy = hpty + hw * curRmeas[r0 + 3]
		val rhz = hptz + hw * curRmeas[r0 + 6]

		val r3 = 3 * 9
		val lkx = lhx - ulLen * curRmeas[r3 + 1]
		val lky = lhy - ulLen * curRmeas[r3 + 4]
		val lkz = lhz - ulLen * curRmeas[r3 + 7]

		val r4 = 4 * 9
		val rkx = rhx - ulLen * curRmeas[r4 + 1]
		val rky = rhy - ulLen * curRmeas[r4 + 4]
		val rkz = rhz - ulLen * curRmeas[r4 + 7]

		val ws = 0.5 * shWidth
		val lshx = c7x + curRmeas[r2 + 0] * (-ws) + curRmeas[r2 + 1] * (-shDist)
		val lshy = c7y + curRmeas[r2 + 3] * (-ws) + curRmeas[r2 + 4] * (-shDist)
		val lshz = c7z + curRmeas[r2 + 6] * (-ws) + curRmeas[r2 + 7] * (-shDist)

		val rshx = c7x + curRmeas[r2 + 0] * ws + curRmeas[r2 + 1] * (-shDist)
		val rshy = c7y + curRmeas[r2 + 3] * ws + curRmeas[r2 + 4] * (-shDist)
		val rshz = c7z + curRmeas[r2 + 6] * ws + curRmeas[r2 + 7] * (-shDist)

		// Joint order for V2 DAG: [L5, T12, C7, LHip, RHip, LK, RK, LSh, RSh]
		curJointsRaw[0] = l5x
		curJointsRaw[1] = l5y
		curJointsRaw[2] = l5z
		curJointsRaw[3] = t12x
		curJointsRaw[4] = t12y
		curJointsRaw[5] = t12z
		curJointsRaw[6] = c7x
		curJointsRaw[7] = c7y
		curJointsRaw[8] = c7z
		curJointsRaw[9] = lhx
		curJointsRaw[10] = lhy
		curJointsRaw[11] = lhz
		curJointsRaw[12] = rhx
		curJointsRaw[13] = rhy
		curJointsRaw[14] = rhz
		curJointsRaw[15] = lkx
		curJointsRaw[16] = lky
		curJointsRaw[17] = lkz
		curJointsRaw[18] = rkx
		curJointsRaw[19] = rky
		curJointsRaw[20] = rkz
		curJointsRaw[21] = lshx
		curJointsRaw[22] = lshy
		curJointsRaw[23] = lshz
		curJointsRaw[24] = rshx
		curJointsRaw[25] = rshy
		curJointsRaw[26] = rshz

		// IMU sphere positions: bone_head[k] + R_meas[k] * local_offs[k] (CHEST head is j_ch_h)
		addRotatedOffset(0, l5x, l5y, l5z)
		addRotatedOffset(1, t12x, t12y, t12z)
		addRotatedOffset(2, jchx, jchy, jchz)
		addRotatedOffset(3, lhx, lhy, lhz)
		addRotatedOffset(4, rhx, rhy, rhz)
		addRotatedOffset(5, lkx, lky, lkz)
		addRotatedOffset(6, rkx, rky, rkz)
		addRotatedOffset(7, lshx, lshy, lshz)
		addRotatedOffset(8, rshx, rshy, rshz)
	}

	private fun addRotatedOffset(k: Int, bx: Double, by: Double, bz: Double) {
		val rOff = k * 9
		val oOff = k * 3
		val lx = localOffs[oOff]
		val ly = localOffs[oOff + 1]
		val lz = localOffs[oOff + 2]
		curPfk[oOff] = bx + curRmeas[rOff] * lx + curRmeas[rOff + 1] * ly + curRmeas[rOff + 2] * lz
		curPfk[oOff + 1] = by + curRmeas[rOff + 3] * lx + curRmeas[rOff + 4] * ly + curRmeas[rOff + 5] * lz
		curPfk[oOff + 2] = bz + curRmeas[rOff + 6] * lx + curRmeas[rOff + 7] * ly + curRmeas[rOff + 8] * lz
	}

	private fun stepSvf4(dtS: Double) {
		val wnDt = SVF4_WN * dtS
		val ex = exp(-wnDt)
		val cEe = ex * (1.0 + wnDt)
		val cEv = ex * dtS
		val cVe = ex * (-SVF4_WN2 * dtS)
		val cVv = ex * (1.0 - wnDt)

		for (c in 0 until NUM_SVF_CH) {
			val xn = svfXNow[c]
			val u1 = 0.5 * (svfXPrev[c] + xn)
			svfXPrev[c] = xn

			val y1Prev = svfY1[c]
			val v1Prev = svfV1[c]
			val e1 = y1Prev - u1
			val y1New = u1 + cEe * e1 + cEv * v1Prev
			val v1New = cVe * e1 + cVv * v1Prev
			svfY1[c] = y1New
			svfV1[c] = v1New

			val u2 = 0.5 * (y1Prev + y1New)
			val e2 = svfY2[c] - u2
			val v2Prev = svfV2[c]
			val y2New = u2 + cEe * e2 + cEv * v2Prev
			val v2New = cVe * e2 + cVv * v2Prev
			svfY2[c] = y2New
			svfV2[c] = v2New

			svfOut[c] = y2New
			svfD2[c] = SVF4_WN2 * (y1New - y2New) - 2.0 * SVF4_WN * v2New
		}
	}

	private fun computeJointCenterRAcc() {
		// svfOut[0..2] = p_c7 filtered, svfD2[0..2] = a_c7
		// svfOut[3..29] = a_f[0..8], svfD2[30..110] = k_f[0..8]
		for (ei in 0 until 9) {
			val p = ACC_EDGE_P[ei]
			val c = ACC_EDGE_C[ei]
			val topActive = when (ei) {
				0, 1 -> hasSeparateWaist
				6 -> hasLeftArm
				7 -> hasRightArm
				else -> true
			}
			val ok = topActive && curFresh[p] && curFresh[c]
			accEdgeActive[ei] = topActive
			if (!ok) {
				accEdgeRes[ei] = 0.0
				continue
			}
			val uOff = ei * 6
			val apOff = 3 + p * 3
			val acOff = 3 + c * 3
			val kpOff = 30 + p * 9
			val kcOff = 30 + c * 9
			var resSq = 0.0
			for (row in 0 until 3) {
				val kpR = kpOff + row * 3
				val kcR = kcOff + row * 3
				val ajP = svfOut[apOff + row] +
					svfD2[kpR] *
					uEdge[uOff] +
					svfD2[kpR + 1] *
					uEdge[uOff + 1] +
					svfD2[kpR + 2] *
					uEdge[uOff + 2]
				val ajC = svfOut[acOff + row] +
					svfD2[kcR] *
					uEdge[uOff + 3] +
					svfD2[kcR + 1] *
					uEdge[uOff + 4] +
					svfD2[kcR + 2] *
					uEdge[uOff + 5]
				val diff = ajC - ajP
				resSq += diff * diff
			}
			accEdgeRes[ei] = sqrt(resSq) / ACC_SCALE[ei]
		}

		// Edge 9: CHEST -> C7
		accEdgeActive[9] = true
		if (curFresh[2] && curHmdFresh) {
			val a2Off = 3 + 2 * 3
			val k2Off = 30 + 2 * 9
			var resSq = 0.0
			for (row in 0 until 3) {
				val kR = k2Off + row * 3
				val ajTop = svfOut[a2Off + row] +
					svfD2[kR] *
					uChTop[0] +
					svfD2[kR + 1] *
					uChTop[1] +
					svfD2[kR + 2] *
					uChTop[2]
				val diff = ajTop - svfD2[row]
				resSq += diff * diff
			}
			accEdgeRes[9] = sqrt(resSq)
		} else {
			accEdgeRes[9] = 0.0
		}

		solveStarNodeAccFault()
	}

	private fun solveStarNodeAccFault() {
		var anyPos = false
		for (ei in 0 until NUM_ACC_EDGES) {
			if (accEdgeActive[ei] && accEdgeRes[ei] > 1e-12) {
				anyPos = true
				break
			}
		}
		if (!anyPos) {
			curRAcc.fill(0.0)
			return
		}

		irlsS.fill(0.0)
		val eps = 0.08
		val regLam = 0.35

		for (iter in 0 until 12) {
			System.arraycopy(irlsS, 0, irlsSPrev, 0, NUM_NODES)
			for (k in 0 until NUM_NODES) irlsRhs[k] = -regLam
			irlsBtWB.fill(0.0)
			for (k in 0 until NUM_NODES) irlsBtWB[k * NUM_NODES + k] = 0.15

			for (ei in 0 until NUM_ACC_EDGES) {
				if (!accEdgeActive[ei]) continue
				val p = ACC_EDGE_P[ei]
				val c = ACC_EDGE_C[ei]
				val pred = irlsS[p] + (if (c >= 0) irlsS[c] else 0.0)
				val r = accEdgeRes[ei]
				val w = 1.0 / max(abs(r - pred), eps)
				irlsBtWB[p * NUM_NODES + p] += w
				irlsRhs[p] += w * r
				if (c >= 0) {
					irlsBtWB[c * NUM_NODES + c] += w
					irlsBtWB[p * NUM_NODES + c] += w
					irlsBtWB[c * NUM_NODES + p] += w
					irlsRhs[c] += w * r
				}
			}

			IkMath.solveSpdCholeskyInPlace(NUM_NODES, irlsBtWB, irlsRhs, irlsS, irlsL, regEps = 1e-12)
			var changed = false
			for (k in 0 until NUM_NODES) {
				val clamped = max(0.0, irlsS[k])
				irlsS[k] = clamped
				if (abs(clamped - irlsSPrev[k]) > 1e-12) changed = true
			}
			if (!changed) break
		}

		for (k in 0 until NUM_NODES) curRAcc[k] = irlsS[k]
		if (!hasSeparateWaist) curRAcc[1] = 0.0
		if (!hasLeftArm) curRAcc[7] = 0.0
		if (!hasRightArm) curRAcc[8] = 0.0
	}

	private fun stepLpf2AndVel(dtS: Double) {
		val ex = exp(-LPF2_SIG * dtS)
		val cd = cos(LPF2_WD * dtS)
		val sd = sin(LPF2_WD * dtS)
		val cEe = ex * (cd + (LPF2_SIG / LPF2_WD) * sd)
		val cEv = ex * (sd / LPF2_WD)
		val cVe = ex * ((-LPF2_SIG * LPF2_SIG / LPF2_WD - LPF2_WD) * sd)
		val cVv = ex * (cd - (LPF2_SIG / LPF2_WD) * sd)

		for (c in 0 until NUM_LPF_CH) {
			val xn = lpfXNow[c]
			val uk = 0.5 * (lpfXPrev[c] + xn)
			lpfXPrev[c] = xn
			val e0 = lpfY[c] - uk
			val vOld = lpfV[c]
			val en = cEe * e0 + cEv * vOld
			lpfV[c] = cVe * e0 + cVv * vOld
			lpfY[c] = uk + en
		}
	}

	private fun stepB2VqfHmd(dtS: Double) {
		// lpfV[0..2] is current v_hmd; prevVhmd[0..2] is previous v_hmd
		val halfDt = 0.5 * dtS
		for (axis in 0 until 2) {
			val c = if (axis == 0) 0 else 2
			val vp = prevVhmd[c]
			val vc = lpfV[c]
			val vm = 0.5 * (vp + vc)
			val y = vqfHmdY[axis]
			val z = vqfHmdZ[axis]
			val ky1 = z
			val kz1 = VQF_W02 * (vp - y) - VQF_DAMP * z
			val yM = y + halfDt * ky1
			val zM = z + halfDt * kz1
			val ky2 = zM
			val kz2 = VQF_W02 * (vm - yM) - VQF_DAMP * zM
			vqfHmdY[axis] = y + dtS * ky2
			vqfHmdZ[axis] = z + dtS * kz2
		}
	}

	private fun stepB2VqfMulti(dtS: Double) {
		val halfDt = 0.5 * dtS
		for (k in 0 until NUM_NODES) {
			val vOff = k * 3
			val sOff = k * 2
			for (axis in 0 until 2) {
				val comp = if (axis == 0) 0 else 2
				val vp = prevVAnchor[vOff + comp]
				val vc = vAnchor[vOff + comp]
				val vm = 0.5 * (vp + vc)
				val y = vqfNodeY[sOff + axis]
				val z = vqfNodeZ[sOff + axis]
				val ky1 = z
				val kz1 = VQF_W02 * (vp - y) - VQF_DAMP * z
				val yM = y + halfDt * ky1
				val zM = z + halfDt * kz1
				val ky2 = zM
				val kz2 = VQF_W02 * (vm - yM) - VQF_DAMP * zM
				vqfNodeY[sOff + axis] = y + dtS * ky2
				vqfNodeZ[sOff + axis] = z + dtS * kz2
			}
		}
	}

	private fun stepLeakyVelStream(
		dtS: Double,
		tauLeak: Double,
		nStreams: Int,
		aCur: DoubleArray,
		aPrev: DoubleArray,
		vAnchorCur: DoubleArray,
		vAnchorPrev: DoubleArray,
		broadcastAnchor: Boolean,
		vState: DoubleArray,
		pState: DoubleArray,
		vPrevOut: DoubleArray?,
	) {
		val negRatio = -dtS / tauLeak
		val alpha = exp(negRatio)
		val gain = (-expm1(negRatio)) * tauLeak
		val halfDt = 0.5 * dtS
		for (k in 0 until nStreams) {
			val o = k * 3
			val ao = if (broadcastAnchor) 0 else o
			for (c in 0 until 3) {
				val vOld = vState[o + c]
				if (vPrevOut != null) vPrevOut[o + c] = vOld
				val vtMid = 0.5 * (vAnchorPrev[ao + c] + vAnchorCur[ao + c])
				val aMid = 0.5 * (aPrev[o + c] + aCur[o + c])
				val vNew = vtMid + alpha * (vOld - vtMid) + aMid * gain
				vState[o + c] = vNew
				pState[o + c] += halfDt * (vOld + vNew)
			}
		}
	}

	private fun stepShinHipAnchoredVelocity(dtS: Double) {
		val negRatio = -dtS / LEAKY_TAU
		val alpha = exp(negRatio)
		val gain = (-expm1(negRatio)) * LEAKY_TAU
		for (leg in 0 until 2) {
			val shNode = 5 + leg
			val thNode = 3 + leg
			val aOff = shNode * 3
			val ancOff = thNode * 3
			val sOff = leg * 3
			for (c in 0 until 3) {
				val vOld = vSphSh[sOff + c]
				val vtMid = 0.5 * (prevVAnchor[ancOff + c] + vAnchor[ancOff + c])
				val aMid = 0.5 * (prevACorr[aOff + c] + aCorr[aOff + c])
				vSphSh[sOff + c] = vtMid + alpha * (vOld - vtMid) + aMid * gain
			}
		}
	}

	private fun computeVAnchorDag(dtS: Double) {
		val decUp = exp(-dtS / TAU_UPSTREAM_HOLD)

		// Strictly proximal/upstream hold weights (exact 0.000000 self-feedback!)
		val wChUp = stepUpstreamWeight(0, sphEdgeDH[9], accEdgeRes[9], decUp)
		val wWaUp = if (hasSeparateWaist) {
			stepUpstreamWeight(1, min(sphEdgeDH[1], sphEdgeDH[10]), accEdgeRes[1], decUp)
		} else {
			1.0
		}
		val wHpUp = if (hasSeparateWaist) {
			stepUpstreamWeight(2, min(sphEdgeDH[0], sphEdgeDH[8]), min(accEdgeRes[0], accEdgeRes[8]), decUp)
		} else {
			stepUpstreamWeight(2, sphEdgeDH[8], accEdgeRes[8], decUp)
		}
		val wLthUp = stepUpstreamWeight(3, sphEdgeDH[2], accEdgeRes[2], decUp)
		val wRthUp = stepUpstreamWeight(4, sphEdgeDH[3], accEdgeRes[3], decUp)

		val wcHp = wHpUp * (if (hasSeparateWaist) wWaUp else 1.0) * wChUp
		val wcLth = wLthUp * wcHp
		val wcRth = wRthUp * wcHp

		// lpfV offsets: 0..2 = ph vel; 3..29 = 9 raw joints [L5(0), T12(1), C7(2), LHip(3), RHip(4), LK(5), RK(6), LSh(7), RSh(8)]
		val rL5 = 3
		val rT12 = 6
		val rC7 = 9
		val rLHip = 12
		val rRHip = 15
		val rLK = 18
		val rRK = 21
		val rLSh = 24
		val rRSh = 27

		for (c in 0 until 3) {
			val vc7 = lpfV[rC7 + c]
			val vt12 = wChUp * lpfV[rT12 + c] + (1.0 - wChUp) * vc7
			val vl5 = if (hasSeparateWaist) (wWaUp * lpfV[rL5 + c] + (1.0 - wWaUp) * vt12) else vt12
			val vlhip = wcHp * lpfV[rLHip + c] + (1.0 - wcHp) * vl5
			val vrhip = wcHp * lpfV[rRHip + c] + (1.0 - wcHp) * vl5
			val vlk = wcLth * lpfV[rLK + c] + (1.0 - wcLth) * vlhip
			val vrk = wcRth * lpfV[rRK + c] + (1.0 - wcRth) * vrhip
			val vlsh = wChUp * lpfV[rLSh + c] + (1.0 - wChUp) * vc7
			val vrsh = wChUp * lpfV[rRSh + c] + (1.0 - wChUp) * vc7

			vAnchor[0 * 3 + c] = vl5
			vAnchor[1 * 3 + c] = vt12
			vAnchor[2 * 3 + c] = vc7
			vAnchor[3 * 3 + c] = vlhip
			vAnchor[4 * 3 + c] = vrhip
			vAnchor[5 * 3 + c] = vlk
			vAnchor[6 * 3 + c] = vrk
			vAnchor[7 * 3 + c] = vlsh
			vAnchor[8 * 3 + c] = vrsh
		}
	}

	private fun stepUpstreamWeight(slot: Int, dE: Double, aE: Double, dec: Double): Double {
		val zd = max(0.0, dE - D_0) / D_S
		val za = max(0.0, aE - A_0) / A_S
		val sInst = zd * zd + za * za
		val held = max(sInst, upstreamHoldS[slot] * dec)
		upstreamHoldS[slot] = held
		val sEff = max(sInst, 0.90 * held)
		val inv = 1.0 / (1.0 + sEff / PHI)
		return (inv * inv).coerceIn(0.01, 1.0)
	}

	private fun pushRingSample() {
		val slot = ringWrite
		ringT[slot] = clockS
		ringEpoch[slot] = epochId
		ringFreshMask[slot] = curFreshMask
		System.arraycopy(curPc7, 0, ringPc7, slot * 3, 3)
		System.arraycopy(curPfk, 0, ringPfk, slot * NUM_NODES * 3, NUM_NODES * 3)
		System.arraycopy(pFreeH, 0, ringPfreeH, slot * NUM_NODES * 3, NUM_NODES * 3)
		System.arraycopy(pFree, 0, ringPfree, slot * NUM_NODES * 3, NUM_NODES * 3)
		System.arraycopy(pSph, 0, ringPsph, slot * NUM_NODES * 3, NUM_NODES * 3)

		ringWrite = (ringWrite + 1) % RING_CAP
		if (ringCount < RING_CAP) ringCount++
		lastRingPushClockS = clockS
	}

	private fun logicalToPhys(logicalIdx: Int): Int {
		val head = if (ringCount < RING_CAP) 0 else ringWrite
		return (head + logicalIdx) % RING_CAP
	}

	/** Binary search equivalent of numpy searchsorted(t, tNow - lagS, side='left') returning physical ring index, or -1 if empty. */
	private fun findLagIndex(lagS: Double): Int {
		if (ringCount == 0) return -1
		val targetT = clockS - lagS
		var lo = 0
		var hi = ringCount - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			val pMid = logicalToPhys(mid)
			if (ringT[pMid] < targetT) {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		return logicalToPhys(lo)
	}

	private fun findSameEpochLagOrEarliest(phys75: Int): Int {
		if (ringCount == 0) return -1
		if (phys75 >= 0 && ringEpoch[phys75] == epochId) return phys75
		var lo = 0
		var hi = ringCount - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (ringEpoch[logicalToPhys(mid)] < epochId) {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		val p = logicalToPhys(lo)
		return if (ringEpoch[p] == epochId) p else -1
	}

	private fun checkD2Validity(p1: Int, p2: Int): Boolean {
		if (p1 < 0 || p2 < 0) return false
		if (ringEpoch[p1] != epochId || ringEpoch[p2] != epochId) return false
		val dt1 = clockS - ringT[p1]
		val dt2 = ringT[p1] - ringT[p2]
		return dt1 >= 0.20 && dt2 >= 0.20 && dt1 <= 0.65 && dt2 <= 0.65
	}

	private fun evalD2SphereEdges(
		p1: Int,
		p2: Int,
		usePass1FreeH: Boolean,
		outEdges: DoubleArray,
	) {
		val dt1 = max(clockS - ringT[p1], 1e-4)
		val dt2 = max(ringT[p1] - ringT[p2], 1e-4)
		val invDt1 = 1.0 / dt1
		val invDt2 = 1.0 / dt2
		val sc = (2.0 * H2_WINDOW) / max(dt1 + dt2, 1e-4)

		val sphArr = if (usePass1FreeH) ringPfreeH else ringPfree
		val sphCurUse = if (usePass1FreeH) pFreeH else pFree

		val p1ArrOff = p1 * NUM_NODES * 3
		val p2ArrOff = p2 * NUM_NODES * 3
		val p1C7Off = p1 * 3
		val p2C7Off = p2 * 3

		val maskBoth = curFreshMask and ringFreshMask[p1] and ringFreshMask[p2]

		for (ei in 0 until NUM_SPH_EDGES) {
			val p = SPH_EDGE_P[ei]
			val c = SPH_EDGE_C[ei]
			val edgeTopologyActive = when (ei) {
				0, 1, 10 -> hasSeparateWaist
				6 -> hasLeftArm
				7 -> hasRightArm
				else -> true
			}
			sphEdgeActive[ei] = edgeTopologyActive
			val pi = if (p < 0) 9 else p
			val freshOk = edgeTopologyActive &&
				((maskBoth ushr c) and 1 != 0) &&
				((maskBoth ushr pi) and 1 != 0)
			if (!freshOk) {
				outEdges[ei] = 0.0
				continue
			}

			val cOff = c * 3
			var errSq = 0.0
			for (comp in 0 until 3) {
				val sCurC = sphCurUse[cOff + comp]
				val s1C = sphArr[p1ArrOff + cOff + comp]
				val s2C = sphArr[p2ArrOff + cOff + comp]
				val d2sC = sc * ((sCurC - s1C) * invDt1 - (s1C - s2C) * invDt2)

				val fCurC = curPfk[cOff + comp]
				val f1C = ringPfk[p1ArrOff + cOff + comp]
				val f2C = ringPfk[p2ArrOff + cOff + comp]
				val d2fC = sc * ((fCurC - f1C) * invDt1 - (f1C - f2C) * invDt2)

				val d2sP: Double
				val d2fP: Double
				if (p < 0) {
					val pCur = curPc7[comp]
					val p1V = ringPc7[p1C7Off + comp]
					val p2V = ringPc7[p2C7Off + comp]
					val d = sc * ((pCur - p1V) * invDt1 - (p1V - p2V) * invDt2)
					d2sP = d
					d2fP = d
				} else {
					val pOff = p * 3
					val sCurP = sphCurUse[pOff + comp]
					val s1P = sphArr[p1ArrOff + pOff + comp]
					val s2P = sphArr[p2ArrOff + pOff + comp]
					d2sP = sc * ((sCurP - s1P) * invDt1 - (s1P - s2P) * invDt2)

					val fCurP = curPfk[pOff + comp]
					val f1P = ringPfk[p1ArrOff + pOff + comp]
					val f2P = ringPfk[p2ArrOff + pOff + comp]
					d2fP = sc * ((fCurP - f1P) * invDt1 - (f1P - f2P) * invDt2)
				}

				val diff = (d2sC - d2sP) - (d2fC - d2fP)
				errSq += diff * diff
			}
			outEdges[ei] = sqrt(errSq)
		}
	}

	private fun solveNodeSphereDisagreement() {
		var anyPos = false
		for (ei in 0 until NUM_SPH_EDGES) {
			if (sphEdgeActive[ei] && sphEdgeD[ei] > 1e-12) {
				anyPos = true
				break
			}
		}
		if (!anyPos) {
			curDNode.fill(0.0)
			return
		}

		irlsS.fill(0.0)
		val eps = 0.015
		val regLam = 0.012

		for (iter in 0 until 8) {
			System.arraycopy(irlsS, 0, irlsSPrev, 0, NUM_NODES)
			for (k in 0 until NUM_NODES) irlsRhs[k] = -regLam
			irlsBtWB.fill(0.0)
			for (k in 0 until NUM_NODES) irlsBtWB[k * NUM_NODES + k] = 0.05

			for (ei in 0 until NUM_SPH_EDGES) {
				if (!sphEdgeActive[ei]) continue
				val p = SPH_EDGE_P[ei]
				val mRaw = SPH_EDGE_M[ei]
				val m = if (mRaw == 1 && !hasSeparateWaist) -1 else mRaw
				val c = SPH_EDGE_C[ei]
				// Weight adjustment in 6T: boost direct HIP->CHEST (edge 8) to 1.0 when waist absent
				val ew = if (!hasSeparateWaist && ei == 8) 1.0 else SPH_EDGE_W[ei]
				val pred = ew * ((if (p >= 0) irlsS[p] else 0.0) + (if (m >= 0) irlsS[m] else 0.0) + irlsS[c])
				val rw = ew * sphEdgeD[ei]
				val w = 1.0 / max(abs(rw - pred), eps)
				val wEw = w * ew
				val wEw2 = wEw * ew

				irlsBtWB[c * NUM_NODES + c] += wEw2
				irlsRhs[c] += wEw * rw
				if (p >= 0) {
					irlsBtWB[p * NUM_NODES + p] += wEw2
					irlsBtWB[p * NUM_NODES + c] += wEw2
					irlsBtWB[c * NUM_NODES + p] += wEw2
					irlsRhs[p] += wEw * rw
				}
				if (m >= 0) {
					irlsBtWB[m * NUM_NODES + m] += wEw2
					irlsBtWB[m * NUM_NODES + c] += wEw2
					irlsBtWB[c * NUM_NODES + m] += wEw2
					irlsRhs[m] += wEw * rw
					if (p >= 0) {
						irlsBtWB[p * NUM_NODES + m] += wEw2
						irlsBtWB[m * NUM_NODES + p] += wEw2
					}
				}
			}

			IkMath.solveSpdCholeskyInPlace(NUM_NODES, irlsBtWB, irlsRhs, irlsS, irlsL, regEps = 1e-12)
			var changed = false
			for (k in 0 until NUM_NODES) {
				val clamped = max(0.0, irlsS[k])
				irlsS[k] = clamped
				if (abs(clamped - irlsSPrev[k]) > 1e-12) changed = true
			}
			if (!changed) break
		}

		for (k in 0 until NUM_NODES) curDNode[k] = irlsS[k]
		if (!hasSeparateWaist) curDNode[1] = 0.0
		if (!hasLeftArm) curDNode[7] = 0.0
		if (!hasRightArm) curDNode[8] = 0.0
	}

	private fun computeGeometryAndConeStrain() {
		// Spine up-vectors: u_hd = rh[:, 1], u_ch = R[2][:, 1], u_wa = R[1][:, 1], u_hp = R[0][:, 1]
		val hdX = curRh[1]
		val hdY = curRh[4]
		val hdZ = curRh[7]
		val chX = curRmeas[2 * 9 + 1]
		val chY = curRmeas[2 * 9 + 4]
		val chZ = curRmeas[2 * 9 + 7]
		val waX = curRmeas[1 * 9 + 1]
		val waY = curRmeas[1 * 9 + 4]
		val waZ = curRmeas[1 * 9 + 7]
		val hpX = curRmeas[0 * 9 + 1]
		val hpY = curRmeas[0 * 9 + 4]
		val hpZ = curRmeas[0 * 9 + 7]

		val thCerv = angVecDeg(hdX, hdY, hdZ, chX, chY, chZ)
		curThThor = angVecDeg(chX, chY, chZ, waX, waY, waZ)

		val sCw = max(ucLen + chLen + 0.5 * waLen + neckLen, 1e-4)
		val aCh = (neckLen + ucLen) / sCw
		var px = (1.0 - aCh) * hdX + aCh * waX
		var py = (1.0 - aCh) * hdY + aCh * waY
		var pz = (1.0 - aCh) * hdZ + aCh * waZ
		var pn = sqrt(px * px + py * py + pz * pz)
		if (pn > 1e-12) {
			curResCh = angVecDeg(chX, chY, chZ, px / pn, py / pn, pz / pn)
		} else {
			curResCh = 0.0
		}

		val sWh = max(chLen + waLen + 0.5 * hiLen, 1e-4)
		val aWa = (chLen + 0.5 * waLen) / sWh
		px = (1.0 - aWa) * chX + aWa * hpX
		py = (1.0 - aWa) * chY + aWa * hpY
		pz = (1.0 - aWa) * chZ + aWa * hpZ
		pn = sqrt(px * px + py * py + pz * pz)
		if (pn > 1e-12) {
			curResWa = angVecDeg(waX, waY, waZ, px / pn, py / pn, pz / pn)
		} else {
			curResWa = 0.0
		}

		val lthX = curRmeas[3 * 9 + 1]
		val lthY = curRmeas[3 * 9 + 4]
		val lthZ = curRmeas[3 * 9 + 7]
		val rthX = curRmeas[4 * 9 + 1]
		val rthY = curRmeas[4 * 9 + 4]
		val rthZ = curRmeas[4 * 9 + 7]
		val lshX = curRmeas[5 * 9 + 1]
		val lshY = curRmeas[5 * 9 + 4]
		val lshZ = curRmeas[5 * 9 + 7]
		val rshX = curRmeas[6 * 9 + 1]
		val rshY = curRmeas[6 * 9 + 4]
		val rshZ = curRmeas[6 * 9 + 7]

		val v01 = if (hasSeparateWaist) max(0.0, angVecDeg(hpX, hpY, hpZ, waX, waY, waZ) - CONE_01) else 0.0
		val v12 = if (hasSeparateWaist) max(0.0, curThThor - CONE_12) else 0.0
		val v02 = max(0.0, angVecDeg(hpX, hpY, hpZ, chX, chY, chZ) - CONE_02)
		val v03 = max(0.0, angVecDeg(hpX, hpY, hpZ, lthX, lthY, lthZ) - CONE_03)
		val v04 = max(0.0, angVecDeg(hpX, hpY, hpZ, rthX, rthY, rthZ) - CONE_04)
		val v35 = max(0.0, angVecDeg(lthX, lthY, lthZ, lshX, lshY, lshZ) - CONE_35)
		val v46 = max(0.0, angVecDeg(rthX, rthY, rthZ, rshX, rshY, rshZ) - CONE_46)

		val vChHmd = max(0.0, thCerv - 85.0)
		coneNode[0] = if (hasSeparateWaist) max(min(v01, v02), min(v03, v04)) else min(v03, v04)
		coneNode[1] = if (hasSeparateWaist) min(v01, v12) else 0.0
		coneNode[2] = if (hasSeparateWaist) min(min(v12, v02), vChHmd) else min(v02, vChHmd)
		coneNode[3] = max(min(v03, v35), 0.5 * v03)
		coneNode[4] = max(min(v04, v46), 0.5 * v04)
		coneNode[5] = 0.75 * v35
		coneNode[6] = 0.75 * v46
		coneNode[7] = 0.0
		coneNode[8] = 0.0
	}

	private fun computeInstantaneousScoresAndWeights(dtS: Double) {
		for (k in 0 until NUM_NODES) {
			zD[k] = max(0.0, curDNode[k] - D_0) / D_S
			zA[k] = max(0.0, curRAcc[k] - A_0) / A_S
			zCone[k] = max(0.0, coneNode[k] - CONE_0) / CONE_S
			zSp[k] = 0.0
		}

		if (hasSeparateWaist) {
			val thorEx = max(0.0, curThThor - THOR_0) / THOR_S
			val thorHard = max(0.0, curThThor - THOR_HARD) / THOR_S
			val dynTorso = min(max(zD[2] + zA[2], zD[1] + zA[1]), 1.0)
			val thorEff = thorHard + dynTorso * max(0.0, thorEx - thorHard)
			val rcW = (curResCh / max(curResCh + curResWa, 1e-3)).coerceIn(0.0, 1.0)
			zSp[2] = thorEff * rcW * 0.65
			zSp[1] = thorEff * (1.0 - rcW) * 0.65
		} else {
			// In 6T without separate WAIST IMU, total HIP->CHEST torso ROM is 87 deg
			val thorEx6 = max(0.0, curThThor - 65.0) / THOR_S
			val thorHard6 = max(0.0, curThThor - CONE_02) / THOR_S
			val dynTorso = min(zD[2] + zA[2], 1.0)
			zSp[2] = (thorHard6 + dynTorso * max(0.0, thorEx6 - thorHard6)) * 0.65
			zSp[1] = 0.0
		}

		val alphaUp = 1.0 - exp(-dtS / TAU_UP)
		for (k in 0 until NUM_NODES) {
			val activeSlot = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			val si = if (activeSlot) {
				zD[k] * zD[k] + zA[k] * zA[k] + zCone[k] * zCone[k] + zSp[k] * zSp[k]
			} else {
				0.0
			}
			sInst[k] = si
			val inv = 1.0 / (1.0 + si / PHI)
			val wRaw = (inv * inv).coerceIn(0.01, 1.0)
			val prevW = wInst[k]
			wInst[k] = if (wRaw < prevW) wRaw else (prevW + alphaUp * (wRaw - prevW)).coerceIn(0.01, 1.0)
		}
	}

	private fun computeHoldWeights(dtS: Double) {
		val aMot = 1.0 - exp(-dtS / 0.22)
		val aPose = 1.0 - exp(-dtS / 0.35)
		val alphaUp = 1.0 - exp(-dtS / TAU_UP)

		for (k in 0 until NUM_NODES) {
			val activeSlot = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			if (!activeSlot) {
				mShock[k] = 0.0
				sEff[k] = 0.0
				curW[k] = 1.0
				continue
			}

			val dr = curDNode[k] / D_0
			val transClean = ((pSphDispNorm[k] - 0.08) / 0.14).coerceIn(0.0, 1.0) * exp(-(dr * dr))
			val drRot = curDNode[k] / (0.75 * D_0)
			val arRot = curRAcc[k] / (0.85 * A_0)
			val rotClean = ((omegaEma[k] - 18.0) / 30.0).coerceIn(0.0, 1.0) * exp(-(drRot * drRot)) * exp(-(arRot * arRot))
			val motRaw = max(transClean, rotClean)
			motAgreeEma[k] += aMot * (motRaw - motAgreeEma[k])

			val sNoD2 = zA[k] * zA[k] + zCone[k] * zCone[k] + zSp[k] * zSp[k]
			val angR = angBodyDeg[k] / 11.0
			val snR = sNoD2 / 0.35
			val dnR = curDNode[k] / (1.2 * D_0)
			val poseRaw = exp(-(angR * angR)) * exp(-(snR * snR)) * exp(-(dnR * dnR))
			poseAgreeEma[k] += aPose * (poseRaw - poseAgreeEma[k])

			val clearRate = max(motAgreeEma[k], poseAgreeEma[k]).coerceIn(0.0, 1.0)
			val invTau = (1.0 / TAU_MEM_C) + (clearRate * clearRate) / 0.08
			val dec = exp(-dtS * invTau)
			val memIn = min(sInst[k], S_MEM_CAP)
			val ms = max(memIn, mShock[k] * dec)
			mShock[k] = ms

			val se = max(sInst[k], 0.90 * ms)
			sEff[k] = se
			val inv = 1.0 / (1.0 + se / PHI)
			val wRaw = (inv * inv).coerceIn(0.01, 1.0)
			val prevW = curW[k]
			curW[k] = if (wRaw < prevW) wRaw else (prevW + alphaUp * (wRaw - prevW)).coerceIn(0.01, 1.0)
		}
	}

	private fun updateLandedSphere(
		dtS: Double,
		wArr: DoubleArray,
		vCur: DoubleArray,
		vPrev: DoubleArray,
		pOut: DoubleArray,
	) {
		val w2 = wArr[2]
		val w1 = wArr[1] * w2
		val w0 = wArr[0] * (if (hasSeparateWaist) w1 else w2)
		wChain[2] = w2
		wChain[1] = if (hasSeparateWaist) w1 else w0
		wChain[0] = w0
		wChain[3] = wArr[3] * w0
		wChain[4] = wArr[4] * w0
		wChain[5] = wArr[5] * wChain[3]
		wChain[6] = wArr[6] * wChain[4]
		wChain[7] = wArr[7] * w2
		wChain[8] = wArr[8] * w2

		val halfDt = 0.5 * dtS
		for (k in 0 until NUM_NODES) {
			val wc = wChain[k]
			val alpha = 1.0 - exp(-dtS * (wc * wc * wc) / TAU_POS)
			val o = k * 3
			for (c in 0 until 3) {
				val pPred = pOut[o + c] + halfDt * (vPrev[o + c] + vCur[o + c])
				pOut[o + c] = pPred + alpha * (curPfk[o + c] - pPred)
			}
		}
	}

	private fun solveRBody(
		pLand: DoubleArray,
		wArr: DoubleArray,
		rOut: DoubleArray,
	) {
		System.arraycopy(curRmeas, 0, rOut, 0, NUM_NODES * 9)

		val wHp = wArr[0]
		val wWa = if (hasSeparateWaist) wArr[1] else wHp
		val wCh = wArr[2]

		val hdX = curRh[1]
		val hdY = curRh[4]
		val hdZ = curRh[7]
		val hpX = curRmeas[1]
		val hpY = curRmeas[4]
		val hpZ = curRmeas[7]
		val waX = curRmeas[9 + 1]
		val waY = curRmeas[9 + 4]
		val waZ = curRmeas[9 + 7]

		// --- Torso CHEST (2) ---
		val denomChLow = wWa + wHp
		val alphaChLow = if (!hasSeparateWaist) {
			0.0
		} else if (denomChLow > 0.05) {
			wWa / max(denomChLow, 1e-4)
		} else {
			0.5
		}
		slerpMat3(curRmeas, 0, curRmeas, 9, alphaChLow, rTmp9, 0) // R_ch_yaw_ref in rTmp9

		var uxLow = (1.0 - alphaChLow) * hpX + alphaChLow * waX
		var uyLow = (1.0 - alphaChLow) * hpY + alphaChLow * waY
		var uzLow = (1.0 - alphaChLow) * hpZ + alphaChLow * waZ
		val uLowN = max(sqrt(uxLow * uxLow + uyLow * uyLow + uzLow * uzLow), 1e-12)
		uxLow /= uLowN
		uyLow /= uLowN
		uzLow /= uLowN

		val alphaCh = (neckLen + ucLen) / max(neckLen + ucLen + chLen + 0.5 * waLen, 1e-4)
		val wLowClean = max(wWa, wHp).coerceIn(0.0, 1.0)
		var wHdEff = (1.0 - alphaCh * (1.0 + 0.45 * wLowClean)).coerceIn(0.22, 1.0 - alphaCh)
		val xSt = ((uyLow - 0.35) / 0.30).coerceIn(0.0, 1.0)
		val standTorso = xSt * xSt * (3.0 - 2.0 * xSt)
		wHdEff *= standTorso

		var uChBx = wHdEff * hdX + (1.0 - wHdEff) * uxLow
		var uChBy = wHdEff * hdY + (1.0 - wHdEff) * uyLow
		var uChBz = wHdEff * hdZ + (1.0 - wHdEff) * uzLow
		val uChBN = max(sqrt(uChBx * uChBx + uChBy * uChBy + uChBz * uChBz), 1e-12)
		uChBx /= uChBN
		uChBy /= uChBN
		uChBz /= uChBN
		vecFromToMul(rTmp9[1], rTmp9[4], rTmp9[7], uChBx, uChBy, uChBz, rTmp9, 0, rOut, 2 * 9)

		// --- Torso WAIST (1) ---
		if (hasSeparateWaist) {
			val denomWa = wCh + wHp
			val alphaWa = if (denomWa > 0.05) wHp / max(denomWa, 1e-4) else 0.5
			slerpMat3(curRmeas, 2 * 9, curRmeas, 0, alphaWa, rOut, 1 * 9)
		}

		// --- Torso HIP (0) ---
		if (hasSeparateWaist) {
			val denomHp = wWa + wCh
			val alphaHp = if (denomHp > 0.05) wCh / max(denomHp, 1e-4) else 0.5
			slerpMat3(curRmeas, 1 * 9, curRmeas, 2 * 9, alphaHp, rOut, 0)
		} else {
			System.arraycopy(curRmeas, 2 * 9, rOut, 0, 9)
		}

		// Tentative blended torso matrices R_est_0 (in rTmp9/0 -> re-use 3 local mats cleanly)
		// Store R_est_0, R_est_1, R_est_2 using rTmp2_9? Let's keep dedicated scratch slots?
		// Reuse rOut slots for R_est_0..2 temporarily? NO, callers inspect rBody! Use 3 tiny local arrays or class scratch.
		slerpMat3(rOut, 0, curRmeas, 0, wHp, rEst, 0)
		slerpMat3(rOut, 2 * 9, curRmeas, 2 * 9, wCh, rEst, 2 * 9)
		if (hasSeparateWaist) {
			slerpMat3(rOut, 9, curRmeas, 9, wWa, rEst, 9)
		} else {
			System.arraycopy(rEst, 0, rEst, 9, 9)
		}

		val c7x = curPc7[0]
		val c7y = curPc7[1]
		val c7z = curPc7[2]
		val lTotCh = ucLen + chLen
		val rEst2 = 2 * 9
		val waiHx = c7x - lTotCh * rEst[rEst2 + 1]
		val waiHy = c7y - lTotCh * rEst[rEst2 + 4]
		val waiHz = c7z - lTotCh * rEst[rEst2 + 7]

		val rEst1 = 9
		val hipHx = waiHx - waLen * rEst[rEst1 + 1]
		val hipHy = waiHy - waLen * rEst[rEst1 + 4]
		val hipHz = waiHz - waLen * rEst[rEst1 + 7]

		val hpTx = hipHx - hiLen * rEst[1]
		val hpTy = hipHy - hiLen * rEst[4]
		val hpTz = hipHz - hiLen * rEst[7]

		val hw = 0.5 * hipsWidth
		val lHipX = hpTx - hw * rEst[0]
		val lHipY = hpTy - hw * rEst[3]
		val lHipZ = hpTz - hw * rEst[6]
		val rHipX = hpTx + hw * rEst[0]
		val rHipY = hpTy + hw * rEst[3]
		val rHipZ = hpTz + hw * rEst[6]

		// --- Rigid 2-Bone Leg IK for Left (3, 5) and Right (4, 6) ---
		solveLegTwoBoneIk(3, 5, lHipX, lHipY, lHipZ, pLand, wArr, rOut)
		solveLegTwoBoneIk(4, 6, rHipX, rHipY, rHipZ, pLand, wArr, rOut)

		// --- Arms (7, 8): rigid 1-bone sphere IK from clean shoulder ---
		if (hasLeftArm || hasRightArm) {
			val ws = 0.5 * shWidth
			if (hasLeftArm) {
				val sx = c7x + rEst[rEst2 + 0] * (-ws) + rEst[rEst2 + 1] * (-shDist)
				val sy = c7y + rEst[rEst2 + 3] * (-ws) + rEst[rEst2 + 4] * (-shDist)
				val sz = c7z + rEst[rEst2 + 6] * (-ws) + rEst[rEst2 + 7] * (-shDist)
				solveArmOneBoneIk(7, sx, sy, sz, pLand, rOut)
			}
			if (hasRightArm) {
				val sx = c7x + rEst[rEst2 + 0] * ws + rEst[rEst2 + 1] * (-shDist)
				val sy = c7y + rEst[rEst2 + 3] * ws + rEst[rEst2 + 4] * (-shDist)
				val sz = c7z + rEst[rEst2 + 6] * ws + rEst[rEst2 + 7] * (-shDist)
				solveArmOneBoneIk(8, sx, sy, sz, pLand, rOut)
			}
		}
	}

	private fun solveLegTwoBoneIk(
		thI: Int,
		shI: Int,
		hipJx: Double,
		hipJy: Double,
		hipJz: Double,
		pLand: DoubleArray,
		wArr: DoubleArray,
		rOut: DoubleArray,
	) {
		val wTh = wArr[thI]
		val wSh = wArr[shI]
		val thM = thI * 9
		val shM = shI * 9
		val shOff = shI * 3

		val refOff = if (wSh >= 0.35) shM else 0
		val refArr = if (wSh >= 0.35) curRmeas else rEst
		val vx = -localOffs[shOff]
		val vy = -llLen - localOffs[shOff + 1]
		val vz = -localOffs[shOff + 2]

		val ankX = pLand[shOff] + refArr[refOff] * vx + refArr[refOff + 1] * vy + refArr[refOff + 2] * vz
		val ankY = pLand[shOff + 1] + refArr[refOff + 3] * vx + refArr[refOff + 4] * vy + refArr[refOff + 5] * vz
		val ankZ = pLand[shOff + 2] + refArr[refOff + 6] * vx + refArr[refOff + 7] * vy + refArr[refOff + 8] * vz

		val dx = ankX - hipJx
		val dy = ankY - hipJy
		val dz = ankZ - hipJz
		val dNorm = sqrt(dx * dx + dy * dy + dz * dz)
		val minD = abs(ulLen - llLen) + 0.02
		val maxD = ulLen + llLen - 1e-4
		val dClamped = dNorm.coerceIn(minD, max(minD, maxD))
		val invD = 1.0 / max(dNorm, 1e-12)
		val dhx = dx * invD
		val dhy = dy * invD
		val dhz = dz * invD

		val cosA = ((ulLen * ulLen + dClamped * dClamped - llLen * llLen) / (2.0 * ulLen * dClamped)).coerceIn(-1.0, 1.0)
		val sinA = sqrt(max(0.0, 1.0 - cosA * cosA))

		// Forward hip direction perpendicular to thigh-to-ankle line
		val fhx = -rEst[2]
		val fhy = -rEst[5]
		val fhz = -rEst[8]
		val fDot = fhx * dhx + fhy * dhy + fhz * dhz
		var fhpX = fhx - fDot * dhx
		var fhpY = fhy - fDot * dhy
		var fhpZ = fhz - fDot * dhz
		val fhpN = max(sqrt(fhpX * fhpX + fhpY * fhpY + fhpZ * fhpZ), 1e-12)
		fhpX /= fhpN
		fhpY /= fhpN
		fhpZ /= fhpN

		// Shin knee hint
		val kxSh = ankX + llLen * curRmeas[shM + 1]
		val kySh = ankY + llLen * curRmeas[shM + 4]
		val kzSh = ankZ + llLen * curRmeas[shM + 7]
		val hx = kxSh - hipJx
		val hy = kySh - hipJy
		val hz = kzSh - hipJz
		val hDot = hx * dhx + hy * dhy + hz * dhz
		val hpx = hx - hDot * dhx
		val hpy = hy - hDot * dhy
		val hpz = hz - hDot * dhz
		val hpN = sqrt(hpx * hpx + hpy * hpy + hpz * hpz)

		var fpX = fhpX
		var fpY = fhpY
		var fpZ = fhpZ
		if (wSh > 0.35 && hpN > 0.03) {
			val invHp = 1.0 / hpN
			val sx = hpx * invHp
			val sy = hpy * invHp
			val sz = hpz * invHp
			if (sx * fhpX + sy * fhpY + sz * fhpZ >= -0.2) {
				fpX = sx
				fpY = sy
				fpZ = sz
			}
		}

		val kneeIkX = hipJx + ulLen * (cosA * dhx + sinA * fpX)
		val kneeIkY = hipJy + ulLen * (cosA * dhy + sinA * fpY)
		val kneeIkZ = hipJz + ulLen * (cosA * dhz + sinA * fpZ)

		var uthx = hipJx - kneeIkX
		var uthy = hipJy - kneeIkY
		var uthz = hipJz - kneeIkZ
		val uthN = max(sqrt(uthx * uthx + uthy * uthy + uthz * uthz), 1e-12)
		uthx /= uthN
		uthy /= uthN
		uthz /= uthN

		val yawAlpha = wSh / max(wSh + 0.3, 1e-4)
		slerpMat3Arrays(rEst, 0, curRmeas, shM, yawAlpha, rTmp9, 0)
		vecFromToMul(rTmp9[1], rTmp9[4], rTmp9[7], uthx, uthy, uthz, rTmp9, 0, rOut, thM)

		// Fallback SHIN orientation (when SHIN is compromised, thigh is clean)
		slerpMat3Arrays(rOut, thM, curRmeas, thM, wTh, rTmp2_9, 0)
		val kcX = hipJx - ulLen * rTmp2_9[1]
		val kcY = hipJy - ulLen * rTmp2_9[4]
		val kcZ = hipJz - ulLen * rTmp2_9[7]
		val axk = kcX - ankX
		val ayk = kcY - ankY
		val azk = kcZ - ankZ
		val vn = sqrt(axk * axk + ayk * ayk + azk * azk)
		val ushx: Double
		val ushy: Double
		val ushz: Double
		if (vn < 0.10) {
			ushx = rTmp2_9[1]
			ushy = rTmp2_9[4]
			ushz = rTmp2_9[7]
		} else {
			val invV = 1.0 / vn
			ushx = axk * invV
			ushy = ayk * invV
			ushz = azk * invV
		}
		vecFromToMul(rTmp2_9[1], rTmp2_9[4], rTmp2_9[7], ushx, ushy, ushz, rTmp2_9, 0, rOut, shM)
	}

	private fun solveArmOneBoneIk(
		uaI: Int,
		shJx: Double,
		shJy: Double,
		shJz: Double,
		pLand: DoubleArray,
		rOut: DoubleArray,
	) {
		val rEst2 = 2 * 9
		val o = uaI * 3
		val dx = pLand[o] - shJx
		val dy = pLand[o + 1] - shJy
		val dz = pLand[o + 2] - shJz
		val n = sqrt(dx * dx + dy * dy + dz * dz)
		val ux: Double
		val uy: Double
		val uz: Double
		if (n > 0.04) {
			val invN = -1.0 / n
			ux = dx * invN
			uy = dy * invN
			uz = dz * invN
		} else {
			ux = rEst[rEst2 + 1]
			uy = rEst[rEst2 + 4]
			uz = rEst[rEst2 + 7]
		}
		vecFromToMul(rEst[rEst2 + 1], rEst[rEst2 + 4], rEst[rEst2 + 7], ux, uy, uz, rEst, rEst2, rOut, uaI * 9)
	}

	private fun slerpMat3ToEst(k: Int, w: Double) {
		val mOff = k * 9
		mat3ToQuat(rBody, mOff, qTmp4A)
		slerpQuatsInto(
			qTmp4A[0], qTmp4A[1], qTmp4A[2], qTmp4A[3],
			qMeasW[k], qMeasX[k], qMeasY[k], qMeasZ[k],
			w,
			qTmp4B,
		)
		qEstW[k] = qTmp4B[0]
		qEstX[k] = qTmp4B[1]
		qEstY[k] = qTmp4B[2]
		qEstZ[k] = qTmp4B[3]
		IkMath.quatToMat3(qEstX[k], qEstY[k], qEstZ[k], qEstW[k], rEst, mOff)
	}

	private fun setBoneWorldRot(bone: Bone, qTrackerSpace: Quaternion) {
		bone.setRotationRaw((qTrackerSpace * bone.rotationOffset).unit())
	}

	private fun applyToSkeletonBones(skeleton: HumanSkeleton) {
		if (latestDampedCount == 0) return

		// 0: HIP
		if (slotDamped[0]) {
			val qHp = getEffectiveSlotQuat(0)
			setBoneWorldRot(skeleton.hipBone, qHp)
			setBoneWorldRot(skeleton.hipTrackerBone, qHp)
			setBoneWorldRot(skeleton.leftHipBone, qHp)
			setBoneWorldRot(skeleton.rightHipBone, qHp)
		}

		// 1 & 2: WAIST and CHEST
		if (hasSeparateWaist) {
			if (slotDamped[1]) {
				setBoneWorldRot(skeleton.waistBone, getEffectiveSlotQuat(1))
			}
		} else if (slotDamped[2]) {
			// In 6T (waistTracker == null, extendedSpine == false), waistBone copies chestTracker
			setBoneWorldRot(skeleton.waistBone, getEffectiveSlotQuat(2))
		}
		if (slotDamped[2]) {
			val qCh = getEffectiveSlotQuat(2)
			setBoneWorldRot(skeleton.chestBone, qCh)
			if (skeleton.upperChestTracker == null) {
				setBoneWorldRot(skeleton.upperChestBone, qCh)
			}
			if (skeleton.upperChestTracker == null || skeleton.chestTracker == null) {
				setBoneWorldRot(skeleton.chestTrackerBone, qCh)
			}
		}

		// 3, 4: L_THIGH, R_THIGH
		if (slotDamped[3]) {
			val qLth = getEffectiveSlotQuat(3)
			setBoneWorldRot(skeleton.leftUpperLegBone, qLth)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = true)) {
				setBoneWorldRot(skeleton.leftKneeTrackerBone, qLth)
			}
		}
		if (slotDamped[4]) {
			val qRth = getEffectiveSlotQuat(4)
			setBoneWorldRot(skeleton.rightUpperLegBone, qRth)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = false)) {
				setBoneWorldRot(skeleton.rightKneeTrackerBone, qRth)
			}
		}

		// 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
		if (slotDamped[5]) {
			val qLsh = getEffectiveSlotQuat(5)
			setBoneWorldRot(skeleton.leftLowerLegBone, qLsh)
			if (skeleton.leftFootTracker == null) {
				setBoneWorldRot(skeleton.leftFootBone, qLsh)
				setBoneWorldRot(skeleton.leftFootTrackerBone, qLsh)
			}
		}
		if (slotDamped[6]) {
			val qRsh = getEffectiveSlotQuat(6)
			setBoneWorldRot(skeleton.rightLowerLegBone, qRsh)
			if (skeleton.rightFootTracker == null) {
				setBoneWorldRot(skeleton.rightFootBone, qRsh)
				setBoneWorldRot(skeleton.rightFootTrackerBone, qRsh)
			}
		}

		// 7, 8: L_UA, R_UA (only when HMD-driven upper arm IMU present)
		if (slotDamped[7] && !skeleton.isTrackingLeftArmFromController && skeleton.leftUpperArmTracker != null) {
			val qLua = getEffectiveSlotQuat(7)
			setBoneWorldRot(skeleton.leftUpperArmBone, qLua)
			setBoneWorldRot(skeleton.leftElbowTrackerBone, qLua)
			if (skeleton.leftLowerArmTracker == null) {
				setBoneWorldRot(skeleton.leftLowerArmBone, qLua)
				if (skeleton.leftHandTracker == null) {
					setBoneWorldRot(skeleton.leftHandBone, qLua)
					setBoneWorldRot(skeleton.leftHandTrackerBone, qLua)
				}
			}
		}
		if (slotDamped[8] && !skeleton.isTrackingRightArmFromController && skeleton.rightUpperArmTracker != null) {
			val qRua = getEffectiveSlotQuat(8)
			setBoneWorldRot(skeleton.rightUpperArmBone, qRua)
			setBoneWorldRot(skeleton.rightElbowTrackerBone, qRua)
			if (skeleton.rightLowerArmTracker == null) {
				setBoneWorldRot(skeleton.rightLowerArmBone, qRua)
				if (skeleton.rightHandTracker == null) {
					setBoneWorldRot(skeleton.rightHandBone, qRua)
					setBoneWorldRot(skeleton.rightHandTrackerBone, qRua)
				}
			}
		}
	}

	// --- Pure Double Vector & SO(3) Primitive Math Helpers (zero allocation) ---

	private fun angVecDeg(ax: Double, ay: Double, az: Double, bx: Double, by: Double, bz: Double): Double {
		val dot = (ax * bx + ay * by + az * bz).coerceIn(-1.0, 1.0)
		return acos(dot) * RAD_TO_DEG
	}

	private fun geodesicDegMat3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		var tr = 0.0
		for (i in 0 until 9) tr += a[aOff + i] * b[bOff + i]
		val r00 = a[aOff] * b[bOff] + a[aOff + 3] * b[bOff + 3] + a[aOff + 6] * b[bOff + 6]
		val r11 = a[aOff + 1] * b[bOff + 1] + a[aOff + 4] * b[bOff + 4] + a[aOff + 7] * b[bOff + 7]
		val r22 = a[aOff + 2] * b[bOff + 2] + a[aOff + 5] * b[bOff + 5] + a[aOff + 8] * b[bOff + 8]
		val trChk = r00 + r11 + r22
		val sx = (a[aOff + 1] * b[bOff + 2] + a[aOff + 4] * b[bOff + 5] + a[aOff + 7] * b[bOff + 8]) -
			(a[aOff + 2] * b[bOff + 1] + a[aOff + 5] * b[bOff + 4] + a[aOff + 8] * b[bOff + 7])
		val sy = (a[aOff + 2] * b[bOff + 0] + a[aOff + 5] * b[bOff + 3] + a[aOff + 8] * b[bOff + 6]) -
			(a[aOff + 0] * b[bOff + 2] + a[aOff + 3] * b[bOff + 5] + a[aOff + 6] * b[bOff + 8])
		val sz = (a[aOff + 0] * b[bOff + 1] + a[aOff + 3] * b[bOff + 4] + a[aOff + 6] * b[bOff + 7]) -
			(a[aOff + 1] * b[bOff + 0] + a[aOff + 4] * b[bOff + 3] + a[aOff + 7] * b[bOff + 6])
		val skNorm = sqrt(sx * sx + sy * sy + sz * sz)
		return if (skNorm > 1e-9 || trChk < 2.999999) {
			atan2(skNorm, trChk - 1.0) * RAD_TO_DEG
		} else {
			0.0
		}
	}

	private fun vecFromToMul(
		axIn: Double,
		ayIn: Double,
		azIn: Double,
		bxIn: Double,
		byIn: Double,
		bzIn: Double,
		src: DoubleArray,
		srcOff: Int,
		out: DoubleArray,
		outOff: Int,
	) {
		val invA = 1.0 / max(sqrt(axIn * axIn + ayIn * ayIn + azIn * azIn), 1e-12)
		val invB = 1.0 / max(sqrt(bxIn * bxIn + byIn * byIn + bzIn * bzIn), 1e-12)
		val ax = axIn * invA
		val ay = ayIn * invA
		val az = azIn * invA
		val bx = bxIn * invB
		val by = byIn * invB
		val bz = bzIn * invB
		val c = (ax * bx + ay * by + az * bz).coerceIn(-1.0, 1.0)

		val r00: Double
		val r01: Double
		val r02: Double
		val r10: Double
		val r11: Double
		val r12: Double
		val r20: Double
		val r21: Double
		val r22: Double

		if (c < -0.9999) {
			val rx = if (abs(ax) < 0.8) 1.0 else 0.0
			val ry = if (abs(ax) < 0.8) 0.0 else 1.0
			var ox = -az * ry
			var oy = az * rx
			var oz = ax * ry - ay * rx
			val invO = 1.0 / max(sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
			ox *= invO
			oy *= invO
			oz *= invO
			r00 = 2.0 * ox * ox - 1.0
			r01 = 2.0 * ox * oy
			r02 = 2.0 * ox * oz
			r10 = r01
			r11 = 2.0 * oy * oy - 1.0
			r12 = 2.0 * oy * oz
			r20 = r02
			r21 = r12
			r22 = 2.0 * oz * oz - 1.0
		} else {
			val kx = ay * bz - az * by
			val ky = az * bx - ax * bz
			val kz = ax * by - ay * bx
			val invD = 1.0 / max(1.0 + c, 1e-6)
			val kx2 = kx * kx
			val ky2 = ky * ky
			val kz2 = kz * kz
			r00 = 1.0 + (-kz2 - ky2) * invD
			r01 = -kz + kx * ky * invD
			r02 = ky + kx * kz * invD
			r10 = kz + kx * ky * invD
			r11 = 1.0 + (-kz2 - kx2) * invD
			r12 = -kx + ky * kz * invD
			r20 = -ky + kx * kz * invD
			r21 = kx + ky * kz * invD
			r22 = 1.0 + (-ky2 - kx2) * invD
		}

		// Matrix product out = R_vf * src (aliasing-safe when src === out)
		val s00 = src[srcOff + 0]
		val s01 = src[srcOff + 1]
		val s02 = src[srcOff + 2]
		val s10 = src[srcOff + 3]
		val s11 = src[srcOff + 4]
		val s12 = src[srcOff + 5]
		val s20 = src[srcOff + 6]
		val s21 = src[srcOff + 7]
		val s22 = src[srcOff + 8]

		out[outOff + 0] = r00 * s00 + r01 * s10 + r02 * s20
		out[outOff + 1] = r00 * s01 + r01 * s11 + r02 * s21
		out[outOff + 2] = r00 * s02 + r01 * s12 + r02 * s22
		out[outOff + 3] = r10 * s00 + r11 * s10 + r12 * s20
		out[outOff + 4] = r10 * s01 + r11 * s11 + r12 * s21
		out[outOff + 5] = r10 * s02 + r11 * s12 + r12 * s22
		out[outOff + 6] = r20 * s00 + r21 * s10 + r22 * s20
		out[outOff + 7] = r20 * s01 + r21 * s11 + r22 * s21
		out[outOff + 8] = r20 * s02 + r21 * s12 + r22 * s22
	}

	private fun slerpMat3(
		r0: DoubleArray,
		off0: Int,
		r1: DoubleArray,
		off1: Int,
		alpha: Double,
		out: DoubleArray,
		outOff: Int,
	) {
		slerpMat3Arrays(r0, off0, r1, off1, alpha, out, outOff)
	}

	private fun slerpMat3Arrays(
		r0: DoubleArray,
		off0: Int,
		r1: DoubleArray,
		off1: Int,
		alpha: Double,
		out: DoubleArray,
		outOff: Int,
	) {
		if (alpha <= 1e-9) {
			System.arraycopy(r0, off0, out, outOff, 9)
			return
		}
		if (alpha >= 1.0 - 1e-9) {
			System.arraycopy(r1, off1, out, outOff, 9)
			return
		}
		mat3ToQuat(r0, off0, qTmp4A)
		mat3ToQuat(r1, off1, qTmp4B)
		slerpQuatsInto(
			qTmp4A[0], qTmp4A[1], qTmp4A[2], qTmp4A[3],
			qTmp4B[0], qTmp4B[1], qTmp4B[2], qTmp4B[3],
			alpha,
			qTmp4A,
		)
		IkMath.quatToMat3(qTmp4A[1], qTmp4A[2], qTmp4A[3], qTmp4A[0], out, outOff)
	}

	private fun mat3ToQuat(m: DoubleArray, o: Int, out4Wxyz: DoubleArray) {
		val m00 = m[o + 0]
		val m11 = m[o + 4]
		val m22 = m[o + 8]
		val tr = m00 + m11 + m22
		var qw: Double
		var qx: Double
		var qy: Double
		var qz: Double
		if (tr > 0.0) {
			val s = sqrt(max(1e-12, tr + 1.0)) * 2.0
			qw = 0.25 * s
			qx = (m[o + 7] - m[o + 5]) / s
			qy = (m[o + 2] - m[o + 6]) / s
			qz = (m[o + 3] - m[o + 1]) / s
		} else if (m00 >= m11 && m00 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
			qw = (m[o + 7] - m[o + 5]) / s
			qx = 0.25 * s
			qy = (m[o + 1] + m[o + 3]) / s
			qz = (m[o + 2] + m[o + 6]) / s
		} else if (m11 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
			qw = (m[o + 2] - m[o + 6]) / s
			qx = (m[o + 1] + m[o + 3]) / s
			qy = 0.25 * s
			qz = (m[o + 5] + m[o + 7]) / s
		} else {
			val s = sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
			qw = (m[o + 3] - m[o + 1]) / s
			qx = (m[o + 2] + m[o + 6]) / s
			qy = (m[o + 5] + m[o + 7]) / s
			qz = 0.25 * s
		}
		val inv = 1.0 / max(sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
		out4Wxyz[0] = qw * inv
		out4Wxyz[1] = qx * inv
		out4Wxyz[2] = qy * inv
		out4Wxyz[3] = qz * inv
	}

	private fun slerpQuatsInto(
		aw: Double,
		ax: Double,
		ay: Double,
		az: Double,
		bwIn: Double,
		bxIn: Double,
		byIn: Double,
		bzIn: Double,
		t: Double,
		out4Wxyz: DoubleArray,
	) {
		var bw = bwIn
		var bx = bxIn
		var by = byIn
		var bz = bzIn
		var dot = aw * bw + ax * bx + ay * by + az * bz
		if (dot < 0.0) {
			bw = -bw
			bx = -bx
			by = -by
			bz = -bz
			dot = -dot
		}
		val s0: Double
		val s1: Double
		if (dot > 0.9999995) {
			s0 = 1.0 - t
			s1 = t
		} else {
			val th = acos(dot.coerceIn(-1.0, 1.0))
			val sinTh = sqrt(max(1.0 - dot * dot, 1e-24))
			s0 = sin((1.0 - t) * th) / sinTh
			s1 = sin(t * th) / sinTh
		}
		val ow = s0 * aw + s1 * bw
		val ox = s0 * ax + s1 * bx
		val oy = s0 * ay + s1 * by
		val oz = s0 * az + s1 * bz
		val invO = 1.0 / max(sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
		out4Wxyz[0] = ow * invO
		out4Wxyz[1] = ox * invO
		out4Wxyz[2] = oy * invO
		out4Wxyz[3] = oz * invO
	}
}

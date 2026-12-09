package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.Arrays
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Strictly causal online mounting-angle adaptation filter for the 7 lower-body & torso slots:
 * `0=HIP, 1=WAIST, 2=CHEST, 3=L_TH, 4=R_TH, 5=L_SH, 6=R_SH`.
 *
 * Strictly non-feedback and zero-stretch:
 * - Reads raw pre-heading HMD and tracker state during `preUpdatePose()`, coupled directly
 *   with live [AutoHeadingRecovery] SVF4 yaw/posture/gaze, [HighDisturbanceTrackerFilter]
 *   per-slot disturbance & lying probability, and [OnlineTrackerPositionEstimator] edge mask.
 * - Decimates internally to ~50 Hz (`dt >= 0.019 s`) and runs 0.20 s window updates.
 * - Zone 1A (Torso Bends: HMD <-> CHEST <-> WAIST <-> HIP) uses clean upright-shin deep forward
 *   bends (`HIP >= 28 deg`, `WAIST >= 25 deg`, `CHEST >= 25 deg`, tight azimuth agreement).
 * - Zone 1B (Torso Walk: HIP, WAIST, CHEST) continuously aligns torso mounting during clean
 *   straight forward/backward indoor walking once AutoHeading's SVF4 separates world yaw drift.
 * - Zones 2 & 3 (Left & Right Legs, decoupled) use normal indoor walking (`>= 0.48 m/s`)
 *   with local sagittal angular-velocity PCA + vertical-yaw axis blend and thigh-shin plane check.
 * - Upper arms (`L_UA`, `R_UA`, AH slots 7..8) are left untouched because physiological humeral
 *   abduction and axial pro/supination cannot be disambiguated cleanly without forearm/wrist
 *   trackers (`wyRat` frequently `0.44..2.25` and wide arm-carry azimuths).
 * - Applies right-side local-Y unit-quaternion rotation `q_out = q_bone * q_y(-m_hat)` via
 *   `Bone.setRotationRaw`, preserving `0.000000 mm` bone lengths and `u_hat` frame invariance.
 * - Zero per-tick heap allocations; 100% Android API 26 compatible.
 */
class OnlineMountingEstimator {

	companion object {
		const val NUM_SLOTS = 7
		const val SLOT_HIP = 0
		const val SLOT_WAIST = 1
		const val SLOT_CHEST = 2
		const val SLOT_L_TH = 3
		const val SLOT_R_TH = 4
		const val SLOT_L_SH = 5
		const val SLOT_R_SH = 6

		private const val DT_STEP_MIN_S = 0.019
		private const val DT_TARGET_S = 0.020
		private const val DT_GAP_RESET_S = 0.25
		private const val DT_UPDATE_S = 0.20

		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0

		const val DB_TH_DEG = 5.5
		const val DB_SH_DEG = 10.0
		const val DEADBAND_RAMP_DEG = 4.0
		const val NORMAL_SLEW_DEG_S = 3.0
		const val SLIP_SLEW_DEG_S = 6.0
		const val MAX_OFFSET_DEG = 30.0
		private val MAX_OFFSET_RAD = MAX_OFFSET_DEG * DEG_TO_RAD

		private const val HIP_BEND_DEG = 28.0
		private const val WA_BEND_DEG = 25.0
		private const val CH_BEND_DEG = 25.0
		private const val SPD_MIN = 0.48
		private const val L1_TH_MIN = 1.00
		private const val L1_SH_MIN = 1.35
		private const val WHP_MAX_DEG_S = 28.0
		private const val D_SWING_MAX_DEG = 18.0
		private const val LEG_MIN_EV_S = 0.55
		private const val TORSO_MIN_EV_S = 0.60
		private const val LEG_MIN_DUR_S = 0.65
		private const val WALK_STREAK_LEG_MIN_S = 0.58
		private const val LEG_MIN_SAMPLES = 14

		private const val TORSO_WALK_SPD_MIN = 0.30
		private const val TORSO_WALK_DIR_MAX_DEG = 18.0
		private const val TORSO_WALK_HEAD_RATE_MAX_DEG_S = 30.0
		private const val TORSO_WALK_HIP_RATE_MAX_DEG_S = 30.0
		private const val TORSO_WALK_STREAK_MIN_S = 0.45
		private const val TORSO_WALK_SVF_GAP_MAX_DEG = 3.5
		private const val TORSO_WALK_MIN_DUR_S = 0.70
		private const val TORSO_WALK_MIN_SAMPLES = 20
		private const val TORSO_WALK_IQR_MAX_DEG = 5.5
		private const val TORSO_WALK_DEADBAND_DEG = 2.2
		private const val TORSO_WALK_DEADBAND_RAMP_DEG = 3.0
		private const val TORSO_WALK_SLEW_DEG_S = 1.5
		private const val TORSO_WALK_MIN_EV_S = 0.55

		private const val PERSIST_MIN_DELTA_DEG = 0.5
		private const val PERSIST_MIN_INTERVAL_S = 5.0

		private const val SVF_CHEST_FC = 4.2
		private const val SVF_HMD_FC = 3.0
		private const val SVF_Q1 = 0.54119610
		private const val SVF_Q2 = 1.30656296

		private const val LAG_CAP = 64
		private const val WIN_A_CAP = 160
		private const val WIN_TW_CAP = 128
		private const val WIN_B_CAP = 192
		private const val WIN_A_HORIZON_S = 2.52
		private const val WIN_TW_HORIZON_S = 2.52
		private const val WIN_B_HORIZON_S = 3.02

		private val COS_HIP_BEND = cos(HIP_BEND_DEG * DEG_TO_RAD)
		private val COS_WA = cos(WA_BEND_DEG * DEG_TO_RAD)
		private val COS_CH = cos(CH_BEND_DEG * DEG_TO_RAD)
		private val COS_16 = cos(16.0 * DEG_TO_RAD)
		private val COS_82 = cos(82.0 * DEG_TO_RAD)
		private val INIT_VAR = (20.0 * DEG_TO_RAD) * (20.0 * DEG_TO_RAD)
		private val SLIP_VAR = (12.0 * DEG_TO_RAD) * (12.0 * DEG_TO_RAD)
		private val PLAN_OM_MIN = sqrt(4.5)
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var acceptedSec: Double = 0.0
		private set

	@Volatile
	var activeStandingSec: Double = 0.0
		private set

	val offsetsDeg: FloatArray
		get() {
			val out = FloatArray(NUM_SLOTS)
			copyOffsetsDeg(out)
			return out
		}

	// Per-slot Kalman & servo state (`mOnlineHat` = causal online; `mHat` = fused final output)
	private val mEst = DoubleArray(NUM_SLOTS)
	private val stateVar = DoubleArray(NUM_SLOTS) { INIT_VAR }
	private val mOnlineHat = DoubleArray(NUM_SLOTS)
	private val mHat = DoubleArray(NUM_SLOTS)
	private val yawComp = DoubleArray(NUM_SLOTS)
	private val evidenceS = DoubleArray(NUM_SLOTS)

	@Volatile
	var currentMountEpoch: Int = 0
		private set

	@Volatile
	var bgMountFusionEnabled: Boolean = false
	private var hasBgMountActive: Boolean = false
	private val lastSlotMountActive = BooleanArray(NUM_SLOTS)
	private val bgMountHasApplied = BooleanArray(NUM_SLOTS)
	private val slipAccumS = DoubleArray(NUM_SLOTS)
	private val slipDir = DoubleArray(NUM_SLOTS)
	private val slipActive = BooleanArray(NUM_SLOTS)
	private val pokeCooldownS = DoubleArray(NUM_SLOTS)

	// Decimation & posture tracking
	private var hasLastStep = false
	private var lastStepSec = 0.0
	private var hasStandY = false
	private var yStandEma = 0.0
	private var tickSharedPosture: PostureAndStandingState? = null
	private var expectedBodyHeightM: Double = 1.60
	private var standInitSamples: Int = 0
	private var hasHmdMoveAnchor: Boolean = false
	private var hmdAnchorSec: Double = 0.0
	private var hmdAnchorX: Double = 0.0
	private var hmdAnchorY: Double = 0.0
	private var hmdAnchorZ: Double = 0.0
	private val hmdAnchorR = DoubleArray(9)
	private var lastHmdMoveSec: Double = -1e9
	private var yStepDwellS: Double = 0.0
	private var yStepFrozenS: Double = 0.0
	private var yStepSumY: Double = 0.0
	private var yStepCount: Int = 0
	private var lastUprightSec = -1e9
	private var resetCooldownS = 0.0
	private var tickDt = 0.0

	// Signal filter states (zero-alloc)
	private var prevRiValid = false
	private val prevRi = DoubleArray(NUM_SLOTS * 9)
	private val curRi = DoubleArray(NUM_SLOTS * 9)
	private val curRh = DoubleArray(9)
	private val omLoc = DoubleArray(NUM_SLOTS * 3)
	private val omW = DoubleArray(NUM_SLOTS * 3)
	private val omMagDeg = DoubleArray(NUM_SLOTS)
	private val omEma = DoubleArray(NUM_SLOTS * 3)
	private val omHfDeg = DoubleArray(NUM_SLOTS)
	private val edgeDiffDeg = DoubleArray(NUM_SLOTS)
	private val oy = DoubleArray(NUM_SLOTS)
	private val uxW = DoubleArray(NUM_SLOTS)
	private val uzW = DoubleArray(NUM_SLOTS)
	private val ry = DoubleArray(NUM_SLOTS)
	private val vOwnX = DoubleArray(NUM_SLOTS)
	private val vOwnZ = DoubleArray(NUM_SLOTS)

	// 2-stage biquad SVF4 states for CHEST accel (3ch) and HMD pos (3ch)
	private var svfInit = false
	private var hmdSvfInit = false
	private val chAccS1 = DoubleArray(6)
	private val chAccS2 = DoubleArray(6)
	private val chAccF = DoubleArray(3)
	private var acChXzEma = 0.0
	private val hmdPosS1 = DoubleArray(6)
	private val hmdPosS2 = DoubleArray(6)
	private val hmdPosF = DoubleArray(3)

	// 0.40 s lag ring buffer
	private val lagTime = DoubleArray(LAG_CAP)
	private val lagPhX = DoubleArray(LAG_CAP)
	private val lagPhY = DoubleArray(LAG_CAP)
	private val lagPhZ = DoubleArray(LAG_CAP)
	private val lagHy = DoubleArray(LAG_CAP)
	private val lagOy0 = DoubleArray(LAG_CAP)
	private var lagPtr = 0
	private var lagCount = 0

	// Zone 1A Torso bend ring buffer (2.5 s)
	private val aTime = DoubleArray(WIN_A_CAP)
	private val aVx = DoubleArray(WIN_A_CAP * 3)
	private val aVz = DoubleArray(WIN_A_CAP * 3)
	private val aSin = DoubleArray(WIN_A_CAP * 3)
	private val aValid = BooleanArray(WIN_A_CAP * 3)
	private var aPtr = 0
	private var aCount = 0

	// Zone 1B Torso walk ring buffer (2.5 s)
	private var walkTorsoStreak = 0.0
	private val twTime = DoubleArray(WIN_TW_CAP)
	private val twDt = DoubleArray(WIN_TW_CAP)
	private val twRes = DoubleArray(WIN_TW_CAP * 3)
	private val twValid = BooleanArray(WIN_TW_CAP * 3)
	private val twSortBuf = DoubleArray(WIN_TW_CAP)
	private var twPtr = 0
	private var twCount = 0

	// Live coupling inputs (AutoHeading, K9_Final, OnlineTrackerPositionEstimator)
	private var ahCouplingActive = false
	private var ahCalLocked = false
	private var ahSvfBandOk = false
	private var ahPausedPosture = false
	private var ahSidewaysGaze = false
	private var ahOffHead = false
	private val ahAppliedYawDeg9 = DoubleArray(IkDefaults.NUM_IMUS)
	private val ahSvfObsDeg9 = DoubleArray(IkDefaults.NUM_IMUS)
	private val ahSvfNodeInfo9 = DoubleArray(IkDefaults.NUM_IMUS)
	private var k9CouplingActive = false
	private var k9LyingProb = 0.0
	private val k9SlotDisturbed9 = BooleanArray(IkDefaults.NUM_IMUS)
	private var strapCouplingActive = false
	private val strapEdgeSolved9 = BooleanArray(IkDefaults.TOTAL_EDGE_SLOTS)

	// Persistence callback & throttle state
	private var persistCallback: ((DoubleArray) -> Unit)? = null
	private val persistSnapshotBuf = DoubleArray(NUM_SLOTS)
	private val lastPersistedDeg = DoubleArray(NUM_SLOTS)
	private var lastPersistSec = Double.NEGATIVE_INFINITY

	// Zones 2 & 3 Leg ring buffer (3.0 s; 4 leg channels: 0=L_TH, 1=R_TH, 2=L_SH, 3=R_SH)
	private val walkStreakZone = DoubleArray(2)
	private val bTime = DoubleArray(WIN_B_CAP)
	private val bDt = DoubleArray(WIN_B_CAP)
	private val bVownX = DoubleArray(WIN_B_CAP * 4)
	private val bVownZ = DoubleArray(WIN_B_CAP * 4)
	private val bLocXx = DoubleArray(WIN_B_CAP * 4)
	private val bLocXz = DoubleArray(WIN_B_CAP * 4)
	private val bLocZz = DoubleArray(WIN_B_CAP * 4)
	private val bLocYy = DoubleArray(WIN_B_CAP * 4)
	private val bWxx = DoubleArray(WIN_B_CAP * 4)
	private val bWxz = DoubleArray(WIN_B_CAP * 4)
	private val bWzz = DoubleArray(WIN_B_CAP * 4)
	private val bOmxSign = DoubleArray(WIN_B_CAP * 2)
	private val bValid = BooleanArray(WIN_B_CAP * 4)
	private var bPtr = 0
	private var bCount = 0

	// Reusable per-update & skeleton-ingest scratch buffers (zero heap allocation)
	private val tkOk = BooleanArray(NUM_SLOTS)
	private val slotOptical = BooleanArray(NUM_SLOTS)
	private val slotAccelTrusted = BooleanArray(NUM_SLOTS) { true }
	private val slotMaxAgeMs = DoubleArray(NUM_SLOTS) { 50.0 }
	private val bObsValid = BooleanArray(NUM_SLOTS)
	private val bObsVal = DoubleArray(NUM_SLOTS)
	private val bObsSig = DoubleArray(NUM_SLOTS)
	private val zoneWorldAngValid = BooleanArray(NUM_SLOTS)
	private val zoneWorldAng = DoubleArray(NUM_SLOTS)
	private val svdOut4 = DoubleArray(4)

	private val scratchHmdPos3 = FloatArray(3)
	private val scratchHmdRot4 = FloatArray(4)
	private val scratchBodyRots9 = FloatArray(36)
	private val scratchBodyAccs9 = FloatArray(27)
	private val scratchBodyAges9 = FloatArray(9)
	private val scratchBodyValid9 = BooleanArray(9)

	// Cached unit quaternions for downstream application
	private val cachedMountRad = FloatArray(NUM_SLOTS) { Float.NaN }
	private val cachedMountW = FloatArray(NUM_SLOTS) { 1f }
	private val cachedMountY = FloatArray(NUM_SLOTS) { 0f }
	private val cachedCompRad = FloatArray(NUM_SLOTS) { Float.NaN }
	private val cachedCompW = FloatArray(NUM_SLOTS) { 1f }
	private val cachedCompY = FloatArray(NUM_SLOTS) { 0f }

	@Synchronized
	fun getAppliedMountOffsetDeg(slot: Int): Double {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return 0.0
		return mHat[slot] * RAD_TO_DEG
	}

	@Synchronized
	fun getYawCompRad(slot: Int): Float {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return 0f
		val yc = yawComp[slot]
		return if (abs(yc) > 1e-5) yc.toFloat() else 0f
	}

	@Synchronized
	internal fun copyYawCompRad7(outRad7: FloatArray): Int {
		var mask = 0
		for (s in 0 until NUM_SLOTS) {
			if (enabled && !slotOptical[s] && abs(yawComp[s]) > 1e-5) {
				outRad7[s] = yawComp[s].toFloat()
				mask = mask or (1 shl s)
			} else {
				outRad7[s] = 0f
			}
		}
		return mask
	}

	@Synchronized
	fun copyOffsetsDeg(dst: FloatArray) {
		val n = min(NUM_SLOTS, dst.size)
		for (k in 0 until n) {
			dst[k] = (mHat[k] * RAD_TO_DEG).toFloat()
		}
	}

	@Synchronized
	fun maxOffsetDeg(): Double {
		var mx = 0.0
		for (k in 0 until NUM_SLOTS) {
			mx = max(mx, abs(mHat[k] * RAD_TO_DEG))
		}
		return mx
	}

	@Synchronized
	fun setPersistCallback(callback: ((DoubleArray) -> Unit)?) {
		persistCallback = callback
	}

	/**
	 * Warm-starts learned mounting yaw offsets from persisted `ik_heading_config.yml`.
	 * Rejects non-finite, wrong-length, or out-of-bounds (`> MAX_OFFSET_DEG`) lists.
	 */
	@Synchronized
	fun loadSavedOffsetsDeg(offsetsDegList: List<Double>): Boolean {
		if (offsetsDegList.size != NUM_SLOTS) return false
		for (k in 0 until NUM_SLOTS) {
			val v = offsetsDegList[k]
			if (!v.isFinite() || abs(v) > MAX_OFFSET_DEG + 1e-6) return false
		}
		for (k in 0 until NUM_SLOTS) {
			val clamped = offsetsDegList[k].coerceIn(-MAX_OFFSET_DEG, MAX_OFFSET_DEG)
			val rad = clamped * DEG_TO_RAD
			mEst[k] = rad
			mOnlineHat[k] = rad
			mHat[k] = rad
			evidenceS[k] = if (abs(clamped) > 1e-3) 1.0 else 0.0
			lastPersistedDeg[k] = clamped
			cachedMountRad[k] = Float.NaN
			yawComp[k] = 0.0
			cachedCompRad[k] = Float.NaN
		}
		cachedMountW.fill(1f)
		cachedMountY.fill(0f)
		cachedCompW.fill(1f)
		cachedCompY.fill(0f)
		hasBgMountActive = false
		bgMountHasApplied.fill(false)
		lastPersistSec = Double.NEGATIVE_INFINITY
		clearSignalBuffers()
		return true
	}

	/**
	 * Full or Mounting reset: wipes all learned mounting estimates `m_hat`, Kalman variances,
	 * standing reference, and rolling buffers back to `0.0`.
	 */
	@Synchronized
	fun reset() {
		currentMountEpoch++
		hasBgMountActive = false
		lastSlotMountActive.fill(false)
		bgMountHasApplied.fill(false)
		mEst.fill(0.0)
		stateVar.fill(INIT_VAR)
		mOnlineHat.fill(0.0)
		mHat.fill(0.0)
		yawComp.fill(0.0)
		evidenceS.fill(0.0)
		slipAccumS.fill(0.0)
		slipDir.fill(0.0)
		slipActive.fill(false)
		pokeCooldownS.fill(0.0)
		cachedMountRad.fill(Float.NaN)
		cachedMountW.fill(1f)
		cachedMountY.fill(0f)
		cachedCompRad.fill(Float.NaN)
		cachedCompW.fill(1f)
		cachedCompY.fill(0f)
		lastPersistedDeg.fill(0.0)
		lastPersistSec = Double.NEGATIVE_INFINITY

		hasLastStep = false
		lastStepSec = 0.0
		hasStandY = false
		yStandEma = 0.0
		expectedBodyHeightM = 1.60
		standInitSamples = 0
		lastUprightSec = -1e9
		resetCooldownS = 0.0
		tickDt = 0.0
		acceptedSec = 0.0
		activeStandingSec = 0.0

		clearSignalBuffers()
		clearCouplingState()
	}

	/**
	 * HMD playspace recenter / tracking pause: clears transient rolling windows and applies
	 * a `0.8 s` cooldown while preserving learned `m_hat`, `yawComp`, and Kalman state.
	 */
	@Synchronized
	fun onYawOrRecenterPause() {
		resetCooldownS = 0.8
		yStepDwellS = 0.0
		yStepFrozenS = 0.0
		yStepSumY = 0.0
		yStepCount = 0
		clearSignalBuffers()
	}

	/**
	 * User yaw reset (`resetTrackersYaw`): pauses transient rolling windows and, when
	 * [latchYawComp] is true (uncalibrated mode where `resetYaw` did not inject `mHat`
	 * into `yawFix`), latches `yawComp[k] = mHat[k]` so downstream left/right conjugation
	 * `q_y(+yawComp) * q_bone * q_y(-mHat)` keeps standing yaw aligned with HMD while
	 * preserving sensor-axis mounting correction.
	 */
	@JvmOverloads
	@Synchronized
	fun onYawReset(latchYawComp: Boolean = true) {
		onYawOrRecenterPause()
		for (k in 0 until NUM_SLOTS) {
			val mh = mHat[k]
			yawComp[k] = if (latchYawComp && enabled && !slotOptical[k] && abs(mh) > 1e-5) mh else 0.0
			cachedCompRad[k] = Float.NaN
			cachedCompW[k] = 1f
			cachedCompY[k] = 0f
		}
	}

	private fun clearCouplingState() {
		ahCouplingActive = false
		ahCalLocked = false
		ahSvfBandOk = false
		ahPausedPosture = false
		ahSidewaysGaze = false
		ahOffHead = false
		ahAppliedYawDeg9.fill(0.0)
		ahSvfObsDeg9.fill(0.0)
		ahSvfNodeInfo9.fill(0.0)
		k9CouplingActive = false
		k9LyingProb = 0.0
		k9SlotDisturbed9.fill(false)
		strapCouplingActive = false
		strapEdgeSolved9.fill(false)
	}

	internal fun syncCouplingFromModules(
		autoHeading: AutoHeadingRecovery?,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
		trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		sharedPosture: PostureAndStandingState? = null,
	) {
		val posEst = trackerPositionEstimator
		val expEyeH = if (posEst != null) posEst.getExpectedEyeHeightM() else Double.NaN
		if (expEyeH.isFinite() && expEyeH >= 0.6) {
			expectedBodyHeightM = expEyeH
		}

		val useSp = sharedPosture != null && sharedPosture.stepSeq > 0L
		val ahOn = autoHeading != null && autoHeading.enabled && !autoHeading.pausedForCalibration
		if (ahOn) {
			ahCouplingActive = true
			ahCalLocked = autoHeading!!.isCalLocked()
			ahSvfBandOk = autoHeading.isSvfBandOk()
			ahPausedPosture = autoHeading.isPausedPosture()
			ahSidewaysGaze = autoHeading.isSidewaysGaze()
			for (k in 0 until IkDefaults.NUM_IMUS) {
				ahAppliedYawDeg9[k] = autoHeading.getOnlineAppliedYawDeg(k)
				ahSvfObsDeg9[k] = autoHeading.getSvfObsDeg(k)
				ahSvfNodeInfo9[k] = autoHeading.getSvfNodeInfo(k)
			}
		} else {
			ahCouplingActive = false
			ahCalLocked = false
			ahSvfBandOk = false
			ahPausedPosture = false
			ahSidewaysGaze = false
			ahAppliedYawDeg9.fill(0.0)
			ahSvfObsDeg9.fill(0.0)
			ahSvfNodeInfo9.fill(0.0)
		}
		ahOffHead = if (useSp) {
			sharedPosture!!.hmdOffHead
		} else if (ahOn) {
			autoHeading!!.isHmdOffHeadLatest()
		} else {
			false
		}

		if (disturbanceFilter != null && disturbanceFilter.enabled && !disturbanceFilter.pausedForCalibration) {
			k9CouplingActive = true
			k9LyingProb = disturbanceFilter.getLyingProb()
			for (k in 0 until IkDefaults.NUM_IMUS) {
				k9SlotDisturbed9[k] = disturbanceFilter.isSlotDisturbed(k)
			}
		} else {
			k9CouplingActive = false
			k9LyingProb = 0.0
			k9SlotDisturbed9.fill(false)
		}

		if (trackerPositionEstimator != null && trackerPositionEstimator.enabled) {
			strapCouplingActive = true
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
				strapEdgeSolved9[e] = trackerPositionEstimator.isEdgeSolved(e)
			}
		} else {
			strapCouplingActive = false
			strapEdgeSolved9.fill(false)
		}
	}

	private fun clearSignalBuffers() {
		prevRiValid = false
		svfInit = false
		hmdSvfInit = false
		hasHmdMoveAnchor = false
		hmdAnchorSec = 0.0
		hmdAnchorX = 0.0
		hmdAnchorY = 0.0
		hmdAnchorZ = 0.0
		hmdAnchorR.fill(0.0)
		lastHmdMoveSec = -1e9
		yStepDwellS = 0.0
		yStepFrozenS = 0.0
		yStepSumY = 0.0
		yStepCount = 0
		chAccS1.fill(0.0)
		chAccS2.fill(0.0)
		chAccF.fill(0.0)
		acChXzEma = 0.0
		hmdPosS1.fill(0.0)
		hmdPosS2.fill(0.0)
		hmdPosF.fill(0.0)
		omEma.fill(0.0)
		omHfDeg.fill(0.0)
		omLoc.fill(0.0)
		omW.fill(0.0)
		omMagDeg.fill(0.0)
		edgeDiffDeg.fill(0.0)
		lagPtr = 0
		lagCount = 0
		aPtr = 0
		aCount = 0
		aValid.fill(false)
		twPtr = 0
		twCount = 0
		twValid.fill(false)
		walkTorsoStreak = 0.0
		bPtr = 0
		bCount = 0
		bValid.fill(false)
		walkStreakZone.fill(0.0)
		lastSlotMountActive.fill(false)
	}

	private inline fun liveTracker(t: Tracker?): Tracker? = IkDefaults.liveTracker(t)

	/**
	 * Live skeleton ingestion called in `IkHeadingManager.preUpdatePose()` BEFORE `updateTransforms()`.
	 * Zero heap allocations.
	 */
	@JvmOverloads
	@Synchronized
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		autoHeading: AutoHeadingRecovery? = null,
		disturbanceFilter: HighDisturbanceTrackerFilter? = null,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		sharedPosture: PostureAndStandingState? = null,
	) {
		if (!enabled) return
		if (skeleton.getPauseTracking()) {
			onYawOrRecenterPause()
			return
		}
		val head = liveTracker(skeleton.headTracker) ?: return
		val liveHip = liveTracker(skeleton.hipTracker)
		val liveWaist = liveTracker(skeleton.waistTracker)
		val liveChest = liveTracker(skeleton.chestTracker)
		val liveUpperChest = liveTracker(skeleton.upperChestTracker)
		val pelvis = liveHip ?: liveWaist ?: return
		val waist = liveWaist
		val chest = liveChest ?: liveUpperChest ?: return
		val lTh = liveTracker(skeleton.leftUpperLegTracker) ?: return
		val rTh = liveTracker(skeleton.rightUpperLegTracker) ?: return
		val lSh = liveTracker(skeleton.leftLowerLegTracker) ?: return
		val rSh = liveTracker(skeleton.rightLowerLegTracker) ?: return

		val hasSeparateWaist = (liveHip != null && liveWaist != null)
		val is6T = !hasSeparateWaist

		if ((!IkDefaults.isExternal6DofOptical(pelvis) && pelvis.needReset) ||
			(hasSeparateWaist && !IkDefaults.isExternal6DofOptical(waist) && waist!!.needReset) ||
			(!IkDefaults.isExternal6DofOptical(chest) && chest.needReset) ||
			(!IkDefaults.isExternal6DofOptical(lTh) && lTh.needReset) ||
			(!IkDefaults.isExternal6DofOptical(rTh) && rTh.needReset) ||
			(!IkDefaults.isExternal6DofOptical(lSh) && lSh.needReset) ||
			(!IkDefaults.isExternal6DofOptical(rSh) && rSh.needReset)
		) {
			onYawOrRecenterPause()
			return
		}

		val nowSec = nowNs * 1e-9
		if (!nowSec.isFinite()) return
		// Early 50 Hz decimation check before reading boxed Quaternion/Vector3 getters
		if (hasLastStep) {
			val rawDt = nowSec - lastStepSec
			if (rawDt >= -0.5 && rawDt < DT_STEP_MIN_S) return
		}

		val hmdMaxAgeMs = IkDefaults.hardPacketAgeMs(head)
		val hmdValid = head.status.sendData &&
			head.hasPosition &&
			head.hasRotation &&
			(head.lastDataTickNs <= 0L || (nowNs - head.lastDataTickNs) * 1e-6 <= hmdMaxAgeMs)
		val hp = head.position
		val hq = head.getRotation()
		scratchHmdPos3[0] = hp.x
		scratchHmdPos3[1] = hp.y
		scratchHmdPos3[2] = hp.z
		scratchHmdRot4[0] = hq.x
		scratchHmdRot4[1] = hq.y
		scratchHmdRot4[2] = hq.z
		scratchHmdRot4[3] = hq.w

		packTrackerSlot(0, pelvis, nowNs)
		if (hasSeparateWaist && waist != null) {
			packTrackerSlot(1, waist, nowNs)
		} else {
			slotOptical[1] = false
			slotAccelTrusted[1] = true
			slotMaxAgeMs[1] = 50.0
			scratchBodyValid9[1] = false
			scratchBodyAges9[1] = 1e9f
			scratchBodyRots9[4] = 0f
			scratchBodyRots9[5] = 0f
			scratchBodyRots9[6] = 0f
			scratchBodyRots9[7] = 1f
			scratchBodyAccs9[3] = 0f
			scratchBodyAccs9[4] = 0f
			scratchBodyAccs9[5] = 0f
		}
		packTrackerSlot(2, chest, nowNs)
		packTrackerSlot(3, lTh, nowNs)
		packTrackerSlot(4, rTh, nowNs)
		packTrackerSlot(5, lSh, nowNs)
		packTrackerSlot(6, rSh, nowNs)

		syncCouplingFromModules(autoHeading, disturbanceFilter, trackerPositionEstimator, sharedPosture)
		tickSharedPosture = if (sharedPosture != null && sharedPosture.stepSeq > 0L) sharedPosture else null
		try {
			stepPreHeadingInternal(
				nowSec = nowSec,
				hmdPos = scratchHmdPos3,
				hmdRot = scratchHmdRot4,
				hmdValid = hmdValid,
				bodyRots9 = scratchBodyRots9,
				bodyAccs9 = scratchBodyAccs9,
				bodyAgesMs9 = scratchBodyAges9,
				bodyValid9 = scratchBodyValid9,
				is6T = is6T,
			)
		} finally {
			tickSharedPosture = null
		}
	}

	private fun packTrackerSlot(slot: Int, tr: Tracker, nowNs: Long) {
		val optical = IkDefaults.isExternal6DofOptical(tr) ||
			!IkDefaults.isPhysicalBodyImuBase(tr) ||
			(tr.device != null && !tr.allowMounting)
		val accelTrusted = !optical && IkDefaults.isPhysicalImuWithAccel(tr) && tr.accelPolarityTrusted
		slotOptical[slot] = optical
		slotAccelTrusted[slot] = accelTrusted
		if (optical) {
			mHat[slot] = 0.0
			mOnlineHat[slot] = 0.0
			mEst[slot] = 0.0
			evidenceS[slot] = 0.0
			cachedMountRad[slot] = Float.NaN
			yawComp[slot] = 0.0
			cachedCompRad[slot] = Float.NaN
			cachedCompW[slot] = 1f
			cachedCompY[slot] = 0f
		}

		val maxAgeMs = IkDefaults.hardPacketAgeMs(tr)
		slotMaxAgeMs[slot] = maxAgeMs
		val ageMs = if (tr.lastDataTickNs > 0L) max(0.0, (nowNs - tr.lastDataTickNs) * 1e-6) else 0.0
		val ok = tr.status.sendData && tr.hasRotation && ageMs <= maxAgeMs
		scratchBodyValid9[slot] = ok
		scratchBodyAges9[slot] = ageMs.toFloat()

		val q = tr.getPhysicsRotation()
		val qOff = slot * 4
		scratchBodyRots9[qOff + 0] = q.x
		scratchBodyRots9[qOff + 1] = q.y
		scratchBodyRots9[qOff + 2] = q.z
		scratchBodyRots9[qOff + 3] = q.w

		val aOff = slot * 3
		if (accelTrusted) {
			val aw = tr.resetsHandler.getWorldAdjustedAccel(tr.getAcceleration())
			scratchBodyAccs9[aOff + 0] = aw.x
			scratchBodyAccs9[aOff + 1] = aw.y
			scratchBodyAccs9[aOff + 2] = aw.z
		} else {
			scratchBodyAccs9[aOff + 0] = 0f
			scratchBodyAccs9[aOff + 1] = 0f
			scratchBodyAccs9[aOff + 2] = 0f
		}
	}

	/**
	 * Strictly causal pre-heading ingestion.
	 *
	 * @param nowSec monotonic timestamp in seconds
	 * @param hmdPos HMD world position `[x, y, z]`
	 * @param hmdRot HMD quaternion `[x, y, z, w]`
	 * @param hmdValid whether HMD position & orientation are valid
	 * @param bodyRots9 tracker quaternions (`>= 28` floats `[x, y, z, w]` per slot 0..6)
	 * @param bodyAccs9 tracker world linear accelerations (`>= 21` floats `[x, y, z]` per slot 0..6)
	 * @param bodyAgesMs9 packet ages in ms (`>= 7` floats)
	 * @param bodyValid9 tracker validity flags (`>= 7` booleans)
	 * @param is6T true when no separate WAIST tracker is connected
	 */
	@Synchronized
	fun ingestPreHeading(
		nowSec: Double,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmdValid: Boolean,
		bodyRots9: FloatArray,
		bodyAccs9: FloatArray,
		bodyAgesMs9: FloatArray,
		bodyValid9: BooleanArray,
		is6T: Boolean,
	) {
		clearCouplingState()
		tickSharedPosture = null
		slotOptical.fill(false)
		slotAccelTrusted.fill(true)
		slotMaxAgeMs.fill(50.0)
		stepPreHeadingInternal(
			nowSec = nowSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			hmdValid = hmdValid,
			bodyRots9 = bodyRots9,
			bodyAccs9 = bodyAccs9,
			bodyAgesMs9 = bodyAgesMs9,
			bodyValid9 = bodyValid9,
			is6T = is6T,
		)
	}

	/**
	 * Coupled pre-heading ingestion for integrated replay/pipeline verification with live
	 * [AutoHeadingRecovery], [HighDisturbanceTrackerFilter], and [OnlineTrackerPositionEstimator].
	 */
	@JvmOverloads
	@Synchronized
	fun ingestPreHeadingCoupled(
		nowSec: Double,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmdValid: Boolean,
		bodyRots9: FloatArray,
		bodyAccs9: FloatArray,
		bodyAgesMs9: FloatArray,
		bodyValid9: BooleanArray,
		is6T: Boolean,
		autoHeading: AutoHeadingRecovery?,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
		trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		sharedPosture: PostureAndStandingState? = null,
	) {
		syncCouplingFromModules(autoHeading, disturbanceFilter, trackerPositionEstimator, sharedPosture)
		tickSharedPosture = if (sharedPosture != null && sharedPosture.stepSeq > 0L) sharedPosture else null
		slotOptical.fill(false)
		slotAccelTrusted.fill(true)
		slotMaxAgeMs.fill(50.0)
		try {
			stepPreHeadingInternal(
				nowSec = nowSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				hmdValid = hmdValid,
				bodyRots9 = bodyRots9,
				bodyAccs9 = bodyAccs9,
				bodyAgesMs9 = bodyAgesMs9,
				bodyValid9 = bodyValid9,
				is6T = is6T,
			)
		} finally {
			tickSharedPosture = null
		}
	}

	private fun stepPreHeadingInternal(
		nowSec: Double,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmdValid: Boolean,
		bodyRots9: FloatArray,
		bodyAccs9: FloatArray,
		bodyAgesMs9: FloatArray,
		bodyValid9: BooleanArray,
		is6T: Boolean,
	) {
		if (!enabled || !nowSec.isFinite()) return

		val dt: Double
		if (!hasLastStep) {
			hasLastStep = true
			lastStepSec = nowSec
			dt = DT_TARGET_S
		} else {
			val rawDt = nowSec - lastStepSec
			if (rawDt < -0.5) {
				clearSignalBuffers()
				lastStepSec = nowSec
				dt = DT_TARGET_S
			} else if (rawDt < DT_STEP_MIN_S) {
				return
			} else if (rawDt > DT_GAP_RESET_S) {
				clearSignalBuffers()
				lastStepSec = nowSec
				dt = DT_TARGET_S
			} else {
				lastStepSec = nowSec
				dt = max(1e-3, rawDt)
			}
		}

		stepAt50Hz(
			tCur = nowSec,
			dt = dt,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			hmdValid = hmdValid,
			bodyRots9 = bodyRots9,
			bodyAccs9 = bodyAccs9,
			bodyAgesMs9 = bodyAgesMs9,
			bodyValid9 = bodyValid9,
			is6T = is6T,
		)
	}

	// Per-tick scalar scratch bridging the 5 stepAt50Hz helpers (0 B/tick, 0 Ref$* boxes)
	private var tickHy = 0.0
	private var tickPhX = 0.0
	private var tickPhY = 0.0
	private var tickPhZ = 0.0
	private var tickHmdMovingNow = false
	private var tickAcChY = 0.0
	private var tickAcChMag = 0.0
	private var tickVyH = 0.0
	private var tickWHyDeg = 0.0
	private var tickWHpDeg = 0.0
	private var tickSpd = 0.0
	private var tickWdir = 0.0
	private var tickRecentlyUpright = false
	private var tickDwFwd = 0.0
	private var tickWalkTorsoBase = false
	private var tickASlotBase = 0
	private var tickTwSlotBase = 0
	private var tickLatestAPtr = 0
	private var tickLatestTwPtr = 0

	private fun stepAt50Hz(
		tCur: Double,
		dt: Double,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmdValid: Boolean,
		bodyRots9: FloatArray,
		bodyAccs9: FloatArray,
		bodyAgesMs9: FloatArray,
		bodyValid9: BooleanArray,
		is6T: Boolean,
	) {
		if (resetCooldownS > 0.0) {
			resetCooldownS = max(0.0, resetCooldownS - dt)
		}

		val hmdOk = hmdValid &&
			hmdPos[0].isFinite() &&
			hmdPos[1].isFinite() &&
			hmdPos[2].isFinite() &&
			hmdRot[0].isFinite() &&
			hmdRot[1].isFinite() &&
			hmdRot[2].isFinite() &&
			hmdRot[3].isFinite()

		step50HzSlotRotsAndSvf4(
			tCur = tCur,
			dt = dt,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			hmdOk = hmdOk,
			bodyRots9 = bodyRots9,
			bodyAccs9 = bodyAccs9,
			bodyAgesMs9 = bodyAgesMs9,
			bodyValid9 = bodyValid9,
			is6T = is6T,
		)
		step50HzOmegaLagAndCooldown(tCur = tCur, dt = dt, hmdOk = hmdOk, is6T = is6T)
		val hRatio = step50HzStandingHeightAndStepReanchor(tCur = tCur, dt = dt, hmdOk = hmdOk, is6T = is6T)
		step50HzZone1Torso(tCur = tCur, dt = dt, hmdOk = hmdOk, hRatio = hRatio, is6T = is6T)
		step50HzZones23LegsAndEmaCommit(tCur = tCur, dt = dt, hmdOk = hmdOk, hRatio = hRatio, is6T = is6T)
	}

	private fun step50HzSlotRotsAndSvf4(
		tCur: Double,
		dt: Double,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmdOk: Boolean,
		bodyRots9: FloatArray,
		bodyAccs9: FloatArray,
		bodyAgesMs9: FloatArray,
		bodyValid9: BooleanArray,
		is6T: Boolean,
	) {
		var hy = 0.0
		if (hmdOk) {
			IkMath.quatToMat3(
				hmdRot[0].toDouble(),
				hmdRot[1].toDouble(),
				hmdRot[2].toDouble(),
				hmdRot[3].toDouble(),
				curRh,
				0,
			)
			hy = hmdYawRadFromMat3(curRh)
		}
		tickHy = hy

		for (k in 0 until NUM_SLOTS) {
			val age = bodyAgesMs9[k].toDouble()
			val qOff = k * 4
			val qx = bodyRots9[qOff + 0].toDouble()
			val qy = bodyRots9[qOff + 1].toDouble()
			val qz = bodyRots9[qOff + 2].toDouble()
			val qw = bodyRots9[qOff + 3].toDouble()
			val qFinite = !(is6T && k == SLOT_WAIST) &&
				qx.isFinite() &&
				qy.isFinite() &&
				qz.isFinite() &&
				qw.isFinite()
			val validFlag = bodyValid9[k] && (age in 0.0..slotMaxAgeMs[k]) && qFinite
			tkOk[k] = validFlag
			if (qFinite) {
				IkMath.quatToMat3(qx, qy, qz, qw, curRi, k * 9)
			} else if (prevRiValid) {
				System.arraycopy(prevRi, k * 9, curRi, k * 9, 9)
			} else {
				IkMath.setIdentityMat3(curRi, k * 9)
			}
			val mOff = k * 9
			val sOy0 = curRi[mOff + 2] - curRi[mOff + 6]
			val cOy0 = curRi[mOff + 0] + curRi[mOff + 8]
			oy[k] = if (sOy0 * sOy0 + cOy0 * cOy0 < 1e-12) 0.0 else atan2(sOy0, cOy0)
			ry[k] = curRi[mOff + 4]
			uxW[k] = curRi[mOff + 1]
			uzW[k] = curRi[mOff + 7]
			val cOy = cos(-oy[k])
			val sOy = sin(-oy[k])
			vOwnX[k] = cOy * uxW[k] + sOy * uzW[k]
			vOwnZ[k] = -sOy * uxW[k] + cOy * uzW[k]
		}

		// Causal SVF4 on CHEST linear acceleration (fc=4.2 Hz) and HMD position (fc=3.0 Hz).
		// M2 (Vive CHEST) / quarantined-CHEST fallback: if CHEST is optical 6-DoF or has untrusted
		// acceleration polarity, fall back to WAIST (if live & accel-trusted) else HIP so leg svfBand stays active.
		val chestNeedsAccFallback = slotOptical[SLOT_CHEST] || !slotAccelTrusted[SLOT_CHEST]
		val accSlot = if (!chestNeedsAccFallback) {
			if (tkOk[SLOT_CHEST]) SLOT_CHEST else -1
		} else {
			when {
				!is6T && tkOk[SLOT_WAIST] && !slotOptical[SLOT_WAIST] && slotAccelTrusted[SLOT_WAIST] -> SLOT_WAIST
				tkOk[SLOT_HIP] && !slotOptical[SLOT_HIP] && slotAccelTrusted[SLOT_HIP] -> SLOT_HIP
				else -> -1
			}
		}
		val accOff = accSlot * 3
		val chAx = if (accSlot >= 0 && bodyAccs9[accOff + 0].isFinite()) bodyAccs9[accOff + 0].toDouble() else 0.0
		val chAy = if (accSlot >= 0 && bodyAccs9[accOff + 1].isFinite()) bodyAccs9[accOff + 1].toDouble() else 0.0
		val chAz = if (accSlot >= 0 && bodyAccs9[accOff + 2].isFinite()) bodyAccs9[accOff + 2].toDouble() else 0.0
		val phX = if (hmdOk) hmdPos[0].toDouble() else 0.0
		val phY = if (hmdOk) hmdPos[1].toDouble() else 0.0
		val phZ = if (hmdOk) hmdPos[2].toDouble() else 0.0
		tickPhX = phX
		tickPhY = phY
		tickPhZ = phZ

		if (!svfInit) {
			svfInit = true
			chAccF[0] = chAx
			chAccF[1] = chAy
			chAccF[2] = chAz
			chAccS1.fill(0.0)
			chAccS2.fill(0.0)
			acChXzEma = hypot(chAx, chAz)
		} else {
			stepSvf4Vec3(chAx, chAy, chAz, dt, SVF_CHEST_FC, chAccS1, chAccS2, chAccF)
			val acXzRaw = hypot(chAccF[0], chAccF[2])
			val aSm = 1.0 - exp(-dt / 0.50)
			acChXzEma += aSm * (acXzRaw - acChXzEma)
		}
		if (hmdOk) {
			if (!hmdSvfInit) {
				hmdSvfInit = true
				hmdPosF[0] = phX
				hmdPosF[1] = phY
				hmdPosF[2] = phZ
				hmdPosS1.fill(0.0)
				// Steady-state DC initialization avoids false HMD startup velocity transients
				for (st in 0..1) {
					hmdPosS2[st * 3 + 0] = phX
					hmdPosS2[st * 3 + 1] = phY
					hmdPosS2[st * 3 + 2] = phZ
				}
			} else {
				stepSvf4Vec3(phX, phY, phZ, dt, SVF_HMD_FC, hmdPosS1, hmdPosS2, hmdPosF)
			}
		} else {
			// Reset HMD SVF and lag ring during outages so (0,0,0) is never filtered into hmdPosF
			hmdSvfInit = false
			lagPtr = 0
			lagCount = 0
		}
		if (!hmdOk) {
			hasHmdMoveAnchor = false
		} else if (!hasHmdMoveAnchor) {
			hasHmdMoveAnchor = true
			hmdAnchorSec = tCur
			hmdAnchorX = hmdPosF[0]
			hmdAnchorY = hmdPosF[1]
			hmdAnchorZ = hmdPosF[2]
			System.arraycopy(curRh, 0, hmdAnchorR, 0, 9)
		} else {
			val dtAnchor = tCur - hmdAnchorSec
			if (dtAnchor >= 0.18) {
				val dx = hmdPosF[0] - hmdAnchorX
				val dy = hmdPosF[1] - hmdAnchorY
				val dz = hmdPosF[2] - hmdAnchorZ
				val dist = sqrt(dx * dx + dy * dy + dz * dz)
				var tr = 0.0
				for (m in 0 until 9) tr += hmdAnchorR[m] * curRh[m]
				val angDeg = acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (dist > 0.002 || angDeg > 0.5) {
					lastHmdMoveSec = tCur
				}
				hmdAnchorSec = tCur
				hmdAnchorX = hmdPosF[0]
				hmdAnchorY = hmdPosF[1]
				hmdAnchorZ = hmdPosF[2]
				System.arraycopy(curRh, 0, hmdAnchorR, 0, 9)
			}
		}
		tickHmdMovingNow = hasHmdMoveAnchor && (tCur - lastHmdMoveSec) <= 0.60
		tickAcChY = abs(chAccF[1])
		tickAcChMag = sqrt(chAccF[0] * chAccF[0] + chAccF[1] * chAccF[1] + chAccF[2] * chAccF[2])
	}

	private fun step50HzOmegaLagAndCooldown(tCur: Double, dt: Double, hmdOk: Boolean, is6T: Boolean) {
		val hy = tickHy
		// Angular velocities om_loc, om_w, om_ema, om_hf_deg, edge_diff_deg
		if (!prevRiValid) {
			prevRiValid = true
			System.arraycopy(curRi, 0, prevRi, 0, NUM_SLOTS * 9)
			omLoc.fill(0.0)
			omW.fill(0.0)
			omMagDeg.fill(0.0)
			omEma.fill(0.0)
			omHfDeg.fill(0.0)
			edgeDiffDeg.fill(0.0)
		} else {
			val invDt = 1.0 / dt
			val alphaOm = 1.0 - exp(-dt / 0.12)
			for (k in 0 until NUM_SLOTS) {
				val mOff = k * 9
				// dR = prevRi^T @ curRi; only skew components (2,1)-(1,2), (0,2)-(2,0), (1,0)-(0,1) needed
				val dR21 = prevRi[mOff + 2] * curRi[mOff + 1] + prevRi[mOff + 5] * curRi[mOff + 4] + prevRi[mOff + 8] * curRi[mOff + 7]
				val dR12 = prevRi[mOff + 1] * curRi[mOff + 2] + prevRi[mOff + 4] * curRi[mOff + 5] + prevRi[mOff + 7] * curRi[mOff + 8]
				val dR02 = prevRi[mOff + 0] * curRi[mOff + 2] + prevRi[mOff + 3] * curRi[mOff + 5] + prevRi[mOff + 6] * curRi[mOff + 8]
				val dR20 = prevRi[mOff + 2] * curRi[mOff + 0] + prevRi[mOff + 5] * curRi[mOff + 3] + prevRi[mOff + 8] * curRi[mOff + 6]
				val dR10 = prevRi[mOff + 1] * curRi[mOff + 0] + prevRi[mOff + 4] * curRi[mOff + 3] + prevRi[mOff + 7] * curRi[mOff + 6]
				val dR01 = prevRi[mOff + 0] * curRi[mOff + 1] + prevRi[mOff + 3] * curRi[mOff + 4] + prevRi[mOff + 6] * curRi[mOff + 7]

				val wxL = 0.5 * (dR21 - dR12) * invDt
				val wyL = 0.5 * (dR02 - dR20) * invDt
				val wzL = 0.5 * (dR10 - dR01) * invDt
				val vOff = k * 3
				omLoc[vOff + 0] = wxL
				omLoc[vOff + 1] = wyL
				omLoc[vOff + 2] = wzL

				omW[vOff + 0] = prevRi[mOff + 0] * wxL + prevRi[mOff + 1] * wyL + prevRi[mOff + 2] * wzL
				omW[vOff + 1] = prevRi[mOff + 3] * wxL + prevRi[mOff + 4] * wyL + prevRi[mOff + 5] * wzL
				omW[vOff + 2] = prevRi[mOff + 6] * wxL + prevRi[mOff + 7] * wyL + prevRi[mOff + 8] * wzL

				omMagDeg[k] = sqrt(wxL * wxL + wyL * wyL + wzL * wzL) * RAD_TO_DEG
				omEma[vOff + 0] += alphaOm * (wxL - omEma[vOff + 0])
				omEma[vOff + 1] += alphaOm * (wyL - omEma[vOff + 1])
				omEma[vOff + 2] += alphaOm * (wzL - omEma[vOff + 2])
				val hx = wxL - omEma[vOff + 0]
				val hyL = wyL - omEma[vOff + 1]
				val hz = wzL - omEma[vOff + 2]
				omHfDeg[k] = sqrt(hx * hx + hyL * hyL + hz * hz) * RAD_TO_DEG
			}
			System.arraycopy(curRi, 0, prevRi, 0, NUM_SLOTS * 9)

			// Edge angular-velocity jump min-neighbor
			for (k in 0 until NUM_SLOTS) {
				edgeDiffDeg[k] = computeMinEdgeDiffDeg(k, is6T)
			}
		}

		// 0.40 s lagged HMD velocities & yaw rates (only pushed when hmdOk)
		var vx = 0.0
		var vyH = 0.0
		var vz = 0.0
		var wHyDeg = 0.0
		var wHpDeg = 0.0
		if (hmdOk) {
			if (lagCount > 0) {
				var foundIdx = -1
				for (back in 0 until lagCount) {
					val idx = (lagPtr - 1 - back + LAG_CAP) % LAG_CAP
					val dtL = tCur - lagTime[idx]
					if (dtL >= 0.39) {
						if (dtL <= 1.0) foundIdx = idx
						break
					}
				}
				if (foundIdx >= 0) {
					val dtLag = max(1e-3, tCur - lagTime[foundIdx])
					vx = (hmdPosF[0] - lagPhX[foundIdx]) / dtLag
					vyH = (hmdPosF[1] - lagPhY[foundIdx]) / dtLag
					vz = (hmdPosF[2] - lagPhZ[foundIdx]) / dtLag
					wHyDeg = IkMath.wrapRad(hy - lagHy[foundIdx]) * RAD_TO_DEG / dtLag
					wHpDeg = IkMath.wrapRad(oy[0] - lagOy0[foundIdx]) * RAD_TO_DEG / dtLag
				}
			}
			lagTime[lagPtr] = tCur
			lagPhX[lagPtr] = hmdPosF[0]
			lagPhY[lagPtr] = hmdPosF[1]
			lagPhZ[lagPtr] = hmdPosF[2]
			lagHy[lagPtr] = hy
			lagOy0[lagPtr] = oy[0]
			lagPtr = (lagPtr + 1) % LAG_CAP
			if (lagCount < LAG_CAP) lagCount++
		}

		tickVyH = vyH
		tickWHyDeg = wHyDeg
		tickWHpDeg = wHpDeg
		tickSpd = hypot(vx, vz)
		tickWdir = atan2(-vx, -vz)

		// Per-tracker poke / disturbance / dropout cooldown (individual slot muting)
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) {
				pokeCooldownS[k] = 0.0
				continue
			}
			val limOm = if (k < 3) 175.0 else 520.0
			val limEdge = if (k < 3) 60.0 else 550.0
			val limHf = if (k < 3) 30.0 else 350.0
			val disturbedK = k9CouplingActive && k9SlotDisturbed9[k]
			if (!tkOk[k] || disturbedK || omMagDeg[k] > limOm || edgeDiffDeg[k] > limEdge || omHfDeg[k] > limHf) {
				pokeCooldownS[k] = 0.6
			} else if (pokeCooldownS[k] > 0.0) {
				pokeCooldownS[k] = max(0.0, pokeCooldownS[k] - dt)
			}
		}
	}

	private fun step50HzStandingHeightAndStepReanchor(tCur: Double, dt: Double, hmdOk: Boolean, is6T: Boolean): Double {
		val phX = tickPhX
		val phY = tickPhY
		val phZ = tickPhZ
		val hmdMovingNow = tickHmdMovingNow
		val spd = tickSpd

		// Strict upright standing height EMA
		var coreTrackersOk = true
		var minRyAll = 1.0
		var maxOmAll = 0.0
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) continue
			if (!tkOk[k]) {
				coreTrackersOk = false
				break
			}
			if (ry[k] < minRyAll) minRyAll = ry[k]
			if (omMagDeg[k] > maxOmAll) maxOmAll = omMagDeg[k]
		}
		val allOk = hmdOk && (resetCooldownS <= 0.0) && coreTrackersOk
		val sp = tickSharedPosture
		val hRatio: Double
		if (sp != null && sp.stepSeq > 0L) {
			yStandEma = sp.yStandM
			hasStandY = sp.yStandValid
			standInitSamples = sp.yStandSamples
			if (allOk && minRyAll > 0.86 && maxOmAll < 60.0 && hasStandY && !ahOffHead && phY >= yStandEma - 0.18 * expectedBodyHeightM) {
				lastUprightSec = tCur
			}
			hRatio = if (hasStandY) sp.hmdHeightRatio else 0.0
		} else {
			if (allOk && minRyAll > 0.86 && maxOmAll < 60.0) {
				if (!hasStandY) {
					if (phY.isFinite() && (phX * phX + phY * phY + phZ * phZ > 1e-6) && (phY > 0.25 || hmdMovingNow)) {
						yStandEma = phY
						hasStandY = true
						standInitSamples = 1
						lastUprightSec = tCur
					}
				} else if (phY >= yStandEma - 0.18 * expectedBodyHeightM) {
					if (!ahOffHead) {
						lastUprightSec = tCur
					}
					if (standInitSamples < 5 || (hmdMovingNow && !ahOffHead)) {
						val alphaY = 1.0 - exp(-dt / if (phY > yStandEma) 5.0 else 30.0)
						yStandEma += alphaY * (phY - yStandEma)
						if (standInitSamples < 1000) standInitSamples++
					}
				}
			}

			// Sustained step-shift re-anchor (mid-session playspace floor jump)
			if (hasStandY && abs(phY - yStandEma) > 0.18 * expectedBodyHeightM) {
				val strictUpright = coreTrackersOk &&
					ry[SLOT_HIP] > 0.88 &&
					ry[SLOT_CHEST] > 0.88 &&
					ry[SLOT_L_TH] > 0.85 &&
					ry[SLOT_R_TH] > 0.85 &&
					ry[SLOT_L_SH] > 0.78 &&
					ry[SLOT_R_SH] > 0.78
				val veryUpright = coreTrackersOk &&
					ry[SLOT_HIP] > 0.90 &&
					ry[SLOT_CHEST] > 0.90 &&
					(is6T || ry[SLOT_WAIST] > 0.90) &&
					ry[SLOT_L_TH] > 0.90 &&
					ry[SLOT_R_TH] > 0.90 &&
					ry[SLOT_L_SH] > 0.85 &&
					ry[SLOT_R_SH] > 0.85 &&
					maxOmAll < 60.0
				val phyOk = phY.isFinite() && (phX * phX + phY * phY + phZ * phZ > 1e-6)
				if (!strictUpright || ahOffHead || !hmdOk || resetCooldownS > 0.0 || !phyOk) {
					yStepDwellS = 0.0
					yStepFrozenS = 0.0
					yStepSumY = 0.0
					yStepCount = 0
				} else if (!hmdMovingNow) {
					yStepFrozenS += dt
					if (yStepFrozenS > 1.0) {
						yStepDwellS = 0.0
						yStepFrozenS = 0.0
						yStepSumY = 0.0
						yStepCount = 0
					}
				} else {
					yStepFrozenS = 0.0
					if (veryUpright) {
						if (yStepCount > 0) {
							val yStepMean = yStepSumY / yStepCount
							if (abs(phY - yStepMean) <= 0.12) {
								yStepSumY += phY
								yStepCount++
								yStepDwellS += dt
							} else {
								yStepSumY = phY
								yStepCount = 1
								yStepDwellS = dt
							}
						} else {
							yStepSumY = phY
							yStepCount = 1
							yStepDwellS = dt
						}
						if (yStepDwellS >= 2.5 && yStepCount > 0) {
							yStandEma = yStepSumY / yStepCount
							standInitSamples = max(standInitSamples, 10)
							lastUprightSec = tCur
							yStepDwellS = 0.0
							yStepFrozenS = 0.0
							yStepSumY = 0.0
							yStepCount = 0
						}
					}
				}
			} else {
				yStepDwellS = 0.0
				yStepFrozenS = 0.0
				yStepSumY = 0.0
				yStepCount = 0
			}

			hRatio = if (hasStandY) 1.0 - (yStandEma - phY) / expectedBodyHeightM else 0.0
		}
		tickRecentlyUpright = (tCur - lastUprightSec) <= 5.0

		var minRyTorsoTh = 1.0
		for (k in 0..4) {
			if (is6T && k == SLOT_WAIST) continue
			if (ry[k] < minRyTorsoTh) minRyTorsoTh = ry[k]
		}
		if (hmdOk &&
			hasStandY &&
			hRatio >= 0.55 &&
			ry[SLOT_L_SH] > 0.70 &&
			ry[SLOT_R_SH] > 0.70 &&
			(spd > 0.25 || minRyTorsoTh < COS_16)
		) {
			activeStandingSec += dt
		}
		return hRatio
	}

	private fun step50HzZone1Torso(tCur: Double, dt: Double, hmdOk: Boolean, hRatio: Double, is6T: Boolean) {
		val hy = tickHy
		val vyH = tickVyH
		val whAbs = abs(tickWHyDeg)
		val whpAbs = abs(tickWHpDeg)
		val spd = tickSpd
		val wdir = tickWdir
		val recentlyUpright = tickRecentlyUpright

		// --- ZONE 1A: Strict Torso Forward Bend (HMD <-> CHEST <-> WAIST <-> HIP) ---
		val shUpright = tkOk[SLOT_L_SH] && tkOk[SLOT_R_SH] && ry[SLOT_L_SH] > 0.84 && ry[SLOT_R_SH] > 0.84
		val thNotSeated = tkOk[SLOT_L_TH] && tkOk[SLOT_R_TH] && ry[SLOT_L_TH] > 0.45 && ry[SLOT_R_TH] > 0.45
		aTime[aPtr] = tCur
		val aSlotBase = aPtr * 3
		aValid[aSlotBase + 0] = false
		aValid[aSlotBase + 1] = false
		aValid[aSlotBase + 2] = false

		val torsoOk = hmdOk &&
			hasStandY &&
			recentlyUpright &&
			shUpright &&
			thNotSeated &&
			(k9LyingProb < 0.15) &&
			(resetCooldownS <= 0.0) &&
			(whAbs <= 30.0) &&
			(whpAbs <= 35.0) &&
			(hRatio in 0.52..0.87) &&
			tkOk[SLOT_HIP] &&
			tkOk[SLOT_CHEST]
		val strictBent = (ry[SLOT_HIP] < COS_HIP_BEND) &&
			(is6T || (tkOk[SLOT_WAIST] && ry[SLOT_WAIST] < COS_WA)) &&
			(ry[SLOT_CHEST] < COS_CH)
		if (torsoOk && strictBent) {
			val azCh = IkMath.wrapRad(atan2(-uxW[SLOT_CHEST], -uzW[SLOT_CHEST]) + ahAppliedYawDeg9[SLOT_CHEST] * DEG_TO_RAD + yawComp[SLOT_CHEST])
			val azHp = IkMath.wrapRad(atan2(-uxW[SLOT_HIP], -uzW[SLOT_HIP]) + ahAppliedYawDeg9[SLOT_HIP] * DEG_TO_RAD + yawComp[SLOT_HIP])
			val chHpAligned = abs(IkMath.wrapRad(azCh - azHp) * RAD_TO_DEG) <= 12.0
			val chHmdAligned = abs(IkMath.wrapRad(azCh - hy) * RAD_TO_DEG) <= 12.0
			val hpHmdAligned = abs(IkMath.wrapRad(azHp - hy) * RAD_TO_DEG) <= 12.0
			if (chHpAligned && chHmdAligned && hpHmdAligned) {
				for (k in 0..2) {
					if ((is6T && k == SLOT_WAIST) || slotOptical[k] || !slotAccelTrusted[k]) continue
					val thresh = if (k == SLOT_HIP) {
						COS_HIP_BEND
					} else if (k == SLOT_WAIST) {
						COS_WA
					} else {
						COS_CH
					}
					val azLimDeg = if (k == SLOT_WAIST) 20.0 else 12.0
					if (tkOk[k] && pokeCooldownS[k] <= 0.0 && omMagDeg[k] <= 150.0 && edgeDiffDeg[k] <= 55.0) {
						if (ry[k] > COS_82 && ry[k] < thresh) {
							val azK = IkMath.wrapRad(atan2(-uxW[k], -uzW[k]) + ahAppliedYawDeg9[k] * DEG_TO_RAD + yawComp[k])
							if (abs(IkMath.wrapRad(azK - hy) * RAD_TO_DEG) <= azLimDeg) {
								val idx = aSlotBase + k
								aVx[idx] = vOwnX[k]
								aVz[idx] = vOwnZ[k]
								aSin[idx] = sqrt(max(1e-4, 1.0 - ry[k] * ry[k]))
								aValid[idx] = true
							}
						}
					}
				}
			}
		}
		tickASlotBase = aSlotBase
		tickLatestAPtr = aPtr
		aPtr = (aPtr + 1) % WIN_A_CAP
		if (aCount < WIN_A_CAP) aCount++

		// --- ZONE 1B: Coupled Continuous Walking Torso Alignment (HIP, WAIST, CHEST) ---
		val dwFwd = abs(IkMath.wrapRad(wdir - hy) * RAD_TO_DEG)
		val dwBwd = abs(IkMath.wrapRad(wdir - (hy + PI)) * RAD_TO_DEG)
		val dwWalkMin = min(dwFwd, dwBwd)
		val walkTorsoBase = hmdOk &&
			hasStandY &&
			(resetCooldownS <= 0.0) &&
			(k9LyingProb < 0.15) &&
			!ahPausedPosture &&
			!ahSidewaysGaze &&
			(hRatio >= 0.82) &&
			(vyH >= -0.15) &&
			(vyH <= 0.20) &&
			(spd >= TORSO_WALK_SPD_MIN) &&
			(dwWalkMin <= TORSO_WALK_DIR_MAX_DEG) &&
			(whAbs <= TORSO_WALK_HEAD_RATE_MAX_DEG_S) &&
			(whpAbs <= TORSO_WALK_HIP_RATE_MAX_DEG_S) &&
			tkOk[SLOT_HIP] &&
			tkOk[SLOT_CHEST] &&
			(is6T || tkOk[SLOT_WAIST]) &&
			(ry[SLOT_HIP] >= 0.86) &&
			(ry[SLOT_CHEST] >= 0.86) &&
			(is6T || ry[SLOT_WAIST] >= 0.86)
		if (walkTorsoBase) {
			walkTorsoStreak += dt
		} else {
			walkTorsoStreak = max(0.0, walkTorsoStreak - 2.0 * dt)
		}
		twTime[twPtr] = tCur
		twDt[twPtr] = dt
		val twSlotBase = twPtr * 3
		for (k in 0..2) {
			if ((is6T && k == SLOT_WAIST) || slotOptical[k] || !slotAccelTrusted[k]) {
				twValid[twSlotBase + k] = false
				continue
			}
			val minInfo = if (k == SLOT_CHEST) 0.5 * IkDefaults.MIN_EDGE_INFO else IkDefaults.MIN_EDGE_INFO
			val svfSettled = ahCouplingActive &&
				ahCalLocked &&
				ahSvfBandOk &&
				(ahSvfNodeInfo9[k] >= minInfo) &&
				(abs(IkMath.wrapDeg(ahSvfObsDeg9[k] - ahAppliedYawDeg9[k])) <= TORSO_WALK_SVF_GAP_MAX_DEG)
			if (walkTorsoBase && walkTorsoStreak >= TORSO_WALK_STREAK_MIN_S && pokeCooldownS[k] <= 0.0 && svfSettled) {
				val resApp = IkMath.wrapRad(oy[k] + ahAppliedYawDeg9[k] * DEG_TO_RAD + yawComp[k] - hy)
				val resSvf = IkMath.wrapRad(oy[k] + ahSvfObsDeg9[k] * DEG_TO_RAD + yawComp[k] - hy)
				if (abs(resApp) <= 35.0 * DEG_TO_RAD && abs(resSvf) <= 35.0 * DEG_TO_RAD) {
					// Take the conservative common-sign magnitude between post-applied and post-SVF residuals
					// so sub-ramp (< 3.5 deg) world gyro drift not yet applied by AutoHeading never leaks into mounting.
					twRes[twSlotBase + k] = if (resApp * resSvf > 0.0) {
						val mag = min(abs(resApp), abs(resSvf))
						if (resApp >= 0.0) mag else -mag
					} else {
						0.0
					}
					twValid[twSlotBase + k] = true
				} else {
					twValid[twSlotBase + k] = false
				}
			} else {
				twValid[twSlotBase + k] = false
			}
		}
		tickDwFwd = dwFwd
		tickWalkTorsoBase = walkTorsoBase
		tickTwSlotBase = twSlotBase
		tickLatestTwPtr = twPtr
		twPtr = (twPtr + 1) % WIN_TW_CAP
		if (twCount < WIN_TW_CAP) twCount++
	}

	private fun step50HzZones23LegsAndEmaCommit(tCur: Double, dt: Double, hmdOk: Boolean, hRatio: Double, is6T: Boolean) {
		val acChY = tickAcChY
		val acChMag = tickAcChMag
		val vyH = tickVyH
		val whAbs = abs(tickWHyDeg)
		val whpAbs = abs(tickWHpDeg)
		val spd = tickSpd
		val wdir = tickWdir
		val dwHy = tickDwFwd
		val aSlotBase = tickASlotBase
		val twSlotBase = tickTwSlotBase

		// --- ZONES 2 & 3: Decoupled Normal Indoor Walk Leg Pairs ---
		val svfBand = (acChXzEma in 0.12..1.35) && (acChY <= 2.8) && (acChMag <= 3.5)
		val sharedWalkOk = hmdOk &&
			hasStandY &&
			(resetCooldownS <= 0.0) &&
			(k9LyingProb < 0.15) &&
			!ahPausedPosture &&
			(hRatio >= 0.80) &&
			(vyH in -0.12..0.20) &&
			svfBand &&
			tkOk[SLOT_HIP] &&
			tkOk[SLOT_CHEST] &&
			(ry[SLOT_HIP] >= 0.82) &&
			(ry[SLOT_CHEST] >= 0.80) &&
			(spd >= SPD_MIN) &&
			(dwHy <= 16.0) &&
			(whAbs <= 24.0) &&
			(whpAbs <= WHP_MAX_DEG_S)

		bTime[bPtr] = tCur
		bDt[bPtr] = dt
		val bSlotBase = bPtr * 4
		val bSignBase = bPtr * 2
		for (zIdx in 0..1) {
			val thK = if (zIdx == 0) SLOT_L_TH else SLOT_R_TH
			val shK = if (zIdx == 0) SLOT_L_SH else SLOT_R_SH
			val bTh = zIdx
			val bSh = zIdx + 2

			val thOkStep = sharedWalkOk && tkOk[thK] && (pokeCooldownS[thK] <= 0.0) && (ry[thK] >= 0.58)
			if (thOkStep) {
				walkStreakZone[zIdx] += dt
			} else if (whAbs <= 26.0 && dwHy <= 18.0 && spd >= max(0.35, SPD_MIN - 0.12)) {
				walkStreakZone[zIdx] = max(0.0, walkStreakZone[zIdx] - 2.0 * dt)
			} else {
				walkStreakZone[zIdx] = 0.0
				bValid[bSlotBase + bTh] = false
				bValid[bSlotBase + bSh] = false
			}

			bOmxSign[bSignBase + zIdx] = if (thOkStep) omLoc[thK * 3 + 0] else 0.0
			for (pairIdx in 0..1) {
				val k = if (pairIdx == 0) thK else shK
				val bIdx = if (pairIdx == 0) bTh else bSh
				val legClean = thOkStep &&
					tkOk[k] &&
					!slotOptical[k] &&
					slotAccelTrusted[k] &&
					(pokeCooldownS[k] <= 0.0) &&
					(pairIdx == 0 || ry[k] >= 0.65)
				val idx = bSlotBase + bIdx
				if (legClean) {
					bVownX[idx] = vOwnX[k]
					bVownZ[idx] = vOwnZ[k]
					val vOff = k * 3
					val wx = omLoc[vOff + 0]
					val wyL = omLoc[vOff + 1]
					val wz = omLoc[vOff + 2]
					bLocXx[idx] = wx * wx
					bLocXz[idx] = wx * wz
					bLocZz[idx] = wz * wz
					bLocYy[idx] = wyL * wyL
					val wwx = omW[vOff + 0]
					val wwz = omW[vOff + 2]
					bWxx[idx] = wwx * wwx
					bWxz[idx] = wwx * wwz
					bWzz[idx] = wwz * wwz
					bValid[idx] = true
				} else {
					bValid[idx] = false
				}
			}
		}
		bPtr = (bPtr + 1) % WIN_B_CAP
		if (bCount < WIN_B_CAP) bCount++

		val walkTorsoActive = tickWalkTorsoBase && (walkTorsoStreak >= TORSO_WALK_STREAK_MIN_S)
		for (k in 0..2) {
			lastSlotMountActive[k] = !(is6T && k == SLOT_WAIST) &&
				!slotOptical[k] &&
				slotAccelTrusted[k] &&
				(
					aValid[aSlotBase + k] ||
						twValid[twSlotBase + k] ||
						(walkTorsoActive && pokeCooldownS[k] <= 0.0)
					)
		}
		for (bIdx in 0..3) {
			lastSlotMountActive[3 + bIdx] = bValid[bSlotBase + bIdx]
		}

		var anyAccepted = false
		for (k in 0..2) {
			if (aValid[aSlotBase + k] || twValid[twSlotBase + k]) {
				anyAccepted = true
				break
			}
		}
		if (!anyAccepted) {
			for (bIdx in 0..3) {
				if (bValid[bSlotBase + bIdx]) {
					anyAccepted = true
					break
				}
			}
		}
		if (anyAccepted) {
			acceptedSec += dt
		}

		tickDt += dt
		if (tickDt >= DT_UPDATE_S - 1e-6) {
			val dtUpd = tickDt
			tickDt = 0.0
			runWindowUpdate(tCur, dtUpd, tickLatestAPtr, tickLatestTwPtr, wdir, is6T)
		}
	}

	private fun isSpineSolvedForSlot(k: Int, is6T: Boolean): Boolean {
		if (!strapCouplingActive) return true
		return when {
			is6T -> strapEdgeSolved9[IkDefaults.EDGE_HIP_CHEST_DIRECT]
			k == SLOT_HIP -> strapEdgeSolved9[0] || strapEdgeSolved9[IkDefaults.EDGE_HIP_CHEST_DIRECT]
			k == SLOT_WAIST -> strapEdgeSolved9[0] && strapEdgeSolved9[1]
			else -> strapEdgeSolved9[1] || strapEdgeSolved9[IkDefaults.EDGE_HIP_CHEST_DIRECT]
		}
	}

	private fun runWindowUpdate(
		tCur: Double,
		dtUpd: Double,
		latestAPtr: Int,
		latestTwPtr: Int,
		wdir: Double,
		is6T: Boolean,
	) {
		bObsValid.fill(false)
		zoneWorldAngValid.fill(false)

		for (zIdx in 0..1) {
			val thK = if (zIdx == 0) SLOT_L_TH else SLOT_R_TH
			val shK = if (zIdx == 0) SLOT_L_SH else SLOT_R_SH
			val bTh = zIdx
			val bSh = zIdx + 2

			var nTh = 0
			var durTh = 0.0
			for (ageIdx in 0 until bCount) {
				val slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
				if (tCur - bTime[slot] > WIN_B_HORIZON_S) break
				if (bValid[slot * 4 + bTh]) {
					nTh++
					durTh += bDt[slot]
				}
			}
			if (walkStreakZone[zIdx] < WALK_STREAK_LEG_MIN_S || durTh < LEG_MIN_DUR_S || nTh < LEG_MIN_SAMPLES) {
				continue
			}

			// Count sagittal velocity sign reversals in chronological order
			var reversals = 0
			var nonzeroCnt = 0
			var prevSign = 0
			val oldestOffset = bCount - 1
			for (step in oldestOffset downTo 0) {
				val slot = (bPtr - 1 - step + WIN_B_CAP) % WIN_B_CAP
				if (tCur - bTime[slot] > WIN_B_HORIZON_S) continue
				val v = bOmxSign[slot * 2 + zIdx]
				if (abs(v) >= 0.35) {
					val sgn = if (v > 0.0) 1 else -1
					if (nonzeroCnt > 0 && sgn != prevSign) {
						reversals++
					}
					prevSign = sgn
					nonzeroCnt++
				}
			}
			if (nonzeroCnt < 3 || reversals < 1) {
				continue
			}

			for (pairIdx in 0..1) {
				val k = if (pairIdx == 0) thK else shK
				val bIdx = if (pairIdx == 0) bTh else bSh
				if (pokeCooldownS[k] > 0.0) continue

				var nv = 0
				var durV = 0.0
				var sumXx = 0.0
				var sumXz = 0.0
				var sumZz = 0.0
				var sumYy = 0.0
				var sumVx = 0.0
				var sumVz = 0.0
				var sumWxx = 0.0
				var sumWxz = 0.0
				var sumWzz = 0.0
				for (ageIdx in 0 until bCount) {
					val slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
					if (tCur - bTime[slot] > WIN_B_HORIZON_S) break
					val idx = slot * 4 + bIdx
					if (!bValid[idx]) continue
					nv++
					durV += bDt[slot]
					sumXx += bLocXx[idx]
					sumXz += bLocXz[idx]
					sumZz += bLocZz[idx]
					sumYy += bLocYy[idx]
					sumVx += bVownX[idx]
					sumVz += bVownZ[idx]
					sumWxx += bWxx[idx]
					sumWxz += bWxz[idx]
					sumWzz += bWzz[idx]
				}
				if (durV < LEG_MIN_DUR_S || nv < LEG_MIN_SAMPLES) continue

				val invN = 1.0 / nv
				svd2x2Axis(sumXx * invN, sumXz * invN, sumZz * invN, svdOut4)
				var vxP = svdOut4[0]
				var vzP = svdOut4[1]
				val planOm = svdOut4[2]
				val l1Om = svdOut4[3]
				if (vxP < 0.0) {
					vxP = -vxP
					vzP = -vzP
				}
				val l1Sqrt = sqrt(max(0.0, l1Om))
				val minL1 = if (k == thK) L1_TH_MIN else L1_SH_MIN
				val wyRat = sqrt(max(0.0, sumYy * invN)) / max(1e-6, l1Sqrt)
				val maxWy = if (k == thK) 1.35 else 0.55
				if (planOm < PLAN_OM_MIN || l1Sqrt < minL1 || wyRat > maxWy) continue
				val angOm = atan2(vzP, vxP)

				val meanVx = sumVx * invN
				val meanVz = sumVz * invN
				var vSxx = 0.0
				var vSxz = 0.0
				var vSzz = 0.0
				for (ageIdx in 0 until bCount) {
					val slot = (bPtr - 1 - ageIdx + WIN_B_CAP) % WIN_B_CAP
					if (tCur - bTime[slot] > WIN_B_HORIZON_S) break
					val idx = slot * 4 + bIdx
					if (!bValid[idx]) continue
					val dx = bVownX[idx] - meanVx
					val dz = bVownZ[idx] - meanVz
					vSxx += dx * dx
					vSxz += dx * dz
					vSzz += dz * dz
				}
				svd2x2Axis(vSxx, vSxz, vSzz, svdOut4)
				var ux = svdOut4[0]
				var uz = svdOut4[1]
				val planV = svdOut4[2]
				val cOm = sin(angOm)
				val sOm = -cos(angOm)
				if (ux * cOm + uz * sOm < 0.0) {
					ux = -ux
					uz = -uz
				}
				if (planV < 2.2) continue
				val angVown = atan2(ux, -uz)
				if (abs(IkMath.wrapRad(angVown - angOm) * RAD_TO_DEG) > 12.0) continue

				val mRawLeg = IkMath.wrapRad(0.70 * angOm + 0.30 * angVown)
				if (abs(mRawLeg) > 40.0 * DEG_TO_RAD) continue

				svd2x2Axis(sumWxx * invN, sumWxz * invN, sumWzz * invN, svdOut4)
				var wvx = svdOut4[0]
				var wvz = svdOut4[1]
				val rx = cos(wdir)
				val rz = -sin(wdir)
				if (wvx * rx + wvz * rz < 0.0) {
					wvx = -wvx
					wvz = -wvz
				}
				zoneWorldAng[k] = atan2(wvz, wvx)
				zoneWorldAngValid[k] = true

				val dbUse = if (k == thK) DB_TH_DEG else DB_SH_DEG
				val mEff = rampDeadbandRad(mRawLeg, dbUse, DEADBAND_RAMP_DEG)
				val planCap = min(planOm * planOm, 25.0)
				val sigB = (3.8 * DEG_TO_RAD) * sqrt(6.0 / planCap)
				bObsVal[k] = mEff
				bObsSig[k] = sigB
				bObsValid[k] = true
			}

			if (bObsValid[shK]) {
				if (!zoneWorldAngValid[thK] ||
					!zoneWorldAngValid[shK] ||
					abs(IkMath.wrapRad(zoneWorldAng[shK] - zoneWorldAng[thK]) * RAD_TO_DEG) > D_SWING_MAX_DEG
				) {
					bObsValid[shK] = false
				}
			}
		}

		// Per-slot Kalman + robust Cauchy + gentle slew update
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) continue
			if (slotOptical[k]) {
				mEst[k] = 0.0
				mOnlineHat[k] = 0.0
				mHat[k] = 0.0
				evidenceS[k] = 0.0
				cachedMountRad[k] = Float.NaN
				yawComp[k] = 0.0
				cachedCompRad[k] = Float.NaN
				cachedCompW[k] = 1f
				cachedCompY[k] = 0f
				continue
			}
			if (!slotAccelTrusted[k]) continue
			var hasObs = false
			var mObs = 0.0
			var sigRad = 0.0
			var anyAForK = false
			var slewDegS = NORMAL_SLEW_DEG_S
			var minEvReq = LEG_MIN_EV_S

			if (k < 3) {
				if (aValid[latestAPtr * 3 + k]) {
					var nA = 0
					var sxx = 0.0
					var sxz = 0.0
					var szz = 0.0
					var sumX = 0.0
					var sumZ = 0.0
					var sumSin = 0.0
					for (ageIdx in 0 until aCount) {
						val slot = (aPtr - 1 - ageIdx + WIN_A_CAP) % WIN_A_CAP
						if (tCur - aTime[slot] > WIN_A_HORIZON_S) break
						val idx = slot * 3 + k
						if (!aValid[idx]) continue
						anyAForK = true
						val ax = aVx[idx]
						val az = aVz[idx]
						nA++
						sxx += ax * ax
						sxz += ax * az
						szz += az * az
						sumX += ax
						sumZ += az
						sumSin += aSin[idx]
					}
					if (nA >= 4) {
						svd2x2Axis(sxx, sxz, szz, svdOut4)
						var vxA = svdOut4[0]
						var vzA = svdOut4[1]
						val planA = svdOut4[2]
						val mxA = sumX / nA
						val mzA = sumZ / nA
						if (mxA * vxA + mzA * vzA < 0.0) {
							vxA = -vxA
							vzA = -vzA
						}
						if (planA >= 2.5 && hypot(mxA, mzA) >= 0.20) {
							val mA = atan2(vxA, -vzA)
							if (abs(mA) <= 40.0 * DEG_TO_RAD) {
								val meanSin = sumSin / nA
								val baseSigDeg = if (meanSin >= 0.5) 2.0 else 3.0
								sigRad = (baseSigDeg * DEG_TO_RAD) / max(0.40, meanSin)
								mObs = mA
								hasObs = true
								slewDegS = NORMAL_SLEW_DEG_S
								minEvReq = TORSO_MIN_EV_S
							}
						}
					}
				} else if (twValid[latestTwPtr * 3 + k]) {
					var nTw = 0
					var durTw = 0.0
					for (ageIdx in 0 until twCount) {
						val slot = (twPtr - 1 - ageIdx + WIN_TW_CAP) % WIN_TW_CAP
						if (tCur - twTime[slot] > WIN_TW_HORIZON_S) break
						val idx = slot * 3 + k
						if (!twValid[idx]) continue
						twSortBuf[nTw++] = twRes[idx]
						durTw += twDt[slot]
					}
					if (nTw >= TORSO_WALK_MIN_SAMPLES && durTw >= TORSO_WALK_MIN_DUR_S) {
						Arrays.sort(twSortBuf, 0, nTw)
						val med = twSortBuf[nTw / 2]
						val q25 = twSortBuf[nTw / 4]
						val q75 = twSortBuf[(3 * nTw) / 4]
						val iqrDeg = (q75 - q25) * RAD_TO_DEG
						if (iqrDeg <= TORSO_WALK_IQR_MAX_DEG && abs(med) <= 32.0 * DEG_TO_RAD) {
							mObs = rampDeadbandRad(med, TORSO_WALK_DEADBAND_DEG, TORSO_WALK_DEADBAND_RAMP_DEG)
							sigRad = (3.2 + 0.4 * iqrDeg) * DEG_TO_RAD
							hasObs = true
							slewDegS = if (isSpineSolvedForSlot(k, is6T)) TORSO_WALK_SLEW_DEG_S else 1.0
							minEvReq = TORSO_WALK_MIN_EV_S
						}
					}
				}
			} else if (bObsValid[k]) {
				mObs = bObsVal[k]
				sigRad = bObsSig[k]
				hasObs = true
				slewDegS = NORMAL_SLEW_DEG_S
				minEvReq = LEG_MIN_EV_S
			}

			if (!hasObs) {
				slipAccumS[k] = max(0.0, slipAccumS[k] - 0.5 * dtUpd)
				if (slipActive[k] && abs(IkMath.wrapRad(mEst[k] - mOnlineHat[k])) < 1.5 * DEG_TO_RAD) {
					slipActive[k] = false
				}
				continue
			}

			val innov = IkMath.wrapRad(mObs - mEst[k])
			if (abs(innov) > 6.0 * DEG_TO_RAD && evidenceS[k] >= 1.0) {
				val sgn = if (innov > 0.0) 1.0 else -1.0
				slipAccumS[k] = if (sgn * slipDir[k] >= 0.0) slipAccumS[k] + dtUpd else dtUpd
				slipDir[k] = sgn
				if (slipAccumS[k] >= 1.8) {
					slipActive[k] = true
					stateVar[k] = max(stateVar[k], SLIP_VAR)
				}
			} else {
				slipAccumS[k] = max(0.0, slipAccumS[k] - dtUpd)
			}

			val rScale = (if (slipActive[k]) 35.0 else 10.0) * DEG_TO_RAD
			val ratio = innov / rScale
			val rob = 1.0 / (1.0 + ratio * ratio)
			val rVar = (sigRad * sigRad) / max(rob, 0.05)
			val qProc = (0.6 * DEG_TO_RAD) * (0.6 * DEG_TO_RAD) * dtUpd
			val pPred = stateVar[k] + qProc
			val kGain = pPred / (pPred + rVar)
			mEst[k] = IkMath.wrapRad(mEst[k] + kGain * innov).coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
			stateVar[k] = (1.0 - kGain) * pPred
			evidenceS[k] += dtUpd

			val minEv = if (k < 3 && anyAForK) TORSO_MIN_EV_S else minEvReq
			if (evidenceS[k] >= minEv) {
				val rateDeg = if (slipActive[k]) max(slewDegS, SLIP_SLEW_DEG_S) else slewDegS
				val stepLim = (rateDeg * DEG_TO_RAD) * dtUpd
				val errS = IkMath.wrapRad(mEst[k] - mOnlineHat[k])
				val nextHat = if (abs(errS) <= stepLim) {
					mEst[k]
				} else {
					mOnlineHat[k] + stepLim * (if (errS > 0.0) 1.0 else -1.0)
				}
				mOnlineHat[k] = nextHat.coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
				if (!bgMountHasApplied[k]) {
					mHat[k] = mOnlineHat[k]
				}
				if (slipActive[k] && abs(IkMath.wrapRad(mEst[k] - mOnlineHat[k])) < 1.5 * DEG_TO_RAD) {
					slipActive[k] = false
					slipAccumS[k] = 0.0
				}
			}
		}

		val cb = persistCallback
		if (cb != null && (tCur - lastPersistSec) >= PERSIST_MIN_INTERVAL_S) {
			var maxDelta = 0.0
			var maxCur = 0.0
			for (k in 0 until NUM_SLOTS) {
				val deg = mHat[k] * RAD_TO_DEG
				persistSnapshotBuf[k] = deg
				maxDelta = max(maxDelta, abs(deg - lastPersistedDeg[k]))
				maxCur = max(maxCur, abs(deg))
			}
			if (maxCur >= PERSIST_MIN_DELTA_DEG && maxDelta >= PERSIST_MIN_DELTA_DEG) {
				System.arraycopy(persistSnapshotBuf, 0, lastPersistedDeg, 0, NUM_SLOTS)
				lastPersistSec = tCur
				cb.invoke(persistSnapshotBuf)
			}
		}
	}

	/**
	 * Clears background mounting fusion state cleanly (e.g. when BackgroundReferenceEstimator is toggled OFF),
	 * reverting final applied offsets directly to decoupled causal [mOnlineHat].
	 */
	@Synchronized
	fun clearBackgroundState() {
		hasBgMountActive = false
		lastSlotMountActive.fill(false)
		bgMountHasApplied.fill(false)
		System.arraycopy(mOnlineHat, 0, mHat, 0, NUM_SLOTS)
		cachedMountRad.fill(Float.NaN)
	}

	@Synchronized
	internal fun setBgActiveGateForTest(
		active7: BooleanArray,
		pausedPosture: Boolean = false,
		lyingProb: Double = 0.0,
		offHead: Boolean = false,
	) {
		for (k in 0 until NUM_SLOTS) {
			lastSlotMountActive[k] = k < active7.size && active7[k]
		}
		ahPausedPosture = pausedPosture
		k9LyingProb = lyingProb
		ahOffHead = offHead
	}

	/**
	 * Circular Fisher fusion of [BackgroundReferenceEstimator] mounting offsets (`slots 0..6`, Cue A/C/B ONLY)
	 * with decoupled causal [mOnlineHat], slewed smoothly at `<= 1.0 deg/s` (`0 B/tick`).
	 * Guarantees `0.000 deg` pull whenever `mountFisher[k] <= 0.0`, `mountEpoch` mismatches, or
	 * (when [gateOnActiveMotion] is true) posture/slot mounting is currently unobservable.
	 */
	@JvmOverloads
	@Synchronized
	fun applyBackgroundMountEstimate(
		bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult?,
		dtS: Double,
		gateOnActiveMotion: Boolean = false,
	): Boolean {
		if (!enabled || !bgMountFusionEnabled || !dtS.isFinite() || dtS <= 0.0) return false
		if (bgRes == null || !bgRes.valid || bgRes.mountEpoch != currentMountEpoch) {
			hasBgMountActive = false
			return false
		}
		if (gateOnActiveMotion && (ahPausedPosture || ahOffHead || resetCooldownS > 0.0 || k9LyingProb >= 0.15)) {
			return false
		}
		val dtClamped = dtS.coerceIn(0.0, 0.25)
		val stepLim = (1.0 * DEG_TO_RAD) * dtClamped
		var anyBgFisher = false
		for (k in 0 until NUM_SLOTS) {
			if (slotOptical[k]) {
				mEst[k] = 0.0
				mOnlineHat[k] = 0.0
				mHat[k] = 0.0
				cachedMountRad[k] = Float.NaN
				yawComp[k] = 0.0
				cachedCompRad[k] = Float.NaN
				cachedCompW[k] = 1f
				cachedCompY[k] = 0f
				continue
			}
			if (!slotAccelTrusted[k]) continue
			if (gateOnActiveMotion && !lastSlotMountActive[k]) continue
			val fBg = bgRes.mountFisher[k]
			val mBgDeg = bgRes.mBgDeg[k]
			val mOn = mOnlineHat[k]
			val mTarget: Double
			val hasPositiveFisher = fBg.isFinite() && fBg > 0.0 && mBgDeg.isFinite()
			if (!hasPositiveFisher) {
				if (bgMountHasApplied[k]) continue
				mTarget = mOn
				if (abs(mHat[k] - mOn) <= 1e-12) continue
			} else {
				anyBgFisher = true
				val mBgRad = mBgDeg.coerceIn(-MAX_OFFSET_DEG, MAX_OFFSET_DEG) * DEG_TO_RAD
				val fLive = if (abs(mOn * RAD_TO_DEG) > 0.05 || evidenceS[k] >= LEG_MIN_EV_S) 4000.0 else 1000.0
				val num = fLive * sin(mOn) + fBg * sin(mBgRad)
				val den = fLive * cos(mOn) + fBg * cos(mBgRad)
				mTarget = if (num * num + den * den > 1e-12) {
					atan2(num, den).coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
				} else {
					mOn
				}
			}
			val err = IkMath.wrapRad(mTarget - mHat[k])
			val next = if (abs(err) <= stepLim) {
				mTarget
			} else {
				mHat[k] + stepLim * (if (err > 0.0) 1.0 else -1.0)
			}
			mHat[k] = next.coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
			if (hasPositiveFisher) {
				bgMountHasApplied[k] = true
			}
		}
		if (anyBgFisher) {
			hasBgMountActive = true
		}
		return anyBgFisher
	}

	/**
	 * Returns cached unit quaternion representing `R_y(-m_hat[slot])` for downstream bone rotation.
	 * Returns [Quaternion.IDENTITY] when disabled, out of range, or `|m_hat| <= 1e-5 rad`.
	 */
	@Synchronized
	fun getMountQuat(slot: Int): Quaternion {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return Quaternion.IDENTITY
		val rad = (-mHat[slot]).toFloat()
		if (abs(rad) <= 1e-5f) return Quaternion.IDENTITY
		if (rad != cachedMountRad[slot]) {
			cachedMountRad[slot] = rad
			val h = 0.5 * rad
			cachedMountW[slot] = cos(h).toFloat()
			cachedMountY[slot] = sin(h).toFloat()
		}
		return Quaternion(cachedMountW[slot], 0f, cachedMountY[slot], 0f)
	}

	/**
	 * Zero-allocation primitive snapshot of cached right-side local-Y mounting quaternions `(w, y)`
	 * for slots `0..6`. Returns a bitmask where bit `s` is set iff slot `s` has a non-identity mount.
	 */
	@Synchronized
	internal fun copyMountSinCos7(outW7: FloatArray, outY7: FloatArray): Int {
		if (!enabled) {
			for (s in 0 until NUM_SLOTS) {
				outW7[s] = 1f
				outY7[s] = 0f
			}
			return 0
		}
		var nonZeroMask = 0
		for (s in 0 until NUM_SLOTS) {
			val rad = if (slotOptical[s]) 0f else (-mHat[s]).toFloat()
			if (abs(rad) <= 1e-5f) {
				outW7[s] = 1f
				outY7[s] = 0f
			} else {
				if (rad != cachedMountRad[s]) {
					cachedMountRad[s] = rad
					val h = 0.5 * rad
					cachedMountW[s] = cos(h).toFloat()
					cachedMountY[s] = sin(h).toFloat()
				}
				outW7[s] = cachedMountW[s]
				outY7[s] = cachedMountY[s]
				nonZeroMask = nonZeroMask or (1 shl s)
			}
		}
		return nonZeroMask
	}

	@Synchronized
	fun getCompQuat(slot: Int): Quaternion {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return Quaternion.IDENTITY
		val rad = yawComp[slot].toFloat()
		if (abs(rad) <= 1e-5f) return Quaternion.IDENTITY
		if (rad != cachedCompRad[slot]) {
			cachedCompRad[slot] = rad
			val h = 0.5 * rad
			cachedCompW[slot] = cos(h).toFloat()
			cachedCompY[slot] = sin(h).toFloat()
		}
		return Quaternion(cachedCompW[slot], 0f, cachedCompY[slot], 0f)
	}

	/**
	 * Strictly downstream left/right local-Y application onto direct tracker-driven bones
	 * (`q_out = q_y(+yawComp) * q_bone * q_y(-m_hat)`), using `Bone.setRotationRaw` only (`0.000000 mm` bone stretch).
	 * Called AFTER `AutoHeadingRecovery.applyDownstreamBonesOnly` and BEFORE
	 * `HighDisturbanceTrackerFilter.update` and `HumanSkeleton.recomputeExtendedModelsPostAutoHeading`.
	 */
	@Synchronized
	fun applyDownstreamToBones(skeleton: HumanSkeleton): Boolean {
		if (!enabled || skeleton.getPauseTracking()) return false
		var anyNonZero = false
		for (k in 0 until NUM_SLOTS) {
			if (!slotOptical[k] && (abs(mHat[k]) > 1e-5 || abs(yawComp[k]) > 1e-5)) {
				anyNonZero = true
				break
			}
		}
		if (!anyNonZero) return false

		val hip = skeleton.hipTracker
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker
		val upperChest = skeleton.upperChestTracker
		val hipLive = IkDefaults.liveTracker(hip)
		val waistLive = IkDefaults.liveTracker(waist)
		val hasSeparateWaist = (hipLive != null && waistLive != null)

		// 0: HIP / pelvis (matches HumanSkeleton.updateSpineTransforms priority: hip -> waist -> chest -> upperChest)
		val hipDriver = hipLive ?: waistLive ?: hip ?: waist ?: chest ?: upperChest
		val hipOutSlot = when {
			hip != null -> SLOT_HIP
			waist != null -> SLOT_HIP
			chest != null -> SLOT_CHEST
			upperChest != null -> SLOT_CHEST
			else -> -1
		}
		val hipOk = hipOutSlot >= 0 && hipDriver != null && !IkDefaults.isExternal6DofOptical(hipDriver)
		val qHipR = if (hipOk) getMountQuat(hipOutSlot) else Quaternion.IDENTITY
		val qHipL = if (hipOk) getCompQuat(hipOutSlot) else Quaternion.IDENTITY
		if (qHipL != Quaternion.IDENTITY || qHipR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.hipBone, qHipL, qHipR)
			rotateBoneLeftRightY(skeleton.hipTrackerBone, qHipL, qHipR)
			rotateBoneLeftRightY(skeleton.leftHipBone, qHipL, qHipR)
			rotateBoneLeftRightY(skeleton.rightHipBone, qHipL, qHipR)
		}

		// 1: WAIST (matches HumanSkeleton.updateSpineTransforms priority: waist -> chest -> hip -> upperChest)
		val waistDriver = if (hasSeparateWaist) waist else (hipLive ?: waist ?: chest ?: hip ?: upperChest)
		val waistSlot = when {
			hasSeparateWaist -> SLOT_WAIST
			waist != null -> SLOT_HIP
			chest != null -> SLOT_CHEST
			hip != null -> SLOT_HIP
			upperChest != null -> SLOT_CHEST
			else -> -1
		}
		val waistOk = waistSlot >= 0 && waistDriver != null && !IkDefaults.isExternal6DofOptical(waistDriver)
		val qWaistR = if (waistOk) getMountQuat(waistSlot) else Quaternion.IDENTITY
		val qWaistL = if (waistOk) getCompQuat(waistSlot) else Quaternion.IDENTITY
		if (qWaistL != Quaternion.IDENTITY || qWaistR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.waistBone, qWaistL, qWaistR)
		}

		// 2: CHEST / UPPER CHEST
		val chestDriver = chest ?: upperChest
		val chestOk = chestDriver != null && !IkDefaults.isExternal6DofOptical(chestDriver)
		val qChestR = if (chestOk) getMountQuat(SLOT_CHEST) else Quaternion.IDENTITY
		val qChestL = if (chestOk) getCompQuat(SLOT_CHEST) else Quaternion.IDENTITY
		if (qChestL != Quaternion.IDENTITY || qChestR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.chestBone, qChestL, qChestR)
			val slot2DrivesUpperChest = (upperChest == null || chest == null)
			if (slot2DrivesUpperChest) {
				rotateBoneLeftRightY(skeleton.upperChestBone, qChestL, qChestR)
				rotateBoneLeftRightY(skeleton.chestTrackerBone, qChestL, qChestR)
				skeleton.syncUpperChestDerivedArmBonesFromUpperChest()
			}
		}

		// 3, 4: L_TH, R_TH
		val lTh = skeleton.leftUpperLegTracker
		val lThOk = lTh != null && !IkDefaults.isExternal6DofOptical(lTh)
		val qLthR = if (lThOk) getMountQuat(SLOT_L_TH) else Quaternion.IDENTITY
		val qLthL = if (lThOk) getCompQuat(SLOT_L_TH) else Quaternion.IDENTITY
		if (qLthL != Quaternion.IDENTITY || qLthR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.leftUpperLegBone, qLthL, qLthR)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = true)) {
				rotateBoneLeftRightY(skeleton.leftKneeTrackerBone, qLthL, qLthR)
			}
		}
		val rTh = skeleton.rightUpperLegTracker
		val rThOk = rTh != null && !IkDefaults.isExternal6DofOptical(rTh)
		val qRthR = if (rThOk) getMountQuat(SLOT_R_TH) else Quaternion.IDENTITY
		val qRthL = if (rThOk) getCompQuat(SLOT_R_TH) else Quaternion.IDENTITY
		if (qRthL != Quaternion.IDENTITY || qRthR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.rightUpperLegBone, qRthL, qRthR)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = false)) {
				rotateBoneLeftRightY(skeleton.rightKneeTrackerBone, qRthL, qRthR)
			}
		}

		// 5, 6: L_SH, R_SH (+ foot when no dedicated foot tracker)
		val lSh = skeleton.leftLowerLegTracker
		val lShOk = lSh != null && !IkDefaults.isExternal6DofOptical(lSh)
		val qLshR = if (lShOk) getMountQuat(SLOT_L_SH) else Quaternion.IDENTITY
		val qLshL = if (lShOk) getCompQuat(SLOT_L_SH) else Quaternion.IDENTITY
		if (qLshL != Quaternion.IDENTITY || qLshR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.leftLowerLegBone, qLshL, qLshR)
			if (skeleton.leftFootTracker == null) {
				rotateBoneLeftRightY(skeleton.leftFootBone, qLshL, qLshR)
				rotateBoneLeftRightY(skeleton.leftFootTrackerBone, qLshL, qLshR)
			}
		}
		val rSh = skeleton.rightLowerLegTracker
		val rShOk = rSh != null && !IkDefaults.isExternal6DofOptical(rSh)
		val qRshR = if (rShOk) getMountQuat(SLOT_R_SH) else Quaternion.IDENTITY
		val qRshL = if (rShOk) getCompQuat(SLOT_R_SH) else Quaternion.IDENTITY
		if (qRshL != Quaternion.IDENTITY || qRshR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.rightLowerLegBone, qRshL, qRshR)
			if (skeleton.rightFootTracker == null) {
				rotateBoneLeftRightY(skeleton.rightFootBone, qRshL, qRshR)
				rotateBoneLeftRightY(skeleton.rightFootTrackerBone, qRshL, qRshR)
			}
		}

		return true
	}

	private fun rotateBoneLeftRightY(bone: Bone, qLeft: Quaternion, qRight: Quaternion) {
		val hasL = qLeft != Quaternion.IDENTITY
		val hasR = qRight != Quaternion.IDENTITY
		if (!hasL && !hasR) return
		val qLocal = bone.getLocalRotation()
		if (!hasR) {
			bone.setRotationRaw((qLeft * qLocal).unit())
			return
		}
		val rotOff = bone.rotationOffset
		val qWorld = if (rotOff == Quaternion.IDENTITY) qLocal else (qLocal * rotOff.inv()).unit()
		var qCorrected = (qWorld * qRight).unit()
		if (hasL) {
			qCorrected = (qLeft * qCorrected).unit()
		}
		val qOut = if (rotOff == Quaternion.IDENTITY) qCorrected else (qCorrected * rotOff).unit()
		bone.setRotationRaw(qOut)
	}

	internal fun getYStandEmaForTest(): Double = yStandEma

	internal fun getAhOffHeadForTest(): Boolean = ahOffHead

	internal fun setOffsetsDegForTest(deg7: FloatArray) {
		val n = min(NUM_SLOTS, deg7.size)
		for (k in 0 until n) {
			val rad = (deg7[k].toDouble() * DEG_TO_RAD).coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
			mHat[k] = rad
			mOnlineHat[k] = rad
			mEst[k] = rad
			cachedMountRad[k] = Float.NaN
			yawComp[k] = 0.0
			cachedCompRad[k] = Float.NaN
			cachedCompW[k] = 1f
			cachedCompY[k] = 0f
		}
	}

	private fun computeMinEdgeDiffDeg(k: Int, is6T: Boolean): Double {
		val vOff = k * 3
		val wx = omW[vOff + 0]
		val wy = omW[vOff + 1]
		val wz = omW[vOff + 2]
		var minDiff = Double.MAX_VALUE
		when (k) {
			SLOT_HIP -> {
				val torsoNbr = if (is6T) SLOT_CHEST else SLOT_WAIST
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, torsoNbr))
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_L_TH))
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_R_TH))
			}

			SLOT_WAIST -> {
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_HIP))
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_CHEST))
			}

			SLOT_CHEST -> {
				val lowerNbr = if (is6T) SLOT_HIP else SLOT_WAIST
				minDiff = vec3DiffDeg(wx, wy, wz, lowerNbr)
			}

			SLOT_L_TH -> {
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_HIP))
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_L_SH))
			}

			SLOT_R_TH -> {
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_HIP))
				minDiff = min(minDiff, vec3DiffDeg(wx, wy, wz, SLOT_R_SH))
			}

			SLOT_L_SH -> minDiff = vec3DiffDeg(wx, wy, wz, SLOT_L_TH)

			SLOT_R_SH -> minDiff = vec3DiffDeg(wx, wy, wz, SLOT_R_TH)
		}
		return if (minDiff == Double.MAX_VALUE) 0.0 else minDiff
	}

	private fun vec3DiffDeg(wx: Double, wy: Double, wz: Double, nb: Int): Double {
		val nOff = nb * 3
		val dx = wx - omW[nOff + 0]
		val dy = wy - omW[nOff + 1]
		val dz = wz - omW[nOff + 2]
		return sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
	}

	private fun stepSvf4Vec3(
		x0: Double,
		x1: Double,
		x2: Double,
		dtRaw: Double,
		fc: Double,
		s1: DoubleArray,
		s2: DoubleArray,
		out3: DoubleArray,
	) {
		val dt = dtRaw.coerceIn(1e-3, 0.05)
		val w = PI * min(fc, 0.4 / dt) * dt
		val g = tan(w)
		var y0 = x0
		var y1 = x1
		var y2 = x2
		for (stage in 0..1) {
			val qVal = if (stage == 0) SVF_Q1 else SVF_Q2
			val k = 1.0 / qVal
			val a1 = 1.0 / (1.0 + g * (g + k))
			val a2 = g * a1
			val a3 = g * a2
			val o = stage * 3

			val v30 = y0 - s2[o + 0]
			val v10 = a1 * s1[o + 0] + a2 * v30
			val v20 = s2[o + 0] + a2 * s1[o + 0] + a3 * v30
			s1[o + 0] = 2.0 * v10 - s1[o + 0]
			s2[o + 0] = 2.0 * v20 - s2[o + 0]
			y0 = v20

			val v31 = y1 - s2[o + 1]
			val v11 = a1 * s1[o + 1] + a2 * v31
			val v21 = s2[o + 1] + a2 * s1[o + 1] + a3 * v31
			s1[o + 1] = 2.0 * v11 - s1[o + 1]
			s2[o + 1] = 2.0 * v21 - s2[o + 1]
			y1 = v21

			val v32 = y2 - s2[o + 2]
			val v12 = a1 * s1[o + 2] + a2 * v32
			val v22 = s2[o + 2] + a2 * s1[o + 2] + a3 * v32
			s1[o + 2] = 2.0 * v12 - s1[o + 2]
			s2[o + 2] = 2.0 * v22 - s2[o + 2]
			y2 = v22
		}
		out3[0] = y0
		out3[1] = y1
		out3[2] = y2
	}

	internal fun hmdYawRadFromMat3(r: DoubleArray): Double = IkMath.hmdYawRadFromMat3(r, 0)

	private fun svd2x2Axis(sxx: Double, sxz: Double, szz: Double, out4: DoubleArray) = IkMath.svd2x2MountAxisInto(sxx, sxz, szz, out4)

	private fun rampDeadbandRad(mRaw: Double, dbDeg: Double, widthDeg: Double = DEADBAND_RAMP_DEG): Double = IkMath.rampDeadbandRad(mRaw, dbDeg, widthDeg)
}

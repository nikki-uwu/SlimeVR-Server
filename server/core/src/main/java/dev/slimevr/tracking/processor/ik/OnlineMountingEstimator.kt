package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import io.github.axisangles.ktmath.Quaternion
import java.util.Arrays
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
 * Clean-room causal online mounting-angle adaptation filter (`alpha/v2`) for the 7 lower-body
 * and torso slots: `0=HIP, 1=WAIST, 2=CHEST, 3=L_TH, 4=R_TH, 5=L_SH, 6=R_SH`.
 *
 * Strictly non-feedback, zero-stretch, and zero per-tick heap allocations:
 * - Consumes mandatory [FrontEndSignalBus] and [PostureAndStandingState] via [stepFromBus],
 *   coupled to pre-BgRef [HeadingActuator.getOnlineAppliedYawDeg].
 * - Preserves `B2.2` filter separation: owns its own 50 Hz 4th-order Butterworth Cytomic TPT-SVF
 *   state (4.2 Hz CHEST accel with WAIST -> HIP fallback; 3.0 Hz HMD position with DC steady-state
 *   init and outage reset), delegating stateless math to [DspFilters.stepButter4TptVec3].
 * - Routes `Event C` `om_yaw_comp` and `m_hat` through [YawGaugeLedger] as single authority,
 *   applying exact downstream conjugation `R_y(+yawComp) * R_adj * R_y(-m_hat)` via `Bone.setRotationRaw`.
 * - Upper arms (`slots 7..8`) are permanently excluded (unobservable without forearm/wrist trackers).
 */
class OnlineMountingEstimator @JvmOverloads constructor(
	val yawGaugeLedger: YawGaugeLedger = YawGaugeLedger(),
) {

	companion object {
		const val NUM_SLOTS = 7
		const val SLOT_HIP = 0
		const val SLOT_WAIST = 1
		const val SLOT_CHEST = 2
		const val SLOT_L_TH = 3
		const val SLOT_R_TH = 4
		const val SLOT_L_SH = 5
		const val SLOT_R_SH = 6

		private const val PERIOD_NS = 20_000_000L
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
		private const val L1_SWING_REF_MIN = 0.70
		private const val SLEW_ACTIVE_SPD_MIN = 0.25
		private const val SLEW_ACTIVE_OM_MIN_DEG = 20.0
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

		const val SVF_CHEST_FC = 4.2
		const val SVF_HMD_FC = 3.0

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

		private fun isValidRotMat(r: DoubleArray, off: Int): Boolean {
			if (off < 0 || off + 9 > r.size) return false
			for (i in 0 until 9) {
				if (!r[off + i].isFinite()) return false
			}
			return r[off + 2] != 0.0 || r[off + 5] != 0.0 || r[off + 8] != 0.0
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var calibratedMountingMode: Boolean = false
		private set

	@Synchronized
	fun setCalibratedMountingMode(calibrated: Boolean) {
		if (calibratedMountingMode == calibrated) return
		calibratedMountingMode = calibrated
		if (calibrated) {
			slipAccumS.fill(0.0)
			slipDir.fill(0.0)
			slipActive.fill(false)
			clearSignalBuffers()
		}
	}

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

	// Per-slot Kalman & servo state
	private val mEst = DoubleArray(NUM_SLOTS)
	private val stateVar = DoubleArray(NUM_SLOTS) { INIT_VAR }
	private val mHat = DoubleArray(NUM_SLOTS)
	private val evidenceS = DoubleArray(NUM_SLOTS)
	private val slipAccumS = DoubleArray(NUM_SLOTS)
	private val slipDir = DoubleArray(NUM_SLOTS)
	private val slipActive = BooleanArray(NUM_SLOTS)
	private val pokeCooldownS = DoubleArray(NUM_SLOTS)
	private val lastSlewDegS = DoubleArray(NUM_SLOTS) { NORMAL_SLEW_DEG_S }
	private val lastMinEvReq = DoubleArray(NUM_SLOTS) { k -> if (k < 3) TORSO_MIN_EV_S else LEG_MIN_EV_S }

	// Decimation & OME-specific recent-upright tracking
	private var hasLastStep = false
	private var lastStepNs = 0L
	private var deadlineNs = 0L
	private var lastAccelerationSlot = -1
	private val hadRotation = BooleanArray(NUM_SLOTS)
	private var lastUprightSec = -1e9
	private var resetCooldownS = 0.0
	private var tickDt = 0.0

	// Per-slot kinematics scratch (zero-alloc)
	private var prevRiValid = false
	private val prevRi = DoubleArray(NUM_SLOTS * 9)
	private val curRi = DoubleArray(NUM_SLOTS * 9)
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

	// B2.2: OME-owned 50 Hz 4th-order Butterworth Cytomic TPT-SVF states (NEVER merged with 3 Hz Crit4 bus)
	private var svfInit = false
	private var hmdSvfInit = false
	private val chAccS1 = DoubleArray(6)
	private val chAccS2 = DoubleArray(6)
	private val chAccF = DoubleArray(3)
	private var acChXzEma = 0.0
	private val hmdPosS1 = DoubleArray(6)
	private val hmdPosS2 = DoubleArray(6)
	private val hmdPosF = DoubleArray(3)

	// 0.40 s lagged HMD velocity & yaw-rate ring
	private val lagTime = DoubleArray(LAG_CAP)
	private val lagPhX = DoubleArray(LAG_CAP)
	private val lagPhY = DoubleArray(LAG_CAP)
	private val lagPhZ = DoubleArray(LAG_CAP)
	private val lagHy = DoubleArray(LAG_CAP)
	private val lagOy0 = DoubleArray(LAG_CAP)
	private var lagPtr = 0
	private var lagCount = 0

	// Zone 1A Torso bend ring (2.5 s)
	private val aTime = DoubleArray(WIN_A_CAP)
	private val aVx = DoubleArray(WIN_A_CAP * 3)
	private val aVz = DoubleArray(WIN_A_CAP * 3)
	private val aSin = DoubleArray(WIN_A_CAP * 3)
	private val aValid = BooleanArray(WIN_A_CAP * 3)
	private var aPtr = 0
	private var aCount = 0

	// Zone 1B Torso walk ring (2.5 s)
	private var walkTorsoStreak = 0.0
	private val twTime = DoubleArray(WIN_TW_CAP)
	private val twDt = DoubleArray(WIN_TW_CAP)
	private val twRes = DoubleArray(WIN_TW_CAP * 3)
	private val twValid = BooleanArray(WIN_TW_CAP * 3)
	private val twSortBuf = DoubleArray(WIN_TW_CAP)
	private var twPtr = 0
	private var twCount = 0

	// Live coupling inputs (pre-BgRef AutoHeading)
	private var ahCouplingActive = false
	private var ahCalLocked = false
	private var ahSvfBandOk = false
	private var ahPausedPosture = false
	private var ahSidewaysGaze = false
	private val ahAppliedYawDeg9 = DoubleArray(IkDefaults.NUM_IMUS)
	private val ahSvfObsDeg9 = DoubleArray(IkDefaults.NUM_IMUS)
	private val ahSvfNodeInfo9 = DoubleArray(IkDefaults.NUM_IMUS)

	// Persistence callback & throttle state
	private var persistCallback: ((DoubleArray) -> Unit)? = null
	private val persistSnapshotBuf = DoubleArray(NUM_SLOTS)
	private val lastPersistedDeg = DoubleArray(NUM_SLOTS)
	private var lastPersistSec = Double.NEGATIVE_INFINITY

	// Zones 2 & 3 Leg ring (3.0 s; 4 leg channels: 0=L_TH, 1=R_TH, 2=L_SH, 3=R_SH)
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

	// Reusable per-tick scratch buffers
	private val tkOk = BooleanArray(NUM_SLOTS)
	private val slotOptical = BooleanArray(NUM_SLOTS)
	private val slotAccelTrusted = BooleanArray(NUM_SLOTS) { true }
	private val bObsValid = BooleanArray(NUM_SLOTS)
	private val bObsVal = DoubleArray(NUM_SLOTS)
	private val bObsSig = DoubleArray(NUM_SLOTS)
	private val zoneWorldAngValid = BooleanArray(NUM_SLOTS)
	private val zoneWorldAng = DoubleArray(NUM_SLOTS)
	private val svdOut4 = DoubleArray(4)

	// Cached unit quaternions for downstream application
	private val cachedMountRad = FloatArray(NUM_SLOTS) { Float.NaN }
	private val cachedMountW = FloatArray(NUM_SLOTS) { 1f }
	private val cachedMountY = FloatArray(NUM_SLOTS) { 0f }
	private val cachedCompRad = FloatArray(NUM_SLOTS) { Float.NaN }
	private val cachedCompW = FloatArray(NUM_SLOTS) { 1f }
	private val cachedCompY = FloatArray(NUM_SLOTS) { 0f }

	// Per-tick scalar scratch bridging the 50 Hz step helpers (0 B/tick, 0 Ref$* boxes)
	private var tickHy = 0.0
	private var tickPhY = 0.0
	private var tickAcChY = 0.0
	private var tickAcChMag = 0.0
	private var tickVyH = 0.0
	private var tickWHyDeg = 0.0
	private var tickWHpDeg = 0.0
	private var tickSpd = 0.0
	private var tickWdir = 0.0
	private var tickRecentlyUpright = false
	private var tickDwFwd = 0.0
	private var tickASlotBase = 0
	private var tickTwSlotBase = 0
	private var tickLatestAPtr = 0
	private var tickLatestTwPtr = 0

	// A measured zero mount is useful. A cold default has no support.
	private var chestMountMeasured = false

	val chestSlipping: Boolean
		@Synchronized get() = enabled && slipActive[SLOT_CHEST]

	val supportedChestMountRad: Double
		@Synchronized get() = if (enabled && chestMountMeasured && !slotOptical[SLOT_CHEST] && !slipActive[SLOT_CHEST]) {
			yawGaugeLedger.getMHatRad(SLOT_CHEST)
		} else {
			Double.NaN
		}

	private fun yawCompRad(slot: Int): Double {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return 0.0
		return yawGaugeLedger.getOmYawCompRad(slot)
	}

	@Synchronized
	fun resetSlot(slot: Int) {
		if (slot !in 0 until NUM_SLOTS) return
		zeroOpticalSlot(slot)
		stateVar[slot] = INIT_VAR
		slipAccumS[slot] = 0.0
		slipDir[slot] = 0.0
		slipActive[slot] = false
		pokeCooldownS[slot] = 0.0
		lastSlewDegS[slot] = NORMAL_SLEW_DEG_S
		lastMinEvReq[slot] = if (slot < 3) TORSO_MIN_EV_S else LEG_MIN_EV_S
		yawGaugeLedger.resetSlot(slot)
		// Relative cues share a moving reference. Keep other learned mounts, retire partial motion.
		clearSignalBuffers()
	}

	private fun zeroOpticalSlot(slot: Int) {
		if (slot == SLOT_CHEST) chestMountMeasured = false
		mEst[slot] = 0.0
		mHat[slot] = 0.0
		evidenceS[slot] = 0.0
		cachedMountRad[slot] = Float.NaN
		cachedMountW[slot] = 1f
		cachedMountY[slot] = 0f
		cachedCompRad[slot] = Float.NaN
		cachedCompW[slot] = 1f
		cachedCompY[slot] = 0f
		yawGaugeLedger.setMHatRad(slot, 0.0)
	}

	@Synchronized
	fun getAppliedMountOffsetDeg(slot: Int): Double {
		if (!enabled || slot !in 0 until NUM_SLOTS || slotOptical[slot]) return 0.0
		return mHat[slot] * RAD_TO_DEG
	}

	@Synchronized
	fun getYawCompRad(slot: Int): Float {
		val yc = yawCompRad(slot)
		return if (abs(yc) > YawGaugeLedger.EPS_RAD) yc.toFloat() else 0f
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
		yawGaugeLedger.onFullOrMountingReset(newCalibratedMode = yawGaugeLedger.calibratedMode, clearMHat = true)
		for (k in 0 until NUM_SLOTS) {
			val clamped = offsetsDegList[k].coerceIn(-MAX_OFFSET_DEG, MAX_OFFSET_DEG)
			val rad = clamped * DEG_TO_RAD
			mEst[k] = rad
			mHat[k] = rad
			evidenceS[k] = if (abs(clamped) > 1e-3) 1.0 else 0.0
			lastSlewDegS[k] = NORMAL_SLEW_DEG_S
			lastMinEvReq[k] = if (k < 3) TORSO_MIN_EV_S else LEG_MIN_EV_S
			if (k == SLOT_CHEST) chestMountMeasured = evidenceS[k] > 0.0
			lastPersistedDeg[k] = clamped
			cachedMountRad[k] = Float.NaN
			cachedCompRad[k] = Float.NaN
			yawGaugeLedger.setMHatRad(k, rad)
		}
		cachedMountW.fill(1f)
		cachedMountY.fill(0f)
		cachedCompW.fill(1f)
		cachedCompY.fill(0f)
		lastPersistSec = Double.NEGATIVE_INFINITY
		clearSignalBuffers()
		return true
	}

	/**
	 * Full or Mounting reset: wipes all learned mounting estimates `m_hat`, Kalman variances,
	 * `YawGaugeLedger` state, and rolling buffers back to `0.0`.
	 */
	@Synchronized
	fun reset() {
		yawGaugeLedger.onFullOrMountingReset(newCalibratedMode = yawGaugeLedger.calibratedMode, clearMHat = true)
		mEst.fill(0.0)
		stateVar.fill(INIT_VAR)
		mHat.fill(0.0)
		evidenceS.fill(0.0)
		chestMountMeasured = false
		slipAccumS.fill(0.0)
		slipDir.fill(0.0)
		slipActive.fill(false)
		pokeCooldownS.fill(0.0)
		lastSlewDegS.fill(NORMAL_SLEW_DEG_S)
		for (k in 0 until NUM_SLOTS) {
			lastMinEvReq[k] = if (k < 3) TORSO_MIN_EV_S else LEG_MIN_EV_S
		}
		slotOptical.fill(false)
		slotAccelTrusted.fill(true)
		cachedMountRad.fill(Float.NaN)
		cachedMountW.fill(1f)
		cachedMountY.fill(0f)
		cachedCompRad.fill(Float.NaN)
		cachedCompW.fill(1f)
		cachedCompY.fill(0f)
		lastPersistedDeg.fill(0.0)
		lastPersistSec = Double.NEGATIVE_INFINITY

		hasLastStep = false
		lastStepNs = 0L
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
	 * a `0.8 s` cooldown while preserving learned `m_hat`, ledger `om_yaw_comp`, and Kalman state.
	 */
	@Synchronized
	fun onYawOrRecenterPause() {
		resetCooldownS = 0.8
		clearSignalBuffers()
	}

	/**
	 * User yaw reset (`resetTrackersYaw`): pauses transient rolling windows and updates
	 * [yawGaugeLedger] so `om_yaw_comp[k] = m_hat[k]` when [latchYawComp] is true (uncalibrated mode)
	 * and `0.0` when false (calibrated mode where `resetYaw` already composed `m_hat` into `yawFix`).
	 */
	@JvmOverloads
	@Synchronized
	fun onYawReset(latchYawComp: Boolean = true) {
		onYawOrRecenterPause()
		yawGaugeLedger.setCalibratedMode(!latchYawComp)
		for (k in 0 until NUM_SLOTS) {
			val mh = if (enabled && !slotOptical[k]) mHat[k] else 0.0
			yawGaugeLedger.setMHatRad(k, mh)
		}
		yawGaugeLedger.onYawReset()
		cachedCompRad.fill(Float.NaN)
		cachedCompW.fill(1f)
		cachedCompY.fill(0f)
	}

	private fun clearCouplingState() {
		ahCouplingActive = false
		ahCalLocked = false
		ahSvfBandOk = false
		ahPausedPosture = false
		ahSidewaysGaze = false
		ahAppliedYawDeg9.fill(0.0)
		ahSvfObsDeg9.fill(0.0)
		ahSvfNodeInfo9.fill(0.0)
	}

	private fun syncCouplingFromModules(autoHeading: HeadingActuator?) {
		val ahOn = autoHeading != null && autoHeading.enabled && !autoHeading.pausedForCalibration
		if (ahOn) {
			ahCouplingActive = true
			ahCalLocked = autoHeading.isCalLocked()
			ahSvfBandOk = autoHeading.isSvfBandOk()
			ahPausedPosture = autoHeading.isPausedPosture()
			ahSidewaysGaze = autoHeading.isSidewaysGaze()
			for (k in 0 until IkDefaults.NUM_IMUS) {
				// Strictly pre-BgRef yaw to prevent closed-loop BgRef -> OME feedback.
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
	}

	private fun clearSignalBuffers() {
		hadRotation.fill(false)
		lastAccelerationSlot = -1
		deadlineNs = 0L
		hasLastStep = false
		tickDt = 0.0
		prevRiValid = false
		svfInit = false
		hmdSvfInit = false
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
	}

	/**
	 * Mandatory pre-heading bus ingestion called in `IkHeadingManager.preUpdatePose()`
	 * after [FrontEndSignalBus.updateFromSkeleton] and [PostureAndStandingState.updateFromSkeleton].
	 * Zero heap allocations.
	 */
	@JvmOverloads
	@Synchronized
	fun stepFromBus(
		nowNs: Long,
		bus: FrontEndSignalBus,
		posture: PostureAndStandingState,
		autoHeading: HeadingActuator? = null,
	) {
		if (!enabled || calibratedMountingMode) return
		if (bus.stepSeq <= 0L) return
		if (!bus.hmdFresh || !bus.hasPositionalHmd || !bus.hasQHmd) {
			hmdSvfInit = false
			lagPtr = 0
			lagCount = 0
		}
		if (((bus.slotOpticalMask or bus.slotAccelTrustedMask) and 0x7F) == 0) return

		val nowSec = nowNs * 1e-9
		if (hasLastStep && nowNs >= lastStepNs && nowNs < deadlineNs) return
		val elapsed = (nowNs - lastStepNs) * 1e-9
		if (hasLastStep && (elapsed <= 0.0 || elapsed > DT_GAP_RESET_S)) clearSignalBuffers()
		val dt = if (hasLastStep) elapsed else DT_TARGET_S
		deadlineNs = DspFilters.nextDeadlineNs(nowNs, deadlineNs, PERIOD_NS)
		hasLastStep = true
		lastStepNs = nowNs

		syncCouplingFromModules(autoHeading)
		stepAt50Hz(nowSec, dt, bus, posture)
	}

	private fun stepAt50Hz(
		tCur: Double,
		dt: Double,
		bus: FrontEndSignalBus,
		posture: PostureAndStandingState,
	) {
		if (resetCooldownS > 0.0) {
			resetCooldownS = max(0.0, resetCooldownS - dt)
		}
		val is6T = !bus.hasWaist
		val hmdOk = !posture.hmdOffHead &&
			bus.hmdFresh &&
			bus.hasPositionalHmd &&
			bus.hasQHmd &&
			bus.pHmd[0].isFinite() &&
			bus.pHmd[1].isFinite() &&
			bus.pHmd[2].isFinite() &&
			isValidRotMat(bus.rHmd, 0)

		step50HzSlotRotsAndButter4(dt, bus, hmdOk, is6T)
		step50HzOmegaLagAndCooldown(tCur, dt, hmdOk, is6T)
		val hRatio = step50HzUprightAndStanding(tCur, dt, posture, hmdOk, is6T)
		step50HzZone1Torso(tCur, dt, hmdOk, posture.yStandValid, hRatio, is6T)
		step50HzZones23LegsAndCommit(tCur, dt, hmdOk, posture.yStandValid, hRatio, is6T)
	}

	private fun step50HzSlotRotsAndButter4(
		dt: Double,
		bus: FrontEndSignalBus,
		hmdOk: Boolean,
		is6T: Boolean,
	) {
		tickHy = if (hmdOk) IkMath.hmdYawRadFromMat3(bus.rHmd, 0) else 0.0

		val optMask = bus.slotOpticalMask
		val accMask = bus.slotAccelTrustedMask
		val rAdj = bus.rAdjLatest
		for (k in 0 until NUM_SLOTS) {
			val absentWaist = is6T && k == SLOT_WAIST
			val opt = !absentWaist && ((optMask and (1 shl k)) != 0)
			val accTr = !absentWaist && !opt && ((accMask and (1 shl k)) != 0)
			slotOptical[k] = opt
			slotAccelTrusted[k] = if (absentWaist) true else accTr
			if (opt) {
				zeroOpticalSlot(k)
			}

			val rOff = k * 9
			val rotOk = !absentWaist && (bus.orientationFreshMask and (1 shl k)) != 0 && isValidRotMat(rAdj, rOff)
			val validFlag = rotOk && (if (accTr) bus.slotFresh[k] else true)
			tkOk[k] = validFlag && hadRotation[k]
			if (validFlag && !hadRotation[k]) {
				System.arraycopy(rAdj, rOff, prevRi, rOff, 9)
				omEma.fill(0.0, k * 3, k * 3 + 3)
			}
			hadRotation[k] = validFlag
			if (rotOk) {
				System.arraycopy(rAdj, rOff, curRi, rOff, 9)
			} else if (prevRiValid) {
				System.arraycopy(prevRi, rOff, curRi, rOff, 9)
			} else {
				IkMath.setIdentityMat3(curRi, rOff)
			}

			oy[k] = IkMath.verticalYawRadFromMat3(curRi, rOff)
			ry[k] = curRi[rOff + 4]
			uxW[k] = curRi[rOff + 1]
			uzW[k] = curRi[rOff + 7]
			val cOy = cos(-oy[k])
			val sOy = sin(-oy[k])
			vOwnX[k] = cOy * uxW[k] + sOy * uzW[k]
			vOwnZ[k] = -sOy * uxW[k] + cOy * uzW[k]
		}

		// B2.2 Stream 1: 4.2 Hz Butterworth TPT-SVF on CHEST accel (WAIST -> HIP fallback when CHEST optical/untrusted)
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
		if (accSlot != lastAccelerationSlot) {
			svfInit = false
			lastAccelerationSlot = accSlot
		}
		val xNow = bus.xNow
		val accBase = accSlot * FrontEndSignalBus.CHANNELS_PER_SLOT
		val chAx = if (accSlot >= 0 && xNow[accBase + 0].isFinite()) xNow[accBase + 0] else 0.0
		val chAy = if (accSlot >= 0 && xNow[accBase + 1].isFinite()) xNow[accBase + 1] else 0.0
		val chAz = if (accSlot >= 0 && xNow[accBase + 2].isFinite()) xNow[accBase + 2] else 0.0

		if (!svfInit) {
			svfInit = accSlot >= 0
			chAccF[0] = chAx
			chAccF[1] = chAy
			chAccF[2] = chAz
			chAccS1.fill(0.0)
			chAccS2.fill(0.0)
			acChXzEma = hypot(chAx, chAz)
		} else {
			DspFilters.stepButter4TptVec3(chAx, chAy, chAz, dt, SVF_CHEST_FC, chAccS1, chAccS2, chAccF)
			val acXzRaw = hypot(chAccF[0], chAccF[2])
			val aSm = 1.0 - exp(-dt / 0.50)
			acChXzEma += aSm * (acXzRaw - acChXzEma)
		}

		// B2.2 Stream 2: 3.0 Hz Butterworth TPT-SVF on HMD position with DC steady-state init & outage reset
		val phX = if (hmdOk) bus.pHmd[0] else 0.0
		val phY = if (hmdOk) bus.pHmd[1] else 0.0
		val phZ = if (hmdOk) bus.pHmd[2] else 0.0
		tickPhY = phY

		if (hmdOk) {
			if (!hmdSvfInit) {
				hmdSvfInit = true
				hmdPosF[0] = phX
				hmdPosF[1] = phY
				hmdPosF[2] = phZ
				hmdPosS1.fill(0.0)
				for (st in 0..1) {
					hmdPosS2[st * 3 + 0] = phX
					hmdPosS2[st * 3 + 1] = phY
					hmdPosS2[st * 3 + 2] = phZ
				}
			} else {
				DspFilters.stepButter4TptVec3(phX, phY, phZ, dt, SVF_HMD_FC, hmdPosS1, hmdPosS2, hmdPosF)
			}
		} else {
			hmdSvfInit = false
			lagPtr = 0
			lagCount = 0
		}

		tickAcChY = abs(chAccF[1])
		tickAcChMag = sqrt(chAccF[0] * chAccF[0] + chAccF[1] * chAccF[1] + chAccF[2] * chAccF[2])
	}

	private fun step50HzOmegaLagAndCooldown(tCur: Double, dt: Double, hmdOk: Boolean, is6T: Boolean) {
		val hy = tickHy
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

		// Per-slot poke / angular-velocity jump / dropout cooldown
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) {
				pokeCooldownS[k] = 0.0
				continue
			}
			val limOm = if (k < 3) 175.0 else 520.0
			val limEdge = if (k < 3) 60.0 else 550.0
			val limHf = if (k < 3) 30.0 else 350.0
			if (!tkOk[k] || omMagDeg[k] > limOm || edgeDiffDeg[k] > limEdge || omHfDeg[k] > limHf) {
				pokeCooldownS[k] = 0.6
			} else if (pokeCooldownS[k] > 0.0) {
				pokeCooldownS[k] = max(0.0, pokeCooldownS[k] - dt)
			}
		}
	}

	private fun step50HzUprightAndStanding(
		tCur: Double,
		dt: Double,
		posture: PostureAndStandingState,
		hmdOk: Boolean,
		is6T: Boolean,
	): Double {
		var coreTrackersOk = (tkOk[SLOT_L_TH] && tkOk[SLOT_L_SH]) || (tkOk[SLOT_R_TH] && tkOk[SLOT_R_SH])
		var minRyAll = 1.0
		var maxOmAll = 0.0
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) continue
			if (!tkOk[k]) {
				if (k >= SLOT_L_TH) continue
				coreTrackersOk = false
				break
			}
			if (ry[k] < minRyAll) minRyAll = ry[k]
			if (omMagDeg[k] > maxOmAll) maxOmAll = omMagDeg[k]
		}
		val hasStandY = posture.yStandValid
		val yStandM = posture.yStandM
		val expH = posture.expectedEyeHM
		val allOk = hmdOk && (resetCooldownS <= 0.0) && coreTrackersOk
		if (allOk && minRyAll > 0.86 && maxOmAll < 60.0 && hasStandY && tickPhY >= yStandM - 0.18 * expH) {
			lastUprightSec = tCur
		}
		tickRecentlyUpright = (tCur - lastUprightSec) <= 5.0

		val hRatio = if (hasStandY) posture.hmdHeightRatio else 0.0
		var minRyTorsoTh = 1.0
		for (k in 0..4) {
			if (is6T && k == SLOT_WAIST) continue
			if (tkOk[k] && ry[k] < minRyTorsoTh) minRyTorsoTh = ry[k]
		}
		if (hmdOk &&
			hasStandY &&
			hRatio >= 0.55 &&
			tkOk[SLOT_L_SH] &&
			tkOk[SLOT_R_SH] &&
			ry[SLOT_L_SH] > 0.70 &&
			ry[SLOT_R_SH] > 0.70 &&
			(tickSpd > 0.25 || minRyTorsoTh < COS_16)
		) {
			activeStandingSec += dt
		}
		return hRatio
	}

	private fun step50HzZone1Torso(
		tCur: Double,
		dt: Double,
		hmdOk: Boolean,
		hasStandY: Boolean,
		hRatio: Double,
		is6T: Boolean,
	) {
		val hy = tickHy
		val vyH = tickVyH
		val whAbs = abs(tickWHyDeg)
		val whpAbs = abs(tickWHpDeg)
		val spd = tickSpd
		val wdir = tickWdir

		// --- ZONE 1A: Strict Full-Torso Forward Bend (HMD <-> CHEST <-> WAIST <-> HIP) ---
		val shUpright = tkOk[SLOT_L_SH] && tkOk[SLOT_R_SH] && ry[SLOT_L_SH] > 0.84 && ry[SLOT_R_SH] > 0.84
		val thNotSeated = tkOk[SLOT_L_TH] && tkOk[SLOT_R_TH] && ry[SLOT_L_TH] > 0.45 && ry[SLOT_R_TH] > 0.45
		aTime[aPtr] = tCur
		val aSlotBase = aPtr * 3
		aValid[aSlotBase + 0] = false
		aValid[aSlotBase + 1] = false
		aValid[aSlotBase + 2] = false

		val torsoOk = hmdOk &&
			hasStandY &&
			tickRecentlyUpright &&
			shUpright &&
			thNotSeated &&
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
			val azCh = IkMath.wrapRad(atan2(-uxW[SLOT_CHEST], -uzW[SLOT_CHEST]) + ahAppliedYawDeg9[SLOT_CHEST] * DEG_TO_RAD + yawCompRad(SLOT_CHEST))
			val azHp = IkMath.wrapRad(atan2(-uxW[SLOT_HIP], -uzW[SLOT_HIP]) + ahAppliedYawDeg9[SLOT_HIP] * DEG_TO_RAD + yawCompRad(SLOT_HIP))
			val chHpAligned = abs(IkMath.wrapRad(azCh - azHp) * RAD_TO_DEG) <= 12.0
			val chHmdAligned = abs(IkMath.wrapRad(azCh - hy) * RAD_TO_DEG) <= 12.0
			val hpHmdAligned = abs(IkMath.wrapRad(azHp - hy) * RAD_TO_DEG) <= 12.0
			if (chHpAligned && chHmdAligned && hpHmdAligned) {
				for (k in 0..2) {
					if ((is6T && k == SLOT_WAIST) || slotOptical[k] || !slotAccelTrusted[k]) continue
					val thresh = when (k) {
						SLOT_HIP -> COS_HIP_BEND
						SLOT_WAIST -> COS_WA
						else -> COS_CH
					}
					val azLimDeg = if (k == SLOT_WAIST) 20.0 else 12.0
					if (tkOk[k] && pokeCooldownS[k] <= 0.0 && omMagDeg[k] <= 150.0 && edgeDiffDeg[k] <= 55.0) {
						if (ry[k] > COS_82 && ry[k] < thresh) {
							val azK = IkMath.wrapRad(atan2(-uxW[k], -uzW[k]) + ahAppliedYawDeg9[k] * DEG_TO_RAD + yawCompRad(k))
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

		// --- ZONE 1B (Cue C): Coupled Conservative Common-Sign Walking Torso (HIP, WAIST, CHEST) ---
		val dwFwd = abs(IkMath.wrapRad(wdir - hy) * RAD_TO_DEG)
		val dwBwd = abs(IkMath.wrapRad(wdir - (hy + PI)) * RAD_TO_DEG)
		val dwWalkMin = min(dwFwd, dwBwd)
		val walkTorsoBase = hmdOk &&
			hasStandY &&
			(resetCooldownS <= 0.0) &&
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
				val yc = yawCompRad(k)
				val resApp = IkMath.wrapRad(oy[k] + ahAppliedYawDeg9[k] * DEG_TO_RAD + yc - hy)
				val resSvf = IkMath.wrapRad(oy[k] + ahSvfObsDeg9[k] * DEG_TO_RAD + yc - hy)
				if (abs(resApp) <= 35.0 * DEG_TO_RAD && abs(resSvf) <= 35.0 * DEG_TO_RAD) {
					// Conservative common-sign magnitude between post-applied and post-SVF residuals.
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
		tickTwSlotBase = twSlotBase
		tickLatestTwPtr = twPtr
		twPtr = (twPtr + 1) % WIN_TW_CAP
		if (twCount < WIN_TW_CAP) twCount++
	}

	private fun step50HzZones23LegsAndCommit(
		tCur: Double,
		dt: Double,
		hmdOk: Boolean,
		hasStandY: Boolean,
		hRatio: Double,
		is6T: Boolean,
	) {
		val whAbs = abs(tickWHyDeg)
		val whpAbs = abs(tickWHpDeg)
		val spd = tickSpd
		val dwHy = tickDwFwd

		// --- ZONES 2 & 3 (Cue B): Decoupled Indoor Walk Leg Pairs ---
		val svfBand = svfInit && (acChXzEma in 0.12..1.35) && (tickAcChY <= 2.8) && (tickAcChMag <= 3.5)
		val sharedWalkOk = hmdOk &&
			hasStandY &&
			(resetCooldownS <= 0.0) &&
			!ahPausedPosture &&
			(hRatio >= 0.80) &&
			(tickVyH in -0.12..0.20) &&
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

		var anyAccepted = false
		for (k in 0..2) {
			if (aValid[tickASlotBase + k] || twValid[tickTwSlotBase + k]) {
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
			val activeSlewMask = computeActiveSlewMask(hmdOk, hasStandY, hRatio, is6T)
			evalLegZonesB(tCur, tickWdir)
			updateKalmanAndPersist(tCur, dtUpd, tickLatestAPtr, tickLatestTwPtr, is6T, activeSlewMask)
		}
	}

	private fun computeActiveSlewMask(
		hmdOk: Boolean,
		hasStandY: Boolean,
		hRatio: Double,
		is6T: Boolean,
	): Int {
		if (!hmdOk || !hasStandY || resetCooldownS > 0.0 || ahPausedPosture) return 0
		if (hRatio < 0.55) return 0
		if (!tkOk[SLOT_L_SH] || !tkOk[SLOT_R_SH] || ry[SLOT_L_SH] <= 0.70 || ry[SLOT_R_SH] <= 0.70) return 0
		val uprightTorso = tickRecentlyUpright || (tkOk[SLOT_HIP] && tkOk[SLOT_CHEST] && ry[SLOT_HIP] >= 0.75 && ry[SLOT_CHEST] >= 0.75)
		if (!uprightTorso) return 0
		val walking = tickSpd >= SLEW_ACTIVE_SPD_MIN
		var mask = 0
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) continue
			if (!tkOk[k] || slotOptical[k] || !slotAccelTrusted[k] || pokeCooldownS[k] > 0.0) continue
			val maxOm = if (k < 3) 150.0 else 450.0
			val moving = walking || (omMagDeg[k] >= SLEW_ACTIVE_OM_MIN_DEG && omMagDeg[k] <= maxOm)
			if (moving) {
				mask = mask or (1 shl k)
			}
		}
		return mask
	}

	private fun evalLegZonesB(tCur: Double, wdir: Double) {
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
			for (step in (bCount - 1) downTo 0) {
				val slot = (bPtr - 1 - step + WIN_B_CAP) % WIN_B_CAP
				if (tCur - bTime[slot] > WIN_B_HORIZON_S) continue
				val v = bOmxSign[slot * 2 + zIdx]
				if (abs(v) >= 0.35) {
					val sgn = if (v > 0.0) 1 else -1
					if (nonzeroCnt > 0 && sgn != prevSign) reversals++
					prevSign = sgn
					nonzeroCnt++
				}
			}
			if (nonzeroCnt < 3 || reversals < 1) continue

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
				// World-frame swing plane is invariant to right-side mounting twist, so evaluate
				// it before local mounting gates so a softly swung thigh (e.g. l1Sqrt ~ 0.86)
				// does not veto a clean shin observation that passes all its own gates.
				IkMath.svd2x2MountAxisInto(sumWxx * invN, sumWxz * invN, sumWzz * invN, svdOut4)
				var wvx = svdOut4[0]
				var wvz = svdOut4[1]
				val planW = svdOut4[2]
				val l1WSqrt = sqrt(max(0.0, svdOut4[3]))
				if (planW >= PLAN_OM_MIN && l1WSqrt >= L1_SWING_REF_MIN) {
					val rx = cos(wdir)
					val rz = -sin(wdir)
					if (wvx * rx + wvz * rz < 0.0) {
						wvx = -wvx
						wvz = -wvz
					}
					zoneWorldAng[k] = atan2(wvz, wvx)
					zoneWorldAngValid[k] = true
				}

				IkMath.svd2x2MountAxisInto(sumXx * invN, sumXz * invN, sumZz * invN, svdOut4)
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
				IkMath.svd2x2MountAxisInto(vSxx, vSxz, vSzz, svdOut4)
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

				val dbUse = if (k == thK) DB_TH_DEG else DB_SH_DEG
				val mEff = IkMath.rampDeadbandRad(mRawLeg, dbUse, DEADBAND_RAMP_DEG)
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
	}

	private fun updateKalmanAndPersist(
		tCur: Double,
		dtUpd: Double,
		latestAPtr: Int,
		latestTwPtr: Int,
		is6T: Boolean,
		activeSlewMask: Int,
	) {
		for (k in 0 until NUM_SLOTS) {
			if (is6T && k == SLOT_WAIST) continue
			if (slotOptical[k]) {
				zeroOpticalSlot(k)
				continue
			}
			if (!slotAccelTrusted[k] || !tkOk[k]) continue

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
						IkMath.svd2x2MountAxisInto(sxx, sxz, szz, svdOut4)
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
							mObs = IkMath.rampDeadbandRad(med, TORSO_WALK_DEADBAND_DEG, TORSO_WALK_DEADBAND_RAMP_DEG)
							sigRad = (3.2 + 0.4 * iqrDeg) * DEG_TO_RAD
							hasObs = true
							slewDegS = TORSO_WALK_SLEW_DEG_S
							minEvReq = TORSO_WALK_MIN_EV_S
						}
					}
				}
			} else if (bObsValid[k] && tickSpd >= SPD_MIN && tkOk[k]) {
				mObs = bObsVal[k]
				sigRad = bObsSig[k]
				hasObs = true
				slewDegS = NORMAL_SLEW_DEG_S
				minEvReq = LEG_MIN_EV_S
			}

			if (hasObs) {
				val innov = IkMath.wrapRad(mObs - mEst[k])
				val appliedErr = IkMath.wrapRad(mObs - mHat[k])
				val lagErr = IkMath.wrapRad(mEst[k] - mHat[k])
				val innovLarge = abs(innov) > 6.0 * DEG_TO_RAD
				val appliedLagLarge = abs(appliedErr) > 6.0 * DEG_TO_RAD && abs(lagErr) > 6.0 * DEG_TO_RAD
				if ((innovLarge || appliedLagLarge) && evidenceS[k] >= 1.0) {
					val slipSignal = if (innovLarge) innov else appliedErr
					val sgn = if (slipSignal > 0.0) 1.0 else -1.0
					slipAccumS[k] = if (sgn * slipDir[k] >= 0.0) slipAccumS[k] + dtUpd else dtUpd
					slipDir[k] = sgn
					if (slipAccumS[k] >= 1.8) {
						slipActive[k] = true
						if (innovLarge) {
							stateVar[k] = max(stateVar[k], SLIP_VAR)
						}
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
				lastSlewDegS[k] = slewDegS
				lastMinEvReq[k] = if (k < 3 && anyAForK) TORSO_MIN_EV_S else minEvReq
			} else {
				slipAccumS[k] = max(0.0, slipAccumS[k] - 0.5 * dtUpd)
			}

			val oppositeSign = (mEst[k] > 0.0 && mHat[k] < 0.0) || (mEst[k] < 0.0 && mHat[k] > 0.0)
			val unwindTarget = if (oppositeSign) 0.0 else mEst[k]
			val unwindTowardZero = abs(unwindTarget) + 1e-6 < abs(mHat[k])
			val canSlew = hasObs || (((activeSlewMask and (1 shl k)) != 0) && (slipActive[k] || unwindTowardZero))
			if (canSlew && evidenceS[k] >= lastMinEvReq[k]) {
				if (hasObs && k == SLOT_CHEST) chestMountMeasured = true
				val baseRateDeg = if (hasObs) slewDegS else lastSlewDegS[k]
				val rateDeg = if (slipActive[k]) max(baseRateDeg, SLIP_SLEW_DEG_S) else baseRateDeg
				val stepLim = (rateDeg * DEG_TO_RAD) * dtUpd
				val targetSlew = if (hasObs || slipActive[k]) mEst[k] else unwindTarget
				val errS = IkMath.wrapRad(targetSlew - mHat[k])
				if (abs(errS) > 1e-6) {
					val nextHat = if (abs(errS) <= stepLim) {
						targetSlew
					} else {
						mHat[k] + stepLim * (if (errS > 0.0) 1.0 else -1.0)
					}.coerceIn(-MAX_OFFSET_RAD, MAX_OFFSET_RAD)
					if (nextHat != mHat[k]) {
						mHat[k] = nextHat
						yawGaugeLedger.setMHatRad(k, nextHat)
					}
				}
			}
			if (slipActive[k] && abs(IkMath.wrapRad(mEst[k] - mHat[k])) < 1.5 * DEG_TO_RAD) {
				slipActive[k] = false
				slipAccumS[k] = 0.0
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
	 * Returns cached unit quaternion representing `R_y(-m_hat[slot])` for downstream bone rotation.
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
		val yc = yawCompRad(slot)
		val rad = yc.toFloat()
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
	 * Strictly downstream left/right local-Y conjugation onto direct tracker-driven bones
	 * (`q_out = q_y(+yawComp) * q_bone * q_y(-m_hat)`), using `Bone.setRotationRaw` (`0.000000 mm` stretch).
	 */
	@Synchronized
	fun applyDownstreamToBones(skeleton: HumanSkeleton): Boolean {
		if (!enabled || skeleton.getPauseTracking()) return false
		var anyNonZero = false
		for (k in 0 until NUM_SLOTS) {
			if (!slotOptical[k] && (abs(mHat[k]) > 1e-5 || abs(yawCompRad(k)) > 1e-5)) {
				anyNonZero = true
				break
			}
		}
		if (!anyNonZero) return false

		val hip = skeleton.hipTracker
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker
		val upperChest = skeleton.upperChestTracker
		val useWaist = hip?.status?.sendData == false && waist?.status?.sendData == true
		val hasSeparateWaist = skeleton.hipTracker != null && waist != null

		// 0: HIP / pelvis (matches HumanSkeleton.updateSpineTransforms priority: hip -> waist -> chest -> upperChest)
		val hipDriver = if (useWaist) waist else hip ?: waist ?: chest ?: upperChest
		val hipOutSlot = when {
			useWaist -> SLOT_WAIST
			hip != null -> SLOT_HIP
			hasSeparateWaist -> SLOT_WAIST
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
		val waistDriver = waist ?: chest ?: hip ?: upperChest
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
		val chestOk = chestDriver != null && (chest != null || skeleton.chestTracker == null) && !IkDefaults.isExternal6DofOptical(chestDriver)
		val qChestR = if (chestOk) getMountQuat(SLOT_CHEST) else Quaternion.IDENTITY
		val qChestL = if (chestOk) getCompQuat(SLOT_CHEST) else Quaternion.IDENTITY
		if (qChestL != Quaternion.IDENTITY || qChestR != Quaternion.IDENTITY) {
			rotateBoneLeftRightY(skeleton.chestBone, qChestL, qChestR)
			if (upperChest == null || chest == null) {
				rotateBoneLeftRightY(skeleton.upperChestBone, qChestL, qChestR)
				rotateBoneLeftRightY(skeleton.chestTrackerBone, qChestL, qChestR)
				skeleton.syncUpperChestDerivedArmBonesFromUpperChest()
			}
		}

		// updateLegTransforms keeps using an assigned leg tracker's last rotation
		// during a dropout. Keep its mount on that same pose until reassignment.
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
}

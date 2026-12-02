package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Causal active-motion session-shift detector over `[0 .. t_loco + windowHorizonS]` (`20 s` default).
 *
 * Evaluates four independent physical cues at decimated `~50 Hz` frames (`CAP = 2048`):
 *  - `tor_walk`: straight-walk torso forward (`-R[:, 2]_{xz}`) vs smoothed HMD walk direction.
 *  - `inter_tor`: pairwise horizontal forward disagreement across active torso trackers.
 *  - `loc_hinge`: bone-local `[wx, wz]` hinge axis scatter SVD vs anatomical `+X` flexion axis.
 *  - `yr_hinge`: world `[wx, wz]` hinge axis on shins (`5, 6`) and torso (`0..2`) vs walk/HMD right
 *    axis plus bilateral shin consistency (thighs `3, 4` excluded to ignore turnout/valgus).
 *
 * Strictly zero heap allocations on hot ingestion paths and automatic evaluation; Android API 26 safe.
 */
class SessionShiftDetector @JvmOverloads constructor(
	shiftThresholdDeg: Double = DEFAULT_SHIFT_THRESHOLD_DEG,
	windowHorizonS: Double = DEFAULT_WINDOW_HORIZON_S,
) {
	data class ShiftSnapshot(
		val shiftDetected: Boolean,
		val maxShiftDeg: Double,
		val dominantCue: String,
		val dismissed: Boolean,
		val evaluated: Boolean,
		val torWalkDeg: Double,
		val interTorDeg: Double,
		val locHingeDeg: Double,
		val yrHingeDeg: Double,
		val tLocoS: Double,
		val activeElapsedS: Double,
		val locoFound: Boolean,
		val thresholdDeg: Double,
		val windowHorizonS: Double,
	)

	companion object {
		const val NUM_SLOTS = 7
		const val SLOT_HIP = IkDefaults.IMU_HIP
		const val SLOT_WAIST = IkDefaults.IMU_WAIST
		const val SLOT_CHEST = IkDefaults.IMU_CHEST
		const val SLOT_L_TH = IkDefaults.IMU_L_THIGH
		const val SLOT_R_TH = IkDefaults.IMU_R_THIGH
		const val SLOT_L_SH = IkDefaults.IMU_L_SHIN
		const val SLOT_R_SH = IkDefaults.IMU_R_SHIN

		const val CAP = 2048
		const val MIN_DT_S = 0.019
		const val NOMINAL_DT_S = 0.020
		const val GAP_DT_S = 0.10
		const val MAX_AGE_MS = 100.0

		const val DEFAULT_SHIFT_THRESHOLD_DEG = 16.0
		const val DEFAULT_WINDOW_HORIZON_S = 20.0

		const val CUE_NONE = "none"
		const val CUE_TOR_WALK = "tor_walk"
		const val CUE_INTER_TOR = "inter_tor"
		const val CUE_LOC_HINGE = "loc_hinge"
		const val CUE_YR_HINGE = "yr_hinge"

		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private const val EMA_TAU_S = 0.15
		private const val VH_LAG = 8
		private const val Y_STAND_CAP = 250
		private const val Y_STAND_PCT = 0.88
		private const val DT_HIST_CAP = 64

		private const val WF_MIN_SPD = 0.38
		private const val WF_MIN_DOT = 0.85
		private const val WF_MAX_HMD_WY_DEG_S = 15.0
		private const val BEND_MIN_DROP_M = 0.20
		private const val BEND_MAX_HMD_WY_DEG_S = 25.0
		private const val LOCO_WIN_S = 0.40
		private const val LOCO_MIN_FRAC = 0.60

		private const val CUE1_MIN_WF_FRAMES = 38
		private const val CUE3_MIN_FRAMES = 25
		private const val CUE3_MIN_RATIO = 3.5
		private const val CUE3_W_SHIN = 0.80
		private const val CUE3_W_THIGH = 1.00
		private const val CUE3_W_TORSO = 0.50

		private const val CUE4_SHIN_W_MIN = 0.90
		private const val CUE4_SHIN_MIN_FRAMES = 25
		private const val CUE4_SHIN_MIN_RATIO = 3.5
		private const val CUE4_TORSO_W_MIN = 0.50
		private const val CUE4_TORSO_MIN_FRAMES = 20
		private const val CUE4_TORSO_MIN_RATIO = 3.0
		private const val CUE4_BILAT_W_MIN = 0.85
		private const val CUE4_BILAT_MIN_FRAMES = 25
		private const val CUE4_BILAT_MIN_RATIO = 3.5
		private const val CUE4_BILAT_SCALE = 0.85

		private const val PERIODIC_EVAL_INTERVAL_S = 5.0
		private const val MID_SESSION_MAX_DROP_M = 0.15
		private const val MID_SESSION_LOC_W_LEG = 0.80
		private const val MID_SESSION_LOC_MIN_FRAMES = 25
		private const val MID_SESSION_LOC_MIN_RATIO = 5.0
		private const val MID_SESSION_LOC_GROSS_MIN_FRAMES = 12
		private const val MID_SESSION_LOC_GROSS_MIN_RATIO = 10.0
		private const val MID_SESSION_LOC_THRESHOLD_DEG = 30.0
		private const val MID_SESSION_LOC_GROSS_DEG = 45.0
		private const val MID_SESSION_CONFIRM_MAX_AGE_S = 120.0
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var shiftThresholdDeg: Double = shiftThresholdDeg

	@Volatile
	var windowHorizonS: Double = windowHorizonS

	@Volatile
	var shiftDetected: Boolean = false
		private set

	@Volatile
	var maxShiftDeg: Double = 0.0
		private set

	@Volatile
	var dominantCue: String = CUE_NONE
		private set

	@Volatile
	var dismissed: Boolean = false
		private set

	@Volatile
	var evaluated: Boolean = false
		private set

	private var autoEvaluated: Boolean = false
	private var nextPeriodicEvalClockS: Double = Double.POSITIVE_INFINITY
	private var firstMidHitClockS: Double = Double.NaN
	private var firstMidHitSlot: Int = -1
	private var torWalkDeg: Double = 0.0
	private var interTorDeg: Double = 0.0
	private var locHingeDeg: Double = 0.0
	private var yrHingeDeg: Double = 0.0

	// Active clock, decimation, and onset tracking
	private var hasLastAcceptedWall: Boolean = false
	private var lastAcceptedWallSec: Double = 0.0
	private var hasPrevFrame: Boolean = false
	private var activeClockS: Double = 0.0
	private var locoFound: Boolean = false
	private var tLocoS: Double = 0.0
	private var locoConsecCount: Int = 0

	// Causal HMD EMA, 8-sample velocity lag, yaw rate, and standing height baseline
	private var phSmInitialized: Boolean = false
	private var phSmX: Double = 0.0
	private var phSmY: Double = 0.0
	private var phSmZ: Double = 0.0
	private var prevHmdYawRad: Double = 0.0

	private val vhLagT = DoubleArray(VH_LAG)
	private val vhLagX = DoubleArray(VH_LAG)
	private val vhLagZ = DoubleArray(VH_LAG)
	private var vhLagWrite: Int = 0
	private var vhLagCount: Int = 0

	private val yStandSamples = DoubleArray(Y_STAND_CAP)
	private val yStandScratch = DoubleArray(Y_STAND_CAP)
	private var yStandCount: Int = 0
	private var yStand: Double = 0.0

	private val dtHist = DoubleArray(DT_HIST_CAP)
	private val dtScratch = DoubleArray(DT_HIST_CAP)
	private var dtHistWrite: Int = 0
	private var dtHistCount: Int = 0

	// Pre-allocated SoA ring buffer (CAP = 2048 frames)
	private val bufActiveT = DoubleArray(CAP)
	private val bufPhY = DoubleArray(CAP)
	private val bufHmdWyDegS = DoubleArray(CAP)
	private val bufHmdFwdX = DoubleArray(CAP)
	private val bufHmdFwdZ = DoubleArray(CAP)
	private val bufVwUx = DoubleArray(CAP)
	private val bufVwUz = DoubleArray(CAP)
	private val bufIsWf = BooleanArray(CAP)
	private val bufIsLocoRaw = BooleanArray(CAP)

	private val bufTorFx = DoubleArray(CAP * 3)
	private val bufTorFz = DoubleArray(CAP * 3)
	private val bufSlotValid = BooleanArray(CAP * NUM_SLOTS)
	private val bufSlotDiffValid = BooleanArray(CAP * NUM_SLOTS)
	private val bufWLocX = DoubleArray(CAP * NUM_SLOTS)
	private val bufWLocZ = DoubleArray(CAP * NUM_SLOTS)
	private val bufWWorldX = DoubleArray(CAP * NUM_SLOTS)
	private val bufWWorldZ = DoubleArray(CAP * NUM_SLOTS)
	private val bufWMag = DoubleArray(CAP * NUM_SLOTS)

	private var bufHead: Int = 0
	private var bufCount: Int = 0

	// Previous frame rotation state for finite-difference angular velocity
	private val prevSlotValid = BooleanArray(NUM_SLOTS)
	private val prevSlotR = DoubleArray(NUM_SLOTS * 9)
	private val curSlotValid = BooleanArray(NUM_SLOTS)
	private val curSlotR = DoubleArray(NUM_SLOTS * 9)
	private val curHmdR = DoubleArray(9)

	// Pre-allocated skeleton extraction & solver scratch arrays (zero heap allocations)
	private val scratchHmdPos3 = FloatArray(3)
	private val scratchHmdRot4 = FloatArray(4)
	private val scratchBodyRots4 = FloatArray(NUM_SLOTS * 4)
	private val scratchBodyAgesMs = FloatArray(NUM_SLOTS)
	private val scratchBodyValid = BooleanArray(NUM_SLOTS)
	private val scratchAngDeg = DoubleArray(CAP)
	private val svdOut4 = DoubleArray(4)
	private var svdOutX: Double = 0.0
	private var svdOutZ: Double = 0.0
	private var svdOut2X: Double = 0.0
	private var svdOut2Z: Double = 0.0

	@Synchronized
	fun dismiss() {
		dismissed = true
		shiftDetected = false
		autoEvaluated = true
		firstMidHitClockS = Double.NaN
		firstMidHitSlot = -1
	}

	@Synchronized
	fun resetSession() {
		shiftDetected = false
		dismissed = false
		evaluated = false
		autoEvaluated = false
		nextPeriodicEvalClockS = Double.POSITIVE_INFINITY
		firstMidHitClockS = Double.NaN
		firstMidHitSlot = -1
		maxShiftDeg = 0.0
		dominantCue = CUE_NONE
		torWalkDeg = 0.0
		interTorDeg = 0.0
		locHingeDeg = 0.0
		yrHingeDeg = 0.0

		hasLastAcceptedWall = false
		lastAcceptedWallSec = 0.0
		activeClockS = 0.0
		locoFound = false
		tLocoS = 0.0

		yStandCount = 0
		yStand = 0.0
		dtHistWrite = 0
		dtHistCount = 0
		bufHead = 0
		bufCount = 0

		flushTransientWindow()
	}

	@Synchronized
	fun onUnpauseTracking() {
		flushTransientWindow()
	}

	@Synchronized
	fun onYawReset() {
		flushTransientWindow()
	}

	@Synchronized
	fun onPlayspaceYawShift() {
		flushTransientWindow()
	}

	@Synchronized
	fun onFullReset() {
		resetSession()
	}

	@Synchronized
	fun onMountingReset() {
		resetSession()
	}

	@Synchronized
	fun markCalibratedThisSession() {
		resetSession()
		autoEvaluated = true
		evaluated = true
		dismissed = true
	}

	@Synchronized
	fun snapshot(): ShiftSnapshot = ShiftSnapshot(
		shiftDetected = shiftDetected,
		maxShiftDeg = maxShiftDeg,
		dominantCue = dominantCue,
		dismissed = dismissed,
		evaluated = evaluated,
		torWalkDeg = torWalkDeg,
		interTorDeg = interTorDeg,
		locHingeDeg = locHingeDeg,
		yrHingeDeg = yrHingeDeg,
		tLocoS = tLocoS,
		activeElapsedS = activeClockS,
		locoFound = locoFound,
		thresholdDeg = shiftThresholdDeg,
		windowHorizonS = windowHorizonS,
	)

	/**
	 * Evaluates currently buffered frames (`[0 .. min(last, tLocoS + windowHorizonS)]`),
	 * useful for short recordings that finish before `tLocoS + windowHorizonS`.
	 */
	@Synchronized
	fun evaluateWindowNow(): ShiftSnapshot {
		if (!dismissed && !shiftDetected && !autoEvaluated) {
			evaluateWindowInternal()
			evaluated = true
			if (maxShiftDeg >= max(0.0, shiftThresholdDeg)) {
				shiftDetected = true
				autoEvaluated = true
			}
		}
		return snapshot()
	}

	/**
	 * Live skeleton ingestion called before `updateTransforms()`. Zero heap allocations.
	 */
	@JvmOverloads
	@Synchronized
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		hmdRecenterGuard: HmdRecenterGuard? = null,
	) {
		if (!enabled || shiftDetected || dismissed) return

		val guard = hmdRecenterGuard ?: skeleton.ikHeadingManager.hmdRecenterGuard
		val head = skeleton.headTracker
		if (skeleton.getPauseTracking() ||
			guard.isStabilizing ||
			head == null ||
			!head.status.sendData ||
			!head.hasPosition ||
			!head.hasRotation
		) {
			flushTransientWindow()
			return
		}

		val hmdAgeMs = if (head.lastDataTickNs > 0L) max(0.0, (nowNs - head.lastDataTickNs) * 1e-6) else 0.0
		if (hmdAgeMs > MAX_AGE_MS) {
			flushTransientWindow()
			return
		}

		val nowSec = nowNs * 1e-9
		// Early 50 Hz decimation check before reading boxed Quaternion/Vector3 getters
		if (hasLastAcceptedWall) {
			val rawDt = nowSec - lastAcceptedWallSec
			if (rawDt >= -0.5 && rawDt < MIN_DT_S) {
				return
			}
		}

		val hp = head.position
		val hq = head.getRotation()
		scratchHmdPos3[0] = hp.x
		scratchHmdPos3[1] = hp.y
		scratchHmdPos3[2] = hp.z
		scratchHmdRot4[0] = hq.x
		scratchHmdRot4[1] = hq.y
		scratchHmdRot4[2] = hq.z
		scratchHmdRot4[3] = hq.w

		val liveHip = liveTracker(skeleton.hipTracker)
		val liveWaist = liveTracker(skeleton.waistTracker)
		val liveChest = liveTracker(skeleton.chestTracker)
		val liveUpperChest = liveTracker(skeleton.upperChestTracker)
		val pelvis = liveHip ?: liveWaist
		val waist = liveWaist
		val chest = liveChest ?: liveUpperChest
		val hasSeparateWaist = (liveHip != null && liveWaist != null)

		packSkeletonSlot(SLOT_HIP, pelvis, nowNs)
		if (hasSeparateWaist) {
			packSkeletonSlot(SLOT_WAIST, waist, nowNs)
		} else {
			markScratchSlotInvalid(SLOT_WAIST)
		}
		packSkeletonSlot(SLOT_CHEST, chest, nowNs)
		packSkeletonSlot(SLOT_L_TH, skeleton.leftUpperLegTracker, nowNs)
		packSkeletonSlot(SLOT_R_TH, skeleton.rightUpperLegTracker, nowNs)
		packSkeletonSlot(SLOT_L_SH, skeleton.leftLowerLegTracker, nowNs)
		packSkeletonSlot(SLOT_R_SH, skeleton.rightLowerLegTracker, nowNs)

		stepSampleInternal(
			nowSec = nowSec,
			hmdPos3 = scratchHmdPos3,
			hmdRot4 = scratchHmdRot4,
			hmdValid = true,
			bodyRots4 = scratchBodyRots4,
			bodyValid = scratchBodyValid,
			hasWaist = hasSeparateWaist,
			hmdAgeMs = hmdAgeMs,
			bodyAgesMs = scratchBodyAgesMs,
			pauseTracking = false,
			hmdStabilizing = false,
		)
	}

	/**
	 * Direct zero-allocation sample ingestion for offline replay and deterministic tests.
	 */
	@JvmOverloads
	@Synchronized
	fun ingestSample(
		nowSec: Double,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		hmdValid: Boolean,
		bodyRots4: FloatArray,
		bodyValid: BooleanArray,
		hasWaist: Boolean = bodyValid.size > SLOT_WAIST && bodyValid[SLOT_WAIST],
		hmdAgeMs: Double = 0.0,
		bodyAgesMs: FloatArray? = null,
		pauseTracking: Boolean = false,
		hmdStabilizing: Boolean = false,
	) {
		if (!enabled || shiftDetected || dismissed) return
		stepSampleInternal(
			nowSec = nowSec,
			hmdPos3 = hmdPos3,
			hmdRot4 = hmdRot4,
			hmdValid = hmdValid,
			bodyRots4 = bodyRots4,
			bodyValid = bodyValid,
			hasWaist = hasWaist,
			hmdAgeMs = hmdAgeMs,
			bodyAgesMs = bodyAgesMs,
			pauseTracking = pauseTracking,
			hmdStabilizing = hmdStabilizing,
		)
	}

	private inline fun liveTracker(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

	private fun packSkeletonSlot(slot: Int, tr: Tracker?, nowNs: Long) {
		if (tr == null ||
			!tr.status.sendData ||
			!tr.hasRotation ||
			tr.needReset ||
			IkDefaults.isExternal6DofOptical(tr) ||
			!IkDefaults.isPhysicalBodyImuBase(tr) ||
			!tr.accelPolarityTrusted
		) {
			markScratchSlotInvalid(slot)
			return
		}
		val ageMs = if (tr.lastDataTickNs > 0L) max(0.0, (nowNs - tr.lastDataTickNs) * 1e-6) else 0.0
		if (ageMs > MAX_AGE_MS) {
			markScratchSlotInvalid(slot)
			return
		}
		val q = tr.getPhysicsRotation()
		val off = slot * 4
		scratchBodyRots4[off + 0] = q.x
		scratchBodyRots4[off + 1] = q.y
		scratchBodyRots4[off + 2] = q.z
		scratchBodyRots4[off + 3] = q.w
		scratchBodyAgesMs[slot] = ageMs.toFloat()
		scratchBodyValid[slot] = true
	}

	private fun markScratchSlotInvalid(slot: Int) {
		scratchBodyValid[slot] = false
		scratchBodyAgesMs[slot] = 1e9f
		val off = slot * 4
		scratchBodyRots4[off + 0] = 0f
		scratchBodyRots4[off + 1] = 0f
		scratchBodyRots4[off + 2] = 0f
		scratchBodyRots4[off + 3] = 1f
	}

	private fun flushTransientWindow() {
		hasPrevFrame = false
		phSmInitialized = false
		vhLagWrite = 0
		vhLagCount = 0
		locoConsecCount = 0
		prevSlotValid.fill(false)
	}

	private fun stepSampleInternal(
		nowSec: Double,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		hmdValid: Boolean,
		bodyRots4: FloatArray,
		bodyValid: BooleanArray,
		hasWaist: Boolean,
		hmdAgeMs: Double,
		bodyAgesMs: FloatArray?,
		pauseTracking: Boolean,
		hmdStabilizing: Boolean,
	) {
		if (!nowSec.isFinite() ||
			pauseTracking ||
			hmdStabilizing ||
			!hmdValid ||
			!hmdAgeMs.isFinite() ||
			hmdAgeMs > MAX_AGE_MS ||
			hmdPos3.size < 3 ||
			hmdRot4.size < 4
		) {
			flushTransientWindow()
			return
		}

		val px = hmdPos3[0].toDouble()
		val py = hmdPos3[1].toDouble()
		val pz = hmdPos3[2].toDouble()
		val hqx = hmdRot4[0].toDouble()
		val hqy = hmdRot4[1].toDouble()
		val hqz = hmdRot4[2].toDouble()
		val hqw = hmdRot4[3].toDouble()
		if (!px.isFinite() ||
			!py.isFinite() ||
			!pz.isFinite() ||
			!hqx.isFinite() ||
			!hqy.isFinite() ||
			!hqz.isFinite() ||
			!hqw.isFinite()
		) {
			flushTransientWindow()
			return
		}
		val hqNorm2 = hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw
		if (hqNorm2 <= 1e-8) {
			flushTransientWindow()
			return
		}

		// Decimate incoming ticks to ~50 Hz (minDtS = 0.019) and isolate gaps > 0.10 s
		var isGapOrFlush = !hasPrevFrame
		val dt: Double
		if (!hasLastAcceptedWall) {
			hasLastAcceptedWall = true
			lastAcceptedWallSec = nowSec
			dt = NOMINAL_DT_S
			isGapOrFlush = true
		} else {
			val rawDt = nowSec - lastAcceptedWallSec
			if (rawDt < -0.5) {
				flushTransientWindow()
				lastAcceptedWallSec = nowSec
				dt = NOMINAL_DT_S
				isGapOrFlush = true
			} else if (rawDt < MIN_DT_S) {
				return
			} else if (rawDt > GAP_DT_S) {
				flushTransientWindow()
				lastAcceptedWallSec = nowSec
				dt = NOMINAL_DT_S
				isGapOrFlush = true
			} else {
				lastAcceptedWallSec = nowSec
				if (!hasPrevFrame) {
					dt = NOMINAL_DT_S
					isGapOrFlush = true
				} else {
					dt = rawDt
				}
			}
		}

		val isDiffValid = !isGapOrFlush
		if (bufCount == 0 && !hasPrevFrame) {
			activeClockS = 0.0
		} else if (isDiffValid) {
			activeClockS += dt
		} else {
			activeClockS += NOMINAL_DT_S
		}

		if (isDiffValid) {
			dtHist[dtHistWrite] = dt
			dtHistWrite = (dtHistWrite + 1) % DT_HIST_CAP
			if (dtHistCount < DT_HIST_CAP) dtHistCount++
		}

		// Causal HMD EMA & 8-sample (~0.16 s) horizontal velocity
		if (!phSmInitialized) {
			phSmX = px
			phSmY = py
			phSmZ = pz
			phSmInitialized = true
		} else {
			val alpha = dt / (EMA_TAU_S + dt)
			phSmX += alpha * (px - phSmX)
			phSmY += alpha * (py - phSmY)
			phSmZ += alpha * (pz - phSmZ)
		}

		var vwUx = 0.0
		var vwUz = 0.0
		var spd = 0.0
		if (vhLagCount == VH_LAG) {
			val dtSpan = max(activeClockS - vhLagT[vhLagWrite], 1e-3)
			val vhX = (phSmX - vhLagX[vhLagWrite]) / dtSpan
			val vhZ = (phSmZ - vhLagZ[vhLagWrite]) / dtSpan
			spd = hypot(vhX, vhZ)
			val invSpd = 1.0 / max(spd, 1e-6)
			vwUx = vhX * invSpd
			vwUz = vhZ * invSpd
		}
		vhLagT[vhLagWrite] = activeClockS
		vhLagX[vhLagWrite] = phSmX
		vhLagZ[vhLagWrite] = phSmZ
		vhLagWrite = (vhLagWrite + 1) % VH_LAG
		if (vhLagCount < VH_LAG) vhLagCount++

		// HMD forward (-Rh[:, 2]_{xz}) and yaw rate
		IkMath.quatToMat3(hqx, hqy, hqz, hqw, curHmdR, 0)
		val hfxRaw = -curHmdR[2]
		val hfzRaw = -curHmdR[8]
		val hn = hypot(hfxRaw, hfzRaw)
		val fx: Double
		val fz: Double
		if (hn >= 0.25) {
			fx = hfxRaw
			fz = hfzRaw
		} else if (-curHmdR[5] > 0.0) {
			fx = -curHmdR[1]
			fz = -curHmdR[7]
		} else {
			fx = curHmdR[1]
			fz = curHmdR[7]
		}
		val hfNorm = max(hypot(fx, fz), 1e-12)
		val hmdFwdX = fx / hfNorm
		val hmdFwdZ = fz / hfNorm
		val hmdYawRad = atan2(hmdFwdX, hmdFwdZ)
		val hmdWyDegS = if (isDiffValid) {
			abs(IkMath.wrapDeg((hmdYawRad - prevHmdYawRad) * RAD_TO_DEG)) / max(dt, 1e-4)
		} else {
			0.0
		}
		prevHmdYawRad = hmdYawRad

		// Early standing baseline yStand (88th percentile over first 250 frames)
		if (yStandCount < Y_STAND_CAP) {
			yStandSamples[yStandCount++] = py
			yStand = computePercentile88(yStandSamples, yStandCount)
		}

		val isWf = (spd >= WF_MIN_SPD) &&
			((vwUx * hmdFwdX + vwUz * hmdFwdZ) > WF_MIN_DOT) &&
			(hmdWyDegS < WF_MAX_HMD_WY_DEG_S)
		val isBend = ((yStand - py) >= BEND_MIN_DROP_M) && (hmdWyDegS < BEND_MAX_HMD_WY_DEG_S)
		val isLoco = isWf || isBend

		// Append frame to pre-allocated SoA ring buffer
		val writeSlot: Int
		if (bufCount == CAP) {
			writeSlot = bufHead
			bufHead = (bufHead + 1) % CAP
		} else {
			writeSlot = (bufHead + bufCount) % CAP
			bufCount += 1
		}

		bufActiveT[writeSlot] = activeClockS
		bufPhY[writeSlot] = py
		bufHmdWyDegS[writeSlot] = hmdWyDegS
		bufHmdFwdX[writeSlot] = hmdFwdX
		bufHmdFwdZ[writeSlot] = hmdFwdZ
		bufVwUx[writeSlot] = vwUx
		bufVwUz[writeSlot] = vwUz
		bufIsWf[writeSlot] = isWf
		bufIsLocoRaw[writeSlot] = isLoco

		val invTwoDt = if (isDiffValid) 0.5 / max(dt, 1e-4) else 0.0
		val torOff = writeSlot * 3
		val slotBase = writeSlot * NUM_SLOTS

		for (k in 0 until NUM_SLOTS) {
			val qOff = k * 4
			val ageOk = bodyAgesMs == null ||
				(k < bodyAgesMs.size && bodyAgesMs[k].isFinite() && bodyAgesMs[k] <= MAX_AGE_MS)
			var ok = !(k == SLOT_WAIST && !hasWaist) &&
				k < bodyValid.size &&
				bodyValid[k] &&
				(qOff + 3 < bodyRots4.size) &&
				ageOk

			var qx = 0.0
			var qy = 0.0
			var qz = 0.0
			var qw = 1.0
			if (ok) {
				qx = bodyRots4[qOff + 0].toDouble()
				qy = bodyRots4[qOff + 1].toDouble()
				qz = bodyRots4[qOff + 2].toDouble()
				qw = bodyRots4[qOff + 3].toDouble()
				if (!qx.isFinite() ||
					!qy.isFinite() ||
					!qz.isFinite() ||
					!qw.isFinite() ||
					(qx * qx + qy * qy + qz * qz + qw * qw) <= 1e-8
				) {
					ok = false
				}
			}

			curSlotValid[k] = ok
			val outIdx = slotBase + k
			bufSlotValid[outIdx] = ok

			if (!ok) {
				bufSlotDiffValid[outIdx] = false
				bufWLocX[outIdx] = 0.0
				bufWLocZ[outIdx] = 0.0
				bufWWorldX[outIdx] = 0.0
				bufWWorldZ[outIdx] = 0.0
				bufWMag[outIdx] = 0.0
				if (k < 3) {
					bufTorFx[torOff + k] = 0.0
					bufTorFz[torOff + k] = 0.0
				}
				continue
			}

			val rOff = k * 9
			IkMath.quatToMat3(qx, qy, qz, qw, curSlotR, rOff)
			if (k < 3) {
				val fx = -curSlotR[rOff + 2]
				val fz = -curSlotR[rOff + 8]
				val fn = max(hypot(fx, fz), 1e-6)
				bufTorFx[torOff + k] = fx / fn
				bufTorFz[torOff + k] = fz / fn
			}

			val diffOk = isDiffValid && prevSlotValid[k]
			bufSlotDiffValid[outIdx] = diffOk
			if (diffOk) {
				// dR = R_t * R_{t-1}^T skew-symmetric extraction -> w_world & w_loc = R_t^T * w_world
				val r00 = curSlotR[rOff + 0]
				val r01 = curSlotR[rOff + 1]
				val r02 = curSlotR[rOff + 2]
				val r10 = curSlotR[rOff + 3]
				val r11 = curSlotR[rOff + 4]
				val r12 = curSlotR[rOff + 5]
				val r20 = curSlotR[rOff + 6]
				val r21 = curSlotR[rOff + 7]
				val r22 = curSlotR[rOff + 8]

				val p00 = prevSlotR[rOff + 0]
				val p01 = prevSlotR[rOff + 1]
				val p02 = prevSlotR[rOff + 2]
				val p10 = prevSlotR[rOff + 3]
				val p11 = prevSlotR[rOff + 4]
				val p12 = prevSlotR[rOff + 5]
				val p20 = prevSlotR[rOff + 6]
				val p21 = prevSlotR[rOff + 7]
				val p22 = prevSlotR[rOff + 8]

				val dR21 = r20 * p10 + r21 * p11 + r22 * p12
				val dR12 = r10 * p20 + r11 * p21 + r12 * p22
				val dR02 = r00 * p20 + r01 * p21 + r02 * p22
				val dR20 = r20 * p00 + r21 * p01 + r22 * p02
				val dR10 = r10 * p00 + r11 * p01 + r12 * p02
				val dR01 = r00 * p10 + r01 * p11 + r02 * p12

				val wx = (dR21 - dR12) * invTwoDt
				val wy = (dR02 - dR20) * invTwoDt
				val wz = (dR10 - dR01) * invTwoDt

				bufWWorldX[outIdx] = wx
				bufWWorldZ[outIdx] = wz
				bufWMag[outIdx] = hypot(wx, wz)
				bufWLocX[outIdx] = r00 * wx + r10 * wy + r20 * wz
				bufWLocZ[outIdx] = r02 * wx + r12 * wy + r22 * wz
			} else {
				bufWWorldX[outIdx] = 0.0
				bufWWorldZ[outIdx] = 0.0
				bufWMag[outIdx] = 0.0
				bufWLocX[outIdx] = 0.0
				bufWLocZ[outIdx] = 0.0
			}
		}

		System.arraycopy(curSlotValid, 0, prevSlotValid, 0, NUM_SLOTS)
		System.arraycopy(curSlotR, 0, prevSlotR, 0, NUM_SLOTS * 9)
		hasPrevFrame = true

		// Causal locomotion/bend onset t_loco
		locoConsecCount = min(CAP, locoConsecCount + 1)
		if (!locoFound) {
			val dtMed = computeDtMedian()
			val kW = max(5, (LOCO_WIN_S / max(dtMed, 1e-4)).roundToInt()).coerceAtMost(CAP)
			if (locoConsecCount >= kW && bufCount >= kW) {
				var locoHits = 0
				val startRel = bufCount - kW
				for (i in startRel until bufCount) {
					val idx = (bufHead + i) % CAP
					if (bufIsLocoRaw[idx]) locoHits++
				}
				if (locoHits >= (LOCO_MIN_FRAC * kW).toInt()) {
					locoFound = true
					val onsetIdx = (bufHead + startRel) % CAP
					tLocoS = bufActiveT[onsetIdx]
				}
			}
		}

		if (locoFound && !autoEvaluated && activeClockS >= tLocoS + windowHorizonS - 1e-9) {
			evaluateWindowInternal()
			evaluated = true
			autoEvaluated = true
			if (!dismissed && maxShiftDeg >= max(0.0, shiftThresholdDeg)) {
				shiftDetected = true
			} else {
				nextPeriodicEvalClockS = activeClockS + PERIODIC_EVAL_INTERVAL_S
				firstMidHitClockS = Double.NaN
				firstMidHitSlot = -1
			}
		} else if (autoEvaluated && !shiftDetected && !dismissed && activeClockS >= nextPeriodicEvalClockS - 1e-9) {
			nextPeriodicEvalClockS = activeClockS + PERIODIC_EVAL_INTERVAL_S
			evaluateMidSessionLocHingeInternal()
		}
	}

	/**
	 * Phase 2 mid-session sliding monitor using strictly yaw-drift-invariant Cue 3 (`loc_hinge`,
	 * `w_loc = R_adj^T * w_world`) on leg trackers (`L_TH..R_SH`) during upright straight forward
	 * walking (`isWf && yStand - phY < 0.15 m`). Excludes low-HMD bends/sitting/lying and torso
	 * gait roll to hold `0 / 28` corpus false alarms while catching short mid-session leg strap
	 * spins (`>= 12` frames, `ratio >= 10.0`, `>= 45 deg` gross or disjoint `>= 20 s` `>= 30 deg`).
	 * Zero heap allocations.
	 */
	private fun evaluateMidSessionLocHingeInternal() {
		if (bufCount <= 0) return
		val tMin = activeClockS - windowHorizonS - 1e-9
		var bestMid = 0.0
		var bestMidSlot = -1
		var bestGross = 0.0
		var anyMidQualified = false
		for (k in SLOT_L_TH..SLOT_R_SH) {
			var sxxLoc = 0.0
			var sxzLoc = 0.0
			var szzLoc = 0.0
			var cntLoc = 0

			for (i in 0 until bufCount) {
				val idx = (bufHead + i) % CAP
				if (bufActiveT[idx] < tMin) continue
				if (!bufIsWf[idx]) continue
				if ((yStand - bufPhY[idx]) >= MID_SESSION_MAX_DROP_M) continue
				val outIdx = idx * NUM_SLOTS + k
				if (!bufSlotDiffValid[outIdx]) continue
				val wm = bufWMag[outIdx]
				if (wm >= MID_SESSION_LOC_W_LEG) {
					val lx = bufWLocX[outIdx]
					val lz = bufWLocZ[outIdx]
					sxxLoc += wm * lx * lx
					sxzLoc += wm * lx * lz
					szzLoc += wm * lz * lz
					cntLoc++
				}
			}

			if (cntLoc >= MID_SESSION_LOC_GROSS_MIN_FRAMES) {
				if (solve2x2MajorAxis(sxxLoc, sxzLoc, szzLoc, MID_SESSION_LOC_GROSS_MIN_RATIO, primary = true)) {
					val deg = axialDeg(svdOutX, svdOutZ, 1.0, 0.0)
					if (deg > bestGross) bestGross = deg
					if (cntLoc >= MID_SESSION_LOC_MIN_FRAMES) {
						anyMidQualified = true
						if (deg > bestMid) {
							bestMid = deg
							bestMidSlot = k
						}
					}
				} else if (cntLoc >= MID_SESSION_LOC_MIN_FRAMES &&
					solve2x2MajorAxis(sxxLoc, sxzLoc, szzLoc, MID_SESSION_LOC_MIN_RATIO, primary = true)
				) {
					val deg = axialDeg(svdOutX, svdOutZ, 1.0, 0.0)
					anyMidQualified = true
					if (deg > bestMid) {
						bestMid = deg
						bestMidSlot = k
					}
				}
			}
		}

		val midThresh = max(max(0.0, shiftThresholdDeg), MID_SESSION_LOC_THRESHOLD_DEG)
		val grossThresh = max(midThresh, MID_SESSION_LOC_GROSS_DEG)
		if (bestGross >= grossThresh) {
			locHingeDeg = bestGross
			maxShiftDeg = bestGross
			dominantCue = CUE_LOC_HINGE
			shiftDetected = true
			evaluated = true
			firstMidHitClockS = Double.NaN
			firstMidHitSlot = -1
		} else if (bestMid >= midThresh) {
			if (firstMidHitSlot != bestMidSlot ||
				firstMidHitClockS.isNaN() ||
				(activeClockS - firstMidHitClockS) > MID_SESSION_CONFIRM_MAX_AGE_S
			) {
				firstMidHitClockS = activeClockS
				firstMidHitSlot = bestMidSlot
			} else if ((activeClockS - firstMidHitClockS) >= windowHorizonS - 1e-9) {
				locHingeDeg = bestMid
				maxShiftDeg = bestMid
				dominantCue = CUE_LOC_HINGE
				shiftDetected = true
				evaluated = true
				firstMidHitClockS = Double.NaN
				firstMidHitSlot = -1
			}
		} else if (anyMidQualified ||
			(!firstMidHitClockS.isNaN() && (activeClockS - firstMidHitClockS) > MID_SESSION_CONFIRM_MAX_AGE_S)
		) {
			firstMidHitClockS = Double.NaN
			firstMidHitSlot = -1
		}
	}

	private fun computeDtMedian(): Double {
		if (dtHistCount <= 0) return NOMINAL_DT_S
		System.arraycopy(dtHist, 0, dtScratch, 0, dtHistCount)
		return IkMath.medianInPlace(dtScratch, dtHistCount)
	}

	private fun computePercentile88(src: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count == 1) return src[0]
		System.arraycopy(src, 0, yStandScratch, 0, count)
		IkMath.sortInPlace(yStandScratch, count)
		return IkMath.percentileSorted(yStandScratch, count, Y_STAND_PCT * 100.0)
	}

	private fun evaluateWindowInternal() {
		if (bufCount <= 0) {
			torWalkDeg = 0.0
			interTorDeg = 0.0
			locHingeDeg = 0.0
			yrHingeDeg = 0.0
			maxShiftDeg = 0.0
			dominantCue = CUE_NONE
			return
		}

		val tLim = if (locoFound) tLocoS + windowHorizonS + 1e-9 else Double.POSITIVE_INFINITY
		var winCount = 0
		for (i in 0 until bufCount) {
			val idx = (bufHead + i) % CAP
			if (bufActiveT[idx] <= tLim) {
				winCount++
			} else {
				break
			}
		}
		if (winCount <= 0) {
			torWalkDeg = 0.0
			interTorDeg = 0.0
			locHingeDeg = 0.0
			yrHingeDeg = 0.0
			maxShiftDeg = 0.0
			dominantCue = CUE_NONE
			return
		}

		// Cue 1: Straight-walk torso forward (-R[:,2]_{xz}) vs smoothed walk direction vwU
		var maxTorWalk = 0.0
		var wfTotal = 0
		for (i in 0 until winCount) {
			val idx = (bufHead + i) % CAP
			if (bufIsWf[idx]) wfTotal++
		}
		if (wfTotal >= CUE1_MIN_WF_FRAMES) {
			for (k in 0..2) {
				var cnt = 0
				for (i in 0 until winCount) {
					val idx = (bufHead + i) % CAP
					if (!bufIsWf[idx]) continue
					if (!bufSlotValid[idx * NUM_SLOTS + k]) continue
					val torIdx = idx * 3 + k
					val fx = bufTorFx[torIdx]
					val fz = bufTorFz[torIdx]
					val vx = bufVwUx[idx]
					val vz = bufVwUz[idx]
					scratchAngDeg[cnt++] = atan2(fx * vz - fz * vx, fx * vx + fz * vz) * RAD_TO_DEG
				}
				if (cnt >= CUE1_MIN_WF_FRAMES) {
					maxTorWalk = max(maxTorWalk, abs(circMedDeg(scratchAngDeg, cnt)))
				}
			}
		}

		// Cue 2: Inter-torso pairwise agreement across active torso pairs (skipping slot 1 in 6T)
		var maxInterTor = 0.0
		maxInterTor = max(maxInterTor, evalInterTorsoPair(winCount, SLOT_HIP, SLOT_CHEST))
		maxInterTor = max(maxInterTor, evalInterTorsoPair(winCount, SLOT_WAIST, SLOT_CHEST))
		maxInterTor = max(maxInterTor, evalInterTorsoPair(winCount, SLOT_HIP, SLOT_WAIST))

		// Cue 3 (loc_hinge) and Cue 4 (yr_hinge)
		var maxLocHinge = 0.0
		var maxYrHinge = 0.0

		for (k in 0 until NUM_SLOTS) {
			val wThrLoc = if (k >= 5) {
				CUE3_W_SHIN
			} else if (k >= 3) {
				CUE3_W_THIGH
			} else {
				CUE3_W_TORSO
			}
			var sxxLoc = 0.0
			var sxzLoc = 0.0
			var szzLoc = 0.0
			var cntLoc = 0

			var sxxYr = 0.0
			var sxzYr = 0.0
			var szzYr = 0.0
			var cntYr = 0

			val isShin = (k == SLOT_L_SH || k == SLOT_R_SH)
			val isTorso = (k < 3)

			for (i in 0 until winCount) {
				val idx = (bufHead + i) % CAP
				val outIdx = idx * NUM_SLOTS + k
				if (!bufSlotDiffValid[outIdx]) continue

				val isWf = bufIsWf[idx]
				val isBend = ((yStand - bufPhY[idx]) >= BEND_MIN_DROP_M) &&
					(bufHmdWyDegS[idx] < BEND_MAX_HMD_WY_DEG_S)
				val isLoco = isWf || isBend
				val wm = bufWMag[outIdx]

				val activeLoc = if (k >= 3) isLoco else isBend
				if (activeLoc && wm >= wThrLoc) {
					val lx = bufWLocX[outIdx]
					val lz = bufWLocZ[outIdx]
					sxxLoc += wm * lx * lx
					sxzLoc += wm * lx * lz
					szzLoc += wm * lz * lz
					cntLoc++
				}

				if (isShin && isWf && wm >= CUE4_SHIN_W_MIN) {
					val wx = bufWWorldX[outIdx]
					val wz = bufWWorldZ[outIdx]
					val fx = bufVwUx[idx]
					val fz = bufVwUz[idx]
					val rx = -fz
					val rz = fx
					val pR = wx * rx + wz * rz
					val pF = wx * fx + wz * fz
					sxxYr += wm * pR * pR
					sxzYr += wm * pR * pF
					szzYr += wm * pF * pF
					cntYr++
				} else if (isTorso && isBend && wm >= CUE4_TORSO_W_MIN) {
					val wx = bufWWorldX[outIdx]
					val wz = bufWWorldZ[outIdx]
					val fx = bufHmdFwdX[idx]
					val fz = bufHmdFwdZ[idx]
					val rx = -fz
					val rz = fx
					val pR = wx * rx + wz * rz
					val pF = wx * fx + wz * fz
					sxxYr += wm * pR * pR
					sxzYr += wm * pR * pF
					szzYr += wm * pF * pF
					cntYr++
				}
			}

			if (cntLoc >= CUE3_MIN_FRAMES && solve2x2MajorAxis(sxxLoc, sxzLoc, szzLoc, CUE3_MIN_RATIO, primary = true)) {
				maxLocHinge = max(maxLocHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			}

			if (isShin &&
				cntYr >= CUE4_SHIN_MIN_FRAMES &&
				solve2x2MajorAxis(sxxYr, sxzYr, szzYr, CUE4_SHIN_MIN_RATIO, primary = true)
			) {
				maxYrHinge = max(maxYrHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			} else if (isTorso &&
				cntYr >= CUE4_TORSO_MIN_FRAMES &&
				solve2x2MajorAxis(sxxYr, sxzYr, szzYr, CUE4_TORSO_MIN_RATIO, primary = true)
			) {
				maxYrHinge = max(maxYrHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			}
		}

		// Bilateral shin-vs-shin (5, 6) world hinge consistency during straight walk
		var sxxL = 0.0
		var sxzL = 0.0
		var szzL = 0.0
		var sxxR = 0.0
		var sxzR = 0.0
		var szzR = 0.0
		var cntBilat = 0
		for (i in 0 until winCount) {
			val idx = (bufHead + i) % CAP
			if (!bufIsWf[idx]) continue
			val outL = idx * NUM_SLOTS + SLOT_L_SH
			val outR = idx * NUM_SLOTS + SLOT_R_SH
			if (!bufSlotDiffValid[outL] || !bufSlotDiffValid[outR]) continue
			val wmL = bufWMag[outL]
			val wmR = bufWMag[outR]
			if (wmL < CUE4_BILAT_W_MIN || wmR < CUE4_BILAT_W_MIN) continue

			val fx = bufVwUx[idx]
			val fz = bufVwUz[idx]
			val rx = -fz
			val rz = fx

			val wLx = bufWWorldX[outL]
			val wLz = bufWWorldZ[outL]
			val lR = wLx * rx + wLz * rz
			val lF = wLx * fx + wLz * fz
			sxxL += wmL * lR * lR
			sxzL += wmL * lR * lF
			szzL += wmL * lF * lF

			val wRx = bufWWorldX[outR]
			val wRz = bufWWorldZ[outR]
			val rR = wRx * rx + wRz * rz
			val rF = wRx * fx + wRz * fz
			sxxR += wmR * rR * rR
			sxzR += wmR * rR * rF
			szzR += wmR * rF * rF

			cntBilat++
		}
		if (cntBilat >= CUE4_BILAT_MIN_FRAMES &&
			solve2x2MajorAxis(sxxL, sxzL, szzL, CUE4_BILAT_MIN_RATIO, primary = true) &&
			solve2x2MajorAxis(sxxR, sxzR, szzR, CUE4_BILAT_MIN_RATIO, primary = false)
		) {
			maxYrHinge = max(maxYrHinge, CUE4_BILAT_SCALE * axialDeg(svdOutX, svdOutZ, svdOut2X, svdOut2Z))
		}

		torWalkDeg = maxTorWalk
		interTorDeg = maxInterTor
		locHingeDeg = maxLocHinge
		yrHingeDeg = maxYrHinge

		var bestDeg = maxTorWalk
		var bestCue = CUE_TOR_WALK
		if (maxInterTor > bestDeg) {
			bestDeg = maxInterTor
			bestCue = CUE_INTER_TOR
		}
		if (maxLocHinge > bestDeg) {
			bestDeg = maxLocHinge
			bestCue = CUE_LOC_HINGE
		}
		if (maxYrHinge > bestDeg) {
			bestDeg = maxYrHinge
			bestCue = CUE_YR_HINGE
		}
		maxShiftDeg = bestDeg
		dominantCue = if (bestDeg > 0.0) bestCue else CUE_NONE
	}

	private fun evalInterTorsoPair(winCount: Int, slotA: Int, slotB: Int): Double {
		var cnt = 0
		for (i in 0 until winCount) {
			val idx = (bufHead + i) % CAP
			val base = idx * NUM_SLOTS
			if (!bufSlotValid[base + slotA] || !bufSlotValid[base + slotB]) continue
			val torBase = idx * 3
			val fax = bufTorFx[torBase + slotA]
			val faz = bufTorFz[torBase + slotA]
			val fbx = bufTorFx[torBase + slotB]
			val fbz = bufTorFz[torBase + slotB]
			scratchAngDeg[cnt++] = atan2(fax * fbz - faz * fbx, fax * fbx + faz * fbz) * RAD_TO_DEG
		}
		if (cnt <= 0) return 0.0
		return abs(circMedDeg(scratchAngDeg, cnt))
	}

	private fun circMedDeg(angDeg: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		var sumSin = 0.0
		var sumCos = 0.0
		for (i in 0 until count) {
			val rad = angDeg[i] * DEG_TO_RAD
			sumSin += sin(rad)
			sumCos += cos(rad)
		}
		val c0Deg = atan2(sumSin / count, sumCos / count) * RAD_TO_DEG
		for (i in 0 until count) {
			angDeg[i] = IkMath.wrapDeg(angDeg[i] - c0Deg)
		}
		val medRel = IkMath.medianInPlace(angDeg, count)
		return IkMath.wrapDeg(c0Deg + medRel)
	}

	private fun solve2x2MajorAxis(
		sxx: Double,
		sxz: Double,
		szz: Double,
		minRatio: Double,
		primary: Boolean,
	): Boolean {
		IkMath.svd2x2ScatterInto(sxx, sxz, szz, svdOut4)
		val ux = svdOut4[0]
		val uz = svdOut4[1]
		val lam1 = svdOut4[2]
		val lam0 = svdOut4[3]
		if (lam1 <= 1e-6 || lam1 / max(lam0, 1e-8) < minRatio) {
			return false
		}
		if (primary) {
			svdOutX = ux
			svdOutZ = uz
		} else {
			svdOut2X = ux
			svdOut2Z = uz
		}
		return true
	}

	private fun axialDeg(ux: Double, uz: Double, vx: Double, vz: Double): Double {
		val d = ux * vx + uz * vz
		val c = ux * vz - uz * vx
		return abs(0.5 * atan2(2.0 * c * d, d * d - c * c) * RAD_TO_DEG)
	}
}

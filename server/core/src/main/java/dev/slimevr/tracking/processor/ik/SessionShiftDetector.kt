package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Clean-room causal active-motion session-shift detector backed directly by [SharedRawPoseRing]
 * and [PostureAndStandingState] (zero private derived ring arrays, zero private `yStand`).
 *
 * Phase 1 evaluates four physical cues over `[0 .. t_loco + windowHorizonS]` (`20 s`):
 * `tor_walk`, `inter_tor`, `loc_hinge`, and `yr_hinge` (plus bilateral shin consistency).
 * Phase 2 monitors upright forward walking (`isWf && yStandValid && yStandM - py < 0.15 m`)
 * every `5.0 s` strictly on yaw-drift-invariant Cue 3 (`loc_hinge`) over legs (`L_TH..R_SH`).
 *
 * Strictly zero heap allocations on hot ticks and evaluations; Android API 26 safe.
 */
class SessionShiftDetector @JvmOverloads constructor(
	shiftThresholdDeg: Double = DEFAULT_SHIFT_THRESHOLD_DEG,
	windowHorizonS: Double = DEFAULT_WINDOW_HORIZON_S,
	private val boundRing: SharedRawPoseRing? = null,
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

	private class HmdWalkState {
		var smInit: Boolean = false
		var smX: Double = 0.0
		var smY: Double = 0.0
		var smZ: Double = 0.0
		var hasPrevYaw: Boolean = false
		var prevYawRad: Double = 0.0
		val lagT = DoubleArray(VH_LAG)
		val lagX = DoubleArray(VH_LAG)
		val lagZ = DoubleArray(VH_LAG)
		var lagWrite: Int = 0
		var lagCount: Int = 0
		var spd: Double = 0.0
		var vwUx: Double = 0.0
		var vwUz: Double = 0.0
		var fwdX: Double = 0.0
		var fwdZ: Double = 0.0
		var wyDegS: Double = 0.0

		fun reset() {
			smInit = false
			hasPrevYaw = false
			lagWrite = 0
			lagCount = 0
			spd = 0.0
			vwUx = 0.0
			vwUz = 0.0
			fwdX = 0.0
			fwdZ = 0.0
			wyDegS = 0.0
		}

		fun step(
			activeT: Double,
			dt: Double,
			isDiffValid: Boolean,
			px: Double,
			py: Double,
			pz: Double,
			hqx: Double,
			hqy: Double,
			hqz: Double,
			hqw: Double,
			tmpR9: DoubleArray,
		) {
			if (!smInit) {
				smX = px
				smY = py
				smZ = pz
				smInit = true
			} else {
				val alpha = dt / (EMA_TAU_S + dt)
				smX += alpha * (px - smX)
				smY += alpha * (py - smY)
				smZ += alpha * (pz - smZ)
			}
			if (lagCount == VH_LAG) {
				val dtSpan = max(activeT - lagT[lagWrite], 1e-3)
				val vhX = (smX - lagX[lagWrite]) / dtSpan
				val vhZ = (smZ - lagZ[lagWrite]) / dtSpan
				spd = hypot(vhX, vhZ)
				val invSpd = 1.0 / max(spd, 1e-6)
				vwUx = vhX * invSpd
				vwUz = vhZ * invSpd
			} else {
				spd = 0.0
				vwUx = 0.0
				vwUz = 0.0
			}
			lagT[lagWrite] = activeT
			lagX[lagWrite] = smX
			lagZ[lagWrite] = smZ
			lagWrite = (lagWrite + 1) % VH_LAG
			if (lagCount < VH_LAG) lagCount++

			IkMath.quatToMat3(hqx, hqy, hqz, hqw, tmpR9, 0)
			val hfxRaw = -tmpR9[2]
			val hfzRaw = -tmpR9[8]
			val fx: Double
			val fz: Double
			if (hypot(hfxRaw, hfzRaw) >= 0.25) {
				fx = hfxRaw
				fz = hfzRaw
			} else if (-tmpR9[5] > 0.0) {
				fx = -tmpR9[1]
				fz = -tmpR9[7]
			} else {
				fx = tmpR9[1]
				fz = tmpR9[7]
			}
			val hfNorm = max(hypot(fx, fz), 1e-12)
			fwdX = fx / hfNorm
			fwdZ = fz / hfNorm
			val yawRad = atan2(fwdX, fwdZ)
			wyDegS = if (isDiffValid && hasPrevYaw) {
				abs(IkMath.wrapDeg((yawRad - prevYawRad) * RAD_TO_DEG)) / max(dt, 1e-4)
			} else {
				0.0
			}
			prevYawRad = yawRad
			hasPrevYaw = true
		}
	}

	companion object {
		const val NUM_SLOTS = SharedRawPoseRing.CORE_SLOTS
		const val SLOT_HIP = IkDefaults.IMU_HIP
		const val SLOT_WAIST = IkDefaults.IMU_WAIST
		const val SLOT_CHEST = IkDefaults.IMU_CHEST
		const val SLOT_L_TH = IkDefaults.IMU_L_THIGH
		const val SLOT_R_TH = IkDefaults.IMU_R_THIGH
		const val SLOT_L_SH = IkDefaults.IMU_L_SHIN
		const val SLOT_R_SH = IkDefaults.IMU_R_SHIN

		const val CAP = SharedRawPoseRing.CAP
		const val MIN_DT_S = SharedRawPoseRing.DEFAULT_MIN_DT_S
		const val NOMINAL_DT_S = 0.020
		const val GAP_DT_S = SharedRawPoseRing.GAP_DT_S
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

		private const val FRAME_VALID = 1
		private const val FRAME_DIFF_VALID = 2
		private const val FRAME_IS_WF = 4
		private const val FRAME_IS_LOCO = 8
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

	private var lastRing: SharedRawPoseRing? = boundRing
	private var lastPosture: PostureAndStandingState? = null
	private var lastProcessedSeq: Long = boundRing?.totalWritten ?: 0L
	private var winStartSeq: Long = Long.MAX_VALUE
	private var hasAcceptedAnyFrame: Boolean = false
	private var hasLastAcceptedWall: Boolean = false
	private var lastAcceptedWallSec: Double = 0.0
	private var hasPrevFrame: Boolean = false
	private var activeClockS: Double = 0.0
	private var locoFound: Boolean = false
	private var tLocoS: Double = 0.0
	private var locoConsecCount: Int = 0

	// Compact per-ring-slot onset metadata indexed by sharedRing.ringIdx(seq) (18 KiB total)
	private val bufActiveT = DoubleArray(CAP)
	private val bufFrameFlags = ByteArray(CAP)
	private val dtHist = DoubleArray(DT_HIST_CAP)
	private val dtScratch = DoubleArray(DT_HIST_CAP)
	private var dtHistWrite: Int = 0
	private var dtHistCount: Int = 0

	private val onlineHmd = HmdWalkState()
	private val evalHmd = HmdWalkState()
	private var evalDt: Double = NOMINAL_DT_S

	// Zero-allocation evaluation scratch buffers
	private val scratchAngDeg = DoubleArray(CAP)
	private val tmpHmdR9 = DoubleArray(9)
	private val tmpCurR9 = DoubleArray(9)
	private val tmpPrevR9 = DoubleArray(9)
	private val svdOut4 = DoubleArray(4)
	private val scatterLoc = DoubleArray(NUM_SLOTS * 3)
	private val cntLoc7 = IntArray(NUM_SLOTS)
	private val scatterYr = DoubleArray(NUM_SLOTS * 3)
	private val cntYr7 = IntArray(NUM_SLOTS)
	private val scatterBilat = DoubleArray(6)

	private var torFxOut: Double = 0.0
	private var torFzOut: Double = 0.0
	private var omegaWxOut: Double = 0.0
	private var omegaWzOut: Double = 0.0
	private var omegaMagOut: Double = 0.0
	private var omegaLxOut: Double = 0.0
	private var omegaLzOut: Double = 0.0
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
	fun reset() = resetSession()

	@Synchronized
	fun onResetOrPause() = flushTransientWindow()

	@Synchronized
	fun onUnpauseTracking() = flushTransientWindow()

	@Synchronized
	fun onYawReset() = flushTransientWindow()

	@Synchronized
	fun onPlayspaceYawShift() = flushTransientWindow()

	@Synchronized
	fun onFullReset() = resetSession()

	@Synchronized
	fun onMountingReset() = resetSession()

	@Synchronized
	fun resetSession() {
		shiftDetected = false
		dismissed = false
		evaluated = false
		autoEvaluated = false
		nextPeriodicEvalClockS = Double.POSITIVE_INFINITY
		firstMidHitClockS = Double.NaN
		firstMidHitSlot = -1
		clearCueScores()
		lastProcessedSeq = (boundRing ?: lastRing)?.totalWritten ?: 0L
		winStartSeq = Long.MAX_VALUE
		hasAcceptedAnyFrame = false
		hasLastAcceptedWall = false
		lastAcceptedWallSec = 0.0
		activeClockS = 0.0
		locoFound = false
		tLocoS = 0.0
		dtHistWrite = 0
		dtHistCount = 0
		flushTransientWindow()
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

	/** Evaluates currently buffered frames (`[0 .. min(last, tLocoS + windowHorizonS)]`). */
	@JvmOverloads
	@Synchronized
	fun evaluateWindowNow(
		sharedRing: SharedRawPoseRing? = lastRing ?: boundRing,
		posture: PostureAndStandingState? = lastPosture,
	): ShiftSnapshot {
		if (!dismissed && !shiftDetected && !autoEvaluated) {
			if (sharedRing != null && posture != null) {
				evaluateWindowInternal(sharedRing, posture, sharedRing.totalWritten)
			} else {
				clearCueScores()
			}
			evaluated = true
			if (maxShiftDeg >= max(0.0, shiftThresholdDeg)) {
				shiftDetected = true
				autoEvaluated = true
			}
		}
		return snapshot()
	}

	/**
	 * Advances onset tracking and triggers Phase-1 (`1x`) and Phase-2 (`every 5.0 s`) shift checks
	 * directly from [sharedRing] and [posture] on the pose thread. Zero heap allocations.
	 */
	@JvmOverloads
	@Synchronized
	fun stepFromSharedRing(
		sharedRing: SharedRawPoseRing,
		posture: PostureAndStandingState,
		nowNs: Long = System.nanoTime(),
	) {
		lastRing = sharedRing
		lastPosture = posture
		if (!enabled || shiftDetected || dismissed) return

		val curTotal = sharedRing.totalWritten
		val minAllowed = max(sharedRing.oldestSeq(), sharedRing.shiftMinSeq)
		if (curTotal < lastProcessedSeq) {
			lastProcessedSeq = minAllowed
			winStartSeq = Long.MAX_VALUE
			hasAcceptedAnyFrame = false
			flushTransientWindow()
		}
		if (minAllowed > lastProcessedSeq) {
			lastProcessedSeq = minAllowed
			flushTransientWindow()
		}
		if (winStartSeq != Long.MAX_VALUE && minAllowed > winStartSeq) {
			winStartSeq = minAllowed
		}
		if (curTotal <= lastProcessedSeq) return

		var seq = lastProcessedSeq
		while (seq < curTotal) {
			processSingleRingFrame(sharedRing, posture, seq)
			seq++
			if (shiftDetected || dismissed) break
		}
		lastProcessedSeq = curTotal
	}

	private fun flushTransientWindow() {
		hasPrevFrame = false
		onlineHmd.reset()
		locoConsecCount = 0
	}

	private fun clearCueScores() {
		torWalkDeg = 0.0
		interTorDeg = 0.0
		locHingeDeg = 0.0
		yrHingeDeg = 0.0
		maxShiftDeg = 0.0
		dominantCue = CUE_NONE
	}

	private fun processSingleRingFrame(ring: SharedRawPoseRing, posture: PostureAndStandingState, seq: Long) {
		val idx = ring.ringIdx(seq)
		val f = ring.flags[idx].toInt()
		if ((f and SharedRawPoseRing.FLAG_HMD_VALID.toInt()) == 0) {
			bufFrameFlags[idx] = 0
			flushTransientWindow()
			return
		}

		val nowSec = ring.tSec[idx]
		val pOff = idx * 3
		val px = ring.ph[pOff].toDouble()
		val py = ring.ph[pOff + 1].toDouble()
		val pz = ring.ph[pOff + 2].toDouble()
		val qOff = idx * 4
		val hqx = ring.hmdRot[qOff].toDouble()
		val hqy = ring.hmdRot[qOff + 1].toDouble()
		val hqz = ring.hmdRot[qOff + 2].toDouble()
		val hqw = ring.hmdRot[qOff + 3].toDouble()
		if (!nowSec.isFinite() ||
			!px.isFinite() ||
			!py.isFinite() ||
			!pz.isFinite() ||
			!hqx.isFinite() ||
			!hqy.isFinite() ||
			!hqz.isFinite() ||
			!hqw.isFinite() ||
			(hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw) <= 1e-8
		) {
			bufFrameFlags[idx] = 0
			flushTransientWindow()
			return
		}

		val flagGap = (f and SharedRawPoseRing.FLAG_GAP_BEFORE.toInt()) != 0
		val isDiffValid: Boolean
		val dt: Double
		if (!hasLastAcceptedWall || !hasPrevFrame || flagGap) {
			flushTransientWindow()
			dt = NOMINAL_DT_S
			isDiffValid = false
		} else {
			val rawDt = nowSec - lastAcceptedWallSec
			if (rawDt < -0.5 || rawDt > GAP_DT_S || rawDt <= 1e-6) {
				flushTransientWindow()
				dt = NOMINAL_DT_S
				isDiffValid = false
			} else {
				dt = rawDt
				isDiffValid = true
			}
		}
		hasLastAcceptedWall = true
		lastAcceptedWallSec = nowSec

		if (!hasAcceptedAnyFrame) {
			hasAcceptedAnyFrame = true
			activeClockS = 0.0
			winStartSeq = seq
		} else {
			activeClockS += if (isDiffValid) dt else NOMINAL_DT_S
		}
		if (isDiffValid) {
			dtHist[dtHistWrite] = dt
			dtHistWrite = (dtHistWrite + 1) % DT_HIST_CAP
			if (dtHistCount < DT_HIST_CAP) dtHistCount++
		}

		onlineHmd.step(activeClockS, dt, isDiffValid, px, py, pz, hqx, hqy, hqz, hqw, tmpHmdR9)
		hasPrevFrame = true

		val yStandOk = posture.yStandValid && posture.yStandM.isFinite()
		val isWf = (onlineHmd.spd >= WF_MIN_SPD) &&
			((onlineHmd.vwUx * onlineHmd.fwdX + onlineHmd.vwUz * onlineHmd.fwdZ) > WF_MIN_DOT) &&
			(onlineHmd.wyDegS < WF_MAX_HMD_WY_DEG_S)
		val isBend = yStandOk &&
			((posture.yStandM - py) >= BEND_MIN_DROP_M) &&
			(onlineHmd.wyDegS < BEND_MAX_HMD_WY_DEG_S)
		val isLoco = isWf || isBend

		var frameFlags = FRAME_VALID
		if (isDiffValid) frameFlags = frameFlags or FRAME_DIFF_VALID
		if (isWf) frameFlags = frameFlags or FRAME_IS_WF
		if (isLoco) frameFlags = frameFlags or FRAME_IS_LOCO
		bufActiveT[idx] = activeClockS
		bufFrameFlags[idx] = frameFlags.toByte()

		locoConsecCount = min(CAP, locoConsecCount + 1)
		if (!locoFound) {
			val floorSeq = max(ring.oldestSeq(), max(ring.shiftMinSeq, winStartSeq))
			val availCount = (seq - floorSeq + 1L).coerceAtMost(CAP.toLong()).toInt()
			val kW = max(5, (LOCO_WIN_S / max(computeDtMedian(), 1e-4)).roundToInt()).coerceAtMost(CAP)
			if (locoConsecCount >= kW && availCount >= kW) {
				var locoHits = 0
				val onsetSeq = seq - kW + 1L
				var s = onsetSeq
				while (s <= seq) {
					if ((bufFrameFlags[ring.ringIdx(s)].toInt() and FRAME_IS_LOCO) != 0) locoHits++
					s++
				}
				if (locoHits >= (LOCO_MIN_FRAC * kW).toInt()) {
					locoFound = true
					tLocoS = bufActiveT[ring.ringIdx(onsetSeq)]
				}
			}
		}

		if (locoFound && !autoEvaluated && activeClockS >= tLocoS + windowHorizonS - 1e-9) {
			evaluateWindowInternal(ring, posture, seq + 1L)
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
			evaluateMidSessionLocHingeInternal(ring, posture, seq + 1L)
		}
	}

	private fun evaluateWindowInternal(ring: SharedRawPoseRing, posture: PostureAndStandingState, curEndSeq: Long) {
		if (!hasAcceptedAnyFrame || winStartSeq == Long.MAX_VALUE) {
			clearCueScores()
			return
		}
		val evalStart = max(ring.oldestSeq(), max(ring.shiftMinSeq, winStartSeq))
		val tLim = if (locoFound) tLocoS + windowHorizonS + 1e-9 else Double.POSITIVE_INFINITY
		var evalEnd = evalStart
		var validCount = 0
		var wfTotal = 0
		var s = evalStart
		while (s < curEndSeq) {
			val idx = ring.ringIdx(s)
			val ff = bufFrameFlags[idx].toInt()
			if ((ff and FRAME_VALID) != 0) {
				if (bufActiveT[idx] > tLim) break
				validCount++
				if ((ff and FRAME_IS_WF) != 0) wfTotal++
			}
			s++
			evalEnd = s
		}
		if (validCount <= 0 || evalEnd <= evalStart) {
			clearCueScores()
			return
		}

		torWalkDeg = if (wfTotal >= CUE1_MIN_WF_FRAMES) evalCue1TorWalk(ring, evalStart, evalEnd) else 0.0
		interTorDeg = max(
			evalInterTorsoPair(ring, evalStart, evalEnd, SLOT_HIP, SLOT_CHEST),
			max(
				evalInterTorsoPair(ring, evalStart, evalEnd, SLOT_WAIST, SLOT_CHEST),
				evalInterTorsoPair(ring, evalStart, evalEnd, SLOT_HIP, SLOT_WAIST),
			),
		)
		evalCue3And4Hinges(ring, posture, evalStart, evalEnd)

		var bestDeg = torWalkDeg
		var bestCue = CUE_TOR_WALK
		if (interTorDeg > bestDeg) {
			bestDeg = interTorDeg
			bestCue = CUE_INTER_TOR
		}
		if (locHingeDeg > bestDeg) {
			bestDeg = locHingeDeg
			bestCue = CUE_LOC_HINGE
		}
		if (yrHingeDeg > bestDeg) {
			bestDeg = yrHingeDeg
			bestCue = CUE_YR_HINGE
		}
		maxShiftDeg = bestDeg
		dominantCue = if (bestDeg > 0.0) bestCue else CUE_NONE
	}

	private fun evalCue1TorWalk(ring: SharedRawPoseRing, evalStart: Long, evalEnd: Long): Double {
		var maxTorWalk = 0.0
		for (k in 0..2) {
			evalHmd.reset()
			var cnt = 0
			var s = evalStart
			while (s < evalEnd) {
				val idx = ring.ringIdx(s)
				if (stepEvalHmd(ring, s, evalStart) &&
					evalHmd.lagCount == VH_LAG &&
					(bufFrameFlags[idx].toInt() and FRAME_IS_WF) != 0 &&
					isSlotValid(ring, idx, k)
				) {
					computeTorsoFwd(ring, idx, k)
					val fx = torFxOut
					val fz = torFzOut
					val vx = evalHmd.vwUx
					val vz = evalHmd.vwUz
					scratchAngDeg[cnt++] = atan2(fx * vz - fz * vx, fx * vx + fz * vz) * RAD_TO_DEG
				}
				s++
			}
			if (cnt >= CUE1_MIN_WF_FRAMES) {
				maxTorWalk = max(maxTorWalk, abs(circMedDeg(scratchAngDeg, cnt)))
			}
		}
		return maxTorWalk
	}

	private fun evalInterTorsoPair(ring: SharedRawPoseRing, evalStart: Long, evalEnd: Long, slotA: Int, slotB: Int): Double {
		var cnt = 0
		var s = evalStart
		while (s < evalEnd) {
			val idx = ring.ringIdx(s)
			if ((bufFrameFlags[idx].toInt() and FRAME_VALID) != 0 &&
				isSlotValid(ring, idx, slotA) &&
				isSlotValid(ring, idx, slotB)
			) {
				computeTorsoFwd(ring, idx, slotA)
				val fax = torFxOut
				val faz = torFzOut
				computeTorsoFwd(ring, idx, slotB)
				val fbx = torFxOut
				val fbz = torFzOut
				scratchAngDeg[cnt++] = atan2(fax * fbz - faz * fbx, fax * fbx + faz * fbz) * RAD_TO_DEG
			}
			s++
		}
		return if (cnt > 0) abs(circMedDeg(scratchAngDeg, cnt)) else 0.0
	}

	private fun evalCue3And4Hinges(
		ring: SharedRawPoseRing,
		posture: PostureAndStandingState,
		evalStart: Long,
		evalEnd: Long,
	) {
		scatterLoc.fill(0.0)
		cntLoc7.fill(0)
		scatterYr.fill(0.0)
		cntYr7.fill(0)
		scatterBilat.fill(0.0)
		var cntBilat = 0

		val yStandOk = posture.yStandValid && posture.yStandM.isFinite()
		val yStand = if (yStandOk) posture.yStandM else 0.0

		evalHmd.reset()
		var s = evalStart
		while (s < evalEnd) {
			val idx = ring.ringIdx(s)
			if (!stepEvalHmd(ring, s, evalStart) || s <= evalStart || (bufFrameFlags[idx].toInt() and FRAME_DIFF_VALID) == 0) {
				s++
				continue
			}
			val prevIdx = ring.ringIdx(s - 1L)
			if ((bufFrameFlags[prevIdx].toInt() and FRAME_VALID) == 0) {
				s++
				continue
			}

			val isWf = (bufFrameFlags[idx].toInt() and FRAME_IS_WF) != 0
			val py = ring.ph[idx * 3 + 1].toDouble()
			val isBend = yStandOk && ((yStand - py) >= BEND_MIN_DROP_M) && (evalHmd.wyDegS < BEND_MAX_HMD_WY_DEG_S)
			val isLoco = isWf || isBend
			if (!isLoco) {
				s++
				continue
			}

			val invTwoDt = 0.5 / max(evalDt, 1e-4)
			val vwReady = evalHmd.lagCount == VH_LAG
			var hasLSh = false
			var wLx = 0.0
			var wLz = 0.0
			var wmL = 0.0

			for (k in 0 until NUM_SLOTS) {
				if (!isSlotValid(ring, idx, k) || !isSlotValid(ring, prevIdx, k)) continue
				computeOmegaAtFrame(ring, idx, prevIdx, k, invTwoDt)
				val wx = omegaWxOut
				val wz = omegaWzOut
				val wm = omegaMagOut

				val wThrLoc = if (k >= 5) {
					CUE3_W_SHIN
				} else if (k >= 3) {
					CUE3_W_THIGH
				} else {
					CUE3_W_TORSO
				}
				if ((if (k >= 3) isLoco else isBend) && wm >= wThrLoc) {
					accumScatter(scatterLoc, k * 3, wm, omegaLxOut, omegaLzOut)
					cntLoc7[k]++
				}

				if ((k == SLOT_L_SH || k == SLOT_R_SH) && isWf && vwReady && wm >= CUE4_SHIN_W_MIN) {
					val fx = evalHmd.vwUx
					val fz = evalHmd.vwUz
					accumScatter(scatterYr, k * 3, wm, -wx * fz + wz * fx, wx * fx + wz * fz)
					cntYr7[k]++
				} else if (k < 3 && isBend && wm >= CUE4_TORSO_W_MIN) {
					val fx = evalHmd.fwdX
					val fz = evalHmd.fwdZ
					accumScatter(scatterYr, k * 3, wm, -wx * fz + wz * fx, wx * fx + wz * fz)
					cntYr7[k]++
				}

				if (k == SLOT_L_SH && isWf && vwReady && wm >= CUE4_BILAT_W_MIN) {
					hasLSh = true
					wLx = wx
					wLz = wz
					wmL = wm
				} else if (k == SLOT_R_SH && isWf && vwReady && hasLSh && wm >= CUE4_BILAT_W_MIN) {
					val fx = evalHmd.vwUx
					val fz = evalHmd.vwUz
					accumScatter(scatterBilat, 0, wmL, -wLx * fz + wLz * fx, wLx * fx + wLz * fz)
					accumScatter(scatterBilat, 3, wm, -wx * fz + wz * fx, wx * fx + wz * fz)
					cntBilat++
				}
			}
			s++
		}

		var maxLocHinge = 0.0
		var maxYrHinge = 0.0
		for (k in 0 until NUM_SLOTS) {
			val off = k * 3
			if (cntLoc7[k] >= CUE3_MIN_FRAMES &&
				solve2x2MajorAxis(scatterLoc[off], scatterLoc[off + 1], scatterLoc[off + 2], CUE3_MIN_RATIO, primary = true)
			) {
				maxLocHinge = max(maxLocHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			}
			if ((k == SLOT_L_SH || k == SLOT_R_SH) &&
				cntYr7[k] >= CUE4_SHIN_MIN_FRAMES &&
				solve2x2MajorAxis(scatterYr[off], scatterYr[off + 1], scatterYr[off + 2], CUE4_SHIN_MIN_RATIO, primary = true)
			) {
				maxYrHinge = max(maxYrHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			} else if (k < 3 &&
				cntYr7[k] >= CUE4_TORSO_MIN_FRAMES &&
				solve2x2MajorAxis(scatterYr[off], scatterYr[off + 1], scatterYr[off + 2], CUE4_TORSO_MIN_RATIO, primary = true)
			) {
				maxYrHinge = max(maxYrHinge, axialDeg(svdOutX, svdOutZ, 1.0, 0.0))
			}
		}
		if (cntBilat >= CUE4_BILAT_MIN_FRAMES &&
			solve2x2MajorAxis(scatterBilat[0], scatterBilat[1], scatterBilat[2], CUE4_BILAT_MIN_RATIO, primary = true) &&
			solve2x2MajorAxis(scatterBilat[3], scatterBilat[4], scatterBilat[5], CUE4_BILAT_MIN_RATIO, primary = false)
		) {
			maxYrHinge = max(maxYrHinge, CUE4_BILAT_SCALE * axialDeg(svdOutX, svdOutZ, svdOut2X, svdOut2Z))
		}
		locHingeDeg = maxLocHinge
		yrHingeDeg = maxYrHinge
	}

	/** Phase 2 sliding monitor: upright forward-walk `loc_hinge` on legs (`L_TH..R_SH`). */
	private fun evaluateMidSessionLocHingeInternal(ring: SharedRawPoseRing, posture: PostureAndStandingState, curEndSeq: Long) {
		if (!posture.yStandValid || !posture.yStandM.isFinite() || !hasAcceptedAnyFrame || winStartSeq == Long.MAX_VALUE) return
		val evalStart = max(ring.oldestSeq(), max(ring.shiftMinSeq, winStartSeq))
		if (evalStart + 1L >= curEndSeq) return

		val yStand = posture.yStandM
		val tMin = activeClockS - windowHorizonS - 1e-9
		val reqFlags = FRAME_VALID or FRAME_DIFF_VALID or FRAME_IS_WF
		var bestMid = 0.0
		var bestMidSlot = -1
		var bestGross = 0.0
		var anyMidQualified = false

		for (k in SLOT_L_TH..SLOT_R_SH) {
			var sxxLoc = 0.0
			var sxzLoc = 0.0
			var szzLoc = 0.0
			var cntLoc = 0
			var s = evalStart + 1L
			while (s < curEndSeq) {
				val idx = ring.ringIdx(s)
				if ((bufFrameFlags[idx].toInt() and reqFlags) == reqFlags && bufActiveT[idx] >= tMin) {
					val py = ring.ph[idx * 3 + 1].toDouble()
					if (py.isFinite() && (yStand - py) < MID_SESSION_MAX_DROP_M) {
						val prevIdx = ring.ringIdx(s - 1L)
						if ((bufFrameFlags[prevIdx].toInt() and FRAME_VALID) != 0 &&
							isSlotValid(ring, idx, k) &&
							isSlotValid(ring, prevIdx, k)
						) {
							val dt = bufActiveT[idx] - bufActiveT[prevIdx]
							if (dt > 1e-4 && dt <= GAP_DT_S + 1e-6) {
								computeOmegaAtFrame(ring, idx, prevIdx, k, 0.5 / dt)
								val wm = omegaMagOut
								if (wm >= MID_SESSION_LOC_W_LEG) {
									val lx = omegaLxOut
									val lz = omegaLzOut
									sxxLoc += wm * lx * lx
									sxzLoc += wm * lx * lz
									szzLoc += wm * lz * lz
									cntLoc++
								}
							}
						}
					}
				}
				s++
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

	private fun stepEvalHmd(ring: SharedRawPoseRing, seq: Long, evalStart: Long): Boolean {
		val idx = ring.ringIdx(seq)
		val ff = bufFrameFlags[idx].toInt()
		if ((ff and FRAME_VALID) == 0) {
			evalHmd.reset()
			return false
		}
		var isDiff = seq > evalStart && (ff and FRAME_DIFF_VALID) != 0
		val dt: Double
		if (!isDiff) {
			evalHmd.reset()
			dt = NOMINAL_DT_S
		} else {
			val prevIdx = ring.ringIdx(seq - 1L)
			val d = bufActiveT[idx] - bufActiveT[prevIdx]
			if ((bufFrameFlags[prevIdx].toInt() and FRAME_VALID) == 0 || d <= 1e-4 || d > GAP_DT_S + 1e-6) {
				evalHmd.reset()
				dt = NOMINAL_DT_S
				isDiff = false
			} else {
				dt = d
			}
		}
		evalDt = dt
		val pOff = idx * 3
		val qOff = idx * 4
		evalHmd.step(
			bufActiveT[idx],
			dt,
			isDiff,
			ring.ph[pOff].toDouble(),
			ring.ph[pOff + 1].toDouble(),
			ring.ph[pOff + 2].toDouble(),
			ring.hmdRot[qOff].toDouble(),
			ring.hmdRot[qOff + 1].toDouble(),
			ring.hmdRot[qOff + 2].toDouble(),
			ring.hmdRot[qOff + 3].toDouble(),
			tmpHmdR9,
		)
		return true
	}

	private fun isSlotValid(ring: SharedRawPoseRing, idx: Int, k: Int): Boolean {
		if (k == SLOT_WAIST && (ring.flags[idx].toInt() and SharedRawPoseRing.FLAG_HAS_WAIST.toInt()) == 0) return false
		val bit = 1 shl k
		if ((ring.connMask[idx] and bit) == 0 || (ring.freshMask[idx] and bit) == 0) return false
		if ((ring.quarantinedSlotMask and bit) != 0) return false
		val qOff = idx * (NUM_SLOTS * 4) + k * 4
		val qx = ring.qPhys7[qOff].toDouble()
		val qy = ring.qPhys7[qOff + 1].toDouble()
		val qz = ring.qPhys7[qOff + 2].toDouble()
		val qw = ring.qPhys7[qOff + 3].toDouble()
		val n2 = qx * qx + qy * qy + qz * qz + qw * qw
		return n2.isFinite() && n2 > 1e-8
	}

	private fun computeTorsoFwd(ring: SharedRawPoseRing, idx: Int, k: Int) {
		val qOff = idx * (NUM_SLOTS * 4) + k * 4
		val rx = ring.qPhys7[qOff].toDouble()
		val ry = ring.qPhys7[qOff + 1].toDouble()
		val rz = ring.qPhys7[qOff + 2].toDouble()
		val rw = ring.qPhys7[qOff + 3].toDouble()
		val inv = 1.0 / sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
		val qx = rx * inv
		val qy = ry * inv
		val qz = rz * inv
		val qw = rw * inv
		val fx = -2.0 * (qx * qz + qy * qw)
		val fz = -(1.0 - 2.0 * (qx * qx + qy * qy))
		val fn = max(hypot(fx, fz), 1e-6)
		torFxOut = fx / fn
		torFzOut = fz / fn
	}

	private fun computeOmegaAtFrame(ring: SharedRawPoseRing, idx: Int, prevIdx: Int, k: Int, invTwoDt: Double) {
		val cOff = idx * (NUM_SLOTS * 4) + k * 4
		val pOff = prevIdx * (NUM_SLOTS * 4) + k * 4
		val r = tmpCurR9
		val p = tmpPrevR9
		IkMath.quatToMat3(ring.qPhys7[cOff].toDouble(), ring.qPhys7[cOff + 1].toDouble(), ring.qPhys7[cOff + 2].toDouble(), ring.qPhys7[cOff + 3].toDouble(), r, 0)
		IkMath.quatToMat3(ring.qPhys7[pOff].toDouble(), ring.qPhys7[pOff + 1].toDouble(), ring.qPhys7[pOff + 2].toDouble(), ring.qPhys7[pOff + 3].toDouble(), p, 0)
		val dR21 = r[6] * p[3] + r[7] * p[4] + r[8] * p[5]
		val dR12 = r[3] * p[6] + r[4] * p[7] + r[5] * p[8]
		val dR02 = r[0] * p[6] + r[1] * p[7] + r[2] * p[8]
		val dR20 = r[6] * p[0] + r[7] * p[1] + r[8] * p[2]
		val dR10 = r[3] * p[0] + r[4] * p[1] + r[5] * p[2]
		val dR01 = r[0] * p[3] + r[1] * p[4] + r[2] * p[5]
		val wx = (dR21 - dR12) * invTwoDt
		val wy = (dR02 - dR20) * invTwoDt
		val wz = (dR10 - dR01) * invTwoDt
		omegaWxOut = wx
		omegaWzOut = wz
		omegaMagOut = hypot(wx, wz)
		omegaLxOut = r[0] * wx + r[3] * wy + r[6] * wz
		omegaLzOut = r[2] * wx + r[5] * wy + r[8] * wz
	}

	private fun accumScatter(buf: DoubleArray, off: Int, w: Double, x: Double, z: Double) {
		buf[off] += w * x * x
		buf[off + 1] += w * x * z
		buf[off + 2] += w * z * z
	}

	private fun computeDtMedian(): Double {
		if (dtHistCount <= 0) return NOMINAL_DT_S
		System.arraycopy(dtHist, 0, dtScratch, 0, dtHistCount)
		return IkMath.medianInPlace(dtScratch, dtHistCount)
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
		return IkMath.wrapDeg(c0Deg + IkMath.medianInPlace(angDeg, count))
	}

	private fun solve2x2MajorAxis(sxx: Double, sxz: Double, szz: Double, minRatio: Double, primary: Boolean): Boolean {
		IkMath.svd2x2ScatterInto(sxx, sxz, szz, svdOut4)
		val lam1 = svdOut4[2]
		val lam0 = svdOut4[3]
		if (lam1 <= 1e-6 || lam1 / max(lam0, 1e-8) < minRatio) return false
		if (primary) {
			svdOutX = svdOut4[0]
			svdOutZ = svdOut4[1]
		} else {
			svdOut2X = svdOut4[0]
			svdOut2Z = svdOut4[1]
		}
		return true
	}

	private fun axialDeg(ux: Double, uz: Double, vx: Double, vz: Double): Double {
		val d = ux * vx + uz * vz
		val c = ux * vz - uz * vx
		return abs(0.5 * atan2(2.0 * c * d, d * d - c * c) * RAD_TO_DEG)
	}
}

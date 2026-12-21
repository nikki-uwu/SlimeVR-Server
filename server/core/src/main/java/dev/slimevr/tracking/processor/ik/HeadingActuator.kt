package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.BackgroundReferenceResult
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_BRIDGED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_OBSERVED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_UNOBSERVABLE
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.LyingArmResult
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.ramp
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.MAX_SLEW_DEG_PER_S
import dev.slimevr.tracking.processor.ik.IkDefaults.MIN_EDGE_INFO
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.ik.Svf4FastObserver.Result
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The pose thread owns two trajectories. Online mounting reads the causal
 * trajectory only. The skeleton reads the displayed trajectory only.
 * A completed worker observation is consumed once before either can move.
 */
class HeadingActuator @JvmOverloads constructor(
	private val strapEstimator: OnlineTrackerPositionEstimator,
	val yawGaugeLedger: YawGaugeLedger? = null,
	seatedDriftEstimator: SeatedLyingDriftEstimator? = null,
	backgroundRef: BackgroundReferenceEstimator? = null,
) {
	data class HeadingSnapshot(
		val enabled: Boolean,
		val active: Boolean,
		val state: String,
		val uprightFrac: Double,
		val svfBandOk: Boolean,
		val bufferFillSec: Double,
		val lastInferMs: Double,
		val maxAppliedDeg: Double,
		val appliedYawDeg: DoubleArray,
		val targetSafeDeg: DoubleArray,
		val svfObsDeg: DoubleArray,
		val standingHmdY: Double,
	)

	companion object {
		const val CAL_WINDOW_MAX_S = 60.0
		const val SVF_DISPATCH_INTERVAL_NS = 3_500_000_000L
		private const val GAZE_DEBOUNCE_S = 0.40
		private const val GAZE_THRESH_DEG = 18.0
		private const val DISPLAY_SETTLED_DEG = 0.5
		private const val SHOULDER_LOSS_DEBOUNCE_S = 0.25
		private const val FAST_LIFETIME_NS = SVF_DISPATCH_INTERVAL_NS + 400_000_000L
		private const val CONTROL_NOISE_SQ = 0.70 * 0.70
		private const val LYING_CHEST_QUIET_NOISE_SQ = 0.35 * 0.35
		private const val LYING_ARM_NOISE_SQ = CONTROL_NOISE_SQ - LYING_CHEST_QUIET_NOISE_SQ
		private const val LIVE_CAP = 1.0 / (6.0 * DEG_TO_RAD * 6.0 * DEG_TO_RAD)
		private const val LIVE_FLOOR = 1.0 / (15.0 * DEG_TO_RAD * 15.0 * DEG_TO_RAD)

		// Match Stage2QuietObserver's 0.15 deg/s seated HOLD slew ceiling.
		private const val CARRY_MAX_SLEW_DEG_PER_S = Stage2QuietObserver.MAX_SLEW_DEG_PER_S

		private fun boundedStep(current: Double, error: Double, gain: Double, limit: Double): Double {
			if (error == 0.0 || !(error + gain + limit).isFinite() || limit <= 0.0) return current
			return wrapDeg(current + (gain * error).coerceIn(-limit, limit))
		}

		/** A sign change through the +/-180 cut is not a reduction through zero. */
		private fun reducing(hold: Double, step: Double) = hold * step < 0.0

		// Shape the noisy acquisition first. Check the actual proposed path,
		// including supported sign crossings, against the state that would move.
		internal fun fastTarget(hold: Double, observed: Double, support: Double, unwind: Double, strong: Double, soften: Double = 0.0): Double {
			if (!(observed + support + unwind + strong + soften).isFinite() || support <= 0.0) return hold
			val magnitude = abs(observed)
			val low = ((magnitude - 3.2) / 4.5).coerceIn(0.0, 1.0)
			val small = (magnitude - 2.4 * (1.0 - 0.5 * low)) * low
			val base = small + ramp(13.5, 20.5, magnitude) * (magnitude - small)
			val prior = base + strong * (magnitude * ramp(3.0, 6.0, magnitude) - base)
			// A resolved 2-degree angle should have partial authority. Preserve
			// the original unwind, support, slew and branch-cut checks below.
			val shaped = if (soften > 0.0) {
				prior + soften * max(0.0, magnitude * sq(magnitude) / (sq(magnitude) + sq(2.0)) - prior)
			} else {
				prior
			}
			val step = wrapDeg((if (observed >= 0.0) shaped else -shaped) - hold)
			if (!reducing(hold, step)) return wrapDeg(hold + support * step)
			val confidence = support * unwind
			if (confidence <= 0.0) return hold
			return wrapDeg(hold + step * confidence / (confidence + 0.20))
		}

		private fun fastStep(hold: Double, target: Double, boost: Double, dt: Double): Double {
			val error = wrapDeg(target - hold)
			val speed = MAX_SLEW_DEG_PER_S + boost * ramp(8.0, 15.0, abs(error)) * ramp(10.0, 15.0, abs(target))
			return boundedStep(hold, error, IkDefaults.MHE_GAIN * dt, speed * dt)
		}

		private fun projectedYaw(matrix: DoubleArray, offset: Int): Double {
			val x = matrix[offset + 2]
			val z = matrix[offset + 8]
			return if (x * x + z * z >= 0.03) atan2(x, z) * RAD_TO_DEG else Double.NaN
		}
	}

	// A stored destination represents past motion evidence, never a drift rate.
	private val carryGoal = DoubleArray(7)
	private val carryQuality = DoubleArray(7)
	private val carrySign = DoubleArray(7)
	private val carryVariance = DoubleArray(7)
	private val carryNs = LongArray(7)
	private val seenFast = LongArray(7)
	private val seenBg = LongArray(7) { -1L }
	private val firstObservation = DoubleArray(7) { Double.NaN }
	private val firstSign = DoubleArray(7)
	private var awaitingConfirmation = 0

	// Right after a reset a background window can contain only a short
	// segment in the new gauge. Keep standing control as-is, but require
	// corroboration before carrying that acquisition into a future hold.
	private fun confirmedForHold(
		k: Int,
		before: Double,
		bgAngle: Double,
		newObserved: Boolean,
		fullAgreement: Boolean,
	): Boolean {
		val bit = 1 shl k
		if (awaitingConfirmation and bit == 0) return true
		if (!fullAgreement) {
			if (!newObserved) return false
			val prior = firstObservation[k]
			val priorSign = firstSign[k]
			val step = wrapDeg(bgAngle - before)
			val sign = if (step > 0.0) {
				1.0
			} else if (step < 0.0) {
				-1.0
			} else {
				0.0
			}
			firstObservation[k] = bgAngle
			firstSign[k] = sign
			if (priorSign == 0.0 ||
				!prior.isFinite() ||
				!(priorSign * step > 0.0) ||
				!(abs(wrapDeg(bgAngle - prior)) < 10.0)
			) {
				return false
			}
		}
		firstObservation[k] = Double.NaN
		firstSign[k] = 0.0
		awaitingConfirmation = awaitingConfirmation and bit.inv()
		return true
	}

	private fun expireStandingGoals(nowNs: Long, enteringSeat: Boolean = false) {
		for (k in 0..6) {
			if (carrySign[k] == 0.0) continue
			val expired = nowNs - carryNs[k] > 20_000_000_000L
			// Transfer only an unfinished correction. Once admitted, the normal
			// servo may finish the whole distance without a second deadband.
			val settled = enteringSeat && abs(wrapDeg(carryGoal[k] - applied[k])) <= DISPLAY_SETTLED_DEG
			if (expired || settled) carrySign[k] = 0.0
		}
	}

	private fun agedGoalVariance(k: Int, nowNs: Long): Double = carryVariance[k] + CONTROL_NOISE_SQ * max(0.0, (nowNs - carryNs[k]) * 1e-9)

	// Keep one absolute destination. Eligible fast and background events can
	// share samples, so use covariance intersection and include disagreement.
	private fun rememberGoal(k: Int, before: Double, r: BackgroundReferenceResult?, obs: Result?, now: Double) {
		if (k == 1 && !hasWaist) return
		val moved = wrapDeg(applied[k] - before)
		val command = wrapDeg(target[k] - before)
		if (!fresh[k] || !command.isFinite() || (k == 2 && isSidewaysGaze())) {
			carrySign[k] = 0.0
			return
		}
		val bit = 1 shl k
		val fastOk = obs != null && anchorMask[k] && obs.stable && obs.motion && obs.gain[k] > 0.0
		val bgOk = r != null &&
			fusionMask and bit != 0 &&
			r.obsState[k] != OBS_UNOBSERVABLE &&
			r.sigmaBgDeg[k] in 0.0..12.0 &&
			strapWeight[k] >= 1.0
		val takeFast = bgOk && fastOk && obs.sampleNs > seenFast[k]
		val takeBg = bgOk && r.solveSeq > seenBg[k]
		if (takeFast || takeBg) {
			if (takeFast) seenFast[k] = obs.sampleNs
			if (takeBg) seenBg[k] = r.solveSeq
			val live = if (fastOk) wrapDeg(obs.angle[k] - before) else 0.0
			val bgAngle = wrapDeg(r.psiBgDeg[k] - compensation[k] * RAD_TO_DEG)
			val slow = wrapDeg(bgAngle - before)
			val together = fastOk && live * slow > 0.0 && live * command > 0.0
			val sigma = r.sigmaBgDeg[k]
			val trustedAlone = r.obsState[k] == OBS_OBSERVED ||
				(k == 1 && r.obsState[k] == OBS_BRIDGED && sigma <= 6.0)
			val trust = when {
				together -> obs.gain[k] * ramp(10.0, 4.0, abs(wrapDeg(live - slow)))
				!fastOk && trustedAlone -> ramp(6.0, 2.5, sigma)
				else -> 0.0
			}
			val variance = sq(sigma) + CONTROL_NOISE_SQ * max(0.0, now - r.tPubSec)
			val goal = if (together && abs(command) > abs(slow)) bgAngle else target[k]
			val eligibleGoal = variance > 0.0 && variance.isFinite() && trust > 0.0 && wrapDeg(goal - before) * slow > 0.0
			if (eligibleGoal &&
				confirmedForHold(
					k,
					before,
					bgAngle,
					takeBg && r.obsState[k] == OBS_OBSERVED,
					together && obs.info[k] >= MIN_EDGE_INFO,
				)
			) {
				val prior = agedGoalVariance(k, lastNs)
				val old = carrySign[k] != 0.0 && prior < 144.0
				val weight = if (together) 0.75 else 0.5
				val g = if (old) weight * prior / (weight * prior + (1.0 - weight) * variance) else 1.0
				val delta = wrapDeg(goal - carryGoal[k])
				val dest = if (old) wrapDeg(carryGoal[k] + g * delta) else goal
				val step = wrapDeg(dest - before)
				if (command * step <= 0.0 || (abs(before) > 0.5 && before * step < 0.0)) {
					carrySign[k] = 0.0
				} else {
					carrySign[k] = if (step > 0.0) 1.0 else -1.0
					carryGoal[k] = dest
					carryQuality[k] = trust
					carryVariance[k] = if (old) g * variance / weight + g * (1.0 - g) * sq(delta) else variance
					carryNs[k] = lastNs
				}
			} else if (fastOk && live * slow < 0.0) {
				carrySign[k] = 0.0
				if (takeBg && awaitingConfirmation and bit != 0) {
					firstObservation[k] = Double.NaN
					firstSign[k] = 0.0
				}
			}
		}
		val direction = carrySign[k]
		if (direction == 0.0) return
		val reversed = direction * moved < 0.0 || direction * wrapDeg(carryGoal[k] - before) <= 0.0
		if (reversed || (abs(before) > 0.5 && direction * before < 0.0)) carrySign[k] = 0.0
	}

	// Offer a finite step only when quiet drift makes no request. The usual
	// one-way torso fence runs before these steps are applied.
	private fun finishGoals(nowNs: Long, holdMask: Int, dtS: Double): Int {
		var mask = 0
		for (k in 0..6) {
			val direction = carrySign[k]
			val bit = 1 shl k
			if (direction == 0.0 || holdMask and bit == 0) continue
			val residual = wrapDeg(carryGoal[k] - applied[k])
			val remaining = direction * residual
			val sigma = sqrt(agedGoalVariance(k, nowNs))
			val safe = if (k <= 2) remaining else remaining - 1.25 * sigma
			// Check direction again against the actual display after any intervening moves.
			val unwinding = abs(applied[k]) > 0.5 && applied[k] * residual < 0.0
			if (!(safe > 0.0 && sigma < 12.0 && fresh[k]) || unwinding || s2ProposedStep[k] != 0.0) {
				carrySign[k] = 0.0
				continue
			}
			val quality = carryQuality[k] * ramp(12.0, 4.0, sigma)
			val distance = min(CARRY_MAX_SLEW_DEG_PER_S, IkDefaults.MHE_GAIN * safe) * quality * dtS
			s2ProposedStep[k] = direction * min(safe, distance)
			mask = mask or bit
		}
		return mask
	}

	private val fast = Svf4FastObserver()
	private val seated = seatedDriftEstimator ?: SeatedLyingDriftEstimator()
	private val bg = backgroundRef

	// Dedicated HOLD drift state (kept strictly separate from online[] consumed by OnlineMountingEstimator)
	private var lastChipDtS = 0.0
	private var prevHmdYawDeg = Double.NaN
	private var prevHmdYawNs = 0L
	private val holdDriftDeliveredDeg = DoubleArray(9)
	private val s2HoldWasActive = BooleanArray(9)
	private val s2ProposedStep = DoubleArray(9)
	private val s2RateOut = DoubleArray(9)
	private val s2TorsoY = DoubleArray(3)
	private val s2TorsoProp = DoubleArray(3)
	private val applied = DoubleArray(9)
	private val target = DoubleArray(9)
	private val online = DoubleArray(7)
	private val onlineTarget = DoubleArray(7)
	private var observation: Result? = null
	private var displayFastMask = 0
	private val fastTarget = DoubleArray(7)
	private var usableMask = 0
	private var roomMask = 0
	private var hasWaist = true
	private var optical = 0
	private var offHead = false
	private var upright = false
	private var lastStandingY = 1.60
	private var lastNs = 0L
	private var pendingTick = false
	private var inSeat = false
	private var tiltDuration = 0.0

	@Volatile
	private var seatedEnabled = !SeatedLyingDriftEstimator.isProbeSeatedDisabled()
	private var relativeGaze = Double.NaN
	private var onlineGlance = 0.0
	private var displayGlance = 0.0
	var calibratedMountingMode = false
		private set
	private val legRoll = LegRollObserver()
	private var legReplacedMask = 0
	private var bgApplied = 0L

	@Volatile
	var enabled = true
		private set

	@Volatile
	var pausedForCalibration = false
		private set

	@Volatile
	var pausedForTracking = false
		private set

	@Volatile
	var currentRc = 0
		private set

	@Volatile
	private var stabilizing = false

	var hasLeftArm = true
		private set
	var hasRightArm = true
		private set

	// Body information prediction and servo scratch.
	private val compensation = DoubleArray(7)
	private val strength = DoubleArray(9)
	private val strapWeight = DoubleArray(7)
	private val q = DoubleArray(7)
	private val liveMean = DoubleArray(7)
	private val liveWeight = DoubleArray(7)
	private val agreement = DoubleArray(7)
	private val residual = DoubleArray(7)
	private val rhs = DoubleArray(7)
	private val delta = DoubleArray(7)
	private val fused = DoubleArray(7)
	private val matrix = DoubleArray(49)
	private val predicted = DoubleArray(49)
	private val work = DoubleArray(49)
	private val chol = DoubleArray(49)
	private val y = DoubleArray(49)
	private var fusionMask = 0
	private var reducingMask = 0
	private var shoulderLossDuration = 0.0
	private var previousAllowed = 0
	private var previousSolve = -1L
	private var previousFast = -1L
	private var previousRevision = -1L
	private var refreshAt = 0.0
	private var invalidThrough = -1L
	private var newestSolve = -1L
	private var countedSolve = -1L
	private var lyingInvalidThrough = -1L
	private var lyingNewestSolve = -1L
	private var lyingCountedSolve = -1L
	private var lyingArmPressedMask = 0
	private var lyingArmBgOwnerMask = 0
	private var wasLyingPosture = false

	// Only the current optical publication owns an angle. Remember which
	// evidence we have seen, and whether we actually used an anchor.
	private class Arm {
		var acquired = false
		var evidence = Double.NEGATIVE_INFINITY
		var lyingEvidence = Double.NEGATIVE_INFINITY
		var lyingPressEndSec = Double.NEGATIVE_INFINITY
		var lyingPressLatch = false
		var acceleration = 0.0
		var epoch = 0L
		var targetDeg = 0.0
		var sigmaDeg = 90.0
		var pubSec = Double.NEGATIVE_INFINITY
		var chestIndependent = false
		private var sequence = -1L
		private var active = false
		private var lyingSequence = -1L
		private var lyingActive = false

		fun reset(retainAcquisition: Boolean = false) {
			if (!retainAcquisition) {
				acquired = false
				evidence = Double.NEGATIVE_INFINITY
				lyingEvidence = Double.NEGATIVE_INFINITY
				lyingPressEndSec = Double.NEGATIVE_INFINITY
			}
			lyingPressLatch = false
			targetDeg = 0.0
			sigmaDeg = 90.0
			pubSec = Double.NEGATIVE_INFINITY
			chestIndependent = false
			sequence = -1L
			active = false
			lyingSequence = -1L
			lyingActive = false
		}

		fun retire(seq: Long) {
			active = false
			chestIndependent = false
			if (seq > 0L) sequence = seq
		}

		fun retireLying(seq: Long) {
			lyingActive = false
			if (seq > 0L) lyingSequence = seq
		}

		fun disarmLying(latchPress: Boolean = false) {
			lyingActive = false
			if (latchPress) lyingPressLatch = true
		}

		fun latchLyingPress(now: Double) {
			lyingActive = false
			if (now.isFinite() && now > lyingPressEndSec) lyingPressEndSec = now
			lyingPressLatch = false
		}

		private fun isUnvetoedQuietContinuation(side: Int, r: BackgroundReferenceResult): Boolean {
			val bit = 1 shl side
			return active &&
				chestIndependent &&
				(r.armCtrlActiveMask and bit) == 0 &&
				(r.armGuardHeldMask and bit) == 0 &&
				r.obsState[7 + side] == OBS_UNOBSERVABLE &&
				pubSec.isFinite() &&
				sigmaDeg in 0.0..15.0 &&
				targetDeg.isFinite() &&
				evidence.isFinite()
		}

		fun canContinueChestIndependent(side: Int, r: BackgroundReferenceResult): Boolean {
			if (!active || !chestIndependent) return false
			if (sequence == r.solveSeq) return true
			return isUnvetoedQuietContinuation(side, r)
		}

		fun accepts(side: Int, r: BackgroundReferenceResult?, now: Double): Boolean {
			if (r == null) {
				active = false
				chestIndependent = false
				return false
			}
			if (sequence == r.solveSeq) return active
			val bit = 1 shl side
			val k = 7 + side
			val source = r.armEvidenceSec[side]
			val precision = r.armDiagPrec[side]
			val evidenceFreshOrContinuing = source > evidence || (active && source == evidence)
			val structurallyValid = r.armCtrlActiveMask and bit != 0 &&
				r.armGuardHeldMask and bit == 0 &&
				(r.obsState[k] == OBS_OBSERVED || r.obsState[k] == OBS_BRIDGED) &&
				precision.isFinite() &&
				precision > 0.0 &&
				r.psiBgDeg[k].isFinite() &&
				r.sigmaBgDeg[k] >= 0.0 &&
				r.sigmaBgDeg[k] <= 15.0 &&
				source.isFinite() &&
				source >= 0.0 &&
				evidenceFreshOrContinuing &&
				source <= r.windowEndTSec
			if (structurallyValid && source > now) {
				active = false
				chestIndependent = false
				return false
			}
			if (!structurallyValid && isUnvetoedQuietContinuation(side, r)) {
				sequence = r.solveSeq
				return true
			}
			sequence = r.solveSeq
			active = structurallyValid
			if (active) {
				if (source > evidence) evidence = source
				targetDeg = r.psiBgDeg[k]
				sigmaDeg = r.sigmaBgDeg[k]
				pubSec = r.tPubSec
				chestIndependent = (r.armChestIndependentMask and bit) != 0
			} else {
				chestIndependent = false
			}
			return active
		}

		fun acceptsLying(side: Int, r: LyingArmResult?, now: Double, chestVarNow: Double): Boolean {
			if (r == null) {
				lyingActive = false
				return false
			}
			val seq = r.sideSeq(side)
			if (lyingSequence == seq) return lyingActive
			val bit = 1 shl side
			val source = r.evidenceSec(side)
			val sigma = r.sigmaDeg(side)
			val armSigma = r.armSigmaDeg(side)
			val obs = r.obs(side)
			val psi = r.psiDeg(side)
			val minEvidence = max(lyingEvidence, lyingPressEndSec)
			val structurallyValid = r.activeMask and bit != 0 &&
				r.guardHeldMask and bit == 0 &&
				(obs == OBS_OBSERVED || obs == OBS_BRIDGED) &&
				psi.isFinite() &&
				sigma >= 0.0 &&
				sigma <= 15.0 &&
				source.isFinite() &&
				source >= 0.0 &&
				source > minEvidence &&
				source <= r.windowEndTSec
			if (structurallyValid && source > now) {
				lyingActive = false
				return false
			}
			if (structurallyValid) {
				val armAge = max(0.0, now - r.tPubSide(side))
				val unsupported = max(0.0, now - source)
				val totalVar = if (armSigma.isFinite()) {
					chestVarNow + sq(max(armSigma, 3.5)) + LYING_ARM_NOISE_SQ * max(armAge, unsupported)
				} else {
					sq(max(sigma, 3.5)) + CONTROL_NOISE_SQ * max(armAge, unsupported)
				}
				if (!totalVar.isFinite() || totalVar > sq(15.0)) {
					lyingSequence = seq
					lyingActive = false
					return false
				}
			}
			lyingSequence = seq
			lyingActive = structurallyValid
			if (lyingActive) lyingEvidence = source
			return lyingActive
		}
	}

	private val arms = Array(2) { Arm() }
	private val yawRad = FloatArray(9)
	private val yawW = FloatArray(9) { 1f }
	private val yawY = FloatArray(9)
	private val downstreamW = FloatArray(7)
	private val downstreamY = FloatArray(7)
	private var rotated = 0

	@Volatile
	var lastSnapshot = buildSnapshot()
		private set

	fun isApplyingLive() = enabled && !pausedForCalibration

	// Assignment defines the supported rig. A packet loss cannot turn unrelated legs off.
	fun isOperational(skeleton: HumanSkeleton): Boolean {
		if (!isApplyingLive()) return false
		val head = IkDefaults.liveTracker(skeleton.headTracker) ?: return false
		if (!head.hasPosition || !head.hasRotation) return false
		val pelvis = skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return false
		val lt = skeleton.leftUpperLegTracker ?: return false
		val rt = skeleton.rightUpperLegTracker ?: return false
		val ls = skeleton.leftLowerLegTracker ?: return false
		val rs = skeleton.rightLowerLegTracker ?: return false
		return !(
			IkDefaults.isExternal6DofOptical(pelvis) &&
				IkDefaults.isExternal6DofOptical(chest) &&
				IkDefaults.isExternal6DofOptical(lt) &&
				IkDefaults.isExternal6DofOptical(rt) &&
				IkDefaults.isExternal6DofOptical(ls) &&
				IkDefaults.isExternal6DofOptical(rs)
			)
	}

	// The aggregate is diagnostic only. A missing or replaced IMU invalidates
	// the pair containing it, independently of the other leg.
	internal fun hasCalibratedLegs(s: HumanSkeleton) = hasCalibratedLeg(s, 0) && hasCalibratedLeg(s, 1)

	internal fun hasCalibratedLeg(s: HumanSkeleton, side: Int) = calibratedMountingMode &&
		legReplacedMask and (1 shl side) == 0 &&
		IkDefaults.isPhysicalBodyImuBase(IkDefaults.sensor(s, 3 + side)) &&
		IkDefaults.isPhysicalBodyImuBase(IkDefaults.sensor(s, 5 + side))

	fun isCalLocked() = isApplyingLive() && fast.locked

	fun isSvfBandOk() = isApplyingLive() && !offHead && observation?.motion == true

	fun isSidewaysGaze() = isApplyingLive() && onlineGlance > 0.0

	fun isPausedPosture() = !isApplyingLive() || pausedForTracking || fast.seated || inSeat

	fun isInSeatedMode() = inSeat

	fun getSvfObsDeg(slot: Int): Double {
		val result = observation ?: return 0.0
		return if (slot in 0..6 && roomMask and (1 shl slot) != 0) result.angle[slot] else 0.0
	}

	fun getSvfNodeInfo(slot: Int): Double {
		val result = observation ?: return 0.0
		return if (slot in 0..6 && roomMask and (1 shl slot) != 0) result.info[slot] else 0.0
	}

	fun getSvfUpdates() = fast.updates

	fun getBgSolvesApplied() = bgApplied

	fun getMeanEdgeR() = observation?.meanR ?: 0.0

	fun getAppliedYawDeg(slot: Int) = if (isApplyingLive() && slot in 0..8) applied[slot] else 0.0

	fun getAppliedYawRad(slot: Int) = if (isApplyingLive() && slot in 0..8) yawRad[slot].toDouble() else 0.0

	fun getOnlineAppliedYawDeg(slot: Int) = if (isApplyingLive() && slot in 0..6) online[slot] else 0.0

	fun getAppliedYawDegCopy(out9: DoubleArray) = System.arraycopy(applied, 0, out9, 0, min(9, out9.size))

	fun getOnlineAppliedYawDegCopy(out9: DoubleArray) {
		val n = min(7, out9.size)
		System.arraycopy(online, 0, out9, 0, n)
		out9.fill(0.0, n, out9.size)
	}

	fun getTargetYawDegCopy(out9: DoubleArray) = System.arraycopy(target, 0, out9, 0, min(9, out9.size))

	fun copyHighConfSlewFlags(out7: BooleanArray) {
		val result = observation
		for (k in out7.indices) out7[k] = k < 7 && result != null && result.boost[k] > 0.0
	}

	// Reset commands separately from angles. A mount-only change never trains
	// the online state from the displayed one.
	private fun forgetCommands(retainAcquisition: Boolean = false, enteringSeat: Boolean = false) {
		// Forget pending angles, but never make a spent observation fresh again.
		if (!enteringSeat) carrySign.fill(0.0)
		observation = null
		displayFastMask = 0
		anchorMask.fill(false)
		roomMask = 0
		fusionMask = 0
		reducingMask = 0
		shoulderLossDuration = 0.0
		previousAllowed = 0
		previousSolve = -1L
		invalidThrough = max(invalidThrough, newestSolve)
		lyingInvalidThrough = max(lyingInvalidThrough, lyingNewestSolve)
		lyingArmBgOwnerMask = 0
		wasLyingPosture = false
		pendingTick = false
		online.copyInto(onlineTarget)
		applied.copyInto(target)
		for (arm in arms) arm.reset(retainAcquisition)
	}

	private fun interrupt(resetChipClock: Boolean = true, retainAcquisition: Boolean = false) {
		forgetCommands(retainAcquisition = retainAcquisition)
		fast.flush()
		onlineGlance = 0.0
		displayGlance = 0.0
		lastNs = 0L
		prevHmdYawDeg = Double.NaN
		prevHmdYawNs = 0L
		if (resetChipClock) {
			lastChipTickNs = 0L
			chipReceipt.fill(0L)
		}
		upright = false
		inSeat = false
		tiltDuration = 0.0
	}

	@Synchronized
	fun setCalibratedMountingMode(value: Boolean) {
		if (calibratedMountingMode == value) return
		calibratedMountingMode = value
		legRoll.clear()
		forgetCommands()
		fast.flush(reset = true, fixed = calibratedMountingMode)
	}

	@Synchronized
	fun setSeatedDriftEnabledState(enable: Boolean) {
		val eff = enable && !SeatedLyingDriftEstimator.isProbeSeatedDisabled()
		seatedEnabled = eff
		seated.enabled = enabled && eff
		if (!eff) {
			inSeat = false
			lastChipDtS = 0.0
			resetStage2HoldAll()
			seated.onDisableStage2Hold()
		}
	}

	@Synchronized
	fun setEnabledState(enable: Boolean) {
		seated.enabled = enable && seatedEnabled && !SeatedLyingDriftEstimator.isProbeSeatedDisabled()
		if (enabled == enable) return
		legRoll.clear()
		enabled = enable
		if (!enable) {
			seated.onFullReset()
			bg?.clearAppliedArmState()
		}
		reset(clearYaw = true, fixed = calibratedMountingMode)
	}

	@Synchronized
	fun setPausedForCalibrationState(paused: Boolean) {
		if (pausedForCalibration == paused) return
		pausedForCalibration = paused
		if (paused) legRoll.suspendEvidence()
		seated.setPausedForCalibration(paused)
		resetStage2HoldAll()
		interrupt(retainAcquisition = true)
		refreshSnapshot()
	}

	@Synchronized
	fun onPauseTrackingChanged(paused: Boolean) {
		if (pausedForTracking == paused) return
		pausedForTracking = paused
		if (paused) legRoll.suspendEvidence()
		if (paused) seated.setPausedForTracking(true) else seated.onUnpauseTracking()
		resetStage2HoldAll()
		interrupt(retainAcquisition = true)
		refreshSnapshot()
	}

	@Synchronized
	fun onHmdStabilizing(isStabilizing: Boolean) {
		if (stabilizing == isStabilizing) return
		stabilizing = isStabilizing
		if (isStabilizing) {
			resetStage2HoldAll()
			legRoll.suspendEvidence()
		}
		interrupt(resetChipClock = false, retainAcquisition = true)
	}

	@Synchronized
	fun onHmdRecenterShift() {
		legRoll.cutBouts()
		interrupt(retainAcquisition = true)
		seated.onRecenterShift()
		resetStage2HoldAll()
	}

	// Clearing learned state or opening a stream changes the generation,
	// but only a real alignment can establish a reset-relative baseline.
	@JvmOverloads
	@Synchronized
	fun onFullReset(headingAligned: Boolean = true) {
		legRoll.clear()
		currentRc++
		seated.onFullReset()
		resetStage2HoldAll()
		reset(clearYaw = true, fixed = calibratedMountingMode || !headingAligned)
	}

	@Synchronized
	fun onYawReset() {
		legRoll.cutBouts()
		currentRc++
		seated.onYawReset()
		resetStage2HoldAll()
		reset(clearYaw = true, fixed = calibratedMountingMode)
	}

	@JvmOverloads
	@Synchronized
	fun onMountingReset(yawResetIncluded: Boolean = true, changedSlots: Int = 0) {
		// IkHeadingManager publishes calibrated mode before this notification.
		if (calibratedMountingMode && yawResetIncluded) legReplacedMask = 0
		// The polarity-only notification also arrives here. It changes no
		// mounted gravity frame. Do not lose either leg's calibration.
		if (!calibratedMountingMode || yawResetIncluded) {
			legRoll.clear()
		} else {
			for (side in 0..1) {
				if (changedSlots and LegRollObserver.mask(side) != 0) legRoll.clear(side)
			}
			// A polarity notification with no slot mask invalidates
			// acceleration history only. A known rebind was handled above.
			if (changedSlots == 0) legRoll.forgetAcceleration()
		}
		currentRc++
		if (!yawResetIncluded) clearReassignedAngles(changedSlots)
		if (yawResetIncluded) seated.onMountingReset() else seated.onRecenterShift()
		resetStage2HoldAll()
		reset(clearYaw = yawResetIncluded, fixed = calibratedMountingMode || !yawResetIncluded)
	}

	private fun reset(clearYaw: Boolean, fixed: Boolean, resetChipClock: Boolean = true) {
		firstObservation.fill(Double.NaN)
		firstSign.fill(0.0)
		awaitingConfirmation = if (currentRc == 0) 0 else 0x7f
		if (clearYaw) {
			applied.fill(0.0)
			online.fill(0.0)
			resetStage2HoldAll()
		}
		interrupt(resetChipClock = resetChipClock)
		fast.flush(reset = true, fixed = fixed)
		offHead = false
		cacheAngles()
		refreshSnapshot()
	}

	@Synchronized
	fun clearBackgroundDelta() {
		online.copyInto(applied)
		applied.fill(0.0, 7, 9)
		resetStage2HoldAll()
		forgetCommands()
		bg?.clearAppliedArmState()
		cacheAngles()
	}

	fun shutdown() = fast.flush()

	@Synchronized
	fun seedRefEqualizeState(yawDriftDeg9: DoubleArray, isUprightStart: Boolean, calElapsedS: Double = CAL_WINDOW_MAX_S + 10.0) {
		require(calElapsedS > CAL_WINDOW_MAX_S)
		legReplacedMask = 0
		legRoll.clear()
		for (i in 0..8) {
			val d = yawDriftDeg9[i]
			applied[i] = if (d.isFinite() && optical and (1 shl i) == 0) wrapDeg(d) else 0.0
		}
		applied.copyInto(online, 0, 0, 7)
		forgetCommands()
		resetStage2HoldAll()
		fast.flush(reset = true, fixed = true, initialUpright = isUprightStart)
		upright = isUprightStart
		cacheAngles()
		refreshSnapshot()
	}

	// Seated drift is an incremental chip prediction, not a room measurement.
	private val rawX = DoubleArray(9)
	private val rawY = DoubleArray(9)
	private val rawZ = DoubleArray(9)
	private val rawW = DoubleArray(9)
	private val acc = DoubleArray(9)
	private val fresh = BooleanArray(9)
	private val chipReceipt = LongArray(9)
	private var lastChipTickNs = 0L
	private val yaw = DoubleArray(9)
	private val up = DoubleArray(9)
	private val rawMatrix = DoubleArray(9)
	private val outageRotation = FloatArray(4)
	private val prediction = DoubleArray(9)
	private val anchorMask = BooleanArray(9)

	private fun readChip(t: Tracker?, k: Int, now: Long, bus: FrontEndSignalBus, outage: Boolean) {
		fresh[k] = false
		acc[k] = Double.NaN
		up[k] = Double.NaN
		if (t == null || !t.status.sendData || !t.hasRotation || t.needReset || IkDefaults.isExternal6DofOptical(t)) return
		val matrix: DoubleArray
		val off: Int
		if (!outage) {
			if (usableMask and (1 shl k) == 0) return
			matrix = bus.rAdjLatest
			off = 9 * k
			if (bus.slotFresh[k]) {
				val j = 12 * k
				val a = bus.xNow
				acc[k] = sqrt(a[j] * a[j] + a[j + 1] * a[j + 1] + a[j + 2] * a[j + 2])
			}
		} else {
			// During HMD stabilization the front-end is intentionally not advanced.
			val limit = IkDefaults.hardPacketAgeMs(t)
			val stamp = t.lastDataTickNs
			if (stamp <= 0L || max(0.0, (now - stamp) * 1e-6) > limit) return
			val q = outageRotation
			if (!t.writePhysicsRotationXyzw(q, 0)) return
			IkMath.quatToMat3(q[0].toDouble(), q[1].toDouble(), q[2].toDouble(), q[3].toDouble(), rawMatrix)
			matrix = rawMatrix
			off = 0
			if (IkDefaults.isPhysicalImuWithAccel(t) && t.accelPolarityTrusted) {
				val accStamp = t.accelReceiptTickNs()
				if (accStamp > 0L && max(0.0, (now - accStamp) * 1e-6) <= limit) {
					val mag = t.getAcceleration().len().toDouble()
					if (mag.isFinite()) acc[k] = mag
				}
			}
		}
		val qRaw = t.getRawRotation()
		if (!IkMath.isFiniteNonZeroQuat(qRaw)) return
		rawX[k] = qRaw.x.toDouble()
		rawY[k] = qRaw.y.toDouble()
		rawZ[k] = qRaw.z.toDouble()
		rawW[k] = qRaw.w.toDouble()
		up[k] = matrix[off + 4]
		yaw[k] = IkMath.verticalYawDegFromMat3(matrix, off)
		fresh[k] = true
	}

	private fun predictSeated(poseDt: Double, now: Long, bus: FrontEndSignalBus, roomLive: Boolean) {
		lastChipDtS = 0.0
		if (!seatedEnabled) return
		// The headset can reset the pose clock before this call. The chip
		// interval still starts at the last reading that reached the estimator.
		val dt = if (lastChipTickNs == 0L) poseDt else (now - lastChipTickNs) * 1e-9
		if (dt < 0.0 || dt > SeatedLyingDriftEstimator.MAX_STEP_DT_S) {
			seated.onClockGap(dt)
			chipReceipt.fill(0L)
			lastChipTickNs = 0L
			prevHmdYawDeg = Double.NaN
			prevHmdYawNs = 0L
			return
		}
		if (dt <= 0.0) return
		lastChipTickNs = now
		lastChipDtS = dt
		if (roomLive && bus.hmdFresh && bus.hasQHmd) {
			val hmdYawNow = IkMath.hmdYawRadFromMat3(bus.rHmd, 0) * RAD_TO_DEG
			if (hmdYawNow.isFinite()) {
				var hmdValid = false
				var hmdWyDps = 0.0
				if (prevHmdYawDeg.isFinite() && prevHmdYawNs > 0L && now > prevHmdYawNs) {
					val hmdDt = (now - prevHmdYawNs) * 1e-9
					if (hmdDt in 1e-4..0.25) {
						hmdWyDps = wrapDeg(hmdYawNow - prevHmdYawDeg) / hmdDt
						hmdValid = hmdWyDps.isFinite()
					}
				}
				seated.setHmdIntervalYawRate(hmdWyDps, hmdValid)
				prevHmdYawDeg = hmdYawNow
				prevHmdYawNs = now
			} else {
				seated.setHmdIntervalYawRate(0.0, false)
				prevHmdYawDeg = Double.NaN
				prevHmdYawNs = 0L
			}
		} else {
			seated.setHmdIntervalYawRate(0.0, false)
			prevHmdYawDeg = Double.NaN
			prevHmdYawNs = 0L
		}
		for (k in 0..8) {
			val tracker = bus.sensor(k)
			readChip(tracker, k, now, bus, stabilizing)
			val stamp = if (stabilizing) tracker?.lastDataTickNs ?: 0L else bus.slotSampleNs[k]
			val previous = chipReceipt[k]
			chipReceipt[k] = if (fresh[k]) stamp else 0L
			// A delayed pose can straddle two grid lines. Interpolate only
			// between distinct receipts within this sensor's freshness limit.
			if (dt > SeatedLyingDriftEstimator.SAMPLE_DT_S && fresh[k]) {
				val limit = IkDefaults.hardPacketAgeMs(tracker)
				fresh[k] = previous > 0L &&
					stamp > previous &&
					(stamp - previous) * 1e-6 <= limit &&
					dt * 1000.0 <= limit
			}
		}
		val tilted = fresh[0] &&
			fresh[2] &&
			(up[0] < 0.78 || up[2] < 0.78 || (fresh[3] && fresh[4] && max(up[3], up[4]) < 0.65))
		tiltDuration = if (tilted) tiltDuration + dt else 0.0
		val predict = if (roomLive) fast.seated else tiltDuration >= 2.0
		if (inSeat != predict) {
			if (predict) expireStandingGoals(now, enteringSeat = true)
			// A missing torso tracker can itself lower upright confidence.
			// Require a valid transition, without coupling slots once seated.
			val handoff = predict && roomLive && fresh[0] && fresh[2]
			forgetCommands(retainAcquisition = true, enteringSeat = handoff)
		}
		inSeat = predict
		// Seated ticks return before the standing glance timers are refreshed.
		// Test this tick's projected head/chest pair against both online and
		// displayed chest references, and retire the goal so looking back cannot resume it.
		if (inSeat &&
			carrySign[2] != 0.0 &&
			(!roomLive || !fresh[2] || glance(0.0, online[2], dt) > 0.0 || glance(0.0, applied[2], dt) > 0.0)
		) {
			carrySign[2] = 0.0
		}
		val lyingNow = BackgroundReferenceEstimator.lyingArmsEnabled && predict && fresh[2] && up[2].isFinite() && up[2] < 0.45
		val suppressArms = if (lyingNow) lyingArmBgOwnerMask and lyingArmPressedMask.inv() else 0
		seated.stepTick(
			dt, predict, hasWaist, hasLeftArm, hasRightArm,
			rawX, rawY, rawZ, rawW, acc, fresh, yaw, up, applied, prediction, optical,
			null, suppressArms,
		)
	}

	private fun glance(previous: Double, chest: Double, dt: Double): Double = if (!relativeGaze.isFinite() || !chest.isFinite() || abs(wrapDeg(relativeGaze - chest)) > GAZE_THRESH_DEG) {
		GAZE_DEBOUNCE_S
	} else {
		max(0.0, previous - dt)
	}

	@Synchronized
	fun onSensorBindingsChanged(changed: Int) {
		for (side in 0..1) {
			if (changed and LegRollObserver.mask(side) != 0) {
				legReplacedMask = legReplacedMask or (1 shl side)
				legRoll.clear(side)
			}
		}
		currentRc++
		clearReassignedAngles(changed)
		for (k in 0..8) {
			if (changed and (1 shl k) != 0) {
				chipReceipt[k] = 0L
				holdDriftDeliveredDeg[k] = 0.0
				s2HoldWasActive[k] = false
				seated.resetStage2HoldSlot(k)
			}
		}
		reset(clearYaw = false, fixed = true, resetChipClock = false)
	}

	private fun clearReassignedAngles(changed: Int) {
		for (k in 0..8) {
			if (changed and (1 shl k) == 0) continue
			applied[k] = 0.0
			if (k < 7) online[k] = 0.0
		}
	}

	@Synchronized
	fun ingestPreHeadingFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long,
		bus: FrontEndSignalBus,
		posture: PostureAndStandingState,
	) {
		pendingTick = false
		if (!isApplyingLive() || pausedForTracking || skeleton.getPauseTracking()) return
		if (lastNs == nowNs) return
		val elapsed = (nowNs - lastNs) * 1e-9
		val worn = !stabilizing && bus.hmdFresh && bus.hasQHmd && !posture.hmdOffHead
		if ((!worn) != offHead || (lastNs != 0L && (elapsed < 0.0 || elapsed > FrontEndSignalBus.MAX_DT_S))) {
			interrupt(resetChipClock = false, retainAcquisition = true)
			offHead = !worn
		}
		val dt = if (lastNs == 0L) 0.0 else elapsed
		lastNs = nowNs
		if (!stabilizing) {
			hasWaist = bus.hasWaist
			hasLeftArm = bus.hasLeftArm
			hasRightArm = bus.hasRightArm
			usableMask = bus.orientationFreshMask and bus.slotOpticalMask.inv()
			// A wearer may move one arm while the torso stays still. Its
			// own 3 Hz acceleration can clear the same 0.20 m/s^2 motion
			// floor as the chest. It never supplies a heading or a vote for
			// the opposite arm.
			for (side in 0..1) {
				val k = 7 + side
				val j = 3 * k
				val a = bus.aF
				arms[side].acceleration = if (bus.slotUsable[k]) sqrt(sq(a[j]) + sq(a[j + 1]) + sq(a[j + 2])) else 0.0
			}
			lyingArmPressedMask = if (usableMask and 4 != 0) {
				val gx = bus.rAdjLatest[21]
				val gz = bus.rAdjLatest[23]
				val proneNow = gz.isFinite() && gz > 0.55
				(if (proneNow || (gx.isFinite() && gx > 0.35)) 1 else 0) or
					(if (proneNow || (gx.isFinite() && gx < -0.35)) 2 else 0)
			} else {
				0
			}
			val excluded = bus.slotOpticalMask or (if (hasLeftArm) 0 else 128) or (if (hasRightArm) 0 else 256)
			if (optical != excluded) {
				optical = excluded
				seated.setOpticalSlotMask(optical)
				for (k in 0..8) {
					if (optical and (1 shl k) == 0) continue
					applied[k] = 0.0
					if (k < 7) {
						online[k] = 0.0
					} else {
						arms[k - 7].reset()
						lyingArmBgOwnerMask = lyingArmBgOwnerMask and (1 shl (k - 7)).inv()
					}
				}
				cacheAngles()
			}
		}
		if (!strapEstimator.hasCleanReset) return
		// During HMD stabilization the bus is frozen. Skip these samples
		// entirely. The next valid tick still sees the true elapsed time.
		if (calibratedMountingMode && !stabilizing) {
			var fresh = 0
			if (worn) {
				for (side in 0..1) {
					val pair = LegRollObserver.mask(side)
					if (usableMask and pair == pair && hasCalibratedLeg(skeleton, side)) {
						fresh = fresh or (1 shl side)
					}
				}
			}
			var acceleration = 0
			for (side in 0..1) {
				val th = 3 + side
				val sh = 5 + side
				if (fresh and (1 shl side) != 0 &&
					IkDefaults.isPhysicalImuWithAccel(bus.sensor(th)) &&
					IkDefaults.isPhysicalImuWithAccel(bus.sensor(sh))
				) {
					val thStamp = bus.slotAccelStampNs(th)
					val shStamp = bus.slotAccelStampNs(sh)
					val thBridge = thStamp > 0L && nowNs >= thStamp && (nowNs - thStamp) <= 150_000_000L
					val shBridge = shStamp > 0L && nowNs >= shStamp && (nowNs - shStamp) <= 150_000_000L
					if ((bus.slotFresh[th] || thBridge) && (bus.slotFresh[sh] || shBridge)) {
						acceleration = acceleration or (1 shl side)
					}
				}
			}
			legRoll.step(
				nowNs,
				bus.rAdjLatest,
				fresh,
				bus.xNow,
				acceleration,
				bus.slotAccelStampNs(3),
				bus.slotAccelStampNs(5),
				bus.slotAccelStampNs(4),
				bus.slotAccelStampNs(6),
			)
		}
		if (worn) {
			lastStandingY = posture.yStandM
			relativeGaze = projectedYaw(bus.rHmd, 0) - projectedYaw(bus.rAdjLatest, 18)
			upright = posture.uprightAhr
			val valid = bus.svfUsableSlotMask and optical.inv()
			fast.sample(nowNs, bus, posture, strapEstimator, valid)
			// A gap may suspend a branch without assigning its parent to the missing slot.
			roomMask = if (valid and 0x204 == 0x204) valid and 0x7f else 0
			if (roomMask and 1 == 0) roomMask = roomMask and 6
			if (roomMask and 8 == 0) roomMask = roomMask and 32.inv()
			if (roomMask and 16 == 0) roomMask = roomMask and 64.inv()
		}
		predictSeated(dt, nowNs, bus, worn)
		if (!worn || inSeat) {
			applied.copyInto(target)
			if (inSeat && lyingArmPressedMask != 0) {
				for (side in 0..1) {
					val bit = 1 shl side
					if (lyingArmPressedMask and bit != 0) {
						arms[side].disarmLying(latchPress = true)
						lyingArmBgOwnerMask = lyingArmBgOwnerMask and bit.inv()
					}
				}
			}
			val lyingPosture = worn &&
				inSeat &&
				BackgroundReferenceEstimator.lyingArmsEnabled &&
				fresh[2] &&
				up[2].isFinite() &&
				up[2] < 0.45
			if (!lyingPosture) {
				lyingArmBgOwnerMask = 0
				if (wasLyingPosture && fresh[2] && up[2].isFinite() && up[2] >= 0.45) {
					wasLyingPosture = false
					arms[0].disarmLying(latchPress = true)
					arms[1].disarmLying(latchPress = true)
				}
				if (seatedEnabled && seated.enabled && lastChipDtS > 0.0) {
					stepStage2HoldDrift(
						dtS = lastChipDtS,
						nowNs = nowNs,
						activeControlMask = 0,
						suppressArmMask = 0,
						allowApply = inSeat || worn,
					)
				}
			} else {
				wasLyingPosture = true
			}
			pendingTick = lyingPosture && dt > 0.0
			return
		}
		wasLyingPosture = false
		lyingArmBgOwnerMask = 0
		val result = fast.take(nowNs, strapEstimator)
		val obs = observation
		if (obs != null && (nowNs - obs.sampleNs > FAST_LIFETIME_NS || fast.seated || fast.isRevisionInvalidated(obs.revision))) {
			observation = null
			displayFastMask = 0
			anchorMask.fill(false)
		} else if (obs != null) {
			// A broken path needs a new measurement before it can command
			// the display or contradict a later historical correction.
			displayFastMask = displayFastMask and roomMask
			for (k in 0..6) if (roomMask and (1 shl k) == 0) anchorMask[k] = false
		}
		onlineGlance = glance(onlineGlance, chestReference(result ?: observation), dt)
		if (result != null) acceptFast(result)
		if (upright && !fast.seated && !isSidewaysGaze() && observation != null) {
			for (k in 0..6) {
				if (roomMask and (1 shl k) == 0) continue
				online[k] = fastStep(online[k], onlineTarget[k], observation!!.boost[k], dt)
			}
		}
		pendingTick = dt > 0.0
	}

	// Neck translation measures the chest in the room. Comparing gaze
	// against a rate-limited correction instead can misread the entire
	// acquisition interval as a glance, preventing that very correction.
	private fun chestReference(obs: Result?): Double = if (obs != null && obs.accepted[2] && roomMask and 4 != 0) obs.angle[2] else online[2]

	@JvmOverloads
	fun runFastObserverCycleOnce(allowStationarySkip: Boolean = true): Boolean = isApplyingLive() &&
		!pausedForTracking &&
		!stabilizing &&
		!offHead &&
		fast.solve(strapEstimator, yawGaugeLedger, allowStationarySkip)

	private fun proposal(result: Result, k: Int, hold: Double, display: Boolean = false): Double {
		val strong = if (k <= 4 && result.info[k] >= 600.0) ((result.unwind[k] - 0.45) / 0.55).coerceIn(0.0, 1.0) else 0.0
		val soften = if (display && result.stable && upright && !isSidewaysGaze()) {
			result.unwind[k] * ramp(0.85, 0.95, result.meanR)
		} else {
			0.0
		}
		return fastTarget(hold, result.angle[k], result.gain[k], result.unwind[k], strong, soften)
	}

	private fun acceptFast(result: Result) {
		observation = result
		displayFastMask = 0
		anchorMask.fill(false)
		for (k in 0..6) {
			val bit = 1 shl k
			val valid = result.accepted[k] && roomMask and bit != 0
			// A partial fit may supply a missing display correction, never an
			// independent fusion anchor or an update to the causal prior.
			val full = valid && result.partialTorsoMask and bit == 0
			onlineTarget[k] = if (full) proposal(result, k, online[k]) else online[k]
			if (valid) {
				fastTarget[k] = proposal(result, k, applied[k], display = true)
				displayFastMask = displayFastMask or bit
				anchorMask[k] = full
			}
		}
	}

	/**
	 * Blend against the live measurement, not against the speed of
	 * its servo. Use the causal trajectory as a weak prior. The two
	 * fits share sensor history, so these weights are control gains.
	 */
	private fun blendBody(r: BackgroundReferenceResult, allowed: Int, age: Double): Int {
		strapEstimator.copyOnlineGreenMinEig9(strength)
		for (e in BodyHeading.edges) {
			val w = r.minEigBg[e]
			if (strapEstimator.isEdgeSuspectedSlip(e)) {
				strength[e] = 0.0
			} else if (w.isFinite() && w > 0.0 && r.slipCleanBg[e]) {
				strength[e] = max(strength[e], w)
			}
		}
		BodyHeading.strapWeights(strength, hasWaist, strapWeight)
		var anchors = 0
		for (k in 0..6) {
			val bit = 1 shl k
			val w = strapWeight[k]
			val sigma = r.sigmaBgDeg[k]
			if (allowed and bit == 0 || !r.psiBgDeg[k].isFinite() || !(sigma >= 0.0 && sigma <= 15.0) || w <= 0.0) continue
			val supported = r.obsState[k] == OBS_OBSERVED || (r.obsState[k] == OBS_BRIDGED && w >= 1.0 && sigma <= 12.0)
			val precision = r.lsPub7x7[k * 7 + k]
			if (supported && precision > 0.0 && precision.isFinite()) anchors = anchors or bit
		}
		if (anchors == 0) return 0
		matrix.fill(0.0)
		residual.fill(0.0)
		for (i in 0..6) {
			if (anchors and (1 shl i) == 0) continue
			val obs = observation
			val support = if (obs != null && anchorMask[i]) 0.15 * obs.gain[i] * obs.info[i] else 0.0
			val weight = LIVE_FLOOR + support
			liveWeight[i] = LIVE_CAP * weight / (LIVE_CAP + weight)
			liveMean[i] = online[i]
			val historical = r.psiBgDeg[i] - compensation[i] * RAD_TO_DEG
			agreement[i] = 0.0
			if (support > 0.0 && obs != null) {
				liveMean[i] += support / weight * wrapDeg(obs.angle[i] - online[i])
				// Only corroborate a direction shared by both physical fits.
				val fastStep = wrapDeg(obs.angle[i] - applied[i])
				val slowStep = wrapDeg(historical - applied[i])
				if (fastStep * slowStep > 0.0) {
					agreement[i] = obs.gain[i] * ramp(10.0, 4.0, abs(wrapDeg(historical - obs.angle[i])))
				}
			}
			residual[i] = wrapDeg(historical - liveMean[i]) * DEG_TO_RAD
			for (j in 0..i) {
				if (anchors and (1 shl j) == 0) continue
				val value = 0.5 * (r.lsPub7x7[i * 7 + j] + r.lsPub7x7[j * 7 + i]) * sqrt(strapWeight[i] * strapWeight[j])
				if (!value.isFinite()) return 0
				matrix[i * 7 + j] = value
				matrix[j * 7 + i] = value
			}
		}
		q.fill(CONTROL_NOISE_SQ * DEG_TO_RAD * DEG_TO_RAD * age)
		if (!IkMath.woodburyInfoPredictInPlace(7, matrix, q, predicted, work, chol, y)) return 0
		for (i in 0..6) {
			val priorWeight = if (anchors and (1 shl i) != 0) liveWeight[i] else LIVE_FLOOR
			var sum = 0.0
			for (j in 0..6) {
				val v = 0.5 * (predicted[i * 7 + j] + predicted[j * 7 + i])
				matrix[i * 7 + j] = v
				sum += v * residual[j]
			}
			matrix[i * 7 + i] += priorWeight
			rhs[i] = sum
		}
		if (!IkMath.solveSpdCholeskyInPlace(7, matrix, rhs, delta, chol)) return 0
		reducingMask = 0
		for (k in 0..6) {
			val bit = 1 shl k
			if (anchors and bit == 0) continue
			val change = wrapDeg(liveMean[k] + delta[k] * RAD_TO_DEG - applied[k])
			if (!change.isFinite()) {
				anchors = anchors and bit.inv()
				continue
			}
			val obs = observation
			val hasFreshFast = obs != null && anchorMask[k]
			val isReducing = reducing(applied[k], change)
			// A directional change towards zero needs a measured angle and
			// a supported attachment. Taper between strong observations and
			// the usable body uncertainty limit, including elapsed time.
			val confidence = if (isReducing) {
				val sigma = r.sigmaBgDeg[k]
				val sigmaNow = sqrt(sigma * sigma + CONTROL_NOISE_SQ * age)
				// Compare the actual signed proposal after fusion. A missing
				// fast measurement has no vote against an observed reduction.
				val opposed = hasFreshFast && change * wrapDeg(obs.angle[k] - applied[k]) < 0.0
				val measured = when {
					opposed -> 0.0
					r.obsState[k] == OBS_OBSERVED -> 1.0
					else -> agreement[k]
				}
				if (strapWeight[k] < 1.0) 0.0 else measured * ramp(12.0, 4.0, sigmaNow)
			} else if (r.obsState[k] == OBS_BRIDGED && hasFreshFast) {
				// Do not let a lagged bridge overtake a fresh fast fit that
				// disagrees or requests a larger step in the same direction.
				val obsStep = wrapDeg(obs.angle[k] - applied[k])
				val fastStep = if (displayFastMask and bit != 0) wrapDeg(fastTarget[k] - applied[k]) else 0.0
				val lagged = change * obsStep <= 0.0 ||
					(displayFastMask and bit != 0 && (fastStep * change < 0.0 || abs(fastStep) > abs(change)))
				if (lagged) 0.0 else 1.0
			} else {
				1.0
			}
			if (confidence == 0.0) {
				anchors = anchors and bit.inv()
			} else if (isReducing) {
				reducingMask = reducingMask or bit
			}
			fused[k] = wrapDeg(applied[k] + confidence * change)
		}
		return anchors
	}

	private fun eligible(r: BackgroundReferenceResult?, now: Double): Boolean {
		if (r == null ||
			!r.valid ||
			r.rc != currentRc ||
			r.topologyMode6T == hasWaist ||
			r.solveSeq <= invalidThrough ||
			r.solveSeq < newestSolve ||
			!now.isFinite() ||
			!r.tPubSec.isFinite() ||
			r.tPubSec > now
		) {
			return false
		}
		if (bg != null && (!bg.enabled || r.solveEpoch != bg.solveEpoch() || r.mountEpoch != bg.getCurrentMountEpoch())) return false
		newestSolve = r.solveSeq
		return true
	}

	private fun chooseBackground(r: BackgroundReferenceResult?, allowed: Int, now: Double) {
		val revision = strapEstimator.headingRevision
		val sequence = r?.solveSeq ?: -1L
		val sample = observation?.sampleNs ?: 0L
		if (sequence == previousSolve &&
			allowed == previousAllowed &&
			sample == previousFast &&
			revision == previousRevision &&
			now < refreshAt
		) {
			return
		}
		previousSolve = sequence
		previousAllowed = allowed
		previousFast = sample
		previousRevision = revision
		refreshAt = now + 1.0
		reducingMask = 0
		fusionMask = if (r != null && allowed != 0) blendBody(r, allowed, now - r.tPubSec) else 0
		// Once a slot has moved under a newer source the old fast proposal
		// is spent. The next accepted fast result may take over immediately.
		displayFastMask = displayFastMask and fusionMask.inv()
	}

	private fun backgroundStep(r: BackgroundReferenceResult, k: Int, dt: Double, gain: Double) {
		val current = applied[k]
		target[k] = fused[k]
		val error = wrapDeg(fused[k] - current)
		val magnitude = abs(error)
		val sigma = r.sigmaBgDeg[k]
		// During a short bridge the historical fit alone cannot earn a
		// faster step. Check the current fast fit of joint motion
		// against it without adding their overlapping information.
		val measured = if (r.obsState[k] == OBS_OBSERVED) ramp(5.0, 2.5, sigma) else 0.0
		// Prefer a coherent acquisition when both fits resolve a large
		// error. Double the 1.75 deg/s ceiling only at full agreement
		// (0.0175 deg per 5 ms). No additional statistical weight.
		val speed = max(1.25 * measured, 3.0 * agreement[k])
		val boost = speed * ramp(4.0, 10.0, magnitude) * ramp(2.0, 4.0, magnitude / max(sigma, 1.0))
		val next = boundedStep(current, error, gain, dt * (MAX_SLEW_DEG_PER_S + boost))
		// A cached reduction can reach the fast observation before the
		// next fusion. Spend only the part both fits still support,
		// keeping the boundary active even after crossing zero.
		val obs = observation
		if (obs != null && anchorMask[k] && (reducingMask and (1 shl k) != 0 || reducing(current, error))) {
			val remaining = wrapDeg(obs.angle[k] - current)
			val step = wrapDeg(next - current)
			if (step * remaining <= 0.0 || abs(step) >= abs(remaining)) {
				target[k] = if (step * remaining > 0.0) obs.angle[k] else current
				fused[k] = target[k]
				applied[k] = target[k]
				return
			}
		}
		applied[k] = next
	}

	private fun armWithinControlUncertainty(
		sigmaDeg: Double,
		age: Double,
		unsupported: Double,
		noiseSq: Double = CONTROL_NOISE_SQ,
	): Boolean = sq(max(sigmaDeg, 3.5)) + noiseSq * max(age, unsupported) <= sq(15.0)

	private fun advanceArmAngle(
		side: Int,
		angleDeg: Double,
		sigmaDeg: Double,
		age: Double,
		unsupported: Double,
		dt: Double,
		markAcquired: Boolean,
		noiseSq: Double = CONTROL_NOISE_SQ,
	): Boolean {
		val arm = arms[side]
		val k = 7 + side
		val variance = sq(max(sigmaDeg, 3.5))
		// Both the estimate and its supporting hand observation must stay
		// within the admission uncertainty. Do not add overlapping ages.
		if (!armWithinControlUncertainty(sigmaDeg, age, unsupported, noiseSq)) return false
		val sigma = sqrt(variance + noiseSq * age)
		val current = applied[k]
		val angle = wrapDeg(angleDeg)
		val error = wrapDeg(angle - current)
		val persistence = 144.0 / (144.0 + noiseSq * unsupported)
		val z = abs(error) / sigma
		val speed = persistence + 2.5 * ramp(10.0, 4.5, sigma) * ramp(2.0, 5.0, z)
		// During a clear arm swing, allow the same 3.5 deg/s display
		// ceiling as the body. Scale the extra rate by the fraction of
		// squared innovation relative to innovation plus uncertainty.
		// No optical confidence is gained from acceleration.
		val swing = ramp(0.20, 0.37, arm.acceleration)
		val activeRate = persistence * (MAX_SLEW_DEG_PER_S + 3.0 * swing * sq(z) / (1.0 + sq(z)))
		val baseLimit = max(MAX_SLEW_DEG_PER_S * speed, activeRate)
		// Smooth steady-state drift-rate limiting once acquired so settled wobble
		// stays <= 1.8 deg/s for z <= 2.5 while cold acquisition and high-z errors lock promptly.
		val settledCap = 1.8
		val limit = if (arm.acquired && baseLimit > settledCap) {
			settledCap + ramp(2.5, 4.0, z) * (baseLimit - settledCap)
		} else {
			baseLimit
		}
		val gain = 1.0 - exp(-dt * max(1.0, speed) / 2.0)
		if (markAcquired) arm.acquired = true
		target[k] = angle
		applied[k] = boundedStep(current, error, gain, limit * dt)
		return applied[k] != current
	}

	private fun advanceArm(side: Int, now: Double, dt: Double): Boolean {
		val arm = arms[side]
		return advanceArmAngle(side, arm.targetDeg, arm.sigmaDeg, now - arm.pubSec, now - arm.evidence, dt, markAcquired = true)
	}

	private fun eligibleLying(r: LyingArmResult?, now: Double): Boolean {
		if (r == null ||
			!r.valid ||
			r.activeMask == 0 ||
			r.rc != currentRc ||
			r.topologyMode6T == hasWaist ||
			r.solveSeq <= lyingInvalidThrough ||
			r.solveSeq < lyingNewestSolve ||
			!now.isFinite() ||
			!r.tPubSec.isFinite() ||
			r.tPubSec > now
		) {
			return false
		}
		if (bg != null && (!bg.enabled || r.solveEpoch != bg.solveEpoch() || r.mountEpoch != bg.getCurrentMountEpoch())) return false
		lyingNewestSolve = r.solveSeq
		return true
	}

	private fun stepLyingArms(lyingArmRes: LyingArmResult?, nowSec: Double, dtS: Double): Boolean {
		for (side in 0..1) {
			val bit = 1 shl side
			val arm = arms[side]
			if (lyingArmPressedMask and bit != 0 || arm.lyingPressLatch) {
				arm.latchLyingPress(nowSec)
			}
		}
		val lr = if (eligibleLying(lyingArmRes, nowSec)) lyingArmRes else null
		if (yawGaugeLedger != null) yawGaugeLedger.copyOmYawCompRad(compensation)
		val chestYaw = if (lr != null) wrapDeg(lr.chestYawDeg - compensation[2] * RAD_TO_DEG) else Double.NaN
		val chestSigma = lr?.chestSigmaDeg ?: 90.0
		val chestTailDt = if (lr != null) max(0.0, nowSec - lr.tPubSec) else 0.0
		val chestVarNow = if (lr != null && lr.hasChestAnchor() && chestSigma in 0.0..12.0) {
			sq(chestSigma) + LYING_CHEST_QUIET_NOISE_SQ * chestTailDt
		} else {
			Double.POSITIVE_INFINITY
		}
		val chestStaleDt = if (lr != null) {
			val refT = if (lr.windowEndTSec.isFinite() && lr.windowEndTSec > lr.tPubSec) lr.windowEndTSec else lr.tPubSec
			max(0.0, nowSec - refT)
		} else {
			0.0
		}
		val chestAnchorVar = if (lr != null && lr.hasChestAnchor() && chestSigma in 0.0..12.0) {
			sq(chestSigma) + LYING_CHEST_QUIET_NOISE_SQ * chestStaleDt
		} else {
			Double.POSITIVE_INFINITY
		}
		val chestEffSigma = if (chestYaw.isFinite() && chestAnchorVar.isFinite()) {
			sqrt(chestAnchorVar + sq(wrapDeg(chestYaw - applied[2])))
		} else {
			90.0
		}
		val shoulderOk = chestEffSigma <= 12.0
		syncArmEpochs()
		var nextOwner = 0
		var used = false
		for (side in 0..1) {
			val bit = 1 shl side
			val arm = arms[side]
			if (lyingArmPressedMask and bit != 0) continue
			val sideRes = if (lr != null && (bg == null || lr.epoch(side) == arm.epoch)) lr else null
			if (!shoulderOk) {
				if (sideRes != null) arm.retireLying(sideRes.sideSeq(side)) else arm.disarmLying()
				continue
			}
			if (!arm.acceptsLying(side, sideRes, nowSec, chestVarNow) || sideRes == null) continue
			val required = 4 or (128 shl side)
			if (usableMask and required != required) continue
			val age = max(0.0, nowSec - sideRes.tPubSide(side))
			val unsupported = max(0.0, nowSec - arm.lyingEvidence)
			val armSigma = sideRes.armSigmaDeg(side)
			val baseSigma: Double
			val noiseSq: Double
			if (armSigma.isFinite()) {
				baseSigma = sqrt(chestVarNow + sq(max(armSigma, 3.5)))
				noiseSq = LYING_ARM_NOISE_SQ
			} else {
				baseSigma = sideRes.sigmaDeg(side)
				noiseSq = CONTROL_NOISE_SQ
			}
			if (!armWithinControlUncertainty(baseSigma, age, unsupported, noiseSq)) continue
			nextOwner = nextOwner or bit
			if (arm.acceleration >= 0.20 &&
				advanceArmAngle(side, sideRes.psiDeg(side), baseSigma, age, unsupported, dtS, markAcquired = false, noiseSq = noiseSq)
			) {
				used = true
			}
		}
		lyingArmBgOwnerMask = nextOwner
		if (used && lyingCountedSolve != lyingNewestSolve) {
			bgApplied++
			lyingCountedSolve = lyingNewestSolve
		}
		cacheAngles()
		return used
	}

	/** One display decision per tick, including ticks without a background publication. */
	@JvmOverloads
	@Synchronized
	fun stepHeading(
		bgRes: BackgroundReferenceResult?,
		nowSec: Double,
		dtS: Double,
		lyingArmRes: LyingArmResult? = bg?.getLatestLyingArmResult(),
	): Boolean {
		if (isApplyingLive() && !pausedForTracking && nowSec.isFinite()) {
			for (side in 0..1) {
				if (arms[side].lyingPressLatch) arms[side].latchLyingPress(nowSec)
			}
		}
		if (!pendingTick) return false
		pendingTick = false
		applied.copyInto(target)
		if (!(dtS > 0.0 && dtS <= FrontEndSignalBus.MAX_DT_S) || !isApplyingLive() || pausedForTracking || stabilizing || offHead) return false
		val lyingPosture = BackgroundReferenceEstimator.lyingArmsEnabled && inSeat && fresh[2] && up[2].isFinite() && up[2] < 0.45
		if (inSeat) {
			if (!lyingPosture) {
				lyingArmBgOwnerMask = 0
				return false
			}
			val armUsed = stepLyingArms(lyingArmRes, nowSec, dtS)
			if (seatedEnabled && seated.enabled && lastChipDtS > 0.0) {
				val suppress = lyingArmBgOwnerMask and lyingArmPressedMask.inv()
				stepStage2HoldDrift(
					dtS = lastChipDtS,
					nowNs = lastNs,
					activeControlMask = lyingArmBgOwnerMask shl 7,
					suppressArmMask = suppress,
					allowApply = true,
				)
			}
			return armUsed
		}
		lyingArmBgOwnerMask = 0
		val r = if (eligible(bgRes, nowSec)) bgRes else null
		if (yawGaugeLedger != null) yawGaugeLedger.copyOmYawCompRad(compensation)
		val chestYaw = if (r != null) wrapDeg(r.psiBgDeg[2] - compensation[2] * RAD_TO_DEG) else Double.NaN
		val rChestValid = r != null &&
			r.obsState[2] != OBS_UNOBSERVABLE &&
			r.sigmaBgDeg[2] >= 0.0 &&
			r.sigmaBgDeg[2] <= 15.0 &&
			chestYaw.isFinite()
		val credible = rChestValid && abs(wrapDeg(chestYaw - chestReference(observation))) <= 35.0
		displayGlance = if (credible) glance(displayGlance, chestYaw, dtS) else onlineGlance
		// A glance can block the command loop, including rememberGoal itself.
		if (onlineGlance > 0.0 || displayGlance > 0.0) carrySign[2] = 0.0
		val pose = upright && !fast.seated
		val obs = observation
		// A short walk can resume an existing, qualified historical
		// estimate before there is enough data for a new fast estimate.
		val motion = obs?.motion == true || (fast.moving && (!fast.evaluated || obs?.weakMotion == true))
		val allowed = if (pose && motion && displayGlance == 0.0) roomMask else 0
		chooseBackground(r, if (credible) allowed else 0, nowSec)
		val gain = if (fusionMask == 0) 0.0 else 1.0 - exp(-dtS / 2.0)
		var activeControlMask = 0
		for (k in 0..6) {
			val bit = 1 shl k
			if (allowed and bit == 0) continue
			val before = applied[k]
			if (fusionMask and bit != 0 && r != null) {
				backgroundStep(r, k, dtS, gain)
				activeControlMask = activeControlMask or bit
			} else if (obs != null && displayFastMask and bit != 0 && !isSidewaysGaze()) {
				target[k] = fastTarget[k]
				// Reserve the higher display slew for active motion and
				// a fit strong enough to reverse a correction. Keep the
				// causal mounting trajectory on its own slower response.
				val boost = if (fast.moving) obs.boost[k] * (1.0 + 2.0 * obs.unwind[k]) else obs.boost[k]
				applied[k] = fastStep(applied[k], target[k], boost, dtS)
				activeControlMask = activeControlMask or bit
			}
			if (activeControlMask and bit != 0) rememberGoal(k, before, r, obs, nowSec)
		}
		expireStandingGoals(lastNs)
		var used = fusionMask != 0
		syncArmEpochs()
		val shoulderReady = credible && abs(wrapDeg(chestYaw - applied[2])) <= 35.0
		shoulderLossDuration = when {
			!rChestValid -> SHOULDER_LOSS_DEBOUNCE_S
			shoulderReady -> 0.0
			else -> shoulderLossDuration + dtS
		}
		val shoulderRetired = !rChestValid || shoulderLossDuration >= SHOULDER_LOSS_DEBOUNCE_S
		for (side in 0..1) {
			// A later withdrawal retires the command even during a glance.
			val arm = arms[side]
			val sideResult = if (r != null && (bg == null || r.armEpoch[side] == arm.epoch)) r else null
			val bit = 1 shl side
			val chestIndependent = sideResult != null &&
				(
					(sideResult.armChestIndependentMask and bit) != 0 ||
						arm.canContinueChestIndependent(side, sideResult)
					)
			if (!chestIndependent) {
				if (shoulderRetired) {
					arm.retire(sideResult?.solveSeq ?: 0L)
					continue
				}
				if (!shoulderReady) continue
			}
			if (!arm.accepts(side, sideResult, nowSec) || sideResult == null) continue
			val required = 4 or (128 shl side)
			if (!pose || displayGlance > 0.0 || usableMask and required != required || !(motion || arm.acceleration >= 0.20)) continue
			if (armWithinControlUncertainty(arm.sigmaDeg, nowSec - arm.pubSec, nowSec - arm.evidence)) {
				activeControlMask = activeControlMask or (128 shl side)
				if (advanceArm(side, nowSec, dtS)) used = true
			}
		}
		if (seatedEnabled && seated.enabled && lastChipDtS > 0.0) {
			stepStage2HoldDrift(
				dtS = lastChipDtS,
				nowNs = lastNs,
				activeControlMask = activeControlMask,
				suppressArmMask = 0,
				allowApply = true,
			)
		}
		if (used && countedSolve != newestSolve) {
			bgApplied++
			countedSolve = newestSolve
		}
		cacheAngles()
		return used
	}

	private fun syncArmEpochs() {
		val b = bg ?: return
		for (side in 0..1) {
			val gen = b.getArmEpoch(side)
			val arm = arms[side]
			if (arm.epoch != gen) {
				arm.reset(retainAcquisition = false)
				arm.epoch = gen
				lyingArmBgOwnerMask = lyingArmBgOwnerMask and (1 shl side).inv()
			}
		}
	}

	private fun cacheAngles() {
		syncArmEpochs()
		if (!hasWaist) {
			applied[1] = applied[0]
			target[1] = target[0]
			online[1] = online[0]
		}
		rotated = 0
		for (k in 0..8) {
			val angle = (applied[k] * DEG_TO_RAD).toFloat()
			if (abs(angle) > 1e-5f) rotated = rotated or (1 shl k)
			if (yawRad[k] == angle) continue
			yawRad[k] = angle
			yawW[k] = cos(0.5 * angle).toFloat()
			yawY[k] = sin(0.5 * angle).toFloat()
		}
		if (bg != null && bg.enabled && isApplyingLive()) {
			bg.setAppliedArmState(applied[7], applied[8], arms[0].acquired, arms[1].acquired)
		}
	}

	// Apply the correction of the source used by stock FK. Rendering cannot
	// acquire a measurement or move the servo.
	fun applyDownstream(skeleton: HumanSkeleton, onlineMounting: OnlineMountingEstimator?) {
		if (skeleton.getPauseTracking()) return
		val useYaw = isApplyingLive() && rotated != 0
		if (useYaw) rotateBones(skeleton)
		val mounted = onlineMounting?.applyDownstreamToBones(skeleton) ?: false
		val left = isApplyingLive() && hasCalibratedLeg(skeleton, 0)
		val right = isApplyingLive() && hasCalibratedLeg(skeleton, 1)
		val leftRoll = if (left) legRoll.degrees(0) * DEG_TO_RAD else 0.0
		val rightRoll = if (right) legRoll.degrees(1) * DEG_TO_RAD else 0.0
		val leftShin = if (left) legRoll.shinDegrees(0) * DEG_TO_RAD else 0.0
		val rightShin = if (right) legRoll.shinDegrees(1) * DEG_TO_RAD else 0.0
		if (!useYaw && !mounted && leftRoll == 0.0 && rightRoll == 0.0 && leftShin == 0.0 && rightShin == 0.0) return
		val separateWaist = skeleton.hipTracker != null && skeleton.waistTracker != null
		var compensated = false
		for (k in 0..6) {
			val slot = if (k == 1 && !separateWaist) 0 else k
			val yc = onlineMounting?.getYawCompRad(slot) ?: 0f
			if (abs(yc) > 1e-5f) {
				compensated = true
				val half = 0.5 * (yc.toDouble() + if (useYaw) yawRad[slot].toDouble() else 0.0)
				downstreamW[k] = cos(half).toFloat()
				downstreamY[k] = sin(half).toFloat()
			} else {
				downstreamW[k] = if (useYaw) yawW[slot] else 1f
				downstreamY[k] = if (useYaw) yawY[slot] else 0f
			}
		}
		skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(
			useAhYaw = useYaw || compensated,
			yawW7 = downstreamW,
			yawY7 = downstreamY,
			onlineMounting = if (mounted) onlineMounting else null,
			leftRoll = leftRoll,
			rightRoll = rightRoll,
			leftShin = leftShin,
			rightShin = rightShin,
		)
	}

	private fun rotateBones(s: HumanSkeleton) {
		// Follow the assigned source even when FK holds its last reading.
		// Only the hip explicitly switches to the live waist on dropout.
		val hip = s.hipTracker
		val waist = s.waistTracker
		val chest = s.chestTracker
		val upper = s.upperChestTracker
		val waistSlot = if (s.hipTracker != null) 1 else 0
		// In a dual-chest rig the dedicated upper tracker is not a second
		// copy of slot 2. A temporarily missing chest cannot transfer its yaw.
		val upperSlot = if (s.chestTracker == null) 2 else -1
		val hipOut = when {
			hip?.status?.sendData == false && waist?.status?.sendData == true -> waistSlot
			hip != null -> 0
			waist != null -> waistSlot
			chest != null -> 2
			else -> upperSlot
		}
		val waistOut = when {
			waist != null -> waistSlot
			chest != null -> 2
			hip != null -> 0
			else -> upperSlot
		}
		val chestOut = when {
			chest != null -> 2
			upper != null -> upperSlot
			waist != null -> waistSlot
			else -> hipOut
		}
		val upperOut = if (upper != null) upperSlot else chestOut
		rotate(s.hipBone, hipOut)
		rotate(s.hipTrackerBone, hipOut)
		rotate(s.leftHipBone, hipOut)
		rotate(s.rightHipBone, hipOut)
		rotate(s.waistBone, waistOut)
		rotate(s.chestBone, chestOut)
		if (rotate(s.upperChestBone, upperOut)) {
			rotate(s.chestTrackerBone, upperOut)
			s.syncUpperChestDerivedArmBonesFromUpperChest()
		}
		for (side in 0..1) {
			val left = side == 0
			val thigh = if (left) s.leftUpperLegTracker else s.rightUpperLegTracker
			val shin = if (left) s.leftLowerLegTracker else s.rightLowerLegTracker
			val foot = if (left) s.leftFootTracker else s.rightFootTracker
			val thighSlot = if (thigh != null) 3 + side else hipOut
			val shinSlot = if (shin != null) 5 + side else thighSlot
			rotate(if (left) s.leftUpperLegBone else s.rightUpperLegBone, thighSlot)
			if (!s.isExtendedKneeActiveForLeg(left)) rotate(if (left) s.leftKneeTrackerBone else s.rightKneeTrackerBone, thighSlot)
			rotate(if (left) s.leftLowerLegBone else s.rightLowerLegBone, shinSlot)
			if (foot == null) {
				rotate(if (left) s.leftFootBone else s.rightFootBone, shinSlot)
				rotate(if (left) s.leftFootTrackerBone else s.rightFootTrackerBone, shinSlot)
			}

			val arm = (if (left) s.leftUpperArmTracker else s.rightUpperArmTracker) ?: continue
			if (arm.needReset) continue
			val slot = 7 + side
			val controller = if (left) s.isTrackingLeftArmFromController else s.isTrackingRightArmFromController
			if (!controller) rotate(if (left) s.leftUpperArmBone else s.rightUpperArmBone, slot)
			rotate(if (left) s.leftElbowTrackerBone else s.rightElbowTrackerBone, slot)
			if ((if (left) s.leftLowerArmTracker else s.rightLowerArmTracker) == null) {
				rotate(if (left) s.leftLowerArmBone else s.rightLowerArmBone, slot)
				if (!controller && (if (left) s.leftHandTracker else s.rightHandTracker) == null) {
					rotate(if (left) s.leftHandBone else s.rightHandBone, slot)
					rotate(if (left) s.leftHandTrackerBone else s.rightHandTrackerBone, slot)
				}
			}
		}
	}

	private fun rotate(bone: Bone, slot: Int): Boolean {
		if (slot < 0 || rotated and (1 shl slot) == 0) return false
		val rotation = Quaternion(yawW[slot], 0f, yawY[slot], 0f)
		// getLocalRotation already includes the bone's rotationOffset.
		bone.setRotationRaw((rotation * bone.getLocalRotation()).unit())
		return true
	}

	@Synchronized
	fun refreshSnapshot(): HeadingSnapshot {
		lastSnapshot = buildSnapshot()
		return lastSnapshot
	}

	private fun buildSnapshot(): HeadingSnapshot {
		val result = observation
		var maximum = 0.0
		var correcting = false
		for (k in 0..8) {
			maximum = max(maximum, abs(applied[k]))
			if (abs(wrapDeg(target[k] - applied[k])) > DISPLAY_SETTLED_DEG) correcting = true
		}
		val state = when {
			!enabled -> "OFF"
			pausedForCalibration -> "PAUSED_CALIB"
			pausedForTracking -> "PAUSED_TRACKING"
			offHead || fast.seated -> "PAUSED_POSTURE"
			fast.fillSec < 1.0 -> "WARMING"
			correcting -> "CORRECTING"
			else -> "MONITORING"
		}
		return HeadingSnapshot(
			enabled, isApplyingLive(), state, fast.uprightFraction, isSvfBandOk(), fast.fillSec,
			result?.computeMs ?: 0.0, maximum, applied.copyOf(), target.copyOf(),
			result?.angle?.copyOf() ?: DoubleArray(9), lastStandingY,
		)
	}

	// --- Clean Single-Path HOLD Drift Accounting (zero online[] pollution) ---

	private fun resetStage2HoldAll() {
		carrySign.fill(0.0)
		holdDriftDeliveredDeg.fill(0.0)
		s2HoldWasActive.fill(false)
		seated.resetStage2HoldAllSlots()
	}

	private fun stepStage2HoldDrift(
		dtS: Double,
		nowNs: Long,
		activeControlMask: Int,
		suppressArmMask: Int,
		allowApply: Boolean,
	) {
		lastChipDtS = 0.0
		if (!seatedEnabled || !seated.enabled || !dtS.isFinite() || dtS <= 0.0) return

		var holdMask = 0
		for (k in 0..8) {
			val bit = 1 shl k
			if (k == 1 && !hasWaist) continue
			if (optical and bit != 0) {
				if (s2HoldWasActive[k] || holdDriftDeliveredDeg[k] != 0.0) {
					holdDriftDeliveredDeg[k] = 0.0
					s2HoldWasActive[k] = false
					seated.resetStage2HoldSlot(k)
				}
				continue
			}
			val isArmSuppressed = k >= 7 && (suppressArmMask and (1 shl (k - 7)) != 0)
			val isActive = (activeControlMask and bit != 0) || !allowApply || isArmSuppressed
			if (isActive) {
				// Bumpless handoff on motion resume: applied[k] retains delivered offset; clear HOLD episode
				holdDriftDeliveredDeg[k] = 0.0
				s2HoldWasActive[k] = false
				continue
			}
			holdMask = holdMask or bit
			if (!s2HoldWasActive[k]) {
				s2HoldWasActive[k] = true
				holdDriftDeliveredDeg[k] = 0.0
			}
		}

		seated.evaluateStage2HoldSteps(
			dtS = dtS,
			holdMask = holdMask,
			freshMask = fresh,
			cCurrentDeg9 = holdDriftDeliveredDeg,
			outProposedStepDeg9 = s2ProposedStep,
			outRateDpm9 = s2RateOut,
		)

		val carry = if (inSeat && allowApply && !stabilizing && !offHead) finishGoals(nowNs, holdMask, dtS) else 0

		// Apply one-way torso safety fence BEFORE committing any step; never accumulate HOLD steps into online[]!
		if (seated.torsoSafetyFenceEnabled && hasWaist && fresh[0] && fresh[1] && fresh[2]) {
			var fenceOk = true
			for (k in 0..2) {
				val minUp = if (k == IkDefaults.IMU_CHEST) SeatedLyingDriftEstimator.FENCE_R_CHEST_Y_MIN else SeatedLyingDriftEstimator.FENCE_R_HIP_Y_MIN
				val yEff = yaw[k] + applied[k]
				if (!up[k].isFinite() || up[k] <= minUp || !yEff.isFinite()) {
					fenceOk = false
					break
				}
				s2TorsoY[k] = wrapDeg(yEff)
				s2TorsoProp[k] = s2ProposedStep[k]
			}
			if (fenceOk) {
				for (k in 0..2) s2ProposedStep[k] = SeatedLyingDriftEstimator.boundedTorsoDelta(k, s2TorsoY, s2TorsoProp)
			}
		}

		var anyMoved = false
		for (k in 0..8) {
			if (k == 1 && !hasWaist) continue
			val s = s2ProposedStep[k]
			if (s.isFinite() && s != 0.0) {
				applied[k] = wrapDeg(applied[k] + s)
				target[k] = applied[k]
				// A previously measured angle is not an observation of quiet drift.
				if (carry and (1 shl k) != 0) {
					s2ProposedStep[k] = 0.0
				} else {
					holdDriftDeliveredDeg[k] += s
				}
				anyMoved = true
			} else {
				s2ProposedStep[k] = 0.0
			}
		}
		if (!hasWaist) {
			s2ProposedStep[1] = s2ProposedStep[0]
			s2RateOut[1] = s2RateOut[0]
			if (s2ProposedStep[0] != 0.0 || carry and 1 != 0) {
				applied[1] = applied[0]
				target[1] = applied[0]
				holdDriftDeliveredDeg[1] = holdDriftDeliveredDeg[0]
			}
		}
		seated.recordStage2CommittedSteps(hasWaist, s2ProposedStep, s2RateOut)
		if (anyMoved) cacheAngles()
	}
}

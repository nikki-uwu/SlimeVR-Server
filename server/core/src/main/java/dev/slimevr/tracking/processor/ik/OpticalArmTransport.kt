package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Fixed-size handoff from the optical worker to heading recovery. The worker and
 * pose thread each own a separate instance. Copy it at the same synchronization
 * boundary as the generation of the completed solve.
 */
class OpticalArmTargets {
	internal var epoch = Long.MIN_VALUE
	internal var publicationSequence = Long.MIN_VALUE
	internal var active = 0
	internal val heading = DoubleArray(2)
	internal val precision = DoubleArray(2)
	internal val expiry = DoubleArray(2)
	internal var chestTime = Double.NEGATIVE_INFINITY
	internal var chestYaw = 0.0
	internal var chestVariance = Double.POSITIVE_INFINITY

	fun copyFrom(other: OpticalArmTargets) {
		epoch = other.epoch
		publicationSequence = other.publicationSequence
		active = other.active
		for (i in 0..1) {
			heading[i] = other.heading[i]
			precision[i] = other.precision[i]
			expiry[i] = other.expiry[i]
		}
		chestTime = other.chestTime
		chestYaw = other.chestYaw
		chestVariance = other.chestVariance
	}

	internal fun select(nowS: Double, liveEpoch: Long, healthyMask: Int, liveSequence: Long): Int {
		// A just-published absolute estimate may arrive before the asynchronous
		// observer has rebased its lease. Let that native estimate through immediately.
		if (liveEpoch != epoch || liveSequence != publicationSequence || healthyMask < 0 || !nowS.isFinite()) return 0
		// A side-specific loss/freeze revokes that lease until the next observer poll.
		active = active and healthyMask
		var selected = active
		if (nowS > expiry[0]) selected = selected and 1.inv()
		if (nowS > expiry[1]) selected = selected and 2.inv()
		return selected
	}

	internal fun permitsChestGap(nowS: Double, liveChest: Double): Boolean {
		val age = nowS - chestTime
		if (age < 0.0 || age > 300.0 || !age.isFinite()) return false
		val propagated = sqrt(chestVariance + 0.70 * 0.70 * age)
		return propagated <= 15.0 && abs(wrapDeg(chestYaw - liveChest)) + 1.6448536269514722 * propagated <= 35.0
	}
}

/** Worker-confined state, updated on completed optical blocks and native publications. */
internal class OpticalArmTransport : OpticalArmWitnessSink {
	val targets = OpticalArmTargets()
	private val tracks = Array(2) { OpticalArmTrack() }
	private val generations = LongArray(2) { Long.MIN_VALUE }
	private val floors = DoubleArray(2)
	private val valid = BooleanArray(2)
	private val fresh = BooleanArray(2)
	private val native = BooleanArray(2)
	private val force = BooleanArray(2)
	private val applied = DoubleArray(2)
	private var now = 0.0

	fun setPacing(check: (() -> Boolean)?) {
		tracks[0].abortWork = check
		tracks[1].abortWork = check
	}

	fun syncEpoch(epoch: Long) {
		if (targets.epoch == epoch) return
		targets.epoch = epoch
		targets.publicationSequence = Long.MIN_VALUE
		targets.active = 0
		targets.chestTime = Double.NEGATIVE_INFINITY
		targets.chestVariance = Double.POSITIVE_INFINITY
		generations.fill(Long.MIN_VALUE)
		for (side in 0..1) resetTrack(side, 0.0)
	}

	private fun resetTrack(side: Int, floor: Double) {
		tracks[side].reset(floor)
		floors[side] = floor
		native[side] = false
		force[side] = false
		targets.active = targets.active and (1 shl side).inv()
	}

	fun syncSources(side: Int, generation: Long, floorS: Double, valid: Boolean, fresh: Boolean) {
		if (generations[side] != generation || floorS > floors[side] + 1e-6) {
			resetTrack(side, max(0.0, floorS))
			generations[side] = generation
		}
		this.valid[side] = valid
		this.fresh[side] = fresh
	}

	fun setApplied(left: Double, right: Double) {
		applied[0] = left
		applied[1] = right
	}

	fun beginSync(nowS: Double) {
		now = nowS
		targets.active = 0
	}

	override fun onWitness(
		side: Int,
		generation: Long,
		sourceBlock: Long,
		targetBlock: Long,
		replacesTargetBlock: Long,
		startS: Double,
		endS: Double,
		availableS: Double,
		deltaDeg: Double,
		varianceDeg2: Double,
	) {
		if (generation == generations[side]) {
			tracks[side].observe(sourceBlock, targetBlock, replacesTargetBlock, startS, endS, availableS, deltaDeg, varianceDeg2, now)
		}
	}

	fun update(
		nowS: Double,
		simNowS: Double,
		bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult? = null,
		acceptedMask: Int = 0,
	) {
		val published = bgRes != null && bgRes.valid && bgRes.armSolveEpoch == targets.epoch
		if (published) targets.publicationSequence = bgRes!!.solveSeq
		val effective = if (published) nowS - (simNowS - bgRes!!.tPubSec) else Double.NaN
		if (published &&
			bgRes!!.obsState[2] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE &&
			bgRes.sigmaBgDeg[2] > 0.0 &&
			bgRes.sigmaBgDeg[2] <= 15.0 &&
			bgRes.psiBgDeg[2].isFinite() &&
			effective <= nowS &&
			effective > targets.chestTime
		) {
			targets.chestTime = effective
			targets.chestYaw = bgRes.psiBgDeg[2]
			targets.chestVariance = bgRes.sigmaBgDeg[2] * bgRes.sigmaBgDeg[2]
		}
		targets.active = 0
		for (side in 0..1) {
			val track = tracks[side]
			val bit = 1 shl side
			if (published) {
				val res = bgRes!!
				val slot = 7 + side
				val qualified = acceptedMask and bit != 0 &&
					valid[side] &&
					(res.obsState[slot] == BackgroundReferenceEstimator.OBS_OBSERVED || res.obsState[slot] == BackgroundReferenceEstimator.OBS_BRIDGED)
				val accepted = qualified && track.absolute(res.solveSeq, effective, nowS, res.psiBgDeg[slot], res.sigmaBgDeg[slot])
				force[side] = !accepted && qualified && track.rejectedOlderAnchor
				if (!force[side]) {
					val wasNative = native[side]
					native[side] = accepted
					if (!accepted && res.armCtrlActiveMask and bit != 0) {
						resetTrack(side, max(nowS, floors[side]))
					} else if (!accepted && wasNative) {
						track.startGap(nowS, applied[side])
					}
				}
			}
			if (!valid[side] || !fresh[side]) continue
			val estimate = track.estimate(nowS, native[side])
			val varDeg2: Double
			if (estimate) {
				if (native[side] && abs(track.change) < 1e-6 && !force[side]) continue
				targets.heading[side] = track.target
				varDeg2 = track.targetVariance
			} else if (force[side] && native[side] && track.anchorTime.isFinite()) {
				targets.heading[side] = track.anchorYaw
				varDeg2 = track.anchorVariance
			} else {
				continue
			}
			targets.active = targets.active or bit
			targets.precision[side] = 1.0 / (max(1e-6, varDeg2) * (PI / 180.0) * (PI / 180.0))
			targets.expiry[side] = if (native[side]) nowS + 4.0 else min(nowS + 4.0, track.lastObservationTime + 11.5)
		}
	}
}

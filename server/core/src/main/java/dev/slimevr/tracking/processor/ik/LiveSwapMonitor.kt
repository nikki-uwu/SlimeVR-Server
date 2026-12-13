package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import java.util.concurrent.CancellationException
import java.util.concurrent.locks.ReentrantLock
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

enum class BoneTier { CHEST, WAIST, HIP, THIGH, SHIN, UPPER_ARM }

data class SwapCandidate(
	val roleA: Int,
	val roleB: Int,
	val label: String,
	val gapScore: Double,
	val reason: String,
)

data class SwapAlert(
	val candidates: List<SwapCandidate>,
	val timestampS: Double,
	val snrLr: Double,
	val wSignedCm: Double,
	val rawSlotForCanonical: IntArray,
	val epoch: Long,
) {
	val treeGapScore get() = primary.gapScore
	val primary get() = candidates.first()
	val message = "Possible tracker swap detected " + candidates.joinToString { it.label }
}

internal object TrackerRoles {
	fun roleToBoneTier(role: Int): BoneTier = when (role) {
		0 -> BoneTier.HIP
		1 -> BoneTier.WAIST
		2 -> BoneTier.CHEST
		3, 4 -> BoneTier.THIGH
		5, 6 -> BoneTier.SHIN
		7, 8 -> BoneTier.UPPER_ARM
		else -> throw IllegalArgumentException("Invalid body role $role")
	}

	fun roleLabel(role: Int) = Solver.SLOT_NAMES[role]

	fun hasLrMirrorSwap(candidates: List<SwapCandidate>) = candidates.any {
		it.roleA >= 3 && it.roleB >= 3 && (it.roleA xor it.roleB) and 1 != 0
	}

	fun defaultApplySwapsForCandidates(
		candidates: List<SwapCandidate>,
		snrLr: Double,
		hasUnassigned: Boolean = false,
		lrConfident: Boolean = snrLr >= LR_SIDE_MIN_SNR,
	): Boolean = if (hasUnassigned) lrConfident else candidates.isNotEmpty() && (lrConfident || !hasLrMirrorSwap(candidates))
}

/** One worker-owned snapshot of the shared 50 Hz ring. No pose thread ever waits for inference. */
internal class SwapSnapshot {
	private val cap = SharedRawPoseRing.CAP
	private val t = DoubleArray(cap)
	private val head = FloatArray(3 * cap)
	private val rotation = FloatArray(4 * cap)
	private val conn = IntArray(cap)
	private val fresh = IntArray(cap)
	private val q = FloatArray(cap * 36)
	private val a = FloatArray(cap * 27)
	private val left = FloatArray(cap * 3)
	private val right = FloatArray(cap * 3)
	private val leftOk = BooleanArray(cap)
	private val rightOk = BooleanArray(cap)
	private val meta = IntArray(3)
	private val workspace = IdentificationScratch()
	private val roles = RoleScratch(cap)
	var epoch = -1L
	var seq = -1L

	fun capture(ring: SharedRawPoseRing, minimum: Int): Boolean {
		epoch = ring.snapshotForSwap(minimum, t, head, rotation, conn, fresh, q, a, leftOk, left, rightOk, right, meta)
		seq = ring.totalWritten
		return epoch >= 0L && meta[0] > 0 && Integer.bitCount(meta[1]) <= 1
	}

	/**
	 * A fit can win by assigning the only moving limb to a still torso, then
	 * fitting away most of its motion with a lever arm. Require actual motion
	 * on each moved sensor. A proposed torso sensor must also move on the
	 * scale of another torso sensor, or of the neck when it is the only one.
	 * Use the polarity peer check's 0.20 m/s^2 floor and 2.5:1 amplitude
	 * range on the robust RMS from the same supported samples as the fit.
	 */
	private fun supportedMove(slot: Int, map: IntArray): Boolean {
		val rms = roles.rmsA[map[slot]]
		if (rms < 0.20) return false
		if (slot > IkDefaults.IMU_CHEST) return true
		var otherTorso = false
		for (peer in IkDefaults.IMU_HIP..IkDefaults.IMU_CHEST) {
			if (peer == slot || map[peer] < 0) continue
			val other = roles.rmsA[map[peer]]
			if (other <= 0.0) continue
			otherTorso = true
			if (other >= 0.20 && other >= 0.40 * rms && other <= 2.50 * rms) return true
		}
		return !otherTorso && roles.neckRms >= 0.20 && roles.neckRms >= 0.40 * rms && roles.neckRms <= 2.50 * rms
	}

	fun identify(now: Double, pace: CooperativePacer?): SwapAlert? {
		val n = meta[0]
		val input = Solver.CaptureInput(
			n, IkDefaults.NUM_IMUS, t, head, rotation, conn, fresh, CaptureFloats(q), CaptureFloats(a),
			hasHandL = leftOk, handPosL = left, hasHandR = rightOk, handPosR = right,
		)
		val proc = Solver.preprocessCapture(input, pace, workspace, bridgeFlickerRuns = false) ?: return null
		// In live VR only a complete lower body has enough redundancy for an automatic warning.
		val required = 0x7d
		if ((fresh[n - 1] and required) != required || (conn[n - 1] and required) != required) return null
		for (k in 0..6) if (k != 1 && proc.rawIdxForSlot[k] < 0) return null
		val quarantine = BooleanArray(Solver.MAX_BODY_SLOTS) { meta[1] and (1 shl it) != 0 }
		// Missing acceleration pins the same physical sensor as an unresolved
		// polarity fault. Its independent orientation remains available.
		for (k in proc.activeSlots) if (!proc.slotHasAccel[k]) quarantine[k] = true
		if (quarantine.count { it } > 1) return null
		val stand = Solver.selectStandAnchor(proc, null, roles)
		val result = Solver.verifyAndReassignRoles(proc, stand, quarantine, false, pace, roles, liveWarning = true)
		if (!result.swapped) return null
		val map = result.permToCanonical
		// Calibration can ask for more movement. A live warning must identify *every*
		// moved side of a cycle independently, never break a tie by array order.
		val moved = proc.activeSlots.count { map[it] != it }
		val legMirror = (map[3] == 4 && map[4] == 3) || (map[5] == 6 && map[6] == 5)
		if ((legMirror || (moved > 2 && (3..6).any { map[it] != it })) && result.snrLr < 15.0) return null
		if (moved > 2 && (7..8).any { map[it] >= 0 && map[it] != it } && !result.armKnown) return null
		for (k in proc.activeSlots) {
			if (map[k] == k) continue
			if (((fresh[n - 1] and conn[n - 1]) and (1 shl k)) == 0 || !supportedMove(k, map)) return null
		}
		return SwapAlert(result.swapCandidates, now, result.snrLr, result.userLrM * 100.0, map.copyOf(IkDefaults.NUM_IMUS), epoch)
	}
}

class LiveSwapMonitor @JvmOverloads constructor(private val sharedRing: SharedRawPoseRing = SharedRawPoseRing()) {
	companion object {
		const val CAP = SharedRawPoseRing.CAP
		const val DEFAULT_MIN_MOTION_FRAMES = 500 // ten supported seconds in nominal 20 ms units
	}

	private val worker = ReentrantLock()
	internal val evalPacer = CooperativePacer(400_000L, 6_000_000L, 1)

	@Volatile private var snapshot: SwapSnapshot? = null

	@Volatile private var releaseGen = 0L

	@Volatile private var published: SwapAlert? = null

	@Volatile var isDismissed = false
		private set

	// Binding, polarity, pause, clock and real tracking breaks invalidate both work in flight and its result.
	val activeAlert: SwapAlert?
		get() = published?.takeIf { it.epoch == sharedRing.swapEpochAtomic.get() && Integer.bitCount(sharedRing.quarantinedSlotMask) <= 1 }

	val sampleCount get() = sharedRing.availableFor(sharedRing.swapMinSeq)
	val motionSampleCount get() = sharedRing.swapMotionCount
	private var lastEvalS = Double.NEGATIVE_INFINITY
	private var lastEpoch = -1L
	private var lastSeq = -1L
	private var evalStartReleaseGen = 0L

	fun releaseWorkspace() {
		synchronized(sharedRing.rawRingLock) {
			releaseGen++
			snapshot = null
		}
	}

	internal fun hasAllocatedWorkspace() = snapshot != null

	fun reset() = synchronized(sharedRing.rawRingLock) {
		sharedRing.resetSwapWindow()
		isDismissed = false
		published = null
		releaseWorkspace()
	}

	fun dismiss() = synchronized(sharedRing.rawRingLock) {
		sharedRing.swapEpochAtomic.incrementAndGet()
		isDismissed = true
		published = null
		releaseWorkspace()
	}

	fun setQuarantinedSlotMask(mask: Int) = sharedRing.updateQuarantine(mask)

	fun onPauseTracking() = sharedRing.resetSwapWindow()
	fun setPausedForTracking(paused: Boolean) = sharedRing.resetSwapWindow()
	fun onUnpauseTracking() = sharedRing.resetSwapWindow()

	@JvmOverloads
	fun ingestFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) = sharedRing.ingestFromSkeleton(skeleton, nowNs)

	@JvmOverloads
	fun evaluateIfDue(
		nowS: Double,
		minEvalIntervalS: Double = 5.0,
		minMotionFrames: Int = DEFAULT_MIN_MOTION_FRAMES,
		yFloorM: Double = 0.0,
		paceEnabled: Boolean = false,
	): SwapAlert? {
		if (!worker.tryLock()) return activeAlert
		try {
			val epoch = synchronized(sharedRing.rawRingLock) {
				if (isDismissed || Integer.bitCount(sharedRing.quarantinedSlotMask) > 1) return null
				val current = sharedRing.swapEpochAtomic.get()
				if (sampleCount < minMotionFrames || motionSampleCount < minMotionFrames) return activeAlert
				if (lastEpoch == current && (nowS - lastEvalS < minEvalIntervalS || lastSeq == sharedRing.totalWritten)) return activeAlert
				evalStartReleaseGen = releaseGen
				current
			}
			val startReleaseGen = evalStartReleaseGen
			// Allocate outside the ring lock. Never re-publish a released workspace from a stale pass.
			val ws = snapshot ?: SwapSnapshot()
			synchronized(sharedRing.rawRingLock) {
				if (releaseGen != startReleaseGen || sharedRing.swapEpochAtomic.get() != epoch || isDismissed || !ws.capture(sharedRing, minMotionFrames)) return null
				snapshot = ws
				lastEvalS = nowS
				lastEpoch = epoch
				lastSeq = ws.seq
			}
			val pace = if (paceEnabled) evalPacer else null
			pace?.beginPass(0L)
			val result = try {
				ws.identify(nowS, pace)
			} catch (_: CancellationException) {
				return null
			} finally {
				pace?.endPass()
			}
			synchronized(sharedRing.rawRingLock) {
				if (epoch != sharedRing.swapEpochAtomic.get() || isDismissed || Thread.currentThread().isInterrupted) return null
				published = result
				return result
			}
		} finally {
			worker.unlock()
		}
	}
}

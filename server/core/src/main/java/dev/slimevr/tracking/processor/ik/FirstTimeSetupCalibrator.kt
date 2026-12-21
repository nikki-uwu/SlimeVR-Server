package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkHeadingManager.FirstTimeSetupView
import dev.slimevr.tracking.processor.ik.IkHeadingManager.SetupSummaryView
import dev.slimevr.tracking.processor.ik.IkHeadingManager.UnassignedMappingView
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator as Mount

/** Keep the true source role separate from the seed permutation used for blind identification. */
class FirstTimeSetupCalibrator {
	enum class SetupState { IDLE, CAPTURING, SOLVING, SOLVED, ERROR }

	companion object {
		fun isPhysicalBodyImu(tr: Tracker): Boolean = IkDefaults.isPhysicalBodyImuBase(tr) && tr.status.sendData

		private fun discover(s: HumanSkeleton): Array<Tracker> {
			val sensors = CalibRoles.pool(s).filter { isPhysicalBodyImu(it) }.distinct()
			val mainChest = sensors.any { it.trackerPosition == TrackerPosition.CHEST }
			return sensors.filter {
				val p = it.trackerPosition
				p == null || (p == TrackerPosition.UPPER_CHEST && !mainChest) || Mount.BODY_PARTS.indexOf(p.name) in 0..8
			}.toTypedArray()
		}
	}

	var captureState = SetupState.IDLE
		private set

	@Volatile
	private var lastPolarity = CalibPolarityHandoff()

	val lastAppliedPolarityO24Idx: IntArray? get() = lastPolarity.o24Idx
	val lastAppliedPolarityQuarantinedMask: Int get() = lastPolarity.quarantinedMask
	val lastAppliedPolarityEvaluatedMask: Int get() = lastPolarity.evaluatedMask
	val lastAppliedPolarityRawSlotForCanonical: IntArray? get() = lastPolarity.rawSlotForCanonical
	val lastAppliedPolarityRolesSwapped: Boolean get() = lastPolarity.rolesSwappedToCanonical

	private var sensors = emptyArray<Tracker>()
	private var original = IntArray(0)
	private var frames: IkCaptureBuffer? = null
	private var pending: CalibResult? = null
	private var summary: SetupSummaryView? = null
	private var error: String? = null
	private var elapsed = 0.0
	private var headTurns = 0
	private var bends = 0
	private val blind get() = original.any { it < 0 }

	fun start(skeleton: HumanSkeleton) {
		cancel()
		sensors = discover(skeleton)
		val hip = sensors.any { it.trackerPosition == TrackerPosition.HIP }
		original = IntArray(sensors.size) { i ->
			when (val p = sensors[i].trackerPosition) {
				null -> -1
				TrackerPosition.UPPER_CHEST -> 2
				TrackerPosition.WAIST -> if (!hip && (sensors.size == 6 || sensors.none { it.trackerPosition == null })) 0 else 1
				else -> Mount.BODY_PARTS.indexOf(p.name)
			}
		}
		frames = IkCaptureBuffer(sensors.size.coerceIn(1, Mount.NUM_TRACKERS))
		captureState = SetupState.CAPTURING
	}

	fun cancel() {
		frames = null
		pending = null
		sensors = emptyArray()
		original = IntArray(0)
		summary = null
		error = null
		elapsed = 0.0
		headTurns = 0
		bends = 0
		captureState = SetupState.IDLE
	}

	fun onTrackingPausedOrHmdOutage() {
		frames?.gap()
	}

	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		val b = frames ?: return
		if (sensors.size == b.slots && b.read(skeleton, sensors, nowNs)) {
			elapsed = b.duration
			headTurns = b.turns
			bends = b.bends
		}
	}

	internal fun freeze(g: CalibGeometry, est: OnlineTrackerPositionEstimator): CalibBatch {
		val b = checkNotNull(frames)
		frames = null
		captureState = SetupState.SOLVING
		val k = original.size
		val reason = when {
			blind && (k == 8 || k > 9) -> "Found $k IMUs. Assign Foot / extra trackers first. Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
			blind && k != 6 && k != 7 && k != 9 -> "Blind Auto-ID requires 6, 7, or 9 connected physical body IMUs."
			!blind && intArrayOf(0, 2, 3, 4, 5, 6).any { it !in original } -> "Connect Hip/Waist, Chest, and all 4 leg trackers."
			b.count < 60 || elapsed < 2.3 -> "Not enough frames captured (${b.count}). Record standing, head turns and squats."
			else -> null
		}
		val seeds = original.copyOf()
		if (blind && reason == null) {
			val targets = if (k == 6) intArrayOf(0, 2, 3, 4, 5, 6) else IntArray(k) { it }
			for (i in seeds.indices) if (seeds[i] !in targets) seeds[i] = -1
			for (i in seeds.indices) if (seeds[i] < 0) seeds[i] = targets.first { it !in seeds }
		}
		return CalibBatch(b, g, Mount.extractOtpePriorContext(est, !blind), false, mapping = seeds, blind = blind, error = reason)
	}

	// Left/right resolution belongs to the joint pair that supplied the measurement.
	private fun sideKnown(result: CalibResult, role: Int): Boolean = when (role) {
		in 0..2 -> true
		in 3..6 -> result.proportions?.swapLrConfident == true
		else -> result.armSidesKnown
	}

	private fun mappings(predicted: List<Int>, result: CalibResult, applied: Boolean): List<UnassignedMappingView> = sensors.indices.filter { original[it] < 0 }.map { i ->
		val k = predicted[i]
		val tr = sensors[i]
		UnassignedMappingView(
			tr.id,
			tr.name,
			TrackerRoles.roleLabel(k),
			k,
			CalibRoles.position(k).name,
			TrackerRoles.roleToBoneTier(k).name,
			sideKnown(result, k),
			applied && tr.trackerPosition != null,
		)
	}

	internal fun finish(value: CalibResult) {
		val p = checkNotNull(value.proportions)
		val predicted = p.verifiedRoleSlots.orEmpty()
		if (!p.ok || predicted.size != original.size || predicted.any { it !in 0..8 } || predicted.distinct().size != predicted.size) {
			error = if (!p.ok) p.message else "Unable to identify every connected tracker"
			captureState = SetupState.ERROR
			return
		}
		val swaps = if (!blind) {
			p.swapCandidates
		} else {
			original.indices.mapNotNull { i ->
				val a = original[i]
				val b = predicted[i]
				if (a < 0 || a == b || (!sideKnown(value, b) && TrackerRoles.roleToBoneTier(a) == TrackerRoles.roleToBoneTier(b))) return@mapNotNull null
				SwapCandidate(a, b, "${TrackerRoles.roleLabel(a)} -> ${TrackerRoles.roleLabel(b)}", 1.0, "Detected role change")
			}
		}
		val mappings = mappings(predicted, value, false)
		val known = if (!blind) {
			p.swapLrConfident
		} else {
			sensors.indices.all { i ->
				original[i] == predicted[i] || sideKnown(value, predicted[i])
			}
		}
		val edges = OnlineTrackerPositionEstimator.ALL_EDGES.filter { it.child in predicted && it.parent in predicted && (it.index != 8 || 1 !in predicted) }
		val ready = edges.count { p.solvedStrapWarmStart?.containsKey(it.name) == true && value.mount.confident[it.parent] && value.mount.confident[it.child] }
		val message = if (!known && blind) "${p.message}. Take two steps or turn slightly to confirm left and right." else p.message
		summary = SetupSummaryView(
			true, message, p.eyeHeightCm, p.estimatedFullHeightCm, p.footSlideOldCm, p.footSlideNewCm,
			p.mountingAppliedCount, p.mountingTotalCount, p.mountingSummary, ready, edges.size,
			p.armsSolved, p.armSummary, p.floorMismatchDetected, p.estimatedFloorOffsetCm,
			mappings.size, mappings, swaps.isNotEmpty(), p.swapSnrLr, known,
			if (blind) known else TrackerRoles.defaultApplySwapsForCandidates(swaps, p.swapSnrLr, lrConfident = p.swapLrConfident), swaps, p.diffs,
		)
		pending = value
		captureState = SetupState.SOLVED
	}

	fun stopAndSolve(skeleton: HumanSkeleton, trackerPositionEstimator: OnlineTrackerPositionEstimator): FirstTimeSetupView {
		if (frames != null) finish(freeze(CalibGeometry(skeleton.humanPoseManager), trackerPositionEstimator).solve())
		return snapshot(skeleton)
	}

	/**
	 * A declined reassignment does not change the sensor on which the motion was measured.
	 * Address each fit to that sensor and discard edges whose endpoints no longer match.
	 */
	internal fun commit(skeleton: HumanSkeleton, est: OnlineTrackerPositionEstimator, applyMounting: Boolean, applySwaps: Boolean?): CalibCommit? {
		val result = pending ?: return null
		val p = checkNotNull(result.proportions)
		val view = checkNotNull(summary)
		val predicted = checkNotNull(p.verifiedRoleSlots)
		val swap = applySwaps ?: view.defaultApplySwaps
		val target = original.copyOf()
		val originalByRole = IntArray(Mount.MAX_SLOTS) { -1 }
		val finalByRole = IntArray(Mount.MAX_SLOTS) { -1 }
		val changes = LinkedHashMap<Tracker, TrackerPosition>()
		for (i in sensors.indices) {
			val k = predicted[i]
			if (original[i] >= 0 && swap && view.swapDetected) target[i] = k
		}
		for (i in sensors.indices) {
			val k = predicted[i]
			if (original[i] < 0 && (sideKnown(result, k) || swap) && k !in target) target[i] = k
			val role = target[i]
			if (role < 0) continue
			if (role != original[i]) {
				val prev = original.indexOf(role)
				changes[sensors[i]] = sensors.getOrNull(prev)?.trackerPosition ?: CalibRoles.position(role)
			}
			originalByRole[role] = original[i]
			finalByRole[k] = role
		}
		pending = null
		CalibRoles.assign(skeleton, changes)
		val m = result.mount
		val mounted = applyMounting &&
			m.valid &&
			Mount.applyOutcomeToSkeleton(m.copy(rawSlotForCanonical = finalByRole), skeleton, "PhysicsProportionsV2") > 0
		PhysicsProportionsCalibrator.applyLengths(skeleton, p, mounted)
		val allAtCanonical = predicted.all { finalByRole[it] == it }
		val polarity = CalibPolarityHandoff.fromOutcome(m, allAtCanonical, if (allAtCanonical) null else finalByRole)
		lastPolarity = polarity
		est.setNominalPriorsFromSkeleton(skeleton)
		if (mounted) {
			val warm = Mount.filterStrapWarmStartForUnswapped(m.solvedStrapWarmStart, finalByRole)
			val aligned = BooleanArray(Mount.MAX_SLOTS) { finalByRole[it] == it && m.confident[it] }
			Mount.mergeOtpeWarmStartFromOutcome(
				est,
				skeleton,
				m.copy(rawSlotForCanonical = originalByRole, confident = aligned),
				warm,
				rolesSwappedToCanonical = true,
				preserveColdWarmStart = true,
			)
		}
		summary = view.copy(
			swapDetected = false,
			swapCandidates = emptyList(),
			defaultApplySwaps = false,
			unassignedMappings = mappings(predicted, result, true),
			strapWarmStartReadyCount = if (mounted) est.nGreenEdges() else 0,
		)
		captureState = SetupState.IDLE
		sensors = emptyArray()
		original = IntArray(0)
		val commitArmCalMask = if (mounted) {
			(if ((m.armCalMask and 1) != 0 && finalByRole[7] == 7) 1 else 0) or
				(if ((m.armCalMask and 2) != 0 && finalByRole[8] == 8) 2 else 0)
		} else {
			0
		}
		return CalibCommit(
			mounted,
			changes.isNotEmpty(),
			m.solvedStrapGamma,
			polarity,
			armCalMask = commitArmCalMask,
			armGripRayAndDist = if (commitArmCalMask != 0) m.armGripRayAndDist else null,
		)
	}

	fun apply(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator,
		applyMounting: Boolean,
		applySwaps: Boolean?,
		onMountingApplied: () -> Unit,
		onNoMountingApplied: () -> Unit,
	) {
		val applied = commit(skeleton, trackerPositionEstimator, applyMounting, applySwaps) ?: return
		if (applied.mounted) onMountingApplied() else onNoMountingApplied()
	}

	fun snapshot(skeleton: HumanSkeleton): FirstTimeSetupView {
		val current = if (captureState == SetupState.IDLE) discover(skeleton) else sensors
		val unassigned = current.count { it.trackerPosition == null }
		val count = frames?.count ?: 0
		// readyToSolve only unlocks Stop after a minimum capture window; physical observability is checked on solve.
		val canStop = captureState == SetupState.CAPTURING && count >= 150 && elapsed >= 5.0
		return FirstTimeSetupView(
			captureState.name, current.size, current.size - unassigned, unassigned,
			elapsed, count, headTurns, bends, pending?.mount?.standLocked == true,
			canStop, error, summary,
		)
	}
}

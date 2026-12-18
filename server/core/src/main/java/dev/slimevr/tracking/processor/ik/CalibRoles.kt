package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.udp.UDPDevice

internal data class CalibPolarityHandoff(
	val o24Idx: IntArray? = null,
	val quarantinedMask: Int = 0,
	val evaluatedMask: Int = 0,
	val rawSlotForCanonical: IntArray? = null,
	val rolesSwappedToCanonical: Boolean = false,
) {
	companion object {
		fun fromOutcome(
			outcome: ContinuousMountingCalibrator.SolveOutcome,
			rolesSwapped: Boolean = outcome.rolesSwappedToCanonical,
			rawSlotForCanonical: IntArray? = outcome.rawSlotForCanonical,
		) = CalibPolarityHandoff(
			o24Idx = outcome.accelPolarityO24Idx.copyOf(),
			quarantinedMask = outcome.accelPolarityQuarantinedMask,
			evaluatedMask = outcome.accelPolarityEvaluatedMask,
			rawSlotForCanonical = rawSlotForCanonical?.copyOf(),
			rolesSwappedToCanonical = rolesSwapped,
		)
	}
}

internal data class CalibCommit(
	val mounted: Boolean,
	val reassigned: Boolean,
	val gamma: DoubleArray?,
	val polarity: CalibPolarityHandoff? = null,
	val armCalMask: Int = 0,
	val armGripRayAndDist: DoubleArray? = null,
)

/** Role changes are a complete permutation, never a sequence of guessed pair swaps. */
internal object CalibRoles {
	fun pool(s: HumanSkeleton): List<Tracker> = s.humanPoseManager.server?.allTrackers ?: s.highRateRecorder.fallbackTrackersOverride ?: TrackerSkeleton(s).allTrackers

	fun position(k: Int) = TrackerPosition.valueOf(ContinuousMountingCalibrator.BODY_PARTS[k])

	fun permute(s: HumanSkeleton, raw: IntArray): Boolean {
		val sensors = arrayOfNulls<Tracker>(ContinuousMountingCalibrator.MAX_SLOTS)
		ContinuousMountingCalibrator.fillSkeletonTrackers11(s, sensors)
		val changes = LinkedHashMap<Tracker, TrackerPosition>()
		for (k in raw.indices) {
			val source = raw[k]
			if (source < 0 || source == k) continue
			val tr = sensors.getOrNull(source) ?: return false
			val target = sensors.getOrNull(k) ?: return false
			if (tr in changes || !tr.status.sendData || !IkDefaults.isPhysicalBodyImuBase(tr)) return false
			changes[tr] = target.trackerPosition ?: return false
		}
		if (changes.isEmpty() || changes.keys.map { it.trackerPosition }.toSet() != changes.values.toSet()) return false
		assign(s, changes)
		return true
	}

	fun assign(s: HumanSkeleton, changes: Map<Tracker, TrackerPosition>) {
		if (changes.isEmpty()) return
		val all = pool(s)
		check(changes.values.toSet().size == changes.size)
		for (tr in all) {
			if (tr !in changes && tr.trackerPosition in changes.values) error("A requested role is already assigned")
		}
		for ((tr, position) in changes) tr.trackerPosition = position
		s.setTrackersFromList(all)
		val server = s.humanPoseManager.server ?: return
		for (tr in changes.keys) {
			server.humanPoseManager.trackerUpdated(tr)
			server.configManager.vrConfig.writeTrackerConfig(tr)
		}
		server.refreshTrackersDriftCompensationEnabled()
		server.configManager.saveConfig()
		server.updateSkeletonModel()
	}
}

/** Retained on the pose thread only. Compare physical sources, assignments and mounting frames. */
internal class CalibBindings(private val skeleton: HumanSkeleton) {
	val geometry = CalibGeometry(skeleton.humanPoseManager)
	private val head = skeleton.headTracker
	private val sensors = arrayOfNulls<Tracker>(ContinuousMountingCalibrator.MAX_SLOTS).also {
		ContinuousMountingCalibrator.fillSkeletonTrackers11(skeleton, it)
	}
	private val physical = CalibRoles.pool(skeleton).filter { IkDefaults.isPhysicalBodyImuBase(it) }
	private val positions = physical.map { it.trackerPosition }
	private val right = Array(physical.size) { i -> DoubleArray(4).also { physical[i].resetsHandler.copyRightMountRotD(it) } }
	private val connected = BooleanArray(physical.size) { physical[it].status.sendData }
	private val reset = BooleanArray(physical.size) { physical[it].needReset }
	private val polarity = IntArray(physical.size) { physical[it].accelPolarityOp }
	private val trusted = BooleanArray(physical.size) { physical[it].accelPolarityTrusted }
	private val confirmedQuarantine = BooleanArray(physical.size) { physical[it].accelPolarityConfirmedQuarantine }
	private val hwGen = LongArray(physical.size) { physical[it].accelPolarityHwGen }
	private val protoVer = IntArray(physical.size) { (physical[it].device as? UDPDevice)?.protocolVersion ?: -1 }
	private val scratch = DoubleArray(4)
	private val slots = arrayOfNulls<Tracker>(sensors.size)

	fun changedSlots(): Int {
		var mask = 0
		for (i in 0 until IkDefaults.NUM_IMUS) if (sensors[i] !== IkDefaults.sensor(skeleton, i)) mask = mask or (1 shl i)
		return mask
	}

	fun matches(committing: Boolean = false): Boolean {
		if (skeleton.headTracker !== head || !geometry.matches(skeleton.humanPoseManager)) return false
		ContinuousMountingCalibrator.fillSkeletonTrackers11(skeleton, slots)
		for (i in sensors.indices) if (sensors[i] !== slots[i]) return false
		val pool = skeleton.humanPoseManager.server?.allTrackers ?: skeleton.highRateRecorder.fallbackTrackersOverride
		for (i in physical.indices) {
			val tr = physical[i]
			if (committing && connected[i] && !tr.status.sendData) return false
			if (tr.trackerPosition != positions[i] ||
				tr.needReset != reset[i] ||
				tr.accelPolarityOp != polarity[i] ||
				tr.accelPolarityTrusted != trusted[i] ||
				tr.accelPolarityConfirmedQuarantine != confirmedQuarantine[i] ||
				tr.accelPolarityHwGen != hwGen[i] ||
				((tr.device as? UDPDevice)?.protocolVersion ?: -1) != protoVer[i]
			) {
				return false
			}
			if (pool != null && !pool.contains(tr)) return false
			tr.resetsHandler.copyRightMountRotD(scratch)
			if (!right[i].contentEquals(scratch)) return false
		}
		return true
	}
}

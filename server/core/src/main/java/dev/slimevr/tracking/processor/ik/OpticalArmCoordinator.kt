package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import java.util.concurrent.locks.StampedLock

/**
 * Single producer (pose thread), single consumer (existing background reference worker).
 * A replay without a live worker drains the same events inline in simulation order.
 * The pose thread never matches poses, solves a covariance system or waits for a drain.
 */
internal class OpticalArmCoordinator(
	private val skeleton: HumanSkeleton,
	private val bg: BackgroundReferenceEstimator,
	private val ahr: AutoHeadingRecovery,
	private val asynchronous: Boolean,
) : Runnable {
	private val input = OpticalArmFrame()
	private val fetched = OpticalArmFrame()
	private val times = LongArray(CAPACITY)
	private val epochs = LongArray(CAPACITY)
	private val breaks = BooleanArray(CAPACITY)
	private val positions = FloatArray(CAPACITY * 9)
	private val rotations = FloatArray(CAPACITY * 24)
	private val ages = FloatArray(CAPACITY * 6)
	private val sources = IntArray(CAPACITY * 6)
	private val masks = IntArray(CAPACITY)
	private val pauses = BooleanArray(CAPACITY)
	private val dimensions = DoubleArray(CAPACITY * 6)

	private class Event {
		var sequence = -1L
		var simTime = 0.0
		var left = 0.0
		var right = 0.0
		var publication = false
		val absolute = BackgroundReferenceEstimator.BackgroundReferenceResult()
	}

	private val events = Array(16) { Event() }
	private val pending = BackgroundReferenceEstimator.BackgroundReferenceResult()
	private var pendingPublication = false
	private var pendingLeft = 0.0
	private var pendingRight = 0.0
	private var simTime = 0.0
	private var publishedSeq = Long.MIN_VALUE
	private var publishedEpoch = Long.MIN_VALUE
	private var pendingEpoch = Long.MIN_VALUE
	private var firstNs = Long.MIN_VALUE
	private var currentNs = Long.MIN_VALUE
	private var nextPoll = 0.0
	private var scheduledRc = Int.MIN_VALUE
	private var interrupted = false
	private var eventWrite = 0L

	@Volatile private var eventRead = 0L

	@Volatile private var written = 0L

	@Volatile private var read = 0L
	private var previousEpoch = Long.MIN_VALUE
	private var previousReadNs = Long.MIN_VALUE
	private val pacer = if (asynchronous) CooperativePacer() else null
	private var observer: OpticalArmObservations? = null
	private var transport: OpticalArmTransport? = null

	private val completed = OpticalArmTargets()
	private val resultLock = StampedLock()
	private val readback = OpticalArmTargets()
	private val current = OpticalArmTargets()

	@Volatile private var version = 0L
	private var copiedVersion = 0L
	private var completedAt = Long.MIN_VALUE
	private var currentAt = Long.MIN_VALUE
	private val lastInvalid = LongArray(2) { Long.MIN_VALUE }
	private val lastIds = IntArray(6) { Int.MIN_VALUE }
	private var lastGeometryNs = Long.MIN_VALUE
	private var lastHandsNs = Long.MIN_VALUE
	private var cachedLeft: Tracker? = null
	private var cachedRight: Tracker? = null
	private var lastAssignedLeft: Tracker? = null
	private var lastAssignedRight: Tracker? = null
	private var cachedLeftRole: TrackerPosition? = null
	private var cachedRightRole: TrackerPosition? = null

	fun capture(nowNs: Long) {
		if (currentNs == nowNs) return
		if (currentNs != Long.MIN_VALUE) offerPrevious()
		if (firstNs == Long.MIN_VALUE) firstNs = nowNs
		currentNs = nowNs
		pendingEpoch = bg.armEpoch()
		val rc = bg.getCurrentRc()
		if (scheduledRc != rc) {
			scheduledRc = rc
			nextPoll = (nowNs - firstNs) * 1e-9 + 3.5
		}
		input.connected = 0
		input.paused = skeleton.getPauseTracking()
		val head = skeleton.headTracker
		val chest = skeleton.chestTracker?.takeIf { it.status.sendData } ?: skeleton.upperChestTracker ?: skeleton.chestTracker
		val assignedLeft = skeleton.leftHandTracker?.takeIf { it.hasPosition && it.status.sendData }
		val assignedRight = skeleton.rightHandTracker?.takeIf { it !== assignedLeft && it.hasPosition && it.status.sendData }
		// A controller may move to another hand or body role between periodic lookups.
		// Re-run the recorder's resolver immediately when the cached inputs change.
		if (lastHandsNs == Long.MIN_VALUE ||
			nowNs - lastHandsNs >= 1_000_000_000L ||
			assignedLeft !== lastAssignedLeft ||
			assignedRight !== lastAssignedRight ||
			cachedLeft?.trackerPosition != cachedLeftRole ||
			cachedRight?.trackerPosition != cachedRightRole ||
			cachedLeft?.status?.sendData == false ||
			cachedRight?.status?.sendData == false
		) {
			lastHandsNs = nowNs
			lastAssignedLeft = assignedLeft
			lastAssignedRight = assignedRight
			cachedLeft = assignedLeft ?: resolveFallbackController(true, assignedRight)
			cachedRight = assignedRight ?: resolveFallbackController(false, cachedLeft)
			cachedLeftRole = cachedLeft?.trackerPosition
			cachedRightRole = cachedRight?.trackerPosition
		}
		put(0, head)
		put(1, cachedLeft)
		put(2, cachedRight)
		put(3, chest)
		put(4, skeleton.leftUpperArmTracker)
		put(5, skeleton.rightUpperArmTracker)
		if (lastGeometryNs == Long.MIN_VALUE || nowNs - lastGeometryNs >= 200_000_000L) {
			val hpm = skeleton.humanPoseManager
			input.headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			input.neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			input.shoulderWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
			input.shoulderDistance = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
			input.upperArmLength = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
			input.lowerArmLength = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()
			lastGeometryNs = nowNs
		}
	}

	private fun resolveFallbackController(wantLeft: Boolean, exclude: Tracker?): Tracker? {
		val replayTrackers = skeleton.highRateRecorder.fallbackTrackersOverride
		return if (replayTrackers != null) {
			HighRateRecorder.resolveFallbackController(wantLeft, replayTrackers, exclude)
		} else {
			skeleton.humanPoseManager.server?.resolveFallbackControllerOnPoseThread(wantLeft, exclude)
		}
	}

	private fun put(slot: Int, tracker: Tracker?) {
		val id = tracker?.id ?: -1
		val connected = tracker != null && tracker.status.sendData
		if (lastIds[slot] != id || !connected || input.paused) {
			if (slot == 0 || slot == 3 || slot == 1 || slot == 4) lastInvalid[0] = currentNs
			if (slot == 0 || slot == 3 || slot == 2 || slot == 5) lastInvalid[1] = currentNs
		}
		lastIds[slot] = id
		input.sourceId[slot] = id
		if (connected) input.connected = input.connected or (1 shl slot)
		val last = tracker?.lastDataTickNs ?: 0L
		input.ageMs[slot] = if (last == 0L) -1f else ((currentNs - last) * 1e-6).toFloat()
		val off = slot * 4
		if (tracker != null) {
			tracker.writeRotationXyzw(input.rotation, off)
			if (slot < 3) tracker.writePositionXyz(input.position, slot * 3)
		} else {
			input.rotation[off] = 0f
			input.rotation[off + 1] = 0f
			input.rotation[off + 2] = 0f
			input.rotation[off + 3] = 1f
			if (slot < 3) input.position.fill(0f, slot * 3, slot * 3 + 3)
		}
	}

	fun fuse(result: BackgroundReferenceEstimator.BackgroundReferenceResult?, simNow: Double, dt: Double, rc: Int): Boolean {
		val epoch = bg.armEpoch()
		if (currentNs == Long.MIN_VALUE) return ahr.stepOpticalBackgroundHeadingFusion(result, simNow, dt, null, simNow, 0, epoch, rc)
		simTime = simNow
		if (result != null && result.valid && (result.solveSeq != publishedSeq || result.armSolveEpoch != publishedEpoch)) {
			copyAbsolute(result, pending)
			pendingPublication = true
			pendingLeft = ahr.getAppliedYawDeg(7)
			pendingRight = ahr.getAppliedYawDeg(8)
			publishedSeq = result.solveSeq
			publishedEpoch = result.armSolveEpoch
			if (!asynchronous) {
				// Replay delivers a delayed absolute result before this frame's slew.
				// Process only previously captured frames, as on the Python event loop.
				run()
				val obs = observer
				val track = transport
				if (obs != null && track != null && previousEpoch == epoch) {
					update(track, obs, currentNs, simTime, pendingLeft, pendingRight, pending)
					pendingPublication = false
				}
			}
		}
		if (version != copiedVersion) {
			val stamp = resultLock.tryOptimisticRead()
			if (stamp != 0L) {
				val sampledVersion = version
				readback.copyFrom(completed)
				val sampledAt = completedAt
				if (resultLock.validate(stamp)) {
					current.copyFrom(readback)
					currentAt = sampledAt
					copiedVersion = sampledVersion
				}
			}
		}
		var health = bg.armHealthMask()
		if (health >= 0) {
			if (lastInvalid[0] >= currentAt) health = health and 1.inv()
			if (lastInvalid[1] >= currentAt) health = health and 2.inv()
		}
		return ahr.stepOpticalBackgroundHeadingFusion(result, simNow, dt, current, (currentNs - firstNs) * 1e-9, health, epoch, rc)
	}

	private fun offerPrevious() {
		val seq = written
		val now = (currentNs - firstNs) * 1e-9
		val sync = pendingPublication || now >= nextPoll
		if (now >= nextPoll) nextPoll += (kotlin.math.floor((now - nextPoll) / 3.5) + 1.0) * 3.5
		if (seq - read >= CAPACITY || (sync && eventWrite - eventRead >= events.size)) {
			interrupted = true
			lastInvalid.fill(currentNs)
			pendingPublication = false
			return
		}
		val i = seq.toInt() and MASK
		times[i] = currentNs
		epochs[i] = pendingEpoch
		breaks[i] = interrupted
		interrupted = false
		input.position.copyInto(positions, i * 9)
		input.rotation.copyInto(rotations, i * 24)
		input.ageMs.copyInto(ages, i * 6)
		input.sourceId.copyInto(sources, i * 6)
		masks[i] = input.connected
		pauses[i] = input.paused
		val d = i * 6
		dimensions[d] = input.headShift
		dimensions[d + 1] = input.neckLength
		dimensions[d + 2] = input.shoulderWidth
		dimensions[d + 3] = input.shoulderDistance
		dimensions[d + 4] = input.upperArmLength
		dimensions[d + 5] = input.lowerArmLength
		if (sync) {
			val event = events[eventWrite.toInt() and 15]
			event.sequence = seq
			event.simTime = simTime
			event.left = if (pendingPublication) pendingLeft else ahr.getAppliedYawDeg(7)
			event.right = if (pendingPublication) pendingRight else ahr.getAppliedYawDeg(8)
			event.publication = pendingPublication
			if (pendingPublication) copyAbsolute(pending, event.absolute)
			eventWrite++
		}
		pendingPublication = false
		written = seq + 1
		if (sync) {
			if (asynchronous) bg.wakeOpticalWorker() else run()
		}
	}

	override fun run() {
		val limit = written
		if (read >= limit) return
		val epoch = bg.armEpoch()
		pacer?.beginPass(epoch)
		try {
			drain(limit)
		} finally {
			pacer?.endPass()
		}
	}

	private fun drain(limit: Long) {
		val obs = observer ?: OpticalArmObservations().also {
			val workerPacer = pacer
			if (workerPacer != null) {
				it.abortWork = { bg.opticalTask !== this || workerPacer.maybeYieldNow(bg.armEpoch()) }
			}
			observer = it
		}
		val track = transport ?: OpticalArmTransport().also {
			it.setPacing(obs.abortWork)
			transport = it
		}
		// Frames through a poll are immutable until the consumer advances read.
		while (read < limit) {
			val seq = read
			if (pacer != null && seq and 31L == 0L && (bg.opticalTask !== this || pacer.maybeYieldNow(bg.armEpoch()))) return
			val i = seq.toInt() and MASK
			val t = times[i]
			val epoch = epochs[i]
			if (previousEpoch != epoch || breaks[i]) {
				obs.reset(t)
				track.syncEpoch(epoch)
				previousEpoch = epoch
			}
			val event = events[eventRead.toInt() and 15]
			if (event.sequence == seq) {
				val result = if (event.publication) event.absolute else null
				update(track, obs, t, event.simTime, event.left, event.right, result)
				eventRead++
			}
			readFrame(i)
			obs.ingest(t, fetched)
			previousReadNs = t
			read = seq + 1
		}
	}

	private fun update(
		track: OpticalArmTransport,
		obs: OpticalArmObservations,
		t: Long,
		simNow: Double,
		left: Double,
		right: Double,
		result: BackgroundReferenceEstimator.BackgroundReferenceResult?,
	) {
		val now = (t - firstNs) * 1e-9
		track.beginSync(now)
		if (previousReadNs != Long.MIN_VALUE) obs.preparePoll(previousReadNs)
		for (side in 0..1) track.syncSources(side, obs.sideGeneration[side], obs.sideFloorS[side], obs.sideValid[side], obs.sideFresh[side])
		track.setApplied(left, right)
		if (previousReadNs != Long.MIN_VALUE) obs.poll(previousReadNs, track)
		track.update(now, simNow, result, if (result == null || result.armGuardHeldMask != 0) 0 else result.armCtrlActiveMask)
		val stamp = resultLock.writeLock()
		try {
			completed.copyFrom(track.targets)
			completedAt = t
			version++
		} finally {
			resultLock.unlockWrite(stamp)
		}
	}

	private fun readFrame(i: Int) {
		positions.copyInto(fetched.position, 0, i * 9, i * 9 + 9)
		rotations.copyInto(fetched.rotation, 0, i * 24, i * 24 + 24)
		val d = i * 6
		ages.copyInto(fetched.ageMs, 0, d, d + 6)
		sources.copyInto(fetched.sourceId, 0, d, d + 6)
		fetched.connected = masks[i]
		fetched.paused = pauses[i]
		fetched.headShift = dimensions[d]
		fetched.neckLength = dimensions[d + 1]
		fetched.shoulderWidth = dimensions[d + 2]
		fetched.shoulderDistance = dimensions[d + 3]
		fetched.upperArmLength = dimensions[d + 4]
		fetched.lowerArmLength = dimensions[d + 5]
	}

	private fun copyAbsolute(src: BackgroundReferenceEstimator.BackgroundReferenceResult, dst: BackgroundReferenceEstimator.BackgroundReferenceResult) {
		dst.valid = src.valid
		dst.solveSeq = src.solveSeq
		dst.armSolveEpoch = src.armSolveEpoch
		dst.tPubSec = src.tPubSec
		dst.armCtrlActiveMask = src.armCtrlActiveMask
		dst.armGuardHeldMask = src.armGuardHeldMask
		for (k in 2..8) {
			dst.obsState[k] = src.obsState[k]
			dst.psiBgDeg[k] = src.psiBgDeg[k]
			dst.sigmaBgDeg[k] = src.sigmaBgDeg[k]
		}
	}

	private companion object {
		const val CAPACITY = 4096
		const val MASK = CAPACITY - 1
	}
}

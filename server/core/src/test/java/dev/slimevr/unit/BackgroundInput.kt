package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3

/**
 * Headless packet source. Inputs already have the mounting and world transforms applied.
 * Only the receipt time is synthetic. Sensor selection and filtering run through the live bus.
 */
internal class BackgroundInput(
	waist: Boolean = true,
	left: Boolean = true,
	right: Boolean = true,
	exclude: Int = -1,
	offsets: Map<SkeletonConfigOffsets, Float> = emptyMap(),
) : AutoCloseable {
	companion object {
		private val stamp = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
		private val roles = arrayOf(
			TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM,
		)

		fun mark(tracker: Tracker, timeNs: Long) = stamp.setLong(tracker, timeNs)
	}

	private fun source(id: Int, role: TrackerPosition, optical: Boolean) = Tracker(
		device = null,
		id = id,
		name = "signal_$id",
		trackerPosition = role,
		hasRotation = true,
		hasPosition = optical,
		hasAcceleration = !optical,
		isComputed = optical,
		isHmd = role == TrackerPosition.HEAD,
		allowReset = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		setRotation(Quaternion.IDENTITY)
	}

	val head = source(0, TrackerPosition.HEAD, true)
	val imu = Array(9) { k ->
		if (k == exclude || (k == 1 && !waist) || (k == 7 && !left) || (k == 8 && !right)) null else source(k + 1, roles[k], false)
	}
	val hands = arrayOf(source(10, TrackerPosition.LEFT_HAND, true), source(11, TrackerPosition.RIGHT_HAND, true))
	val skeleton = HumanPoseManager(listOf(head) + imu.filterNotNull() + hands, offsets).skeleton
	val bus = skeleton.ikHeadingManager.frontEndBus
	var now = 0L
		private set

	private fun vec(p: DoubleArray, i: Int = 0) = Vector3(p[i].toFloat(), p[i + 1].toFloat(), p[i + 2].toFloat())
	private fun rotation(q: DoubleArray, i: Int) = Quaternion(q[i + 3].toFloat(), q[i].toFloat(), q[i + 1].toFloat(), q[i + 2].toFloat())

	private fun hand(side: Int, p: DoubleArray?) {
		val source = hands[side]
		source.status = if (p == null) TrackerStatus.DISCONNECTED else TrackerStatus.OK
		if (p == null) return
		source.position = vec(p)
		mark(source, now)
	}

	fun packet(
		ns: Long,
		orientation: DoubleArray,
		acceleration: DoubleArray,
		position: DoubleArray,
		headRotation: DoubleArray,
		left: DoubleArray? = null,
		right: DoubleArray? = null,
		fresh: BooleanArray? = null,
	) {
		now = ns
		head.position = vec(position)
		head.setRotation(rotation(headRotation, 0))
		mark(head, ns)
		for (k in imu.indices) {
			val tr = imu[k] ?: continue
			if (fresh != null && !fresh[k]) {
				mark(tr, 0L)
				continue
			}
			tr.setRotation(rotation(orientation, 4 * k))
			tr.setAcceleration(vec(acceleration, 3 * k))
			mark(tr, ns)
		}
		hand(0, left)
		hand(1, right)
	}

	fun send(
		bg: BackgroundReferenceEstimator,
		ns: Long,
		orientation: DoubleArray,
		acceleration: DoubleArray,
		position: DoubleArray,
		headRotation: DoubleArray,
		left: DoubleArray? = null,
		right: DoubleArray? = null,
		fresh: BooleanArray? = null,
	): Boolean {
		packet(ns, orientation, acceleration, position, headRotation, left, right, fresh)
		bus.updateFromSkeleton(skeleton, ns)
		return bg.ingestFromSkeleton(skeleton, ns, true, false)
	}

	override fun close() = skeleton.ikHeadingManager.shutdown()
}

/** 50 Hz rigid-chain walking control. Both forearms move independently of the torso. */
internal class BackgroundSequence(
	val input: BackgroundInput = BackgroundInput(),
	val bg: BackgroundReferenceEstimator = BackgroundReferenceEstimator(startBackgroundWorker = false),
) : AutoCloseable {
	val rig = LivePerArmControllerTrackingTest.PerArmSyntheticRig()
	var frame = 0
	val ns get() = 1_000_000_000L + frame * 20_000_000L

	fun push(arms: Int = 0, healthy: BooleanArray? = null): Boolean {
		val t = frame * 0.02
		rig.sample(t, arms and 1, (arms shr 1) and 1)
		val sent = input.send(
			bg, ns, rig.qImu, rig.aWorld, rig.pHmd, rig.qHmd,
			if (arms and 1 != 0) rig.pLeftHand else null,
			if (arms and 2 != 0) rig.pRightHand else null,
			healthy,
		)
		frame++
		return sent
	}

	fun feed(frames: Int, arms: Int = 0) {
		repeat(frames) { check(push(arms)) }
	}

	fun solve(): BackgroundReferenceEstimator.BackgroundReferenceResult {
		check(bg.solveWindowSyncForReplay(input.now, 0.0))
		return bg.getLatestResult().also {
			check(it.valid && it.rc == bg.currentRc && it.solveEpoch == bg.solveEpoch())
		}
	}

	override fun close() {
		bg.shutdown()
		input.close()
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.CalibRoles
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker

/** Synchronous synthetic packets use the fixture clock. No wall-clock dataTick() in accelerated tests. */
internal fun Iterable<Tracker>.stampPackets(nowNs: Long) {
	for (sensor in this) {
		if (sensor.status.sendData) BackgroundInput.mark(sensor, nowNs)
	}
}

internal fun IkHeadingManager.feedPackets(sources: Iterable<Tracker>, nowNs: Long) {
	sources.stampPackets(nowNs)
	preUpdatePose(nowNs)
}

internal fun HumanSkeleton.stampSyntheticPackets(now: Long) {
	CalibRoles.pool(this).stampPackets(now)
}

/** Reconstruct receipt time from recorded signed ages. Unknown or absent samples stay absent. */
internal fun SlimebinTestCache.SlimebinSlice.stampRecordedPose(s: HumanSkeleton, i: Int, now: Long) {
	fun mark(t: Tracker?, age: Float, bit: Int) {
		if (t == null) return
		val supported = flags[i] and (1 shl bit) != 0 && flags[i] and (1 shl 25) == 0 && age.isFinite() && age > -1f
		val time = if (supported) now - (age * 1e6).toLong() else 0L
		val previous = t.lastDataTickNs
		// Adjacent float ages of the same packet differ at the ns scale.
		BackgroundInput.mark(t, if (supported && kotlin.math.abs(time - previous) <= 16L) previous else time)
	}
	mark(s.headTracker, hmdAgeMs[i], 12)
	mark(s.leftHandTracker, leftAgeMs[i], 13)
	mark(s.rightHandTracker, rightAgeMs[i], 14)
	for (k in 0..8) mark(IkDefaults.sensor(s, k), ageMsFlat[i][k], 15 + k)
}

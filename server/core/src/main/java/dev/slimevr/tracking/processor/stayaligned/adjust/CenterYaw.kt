package dev.slimevr.tracking.processor.stayaligned.adjust

import dev.slimevr.math.Angle
import dev.slimevr.math.AngleAverage
import dev.slimevr.tracking.processor.stayaligned.StayAlignedDefaults.CENTER_ERROR_HEAD_WEIGHT
import dev.slimevr.tracking.processor.stayaligned.StayAlignedDefaults.CENTER_ERROR_LOWER_LEG_WEIGHT
import dev.slimevr.tracking.processor.stayaligned.StayAlignedDefaults.CENTER_ERROR_UPPER_BODY_WEIGHT
import dev.slimevr.tracking.processor.stayaligned.StayAlignedDefaults.CENTER_ERROR_UPPER_LEG_WEIGHT
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw.hasTrackerYaw
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw.trackerYaw
import dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton
import dev.slimevr.tracking.trackers.Tracker

object CenterYaw {

	@JvmOverloads
	fun ofSkeleton(
		trackers: TrackerSkeleton,
		extraYawRad: ((Tracker) -> Float)? = null,
	): Angle? {
		val head = trackers.head?.takeIf { it.status.sendData }
		val upperBody = trackers.upperBody
		val leftUpperLeg = trackers.leftUpperLeg?.takeIf { it.status.sendData }
		val rightUpperLeg = trackers.rightUpperLeg?.takeIf { it.status.sendData }
		val leftLowerLeg = trackers.leftLowerLeg?.takeIf { it.status.sendData }
		val rightLowerLeg = trackers.rightLowerLeg?.takeIf { it.status.sendData }

		if (
			// Head optional, because some mocap scenarios don't use one
			upperBody.isEmpty() ||
			leftUpperLeg == null ||
			rightUpperLeg == null ||
			leftLowerLeg == null ||
			rightLowerLeg == null
		) {
			return null
		}

		// Need a minimum set of live trackers, and the trackers need to be oriented in a
		// way where we can actually calculate their yaw.
		var liveUpperCount = 0
		for (i in 0 until upperBody.size) {
			val t = upperBody[i]
			if (!t.status.sendData) continue
			if (!hasTrackerYaw(t)) return null
			liveUpperCount++
		}
		if (liveUpperCount == 0) {
			return null
		}

		val hasCenterYaw =
			hasTrackerYaw(leftUpperLeg) &&
				hasTrackerYaw(rightUpperLeg) &&
				hasTrackerYaw(leftLowerLeg) &&
				hasTrackerYaw(rightLowerLeg)
		if (!hasCenterYaw) {
			return null
		}

		// Calculate average yaw of the body
		val averageYaw = AngleAverage()

		if (head != null && hasTrackerYaw(head)) {
			averageYaw.add(trackerYaw(head, extraYawRad), CENTER_ERROR_HEAD_WEIGHT)
		}

		for (i in 0 until upperBody.size) {
			val t = upperBody[i]
			if (t.status.sendData) {
				averageYaw.add(trackerYaw(t, extraYawRad), CENTER_ERROR_UPPER_BODY_WEIGHT)
			}
		}

		averageYaw.add(trackerYaw(leftUpperLeg, extraYawRad), CENTER_ERROR_UPPER_LEG_WEIGHT)
		averageYaw.add(trackerYaw(rightUpperLeg, extraYawRad), CENTER_ERROR_UPPER_LEG_WEIGHT)

		averageYaw.add(trackerYaw(leftLowerLeg, extraYawRad), CENTER_ERROR_LOWER_LEG_WEIGHT)
		averageYaw.add(trackerYaw(rightLowerLeg, extraYawRad), CENTER_ERROR_LOWER_LEG_WEIGHT)

		return averageYaw.toAngle()
	}
}

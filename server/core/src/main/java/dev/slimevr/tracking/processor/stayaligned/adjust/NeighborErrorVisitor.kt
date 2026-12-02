package dev.slimevr.tracking.processor.stayaligned.adjust

import dev.slimevr.math.AngleErrors
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw.extraYaw
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw.trackerYaw
import dev.slimevr.tracking.processor.stayaligned.poses.RelaxedPose
import dev.slimevr.tracking.processor.stayaligned.trackers.Side
import dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition

/**
 * Error between a tracker's yaw and its neighbors' yaws.
 */
class NeighborErrorVisitor @JvmOverloads constructor(
	val relaxedPose: RelaxedPose,
	val errors: AngleErrors,
	val extraYawRad: ((Tracker) -> Float)? = null,
) : TrackerSkeleton.TrackerVisitor {

	override fun visitHeadTracker(
		tracker: Tracker,
		belowUpperBody: Tracker?,
	) {
		if (belowUpperBody != null && belowUpperBody.status.sendData) {
			errors.add(trackerYaw(belowUpperBody, extraYawRad) - trackerYaw(tracker, extraYawRad))
		}
	}

	override fun visitUpperBodyTracker(
		tracker: Tracker,
		aboveHeadOrUpperBody: Tracker?,
		belowUpperBody: Tracker?,
	) {
		if (
			aboveHeadOrUpperBody != null &&
			aboveHeadOrUpperBody.status.sendData &&
			// Head often drags the upper body trackers off to the side, so ignore it
			aboveHeadOrUpperBody.trackerPosition != TrackerPosition.HEAD
		) {
			errors.add(trackerYaw(aboveHeadOrUpperBody, extraYawRad) - trackerYaw(tracker, extraYawRad))
		}

		if (belowUpperBody != null && belowUpperBody.status.sendData) {
			errors.add(trackerYaw(belowUpperBody, extraYawRad) - trackerYaw(tracker, extraYawRad))
		}
	}

	override fun visitUpperBodyTracker(
		tracker: Tracker,
		aboveHeadOrUpperBody: Tracker?,
		belowLeftUpperLeg: Tracker?,
		belowRightUpperLeg: Tracker?,
	) {
		if (
			aboveHeadOrUpperBody != null &&
			aboveHeadOrUpperBody.status.sendData &&
			// Head often drags the upper body trackers off to the side, so ignore it
			aboveHeadOrUpperBody.trackerPosition != TrackerPosition.HEAD
		) {
			errors.add(trackerYaw(aboveHeadOrUpperBody, extraYawRad) - trackerYaw(tracker, extraYawRad))
		}

		// Only consider upper leg trackers if both are available and live, so that the upper
		// body tracker can be balanced between both
		if (
			belowLeftUpperLeg != null &&
			belowLeftUpperLeg.status.sendData &&
			belowRightUpperLeg != null &&
			belowRightUpperLeg.status.sendData
		) {
			errors.add(
				trackerYaw(belowLeftUpperLeg, extraYawRad) -
					extraYaw(Side.LEFT, relaxedPose.upperLeg) -
					trackerYaw(tracker, extraYawRad),
			)
			errors.add(
				trackerYaw(belowRightUpperLeg, extraYawRad) -
					extraYaw(Side.RIGHT, relaxedPose.upperLeg) -
					trackerYaw(tracker, extraYawRad),
			)
		}
	}

	override fun visitArmTracker(
		side: Side,
		tracker: Tracker,
		aboveUpperBodyOrArm: Tracker?,
		belowHandOrArm: Tracker?,
	) {
		// No error because arms can go anywhere
	}

	override fun visitHandTracker(
		side: Side,
		tracker: Tracker,
		aboveArm: Tracker?,
		oppositeHand: Tracker?,
	) {
		// No error because hands can go anywhere
	}

	override fun visitUpperLegTracker(
		side: Side,
		tracker: Tracker,
		aboveUpperBody: Tracker?,
		belowLowerLeg: Tracker?,
		oppositeUpperLeg: Tracker?,
	) {
		if (aboveUpperBody != null && aboveUpperBody.status.sendData) {
			errors.add(
				trackerYaw(aboveUpperBody, extraYawRad) +
					extraYaw(side, relaxedPose.upperLeg) -
					trackerYaw(tracker, extraYawRad),
			)
		}

		if (belowLowerLeg != null && belowLowerLeg.status.sendData) {
			errors.add(
				trackerYaw(belowLowerLeg, extraYawRad) -
					extraYaw(side, relaxedPose.lowerLeg) +
					extraYaw(side, relaxedPose.upperLeg) -
					trackerYaw(tracker, extraYawRad),
			)
		}
	}

	override fun visitLowerLegTracker(
		side: Side,
		tracker: Tracker,
		aboveUpperLeg: Tracker?,
		belowFoot: Tracker?,
		oppositeLowerLeg: Tracker?,
	) {
		if (aboveUpperLeg != null && aboveUpperLeg.status.sendData) {
			errors.add(
				trackerYaw(aboveUpperLeg, extraYawRad) -
					extraYaw(side, relaxedPose.upperLeg) +
					extraYaw(side, relaxedPose.lowerLeg) -
					trackerYaw(tracker, extraYawRad),
			)
		}

		if (belowFoot != null && belowFoot.status.sendData) {
			errors.add(
				trackerYaw(belowFoot, extraYawRad) -
					extraYaw(side, relaxedPose.foot) +
					extraYaw(side, relaxedPose.lowerLeg) -
					trackerYaw(tracker, extraYawRad),
			)
		}
	}

	override fun visitFootTracker(
		side: Side,
		tracker: Tracker,
		aboveLowerLeg: Tracker?,
		oppositeFoot: Tracker?,
	) {
		if (aboveLowerLeg != null && aboveLowerLeg.status.sendData) {
			errors.add(
				trackerYaw(aboveLowerLeg, extraYawRad) -
					extraYaw(side, relaxedPose.lowerLeg) +
					extraYaw(side, relaxedPose.foot) -
					trackerYaw(tracker, extraYawRad),
			)
		}
	}
}

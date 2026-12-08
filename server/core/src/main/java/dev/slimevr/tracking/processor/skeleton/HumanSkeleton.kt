package dev.slimevr.tracking.processor.skeleton

import dev.slimevr.VRServer
import dev.slimevr.config.MountingMethods
import dev.slimevr.config.StayAlignedConfig
import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.BoneType
import dev.slimevr.tracking.processor.Constraint
import dev.slimevr.tracking.processor.Constraint.Companion.ConstraintType
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.config.SkeletonConfigValues
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.stayaligned.StayAligned
import dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerRole
import dev.slimevr.tracking.trackers.TrackerUtils
import dev.slimevr.tracking.trackers.TrackerUtils.getFirstAvailableTracker
import dev.slimevr.tracking.trackers.TrackerUtils.getTrackerForSkeleton
import dev.slimevr.tracking.trackers.udp.TrackerDataType
import dev.slimevr.util.ann.VRServerThread
import io.eiren.util.ann.ThreadSafe
import io.eiren.util.collections.FastList
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Quaternion.Companion.I
import io.github.axisangles.ktmath.Quaternion.Companion.IDENTITY
import io.github.axisangles.ktmath.Quaternion.Companion.fromTo
import io.github.axisangles.ktmath.Vector3
import io.github.axisangles.ktmath.Vector3.Companion.NEG_Y
import io.github.axisangles.ktmath.Vector3.Companion.NULL
import io.github.axisangles.ktmath.Vector3.Companion.POS_Y
import solarxr_protocol.datatypes.BodyPart
import java.lang.IllegalArgumentException
import kotlin.math.sqrt
import kotlin.properties.Delegates

class HumanSkeleton(
	val humanPoseManager: HumanPoseManager,
) {
	// Upper body bones
	val headBone = Bone(BoneType.HEAD, Constraint(ConstraintType.COMPLETE))
	val neckBone = Bone(BoneType.NECK, Constraint(ConstraintType.COMPLETE))
	val upperChestBone = Bone(BoneType.UPPER_CHEST, Constraint(ConstraintType.TWIST_SWING, 90f, 120f))
	val chestBone = Bone(BoneType.CHEST, Constraint(ConstraintType.TWIST_SWING, 60f, 120f))
	val waistBone = Bone(BoneType.WAIST, Constraint(ConstraintType.TWIST_SWING, 60f, 120f))
	val hipBone = Bone(BoneType.HIP, Constraint(ConstraintType.TWIST_SWING, 60f, 120f))

	// Lower body bones
	val leftHipBone = Bone(BoneType.LEFT_HIP, Constraint(ConstraintType.TWIST_SWING, 0f, 15f))
	val rightHipBone = Bone(BoneType.RIGHT_HIP, Constraint(ConstraintType.TWIST_SWING, 0f, 15f))
	val leftUpperLegBone = Bone(BoneType.LEFT_UPPER_LEG, Constraint(ConstraintType.TWIST_SWING, 120f, 180f))
	val rightUpperLegBone = Bone(BoneType.RIGHT_UPPER_LEG, Constraint(ConstraintType.TWIST_SWING, 120f, 180f))
	val leftLowerLegBone = Bone(BoneType.LEFT_LOWER_LEG, Constraint(ConstraintType.LOOSE_HINGE, 180f, 0f, 50f))
	val rightLowerLegBone = Bone(BoneType.RIGHT_LOWER_LEG, Constraint(ConstraintType.LOOSE_HINGE, 180f, 0f, 50f))
	val leftFootBone = Bone(BoneType.LEFT_FOOT, Constraint(ConstraintType.TWIST_SWING, 60f, 60f))
	val rightFootBone = Bone(BoneType.RIGHT_FOOT, Constraint(ConstraintType.TWIST_SWING, 60f, 60f))

	// Arm bones
	val leftUpperShoulderBone = Bone(BoneType.LEFT_UPPER_SHOULDER, Constraint(ConstraintType.COMPLETE))
	val rightUpperShoulderBone = Bone(BoneType.RIGHT_UPPER_SHOULDER, Constraint(ConstraintType.COMPLETE))
	val leftShoulderBone = Bone(BoneType.LEFT_SHOULDER, Constraint(ConstraintType.TWIST_SWING, 0f, 30f))
	val rightShoulderBone = Bone(BoneType.RIGHT_SHOULDER, Constraint(ConstraintType.TWIST_SWING, 0f, 30f))
	val leftUpperArmBone = Bone(BoneType.LEFT_UPPER_ARM, Constraint(ConstraintType.TWIST_SWING, 120f, 180f))
	val rightUpperArmBone = Bone(BoneType.RIGHT_UPPER_ARM, Constraint(ConstraintType.TWIST_SWING, 120f, 180f))
	val leftLowerArmBone = Bone(BoneType.LEFT_LOWER_ARM, Constraint(ConstraintType.LOOSE_HINGE, 0f, -180f, 40f))
	val rightLowerArmBone = Bone(BoneType.RIGHT_LOWER_ARM, Constraint(ConstraintType.LOOSE_HINGE, 0f, -180f, 40f))
	val leftHandBone = Bone(BoneType.LEFT_HAND, Constraint(ConstraintType.TWIST_SWING, 120f, 120f))
	val rightHandBone = Bone(BoneType.RIGHT_HAND, Constraint(ConstraintType.TWIST_SWING, 120f, 120f))

	// Finger bones
	val leftThumbMetacarpalBone = Bone(BoneType.LEFT_THUMB_METACARPAL, Constraint(ConstraintType.COMPLETE))
	val leftThumbProximalBone = Bone(BoneType.LEFT_THUMB_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val leftThumbDistalBone = Bone(BoneType.LEFT_THUMB_DISTAL, Constraint(ConstraintType.COMPLETE))
	val leftIndexProximalBone = Bone(BoneType.LEFT_INDEX_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val leftIndexIntermediateBone = Bone(BoneType.LEFT_INDEX_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val leftIndexDistalBone = Bone(BoneType.LEFT_INDEX_DISTAL, Constraint(ConstraintType.COMPLETE))
	val leftMiddleProximalBone = Bone(BoneType.LEFT_MIDDLE_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val leftMiddleIntermediateBone = Bone(BoneType.LEFT_MIDDLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val leftMiddleDistalBone = Bone(BoneType.LEFT_MIDDLE_DISTAL, Constraint(ConstraintType.COMPLETE))
	val leftRingProximalBone = Bone(BoneType.LEFT_RING_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val leftRingIntermediateBone = Bone(BoneType.LEFT_RING_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val leftRingDistalBone = Bone(BoneType.LEFT_RING_DISTAL, Constraint(ConstraintType.COMPLETE))
	val leftLittleProximalBone = Bone(BoneType.LEFT_LITTLE_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val leftLittleIntermediateBone = Bone(BoneType.LEFT_LITTLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val leftLittleDistalBone = Bone(BoneType.LEFT_LITTLE_DISTAL, Constraint(ConstraintType.COMPLETE))
	val rightThumbMetacarpalBone = Bone(BoneType.RIGHT_THUMB_METACARPAL, Constraint(ConstraintType.COMPLETE))
	val rightThumbProximalBone = Bone(BoneType.RIGHT_THUMB_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val rightThumbDistalBone = Bone(BoneType.RIGHT_THUMB_DISTAL, Constraint(ConstraintType.COMPLETE))
	val rightIndexProximalBone = Bone(BoneType.RIGHT_INDEX_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val rightIndexIntermediateBone = Bone(BoneType.RIGHT_INDEX_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val rightIndexDistalBone = Bone(BoneType.RIGHT_INDEX_DISTAL, Constraint(ConstraintType.COMPLETE))
	val rightMiddleProximalBone = Bone(BoneType.RIGHT_MIDDLE_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val rightMiddleIntermediateBone = Bone(BoneType.RIGHT_MIDDLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val rightMiddleDistalBone = Bone(BoneType.RIGHT_MIDDLE_DISTAL, Constraint(ConstraintType.COMPLETE))
	val rightRingProximalBone = Bone(BoneType.RIGHT_RING_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val rightRingIntermediateBone = Bone(BoneType.RIGHT_RING_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val rightRingDistalBone = Bone(BoneType.RIGHT_RING_DISTAL, Constraint(ConstraintType.COMPLETE))
	val rightLittleProximalBone = Bone(BoneType.RIGHT_LITTLE_PROXIMAL, Constraint(ConstraintType.COMPLETE))
	val rightLittleIntermediateBone = Bone(BoneType.RIGHT_LITTLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE))
	val rightLittleDistalBone = Bone(BoneType.RIGHT_LITTLE_DISTAL, Constraint(ConstraintType.COMPLETE))

	// Tracker bones
	val headTrackerBone = Bone(BoneType.HEAD_TRACKER, Constraint(ConstraintType.COMPLETE))
	val chestTrackerBone = Bone(BoneType.CHEST_TRACKER, Constraint(ConstraintType.COMPLETE))
	val hipTrackerBone = Bone(BoneType.HIP_TRACKER, Constraint(ConstraintType.COMPLETE))
	val leftKneeTrackerBone = Bone(BoneType.LEFT_KNEE_TRACKER, Constraint(ConstraintType.COMPLETE))
	val rightKneeTrackerBone = Bone(BoneType.RIGHT_KNEE_TRACKER, Constraint(ConstraintType.COMPLETE))
	val leftFootTrackerBone = Bone(BoneType.LEFT_FOOT_TRACKER, Constraint(ConstraintType.COMPLETE))
	val rightFootTrackerBone = Bone(BoneType.RIGHT_FOOT_TRACKER, Constraint(ConstraintType.COMPLETE))
	val leftElbowTrackerBone = Bone(BoneType.LEFT_ELBOW_TRACKER, Constraint(ConstraintType.COMPLETE))
	val rightElbowTrackerBone = Bone(BoneType.RIGHT_ELBOW_TRACKER, Constraint(ConstraintType.COMPLETE))
	val leftHandTrackerBone = Bone(BoneType.LEFT_HAND_TRACKER, Constraint(ConstraintType.COMPLETE))
	val rightHandTrackerBone = Bone(BoneType.RIGHT_HAND_TRACKER, Constraint(ConstraintType.COMPLETE))

	// Buffers
	var hasSpineTracker = false
	var hasKneeTrackers = false
	var hasLeftArmTracker = false
	var hasRightArmTracker = false
	var hasLeftFingerTracker = false
	var hasRightFingerTracker = false

	// Input trackers
	var headTracker: Tracker? by Delegates.observable(null) { _, old, new ->
		if (old == new) return@observable

		humanPoseManager.checkTrackersRequiringReset()
	}
	var neckTracker: Tracker? = null
	var upperChestTracker: Tracker? = null
	var chestTracker: Tracker? = null
	var waistTracker: Tracker? = null
	var hipTracker: Tracker? = null
	var leftUpperLegTracker: Tracker? = null
	var leftLowerLegTracker: Tracker? = null
	var leftFootTracker: Tracker? = null
	var rightUpperLegTracker: Tracker? = null
	var rightLowerLegTracker: Tracker? = null
	var rightFootTracker: Tracker? = null
	var leftLowerArmTracker: Tracker? = null
	var rightLowerArmTracker: Tracker? = null
	var leftUpperArmTracker: Tracker? = null
	var rightUpperArmTracker: Tracker? = null
	var leftHandTracker: Tracker? = null
	var rightHandTracker: Tracker? = null
	var leftShoulderTracker: Tracker? = null
	var rightShoulderTracker: Tracker? = null
	var leftThumbMetacarpalTracker: Tracker? = null
	var leftThumbProximalTracker: Tracker? = null
	var leftThumbDistalTracker: Tracker? = null
	var leftIndexProximalTracker: Tracker? = null
	var leftIndexIntermediateTracker: Tracker? = null
	var leftIndexDistalTracker: Tracker? = null
	var leftMiddleProximalTracker: Tracker? = null
	var leftMiddleIntermediateTracker: Tracker? = null
	var leftMiddleDistalTracker: Tracker? = null
	var leftRingProximalTracker: Tracker? = null
	var leftRingIntermediateTracker: Tracker? = null
	var leftRingDistalTracker: Tracker? = null
	var leftLittleProximalTracker: Tracker? = null
	var leftLittleIntermediateTracker: Tracker? = null
	var leftLittleDistalTracker: Tracker? = null
	var rightThumbMetacarpalTracker: Tracker? = null
	var rightThumbProximalTracker: Tracker? = null
	var rightThumbDistalTracker: Tracker? = null
	var rightIndexProximalTracker: Tracker? = null
	var rightIndexIntermediateTracker: Tracker? = null
	var rightIndexDistalTracker: Tracker? = null
	var rightMiddleProximalTracker: Tracker? = null
	var rightMiddleIntermediateTracker: Tracker? = null
	var rightMiddleDistalTracker: Tracker? = null
	var rightRingProximalTracker: Tracker? = null
	var rightRingIntermediateTracker: Tracker? = null
	var rightRingDistalTracker: Tracker? = null
	var rightLittleProximalTracker: Tracker? = null
	var rightLittleIntermediateTracker: Tracker? = null
	var rightLittleDistalTracker: Tracker? = null

	// Output trackers
	var computedHeadTracker: Tracker? = null
	var computedChestTracker: Tracker? = null
	var computedHipTracker: Tracker? = null
	var computedLeftKneeTracker: Tracker? = null
	var computedLeftFootTracker: Tracker? = null
	var computedRightKneeTracker: Tracker? = null
	var computedRightFootTracker: Tracker? = null
	var computedLeftElbowTracker: Tracker? = null
	var computedRightElbowTracker: Tracker? = null
	var computedLeftHandTracker: Tracker? = null
	var computedRightHandTracker: Tracker? = null

	// Toggles
	private var extendedSpineModel = false
	private var extendedPelvisModel = false
	private var extendedKneeModel = false
	private var forceArmsFromHMD = true
	private var enforceConstraints = true
	private var correctConstraints = true

	// Ratios
	private var waistFromChestHipAveraging = 0f
	private var waistFromChestLegsAveraging = 0f
	private var hipFromChestLegsAveraging = 0f
	private var hipFromWaistLegsAveraging = 0f
	private var hipLegsAveraging = 0f
	private var kneeTrackerAnkleAveraging = 0f
	private var kneeAnkleAveraging = 0f

	// Others
	private var pauseTracking = false // Pauses skeleton tracking if true, resumes skeleton tracking if false

	// Modules
	var legTweaks = LegTweaks(this)
	val highRateRecorder = HighRateRecorder(this)
	val ikHeadingManager = IkHeadingManager(this)
	val analyticalSpine: AnalyticalSmoothSpine
		get() = ikHeadingManager.analyticalSpine
	var tapDetectionManager: TapDetectionManager? = null
	var localizer = Localizer(this)
	var ikSolver = IKSolver(headBone)
	var userHeightCalibration: UserHeightCalibration? = null

	// Zero-allocation scratch buffers for post-AutoHeading extended-model recomputation
	private val extOmW7 = FloatArray(OnlineMountingEstimator.NUM_SLOTS) { 1f }
	private val extOmY7 = FloatArray(OnlineMountingEstimator.NUM_SLOTS)
	private val extHdQ4 = FloatArray(4)

	// Zero-allocation snapshot of pre-Pass-1 unconstrained HMD-mode arm local rotations
	// (8 constrained bones x 4 floats: L/R shoulder, upperArm, lowerArm, hand).
	// Restored right before Pass-2 constraints when AnalyticalSmoothSpine moves upperChestBone
	// so arm bones are clamped once against the final post-spine shoulder frame rather than
	// asymmetrically double-clamped across Pass 1 and Pass 2.
	private val preConstraintArmLocalRots = FloatArray(8 * 4)
	private var preConstraintArmSavedMask: Int = 0

	// Zero-allocation snapshot of pre-Pass-1 unconstrained spine (3) + lower-body (9)
	// constrained bone local rotations (12 bones x 4 floats):
	//   0: upperChest, 1: chest, 2: waist,
	//   3: hip, 4: leftHip, 5: rightHip,
	//   6: leftUpperLeg, 7: rightUpperLeg,
	//   8: leftLowerLeg, 9: rightLowerLeg,
	//   10: leftFoot, 11: rightFoot.
	private val preConstraintSpineLowerLocalRots = FloatArray(12 * 4)
	private var preConstraintSpineLowerSaved: Boolean = false

	// Stay Aligned
	var trackerSkeleton = TrackerSkeleton(this)
	var stayAlignedConfig = StayAlignedConfig()

	// Pre-allocated zero-alloc StayAligned callbacks for per-slot SHARK ownership (0 B/tick)
	private val sharkStayAlignedSkip: (Tracker) -> Boolean = { t -> ikHeadingManager.isTrackerControlledByShark(t) }
	private val sharkStayAlignedExtraYawRad: (Tracker) -> Float = { t -> ikHeadingManager.getDownstreamYawRadForTracker(t) }

	// Cached controller-mode arm assembly flags so live status.sendData transitions reassemble cleanly
	private var assembledLeftArmFromController: Boolean = false
	private var assembledRightArmFromController: Boolean = false

	// Constructors
	init {
		assembleSkeleton()
		setComputedTrackers(humanPoseManager.computedTrackers)
	}

	constructor(
		humanPoseManager: HumanPoseManager,
		server: VRServer,
	) : this(humanPoseManager) {
		setTrackersFromList(server.allTrackers)
		tapDetectionManager = TapDetectionManager(
			server,
			this,
			humanPoseManager,
		)
		userHeightCalibration = UserHeightCalibration(server, humanPoseManager)
		legTweaks.setConfig(server.configManager.vrConfig.legTweaks)
		localizer.setEnabled(humanPoseManager.getToggle(SkeletonConfigToggles.SELF_LOCALIZATION))
		stayAlignedConfig = server.configManager.vrConfig.stayAlignedConfig
	}

	constructor(
		humanPoseManager: HumanPoseManager,
		trackers: List<Tracker>?,
	) : this(humanPoseManager) {
		var trackersList = trackers
		if (trackersList == null) {
			trackersList = FastList(0)
		}
		setTrackersFromList(trackersList)
	}

	/**
	 * Assembles the whole skeleton
	 */
	@ThreadSafe
	fun assembleSkeleton() {
		// Assemble upper skeleton (head to hip)
		headBone.attachChild(neckBone)
		neckBone.attachChild(upperChestBone)
		upperChestBone.attachChild(chestBone)
		chestBone.attachChild(waistBone)
		waistBone.attachChild(hipBone)

		// Assemble lower skeleton (hip to feet)
		hipBone.attachChild(leftHipBone)
		hipBone.attachChild(rightHipBone)
		leftHipBone.attachChild(leftUpperLegBone)
		rightHipBone.attachChild(rightUpperLegBone)
		leftUpperLegBone.attachChild(leftLowerLegBone)
		rightUpperLegBone.attachChild(rightLowerLegBone)
		leftLowerLegBone.attachChild(leftFootBone)
		rightLowerLegBone.attachChild(rightFootBone)

		// Attach tracker bones for tracker offsets
		neckBone.attachChild(headTrackerBone)
		upperChestBone.attachChild(chestTrackerBone)
		hipBone.attachChild(hipTrackerBone)
		leftUpperLegBone.attachChild(leftKneeTrackerBone)
		rightUpperLegBone.attachChild(rightKneeTrackerBone)
		leftFootBone.attachChild(leftFootTrackerBone)
		rightFootBone.attachChild(rightFootTrackerBone)

		// Attach arms
		assembleSkeletonArms(false)
	}

	/**
	 * Dynamically assembles the arms of the skeleton
	 *
	 * @param reset disassemble before reassembling
	 */
	@ThreadSafe
	fun assembleSkeletonArms(reset: Boolean) {
		if (reset) {
			for (bone in allArmBones) {
				bone.detachWithChildren()
			}
		}

		// Shoulders
		neckBone.attachChild(leftUpperShoulderBone)
		neckBone.attachChild(rightUpperShoulderBone)
		leftUpperShoulderBone.attachChild(leftShoulderBone)
		rightUpperShoulderBone.attachChild(rightShoulderBone)

		// Upper arm
		leftShoulderBone.attachChild(leftUpperArmBone)
		rightShoulderBone.attachChild(rightUpperArmBone)

		// Lower arm and hand
		val leftFromController = isTrackingLeftArmFromController
		val rightFromController = isTrackingRightArmFromController
		assembledLeftArmFromController = leftFromController
		assembledRightArmFromController = rightFromController
		if (leftFromController) {
			leftHandTrackerBone.attachChild(leftHandBone)
			leftHandBone.attachChild(leftLowerArmBone)
			leftLowerArmBone.attachChild(leftElbowTrackerBone)
		} else {
			leftUpperArmBone.attachChild(leftLowerArmBone)
			leftUpperArmBone.attachChild(leftElbowTrackerBone)
			leftLowerArmBone.attachChild(leftHandBone)
			leftHandBone.attachChild(leftHandTrackerBone)
		}
		if (rightFromController) {
			rightHandTrackerBone.attachChild(rightHandBone)
			rightHandBone.attachChild(rightLowerArmBone)
			rightLowerArmBone.attachChild(rightElbowTrackerBone)
		} else {
			rightUpperArmBone.attachChild(rightLowerArmBone)
			rightUpperArmBone.attachChild(rightElbowTrackerBone)
			rightLowerArmBone.attachChild(rightHandBone)
			rightHandBone.attachChild(rightHandTrackerBone)
		}

		// Fingers
		leftHandBone.attachChild(leftThumbMetacarpalBone)
		leftThumbMetacarpalBone.attachChild(leftThumbProximalBone)
		leftThumbProximalBone.attachChild(leftThumbDistalBone)
		leftHandBone.attachChild(leftIndexProximalBone)
		leftIndexProximalBone.attachChild(leftIndexIntermediateBone)
		leftIndexIntermediateBone.attachChild(leftIndexDistalBone)
		leftHandBone.attachChild(leftMiddleProximalBone)
		leftMiddleProximalBone.attachChild(leftMiddleIntermediateBone)
		leftMiddleIntermediateBone.attachChild(leftMiddleDistalBone)
		leftHandBone.attachChild(leftRingProximalBone)
		leftRingProximalBone.attachChild(leftRingIntermediateBone)
		leftRingIntermediateBone.attachChild(leftRingDistalBone)
		leftHandBone.attachChild(leftLittleProximalBone)
		leftLittleProximalBone.attachChild(leftLittleIntermediateBone)
		leftLittleIntermediateBone.attachChild(leftLittleDistalBone)
		rightHandBone.attachChild(rightThumbMetacarpalBone)
		rightThumbMetacarpalBone.attachChild(rightThumbProximalBone)
		rightThumbProximalBone.attachChild(rightThumbDistalBone)
		rightHandBone.attachChild(rightIndexProximalBone)
		rightIndexProximalBone.attachChild(rightIndexIntermediateBone)
		rightIndexIntermediateBone.attachChild(rightIndexDistalBone)
		rightHandBone.attachChild(rightMiddleProximalBone)
		rightMiddleProximalBone.attachChild(rightMiddleIntermediateBone)
		rightMiddleIntermediateBone.attachChild(rightMiddleDistalBone)
		rightHandBone.attachChild(rightRingProximalBone)
		rightRingProximalBone.attachChild(rightRingIntermediateBone)
		rightRingIntermediateBone.attachChild(rightRingDistalBone)
		rightHandBone.attachChild(rightLittleProximalBone)
		rightLittleProximalBone.attachChild(rightLittleIntermediateBone)
		rightLittleIntermediateBone.attachChild(rightLittleDistalBone)
	}

	/**
	 * Set input trackers from a list
	 */
	fun setTrackersFromList(trackers: List<Tracker>) {
		// Head
		headTracker = getTrackerForSkeleton(trackers, TrackerPosition.HEAD)
		neckTracker = getTrackerForSkeleton(trackers, TrackerPosition.NECK)

		// Spine
		upperChestTracker = getTrackerForSkeleton(trackers, TrackerPosition.UPPER_CHEST)
		chestTracker = getTrackerForSkeleton(trackers, TrackerPosition.CHEST)
		waistTracker = getTrackerForSkeleton(trackers, TrackerPosition.WAIST)
		hipTracker = getTrackerForSkeleton(trackers, TrackerPosition.HIP)

		// Legs
		leftUpperLegTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_UPPER_LEG)
		leftLowerLegTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_LOWER_LEG)
		leftFootTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_FOOT)
		rightUpperLegTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_UPPER_LEG)
		rightLowerLegTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_LOWER_LEG)
		rightFootTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_FOOT)

		// Arms
		leftLowerArmTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_LOWER_ARM)
		rightLowerArmTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_LOWER_ARM)
		leftUpperArmTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_UPPER_ARM)
		rightUpperArmTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_UPPER_ARM)
		leftHandTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_HAND)
		rightHandTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_HAND)
		leftShoulderTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_SHOULDER)
		rightShoulderTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_SHOULDER)

		// Fingers
		leftThumbMetacarpalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_THUMB_METACARPAL)
		leftThumbProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_THUMB_PROXIMAL)
		leftThumbDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_THUMB_DISTAL)
		leftIndexProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_INDEX_PROXIMAL)
		leftIndexIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_INDEX_INTERMEDIATE)
		leftIndexDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_INDEX_DISTAL)
		leftMiddleProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_MIDDLE_PROXIMAL)
		leftMiddleIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_MIDDLE_INTERMEDIATE)
		leftMiddleDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_MIDDLE_DISTAL)
		leftRingProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_RING_PROXIMAL)
		leftRingIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_RING_INTERMEDIATE)
		leftRingDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_RING_DISTAL)
		leftLittleProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_LITTLE_PROXIMAL)
		leftLittleIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_LITTLE_INTERMEDIATE)
		leftLittleDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.LEFT_LITTLE_DISTAL)
		rightThumbMetacarpalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_THUMB_METACARPAL)
		rightThumbProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_THUMB_PROXIMAL)
		rightThumbDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_THUMB_DISTAL)
		rightIndexProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_INDEX_PROXIMAL)
		rightIndexIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_INDEX_INTERMEDIATE)
		rightIndexDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_INDEX_DISTAL)
		rightMiddleProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_MIDDLE_PROXIMAL)
		rightMiddleIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_MIDDLE_INTERMEDIATE)
		rightMiddleDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_MIDDLE_DISTAL)
		rightRingProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_RING_PROXIMAL)
		rightRingIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_RING_INTERMEDIATE)
		rightRingDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_RING_DISTAL)
		rightLittleProximalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_LITTLE_PROXIMAL)
		rightLittleIntermediateTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_LITTLE_INTERMEDIATE)
		rightLittleDistalTracker = getTrackerForSkeleton(trackers, TrackerPosition.RIGHT_LITTLE_DISTAL)

		// Check for specific conditions and cache them
		hasSpineTracker = upperChestTracker != null || chestTracker != null || waistTracker != null || hipTracker != null
		hasKneeTrackers = leftUpperLegTracker != null && rightUpperLegTracker != null
		hasLeftArmTracker = leftLowerArmTracker != null || leftUpperArmTracker != null
		hasRightArmTracker = rightLowerArmTracker != null || rightUpperArmTracker != null
		hasLeftFingerTracker = leftThumbMetacarpalTracker != null ||
			leftThumbProximalTracker != null ||
			leftThumbDistalTracker != null ||
			leftIndexProximalTracker != null ||
			leftIndexIntermediateTracker != null ||
			leftIndexDistalTracker != null ||
			leftMiddleProximalTracker != null ||
			leftMiddleIntermediateTracker != null ||
			leftMiddleDistalTracker != null ||
			leftRingProximalTracker != null ||
			leftRingIntermediateTracker != null ||
			leftRingDistalTracker != null ||
			leftLittleProximalTracker != null ||
			leftLittleIntermediateTracker != null ||
			leftLittleDistalTracker != null
		hasRightFingerTracker = rightThumbMetacarpalTracker != null ||
			rightThumbProximalTracker != null ||
			rightThumbDistalTracker != null ||
			rightIndexProximalTracker != null ||
			rightIndexIntermediateTracker != null ||
			rightIndexDistalTracker != null ||
			rightMiddleProximalTracker != null ||
			rightMiddleIntermediateTracker != null ||
			rightMiddleDistalTracker != null ||
			rightRingProximalTracker != null ||
			rightRingIntermediateTracker != null ||
			rightRingDistalTracker != null ||
			rightLittleProximalTracker != null ||
			rightLittleIntermediateTracker != null ||
			rightLittleDistalTracker != null

		// Rebuilds the arm skeleton nodes attachments
		assembleSkeletonArms(true)

		// Refresh all skeleton node offsets based on new trackers
		humanPoseManager.updateNodeOffsetsInSkeleton()

		// Update tap detection's trackers
		tapDetectionManager?.refresh()

		userHeightCalibration?.checkTrackers()

		// Rebuild Ik Solver
		ikSolver.buildChains(trackers)

		// Update bones tracker field
		refreshBoneTracker()

		// Update tracker skeleton
		trackerSkeleton = TrackerSkeleton(this)
	}

	/**
	 * Set computed trackers from list
	 */
	private fun setComputedTrackers(trackers: List<Tracker>) {
		for (t in trackers) {
			setComputedTracker(t)
		}
	}

	/**
	 * Set computed tracker
	 */
	private fun setComputedTracker(tracker: Tracker) {
		when (tracker.trackerPosition) {
			TrackerPosition.HEAD -> computedHeadTracker = tracker
			TrackerPosition.UPPER_CHEST -> computedChestTracker = tracker
			TrackerPosition.HIP -> computedHipTracker = tracker
			TrackerPosition.LEFT_UPPER_LEG -> computedLeftKneeTracker = tracker
			TrackerPosition.LEFT_FOOT -> computedLeftFootTracker = tracker
			TrackerPosition.RIGHT_UPPER_LEG -> computedRightKneeTracker = tracker
			TrackerPosition.RIGHT_FOOT -> computedRightFootTracker = tracker
			TrackerPosition.LEFT_UPPER_ARM -> computedLeftElbowTracker = tracker
			TrackerPosition.RIGHT_UPPER_ARM -> computedRightElbowTracker = tracker
			TrackerPosition.LEFT_HAND -> computedLeftHandTracker = tracker
			TrackerPosition.RIGHT_HAND -> computedRightHandTracker = tracker
			else -> {}
		}
	}

	/**
	 * Get output tracker from TrackerRole
	 */
	fun getComputedTracker(trackerRole: TrackerRole): Tracker = when (trackerRole) {
		TrackerRole.HEAD -> computedHeadTracker!!
		TrackerRole.CHEST -> computedChestTracker!!
		TrackerRole.WAIST -> computedHipTracker!!
		TrackerRole.LEFT_KNEE -> computedLeftKneeTracker!!
		TrackerRole.LEFT_FOOT -> computedLeftFootTracker!!
		TrackerRole.RIGHT_KNEE -> computedRightKneeTracker!!
		TrackerRole.RIGHT_FOOT -> computedRightFootTracker!!
		TrackerRole.LEFT_ELBOW -> computedLeftElbowTracker!!
		TrackerRole.RIGHT_ELBOW -> computedRightElbowTracker!!
		TrackerRole.LEFT_HAND -> computedLeftHandTracker!!
		TrackerRole.RIGHT_HAND -> computedRightHandTracker!!
		else -> throw IllegalArgumentException("Unsupported computed tracker's TrackerRole in HumanSkeleton")
	}

	/**
	 * Updates the pose from tracker positions
	 */
	@VRServerThread
	@JvmOverloads
	fun updatePose(nowNs: Long = System.nanoTime()) {
		tapDetectionManager?.update()
		userHeightCalibration?.tick()

		if (ikHeadingManager.shouldPauseStockStayAligned()) {
			val all = trackerSkeleton.allTrackers
			for (i in 0 until all.size) {
				val t = all[i]
				val sa = t.stayAligned
				if (!sa.hideCorrection || sa.yawCorrection != Angle.ZERO) {
					if (ikHeadingManager.isTrackerControlledBySharkOperational(t)) {
						sa.hideCorrection = true
						sa.yawCorrection = Angle.ZERO
					}
				}
			}
			if (stayAlignedConfig.enabled) {
				StayAligned.adjustNextTracker(
					trackerSkeleton,
					stayAlignedConfig,
					skipTracker = sharkStayAlignedSkip,
					extraYawRad = sharkStayAlignedExtraYawRad,
				)
			}
		} else if (stayAlignedConfig.enabled) {
			StayAligned.adjustNextTracker(trackerSkeleton, stayAlignedConfig)
		}

		ikHeadingManager.preUpdatePose(nowNs)

		updateTransforms()
		if (!pauseTracking) {
			ikHeadingManager.applyAutoHeadingDownstream(nowNs)
		}
		updateBones()
		if (enforceConstraints && !pauseTracking) {
			// TODO re-enable toggling correctConstraints once
			// https://github.com/SlimeVR/SlimeVR-Server/issues/1297 is solved
			headBone.updateWithConstraints(false)
		}
		highRateRecorder.capturePrePip()
		if (!pauseTracking) {
			ikHeadingManager.applySpineIk(nowNs)
			// Only re-run the full headBone constraint walk when spine IK actually mutated spine rotations
			// on this tick; otherwise the L573 walk already holds the exact constrained bone positions.
			if (enforceConstraints && ikHeadingManager.didSpineIkModifyBones()) {
				headBone.updateWithConstraints(false)
			}
		}
		updateComputedTrackers()

		// Don't run post-processing if the tracking is paused
		if (pauseTracking) {
			highRateRecorder.capturePostPose()
			ikHeadingManager.postUpdatePose(nowNs)
			return
		}

		legTweaks.tweakLegs()
		localizer.update()
		highRateRecorder.capturePostPose()
		ikHeadingManager.postUpdatePose(nowNs)
	}

	/**
	 * Refresh the attachedTracker field in each bone
	 */
	private fun refreshBoneTracker() {
		for (bone in allHumanBones) {
			bone.attachedTracker = getTrackerForBone(bone.boneType)
		}
	}

	/**
	 * Update all the bones by updating the roots
	 */
	@ThreadSafe
	fun updateBones() {
		if (enforceConstraints) {
			savePreConstraintArmRotations()
			savePreConstraintSpineAndLowerBodyRotations()
		} else {
			preConstraintArmSavedMask = 0
			preConstraintSpineLowerSaved = false
		}
		headBone.update()
		if (isTrackingLeftArmFromController) leftHandTrackerBone.update()
		if (isTrackingRightArmFromController) rightHandTrackerBone.update()
	}

	/**
	 * Update all the bones' transforms from trackers
	 */
	private fun updateTransforms() {
		preConstraintArmSavedMask = 0
		preConstraintSpineLowerSaved = false
		if (assembledLeftArmFromController != isTrackingLeftArmFromController ||
			assembledRightArmFromController != isTrackingRightArmFromController
		) {
			assembleSkeletonArms(true)
			computeDependentArmOffsets()
		}
		// Head
		updateHeadTransforms()

		// Stop at head (for the body to follow) if tracking is paused
		if (pauseTracking) return

		// Spine
		updateSpineTransforms()

		// Left leg
		updateLegTransforms(
			leftUpperLegBone,
			leftKneeTrackerBone,
			leftLowerLegBone,
			leftFootBone,
			leftFootTrackerBone,
			leftUpperLegTracker,
			leftLowerLegTracker,
			leftFootTracker,
		)

		// Right leg
		updateLegTransforms(
			rightUpperLegBone,
			rightKneeTrackerBone,
			rightLowerLegBone,
			rightFootBone,
			rightFootTrackerBone,
			rightUpperLegTracker,
			rightLowerLegTracker,
			rightFootTracker,
		)

		// Left arm
		updateArmTransforms(
			isTrackingLeftArmFromController,
			leftUpperShoulderBone,
			leftShoulderBone,
			leftUpperArmBone,
			leftElbowTrackerBone,
			leftLowerArmBone,
			leftHandBone,
			leftHandTrackerBone,
			leftShoulderTracker,
			leftUpperArmTracker,
			leftLowerArmTracker,
			leftHandTracker,
		)

		// Right arm
		updateArmTransforms(
			isTrackingRightArmFromController,
			rightUpperShoulderBone,
			rightShoulderBone,
			rightUpperArmBone,
			rightElbowTrackerBone,
			rightLowerArmBone,
			rightHandBone,
			rightHandTrackerBone,
			rightShoulderTracker,
			rightUpperArmTracker,
			rightLowerArmTracker,
			rightHandTracker,
		)

		// Left thumb
		updateFingerTransforms(
			leftHandTrackerBone.getGlobalRotation(),
			leftThumbMetacarpalBone,
			leftThumbProximalBone,
			leftThumbDistalBone,
			leftThumbMetacarpalTracker,
			leftThumbProximalTracker,
			leftThumbDistalTracker,
		)

		// Left index
		updateFingerTransforms(
			leftHandTrackerBone.getGlobalRotation(),
			leftIndexProximalBone,
			leftIndexIntermediateBone,
			leftIndexDistalBone,
			leftIndexProximalTracker,
			leftIndexIntermediateTracker,
			leftIndexDistalTracker,
		)

		// Left middle
		updateFingerTransforms(
			leftHandTrackerBone.getGlobalRotation(),
			leftMiddleProximalBone,
			leftMiddleIntermediateBone,
			leftMiddleDistalBone,
			leftMiddleProximalTracker,
			leftMiddleIntermediateTracker,
			leftMiddleDistalTracker,
		)

		// Left ring
		updateFingerTransforms(
			leftHandTrackerBone.getGlobalRotation(),
			leftRingProximalBone,
			leftRingIntermediateBone,
			leftRingDistalBone,
			leftRingProximalTracker,
			leftRingIntermediateTracker,
			leftRingDistalTracker,
		)

		// Left little
		updateFingerTransforms(
			leftHandTrackerBone.getGlobalRotation(),
			leftLittleProximalBone,
			leftLittleIntermediateBone,
			leftLittleDistalBone,
			leftLittleProximalTracker,
			leftLittleIntermediateTracker,
			leftLittleDistalTracker,
		)

		// Right thumb
		updateFingerTransforms(
			rightHandTrackerBone.getGlobalRotation(),
			rightThumbMetacarpalBone,
			rightThumbProximalBone,
			rightThumbDistalBone,
			rightThumbMetacarpalTracker,
			rightThumbProximalTracker,
			rightThumbDistalTracker,
		)

		// Right index
		updateFingerTransforms(
			rightHandTrackerBone.getGlobalRotation(),
			rightIndexProximalBone,
			rightIndexIntermediateBone,
			rightIndexDistalBone,
			rightIndexProximalTracker,
			rightIndexIntermediateTracker,
			rightIndexDistalTracker,
		)

		// Right middle
		updateFingerTransforms(
			rightHandTrackerBone.getGlobalRotation(),
			rightMiddleProximalBone,
			rightMiddleIntermediateBone,
			rightMiddleDistalBone,
			rightMiddleProximalTracker,
			rightMiddleIntermediateTracker,
			rightMiddleDistalTracker,
		)

		// Right ring
		updateFingerTransforms(
			rightHandTrackerBone.getGlobalRotation(),
			rightRingProximalBone,
			rightRingIntermediateBone,
			rightRingDistalBone,
			rightRingProximalTracker,
			rightRingIntermediateTracker,
			rightRingDistalTracker,
		)

		// Right little
		updateFingerTransforms(
			rightHandTrackerBone.getGlobalRotation(),
			rightLittleProximalBone,
			rightLittleIntermediateBone,
			rightLittleDistalBone,
			rightLittleProximalTracker,
			rightLittleIntermediateTracker,
			rightLittleDistalTracker,
		)
	}

	/**
	 * Update the head and neck bone transforms
	 */
	private fun updateHeadTransforms() {
		var headRot = IDENTITY
		headTracker?.let { head ->
			// Set head position
			if (head.hasPosition) headBone.setPosition(head.position)

			// Get head rotation
			headRot = head.getRotation()

			// Set head rotation
			headBone.setRotation(headRot)
			headTrackerBone.setRotation(headRot)

			// Get neck rotation
			neckTracker?.let { headRot = it.getRotation() }

			// Set neck rotation
			neckBone.setRotation(headRot)
		} ?: run {
			// Set head position
			if (!localizer.getEnabled()) headBone.setPosition(NULL)

			// Get neck or spine rotation (else is identity)
			getFirstAvailableTracker(
				neckTracker,
				upperChestTracker,
				chestTracker,
				waistTracker,
				hipTracker,
			)?.let { headRot = it.getRotation() }

			headBone.setRotation(headRot)
			headTrackerBone.setRotation(headRot)
			neckBone.setRotation(headRot)
		}
	}

	/**
	 * Update the spine transforms, from the upper chest to the hip
	 */
	private fun updateSpineTransforms() {
		if (hasSpineTracker) {
			// Upper chest and chest tracker
			getFirstAvailableTracker(upperChestTracker, chestTracker, waistTracker, hipTracker)?.let {
				upperChestBone.setRotation(it.getRotation())
				chestTrackerBone.setRotation(it.getRotation())
			}

			// Chest
			getFirstAvailableTracker(chestTracker, upperChestTracker, waistTracker, hipTracker)?.let {
				chestBone.setRotation(it.getRotation())
			}

			// Waist
			getFirstAvailableTracker(waistTracker, chestTracker, hipTracker, upperChestTracker)?.let {
				waistBone.setRotation(it.getRotation())
			}

			// Hip and hip tracker
			val activeHipTracker = if (hipTracker?.status?.sendData == false && waistTracker?.status?.sendData == true) {
				waistTracker
			} else {
				getFirstAvailableTracker(hipTracker, waistTracker, chestTracker, upperChestTracker)
			}
			activeHipTracker?.let {
				hipBone.setRotation(it.getRotation())
				hipTrackerBone.setRotation(it.getRotation())
			}
		} else if (headTracker != null) {
			// Align with neck's yaw
			val yawRot = neckBone.getGlobalRotation().project(POS_Y).unit()
			upperChestBone.setRotation(yawRot)
			chestTrackerBone.setRotation(yawRot)
			chestBone.setRotation(yawRot)
			waistBone.setRotation(yawRot)
			hipBone.setRotation(yawRot)
			hipTrackerBone.setRotation(yawRot)
		}

		// Extended spine and pelvis models (also recomputed post-AutoHeading)
		applyExtendedSpineAndPelvis(
			qHipYaw = IDENTITY,
			qWaistYaw = IDENTITY,
			qChestYaw = IDENTITY,
			qLeftThighYaw = IDENTITY,
			qRightThighYaw = IDENTITY,
			fromPreAutoHeading = true,
		)
	}

	private fun resolveTrackerRotWithGuards(
		tracker: Tracker?,
		slot: Int,
		qYaw: Quaternion,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
		onlineMounting: OnlineMountingEstimator? = null,
	): Quaternion {
		val qMount = onlineMounting?.getMountQuat(slot) ?: IDENTITY
		if (disturbanceFilter != null && disturbanceFilter.isSlotDamped(slot)) {
			val qEst = disturbanceFilter.getEffectiveSlotQuat(slot)
			return if (qMount == IDENTITY) qEst else (qEst * qMount).unit()
		}
		var raw = tracker?.getRotation() ?: return IDENTITY
		if (qMount != IDENTITY) {
			raw = (raw * qMount).unit()
		}
		return if (qYaw == IDENTITY) raw else (qYaw * raw).unit()
	}

	private fun applyExtendedSpineAndPelvis(
		qHipYaw: Quaternion,
		qWaistYaw: Quaternion,
		qChestYaw: Quaternion,
		qLeftThighYaw: Quaternion,
		qRightThighYaw: Quaternion,
		fromPreAutoHeading: Boolean,
		disturbanceFilter: HighDisturbanceTrackerFilter? = null,
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		val leftLegRot = if (leftUpperLegTracker != null) {
			resolveTrackerRotWithGuards(leftUpperLegTracker, 3, qLeftThighYaw, disturbanceFilter, onlineMounting)
		} else {
			IDENTITY
		}
		val rightLegRot = if (rightUpperLegTracker != null) {
			resolveTrackerRotWithGuards(rightUpperLegTracker, 4, qRightThighYaw, disturbanceFilter, onlineMounting)
		} else {
			IDENTITY
		}

		var hipRecomputed = false

		// Extended spine model
		if (extendedSpineModel && hasSpineTracker) {
			// Tries to guess missing lower spine trackers by interpolating rotations
			if (waistTracker == null) {
				getFirstAvailableTracker(chestTracker, upperChestTracker)?.let { chest ->
					val chestRot = resolveTrackerRotWithGuards(chest, 2, qChestYaw, disturbanceFilter, onlineMounting)
					hipTracker?.let {
						// Calculates waist from chest + hip
						val hipRot = resolveTrackerRotWithGuards(it, 0, qHipYaw, disturbanceFilter, onlineMounting)

						// Interpolate between the chest and the hip
						waistBone.setRotation(chestRot.interpR(hipRot, waistFromChestHipAveraging))
					} ?: run {
						if (hasKneeTrackers) {
							// Calculates waist from chest + legs
							waistBone.setRotation(
								chestRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), waistFromChestLegsAveraging).unit(),
							)
						}
					}
				}
			}
			if (hipTracker == null && hasKneeTrackers) {
				waistTracker?.let {
					// Calculates hip from waist + legs
					var waistRot = resolveTrackerRotWithGuards(
						it,
						if (hipTracker != null) 1 else 0,
						qWaistYaw,
						disturbanceFilter,
						onlineMounting,
					)

					// Interpolate between the pelvis, averaged from the legs, and the waist
					waistRot = waistRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), hipFromWaistLegsAveraging).unit()

					// Set hip rotation
					hipBone.setRotation(waistRot)
					hipTrackerBone.setRotation(waistRot)
					hipRecomputed = true
				} ?: run {
					getFirstAvailableTracker(chestTracker, upperChestTracker)?.let {
						// Calculates hip from chest + legs
						var chestRot = resolveTrackerRotWithGuards(it, 2, qChestYaw, disturbanceFilter, onlineMounting)

						// Interpolate between the pelvis, averaged from the legs, and the chest
						chestRot = chestRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), hipFromChestLegsAveraging).unit()

						// Set hip rotation
						hipBone.setRotation(chestRot)
						hipTrackerBone.setRotation(chestRot)
						hipRecomputed = true
					}
				}
			}
		}

		// Extended pelvis model
		if (extendedPelvisModel && hasKneeTrackers && hipTracker == null) {
			val hipRot = if (fromPreAutoHeading || hipRecomputed || !hasSpineTracker) {
				if (fromPreAutoHeading) {
					hipBone.getLocalRotation()
				} else {
					(hipBone.getLocalRotation() * hipBone.rotationOffset.inv()).unit()
				}
			} else {
				val baseTr = getFirstAvailableTracker(waistTracker, chestTracker, upperChestTracker)
				if (baseTr != null) {
					val isWaist = (baseTr === waistTracker)
					val baseYaw = if (isWaist) qWaistYaw else qChestYaw
					val baseSlot = if (isWaist) (if (hipTracker != null) 1 else 0) else 2
					resolveTrackerRotWithGuards(baseTr, baseSlot, baseYaw, disturbanceFilter, onlineMounting)
				} else {
					(hipBone.getLocalRotation() * hipBone.rotationOffset.inv()).unit()
				}
			}

			val extendedPelvisRot = extendedPelvisYawRoll(leftLegRot, rightLegRot, hipRot)

			// Interpolate between the hipRot and extendedPelvisRot
			val newHipRot = hipRot.interpR(
				if (extendedPelvisRot.lenSq() != 0.0f) extendedPelvisRot else IDENTITY,
				hipLegsAveraging,
			)

			// Set new hip rotation
			hipBone.setRotation(newHipRot)
			hipTrackerBone.setRotation(newHipRot)
			hipRecomputed = true
		}

		if (fromPreAutoHeading || hipRecomputed) {
			// Set left and right hip rotations to the hip's
			leftHipBone.setRotation(hipBone.getLocalRotation())
			rightHipBone.setRotation(hipBone.getLocalRotation())
		}
	}

	private fun applyExtendedKneeLeg(
		upperLegBone: Bone,
		kneeTrackerBone: Bone,
		upperLegTracker: Tracker?,
		lowerLegTracker: Tracker?,
		qUpperYaw: Quaternion,
		qLowerYaw: Quaternion,
		onlyIfRotated: Boolean = false,
		upperSlot: Int = -1,
		lowerSlot: Int = -1,
		disturbanceFilter: HighDisturbanceTrackerFilter? = null,
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		if (!extendedKneeModel) return
		val upperDamped = disturbanceFilter?.isSlotDamped(upperSlot) == true
		val lowerDamped = disturbanceFilter?.isSlotDamped(lowerSlot) == true
		val qUpperMount = onlineMounting?.getMountQuat(upperSlot) ?: IDENTITY
		val qLowerMount = onlineMounting?.getMountQuat(lowerSlot) ?: IDENTITY
		if (onlyIfRotated &&
			qUpperYaw == IDENTITY &&
			qLowerYaw == IDENTITY &&
			qUpperMount == IDENTITY &&
			qLowerMount == IDENTITY &&
			!upperDamped &&
			!lowerDamped
		) {
			return
		}
		val upper = upperLegTracker ?: return
		val lower = lowerLegTracker ?: return
		val upperRot = if (upperDamped) {
			val qEst = disturbanceFilter.getEffectiveSlotQuat(upperSlot)
			if (qUpperMount == IDENTITY) qEst else (qEst * qUpperMount).unit()
		} else {
			var upperRaw = upper.getRotation()
			if (qUpperMount != IDENTITY) upperRaw = (upperRaw * qUpperMount).unit()
			if (qUpperYaw == IDENTITY) upperRaw else (qUpperYaw * upperRaw).unit()
		}
		val lowerRot = if (lowerDamped) {
			val qEst = disturbanceFilter.getEffectiveSlotQuat(lowerSlot)
			if (qLowerMount == IDENTITY) qEst else (qEst * qLowerMount).unit()
		} else {
			var lowerRaw = lower.getRotation()
			if (qLowerMount != IDENTITY) lowerRaw = (lowerRaw * qLowerMount).unit()
			if (qLowerYaw == IDENTITY) lowerRaw else (qLowerYaw * lowerRaw).unit()
		}
		val extendedRot = extendedKneeYawRoll(upperRot, lowerRot)

		upperLegBone.setRotation(upperRot.interpR(extendedRot, kneeAnkleAveraging))
		kneeTrackerBone.setRotation(upperRot.interpR(extendedRot, kneeTrackerAnkleAveraging))
	}

	internal fun isExtendedKneeActiveForLeg(isLeft: Boolean): Boolean = if (isLeft) {
		extendedKneeModel && leftUpperLegTracker != null && leftLowerLegTracker != null
	} else {
		extendedKneeModel && rightUpperLegTracker != null && rightLowerLegTracker != null
	}

	internal fun recomputeExtendedModelsPostAutoHeading(
		qHipYaw: Quaternion,
		qWaistYaw: Quaternion,
		qChestYaw: Quaternion,
		qLeftThighYaw: Quaternion,
		qRightThighYaw: Quaternion,
		qLeftShinYaw: Quaternion,
		qRightShinYaw: Quaternion,
		disturbanceFilter: HighDisturbanceTrackerFilter? = null,
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		if (pauseTracking) return
		if (hasSpineTracker && (extendedSpineModel || extendedPelvisModel)) {
			val anySpineOrThighYaw = (qHipYaw != IDENTITY) ||
				(qWaistYaw != IDENTITY) ||
				(qChestYaw != IDENTITY) ||
				(qLeftThighYaw != IDENTITY) ||
				(qRightThighYaw != IDENTITY)
			val anySpineOrThighMount = onlineMounting != null &&
				(
					onlineMounting.getMountQuat(0) != IDENTITY ||
						onlineMounting.getMountQuat(1) != IDENTITY ||
						onlineMounting.getMountQuat(2) != IDENTITY ||
						onlineMounting.getMountQuat(3) != IDENTITY ||
						onlineMounting.getMountQuat(4) != IDENTITY
					)
			val anySpineOrThighDamped = disturbanceFilter != null &&
				(
					disturbanceFilter.isSlotDamped(0) ||
						disturbanceFilter.isSlotDamped(1) ||
						disturbanceFilter.isSlotDamped(2) ||
						disturbanceFilter.isSlotDamped(3) ||
						disturbanceFilter.isSlotDamped(4)
					)
			if (anySpineOrThighYaw || anySpineOrThighMount || anySpineOrThighDamped) {
				applyExtendedSpineAndPelvis(
					qHipYaw = qHipYaw,
					qWaistYaw = qWaistYaw,
					qChestYaw = qChestYaw,
					qLeftThighYaw = qLeftThighYaw,
					qRightThighYaw = qRightThighYaw,
					fromPreAutoHeading = false,
					disturbanceFilter = disturbanceFilter,
					onlineMounting = onlineMounting,
				)
			}
		}
		applyExtendedKneeLeg(
			leftUpperLegBone,
			leftKneeTrackerBone,
			leftUpperLegTracker,
			leftLowerLegTracker,
			qLeftThighYaw,
			qLeftShinYaw,
			onlyIfRotated = true,
			upperSlot = 3,
			lowerSlot = 5,
			disturbanceFilter = disturbanceFilter,
			onlineMounting = onlineMounting,
		)
		applyExtendedKneeLeg(
			rightUpperLegBone,
			rightKneeTrackerBone,
			rightUpperLegTracker,
			rightLowerLegTracker,
			qRightThighYaw,
			qRightShinYaw,
			onlyIfRotated = true,
			upperSlot = 4,
			lowerSlot = 6,
			disturbanceFilter = disturbanceFilter,
			onlineMounting = onlineMounting,
		)
	}

	private fun hasNonIdentityYaw(yawW7: FloatArray, yawY7: FloatArray, slot: Int): Boolean = slot in 0 until yawW7.size && (yawW7[slot] != 1f || yawY7[slot] != 0f)

	private fun resolveSlotWxyz(
		tracker: Tracker,
		slot: Int,
		yawSlot: Int,
		useAhYaw: Boolean,
		yawW7: FloatArray,
		yawY7: FloatArray,
		omMask: Int,
		damped: Boolean,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
		out4: FloatArray,
	) {
		var w: Float
		var x: Float
		var y: Float
		var z: Float
		if (damped && disturbanceFilter != null) {
			disturbanceFilter.copyEffectiveSlotQuatWxyz(slot, out4)
			w = out4[0]
			x = out4[1]
			y = out4[2]
			z = out4[3]
		} else {
			val raw = tracker.getRotation()
			w = raw.w
			x = raw.x
			y = raw.y
			z = raw.z
		}
		// Right-multiply cached pure-Y online mounting quaternion (mw, 0, my, 0) in primitives when active
		if (slot in 0 until OnlineMountingEstimator.NUM_SLOTS && (omMask and (1 shl slot)) != 0) {
			val mw = extOmW7[slot]
			val my = extOmY7[slot]
			val tw = w * mw - y * my
			val tx = x * mw - z * my
			val ty = y * mw + w * my
			val tz = z * mw + x * my
			val n2 = tw * tw + tx * tx + ty * ty + tz * tz
			val inv = if (n2 > 1e-24f) (1.0 / sqrt(n2.toDouble())).toFloat() else 1f
			w = tw * inv
			x = tx * inv
			y = ty * inv
			z = tz * inv
		}
		// Left-multiply cached pure-Y AutoHeading yaw quaternion (yw, 0, yy, 0) when undamped and non-identity
		if (!damped && useAhYaw && hasNonIdentityYaw(yawW7, yawY7, yawSlot)) {
			val yw = yawW7[yawSlot]
			val yy = yawY7[yawSlot]
			val tw = yw * w - yy * y
			val tx = yw * x + yy * z
			val ty = yw * y + yy * w
			val tz = yw * z - yy * x
			val n2 = tw * tw + tx * tx + ty * ty + tz * tz
			val inv = if (n2 > 1e-24f) (1.0 / sqrt(n2.toDouble())).toFloat() else 1f
			w = tw * inv
			x = tx * inv
			y = ty * inv
			z = tz * inv
		}
		out4[0] = w
		out4[1] = x
		out4[2] = y
		out4[3] = z
	}

	/**
	 * Zero-boxing primitive mirror of `applyExtendedSpineAndPelvis(..., fromPreAutoHeading = false)`.
	 * Takes zero multi-field value-class `Quaternion` parameters to avoid both heap boxing and an
	 * experimental `kotlinc` `-Xvalue-classes` local-register lowering bug observed when passing
	 * five `Quaternion` arguments to a helper method.
	 */
	private fun applyExtendedSpineAndPelvisPrimitive(
		useAhYaw: Boolean,
		yawW7: FloatArray,
		yawY7: FloatArray,
		omMask: Int,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
	) {
		val lTr = leftUpperLegTracker
		val leftLegRot = if (lTr != null) {
			resolveSlotWxyz(
				lTr,
				slot = 3,
				yawSlot = 3,
				useAhYaw = useAhYaw,
				yawW7 = yawW7,
				yawY7 = yawY7,
				omMask = omMask,
				damped = disturbanceFilter?.isSlotDamped(3) == true,
				disturbanceFilter = disturbanceFilter,
				out4 = extHdQ4,
			)
			Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
		} else {
			IDENTITY
		}
		val rTr = rightUpperLegTracker
		val rightLegRot = if (rTr != null) {
			resolveSlotWxyz(
				rTr,
				slot = 4,
				yawSlot = 4,
				useAhYaw = useAhYaw,
				yawW7 = yawW7,
				yawY7 = yawY7,
				omMask = omMask,
				damped = disturbanceFilter?.isSlotDamped(4) == true,
				disturbanceFilter = disturbanceFilter,
				out4 = extHdQ4,
			)
			Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
		} else {
			IDENTITY
		}

		var hipRecomputed = false

		// Extended spine model
		if (extendedSpineModel && hasSpineTracker) {
			// Tries to guess missing lower spine trackers by interpolating rotations
			if (waistTracker == null) {
				val chest = getFirstAvailableTracker(chestTracker, upperChestTracker)
				if (chest != null) {
					resolveSlotWxyz(
						chest,
						slot = 2,
						yawSlot = 2,
						useAhYaw = useAhYaw,
						yawW7 = yawW7,
						yawY7 = yawY7,
						omMask = omMask,
						damped = disturbanceFilter?.isSlotDamped(2) == true,
						disturbanceFilter = disturbanceFilter,
						out4 = extHdQ4,
					)
					val chestRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
					val hip = hipTracker
					if (hip != null) {
						// Calculates waist from chest + hip
						resolveSlotWxyz(
							hip,
							slot = 0,
							yawSlot = 0,
							useAhYaw = useAhYaw,
							yawW7 = yawW7,
							yawY7 = yawY7,
							omMask = omMask,
							damped = disturbanceFilter?.isSlotDamped(0) == true,
							disturbanceFilter = disturbanceFilter,
							out4 = extHdQ4,
						)
						val hipRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])

						// Interpolate between the chest and the hip
						waistBone.setRotation(chestRot.interpR(hipRot, waistFromChestHipAveraging))
					} else if (hasKneeTrackers) {
						// Calculates waist from chest + legs
						waistBone.setRotation(
							chestRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), waistFromChestLegsAveraging).unit(),
						)
					}
				}
			}
			if (hipTracker == null && hasKneeTrackers) {
				val waist = waistTracker
				if (waist != null) {
					// Calculates hip from waist + legs. When hipTracker is null, waist drives
					// pelvis slot 0 for disturbance/mounting while its AutoHeading yaw stays in yawSlot 1.
					val waistSlot = if (hipTracker != null) 1 else 0
					resolveSlotWxyz(
						waist,
						slot = waistSlot,
						yawSlot = 1,
						useAhYaw = useAhYaw,
						yawW7 = yawW7,
						yawY7 = yawY7,
						omMask = omMask,
						damped = disturbanceFilter?.isSlotDamped(waistSlot) == true,
						disturbanceFilter = disturbanceFilter,
						out4 = extHdQ4,
					)
					var waistRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])

					// Interpolate between the pelvis, averaged from the legs, and the waist
					waistRot = waistRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), hipFromWaistLegsAveraging).unit()

					// Set hip rotation
					hipBone.setRotation(waistRot)
					hipTrackerBone.setRotation(waistRot)
					hipRecomputed = true
				} else {
					val chest = getFirstAvailableTracker(chestTracker, upperChestTracker)
					if (chest != null) {
						// Calculates hip from chest + legs
						resolveSlotWxyz(
							chest,
							slot = 2,
							yawSlot = 2,
							useAhYaw = useAhYaw,
							yawW7 = yawW7,
							yawY7 = yawY7,
							omMask = omMask,
							damped = disturbanceFilter?.isSlotDamped(2) == true,
							disturbanceFilter = disturbanceFilter,
							out4 = extHdQ4,
						)
						var chestRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])

						// Interpolate between the pelvis, averaged from the legs, and the chest
						chestRot = chestRot.interpR(leftLegRot.lerpR(rightLegRot, 0.5f), hipFromChestLegsAveraging).unit()

						// Set hip rotation
						hipBone.setRotation(chestRot)
						hipTrackerBone.setRotation(chestRot)
						hipRecomputed = true
					}
				}
			}
		}

		// Extended pelvis model
		if (extendedPelvisModel && hasKneeTrackers && hipTracker == null) {
			val hipRot = if (hipRecomputed || !hasSpineTracker) {
				(hipBone.getLocalRotation() * hipBone.rotationOffset.inv()).unit()
			} else {
				val baseTr = getFirstAvailableTracker(waistTracker, chestTracker, upperChestTracker)
				if (baseTr != null) {
					val isWaist = (baseTr === waistTracker)
					val baseSlot = if (isWaist) (if (hipTracker != null) 1 else 0) else 2
					val baseYawSlot = if (isWaist) 1 else 2
					resolveSlotWxyz(
						baseTr,
						slot = baseSlot,
						yawSlot = baseYawSlot,
						useAhYaw = useAhYaw,
						yawW7 = yawW7,
						yawY7 = yawY7,
						omMask = omMask,
						damped = disturbanceFilter?.isSlotDamped(baseSlot) == true,
						disturbanceFilter = disturbanceFilter,
						out4 = extHdQ4,
					)
					Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
				} else {
					(hipBone.getLocalRotation() * hipBone.rotationOffset.inv()).unit()
				}
			}

			val extendedPelvisRot = extendedPelvisYawRoll(leftLegRot, rightLegRot, hipRot)

			// Interpolate between the hipRot and extendedPelvisRot
			val newHipRot = hipRot.interpR(
				if (extendedPelvisRot.lenSq() != 0.0f) extendedPelvisRot else IDENTITY,
				hipLegsAveraging,
			)

			// Set new hip rotation
			hipBone.setRotation(newHipRot)
			hipTrackerBone.setRotation(newHipRot)
			hipRecomputed = true
		}

		if (hipRecomputed) {
			// Set left and right hip rotations to the hip's
			leftHipBone.setRotation(hipBone.getLocalRotation())
			rightHipBone.setRotation(hipBone.getLocalRotation())
		}
	}

	private fun applyExtendedKneeLegPrimitive(
		upperLegBone: Bone,
		kneeTrackerBone: Bone,
		upperLegTracker: Tracker?,
		lowerLegTracker: Tracker?,
		useAhYaw: Boolean,
		yawW7: FloatArray,
		yawY7: FloatArray,
		omMask: Int,
		upperSlot: Int,
		lowerSlot: Int,
		disturbanceFilter: HighDisturbanceTrackerFilter?,
	) {
		if (!extendedKneeModel) return
		val upperDamped = disturbanceFilter?.isSlotDamped(upperSlot) == true
		val lowerDamped = disturbanceFilter?.isSlotDamped(lowerSlot) == true
		val hasUpperYaw = useAhYaw && hasNonIdentityYaw(yawW7, yawY7, upperSlot)
		val hasLowerYaw = useAhYaw && hasNonIdentityYaw(yawW7, yawY7, lowerSlot)
		val hasUpperMount = upperSlot in 0 until OnlineMountingEstimator.NUM_SLOTS && (omMask and (1 shl upperSlot)) != 0
		val hasLowerMount = lowerSlot in 0 until OnlineMountingEstimator.NUM_SLOTS && (omMask and (1 shl lowerSlot)) != 0
		if (!hasUpperYaw &&
			!hasLowerYaw &&
			!hasUpperMount &&
			!hasLowerMount &&
			!upperDamped &&
			!lowerDamped
		) {
			return
		}
		val upper = upperLegTracker ?: return
		val lower = lowerLegTracker ?: return
		resolveSlotWxyz(
			upper,
			upperSlot,
			upperSlot,
			useAhYaw,
			yawW7,
			yawY7,
			omMask,
			upperDamped,
			disturbanceFilter,
			extHdQ4,
		)
		val upperRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
		resolveSlotWxyz(
			lower,
			lowerSlot,
			lowerSlot,
			useAhYaw,
			yawW7,
			yawY7,
			omMask,
			lowerDamped,
			disturbanceFilter,
			extHdQ4,
		)
		val lowerRot = Quaternion(extHdQ4[0], extHdQ4[1], extHdQ4[2], extHdQ4[3])
		val extendedRot = extendedKneeYawRoll(upperRot, lowerRot)

		upperLegBone.setRotation(upperRot.interpR(extendedRot, kneeAnkleAveraging))
		kneeTrackerBone.setRotation(upperRot.interpR(extendedRot, kneeTrackerAnkleAveraging))
	}

	/**
	 * Zero-boxing primitive path for post-AutoHeading extended-model recomputation.
	 * Reads online mounting sin/cos once into scratch arrays, skips the 7T/9T no-op spine/pelvis branch
	 * (when both waistTracker and hipTracker are present, `applyExtendedSpineAndPelvis(..., fromPreAutoHeading=false)`
	 * writes zero bones), and multiplies pure-Y yaw/mount rotations in primitive floats.
	 */
	internal fun recomputeExtendedModelsPostAutoHeadingPrimitive(
		useAhYaw: Boolean,
		yawW7: FloatArray,
		yawY7: FloatArray,
		disturbanceFilter: HighDisturbanceTrackerFilter? = null,
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		if (pauseTracking) return
		val omMask = onlineMounting?.copyMountSinCos7(extOmW7, extOmY7) ?: 0
		if (hasSpineTracker &&
			(extendedSpineModel || extendedPelvisModel) &&
			(waistTracker == null || hipTracker == null)
		) {
			val anySpineOrThighYaw = useAhYaw &&
				(
					hasNonIdentityYaw(yawW7, yawY7, 0) ||
						hasNonIdentityYaw(yawW7, yawY7, 1) ||
						hasNonIdentityYaw(yawW7, yawY7, 2) ||
						hasNonIdentityYaw(yawW7, yawY7, 3) ||
						hasNonIdentityYaw(yawW7, yawY7, 4)
					)
			val anySpineOrThighMount = (omMask and 0x1F) != 0
			val anySpineOrThighDamped = disturbanceFilter != null &&
				(
					disturbanceFilter.isSlotDamped(0) ||
						disturbanceFilter.isSlotDamped(1) ||
						disturbanceFilter.isSlotDamped(2) ||
						disturbanceFilter.isSlotDamped(3) ||
						disturbanceFilter.isSlotDamped(4)
					)
			if (anySpineOrThighYaw || anySpineOrThighMount || anySpineOrThighDamped) {
				applyExtendedSpineAndPelvisPrimitive(
					useAhYaw = useAhYaw,
					yawW7 = yawW7,
					yawY7 = yawY7,
					omMask = omMask,
					disturbanceFilter = disturbanceFilter,
				)
			}
		}
		applyExtendedKneeLegPrimitive(
			leftUpperLegBone,
			leftKneeTrackerBone,
			leftUpperLegTracker,
			leftLowerLegTracker,
			useAhYaw = useAhYaw,
			yawW7 = yawW7,
			yawY7 = yawY7,
			omMask = omMask,
			upperSlot = 3,
			lowerSlot = 5,
			disturbanceFilter = disturbanceFilter,
		)
		applyExtendedKneeLegPrimitive(
			rightUpperLegBone,
			rightKneeTrackerBone,
			rightUpperLegTracker,
			rightLowerLegTracker,
			useAhYaw = useAhYaw,
			yawW7 = yawW7,
			yawY7 = yawY7,
			omMask = omMask,
			upperSlot = 4,
			lowerSlot = 6,
			disturbanceFilter = disturbanceFilter,
		)
	}

	/**
	 * Update a leg's transforms, from its hip to its foot
	 */
	private fun updateLegTransforms(
		upperLegBone: Bone,
		kneeTrackerBone: Bone,
		lowerLegBone: Bone,
		footBone: Bone,
		footTrackerBone: Bone,
		upperLegTracker: Tracker?,
		lowerLegTracker: Tracker?,
		footTracker: Tracker?,
	) {
		var legRot = IDENTITY

		upperLegTracker?.let {
			// Get upper leg rotation
			legRot = it.getRotation()
		} ?: run {
			// Use hip's yaw
			legRot = hipBone.getLocalRotation().project(POS_Y).unit()
		}
		// Set upper leg rotation
		upperLegBone.setRotation(legRot)
		kneeTrackerBone.setRotation(legRot)

		lowerLegTracker?.let {
			// Get lower leg rotation
			legRot = it.getRotation()
		} ?: run {
			// Use lower leg or hip's yaw
			legRot = legRot.project(POS_Y).unit()
		}
		// Set lower leg rotation
		lowerLegBone.setRotation(legRot)

		// Get foot rotation
		footTracker?.let { legRot = it.getRotation() }
		// Set foot rotation
		footBone.setRotation(legRot)
		footTrackerBone.setRotation(legRot)

		// Extended knee model
		applyExtendedKneeLeg(
			upperLegBone,
			kneeTrackerBone,
			upperLegTracker,
			lowerLegTracker,
			IDENTITY,
			IDENTITY,
		)
	}

	/**
	 * Update an arm's transforms, from its shoulder to its hand
	 */
	private fun updateArmTransforms(
		isTrackingFromController: Boolean,
		upperShoulderBone: Bone,
		shoulderBone: Bone,
		upperArmBone: Bone,
		elbowTrackerBone: Bone,
		lowerArmBone: Bone,
		handBone: Bone,
		handTrackerBone: Bone,
		shoulderTracker: Tracker?,
		upperArmTracker: Tracker?,
		lowerArmTracker: Tracker?,
		handTracker: Tracker?,
	) {
		if (isTrackingFromController) { // From controller
			// Set hand rotation and position from tracker
			handTracker?.let {
				handTrackerBone.setPosition(it.position)
				handTrackerBone.setRotation(it.getRotation())
				handBone.setRotation(it.getRotation())
			}

			// Get lower arm rotation
			var armRot = getFirstAvailableTracker(lowerArmTracker, upperArmTracker)?.getRotation() ?: IDENTITY
			// Set lower arm rotation
			lowerArmBone.setRotation(armRot)

			// Get upper arm rotation
			armRot = getFirstAvailableTracker(upperArmTracker, lowerArmTracker)?.getRotation() ?: IDENTITY
			// Set elbow tracker rotation
			elbowTrackerBone.setRotation(armRot)
		} else { // From HMD
			// Get shoulder rotation
			var armRot = shoulderTracker?.getRotation() ?: upperChestBone.getLocalRotation()
			// Set shoulder rotation
			upperShoulderBone.setRotation(upperChestBone.getLocalRotation())
			shoulderBone.setRotation(armRot)

			if (upperArmTracker != null || lowerArmTracker != null) {
				// Get upper arm rotation
				getFirstAvailableTracker(upperArmTracker, lowerArmTracker)?.let { armRot = it.getRotation() }
				// Set upper arm and elbow tracker rotation
				upperArmBone.setRotation(armRot)
				elbowTrackerBone.setRotation(armRot)

				// Get lower arm rotation
				getFirstAvailableTracker(lowerArmTracker, upperArmTracker)?.let { armRot = it.getRotation() }
				// Set lower arm rotation
				lowerArmBone.setRotation(armRot)
			} else {
				// Fallback arm rotation as upper chest
				armRot = upperChestBone.getLocalRotation()
				upperArmBone.setRotation(armRot)
				elbowTrackerBone.setRotation(armRot)
				lowerArmBone.setRotation(armRot)
			}

			// Get hand rotation
			handTracker?.let { armRot = it.getRotation() }
			// Set hand, and hand tracker rotation
			handBone.setRotation(armRot)
			handTrackerBone.setRotation(armRot)
		}
	}

	private fun storePreConstraintArmRot(slot: Int, bone: Bone) {
		val q = bone.getLocalRotation()
		val o = slot shl 2
		preConstraintArmLocalRots[o] = q.w
		preConstraintArmLocalRots[o + 1] = q.x
		preConstraintArmLocalRots[o + 2] = q.y
		preConstraintArmLocalRots[o + 3] = q.z
	}

	private fun restorePreConstraintArmRot(slot: Int, bone: Bone) {
		val o = slot shl 2
		bone.setRotationRaw(
			Quaternion(
				preConstraintArmLocalRots[o],
				preConstraintArmLocalRots[o + 1],
				preConstraintArmLocalRots[o + 2],
				preConstraintArmLocalRots[o + 3],
			),
		)
	}

	private fun savePreConstraintArmRotations() {
		var mask = 0
		if (!isTrackingLeftArmFromController) {
			if (leftShoulderTracker != null) {
				storePreConstraintArmRot(0, leftShoulderBone)
				mask = mask or (1 shl 0)
			}
			if (leftUpperArmTracker != null || leftLowerArmTracker != null) {
				storePreConstraintArmRot(1, leftUpperArmBone)
				storePreConstraintArmRot(2, leftLowerArmBone)
				storePreConstraintArmRot(3, leftHandBone)
				mask = mask or (1 shl 1) or (1 shl 2) or (1 shl 3)
			} else if (leftHandTracker != null) {
				storePreConstraintArmRot(3, leftHandBone)
				mask = mask or (1 shl 3)
			}
		}
		if (!isTrackingRightArmFromController) {
			if (rightShoulderTracker != null) {
				storePreConstraintArmRot(4, rightShoulderBone)
				mask = mask or (1 shl 4)
			}
			if (rightUpperArmTracker != null || rightLowerArmTracker != null) {
				storePreConstraintArmRot(5, rightUpperArmBone)
				storePreConstraintArmRot(6, rightLowerArmBone)
				storePreConstraintArmRot(7, rightHandBone)
				mask = mask or (1 shl 5) or (1 shl 6) or (1 shl 7)
			} else if (rightHandTracker != null) {
				storePreConstraintArmRot(7, rightHandBone)
				mask = mask or (1 shl 7)
			}
		}
		preConstraintArmSavedMask = mask
	}

	private fun storePreConstraintSpineLowerRot(slot: Int, bone: Bone) {
		val q = bone.getLocalRotation()
		val o = slot shl 2
		preConstraintSpineLowerLocalRots[o] = q.w
		preConstraintSpineLowerLocalRots[o + 1] = q.x
		preConstraintSpineLowerLocalRots[o + 2] = q.y
		preConstraintSpineLowerLocalRots[o + 3] = q.z
	}

	private fun restorePreConstraintSpineLowerRot(slot: Int, bone: Bone) {
		val o = slot shl 2
		bone.setRotationRaw(
			Quaternion(
				preConstraintSpineLowerLocalRots[o],
				preConstraintSpineLowerLocalRots[o + 1],
				preConstraintSpineLowerLocalRots[o + 2],
				preConstraintSpineLowerLocalRots[o + 3],
			),
		)
	}

	private fun savePreConstraintSpineAndLowerBodyRotations() {
		storePreConstraintSpineLowerRot(0, upperChestBone)
		storePreConstraintSpineLowerRot(1, chestBone)
		storePreConstraintSpineLowerRot(2, waistBone)
		storePreConstraintSpineLowerRot(3, hipBone)
		storePreConstraintSpineLowerRot(4, leftHipBone)
		storePreConstraintSpineLowerRot(5, rightHipBone)
		storePreConstraintSpineLowerRot(6, leftUpperLegBone)
		storePreConstraintSpineLowerRot(7, rightUpperLegBone)
		storePreConstraintSpineLowerRot(8, leftLowerLegBone)
		storePreConstraintSpineLowerRot(9, rightLowerLegBone)
		storePreConstraintSpineLowerRot(10, leftFootBone)
		storePreConstraintSpineLowerRot(11, rightFootBone)
		preConstraintSpineLowerSaved = true
	}

	internal fun copyPreConstraintSpineRotOrCurrent(slot: Int, bone: Bone, out: DoubleArray, outOff: Int) {
		if (enforceConstraints && preConstraintSpineLowerSaved) {
			val o = slot shl 2
			out[outOff] = preConstraintSpineLowerLocalRots[o].toDouble()
			out[outOff + 1] = preConstraintSpineLowerLocalRots[o + 1].toDouble()
			out[outOff + 2] = preConstraintSpineLowerLocalRots[o + 2].toDouble()
			out[outOff + 3] = preConstraintSpineLowerLocalRots[o + 3].toDouble()
		} else {
			val q = bone.getLocalRotation()
			out[outOff] = q.w.toDouble()
			out[outOff + 1] = q.x.toDouble()
			out[outOff + 2] = q.y.toDouble()
			out[outOff + 3] = q.z.toDouble()
		}
	}

	internal fun restorePreConstraintSpineRot(slot: Int, bone: Bone) {
		if (!enforceConstraints || !preConstraintSpineLowerSaved) return
		restorePreConstraintSpineLowerRot(slot, bone)
	}

	internal fun restorePreConstraintLowerBodyRotations() {
		if (!enforceConstraints || !preConstraintSpineLowerSaved) return
		preConstraintSpineLowerSaved = false
		restorePreConstraintSpineLowerRot(3, hipBone)
		restorePreConstraintSpineLowerRot(4, leftHipBone)
		restorePreConstraintSpineLowerRot(5, rightHipBone)
		restorePreConstraintSpineLowerRot(6, leftUpperLegBone)
		restorePreConstraintSpineLowerRot(7, rightUpperLegBone)
		restorePreConstraintSpineLowerRot(8, leftLowerLegBone)
		restorePreConstraintSpineLowerRot(9, rightLowerLegBone)
		restorePreConstraintSpineLowerRot(10, leftFootBone)
		restorePreConstraintSpineLowerRot(11, rightFootBone)
	}

	/**
	 * Synchronizes HMD-mode arm/shoulder bones derived from [upperChestBone]
	 * (`left/rightUpperShoulderBone`, untracked `left/rightShoulderBone`, and 6T/7T
	 * fallback arm bones when neither upper nor lower arm tracker is present) after
	 * downstream IK modules mutate [upperChestBone].
	 *
	 * Uses idempotent [Bone.setRotation] with pure world orientation extracted from
	 * [upperChestBone] so non-identity shoulder `rotationOffset` is preserved without
	 * squaring or compounding, and physical shoulder or controller-driven arms are
	 * never overwritten.
	 *
	 * When [restorePreConstraintArms] is true (called from [AnalyticalSmoothSpine]
	 * between Pass-1 and Pass-2 `updateWithConstraints`), any non-overwritten HMD-mode
	 * constrained arm bone whose pre-Pass-1 rotation was saved in [updateBones] is
	 * restored to its unconstrained local rotation so Pass 2 clamps it once against
	 * the final post-spine shoulder frame.
	 */
	internal fun syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms: Boolean = false) {
		val rotOff = upperChestBone.rotationOffset
		val qLocal = upperChestBone.getLocalRotation()
		val qUch = if (rotOff.w == 1f && rotOff.x == 0f && rotOff.y == 0f && rotOff.z == 0f) {
			qLocal
		} else {
			(qLocal * rotOff.inv()).unit()
		}
		val restoreMask = if (restorePreConstraintArms && enforceConstraints && preConstraintArmSavedMask != 0) {
			val m = preConstraintArmSavedMask
			preConstraintArmSavedMask = 0
			m
		} else {
			0
		}

		if (!isTrackingLeftArmFromController) {
			leftUpperShoulderBone.setRotation(qUch)
			if (leftShoulderTracker == null) {
				leftShoulderBone.setRotation(qUch)
			} else if ((restoreMask and (1 shl 0)) != 0) {
				restorePreConstraintArmRot(0, leftShoulderBone)
			}
			if (leftUpperArmTracker == null && leftLowerArmTracker == null) {
				leftUpperArmBone.setRotation(qUch)
				leftElbowTrackerBone.setRotation(qUch)
				leftLowerArmBone.setRotation(qUch)
				if (leftHandTracker == null) {
					leftHandBone.setRotation(qUch)
					leftHandTrackerBone.setRotation(qUch)
				} else if ((restoreMask and (1 shl 3)) != 0) {
					restorePreConstraintArmRot(3, leftHandBone)
				}
			} else {
				if ((restoreMask and (1 shl 1)) != 0) restorePreConstraintArmRot(1, leftUpperArmBone)
				if ((restoreMask and (1 shl 2)) != 0) restorePreConstraintArmRot(2, leftLowerArmBone)
				if ((restoreMask and (1 shl 3)) != 0) restorePreConstraintArmRot(3, leftHandBone)
			}
		}

		if (!isTrackingRightArmFromController) {
			rightUpperShoulderBone.setRotation(qUch)
			if (rightShoulderTracker == null) {
				rightShoulderBone.setRotation(qUch)
			} else if ((restoreMask and (1 shl 4)) != 0) {
				restorePreConstraintArmRot(4, rightShoulderBone)
			}
			if (rightUpperArmTracker == null && rightLowerArmTracker == null) {
				rightUpperArmBone.setRotation(qUch)
				rightElbowTrackerBone.setRotation(qUch)
				rightLowerArmBone.setRotation(qUch)
				if (rightHandTracker == null) {
					rightHandBone.setRotation(qUch)
					rightHandTrackerBone.setRotation(qUch)
				} else if ((restoreMask and (1 shl 7)) != 0) {
					restorePreConstraintArmRot(7, rightHandBone)
				}
			} else {
				if ((restoreMask and (1 shl 5)) != 0) restorePreConstraintArmRot(5, rightUpperArmBone)
				if ((restoreMask and (1 shl 6)) != 0) restorePreConstraintArmRot(6, rightLowerArmBone)
				if ((restoreMask and (1 shl 7)) != 0) restorePreConstraintArmRot(7, rightHandBone)
			}
		}
	}

	/**
	 * Update a finger's 3 bones' transforms
	 */
	private fun updateFingerTransforms(
		handRotation: Quaternion,
		proximalBone: Bone,
		intermediateBone: Bone,
		distalBone: Bone,
		proximalTracker: Tracker?,
		intermediateTracker: Tracker?,
		distalTracker: Tracker?,
	) {
		if (distalTracker == null && intermediateTracker == null && proximalTracker == null) {
			// Set fingers' rotations to the hand's if no finger tracker
			proximalBone.setRotation(handRotation)
			intermediateBone.setRotation(handRotation)
			distalBone.setRotation(handRotation)
		}

		// Note: we use interpQ instead of interpR in order to slerp over 180 degrees.
		// Start of finger
		proximalTracker?.let {
			val fingerRot = if (it.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
				it.trackerDataType == TrackerDataType.FLEX_ANGLE
			) {
				handRotation * it.getRotation()
			} else {
				it.getRotation()
			}

			proximalBone.setRotation(fingerRot)
			if (intermediateTracker == null) intermediateBone.setRotation(handRotation.interpQ(fingerRot, 2.12f))
			if (distalTracker == null) distalBone.setRotation(handRotation.interpQ(fingerRot, 3.03f))
		}
		// Middle of finger
		intermediateTracker?.let {
			val fingerRot = if (it.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
				it.trackerDataType == TrackerDataType.FLEX_ANGLE
			) {
				handRotation * it.getRotation()
			} else {
				it.getRotation()
			}

			if (proximalTracker == null) proximalBone.setRotation(handRotation.interpQ(fingerRot, 0.47f))
			intermediateBone.setRotation(fingerRot)
			if (distalTracker == null) distalBone.setRotation(handRotation.interpQ(fingerRot, 1.43f))
		}
		// Tip of finger
		distalTracker?.let {
			val fingerRot = if (it.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
				it.trackerDataType == TrackerDataType.FLEX_ANGLE
			) {
				handRotation * it.getRotation()
			} else {
				it.getRotation()
			}

			if (proximalTracker == null && intermediateTracker == null) proximalBone.setRotation(handRotation.interpQ(fingerRot, 0.33f))
			if (intermediateTracker == null) intermediateBone.setRotation(handRotation.interpQ(fingerRot, 0.7f))
			distalBone.setRotation(fingerRot)
		}
	}

	/**
	 * Rotates the first Quaternion to match its yaw and roll to the rotation of
	 * the second Quaternion
	 *
	 * @param knee the first Quaternion
	 * @param ankle the second Quaternion
	 * @return the rotated Quaternion
	 */
	private fun extendedKneeYawRoll(knee: Quaternion, ankle: Quaternion): Quaternion {
		val r = knee.inv() * ankle
		val c = Quaternion(r.w, -r.x, 0f, 0f)
		return (knee * r * c).unit()
	}

	/**
	 * Rotates the third Quaternion to match its yaw and roll to the rotation of
	 * the average of the first and second quaternions.
	 *
	 * @param leftKnee the first Quaternion
	 * @param rightKnee the second Quaternion
	 * @param hip the third Quaternion
	 * @return the rotated Quaternion
	 */
	private fun extendedPelvisYawRoll(
		leftKnee: Quaternion,
		rightKnee: Quaternion,
		hip: Quaternion,
	): Quaternion {
		// R = InverseHip * (LeftLeft + RightLeg)
		// C = Quaternion(R.w, -R.x, 0, 0)
		// Pelvis = Hip * R * C
		// normalize(Pelvis)
		val r = hip.inv() * (leftKnee + rightKnee.twinNearest(leftKnee))
		val c = Quaternion(r.w, -r.x, 0f, 0f)
		return (hip * r * c).unit()
	}

	// Update the output trackers
	private fun updateComputedTrackers() {
		preConstraintArmSavedMask = 0
		preConstraintSpineLowerSaved = false
		updateComputedTracker(computedHeadTracker, headTrackerBone)
		updateComputedTracker(computedChestTracker, chestTrackerBone)
		updateComputedTracker(computedHipTracker, hipTrackerBone)
		updateComputedTracker(computedLeftKneeTracker, leftKneeTrackerBone)
		updateComputedTracker(computedRightKneeTracker, rightKneeTrackerBone)
		updateComputedTracker(computedLeftFootTracker, leftFootTrackerBone)
		updateComputedTracker(computedRightFootTracker, rightFootTrackerBone)
		updateComputedTracker(computedLeftElbowTracker, leftElbowTrackerBone)
		updateComputedTracker(computedRightElbowTracker, rightElbowTrackerBone)
		updateComputedTracker(computedLeftHandTracker, leftHandTrackerBone)
		updateComputedTracker(computedRightHandTracker, rightHandTrackerBone)
	}

	private fun updateComputedTracker(computedTracker: Tracker?, trackerBone: Bone) {
		computedTracker?.let {
			it.position = trackerBone.getTailPosition()
			it.setRotation(trackerBone.getGlobalRotation() * trackerBone.rotationOffset.inv())
			it.dataTick()
			it.updateDerivedVelocity()
		}
	}

	// Skeleton Config toggles
	fun updateToggleState(configToggle: SkeletonConfigToggles, newValue: Boolean) {
		when (configToggle) {
			SkeletonConfigToggles.EXTENDED_SPINE_MODEL -> extendedSpineModel = newValue

			SkeletonConfigToggles.EXTENDED_PELVIS_MODEL -> extendedPelvisModel = newValue

			SkeletonConfigToggles.EXTENDED_KNEE_MODEL -> extendedKneeModel = newValue

			SkeletonConfigToggles.FORCE_ARMS_FROM_HMD -> {
				forceArmsFromHMD = newValue
				assembleSkeletonArms(true) // Rebuilds the arm skeleton nodes attachments
				computeDependentArmOffsets() // Refresh node offsets for arms
			}

			SkeletonConfigToggles.SKATING_CORRECTION -> legTweaks.setSkatingCorrectionEnabled(newValue)

			SkeletonConfigToggles.FLOOR_CLIP -> legTweaks.setFloorClipEnabled(newValue)

			SkeletonConfigToggles.TOE_SNAP -> legTweaks.toeSnapEnabled = newValue

			SkeletonConfigToggles.FOOT_PLANT -> legTweaks.footPlantEnabled = newValue

			SkeletonConfigToggles.SELF_LOCALIZATION -> localizer.setEnabled(newValue)

			SkeletonConfigToggles.USE_POSITION -> ikSolver.enabled = newValue

			SkeletonConfigToggles.ENFORCE_CONSTRAINTS -> enforceConstraints = newValue

			SkeletonConfigToggles.CORRECT_CONSTRAINTS -> correctConstraints = newValue
		}
	}

	// Skeleton Config ratios
	fun updateValueState(configValue: SkeletonConfigValues, newValue: Float) {
		when (configValue) {
			SkeletonConfigValues.WAIST_FROM_CHEST_HIP_AVERAGING -> waistFromChestHipAveraging = newValue
			SkeletonConfigValues.WAIST_FROM_CHEST_LEGS_AVERAGING -> waistFromChestLegsAveraging = newValue
			SkeletonConfigValues.HIP_FROM_CHEST_LEGS_AVERAGING -> hipFromChestLegsAveraging = newValue
			SkeletonConfigValues.HIP_FROM_WAIST_LEGS_AVERAGING -> hipFromWaistLegsAveraging = newValue
			SkeletonConfigValues.HIP_LEGS_AVERAGING -> hipLegsAveraging = newValue
			SkeletonConfigValues.KNEE_TRACKER_ANKLE_AVERAGING -> kneeTrackerAnkleAveraging = newValue
			SkeletonConfigValues.KNEE_ANKLE_AVERAGING -> kneeAnkleAveraging = newValue
		}
	}

	// Skeleton Config bone lengths
	fun updateNodeOffset(boneType: BoneType, offset: Vector3) {
		var transOffset = offset

		// If no head position, headShift and neckLength = 0
		if ((boneType == BoneType.HEAD || boneType == BoneType.NECK) && (headTracker == null || !(headTracker!!.hasPosition && headTracker!!.hasRotation))) {
			transOffset = NULL
		}
		// If trackingArmFromController, reverse
		if (((boneType == BoneType.LEFT_LOWER_ARM || boneType == BoneType.LEFT_HAND) && isTrackingLeftArmFromController) ||
			(
				(boneType == BoneType.RIGHT_LOWER_ARM || boneType == BoneType.RIGHT_HAND) &&
					isTrackingRightArmFromController
				)
		) {
			transOffset = -transOffset
		}

		// Compute bone rotation
		val rotOffset = if (transOffset.len() > 0f) {
			if (transOffset.unit().y == 1f) {
				I
			} else {
				fromTo(NEG_Y, transOffset)
			}
		} else {
			IDENTITY
		}

		// Get the bone
		val bone = getBone(boneType)

		// Update bone length
		bone.length = transOffset.len()

		// Set bone rotation offset
		bone.rotationOffset = rotOffset
	}

	private fun computeDependentArmOffsets() {
		humanPoseManager.computeNodeOffset(BoneType.LEFT_LOWER_ARM)
		humanPoseManager.computeNodeOffset(BoneType.RIGHT_LOWER_ARM)
		humanPoseManager.computeNodeOffset(BoneType.LEFT_HAND)
		humanPoseManager.computeNodeOffset(BoneType.RIGHT_HAND)
	}

	fun getBone(bone: BoneType): Bone = when (bone) {
		BoneType.HEAD -> headBone
		BoneType.HEAD_TRACKER -> headTrackerBone
		BoneType.NECK -> neckBone
		BoneType.UPPER_CHEST -> upperChestBone
		BoneType.CHEST_TRACKER -> chestTrackerBone
		BoneType.CHEST -> chestBone
		BoneType.WAIST -> waistBone
		BoneType.HIP -> hipBone
		BoneType.HIP_TRACKER -> hipTrackerBone
		BoneType.LEFT_HIP -> leftHipBone
		BoneType.RIGHT_HIP -> rightHipBone
		BoneType.LEFT_UPPER_LEG -> leftUpperLegBone
		BoneType.RIGHT_UPPER_LEG -> rightUpperLegBone
		BoneType.LEFT_KNEE_TRACKER -> leftKneeTrackerBone
		BoneType.RIGHT_KNEE_TRACKER -> rightKneeTrackerBone
		BoneType.LEFT_LOWER_LEG -> leftLowerLegBone
		BoneType.RIGHT_LOWER_LEG -> rightLowerLegBone
		BoneType.LEFT_FOOT -> leftFootBone
		BoneType.RIGHT_FOOT -> rightFootBone
		BoneType.LEFT_FOOT_TRACKER -> leftFootTrackerBone
		BoneType.RIGHT_FOOT_TRACKER -> rightFootTrackerBone
		BoneType.LEFT_UPPER_SHOULDER -> leftUpperShoulderBone
		BoneType.RIGHT_UPPER_SHOULDER -> rightUpperShoulderBone
		BoneType.LEFT_SHOULDER -> leftShoulderBone
		BoneType.RIGHT_SHOULDER -> rightShoulderBone
		BoneType.LEFT_UPPER_ARM -> leftUpperArmBone
		BoneType.RIGHT_UPPER_ARM -> rightUpperArmBone
		BoneType.LEFT_ELBOW_TRACKER -> leftElbowTrackerBone
		BoneType.RIGHT_ELBOW_TRACKER -> rightElbowTrackerBone
		BoneType.LEFT_LOWER_ARM -> leftLowerArmBone
		BoneType.RIGHT_LOWER_ARM -> rightLowerArmBone
		BoneType.LEFT_HAND -> leftHandBone
		BoneType.RIGHT_HAND -> rightHandBone
		BoneType.LEFT_HAND_TRACKER -> leftHandTrackerBone
		BoneType.RIGHT_HAND_TRACKER -> rightHandTrackerBone
		BoneType.LEFT_THUMB_METACARPAL -> leftThumbMetacarpalBone
		BoneType.LEFT_THUMB_PROXIMAL -> leftThumbProximalBone
		BoneType.LEFT_THUMB_DISTAL -> leftThumbDistalBone
		BoneType.LEFT_INDEX_PROXIMAL -> leftIndexProximalBone
		BoneType.LEFT_INDEX_INTERMEDIATE -> leftIndexIntermediateBone
		BoneType.LEFT_INDEX_DISTAL -> leftIndexDistalBone
		BoneType.LEFT_MIDDLE_PROXIMAL -> leftMiddleProximalBone
		BoneType.LEFT_MIDDLE_INTERMEDIATE -> leftMiddleIntermediateBone
		BoneType.LEFT_MIDDLE_DISTAL -> leftMiddleDistalBone
		BoneType.LEFT_RING_PROXIMAL -> leftRingProximalBone
		BoneType.LEFT_RING_INTERMEDIATE -> leftRingIntermediateBone
		BoneType.LEFT_RING_DISTAL -> leftRingDistalBone
		BoneType.LEFT_LITTLE_PROXIMAL -> leftLittleProximalBone
		BoneType.LEFT_LITTLE_INTERMEDIATE -> leftLittleIntermediateBone
		BoneType.LEFT_LITTLE_DISTAL -> leftLittleDistalBone
		BoneType.RIGHT_THUMB_METACARPAL -> rightThumbMetacarpalBone
		BoneType.RIGHT_THUMB_PROXIMAL -> rightThumbProximalBone
		BoneType.RIGHT_THUMB_DISTAL -> rightThumbDistalBone
		BoneType.RIGHT_INDEX_PROXIMAL -> rightIndexProximalBone
		BoneType.RIGHT_INDEX_INTERMEDIATE -> rightIndexIntermediateBone
		BoneType.RIGHT_INDEX_DISTAL -> rightIndexDistalBone
		BoneType.RIGHT_MIDDLE_PROXIMAL -> rightMiddleProximalBone
		BoneType.RIGHT_MIDDLE_INTERMEDIATE -> rightMiddleIntermediateBone
		BoneType.RIGHT_MIDDLE_DISTAL -> rightMiddleDistalBone
		BoneType.RIGHT_RING_PROXIMAL -> rightRingProximalBone
		BoneType.RIGHT_RING_INTERMEDIATE -> rightRingIntermediateBone
		BoneType.RIGHT_RING_DISTAL -> rightRingDistalBone
		BoneType.RIGHT_LITTLE_PROXIMAL -> rightLittleProximalBone
		BoneType.RIGHT_LITTLE_INTERMEDIATE -> rightLittleIntermediateBone
		BoneType.RIGHT_LITTLE_DISTAL -> rightLittleDistalBone
	}

	private fun getTrackerForBone(bone: BoneType?): Tracker? = when (bone) {
		BoneType.HEAD -> headTracker
		BoneType.NECK -> neckTracker
		BoneType.UPPER_CHEST -> upperChestTracker
		BoneType.CHEST -> chestTracker
		BoneType.WAIST -> waistTracker
		BoneType.HIP -> hipTracker
		BoneType.LEFT_UPPER_LEG -> leftUpperLegTracker
		BoneType.RIGHT_UPPER_LEG -> rightUpperLegTracker
		BoneType.LEFT_LOWER_LEG -> leftLowerLegTracker
		BoneType.RIGHT_LOWER_LEG -> rightLowerLegTracker
		BoneType.LEFT_FOOT -> leftFootTracker
		BoneType.RIGHT_FOOT -> rightFootTracker
		BoneType.LEFT_SHOULDER -> leftShoulderTracker
		BoneType.RIGHT_SHOULDER -> rightShoulderTracker
		BoneType.LEFT_UPPER_ARM -> leftUpperArmTracker
		BoneType.RIGHT_UPPER_ARM -> rightUpperArmTracker
		BoneType.LEFT_LOWER_ARM -> leftLowerArmTracker
		BoneType.RIGHT_LOWER_ARM -> rightLowerArmTracker
		BoneType.LEFT_HAND -> leftHandTracker
		BoneType.RIGHT_HAND -> rightHandTracker
		else -> null
	}

	/**
	 * Returns an array of all the non-tracker bones.
	 */
	val allHumanBones: Array<Bone>
		get() = arrayOf(
			headBone,
			neckBone,
			upperChestBone,
			chestBone,
			waistBone,
			hipBone,
			leftHipBone,
			rightHipBone,
			leftUpperLegBone,
			rightUpperLegBone,
			leftLowerLegBone,
			rightLowerLegBone,
			leftFootBone,
			rightFootBone,
			leftUpperShoulderBone,
			rightUpperShoulderBone,
			leftShoulderBone,
			rightShoulderBone,
			leftUpperArmBone,
			rightUpperArmBone,
			leftLowerArmBone,
			rightLowerArmBone,
			leftHandBone,
			rightHandBone,
			leftThumbMetacarpalBone,
			leftThumbProximalBone,
			leftThumbDistalBone,
			leftIndexProximalBone,
			leftIndexIntermediateBone,
			leftIndexDistalBone,
			leftMiddleProximalBone,
			leftMiddleIntermediateBone,
			leftMiddleDistalBone,
			leftRingProximalBone,
			leftRingIntermediateBone,
			leftRingDistalBone,
			leftLittleProximalBone,
			leftLittleIntermediateBone,
			leftLittleDistalBone,
			rightThumbMetacarpalBone,
			rightThumbProximalBone,
			rightThumbDistalBone,
			rightIndexProximalBone,
			rightIndexIntermediateBone,
			rightIndexDistalBone,
			rightMiddleProximalBone,
			rightMiddleIntermediateBone,
			rightMiddleDistalBone,
			rightRingProximalBone,
			rightRingIntermediateBone,
			rightRingDistalBone,
			rightLittleProximalBone,
			rightLittleIntermediateBone,
			rightLittleDistalBone,
		)

	/**
	 * Returns all the arm bones, tracker or not.
	 */
	private val allArmBones: Array<Bone>
		get() = arrayOf(
			leftUpperShoulderBone,
			rightUpperShoulderBone,
			leftShoulderBone,
			rightShoulderBone,
			leftUpperArmBone,
			rightUpperArmBone,
			leftElbowTrackerBone,
			rightElbowTrackerBone,
			leftLowerArmBone,
			rightLowerArmBone,
			leftHandBone,
			rightHandBone,
			leftHandTrackerBone,
			rightHandTrackerBone,
			leftThumbMetacarpalBone,
			leftThumbProximalBone,
			leftThumbDistalBone,
			leftIndexProximalBone,
			leftIndexIntermediateBone,
			leftIndexDistalBone,
			leftMiddleProximalBone,
			leftMiddleIntermediateBone,
			leftMiddleDistalBone,
			leftRingProximalBone,
			leftRingIntermediateBone,
			leftRingDistalBone,
			leftLittleProximalBone,
			leftLittleIntermediateBone,
			leftLittleDistalBone,
			rightThumbMetacarpalBone,
			rightThumbProximalBone,
			rightThumbDistalBone,
			rightIndexProximalBone,
			rightIndexIntermediateBone,
			rightIndexDistalBone,
			rightMiddleProximalBone,
			rightMiddleIntermediateBone,
			rightMiddleDistalBone,
			rightRingProximalBone,
			rightRingIntermediateBone,
			rightRingDistalBone,
			rightLittleProximalBone,
			rightLittleIntermediateBone,
			rightLittleDistalBone,
		)

	val hmdHeight: Float
		get() = headTracker?.position?.y ?: 0f

	/**
	 * Runs checks to know if we should (and are) performing the tracking of the
	 * left arm from the controller.
	 *
	 * @return a bool telling us if we are tracking the left arm from the
	 * controller or not.
	 */
	val isTrackingLeftArmFromController: Boolean
		get() = leftHandTracker != null && leftHandTracker!!.hasPosition && leftHandTracker!!.status.sendData && !forceArmsFromHMD

	/**
	 * Runs checks to know if we should (and are) performing the tracking of the
	 * right arm from the controller.
	 *
	 * @return a bool telling us if we are tracking the right arm from the
	 * controller or not.
	 */
	val isTrackingRightArmFromController: Boolean
		get() = rightHandTracker != null && rightHandTracker!!.hasPosition && rightHandTracker!!.status.sendData && !forceArmsFromHMD

	val trackersToReset: List<Tracker?>
		get() = listOf(
			neckTracker,
			upperChestTracker,
			chestTracker,
			waistTracker,
			hipTracker,
			leftUpperLegTracker,
			leftLowerLegTracker,
			leftFootTracker,
			rightUpperLegTracker,
			rightLowerLegTracker,
			rightFootTracker,
			leftLowerArmTracker,
			rightLowerArmTracker,
			leftUpperArmTracker,
			rightUpperArmTracker,
			leftHandTracker,
			rightHandTracker,
			leftShoulderTracker,
			rightShoulderTracker,
			leftThumbMetacarpalTracker,
			leftThumbProximalTracker,
			leftThumbDistalTracker,
			leftIndexProximalTracker,
			leftIndexIntermediateTracker,
			leftIndexDistalTracker,
			leftMiddleProximalTracker,
			leftMiddleIntermediateTracker,
			leftMiddleDistalTracker,
			leftRingProximalTracker,
			leftRingIntermediateTracker,
			leftRingDistalTracker,
			leftLittleProximalTracker,
			leftLittleIntermediateTracker,
			leftLittleDistalTracker,
			rightThumbMetacarpalTracker,
			rightThumbProximalTracker,
			rightThumbDistalTracker,
			rightIndexProximalTracker,
			rightIndexIntermediateTracker,
			rightIndexDistalTracker,
			rightMiddleProximalTracker,
			rightMiddleIntermediateTracker,
			rightMiddleDistalTracker,
			rightRingProximalTracker,
			rightRingIntermediateTracker,
			rightRingDistalTracker,
			rightLittleProximalTracker,
			rightLittleIntermediateTracker,
			rightLittleDistalTracker,
		)

	@JvmOverloads
	fun resetTrackersFull(resetSourceName: String?, bodyParts: List<Int> = ArrayList()) {
		humanPoseManager.server?.serverGuards?.onFullReset()

		var referenceRotation = IDENTITY
		headTracker?.let {
			if (bodyParts.isEmpty() || bodyParts.contains(BodyPart.HEAD)) {
				// Always reset the head (ifs in resetsHandler)
				it.resetsHandler.resetFull(referenceRotation)
			}
			referenceRotation = it.getRotation()
		}

		// Resets all axes of the trackers with the HMD as reference.
		for (tracker in trackersToReset) {
			// Only reset if tracker is live and allows reset
			if (tracker != null && tracker.status.sendData && (tracker.allowReset || tracker.isHmd) && (bodyParts.isEmpty() || bodyParts.contains(tracker.trackerPosition?.bodyPart))) {
				tracker.resetsHandler.resetFull(referenceRotation)
			}
		}

		// Tell floorclip to reset its floor level on the next update
		// of the computed trackers
		if (!localizer.getEnabled()) {
			legTweaks.resetFloorLevel()
		}
		ikHeadingManager.onFullReset()
		highRateRecorder.onResetEvent("full", resetSourceName)
		legTweaks.resetBuffer()
		localizer.reset()
		ikSolver.resetOffsets()
		LogManager.info("[HumanSkeleton] Reset: full ($resetSourceName)")
	}

	@VRServerThread
	@JvmOverloads
	fun resetTrackersYaw(resetSourceName: String?, bodyParts: List<Int> = TrackerUtils.allBodyPartsButFingers) {
		// Resets the yaw of the trackers with the head as reference.
		var referenceRotation = IDENTITY
		headTracker?.let {
			if (bodyParts.isEmpty() || bodyParts.contains(BodyPart.HEAD)) {
				// Only reset if head allowReset and isn't computed
				if (it.allowReset && !it.isComputed) {
					it.resetsHandler.resetYaw(referenceRotation)
				}
			}
			referenceRotation = it.getRotation()
		}
		val calMode = ikHeadingManager.isSharkMountingCalibrated()
		for (tracker in trackersToReset) {
			// Only reset if tracker is live and allowReset
			if (tracker != null && tracker.status.sendData && tracker.allowReset && (bodyParts.isEmpty() || bodyParts.contains(tracker.trackerPosition?.bodyPart))) {
				val extraYaw = if (calMode) ikHeadingManager.getOnlineMountYawResetOffsetRad(tracker) else 0f
				tracker.resetsHandler.resetYaw(referenceRotation, extraYaw)
			}
		}
		ikHeadingManager.onYawReset()
		highRateRecorder.onResetEvent("yaw", resetSourceName)
		legTweaks.resetBuffer()
		LogManager.info("[HumanSkeleton] Reset: yaw ($resetSourceName)")
	}

	/**
	 * if bodyParts is empty, this resets mounting for all trackers.
	 * Keep in mind TrackerResetsHandler.kt has some logic as well for which trackers get reset (feet)
	 */
	@VRServerThread
	@JvmOverloads
	fun resetTrackersMounting(resetSourceName: String?, bodyParts: List<Int>) {
		val trackersToReset = trackersToReset

		// TODO: PLEASE rewrite this handling at some point in the future... This is so
		//  hacky!! Surely there's a better way to check reset status - Butterscotch
		// If there's a server present (required for status) and any live tracker reports a
		// non-zero reset status (indicates reset required), then block mounting reset,
		// as it requires a full reset first
		if (humanPoseManager.server != null && trackersToReset.any { it != null && it.status.sendData && it.needReset }) {
			LogManager.info("[HumanSkeleton] Reset: mounting ($resetSourceName) failed, reset required")
			return
		}

		// Resets the mounting orientation of the trackers with the HMD as reference.
		var referenceRotation = IDENTITY
		headTracker?.let {
			if (bodyParts.isEmpty() || bodyParts.contains(BodyPart.HEAD)) {
				// Only reset if head allowMounting or is computed non-HMD/non-HEAD
				if (it.allowMounting || (it.isComputed && !it.isHmd && it.trackerPosition != TrackerPosition.HEAD)) {
					it.resetsHandler.resetMounting(referenceRotation)
				}
			}
			referenceRotation = it.getRotation()
		}

		var anySharkTrackerMounted = false
		for (tracker in trackersToReset) {
			// Only reset if tracker is live and needsMounting
			val bodyPart = tracker?.trackerPosition?.bodyPart
			if (tracker != null && tracker.status.sendData && tracker.allowMounting && (bodyParts.isEmpty() || bodyParts.contains(bodyPart))) {
				tracker.resetsHandler.resetMounting(referenceRotation)
				if (bodyPart != null && isSharkBodyPart(bodyPart)) {
					anySharkTrackerMounted = true
				}
			}
		}
		if (anySharkTrackerMounted) {
			ikHeadingManager.onMountingReset(yawResetIncluded = false)
		}
		highRateRecorder.onResetEvent("mounting", resetSourceName)
		legTweaks.resetBuffer()
		localizer.reset()

		if (humanPoseManager.server != null) {
			humanPoseManager.server.configManager.vrConfig.resetsConfig.lastMountingMethod =
				MountingMethods.AUTOMATIC
			if (!humanPoseManager.server.trackingChecklistManager.resetMountingCompleted) {
				humanPoseManager.server.trackingChecklistManager.resetMountingCompleted = bodyParts.any { it ->
					val defaultParts = if (humanPoseManager.server.configManager.vrConfig.resetsConfig.resetMountingFeet) {
						TrackerUtils.allBodyPartsButFingers
					} else {
						TrackerUtils.allBodyPartsButFingersAndFeets
					}

					return@any defaultParts.contains(it)
				}
			}
			if (!humanPoseManager.server.trackingChecklistManager.feetResetMountingCompleted) {
				humanPoseManager.server.trackingChecklistManager.feetResetMountingCompleted = bodyParts.any { TrackerUtils.feetsBodyParts.contains(it) }
			}
			humanPoseManager.server.configManager.saveConfig()
		}

		LogManager.info("[HumanSkeleton] Reset: mounting ($resetSourceName)")
	}

	private fun isSharkBodyPart(bodyPart: Int): Boolean = when (bodyPart) {
		BodyPart.HIP,
		BodyPart.WAIST,
		BodyPart.CHEST,
		BodyPart.UPPER_CHEST,
		BodyPart.LEFT_UPPER_LEG,
		BodyPart.RIGHT_UPPER_LEG,
		BodyPart.LEFT_LOWER_LEG,
		BodyPart.RIGHT_LOWER_LEG,
		BodyPart.LEFT_UPPER_ARM,
		BodyPart.RIGHT_UPPER_ARM,
		-> true

		else -> false
	}

	@VRServerThread
	fun clearTrackersMounting(resetSourceName: String?) {
		headTracker?.let {
			if (it.allowMounting) it.resetsHandler.clearMounting()
		}
		for (tracker in trackersToReset) {
			if (tracker != null &&
				tracker.allowMounting
			) {
				tracker.resetsHandler.clearMounting()
			}
		}
		legTweaks.resetBuffer()
		ikHeadingManager.onMountingReset(yawResetIncluded = false)
		highRateRecorder.onResetEvent("mounting", resetSourceName ?: "ClearMounting")
		LogManager.info("[HumanSkeleton] Clear: mounting ($resetSourceName)")

		if (humanPoseManager.server != null) {
			humanPoseManager.server.trackingChecklistManager.resetMountingCompleted = false
			humanPoseManager.server.trackingChecklistManager.feetResetMountingCompleted = false
			humanPoseManager.server.configManager.saveConfig()
		}
	}

	fun updateTapDetectionConfig() {
		tapDetectionManager?.refresh()
	}

	fun updateLegTweaksConfig() {
		legTweaks.updateConfig()
	}

	/**
	 * Does not save to config
	 */
	fun setLegTweaksStateTemp(
		skatingCorrection: Boolean,
		floorClip: Boolean,
		toeSnap: Boolean,
		footPlant: Boolean,
	) {
		legTweaks.setSkatingCorrectionEnabled(skatingCorrection)
		legTweaks.setFloorClipEnabled(floorClip)
		legTweaks.toeSnapEnabled = toeSnap
		legTweaks.footPlantEnabled = footPlant
	}

	/**
	 * Resets to config values
	 */
	fun clearLegTweaksStateTemp(
		skatingCorrection: Boolean,
		floorClip: Boolean,
		toeSnap: Boolean,
		footPlant: Boolean,
	) {
		// only reset the true values as they are a mask for what to reset
		if (skatingCorrection) {
			legTweaks
				.setSkatingCorrectionEnabled(
					humanPoseManager.getToggle(SkeletonConfigToggles.SKATING_CORRECTION),
				)
		}
		if (floorClip) {
			legTweaks
				.setFloorClipEnabled(humanPoseManager.getToggle(SkeletonConfigToggles.FLOOR_CLIP))
		}
		if (toeSnap) legTweaks.toeSnapEnabled = humanPoseManager.getToggle(SkeletonConfigToggles.TOE_SNAP)
		if (footPlant) legTweaks.footPlantEnabled = humanPoseManager.getToggle(SkeletonConfigToggles.FOOT_PLANT)
	}

	val legTweaksState: BooleanArray
		get() {
			val state = BooleanArray(4)
			state[0] = legTweaks.floorClipEnabled
			state[1] = legTweaks.skatingCorrectionEnabled
			state[2] = legTweaks.toeSnapEnabled
			state[3] = legTweaks.footPlantEnabled
			return state
		}

	/**
	 * Master enable/disable of all leg tweaks (for Autobone)
	 */
	@VRServerThread
	fun setLegTweaksEnabled(value: Boolean) {
		legTweaks.enabled = value
		ikHeadingManager.setPausedForAutoBone(!value)
	}

	/**
	 * enable/disable IK solver (for Autobone)
	 */
	@VRServerThread
	fun setIKSolverEnabled(value: Boolean) {
		ikSolver.enabled = value
	}

	@VRServerThread
	fun setFloorclipEnabled(value: Boolean) {
		humanPoseManager.setToggle(SkeletonConfigToggles.FLOOR_CLIP, value)
	}

	@VRServerThread
	fun setSkatingCorrectionEnabled(value: Boolean) {
		humanPoseManager.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, value)
	}

	fun getPauseTracking(): Boolean = pauseTracking

	fun setPauseTracking(pauseTracking: Boolean, sourceName: String?) {
		if (pauseTracking && !this.pauseTracking) {
			ikHeadingManager.onPauseTracking()
		} else if (!pauseTracking && this.pauseTracking) {
			// If unpausing tracking, clear the legtweaks buffer and high-disturbance tracker filter state
			legTweaks.resetBuffer()
			ikHeadingManager.onUnpauseTracking()
		}
		this.pauseTracking = pauseTracking
		LogManager.info("[HumanSkeleton] ${if (pauseTracking) "Pause" else "Unpause"} tracking ($sourceName)")
		// Report the new state of tracking pause
		humanPoseManager.trackingPauseHandler.sendTrackingPauseState(pauseTracking)
	}

	fun togglePauseTracking(sourceName: String?): Boolean {
		val newState = !pauseTracking
		setPauseTracking(newState, sourceName)
		return newState
	}
}

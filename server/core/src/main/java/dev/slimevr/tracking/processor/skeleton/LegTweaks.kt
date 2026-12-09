package dev.slimevr.tracking.processor.skeleton

import com.jme3.math.FastMath
import dev.slimevr.config.LegTweaksConfig
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.*

class LegTweaks(private val skeleton: HumanSkeleton) {
	/**
	 * here is an explanation of each parameter that may need explaining
	 * STANDING_CUTOFF_VERTICAL is the percentage the hip has to be below its
	 * position at calibration to register as the user not standing
	 * MAX_DISENGAGEMENT_OFFSET is how much the floor will be shifted to allow
	 * an offset to happen smoothly DYNAMIC_DISPLACEMENT_CUTOFF is the percent
	 * of downwards rotation that can contribute to dynamic displacement
	 * MAX_DYNAMIC_DISPLACEMENT is the max amount the floor will be moved up to
	 * account for the foot rotating downward and needing to be put higher to
	 * avoid clipping in the game world MIN_ACCEPTABLE_ERROR and
	 * MAX_ACCEPTABLE_ERROR Defines the distance where CORRECTION_WEIGHT_MIN and
	 * CORRECTION_WEIGHT_MAX are calculating a percent of velocity to correct
	 * rather than using the min or max FLOOR_CALIBRATION_OFFSET is the amount
	 * the floor plane is shifted up. This can help the feet from floating
	 * slightly above the ground
	 */

	companion object {
		// clip correction
		const val DYNAMIC_DISPLACEMENT_CUTOFF = 1.0f
		const val FLOOR_CALIBRATION_OFFSET = 0.0025f

		// skating correction
		private const val MIN_ACCEPTABLE_ERROR = 0.01f
		private const val MAX_ACCEPTABLE_ERROR = 0.05f
		private const val CORRECTION_WEIGHT_MIN = 0.55f
		private const val CORRECTION_WEIGHT_MAX = 0.70f
		private const val CONTINUOUS_CORRECTION_DIST = 0.5f
		private const val CONTINUOUS_CORRECTION_WARMUP = 175

		// knee / hip correction
		private const val KNEE_CORRECTION_WEIGHT = 0.00f
		private const val KNEE_LATERAL_WEIGHT = 0.8f
		private const val WAIST_PUSH_WEIGHT = 0.2f

		// COM calculation
		private const val HEAD_MASS = 0.0827f
		private const val THORAX_MASS = 0.1870f
		private const val ABDOMEN_MASS = 0.1320f
		private const val PELVIS_MASS = 0.1530f
		private const val THIGH_MASS = 0.1122f
		private const val LEG_AND_FOOT_MASS = 0.0620f
		private const val UPPER_ARM_MASS = 0.0263f
		private const val FOREARM_AND_HAND_MASS = 0.0224f

		// rotation correction
		private const val ROTATION_CORRECTION_VERTICAL = 0.1f
		private const val MAXIMUM_CORRECTION_ANGLE = 0.4f
		private const val MAXIMUM_CORRECTION_ANGLE_DELTA = 0.7f
		private const val MAXIMUM_TOE_DOWN_ANGLE = 0.8f
		private const val TOE_SNAP_COOLDOWN = 3.0f
		private const val MIN_DISTANCE_FOR_PLANT = 0.025f
		private const val MAX_DISTANCE_FOR_PLANT = 0.075f

		// misc
		const val NEARLY_ZERO = 0.001f
		private const val STANDING_CUTOFF_VERTICAL = 0.65f
		private const val MAX_DISENGAGEMENT_OFFSET = 0.30f
		private const val DEFAULT_ARM_DISTANCE = 0.15f
		private const val MAX_CORRECTION_STRENGTH_DELTA = 1.0f

		// posture disengagement thresholds & smooth transition rates (s)
		private const val CHAIR_MAX_THIGH_UP_Y = 0.42f
		private const val CHAIR_MAX_HIP_RATIO = 0.65f
		private const val CROSS_MIN_THIGH_UP_Y = 0.40f
		private const val CROSS_MIN_SHIN_UP_Y = 0.58f
		private const val CROSS_FOOT_LIFT_M = 0.12f
		private const val KNEEL_MAX_SHIN_UP_Y = 0.35f
		private const val KNEEL_MAX_HIP_RATIO = 0.82f
		private const val LIE_MAX_TORSO_UP_Y = 0.55f
		private const val LIE_MAX_HIP_RATIO = 0.75f
		private const val LIE_MAX_SHIN_UP_Y = 0.45f
		private const val MIN_CALIBRATED_HIP_DIST_M = 0.10f
		private const val POSTURE_DISENGAGE_TAU_S = 0.25f
		private const val POSTURE_REENGAGE_TAU_S = 0.25f
		private const val POSTURE_ACTIVE_THRESH = 0.50f

		// mid-session floor-jump recovery thresholds (standing-only + live non-table HMD gated)
		private const val FLOOR_JUMP_MIN_DIFF_M = 0.25f
		private const val FLOOR_AUTO_REFINE_DIFF_M = 0.015f
		private const val FLOOR_JUMP_DWELL_S = 1.5f
		private const val FLOOR_BASELINE_WARMUP_S = 0.5f
		private const val FLOOR_BASELINE_EMA_TAU_S = 2.0f
		private const val FLOOR_JUMP_TARGET_TOL_M = 0.12f
		private const val FLOOR_JUMP_BRIEF_SWAY_S = 0.25f
		private const val FLOOR_FOOT_SPREAD_MAX_M = 0.06f
		private const val FLOOR_STRICT_SPREAD_MAX_M = 0.12f
		private const val HMD_TABLE_DISP_M = 0.025f
		private const val HMD_TABLE_ANG_DEG = 2.0f
		private const val HMD_TABLE_MIN_STILL_S = 0.40f
		private const val BODY_ROT_WHILE_HMD_FROZEN_DEG = 10.0f
		private const val BODY_TURN_DECAY_DEG_S = 3.0f
		private const val BODY_TURN_CAP_DEG = 24.0f
		private const val BODY_STEP_SLEW_CAP_DEG_S = 360.0f
		private const val RAD_TO_DEG = 180.0 / PI
	}

	// state variables
	var floorLevel = 0f
		private set
	private var hipToFloorDist = 0f
	private var currentDisengagementOffset = 0.0f
	private var footLength = 0.0f
	private var currentCorrectionStrength = 0.3f // default value

	private var initialized = true
	var enabled = true // master switch

	private var alwaysUseFloorclip = false
	var floorClipEnabled = false
		private set
	var skatingCorrectionEnabled = false
		private set
	var toeSnapEnabled = false
	var footPlantEnabled = false
	private var active = false
	private var standingBlend = 1.0f
	private var prevStandingBlend = 1.0f
	private var lastPostureTickNs = 0L
	private var stepDtOverrideS = -1.0f
	private var leftFramesLocked = 0
	private var rightFramesLocked = 0
	private var leftFramesUnlocked = 0
	private var rightFramesUnlocked = 0
	private var leftToeAngle = 0.0f
	private var leftToeTouched = false
	private var rightToeAngle = 0.0f
	private var rightToeTouched = false
	private var localizerMode = false

	// mid-session floor-jump monitor & HMD-vs-body table anchor (zero-allocation primitives)
	private var lastFloorMonTickNs = 0L
	private var hasMotionAnchor = false
	private var refHmdX = 0.0f
	private var refHmdY = 0.0f
	private var refHmdZ = 0.0f
	private var refHmdQx = 0.0f
	private var refHmdQy = 0.0f
	private var refHmdQz = 0.0f
	private var refHmdQw = 1.0f
	private var prevTorsoChestQx = 0.0f
	private var prevTorsoChestQy = 0.0f
	private var prevTorsoChestQz = 0.0f
	private var prevTorsoChestQw = 1.0f
	private var prevTorsoHipQx = 0.0f
	private var prevTorsoHipQy = 0.0f
	private var prevTorsoHipQz = 0.0f
	private var prevTorsoHipQw = 1.0f
	private var hmdTableStillS = 0.0f
	private var bodyTurnWhileHmdFrozenDeg = 0.0f
	private var hasUprightFootBaseline = false
	private var prevUprightFootY = 0.0f
	private var uprightBaselineWarmupS = 0.0f
	private var downBaselineHoldS = 0.0f
	private var floorLevelAutoRecovered = false
	private var floorStepDwellS = 0.0f
	private var floorStepNonVeryS = 0.0f
	private var floorStepSumY = 0.0f
	private var floorStepCount = 0

	// config
	private var config: LegTweaksConfig? = null

	// leg data
	private var leftFootPosition = Vector3.NULL
	private var rightFootPosition = Vector3.NULL
	private var leftKneePosition = Vector3.NULL
	private var rightKneePosition = Vector3.NULL
	private var hipPosition = Vector3.NULL
	private var leftFootRotation = Quaternion.IDENTITY
	private var rightFootRotation = Quaternion.IDENTITY

	private var leftFootAcceleration = Vector3.NULL
	private var rightFootAcceleration = Vector3.NULL
	private var leftLowerLegAcceleration = Vector3.NULL
	private var rightLowerLegAcceleration = Vector3.NULL

	// buffer for holding previous frames of data
	var bufferHead = LegTweaksBuffer()
		private set
	private var bufferInvalid = true

	constructor(skeleton: HumanSkeleton, config: LegTweaksConfig) : this(skeleton) {
		this.config = config
		updateConfig()
	}

	private fun resetFloorStepDwell() {
		floorStepDwellS = 0.0f
		floorStepNonVeryS = 0.0f
		floorStepSumY = 0.0f
		floorStepCount = 0
	}

	private fun resetFloorRecoveryTracking() {
		hasMotionAnchor = false
		hmdTableStillS = 0.0f
		bodyTurnWhileHmdFrozenDeg = 0.0f
		uprightBaselineWarmupS = 0.0f
		downBaselineHoldS = 0.0f
		resetFloorStepDwell()
	}

	private fun resetFloorMonitorState() {
		lastFloorMonTickNs = 0L
		refHmdX = 0.0f
		refHmdY = 0.0f
		refHmdZ = 0.0f
		refHmdQx = 0.0f
		refHmdQy = 0.0f
		refHmdQz = 0.0f
		refHmdQw = 1.0f
		prevTorsoChestQx = 0.0f
		prevTorsoChestQy = 0.0f
		prevTorsoChestQz = 0.0f
		prevTorsoChestQw = 1.0f
		prevTorsoHipQx = 0.0f
		prevTorsoHipQy = 0.0f
		prevTorsoHipQz = 0.0f
		prevTorsoHipQw = 1.0f
		resetFloorRecoveryTracking()
	}

	fun resetFloorLevel() {
		initialized = false
		lastPostureTickNs = 0L
		hasUprightFootBaseline = false
		prevUprightFootY = 0.0f
		floorLevelAutoRecovered = false
		resetFloorMonitorState()
	}

	fun setFloorClipEnabled(floorClipEnabled: Boolean) {
		this.floorClipEnabled = floorClipEnabled

		// reset the buffer
		bufferHead = LegTweaksBuffer()
		bufferInvalid = true
	}

	fun setSkatingCorrectionEnabled(skatingCorrectionEnabled: Boolean) {
		this.skatingCorrectionEnabled = skatingCorrectionEnabled

		// reset the buffer
		bufferHead = LegTweaksBuffer()
		bufferInvalid = true
	}

	fun setLocalizerMode(value: Boolean) {
		localizerMode = value
		if (value) {
			setFloorLevel(0.0f)
			hasUprightFootBaseline = false
			prevUprightFootY = 0.0f
			floorLevelAutoRecovered = false
			resetFloorMonitorState()
		}
	}

	fun resetBuffer() {
		bufferInvalid = true
		lastPostureTickNs = 0L
		resetFloorMonitorState()
	}

	fun setStepDtOverrideForTest(dtS: Float) {
		stepDtOverrideS = dtS
	}

	fun isStandingActiveForTest(): Boolean = active

	fun getStandingBlendForTest(): Float = standingBlend

	fun setConfig(config: LegTweaksConfig) {
		this.config = config
		updateConfig()
	}

	fun updateConfig() {
		if (config == null) return

		updateHyperParameters(config!!.correctionStrength)
		floorClipEnabled =
			skeleton.humanPoseManager.getToggle(SkeletonConfigToggles.FLOOR_CLIP)
		alwaysUseFloorclip = config!!.alwaysUseFloorclip
		skatingCorrectionEnabled = skeleton.humanPoseManager
			.getToggle(SkeletonConfigToggles.SKATING_CORRECTION)
		toeSnapEnabled =
			skeleton.humanPoseManager.getToggle(SkeletonConfigToggles.TOE_SNAP)
		footPlantEnabled =
			skeleton.humanPoseManager.getToggle(SkeletonConfigToggles.FOOT_PLANT)
	}

	// tweak the position of the legs based on data from the last frames
	fun tweakLegs() {
		// If user doesn't have knees or legtweaks is disabled,
		// don't spend time doing calculations!
		if ((!skeleton.hasKneeTrackers && !alwaysUseFloorclip) || !enabled) return

		// update the class with the latest data from the skeleton
		// if false is returned something indicated that the legs should not
		// be tweaked
		preUpdate()

		// correct foot rotation's (Foot plant & Toe snap)
		if (footPlantEnabled || toeSnapEnabled) correctFootRotations()

		// push the feet up if needed (Floor clip)
		if (floorClipEnabled && !localizerMode) correctClipping()

		// correct for skating if needed (Skating correction)
		if (skatingCorrectionEnabled) correctSkating()

		// calculate the correction for the knees
		if (initialized) solveLowerBody()

		// populate the corrected data into the current frame
		bufferHead
			.setCorrectedPositions(
				leftFootPosition,
				rightFootPosition,
				leftKneePosition,
				rightKneePosition,
				hipPosition,
			)

		// Set the corrected positions in the skeleton
		skeleton.computedHipTracker?.position = hipPosition
		skeleton.computedLeftKneeTracker?.position = leftKneePosition
		skeleton.computedRightKneeTracker?.position = rightKneePosition
		skeleton.computedLeftFootTracker?.position = leftFootPosition
		skeleton.computedRightFootTracker?.position = rightFootPosition
	}

	// update the hyperparameters with the config
	private fun updateHyperParameters(newStrength: Float) {
		LegTweaksBuffer.setSkatingVelocityThreshold(
			getScaledHyperParameter(
				newStrength,
				LegTweaksBuffer.getSkatingVelocityThreshold(),
			),
		)
		LegTweaksBuffer.setSkatingAccelerationThreshold(
			getScaledHyperParameter(
				newStrength,
				LegTweaksBuffer.getSkatingAccelerationThreshold(),
			),
		)
		currentCorrectionStrength = newStrength
	}

	private fun getScaledHyperParameter(newStrength: Float, currentValue: Float): Float = currentValue - currentCorrectionStrength * MAX_CORRECTION_STRENGTH_DELTA + newStrength * MAX_CORRECTION_STRENGTH_DELTA

	private fun setFloorLevel(floorLevel: Float) {
		this.floorLevel = floorLevel
		hipToFloorDist = hipPosition.y - floorLevel
	}

	// set the vectors in this object to the vectors in the skeleton
	private fun setVectors() {
		// set the positions of the feet and knees to the skeleton's
		// current positions
		hipPosition = skeleton.computedHipTracker?.position ?: Vector3.NULL
		leftKneePosition = skeleton.computedLeftKneeTracker?.position ?: Vector3.NULL
		rightKneePosition = skeleton.computedRightKneeTracker?.position ?: Vector3.NULL
		leftFootPosition = skeleton.computedLeftFootTracker?.position ?: Vector3.NULL
		rightFootPosition = skeleton.computedRightFootTracker?.position ?: Vector3.NULL
		leftFootRotation = skeleton.computedLeftFootTracker?.getRotation() ?: Quaternion.NULL
		rightFootRotation = skeleton.computedRightFootTracker?.getRotation() ?: Quaternion.NULL

		// get the vector for acceleration of the feet and lower legs
		leftFootAcceleration =
			if (skeleton.leftFootTracker != null) skeleton.leftFootTracker!!.getAcceleration() else Vector3.NULL
		rightFootAcceleration =
			if (skeleton.rightFootTracker != null) skeleton.rightFootTracker!!.getAcceleration() else Vector3.NULL
		leftLowerLegAcceleration =
			if (skeleton.leftLowerLegTracker != null) skeleton.leftLowerLegTracker!!.getAcceleration() else Vector3.NULL
		rightLowerLegAcceleration =
			if (skeleton.rightLowerLegTracker != null) skeleton.rightLowerLegTracker!!.getAcceleration() else Vector3.NULL
	}

	private fun isFiniteQuat(q: Quaternion): Boolean {
		val nSq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
		return q.x.isFinite() &&
			q.y.isFinite() &&
			q.z.isFinite() &&
			q.w.isFinite() &&
			nSq > 1e-12f
	}

	private fun quatAngDeg(
		q: Quaternion,
		bx: Float,
		by: Float,
		bz: Float,
		bw: Float,
	): Float {
		val qx = q.x.toDouble()
		val qy = q.y.toDouble()
		val qz = q.z.toDouble()
		val qw = q.w.toDouble()
		val dx = bx.toDouble()
		val dy = by.toDouble()
		val dz = bz.toDouble()
		val dw = bw.toDouble()
		val n0Sq = qx * qx + qy * qy + qz * qz + qw * qw
		val n1Sq = dx * dx + dy * dy + dz * dz + dw * dw
		if (!n0Sq.isFinite() || !n1Sq.isFinite() || n0Sq <= 1e-12 || n1Sq <= 1e-12) return 0f
		val cosHalf = abs(qx * dx + qy * dy + qz * dz + qw * dw)
		val vx = -qw * dx + qx * dw - qy * dz + qz * dy
		val vy = -qw * dy + qx * dz + qy * dw - qz * dx
		val vz = -qw * dz - qx * dy + qy * dx + qz * dw
		val sinHalf = sqrt(vx * vx + vy * vy + vz * vz)
		if (!sinHalf.isFinite() || !cosHalf.isFinite()) return 0f
		val ang = 2.0 * atan2(sinHalf, cosHalf) * RAD_TO_DEG
		return if (ang.isFinite()) ang.toFloat() else 0f
	}

	private fun setMotionAnchor(
		hPos: Vector3,
		hRot: Quaternion,
		qChest: Quaternion,
		qHip: Quaternion,
	) {
		refHmdX = hPos.x
		refHmdY = hPos.y
		refHmdZ = hPos.z
		refHmdQx = hRot.x
		refHmdQy = hRot.y
		refHmdQz = hRot.z
		refHmdQw = hRot.w
		prevTorsoChestQx = qChest.x
		prevTorsoChestQy = qChest.y
		prevTorsoChestQz = qChest.z
		prevTorsoChestQw = qChest.w
		prevTorsoHipQx = qHip.x
		prevTorsoHipQy = qHip.y
		prevTorsoHipQz = qHip.z
		prevTorsoHipQw = qHip.w
		hmdTableStillS = 0.0f
		bodyTurnWhileHmdFrozenDeg = 0.0f
		hasMotionAnchor = true
	}

	/**
	 * Detects sustained floor-level mismatches and mid-session Guardian floor jumps using raw FK
	 * foot positions anchored at the lowest planted foot, real leg+torso tracker presence, live
	 * non-table HMD checks, and strict upright geometry without heap allocations on the hot loop.
	 *
	 * - Case A: feet penetrating >= 0.25 m below floorLevel always recover downward.
	 * - Case B: static elevated startups above floorLevel = 0 stay untouched (no false lift).
	 * - Case C: genuine >= 0.25 m upward steps above both floorLevel and the previously established
	 *   upright baseline recover upward and mark floorLevelAutoRecovered for clean refinement.
	 */
	private fun updateFloorJumpRecovery() {
		val dtStepS = if (stepDtOverrideS > 0f) {
			stepDtOverrideS
		} else {
			val nowNs = System.nanoTime()
			val d = if (lastFloorMonTickNs == 0L) {
				0f
			} else {
				((nowNs - lastFloorMonTickNs) * 1e-9f).coerceIn(0.001f, 0.05f)
			}
			lastFloorMonTickNs = nowNs
			d
		}

		val rawHipTracker = skeleton.hipTracker
		val rawWaistTracker = skeleton.waistTracker
		val torsoHipTracker = when {
			rawHipTracker?.status?.sendData == true -> rawHipTracker
			rawWaistTracker?.status?.sendData == true -> rawWaistTracker
			else -> null
		}
		val rawChestTracker = skeleton.chestTracker
		val rawUpperChestTracker = skeleton.upperChestTracker
		val torsoChestTracker = when {
			rawChestTracker?.status?.sendData == true -> rawChestTracker
			rawUpperChestTracker?.status?.sendData == true -> rawUpperChestTracker
			else -> null
		}
		val hasLegTrackers =
			skeleton.hasKneeTrackers &&
				skeleton.leftUpperLegTracker?.status?.sendData == true &&
				skeleton.rightUpperLegTracker?.status?.sendData == true &&
				skeleton.leftLowerLegTracker?.status?.sendData == true &&
				skeleton.rightLowerLegTracker?.status?.sendData == true
		if (!hasLegTrackers || torsoHipTracker == null || torsoChestTracker == null) {
			resetFloorRecoveryTracking()
			return
		}

		val head = skeleton.headTracker
		if (head == null || !head.status.sendData || !head.hasPosition || !head.hasRotation) {
			resetFloorRecoveryTracking()
			return
		}
		val hPos = head.position
		val hRot = head.getRotation()
		val hasLiveHmd =
			hPos.x.isFinite() &&
				hPos.y.isFinite() &&
				hPos.z.isFinite() &&
				(hPos.x != 0f || hPos.y != 0f || hPos.z != 0f) &&
				isFiniteQuat(hRot)
		if (!hasLiveHmd) {
			resetFloorRecoveryTracking()
			return
		}

		// Track physical torso IMU rotations so neck-to-chest constraint twist wraps cannot trigger false table locks
		val qChestTrack = torsoChestTracker.getRotation()
		val qHipTrack = torsoHipTracker.getRotation()
		val qChestBone = skeleton.chestBone.getGlobalRotation()
		val qHipBone = skeleton.hipBone.getGlobalRotation()
		if (!isFiniteQuat(qChestTrack) || !isFiniteQuat(qHipTrack) || !isFiniteQuat(qChestBone) || !isFiniteQuat(qHipBone)) {
			resetFloorRecoveryTracking()
			return
		}

		if (!hasMotionAnchor) {
			setMotionAnchor(hPos, hRot, qChestTrack, qHipTrack)
		} else {
			val dx = hPos.x - refHmdX
			val dy = hPos.y - refHmdY
			val dz = hPos.z - refHmdZ
			val hmdDisp = sqrt(dx * dx + dy * dy + dz * dz)
			val hmdAngDeg = quatAngDeg(hRot, refHmdQx, refHmdQy, refHmdQz, refHmdQw)
			if (hmdDisp > HMD_TABLE_DISP_M || hmdAngDeg > HMD_TABLE_ANG_DEG) {
				setMotionAnchor(hPos, hRot, qChestTrack, qHipTrack)
			} else if (dtStepS > 0f) {
				hmdTableStillS += dtStepS
				val chestStep = quatAngDeg(qChestTrack, prevTorsoChestQx, prevTorsoChestQy, prevTorsoChestQz, prevTorsoChestQw)
				val hipStep = quatAngDeg(qHipTrack, prevTorsoHipQx, prevTorsoHipQy, prevTorsoHipQz, prevTorsoHipQw)
				prevTorsoChestQx = qChestTrack.x
				prevTorsoChestQy = qChestTrack.y
				prevTorsoChestQz = qChestTrack.z
				prevTorsoChestQw = qChestTrack.w
				prevTorsoHipQx = qHipTrack.x
				prevTorsoHipQy = qHipTrack.y
				prevTorsoHipQz = qHipTrack.z
				prevTorsoHipQw = qHipTrack.w
				val stepAng = min(max(chestStep, hipStep), BODY_STEP_SLEW_CAP_DEG_S * dtStepS)
				bodyTurnWhileHmdFrozenDeg = (bodyTurnWhileHmdFrozenDeg - BODY_TURN_DECAY_DEG_S * dtStepS + stepAng).coerceIn(0.0f, BODY_TURN_CAP_DEG)
			}
		}
		val hmdFrozenWhileBodyMoves = (hmdTableStillS >= HMD_TABLE_MIN_STILL_S) && (bodyTurnWhileHmdFrozenDeg > BODY_ROT_WHILE_HMD_FROZEN_DEG)

		// Check ONLY PostureAndStandingState.hmdOffHead (or AHR fallback), not isPausedPosture(),
		// so -50/-77 cm floor drops do not deadlock; works acyclically even when autoHeading.enabled == false.
		val ik = skeleton.ikHeadingManager
		val ps = ik.postureState
		val ahOffHead = if (ps.stepSeq > 0L) {
			ik.isSharkMasterEnabled() && ps.hmdOffHead
		} else {
			val ah = ik.autoHeading
			ah.enabled && ah.isHmdOffHeadLatest()
		}
		val hmdValidForRecovery = !ahOffHead && !hmdFrozenWhileBodyMoves

		val minFootY = min(leftFootPosition.y, rightFootPosition.y)
		val footSpreadY = abs(leftFootPosition.y - rightFootPosition.y)
		val legLen = skeleton.leftUpperLegBone.length + skeleton.leftLowerLegBone.length
		val hipToFoot = hipPosition.y - minFootY
		if (!minFootY.isFinite() || !footSpreadY.isFinite() || !hipToFoot.isFinite()) {
			uprightBaselineWarmupS = 0.0f
			downBaselineHoldS = 0.0f
			resetFloorStepDwell()
			return
		}

		val lThUpY = quatUpY(skeleton.leftUpperLegBone.getGlobalRotation())
		val rThUpY = quatUpY(skeleton.rightUpperLegBone.getGlobalRotation())
		val lShUpY = quatUpY(skeleton.leftLowerLegBone.getGlobalRotation())
		val rShUpY = quatUpY(skeleton.rightLowerLegBone.getGlobalRotation())
		val hpUpY = quatUpY(qHipBone)
		val chUpY = quatUpY(qChestBone)

		val veryUpright =
			(lThUpY > 0.96f && rThUpY > 0.96f && lShUpY > 0.94f && rShUpY > 0.94f && hpUpY > 0.93f && chUpY > 0.93f) &&
				(footSpreadY < FLOOR_FOOT_SPREAD_MAX_M) &&
				(legLen <= 0.10f || hipToFoot >= 0.94f * legLen)
		val strictUpright =
			(lThUpY > 0.90f && rThUpY > 0.90f && lShUpY > 0.85f && rShUpY > 0.85f && hpUpY > 0.90f && chUpY > 0.90f) &&
				(footSpreadY < FLOOR_STRICT_SPREAD_MAX_M) &&
				(legLen <= 0.10f || hipToFoot >= 0.88f * legLen)

		val caseADrop = minFootY <= floorLevel - FLOOR_JUMP_MIN_DIFF_M
		val caseCUpwardJump =
			hasUprightFootBaseline &&
				(minFootY >= floorLevel + FLOOR_JUMP_MIN_DIFF_M) &&
				(minFootY >= prevUprightFootY + FLOOR_JUMP_MIN_DIFF_M)
		val autoRefineDown =
			floorLevelAutoRecovered &&
				(minFootY <= floorLevel - FLOOR_AUTO_REFINE_DIFF_M)
		val shiftTriggered = caseADrop || caseCUpwardJump || autoRefineDown

		if (!hmdValidForRecovery || !strictUpright) {
			resetFloorStepDwell()
			uprightBaselineWarmupS = 0.0f
			downBaselineHoldS = 0.0f
			return
		}

		if (shiftTriggered) {
			uprightBaselineWarmupS = 0.0f
			downBaselineHoldS = 0.0f
			if (veryUpright) {
				floorStepNonVeryS = 0.0f
				if (dtStepS > 0f) {
					if (floorStepCount > 0 && abs(minFootY - floorStepSumY / floorStepCount) > FLOOR_JUMP_TARGET_TOL_M) {
						floorStepDwellS = dtStepS
						floorStepSumY = minFootY
						floorStepCount = 1
					} else {
						floorStepDwellS += dtStepS
						floorStepSumY += minFootY
						floorStepCount += 1
					}
					if (floorStepDwellS >= FLOOR_JUMP_DWELL_S && floorStepCount > 0) {
						val newFloor = floorStepSumY / floorStepCount
						setFloorLevel(newFloor)
						floorLevelAutoRecovered = true
						hasUprightFootBaseline = true
						prevUprightFootY = newFloor
						bufferInvalid = true
						resetFloorStepDwell()
					}
				}
			} else if (dtStepS > 0f) {
				floorStepNonVeryS += dtStepS
				if (floorStepNonVeryS > FLOOR_JUMP_BRIEF_SWAY_S) {
					resetFloorStepDwell()
				}
			}
		} else {
			resetFloorStepDwell()
			if (veryUpright && dtStepS > 0f) {
				if (!hasUprightFootBaseline) {
					uprightBaselineWarmupS += dtStepS
					if (uprightBaselineWarmupS >= FLOOR_BASELINE_WARMUP_S) {
						hasUprightFootBaseline = true
						prevUprightFootY = minFootY
					}
				} else if (abs(minFootY - prevUprightFootY) < FLOOR_JUMP_MIN_DIFF_M) {
					downBaselineHoldS = 0.0f
					val alpha = (dtStepS / FLOOR_BASELINE_EMA_TAU_S).coerceIn(0f, 0.25f)
					prevUprightFootY += alpha * (minFootY - prevUprightFootY)
				} else if (minFootY <= prevUprightFootY - FLOOR_JUMP_MIN_DIFF_M) {
					downBaselineHoldS += dtStepS
					if (downBaselineHoldS >= FLOOR_JUMP_DWELL_S) {
						prevUprightFootY = minFootY
						downBaselineHoldS = 0.0f
					}
				}
			} else if (!veryUpright) {
				uprightBaselineWarmupS = 0.0f
				downBaselineHoldS = 0.0f
			}
		}
	}

	// updates the object with the latest data from the skeleton
	private fun preUpdate() {
		// populate the vectors with the latest data
		setVectors()

		// if not initialized, we need to calculate some values from this frame
		// to be used later (must happen immediately after reset)
		if (!initialized) {
			setFloorLevel(((leftFootPosition.y + rightFootPosition.y) / 2f + FLOOR_CALIBRATION_OFFSET))

			// invalidate the buffer since the non-initialized output may be
			// very wrong
			bufferInvalid = true
			initialized = true
		}

		if (initialized && !localizerMode) {
			updateFloorJumpRecovery()
		}

		// update the foot length
		footLength = skeleton.leftFootBone.length

		// if the buffer is invalid add all the extra info
		if (bufferInvalid && !localizerMode) {
			bufferHead
				.setPositions(
					leftFootPosition,
					rightFootPosition,
					leftKneePosition,
					rightKneePosition,
					hipPosition,
				)

			// Initialize standingBlend directly from current posture on fresh/reset buffer
			standingBlend = if (isNonStandingPosture()) 0f else 1f
			prevStandingBlend = standingBlend
			updateStandingState(0f)

			// if active correct clipping before populating corrected positions
			if (active) {
				correctClipping()
			}

			bufferHead
				.setCorrectedPositions(
					leftFootPosition,
					rightFootPosition,
					leftKneePosition,
					rightKneePosition,
					hipPosition,
				)
			bufferHead.leftLegState = LegTweaksBuffer.UNLOCKED
			bufferHead.rightLegState = LegTweaksBuffer.UNLOCKED
			bufferInvalid = false
		} else {
			active = isStanding()
		}

		// update the buffer
		val leftFloorLevel: Float = (
			floorLevel +
				footLength *
				getFootOffset(leftFootRotation) -
				currentDisengagementOffset
			)
		val rightFloorLevel: Float = (
			floorLevel +
				footLength *
				getFootOffset(rightFootRotation) -
				currentDisengagementOffset
			)
		val leftFootAccel =
			if (skeleton.leftFootTracker != null) leftFootAcceleration else leftLowerLegAcceleration
		val rightFootAccel =
			if (skeleton.rightFootTracker != null) rightFootAcceleration else rightLowerLegAcceleration
		val detectionMode =
			if (skeleton.leftFootTracker != null && skeleton.rightFootTracker != null) LegTweaksBuffer.FOOT_ACCEL else LegTweaksBuffer.ANKLE_ACCEL
		val centerOfMass: Vector3 = computeCenterOfMass()

		val frameTimeNs = if (stepDtOverrideS > 0f) {
			bufferHead.timeOfFrame + (stepDtOverrideS * 1_000_000_000f).toLong().coerceAtLeast(1L)
		} else {
			System.nanoTime()
		}

		// update the buffer head
		bufferHead = LegTweaksBuffer(
			leftFootPosition,
			rightFootPosition,
			leftKneePosition,
			rightKneePosition,
			leftFootRotation,
			rightFootRotation,
			leftFloorLevel,
			rightFloorLevel,
			leftFootAccel,
			rightFootAccel,
			detectionMode,
			hipPosition,
			centerOfMass,
			bufferHead,
			active,
			frameTimeNs,
		)

		// update the lock duration counters
		updateLockStateCounters()
	}

	// returns true if the foot is clipped and false if it is not
	private fun isClipped(leftOffset: Float, rightOffset: Float): Boolean = (
		leftFootPosition.y < floorLevel + leftOffset * footLength - currentDisengagementOffset ||
			rightFootPosition.y < floorLevel + rightOffset * footLength - currentDisengagementOffset
		)

	// corrects the foot position to be above the floor level that is calculated
	// on calibration
	private fun correctClipping() {
		if (standingBlend <= 0f) return

		// calculate how angled down the feet are as a scalar value between 0
		// and 1 (0 = flat, 1 = max angle)
		val leftOffset: Float = getFootOffset(leftFootRotation)
		val rightOffset: Float = getFootOffset(rightFootRotation)
		var avgOffset = 0f

		// if there is no clipping, return
		if (!isClipped(leftOffset, rightOffset)) return

		// move the feet to their new positions
		if (leftFootPosition.y
			< floorLevel +
			footLength *
			leftOffset -
			currentDisengagementOffset
		) {
			val displacement = abs(
				(
					floorLevel +
						footLength *
						leftOffset -
						leftFootPosition.y -
						currentDisengagementOffset
					),
			) *
				standingBlend
			leftFootPosition = Vector3(
				leftFootPosition.x,
				leftFootPosition.y + displacement,
				leftFootPosition.z,
			)
			leftKneePosition = Vector3(
				leftKneePosition.x,
				leftKneePosition.y + displacement,
				leftKneePosition.z,
			)
			avgOffset += displacement
		}

		if (rightFootPosition.y
			< floorLevel +
			footLength *
			rightOffset -
			currentDisengagementOffset
		) {
			val displacement = abs(
				(
					floorLevel +
						footLength *
						rightOffset -
						rightFootPosition.y -
						currentDisengagementOffset
					),
			) *
				standingBlend
			rightFootPosition = Vector3(
				rightFootPosition.x,
				rightFootPosition.y + displacement,
				rightFootPosition.z,
			)
			rightKneePosition = Vector3(
				rightKneePosition.x,
				rightKneePosition.y + displacement,
				rightKneePosition.z,
			)
			avgOffset += displacement
		}

		hipPosition = Vector3(
			hipPosition.x,
			hipPosition.y + avgOffset / 2 * WAIST_PUSH_WEIGHT,
			hipPosition.z,
		)
	}

	// based on the data from the last frame compute a new position that reduces
	// ice skating
	private fun correctSkating() {
		// for either foot that is locked get its position (x and z only we let
		// y move freely) and set it to be there
		val bufPrev = bufferHead.parent ?: return
		if (standingBlend <= 0f) return

		val rawLeftX = leftFootPosition.x
		val rawLeftZ = leftFootPosition.z
		val rawRightX = rightFootPosition.x
		val rawRightZ = rightFootPosition.z

		if (bufferHead.leftLegState == LegTweaksBuffer.LOCKED) {
			leftFootPosition = Vector3(
				bufPrev
					.leftFootPositionCorrected
					.x,
				leftFootPosition.y,
				bufPrev
					.leftFootPositionCorrected
					.z,
			)
		}
		if (bufferHead.rightLegState == LegTweaksBuffer.LOCKED) {
			rightFootPosition = Vector3(
				bufPrev
					.rightFootPositionCorrected
					.x,
				rightFootPosition.y,
				bufPrev
					.rightFootPositionCorrected
					.z,
			)
		}

		// for either foot that is unlocked get its last position and calculate
		// its position for this frame. the amount of displacement is based on
		// the distance between the last position, the current position, and
		// the hyperparameters
		if (bufferHead.leftLegState == LegTweaksBuffer.UNLOCKED) {
			leftFootPosition = correctUnlockedFootTracker(leftFootPosition, bufPrev.leftFootPosition, bufPrev.leftFootPositionCorrected, bufferHead.leftFootVelocity, leftFramesUnlocked)
		}
		if (bufferHead.rightLegState == LegTweaksBuffer.UNLOCKED) {
			rightFootPosition = correctUnlockedFootTracker(rightFootPosition, bufPrev.rightFootPosition, bufPrev.rightFootPositionCorrected, bufferHead.rightFootVelocity, rightFramesUnlocked)
		}

		// Fade XZ correction strictly linearly relative to prior blended frame (avoids compound blend^N decay)
		if (standingBlend < prevStandingBlend && prevStandingBlend > 1e-4f) {
			val stepRatio = standingBlend / prevStandingBlend
			leftFootPosition = Vector3(
				rawLeftX + stepRatio * (leftFootPosition.x - rawLeftX),
				leftFootPosition.y,
				rawLeftZ + stepRatio * (leftFootPosition.z - rawLeftZ),
			)
			rightFootPosition = Vector3(
				rawRightX + stepRatio * (rightFootPosition.x - rawRightX),
				rightFootPosition.y,
				rawRightZ + stepRatio * (rightFootPosition.z - rawRightZ),
			)
		}
	}

	private fun correctUnlockedFootTracker(footPosition: Vector3, previousFootPosition: Vector3, previousFootPositionCorrected: Vector3, footVelocity: Vector3, framesUnlocked: Int): Vector3 {
		var newFootPosition = footPosition
		var footDif = footPosition - previousFootPositionCorrected
		footDif = Vector3(footDif.x, 0f, footDif.z)

		if (footDif.len() > NEARLY_ZERO) {
			val leftY = footPosition.y
			var temp = previousFootPositionCorrected
			val (x, _, z) = footVelocity

			// first add the difference from the last frame to this frame
			temp -= (previousFootPosition - footPosition)
			newFootPosition = Vector3(temp.x, leftY, temp.z)

			// if velocity and dif are pointing in the same direction,
			// add a small amount of velocity to the dif
			// else subtract a small amount of velocity from the dif
			// calculate the correction weight.
			// it is also right here where the constant correction is
			// applied
			val weight: Float = calculateCorrectionWeight(
				newFootPosition,
				previousFootPositionCorrected,
			)
			val constantCorrection = getConstantCorrectionQuantity(framesUnlocked)
			var newX = newFootPosition.x
			var newZ = newFootPosition.z

			if (x * footDif.x > 0) {
				newX += (
					x *
						weight +
						(
							constantCorrection
								*
								(if (x > 0) 1 else -1) /
								bufferHead.getTimeDelta()
							)
					)
			} else if (x * footDif.x < 0) {
				newX -= (
					x *
						weight +
						(
							constantCorrection
								*
								(if (x > 0) 1 else -1) /
								bufferHead.getTimeDelta()
							)
					)
			}
			if (z * footDif.z > 0) {
				newZ += (
					z *
						weight +
						(
							constantCorrection
								*
								(if (z > 0) 1 else -1) /
								bufferHead.getTimeDelta()
							)
					)
			} else if (z * footDif.z < 0) {
				newZ -= (
					z *
						weight +
						(
							constantCorrection
								*
								(if (z > 0) 1 else -1) /
								bufferHead.getTimeDelta()
							)
					)
			}

			// if the foot overshot the target, move it back to the target
			if (checkOverShoot(
					footPosition.x,
					previousFootPositionCorrected.x,
					newX,
				)
			) {
				newX = footPosition.x
			}
			if (checkOverShoot(
					footPosition.z,
					previousFootPositionCorrected.z,
					newZ,
				)
			) {
				newZ = footPosition.z
			}
			newFootPosition = Vector3(newX, newFootPosition.y, newZ)
		}

		return newFootPosition
	}

	// get the amount of the constant correction to apply.
	private fun getConstantCorrectionQuantity(framesUnlocked: Int): Float = if (framesUnlocked >= CONTINUOUS_CORRECTION_WARMUP) {
		CONTINUOUS_CORRECTION_DIST
	} else {
		(
			CONTINUOUS_CORRECTION_DIST
				* (leftFramesUnlocked.toFloat() / CONTINUOUS_CORRECTION_WARMUP)
			)
	}

	// correct the rotations of the feet
	// this is done by planting the foot better and by snapping the toes to the
	// ground
	private fun correctFootRotations() {
		if (bufferHead.parent == null) return

		// boolean for if there is a foot tracker
		val leftFootTracker = skeleton.leftFootTracker != null
		val rightFootTracker = skeleton.rightFootTracker != null

		// get the foot positions
		var leftFootRotation = bufferHead.leftFootRotation
		var rightFootRotation = bufferHead.rightFootRotation

		// between maximum correction angle and maximum correction angle delta
		// the values are interpolated
		val kneeAngleL = getXZAmount(leftFootPosition, leftKneePosition)
		val kneeAngleR = getXZAmount(rightFootPosition, rightKneePosition)
		val masterWeightL = getMasterWeight(kneeAngleL)
		val masterWeightR = getMasterWeight(kneeAngleR)

		// corrects rotations when planted firmly on the ground
		if (footPlantEnabled) {
			// the further from the ground the foot is, the less weight it
			// should have
			var weightL = getFootPlantWeight(leftFootPosition)
			var weightR = getFootPlantWeight(rightFootPosition)

			// if foot trackers exist add to the weights
			val leftFootYaw = isolateYaw(leftFootRotation)
			if (leftFootTracker) {
				weightL *= getRotationalDistanceToPlant(
					leftFootRotation,
					leftFootYaw,
				)
			}
			val rightFootYaw = isolateYaw(rightFootRotation)
			if (rightFootTracker) {
				weightR *= getRotationalDistanceToPlant(
					rightFootRotation,
					rightFootYaw,
				)
			}

			// perform the correction
			leftFootRotation = leftFootRotation
				.interpR(
					leftFootYaw,
					weightL * masterWeightL,
				)
			rightFootRotation = rightFootRotation
				.interpR(
					rightFootYaw,
					weightR * masterWeightR,
				)
		}

		// corrects rotations when the foot is in the air by rotating the foot
		// down so that the toes are touching
		if (toeSnapEnabled && !(leftFootTracker && rightFootTracker)) {
			// this correction step has its own weight vars
			var weightL: Float
			var weightR: Float

			// first compute the angle of the foot
			val angleL = getToeSnapAngle(leftFootPosition)
			val angleR = getToeSnapAngle(rightFootPosition)

			// then compute the weight of the correction
			weightL = getToeSnapWeight(leftFootPosition)
			weightR = getToeSnapWeight(rightFootPosition)

			// depending on the state variables, the correction weights should
			// be clamped
			if (!leftToeTouched) {
				weightL = min(weightL, leftToeAngle)
			}
			if (!rightToeTouched) {
				weightR = min(weightR, rightToeAngle)
			}

			// then slerp the rotation to the new rotation based on the weight
			if (!leftFootTracker) {
				leftFootRotation = leftFootRotation
					.interpR(
						replacePitch(leftFootRotation, -angleL),
						weightL * masterWeightL,
					)
			}
			if (!rightFootTracker) {
				rightFootRotation = rightFootRotation
					.interpR(
						replacePitch(rightFootRotation, -angleR),
						weightR * masterWeightR,
					)
			}

			// update state variables regarding toe snap
			if (leftFootPosition.y - floorLevel > footLength * MAXIMUM_TOE_DOWN_ANGLE) {
				leftToeTouched = false
				leftToeAngle = weightL
			} else if (leftFootPosition.y - floorLevel <= 0.0f) {
				leftToeTouched = true
				leftToeAngle = 1.0f
			}
			if (rightFootPosition.y - floorLevel > footLength * MAXIMUM_TOE_DOWN_ANGLE) {
				rightToeTouched = false
				rightToeAngle = weightR
			} else if (rightFootPosition.y - floorLevel <= 0.0f) {
				rightToeTouched = true
				rightToeAngle = 1.0f
			}
		}

		// update the foot rotations in the buffer
		bufferHead.setCorrectedRotations(leftFootRotation, rightFootRotation)

		// update the skeleton
		skeleton.computedLeftFootTracker?.setRotation(leftFootRotation)
		skeleton.computedRightFootTracker?.setRotation(rightFootRotation)
	}

	// returns the length of the xz components of the normalized difference
	// between two vectors
	private fun getXZAmount(vec1: Vector3, vec2: Vector3): Float {
		val (x, _, z) = (vec1 - vec2).unit()
		return Vector3(x, 0f, z).len()
	}

	// returns a float between 0 and 1 that represents the master weight for
	// foot rotation correciton
	private fun getMasterWeight(kneeAngle: Float): Float {
		val masterWeight = if (kneeAngle > MAXIMUM_CORRECTION_ANGLE &&
			kneeAngle < MAXIMUM_CORRECTION_ANGLE_DELTA
		) {
			(
				1.0f -
					(
						(kneeAngle - MAXIMUM_CORRECTION_ANGLE) /
							(MAXIMUM_CORRECTION_ANGLE_DELTA - MAXIMUM_CORRECTION_ANGLE)
						)
				)
		} else {
			0.0f
		}
		return if (kneeAngle < MAXIMUM_CORRECTION_ANGLE) 1.0f else masterWeight
	}

	// return the weight of the correction for toe snap
	private fun getToeSnapWeight(footPos: Vector3): Float {
		// then compute the weight of the correction
		val weight =
			if (footPos.y - floorLevel > footLength * TOE_SNAP_COOLDOWN) {
				0.0f
			} else {
				(
					1.0f -
						(
							(footPos.y - floorLevel - footLength) /
								(footLength * (TOE_SNAP_COOLDOWN - 1.0f))
							)
					)
			}
		return FastMath.clamp(weight, 0.0f, 1.0f)
	}

	// returns the angle of the foot for toe snap
	private fun getToeSnapAngle(footPos: Vector3): Float {
		val angle = FastMath.clamp(footPos.y - floorLevel, 0.0f, footLength)
		return if (angle > footLength * MAXIMUM_TOE_DOWN_ANGLE) {
			asin(
				MAXIMUM_TOE_DOWN_ANGLE,
			)
		} else {
			asin(
				angle / footLength,
			)
		}
	}

	// returns the weight for floor plant
	private fun getFootPlantWeight(footPos: Vector3): Float {
		val weight =
			if (footPos.y - floorLevel > ROTATION_CORRECTION_VERTICAL) 0.0f else 1.0f - (footPos.y - floorLevel) / ROTATION_CORRECTION_VERTICAL
		return FastMath.clamp(weight, 0.0f, 1.0f)
	}

	// returns the amount to slerp for foot plant when foot trackers are active
	private fun getRotationalDistanceToPlant(footRot: Quaternion, footRotYaw: Quaternion): Float {
		var angle = footRot.angleToR(footRotYaw)
		angle = (angle / (2 * Math.PI)).toFloat()
		angle = FastMath.clamp(
			angle,
			MIN_DISTANCE_FOR_PLANT,
			MAX_DISTANCE_FOR_PLANT,
		)
		return (
			1 -
				(
					(angle - MIN_DISTANCE_FOR_PLANT) /
						(MAX_DISTANCE_FOR_PLANT - MIN_DISTANCE_FOR_PLANT)
					)
			)
	}

	private fun quatUpY(q: Quaternion): Float {
		val nSq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
		if (nSq <= 1e-12f) return 1f
		return 1f - 2f * (q.x * q.x + q.z * q.z) / nSq
	}

	private fun isNonStandingPosture(): Boolean {
		val hipCalibrated = hipToFloorDist > MIN_CALIBRATED_HIP_DIST_M
		val legLength = skeleton.leftUpperLegBone.length + skeleton.leftLowerLegBone.length
		val refHipHeight = max(if (hipCalibrated) hipToFloorDist else 0f, legLength)
		val effFloor = if (hipCalibrated) floorLevel else min(leftFootPosition.y, rightFootPosition.y)
		val cutoff = floorLevel + hipToFloorDist - (hipToFloorDist * STANDING_CUTOFF_VERTICAL)
		val lowHipCutoff = hipCalibrated && (hipPosition.y < cutoff)
		val hipRatio = if (refHipHeight > MIN_CALIBRATED_HIP_DIST_M) (hipPosition.y - effFloor) / refHipHeight else 1f

		val lThUpY = quatUpY(skeleton.leftUpperLegBone.getGlobalRotation())
		val rThUpY = quatUpY(skeleton.rightUpperLegBone.getGlobalRotation())
		val lShUpY = quatUpY(skeleton.leftLowerLegBone.getGlobalRotation())
		val rShUpY = quatUpY(skeleton.rightLowerLegBone.getGlobalRotation())
		val hpUpY = quatUpY(skeleton.hipBone.getGlobalRotation())
		val chUpY = quatUpY(skeleton.chestBone.getGlobalRotation())

		val maxThY = max(lThUpY, rThUpY)
		val minThY = min(lThUpY, rThUpY)
		val maxShY = max(lShUpY, rShUpY)
		val minShY = min(lShUpY, rShUpY)
		val maxTorsoY = max(hpUpY, chUpY)

		if (refHipHeight <= MIN_CALIBRATED_HIP_DIST_M) {
			return (maxThY < 0.25f || maxShY < 0.25f || maxTorsoY < 0.45f)
		}

		// Standard/slouched chair sit: both thighs horizontal/raised while hip lowered below standing
		val chairSit = (maxThY < CHAIR_MAX_THIGH_UP_Y) && (hipRatio < CHAIR_MAX_HIP_RATIO)
		// Crossed or single-leg-extended chair sit: one thigh horizontal, other shin crossed or foot raised
		val footLifted = max(leftFootPosition.y, rightFootPosition.y) > effFloor + CROSS_FOOT_LIFT_M
		val crossedSit = (minThY < CROSS_MIN_THIGH_UP_Y) && (minShY < CROSS_MIN_SHIN_UP_Y || footLifted) && (hipRatio < CHAIR_MAX_HIP_RATIO)
		// Floor kneeling (horizontal shins) or floor/sofa lying (flat torso + lowered hip or low shins)
		val floorKneelOrLie =
			(maxShY < KNEEL_MAX_SHIN_UP_Y && hipRatio < KNEEL_MAX_HIP_RATIO) ||
				(maxTorsoY < LIE_MAX_TORSO_UP_Y && (hipRatio < LIE_MAX_HIP_RATIO || maxShY < LIE_MAX_SHIN_UP_Y))

		return lowHipCutoff || chairSit || crossedSit || floorKneelOrLie
	}

	private fun updateStandingState(dtS: Float): Boolean {
		prevStandingBlend = standingBlend
		val nonStanding = isNonStandingPosture()
		if (dtS > 0f) {
			standingBlend = if (nonStanding) {
				max(0f, standingBlend - dtS / POSTURE_DISENGAGE_TAU_S)
			} else {
				min(1f, standingBlend + dtS / POSTURE_REENGAGE_TAU_S)
			}
		}

		val hipCalibrated = hipToFloorDist > MIN_CALIBRATED_HIP_DIST_M
		val cutoff = floorLevel + hipToFloorDist - (hipToFloorDist * STANDING_CUTOFF_VERTICAL)
		val hipDiseng = if (hipCalibrated && hipPosition.y < cutoff && (floorLevel - cutoff) < -1e-4f) {
			val raw = (1f - ((floorLevel - hipPosition.y) / (floorLevel - cutoff))) * MAX_DISENGAGEMENT_OFFSET
			FastMath.clamp(raw, 0f, MAX_DISENGAGEMENT_OFFSET)
		} else {
			0f
		}
		currentDisengagementOffset = hipDiseng

		active = standingBlend > POSTURE_ACTIVE_THRESH
		return active
	}

	// returns true if it is likely the user is standing
	private fun isStanding(): Boolean {
		val dtS = if (stepDtOverrideS > 0f) {
			stepDtOverrideS
		} else {
			val nowNs = System.nanoTime()
			val d = if (lastPostureTickNs == 0L) 0f else ((nowNs - lastPostureTickNs) * 1e-9f).coerceIn(0.001f, 0.05f)
			lastPostureTickNs = nowNs
			d
		}
		return updateStandingState(dtS)
	}

	// move the knees in to a position that is closer to the truth
	private fun solveLowerBody() {
		if (standingBlend <= 0f) return

		// calculate the left and right hip nodes in standing space
		val leftHip = hipPosition
		val rightHip = hipPosition

		// before moving the knees back closer to the hip nodes, offset them
		// the same amount the foot trackers were offset (already scaled by standingBlend)
		val kneeLatWeight = KNEE_LATERAL_WEIGHT
		val leftXDif = leftFootPosition.x - bufferHead.leftFootPosition.x
		val rightXDif = rightFootPosition.x - bufferHead.rightFootPosition.x
		val leftZDif = leftFootPosition.z - bufferHead.leftFootPosition.z
		val rightZDif = rightFootPosition.z - bufferHead.rightFootPosition.z
		val leftX = leftKneePosition.x + leftXDif * kneeLatWeight
		val leftZ = leftKneePosition.z + leftZDif * kneeLatWeight
		val rightX = rightKneePosition.x + rightXDif * kneeLatWeight
		val rightZ = rightKneePosition.z + rightZDif * kneeLatWeight
		leftKneePosition = Vector3(leftX, leftKneePosition.y, leftZ)
		rightKneePosition = Vector3(rightX, rightKneePosition.y, rightZ)

		// calculate the bone distances
		val leftKneeHip = (bufferHead.leftKneePosition - leftHip).len()
		val rightKneeHip = (bufferHead.rightKneePosition - rightHip).len()
		val leftKneeHipNew = (leftKneePosition - leftHip).len()
		val rightKneeHipNew = (rightKneePosition - rightHip).len()
		val leftKneeOffset = leftKneeHipNew - leftKneeHip
		val rightKneeOffset = rightKneeHipNew - rightKneeHip

		// get the vector from the hip to the knee
		val leftKneeVector = (leftKneePosition - leftHip).unit() *
			(leftKneeOffset * KNEE_CORRECTION_WEIGHT)
		val rightKneeVector = (rightKneePosition - rightHip).unit() *
			(rightKneeOffset * KNEE_CORRECTION_WEIGHT)

		// correct the knees
		leftKneePosition -= leftKneeVector
		rightKneePosition -= rightKneeVector
	}

	private fun getFootOffset(footRotation: Quaternion): Float {
		val offset: Float = computeUnitVector(footRotation).y
		return FastMath.clamp(offset, 0f, DYNAMIC_DISPLACEMENT_CUTOFF)
	}

	// calculate the weight of foot correction
	private fun calculateCorrectionWeight(
		foot: Vector3,
		footCorrected: Vector3,
	): Float {
		var footDif = foot - footCorrected
		footDif = Vector3(footDif.x, 0f, footDif.z)
		if (footDif.len() < MIN_ACCEPTABLE_ERROR) {
			return CORRECTION_WEIGHT_MIN
		} else if (footDif.len() > MAX_ACCEPTABLE_ERROR) {
			return CORRECTION_WEIGHT_MAX
		}
		return (
			CORRECTION_WEIGHT_MIN +
				(footDif.len() - MIN_ACCEPTABLE_ERROR) /
				(MAX_ACCEPTABLE_ERROR - MIN_ACCEPTABLE_ERROR) *
				(CORRECTION_WEIGHT_MAX - CORRECTION_WEIGHT_MIN)
			)
	}

	// calculate the center of mass of the user for the current frame
	// returns a vector representing the center of mass position
	private fun computeCenterOfMass(): Vector3 {
		// check if arm data is available
		val armsAvailable = (
			skeleton.hasLeftArmTracker &&
				skeleton.hasRightArmTracker
			)
		var centerOfMass = Vector3(0f, 0f, 0f)

		// compute the center of mass of smaller body parts and then sum them up
		// with their respective weights
		val head = skeleton.headBone.getPosition()
		val thorax: Vector3 =
			getCenterOfJoint(skeleton.chestBone)
		val abdomen = skeleton.waistBone.getPosition()
		val pelvis = skeleton.hipBone.getPosition()
		val leftCalf: Vector3 =
			getCenterOfJoint(skeleton.leftLowerLegBone)
		val rightCalf: Vector3 =
			getCenterOfJoint(skeleton.rightLowerLegBone)
		val leftThigh: Vector3 =
			getCenterOfJoint(skeleton.leftUpperLegBone)
		val rightThigh: Vector3 =
			getCenterOfJoint(skeleton.rightUpperLegBone)
		centerOfMass += head * HEAD_MASS
		centerOfMass += thorax * THORAX_MASS
		centerOfMass += abdomen * ABDOMEN_MASS
		centerOfMass += pelvis * PELVIS_MASS
		centerOfMass += leftCalf * LEG_AND_FOOT_MASS
		centerOfMass += rightCalf * LEG_AND_FOOT_MASS
		centerOfMass += leftThigh * THIGH_MASS
		centerOfMass += rightThigh * THIGH_MASS

		if (armsAvailable) {
			val leftUpperArm: Vector3 = getCenterOfJoint(
				skeleton.leftUpperArmBone,
			)
			val rightUpperArm: Vector3 = getCenterOfJoint(
				skeleton.rightUpperArmBone,
			)
			val leftForearm: Vector3 = getCenterOfJoint(
				skeleton.leftLowerArmBone,
			)
			val rightForearm: Vector3 = getCenterOfJoint(
				skeleton.rightLowerArmBone,
			)
			centerOfMass += leftUpperArm * UPPER_ARM_MASS
			centerOfMass += rightUpperArm * UPPER_ARM_MASS
			centerOfMass += leftForearm * FOREARM_AND_HAND_MASS
			centerOfMass += rightForearm * FOREARM_AND_HAND_MASS
		} else {
			// if the arms are not available put them slightly in front
			// of the upper chest.
			val chestUnitVector: Vector3 = computeUnitVector(
				skeleton.upperChestBone.getGlobalRotation(),
			)
			val armLocation =
				abdomen + (chestUnitVector * DEFAULT_ARM_DISTANCE)
			centerOfMass += armLocation * (UPPER_ARM_MASS * 2.0f)
			centerOfMass += armLocation * (FOREARM_AND_HAND_MASS * 2.0f)
		}

		// finally translate in to tracker space
		centerOfMass = hipPosition +
			(centerOfMass - skeleton.hipTrackerBone.getPosition())
		return centerOfMass
	}

	// get the center of two joints
	private fun getCenterOfJoint(bone: Bone): Vector3 = (
		bone.getPosition() +
			bone.getTailPosition()
		) *
		0.5f

	// update counters for the lock state of the feet
	private fun updateLockStateCounters() {
		if (bufferHead.leftLegState == LegTweaksBuffer.LOCKED) {
			leftFramesUnlocked = 0
			leftFramesLocked++
		} else {
			leftFramesLocked = 0
			leftFramesUnlocked++
		}
		if (bufferHead.rightLegState == LegTweaksBuffer.LOCKED) {
			rightFramesUnlocked = 0
			rightFramesLocked++
		} else {
			rightFramesLocked = 0
			rightFramesUnlocked++
		}
	}

	// isolate the euler yaw component of a given quaternion
	private fun isolateYaw(quaternion: Quaternion): Quaternion = Quaternion.rotationAroundYAxis(
		quaternion.toEulerAngles(EulerOrder.YZX).y,
	)

	// return a quaternion that has been rotated by the new pitch amount
	private fun replacePitch(quaternion: Quaternion, newPitch: Float): Quaternion {
		val (_, _, y, z) = quaternion.toEulerAngles(EulerOrder.YZX)
		val newAngs = EulerAngles(
			EulerOrder.YZX,
			newPitch,
			y,
			z,
		)
		return newAngs.toQuaternion()
	}

	// check if correction overshot the true value
	// returns true if overshot
	private fun checkOverShoot(
		trueVal: Float,
		valBefore: Float,
		valAfter: Float,
	): Boolean = (trueVal - valBefore) * (trueVal - valAfter) < 0

	// get the unit vector of the given rotation
	private fun computeUnitVector(quaternion: Quaternion): Vector3 = quaternion.toMatrix().z.unit()
}

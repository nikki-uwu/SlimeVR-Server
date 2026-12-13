package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.MountingMethods
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.IkMath.hmdYawRad
import dev.slimevr.tracking.processor.ik.IkMath.mat3ToQuat
import dev.slimevr.tracking.processor.ik.IkMath.quatAngleDeg
import dev.slimevr.tracking.processor.ik.IkMath.quatToMat3
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Continuous Auto Mounting Reset backed by [UnifiedCalibrationSolver] (`fixedBoneLengths = true`).
 *
 * State machine:
 *   `IDLE -> SETTLING (1.0 s) -> STANDING (auto-lock SO(3) mean once 0.20 s windowed omega < 5 deg/s
 *   and HMD still for 1.0 s, or soft fallback at 6.0 s) -> CAPTURING (native 160-200 Hz 11-slot SoA,
 *   capped at IkCaptureBuffer.DEFAULT_MAX_FRAMES = 24,000 with in-place compaction) -> IDLE`.
 *
 * Guarantees:
 *   - Exact `0.000000 cm` bone-length invariance (`fixedBoneLengths = true`, never mutates offsets).
 *   - Full arbitrary 3D `SO(3)` mounting (including upside-down, sideways, inner-ankle, stance slouch,
 *     and end-of-capture drift absorption) across up to 11 body slots (`0..8` + `LEFT_FOOT`/`RIGHT_FOOT`).
 *   - Two-evidence `StandLock` anchor protection against post-squat UI glances.
 *   - Optical 6-DoF tracker safety (`isOpticalSafeImu`) and `O_24` accel-polarity quarantine.
 *   - Zero per-frame heap allocations during capture and `try/finally` zero retained buffers in `IDLE`.
 */
class ContinuousMountingCalibrator {
	enum class State {
		IDLE,
		SETTLING,
		STANDING,
		CAPTURING,
	}

	data class TrackerMountStatus(
		val bodyPart: String,
		val peakTiltDeg: Double,
		val planarity: Double,
		val confident: Boolean,
	)

	data class MountingResult(
		val appliedCount: Int,
		val totalCount: Int,
		val skippedParts: List<String>,
		val mermaidRefined: Boolean,
		val summary: String,
		val swapDetected: Boolean = false,
		val swapCount: Int = 0,
		val swapSnrLr: Double = 0.0,
		val swapLrConfident: Boolean = false,
		val defaultApplySwaps: Boolean = false,
		val swapCandidates: List<SwapCandidate> = emptyList(),
		val strapLockedCount: Int = 0,
		val strapTotalCount: Int = 0,
		val strapShiftedEdges: List<String> = emptyList(),
		val unverifiedEdges: List<String> = emptyList(),
		val missingMotionHints: List<String> = emptyList(),
		val armsSolved: Boolean = false,
		val armRmsCm: Double = 0.0,
	)

	data class MountingSnapshot(
		val state: String,
		val elapsedSec: Double,
		val standLocked: Boolean,
		val squatPeakDeg: Double,
		val walkFwdSamples: Int,
		val confidentCount: Int,
		val totalConnected: Int,
		val perTracker: List<TrackerMountStatus>,
		val lastResult: MountingResult?,
		val savedRecordingPath: String? = null,
		val savedRecordingName: String? = null,
		val savedRecordingBytes: Long = 0L,
		val autoStoppedAtLimit: Boolean = false,
	)

	data class FootMountOutcome(
		val qRawStand: Quaternion,
		val phiRad: Double,
		val endDriftRad: Double = 0.0,
		val confident: Boolean = false,
	)

	data class SolveOutcome(
		val valid: Boolean,
		val standLocked: Boolean,
		val qRawStand: Array<Quaternion>,
		val hmdYawStandRad: Double,
		val phiRad: DoubleArray,
		val peakTiltDeg: DoubleArray,
		val planarity: DoubleArray,
		val confident: BooleanArray,
		val connected: BooleanArray,
		val mermaidRefined: Boolean,
		val mermaidDeltaDeg: DoubleArray,
		val walkFwdSamples: Int,
		val result: MountingResult,
		val solvedStrapWarmStart: Map<String, DoubleArray>? = null,
		val solvedStrapGamma: DoubleArray? = null,
		val endDriftRad: DoubleArray? = null,
		val footOutcomes: Map<TrackerPosition, FootMountOutcome>? = null,
		val accelPolarityQuarantinedMask: Int = 0,
		val mountSigmaDeg: DoubleArray? = null,
		val mountGamma: DoubleArray? = null,
		val swapCandidates: List<SwapCandidate> = emptyList(),
		val verifiedRoleSlots: List<Int>? = null,
		val accelPolarityFaults: List<PhysicsProportionsCalibrator.AccelPolarityDiagnostic> = emptyList(),
		val rawSlotForCanonical: IntArray = IntArray(MAX_SLOTS) { it },
		val stanceDyRad: DoubleArray? = null,
		val swapSnrLr: Double = 0.0,
		val swapLrConfident: Boolean = false,
		val defaultApplySwaps: Boolean = false,
		val captureDurationSec: Double = 0.0,
		val hasSpliceBreaks: Boolean = false,
		val torsoYawTravelDeg: Double = 0.0,
		val strapFitStatus: IntArray? = null,
		val strapVerifiedMask: Int = 0,
		val strapShiftedMask: Int = 0,
		val strapFitReport: StrapPriorFitReport? = null,
		val armsSolved: Boolean = false,
		val armRmsCm: Double = 0.0,
		val squatBendFrames: Int = 0,
		val accelPolarityO24Idx: IntArray = IntArray(MAX_SLOTS),
		val accelPolarityFaultMask: Int = 0,
		val accelPolarityEvaluatedMask: Int = 0,
		val rolesSwappedToCanonical: Boolean = false,
		val polarityBindingSnapshot: PolarityBindingSnapshot? = null,
	)

	companion object {
		const val NUM_TRACKERS = 9
		const val MAX_SLOTS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		private const val STALE_IMU_NS = 100_000_000L // 100 ms
		const val SETTLING_SEC = 1.0
		const val STAND_STILL_DEG_S = 3.5
		const val STAND_HMD_STILL_DEG_S = 6.0
		const val STAND_HMD_VERT_SPEED_MPS = 0.12
		const val STAND_HMD_HOLD_DRIFT_M = 0.06
		const val STAND_WIN_SEC = 0.20
		const val STAND_WIN_MIN_SEC = 0.15
		const val STAND_STILL_HOLD_SEC = 1.0
		const val STAND_BUF_MIN_SEC = 0.8
		const val STAND_BUF_MAX_SEC = 6.0
		const val STAND_SOFT_FALLBACK_SEC = 6.0
		const val STAND_SOFT_MAX_OMEGA_DEG_S = 12.0
		const val STAND_BUF_CAP = 1400 // > 6.0 s @ 200 Hz
		const val MIN_SAMPLE_INTERVAL_NS = 5_000_000L // 200 Hz cap
		const val HEARTBEAT_INTERVAL_NS = 40_000_000L // 25 Hz quiet heartbeat
		const val SAMPLE_INTERVAL_NS = MIN_SAMPLE_INTERVAL_NS
		const val INITIAL_CAPTURE_CAP = 2048
		const val MAX_CAPTURE_FRAMES = IkCaptureBuffer.DEFAULT_MAX_FRAMES
		const val MIN_PEAK_TILT_DEG = 15.0
		const val MIN_PLANARITY = 3.0
		const val ACTIVE_TILT_DEG = 3.0
		const val SVF_FC_HZ = 4.5

		const val DEFAULT_HEAD_SHIFT_M = 0.10
		const val DEFAULT_NECK_LENGTH_M = 0.10
		const val DEFAULT_SHOULDERS_WIDTH_M = 0.35
		const val DEFAULT_SHOULDERS_DISTANCE_M = 0.08
		const val DEFAULT_UPPER_ARM_LEN_M = 0.26
		const val DEFAULT_LOWER_ARM_LEN_M = 0.26
		const val DEFAULT_UPPER_CHEST_LEN_M = 0.16
		const val DEFAULT_CHEST_LEN_M = 0.16
		const val DEFAULT_WAIST_LEN_M = 0.20
		const val DEFAULT_HIP_LEN_M = 0.04
		const val DEFAULT_UPPER_LEG_LEN_M = 0.42
		const val DEFAULT_LOWER_LEG_LEN_M = 0.50
		const val DEFAULT_HIPS_WIDTH_M = 0.26

		private const val RAD_TO_DEG = 180.0 / PI
		private const val LIVE_HIST_CAP = 64

		val BODY_PARTS = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"LEFT_UPPER_LEG",
			"RIGHT_UPPER_LEG",
			"LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG",
			"LEFT_UPPER_ARM",
			"RIGHT_UPPER_ARM",
		)

		private val BODY_PARTS_11 = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"LEFT_UPPER_LEG",
			"RIGHT_UPPER_LEG",
			"LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG",
			"LEFT_UPPER_ARM",
			"RIGHT_UPPER_ARM",
			"LEFT_FOOT",
			"RIGHT_FOOT",
		)

		val LEG_INDICES = intArrayOf(3, 4, 5, 6)

		/**
		 * Computes expected standing HMD height in meters from vertical skeleton bone segments
		 * (+0.02 m eye-to-head allowance; `1.60 m` on `DEFAULT_*` constants).
		 */
		internal fun computeExpectedStandingBodyHeightM(
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
		): Double {
			val total = neckLength + upperChestLen + chestLen + waistLen + hipLen + upperLegLen + lowerLegLen + 0.02
			return if (total.isFinite()) total.coerceIn(1.10, 2.20) else 1.60
		}

		private fun isValidHmdPos(px: Double, py: Double, pz: Double): Boolean = px.isFinite() && py.isFinite() && pz.isFinite() && (px * px + py * py + pz * pz) > 1e-8

		internal fun fillSkeletonTrackers(skeleton: HumanSkeleton, dst: Array<Tracker?>) {
			val hip = skeleton.hipTracker
			val waist = skeleton.waistTracker
			dst[0] = hip ?: waist
			dst[1] = if (hip != null) waist else null
			dst[2] = skeleton.chestTracker ?: skeleton.upperChestTracker
			dst[3] = skeleton.leftUpperLegTracker
			dst[4] = skeleton.rightUpperLegTracker
			dst[5] = skeleton.leftLowerLegTracker
			dst[6] = skeleton.rightLowerLegTracker
			dst[7] = skeleton.leftUpperArmTracker
			dst[8] = skeleton.rightUpperArmTracker
		}

		internal fun fillSkeletonTrackers11(skeleton: HumanSkeleton, dst: Array<Tracker?>) {
			// 11-slot canonical packing with 6T WAIST+CHEST pelvis fallback (slot 0 = hip ?: waist)
			val hip = skeleton.hipTracker
			val waist = skeleton.waistTracker
			dst[0] = hip ?: waist
			dst[1] = if (hip != null) waist else null
			dst[2] = skeleton.chestTracker ?: skeleton.upperChestTracker
			dst[3] = skeleton.leftUpperLegTracker
			dst[4] = skeleton.rightUpperLegTracker
			dst[5] = skeleton.leftLowerLegTracker
			dst[6] = skeleton.rightLowerLegTracker
			dst[7] = skeleton.leftUpperArmTracker
			dst[8] = skeleton.rightUpperArmTracker
			dst[9] = skeleton.leftFootTracker
			dst[10] = skeleton.rightFootTracker
		}

		internal fun getSkeletonTrackers(skeleton: HumanSkeleton): Array<Tracker?> = Array<Tracker?>(NUM_TRACKERS) { null }.also { fillSkeletonTrackers(skeleton, it) }

		internal fun getSkeletonTrackers11(skeleton: HumanSkeleton): Array<Tracker?> = Array<Tracker?>(MAX_SLOTS) { null }.also { fillSkeletonTrackers11(skeleton, it) }

		private fun pureYawQuat(q: Quaternion): Quaternion = EulerAngles(EulerOrder.YZX, 0f, hmdYawRad(q).toFloat(), 0f).toQuaternion()

		private fun shinOrHeadYawRef(shin: Tracker?, fallbackRef: Quaternion): Quaternion {
			if (shin != null && shin.status.sendData && shin.hasRotation) {
				val qShin = shin.getPhysicsRotation()
				if (IkMath.isFiniteNonZeroQuat(qShin) && qShin.sandwich(Vector3.POS_Y).y > 0.70f) {
					return pureYawQuat(qShin)
				}
			}
			return fallbackRef
		}

		private fun alignPhysicalFootTracker(foot: Tracker?, shin: Tracker?, headNowRef: Quaternion) {
			if (foot == null ||
				!foot.allowReset ||
				foot.isComputed ||
				!foot.status.sendData ||
				IkDefaults.isExternal6DofOptical(foot)
			) {
				return
			}
			val footRef = shinOrHeadYawRef(shin, headNowRef)
			if (foot.needReset || !foot.resetsHandler.hasResetApplied) {
				// Levels attachmentFix/gyroFix, aligns yawFix to calibrated shin, clears needReset
				// (clears 60-deg constraint clamp and unblocks stock FEET_MOUNTING_CALIBRATION).
				foot.resetsHandler.resetFull(footRef)
			} else {
				// Preserves existing attachmentFix and mountRotFix while re-aligning yaw to calibrated shin.
				foot.resetsHandler.resetYaw(footRef)
			}
		}

		private fun alignExtraBodyImuTracker(extra: Tracker?, headNowRef: Quaternion) {
			if (extra == null ||
				!extra.allowReset ||
				extra.isComputed ||
				extra.hasPosition ||
				!extra.status.sendData ||
				IkDefaults.isExternal6DofOptical(extra)
			) {
				return
			}
			if (extra.needReset || !extra.resetsHandler.hasResetApplied) {
				extra.resetsHandler.resetFull(headNowRef)
			}
		}

		internal fun filterStrapWarmStartForUnswapped(
			warmStart: Map<String, DoubleArray>?,
			rawSlotForCanonical: IntArray,
		): Map<String, DoubleArray>? {
			if (warmStart == null || warmStart.isEmpty()) return null
			var allKept = true
			var keptCount = 0
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				if (!warmStart.containsKey(ed.name)) continue
				val c = ed.child
				val p = ed.parent
				val childUnmoved = c in rawSlotForCanonical.indices && rawSlotForCanonical[c] == c
				val parentUnmoved = (p < 0) || (p in rawSlotForCanonical.indices && rawSlotForCanonical[p] == p)
				if (childUnmoved && parentUnmoved) {
					keptCount++
				} else {
					allKept = false
				}
			}
			if (allKept && keptCount == warmStart.size) return warmStart
			if (keptCount == 0) return null
			val filtered = LinkedHashMap<String, DoubleArray>(keptCount)
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				val arr = warmStart[ed.name] ?: continue
				val c = ed.child
				val p = ed.parent
				val childUnmoved = c in rawSlotForCanonical.indices && rawSlotForCanonical[c] == c
				val parentUnmoved = (p < 0) || (p in rawSlotForCanonical.indices && rawSlotForCanonical[p] == p)
				if (childUnmoved && parentUnmoved) {
					filtered[ed.name] = arr
				}
			}
			return if (filtered.isEmpty()) null else filtered
		}

		@JvmStatic
		@JvmOverloads
		fun buildAllowKeepMask(
			rawSlotForCanonical: IntArray,
			@Suppress("UNUSED_PARAMETER") rolesSwappedToCanonical: Boolean = false,
			accelPolarityQuarantinedMask: Int = 0,
		): BooleanArray = BooleanArray(OnlineTrackerPositionEstimator.ALL_EDGES.size) { idx ->
			val ed = OnlineTrackerPositionEstimator.ALL_EDGES[idx]
			val childUnmoved = ed.child in rawSlotForCanonical.indices && rawSlotForCanonical[ed.child] == ed.child
			val parentUnmoved = ed.parent < 0 || (ed.parent in rawSlotForCanonical.indices && rawSlotForCanonical[ed.parent] == ed.parent)
			val childClean = (accelPolarityQuarantinedMask and (1 shl ed.child)) == 0
			val parentClean = ed.parent < 0 || (accelPolarityQuarantinedMask and (1 shl ed.parent)) == 0
			childUnmoved && parentUnmoved && childClean && parentClean
		}

		private val DEFAULT_POS_11 = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
			TrackerPosition.LEFT_FOOT,
			TrackerPosition.RIGHT_FOOT,
		)

		@JvmStatic
		@JvmOverloads
		fun applyCanonicalRolePermutationToSkeleton(
			skeleton: HumanSkeleton,
			rawSlotForCanonical: IntArray,
			maxSlots: Int = MAX_SLOTS,
		): Boolean {
			val lim = min(min(maxSlots, MAX_SLOTS), rawSlotForCanonical.size)
			val trackers11 = arrayOfNulls<Tracker>(MAX_SLOTS).also { fillSkeletonTrackers11(skeleton, it) }
			val origPos = Array<TrackerPosition?>(MAX_SLOTS) { k -> trackers11[k]?.trackerPosition }
			val seenRaw = BooleanArray(MAX_SLOTS)
			var anyDiff = false
			for (c in 0 until lim) {
				val r = rawSlotForCanonical[c]
				if (r !in 0 until MAX_SLOTS) continue
				if (trackers11[r] == null) continue
				if (seenRaw[r]) return false
				seenRaw[r] = true
				if (r != c) anyDiff = true
			}
			if (!anyDiff) return false
			val modified = ArrayList<Tracker>(lim)
			for (c in 0 until lim) {
				val r = rawSlotForCanonical[c]
				if (r !in 0 until MAX_SLOTS || r == c) continue
				val tr = trackers11[r] ?: continue
				tr.trackerPosition = origPos[c] ?: DEFAULT_POS_11[c]
				modified.add(tr)
			}
			if (modified.isEmpty()) return false
			val srv = skeleton.humanPoseManager.server
			val fb = skeleton.highRateRecorder.fallbackTrackersOverride
			val syncList = srv?.allTrackers
				?: fb
				?: FirstTimeSetupCalibrator.collectAllTrackersForSync(skeleton, modified)
			skeleton.setTrackersFromList(syncList)
			if (srv != null) {
				for (i in 0 until modified.size) {
					val tr = modified[i]
					srv.humanPoseManager.trackerUpdated(tr)
					srv.configManager.vrConfig.writeTrackerConfig(tr)
				}
				srv.refreshTrackersDriftCompensationEnabled()
				srv.configManager.saveConfig()
				srv.updateSkeletonModel()
			}
			return true
		}

		@JvmStatic
		@JvmOverloads
		fun clampEndDriftRad(
			driftRad: Double,
			slot: Int,
			captureDurationSec: Double = 0.0,
			hasSpliceBreaks: Boolean = false,
			torsoYawTravelDeg: Double = 0.0,
		): Double {
			if (!driftRad.isFinite()) return 0.0
			if (hasSpliceBreaks) {
				return driftRad.coerceIn(-UnifiedCalibrationSolver.DRIFT_BOUND_RAD, UnifiedCalibrationSolver.DRIFT_BOUND_RAD)
			}
			val isArm = slot == UnifiedCalibrationSolver.SLOT_L_UA || slot == UnifiedCalibrationSolver.SLOT_R_UA
			val travOk = if (torsoYawTravelDeg.isFinite()) torsoYawTravelDeg else 0.0
			val lim = if (captureDurationSec.isFinite() && captureDurationSec > 0.0) {
				if (isArm &&
					captureDurationSec < UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_SEC &&
					travOk < UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG
				) {
					return 0.0
				}
				UnifiedCalibrationSolver.maxPhysicalDriftRad(captureDurationSec, isArm)
			} else {
				UnifiedCalibrationSolver.DRIFT_BOUND_RAD
			}
			return driftRad.coerceIn(-lim, lim)
		}

		private fun applyFootMountingToTrackers11(
			outcome: SolveOutcome,
			trackers11: Array<Tracker?>,
			rolesSwappedToCanonical: Boolean,
			mountedMaskOut: IntArray?,
		): Int {
			val footMap = outcome.footOutcomes ?: return 0
			if (footMap.isEmpty()) return 0
			val worldYawStandRad = outcome.hmdYawStandRad
			val capDur = outcome.captureDurationSec
			val hasSplice = outcome.hasSpliceBreaks
			val torsoTrav = outcome.torsoYawTravelDeg
			var applied = 0
			val slots = intArrayOf(
				UnifiedCalibrationSolver.SLOT_L_FOOT,
				UnifiedCalibrationSolver.SLOT_R_FOOT,
			)
			val positions = arrayOf(
				TrackerPosition.LEFT_FOOT,
				TrackerPosition.RIGHT_FOOT,
			)
			for (i in 0 until 2) {
				val fo = footMap[positions[i]] ?: continue
				val canSlot = slots[i]
				val targetSlot = if (rolesSwappedToCanonical) {
					canSlot
				} else {
					outcome.rawSlotForCanonical.getOrElse(canSlot) { canSlot }
				}
				if (targetSlot !in 0 until MAX_SLOTS) continue
				val tr = trackers11[targetSlot] ?: continue
				if (!tr.status.sendData || !tr.allowMounting || IkDefaults.isExternal6DofOptical(tr)) continue
				if (fo.confident) {
					val driftF = clampEndDriftRad(fo.endDriftRad, canSlot, capDur, hasSplice, torsoTrav)
					val hmdYawEff = worldYawStandRad - driftF
					tr.resetsHandler.applyContinuousMountingFromStand(
						qRawStand = fo.qRawStand,
						hmdYawStandRad = hmdYawEff.toFloat(),
						mountPhiRad = fo.phiRad.toFloat(),
					)
					if (mountedMaskOut != null) {
						mountedMaskOut[0] = mountedMaskOut[0] or (1 shl targetSlot)
					}
					applied++
				}
			}
			return applied
		}

		@JvmStatic
		@JvmOverloads
		fun applyOutcomeToSkeleton(
			outcome: SolveOutcome,
			skeleton: HumanSkeleton,
			resetSource: String = "ContinuousAutoMount",
			rolesSwappedToCanonical: Boolean = false,
		): Int {
			val trackers11 = arrayOfNulls<Tracker>(MAX_SLOTS).also { fillSkeletonTrackers11(skeleton, it) }
			val worldYawStandRad = outcome.hmdYawStandRad
			val refStand = EulerAngles(EulerOrder.YZX, 0f, worldYawStandRad.toFloat(), 0f).toQuaternion()
			val head = skeleton.headTracker
			val headNowRef = if (head != null && head.status.sendData && head.hasRotation) {
				val hq = head.getRotation()
				if (IkMath.isFiniteNonZeroQuat(hq)) pureYawQuat(hq) else refStand
			} else {
				refStand
			}
			var actuallyApplied = 0
			var handledPhysicalMask = 0
			val mountedPhysicalMask = IntArray(1)
			for (c in 0 until NUM_TRACKERS) {
				val targetSlot = if (rolesSwappedToCanonical) {
					c
				} else {
					outcome.rawSlotForCanonical.getOrElse(c) { c }
				}
				if (targetSlot !in 0 until MAX_SLOTS) continue
				val tr = trackers11[targetSlot] ?: continue
				if (!tr.status.sendData || IkDefaults.isExternal6DofOptical(tr)) continue
				handledPhysicalMask = handledPhysicalMask or (1 shl targetSlot)
				if (outcome.confident[c] && tr.allowMounting) {
					val rawDriftC = outcome.endDriftRad?.getOrNull(c) ?: 0.0
					val driftC = clampEndDriftRad(
						rawDriftC,
						c,
						outcome.captureDurationSec,
						outcome.hasSpliceBreaks,
						outcome.torsoYawTravelDeg,
					)
					val hmdYawEff = worldYawStandRad - driftC
					val armStanceDy = if (c == 7 || c == 8) {
						val dy = outcome.stanceDyRad?.getOrNull(c)
						if (dy != null && dy.isFinite()) dy.coerceIn(-Math.PI / 4.0, Math.PI / 4.0).toFloat() else 0f
					} else {
						0f
					}
					tr.resetsHandler.applyContinuousMountingFromStand(
						qRawStand = outcome.qRawStand[c],
						hmdYawStandRad = hmdYawEff.toFloat(),
						mountPhiRad = outcome.phiRad[c].toFloat(),
						yawResetOffsetRad = armStanceDy,
					)
					mountedPhysicalMask[0] = mountedPhysicalMask[0] or (1 shl targetSlot)
					actuallyApplied++
				} else if (!outcome.confident[c] && tr.allowReset && tr.needReset) {
					// Never leave a skipped unconfident physical IMU unreset on a mismatched heading!
					// Align against current HMD yaw (matching live tr.getRawRotation()), never stale refStand.
					tr.resetsHandler.resetFull(headNowRef)
				}
			}
			actuallyApplied += applyFootMountingToTrackers11(
				outcome = outcome,
				trackers11 = trackers11,
				rolesSwappedToCanonical = rolesSwappedToCanonical,
				mountedMaskOut = mountedPhysicalMask,
			)
			for (r in 0 until NUM_TRACKERS) {
				if ((handledPhysicalMask and (1 shl r)) != 0) continue
				if ((mountedPhysicalMask[0] and (1 shl r)) != 0) continue
				val tr = trackers11[r] ?: continue
				if (!tr.status.sendData || IkDefaults.isExternal6DofOptical(tr)) continue
				if (tr.allowReset && tr.needReset) {
					tr.resetsHandler.resetFull(headNowRef)
				}
			}

			if (actuallyApplied > 0) {
				// Align unsolved physical foot trackers and any un-reset extra body IMUs against current upright shin/HMD yaw
				// (never stale refStand, and never mark feetResetMountingCompleted = true).
				val leftFootSolved = (mountedPhysicalMask[0] and (1 shl UnifiedCalibrationSolver.SLOT_L_FOOT)) != 0
				val rightFootSolved = (mountedPhysicalMask[0] and (1 shl UnifiedCalibrationSolver.SLOT_R_FOOT)) != 0
				if (!leftFootSolved) {
					alignPhysicalFootTracker(skeleton.leftFootTracker, skeleton.leftLowerLegTracker, headNowRef)
				}
				if (!rightFootSolved) {
					alignPhysicalFootTracker(skeleton.rightFootTracker, skeleton.rightLowerLegTracker, headNowRef)
				}
				alignExtraBodyImuTracker(skeleton.neckTracker, headNowRef)
				if (skeleton.chestTracker != null) {
					alignExtraBodyImuTracker(skeleton.upperChestTracker, headNowRef)
				}
				alignExtraBodyImuTracker(skeleton.leftLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.leftShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.leftHandTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightHandTracker, headNowRef)

				skeleton.legTweaks.resetBuffer()
				skeleton.localizer.reset()
				skeleton.highRateRecorder.onResetEvent("mounting", resetSource)
				val srv = skeleton.humanPoseManager.server
				if (srv != null) {
					srv.configManager.vrConfig.resetsConfig.lastMountingMethod = MountingMethods.AUTOMATIC
					srv.trackingChecklistManager.resetMountingCompleted = true
					srv.configManager.saveConfig()
				}
			}
			return actuallyApplied
		}

		private fun invalidOutcome(
			connCopy: BooleanArray,
			reason: String,
			slotMountableFlags: BooleanArray? = null,
			standLocked: Boolean = false,
		): SolveOutcome {
			val conn9 = BooleanArray(NUM_TRACKERS) { k -> connCopy.getOrElse(k) { false } }
			val mountableIndices = connCopy.indices.filter { k ->
				connCopy[k] && (slotMountableFlags == null || k !in slotMountableFlags.indices || slotMountableFlags[k])
			}
			val totalConnected = mountableIndices.size
			val skipped = mountableIndices.map { BODY_PARTS_11.getOrElse(it) { "SLOT_$it" } }
			val hints = if (!standLocked) listOf("Stand still for 2-3 seconds at the start") else emptyList()
			val res = MountingResult(0, totalConnected, skipped, false, reason, missingMotionHints = hints)
			return SolveOutcome(
				valid = false,
				standLocked = standLocked,
				qRawStand = Array(NUM_TRACKERS) { Quaternion.IDENTITY },
				hmdYawStandRad = 0.0,
				phiRad = DoubleArray(NUM_TRACKERS),
				peakTiltDeg = DoubleArray(NUM_TRACKERS),
				planarity = DoubleArray(NUM_TRACKERS),
				confident = BooleanArray(NUM_TRACKERS),
				connected = conn9,
				mermaidRefined = false,
				mermaidDeltaDeg = DoubleArray(NUM_TRACKERS),
				walkFwdSamples = 0,
				result = res,
			)
		}

		private fun buildInitialBones13(
			headShift: Double,
			neckLength: Double,
			shouldersWidth: Double,
			shouldersDistance: Double,
			upperArmLength: Double,
			lowerArmLength: Double,
			upperChestLen: Double,
			chestLen: Double,
			waistLen: Double,
			hipLen: Double,
			upperLegLen: Double,
			lowerLegLen: Double,
			hipsWidth: Double,
		): DoubleArray = DoubleArray(UnifiedCalibrationSolver.NUM_BONES).also { b ->
			b[UnifiedCalibrationSolver.BONE_HEAD] = headShift
			b[UnifiedCalibrationSolver.BONE_NECK] = neckLength
			b[UnifiedCalibrationSolver.BONE_UPPER_CHEST] = upperChestLen
			b[UnifiedCalibrationSolver.BONE_CHEST] = chestLen
			b[UnifiedCalibrationSolver.BONE_WAIST] = waistLen
			b[UnifiedCalibrationSolver.BONE_HIP] = hipLen
			b[UnifiedCalibrationSolver.BONE_UPPER_LEG] = upperLegLen
			b[UnifiedCalibrationSolver.BONE_LOWER_LEG] = lowerLegLen
			b[UnifiedCalibrationSolver.BONE_HIPS_WIDTH] = hipsWidth
			b[UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH] = shouldersWidth
			b[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE] = shouldersDistance
			b[UnifiedCalibrationSolver.BONE_UPPER_ARM] = upperArmLength
			b[UnifiedCalibrationSolver.BONE_LOWER_ARM] = lowerArmLength
		}

		private fun detectStatusFromBones13(bones13: DoubleArray): PhysicsProportionsCalibrator.ProportionsStatus {
			val heightM = bones13[UnifiedCalibrationSolver.BONE_NECK] +
				bones13[UnifiedCalibrationSolver.BONE_UPPER_CHEST] +
				bones13[UnifiedCalibrationSolver.BONE_CHEST] +
				bones13[UnifiedCalibrationSolver.BONE_WAIST] +
				bones13[UnifiedCalibrationSolver.BONE_HIP] +
				bones13[UnifiedCalibrationSolver.BONE_UPPER_LEG] +
				bones13[UnifiedCalibrationSolver.BONE_LOWER_LEG]
			val scale = if (PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M > 0.1) {
				heightM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M
			} else {
				1.0
			}
			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			val scalableIdx = intArrayOf(
				UnifiedCalibrationSolver.BONE_NECK,
				UnifiedCalibrationSolver.BONE_UPPER_CHEST,
				UnifiedCalibrationSolver.BONE_CHEST,
				UnifiedCalibrationSolver.BONE_WAIST,
				UnifiedCalibrationSolver.BONE_HIP,
				UnifiedCalibrationSolver.BONE_UPPER_LEG,
				UnifiedCalibrationSolver.BONE_LOWER_LEG,
				UnifiedCalibrationSolver.BONE_UPPER_ARM,
				UnifiedCalibrationSolver.BONE_LOWER_ARM,
			)
			val scalableDef = doubleArrayOf(
				SkeletonConfigOffsets.NECK.defaultValue.toDouble(),
				SkeletonConfigOffsets.UPPER_CHEST.defaultValue.toDouble(),
				SkeletonConfigOffsets.CHEST.defaultValue.toDouble(),
				SkeletonConfigOffsets.WAIST.defaultValue.toDouble(),
				SkeletonConfigOffsets.HIP.defaultValue.toDouble(),
				SkeletonConfigOffsets.UPPER_LEG.defaultValue.toDouble(),
				SkeletonConfigOffsets.LOWER_LEG.defaultValue.toDouble(),
				SkeletonConfigOffsets.UPPER_ARM.defaultValue.toDouble(),
				SkeletonConfigOffsets.LOWER_ARM.defaultValue.toDouble(),
			)
			for (i in scalableIdx.indices) {
				val v = bones13[scalableIdx[i]]
				val d = scalableDef[i]
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			val fixedIdx = intArrayOf(
				UnifiedCalibrationSolver.BONE_HEAD,
				UnifiedCalibrationSolver.BONE_HIPS_WIDTH,
				UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH,
				UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE,
			)
			val fixedDef = doubleArrayOf(
				SkeletonConfigOffsets.HEAD.defaultValue.toDouble(),
				SkeletonConfigOffsets.HIPS_WIDTH.defaultValue.toDouble(),
				SkeletonConfigOffsets.SHOULDERS_WIDTH.defaultValue.toDouble(),
				SkeletonConfigOffsets.SHOULDERS_DISTANCE.defaultValue.toDouble(),
			)
			for (i in fixedIdx.indices) {
				val v = bones13[fixedIdx[i]]
				val d = fixedDef[i]
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}
			return when {
				maxRawCm < 0.3 -> PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> PhysicsProportionsCalibrator.ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED
			}
		}

		private class StrapMotionDiagnostics(
			val strapLockedCount: Int,
			val strapTotalCount: Int,
			val strapShiftedEdges: List<String>,
			val unverifiedEdges: List<String>,
			val missingMotionHints: List<String>,
		)

		private fun isSlotEligibleForMotionHints(
			res: UnifiedCalibrationSolver.SolveResult,
			slotMountableFlags: BooleanArray?,
			qMask: Int,
			s: Int,
		): Boolean {
			if (!res.connected[s]) return false
			if ((qMask and (1 shl s)) != 0) return false
			val rawS = if (s < res.rawSlotForCanonical.size) res.rawSlotForCanonical[s] else s
			if (slotMountableFlags != null && rawS in slotMountableFlags.indices && !slotMountableFlags[rawS]) {
				return false
			}
			return true
		}

		private fun buildStrapAndMotionDiagnostics(
			res: UnifiedCalibrationSolver.SolveResult,
			fitRep: StrapPriorFitReport,
			standLockedEff: Boolean,
			slotMountableFlags: BooleanArray?,
		): StrapMotionDiagnostics {
			val stArr = fitRep.statusCode
			val sgArr = fitRep.strapGamma
			val mcgArr = fitRep.minCompGamma
			val vMask = fitRep.verifiedMask
			val qMask = res.accelPolarityQuarantinedMask

			val hasHip = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 0)
			val hasWaist = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 1)
			val hasChest = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 2)
			val hasLth = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 3)
			val hasRth = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 4)
			val hasLsh = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 5)
			val hasRsh = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, 6)
			val hasLua = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, UnifiedCalibrationSolver.SLOT_L_UA)
			val hasRua = isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, UnifiedCalibrationSolver.SLOT_R_UA)

			val activeEdges = ArrayList<Int>(8)
			when {
				hasHip && hasWaist && hasChest -> {
					activeEdges.add(0)
					activeEdges.add(1)
				}

				hasWaist && hasChest -> activeEdges.add(1)

				hasHip && hasChest -> activeEdges.add(8)

				hasHip && hasWaist -> activeEdges.add(0)
			}
			if (hasHip && hasLth) activeEdges.add(2)
			if (hasHip && hasRth) activeEdges.add(3)
			if (hasLth && hasLsh) activeEdges.add(4)
			if (hasRth && hasRsh) activeEdges.add(5)
			if (hasChest && hasLua) activeEdges.add(6)
			if (hasChest && hasRua) activeEdges.add(7)

			var strapLockedCnt = 0
			val strapShiftedEdges = ArrayList<String>(activeEdges.size)
			val unverifiedEdges = ArrayList<String>(activeEdges.size)
			for (e in activeEdges) {
				if ((vMask and (1 shl e)) != 0) {
					strapLockedCnt++
				} else {
					unverifiedEdges.add(OnlineTrackerPositionEstimator.ALL_EDGES[e].name)
				}
				if (stArr[e] == StrapFitCode.PRIOR_MISMATCH_SHIFTED.code) {
					strapShiftedEdges.add(OnlineTrackerPositionEstimator.ALL_EDGES[e].name)
				}
			}

			val missingHints = ArrayList<String>(6)
			if (qMask != 0) {
				val faultNames = ArrayList<String>(4)
				for (s in 0 until NUM_TRACKERS) {
					if ((qMask and (1 shl s)) != 0 && res.connected[s]) faultNames.add(BODY_PARTS_11[s])
				}
				if (faultNames.isEmpty()) {
					for (s in BODY_PARTS_11.indices) {
						if ((qMask and (1 shl s)) != 0) faultNames.add(BODY_PARTS_11[s])
					}
				}
				val partsStr = if (faultNames.isNotEmpty()) {
					faultNames.joinToString(", ")
				} else {
					"mask=0x${qMask.toString(16)}"
				}
				missingHints.add("Accelerometer polarity/sensor fault detected on $partsStr - update firmware or check tracker orientation")
			}
			if (!standLockedEff) {
				missingHints.add("Stand still for 2-3 seconds at the start")
			}
			if (hasChest && (hasHip || hasWaist)) {
				var torsoWeak = false
				for (e in activeEdges) {
					if (e == 0 || e == 1 || e == 8) {
						if ((vMask and (1 shl e)) == 0 &&
							(mcgArr[e] < 0.35 || sgArr[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH)
						) {
							torsoWeak = true
							break
						}
					}
				}
				var torsoUnconf = false
				for (s in 0..2) {
					if (isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, s) && !res.mountConfident[s]) {
						torsoUnconf = true
						break
					}
				}
				if (res.squatBendFrames < 15 || torsoWeak || torsoUnconf) {
					missingHints.add("Add a squat/forward bow with a gentle torso twist")
				}
			}
			var hasLegEdges = false
			var legWeak = false
			for (e in activeEdges) {
				if (e in 2..5) {
					hasLegEdges = true
					if ((vMask and (1 shl e)) == 0 &&
						(mcgArr[e] < 0.35 || sgArr[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH)
					) {
						legWeak = true
					}
				}
			}
			var legUnconf = false
			for (s in 3..6) {
				if (isSlotEligibleForMotionHints(res, slotMountableFlags, qMask, s) && !res.mountConfident[s]) {
					legUnconf = true
					break
				}
			}
			if ((hasLegEdges && legWeak) || legUnconf) {
				missingHints.add("Take 2-4 steps with a turn or knee raise")
			}
			if (hasLua || hasRua) {
				var hasArmEdges = false
				var armWeak = false
				for (e in activeEdges) {
					if (e == 6 || e == 7) {
						hasArmEdges = true
						if ((vMask and (1 shl e)) == 0 &&
							(mcgArr[e] < 0.35 || sgArr[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH)
						) {
							armWeak = true
						}
					}
				}
				val armUnconf = (hasLua && !res.mountConfident[UnifiedCalibrationSolver.SLOT_L_UA]) ||
					(hasRua && !res.mountConfident[UnifiedCalibrationSolver.SLOT_R_UA])
				val hasArmHandObs = res.armFrames > 0
				if ((hasArmHandObs && !res.armsSolved) || (hasArmEdges && armWeak) || armUnconf) {
					missingHints.add("Sweep bent elbows (70-130 deg) with a raised arc and bicep curl")
				}
			}
			if (strapShiftedEdges.isNotEmpty()) {
				missingHints.add("Shifted strap detected on ${strapShiftedEdges.joinToString(", ")} - re-run with full movement to lock")
			}
			return StrapMotionDiagnostics(
				strapLockedCount = strapLockedCnt,
				strapTotalCount = activeEdges.size,
				strapShiftedEdges = strapShiftedEdges,
				unverifiedEdges = unverifiedEdges,
				missingMotionHints = missingHints,
			)
		}

		internal data class OtpePriorContext(
			val uNomPriors: Array<DoubleArray>?,
			val usingLearnedU: Boolean,
			val priorValidMask: Int,
			val priorRRightOldQ4: DoubleArray?,
			val priorHasMnt: BooleanArray?,
		)

		internal fun extractOtpePriorContext(
			trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		): OtpePriorContext {
			if (trackerPositionEstimator == null) {
				return OtpePriorContext(null, false, 0, null, null)
			}
			var learnedCount = 0
			var priorValidMask = 0
			val uNom = Array(IkDefaults.TOTAL_EDGE_SLOTS) { e ->
				DoubleArray(6).also { dst ->
					val useLearned = trackerPositionEstimator.isEdgeGreen(e) ||
						trackerPositionEstimator.isEdgeWarmTrusted(e)
					if (useLearned) {
						trackerPositionEstimator.copyEdgeU(e, dst)
						learnedCount++
						priorValidMask = priorValidMask or (1 shl e)
					} else {
						trackerPositionEstimator.copyEdgePrior(e, dst)
					}
				}
			}
			val priorRRightOldQ4 = DoubleArray(NUM_TRACKERS * 4).also {
				trackerPositionEstimator.copyLastMountRotQ4(it)
			}
			val priorHasMnt = BooleanArray(NUM_TRACKERS).also {
				trackerPositionEstimator.copyHasMountFlags(it)
			}
			return OtpePriorContext(
				uNomPriors = uNom,
				usingLearnedU = (learnedCount > 0),
				priorValidMask = priorValidMask,
				priorRRightOldQ4 = priorRRightOldQ4,
				priorHasMnt = priorHasMnt,
			)
		}

		internal fun mergeOtpeWarmStartFromOutcome(
			trackerPositionEstimator: OnlineTrackerPositionEstimator?,
			skeleton: HumanSkeleton,
			outcome: SolveOutcome,
			warmStart: Map<String, DoubleArray>?,
			rolesSwappedToCanonical: Boolean,
			preserveColdWarmStart: Boolean = false,
		) {
			if (trackerPositionEstimator == null || (warmStart == null && outcome.solvedStrapGamma == null)) return
			trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
			val keepMask = buildAllowKeepMask(
				rawSlotForCanonical = outcome.rawSlotForCanonical,
				rolesSwappedToCanonical = rolesSwappedToCanonical,
				accelPolarityQuarantinedMask = outcome.accelPolarityQuarantinedMask,
			)
			var effWarm: LinkedHashMap<String, DoubleArray>? = warmStart?.let { LinkedHashMap(it) }
			val effGam: DoubleArray? = outcome.solvedStrapGamma?.copyOf()
			var effVmask = 0
			var effSmask = 0
			val fitRep = outcome.strapFitReport
			val qMask = outcome.accelPolarityQuarantinedMask
			val rawMap = outcome.rawSlotForCanonical
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				val e = ed.index
				val ps = ed.parent
				val cs = ed.child
				val mntOk = ps < outcome.confident.size &&
					cs < outcome.confident.size &&
					outcome.confident[ps] &&
					outcome.confident[cs]
				if (!mntOk) {
					effWarm?.remove(ed.name)
					if (effGam != null && e < effGam.size) effGam[e] = 0.0
					continue
				}
				if (fitRep == null) continue
				if ((qMask and ((1 shl ps) or (1 shl cs))) != 0) continue
				val unmoved = ps < rawMap.size && cs < rawMap.size && rawMap[ps] == ps && rawMap[cs] == cs
				val stE = fitRep.statusCode[e]
				val canKeep = if (e < keepMask.size) keepMask[e] else true
				when (stE) {
					StrapFitCode.CONVERGED_SOLVE.code -> {
						val uRes = fitRep.uResolved[ed.name]
						if ((rolesSwappedToCanonical || unmoved) && uRes != null) {
							if (effWarm == null) effWarm = LinkedHashMap()
							effWarm[ed.name] = uRes
							effVmask = effVmask or (1 shl e)
						}
					}

					StrapFitCode.VERIFIED_PRIOR.code -> {
						val uRes = fitRep.uResolved[ed.name]
						if (canKeep && unmoved && uRes != null) {
							if (effWarm == null) effWarm = LinkedHashMap()
							effWarm[ed.name] = uRes
							effVmask = effVmask or (1 shl e)
						}
					}

					StrapFitCode.PRIOR_MISMATCH_SHIFTED.code -> {
						if (canKeep && unmoved) {
							effSmask = effSmask or (1 shl e)
							effWarm?.remove(ed.name)
						}
					}

					StrapFitCode.REUSED_UNVERIFIED.code -> {
						if (effGam != null && e < effGam.size) effGam[e] = 0.0
						val uRes = fitRep.uResolved[ed.name]
						if (canKeep && unmoved) {
							if (uRes != null) {
								if (effWarm == null) effWarm = LinkedHashMap()
								effWarm[ed.name] = uRes
							} else {
								effWarm?.remove(ed.name)
							}
						} else {
							effWarm?.remove(ed.name)
						}
					}

					StrapFitCode.COLD_UNOBSERVED.code -> {
						val estWasTrusted = trackerPositionEstimator.isEdgeGreen(e) ||
							trackerPositionEstimator.isEdgeWarmTrusted(e)
						if (!preserveColdWarmStart || (estWasTrusted && canKeep)) {
							effWarm?.remove(ed.name)
							if (effGam != null && e < effGam.size) effGam[e] = 0.0
						}
					}
				}
			}

			if (effGam != null) {
				trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					savedOffsets = effWarm,
					strapGamma = effGam,
					skeleton = skeleton,
					allowKeepMask = keepMask,
					verifiedMask = effVmask,
					shiftedMask = effSmask,
				)
			} else if (effWarm != null) {
				trackerPositionEstimator.loadWarmStartDoubleArrays(
					savedOffsets = effWarm,
					strapGamma = null,
					skeleton = skeleton,
					allowKeepMask = keepMask,
					verifiedMask = effVmask,
					shiftedMask = effSmask,
				)
				trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
			}
		}

		internal fun computePriorValidMask(uArr: Array<DoubleArray>?): Int {
			if (uArr == null) return 0
			var mask = 0
			val nRows = min(IkDefaults.TOTAL_EDGE_SLOTS, uArr.size)
			for (eIdx in 0 until nRows) {
				val r = uArr[eIdx]
				if (r.size < 6) continue
				val v0 = r[0]
				val v1 = r[1]
				val v2 = r[2]
				val v3 = r[3]
				val v4 = r[4]
				val v5 = r[5]
				val normSq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5
				if (normSq.isFinite() &&
					normSq > 1e-8 &&
					OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, v0, v1, v2, v3, v4, v5)
				) {
					mask = mask or (1 shl eIdx)
				}
			}
			return mask
		}

		private fun buildOutcomeFromUnified(
			res: UnifiedCalibrationSolver.SolveResult,
			connHint: BooleanArray,
			standLockedOverride: Boolean,
			slotMountableFlags: BooleanArray? = null,
			captureDurationSec: Double = 0.0,
			hasSpliceBreaks: Boolean = false,
			strapFitReport: StrapPriorFitReport? = null,
			torsoYawTravelDeg: Double = 0.0,
			polarityBindingSnapshot: PolarityBindingSnapshot? = null,
		): SolveOutcome {
			if (!res.solved) {
				return invalidOutcome(
					connCopy = connHint,
					reason = res.message,
					slotMountableFlags = slotMountableFlags,
					standLocked = standLockedOverride && res.standLocked,
				)
			}
			var appliedCount = 0
			var totalCount = 0
			val skippedParts = ArrayList<String>(MAX_SLOTS)
			for (k in 0 until MAX_SLOTS) {
				if (res.connected[k]) {
					val rawSlot = res.rawSlotForCanonical.getOrElse(k) { k }
					val isMountable = if (slotMountableFlags != null && rawSlot in slotMountableFlags.indices) {
						slotMountableFlags[rawSlot]
					} else {
						true
					}
					if (!isMountable) continue
					totalCount++
					if (res.mountConfident[k]) {
						appliedCount++
					} else {
						skippedParts.add(BODY_PARTS_11[k])
					}
				}
			}
			val valid = appliedCount > 0
			val summary = if (!valid) {
				"No trackers had sufficient motion to mount ($totalCount connected)"
			} else if (skippedParts.isEmpty()) {
				"Unified Auto-Mount solved $appliedCount/$totalCount trackers"
			} else {
				"Unified Auto-Mount solved $appliedCount/$totalCount trackers (skipped: ${skippedParts.joinToString(", ")})"
			}

			val cleanTorsoTrav = if (torsoYawTravelDeg.isFinite()) torsoYawTravelDeg else 0.0
			val footOutcomes = LinkedHashMap<TrackerPosition, FootMountOutcome>(2)
			if (res.connected[UnifiedCalibrationSolver.SLOT_L_FOOT]) {
				val k = UnifiedCalibrationSolver.SLOT_L_FOOT
				footOutcomes[TrackerPosition.LEFT_FOOT] = FootMountOutcome(
					qRawStand = res.qRawStandEff[k],
					phiRad = -res.alphaRad[k],
					endDriftRad = clampEndDriftRad(res.endDriftRad[k], k, captureDurationSec, hasSpliceBreaks, cleanTorsoTrav),
					confident = res.mountConfident[k],
				)
			}
			if (res.connected[UnifiedCalibrationSolver.SLOT_R_FOOT]) {
				val k = UnifiedCalibrationSolver.SLOT_R_FOOT
				footOutcomes[TrackerPosition.RIGHT_FOOT] = FootMountOutcome(
					qRawStand = res.qRawStandEff[k],
					phiRad = -res.alphaRad[k],
					endDriftRad = clampEndDriftRad(res.endDriftRad[k], k, captureDurationSec, hasSpliceBreaks, cleanTorsoTrav),
					confident = res.mountConfident[k],
				)
			}
			val polarityDiagnostics = res.accelPolarityFaults.map { f ->
				PhysicsProportionsCalibrator.AccelPolarityDiagnostic(
					slot = f.slot,
					bodyPart = BODY_PARTS_11.getOrElse(f.slot) { "SLOT_${f.slot}" },
					o24Index = f.o24Index,
					label = f.label,
					votes = f.votes,
					r2 = f.r2,
					vertCorr = f.vertCorr,
				)
			}

			val swCands = res.swapCandidates
			val swSnr = res.swapSnrLr
			val swLrc = res.swapLrConfident
			val swDef = BlindTrackerAutoId.defaultApplySwapsForCandidates(swCands, swSnr, hasUnassigned = false)
			val fitRep = strapFitReport ?: UnifiedCalibrationSolver.buildEmptyStrapFitReport(res.strapGamma)
			val standLockedEff = standLockedOverride && res.standLocked
			val diag = buildStrapAndMotionDiagnostics(res, fitRep, standLockedEff, slotMountableFlags)
			val mntResult = MountingResult(
				appliedCount = appliedCount,
				totalCount = totalCount,
				skippedParts = skippedParts,
				mermaidRefined = res.mermaidRefined,
				summary = summary,
				swapDetected = swCands.isNotEmpty(),
				swapCount = swCands.size,
				swapSnrLr = swSnr,
				swapLrConfident = swLrc,
				defaultApplySwaps = swDef,
				swapCandidates = swCands,
				strapLockedCount = diag.strapLockedCount,
				strapTotalCount = diag.strapTotalCount,
				strapShiftedEdges = diag.strapShiftedEdges,
				unverifiedEdges = diag.unverifiedEdges,
				missingMotionHints = diag.missingMotionHints,
				armsSolved = res.armsSolved,
				armRmsCm = res.armRmsCm,
			)
			val cleanCapDur = if (captureDurationSec.isFinite()) captureDurationSec else 0.0
			return SolveOutcome(
				valid = valid,
				standLocked = standLockedEff,
				qRawStand = Array(NUM_TRACKERS) { res.qRawStandEff[it] },
				hmdYawStandRad = res.worldYawStandRad,
				phiRad = DoubleArray(NUM_TRACKERS) { -res.alphaRad[it] },
				peakTiltDeg = DoubleArray(NUM_TRACKERS) { res.peakTiltDeg[it] },
				planarity = DoubleArray(NUM_TRACKERS) { res.planarity[it] },
				confident = BooleanArray(NUM_TRACKERS) { res.mountConfident[it] },
				connected = BooleanArray(NUM_TRACKERS) { res.connected[it] },
				mermaidRefined = res.mermaidRefined,
				mermaidDeltaDeg = DoubleArray(NUM_TRACKERS) { res.mermaidDeltaDeg[it] },
				walkFwdSamples = res.walkFwdSamples,
				result = mntResult,
				solvedStrapWarmStart = res.strapWarmStart,
				solvedStrapGamma = res.strapGamma.copyOf(IkDefaults.TOTAL_EDGE_SLOTS),
				endDriftRad = DoubleArray(NUM_TRACKERS) { k ->
					clampEndDriftRad(res.endDriftRad[k], k, captureDurationSec, hasSpliceBreaks, cleanTorsoTrav)
				},
				footOutcomes = if (footOutcomes.isNotEmpty()) footOutcomes else null,
				accelPolarityQuarantinedMask = res.accelPolarityQuarantinedMask,
				mountSigmaDeg = DoubleArray(NUM_TRACKERS) { res.mountSigmaDeg[it] },
				mountGamma = DoubleArray(NUM_TRACKERS) { res.mountGamma[it] },
				swapCandidates = swCands,
				verifiedRoleSlots = res.predictedSlots.toList(),
				accelPolarityFaults = polarityDiagnostics,
				rawSlotForCanonical = res.rawSlotForCanonical.copyOf(MAX_SLOTS),
				stanceDyRad = DoubleArray(NUM_TRACKERS) { res.stanceDyRad[it] },
				swapSnrLr = swSnr,
				swapLrConfident = swLrc,
				defaultApplySwaps = swDef,
				captureDurationSec = cleanCapDur,
				hasSpliceBreaks = hasSpliceBreaks,
				torsoYawTravelDeg = cleanTorsoTrav,
				strapFitStatus = fitRep.statusCode.copyOf(),
				strapVerifiedMask = fitRep.verifiedMask,
				strapShiftedMask = fitRep.shiftedMask,
				strapFitReport = fitRep,
				armsSolved = res.armsSolved,
				armRmsCm = res.armRmsCm,
				squatBendFrames = res.squatBendFrames,
				accelPolarityO24Idx = res.accelPolarityO24Idx.copyOf(MAX_SLOTS),
				accelPolarityFaultMask = res.accelPolarityFaultMask,
				accelPolarityEvaluatedMask = res.accelPolarityEvaluatedMask,
				polarityBindingSnapshot = polarityBindingSnapshot,
			)
		}

		/**
		 * Zero-boxing primitive-array batch SmartStand + [UnifiedCalibrationSolver] (`fixedBoneLengths = true`).
		 */
		internal fun solveBatchWithSmartStand(
			nTotal: Int,
			tSec: DoubleArray,
			connMask: IntArray,
			qRaw: FloatArray,
			aRaw: FloatArray,
			hmdPos: FloatArray,
			hmdRot: FloatArray,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
			allowNonSquatWalkFallback: Boolean = false,
			outFilteredHmdPos: DoubleArray? = null,
			outFilteredHmdRot: DoubleArray? = null,
			outFilteredQRaw: FloatArray? = null,
			headShift: Double = DEFAULT_HEAD_SHIFT_M,
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
			shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
			upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
			lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
			hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
			computeStrapWarmStart: Boolean = false,
			kSlots: Int = if (nTotal > 0 && qRaw.size >= nTotal * MAX_SLOTS * 4) MAX_SLOTS else NUM_TRACKERS,
			isImu: BooleanArray? = null,
			hasAcceleration: BooleanArray? = null,
			hasHandRotL: BooleanArray? = null,
			handRotL: FloatArray? = null,
			handNeedResetL: BooleanArray? = null,
			hasHandRotR: BooleanArray? = null,
			handRotR: FloatArray? = null,
			handNeedResetR: BooleanArray? = null,
			handOffsetY: Double = 0.035,
			handOffsetZ: Double = 0.13,
			priorStatus: PhysicsProportionsCalibrator.ProportionsStatus? = null,
		): SolveOutcome {
			val totalConnected = connCopy.indices.count { k ->
				connCopy[k] && (isImu == null || k !in isImu.indices || isImu[k])
			}
			if (nTotal < 10 || totalConnected == 0) {
				return invalidOutcome(connCopy, "Not enough frames captured", isImu)
			}

			val initBones = buildInitialBones13(
				headShift = headShift,
				neckLength = neckLength,
				shouldersWidth = shouldersWidth,
				shouldersDistance = shouldersDistance,
				upperArmLength = upperArmLength,
				lowerArmLength = lowerArmLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				hipsWidth = hipsWidth,
			)
			val captureInput = UnifiedCalibrationSolver.CaptureInput(
				nFrames = nTotal,
				kSlots = kSlots,
				tSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = connMask,
				freshMask = connMask,
				connPerSlot = null,
				freshPerSlot = null,
				qRaw = qRaw,
				aRaw = aRaw,
				hasHandL = hasHandL,
				handPosL = handPosL,
				hasHandRotL = hasHandRotL,
				handRotL = handRotL,
				handNeedResetL = handNeedResetL,
				hasHandR = hasHandR,
				handPosR = handPosR,
				hasHandRotR = hasHandRotR,
				handRotR = handRotR,
				handNeedResetR = handNeedResetR,
				armsResetModes = armsCopy,
				slotMapping = null,
				isImu = isImu,
				hasAcceleration = hasAcceleration,
			)
			val solveConfig = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = initBones,
				priorStatus = priorStatus ?: detectStatusFromBones13(initBones),
				standAnchor = null,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				enableO24PolarityCheck = true,
				enableRoleVerification = true,
				blindUnassignedMode = false,
				enableDriftSplines = true,
				computeStrapWarmStart = computeStrapWarmStart,
				handOffsetY = handOffsetY,
				handOffsetZ = handOffsetZ,
			)
			val effPriorMask = if (usingLearnedU && uNomPriors != null) computePriorValidMask(uNomPriors) else 0
			val bundle = UnifiedCalibrationSolver.solveWithStrapFitAndSpliceFlag(
				input = captureInput,
				config = solveConfig,
				computeFitReport = true,
				priorUInBnew = if (effPriorMask != 0) uNomPriors else null,
				priorValidMask = effPriorMask,
			)
			val capDur = if (nTotal >= 2) tSec[nTotal - 1] - tSec[0] else 0.0
			return buildOutcomeFromUnified(
				res = bundle.result,
				connHint = connCopy,
				standLockedOverride = bundle.result.standLocked,
				slotMountableFlags = isImu,
				captureDurationSec = capDur,
				hasSpliceBreaks = bundle.hasSpliceBreaks,
				strapFitReport = bundle.fitReport,
				torsoYawTravelDeg = bundle.torsoYawTravelDeg,
			)
		}
	}

	@Volatile
	var state: State = State.IDLE
		private set

	private var startNs: Long = 0L
	private var standingStartNs: Long = 0L
	private var lastElapsedSec: Double = 0.0

	private var standLocked: Boolean = false
	private var hmdYawStandRad: Double = 0.0
	private var yStandM: Double = 1.60
	private var expectedBodyHeightM: Double = 1.60
	private val rStandMats = Array(MAX_SLOTS) { doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
	private val qRawStand = Array(MAX_SLOTS) { Quaternion.IDENTITY }
	private val connectedFlags = BooleanArray(MAX_SLOTS)
	private val armsModePerTracker = Array(MAX_SLOTS) { ArmsResetModes.BACK }
	private val slotIsImuFlags = BooleanArray(MAX_SLOTS) { true }
	private val slotHasAccelFlags = BooleanArray(MAX_SLOTS) { true }
	private val slotAllowMountingFlags = BooleanArray(MAX_SLOTS) { true }
	private var cachedHandOffsetY: Double = 0.035
	private var cachedHandOffsetZ: Double = 0.13

	// Zero-GC standing ring buffer (allocated lazily on start(), freed immediately on stand lock / cancel / stop)
	private var stTSec: DoubleArray? = null
	private var stConnMask: IntArray? = null
	private var stFreshMask: IntArray? = null
	private var stOmegaMax: DoubleArray? = null
	private var stImuOmegaMax: DoubleArray? = null
	private var stHmdOmega: DoubleArray? = null
	private var stHmdVertSpeed: DoubleArray? = null
	private var stQRaw: FloatArray? = null
	private var stARaw: FloatArray? = null
	private var stHmdPos: FloatArray? = null
	private var stHmdRot: FloatArray? = null
	private var stHandMask: ByteArray? = null
	private var stHandPosLR: FloatArray? = null
	private var stHandRotLR: FloatArray? = null
	private var stHmdYaw: DoubleArray? = null
	private var stHmdY: DoubleArray? = null
	private var standHead: Int = 0
	internal var standCount: Int = 0
		private set
	private var stillStartSec: Double = -1.0
	private var stillStartHmdY: Double = 0.0

	// Zero-GC 11-slot SoA capture buffer (allocated lazily & grown dynamically up to MAX_CAPTURE_FRAMES; nulled immediately on stop / cancel)
	private val capBuf = IkCaptureBuffer(
		kSlots = MAX_SLOTS,
		useBitmasks = true,
		trackFreshMask = true,
		includeHandRotAndReset = true,
		initialCap = INITIAL_CAPTURE_CAP,
		maxFrames = MAX_CAPTURE_FRAMES,
	)

	// Preallocated tick scratch (0 heap allocs during tickFromSkeleton)
	private val trackerScratch = arrayOfNulls<Tracker>(MAX_SLOTS)
	internal val captureHelper = IkSkeletonCaptureHelper(MAX_SLOTS)
	private var directSampleStride: Int = 1
	private var directSampleIndex: Long = 0L

	// Live O(1) incremental bout-isolated squat & walk telemetry during CAPTURING
	private var squatPeakDeg: Double = 0.0
	private var liveWalkFwdSamples: Int = 0
	private val livePeakTiltDeg = DoubleArray(NUM_TRACKERS)
	private val livePlanarity = DoubleArray(NUM_TRACKERS)
	private val liveConfident = BooleanArray(NUM_TRACKERS)
	private val latchedConfident = BooleanArray(NUM_TRACKERS)
	private val latchedPlanarity = DoubleArray(NUM_TRACKERS)
	private val boutSxx = DoubleArray(NUM_TRACKERS)
	private val boutSxz = DoubleArray(NUM_TRACKERS)
	private val boutSzz = DoubleArray(NUM_TRACKERS)
	private val boutSignX = DoubleArray(NUM_TRACKERS)
	private val boutSignZ = DoubleArray(NUM_TRACKERS)
	private val boutPeakDeg = DoubleArray(NUM_TRACKERS)
	private val boutActCnt = IntArray(NUM_TRACKERS)
	private val boutSignCnt = IntArray(NUM_TRACKERS)
	private val liveTiltScratch = DoubleArray(NUM_TRACKERS)
	private val liveVxScratch = DoubleArray(NUM_TRACKERS)
	private val liveVzScratch = DoubleArray(NUM_TRACKERS)
	private val liveMatScratch = DoubleArray(9)
	private val liveSvdScratch = DoubleArray(4)
	private val livePosHist = FloatArray(LIVE_HIST_CAP * 3)
	private val liveTimeHist = DoubleArray(LIVE_HIST_CAP)
	private var liveHistCount = 0
	private var liveHistWrite = 0

	@Volatile
	var lastResult: MountingResult? = null
		private set

	private var lastOutcome: SolveOutcome? = null
	private var lastCanonicalOutcome: SolveOutcome? = null
	private var polaritySnapshot: PolarityBindingSnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)

	val bufferedFrameCount: Int
		get() = capBuf.count + standCount

	val isActive: Boolean
		get() = state != State.IDLE

	private fun ensureStandBuffers() {
		if (stTSec != null) return
		stTSec = DoubleArray(STAND_BUF_CAP)
		stConnMask = IntArray(STAND_BUF_CAP)
		stFreshMask = IntArray(STAND_BUF_CAP)
		stOmegaMax = DoubleArray(STAND_BUF_CAP)
		stImuOmegaMax = DoubleArray(STAND_BUF_CAP)
		stHmdOmega = DoubleArray(STAND_BUF_CAP)
		stHmdVertSpeed = DoubleArray(STAND_BUF_CAP)
		stQRaw = FloatArray(STAND_BUF_CAP * MAX_SLOTS * 4)
		stARaw = FloatArray(STAND_BUF_CAP * MAX_SLOTS * 3)
		stHmdPos = FloatArray(STAND_BUF_CAP * 3)
		stHmdRot = FloatArray(STAND_BUF_CAP * 4)
		stHandMask = ByteArray(STAND_BUF_CAP)
		stHandPosLR = FloatArray(STAND_BUF_CAP * 6)
		stHandRotLR = FloatArray(STAND_BUF_CAP * 8)
		stHmdYaw = DoubleArray(STAND_BUF_CAP)
		stHmdY = DoubleArray(STAND_BUF_CAP)
	}

	private fun releaseStandBuffers() {
		stTSec = null
		stConnMask = null
		stFreshMask = null
		stOmegaMax = null
		stImuOmegaMax = null
		stHmdOmega = null
		stHmdVertSpeed = null
		stQRaw = null
		stARaw = null
		stHmdPos = null
		stHmdRot = null
		stHandMask = null
		stHandPosLR = null
		stHandRotLR = null
		stHmdYaw = null
		stHmdY = null
		standHead = 0
		standCount = 0
		stillStartSec = -1.0
		stillStartHmdY = 0.0
	}

	private fun clearCaptureBuffers() {
		releaseStandBuffers()
		capBuf.release()
		directSampleStride = 1
		directSampleIndex = 0L
	}

	@Synchronized
	fun clearLastResult() {
		lastResult = null
		lastOutcome = null
		lastCanonicalOutcome = null
	}

	@Synchronized
	fun start(nowNs: Long = System.nanoTime()) {
		clearCaptureBuffers()
		ensureStandBuffers()
		capBuf.ensureAllocated()
		lastResult = null
		lastOutcome = null
		lastCanonicalOutcome = null
		state = State.SETTLING
		startNs = nowNs
		standingStartNs = 0L
		lastElapsedSec = 0.0
		standLocked = false
		hmdYawStandRad = 0.0
		yStandM = 1.60
		expectedBodyHeightM = 1.60
		connectedFlags.fill(false)
		armsModePerTracker.fill(ArmsResetModes.BACK)
		slotIsImuFlags.fill(true)
		slotHasAccelFlags.fill(true)
		slotAllowMountingFlags.fill(true)
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)
		cachedHandOffsetY = 0.035
		cachedHandOffsetZ = 0.13
		captureHelper.resetTiming()
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Started (SETTLING 1.0 s -> STANDING -> CAPTURING @ 160-200 Hz, 11-slot Unified SysID)")
	}

	@Synchronized
	fun cancel() {
		clearCaptureBuffers()
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0
		lastOutcome = null
		lastCanonicalOutcome = null
		slotIsImuFlags.fill(true)
		slotHasAccelFlags.fill(true)
		slotAllowMountingFlags.fill(true)
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)
		captureHelper.resetTiming()
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Cancelled; buffers cleared")
	}

	private fun resetLiveTelemetry() {
		squatPeakDeg = 0.0
		liveWalkFwdSamples = 0
		livePeakTiltDeg.fill(0.0)
		livePlanarity.fill(0.0)
		liveConfident.fill(false)
		latchedConfident.fill(false)
		latchedPlanarity.fill(0.0)
		boutSxx.fill(0.0)
		boutSxz.fill(0.0)
		boutSzz.fill(0.0)
		boutSignX.fill(0.0)
		boutSignZ.fill(0.0)
		boutPeakDeg.fill(0.0)
		boutActCnt.fill(0)
		boutSignCnt.fill(0)
		liveHistCount = 0
		liveHistWrite = 0
	}

	@Synchronized
	fun onTrackingPausedOrHmdOutage() {
		if (state == State.IDLE) return
		captureHelper.clearTickTiming()
		stillStartSec = -1.0
	}

	/**
	 * Called on the 200+ Hz `VRServer` loop via `IkHeadingManager.preUpdatePose(...)` ONLY when `isActive`.
	 * Captures 11 body slots (`0..8` + `LEFT_FOOT`/`RIGHT_FOOT`) at native packet arrival (`lastDataTickNs`)
	 * capped at 200 Hz (`MIN_SAMPLE_INTERVAL_NS = 5 ms`) with zero per-tick heap allocations.
	 */
	@Synchronized
	fun tickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (state == State.IDLE) return
		if (skeleton.getPauseTracking()) {
			onTrackingPausedOrHmdOutage()
			return
		}
		val head = skeleton.headTracker
		val headTickNs = head?.lastDataTickNs ?: 0L
		if (head == null ||
			!head.status.sendData ||
			!head.hasPosition ||
			!head.hasRotation ||
			(headTickNs > 0L && (nowNs - headTickNs) > STALE_IMU_NS)
		) {
			onTrackingPausedOrHmdOutage()
			return
		}
		val hpHead = head.position
		val hqHead = head.getRotation()
		if (!IkMath.isFiniteXYZ(hpHead.x, hpHead.y, hpHead.z) || !IkMath.isFiniteNonZeroQuat(hqHead, 1e-24)) {
			onTrackingPausedOrHmdOutage()
			return
		}

		val elapsedSec = max(0.0, (nowNs - startNs) * 1e-9)
		lastElapsedSec = elapsedSec

		if (state == State.SETTLING) {
			if (elapsedSec >= SETTLING_SEC) {
				state = State.STANDING
				standingStartNs = nowNs
				captureHelper.resetTickStampsOnly()
				LogManager.info("[ContinuousMount] Settling done -> STANDING (auto-locking upright pose)")
			}
			return
		}

		fillSkeletonTrackers11(skeleton, trackerScratch)
		if (!captureHelper.isTickReady200Hz(nowNs, trackerScratch, MAX_SLOTS, head)) return

		captureHelper.resolveHands(skeleton, nowNs)
		val lHand = captureHelper.resolvedHandL
		val rHand = captureHelper.resolvedHandR
		captureHelper.recordTickTimestamps(trackerScratch, MAX_SLOTS, head, lHand, rHand, nowNs)

		val scratchQRaw = captureHelper.scratchQRaw
		val scratchARaw = captureHelper.scratchARaw
		val scratchHmdPos = captureHelper.scratchHmdPos3
		val scratchHmdRot = captureHelper.scratchHmdRot4

		var mask = 0
		var freshMask = 0
		for (k in 0 until MAX_SLOTS) {
			val tr = trackerScratch[k]
			if (tr != null && tr.status.sendData && (tr.allowMounting || IkDefaults.isExternal6DofOptical(tr))) {
				val isOptical = IkDefaults.isExternal6DofOptical(tr)
				val isImuSlot = !isOptical && IkDefaults.isPhysicalBodyImuBase(tr)
				val hasImuAcc = isImuSlot && IkDefaults.isPhysicalImuWithAccel(tr)
				mask = mask or (1 shl k)
				connectedFlags[k] = true
				armsModePerTracker[k] = tr.resetsHandler.armsResetMode
				slotIsImuFlags[k] = isImuSlot
				slotHasAccelFlags[k] = hasImuAcc
				slotAllowMountingFlags[k] = tr.allowMounting && !isOptical
				val tickNs = tr.lastDataTickNs
				val maxAgeNs = if (isOptical) {
					STALE_IMU_NS
				} else {
					max(STALE_IMU_NS, (IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0).toLong())
				}
				if (tickNs == 0L || (nowNs - tickNs) <= maxAgeNs) {
					freshMask = freshMask or (1 shl k)
				}
				val q = tr.getRawRotation()
				scratchQRaw[k * 4 + 0] = q.x
				scratchQRaw[k * 4 + 1] = q.y
				scratchQRaw[k * 4 + 2] = q.z
				scratchQRaw[k * 4 + 3] = q.w
				if (hasImuAcc) {
					recordPolaritySnapshotSlot(polaritySnapshot, k, tr)
					val a = tr.getRawAcceleration()
					scratchARaw[k * 3 + 0] = a.x
					scratchARaw[k * 3 + 1] = a.y
					scratchARaw[k * 3 + 2] = a.z
				} else {
					scratchARaw[k * 3 + 0] = 0f
					scratchARaw[k * 3 + 1] = 0f
					scratchARaw[k * 3 + 2] = 0f
				}
			} else {
				scratchQRaw[k * 4 + 0] = 0f
				scratchQRaw[k * 4 + 1] = 0f
				scratchQRaw[k * 4 + 2] = 0f
				scratchQRaw[k * 4 + 3] = 1f
				scratchARaw[k * 3 + 0] = 0f
				scratchARaw[k * 3 + 1] = 0f
				scratchARaw[k * 3 + 2] = 0f
			}
		}

		scratchHmdPos[0] = hpHead.x
		scratchHmdPos[1] = hpHead.y
		scratchHmdPos[2] = hpHead.z
		scratchHmdRot[0] = hqHead.x
		scratchHmdRot[1] = hqHead.y
		scratchHmdRot[2] = hqHead.z
		scratchHmdRot[3] = hqHead.w

		val hmL = captureHelper.packHand(lHand, isLeft = true, skeleton = skeleton, requireFinite = false, absentNeedReset = false)
		val hmR = captureHelper.packHand(rHand, isLeft = false, skeleton = skeleton, requireFinite = false, absentNeedReset = false)

		updateExpectedBodyHeightFromSkeleton(skeleton)
		ingestSamplePrimitive(
			tSec = elapsedSec,
			connectedMask = mask,
			freshMask = freshMask,
			qRaw = scratchQRaw,
			aRaw = scratchARaw,
			hmdPos = scratchHmdPos,
			hmdRot = scratchHmdRot,
			hmL = hmL,
			handPosL3 = captureHelper.scratchHandPosL3,
			handRotL4 = captureHelper.scratchHandRotL4,
			hmR = hmR,
			handPosR3 = captureHelper.scratchHandPosR3,
			handRotR4 = captureHelper.scratchHandRotR4,
		)
	}

	private fun updateExpectedBodyHeightFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		expectedBodyHeightM = computeExpectedStandingBodyHeightM(
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
			upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble(),
			chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble(),
			waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble(),
			hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble(),
			upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble(),
			lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble(),
		)
		cachedHandOffsetY = hpm.getOffset(SkeletonConfigOffsets.HAND_Y).toDouble()
		cachedHandOffsetZ = hpm.getOffset(SkeletonConfigOffsets.HAND_Z).toDouble()
	}

	/**
	 * Deterministic direct sample ingestion for offline replay / JUnit tests (supports both 9-slot
	 * and 11-slot arrays, zero capture boxing).
	 */
	@Synchronized
	@JvmOverloads
	fun ingestDirectSample(
		tSec: Double,
		connectedMask: Int,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
		handMask: Int = 0,
		handPos6: FloatArray? = null,
	) {
		if (state == State.IDLE) return
		lastElapsedSec = max(0.0, tSec)
		for (k in 0 until MAX_SLOTS) {
			if ((connectedMask and (1 shl k)) != 0) {
				connectedFlags[k] = true
				armsModePerTracker[k] = armsMode
			}
		}
		if (state == State.SETTLING) {
			if (tSec >= SETTLING_SEC) {
				state = State.STANDING
				standingStartNs = (tSec * 1e9).toLong()
			} else {
				return
			}
		}
		val qScratch = captureHelper.scratchQRaw
		val aScratch = captureHelper.scratchARaw
		for (k in 0 until MAX_SLOTS) {
			val qo = k * 4
			qScratch[qo + 0] = 0f
			qScratch[qo + 1] = 0f
			qScratch[qo + 2] = 0f
			qScratch[qo + 3] = 1f
			val ao = k * 3
			aScratch[ao + 0] = 0f
			aScratch[ao + 1] = 0f
			aScratch[ao + 2] = 0f
		}
		val qCopy = min(qRaw9x4.size, MAX_SLOTS * 4)
		if (qCopy > 0) System.arraycopy(qRaw9x4, 0, qScratch, 0, qCopy)
		val aCopy = min(aRaw9x3.size, MAX_SLOTS * 3)
		if (aCopy > 0) System.arraycopy(aRaw9x3, 0, aScratch, 0, aCopy)

		val handPosL3 = captureHelper.scratchHandPosL3
		val handPosR3 = captureHelper.scratchHandPosR3
		val handRotL4 = captureHelper.scratchHandRotL4
		val handRotR4 = captureHelper.scratchHandRotR4
		handRotL4[0] = 0f
		handRotL4[1] = 0f
		handRotL4[2] = 0f
		handRotL4[3] = 1f
		handRotR4[0] = 0f
		handRotR4[1] = 0f
		handRotR4[2] = 0f
		handRotR4[3] = 1f
		val hmL = if (handPos6 != null && handPos6.size >= 6 && (handMask and 1) != 0) {
			handPosL3[0] = handPos6[0]
			handPosL3[1] = handPos6[1]
			handPosL3[2] = handPos6[2]
			IkSkeletonCaptureHelper.HAND_BIT_POS
		} else {
			handPosL3.fill(0f)
			0
		}
		val hmR = if (handPos6 != null && handPos6.size >= 6 && (handMask and 2) != 0) {
			handPosR3[0] = handPos6[3]
			handPosR3[1] = handPos6[4]
			handPosR3[2] = handPos6[5]
			IkSkeletonCaptureHelper.HAND_BIT_POS
		} else {
			handPosR3.fill(0f)
			0
		}
		ingestSamplePrimitive(
			tSec = tSec,
			connectedMask = connectedMask,
			freshMask = connectedMask,
			qRaw = qScratch,
			aRaw = aScratch,
			hmdPos = hmdPos3,
			hmdRot = hmdRot4,
			hmL = hmL,
			handPosL3 = handPosL3,
			handRotL4 = handRotL4,
			hmR = hmR,
			handPosR3 = handPosR3,
			handRotR4 = handRotR4,
			isDirect = true,
		)
	}

	private fun ingestSamplePrimitive(
		tSec: Double,
		connectedMask: Int,
		freshMask: Int,
		qRaw: FloatArray,
		aRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmL: Int,
		handPosL3: FloatArray,
		handRotL4: FloatArray,
		hmR: Int,
		handPosR3: FloatArray,
		handRotR4: FloatArray,
		isDirect: Boolean = false,
	) {
		val qStride = MAX_SLOTS * 4
		val aStride = MAX_SLOTS * 3
		if (state == State.STANDING) {
			if (connectedMask == 0) return
			ensureStandBuffers()
			val stT = stTSec!!
			val stC = stConnMask!!
			val stF = stFreshMask!!
			val stQ = stQRaw!!
			val stHp = stHmdPos!!
			val stHr = stHmdRot!!
			val stOm = stOmegaMax!!
			val stImuOm = stImuOmegaMax!!
			val stHmdOm = stHmdOmega!!
			val stHmdVy = stHmdVertSpeed!!
			val stHY = stHmdY!!

			val hy = hmdYawRad(hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())
			if (standCount == STAND_BUF_CAP) {
				standHead = (standHead + 1) % STAND_BUF_CAP
				standCount--
			}
			val slot = (standHead + standCount) % STAND_BUF_CAP
			standCount++
			stT[slot] = tSec
			stC[slot] = connectedMask
			stF[slot] = freshMask
			System.arraycopy(qRaw, 0, stQ, slot * qStride, qStride)
			System.arraycopy(aRaw, 0, stARaw!!, slot * aStride, aStride)
			System.arraycopy(hmdPos, 0, stHp, slot * 3, 3)
			System.arraycopy(hmdRot, 0, stHr, slot * 4, 4)
			val packedHandMask = (hmL and 0x07) or ((hmR and 0x07) shl 4)
			stHandMask!![slot] = packedHandMask.toByte()
			val stHl = stHandPosLR!!
			val hlOff = slot * 6
			stHl[hlOff + 0] = handPosL3[0]
			stHl[hlOff + 1] = handPosL3[1]
			stHl[hlOff + 2] = handPosL3[2]
			stHl[hlOff + 3] = handPosR3[0]
			stHl[hlOff + 4] = handPosR3[1]
			stHl[hlOff + 5] = handPosR3[2]
			val stHRot = stHandRotLR!!
			val hRotOff = slot * 8
			System.arraycopy(handRotL4, 0, stHRot, hRotOff, 4)
			System.arraycopy(handRotR4, 0, stHRot, hRotOff + 4, 4)
			stHmdYaw!![slot] = hy
			stHY[slot] = hmdPos[1].toDouble()

			// Rate-invariant ~0.20 s windowed stillness check across 50..200 Hz (avoids 6 ms jitter spikes)
			var winRefSlot = -1
			var dtWin = 0.0
			if (standCount >= 2) {
				var r = standCount - 2
				while (r >= 0) {
					val candSlot = (standHead + r) % STAND_BUF_CAP
					val dt = tSec - stT[candSlot]
					winRefSlot = candSlot
					dtWin = dt
					if (dt >= STAND_WIN_SEC - 1e-4) break
					r--
				}
			}

			var imuOmegaMax = 0.0
			var hmdOmega = 0.0
			var hmdVertSpeed = 0.0
			val hasFullWin = winRefSlot >= 0 && dtWin >= STAND_WIN_MIN_SEC
			if (winRefSlot >= 0 && dtWin > 1e-4) {
				val hrOff = winRefSlot * 4
				val hmdDeg = quatAngleDeg(
					stHr[hrOff + 0].toDouble(),
					stHr[hrOff + 1].toDouble(),
					stHr[hrOff + 2].toDouble(),
					stHr[hrOff + 3].toDouble(),
					hmdRot[0].toDouble(),
					hmdRot[1].toDouble(),
					hmdRot[2].toDouble(),
					hmdRot[3].toDouble(),
				)
				hmdOmega = hmdDeg / dtWin
				hmdVertSpeed = abs(hmdPos[1].toDouble() - stHp[winRefSlot * 3 + 1].toDouble()) / dtWin

				val commonMask = connectedMask and stC[winRefSlot]
				// Ignore upper-arm fidgeting when core body trackers (0..6) are present.
				val coreLimitK = if ((commonMask and 0x7F) != 0) 7 else NUM_TRACKERS
				val qRefBase = winRefSlot * qStride
				for (k in 0 until coreLimitK) {
					if ((commonMask and (1 shl k)) == 0) continue
					val qOff = k * 4
					val rOff = qRefBase + qOff
					val deg = quatAngleDeg(
						stQ[rOff + 0].toDouble(),
						stQ[rOff + 1].toDouble(),
						stQ[rOff + 2].toDouble(),
						stQ[rOff + 3].toDouble(),
						qRaw[qOff + 0].toDouble(),
						qRaw[qOff + 1].toDouble(),
						qRaw[qOff + 2].toDouble(),
						qRaw[qOff + 3].toDouble(),
					)
					val rate = deg / dtWin
					if (rate > imuOmegaMax) imuOmegaMax = rate
				}
			}
			val omegaMax = max(imuOmegaMax, hmdOmega)
			stOm[slot] = omegaMax
			stImuOm[slot] = imuOmegaMax
			stHmdOm[slot] = hmdOmega
			stHmdVy[slot] = hmdVertSpeed

			val ringSpanSec = tSec - stT[standHead]
			if (hasFullWin &&
				imuOmegaMax < STAND_STILL_DEG_S &&
				hmdOmega < STAND_HMD_STILL_DEG_S &&
				hmdVertSpeed < STAND_HMD_VERT_SPEED_MPS
			) {
				val curHmdY = hmdPos[1].toDouble()
				if (stillStartSec < 0.0 || abs(curHmdY - stillStartHmdY) >= STAND_HMD_HOLD_DRIFT_M) {
					stillStartSec = tSec
					stillStartHmdY = curHmdY
				} else if ((tSec - stillStartSec) >= STAND_STILL_HOLD_SEC - 1e-6 && ringSpanSec >= STAND_BUF_MIN_SEC) {
					var relStart = 0
					while (relStart < standCount) {
						val idx = (standHead + relStart) % STAND_BUF_CAP
						if (stT[idx] >= stillStartSec - 1e-6) break
						relStart++
					}
					if (standCount - relStart >= 5) {
						lockStandFromRing(relStart, standCount, standCount)
						return
					}
				}
			} else {
				stillStartSec = -1.0
			}

			val standElapsed = tSec - stT[standHead]
			if (standElapsed >= STAND_SOFT_FALLBACK_SEC && standCount >= 5) {
				var hasRingY = false
				var maxRingHmdY = -Double.MAX_VALUE
				for (r in 0 until standCount) {
					val slotR = (standHead + r) % STAND_BUF_CAP
					val px = stHp[slotR * 3 + 0].toDouble()
					val py = stHp[slotR * 3 + 1].toDouble()
					val pz = stHp[slotR * 3 + 2].toDouble()
					if (isValidHmdPos(px, py, pz)) {
						hasRingY = true
						if (py > maxRingHmdY) maxRingHmdY = py
					}
				}
				var bestStart = -1
				var bestEnd = -1
				var bestMeanOmega = Double.POSITIVE_INFINITY
				var endRel = 0
				var winSum = 0.0
				var winVySum = 0.0
				var winYSum = 0.0
				var winValidYCount = 0
				for (sRel in 0 until standCount) {
					val sIdx = (standHead + sRel) % STAND_BUF_CAP
					val tStartW = stT[sIdx]
					while (endRel < standCount) {
						val eIdx = (standHead + endRel) % STAND_BUF_CAP
						winSum += stOm[eIdx]
						winVySum += stHmdVy[eIdx]
						val eHpOff = eIdx * 3
						if (isValidHmdPos(
								stHp[eHpOff + 0].toDouble(),
								stHp[eHpOff + 1].toDouble(),
								stHp[eHpOff + 2].toDouble(),
							)
						) {
							winYSum += stHY[eIdx]
							winValidYCount++
						}
						endRel++
						if (stT[eIdx] - tStartW >= STAND_STILL_HOLD_SEC - 1e-6) break
					}
					val eLastIdx = (standHead + endRel - 1) % STAND_BUF_CAP
					val winCount = endRel - sRel
					if (winCount >= 5 && stT[eLastIdx] - tStartW >= 0.95) {
						val mOm = winSum / winCount
						val mVy = winVySum / winCount
						val heightOk = if (!hasRingY) {
							true
						} else if (winValidYCount > 0) {
							val mHy = winYSum / winValidYCount
							mHy >= maxRingHmdY - 0.15 * expectedBodyHeightM
						} else {
							false
						}
						if (mVy < STAND_HMD_VERT_SPEED_MPS && heightOk && mOm < bestMeanOmega) {
							bestMeanOmega = mOm
							bestStart = sRel
							bestEnd = endRel
						}
					}
					winSum -= stOm[sIdx]
					winVySum -= stHmdVy[sIdx]
					val sHpOff = sIdx * 3
					if (isValidHmdPos(
							stHp[sHpOff + 0].toDouble(),
							stHp[sHpOff + 1].toDouble(),
							stHp[sHpOff + 2].toDouble(),
						)
					) {
						winYSum -= stHY[sIdx]
						winValidYCount--
					}
				}
				if (bestStart >= 0 && bestMeanOmega < STAND_SOFT_MAX_OMEGA_DEG_S) {
					lockStandFromRing(bestStart, bestEnd, standCount)
					return
				}
			}

			while (standCount > 1 && (tSec - stT[standHead]) > STAND_BUF_MAX_SEC + 0.05) {
				standHead = (standHead + 1) % STAND_BUF_CAP
				standCount--
			}
			return
		}

		if (state == State.CAPTURING) {
			appendCaptureFrame(
				tSec = tSec,
				connectedMask = connectedMask,
				freshMask = freshMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				hmL = hmL,
				handPosL3 = handPosL3,
				handRotL4 = handRotL4,
				hmR = hmR,
				handPosR3 = handPosR3,
				handRotR4 = handRotR4,
				isDirect = isDirect,
			)
		}
	}

	private fun appendCaptureFrame(
		tSec: Double,
		connectedMask: Int,
		freshMask: Int,
		qRaw: FloatArray,
		aRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hmL: Int,
		handPosL3: FloatArray,
		handRotL4: FloatArray,
		hmR: Int,
		handPosR3: FloatArray,
		handRotR4: FloatArray,
		isDirect: Boolean = false,
	) {
		if (isDirect) {
			val seq = directSampleIndex++
			if (directSampleStride > 1 && (seq and (directSampleStride - 1).toLong()) != 0L) return
			if (capBuf.count >= MAX_CAPTURE_FRAMES) {
				capBuf.compactHalfInPlace()
				directSampleStride = min(1024, directSampleStride shl 1)
				if ((seq and (directSampleStride - 1).toLong()) != 0L) return
			}
		} else if (capBuf.count >= MAX_CAPTURE_FRAMES) {
			capBuf.compactHalfInPlace()
			captureHelper.doubleSampleInterval()
		}
		capBuf.appendBitmask(
			t = tSec,
			cMask = connectedMask,
			fMask = freshMask,
			hPos3 = hmdPos,
			hRot4 = hmdRot,
			qRawFlat = qRaw,
			aRawFlat = aRaw,
			hasL = (hmL and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0,
			hPosL3 = handPosL3,
			hasRotL = (hmL and IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
			hRotL4 = handRotL4,
			needRstL = (hmL and IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
			hasR = (hmR and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0,
			hPosR3 = handPosR3,
			hasRotR = (hmR and IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
			hRotR4 = handRotR4,
			needRstR = (hmR and IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
		)
		updateLiveTelemetry(tSec, connectedMask, qRaw, hmdPos, hmdRot)
	}

	private fun lockStandFromRing(relStart: Int, relEnd: Int, totalCount: Int) {
		if (relEnd <= relStart) return
		val qStride = MAX_SLOTS * 4
		val aStride = MAX_SLOTS * 3
		var sinSum = 0.0
		var cosSum = 0.0
		var ySum = 0.0
		var yCnt = 0
		val tArr = stTSec!!
		val cArr = stConnMask!!
		val fArr = stFreshMask!!
		val qArr = stQRaw!!
		val aArr = stARaw!!
		val hpArr = stHmdPos!!
		val hrArr = stHmdRot!!
		val hmArr = stHandMask!!
		val hlArr = stHandPosLR!!
		val hRotArr = stHandRotLR!!
		val hyArr = stHmdYaw!!

		for (r in relStart until relEnd) {
			val slot = (standHead + r) % STAND_BUF_CAP
			sinSum += sin(hyArr[slot])
			cosSum += cos(hyArr[slot])
			val hpOff = slot * 3
			val px = hpArr[hpOff + 0].toDouble()
			val py = hpArr[hpOff + 1].toDouble()
			val pz = hpArr[hpOff + 2].toDouble()
			if (isValidHmdPos(px, py, pz)) {
				ySum += py
				yCnt++
			}
		}
		hmdYawStandRad = atan2(sinSum, cosSum)
		yStandM = if (yCnt > 0) ySum / yCnt else expectedBodyHeightM

		val tmp = DoubleArray(9)
		for (k in 0 until MAX_SLOTS) {
			val mSum = DoubleArray(9)
			var cnt = 0
			for (r in relStart until relEnd) {
				val slot = (standHead + r) % STAND_BUF_CAP
				if ((cArr[slot] and (1 shl k)) == 0) continue
				val o = slot * qStride + k * 4
				quatToMat3(qArr[o + 0].toDouble(), qArr[o + 1].toDouble(), qArr[o + 2].toDouble(), qArr[o + 3].toDouble(), tmp, 0)
				for (i in 0 until 9) mSum[i] += tmp[i]
				cnt++
			}
			if (cnt > 0) {
				val rMean = IkMath.projectToSo3(mSum)
				System.arraycopy(rMean, 0, rStandMats[k], 0, 9)
				qRawStand[k] = mat3ToQuat(rMean, 0)
			} else {
				rStandMats[k] = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
				qRawStand[k] = Quaternion.IDENTITY
			}
		}

		val sampleCount = relEnd - relStart
		val promotedCount = totalCount - relEnd
		standLocked = true
		state = State.CAPTURING
		capBuf.ensureAllocated()
		val tmpQRaw = captureHelper.scratchQRaw
		val tmpARaw = captureHelper.scratchARaw
		val tmpHmdPos = captureHelper.scratchHmdPos3
		val tmpHmdRot = captureHelper.scratchHmdRot4
		val tmpHandL = captureHelper.scratchHandPosL3
		val tmpHandR = captureHelper.scratchHandPosR3
		val tmpHandRotL = captureHelper.scratchHandRotL4
		val tmpHandRotR = captureHelper.scratchHandRotR4
		for (r in relEnd until totalCount) {
			if (capBuf.count >= MAX_CAPTURE_FRAMES) break
			val slot = (standHead + r) % STAND_BUF_CAP
			System.arraycopy(qArr, slot * qStride, tmpQRaw, 0, qStride)
			System.arraycopy(aArr, slot * aStride, tmpARaw, 0, aStride)
			System.arraycopy(hpArr, slot * 3, tmpHmdPos, 0, 3)
			System.arraycopy(hrArr, slot * 4, tmpHmdRot, 0, 4)
			val hm = hmArr[slot].toInt() and 0xFF
			val hmL = hm and 0x07
			val hmR = (hm ushr 4) and 0x07
			val hlSrc = slot * 6
			val hrSrc = slot * 8
			if ((hmL and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0) {
				tmpHandL[0] = hlArr[hlSrc + 0]
				tmpHandL[1] = hlArr[hlSrc + 1]
				tmpHandL[2] = hlArr[hlSrc + 2]
				System.arraycopy(hRotArr, hrSrc, tmpHandRotL, 0, 4)
			} else {
				tmpHandL.fill(0f)
				tmpHandRotL[0] = 0f
				tmpHandRotL[1] = 0f
				tmpHandRotL[2] = 0f
				tmpHandRotL[3] = 1f
			}
			if ((hmR and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0) {
				tmpHandR[0] = hlArr[hlSrc + 3]
				tmpHandR[1] = hlArr[hlSrc + 4]
				tmpHandR[2] = hlArr[hlSrc + 5]
				System.arraycopy(hRotArr, hrSrc + 4, tmpHandRotR, 0, 4)
			} else {
				tmpHandR.fill(0f)
				tmpHandRotR[0] = 0f
				tmpHandRotR[1] = 0f
				tmpHandRotR[2] = 0f
				tmpHandRotR[3] = 1f
			}
			appendCaptureFrame(
				tSec = tArr[slot],
				connectedMask = cArr[slot],
				freshMask = fArr[slot],
				qRaw = tmpQRaw,
				aRaw = tmpARaw,
				hmdPos = tmpHmdPos,
				hmdRot = tmpHmdRot,
				hmL = hmL,
				handPosL3 = tmpHandL,
				handRotL4 = tmpHandRotL,
				hmR = hmR,
				handPosR3 = tmpHandR,
				handRotR4 = tmpHandRotR,
			)
		}
		directSampleStride = 1
		directSampleIndex = capBuf.count.toLong()
		releaseStandBuffers()
		LogManager.info(
			"[ContinuousMount] Stand locked ($sampleCount samples, promoted=$promotedCount, hmdYaw=${String.format("%.1f", hmdYawStandRad * RAD_TO_DEG)} deg, yStand=${String.format("%.2f", yStandM)} m) -> CAPTURING",
		)
	}

	private fun updateLiveTelemetry(
		tSec: Double,
		connectedMask: Int,
		qRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
	) {
		val hy = hmdYawRad(hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())

		val slot = liveHistWrite % LIVE_HIST_CAP
		livePosHist[slot * 3 + 0] = hmdPos[0]
		livePosHist[slot * 3 + 1] = hmdPos[1]
		livePosHist[slot * 3 + 2] = hmdPos[2]
		liveTimeHist[slot] = tSec
		liveHistWrite++
		if (liveHistCount < LIVE_HIST_CAP) liveHistCount++
		var liveHmdSpd = 0.0
		if (liveHistCount >= 2) {
			var bestIdx = -1
			var bestDt = 0.0
			for (off in 1 until liveHistCount) {
				val prevIdx = (liveHistWrite - 1 - off + LIVE_HIST_CAP * 4) % LIVE_HIST_CAP
				val dt = tSec - liveTimeHist[prevIdx]
				if (dt >= 0.10) {
					bestIdx = prevIdx
					bestDt = dt
					break
				}
			}
			if (bestIdx >= 0 && bestDt <= 0.60) {
				val vx = (hmdPos[0] - livePosHist[bestIdx * 3 + 0]) / bestDt
				val vz = (hmdPos[2] - livePosHist[bestIdx * 3 + 2]) / bestDt
				liveHmdSpd = hypot(vx, vz)
				if (liveHmdSpd > 0.25 && hmdPos[1].toDouble() >= yStandM - 0.22 * expectedBodyHeightM) {
					val psiVel = atan2(-vx, -vz)
					if (cos(psiVel - hy) > 0.5) {
						liveWalkFwdSamples++
					}
				}
			}
		}

		var lThTilt = -1.0
		var rThTilt = -1.0
		var maxAnyTilt = 0.0

		for (k in 0 until NUM_TRACKERS) {
			if ((connectedMask and (1 shl k)) == 0) {
				liveTiltScratch[k] = -1.0
				continue
			}
			val o = k * 4
			quatToMat3(qRaw[o + 0].toDouble(), qRaw[o + 1].toDouble(), qRaw[o + 2].toDouble(), qRaw[o + 3].toDouble(), liveMatScratch, 0)
			val rs = rStandMats[k]
			val s10 = rs[3]
			val s11 = rs[4]
			val s12 = rs[5]
			val vyx = liveMatScratch[0] * s10 + liveMatScratch[1] * s11 + liveMatScratch[2] * s12
			val vyy = liveMatScratch[3] * s10 + liveMatScratch[4] * s11 + liveMatScratch[5] * s12
			val vyz = liveMatScratch[6] * s10 + liveMatScratch[7] * s11 + liveMatScratch[8] * s12

			val tiltDeg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			liveTiltScratch[k] = tiltDeg
			liveVxScratch[k] = vyx
			liveVzScratch[k] = vyz
			if (tiltDeg > livePeakTiltDeg[k]) livePeakTiltDeg[k] = tiltDeg
			if (tiltDeg > maxAnyTilt) maxAnyTilt = tiltDeg
			if (k == 3) lThTilt = tiltDeg
			if (k == 4) rThTilt = tiltDeg
		}

		val thTilt = when {
			lThTilt >= 0.0 && rThTilt >= 0.0 -> 0.5 * (lThTilt + rThTilt)
			lThTilt >= 0.0 -> lThTilt
			rThTilt >= 0.0 -> rThTilt
			else -> maxAnyTilt
		}
		if (thTilt > squatPeakDeg) squatPeakDeg = thTilt

		val isUprightWalk = (liveHmdSpd > 0.35 && hmdPos[1].toDouble() >= yStandM - 0.15 * expectedBodyHeightM && thTilt < 25.0)
		for (k in 0 until NUM_TRACKERS) {
			val tiltDeg = liveTiltScratch[k]
			if (tiltDeg < 0.0) continue
			if (!isUprightWalk && tiltDeg >= 5.0) {
				if (tiltDeg > boutPeakDeg[k]) boutPeakDeg[k] = tiltDeg
				if (tiltDeg >= ACTIVE_TILT_DEG) {
					val vx = liveVxScratch[k]
					val vz = liveVzScratch[k]
					boutSxx[k] += vx * vx
					boutSxz[k] += vx * vz
					boutSzz[k] += vz * vz
					boutActCnt[k]++
					if (tiltDeg >= 0.70 * max(boutPeakDeg[k], ACTIVE_TILT_DEG)) {
						boutSignX[k] += vx
						boutSignZ[k] += vz
						boutSignCnt[k]++
					}
				}
				var activeBoutOk = false
				var activePlan = 0.0
				if (boutPeakDeg[k] >= MIN_PEAK_TILT_DEG && boutActCnt[k] >= 5) {
					IkMath.svd2x2ScatterInto(boutSxx[k], boutSxz[k], boutSzz[k], liveSvdScratch)
					val lam1 = liveSvdScratch[2]
					val lam2 = liveSvdScratch[3]
					activePlan = if (lam1 > 1e-12) sqrt(lam1) / max(sqrt(lam2), 1e-6) else 0.0
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					activeBoutOk = (activePlan >= MIN_PLANARITY) && signClear
				}
				livePlanarity[k] = max(latchedPlanarity[k], activePlan)
				liveConfident[k] = latchedConfident[k] || activeBoutOk
			} else {
				if (boutPeakDeg[k] >= MIN_PEAK_TILT_DEG && boutActCnt[k] >= 5) {
					IkMath.svd2x2ScatterInto(boutSxx[k], boutSxz[k], boutSzz[k], liveSvdScratch)
					val lam1 = liveSvdScratch[2]
					val lam2 = liveSvdScratch[3]
					val boutPlan = if (lam1 > 1e-12) sqrt(lam1) / max(sqrt(lam2), 1e-6) else 0.0
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					if (boutPlan >= MIN_PLANARITY && signClear) {
						latchedConfident[k] = true
						if (boutPlan > latchedPlanarity[k]) latchedPlanarity[k] = boutPlan
					}
				}
				boutSxx[k] = 0.0
				boutSxz[k] = 0.0
				boutSzz[k] = 0.0
				boutSignX[k] = 0.0
				boutSignZ[k] = 0.0
				boutPeakDeg[k] = 0.0
				boutActCnt[k] = 0
				boutSignCnt[k] = 0
				livePlanarity[k] = latchedPlanarity[k]
				liveConfident[k] = latchedConfident[k]
			}
		}
	}

	private fun makeInvalidOutcome(
		res: MountingResult,
		standLocked: Boolean = false,
		qStand: Array<Quaternion> = Array(NUM_TRACKERS) { Quaternion.IDENTITY },
		hyStand: Double = 0.0,
		conn: BooleanArray = BooleanArray(NUM_TRACKERS),
	): SolveOutcome = SolveOutcome(
		valid = false,
		standLocked = standLocked,
		qRawStand = qStand,
		hmdYawStandRad = hyStand,
		phiRad = DoubleArray(NUM_TRACKERS),
		peakTiltDeg = DoubleArray(NUM_TRACKERS),
		planarity = DoubleArray(NUM_TRACKERS),
		confident = BooleanArray(NUM_TRACKERS),
		connected = conn,
		mermaidRefined = false,
		mermaidDeltaDeg = DoubleArray(NUM_TRACKERS),
		walkFwdSamples = 0,
		result = res,
	)

	private fun detachCaptureInputBox(
		armsCopy: Array<ArmsResetModes>,
		imuFlagsCopy: BooleanArray,
		hasAccFlagsCopy: BooleanArray,
		priorO24Copy: IntArray? = null,
		priorQuarCopy: BooleanArray? = null,
	): Array<UnifiedCalibrationSolver.CaptureInput?>? {
		val nCap = capBuf.count
		val bufKSlots = capBuf.kSlots
		val tArr = capBuf.tSec
		val connArr = capBuf.connMask
		val freshArr = capBuf.freshMask
		val qRawArr = capBuf.qRaw
		val aRawArr = capBuf.aRaw
		val hmdPosArr = capBuf.hmdPos
		val hmdRotArr = capBuf.hmdRot
		val hasHandLArr = capBuf.hasHandL
		val hasHandRotLArr = capBuf.hasHandRotL
		val handPosLArr = capBuf.handPosL
		val handRotLArr = capBuf.handRotL
		val handNeedRstLArr = capBuf.handNeedResetL
		val hasHandRArr = capBuf.hasHandR
		val hasHandRotRArr = capBuf.hasHandRotR
		val handPosRArr = capBuf.handPosR
		val handRotRArr = capBuf.handRotR
		val handNeedRstRArr = capBuf.handNeedResetR
		clearCaptureBuffers()
		if (nCap < 3 ||
			tArr == null ||
			connArr == null ||
			qRawArr == null ||
			aRawArr == null ||
			hmdPosArr == null ||
			hmdRotArr == null
		) {
			return null
		}
		return arrayOf(
			UnifiedCalibrationSolver.CaptureInput(
				nFrames = nCap,
				kSlots = bufKSlots,
				tSec = tArr,
				hmdPos = hmdPosArr,
				hmdRot = hmdRotArr,
				connMask = connArr,
				freshMask = freshArr ?: connArr,
				connPerSlot = null,
				freshPerSlot = null,
				qRaw = qRawArr,
				aRaw = aRawArr,
				hasHandL = hasHandLArr,
				handPosL = handPosLArr,
				hasHandRotL = hasHandRotLArr,
				handRotL = handRotLArr,
				handNeedResetL = handNeedRstLArr,
				hasHandR = hasHandRArr,
				handPosR = handPosRArr,
				hasHandRotR = hasHandRotRArr,
				handRotR = handRotRArr,
				handNeedResetR = handNeedRstRArr,
				armsResetModes = armsCopy,
				slotMapping = null,
				isImu = imuFlagsCopy,
				hasAcceleration = hasAccFlagsCopy,
				priorPolarityO24Idx = priorO24Copy,
				priorPolarityQuarantined = priorQuarCopy,
			),
		)
	}

	private fun takeCaptureInput(
		box: Array<UnifiedCalibrationSolver.CaptureInput?>,
	): UnifiedCalibrationSolver.CaptureInput {
		val ci = box[0]!!
		box[0] = null
		return ci
	}

	/**
	 * Stops capture, runs [UnifiedCalibrationSolver] (`fixedBoneLengths = true`, preserving exact
	 * bone lengths and live two-evidence `StandLock`), clears all buffers immediately in `try/finally`,
	 * and returns [SolveOutcome] without mutating any skeleton.
	 */
	@Synchronized
	@JvmOverloads
	fun stopAndSolve(
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		headShift: Double = DEFAULT_HEAD_SHIFT_M,
		neckLength: Double = DEFAULT_NECK_LENGTH_M,
		shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
		shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
		upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
		lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
		upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
		chestLen: Double = DEFAULT_CHEST_LEN_M,
		waistLen: Double = DEFAULT_WAIST_LEN_M,
		hipLen: Double = DEFAULT_HIP_LEN_M,
		upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
		lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
		hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
		priorStatus: PhysicsProportionsCalibrator.ProportionsStatus? = null,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
		currentTrackers: Array<Tracker?>? = null,
	): SolveOutcome {
		if (state == State.IDLE) {
			return lastOutcome ?: makeInvalidOutcome(lastResult ?: MountingResult(0, 0, emptyList(), false, "Auto-Mount is not active"))
		}
		val wasLocked = standLocked
		val qStandCopy = Array(MAX_SLOTS) { k -> qRawStand[k] }
		val hyStand = hmdYawStandRad
		val yStand = yStandM
		val connCopy = connectedFlags.copyOf()
		val armsCopy = armsModePerTracker.copyOf()
		val imuFlagsCopy = slotIsImuFlags.copyOf()
		val hasAccFlagsCopy = slotHasAccelFlags.copyOf()
		val mountableCopy = BooleanArray(MAX_SLOTS) { k -> slotIsImuFlags[k] && slotAllowMountingFlags[k] }
		val handOffY = cachedHandOffsetY
		val handOffZ = cachedHandOffsetZ
		val polSnap = polaritySnapshot
		revalidatePolaritySnapshotInPlace(polSnap, currentTrackers)
		val hasSnap = polSnap.trackers.any { it != null }
		val priorO24Copy = if (hasSnap) polSnap.priorO24IkMath.copyOf() else null
		val priorQuarCopy = if (hasSnap) polSnap.priorConfirmedQuar.copyOf() else null
		val snapOut = if (hasSnap) polSnap else null
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)

		// Detach capture arrays into a single releasable box and immediately release capBuf so no
		// duplicate array references remain pinned on this stack frame during UnifiedCalibrationSolver.solve().
		val inputBox = detachCaptureInputBox(armsCopy, imuFlagsCopy, hasAccFlagsCopy, priorO24Copy, priorQuarCopy)
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0
		captureHelper.resetTiming()

		try {
			val totalConnected = connCopy.indices.count { connCopy[it] && mountableCopy[it] }
			if (!wasLocked || inputBox == null || totalConnected == 0) {
				inputBox?.set(0, null)
				val skipped = connCopy.indices.filter { connCopy[it] && mountableCopy[it] }.map { BODY_PARTS_11[it] }
				val res = MountingResult(
					appliedCount = 0,
					totalCount = totalConnected,
					skippedParts = skipped,
					mermaidRefined = false,
					summary = if (!wasLocked) "Stand pose not locked" else "Not enough squat frames captured",
					missingMotionHints = if (!wasLocked) listOf("Stand still for 2-3 seconds at the start") else emptyList(),
				)
				lastResult = res
				return makeInvalidOutcome(
					res = res,
					standLocked = wasLocked,
					qStand = Array(NUM_TRACKERS) { qStandCopy[it] },
					hyStand = hyStand,
					conn = BooleanArray(NUM_TRACKERS) { connCopy[it] },
				).also { lastOutcome = it }
			}

			val initBones = buildInitialBones13(
				headShift = headShift,
				neckLength = neckLength,
				shouldersWidth = shouldersWidth,
				shouldersDistance = shouldersDistance,
				upperArmLength = upperArmLength,
				lowerArmLength = lowerArmLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				hipsWidth = hipsWidth,
			)
			val standAnchor = UnifiedCalibrationSolver.StandAnchorInput(
				hasExplicitStandWindow = false,
				qRawStand = qStandCopy,
				hmdYawStandRad = hyStand,
				yStandM = yStand,
			)
			val solveConfig = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = initBones,
				priorStatus = priorStatus ?: detectStatusFromBones13(initBones),
				standAnchor = standAnchor,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				enableO24PolarityCheck = true,
				enableRoleVerification = true,
				blindUnassignedMode = false,
				enableDriftSplines = true,
				computeStrapWarmStart = true,
				handOffsetY = handOffY,
				handOffsetZ = handOffZ,
			)
			val capDur = inputBox[0]?.let { ci ->
				if (ci.nFrames >= 2) ci.tSec[ci.nFrames - 1] - ci.tSec[0] else 0.0
			} ?: 0.0
			val effPriorMask = if (priorValidMask != 0) {
				priorValidMask
			} else if (usingLearnedU && uNomPriors != null) {
				computePriorValidMask(uNomPriors)
			} else {
				0
			}
			val bundle = UnifiedCalibrationSolver.solveWithStrapFitAndSpliceFlag(
				input = takeCaptureInput(inputBox),
				config = solveConfig,
				computeFitReport = true,
				priorUInBnew = if (effPriorMask != 0) uNomPriors else null,
				priorValidMask = effPriorMask,
				priorRRightOldQ4 = priorRRightOldQ4,
				priorHasMnt = priorHasMnt,
			)
			val outcome = buildOutcomeFromUnified(
				res = bundle.result,
				connHint = connCopy,
				standLockedOverride = wasLocked,
				slotMountableFlags = mountableCopy,
				captureDurationSec = capDur,
				hasSpliceBreaks = bundle.hasSpliceBreaks,
				strapFitReport = bundle.fitReport,
				torsoYawTravelDeg = bundle.torsoYawTravelDeg,
				polarityBindingSnapshot = snapOut,
			)
			lastResult = outcome.result
			lastOutcome = outcome
			return outcome
		} finally {
			inputBox?.set(0, null)
			clearCaptureBuffers()
			state = State.IDLE
			standLocked = false
			lastElapsedSec = 0.0
			slotIsImuFlags.fill(true)
			slotHasAccelFlags.fill(true)
			slotAllowMountingFlags.fill(true)
			captureHelper.resetTiming()
			resetLiveTelemetry()
		}
	}

	/**
	 * Stops capture, solves mounting via [UnifiedCalibrationSolver] (`fixedBoneLengths = true`),
	 * and applies the exact 1-click continuous mounting + upright stand reset directly to each
	 * confident tracker (including `8T` feet) on [skeleton] without changing any bone length.
	 */
	private fun mergeOtpeWarmStart(
		trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		skeleton: HumanSkeleton,
		outcome: SolveOutcome,
		warmStart: Map<String, DoubleArray>?,
		rolesSwappedToCanonical: Boolean,
	) {
		mergeOtpeWarmStartFromOutcome(
			trackerPositionEstimator = trackerPositionEstimator,
			skeleton = skeleton,
			outcome = outcome,
			warmStart = warmStart,
			rolesSwappedToCanonical = rolesSwappedToCanonical,
			preserveColdWarmStart = false,
		)
	}

	@Synchronized
	@JvmOverloads
	fun stopAndApply(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		applySwaps: Boolean = false,
	): SolveOutcome {
		if (state == State.IDLE) {
			return lastOutcome ?: makeInvalidOutcome(lastResult ?: MountingResult(0, 0, emptyList(), false, "Auto-Mount is not active"))
		}
		val hpm = skeleton.humanPoseManager
		val headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		val shouldersWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
		val shouldersDistance = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		val upperArmLength = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
		val lowerArmLength = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()
		val upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
		val chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val hipsWidth = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
		cachedHandOffsetY = hpm.getOffset(SkeletonConfigOffsets.HAND_Y).toDouble()
		cachedHandOffsetZ = hpm.getOffset(SkeletonConfigOffsets.HAND_Z).toDouble()
		expectedBodyHeightM = computeExpectedStandingBodyHeightM(
			neckLength = neckLength,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
		)

		val otpeCtx = extractOtpePriorContext(trackerPositionEstimator)
		val priorStatus = PhysicsProportionsCalibrator.detectStatus(hpm).status
		val curT11 = getSkeletonTrackers11(skeleton)
		val outcome = stopAndSolve(
			uNomPriors = otpeCtx.uNomPriors,
			usingLearnedU = otpeCtx.usingLearnedU,
			headShift = headShift,
			neckLength = neckLength,
			shouldersWidth = shouldersWidth,
			shouldersDistance = shouldersDistance,
			upperArmLength = upperArmLength,
			lowerArmLength = lowerArmLength,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			hipsWidth = hipsWidth,
			priorStatus = priorStatus,
			priorValidMask = otpeCtx.priorValidMask,
			priorRRightOldQ4 = otpeCtx.priorRRightOldQ4,
			priorHasMnt = otpeCtx.priorHasMnt,
			currentTrackers = curT11,
		)
		if (!outcome.valid) {
			LogManager.info("[ContinuousMount] Stop: ${outcome.result.summary}")
			return outcome
		}

		lastCanonicalOutcome = outcome
		val didSwap = applySwaps &&
			outcome.swapCandidates.isNotEmpty() &&
			applyCanonicalRolePermutationToSkeleton(skeleton, outcome.rawSlotForCanonical)
		val actuallyApplied = applyOutcomeToSkeleton(
			outcome = outcome,
			skeleton = skeleton,
			resetSource = "ContinuousAutoMount",
			rolesSwappedToCanonical = didSwap,
		)
		val warmStart = if (didSwap) {
			outcome.solvedStrapWarmStart
		} else {
			filterStrapWarmStartForUnswapped(
				outcome.solvedStrapWarmStart,
				outcome.rawSlotForCanonical,
			)
		}
		mergeOtpeWarmStart(trackerPositionEstimator, skeleton, outcome, warmStart, didSwap)
		val appliedOutcome = if (didSwap) {
			val clearedRes = outcome.result.copy(
				swapDetected = false,
				swapCount = 0,
				defaultApplySwaps = false,
				swapCandidates = emptyList(),
			)
			lastResult = clearedRes
			lastCanonicalOutcome = null
			outcome.copy(
				result = clearedRes,
				swapCandidates = emptyList(),
				defaultApplySwaps = false,
				solvedStrapWarmStart = warmStart,
				rolesSwappedToCanonical = true,
			).also { lastOutcome = it }
		} else if (warmStart !== outcome.solvedStrapWarmStart) {
			outcome.copy(solvedStrapWarmStart = warmStart).also { lastOutcome = it }
		} else {
			outcome
		}
		LogManager.info(
			"[ContinuousMount] ${appliedOutcome.result.summary} (actuallyApplied=$actuallyApplied, didSwap=$didSwap, walkFwd=${appliedOutcome.walkFwdSamples}, mermaid=${appliedOutcome.mermaidRefined})",
		)
		return appliedOutcome
	}

	@Synchronized
	@JvmOverloads
	fun applyLastOutcomeSwaps(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		applySwaps: Boolean = true,
	): SolveOutcome? {
		val canon = lastCanonicalOutcome ?: lastOutcome ?: return null
		if (!canon.valid) return canon
		if (!applySwaps) {
			val clearedRes = canon.result.copy(
				swapDetected = false,
				swapCount = 0,
				defaultApplySwaps = false,
				swapCandidates = emptyList(),
			)
			val baseOut = lastOutcome ?: canon
			val updated = baseOut.copy(
				result = clearedRes,
				swapCandidates = emptyList(),
				defaultApplySwaps = false,
			)
			lastResult = clearedRes
			lastOutcome = updated
			lastCanonicalOutcome = null
			return updated
		}
		if (canon.swapCandidates.isEmpty()) return null
		val didSwap = applyCanonicalRolePermutationToSkeleton(skeleton, canon.rawSlotForCanonical)
		if (!didSwap) return null
		val actuallyApplied = applyOutcomeToSkeleton(
			outcome = canon,
			skeleton = skeleton,
			resetSource = "ContinuousAutoMount",
			rolesSwappedToCanonical = true,
		)
		val warmStart = canon.solvedStrapWarmStart
		mergeOtpeWarmStart(trackerPositionEstimator, skeleton, canon, warmStart, true)
		val clearedRes = canon.result.copy(
			swapDetected = false,
			swapCount = 0,
			defaultApplySwaps = false,
			swapCandidates = emptyList(),
		)
		val updated = canon.copy(
			result = clearedRes,
			swapCandidates = emptyList(),
			defaultApplySwaps = false,
			solvedStrapWarmStart = warmStart,
			rolesSwappedToCanonical = true,
		)
		lastResult = clearedRes
		lastOutcome = updated
		lastCanonicalOutcome = null
		LogManager.info("[ContinuousMount] Applied detected swaps & remounted (actuallyApplied=$actuallyApplied, didSwap=$didSwap)")
		return updated
	}

	@Synchronized
	fun snapshot(): MountingSnapshot {
		val perList = ArrayList<TrackerMountStatus>(NUM_TRACKERS)
		var connCount = 0
		var confCount = 0
		for (k in 0 until NUM_TRACKERS) {
			if (!connectedFlags[k] || !slotIsImuFlags[k] || !slotAllowMountingFlags[k]) continue
			connCount++
			if (liveConfident[k]) confCount++
			perList.add(
				TrackerMountStatus(
					bodyPart = BODY_PARTS[k],
					peakTiltDeg = round1(livePeakTiltDeg[k]),
					planarity = round1(livePlanarity[k]),
					confident = liveConfident[k],
				),
			)
		}
		return MountingSnapshot(
			state = state.name,
			elapsedSec = round2(lastElapsedSec),
			standLocked = standLocked,
			squatPeakDeg = round1(squatPeakDeg),
			walkFwdSamples = liveWalkFwdSamples,
			confidentCount = confCount,
			totalConnected = connCount,
			perTracker = perList,
			lastResult = lastResult,
		)
	}

	private fun round1(v: Double): Double = kotlin.math.round(v * 10.0) / 10.0
	private fun round2(v: Double): Double = kotlin.math.round(v * 100.0) / 100.0
}

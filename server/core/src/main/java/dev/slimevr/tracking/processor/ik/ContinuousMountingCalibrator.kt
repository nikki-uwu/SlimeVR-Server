package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.MountingMethods
import dev.slimevr.tracking.processor.ik.IkMath.hmdYawRad
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

/** Fixed-length calibration. The standing anchor and the solver share one capture. */
class ContinuousMountingCalibrator {
	enum class State { IDLE, SETTLING, STANDING, CAPTURING, SOLVING }

	data class MountingResult(
		val appliedCount: Int,
		val totalCount: Int,
		val skippedParts: List<String>,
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
		val walkFwdSamples: Int,
		val result: MountingResult,
		val solvedStrapWarmStart: Map<String, DoubleArray>? = null,
		val solvedStrapGamma: DoubleArray? = null,
		val endDriftRad: DoubleArray? = null,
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
		val armCalMask: Int = 0,
		val armGripRayAndDist: DoubleArray? = null,
	)

	data class MountingSnapshot(
		val state: String,
		val elapsedSec: Double,
		val standLocked: Boolean,
		val squatPeakDeg: Double,
		val totalConnected: Int,
		val lastResult: MountingResult?,
		val savedRecordingPath: String? = null,
		val savedRecordingName: String? = null,
		val savedRecordingBytes: Long = 0L,
		val autoStoppedAtLimit: Boolean = false,
	)

	companion object {
		const val NUM_TRACKERS = 9
		const val MAX_SLOTS = Solver.MAX_BODY_SLOTS
		const val SETTLING_SEC = 1.0
		val BODY_PARTS = arrayOf(
			"HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM", "LEFT_FOOT", "RIGHT_FOOT",
		)

		internal fun fillSkeletonTrackers11(s: HumanSkeleton, dst: Array<Tracker?>) {
			for (k in 0 until NUM_TRACKERS) dst[k] = IkDefaults.sensor(s, k)
			dst[9] = s.leftFootTracker
			dst[10] = s.rightFootTracker
		}

		internal fun getSkeletonTrackers(skeleton: HumanSkeleton) = Array(NUM_TRACKERS) { IkDefaults.sensor(skeleton, it) }

		internal fun getSkeletonTrackers11(skeleton: HumanSkeleton): Array<Tracker?> = Array<Tracker?>(MAX_SLOTS) { null }.also { fillSkeletonTrackers11(skeleton, it) }

		internal fun filterStrapWarmStartForUnswapped(
			warmStart: Map<String, DoubleArray>?,
			rawSlotForCanonical: IntArray,
		): Map<String, DoubleArray>? {
			if (warmStart == null) return null
			val keep = buildAllowKeepMask(rawSlotForCanonical)
			return warmStart.filterKeys { name -> OnlineTrackerPositionEstimator.ALL_EDGES.any { it.name == name && keep[it.index] } }
				.takeIf { it.isNotEmpty() }
		}

		fun buildAllowKeepMask(
			rawSlotForCanonical: IntArray,
			accelPolarityQuarantinedMask: Int = 0,
		): BooleanArray {
			fun kept(k: Int) = rawSlotForCanonical.getOrNull(k) == k && accelPolarityQuarantinedMask and (1 shl k) == 0
			return BooleanArray(IkDefaults.TOTAL_EDGE_SLOTS) { e ->
				val edge = OnlineTrackerPositionEstimator.ALL_EDGES[e]
				kept(edge.parent) && kept(edge.child)
			}
		}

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

		@JvmOverloads
		fun clampEndDriftRad(
			driftRad: Double,
			slot: Int,
			captureDurationSec: Double = 0.0,
			hasSpliceBreaks: Boolean = false,
			torsoYawTravelDeg: Double = 0.0,
		): Double {
			if (!driftRad.isFinite()) return 0.0
			val arm = slot == 7 || slot == 8
			val shortCaptureArmSuppressed = arm &&
				captureDurationSec < Solver.SHORT_CAPTURE_ARM_DRIFT_MIN_SEC &&
				(!torsoYawTravelDeg.isFinite() || torsoYawTravelDeg < Solver.SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG)
			val limit = when {
				hasSpliceBreaks || !captureDurationSec.isFinite() || captureDurationSec <= 0.0 -> Solver.DRIFT_BOUND_RAD
				shortCaptureArmSuppressed -> 0.0
				else -> Solver.maxPhysicalDriftRad(captureDurationSec, arm)
			}
			return driftRad.coerceIn(-limit, limit)
		}

		/** A result indexes physical sensors through its original role unless the wearer accepted a permutation. */
		fun applyOutcomeToSkeleton(
			outcome: SolveOutcome,
			skeleton: HumanSkeleton,
			resetSource: String = "ContinuousAutoMount",
			rolesSwappedToCanonical: Boolean = false,
		): Int {
			if (!outcome.valid) return 0
			val slots = arrayOfNulls<Tracker>(MAX_SLOTS)
			fillSkeletonTrackers11(skeleton, slots)
			val ref = EulerAngles(EulerOrder.YZX, 0f, outcome.hmdYawStandRad.toFloat(), 0f).toQuaternion()
			val head = skeleton.headTracker
			val headNowRef = if (head != null && head.hasRotation && head.status.sendData && IkMath.isFiniteNonZeroQuat(head.getRotation())) {
				pureYawQuat(head.getRotation())
			} else {
				ref
			}
			var mounted = 0
			for (k in 0 until MAX_SLOTS) {
				val target = if (rolesSwappedToCanonical) k else outcome.rawSlotForCanonical.getOrNull(k) ?: continue
				val tr = slots.getOrNull(target) ?: continue
				if (!tr.status.sendData || !tr.allowMounting || !IkDefaults.isPhysicalBodyImuBase(tr)) continue
				if (outcome.confident.getOrNull(k) != true) continue
				val drift = clampEndDriftRad(
					outcome.endDriftRad?.getOrNull(k) ?: 0.0,
					k,
					outcome.captureDurationSec,
					outcome.hasSpliceBreaks,
					outcome.torsoYawTravelDeg,
				)
				val stance = if (k in 7..8) outcome.stanceDyRad?.getOrNull(k) ?: 0.0 else 0.0
				tr.resetsHandler.applyContinuousMountingFromStand(
					qRawStand = outcome.qRawStand[k],
					hmdYawStandRad = (outcome.hmdYawStandRad - drift).toFloat(),
					mountPhiRad = outcome.phiRad[k].toFloat(),
					yawResetOffsetRad = if (stance.isFinite()) stance.coerceIn(-PI / 4, PI / 4).toFloat() else 0f,
				)
				mounted = mounted or (1 shl target)
			}
			// Never leave a skipped unconfident physical IMU unreset on a mismatched heading.
			// Align against current HMD yaw (matching live tr.getRawRotation()), never stale refStand.
			for (k in 0 until NUM_TRACKERS) {
				if (mounted and (1 shl k) != 0) continue
				val tr = slots[k] ?: continue
				if (!tr.status.sendData || IkDefaults.isExternal6DofOptical(tr)) continue
				if (tr.allowReset && tr.needReset) {
					tr.resetsHandler.resetFull(headNowRef)
				}
			}
			if (mounted == 0) return 0
			if (mounted and (1 shl 9) == 0) alignPhysicalFootTracker(slots[9], slots[5], headNowRef)
			if (mounted and (1 shl 10) == 0) alignPhysicalFootTracker(slots[10], slots[6], headNowRef)
			with(skeleton) {
				alignExtraBodyImuTracker(neckTracker, headNowRef)
				if (chestTracker != null) alignExtraBodyImuTracker(upperChestTracker, headNowRef)
				alignExtraBodyImuTracker(leftLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(rightLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(leftShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(rightShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(leftHandTracker, headNowRef)
				alignExtraBodyImuTracker(rightHandTracker, headNowRef)
				legTweaks.resetBuffer()
				localizer.reset()
				highRateRecorder.onResetEvent("mounting", resetSource)
				humanPoseManager.server?.let { server ->
					server.serverGuards.onFullReset()
					server.configManager.vrConfig.resetsConfig.lastMountingMethod = MountingMethods.AUTOMATIC
					server.trackingChecklistManager.resetMountingCompleted = true
					if ((mounted and ((1 shl 9) or (1 shl 10))) != 0) {
						server.trackingChecklistManager.feetResetMountingCompleted = true
					}
					server.configManager.saveConfig()
				}
			}
			return Integer.bitCount(mounted)
		}

		internal class OtpePriorContext(
			val uNomPriors: Array<DoubleArray>? = null,
			val priorValidMask: Int = 0,
			val priorRRightOldQ4: DoubleArray? = null,
			val priorHasMnt: BooleanArray? = null,
		)

		internal fun extractOtpePriorContext(est: OnlineTrackerPositionEstimator?, useLearned: Boolean = true): OtpePriorContext {
			if (est == null) return OtpePriorContext()
			var measured = 0
			val u = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
			for (e in u.indices) {
				val v = u[e]
				if (useLearned && (est.isEdgeGreen(e) || est.isEdgeWarmTrusted(e))) {
					est.copyEdgeU(e, v)
					measured = measured or (1 shl e)
				} else {
					est.copyEdgePrior(e, v)
				}
			}
			val lastMount = DoubleArray(NUM_TRACKERS * 4)
			est.copyLastMountRotQ4(lastMount)
			val hasMount = BooleanArray(NUM_TRACKERS)
			est.copyHasMountFlags(hasMount)
			return OtpePriorContext(u, measured, lastMount, hasMount)
		}

		/** A moved sensor cannot keep the old limb's geometry. A weak fit cannot overwrite a measured prior. */
		internal fun mergeOtpeWarmStartFromOutcome(
			trackerPositionEstimator: OnlineTrackerPositionEstimator,
			skeleton: HumanSkeleton,
			outcome: SolveOutcome,
			warmStart: Map<String, DoubleArray>?,
			rolesSwappedToCanonical: Boolean,
			preserveColdWarmStart: Boolean = false,
		) {
			val est = trackerPositionEstimator
			est.setNominalPriorsFromSkeleton(skeleton)
			val keep = buildAllowKeepMask(outcome.rawSlotForCanonical, outcome.accelPolarityQuarantinedMask)
			val gamma = outcome.solvedStrapGamma?.copyOf() ?: DoubleArray(keep.size)
			val report = outcome.strapFitReport
			val accepted = LinkedHashMap<String, DoubleArray>()
			var verified = 0
			var shifted = 0
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				val e = ed.index
				val c = ed.child
				val p = ed.parent
				val clean = outcome.accelPolarityQuarantinedMask and ((1 shl c) or (1 shl p)) == 0
				val ready = clean && outcome.confident[c] && outcome.confident[p] && (keep[e] || rolesSwappedToCanonical)
				val status = report?.statusCode?.get(e)
				val measured = status == StrapFitCode.CONVERGED_SOLVE.code || (status == StrapFitCode.VERIFIED_PRIOR.code && keep[e])
				val value = report?.uResolved?.get(ed.name) ?: warmStart?.get(ed.name)
				when {
					!ready -> gamma[e] = 0.0

					measured && value != null -> {
						accepted[ed.name] = value
						verified = verified or (1 shl e)
					}

					status == StrapFitCode.PRIOR_MISMATCH_SHIFTED.code && keep[e] -> shifted = shifted or (1 shl e)

					status == StrapFitCode.REUSED_UNVERIFIED.code -> {
						gamma[e] = 0.0
						if (keep[e] && value != null) accepted[ed.name] = value
					}

					status == StrapFitCode.COLD_UNOBSERVED.code && (!preserveColdWarmStart || (keep[e] && (est.isEdgeGreen(e) || est.isEdgeWarmTrusted(e)))) -> gamma[e] = 0.0

					value != null && (status == null || status == StrapFitCode.COLD_UNOBSERVED.code) -> accepted[ed.name] = value

					else -> gamma[e] = 0.0
				}
			}
			est.mergeWarmStartPerEdgeGuarded(accepted, gamma, skeleton, keep, verified, shifted)
		}

		internal fun invalid(message: String, locked: Boolean = false) = SolveOutcome(
			false, locked, Array(MAX_SLOTS) { Quaternion.IDENTITY }, 0.0,
			DoubleArray(MAX_SLOTS), DoubleArray(MAX_SLOTS), DoubleArray(MAX_SLOTS),
			BooleanArray(MAX_SLOTS), BooleanArray(MAX_SLOTS), 0,
			MountingResult(0, 0, emptyList(), message),
		)

		private fun buildMissingMotionHints(
			r: Solver.SolveResult,
			eligible: List<Int>,
			uncertain: List<OnlineTrackerPositionEstimator.EdgeDef>,
			shifted: List<String>,
			fit: StrapPriorFitReport,
		): List<String> {
			val hints = ArrayList<String>()
			fun weak(slots: IntRange, group: IntRange) = slots.any { it in eligible && !r.mountConfident[it] } ||
				uncertain.any { it.index in group && (fit.minCompGamma[it.index] < 0.35 || fit.strapGamma[it.index] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH) }
			if (r.accelPolarityQuarantinedMask != 0) hints.add("Check tracker orientation and accelerometer firmware")
			if (r.globalHeadingStatus == "PROVISIONAL_HOLD") hints.add("Add a gentle turn or lean to lock room heading")
			if (weak(0..2, 0..1) || weak(0..2, 8..8) || r.squatBendFrames < 15) hints.add("Add a squat or forward bow with a gentle torso twist")
			if (weak(3..6, 2..5)) hints.add("Take 2-4 steps with a turn or knee raise")
			if (weak(7..8, 6..7) || (r.armFrames > 0 && !r.armsSolved)) hints.add("Sweep bent elbows (70-130 deg) with a raised arc and bicep curl")
			if (shifted.isNotEmpty()) hints.add("Shifted strap detected on ${shifted.joinToString()} - re-run with full movement to lock")
			return hints
		}

		internal fun outcome(
			r: Solver.SolveResult,
			mountable: BooleanArray,
			duration: Double,
			spliced: Boolean,
			fit: StrapPriorFitReport,
			mapping: IntArray?,
		): SolveOutcome {
			val eligible = r.connected.indices.filter { k -> r.connected[k] && mountable.getOrNull(r.rawSlotForCanonical[k]) == true }
			val skipped = eligible.filterNot { r.mountConfident[it] }.map { BODY_PARTS[it] }
			val count = eligible.size - skipped.size
			val raw = IntArray(MAX_SLOTS) { k ->
				val index = r.rawSlotForCanonical[k]
				if (mapping == null) index else mapping.getOrNull(index) ?: -1
			}
			val swaps = r.swapCandidates
			val edges = OnlineTrackerPositionEstimator.ALL_EDGES.filter {
				it.parent in eligible && it.child in eligible && (it.index != 8 || 1 !in eligible)
			}
			val shifted = edges.filter { fit.shiftedMask and (1 shl it.index) != 0 }.map { it.name }
			val uncertain = edges.filter { fit.verifiedMask and (1 shl it.index) == 0 }
			val hints = buildMissingMotionHints(r, eligible, uncertain, shifted, fit)
			val result = MountingResult(
				appliedCount = count,
				totalCount = eligible.size,
				skippedParts = skipped,
				summary = if (count > 0) "Auto-Mount solved $count/${eligible.size} trackers" else "No trackers had sufficient motion to mount",
				swapDetected = swaps.isNotEmpty(),
				swapCount = swaps.size,
				swapSnrLr = r.swapSnrLr,
				swapLrConfident = r.swapLrConfident,
				defaultApplySwaps = TrackerRoles.defaultApplySwapsForCandidates(swaps, r.swapSnrLr, lrConfident = r.swapLrConfident),
				swapCandidates = swaps,
				strapLockedCount = edges.size - uncertain.size,
				strapTotalCount = edges.size,
				strapShiftedEdges = shifted,
				unverifiedEdges = uncertain.map { it.name },
				missingMotionHints = hints,
				armsSolved = r.armsSolved,
				armRmsCm = r.armRmsCm,
			)
			val cleanTorsoTrav = if (r.torsoYawTravelDeg.isFinite()) r.torsoYawTravelDeg else 0.0
			return SolveOutcome(
				count > 0, r.standLocked, r.qRawStandEff, r.worldYawStandRad,
				DoubleArray(MAX_SLOTS) { -r.alphaRad[it] }, r.peakTiltDeg, r.planarity, r.mountConfident,
				r.connected, r.walkFwdSamples, result, r.strapWarmStart, r.strapGamma,
				endDriftRad = DoubleArray(MAX_SLOTS) { clampEndDriftRad(r.endDriftRad[it], it, duration, spliced, cleanTorsoTrav) },
				accelPolarityQuarantinedMask = r.accelPolarityQuarantinedMask,
				mountSigmaDeg = r.mountSigmaDeg, mountGamma = r.mountGamma, swapCandidates = swaps,
				verifiedRoleSlots = r.predictedSlots.toList(),
				accelPolarityFaults = r.accelPolarityFaults.map {
					PhysicsProportionsCalibrator.AccelPolarityDiagnostic(it.slot, BODY_PARTS[it.slot], it.o24Index, it.label, it.votes, it.r2, it.vertCorr)
				},
				rawSlotForCanonical = raw, stanceDyRad = r.stanceDyRad, swapSnrLr = r.swapSnrLr,
				swapLrConfident = r.swapLrConfident, defaultApplySwaps = result.defaultApplySwaps,
				captureDurationSec = duration, hasSpliceBreaks = spliced, torsoYawTravelDeg = cleanTorsoTrav,
				strapFitStatus = fit.statusCode, strapVerifiedMask = fit.verifiedMask, strapShiftedMask = fit.shiftedMask,
				strapFitReport = fit, armsSolved = r.armsSolved, armRmsCm = r.armRmsCm, squatBendFrames = r.squatBendFrames,
				accelPolarityO24Idx = r.accelPolarityO24Idx.copyOf(MAX_SLOTS),
				accelPolarityFaultMask = r.accelPolarityFaultMask,
				accelPolarityEvaluatedMask = r.accelPolarityEvaluatedMask,
				armCalMask = r.armCalMask,
				armGripRayAndDist = r.armGripRayAndDist?.copyOf(),
			)
		}

		internal fun effectiveArmCalMask(outcome: SolveOutcome, rolesSwappedToCanonical: Boolean): Int {
			var mask = outcome.armCalMask and 3
			if (!rolesSwappedToCanonical) {
				if (outcome.rawSlotForCanonical.getOrElse(7) { 7 } != 7) mask = mask and 1.inv()
				if (outcome.rawSlotForCanonical.getOrElse(8) { 8 } != 8) mask = mask and 2.inv()
			}
			return mask
		}
	}

	private val slots = arrayOfNulls<Tracker>(MAX_SLOTS)
	private var frames: IkCaptureBuffer? = null
	private var stand: StandLock? = null
	private var anchor: Solver.StandAnchorInput? = null
	private var started = 0L
	private var elapsed = 0.0
	private var peak = 0.0
	private var last: SolveOutcome? = null
	var state = State.IDLE
		private set
	val isActive get() = frames != null
	val lastResult get() = last?.result
	val bufferedFrameCount get() = frames?.count ?: 0

	fun start(nowNs: Long = System.nanoTime()) {
		cancel()
		started = nowNs
		frames = IkCaptureBuffer()
		state = State.SETTLING
	}

	fun cancel() {
		frames = null
		stand = null
		anchor = null
		last = null
		peak = 0.0
		elapsed = 0.0
		state = State.IDLE
		slots.fill(null)
	}

	fun onTrackingPausedOrHmdOutage() {
		val b = frames ?: return
		b.gap()
		if (state == State.STANDING && b.count > 0) {
			b.discardBefore(b.count)
			stand = StandLock()
		}
	}

	private fun settle(sec: Double): Boolean {
		elapsed = sec
		if (state != State.SETTLING) return false
		if (sec < SETTLING_SEC) return true
		state = State.STANDING
		stand = StandLock()
		return false
	}

	fun tickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		val b = frames ?: return
		val starting = state == State.SETTLING
		if (settle((nowNs - started) * 1e-9) || starting) return
		fillSkeletonTrackers11(skeleton, slots)
		if (b.read(skeleton, slots, nowNs, started)) observe(b, skeleton.humanPoseManager.userHeightFromConfig.toDouble() + 0.02)
	}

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
		val b = frames ?: return
		if (settle(tSec)) return
		val i = b.direct(tSec, connectedMask, qRaw9x4, aRaw9x3, armsMode)
		if (i < 0) return
		hmdPos3.copyInto(b.hPos, i * 3, 0, 3)
		hmdRot4.copyInto(b.hRot, i * 4, 0, 4)
		if (handPos6 != null && handPos6.size >= 6) {
			b.left.present[i] = handMask and 1 != 0
			b.right.present[i] = handMask and 2 != 0
			handPos6.copyInto(b.left.position, i * 3, 0, 3)
			handPos6.copyInto(b.right.position, i * 3, 3, 6)
		}
		observe(b, PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M + 0.02)
	}

	private fun observe(b: IkCaptureBuffer, height: Double) {
		if (state == State.STANDING) {
			if (b.count == IkCaptureBuffer.DEFAULT_MAX_FRAMES) {
				onTrackingPausedOrHmdOutage()
				return
			}
			anchor = stand!!.observe(b, height) ?: return
			stand = null
			state = State.CAPTURING
		}
		val i = b.count - 1
		if (i < 0) return
		// The UI reports thigh excursion. Confidence comes only from the actual batch fit.
		for (k in 3..4) {
			if (b.valid[i] and (1 shl k) == 0) continue
			val o = (i * b.slots + k) * 4
			val q = anchor!!.qRawStand[k]
			val r = b.q
			val angle = IkMath.quatAngleDeg(
				q.x.toDouble(),
				q.y.toDouble(),
				q.z.toDouble(),
				q.w.toDouble(),
				r[o].toDouble(),
				r[o + 1].toDouble(),
				r[o + 2].toDouble(),
				r[o + 3].toDouble(),
			)
			peak = max(peak, angle)
		}
	}

	internal fun freeze(geometry: CalibGeometry, priors: OtpePriorContext): CalibBatch {
		val b = checkNotNull(frames)
		frames = null
		state = State.SOLVING
		stand = null
		slots.fill(null)
		return CalibBatch(b, geometry, priors, true, anchor, error = if (anchor == null) "Stand pose not locked" else null)
	}

	internal fun finish(value: SolveOutcome): SolveOutcome {
		cancel()
		last = value
		return value
	}

	/** Synchronous entry for direct, offline replay. Live requests use CalibLifecycle. */
	@JvmOverloads
	fun stopAndSolve(
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		bones: DoubleArray? = null,
	): SolveOutcome {
		if (!isActive) return last ?: finish(invalid("Auto-Mount is not active"))
		var mask = 0
		if (usingLearnedU && uNomPriors != null) {
			for (e in uNomPriors.indices) {
				val v = uNomPriors[e]
				if (v.size >= 6 && OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(e, v[0], v[1], v[2], v[3], v[4], v[5])) mask = mask or (1 shl e)
			}
		}
		return finish(freeze(CalibGeometry(custom = bones), OtpePriorContext(uNomPriors, mask)).solve().mount)
	}

	@JvmOverloads
	fun stopAndApply(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		applySwaps: Boolean = false,
	): SolveOutcome {
		if (!isActive) return last ?: finish(invalid("Auto-Mount is not active"))
		val batch = freeze(CalibGeometry(skeleton.humanPoseManager), extractOtpePriorContext(trackerPositionEstimator))
		return apply(batch.solve().mount, skeleton, trackerPositionEstimator, applySwaps)
	}

	internal fun apply(
		outcome: SolveOutcome,
		skeleton: HumanSkeleton,
		est: OnlineTrackerPositionEstimator?,
		applySwaps: Boolean,
	): SolveOutcome {
		if (!outcome.valid) return finish(outcome)
		val swapped = applySwaps &&
			outcome.swapCandidates.isNotEmpty() &&
			CalibRoles.permute(skeleton, outcome.rawSlotForCanonical)
		val applied = applyOutcomeToSkeleton(outcome, skeleton, rolesSwappedToCanonical = swapped)
		if (applied == 0) return finish(invalid("No eligible sensors remain"))
		val warm = if (swapped) outcome.solvedStrapWarmStart else filterStrapWarmStartForUnswapped(outcome.solvedStrapWarmStart, outcome.rawSlotForCanonical)
		if (est != null) mergeOtpeWarmStartFromOutcome(est, skeleton, outcome, warm, swapped)
		val result = if (swapped) outcome.result.copy(swapDetected = false, swapCount = 0, defaultApplySwaps = false, swapCandidates = emptyList()) else outcome.result
		val retainedWarm = if (swapped || result.swapCandidates.isEmpty()) warm else outcome.solvedStrapWarmStart
		return finish(
			outcome.copy(
				result = result.copy(appliedCount = applied),
				swapCandidates = result.swapCandidates,
				defaultApplySwaps = result.defaultApplySwaps,
				solvedStrapWarmStart = retainedWarm,
				rolesSwappedToCanonical = swapped,
			),
		)
	}

	fun applyLastOutcomeSwaps(skeleton: HumanSkeleton, trackerPositionEstimator: OnlineTrackerPositionEstimator?, applySwaps: Boolean): SolveOutcome? {
		val outcome = last ?: return null
		if (outcome.swapCandidates.isEmpty()) return null
		if (applySwaps) return apply(outcome, skeleton, trackerPositionEstimator, true)
		val cleared = outcome.result.copy(swapDetected = false, swapCount = 0, defaultApplySwaps = false, swapCandidates = emptyList())
		val warm = filterStrapWarmStartForUnswapped(outcome.solvedStrapWarmStart, outcome.rawSlotForCanonical)
		return finish(outcome.copy(result = cleared, swapCandidates = emptyList(), defaultApplySwaps = false, solvedStrapWarmStart = warm))
	}

	fun snapshot() = MountingSnapshot(state.name, elapsed, anchor != null, peak, slots.count { it != null && it.status.sendData && it.allowMounting && IkDefaults.isPhysicalBodyImuBase(it) }, lastResult)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * One producer (pose), one solver. Only a short snapshot and an epoch-checked pointer
 * exchange are shared. The worker never holds the monitor across a filter or a park.
 * All times in a publication are relative to the first admissible pose.
 */
class BackgroundReferenceEstimator @JvmOverloads constructor(
	private val startBackgroundWorker: Boolean = true,
) {
	companion object {
		const val OBS_UNOBSERVABLE = 0
		const val OBS_BRIDGED = 1
		const val OBS_OBSERVED = 2
		const val GREEN_MIN_EIG_BG = 12.0
		const val MAX_ARENA_BYTES = 6_291_456L
		const val STRIDE_S = 15.0 // Approximately two independent optical bins
		const val WINDOW_S = 300.0
		const val LAG_NOMINAL_S = 15.0
		const val DEFAULT_REPLAY_LATENCY_S = 0.5
		private const val STRIDE_NS = 15_000_000_000L

		@JvmField
		@Volatile
		var lyingArmsEnabled = true
	}

	/** Independent lying-posture arm publication. Zero arrays; never shares the body result channel. */
	class LyingArmResult {
		@JvmField var valid = false

		@JvmField var chestAnchored = false

		@JvmField var solveSeq = 0L

		@JvmField var sideSeqLeft = 0L

		@JvmField var sideSeqRight = 0L

		@JvmField var solveEpoch = -1L

		@JvmField var rc = 0

		@JvmField var mountEpoch = 0

		@JvmField var topologyMode6T = false

		@JvmField var tPubSec = 0.0

		@JvmField var tPubLeftSec = Double.NaN

		@JvmField var tPubRightSec = Double.NaN

		@JvmField var windowEndTSec = 0.0

		@JvmField var chestYawDeg = 0.0

		@JvmField var chestSigmaDeg = 90.0

		@JvmField var activeMask = 0

		@JvmField var guardHeldMask = 0

		@JvmField var psiLeftDeg = 0.0

		@JvmField var psiRightDeg = 0.0

		@JvmField var sigmaLeftDeg = 90.0

		@JvmField var sigmaRightDeg = 90.0

		@JvmField var armSigmaLeftDeg = Double.NaN

		@JvmField var armSigmaRightDeg = Double.NaN

		@JvmField var obsLeft = OBS_UNOBSERVABLE

		@JvmField var obsRight = OBS_UNOBSERVABLE

		@JvmField var evidenceLeftSec = Double.NEGATIVE_INFINITY

		@JvmField var evidenceRightSec = Double.NEGATIVE_INFINITY

		@JvmField var epochLeft = 0L

		@JvmField var epochRight = 0L

		@JvmField var deffLeftM = 0f

		@JvmField var deffRightM = 0f

		internal var withdrawn = false

		fun hasChestAnchor() = chestAnchored || (valid && chestSigmaDeg in 0.0..12.0)

		fun sideSeq(side: Int): Long {
			val s = if (side == 0) sideSeqLeft else sideSeqRight
			return if (s > 0L) s else solveSeq
		}

		fun tPubSide(side: Int): Double {
			val t = if (side == 0) tPubLeftSec else tPubRightSec
			return if (t.isFinite()) t else tPubSec
		}

		fun armSigmaDeg(side: Int) = if (side == 0) armSigmaLeftDeg else armSigmaRightDeg

		fun psiDeg(side: Int) = if (side == 0) psiLeftDeg else psiRightDeg
		fun sigmaDeg(side: Int) = if (side == 0) sigmaLeftDeg else sigmaRightDeg
		fun obs(side: Int) = if (side == 0) obsLeft else obsRight
		fun evidenceSec(side: Int) = if (side == 0) evidenceLeftSec else evidenceRightSec
		fun epoch(side: Int) = if (side == 0) epochLeft else epochRight
		fun deffM(side: Int) = if (side == 0) deffLeftM else deffRightM

		internal fun begin(epoch: Long, counter: Int, mount: Int, leftEpoch: Long, rightEpoch: Long) {
			valid = false
			withdrawn = false
			chestAnchored = false
			solveEpoch = epoch
			rc = counter
			mountEpoch = mount
			topologyMode6T = false
			tPubSec = 0.0
			windowEndTSec = 0.0
			chestYawDeg = 0.0
			chestSigmaDeg = 90.0
			activeMask = 0
			guardHeldMask = 0
			clearSide(0)
			clearSide(1)
			epochLeft = leftEpoch
			epochRight = rightEpoch
		}

		internal fun clearSide(side: Int) {
			val bit = 1 shl side
			activeMask = activeMask and bit.inv()
			guardHeldMask = guardHeldMask and bit.inv()
			if (side == 0) {
				psiLeftDeg = 0.0
				sigmaLeftDeg = 90.0
				armSigmaLeftDeg = Double.NaN
				sideSeqLeft = 0L
				tPubLeftSec = Double.NaN
				obsLeft = OBS_UNOBSERVABLE
				evidenceLeftSec = Double.NEGATIVE_INFINITY
				deffLeftM = 0f
			} else {
				psiRightDeg = 0.0
				sigmaRightDeg = 90.0
				armSigmaRightDeg = Double.NaN
				sideSeqRight = 0L
				tPubRightSec = Double.NaN
				obsRight = OBS_UNOBSERVABLE
				evidenceRightSec = Double.NEGATIVE_INFINITY
				deffRightM = 0f
			}
		}

		internal fun setEpoch(side: Int, value: Long) {
			if (side == 0) epochLeft = value else epochRight = value
		}

		internal fun setSideSeq(side: Int, seq: Long) {
			if (side == 0) sideSeqLeft = seq else sideSeqRight = seq
		}

		internal fun setSideTPub(side: Int, tPub: Double) {
			if (side == 0) tPubLeftSec = tPub else tPubRightSec = tPub
		}

		internal fun setSide(
			side: Int,
			psiDeg: Double,
			sigmaDeg: Double,
			obs: Int,
			evidenceSec: Double,
			deffM: Float,
			armSigmaDeg: Double = Double.NaN,
		) {
			activeMask = activeMask or (1 shl side)
			if (side == 0) {
				psiLeftDeg = psiDeg
				sigmaLeftDeg = sigmaDeg
				armSigmaLeftDeg = armSigmaDeg
				obsLeft = obs
				evidenceLeftSec = evidenceSec
				deffLeftM = deffM
			} else {
				psiRightDeg = psiDeg
				sigmaRightDeg = sigmaDeg
				armSigmaRightDeg = armSigmaDeg
				obsRight = obs
				evidenceRightSec = evidenceSec
				deffRightM = deffM
			}
		}
	}

	/** Body precision in inverse radians squared. The two optical posteriors are independent. */
	class BackgroundReferenceResult {
		@JvmField var valid = false

		@JvmField var solveSeq = 0L

		@JvmField var solveEpoch = -1L

		@JvmField var rc = 0

		@JvmField var mountEpoch = 0

		@JvmField var tPubSec = 0.0

		@JvmField var tSolveSec = 0.0

		@JvmField var windowEndTSec = 0.0

		@JvmField var windowDurSec = 0.0

		@JvmField var topologyMode6T = false

		@JvmField var hasLeftArm = false

		@JvmField var hasRightArm = false

		@JvmField val psiBgDeg = DoubleArray(9)

		@JvmField val sigmaBgDeg = DoubleArray(9) { 90.0 }

		@JvmField val obsState = IntArray(9)

		@JvmField val lsPub7x7 = DoubleArray(49)

		// Publish only accepted optical headings. A withheld correction is not a measurement.
		@JvmField val armDiagPrec = DoubleArray(2)

		@JvmField var armCtrlActiveMask = 0

		@JvmField var armGuardHeldMask = 0

		@JvmField var armChestIndependentMask = 0

		@JvmField val armCtrlDeffM = FloatArray(2)

		@JvmField val armCtrlSigmaDeg = FloatArray(2) { 90f }

		@JvmField val armEvidenceSec = DoubleArray(2) { Double.NEGATIVE_INFINITY }

		@JvmField val armEpoch = LongArray(2)

		// Keep the physical E8 chord at its canonical location for OTPE.
		@JvmField val uBg = Array(9) { DoubleArray(6) }

		@JvmField val gBg = Array(9) { DoubleArray(36) }

		@JvmField val rhsBg = Array(9) { DoubleArray(6) }

		@JvmField val hasRhsBg = BooleanArray(9)

		@JvmField val minEigBg = DoubleArray(9)

		@JvmField val slipCleanBg = BooleanArray(9)

		@JvmField val uWinBg = DoubleArray(54)

		@JvmField val windowStrapClean = BooleanArray(9)

		@JvmField var windowStrapCleanMask = 0
		internal var mountObserved = false

		internal val payloadBytes
			get() = psiBgDeg.payloadBytes +
				sigmaBgDeg.payloadBytes +
				obsState.payloadBytes +
				lsPub7x7.payloadBytes +
				armDiagPrec.payloadBytes +
				armCtrlDeffM.payloadBytes +
				armCtrlSigmaDeg.payloadBytes +
				armEvidenceSec.payloadBytes +
				armEpoch.payloadBytes +
				uBg.sumOf { it.payloadBytes } +
				gBg.sumOf { it.payloadBytes } +
				rhsBg.sumOf { it.payloadBytes } +
				hasRhsBg.payloadBytes +
				minEigBg.payloadBytes +
				slipCleanBg.payloadBytes +
				uWinBg.payloadBytes +
				windowStrapClean.payloadBytes

		internal fun begin(epoch: Long, counter: Int, mount: Int) {
			valid = false
			rc = counter
			mountEpoch = mount
			solveEpoch = epoch
			windowDurSec = 0.0
			psiBgDeg.fill(0.0)
			sigmaBgDeg.fill(90.0)
			obsState.fill(0)
			lsPub7x7.fill(0.0)
			armDiagPrec.fill(0.0)
			armCtrlActiveMask = 0
			armGuardHeldMask = 0
			armChestIndependentMask = 0
			armCtrlDeffM.fill(0f)
			armCtrlSigmaDeg.fill(90f)
			armEvidenceSec.fill(Double.NEGATIVE_INFINITY)
			armEpoch.fill(0L)
			for (e in BodyHeading.edges) {
				uBg[e].fill(0.0)
				gBg[e].fill(0.0)
				rhsBg[e].fill(0.0)
			}
			hasRhsBg.fill(false)
			slipCleanBg.fill(false)
			minEigBg.fill(0.0)
			windowStrapCleanMask = 0
			uWinBg.fill(0.0)
			windowStrapClean.fill(false)
		}
	}

	data class BackgroundReferenceSnapshot(
		val enabled: Boolean,
		val running: Boolean,
		val buffersAllocated: Boolean,
		val allocatedBytes: Long,
		val valid: Boolean,
		val solveSeq: Long,
		val solvesCompleted: Long,
		val solvesSkippedIdle: Long,
		val solvesAborted: Long,
		val lastSolveCpuMs: Double,
		val lastSolveWallMs: Double,
		val lastDutyCycle: Double,
		val ringFrames: Int,
		val ringSeconds: Double,
		val lastPubLagSec: Double,
		val rc: Int,
		val mountEpoch: Int,
		val obsSlots: Int,
		val greenStrapEdges: Int,
		val mountObservedSlots: Int,
	)

	@Volatile var enabled = true
		private set

	@Volatile var currentRc = 0
		private set

	@Volatile private var mountEpoch = 0

	@Volatile private var armEpochLeft = 0L

	@Volatile private var armEpochRight = 0L

	@Volatile private var firstNs = 0L

	@Volatile var nominalLagS = LAG_NOMINAL_S

	@Volatile var hasOmYawComp = false
		private set

	@Volatile private var worker: Thread? = null

	@Volatile private var arena: BgWindow? = null
	private val epoch = AtomicLong()
	private val solveLock = Any()
	private var geometry = BgGeometry()
	private var nextWorkerNs = 0L
	private var pausedTracking = false
	private var pausedCalibration = false
	private var stabilizing = false
	private var offHead = false
	private var calibrated = false
	private var armMask = 0
	private val applied = DoubleArray(2)
	private val compensation = DoubleArray(7)
	private val frozen = DoubleArray(54)
	private var locked = 0
	private var frozenArmMeasuredMask = 0
	private var calibratedArmMask = 0
	private val calibratedGripRayAndDist = DoubleArray(8)
	private var calibratedGripValidMask = 0
	private var sequence = 0L
	private var dueNs = Long.MAX_VALUE
	private var armSequence = 0L
	private var armDueNs = Long.MAX_VALUE
	private var snapRetiredLeft = 0L
	private var snapRetiredRight = 0L
	private var snapChestChanged = -1.0
	private val empty = BackgroundReferenceResult()
	private val armEmpty = LyingArmResult()

	@Volatile private var latest = empty

	@Volatile private var latestLyingArm = armEmpty
	private var completed = 0L
	private var idle = 0L
	private var aborted = 0L
	private var workMs = 0.0
	private var wallMs = 0.0
	private var duty = 0.0

	fun getLatestResult() = latest
	fun getLatestLyingArmResult() = latestLyingArm
	fun getCurrentMountEpoch() = mountEpoch
	fun getArmEpoch(side: Int): Long = if (side == 0) armEpochLeft else armEpochRight
	fun solveEpoch() = epoch.get()
	fun isBuffersAllocated() = arena != null

	/** Active primitive array payload, including all result buffers. Excludes VM headers and static tables. */
	@Synchronized
	fun totalAllocatedBytes(): Long {
		val a = arena ?: return 0L
		return a.allocatedBytes +
			a.retainedGeometryBytes(geometry) +
			geometry.payloadBytes +
			empty.payloadBytes +
			applied.payloadBytes +
			compensation.payloadBytes +
			frozen.payloadBytes +
			calibratedGripRayAndDist.payloadBytes
	}

	fun getSimTimeSec(nowNs: Long): Double {
		val first = firstNs
		return if (first == 0L) 0.0 else max(0.0, (nowNs - first) * 1e-9)
	}

	@Synchronized
	fun getSnapshot(): BackgroundReferenceSnapshot {
		val a = arena
		val r = latest
		val frames = if (a == null) 0 else min(MAX_FRAMES.toLong(), a.ring.end - a.ring.floor).toInt()
		val span = if (a == null || frames < 2) 0.0 else a.ring.seconds(frames)
		val age = if (a == null || !r.valid) 0.0 else getSimTimeSec(a.ring.tick) - r.tPubSec
		return BackgroundReferenceSnapshot(
			enabled, worker != null, a != null, totalAllocatedBytes(), r.valid,
			r.solveSeq, completed, idle, aborted, workMs, wallMs, duty,
			frames, span, age, currentRc, mountEpoch, r.obsState.count { it > 0 },
			r.slipCleanBg.count { it }, if (r.valid && r.mountObserved) 1 else 0,
		)
	}

	@Synchronized
	fun setAppliedArmState(leftDeg: Double, rightDeg: Double, leftAnchored: Boolean, rightAnchored: Boolean) {
		applied[0] = leftDeg
		applied[1] = rightDeg
		armMask = (if (leftAnchored) 1 else 0) or (if (rightAnchored) 2 else 0)
	}

	@Synchronized
	fun clearAppliedArmState() {
		armMask = 0
		applied.fill(0.0)
	}

	/**
	 * Snapshots online strap offsets (`54` doubles = 9 edges x 6) and lock masks.
	 * [armMeasuredMask] uses OTPE edge bits (`1 shl 6` = L_UA `E6`, `1 shl 7` = R_UA `E7`).
	 */
	@JvmOverloads
	@Synchronized
	fun setFrozenOnlineStrapEstimates(
		uOnline54: DoubleArray,
		lockedMask: Int,
		armMeasuredMask: Int = 0,
	) {
		uOnline54.copyInto(frozen, endIndex = 54)
		locked = lockedMask
		frozenArmMeasuredMask = armMeasuredMask and 0xC0
	}

	/**
	 * Records calibrated upper-arm context (`armCalMask`: bit 0 = L_UA, bit 1 = R_UA) and
	 * optional controller grip ray + effective forearm distance `[L_cx, L_cy, L_cz, L_dEff, R_cx, R_cy, R_cz, R_dEff]`.
	 */
	@Synchronized
	fun setCalibratedArmContext(armCalMask: Int, gripRayAndDist: DoubleArray?) {
		calibratedArmMask = armCalMask and 3
		calibratedGripValidMask = 0
		calibratedGripRayAndDist.fill(0.0)
		if (gripRayAndDist != null && gripRayAndDist.size >= 8) {
			for (side in 0..1) {
				val base = side * 4
				val cx = gripRayAndDist[base]
				val cy = gripRayAndDist[base + 1]
				val cz = gripRayAndDist[base + 2]
				val dEff = gripRayAndDist[base + 3]
				if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite() || !dEff.isFinite()) continue
				if (dEff !in 0.20..0.55) continue
				val norm = sqrt(cx * cx + cy * cy + cz * cz)
				if (!norm.isFinite() || norm !in 0.9..1.1) continue
				var ux = cx / norm
				val uy = cy / norm
				var uz = cz / norm
				if (BackgroundArmV2.isLegacyRawOpenVrGripRay(side, ux, uy, uz)) {
					ux = -ux
					uz = -uz
					BackgroundArmV2.logLegacyGripAutoCorrectionOnce()
				}
				calibratedGripRayAndDist[base] = ux
				calibratedGripRayAndDist[base + 1] = uy
				calibratedGripRayAndDist[base + 2] = uz
				calibratedGripRayAndDist[base + 3] = dEff
				calibratedGripValidMask = calibratedGripValidMask or (1 shl side)
			}
		}
	}

	@Synchronized
	internal fun copyCalibratedGripForTest(out8: DoubleArray): Int {
		calibratedGripRayAndDist.copyInto(out8, endIndex = minOf(8, out8.size))
		return calibratedGripValidMask
	}

	@Synchronized
	fun requestStrapPriorReanchor(edgeMask: Int) {
		if (edgeMask == 0) return
		val a = arena ?: return
		for (e in BodyHeading.edges) {
			if (edgeMask and (1 shl e) != 0) a.prior.straps[e].clear()
		}
		// A historical solve must never put the superseded prior back.
		a.geometryRevision++
	}

	@Synchronized
	fun setBoneOffsetsFromSkeleton(skeleton: HumanSkeleton) {
		val pose = skeleton.humanPoseManager
		fun length(offset: SkeletonConfigOffsets) = pose.getOffset(offset).toDouble()
		geometry = BgGeometry(
			length(SkeletonConfigOffsets.HEAD), length(SkeletonConfigOffsets.NECK),
			length(SkeletonConfigOffsets.UPPER_CHEST) + length(SkeletonConfigOffsets.CHEST),
			length(SkeletonConfigOffsets.WAIST), length(SkeletonConfigOffsets.HIP),
			length(SkeletonConfigOffsets.HIPS_WIDTH),
			length(SkeletonConfigOffsets.UPPER_LEG), length(SkeletonConfigOffsets.LOWER_LEG),
			length(SkeletonConfigOffsets.SHOULDERS_WIDTH), length(SkeletonConfigOffsets.SHOULDERS_DISTANCE),
			length(SkeletonConfigOffsets.UPPER_ARM), length(SkeletonConfigOffsets.LOWER_ARM),
		)
		if (arena != null) invalidate()
	}

	@Synchronized
	fun setCalibratedMountingMode(calibrated: Boolean) {
		if (this.calibrated == calibrated) return
		this.calibrated = calibrated
		invalidate()
	}

	@Synchronized
	fun setOmYawCompRad7(rc: Int, yc7: DoubleArray?) {
		if (rc >= 0 && rc != currentRc) return
		compensation.fill(0.0)
		if (yc7 != null) yc7.copyInto(compensation, endIndex = min(7, yc7.size))
		hasOmYawComp = compensation.any { abs(it) > 1e-9 }
		arena?.ring?.setCompensation(compensation)
	}

	@Synchronized
	fun setOmYawCompFromLedger(rc: Int, ledger: YawGaugeLedger) {
		if (rc != currentRc) return
		hasOmYawComp = ledger.copyOmYawCompRad(compensation) != 0
		arena?.ring?.setCompensation(compensation)
	}

	private fun invalidate() {
		epoch.incrementAndGet()
		dueNs = Long.MAX_VALUE
		armDueNs = Long.MAX_VALUE
		latest = empty
		latestLyingArm = armEmpty
		arena?.ring?.interrupt()
		LockSupport.unpark(worker)
	}

	@Synchronized
	private fun retireArmAuthority(a: BgWindow, events: Int) {
		val chestSlip = events and ARM_RETIRED_CHEST_SLIP != 0
		val retireL = chestSlip || events and ARM_RETIRED_LEFT != 0
		val retireR = chestSlip || events and ARM_RETIRED_RIGHT != 0
		if (chestSlip) a.prior.chestShift(a.ring.chestChanged)
		for (side in 0..1) {
			if (if (side == 0) !retireL else !retireR) continue
			a.prior.arms[side].clear()
			a.prior.arms[side].retiredSeq = maxOf(a.ring.retired[2], a.ring.retired[7 + side], a.ring.retired[10 + side])
			if (side == 0) armEpochLeft++ else armEpochRight++
			armMask = armMask and (1 shl side).inv()
			if (dueNs != Long.MAX_VALUE && a.result !== latest) {
				clearArmResult(a.result, side)
				a.result.armEpoch[side] = getArmEpoch(side)
			}
			if (armDueNs != Long.MAX_VALUE && a.armResult !== latestLyingArm) {
				a.armResult.clearSide(side)
				a.armResult.setEpoch(side, getArmEpoch(side))
				if (a.armResult.activeMask == 0) {
					a.armResult.valid = false
					if (chestSlip) a.armResult.chestAnchored = false
					a.armResult.withdrawn = latestLyingArm.valid || latestLyingArm.chestAnchored
				}
			}
		}
	}

	private fun clearArmResult(r: BackgroundReferenceResult, side: Int) {
		val bit = 1 shl side
		val k = 7 + side
		r.armCtrlActiveMask = r.armCtrlActiveMask and bit.inv()
		r.armGuardHeldMask = r.armGuardHeldMask and bit.inv()
		r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
		r.armDiagPrec[side] = 0.0
		r.armCtrlDeffM[side] = 0f
		r.armCtrlSigmaDeg[side] = 90f
		r.armEvidenceSec[side] = Double.NEGATIVE_INFINITY
		r.obsState[k] = OBS_UNOBSERVABLE
		r.psiBgDeg[k] = 0.0
		r.sigmaBgDeg[k] = 90.0
	}

	@Synchronized
	fun onFullReset() = newFrame(BgReset.FULL)

	@JvmOverloads
	@Synchronized
	fun onMountingReset(yawResetIncluded: Boolean = true) = newFrame(if (yawResetIncluded) BgReset.MOUNT else BgReset.MOUNT_ONLY)

	@Synchronized
	fun onYawReset() = newFrame(BgReset.YAW)

	private fun newFrame(type: BgReset) {
		currentRc++
		if (type != BgReset.YAW) {
			mountEpoch++
			locked = 0
			frozenArmMeasuredMask = 0
			arena?.prior?.clear()
			setOmYawCompRad7(-1, null)
		}
		if (type == BgReset.FULL) {
			calibratedArmMask = 0
			calibratedGripValidMask = 0
			calibratedGripRayAndDist.fill(0.0)
		} else if ((type == BgReset.MOUNT_ONLY || type == BgReset.MOUNT) && !calibrated) {
			calibratedArmMask = 0
		}
		clearAppliedArmState()
		invalidate()
		// No ring yet means no preceding pose and no defensible frame-zero anchor.
		val a = arena ?: return
		a.ring.reset(type, currentRc)
	}

	@Synchronized
	fun onSensorReplacement(mask: Int) {
		if (mask == 0) return
		if (mask and (4 or 128) != 0) {
			armEpochLeft++
			armMask = armMask and 1.inv()
			frozenArmMeasuredMask = frozenArmMeasuredMask and (1 shl 6).inv()
		}
		if (mask and (4 or 256) != 0) {
			armEpochRight++
			armMask = armMask and 2.inv()
			frozenArmMeasuredMask = frozenArmMeasuredMask and (1 shl 7).inv()
		}
		if (mask and 128 != 0) calibratedArmMask = calibratedArmMask and 1.inv()
		if (mask and 256 != 0) calibratedArmMask = calibratedArmMask and 2.inv()
		currentRc++
		mountEpoch++
		invalidate()
		val a = arena ?: return
		a.ring.retire(mask)
		a.prior.retire(mask)
		for (side in 0..1) {
			if (mask and (4 or (128 shl side)) != 0) {
				a.prior.arms[side].retiredSeq = maxOf(a.ring.retired[2], a.ring.retired[7 + side], a.ring.retired[10 + side])
			}
		}
		for (e in BodyHeading.edges) {
			if (mask and endpoints(e) != 0) locked = locked and (1 shl e).inv()
		}
	}

	@Synchronized
	fun onStrapColdReset() {
		locked = 0
		frozenArmMeasuredMask = 0
		invalidate()
		arena?.prior?.clear()
		arena?.ring?.discard()
	}

	@Synchronized
	fun onRecenterShift() = invalidate()

	@Synchronized
	fun setPausedForCalibrationState(paused: Boolean) {
		if (pausedCalibration != paused) {
			pausedCalibration = paused
			invalidate()
		}
	}

	@Synchronized
	fun setPausedForTrackingState(paused: Boolean) {
		if (pausedTracking != paused) {
			pausedTracking = paused
			invalidate()
		}
	}

	@Synchronized
	fun setHmdStabilizingState(stabilizing: Boolean) {
		if (this.stabilizing != stabilizing) {
			this.stabilizing = stabilizing
			invalidate()
		}
	}

	@Synchronized
	fun setEnabledState(enable: Boolean) {
		if (enabled == enable) return
		enabled = enable
		if (!enable) releaseBuffers()
	}

	@Synchronized
	fun releaseBuffers() {
		invalidate()
		arena = null
		nextWorkerNs = 0L
	}

	private fun active() = enabled && !pausedTracking && !pausedCalibration && !stabilizing && !offHead

	@Synchronized
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long,
		hasCleanResetFlag: Boolean,
		hmdStabilizingFlag: Boolean,
	): Boolean {
		if (!enabled || pausedTracking || pausedCalibration || stabilizing || hmdStabilizingFlag || skeleton.getPauseTracking()) return false
		val manager = skeleton.ikHeadingManager
		val bus = manager.frontEndBus
		if (bus.lastTickNs != nowNs) return false
		for (k in 0..6) {
			if (k != 1 && bus.sensor(k) == null) {
				if (arena != null) releaseBuffers()
				return false
			}
		}
		val suspended = !hasCleanResetFlag || !bus.hmdFresh || !bus.hasQHmd || manager.postureState.hmdOffHead
		if (suspended != offHead) {
			offHead = suspended
			invalidate()
		}
		if (suspended) return false
		if (firstNs == 0L) firstNs = nowNs
		val a = arena ?: BgWindow(epoch).also {
			arena = it
			nextWorkerNs = nowNs + STRIDE_NS
			startWorker()
		}
		val mounting = manager.onlineMounting
		val retiredArms = a.ring.ingest(skeleton, bus, nowNs, getSimTimeSec(nowNs), mounting)
		if (retiredArms != 0) retireArmAuthority(a, retiredArms)
		if (worker != null && nowNs >= nextWorkerNs && !a.dispatched) {
			a.dispatched = true
			LockSupport.unpark(worker)
		}
		return true
	}

	@Synchronized
	fun startWorker() {
		if (!startBackgroundWorker || worker != null || !enabled || arena == null) return
		val thread = Thread({ runWorker() }, "BackgroundRef-Worker")
		thread.isDaemon = true
		thread.priority = Thread.MIN_PRIORITY
		worker = thread
		thread.start()
	}

	fun shutdown() {
		val previous = synchronized(this) {
			val thread = worker
			enabled = false
			releaseBuffers()
			worker = null
			thread
		}
		if (previous != null) {
			LockSupport.unpark(previous)
			try {
				previous.join(1000)
			} catch (_: InterruptedException) {
				Thread.currentThread().interrupt()
			}
		}
	}

	private fun runWorker() {
		val thread = Thread.currentThread()
		var generation = -1
		try {
			while (worker === thread && !thread.isInterrupted) {
				val scheduling = IkThreadSchedulerHook.configGeneration.get()
				if (generation != scheduling) {
					generation = scheduling
					IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
				}
				if (!solve(true, 0L)) LockSupport.parkNanos(200_000_000L)
			}
		} finally {
			synchronized(this) { if (worker === thread) worker = null }
		}
	}

	@JvmOverloads
	fun solveWindowSyncForReplay(nowNs: Long, publishDelayS: Double = DEFAULT_REPLAY_LATENCY_S): Boolean {
		val delayNs = (max(0.0, publishDelayS) * 1e9).toLong()
		val solved = solve(false, nowNs + delayNs)
		if (delayNs == 0L) {
			val flushed = advanceReplayPublish(nowNs)
			return solved && flushed
		}
		return solved
	}

	@Synchronized
	fun advanceReplayPublish(nowNs: Long): Boolean {
		val a = arena ?: return false
		if (!active()) return false
		val curEpoch = epoch.get()
		var published = false
		if (dueNs != Long.MAX_VALUE && nowNs >= dueNs && a.result.solveEpoch == curEpoch) {
			for (side in 0..1) {
				val cur = getArmEpoch(side)
				if (a.result.armEpoch[side] != cur) {
					clearArmResult(a.result, side)
					a.result.armEpoch[side] = cur
				}
			}
			publish(a)
			published = true
		}
		if (armDueNs != Long.MAX_VALUE && nowNs >= armDueNs && a.armResult.solveEpoch == curEpoch) {
			for (side in 0..1) {
				val cur = getArmEpoch(side)
				if (a.armResult.epoch(side) != cur) {
					a.armResult.clearSide(side)
					a.armResult.setEpoch(side, cur)
				}
			}
			if (a.armResult.valid && a.armResult.chestAnchored && a.armResult.activeMask != 0) {
				publishLyingArm(a)
				published = true
			} else if (a.armResult.withdrawn || latestLyingArm.valid || latestLyingArm.chestAnchored) {
				a.armResult.valid = false
				a.armResult.chestAnchored = false
				a.armResult.activeMask = 0
				publishLyingArm(a)
			} else {
				a.armResult.valid = false
				armDueNs = Long.MAX_VALUE
			}
		}
		return published
	}

	private fun publish(a: BgWindow) {
		latest = a.result
		a.result = if (a.result === a.first) a.second else a.first
		dueNs = Long.MAX_VALUE
	}

	private fun publishLyingArm(a: BgWindow) {
		latestLyingArm = a.armResult
		a.armResult = if (a.armResult === a.armFirst) a.armSecond else a.armFirst
		armDueNs = Long.MAX_VALUE
	}

	@Synchronized
	internal fun takeWindow(paced: Boolean): BgWindow? {
		val a = arena ?: return null
		a.dispatched = false
		val ring = a.ring
		if (!active() || ring.end - ring.floor < 25 || ring.interrupted || dueNs != Long.MAX_VALUE || armDueNs != Long.MAX_VALUE) return null
		if (paced && ring.tick < nextWorkerNs) return null
		if (ring.end == a.lastSolved) return null
		nextWorkerNs = ring.tick + STRIDE_NS
		val curEpoch = epoch.get()
		a.result.begin(curEpoch, currentRc, mountEpoch)
		a.result.armEpoch[0] = armEpochLeft
		a.result.armEpoch[1] = armEpochRight
		a.armResult.begin(curEpoch, currentRc, mountEpoch, armEpochLeft, armEpochRight)
		a.snapshot(geometry, calibrated, nominalLagS, paced)
		snapRetiredLeft = ring.retired[10]
		snapRetiredRight = ring.retired[11]
		snapChestChanged = ring.chestChanged
		applied.copyInto(a.applied)
		a.anchored = armMask
		frozen.copyInto(a.frozen)
		a.locked = locked
		a.armCalMask = calibratedArmMask
		a.armStrapMeasuredMask = frozenArmMeasuredMask
		calibratedGripRayAndDist.copyInto(a.armGripRayAndDist)
		a.armGripValidMask = calibratedGripValidMask
		return a
	}

	private fun solve(paced: Boolean, releaseNs: Long): Boolean = synchronized(solveLock) {
		val a = takeWindow(paced) ?: return false
		val start = System.nanoTime()
		a.pacer.beginPass(a.result.solveEpoch)
		try {
			a.run()
			commit(a, releaseNs, start)
		} catch (_: BgCancelled) {
			synchronized(this) { aborted++ }
			false
		} finally {
			a.pacer.endPass()
		}
	}

	@Synchronized
	internal fun commit(a: BgWindow, releaseNs: Long, start: Long): Boolean {
		if (arena !== a || !active() || a.revision != a.geometryRevision || a.cancelled()) {
			aborted++
			return false
		}
		val ring = a.ring
		val r = a.result
		val chestSlipped = ring.chestChanged > snapChestChanged
		val bgChestShiftT = a.body.chestShift
		val bgChestShifted = bgChestShiftT > a.prior.shoulderSince
		val leftRetired = chestSlipped || r.armEpoch[0] != armEpochLeft || ring.retired[10] != snapRetiredLeft
		val rightRetired = chestSlipped || r.armEpoch[1] != armEpochRight || ring.retired[11] != snapRetiredRight
		if (chestSlipped) a.next.chestShift(ring.chestChanged)
		if (leftRetired) {
			a.next.arms[0].clear()
			a.next.arms[0].retiredSeq = maxOf(ring.retired[2], ring.retired[7], ring.retired[10])
			clearArmResult(r, 0)
			r.armEpoch[0] = armEpochLeft
			a.armResult.clearSide(0)
			a.armResult.setEpoch(0, armEpochLeft)
		}
		if (rightRetired) {
			a.next.arms[1].clear()
			a.next.arms[1].retiredSeq = maxOf(ring.retired[2], ring.retired[8], ring.retired[11])
			clearArmResult(r, 1)
			r.armEpoch[1] = armEpochRight
			a.armResult.clearSide(1)
			a.armResult.setEpoch(1, armEpochRight)
		}
		val la = a.armResult
		if (chestSlipped) {
			la.chestAnchored = false
			la.clearSide(0)
			la.clearSide(1)
		}
		val prev = latestLyingArm
		val sameFrame = prev.valid &&
			prev.solveEpoch == la.solveEpoch &&
			prev.rc == la.rc &&
			prev.mountEpoch == la.mountEpoch &&
			prev.topologyMode6T == la.topologyMode6T
		val nextSeq = armSequence + 1L
		for (side in 0..1) {
			val bit = 1 shl side
			val retiredSide = if (side == 0) leftRetired else rightRetired
			if (la.chestAnchored && la.activeMask and bit != 0) {
				la.setSideSeq(side, nextSeq)
				la.setSideTPub(side, la.tPubSec)
			} else if (la.chestAnchored &&
				!retiredSide &&
				la.guardHeldMask and bit == 0 &&
				sameFrame &&
				(prev.activeMask and bit != 0) &&
				prev.epoch(side) == la.epoch(side) &&
				!(a.arms.lyingPressedUntilSec(side) >= prev.evidenceSec(side)) &&
				!(bgChestShifted && bgChestShiftT >= prev.evidenceSec(side))
			) {
				val prevArmSigma = prev.armSigmaDeg(side)
				val baseArmSigma = if (prevArmSigma.isFinite()) prevArmSigma else prev.sigmaDeg(side)
				val combinedSigma = hypot(baseArmSigma, la.chestSigmaDeg)
				if (combinedSigma.isFinite() && combinedSigma <= 15.0) {
					la.setSide(
						side = side,
						psiDeg = prev.psiDeg(side),
						sigmaDeg = combinedSigma,
						obs = prev.obs(side),
						evidenceSec = prev.evidenceSec(side),
						deffM = prev.deffM(side),
						armSigmaDeg = baseArmSigma,
					)
					la.setSideSeq(side, prev.sideSeq(side))
					la.setSideTPub(side, prev.tPubSide(side))
				}
			}
		}
		la.valid = la.chestAnchored && la.activeMask != 0
		a.lastSolved = a.end
		val old = a.prior
		a.prior = a.next
		a.next = old
		wallMs = (System.nanoTime() - start) * 1e-6
		workMs = max(0.0, wallMs - a.pacer.totalParkNs * 1e-6)
		duty = workMs / max(wallMs, 1e-9)
		if (a.idle) idle++ else completed++
		var published = false
		if (r.valid) {
			r.solveSeq = ++sequence
			if (a.paced) publish(a) else dueNs = releaseNs
			published = true
		}
		if (la.valid) {
			la.withdrawn = false
			la.solveSeq = ++armSequence
			if (a.paced) publishLyingArm(a) else armDueNs = releaseNs
			published = true
		} else if (prev.valid || prev.chestAnchored) {
			la.valid = false
			la.chestAnchored = false
			la.activeMask = 0
			la.withdrawn = true
			la.solveSeq = ++armSequence
			if (a.paced) publishLyingArm(a) else armDueNs = releaseNs
		}
		return published
	}
}

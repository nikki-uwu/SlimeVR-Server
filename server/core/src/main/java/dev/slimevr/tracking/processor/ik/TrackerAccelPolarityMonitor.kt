package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.eiren.util.logging.LogManager
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Runtime 50 Hz, zero-allocation, yaw-invariant 4-op `R_z(k*90)` accelerometer polarity verifier
 * (`0 = I, 1 = Rz(+90), 2 = Rz(180), 3 = Rz(270)`).
 *
 * Purified for verified SlimeVR hardware faults (`TrackersUDPServer` protocol `< 22` aux-IMU
 * `sensorId = 1` `R_z(180)` and general PCB yaw rotations `R_z(0, 90, 180, 270)`), preserving
 * `IkDefaults.O24_*` indices `0..3` for 100% downstream ABI compatibility while eliminating the
 * 24-op `O_24` 9x9 Gram search and delegating HMD SVF4 strictly to [FrontEndSignalBus].
 *
 * Uses the exact 3-channel linear `R_z` projection (`b0 = gx*ax + gy*ay`, `b1 = -gx*ay + gy*ax`,
 * `b2 = gz*az`, built strictly from raw sensor quaternion `q_raw` and raw sensor-local
 * acceleration `a_sens` to eliminate self-feedback) correlated against cervical-neck HMD vertical
 * acceleration `a_y_hmd_bp(t)`.
 *
 * Decision pipeline:
 *  - Stage 1 (yaw-invariant): Tier-A `g_xy >= 0.70` then all-orientation `R_z(k*90)` scoring plus
 *    a strictly-gated 3D peer fast path, with strict zero-FP floor (`r(0) >= 0.25` never fires).
 *    Breaching slots enter immediate quarantine (`accelPolarityTrusted = false`) and peel
 *    iteratively starting from the most negative `r(0)`.
 *  - Stage 2 (3D peer-edge confirmation): verifies the candidate `op` in aligned 3D world frame
 *    against healthy adjacent kinematic peers (`r_p(0) >= 0.50`, HMD fallback) requiring
 *    `r_3d(op) >= 0.65`, `+0.40` correlation gain, and `>= 35%` residual RMS reduction before
 *    committing `tracker.accelPolarityOp = op` and lifting quarantine.
 */
class TrackerAccelPolarityMonitor {

	companion object {
		const val NUM_SLOTS = IkDefaults.NUM_IMUS
		const val RZ_OP_COUNT = 4
		internal const val SLOT_CH_STRIDE = 15
		const val STAGE_MONITORING = 0
		const val STAGE_QUARANTINED = 1
		const val STAGE_CONFIRMED = 2
		const val STAGE_UNRESOLVABLE = 3

		private const val MIN_DT_NS = 19_000_000L // ~50 Hz decimation
		private const val MAX_DT_S = 0.25
		private const val FC_HZ = 3.0
		private const val WC = 2.0 * PI * FC_HZ
		private const val HP_FC_HZ = 0.30
		private const val HP_WC = 2.0 * PI * HP_FC_HZ
		private const val SVF_WARMUP_S = 0.60

		// Stage-1 thresholds (strict 0-FP floor on healthy trackers)
		private const val EVAL_INTERVAL_S = 1.0
		private const val EXC_AY_HMD_MIN = 0.35
		private const val MAX_W_HMD_DEG_S = 180.0
		private const val MAX_A_SENS_MPS2 = 40.0
		private const val MAG_GATE_MPS2 = 0.20
		private const val MIN_MAG_FRAMES = 50
		private const val MIN_MAG_RATIO = 0.25
		private const val MIN_CORR_MAG = 0.35
		private const val MIN_EXC_FRAMES = 100 // 2.0 s excited @ 50 Hz
		private const val MIN_BOUTS = 2
		private const val MIN_BOUT_FRAMES = 35 // 0.7 s excited per bout
		private const val BOUT_SEP_S = 2.0
		private const val HEALTHY_R0_SKIP = 0.25
		private const val HEALTHY_PEER_R0_MIN = 0.50
		private const val MIN_MEAN_GXY = 0.45
		private const val GXY_TIER_A_MIN = 0.70

		// Strictly-gated Stage-1 3D peer anti-correlation fast path (R_z(k*90), >= 2 peers agree)
		private const val PEER3D_MIN_FRAMES = 100 // 2.0 s mutually excited @ 50 Hz
		private const val PEER3D_MIN_EXC = 0.45
		private const val PEER3D_RATIO_MIN = 0.40
		private const val PEER3D_RATIO_MAX = 2.50
		private const val PEER3D_MAX_R0 = 0.05
		private const val PEER3D_MIN_R = 0.72
		private const val PEER3D_MIN_GAIN = 0.65
		private const val PEER3D_MIN_MARGIN = 0.30
		private const val PEER3D_MIN_RMS_DROP = 0.40
		private const val PEER3D_HEALTHY_NEIGHBOR_R0 = 0.65

		// Tier A (R_z(k*90))
		private const val RZ180_MAX_R0 = -0.25
		private const val RZ180_MIN_R = 0.60
		private const val RZ180_MIN_GAIN = 0.50
		private const val RZ180_MIN_MARGIN = 0.25
		private const val RZ90_MAX_R0 = 0.25
		private const val RZ90_MIN_R = 0.70
		private const val RZ90_MIN_GAIN = 0.50
		private const val RZ90_MIN_MARGIN = 0.30

		// Stage-2 3D peer-edge confirmation
		private const val STAGE2_MIN_FRAMES = 100 // 2.0 s excited @ 50 Hz
		private const val STAGE2_MAX_FRAMES = 300 // 6.0 s timeout
		private const val STAGE2_MIN_PEER_EXC = 0.50
		private const val STAGE2_MIN_EXC = 0.20
		private const val STAGE2_RATIO_MIN = 0.40
		private const val STAGE2_RATIO_MAX = 2.50
		private const val STAGE2_REPROBE_COOLDOWN_S = 10.0
		private const val STAGE2_MIN_R3D = 0.65
		private const val STAGE2_MIN_R3D_GAIN = 0.40
		private const val STAGE2_MIN_RMS_DROP = 0.35
		private const val STAGE2_FALSE_ALARM_R0 = 0.55

		private const val MAX_NEIGHBORS = 4
		private const val STAGE2_PEERS = MAX_NEIGHBORS + 1 // 0..3 body neighbors, 4 = HMD fallback

		// Adjacent kinematic tree neighbors per slot (padded with -1)
		private val PEER_NEIGHBORS = arrayOf(
			intArrayOf(2, 1, 3, 4), // 0 HIP -> CHEST, WAIST, L_TH, R_TH
			intArrayOf(2, 0, -1, -1), // 1 WAIST -> CHEST, HIP
			intArrayOf(0, 1, 7, 8), // 2 CHEST -> HIP, WAIST, L_UA, R_UA
			intArrayOf(0, 5, -1, -1), // 3 L_TH -> HIP, L_SH
			intArrayOf(0, 6, -1, -1), // 4 R_TH -> HIP, R_SH
			intArrayOf(3, -1, -1, -1), // 5 L_SH -> L_TH
			intArrayOf(4, -1, -1, -1), // 6 R_SH -> R_TH
			intArrayOf(2, -1, -1, -1), // 7 L_UA -> CHEST
			intArrayOf(2, -1, -1, -1), // 8 R_UA -> CHEST
		)

		private val SLOT_LABELS = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"L_THIGH",
			"R_THIGH",
			"L_SHIN",
			"R_SHIN",
			"L_UA",
			"R_UA",
		)
	}

	@Volatile
	var enabled: Boolean = true

	/** 9-bit mask: bit `k` is `1` iff slot `k`'s accelerometer polarity is currently trusted. */
	@Volatile
	var accelTrustedMask: Int = 0x1FF
		private set

	private var headShiftM: Double = 0.10
	private var neckLengthM: Double = 0.10
	private var lastStepNs: Long = 0L
	private var simTimeS: Double = 0.0
	private var lastEvalS: Double = 0.0

	// Per-slot lifecycle & identity tracking (live skeleton mode)
	private val boundTracker = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val boundProtoVer = IntArray(NUM_SLOTS) { -1 }
	private val boundHwGen = LongArray(NUM_SLOTS) { -1L }
	private val resolvedOp = IntArray(NUM_SLOTS)
	private val candidateOp = IntArray(NUM_SLOTS)
	private val slotStage = IntArray(NUM_SLOTS)
	private val slotTrusted = BooleanArray(NUM_SLOTS) { true }
	private val lastR0 = DoubleArray(NUM_SLOTS) { Double.NaN }
	private val lastRBest = DoubleArray(NUM_SLOTS) { Double.NaN }
	private val s2RetryAfterS = DoubleArray(NUM_SLOTS)

	// HMD 0.30 Hz HPF state (consumes 3.0 Hz Crit4 SVF4 + p_neck + 40 ms omega EMA from FrontEndSignalBus)
	private var hmdSvfInit: Boolean = false
	private var hmdWarmupS: Double = SVF_WARMUP_S
	private val ahHp1 = DoubleArray(3)
	private val aHmdBp = DoubleArray(3)
	private var wHmdEmaDegS: Double = 0.0
	private var fallbackBus: FrontEndSignalBus? = null

	// Per-slot SVF4 + HPF state (15 channels/slot):
	//  0..2: 3 compact linear R_z basis (b0 = gx*ax + gy*ay, b1 = -gx*ay + gy*ax, b2 = gz*az)
	//  3..5: 3 raw sensor a_sens
	//  6..8: 3 aligned world u_0 = R_full * (lx, ly, 0)
	//  9..11: 3 aligned world u_90 = R_full * (-ly, lx, 0)
	//  12..14: 3 aligned world u_z = R_full * (0, 0, lz)
	// Exact linearity: a_world_bp(I) = u_0 + u_z, Rz(90) = u_90 + u_z, Rz(180) = -u_0 + u_z, Rz(270) = -u_90 + u_z.
	private val slotChStride = SLOT_CH_STRIDE
	private val slotTotalCh = NUM_SLOTS * slotChStride
	private val slotSvfInit = BooleanArray(NUM_SLOTS)
	private val slotWorldSvfInit = BooleanArray(NUM_SLOTS)
	private val slotWarmupS = DoubleArray(NUM_SLOTS) { SVF_WARMUP_S }
	private val slotWorldWarmupS = DoubleArray(NUM_SLOTS) { SVF_WARMUP_S }
	private val sXPrev = DoubleArray(slotTotalCh)
	private val sY1 = DoubleArray(slotTotalCh)
	private val sY2 = DoubleArray(slotTotalCh)
	private val sY3 = DoubleArray(slotTotalCh)
	private val sY4 = DoubleArray(slotTotalCh)
	private val sHp1 = DoubleArray(slotTotalCh)
	private val sBpOut = DoubleArray(slotTotalCh)

	// Per-slot Stage-1 sufficient statistics (all-orientation 4-op R_z 3-basis)
	private val nExc = IntArray(NUM_SLOTS)
	private val sH = DoubleArray(NUM_SLOTS)
	private val sumGxy = DoubleArray(NUM_SLOTS)
	private val rzAllC = DoubleArray(NUM_SLOTS * 3)
	private val rzAllG = DoubleArray(NUM_SLOTS * 6) // (0,0),(0,1),(0,2),(1,1),(1,2),(2,2)
	private val nBouts = IntArray(NUM_SLOTS)
	private val curBoutFrames = IntArray(NUM_SLOTS)
	private val lastBoutEndS = DoubleArray(NUM_SLOTS) { -1e9 }

	// Per-slot Tier-A g_xy >= 0.70 observable 4-op R_z 3-basis stats
	private val rzNExc = IntArray(NUM_SLOTS)
	private val rzSH = DoubleArray(NUM_SLOTS)
	private val rzHiC = DoubleArray(NUM_SLOTS * 3)
	private val rzHiG = DoubleArray(NUM_SLOTS * 6) // (0,0),(0,1),(0,2),(1,1),(1,2),(2,2)
	private val rzNBouts = IntArray(NUM_SLOTS)
	private val rzCurBout = IntArray(NUM_SLOTS)
	private val rzLastBoutEndS = DoubleArray(NUM_SLOTS) { -1e9 }

	// Per-slot Stage-1 3D peer anti-correlation accumulators (NUM_SLOTS * MAX_NEIGHBORS pairs, 4 R_z ops)
	private val peerPairTotal = NUM_SLOTS * MAX_NEIGHBORS
	private val p1Count = IntArray(peerPairTotal)
	private val p1NormP = DoubleArray(peerPairTotal)
	private val p1Dot = DoubleArray(peerPairTotal * 4)
	private val p1NormJ = DoubleArray(peerPairTotal * 4)
	private val p1Diff = DoubleArray(peerPairTotal * 4)

	// Per-slot magnitude correlation stats (blocks dead/uncorrelated accel streams)
	private val magN = IntArray(NUM_SLOTS)
	private val magSumH = DoubleArray(NUM_SLOTS)
	private val magSumS = DoubleArray(NUM_SLOTS)
	private val magSumHH = DoubleArray(NUM_SLOTS)
	private val magSumSS = DoubleArray(NUM_SLOTS)
	private val magSumHS = DoubleArray(NUM_SLOTS)

	// Stage-2 active slot 3D verification state (single slot peeled at a time)
	private var activeStage2Slot: Int = -1
	private var s2SvfInit: Boolean = false
	private var s2WarmupS: Double = SVF_WARMUP_S
	private val s2XPrev = DoubleArray(3)
	private val s2Y1 = DoubleArray(3)
	private val s2Y2 = DoubleArray(3)
	private val s2Y3 = DoubleArray(3)
	private val s2Y4 = DoubleArray(3)
	private val s2Hp1 = DoubleArray(3)
	private val s2CandBp = DoubleArray(3)
	private val s2Count = IntArray(STAGE2_PEERS)
	private val s2Dot0 = DoubleArray(STAGE2_PEERS)
	private val s2NormJ0 = DoubleArray(STAGE2_PEERS)
	private val s2NormP = DoubleArray(STAGE2_PEERS)
	private val s2Diff0 = DoubleArray(STAGE2_PEERS)
	private val s2DotC = DoubleArray(STAGE2_PEERS)
	private val s2NormJC = DoubleArray(STAGE2_PEERS)
	private val s2DiffC = DoubleArray(STAGE2_PEERS)

	// Pre-allocated scratch arrays for live skeleton packing & Stage-1 peeling (0 B/tick)
	private val livePHmd3 = DoubleArray(3)
	private val liveQHmd4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private val liveQRaw36 = DoubleArray(NUM_SLOTS * 4)
	private val liveASens27 = DoubleArray(NUM_SLOTS * 3)
	private val liveQWorldFix36 = DoubleArray(NUM_SLOTS * 4)
	private val liveTrackers = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val scratchIn15 = DoubleArray(slotChStride)
	private val scratchRot3 = DoubleArray(3)
	private val scratchCand3 = DoubleArray(3)
	private val scratchR4 = DoubleArray(RZ_OP_COUNT)
	private val scratchPeerR4 = DoubleArray(RZ_OP_COUNT)
	private val scratchPeerVotes = IntArray(RZ_OP_COUNT)
	private val scratchPeerSumR0 = DoubleArray(RZ_OP_COUNT)
	private val scratchPeerSumRBest = DoubleArray(RZ_OP_COUNT)
	private val peelSlots = IntArray(NUM_SLOTS)
	private val peelCands = IntArray(NUM_SLOTS)
	private val peelR0 = DoubleArray(NUM_SLOTS)
	private val peelRBest = DoubleArray(NUM_SLOTS)

	// -------------------------------------------------------------------------
	// Public Queries & Configuration
	// -------------------------------------------------------------------------

	fun setHeadNeckOffsets(headShift: Double, neckLength: Double) {
		if (headShift.isFinite() && headShift >= 0.0) headShiftM = headShift
		if (neckLength.isFinite() && neckLength >= 0.0) neckLengthM = neckLength
		fallbackBus?.setHeadNeckOffsets(headShiftM, neckLengthM)
	}

	fun getResolvedOp(slot: Int): Int = if (slot in 0 until NUM_SLOTS) resolvedOp[slot] else 0

	fun isSlotTrusted(slot: Int): Boolean = if (slot in 0 until NUM_SLOTS) slotTrusted[slot] else true

	fun getStage(slot: Int): Int = if (slot in 0 until NUM_SLOTS) slotStage[slot] else STAGE_MONITORING

	fun getCandidateOp(slot: Int): Int = if (slot in 0 until NUM_SLOTS) candidateOp[slot] else 0

	internal fun getHmdWarmupSForTest(): Double = hmdWarmupS

	internal fun isHmdSvfInitForTest(): Boolean = hmdSvfInit

	internal fun getStage1ExcCountForTest(slot: Int): Int = if (slot in 0 until NUM_SLOTS) nExc[slot] else 0

	// -------------------------------------------------------------------------
	// Ingest Pipeline (Skeleton -> Direct 3-Step SVF4)
	// -------------------------------------------------------------------------

	/** Alias of [updateFromSkeleton] for callers using the ingest naming convention. */
	@JvmOverloads
	fun ingestFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		sharedBus: FrontEndSignalBus? = null,
	): Int = updateFromSkeleton(skeleton, nowNs, sharedBus)

	/**
	 * Live 200+ Hz entry point (internally decimated to 50 Hz, strictly `0 B/tick`).
	 * Reads ONLY raw sensor rotation and raw sensor-local acceleration (`getRawSensorAcceleration()`)
	 * so committed polarity fixes never cause self-feedback.
	 *
	 * @return 9-bit mask of slots whose `(accelPolarityOp, accelPolarityTrusted)` transitioned on this tick.
	 */
	@JvmOverloads
	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		sharedBus: FrontEndSignalBus? = null,
	): Int {
		if (!enabled || skeleton.getPauseTracking()) return 0
		if (lastStepNs != 0L && (nowNs - lastStepNs) in 0L until MIN_DT_NS) return 0

		val hpm = skeleton.humanPoseManager
		setHeadNeckOffsets(
			headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
		)

		val hipLive = livePhysicalImu(skeleton.hipTracker)
		val waistLive = livePhysicalImu(skeleton.waistTracker)
		val chestLive = livePhysicalImu(skeleton.chestTracker)
		val upperChestLive = livePhysicalImu(skeleton.upperChestTracker)
		liveTrackers[0] = hipLive ?: waistLive
		liveTrackers[1] = if (hipLive != null) waistLive else null
		liveTrackers[2] = chestLive ?: upperChestLive
		liveTrackers[3] = livePhysicalImu(skeleton.leftUpperLegTracker)
		liveTrackers[4] = livePhysicalImu(skeleton.rightUpperLegTracker)
		liveTrackers[5] = livePhysicalImu(skeleton.leftLowerLegTracker)
		liveTrackers[6] = livePhysicalImu(skeleton.rightLowerLegTracker)
		liveTrackers[7] = livePhysicalImu(skeleton.leftUpperArmTracker)
		liveTrackers[8] = livePhysicalImu(skeleton.rightUpperArmTracker)

		var syncChangedMask = 0
		var connMask = 0
		var freshMask = 0
		var worldFixMask = 0

		for (j in 0 until NUM_SLOTS) {
			val tr = liveTrackers[j]
			if (tr !== boundTracker[j]) {
				syncChangedMask = syncChangedMask or onSlotTrackerBound(j, tr)
			} else if (tr != null) {
				val hwGen = tr.accelPolarityHwGen
				val udp = tr.device as? UDPDevice
				val proto = udp?.protocolVersion ?: -1
				val protoChanged = boundProtoVer[j] > 0 && proto > 0 && boundProtoVer[j] != proto
				val hwGenChanged = boundHwGen[j] != hwGen
				if (protoChanged || hwGenChanged) {
					if (protoChanged && !hwGenChanged) {
						tr.resetAccelPolarity()
					}
					boundProtoVer[j] = if (proto > 0) proto else -1
					boundHwGen[j] = tr.accelPolarityHwGen
					resetSingleSlot(j)
					syncChangedMask = syncChangedMask or (1 shl j)
				} else if (boundProtoVer[j] <= 0 && proto > 0) {
					boundProtoVer[j] = proto
				}
			}
			if (tr == null) continue
			connMask = connMask or (1 shl j)
			val ldt = tr.lastDataTickNs
			val ageMs = if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
			if (ageMs > IkDefaults.hardPacketAgeMs(tr)) continue
			val qRaw = tr.getRawRotation()
			val aSens = tr.getRawSensorAcceleration()
			if (!IkMath.isFiniteNonZeroQuat(qRaw) || !IkMath.isFiniteVec3(aSens)) continue
			val qOff = j * 4
			liveQRaw36[qOff + 0] = qRaw.x.toDouble()
			liveQRaw36[qOff + 1] = qRaw.y.toDouble()
			liveQRaw36[qOff + 2] = qRaw.z.toDouble()
			liveQRaw36[qOff + 3] = qRaw.w.toDouble()
			val aOff = j * 3
			liveASens27[aOff + 0] = aSens.x.toDouble()
			liveASens27[aOff + 1] = aSens.y.toDouble()
			liveASens27[aOff + 2] = aSens.z.toDouble()
			freshMask = freshMask or (1 shl j)

			if (tr.allowReset && !tr.needReset) {
				val qWf = tr.resetsHandler.getWorldHeadingFix()
				if (IkMath.isFiniteNonZeroQuat(qWf)) {
					liveQWorldFix36[qOff + 0] = qWf.x.toDouble()
					liveQWorldFix36[qOff + 1] = qWf.y.toDouble()
					liveQWorldFix36[qOff + 2] = qWf.z.toDouble()
					liveQWorldFix36[qOff + 3] = qWf.w.toDouble()
					worldFixMask = worldFixMask or (1 shl j)
				}
			}
		}

		var hmdFresh = false
		val useSharedHmd = sharedBus != null && sharedBus.stepSeq > 0L
		if (useSharedHmd) {
			hmdFresh = sharedBus.hmdFresh
		} else {
			val head = skeleton.headTracker
			if (head != null && head.status.sendData && head.hasPosition && head.hasRotation) {
				val hLdt = head.lastDataTickNs
				val hAgeMs = if (hLdt > 0L) max(0.0, (nowNs - hLdt) * 1e-6) else 0.0
				if (hAgeMs <= IkDefaults.hardPacketAgeMs(head)) {
					val ph = head.position
					val qh = head.getRotation()
					if (IkMath.isFiniteVec3(ph) && IkMath.isFiniteNonZeroQuat(qh)) {
						livePHmd3[0] = ph.x.toDouble()
						livePHmd3[1] = ph.y.toDouble()
						livePHmd3[2] = ph.z.toDouble()
						liveQHmd4[0] = qh.x.toDouble()
						liveQHmd4[1] = qh.y.toDouble()
						liveQHmd4[2] = qh.z.toDouble()
						liveQHmd4[3] = qh.w.toDouble()
						hmdFresh = true
					}
				}
			}
		}

		val stepChanged = ingestDirect(
			nowNs = nowNs,
			pHmd3 = livePHmd3,
			qHmd4 = liveQHmd4,
			hmdFresh = hmdFresh,
			qRaw36 = liveQRaw36,
			aSens27 = liveASens27,
			freshMask = freshMask,
			connMask = connMask,
			qWorldFix36 = liveQWorldFix36,
			worldFixMask = worldFixMask,
			sharedBus = if (useSharedHmd) sharedBus else null,
		)

		val totalChanged = syncChangedMask or stepChanged
		if (totalChanged != 0) {
			for (j in 0 until NUM_SLOTS) {
				if ((totalChanged and (1 shl j)) == 0) continue
				val tr = liveTrackers[j] ?: continue
				val op = resolvedOp[j]
				val trusted = slotTrusted[j]
				if (tr.accelPolarityOp != op) tr.accelPolarityOp = op
				if (tr.accelPolarityTrusted != trusted) tr.accelPolarityTrusted = trusted
				if ((stepChanged and (1 shl j)) != 0) {
					val st = slotStage[j]
					if ((st == STAGE_CONFIRMED || st == STAGE_MONITORING) && tr.accelPolarityConfirmedQuarantine) {
						tr.accelPolarityConfirmedQuarantine = false
					}
				}
			}
		}
		return totalChanged
	}

	@JvmOverloads
	fun ingestDirect(
		nowNs: Long,
		pHmd3: DoubleArray,
		qHmd4: DoubleArray,
		hmdFresh: Boolean,
		qRaw36: DoubleArray,
		aSens27: DoubleArray,
		freshMask: Int,
		connMask: Int,
		qWorldFix36: DoubleArray? = null,
		worldFixMask: Int = connMask,
		sharedBus: FrontEndSignalBus? = null,
	): Int {
		if (!enabled) return 0
		val dt: Double
		if (lastStepNs == 0L) {
			lastStepNs = nowNs
			dt = 0.02
		} else {
			val dNs = nowNs - lastStepNs
			if (dNs in 0L until MIN_DT_NS) return 0
			lastStepNs = nowNs
			dt = dNs * 1e-9
		}
		if (!dt.isFinite() || dt <= 0.0 || dt > MAX_DT_S) {
			clearSvfContinuity()
			lastStepNs = nowNs
			return 0
		}
		simTimeS += dt

		val a = WC * dt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0
		val eh = exp(-HP_WC * dt)
		val oneMinusEh = 1.0 - eh

		// Step 1: HMD cervical neck pivot SVF4 (via shared 200 Hz FrontEndSignalBus) + 0.30 Hz HPF
		val hmdUsable = stepHmdNeckSvf4(pHmd3, qHmd4, hmdFresh, dt, eh, oneMinusEh, sharedBus)
		val ayHmd = aHmdBp[1]
		val mHmd = sqrt(aHmdBp[0] * aHmdBp[0] + ayHmd * ayHmd + aHmdBp[2] * aHmdBp[2])
		val hmdCalm = hmdUsable && wHmdEmaDegS <= MAX_W_HMD_DEG_S
		val hmdExcitedY = hmdCalm && abs(ayHmd) > EXC_AY_HMD_MIN

		// Step 2: Per-slot SVF4 & Stage-1 basis accumulation
		val warmedMasks = stepBodySlotsStage1Svf4(
			dt = dt,
			a = a,
			e = e,
			a2 = a2,
			a3 = a3,
			eh = eh,
			oneMinusEh = oneMinusEh,
			qRaw36 = qRaw36,
			aSens27 = aSens27,
			freshMask = freshMask,
			connMask = connMask,
			qWorldFix36 = qWorldFix36,
			worldFixMask = worldFixMask,
			hmdCalm = hmdCalm,
			hmdExcitedY = hmdExcitedY,
			mHmd = mHmd,
			ayHmd = ayHmd,
		)
		val slotWarmedMask = warmedMasks.toInt()
		val slotWorldWarmedMask = (warmedMasks ushr 32).toInt()

		// Step 3: Stage-1 3D peers, Stage-2 peer verification & 1 Hz decision gates
		return stepStage2AndEvaluateGates(
			dt = dt,
			a = a,
			e = e,
			a2 = a2,
			a3 = a3,
			eh = eh,
			oneMinusEh = oneMinusEh,
			qRaw36 = qRaw36,
			aSens27 = aSens27,
			qWorldFix36 = qWorldFix36,
			worldFixMask = worldFixMask,
			slotWarmedMask = slotWarmedMask,
			slotWorldWarmedMask = slotWorldWarmedMask,
			hmdCalm = hmdCalm,
			mHmd = mHmd,
			ayHmd = ayHmd,
		)
	}

	private fun stepHmdNeckSvf4(
		pHmd3: DoubleArray,
		qHmd4: DoubleArray,
		hmdFresh: Boolean,
		dt: Double,
		eh: Double,
		oneMinusEh: Double,
		sharedBus: FrontEndSignalBus?,
	): Boolean {
		val bus: FrontEndSignalBus
		val hmdUsable: Boolean
		if (sharedBus != null && sharedBus.stepSeq > 0L) {
			bus = sharedBus
			hmdUsable = bus.hmdSvfUsable && bus.hmdFresh
		} else {
			bus = fallbackBus ?: FrontEndSignalBus().also { fallbackBus = it }
			bus.setHeadNeckOffsets(headShiftM, neckLengthM)
			val hasQ = qHmd4.size >= 4
			hmdUsable = bus.stepHmdOnly(
				dt = dt,
				pHmd3 = pHmd3,
				hasQHmdIn = hasQ,
				qhX = if (hasQ) qHmd4[0] else 0.0,
				qhY = if (hasQ) qHmd4[1] else 0.0,
				qhZ = if (hasQ) qHmd4[2] else 0.0,
				qhW = if (hasQ) qHmd4[3] else 1.0,
				hmdFreshIn = hmdFresh,
			)
		}
		if (hmdUsable && (bus.ahF[0] + bus.ahF[1] + bus.ahF[2]).isFinite()) {
			val wEma = bus.wHmdEmaDegS
			wHmdEmaDegS = if (wEma.isFinite()) wEma else 0.0
			if (!hmdSvfInit) {
				ahHp1.fill(0.0)
				aHmdBp.fill(0.0)
				hmdSvfInit = true
				hmdWarmupS = SVF_WARMUP_S
				return false
			}
			for (i in 0 until 3) {
				val ahRaw = bus.ahF[i]
				val hpRaw = eh * ahHp1[i] + oneMinusEh * ahRaw
				val hp = if (abs(hpRaw) < 1e-20) 0.0 else hpRaw
				ahHp1[i] = hp
				aHmdBp[i] = ahRaw - hp
			}
			hmdWarmupS = max(0.0, hmdWarmupS - dt)
			return hmdWarmupS <= 0.0
		}
		hmdSvfInit = false
		hmdWarmupS = SVF_WARMUP_S
		ahHp1.fill(0.0)
		aHmdBp.fill(0.0)
		wHmdEmaDegS = 0.0
		return false
	}

	private fun stepBodySlotsStage1Svf4(
		dt: Double,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		eh: Double,
		oneMinusEh: Double,
		qRaw36: DoubleArray,
		aSens27: DoubleArray,
		freshMask: Int,
		connMask: Int,
		qWorldFix36: DoubleArray?,
		worldFixMask: Int,
		hmdCalm: Boolean,
		hmdExcitedY: Boolean,
		mHmd: Double,
		ayHmd: Double,
	): Long {
		val stage2Active = activeStage2Slot >= 0
		var slotWarmedMask = 0
		var slotWorldWarmedMask = 0
		for (j in 0 until NUM_SLOTS) {
			val bit = 1 shl j
			val ok = (connMask and bit) != 0 &&
				(freshMask and bit) != 0 &&
				IkMath.isFiniteNonZeroQuat4(qRaw36, j * 4) &&
				IkMath.isFiniteVec3Arr(aSens27, j * 3)
			if (!ok) {
				slotSvfInit[j] = false
				slotWorldSvfInit[j] = false
				slotWarmupS[j] = SVF_WARMUP_S
				slotWorldWarmupS[j] = SVF_WARMUP_S
				continue
			}
			val aOff = j * 3
			val ax = aSens27[aOff + 0]
			val ay = aSens27[aOff + 1]
			val az = aSens27[aOff + 2]
			val aSq = ax * ax + ay * ay + az * az
			if (aSq > MAX_A_SENS_MPS2 * MAX_A_SENS_MPS2) {
				slotSvfInit[j] = false
				slotWorldSvfInit[j] = false
				slotWarmupS[j] = SVF_WARMUP_S
				slotWorldWarmupS[j] = SVF_WARMUP_S
				continue
			}

			val qOff = j * 4
			var qx = qRaw36[qOff + 0]
			var qy = qRaw36[qOff + 1]
			var qz = qRaw36[qOff + 2]
			var qw = qRaw36[qOff + 3]
			val qInv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			qx *= qInv
			qy *= qInv
			qz *= qInv
			qw *= qInv

			// Row 1 of R(q_raw) = g_hat_sens = q_raw.inv().sandwich((0, 1, 0)) (100% yaw-invariant!)
			val gx = 2.0 * (qx * qy + qw * qz)
			val gy = 1.0 - 2.0 * (qx * qx + qz * qz)
			val gz = 2.0 * (qy * qz - qw * qx)

			// Compact 3-ch linear R_z basis (exact by SVF4 linearity) + 3-ch raw sensor accel.
			// When a calibration-seeded non-R_z O_24 op (4..23) is confirmed on slot j, rotate
			// (ax, ay, az) by resolvedOp[j] into the basis so lastR0[j] reflects the corrected stream.
			val ropBasis = resolvedOp[j]
			val bx: Double
			val by: Double
			val bz: Double
			if (ropBasis >= RZ_OP_COUNT && ropBasis < IkDefaults.O24_COUNT) {
				IkDefaults.applyO24Into(ropBasis, ax, ay, az, scratchCand3, 0)
				bx = scratchCand3[0]
				by = scratchCand3[1]
				bz = scratchCand3[2]
			} else {
				bx = ax
				by = ay
				bz = az
			}
			scratchIn15[0] = gx * bx + gy * by
			scratchIn15[1] = -gx * by + gy * bx
			scratchIn15[2] = gz * bz
			scratchIn15[3] = ax
			scratchIn15[4] = ay
			scratchIn15[5] = az

			// 9 linear world channels (u_0, u_90, u_z) whenever world-heading fix is active or Stage-2 runs
			val hasWorldFix = (worldFixMask and bit) != 0 && (qWorldFix36 == null || IkMath.isFiniteNonZeroQuat4(qWorldFix36, qOff))
			val wantWorld = hasWorldFix && (stage2Active || qWorldFix36 != null)
			if (wantWorld) {
				packSlotWorldLinear(j, qx, qy, qz, qw, ax, ay, az, qWorldFix36, qOff)
			}

			val chBase = j * slotChStride
			if (!slotSvfInit[j]) {
				seedSlotChannels(chBase, 0, 6)
				slotSvfInit[j] = true
				slotWarmupS[j] = SVF_WARMUP_S
				if (wantWorld) {
					seedSlotChannels(chBase, 6, slotChStride)
					slotWorldSvfInit[j] = true
					slotWorldWarmupS[j] = SVF_WARMUP_S
				} else {
					slotWorldSvfInit[j] = false
					slotWorldWarmupS[j] = SVF_WARMUP_S
				}
				continue
			}

			stepSlotChannels(chBase, 0, 6, a, e, a2, a3, eh, oneMinusEh)
			if (wantWorld) {
				if (!slotWorldSvfInit[j]) {
					seedSlotChannels(chBase, 6, slotChStride)
					slotWorldSvfInit[j] = true
					slotWorldWarmupS[j] = SVF_WARMUP_S
				} else {
					stepSlotChannels(chBase, 6, slotChStride, a, e, a2, a3, eh, oneMinusEh)
					if (slotWorldWarmupS[j] > 0.0) {
						slotWorldWarmupS[j] = max(0.0, slotWorldWarmupS[j] - dt)
					}
					if (slotWorldWarmupS[j] <= 0.0) {
						slotWorldWarmedMask = slotWorldWarmedMask or bit
					}
				}
			} else {
				slotWorldSvfInit[j] = false
				slotWorldWarmupS[j] = SVF_WARMUP_S
			}

			if (slotWarmupS[j] > 0.0) {
				slotWarmupS[j] = max(0.0, slotWarmupS[j] - dt)
				continue
			}
			slotWarmedMask = slotWarmedMask or bit

			// Accumulate Stage-1 basis stats for slots in STAGE_MONITORING (and healthy peers for r0 tracking)
			if (hmdCalm && (slotStage[j] == STAGE_MONITORING || slotStage[j] == STAGE_CONFIRMED)) {
				val sx = sBpOut[chBase + 3]
				val sy = sBpOut[chBase + 4]
				val sz = sBpOut[chBase + 5]
				val mSens = sqrt(sx * sx + sy * sy + sz * sz)
				if (mHmd > MAG_GATE_MPS2 || mSens > MAG_GATE_MPS2) {
					magN[j]++
					magSumH[j] += mHmd
					magSumS[j] += mSens
					magSumHH[j] += mHmd * mHmd
					magSumSS[j] += mSens * mSens
					magSumHS[j] += mHmd * mSens
				}
				if (hmdExcitedY) {
					val gxy = hypot(gx, gy)
					val b0 = sBpOut[chBase + 0]
					val b1 = sBpOut[chBase + 1]
					val b2 = sBpOut[chBase + 2]
					sumGxy[j] += gxy
					accumulateRzStats(j, sH, rzAllC, rzAllG, nExc, nBouts, curBoutFrames, lastBoutEndS, ayHmd, b0, b1, b2)
					if (gxy >= GXY_TIER_A_MIN) {
						accumulateRzStats(j, rzSH, rzHiC, rzHiG, rzNExc, rzNBouts, rzCurBout, rzLastBoutEndS, ayHmd, b0, b1, b2)
					}
				}
			}
		}
		return (slotWarmedMask.toLong() and 0xFFFFFFFFL) or (slotWorldWarmedMask.toLong() shl 32)
	}

	private fun stepStage2AndEvaluateGates(
		dt: Double,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		eh: Double,
		oneMinusEh: Double,
		qRaw36: DoubleArray,
		aSens27: DoubleArray,
		qWorldFix36: DoubleArray?,
		worldFixMask: Int,
		slotWarmedMask: Int,
		slotWorldWarmedMask: Int,
		hmdCalm: Boolean,
		mHmd: Double,
		ayHmd: Double,
	): Int {
		// Accumulate strictly-gated Stage-1 3D peer anti-correlation stats when world fixes are present
		if (hmdCalm && qWorldFix36 != null && slotWorldWarmedMask != 0) {
			accumulateStage1Peer3d(slotWorldWarmedMask)
		}

		// Step active Stage-2 3D peer-edge verification (if a slot is currently quarantined)
		val activeWorldMask = slotWarmedMask and slotWorldWarmedMask and worldFixMask
		if (activeStage2Slot >= 0) {
			stepStage2(
				slot = activeStage2Slot,
				dt = dt,
				a = a,
				e = e,
				a2 = a2,
				a3 = a3,
				eh = eh,
				oneMinusEh = oneMinusEh,
				qRaw36 = qRaw36,
				aSens27 = aSens27,
				qWorldFix36 = qWorldFix36,
				worldFixMask = worldFixMask,
				slotWarmedMask = slotWarmedMask and slotWorldWarmedMask,
				hmdCalm = hmdCalm,
				mHmd = mHmd,
				ayHmd = ayHmd,
			)
		}

		// Evaluate Stage-1 & Stage-2 decision gates at 1.0 Hz
		if ((simTimeS - lastEvalS) >= EVAL_INTERVAL_S) {
			lastEvalS = simTimeS
			return evaluateDecisionGates(activeWorldMask)
		}
		return 0
	}

	private fun packSlotWorldLinear(
		j: Int,
		qx: Double,
		qy: Double,
		qz: Double,
		qw: Double,
		ax: Double,
		ay: Double,
		az: Double,
		qWorldFix36: DoubleArray?,
		qOff: Int,
	) {
		val peerOp = resolvedOp[j]
		val lx: Double
		val ly: Double
		val lz: Double
		if (peerOp == 0) {
			lx = ax
			ly = ay
			lz = az
		} else {
			IkDefaults.applyO24Into(peerOp, ax, ay, az, scratchCand3, 0)
			lx = scratchCand3[0]
			ly = scratchCand3[1]
			lz = scratchCand3[2]
		}
		val applyWf = qWorldFix36 != null && IkMath.isFiniteNonZeroQuat4(qWorldFix36, qOff)
		// u_0 = R_full * (lx, ly, 0)
		IkMath.rotateVecByQuatInto(qx, qy, qz, qw, lx, ly, 0.0, scratchRot3)
		if (applyWf) {
			IkMath.rotateVecByQuatNormInto(
				qWorldFix36!![qOff + 0],
				qWorldFix36[qOff + 1],
				qWorldFix36[qOff + 2],
				qWorldFix36[qOff + 3],
				scratchRot3[0],
				scratchRot3[1],
				scratchRot3[2],
				scratchRot3,
			)
		}
		scratchIn15[6] = scratchRot3[0]
		scratchIn15[7] = scratchRot3[1]
		scratchIn15[8] = scratchRot3[2]

		// u_90 = R_full * (-ly, lx, 0)
		IkMath.rotateVecByQuatInto(qx, qy, qz, qw, -ly, lx, 0.0, scratchRot3)
		if (applyWf) {
			IkMath.rotateVecByQuatNormInto(
				qWorldFix36!![qOff + 0],
				qWorldFix36[qOff + 1],
				qWorldFix36[qOff + 2],
				qWorldFix36[qOff + 3],
				scratchRot3[0],
				scratchRot3[1],
				scratchRot3[2],
				scratchRot3,
			)
		}
		scratchIn15[9] = scratchRot3[0]
		scratchIn15[10] = scratchRot3[1]
		scratchIn15[11] = scratchRot3[2]

		// u_z = R_full * (0, 0, lz)
		IkMath.rotateVecByQuatInto(qx, qy, qz, qw, 0.0, 0.0, lz, scratchRot3)
		if (applyWf) {
			IkMath.rotateVecByQuatNormInto(
				qWorldFix36!![qOff + 0],
				qWorldFix36[qOff + 1],
				qWorldFix36[qOff + 2],
				qWorldFix36[qOff + 3],
				scratchRot3[0],
				scratchRot3[1],
				scratchRot3[2],
				scratchRot3,
			)
		}
		scratchIn15[12] = scratchRot3[0]
		scratchIn15[13] = scratchRot3[1]
		scratchIn15[14] = scratchRot3[2]
	}

	private fun seedSlotChannels(chBase: Int, cStart: Int, cEnd: Int) {
		for (c in cStart until cEnd) {
			val v = scratchIn15[c]
			val idx = chBase + c
			sXPrev[idx] = v
			sY1[idx] = v
			sY2[idx] = v
			sY3[idx] = v
			sY4[idx] = v
			sHp1[idx] = v
			sBpOut[idx] = 0.0
		}
	}

	private fun stepSlotChannels(
		chBase: Int,
		cStart: Int,
		cEnd: Int,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		eh: Double,
		oneMinusEh: Double,
	) {
		for (c in cStart until cEnd) {
			val idx = chBase + c
			val xn = scratchIn15[c]
			val u = 0.5 * (sXPrev[idx] + xn)
			sXPrev[idx] = xn
			val e1 = sY1[idx] - u
			val e2 = sY2[idx] - u
			val e3 = sY3[idx] - u
			val e4 = sY4[idx] - u
			val ny1Raw = u + e * e1
			val ny2Raw = u + e * (e2 + a * e1)
			val ny3Raw = u + e * (e3 + a * e2 + a2 * e1)
			val ny4Raw = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
			val ny1 = if (abs(ny1Raw) < 1e-20) 0.0 else ny1Raw
			val ny2 = if (abs(ny2Raw) < 1e-20) 0.0 else ny2Raw
			val ny3 = if (abs(ny3Raw) < 1e-20) 0.0 else ny3Raw
			val ny4 = if (abs(ny4Raw) < 1e-20) 0.0 else ny4Raw
			sY1[idx] = ny1
			sY2[idx] = ny2
			sY3[idx] = ny3
			sY4[idx] = ny4
			val hpRaw = eh * sHp1[idx] + oneMinusEh * ny4
			val hp = if (abs(hpRaw) < 1e-20) 0.0 else hpRaw
			sHp1[idx] = hp
			sBpOut[idx] = ny4 - hp
		}
	}

	// -------------------------------------------------------------------------
	// Stage 1: 4-op R_z Basis Accumulation & Candidate Scoring
	// -------------------------------------------------------------------------

	private fun accumulateRzStats(
		j: Int,
		sHArr: DoubleArray,
		cArr: DoubleArray,
		gArr: DoubleArray,
		nExcArr: IntArray,
		nBoutsArr: IntArray,
		curBoutArr: IntArray,
		lastBoutArr: DoubleArray,
		ayHmd: Double,
		b0: Double,
		b1: Double,
		b2: Double,
	) {
		nExcArr[j]++
		sHArr[j] += ayHmd * ayHmd
		val cOff = j * 3
		cArr[cOff + 0] += ayHmd * b0
		cArr[cOff + 1] += ayHmd * b1
		cArr[cOff + 2] += ayHmd * b2
		val gOff = j * 6
		gArr[gOff + 0] += b0 * b0
		gArr[gOff + 1] += b0 * b1
		gArr[gOff + 2] += b0 * b2
		gArr[gOff + 3] += b1 * b1
		gArr[gOff + 4] += b1 * b2
		gArr[gOff + 5] += b2 * b2
		if (nBoutsArr[j] == 0 || (simTimeS - lastBoutArr[j]) >= BOUT_SEP_S) {
			curBoutArr[j]++
			if (curBoutArr[j] >= MIN_BOUT_FRAMES) {
				nBoutsArr[j]++
				lastBoutArr[j] = simTimeS
				curBoutArr[j] = 0
			}
		}
	}

	private fun accumulateStage1Peer3d(slotWorldWarmedMask: Int) {
		val minExc2 = PEER3D_MIN_EXC * PEER3D_MIN_EXC
		for (j in 0 until NUM_SLOTS) {
			if (slotStage[j] != STAGE_MONITORING && slotStage[j] != STAGE_CONFIRMED) continue
			val jBit = 1 shl j
			if ((slotWorldWarmedMask and jBit) == 0) continue
			val jBase = j * slotChStride + 6
			val u0x = sBpOut[jBase + 0]
			val u0y = sBpOut[jBase + 1]
			val u0z = sBpOut[jBase + 2]
			val u90x = sBpOut[jBase + 3]
			val u90y = sBpOut[jBase + 4]
			val u90z = sBpOut[jBase + 5]
			val uzx = sBpOut[jBase + 6]
			val uzy = sBpOut[jBase + 7]
			val uzz = sBpOut[jBase + 8]

			val a0x = u0x + uzx
			val a0y = u0y + uzy
			val a0z = u0z + uzz
			val n0Sq = a0x * a0x + a0y * a0y + a0z * a0z
			if (n0Sq < minExc2) continue
			val n0 = sqrt(n0Sq)

			val a1x = u90x + uzx
			val a1y = u90y + uzy
			val a1z = u90z + uzz
			val n1Sq = a1x * a1x + a1y * a1y + a1z * a1z

			val a2x = -u0x + uzx
			val a2y = -u0y + uzy
			val a2z = -u0z + uzz
			val n2Sq = a2x * a2x + a2y * a2y + a2z * a2z

			val a3x = -u90x + uzx
			val a3y = -u90y + uzy
			val a3z = -u90z + uzz
			val n3Sq = a3x * a3x + a3y * a3y + a3z * a3z

			val neighbors = PEER_NEIGHBORS[j]
			for (pi in 0 until MAX_NEIGHBORS) {
				val pSlot = neighbors[pi]
				if (pSlot < 0) continue
				if ((slotWorldWarmedMask and (1 shl pSlot)) == 0) continue
				if (!slotTrusted[pSlot]) continue
				val pBase = pSlot * slotChStride + 6
				val px = sBpOut[pBase + 0] + sBpOut[pBase + 6]
				val py = sBpOut[pBase + 1] + sBpOut[pBase + 7]
				val pz = sBpOut[pBase + 2] + sBpOut[pBase + 8]
				val nPSq = px * px + py * py + pz * pz
				if (nPSq < minExc2) continue
				val nP = sqrt(nPSq)
				val ratio = n0 / nP
				if (ratio < PEER3D_RATIO_MIN || ratio > PEER3D_RATIO_MAX) continue

				val idx = j * MAX_NEIGHBORS + pi
				val o4 = idx * 4
				p1Count[idx]++
				p1NormP[idx] += nPSq

				p1Dot[o4 + 0] += a0x * px + a0y * py + a0z * pz
				p1NormJ[o4 + 0] += n0Sq
				val d0x = a0x - px
				val d0y = a0y - py
				val d0z = a0z - pz
				p1Diff[o4 + 0] += d0x * d0x + d0y * d0y + d0z * d0z

				p1Dot[o4 + 1] += a1x * px + a1y * py + a1z * pz
				p1NormJ[o4 + 1] += n1Sq
				val d1x = a1x - px
				val d1y = a1y - py
				val d1z = a1z - pz
				p1Diff[o4 + 1] += d1x * d1x + d1y * d1y + d1z * d1z

				p1Dot[o4 + 2] += a2x * px + a2y * py + a2z * pz
				p1NormJ[o4 + 2] += n2Sq
				val d2x = a2x - px
				val d2y = a2y - py
				val d2z = a2z - pz
				p1Diff[o4 + 2] += d2x * d2x + d2y * d2y + d2z * d2z

				p1Dot[o4 + 3] += a3x * px + a3y * py + a3z * pz
				p1NormJ[o4 + 3] += n3Sq
				val d3x = a3x - px
				val d3y = a3y - py
				val d3z = a3z - pz
				p1Diff[o4 + 3] += d3x * d3x + d3y * d3y + d3z * d3z
			}
		}
	}

	private fun computeNormalizedCorr(num: Double, sh: Double, den: Double): Double {
		if (den <= 1e-12) return 0.0
		val r = num / sqrt(sh * den)
		return if (r.isFinite()) r.coerceIn(-1.0, 1.0) else 0.0
	}

	private fun evalRzOpCorr(
		slot: Int,
		k: Int,
		sHArr: DoubleArray,
		cArr: DoubleArray,
		gArr: DoubleArray,
	): Double {
		val sh = sHArr[slot]
		if (sh <= 1e-12) return 0.0
		val cOff = slot * 3
		val gOff = slot * 6
		// k=0: +b0 + b2, k=1: +b1 + b2, k=2: -b0 + b2, k=3: -b1 + b2
		val num: Double
		val den: Double
		when (k) {
			0 -> {
				num = cArr[cOff + 0] + cArr[cOff + 2]
				den = gArr[gOff + 0] + gArr[gOff + 5] + 2.0 * gArr[gOff + 2]
			}

			1 -> {
				num = cArr[cOff + 1] + cArr[cOff + 2]
				den = gArr[gOff + 3] + gArr[gOff + 5] + 2.0 * gArr[gOff + 4]
			}

			2 -> {
				num = -cArr[cOff + 0] + cArr[cOff + 2]
				den = gArr[gOff + 0] + gArr[gOff + 5] - 2.0 * gArr[gOff + 2]
			}

			else -> {
				num = -cArr[cOff + 1] + cArr[cOff + 2]
				den = gArr[gOff + 3] + gArr[gOff + 5] - 2.0 * gArr[gOff + 4]
			}
		}
		return computeNormalizedCorr(num, sh, den)
	}

	private fun computeCorrMag(slot: Int): Double {
		val n = magN[slot]
		if (n < 2) return 0.0
		val invN = 1.0 / n
		val meanH = magSumH[slot] * invN
		val meanS = magSumS[slot] * invN
		if (meanS < MAG_GATE_MPS2 || meanS < MIN_MAG_RATIO * meanH) return 0.0
		val varH = magSumHH[slot] - n * meanH * meanH
		val varS = magSumSS[slot] - n * meanS * meanS
		if (varH <= 1e-12 || varS <= 1e-12) return 0.0
		val cov = magSumHS[slot] - n * meanH * meanS
		val r = cov / sqrt(varH * varS)
		return if (r.isFinite()) r.coerceIn(-1.0, 1.0) else 0.0
	}

	private fun selectStage1RzCandidate(
		slot: Int,
		r0: Double,
		sHArr: DoubleArray,
		cArr: DoubleArray,
		gArr: DoubleArray,
	): Int {
		scratchR4[0] = r0
		var bestOp = 1
		var bestVal = -2.0
		for (k in 1 until RZ_OP_COUNT) {
			val rk = evalRzOpCorr(slot, k, sHArr, cArr, gArr)
			scratchR4[k] = rk
			if (rk > bestVal) {
				bestVal = rk
				bestOp = k
			}
		}
		var secondVal = -2.0
		for (k in 0 until RZ_OP_COUNT) {
			if (k != bestOp && scratchR4[k] > secondVal) {
				secondVal = scratchR4[k]
			}
		}
		if (bestOp == IkDefaults.O24_RZ_180) {
			if (r0 < RZ180_MAX_R0 &&
				bestVal >= RZ180_MIN_R &&
				(bestVal - r0) >= RZ180_MIN_GAIN &&
				(bestVal - secondVal) >= RZ180_MIN_MARGIN
			) {
				return bestOp
			}
		} else if (bestOp == IkDefaults.O24_RZ_90 || bestOp == IkDefaults.O24_RZ_270) {
			if (r0 < RZ90_MAX_R0 &&
				bestVal >= RZ90_MIN_R &&
				(bestVal - r0) >= RZ90_MIN_GAIN &&
				(bestVal - secondVal) >= RZ90_MIN_MARGIN
			) {
				return bestOp
			}
		}
		return 0
	}

	private fun selectStage1Peer3dCandidate(slot: Int): Int {
		scratchPeerVotes.fill(0)
		scratchPeerSumR0.fill(0.0)
		scratchPeerSumRBest.fill(0.0)
		val neighbors = PEER_NEIGHBORS[slot]
		for (pi in 0 until MAX_NEIGHBORS) {
			val pSlot = neighbors[pi]
			if (pSlot < 0 || !slotTrusted[pSlot]) continue
			if (nExc[pSlot] >= 50 && lastR0[pSlot].isFinite() && lastR0[pSlot] < HEALTHY_R0_SKIP) continue
			val idx = slot * MAX_NEIGHBORS + pi
			val cnt = p1Count[idx]
			if (cnt < PEER3D_MIN_FRAMES) continue
			val nP = p1NormP[idx]
			if (nP <= 1e-12) continue
			val o4 = idx * 4
			for (k in 0..3) {
				val denom = sqrt(max(1e-12, p1NormJ[o4 + k] * nP))
				val rk = p1Dot[o4 + k] / denom
				scratchPeerR4[k] = if (rk.isFinite()) rk.coerceIn(-1.0, 1.0) else 0.0
			}
			val r0 = scratchPeerR4[0]
			if (r0 >= PEER3D_MAX_R0) continue
			var bestOp = 1
			var bestVal = scratchPeerR4[1]
			for (k in 2..3) {
				if (scratchPeerR4[k] > bestVal) {
					bestVal = scratchPeerR4[k]
					bestOp = k
				}
			}
			var secondVal = -2.0
			for (k in 0..3) {
				if (k != bestOp && scratchPeerR4[k] > secondVal) {
					secondVal = scratchPeerR4[k]
				}
			}
			val rms0 = sqrt(p1Diff[o4 + 0] / cnt)
			val rmsB = sqrt(p1Diff[o4 + bestOp] / cnt)
			val rmsDrop = if (rms0 > 1e-6) 1.0 - rmsB / rms0 else 0.0
			if (bestVal >= PEER3D_MIN_R &&
				(bestVal - r0) >= PEER3D_MIN_GAIN &&
				(bestVal - secondVal) >= PEER3D_MIN_MARGIN &&
				rmsDrop >= PEER3D_MIN_RMS_DROP
			) {
				scratchPeerVotes[bestOp]++
				scratchPeerSumR0[bestOp] += r0
				scratchPeerSumRBest[bestOp] += bestVal
			}
		}
		var winOp = 0
		var winVotes = 1
		for (k in 1..3) {
			if (scratchPeerVotes[k] > winVotes) {
				winVotes = scratchPeerVotes[k]
				winOp = k
			}
		}
		if (winOp > 0) {
			scratchPeerSumR0[winOp] /= winVotes.toDouble()
			scratchPeerSumRBest[winOp] /= winVotes.toDouble()
		}
		return winOp
	}

	// -------------------------------------------------------------------------
	// Stage 2: 3D Peer Verification & 1 Hz Decision Gates
	// -------------------------------------------------------------------------

	private fun evaluateDecisionGates(activeWorldMask: Int): Int {
		var changedMask = 0

		// 1. Update r(0) estimates and evaluate Stage-1 triggers across monitoring slots
		var nPeel = 0
		for (j in 0 until NUM_SLOTS) {
			if (nExc[j] >= 50) {
				val rop = resolvedOp[j]
				lastR0[j] = evalRzOpCorr(j, if (rop in 0 until RZ_OP_COUNT) rop else 0, sH, rzAllC, rzAllG)
			}
			if (slotStage[j] != STAGE_MONITORING) continue

			var cand = 0
			var candR0 = 0.0
			var candRBest = 0.0

			// Path 1 & 2: Yaw-invariant HMD vertical acceleration 4-op R_z basis (requires correlated accel magnitude)
			val magOk = magN[j] >= MIN_MAG_FRAMES && computeCorrMag(j).let { it.isFinite() && it >= MIN_CORR_MAG }
			if (magOk) {
				// Path 1: g_xy >= 0.70 observable Tier-A R_z(k*90) basis (immune to g_z-dominated bends)
				if (rzNExc[j] >= MIN_EXC_FRAMES && rzNBouts[j] >= MIN_BOUTS) {
					val rRz0 = evalRzOpCorr(j, 0, rzSH, rzHiC, rzHiG)
					if (rRz0.isFinite() && rRz0 < HEALTHY_R0_SKIP) {
						val rzCand = selectStage1RzCandidate(j, rRz0, rzSH, rzHiC, rzHiG)
						if (rzCand > 0) {
							cand = rzCand
							candR0 = rRz0
							candRBest = scratchR4[rzCand]
						}
					}
				}
				// Path 2: All-orientation 4-op R_z fallback (when mean g_xy >= MIN_MEAN_GXY)
				if (cand == 0 &&
					nExc[j] >= MIN_EXC_FRAMES &&
					nBouts[j] >= MIN_BOUTS &&
					(sumGxy[j] / max(1, nExc[j])) >= MIN_MEAN_GXY
				) {
					val r0 = evalRzOpCorr(j, 0, sH, rzAllC, rzAllG)
					if (r0.isFinite() && r0 < HEALTHY_R0_SKIP) {
						val rzAllCand = selectStage1RzCandidate(j, r0, sH, rzAllC, rzAllG)
						if (rzAllCand > 0) {
							cand = rzAllCand
							candR0 = r0
							candRBest = scratchR4[rzAllCand]
						}
					}
				}
			}

			// Path 3: Strictly-gated Stage-1 3D peer anti-correlation fast path (>= 2 adjacent peers agree
			// on R_z(k*90) with huge margin & RMS drop; blocked whenever vertical r(0) >= 0.25 healthy shield holds).
			if (cand == 0) {
				val verticalHealthyShield = (nExc[j] >= 50 && lastR0[j].isFinite() && lastR0[j] >= HEALTHY_R0_SKIP) ||
					(rzNExc[j] >= 50 && evalRzOpCorr(j, 0, rzSH, rzHiC, rzHiG) >= HEALTHY_R0_SKIP)
				if (!verticalHealthyShield) {
					val peerCand = selectStage1Peer3dCandidate(j)
					if (peerCand > 0) {
						cand = peerCand
						candR0 = scratchPeerSumR0[peerCand]
						candRBest = scratchPeerSumRBest[peerCand]
					}
				}
			}

			if (cand > 0) {
				peelSlots[nPeel] = j
				peelCands[nPeel] = cand
				peelR0[nPeel] = candR0
				peelRBest[nPeel] = candRBest
				nPeel++
			}
		}

		// Iterative sparse peeling: sort ascending by r(0) (most negative first)
		if (nPeel > 1) {
			for (i in 1 until nPeel) {
				val sKey = peelSlots[i]
				val cKey = peelCands[i]
				val r0Key = peelR0[i]
				val rbKey = peelRBest[i]
				var p = i - 1
				while (p >= 0 && peelR0[p] > r0Key) {
					peelSlots[p + 1] = peelSlots[p]
					peelCands[p + 1] = peelCands[p]
					peelR0[p + 1] = peelR0[p]
					peelRBest[p + 1] = peelRBest[p]
					p--
				}
				peelSlots[p + 1] = sKey
				peelCands[p + 1] = cKey
				peelR0[p + 1] = r0Key
				peelRBest[p + 1] = rbKey
			}
		}
		for (i in 0 until nPeel) {
			val j = peelSlots[i]
			val cand = peelCands[i]
			slotStage[j] = STAGE_QUARANTINED
			candidateOp[j] = cand
			slotTrusted[j] = false
			lastRBest[j] = peelRBest[i]
			changedMask = changedMask or (1 shl j)
			logStage1Quarantine(j, cand, peelR0[i], peelRBest[i])
		}
		if (nPeel > 0) {
			rebuildTrustedMask()
			if (activeStage2Slot < 0 || slotStage[activeStage2Slot] == STAGE_UNRESOLVABLE) {
				selectNextStage2Slot()
			}
		} else if (activeStage2Slot < 0) {
			for (j in 0 until NUM_SLOTS) {
				if (slotStage[j] == STAGE_UNRESOLVABLE && candidateOp[j] > 0 && simTimeS >= s2RetryAfterS[j]) {
					selectNextStage2Slot()
					break
				}
			}
		}

		// 2. Evaluate active Stage-2 3D peer-edge verification
		if (activeStage2Slot >= 0) {
			changedMask = changedMask or evaluateStage2(activeStage2Slot, activeWorldMask)
		}

		return changedMask
	}

	private fun stepStage2(
		slot: Int,
		dt: Double,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		eh: Double,
		oneMinusEh: Double,
		qRaw36: DoubleArray,
		aSens27: DoubleArray,
		qWorldFix36: DoubleArray?,
		worldFixMask: Int,
		slotWarmedMask: Int,
		hmdCalm: Boolean,
		mHmd: Double,
		ayHmd: Double,
	) {
		val bit = 1 shl slot
		val hasWf = (worldFixMask and bit) != 0 && (qWorldFix36 == null || IkMath.isFiniteNonZeroQuat4(qWorldFix36, slot * 4))
		if ((slotWarmedMask and bit) == 0 || !hasWf) {
			s2SvfInit = false
			s2WarmupS = SVF_WARMUP_S
			return
		}
		val candOp = candidateOp[slot]
		val aOff = slot * 3
		IkDefaults.applyO24Into(candOp, aSens27[aOff + 0], aSens27[aOff + 1], aSens27[aOff + 2], scratchCand3, 0)
		val qOff = slot * 4
		IkMath.rotateVecByQuatNormInto(
			qRaw36[qOff + 0],
			qRaw36[qOff + 1],
			qRaw36[qOff + 2],
			qRaw36[qOff + 3],
			scratchCand3[0],
			scratchCand3[1],
			scratchCand3[2],
			scratchRot3,
		)
		if (qWorldFix36 != null) {
			IkMath.rotateVecByQuatNormInto(
				qWorldFix36[qOff + 0],
				qWorldFix36[qOff + 1],
				qWorldFix36[qOff + 2],
				qWorldFix36[qOff + 3],
				scratchRot3[0],
				scratchRot3[1],
				scratchRot3[2],
				scratchRot3,
			)
		}

		if (!s2SvfInit) {
			for (i in 0 until 3) {
				val v = scratchRot3[i]
				s2XPrev[i] = v
				s2Y1[i] = v
				s2Y2[i] = v
				s2Y3[i] = v
				s2Y4[i] = v
				s2Hp1[i] = v
				s2CandBp[i] = 0.0
			}
			s2SvfInit = true
			s2WarmupS = SVF_WARMUP_S
			return
		}
		for (i in 0 until 3) {
			val xn = scratchRot3[i]
			val u = 0.5 * (s2XPrev[i] + xn)
			s2XPrev[i] = xn
			val e1 = s2Y1[i] - u
			val e2 = s2Y2[i] - u
			val e3 = s2Y3[i] - u
			val e4 = s2Y4[i] - u
			val ny1Raw = u + e * e1
			val ny2Raw = u + e * (e2 + a * e1)
			val ny3Raw = u + e * (e3 + a * e2 + a2 * e1)
			val ny4Raw = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
			val ny1 = if (abs(ny1Raw) < 1e-20) 0.0 else ny1Raw
			val ny2 = if (abs(ny2Raw) < 1e-20) 0.0 else ny2Raw
			val ny3 = if (abs(ny3Raw) < 1e-20) 0.0 else ny3Raw
			val ny4 = if (abs(ny4Raw) < 1e-20) 0.0 else ny4Raw
			s2Y1[i] = ny1
			s2Y2[i] = ny2
			s2Y3[i] = ny3
			s2Y4[i] = ny4
			val hpRaw = eh * s2Hp1[i] + oneMinusEh * ny4
			val hp = if (abs(hpRaw) < 1e-20) 0.0 else hpRaw
			s2Hp1[i] = hp
			s2CandBp[i] = ny4 - hp
		}
		if (s2WarmupS > 0.0) {
			s2WarmupS = max(0.0, s2WarmupS - dt)
			return
		}
		if (!hmdCalm) return

		val jBase = slot * slotChStride + 6
		val j0x = sBpOut[jBase + 0] + sBpOut[jBase + 6]
		val j0y = sBpOut[jBase + 1] + sBpOut[jBase + 7]
		val j0z = sBpOut[jBase + 2] + sBpOut[jBase + 8]
		val jcx = s2CandBp[0]
		val jcy = s2CandBp[1]
		val jcz = s2CandBp[2]
		val nJ0 = j0x * j0x + j0y * j0y + j0z * j0z
		val nJC = jcx * jcx + jcy * jcy + jcz * jcz
		val nJ = max(nJ0, nJC)
		val minExc2 = STAGE2_MIN_EXC * STAGE2_MIN_EXC

		val activeWorldMask = slotWarmedMask and worldFixMask
		val neighbors = PEER_NEIGHBORS[slot]
		for (pi in 0 until MAX_NEIGHBORS) {
			val pSlot = neighbors[pi]
			if (pSlot < 0) continue
			if (!isHealthyStage2Peer(pSlot, slot, activeWorldMask)) continue
			val pBase = pSlot * slotChStride + 6
			val px = sBpOut[pBase + 0] + sBpOut[pBase + 6]
			val py = sBpOut[pBase + 1] + sBpOut[pBase + 7]
			val pz = sBpOut[pBase + 2] + sBpOut[pBase + 8]
			val nP = px * px + py * py + pz * pz
			if (nP < STAGE2_MIN_PEER_EXC * STAGE2_MIN_PEER_EXC && abs(ayHmd) <= EXC_AY_HMD_MIN) continue
			if (nP < minExc2 || nJ < minExc2) continue
			val ratio = sqrt(nJ / nP)
			if (ratio < STAGE2_RATIO_MIN || ratio > STAGE2_RATIO_MAX) continue
			accumulateStage2Peer(pi, j0x, j0y, j0z, nJ0, jcx, jcy, jcz, nJC, px, py, pz, nP)
		}

		// Peer index 4: HMD cervical-neck fallback when all body neighbors are quarantined
		if (mHmd >= EXC_AY_HMD_MIN && nJ >= minExc2) {
			val nH = mHmd * mHmd
			val ratioH = sqrt(nJ / nH)
			if (ratioH in STAGE2_RATIO_MIN..STAGE2_RATIO_MAX) {
				val px = aHmdBp[0]
				val py = aHmdBp[1]
				val pz = aHmdBp[2]
				accumulateStage2Peer(MAX_NEIGHBORS, j0x, j0y, j0z, nJ0, jcx, jcy, jcz, nJC, px, py, pz, nH)
			}
		}
	}

	private fun accumulateStage2Peer(
		pi: Int,
		j0x: Double,
		j0y: Double,
		j0z: Double,
		nJ0: Double,
		jcx: Double,
		jcy: Double,
		jcz: Double,
		nJC: Double,
		px: Double,
		py: Double,
		pz: Double,
		nP: Double,
	) {
		s2Count[pi]++
		s2Dot0[pi] += j0x * px + j0y * py + j0z * pz
		s2NormJ0[pi] += nJ0
		s2NormP[pi] += nP
		val d0x = j0x - px
		val d0y = j0y - py
		val d0z = j0z - pz
		s2Diff0[pi] += d0x * d0x + d0y * d0y + d0z * d0z

		s2DotC[pi] += jcx * px + jcy * py + jcz * pz
		s2NormJC[pi] += nJC
		val dcx = jcx - px
		val dcy = jcy - py
		val dcz = jcz - pz
		s2DiffC[pi] += dcx * dcx + dcy * dcy + dcz * dcz
	}

	private fun evaluateStage2(slot: Int, activeWorldMask: Int): Int {
		var anyHealthyNeighbor = false
		val neighbors = PEER_NEIGHBORS[slot]
		for (pi in 0 until MAX_NEIGHBORS) {
			val pSlot = neighbors[pi]
			if (pSlot >= 0 && isHealthyStage2Peer(pSlot, slot, activeWorldMask)) {
				anyHealthyNeighbor = true
				break
			}
		}

		var bestPi = -1
		var bestRC = -2.0
		var bestR0 = 0.0
		var bestRms0 = 0.0
		var bestRmsC = 0.0
		var maxCount = 0

		val startPi = if (anyHealthyNeighbor) 0 else MAX_NEIGHBORS
		val endPi = if (anyHealthyNeighbor) MAX_NEIGHBORS else STAGE2_PEERS
		for (pi in startPi until endPi) {
			val cnt = s2Count[pi]
			if (cnt > maxCount) maxCount = cnt
			if (cnt < STAGE2_MIN_FRAMES) continue
			val r0 = s2Dot0[pi] / sqrt(max(1e-12, s2NormJ0[pi] * s2NormP[pi]))
			val rC = s2DotC[pi] / sqrt(max(1e-12, s2NormJC[pi] * s2NormP[pi]))
			if (rC.isFinite() && r0.isFinite() && rC > bestRC) {
				bestRC = rC
				bestR0 = r0
				bestRms0 = sqrt(s2Diff0[pi] / cnt)
				bestRmsC = sqrt(s2DiffC[pi] / cnt)
				bestPi = pi
			}
		}

		if (bestPi >= 0) {
			val rmsDrop = if (bestRms0 > 1e-6) 1.0 - bestRmsC / bestRms0 else 0.0
			if (bestRC >= STAGE2_MIN_R3D &&
				(bestRC - bestR0) >= STAGE2_MIN_R3D_GAIN &&
				rmsDrop >= STAGE2_MIN_RMS_DROP
			) {
				val op = candidateOp[slot]
				resolvedOp[slot] = op
				slotTrusted[slot] = true
				slotStage[slot] = STAGE_CONFIRMED
				rebuildTrustedMask()
				logStage2Commit(slot, op, bestR0, bestRC, rmsDrop)
				selectNextStage2Slot()
				return 1 shl slot
			}
		}

		if (maxCount >= STAGE2_MAX_FRAMES) {
			if (bestPi >= 0 && bestR0 >= STAGE2_FALSE_ALARM_R0 && bestRms0 < bestRmsC) {
				// Stage-2 3D peers confirm identity accel is healthy -> lift quarantine and reset Stage 1.
				resolvedOp[slot] = 0
				candidateOp[slot] = 0
				slotTrusted[slot] = true
				slotStage[slot] = STAGE_MONITORING
				s2RetryAfterS[slot] = 0.0
				clearSlotStage1Stats(slot)
				rebuildTrustedMask()
				selectNextStage2Slot()
				return 1 shl slot
			}
			// Keep quarantined in STAGE_UNRESOLVABLE, advance peeling to remaining slots, and allow
			// cooldown-paced Stage-2 re-probing when fresh coupled motion (e.g. upright walking) arrives.
			resolvedOp[slot] = 0
			slotTrusted[slot] = false
			slotStage[slot] = STAGE_UNRESOLVABLE
			s2RetryAfterS[slot] = simTimeS + STAGE2_REPROBE_COOLDOWN_S
			rebuildTrustedMask()
			selectNextStage2Slot()
		}
		return 0
	}

	private fun isHealthyStage2Peer(pSlot: Int, excludeSlot: Int, activeWorldMask: Int): Boolean {
		if ((activeWorldMask and (1 shl pSlot)) == 0) return false
		if (!slotTrusted[pSlot]) return false
		val pR0 = lastR0[pSlot]
		if (pR0.isFinite() && pR0 >= HEALTHY_PEER_R0_MIN) return true
		if (nExc[pSlot] < 50 && hasHealthyPeer3dNeighbor(pSlot, excludeSlot)) return true
		return false
	}

	private fun hasHealthyPeer3dNeighbor(pSlot: Int, excludeSlot: Int): Boolean {
		val neighbors = PEER_NEIGHBORS[pSlot]
		for (pi in 0 until MAX_NEIGHBORS) {
			val oSlot = neighbors[pi]
			if (oSlot < 0 || oSlot == excludeSlot || !slotTrusted[oSlot]) continue
			val idx = pSlot * MAX_NEIGHBORS + pi
			if (p1Count[idx] < PEER3D_MIN_FRAMES) continue
			val nP = p1NormP[idx]
			val o4 = idx * 4
			val r0 = p1Dot[o4 + 0] / sqrt(max(1e-12, p1NormJ[o4 + 0] * nP))
			if (r0.isFinite() && r0 >= PEER3D_HEALTHY_NEIGHBOR_R0) return true
		}
		return false
	}

	private fun startStage2(slot: Int) {
		activeStage2Slot = slot
		clearStage2Accumulators()
	}

	private fun selectNextStage2Slot() {
		var bestSlot = -1
		var bestR0 = Double.POSITIVE_INFINITY
		for (j in 0 until NUM_SLOTS) {
			if (slotStage[j] == STAGE_QUARANTINED) {
				val r = if (lastR0[j].isFinite()) lastR0[j] else 0.0
				if (r < bestR0) {
					bestR0 = r
					bestSlot = j
				}
			}
		}
		if (bestSlot < 0) {
			var bestRetryS = Double.POSITIVE_INFINITY
			for (j in 0 until NUM_SLOTS) {
				if (slotStage[j] == STAGE_UNRESOLVABLE && candidateOp[j] > 0 && simTimeS >= s2RetryAfterS[j]) {
					if (s2RetryAfterS[j] < bestRetryS) {
						bestRetryS = s2RetryAfterS[j]
						bestSlot = j
					}
				}
			}
		}
		if (bestSlot >= 0) {
			startStage2(bestSlot)
		} else {
			activeStage2Slot = -1
			clearStage2Accumulators()
		}
	}

	// -------------------------------------------------------------------------
	// State Lifecycle, Slot Binding, Reset, Logging & Quat Helpers
	// -------------------------------------------------------------------------

	/**
	 * Called on tracking pause/unpause: resets causal SVF4 continuity without discarding
	 * accumulated statistics or confirmed hardware polarity ops.
	 */
	fun onPauseTracking() {
		clearSvfContinuity()
	}

	/**
	 * Seeds a calibration-verified `O_24` accelerometer polarity state onto [slot] and [tracker].
	 *
	 * - If `!evaluated`: preserves any existing confirmed/seeded op on [slot] untouched.
	 * - If `quarantined`: sets `op = 0`, `trusted = false`, and marks [slot] `STAGE_UNRESOLVABLE`
	 *   so live estimators isolate unresolvable/improper (`det = -1`) accelerometer streams.
	 * - Else if `ikDefaultsOp in 1 until 24`: commits the `O_24` op onto [tracker] and marks [slot]
	 *   `STAGE_CONFIRMED` with `trusted = true`.
	 * - Else (`ikDefaultsOp == 0 && evaluated && !quarantined`): clears any stale fault state and
	 *   restores `op = 0`, `trusted = true`, `STAGE_MONITORING`.
	 */
	fun seedCalibratedPolarity(
		slot: Int,
		tracker: Tracker?,
		ikDefaultsOp: Int,
		quarantined: Boolean,
		evaluated: Boolean,
	) {
		if (slot !in 0 until NUM_SLOTS || !evaluated || tracker == null) return
		boundTracker[slot] = tracker
		boundHwGen[slot] = tracker.accelPolarityHwGen
		val udp = tracker.device as? UDPDevice
		boundProtoVer[slot] = udp?.protocolVersion ?: -1
		clearSlotStage1Stats(slot)
		slotSvfInit[slot] = false
		slotWorldSvfInit[slot] = false
		slotWarmupS[slot] = SVF_WARMUP_S
		slotWorldWarmupS[slot] = SVF_WARMUP_S
		lastR0[slot] = Double.NaN
		lastRBest[slot] = Double.NaN
		s2RetryAfterS[slot] = 0.0
		if (quarantined) {
			tracker.accelPolarityOp = IkDefaults.O24_IDENTITY
			tracker.accelPolarityTrusted = false
			tracker.accelPolarityConfirmedQuarantine = true
			resolvedOp[slot] = IkDefaults.O24_IDENTITY
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_UNRESOLVABLE
			slotTrusted[slot] = false
		} else if (ikDefaultsOp in 1 until IkDefaults.O24_COUNT) {
			tracker.accelPolarityOp = ikDefaultsOp
			tracker.accelPolarityTrusted = true
			tracker.accelPolarityConfirmedQuarantine = false
			resolvedOp[slot] = ikDefaultsOp
			candidateOp[slot] = ikDefaultsOp
			slotStage[slot] = STAGE_CONFIRMED
			slotTrusted[slot] = true
		} else {
			tracker.accelPolarityOp = IkDefaults.O24_IDENTITY
			tracker.accelPolarityTrusted = true
			tracker.accelPolarityConfirmedQuarantine = false
			resolvedOp[slot] = IkDefaults.O24_IDENTITY
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_MONITORING
			slotTrusted[slot] = true
		}
		if (activeStage2Slot == slot) {
			selectNextStage2Slot()
		}
		rebuildTrustedMask()
	}

	/**
	 * Called on Full/Mounting/Yaw reset or playspace shift: resets SVF4 continuity and any
	 * in-progress Stage-2 world-aligned verification buffer while preserving confirmed hardware ops.
	 */
	fun onFullReset() {
		clearSvfContinuity()
		for (j in 0 until NUM_SLOTS) {
			if (slotStage[j] == STAGE_UNRESOLVABLE) {
				s2RetryAfterS[j] = simTimeS
			}
		}
		if (activeStage2Slot >= 0) {
			clearStage2Accumulators()
		}
	}

	/**
	 * Immediately synchronizes per-slot tracker bindings from [skeleton] without stepping filters,
	 * ensuring role-swapped slots drop stale polarity state from trackers that moved away even if
	 * Stage 0B left a slot inconclusive (`evaluated == false`).
	 */
	fun syncBindingsFromSkeleton(skeleton: HumanSkeleton): Int {
		if (!enabled) return 0
		val hip = livePhysicalImu(skeleton.hipTracker)
		val waist = livePhysicalImu(skeleton.waistTracker)
		liveTrackers[0] = hip ?: waist
		liveTrackers[1] = if (hip != null) waist else null
		liveTrackers[2] = livePhysicalImu(skeleton.chestTracker) ?: livePhysicalImu(skeleton.upperChestTracker)
		liveTrackers[3] = livePhysicalImu(skeleton.leftUpperLegTracker)
		liveTrackers[4] = livePhysicalImu(skeleton.rightUpperLegTracker)
		liveTrackers[5] = livePhysicalImu(skeleton.leftLowerLegTracker)
		liveTrackers[6] = livePhysicalImu(skeleton.rightLowerLegTracker)
		liveTrackers[7] = livePhysicalImu(skeleton.leftUpperArmTracker)
		liveTrackers[8] = livePhysicalImu(skeleton.rightUpperArmTracker)
		var changed = 0
		for (j in 0 until NUM_SLOTS) {
			val tr = liveTrackers[j]
			if (tr !== boundTracker[j]) {
				changed = changed or onSlotTrackerBound(j, tr)
			}
		}
		return changed
	}

	/** Full cold reset of all polarity monitor state (returns all slots to identity and trusted). */
	fun reset() {
		lastStepNs = 0L
		simTimeS = 0.0
		lastEvalS = 0.0
		clearSvfContinuity()
		for (j in 0 until NUM_SLOTS) {
			boundTracker[j] = null
			boundProtoVer[j] = -1
			boundHwGen[j] = -1L
			resolvedOp[j] = 0
			candidateOp[j] = 0
			slotStage[j] = STAGE_MONITORING
			slotTrusted[j] = true
			lastR0[j] = Double.NaN
			lastRBest[j] = Double.NaN
			s2RetryAfterS[j] = 0.0
			clearSlotStage1Stats(j)
		}
		activeStage2Slot = -1
		clearStage2Accumulators()
		accelTrustedMask = 0x1FF
	}

	private fun livePhysicalImu(t: Tracker?): Tracker? = if (t != null && t.status.sendData && IkDefaults.isPhysicalImuWithAccel(t)) t else null

	private fun onSlotTrackerBound(slot: Int, tr: Tracker?): Int {
		val prevOp = resolvedOp[slot]
		val prevTrusted = slotTrusted[slot]
		boundTracker[slot] = tr
		boundHwGen[slot] = tr?.accelPolarityHwGen ?: -1L
		val udp = tr?.device as? UDPDevice
		boundProtoVer[slot] = udp?.protocolVersion ?: -1
		clearSlotStage1Stats(slot)
		slotSvfInit[slot] = false
		slotWorldSvfInit[slot] = false
		slotWarmupS[slot] = SVF_WARMUP_S
		slotWorldWarmupS[slot] = SVF_WARMUP_S
		lastR0[slot] = Double.NaN
		lastRBest[slot] = Double.NaN
		s2RetryAfterS[slot] = 0.0
		if (tr == null) {
			resolvedOp[slot] = 0
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_MONITORING
			slotTrusted[slot] = true
			if (activeStage2Slot == slot) {
				selectNextStage2Slot()
			}
			rebuildTrustedMask()
			return if (prevOp != 0 || !prevTrusted) (1 shl slot) else 0
		}
		val op = if (tr.accelPolarityOp in 0 until IkDefaults.O24_COUNT) tr.accelPolarityOp else 0
		val trusted = tr.accelPolarityTrusted
		val confirmedQuar = tr.accelPolarityConfirmedQuarantine
		if (confirmedQuar) {
			// Confirmed improper reflection (det = -1) quarantine follows the physical tracker
			// across manual role reassignment and mounting resets (never reprobed by 4-op Stage 2).
			resolvedOp[slot] = 0
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_UNRESOLVABLE
			slotTrusted[slot] = false
			if (tr.accelPolarityOp != 0) tr.accelPolarityOp = 0
			if (tr.accelPolarityTrusted) tr.accelPolarityTrusted = false
		} else if (op == 0 && !trusted) {
			// Unconfirmed transient Stage-1 quarantine rebind: restore trusted monitoring so
			// downstream modules resync and Stage 1 can re-detect cleanly.
			resolvedOp[slot] = 0
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_MONITORING
			slotTrusted[slot] = true
			tr.accelPolarityTrusted = true
		} else {
			val effTrusted = (op != 0) || trusted
			resolvedOp[slot] = op
			candidateOp[slot] = op
			slotTrusted[slot] = effTrusted
			slotStage[slot] = if (op != 0) STAGE_CONFIRMED else STAGE_MONITORING
			if (op != 0 && !trusted) tr.accelPolarityTrusted = true
		}
		if (activeStage2Slot == slot) {
			selectNextStage2Slot()
		}
		rebuildTrustedMask()
		return if (prevOp != resolvedOp[slot] || prevTrusted != slotTrusted[slot]) (1 shl slot) else 0
	}

	private fun resetSingleSlot(slot: Int) {
		clearSlotStage1Stats(slot)
		slotSvfInit[slot] = false
		slotWorldSvfInit[slot] = false
		slotWarmupS[slot] = SVF_WARMUP_S
		slotWorldWarmupS[slot] = SVF_WARMUP_S
		resolvedOp[slot] = 0
		candidateOp[slot] = 0
		slotStage[slot] = STAGE_MONITORING
		slotTrusted[slot] = true
		lastR0[slot] = Double.NaN
		lastRBest[slot] = Double.NaN
		s2RetryAfterS[slot] = 0.0
		if (activeStage2Slot == slot) {
			selectNextStage2Slot()
		}
		rebuildTrustedMask()
	}

	private fun clearSvfContinuity() {
		lastStepNs = 0L
		fallbackBus?.resetContinuity()
		wHmdEmaDegS = 0.0
		hmdSvfInit = false
		hmdWarmupS = SVF_WARMUP_S
		ahHp1.fill(0.0)
		aHmdBp.fill(0.0)
		for (j in 0 until NUM_SLOTS) {
			slotSvfInit[j] = false
			slotWorldSvfInit[j] = false
			slotWarmupS[j] = SVF_WARMUP_S
			slotWorldWarmupS[j] = SVF_WARMUP_S
		}
		s2SvfInit = false
		s2WarmupS = SVF_WARMUP_S
	}

	private fun clearSlotStage1Stats(j: Int) {
		nExc[j] = 0
		sH[j] = 0.0
		sumGxy[j] = 0.0
		rzAllC.fill(0.0, j * 3, (j + 1) * 3)
		rzAllG.fill(0.0, j * 6, (j + 1) * 6)
		nBouts[j] = 0
		curBoutFrames[j] = 0
		lastBoutEndS[j] = -1e9
		rzNExc[j] = 0
		rzSH[j] = 0.0
		rzHiC.fill(0.0, j * 3, (j + 1) * 3)
		rzHiG.fill(0.0, j * 6, (j + 1) * 6)
		rzNBouts[j] = 0
		rzCurBout[j] = 0
		rzLastBoutEndS[j] = -1e9
		clearSlotPeer3dStats(j)
		magN[j] = 0
		magSumH[j] = 0.0
		magSumS[j] = 0.0
		magSumHH[j] = 0.0
		magSumSS[j] = 0.0
		magSumHS[j] = 0.0
	}

	private fun clearSlotPeer3dStats(j: Int) {
		val pStart = j * MAX_NEIGHBORS
		val pEnd = pStart + MAX_NEIGHBORS
		p1Count.fill(0, pStart, pEnd)
		p1NormP.fill(0.0, pStart, pEnd)
		p1Dot.fill(0.0, pStart * 4, pEnd * 4)
		p1NormJ.fill(0.0, pStart * 4, pEnd * 4)
		p1Diff.fill(0.0, pStart * 4, pEnd * 4)
		// Also clear reverse references where slot j is a neighbor of another slot
		for (s in 0 until NUM_SLOTS) {
			val nbrs = PEER_NEIGHBORS[s]
			for (pi in 0 until MAX_NEIGHBORS) {
				if (nbrs[pi] == j) {
					val idx = s * MAX_NEIGHBORS + pi
					p1Count[idx] = 0
					p1NormP[idx] = 0.0
					p1Dot.fill(0.0, idx * 4, (idx + 1) * 4)
					p1NormJ.fill(0.0, idx * 4, (idx + 1) * 4)
					p1Diff.fill(0.0, idx * 4, (idx + 1) * 4)
				}
			}
		}
	}

	private fun clearStage2Accumulators() {
		s2SvfInit = false
		s2WarmupS = SVF_WARMUP_S
		s2Count.fill(0)
		s2Dot0.fill(0.0)
		s2NormJ0.fill(0.0)
		s2NormP.fill(0.0)
		s2Diff0.fill(0.0)
		s2DotC.fill(0.0)
		s2NormJC.fill(0.0)
		s2DiffC.fill(0.0)
	}

	private fun rebuildTrustedMask() {
		var mask = 0
		for (j in 0 until NUM_SLOTS) {
			if (slotTrusted[j]) mask = mask or (1 shl j)
		}
		accelTrustedMask = mask
	}

	private fun logStage1Quarantine(slot: Int, candOp: Int, r0: Double, rBest: Double) {
		val label = SLOT_LABELS[slot]
		val opName = IkDefaults.o24Label(candOp)
		val tr = boundTracker[slot]
		val udp = tr?.device as? UDPDevice
		val protoSuffix = if (udp != null && udp.protocolVersion in 1..21) {
			" (UDP protocolVersion=${udp.protocolVersion} < 22, trackerNum=${tr.trackerNum})"
		} else {
			""
		}
		LogManager.warning(
			"[TrackerAccelPolarityMonitor] Quarantined slot $label: candidate=$opName " +
				"(r_I=${fmt3(r0)}, r_cand=${fmt3(rBest)})$protoSuffix - awaiting 3D peer confirmation",
		)
	}

	private fun logStage2Commit(slot: Int, op: Int, r3d0: Double, r3dC: Double, rmsDrop: Double) {
		val label = SLOT_LABELS[slot]
		val opName = IkDefaults.o24Label(op)
		val tr = boundTracker[slot]
		val udp = tr?.device as? UDPDevice
		val protoSuffix = if (udp != null && udp.protocolVersion in 1..21) {
			" (UDP protocolVersion=${udp.protocolVersion} < 22, trackerNum=${tr.trackerNum})"
		} else {
			""
		}
		LogManager.info(
			"[TrackerAccelPolarityMonitor] Committed R_z accel polarity fix on $label: op=$opName " +
				"(r_3d ${fmt3(r3d0)} -> ${fmt3(r3dC)}, rmsDrop=${fmt3(rmsDrop * 100.0)}%)$protoSuffix",
		)
	}

	private fun fmt3(v: Double): String = "${kotlin.math.round(v * 1000.0) / 1000.0}"
}

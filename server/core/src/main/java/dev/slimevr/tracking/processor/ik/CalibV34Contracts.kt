package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Shared contracts, canonical sensor indexing, and `-Xmx128M`-safe primitive SoA
 * data structures for Unified Calibration Prototype v3.4 (`R1..R12` + `P8`).
 *
 * Coordinate convention: Right-handed Y-up RUB (+X right, +Y up, +Z back, -Z forward).
 *   - `psi0` / `phi` / `dy` are +CCW (+LEFT) around +Y in radians (`psi0_R_deg = -psi0_ccw_deg`).
 *   - `rawYFloorM > 0` means the physical floor sits above nominal VR y = 0 (VR floor too low).
 *
 * -------------------------------------------------------------------------
 * `-Xmx128M` BUFFER LIFETIME & MEMORY BUDGET (L4.1 / L4.10 / commit 51cab97d)
 * -------------------------------------------------------------------------
 * Rule 1 (No G1 humongous objects): Every N-frame array is stored as separate
 *   scalar `FloatArray(n)` (`<= 317 KiB` @ 79,200 frames < 512 KiB G1 region half)
 *   or `ByteArray(n)` / `BooleanArray(n)`. Never allocate `FloatArray(n * 9)` or
 *   `DoubleArray(n)` for full capture lengths; grid time is implicit `tGridS(i) = i * 0.01`.
 * Rule 2 (Per-sensor streaming, d = 9 / 1 sensor at a time):
 *   - `CalibV34RawSensorSource` streams raw 200 Hz packets ONE sensor at a time.
 *   - `R2B` 1000 Hz Kaiser polyphase FIR executes in `<= 4.0 s` tiles (`<= 1.2 MiB` reusable scratch).
 *   - `R3` 100 Hz 2-pass SOS filtering runs ONE sensor at a time (`<= 1.5 MiB` reusable scratch).
 *   - `R4` rare proper O_24 flip re-reads ONLY the flipped IMU from `CalibV34RawSensorSource`.
 * Rule 3 (Single active band + zero dense O(N*P) Jacobians):
 *   - Base `100 Hz` `CalibV34PrecondResult` (`34 B/f/sensor`):
 *       005400 (10k, 12s) = 4.1 MB | 300s (30k, 12s) = 12.2 MB | 447s (44.7k, 6T) = 10.6 MB | 792s (79.2k, 6T) = 18.9 MB
 *   - Active `body_3_5hz` (`a` + `K = d2R_lin/dt2` + `flags` = `49 B/f/slot`, max 8 body slots):
 *       005400 = 3.9 MB | 300s = 11.8 MB | 447s (6T) = 15.3 MB | 792s (6T) = 27.2 MB
 *   - `R8`/`R9`/`P8` accumulate `H = J^T W J` (`<= 260 KiB`) & `g = J^T W r` directly in streaming loops.
 *   - `body_3_5hz` is released BEFORE `R9` builds `arm_1_5hz` (`<= 5 slots`, 0 MB on 6T).
 *   - `arm_1_5hz` is released BEFORE `R12` streams `strap_4_2hz` ONE edge (2 IMUs) at a time (`<= 2.5 MB`).
 *   - Total peak (excl. 45 MB live-server ballast):
 *       005400 ~ 10 MB | 300s live cap ~ 26 MB | 447s ~ 28 MB | 792s ~ 48 MB (all << 83 MB headroom!).
 * Rule 4 (Deterministic cleanup): `CalibV34Pipeline` frees all SoA arrays in `try/finally`.
 */
internal object CalibV34Contracts {

	const val GRID_HZ: Double = 100.0
	const val DT_GRID: Double = 0.01

	// Optical indices (0..2)
	const val OPT_HEAD = 0
	const val OPT_L_CTRL = 1
	const val OPT_R_CTRL = 2
	const val NUM_OPT = 3

	// IMU slot indices (0..8) matching IkDefaults.IMU_* and SLIMEHR binary order
	const val IMU_HIP = 0
	const val IMU_WAIST = 1
	const val IMU_CHEST = 2
	const val IMU_L_TH = 3
	const val IMU_R_TH = 4
	const val IMU_L_SH = 5
	const val IMU_R_SH = 6
	const val IMU_L_UA = 7
	const val IMU_R_UA = 8
	const val NUM_IMU = 9

	// Unified 12-sensor indices (0..11): optical = 0..2, IMU = 3 + imuSlot
	const val S_HEAD = 0
	const val S_L_CTRL = 1
	const val S_R_CTRL = 2
	const val S_HIP = 3
	const val S_WAIST = 4
	const val S_CHEST = 5
	const val S_L_TH = 6
	const val S_R_TH = 7
	const val S_L_SH = 8
	const val S_R_SH = 9
	const val S_L_UA = 10
	const val S_R_UA = 11
	const val NUM_SENSORS = 12

	// Canonical Python v3.4 ordering arrays
	val IMU_NAMES: Array<String> = arrayOf(
		"HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA",
	)
	val SENSOR_NAMES: Array<String> = arrayOf(
		"HEAD", "L_CTRL", "R_CTRL",
		"HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA",
	)
	val BODY_IMU_ORDER: IntArray = intArrayOf(
		IMU_CHEST,
		IMU_WAIST,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
		IMU_L_SH,
		IMU_R_SH,
	)
	val TORSO_IMU_ORDER: IntArray = intArrayOf(IMU_CHEST, IMU_WAIST, IMU_HIP)
	val ALL_IMU_ORDER: IntArray = intArrayOf(
		IMU_CHEST, IMU_WAIST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH, IMU_L_UA, IMU_R_UA,
	)

	fun imuToSensor(imuSlot: Int): Int = NUM_OPT + imuSlot
	fun sensorToImu(sensorIdx: Int): Int = sensorIdx - NUM_OPT
	fun isOptical(sensorIdx: Int): Boolean = sensorIdx in 0 until NUM_OPT

	fun sensorByName(name: String): Int {
		for (i in 0 until NUM_SENSORS) {
			if (SENSOR_NAMES[i] == name) return i
		}
		return -1
	}

	fun imuByName(name: String): Int {
		for (i in 0 until NUM_IMU) {
			if (IMU_NAMES[i] == name) return i
		}
		return -1
	}

	// Packed per-frame flags (ByteArray(n), 1 byte/frame)
	const val FLAG_CHUNK_OK: Int = 1
	const val FLAG_OBSERVED: Int = 2
	const val FLAG_BRIDGED: Int = 4
	const val FLAG_DISCARDED: Int = 8
	const val FLAG_DERIV_OBS: Int = 16
	const val FLAG_FILT_OK: Int = 32

	fun hasFlag(flags: ByteArray, i: Int, bit: Int): Boolean = (flags[i].toInt() and bit) != 0

	// Band identifiers matching r3_filter_bank.py
	const val BAND_GEOM = 0
	const val BAND_BODY_3_5HZ = 1
	const val BAND_ARM_1_5HZ = 2
	const val BAND_STRAP_4_2HZ = 3
	const val NUM_BANDS = 4

	val BAND_NAMES: Array<String> = arrayOf("geom", "body_3_5hz", "arm_1_5hz", "strap_4_2hz")

	// R6 subsystem indices
	const val SUBSYS_LOWER = 0
	const val SUBSYS_HEAD = 1
	const val SUBSYS_ARM_L = 2
	const val SUBSYS_ARM_R = 3
	const val SUBSYS_SVF_BODY = 4
	const val SUBSYS_STRAP = 5
	const val NUM_SUBSYS = 6

	val SUBSYS_NAMES: Array<String> = arrayOf("lower", "head", "arm_L", "arm_R", "svf_body", "strap")

	// Canonical bone array indices (aligned with UnifiedCalibrationSolver.BONE_* 0..12)
	const val NUM_BONES = UnifiedCalibrationSolver.NUM_BONES
	const val BONE_HEAD = UnifiedCalibrationSolver.BONE_HEAD
	const val BONE_NECK = UnifiedCalibrationSolver.BONE_NECK
	const val BONE_UPPER_CHEST = UnifiedCalibrationSolver.BONE_UPPER_CHEST
	const val BONE_CHEST = UnifiedCalibrationSolver.BONE_CHEST
	const val BONE_WAIST = UnifiedCalibrationSolver.BONE_WAIST
	const val BONE_HIP = UnifiedCalibrationSolver.BONE_HIP
	const val BONE_UPPER_LEG = UnifiedCalibrationSolver.BONE_UPPER_LEG
	const val BONE_LOWER_LEG = UnifiedCalibrationSolver.BONE_LOWER_LEG
	const val BONE_HIPS_WIDTH = UnifiedCalibrationSolver.BONE_HIPS_WIDTH
	const val BONE_SHOULDERS_WIDTH = UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH
	const val BONE_SHOULDERS_DISTANCE = UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE
	const val BONE_UPPER_ARM = UnifiedCalibrationSolver.BONE_UPPER_ARM
	const val BONE_LOWER_ARM = UnifiedCalibrationSolver.BONE_LOWER_ARM

	// Anatomical default ratios (r8_body_legs_solve.py _ANAT_RATIOS)
	const val DEFAULT_FOOT_SHIFT_M: Double = -0.045
	const val DEFAULT_FTS_FOOT_SHIFT_M: Double = -0.05
	const val DEFAULT_H_ANK_RATIO: Double = 0.125
}

/**
 * Single-sensor raw capture slice loaded on demand by [CalibV34RawSensorSource]
 * so all 12 sensors' 200 Hz streams never sit in heap simultaneously.
 */
internal class CalibV34RawSingleSensor(
	val sensorIdx: Int,
	val isOptical: Boolean,
	val isImu: Boolean,
	val hasAcceleration: Boolean,
	val isSlimeHr2: Boolean,
	val nRaw: Int,
	val connected: BooleanArray,
	val updated: BooleanArray,
	val pauseTracking: BooleanArray,
	val openVrActive: BooleanArray?,
	val ageMs: FloatArray,
	val accelAgeMs: FloatArray?,
	val tSampleS: DoubleArray,
	val tSampleAccS: DoubleArray,
	val qx: FloatArray,
	val qy: FloatArray,
	val qz: FloatArray,
	val qw: FloatArray,
	val vx: FloatArray, // pos.x (optical) or lin_acc.x (IMU)
	val vy: FloatArray,
	val vz: FloatArray,
	val linVelX: FloatArray? = null,
	val linVelY: FloatArray? = null,
	val linVelZ: FloatArray? = null,
	val angVelX: FloatArray? = null,
	val angVelY: FloatArray? = null,
	val angVelZ: FloatArray? = null,
	val hasRotation: Boolean = true,
)

/**
 * Streaming raw-sensor interface allowing Brick 1 (`R1..R4`) to read ONE sensor at a time
 * from either live [CaptureInput] (`IkCaptureBuffer`) or a `SLIMEHR1`/`SLIMEHR2` `.slimebin` file
 * without loading an entire multi-hundred-second capture into heap.
 */
internal interface CalibV34RawSensorSource {
	val recordingId: String
	val isSlimeHr2: Boolean
	val nRaw: Int
	val durationS: Double
	val nativeHzMedian: Double
	fun maxConnectedSampleTimeS(): Double

	/**
	 * Load raw samples for one sensor slot. Implementations must be safe for concurrent
	 * calls with distinct [sensorIdx] values after [maxConnectedSampleTimeS] has been called.
	 */
	fun loadSensor(sensorIdx: Int): CalibV34RawSingleSensor?
}

/**
 * Compact `100 Hz` preconditioned stream for one sensor (`geom` band + raw `100 Hz` `a`/`pos`).
 * Every array is scalar `FloatArray(n)` or `ByteArray(n)` (`< 317 KiB` even at 792 s).
 */
internal class CalibV34PrecondSensor(
	val sensorIdx: Int,
	val isOptical: Boolean,
	val hasAcceleration: Boolean,
	val present: Boolean,
	val nGrid: Int,
	var qx: FloatArray,
	var qy: FloatArray,
	var qz: FloatArray,
	var qw: FloatArray,
	var vx: FloatArray, // pos (optical) or lin_acc (IMU) at 100 Hz 40 Hz BW
	var vy: FloatArray,
	var vz: FloatArray,
	var omegaMagDps: FloatArray,
	var flags: ByteArray,
	var bqFlags: ByteArray?, // packed (bq=4 | dq=8 | ckq=1) for R4 mask re-merge; freed post-R4
	val droppedBaseBad: Int = 0,
	val droppedArtifactFault: Int = 0,
	val validRawCount: Int = 0,
) {
	fun releaseBqFlags() {
		bqFlags = null
	}

	fun release() {
		qx = FloatArray(0)
		qy = FloatArray(0)
		qz = FloatArray(0)
		qw = FloatArray(0)
		vx = FloatArray(0)
		vy = FloatArray(0)
		vz = FloatArray(0)
		omegaMagDps = FloatArray(0)
		flags = ByteArray(0)
		bqFlags = null
	}
}

/**
 * Shared `R1..R2` base output (`100 Hz` synchronized grid).
 * Implicit timestamps: `tGridS(i) = i * DT_GRID`.
 */
internal class CalibV34PrecondResult(
	val recordingId: String,
	val isSlimeHr2: Boolean,
	val nRaw: Int,
	val nGrid: Int,
	val durationS: Double,
	val nativeHzMedian: Double,
	val sensors: Array<CalibV34PrecondSensor?>,
	val opticalTauBySlotS: DoubleArray = DoubleArray(CalibV34Contracts.NUM_OPT),
	var openvrPipeShifted: Boolean = false,
	var accelBiasAppliedYMps2: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	var accelBiasReason: Array<String> = Array(CalibV34Contracts.NUM_IMU) { "missing_data" },
	var accelBiasNQuiet: IntArray = IntArray(CalibV34Contracts.NUM_IMU),
	var accelBiasNInliersY: IntArray = IntArray(CalibV34Contracts.NUM_IMU),
	var ctrlFaultKeepL: BooleanArray? = null,
	var ctrlFaultKeepR: BooleanArray? = null,
	var ctrlFaultFlaggedCountL: Int = 0,
	var ctrlFaultFlaggedCountR: Int = 0,
) {
	fun tGridS(i: Int): Double = i * CalibV34Contracts.DT_GRID

	fun maxAbsOpticalTauS(): Double {
		var m = 0.0
		for (v in opticalTauBySlotS) {
			val a = abs(v)
			if (a > m) m = a
		}
		return m
	}

	fun releaseBqFlags() {
		for (s in sensors) s?.releaseBqFlags()
	}

	fun release() {
		for (i in sensors.indices) {
			sensors[i]?.release()
			sensors[i] = null
		}
		ctrlFaultKeepL = null
		ctrlFaultKeepR = null
	}
}

/**
 * Single-sensor arrays for ONE active `R3` filter band (`body_3_5hz`, `arm_1_5hz`, or `strap_4_2hz`).
 * `qx..qw` and `k` (`d2(R_lin)/dt2`, 9 scalar `FloatArray(n)`) are allocated ONLY when requested
 * by the active stage so peak heap stays well inside `-Xmx128M`.
 */
internal class CalibV34BandSensor(
	val sensorIdx: Int,
	val band: Int,
	val nGrid: Int,
	var ax: FloatArray, // filtered lin_acc (IMU) or d2p/dt2 (optical)
	var ay: FloatArray,
	var az: FloatArray,
	var flags: ByteArray,
	var qx: FloatArray? = null,
	var qy: FloatArray? = null,
	var qz: FloatArray? = null,
	var qw: FloatArray? = null,
	var px: FloatArray? = null, // filtered pos (optical only)
	var py: FloatArray? = null,
	var pz: FloatArray? = null,
	var omegaMagDps: FloatArray? = null,
	var k: Array<FloatArray>? = null, // 9 scalar FloatArray(nGrid): row-major d2(R_lin)/dt2
) {
	fun release() {
		ax = FloatArray(0)
		ay = FloatArray(0)
		az = FloatArray(0)
		flags = ByteArray(0)
		qx = null
		qy = null
		qz = null
		qw = null
		px = null
		py = null
		pz = null
		omegaMagDps = null
		k = null
	}
}

/**
 * Active band copy container (STRICTLY one band alive at a time; always `release()` in `finally`).
 */
internal class CalibV34BandCopy(
	val band: Int,
	val nGrid: Int,
	val sensors: Array<CalibV34BandSensor?>,
) {
	fun release() {
		for (i in sensors.indices) {
			sensors[i]?.release()
			sensors[i] = null
		}
	}
}

/** Stage R4 (`O_24` / `-O_24`) accelerometer polarity verification output. */
internal class CalibV34PolarityResult(
	val opIdx: IntArray = IntArray(CalibV34Contracts.NUM_IMU),
	val opDet: IntArray = IntArray(CalibV34Contracts.NUM_IMU) { 1 },
	val flipped: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU),
	val quarantined: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU),
	val r2Best: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val r2Identity: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val margin: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val evaluated: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU),
	val votes: IntArray = IntArray(CalibV34Contracts.NUM_IMU),
	val vertCorr: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val decision: Array<String> = Array(CalibV34Contracts.NUM_IMU) { "insufficient_support" },
)

/** Stage R5 continuous motion regimes, glance-safe StandAnchor, and blind Auto-ID output. */
internal class CalibV34RegimesResult(
	val nGrid: Int,
	val standAnchorIdx: Int,
	val hmdYawStandRad: Double,
	val yStandM: Double,
	val heightScaleM: Double,
	val standMask: BooleanArray,
	val rStand: Array<DoubleArray>, // 9 x DoubleArray(9) row-major R_stand per IMU
	val bodyStillW: FloatArray,
	val nonSeatedW: FloatArray,
	val plantedLW: FloatArray,
	val plantedRW: FloatArray,
	val walkSwingW: FloatArray,
	val bendExcW: FloatArray,
	val dropFrac: FloatArray,
	val vXzMps: FloatArray,
	val thighLCos: FloatArray,
	val thighRCos: FloatArray,
	val autoidPermToCanonical: IntArray = IntArray(CalibV34Contracts.NUM_IMU) { it },
	val autoidIdentified: Boolean = true,
	val autoidSwapped: Boolean = false,
	val autoidLrConfident: Boolean = true,
	val autoidLrSnr: Double = 0.0,
	val autoidMargin: Double = 0.0,
	val autoidArmSidesKnown: Boolean = false,
	val squatBendFrames: Int = 0,
	val headTurnFrames: Int = 0,
	val walkFwdSamples: Int = 0,
	val peakTiltDeg: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val standAnchorCleanIdx: Int = standAnchorIdx,
	val hmdYawStandCleanRad: Double = hmdYawStandRad,
	val yStandCleanM: Double = yStandM,
	val standMaskClean: BooleanArray? = null,
	val footContactLW: FloatArray? = null,
	val footContactRW: FloatArray? = null,
	val ankleStillLW: FloatArray? = null,
	val ankleStillRW: FloatArray? = null,
	val supportWithMotionLW: FloatArray? = null,
	val supportWithMotionRW: FloatArray? = null,
	val stancePostureW: FloatArray? = null,
	val supportLW: FloatArray? = null,
	val supportRW: FloatArray? = null,
	val pivotFixedLW: FloatArray? = null,
	val pivotFixedRW: FloatArray? = null,
	val rollingLW: FloatArray? = null,
	val rollingRW: FloatArray? = null,
	val shankStillLW: FloatArray? = null,
	val shankStillRW: FloatArray? = null,
	val swingLW: FloatArray? = null,
	val swingRW: FloatArray? = null,
	val walkMotionW: FloatArray? = null,
	val nonSeatedCleanW: FloatArray? = null,
	val nonSeatedCleanLW: FloatArray? = null,
	val nonSeatedCleanRW: FloatArray? = null,
	val bodyStillCleanW: FloatArray? = null,
	val quietStandCleanW: FloatArray? = null,
	val bendExcCleanW: FloatArray? = null,
	val chestSagGuardCleanW: FloatArray? = null,
	val walkMotionValid: BooleanArray? = null,
	val pivotValidL: BooleanArray? = null,
	val pivotValidR: BooleanArray? = null,
	val nonSeatedLW: FloatArray? = null,
	val nonSeatedRW: FloatArray? = null,
	val chestSagGuardW: FloatArray? = null,
	val lyingOnlyClip: Boolean = false,
	val anchorScoreTs: FloatArray? = null,
	val standAnchorCleanUsedFallback: Boolean = false,
	val autoidReason: String = "",
	val autoidWithheldSamples: Int = 0,
	val autoidConfirmationMargin: Double = Double.NaN,
)

/** Stage R6 per-subsystem DenseWeight pose-space balancing output. */
internal class CalibV34SubsysBalance(
	val available: Boolean,
	val nValid: Int,
	val sumWS: Double,
	val nEff: Double,
	val wBal: FloatArray,
)

/** Stage R6 complete band-mask & 6-subsystem balance result. */
internal class CalibV34BalanceResult(
	val nGrid: Int,
	val dtS: Double,
	val bandMasks: Array<Array<ByteArray?>>, // [band 0..3][sensor 0..11] -> FLAG_FILT_OK|FLAG_OBSERVED|FLAG_DERIV_OBS
	val pairedMasks: Map<String, ByteArray>, // FLAG_OBSERVED | FLAG_DERIV_OBS
	val subsystems: Array<CalibV34SubsysBalance>, // 0..5 indexed by SUBSYS_*
)

/** Stage R7 72-bin S^1 coarse heading search & excitation output. */
internal class CalibV34CoarseResult(
	val psiBody0Rad: Double,
	val phiInitRad: DoubleArray, // length 9
	val top2AltPhiRad: DoubleArray, // length 9
	val hasTop2Alt: BooleanArray, // length 9
	val globalExcited: Boolean,
	val travelM: Double,
	val turnDeg: Double,
	val localS2sObs: Boolean,
	val globalRoomYawObs: Boolean,
	val standAgreeDeg: Double,
)

/** Stage R10 channel-isolated bad-segment & slip exclusion masks (empty = all clean). */
internal class CalibV34SegmentMask(
	val masks: Map<String, BooleanArray> = emptyMap(),
) {
	fun isEmpty(): Boolean = masks.isEmpty()
	fun get(key: String): BooleanArray? = masks[key]
}

/** P8 3D SO(3) leg-pair dynamic evaluation & static solve output. */
internal class CalibV34P8PairEval(
	val available: Boolean,
	val side: Int, // 0 = left, 1 = right
	val obsDyn: Double,
	val velEff: Double,
	val planeEff: Double,
	val devR11C25: Double,
	val rssR11: Double,
	val effN: Double,
	val hDyn6x6: DoubleArray? = null, // 36 doubles row-major when computeHessian=true
)

internal class CalibV34P8SlotMount(
	val imuSlot: Int,
	val alphaRad: Double,
	val dxRad: Double,
	val dzRad: Double,
	val mMat3: DoubleArray, // 9 doubles row-major
)

internal class CalibV34P8Result(
	val slots: Map<Int, CalibV34P8SlotMount>,
	val leftObsDyn: Double,
	val rightObsDyn: Double,
	val standSBi: Double,
	val n50Hz: Int,
)

/** Stage R8 Pass-1 10 Hz knee hinge offset result per side (`knee_solver.py`). */
internal class CalibV34KneeSide(
	val available: Boolean,
	val uThBoard: DoubleArray,
	val uAnBoard: DoubleArray,
	val dphiRad: Double,
	val nUsed: Int,
	val rmsMps2: Double,
)

/** Combined left/right knee hinge offset result (`knee_solver.py`). */
internal class CalibV34KneeResult(
	val left: CalibV34KneeSide,
	val right: CalibV34KneeSide,
)

/** Lower-body stages 0-5 lock state and solved parameters handed to R8 and R12. */
internal class CalibV34LowerBodyLocks(
	val available: Boolean = false,
	val mountLocked: Boolean = false,
	val hipsWidthLocked: Boolean = false,
	val upperLegLocked: Boolean = false,
	val lowerLegLocked: Boolean = false,
	val stage0L: Boolean = false,
	val stage0R: Boolean = false,
	val stage1L: Boolean = false,
	val stage1R: Boolean = false,
	val stage2L: Boolean = false,
	val stage2R: Boolean = false,
	val stage3: Boolean = false,
	val stage4: Boolean = false,
	val stage5: Boolean = false,
	val lockedSlots: IntArray = IntArray(0),
	val lockedYawSlots: IntArray = IntArray(0),
	val lockedEdges: List<Pair<Int, Int>> = emptyList(),
	val hipsWidthM: Double = Double.NaN,
	val upperLegM: Double = Double.NaN,
	val lowerLegRotM: Double = Double.NaN,
	val uMidPelvM: DoubleArray? = null,
	val uMidBoardM: DoubleArray? = null,
	val mHip: DoubleArray? = null,
	val dphiRelRad: DoubleArray? = null,
	val uEdgesBoard: Map<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>> = emptyMap(),
	val obsReasons: Map<String, String> = emptyMap(),
	val turnThrDps: Double = Double.NaN,
)

/** Post-R11 floor sensitivity and leave-one-out bout check result (`floor_sensitivity.py`). */
internal class CalibV34FloorSensitivity(
	val checked: Boolean = false,
	val rawYFloorCm: Double = Double.NaN,
	val sigmaFloorCm: Double = Double.NaN,
	val drSpreadCm: Double = Double.NaN,
	val looMaxAbsFloorCm: Double = Double.NaN,
	val looTriggered: Boolean = false,
	val uncertainTriggered: Boolean = false,
	val floorStatus: String = "",
	val floorHeightWarning: Boolean = false,
	val suggestedFloorOffsetM: Double? = null,
	val part2Checked: Boolean = false,
	val part3Checked: Boolean = false,
)

/** Compact per-channel residual series exported by R8 for R10 bout scoring & SVF yaw-slip. */
internal class CalibV34ChannelResidual(
	val name: String,
	val nSamples: Int,
	val dim: Int,
	val timeIdx: IntArray, // grid indices into 100 Hz grid
	val res: FloatArray, // nSamples * dim
	val weight: FloatArray, // nSamples
	val driveMps2: FloatArray? = null, // length nSamples, non-null on SVF_* channels
	val sigma: FloatArray? = null, // optional per-sample sigma
)

/** R8 body Hessian & index map exported to R12 for decoupled Fisher observability. */
internal class CalibV34BodyHessian(
	val nParams: Int,
	val activeImus: IntArray,
	val psi0Idx: Int,
	val phiColByImu: IntArray, // length 9, -1 if inactive
	val dyColByImu: IntArray, // length 9, -1 if inactive
	val dxzColByImu: IntArray, // length 9, -1 if inactive (dx at col, dz at col+1)
	val pinnedMask: BooleanArray, // length nParams
	val hData: DoubleArray, // nParams * nParams (excluding legacy R6_KNEE; P8 H_emb added by R12)
	val hPrior: DoubleArray, // nParams * nParams
	val hDynOnly: DoubleArray, // nParams * nParams (SVF + dynamic terms for sigmaGlobalDeg)
	val s2Eff: Double,
	val bonesStart: Int = -1,
	val yFloorIdx: Int = -1,
	val lockCalBones: Boolean = false,
	val uHipLThCol: Int = -1,
	val uHipRThCol: Int = -1,
)

/** Stage R8 decoupled body+legs NLLS solve output. */
internal class CalibV34BodyResult(
	val mode: String, // "fts" or "auto_mount"
	val activeImus: IntArray,
	val psiBody0Rad: Double,
	val phiRad: DoubleArray, // length 9
	val dyRad: DoubleArray, // length 9
	val dxRad: DoubleArray, // length 9
	val dzRad: DoubleArray, // length 9
	val uRt: Array<DoubleArray>, // 9 x 3
	val uB: Array<DoubleArray>, // 9 x 3
	val bonesM: DoubleArray, // length 13 (BONE_*)
	val footShiftM: Double,
	val hAnkM: Double,
	val eyeHeightM: Double,
	val yFloorM: Double,
	val rawYFloorM: Double,
	val floorStatus: String, // "FLOOR_OK", "FLOOR_HEIGHT_SUSPECT", "LOCKED_AM"
	val hcYawObs: Boolean,
	val hcYawInfo: Double,
	val driftMode: String, // "linear", "spline_t0", "zero"
	val knotT: DoubleArray,
	val driftCoeffs: Array<DoubleArray>, // 9 x nFreeK
	val driftActive: BooleanArray, // length 9
	val driftMaxSpanDeg: DoubleArray, // length 9
	val driftGateHRatio: DoubleArray, // length 9
	val driftGateDc: DoubleArray, // length 9
	val driftGateEstSpanDeg: DoubleArray, // length 9
	val rStand: Array<DoubleArray>, // 9 x 9
	val p8Result: CalibV34P8Result?,
	var channelResiduals: Map<String, CalibV34ChannelResidual> = emptyMap(),
	val nfev: Int = 0,
	val wallS: Double = 0.0,
	val endDriftRad: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val w6t: Double = 0.0,
	val footSlideOldCm: Double = 0.0,
	val footSlideNewCm: Double = 0.0,
	val chi2PerDof: Double = 1.0,
	val r8HeadTauMode: String = "head_r8",
	val r8HcTauS: Double = 0.0,
	val r8R1TauS: Double = 0.0,
	val kneeResult: CalibV34KneeResult? = null,
	val lowerBodyLocks: CalibV34LowerBodyLocks? = null,
	val deep25pSoleYCm: Double = Double.NaN,
	var floorSensitivity: CalibV34FloorSensitivity? = null,
	val suggestedFloorOffsetM: Double? = null,
	val floorHeightWarning: Boolean = false,
	val lyingOnlyClip: Boolean = false,
	val imuYBiasMps2: DoubleArray = DoubleArray(CalibV34Contracts.NUM_IMU),
	val rStandI0: Int = -1,
	val rStandAnchorSource: String = "stand_anchor",
	val rStandChestYawIdx: Int = -1,
)

/** Shoulder inertia bilateral width observation (`shoulder_inertia.py`). */
internal class CalibV34ShoulderWidthObs(
	val widthM: Double,
	val sigmaM: Double,
	val snr: Double,
	val nBlocks: Int,
	val source: String,
)

/** Shoulder inertia per-side upper-arm length observation (`shoulder_inertia.py`). */
internal class CalibV34ShoulderLuaObs(
	val lUaM: Double,
	val lUaStdM: Double,
	val lUaRawStdM: Double,
	val lAxialM: Double,
)

/** Shoulder inertia observation summary handed from `shoulder_inertia.py` port to R9. */
internal class CalibV34ShoulderEvidence(
	val available: Boolean = false,
	val bilateralWidth: CalibV34ShoulderWidthObs? = null,
	val lUaObsL: CalibV34ShoulderLuaObs? = null,
	val lUaObsR: CalibV34ShoulderLuaObs? = null,
	val scurveObsValid: Boolean = false,
	val scurveParams: DoubleArray? = null,
	val scurveCovFlat: DoubleArray? = null,
)

/** Forearm articulation evidence gate from Stage R9. */
internal data class CalibV34ForearmEvidence(
	val ok: Boolean,
	val reason: String,
	val radiusSpreadM2: Double = Double.NaN,
	val shoulderSpreadM2: Double = Double.NaN,
	val measuredM2: Double = Double.NaN,
	val predictedM2: Double = Double.NaN,
	val closureM2: Double = Double.NaN,
	val transferM2: Double = Double.NaN,
)

/** Stage R9 single-arm solve output (`side`: 0=L, 1=R). */
internal class CalibV34ArmSingleResult(
	val side: Int,
	val imuSlot: Int, // IMU_L_UA or IMU_R_UA
	val solved: Boolean,
	val mode: String,
	val reason: String,
	val phiRad: Double,
	val dyRad: Double,
	val dxRad: Double,
	val dzRad: Double,
	val uB: DoubleArray, // 3
	val uRt: DoubleArray, // 3
	val lUaM: Double,
	val kSta: Double,
	val dCtrlElbow: DoubleArray, // 3
	val driftMode: String,
	val knotT: DoubleArray,
	val driftCoeffs: DoubleArray,
	val driftActive: Boolean,
	val driftMaxSpanDeg: Double,
	val chaFisherRatio: Double,
	val chaDc: Double,
	val el3dRmsM: Double,
	val condNumber: Double,
	val svMin: Double,
	val ridgeGated: Boolean,
	val localSigmaDeg: Double,
	val localGamma: Double,
	val hPoseFlat: DoubleArray? = null,
	val nfev: Int = 0,
	val wallS: Double = 0.0,
	val shouldersWidthM: Double = 0.0,
	val shouldersDistanceM: Double = 0.0,
	val endDriftRad: Double = 0.0,
	val usedVarproGrip: Boolean = true,
	val bentElbowOk: Boolean = false,
	val nCleanGeom: Int = 0,
	val armRmsM: Double = Double.NaN,
	val shouldersWidthSource: String = "",
	val shouldersWidthStatus: String = "",
	val c1cCalmHangUsed: Boolean = false,
	val ctrlFaultFlagged: Int = 0,
	val r9ChestYawInfo: Double = 0.0,
	val rStandUa: DoubleArray? = null,
	val available: Boolean = solved,
	val forearmEvidence: CalibV34ForearmEvidence? = null,
	val rStandUaYawReferenceIdx: Int = -1,
)

/** Stage R9 decoupled L/R arms output. */
internal class CalibV34ArmsResult(
	val left: CalibV34ArmSingleResult,
	val right: CalibV34ArmSingleResult,
	val shoulderEvidence: CalibV34ShoulderEvidence? = null,
	val shouldersWidthSource: String = "",
	val shouldersWidthStatus: String = "",
) {
	fun bySide(side: Int): CalibV34ArmSingleResult = if (side == 0) left else right
}

/** Stage R10 slip event descriptor. */
internal data class CalibV34SlipEvent(
	val kind: String, // "svf_yaw" or "gpcb_tilt"
	val imuSlot: Int,
	val splitTimeS: Double,
	val stepDeg: Double,
	val snrOrGlr: Double,
	val maskSide: String, // "pre" or "post"
	val maskKeys: Array<String> = emptyArray(),
	val endTimeS: Double = Double.NaN,
)

/** Stage R10 bad-segment & physical slip rejection output. */
internal class CalibV34RejectResult(
	val rejectedBouts: IntArray,
	val cusumSlips: List<CalibV34SlipEvent>,
	val gpcbSlips: List<CalibV34SlipEvent>,
	val segmentMask: CalibV34SegmentMask,
	val resolvedR8: Boolean,
	val resolvedR9: Boolean,
	val r8Out: CalibV34BodyResult,
	val r9Out: CalibV34ArmsResult,
	val gpcbBursts: List<CalibV34SlipEvent> = emptyList(),
	val magSteps: List<CalibV34SlipEvent> = emptyList(),
	val verticalHmdWarps: List<CalibV34SlipEvent> = emptyList(),
	val attachmentStaleAtEnd: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU),
	val slipWarnings: List<String> = emptyList(),
)

/** Stage R11 180-deg flip basin check & escape output. */
internal class CalibV34FlipResult(
	val nEscapes: Int,
	val escapedSlots: IntArray,
	val z2AmbiguousSlots: IntArray,
	val r8Out: CalibV34BodyResult,
	val r9Out: CalibV34ArmsResult,
)

/** Stage R12 per-edge strap normal-equation summary for saved-strap Rao fit verification. */
internal class CalibV34StrapEdgeEq(
	val v34Key: String,
	val pSlot: Int,
	val cSlot: Int,
	val gEff: DoubleArray,
	val bRaw: DoubleArray,
	val y2: Double,
	val wSum: Double,
	val nEff: Double,
	val inflEdge: Double,
	val uSolved: DoubleArray,
	val gamma: Double,
	val minCompGamma: Double,
	val raoZ: Double,
	val kappaEdge: Double = 1.0,
	val sandwichInfl: Double = 1.0,
)

/** Stage R12 Band-2 4.2 Hz strap polish & decoupled Fisher observability export. */
internal class CalibV34ObsResult(
	val uBPolished: Array<DoubleArray>, // 9 x 3
	val raoZ: DoubleArray, // length 9
	val localSigmaDeg: DoubleArray, // length 9
	val localGamma: DoubleArray, // length 9
	val localObs: BooleanArray, // length 9
	val localObsCount: Int,
	val sigmaGlobalDeg: Double,
	val globalHeadingStatus: String, // "OBSERVED" or "PROVISIONAL_HOLD"
	val psiBody0ExportRad: Double,
	val phiExportRad: DoubleArray, // length 9
	val rRightExport: Array<DoubleArray>, // 9 x 9
	val tauLockedZero: Boolean,
	val strapWarmStart: Map<String, DoubleArray>,
	val edgeEqs: Map<String, CalibV34StrapEdgeEq> = emptyMap(),
	val boneSigmaM: DoubleArray = DoubleArray(CalibV34Contracts.NUM_BONES),
	val boneGamma: DoubleArray = DoubleArray(CalibV34Contracts.NUM_BONES),
	val eyeHeightSigmaM: Double = 0.0,
	val eyeHeightGamma: Double = 0.0,
	val yFloorSigmaM: Double = 0.0,
	val zFloor: Double = 0.0,
	val lockedLowerBodyEdges: Set<String> = emptySet(),
	val hipSocketYawInfo: Double = 0.0,
	val r9ChestYawInfoTotal: Double = 0.0,
	val attachmentStaleAtEnd: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU),
	val slipWarnings: List<String> = emptyList(),
	val floorSensitivity: CalibV34FloorSensitivity? = null,
	val deep25pSoleYCm: Double = Double.NaN,
	val strapStatusByEdge: Map<String, String> = emptyMap(),
)

/** End-to-end R1..R12 pipeline configuration. */
internal data class CalibV34Config(
	val calibratedBonesM: DoubleArray? = null, // null -> FTS; non-null -> Auto-Mount
	val calibratedFootShiftM: Double? = null,
	val calibratedHAnkM: Double? = null,
	val priorStrapsM: Map<String, DoubleArray>? = null,
	val scaleSource: String = "none",
	val runAutoid: Boolean = true,
	val runR10: Boolean = true,
	val runR11: Boolean = true,
	val runR12: Boolean = true,
	val useOpenVrPoseLeadTau: Boolean = false,
	val standAnchorOverride: UnifiedCalibrationSolver.StandAnchorInput? = null,
	val r8DriftShortMaxS: Double = 150.0,
	val r8DriftRatePriorDpm: Double = 1.5,
	val r9DriftShortMaxS: Double = 150.0,
	val r9DriftRatePriorDpm: Double = 1.5,
	val yFloorHintM: Double = 0.0,
	val blindUnassignedMode: Boolean = false,
	val polarityMode: String = "auto",
	val priorPolarityO24Idx: IntArray? = null,
	val priorPolarityQuarantinedMask: Int = 0,
	val handOffsetY: Double = 0.035,
	val handOffsetZ: Double = 0.13,
	val headOpticalLeadMode: String = "head_r8",
	val useShoulderInertia: Boolean = true,
	val c1bExcludeCtrlGlides: Boolean = true,
	val c1cCalmHangRStandUa: Boolean = true,
	val c1cSharedYaw: Boolean = true,
	val enableLowerBodySolver: Boolean = true,
	val enableVerticalAccelBias: Boolean = true,
	val enableFloorSensitivity: Boolean = true,
)

/** End-to-end R1..R12 pipeline output. */
internal class CalibV34PipelineResult(
	val recordingId: String,
	val polarity: CalibV34PolarityResult,
	val regimes: CalibV34RegimesResult,
	val balance: CalibV34BalanceResult,
	val coarse: CalibV34CoarseResult,
	val r8Initial: CalibV34BodyResult,
	val r9Initial: CalibV34ArmsResult,
	val r10: CalibV34RejectResult?,
	val r11: CalibV34FlipResult?,
	val r12: CalibV34ObsResult?,
	val r8Final: CalibV34BodyResult,
	val r9Final: CalibV34ArmsResult,
	val totalWallS: Double,
)

/**
 * Streaming `.slimebin` (`SLIMEHR1` 776 B / `SLIMEHR2` 884 B) reader implementing
 * [CalibV34RawSensorSource] in `64 KiB` disk chunks so multi-minute captures (`447 s`, `792 s`)
 * never allocate the whole file in heap under `-Xmx128M`.
 */
internal class CalibV34SlimebinSource(
	private val binFile: File,
	private val isImuBySlot: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU) { true },
	private val hasAccBySlot: BooleanArray = BooleanArray(CalibV34Contracts.NUM_IMU) { true },
) : CalibV34RawSensorSource {

	companion object {
		private const val HEADER_BYTES = 32
		private const val REC_BYTES_V1 = 776
		private const val REC_BYTES_V2 = 884
		private const val CHUNK_RECS = 64

		// SLIMEHR binary flag bits matching r1_loader.py
		private val SENSOR_UPDATE_BIT = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	}

	override val recordingId: String = binFile.nameWithoutExtension
	override val isSlimeHr2: Boolean
	override val nRaw: Int
	override val durationS: Double
	override val nativeHzMedian: Double

	private val recBytes: Int
	private val nano0: Long
	private var connectedMask: Int = -1

	/**
	 * Per-hand bitmask (bit 0 = L_HAND, bit 1 = R_HAND) classifying each hand stream as RAW OpenVR
	 * (+Z) by strict majority (`2 * optOvrCount > validCount`) over non-paused connected frames.
	 * Mixed per-frame toggling mid-capture is not re-normalized per frame.
	 */
	@Volatile
	var handRotRawOpenVrMask: Int = 0
		private set

	@Synchronized
	private fun updateHandRotRawOpenVrBit(bit: Int, isRaw: Boolean) {
		handRotRawOpenVrMask = if (isRaw) {
			handRotRawOpenVrMask or bit
		} else {
			handRotRawOpenVrMask and bit.inv()
		}
	}

	init {
		require(binFile.isFile) { "Missing slimebin: ${binFile.absolutePath}" }
		RandomAccessFile(binFile, "r").use { raf ->
			val hdr = ByteArray(HEADER_BYTES)
			raf.readFully(hdr)
			val hb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN)
			val magic = String(hdr, 0, 8, Charsets.US_ASCII)
			val ver = hb.getInt(8)
			val rb = hb.getInt(12)
			val nNat = hb.getInt(16)
			val nImu = hb.getInt(20)
			val nOut = hb.getInt(24)
			if (magic == "SLIMEHR1" && ver == 1 && rb == REC_BYTES_V1 && nNat == 3 && nImu == 9 && nOut == 7) {
				isSlimeHr2 = false
				recBytes = REC_BYTES_V1
			} else if (magic == "SLIMEHR2" && ver == 2 && rb == REC_BYTES_V2 && nNat == 3 && nImu == 9 && nOut == 7) {
				isSlimeHr2 = true
				recBytes = REC_BYTES_V2
			} else {
				error("Unsupported SLIMEHR header in ${binFile.name}: magic=$magic ver=$ver rb=$rb")
			}
			val len = raf.length()
			nRaw = ((len - HEADER_BYTES) / recBytes).toInt()
			require(nRaw > 0) { "Empty SLIMEHR file: ${binFile.name}" }
			val first8 = ByteArray(8)
			raf.seek(HEADER_BYTES.toLong())
			raf.readFully(first8)
			nano0 = ByteBuffer.wrap(first8).order(ByteOrder.LITTLE_ENDIAN).getLong(0)
			raf.seek(HEADER_BYTES.toLong() + (nRaw - 1).toLong() * recBytes)
			raf.readFully(first8)
			val nanoLast = ByteBuffer.wrap(first8).order(ByteOrder.LITTLE_ENDIAN).getLong(0)
			durationS = (nanoLast - nano0) * 1e-9

			// Sample up to 4096 consecutive dt values for median native Hz without full-file alloc
			val sampleN = min(nRaw, 4096)
			val dts = DoubleArray(if (sampleN >= 2) sampleN - 1 else 0)
			var dtCnt = 0
			var prevNano = nano0
			val buf = ByteArray(CHUNK_RECS * recBytes)
			val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
			raf.seek(HEADER_BYTES.toLong())
			var idx = 0
			while (idx < sampleN) {
				val take = min(CHUNK_RECS, sampleN - idx)
				raf.readFully(buf, 0, take * recBytes)
				for (k in 0 until take) {
					val nano = bb.getLong(k * recBytes)
					if (idx + k > 0) {
						val dt = (nano - prevNano) * 1e-9
						if (dt > 0.0) dts[dtCnt++] = dt
					}
					prevNano = nano
				}
				idx += take
			}
			nativeHzMedian = if (dtCnt > 0) {
				val med = IkMath.medianInPlace(dts, dtCnt)
				if (med > 0.0) 1.0 / med else 0.0
			} else {
				0.0
			}
		}
	}

	override fun maxConnectedSampleTimeS(): Double {
		var tMax = 0.0
		var connMask = 0
		var handValidL = 0
		var handValidR = 0
		var handOvrL = 0
		var handOvrR = 0
		RandomAccessFile(binFile, "r").use { raf ->
			val buf = ByteArray(CHUNK_RECS * recBytes)
			val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
			raf.seek(HEADER_BYTES.toLong())
			var idx = 0
			val natStride = if (isSlimeHr2) 56 else 32
			val imuBase = 24 + 3 * natStride
			val imuStride = if (isSlimeHr2) 52 else 48
			while (idx < nRaw) {
				val take = min(CHUNK_RECS, nRaw - idx)
				raf.readFully(buf, 0, take * recBytes)
				for (k in 0 until take) {
					val base = k * recBytes
					val flags = bb.getInt(base + 16)
					val pause = ((flags ushr 25) and 1) != 0
					if (pause) continue
					val tRec = (bb.getLong(base) - nano0) * 1e-9
					for (o in 0 until 3) {
						if (((flags ushr (12 + o)) and 1) != 0) {
							connMask = connMask or (1 shl o)
							if (isSlimeHr2 && o == 1) {
								handValidL++
								if (((flags ushr 27) and 1) != 0) handOvrL++
							} else if (isSlimeHr2 && o == 2) {
								handValidR++
								if (((flags ushr 28) and 1) != 0) handOvrR++
							}
							val age = bb.getFloat(base + 24 + o * natStride + (natStride - 4)).toDouble()
							if (age.isFinite() && age > -0.5) {
								val ts = tRec - age * 1e-3
								if (ts > tMax) tMax = ts
							}
						}
					}
					for (im in 0 until 9) {
						if (((flags ushr (15 + im)) and 1) != 0) {
							connMask = connMask or (1 shl (3 + im))
							val age = bb.getFloat(base + imuBase + im * imuStride + 44).toDouble()
							if (age.isFinite() && age > -0.5) {
								val ts = tRec - age * 1e-3
								if (ts > tMax) tMax = ts
							}
						}
					}
				}
				idx += take
			}
		}
		var rawOpenVrHandMask = 0
		if (handValidL > 0 && handOvrL.toLong() * 2L > handValidL.toLong()) rawOpenVrHandMask = rawOpenVrHandMask or 1
		if (handValidR > 0 && handOvrR.toLong() * 2L > handValidR.toLong()) rawOpenVrHandMask = rawOpenVrHandMask or 2
		connectedMask = connMask
		handRotRawOpenVrMask = rawOpenVrHandMask
		return tMax
	}

	override fun loadSensor(sensorIdx: Int): CalibV34RawSingleSensor? {
		if (connectedMask >= 0 && (connectedMask and (1 shl sensorIdx)) == 0) {
			return null
		}
		val isOpt = CalibV34Contracts.isOptical(sensorIdx)
		val imuSlot = CalibV34Contracts.sensorToImu(sensorIdx)
		val updBit = SENSOR_UPDATE_BIT[sensorIdx]
		val connBit = if (isOpt) 12 + sensorIdx else 15 + imuSlot

		val connected = BooleanArray(nRaw)
		val updated = BooleanArray(nRaw)
		val pause = BooleanArray(nRaw)
		val openVrActive = if (isOpt && isSlimeHr2) BooleanArray(nRaw) else null
		val ageMs = FloatArray(nRaw)
		val accelAgeMs = if (!isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val tSampleS = DoubleArray(nRaw)
		val tSampleAccS = if (!isOpt && isSlimeHr2) DoubleArray(nRaw) else tSampleS
		val qx = FloatArray(nRaw)
		val qy = FloatArray(nRaw)
		val qz = FloatArray(nRaw)
		val qw = FloatArray(nRaw)
		val vx = FloatArray(nRaw)
		val vy = FloatArray(nRaw)
		val vz = FloatArray(nRaw)
		val lvx = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val lvy = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val lvz = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val avx = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val avy = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null
		val avz = if (isOpt && isSlimeHr2) FloatArray(nRaw) else null

		val natStride = if (isSlimeHr2) 56 else 32
		val imuBase = 24 + 3 * natStride
		val imuStride = if (isSlimeHr2) 52 else 48
		var handValidCount = 0
		var handOvrCount = 0

		RandomAccessFile(binFile, "r").use { raf ->
			val buf = ByteArray(CHUNK_RECS * recBytes)
			val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
			raf.seek(HEADER_BYTES.toLong())
			var idx = 0
			while (idx < nRaw) {
				val take = min(CHUNK_RECS, nRaw - idx)
				raf.readFully(buf, 0, take * recBytes)
				for (k in 0 until take) {
					val r = idx + k
					val base = k * recBytes
					val tRec = (bb.getLong(base) - nano0) * 1e-9
					val flags = bb.getInt(base + 16)
					pause[r] = ((flags ushr 25) and 1) != 0
					connected[r] = ((flags ushr connBit) and 1) != 0
					updated[r] = ((flags ushr updBit) and 1) != 0

					if (isOpt) {
						val off = base + 24 + sensorIdx * natStride
						vx[r] = bb.getFloat(off)
						vy[r] = bb.getFloat(off + 4)
						vz[r] = bb.getFloat(off + 8)
						qx[r] = bb.getFloat(off + 12)
						qy[r] = bb.getFloat(off + 16)
						qz[r] = bb.getFloat(off + 20)
						qw[r] = bb.getFloat(off + 24)
						val a = if (isSlimeHr2) {
							lvx!![r] = bb.getFloat(off + 28)
							lvy!![r] = bb.getFloat(off + 32)
							lvz!![r] = bb.getFloat(off + 36)
							avx!![r] = bb.getFloat(off + 40)
							avy!![r] = bb.getFloat(off + 44)
							avz!![r] = bb.getFloat(off + 48)
							val isOvr = ((flags ushr (26 + sensorIdx)) and 1) != 0
							openVrActive!![r] = isOvr
							if (!pause[r] && connected[r] && sensorIdx in 1..2) {
								handValidCount++
								if (isOvr) handOvrCount++
							}
							bb.getFloat(off + 52)
						} else {
							bb.getFloat(off + 28)
						}
						ageMs[r] = a
						tSampleS[r] = if (a.isFinite() && a > -0.5f) tRec - a.toDouble() * 1e-3 else Double.NaN
					} else {
						val off = base + imuBase + imuSlot * imuStride
						qx[r] = bb.getFloat(off)
						qy[r] = bb.getFloat(off + 4)
						qz[r] = bb.getFloat(off + 8)
						qw[r] = bb.getFloat(off + 12)
						// skip adj_rot (16 bytes at off+16..off+31)
						vx[r] = bb.getFloat(off + 32)
						vy[r] = bb.getFloat(off + 36)
						vz[r] = bb.getFloat(off + 40)
						val a = bb.getFloat(off + 44)
						ageMs[r] = a
						tSampleS[r] = if (a.isFinite() && a > -0.5f) tRec - a.toDouble() * 1e-3 else Double.NaN
						if (isSlimeHr2) {
							val aa = bb.getFloat(off + 48)
							accelAgeMs!![r] = aa
							tSampleAccS[r] = if (aa.isFinite() && aa > -0.5f) tRec - aa.toDouble() * 1e-3 else Double.NaN
						}
					}
				}
				idx += take
			}
		}
		if (isSlimeHr2 && sensorIdx in 1..2) {
			val bit = 1 shl (sensorIdx - 1)
			updateHandRotRawOpenVrBit(bit, handValidCount > 0 && handOvrCount.toLong() * 2L > handValidCount.toLong())
		}

		return CalibV34RawSingleSensor(
			sensorIdx = sensorIdx,
			isOptical = isOpt,
			isImu = if (isOpt) false else isImuBySlot[imuSlot],
			hasAcceleration = if (isOpt) false else hasAccBySlot[imuSlot],
			isSlimeHr2 = isSlimeHr2,
			nRaw = nRaw,
			connected = connected,
			updated = updated,
			pauseTracking = pause,
			openVrActive = openVrActive,
			ageMs = ageMs,
			accelAgeMs = accelAgeMs,
			tSampleS = tSampleS,
			tSampleAccS = tSampleAccS,
			qx = qx,
			qy = qy,
			qz = qz,
			qw = qw,
			vx = vx,
			vy = vy,
			vz = vz,
			linVelX = lvx,
			linVelY = lvy,
			linVelZ = lvz,
			angVelX = avx,
			angVelY = avy,
			angVelZ = avz,
		)
	}
}

/**
 * Streaming adapter exposing a live [CaptureInput] (`IkCaptureBuffer`) as a
 * [CalibV34RawSensorSource] one sensor at a time for `-Xmx128M` safety.
 */
internal class CalibV34CaptureInputSource(
	private val input: CaptureInput,
	override val recordingId: String = "live_capture",
) : CalibV34RawSensorSource {

	override val isSlimeHr2: Boolean = false
	override val nRaw: Int = input.nFrames
	override val durationS: Double
	override val nativeHzMedian: Double

	val seedRawIdxForCanon: IntArray = IntArray(CalibV34Contracts.NUM_IMU) { -1 }

	private val kSlots: Int = input.kSlots
	private val t0: Double
	private val maxHmdNorm: Double

	init {
		// Rebase t0 to first finite timestamp
		var firstT = 0.0
		var foundFirst = false
		val nT = min(nRaw, input.tSec.size)
		for (r in 0 until nT) {
			val t = input.tSec[r]
			if (t.isFinite()) {
				firstT = t
				foundFirst = true
				break
			}
		}
		t0 = firstT

		var dur = 0.0
		if (foundFirst) {
			for (r in nT - 1 downTo 0) {
				val t = input.tSec[r]
				if (t.isFinite()) {
					dur = max(0.0, t - t0)
					break
				}
			}
		}
		durationS = dur

		// Median native Hz over up to 4096 consecutive positive dt values
		val sampleN = min(nT, 4096)
		val dts = DoubleArray(if (sampleN >= 2) sampleN - 1 else 0)
		var dtCnt = 0
		var prevT = Double.NaN
		for (r in 0 until sampleN) {
			val t = input.tSec[r]
			if (t.isFinite()) {
				if (prevT.isFinite()) {
					val dt = t - prevT
					if (dt > 0.0) dts[dtCnt++] = dt
				}
				prevT = t
			}
		}
		nativeHzMedian = if (dtCnt > 0) {
			val med = IkMath.medianInPlace(dts, dtCnt)
			if (med > 0.0) 1.0 / med else 0.0
		} else {
			0.0
		}

		// Map canonical IMU slots 0..8 -> raw buffer index (ignoring foot slots >= 9)
		val slotMap = input.slotMapping
		val kIn = if (slotMap != null) min(kSlots, slotMap.size) else min(kSlots, CalibV34Contracts.NUM_IMU)
		for (bi in 0 until kIn) {
			val canSlot = if (slotMap != null) slotMap[bi] else bi
			if (canSlot in 0 until CalibV34Contracts.NUM_IMU && seedRawIdxForCanon[canSlot] < 0) {
				seedRawIdxForCanon[canSlot] = bi
			}
		}

		// Zero-alloc max HMD norm scan to reject (0, 0, 0) uninitialized frames when maxHmdNorm > 0.25
		var maxNorm2 = 0.0
		val hp = input.hmdPos
		for (r in 0 until nRaw) {
			val b = r * 3
			if (b + 2 >= hp.size) break
			val x = hp[b].toDouble()
			val y = hp[b + 1].toDouble()
			val z = hp[b + 2].toDouble()
			if (x.isFinite() && y.isFinite() && z.isFinite()) {
				val n2 = x * x + y * y + z * z
				if (n2 > maxNorm2) maxNorm2 = n2
			}
		}
		maxHmdNorm = sqrt(maxNorm2)
	}

	private fun isSlotRawConnected(r: Int, bi: Int): Boolean {
		if (bi !in 0 until kSlots || bi >= 31) return false
		val cm = input.connMask
		val cBits = if (cm != null && r < cm.size) cm[r] else -1
		return (cBits and (1 shl bi)) != 0
	}

	private fun isSlotFresh(r: Int, bi: Int): Boolean {
		if (!isSlotRawConnected(r, bi)) return false
		val fm = input.freshMask
		val fBits = if (fm != null && r < fm.size) fm[r] else -1
		return (fBits and (1 shl bi)) != 0
	}

	private fun decodeAgeMs(v: Short): Float = if (v < 0) -1f else v.toInt() * 0.1f

	private fun isHmdPosValid(r: Int): Boolean {
		val b = r * 3
		val hp = input.hmdPos
		if (b + 2 >= hp.size) return false
		val x = hp[b].toDouble()
		val y = hp[b + 1].toDouble()
		val z = hp[b + 2].toDouble()
		if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return false
		return !(maxHmdNorm > 0.25 && abs(x) < 1e-6 && abs(y) < 1e-6 && abs(z) < 1e-6)
	}

	private fun isFiniteNonZeroQuat(qx: Float, qy: Float, qz: Float, qw: Float): Boolean {
		val x = qx.toDouble()
		val y = qy.toDouble()
		val z = qz.toDouble()
		val w = qw.toDouble()
		if (!x.isFinite() || !y.isFinite() || !z.isFinite() || !w.isFinite()) return false
		return x * x + y * y + z * z + w * w > 1e-12
	}

	override fun maxConnectedSampleTimeS(): Double {
		var tMax = 0.0
		val nT = min(nRaw, input.tSec.size)
		val headAge = input.headAge01Ms
		val hRot = input.hmdRot
		val hasL = input.hasHandL
		val posL = input.handPosL
		val ageL = input.handAge01MsL
		val hasR = input.hasHandR
		val posR = input.handPosR
		val ageR = input.handAge01MsR
		val imuAge = input.imuAge01Ms
		val qRaw = input.qRaw

		for (r in 0 until nT) {
			val tRaw = input.tSec[r]
			if (!tRaw.isFinite()) continue
			val tRec = tRaw - t0

			// S_HEAD
			val hrBase = r * 4
			if (isHmdPosValid(r) &&
				hrBase + 3 < hRot.size &&
				isFiniteNonZeroQuat(hRot[hrBase], hRot[hrBase + 1], hRot[hrBase + 2], hRot[hrBase + 3])
			) {
				val age = if (headAge != null && r < headAge.size) decodeAgeMs(headAge[r]) else 0f
				if (age > -0.5f) {
					val ts = tRec - age.toDouble() * 1e-3
					if (ts > tMax) tMax = ts
				}
			}

			// S_L_CTRL
			if (hasL != null && posL != null && r < hasL.size && hasL[r] && r * 3 + 2 < posL.size) {
				val b = r * 3
				if (posL[b].isFinite() && posL[b + 1].isFinite() && posL[b + 2].isFinite()) {
					val age = if (ageL != null && r < ageL.size) decodeAgeMs(ageL[r]) else 0f
					if (age > -0.5f) {
						val ts = tRec - age.toDouble() * 1e-3
						if (ts > tMax) tMax = ts
					}
				}
			}

			// S_R_CTRL
			if (hasR != null && posR != null && r < hasR.size && hasR[r] && r * 3 + 2 < posR.size) {
				val b = r * 3
				if (posR[b].isFinite() && posR[b + 1].isFinite() && posR[b + 2].isFinite()) {
					val age = if (ageR != null && r < ageR.size) decodeAgeMs(ageR[r]) else 0f
					if (age > -0.5f) {
						val ts = tRec - age.toDouble() * 1e-3
						if (ts > tMax) tMax = ts
					}
				}
			}

			// Mapped IMUs 0..8
			for (canon in 0 until CalibV34Contracts.NUM_IMU) {
				val bi = seedRawIdxForCanon[canon]
				if (bi < 0 || !isSlotFresh(r, bi)) continue
				val qb = (r * kSlots + bi) * 4
				if (qb + 3 < qRaw.size && isFiniteNonZeroQuat(qRaw[qb], qRaw[qb + 1], qRaw[qb + 2], qRaw[qb + 3])) {
					val slotOff = r * kSlots + bi
					val age = if (imuAge != null && slotOff < imuAge.size) decodeAgeMs(imuAge[slotOff]) else 0f
					if (age > -0.5f) {
						val ts = tRec - age.toDouble() * 1e-3
						if (ts > tMax) tMax = ts
					}
				}
			}
		}
		return tMax
	}

	override fun loadSensor(sensorIdx: Int): CalibV34RawSingleSensor? {
		if (nRaw <= 0) return null
		return when (sensorIdx) {
			CalibV34Contracts.S_HEAD -> loadHeadSensor()

			CalibV34Contracts.S_L_CTRL -> loadHandSensor(sensorIdx, isLeft = true)

			CalibV34Contracts.S_R_CTRL -> loadHandSensor(sensorIdx, isLeft = false)

			else -> {
				val canon = CalibV34Contracts.sensorToImu(sensorIdx)
				if (canon in 0 until CalibV34Contracts.NUM_IMU) {
					loadImuSensor(sensorIdx, canon)
				} else {
					null
				}
			}
		}
	}

	private fun loadHeadSensor(): CalibV34RawSingleSensor? {
		val nT = min(nRaw, input.tSec.size)
		val headAge = input.headAge01Ms
		val hPos = input.hmdPos
		val hRot = input.hmdRot

		val connected = BooleanArray(nRaw)
		val updated = BooleanArray(nRaw)
		val ageMs = FloatArray(nRaw) { -1f }
		val tSampleS = DoubleArray(nRaw) { Double.NaN }
		val qx = FloatArray(nRaw)
		val qy = FloatArray(nRaw)
		val qz = FloatArray(nRaw)
		val qw = FloatArray(nRaw) { 1f }
		val vx = FloatArray(nRaw)
		val vy = FloatArray(nRaw)
		val vz = FloatArray(nRaw)

		var validCnt = 0
		for (r in 0 until nT) {
			val tRaw = input.tSec[r]
			val hrBase = r * 4
			val posOk = tRaw.isFinite() && isHmdPosValid(r)
			val rotOk = posOk &&
				hrBase + 3 < hRot.size &&
				isFiniteNonZeroQuat(hRot[hrBase], hRot[hrBase + 1], hRot[hrBase + 2], hRot[hrBase + 3])
			val age = if (!rotOk) {
				-1f
			} else if (headAge != null && r < headAge.size) {
				decodeAgeMs(headAge[r])
			} else {
				0f
			}
			if (rotOk && age > -0.5f) {
				val pb = r * 3
				connected[r] = true
				updated[r] = true
				ageMs[r] = age
				tSampleS[r] = (tRaw - t0) - age.toDouble() * 1e-3
				vx[r] = hPos[pb]
				vy[r] = hPos[pb + 1]
				vz[r] = hPos[pb + 2]
				qx[r] = hRot[hrBase]
				qy[r] = hRot[hrBase + 1]
				qz[r] = hRot[hrBase + 2]
				qw[r] = hRot[hrBase + 3]
				validCnt++
			}
		}
		if (validCnt == 0) return null

		return CalibV34RawSingleSensor(
			sensorIdx = CalibV34Contracts.S_HEAD,
			isOptical = true,
			isImu = false,
			hasAcceleration = false,
			isSlimeHr2 = false,
			nRaw = nRaw,
			connected = connected,
			updated = updated,
			pauseTracking = BooleanArray(nRaw),
			openVrActive = null,
			ageMs = ageMs,
			accelAgeMs = null,
			tSampleS = tSampleS,
			tSampleAccS = tSampleS,
			qx = qx,
			qy = qy,
			qz = qz,
			qw = qw,
			vx = vx,
			vy = vy,
			vz = vz,
		)
	}

	private fun loadHandSensor(sensorIdx: Int, isLeft: Boolean): CalibV34RawSingleSensor? {
		val hasHand = if (isLeft) input.hasHandL else input.hasHandR
		val handPos = if (isLeft) input.handPosL else input.handPosR
		if (hasHand == null || handPos == null) return null
		val hasHandRot = if (isLeft) input.hasHandRotL else input.hasHandRotR
		val handRot = if (isLeft) input.handRotL else input.handRotR
		val handAge = if (isLeft) input.handAge01MsL else input.handAge01MsR
		val nT = min(nRaw, min(input.tSec.size, hasHand.size))

		// Zero-alloc pre-check for at least 1 valid hand frame
		var anyValid = false
		for (r in 0 until nT) {
			if (!hasHand[r] || !input.tSec[r].isFinite()) continue
			val pb = r * 3
			if (pb + 2 >= handPos.size) break
			if (handPos[pb].isFinite() && handPos[pb + 1].isFinite() && handPos[pb + 2].isFinite()) {
				val age = if (handAge != null && r < handAge.size) decodeAgeMs(handAge[r]) else 0f
				if (age > -0.5f) {
					anyValid = true
					break
				}
			}
		}
		if (!anyValid) return null

		val connected = BooleanArray(nRaw)
		val updated = BooleanArray(nRaw)
		val ageMs = FloatArray(nRaw) { -1f }
		val tSampleS = DoubleArray(nRaw) { Double.NaN }
		val qx = FloatArray(nRaw)
		val qy = FloatArray(nRaw)
		val qz = FloatArray(nRaw)
		val qw = FloatArray(nRaw) { 1f }
		val vx = FloatArray(nRaw)
		val vy = FloatArray(nRaw)
		val vz = FloatArray(nRaw)
		var validRotCount = 0

		for (r in 0 until nT) {
			val tRaw = input.tSec[r]
			val pb = r * 3
			val posOk = hasHand[r] &&
				tRaw.isFinite() &&
				pb + 2 < handPos.size &&
				handPos[pb].isFinite() &&
				handPos[pb + 1].isFinite() &&
				handPos[pb + 2].isFinite()
			val age = if (!posOk) {
				-1f
			} else if (handAge != null && r < handAge.size) {
				decodeAgeMs(handAge[r])
			} else {
				0f
			}
			if (posOk && age > -0.5f) {
				connected[r] = true
				updated[r] = true
				ageMs[r] = age
				tSampleS[r] = (tRaw - t0) - age.toDouble() * 1e-3
				vx[r] = handPos[pb]
				vy[r] = handPos[pb + 1]
				vz[r] = handPos[pb + 2]
				if (hasHandRot != null &&
					handRot != null &&
					r < hasHandRot.size &&
					hasHandRot[r] &&
					r * 4 + 3 < handRot.size
				) {
					val rb = r * 4
					val rqx = handRot[rb]
					val rqy = handRot[rb + 1]
					val rqz = handRot[rb + 2]
					val rqw = handRot[rb + 3]
					val x = rqx.toDouble()
					val y = rqy.toDouble()
					val z = rqz.toDouble()
					val w = rqw.toDouble()
					if (x.isFinite() && y.isFinite() && z.isFinite() && w.isFinite()) {
						val qn = sqrt(x * x + y * y + z * z + w * w)
						if (qn in 0.5..1.5) {
							if (abs(qn - 1.0) > 1e-5) {
								val invN = 1.0 / qn
								qx[r] = (x * invN).toFloat()
								qy[r] = (y * invN).toFloat()
								qz[r] = (z * invN).toFloat()
								qw[r] = (w * invN).toFloat()
							} else {
								qx[r] = rqx
								qy[r] = rqy
								qz[r] = rqz
								qw[r] = rqw
							}
							validRotCount++
						}
					}
				}
			}
		}

		return CalibV34RawSingleSensor(
			sensorIdx = sensorIdx,
			isOptical = true,
			isImu = false,
			hasAcceleration = false,
			isSlimeHr2 = false,
			nRaw = nRaw,
			connected = connected,
			updated = updated,
			pauseTracking = BooleanArray(nRaw),
			openVrActive = null,
			ageMs = ageMs,
			accelAgeMs = null,
			tSampleS = tSampleS,
			tSampleAccS = tSampleS,
			qx = qx,
			qy = qy,
			qz = qz,
			qw = qw,
			vx = vx,
			vy = vy,
			vz = vz,
			hasRotation = validRotCount > 0,
		)
	}

	private fun loadImuSensor(sensorIdx: Int, canonSlot: Int): CalibV34RawSingleSensor? {
		val bi = seedRawIdxForCanon[canonSlot]
		if (bi < 0 || bi >= kSlots) return null
		val nT = min(nRaw, input.tSec.size)
		val qRaw = input.qRaw
		val aRaw = input.aRaw

		// Zero-alloc pre-check for at least 1 connected fresh valid IMU frame
		var anyConn = false
		for (r in 0 until nT) {
			if (!input.tSec[r].isFinite() || !isSlotFresh(r, bi)) continue
			val qb = (r * kSlots + bi) * 4
			if (qb + 3 < qRaw.size && isFiniteNonZeroQuat(qRaw[qb], qRaw[qb + 1], qRaw[qb + 2], qRaw[qb + 3])) {
				anyConn = true
				break
			}
		}
		if (!anyConn) return null

		val imuFlag = input.isImu?.getOrNull(bi) ?: true
		val accFlag = imuFlag && (input.hasAcceleration?.getOrNull(bi) ?: true)
		val imuAge = input.imuAge01Ms
		val accAgeSrc = input.imuAccelAge01Ms
		val hasIndepAccAge = accFlag && accAgeSrc != null

		val connected = BooleanArray(nRaw)
		val updated = BooleanArray(nRaw)
		val ageMs = FloatArray(nRaw) { -1f }
		val accelAgeMs = if (hasIndepAccAge) FloatArray(nRaw) { -1f } else null
		val tSampleS = DoubleArray(nRaw) { Double.NaN }
		val tSampleAccS = if (hasIndepAccAge) DoubleArray(nRaw) { Double.NaN } else tSampleS
		val qx = FloatArray(nRaw)
		val qy = FloatArray(nRaw)
		val qz = FloatArray(nRaw)
		val qw = FloatArray(nRaw) { 1f }
		val vx = FloatArray(nRaw)
		val vy = FloatArray(nRaw)
		val vz = FloatArray(nRaw)
		var finiteAccCount = 0
		var nonZeroAccCount = 0

		for (r in 0 until nT) {
			val tRaw = input.tSec[r]
			if (!tRaw.isFinite() || !isSlotRawConnected(r, bi)) continue
			val qb = (r * kSlots + bi) * 4
			if (qb + 3 >= qRaw.size) continue
			val rqx = qRaw[qb]
			val rqy = qRaw[qb + 1]
			val rqz = qRaw[qb + 2]
			val rqw = qRaw[qb + 3]
			if (!isFiniteNonZeroQuat(rqx, rqy, rqz, rqw)) continue

			val fresh = isSlotFresh(r, bi)
			connected[r] = true
			updated[r] = fresh
			qx[r] = rqx
			qy[r] = rqy
			qz[r] = rqz
			qw[r] = rqw

			val tRec = tRaw - t0
			val slotOff = r * kSlots + bi
			val aMsRaw = if (imuAge != null && slotOff < imuAge.size) decodeAgeMs(imuAge[slotOff]) else 0f
			val aMs = if (fresh) aMsRaw else max(100.0f, aMsRaw)
			ageMs[r] = aMs
			tSampleS[r] = if (aMs > -0.5f) tRec - aMs.toDouble() * 1e-3 else Double.NaN

			if (accFlag) {
				val ab = slotOff * 3
				if (ab + 2 < aRaw.size) {
					val ax = aRaw[ab]
					val ay = aRaw[ab + 1]
					val az = aRaw[ab + 2]
					vx[r] = ax
					vy[r] = ay
					vz[r] = az
					if (fresh && ax.isFinite() && ay.isFinite() && az.isFinite()) {
						finiteAccCount++
						if (abs(ax) + abs(ay) + abs(az) > 1e-7f) {
							nonZeroAccCount++
						}
					}
				} else {
					vx[r] = Float.NaN
					vy[r] = Float.NaN
					vz[r] = Float.NaN
				}
				if (accelAgeMs != null && accAgeSrc != null) {
					val aaMsRaw = if (slotOff < accAgeSrc.size) decodeAgeMs(accAgeSrc[slotOff]) else -1f
					val aaMs = if (fresh) aaMsRaw else max(100.0f, aaMsRaw)
					accelAgeMs[r] = aaMs
					tSampleAccS[r] = if (aaMs > -0.5f) tRec - aaMs.toDouble() * 1e-3 else Double.NaN
				}
			}
		}

		val effectiveHasAcc = accFlag && finiteAccCount > 0 && nonZeroAccCount > 0

		return CalibV34RawSingleSensor(
			sensorIdx = sensorIdx,
			isOptical = false,
			isImu = imuFlag,
			hasAcceleration = effectiveHasAcc,
			isSlimeHr2 = false,
			nRaw = nRaw,
			connected = connected,
			updated = updated,
			pauseTracking = BooleanArray(nRaw),
			openVrActive = null,
			ageMs = ageMs,
			accelAgeMs = if (effectiveHasAcc) accelAgeMs else null,
			tSampleS = tSampleS,
			tSampleAccS = if (effectiveHasAcc) tSampleAccS else tSampleS,
			qx = qx,
			qy = qy,
			qz = qz,
			qw = qw,
			vx = vx,
			vy = vy,
			vz = vz,
		)
	}
}

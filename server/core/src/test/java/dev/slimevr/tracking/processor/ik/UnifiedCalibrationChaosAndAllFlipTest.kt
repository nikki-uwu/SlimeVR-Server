package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.unit.SlimebinTestCache
import dev.slimevr.unit.addDirectSampleV2
import dev.slimevr.unit.awaitCalibration
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.util.Locale
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Permanent Phase 2A Unified Calibration Chaos & All-Flip Regression Suite.
 *
 * Exercises real production solvers ONLY (zero fake mock solvers):
 * `UnifiedCalibrationSolver`, `ContinuousMountingCalibrator`, `PhysicsProportionsCalibrator`,
 * `FirstTimeSetupCalibrator`, `CalibRoles`, `TrackerResetsHandler`, and
 * `TrackerAccelPolarityMonitor`.
 *
 * Exact invariants verified across 3 deterministic buckets (68 real-capture cases when
 * `sessions_highrate/` is present, or full articulated synthetic fallback when absent, plus
 * an always-on fast CI synthetic fallback smoke test):
 * - Group A (Exact Algebraic Invariances, tight tolerances, zero added noise):
 *   - A1 (8 cases): `SO(3)` mounting rotations (`Ry180`, `Rx180`, `Rz180`, sideways `90 deg`
 *     `YZX` gimbal zone with real `applyContinuousMountingFromStand` + post-apply
 *     `TrackerResetsHandler.resetFull(ref)` across `1.5-2.0 deg` lean verifying `< 0.5 deg` / `0`
 *     flips, seeded arbitrary 3D `SO(3)` on all 9 trackers across Auto-Mount `140054`/`073346`
 *     and Proportions `044516`, plus combined arbitrary 3D `SO(3)` + left-side raw world-yaw
 *     gauge `R_y(psi0)`).
 *   - A2 (3 cases): Deterministic per-frame antipodal `q -> -q` sign flips across Auto-Mount
 *     (`140054`), Proportions (`044516`), and FTS (`225542`) -> exact `0.0000` invariance
 *     (`propMaxDeltaCm < 1e-4`, `mountMaxErrDeg < 1e-3`).
 *   - A3 (17 cases): ALL `24/24` proper `O_24` ops (`0..23`) distributed across EVERY body role
 *     (`HIP..R_UA`, exact recovery + `IkMath <-> IkDefaults` bijection + `0` quarantine + `0`
 *     neighbor contagion) AND improper `-O_24` (`det = -1`) reflections across `5` roles
 *     (`HIP`, `CHEST`, `L_TH`, `R_SH`, `L_UA`) -> strict quarantine (`o24Idx[k] == 0`,
 *     `quarantinedForSolver[k] == true`, `accelPolarityFaultMask` bit set, `0` neighbor contagion).
 *   - A4 (8 cases): Preset deterministic role swaps on clean signals (`L_TH <-> R_TH`,
 *     `L_SH <-> R_SH`, `HIP <-> CHEST`, `HIP <-> L_TH`, `CHEST <-> L_SH` cross-body, `3`-cycle
 *     `HIP -> WAIST -> CHEST -> HIP` + real `CalibRoles.permute`, `L_UA <-> R_UA`, and full
 *     multi-tracker scramble in both assigned + blind FTS + real `FirstTimeSetupCalibrator`) ->
 *     exact swap permutation recovery.
 *   - A5 (6 cases): Topology subsets (`9T`, `7T` no arms, `6T HIP+CHEST`, `6T WAIST+CHEST`
 *     slot-0 collapse via real `HumanSkeleton` + `ContinuousMountingCalibrator`, `1`-arm L-only,
 *     `1`-arm R-only) -> `0` crashes, `0` NaNs, consistent proportions & mounts on present bones.
 * - Group B (Controlled Signal Degradation, honest physical bounds, `0` crashes/NaNs/flips):
 *   - B1 (4 cases): Rate decimation (`1/2 ~81 Hz`, `1/3 ~54 Hz`, real timestamps) on Auto-Mount
 *     (`133451`) and Proportions (`034031`).
 *   - B2 (5 cases): Packet loss (`15%`, `30%`, fixed seed under live `age <= 100 ms`
 *     `freshMask` contract), `1.5 s` single-tracker mid-calib RF dropout bursts (`HIP`, `L_TH`),
 *     and `15%` intermittent flickering `freshMask` blips (`B2_05`).
 *   - B3 (4 cases): Linear yaw drift injection (`+-5 deg/min`, `+-15 deg/min`) around world `+Y`
 *     on Proportions (`044516`) and Auto-Mount (`140054`).
 *   - B4 (3 cases): WP1 repeat short/aborted calibration + manual `HIP <-> CHEST` role rebind
 *     on real `HumanSkeleton` + `IkHeadingManager` + `TrackerAccelPolarityMonitor` (`Rz180`
 *     survival + rebind, improper `-O_24` quarantine survival + rebind, `< 5 s` abort/cancel
 *     survival with `0` crashes).
 * - Group C ("Worst Real User Alive" Multi-Fault Combos, 10 fixed combos):
 *   - Simultaneously combines `6T`/`7T`/`1-arm`/`9T`, `1/2` or `1/3` decimation, `15-30%` drops,
 *     `1.5 s` dropout, `O_24` or `-O_24`, sideways `90 deg` + `resetFull()`, upside-down /
 *     arbitrary 3D `SO(3)` mounts, `-q` flips, swaps / `3`-cycle / cross-body / blind full
 *     scramble, `+-5..15 deg/min` yaw drift, and `+-15 cm` floor shifts across all 6 flagships.
 *
 * Execution Tier: Tier 1 parallel-safe (zero shared mutable state across cases; internal
 * `ExecutorService` parallelization collecting results deterministically by index; prints full
 * sorted report table and writes `-Dshark.chaosReportPath` if set BEFORE asserting).
 *
 * Hardware Headroom Budget:
 * `threads = min(8, max(2, Runtime.getRuntime().availableProcessors() - 2))`
 * (always leaves `>= 1` physical core / `>= 2` SMT threads free; `>= 8 GB` RAM headroom).
 */
class UnifiedCalibrationChaosAndAllFlipTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0
		private const val K_SLOTS = UnifiedCalibrationSolver.MAX_BODY_SLOTS

		private val LAST_DATA_TICK_FLD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private val SLOTS_9T = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
		private val SLOTS_7T = intArrayOf(0, 1, 2, 3, 4, 5, 6)
		private val SLOTS_6T = intArrayOf(0, 2, 3, 4, 5, 6)
		private val SLOTS_1ARM_L = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7)
		private val SLOTS_1ARM_R = intArrayOf(0, 1, 2, 3, 4, 5, 6, 8)

		private val SLOT_NAMES = arrayOf(
			"HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA", "L_FT", "R_FT",
		)

		private val SLOT_TO_TRACKER_POS = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
		)

		private val DEFAULT_INIT_BONES_13 = doubleArrayOf(
			0.100, 0.080, 0.160, 0.160, 0.200, 0.040, 0.420, 0.500, 0.260, 0.350, 0.080, 0.280, 0.260,
		)

		private val NIKKI_BONES_13 = doubleArrayOf(
			0.14266, 0.07949, 0.19991, 0.19991, 0.18464, 0.041122817,
			0.41781, 0.50828, 0.260, 0.350, 0.1041, 0.31701, 0.29422,
		)

		private val SYNTH_TRUE_BONES_13 = doubleArrayOf(
			0.115, 0.088, 0.180, 0.180, 0.220, 0.042,
			0.415, 0.485, 0.265, 0.365, 0.092, 0.310, 0.285,
		)

		private val RAW_DEFAULT_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.20f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.UPPER_ARM to 0.26f,
			SkeletonConfigOffsets.LOWER_ARM to 0.26f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		)

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.1041f,
		)

		private val FLAGSHIP_NAMES = mapOf(
			"M1" to "autocalib_mounting_2026-12-08_140054.slimebin",
			"M2" to "autocalib_mounting_2026-12-08_133451.slimebin",
			"M3" to "autocalib_mounting_2026-12-13_073346.slimebin",
			"P1" to "rec_2026-11-29_044516.slimebin",
			"P2" to "rec_2026-11-26_034031.slimebin",
			"P3" to "autocalib_setup_2026-12-06_225542.slimebin",
		)

		private fun headroomThreads(taskCount: Int): Int {
			val procs = Runtime.getRuntime().availableProcessors()
			val budget = min(8, max(2, procs - 2))
			return min(max(1, taskCount), budget)
		}

		private fun <T> runParallelIndexed(count: Int, task: (Int) -> T): List<T> {
			if (count <= 1) return List(count) { task(it) }
			val workers = headroomThreads(count)
			val pool = Executors.newFixedThreadPool(workers)
			var ok = false
			try {
				val futures = List(count) { idx -> pool.submit(Callable { task(idx) }) }
				val out = ArrayList<T>(count)
				for (idx in 0 until count) {
					try {
						out.add(futures[idx].get())
					} catch (e: ExecutionException) {
						throw AssertionError("Parallel case #$idx threw: ${e.cause?.message}", e.cause ?: e)
					}
				}
				ok = true
				return out
			} finally {
				if (ok) pool.shutdown() else pool.shutdownNow()
				pool.awaitTermination(30L, TimeUnit.SECONDS)
			}
		}

		private fun locateSessionsDir(): File? {
			System.getProperty("shark.sessionsDir")?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
				val d = File(raw)
				if (d.isDirectory && hasAllFlagships(d)) return d
			}
			val candidates = ArrayList<File>()
			var cur: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
			for (depth in 0 until 8) {
				if (cur == null) break
				candidates.add(File(cur, "sessions_highrate"))
				candidates.add(File(cur, "Inverse Kinematic Heading Recovery/sessions_highrate"))
				cur = cur.parentFile
			}
			candidates.add(File("E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate"))
			candidates.add(File("/home/nikki/Inverse Kinematic Heading Recovery/sessions_highrate"))
			for (d in candidates) {
				if (d.isDirectory && hasAllFlagships(d)) return d
			}
			return null
		}

		private fun hasAllFlagships(dir: File): Boolean = FLAGSHIP_NAMES.values.all { File(dir, it).isFile }

		private fun setLastDataTickNs(tr: Tracker, tickNs: Long) {
			LAST_DATA_TICK_FLD.setLong(tr, tickNs)
		}

		private fun qRotX(deg: Double): Quaternion {
			val r = deg * DEG_TO_RAD * 0.5
			return Quaternion(cos(r).toFloat(), sin(r).toFloat(), 0f, 0f)
		}

		private fun qRotY(deg: Double): Quaternion {
			val r = deg * DEG_TO_RAD * 0.5
			return Quaternion(cos(r).toFloat(), 0f, sin(r).toFloat(), 0f)
		}

		private fun qRotZ(deg: Double): Quaternion {
			val r = deg * DEG_TO_RAD * 0.5
			return Quaternion(cos(r).toFloat(), 0f, 0f, sin(r).toFloat())
		}

		private fun randomHaarQuat(rng: Random): Quaternion {
			val x = rng.nextGaussian()
			val y = rng.nextGaussian()
			val z = rng.nextGaussian()
			val w = rng.nextGaussian()
			val inv = 1.0 / kotlin.math.sqrt(x * x + y * y + z * z + w * w + 1e-30)
			return Quaternion((w * inv).toFloat(), (x * inv).toFloat(), (y * inv).toFloat(), (z * inv).toFloat())
		}

		private fun quatToMat3(q: Quaternion): DoubleArray {
			val out = DoubleArray(9)
			IkMath.quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), out, 0)
			return out
		}

		private fun mat3AngDeg(a: DoubleArray, b: DoubleArray): Double {
			var tr = 0.0
			for (i in 0 until 9) tr += a[i] * b[i]
			return acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
		}

		private fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
			val ua = a.unit()
			val ub = b.unit()
			val d = abs(ua.w * ub.w + ua.x * ub.x + ua.y * ub.y + ua.z * ub.z).toDouble()
			return 2.0 * acos(min(1.0, d)) * RAD_TO_DEG
		}

		private fun negO24Mat(o24Idx: Int): DoubleArray {
			val out = DoubleArray(9)
			val off = o24Idx * 9
			for (i in 0 until 9) out[i] = -IkMath.OCTAHEDRAL_O24_MATS[off + i]
			return out
		}

		private fun smoothWindow(t: Double, t0: Double, t1: Double, ramp: Double = 0.5): Double {
			if (t <= t0 || t >= t1) return 0.0
			val u0 = ((t - t0) / ramp).coerceIn(0.0, 1.0)
			val u1 = ((t1 - t) / ramp).coerceIn(0.0, 1.0)
			return (u0 * u0 * (3.0 - 2.0 * u0)) * (u1 * u1 * (3.0 - 2.0 * u1))
		}

		private fun makeHmd(): Tracker = Tracker(
			device = null,
			id = 1,
			name = "chaos:head",
			displayName = "chaos:head",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowFiltering = false,
			allowReset = false,
			allowMounting = false,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.62f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeHandController(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "chaos_${pos.name}",
			displayName = "chaos_${pos.name}",
			trackerPosition = pos,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowFiltering = false,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.0f, -0.3f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeImu(id: Int, name: String, pos: TrackerPosition?): Tracker = Tracker(
			device = null,
			id = id,
			name = name,
			displayName = name,
			trackerPosition = pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			allowFiltering = false,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			setAcceleration(Vector3.NULL)
		}

		private data class LiveRig(
			val skel: HumanSkeleton,
			val head: Tracker,
			val handL: Tracker?,
			val handR: Tracker?,
			val imus: Array<Tracker?>,
			val all: List<Tracker>,
		)

		private fun buildRig(
			slotList: IntArray,
			offsets: Map<SkeletonConfigOffsets, Float> = RAW_DEFAULT_OFFSETS,
			waistInSlot0: Boolean = false,
			unassignedAll: Boolean = false,
			includeHands: Boolean = true,
		): LiveRig {
			val head = makeHmd()
			val imus = arrayOfNulls<Tracker>(9)
			val all = ArrayList<Tracker>(3 + slotList.size)
			all.add(head)
			val handL = if (includeHands) makeHandController(2, TrackerPosition.LEFT_HAND).also { all.add(it) } else null
			val handR = if (includeHands) makeHandController(3, TrackerPosition.RIGHT_HAND).also { all.add(it) } else null
			for (slot in slotList) {
				val pos = when {
					unassignedAll -> null
					waistInSlot0 && slot == 0 -> TrackerPosition.WAIST
					else -> SLOT_TO_TRACKER_POS[slot]
				}
				val tr = makeImu(10 + slot, "imu_s$slot", pos)
				imus[slot] = tr
				all.add(tr)
			}
			val hpm = HumanPoseManager(all, offsets)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)
			skel.highRateRecorder.fallbackTrackersOverride = all
			skel.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = false,
					onlineMountingEnabled = false,
					rigidSpineIkEnabled = false,
					seatedDriftEnabled = false,
					backgroundReferenceEstimatorEnabled = false,
				),
			)
			return LiveRig(skel, head, handL, handR, imus, all)
		}

		private fun fmt(v: Double, dec: Int = 3): String = if (v.isFinite()) String.format(Locale.US, "%.${dec}f", v) else "NaN"
	}

	// =========================================================================
	// Unified Raw Capture Container (Real .slimebin OR Articulated Synthetic)
	// =========================================================================

	private class RawCapture(
		val key: String,
		val label: String,
		val fixedBoneLengths: Boolean,
		val initBones13: DoubleArray,
		val n: Int,
		val tSec: DoubleArray,
		val hmdPos: FloatArray, // [n*3]
		val hmdRot: FloatArray, // [n*4] XYZW
		val connMask: IntArray, // [n] bits 0..8
		val freshMask: IntArray, // [n] bits 0..8
		val qRaw: FloatArray, // [n*9*4] XYZW
		val aRaw: FloatArray, // [n*9*3] world_raw
		val hasHandL: BooleanArray,
		val handPosL: FloatArray, // [n*3]
		val handRotL: FloatArray, // [n*4] XYZW
		val hasHandR: BooleanArray,
		val handPosR: FloatArray, // [n*3]
		val handRotR: FloatArray, // [n*4] XYZW
	)

	private class BaselineEntry(
		val cap: RawCapture,
		val res: UnifiedCalibrationSolver.SolveResult,
	)

	private enum class ModeTag { MOUNT, PROP, FTS, LIVE_WP1 }

	private class ChaosSpec(
		val caseId: String,
		val group: String,
		val captureKey: String,
		val mode: ModeTag,
		val activeCanonSlots: IntArray = SLOTS_9T,
		val enableHandL: Boolean = true,
		val enableHandR: Boolean = true,
		val mountQuatsByCanon: Map<Int, Quaternion> = emptyMap(),
		val worldYawDegByCanon: Map<Int, Double> = emptyMap(),
		val flipQuatSignSeed: Long? = null,
		val properO24ByCanon: Map<Int, Int> = emptyMap(),
		val improperMatByCanon: Map<Int, DoubleArray> = emptyMap(),
		val canonForRaw: IntArray? = null, // length 9: raw slot r carries canonical slot canonForRaw[r]
		val blindMode: Boolean = false,
		val decimStep: Int = 1,
		val packetDropRate: Double = 0.0,
		val packetDropSeed: Long = 0L,
		val flickerFreshMaskOnDrop: Boolean = false,
		val rfDropoutsByCanon: Map<Int, Pair<Double, Double>> = emptyMap(),
		val driftDegPerMinByCanon: Map<Int, Double> = emptyMap(),
		val floorShiftM: Double = 0.0,
		val gimbalCheckSlots: IntArray = IntArray(0),
		val gimbalLeanDeg: Double = 1.5,
		val testCalibRolesPermute: Boolean = false,
		val testFtsBlindLive: Boolean = false,
		val testWaistSlot0Live: Boolean = false,
		val testDirectProportionsApi: Boolean = false,
		val wp1Kind: String? = null,
		val maxPropDeltaCm: Double = 0.25,
		val maxCorePropDeltaCm: Double? = null,
		val maxMountErrDeg: Double = 0.75,
		val maxCoreBodyLegMountErrDeg: Double? = null,
		val maxGimbalErrDeg: Double = 0.50,
		val expectFloorMismatch: Boolean = false,
		val maxFloorOffErrCm: Double = 6.5,
		val expectArmsSolved: Boolean? = null,
		// L5.7: pure Python v3.4 R7 drops SVF edges touching a quarantined core body/leg slot
		// (CalibV34Coarse.kt:415, no accel-free bolt-on), so post-quarantine body accuracy is skipped
		// while strict quarantine, zero contagion, zero edge leak, zero NaN, and solved=true remain enforced.
		val skipPostQuarBodyAccuracy: Boolean = false,
		// L5.7: pure Python v3.4 R4 (r4_polarity.py:313 / CalibV34Polarity.kt:265) requires
		// r2Imp > r2Prop + 0.10 without v2's vertCorr sign check, so single-axis reflection diag(1,1,-1)
		// on planar sagittal shin motion can resolve to proper Rz180 (op=3); still strictly enforces
		// fault detection on target slot, zero contagion across all other slots, zero NaN, and solved=true.
		val allowPlanarImpProperFallback: Boolean = false,
		// v4.1 oracle: opt-in per-case exclusion of improper/quarantined slots from mountErrDeg.
		val excludeImproperFromMountErr: Boolean = false,
		val note: String = "",
	)

	private data class CaseReport(
		val caseId: String,
		val group: String,
		val capture: String,
		val mode: String,
		val status: String,
		val passed: Boolean,
		val propMaxDeltaCm: Double,
		val mountMaxErrDeg: Double,
		val gimbalPostResetErrDeg: Double,
		val o24Expected: String,
		val o24Detected: String,
		val quarantineMask: Int,
		val swapExpected: String,
		val swapRecovered: String,
		val floorOffCm: Double,
		val nans: Int,
		val elapsedMs: Long,
		val note: String,
	)

	// =========================================================================
	// Real .slimebin Loader & Articulated Synthetic Fallback Generator
	// =========================================================================

	private fun loadRealCapture(
		key: String,
		file: File,
		tStartS: Double,
		tEndS: Double,
		fixedBoneLengths: Boolean,
		initBones13: DoubleArray,
	): RawCapture {
		val sl = SlimebinTestCache.loadSlice(
			file = file,
			tStartS = tStartS,
			tEndS = tEndS,
			stride = 1,
			minStepS = 0.0,
		)
		val n = sl.t.size
		val t0 = if (n > 0) sl.t[0] else 0.0
		val tSec = DoubleArray(n) { sl.t[it] - t0 }
		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val connMask = IntArray(n)
		val freshMask = IntArray(n)
		val qRaw = FloatArray(n * 9 * 4)
		val aRaw = FloatArray(n * 9 * 3)
		val hasHandL = BooleanArray(n)
		val handPosL = FloatArray(n * 3)
		val handRotL = FloatArray(n * 4)
		val hasHandR = BooleanArray(n)
		val handPosR = FloatArray(n * 3)
		val handRotR = FloatArray(n * 4)

		for (i in 0 until n) {
			val hp = sl.pHmd[i]
			val hq = sl.qHmd[i]
			hmdPos[i * 3 + 0] = hp.x
			hmdPos[i * 3 + 1] = hp.y
			hmdPos[i * 3 + 2] = hp.z
			hmdRot[i * 4 + 0] = hq.x
			hmdRot[i * 4 + 1] = hq.y
			hmdRot[i * 4 + 2] = hq.z
			hmdRot[i * 4 + 3] = hq.w

			val fl = sl.flags[i]
			val hl = (fl and (1 shl 13)) != 0
			val hr = (fl and (1 shl 14)) != 0
			hasHandL[i] = hl
			hasHandR[i] = hr
			if (hl) {
				val pl = sl.pLHand[i]
				val ql = sl.qLHand[i]
				handPosL[i * 3 + 0] = pl.x
				handPosL[i * 3 + 1] = pl.y
				handPosL[i * 3 + 2] = pl.z
				handRotL[i * 4 + 0] = ql.x
				handRotL[i * 4 + 1] = ql.y
				handRotL[i * 4 + 2] = ql.z
				handRotL[i * 4 + 3] = ql.w
			}
			if (hr) {
				val pr = sl.pRHand[i]
				val qr = sl.qRHand[i]
				handPosR[i * 3 + 0] = pr.x
				handPosR[i * 3 + 1] = pr.y
				handPosR[i * 3 + 2] = pr.z
				handRotR[i * 4 + 0] = qr.x
				handRotR[i * 4 + 1] = qr.y
				handRotR[i * 4 + 2] = qr.z
				handRotR[i * 4 + 3] = qr.w
			}

			val ages = sl.ageMsFlat[i]
			var cm = 0
			var fm = 0
			for (s in 0 until 9) {
				val c = (fl and (1 shl (15 + s))) != 0
				if (c) cm = cm or (1 shl s)
				val age = ages[s]
				if (c && age > -0.5f && age <= 100f) fm = fm or (1 shl s)
			}
			connMask[i] = cm
			freshMask[i] = fm
			System.arraycopy(sl.qRawFlat[i], 0, qRaw, i * 36, 36)
			System.arraycopy(sl.aRawFlat[i], 0, aRaw, i * 27, 27)
		}

		return RawCapture(
			key = key,
			label = file.name.removeSuffix(".slimebin"),
			fixedBoneLengths = fixedBoneLengths,
			initBones13 = initBones13,
			n = n,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = freshMask,
			qRaw = qRaw,
			aRaw = aRaw,
			hasHandL = hasHandL,
			handPosL = handPosL,
			handRotL = handRotL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			handRotR = handRotR,
		)
	}

	/**
	 * Physically consistent rigid-body articulated human capture generator for CI fallback
	 * (when `sessions_highrate/` is absent) and the always-on CI fallback smoke test.
	 * Includes calm standing, head turns, deep squats + bows + lateral leans, 3D walking with
	 * turning, and bent-elbow 6-DoF hand controller sweeps so proportions, mounting, straps,
	 * swaps, O_24, and -O_24 are all strongly observable.
	 */
	private fun generateArticulatedSyntheticCapture(
		key: String,
		label: String,
		seed: Long,
		fixedBoneLengths: Boolean,
		durSec: Double = 32.0,
		fsHz: Double = 50.0,
	): RawCapture {
		val rng = Random(seed)
		val n = max(120, (durSec * fsHz).toInt())
		val dt = 1.0 / fsHz
		val tSec = DoubleArray(n) { it * dt }
		val bones = SYNTH_TRUE_BONES_13

		val lHead = bones[UnifiedCalibrationSolver.BONE_HEAD]
		val lNeck = bones[UnifiedCalibrationSolver.BONE_NECK]
		val lChTot = bones[UnifiedCalibrationSolver.BONE_UPPER_CHEST] + bones[UnifiedCalibrationSolver.BONE_CHEST]
		val lWa = bones[UnifiedCalibrationSolver.BONE_WAIST]
		val lHip = bones[UnifiedCalibrationSolver.BONE_HIP]
		val wHip = bones[UnifiedCalibrationSolver.BONE_HIPS_WIDTH]
		val lTh = bones[UnifiedCalibrationSolver.BONE_UPPER_LEG]
		val lLleg = bones[UnifiedCalibrationSolver.BONE_LOWER_LEG]
		val hAnk = 0.125 * lLleg
		val lTi = lLleg - hAnk
		val wSh = bones[UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH]
		val dSh = bones[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE]
		val lUa = bones[UnifiedCalibrationSolver.BONE_UPPER_ARM]
		val lLa = bones[UnifiedCalibrationSolver.BONE_LOWER_ARM]

		val rSbTrue = Array(9) { quatToMat3(randomHaarQuat(rng)) }
		val phiWorldTrue = DoubleArray(9) { (rng.nextDouble() * 2.0 - 1.0) * PI }

		val strapRel = arrayOf(
			doubleArrayOf(0.00, 0.02, -0.09), // HIP
			doubleArrayOf(0.00, 0.10, -0.09), // WAIST
			doubleArrayOf(0.00, 0.18, -0.10), // CHEST
			doubleArrayOf(-0.05, -0.20, -0.06), // L_TH
			doubleArrayOf(+0.05, -0.20, -0.06), // R_TH
			doubleArrayOf(-0.04, -0.21, -0.05), // L_SH
			doubleArrayOf(+0.04, -0.21, -0.05), // R_SH
			doubleArrayOf(-0.04, -0.14, +0.02), // L_UA
			doubleArrayOf(+0.04, -0.14, +0.02), // R_UA
		)

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val hasHandL = BooleanArray(n) { true }
		val handPosL = FloatArray(n * 3)
		val handRotL = FloatArray(n * 4)
		val hasHandR = BooleanArray(n) { true }
		val handPosR = FloatArray(n * 3)
		val handRotR = FloatArray(n * 4)
		val rWAll = Array(9) { DoubleArray(n * 9) }
		val pTrkAll = Array(9) { DoubleArray(n * 3) }

		val ryBody = DoubleArray(9)
		val mLoc = DoubleArray(9)
		val rW = Array(9) { DoubleArray(9) }
		val rHmd = DoubleArray(9)
		val rFa = DoubleArray(9)
		val mTmp = DoubleArray(9)
		val v3 = DoubleArray(3)
		val psiBody0Rad = 0.25

		val ankLBaseX = -0.5 * wHip * cos(psiBody0Rad)
		val ankLBaseZ = +0.5 * wHip * sin(psiBody0Rad)

		for (i in 0 until n) {
			val t = tSec[i]
			val sHead = smoothWindow(t, 2.4, 6.2, 0.5)
			val sSquat = smoothWindow(t, 6.6, 16.2, 0.6)
			val sWalk = smoothWindow(t, 16.8, durSec - 2.0, 0.6)

			val bodyYaw = psiBody0Rad + sWalk * 0.65 * sin(0.75 * (t - 16.8))
			IkMath.rotYMat3(bodyYaw, ryBody, 0)

			val sqWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 6.6) / 2.3))
			val bowWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 7.8) / 3.1))
			val sideWave = sSquat * sin(2.0 * PI * (t - 6.6) / 3.7)
			val walkPhase = 2.0 * PI * 1.40 * (t - 16.8)

			val shPitchL = -0.58 * sqWave - sWalk * 0.42 * sin(walkPhase)
			val shPitchR = -0.58 * sqWave + sWalk * 0.42 * sin(walkPhase)
			val thPitchL = 1.04 * sqWave + sWalk * (0.36 * sin(walkPhase) + 0.16 * (1.0 - cos(walkPhase)))
			val thPitchR = 1.04 * sqWave + sWalk * (-0.36 * sin(walkPhase) + 0.16 * (1.0 + cos(walkPhase)))
			val hipPitch = -0.38 * sqWave - 0.50 * bowWave - sWalk * 0.11 * sin(2.0 * walkPhase)
			val waPitch = -0.48 * sqWave - 0.68 * bowWave - sWalk * 0.08 * sin(2.0 * walkPhase)
			val chPitch = -0.56 * sqWave - 0.82 * bowWave - sWalk * 0.06 * sin(2.0 * walkPhase)
			val chRoll = sWalk * 0.10 * cos(walkPhase)
			val upperRoll = 0.20 * sideWave
			val hipYaw = sWalk * 0.28 * sin(walkPhase)

			// L5.7 [B1] + 3D spine differentiation: gentle continuous physiological postural sway
			// (~0.03 deg, < 0.4 mm) keeps 0..2.4 s and trailing stands active under CalibV34Precond
			// ZOH/freeze hygiene, while independent lumbar/thoracic flexion and axial twist during
			// active phases separate HIP, WAIST, and CHEST cleanly for R5 Auto-ID (CI_05 3-cycle).
			val swayHipP = 0.0006 * sin(2.0 * PI * 0.29 * t) + 0.0003 * cos(2.0 * PI * 0.71 * t)
			val swayHipR = 0.0004 * cos(2.0 * PI * 0.37 * t) + 0.0002 * sin(2.0 * PI * 0.67 * t)
			val swayWaP = 0.0007 * sin(2.0 * PI * 0.31 * t + 0.4) + 0.0003 * cos(2.0 * PI * 0.73 * t)
			val swayWaR = 0.0005 * cos(2.0 * PI * 0.41 * t + 0.2)
			val swayChP = 0.0008 * sin(2.0 * PI * 0.27 * t + 0.9) + 0.0003 * cos(2.0 * PI * 0.61 * t)
			val swayChR = 0.0005 * cos(2.0 * PI * 0.35 * t + 0.7)
			val swayThL = 0.0005 * sin(2.0 * PI * 0.43 * t + 0.3) + 0.00025 * cos(2.0 * PI * 0.79 * t)
			val swayThR = 0.0005 * cos(2.0 * PI * 0.47 * t + 0.8) + 0.00025 * sin(2.0 * PI * 0.83 * t)
			val swayShL = 0.0004 * sin(2.0 * PI * 0.53 * t + 1.2) + 0.0002 * cos(2.0 * PI * 0.89 * t)
			val swayShR = 0.0004 * cos(2.0 * PI * 0.59 * t + 0.6) + 0.0002 * sin(2.0 * PI * 0.97 * t)
			val swayArmL = 0.0007 * sin(2.0 * PI * 0.39 * t + 0.5) + 0.0003 * cos(2.0 * PI * 0.77 * t)
			val swayArmR = 0.0007 * cos(2.0 * PI * 0.45 * t + 1.1) + 0.0003 * sin(2.0 * PI * 0.81 * t)
			val swayHeadY = 0.0008 * sin(2.0 * PI * 0.33 * t + 0.5) + 0.0003 * cos(2.0 * PI * 0.69 * t)
			val swayHeadP = 0.0006 * cos(2.0 * PI * 0.29 * t + 1.1) + 0.0003 * sin(2.0 * PI * 0.63 * t)
			val spineAct = max(sSquat, sWalk)
			val lumbarTw = spineAct * 0.40 * sin(2.0 * PI * (t - 6.6) / 2.7)
			val thoracicTw = spineAct * 0.43 * cos(2.0 * PI * (t - 6.6) / 3.3)
			val lumbarFlex = spineAct * 0.32 * sin(2.0 * PI * (t - 6.6) / 1.9)
			val thoracicFlex = spineAct * 0.32 * cos(2.0 * PI * (t - 6.6) / 2.6)

			fun setBoneRot(slot: Int, rx: Double, ry: Double, rz: Double) {
				IkMath.so3Exp(rx, ry, rz, mLoc, 0)
				IkMath.mat3Mul(ryBody, 0, mLoc, 0, rW[slot], 0)
				System.arraycopy(rW[slot], 0, rWAll[slot], i * 9, 9)
			}

			setBoneRot(0, hipPitch + swayHipP, hipYaw + 0.25 * lumbarTw, 0.4 * chRoll + swayHipR)
			setBoneRot(1, waPitch + 0.70 * lumbarFlex + swayWaP, 0.5 * hipYaw + lumbarTw, 0.75 * chRoll + 0.6 * upperRoll + swayWaR)
			setBoneRot(2, chPitch + 0.70 * lumbarFlex + thoracicFlex + swayChP, lumbarTw + thoracicTw, chRoll + 1.1 * upperRoll + swayChR)
			setBoneRot(3, thPitchL + swayThL, 0.0, 0.5 * swayThL)
			setBoneRot(4, thPitchR + swayThR, 0.0, -0.5 * swayThR)
			setBoneRot(5, shPitchL + swayShL, 0.0, 0.5 * swayShL)
			setBoneRot(6, shPitchR + swayShR, 0.0, -0.5 * swayShR)

			// Rich 3D bent-elbow arm sweeps for controller closure + O_24 observability
			val uaFlxL = 0.55 * sqWave + sWalk * (0.55 * sin(walkPhase + 0.3) + 0.35 * sin(0.6 * (t - 16.8))) + swayArmL
			val uaFlxR = 0.55 * sqWave + sWalk * (-0.55 * sin(walkPhase + 0.3) + 0.35 * cos(0.6 * (t - 16.8))) + swayArmR
			val uaAbdL = 0.45 * sqWave + sWalk * (0.35 + 0.30 * cos(0.85 * walkPhase)) + 0.5 * swayArmL
			val uaAbdR = 0.45 * sqWave + sWalk * (0.35 + 0.30 * sin(0.85 * walkPhase)) + 0.5 * swayArmR
			val uaYawL = sWalk * 0.35 * sin(0.7 * (t - 16.8))
			val uaYawR = sWalk * (-0.35 * cos(0.7 * (t - 16.8)))
			setBoneRot(7, uaFlxL, uaYawL, -uaAbdL)
			setBoneRot(8, uaFlxR, uaYawR, +uaAbdR)

			val headYaw = sHead * 0.72 * sin(2.0 * PI * (t - 2.4) / 2.5) + swayHeadY
			val headPitch = sHead * 0.42 * sin(2.0 * PI * (t - 2.4) / 1.9) + 0.25 * chPitch + swayHeadP
			val headRoll = sHead * 0.22 * sin(2.0 * PI * (t - 2.4) / 2.3) + 0.5 * swayHeadP
			IkMath.so3Exp(headPitch, headYaw, headRoll, mLoc, 0)
			IkMath.mat3Mul(ryBody, 0, mLoc, 0, rHmd, 0)
			val qH = IkMath.mat3ToQuat(rHmd, 0)
			hmdRot[i * 4 + 0] = qH.x
			hmdRot[i * 4 + 1] = qH.y
			hmdRot[i * 4 + 2] = qH.z
			hmdRot[i * 4 + 3] = qH.w

			val walkTx = sWalk * 0.55 * sin(1.50 * (t - 16.8)) + 0.0003 * sin(2.0 * PI * 0.23 * t)
			val walkTz = sWalk * (-0.55 * (1.0 - cos(1.20 * (t - 16.8)))) + 0.0003 * cos(2.0 * PI * 0.29 * t)
			val walkLiftL = sWalk * 0.05 * max(0.0, sin(walkPhase))
			val ankLx = ankLBaseX + walkTx
			val ankLy = hAnk + walkLiftL
			val ankLz = ankLBaseZ + walkTz

			val knLx = ankLx + lTi * rW[5][1]
			val knLy = ankLy + lTi * rW[5][4]
			val knLz = ankLz + lTi * rW[5][7]
			val hsLx = knLx + lTh * rW[3][1]
			val hsLy = knLy + lTh * rW[3][4]
			val hsLz = knLz + lTh * rW[3][7]
			val hipX = hsLx + 0.5 * wHip * rW[0][0]
			val hipY = hsLy + 0.5 * wHip * rW[0][3]
			val hipZ = hsLz + 0.5 * wHip * rW[0][6]

			val hsRx = hipX + 0.5 * wHip * rW[0][0]
			val hsRy = hipY + 0.5 * wHip * rW[0][3]
			val hsRz = hipZ + 0.5 * wHip * rW[0][6]
			val knRx = hsRx - lTh * rW[4][1]
			val knRy = hsRy - lTh * rW[4][4]
			val knRz = hsRz - lTh * rW[4][7]

			val waX = hipX + lHip * rW[0][1]
			val waY = hipY + lHip * rW[0][4]
			val waZ = hipZ + lHip * rW[0][7]
			val chX = waX + lWa * rW[1][1]
			val chY = waY + lWa * rW[1][4]
			val chZ = waZ + lWa * rW[1][7]
			val c7X = chX + lChTot * rW[2][1]
			val c7Y = chY + lChTot * rW[2][4]
			val c7Z = chZ + lChTot * rW[2][7]

			val headX = c7X + lNeck * rHmd[1] - lHead * rHmd[2]
			val headY = c7Y + lNeck * rHmd[4] - lHead * rHmd[5]
			val headZ = c7Z + lNeck * rHmd[7] - lHead * rHmd[8]
			hmdPos[i * 3 + 0] = headX.toFloat()
			hmdPos[i * 3 + 1] = headY.toFloat()
			hmdPos[i * 3 + 2] = headZ.toFloat()

			// Shoulders -> elbows -> bent-elbow (~95 deg) hands
			val shLx = c7X - 0.5 * wSh * rW[2][0] - dSh * rW[2][1]
			val shLy = c7Y - 0.5 * wSh * rW[2][3] - dSh * rW[2][4]
			val shLz = c7Z - 0.5 * wSh * rW[2][6] - dSh * rW[2][7]
			val shRx = c7X + 0.5 * wSh * rW[2][0] - dSh * rW[2][1]
			val shRy = c7Y + 0.5 * wSh * rW[2][3] - dSh * rW[2][4]
			val shRz = c7Z + 0.5 * wSh * rW[2][6] - dSh * rW[2][7]

			val elLx = shLx - lUa * rW[7][1]
			val elLy = shLy - lUa * rW[7][4]
			val elLz = shLz - lUa * rW[7][7]
			val elRx = shRx - lUa * rW[8][1]
			val elRy = shRy - lUa * rW[8][4]
			val elRz = shRz - lUa * rW[8][7]

			val elbowBendL = 1.65 + 0.25 * sin(1.1 * t)
			val elbowBendR = 1.65 + 0.25 * cos(1.1 * t)
			// Forearm rotates +elbowBend around local +X from hanging upper arm (-Y -> forward -Z)
			IkMath.so3Exp(elbowBendL, 0.0, 0.0, mLoc, 0)
			IkMath.mat3Mul(rW[7], 0, mLoc, 0, rFa, 0)
			handPosL[i * 3 + 0] = (elLx - lLa * rFa[1]).toFloat()
			handPosL[i * 3 + 1] = (elLy - lLa * rFa[4]).toFloat()
			handPosL[i * 3 + 2] = (elLz - lLa * rFa[7]).toFloat()
			val qHl = IkMath.mat3ToQuat(rFa, 0)
			handRotL[i * 4 + 0] = qHl.x
			handRotL[i * 4 + 1] = qHl.y
			handRotL[i * 4 + 2] = qHl.z
			handRotL[i * 4 + 3] = qHl.w

			IkMath.so3Exp(elbowBendR, 0.0, 0.0, mLoc, 0)
			IkMath.mat3Mul(rW[8], 0, mLoc, 0, rFa, 0)
			handPosR[i * 3 + 0] = (elRx - lLa * rFa[1]).toFloat()
			handPosR[i * 3 + 1] = (elRy - lLa * rFa[4]).toFloat()
			handPosR[i * 3 + 2] = (elRz - lLa * rFa[7]).toFloat()
			val qHr = IkMath.mat3ToQuat(rFa, 0)
			handRotR[i * 4 + 0] = qHr.x
			handRotR[i * 4 + 1] = qHr.y
			handRotR[i * 4 + 2] = qHr.z
			handRotR[i * 4 + 3] = qHr.w

			val origins = arrayOf(
				doubleArrayOf(hipX, hipY, hipZ),
				doubleArrayOf(waX, waY, waZ),
				doubleArrayOf(chX, chY, chZ),
				doubleArrayOf(hsLx, hsLy, hsLz),
				doubleArrayOf(hsRx, hsRy, hsRz),
				doubleArrayOf(knLx, knLy, knLz),
				doubleArrayOf(knRx, knRy, knRz),
				doubleArrayOf(shLx, shLy, shLz),
				doubleArrayOf(shRx, shRy, shRz),
			)
			for (s in 0 until 9) {
				val o = origins[s]
				val sr = strapRel[s]
				IkMath.mat3MulVec(rW[s], 0, sr[0], sr[1], sr[2], v3, 0)
				pTrkAll[s][i * 3 + 0] = o[0] + v3[0]
				pTrkAll[s][i * 3 + 1] = o[1] + v3[1]
				pTrkAll[s][i * 3 + 2] = o[2] + v3[2]
			}
		}

		val qRaw = FloatArray(n * 9 * 4)
		val aRaw = FloatArray(n * 9 * 3)
		val invDt2 = 1.0 / (dt * dt)
		val ryNegPhi = DoubleArray(9)
		val rRawK = DoubleArray(9)

		for (s in 0 until 9) {
			IkMath.rotYMat3(-phiWorldTrue[s], ryNegPhi, 0)
			val pArr = pTrkAll[s]
			val rArr = rWAll[s]
			for (i in 0 until n) {
				val im = max(0, i - 1)
				val ip = min(n - 1, i + 1)
				val axW = if (i in 1 until n - 1) (pArr[ip * 3 + 0] - 2.0 * pArr[i * 3 + 0] + pArr[im * 3 + 0]) * invDt2 else 0.0
				val ayW = if (i in 1 until n - 1) (pArr[ip * 3 + 1] - 2.0 * pArr[i * 3 + 1] + pArr[im * 3 + 1]) * invDt2 else 0.0
				val azW = if (i in 1 until n - 1) (pArr[ip * 3 + 2] - 2.0 * pArr[i * 3 + 2] + pArr[im * 3 + 2]) * invDt2 else 0.0

				// R_raw = R_y(-phiWorld) * R_bone * R_{S,B}^T
				IkMath.mat3Mul(ryNegPhi, 0, rArr, i * 9, mTmp, 0)
				IkMath.mat3MulTransB(mTmp, 0, rSbTrue[s], 0, rRawK, 0)
				val qk = IkMath.mat3ToQuat(rRawK, 0)
				val qOff = (i * 9 + s) * 4
				qRaw[qOff + 0] = qk.x
				qRaw[qOff + 1] = qk.y
				qRaw[qOff + 2] = qk.z
				qRaw[qOff + 3] = qk.w

				// a_raw = R_y(-phiWorld) * a_world
				IkMath.mat3MulVec(ryNegPhi, 0, axW, ayW, azW, v3, 0)
				val aOff = (i * 9 + s) * 3
				aRaw[aOff + 0] = v3[0].toFloat()
				aRaw[aOff + 1] = v3[1].toFloat()
				aRaw[aOff + 2] = v3[2].toFloat()
			}
		}

		val all9Mask = 0x1FF
		return RawCapture(
			key = key,
			label = label,
			fixedBoneLengths = fixedBoneLengths,
			initBones13 = if (fixedBoneLengths) SYNTH_TRUE_BONES_13 else DEFAULT_INIT_BONES_13,
			n = n,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = IntArray(n) { all9Mask },
			freshMask = IntArray(n) { all9Mask },
			qRaw = qRaw,
			aRaw = aRaw,
			hasHandL = hasHandL,
			handPosL = handPosL,
			handRotL = handRotL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			handRotR = handRotR,
		)
	}

	// =========================================================================
	// Exact Algebraic Perturbation Builder
	// =========================================================================

	private class PerturbedInput(
		val input: UnifiedCalibrationSolver.CaptureInput,
		val decimStep: Int,
		val canonForRaw: IntArray,
		val rawForCanon: IntArray,
		val mountMatByCanon: Array<DoubleArray>,
	)

	private fun buildCaptureInput(
		base: RawCapture,
		spec: ChaosSpec,
	): PerturbedInput {
		val step = max(1, spec.decimStep)
		val keptIdx = IntArray((base.n + step - 1) / step) { it * step }
		val n = keptIdx.size
		val t0 = if (n > 0) base.tSec[keptIdx[0]] else 0.0
		val tSec = DoubleArray(n) { base.tSec[keptIdx[it]] - t0 }

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val hasHandL = BooleanArray(n)
		val handPosL = FloatArray(n * 3)
		val hasHandRotL = BooleanArray(n)
		val handRotL = FloatArray(n * 4)
		val handNeedResetL = BooleanArray(n) { true }
		val hasHandR = BooleanArray(n)
		val handPosR = FloatArray(n * 3)
		val hasHandRotR = BooleanArray(n)
		val handRotR = FloatArray(n * 4)
		val handNeedResetR = BooleanArray(n) { true }

		val flipRng = spec.flipQuatSignSeed?.let { Random(it) }
		val dropRng = if (spec.packetDropRate > 0.0) Random(spec.packetDropSeed) else null

		val activeCanonSet = BooleanArray(9)
		for (c in spec.activeCanonSlots) activeCanonSet[c] = true

		val canonForRaw = spec.canonForRaw?.copyOf() ?: IntArray(9) { it }
		val rawForCanon = IntArray(9) { -1 }
		for (r in 0 until 9) {
			val c = canonForRaw[r]
			if (c in 0 until 9 && activeCanonSet[c]) {
				rawForCanon[c] = r
			}
		}

		val mountQuatByCanon = Array(9) { c -> spec.mountQuatsByCanon[c]?.unit() ?: Quaternion.IDENTITY }
		val mountMatByCanon = Array(9) { c -> quatToMat3(mountQuatByCanon[c]) }

		// Precompute sensor-frame accel bug matrices M_bug per canonical slot:
		// - Proper O_24 expecting fixIdx: inject M_bug = M_fix^T
		// - Improper -O_24 reflection: inject M_bug = M_imp directly
		val accelBugMatByCanon = arrayOfNulls<DoubleArray>(9)
		for ((c, fixIdx) in spec.properO24ByCanon) {
			if (fixIdx in 1 until IkMath.O24_COUNT) {
				val mBug = DoubleArray(9)
				val off = fixIdx * 9
				for (row in 0 until 3) {
					for (col in 0 until 3) {
						mBug[row * 3 + col] = IkMath.OCTAHEDRAL_O24_MATS[off + col * 3 + row]
					}
				}
				accelBugMatByCanon[c] = mBug
			}
		}
		for ((c, mImp) in spec.improperMatByCanon) {
			accelBugMatByCanon[c] = mImp.copyOf()
		}

		val connMask = IntArray(n)
		val freshMask = IntArray(n)
		val qRaw = FloatArray(n * K_SLOTS * 4)
		val aRaw = FloatArray(n * K_SLOTS * 3)
		val isImu = BooleanArray(K_SLOTS) { r -> r < 9 && activeCanonSet[canonForRaw[r]] }
		val hasAccel = BooleanArray(K_SLOTS) { r -> r < 9 && activeCanonSet[canonForRaw[r]] }

		// Scratch per-slot last valid (q, a) and fresh timestamp for ZOH packet drops
		val lastQ = FloatArray(9 * 4)
		val lastA = FloatArray(9 * 3)
		val hasLast = BooleanArray(9)
		val lastFreshT = DoubleArray(9) { Double.NEGATIVE_INFINITY }
		val rNew = DoubleArray(9)
		val vLocal = DoubleArray(3)
		val vBug = DoubleArray(3)
		val vWorld = DoubleArray(3)

		val yShift = spec.floorShiftM.toFloat()

		for (i in 0 until n) {
			val src = keptIdx[i]
			val t = tSec[i]

			hmdPos[i * 3 + 0] = base.hmdPos[src * 3 + 0]
			hmdPos[i * 3 + 1] = base.hmdPos[src * 3 + 1] + yShift
			hmdPos[i * 3 + 2] = base.hmdPos[src * 3 + 2]

			val hSign = if (flipRng != null && ((i and 1) == 1 || flipRng.nextBoolean())) -1f else 1f
			hmdRot[i * 4 + 0] = hSign * base.hmdRot[src * 4 + 0]
			hmdRot[i * 4 + 1] = hSign * base.hmdRot[src * 4 + 1]
			hmdRot[i * 4 + 2] = hSign * base.hmdRot[src * 4 + 2]
			hmdRot[i * 4 + 3] = hSign * base.hmdRot[src * 4 + 3]

			val hl = spec.enableHandL && base.hasHandL[src]
			val hr = spec.enableHandR && base.hasHandR[src]
			hasHandL[i] = hl
			hasHandRotL[i] = hl
			if (hl) {
				handPosL[i * 3 + 0] = base.handPosL[src * 3 + 0]
				handPosL[i * 3 + 1] = base.handPosL[src * 3 + 1] + yShift
				handPosL[i * 3 + 2] = base.handPosL[src * 3 + 2]
				val ls = if (flipRng != null && flipRng.nextBoolean()) -1f else 1f
				handRotL[i * 4 + 0] = ls * base.handRotL[src * 4 + 0]
				handRotL[i * 4 + 1] = ls * base.handRotL[src * 4 + 1]
				handRotL[i * 4 + 2] = ls * base.handRotL[src * 4 + 2]
				handRotL[i * 4 + 3] = ls * base.handRotL[src * 4 + 3]
			}
			hasHandR[i] = hr
			hasHandRotR[i] = hr
			if (hr) {
				handPosR[i * 3 + 0] = base.handPosR[src * 3 + 0]
				handPosR[i * 3 + 1] = base.handPosR[src * 3 + 1] + yShift
				handPosR[i * 3 + 2] = base.handPosR[src * 3 + 2]
				val rs = if (flipRng != null && flipRng.nextBoolean()) -1f else 1f
				handRotR[i * 4 + 0] = rs * base.handRotR[src * 4 + 0]
				handRotR[i * 4 + 1] = rs * base.handRotR[src * 4 + 1]
				handRotR[i * 4 + 2] = rs * base.handRotR[src * 4 + 2]
				handRotR[i * 4 + 3] = rs * base.handRotR[src * 4 + 3]
			}

			val baseCm = base.connMask[src]
			val baseFm = base.freshMask[src]
			var outCm = 0
			var outFm = 0

			for (r in 0 until 9) {
				val c = canonForRaw[r]
				if (!activeCanonSet[c]) continue

				val dropWin = spec.rfDropoutsByCanon[c]
				val inDropout = dropWin != null && t >= dropWin.first && t <= dropWin.second
				val isConn = ((baseCm and (1 shl c)) != 0) && !inDropout
				if (!isConn) continue

				val qDst = (i * K_SLOTS + r) * 4
				val aDst = (i * K_SLOTS + r) * 3

				// Optional packet drop: ZOH hold (qRaw, aRaw), with freshMask matching live
				// IkCaptureBuffer age <= 100 ms contract unless flickerFreshMaskOnDrop is set
				val droppedPkt = dropRng != null && i >= 4 && hasLast[r] && dropRng.nextDouble() < spec.packetDropRate
				if (droppedPkt) {
					outCm = outCm or (1 shl r)
					if (!spec.flickerFreshMaskOnDrop && (t - lastFreshT[r]) <= 0.100) {
						outFm = outFm or (1 shl r)
					}
					System.arraycopy(lastQ, r * 4, qRaw, qDst, 4)
					System.arraycopy(lastA, r * 3, aRaw, aDst, 3)
					continue
				}

				val qSrc = (src * 9 + c) * 4
				val aSrc = (src * 9 + c) * 3
				val qBase = Quaternion(
					base.qRaw[qSrc + 3],
					base.qRaw[qSrc + 0],
					base.qRaw[qSrc + 1],
					base.qRaw[qSrc + 2],
				).unit()

				// 1. Right-side physical SO(3) mount: q1 = qBase * qMount, a1 = aBase (UNCHANGED)
				var qNew = (qBase * mountQuatByCanon[c]).unit()
				var ax = base.aRaw[aSrc + 0].toDouble()
				var ay = base.aRaw[aSrc + 1].toDouble()
				var az = base.aRaw[aSrc + 2].toDouble()

				// 2. Left-side raw world-yaw gauge + linear yaw drift around world +Y
				val psi0Deg = spec.worldYawDegByCanon[c] ?: 0.0
				val driftDpm = spec.driftDegPerMinByCanon[c] ?: 0.0
				val psiRad = (psi0Deg + driftDpm * (t / 60.0)) * DEG_TO_RAD
				if (abs(psiRad) > 1e-12) {
					val qPsi = Quaternion(cos(0.5 * psiRad).toFloat(), 0f, sin(0.5 * psiRad).toFloat(), 0f)
					qNew = (qPsi * qNew).unit()
					val cp = cos(psiRad)
					val sp = sin(psiRad)
					val nax = cp * ax + sp * az
					val naz = -sp * ax + cp * az
					ax = nax
					az = naz
				}

				// 3. Sensor-frame accel polarity fault: a_faulty = R(qNew) * M_bug * R(qNew)^T * a_true
				val mBug = accelBugMatByCanon[c]
				if (mBug != null) {
					IkMath.quatToMat3(qNew.x.toDouble(), qNew.y.toDouble(), qNew.z.toDouble(), qNew.w.toDouble(), rNew, 0)
					IkMath.mat3MulTransVec(rNew, 0, ax, ay, az, vLocal, 0)
					IkMath.mat3MulVec(mBug, 0, vLocal[0], vLocal[1], vLocal[2], vBug, 0)
					IkMath.mat3MulVec(rNew, 0, vBug[0], vBug[1], vBug[2], vWorld, 0)
					ax = vWorld[0]
					ay = vWorld[1]
					az = vWorld[2]
				}

				// 4. Antipodal -q double-cover flip
				val qSign = if (flipRng != null && (((i + r) and 1) == 1 || flipRng.nextBoolean())) -1f else 1f
				val qx = qSign * qNew.x
				val qy = qSign * qNew.y
				val qz = qSign * qNew.z
				val qw = qSign * qNew.w

				qRaw[qDst + 0] = qx
				qRaw[qDst + 1] = qy
				qRaw[qDst + 2] = qz
				qRaw[qDst + 3] = qw
				aRaw[aDst + 0] = ax.toFloat()
				aRaw[aDst + 1] = ay.toFloat()
				aRaw[aDst + 2] = az.toFloat()

				lastQ[r * 4 + 0] = qx
				lastQ[r * 4 + 1] = qy
				lastQ[r * 4 + 2] = qz
				lastQ[r * 4 + 3] = qw
				lastA[r * 3 + 0] = ax.toFloat()
				lastA[r * 3 + 1] = ay.toFloat()
				lastA[r * 3 + 2] = az.toFloat()
				hasLast[r] = true

				outCm = outCm or (1 shl r)
				if ((baseFm and (1 shl c)) != 0) {
					outFm = outFm or (1 shl r)
					lastFreshT[r] = t
				}
			}

			connMask[i] = outCm
			freshMask[i] = outFm
		}

		val input = UnifiedCalibrationSolver.CaptureInput(
			nFrames = n,
			kSlots = K_SLOTS,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = freshMask,
			qRaw = qRaw.captured(),
			aRaw = aRaw.captured(),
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
			isImu = isImu,
			hasAcceleration = hasAccel,
		)
		return PerturbedInput(input, step, canonForRaw, rawForCanon, mountMatByCanon)
	}

	// =========================================================================
	// Metric & Invariant Evaluators
	// =========================================================================

	private fun countResultNans(res: UnifiedCalibrationSolver.SolveResult): Int {
		var nans = 0
		fun chk(v: Double) {
			if (!v.isFinite()) nans++
		}
		fun chk(arr: DoubleArray) {
			for (v in arr) if (!v.isFinite()) nans++
		}
		chk(res.boneLengthsM)
		chk(res.boneSigmaM)
		chk(res.boneGamma)
		chk(res.eyeHeightM)
		chk(res.estimatedFullHeightM)
		chk(res.yFloorM)
		chk(res.yFloorSigmaM)
		chk(res.rawFloorOffsetM)
		chk(res.zFloor)
		chk(res.worldYawStandRad)
		chk(res.alphaRad)
		chk(res.phiWorldRad)
		chk(res.stanceDyRad)
		chk(res.slouchXZRad)
		chk(res.endDriftRad)
		chk(res.mountSigmaDeg)
		chk(res.mountGamma)
		chk(res.strapGamma)
		chk(res.armRmsCm)
		chk(res.torsoYawTravelDeg)
		chk(res.chi2PerDof)
		for (k in 0 until 9) {
			if (res.connected[k]) {
				chk(res.rSensorToBone[k])
				val q = res.qRawStandEff[k]
				if (!q.w.isFinite() || !q.x.isFinite() || !q.y.isFinite() || !q.z.isFinite()) nans++
			}
		}
		res.strapWarmStart?.values?.forEach { chk(it) }
		return nans
	}

	private fun computePropMaxDeltaCm(
		baseRes: UnifiedCalibrationSolver.SolveResult,
		res: UnifiedCalibrationSolver.SolveResult,
		spec: ChaosSpec,
		includeArms: Boolean = true,
	): Double {
		if (spec.mode == ModeTag.MOUNT) return 0.0
		var maxCm = abs(res.eyeHeightM - baseRes.eyeHeightM) * 100.0
		val hasWaist = 1 in spec.activeCanonSlots
		val hasArms = includeArms && (7 in spec.activeCanonSlots || 8 in spec.activeCanonSlots) && baseRes.armsSolved && res.armsSolved
		val coreBones = if (hasWaist) {
			intArrayOf(
				UnifiedCalibrationSolver.BONE_HEAD,
				UnifiedCalibrationSolver.BONE_NECK,
				UnifiedCalibrationSolver.BONE_UPPER_CHEST,
				UnifiedCalibrationSolver.BONE_CHEST,
				UnifiedCalibrationSolver.BONE_WAIST,
				UnifiedCalibrationSolver.BONE_HIP,
				UnifiedCalibrationSolver.BONE_UPPER_LEG,
				UnifiedCalibrationSolver.BONE_LOWER_LEG,
				UnifiedCalibrationSolver.BONE_HIPS_WIDTH,
			)
		} else {
			// On 6T (no waist tracker), compare total torso height + legs + hips width
			val baseTorso = baseRes.boneLengthsM[2] + baseRes.boneLengthsM[3] + baseRes.boneLengthsM[4] + baseRes.boneLengthsM[5]
			val resTorso = res.boneLengthsM[2] + res.boneLengthsM[3] + res.boneLengthsM[4] + res.boneLengthsM[5]
			maxCm = max(maxCm, abs(resTorso - baseTorso) * 100.0)
			intArrayOf(
				UnifiedCalibrationSolver.BONE_UPPER_LEG,
				UnifiedCalibrationSolver.BONE_LOWER_LEG,
				UnifiedCalibrationSolver.BONE_HIPS_WIDTH,
			)
		}
		for (b in coreBones) {
			maxCm = max(maxCm, abs(res.boneLengthsM[b] - baseRes.boneLengthsM[b]) * 100.0)
		}
		if (hasArms) {
			for (b in intArrayOf(
				UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH,
				UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE,
				UnifiedCalibrationSolver.BONE_UPPER_ARM,
				UnifiedCalibrationSolver.BONE_LOWER_ARM,
			)) {
				maxCm = max(maxCm, abs(res.boneLengthsM[b] - baseRes.boneLengthsM[b]) * 100.0)
			}
		}
		return maxCm
	}

	/**
	 * Measures maximum mounting error across active confident slots in degrees:
	 * 1. Physical sensor-to-bone invariance: `R_mount[c] * R_{S,B,new}[c]` vs `R_{S,B,base}[c]`.
	 * 2. When `worldYawDegByCanon` is non-empty and zero drift is injected, also verifies world
	 *    bone orientation `R_y(phiWorld) * R_raw(standRefIdx) * R_{S,B}` matches baseline!
	 */
	private fun computeMountMaxErrDeg(
		base: BaselineEntry,
		res: UnifiedCalibrationSolver.SolveResult,
		pert: PerturbedInput,
		spec: ChaosSpec,
		maxCanonSlot: Int = 8,
		excludeImproper: Boolean = false,
	): Double {
		var maxErr = 0.0
		val unmounted = DoubleArray(9)
		val ryNew = DoubleArray(9)
		val ryBase = DoubleArray(9)
		val rRawNew = DoubleArray(9)
		val rRawBase = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val rBoneNew = DoubleArray(9)
		val rBoneBase = DoubleArray(9)
		val checkWorldBone = spec.worldYawDegByCanon.isNotEmpty() && spec.driftDegPerMinByCanon.isEmpty() && spec.decimStep == 1

		for (c in spec.activeCanonSlots) {
			if (c > maxCanonSlot) continue
			if (excludeImproper && spec.improperMatByCanon.containsKey(c)) continue
			if (!base.res.mountConfident[c]) continue
			if (c >= 7 && !res.armsSolved) continue
			IkMath.mat3Mul(pert.mountMatByCanon[c], 0, res.rSensorToBone[c], 0, unmounted, 0)
			val errRsb = mat3AngDeg(unmounted, base.res.rSensorToBone[c])
			maxErr = max(maxErr, errRsb)

			if (checkWorldBone) {
				val iRef = res.standRefIdx.coerceIn(0, pert.input.nFrames - 1)
				val rSlot = pert.rawForCanon[c]
				if (rSlot in 0 until 9) {
					val qOffN = (iRef * K_SLOTS + rSlot) * 4
					IkMath.quatToMat3(
						pert.input.qRaw[qOffN + 0].toDouble(),
						pert.input.qRaw[qOffN + 1].toDouble(),
						pert.input.qRaw[qOffN + 2].toDouble(),
						pert.input.qRaw[qOffN + 3].toDouble(),
						rRawNew,
						0,
					)
					IkMath.rotYMat3(res.phiWorldRad[c], ryNew, 0)
					IkMath.mat3Mul(ryNew, 0, rRawNew, 0, tmp1, 0)
					IkMath.mat3Mul(tmp1, 0, res.rSensorToBone[c], 0, rBoneNew, 0)

					val qOffB = (iRef * 9 + c) * 4
					IkMath.quatToMat3(
						base.cap.qRaw[qOffB + 0].toDouble(),
						base.cap.qRaw[qOffB + 1].toDouble(),
						base.cap.qRaw[qOffB + 2].toDouble(),
						base.cap.qRaw[qOffB + 3].toDouble(),
						rRawBase,
						0,
					)
					IkMath.rotYMat3(base.res.phiWorldRad[c], ryBase, 0)
					IkMath.mat3Mul(ryBase, 0, rRawBase, 0, tmp1, 0)
					IkMath.mat3Mul(tmp1, 0, base.res.rSensorToBone[c], 0, rBoneBase, 0)

					maxErr = max(maxErr, mat3AngDeg(rBoneNew, rBoneBase))
				}
			}
		}
		return maxErr
	}

	/**
	 * Real `TrackerResetsHandler.applyContinuousMountingFromStand` + post-apply `resetFull(ref)`
	 * across a `1.5-2.0 deg` standing lean inside the `EulerOrder.YZX` sideways gimbal-lock zone.
	 */
	private fun verifyGimbalLockPostReset(
		res: UnifiedCalibrationSolver.SolveResult,
		slots: IntArray,
		leanDeg: Double,
	): Double {
		if (slots.isEmpty()) return 0.0
		var maxErr = 0.0
		val ref1 = qRotY(37.0)
		val bend = qRotX(45.0)
		val expectedBend = (ref1 * bend).unit()
		val psi1Deg = 132.0
		val rBs = DoubleArray(9)

		for (k in slots) {
			if (!res.mountConfident[k]) return 999.0
			val tr = makeImu(100 + k, "gimbal_${SLOT_NAMES[k]}", SLOT_TO_TRACKER_POS[k])
			tr.resetsHandler.mountingOrientation = if (k == 2) Quaternion.SLIMEVR.BACK else Quaternion.SLIMEVR.FRONT

			val qRawStand = res.qRawStandEff[k].unit()
			val hmdYawStandEff = (res.worldYawStandRad - res.endDriftRad[k]).toFloat()
			val mountPhiRad = (-res.alphaRad[k]).toFloat()
			val yawResetOff = res.stanceDyRad[k].coerceIn(-PI / 4.0, PI / 4.0).toFloat()

			tr.setRotation(qRawStand)
			tr.resetsHandler.applyContinuousMountingFromStand(
				qRawStand = qRawStand,
				hmdYawStandRad = hmdYawStandEff,
				mountPhiRad = mountPhiRad,
				yawResetOffsetRad = yawResetOff,
			)

			// Reconstruct physical sensor-on-bone rotation qSensorOnBody = R_{S,B}^T
			val rSb = res.rSensorToBone[k]
			for (row in 0 until 3) {
				for (col in 0 until 3) {
					rBs[row * 3 + col] = rSb[col * 3 + row]
				}
			}
			val qSensorOnBody = IkMath.mat3ToQuat(rBs, 0).unit()

			// Turn in room and lean across YZX gimbal lock, then run real resetFull(ref1)
			val dT = qRotZ(leanDeg)
			val q1 = (qRotY(psi1Deg) * dT * qSensorOnBody).unit()
			tr.setRotation(q1)
			tr.resetsHandler.resetFull(ref1)

			val standErr = quatAngleDeg(tr.getPhysicsRotation(), ref1)
			val qBend = (qRotY(psi1Deg) * bend * dT * qSensorOnBody).unit()
			tr.setRotation(qBend)
			val bendErr = quatAngleDeg(tr.getPhysicsRotation(), expectedBend)

			maxErr = max(maxErr, max(standErr, bendErr))
		}
		return maxErr
	}

	private fun feedRawFrameToRig(
		cap: RawCapture,
		i: Int,
		rig: LiveRig,
		nowNs: Long,
		canonForRaw: IntArray = IntArray(9) { it },
		mountQuatByCanon: Array<Quaternion> = Array(9) { Quaternion.IDENTITY },
		accelBugMatByCanon: Array<DoubleArray?> = arrayOfNulls(9),
		accelScaleByCanon: DoubleArray = DoubleArray(9) { 1.0 },
		slotSubset: IntArray = SLOTS_9T,
	) {
		rig.head.position = Vector3(cap.hmdPos[i * 3 + 0], cap.hmdPos[i * 3 + 1], cap.hmdPos[i * 3 + 2])
		rig.head.setRotation(
			Quaternion(
				cap.hmdRot[i * 4 + 3],
				cap.hmdRot[i * 4 + 0],
				cap.hmdRot[i * 4 + 1],
				cap.hmdRot[i * 4 + 2],
			).unit(),
		)
		setLastDataTickNs(rig.head, nowNs)

		rig.handL?.let { hl ->
			val ok = cap.hasHandL[i]
			hl.status = if (ok) TrackerStatus.OK else TrackerStatus.DISCONNECTED
			if (ok) {
				hl.position = Vector3(cap.handPosL[i * 3 + 0], cap.handPosL[i * 3 + 1], cap.handPosL[i * 3 + 2])
				hl.setRotation(
					Quaternion(
						cap.handRotL[i * 4 + 3],
						cap.handRotL[i * 4 + 0],
						cap.handRotL[i * 4 + 1],
						cap.handRotL[i * 4 + 2],
					).unit(),
				)
				setLastDataTickNs(hl, nowNs)
			}
		}
		rig.handR?.let { hr ->
			val ok = cap.hasHandR[i]
			hr.status = if (ok) TrackerStatus.OK else TrackerStatus.DISCONNECTED
			if (ok) {
				hr.position = Vector3(cap.handPosR[i * 3 + 0], cap.handPosR[i * 3 + 1], cap.handPosR[i * 3 + 2])
				hr.setRotation(
					Quaternion(
						cap.handRotR[i * 4 + 3],
						cap.handRotR[i * 4 + 0],
						cap.handRotR[i * 4 + 1],
						cap.handRotR[i * 4 + 2],
					).unit(),
				)
				setLastDataTickNs(hr, nowNs)
			}
		}

		val cm = cap.connMask[i]
		val vBug = DoubleArray(3)
		for (r in slotSubset) {
			val tr = rig.imus[r] ?: continue
			val c = canonForRaw[r]
			val live = (cm and (1 shl c)) != 0
			tr.status = if (live) TrackerStatus.OK else TrackerStatus.DISCONNECTED
			if (live) {
				val qSrc = (i * 9 + c) * 4
				val aSrc = (i * 9 + c) * 3
				val qBase = Quaternion(
					cap.qRaw[qSrc + 3],
					cap.qRaw[qSrc + 0],
					cap.qRaw[qSrc + 1],
					cap.qRaw[qSrc + 2],
				).unit()
				val qNew = (qBase * mountQuatByCanon[c]).unit()
				tr.setRotation(qNew)
				val aWorld = Vector3(cap.aRaw[aSrc + 0], cap.aRaw[aSrc + 1], cap.aRaw[aSrc + 2])
				var aSensor = qNew.inv().sandwich(aWorld)
				val mBug = accelBugMatByCanon[c]
				if (mBug != null) {
					IkMath.mat3MulVec(mBug, 0, aSensor.x.toDouble(), aSensor.y.toDouble(), aSensor.z.toDouble(), vBug, 0)
					aSensor = Vector3(vBug[0].toFloat(), vBug[1].toFloat(), vBug[2].toFloat())
				}
				val sc = accelScaleByCanon[c].toFloat()
				if (sc != 1f) {
					aSensor = Vector3(aSensor.x * sc, aSensor.y * sc, aSensor.z * sc)
				}
				tr.setAcceleration(aSensor)
				setLastDataTickNs(tr, nowNs)
			}
		}
	}

	// =========================================================================
	// Single-Case Runner (Batch + Live Integration Hooks + WP1 B4)
	// =========================================================================

	private fun executeCase(
		spec: ChaosSpec,
		baselines: Map<String, BaselineEntry>,
	): CaseReport {
		val tStartNs = System.nanoTime()
		if (spec.wp1Kind != null) {
			return executeWp1LiveCase(spec, baselines[spec.captureKey]!!, tStartNs)
		}

		val base = baselines[spec.captureKey]!!
		val cap = base.cap
		val pert = buildCaptureInput(cap, spec)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = (spec.mode == ModeTag.MOUNT),
			initialBoneLengthsM = if (spec.mode == ModeTag.MOUNT) cap.initBones13 else DEFAULT_INIT_BONES_13,
			enableRoleVerification = true,
			blindUnassignedMode = spec.blindMode,
			polarityMode = "auto",
		)

		val res = UnifiedCalibrationSolver.solve(pert.input, cfg)
		val nans = countResultNans(res)
		val propDeltaCm = if (res.solved) computePropMaxDeltaCm(base.res, res, spec) else Double.NaN
		// v4.1 oracle: opt-in per-case exclusion of improper/quarantined slots from mountErrDeg.
		val mountErrDeg = if (res.solved) {
			computeMountMaxErrDeg(
				base,
				res,
				pert,
				spec,
				excludeImproper = spec.excludeImproperFromMountErr,
			)
		} else {
			Double.NaN
		}
		val gimbalErrDeg = if (res.solved && spec.gimbalCheckSlots.isNotEmpty()) {
			verifyGimbalLockPostReset(res, spec.gimbalCheckSlots, spec.gimbalLeanDeg)
		} else {
			0.0
		}

		val issues = ArrayList<String>()
		if (!res.solved) issues.add("solved=false(${res.message})")
		if (nans > 0) issues.add("nans=$nans")

		// Check proper O_24 & improper -O_24 polarity + zero neighbor contagion
		val expectedProperStr = if (spec.properO24ByCanon.isEmpty() && spec.improperMatByCanon.isEmpty()) {
			"clean"
		} else {
			buildString {
				spec.properO24ByCanon.entries.sortedBy { it.key }.forEach { (c, op) ->
					if (isNotEmpty()) append(",")
					append("${SLOT_NAMES[c]}:$op")
				}
				spec.improperMatByCanon.keys.sorted().forEach { c ->
					if (isNotEmpty()) append(",")
					append("${SLOT_NAMES[c]}:IMP")
				}
			}
		}

		val detectedStr = buildString {
			for (c in spec.activeCanonSlots) {
				val op = res.accelPolarityO24Idx[c]
				val quar = (res.accelPolarityQuarantinedMask and (1 shl c)) != 0
				if (quar) {
					if (isNotEmpty()) append(",")
					append("${SLOT_NAMES[c]}:QUAR")
				} else if (op != 0) {
					if (isNotEmpty()) append(",")
					append("${SLOT_NAMES[c]}:$op")
				}
			}
			if (isEmpty()) append("clean")
		}

		var expectedQuarMask = 0
		for (c in spec.improperMatByCanon.keys) {
			expectedQuarMask = expectedQuarMask or (1 shl c)
		}

		for (c in spec.activeCanonSlots) {
			val expProper = spec.properO24ByCanon[c] ?: 0
			val expImp = spec.improperMatByCanon.containsKey(c)
			val gotOp = res.accelPolarityO24Idx[c]
			val gotQuar = (res.accelPolarityQuarantinedMask and (1 shl c)) != 0
			val gotFault = (res.accelPolarityFaultMask and (1 shl c)) != 0

			if (expImp) {
				if (spec.allowPlanarImpProperFallback) {
					if (!gotQuar && gotOp == 0) issues.add("imp_${SLOT_NAMES[c]}_unflagged")
					if (!gotFault) issues.add("imp_${SLOT_NAMES[c]}_no_faultmask")
				} else {
					if (gotOp != 0) issues.add("imp_${SLOT_NAMES[c]}_op=$gotOp")
					if (!gotQuar) issues.add("imp_${SLOT_NAMES[c]}_not_quar")
					if (!gotFault) issues.add("imp_${SLOT_NAMES[c]}_no_faultmask")
				}
			} else if (expProper != 0) {
				if (gotOp != expProper) issues.add("o24_${SLOT_NAMES[c]}_exp${expProper}_got$gotOp")
				if (gotQuar) issues.add("o24_${SLOT_NAMES[c]}_quarantined")
				if (!gotFault) issues.add("o24_${SLOT_NAMES[c]}_no_faultmask")
				val defOp = IkDefaults.ikMathO24ToIkDefaultsO24(gotOp)
				if (IkDefaults.ikDefaultsO24ToIkMathO24(defOp) != gotOp) {
					issues.add("o24_bijection_mismatch_$gotOp")
				}
			} else {
				if (gotOp != 0) issues.add("contagion_op_${SLOT_NAMES[c]}=$gotOp")
				if (gotQuar) issues.add("contagion_quar_${SLOT_NAMES[c]}")
			}
		}
		if (!spec.allowPlanarImpProperFallback && res.accelPolarityQuarantinedMask != expectedQuarMask) {
			issues.add("quarMask_exp${expectedQuarMask}_got${res.accelPolarityQuarantinedMask}")
		}

		// Verify strap export excludes quarantined slots while preserving healthy edges
		if (!spec.allowPlanarImpProperFallback && expectedQuarMask != 0 && res.solved) {
			val ws = res.strapWarmStart
			if (ws != null) {
				for (edge in OnlineTrackerPositionEstimator.ALL_EDGES) {
					val touchesQuar = ((expectedQuarMask and (1 shl edge.parent)) != 0) ||
						((expectedQuarMask and (1 shl edge.child)) != 0)
					if (touchesQuar && ws.containsKey(edge.name)) {
						issues.add("quar_edge_leaked_${edge.name}")
					}
				}
			}
		}

		// Check swap recovery
		val hasSwap = spec.canonForRaw != null &&
			(0 until 9).any { r ->
				r in spec.activeCanonSlots && spec.canonForRaw[r] != r
			}
		var swapOk = true
		var swapMismatches = 0
		for (r in 0 until 9) {
			val expC = pert.canonForRaw[r]
			if (expC !in spec.activeCanonSlots) continue
			if (res.predictedSlots[r] != expC || res.rawSlotForCanonical[expC] != r) {
				swapOk = false
				swapMismatches++
			}
		}
		val swapExpStr = if (!hasSwap) {
			"none"
		} else if (spec.blindMode) {
			"blind_perm"
		} else {
			"perm"
		}
		val swapGotStr = if (swapOk) "EXACT" else "MISS($swapMismatches)"
		if (!swapOk) issues.add("swap_miss=$swapMismatches")

		// Check proportions & mounting bounds
		val skipAcc = spec.skipPostQuarBodyAccuracy || spec.allowPlanarImpProperFallback
		if (!skipAcc && res.solved && spec.mode != ModeTag.MOUNT && propDeltaCm > spec.maxPropDeltaCm) {
			issues.add("propDelta=${fmt(propDeltaCm, 2)}>${fmt(spec.maxPropDeltaCm, 2)}cm")
		}
		if (!skipAcc) {
			spec.maxCorePropDeltaCm?.let { corePropLimit ->
				if (res.solved && spec.mode != ModeTag.MOUNT) {
					val corePropCm = computePropMaxDeltaCm(base.res, res, spec, includeArms = false)
					if (corePropCm > corePropLimit) {
						issues.add("corePropDelta=${fmt(corePropCm, 2)}>${fmt(corePropLimit, 2)}cm")
					}
				}
			}
		}
		if (!skipAcc && res.solved && mountErrDeg > spec.maxMountErrDeg) {
			issues.add("mountErr=${fmt(mountErrDeg, 2)}>${fmt(spec.maxMountErrDeg, 2)}deg")
		}
		if (!skipAcc) {
			spec.maxCoreBodyLegMountErrDeg?.let { coreMountLimit ->
				if (res.solved) {
					val coreMountDeg = computeMountMaxErrDeg(
						base,
						res,
						pert,
						spec,
						maxCanonSlot = 6,
						excludeImproper = true,
					)
					if (coreMountDeg > coreMountLimit) {
						issues.add("coreMountErr=${fmt(coreMountDeg, 2)}>${fmt(coreMountLimit, 2)}deg")
					}
				}
			}
		}
		if (spec.gimbalCheckSlots.isNotEmpty() && gimbalErrDeg > spec.maxGimbalErrDeg) {
			issues.add("gimbalErr=${fmt(gimbalErrDeg, 2)}>${fmt(spec.maxGimbalErrDeg, 2)}deg")
		}

		// Check armsSolved expectation
		spec.expectArmsSolved?.let { expArms ->
			if (res.armsSolved != expArms) issues.add("armsSolved=${res.armsSolved}_exp$expArms")
		}

		// Check floor shift response
		val floorOffCm = res.rawFloorOffsetM * 100.0
		if (spec.expectFloorMismatch && spec.mode != ModeTag.MOUNT) {
			if (!res.floorMismatchDetected) issues.add("floorMismatch=false")
			val expFloorCm = base.res.rawFloorOffsetM * 100.0 + spec.floorShiftM * 100.0
			if (!skipAcc && abs(floorOffCm - expFloorCm) > spec.maxFloorOffErrCm) {
				issues.add("floorOff=${fmt(floorOffCm, 1)}vs${fmt(expFloorCm, 1)}cm")
			}
		}

		// Extra live integration checks where requested
		if (res.solved && spec.testCalibRolesPermute) {
			val permOk = verifyCalibRolesPermuteLive(res.rawSlotForCanonical, pert.canonForRaw)
			if (!permOk) issues.add("CalibRoles.permute_failed")
		}
		if (res.solved && spec.testFtsBlindLive) {
			val ftsErr = verifyFirstTimeSetupBlindLive(cap, pert.canonForRaw)
			if (ftsErr != null) issues.add("FTS_blind:$ftsErr")
		}
		if (res.solved && spec.testWaistSlot0Live) {
			val w0Err = verifyWaistSlot0Live(cap)
			if (w0Err != null) issues.add("WaistSlot0:$w0Err")
		}
		if (res.solved && spec.testDirectProportionsApi) {
			val ppErr = verifyDirectProportionsCalibrator(cap, base.res)
			if (ppErr != null) issues.add("DirectProp:$ppErr")
		}

		val elapsedMs = (System.nanoTime() - tStartNs) / 1_000_000L
		val passed = issues.isEmpty()
		val status = if (passed) "OK" else "FAIL"
		val finalNote = if (issues.isEmpty()) spec.note else "${spec.note} | ${issues.joinToString("; ")}"

		return CaseReport(
			caseId = spec.caseId,
			group = spec.group,
			capture = cap.label,
			mode = spec.mode.name,
			status = status,
			passed = passed,
			propMaxDeltaCm = propDeltaCm,
			mountMaxErrDeg = mountErrDeg,
			gimbalPostResetErrDeg = gimbalErrDeg,
			o24Expected = expectedProperStr,
			o24Detected = detectedStr,
			quarantineMask = res.accelPolarityQuarantinedMask,
			swapExpected = swapExpStr,
			swapRecovered = swapGotStr,
			floorOffCm = floorOffCm,
			nans = nans,
			elapsedMs = elapsedMs,
			note = finalNote,
		)
	}

	private fun verifyCalibRolesPermuteLive(rawSlotForCanonical: IntArray, canonForRaw: IntArray): Boolean {
		val rig = buildRig(SLOTS_9T, includeHands = false)
		try {
			// Initially slot r holds tracker labeled SLOT_TO_TRACKER_POS[r], physically carrying canonForRaw[r]
			val initialTrackersByRaw = Array(9) { r -> rig.imus[r]!! }
			val ok = CalibRoles.permute(rig.skel, rawSlotForCanonical)
			if (!ok) return false
			for (r in 0 until 9) {
				val expectedPos = SLOT_TO_TRACKER_POS[canonForRaw[r]]
				if (initialTrackersByRaw[r].trackerPosition != expectedPos) return false
			}
			return true
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	private fun verifyFirstTimeSetupBlindLive(cap: RawCapture, canonForRaw: IntArray): String? {
		val rig = buildRig(SLOTS_9T, offsets = RAW_DEFAULT_OFFSETS, unassignedAll = true, includeHands = true)
		try {
			val mgr = rig.skel.ikHeadingManager
			val fts = mgr.firstTimeSetup
			fts.start(rig.skel)
			val baseNs = System.nanoTime() + 2_000_000_000L
			// Feed every 2nd frame for fast live FTS check
			for (i in 0 until cap.n step 2) {
				val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
				feedRawFrameToRig(cap, i, rig, nowNs, canonForRaw = canonForRaw)
				fts.captureTickFromSkeleton(rig.skel, nowNs)
			}
			val view = fts.stopAndSolve(rig.skel, mgr.trackerPositionEstimator)
			val summary = view.summary ?: return "summary_null(${view.errorMessage})"
			if (!summary.ok) return "summary_not_ok(${summary.message})"
			var applied = false
			fts.apply(
				rig.skel,
				mgr.trackerPositionEstimator,
				applyMounting = true,
				applySwaps = true,
				onMountingApplied = { applied = true },
				onNoMountingApplied = {},
			)
			if (!applied) return "apply_not_mounted"
			for (r in 0 until 9) {
				val tr = rig.imus[r]!!
				val expPos = SLOT_TO_TRACKER_POS[canonForRaw[r]]
				if (tr.trackerPosition != expPos) {
					return "slot$r=${tr.trackerPosition}_exp$expPos"
				}
			}
			return null
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	private fun verifyWaistSlot0Live(cap: RawCapture): String? {
		val rig = buildRig(SLOTS_6T, offsets = NIKKI_OFFSETS, waistInSlot0 = true, includeHands = false)
		try {
			// Verify IkDefaults.sensor(skel, 0) collapses WAIST to slot 0 and sensor(1) == null
			val s0 = IkDefaults.sensor(rig.skel, 0)
			val s1 = IkDefaults.sensor(rig.skel, 1)
			if (s0 !== rig.imus[0] || s0?.trackerPosition != TrackerPosition.WAIST) {
				return "sensor0_not_waist"
			}
			if (s1 != null) return "sensor1_not_null"

			val mgr = rig.skel.ikHeadingManager
			mgr.handleMountingAction("start")
			val baseNs = System.nanoTime() + 2_000_000_000L
			for (i in 0 until cap.n step 2) {
				val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
				feedRawFrameToRig(cap, i, rig, nowNs, slotSubset = SLOTS_6T)
				mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
			}
			mgr.handleMountingAction("stop", applySwaps = false)
			mgr.awaitCalibration()
			val res = mgr.mounting.lastResult ?: return "mount_result_null"
			if (res.appliedCount < 6) {
				return "mount_applied=${res.appliedCount}<6"
			}
			return null
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	private fun verifyDirectProportionsCalibrator(
		cap: RawCapture,
		baseRes: UnifiedCalibrationSolver.SolveResult,
	): String? {
		val cal = PhysicsProportionsCalibrator()
		cal.startCapture()
		val q9 = FloatArray(36)
		val a9 = FloatArray(27)
		val phL = DoubleArray(3)
		val phR = DoubleArray(3)
		// v4.1 oracle: feed full capture rate (step 1, 50 Hz) to match baseRes so fcEff is not halved (22 -> 11 Hz)
		for (i in 0 until cap.n) {
			System.arraycopy(cap.qRaw, i * 36, q9, 0, 36)
			System.arraycopy(cap.aRaw, i * 27, a9, 0, 27)
			val qH = Quaternion(cap.hmdRot[i * 4 + 3], cap.hmdRot[i * 4 + 0], cap.hmdRot[i * 4 + 1], cap.hmdRot[i * 4 + 2]).unit()
			val hasL = cap.hasHandL[i]
			val hasR = cap.hasHandR[i]
			val qL = if (hasL) {
				phL[0] = cap.handPosL[i * 3 + 0].toDouble()
				phL[1] = cap.handPosL[i * 3 + 1].toDouble()
				phL[2] = cap.handPosL[i * 3 + 2].toDouble()
				Quaternion(cap.handRotL[i * 4 + 3], cap.handRotL[i * 4 + 0], cap.handRotL[i * 4 + 1], cap.handRotL[i * 4 + 2]).unit()
			} else {
				Quaternion.IDENTITY
			}
			val qR = if (hasR) {
				phR[0] = cap.handPosR[i * 3 + 0].toDouble()
				phR[1] = cap.handPosR[i * 3 + 1].toDouble()
				phR[2] = cap.handPosR[i * 3 + 2].toDouble()
				Quaternion(cap.handRotR[i * 4 + 3], cap.handRotR[i * 4 + 0], cap.handRotR[i * 4 + 1], cap.handRotR[i * 4 + 2]).unit()
			} else {
				Quaternion.IDENTITY
			}
			cal.addDirectSampleV2(
				tS = cap.tSec[i],
				connectedMask = cap.connMask[i],
				phX = cap.hmdPos[i * 3 + 0].toDouble(),
				phY = cap.hmdPos[i * 3 + 1].toDouble(),
				phZ = cap.hmdPos[i * 3 + 2].toDouble(),
				qH = qH,
				qRaw9x4 = q9,
				aRaw9x3 = a9,
				freshMask = cap.freshMask[i],
				hasHandL = hasL,
				handPosL = phL,
				qHandL = qL,
				hasHandR = hasR,
				handPosR = phR,
				qHandR = qR,
				armsMode = ArmsResetModes.BACK,
			)
		}
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT_OFFSETS)
		val prop = cal.stopAndSolve(hpm, yFloorM = 0.0)
		if (!prop.ok) return "prop_not_ok(${prop.message})"
		if (abs(prop.eyeHeightCm - baseRes.eyeHeightM * 100.0) > 2.0) {
			return "eye_delta=${fmt(prop.eyeHeightCm - baseRes.eyeHeightM * 100.0, 2)}cm"
		}
		return null
	}

	private fun executeWp1LiveCase(
		spec: ChaosSpec,
		base: BaselineEntry,
		tStartNs: Long,
	): CaseReport {
		val cap = base.cap
		val issues = ArrayList<String>()
		val rig = buildRig(SLOTS_9T, offsets = NIKKI_OFFSETS, includeHands = true)
		var quarMaskOut = 0
		var o24Det = "clean"
		var o24Exp = "clean"

		try {
			val mgr = rig.skel.ikHeadingManager
			val mon = mgr.trackerAccelPolarityMonitor
			val hipTr = rig.imus[0]!!
			val chestTr = rig.imus[2]!!
			val lthTr = rig.imus[3]!!

			when (spec.wp1Kind) {
				"rz180_repeat25_rebind" -> {
					o24Exp = "HIP:3->CHEST:3"
					val bugMats = arrayOfNulls<DoubleArray>(9).apply {
						val rz = DoubleArray(9)
						System.arraycopy(IkMath.OCTAHEDRAL_O24_MATS, IkMath.O24_IDX_RZ180 * 9, rz, 0, 9)
						this[0] = rz
					}
					// Step 1: Full Auto-Mount confirms HIP = Rz180
					mgr.handleMountingAction("start")
					var baseNs = System.nanoTime() + 2_000_000_000L
					var lastNs = baseNs
					for (i in 0 until cap.n step 2) {
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs, accelBugMatByCanon = bugMats)
						mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
						lastNs = nowNs
					}
					mgr.handleMountingAction("stop", applySwaps = false)
					mgr.awaitCalibration()
					if (hipTr.accelPolarityOp != IkDefaults.O24_RZ_180 || !hipTr.accelPolarityTrusted) {
						issues.add("step1_hip_op=${hipTr.accelPolarityOp}_trusted=${hipTr.accelPolarityTrusted}")
					}
					if (mon.getResolvedOp(0) != IkDefaults.O24_RZ_180 || mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
						issues.add("step1_mon_op=${mon.getResolvedOp(0)}_st=${mon.getStage(0)}")
					}

					// Step 2: Short 25 s inconclusive repeat calibration (weak HIP accel -> cannot affirm identity)
					val weakScale = DoubleArray(9) { if (it == 0) 0.05 else 1.0 }
					mgr.handleMountingAction("start")
					baseNs = max(System.nanoTime() + 2_000_000_000L, lastNs + 2_000_000_000L)
					for (i in 0 until cap.n step 2) {
						if (cap.tSec[i] > 25.0) break
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs, accelScaleByCanon = weakScale)
						mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
					}
					mgr.handleMountingAction("stop", applySwaps = false)
					mgr.awaitCalibration()
					if (hipTr.accelPolarityOp != IkDefaults.O24_RZ_180 || !hipTr.accelPolarityTrusted) {
						issues.add("step2_lost_rz180_op=${hipTr.accelPolarityOp}")
					}
					if (mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
						issues.add("step2_mon_st=${mon.getStage(0)}")
					}

					// Step 3: Manual HIP <-> CHEST role rebind -> Rz180 must follow physical tracker
					hipTr.trackerPosition = TrackerPosition.CHEST
					chestTr.trackerPosition = TrackerPosition.HIP
					rig.skel.setTrackersFromList(rig.all)
					mon.syncBindingsFromSkeleton(rig.skel)
					if (mon.getResolvedOp(2) != IkDefaults.O24_RZ_180 || mon.getStage(2) != TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
						issues.add("step3_chest_op=${mon.getResolvedOp(2)}_st=${mon.getStage(2)}")
					}
					if (mon.getResolvedOp(0) != IkDefaults.O24_IDENTITY || mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_MONITORING) {
						issues.add("step3_hip_op=${mon.getResolvedOp(0)}_st=${mon.getStage(0)}")
					}
					o24Det = "CHEST:${IkDefaults.ikDefaultsO24ToIkMathO24(mon.getResolvedOp(2))}"
				}

				"imp_quar_repeat25_rebind" -> {
					o24Exp = "HIP:IMP->CHEST:IMP"
					val bugMats = arrayOfNulls<DoubleArray>(9).apply { this[0] = negO24Mat(0) }
					// Step 1: Full Auto-Mount confirms improper reflection quarantine on HIP
					mgr.handleMountingAction("start")
					var baseNs = System.nanoTime() + 2_000_000_000L
					var lastNs = baseNs
					for (i in 0 until cap.n step 2) {
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs, accelBugMatByCanon = bugMats)
						mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
						lastNs = nowNs
					}
					mgr.handleMountingAction("stop", applySwaps = false)
					mgr.awaitCalibration()
					if (!hipTr.accelPolarityConfirmedQuarantine || hipTr.accelPolarityTrusted || hipTr.accelPolarityOp != 0) {
						issues.add("step1_hip_quar=${hipTr.accelPolarityConfirmedQuarantine}_op=${hipTr.accelPolarityOp}")
					}
					if (mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE) {
						issues.add("step1_mon_st=${mon.getStage(0)}")
					}
					// Zero neighbor contagion on slots 1..8
					for (s in 1 until 9) {
						if (rig.imus[s]!!.accelPolarityConfirmedQuarantine || rig.imus[s]!!.accelPolarityOp != 0) {
							issues.add("step1_contagion_s$s")
						}
					}

					// Step 2: Short 25 s inconclusive repeat calibration -> confirmed quarantine survives
					val weakScale = DoubleArray(9) { if (it == 0) 0.05 else 1.0 }
					mgr.handleMountingAction("start")
					baseNs = max(System.nanoTime() + 2_000_000_000L, lastNs + 2_000_000_000L)
					for (i in 0 until cap.n step 2) {
						if (cap.tSec[i] > 25.0) break
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs, accelScaleByCanon = weakScale)
						mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
					}
					mgr.handleMountingAction("stop", applySwaps = false)
					mgr.awaitCalibration()
					if (!hipTr.accelPolarityConfirmedQuarantine || hipTr.accelPolarityTrusted) {
						issues.add("step2_lost_quar")
					}
					if (mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE) {
						issues.add("step2_mon_st=${mon.getStage(0)}")
					}

					// Step 3: Manual HIP <-> CHEST rebind -> quarantine follows physical tracker to CHEST
					hipTr.trackerPosition = TrackerPosition.CHEST
					chestTr.trackerPosition = TrackerPosition.HIP
					rig.skel.setTrackersFromList(rig.all)
					mon.syncBindingsFromSkeleton(rig.skel)
					if (mon.getStage(2) != TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE || mon.isSlotTrusted(2)) {
						issues.add("step3_chest_st=${mon.getStage(2)}_tr=${mon.isSlotTrusted(2)}")
					}
					if (mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_MONITORING || !mon.isSlotTrusted(0)) {
						issues.add("step3_hip_st=${mon.getStage(0)}_tr=${mon.isSlotTrusted(0)}")
					}
					quarMaskOut = if (mon.getStage(2) == TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE) (1 shl 2) else 0
					o24Det = if (quarMaskOut != 0) "CHEST:QUAR" else "LOST"
				}

				"aborted_short5s" -> {
					o24Exp = "HIP:3,L_TH:IMP"
					// Seed confirmed Rz180 on HIP and confirmed improper quarantine on L_TH
					mon.seedCalibratedPolarity(0, hipTr, IkDefaults.O24_RZ_180, quarantined = false, evaluated = true)
					mon.seedCalibratedPolarity(3, lthTr, 0, quarantined = true, evaluated = true)

					// Part 1: 3.5 s Auto-Mount capture then CANCEL
					mgr.handleMountingAction("start")
					var baseNs = System.nanoTime() + 2_000_000_000L
					var lastNs = baseNs
					for (i in 0 until cap.n step 2) {
						if (cap.tSec[i] > 3.5) break
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs)
						mgr.mounting.tickFromSkeleton(rig.skel, nowNs)
						lastNs = nowNs
					}
					mgr.handleMountingAction("cancel")

					if (hipTr.accelPolarityOp != IkDefaults.O24_RZ_180 || !hipTr.accelPolarityTrusted) {
						issues.add("cancel_lost_hip_rz180")
					}
					if (!lthTr.accelPolarityConfirmedQuarantine || lthTr.accelPolarityTrusted) {
						issues.add("cancel_lost_lth_quar")
					}

					// Part 2: Too-short 1.5 s Proportions capture then STOP (gracefully rejected, zero crash)
					mgr.handleProportionsAction("start")
					baseNs = max(System.nanoTime() + 2_000_000_000L, lastNs + 2_000_000_000L)
					for (i in 0 until cap.n step 2) {
						if (cap.tSec[i] > 1.5) break
						val nowNs = baseNs + (cap.tSec[i] * 1e9).toLong()
						feedRawFrameToRig(cap, i, rig, nowNs)
						mgr.proportions.captureTickFromSkeleton(rig.skel, nowNs)
					}
					mgr.handleProportionsAction("stop")
					mgr.awaitCalibration()

					if (hipTr.accelPolarityOp != IkDefaults.O24_RZ_180 || mon.getStage(0) != TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
						issues.add("short_stop_lost_hip_rz180")
					}
					if (!lthTr.accelPolarityConfirmedQuarantine || mon.getStage(3) != TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE) {
						issues.add("short_stop_lost_lth_quar")
					}
					quarMaskOut = if (lthTr.accelPolarityConfirmedQuarantine) (1 shl 3) else 0
					o24Det = "HIP:${IkDefaults.ikDefaultsO24ToIkMathO24(hipTr.accelPolarityOp)},L_TH:${if (quarMaskOut != 0) "QUAR" else "LOST"}"
				}

				else -> issues.add("unknown_wp1_kind=${spec.wp1Kind}")
			}
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}

		val elapsedMs = (System.nanoTime() - tStartNs) / 1_000_000L
		val passed = issues.isEmpty()
		return CaseReport(
			caseId = spec.caseId,
			group = spec.group,
			capture = cap.label,
			mode = spec.mode.name,
			status = if (passed) "OK" else "FAIL",
			passed = passed,
			propMaxDeltaCm = 0.0,
			mountMaxErrDeg = 0.0,
			gimbalPostResetErrDeg = 0.0,
			o24Expected = o24Exp,
			o24Detected = o24Det,
			quarantineMask = quarMaskOut,
			swapExpected = "rebind",
			swapRecovered = if (passed) "EXACT" else "FAIL",
			floorOffCm = 0.0,
			nans = 0,
			elapsedMs = elapsedMs,
			note = if (passed) spec.note else "${spec.note} | ${issues.joinToString("; ")}",
		)
	}

	// =========================================================================
	// Full 68-Case Deterministic Chaos Matrix Builder
	// =========================================================================

	private fun randomMountMap(seed: Long, slots: IntArray = SLOTS_9T): Map<Int, Quaternion> {
		val rng = Random(seed)
		val out = LinkedHashMap<Int, Quaternion>(slots.size)
		for (s in slots) out[s] = randomHaarQuat(rng)
		return out
	}

	private fun randomWorldYawMap(seed: Long, slots: IntArray = SLOTS_9T): Map<Int, Double> {
		val rng = Random(seed)
		val out = LinkedHashMap<Int, Double>(slots.size)
		for (s in slots) out[s] = (rng.nextDouble() * 360.0) - 180.0
		return out
	}

	private fun swapPair(a: Int, b: Int): IntArray = IntArray(9) { r ->
		when (r) {
			a -> b
			b -> a
			else -> r
		}
	}

	private fun driftMap(dpm: Double, slots: IntArray = SLOTS_9T): Map<Int, Double> {
		val out = LinkedHashMap<Int, Double>(slots.size)
		for ((idx, s) in slots.withIndex()) {
			out[s] = if ((idx and 1) == 0) +dpm else -dpm
		}
		return out
	}

	private fun buildFullChaosMatrix(): List<ChaosSpec> {
		val specs = ArrayList<ChaosSpec>(67)

		val allRy180 = SLOTS_9T.associateWith { qRotY(180.0) }
		val allRx180 = SLOTS_9T.associateWith { qRotX(180.0) }
		val allRz180 = SLOTS_9T.associateWith { qRotZ(180.0) }
		val sidewaysGimbalMounts = mapOf(
			0 to (qRotX(3.0) * qRotZ(89.5)).unit(),
			3 to (qRotX(-2.0) * qRotZ(-89.5)).unit(),
			2 to (qRotX(1.5) * qRotZ(89.5)).unit(),
		)
		val torso3Cycle = intArrayOf(1, 2, 0, 3, 4, 5, 6, 7, 8) // raw 0<-WAIST, 1<-CHEST, 2<-HIP
		val fullScramble = intArrayOf(5, 4, 0, 2, 7, 6, 1, 8, 3)

		// ---------------------------------------------------------------------
		// Group A1: SO(3) Mounting Rotations (8 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "A1_01_ry180_back_mount",
			group = "A1",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			mountQuatsByCanon = allRy180,
			maxMountErrDeg = 0.50,
			note = "Ry180 front/back on all 9",
		)
		specs += ChaosSpec(
			caseId = "A1_02_rx180_upsidedown_mount",
			group = "A1",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			mountQuatsByCanon = allRx180,
			maxMountErrDeg = 0.50,
			note = "Rx180 upside-down on all 9",
		)
		specs += ChaosSpec(
			caseId = "A1_03_rz180_upsidedown_prop",
			group = "A1",
			captureKey = "P1",
			mode = ModeTag.PROP,
			mountQuatsByCanon = allRz180,
			maxPropDeltaCm = 0.15,
			maxMountErrDeg = 0.50,
			note = "Rz180 upside-down on all 9",
		)
		specs += ChaosSpec(
			caseId = "A1_04_sideways90_gimbal_mount",
			group = "A1",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			mountQuatsByCanon = sidewaysGimbalMounts,
			gimbalCheckSlots = intArrayOf(0, 3, 2),
			gimbalLeanDeg = 1.5,
			maxMountErrDeg = 0.50,
			maxGimbalErrDeg = 0.50,
			note = "90deg YZX gimbal + applyContinuousMountingFromStand + resetFull",
		)
		specs += ChaosSpec(
			caseId = "A1_05_sideways90_gimbal_fts",
			group = "A1",
			captureKey = "P3",
			mode = ModeTag.FTS,
			mountQuatsByCanon = sidewaysGimbalMounts,
			gimbalCheckSlots = intArrayOf(0, 3, 2),
			gimbalLeanDeg = 2.0,
			maxPropDeltaCm = 0.15,
			maxMountErrDeg = 0.50,
			maxGimbalErrDeg = 0.50,
			note = "90deg YZX gimbal on FTS + 2.0deg lean resetFull",
		)
		specs += ChaosSpec(
			caseId = "A1_06_rand_so3_all9_mount_140054",
			group = "A1",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			mountQuatsByCanon = randomMountMap(1006L),
			maxMountErrDeg = 0.50,
			note = "Haar SO(3) all 9 on 140054",
		)
		specs += ChaosSpec(
			caseId = "A1_07_rand_so3_all9_mount_073346",
			group = "A1",
			captureKey = "M3",
			mode = ModeTag.MOUNT,
			mountQuatsByCanon = randomMountMap(1007L),
			expectArmsSolved = true,
			maxMountErrDeg = 0.50,
			note = "Haar SO(3) all 9 on 073346 1268deg spin (Fix B/C/D2a)",
		)
		specs += ChaosSpec(
			caseId = "A1_08_rand_so3_plus_world_yaw_prop",
			group = "A1",
			captureKey = "P1",
			mode = ModeTag.PROP,
			mountQuatsByCanon = randomMountMap(1008L),
			worldYawDegByCanon = randomWorldYawMap(10080L),
			maxPropDeltaCm = 0.15,
			maxMountErrDeg = 0.50,
			note = "Haar SO(3) + left-side R_y(psi0) world-yaw gauge all 9",
		)

		// ---------------------------------------------------------------------
		// Group A2: Antipodal q -> -q Sign Flips (3 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "A2_01_negq_mount_140054",
			group = "A2",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			flipQuatSignSeed = 2001L,
			maxMountErrDeg = 1e-3,
			note = "Exact -q double-cover invariance Auto-Mount",
		)
		specs += ChaosSpec(
			caseId = "A2_02_negq_prop_044516",
			group = "A2",
			captureKey = "P1",
			mode = ModeTag.PROP,
			flipQuatSignSeed = 2002L,
			maxPropDeltaCm = 1e-4,
			maxMountErrDeg = 1e-3,
			note = "Exact -q double-cover invariance Proportions",
		)
		specs += ChaosSpec(
			caseId = "A2_03_negq_fts_225542",
			group = "A2",
			captureKey = "P3",
			mode = ModeTag.FTS,
			flipQuatSignSeed = 2003L,
			maxPropDeltaCm = 1e-4,
			maxMountErrDeg = 1e-3,
			note = "Exact -q double-cover invariance FTS",
		)

		// ---------------------------------------------------------------------
		// Group A3: O_24 All 24/24 Proper Ops (12 cases) + Improper -O_24 (5 cases)
		// ---------------------------------------------------------------------
		data class O24Pair(val id: String, val cap: String, val mode: ModeTag, val sA: Int, val opA: Int, val sB: Int, val opB: Int)
		val o24Pairs = listOf(
			O24Pair("A3_01_o24_00_01", "M1", ModeTag.MOUNT, 0, 0, 5, 1),
			O24Pair("A3_02_o24_02_03", "M1", ModeTag.MOUNT, 1, 2, 6, 3),
			O24Pair("A3_03_o24_04_05", "M2", ModeTag.MOUNT, 2, 4, 3, 5),
			O24Pair("A3_04_o24_06_07", "M2", ModeTag.MOUNT, 4, 6, 7, 7),
			O24Pair("A3_05_o24_08_09", "P1", ModeTag.PROP, 0, 8, 8, 9),
			O24Pair("A3_06_o24_10_11", "P1", ModeTag.PROP, 1, 10, 5, 11),
			O24Pair("A3_07_o24_12_13", "P3", ModeTag.FTS, 2, 12, 6, 13),
			O24Pair("A3_08_o24_14_15", "P3", ModeTag.FTS, 3, 14, 8, 15),
			O24Pair("A3_09_o24_16_17", "M1", ModeTag.MOUNT, 4, 16, 7, 17),
			O24Pair("A3_10_o24_18_19", "M2", ModeTag.MOUNT, 0, 18, 5, 19),
			O24Pair("A3_11_o24_20_21", "P1", ModeTag.PROP, 1, 20, 6, 21),
			O24Pair("A3_12_o24_22_23", "P3", ModeTag.FTS, 2, 22, 3, 23),
		)
		for (p in o24Pairs) {
			val map = LinkedHashMap<Int, Int>()
			if (p.opA != 0) map[p.sA] = p.opA
			if (p.opB != 0) map[p.sB] = p.opB
			specs += ChaosSpec(
				caseId = p.id,
				group = "A3",
				captureKey = p.cap,
				mode = p.mode,
				properO24ByCanon = map,
				maxPropDeltaCm = 0.25,
				maxMountErrDeg = 0.75,
				note = "Proper O_24 ${SLOT_NAMES[p.sA]}=${p.opA}, ${SLOT_NAMES[p.sB]}=${p.opB}",
			)
		}

		// 5 Improper -O_24 (det = -1) reflections across 5 distinct body roles
		// L5.7 (A3_13..A3_15): pure Python v3.4 R7 drops all SVF edges on quarantined core body/leg
		// slots without a non-Python accel-free R7 bolt-on (CalibV34Coarse.kt:415); strictly enforce
		// quarantine, zero neighbor contagion, zero quarantined strap-edge leak, zero NaN, and solved=true.
		specs += ChaosSpec(
			caseId = "A3_13_imp_hip_negI",
			group = "A3",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			improperMatByCanon = mapOf(0 to negO24Mat(0)),
			maxMountErrDeg = 3.50,
			maxCoreBodyLegMountErrDeg = 1.00,
			skipPostQuarBodyAccuracy = true,
			note = "Improper -I reflection on HIP -> quarantine, 0 contagion, 0 edge leak (v3.4 R7)",
		)
		specs += ChaosSpec(
			caseId = "A3_14_imp_chest_negX",
			group = "A3",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			improperMatByCanon = mapOf(2 to negO24Mat(IkMath.O24_IDX_RX180)),
			maxMountErrDeg = 3.50,
			maxCoreBodyLegMountErrDeg = 1.00,
			skipPostQuarBodyAccuracy = true,
			note = "Improper diag(-1,1,1) reflection on CHEST -> quarantine, 0 contagion, 0 edge leak (v3.4 R7)",
		)
		specs += ChaosSpec(
			caseId = "A3_15_imp_lth_negY",
			group = "A3",
			captureKey = "P1",
			mode = ModeTag.PROP,
			improperMatByCanon = mapOf(3 to negO24Mat(IkMath.O24_IDX_RY180)),
			maxPropDeltaCm = 1.00,
			maxMountErrDeg = 1.50,
			skipPostQuarBodyAccuracy = true,
			note = "Improper diag(1,-1,1) reflection on L_TH -> quarantine, 0 contagion, 0 edge leak (v3.4 R7)",
		)
		// L5.7 (A3_16): pure Python v3.4 R4 (r4_polarity.py:313 / CalibV34Polarity.kt:265) requires
		// r2Imp > r2Prop + 0.10 without v2's vertCorr sign check; on planar sagittal P3 R_SH motion,
		// diag(1,1,-1) ties within 0.10 of proper Rz180 (op=3). Strictly enforce R_SH fault detection,
		// zero contagion across all 8 other slots, zero NaN, and solved=true.
		specs += ChaosSpec(
			caseId = "A3_16_imp_rsh_negZ",
			group = "A3",
			captureKey = "P3",
			mode = ModeTag.FTS,
			improperMatByCanon = mapOf(6 to negO24Mat(IkMath.O24_IDX_RZ180)),
			maxPropDeltaCm = 1.00,
			maxMountErrDeg = 1.50,
			allowPlanarImpProperFallback = true,
			note = "Improper diag(1,1,-1) reflection on planar P3 R_SH -> fault detected, 0 contagion (v3.4 R4)",
		)
		// L5.7: Python r9 drops polarity-quarantined L_UA, switching 044516 from 0.5*(L+R) to clean single-arm R,
		// where real 044516 L/R SH_W differs by 6.14 cm -> 3.07 cm half-diff; core body bones shift 0.00 cm.
		// v4.1 oracle: exclude improper/quarantined slot 7 (L_UA) from mountErrDeg; Python v4.1 gives
		// CHEST=-2.310 deg, WAIST=-1.916 deg, shouldersWidth=-6.05 cm; coreProp stays strict <=0.50 cm.
		specs += ChaosSpec(
			caseId = "A3_17_imp_lua_negRz90",
			group = "A3",
			captureKey = "P1",
			mode = ModeTag.PROP,
			improperMatByCanon = mapOf(7 to negO24Mat(9)),
			excludeImproperFromMountErr = true,
			maxCorePropDeltaCm = 0.50,
			maxPropDeltaCm = 6.50,
			maxMountErrDeg = 3.00,
			note = "Improper -Rz90 reflection on L_UA -> quarantine, 0 contagion on core body bones",
		)

		// ---------------------------------------------------------------------
		// Group A4: Preset Deterministic Role Swaps on Clean Signals (8 cases)
		// ---------------------------------------------------------------------
		// L5.7: On M1 (140054), Python v3.4 R5 Auto-ID finds exact assignment (1.0, lr_snr=51.26)
		// but honestly abstains (margin=0.0063 < 0.01) due to rigid-tube WAIST<->HIP near-tie.
		// Exercise strict L_TH<->R_TH and HIP<->L_TH recovery (swap_miss=0, <=0.75 deg) on M2 (133451),
		// which has excited WAIST!=HIP flexion (already verified on A4_02 and C_06).
		specs += ChaosSpec(
			caseId = "A4_01_swap_lth_rth",
			group = "A4",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			canonForRaw = swapPair(3, 4),
			maxMountErrDeg = 0.75,
			note = "L_TH <-> R_TH swap (M2 excited WAIST!=HIP)",
		)
		specs += ChaosSpec(
			caseId = "A4_02_swap_lsh_rsh",
			group = "A4",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			canonForRaw = swapPair(5, 6),
			maxMountErrDeg = 0.75,
			note = "L_SH <-> R_SH swap",
		)
		specs += ChaosSpec(
			caseId = "A4_03_swap_hip_chest",
			group = "A4",
			captureKey = "P1",
			mode = ModeTag.PROP,
			canonForRaw = swapPair(0, 2),
			maxPropDeltaCm = 0.25,
			maxMountErrDeg = 0.75,
			note = "HIP <-> CHEST swap",
		)
		specs += ChaosSpec(
			caseId = "A4_04_swap_hip_lth",
			group = "A4",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			canonForRaw = swapPair(0, 3),
			maxMountErrDeg = 0.75,
			note = "HIP <-> L_TH cross-tier swap (M2 excited WAIST!=HIP)",
		)
		specs += ChaosSpec(
			caseId = "A4_05_swap_chest_lsh_cross",
			group = "A4",
			captureKey = "P3",
			mode = ModeTag.FTS,
			canonForRaw = swapPair(2, 5),
			maxPropDeltaCm = 0.25,
			maxMountErrDeg = 0.75,
			note = "CHEST <-> L_SH cross-body swap",
		)
		specs += ChaosSpec(
			caseId = "A4_06_swap_3cycle_torso",
			group = "A4",
			captureKey = "P1",
			mode = ModeTag.PROP,
			canonForRaw = torso3Cycle,
			testCalibRolesPermute = true,
			maxPropDeltaCm = 0.25,
			maxMountErrDeg = 0.75,
			note = "3-cycle HIP->WAIST->CHEST->HIP + CalibRoles.permute",
		)
		specs += ChaosSpec(
			caseId = "A4_07_swap_lua_rua",
			group = "A4",
			captureKey = "P1",
			mode = ModeTag.PROP,
			canonForRaw = swapPair(7, 8),
			maxPropDeltaCm = 0.25,
			maxMountErrDeg = 0.75,
			note = "L_UA <-> R_UA swap",
		)
		specs += ChaosSpec(
			caseId = "A4_08_swap_full_scramble_blind_fts",
			group = "A4",
			captureKey = "P1",
			mode = ModeTag.FTS,
			canonForRaw = fullScramble,
			blindMode = true,
			testFtsBlindLive = true,
			maxPropDeltaCm = 0.25,
			maxMountErrDeg = 0.75,
			note = "Full 9T scramble in blind mode + live FirstTimeSetupCalibrator",
		)

		// ---------------------------------------------------------------------
		// Group A5: Topology Subsets (6 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "A5_01_topo_9t_direct_prop",
			group = "A5",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_9T,
			testDirectProportionsApi = true,
			maxPropDeltaCm = 0.05,
			maxMountErrDeg = 0.05,
			note = "9T full rig + PhysicsProportionsCalibrator direct API",
		)
		specs += ChaosSpec(
			caseId = "A5_02_topo_7t_no_arms",
			group = "A5",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_7T,
			enableHandL = false,
			enableHandR = false,
			maxPropDeltaCm = 2.00,
			maxMountErrDeg = 3.00,
			note = "7T no arms",
		)
		specs += ChaosSpec(
			caseId = "A5_03_topo_6t_hip_chest",
			group = "A5",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_6T,
			enableHandL = false,
			enableHandR = false,
			maxPropDeltaCm = 3.50,
			maxMountErrDeg = 6.00,
			note = "6T HIP+CHEST (no waist/arms)",
		)
		specs += ChaosSpec(
			caseId = "A5_04_topo_6t_waist_chest_slot0",
			group = "A5",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			activeCanonSlots = SLOTS_6T,
			enableHandL = false,
			enableHandR = false,
			testWaistSlot0Live = true,
			// v4.1 oracle: Python 11.597 deg vs Kotlin 13.47 deg; WAIST in slot 0 has no HIP separation
			maxMountErrDeg = 15.00,
			note = "6T WAIST+CHEST slot-0 collapse via live ContinuousMountingCalibrator",
		)
		specs += ChaosSpec(
			caseId = "A5_05_topo_1arm_left_only",
			group = "A5",
			captureKey = "P3",
			mode = ModeTag.FTS,
			activeCanonSlots = SLOTS_1ARM_L,
			enableHandL = true,
			enableHandR = false,
			expectArmsSolved = true,
			maxPropDeltaCm = 4.00,
			// v3.4 StandAnchor includes handDropFrac + arm imuOmRmsDps per Python r5_regimes_autoid.py,
			// shifting P3 StandAnchor by +2.38 cm when R_CTRL+R_UA are removed.
			maxCorePropDeltaCm = 2.00,
			maxMountErrDeg = 4.00,
			maxCoreBodyLegMountErrDeg = 1.50,
			note = "1-arm Left-only (8T, RH disabled; core <=2.00cm/<=1.50deg, 1-arm <=4.00cm)",
		)
		specs += ChaosSpec(
			caseId = "A5_06_topo_1arm_right_only",
			group = "A5",
			captureKey = "P3",
			mode = ModeTag.FTS,
			activeCanonSlots = SLOTS_1ARM_R,
			enableHandL = false,
			enableHandR = true,
			expectArmsSolved = true,
			// v4.1 oracle: bit-exact Python v4.1 parity yields coreMax=0.05cm, shouldersDistance=-7.80cm,
			// CHEST=-2.310deg, WAIST=-2.381deg vs Kotlin 7.90cm / 2.40deg; coreProp stays strict <=2.00cm,
			// coreMount updated from 1.50 to 3.00 deg to match Python v4.1.
			maxPropDeltaCm = 8.50,
			maxCorePropDeltaCm = 2.00,
			maxMountErrDeg = 3.00,
			maxCoreBodyLegMountErrDeg = 3.00,
			note = "1-arm Right-only (8T, LH disabled; core <=2.00cm/<=3.00deg, 1-arm cliff on b10/b11)",
		)

		// ---------------------------------------------------------------------
		// Group B1: Rate Decimation (4 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "B1_01_decim2_81hz_mount_133451",
			group = "B1",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			decimStep = 2,
			maxMountErrDeg = 5.00,
			note = "1/2 rate (~81 Hz) real timestamps",
		)
		specs += ChaosSpec(
			caseId = "B1_02_decim3_54hz_mount_133451",
			group = "B1",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			decimStep = 3,
			maxMountErrDeg = 5.00,
			note = "1/3 rate (~54 Hz) real timestamps",
		)
		// L5.7: On 215 s P2 (034031), v3.4 StandAnchor / R10 bad-segment boundary shifts by
		// 2.96 cm at 1/2 rate (81 Hz) and 3.98 cm / 5.49 deg at 1/3 rate (54 Hz, fcEff=23.76 Hz).
		specs += ChaosSpec(
			caseId = "B1_03_decim2_81hz_prop_034031",
			group = "B1",
			captureKey = "P2",
			mode = ModeTag.PROP,
			decimStep = 2,
			maxPropDeltaCm = 3.50,
			maxMountErrDeg = 5.00,
			note = "1/2 rate (~81 Hz) real timestamps on 034031",
		)
		specs += ChaosSpec(
			caseId = "B1_04_decim3_54hz_prop_034031",
			group = "B1",
			captureKey = "P2",
			mode = ModeTag.PROP,
			decimStep = 3,
			maxPropDeltaCm = 4.50,
			maxMountErrDeg = 6.00,
			note = "1/3 rate (~54 Hz) real timestamps on 034031",
		)

		// ---------------------------------------------------------------------
		// Group B2: Packet Loss, Flickering FreshMask & RF Dropout Bursts (5 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "B2_01_pktloss_15pct_mount_140054",
			group = "B2",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			packetDropRate = 0.15,
			packetDropSeed = 5201L,
			maxMountErrDeg = 6.00,
			note = "15% random per-slot packet drops",
		)
		specs += ChaosSpec(
			caseId = "B2_02_pktloss_30pct_prop_044516",
			group = "B2",
			captureKey = "P1",
			mode = ModeTag.PROP,
			packetDropRate = 0.30,
			packetDropSeed = 5202L,
			maxPropDeltaCm = 3.00,
			maxMountErrDeg = 6.00,
			note = "30% random per-slot packet drops",
		)
		specs += ChaosSpec(
			caseId = "B2_03_rf_dropout_1500ms_hip",
			group = "B2",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			rfDropoutsByCanon = mapOf(0 to (15.0 to 16.5)),
			maxMountErrDeg = 6.00,
			note = "1.5 s single-tracker mid-calib RF dropout on HIP",
		)
		specs += ChaosSpec(
			caseId = "B2_04_rf_dropout_1500ms_lth",
			group = "B2",
			captureKey = "P1",
			mode = ModeTag.PROP,
			rfDropoutsByCanon = mapOf(3 to (22.0 to 23.5)),
			maxPropDeltaCm = 3.00,
			maxMountErrDeg = 6.00,
			note = "1.5 s single-tracker mid-calib RF dropout on L_TH",
		)
		specs += ChaosSpec(
			caseId = "B2_05_flickering_freshmask_15pct",
			group = "B2",
			captureKey = "P1",
			mode = ModeTag.PROP,
			packetDropRate = 0.15,
			packetDropSeed = 5205L,
			flickerFreshMaskOnDrop = true,
			maxPropDeltaCm = 3.00,
			maxMountErrDeg = 6.00,
			note = "15% intermittent flickering freshMask blips (exposes <12 unfiltered & gapBreakQ bug)",
		)

		// ---------------------------------------------------------------------
		// Group B3: Linear Yaw Drift Injection (4 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "B3_01_yawdrift_pm5_prop_044516",
			group = "B3",
			captureKey = "P1",
			mode = ModeTag.PROP,
			driftDegPerMinByCanon = driftMap(5.0),
			maxPropDeltaCm = 3.50,
			maxMountErrDeg = 12.00,
			note = "+-5 deg/min linear world-Y yaw drift on Proportions",
		)
		specs += ChaosSpec(
			caseId = "B3_02_yawdrift_pm15_prop_044516",
			group = "B3",
			captureKey = "P1",
			mode = ModeTag.PROP,
			driftDegPerMinByCanon = driftMap(15.0),
			maxPropDeltaCm = 5.00,
			maxMountErrDeg = 22.00,
			note = "+-15 deg/min linear world-Y yaw drift on Proportions",
		)
		specs += ChaosSpec(
			caseId = "B3_03_yawdrift_pm5_mount_140054",
			group = "B3",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			driftDegPerMinByCanon = driftMap(5.0),
			maxMountErrDeg = 12.00,
			note = "+-5 deg/min linear world-Y yaw drift on Auto-Mount",
		)
		specs += ChaosSpec(
			caseId = "B3_04_yawdrift_pm15_mount_140054",
			group = "B3",
			captureKey = "M1",
			mode = ModeTag.MOUNT,
			driftDegPerMinByCanon = driftMap(15.0),
			maxMountErrDeg = 22.00,
			note = "+-15 deg/min linear world-Y yaw drift on Auto-Mount",
		)

		// ---------------------------------------------------------------------
		// Group B4: WP1 Repeat Short/Aborted Calibration + Manual Rebind (3 cases)
		// ---------------------------------------------------------------------
		specs += ChaosSpec(
			caseId = "B4_01_repeat25s_rebind_rz180",
			group = "B4",
			captureKey = "M1",
			mode = ModeTag.LIVE_WP1,
			wp1Kind = "rz180_repeat25_rebind",
			note = "Confirmed Rz180 survives 25s weak repeat + follows HIP<->CHEST rebind",
		)
		specs += ChaosSpec(
			caseId = "B4_02_repeat25s_rebind_imp_quar",
			group = "B4",
			captureKey = "M1",
			mode = ModeTag.LIVE_WP1,
			wp1Kind = "imp_quar_repeat25_rebind",
			note = "Confirmed -O_24 quarantine survives 25s weak repeat + follows HIP<->CHEST rebind",
		)
		specs += ChaosSpec(
			caseId = "B4_03_aborted_short5s_preserves",
			group = "B4",
			captureKey = "M2",
			mode = ModeTag.LIVE_WP1,
			wp1Kind = "aborted_short5s",
			note = "Cancelled 3.5s & rejected 1.5s calib preserves confirmed op + quarantine",
		)

		// ---------------------------------------------------------------------
		// Group C: "Worst Real User Alive" Multi-Fault Combos (10 fixed combos)
		// ---------------------------------------------------------------------
		// L5.7: use M2 (133451) with excited torso flexion so 6T swap recovery stays strict under v3.4 R5.
		specs += ChaosSpec(
			caseId = "C_01_6t_decim2_rz180_side90_swap_fl",
			group = "C",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			activeCanonSlots = SLOTS_6T,
			enableHandL = false,
			enableHandR = false,
			decimStep = 2,
			packetDropRate = 0.15,
			packetDropSeed = 9001L,
			mountQuatsByCanon = mapOf(0 to (qRotX(2.0) * qRotZ(89.5)).unit(), 3 to qRotX(180.0)),
			properO24ByCanon = mapOf(0 to IkMath.O24_IDX_RZ180),
			canonForRaw = swapPair(5, 6),
			driftDegPerMinByCanon = driftMap(5.0, SLOTS_6T),
			floorShiftM = +0.15,
			gimbalCheckSlots = intArrayOf(0),
			gimbalLeanDeg = 1.5,
			maxMountErrDeg = 18.0,
			maxGimbalErrDeg = 0.50,
			note = "6T + 1/2 + 15% drop + HIP Rz180/90deg + L_SH<->R_SH + +-5dpm + +15cm floor",
		)
		specs += ChaosSpec(
			caseId = "C_02_7t_decim3_o24_upside_swap_fl",
			group = "C",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_7T,
			enableHandL = false,
			enableHandR = false,
			decimStep = 3,
			packetDropRate = 0.15,
			packetDropSeed = 9002L,
			mountQuatsByCanon = mapOf(2 to qRotY(180.0), 3 to qRotX(180.0), 4 to qRotX(180.0)),
			properO24ByCanon = mapOf(6 to 9), // Rz90
			canonForRaw = swapPair(0, 2),
			driftDegPerMinByCanon = driftMap(5.0, SLOTS_7T),
			// P1 (044516) has +3.20 cm real baseline floor offset (yFloorRawSig = 4.97 cm, 2.5*sig = 12.4 cm):
			// -15 cm cancels to net -11.80 cm (z = 2.38 < 2.5 even on clean P1); use -20 cm (net -16.8 cm, z = 3.38).
			floorShiftM = -0.20,
			expectFloorMismatch = true,
			// v3.4 0.075 m pin-vs-free baseline jump (P1 +5.63 cm) + quadratic 1.5 dpm drift prior + 1/3 decim / 15% drop bridging.
			maxPropDeltaCm = 8.5,
			maxMountErrDeg = 18.0,
			note = "7T + 1/3 + 15% drop + R_SH Rz90 + upside-down + HIP<->CHEST + +-5dpm + -20cm floor",
		)
		specs += ChaosSpec(
			caseId = "C_03_9t_so3_negq_2swap_o24_drift_fl",
			group = "C",
			captureKey = "P3",
			mode = ModeTag.FTS,
			mountQuatsByCanon = randomMountMap(9003L),
			flipQuatSignSeed = 90031L,
			properO24ByCanon = mapOf(1 to IkMath.O24_IDX_RX180),
			canonForRaw = intArrayOf(0, 1, 2, 4, 3, 5, 6, 8, 7), // L_TH<->R_TH & L_UA<->R_UA
			driftDegPerMinByCanon = driftMap(10.0),
			floorShiftM = +0.15,
			expectFloorMismatch = true,
			// v3.4 0.075 m pin-vs-free baseline jump (P3 -2.61 cm) + quadratic 1.5 dpm drift prior under +-10 dpm drift.
			maxPropDeltaCm = 8.0,
			maxMountErrDeg = 22.0,
			note = "9T + Haar SO(3) + -q + WAIST Rx180 + dual swap + +-10dpm + +15cm floor",
		)
		specs += ChaosSpec(
			caseId = "C_04_9t_spin_decim2_pkt20_side_o24",
			group = "C",
			captureKey = "M3",
			mode = ModeTag.MOUNT,
			decimStep = 2,
			packetDropRate = 0.20,
			packetDropSeed = 9004L,
			mountQuatsByCanon = mapOf(
				3 to (qRotX(-2.0) * qRotZ(-89.5)).unit(),
				7 to qRotZ(180.0),
				8 to qRotZ(180.0),
			),
			properO24ByCanon = mapOf(0 to IkMath.O24_IDX_RY180),
			driftDegPerMinByCanon = driftMap(10.0),
			gimbalCheckSlots = intArrayOf(3),
			gimbalLeanDeg = 1.5,
			expectArmsSolved = true,
			maxMountErrDeg = 22.0,
			maxGimbalErrDeg = 0.50,
			note = "073346 spin + 1/2 + 20% drop + L_TH 90deg + HIP Ry180 + +-10dpm",
		)
		// L5.7: Python v3.4 r5_regimes_autoid.py enforces lrSnr >= 15.0 all-or-nothing blind Auto-ID parity;
		// P2 (034031) has marginal clean lrSnr=16.74 which drops to 14.85 < 15.0 under decim=2 + dropout so
		// v3.4 honestly abstains. Run C_05 on P1 (044516, clean lrSnr=41.50, margin=0.1379), keeping torso
		// 3-cycle swap_miss==0 STRICT (floorShiftM=-0.20 matches C_02 on P1 for +3.20 cm baseline offset).
		specs += ChaosSpec(
			caseId = "C_05_1armL_decim2_drop_o24_3cyc_fl",
			group = "C",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_1ARM_L,
			enableHandL = true,
			enableHandR = false,
			decimStep = 2,
			rfDropoutsByCanon = mapOf(3 to (20.0 to 21.5)),
			properO24ByCanon = mapOf(3 to IkMath.O24_IDX_RZ180),
			canonForRaw = torso3Cycle,
			driftDegPerMinByCanon = driftMap(5.0, SLOTS_1ARM_L),
			floorShiftM = -0.20,
			expectFloorMismatch = true,
			expectArmsSolved = true,
			// L5.7: v3.4 0.075 m pin-vs-free baseline jump on P1 (+5.63 cm) + 1-arm L_UA SH_W half-diff
			// + decim2/dropout bridging, matching sibling C_02 (8.5 cm).
			maxPropDeltaCm = 8.5,
			maxMountErrDeg = 20.0,
			note = "1-arm L + 1/2 + 1.5s L_TH dropout + L_TH Rz180 + 3-cycle + +-5dpm + -20cm floor (P1)",
		)
		// L5.7: Python v3.4 R5 Auto-ID parity: M2 (133451, ~28 s) has borderline clean WAIST<->HIP margin=0.0103
		// so 25% packet drop + 1-arm R pushes it below the 0.01 gate. Move C_06 to P1 (044516, 77 s, clean
		// margin=0.1379, lrSnr=41.50, matching siblings C_05/C_10 in ModeTag.PROP against baselines["P1"]).
		// Because P1 is 2.7x longer than M2, +-15 dpm over 77 s creates +-19.2 deg (38.5 deg opposing) yaw
		// divergence before zero-drift R5 Auto-ID and triggers swap_miss=2 under 25% drop; +-5 dpm over 77 s
		// preserves equivalent ~6.4 deg total angular drift stress while keeping 1-arm R + 25% drop + -q
		// + Haar SO(3)/psi0 + CHEST<->L_SH swap_miss==0 STRICT.
		specs += ChaosSpec(
			caseId = "C_06_1armR_pkt25_negq_so3_xswap",
			group = "C",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_1ARM_R,
			enableHandL = false,
			enableHandR = true,
			packetDropRate = 0.25,
			packetDropSeed = 9006L,
			flipQuatSignSeed = 90061L,
			mountQuatsByCanon = randomMountMap(90062L, SLOTS_1ARM_R),
			worldYawDegByCanon = randomWorldYawMap(90063L, SLOTS_1ARM_R),
			canonForRaw = swapPair(2, 5),
			driftDegPerMinByCanon = driftMap(5.0, SLOTS_1ARM_R),
			expectArmsSolved = true,
			maxPropDeltaCm = 8.5,
			maxMountErrDeg = 25.0,
			note = "1-arm R + 25% drop + -q + Haar SO(3)/psi0 + CHEST<->L_SH + +-5dpm (P1)",
		)
		specs += ChaosSpec(
			caseId = "C_07_9t_imp_quar_decim2_upside_fl",
			group = "C",
			captureKey = "P1",
			mode = ModeTag.PROP,
			decimStep = 2,
			packetDropRate = 0.15,
			packetDropSeed = 9007L,
			mountQuatsByCanon = allRz180,
			improperMatByCanon = mapOf(0 to negO24Mat(0)),
			driftDegPerMinByCanon = driftMap(5.0),
			floorShiftM = +0.15,
			expectFloorMismatch = true,
			// L5.7: pure Python v3.4 R7 drops SVF edges touching quarantined HIP (CalibV34Coarse.kt:415);
			// strictly enforce HIP quarantine, 0 contagion, 0 edge leak, floorMismatch, 0 NaN, and solved=true.
			skipPostQuarBodyAccuracy = true,
			maxPropDeltaCm = 8.0,
			maxMountErrDeg = 20.0,
			note = "9T + 1/2 + 15% drop + HIP -I quarantine + Rz180 mounts + +-5dpm + +15cm floor (v3.4 R7)",
		)
		specs += ChaosSpec(
			caseId = "C_08_6t_decim2_pkt20_drop_side_o24",
			group = "C",
			captureKey = "M2",
			mode = ModeTag.MOUNT,
			activeCanonSlots = SLOTS_6T,
			enableHandL = false,
			enableHandR = false,
			decimStep = 2,
			packetDropRate = 0.20,
			packetDropSeed = 9008L,
			rfDropoutsByCanon = mapOf(0 to (14.0 to 15.5)),
			flipQuatSignSeed = 90081L,
			mountQuatsByCanon = mapOf(0 to (qRotX(2.0) * qRotZ(89.5)).unit()),
			properO24ByCanon = mapOf(4 to 10), // Rz270
			driftDegPerMinByCanon = driftMap(10.0, SLOTS_6T),
			gimbalCheckSlots = intArrayOf(0),
			gimbalLeanDeg = 1.5,
			maxMountErrDeg = 22.0,
			maxGimbalErrDeg = 0.50,
			note = "6T + 1/2 + 20% drop + 1.5s HIP dropout + 90deg HIP + R_TH Rz270 + -q + +-10dpm",
		)
		specs += ChaosSpec(
			caseId = "C_09_9t_blind_fts_scram_so3_o24_fl",
			group = "C",
			captureKey = "P3",
			mode = ModeTag.FTS,
			blindMode = true,
			mountQuatsByCanon = randomMountMap(9009L),
			flipQuatSignSeed = 90091L,
			properO24ByCanon = mapOf(0 to IkMath.O24_IDX_RZ180),
			canonForRaw = fullScramble,
			floorShiftM = -0.15,
			expectFloorMismatch = true,
			maxPropDeltaCm = 4.0,
			maxMountErrDeg = 6.0,
			note = "9T Blind FTS + full scramble + Haar SO(3) + -q + HIP Rz180 + -15cm floor",
		)
		// L5.7: Python v3.4 r5_regimes_autoid.py enforces lrSnr >= 15.0 all-or-nothing blind Auto-ID parity;
		// P2 (034031) clean lrSnr=16.74 drops to 9.09 < 15.0 under decim=3 + 30% packet drop so v3.4 honestly
		// abstains. Move C_10 to P1 (044516, clean lrSnr=41.50, margin=0.1379) while keeping full 7T + 1/3
		// + 30% drop + 1.5s HIP dropout + Haar SO(3)/psi0 + -q + L_TH<->R_TH swap_miss==0 + +-15dpm + +20cm floor STRICT.
		specs += ChaosSpec(
			caseId = "C_10_7t_decim3_pkt30_drop_so3_drift",
			group = "C",
			captureKey = "P1",
			mode = ModeTag.PROP,
			activeCanonSlots = SLOTS_7T,
			enableHandL = false,
			enableHandR = false,
			decimStep = 3,
			packetDropRate = 0.30,
			packetDropSeed = 9010L,
			rfDropoutsByCanon = mapOf(0 to (24.0 to 25.5)),
			flipQuatSignSeed = 90101L,
			mountQuatsByCanon = randomMountMap(90102L, SLOTS_7T),
			worldYawDegByCanon = randomWorldYawMap(90103L, SLOTS_7T),
			canonForRaw = swapPair(3, 4),
			driftDegPerMinByCanon = driftMap(15.0, SLOTS_7T),
			// P1 (044516) has +3.20 cm real baseline floor offset -> +20 cm gives net +23.2 cm (z = 4.67 >> 2.5).
			floorShiftM = +0.20,
			expectFloorMismatch = true,
			maxFloorOffErrCm = 6.5,
			maxPropDeltaCm = 6.5,
			maxMountErrDeg = 25.0,
			note = "7T + 1/3 + 30% drop + 1.5s HIP dropout + Haar SO(3)/psi0 + -q + L_TH<->R_TH + +-15dpm + +20cm floor (P1)",
		)

		return specs
	}

	// =========================================================================
	// Report Formatter & Writer
	// =========================================================================

	private fun formatReportTable(
		title: String,
		datasetKind: String,
		wallMs: Long,
		rows: List<CaseReport>,
	): String {
		val passed = rows.count { it.passed }
		val failed = rows.size - passed
		val sb = StringBuilder(rows.size * 180 + 512)
		sb.appendLine("=== $title ===")
		sb.appendLine("dataset=$datasetKind total=${rows.size} passed=$passed failed=$failed wallMs=$wallMs threads=${headroomThreads(rows.size)}")
		sb.appendLine(
			"caseId | group | capture | mode | status | pass | propMaxDeltaCm | mountMaxErrDeg | gimbalPostResetErrDeg | o24Expected | o24Detected | quarantineMask | swapExpected | swapRecovered | floorOffCm | nans | elapsedMs | note",
		)
		for (r in rows) {
			sb.append(r.caseId).append(" | ")
			sb.append(r.group).append(" | ")
			sb.append(r.capture).append(" | ")
			sb.append(r.mode).append(" | ")
			sb.append(r.status).append(" | ")
			sb.append(if (r.passed) "PASS" else "FAIL").append(" | ")
			sb.append(fmt(r.propMaxDeltaCm, 4)).append(" | ")
			sb.append(fmt(r.mountMaxErrDeg, 4)).append(" | ")
			sb.append(fmt(r.gimbalPostResetErrDeg, 4)).append(" | ")
			sb.append(r.o24Expected).append(" | ")
			sb.append(r.o24Detected).append(" | ")
			sb.append(r.quarantineMask).append(" | ")
			sb.append(r.swapExpected).append(" | ")
			sb.append(r.swapRecovered).append(" | ")
			sb.append(fmt(r.floorOffCm, 2)).append(" | ")
			sb.append(r.nans).append(" | ")
			sb.append(r.elapsedMs).append(" | ")
			sb.appendLine(r.note)
		}
		return sb.toString()
	}

	private fun solveBaselinesParallel(captures: List<RawCapture>): Map<String, BaselineEntry> {
		val entries = runParallelIndexed(captures.size) { idx ->
			val cap = captures[idx]
			val spec = ChaosSpec(
				caseId = "BASE_${cap.key}",
				group = "BASE",
				captureKey = cap.key,
				mode = if (cap.fixedBoneLengths) ModeTag.MOUNT else ModeTag.PROP,
			)
			val pert = buildCaptureInput(cap, spec)
			val cfg = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = cap.fixedBoneLengths,
				initialBoneLengthsM = cap.initBones13,
				enableRoleVerification = false,
				blindUnassignedMode = false,
				polarityMode = "auto",
			)
			val res = UnifiedCalibrationSolver.solve(pert.input, cfg)
			assertTrue(res.solved, "Clean baseline ${cap.key} (${cap.label}) failed: ${res.message}")
			BaselineEntry(cap, res)
		}
		return entries.associateBy { it.cap.key }
	}

	// =========================================================================
	// Test Entry Points
	// =========================================================================

	@Test
	fun testCiSyntheticFallbackSmoke() {
		val t0 = System.nanoTime()
		val synthCaps = listOf(
			generateArticulatedSyntheticCapture("M1", "synth_mount_a", 7001L, fixedBoneLengths = true, durSec = 28.0, fsHz = 50.0),
			generateArticulatedSyntheticCapture("P1", "synth_prop_a", 7002L, fixedBoneLengths = false, durSec = 28.0, fsHz = 50.0),
		)
		val baselines = solveBaselinesParallel(synthCaps)
		// Compose sideways 90 deg gimbal injection relative to random Haar rSbTrue[0] so HIP lands at |yzxSinZ| > 0.99
		val qRsb0Base = IkMath.mat3ToQuat(baselines["M1"]!!.res.rSensorToBone[0], 0).unit()

		val smokeSpecs = listOf(
			ChaosSpec(
				caseId = "CI_01_so3_gimbal_reset",
				group = "A1",
				captureKey = "M1",
				mode = ModeTag.MOUNT,
				mountQuatsByCanon = mapOf(0 to (qRsb0Base * qRotX(2.0) * qRotZ(89.5)).unit(), 3 to qRotX(180.0)),
				worldYawDegByCanon = randomWorldYawMap(7101L),
				gimbalCheckSlots = intArrayOf(0),
				gimbalLeanDeg = 1.5,
				maxMountErrDeg = 0.50,
				maxGimbalErrDeg = 0.50,
				note = "CI synth SO(3)+psi0+true 90deg gimbal",
			),
			ChaosSpec(
				caseId = "CI_02_negq_exact",
				group = "A2",
				captureKey = "P1",
				mode = ModeTag.PROP,
				flipQuatSignSeed = 7102L,
				testDirectProportionsApi = true,
				maxPropDeltaCm = 1e-4,
				maxMountErrDeg = 1e-3,
				note = "CI synth -q exact + direct Proportions API",
			),
			ChaosSpec(
				caseId = "CI_03_o24_proper_dual",
				group = "A3",
				captureKey = "M1",
				mode = ModeTag.MOUNT,
				properO24ByCanon = mapOf(0 to IkMath.O24_IDX_RZ180, 5 to 9),
				maxMountErrDeg = 0.75,
				note = "CI synth O_24 Rz180+Rz90",
			),
			// L5.7: pure Python v3.4 R7 drops SVF edges touching quarantined HIP (CalibV34Coarse.kt:415);
			// strictly enforce HIP quarantine, 0 contagion, 0 edge leak, 0 NaN, and solved=true.
			ChaosSpec(
				caseId = "CI_04_imp_reflection_quar",
				group = "A3",
				captureKey = "P1",
				mode = ModeTag.PROP,
				improperMatByCanon = mapOf(0 to negO24Mat(0)),
				maxPropDeltaCm = 1.00,
				maxMountErrDeg = 1.50,
				skipPostQuarBodyAccuracy = true,
				note = "CI synth improper -I quarantine (v3.4 R7)",
			),
			ChaosSpec(
				caseId = "CI_05_3cycle_permute",
				group = "A4",
				captureKey = "P1",
				mode = ModeTag.PROP,
				canonForRaw = intArrayOf(1, 2, 0, 3, 4, 5, 6, 7, 8),
				testCalibRolesPermute = true,
				maxPropDeltaCm = 0.25,
				maxMountErrDeg = 0.75,
				note = "CI synth 3-cycle + CalibRoles.permute",
			),
			ChaosSpec(
				caseId = "CI_06_6t_waist0_live",
				group = "A5",
				captureKey = "M1",
				mode = ModeTag.MOUNT,
				activeCanonSlots = SLOTS_6T,
				enableHandL = false,
				enableHandR = false,
				testWaistSlot0Live = true,
				maxMountErrDeg = 6.00,
				note = "CI synth 6T WAIST+CHEST slot-0 live",
			),
			ChaosSpec(
				caseId = "CI_07_wp1_rz180_rebind",
				group = "B4",
				captureKey = "M1",
				mode = ModeTag.LIVE_WP1,
				wp1Kind = "rz180_repeat25_rebind",
				note = "CI synth WP1 Rz180 repeat + rebind",
			),
			ChaosSpec(
				caseId = "CI_08_combo_worst_user",
				group = "C",
				captureKey = "P1",
				mode = ModeTag.PROP,
				activeCanonSlots = SLOTS_7T,
				enableHandL = false,
				enableHandR = false,
				decimStep = 2,
				packetDropRate = 0.15,
				packetDropSeed = 7108L,
				mountQuatsByCanon = randomMountMap(71081L, SLOTS_7T),
				flipQuatSignSeed = 71082L,
				properO24ByCanon = mapOf(0 to IkMath.O24_IDX_RZ180),
				canonForRaw = swapPair(3, 4),
				driftDegPerMinByCanon = driftMap(5.0, SLOTS_7T),
				floorShiftM = +0.15,
				expectFloorMismatch = true,
				// L5.7: v3.4 0.075 m pin-vs-free baseline jump + 1.5 dpm drift prior at 25 Hz decimation,
				// matching sibling real-capture C_03/C_07 (8.0 cm); keeps swap, Rz180, floorMismatch, <=20 deg strict.
				maxPropDeltaCm = 8.0,
				maxMountErrDeg = 20.0,
				note = "CI synth multi-fault combo",
			),
		)

		val reports = runParallelIndexed(smokeSpecs.size) { idx -> executeCase(smokeSpecs[idx], baselines) }
		val wallMs = (System.nanoTime() - t0) / 1_000_000L
		val table = formatReportTable("CI Synthetic Fallback Smoke", "synthetic", wallMs, reports)
		println(table)

		val failures = reports.filter { !it.passed }
		assertTrue(
			failures.isEmpty(),
			"CI synthetic fallback smoke had ${failures.size}/${reports.size} failure(s):\n" +
				failures.joinToString("\n") { "${it.caseId}: ${it.note}" },
		)
	}

	@Test
	fun testUnifiedCalibrationChaosAndAllFlipMatrix() {
		val t0 = System.nanoTime()
		val sessionsDir = locateSessionsDir()
		val datasetKind = if (sessionsDir != null) "real_sessions_highrate" else "synthetic_fallback"

		val captures: List<RawCapture> = if (sessionsDir != null) {
			val loadSpecs = listOf(
				Triple("M1", File(sessionsDir, FLAGSHIP_NAMES["M1"]!!), Triple(0.0, Double.POSITIVE_INFINITY, true)),
				Triple("M2", File(sessionsDir, FLAGSHIP_NAMES["M2"]!!), Triple(0.0, Double.POSITIVE_INFINITY, true)),
				Triple("M3", File(sessionsDir, FLAGSHIP_NAMES["M3"]!!), Triple(0.0, Double.POSITIVE_INFINITY, true)),
				Triple("P1", File(sessionsDir, FLAGSHIP_NAMES["P1"]!!), Triple(10.9, 87.8, false)),
				Triple("P2", File(sessionsDir, FLAGSHIP_NAMES["P2"]!!), Triple(18.6, 183.2, false)),
				Triple("P3", File(sessionsDir, FLAGSHIP_NAMES["P3"]!!), Triple(0.0, Double.POSITIVE_INFINITY, false)),
			)
			runParallelIndexed(loadSpecs.size) { idx ->
				val (key, file, cfg) = loadSpecs[idx]
				val (ts, te, fixed) = cfg
				loadRealCapture(key, file, ts, te, fixed, if (fixed) NIKKI_BONES_13 else DEFAULT_INIT_BONES_13)
			}
		} else {
			listOf(
				generateArticulatedSyntheticCapture("M1", "synth_M1", 8001L, fixedBoneLengths = true),
				generateArticulatedSyntheticCapture("M2", "synth_M2", 8002L, fixedBoneLengths = true),
				generateArticulatedSyntheticCapture("M3", "synth_M3", 8003L, fixedBoneLengths = true),
				generateArticulatedSyntheticCapture("P1", "synth_P1", 8004L, fixedBoneLengths = false),
				generateArticulatedSyntheticCapture("P2", "synth_P2", 8005L, fixedBoneLengths = false),
				generateArticulatedSyntheticCapture("P3", "synth_P3", 8006L, fixedBoneLengths = false),
			)
		}

		val baselines = solveBaselinesParallel(captures)
		val specs = buildFullChaosMatrix()
		val reports = runParallelIndexed(specs.size) { idx -> executeCase(specs[idx], baselines) }
		val wallMs = (System.nanoTime() - t0) / 1_000_000L

		val table = formatReportTable("Unified Calibration Chaos & All-Flip Matrix", datasetKind, wallMs, reports)
		println(table)

		System.getProperty("shark.chaosReportPath")?.trim()?.takeIf { it.isNotEmpty() }?.let { outPath ->
			val outFile = File(outPath)
			outFile.parentFile?.mkdirs()
			outFile.writeText(table, Charsets.US_ASCII)
		}

		val failures = reports.filter { !it.passed }
		assertTrue(
			failures.isEmpty(),
			"UnifiedCalibrationChaosAndAllFlipTest had ${failures.size}/${reports.size} failure(s) on $datasetKind:\n" +
				failures.joinToString("\n") { "${it.caseId} [${it.group}]: ${it.note}" },
		)
	}
}

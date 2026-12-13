package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.unit.SlimebinTestCache
import dev.slimevr.unit.awaitCalibration
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions
import org.junit.jupiter.api.Test
import java.io.File
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * Permanent Anti-Flip Regression Suite for Calibration, Polarity Seeding, Yaw Wrap & Preview Visuals.
 *
 * Exact invariants verified:
 * 1. `IkDefaults.ikMathO24ToIkDefaultsO24(idx)` is a strict bijection on `0..23` whose 3D action
 *    `IkDefaults.applyO24ToVec3` / `applyO24Into` matches `IkMath.OCTAHEDRAL_O24_MATS[idx] * v`
 *    within `1e-12` across 4 test vectors, and safely maps out-of-range indices to `O24_IDENTITY`.
 * 2. Real `user1` captures (`user1_2026-12-02_060210-03.slimebin` and optional
 *    `user1_2026-12-12_134508.slimebin`) detect `HIP` `Rz180` (`accelPolarityO24Idx[0] == 3`,
 *    `accelPolarityFaultMask == 1`, `accelPolarityQuarantinedMask == 0`), export and keep all 5/5
 *    6T straps (`E8, E2, E3, E4, E5`), seed live `TrackerAccelPolarityMonitor` (`O24_RZ_180`,
 *    `trusted == true`) across `IkHeadingManager` handoff and `onMountingReset()`, and on `134508`
 *    render inward-`-Z` `HIP` on the back (`+Z`), `L_SH`/`R_SH` on outer ankles, and `6T` `CHEST`
 *    via `E8` (`learned == true`).
 * 3. Deterministic parallel torture sweep (`>= 12` independent synthetic cases) across `Rz90`,
 *    `Rz180`, `Rz270`, `Rx180`, `Ry180`, `Rx90`, all 9 body joints (`HIP..R_UA`), `6T`/`7T`/`9T`
 *    topologies, role swaps (`rawSlotForCanonical`), pre-quarantined recovery, 2nd consecutive
 *    calibration (`getRawAcceleration()` zero double-apply/wipe), `onMountingReset()` + rebind
 *    (`onSlotTrackerBound`), AND strict quarantine of improper reflections (`det = -1`: `-I`,
 *    `diag(1, 1, -1)`, `diag(-1, 1, 1)`).
 * 4. `6T` `estimateRobustPsiBody0` `+-PI` opposite-branch wrap immunity (`< 2 deg`, zero 180 deg
 *    flip), `computeRobustBodyHeadingForChest` HMD zenith pitch (`+Y` and `-Y` up, finite and
 *    non-flipped), and exact `-q` quaternion hemisphere sign-flip invariance.
 * 5. `IkStatusSnapshotBuilder` preview visuals: outward `+Z` vs inward `-Z` PCB across all 9
 *    joints (including front and back `CHEST`), `6T HIP+CHEST` (`E8`) and `6T WAIST+CHEST`
 *    (slot 0) `learned == true`, and thigh knee-edge `E4`/`E5` axial fallback (`-lTh - u_p.y`)
 *    when `E2`/`E3` is unlearned/quarantined.
 * 6. WP1 repeat-calibration polarity survival (`134508` full -> 35 s / 48 s across Auto-Mount,
 *    Proportions, and First-Time Setup), affirmative identity recovery vs prior reflection
 *    quarantine survival, confirmed reflection quarantine surviving manual role reassignment
 *    (`HIP <-> CHEST`) vs transient Stage-1 candidate reset, same-object `resetAccelPolarity()`
 *    `hwGen` invalidation + stale handoff rejection, and master `sharkEnabled == false` bypass
 *    isolation (including `TIMED_OUT` trackers and vanilla `Tracker.getAcceleration()`).
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state; internal synthetic torture sweep
 * parallelized deterministically by index with `ExecutorService` bounded to
 * `minOf(4, maxOf(1, Runtime.getRuntime().availableProcessors() - 1))`).
 * Headroom budget: <= 4 CPU cores (always >= 1 core free), < 512 MB heap.
 */
class CalibrationAndMountingAntiFlipTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI

		private val LAST_DATA_TICK_FLD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private val TRUE_BONES_13 = doubleArrayOf(
			0.115, // HEAD
			0.088, // NECK
			0.180, // UPPER_CHEST
			0.180, // CHEST
			0.220, // WAIST
			0.042, // HIP
			0.415, // UPPER_LEG
			0.485, // LOWER_LEG
			0.265, // HIPS_WIDTH
			0.365, // SHOULDERS_WIDTH
			0.092, // SHOULDERS_DISTANCE
			0.310, // UPPER_ARM
			0.285, // LOWER_ARM
		)

		private val DEFAULT_INIT_BONES_13 = doubleArrayOf(
			0.100, 0.080, 0.160, 0.160, 0.200, 0.040, 0.420, 0.500, 0.260, 0.350, 0.080, 0.280, 0.260,
		)

		private val DEFAULT_SKELETON_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.20f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.UPPER_ARM to 0.26f,
			SkeletonConfigOffsets.LOWER_ARM to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		)

		private val SLOTS_6T = intArrayOf(
			UnifiedCalibrationSolver.SLOT_HIP,
			UnifiedCalibrationSolver.SLOT_CHEST,
			UnifiedCalibrationSolver.SLOT_L_TH,
			UnifiedCalibrationSolver.SLOT_R_TH,
			UnifiedCalibrationSolver.SLOT_L_SH,
			UnifiedCalibrationSolver.SLOT_R_SH,
		)

		private val SLOTS_7T = intArrayOf(
			UnifiedCalibrationSolver.SLOT_HIP,
			UnifiedCalibrationSolver.SLOT_WAIST,
			UnifiedCalibrationSolver.SLOT_CHEST,
			UnifiedCalibrationSolver.SLOT_L_TH,
			UnifiedCalibrationSolver.SLOT_R_TH,
			UnifiedCalibrationSolver.SLOT_L_SH,
			UnifiedCalibrationSolver.SLOT_R_SH,
		)

		private val SLOTS_9T = intArrayOf(
			UnifiedCalibrationSolver.SLOT_HIP,
			UnifiedCalibrationSolver.SLOT_WAIST,
			UnifiedCalibrationSolver.SLOT_CHEST,
			UnifiedCalibrationSolver.SLOT_L_TH,
			UnifiedCalibrationSolver.SLOT_R_TH,
			UnifiedCalibrationSolver.SLOT_L_SH,
			UnifiedCalibrationSolver.SLOT_R_SH,
			UnifiedCalibrationSolver.SLOT_L_UA,
			UnifiedCalibrationSolver.SLOT_R_UA,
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

		private val EDGES_6T_REQUIRED = listOf(
			"HIP->CHEST",
			"HIP->L_TH",
			"HIP->R_TH",
			"L_TH->L_SH",
			"R_TH->R_SH",
		)

		private val EDGE_INDICES_6T = intArrayOf(
			IkDefaults.EDGE_HIP_CHEST_DIRECT,
			2,
			3,
			4,
			5,
		)

		private fun setLastDataTickNs(tr: Tracker, tickNs: Long) {
			LAST_DATA_TICK_FLD.setLong(tr, tickNs)
		}

		private fun ikMathIdxForIkDefaultsOp(targetDefaultsOp: Int): Int {
			for (i in 0 until IkMath.O24_COUNT) {
				if (IkDefaults.ikMathO24ToIkDefaultsO24(i) == targetDefaultsOp) return i
			}
			throw IllegalArgumentException("No IkMath O_24 index maps to IkDefaults op $targetDefaultsOp")
		}

		private fun findCaptureFile(sysProp: String, fileName: String): File? {
			System.getProperty(sysProp)?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
				val f = File(raw)
				if (f.isFile) return f
			}
			val roots = ArrayList<File>()
			var cur: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
			for (depth in 0 until 7) {
				if (cur == null) break
				roots.add(File(cur, "sessions_users/user1/$fileName"))
				roots.add(File(cur, "Inverse Kinematic Heading Recovery/sessions_users/user1/$fileName"))
				cur = cur.parentFile
			}
			roots.add(File("E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_users/user1/$fileName"))
			roots.add(File("/home/nikki/Inverse Kinematic Heading Recovery/sessions_users/user1/$fileName"))
			for (cand in roots) {
				if (cand.isFile) return cand
			}
			return null
		}

		private fun smoothWindow(t: Double, t0: Double, t1: Double, ramp: Double = 0.5): Double {
			if (t <= t0 || t >= t1) return 0.0
			val u0 = ((t - t0) / ramp).coerceIn(0.0, 1.0)
			val u1 = ((t1 - t) / ramp).coerceIn(0.0, 1.0)
			return (u0 * u0 * (3.0 - 2.0 * u0)) * (u1 * u1 * (3.0 - 2.0 * u1))
		}

		private fun randomHaarMat3(rng: Random): DoubleArray {
			val out = DoubleArray(9)
			IkMath.quatToMat3(
				rng.nextGaussian(),
				rng.nextGaussian(),
				rng.nextGaussian(),
				rng.nextGaussian(),
				out,
				0,
			)
			return out
		}

		private fun mat3AngDeg(a: DoubleArray, b: DoubleArray): Double {
			var tr = 0.0
			for (i in 0 until 9) tr += a[i] * b[i]
			return acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
		}

		private fun qRotY(deg: Double): Quaternion {
			val r = Math.toRadians(deg) * 0.5
			return Quaternion(cos(r).toFloat(), 0f, sin(r).toFloat(), 0f)
		}

		private fun makeHmd(): Tracker = Tracker(
			device = null,
			id = 1,
			name = "test:head",
			displayName = "test:head",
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

		private fun makeImu(id: Int, name: String, pos: TrackerPosition): Tracker = Tracker(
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

		private fun buildRig(
			slotList: IntArray,
			offsets: Map<SkeletonConfigOffsets, Float> = DEFAULT_SKELETON_OFFSETS,
			waistInSlot0: Boolean = false,
		): Triple<HumanSkeleton, Tracker, Array<Tracker?>> {
			val head = makeHmd()
			val imus = arrayOfNulls<Tracker>(9)
			val all = ArrayList<Tracker>(1 + slotList.size)
			all.add(head)
			for (slot in slotList) {
				val pos = if (waistInSlot0 && slot == 0) {
					TrackerPosition.WAIST
				} else {
					SLOT_TO_TRACKER_POS[slot]
				}
				val tr = makeImu(10 + slot, "imu_${pos.name}", pos)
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
			return Triple(skel, head, imus)
		}

		private fun sliceToCaptureInput6T(sl: SlimebinTestCache.SlimebinSlice): UnifiedCalibrationSolver.CaptureInput {
			val n = sl.t.size
			val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
			val t0 = if (n > 0) sl.t[0] else 0.0
			val tSec = DoubleArray(n) { sl.t[it] - t0 }
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val connMask = IntArray(n)
			val qRaw = FloatArray(n * kSlots * 4)
			val aRaw = FloatArray(n * kSlots * 3)
			val isImu = BooleanArray(kSlots) { it in SLOTS_6T }
			val hasAccel = BooleanArray(kSlots) { it in SLOTS_6T }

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

				val cm = (sl.flags[i] ushr 15) and 0x1FF
				var cmOut = 0
				val qr = sl.qRawFlat[i]
				val ar = sl.aRawFlat[i]
				for (s in SLOTS_6T) {
					if ((cm and (1 shl s)) != 0) {
						cmOut = cmOut or (1 shl s)
						val qDst = (i * kSlots + s) * 4
						qRaw[qDst + 0] = qr[s * 4 + 0]
						qRaw[qDst + 1] = qr[s * 4 + 1]
						qRaw[qDst + 2] = qr[s * 4 + 2]
						qRaw[qDst + 3] = qr[s * 4 + 3]
						val aDst = (i * kSlots + s) * 3
						aRaw[aDst + 0] = ar[s * 3 + 0]
						aRaw[aDst + 1] = ar[s * 3 + 1]
						aRaw[aDst + 2] = ar[s * 3 + 2]
					}
				}
				connMask[i] = cmOut
			}

			return UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
				kSlots = kSlots,
				tSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = connMask,
				freshMask = null,
				qRaw = qRaw.captured(),
				aRaw = aRaw.captured(),
				isImu = isImu,
				hasAcceleration = hasAccel,
			)
		}

		private fun feedSliceFrame6T(
			sl: SlimebinTestCache.SlimebinSlice,
			i: Int,
			head: Tracker,
			imus: Array<Tracker?>,
			nowNs: Long,
		) {
			head.position = sl.pHmd[i]
			head.setRotation(sl.qHmd[i])
			setLastDataTickNs(head, nowNs)
			val qr = sl.qRawFlat[i]
			val ar = sl.aRawFlat[i]
			val cm = (sl.flags[i] ushr 15) and 0x1FF
			for (s in SLOTS_6T) {
				val tr = imus[s] ?: continue
				val live = (cm and (1 shl s)) != 0
				tr.status = if (live) TrackerStatus.OK else TrackerStatus.DISCONNECTED
				if (live) {
					val qRawK = Quaternion(
						qr[s * 4 + 3],
						qr[s * 4 + 0],
						qr[s * 4 + 1],
						qr[s * 4 + 2],
					).unit()
					tr.setRotation(qRawK)
					val aWorld = Vector3(ar[s * 3 + 0], ar[s * 3 + 1], ar[s * 3 + 2])
					tr.setAcceleration(qRawK.inv().sandwich(aWorld))
					setLastDataTickNs(tr, nowNs)
				}
			}
		}

		private fun <T> runParallelIndexed(count: Int, task: (Int) -> T): List<T> {
			val workers = minOf(4, maxOf(1, Runtime.getRuntime().availableProcessors() - 1), maxOf(1, count))
			val pool = Executors.newFixedThreadPool(workers)
			try {
				val futures = (0 until count).map { idx ->
					pool.submit(Callable { task(idx) })
				}
				return futures.mapIndexed { idx, f ->
					try {
						f.get()
					} catch (e: ExecutionException) {
						throw AssertionError("Parallel case $idx failed: ${e.cause?.message}", e.cause ?: e)
					}
				}
			} finally {
				pool.shutdownNow()
				pool.awaitTermination(5, TimeUnit.SECONDS)
			}
		}
	}

	private class SyntheticStream(
		val n: Int,
		val tSec: DoubleArray,
		val hmdPos: FloatArray,
		val hmdRot: FloatArray,
		val qRaw: FloatArray,
		val aPcbBug: FloatArray,
		val aRawWorld: FloatArray,
		val activeSlots: IntArray,
		val input: UnifiedCalibrationSolver.CaptureInput,
	)

	/**
	 * Physically consistent rigid-body synthetic capture generator with high 3D excitation across
	 * torso, legs, and upper arms so Stage 0B `O_24` and improper reflection (`det = -1`) checks
	 * achieve strong `R^2` across all 9 slots.
	 *
	 * - `properFixMathIdxBySlot[k] = fixIdx`: injects `M_bug = M_fix^T` in sensor PCB frame so the
	 *   exact Stage 0B recovery matrix is `OCTAHEDRAL_O24_MATS[fixIdx]`.
	 * - `improperMat9BySlot[k] = M_imp`: injects a `det = -1` 3x3 reflection in sensor PCB frame.
	 */
	private fun generateSyntheticStream(
		seed: Long,
		activeSlots: IntArray,
		durSec: Double = 28.0,
		fsHz: Double = 50.0,
		properFixMathIdxBySlot: Map<Int, Int> = emptyMap(),
		improperMat9BySlot: Map<Int, DoubleArray> = emptyMap(),
		roleSwapPair: Pair<Int, Int>? = null,
		flipAlternateQuatSign: Boolean = false,
	): SyntheticStream {
		val rng = Random(seed)
		val n = max(40, (durSec * fsHz).toInt())
		val dt = 1.0 / fsHz
		val tSec = DoubleArray(n) { it * dt }
		val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val bones = TRUE_BONES_13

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

		val rSbTrue = Array(kSlots) {
			DoubleArray(9).also { m ->
				m[0] = 1.0
				m[4] = 1.0
				m[8] = 1.0
			}
		}
		val phiWorldTrue = DoubleArray(kSlots)
		for (k in activeSlots) {
			rSbTrue[k] = randomHaarMat3(rng)
			phiWorldTrue[k] = (rng.nextDouble() * 2.0 - 1.0) * PI
		}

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
			doubleArrayOf(0.00, -0.02, -0.08), // L_FOOT
			doubleArrayOf(0.00, -0.02, -0.08), // R_FOOT
		)

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val rWAll = Array(kSlots) { DoubleArray(n * 9) }
		val pTrkAll = Array(kSlots) { DoubleArray(n * 3) }

		val ryBody = DoubleArray(9)
		val mLoc = DoubleArray(9)
		val rW = Array(kSlots) { DoubleArray(9) }
		val rHmd = DoubleArray(9)
		val v3 = DoubleArray(3)
		val mTmp = DoubleArray(9)
		val psiBody0Rad = 0.28

		val ankLBaseX = -0.5 * wHip * cos(psiBody0Rad)
		val ankLBaseZ = +0.5 * wHip * sin(psiBody0Rad)

		for (i in 0 until n) {
			val t = tSec[i]
			val sHead = smoothWindow(t, 2.5, 6.5, 0.5)
			val sSquat = smoothWindow(t, 7.0, 16.0, 0.6)
			val sWalk = smoothWindow(t, 16.5, durSec - 1.5, 0.6)

			val bodyYaw = psiBody0Rad + sWalk * 0.55 * sin(0.85 * (t - 16.5))
			IkMath.rotYMat3(bodyYaw, ryBody, 0)

			val sqWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 7.0) / 2.2))
			val bowWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 8.1) / 2.9))
			val sideWave = sSquat * sin(2.0 * PI * (t - 7.0) / 3.5)
			val walkPhase = 2.0 * PI * 1.45 * (t - 16.5)

			val shPitchL = 0.55 * sqWave + sWalk * 0.40 * sin(walkPhase)
			val shPitchR = 0.55 * sqWave - sWalk * 0.40 * sin(walkPhase)
			val thPitchL = -1.00 * sqWave + sWalk * (-0.34 * sin(walkPhase) - 0.16 * (1.0 - cos(walkPhase)))
			val thPitchR = -1.00 * sqWave + sWalk * (0.34 * sin(walkPhase) - 0.16 * (1.0 + cos(walkPhase)))
			val hipPitch = 0.36 * sqWave + 0.48 * bowWave + sWalk * 0.10 * sin(2.0 * walkPhase)
			val waPitch = 0.46 * sqWave + 0.66 * bowWave + sWalk * 0.08 * sin(2.0 * walkPhase)
			val chPitch = 0.54 * sqWave + 0.80 * bowWave + sWalk * 0.06 * sin(2.0 * walkPhase)
			val chRoll = sWalk * 0.09 * cos(walkPhase)
			val upperRoll = 0.18 * sideWave
			val hipYaw = sWalk * 0.25 * sin(walkPhase)

			fun setBoneRot(slot: Int, rx: Double, ry: Double, rz: Double) {
				IkMath.so3Exp(rx, ry, rz, mLoc, 0)
				IkMath.mat3Mul(ryBody, 0, mLoc, 0, rW[slot], 0)
				System.arraycopy(rW[slot], 0, rWAll[slot], i * 9, 9)
			}

			setBoneRot(UnifiedCalibrationSolver.SLOT_HIP, hipPitch, hipYaw, 0.5 * chRoll)
			setBoneRot(UnifiedCalibrationSolver.SLOT_WAIST, waPitch, 0.5 * hipYaw, 0.75 * chRoll + 0.6 * upperRoll)
			setBoneRot(UnifiedCalibrationSolver.SLOT_CHEST, chPitch, 0.0, chRoll + upperRoll)
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_TH, thPitchL, 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_TH, thPitchR, 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_SH, shPitchL, 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_SH, shPitchR, 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_FOOT, 0.0, 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_FOOT, 0.0, 0.0, 0.0)

			// Arms move briskly during squats and walking so L_UA/R_UA have high 3D accel SNR
			val uaFlxL = 0.45 * sqWave + sWalk * 0.50 * sin(walkPhase + 0.3)
			val uaFlxR = 0.45 * sqWave - sWalk * 0.50 * sin(walkPhase + 0.3)
			val uaAbdL = 0.35 * sqWave + sWalk * 0.25 * cos(0.9 * walkPhase)
			val uaAbdR = 0.35 * sqWave - sWalk * 0.25 * cos(0.9 * walkPhase)
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_UA, uaFlxL, 0.0, -uaAbdL)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_UA, uaFlxR, 0.0, +uaAbdR)

			val headYaw = sHead * 0.70 * sin(2.0 * PI * (t - 2.5) / 2.6)
			val headPitch = sHead * 0.40 * sin(2.0 * PI * (t - 2.5) / 1.9) + 0.25 * chPitch
			val headRoll = sHead * 0.22 * sin(2.0 * PI * (t - 2.5) / 2.3)
			IkMath.so3Exp(headPitch, headYaw, headRoll, mLoc, 0)
			IkMath.mat3Mul(ryBody, 0, mLoc, 0, rHmd, 0)
			val qH = IkMath.mat3ToQuat(rHmd, 0)
			val hSgn = if (flipAlternateQuatSign && (i % 2 == 1)) -1f else 1f
			hmdRot[i * 4 + 0] = hSgn * qH.x
			hmdRot[i * 4 + 1] = hSgn * qH.y
			hmdRot[i * 4 + 2] = hSgn * qH.z
			hmdRot[i * 4 + 3] = hSgn * qH.w

			val walkTx = sWalk * 0.55 * sin(1.55 * (t - 16.5))
			val walkTz = sWalk * (-0.55 * (1.0 - cos(1.25 * (t - 16.5))))
			val walkLiftL = sWalk * 0.05 * max(0.0, sin(walkPhase))
			val ankLx = ankLBaseX + walkTx
			val ankLy = hAnk + walkLiftL
			val ankLz = ankLBaseZ + walkTz

			val knLx = ankLx + lTi * rW[UnifiedCalibrationSolver.SLOT_L_SH][1]
			val knLy = ankLy + lTi * rW[UnifiedCalibrationSolver.SLOT_L_SH][4]
			val knLz = ankLz + lTi * rW[UnifiedCalibrationSolver.SLOT_L_SH][7]
			val hsLx = knLx + lTh * rW[UnifiedCalibrationSolver.SLOT_L_TH][1]
			val hsLy = knLy + lTh * rW[UnifiedCalibrationSolver.SLOT_L_TH][4]
			val hsLz = knLz + lTh * rW[UnifiedCalibrationSolver.SLOT_L_TH][7]
			val hipX = hsLx + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][0]
			val hipY = hsLy + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][3]
			val hipZ = hsLz + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][6]

			val hsRx = hipX + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][0]
			val hsRy = hipY + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][3]
			val hsRz = hipZ + 0.5 * wHip * rW[UnifiedCalibrationSolver.SLOT_HIP][6]
			val knRx = hsRx - lTh * rW[UnifiedCalibrationSolver.SLOT_R_TH][1]
			val knRy = hsRy - lTh * rW[UnifiedCalibrationSolver.SLOT_R_TH][4]
			val knRz = hsRz - lTh * rW[UnifiedCalibrationSolver.SLOT_R_TH][7]

			val waBotX = hipX + lHip * rW[UnifiedCalibrationSolver.SLOT_HIP][1]
			val waBotY = hipY + lHip * rW[UnifiedCalibrationSolver.SLOT_HIP][4]
			val waBotZ = hipZ + lHip * rW[UnifiedCalibrationSolver.SLOT_HIP][7]
			val chBotX = waBotX + lWa * rW[UnifiedCalibrationSolver.SLOT_WAIST][1]
			val chBotY = waBotY + lWa * rW[UnifiedCalibrationSolver.SLOT_WAIST][4]
			val chBotZ = waBotZ + lWa * rW[UnifiedCalibrationSolver.SLOT_WAIST][7]
			val neckX = chBotX + lChTot * rW[UnifiedCalibrationSolver.SLOT_CHEST][1]
			val neckY = chBotY + lChTot * rW[UnifiedCalibrationSolver.SLOT_CHEST][4]
			val neckZ = chBotZ + lChTot * rW[UnifiedCalibrationSolver.SLOT_CHEST][7]

			IkMath.mat3MulVec(rHmd, 0, 0.0, -lNeck, lHead, v3, 0)
			hmdPos[i * 3 + 0] = (neckX - v3[0]).toFloat()
			hmdPos[i * 3 + 1] = (neckY - v3[1]).toFloat()
			hmdPos[i * 3 + 2] = (neckZ - v3[2]).toFloat()

			val shLx = neckX - 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][0] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][1]
			val shLy = neckY - 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][3] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][4]
			val shLz = neckZ - 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][6] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][7]
			val shRx = neckX + 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][0] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][1]
			val shRy = neckY + 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][3] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][4]
			val shRz = neckZ + 0.5 * wSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][6] - dSh * rW[UnifiedCalibrationSolver.SLOT_CHEST][7]

			fun writeTrkPos(slot: Int, ax: Double, ay: Double, az: Double) {
				val sr = strapRel[slot]
				IkMath.mat3MulVec(rW[slot], 0, sr[0], sr[1], sr[2], v3, 0)
				pTrkAll[slot][i * 3 + 0] = ax + v3[0]
				pTrkAll[slot][i * 3 + 1] = ay + v3[1]
				pTrkAll[slot][i * 3 + 2] = az + v3[2]
			}
			writeTrkPos(UnifiedCalibrationSolver.SLOT_HIP, hipX, hipY, hipZ)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_WAIST, waBotX, waBotY, waBotZ)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_CHEST, chBotX, chBotY, chBotZ)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_L_TH, hsLx, hsLy, hsLz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_R_TH, hsRx, hsRy, hsRz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_L_SH, knLx, knLy, knLz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_R_SH, knRx, knRy, knRz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_L_UA, shLx, shLy, shLz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_R_UA, shRx, shRy, shRz)
		}

		val qRaw = FloatArray(n * kSlots * 4)
		val aPcbBug = FloatArray(n * kSlots * 3)
		val aRawWorld = FloatArray(n * kSlots * 3)
		val connMask = IntArray(n)
		val isImu = BooleanArray(kSlots) { it in activeSlots }
		val hasAccel = BooleanArray(kSlots) { it in activeSlots }

		var maskAll = 0
		for (k in activeSlots) maskAll = maskAll or (1 shl k)
		connMask.fill(maskAll)

		val aWorld = DoubleArray(n * 3)
		val rRawMat = DoubleArray(9)
		val ryGauge = DoubleArray(9)
		val aPcb = DoubleArray(3)
		val aPcbMod = DoubleArray(3)
		val invDt2 = 1.0 / (dt * dt)

		for (k in activeSlots) {
			val pk = pTrkAll[k]
			for (i in 1 until n - 1) {
				for (c in 0 until 3) {
					aWorld[i * 3 + c] = (pk[(i + 1) * 3 + c] - 2.0 * pk[i * 3 + c] + pk[(i - 1) * 3 + c]) * invDt2
				}
			}
			System.arraycopy(aWorld, 3, aWorld, 0, 3)
			System.arraycopy(aWorld, (n - 2) * 3, aWorld, (n - 1) * 3, 3)

			val fixIdx = properFixMathIdxBySlot[k] ?: IkMath.O24_IDX_IDENTITY
			val impMat = improperMat9BySlot[k]
			val rSb = rSbTrue[k]
			IkMath.rotYMat3(-phiWorldTrue[k], ryGauge, 0)

			for (i in 0 until n) {
				IkMath.mat3Mul(ryGauge, 0, rWAll[k], i * 9, mTmp, 0)
				IkMath.mat3MulTransB(mTmp, 0, rSb, 0, rRawMat, 0)
				val qR = IkMath.mat3ToQuat(rRawMat, 0)
				val qSgn = if (flipAlternateQuatSign && ((i + k) % 2 == 1)) -1f else 1f
				val qOff = (i * kSlots + k) * 4
				qRaw[qOff + 0] = qSgn * qR.x
				qRaw[qOff + 1] = qSgn * qR.y
				qRaw[qOff + 2] = qSgn * qR.z
				qRaw[qOff + 3] = qSgn * qR.w

				// True world acceleration in raw-IMU gauge frame -> sensor-local PCB frame
				IkMath.mat3MulVec(ryGauge, 0, aWorld[i * 3], aWorld[i * 3 + 1], aWorld[i * 3 + 2], v3, 0)
				IkMath.mat3MulTransVec(rRawMat, 0, v3[0], v3[1], v3[2], aPcb, 0)
				when {
					impMat != null -> {
						IkMath.mat3MulVec(impMat, 0, aPcb[0], aPcb[1], aPcb[2], aPcbMod, 0)
					}

					fixIdx != IkMath.O24_IDX_IDENTITY -> {
						// Inject M_bug = M_fix^T so M_fix * aPcbMod == aPcb identically
						IkMath.mat3MulTransVec(IkMath.OCTAHEDRAL_O24_MATS, fixIdx * 9, aPcb[0], aPcb[1], aPcb[2], aPcbMod, 0)
					}

					else -> {
						aPcbMod[0] = aPcb[0]
						aPcbMod[1] = aPcb[1]
						aPcbMod[2] = aPcb[2]
					}
				}
				val aOff = (i * kSlots + k) * 3
				aPcbBug[aOff + 0] = aPcbMod[0].toFloat()
				aPcbBug[aOff + 1] = aPcbMod[1].toFloat()
				aPcbBug[aOff + 2] = aPcbMod[2].toFloat()

				IkMath.mat3MulVec(rRawMat, 0, aPcbMod[0], aPcbMod[1], aPcbMod[2], v3, 0)
				aRawWorld[aOff + 0] = v3[0].toFloat()
				aRawWorld[aOff + 1] = v3[1].toFloat()
				aRawWorld[aOff + 2] = v3[2].toFloat()
			}
		}

		if (roleSwapPair != null) {
			val (a, b) = roleSwapPair
			for (i in 0 until n) {
				val qa = (i * kSlots + a) * 4
				val qb = (i * kSlots + b) * 4
				for (c in 0 until 4) {
					val tmp = qRaw[qa + c]
					qRaw[qa + c] = qRaw[qb + c]
					qRaw[qb + c] = tmp
				}
				val aa = (i * kSlots + a) * 3
				val ab = (i * kSlots + b) * 3
				for (c in 0 until 3) {
					val tmpP = aPcbBug[aa + c]
					aPcbBug[aa + c] = aPcbBug[ab + c]
					aPcbBug[ab + c] = tmpP
					val tmpW = aRawWorld[aa + c]
					aRawWorld[aa + c] = aRawWorld[ab + c]
					aRawWorld[ab + c] = tmpW
				}
			}
		}

		val capInput = UnifiedCalibrationSolver.CaptureInput(
			nFrames = n,
			kSlots = kSlots,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = null,
			qRaw = qRaw.captured(),
			aRaw = aRawWorld.captured(),
			isImu = isImu,
			hasAcceleration = hasAccel,
		)
		return SyntheticStream(
			n = n,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			qRaw = qRaw,
			aPcbBug = aPcbBug,
			aRawWorld = aRawWorld,
			activeSlots = activeSlots,
			input = capInput,
		)
	}

	private fun feedSyntheticFrame(
		st: SyntheticStream,
		i: Int,
		head: Tracker,
		imus: Array<Tracker?>,
		nowNs: Long,
	) {
		val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		head.position = Vector3(st.hmdPos[i * 3 + 0], st.hmdPos[i * 3 + 1], st.hmdPos[i * 3 + 2])
		head.setRotation(
			Quaternion(
				st.hmdRot[i * 4 + 3],
				st.hmdRot[i * 4 + 0],
				st.hmdRot[i * 4 + 1],
				st.hmdRot[i * 4 + 2],
			).unit(),
		)
		setLastDataTickNs(head, nowNs)
		for (s in st.activeSlots) {
			val tr = imus[s] ?: continue
			val qOff = (i * kSlots + s) * 4
			val aOff = (i * kSlots + s) * 3
			tr.status = TrackerStatus.OK
			tr.setRotation(
				Quaternion(
					st.qRaw[qOff + 3],
					st.qRaw[qOff + 0],
					st.qRaw[qOff + 1],
					st.qRaw[qOff + 2],
				).unit(),
			)
			tr.setAcceleration(
				Vector3(
					st.aPcbBug[aOff + 0],
					st.aPcbBug[aOff + 1],
					st.aPcbBug[aOff + 2],
				),
			)
			setLastDataTickNs(tr, nowNs)
		}
	}

	// =========================================================================
	// 1. O_24 LUT Bijection & Exact 3D Matrix Equivalence
	// =========================================================================

	@Test
	fun testO24LutBijectionAndExact3DMatrixEquivalence() {
		// Dyadic rationals (exact in both Float32 and Float64) for exact 1e-12 verification
		val testVecs = arrayOf(
			doubleArrayOf(1.25, -2.5, 3.75),
			doubleArrayOf(-0.75, 4.125, -1.625),
			doubleArrayOf(3.5, 0.25, -2.0),
			doubleArrayOf(-2.25, -3.125, 0.875),
		)

		val seen = BooleanArray(IkDefaults.O24_COUNT)
		val expected3 = DoubleArray(3)
		val into3 = DoubleArray(3)

		for (idx in 0 until IkMath.O24_COUNT) {
			val mapped = IkDefaults.ikMathO24ToIkDefaultsO24(idx)
			assertTrue(
				mapped in 0 until IkDefaults.O24_COUNT,
				"ikMathO24ToIkDefaultsO24($idx) out of range: $mapped",
			)
			assertFalse(
				seen[mapped],
				"ikMathO24ToIkDefaultsO24($idx) collided on $mapped (not a bijection)",
			)
			seen[mapped] = true
			assertEquals(
				idx,
				IkDefaults.ikDefaultsO24ToIkMathO24(mapped),
				"ikDefaultsO24ToIkMathO24($mapped) must invert ikMathO24ToIkDefaultsO24($idx)",
			)

			for (v in testVecs) {
				IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, idx * 9, v[0], v[1], v[2], expected3, 0)
				val gotVec = IkDefaults.applyO24ToVec3(
					mapped,
					Vector3(v[0].toFloat(), v[1].toFloat(), v[2].toFloat()),
				)
				IkDefaults.applyO24Into(mapped, v[0], v[1], v[2], into3, 0)
				assertEquals(expected3[0], gotVec.x.toDouble(), 1e-12, "Vec3.x mismatch idx=$idx -> $mapped")
				assertEquals(expected3[1], gotVec.y.toDouble(), 1e-12, "Vec3.y mismatch idx=$idx -> $mapped")
				assertEquals(expected3[2], gotVec.z.toDouble(), 1e-12, "Vec3.z mismatch idx=$idx -> $mapped")
				assertEquals(expected3[0], into3[0], 1e-12, "applyO24Into[0] mismatch idx=$idx -> $mapped")
				assertEquals(expected3[1], into3[1], 1e-12, "applyO24Into[1] mismatch idx=$idx -> $mapped")
				assertEquals(expected3[2], into3[2], 1e-12, "applyO24Into[2] mismatch idx=$idx -> $mapped")
			}
		}

		for (m in 0 until IkDefaults.O24_COUNT) {
			assertTrue(seen[m], "IkDefaults O_24 op $m missing from bijection image")
		}
		assertEquals(IkDefaults.O24_IDENTITY, IkDefaults.ikMathO24ToIkDefaultsO24(IkMath.O24_IDX_IDENTITY))
		assertEquals(IkDefaults.O24_RZ_180, IkDefaults.ikMathO24ToIkDefaultsO24(IkMath.O24_IDX_RZ180))
		assertEquals(IkMath.O24_IDX_IDENTITY, IkDefaults.ikDefaultsO24ToIkMathO24(IkDefaults.O24_IDENTITY))
		assertEquals(IkMath.O24_IDX_RZ180, IkDefaults.ikDefaultsO24ToIkMathO24(IkDefaults.O24_RZ_180))

		// Out-of-range safety guards
		assertEquals(IkDefaults.O24_IDENTITY, IkDefaults.ikMathO24ToIkDefaultsO24(-1))
		assertEquals(IkDefaults.O24_IDENTITY, IkDefaults.ikMathO24ToIkDefaultsO24(24))
		assertEquals(IkDefaults.O24_IDENTITY, IkDefaults.ikMathO24ToIkDefaultsO24(Int.MIN_VALUE))
		assertEquals(IkDefaults.O24_IDENTITY, IkDefaults.ikMathO24ToIkDefaultsO24(99))
		assertEquals(IkMath.O24_IDX_IDENTITY, IkDefaults.ikDefaultsO24ToIkMathO24(-1))
		assertEquals(IkMath.O24_IDX_IDENTITY, IkDefaults.ikDefaultsO24ToIkMathO24(24))
		assertEquals(IkMath.O24_IDX_IDENTITY, IkDefaults.ikDefaultsO24ToIkMathO24(Int.MIN_VALUE))
		assertEquals(IkMath.O24_IDX_IDENTITY, IkDefaults.ikDefaultsO24ToIkMathO24(99))
	}

	// =========================================================================
	// 2. Real User1 Captures (060210-03 & 134508) End-to-End Anti-Flip
	// =========================================================================

	@Test
	fun testRealUser1Captures134508And060210EndToEndAntiFlip() {
		val file060210 = findCaptureFile("shark.test.060210.bin", "user1_2026-12-02_060210-03.slimebin")
		val file134508 = findCaptureFile("shark.test.134508.bin", "user1_2026-12-12_134508.slimebin")
		Assumptions.assumeTrue(
			file060210 != null || file134508 != null,
			"Neither user1_2026-12-02_060210-03.slimebin nor user1_2026-12-12_134508.slimebin found",
		)

		fun verifyUser1Capture(file: File, label: String, tEndS: Double, stride: Int, check134508Visuals: Boolean) {
			val sl = SlimebinTestCache.loadSlice(file, tStartS = 0.0, tEndS = tEndS, stride = stride)
			assertTrue(sl.t.size >= 400, "$label slice too short: ${sl.t.size}")

			// A) Direct UnifiedCalibrationSolver verification
			val capIn = sliceToCaptureInput6T(sl)
			val cfg = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = DEFAULT_INIT_BONES_13,
				enableRoleVerification = true,
				polarityMode = "auto",
			)
			val res = UnifiedCalibrationSolver.solve(capIn, cfg)
			assertTrue(res.solved, "$label UnifiedCalibrationSolver failed: ${res.message}")
			assertEquals(
				IkMath.O24_IDX_RZ180,
				res.accelPolarityO24Idx[UnifiedCalibrationSolver.SLOT_HIP],
				"$label HIP should detect IkMath O24_IDX_RZ180 (3)",
			)
			assertEquals(1, res.accelPolarityFaultMask, "$label only HIP should have fault bit set")
			assertEquals(0, res.accelPolarityQuarantinedMask, "$label compensated HIP must NOT be quarantined")
			val ws = res.strapWarmStart
			assertNotNull(ws, "$label strapWarmStart must not be null")
			for (edgeName in EDGES_6T_REQUIRED) {
				assertTrue(
					ws!!.containsKey(edgeName),
					"$label missing compensated 6T strap edge $edgeName in strapWarmStart (keys=${ws.keys})",
				)
			}

			// B) Full FirstTimeSetupCalibrator + IkHeadingManager handoff
			val (skel, head, imus) = buildRig(SLOTS_6T)
			try {
				val mgr = skel.ikHeadingManager
				val hipTr = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
				mgr.handleFirstTimeSetupAction("start")
				val t0Ns = System.nanoTime() + 1_000_000L
				val tBase = sl.t[0]
				for (i in sl.t.indices) {
					val nowNs = t0Ns + ((sl.t[i] - tBase) * 1e9).toLong()
					feedSliceFrame6T(sl, i, head, imus, nowNs)
					mgr.firstTimeSetup.captureTickFromSkeleton(skel, nowNs)
				}
				mgr.handleFirstTimeSetupAction("stop")
				mgr.awaitCalibration()
				mgr.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = false)

				val appliedO24 = mgr.firstTimeSetup.lastAppliedPolarityO24Idx
				assertNotNull(appliedO24, "$label FirstTimeSetup must record applied polarity array")
				assertEquals(IkMath.O24_IDX_RZ180, appliedO24!![0], "$label FTS applied HIP o24Idx")
				assertEquals(0, mgr.firstTimeSetup.lastAppliedPolarityQuarantinedMask, "$label FTS quarantinedMask")
				assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "$label FTS seeded HIP accelPolarityOp")
				assertTrue(hipTr.accelPolarityTrusted, "$label FTS seeded HIP accelPolarityTrusted")
				assertEquals(
					IkDefaults.O24_RZ_180,
					mgr.trackerAccelPolarityMonitor.getResolvedOp(0),
					"$label FTS monitor resolvedOp[0]",
				)
				assertEquals(
					TrackerAccelPolarityMonitor.STAGE_CONFIRMED,
					mgr.trackerAccelPolarityMonitor.getStage(0),
					"$label FTS monitor stage[0]",
				)
				assertTrue(
					mgr.trackerAccelPolarityMonitor.isSlotTrusted(0),
					"$label FTS monitor isSlotTrusted(0)",
				)
				for (eIdx in EDGE_INDICES_6T) {
					assertTrue(
						mgr.trackerPositionEstimator.isEdgeWarmTrusted(eIdx) ||
							mgr.trackerPositionEstimator.isEdgeGreen(eIdx),
						"$label FTS OTPE should keep compensated 6T edge $eIdx",
					)
				}

				// Seeded polarity MUST survive both mounting-reset modes and full reset
				mgr.onMountingReset(yawResetIncluded = true)
				mgr.onMountingReset(yawResetIncluded = false)
				assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "$label HIP op lost after onMountingReset")
				assertTrue(hipTr.accelPolarityTrusted, "$label HIP trusted lost after onMountingReset")
				assertEquals(
					IkDefaults.O24_RZ_180,
					mgr.trackerAccelPolarityMonitor.getResolvedOp(0),
					"$label monitor resolvedOp[0] lost after onMountingReset",
				)

				// Preview visuals check on 134508
				if (check134508Visuals) {
					val standIdx = res.standRefIdx.coerceIn(0, sl.t.size - 1)
					val standNs = t0Ns + ((sl.t.last() - tBase + 1.0) * 1e9).toLong()
					feedSliceFrame6T(sl, standIdx, head, imus, standNs)
					skel.updatePose(standNs)
					val snap = mgr.forceRefreshSnapshot()
					val visByPart = snap.trackerVisuals.associateBy { it.bodyPart }
					val hipVis = visByPart["HIP"]!!
					val chestVis = visByPart["CHEST"]!!
					val lShVis = visByPart["LEFT_LOWER_LEG"]!!
					val rShVis = visByPart["RIGHT_LOWER_LEG"]!!

					assertTrue(hipVis.learned, "134508 HIP visual must be learned")
					assertTrue(
						hipVis.localOffsetMeters[2] > 0.0,
						"134508 inward-Z HIP must render on back (+Z), got z=${hipVis.localOffsetMeters[2]}",
					)
					assertTrue(lShVis.learned, "134508 L_SH visual must be learned")
					assertTrue(
						lShVis.localOffsetMeters[0] < 0.0,
						"134508 L_SH must render on outer left ankle (-X), got x=${lShVis.localOffsetMeters[0]}",
					)
					assertTrue(rShVis.learned, "134508 R_SH visual must be learned")
					assertTrue(
						rShVis.localOffsetMeters[0] > 0.0,
						"134508 R_SH must render on outer right ankle (+X), got x=${rShVis.localOffsetMeters[0]}",
					)
					assertTrue(chestVis.learned, "134508 6T CHEST visual must be learned via E8")
				}

				// C) ContinuousMountingCalibrator + IkHeadingManager handoff (2nd consecutive run!)
				mgr.handleMountingAction("start")
				val t1Ns = System.nanoTime() + 1_000_000L
				for (i in sl.t.indices) {
					val nowNs = t1Ns + ((sl.t[i] - tBase) * 1e9).toLong()
					feedSliceFrame6T(sl, i, head, imus, nowNs)
					mgr.mounting.tickFromSkeleton(skel, nowNs)
				}
				mgr.handleMountingAction("stop", applySwaps = false)
				mgr.awaitCalibration()
				assertNotNull(mgr.mounting.lastResult, "$label ContinuousMounting lastResult null")
				assertEquals(
					IkDefaults.O24_RZ_180,
					hipTr.accelPolarityOp,
					"$label ContinuousMounting 2nd calibration must keep HIP O24_RZ_180 without double-apply",
				)
				assertTrue(hipTr.accelPolarityTrusted, "$label ContinuousMounting HIP trusted")
				assertEquals(
					IkDefaults.O24_RZ_180,
					mgr.trackerAccelPolarityMonitor.getResolvedOp(0),
					"$label ContinuousMounting monitor resolvedOp[0]",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		if (file060210 != null) {
			verifyUser1Capture(file060210, "060210-03", tEndS = 170.0, stride = 2, check134508Visuals = false)
		}
		if (file134508 != null) {
			verifyUser1Capture(file134508, "134508", tEndS = Double.POSITIVE_INFINITY, stride = 1, check134508Visuals = true)
		}
	}

	// =========================================================================
	// 3. Synthetic All-Direction & All-Joint Polarity Torture (Parallel)
	// =========================================================================

	private data class PolarityTortureCase(
		val name: String,
		val seed: Long,
		val slots: IntArray,
		val targetSlot: Int,
		val expectedIkDefaultsOp: Int, // 0 when improper reflection
		val improperMat9: DoubleArray? = null,
		val roleSwapPair: Pair<Int, Int>? = null,
		val preQuarantine: Boolean = false,
		val runSecondCalib: Boolean = false,
	)

	@Test
	fun testSyntheticAllDirectionAndAllJointPolarityTortureParallel() {
		val opRz90 = IkDefaults.O24_RZ_90
		val opRz180 = IkDefaults.O24_RZ_180
		val opRz270 = IkDefaults.O24_RZ_270
		val opRx180 = 4
		val opRy180 = 5
		val opRx90 = 16

		val cases = listOf(
			// 9 proper O_24 cases covering all 9 joints, Rz + non-Rz O_24, 6T/7T/9T, pre-quarantine & 2nd calib
			PolarityTortureCase(
				name = "6T_HIP_Rz180_preQuar_2ndCalib",
				seed = 1001L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_HIP,
				expectedIkDefaultsOp = opRz180,
				preQuarantine = true,
				runSecondCalib = true,
			),
			PolarityTortureCase(
				name = "7T_WAIST_Rz90",
				seed = 1002L,
				slots = SLOTS_7T,
				targetSlot = UnifiedCalibrationSolver.SLOT_WAIST,
				expectedIkDefaultsOp = opRz90,
			),
			PolarityTortureCase(
				name = "6T_CHEST_Rz270",
				seed = 1003L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_CHEST,
				expectedIkDefaultsOp = opRz270,
			),
			PolarityTortureCase(
				name = "9T_LTH_Rx180",
				seed = 1004L,
				slots = SLOTS_9T,
				targetSlot = UnifiedCalibrationSolver.SLOT_L_TH,
				expectedIkDefaultsOp = opRx180,
				runSecondCalib = true,
			),
			PolarityTortureCase(
				name = "7T_RTH_Ry180",
				seed = 1005L,
				slots = SLOTS_7T,
				targetSlot = UnifiedCalibrationSolver.SLOT_R_TH,
				expectedIkDefaultsOp = opRy180,
			),
			PolarityTortureCase(
				name = "6T_LSH_Rx90",
				seed = 1006L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_L_SH,
				expectedIkDefaultsOp = opRx90,
			),
			PolarityTortureCase(
				name = "9T_RSH_Rz180",
				seed = 1007L,
				slots = SLOTS_9T,
				targetSlot = UnifiedCalibrationSolver.SLOT_R_SH,
				expectedIkDefaultsOp = opRz180,
			),
			PolarityTortureCase(
				name = "9T_LUA_Rz90",
				seed = 1008L,
				slots = SLOTS_9T,
				targetSlot = UnifiedCalibrationSolver.SLOT_L_UA,
				expectedIkDefaultsOp = opRz90,
			),
			PolarityTortureCase(
				name = "9T_RUA_Rx180",
				seed = 1009L,
				slots = SLOTS_9T,
				targetSlot = UnifiedCalibrationSolver.SLOT_R_UA,
				expectedIkDefaultsOp = opRx180,
			),
			// Role swap mapping case: L_TH(3) <-> L_SH(5) with Rz180 on canonical L_TH (raw slot 5)
			PolarityTortureCase(
				name = "6T_Swap_LTH_LSH_Rz180",
				seed = 1010L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_L_TH,
				expectedIkDefaultsOp = opRz180,
				roleSwapPair = UnifiedCalibrationSolver.SLOT_L_TH to UnifiedCalibrationSolver.SLOT_L_SH,
			),
			// 3 improper reflection (det = -1) quarantine cases
			PolarityTortureCase(
				name = "6T_HIP_Improper_NegI",
				seed = 1011L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_HIP,
				expectedIkDefaultsOp = IkDefaults.O24_IDENTITY,
				improperMat9 = doubleArrayOf(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
			),
			PolarityTortureCase(
				name = "7T_CHEST_Improper_Diag11m1",
				seed = 1012L,
				slots = SLOTS_7T,
				targetSlot = UnifiedCalibrationSolver.SLOT_CHEST,
				expectedIkDefaultsOp = IkDefaults.O24_IDENTITY,
				improperMat9 = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
			),
			PolarityTortureCase(
				name = "6T_LTH_Improper_Diagm111",
				seed = 1013L,
				slots = SLOTS_6T,
				targetSlot = UnifiedCalibrationSolver.SLOT_L_TH,
				expectedIkDefaultsOp = IkDefaults.O24_IDENTITY,
				improperMat9 = doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
			),
		)

		val errors = runParallelIndexed(cases.size) { idx ->
			val tc = cases[idx]
			val errs = ArrayList<String>()
			val expectedMathIdx = if (tc.improperMat9 == null) {
				ikMathIdxForIkDefaultsOp(tc.expectedIkDefaultsOp)
			} else {
				IkMath.O24_IDX_IDENTITY
			}
			val st = generateSyntheticStream(
				seed = tc.seed,
				activeSlots = tc.slots,
				properFixMathIdxBySlot = if (tc.improperMat9 == null) {
					mapOf(tc.targetSlot to expectedMathIdx)
				} else {
					emptyMap()
				},
				improperMat9BySlot = if (tc.improperMat9 != null) {
					mapOf(tc.targetSlot to tc.improperMat9)
				} else {
					emptyMap()
				},
				roleSwapPair = tc.roleSwapPair,
			)

			// 1. Direct UnifiedCalibrationSolver verification
			val res = UnifiedCalibrationSolver.solve(
				st.input,
				UnifiedCalibrationSolver.SolveConfig(
					fixedBoneLengths = true,
					initialBoneLengthsM = TRUE_BONES_13,
					enableRoleVerification = tc.roleSwapPair != null,
					polarityMode = "auto",
				),
			)
			if (!res.solved) {
				errs.add("${tc.name}: solver failed: ${res.message}")
				return@runParallelIndexed errs
			}

			val targetBit = 1 shl tc.targetSlot
			val ws = res.strapWarmStart ?: emptyMap()
			val edgesTouchingTarget = OnlineTrackerPositionEstimator.ALL_EDGES.filter { ed ->
				val pActive = ed.parent in tc.slots
				val cActive = ed.child in tc.slots
				val validInTopo = if (ed.index == IkDefaults.EDGE_HIP_CHEST_DIRECT) {
					UnifiedCalibrationSolver.SLOT_WAIST !in tc.slots && pActive && cActive
				} else {
					pActive && cActive
				}
				validInTopo && (ed.parent == tc.targetSlot || ed.child == tc.targetSlot)
			}

			if (tc.improperMat9 != null) {
				if ((res.accelPolarityQuarantinedMask and targetBit) == 0) {
					errs.add("${tc.name}: improper reflection not quarantined (qMask=${res.accelPolarityQuarantinedMask})")
				}
				if (res.accelPolarityO24Idx[tc.targetSlot] != IkMath.O24_IDX_IDENTITY) {
					errs.add("${tc.name}: improper reflection expected o24Idx=0 got ${res.accelPolarityO24Idx[tc.targetSlot]}")
				}
				for (ed in edgesTouchingTarget) {
					if (ws.containsKey(ed.name)) {
						errs.add("${tc.name}: improper reflection must drop strap ${ed.name}")
					}
				}
			} else {
				if (res.accelPolarityO24Idx[tc.targetSlot] != expectedMathIdx) {
					errs.add(
						"${tc.name}: expected o24Idx=$expectedMathIdx got ${res.accelPolarityO24Idx[tc.targetSlot]}",
					)
				}
				if (res.accelPolarityQuarantinedMask != 0) {
					errs.add("${tc.name}: compensated proper O24 should have qMask=0 got ${res.accelPolarityQuarantinedMask}")
				}
				if ((res.accelPolarityFaultMask and targetBit) == 0) {
					errs.add("${tc.name}: faultMask missing target bit (faultMask=${res.accelPolarityFaultMask})")
				}
				for (ed in edgesTouchingTarget) {
					if (!ws.containsKey(ed.name)) {
						errs.add("${tc.name}: compensated proper O24 must preserve strap ${ed.name} (keys=${ws.keys})")
					}
				}
			}

			// 2. End-to-end IkHeadingManager + ContinuousMountingCalibrator + TrackerAccelPolarityMonitor
			val (skel, head, imus) = buildRig(tc.slots)
			try {
				val mgr = skel.ikHeadingManager
				val rawSlotHoldingTarget = if (tc.roleSwapPair != null) {
					val (a, b) = tc.roleSwapPair
					when (tc.targetSlot) {
						a -> b
						b -> a
						else -> tc.targetSlot
					}
				} else {
					tc.targetSlot
				}
				val physTr = imus[rawSlotHoldingTarget]!!
				if (tc.preQuarantine) {
					mgr.trackerAccelPolarityMonitor.seedCalibratedPolarity(
						slot = rawSlotHoldingTarget,
						tracker = physTr,
						ikDefaultsOp = IkDefaults.O24_IDENTITY,
						quarantined = true,
						evaluated = true,
					)
					if (physTr.accelPolarityTrusted) {
						errs.add("${tc.name}: pre-quarantine setup failed")
					}
				}

				fun runMountingPass(applySwaps: Boolean) {
					mgr.handleMountingAction("start")
					val t0Ns = System.nanoTime() + 1_000_000L
					for (i in 0 until st.n) {
						val nowNs = t0Ns + (st.tSec[i] * 1e9).toLong()
						feedSyntheticFrame(st, i, head, imus, nowNs)
						mgr.mounting.tickFromSkeleton(skel, nowNs)
					}
					mgr.handleMountingAction("stop", applySwaps = applySwaps)
					mgr.awaitCalibration()
				}

				runMountingPass(applySwaps = false)

				if (tc.improperMat9 != null) {
					if (physTr.accelPolarityTrusted) {
						errs.add("${tc.name}: live tracker should be untrusted after improper reflection")
					}
					if (physTr.accelPolarityOp != IkDefaults.O24_IDENTITY) {
						errs.add("${tc.name}: live tracker op expected 0 got ${physTr.accelPolarityOp}")
					}
					if (mgr.trackerAccelPolarityMonitor.isSlotTrusted(rawSlotHoldingTarget)) {
						errs.add("${tc.name}: monitor slot should be untrusted")
					}
				} else {
					if (physTr.accelPolarityOp != tc.expectedIkDefaultsOp) {
						errs.add(
							"${tc.name}: live tracker op expected ${tc.expectedIkDefaultsOp} got ${physTr.accelPolarityOp}",
						)
					}
					if (!physTr.accelPolarityTrusted) {
						errs.add("${tc.name}: live tracker expected trusted=true after compensation")
					}
					if (mgr.trackerAccelPolarityMonitor.getResolvedOp(rawSlotHoldingTarget) != tc.expectedIkDefaultsOp) {
						errs.add(
							"${tc.name}: monitor resolvedOp[$rawSlotHoldingTarget] expected ${tc.expectedIkDefaultsOp} " +
								"got ${mgr.trackerAccelPolarityMonitor.getResolvedOp(rawSlotHoldingTarget)}",
						)
					}

					// If role swap case, apply swaps BEFORE manual onMountingReset() (which intentionally clears lastCanonicalOutcome)
					if (tc.roleSwapPair != null) {
						mgr.handleMountingAction("apply", applySwaps = true)
						val postTrackers = ContinuousMountingCalibrator.getSkeletonTrackers(skel)
						val canonTr = postTrackers[tc.targetSlot]
						if (canonTr !== physTr) {
							errs.add("${tc.name}: applySwaps=true did not move swapped physical tracker to canonical slot ${tc.targetSlot}")
						}
						if (physTr.accelPolarityOp != tc.expectedIkDefaultsOp ||
							!physTr.accelPolarityTrusted ||
							mgr.trackerAccelPolarityMonitor.getResolvedOp(tc.targetSlot) != tc.expectedIkDefaultsOp
						) {
							errs.add(
								"${tc.name}: role-swapped apply lost polarity op on canonical slot ${tc.targetSlot}",
							)
						}
						if (mgr.trackerAccelPolarityMonitor.getResolvedOp(rawSlotHoldingTarget) != IkDefaults.O24_IDENTITY) {
							errs.add(
								"${tc.name}: swapped-away slot $rawSlotHoldingTarget kept stale polarity op " +
									"${mgr.trackerAccelPolarityMonitor.getResolvedOp(rawSlotHoldingTarget)}",
							)
						}
					}

					val activeSlot = if (tc.roleSwapPair != null) tc.targetSlot else rawSlotHoldingTarget

					// Must survive onMountingReset()
					mgr.onMountingReset(yawResetIncluded = true)
					if (physTr.accelPolarityOp != tc.expectedIkDefaultsOp || !physTr.accelPolarityTrusted) {
						errs.add("${tc.name}: seeded op did not survive onMountingReset()")
					}

					// Must survive fresh monitor rebind (onSlotTrackerBound) including non-R_z ops 4..23
					val freshMon = TrackerAccelPolarityMonitor()
					val rebindNs = System.nanoTime() + 50_000_000L
					feedSyntheticFrame(st, 0, head, imus, rebindNs)
					mgr.frontEndBus.updateFromSkeleton(skel, rebindNs)
					freshMon.updateFromSkeleton(skel, rebindNs, mgr.frontEndBus)
					if (freshMon.getResolvedOp(activeSlot) != tc.expectedIkDefaultsOp ||
						!freshMon.isSlotTrusted(activeSlot)
					) {
						errs.add(
							"${tc.name}: onSlotTrackerBound failed to preserve op=${tc.expectedIkDefaultsOp} " +
								"(got op=${freshMon.getResolvedOp(activeSlot)}, trusted=${freshMon.isSlotTrusted(activeSlot)})",
						)
					}

					// 2nd consecutive calibration must read tr.getRawAcceleration() with zero double-apply/wipe
					if (tc.runSecondCalib) {
						runMountingPass(applySwaps = false)
						if (physTr.accelPolarityOp != tc.expectedIkDefaultsOp ||
							!physTr.accelPolarityTrusted ||
							mgr.trackerAccelPolarityMonitor.getResolvedOp(rawSlotHoldingTarget) != tc.expectedIkDefaultsOp
						) {
							errs.add(
								"${tc.name}: 2nd consecutive calibration corrupted op (got ${physTr.accelPolarityOp})",
							)
						}
					}
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
			errs
		}

		val flatErrors = errors.flatten()
		assertTrue(
			flatErrors.isEmpty(),
			"Synthetic polarity torture failures (${flatErrors.size}):\n${flatErrors.joinToString("\n")}",
		)
	}

	// =========================================================================
	// 4. 6T Yaw Wrap 180 deg, Zenith Pitch, & -q Hemisphere Continuity
	// =========================================================================

	@Test
	fun testSixTrackerYawWrap180AndZenithAndQuaternionContinuity() {
		// Part A: estimateRobustPsiBody0 in 6T (HIP + CHEST) with ~180 deg turn between i=0 and StandLock
		// placing HIP (+179 deg) and CHEST (-179 deg) on opposite +-PI branches at i=0.
		run {
			val fs = 40.0
			val dt = 1.0 / fs
			val n = 800 // 20.0 s
			val tSec = DoubleArray(n) { it * dt }
			val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
			val psiTrue = 0.20 // rad
			val iStand = 320 // t = 8.0 s (pre-squat upright plateau at psiTrue)
			val yStand = 1.62

			val hmdPos = FloatArray(n * 3)
			val hmdVel = FloatArray(n * 3)
			val hmdAcc = FloatArray(n * 3)
			val hmdQuat = FloatArray(n * 4)
			val hmdW = FloatArray(n * 3)
			val hmdAlpha = FloatArray(n * 3)
			val hmdOk = BooleanArray(n) { true }

			val qFilt = arrayOfNulls<FloatArray>(kSlots)
			val aFilt = arrayOfNulls<FloatArray>(kSlots)
			val wFilt = arrayOfNulls<FloatArray>(kSlots)
			val alphaFilt = arrayOfNulls<FloatArray>(kSlots)
			val imuOk = arrayOfNulls<BooleanArray>(kSlots)
			for (s in SLOTS_6T) {
				qFilt[s] = FloatArray(n * 4)
				aFilt[s] = FloatArray(n * 3)
				wFilt[s] = FloatArray(n * 3)
				alphaFilt[s] = FloatArray(n * 3)
				imuOk[s] = BooleanArray(n) { true }
			}

			val rTmp = DoubleArray(9)
			val rRaw0 = Array(kSlots) {
				DoubleArray(9).also { m ->
					m[0] = 1.0
					m[4] = 1.0
					m[8] = 1.0
				}
			}

			val twistRad = Math.toRadians(1.2)
			for (i in 0 until n) {
				val t = tSec[i]
				// Smooth 180 deg turn from psiTrue + PI (0..3 s) down to psiTrue (6..20 s)
				val turnFrac = ((t - 3.0) / 3.0).coerceIn(0.0, 1.0)
				val turnSmooth = turnFrac * turnFrac * (3.0 - 2.0 * turnFrac)
				val bodyYaw = psiTrue + PI * (1.0 - turnSmooth)
				val sq = smoothWindow(t, 10.5, 13.5, 0.5)

				// Glanced HMD at StandLock instant (~10 deg), aligned with body on pre/post plateaus
				val standGlance = if (abs(t - tSec[iStand]) < 0.25) Math.toRadians(10.0) else 0.0
				val hmdYaw = bodyYaw + standGlance
				IkMath.rotYMat3(hmdYaw, rTmp, 0)
				val qH = IkMath.mat3ToQuat(rTmp, 0)
				hmdQuat[i * 4 + 0] = qH.x
				hmdQuat[i * 4 + 1] = qH.y
				hmdQuat[i * 4 + 2] = qH.z
				hmdQuat[i * 4 + 3] = qH.w
				hmdPos[i * 3 + 1] = (yStand - 0.45 * sq).toFloat()

				// Slight opposite twist at i=0 puts HIP at +178.8 deg and CHEST at -178.8 deg rel to stand
				val twistNow = twistRad * (1.0 - turnSmooth)
				val hipYaw = bodyYaw - twistNow
				val chYaw = bodyYaw + twistNow
				val thPitch = -0.85 * sq

				fun writeSlotQuat(slot: Int, rx: Double, ry: Double) {
					val mY = DoubleArray(9)
					val mX = DoubleArray(9)
					val mR = DoubleArray(9)
					IkMath.rotYMat3(ry, mY, 0)
					IkMath.so3Exp(rx, 0.0, 0.0, mX, 0)
					IkMath.mat3Mul(mY, 0, mX, 0, mR, 0)
					val q = IkMath.mat3ToQuat(mR, 0)
					val dst = qFilt[slot]!!
					dst[i * 4 + 0] = q.x
					dst[i * 4 + 1] = q.y
					dst[i * 4 + 2] = q.z
					dst[i * 4 + 3] = q.w
					if (i == iStand) {
						System.arraycopy(mR, 0, rRaw0[slot], 0, 9)
					}
				}
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_HIP, 0.0, hipYaw)
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_CHEST, 0.0, chYaw)
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_L_TH, thPitch, bodyYaw)
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_R_TH, thPitch, bodyYaw)
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_L_SH, 0.45 * sq, bodyYaw)
				writeSlotQuat(UnifiedCalibrationSolver.SLOT_R_SH, 0.45 * sq, bodyYaw)
			}

			val proc = UnifiedCalibrationSolver.PreprocessedStream(
				fs = fs,
				dt = dt,
				n = n,
				tSec = tSec,
				activeSlots = SLOTS_6T,
				rawIdxForSlot = IntArray(kSlots) { if (it in SLOTS_6T) it else -1 },
				slotIsImu = BooleanArray(kSlots) { it in SLOTS_6T },
				slotHasAccel = BooleanArray(kSlots) { it in SLOTS_6T },
				hmdPos = hmdPos,
				hmdVel = hmdVel,
				hmdAcc = hmdAcc,
				hmdQuat = hmdQuat,
				hmdW = hmdW,
				hmdAlpha = hmdAlpha,
				hmdOk = hmdOk,
				ctrlPos = arrayOfNulls(2),
				ctrlAcc = arrayOfNulls(2),
				ctrlValid = Array(2) { BooleanArray(n) },
				hasHandRotInput = false,
				ctrlRot = arrayOfNulls(2),
				ctrlNeedReset = arrayOfNulls(2),
				ctrlRotUsable = BooleanArray(2),
				qFilt = qFilt,
				aFilt = aFilt,
				wFilt = wFilt,
				alphaFilt = alphaFilt,
				accelOk = arrayOfNulls(kSlots),
				imuOk = imuOk,
			)
			val rHmd0 = DoubleArray(9)
			IkMath.rotYMat3(psiTrue + Math.toRadians(10.0), rHmd0, 0)
			val stand = UnifiedCalibrationSolver.StandAnchorResult(
				i0 = iStand,
				t0Sec = tSec[iStand],
				yStandHmd = yStand,
				yHighP95 = yStand,
				rHmd0 = rHmd0,
				psiHmd0 = psiTrue + Math.toRadians(10.0),
				rRaw0 = rRaw0,
			)
			val cfg = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = TRUE_BONES_13,
				standAnchor = UnifiedCalibrationSolver.StandAnchorInput(
					hasExplicitStandWindow = false,
					qRawStand = Array(kSlots) { Quaternion.IDENTITY },
					hmdYawStandRad = stand.psiHmd0,
					yStandM = yStand,
				),
			)
			val psiOut = UnifiedCalibrationSolver.estimateRobustPsiBody0(
				proc = proc,
				stand = stand,
				config = cfg,
				activeSet = SLOTS_6T.toSet(),
				phiInit = DoubleArray(kSlots),
				lNeckN = 0.088,
				lSpN = 0.580,
				lHipN = 0.042,
				lThN = 0.415,
				lTiN = 0.424,
			)
			val errDeg = abs(IkMath.wrapRad(psiOut - psiTrue)) * RAD_TO_DEG
			assertTrue(
				errDeg < 2.0,
				"6T estimateRobustPsiBody0 flipped/errored across +-PI wrap: expected=${psiTrue * RAD_TO_DEG} deg, " +
					"got=${psiOut * RAD_TO_DEG} deg (err=$errDeg deg)",
			)
		}

		// Part B: computeRobustBodyHeadingForChest with HMD zenith pitch (+Y and -Y up, hypot(fx, fz) < 1e-6)
		run {
			val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
			val n = 40
			val yawTrue = 0.65 // rad (~37.2 deg)
			for (pitchSign in doubleArrayOf(+1.0, -1.0)) {
				val tSec = DoubleArray(n) { it * 0.025 }
				val hmdQuat = FloatArray(n * 4)
				val qCh = FloatArray(n * 4)
				val rH = DoubleArray(9)
				val rY = DoubleArray(9)
				val rX = DoubleArray(9)
				IkMath.rotYMat3(yawTrue, rY, 0)
				IkMath.so3Exp(pitchSign * 0.5 * PI, 0.0, 0.0, rX, 0)
				IkMath.mat3Mul(rY, 0, rX, 0, rH, 0)
				assertTrue(hypot(-rH[2], -rH[8]) < 1e-6, "Zenith test matrix must satisfy hypot(fx, fz) < 1e-6")
				val qH = IkMath.mat3ToQuat(rH, 0)
				val qC = IkMath.mat3ToQuat(rY, 0)
				for (i in 0 until n) {
					hmdQuat[i * 4 + 0] = qH.x
					hmdQuat[i * 4 + 1] = qH.y
					hmdQuat[i * 4 + 2] = qH.z
					hmdQuat[i * 4 + 3] = qH.w
					qCh[i * 4 + 0] = qC.x
					qCh[i * 4 + 1] = qC.y
					qCh[i * 4 + 2] = qC.z
					qCh[i * 4 + 3] = qC.w
				}
				val qFilt = arrayOfNulls<FloatArray>(kSlots)
				qFilt[UnifiedCalibrationSolver.SLOT_CHEST] = qCh
				val imuOk = arrayOfNulls<BooleanArray>(kSlots)
				imuOk[UnifiedCalibrationSolver.SLOT_CHEST] = BooleanArray(n) { true }
				val rRaw0 = Array(kSlots) {
					DoubleArray(9).also { m ->
						m[0] = 1.0
						m[4] = 1.0
						m[8] = 1.0
					}
				}
				System.arraycopy(rY, 0, rRaw0[UnifiedCalibrationSolver.SLOT_CHEST], 0, 9)
				val proc = UnifiedCalibrationSolver.PreprocessedStream(
					fs = 40.0,
					dt = 0.025,
					n = n,
					tSec = tSec,
					activeSlots = intArrayOf(UnifiedCalibrationSolver.SLOT_CHEST),
					rawIdxForSlot = IntArray(kSlots) { if (it == UnifiedCalibrationSolver.SLOT_CHEST) it else -1 },
					slotIsImu = BooleanArray(kSlots) { it == UnifiedCalibrationSolver.SLOT_CHEST },
					slotHasAccel = BooleanArray(kSlots) { it == UnifiedCalibrationSolver.SLOT_CHEST },
					hmdPos = FloatArray(n * 3),
					hmdVel = FloatArray(n * 3),
					hmdAcc = FloatArray(n * 3),
					hmdQuat = hmdQuat,
					hmdW = FloatArray(n * 3),
					hmdAlpha = FloatArray(n * 3),
					hmdOk = BooleanArray(n) { true },
					ctrlPos = arrayOfNulls(2),
					ctrlAcc = arrayOfNulls(2),
					ctrlValid = Array(2) { BooleanArray(n) },
					hasHandRotInput = false,
					ctrlRot = arrayOfNulls(2),
					ctrlNeedReset = arrayOfNulls(2),
					ctrlRotUsable = BooleanArray(2),
					qFilt = qFilt,
					aFilt = arrayOfNulls(kSlots),
					wFilt = arrayOfNulls(kSlots),
					alphaFilt = arrayOfNulls(kSlots),
					accelOk = arrayOfNulls(kSlots),
					imuOk = imuOk,
				)
				val stand = UnifiedCalibrationSolver.StandAnchorResult(
					i0 = 0,
					t0Sec = 0.0,
					yStandHmd = 1.62,
					yHighP95 = 1.62,
					rHmd0 = rH,
					psiHmd0 = yawTrue,
					rRaw0 = rRaw0,
				)
				val ctx = RoleVerificationContext(
					work = RoleScratch(n),
					pacer = null,
					proc = proc,
					stand = stand,
					active = intArrayOf(UnifiedCalibrationSolver.SLOT_CHEST),
					activeSet = setOf(UnifiedCalibrationSolver.SLOT_CHEST),
					treeEdges = emptyList(),
					idMap = IntArray(kSlots) { it },
					quarantined = BooleanArray(kSlots),
					accelOk = BooleanArray(kSlots),
					rmsA = DoubleArray(kSlots),
					cAcc = DoubleArray(kSlots),
					cAccHmd = 0.0,
					cAng = DoubleArray(kSlots),
					hmdNres = DoubleArray(kSlots),
					hmdPsi = DoubleArray(kSlots),
					hmdU = Array(kSlots) { DoubleArray(6) },
					hasCtrl = BooleanArray(2),
					ctrlObsW = Array(2) { DoubleArray(kSlots) },
					ctrlNres = Array(2) { DoubleArray(kSlots) },
					ctrlSub = arrayOfNulls(2),
					nres = Array(kSlots) { DoubleArray(kSlots) },
					pairPsi = Array(kSlots) { DoubleArray(kSlots) },
					pairUi = Array(kSlots) { Array(kSlots) { DoubleArray(3) } },
					pairUj = Array(kSlots) { Array(kSlots) { DoubleArray(3) } },
					hingeMat = Array(kSlots) { DoubleArray(kSlots) },
					blindMode = false,
					sphCos24 = DoubleArray(24),
					sphSin24 = DoubleArray(24),
				)
				val heading = UnifiedCalibrationSolver.computeRobustBodyHeadingForChest(
					ctx = ctx,
					rch = UnifiedCalibrationSolver.SLOT_CHEST,
					phiCh = 0.0,
				)
				assertTrue(heading.isFinite(), "Zenith pitchSign=$pitchSign returned non-finite yaw: $heading")
				val errDeg = abs(IkMath.wrapRad(heading - yawTrue)) * RAD_TO_DEG
				assertTrue(
					errDeg < 2.0,
					"Zenith pitchSign=$pitchSign flipped yaw: expected=${yawTrue * RAD_TO_DEG}, got=${heading * RAD_TO_DEG}",
				)
			}
		}

		// Part C: -q quaternion hemisphere sign-flip exact invariance
		run {
			val base = generateSyntheticStream(
				seed = 4242L,
				activeSlots = SLOTS_6T,
				properFixMathIdxBySlot = mapOf(UnifiedCalibrationSolver.SLOT_HIP to IkMath.O24_IDX_RZ180),
				flipAlternateQuatSign = false,
			)
			val flipped = generateSyntheticStream(
				seed = 4242L,
				activeSlots = SLOTS_6T,
				properFixMathIdxBySlot = mapOf(UnifiedCalibrationSolver.SLOT_HIP to IkMath.O24_IDX_RZ180),
				flipAlternateQuatSign = true,
			)
			val cfg = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = DEFAULT_INIT_BONES_13,
				enableRoleVerification = false,
				polarityMode = "auto",
			)
			val r0 = UnifiedCalibrationSolver.solve(base.input, cfg)
			val r1 = UnifiedCalibrationSolver.solve(flipped.input, cfg)
			assertTrue(r0.solved && r1.solved, "-q continuity solve failed: ${r0.message} / ${r1.message}")
			assertEquals(
				r0.accelPolarityO24Idx[UnifiedCalibrationSolver.SLOT_HIP],
				r1.accelPolarityO24Idx[UnifiedCalibrationSolver.SLOT_HIP],
				"-q hemisphere flips changed polarity o24Idx",
			)
			val yawDiffDeg = abs(IkMath.wrapRad(r0.worldYawStandRad - r1.worldYawStandRad)) * RAD_TO_DEG
			assertTrue(yawDiffDeg < 1e-3, "-q hemisphere flips shifted worldYawStand by $yawDiffDeg deg")
			for (b in r0.boneLengthsM.indices) {
				assertEquals(
					r0.boneLengthsM[b],
					r1.boneLengthsM[b],
					1e-5,
					"-q hemisphere flips altered bone[$b]",
				)
			}
			for (s in SLOTS_6T) {
				val ang = mat3AngDeg(r0.rSensorToBone[s], r1.rSensorToBone[s])
				assertTrue(ang < 1e-2, "-q hemisphere flips shifted rSensorToBone[$s] by $ang deg")
			}
		}
	}

	// =========================================================================
	// 5. Preview Snapshot: Inward PCB, 6T Chest/Waist & Thigh Knee Fallback
	// =========================================================================

	@Test
	fun testPreviewSnapshotInwardPcb6TChestAndThighKneeFallback() {
		// Part A: Outward +Z PCB vs Inward -Z PCB across all 9 joints (including Front & Back CHEST)
		for (chestBack in booleanArrayOf(false, true)) {
			for (inwardPcb in booleanArrayOf(false, true)) {
				val (skel, head, imus) = buildRig(SLOTS_9T)
				try {
					val mgr = skel.ikHeadingManager
					val lTh = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
					val lUch = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
					val lCh = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
					val lWa = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
					val lHi = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HIP).toDouble()
					val lSn = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
					val lUa = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
					val wh = 0.5 * skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
					val wShHalf = 0.5 * skel.humanPoseManager.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
					val lChTot = lUch + lCh

					// Desired physical skin-side directions in bone frame (outward from body/limb)
					val chestSideZ = if (chestBack) +0.095 else -0.095
					val skinPosBySlot = arrayOf(
						doubleArrayOf(0.00, -0.5 * lHi, +0.080), // HIP: back (+Z)
						doubleArrayOf(0.00, -0.5 * lWa, -0.075), // WAIST: front (-Z)
						doubleArrayOf(0.00, -0.5 * lCh, chestSideZ), // CHEST: front (-Z) or back (+Z)
						doubleArrayOf(-0.065, -0.45 * lTh, 0.00), // L_TH: outer left (-X)
						doubleArrayOf(+0.065, -0.45 * lTh, 0.00), // R_TH: outer right (+X)
						doubleArrayOf(-0.045, -0.55 * lSn, 0.00), // L_SH: outer left (-X)
						doubleArrayOf(+0.045, -0.55 * lSn, 0.00), // R_SH: outer right (+X)
						doubleArrayOf(-0.060, -0.45 * lUa, 0.00), // L_UA: outer left (-X)
						doubleArrayOf(+0.060, -0.45 * lUa, 0.00), // R_UA: outer right (+X)
					)

					// Set each tracker's PCB local orientation so +Z points along outward skin side (outwardPcb)
					// or 180 deg opposite (inwardPcb), while bone itself stays at Quaternion.IDENTITY.
					val nowNs = System.nanoTime()
					head.position = Vector3(0f, 1.62f, 0f)
					head.setRotation(Quaternion.IDENTITY)
					setLastDataTickNs(head, nowNs)
					for (s in SLOTS_9T) {
						val tr = imus[s]!!
						val sx = skinPosBySlot[s][0]
						val sz = skinPosBySlot[s][2]
						val yawOutDeg = Math.toDegrees(atan2(sx, sz))
						val pcbYawDeg = if (inwardPcb) yawOutDeg + 180.0 else yawOutDeg
						val qPcb = qRotY(pcbYawDeg)
						tr.setRotation(qPcb)
						setLastDataTickNs(tr, nowNs)
						tr.resetsHandler.applyContinuousMountingFromStand(
							qRawStand = qPcb,
							hmdYawStandRad = 0f,
							mountPhiRad = 0f,
						)
					}

					// Build exact OTPE edge warm starts consistent with skinPosBySlot
					// E0 (HIP->WAIST): -u_p = rawLoc(HIP), -u_c = ...
					// E1 (WAIST->CHEST): -u_p = rawLoc(WAIST), [0,-lCh,0] - u_c = rawLoc(CHEST)
					// E2/E3 (HIP->L/R_TH): [-/+wh, -lHi, 0] - u_p = rawLoc(HIP), -u_c = rawLoc(TH)
					// E4/E5 (TH->SH): -u_c = rawLoc(SH)
					// E6/E7 (CH->UA): -u_c = rawLoc(UA)
					val ws = linkedMapOf(
						"HIP->WAIST" to doubleArrayOf(
							-skinPosBySlot[0][0],
							-skinPosBySlot[0][1],
							-skinPosBySlot[0][2],
							-skinPosBySlot[1][0],
							-lWa - skinPosBySlot[1][1],
							-skinPosBySlot[1][2],
						),
						"WAIST->CHEST" to doubleArrayOf(
							-skinPosBySlot[1][0],
							-skinPosBySlot[1][1],
							-skinPosBySlot[1][2],
							-skinPosBySlot[2][0],
							-lCh - skinPosBySlot[2][1],
							-skinPosBySlot[2][2],
						),
						"HIP->L_TH" to doubleArrayOf(
							-wh - skinPosBySlot[0][0],
							-lHi - skinPosBySlot[0][1],
							-skinPosBySlot[0][2],
							-skinPosBySlot[3][0],
							-skinPosBySlot[3][1],
							-skinPosBySlot[3][2],
						),
						"HIP->R_TH" to doubleArrayOf(
							+wh - skinPosBySlot[0][0],
							-lHi - skinPosBySlot[0][1],
							-skinPosBySlot[0][2],
							-skinPosBySlot[4][0],
							-skinPosBySlot[4][1],
							-skinPosBySlot[4][2],
						),
						"L_TH->L_SH" to doubleArrayOf(
							-skinPosBySlot[3][0],
							-lTh - skinPosBySlot[3][1],
							-skinPosBySlot[3][2],
							-skinPosBySlot[5][0],
							-skinPosBySlot[5][1],
							-skinPosBySlot[5][2],
						),
						"R_TH->R_SH" to doubleArrayOf(
							-skinPosBySlot[4][0],
							-lTh - skinPosBySlot[4][1],
							-skinPosBySlot[4][2],
							-skinPosBySlot[6][0],
							-skinPosBySlot[6][1],
							-skinPosBySlot[6][2],
						),
						"CH->L_UA" to doubleArrayOf(
							-0.9 * wShHalf,
							+0.22 * lChTot,
							+0.10,
							-skinPosBySlot[7][0],
							-skinPosBySlot[7][1],
							-skinPosBySlot[7][2],
						),
						"CH->R_UA" to doubleArrayOf(
							+0.9 * wShHalf,
							+0.22 * lChTot,
							+0.10,
							-skinPosBySlot[8][0],
							-skinPosBySlot[8][1],
							-skinPosBySlot[8][2],
						),
					)
					mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(skel)
					val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
						ws,
						skeleton = skel,
						measuredArmMask = (1 shl 6) or (1 shl 7),
					)
					assertEquals(8, loaded, "All 8 9T edges should load cleanly")

					skel.updatePose(nowNs)
					val snap = mgr.forceRefreshSnapshot()
					val partOrder = arrayOf(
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
					val byPart = snap.trackerVisuals.associateBy { it.bodyPart }
					for (s in SLOTS_9T) {
						val part = partOrder[s]
						val vis = byPart[part]!!
						assertTrue(vis.learned, "$part (chestBack=$chestBack, inward=$inwardPcb) must be learned")
						val vx = vis.localOffsetMeters[0]
						val vz = vis.localOffsetMeters[2]
						val tx = skinPosBySlot[s][0]
						val tz = skinPosBySlot[s][2]
						val alignDot = vx * tx + vz * tz
						assertTrue(
							alignDot > 0.001,
							"$part (chestBack=$chestBack, inward=$inwardPcb) flipped 180 deg across body/limb: " +
								"vis=($vx, $vz) vs true=($tx, $tz)",
						)
					}
				} finally {
					skel.ikHeadingManager.shutdown()
				}
			}
		}

		// Part B1: 6T HIP+CHEST via E8 (HIP->CHEST) -> both HIP and CHEST learned == true
		run {
			val (skel, head, imus) = buildRig(SLOTS_6T)
			try {
				val mgr = skel.ikHeadingManager
				val nowNs = System.nanoTime()
				head.position = Vector3(0f, 1.62f, 0f)
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				for (s in SLOTS_6T) {
					imus[s]!!.setRotation(Quaternion.IDENTITY)
					setLastDataTickNs(imus[s]!!, nowNs)
				}
				mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(skel)
				val uChY = -0.11
				val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					mapOf("HIP->CHEST" to doubleArrayOf(0.0, 0.14, -0.075, 0.0, uChY, 0.085)),
					skeleton = skel,
				)
				assertEquals(1, loaded, "6T E8 HIP->CHEST warm start should load")
				skel.updatePose(nowNs)
				val byPart = mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				assertTrue(byPart["HIP"]!!.learned, "6T HIP+CHEST: HIP must be learned via E8")
				assertTrue(byPart["CHEST"]!!.learned, "6T HIP+CHEST: CHEST must be learned via E8")
				val lCh = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
				val lWa = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
				assertEquals(
					-lCh - 0.5 * lWa - uChY,
					byPart["CHEST"]!!.localOffsetMeters[1],
					1e-6,
					"6T CHEST E8 axial Y mismatch",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Part B2: 6T WAIST+CHEST (WAIST in slot 0, no HIP) -> WAIST & CHEST learned == true, HIP learned == false
		run {
			val (skel, head, imus) = buildRig(SLOTS_6T, waistInSlot0 = true)
			try {
				val mgr = skel.ikHeadingManager
				val nowNs = System.nanoTime()
				head.position = Vector3(0f, 1.62f, 0f)
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				for (s in SLOTS_6T) {
					imus[s]!!.setRotation(Quaternion.IDENTITY)
					setLastDataTickNs(imus[s]!!, nowNs)
				}
				mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(skel)
				val uWaY = 0.10
				val uChY = -0.10
				val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					mapOf("HIP->CHEST" to doubleArrayOf(0.0, uWaY, -0.070, 0.0, uChY, 0.085)),
					skeleton = skel,
				)
				assertEquals(1, loaded, "6T WAIST+CHEST E8 warm start should load")
				skel.updatePose(nowNs)
				val byPart = mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				assertTrue(byPart["WAIST"]!!.learned, "6T WAIST+CHEST: WAIST (slot 0) must be learned")
				assertTrue(byPart["CHEST"]!!.learned, "6T WAIST+CHEST: CHEST must be learned via E8")
				assertFalse(byPart["HIP"]!!.learned, "6T WAIST+CHEST: absent HIP must stay learned == false")
				val lCh = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
				assertEquals(
					-lCh - uChY,
					byPart["CHEST"]!!.localOffsetMeters[1],
					1e-6,
					"6T WAIST+CHEST CHEST E8 axial Y mismatch",
				)
				assertEquals(
					-uWaY,
					byPart["WAIST"]!!.localOffsetMeters[1],
					1e-6,
					"6T WAIST+CHEST WAIST E8 axial Y mismatch",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Part C: Thigh knee-edge E4/E5 fallback when E2/E3 is unlearned/quarantined
		run {
			val (skel, head, imus) = buildRig(SLOTS_6T)
			try {
				val mgr = skel.ikHeadingManager
				val lTh = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
				val nowNs = System.nanoTime()
				head.position = Vector3(0f, 1.62f, 0f)
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				for (s in SLOTS_6T) {
					imus[s]!!.setRotation(Quaternion.IDENTITY)
					setLastDataTickNs(imus[s]!!, nowNs)
				}
				mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(skel)
				// u_p.y = -0.14 -> expected thigh axial y = -lTh - (-0.14) = -0.28 (distinct from midpoint -0.21)
				val uPyL = -0.14
				val uPyR = -0.12
				val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					mapOf(
						"L_TH->L_SH" to doubleArrayOf(0.055, uPyL, 0.015, 0.040, 0.22, 0.010),
						"R_TH->R_SH" to doubleArrayOf(-0.055, uPyR, 0.015, -0.040, 0.22, 0.010),
					),
					skeleton = skel,
				)
				assertEquals(2, loaded, "Knee edges E4/E5 warm start should load")
				assertFalse(mgr.trackerPositionEstimator.isEdgeWarmTrusted(2), "E2 must remain unlearned")
				assertFalse(mgr.trackerPositionEstimator.isEdgeWarmTrusted(3), "E3 must remain unlearned")

				skel.updatePose(nowNs)
				val byPart = mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				val lThVis = byPart["LEFT_UPPER_LEG"]!!
				val rThVis = byPart["RIGHT_UPPER_LEG"]!!
				assertTrue(lThVis.learned, "LEFT_UPPER_LEG must be learned via E4 fallback")
				assertTrue(rThVis.learned, "RIGHT_UPPER_LEG must be learned via E5 fallback")
				assertEquals(-lTh - uPyL, lThVis.localOffsetMeters[1], 1e-6, "L_TH knee-edge fallback axial Y")
				assertEquals(-lTh - uPyR, rThVis.localOffsetMeters[1], 1e-6, "R_TH knee-edge fallback axial Y")
				assertTrue(
					abs(lThVis.localOffsetMeters[1] - (-0.5 * lTh)) > 0.03,
					"L_TH fallback must not collapse to nominal midpoint",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	/**
	 * Invariant: applying FirstTimeSetup with `applyMounting = false, applySwaps = false` when a
	 * tracker's calibrated accel polarity changes (e.g. HIP O24_IDENTITY -> O24_RZ_180) must flush
	 * stale front-end / OTPE / estimator state on the changed slot via `onAccelPolarityStateChanged`
	 * (preserving existing OTPE priors via `preservePrior = true`) without wiping untouched slots.
	 * Tier 1 data/logic (parallel-safe, zero shared mutable state; single 6T synthetic solve).
	 */
	@Test
	fun testFirstTimeSetupNoMountPolarityChangeFlushesStaleStatePreservesValidStraps() {
		val st = generateSyntheticStream(
			seed = 9187L,
			activeSlots = SLOTS_6T,
			properFixMathIdxBySlot = mapOf(UnifiedCalibrationSolver.SLOT_HIP to IkMath.O24_IDX_RZ180),
		)
		val (skel, head, imus) = buildRig(SLOTS_6T)
		try {
			val mgr = skel.ikHeadingManager
			val hipTr = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
			mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(skel)
			val e8Prior = doubleArrayOf(0.0, 0.14, -0.075, 0.0, -0.11, 0.085)
			val e4Prior = doubleArrayOf(0.055, -0.14, 0.015, 0.040, 0.22, 0.010)
			val e5Prior = doubleArrayOf(-0.055, -0.12, 0.015, -0.040, 0.22, 0.010)
			val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
				mapOf(
					"HIP->CHEST" to e8Prior,
					"L_TH->L_SH" to e4Prior,
					"R_TH->R_SH" to e5Prior,
				),
				skeleton = skel,
			)
			assertEquals(3, loaded, "Pre-existing E8/E4/E5 warm starts should load")

			mgr.handleFirstTimeSetupAction("start")
			val t0Ns = System.nanoTime() + 1_000_000L
			for (i in 0 until st.n) {
				val nowNs = t0Ns + (st.tSec[i] * 1e9).toLong()
				feedSyntheticFrame(st, i, head, imus, nowNs)
				mgr.firstTimeSetup.captureTickFromSkeleton(skel, nowNs)
			}
			mgr.handleFirstTimeSetupAction("stop")
			mgr.awaitCalibration()

			// Step live ticks while unpaused before Apply so frontEndBus is initialized on all 6T slots
			val tLive0Ns = t0Ns + ((st.tSec[st.n - 1] + 0.05) * 1e9).toLong()
			for (k in 0 until 3) {
				val tickNs = tLive0Ns + k * 5_000_000L
				feedSyntheticFrame(st, st.n - 1, head, imus, tickNs)
				skel.updatePose(tickNs)
			}
			assertTrue(mgr.frontEndBus.slotInitialized[0], "HIP frontEndBus slot must be initialized before apply")
			assertTrue(mgr.frontEndBus.slotInitialized[2], "CHEST frontEndBus slot must be initialized before apply")
			assertEquals(IkDefaults.O24_IDENTITY, hipTr.accelPolarityOp, "HIP polarity should start at identity before apply")
			val epochBefore = mgr.trackerPositionEstimator.currentMountEpoch

			mgr.handleFirstTimeSetupAction("apply", applyMounting = false, applySwaps = false)

			assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "HIP polarity must be seeded to Rz180")
			assertTrue(hipTr.accelPolarityTrusted, "HIP polarity must be trusted after Rz180 compensation")
			assertEquals(
				IkDefaults.O24_RZ_180,
				mgr.trackerAccelPolarityMonitor.getResolvedOp(0),
				"Live monitor must record HIP Rz180",
			)
			assertFalse(
				mgr.frontEndBus.slotInitialized[0],
				"HIP frontEndBus slot must be flushed via onAccelPolarityStateChanged",
			)
			assertFalse(
				mgr.frontEndBus.slotInitialized[1],
				"6T mirrored WAIST frontEndBus slot must be flushed when HIP polarity changes",
			)
			assertTrue(
				mgr.frontEndBus.slotInitialized[2],
				"Untouched CHEST frontEndBus slot must stay initialized",
			)
			assertTrue(
				mgr.trackerPositionEstimator.currentMountEpoch > epochBefore,
				"Mount epoch must advance via bumpMountEpochForPolarityFix",
			)
			assertTrue(
				mgr.trackerPositionEstimator.isEdgeVerifying(IkDefaults.EDGE_HIP_CHEST_DIRECT),
				"E8 touching HIP must enter verify mode (preservePrior=true) rather than blind wipe",
			)
			val uE8After = DoubleArray(6)
			mgr.trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, uE8After)
			assertEquals(e8Prior[1], uE8After[1], 1e-6, "E8 prior u_p.y must be preserved across polarity flush")
			assertEquals(e8Prior[4], uE8After[4], 1e-6, "E8 prior u_c.y must be preserved across polarity flush")
			assertTrue(mgr.trackerPositionEstimator.isEdgeWarmTrusted(4), "Untouched E4 warm-start must stay intact")
			assertTrue(mgr.trackerPositionEstimator.isEdgeWarmTrusted(5), "Untouched E5 warm-start must stay intact")
			assertFalse(mgr.trackerPositionEstimator.isEdgeVerifying(4), "Untouched E4 must not be reset")
			assertFalse(mgr.trackerPositionEstimator.isEdgeVerifying(5), "Untouched E5 must not be reset")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 8. WP1: Repeat-Calibration Rz180 Survival on Real 134508 (35 s & 48 s)
	// =========================================================================

	@Test
	fun testFullToShort134508RecalibrationPreservesConfirmedRz180AcrossAllThreeCalibrators() {
		// Invariant: Full 134508 confirmation of HIP=Rz180 followed by inconclusive 35 s / 48 s
		// recaptures across Auto-Mount, Proportions, and First-Time Setup preserves HIP=Rz180
		// live (and on post-repeat preUpdatePose ticks) and applies Rz180 exactly 1x in batch.
		// Tier 1 (parallel-safe, <= 4 workers / < 512 MB heap).
		val file134508 = findCaptureFile("shark.test.134508.bin", "user1_2026-12-12_134508.slimebin")
		Assumptions.assumeTrue(
			file134508 != null,
			"user1_2026-12-12_134508.slimebin is required for repeat-calibration survival test",
		)
		val slFull = SlimebinTestCache.loadSlice(file134508!!, tStartS = 0.0, tEndS = 1000.0, stride = 2)
		val t0Full = slFull.t[0]
		val cfgFixed = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_INIT_BONES_13,
			enableRoleVerification = true,
			polarityMode = "auto",
		)

		// Batch-level exact 1x control on 35 s and 48 s prefixes
		val priorArr = IntArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS).apply {
			this[UnifiedCalibrationSolver.SLOT_HIP] = IkMath.O24_IDX_RZ180
		}
		val rz180Off = IkMath.O24_IDX_RZ180 * 9
		for (prefS in doubleArrayOf(35.0, 48.0)) {
			val slP = SlimebinTestCache.loadSlice(file134508, tStartS = 0.0, tEndS = prefS, stride = 1)
			val baseIn = sliceToCaptureInput6T(slP)
			val cinPrior = UnifiedCalibrationSolver.CaptureInput(
				nFrames = baseIn.nFrames,
				kSlots = baseIn.kSlots,
				tSec = baseIn.tSec,
				hmdPos = baseIn.hmdPos,
				hmdRot = baseIn.hmdRot,
				connMask = baseIn.connMask,
				freshMask = baseIn.freshMask,
				qRaw = baseIn.qRaw,
				aRaw = baseIn.aRaw,
				isImu = baseIn.isImu,
				hasAcceleration = baseIn.hasAcceleration,
				priorPolarityO24Idx = priorArr,
			)
			val resPrior = UnifiedCalibrationSolver.solve(cinPrior, cfgFixed)
			assertTrue(resPrior.solved, "134508 ${prefS}s prior solve failed: ${resPrior.message}")
			assertEquals(
				IkMath.O24_IDX_RZ180,
				resPrior.accelPolarityO24Idx[UnifiedCalibrationSolver.SLOT_HIP],
				"134508 ${prefS}s must preserve HIP=Rz180 in batch",
			)
			assertEquals(0, resPrior.accelPolarityQuarantinedMask, "134508 ${prefS}s must not quarantine HIP")
			assertTrue(
				(resPrior.accelPolarityFaultMask and 1) != 0,
				"134508 ${prefS}s fault mask must include surviving HIP prior",
			)
			assertEquals(
				0,
				resPrior.accelPolarityEvaluatedMask and 1,
				"134508 ${prefS}s inconclusive HIP must keep evaluatedMask bit 0 == 0",
			)
			val wsPrior = resPrior.strapWarmStart
			assertNotNull(wsPrior, "134508 ${prefS}s strapWarmStart null")
			val uPrior = wsPrior!!["HIP->L_TH"]
			assertNotNull(uPrior, "134508 ${prefS}s missing HIP->L_TH")

			// Control: manually pre-apply Rz180 to HIP raw stream with zero prior
			val aCorr = CaptureFloats(baseIn.aRaw.size)
			for (idx in 0 until baseIn.aRaw.size) aCorr[idx] = baseIn.aRaw[idx]
			val rMat = DoubleArray(9)
			val vPcb = DoubleArray(3)
			val vRot = DoubleArray(3)
			val vW = DoubleArray(3)
			val kSlots = baseIn.kSlots
			for (i in 0 until baseIn.nFrames) {
				val qOff = (i * kSlots + UnifiedCalibrationSolver.SLOT_HIP) * 4
				val aOff = (i * kSlots + UnifiedCalibrationSolver.SLOT_HIP) * 3
				IkMath.quatToMat3(
					baseIn.qRaw[qOff + 0].toDouble(),
					baseIn.qRaw[qOff + 1].toDouble(),
					baseIn.qRaw[qOff + 2].toDouble(),
					baseIn.qRaw[qOff + 3].toDouble(),
					rMat,
					0,
				)
				IkMath.mat3MulTransVec(
					rMat,
					0,
					aCorr[aOff + 0].toDouble(),
					aCorr[aOff + 1].toDouble(),
					aCorr[aOff + 2].toDouble(),
					vPcb,
					0,
				)
				IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, rz180Off, vPcb[0], vPcb[1], vPcb[2], vRot, 0)
				IkMath.mat3MulVec(rMat, 0, vRot[0], vRot[1], vRot[2], vW, 0)
				aCorr[aOff + 0] = vW[0].toFloat()
				aCorr[aOff + 1] = vW[1].toFloat()
				aCorr[aOff + 2] = vW[2].toFloat()
			}
			val cinCtrl = UnifiedCalibrationSolver.CaptureInput(
				nFrames = baseIn.nFrames,
				kSlots = baseIn.kSlots,
				tSec = baseIn.tSec,
				hmdPos = baseIn.hmdPos,
				hmdRot = baseIn.hmdRot,
				connMask = baseIn.connMask,
				freshMask = baseIn.freshMask,
				qRaw = baseIn.qRaw,
				aRaw = aCorr,
				isImu = baseIn.isImu,
				hasAcceleration = baseIn.hasAcceleration,
			)
			val resCtrl = UnifiedCalibrationSolver.solve(cinCtrl, cfgFixed)
			assertTrue(resCtrl.solved, "134508 ${prefS}s control solve failed")
			val uCtrl = resCtrl.strapWarmStart?.get("HIP->L_TH")
			assertNotNull(uCtrl, "134508 ${prefS}s control missing HIP->L_TH")
			for (d in 0 until 6) {
				assertEquals(
					uCtrl!![d],
					uPrior!![d],
					1e-3,
					"134508 ${prefS}s HIP->L_TH[$d] diverged from 1x-corrected control",
				)
			}
		}

		// End-to-end live manager across all 6 combinations: {mount, proportions, setup} x {35 s, 48 s}
		val combos = ArrayList<Pair<String, Double>>(6)
		for (prefS in doubleArrayOf(35.0, 48.0)) {
			for (mode in arrayOf("mount", "proportions", "setup")) {
				combos.add(mode to prefS)
			}
		}
		runParallelIndexed(combos.size) { idx ->
			val (mode, prefS) = combos[idx]
			var idxCut = slFull.t.size
			for (i in slFull.t.indices) {
				if (slFull.t[i] > t0Full + prefS) {
					idxCut = i
					break
				}
			}
			val (skel, head, imus) = buildRig(SLOTS_6T)
			try {
				val mgr = skel.ikHeadingManager
				val hipTr = imus[UnifiedCalibrationSolver.SLOT_HIP]!!

				// Step 1: Full 134508 Auto-Mount confirms HIP = Rz180
				mgr.handleMountingAction("start")
				val baseNs = System.nanoTime() + 2_000_000_000L
				for (i in slFull.t.indices) {
					val nowNs = baseNs + ((slFull.t[i] - t0Full) * 1e9).toLong()
					feedSliceFrame6T(slFull, i, head, imus, nowNs)
					mgr.mounting.tickFromSkeleton(skel, nowNs)
				}
				mgr.handleMountingAction("stop", applySwaps = false)
				mgr.awaitCalibration()
				assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "$mode/${prefS}s: initial full mount failed to seed HIP Rz180")
				assertTrue(hipTr.accelPolarityTrusted)
				assertEquals(IkDefaults.O24_RZ_180, mgr.trackerAccelPolarityMonitor.getResolvedOp(0))
				assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mgr.trackerAccelPolarityMonitor.getStage(0))

				// Step 2: Short inconclusive repeat on exact same rig + Tracker objects
				when (mode) {
					"mount" -> mgr.handleMountingAction("start")
					"proportions" -> mgr.handleProportionsAction("start")
					else -> mgr.handleFirstTimeSetupAction("start")
				}
				val repBaseNs = baseNs + 200_000_000_000L
				for (i in 0 until idxCut) {
					val nowNs = repBaseNs + ((slFull.t[i] - t0Full) * 1e9).toLong()
					feedSliceFrame6T(slFull, i, head, imus, nowNs)
					when (mode) {
						"mount" -> mgr.mounting.tickFromSkeleton(skel, nowNs)
						"proportions" -> mgr.proportions.captureTickFromSkeleton(skel, nowNs)
						else -> mgr.firstTimeSetup.captureTickFromSkeleton(skel, nowNs)
					}
				}
				when (mode) {
					"mount" -> {
						mgr.handleMountingAction("stop", applySwaps = false)
						mgr.awaitCalibration()
						assertNotNull(mgr.mounting.lastResult, "$mode/${prefS}s: mount result null")
						assertTrue(mgr.mounting.lastResult!!.appliedCount > 0, "$mode/${prefS}s: mount appliedCount == 0")
					}

					"proportions" -> {
						mgr.handleProportionsAction("stop")
						mgr.awaitCalibration()
						val prop = mgr.proportions.lastProposal
						assertNotNull(prop, "$mode/${prefS}s: proposal null")
						assertTrue(prop!!.ok, "$mode/${prefS}s: proposal not ok: ${prop.message}")
						assertEquals(0, prop.accelPolarityQuarantinedMask, "$mode/${prefS}s: quarantined mask != 0")
						mgr.handleProportionsAction("apply", applyMounting = false, applySwaps = false)
					}

					else -> {
						mgr.handleFirstTimeSetupAction("stop")
						val snapStop = mgr.awaitCalibration()
						assertNotNull(snapStop.firstTimeSetup.summary, "$mode/${prefS}s: setup summary null")
						assertTrue(snapStop.firstTimeSetup.summary!!.ok, "$mode/${prefS}s: setup summary not ok")
						mgr.handleFirstTimeSetupAction("apply", applyMounting = false, applySwaps = false)
					}
				}

				assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "$mode/${prefS}s: lost HIP Rz180 op")
				assertTrue(hipTr.accelPolarityTrusted, "$mode/${prefS}s: lost HIP trusted")
				assertEquals(IkDefaults.O24_RZ_180, mgr.trackerAccelPolarityMonitor.getResolvedOp(0), "$mode/${prefS}s: lost monitor op")
				assertEquals(
					TrackerAccelPolarityMonitor.STAGE_CONFIRMED,
					mgr.trackerAccelPolarityMonitor.getStage(0),
					"$mode/${prefS}s: lost STAGE_CONFIRMED",
				)
				assertTrue(mgr.trackerAccelPolarityMonitor.isSlotTrusted(0), "$mode/${prefS}s: monitor not trusted")

				// Step 3: Post-repeat live preUpdatePose ticks keep Rz180 100% intact
				val postBaseNs = repBaseNs + (prefS * 1e9).toLong() + 50_000_000L
				for (i in idxCut until slFull.t.size step 2) {
					val nowNs = postBaseNs + ((slFull.t[i] - (t0Full + prefS)) * 1e9).toLong()
					feedSliceFrame6T(slFull, i, head, imus, nowNs)
					mgr.preUpdatePose(nowNs)
					assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp, "$mode/${prefS}s: post-repeat tick lost HIP op")
					assertEquals(IkDefaults.O24_RZ_180, mgr.trackerAccelPolarityMonitor.getResolvedOp(0), "$mode/${prefS}s: post-repeat monitor lost op")
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	// =========================================================================
	// 9. WP1: Positive Identity Recovery & Prior Reflection Quarantine Survival
	// =========================================================================

	@Test
	fun testPositiveIdentityRecoveryRetiresPriorOpAndPriorReflectionQuarantine() {
		// Invariant: Energetic clean 3D identity capture retires prior Rz180 and prior confirmed
		// reflection quarantine back to (op=0, trusted=true, confirmedQuar=false, STAGE_MONITORING);
		// weak/inconclusive capture preserves prior confirmed reflection quarantine in batch & live.
		// Tier 1 (parallel-safe, 1 core / < 256 MB heap).
		val cleanStream = generateSyntheticStream(
			seed = 901L,
			activeSlots = SLOTS_9T,
			durSec = 26.0,
			fsHz = 50.0,
		)

		// Cases A (retire prior Rz180), B (retire prior confirmed reflection quarantine), D (healthy control)
		for (caseName in arrayOf("retire_rz180", "retire_confirmed_quar", "healthy_control")) {
			val (skel, head, imus) = buildRig(SLOTS_9T)
			try {
				val mgr = skel.ikHeadingManager
				val hipTr = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
				when (caseName) {
					"retire_rz180" -> {
						mgr.trackerAccelPolarityMonitor.seedCalibratedPolarity(0, hipTr, IkDefaults.O24_RZ_180, quarantined = false, evaluated = true)
						assertEquals(IkDefaults.O24_RZ_180, hipTr.accelPolarityOp)
					}

					"retire_confirmed_quar" -> {
						mgr.trackerAccelPolarityMonitor.seedCalibratedPolarity(0, hipTr, 0, quarantined = true, evaluated = true)
						assertTrue(hipTr.accelPolarityConfirmedQuarantine)
						assertFalse(hipTr.accelPolarityTrusted)
					}
				}

				mgr.handleMountingAction("start")
				val baseNs = System.nanoTime() + 2_000_000_000L
				for (i in 0 until cleanStream.n) {
					val nowNs = baseNs + (cleanStream.tSec[i] * 1e9).toLong()
					feedSyntheticFrame(cleanStream, i, head, imus, nowNs)
					mgr.mounting.tickFromSkeleton(skel, nowNs)
				}
				mgr.handleMountingAction("stop", applySwaps = false)
				mgr.awaitCalibration()
				assertNotNull(mgr.mounting.lastResult, "$caseName: mount result null")
				assertTrue(mgr.mounting.lastResult!!.appliedCount > 0, "$caseName: mount did not apply")
				assertEquals(IkDefaults.O24_IDENTITY, hipTr.accelPolarityOp, "$caseName: HIP op must retire to 0")
				assertTrue(hipTr.accelPolarityTrusted, "$caseName: HIP must be trusted")
				assertFalse(hipTr.accelPolarityConfirmedQuarantine, "$caseName: HIP confirmedQuarantine must clear")
				assertEquals(IkDefaults.O24_IDENTITY, mgr.trackerAccelPolarityMonitor.getResolvedOp(0))
				assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgr.trackerAccelPolarityMonitor.getStage(0))
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Case C: Prior confirmed reflection quarantine + weak/inconclusive HIP capture stays quarantined
		val weakBase = generateSyntheticStream(
			seed = 902L,
			activeSlots = SLOTS_9T,
			durSec = 18.0,
			fsHz = 50.0,
		)
		val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val weakAPcb = weakBase.aPcbBug.copyOf()
		val weakAWorld = weakBase.aRawWorld.copyOf()
		for (i in 0 until weakBase.n) {
			val off = (i * kSlots + UnifiedCalibrationSolver.SLOT_HIP) * 3
			weakAPcb[off + 0] *= 0.05f
			weakAPcb[off + 1] *= 0.05f
			weakAPcb[off + 2] *= 0.05f
			weakAWorld[off + 0] *= 0.05f
			weakAWorld[off + 1] *= 0.05f
			weakAWorld[off + 2] *= 0.05f
		}
		val priorQuar = BooleanArray(kSlots).apply { this[UnifiedCalibrationSolver.SLOT_HIP] = true }
		val cinQuar = UnifiedCalibrationSolver.CaptureInput(
			nFrames = weakBase.n,
			kSlots = kSlots,
			tSec = weakBase.tSec,
			hmdPos = weakBase.hmdPos,
			hmdRot = weakBase.hmdRot,
			connMask = weakBase.input.connMask,
			freshMask = weakBase.input.freshMask,
			qRaw = weakBase.qRaw.captured(),
			aRaw = weakAWorld.captured(),
			isImu = weakBase.input.isImu,
			hasAcceleration = weakBase.input.hasAcceleration,
			priorPolarityQuarantined = priorQuar,
		)
		val resQuar = UnifiedCalibrationSolver.solve(
			cinQuar,
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = DEFAULT_INIT_BONES_13,
				enableRoleVerification = false,
				polarityMode = "auto",
			),
		)
		assertTrue(resQuar.solved, "Weak quarantined batch solve failed: ${resQuar.message}")
		assertTrue((resQuar.accelPolarityQuarantinedMask and 1) != 0, "Weak capture must preserve HIP quarantine in batch")
		assertEquals(0, resQuar.accelPolarityEvaluatedMask and 1, "Weak capture HIP must stay unevaluated")
		assertTrue((resQuar.accelPolarityFaultMask and 1) != 0, "Weak capture HIP fault mask must stay set")
		val wsQuar = resQuar.strapWarmStart
		assertNotNull(wsQuar)
		for (forbidden in arrayOf("HIP->WAIST", "HIP->L_TH", "HIP->R_TH", "HIP->CHEST")) {
			assertFalse(wsQuar!!.containsKey(forbidden), "Quarantined HIP edge $forbidden must be excluded from strapWarmStart")
		}
		assertTrue(wsQuar!!.containsKey("L_TH->L_SH"), "Healthy L_TH->L_SH must remain in strapWarmStart")
		assertTrue(wsQuar.containsKey("R_TH->R_SH"), "Healthy R_TH->R_SH must remain in strapWarmStart")

		// Live Auto-Mount on weak capture preserves physical HIP confirmed reflection quarantine
		val weakStream = SyntheticStream(
			n = weakBase.n,
			tSec = weakBase.tSec,
			hmdPos = weakBase.hmdPos,
			hmdRot = weakBase.hmdRot,
			qRaw = weakBase.qRaw,
			aPcbBug = weakAPcb,
			aRawWorld = weakAWorld,
			activeSlots = weakBase.activeSlots,
			input = cinQuar,
		)
		val (skelQ, headQ, imusQ) = buildRig(SLOTS_9T)
		try {
			val mgrQ = skelQ.ikHeadingManager
			val hipQ = imusQ[UnifiedCalibrationSolver.SLOT_HIP]!!
			mgrQ.trackerAccelPolarityMonitor.seedCalibratedPolarity(0, hipQ, 0, quarantined = true, evaluated = true)
			mgrQ.handleMountingAction("start")
			val baseNs = System.nanoTime() + 2_000_000_000L
			for (i in 0 until weakStream.n) {
				val nowNs = baseNs + (weakStream.tSec[i] * 1e9).toLong()
				feedSyntheticFrame(weakStream, i, headQ, imusQ, nowNs)
				mgrQ.mounting.tickFromSkeleton(skelQ, nowNs)
			}
			mgrQ.handleMountingAction("stop", applySwaps = false)
			mgrQ.awaitCalibration()
			assertNotNull(mgrQ.mounting.lastResult, "Weak recapture must produce a mounting result")
			assertTrue(mgrQ.mounting.lastResult!!.appliedCount > 0, "Weak recapture mounting solve must apply offsets")
			assertTrue(mgrQ.mounting.lastResult!!.totalCount > 0, "Weak recapture mounting solve must have active targets")
			assertEquals(IkDefaults.O24_IDENTITY, hipQ.accelPolarityOp)
			assertFalse(hipQ.accelPolarityTrusted, "Weak recapture must preserve HIP untrusted")
			assertTrue(hipQ.accelPolarityConfirmedQuarantine, "Weak recapture must preserve HIP confirmedQuarantine")
			assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mgrQ.trackerAccelPolarityMonitor.getStage(0))
			assertFalse(mgrQ.trackerAccelPolarityMonitor.isSlotTrusted(0))
		} finally {
			skelQ.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 10. WP1: Confirmed Reflection Quarantine Survives Manual Reassignment
	// =========================================================================

	@Test
	fun testConfirmedReflectionQuarantineSurvivesManualRoleReassignmentWhileTransientResets() {
		// Invariant: Confirmed reflection quarantine (accelPolarityConfirmedQuarantine == true)
		// and confirmed non-R_z op=12 follow physical trackers across manual HIP <-> CHEST role
		// swaps and onFullReset(), while transient untrusted Stage-1 candidates reset cleanly.
		// Tier 1 (parallel-safe, 1 core / < 64 MB heap).
		val (skel, head, imus) = buildRig(SLOTS_9T)
		try {
			val mon = TrackerAccelPolarityMonitor()
			val bus = FrontEndSignalBus()
			val hip = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
			val chest = imus[UnifiedCalibrationSolver.SLOT_CHEST]!!
			val lth = imus[UnifiedCalibrationSolver.SLOT_L_TH]!!
			val rth = imus[UnifiedCalibrationSolver.SLOT_R_TH]!!

			mon.seedCalibratedPolarity(0, hip, 0, quarantined = true, evaluated = true)
			mon.seedCalibratedPolarity(2, chest, 12, quarantined = false, evaluated = true)
			assertTrue(hip.accelPolarityConfirmedQuarantine)
			assertFalse(hip.accelPolarityTrusted)
			assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mon.getStage(0))
			assertEquals(12, chest.accelPolarityOp)
			assertFalse(chest.accelPolarityConfirmedQuarantine)

			mon.onFullReset()
			assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mon.getStage(0))
			assertFalse(mon.isSlotTrusted(0))
			assertEquals(12, mon.getResolvedOp(2))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(2))

			// Transient unconfirmed Stage-1 candidate on L_TH (op=0, trusted=false, confirmedQuar=false)
			lth.accelPolarityOp = 0
			lth.accelPolarityTrusted = false
			lth.accelPolarityConfirmedQuarantine = false

			// Manual role reassignment: HIP <-> CHEST and L_TH <-> R_TH
			hip.trackerPosition = TrackerPosition.CHEST
			chest.trackerPosition = TrackerPosition.HIP
			lth.trackerPosition = TrackerPosition.RIGHT_UPPER_LEG
			rth.trackerPosition = TrackerPosition.LEFT_UPPER_LEG
			val allTr = ArrayList<Tracker>(10).apply {
				add(head)
				for (t in imus) if (t != null) add(t)
			}
			skel.setTrackersFromList(allTr)

			bus.updateFromSkeleton(skel, 1_000_000_000L)
			val chg = mon.updateFromSkeleton(skel, 1_000_000_000L, bus)
			assertTrue((chg and (1 shl 0)) != 0, "HIP slot change bit must be set")
			assertTrue((chg and (1 shl 2)) != 0, "CHEST slot change bit must be set")

			// Former HIP (now CHEST slot 2) preserves confirmed reflection quarantine
			assertEquals(0, hip.accelPolarityOp)
			assertFalse(hip.accelPolarityTrusted)
			assertTrue(hip.accelPolarityConfirmedQuarantine)
			assertEquals(0, mon.getResolvedOp(2))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mon.getStage(2))
			assertFalse(mon.isSlotTrusted(2))

			// Former CHEST (now HIP slot 0) preserves confirmed op=12
			assertEquals(12, chest.accelPolarityOp)
			assertTrue(chest.accelPolarityTrusted)
			assertFalse(chest.accelPolarityConfirmedQuarantine)
			assertEquals(12, mon.getResolvedOp(0))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(0))
			assertTrue(mon.isSlotTrusted(0))

			// Former transient untrusted L_TH (now R_TH slot 4) resets cleanly to STAGE_MONITORING
			assertEquals(0, lth.accelPolarityOp)
			assertTrue(lth.accelPolarityTrusted)
			assertFalse(lth.accelPolarityConfirmedQuarantine)
			assertEquals(0, mon.getResolvedOp(4))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(4))
			assertTrue(mon.isSlotTrusted(4))
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 11. WP1: Same-Object resetAccelPolarity() hwGen & Stale Handoff Guard
	// =========================================================================

	@Test
	fun testSameObjectResetAccelPolarityInvalidatesBoundMonitorAndStaleCalibHandoff() {
		// Invariant: Calling Tracker.resetAccelPolarity() on a bound same-object tracker increments
		// accelPolarityHwGen, clears accelPolarityConfirmedQuarantine, invalidates bound monitor
		// slots with change-mask bits set, and rejects stale pre-reset calibration handoff.
		// Tier 1 (parallel-safe, 1 core / < 256 MB heap).
		val (skel, _, imus) = buildRig(SLOTS_9T)
		try {
			val mon = TrackerAccelPolarityMonitor()
			val bus = FrontEndSignalBus()
			val hip = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
			val chest = imus[UnifiedCalibrationSolver.SLOT_CHEST]!!

			mon.seedCalibratedPolarity(2, chest, 12, quarantined = false, evaluated = true)
			mon.seedCalibratedPolarity(0, hip, 0, quarantined = true, evaluated = true)
			val g0Ch = chest.accelPolarityHwGen
			val g0Hip = hip.accelPolarityHwGen

			// Same-object hardware reset (simulates TrackersUDPServer IMU type change)
			chest.resetAccelPolarity()
			hip.resetAccelPolarity()
			assertEquals(g0Ch + 1L, chest.accelPolarityHwGen)
			assertEquals(g0Hip + 1L, hip.accelPolarityHwGen)
			assertFalse(hip.accelPolarityConfirmedQuarantine)

			bus.updateFromSkeleton(skel, 1_000_000_000L)
			val chg = mon.updateFromSkeleton(skel, 1_000_000_000L, bus)
			assertTrue((chg and (1 shl 2)) != 0, "CHEST hwGen change bit must be set")
			assertTrue((chg and (1 shl 0)) != 0, "HIP hwGen change bit must be set")
			for ((slotI, tr) in arrayOf(2 to chest, 0 to hip)) {
				assertEquals(0, tr.accelPolarityOp)
				assertTrue(tr.accelPolarityTrusted)
				assertFalse(tr.accelPolarityConfirmedQuarantine)
				assertEquals(0, mon.getResolvedOp(slotI))
				assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(slotI))
				assertTrue(mon.isSlotTrusted(slotI))
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}

		// Stale handoff rejection on Proportions and First-Time Setup
		val rzStream = generateSyntheticStream(
			seed = 913L,
			activeSlots = SLOTS_9T,
			durSec = 24.0,
			fsHz = 50.0,
			properFixMathIdxBySlot = mapOf(UnifiedCalibrationSolver.SLOT_HIP to IkMath.O24_IDX_RZ180),
		)
		for (mode in arrayOf("proportions", "setup")) {
			val (skelS, headS, imusS) = buildRig(SLOTS_9T)
			try {
				val mgrS = skelS.ikHeadingManager
				val hipS = imusS[UnifiedCalibrationSolver.SLOT_HIP]!!
				if (mode == "proportions") {
					mgrS.handleProportionsAction("start")
				} else {
					mgrS.handleFirstTimeSetupAction("start")
				}
				val baseNs = System.nanoTime() + 2_000_000_000L
				for (i in 0 until rzStream.n) {
					val nowNs = baseNs + (rzStream.tSec[i] * 1e9).toLong()
					feedSyntheticFrame(rzStream, i, headS, imusS, nowNs)
					if (mode == "proportions") {
						mgrS.proportions.captureTickFromSkeleton(skelS, nowNs)
					} else {
						mgrS.firstTimeSetup.captureTickFromSkeleton(skelS, nowNs)
					}
				}
				if (mode == "proportions") {
					mgrS.handleProportionsAction("stop")
					mgrS.awaitCalibration()
					assertTrue(mgrS.proportions.lastProposal?.ok == true, "proportions solve must succeed")
				} else {
					mgrS.handleFirstTimeSetupAction("stop")
					val snapStop = mgrS.awaitCalibration()
					assertTrue(snapStop.firstTimeSetup.summary?.ok == true, "setup solve must succeed")
				}

				// Hardware reset occurs between solve and apply
				hipS.resetAccelPolarity()
				if (mode == "proportions") {
					mgrS.handleProportionsAction("apply", applyMounting = true, applySwaps = false)
					assertEquals(
						PhysicsProportionsCalibrator.CaptureState.ERROR,
						mgrS.proportions.captureState,
						"proportions stale apply after hwGen reset must transition to ERROR",
					)
				} else {
					mgrS.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = false)
					assertEquals(
						FirstTimeSetupCalibrator.SetupState.ERROR,
						mgrS.firstTimeSetup.captureState,
						"setup stale apply after hwGen reset must transition to ERROR",
					)
				}

				assertEquals(0, hipS.accelPolarityOp, "$mode: stale Rz180 leaked after hwGen reset")
				assertTrue(hipS.accelPolarityTrusted)
				assertEquals(0, mgrS.trackerAccelPolarityMonitor.getResolvedOp(0))
				assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgrS.trackerAccelPolarityMonitor.getStage(0))
			} finally {
				skelS.ikHeadingManager.shutdown()
			}
		}

		// Mid-capture resetAccelPolarity(): Mode.MOUNTING stale-handoff rejection and IkCaptureBuffer priorHwGen invalidation
		val (skelM, headM, imusM) = buildRig(SLOTS_9T)
		try {
			val mgrM = skelM.ikHeadingManager
			val hipM = imusM[UnifiedCalibrationSolver.SLOT_HIP]!!
			mgrM.trackerAccelPolarityMonitor.seedCalibratedPolarity(0, hipM, IkDefaults.O24_RZ_180, quarantined = false, evaluated = true)
			val capBuf = IkCaptureBuffer()
			val capSlots = arrayOfNulls<Tracker>(11)
			ContinuousMountingCalibrator.fillSkeletonTrackers11(skelM, capSlots)

			mgrM.handleMountingAction("start")
			val baseNs = System.nanoTime() + 2_000_000_000L
			val midIdx = rzStream.n / 2
			for (i in 0 until midIdx) {
				val nowNs = baseNs + (rzStream.tSec[i] * 1e9).toLong()
				feedSyntheticFrame(rzStream, i, headM, imusM, nowNs)
				mgrM.mounting.tickFromSkeleton(skelM, nowNs)
				capBuf.read(skelM, capSlots, nowNs)
			}
			assertEquals(
				IkMath.O24_IDX_RZ180,
				capBuf.priorPolarityO24Idx[0],
				"IkCaptureBuffer must capture initial Rz180 polarity prior before resetAccelPolarity()",
			)
			assertFalse(capBuf.priorPolarityQuarantined[0])

			// Hardware reset occurs mid-capture
			hipM.resetAccelPolarity()
			for (i in midIdx until rzStream.n) {
				val nowNs = baseNs + (rzStream.tSec[i] * 1e9).toLong()
				feedSyntheticFrame(rzStream, i, headM, imusM, nowNs)
				mgrM.mounting.tickFromSkeleton(skelM, nowNs)
				if (i == midIdx) capBuf.read(skelM, capSlots, nowNs)
			}
			assertEquals(
				0,
				capBuf.priorPolarityO24Idx[0],
				"IkCaptureBuffer priorHwGen mismatch must invalidate priorPolarityO24Idx to 0",
			)
			assertFalse(capBuf.priorPolarityQuarantined[0])

			mgrM.handleMountingAction("stop", applySwaps = false)
			mgrM.awaitCalibration()
			assertNotNull(mgrM.mounting.lastResult, "Mode.MOUNTING mid-capture reset must emit rejected result")
			assertEquals(0, mgrM.mounting.lastResult!!.appliedCount, "Mode.MOUNTING must reject stale handoff after mid-capture hwGen reset")
			assertTrue(
				mgrM.mounting.lastResult!!.summary.contains("changed", ignoreCase = true),
				"Mode.MOUNTING stale handoff rejection must explain assignment/calibration change",
			)
			assertEquals(0, hipM.accelPolarityOp)
			assertTrue(hipM.accelPolarityTrusted)
			val postNs = baseNs + (rzStream.tSec[rzStream.n - 1] * 1e9).toLong() + 50_000_000L
			feedSyntheticFrame(rzStream, rzStream.n - 1, headM, imusM, postNs)
			mgrM.preUpdatePose(postNs)
			assertEquals(0, mgrM.trackerAccelPolarityMonitor.getResolvedOp(0))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgrM.trackerAccelPolarityMonitor.getStage(0))
		} finally {
			skelM.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 12. WP1: Master sharkEnabled == false Bypass Isolation
	// =========================================================================

	@Test
	fun testMasterSharkBypassBlocksLivePolaritySeedingAndKeepsVanillaAcceleration() {
		// Invariant: Disabling Master SHARK bypass clears live and momentarily TIMED_OUT tracker
		// polarity, blocks live seeding across Auto-Mount / Proportions / First-Time Setup, and
		// keeps Tracker.getAcceleration() identical to vanilla Tracker.getRawAcceleration().
		// Tier 1 (parallel-safe, 1 core / < 256 MB heap, zero global static flags).
		val rzStream = generateSyntheticStream(
			seed = 921L,
			activeSlots = SLOTS_9T,
			durSec = 24.0,
			fsHz = 50.0,
			properFixMathIdxBySlot = mapOf(UnifiedCalibrationSolver.SLOT_HIP to IkMath.O24_IDX_RZ180),
		)
		val (skel, head, imus) = buildRig(SLOTS_9T)
		try {
			val mgr = skel.ikHeadingManager
			val hip = imus[UnifiedCalibrationSolver.SLOT_HIP]!!
			val lsh = imus[UnifiedCalibrationSolver.SLOT_L_SH]!!

			mgr.trackerAccelPolarityMonitor.seedCalibratedPolarity(0, hip, IkDefaults.O24_RZ_180, quarantined = false, evaluated = true)
			lsh.accelPolarityOp = 4
			lsh.accelPolarityConfirmedQuarantine = true
			lsh.status = TrackerStatus.TIMED_OUT

			// Confirm active Rz180 mutates getAcceleration() when enabled
			feedSyntheticFrame(rzStream, 200, head, imus, 1_000_000_000L)
			hip.setAcceleration(Vector3(1.5f, 0.2f, -0.8f))
			val aPolBefore = hip.getAcceleration()
			val aRawBefore = hip.getRawAcceleration()
			val diffBefore = abs(aPolBefore.x - aRawBefore.x) + abs(aPolBefore.y - aRawBefore.y) + abs(aPolBefore.z - aRawBefore.z)
			assertTrue(diffBefore > 1e-3f, "Active Rz180 must transform getAcceleration() when enabled")

			// Disable Master SHARK bypass (via applyConfigToModules to avoid touching temp disk)
			mgr.applyConfigToModules(
				IkHeadingConfig(
					sharkEnabled = false,
					autoHeadingEnabled = false,
					onlineMountingEnabled = false,
					rigidSpineIkEnabled = false,
					seatedDriftEnabled = false,
					backgroundReferenceEstimatorEnabled = false,
				),
			)
			assertEquals(0, hip.accelPolarityOp)
			assertTrue(hip.accelPolarityTrusted)
			assertFalse(hip.accelPolarityConfirmedQuarantine)
			assertEquals(0, lsh.accelPolarityOp, "TIMED_OUT tracker must also clear polarity on bypass OFF")
			assertFalse(lsh.accelPolarityConfirmedQuarantine)
			assertEquals(0, mgr.trackerAccelPolarityMonitor.getResolvedOp(0))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgr.trackerAccelPolarityMonitor.getStage(0))
			val aPolOff = hip.getAcceleration()
			val aRawOff = hip.getRawAcceleration()
			assertEquals(aRawOff.x, aPolOff.x, 1e-6f)
			assertEquals(aRawOff.y, aPolOff.y, 1e-6f)
			assertEquals(aRawOff.z, aPolOff.z, 1e-6f)

			// Restore L_SH OK and run all 3 calibrators while sharkEnabled == false
			lsh.status = TrackerStatus.OK
			for (mode in arrayOf("mount", "proportions", "setup")) {
				when (mode) {
					"mount" -> mgr.handleMountingAction("start")
					"proportions" -> mgr.handleProportionsAction("start")
					else -> mgr.handleFirstTimeSetupAction("start")
				}
				val baseNs = System.nanoTime() + 2_000_000_000L
				for (i in 0 until rzStream.n) {
					val nowNs = baseNs + (rzStream.tSec[i] * 1e9).toLong()
					feedSyntheticFrame(rzStream, i, head, imus, nowNs)
					when (mode) {
						"mount" -> mgr.mounting.tickFromSkeleton(skel, nowNs)
						"proportions" -> mgr.proportions.captureTickFromSkeleton(skel, nowNs)
						else -> mgr.firstTimeSetup.captureTickFromSkeleton(skel, nowNs)
					}
				}
				when (mode) {
					"mount" -> {
						mgr.handleMountingAction("stop", applySwaps = false)
						mgr.awaitCalibration()
						assertNotNull(mgr.mounting.lastResult, "mount solve must produce a result while sharkEnabled == false")
						assertTrue(mgr.mounting.lastResult!!.appliedCount > 0, "mount solve must apply offsets while sharkEnabled == false")
					}

					"proportions" -> {
						mgr.handleProportionsAction("stop")
						mgr.awaitCalibration()
						assertTrue(mgr.proportions.lastProposal?.ok == true, "proportions solve must succeed while sharkEnabled == false")
						mgr.handleProportionsAction("apply", applyMounting = true, applySwaps = false)
					}

					else -> {
						mgr.handleFirstTimeSetupAction("stop")
						val snapSetup = mgr.awaitCalibration()
						assertTrue(snapSetup.firstTimeSetup.summary?.ok == true, "setup solve must succeed while sharkEnabled == false")
						mgr.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = false)
					}
				}

				assertEquals(0, hip.accelPolarityOp, "$mode: bypass leaked accelPolarityOp")
				assertTrue(hip.accelPolarityTrusted)
				assertFalse(hip.accelPolarityConfirmedQuarantine)
				assertEquals(0, mgr.trackerAccelPolarityMonitor.getResolvedOp(0))
				assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgr.trackerAccelPolarityMonitor.getStage(0))
				hip.setAcceleration(Vector3(1.5f, 0.2f, -0.8f))
				val aPolAfter = hip.getAcceleration()
				val aRawAfter = hip.getRawAcceleration()
				assertEquals(aRawAfter.x, aPolAfter.x, 1e-6f, "$mode: bypass mutated vanilla accel.x")
				assertEquals(aRawAfter.y, aPolAfter.y, 1e-6f, "$mode: bypass mutated vanilla accel.y")
				assertEquals(aRawAfter.z, aPolAfter.z, 1e-6f, "$mode: bypass mutated vanilla accel.z")
			}

			// Step live preUpdatePose ticks while sharkEnabled == false to verify runtime polarity monitor stays bypassed
			val runtimeBaseNs = System.nanoTime() + 4_000_000_000L
			for (i in 0 until rzStream.n) {
				val nowNs = runtimeBaseNs + (rzStream.tSec[i] * 1e9).toLong()
				feedSyntheticFrame(rzStream, i, head, imus, nowNs)
				mgr.preUpdatePose(nowNs)
			}
			assertEquals(0, hip.accelPolarityOp, "Runtime preUpdatePose while sharkEnabled == false must keep accelPolarityOp == 0")
			assertTrue(hip.accelPolarityTrusted)
			assertFalse(hip.accelPolarityConfirmedQuarantine)
			assertEquals(0, mgr.trackerAccelPolarityMonitor.getResolvedOp(0))
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mgr.trackerAccelPolarityMonitor.getStage(0))
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}
}

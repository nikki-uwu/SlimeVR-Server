package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Option A Calibration Hardening & Physics Regression Suite (1-to-1 Kotlin port of
 * `shark_py/tests/test_option_a_calib_fixes.py` + `kSta` bounds guard):
 *
 * Exact invariants verified:
 * 1. C1 (`freshMask` stale masking): A 10 s frozen/stale IMU (`conn=1`, `fresh=0`) with bogus DC
 *    acceleration is masked out of `PreprocessedStream.imuOk` across its interior and never
 *    contaminates `aFilt` on valid frames.
 * 2. C3 (`prepCtrlPos` freeze onset + unfreeze snap padding): Bit-identical controller freeze
 *    retroactively clears the 3-frame onset prefix (`validU[81..119] == false`) and transition
 *    padding masks freeze entry and unfreeze snap exit in `coresetValidU[77..124]`, leaving clean
 *    distant regions valid.
 * 3. C4 (`pauseTracking`, stale HMD `> 100 ms`, zero-norm HMD quat, compacted `minSampleIntervalNs`
 *    preservation, and `IkHeadingManager.preUpdatePose` routing) parity across
 *    `PhysicsProportionsCalibrator`, `FirstTimeSetupCalibrator`, and `ContinuousMountingCalibrator`.
 * 4. C5 (`ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome`): Sets `autocalVerifiedMask`
 *    for confident `CONVERGED_SOLVE` edges, blocks unconfident endpoints (`R_SH`), preserves cold
 *    warm-start loads under `preserveColdWarmStart = true`, and protects existing trusted `EB_GREEN`
 *    straps from overwrite by `COLD_UNOBSERVED` vectors.
 * 5. 8T (`!hasWaist`) with active upper arms & controllers: Solves Stage-1C + Stage-3B + Stage-4
 *    cleanly with finite arm bone lengths within `< 4.5 cm` of ground truth and `w6t in [0.40, 0.92]`.
 * 6. `kSta` bounds enforcement: `StateLayout.idxArmKsta` box bounds are strictly
 *    `[ARM_KSTA_LB, ARM_KSTA_UB] = [0.91, 1.04]` and are never clobbered by the drift-bounds loop.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state, zero background worker threads).
 * Headroom budget: 1 core, < 100 MB RAM.
 */
class OptionACalibFixesTest {

	companion object {
		private val lastDataTickNsField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private val TRUE_BONES_SUBJECT0 = doubleArrayOf(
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

		private fun setLastDataTickNs(tr: Tracker, tickNs: Long) {
			lastDataTickNsField.setLong(tr, tickNs)
		}

		private fun randomHaarMat3(rng: Random): DoubleArray {
			val qx = rng.nextGaussian()
			val qy = rng.nextGaussian()
			val qz = rng.nextGaussian()
			val qw = rng.nextGaussian()
			val out = DoubleArray(9)
			IkMath.quatToMat3(qx, qy, qz, qw, out, 0)
			return out
		}

		private fun smoothWindow(t: Double, t0: Double, t1: Double, ramp: Double = 0.6): Double {
			if (t <= t0 || t >= t1) return 0.0
			val u0 = ((t - t0) / ramp).coerceIn(0.0, 1.0)
			val u1 = ((t1 - t) / ramp).coerceIn(0.0, 1.0)
			return (u0 * u0 * (3.0 - 2.0 * u0)) * (u1 * u1 * (3.0 - 2.0 * u1))
		}
	}

	private fun makeImu(id: Int, name: String, pos: TrackerPosition): Tracker {
		val t = Tracker(
			null,
			id,
			name,
			name,
			pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			allowFiltering = false,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		)
		t.status = TrackerStatus.OK
		t.setRotation(Quaternion.IDENTITY)
		t.setAcceleration(Vector3.NULL)
		return t
	}

	private fun makeHmd(): Tracker {
		val t = Tracker(
			null,
			1,
			"test:head",
			"test:head",
			TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowFiltering = false,
			allowReset = false,
			allowMounting = false,
			isHmd = true,
			trackRotDirection = false,
		)
		t.status = TrackerStatus.OK
		t.position = Vector3(0f, 1.60f, 0f)
		t.setRotation(Quaternion.IDENTITY)
		return t
	}

	private fun build9TRig(): Triple<HumanPoseManager, Tracker, List<Tracker>> {
		val head = makeHmd()
		val imus = listOf(
			makeImu(2, "hip", TrackerPosition.HIP),
			makeImu(3, "waist", TrackerPosition.WAIST),
			makeImu(4, "chest", TrackerPosition.CHEST),
			makeImu(5, "lth", TrackerPosition.LEFT_UPPER_LEG),
			makeImu(6, "rth", TrackerPosition.RIGHT_UPPER_LEG),
			makeImu(7, "lsh", TrackerPosition.LEFT_LOWER_LEG),
			makeImu(8, "rsh", TrackerPosition.RIGHT_LOWER_LEG),
			makeImu(9, "lua", TrackerPosition.LEFT_UPPER_ARM),
			makeImu(10, "rua", TrackerPosition.RIGHT_UPPER_ARM),
		)
		val all = listOf(head) + imus
		val offsets = mapOf(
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
		val hpm = HumanPoseManager(all, offsets)
		return Triple(hpm, head, imus)
	}

	private fun setHeadPose(
		head: Tracker,
		px: Float,
		py: Float,
		pz: Float,
		q: Quaternion,
		ageMs: Double,
		nowNs: Long,
	) {
		head.status = TrackerStatus.OK
		head.position = Vector3(px, py, pz)
		head.setRotation(q)
		setLastDataTickNs(head, nowNs - (ageMs * 1_000_000.0).toLong())
	}

	private fun setImuPose(imu: Tracker, q: Quaternion, nowNs: Long) {
		imu.status = TrackerStatus.OK
		imu.setRotation(q)
		imu.setAcceleration(Vector3.NULL)
		setLastDataTickNs(imu, nowNs)
	}

	@Test
	fun testC1FreshMaskRejects10sFrozenStaleTracker() {
		val n = 1200 // 30 s @ 40 Hz
		val k = 9
		val t = DoubleArray(n) { it * 0.025 }
		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val qRaw = FloatArray(n * k * 4)
		val aRaw = FloatArray(n * k * 3)

		for (i in 0 until n) {
			val ti = t[i]
			hmdPos[i * 3 + 1] = (1.60 + 0.05 * sin(2.0 * PI * 0.3 * ti)).toFloat()
			hmdRot[i * 4 + 3] = 1f // xyzw identity
			val ang = 0.25 * sin(2.0 * PI * 0.5 * ti)
			val qx = sin(0.5 * ang).toFloat()
			val qw = cos(0.5 * ang).toFloat()
			val ay = (1.5 * sin(2.0 * PI * 0.8 * ti)).toFloat()
			for (s in 0 until k) {
				val qo = (i * k + s) * 4
				qRaw[qo + 0] = qx
				qRaw[qo + 3] = qw
				val ao = (i * k + s) * 3
				aRaw[ao + 1] = ay
			}
			if (i in 400 until 800) {
				val ao5 = (i * k + 5) * 3
				aRaw[ao5 + 0] = 18.0f
				aRaw[ao5 + 1] = -14.0f
				aRaw[ao5 + 2] = 12.0f
			}
		}

		val allMask = (1 shl k) - 1
		val connMask = IntArray(n) { allMask }
		val freshMask = IntArray(n) { i ->
			if (i in 400 until 800) allMask and (1 shl 5).inv() else allMask
		}

		val cap = UnifiedCalibrationSolver.CaptureInput(
			nFrames = n,
			kSlots = k,
			tSec = t,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = freshMask,
			connPerSlot = null,
			freshPerSlot = null,
			qRaw = qRaw,
			aRaw = aRaw,
		)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_INIT_BONES_13.copyOf(),
		)
		val proc = UnifiedCalibrationSolver.preprocessCapture(cap, cfg)
		assertNotNull(proc, "preprocessCapture must succeed on 30 s capture")
		val ok5 = proc!!.imuOk[5]
		val ok6 = proc.imuOk[6]
		val a5 = proc.aFilt[5]
		assertNotNull(ok5)
		assertNotNull(ok6)
		assertNotNull(a5)

		var midCount = 0
		for (i in 0 until proc.n) {
			val ti = proc.tSec[i]
			if (ti in 10.5..19.5) {
				midCount++
				assertFalse(ok5!![i], "Stale frozen frame $i (t=$ti s) leaked into imuOk[5]!")
				assertTrue(ok6!![i], "Healthy slot 6 frame $i (t=$ti s) must stay valid")
			}
		}
		assertTrue(midCount > 100, "Expected > 100 interior frames, got $midCount")

		var maxAbsA5 = 0.0
		for (i in 0 until proc.n) {
			if (ok5!![i]) {
				for (c in 0 until 3) {
					val v = abs(a5!![i * 3 + c].toDouble())
					if (v > maxAbsA5) maxAbsA5 = v
				}
			}
		}
		assertTrue(maxAbsA5 < 6.0, "Bogus DC accel during stale window contaminated aFilt[5]: max=$maxAbsA5")
	}

	@Test
	fun testC3ControllerFreezeOnsetAndUnfreezeSnapPadding() {
		val n = 240 // 6.0 s @ 40 Hz
		val fs = 40.0
		val t = DoubleArray(n) { it / fs }
		val nearIdx = IntArray(n) { it }
		val gapOk = BooleanArray(n) { true }
		val yStepCorr = DoubleArray(n)
		val hh = BooleanArray(n) { true }
		val hmdPos = FloatArray(n * 3)
		val hp = FloatArray(n * 3)

		for (i in 0 until n) {
			hmdPos[i * 3 + 1] = 1.60f
			hp[i * 3 + 0] = (-0.35 + 0.15 * sin(2.0 * PI * 0.6 * t[i])).toFloat()
			hp[i * 3 + 1] = (1.25 + 0.10 * cos(2.0 * PI * 0.5 * t[i])).toFloat()
			hp[i * 3 + 2] = -0.35f
		}
		// Inject 1.0 s bit-identical freeze [80..120), followed by 0.65 m unfreeze snap at u=120
		val fx0 = hp[80 * 3 + 0]
		val fy0 = hp[80 * 3 + 1]
		val fz0 = hp[80 * 3 + 2]
		for (i in 80 until 120) {
			hp[i * 3 + 0] = fx0
			hp[i * 3 + 1] = fy0
			hp[i * 3 + 2] = fz0
		}
		for (i in 120 until n) {
			hp[i * 3 + 0] += 0.35f
			hp[i * 3 + 1] -= 0.25f
		}

		val work3 = DoubleArray(n * 3)
		val validU = BooleanArray(n)
		val filtValidU = BooleanArray(n)
		val coresetValidU = BooleanArray(n)

		val rc = UnifiedCalibrationSolver.prepCtrlPos(
			tRaw = t,
			tU = t,
			nearIdx = nearIdx,
			gapOk = gapOk,
			yStepCorr = yStepCorr,
			hh = hh,
			hp = hp,
			hmdPosRaw = hmdPos,
			hmdPosTrim = hmdPos,
			trim = 0,
			nTrim = n,
			fsWork = fs,
			work3A = work3,
			validU = validU,
			filtValidU = filtValidU,
			coresetValidU = coresetValidU,
		)
		assertTrue(rc, "prepCtrlPos must succeed")
		for (u in 81 until 120) {
			assertFalse(validU[u], "Freeze onset/interior u=$u leaked into validU!")
		}
		for (u in 77 until 125) {
			assertFalse(coresetValidU[u], "Unpadded freeze entry/exit u=$u leaked into coresetValidU!")
		}
		for (u in 10 until 70) {
			assertTrue(coresetValidU[u], "Clean pre-freeze u=$u must remain valid")
		}
		for (u in 135 until 230) {
			assertTrue(coresetValidU[u], "Clean post-unfreeze u=$u must remain valid")
		}
	}

	@Test
	fun testC4PauseAndStaleHmdGateProportionsAndFirstTimeSetup(@TempDir tempDir: Path) {
		val (hpm, head, imus) = build9TRig()
		val sk = hpm.skeleton
		val mgr = IkHeadingManager(
			skeleton = sk,
			configPath = tempDir.resolve("ik_c4_test.yml"),
			startBackgroundWorker = false,
		)
		try {
			val ns0 = 10_000_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, ns0)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, ns0)

			val pcal = PhysicsProportionsCalibrator()
			pcal.startCapture()
			val fts = FirstTimeSetupCalibrator()
			fts.start(sk)
			val mcal = ContinuousMountingCalibrator()
			mcal.start(ns0)

			// Advance mcal past SETTLING_SEC (1.0 s) into STANDING
			val nsSettle = ns0 + 1_100_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsSettle)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, nsSettle)
			mcal.tickFromSkeleton(sk, nsSettle)

			// 1) Normal live tick accepted across all 3 calibrators
			val nsLive = nsSettle + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsLive)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, nsLive)
			pcal.captureTickFromSkeleton(sk, nsLive)
			fts.captureTickFromSkeleton(sk, nsLive)
			mcal.tickFromSkeleton(sk, nsLive)
			assertEquals(1, pcal.capBuf.count)
			assertEquals(1, fts.capBuf?.count)
			assertEquals(1, mcal.standCount)
			assertTrue(pcal.hasLivePrev)
			assertTrue(pcal.captureHelper.hasLastSample)
			assertTrue(fts.captureHelper.hasLastSample)
			assertTrue(mcal.captureHelper.hasLastSample)

			// Simulate prior 100 Hz compaction (minSampleIntervalNs = 10 ms) before pause
			pcal.captureHelper.doubleSampleInterval()
			fts.captureHelper.doubleSampleInterval()
			mcal.captureHelper.doubleSampleInterval()
			assertEquals(10_000_000L, pcal.captureHelper.minSampleIntervalNs)
			assertEquals(10_000_000L, fts.captureHelper.minSampleIntervalNs)
			assertEquals(10_000_000L, mcal.captureHelper.minSampleIntervalNs)

			// 2) pauseTracking=true dropped cleanly, clears tick state, preserves compacted interval
			val ns1 = nsLive + 25_000_000L
			sk.setPauseTracking(true, "test")
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, ns1)
			pcal.captureTickFromSkeleton(sk, ns1)
			fts.captureTickFromSkeleton(sk, ns1)
			mcal.tickFromSkeleton(sk, ns1)
			assertEquals(1, pcal.capBuf.count)
			assertEquals(1, fts.capBuf?.count)
			assertEquals(1, mcal.standCount)
			assertFalse(pcal.hasLivePrev)
			assertFalse(pcal.captureHelper.hasLastSample)
			assertFalse(fts.hasLivePrev)
			assertFalse(fts.captureHelper.hasLastSample)
			assertFalse(mcal.captureHelper.hasLastSample)
			assertEquals(10_000_000L, pcal.captureHelper.minSampleIntervalNs)
			assertEquals(10_000_000L, fts.captureHelper.minSampleIntervalNs)
			assertEquals(10_000_000L, mcal.captureHelper.minSampleIntervalNs)

			// 3) Stale HMD (> 100 ms age) dropped cleanly across all 3 calibrators
			sk.setPauseTracking(false, "test")
			val ns2 = ns1 + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 150.0, ns2)
			pcal.captureTickFromSkeleton(sk, ns2)
			fts.captureTickFromSkeleton(sk, ns2)
			mcal.tickFromSkeleton(sk, ns2)
			assertEquals(1, pcal.capBuf.count)
			assertEquals(1, fts.capBuf?.count)
			assertEquals(1, mcal.standCount)

			// 4) Degenerate zero-norm HMD quaternion dropped cleanly across all 3 calibrators
			val ns2b = ns2 + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion(0f, 0f, 0f, 0f), 2.0, ns2b)
			pcal.captureTickFromSkeleton(sk, ns2b)
			fts.captureTickFromSkeleton(sk, ns2b)
			mcal.tickFromSkeleton(sk, ns2b)
			assertEquals(1, pcal.capBuf.count)
			assertEquals(1, fts.capBuf?.count)
			assertEquals(1, mcal.standCount)

			// 5) Fresh live HMD resumes capture cleanly
			val ns3 = ns2b + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 5.0, ns3)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, ns3)
			pcal.captureTickFromSkeleton(sk, ns3)
			fts.captureTickFromSkeleton(sk, ns3)
			mcal.tickFromSkeleton(sk, ns3)
			assertEquals(2, pcal.capBuf.count)
			assertEquals(2, fts.capBuf?.count)
			assertEquals(2, mcal.standCount)

			// 6) IkHeadingManager.preUpdatePose routes stale HMD & pause cleanly to all 3 calibrators
			val nsM0 = ns3 + 100_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsM0)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, nsM0)
			mgr.mounting.start(nsM0)
			mgr.proportions.startCapture()
			mgr.firstTimeSetup.start(sk)

			val nsM1 = nsM0 + 1_100_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsM1)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, nsM1)
			mgr.preUpdatePose(nsM1) // transitions mounting SETTLING -> STANDING

			val nsM2 = nsM1 + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsM2)
			for (imu in imus) setImuPose(imu, Quaternion.IDENTITY, nsM2)
			mgr.preUpdatePose(nsM2)
			val mCnt = mgr.mounting.standCount
			val pCnt = mgr.proportions.capBuf.count
			val fCnt = mgr.firstTimeSetup.capBuf?.count ?: 0
			assertTrue(mCnt >= 1 && pCnt >= 1 && fCnt >= 1, "Expected >=1 ticks across all 3: m=$mCnt p=$pCnt f=$fCnt")

			// Stale HMD through preUpdatePose triggers outage on all 3 without ingesting
			val nsM3 = nsM2 + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 150.0, nsM3)
			mgr.preUpdatePose(nsM3)
			assertEquals(mCnt, mgr.mounting.standCount)
			assertEquals(pCnt, mgr.proportions.capBuf.count)
			assertEquals(fCnt, mgr.firstTimeSetup.capBuf?.count)
			assertFalse(mgr.proportions.hasLivePrev)
			assertFalse(mgr.proportions.captureHelper.hasLastSample)
			assertFalse(mgr.firstTimeSetup.hasLivePrev)
			assertFalse(mgr.mounting.captureHelper.hasLastSample)

			// Pause through setPauseTracking + onPauseTracking drops ticks cleanly
			sk.setPauseTracking(true, "test")
			mgr.onPauseTracking()
			val nsM4 = nsM3 + 25_000_000L
			setHeadPose(head, 0f, 1.60f, 0f, Quaternion.IDENTITY, 0.0, nsM4)
			mgr.preUpdatePose(nsM4)
			assertEquals(mCnt, mgr.mounting.standCount)
			assertEquals(pCnt, mgr.proportions.capBuf.count)
			assertEquals(fCnt, mgr.firstTimeSetup.capBuf?.count)
			sk.setPauseTracking(false, "test")
			mgr.onUnpauseTracking()
		} finally {
			mgr.shutdown()
			sk.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testC5MergeOutcomeHandsOffVerifiedMaskAndGatesUnconfidentEndpoints() {
		val (hpm, _, _) = build9TRig()
		val sk = hpm.skeleton
		try {
			fun mkOutcome(
				confArr: BooleanArray,
				stArr: IntArray,
				gamArr: DoubleArray,
				uResMap: Map<String, DoubleArray>,
				vmaskIn: Int = 0,
			): ContinuousMountingCalibrator.SolveOutcome {
				val rep = StrapPriorFitReport(
					statusCode = stArr,
					strapGamma = gamArr,
					minCompGamma = DoubleArray(9) { 0.60 },
					dEff = DoubleArray(9) { 5.0 },
					relRmsPrior = DoubleArray(9),
					relRmsMap = DoubleArray(9),
					duMaxM = DoubleArray(9),
					t2Score = DoubleArray(9),
					t2Crit = DoubleArray(9) { 10.0 },
					verifiedMask = vmaskIn,
					shiftedMask = 0,
					uResolved = uResMap,
				)
				return ContinuousMountingCalibrator.SolveOutcome(
					valid = true,
					standLocked = true,
					qRawStand = Array(9) { Quaternion.IDENTITY },
					hmdYawStandRad = 0.0,
					phiRad = DoubleArray(9),
					peakTiltDeg = DoubleArray(9) { 40.0 },
					planarity = DoubleArray(9) { 1.0 },
					confident = confArr,
					connected = BooleanArray(9) { true },
					mermaidRefined = false,
					mermaidDeltaDeg = DoubleArray(9),
					walkFwdSamples = 0,
					result = ContinuousMountingCalibrator.MountingResult(
						appliedCount = 8,
						totalCount = 9,
						skippedParts = listOf("RIGHT_LOWER_LEG"),
						mermaidRefined = false,
						summary = "test",
					),
					solvedStrapWarmStart = uResMap,
					solvedStrapGamma = gamArr,
					rawSlotForCanonical = IntArray(11) { it },
					strapFitStatus = stArr,
					strapVerifiedMask = vmaskIn,
					strapShiftedMask = 0,
					strapFitReport = rep,
				)
			}

			// 1) E0..E4 confident & CONVERGED_SOLVE, slot 6 (R_SH) unconfident -> E5 blocked
			val otpe = OnlineTrackerPositionEstimator()
			otpe.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			otpe.setNominalPriorsFromSkeleton(sk)

			val conf = BooleanArray(9) { true }
			conf[6] = false
			val st = IntArray(9) { StrapFitCode.COLD_UNOBSERVED.code }
			val gam = DoubleArray(9)
			val uRes = LinkedHashMap<String, DoubleArray>()
			for (e in 0 until 6) {
				st[e] = StrapFitCode.CONVERGED_SOLVE.code
				gam[e] = 0.85
				uRes[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = DoubleArray(6).also {
					otpe.copyNominalUForTest(e, it)
				}
			}
			val out = mkOutcome(conf, st, gam, uRes, vmaskIn = 0x3F)
			ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome(
				trackerPositionEstimator = otpe,
				skeleton = sk,
				outcome = out,
				warmStart = uRes,
				rolesSwappedToCanonical = false,
			)
			val vmask = otpe.getAutoCalVerifiedMask()
			assertEquals(0x1F, vmask and 0x1F, "Expected E0..E4 verified in autocalVerifiedMask, got $vmask")
			assertEquals(0, vmask and (1 shl 5), "Unconfident endpoint R_SH must block E5 from autocalVerifiedMask!")

			// 2a) preserveColdWarmStart=true on COLD_UNOBSERVED with cold OTPE preserves warm-start load
			val otpeCold = OnlineTrackerPositionEstimator()
			otpeCold.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			otpeCold.setNominalPriorsFromSkeleton(sk)
			val uColdE0 = DoubleArray(6).also { otpeCold.copyNominalUForTest(0, it) }
			uColdE0[0] += 0.015
			uColdE0[2] += 0.010
			val stCold = IntArray(9) { StrapFitCode.COLD_UNOBSERVED.code }
			val gamCold = DoubleArray(9) { 0.30 }
			val wsCold = mapOf(OnlineTrackerPositionEstimator.ALL_EDGES[0].name to uColdE0.copyOf())
			val outCold = mkOutcome(BooleanArray(9) { true }, stCold, gamCold, wsCold, vmaskIn = 0)
			ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome(
				trackerPositionEstimator = otpeCold,
				skeleton = sk,
				outcome = outCold,
				warmStart = wsCold,
				rolesSwappedToCanonical = false,
				preserveColdWarmStart = true,
			)
			assertTrue(otpeCold.isEdgeWarmTrusted(0), "Cold OTPE must still load warm-start under preserveColdWarmStart=true")
			val uColdGot = DoubleArray(6).also { otpeCold.copyEdgeU(0, it) }
			for (i in 0 until 6) {
				assertEquals(uColdE0[i], uColdGot[i], 1e-9, "Cold OTPE uHat[0][$i] mismatch")
			}
			assertEquals(0, otpeCold.getAutoCalVerifiedMask())

			// 2b) preserveColdWarmStart=true on COLD_UNOBSERVED with trusted EB_GREEN OTPE must protect
			// existing EB_GREEN strap from overwrite by an under-observed vector
			val otpeGreen = OnlineTrackerPositionEstimator()
			otpeGreen.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			otpeGreen.setNominalPriorsFromSkeleton(sk)
			val uTrustedE0 = DoubleArray(6).also { otpeGreen.copyNominalUForTest(0, it) }
			uTrustedE0[0] += 0.012
			uTrustedE0[2] -= 0.011
			val seedMap = mapOf(OnlineTrackerPositionEstimator.ALL_EDGES[0].name to uTrustedE0.copyOf())
			otpeGreen.loadWarmStartDoubleArrays(seedMap)
			otpeGreen.mergeWarmStartPerEdgeGuarded(
				savedOffsets = seedMap,
				strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { 0.90 },
				skeleton = sk,
				allowKeepMask = BooleanArray(IkDefaults.TOTAL_EDGE_SLOTS) { true },
				verifiedMask = 1 shl 0,
				shiftedMask = 0,
			)
			otpeGreen.onMountingOrFullReset(sk)
			assertTrue(otpeGreen.isEdgeGreen(0), "Seeded E0 must be EB_GREEN before merge")

			val uNoisyE0 = DoubleArray(6).also { otpeGreen.copyNominalUForTest(0, it) }
			uNoisyE0[0] -= 0.020
			uNoisyE0[2] += 0.022
			val stUnobs = IntArray(9) { StrapFitCode.COLD_UNOBSERVED.code }
			val gamHigh = DoubleArray(9) { 0.85 }
			val wsNoisy = mapOf(OnlineTrackerPositionEstimator.ALL_EDGES[0].name to uNoisyE0.copyOf())
			val outUnobs = mkOutcome(BooleanArray(9) { true }, stUnobs, gamHigh, wsNoisy, vmaskIn = 0)
			ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome(
				trackerPositionEstimator = otpeGreen,
				skeleton = sk,
				outcome = outUnobs,
				warmStart = wsNoisy,
				rolesSwappedToCanonical = false,
				preserveColdWarmStart = true,
			)
			assertTrue(otpeGreen.isEdgeGreen(0), "Existing EB_GREEN edge must stay GREEN on COLD_UNOBSERVED")
			val uGreenGot = DoubleArray(6).also { otpeGreen.copyEdgeU(0, it) }
			for (i in 0 until 6) {
				assertEquals(
					uTrustedE0[i],
					uGreenGot[i],
					1e-9,
					"COLD_UNOBSERVED vector must not overwrite an existing trusted EB_GREEN strap at idx $i!",
				)
			}
		} finally {
			sk.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test8tNoWaistWithArmsCalib() {
		val activeSlots = intArrayOf(0, 2, 3, 4, 5, 6, 7, 8)
		val cap = generateSynthetic8tWithArmsCapture(seed = 808L, durSec = 36.0, fsHz = 80.0, activeSlots = activeSlots)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = false,
			initialBoneLengthsM = DEFAULT_INIT_BONES_13.copyOf(),
		)
		val res = UnifiedCalibrationSolver.solve(cap, cfg)
		assertTrue(res.solved, "8T !hasWaist with arms solve failed: ${res.message}")
		assertFalse(res.connected[UnifiedCalibrationSolver.SLOT_WAIST])
		assertTrue(res.connected[UnifiedCalibrationSolver.SLOT_L_UA] && res.connected[UnifiedCalibrationSolver.SLOT_R_UA])
		assertTrue(res.armsSolved && res.armFrames > 0, "Expected armsSolved with frames > 0")
		assertTrue(res.w6t in 0.40..0.92, "Unexpected 8T !hasWaist w6t=${res.w6t}")

		val armBones = intArrayOf(
			UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH,
			UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE,
			UnifiedCalibrationSolver.BONE_UPPER_ARM,
			UnifiedCalibrationSolver.BONE_LOWER_ARM,
		)
		for (bIdx in armBones) {
			val v = res.boneLengthsM[bIdx]
			assertTrue(v.isFinite() && v > 0.05, "Non-finite/invalid arm bone[$bIdx]=$v")
		}
		val errUa = abs(res.boneLengthsM[UnifiedCalibrationSolver.BONE_UPPER_ARM] - TRUE_BONES_SUBJECT0[UnifiedCalibrationSolver.BONE_UPPER_ARM])
		val errLa = abs(res.boneLengthsM[UnifiedCalibrationSolver.BONE_LOWER_ARM] - TRUE_BONES_SUBJECT0[UnifiedCalibrationSolver.BONE_LOWER_ARM])
		assertTrue(errUa < 0.045, "8T !hasWaist upperArm error too high: $errUa m")
		assertTrue(errLa < 0.045, "8T !hasWaist lowerArm error too high: $errLa m")
	}

	@Test
	fun testKstaBoundsEnforcedAndNotClobberedByDriftLoop() {
		val activeSlots = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
		val slotPos = IntArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { -1 }
		for (i in activeSlots.indices) slotPos[activeSlots[i]] = i
		val driftSlotIndex = IntArray(activeSlots.size) { it }
		val svfEdges = listOf(0 to 1, 1 to 2, 0 to 3, 0 to 4, 3 to 5, 4 to 6)
		val knotT = doubleArrayOf(0.0, 20.0, 40.0, 60.0)
		val layout = StateLayout(
			activeSlots = activeSlots,
			slotPos = slotPos,
			svfEdges = svfEdges,
			hasWaist = true,
			nKnots = knotT.size,
			knotT = knotT,
			fixedKnotIdx = 0,
			enableDrift = true,
			solveBones = true,
			driftSlotIndex = driftSlotIndex,
			nDriftSlots = activeSlots.size,
			hasAnyArm = true,
		)

		assertEquals(layout.driftEnd, layout.idxArmKsta, "idxArmKsta must sit immediately after driftEnd")
		assertEquals(layout.driftEnd + 1, layout.nParams, "nParams must include kSta slot")
		assertTrue(layout.isArmParam[layout.idxArmKsta], "idxArmKsta must be flagged as an arm parameter")
		val wantMask = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR
		assertEquals(wantMask, layout.paramMask[layout.idxArmKsta], "idxArmKsta paramMask must be BIT_R4 | BIT_PRIOR")

		val quarantined = BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS)
		for (fixedBones in booleanArrayOf(false, true)) {
			for (spliceBreaks in booleanArrayOf(false, true)) {
				val (lb, ub) = UnifiedCalibrationSolver.buildMapBoxBounds(
					layout = layout,
					quarantined = quarantined,
					faultDetectedMask = 0,
					yFloorHint = 0.0,
					yRefKin = 0.0,
					hasSpliceBreaks = spliceBreaks,
					fixedBoneLengths = fixedBones,
				)
				assertEquals(
					UnifiedCalibrationSolver.ARM_KSTA_LB,
					lb[layout.idxArmKsta],
					1e-12,
					"kSta lower bound clobbered (fixedBones=$fixedBones, splice=$spliceBreaks)",
				)
				assertEquals(
					UnifiedCalibrationSolver.ARM_KSTA_UB,
					ub[layout.idxArmKsta],
					1e-12,
					"kSta upper bound clobbered (fixedBones=$fixedBones, splice=$spliceBreaks)",
				)
				assertEquals(0.91, lb[layout.idxArmKsta], 1e-12)
				assertEquals(1.04, ub[layout.idxArmKsta], 1e-12)
				for (j in layout.driftStart until layout.driftEnd) {
					assertTrue(lb[j] < 0.0 && ub[j] > 0.0, "Drift param $j bounds corrupted: [${lb[j]}, ${ub[j]}]")
				}
			}
		}
	}

	private fun generateSynthetic8tWithArmsCapture(
		seed: Long,
		durSec: Double,
		fsHz: Double,
		activeSlots: IntArray,
	): UnifiedCalibrationSolver.CaptureInput {
		val rng = Random(seed)
		val n = max(40, (durSec * fsHz).toInt())
		val dt = 1.0 / fsHz
		val tSec = DoubleArray(n) { it * dt }
		val bones = TRUE_BONES_SUBJECT0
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
		val dEff = sqrt((lLa + 0.13) * (lLa + 0.13) + 0.035 * 0.035)
		val psiBody0Rad = 0.35

		val rSbTrue = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
			DoubleArray(9).also { m ->
				m[0] = 1.0
				m[4] = 1.0
				m[8] = 1.0
			}
		}
		val phiWorldTrue = DoubleArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS)
		for (k in activeSlots) {
			rSbTrue[k] = randomHaarMat3(rng)
			phiWorldTrue[k] = (rng.nextDouble() * 2.0 - 1.0) * PI
		}

		val strapRel = arrayOf(
			doubleArrayOf(0.00, 0.02, -0.09),
			doubleArrayOf(0.00, 0.10, -0.09),
			doubleArrayOf(0.00, 0.18, -0.11),
			doubleArrayOf(-0.05, -0.20, -0.06),
			doubleArrayOf(+0.05, -0.20, -0.06),
			doubleArrayOf(-0.04, -0.21, -0.05),
			doubleArrayOf(+0.04, -0.21, -0.05),
			doubleArrayOf(-0.04, -0.15, 0.02),
			doubleArrayOf(+0.04, -0.15, 0.02),
			doubleArrayOf(0.00, -0.02, -0.08),
			doubleArrayOf(0.00, -0.02, -0.08),
		)

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val rWAll = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { DoubleArray(n * 9) }
		val pTrkAll = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { DoubleArray(n * 3) }
		val hasHandL = BooleanArray(n) { true }
		val hasHandR = BooleanArray(n) { true }
		val handPosL = FloatArray(n * 3)
		val handPosR = FloatArray(n * 3)

		val ryBody = DoubleArray(9)
		val mLoc = DoubleArray(9)
		val rW = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { DoubleArray(9) }
		val rHmd = DoubleArray(9)
		val v3 = DoubleArray(3)
		val mTmp = DoubleArray(9)

		val ankLBaseX = -0.5 * wHip * cos(psiBody0Rad)
		val ankLBaseZ = +0.5 * wHip * sin(psiBody0Rad)
		val ankYBase = hAnk

		for (i in 0 until n) {
			val t = tSec[i]
			val sHead = smoothWindow(t, 3.0, 9.0, 0.7)
			val sSquat = smoothWindow(t, 9.5, 21.0, 0.8)
			val sArm = smoothWindow(t, 21.5, 30.0, 0.8)
			val sWalk = smoothWindow(t, 30.5, durSec - 1.5, 0.7)

			val bodyYaw = psiBody0Rad + sWalk * 0.55 * sin(0.7 * (t - 30.5))
			IkMath.rotYMat3(bodyYaw, ryBody, 0)

			val sqWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 9.5) / 3.4))
			val bowWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 11.2) / 4.3))
			val sideWave = sSquat * sin(2.0 * PI * (t - 9.5) / 5.7)
			val walkPhase = 2.0 * PI * 1.15 * (t - 30.5)

			val shPitchL = 0.56 * sqWave + sWalk * 0.35 * sin(walkPhase)
			val shPitchR = 0.56 * sqWave - sWalk * 0.35 * sin(walkPhase)
			val thPitchL = -1.05 * sqWave + sWalk * (-0.30 * sin(walkPhase) - 0.18 * (1.0 - cos(walkPhase)))
			val thPitchR = -1.05 * sqWave + sWalk * (0.30 * sin(walkPhase) - 0.18 * (1.0 + cos(walkPhase)))
			val hipPitch = 0.38 * sqWave + 0.52 * bowWave + sWalk * 0.08 * sin(2.0 * walkPhase)
			val waPitch = 0.48 * sqWave + 0.72 * bowWave + sWalk * 0.06 * sin(2.0 * walkPhase)
			val chPitch = 0.55 * sqWave + 0.85 * bowWave + sWalk * 0.05 * sin(2.0 * walkPhase)
			val chRoll = sWalk * 0.06 * cos(walkPhase)
			val upperRoll = 0.14 * sideWave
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
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_FOOT, sWalk * 0.30 * sin(walkPhase - 0.5), 0.0, 0.0)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_FOOT, -sWalk * 0.30 * sin(walkPhase - 0.5), 0.0, 0.0)

			val headYaw = sHead * 0.75 * sin(2.0 * PI * (t - 3.0) / 3.0)
			val headPitch = sHead * 0.45 * sin(2.0 * PI * (t - 3.0) / 2.1) + 0.3 * chPitch
			val headRoll = sHead * 0.25 * sin(2.0 * PI * (t - 3.0) / 2.7)
			IkMath.so3Exp(headPitch, headYaw, headRoll, mLoc, 0)
			IkMath.mat3Mul(ryBody, 0, mLoc, 0, rHmd, 0)
			val qH = IkMath.mat3ToQuat(rHmd, 0)
			hmdRot[i * 4 + 0] = qH.x
			hmdRot[i * 4 + 1] = qH.y
			hmdRot[i * 4 + 2] = qH.z
			hmdRot[i * 4 + 3] = qH.w

			val uaAbdL = sArm * (1.25 * (0.5 - 0.5 * cos(2.0 * PI * (t - 21.5) / 4.2))) + sWalk * 0.15 * sin(walkPhase)
			val uaAbdR = sArm * (1.20 * (0.5 - 0.5 * cos(2.0 * PI * (t - 22.3) / 3.5))) - sWalk * 0.15 * sin(walkPhase)
			val uaFlxL = sArm * 0.55 * sin(2.0 * PI * (t - 21.5) / 2.9) + sWalk * 0.30 * sin(walkPhase)
			val uaFlxR = sArm * 0.55 * sin(2.0 * PI * (t - 21.5) / 2.3) - sWalk * 0.30 * sin(walkPhase)
			setBoneRot(UnifiedCalibrationSolver.SLOT_L_UA, uaFlxL, 0.0, -uaAbdL)
			setBoneRot(UnifiedCalibrationSolver.SLOT_R_UA, uaFlxR, 0.0, +uaAbdR)

			val walkTx = sWalk * 0.45 * sin(0.65 * (t - 30.5))
			val walkTz = sWalk * (-0.55 * (1.0 - cos(0.65 * (t - 30.5))))
			val walkLiftL = sWalk * 0.05 * max(0.0, sin(walkPhase))
			val ankLx = ankLBaseX + walkTx
			val ankLy = ankYBase + walkLiftL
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
			val ankRx = knRx - lTi * rW[UnifiedCalibrationSolver.SLOT_R_SH][1]
			val ankRy = knRy - lTi * rW[UnifiedCalibrationSolver.SLOT_R_SH][4]
			val ankRz = knRz - lTi * rW[UnifiedCalibrationSolver.SLOT_R_SH][7]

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
			val elLx = shLx - lUa * rW[UnifiedCalibrationSolver.SLOT_L_UA][1]
			val elLy = shLy - lUa * rW[UnifiedCalibrationSolver.SLOT_L_UA][4]
			val elLz = shLz - lUa * rW[UnifiedCalibrationSolver.SLOT_L_UA][7]
			val elRx = shRx - lUa * rW[UnifiedCalibrationSolver.SLOT_R_UA][1]
			val elRy = shRy - lUa * rW[UnifiedCalibrationSolver.SLOT_R_UA][4]
			val elRz = shRz - lUa * rW[UnifiedCalibrationSolver.SLOT_R_UA][7]

			val elBendL = 0.25 + sArm * (1.65 * (0.5 - 0.5 * cos(2.0 * PI * (t - 21.5) / 2.2))) + sWalk * 0.45
			val elBendR = 0.25 + sArm * (1.65 * (0.5 - 0.5 * cos(2.0 * PI * (t - 22.1) / 1.85))) + sWalk * 0.45
			IkMath.mat3MulVec(rW[UnifiedCalibrationSolver.SLOT_L_UA], 0, 0.0, -dEff * cos(elBendL), -dEff * sin(elBendL), v3, 0)
			handPosL[i * 3 + 0] = (elLx + v3[0]).toFloat()
			handPosL[i * 3 + 1] = (elLy + v3[1]).toFloat()
			handPosL[i * 3 + 2] = (elLz + v3[2]).toFloat()
			IkMath.mat3MulVec(rW[UnifiedCalibrationSolver.SLOT_R_UA], 0, 0.0, -dEff * cos(elBendR), -dEff * sin(elBendR), v3, 0)
			handPosR[i * 3 + 0] = (elRx + v3[0]).toFloat()
			handPosR[i * 3 + 1] = (elRy + v3[1]).toFloat()
			handPosR[i * 3 + 2] = (elRz + v3[2]).toFloat()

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
			writeTrkPos(UnifiedCalibrationSolver.SLOT_L_FOOT, ankLx, ankLy, ankLz)
			writeTrkPos(UnifiedCalibrationSolver.SLOT_R_FOOT, ankRx, ankRy, ankRz)
		}

		val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val qRaw = FloatArray(n * kSlots * 4)
		val aRaw = FloatArray(n * kSlots * 3)
		var maskAll = 0
		for (k in activeSlots) maskAll = maskAll or (1 shl k)
		val connMask = IntArray(n) { maskAll }
		val isImu = BooleanArray(kSlots) { true }
		val hasAccel = BooleanArray(kSlots) { true }

		val aWorld = DoubleArray(n * 3)
		val rRawMat = DoubleArray(9)
		val ryGauge = DoubleArray(9)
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

			val rSb = rSbTrue[k]
			for (i in 0 until n) {
				val gaugeYaw = -phiWorldTrue[k]
				IkMath.rotYMat3(gaugeYaw, ryGauge, 0)
				IkMath.mat3Mul(ryGauge, 0, rWAll[k], i * 9, mTmp, 0)
				IkMath.mat3MulTransB(mTmp, 0, rSb, 0, rRawMat, 0)
				val qR = IkMath.mat3ToQuat(rRawMat, 0)
				val qOff = (i * kSlots + k) * 4
				qRaw[qOff + 0] = qR.x
				qRaw[qOff + 1] = qR.y
				qRaw[qOff + 2] = qR.z
				qRaw[qOff + 3] = qR.w

				IkMath.mat3MulVec(ryGauge, 0, aWorld[i * 3], aWorld[i * 3 + 1], aWorld[i * 3 + 2], v3, 0)
				val aOff = (i * kSlots + k) * 3
				aRaw[aOff + 0] = v3[0].toFloat()
				aRaw[aOff + 1] = v3[1].toFloat()
				aRaw[aOff + 2] = v3[2].toFloat()
			}
		}

		return UnifiedCalibrationSolver.CaptureInput(
			nFrames = n,
			kSlots = kSlots,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = null,
			connPerSlot = null,
			freshPerSlot = null,
			qRaw = qRaw,
			aRaw = aRaw,
			hasHandL = hasHandL,
			handPosL = handPosL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			isImu = isImu,
			hasAcceleration = hasAccel,
		)
	}
}

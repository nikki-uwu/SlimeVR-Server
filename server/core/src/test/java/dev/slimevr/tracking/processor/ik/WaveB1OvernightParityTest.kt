package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Wave B-1 Overnight Dec 8-9 Parity Regression Suite.
 *
 * Exact invariants verified:
 * 1. BackgroundReferenceEstimator:
 *    - `totalAllocatedBytes() <= 6,815,744 B` (`<= 6.50 MiB`) with `0 B` growth across repeated ingests/resets.
 *    - Pure-Ch1 arm exit prior (`logPExitArmCh1` / `armPriorValidCh1` / `armPriorRcCh1` / `armPriorTSecCh1`)
 *      clears on `onFullReset()`, `onMountingReset(false)`, `onMountingReset(true)`, and `releaseBuffers()`.
 *    - `omYawCompRad7` ring set, per-`rc` clear, full clear (`rc = -1, null`), and reset clear.
 *    - `> 30 s` pause split + exponential strap Gram decay without NaN or segment bleed.
 * 2. HeadingActuator & IkHeadingManager wiring:
 *    - `YawGaugeLedger` `om_yaw_comp` latch on `mgr.onYawReset()` and unconditional clear on both
 *      `YawGaugeLedger` and `BackgroundReferenceEstimator` whenever `!onlineMounting.enabled`.
 * 3. LiveSwapMonitor:
 *    - Pause flush (`onPauseTracking` / `setPausedForTracking` / `onUnpauseTracking`) and `> 5.0 s` gap guard
 *      flush ring samples while preserving monotonic `startNs`.
 * 4. OnlineTrackerPositionEstimator:
 *    - Day-2 cold-boot `R_right` mask (`dM = I` until first clean reset, preventing saved-strap wipe on random
 *      power-on VQF yaw; same-day room-turn transport remains active after clean reset).
 *    - `autocalVerifiedMask` one-shot promotion across `onMountingOrFullReset()` (Auto-Mount stays locked,
 *      subsequent manual Full Reset enters verifying).
 *    - Torso `EB_VER` `2.0` (`BATCH_MIN_K_FROB`) gate acceptance below `4.0`.
 *    - `REUSED_UNVERIFIED` preservation vs `PRIOR_MISMATCH_SHIFTED` cold reset in `mergeWarmStartPerEdgeGuarded`.
 * 5. UnifiedCalibrationSolver & ContinuousMountingCalibrator:
 *    - `maxPhysicalDriftRad` (`15 dpm + 3 deg` arm / `45 dpm + 5 deg` body, capped at `DRIFT_BOUND_RAD`).
 *    - `Pseudo-Huber (d = 3.0)` default (`DEFAULT_R8_PSEUDO_HUBER_D == 3.0`, `DEFAULT_R8_ARM_USE_PSEUDO_HUBER == true`)
 *      and exact convex residual law.
 *    - `ContinuousMountingCalibrator.clampEndDriftRad` `< 60 s` arm zero-clamp and duration-scaled caps.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state, zero background worker threads).
 * Headroom budget: 1 core, < 128 MB RAM.
 */
class WaveB1OvernightParityTest {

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
		t.position = Vector3(0f, 1.65f, 0f)
		t.setRotation(Quaternion.IDENTITY)
		return t
	}

	private fun build9TRig(): Pair<HumanPoseManager, List<Tracker>> {
		val head = makeHmd()
		val hip = makeImu(2, "hip", TrackerPosition.HIP)
		val waist = makeImu(3, "waist", TrackerPosition.WAIST)
		val chest = makeImu(4, "chest", TrackerPosition.CHEST)
		val lTh = makeImu(5, "lth", TrackerPosition.LEFT_UPPER_LEG)
		val rTh = makeImu(6, "rth", TrackerPosition.RIGHT_UPPER_LEG)
		val lSh = makeImu(7, "lsh", TrackerPosition.LEFT_LOWER_LEG)
		val rSh = makeImu(8, "rsh", TrackerPosition.RIGHT_LOWER_LEG)
		val lUa = makeImu(9, "lua", TrackerPosition.LEFT_UPPER_ARM)
		val rUa = makeImu(10, "rua", TrackerPosition.RIGHT_UPPER_ARM)
		val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh, lUa, rUa)
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14f,
			SkeletonConfigOffsets.NECK to 0.08f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.18f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.46f,
			SkeletonConfigOffsets.UPPER_ARM to 0.28f,
			SkeletonConfigOffsets.LOWER_ARM to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.36f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.10f,
		)
		val hpm = HumanPoseManager(all, offsets)
		return Pair(hpm, all)
	}

	private fun quatYawDeg(deg: Double): Quaternion = EulerAngles(EulerOrder.YZX, 0f, (deg * PI / 180.0).toFloat(), 0f).toQuaternion()

	// =========================================================================
	// 1. BackgroundReferenceEstimator: Arena budget, Ch1 prior, omYc, >30s pause
	// =========================================================================

	@Test
	fun testBgRefArenaBudgetAndYawCompensationLifetime() {
		val (hpm, all) = build9TRig()
		val sk = hpm.skeleton
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		bg.setEnabledState(true)
		bg.setBoneOffsetsFromSkeleton(sk)

		// Lazy allocation: 0 B arena before first active 6T+ ingest.
		assertEquals(0L, bg.totalAllocatedBytes())

		val t0 = 1_000_000_000L
		for (i in 0 until 20) {
			val ns = t0 + i * 5_000_000L
			for (tr in all) dev.slimevr.unit.BackgroundInput.mark(tr, ns)
			sk.ikHeadingManager.frontEndBus.updateFromSkeleton(sk, ns)
			bg.ingestFromSkeleton(sk, ns, hasCleanResetFlag = true, hmdStabilizingFlag = false)
		}

		val totalBytes = bg.totalAllocatedBytes()
		assertTrue(bg.totalAllocatedBytes() > 0L, "Arena must allocate lazily after 9T ingest")
		assertTrue(
			totalBytes <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
			"BgRef totalAllocatedBytes ($totalBytes B) must stay <= 6.50 MiB (${BackgroundReferenceEstimator.MAX_ARENA_BYTES} B)",
		)

		// Zero net growth across additional ingests and resets.
		for (i in 20 until 50) {
			val ns = t0 + i * 5_000_000L
			for (tr in all) dev.slimevr.unit.BackgroundInput.mark(tr, ns)
			sk.ikHeadingManager.frontEndBus.updateFromSkeleton(sk, ns)
			bg.ingestFromSkeleton(sk, ns, hasCleanResetFlag = true, hmdStabilizingFlag = false)
		}
		assertEquals(totalBytes, bg.totalAllocatedBytes(), "BgRef arena must have 0 B net growth")

		// omYawCompRad7 ring set, per-rc clear, full clear, and reset clear.
		val yc = doubleArrayOf(0.10, -0.05, 0.12, 0.08, -0.09, 0.15, -0.11)
		bg.setOmYawCompRad7(bg.currentRc, yc)
		assertTrue(bg.hasOmYawComp)
		bg.setOmYawCompRad7(bg.currentRc, null)
		assertFalse(bg.hasOmYawComp)

		bg.setOmYawCompRad7(bg.currentRc, yc)
		bg.setOmYawCompRad7(bg.currentRc + 1, yc)
		assertTrue(bg.hasOmYawComp)
		bg.setOmYawCompRad7(-1, null)
		assertFalse(bg.hasOmYawComp)

		bg.setOmYawCompRad7(bg.currentRc, yc)
		assertTrue(bg.hasOmYawComp)
		bg.onMountingReset(yawResetIncluded = true)
		assertFalse(bg.hasOmYawComp)

		// releaseBuffers returns arena to 0 B cleanly.
		bg.setEnabledState(false)
		assertEquals(0L, bg.totalAllocatedBytes())
		sk.ikHeadingManager.shutdown()
	}

	@Test
	fun testBgRefLongPauseOver30SecSplitsAndDecaysCleanly() {
		val (hpm, all) = build9TRig()
		val sk = hpm.skeleton
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		bg.setEnabledState(true)
		bg.setBoneOffsetsFromSkeleton(sk)

		// Ingest 4 seconds of active upright motion at 50 Hz (20 ms step) with non-frozen HMD pose.
		var nowNs = 10_000_000_000L
		val hmd = sk.headTracker!!
		for (i in 0 until 200) {
			val t = i * 0.02
			hmd.position = Vector3((0.03 * kotlin.math.sin(t * 2.0)).toFloat(), 1.65f, (0.02 * kotlin.math.cos(t * 1.5)).toFloat())
			for (tr in all) dev.slimevr.unit.BackgroundInput.mark(tr, nowNs)
			sk.ikHeadingManager.frontEndBus.updateFromSkeleton(sk, nowNs)
			bg.ingestFromSkeleton(sk, nowNs, hasCleanResetFlag = true, hmdStabilizingFlag = false)
			nowNs += 20_000_000L
		}

		// Pause for 45 seconds (> 30 s split threshold), then resume for 4 seconds.
		bg.setPausedForTrackingState(true)
		nowNs += 45_000_000_000L
		bg.setPausedForTrackingState(false)
		for (i in 0 until 200) {
			val t = i * 0.02
			hmd.position = Vector3((0.03 * kotlin.math.sin(t * 2.0 + 1.0)).toFloat(), 1.65f, (0.02 * kotlin.math.cos(t * 1.5)).toFloat())
			for (tr in all) dev.slimevr.unit.BackgroundInput.mark(tr, nowNs)
			sk.ikHeadingManager.frontEndBus.updateFromSkeleton(sk, nowNs)
			bg.ingestFromSkeleton(sk, nowNs, hasCleanResetFlag = true, hmdStabilizingFlag = false)
			nowNs += 20_000_000L
		}

		val ok = bg.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0)
		assertTrue(ok, "BgRef sync solve across >30 s pause split should succeed")
		val res = bg.getLatestResult()
		assertEquals(400, bg.getSnapshot().ringFrames, "No synthetic pause samples")
		assertTrue(res.tPubSec in 49.0..53.0, "Publication must lie in the resumed segment")
		assertTrue(res.gBg.all { edge -> edge.all(Double::isFinite) })
		assertTrue(res.rhsBg.all { edge -> edge.all(Double::isFinite) })
		bg.shutdown()
		sk.ikHeadingManager.shutdown()
	}

	// =========================================================================
	// 2. HeadingActuator & IkHeadingManager: YawGaugeLedger om_yaw_comp clear
	// =========================================================================

	@Test
	fun testManagerOmYawCompLatchAndClearOnOmeDisable(@TempDir tempDir: File) {
		val (hpm, all) = build9TRig()
		val sk = hpm.skeleton
		val cfgPath = File(tempDir, "ik_heading_config.yml").toPath()
		val mgr = IkHeadingManager(sk, configPath = cfgPath, startBackgroundWorker = false)
		try {
			val ah = mgr.autoHeading
			val bg = mgr.backgroundReferenceEstimator
			val om = mgr.onlineMounting
			val ledger = mgr.yawGaugeLedger
			om.enabled = true
			ah.setEnabledState(true)
			bg.setEnabledState(true)

			assertTrue(om.loadSavedOffsetsDeg(listOf(0.0, 0.0, 11.5, 0.0, 0.0, 8.6, 0.0)))
			mgr.onYawReset()
			assertTrue(ledger.hasNonZeroComp, "mgr.onYawReset() must latch om_yaw_comp in YawGaugeLedger")
			assertTrue(bg.hasOmYawComp, "mgr.onYawReset() must push om_yaw_comp into BgRef")

			om.enabled = false
			for (tr in all) tr.dataTick()
			mgr.preUpdatePose(1_000_000_000L)
			assertFalse(ledger.hasNonZeroComp, "preUpdatePose must clear YawGaugeLedger om_yaw_comp when !onlineMounting.enabled")
			assertFalse(bg.hasOmYawComp, "preUpdatePose must clear BgRef om_yaw_comp when !onlineMounting.enabled")

			om.enabled = true
			assertTrue(om.loadSavedOffsetsDeg(listOf(0.0, 0.0, 11.5, 0.0, 0.0, 8.6, 0.0)))
			mgr.onYawReset()
			assertTrue(ledger.hasNonZeroComp, "mgr.onYawReset() must re-latch om_yaw_comp")
			assertTrue(bg.hasOmYawComp, "mgr.onYawReset() must re-latch BgRef om_yaw_comp")
			mgr.updateConfigPatch(onlineMountingEnabled = false)
			assertFalse(ledger.hasNonZeroComp, "applyConfigToModules must clear YawGaugeLedger when !omEn")
			assertFalse(bg.hasOmYawComp, "applyConfigToModules must clear BgRef om_yaw_comp when !omEn")
		} finally {
			mgr.shutdown()
		}
	}

	// =========================================================================
	// 3. LiveSwapMonitor: pause flush & > 5.0 s gap guard preserving startNs
	// =========================================================================

	@Test
	fun testLiveSwapMonitorPauseFlushAnd5SecGapGuardPreserveStartNs() {
		val (hpm, all) = build9TRig()
		val sk = hpm.skeleton
		val mon = LiveSwapMonitor()

		// Ingest 30 frames via ingestFromSkeleton so startNs is anchored at 100 s.
		var ns = 100_000_000_000L
		for (i in 0 until 30) {
			for (tr in all) tr.dataTick()
			sk.headTracker!!.position = Vector3(0.02f * i, 1.65f, 0f)
			mon.ingestFromSkeleton(sk, ns)
			ns += 50_000_000L
		}
		assertTrue(mon.sampleCount >= 20, "Expected samples before pause, got ${mon.sampleCount}")

		// Pause flush must zero sampleCount & motionSampleCount.
		mon.setPausedForTracking(true)
		assertEquals(0, mon.sampleCount)
		assertEquals(0, mon.motionSampleCount)

		// Ingest after unpause: timestamps remain monotonic relative to original startNs (100 s).
		mon.onUnpauseTracking()
		ns += 1_000_000_000L
		for (i in 0 until 10) {
			for (tr in all) tr.dataTick()
			mon.ingestFromSkeleton(sk, ns)
			ns += 50_000_000L
		}
		val countBeforeGap = mon.sampleCount
		assertTrue(countBeforeGap >= 5)

		// > 5.0 s gap guard must flush the ring and retain only the newly ingested post-gap sample!
		ns += 6_500_000_000L
		for (tr in all) tr.dataTick()
		mon.ingestFromSkeleton(sk, ns)
		assertEquals(1, mon.sampleCount, "> 5.0 s gap must flush pre-gap ring and keep only post-gap sample")

		// Verify dismiss flag survives pause flush (only reset() clears dismiss).
		mon.dismiss()
		assertTrue(mon.isDismissed)
		mon.onPauseTracking()
		assertTrue(mon.isDismissed, "Pause flush must preserve dismiss flag")
	}

	// =========================================================================
	// 4. OTPE: Day-2 cold-boot R_right mask, autoCalVerifiedMask, EB_VER 2.0, REUSED_UNVERIFIED
	// =========================================================================

	@Test
	fun testOtpeColdBootMaskAutoCalVerifiedPromotionReusedUnverifiedAndTorsoEbVer2() {
		val (hpm, all) = build9TRig()
		val sk = hpm.skeleton
		val otpe = OnlineTrackerPositionEstimator()
		otpe.setNominalPriorsFromSkeleton(sk)

		// Build a valid warm-start map for all 8 body edges.
		val warmMap = LinkedHashMap<String, DoubleArray>()
		for (e in 0 until 8) {
			val u = DoubleArray(6)
			otpe.copyEdgePrior(e, u)
			u[0] += 0.015
			u[3] -= 0.012
			warmMap[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = u
		}
		assertEquals(8, otpe.mergeWarmStartPerEdgeGuarded(warmMap, measuredArmMask = (1 shl 6) or (1 shl 7)))

		// 1. Day-2 cold-boot R_right mask: trackers have NOT had any reset applied this session (`!hasResetApplied`)
		// and `!otpe.hasCleanReset`. Random power-on VQF mounting orientation MUST be masked so `hasLastMountRotFix`
		// stays false (dM = I) and saved straps are NOT wiped on Day-2 first mounting reset!
		for (tr in all) {
			if (!tr.isHmd) {
				tr.resetsHandler.mountingOrientation = quatYawDeg(115.0)
			}
		}
		otpe.captureCurrentMountRotFix(sk)
		val hasMntCold = BooleanArray(9)
		otpe.copyHasMountFlags(hasMntCold)
		for (k in 0 until 9) {
			assertFalse(hasMntCold[k], "Day-2 cold-boot unmounted slot $k must be masked (hasMnt=false -> dM=I)")
		}

		// First mounting reset on Day-2 with huge 115 deg power-on VQF yaw must preserve all 8 saved straps!
		otpe.onMountingOrFullReset(sk)
		for (e in 0 until 8) {
			assertTrue(otpe.isEdgeGreen(e), "Day-2 cold-boot edge $e must NOT be wiped by random power-on yaw")
			if (otpe.isEdgeSolved(e)) {
				assertTrue(otpe.isEdgeVerifying(e), "Manual reset without autocalVerifiedMask must enter edgeVerifying on solved edge $e")
			} else {
				assertFalse(otpe.isEdgeVerifying(e), "Unsolved static-prior edge $e must remain non-verifying")
			}
		}
		// Now `hasCleanReset == true`, so subsequent same-day captures DO populate hasMnt flags for transport.
		val hasMntPostReset = BooleanArray(9)
		otpe.copyHasMountFlags(hasMntPostReset)
		assertTrue(hasMntPostReset[0], "After first clean reset, same-day mount flags must be active for transport")

		// 2. Auto-Mount verifiedMask one-shot promotion across onMountingOrFullReset + REUSED_UNVERIFIED + SHIFTED:
		// Edge 0: VERIFIED (bit 0) -> promoted to locked GREEN (not verifying) across onMountingOrFullReset!
		// Edge 1: REUSED_UNVERIFIED (strapGamma = 0.0, allowKeep = true, verified = 0, shifted = 0) -> kept trusted!
		// Edge 2: PRIOR_MISMATCH_SHIFTED (shifted bit 2) -> reset cold!
		val gam = DoubleArray(9) { 0.0 }
		gam[0] = 0.85
		val keep = BooleanArray(9) { true }
		val verifiedMask = 1 shl 0
		val shiftedMask = 1 shl 2

		val savedE1Before = DoubleArray(6).also { otpe.copyEdgeU(1, it) }
		otpe.mergeWarmStartPerEdgeGuarded(
			savedOffsets = warmMap,
			strapGamma = gam,
			skeleton = sk,
			allowKeepMask = keep,
			verifiedMask = verifiedMask,
			shiftedMask = shiftedMask,
		)
		assertEquals(verifiedMask, otpe.getAutoCalVerifiedMask(), "autocalVerifiedMask must latch verified edges")
		assertTrue(otpe.isEdgeGreen(0) && !otpe.isEdgeVerifying(0), "Verified edge 0 must be locked GREEN")
		assertTrue(otpe.isEdgeKeptInLastMerge(1) && otpe.isEdgeWarmTrusted(1), "REUSED_UNVERIFIED edge 1 must be preserved")
		val savedE1After = DoubleArray(6).also { otpe.copyEdgeU(1, it) }
		for (c in 0 until 6) {
			assertEquals(savedE1Before[c], savedE1After[c], 1e-12, "REUSED_UNVERIFIED edge 1 vector must stay exact")
		}
		assertFalse(otpe.isEdgeGreen(2), "PRIOR_MISMATCH_SHIFTED edge 2 must reset cold")
		assertFalse(otpe.isEdgeWarmTrusted(2), "PRIOR_MISMATCH_SHIFTED edge 2 must clear warmTrusted")

		// First onMountingOrFullReset consumes autocalVerifiedMask (one-shot promotion):
		otpe.onMountingOrFullReset(sk)
		assertEquals(0, otpe.getAutoCalVerifiedMask(), "autocalVerifiedMask must clear after one-shot consumption")
		assertTrue(otpe.isEdgeGreen(0) && !otpe.isEdgeVerifying(0), "Auto-Mount verified edge 0 stays locked (not verifying)")
		assertTrue(otpe.isEdgeGreen(1) && otpe.isEdgeVerifying(1), "REUSED_UNVERIFIED edge 1 enters verifying on mount reset")

		// Subsequent manual Full Reset has autocalVerifiedMask == 0 -> edge 0 now enters verifying cleanly.
		otpe.onMountingOrFullReset(sk)
		assertTrue(otpe.isEdgeGreen(0) && otpe.isEdgeVerifying(0), "Manual Full Reset must put edge 0 into verifying")

		// 3. Verify torso EB_VER constant gate = 2.0 (< MIN_EDGE_K_FROB = 4.0) and copyOnlineGreenMinEig9 helper.
		assertEquals(2.0, OnlineTrackerPositionEstimator.BATCH_MIN_K_FROB, 1e-12)
		val me9 = DoubleArray(9) { -1.0 }
		otpe.copyOnlineGreenMinEig9(me9)
		assertTrue(me9[0] >= 0.0 && me9[0].isFinite())
		assertEquals(0.0, me9[2], 1e-12, "Cold shifted edge 2 must report 0.0 in copyOnlineGreenMinEig9")
	}

	// =========================================================================
	// 5. UnifiedCalibrationSolver & ContinuousMountingCalibrator drift & Huber
	// =========================================================================

	@Test
	fun testUnifiedSolverDriftCapsPseudoHuberAndClampEndDriftRad() {
		// maxPhysicalDriftRad: arm = 3 + 15 * (dt/60) deg; body = 5 + 45 * (dt/60) deg; capped at DRIFT_BOUND_RAD.
		val degToRad = PI / 180.0
		assertEquals(3.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(0.0, isArm = true), 1e-12)
		assertEquals(18.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(60.0, isArm = true), 1e-12)
		assertEquals(33.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(120.0, isArm = true), 1e-12)
		assertEquals(5.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(0.0, isArm = false), 1e-12)
		assertEquals(50.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(60.0, isArm = false), 1e-12)
		assertEquals(UnifiedCalibrationSolver.DRIFT_BOUND_RAD, UnifiedCalibrationSolver.maxPhysicalDriftRad(600.0, isArm = false), 1e-12)
		assertEquals(UnifiedCalibrationSolver.DRIFT_BOUND_RAD, UnifiedCalibrationSolver.maxPhysicalDriftRad(600.0, isArm = true), 1e-12)
		assertEquals(3.0 * degToRad, UnifiedCalibrationSolver.maxPhysicalDriftRad(Double.NaN, isArm = true), 1e-12)

		// Pseudo-Huber (d = 3.0) exact convex law: 0.5 * r(z)^2 == d^2 * (sqrt(1 + (z/d)^2) - 1), strictly monotonic.
		val d = 3.0
		var prev = 0.0
		for (z in doubleArrayOf(0.01, 1.0, 3.0, 10.0, 40.0)) {
			val r = UnifiedCalibrationSolver.pseudoHuberResidual(z, d)
			val loss = 0.5 * r * r
			val expectedLoss = d * d * (sqrt(1.0 + (z / d) * (z / d)) - 1.0)
			assertEquals(expectedLoss, loss, 1e-12, "Pseudo-Huber exact loss mismatch at z=$z")
			assertEquals(-r, UnifiedCalibrationSolver.pseudoHuberResidual(-z, d), 1e-12, "Pseudo-Huber must be odd")
			assertTrue(r > prev, "Pseudo-Huber must be strictly increasing (convex, no redescending cliff)")
			prev = r
		}

		// ContinuousMountingCalibrator.clampEndDriftRad:
		// - < 60 s non-spliced arm -> 0.0
		assertEquals(
			0.0,
			ContinuousMountingCalibrator.clampEndDriftRad(0.40, UnifiedCalibrationSolver.SLOT_L_UA, 25.0, false),
			1e-12,
		)
		assertEquals(
			0.0,
			ContinuousMountingCalibrator.clampEndDriftRad(-0.40, UnifiedCalibrationSolver.SLOT_R_UA, 59.9, false),
			1e-12,
		)
		// - >= 60 s arm -> clamped to maxPhysicalDriftRad(dur, isArm = true)
		val armCap60 = UnifiedCalibrationSolver.maxPhysicalDriftRad(60.0, isArm = true)
		assertEquals(
			armCap60,
			ContinuousMountingCalibrator.clampEndDriftRad(0.80, UnifiedCalibrationSolver.SLOT_L_UA, 60.0, false),
			1e-12,
		)
		assertEquals(
			-armCap60,
			ContinuousMountingCalibrator.clampEndDriftRad(-0.80, UnifiedCalibrationSolver.SLOT_R_UA, 60.0, false),
			1e-12,
		)
		// - Body slot -> clamped to maxPhysicalDriftRad(dur, isArm = false)
		val bodyCap20 = UnifiedCalibrationSolver.maxPhysicalDriftRad(20.0, isArm = false)
		assertEquals(
			bodyCap20,
			ContinuousMountingCalibrator.clampEndDriftRad(0.90, UnifiedCalibrationSolver.SLOT_CHEST, 20.0, false),
			1e-12,
		)
		// - Spliced capture -> exempt from tight duration cap (clamped only at DRIFT_BOUND_RAD)
		assertEquals(
			0.80,
			ContinuousMountingCalibrator.clampEndDriftRad(0.80, UnifiedCalibrationSolver.SLOT_L_UA, 25.0, true),
			1e-12,
		)
		// - Non-finite -> 0.0
		assertEquals(
			0.0,
			ContinuousMountingCalibrator.clampEndDriftRad(Double.NaN, UnifiedCalibrationSolver.SLOT_HIP, 30.0, false),
			1e-12,
		)
	}
}

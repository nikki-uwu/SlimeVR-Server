package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_FILT_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BANDS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SUBSYS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.isOptical
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Isolated Brick 3B (`CalibV34BodySolver` / Stage R8) unit invariants and golden parity tests
 * against frozen Python Prototype v3.4 fixtures.
 *
 * Tier 1 | CPU: single-threaded JVM | RAM: <= 96 MB | Invariants:
 *  - `bartlettLag2Inflation` masked non-zero rows, lag-1 `2/3`, lag-2 `1/3`, `m/(m-lag)` (`< 1e-14`)
 *  - `FIX-2` 1-sigma `PRIOR_DRIFT` invariance across linear & spline knot counts (`< 1e-14`)
 *  - Full decoupled_v32 body+legs solve parity vs frozen Python `r8_pre` across 5 full-array golden cases
 *    (`psi0_R`/`ancR` < 0.10 deg, `phi`/`dy` < 0.15 deg, bones < 1.0 mm, `rawYFloorM` < 1.0 mm, `hcYawObs` exact).
 */
class CalibV34BodyParityTest {

	private class GoldenR8Inputs(
		val gc: CalibV34GoldenCase,
		val precond: CalibV34PrecondResult,
		val polarity: CalibV34PolarityResult,
		val regimes: CalibV34RegimesResult,
		val balance: CalibV34BalanceResult,
		val coarse: CalibV34CoarseResult,
		val bodyBand: CalibV34BandCopy,
		val config: CalibV34Config,
	)

	@Test
	fun testBartlettLag2InflationInvariants() {
		// Constant non-zero series -> r1 = 1, r2 = 1 -> g = 1 + 2*(2/3 + 1/3) = 3.0
		val ones = DoubleArray(40) { 2.5 }
		assertEquals(3.0, CalibV34BodySolver.bartlettLag2Inflation(ones, 40), 1e-14)

		// Alternating +/-1 -> r1 = -1, r2 = +1 -> g = 1 + 2*(-2/3 + 1/3) = 1/3 -> clipped to lo=1.0
		val alt = DoubleArray(40) { if ((it and 1) == 0) 1.0 else -1.0 }
		assertEquals(1.0, CalibV34BodySolver.bartlettLag2Inflation(alt, 40), 1e-14)

		// Zero-masked rows must be excluded cleanly (exact match to compacted active series)
		val act = doubleArrayOf(1.0, 2.0, 1.5, 0.5, -0.5, -1.0, -0.2, 0.8, 1.2, 0.9)
		val padded = DoubleArray(20)
		for (i in act.indices) padded[i * 2] = act[i]
		val gAct = CalibV34BodySolver.bartlettLag2Inflation(act, act.size, 1.0, 12.0)
		val gPad = CalibV34BodySolver.bartlettLag2Inflation(padded, padded.size, 1.0, 12.0)
		assertEquals(gAct, gPad, 1e-14)

		// Exact hand-computed value with m/(m-lag) scaling
		val m = act.size
		var s0 = 0.0
		var s1 = 0.0
		var s2 = 0.0
		for (i in 0 until m) s0 += act[i] * act[i]
		for (i in 0 until m - 1) s1 += act[i + 1] * act[i]
		for (i in 0 until m - 2) s2 += act[i + 2] * act[i]
		val c0 = s0 / m
		val r1 = (s1 / (m - 1)) / c0
		val r2 = (s2 / (m - 2)) / c0
		val expected = (1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2)).coerceIn(1.0, 12.0)
		assertEquals(expected, gAct, 1e-14)
	}

	@Test
	fun testFix2PriorDriftOneSigmaInvariance() {
		val ratePriorDpm = 1.5
		val rateRps = (ratePriorDpm / 60.0) * IkDefaults.DEG_TO_RAD

		// Linear mode
		val linRes = CalibV34BodySolver.evalDriftPriorOnlyForTest(
			effDriftMode = "linear",
			knotT = doubleArrayOf(0.0, 100.0),
			freeCols = intArrayOf(0),
			segLowInfo = BooleanArray(0),
			driftRatePriorDpm = ratePriorDpm,
			theta = doubleArrayOf(rateRps),
		)
		assertEquals(1, linRes.size)
		assertEquals(1.0, abs(linRes[0]), 1e-14)

		// Spline mode across nKnots = 2, 3, 5, 11, 21 with constant rate = ratePriorDpm
		for (nKnots in intArrayOf(2, 3, 5, 11, 21)) {
			val dur = 400.0
			val knotT = DoubleArray(nKnots) { j -> dur * j / (nKnots - 1).toDouble() }
			val fixedK = nKnots / 2
			val freeCols = IntArray(nKnots - 1)
			var p = 0
			for (j in 0 until nKnots) if (j != fixedK) freeCols[p++] = j
			val theta = DoubleArray(nKnots - 1) { c -> rateRps * (knotT[freeCols[c]] - knotT[fixedK]) }
			val segLow = BooleanArray(nKnots - 1)
			val spRes = CalibV34BodySolver.evalDriftPriorOnlyForTest(
				effDriftMode = "spline_t0",
				knotT = knotT,
				freeCols = freeCols,
				segLowInfo = segLow,
				driftRatePriorDpm = ratePriorDpm,
				theta = theta,
			)
			var sq = 0.0
			for (v in spRes) sq += v * v
			assertEquals(1.0, sqrt(sq), 1e-14, "FIX-2 1-sigma failed for nKnots=$nKnots")
		}
	}

	@Test
	fun testGolden005400Fts() {
		val res = runGoldenCaseAndAssert("005400_fts", exportChannels = true, checkHessian = true)
		assertEquals("FLOOR_OK", res.floorStatus)
		// v4.1 keeps y_floor strictly free (never pinned to 0.0).
		assertEquals(res.rawYFloorM, res.yFloorM, 1e-12)
		assertTrue(res.channelResiduals.containsKey("R1_HEAD"))
		assertTrue(res.channelResiduals.containsKey("R2_LEG_L"))
		assertTrue(res.channelResiduals.containsKey("R3_FLOOR_L"))
		assertTrue(res.channelResiduals.containsKey("SVF_HEAD_CHEST"))
	}

	@Test
	fun testGolden005400Short32sAm() {
		val res = runGoldenCaseAndAssert("005400_0_32s_am", exportChannels = false, checkHessian = false)
		assertEquals("FREE_FLOOR_AM", res.floorStatus)
	}

	@Test
	fun testGolden051622Am() {
		runGoldenCaseAndAssert("051622_am", exportChannels = false, checkHessian = false)
	}

	@Test
	fun testGolden072519Am() {
		runGoldenCaseAndAssert("072519_am", exportChannels = false, checkHessian = false)
	}

	@Test
	fun testGoldenUser1134508Fts() {
		val res = runGoldenCaseAndAssert("user1_134508_fts", exportChannels = false, checkHessian = false)
		// golden_v41/user1_134508_fts: r8_pre.floor_status=FLOOR_OK (raw_y_floor_m=0.0501 m);
		// FLOOR_HEIGHT_SUSPECT fires post-R10 in r8_final (0.0800 m).
		assertEquals("FLOOR_OK", res.floorStatus)
	}

	@Test
	fun testGolden042358Fts() {
		val res = runGoldenCaseAndAssert("042358_fts", exportChannels = true, checkHessian = false)
		val knee = res.kneeResult
		assertTrue(knee != null, "042358_fts kneeResult must be populated")
		val lb = res.lowerBodyLocks
		assertTrue(lb != null && lb.available, "042358_fts lowerBodyLocks must be populated")
		if (lb != null && lb.hipsWidthLocked && lb.hipsWidthM.isFinite()) {
			assertTrue(abs(res.bonesM[BONE_HIPS_WIDTH] - lb.hipsWidthM) * 1000.0 <= 1e-12, "hipsWidth lock drift > 1e-12 mm")
		}
		if (lb != null && lb.upperLegLocked && lb.upperLegM.isFinite()) {
			assertTrue(abs(res.bonesM[BONE_UPPER_LEG] - lb.upperLegM) * 1000.0 <= 1e-12, "upperLeg lock drift > 1e-12 mm")
		}
		if (lb != null && lb.lowerLegLocked && lb.lowerLegRotM.isFinite()) {
			val lTiGot = res.bonesM[BONE_LOWER_LEG] - res.hAnkM
			assertTrue(abs(lTiGot - lb.lowerLegRotM) * 1000.0 <= 1e-12, "lowerLegRot lock drift > 1e-12 mm")
		}
		val svfKeys = res.channelResiduals.keys.filter { it.startsWith("SVF_") }
		assertTrue(svfKeys.isNotEmpty(), "042358_fts must export SVF_* residuals")
		val gc = CalibV34GoldenCase.open("042358_fts")
		for (k in svfKeys) {
			val ch = res.channelResiduals[k]!!
			val drv = ch.driveMps2
			assertTrue(drv != null && drv.size == ch.nSamples, "$k must export driveMps2 matching nSamples")
			val expSum = gc.strOrNull("r8_pre.drive_mps2.$k.sum")?.toDoubleOrNull()
			if (expSum != null && drv != null) {
				var gotSum = 0.0
				for (v in drv) gotSum += v.toDouble()
				assertEquals(expSum, gotSum, max(1.0, 0.05 * expSum), "042358_fts $k driveMps2 sum")
			}
		}
		val expDeep = gc.strOrNull("r8_pre.deep_25p_sole_y_cm")?.toDoubleOrNull()
		if (expDeep != null && expDeep.isFinite()) {
			assertTrue(res.deep25pSoleYCm.isFinite(), "042358_fts deep25pSoleYCm must be finite")
			assertEquals(expDeep, res.deep25pSoleYCm, 0.25, "042358_fts deep25pSoleYCm")
		}
	}

	@Test
	fun testOriginInvariance042358Fts() {
		val caseId = "042358_fts"
		val caseDir = File(CalibV34GoldenCase.GOLDEN_ROOT, caseId)
		assumeTrue(caseDir.isDirectory, "Golden fixture missing: $caseId")
		val inpBase = loadGoldenR8Inputs(caseId)
		val baseRes = CalibV34BodySolver.runBodyLegsSolve(
			precond = inpBase.precond,
			polarity = inpBase.polarity,
			regimes = inpBase.regimes,
			balance = inpBase.balance,
			coarse = inpBase.coarse,
			bodyBand = inpBase.bodyBand,
			config = inpBase.config,
			segmentMask = CalibV34SegmentMask(),
			initState = null,
			exportChannelResiduals = false,
		)
		val shiftM = 0.045
		val inpShift = loadGoldenR8Inputs(caseId)
		val head = inpShift.precond.sensors[S_HEAD]!!
		for (i in 0 until head.nGrid) {
			if (head.vy[i].isFinite()) head.vy[i] = (head.vy[i].toDouble() + shiftM).toFloat()
		}
		val regShift = CalibV34RegimesResult(
			nGrid = inpShift.regimes.nGrid,
			standAnchorIdx = inpShift.regimes.standAnchorIdx,
			hmdYawStandRad = inpShift.regimes.hmdYawStandRad,
			yStandM = inpShift.regimes.yStandM + shiftM,
			heightScaleM = inpShift.regimes.heightScaleM,
			standMask = inpShift.regimes.standMask,
			rStand = inpShift.regimes.rStand,
			bodyStillW = inpShift.regimes.bodyStillW,
			nonSeatedW = inpShift.regimes.nonSeatedW,
			plantedLW = inpShift.regimes.plantedLW,
			plantedRW = inpShift.regimes.plantedRW,
			walkSwingW = inpShift.regimes.walkSwingW,
			bendExcW = inpShift.regimes.bendExcW,
			dropFrac = inpShift.regimes.dropFrac,
			vXzMps = inpShift.regimes.vXzMps,
			thighLCos = inpShift.regimes.thighLCos,
			thighRCos = inpShift.regimes.thighRCos,
			standAnchorCleanIdx = inpShift.regimes.standAnchorCleanIdx,
			standAnchorCleanUsedFallback = inpShift.regimes.standAnchorCleanUsedFallback,
			hmdYawStandCleanRad = inpShift.regimes.hmdYawStandCleanRad,
			yStandCleanM = inpShift.regimes.yStandCleanM + shiftM,
			standMaskClean = inpShift.regimes.standMaskClean,
			nonSeatedCleanW = inpShift.regimes.nonSeatedCleanW,
			bodyStillCleanW = inpShift.regimes.bodyStillCleanW,
			quietStandCleanW = inpShift.regimes.quietStandCleanW,
			bendExcCleanW = inpShift.regimes.bendExcCleanW,
			chestSagGuardCleanW = inpShift.regimes.chestSagGuardCleanW,
		)
		val shiftRes = CalibV34BodySolver.runBodyLegsSolve(
			precond = inpShift.precond,
			polarity = inpShift.polarity,
			regimes = regShift,
			balance = inpShift.balance,
			coarse = inpShift.coarse,
			bodyBand = inpShift.bodyBand,
			config = inpShift.config,
			segmentMask = CalibV34SegmentMask(),
			initState = null,
			exportChannelResiduals = false,
		)
		val dFloorMm = abs((shiftRes.rawYFloorM - baseRes.rawYFloorM) - shiftM) * 1000.0
		assertTrue(dFloorMm < 0.05, "Origin invariance violated: delta_y_floor - shift = $dFloorMm mm")
		for (b in intArrayOf(BONE_HEAD, BONE_NECK, BONE_UPPER_CHEST, BONE_CHEST, BONE_WAIST, BONE_HIPS_WIDTH, BONE_UPPER_LEG, BONE_LOWER_LEG)) {
			val dMm = abs(shiftRes.bonesM[b] - baseRes.bonesM[b]) * 1000.0
			assertTrue(dMm < 0.05, "Origin invariance violated on bone[$b]: $dMm mm")
		}
	}

	@Test
	fun testRank2ParallelKtCacheAndRepeatabilityBitExact() {
		val caseId = "005400_fts"
		val caseDir = File(CalibV34GoldenCase.GOLDEN_ROOT, caseId)
		assumeTrue(caseDir.isDirectory, "Golden fixture missing: $caseId")
		val inp = loadGoldenR8Inputs(caseId)

		fun solveOnce(): CalibV34BodyResult = CalibV34BodySolver.runBodyLegsSolve(
			precond = inp.precond,
			polarity = inp.polarity,
			regimes = inp.regimes,
			balance = inp.balance,
			coarse = inp.coarse,
			bodyBand = inp.bodyBand,
			config = inp.config,
			segmentMask = CalibV34SegmentMask(),
			initState = null,
			exportChannelResiduals = false,
		)

		fun assertBodyBitExact(tag: String, ref: CalibV34BodyResult, got: CalibV34BodyResult) {
			assertEquals(ref.floorStatus, got.floorStatus, "$tag floorStatus")
			assertEquals(ref.hcYawObs, got.hcYawObs, "$tag hcYawObs")
			assertEquals(ref.nfev, got.nfev, "$tag nfev")
			assertEquals(java.lang.Double.doubleToRawLongBits(ref.psiBody0Rad), java.lang.Double.doubleToRawLongBits(got.psiBody0Rad), "$tag psiBody0Rad")
			assertEquals(java.lang.Double.doubleToRawLongBits(ref.rawYFloorM), java.lang.Double.doubleToRawLongBits(got.rawYFloorM), "$tag rawYFloorM")
			assertEquals(java.lang.Double.doubleToRawLongBits(ref.yFloorM), java.lang.Double.doubleToRawLongBits(got.yFloorM), "$tag yFloorM")
			assertEquals(java.lang.Double.doubleToRawLongBits(ref.eyeHeightM), java.lang.Double.doubleToRawLongBits(got.eyeHeightM), "$tag eyeHeightM")
			assertEquals(java.lang.Double.doubleToRawLongBits(ref.chi2PerDof), java.lang.Double.doubleToRawLongBits(got.chi2PerDof), "$tag chi2PerDof")
			for (i in ref.bonesM.indices) {
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.bonesM[i]), java.lang.Double.doubleToRawLongBits(got.bonesM[i]), "$tag bonesM[$i]")
			}
			for (s in 0 until NUM_IMU) {
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.phiRad[s]), java.lang.Double.doubleToRawLongBits(got.phiRad[s]), "$tag phi[$s]")
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.dyRad[s]), java.lang.Double.doubleToRawLongBits(got.dyRad[s]), "$tag dy[$s]")
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.dxRad[s]), java.lang.Double.doubleToRawLongBits(got.dxRad[s]), "$tag dx[$s]")
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.dzRad[s]), java.lang.Double.doubleToRawLongBits(got.dzRad[s]), "$tag dz[$s]")
				assertEquals(java.lang.Double.doubleToRawLongBits(ref.endDriftRad[s]), java.lang.Double.doubleToRawLongBits(got.endDriftRad[s]), "$tag endDrift[$s]")
				for (c in 0..2) {
					assertEquals(java.lang.Double.doubleToRawLongBits(ref.uRt[s][c]), java.lang.Double.doubleToRawLongBits(got.uRt[s][c]), "$tag uRt[$s][$c]")
					assertEquals(java.lang.Double.doubleToRawLongBits(ref.uB[s][c]), java.lang.Double.doubleToRawLongBits(got.uB[s][c]), "$tag uB[$s][$c]")
				}
				assertEquals(ref.driftCoeffs[s].size, got.driftCoeffs[s].size, "$tag driftCoeffs[$s].size")
				for (k in ref.driftCoeffs[s].indices) {
					assertEquals(
						java.lang.Double.doubleToRawLongBits(ref.driftCoeffs[s][k]),
						java.lang.Double.doubleToRawLongBits(got.driftCoeffs[s][k]),
						"$tag driftCoeffs[$s][$k]",
					)
				}
			}
		}

		val savedPar = CalibV34Parallel.parallelEnabled
		val savedKt = CalibV34BodySolver.ktCacheEnabled
		try {
			CalibV34Parallel.parallelEnabled = false
			CalibV34BodySolver.ktCacheEnabled = false
			val ref1tNoKt = solveOnce()

			CalibV34Parallel.parallelEnabled = false
			CalibV34BodySolver.ktCacheEnabled = true
			val got1tKt = solveOnce()
			assertBodyBitExact("1T_ktCache_vs_fallback", ref1tNoKt, got1tKt)

			CalibV34Parallel.parallelEnabled = true
			CalibV34BodySolver.ktCacheEnabled = true
			for (rep in 1..3) {
				val gotPar = solveOnce()
				assertBodyBitExact("parallel_rep$rep", ref1tNoKt, gotPar)
			}
		} finally {
			CalibV34Parallel.parallelEnabled = savedPar
			CalibV34BodySolver.ktCacheEnabled = savedKt
		}
	}

	private fun runGoldenCaseAndAssert(
		caseId: String,
		exportChannels: Boolean,
		checkHessian: Boolean,
	): CalibV34BodyResult {
		val caseDir = File(CalibV34GoldenCase.GOLDEN_ROOT, caseId)
		assumeTrue(caseDir.isDirectory, "Golden fixture missing: $caseId")
		val inp = loadGoldenR8Inputs(caseId)
		val gc = inp.gc

		val res = CalibV34BodySolver.runBodyLegsSolve(
			precond = inp.precond,
			polarity = inp.polarity,
			regimes = inp.regimes,
			balance = inp.balance,
			coarse = inp.coarse,
			bodyBand = inp.bodyBand,
			config = inp.config,
			segmentMask = CalibV34SegmentMask(),
			initState = null,
			exportChannelResiduals = exportChannels,
		)

		val prefix = "r8_pre"
		val expPsi0RDeg = gc.dbl("$prefix.psi0_R_deg")
		val gotPsi0RDeg = -IkMath.wrapRad(res.psiBody0Rad) * IkDefaults.RAD_TO_DEG
		assertEquals(expPsi0RDeg, gotPsi0RDeg, 0.10, "$caseId psi0_R_deg")

		val expAncRDeg = gc.dbl("$prefix.ancR_deg")
		val gotAncRDeg = IkMath.wrapDeg(
			(inp.regimes.hmdYawStandRad - res.psiBody0Rad) * IkDefaults.RAD_TO_DEG,
		)
		assertEquals(expAncRDeg, gotAncRDeg, 0.10, "$caseId ancR_deg")

		assertEquals(gc.bool("$prefix.hc_yaw_obs"), res.hcYawObs, "$caseId hc_yaw_obs")
		assertEquals(gc.str("$prefix.drift_model_effective"), res.driftMode, "$caseId driftMode")
		assertEquals(gc.dbl("$prefix.raw_y_floor_m"), res.rawYFloorM, 1e-3, "$caseId raw_y_floor_m")
		assertEquals(gc.dbl("$prefix.y_floor_m"), res.yFloorM, 1e-3, "$caseId y_floor_m")
		val lbLocks = res.lowerBodyLocks
		if (lbLocks != null && lbLocks.hipsWidthLocked && lbLocks.hipsWidthM.isFinite() && inp.config.calibratedBonesM == null) {
			assertTrue(abs(res.bonesM[BONE_HIPS_WIDTH] - lbLocks.hipsWidthM) * 1000.0 <= 1e-12, "$caseId hipsWidth lock preservation")
		}
		if (lbLocks != null && lbLocks.upperLegLocked && lbLocks.upperLegM.isFinite() && inp.config.calibratedBonesM == null) {
			assertTrue(abs(res.bonesM[BONE_UPPER_LEG] - lbLocks.upperLegM) * 1000.0 <= 1e-12, "$caseId upperLeg lock preservation")
		}
		if (lbLocks != null && lbLocks.lowerLegLocked && lbLocks.lowerLegRotM.isFinite() && inp.config.calibratedBonesM == null) {
			val lTiGot = res.bonesM[BONE_LOWER_LEG] - res.hAnkM
			assertTrue(abs(lTiGot - lbLocks.lowerLegRotM) * 1000.0 <= 1e-12, "$caseId lowerLegRot lock preservation")
		}
		if (exportChannels) {
			for ((nm, ch) in res.channelResiduals) {
				if (nm.startsWith("SVF_")) {
					assertTrue(ch.driveMps2 != null && ch.driveMps2!!.size == ch.nSamples, "$caseId $nm missing driveMps2")
				}
			}
		}

		for (s in res.activeImus) {
			val nm = IMU_NAMES[s]
			val expPhi = gc.dbl("$prefix.imu.$nm.phi_rad")
			val expDy = gc.dbl("$prefix.imu.$nm.dy_rad")
			val dPhiDeg = abs(IkMath.wrapRad(res.phiRad[s] - expPhi)) * IkDefaults.RAD_TO_DEG
			val dDyDeg = abs(IkMath.wrapRad(res.dyRad[s] - expDy)) * IkDefaults.RAD_TO_DEG
			assertTrue(dPhiDeg < 0.15, "$caseId $nm phi diff=$dPhiDeg deg")
			assertTrue(dDyDeg < 0.15, "$caseId $nm dy diff=$dDyDeg deg")
		}

		if (inp.config.calibratedBonesM == null) {
			val bonePairs = arrayOf(
				BONE_HEAD to "headShift",
				BONE_NECK to "neckLength",
				BONE_UPPER_CHEST to "upperChestLength",
				BONE_CHEST to "chestLength",
				BONE_WAIST to "waistLength",
				BONE_HIP to "hipLength",
				BONE_HIPS_WIDTH to "hipsWidth",
				BONE_UPPER_LEG to "upperLegLength",
				BONE_LOWER_LEG to "lowerLegLength",
			)
			for ((bIdx, key) in bonePairs) {
				val expM = gc.dbl("$prefix.bones_m.$key")
				val dMm = abs(res.bonesM[bIdx] - expM) * 1000.0
				assertTrue(dMm < 1.0, "$caseId bone $key diff=$dMm mm")
			}
		}

		if (checkHessian) {
			val bh = CalibV34BodySolver.computeBodyHessianForR12(
				precond = inp.precond,
				polarity = inp.polarity,
				regimes = inp.regimes,
				balance = inp.balance,
				coarse = inp.coarse,
				bodyBand = inp.bodyBand,
				config = inp.config,
				segmentMask = CalibV34SegmentMask(),
				r8 = res,
			)
			assertTrue(bh.nParams > 0)
			assertTrue(bh.s2Eff.isFinite() && bh.s2Eff >= 1.0)
			// Verify gauge nullspace [-1 on psi0, +1 on dy_i] has ~0 curvature in hDynOnly
			val v = DoubleArray(bh.nParams)
			v[bh.psi0Idx] = -1.0
			for (s in bh.activeImus) v[bh.dyColByImu[s]] = 1.0
			var quad = 0.0
			for (a in 0 until bh.nParams) {
				if (v[a] == 0.0) continue
				for (b in 0 until bh.nParams) {
					if (v[b] == 0.0) continue
					quad += v[a] * bh.hDynOnly[a * bh.nParams + b] * v[b]
				}
			}
			assertTrue(abs(quad) < 1e-6, "$caseId hDynOnly gauge nullspace curvature=$quad")
		}

		return res
	}

	private fun loadGoldenR8Inputs(caseId: String): GoldenR8Inputs {
		val gc = CalibV34GoldenCase.open(caseId)
		val nGrid = gc.int("input.n_grid")
		val dtS = gc.dbl("r6.dt_s")
		val durS = gc.dbl("input.duration_s")
		val isHr2 = gc.str("input.format") == "SLIMEHR2"

		// 1. Precond (geom 100 Hz)
		val preSensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val q4 = DoubleArray(4)
		val m9 = DoubleArray(9)
		for (sIdx in 0 until NUM_SENSORS) {
			val nm = SENSOR_NAMES[sIdx]
			val rKey = "r1_r4.geom.$nm.R_so3"
			if (!gc.hasArray(rKey)) continue
			val rArr = gc.readF64(rKey)
			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			for (i in 0 until nGrid) {
				System.arraycopy(rArr, i * 9, m9, 0, 9)
				IkMath.mat3ToQuatInto(m9, 0, q4, 0)
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
			}
			val isOpt = isOptical(sIdx)
			val vArr = gc.readF64(if (isOpt) "r1_r4.geom.$nm.pos_xyz_m" else "r1_r4.geom.$nm.lin_acc")
			val vx = FloatArray(nGrid) { vArr[it * 3].toFloat() }
			val vy = FloatArray(nGrid) { vArr[it * 3 + 1].toFloat() }
			val vz = FloatArray(nGrid) { vArr[it * 3 + 2].toFloat() }
			val omArr = gc.readF64("r1_r4.geom.$nm.omega_mag_dps")
			val om = FloatArray(nGrid) { omArr[it].toFloat() }
			val ck = gc.readBool("r1_r4.geom.$nm.chunk_ok")
			val ob = gc.readBool("r1_r4.geom.$nm.observed_mask")
			val br = gc.readBool("r1_r4.geom.$nm.bridged_mask")
			val ds = gc.readBool("r1_r4.geom.$nm.discarded_mask")
			val dk = gc.readBool("r1_r4.geom.$nm.deriv_observed_mask")
			val flags = ByteArray(nGrid) { i ->
				var f = 0
				if (ck[i]) f = f or FLAG_CHUNK_OK
				if (ob[i]) f = f or FLAG_OBSERVED
				if (br[i]) f = f or FLAG_BRIDGED
				if (ds[i]) f = f or FLAG_DISCARDED
				if (dk[i]) f = f or FLAG_DERIV_OBS
				f.toByte()
			}
			preSensors[sIdx] = CalibV34PrecondSensor(
				sensorIdx = sIdx,
				isOptical = isOpt,
				hasAcceleration = !isOpt,
				present = true,
				nGrid = nGrid,
				qx = qx, qy = qy, qz = qz, qw = qw,
				vx = vx, vy = vy, vz = vz,
				omegaMagDps = om,
				flags = flags,
				bqFlags = null,
			)
		}
		val optTau = DoubleArray(CalibV34Contracts.NUM_OPT)
		gc.strOrNull("input.openvr_tau.HEAD")?.toDoubleOrNull()?.let { optTau[CalibV34Contracts.OPT_HEAD] = it }
		gc.strOrNull("input.openvr_tau.L_CTRL")?.toDoubleOrNull()?.let { optTau[CalibV34Contracts.OPT_L_CTRL] = it }
		gc.strOrNull("input.openvr_tau.R_CTRL")?.toDoubleOrNull()?.let { optTau[CalibV34Contracts.OPT_R_CTRL] = it }
		val precond = CalibV34PrecondResult(
			recordingId = caseId,
			isSlimeHr2 = isHr2,
			nRaw = gc.int("input.n_raw"),
			nGrid = nGrid,
			durationS = durS,
			nativeHzMedian = gc.dbl("input.native_hz_median"),
			sensors = preSensors,
			opticalTauBySlotS = optTau,
		)

		// 2. Body 3.5 Hz band (lin_acc + K = d2(R_lin)/dt2)
		val bodySensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		for (sIdx in 0 until NUM_SENSORS) {
			val nm = SENSOR_NAMES[sIdx]
			val rKey = "r1_r4.body_3_5hz.$nm.R_lin"
			if (!gc.hasArray(rKey)) continue
			val rLin = gc.readF64(rKey)
			val acc = gc.readF64("r1_r4.body_3_5hz.$nm.lin_acc")
			val ck = gc.readBool("r1_r4.body_3_5hz.$nm.chunk_ok")
			val ob = gc.readBool("r1_r4.body_3_5hz.$nm.observed_mask")
			val dk = gc.readBool("r1_r4.body_3_5hz.$nm.deriv_observed_mask")
			val ax = FloatArray(nGrid) { acc[it * 3].toFloat() }
			val ay = FloatArray(nGrid) { acc[it * 3 + 1].toFloat() }
			val az = FloatArray(nGrid) { acc[it * 3 + 2].toFloat() }
			val flags = ByteArray(nGrid) { i ->
				var f = 0
				if (ck[i]) f = f or FLAG_CHUNK_OK
				if (ob[i]) f = f or FLAG_OBSERVED
				if (dk[i]) f = f or FLAG_DERIV_OBS
				f.toByte()
			}
			val kMat = computeD2UniformChunked(rLin, ck, nGrid, dtS)
			bodySensors[sIdx] = CalibV34BandSensor(
				sensorIdx = sIdx,
				band = BAND_BODY_3_5HZ,
				nGrid = nGrid,
				ax = ax,
				ay = ay,
				az = az,
				flags = flags,
				k = kMat,
			)
		}
		val bodyBand = CalibV34BandCopy(BAND_BODY_3_5HZ, nGrid, bodySensors)

		// 3. Polarity
		val opIdx = IntArray(NUM_IMU)
		val opDet = IntArray(NUM_IMU) { 1 }
		val flipped = BooleanArray(NUM_IMU)
		val quarantined = BooleanArray(NUM_IMU)
		val r2Best = DoubleArray(NUM_IMU)
		val r2Id = DoubleArray(NUM_IMU)
		val margin = DoubleArray(NUM_IMU)
		for (i in 0 until NUM_IMU) {
			val nm = IMU_NAMES[i]
			if (gc.strOrNull("r4.$nm.op_idx") == null) continue
			opIdx[i] = gc.int("r4.$nm.op_idx")
			opDet[i] = gc.int("r4.$nm.op_det")
			flipped[i] = gc.bool("r4.$nm.flipped")
			quarantined[i] = gc.bool("r4.$nm.quarantined")
			r2Best[i] = gc.dbl("r4.$nm.r2_best")
			r2Id[i] = gc.dbl("r4.$nm.r2_identity")
			margin[i] = gc.dbl("r4.$nm.margin")
		}
		val polarity = CalibV34PolarityResult(opIdx, opDet, flipped, quarantined, r2Best, r2Id, margin)

		// 4. Regimes
		val rStand = Array(NUM_IMU) { i ->
			val nm = IMU_NAMES[i]
			if (gc.strOrNull("r5.R_stand.$nm") != null) gc.dblList("r5.R_stand.$nm") else IkMath.identityMat3()
		}
		val vXz = computeHeadVxzMps(precond.sensors[S_HEAD]!!, dtS)
		val usedFallbackClean = gc.strOrNull("r5.stand_anchor_clean.used_fallback")?.toBoolean() ?: false
		val useCleanAnchor = gc.strOrNull("r5.stand_anchor_clean.i0") != null && !usedFallbackClean
		val i0Clean = if (useCleanAnchor) gc.int("r5.stand_anchor_clean.i0") else gc.int("r5.stand_anchor.i0")
		val yawClean = if (useCleanAnchor) {
			gc.strOrNull("r5.stand_anchor_clean.hmd_yaw_stand_rad")?.toDoubleOrNull() ?: gc.dbl("r5.stand_anchor.hmd_yaw_stand_rad")
		} else {
			gc.dbl("r5.stand_anchor.hmd_yaw_stand_rad")
		}
		val yStandClean = if (useCleanAnchor) {
			gc.strOrNull("r5.stand_anchor_clean.y_stand_hmd_m")?.toDoubleOrNull() ?: gc.dbl("r5.stand_anchor.y_stand_hmd_m")
		} else {
			gc.dbl("r5.stand_anchor.y_stand_hmd_m")
		}
		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = gc.int("r5.stand_anchor.i0"),
			hmdYawStandRad = gc.dbl("r5.stand_anchor.hmd_yaw_stand_rad"),
			yStandM = gc.dbl("r5.stand_anchor.y_stand_hmd_m"),
			heightScaleM = max(gc.dbl("r5.stand_anchor.y_high_m"), 0.8),
			standMask = gc.readBool("r5.stand_mask"),
			rStand = rStand,
			bodyStillW = toFloatArray(gc.readF64("r5.body_still_w")),
			nonSeatedW = toFloatArray(gc.readF64("r5.non_seated_w")),
			plantedLW = toFloatArray(gc.readF64("r5.planted_L_w")),
			plantedRW = toFloatArray(gc.readF64("r5.planted_R_w")),
			walkSwingW = toFloatArray(gc.readF64("r5.walk_swing_w")),
			bendExcW = toFloatArray(gc.readF64("r5.bend_exc_w")),
			dropFrac = toFloatArray(gc.readF64("r5.drop_frac")),
			vXzMps = vXz,
			thighLCos = FloatArray(nGrid) { 1f },
			thighRCos = FloatArray(nGrid) { 1f },
			standAnchorCleanIdx = i0Clean,
			standAnchorCleanUsedFallback = usedFallbackClean,
			hmdYawStandCleanRad = yawClean,
			yStandCleanM = yStandClean,
			nonSeatedCleanW = if (gc.hasArray("r5.clean.non_seated_clean_w")) toFloatArray(gc.readF64("r5.clean.non_seated_clean_w")) else null,
			bodyStillCleanW = if (gc.hasArray("r5.clean.body_still_clean_w")) toFloatArray(gc.readF64("r5.clean.body_still_clean_w")) else null,
			quietStandCleanW = if (gc.hasArray("r5.clean.quiet_stand_clean_w")) toFloatArray(gc.readF64("r5.clean.quiet_stand_clean_w")) else null,
			bendExcCleanW = if (gc.hasArray("r5.clean.bend_exc_clean_w")) toFloatArray(gc.readF64("r5.clean.bend_exc_clean_w")) else null,
			chestSagGuardCleanW = if (gc.hasArray("r5.clean.chest_sag_guard_clean_w")) toFloatArray(gc.readF64("r5.clean.chest_sag_guard_clean_w")) else null,
			walkMotionW = if (gc.hasArray("r5.clean.walk_motion_w")) toFloatArray(gc.readF64("r5.clean.walk_motion_w")) else null,
			walkMotionValid = if (gc.hasArray("r5.clean.walk_motion_valid")) gc.readBool("r5.clean.walk_motion_valid") else null,
			pivotValidL = if (gc.hasArray("r5.clean.pivot_valid_L")) gc.readBool("r5.clean.pivot_valid_L") else null,
			pivotValidR = if (gc.hasArray("r5.clean.pivot_valid_R")) gc.readBool("r5.clean.pivot_valid_R") else null,
		)

		// 5. Balance (R6)
		val bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) }
		for (b in intArrayOf(BAND_GEOM, BAND_BODY_3_5HZ, BAND_ARM_1_5HZ, BAND_STRAP_4_2HZ)) {
			val bNm = BAND_NAMES[b]
			for (sIdx in 0 until NUM_SENSORS) {
				val sNm = SENSOR_NAMES[sIdx]
				val obsKey = "r6.band.$bNm.$sNm.obs_ok"
				if (!gc.hasArray(obsKey)) continue
				val flt = gc.readBool("r6.band.$bNm.$sNm.filt_ok")
				val obs = gc.readBool(obsKey)
				val drv = gc.readBool("r6.band.$bNm.$sNm.deriv_ok")
				bandMasks[b][sIdx] = ByteArray(nGrid) { i ->
					var f = 0
					if (flt[i]) f = f or FLAG_FILT_OK
					if (obs[i]) f = f or FLAG_OBSERVED
					if (drv[i]) f = f or FLAG_DERIV_OBS
					f.toByte()
				}
			}
		}
		val subs = Array(NUM_SUBSYS) { s ->
			val sNm = SUBSYS_NAMES[s]
			val avail = gc.bool("r6.sub.$sNm.available")
			val wBal = if (gc.hasArray("r6.sub.$sNm.w_bal")) toFloatArray(gc.readF64("r6.sub.$sNm.w_bal")) else FloatArray(nGrid)
			CalibV34SubsysBalance(
				available = avail,
				nValid = gc.int("r6.sub.$sNm.n_valid"),
				sumWS = gc.dbl("r6.sub.$sNm.sum_w_s"),
				nEff = gc.dbl("r6.sub.$sNm.n_eff"),
				wBal = wBal,
			)
		}
		val balance = CalibV34BalanceResult(nGrid, dtS, bandMasks, emptyMap(), subs)

		// 6. Coarse (R7)
		val phiInit = DoubleArray(NUM_IMU) { i ->
			val key = "r7.phi_rad.${IMU_NAMES[i]}"
			if (gc.strOrNull(key) != null) gc.dbl(key) else 0.0
		}
		val coarse = CalibV34CoarseResult(
			psiBody0Rad = gc.dbl("r7.psi0_rad"),
			phiInitRad = phiInit,
			top2AltPhiRad = DoubleArray(NUM_IMU),
			hasTop2Alt = BooleanArray(NUM_IMU),
			globalExcited = gc.bool("r7.global_excited"),
			travelM = gc.dbl("r7.travel_m"),
			turnDeg = gc.dbl("r7.turn_deg"),
			localS2sObs = gc.bool("r7.all_local_ok"),
			globalRoomYawObs = gc.bool("r7.global_excited"),
			standAgreeDeg = gc.dbl("r7.stand_diff_deg"),
		)

		// 7. Config (FTS vs Auto-Mount)
		val isAm = gc.str("input.mode") == "am"
		val config = if (isAm) {
			val calBones = DoubleArray(NUM_BONES)
			calBones[BONE_HEAD] = gc.dbl("r8_pre.bones_m.headShift")
			calBones[BONE_NECK] = gc.dbl("r8_pre.bones_m.neckLength")
			calBones[BONE_UPPER_CHEST] = gc.dbl("r8_pre.bones_m.upperChestLength")
			calBones[BONE_CHEST] = gc.dbl("r8_pre.bones_m.chestLength")
			calBones[BONE_WAIST] = gc.dbl("r8_pre.bones_m.waistLength")
			calBones[BONE_HIP] = gc.dbl("r8_pre.bones_m.hipLength")
			calBones[BONE_UPPER_LEG] = gc.dbl("r8_pre.bones_m.upperLegLength")
			calBones[BONE_LOWER_LEG] = gc.dbl("r8_pre.bones_m.lowerLegLength")
			calBones[BONE_HIPS_WIDTH] = gc.dbl("r8_pre.bones_m.hipsWidth")
			calBones[BONE_SHOULDERS_WIDTH] = gc.dbl("r8_pre.bones_m.shouldersWidth")
			calBones[BONE_SHOULDERS_DISTANCE] = gc.dbl("r8_pre.bones_m.shouldersDistance")
			calBones[BONE_UPPER_ARM] = gc.dbl("r8_pre.bones_m.upperArmLength")
			calBones[BONE_LOWER_ARM] = gc.dbl("r8_pre.bones_m.lowerArmLength")
			CalibV34Config(
				calibratedBonesM = calBones,
				calibratedFootShiftM = gc.dbl("r8_pre.bones_m.footShift"),
			)
		} else {
			CalibV34Config(calibratedBonesM = null)
		}

		return GoldenR8Inputs(gc, precond, polarity, regimes, balance, coarse, bodyBand, config)
	}

	private fun toFloatArray(src: DoubleArray): FloatArray = FloatArray(src.size) { src[it].toFloat() }

	private fun computeD2UniformChunked(rLin: DoubleArray, ck: BooleanArray, n: Int, dt: Double): Array<FloatArray> {
		val kOut = Array(9) { FloatArray(n) }
		val invDt2 = 1.0 / (dt * dt)
		var i = 0
		while (i < n) {
			if (!ck[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ck[i]) i++
			val e = i
			if (e - s < 3) continue
			for (c in 0 until 9) {
				val kc = kOut[c]
				for (t in s + 1 until e - 1) {
					val v = (rLin[(t + 1) * 9 + c] - 2.0 * rLin[t * 9 + c] + rLin[(t - 1) * 9 + c]) * invDt2
					kc[t] = v.toFloat()
				}
				kc[s] = kc[s + 1]
				kc[e - 1] = kc[e - 2]
			}
		}
		return kOut
	}

	private fun computeHeadVxzMps(head: CalibV34PrecondSensor, dtS: Double): FloatArray {
		val n = head.nGrid
		val gridHz = 1.0 / max(dtS, 1e-6)
		val fin = BooleanArray(n) { i ->
			CalibV34Contracts.hasFlag(head.flags, i, FLAG_OBSERVED) &&
				head.vx[i].isFinite() &&
				head.vy[i].isFinite() &&
				head.vz[i].isFinite()
		}
		val ckFin = BooleanArray(n) { i -> fin[i] && CalibV34Contracts.hasFlag(head.flags, i, FLAG_CHUNK_OK) }
		val dokFin = BooleanArray(n) { i -> fin[i] && CalibV34Contracts.hasFlag(head.flags, i, FLAG_DERIV_OBS) }
		val px = boxMean(DoubleArray(n) { if (fin[it]) head.vx[it].toDouble() else 0.0 }, fin, (0.15 * gridHz).roundToInt())
		val pz = boxMean(DoubleArray(n) { if (fin[it]) head.vz[it].toDouble() else 0.0 }, fin, (0.15 * gridHz).roundToInt())
		val vRaw = DoubleArray(n)
		val inv2Dt = 0.5 / dtS
		val invDt = 1.0 / dtS
		var i = 0
		while (i < n) {
			if (!ckFin[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ckFin[i]) i++
			val e = i
			val len = e - s
			if (len == 2) {
				val v = hypot((px[s + 1] - px[s]) * invDt, (pz[s + 1] - pz[s]) * invDt)
				vRaw[s] = v
				vRaw[s + 1] = v
			} else if (len >= 3) {
				for (t in s + 1 until e - 1) {
					vRaw[t] = hypot((px[t + 1] - px[t - 1]) * inv2Dt, (pz[t + 1] - pz[t - 1]) * inv2Dt)
				}
				vRaw[s] = hypot((px[s + 1] - px[s]) * invDt, (pz[s + 1] - pz[s]) * invDt)
				vRaw[e - 1] = hypot((px[e - 1] - px[e - 2]) * invDt, (pz[e - 1] - pz[e - 2]) * invDt)
			}
		}
		val sm = boxMean(vRaw, dokFin, (0.25 * gridHz).roundToInt())
		return FloatArray(n) { sm[it].toFloat() }
	}

	private fun boxMean(x: DoubleArray, mask: BooleanArray, wIn: Int): DoubleArray {
		val n = x.size
		val w = max(1, wIn)
		val out = DoubleArray(n)
		if (n == 0) return out
		val psX = DoubleArray(n + 1)
		val psM = DoubleArray(n + 1)
		for (i in 0 until n) {
			val ok = mask[i] && x[i].isFinite()
			psX[i + 1] = psX[i] + if (ok) x[i] else 0.0
			psM[i + 1] = psM[i] + if (ok) 1.0 else 0.0
		}
		val half = w / 2
		val x0 = if (mask[0] && x[0].isFinite()) x[0] else 0.0
		val m0 = if (mask[0] && x[0].isFinite()) 1.0 else 0.0
		val xL = if (mask[n - 1] && x[n - 1].isFinite()) x[n - 1] else 0.0
		val mL = if (mask[n - 1] && x[n - 1].isFinite()) 1.0 else 0.0
		val invW = 1.0 / w.toDouble()
		val minDen = 0.20 / max(1.0, w.toDouble())
		for (i in 0 until n) {
			val lo = i - half
			val hi = lo + w - 1
			var sx = 0.0
			var sm = 0.0
			if (lo < 0) {
				sx += (-lo) * x0
				sm += (-lo) * m0
			}
			if (hi >= n) {
				sx += (hi - n + 1) * xL
				sm += (hi - n + 1) * mL
			}
			val a = max(0, lo)
			val b = min(n - 1, hi)
			if (a <= b) {
				sx += psX[b + 1] - psX[a]
				sm += psM[b + 1] - psM[a]
			}
			val den = sm * invW
			if (den > minDen) out[i] = (sx * invW) / max(den, 1e-12)
		}
		return out
	}
}

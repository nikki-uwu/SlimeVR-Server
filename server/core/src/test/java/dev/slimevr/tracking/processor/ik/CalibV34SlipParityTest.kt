package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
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
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_FILT_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BANDS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SUBSYS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuByName
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.isOptical
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin

/**
 * Isolated Brick 4B (Stage R10) parity & synthetic control test suite.
 *
 * Loads frozen Python v3.4 `r1_r4.geom.*`, `r1_r4.body_3_5hz.*`, `r5.*`, `r6.*`,
 * and `r8_pre.*` directly from [CalibV34GoldenCase] with `doResolve = false` so
 * R10 is verified independently of R8/R9 solver execution.
 */
class CalibV34SlipParityTest {

	private class GoldenR10Bundle(
		val precond: CalibV34PrecondResult,
		val polarity: CalibV34PolarityResult,
		val regimes: CalibV34RegimesResult,
		val balance: CalibV34BalanceResult,
		val coarse: CalibV34CoarseResult,
		val bodyBand: CalibV34BandCopy,
		val armBand: CalibV34BandCopy?,
		val r8: CalibV34BodyResult,
		val r9: CalibV34ArmsResult,
		val config: CalibV34Config,
	)

	@Test
	fun testChi2CritNormMatchesScipy() {
		val dfs = intArrayOf(1, 3, 10, 50, 500)
		// Exact scipy.stats.chi2.ppf(0.999, df) / df
		val expected = doubleArrayOf(
			10.827566170662733,
			5.422078732079377,
			2.9588298445074424,
			1.7332163038080635,
			1.2068920115903552,
		)
		for (i in dfs.indices) {
			val got = CalibV34SlipReject.chi2CritNorm(dfs[i].toDouble(), 0.999)
			assertEquals(
				expected[i],
				got,
				1e-8,
				"chi2CritNorm(df=${dfs[i]}, p=0.999) mismatch: got=$got expected=${expected[i]}",
			)
		}
		// Exact analytical identity for df = 2: chi2.ppf(p, 2) / 2 = -ln(1 - p)
		val probs = doubleArrayOf(0.5, 0.95, 0.99, 0.999)
		for (p in probs) {
			val got = CalibV34SlipReject.chi2CritNorm(2.0, p)
			val exact = -ln(1.0 - p)
			assertEquals(exact, got, 1e-10, "chi2CritNorm(df=2, p=$p) mismatch")
		}
	}

	@Test
	fun testUser1_134508_fts_CatchesRthGpcbSlipAndIsolatesRightLeg() {
		val bundle = loadGoldenBundle("user1_134508_fts")
		val gc = CalibV34GoldenCase.open("user1_134508_fts")
		val res = CalibV34SlipReject.runBadSegmentReject(
			precond = bundle.precond,
			polarity = bundle.polarity,
			regimes = bundle.regimes,
			balance = bundle.balance,
			coarse = bundle.coarse,
			bodyBand = bundle.bodyBand,
			armBand = bundle.armBand,
			r8 = bundle.r8,
			r9 = bundle.r9,
			config = bundle.config,
			doResolve = false,
		)

		assertFalse(res.resolvedR8)
		assertFalse(res.resolvedR9)

		// Exact v4.1 R_TH Squat #1 g_pcb tilt slip
		assertEquals(gc.int("r10.n_gpcb_slips"), res.gpcbSlips.size, "Expected golden g_pcb slip count on user1_134508_fts")
		val sl = res.gpcbSlips[0]
		assertEquals("gpcb_tilt", sl.kind)
		assertEquals(IMU_R_TH, sl.imuSlot, "Expected g_pcb slip on R_TH")
		assertEquals("pre", sl.maskSide, "Expected mask_side = 'pre' opposite stand anchor")
		assertEquals(gc.dbl("r10.slip.0.time_s"), sl.splitTimeS, 0.05, "Expected splitTimeS ~ 32.5 s")
		assertEquals(gc.dbl("r10.slip.0.step_deg"), sl.stepDeg, 0.08, "Expected stepDeg ~ 11.41 deg")
		assertEquals(gc.dbl("r10.slip.0.snr"), sl.snrOrGlr, 0.08, "Expected snr ~ 11.63")
		assertTrue(sl.maskKeys.contains("LEG_R"), "maskKeys must include LEG_R")
		assertTrue(sl.maskKeys.contains("KNEE_R"), "maskKeys must include KNEE_R")

		// Zero false SVF yaw slips, bursts, vertical warps, or end-of-capture stale warnings
		var svfSlipCount = 0
		for (ev in res.cusumSlips) {
			if (ev.kind == "svf_yaw") svfSlipCount++
		}
		assertEquals(0, svfSlipCount, "Expected 0 false SVF yaw slips on user1_134508_fts")
		assertEquals(0, res.gpcbBursts.size, "Expected 0 g_pcb bursts on user1_134508_fts")
		assertEquals(0, res.verticalHmdWarps.size, "Expected 0 vertical HMD warps on user1_134508_fts")
		assertTrue(res.slipWarnings.isEmpty(), "Expected 0 slip warnings on user1_134508_fts")
		assertFalse(res.attachmentStaleAtEnd.any { it }, "Expected no stale attachments at end")

		// Channel-isolated masking + universal REFERENCE_R_TH stand-lock mask
		val legR = res.segmentMask.get("LEG_R")
		val kneeR = res.segmentMask.get("KNEE_R")
		val refRth = res.segmentMask.get("REFERENCE_R_TH")
		val svfHipRth = res.segmentMask.get("SVF_HIP_R_TH")
		val svfRthRsh = res.segmentMask.get("SVF_R_TH_R_SH")
		assertNotNull(legR, "LEG_R mask must be present")
		assertNotNull(kneeR, "KNEE_R mask must be present")
		assertNotNull(refRth, "REFERENCE_R_TH mask must be present")
		assertNotNull(svfHipRth, "SVF_HIP_R_TH mask must be present")
		assertNotNull(svfRthRsh, "SVF_R_TH_R_SH mask must be present")

		assertEquals(3250, countFalse(legR!!), "LEG_R false_count must match golden 3250")
		assertEquals(3250, countFalse(kneeR!!), "KNEE_R false_count must match golden 3250")
		assertEquals(3250, countFalse(refRth!!), "REFERENCE_R_TH false_count must match golden 3250")
		assertTrue(
			countFalse(svfHipRth!!) >= 3250,
			"SVF_HIP_R_TH false_count must include pre-slip frames (>= 3250), got ${countFalse(svfHipRth)}",
		)
		assertTrue(
			countFalse(svfRthRsh!!) >= 3250,
			"SVF_R_TH_R_SH false_count must include pre-slip frames (>= 3250), got ${countFalse(svfRthRsh)}",
		)

		assertNull(res.segmentMask.get("LEG_L"), "LEG_L must remain 100% unmasked")
		assertNull(res.segmentMask.get("KNEE_L"), "KNEE_L must remain 100% unmasked")
		assertNull(res.segmentMask.get("R_TH"), "NEVER set raw sensor key R_TH in segmentMask")
	}

	@Test
	fun testCleanControlsHaveZeroFalseSlips() {
		val cleanCases = arrayOf(
			"005400_0_32s_am",
			"005400_fts",
			"005400_fts_tau",
			"042358_fts",
			"051622_am",
			"072519_am",
		)
		for (caseId in cleanCases) {
			val bundle = loadGoldenBundle(caseId)
			val res = CalibV34SlipReject.runBadSegmentReject(
				precond = bundle.precond,
				polarity = bundle.polarity,
				regimes = bundle.regimes,
				balance = bundle.balance,
				coarse = bundle.coarse,
				bodyBand = bundle.bodyBand,
				armBand = bundle.armBand,
				r8 = bundle.r8,
				r9 = bundle.r9,
				config = bundle.config,
				doResolve = false,
			)
			assertEquals(0, res.gpcbSlips.size, "$caseId must have 0 false g_pcb slips")
			assertEquals(0, res.gpcbBursts.size, "$caseId must have 0 false g_pcb bursts")
			assertEquals(0, res.magSteps.size, "$caseId must have 0 false mag steps")
			assertEquals(0, res.verticalHmdWarps.size, "$caseId must have 0 false vertical HMD warps")
			assertTrue(res.slipWarnings.isEmpty(), "$caseId must have 0 slip warnings")
			assertFalse(res.attachmentStaleAtEnd.any { it }, "$caseId must have no stale attachments")
			var svfCnt = 0
			for (ev in res.cusumSlips) {
				if (ev.kind == "svf_yaw") svfCnt++
			}
			assertEquals(0, svfCnt, "$caseId must have 0 false SVF slips")
			assertEquals(0, res.cusumSlips.size, "$caseId must have 0 total cusum/mag slips")
			assertEquals(0, res.rejectedBouts.size, "$caseId must have 0 false bout rejections")
			assertTrue(res.segmentMask.isEmpty(), "$caseId must keep segmentMask empty")
		}
	}

	@Test
	fun test225949_am_GoldenManifestAndZeroFalseWalkingRejections() {
		val gc = CalibV34GoldenCase.open("225949_am")
		assertEquals(0, gc.int("r10.n_rejected_bouts"))
		assertEquals(0, gc.int("r10.n_cusum_slips"))
		assertEquals(0, gc.int("r10.n_gpcb_slips"))
		assertEquals(0, gc.int("r10.n_gpcb_bursts"))
		assertEquals(0, gc.int("r10.n_mag_steps"))
		assertEquals(0, gc.int("r10.n_vertical_hmd_warps"))
		assertFalse(gc.bool("r10.r8_mask_triggered"))
		assertFalse(gc.bool("r10.r9_mask_triggered"))
		assertEquals("", gc.str("r10.attachment_stale_at_end"))
		assertEquals("", gc.str("r10.slip_warnings"))

		// Verify synthetic high-energy walking bout with driveMps2 yields 0 false rejections
		// (matching v4.1 225949_am fix), while null driveMps2 keeps backward-compat scaling = 1.0.
		val nGrid = 4600
		val bundle = buildSyntheticBodyBundle(
			nGrid = nGrid,
			standAnchorIdx = 500,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val drivenChannels = LinkedHashMap<String, CalibV34ChannelResidual>()
		for ((name, ch) in bundle.r8.channelResiduals) {
			val res = ch.res.copyOf()
			val drv = FloatArray(ch.nSamples) { 0.05f }
			if (name == "SVF_HIP_L_TH" || name == "SVF_HIP_R_TH") {
				for (t in 2000 until 3200) {
					val tS = t * DT_GRID
					res[t * 3] = (4.5 * sin(5.3 * tS)).toFloat()
					res[t * 3 + 2] = (4.5 * cos(6.1 * tS)).toFloat()
					drv[t] = 4.5f
				}
			}
			drivenChannels[name] = CalibV34ChannelResidual(
				ch.name,
				ch.nSamples,
				ch.dim,
				ch.timeIdx,
				res,
				ch.weight,
				drv,
			)
		}
		val r8Driven = copyBodyWithChannels(bundle.r8, drivenChannels)
		val resDriven = CalibV34SlipReject.runBadSegmentReject(
			precond = bundle.precond,
			polarity = bundle.polarity,
			regimes = bundle.regimes,
			balance = bundle.balance,
			coarse = bundle.coarse,
			bodyBand = bundle.bodyBand,
			armBand = null,
			r8 = r8Driven,
			r9 = bundle.r9,
			config = bundle.config,
			doResolve = false,
		)
		assertEquals(0, resDriven.rejectedBouts.size, "driveMps2-normalized walking bout must not reject")
		assertEquals(0, resDriven.magSteps.size, "driveMps2-normalized walking bout must not trigger mag_step")
		assertTrue(resDriven.segmentMask.isEmpty(), "driveMps2-normalized walking capture must keep empty mask")

		// Verify null driveMps2 fallback returns exact scale = 1.0
		val chNull = drivenChannels["SVF_HIP_L_TH"]!!
		val nullDrive = CalibV34ChannelResidual(
			chNull.name,
			chNull.nSamples,
			chNull.dim,
			chNull.timeIdx,
			chNull.res,
			chNull.weight,
			null,
		)
		assertEquals(1.0, CalibV34SlipReject.normalizeSvfRwScale("SVF_HIP_L_TH", nullDrive, 2500), 1e-12)
		val sc = CalibV34SlipReject.normalizeSvfRwScale("SVF_HIP_L_TH", chNull, 2500)
		assertTrue(sc > 0.0 && sc < 0.25, "High driveMps2=4.5 must attenuate SVF residual, got $sc")
	}

	@Test
	fun testResolveUniversalRefBad6TAnd7T() {
		val n = 100
		val allCh7T = mapOf(
			"SVF_HIP_L_TH" to dummyCh("SVF_HIP_L_TH"),
			"SVF_L_TH_L_SH" to dummyCh("SVF_L_TH_L_SH"),
			"R2_LEG_L" to dummyCh("R2_LEG_L"),
			"R3_FLOOR_L" to dummyCh("R3_FLOOR_L"),
			"R6_KNEE_L" to dummyCh("R6_KNEE_L"),
		)
		val maskScoped = mapOf(
			"SVF_HIP_L_TH" to BooleanArray(n) { it >= 30 },
			"SVF_L_TH_L_SH" to BooleanArray(n) { it >= 25 },
			"R2_LEG_L" to BooleanArray(n) { it >= 20 },
			"R3_FLOOR_L" to BooleanArray(n) { it >= 35 },
			"KNEE_L" to BooleanArray(n) { it >= 30 },
		)
		val bad = CalibV34SlipReject.resolveUniversalRefBad(IMU_L_TH, allCh7T, maskScoped, 10, n)
		assertNotNull(bad, "Scoped R2+R3+SVF+KNEE all masked at i0=10 must emit REFERENCE_L_TH bad mask")
		assertEquals(35, countTrue(bad!!), "Union of bad frames must span through max cut 35")

		// If R3_FLOOR_L is clean at i0=10, must NOT emit REFERENCE_L_TH
		val maskPartial = LinkedHashMap(maskScoped)
		maskPartial["R3_FLOOR_L"] = BooleanArray(n) { true }
		assertNull(CalibV34SlipReject.resolveUniversalRefBad(IMU_L_TH, allCh7T, maskPartial, 10, n))

		// 6T topology: WAIST has no active SVF channels -> must return null
		assertNull(CalibV34SlipReject.resolveUniversalRefBad(IMU_WAIST, allCh7T, maskScoped, 10, n))
	}

	@Test
	fun testResolveEndOfCaptureSlipsMarksStaleAndReanchors() {
		// Check 083107_am golden manifest contract for end-of-capture stale R_SH slip
		val gc = CalibV34GoldenCase.open("083107_am")
		assertEquals("R_SH:true", gc.str("r10.attachment_stale_at_end"))
		assertTrue(gc.str("r10.slip_warnings").contains("R_SH"))

		// Case 1: only 6.7 s clean post-slip (< 8.0 s) -> marks stale & emits warning
		val shortBundle = buildSyntheticBodyBundle(
			nGrid = 4000,
			standAnchorIdx = 500,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val shortSlips = listOf(
			CalibV34SlipEvent("gpcb_tilt", IMU_R_SH, 33.3, 14.6, 12.5, "post", arrayOf("SVF_R_TH_R_SH", "LEG_R", "KNEE_R")),
		)
		val staleShort = BooleanArray(NUM_IMU)
		val warnShort = ArrayList<String>()
		val outShort = CalibV34SlipReject.resolveEndOfCaptureSlips(
			shortBundle.precond,
			shortBundle.regimes,
			shortSlips,
			staleShort,
			warnShort,
		)
		assertTrue(staleShort[IMU_R_SH], "Short post-slip (< 8 s) must mark attachmentStaleAtEnd")
		assertEquals(1, warnShort.size)
		assertTrue(warnShort[0].contains("R_SH"))
		assertEquals("post", outShort[0].maskSide)

		// Case 2: >= 8 s clean, >= 2 s dynamic (bodyStillW < 0.7), >= 0.4 s calm stand -> re-anchors to "pre"
		val nGrid = 4000
		val longStill = FloatArray(nGrid) { i -> if (i in 2500 until 3200) 0.3f else 0.9f }
		val longAnchorScore = FloatArray(nGrid) { i -> if (longStill[i] >= 0.55f) 1.0f else 0.0f }
		val longRegimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = 500,
			hmdYawStandRad = 0.0,
			yStandM = 1.65,
			heightScaleM = 1.65,
			standMask = BooleanArray(nGrid) { true },
			rStand = shortBundle.regimes.rStand,
			bodyStillW = longStill,
			nonSeatedW = FloatArray(nGrid) { 1.0f },
			plantedLW = FloatArray(nGrid) { 1.0f },
			plantedRW = FloatArray(nGrid) { 1.0f },
			walkSwingW = FloatArray(nGrid),
			bendExcW = FloatArray(nGrid),
			dropFrac = FloatArray(nGrid),
			vXzMps = FloatArray(nGrid),
			thighLCos = FloatArray(nGrid) { 1.0f },
			thighRCos = FloatArray(nGrid) { 1.0f },
			anchorScoreTs = longAnchorScore,
		)
		val longSlips = listOf(
			CalibV34SlipEvent("gpcb_tilt", IMU_R_SH, 20.0, 14.6, 12.5, "post", arrayOf("SVF_R_TH_R_SH", "LEG_R", "KNEE_R")),
		)
		val staleLong = BooleanArray(NUM_IMU)
		val warnLong = ArrayList<String>()
		val outLong = CalibV34SlipReject.resolveEndOfCaptureSlips(
			shortBundle.precond,
			longRegimes,
			longSlips,
			staleLong,
			warnLong,
		)
		assertFalse(staleLong[IMU_R_SH], "Sufficient post-slip segment must not be stale")
		assertTrue(warnLong.isEmpty())
		assertEquals("pre", outLong[0].maskSide, "Post-slip with >= 8 s clean + dyn + stand must re-anchor to 'pre'")

		// Zero anchorScoreTs must keep the post-slip segment stale
		val noAnchorRegimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = 500,
			hmdYawStandRad = 0.0,
			yStandM = 1.65,
			heightScaleM = 1.65,
			standMask = BooleanArray(nGrid) { true },
			rStand = shortBundle.regimes.rStand,
			bodyStillW = longStill,
			nonSeatedW = FloatArray(nGrid) { 1.0f },
			plantedLW = FloatArray(nGrid) { 1.0f },
			plantedRW = FloatArray(nGrid) { 1.0f },
			walkSwingW = FloatArray(nGrid),
			bendExcW = FloatArray(nGrid),
			dropFrac = FloatArray(nGrid),
			vXzMps = FloatArray(nGrid),
			thighLCos = FloatArray(nGrid) { 1.0f },
			thighRCos = FloatArray(nGrid) { 1.0f },
			anchorScoreTs = FloatArray(nGrid) { 0.0f },
		)
		val staleNoAnchor = BooleanArray(NUM_IMU)
		val warnNoAnchor = ArrayList<String>()
		val outNoAnchor = CalibV34SlipReject.resolveEndOfCaptureSlips(
			shortBundle.precond,
			noAnchorRegimes,
			longSlips,
			staleNoAnchor,
			warnNoAnchor,
		)
		assertTrue(staleNoAnchor[IMU_R_SH], "Post-slip segment with zero anchorScoreTs must remain stale")
		assertEquals("post", outNoAnchor[0].maskSide, "Post-slip segment with zero anchorScoreTs must keep maskSide = 'post'")
	}

	@Test
	fun testDetectBodyGpcbBurstsAndGuardKinematicMaskBouts() {
		// Transient 15 deg tilt burst on R_TH from t=20..24 s while all other IMUs remain steady
		val bundle = buildSyntheticBodyBundle(
			nGrid = 6000,
			standAnchorIdx = 500,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val rthSens = bundle.precond.sensors[imuToSensor(IMU_R_TH)]!!
		val rBuf = DoubleArray(9)
		val qBuf = DoubleArray(4)
		rotXMat3(15.0 * PI / 180.0, rBuf)
		IkMath.mat3ToQuatInto(rBuf, 0, qBuf, 0)
		for (t in 2000 until 2400) {
			rthSens.qx[t] = qBuf[0].toFloat()
			rthSens.qy[t] = qBuf[1].toFloat()
			rthSens.qz[t] = qBuf[2].toFloat()
			rthSens.qw[t] = qBuf[3].toFloat()
		}
		val bursts = CalibV34SlipReject.detectBodyGpcbBursts(bundle.precond, bundle.regimes, bundle.r8)
		assertEquals(1, bursts.size, "Expected exactly 1 transient g_pcb leg burst")
		assertEquals("gpcb_leg_burst", bursts[0].kind)
		assertEquals(IMU_R_TH, bursts[0].imuSlot)
		assertEquals("window", bursts[0].maskSide)
		assertTrue(bursts[0].splitTimeS <= 20.5 && bursts[0].endTimeS >= 23.5)

		// guardKinematicMaskBouts must leave >= 2 clean bouts and >= 1 deep bout
		val gridBouts = IntArray(400) { it / 100 }
		val maxDrop = doubleArrayOf(0.0, 0.35, 0.0, 0.0)
		val allBad = BooleanArray(400) { true }
		val guarded = CalibV34SlipReject.guardKinematicMaskBouts(allBad, gridBouts, 4, maxDrop)
		var cleanBouts = 0
		var deepClean = false
		for (b in 0 until 4) {
			var c = 0
			for (i in 0 until 400) if (gridBouts[i] == b && !guarded[i]) c++
			if (c >= 25) {
				cleanBouts++
				if (maxDrop[b] >= 0.25) deepClean = true
			}
		}
		assertTrue(cleanBouts >= 2, "Must keep >= 2 clean bouts, got $cleanBouts")
		assertTrue(deepClean, "Must keep >= 1 deep bout clean")
	}

	@Test
	fun testDetectVerticalHmdWarpSynthetic() {
		val nGrid = 4000
		val bundle = buildSyntheticBodyBundle(
			nGrid = nGrid,
			standAnchorIdx = 500,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val headG = bundle.precond.sensors[S_HEAD]!!
		val headAPy = FloatArray(nGrid) { 1.65f }
		// Smooth 8 cm vertical Gaussian bump centered at t = 20.0 s (width 0.8 s)
		for (i in 0 until nGrid) {
			val tS = i * DT_GRID
			val d = (tS - 20.0) / 0.8
			val bump = (0.08 * kotlin.math.exp(-0.5 * d * d)).toFloat()
			headG.vy[i] = 1.65f + bump
			headAPy[i] = 1.65f + bump
		}
		val bandSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		bandSensors[S_HEAD] = CalibV34BandSensor(
			sensorIdx = S_HEAD,
			band = BAND_ARM_1_5HZ,
			nGrid = nGrid,
			ax = FloatArray(nGrid),
			ay = FloatArray(nGrid),
			az = FloatArray(nGrid),
			flags = headG.flags.copyOf(),
			py = headAPy,
		)
		val armBand = CalibV34BandCopy(BAND_ARM_1_5HZ, nGrid, bandSensors)
		val warps = CalibV34SlipReject.detectVerticalHmdWarps(
			bundle.precond,
			bundle.regimes,
			bundle.bodyBand,
			armBand,
			bundle.r8,
		)
		assertTrue(warps.isNotEmpty(), "Expected synthetic 8 cm vertical HMD warp to be detected")
		assertTrue(warps[0].kind.startsWith("vertical_hmd_warp_"))
		assertEquals("window", warps[0].maskSide)
		assertTrue(warps[0].maskKeys.contains("R3_FLOOR_L"))
		assertTrue(warps[0].maskKeys.contains("R3_FLOOR_R"))
		assertTrue(warps[0].maskKeys.contains("R1_HEAD"))
		assertTrue(warps[0].maskKeys.contains("SVF_HEAD_CHEST"))
		assertTrue(warps[0].splitTimeS <= 20.0 && warps[0].endTimeS >= 20.0)
	}

	@Test
	fun testSynthetic15DegYawSlipDetectedAndIsolated() {
		val bundle = buildSyntheticBodyBundle(
			nGrid = 8000,
			standAnchorIdx = 1000,
			rthYawSlipDeg = 15.0,
			rthYawSlipIdx = 4000,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val res = CalibV34SlipReject.runBadSegmentReject(
			precond = bundle.precond,
			polarity = bundle.polarity,
			regimes = bundle.regimes,
			balance = bundle.balance,
			coarse = bundle.coarse,
			bodyBand = bundle.bodyBand,
			armBand = null,
			r8 = bundle.r8,
			r9 = bundle.r9,
			config = bundle.config,
			doResolve = false,
		)

		assertEquals(0, res.gpcbSlips.size, "Pure yaw slip must not trigger g_pcb tilt slip")
		var rthYawEv: CalibV34SlipEvent? = null
		var otherYawCnt = 0
		for (ev in res.cusumSlips) {
			if (ev.kind == "svf_yaw") {
				if (ev.imuSlot == IMU_R_TH) rthYawEv = ev else otherYawCnt++
			}
		}
		assertNotNull(rthYawEv, "Expected synthetic 15 deg yaw slip detected on R_TH")
		assertEquals(0, otherYawCnt, "Zero false yaw slips allowed on HIP / L_TH / CHEST")
		assertEquals(40.0, rthYawEv!!.splitTimeS, 1.5, "Split time must locate near 40.0 s")
		assertEquals(15.0, abs(rthYawEv.stepDeg), 2.0, "Estimated yaw step must be near 15 deg")

		assertNotNull(res.segmentMask.get("LEG_R"))
		assertNotNull(res.segmentMask.get("KNEE_R"))
		assertNotNull(res.segmentMask.get("REFERENCE_R_TH"))
		assertNotNull(res.segmentMask.get("SVF_HIP_R_TH"))
		assertNotNull(res.segmentMask.get("SVF_R_TH_R_SH"))
		assertTrue(rthYawEv.maskKeys.contains("LEG_R"))
		assertNull(res.segmentMask.get("LEG_L"), "LEG_L must stay untouched on R_TH yaw slip")
		assertNull(res.segmentMask.get("KNEE_L"), "KNEE_L must stay untouched on R_TH yaw slip")
		assertNull(res.segmentMask.get("R_TH"), "Raw R_TH key must never be set")
	}

	@Test
	fun testSynthetic12DegTiltSlipDetectedAndIsolated() {
		val bundle = buildSyntheticBodyBundle(
			nGrid = 6000,
			standAnchorIdx = 4500,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 12.0,
			rthTiltSlipIdx = 2500,
			staticMountYawDeg = 0.0,
			staticMountTiltDeg = 0.0,
			hipLinearDriftDps = 0.0,
		)
		val res = CalibV34SlipReject.runBadSegmentReject(
			precond = bundle.precond,
			polarity = bundle.polarity,
			regimes = bundle.regimes,
			balance = bundle.balance,
			coarse = bundle.coarse,
			bodyBand = bundle.bodyBand,
			armBand = null,
			r8 = bundle.r8,
			r9 = bundle.r9,
			config = bundle.config,
			doResolve = false,
		)

		assertEquals(1, res.gpcbSlips.size, "Expected exactly 1 synthetic g_pcb tilt slip")
		val sl = res.gpcbSlips[0]
		assertEquals("gpcb_tilt", sl.kind)
		assertEquals(IMU_R_TH, sl.imuSlot)
		assertEquals("pre", sl.maskSide, "Anchor at 45 s -> mask pre-slip frames")
		assertEquals(12.0, sl.stepDeg, 0.5, "Step must recover ~12 deg")
		assertEquals(25.0, sl.splitTimeS, 1.0, "Split time must locate near 25.0 s")

		val legR = res.segmentMask.get("LEG_R")
		val kneeR = res.segmentMask.get("KNEE_R")
		val refRth = res.segmentMask.get("REFERENCE_R_TH")
		assertNotNull(legR)
		assertNotNull(kneeR)
		assertNotNull(refRth)
		assertTrue(sl.maskKeys.contains("LEG_R"))
		assertEquals(countFalse(legR!!), countFalse(kneeR!!))
		assertEquals(countFalse(legR), countFalse(refRth!!))
		assertTrue(countFalse(legR) in 2400..2600, "Expected ~2500 masked pre-slip frames, got ${countFalse(legR)}")
		assertNull(res.segmentMask.get("LEG_L"), "LEG_L must remain 100% unmasked")
		assertNull(res.segmentMask.get("KNEE_L"), "KNEE_L must remain 100% unmasked")
		assertNull(res.segmentMask.get("R_TH"), "Raw R_TH key must never be set")
	}

	@Test
	fun testConstant10DegStaticMountZeroFalseAlarms() {
		// Invariant #12: constant static mount offset (10 deg tilt + 10 deg yaw) +
		// smooth linear gyro drift (0.05 deg/s <= 0.07 deg/s cap) must yield 0 false alarms.
		val bundle = buildSyntheticBodyBundle(
			nGrid = 6000,
			standAnchorIdx = 3000,
			rthYawSlipDeg = 0.0,
			rthYawSlipIdx = -1,
			rthTiltSlipDeg = 0.0,
			rthTiltSlipIdx = -1,
			staticMountYawDeg = 10.0,
			staticMountTiltDeg = 10.0,
			hipLinearDriftDps = 0.05,
		)
		val res = CalibV34SlipReject.runBadSegmentReject(
			precond = bundle.precond,
			polarity = bundle.polarity,
			regimes = bundle.regimes,
			balance = bundle.balance,
			coarse = bundle.coarse,
			bodyBand = bundle.bodyBand,
			armBand = null,
			r8 = bundle.r8,
			r9 = bundle.r9,
			config = bundle.config,
			doResolve = false,
		)

		assertEquals(0, res.gpcbSlips.size, "Constant 10 deg tilt mount must give 0 g_pcb false alarms")
		assertEquals(0, res.cusumSlips.size, "Constant 10 deg yaw mount + 0.05 dps drift must give 0 SVF/mag false alarms")
		assertEquals(0, res.rejectedBouts.size, "Constant static mount must give 0 bout false rejections")
		assertTrue(res.segmentMask.isEmpty(), "Constant static mount must leave segmentMask empty")
	}

	// -----------------------------------------------------------------------
	// Frozen golden fixture loader (100% isolated from R1..R8 Kotlin solvers)
	// -----------------------------------------------------------------------

	private fun loadGoldenBundle(caseId: String): GoldenR10Bundle {
		val gc = CalibV34GoldenCase.open(caseId)
		val nGrid = gc.int("input.n_grid")
		val durationS = gc.dbl("input.duration_s")
		val isHr2 = gc.str("input.format") == "SLIMEHR2"

		val activeImuNames = gc.str("r8_pre.active_imus")
			.split(",")
			.map { it.trim() }
			.filter { it.isNotEmpty() }
		val activeImus = IntArray(activeImuNames.size) { i -> imuByName(activeImuNames[i]) }
		val activeSet = BooleanArray(NUM_IMU)
		for (s in activeImus) {
			if (s in activeSet.indices) activeSet[s] = true
		}

		// 1. Precond (geom band quaternions + flags)
		val sensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val qBuf = DoubleArray(4)
		for (sIdx in 0 until NUM_SENSORS) {
			val sName = SENSOR_NAMES[sIdx]
			val opt = isOptical(sIdx)
			val imuSlot = sIdx - 3
			val prefix = "r1_r4.geom.$sName"
			if (!gc.hasArray("$prefix.R_so3")) continue
			val obsMask = gc.readBool("$prefix.observed_mask")
			val ckMask = gc.readBool("$prefix.chunk_ok")
			val brMask = gc.readBool("$prefix.bridged_mask")
			val disMask = gc.readBool("$prefix.discarded_mask")
			val dokMask = gc.readBool("$prefix.deriv_observed_mask")
			val present = if (opt) anyTrue(obsMask) else (imuSlot in activeSet.indices && activeSet[imuSlot])
			if (!present && !anyTrue(obsMask)) continue

			val rFlat = gc.readF64("$prefix.R_so3")
			val vecFlat = if (opt && gc.hasArray("$prefix.pos_xyz_m")) {
				gc.readF64("$prefix.pos_xyz_m")
			} else {
				gc.readF64("$prefix.lin_acc")
			}
			val omFlat = gc.readF64("$prefix.omega_mag_dps")

			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val vx = FloatArray(nGrid)
			val vy = FloatArray(nGrid)
			val vz = FloatArray(nGrid)
			val om = FloatArray(nGrid)
			val flags = ByteArray(nGrid)

			for (t in 0 until nGrid) {
				val ro = t * 9
				if (rFlat[ro].isFinite() && rFlat[ro + 4].isFinite() && rFlat[ro + 8].isFinite()) {
					IkMath.mat3ToQuatInto(rFlat, ro, qBuf, 0)
					qx[t] = qBuf[0].toFloat()
					qy[t] = qBuf[1].toFloat()
					qz[t] = qBuf[2].toFloat()
					qw[t] = qBuf[3].toFloat()
				} else {
					qx[t] = Float.NaN
					qy[t] = Float.NaN
					qz[t] = Float.NaN
					qw[t] = Float.NaN
				}
				vx[t] = vecFlat[t * 3].toFloat()
				vy[t] = vecFlat[t * 3 + 1].toFloat()
				vz[t] = vecFlat[t * 3 + 2].toFloat()
				om[t] = omFlat[t].toFloat()
				var f = 0
				if (ckMask[t]) f = f or FLAG_CHUNK_OK
				if (obsMask[t]) f = f or FLAG_OBSERVED
				if (brMask[t]) f = f or FLAG_BRIDGED
				if (disMask[t]) f = f or FLAG_DISCARDED
				if (dokMask[t]) f = f or FLAG_DERIV_OBS
				flags[t] = f.toByte()
			}
			sensors[sIdx] = CalibV34PrecondSensor(
				sensorIdx = sIdx,
				isOptical = opt,
				hasAcceleration = !opt,
				present = present,
				nGrid = nGrid,
				qx = qx, qy = qy, qz = qz, qw = qw,
				vx = vx, vy = vy, vz = vz,
				omegaMagDps = om,
				flags = flags,
				bqFlags = null,
			)
		}

		val precond = CalibV34PrecondResult(
			recordingId = caseId,
			isSlimeHr2 = isHr2,
			nRaw = gc.int("input.n_raw"),
			nGrid = nGrid,
			durationS = durationS,
			nativeHzMedian = gc.dbl("input.native_hz_median"),
			sensors = sensors,
		)

		// 2. R5 regimes
		val rStand = Array(NUM_IMU) { slot ->
			val key = "r5.R_stand.${IMU_NAMES[slot]}"
			if (gc.strOrNull(key) != null) gc.dblList(key) else identity3()
		}
		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = gc.int("r5.stand_anchor.i0"),
			hmdYawStandRad = gc.dbl("r5.stand_anchor.hmd_yaw_stand_rad"),
			yStandM = gc.dbl("r5.stand_anchor.y_stand_hmd_m"),
			heightScaleM = gc.dbl("r5.stand_anchor.y_stand_hmd_m"),
			standMask = gc.readBool("r5.stand_mask"),
			rStand = rStand,
			bodyStillW = f64ToF32(gc.readF64("r5.body_still_w")),
			nonSeatedW = f64ToF32(gc.readF64("r5.non_seated_w")),
			plantedLW = f64ToF32(gc.readF64("r5.planted_L_w")),
			plantedRW = f64ToF32(gc.readF64("r5.planted_R_w")),
			walkSwingW = f64ToF32(gc.readF64("r5.walk_swing_w")),
			bendExcW = f64ToF32(gc.readF64("r5.bend_exc_w")),
			dropFrac = f64ToF32(gc.readF64("r5.drop_frac")),
			vXzMps = FloatArray(nGrid),
			thighLCos = FloatArray(nGrid),
			thighRCos = FloatArray(nGrid),
		)

		// 3. R6 balance (minimal container for isolated R10)
		val subs = Array(NUM_SUBSYS) { si ->
			val sn = SUBSYS_NAMES[si]
			val avail = gc.bool("r6.sub.$sn.available")
			val wb = if (gc.hasArray("r6.sub.$sn.w_bal")) f64ToF32(gc.readF64("r6.sub.$sn.w_bal")) else FloatArray(nGrid)
			CalibV34SubsysBalance(
				available = avail,
				nValid = gc.int("r6.sub.$sn.n_valid"),
				sumWS = gc.dbl("r6.sub.$sn.sum_w_s"),
				nEff = gc.dbl("r6.sub.$sn.n_eff"),
				wBal = wb,
			)
		}
		val balance = CalibV34BalanceResult(
			nGrid = nGrid,
			dtS = DT_GRID,
			bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) },
			pairedMasks = emptyMap(),
			subsystems = subs,
		)

		// 4. Body 3.5 Hz band (lin_acc + K = d2(R_lin)/dt2)
		val bandSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		for (slot in activeImus) {
			val sName = IMU_NAMES[slot]
			val prefix = "r1_r4.body_3_5hz.$sName"
			val acc = gc.readF64("$prefix.lin_acc")
			val rLin = gc.readF64("$prefix.R_lin")
			val ck = gc.readBool("$prefix.chunk_ok")
			val ax = FloatArray(nGrid)
			val ay = FloatArray(nGrid)
			val az = FloatArray(nGrid)
			val flags = ByteArray(nGrid)
			for (t in 0 until nGrid) {
				ax[t] = acc[t * 3].toFloat()
				ay[t] = acc[t * 3 + 1].toFloat()
				az[t] = acc[t * 3 + 2].toFloat()
				flags[t] = (if (ck[t]) (FLAG_CHUNK_OK or FLAG_FILT_OK) else 0).toByte()
			}
			val kArr = d2UniformChunkedMat3(rLin, ck, nGrid, DT_GRID)
			bandSensors[imuToSensor(slot)] = CalibV34BandSensor(
				sensorIdx = imuToSensor(slot),
				band = BAND_BODY_3_5HZ,
				nGrid = nGrid,
				ax = ax,
				ay = ay,
				az = az,
				flags = flags,
				k = kArr,
			)
		}
		val bodyBand = CalibV34BandCopy(BAND_BODY_3_5HZ, nGrid, bandSensors)

		// 5. R8_pre state + reconstructed SVF_* unit-variance raw_whitened residuals
		val psi0 = gc.dbl("r8_pre.psi_body0_rad")
		val phiRad = DoubleArray(NUM_IMU)
		val dyRad = DoubleArray(NUM_IMU)
		val dxRad = DoubleArray(NUM_IMU)
		val dzRad = DoubleArray(NUM_IMU)
		val uB = Array(NUM_IMU) { DoubleArray(3) }
		val uRt = Array(NUM_IMU) { DoubleArray(3) }
		val driftMode = gc.str("r8_pre.drift_model_effective")
		val knotT = gc.readF64("r8_pre.drift_knots_t_s")
		val driftCoeffs = Array(NUM_IMU) { DoubleArray(0) }
		val driftActive = BooleanArray(NUM_IMU)
		val t0S = precond.tGridS(regimes.standAnchorIdx)

		for (slot in activeImus) {
			val sName = IMU_NAMES[slot]
			phiRad[slot] = gc.dbl("r8_pre.imu.$sName.phi_rad")
			dyRad[slot] = gc.dbl("r8_pre.imu.$sName.dy_rad")
			dxRad[slot] = gc.dbl("r8_pre.imu.$sName.dx_rad")
			dzRad[slot] = gc.dbl("r8_pre.imu.$sName.dz_rad")
			uB[slot] = gc.dblList("r8_pre.imu.$sName.u_b")
			uRt[slot] = gc.dblList("r8_pre.imu.$sName.u_rt")
			driftActive[slot] = gc.bool("r8_pre.imu.$sName.drift_active")
			val dKey = "r8_pre.drift_rad.$sName"
			if (gc.hasArray(dKey)) {
				val dArr = gc.readF64(dKey)
				if (driftMode == "linear" && dArr.size >= 2 && knotT.size >= 2) {
					val dtK = knotT[knotT.size - 1] - knotT[0]
					val slope = if (dtK > 1e-9) (dArr[dArr.size - 1] - dArr[0]) / dtK else 0.0
					driftCoeffs[slot] = doubleArrayOf(slope)
				} else {
					driftCoeffs[slot] = dArr
				}
			}
		}

		val bonesM = DoubleArray(NUM_BONES)
		bonesM[BONE_HEAD] = gc.dbl("r8_pre.bones_m.headShift")
		bonesM[BONE_NECK] = gc.dbl("r8_pre.bones_m.neckLength")
		bonesM[BONE_UPPER_CHEST] = gc.dbl("r8_pre.bones_m.upperChestLength")
		bonesM[BONE_CHEST] = gc.dbl("r8_pre.bones_m.chestLength")
		bonesM[BONE_WAIST] = gc.dbl("r8_pre.bones_m.waistLength")
		bonesM[BONE_HIP] = gc.dbl("r8_pre.bones_m.hipLength")
		bonesM[BONE_UPPER_LEG] = gc.dbl("r8_pre.bones_m.upperLegLength")
		bonesM[BONE_LOWER_LEG] = gc.dbl("r8_pre.bones_m.lowerLegLength")
		bonesM[BONE_HIPS_WIDTH] = gc.dbl("r8_pre.bones_m.hipsWidth")
		bonesM[BONE_SHOULDERS_WIDTH] = gc.dbl("r8_pre.bones_m.shouldersWidth")
		bonesM[BONE_SHOULDERS_DISTANCE] = gc.dbl("r8_pre.bones_m.shouldersDistance")
		bonesM[BONE_UPPER_ARM] = gc.dbl("r8_pre.bones_m.upperArmLength")
		bonesM[BONE_LOWER_ARM] = gc.dbl("r8_pre.bones_m.lowerArmLength")

		val r8Base = CalibV34BodyResult(
			mode = gc.str("r8_pre.mode"),
			activeImus = activeImus,
			psiBody0Rad = psi0,
			phiRad = phiRad,
			dyRad = dyRad,
			dxRad = dxRad,
			dzRad = dzRad,
			uRt = uRt,
			uB = uB,
			bonesM = bonesM,
			footShiftM = gc.dbl("r8_pre.bones_m.footShift"),
			hAnkM = 0.125 * bonesM[BONE_LOWER_LEG],
			eyeHeightM = gc.dbl("r8_pre.eye_height_m"),
			yFloorM = gc.dbl("r8_pre.y_floor_m"),
			rawYFloorM = gc.dbl("r8_pre.raw_y_floor_m"),
			floorStatus = gc.str("r8_pre.floor_status"),
			hcYawObs = gc.bool("r8_pre.hc_yaw_obs"),
			hcYawInfo = gc.dbl("r8_pre.hc_yaw_info"),
			driftMode = driftMode,
			knotT = knotT,
			driftCoeffs = driftCoeffs,
			driftActive = driftActive,
			driftMaxSpanDeg = DoubleArray(NUM_IMU),
			driftGateHRatio = DoubleArray(NUM_IMU),
			driftGateDc = DoubleArray(NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(NUM_IMU),
			rStand = rStand,
			p8Result = null,
			channelResiduals = emptyMap(),
		)

		val svfChannels = buildGoldenSvfResiduals(gc, precond, bodyBand, r8Base, t0S)
		val r8WithRes = CalibV34BodyResult(
			mode = r8Base.mode,
			activeImus = r8Base.activeImus,
			psiBody0Rad = r8Base.psiBody0Rad,
			phiRad = r8Base.phiRad,
			dyRad = r8Base.dyRad,
			dxRad = r8Base.dxRad,
			dzRad = r8Base.dzRad,
			uRt = r8Base.uRt,
			uB = r8Base.uB,
			bonesM = r8Base.bonesM,
			footShiftM = r8Base.footShiftM,
			hAnkM = r8Base.hAnkM,
			eyeHeightM = r8Base.eyeHeightM,
			yFloorM = r8Base.yFloorM,
			rawYFloorM = r8Base.rawYFloorM,
			floorStatus = r8Base.floorStatus,
			hcYawObs = r8Base.hcYawObs,
			hcYawInfo = r8Base.hcYawInfo,
			driftMode = r8Base.driftMode,
			knotT = r8Base.knotT,
			driftCoeffs = r8Base.driftCoeffs,
			driftActive = r8Base.driftActive,
			driftMaxSpanDeg = r8Base.driftMaxSpanDeg,
			driftGateHRatio = r8Base.driftGateHRatio,
			driftGateDc = r8Base.driftGateDc,
			driftGateEstSpanDeg = r8Base.driftGateEstSpanDeg,
			rStand = r8Base.rStand,
			p8Result = null,
			channelResiduals = svfChannels,
		)

		val armBand = loadGoldenHeadArmBand(gc, nGrid)

		return GoldenR10Bundle(
			precond = precond,
			polarity = CalibV34PolarityResult(),
			regimes = regimes,
			balance = balance,
			coarse = dummyCoarse(),
			bodyBand = bodyBand,
			armBand = armBand,
			r8 = r8WithRes,
			r9 = emptyArms(),
			config = CalibV34Config(),
		)
	}

	private fun loadGoldenHeadArmBand(gc: CalibV34GoldenCase, nGrid: Int): CalibV34BandCopy? {
		val prefix = "r1_r4.arm_1_5hz.HEAD"
		if (!gc.hasArray("$prefix.pos_xyz_m")) return null
		val pos = gc.readF64("$prefix.pos_xyz_m")
		val ck = gc.readBool("$prefix.chunk_ok")
		val py = FloatArray(nGrid) { t -> pos[t * 3 + 1].toFloat() }
		val flags = ByteArray(nGrid) { t -> (if (ck[t]) (FLAG_CHUNK_OK or FLAG_FILT_OK) else 0).toByte() }
		val sensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		sensors[S_HEAD] = CalibV34BandSensor(
			sensorIdx = S_HEAD,
			band = BAND_ARM_1_5HZ,
			nGrid = nGrid,
			ax = FloatArray(nGrid),
			ay = FloatArray(nGrid),
			az = FloatArray(nGrid),
			flags = flags,
			py = py,
		)
		return CalibV34BandCopy(BAND_ARM_1_5HZ, nGrid, sensors)
	}

	private fun buildGoldenSvfResiduals(
		gc: CalibV34GoldenCase,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		t0S: Double,
	): Map<String, CalibV34ChannelResidual> {
		val nGrid = precond.nGrid
		val wSvf = gc.readF64("r6.sub.svf_body.w_bal")
		val wMask = gc.readBool("r6.sub.svf_body.valid_mask")
		var activeSum = 0.0
		var activeCnt = 0
		for (t in 0 until nGrid) {
			if (wMask[t] && wSvf[t] > 0.0) {
				activeSum += wSvf[t]
				activeCnt++
			}
		}
		val wFloor = if (activeCnt > 0) 1e-3 * (activeSum / activeCnt) else 0.0
		val idxList = IntArray(nGrid)
		var mS = 0
		for (t in 0 until nGrid) {
			if (wMask[t] && wSvf[t] > wFloor) idxList[mS++] = t
		}
		val idxS = idxList.copyOf(mS)
		val invSig = 1.0 / 0.25

		val edgeDefs = arrayOf(
			Triple(IMU_CHEST, IMU_WAIST, "r6.paired.chest_waist_body_deriv_ok"),
			Triple(IMU_WAIST, IMU_HIP, "r6.paired.waist_hip_body_deriv_ok"),
			Triple(IMU_CHEST, IMU_HIP, "r6.paired.chest_hip_body_deriv_ok"),
			Triple(IMU_HIP, IMU_L_TH, "r6.paired.hip_th_L_body_deriv_ok"),
			Triple(IMU_HIP, IMU_R_TH, "r6.paired.hip_th_R_body_deriv_ok"),
			Triple(IMU_L_TH, IMU_L_SH, "r6.paired.th_sh_L_body_deriv_ok"),
			Triple(IMU_R_TH, IMU_R_SH, "r6.paired.th_sh_R_body_deriv_ok"),
		)

		val out = LinkedHashMap<String, CalibV34ChannelResidual>()
		val vpPcb = DoubleArray(3)
		val vcPcb = DoubleArray(3)

		for (ed in edgeDefs) {
			val ep = ed.first
			val ec = ed.second
			val pairKey = ed.third
			val epName = IMU_NAMES[ep]
			val ecName = IMU_NAMES[ec]
			val uRtPKey = "r8_pre.edge.${epName}_$ecName.u_rt_p"
			val uRtCKey = "r8_pre.edge.${epName}_$ecName.u_rt_c"
			if (gc.strOrNull(uRtPKey) == null || gc.strOrNull(uRtCKey) == null) continue
			val bsP = bodyBand.sensors[imuToSensor(ep)] ?: continue
			val bsC = bodyBand.sensors[imuToSensor(ec)] ?: continue
			val pairOk = gc.readBool(pairKey)

			val uRtP = gc.dblList(uRtPKey)
			val uRtC = gc.dblList(uRtCKey)
			IkMath.mat3MulTransVec(r8.rStand[ep], 0, uRtP[0], uRtP[1], uRtP[2], vpPcb, 0)
			IkMath.mat3MulTransVec(r8.rStand[ec], 0, uRtC[0], uRtC[1], uRtC[2], vcPcb, 0)

			val kP = bsP.k
			val kC = bsC.k
			val res = FloatArray(mS * 3)
			val wt = FloatArray(mS)
			val drv = FloatArray(mS)

			for (i in 0 until mS) {
				val t = idxS[i]
				if (!pairOk[t]) continue
				val tS = precond.tGridS(t)
				var apX = bsP.ax[t].toDouble()
				var apY = bsP.ay[t].toDouble()
				var apZ = bsP.az[t].toDouble()
				if (kP != null) {
					apX += kP[0][t] * vpPcb[0] + kP[1][t] * vpPcb[1] + kP[2][t] * vpPcb[2]
					apY += kP[3][t] * vpPcb[0] + kP[4][t] * vpPcb[1] + kP[5][t] * vpPcb[2]
					apZ += kP[6][t] * vpPcb[0] + kP[7][t] * vpPcb[1] + kP[8][t] * vpPcb[2]
				}
				val angP = r8.phiRad[ep] - CalibV34ArmSolver.evalR8DriftAt(r8, ep, tS, t0S)
				val cp = cos(angP)
				val sp = sin(angP)
				val apWx = cp * apX + sp * apZ
				val apWy = apY
				val apWz = -sp * apX + cp * apZ

				var acX = bsC.ax[t].toDouble()
				var acY = bsC.ay[t].toDouble()
				var acZ = bsC.az[t].toDouble()
				if (kC != null) {
					acX += kC[0][t] * vcPcb[0] + kC[1][t] * vcPcb[1] + kC[2][t] * vcPcb[2]
					acY += kC[3][t] * vcPcb[0] + kC[4][t] * vcPcb[1] + kC[5][t] * vcPcb[2]
					acZ += kC[6][t] * vcPcb[0] + kC[7][t] * vcPcb[1] + kC[8][t] * vcPcb[2]
				}
				val angC = r8.phiRad[ec] - CalibV34ArmSolver.evalR8DriftAt(r8, ec, tS, t0S)
				val cc = cos(angC)
				val sc = sin(angC)
				val acWx = cc * acX + sc * acZ
				val acWy = acY
				val acWz = -sc * acX + cc * acZ

				res[i * 3] = ((apWx - acWx) * invSig).toFloat()
				res[i * 3 + 1] = ((apWy - acWy) * invSig).toFloat()
				res[i * 3 + 2] = ((apWz - acWz) * invSig).toFloat()
				wt[i] = wSvf[t].toFloat()
				val eMagP = apWx * apWx + apWy * apWy + apWz * apWz
				val eMagC = acWx * acWx + acWy * acWy + acWz * acWz
				drv[i] = kotlin.math.sqrt(0.5 * (eMagP + eMagC)).toFloat()
			}
			val chName = "SVF_${epName}_$ecName"
			out[chName] = CalibV34ChannelResidual(chName, mS, 3, idxS, res, wt, drv)
		}
		return out
	}

	// -----------------------------------------------------------------------
	// Synthetic 6-IMU physics test harness (yaw slip, tilt slip, static mount)
	// -----------------------------------------------------------------------

	private fun buildSyntheticBodyBundle(
		nGrid: Int,
		standAnchorIdx: Int,
		rthYawSlipDeg: Double,
		rthYawSlipIdx: Int,
		rthTiltSlipDeg: Double,
		rthTiltSlipIdx: Int,
		staticMountYawDeg: Double,
		staticMountTiltDeg: Double,
		hipLinearDriftDps: Double,
	): GoldenR10Bundle {
		val activeImus = intArrayOf(IMU_CHEST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val sensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val bandSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		val rStand = Array(NUM_IMU) { identity3() }

		val degToRad = PI / 180.0
		val rBuf = DoubleArray(9)
		val qBuf = DoubleArray(4)

		// Head sensor (upright steady)
		val headFlags = ByteArray(nGrid) { (FLAG_CHUNK_OK or FLAG_OBSERVED or FLAG_DERIV_OBS).toByte() }
		sensors[S_HEAD] = CalibV34PrecondSensor(
			sensorIdx = S_HEAD,
			isOptical = true,
			hasAcceleration = false,
			present = true,
			nGrid = nGrid,
			qx = FloatArray(nGrid),
			qy = FloatArray(nGrid),
			qz = FloatArray(nGrid),
			qw = FloatArray(nGrid) { 1.0f },
			vx = FloatArray(nGrid),
			vy = FloatArray(nGrid) { 1.65f },
			vz = FloatArray(nGrid),
			omegaMagDps = FloatArray(nGrid),
			flags = headFlags,
			bqFlags = null,
		)

		val staticTiltRad = staticMountTiltDeg * degToRad
		val tiltSlipRad = rthTiltSlipDeg * degToRad
		val staticYawRad = staticMountYawDeg * degToRad
		val yawSlipRad = rthYawSlipDeg * degToRad

		for (slot in activeImus) {
			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val ax = FloatArray(nGrid)
			val ay = FloatArray(nGrid)
			val az = FloatArray(nGrid)
			val flags = ByteArray(nGrid) { (FLAG_CHUNK_OK or FLAG_OBSERVED or FLAG_DERIV_OBS or FLAG_FILT_OK).toByte() }

			for (t in 0 until nGrid) {
				val tS = t * DT_GRID
				val jitter = 0.002 * sin(1.7 * tS + slot)
				var tilt = jitter
				if (slot == IMU_R_TH) {
					tilt += staticTiltRad
					if (rthTiltSlipIdx >= 0 && t >= rthTiltSlipIdx) {
						tilt += tiltSlipRad
					}
				}
				// Pitch tilt around X axis -> shifts g_pcb = R[1, :] by exact angle `tilt`
				rotXMat3(tilt, rBuf)
				IkMath.mat3ToQuatInto(rBuf, 0, qBuf, 0)
				qx[t] = qBuf[0].toFloat()
				qy[t] = qBuf[1].toFloat()
				qz[t] = qBuf[2].toFloat()
				qw[t] = qBuf[3].toFloat()

				// Smooth multi-frequency horizontal body acceleration (~2.5 m/s^2)
				val aWx = 2.2 * sin(2.1 * tS) + 1.1 * cos(3.7 * tS)
				val aWz = 2.0 * cos(1.9 * tS) - 1.2 * sin(4.1 * tS)
				val yawMount = if (slot == IMU_R_TH) staticYawRad else 0.0
				// Sensor local frame rotated by -yawMount so rotY(phi) recovers world aW
				val cy = cos(-yawMount)
				val sy = sin(-yawMount)
				ax[t] = (cy * aWx + sy * aWz).toFloat()
				ay[t] = 0.0f
				az[t] = (-sy * aWx + cy * aWz).toFloat()
			}

			// R_stand at standAnchorIdx
			IkMath.quatToMat3(
				qx[standAnchorIdx].toDouble(),
				qy[standAnchorIdx].toDouble(),
				qz[standAnchorIdx].toDouble(),
				qw[standAnchorIdx].toDouble(),
				rStand[slot],
				0,
			)

			val sIdx = imuToSensor(slot)
			sensors[sIdx] = CalibV34PrecondSensor(
				sensorIdx = sIdx,
				isOptical = false,
				hasAcceleration = true,
				present = true,
				nGrid = nGrid,
				qx = qx, qy = qy, qz = qz, qw = qw,
				vx = ax, vy = ay, vz = az,
				omegaMagDps = FloatArray(nGrid),
				flags = flags,
				bqFlags = null,
			)
			bandSensors[sIdx] = CalibV34BandSensor(
				sensorIdx = sIdx,
				band = BAND_BODY_3_5HZ,
				nGrid = nGrid,
				ax = ax,
				ay = ay,
				az = az,
				flags = flags,
				k = null,
			)
		}

		val precond = CalibV34PrecondResult(
			recordingId = "synthetic",
			isSlimeHr2 = true,
			nRaw = nGrid,
			nGrid = nGrid,
			durationS = (nGrid - 1) * DT_GRID,
			nativeHzMedian = 100.0,
			sensors = sensors,
		)
		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = standAnchorIdx,
			hmdYawStandRad = 0.0,
			yStandM = 1.65,
			heightScaleM = 1.65,
			standMask = BooleanArray(nGrid) { true },
			rStand = rStand,
			bodyStillW = FloatArray(nGrid) { 0.90f },
			nonSeatedW = FloatArray(nGrid) { 1.0f },
			plantedLW = FloatArray(nGrid) { 1.0f },
			plantedRW = FloatArray(nGrid) { 1.0f },
			walkSwingW = FloatArray(nGrid),
			bendExcW = FloatArray(nGrid),
			dropFrac = FloatArray(nGrid),
			vXzMps = FloatArray(nGrid),
			thighLCos = FloatArray(nGrid) { 1.0f },
			thighRCos = FloatArray(nGrid) { 1.0f },
		)

		val phiRad = DoubleArray(NUM_IMU)
		phiRad[IMU_R_TH] = staticYawRad
		val driftCoeffs = Array(NUM_IMU) { DoubleArray(1) }
		val driftActive = BooleanArray(NUM_IMU)
		if (abs(hipLinearDriftDps) > 1e-9) {
			driftCoeffs[IMU_HIP] = doubleArrayOf(hipLinearDriftDps * degToRad)
			driftActive[IMU_HIP] = true
		}

		// Build synthetic SVF_* residuals across all 5 body edges
		val edgePairs = arrayOf(
			IMU_CHEST to IMU_HIP,
			IMU_HIP to IMU_L_TH,
			IMU_HIP to IMU_R_TH,
			IMU_L_TH to IMU_L_SH,
			IMU_R_TH to IMU_R_SH,
		)
		val timeIdx = IntArray(nGrid) { it }
		val channels = LinkedHashMap<String, CalibV34ChannelResidual>()
		val invSig = 1.0 / 0.25

		for (pair in edgePairs) {
			val ep = pair.first
			val ec = pair.second
			val bsP = bandSensors[imuToSensor(ep)]!!
			val bsC = bandSensors[imuToSensor(ec)]!!
			val res = FloatArray(nGrid * 3)
			val wt = FloatArray(nGrid) { 1.0f }

			for (t in 0 until nGrid) {
				val tS = t * DT_GRID
				val slipP = if (ep == IMU_R_TH && rthYawSlipIdx >= 0 && t >= rthYawSlipIdx) yawSlipRad else 0.0
				val slipC = if (ec == IMU_R_TH && rthYawSlipIdx >= 0 && t >= rthYawSlipIdx) yawSlipRad else 0.0

				val angP = phiRad[ep] + slipP
				val cp = cos(angP)
				val sp = sin(angP)
				val apWx = cp * bsP.ax[t] + sp * bsP.az[t]
				val apWz = -sp * bsP.ax[t] + cp * bsP.az[t]

				val angC = phiRad[ec] + slipC
				val cc = cos(angC)
				val sc = sin(angC)
				val acWx = cc * bsC.ax[t] + sc * bsC.az[t]
				val acWz = -sc * bsC.ax[t] + cc * bsC.az[t]

				val noiseX = 0.015 * sin(13.1 * tS + ep * 3 + ec)
				val noiseZ = 0.015 * cos(17.3 * tS + ep * 5 + ec)
				res[t * 3] = ((apWx - acWx + noiseX) * invSig).toFloat()
				res[t * 3 + 1] = 0.0f
				res[t * 3 + 2] = ((apWz - acWz + noiseZ) * invSig).toFloat()
			}
			val chName = "SVF_${IMU_NAMES[ep]}_${IMU_NAMES[ec]}"
			channels[chName] = CalibV34ChannelResidual(chName, nGrid, 3, timeIdx, res, wt)
		}

		val r8 = CalibV34BodyResult(
			mode = "fts",
			activeImus = activeImus,
			psiBody0Rad = 0.0,
			phiRad = phiRad,
			dyRad = DoubleArray(NUM_IMU),
			dxRad = DoubleArray(NUM_IMU),
			dzRad = DoubleArray(NUM_IMU),
			uRt = Array(NUM_IMU) { DoubleArray(3) },
			uB = Array(NUM_IMU) { DoubleArray(3) },
			bonesM = DoubleArray(NUM_BONES) { 0.25 },
			footShiftM = -0.05,
			hAnkM = 0.06,
			eyeHeightM = 1.65,
			yFloorM = 0.0,
			rawYFloorM = 0.0,
			floorStatus = "FLOOR_OK",
			hcYawObs = true,
			hcYawInfo = 200.0,
			driftMode = "linear",
			knotT = doubleArrayOf(0.0, (nGrid - 1) * DT_GRID),
			driftCoeffs = driftCoeffs,
			driftActive = driftActive,
			driftMaxSpanDeg = DoubleArray(NUM_IMU),
			driftGateHRatio = DoubleArray(NUM_IMU),
			driftGateDc = DoubleArray(NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(NUM_IMU),
			rStand = rStand,
			p8Result = null,
			channelResiduals = channels,
		)

		val balance = CalibV34BalanceResult(
			nGrid = nGrid,
			dtS = DT_GRID,
			bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) },
			pairedMasks = emptyMap(),
			subsystems = Array(NUM_SUBSYS) { CalibV34SubsysBalance(true, nGrid, nGrid * DT_GRID, nGrid.toDouble(), FloatArray(nGrid) { 1.0f }) },
		)
		return GoldenR10Bundle(
			precond = precond,
			polarity = CalibV34PolarityResult(),
			regimes = regimes,
			balance = balance,
			coarse = dummyCoarse(),
			bodyBand = CalibV34BandCopy(BAND_BODY_3_5HZ, nGrid, bandSensors),
			armBand = null,
			r8 = r8,
			r9 = emptyArms(),
			config = CalibV34Config(),
		)
	}

	private fun copyBodyWithChannels(
		base: CalibV34BodyResult,
		channels: Map<String, CalibV34ChannelResidual>,
	): CalibV34BodyResult = CalibV34BodyResult(
		mode = base.mode,
		activeImus = base.activeImus,
		psiBody0Rad = base.psiBody0Rad,
		phiRad = base.phiRad,
		dyRad = base.dyRad,
		dxRad = base.dxRad,
		dzRad = base.dzRad,
		uRt = base.uRt,
		uB = base.uB,
		bonesM = base.bonesM,
		footShiftM = base.footShiftM,
		hAnkM = base.hAnkM,
		eyeHeightM = base.eyeHeightM,
		yFloorM = base.yFloorM,
		rawYFloorM = base.rawYFloorM,
		floorStatus = base.floorStatus,
		hcYawObs = base.hcYawObs,
		hcYawInfo = base.hcYawInfo,
		driftMode = base.driftMode,
		knotT = base.knotT,
		driftCoeffs = base.driftCoeffs,
		driftActive = base.driftActive,
		driftMaxSpanDeg = base.driftMaxSpanDeg,
		driftGateHRatio = base.driftGateHRatio,
		driftGateDc = base.driftGateDc,
		driftGateEstSpanDeg = base.driftGateEstSpanDeg,
		rStand = base.rStand,
		p8Result = base.p8Result,
		channelResiduals = channels,
	)

	private fun dummyCh(name: String): CalibV34ChannelResidual = CalibV34ChannelResidual(name, 0, 3, IntArray(0), FloatArray(0), FloatArray(0))

	private fun countTrue(arr: BooleanArray): Int {
		var c = 0
		for (v in arr) if (v) c++
		return c
	}

	// -----------------------------------------------------------------------
	// Small test helpers
	// -----------------------------------------------------------------------

	private fun d2UniformChunkedMat3(rLin: DoubleArray, chunkOk: BooleanArray, n: Int, dt: Double): Array<FloatArray> {
		val out = Array(9) { FloatArray(n) }
		val invDt2 = 1.0 / (dt * dt)
		var i = 0
		while (i < n) {
			if (!chunkOk[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && chunkOk[i]) i++
			val e = i
			if (e - s < 3) continue
			for (t in (s + 1) until (e - 1)) {
				val oPrev = (t - 1) * 9
				val oCur = t * 9
				val oNext = (t + 1) * 9
				for (c in 0 until 9) {
					out[c][t] = ((rLin[oNext + c] - 2.0 * rLin[oCur + c] + rLin[oPrev + c]) * invDt2).toFloat()
				}
			}
			for (c in 0 until 9) {
				out[c][s] = out[c][s + 1]
				out[c][e - 1] = out[c][e - 2]
			}
		}
		return out
	}

	private fun rotXMat3(rad: Double, out9: DoubleArray) {
		val c = cos(rad)
		val s = sin(rad)
		out9[0] = 1.0
		out9[1] = 0.0
		out9[2] = 0.0
		out9[3] = 0.0
		out9[4] = c
		out9[5] = -s
		out9[6] = 0.0
		out9[7] = s
		out9[8] = c
	}

	private fun identity3(): DoubleArray = doubleArrayOf(
		1.0, 0.0, 0.0,
		0.0, 1.0, 0.0,
		0.0, 0.0, 1.0,
	)

	private fun f64ToF32(src: DoubleArray): FloatArray = FloatArray(src.size) { src[it].toFloat() }

	private fun anyTrue(arr: BooleanArray): Boolean {
		for (v in arr) if (v) return true
		return false
	}

	private fun countFalse(arr: BooleanArray): Int {
		var c = 0
		for (v in arr) if (!v) c++
		return c
	}

	private fun dummyCoarse(): CalibV34CoarseResult = CalibV34CoarseResult(
		psiBody0Rad = 0.0,
		phiInitRad = DoubleArray(NUM_IMU),
		top2AltPhiRad = DoubleArray(NUM_IMU),
		hasTop2Alt = BooleanArray(NUM_IMU),
		globalExcited = true,
		travelM = 10.0,
		turnDeg = 180.0,
		localS2sObs = true,
		globalRoomYawObs = true,
		standAgreeDeg = 0.0,
	)

	private fun emptyArms(): CalibV34ArmsResult {
		fun emptyOne(side: Int): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
			side = side,
			imuSlot = if (side == 0) IMU_L_UA else IMU_R_UA,
			solved = false,
			mode = "fts",
			reason = "not_run",
			phiRad = 0.0,
			dyRad = 0.0,
			dxRad = 0.0,
			dzRad = 0.0,
			uB = DoubleArray(3),
			uRt = DoubleArray(3),
			lUaM = Double.NaN,
			kSta = 1.0,
			dCtrlElbow = DoubleArray(3),
			driftMode = "zero",
			knotT = DoubleArray(0),
			driftCoeffs = DoubleArray(0),
			driftActive = false,
			driftMaxSpanDeg = 0.0,
			chaFisherRatio = 0.0,
			chaDc = 0.0,
			el3dRmsM = Double.NaN,
			condNumber = Double.NaN,
			svMin = Double.NaN,
			ridgeGated = false,
			localSigmaDeg = 999.0,
			localGamma = 0.0,
		)
		return CalibV34ArmsResult(emptyOne(0), emptyOne(1))
	}
}

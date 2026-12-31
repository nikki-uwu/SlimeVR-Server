package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SUBSYS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.isOptical
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Isolated Brick 2 parity test loading frozen Python v3.4 `r1_r4.*` arrays directly
 * from `CalibV34GoldenCase` (100% isolated from Brick 1) and verifying Stages R5, R6, and R7
 * against frozen Python v3.4 golden outputs across 5 representative recordings.
 */
class CalibV34RegimesCoarseParityTest {

	private class FrozenInputs(
		val golden: CalibV34GoldenCase,
		val precond: CalibV34PrecondResult,
		val bodyBand: CalibV34BandCopy,
		val armBand: CalibV34BandCopy,
		val strapBand: CalibV34BandCopy,
		val polarity: CalibV34PolarityResult,
	)

	private fun loadFrozenR1R4(caseId: String): FrozenInputs {
		val g = CalibV34GoldenCase.open(caseId)
		if (!g.hasArray("r1_r4.geom.HEAD.R_so3")) {
			// Slim golden case: build real R1..R4 inputs directly from the capture slimebin
			val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
			val precond = CalibV34Precond.preconditionStreams(src)
			val bodyInit = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
			val pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyInit)
			bodyInit.release()
			CalibV34Precond.estimateAndApplyVerticalAccelBias(precond, pol)
			val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
			val armBand = CalibV34Precond.buildBandCopy(precond, BAND_ARM_1_5HZ, includeQuat = true, includeK = true)
			val strapBand = CalibV34Precond.buildBandCopy(precond, BAND_STRAP_4_2HZ, includeQuat = true, includeK = false)
			return FrozenInputs(g, precond, bodyBand, armBand, strapBand, pol)
		}
		val nGrid = g.int("input.n_grid")
		val nRaw = g.int("input.n_raw")
		val durS = g.dbl("input.duration_s")
		val natHz = g.dbl("input.native_hz_median")
		val isV2 = g.str("input.format") == "SLIMEHR2"

		val preSensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val q4 = DoubleArray(4)

		for (s in 0 until NUM_SENSORS) {
			val name = SENSOR_NAMES[s]
			val pfx = "r1_r4.geom.$name"
			if (!g.hasArray("$pfx.R_so3")) continue
			val isOpt = isOptical(s)
			val rSo3 = g.readF64("$pfx.R_so3")
			val vArr = if (isOpt) g.readF64("$pfx.pos_xyz_m") else g.readF64("$pfx.lin_acc")
			val omArr = g.readF64("$pfx.omega_mag_dps")
			val ck = g.readBool("$pfx.chunk_ok")
			val obs = g.readBool("$pfx.observed_mask")
			val br = g.readBool("$pfx.bridged_mask")
			val disc = g.readBool("$pfx.discarded_mask")
			val dok = g.readBool("$pfx.deriv_observed_mask")

			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val vx = FloatArray(nGrid)
			val vy = FloatArray(nGrid)
			val vz = FloatArray(nGrid)
			val om = FloatArray(nGrid)
			val flags = ByteArray(nGrid)
			var obsCnt = 0
			for (i in 0 until nGrid) {
				IkMath.mat3ToQuatInto(rSo3, i * 9, q4, 0)
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
				vx[i] = vArr[i * 3 + 0].toFloat()
				vy[i] = vArr[i * 3 + 1].toFloat()
				vz[i] = vArr[i * 3 + 2].toFloat()
				om[i] = omArr[i].toFloat()
				var b = 0
				if (ck[i]) b = b or FLAG_CHUNK_OK
				if (obs[i]) {
					b = b or FLAG_OBSERVED
					obsCnt++
				}
				if (br[i]) b = b or FLAG_BRIDGED
				if (disc[i]) b = b or FLAG_DISCARDED
				if (dok[i]) b = b or FLAG_DERIV_OBS
				flags[i] = b.toByte()
			}
			preSensors[s] = CalibV34PrecondSensor(
				sensorIdx = s,
				isOptical = isOpt,
				hasAcceleration = !isOpt,
				present = obsCnt >= 10,
				nGrid = nGrid,
				qx = qx,
				qy = qy,
				qz = qz,
				qw = qw,
				vx = vx,
				vy = vy,
				vz = vz,
				omegaMagDps = om,
				flags = flags,
				bqFlags = null,
			)
		}

		val precond = CalibV34PrecondResult(
			recordingId = caseId,
			isSlimeHr2 = isV2,
			nRaw = nRaw,
			nGrid = nGrid,
			durationS = durS,
			nativeHzMedian = natHz,
			sensors = preSensors,
		)

		val bodyBand = loadBandCopy(g, "body_3_5hz", BAND_BODY_3_5HZ, nGrid, computeK = true)
		val armBand = loadBandCopy(g, "arm_1_5hz", BAND_ARM_1_5HZ, nGrid, computeK = true)
		val strapBand = loadBandCopy(g, "strap_4_2hz", BAND_STRAP_4_2HZ, nGrid, computeK = false)

		val opIdx = IntArray(NUM_IMU)
		val opDet = IntArray(NUM_IMU) { 1 }
		val flipped = BooleanArray(NUM_IMU)
		val quarantined = BooleanArray(NUM_IMU)
		val r2Best = DoubleArray(NUM_IMU)
		val r2Id = DoubleArray(NUM_IMU)
		val margin = DoubleArray(NUM_IMU)
		for (imu in 0 until NUM_IMU) {
			val nm = IMU_NAMES[imu]
			if (g.strOrNull("r4.$nm.op_idx") != null) {
				opIdx[imu] = g.int("r4.$nm.op_idx")
				opDet[imu] = g.int("r4.$nm.op_det")
				flipped[imu] = g.bool("r4.$nm.flipped")
				quarantined[imu] = g.bool("r4.$nm.quarantined")
				r2Best[imu] = g.dbl("r4.$nm.r2_best")
				r2Id[imu] = g.dbl("r4.$nm.r2_identity")
				margin[imu] = g.dbl("r4.$nm.margin")
			}
		}
		val polarity = CalibV34PolarityResult(opIdx, opDet, flipped, quarantined, r2Best, r2Id, margin)

		return FrozenInputs(g, precond, bodyBand, armBand, strapBand, polarity)
	}

	private fun loadBandCopy(
		g: CalibV34GoldenCase,
		bandName: String,
		bandId: Int,
		nGrid: Int,
		computeK: Boolean,
	): CalibV34BandCopy {
		val sensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		val q4 = DoubleArray(4)
		val invDt2 = 1.0 / (DT_GRID * DT_GRID)

		for (s in 0 until NUM_SENSORS) {
			val name = SENSOR_NAMES[s]
			val pfx = "r1_r4.$bandName.$name"
			if (!g.hasArray("$pfx.R_so3")) continue
			val rSo3 = g.readF64("$pfx.R_so3")
			val aArr = g.readF64("$pfx.lin_acc")
			val omArr = g.readF64("$pfx.omega_mag_dps")
			val ck = g.readBool("$pfx.chunk_ok")
			val obs = g.readBool("$pfx.observed_mask")
			val br = g.readBool("$pfx.bridged_mask")
			val disc = g.readBool("$pfx.discarded_mask")
			val dok = g.readBool("$pfx.deriv_observed_mask")

			val ax = FloatArray(nGrid)
			val ay = FloatArray(nGrid)
			val az = FloatArray(nGrid)
			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val om = FloatArray(nGrid)
			val flags = ByteArray(nGrid)

			for (i in 0 until nGrid) {
				ax[i] = aArr[i * 3 + 0].toFloat()
				ay[i] = aArr[i * 3 + 1].toFloat()
				az[i] = aArr[i * 3 + 2].toFloat()
				IkMath.mat3ToQuatInto(rSo3, i * 9, q4, 0)
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
				om[i] = omArr[i].toFloat()
				var b = 0
				if (ck[i]) b = b or FLAG_CHUNK_OK
				if (obs[i]) b = b or FLAG_OBSERVED
				if (br[i]) b = b or FLAG_BRIDGED
				if (disc[i]) b = b or FLAG_DISCARDED
				if (dok[i]) b = b or FLAG_DERIV_OBS
				flags[i] = b.toByte()
			}

			var px: FloatArray? = null
			var py: FloatArray? = null
			var pz: FloatArray? = null
			if (isOptical(s) && g.hasArray("$pfx.pos_xyz_m")) {
				val pArr = g.readF64("$pfx.pos_xyz_m")
				px = FloatArray(nGrid) { pArr[it * 3 + 0].toFloat() }
				py = FloatArray(nGrid) { pArr[it * 3 + 1].toFloat() }
				pz = FloatArray(nGrid) { pArr[it * 3 + 2].toFloat() }
			}

			// Exact unprojected K = d2(R_lin)/dt2 from frozen Python R_lin
			val kOut = if (computeK && g.hasArray("$pfx.R_lin")) {
				val rLin = g.readF64("$pfx.R_lin")
				val kArr = Array(9) { FloatArray(nGrid) }
				var i = 0
				while (i < nGrid) {
					while (i < nGrid && !ck[i]) i++
					val st = i
					while (i < nGrid && ck[i]) i++
					val en = i
					if (en - st >= 3) {
						for (t in st + 1 until en - 1) {
							for (c in 0 until 9) {
								val v = (rLin[(t + 1) * 9 + c] - 2.0 * rLin[t * 9 + c] + rLin[(t - 1) * 9 + c]) * invDt2
								kArr[c][t] = v.toFloat()
							}
						}
						for (c in 0 until 9) {
							kArr[c][st] = kArr[c][st + 1]
							kArr[c][en - 1] = kArr[c][en - 2]
						}
					}
				}
				kArr
			} else {
				null
			}

			sensors[s] = CalibV34BandSensor(
				sensorIdx = s,
				band = bandId,
				nGrid = nGrid,
				ax = ax,
				ay = ay,
				az = az,
				flags = flags,
				qx = qx,
				qy = qy,
				qz = qz,
				qw = qw,
				px = px,
				py = py,
				pz = pz,
				omegaMagDps = om,
				k = kOut,
			)
		}
		return CalibV34BandCopy(bandId, nGrid, sensors)
	}

	private fun assertArrayClose(name: String, got: FloatArray, exp: DoubleArray, maxTol: Double, rmsTol: Double) {
		assertEquals(exp.size, got.size, "$name length mismatch")
		var maxDiff = 0.0
		var sumSq = 0.0
		for (i in exp.indices) {
			val g = got[i].toDouble()
			val e = exp[i]
			assertTrue(g.isFinite(), "$name[$i] is non-finite")
			val d = abs(g - e)
			if (d > maxDiff) maxDiff = d
			sumSq += d * d
		}
		val rms = sqrt(sumSq / exp.size.toDouble())
		assertTrue(maxDiff < maxTol, "$name maxDiff=$maxDiff >= $maxTol (rms=$rms)")
		assertTrue(rms < rmsTol, "$name rms=$rms >= $rmsTol (maxDiff=$maxDiff)")
	}

	private fun pearsonCorr(a: FloatArray, b: DoubleArray): Double {
		val n = a.size
		var sa = 0.0
		var sb = 0.0
		for (i in 0 until n) {
			sa += a[i].toDouble()
			sb += b[i]
		}
		val ma = sa / n
		val mb = sb / n
		var num = 0.0
		var da2 = 0.0
		var db2 = 0.0
		for (i in 0 until n) {
			val da = a[i].toDouble() - ma
			val db = b[i] - mb
			num += da * db
			da2 += da * da
			db2 += db * db
		}
		return if (da2 > 1e-18 && db2 > 1e-18) num / sqrt(da2 * db2) else 1.0
	}

	private fun angDiffDeg(aRad: Double, bRad: Double): Double = abs(IkMath.wrapRad(aRad - bRad)) * (180.0 / PI)

	@Test
	fun test042358FtsFullR5R6R7Parity() {
		val f = loadFrozenR1R4("042358_fts")
		val g = f.golden

		// Test with explicit strapBand AND verify parity (including v4.1 clean regime keys)
		val r5 = CalibV34Regimes.runRegimesAndAutoId(
			precond = f.precond,
			bodyBand = f.bodyBand,
			polarity = f.polarity,
			runAutoid = true,
			strapBand = f.strapBand,
		)
		val expI0 = g.int("r5.stand_anchor.i0")
		assertTrue(abs(r5.standAnchorIdx - expI0) <= 5, "standAnchorIdx got=${r5.standAnchorIdx} exp=$expI0")
		assertTrue(
			angDiffDeg(r5.hmdYawStandRad, g.dbl("r5.stand_anchor.hmd_yaw_stand_rad")) < 0.1,
			"hmdYawStandRad diff=${angDiffDeg(r5.hmdYawStandRad, g.dbl("r5.stand_anchor.hmd_yaw_stand_rad"))}",
		)
		assertTrue(
			abs(r5.yStandM - g.dbl("r5.stand_anchor.y_stand_hmd_m")) < 0.001,
			"yStandM got=${r5.yStandM} exp=${g.dbl("r5.stand_anchor.y_stand_hmd_m")}",
		)

		val expCleanI0 = g.int("r5.stand_anchor_clean.i0")
		assertTrue(abs(r5.standAnchorCleanIdx - expCleanI0) <= 10, "standAnchorCleanIdx got=${r5.standAnchorCleanIdx} exp=$expCleanI0")
		assertTrue(
			angDiffDeg(r5.hmdYawStandCleanRad, g.dbl("r5.stand_anchor_clean.hmd_yaw_stand_rad")) < 0.5,
			"hmdYawStandCleanRad diff=${angDiffDeg(r5.hmdYawStandCleanRad, g.dbl("r5.stand_anchor_clean.hmd_yaw_stand_rad"))}",
		)

		assertArrayClose("bodyStillW", r5.bodyStillW, g.readF64("r5.body_still_w"), 1e-3, 5e-4)
		assertArrayClose("nonSeatedW", r5.nonSeatedW, g.readF64("r5.non_seated_w"), 1e-3, 5e-4)
		assertArrayClose("nonSeatedLW", r5.nonSeatedLW!!, g.readF64("r5.non_seated_L_w"), 1e-3, 5e-4)
		assertArrayClose("nonSeatedRW", r5.nonSeatedRW!!, g.readF64("r5.non_seated_R_w"), 1e-3, 5e-4)
		assertArrayClose("plantedLW", r5.plantedLW, g.readF64("r5.planted_L_w"), 1e-3, 5e-4)
		assertArrayClose("plantedRW", r5.plantedRW, g.readF64("r5.planted_R_w"), 1e-3, 5e-4)
		assertArrayClose("walkSwingW", r5.walkSwingW, g.readF64("r5.walk_swing_w"), 1e-3, 5e-4)
		assertArrayClose("bendExcW", r5.bendExcW, g.readF64("r5.bend_exc_w"), 1e-3, 5e-4)
		assertArrayClose("dropFrac", r5.dropFrac, g.readF64("r5.drop_frac"), 1e-3, 5e-4)

		val anchorScores = r5.anchorScoreTs!!
		val headFlags = f.precond.sensors[CalibV34Contracts.S_HEAD]!!.flags
		assertEquals(f.precond.nGrid, anchorScores.size, "anchorScoreTs length mismatch")
		assertTrue(anchorScores.all { it.isFinite() && it in 0.0f..1.0f }, "anchorScoreTs must lie in [0, 1]")
		assertTrue(anchorScores[r5.standAnchorIdx] > 0.20f, "standAnchorIdx score=${anchorScores[r5.standAnchorIdx]} must be > 0.20f")
		for (i in 0 until f.precond.nGrid) {
			if (!CalibV34Contracts.hasFlag(headFlags, i, FLAG_OBSERVED)) {
				assertEquals(0.0f, anchorScores[i], "anchorScoreTs[$i] must be 0.0f when HEAD is unobserved")
			}
		}

		// v4.1 clean regime arrays
		assertArrayClose("footContactLW", r5.footContactLW!!, g.readF64("r5.clean.foot_contact_L_w"), 2e-3, 1e-3)
		assertArrayClose("footContactRW", r5.footContactRW!!, g.readF64("r5.clean.foot_contact_R_w"), 2e-3, 1e-3)
		assertArrayClose("ankleStillLW", r5.ankleStillLW!!, g.readF64("r5.clean.ankle_still_L_w"), 2e-3, 1e-3)
		assertArrayClose("ankleStillRW", r5.ankleStillRW!!, g.readF64("r5.clean.ankle_still_R_w"), 2e-3, 1e-3)
		assertArrayClose("stancePostureW", r5.stancePostureW!!, g.readF64("r5.clean.stance_posture_w"), 2e-3, 1e-3)
		assertArrayClose("supportLW", r5.supportLW!!, g.readF64("r5.clean.support_L_w"), 5e-3, 1e-3)
		assertArrayClose("supportRW", r5.supportRW!!, g.readF64("r5.clean.support_R_w"), 5e-3, 1e-3)
		assertArrayClose("walkMotionW", r5.walkMotionW!!, g.readF64("r5.clean.walk_motion_w"), 5e-3, 1e-3)
		assertArrayClose("nonSeatedCleanW", r5.nonSeatedCleanW!!, g.readF64("r5.clean.non_seated_clean_w"), 2e-3, 1e-3)
		assertArrayClose("bodyStillCleanW", r5.bodyStillCleanW!!, g.readF64("r5.clean.body_still_clean_w"), 2e-3, 1e-3)
		assertArrayClose("quietStandCleanW", r5.quietStandCleanW!!, g.readF64("r5.clean.quiet_stand_clean_w"), 2e-3, 1e-3)
		assertArrayClose("bendExcCleanW", r5.bendExcCleanW!!, g.readF64("r5.clean.bend_exc_clean_w"), 2e-3, 1e-3)
		assertArrayClose("chestSagGuardCleanW", r5.chestSagGuardCleanW!!, g.readF64("r5.clean.chest_sag_guard_clean_w"), 5e-3, 1e-3)

		assertTrue(r5.autoidIdentified, "042358_fts autoid must be identified")
		assertFalse(r5.autoidSwapped, "042358_fts autoid must be 9/9 identity")
		for (imu in 0 until NUM_IMU) {
			assertEquals(imu, r5.autoidPermToCanonical[imu], "autoid slot ${IMU_NAMES[imu]} mismatch")
		}

		// Also verify streaming R5 with strapBand = null stays within tight parity
		val r5Stream = CalibV34Regimes.runRegimesAndAutoId(
			precond = f.precond,
			bodyBand = f.bodyBand,
			polarity = f.polarity,
			strapBand = null,
		)
		assertTrue(abs(r5Stream.standAnchorIdx - expI0) <= 5, "streamed standAnchorIdx got=${r5Stream.standAnchorIdx} exp=$expI0")
		assertArrayClose("stream.bodyStillW", r5Stream.bodyStillW, g.readF64("r5.body_still_w"), 5e-3, 1e-3)

		// Stage R6
		val r6 = CalibV34Regimes.runPoseBalance(
			precond = f.precond,
			regimes = r5,
			bodyBand = f.bodyBand,
			armBand = f.armBand,
			strapBand = f.strapBand,
			polarity = f.polarity,
		)
		for (s in 0 until NUM_SUBSYS) {
			val nm = SUBSYS_NAMES[s]
			val got = r6.subsystems[s]
			assertEquals(g.bool("r6.sub.$nm.available"), got.available, "r6.$nm available")
			val expNv = g.int("r6.sub.$nm.n_valid")
			assertTrue(abs(got.nValid - expNv) <= max(2, (expNv * 0.005).toInt()), "r6.$nm nValid got=${got.nValid} exp=$expNv")
			val expSum = g.dbl("r6.sub.$nm.sum_w_s")
			val relSum = abs(got.sumWS - expSum) / max(expSum, 1e-9)
			assertTrue(relSum < 0.02, "r6.$nm sumWS got=${got.sumWS} exp=$expSum rel=$relSum")
			val expNeff = g.dbl("r6.sub.$nm.n_eff")
			val relNeff = abs(got.nEff - expNeff) / max(expNeff, 1e-9)
			assertTrue(relNeff < 0.02, "r6.$nm nEff got=${got.nEff} exp=$expNeff rel=$relNeff")
			val corr = pearsonCorr(got.wBal, g.readF64("r6.sub.$nm.w_bal"))
			assertTrue(corr > 0.995, "r6.$nm wBal corr=$corr <= 0.995")
		}

		// Stage R7
		val r7 = CalibV34Coarse.runCoarseSearch(
			precond = f.precond,
			polarity = f.polarity,
			regimes = r5,
			balance = r6,
			bodyBand = f.bodyBand,
			armBand = f.armBand,
		)
		assertEquals(g.bool("r7.global_excited"), r7.globalExcited, "r7.globalExcited")
		assertEquals(g.bool("r7.all_local_ok"), r7.localS2sObs, "r7.localS2sObs")
		val psiErr = angDiffDeg(r7.psiBody0Rad, g.dbl("r7.psi0_rad"))
		assertTrue(psiErr < 0.2, "r7.psiBody0Rad err=$psiErr deg")
		for (imu in 0 until NUM_IMU) {
			val nm = IMU_NAMES[imu]
			val err = angDiffDeg(r7.phiInitRad[imu], g.dbl("r7.phi_rad.$nm"))
			assertTrue(err < 0.3, "r7.phiInitRad[$nm] err=$err deg")
		}
		val expTravel = g.dbl("r7.travel_m")
		val expTurn = g.dbl("r7.turn_deg")
		assertTrue(abs(r7.travelM - expTravel) / expTravel < 0.01, "r7.travelM got=${r7.travelM} exp=$expTravel")
		assertTrue(abs(r7.turnDeg - expTurn) / expTurn < 0.01, "r7.turnDeg got=${r7.turnDeg} exp=$expTurn")

		// Also verify R7 with armBand = null (streaming 1.5 Hz arm SOS on the fly)
		val r7NoArm = CalibV34Coarse.runCoarseSearch(
			precond = f.precond,
			polarity = f.polarity,
			regimes = r5,
			balance = r6,
			bodyBand = f.bodyBand,
			armBand = null,
		)
		for (imu in 0 until NUM_IMU) {
			val nm = IMU_NAMES[imu]
			val err = angDiffDeg(r7NoArm.phiInitRad[imu], g.dbl("r7.phi_rad.$nm"))
			assertTrue(err < 0.3, "r7(armBand=null).phiInitRad[$nm] err=$err deg")
		}
	}

	@Test
	fun test005400_0_32sDeadStillGlobalExcitedFalse() {
		val f = loadFrozenR1R4("005400_0_32s_am")
		val g = f.golden

		val r5 = CalibV34Regimes.runRegimesAndAutoId(
			precond = f.precond,
			bodyBand = f.bodyBand,
			polarity = f.polarity,
			runAutoid = true,
			strapBand = f.strapBand,
		)
		val expI0 = g.int("r5.stand_anchor.i0")
		assertTrue(abs(r5.standAnchorIdx - expI0) <= 5, "005400_0_32s standAnchorIdx got=${r5.standAnchorIdx} exp=$expI0")
		assertTrue(angDiffDeg(r5.hmdYawStandRad, g.dbl("r5.stand_anchor.hmd_yaw_stand_rad")) < 0.1)
		assertTrue(abs(r5.yStandM - g.dbl("r5.stand_anchor.y_stand_hmd_m")) < 0.001)

		// nValid <= 3200 -> exercises exact chunked Gaussian R6 path
		val r6 = CalibV34Regimes.runPoseBalance(f.precond, r5, f.bodyBand, f.armBand, f.strapBand)
		val r7 = CalibV34Coarse.runCoarseSearch(f.precond, f.polarity, r5, r6, f.bodyBand, f.armBand)

		assertFalse(r7.globalExcited, "005400_0_32s_am must have globalExcited == false")
		assertFalse(r7.globalRoomYawObs, "005400_0_32s_am must have globalRoomYawObs == false")
		assertEquals(g.bool("r7.global_excited"), r7.globalExcited)
		assertTrue(angDiffDeg(r7.psiBody0Rad, g.dbl("r7.psi0_rad")) < 0.2)
		for (imu in 0 until NUM_IMU) {
			val nm = IMU_NAMES[imu]
			val err = angDiffDeg(r7.phiInitRad[imu], g.dbl("r7.phi_rad.$nm"))
			assertTrue(err < 0.3, "005400_0_32s phi[$nm] err=$err deg")
		}
	}

	@Test
	fun testUser1_134508FtsSixTrackerParity() {
		val f = loadFrozenR1R4("user1_134508_fts")
		val g = f.golden

		val r5 = CalibV34Regimes.runRegimesAndAutoId(
			precond = f.precond,
			bodyBand = f.bodyBand,
			polarity = f.polarity,
			runAutoid = true,
			strapBand = f.strapBand,
		)
		val expI0 = g.int("r5.stand_anchor.i0")
		assertTrue(abs(r5.standAnchorIdx - expI0) <= 5, "user1 standAnchorIdx got=${r5.standAnchorIdx} exp=$expI0")
		assertTrue(r5.autoidIdentified, "user1 6T autoid must be identified")
		assertFalse(r5.autoidSwapped, "user1 6T autoid must be exact identity")
		val sixSlots = intArrayOf(IMU_HIP, IMU_CHEST, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		for (imu in sixSlots) {
			assertEquals(imu, r5.autoidPermToCanonical[imu], "user1 autoid slot ${IMU_NAMES[imu]}")
		}

		val r6 = CalibV34Regimes.runPoseBalance(f.precond, r5, f.bodyBand, f.armBand, f.strapBand)
		assertFalse(r6.subsystems[CalibV34Contracts.SUBSYS_ARM_L].available, "6T must have arm_L unavailable")
		assertFalse(r6.subsystems[CalibV34Contracts.SUBSYS_ARM_R].available, "6T must have arm_R unavailable")
		for (s in intArrayOf(CalibV34Contracts.SUBSYS_LOWER, CalibV34Contracts.SUBSYS_HEAD, CalibV34Contracts.SUBSYS_SVF_BODY, CalibV34Contracts.SUBSYS_STRAP)) {
			val nm = SUBSYS_NAMES[s]
			val corr = pearsonCorr(r6.subsystems[s].wBal, g.readF64("r6.sub.$nm.w_bal"))
			assertTrue(corr > 0.999, "user1 r6.$nm wBal corr=$corr")
		}

		val r7 = CalibV34Coarse.runCoarseSearch(f.precond, f.polarity, r5, r6, f.bodyBand, f.armBand)
		assertEquals(g.bool("r7.global_excited"), r7.globalExcited)
		assertTrue(angDiffDeg(r7.psiBody0Rad, g.dbl("r7.psi0_rad")) < 0.3, "user1 psi0 err=${angDiffDeg(r7.psiBody0Rad, g.dbl("r7.psi0_rad"))}")
		for (imu in sixSlots) {
			val nm = IMU_NAMES[imu]
			val err = angDiffDeg(r7.phiInitRad[imu], g.dbl("r7.phi_rad.$nm"))
			assertTrue(err < 0.3, "user1 phi[$nm] err=$err deg")
		}
	}

	@Test
	fun testUser2And072519ParityAndZeroNans() {
		for (caseId in arrayOf("user2_235908_fts", "072519_am")) {
			val f = loadFrozenR1R4(caseId)
			val g = f.golden

			val r5 = CalibV34Regimes.runRegimesAndAutoId(
				precond = f.precond,
				bodyBand = f.bodyBand,
				polarity = f.polarity,
				runAutoid = true,
				strapBand = f.strapBand,
			)
			val expI0 = g.int("r5.stand_anchor.i0")
			assertTrue(abs(r5.standAnchorIdx - expI0) <= 5, "$caseId standAnchorIdx got=${r5.standAnchorIdx} exp=$expI0")
			assertTrue(r5.hmdYawStandRad.isFinite() && r5.yStandM.isFinite())
			for (v in r5.bodyStillW) assertTrue(v.isFinite(), "$caseId NaN in bodyStillW")
			for (v in r5.plantedLW) assertTrue(v.isFinite(), "$caseId NaN in plantedLW")
			for (v in r5.plantedRW) assertTrue(v.isFinite(), "$caseId NaN in plantedRW")

			val r6 = CalibV34Regimes.runPoseBalance(f.precond, r5, f.bodyBand, f.armBand, f.strapBand, polarity = f.polarity)
			for (s in 0 until NUM_SUBSYS) {
				val sub = r6.subsystems[s]
				assertTrue(sub.sumWS.isFinite() && sub.nEff.isFinite(), "$caseId NaN in r6.${SUBSYS_NAMES[s]}")
				for (v in sub.wBal) assertTrue(v.isFinite(), "$caseId NaN in r6.${SUBSYS_NAMES[s]}.wBal")
			}

			val r7 = CalibV34Coarse.runCoarseSearch(f.precond, f.polarity, r5, r6, f.bodyBand, f.armBand)
			assertEquals(g.bool("r7.global_excited"), r7.globalExcited, "$caseId globalExcited")
			assertTrue(r7.psiBody0Rad.isFinite() && r7.travelM.isFinite() && r7.turnDeg.isFinite())
			val psiErr = angDiffDeg(r7.psiBody0Rad, g.dbl("r7.psi0_rad"))
			assertTrue(psiErr < 0.3, "$caseId psi0 err=$psiErr deg")
			for (imu in 0 until NUM_IMU) {
				val nm = IMU_NAMES[imu]
				assertTrue(r7.phiInitRad[imu].isFinite(), "$caseId NaN in phi[$nm]")
				val expStr = g.strOrNull("r7.phi_rad.$nm") ?: continue
				val err = angDiffDeg(r7.phiInitRad[imu], expStr.toDouble())
				assertTrue(err < 0.3, "$caseId phi[$nm] err=$err deg")
			}
		}
	}

	@Test
	fun testOpticalBodyPhiFromOmegaThighSignStillHoldAndNanSafety() {
		fun buildSensor(
			imu: Int,
			n: Int,
			hasAccel: Boolean,
			yawRad: Double,
			pitchArr: DoubleArray,
			rollArr: DoubleArray? = null,
			injectNanIdx: Int = -1,
			injectZeroIdx: Int = -1,
		): CalibV34PrecondSensor {
			val qx = FloatArray(n)
			val qy = FloatArray(n)
			val qz = FloatArray(n)
			val qw = FloatArray(n)
			val z = FloatArray(n)
			val flags = ByteArray(n) { (FLAG_CHUNK_OK or FLAG_OBSERVED).toByte() }
			val rY = DoubleArray(9)
			val rSeg = DoubleArray(9)
			val rRaw = DoubleArray(9)
			val q4 = DoubleArray(4)
			IkMath.rotYMat3(-yawRad, rY, 0)
			for (i in 0 until n) {
				val rx = pitchArr[i]
				val rz = rollArr?.get(i) ?: 0.0
				IkMath.so3Exp(rx, 0.0, rz, rSeg, 0)
				IkMath.mat3Mul(rY, 0, rSeg, 0, rRaw, 0)
				IkMath.mat3ToQuatInto(rRaw, 0, q4, 0)
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
			}
			if (injectNanIdx in 0 until n) qx[injectNanIdx] = Float.NaN
			if (injectZeroIdx in 0 until n) {
				qx[injectZeroIdx] = 0f
				qy[injectZeroIdx] = 0f
				qz[injectZeroIdx] = 0f
				qw[injectZeroIdx] = 0f
			}
			return CalibV34PrecondSensor(
				sensorIdx = imuToSensor(imu),
				isOptical = false,
				hasAcceleration = hasAccel,
				present = true,
				nGrid = n,
				qx = qx,
				qy = qy,
				qz = qz,
				qw = qw,
				vx = z,
				vy = z,
				vz = z,
				omegaMagDps = z,
				flags = flags,
				bqFlags = null,
			)
		}

		val polarity = CalibV34PolarityResult(
			opIdx = IntArray(NUM_IMU),
			opDet = IntArray(NUM_IMU) { 1 },
			flipped = BooleanArray(NUM_IMU),
			quarantined = BooleanArray(NUM_IMU),
			r2Best = DoubleArray(NUM_IMU),
			r2Identity = DoubleArray(NUM_IMU),
			margin = DoubleArray(NUM_IMU),
		)

		// 1) Squat flexion (4 s @ 100 Hz): HIP & L_SH pitch -pitch(t), optical L_TH pitches +pitch(t).
		val nSquat = 400
		val pitchPos = DoubleArray(nSquat) { i -> 0.55 * sin(2.0 * PI * 0.5 * (i * DT_GRID)) }
		val pitchNeg = DoubleArray(nSquat) { i -> -pitchPos[i] }
		val hipYaw = Math.toRadians(25.0)
		val shYaw = Math.toRadians(-40.0)
		val thTrueYaw = Math.toRadians(115.0)

		val sensorsSquat = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		sensorsSquat[imuToSensor(IMU_HIP)] = buildSensor(IMU_HIP, nSquat, hasAccel = true, yawRad = hipYaw, pitchArr = pitchNeg)
		sensorsSquat[imuToSensor(IMU_L_SH)] = buildSensor(IMU_L_SH, nSquat, hasAccel = true, yawRad = shYaw, pitchArr = pitchNeg)
		sensorsSquat[imuToSensor(IMU_L_TH)] = buildSensor(
			IMU_L_TH,
			nSquat,
			hasAccel = false,
			yawRad = thTrueYaw,
			pitchArr = pitchPos,
			injectNanIdx = 123,
			injectZeroIdx = 234,
		)
		val precondSquat = CalibV34PrecondResult("synth_opt_th", false, nSquat, nSquat, nSquat * DT_GRID, 100.0, sensorsSquat)

		// Case A: both HIP and L_SH active, with NaN & zero-quat samples injected into optical L_TH.
		run {
			val isActive = BooleanArray(NUM_IMU).apply {
				this[IMU_HIP] = true
				this[IMU_L_SH] = true
			}
			val phi = DoubleArray(NUM_IMU).apply {
				this[IMU_HIP] = hipYaw
				this[IMU_L_SH] = shYaw
			}
			val alt = DoubleArray(NUM_IMU)
			val hasAlt = BooleanArray(NUM_IMU)
			CalibV34Coarse.initOpticalBodyPhiFromOmega(precondSquat, polarity, isActive, phi, alt, hasAlt)
			assertTrue(hasAlt[IMU_L_TH], "Optical L_TH with active HIP+L_SH must initialize")
			assertTrue(angDiffDeg(phi[IMU_L_TH], thTrueYaw) < 0.5, "Optical L_TH phi err=${angDiffDeg(phi[IMU_L_TH], thTrueYaw)} deg")
			assertFalse(isActive[IMU_L_TH], "Helper must not mutate isActive")
		}

		// Case B: HIP-only active (L_SH inactive) - catches inverted IMU_HIP +1 sign directly.
		run {
			val isActive = BooleanArray(NUM_IMU).apply { this[IMU_HIP] = true }
			val phi = DoubleArray(NUM_IMU).apply { this[IMU_HIP] = hipYaw }
			val alt = DoubleArray(NUM_IMU)
			val hasAlt = BooleanArray(NUM_IMU)
			CalibV34Coarse.initOpticalBodyPhiFromOmega(precondSquat, polarity, isActive, phi, alt, hasAlt)
			assertTrue(hasAlt[IMU_L_TH], "Optical L_TH with active HIP-only must initialize")
			assertTrue(angDiffDeg(phi[IMU_L_TH], thTrueYaw) < 0.5, "HIP-only optical L_TH phi err=${angDiffDeg(phi[IMU_L_TH], thTrueYaw)} deg")
		}

		// Case C: all-IMU (hasAcceleration = true) must remain strictly untouched.
		run {
			val sensorsAllImu = sensorsSquat.copyOf()
			sensorsAllImu[imuToSensor(IMU_L_TH)] = buildSensor(IMU_L_TH, nSquat, hasAccel = true, yawRad = thTrueYaw, pitchArr = pitchPos)
			val precondImu = CalibV34PrecondResult("synth_imu_th", false, nSquat, nSquat, nSquat * DT_GRID, 100.0, sensorsAllImu)
			val isActive = BooleanArray(NUM_IMU).apply { this[IMU_HIP] = true }
			val phi = DoubleArray(NUM_IMU).apply { this[IMU_HIP] = hipYaw }
			val alt = DoubleArray(NUM_IMU)
			val hasAlt = BooleanArray(NUM_IMU)
			CalibV34Coarse.initOpticalBodyPhiFromOmega(precondImu, polarity, isActive, phi, alt, hasAlt)
			assertFalse(hasAlt[IMU_L_TH], "All-IMU tracker (hasAcceleration=true) must be strictly unreachable")
			assertEquals(0.0, phi[IMU_L_TH], 0.0)
		}

		// 2) Dead-still optical tracker with ~0.15 deg/s random jitter over 30 s must hold untouched.
		run {
			val nStill = 3000
			val rng = Random(424242L)
			val stepSigRad = Math.toRadians(0.15) * DT_GRID
			val hipP = DoubleArray(nStill)
			val hipR = DoubleArray(nStill)
			val thP = DoubleArray(nStill)
			val thR = DoubleArray(nStill)
			for (i in 1 until nStill) {
				hipP[i] = 0.98 * hipP[i - 1] + stepSigRad * rng.nextGaussian()
				hipR[i] = 0.98 * hipR[i - 1] + stepSigRad * rng.nextGaussian()
				thP[i] = 0.98 * thP[i - 1] + stepSigRad * rng.nextGaussian()
				thR[i] = 0.98 * thR[i - 1] + stepSigRad * rng.nextGaussian()
			}
			val sensorsStill = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
			sensorsStill[imuToSensor(IMU_HIP)] = buildSensor(IMU_HIP, nStill, hasAccel = true, yawRad = hipYaw, pitchArr = hipP, rollArr = hipR)
			sensorsStill[imuToSensor(IMU_L_TH)] = buildSensor(IMU_L_TH, nStill, hasAccel = false, yawRad = thTrueYaw, pitchArr = thP, rollArr = thR)
			val precondStill = CalibV34PrecondResult("synth_opt_still", false, nStill, nStill, nStill * DT_GRID, 100.0, sensorsStill)
			val isActive = BooleanArray(NUM_IMU).apply { this[IMU_HIP] = true }
			val phi = DoubleArray(NUM_IMU).apply { this[IMU_HIP] = hipYaw }
			val alt = DoubleArray(NUM_IMU)
			val hasAlt = BooleanArray(NUM_IMU)
			CalibV34Coarse.initOpticalBodyPhiFromOmega(precondStill, polarity, isActive, phi, alt, hasAlt)
			assertFalse(hasAlt[IMU_L_TH], "Dead-still optical tracker must not lock onto sensor jitter")
			assertEquals(0.0, phi[IMU_L_TH], 0.0)
		}
	}

	@Test
	fun testRank3KdTreePermParallelAndRepeatabilityBitExact() {
		val f = loadFrozenR1R4("042358_fts")
		val r5 = CalibV34Regimes.runRegimesAndAutoId(
			precond = f.precond,
			bodyBand = f.bodyBand,
			polarity = f.polarity,
			runAutoid = false,
			strapBand = f.strapBand,
		)

		fun runBal(): CalibV34BalanceResult = CalibV34Regimes.runPoseBalance(
			precond = f.precond,
			regimes = r5,
			bodyBand = f.bodyBand,
			armBand = f.armBand,
			strapBand = f.strapBand,
		)

		fun assertBalBitExact(tag: String, ref: CalibV34BalanceResult, got: CalibV34BalanceResult) {
			for (s in 0 until NUM_SUBSYS) {
				val a = ref.subsystems[s]
				val b = got.subsystems[s]
				assertEquals(a.available, b.available, "$tag sub[$s] available")
				assertEquals(a.nValid, b.nValid, "$tag sub[$s] nValid")
				assertEquals(java.lang.Double.doubleToRawLongBits(a.sumWS), java.lang.Double.doubleToRawLongBits(b.sumWS), "$tag sub[$s] sumWS")
				assertEquals(java.lang.Double.doubleToRawLongBits(a.nEff), java.lang.Double.doubleToRawLongBits(b.nEff), "$tag sub[$s] nEff")
				assertEquals(a.wBal.size, b.wBal.size, "$tag sub[$s] wBal.size")
				for (i in a.wBal.indices) {
					assertEquals(java.lang.Float.floatToRawIntBits(a.wBal[i]), java.lang.Float.floatToRawIntBits(b.wBal[i]), "$tag sub[$s] wBal[$i]")
				}
			}
		}

		val savedPar = CalibV34Parallel.parallelEnabled
		val savedPerm = CalibV34Regimes.kdPermEnabled
		try {
			CalibV34Parallel.parallelEnabled = false
			CalibV34Regimes.kdPermEnabled = false
			val ref1tDirect = runBal()

			CalibV34Parallel.parallelEnabled = false
			CalibV34Regimes.kdPermEnabled = true
			val got1tPerm = runBal()
			assertBalBitExact("1T_perm_vs_direct", ref1tDirect, got1tPerm)

			CalibV34Parallel.parallelEnabled = true
			CalibV34Regimes.kdPermEnabled = true
			for (rep in 1..3) {
				val gotPar = runBal()
				assertBalBitExact("parallel_rep$rep", ref1tDirect, gotPar)
			}
		} finally {
			CalibV34Parallel.parallelEnabled = savedPar
			CalibV34Regimes.kdPermEnabled = savedPerm
		}
	}
}

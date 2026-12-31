package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.OPT_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.OPT_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.OPT_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_SH
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 1 (`R1..R4`) golden-parity and synthetic invariant suite covering
 * [CalibV34Precond] and [CalibV34Polarity].
 *
 * Execution tier: Tier 1 (golden parity + synthetic math invariants, parallel-safe, zero shared state).
 * Headroom budget: 1 thread, <= 64 MiB transient heap, < 10 s runtime.
 */
class CalibV34PrecondParityTest {

	@Test
	fun test042358FtsFullBandPolarityAccelBiasAndCtrlFaultParity() {
		val g = CalibV34GoldenCase.open("042358_fts")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		try {
			assertEquals(g.int("input.n_grid"), precond.nGrid, "042358_fts nGrid")

			val bodyCopy = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
			val pol: CalibV34PolarityResult
			try {
				pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyCopy)
				for (imu in 0 until NUM_IMU) {
					val nm = IMU_NAMES[imu]
					assertFalse(pol.flipped[imu], "042358 $nm unexpected flip")
					assertFalse(pol.quarantined[imu], "042358 $nm unexpected quarantine")
					assertEquals(0, pol.opIdx[imu], "042358 $nm opIdx")
					assertEquals(1, pol.opDet[imu], "042358 $nm opDet")
				}
			} finally {
				bodyCopy.release()
			}

			// Apply v4.1 vertical (+Y) accel bias compensation & controller glide-fault hygiene masks
			CalibV34Precond.estimateAndApplyVerticalAccelBias(precond, pol)
			CalibV34Precond.populateCtrlGlideMasksR4(precond, src)
			for (imu in 0 until NUM_IMU) {
				val nm = IMU_NAMES[imu]
				assertEquals(g.str("r4.accel_bias.$nm.reason"), precond.accelBiasReason[imu], "042358 accel_bias.$nm.reason")
				val expY = g.dbl("r4.accel_bias.$nm.applied_y")
				assertEquals(expY, precond.accelBiasAppliedYMps2[imu], 2e-3, "042358 accel_bias.$nm.applied_y")
			}
			assertNotNull(precond.ctrlFaultKeepL)
			assertNotNull(precond.ctrlFaultKeepR)
			assertEquals(g.int("r4.ctrl_fault.L_CTRL.n_flagged"), precond.ctrlFaultFlaggedCountL, "042358 ctrl_fault.L_CTRL")
			assertEquals(g.int("r4.ctrl_fault.R_CTRL.n_flagged"), precond.ctrlFaultFlaggedCountR, "042358 ctrl_fault.R_CTRL")

			val bands = intArrayOf(BAND_GEOM, BAND_BODY_3_5HZ, BAND_ARM_1_5HZ, BAND_STRAP_4_2HZ)
			for (band in bands) {
				val bName = BAND_NAMES[band]
				val wantK = (band == BAND_BODY_3_5HZ)
				val copy = CalibV34Precond.buildBandCopy(
					precond,
					band,
					includeQuat = true,
					includeK = wantK,
				)
				try {
					for (s in 0 until NUM_SENSORS) {
						val sName = SENSOR_NAMES[s]
						val bs = copy.sensors[s]
						assertNotNull(bs, "$bName.$sName band sensor missing")
						verifyBandSensorAgainstGolden(g, bName, sName, bs!!, checkK = wantK)
					}
				} finally {
					copy.release()
				}
			}
		} finally {
			precond.release()
		}
	}

	@Test
	fun testSyntheticGapFillerWhittakerAndLinear() {
		// Verify local Whittaker gap filler matches exact linear trend and never extrapolates
		val n = 120
		val vx = FloatArray(n) { (it * 0.02 + 1.0).toFloat() }
		val vy = FloatArray(n) { (it * -0.01 + 2.0).toFloat() }
		val vz = FloatArray(n) { (it * 0.005 - 0.5).toFloat() }
		val miss = BooleanArray(n)
		for (i in 0 until 3) miss[i] = true // leading edge: must NOT extrapolate
		for (i in 50 until 60) {
			miss[i] = true
			vx[i] = Float.NaN
			vy[i] = Float.NaN
			vz[i] = Float.NaN
		}
		val est = CalibV34GapFiller.fillVec3GapWhittakerInPlace(vx, vy, vz, miss)
		for (i in 0 until 3) assertFalse(est[i], "must not extrapolate leading edge")
		for (i in 50 until 60) {
			assertTrue(est[i], "internal gap tick $i must be filled")
			assertEquals(i * 0.02 + 1.0, vx[i].toDouble(), 1e-4, "whittaker vx[$i]")
			assertEquals(i * -0.01 + 2.0, vy[i].toDouble(), 1e-4, "whittaker vy[$i]")
			assertEquals(i * 0.005 - 0.5, vz[i].toDouble(), 1e-4, "whittaker vz[$i]")
		}

		val ax = FloatArray(n) { (it * 0.1).toFloat() }
		val ay = FloatArray(n) { (it * -0.2).toFloat() }
		val az = FloatArray(n) { (it * 0.05).toFloat() }
		val missA = BooleanArray(n)
		for (i in 40 until 52) {
			missA[i] = true
			ax[i] = 999f
			ay[i] = 999f
			az[i] = 999f
		}
		val estA = CalibV34GapFiller.fillVec3GapLinearInPlace(ax, ay, az, missA)
		for (i in 40 until 52) {
			assertTrue(estA[i], "linear gap tick $i must be filled")
			assertEquals(i * 0.1, ax[i].toDouble(), 1e-4, "linear ax[$i]")
			assertEquals(i * -0.2, ay[i].toDouble(), 1e-4, "linear ay[$i]")
			assertEquals(i * 0.05, az[i].toDouble(), 1e-4, "linear az[$i]")
		}
	}

	@Test
	fun test005400FtsOpenVrPoseLeadTauParity() {
		val g = CalibV34GoldenCase.open("005400_fts_tau")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		try {
			val tau = CalibV34Precond.applyOpenVrPoseLeadTau(src, precond)
			assertEquals(-0.035, tau[OPT_HEAD], 0.0051, "HEAD tau")
			assertEquals(-0.030, tau[OPT_L_CTRL], 0.0051, "L_CTRL tau")
			assertEquals(-0.030, tau[OPT_R_CTRL], 0.0051, "R_CTRL tau")
			assertEquals(tau[OPT_HEAD], precond.opticalTauBySlotS[OPT_HEAD], 1e-12)
		} finally {
			precond.release()
		}

		// golden_v41/005400_fts_tau uses v4.1 velocity-free HEAD-CHEST tau (-0.034 s, step=2ms,
		// HEAD only), whereas legacy applyOpenVrPoseLeadTau uses pose-vs-vel (-0.035 s, step=5ms).
		val gTauHead = g.dbl("input.openvr_tau.HEAD")
		val precondGolden = CalibV34Precond.preconditionStreams(src)
		try {
			val head = precondGolden.sensors[S_HEAD]!!
			CalibV34Precond.shiftPrecondOpticalInPlace(head, gTauHead)
			val gPos = g.readF64("r1_r4.geom.HEAD.pos_xyz_m")
			val gR = g.readF64("r1_r4.geom.HEAD.R_so3")
			val gObs = g.readBool("r1_r4.geom.HEAD.observed_mask")

			var maxPosErrM = 0.0
			var maxAngDeg = 0.0
			val rK = DoubleArray(9)
			// Skip extreme 5-frame boundary clamp where tau shift clamps at t=0 / t=end
			for (i in 5 until precondGolden.nGrid - 5) {
				if (!gObs[i] || (head.flags[i].toInt() and FLAG_OBSERVED) == 0) continue
				val dx = head.vx[i].toDouble() - gPos[i * 3 + 0]
				val dy = head.vy[i].toDouble() - gPos[i * 3 + 1]
				val dz = head.vz[i].toDouble() - gPos[i * 3 + 2]
				val errM = sqrt(dx * dx + dy * dy + dz * dz)
				if (errM > maxPosErrM) maxPosErrM = errM
				IkMath.quatToMat3(
					head.qx[i].toDouble(),
					head.qy[i].toDouble(),
					head.qz[i].toDouble(),
					head.qw[i].toDouble(),
					rK,
					0,
				)
				val ang = rotAngleDeg(rK, 0, gR, i * 9)
				if (ang > maxAngDeg) maxAngDeg = ang
			}
			assertTrue(maxPosErrM < 0.0005, "005400_fts_tau HEAD pos max err = ${maxPosErrM * 1000.0} mm >= 0.5 mm")
			assertTrue(maxAngDeg < 0.10, "005400_fts_tau HEAD R_so3 max ang = $maxAngDeg deg >= 0.1 deg")
		} finally {
			precondGolden.release()
		}
	}

	@Test
	fun testUser1134508Rz180PolarityParity() {
		val g = CalibV34GoldenCase.open("user1_134508_fts")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
		try {
			val pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyBand)
			assertEquals(3, pol.opIdx[IMU_HIP], "user1 HIP opIdx must be Rz180 (3)")
			assertEquals(1, pol.opDet[IMU_HIP], "user1 HIP opDet")
			assertTrue(pol.flipped[IMU_HIP], "user1 HIP flipped must be true")
			assertFalse(pol.quarantined[IMU_HIP], "user1 HIP quarantined must be false")
			for (imu in 0 until NUM_IMU) {
				if (imu == IMU_HIP) continue
				val nm = IMU_NAMES[imu]
				assertFalse(pol.flipped[imu], "user1 $nm false flip")
				assertFalse(pol.quarantined[imu], "user1 $nm false quarantine")
				assertEquals(0, pol.opIdx[imu], "user1 $nm opIdx")
			}

			CalibV34Precond.estimateAndApplyVerticalAccelBias(precond, pol)
			val hipBs = CalibV34Precond.filterSingleSensorBand(precond.sensors[S_HIP]!!, BAND_BODY_3_5HZ)
			val gAcc = g.readF64("r1_r4.body_3_5hz.HIP.lin_acc")
			val gObs = g.readBool("r1_r4.body_3_5hz.HIP.observed_mask")
			val relRms = vec3RelRms(hipBs.ax, hipBs.ay, hipBs.az, gAcc, hipBs.flags, gObs, FLAG_OBSERVED)
			assertTrue(relRms < 5e-3, "user1 post-refilter HIP.lin_acc relRMS=$relRms >= 5e-3")
		} finally {
			bodyBand.release()
			precond.release()
		}
	}

	@Test
	fun testUser2_235908FtsParity() {
		val g = CalibV34GoldenCase.open("user2_235908_fts")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
		try {
			assertEquals(g.int("input.n_grid"), precond.nGrid, "user2_235908 nGrid")
			val pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyBand)
			for (imu in 0 until NUM_IMU) {
				assertEquals(g.bool("r4.${IMU_NAMES[imu]}.flipped"), pol.flipped[imu], "user2 ${IMU_NAMES[imu]} flipped")
				assertEquals(g.bool("r4.${IMU_NAMES[imu]}.quarantined"), pol.quarantined[imu], "user2 ${IMU_NAMES[imu]} quarantined")
			}
		} finally {
			bodyBand.release()
			precond.release()
		}
	}

	@Test
	fun test051622ImpactMaskParity() {
		val g = CalibV34GoldenCase.open("051622_am")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
		try {
			assertEquals(g.int("input.n_grid"), precond.nGrid, "051622 nGrid")
			val rShGeom = CalibV34Precond.filterSingleSensorBand(precond.sensors[S_R_SH]!!, BAND_GEOM)
			val gDiscGeom = g.readBool("r1_r4.geom.R_SH.discarded_mask")
			val agreeGeom = maskAgreement(rShGeom.flags, FLAG_DISCARDED, gDiscGeom)
			assertTrue(agreeGeom >= 0.999, "051622 geom R_SH discarded agreement=$agreeGeom")
			// Verify the 9.13g impact frames around ~22-23s (raw fr 3749) are actually discarded
			var gDiscCnt = 0
			var kDiscCnt = 0
			var bothDisc = 0
			for (i in 0 until precond.nGrid) {
				val kd = (rShGeom.flags[i].toInt() and FLAG_DISCARDED) != 0
				if (gDiscGeom[i]) gDiscCnt++
				if (kd) kDiscCnt++
				if (gDiscGeom[i] && kd) bothDisc++
			}
			assertTrue(gDiscCnt > 0, "051622 golden R_SH must have discarded impact frames")
			assertTrue(bothDisc >= gDiscCnt - 2, "051622 R_SH discarded overlap $bothDisc vs golden $gDiscCnt (k=$kDiscCnt)")

			val rShBody = bodyBand.sensors[S_R_SH]!!
			val gDiscBody = g.readBool("r1_r4.body_3_5hz.R_SH.discarded_mask")
			val agreeBody = maskAgreement(rShBody.flags, FLAG_DISCARDED, gDiscBody)
			assertTrue(agreeBody >= 0.999, "051622 body_3_5hz R_SH discarded agreement=$agreeBody")

			val pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyBand)
			for (imu in 0 until NUM_IMU) {
				assertFalse(pol.flipped[imu], "051622 ${IMU_NAMES[imu]} unexpected flip")
				assertFalse(pol.quarantined[imu], "051622 ${IMU_NAMES[imu]} unexpected quarantine")
			}
		} finally {
			bodyBand.release()
			precond.release()
		}
	}

	@Test
	fun test072519OpticalJumpMaskParity() {
		val g = CalibV34GoldenCase.open("072519_am")
		val src = CalibV34SlimebinSource(g.resolveSlimebinFile())
		val precond = CalibV34Precond.preconditionStreams(src)
		val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
		try {
			assertEquals(g.int("input.n_grid"), precond.nGrid, "072519 nGrid")
			for (s in intArrayOf(S_HEAD, S_L_CTRL, S_R_CTRL)) {
				val sName = SENSOR_NAMES[s]
				val bsGeom = CalibV34Precond.filterSingleSensorBand(precond.sensors[s]!!, BAND_GEOM)
				val gDiscGeom = g.readBool("r1_r4.geom.$sName.discarded_mask")
				val agreeG = maskAgreement(bsGeom.flags, FLAG_DISCARDED, gDiscGeom)
				assertTrue(agreeG >= 0.999, "072519 geom.$sName discarded agreement=$agreeG")

				val bsBody = bodyBand.sensors[s]!!
				val gDiscBody = g.readBool("r1_r4.body_3_5hz.$sName.discarded_mask")
				val agreeB = maskAgreement(bsBody.flags, FLAG_DISCARDED, gDiscBody)
				assertTrue(agreeB >= 0.999, "072519 body_3_5hz.$sName discarded agreement=$agreeB")
			}
			val pol = CalibV34Polarity.verifyAndFixPolarity(src, precond, bodyBand)
			for (imu in 0 until NUM_IMU) {
				assertFalse(pol.flipped[imu], "072519 ${IMU_NAMES[imu]} unexpected flip")
				assertFalse(pol.quarantined[imu], "072519 ${IMU_NAMES[imu]} unexpected quarantine")
			}
		} finally {
			bodyBand.release()
			precond.release()
		}
	}

	@Test
	fun testSyntheticPrimitivesAndImproperReflectionQuarantine() {
		// 1. d2UniformChunked on quadratic across 2 chunks with gap
		val nD2 = 100
		val srcD2 = FloatArray(nD2)
		val flgD2 = ByteArray(nD2)
		val accTrue = 4.2
		for (i in 0 until 45) {
			val t = i * DT_GRID
			srcD2[i] = (0.5 * accTrue * t * t + 1.3 * t - 0.7).toFloat()
			flgD2[i] = FLAG_CHUNK_OK.toByte()
		}
		for (i in 55 until 100) {
			val t = (i - 55) * DT_GRID
			srcD2[i] = (-0.5 * accTrue * t * t + 0.4 * t + 2.0).toFloat()
			flgD2[i] = FLAG_CHUNK_OK.toByte()
		}
		val dstD2 = FloatArray(nD2)
		CalibV34Precond.d2UniformChunked(srcD2, flgD2, dstD2)
		for (i in 0 until 45) {
			assertEquals(accTrue, dstD2[i].toDouble(), 5e-3, "d2 chunk1[$i]")
		}
		for (i in 45 until 55) {
			assertEquals(0.0, dstD2[i].toDouble(), 1e-12, "d2 gap[$i]")
		}
		for (i in 55 until 100) {
			assertEquals(-accTrue, dstD2[i].toDouble(), 5e-3, "d2 chunk2[$i]")
		}

		// 2. CubicSpline (not-a-knot exact on cubic; natural exact on linear + knot interpolation)
		val knots = doubleArrayOf(0.0, 0.27, 0.85, 1.9, 2.6, 3.8)
		val yCubic = DoubleArray(knots.size) { k ->
			val x = knots[k]
			2.0 * x * x * x - 3.0 * x * x + 0.5 * x - 1.0
		}
		val tQ = DoubleArray(39) { it * 0.1 }
		val evalCubic = CalibV34Precond.evalCubicSpline(knots, 0, knots.size, yCubic, notAKnot = true, tQuery = tQ)
		for (i in tQ.indices) {
			val x = tQ[i]
			val expected = 2.0 * x * x * x - 3.0 * x * x + 0.5 * x - 1.0
			assertEquals(expected, evalCubic[i], 1e-11, "not-a-knot cubic[$i]")
		}
		val yLin = DoubleArray(knots.size) { k -> -1.7 * knots[k] + 4.25 }
		val evalNatLin = CalibV34Precond.evalCubicSpline(knots, 0, knots.size, yLin, notAKnot = false, tQuery = tQ)
		for (i in tQ.indices) {
			assertEquals(-1.7 * tQ[i] + 4.25, evalNatLin[i], 1e-12, "natural linear[$i]")
		}
		val evalNatKnots = CalibV34Precond.evalCubicSpline(knots, 0, knots.size, yCubic, notAKnot = false, tQuery = knots)
		for (k in knots.indices) {
			assertEquals(yCubic[k], evalNatKnots[k], 1e-12, "natural knot[$k]")
		}

		// 3. Kaiser FIR DC gain = 1.0 +- 1e-12 and exact symmetry
		assertEquals(1.0, CalibV34Precond.besselI0(0.0), 1e-15)
		val hFir = CalibV34Precond.buildKaiserFir(501, 40.0, 1000.0, 8.0)
		var dcGain = 0.0
		for (k in hFir.indices) {
			dcGain += hFir[k]
			assertEquals(hFir[k], hFir[500 - k], 1e-15, "Kaiser symmetry[$k]")
		}
		assertEquals(1.0, dcGain, 1e-12, "Kaiser FIR DC gain")

		// 4. Synthetic -O_24 reflection quarantine (det = -1 on HIP)
		verifySyntheticReflectionQuarantine()
	}

	private fun verifySyntheticReflectionQuarantine() {
		val nRaw = 1600 // 8.0 s at 200 Hz
		val dtRaw = 0.005
		val synthSource = object : CalibV34RawSensorSource {
			override val recordingId: String = "synth_reflection"
			override val isSlimeHr2: Boolean = false
			override val nRaw: Int = nRaw
			override val durationS: Double = (nRaw - 1) * dtRaw
			override val nativeHzMedian: Double = 200.0
			override fun maxConnectedSampleTimeS(): Double = durationS

			override fun loadSensor(sensorIdx: Int): CalibV34RawSingleSensor? {
				val active = sensorIdx == S_HEAD || sensorIdx == S_CHEST || sensorIdx == S_HIP || sensorIdx == S_L_TH
				if (!active) return null
				val isOpt = sensorIdx == S_HEAD
				val conn = BooleanArray(nRaw) { true }
				val upd = BooleanArray(nRaw) { true }
				val pause = BooleanArray(nRaw) { false }
				val age = FloatArray(nRaw) { 0f }
				val tS = DoubleArray(nRaw) { it * dtRaw }
				val qx = FloatArray(nRaw)
				val qy = FloatArray(nRaw)
				val qz = FloatArray(nRaw)
				val qw = FloatArray(nRaw)
				val vx = FloatArray(nRaw)
				val vy = FloatArray(nRaw)
				val vz = FloatArray(nRaw)

				// Smooth 3D translation + rich 3D orientation excitation so every axis is excited
				val rMat = DoubleArray(9)
				val rYaw = DoubleArray(9)
				val rTot = DoubleArray(9)
				val q4 = DoubleArray(4)
				val aLoc = DoubleArray(3)
				val aRefl = DoubleArray(3)
				val yawOff = when (sensorIdx) {
					S_CHEST -> 0.4
					S_HIP -> -0.7
					S_L_TH -> 1.1
					else -> 0.0
				}
				IkMath.rotYMat3(yawOff, rYaw, 0)
				val freqX = 2.0 * PI * 0.9
				val freqY = 2.0 * PI * 1.15
				val freqZ = 2.0 * PI * 0.72
				for (i in 0 until nRaw) {
					val t = i * dtRaw
					val px = 0.25 * sin(freqX * t)
					val py = 1.60 + 0.18 * sin(freqY * t + 0.4)
					val pz = 0.22 * cos(freqZ * t + 0.2)
					val ax = -0.25 * freqX * freqX * sin(freqX * t)
					val ay = -0.18 * freqY * freqY * sin(freqY * t + 0.4)
					val az = -0.22 * freqZ * freqZ * cos(freqZ * t + 0.2)

					val wx = 0.55 * sin(2.0 * PI * 0.65 * t)
					val wy = 0.70 * sin(2.0 * PI * 0.48 * t + 0.5)
					val wz = 0.45 * cos(2.0 * PI * 0.83 * t + 0.3)
					IkMath.so3Exp(wx, wy, wz, rMat, 0)
					IkMath.mat3Mul(rYaw, 0, rMat, 0, rTot, 0)
					IkMath.mat3ToQuatInto(rTot, 0, q4, 0)
					qx[i] = q4[0].toFloat()
					qy[i] = q4[1].toFloat()
					qz[i] = q4[2].toFloat()
					qw[i] = q4[3].toFloat()

					if (isOpt) {
						vx[i] = px.toFloat()
						vy[i] = py.toFloat()
						vz[i] = pz.toFloat()
					} else {
						// Express world accel in sensor-local yaw frame: a_world_imu = Ry(yawOff) * a_world
						val awx = rYaw[0] * ax + rYaw[1] * ay + rYaw[2] * az
						val awy = rYaw[3] * ax + rYaw[4] * ay + rYaw[5] * az
						val awz = rYaw[6] * ax + rYaw[7] * ay + rYaw[8] * az
						if (sensorIdx == S_HIP) {
							// Inject improper reflection (-I, det = -1) in chip body frame
							IkMath.mat3MulTransVec(rTot, 0, awx, awy, awz, aLoc, 0)
							IkMath.mat3MulVec(rTot, 0, -aLoc[0], -aLoc[1], -aLoc[2], aRefl, 0)
							vx[i] = aRefl[0].toFloat()
							vy[i] = aRefl[1].toFloat()
							vz[i] = aRefl[2].toFloat()
						} else {
							vx[i] = awx.toFloat()
							vy[i] = awy.toFloat()
							vz[i] = awz.toFloat()
						}
					}
				}
				return CalibV34RawSingleSensor(
					sensorIdx = sensorIdx,
					isOptical = isOpt,
					isImu = !isOpt,
					hasAcceleration = !isOpt,
					isSlimeHr2 = false,
					nRaw = nRaw,
					connected = conn,
					updated = upd,
					pauseTracking = pause,
					openVrActive = null,
					ageMs = age,
					accelAgeMs = null,
					tSampleS = tS,
					tSampleAccS = tS,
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

		val precond = CalibV34Precond.preconditionStreams(synthSource)
		val bodyBand = CalibV34Precond.buildBandCopy(precond, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
		try {
			val pol = CalibV34Polarity.verifyAndFixPolarity(synthSource, precond, bodyBand)
			assertTrue(pol.quarantined[IMU_HIP], "Synthetic -O_24 HIP must be quarantined")
			assertFalse(pol.flipped[IMU_HIP], "Synthetic -O_24 HIP must NOT be flipped")
			assertEquals(-1, pol.opDet[IMU_HIP], "Synthetic -O_24 HIP opDet must be -1")
			assertTrue(pol.opIdx[IMU_HIP] >= 24, "Synthetic -O_24 HIP opIdx must be in 24..47")

			assertFalse(pol.flipped[IMU_CHEST], "Synthetic CHEST no flip")
			assertFalse(pol.quarantined[IMU_CHEST], "Synthetic CHEST no quarantine")
			assertEquals(0, pol.opIdx[IMU_CHEST], "Synthetic CHEST opIdx=0")
			assertFalse(pol.flipped[IMU_L_TH], "Synthetic L_TH no flip")
			assertFalse(pol.quarantined[IMU_L_TH], "Synthetic L_TH no quarantine")
			assertEquals(0, pol.opIdx[IMU_L_TH], "Synthetic L_TH opIdx=0")
		} finally {
			bodyBand.release()
			precond.release()
		}
	}

	private fun verifyBandSensorAgainstGolden(
		g: CalibV34GoldenCase,
		bName: String,
		sName: String,
		bs: CalibV34BandSensor,
		checkK: Boolean,
	) {
		val prefix = "r1_r4.$bName.$sName"
		val gCk = g.readBool("$prefix.chunk_ok")
		val gObs = g.readBool("$prefix.observed_mask")
		val gBr = g.readBool("$prefix.bridged_mask")
		val gDisc = g.readBool("$prefix.discarded_mask")
		val gDeriv = g.readBool("$prefix.deriv_observed_mask")

		assertTrue(maskAgreement(bs.flags, FLAG_CHUNK_OK, gCk) >= 0.999, "$prefix chunk_ok mismatch")
		assertTrue(maskAgreement(bs.flags, FLAG_OBSERVED, gObs) >= 0.999, "$prefix observed_mask mismatch")
		assertTrue(maskAgreement(bs.flags, FLAG_BRIDGED, gBr) >= 0.999, "$prefix bridged_mask mismatch")
		assertTrue(maskAgreement(bs.flags, FLAG_DISCARDED, gDisc) >= 0.999, "$prefix discarded_mask mismatch")
		assertTrue(maskAgreement(bs.flags, FLAG_DERIV_OBS, gDeriv) >= 0.999, "$prefix deriv_observed_mask mismatch")

		// R_so3 angle diff < 0.05 deg
		val gR = g.readF64("$prefix.R_so3")
		val qx = bs.qx!!
		val qy = bs.qy!!
		val qz = bs.qz!!
		val qw = bs.qw!!
		val rK = DoubleArray(9)
		var maxAng = 0.0
		for (i in 0 until bs.nGrid) {
			if (!gObs[i] || (bs.flags[i].toInt() and FLAG_OBSERVED) == 0) continue
			IkMath.quatToMat3(qx[i].toDouble(), qy[i].toDouble(), qz[i].toDouble(), qw[i].toDouble(), rK, 0)
			val ang = rotAngleDeg(rK, 0, gR, i * 9)
			if (ang > maxAng) maxAng = ang
		}
		assertTrue(maxAng < 0.05, "$prefix R_so3 max ang = $maxAng deg >= 0.05 deg")

		// lin_acc relRMS < 2e-3
		val isOpt = CalibV34Contracts.isOptical(bs.sensorIdx)
		val gAcc = g.readF64("$prefix.lin_acc")
		val accBit = if (isOpt) FLAG_DERIV_OBS else FLAG_OBSERVED
		val accMask = if (isOpt) gDeriv else gObs
		val accRelRms = vec3RelRms(bs.ax, bs.ay, bs.az, gAcc, bs.flags, accMask, accBit)
		assertTrue(accRelRms < 2e-3, "$prefix lin_acc relRMS = $accRelRms >= 2e-3")

		// Optical pos < 0.2 mm
		if (isOpt) {
			val gPos = g.readF64("$prefix.pos_xyz_m")
			val px = bs.px!!
			val py = bs.py!!
			val pz = bs.pz!!
			var maxPosErr = 0.0
			for (i in 0 until bs.nGrid) {
				if (!gObs[i] || (bs.flags[i].toInt() and FLAG_OBSERVED) == 0) continue
				val dx = px[i].toDouble() - gPos[i * 3 + 0]
				val dy = py[i].toDouble() - gPos[i * 3 + 1]
				val dz = pz[i].toDouble() - gPos[i * 3 + 2]
				val d = sqrt(dx * dx + dy * dy + dz * dz)
				if (d > maxPosErr) maxPosErr = d
			}
			assertTrue(maxPosErr < 0.0002, "$prefix pos max err = ${maxPosErr * 1000.0} mm >= 0.2 mm")
		}

		// omega_mag_dps relRMS < 2e-3
		val gOm = g.readF64("$prefix.omega_mag_dps")
		val kOm = bs.omegaMagDps!!
		var omNum = 0.0
		var omDen = 0.0
		for (i in 0 until bs.nGrid) {
			if (!gDeriv[i] || (bs.flags[i].toInt() and FLAG_DERIV_OBS) == 0) continue
			val gv = gOm[i]
			val kv = kOm[i].toDouble()
			if (!gv.isFinite() || !kv.isFinite()) continue
			val d = kv - gv
			omNum += d * d
			omDen += gv * gv
		}
		val omRelRms = if (omDen > 1e-12) sqrt(omNum / omDen) else 0.0
		assertTrue(omRelRms < 2e-3, "$prefix omega_mag_dps relRMS = $omRelRms >= 2e-3")

		// K = d2(R_lin)/dt2 relRMS < 2e-3
		if (checkK) {
			val gRLin = g.readF64("$prefix.R_lin")
			val kArr = bs.k!!
			val invDt2 = 1.0 / (DT_GRID * DT_GRID)
			var kNum = 0.0
			var kDen = 0.0
			var i = 0
			while (i < bs.nGrid) {
				if (!gCk[i]) {
					i++
					continue
				}
				val s = i
				while (i < bs.nGrid && gCk[i]) i++
				val e = i
				if (e - s < 3) continue
				for (idx in s + 1 until e - 1) {
					if (!gDeriv[idx] || (bs.flags[idx].toInt() and FLAG_DERIV_OBS) == 0) continue
					for (c in 0 until 9) {
						val gK = (gRLin[(idx + 1) * 9 + c] - 2.0 * gRLin[idx * 9 + c] + gRLin[(idx - 1) * 9 + c]) * invDt2
						val kVal = kArr[c][idx].toDouble()
						val diff = kVal - gK
						kNum += diff * diff
						kDen += gK * gK
					}
				}
			}
			val kRelRms = if (kDen > 1e-12) sqrt(kNum / kDen) else 0.0
			assertTrue(kRelRms < 2e-3, "$prefix K = d2(R_lin)/dt2 relRMS = $kRelRms >= 2e-3")
		}
	}

	private fun maskAgreement(flags: ByteArray, bit: Int, golden: BooleanArray): Double {
		var match = 0
		for (i in golden.indices) {
			val kVal = (flags[i].toInt() and bit) != 0
			if (kVal == golden[i]) match++
		}
		return match.toDouble() / max(1, golden.size).toDouble()
	}

	private fun vec3RelRms(
		ax: FloatArray,
		ay: FloatArray,
		az: FloatArray,
		gArr: DoubleArray,
		flags: ByteArray,
		gMask: BooleanArray,
		flagBit: Int,
	): Double {
		var num = 0.0
		var den = 0.0
		for (i in gMask.indices) {
			if (!gMask[i] || (flags[i].toInt() and flagBit) == 0) continue
			val gx = gArr[i * 3 + 0]
			val gy = gArr[i * 3 + 1]
			val gz = gArr[i * 3 + 2]
			val dx = ax[i].toDouble() - gx
			val dy = ay[i].toDouble() - gy
			val dz = az[i].toDouble() - gz
			num += dx * dx + dy * dy + dz * dz
			den += gx * gx + gy * gy + gz * gz
		}
		return if (den > 1e-12) sqrt(num / den) else 0.0
	}

	private fun rotAngleDeg(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		// trace(a^T b) and skew norm for atan2 angle
		val m00 = a[aOff + 0] * b[bOff + 0] + a[aOff + 3] * b[bOff + 3] + a[aOff + 6] * b[bOff + 6]
		val m01 = a[aOff + 0] * b[bOff + 1] + a[aOff + 3] * b[bOff + 4] + a[aOff + 6] * b[bOff + 7]
		val m02 = a[aOff + 0] * b[bOff + 2] + a[aOff + 3] * b[bOff + 5] + a[aOff + 6] * b[bOff + 8]
		val m10 = a[aOff + 1] * b[bOff + 0] + a[aOff + 4] * b[bOff + 3] + a[aOff + 7] * b[bOff + 6]
		val m11 = a[aOff + 1] * b[bOff + 1] + a[aOff + 4] * b[bOff + 4] + a[aOff + 7] * b[bOff + 7]
		val m12 = a[aOff + 1] * b[bOff + 2] + a[aOff + 4] * b[bOff + 5] + a[aOff + 7] * b[bOff + 8]
		val m20 = a[aOff + 2] * b[bOff + 0] + a[aOff + 5] * b[bOff + 3] + a[aOff + 8] * b[bOff + 6]
		val m21 = a[aOff + 2] * b[bOff + 1] + a[aOff + 5] * b[bOff + 4] + a[aOff + 8] * b[bOff + 7]
		val m22 = a[aOff + 2] * b[bOff + 2] + a[aOff + 5] * b[bOff + 5] + a[aOff + 8] * b[bOff + 8]
		val tr = m00 + m11 + m22
		val sx = m21 - m12
		val sy = m02 - m20
		val sz = m10 - m01
		val wn = sqrt(sx * sx + sy * sy + sz * sz)
		return atan2(0.5 * wn, 0.5 * (tr - 1.0)) * IkDefaults.RAD_TO_DEG
	}

	@Test
	fun testRank3PrecondParallelFused3AndRepeatabilityBitExact() {
		val g = CalibV34GoldenCase.open("042358_fts")
		val binFile = g.resolveSlimebinFile()

		fun assertPrecondBitExact(tag: String, ref: CalibV34PrecondResult, got: CalibV34PrecondResult) {
			assertEquals(ref.nGrid, got.nGrid, "$tag nGrid")
			for (s in 0 until NUM_SENSORS) {
				val a = ref.sensors[s]!!
				val b = got.sensors[s]!!
				assertEquals(a.present, b.present, "$tag s[$s] present")
				assertEquals(a.validRawCount, b.validRawCount, "$tag s[$s] validRawCount")
				assertEquals(a.droppedBaseBad, b.droppedBaseBad, "$tag s[$s] droppedBaseBad")
				assertEquals(a.droppedArtifactFault, b.droppedArtifactFault, "$tag s[$s] droppedArtifactFault")
				for (i in 0 until ref.nGrid) {
					assertEquals(a.flags[i], b.flags[i], "$tag s[$s] flags[$i]")
					if (a.bqFlags != null && b.bqFlags != null) {
						assertEquals(a.bqFlags!![i], b.bqFlags!![i], "$tag s[$s] bqFlags[$i]")
					}
					assertEquals(java.lang.Float.floatToRawIntBits(a.qx[i]), java.lang.Float.floatToRawIntBits(b.qx[i]), "$tag s[$s] qx[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.qy[i]), java.lang.Float.floatToRawIntBits(b.qy[i]), "$tag s[$s] qy[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.qz[i]), java.lang.Float.floatToRawIntBits(b.qz[i]), "$tag s[$s] qz[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.qw[i]), java.lang.Float.floatToRawIntBits(b.qw[i]), "$tag s[$s] qw[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.vx[i]), java.lang.Float.floatToRawIntBits(b.vx[i]), "$tag s[$s] vx[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.vy[i]), java.lang.Float.floatToRawIntBits(b.vy[i]), "$tag s[$s] vy[$i]")
					assertEquals(java.lang.Float.floatToRawIntBits(a.vz[i]), java.lang.Float.floatToRawIntBits(b.vz[i]), "$tag s[$s] vz[$i]")
				}
			}
		}

		val savedPar = CalibV34Parallel.parallelEnabled
		val savedF3 = CalibV34Precond.fused3Enabled
		var ref1t1ch: CalibV34PrecondResult? = null
		try {
			CalibV34Parallel.parallelEnabled = false
			CalibV34Precond.fused3Enabled = false
			val srcRef = CalibV34SlimebinSource(binFile)
			ref1t1ch = CalibV34Precond.preconditionStreams(srcRef)
			val refMask = srcRef.handRotRawOpenVrMask

			CalibV34Parallel.parallelEnabled = false
			CalibV34Precond.fused3Enabled = true
			val src1t3ch = CalibV34SlimebinSource(binFile)
			val got1t3ch = CalibV34Precond.preconditionStreams(src1t3ch)
			try {
				assertEquals(refMask, src1t3ch.handRotRawOpenVrMask, "1T_3ch handRotRawOpenVrMask")
				assertPrecondBitExact("1T_fused3_vs_1ch", ref1t1ch, got1t3ch)
			} finally {
				got1t3ch.release()
			}

			CalibV34Parallel.parallelEnabled = true
			CalibV34Precond.fused3Enabled = true
			for (rep in 1..3) {
				val srcPar = CalibV34SlimebinSource(binFile)
				val gotPar = CalibV34Precond.preconditionStreams(srcPar)
				try {
					assertEquals(refMask, srcPar.handRotRawOpenVrMask, "parallel_rep$rep handRotRawOpenVrMask")
					assertPrecondBitExact("parallel_rep$rep", ref1t1ch, gotPar)
				} finally {
					gotPar.release()
				}
			}
		} finally {
			CalibV34Parallel.parallelEnabled = savedPar
			CalibV34Precond.fused3Enabled = savedF3
			ref1t1ch?.release()
		}
	}
}

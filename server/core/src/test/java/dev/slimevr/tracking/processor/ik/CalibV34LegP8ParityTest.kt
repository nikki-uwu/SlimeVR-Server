package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max

/**
 * Isolated golden parity tests for Brick 3A ([CalibV34LegP8]):
 * loads frozen Python v4.1 `r1_r4.geom.*`, `r5.*`, `r6.*`, `r8_final.*`, and `r10.segment_mask.*`
 * directly from `CalibV34GoldenCase` without depending on Bricks 1, 2, or 3B.
 *
 * Execution tier: Tier 1 (pure unit/golden-parity suite, parallel-safe, zero shared mutable state).
 * Headroom budget: 1 thread, <= 64 MiB transient heap, < 5 s runtime.
 */
class CalibV34LegP8ParityTest {

	companion object {
		private const val DEG_TO_RAD: Double = PI / 180.0
		private const val RAD_TO_DEG: Double = 180.0 / PI

		private val P8_IMUS: IntArray = intArrayOf(
			CalibV34Contracts.IMU_HIP,
			CalibV34Contracts.IMU_CHEST,
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)
	}

	private class LoadedGoldenP8(
		val golden: CalibV34GoldenCase,
		val precond: CalibV34PrecondResult,
		val regimes: CalibV34RegimesResult,
		val balance: CalibV34BalanceResult,
		val segmentMask: CalibV34SegmentMask,
		val r8: CalibV34BodyResult,
	)

	private fun loadGoldenP8(caseId: String, leftRotYRad: Double = 0.0, loadSegMask: Boolean = false): LoadedGoldenP8 {
		val g = CalibV34GoldenCase.open(caseId)
		val nGrid = g.int("input.n_grid")
		val dtS = g.dbl("r6.dt_s")
		val sensors = arrayOfNulls<CalibV34PrecondSensor>(CalibV34Contracts.NUM_SENSORS)
		val bandGeomMasks = arrayOfNulls<ByteArray>(CalibV34Contracts.NUM_SENSORS)
		val rStand = Array(CalibV34Contracts.NUM_IMU) { IkMath.identityMat3() }

		val rLeft = DoubleArray(9)
		if (leftRotYRad != 0.0) IkMath.rotYMat3(leftRotYRad, rLeft, 0)
		val rTmp = DoubleArray(9)
		val q4 = DoubleArray(4)

		for (imu in P8_IMUS) {
			val name = CalibV34Contracts.IMU_NAMES[imu]
			val rKey = "r1_r4.geom.$name.R_so3"
			if (!g.hasArray(rKey)) continue
			val rFlat = g.readF64(rKey)
			val obsMask = g.readBool("r6.band.geom.$name.obs_ok")
			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val flags = ByteArray(nGrid)
			for (i in 0 until nGrid) {
				if (leftRotYRad != 0.0) {
					IkMath.mat3Mul(rLeft, 0, rFlat, i * 9, rTmp, 0)
					IkMath.mat3ToQuatInto(rTmp, 0, q4, 0)
				} else {
					IkMath.mat3ToQuatInto(rFlat, i * 9, q4, 0)
				}
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
				if (obsMask[i]) flags[i] = CalibV34Contracts.FLAG_OBSERVED.toByte()
			}
			val sIdx = CalibV34Contracts.imuToSensor(imu)
			sensors[sIdx] = CalibV34PrecondSensor(
				sensorIdx = sIdx,
				isOptical = false,
				hasAcceleration = true,
				present = true,
				nGrid = nGrid,
				qx = qx,
				qy = qy,
				qz = qz,
				qw = qw,
				vx = FloatArray(0),
				vy = FloatArray(0),
				vz = FloatArray(0),
				omegaMagDps = FloatArray(0),
				flags = flags,
				bqFlags = null,
			)
			bandGeomMasks[sIdx] = flags
			val rsFinalKey = "r8_final.R_stand.$name"
			val rsKey = if (g.strOrNull(rsFinalKey) != null) rsFinalKey else "r5.R_stand.$name"
			if (g.strOrNull(rsKey) != null) {
				rStand[imu] = g.dblList(rsKey)
			}
		}

		val precond = CalibV34PrecondResult(
			recordingId = caseId,
			isSlimeHr2 = g.str("input.format") == "SLIMEHR2",
			nRaw = g.int("input.n_raw"),
			nGrid = nGrid,
			durationS = g.dbl("input.duration_s"),
			nativeHzMedian = g.dbl("input.native_hz_median"),
			sensors = sensors,
		)

		val nsF64 = g.readF64("r5.non_seated_w")
		val nsF32 = FloatArray(nGrid) { nsF64[it].toFloat() }
		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = g.int("r5.stand_anchor.i0"),
			hmdYawStandRad = g.dbl("r5.stand_anchor.hmd_yaw_stand_rad"),
			yStandM = g.dbl("r5.stand_anchor.y_stand_hmd_m"),
			heightScaleM = g.dbl("r5.stand_anchor.y_stand_hmd_m"),
			standMask = BooleanArray(0),
			rStand = rStand,
			bodyStillW = FloatArray(0),
			nonSeatedW = nsF32,
			plantedLW = FloatArray(0),
			plantedRW = FloatArray(0),
			walkSwingW = FloatArray(0),
			bendExcW = FloatArray(0),
			dropFrac = FloatArray(0),
			vXzMps = FloatArray(0),
			thighLCos = FloatArray(0),
			thighRCos = FloatArray(0),
		)

		val bandMasks = Array(CalibV34Contracts.NUM_BANDS) { b ->
			if (b == CalibV34Contracts.BAND_GEOM) bandGeomMasks else arrayOfNulls(CalibV34Contracts.NUM_SENSORS)
		}
		val emptySubs = Array(CalibV34Contracts.NUM_SUBSYS) {
			CalibV34SubsysBalance(false, 0, 0.0, 0.0, FloatArray(0))
		}
		val balance = CalibV34BalanceResult(nGrid, dtS, bandMasks, emptyMap(), emptySubs)

		val segMap = LinkedHashMap<String, BooleanArray>()
		if (loadSegMask) {
			for (arrName in g.arrays.keys) {
				if (arrName.startsWith("r10.segment_mask.")) {
					segMap[arrName.removePrefix("r10.segment_mask.")] = g.readBool(arrName)
				}
			}
		}
		val segmentMask = CalibV34SegmentMask(segMap)

		val psi0 = g.dbl("r8_final.psi_body0_rad")
		val phi = DoubleArray(CalibV34Contracts.NUM_IMU)
		val dy = DoubleArray(CalibV34Contracts.NUM_IMU)
		val dx = DoubleArray(CalibV34Contracts.NUM_IMU)
		val dz = DoubleArray(CalibV34Contracts.NUM_IMU)
		val driftMode = g.str("r8_final.drift_model_effective")
		val knotT = g.readF64("r8_final.drift_knots_t_s")
		val driftCoeffs = Array(CalibV34Contracts.NUM_IMU) { DoubleArray(0) }
		val driftActive = BooleanArray(CalibV34Contracts.NUM_IMU)
		for (imu in P8_IMUS) {
			val name = CalibV34Contracts.IMU_NAMES[imu]
			if (g.strOrNull("r8_final.imu.$name.phi_rad") == null) continue
			phi[imu] = g.dbl("r8_final.imu.$name.phi_rad")
			dy[imu] = g.dbl("r8_final.imu.$name.dy_rad")
			dx[imu] = g.dbl("r8_final.imu.$name.dx_rad")
			dz[imu] = g.dbl("r8_final.imu.$name.dz_rad")
			driftActive[imu] = g.bool("r8_final.imu.$name.drift_active")
			val dKey = "r8_final.drift_rad.$name"
			if (g.hasArray(dKey)) {
				driftCoeffs[imu] = g.readF64(dKey)
			}
		}

		val r8 = CalibV34BodyResult(
			mode = g.str("r8_final.mode"),
			activeImus = P8_IMUS,
			psiBody0Rad = psi0,
			phiRad = phi,
			dyRad = dy,
			dxRad = dx,
			dzRad = dz,
			uRt = Array(CalibV34Contracts.NUM_IMU) { DoubleArray(3) },
			uB = Array(CalibV34Contracts.NUM_IMU) { DoubleArray(3) },
			bonesM = DoubleArray(CalibV34Contracts.NUM_BONES),
			footShiftM = CalibV34Contracts.DEFAULT_FOOT_SHIFT_M,
			hAnkM = 0.06,
			eyeHeightM = g.dbl("r8_final.eye_height_m"),
			yFloorM = g.dbl("r8_final.y_floor_m"),
			rawYFloorM = g.dbl("r8_final.raw_y_floor_m"),
			floorStatus = g.str("r8_final.floor_status"),
			hcYawObs = g.bool("r8_final.hc_yaw_obs"),
			hcYawInfo = g.dbl("r8_final.hc_yaw_info"),
			driftMode = driftMode,
			knotT = knotT,
			driftCoeffs = driftCoeffs,
			driftActive = driftActive,
			driftMaxSpanDeg = DoubleArray(CalibV34Contracts.NUM_IMU),
			driftGateHRatio = DoubleArray(CalibV34Contracts.NUM_IMU),
			driftGateDc = DoubleArray(CalibV34Contracts.NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(CalibV34Contracts.NUM_IMU),
			rStand = rStand,
			p8Result = null,
		)

		return LoadedGoldenP8(g, precond, regimes, balance, segmentMask, r8)
	}

	private fun assertMatrixClose(label: String, expected: DoubleArray, actual: DoubleArray, relTol: Double) {
		assertEquals(expected.size, actual.size, "$label size mismatch")
		var maxRef = 0.0
		for (v in expected) maxRef = max(maxRef, abs(v))
		val floor = max(1e-9, maxRef * 1e-6)
		for (i in expected.indices) {
			val err = abs(actual[i] - expected[i])
			val denom = max(abs(expected[i]), floor)
			assertTrue(
				err <= relTol * denom,
				"$label[$i] expected=${expected[i]} actual=${actual[i]} err=$err rel=${err / denom}",
			)
		}
	}

	@Test
	fun testDecomposeAndClipRefitRoundtrip() {
		val testAngles = arrayOf(
			doubleArrayOf(0.0, 0.0, 0.0),
			doubleArrayOf(0.35, -0.04, 0.07),
			doubleArrayOf(-2.85, 0.12, -0.09),
			doubleArrayOf(PI - 0.02, 0.15, 0.14),
			doubleArrayOf(-0.1265, -0.0071, 0.0013),
			doubleArrayOf(1.23, 1e-12, -2e-12),
		)
		val ry = DoubleArray(9)
		val expTilt = DoubleArray(9)
		val m = DoubleArray(9)
		val mRec = DoubleArray(9)
		val out = DoubleArray(3)
		val jac = DoubleArray(9)

		for (t in testAngles) {
			val alpha = t[0]
			val dx = t[1]
			val dz = t[2]
			IkMath.rotYMat3(alpha, ry, 0)
			IkMath.so3Exp(dx, 0.0, dz, expTilt, 0)
			IkMath.mat3Mul(ry, 0, expTilt, 0, m, 0)

			CalibV34LegP8.decomposeRyExpDxz(m, out)
			assertEquals(alpha, out[0], 1e-13, "alpha mismatch")
			assertEquals(dx, out[1], 1e-13, "dx mismatch")
			assertEquals(dz, out[2], 1e-13, "dz mismatch")

			val alphaRefit = CalibV34LegP8.clipRefitAlpha(m, dx, dz)
			assertEquals(alpha, alphaRefit, 1e-13, "clipRefitAlpha exact-tilt mismatch")

			// Verify clipped tilt refit minimizes Frobenius error over Ry(alpha)
			val dxC = dx * 0.5
			val dzC = dz * 0.5
			val aClip = CalibV34LegP8.clipRefitAlpha(m, dxC, dzC)
			IkMath.so3Exp(dxC, 0.0, dzC, expTilt, 0)
			IkMath.rotYMat3(aClip, ry, 0)
			IkMath.mat3Mul(ry, 0, expTilt, 0, mRec, 0)
			var fBest = 0.0
			for (i in 0 until 9) fBest += (m[i] - mRec[i]) * (m[i] - mRec[i])
			for (delta in doubleArrayOf(-1e-3, 1e-3)) {
				IkMath.rotYMat3(aClip + delta, ry, 0)
				IkMath.mat3Mul(ry, 0, expTilt, 0, mRec, 0)
				var fAlt = 0.0
				for (i in 0 until 9) fAlt += (m[i] - mRec[i]) * (m[i] - mRec[i])
				assertTrue(fBest <= fAlt + 1e-15, "clipRefitAlpha not optimal")
			}

			// Finite-difference check of rightTangentJacForRRight
			CalibV34LegP8.rightTangentJacForRRight(dx, dz, jac)
			val eps = 1e-6
			val mPlus = DoubleArray(9)
			val dR = DoubleArray(9)
			val log3 = DoubleArray(3)
			val dParams = arrayOf(
				doubleArrayOf(eps, 0.0, 0.0),
				doubleArrayOf(0.0, eps, 0.0),
				doubleArrayOf(0.0, 0.0, eps),
			)
			for (col in 0 until 3) {
				IkMath.rotYMat3(alpha + dParams[col][0], ry, 0)
				IkMath.so3Exp(dx + dParams[col][1], 0.0, dz + dParams[col][2], expTilt, 0)
				IkMath.mat3Mul(ry, 0, expTilt, 0, mPlus, 0)
				IkMath.mat3MulTransA(m, 0, mPlus, 0, dR, 0)
				IkMath.so3Log(dR, 0, log3, 0)
				for (row in 0 until 3) {
					val fd = log3[row] / eps
					assertEquals(fd, jac[row * 3 + col], 1e-5, "rightTangentJac[$row,$col]")
				}
			}
		}
	}

	@Test
	fun test005400FtsGoldenParityAndRyInvariance() {
		val loaded = loadGoldenP8("005400_fts", leftRotYRad = 0.0, loadSegMask = false)
		val g = loaded.golden
		val r8 = loaded.r8
		val t0S = loaded.regimes.standAnchorIdx * loaded.balance.dtS

		val res = CalibV34LegP8.solveLegMounts(
			precond = loaded.precond,
			regimes = loaded.regimes,
			balance = loaded.balance,
			segmentMask = loaded.segmentMask,
			rStand = r8.rStand,
			phiRad = r8.phiRad,
			psi0Rad = r8.psiBody0Rad,
			torsoDyRad = r8.dyRad,
			torsoDxRad = r8.dxRad,
			torsoDzRad = r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) },
		)

		assertEquals(g.dbl("r8_final.p8.stand_s_bi"), res.standSBi, 0.05, "stand_s_bi")
		assertEquals(1.0, res.leftObsDyn, 1e-6, "leftObsDyn")
		assertEquals(1.0, res.rightObsDyn, 1e-6, "rightObsDyn")

		val legSlots = intArrayOf(
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)
		for (sl in legSlots) {
			val name = CalibV34Contracts.IMU_NAMES[sl]
			val m = res.slots[sl]
			assertNotNull(m, "Missing solved mount for $name")
			m!!
			val alphaErrDeg = abs(m.alphaRad - g.dbl("r8_final.p8.slot.$name.alpha_rad")) * RAD_TO_DEG
			val dxErrDeg = abs(m.dxRad - g.dbl("r8_final.p8.slot.$name.dx_rad")) * RAD_TO_DEG
			val dzErrDeg = abs(m.dzRad - g.dbl("r8_final.p8.slot.$name.dz_rad")) * RAD_TO_DEG
			assertTrue(alphaErrDeg < 0.05, "$name alpha err=$alphaErrDeg deg")
			assertTrue(dxErrDeg < 0.05, "$name dx err=$dxErrDeg deg")
			assertTrue(dzErrDeg < 0.05, "$name dz err=$dzErrDeg deg")
		}

		// evalDynamicPair + FastScanCache parity against golden r8_final & r12.p8.*.H_dyn
		val fastCache = CalibV34LegP8.buildFastScanCache(
			loaded.precond,
			loaded.regimes,
			loaded.balance,
			loaded.segmentMask,
			r8.rStand,
		)
		assertNotNull(fastCache, "FastScanCache must be non-null")
		for (side in 0..1) {
			val sk = if (side == 0) "left" else "right"
			val ev = CalibV34LegP8.evalDynamicPair(
				loaded.precond,
				loaded.regimes,
				loaded.balance,
				loaded.segmentMask,
				r8,
				side,
				computeHessian = true,
			)
			assertTrue(ev.available, "$sk available")
			assertEquals(g.dbl("r8_final.p8.$sk.obs_dyn"), ev.obsDyn, 1e-4, "$sk obs_dyn")
			assertEquals(g.dbl("r8_final.p8.$sk.vel_eff"), ev.velEff, 1e-2, "$sk vel_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.plane_eff"), ev.planeEff, 1e-2, "$sk plane_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.dev_r11_c25"), ev.devR11C25, 0.05, "$sk dev_r11_c25")
			val hGolden = g.readF64("r12.p8.$sk.H_dyn")
			assertNotNull(ev.hDyn6x6, "$sk hDyn6x6")
			assertMatrixClose("005400_fts.$sk.H_dyn", hGolden, ev.hDyn6x6!!, 1e-3)

			// Verify FastScanCache matches exact evalDynamicPair
			val evFast = CalibV34LegP8.evalDynamicPairFast(
				fastCache!!, r8.psiBody0Rad, r8.phiRad, r8.dyRad, r8.dxRad, r8.dzRad,
				{ sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) }, side, computeHessian = true,
			)
			assertEquals(ev.devR11C25, evFast.devR11C25, 1e-6, "$sk fast dev parity")
			assertMatrixClose("005400_fts.$sk.H_dyn_fast", ev.hDyn6x6, evFast.hDyn6x6!!, 1e-6)
		}

		// Exact Ry(37 deg) left-invariance (Invariant #2): rotating all W left by Ry(37 deg)
		val rot37 = 37.0 * DEG_TO_RAD
		val phiShifted = DoubleArray(r8.phiRad.size) { r8.phiRad[it] + rot37 }
		val resRot = CalibV34LegP8.solveLegMounts(
			precond = loaded.precond,
			regimes = loaded.regimes,
			balance = loaded.balance,
			segmentMask = loaded.segmentMask,
			rStand = r8.rStand,
			phiRad = phiShifted,
			psi0Rad = r8.psiBody0Rad + rot37,
			torsoDyRad = r8.dyRad,
			torsoDxRad = r8.dxRad,
			torsoDzRad = r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) },
		)
		for (sl in legSlots) {
			val a = res.slots[sl]!!
			val b = resRot.slots[sl]!!
			val name = CalibV34Contracts.IMU_NAMES[sl]
			assertTrue(abs(a.alphaRad - b.alphaRad) * RAD_TO_DEG < 1e-10, "$name Ry(37) alpha drift")
			assertTrue(abs(a.dxRad - b.dxRad) * RAD_TO_DEG < 1e-10, "$name Ry(37) dx drift")
			assertTrue(abs(a.dzRad - b.dzRad) * RAD_TO_DEG < 1e-10, "$name Ry(37) dz drift")
		}

		// Also verify left-rotating raw input geom quaternions by Ry(37 deg) (Float32 quat precision < 1e-3 deg)
		val loadedRot = loadGoldenP8("005400_fts", leftRotYRad = rot37, loadSegMask = false)
		val resQuatRot = CalibV34LegP8.solveLegMounts(
			precond = loadedRot.precond,
			regimes = loadedRot.regimes,
			balance = loadedRot.balance,
			segmentMask = loadedRot.segmentMask,
			rStand = loadedRot.r8.rStand,
			phiRad = loadedRot.r8.phiRad,
			psi0Rad = loadedRot.r8.psiBody0Rad,
			torsoDyRad = loadedRot.r8.dyRad,
			torsoDxRad = loadedRot.r8.dxRad,
			torsoDzRad = loadedRot.r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(loadedRot.r8, sl, t, t0S) },
		)
		for (sl in legSlots) {
			val a = res.slots[sl]!!
			val b = resQuatRot.slots[sl]!!
			val name = CalibV34Contracts.IMU_NAMES[sl]
			assertTrue(abs(a.alphaRad - b.alphaRad) * RAD_TO_DEG < 1e-3, "$name Ry(37) quat alpha drift")
			assertTrue(abs(a.dxRad - b.dxRad) * RAD_TO_DEG < 1e-3, "$name Ry(37) quat dx drift")
			assertTrue(abs(a.dzRad - b.dzRad) * RAD_TO_DEG < 1e-3, "$name Ry(37) quat dz drift")
		}
	}

	@Test
	fun test005400ShortAmGoldenParity() {
		val loaded = loadGoldenP8("005400_0_32s_am", leftRotYRad = 0.0, loadSegMask = false)
		val g = loaded.golden
		val r8 = loaded.r8
		val t0S = loaded.regimes.standAnchorIdx * loaded.balance.dtS

		val res = CalibV34LegP8.solveLegMounts(
			precond = loaded.precond,
			regimes = loaded.regimes,
			balance = loaded.balance,
			segmentMask = loaded.segmentMask,
			rStand = r8.rStand,
			phiRad = r8.phiRad,
			psi0Rad = r8.psiBody0Rad,
			torsoDyRad = r8.dyRad,
			torsoDxRad = r8.dxRad,
			torsoDzRad = r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) },
		)

		// v4.1 staticFit uses cosPower=0.0, giving weak non-zero obs_dyn while evalDynamicPair (COS_POWER=2.0) stays 0
		assertEquals(g.dbl("r8_final.p8.stand_s_bi"), res.standSBi, 0.05, "stand_s_bi")
		assertEquals(g.dbl("r8_final.p8.slot.L_TH.obs_dyn"), res.leftObsDyn, 1e-4, "leftObsDyn")
		assertEquals(g.dbl("r8_final.p8.slot.R_TH.obs_dyn"), res.rightObsDyn, 1e-4, "rightObsDyn")
		for (sl in intArrayOf(
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)) {
			val name = CalibV34Contracts.IMU_NAMES[sl]
			val m = res.slots[sl]!!
			val alphaErrDeg = abs(m.alphaRad - g.dbl("r8_final.p8.slot.$name.alpha_rad")) * RAD_TO_DEG
			val dxErrDeg = abs(m.dxRad - g.dbl("r8_final.p8.slot.$name.dx_rad")) * RAD_TO_DEG
			val dzErrDeg = abs(m.dzRad - g.dbl("r8_final.p8.slot.$name.dz_rad")) * RAD_TO_DEG
			assertTrue(alphaErrDeg < 0.05, "$name alpha err=$alphaErrDeg deg")
			assertTrue(dxErrDeg < 0.05, "$name dx err=$dxErrDeg deg")
			assertTrue(dzErrDeg < 0.05, "$name dz err=$dzErrDeg deg")
		}

		for (side in 0..1) {
			val sk = if (side == 0) "left" else "right"
			val ev = CalibV34LegP8.evalDynamicPair(
				loaded.precond,
				loaded.regimes,
				loaded.balance,
				loaded.segmentMask,
				r8,
				side,
				computeHessian = true,
			)
			assertTrue(ev.available, "$sk available")
			assertTrue(ev.obsDyn < 1e-3, "$sk obsDyn must be < 1e-3 (was ${ev.obsDyn})")
			assertEquals(g.dbl("r8_final.p8.$sk.obs_dyn"), ev.obsDyn, 1e-12, "$sk obs_dyn")
			assertEquals(g.dbl("r8_final.p8.$sk.vel_eff"), ev.velEff, 1e-2, "$sk vel_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.plane_eff"), ev.planeEff, 1e-2, "$sk plane_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.dev_r11_c25"), ev.devR11C25, 0.05, "$sk dev_r11_c25")
			val hGolden = g.readF64("r12.p8.$sk.H_dyn")
			assertMatrixClose("005400_0_32s_am.$sk.H_dyn", hGolden, ev.hDyn6x6!!, 1e-3)
		}
	}

	@Test
	fun test042358FtsGoldenParity() {
		val loaded = loadGoldenP8("042358_fts", leftRotYRad = 0.0, loadSegMask = false)
		val g = loaded.golden
		val r8 = loaded.r8
		val t0S = loaded.regimes.standAnchorIdx * loaded.balance.dtS

		val res = CalibV34LegP8.solveLegMounts(
			precond = loaded.precond,
			regimes = loaded.regimes,
			balance = loaded.balance,
			segmentMask = loaded.segmentMask,
			rStand = r8.rStand,
			phiRad = r8.phiRad,
			psi0Rad = r8.psiBody0Rad,
			torsoDyRad = r8.dyRad,
			torsoDxRad = r8.dxRad,
			torsoDzRad = r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) },
		)

		assertEquals(g.dbl("r8_final.p8.stand_s_bi"), res.standSBi, 0.05, "stand_s_bi")
		assertEquals(g.dbl("r8_final.p8.slot.L_TH.obs_dyn"), res.leftObsDyn, 1e-4, "leftObsDyn")
		assertEquals(g.dbl("r8_final.p8.slot.R_TH.obs_dyn"), res.rightObsDyn, 1e-4, "rightObsDyn")

		val legSlots = intArrayOf(
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)
		for (sl in legSlots) {
			val name = CalibV34Contracts.IMU_NAMES[sl]
			val m = res.slots[sl]
			assertNotNull(m, "Missing solved mount for $name")
			m!!
			val alphaErrDeg = abs(m.alphaRad - g.dbl("r8_final.p8.slot.$name.alpha_rad")) * RAD_TO_DEG
			val dxErrDeg = abs(m.dxRad - g.dbl("r8_final.p8.slot.$name.dx_rad")) * RAD_TO_DEG
			val dzErrDeg = abs(m.dzRad - g.dbl("r8_final.p8.slot.$name.dz_rad")) * RAD_TO_DEG
			assertTrue(alphaErrDeg < 0.05, "$name alpha err=$alphaErrDeg deg")
			assertTrue(dxErrDeg < 0.05, "$name dx err=$dxErrDeg deg")
			assertTrue(dzErrDeg < 0.05, "$name dz err=$dzErrDeg deg")
		}

		val fastCache = CalibV34LegP8.buildFastScanCache(
			loaded.precond,
			loaded.regimes,
			loaded.balance,
			loaded.segmentMask,
			r8.rStand,
		)
		assertNotNull(fastCache, "FastScanCache must be non-null")
		for (side in 0..1) {
			val sk = if (side == 0) "left" else "right"
			val ev = CalibV34LegP8.evalDynamicPair(
				loaded.precond,
				loaded.regimes,
				loaded.balance,
				loaded.segmentMask,
				r8,
				side,
				computeHessian = true,
			)
			assertTrue(ev.available, "$sk available")
			assertEquals(g.dbl("r8_final.p8.$sk.obs_dyn"), ev.obsDyn, 1e-4, "$sk obs_dyn")
			assertEquals(g.dbl("r8_final.p8.$sk.vel_eff"), ev.velEff, 1e-2, "$sk vel_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.plane_eff"), ev.planeEff, 1e-2, "$sk plane_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.dev_r11_c25"), ev.devR11C25, 0.05, "$sk dev_r11_c25")
			val hGolden = g.readF64("r12.p8.$sk.H_dyn")
			assertNotNull(ev.hDyn6x6, "$sk hDyn6x6")
			assertMatrixClose("042358_fts.$sk.H_dyn", hGolden, ev.hDyn6x6!!, 1e-3)

			val evFast = CalibV34LegP8.evalDynamicPairFast(
				fastCache!!, r8.psiBody0Rad, r8.phiRad, r8.dyRad, r8.dxRad, r8.dzRad,
				{ sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) }, side, computeHessian = true,
			)
			assertEquals(ev.devR11C25, evFast.devR11C25, 1e-6, "$sk fast dev parity")
			assertMatrixClose("042358_fts.$sk.H_dyn_fast", ev.hDyn6x6, evFast.hDyn6x6!!, 1e-6)
		}
	}

	@Test
	fun testMotionGuardsAndStrength() {
		assertEquals(2.0, CalibV34LegP8.COS_POWER, 0.0)
		assertEquals(0.15, CalibV34LegP8.BACK_HEMISPHERE_MAX_R21, 0.0)
		assertEquals(0.50, CalibV34LegP8.NON_SEATED_MIN, 0.0)

		val n = 3
		val t = doubleArrayOf(0.0, 0.02, 0.04)
		val dt = doubleArrayOf(0.02, 0.02, 0.02)
		val hip11 = doubleArrayOf(1.0, 1.0, 1.0)
		val th11 = doubleArrayOf(1.0, 1.0, 1.0)
		val cosRaw = doubleArrayOf(0.8660254037844386, 0.8660254037844386, 0.8660254037844386) // 30 deg
		val legFin = booleanArrayOf(true, true, true)
		val rateX = doubleArrayOf(1.0, 1.0, 1.0)
		val rateY = doubleArrayOf(0.0, 0.0, 0.0)
		val rateZ = doubleArrayOf(0.0, 0.0, 0.0)
		val valid = booleanArrayOf(true, true, true)
		val ivOk = booleanArrayOf(true, true)

		// Guard 1: non_seated <= 0.50 must zero all evidence
		val evSeated = CalibV34LegP8.motion(
			t, dt, hip11, th11, cosRaw, legFin, rateX, rateY, rateZ, valid,
			doubleArrayOf(0.50, 0.50, 0.50), ivOk,
		)
		assertEquals(0.0, evSeated.wPlane[1], 0.0)
		assertEquals(0.0, evSeated.wVel[1], 0.0)

		// Guard 2: hip_11 <= 0.55 or th_11 <= 0.25 must zero evidence
		val evLowHip = CalibV34LegP8.motion(
			t, dt, doubleArrayOf(0.55, 0.55, 0.55), th11, cosRaw, legFin, rateX, rateY, rateZ, valid,
			doubleArrayOf(1.0, 1.0, 1.0), ivOk,
		)
		assertEquals(0.0, evLowHip.wPlane[1], 0.0)
		val evLowTh = CalibV34LegP8.motion(
			t, dt, hip11, doubleArrayOf(0.25, 0.25, 0.25), cosRaw, legFin, rateX, rateY, rateZ, valid,
			doubleArrayOf(1.0, 1.0, 1.0), ivOk,
		)
		assertEquals(0.0, evLowTh.wPlane[1], 0.0)

		// Guard 4: cosPower=2.0 vs 0.0 scales wPlane by cos(30 deg)^2 = 0.75
		val evP2 = CalibV34LegP8.motion(
			t, dt, hip11, th11, cosRaw, legFin, rateX, rateY, rateZ, valid,
			doubleArrayOf(1.0, 1.0, 1.0), ivOk, cosPower = 2.0,
		)
		val evP0 = CalibV34LegP8.motion(
			t, dt, hip11, th11, cosRaw, legFin, rateX, rateY, rateZ, valid,
			doubleArrayOf(1.0, 1.0, 1.0), ivOk, cosPower = 0.0,
		)
		assertTrue(evP0.wPlane[1] > 0.0)
		assertEquals(0.75 * evP0.wPlane[1], evP2.wPlane[1], 1e-12)

		// Strength formula saturates at 1.0 for vel >= 10, plane >= 13 and is 0 below (2, 3)
		assertEquals(0.0, CalibV34LegP8.strength(doubleArrayOf(2.0), doubleArrayOf(13.0)).obsDyn, 0.0)
		assertEquals(0.0, CalibV34LegP8.strength(doubleArrayOf(10.0), doubleArrayOf(3.0)).obsDyn, 0.0)
		assertEquals(1.0, CalibV34LegP8.strength(doubleArrayOf(10.0), doubleArrayOf(13.0)).obsDyn, 0.0)
	}

	@Test
	fun testUser1134508FtsSegmentMaskParity() {
		val loaded = loadGoldenP8("user1_134508_fts", leftRotYRad = 0.0, loadSegMask = true)
		val g = loaded.golden
		val r8 = loaded.r8
		val t0S = loaded.regimes.standAnchorIdx * loaded.balance.dtS

		// Confirm golden R10 mask carries LEG_R & KNEE_R excluding exactly 3250 frames
		val legR = loaded.segmentMask.get("LEG_R")
		val kneeR = loaded.segmentMask.get("KNEE_R")
		assertNotNull(legR, "Missing LEG_R mask")
		assertNotNull(kneeR, "Missing KNEE_R mask")
		assertEquals(3250, legR!!.count { !it }, "LEG_R excluded count")
		assertEquals(3250, kneeR!!.count { !it }, "KNEE_R excluded count")

		val res = CalibV34LegP8.solveLegMounts(
			precond = loaded.precond,
			regimes = loaded.regimes,
			balance = loaded.balance,
			segmentMask = loaded.segmentMask,
			rStand = r8.rStand,
			phiRad = r8.phiRad,
			psi0Rad = r8.psiBody0Rad,
			torsoDyRad = r8.dyRad,
			torsoDxRad = r8.dxRad,
			torsoDzRad = r8.dzRad,
			driftEval = { sl, t -> CalibV34LegP8.evalDriftOnR8(r8, sl, t, t0S) },
		)

		assertEquals(g.dbl("r8_final.p8.stand_s_bi"), res.standSBi, 0.05, "stand_s_bi")
		for (sl in intArrayOf(
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)) {
			val name = CalibV34Contracts.IMU_NAMES[sl]
			val m = res.slots[sl]!!
			val alphaErrDeg = abs(m.alphaRad - g.dbl("r8_final.p8.slot.$name.alpha_rad")) * RAD_TO_DEG
			val dxErrDeg = abs(m.dxRad - g.dbl("r8_final.p8.slot.$name.dx_rad")) * RAD_TO_DEG
			val dzErrDeg = abs(m.dzRad - g.dbl("r8_final.p8.slot.$name.dz_rad")) * RAD_TO_DEG
			assertTrue(alphaErrDeg < 0.05, "$name alpha err=$alphaErrDeg deg")
			assertTrue(dxErrDeg < 0.05, "$name dx err=$dxErrDeg deg")
			assertTrue(dzErrDeg < 0.05, "$name dz err=$dzErrDeg deg")
		}

		for (side in 0..1) {
			val sk = if (side == 0) "left" else "right"
			val ev = CalibV34LegP8.evalDynamicPair(
				loaded.precond,
				loaded.regimes,
				loaded.balance,
				loaded.segmentMask,
				r8,
				side,
				computeHessian = true,
			)
			assertTrue(ev.available, "$sk available")
			assertEquals(g.dbl("r8_final.p8.$sk.obs_dyn"), ev.obsDyn, 1e-4, "$sk obs_dyn")
			assertEquals(g.dbl("r8_final.p8.$sk.vel_eff"), ev.velEff, 1e-2, "$sk vel_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.plane_eff"), ev.planeEff, 1e-2, "$sk plane_eff")
			assertEquals(g.dbl("r8_final.p8.$sk.dev_r11_c25"), ev.devR11C25, 0.05, "$sk dev_r11_c25")
			val hGolden = g.readF64("r12.p8.$sk.H_dyn")
			assertMatrixClose("user1_134508_fts.$sk.H_dyn", hGolden, ev.hDyn6x6!!, 1e-3)
		}
	}
}

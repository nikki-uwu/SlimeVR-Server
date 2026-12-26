package dev.slimevr.tracking.processor.ik

import dev.slimevr.VRServer.Companion.getNextLocalTrackerId
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.IMUType
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

/**
 * Permanent Tier 1 regression suite for WP2/WP3 elbow Auto-Mount and lying resetYaw fixes:
 *
 * Exact invariants verified:
 * 1. Fix A (P0 - `TrackerResetsHandler.resetYaw`):
 *    - Standing I-pose (`armUpY >= 0.85`, tilt `0..30 deg`): 100% of `yawResetOffsetRad` preserved.
 *    - Horizontal supine lying & raised UI-reach (`armUpY <= 0.50`, tilt `60..90 deg`): `0.00 deg`
 *      spurious world-Y swing without mutating stored `yawResetOffsetRad` (subsequent standing
 *      `resetYaw` still applies the full stored offset).
 *    - Overhead arm (`armUpY < 0`, tilt `120..180 deg`): `0.00 deg` (no sign-inverted offset).
 *    - Intermediate (`0.50 < armUpY < 0.85`): strictly monotonic exact C^1 cubic smoothstep.
 *    - `extraYawOffsetRad` (`Event C`) remains 100% unattenuated even while lying horizontal
 *      (`armUpY == 0.0`), and non-finite `yawResetOffsetRad` (`NaN`/`+-Inf`) stays finite.
 * 2. Fix B (P1 - End-to-end arm calibration observability):
 *    - Multi-turn straight-arm spin + brief bent curls passes `armsSolved == true`,
 *      while straight-arm-only and shallow-bend-only (`<= 35 deg`) still reject cleanly.
 * 3. Fix C (P1 - Short-capture arm end-drift travel gate in `ContinuousMountingCalibrator.clampEndDriftRad`):
 *    - Captures `< 60 s` suppress arm end-drift to `0.0` when `torsoYawTravelDeg < 720 deg` (or `NaN`),
 *      and unlock arm end-drift bounded by `maxPhysicalDriftRad` when `torsoYawTravelDeg >= 720 deg`.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state, zero background worker threads).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM.
 */
class ElbowMountAndLyingResetTest {

	companion object {
		private val DEFAULT_BONES_13 = doubleArrayOf(
			0.100, // HEAD
			0.085, // NECK
			0.180, // UPPER_CHEST
			0.180, // CHEST
			0.215, // WAIST
			0.040, // HIP
			0.410, // UPPER_LEG
			0.495, // LOWER_LEG
			0.260, // HIPS_WIDTH
			0.360, // SHOULDERS_WIDTH
			0.090, // SHOULDERS_DISTANCE
			0.310, // UPPER_ARM
			0.290, // LOWER_ARM
		)

		private fun qRotX(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), sin(h).toFloat(), 0f, 0f)
		}

		private fun qRotY(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
		}

		private fun qRotZ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, 0f, sin(h).toFloat())
		}

		private fun wrapDeg(deg: Double): Double {
			var d = (deg + 180.0) % 360.0
			if (d < 0.0) d += 360.0
			return d - 180.0
		}

		private fun rotVecByQuat(q: Quaternion, vx: Double, vy: Double, vz: Double, out3: DoubleArray) {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), m, 0)
			out3[0] = m[0] * vx + m[1] * vy + m[2] * vz
			out3[1] = m[3] * vx + m[4] * vy + m[5] * vz
			out3[2] = m[6] * vx + m[7] * vy + m[8] * vz
		}

		private fun quatVerticalYawDeg(q: Quaternion): Double {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), m, 0)
			return atan2(m[2], m[8]) * IkDefaults.RAD_TO_DEG
		}
	}

	private fun makeMountedArmTracker(stanceDyDeg: Double, hmdYawDeg: Double = 0.0): Tracker {
		val tr = Tracker(
			null,
			getNextLocalTrackerId(),
			"ua_test",
			"ua_test",
			TrackerPosition.LEFT_UPPER_ARM,
			hasRotation = true,
			hasAcceleration = true,
			imuType = IMUType.ICM45686,
			allowFiltering = false,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
		}
		tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
		val qStand = qRotY(hmdYawDeg)
		tr.setRotation(qStand)
		tr.resetsHandler.applyContinuousMountingFromStand(
			qRawStand = qStand,
			hmdYawStandRad = Math.toRadians(hmdYawDeg).toFloat(),
			mountPhiRad = 0f,
			yawResetOffsetRad = Math.toRadians(stanceDyDeg).toFloat(),
		)
		return tr
	}

	private fun resetAndMeasureYawShiftDeg(
		stanceDyDeg: Double,
		tiltDeg: Double,
		extraOffDeg: Double = 0.0,
		driftDeg: Double = 0.0,
		refYawDeg: Double = 25.0,
	): Pair<Double, Double> {
		val trOff = makeMountedArmTracker(stanceDyDeg, hmdYawDeg = 0.0)
		val trZero = makeMountedArmTracker(0.0, hmdYawDeg = 0.0)
		val qPose = (qRotY(driftDeg) * qRotX(tiltDeg)).unit()
		val refQ = qRotY(refYawDeg)
		trOff.setRotation(qPose)
		trZero.setRotation(qPose)
		trOff.resetsHandler.resetYaw(refQ, Math.toRadians(extraOffDeg).toFloat())
		trZero.resetsHandler.resetYaw(refQ, Math.toRadians(extraOffDeg).toFloat())
		// Both trackers share identical pre-yaw rotation, so yawFix_a * inv(yawFix_b) = Ry(delta)
		val qA = trOff.getPhysicsRotation()
		val qB = trZero.getPhysicsRotation()
		val dQ = (qA * qB.inv()).unit()
		val dyDeg = wrapDeg(2.0 * atan2(dQ.y.toDouble(), dQ.w.toDouble()) * IkDefaults.RAD_TO_DEG)
		return dyDeg to trOff.resetsHandler.yawResetOffsetRad.toDouble()
	}

	// -----------------------------------------------------------------------
	// Fix A (P0): Uprightness-weighted yawResetOffsetRad tests
	// -----------------------------------------------------------------------

	@Test
	fun testFixAStandingExactParityPreserved() {
		for (stanceDy in doubleArrayOf(-28.75, +23.27)) {
			for (tiltDeg in doubleArrayOf(0.0, 12.0, 25.0, 30.0)) {
				val (dyDeg, storedRad) = resetAndMeasureYawShiftDeg(stanceDy, tiltDeg, driftDeg = 35.0)
				assertTrue(
					abs(dyDeg - stanceDy) < 1e-3,
					"Standing parity broken at tilt=$tiltDeg, stanceDy=$stanceDy: got $dyDeg",
				)
				assertEquals(Math.toRadians(stanceDy), storedRad, 1e-5)
			}
		}
	}

	@Test
	fun testFixAHorizontalLyingAndUiReachZeroSwingWithoutMutatingOffset() {
		for (stanceDy in doubleArrayOf(-28.75, +23.27)) {
			for (tiltDeg in doubleArrayOf(60.01, 75.0, 82.0, 90.0)) {
				val (dyDeg, storedRad) = resetAndMeasureYawShiftDeg(stanceDy, tiltDeg, driftDeg = 40.0)
				assertTrue(
					abs(dyDeg) < 1e-4,
					"Non-zero horizontal swing at tilt=$tiltDeg: $dyDeg deg",
				)
				assertEquals(Math.toRadians(stanceDy), storedRad, 1e-5)
			}
		}

		// Verify stored offset survives a lying reset and re-applies cleanly on a later standing reset
		val tr = makeMountedArmTracker(-28.75)
		val refQ = qRotY(15.0)
		tr.setRotation(qRotX(85.0))
		tr.resetsHandler.resetYaw(refQ, 0f)
		assertEquals(Math.toRadians(-28.75), tr.resetsHandler.yawResetOffsetRad.toDouble(), 1e-5)

		tr.setRotation(Quaternion.IDENTITY)
		tr.resetsHandler.resetYaw(refQ, 0f)
		val qStandAfter = tr.getPhysicsRotation()
		val yawAfter = wrapDeg(quatVerticalYawDeg(qStandAfter) - 15.0)
		assertEquals(-28.75, yawAfter, 1e-3)
	}

	@Test
	fun testFixAOverheadArmZeroInvertedOffset() {
		for (stanceDy in doubleArrayOf(-28.75, +23.27)) {
			for (tiltDeg in doubleArrayOf(120.0, 150.0, 175.0, 180.0)) {
				val (dyDeg, _) = resetAndMeasureYawShiftDeg(stanceDy, tiltDeg, driftDeg = -20.0)
				assertTrue(
					abs(dyDeg) < 1e-4,
					"Overhead inverted swing at tilt=$tiltDeg: $dyDeg deg",
				)
			}
		}
	}

	@Test
	fun testFixASmoothstepIntermediateMonotonic() {
		val stanceDy = -30.0
		val armUpSamples = doubleArrayOf(0.50, 0.575, 0.65, 0.675, 0.75, 0.825, 0.85)
		var prevMag = -1.0
		for (ay in armUpSamples) {
			val tiltDeg = Math.toDegrees(acos(ay))
			val (dyDeg, _) = resetAndMeasureYawShiftDeg(stanceDy, tiltDeg, driftDeg = 10.0)
			val u = ((ay - 0.50) / 0.35).coerceIn(0.0, 1.0)
			val wExp = u * u * (3.0 - 2.0 * u)
			val expDeg = stanceDy * wExp
			assertTrue(
				abs(dyDeg - expDeg) < 1e-2,
				"Smoothstep mismatch at armUpY=$ay: got $dyDeg, exp $expDeg",
			)
			assertTrue(abs(dyDeg) >= prevMag - 1e-5, "Smoothstep not monotonic at armUpY=$ay")
			prevMag = abs(dyDeg)
		}
	}

	@Test
	fun testFixAExtraYawOffsetEventCUnaffectedWhileLyingAndNonFiniteGuarded() {
		val trExtra = makeMountedArmTracker(0.0)
		val trZero = makeMountedArmTracker(0.0)
		val qHoriz = qRotX(90.0) // armUpY == 0.0
		val refQ = Quaternion.IDENTITY
		val extraDeg = 18.0
		trExtra.setRotation(qHoriz)
		trZero.setRotation(qHoriz)
		trExtra.resetsHandler.resetYaw(refQ, Math.toRadians(extraDeg).toFloat())
		trZero.resetsHandler.resetYaw(refQ, 0f)
		val dQ = (trExtra.getPhysicsRotation() * trZero.getPhysicsRotation().inv()).unit()
		val dyDeg = wrapDeg(2.0 * atan2(dQ.y.toDouble(), dQ.w.toDouble()) * IkDefaults.RAD_TO_DEG)
		assertEquals(extraDeg, dyDeg, 1e-3)

		for (bad in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
			val trBad = makeMountedArmTracker(0.0)
			trBad.resetsHandler.applyContinuousMountingFromStand(
				qRawStand = Quaternion.IDENTITY,
				hmdYawStandRad = 0f,
				mountPhiRad = 0f,
				yawResetOffsetRad = bad,
			)
			trBad.setRotation(Quaternion.IDENTITY)
			trBad.resetsHandler.resetYaw(refQ, 0f)
			val qOut = trBad.getPhysicsRotation()
			assertTrue(
				qOut.w.isFinite() && qOut.x.isFinite() && qOut.y.isFinite() && qOut.z.isFinite(),
				"Non-finite output after bad yawResetOffsetRad=$bad",
			)
		}
	}

	// -----------------------------------------------------------------------
	// Fix B (P1): Stratified ArmCoreset + conditioning-first armsSolved gate
	// -----------------------------------------------------------------------

	// L5.7 [B1]: sub-mm / ~0.014 deg / 6e-5 m/s^2 sensor micro-sway prevents bit-identical
	// freeze/ZOH rejection in CalibV34Precond (FREEZE_MIN_S = 0.15 s) during quiet stands and
	// stationary-torso arm curls.
	private fun applyMicroSwayQuat(q: Quaternion, t: Double, slotSeed: Int): Quaternion {
		val ph = 2.0 * PI * 0.19 * t + slotSeed * 1.13
		val dx = (2.5e-4 * cos(ph)).toFloat()
		val dz = (2.5e-4 * sin(ph)).toFloat()
		return (q * Quaternion(1.0f, dx, 0f, dz).unit()).unit()
	}

	private fun smoothWindowArm(t: Double, t0: Double, t1: Double, rampS: Double = 0.4): Double {
		if (t <= t0 || t >= t1) return 0.0
		val up = ((t - t0) / rampS).coerceIn(0.0, 1.0)
		val dn = ((t1 - t) / rampS).coerceIn(0.0, 1.0)
		return 0.5 * (1.0 - cos(PI * up)) * 0.5 * (1.0 - cos(PI * dn))
	}

	private fun buildSynthArmSpinCapture(
		spinTurns: Double,
		maxElbowDeg: Double,
		durS: Double = 40.0,
	): UnifiedCalibrationSolver.CaptureInput {
		val fs = 40.0
		val n = (durS * fs).toInt()
		val tArr = DoubleArray(n) { it / fs }
		val b = DEFAULT_BONES_13
		val lHd = b[0]
		val lNk = b[1]
		val lUc = b[2]
		val lCh = b[3]
		val lWa = b[4]
		val lHi = b[5]
		val lTh = b[6]
		val lSn = b[7]
		val wHi = b[8]
		val shW = b[9]
		val shD = b[10]
		val lUa = b[11]
		val lLa = b[12]
		val hAnk = 0.04
		val lShR = lSn - hAnk

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val qRaw = FloatArray(n * 9 * 4)
		val aRaw = FloatArray(n * 9 * 3)
		val hlPos = FloatArray(n * 3)
		val hlRot = FloatArray(n * 4)
		val hrPos = FloatArray(n * 3)
		val hrRot = FloatArray(n * 4)
		val imuP = DoubleArray(n * 9 * 3)

		val rmDeg = doubleArrayOf(20.0, -45.0, 75.0, -30.0, 120.0, -100.0, 50.0, -70.0, 110.0)
		val rm = Array(9) { qRotY(rmDeg[it]) }

		val s0 = DoubleArray(3)
		val s1 = DoubleArray(3)
		val xh = DoubleArray(3)
		val s2 = DoubleArray(3)
		val s3 = DoubleArray(3)
		val s4 = DoubleArray(3)
		val s5 = DoubleArray(3)
		val s6 = DoubleArray(3)
		val sol = DoubleArray(3)
		val sor = DoubleArray(3)
		val uvl = DoubleArray(3)
		val uvr = DoubleArray(3)
		val lvl = DoubleArray(3)
		val lvr = DoubleArray(3)

		for (i in 0 until n) {
			val t = tArr[i]
			var bodyYaw = 0.0
			var cp = 0.0
			var wp = 0.0
			var hp = 0.0
			var tp = 0.0
			var sp = 0.0
			var lp = 0.0
			var rp = 0.0
			var lra = 0.0
			var rra = 0.0
			var el = 0.0
			var er = 0.0
			if (t in 3.0..11.0) {
				val ph = abs(sin(PI * (t - 3.0) / 4.0))
				cp = -38.0 * ph
				wp = -30.0 * ph
				hp = -20.0 * ph
				tp = 50.0 * ph
				sp = -24.0 * ph
			} else if (t > 11.0 && t <= 31.0) {
				// 20 s of continuous straight-arm multi-turn spinning (saturates naive world-XYZ FPS)
				val u = (t - 11.0) / 20.0
				bodyYaw = 360.0 * spinTurns * u
				lp = 35.0 * sin(2.0 * PI * 2.0 * u)
				rp = lp
				lra = -35.0 * abs(sin(PI * 3.0 * u))
				rra = -lra
				if (maxElbowDeg <= 55.0) {
					el = maxElbowDeg * (0.5 - 0.5 * cos(4.0 * PI * u))
					er = el
				}
			} else if (t > 31.0 && t <= 38.5) {
				// Smooth 7.5 s upright curls (with raised humerus) after 20 s of high-spin straight-arm saturation;
				// C^1 envelope avoids artificial 1-frame hand teleports and keeps bent-elbow share cleanly >= 8%.
				bodyYaw = 360.0 * spinTurns
				val u = (t - 31.0) / 7.5
				val env = smoothWindowArm(t, 31.0, 38.5, 0.4)
				lp = env * (35.0 + 30.0 * sin(2.0 * PI * u))
				rp = lp
				lra = -30.0 * env
				rra = 30.0 * env
				el = maxElbowDeg * (0.5 - 0.5 * cos(2.0 * PI * u))
				er = maxElbowDeg * (0.5 - 0.5 * cos(4.0 * PI * u))
			} else {
				bodyYaw = if (t > 38.5) 360.0 * spinTurns else 0.0
			}

			val qy = qRotY(bodyYaw)
			val qHi = (qy * qRotX(hp)).unit()
			val qWa = (qy * qRotX(wp)).unit()
			val qCh = (qy * qRotX(cp)).unit()
			val qTh = (qy * qRotX(tp)).unit()
			val qSh = (qy * qRotX(sp)).unit()
			val qHd = qCh

			rotVecByQuat(qSh, 0.0, lShR, 0.0, s0)
			rotVecByQuat(qTh, 0.0, lTh, 0.0, s1)
			rotVecByQuat(qHi, wHi, 0.0, 0.0, xh)
			rotVecByQuat(qHi, 0.0, lHi, 0.0, s2)
			rotVecByQuat(qWa, 0.0, lWa, 0.0, s3)
			rotVecByQuat(qCh, 0.0, lUc + lCh, 0.0, s4)
			rotVecByQuat(qHd, 0.0, lNk, 0.0, s5)
			rotVecByQuat(qHd, 0.0, 0.0, -lHd, s6)

			val pRax = 0.5 * xh[0]
			val pRay = hAnk
			val pRaz = 0.5 * xh[2]
			val pRkx = pRax + s0[0]
			val pRky = pRay + s0[1]
			val pRkz = pRaz + s0[2]
			val pRhx = pRkx + s1[0]
			val pRhy = pRky + s1[1]
			val pRhz = pRkz + s1[2]
			val pPelx = pRhx - 0.5 * xh[0]
			val pPely = pRhy - 0.5 * xh[1]
			val pPelz = pRhz - 0.5 * xh[2]
			val pLhx = pPelx - 0.5 * xh[0]
			val pLhy = pPely - 0.5 * xh[1]
			val pLhz = pPelz - 0.5 * xh[2]
			val pLkx = pLhx - s1[0]
			val pLky = pLhy - s1[1]
			val pLkz = pLhz - s1[2]
			val pWbx = pPelx + s2[0]
			val pWby = pPely + s2[1]
			val pWbz = pPelz + s2[2]
			val pCbx = pWbx + s3[0]
			val pCby = pWby + s3[1]
			val pCbz = pWbz + s3[2]
			val pnx = pCbx + s4[0]
			val pny = pCby + s4[1]
			val pnz = pCbz + s4[2]

			val phHead = 2.0 * PI * 0.17 * t + 0.37
			hmdPos[i * 3 + 0] = (pnx + s5[0] + s6[0] + 5.0e-5 * cos(phHead)).toFloat()
			hmdPos[i * 3 + 1] = (pny + s5[1] + s6[1]).toFloat()
			hmdPos[i * 3 + 2] = (pnz + s5[2] + s6[2] + 5.0e-5 * sin(phHead)).toFloat()
			val qHdLive = applyMicroSwayQuat(qHd, t, 11)
			hmdRot[i * 4 + 0] = qHdLive.x
			hmdRot[i * 4 + 1] = qHdLive.y
			hmdRot[i * 4 + 2] = qHdLive.z
			hmdRot[i * 4 + 3] = qHdLive.w

			val qUal = (qy * qRotZ(lra) * qRotX(lp)).unit()
			val qUar = (qy * qRotZ(rra) * qRotX(rp)).unit()
			val qLal = (qUal * qRotX(el)).unit()
			val qLar = (qUar * qRotX(er)).unit()

			rotVecByQuat(qCh, -0.5 * shW, -shD, 0.0, sol)
			rotVecByQuat(qCh, +0.5 * shW, -shD, 0.0, sor)
			rotVecByQuat(qUal, 0.0, -lUa, 0.0, uvl)
			rotVecByQuat(qUar, 0.0, -lUa, 0.0, uvr)
			rotVecByQuat(qLal, 0.0, -lLa, 0.0, lvl)
			rotVecByQuat(qLar, 0.0, -lLa, 0.0, lvr)

			val phHL = 2.0 * PI * 0.17 * t + 1.91
			val phHR = 2.0 * PI * 0.17 * t + 2.73
			hlPos[i * 3 + 0] = (pnx + sol[0] + uvl[0] + lvl[0] + 5.0e-5 * cos(phHL)).toFloat()
			hlPos[i * 3 + 1] = (pny + sol[1] + uvl[1] + lvl[1]).toFloat()
			hlPos[i * 3 + 2] = (pnz + sol[2] + uvl[2] + lvl[2] + 5.0e-5 * sin(phHL)).toFloat()
			hrPos[i * 3 + 0] = (pnx + sor[0] + uvr[0] + lvr[0] + 5.0e-5 * cos(phHR)).toFloat()
			hrPos[i * 3 + 1] = (pny + sor[1] + uvr[1] + lvr[1]).toFloat()
			hrPos[i * 3 + 2] = (pnz + sor[2] + uvr[2] + lvr[2] + 5.0e-5 * sin(phHR)).toFloat()
			val qLalLive = applyMicroSwayQuat(qLal, t, 12)
			val qLarLive = applyMicroSwayQuat(qLar, t, 13)
			hlRot[i * 4 + 0] = qLalLive.x
			hlRot[i * 4 + 1] = qLalLive.y
			hlRot[i * 4 + 2] = qLalLive.z
			hlRot[i * 4 + 3] = qLalLive.w
			hrRot[i * 4 + 0] = qLarLive.x
			hrRot[i * 4 + 1] = qLarLive.y
			hrRot[i * 4 + 2] = qLarLive.z
			hrRot[i * 4 + 3] = qLarLive.w

			fun setImuP(k: Int, px: Double, py: Double, pz: Double) {
				val o = (i * 9 + k) * 3
				imuP[o + 0] = px
				imuP[o + 1] = py
				imuP[o + 2] = pz
			}
			setImuP(0, pPelx + 0.5 * s2[0], pPely + 0.5 * s2[1], pPelz + 0.5 * s2[2])
			setImuP(1, pWbx + 0.5 * s3[0], pWby + 0.5 * s3[1], pWbz + 0.5 * s3[2])
			setImuP(2, pCbx + 0.5 * s4[0], pCby + 0.5 * s4[1], pCbz + 0.5 * s4[2])
			setImuP(3, pLhx - 0.5 * s1[0], pLhy - 0.5 * s1[1], pLhz - 0.5 * s1[2])
			setImuP(4, pRkx + 0.5 * s1[0], pRky + 0.5 * s1[1], pRkz + 0.5 * s1[2])
			setImuP(5, pLkx - 0.5 * s0[0], pLky - 0.5 * s0[1], pLkz - 0.5 * s0[2])
			setImuP(6, pRax + 0.5 * s0[0], pRay + 0.5 * s0[1], pRaz + 0.5 * s0[2])
			setImuP(7, pnx + sol[0] + 0.5 * uvl[0], pny + sol[1] + 0.5 * uvl[1], pnz + sol[2] + 0.5 * uvl[2])
			setImuP(8, pnx + sor[0] + 0.5 * uvr[0], pny + sor[1] + 0.5 * uvr[1], pnz + sor[2] + 0.5 * uvr[2])

			val bqs = arrayOf(qHi, qWa, qCh, qTh, qTh, qSh, qSh, qUal, qUar)
			for (k in 0 until 9) {
				val qr = applyMicroSwayQuat((bqs[k] * rm[k]).unit(), t, k)
				val qo = (i * 9 + k) * 4
				qRaw[qo + 0] = qr.x
				qRaw[qo + 1] = qr.y
				qRaw[qo + 2] = qr.z
				qRaw[qo + 3] = qr.w
			}
		}

		val invDt2 = fs * fs
		for (i in 0 until n) {
			val ii = i.coerceIn(1, n - 2)
			val t = tArr[i]
			for (k in 0 until 9) {
				val o = (i * 9 + k) * 3
				val oMid = (ii * 9 + k) * 3
				val oPrev = ((ii - 1) * 9 + k) * 3
				val oNext = ((ii + 1) * 9 + k) * 3
				val phA = 2.0 * PI * 0.23 * t + k * 1.47
				aRaw[o + 0] = ((imuP[oNext + 0] - 2.0 * imuP[oMid + 0] + imuP[oPrev + 0]) * invDt2 + 6.0e-5 * cos(phA)).toFloat()
				aRaw[o + 1] = ((imuP[oNext + 1] - 2.0 * imuP[oMid + 1] + imuP[oPrev + 1]) * invDt2).toFloat()
				aRaw[o + 2] = ((imuP[oNext + 2] - 2.0 * imuP[oMid + 2] + imuP[oPrev + 2]) * invDt2 + 6.0e-5 * sin(phA)).toFloat()
			}
		}

		val cm = IntArray(n) { 0x1FF }
		return UnifiedCalibrationSolver.CaptureInput(
			nFrames = n,
			kSlots = 9,
			tSec = tArr,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = cm,
			freshMask = cm,
			qRaw = qRaw.captured(),
			aRaw = aRaw.captured(),
			hasHandL = BooleanArray(n) { true },
			handPosL = hlPos,
			// L5.7: hlRot/hrRot already carry valid 6-DoF forearm orientations; enable them so v3.4
			// exercises the real 6-DoF VarPro arm solver (useVarproGrip = true) instead of the fixed 13 cm fallback.
			hasHandRotL = BooleanArray(n) { true },
			handRotL = hlRot,
			handNeedResetL = BooleanArray(n) { false },
			hasHandR = BooleanArray(n) { true },
			handPosR = hrPos,
			hasHandRotR = BooleanArray(n) { true },
			handRotR = hrRot,
			handNeedResetR = BooleanArray(n) { false },
			slotMapping = IntArray(9) { it },
			isImu = BooleanArray(9) { true },
			hasAcceleration = BooleanArray(9) { true },
		)
	}

	@Test
	fun testFixBHighSpinPlusCurlsPassesWhileStraightAndShallowReject() {
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_BONES_13.copyOf(),
			priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
			enableRoleVerification = false,
			polarityMode = "off",
			handOffsetY = 0.0,
			handOffsetZ = 0.0,
		)

		val resGood = UnifiedCalibrationSolver.solve(buildSynthArmSpinCapture(spinTurns = 3.5, maxElbowDeg = 110.0), cfg)
		assertTrue(resGood.solved)
		assertTrue(
			resGood.armsSolved,
			"High-spin + curls should pass armsSolved (rms=${resGood.armRmsCm} cm)",
		)
		assertTrue(resGood.torsoYawTravelDeg >= UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG)

		val resStraight = UnifiedCalibrationSolver.solve(buildSynthArmSpinCapture(spinTurns = 2.5, maxElbowDeg = 0.0), cfg)
		assertTrue(resStraight.solved)
		assertFalse(resStraight.armsSolved, "Straight-arm-only must reject armsSolved")

		// L5.7: Verified Python v3.4 (r9_arms_solve.py:1667) bent-elbow floor is 45..135 deg;
		// 35 deg exercises shallow-curl rejection cleanly below the 45 deg observability boundary.
		val resShallow = UnifiedCalibrationSolver.solve(buildSynthArmSpinCapture(spinTurns = 1.0, maxElbowDeg = 35.0), cfg)
		assertTrue(resShallow.solved)
		assertFalse(resShallow.armsSolved, "Shallow-bend-only (<=35 deg, below v3.4 45 deg floor) must reject armsSolved")
	}

	@Test
	fun testFixCClampEndDriftRadShortCaptureCalmLockedVsHighSpinUnlocked() {
		assertEquals(60.0, UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_SEC, 1e-12)
		assertEquals(720.0, UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG, 1e-12)

		// Calm < 60 s (or NaN travel): arm end-drift suppressed to 0.0
		for (trav in doubleArrayOf(0.0, 350.0, 540.0, 719.9, Double.NaN)) {
			assertEquals(
				0.0,
				ContinuousMountingCalibrator.clampEndDriftRad(Math.toRadians(10.0), UnifiedCalibrationSolver.SLOT_L_UA, 42.0, false, trav),
				1e-12,
			)
			assertEquals(
				0.0,
				ContinuousMountingCalibrator.clampEndDriftRad(Math.toRadians(-10.0), UnifiedCalibrationSolver.SLOT_R_UA, 42.0, false, trav),
				1e-12,
			)
		}

		// High-spin < 60 s (>= 720 deg): arm end-drift unlocked & bounded by maxPhysicalDriftRad
		val lim42 = UnifiedCalibrationSolver.maxPhysicalDriftRad(42.0, isArm = true)
		val d8 = Math.toRadians(8.0)
		for (trav in doubleArrayOf(720.0, 850.0, 1268.0)) {
			assertEquals(
				d8,
				ContinuousMountingCalibrator.clampEndDriftRad(d8, UnifiedCalibrationSolver.SLOT_L_UA, 42.0, false, trav),
				1e-12,
			)
			assertEquals(
				lim42,
				ContinuousMountingCalibrator.clampEndDriftRad(Math.toRadians(40.0), UnifiedCalibrationSolver.SLOT_R_UA, 42.0, false, trav),
				1e-12,
			)
			assertEquals(
				-lim42,
				ContinuousMountingCalibrator.clampEndDriftRad(Math.toRadians(-40.0), UnifiedCalibrationSolver.SLOT_R_UA, 42.0, false, trav),
				1e-12,
			)
		}
	}
}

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
import kotlin.math.sqrt

/**
 * Permanent Tier 1 regression suite for WP2/WP3 elbow Auto-Mount and lying resetYaw fixes
 * (exact 1-to-1 Kotlin mirror of `shark_py/tests/test_elbow_mount_and_lying_reset.py` + Fix D2a):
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
 * 2. Fix B (P1 - Stratified `ArmCoreset` + conditioning-first `armsSolved` gate):
 *    - Saturated multi-turn straight-arm spin + brief bent curls passes `armsSolved == true`,
 *      while straight-arm-only and shallow-bend-only (`<= 50 deg`) still reject cleanly.
 * 3. Fix C (P2 - Torso cumulative world-Y travel gated `< 60 s` arm end-drift):
 *    - `< 60 s` calm capture (`< 720 deg`) stays drift-locked in both `buildMapStateLayout` and
 *      `ContinuousMountingCalibrator.clampEndDriftRad`, while `< 60 s` high-spin (`>= 720 deg`)
 *      unlocks regularized arm drift bounded by `maxPhysicalDriftRad`.
 * 4. Fix D (P3, `D2a` - Auto-Mount `k_sta = 1.0` parity & deep-squat `R4` de-weighting):
 *    - `buildMapStateLayout` sets `idxArmKsta == -1` for Auto-Mount (`fixedBoneLengths = true`)
 *      and `idxArmKsta >= 0` for Proportions (`fixedBoneLengths = false`); `sqrtWArms` holds
 *      `1.0` at `chTilt <= 30 deg` and tapers smoothly to `sqrt(0.20)` at `chTilt >= 60 deg`.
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

	private fun buildSynthArmSpinCapture(
		spinTurns: Double,
		maxElbowDeg: Double,
		durS: Double = 38.0,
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
			} else if (t > 31.0 && t <= 36.5) {
				// Brief 5.5 s upright curls (with raised humerus) at the end
				bodyYaw = 360.0 * spinTurns
				val u = (t - 31.0) / 5.5
				lp = 35.0 + 30.0 * sin(2.0 * PI * u)
				rp = lp
				lra = -30.0
				rra = 30.0
				el = maxElbowDeg * (0.5 - 0.5 * cos(2.0 * PI * u))
				er = maxElbowDeg * (0.5 - 0.5 * cos(2.0 * PI * u + 0.8))
			} else {
				bodyYaw = if (t > 36.5) 360.0 * spinTurns else 0.0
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

			hmdPos[i * 3 + 0] = (pnx + s5[0] + s6[0]).toFloat()
			hmdPos[i * 3 + 1] = (pny + s5[1] + s6[1]).toFloat()
			hmdPos[i * 3 + 2] = (pnz + s5[2] + s6[2]).toFloat()
			hmdRot[i * 4 + 0] = qHd.x
			hmdRot[i * 4 + 1] = qHd.y
			hmdRot[i * 4 + 2] = qHd.z
			hmdRot[i * 4 + 3] = qHd.w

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

			hlPos[i * 3 + 0] = (pnx + sol[0] + uvl[0] + lvl[0]).toFloat()
			hlPos[i * 3 + 1] = (pny + sol[1] + uvl[1] + lvl[1]).toFloat()
			hlPos[i * 3 + 2] = (pnz + sol[2] + uvl[2] + lvl[2]).toFloat()
			hrPos[i * 3 + 0] = (pnx + sor[0] + uvr[0] + lvr[0]).toFloat()
			hrPos[i * 3 + 1] = (pny + sor[1] + uvr[1] + lvr[1]).toFloat()
			hrPos[i * 3 + 2] = (pnz + sor[2] + uvr[2] + lvr[2]).toFloat()
			hlRot[i * 4 + 0] = qLal.x
			hlRot[i * 4 + 1] = qLal.y
			hlRot[i * 4 + 2] = qLal.z
			hlRot[i * 4 + 3] = qLal.w
			hrRot[i * 4 + 0] = qLar.x
			hrRot[i * 4 + 1] = qLar.y
			hrRot[i * 4 + 2] = qLar.z
			hrRot[i * 4 + 3] = qLar.w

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
				val qr = (bqs[k] * rm[k]).unit()
				val qo = (i * 9 + k) * 4
				qRaw[qo + 0] = qr.x
				qRaw[qo + 1] = qr.y
				qRaw[qo + 2] = qr.z
				qRaw[qo + 3] = qr.w
			}
		}

		val invDt2 = fs * fs
		for (i in 1 until n - 1) {
			for (k in 0 until 9) {
				val o = (i * 9 + k) * 3
				val oPrev = ((i - 1) * 9 + k) * 3
				val oNext = ((i + 1) * 9 + k) * 3
				for (c in 0 until 3) {
					aRaw[o + c] = ((imuP[oNext + c] - 2.0 * imuP[o + c] + imuP[oPrev + c]) * invDt2).toFloat()
				}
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
			hasHandRotL = BooleanArray(n) { false },
			handRotL = hlRot,
			handNeedResetL = BooleanArray(n) { false },
			hasHandR = BooleanArray(n) { true },
			handPosR = hrPos,
			hasHandRotR = BooleanArray(n) { false },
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

		val resShallow = UnifiedCalibrationSolver.solve(buildSynthArmSpinCapture(spinTurns = 1.0, maxElbowDeg = 50.0), cfg)
		assertTrue(resShallow.solved)
		assertFalse(resShallow.armsSolved, "Shallow-bend-only (<=50 deg) must reject armsSolved")
	}

	private fun makeArmBentCtx(
		nLeft: Int,
		nRight: Int,
		bentLeft: Int,
		bentRight: Int,
	): Pair<MapSolveContext, DoubleArray> {
		val active = intArrayOf(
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
		val maxS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val isImu = BooleanArray(maxS) { true }
		val hasAcc = BooleanArray(maxS) { true }
		val quar = BooleanArray(maxS) { false }
		val (stand, baseCoresets) = makeMinimalArmCoresets()
		val b = DEFAULT_BONES_13
		val lHead = b[0]
		val lNeck = b[1]
		val wSh = b[9]
		val dSh = b[10]
		val lUa = b[11]
		val lLa = b[12]
		val pHmd0X = 0.0
		val pHmd0Y = 1.60
		val pHmd0Z = 0.0
		val pNeckX = pHmd0X
		val pNeckY = pHmd0Y - lNeck
		val pNeckZ = pHmd0Z + lHead

		val arms = ArrayList<ArmCoresetData>(2)
		val specs = arrayOf(
			intArrayOf(0, -1, UnifiedCalibrationSolver.SLOT_L_UA, nLeft, bentLeft),
			intArrayOf(1, 1, UnifiedCalibrationSolver.SLOT_R_UA, nRight, bentRight),
		)
		for (sp in specs) {
			val side = sp[0]
			val sign = sp[1].toDouble()
			val slot = sp[2]
			val ma = sp[3]
			val nb = sp[4]
			if (ma <= 0) continue
			val pShX = pNeckX + 0.5 * sign * wSh
			val pShY = pNeckY - dSh
			val pShZ = pNeckZ
			val pHmd = DoubleArray(ma * 3)
			val rHmd = DoubleArray(ma * 9)
			val rtCh = DoubleArray(ma * 9)
			val rtUa = DoubleArray(ma * 9)
			val pHand = DoubleArray(ma * 3)
			val tSec = DoubleArray(ma)
			val w = DoubleArray(ma) { 1.0 }
			val damperGain = DoubleArray(ma) { 1.0 }
			val denom = (ma - 1).coerceAtLeast(1).toDouble()
			for (i in 0 until ma) {
				tSec[i] = 20.0 * i / denom
				val pitchRad = Math.toRadians(-35.0 + 70.0 * i / denom)
				val cp = cos(pitchRad)
				val spSin = sin(pitchRad)
				val o3 = i * 3
				val o9 = i * 9
				pHmd[o3 + 0] = pHmd0X
				pHmd[o3 + 1] = pHmd0Y
				pHmd[o3 + 2] = pHmd0Z
				rHmd[o9 + 0] = 1.0
				rHmd[o9 + 4] = 1.0
				rHmd[o9 + 8] = 1.0
				rtCh[o9 + 0] = 1.0
				rtCh[o9 + 4] = 1.0
				rtCh[o9 + 8] = 1.0
				// Rotation about X: col0=(1,0,0), col1=(0,cp,sp), col2=(0,-sp,cp)
				rtUa[o9 + 0] = 1.0
				rtUa[o9 + 4] = cp
				rtUa[o9 + 5] = -spSin
				rtUa[o9 + 7] = spSin
				rtUa[o9 + 8] = cp
				val flexRad = if (i < nb) Math.toRadians(110.0) else 0.0
				val cf = cos(flexRad)
				val sf = sin(flexRad)
				val vfx = 0.0
				val vfy = lLa * (-cf * cp + sf * (-spSin))
				val vfz = lLa * (-cf * spSin + sf * cp)
				pHand[o3 + 0] = pShX + vfx
				pHand[o3 + 1] = pShY - lUa * cp + vfy
				pHand[o3 + 2] = pShZ - lUa * spSin + vfz
			}
			arms.add(
				ArmCoresetData(
					side = side,
					sign = sign,
					slot = slot,
					m = ma,
					tSec = tSec,
					w = w,
					pHmd = pHmd,
					rHmd = rHmd,
					pHand = pHand,
					rtCh = rtCh,
					rtUa = rtUa,
					damperGain = damperGain,
					usesWristPos = false,
				),
			)
		}
		val coresets = ChainCoresets(
			mHead = baseCoresets.mHead,
			headW = baseCoresets.headW,
			headEp = baseCoresets.headEp,
			pHmdHead = baseCoresets.pHmdHead,
			rHmdHead = baseCoresets.rHmdHead,
			headTurnFrames = baseCoresets.headTurnFrames,
			mLower = baseCoresets.mLower,
			lowerIdx = baseCoresets.lowerIdx,
			lowerT = baseCoresets.lowerT,
			lowerW = baseCoresets.lowerW,
			lowerSpL = baseCoresets.lowerSpL,
			lowerSpR = baseCoresets.lowerSpR,
			footQL = baseCoresets.footQL,
			footQR = baseCoresets.footQR,
			pHmdLower = baseCoresets.pHmdLower,
			rHmdLower = baseCoresets.rHmdLower,
			vHmdLowerXZ = baseCoresets.vHmdLowerXZ,
			vHmdLowerY = baseCoresets.vHmdLowerY,
			rtLower = baseCoresets.rtLower,
			wLower = baseCoresets.wLower,
			squatBendFrames = baseCoresets.squatBendFrames,
			arms = arms,
			totalArmFrames = nLeft + nRight,
			mSvf = baseCoresets.mSvf,
			svfT = baseCoresets.svfT,
			svfW = baseCoresets.svfW,
			aHmdSvf = baseCoresets.aHmdSvf,
			kHmdSvf = baseCoresets.kHmdSvf,
			aSvf = baseCoresets.aSvf,
			ktSvf = baseCoresets.ktSvf,
			svfValid = baseCoresets.svfValid,
			svfIsWalk = baseCoresets.svfIsWalk,
			peakTiltDeg = baseCoresets.peakTiltDeg,
			planarity = baseCoresets.planarity,
			tiltSignCancelled = baseCoresets.tiltSignCancelled,
			walkFwdSamples = baseCoresets.walkFwdSamples,
		)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_BONES_13.copyOf(),
		)
		val s1Init = S1InitResult(
			psiBody0 = 0.0,
			phiInit = DoubleArray(maxS),
			dyInit = DoubleArray(maxS),
			lowerDamperGain = DoubleArray(0),
		)
		val ctx = UnifiedCalibrationSolver.buildMapSolveContext(
			activeSlots = active,
			slotIsImu = isImu,
			slotHasAccel = hasAcc,
			quarantined = quar,
			quarantinedMask = 0,
			durSec = 20.0,
			tStartSec = 0.0,
			tEndSec = 20.0,
			spliceBreakTimes = DoubleArray(0),
			stand = stand,
			coresets = coresets,
			s1Init = s1Init,
			config = cfg,
		)
		val xOpt = DoubleArray(ctx.layout.nParams)
		UnifiedCalibrationSolver.slimevrBonesToInternal(DEFAULT_BONES_13).copyInto(xOpt, 0, 0, 13)
		return ctx to xOpt
	}

	@Test
	fun testFixBReqBentUnsaturatedAndSaturatedCapParity() {
		// Fix B req_bent = min(cap_bent, max(8, ceil(0.10 * total))) boundary parity (9 cases).
		// Unsaturated 2-arm capture: total=93 (47 + 46) -> req_bent = min(12, max(8, 10)) = 10
		val (ctxPass, xPass) = makeArmBentCtx(47, 46, 6, 5) // total=93, bent=11
		assertTrue(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxPass, xPass))

		val (ctxEdgePass, xEdgePass) = makeArmBentCtx(47, 46, 5, 5) // total=93, bent=10
		assertTrue(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxEdgePass, xEdgePass))

		val (ctxEdgeFail, xEdgeFail) = makeArmBentCtx(47, 46, 5, 4) // total=93, bent=9
		assertFalse(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxEdgeFail, xEdgeFail))

		val (ctxZero, xZero) = makeArmBentCtx(47, 46, 0, 0) // total=93, bent=0
		assertFalse(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxZero, xZero))

		val (ctxLow, xLow) = makeArmBentCtx(47, 46, 4, 3) // total=93, bent=7
		assertFalse(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxLow, xLow))

		// Saturated 2-arm capture: total=320 (160 + 160) -> req_bent = min(12, max(8, 32)) = 12
		val (ctxSat, xSat) = makeArmBentCtx(160, 160, 6, 6) // total=320, bent=12
		assertTrue(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxSat, xSat))

		val (ctxSatLow, xSatLow) = makeArmBentCtx(160, 160, 6, 5) // total=320, bent=11
		assertFalse(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxSatLow, xSatLow))

		// Saturated 1-arm capture: total=160 (160 + 0) -> cap_bent = 8 -> req_bent = min(8, max(8, 16)) = 8
		val (ctxOnePass, xOnePass) = makeArmBentCtx(160, 0, 8, 0) // total=160, bent=8
		assertTrue(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxOnePass, xOnePass))

		val (ctxOneFail, xOneFail) = makeArmBentCtx(160, 0, 7, 0) // total=160, bent=7
		assertFalse(UnifiedCalibrationSolver.computeArmBentElbowOk(ctxOneFail, xOneFail))
	}

	// -----------------------------------------------------------------------
	// Fix C (P2) & Fix D (P3, D2a): Travel-gated < 60 s arm drift + k_sta parity + squat R4
	// -----------------------------------------------------------------------

	private fun makeMinimalArmCoresets(chTiltDegPerBall: DoubleArray? = null): Pair<UnifiedCalibrationSolver.StandAnchorResult, ChainCoresets> {
		val stand = UnifiedCalibrationSolver.StandAnchorResult(
			i0 = 0,
			t0Sec = 0.0,
			yStandHmd = 1.62,
			yHighP95 = 1.62,
			rHmd0 = IkMath.identityMat3(),
			psiHmd0 = 0.0,
			rRaw0 = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { IkMath.identityMat3() },
		)
		val m = chTiltDegPerBall?.size ?: 20
		val rtCh = DoubleArray(m * 9)
		val rtUa = DoubleArray(m * 9)
		val rHmd = DoubleArray(m * 9)
		for (i in 0 until m) {
			val tiltRad = Math.toRadians(chTiltDegPerBall?.get(i) ?: 0.0)
			val c = cos(tiltRad)
			val s = sin(tiltRad)
			val o = i * 9
			rtCh[o + 0] = 1.0
			rtCh[o + 4] = c
			rtCh[o + 5] = -s
			rtCh[o + 7] = s
			rtCh[o + 8] = c
			rtUa[o + 0] = 1.0
			rtUa[o + 4] = 1.0
			rtUa[o + 8] = 1.0
			rHmd[o + 0] = 1.0
			rHmd[o + 4] = 1.0
			rHmd[o + 8] = 1.0
		}
		val armL = ArmCoresetData(
			side = 0,
			sign = -1.0,
			slot = UnifiedCalibrationSolver.SLOT_L_UA,
			m = m,
			tSec = DoubleArray(m) { it * (40.0 / (m - 1).coerceAtLeast(1)) },
			w = DoubleArray(m) { 1.0 },
			pHmd = DoubleArray(m * 3),
			rHmd = rHmd,
			pHand = DoubleArray(m * 3),
			rtCh = rtCh,
			rtUa = rtUa,
			damperGain = DoubleArray(m) { 1.0 },
		)
		val maxS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val coresets = ChainCoresets(
			mHead = 0,
			headW = DoubleArray(0),
			headEp = IntArray(0),
			pHmdHead = DoubleArray(0),
			rHmdHead = DoubleArray(0),
			headTurnFrames = 0,
			mLower = 0,
			lowerIdx = IntArray(0),
			lowerT = DoubleArray(0),
			lowerW = DoubleArray(0),
			lowerSpL = DoubleArray(0),
			lowerSpR = DoubleArray(0),
			footQL = DoubleArray(0),
			footQR = DoubleArray(0),
			pHmdLower = DoubleArray(0),
			rHmdLower = DoubleArray(0),
			vHmdLowerXZ = DoubleArray(0),
			vHmdLowerY = DoubleArray(0),
			rtLower = arrayOfNulls(maxS),
			wLower = arrayOfNulls(maxS),
			squatBendFrames = 0,
			arms = listOf(armL),
			totalArmFrames = m,
			mSvf = 0,
			svfT = DoubleArray(0),
			svfW = DoubleArray(0),
			aHmdSvf = DoubleArray(0),
			kHmdSvf = DoubleArray(0),
			aSvf = arrayOfNulls(maxS),
			ktSvf = arrayOfNulls(maxS),
			svfValid = IntArray(0),
			svfIsWalk = BooleanArray(0),
			peakTiltDeg = DoubleArray(maxS),
			planarity = DoubleArray(maxS),
			tiltSignCancelled = BooleanArray(maxS),
			walkFwdSamples = 0,
		)
		return stand to coresets
	}

	@Test
	fun testFixCShortCaptureCalmLockedVsHighSpinUnlocked() {
		assertEquals(60.0, UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_SEC, 1e-12)
		assertEquals(720.0, UnifiedCalibrationSolver.SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG, 1e-12)

		val active = intArrayOf(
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
		val maxS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val isImu = BooleanArray(maxS) { true }
		val hasAcc = BooleanArray(maxS) { true }
		val quar = BooleanArray(maxS) { false }
		val (stand, coresets) = makeMinimalArmCoresets()
		val cfgMount = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_BONES_13.copyOf(),
		)
		val emptyBreaks = DoubleArray(0)

		// Calm < 60 s: arms suppressed in both buildMapStateLayout and clampEndDriftRad
		for (trav in doubleArrayOf(0.0, 350.0, 540.0, 719.9, Double.NaN)) {
			val lay = UnifiedCalibrationSolver.buildMapStateLayout(
				activeSlots = active,
				slotIsImu = isImu,
				slotHasAccel = hasAcc,
				quarantined = quar,
				durSec = 42.0,
				tStartSec = 0.0,
				tEndSec = 42.0,
				spliceBreakTimes = emptyBreaks,
				stand = stand,
				coresets = coresets,
				config = cfgMount,
				torsoYawTravelDeg = trav,
			)
			val iL = lay.slotPos[UnifiedCalibrationSolver.SLOT_L_UA]
			val iR = lay.slotPos[UnifiedCalibrationSolver.SLOT_R_UA]
			assertEquals(-1, lay.driftSlotIndex[iL], "Calm trav=$trav must lock L_UA drift")
			assertEquals(-1, lay.driftSlotIndex[iR], "Calm trav=$trav must lock R_UA drift")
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

		// High-spin < 60 s (>= 720 deg): arms unlocked & bounded by maxPhysicalDriftRad
		val lim42 = UnifiedCalibrationSolver.maxPhysicalDriftRad(42.0, isArm = true)
		val d8 = Math.toRadians(8.0)
		for (trav in doubleArrayOf(720.0, 850.0, 1268.0)) {
			val lay = UnifiedCalibrationSolver.buildMapStateLayout(
				activeSlots = active,
				slotIsImu = isImu,
				slotHasAccel = hasAcc,
				quarantined = quar,
				durSec = 42.0,
				tStartSec = 0.0,
				tEndSec = 42.0,
				spliceBreakTimes = emptyBreaks,
				stand = stand,
				coresets = coresets,
				config = cfgMount,
				torsoYawTravelDeg = trav,
			)
			val iL = lay.slotPos[UnifiedCalibrationSolver.SLOT_L_UA]
			val iR = lay.slotPos[UnifiedCalibrationSolver.SLOT_R_UA]
			assertTrue(lay.driftSlotIndex[iL] >= 0, "High-spin trav=$trav must unlock L_UA drift")
			assertTrue(lay.driftSlotIndex[iR] >= 0, "High-spin trav=$trav must unlock R_UA drift")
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
		}
	}

	@Test
	fun testFixD2aAutoMountKstaLiveParityAndDeepSquatR4Weighting() {
		val active = intArrayOf(
			UnifiedCalibrationSolver.SLOT_HIP,
			UnifiedCalibrationSolver.SLOT_CHEST,
			UnifiedCalibrationSolver.SLOT_L_UA,
		)
		val maxS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		val isImu = BooleanArray(maxS) { true }
		val hasAcc = BooleanArray(maxS) { true }
		val quar = BooleanArray(maxS) { false }
		val tilts = doubleArrayOf(0.0, 20.0, 30.0, 45.0, 60.0, 75.0)
		val (stand, coresets) = makeMinimalArmCoresets(tilts)
		val emptyBreaks = DoubleArray(0)

		val cfgMount = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = DEFAULT_BONES_13.copyOf(),
		)
		val cfgProp = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = false,
			initialBoneLengthsM = DEFAULT_BONES_13.copyOf(),
		)
		val layMount = UnifiedCalibrationSolver.buildMapStateLayout(
			active, isImu, hasAcc, quar, 40.0, 0.0, 40.0, emptyBreaks, stand, coresets, cfgMount,
		)
		val layProp = UnifiedCalibrationSolver.buildMapStateLayout(
			active, isImu, hasAcc, quar, 40.0, 0.0, 40.0, emptyBreaks, stand, coresets, cfgProp,
		)
		assertEquals(-1, layMount.idxArmKsta, "Auto-Mount must fix k_sta = 1.0 (idxArmKsta = -1)")
		assertTrue(layProp.idxArmKsta >= 0, "Proportions must retain free k_sta parameter")

		val s1Init = S1InitResult(
			psiBody0 = 0.0,
			phiInit = DoubleArray(maxS),
			dyInit = DoubleArray(maxS),
			lowerDamperGain = DoubleArray(0),
		)
		val ctx = UnifiedCalibrationSolver.buildMapSolveContext(
			activeSlots = active,
			slotIsImu = isImu,
			slotHasAccel = hasAcc,
			quarantined = quar,
			quarantinedMask = 0,
			durSec = 40.0,
			tStartSec = 0.0,
			tEndSec = 40.0,
			spliceBreakTimes = emptyBreaks,
			stand = stand,
			coresets = coresets,
			s1Init = s1Init,
			config = cfgMount,
		)
		val sw = ctx.sqrtWArms[0]
		assertEquals(1.0, sw[0], 1e-12) // 0 deg
		assertEquals(1.0, sw[1], 1e-12) // 20 deg
		assertEquals(1.0, sw[2], 1e-12) // 30 deg
		assertEquals(sqrt(0.60), sw[3], 1e-9) // 45 deg -> u=0.5 -> s=0.5 -> wSq=0.60
		assertEquals(sqrt(0.20), sw[4], 1e-12) // 60 deg -> wSq=0.20
		assertEquals(sqrt(0.20), sw[5], 1e-12) // 75 deg -> wSq=0.20
	}
}

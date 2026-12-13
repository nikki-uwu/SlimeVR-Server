package dev.slimevr.unit

import dev.slimevr.VRServer.Companion.getNextLocalTrackerId
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.IMUType
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Invariants verified (Tier 1 parallel-safe logic tests, zero shared mutable state, < 16 MB RAM):
 * 1. Sideways (~90 deg roll) and flat-pitched (~90 deg pitch) trackers calibrated via
 *    applyContinuousMountingFromStand do NOT flip 134-180 deg on subsequent resetFull() across
 *    room turns and 1 deg standing leans, while preserving exact R_adj, getWorldHeadingFix(),
 *    and copyRightMountRotD() consistency.
 * 2. Boundary crossings around 58 deg and 72 deg roll with compound pitch have zero cliff.
 * 3. Normal non-gimbal-locked trackers preserve exact 0.000000 deg parity.
 * 4. Post-restart saved mountRotFix (trySetMountingReset) on a sideways tracker does not flip.
 * 5. Side-lying resetYaw does not jump 180 deg across z = +-90 deg.
 * 6. ContinuousMountingCalibrator.applyOutcomeToSkeleton resets unconfident needReset trackers
 *    to current live headNowRef rather than stale refStand.
 */
class MountingGimbalLockFixTest {

	private fun qRotX(deg: Double): Quaternion {
		val r = Math.toRadians(deg) * 0.5
		return Quaternion(cos(r).toFloat(), sin(r).toFloat(), 0f, 0f)
	}

	private fun qRotY(deg: Double): Quaternion {
		val r = Math.toRadians(deg) * 0.5
		return Quaternion(cos(r).toFloat(), 0f, sin(r).toFloat(), 0f)
	}

	private fun qRotZ(deg: Double): Quaternion {
		val r = Math.toRadians(deg) * 0.5
		return Quaternion(cos(r).toFloat(), 0f, 0f, sin(r).toFloat())
	}

	private fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
		val ua = a.unit()
		val ub = b.unit()
		val d = abs(ua.w * ub.w + ua.x * ub.x + ua.y * ub.y + ua.z * ub.z).toDouble()
		return Math.toDegrees(2.0 * acos(min(1.0, d)))
	}

	private fun makeImu(pos: TrackerPosition): Tracker = Tracker(
		null,
		getNextLocalTrackerId(),
		"imu_$pos",
		"imu_$pos",
		pos,
		hasRotation = true,
		hasAcceleration = true,
		imuType = IMUType.ICM45686,
		allowReset = true,
		allowMounting = true,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
	}

	@Test
	fun testSidewaysAndFlatPitchedContinuousMountThenResetFullZeroFlip() {
		val cases = listOf(
			// Sideways HIP (134508-like: ~90 deg roll with FRONT / BACK presets)
			Triple(qRotX(5.0) * qRotZ(89.5), Quaternion.SLIMEVR.FRONT, qRotZ(1.0)),
			Triple(qRotX(0.0) * qRotZ(89.5), Quaternion.SLIMEVR.FRONT, qRotZ(1.0)),
			Triple(qRotX(-3.0) * qRotZ(-89.5), Quaternion.SLIMEVR.BACK, qRotZ(-1.0)),
			// Flat-pitched tracker (~90 deg pitch with LEFT / RIGHT presets)
			Triple(qRotZ(5.0) * qRotX(89.5), Quaternion.SLIMEVR.LEFT, qRotX(1.0)),
			Triple(qRotZ(0.0) * qRotX(-89.5), Quaternion.SLIMEVR.RIGHT, qRotX(-1.0)),
			// Boundary crossings around 58 deg and 72 deg with 45 deg pitch
			Triple(qRotZ(71.5) * qRotX(45.0), Quaternion.SLIMEVR.FRONT, qRotZ(1.0)),
			Triple(qRotZ(58.0) * qRotX(45.0), Quaternion.SLIMEVR.FRONT, qRotZ(1.0)),
		)

		val psi0Deg = 23.0
		val psi1Deg = 138.0
		val ref1 = qRotY(37.0)
		val bend = qRotX(45.0)
		val expectedBend = (ref1 * bend).unit()

		for ((idx, tc) in cases.withIndex()) {
			val (qSensorOnBody, mntPreset, dT) = tc
			val tr = makeImu(TrackerPosition.HIP)
			tr.resetsHandler.mountingOrientation = mntPreset

			val q0 = (qRotY(psi0Deg) * qSensorOnBody).unit()
			val mountPhiRad = Math.toRadians(-psi0Deg).toFloat()
			tr.setRotation(q0)
			tr.resetsHandler.applyContinuousMountingFromStand(
				qRawStand = q0,
				hmdYawStandRad = 0f,
				mountPhiRad = mountPhiRad,
			)

			// Verify OTPE R_right before resetFull matches qSensorOnBody^-1
			val rRight0 = DoubleArray(4)
			tr.resetsHandler.copyRightMountRotD(rRight0)
			val qRight0 = Quaternion(rRight0[3].toFloat(), rRight0[0].toFloat(), rRight0[1].toFloat(), rRight0[2].toFloat())
			val rRightErr0 = quatAngleDeg(qRight0, qSensorOnBody.inv())
			assertTrue(rRightErr0 < 0.05, "Case $idx pre-reset R_right err=$rRightErr0 deg")

			// Turn in room and lean 1 deg across YZX gimbal lock, then run resetFull(ref1)
			val q1 = (qRotY(psi1Deg) * dT * qSensorOnBody).unit()
			tr.setRotation(q1)
			tr.resetsHandler.resetFull(ref1)

			// 1. Standing pose matches ref1
			val standErr = quatAngleDeg(tr.getPhysicsRotation(), ref1)
			assertTrue(standErr < 0.05, "Case $idx post-resetFull stand err=$standErr deg")

			// 2. Forward bend must match ref1 * bend (no 134-180 deg mounting flip!)
			val qBend = (qRotY(psi1Deg) * bend * dT * qSensorOnBody).unit()
			tr.setRotation(qBend)
			val bendErr = quatAngleDeg(tr.getPhysicsRotation(), expectedBend)
			assertTrue(bendErr < 0.25, "Case $idx post-resetFull bend err=$bendErr deg (mounting flipped!)")

			// 3. Algebraic consistency of getWorldHeadingFix() and copyRightMountRotD():
			//    q_phys == getWorldHeadingFix() * q_raw * R_right
			val rRight1 = DoubleArray(4)
			tr.resetsHandler.copyRightMountRotD(rRight1)
			val qRight1 = Quaternion(rRight1[3].toFloat(), rRight1[0].toFloat(), rRight1[1].toFloat(), rRight1[2].toFloat())
			val qComposed = (tr.resetsHandler.getWorldHeadingFix() * qBend * qRight1).unit()
			val compErr = quatAngleDeg(qComposed, tr.getPhysicsRotation())
			assertTrue(compErr < 0.05, "Case $idx L*q*R composition err=$compErr deg")

			// 4. R_right shift across resetFull must stay tiny (< 2 deg, never > 75 deg OTPE wipe!)
			val rRightDelta = quatAngleDeg(qRight1, qRight0)
			assertTrue(rRightDelta < 2.0, "Case $idx R_right delta=$rRightDelta deg would wipe OTPE straps")

			// 5. World-adjusted acceleration must map sensor-frame accel identically to bone frame
			val localAcc = Vector3(0.4f, -0.3f, 0.85f)
			val rawWorldAcc = qBend.sandwich(localAcc)
			val adjAcc = tr.resetsHandler.getWorldAdjustedAccel(rawWorldAcc)
			val expectedAcc = tr.getPhysicsRotation().sandwich(qRight1.inv().sandwich(localAcc))
			val accErr = (adjAcc - expectedAcc).len()
			assertTrue(accErr < 1e-4f, "Case $idx world accel mismatch err=$accErr")
		}
	}

	@Test
	fun testSidewaysTrackerSavedMountAcrossRestartDoesNotFlip() {
		val qSensorOnBody = (qRotX(5.0) * qRotZ(89.5)).unit()
		val psi0Deg = 30.0
		val psi1Deg = 145.0
		val ref1 = qRotY(20.0)

		val tr1 = makeImu(TrackerPosition.HIP)
		tr1.resetsHandler.mountingOrientation = Quaternion.SLIMEVR.FRONT
		val q0 = (qRotY(psi0Deg) * qSensorOnBody).unit()
		tr1.setRotation(q0)
		tr1.resetsHandler.applyContinuousMountingFromStand(
			qRawStand = q0,
			hmdYawStandRad = 0f,
			mountPhiRad = Math.toRadians(-psi0Deg).toFloat(),
		)
		val savedMount = tr1.resetsHandler.mountRotFix

		// Simulate fresh restart where only mountingOrientation + saved mountRotFix are restored
		val tr2 = makeImu(TrackerPosition.HIP)
		tr2.resetsHandler.mountingOrientation = Quaternion.SLIMEVR.FRONT
		tr2.resetsHandler.saveMountingReset = true
		tr2.resetsHandler.trySetMountingReset(savedMount)

		val dT = qRotZ(1.0)
		val q1 = (qRotY(psi1Deg) * dT * qSensorOnBody).unit()
		tr2.setRotation(q1)
		tr2.resetsHandler.resetFull(ref1)

		val bend = qRotX(45.0)
		val qBend = (qRotY(psi1Deg) * bend * dT * qSensorOnBody).unit()
		tr2.setRotation(qBend)
		val bendErr = quatAngleDeg(tr2.getPhysicsRotation(), (ref1 * bend).unit())
		assertTrue(bendErr < 1.0, "Post-restart sideways tracker bend err=$bendErr deg")
	}

	@Test
	fun testNormalNonGimbalLockedTrackerExactParity() {
		// Standard upright tracker (15 deg pitch, 10 deg roll): |sin(z_YZX)| << 0.85
		val qSensor = (qRotZ(10.0) * qRotX(15.0)).unit()
		val tr = makeImu(TrackerPosition.CHEST)
		tr.resetsHandler.mountingOrientation = Quaternion.SLIMEVR.FRONT
		val q0 = (qRotY(25.0) * qSensor).unit()
		tr.setRotation(q0)
		tr.resetsHandler.applyContinuousMountingFromStand(
			qRawStand = q0,
			hmdYawStandRad = 0f,
			mountPhiRad = Math.toRadians(-25.0).toFloat(),
		)
		val mrotBefore = tr.resetsHandler.mountRotFix

		val dT = (qRotX(2.0) * qRotZ(-1.5)).unit()
		val q1 = (qRotY(110.0) * dT * qSensor).unit()
		tr.setRotation(q1)
		tr.resetsHandler.resetFull(qRotY(40.0))

		// Normal tracker MUST NOT alter mountRotFix during resetFull (exact bit-for-bit stock behavior)
		assertTrue(
			tr.resetsHandler.mountRotFix == mrotBefore,
			"Normal non-gimbal-locked tracker must preserve mountRotFix bit-for-bit across resetFull",
		)
	}

	@Test
	fun testSideLyingResetYawNoGimbalFlip() {
		val tr = makeImu(TrackerPosition.CHEST)
		tr.resetsHandler.mountingOrientation = Quaternion.SLIMEVR.BACK
		tr.setRotation(Quaternion.IDENTITY)
		tr.resetsHandler.resetFull(Quaternion.IDENTITY)

		val ref = qRotY(25.0)
		val qSideA = (qRotY(80.0) * qRotZ(89.5)).unit()
		val qSideB = (qRotY(80.0) * qRotZ(90.5)).unit()

		tr.setRotation(qSideA)
		tr.resetsHandler.resetYaw(ref)
		val rotA = tr.getPhysicsRotation()

		tr.setRotation(qSideB)
		tr.resetsHandler.resetYaw(ref)
		val rotB = tr.getPhysicsRotation()

		val jumpDeg = quatAngleDeg(rotA, rotB)
		assertTrue(jumpDeg < 3.0, "Side-lying resetYaw jumped $jumpDeg deg across z=90 deg")
	}

	@Test
	fun testApplyOutcomeToSkeletonUnconfidentSlotUsesHeadNowRefNotStaleRefStand() {
		val head = Tracker(
			null,
			getNextLocalTrackerId(),
			"hmd",
			"hmd",
			TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			isComputed = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val hip = makeImu(TrackerPosition.HIP).apply { needReset = true }
		val waist = makeImu(TrackerPosition.WAIST).apply { needReset = true }
		val chest = makeImu(TrackerPosition.CHEST).apply { needReset = true }

		// User stood facing 0 deg at StandLock, then turned +135 deg before clicking Stop
		val standYawRad = 0.0
		val endYawDeg = 135.0
		val qHeadEnd = qRotY(endYawDeg)
		head.setRotation(qHeadEnd)
		hip.setRotation(qRotY(endYawDeg))
		waist.setRotation(qRotY(endYawDeg))
		chest.setRotation(qRotY(endYawDeg))

		val hpm = HumanPoseManager(listOf(head, hip, waist, chest))
		val skel = hpm.skeleton
		try {
			val confident = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS)
			confident[0] = true // HIP confident
			confident[1] = false // WAIST unconfident -> must resetFull(headNowRef)
			confident[2] = true // CHEST confident
			val phiRad = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS)
			val qRawStand = Array(ContinuousMountingCalibrator.NUM_TRACKERS) { Quaternion.IDENTITY }

			val connected = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS)
			connected[0] = true
			connected[1] = true
			connected[2] = true
			val outcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = qRawStand,
				hmdYawStandRad = standYawRad,
				phiRad = phiRad,
				peakTiltDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS),
				planarity = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS),
				confident = confident,
				connected = connected,
				mermaidRefined = false,
				mermaidDeltaDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS),
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(
					appliedCount = 2,
					totalCount = 3,
					skippedParts = listOf("WAIST"),
					mermaidRefined = false,
					summary = "test",
				),
				rawSlotForCanonical = IntArray(ContinuousMountingCalibrator.MAX_SLOTS) { it },
			)

			ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel)

			assertFalse(waist.needReset, "Unconfident WAIST must clear needReset")
			val waistErrToHeadNow = quatAngleDeg(waist.getPhysicsRotation(), qHeadEnd)
			val waistErrToStaleStand = quatAngleDeg(waist.getPhysicsRotation(), EulerAngles(EulerOrder.YZX, 0f, standYawRad.toFloat(), 0f).toQuaternion())
			assertTrue(
				waistErrToHeadNow < 0.5,
				"Unconfident WAIST must align to live headNowRef (135 deg), got err=$waistErrToHeadNow deg (errToStaleStand=$waistErrToStaleStand deg)",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}
}

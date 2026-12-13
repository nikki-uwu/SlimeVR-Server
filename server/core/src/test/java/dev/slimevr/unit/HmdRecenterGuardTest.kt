package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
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
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class HmdRecenterGuardTest {

	companion object {
		private val REC_105837 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_105837.slimebin",
		)
		private val REC_230708 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_230708.slimebin",
		)
		private const val HEADER_BYTES = 32
		private const val REC_BYTES = 776
		private const val RAD_TO_DEG = 180.0 / PI

		private val BODY_9_POSITIONS = listOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
		)

		private fun makeHmd(allowVelocity: Boolean = true): Tracker = Tracker(
			device = null,
			id = 0,
			name = "sim_hmd",
			displayName = "Sim HMD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = true,
			allowVelocity = allowVelocity,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeBodyImus(trackRotDirection: Boolean = true): List<Tracker> = BODY_9_POSITIONS.mapIndexed { idx, pos ->
			Tracker(
				device = null,
				id = idx + 1,
				name = "sim_$pos",
				displayName = "Sim $pos",
				trackerPosition = pos,
				hasPosition = false,
				hasRotation = true,
				hasAcceleration = true,
				isComputed = false,
				allowReset = true,
				allowMounting = true,
				trackRotDirection = trackRotDirection,
			).apply {
				status = TrackerStatus.OK
				// Give every IMU non-trivial mounting, pitch, roll, and yaw before full reset
				resetsHandler.mountingOrientation = EulerAngles(
					EulerOrder.YZX,
					0f,
					Math.toRadians(-180.0 + idx * 37.0).toFloat(),
					0f,
				).toQuaternion().unit()
				val qRaw = EulerAngles(
					EulerOrder.YZX,
					Math.toRadians(12.0 - idx * 3.0).toFloat(),
					Math.toRadians(25.0 + idx * 19.0).toFloat(),
					Math.toRadians(-9.0 + idx * 2.5).toFloat(),
				).toQuaternion().unit()
				setRotation(qRaw)
				setAcceleration(Vector3(1.2f + idx * 0.15f, -0.4f, -0.8f + idx * 0.1f))
				resetsHandler.resetFull(Quaternion.IDENTITY)
				// Tilt each IMU after reset so pitch & roll are non-zero in world frame
				val qTilted = (
					qRaw *
						EulerAngles(
							EulerOrder.YZX,
							Math.toRadians(18.0 + idx * 2.0).toFloat(),
							Math.toRadians(-14.0 + idx * 4.0).toFloat(),
							Math.toRadians(11.0 - idx * 1.5).toFloat(),
						).toQuaternion()
					).unit()
				setRotation(qTilted)
				dataTick()
			}
		}

		private fun yawQ(deg: Double): Quaternion = Quaternion.rotationAroundYAxis(Math.toRadians(deg).toFloat())

		private fun vecDiff(a: Vector3, b: Vector3): Double {
			val dx = (a.x - b.x).toDouble()
			val dy = (a.y - b.y).toDouble()
			val dz = (a.z - b.z).toDouble()
			return sqrt(dx * dx + dy * dy + dz * dz)
		}
	}

	@Test
	fun testCleanPlayspaceRecenterShiftsRotationAndWorldAccelExactlyPreservingPitchRoll() {
		for (trackRotDir in listOf(false, true)) {
			val guard = HmdRecenterGuard()
			val hmd = makeHmd(allowVelocity = true)
			val imus = makeBodyImus(trackRotDirection = trackRotDir)
			var tNs = 1_000_000_000L

			// 20 normal live ticks @ 100 Hz with realistic micro-sway so HMD is actively worn
			for (i in 0 until 20) {
				val s = i * 0.01
				hmd.position = Vector3((0.002 * sin(s * 6.0)).toFloat(), (1.65 + 0.001 * cos(s * 4.0)).toFloat(), 0f)
				hmd.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						Math.toRadians(8.0 + 0.2 * sin(s * 5.0)).toFloat(),
						Math.toRadians(15.0 + 0.3 * cos(s * 3.0)).toFloat(),
						Math.toRadians(-4.0).toFloat(),
					).toQuaternion().unit(),
				)
				hmd.setVelocity(Vector3((0.012 * cos(s * 6.0)).toFloat(), (-0.004 * sin(s * 4.0)).toFloat(), 0.001f))
				val ev = guard.update(hmd, imus, tNs)
				assertEquals(HmdRecenterGuard.Event.NONE, ev)
				assertFalse(guard.isStabilizing)
				tNs += 10_000_000L
			}

			// Test BOTH +45 deg AND -110 deg playspace recenters (plus 0.40 m translation)
			for (shiftDeg in listOf(45.0, -110.0)) {
				val qExpectedShift = yawQ(shiftDeg)
				val preRots = imus.map { it.getRotation() }
				val preWorldAcc = imus.map { it.resetsHandler.getWorldAdjustedAccel(it.getAcceleration()) }

				// Apply pure world-Y playspace recenter + 0.40 m translation to HMD (IMUs unchanged!)
				hmd.position = hmd.position + Vector3(0.32f, 0.0f, -0.24f)
				hmd.setRotation((qExpectedShift * hmd.getRotation()).unit())
				hmd.setVelocity(Vector3(0.015f, -0.002f, 0.003f))

				val evCut = guard.update(hmd, imus, tNs)
				assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evCut, "Cut tick must enter STALL_HOLD pending 90 ms SE(2) settlement")
				assertTrue(guard.isPendingRecenter, "Pending recenter must be active during 90 ms settlement")
				assertTrue(guard.isStabilizing, "Pending recenter must engage stabilization hold")

				// Settle calmly for >= 90 ms (CONFIRM_WINDOW_S) before committing yawFix
				var ev = HmdRecenterGuard.Event.NONE
				for (k in 1..12) {
					tNs += 10_000_000L
					val s = k * 0.01
					hmd.position = hmd.position + Vector3((0.0003 * sin(s * 9.0)).toFloat(), 0f, 0f)
					hmd.setVelocity(Vector3((0.015 + 0.001 * k).toFloat(), -0.002f, 0.003f))
					val stepEv = guard.update(hmd, imus, tNs)
					if (stepEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
						ev = stepEv
						break
					}
					assertEquals(HmdRecenterGuard.Event.NONE, stepEv)
				}
				assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, ev, "Expected RECENTER_SHIFT for $shiftDeg deg after 90 ms settlement")
				assertFalse(guard.isPendingRecenter)
				assertTrue(guard.isStabilizing, "Recenter must engage 0.25 s stabilization hold")
				assertEquals(shiftDeg, guard.lastDeltaYawRad * RAD_TO_DEG, 1e-4, "Extracted deltaYaw mismatch")

				for (idx in imus.indices) {
					val expectedRot = (qExpectedShift * preRots[idx]).unit()
					val actualRot = imus[idx].getRotation()
					val rotErrDeg = IkMath.quatAngleDeg(expectedRot, actualRot)
					assertTrue(
						rotErrDeg < 1e-3,
						"IMU $idx (trackRotDir=$trackRotDir, shift=$shiftDeg) rot error $rotErrDeg deg >= 1e-3 deg",
					)

					val expectedAcc = qExpectedShift.sandwich(preWorldAcc[idx])
					val actualAcc = imus[idx].resetsHandler.getWorldAdjustedAccel(imus[idx].getAcceleration())
					val accErr = vecDiff(expectedAcc, actualAcc)
					assertTrue(
						accErr < 1e-4,
						"IMU $idx (trackRotDir=$trackRotDir, shift=$shiftDeg) worldAccel error $accErr >= 1e-4",
					)
				}

				// Advance 30 live ticks (0.30 s > 0.25 s debounce) so stabilization releases cleanly
				for (i in 0 until 30) {
					tNs += 10_000_000L
					val s = i * 0.01
					hmd.position = hmd.position + Vector3(0.0005f, (0.0003 * sin(s * 8.0)).toFloat(), 0f)
					hmd.setVelocity(Vector3((0.05 + 0.002 * i).toFloat(), 0.001f, -0.001f))
					assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
				}
				assertFalse(guard.isStabilizing, "Stabilization hold should release after 0.25 s continuous live frames")
				tNs += 10_000_000L
			}
			assertEquals(2L, guard.recenterCount)
		}
	}

	@Test
	fun testDoubleCutRecenter50MsApartComposesBothShiftsAccurately() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd()
		val imus = makeBodyImus(trackRotDirection = false)
		var tNs = 1_000_000_000L

		for (i in 0 until 15) {
			hmd.position = Vector3((i * 0.001f), 1.65f, 0f)
			hmd.setRotation(Quaternion.IDENTITY)
			hmd.setVelocity(Vector3(0.01f + i * 0.001f, 0f, 0f))
			guard.update(hmd, imus, tNs)
			tNs += 10_000_000L
		}
		val preRot0 = imus[0].getRotation()

		// Cut 1: +30 deg + 0.25 m -> enters STALL_HOLD pending settlement
		hmd.position = hmd.position + Vector3(0.25f, 0f, 0f)
		hmd.setRotation((yawQ(30.0) * hmd.getRotation()).unit())
		hmd.setVelocity(Vector3(0.03f, 0f, 0f))
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs))
		assertTrue(guard.isPendingRecenter)

		// 50 ms of live ticks, then Cut 2: +20 deg + 0.25 m -> composes into single pending +50 deg
		for (i in 1..4) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.0005f, 0f, 0f)
			hmd.setVelocity(Vector3(0.03f + i * 0.002f, 0f, 0f))
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
		}
		tNs += 10_000_000L
		hmd.position = hmd.position + Vector3(0f, 0f, 0.25f)
		hmd.setRotation((yawQ(20.0) * hmd.getRotation()).unit())
		hmd.setVelocity(Vector3(0.045f, 0f, 0f))
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs))
		assertTrue(guard.isPendingRecenter)

		// Settle >= 90 ms -> commits single exact +50.0 deg shift!
		var commitEv = HmdRecenterGuard.Event.NONE
		for (i in 1..12) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3((if (i % 2 == 0) 0.0005f else -0.0005f), 0f, 0f)
			hmd.setVelocity(Vector3(0.045f + i * 0.002f, 0f, 0f))
			val stepEv = guard.update(hmd, imus, tNs)
			if (stepEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				commitEv = stepEv
				break
			}
			assertEquals(HmdRecenterGuard.Event.NONE, stepEv)
		}
		assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, commitEv)

		val errDeg = IkMath.quatAngleDeg((yawQ(50.0) * preRot0).unit(), imus[0].getRotation())
		assertTrue(errDeg < 1e-3, "Double-cut cumulative error $errDeg deg >= 1e-3 deg")
		assertEquals(1L, guard.recenterCount)
		assertEquals(50.0, guard.totalShiftDeg, 1e-3)
	}

	@Test
	fun testRedonAfterFrozenOrDisconnectedHmdAppliesZeroYawShift() {
		// Case A: Bit-identical frozen HMD for 0.30 s (>= 0.25 s PRECUT_FROZEN_S), then +65 deg & 0.50 m jump
		val guardA = HmdRecenterGuard()
		val hmdA = makeHmd()
		val imusA = makeBodyImus(trackRotDirection = false)
		var tNs = 1_000_000_000L
		hmdA.position = Vector3(0f, 1.0f, 0f)
		hmdA.setRotation(Quaternion.IDENTITY)
		hmdA.setVelocity(Vector3.NULL)
		val preRotsA = imusA.map { it.getRotation() }

		for (i in 0 until 32) { // 0.32 s exact identical pose
			assertEquals(HmdRecenterGuard.Event.NONE, guardA.update(hmdA, imusA, tNs))
			tNs += 10_000_000L
		}
		// User picks up and puts headset back on -> big jump
		hmdA.position = Vector3(0.45f, 1.65f, -0.30f)
		hmdA.setRotation(yawQ(65.0))
		hmdA.setVelocity(Vector3(0.2f, 0.4f, -0.1f))
		val evA = guardA.update(hmdA, imusA, tNs)
		assertEquals(HmdRecenterGuard.Event.GLITCH_HOLD, evA, "Re-don after frozen HMD must be GLITCH_HOLD, never RECENTER_SHIFT")
		assertEquals(0f, guardA.lastDeltaYawRad, 0f)
		assertEquals(0L, guardA.recenterCount)
		assertTrue(guardA.isStabilizing)
		for (idx in imusA.indices) {
			assertEquals(0.0, IkMath.quatAngleDeg(preRotsA[idx], imusA[idx].getRotation()), 1e-6)
		}

		// Case B: HMD status drops to DISCONNECTED for 0.30 s, then returns at +80 deg & 0.60 m
		val guardB = HmdRecenterGuard()
		val hmdB = makeHmd()
		val imusB = makeBodyImus(trackRotDirection = false)
		val preRotsB = imusB.map { it.getRotation() }
		tNs = 1_000_000_000L
		guardB.update(hmdB, imusB, tNs)
		hmdB.status = TrackerStatus.DISCONNECTED
		for (i in 1..30) {
			tNs += 10_000_000L
			assertEquals(HmdRecenterGuard.Event.HMD_LOST, guardB.update(hmdB, imusB, tNs))
			assertTrue(guardB.isHmdLost && guardB.isStabilizing)
		}
		tNs += 10_000_000L
		hmdB.status = TrackerStatus.OK
		hmdB.position = Vector3(0.60f, 1.62f, 0.15f)
		hmdB.setRotation(yawQ(80.0))
		assertEquals(HmdRecenterGuard.Event.GLITCH_HOLD, guardB.update(hmdB, imusB, tNs))
		assertEquals(0L, guardB.recenterCount)
		assertTrue(guardB.isStabilizing)
		for (idx in imusB.indices) {
			assertEquals(0.0, IkMath.quatAngleDeg(preRotsB[idx], imusB[idx].getRotation()), 1e-6)
		}
	}

	@Test
	fun testSteamVrLinearDeadReckoningVelocitySilenceDetectedWithin110MsAndDebounces250Ms() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = true)
		val imus = makeBodyImus(trackRotDirection = false)
		var tNs = 1_000_000_000L

		// 1. Standing still with zero velocity (0, 0, 0) for 0.50 s MUST NOT trigger HMD_LOST!
		hmd.setVelocity(Vector3.NULL)
		for (i in 0 until 50) {
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
			assertFalse(guard.isHmdLost)
			tNs += 10_000_000L
		}

		// 2. Smooth live motion (changing velocity every frame) -> normal
		for (i in 0 until 20) {
			hmd.position = hmd.position + Vector3(0.005f, 0f, 0f)
			hmd.setVelocity(Vector3(0.50f + i * 0.003f, 0.01f, -0.02f))
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
			tNs += 10_000_000L
		}

		// 3. SteamVR tracking loss -> linear dead-reckoning! Position keeps advancing smoothly
		// while vVelocity stays BIT-IDENTICAL for 1.8 s! Must be caught within <= 0.11 s!
		val stuckVel = Vector3(0.557f, 0.01f, -0.02f)
		var detectedAtS = -1.0
		val drStartNs = tNs
		for (i in 0 until 40) {
			hmd.position = hmd.position + Vector3(stuckVel.x * 0.01f, stuckVel.y * 0.01f, stuckVel.z * 0.01f)
			hmd.setVelocity(stuckVel)
			val ev = guard.update(hmd, imus, tNs)
			if (ev == HmdRecenterGuard.Event.HMD_LOST && detectedAtS < 0.0) {
				detectedAtS = (tNs - drStartNs) * 1e-9
			}
			tNs += 10_000_000L
		}
		assertTrue(
			detectedAtS in 0.099..0.115,
			"Expected bit-identical dead-reckoning detection within ~0.10-0.11 s, got $detectedAtS s",
		)
		assertTrue(guard.isHmdLost && guard.isStabilizing)

		// 4. Tracking returns (fresh changing velocity + snapped pose) -> GLITCH_HOLD + 0.25 s debounce!
		hmd.position = Vector3(0.10f, 1.65f, 0.0f)
		hmd.setRotation(yawQ(25.0))
		hmd.setVelocity(Vector3(0.02f, 0.0f, 0.01f))
		assertEquals(HmdRecenterGuard.Event.GLITCH_HOLD, guard.update(hmd, imus, tNs))
		assertEquals(0L, guard.recenterCount)
		assertTrue(guard.isStabilizing)

		// Stay stabilizing for < 0.24 s, then release cleanly once >= 0.25 s continuous live frames elapse
		for (i in 1..23) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.001f, 0f, 0f)
			hmd.setVelocity(Vector3(0.02f + i * 0.001f, 0f, 0.01f))
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
			assertTrue(guard.isStabilizing, "Should still be debouncing at ${i * 10} ms < 250 ms")
		}
		for (i in 24..27) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.001f, 0f, 0f)
			hmd.setVelocity(Vector3(0.02f + i * 0.001f, 0f, 0.01f))
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
		}
		assertFalse(guard.isStabilizing, "Debounce should clear cleanly after >= 0.25 s continuous live frames")
	}

	@Test
	fun testHostTimingStallAndSimultaneousBodyMotionNeverFalseRecenter() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd()
		val imus = makeBodyImus(trackRotDirection = false)
		var tNs = 1_000_000_000L

		for (i in 0 until 20) {
			hmd.position = Vector3(i * 0.002f, 1.65f, 0f)
			hmd.setRotation(Quaternion.IDENTITY)
			hmd.setVelocity(Vector3(0.20f + i * 0.001f, 0f, 0f))
			guard.update(hmd, imus, tNs)
			tNs += 10_000_000L
		}
		val preRots = imus.map { it.getRotation() }

		// 1. Host timing stall (dt = 0.25 s) where BOTH HMD and IMUs moved far across the gap
		tNs += 250_000_000L
		hmd.position = hmd.position + Vector3(0.30f, 0f, 0f)
		hmd.setRotation(yawQ(35.0))
		hmd.setVelocity(Vector3(0.35f, 0f, 0f))
		for (imu in imus) {
			imu.setRotation((yawQ(25.0) * imu.getRawRotation()).unit())
		}
		val evStall = guard.update(hmd, imus, tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evStall)
		assertEquals(0f, guard.lastDeltaYawRad, 0f)
		assertEquals(0L, guard.recenterCount)
		assertTrue(guard.isStabilizing)

		// 2. Normal dt (10 ms) simultaneous jump on BOTH HMD (+30 deg) AND body IMUs (+20 deg >= 10 deg) -> STALL_HOLD, no recenter!
		for (i in 0 until 30) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.001f, 0f, 0f)
			hmd.setVelocity(Vector3(0.10f + i * 0.001f, 0f, 0f))
			guard.update(hmd, imus, tNs)
		}
		tNs += 10_000_000L
		hmd.setRotation((yawQ(30.0) * hmd.getRotation()).unit())
		imus[2].setRotation((yawQ(20.0) * imus[2].getRawRotation()).unit())
		val evSimul = guard.update(hmd, imus, tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evSimul)
		assertEquals(0L, guard.recenterCount)
		assertTrue(preRots.isNotEmpty())
	}

	@Test
	fun testSvf4SpikeSuppressionAndStrapUHatPreservedAcross90DegPlayspaceRecenter() {
		val hmd = makeHmd(allowVelocity = true)
		val imus = makeBodyImus(trackRotDirection = false)
		val all = ArrayList<Tracker>().apply {
			add(hmd)
			addAll(imus)
		}
		val hpm = HumanPoseManager(all)
		val skel = HumanSkeleton(hpm, all)
		val mgr = skel.ikHeadingManager
		mgr.trackerPositionEstimator.onMountingOrFullReset(skel)
		mgr.autoHeading.seedRefEqualizeState(DoubleArray(9) { 4.5 }, isUprightStart = true)

		var tNs = 1_000_000_000L
		// Feed two seconds including the full 1.5 s post-reset settling interval.
		for (i in 0 until 200) {
			val s = i * 0.01
			hmd.position = Vector3((0.05 * sin(s * 2.0)).toFloat(), (1.65 + 0.02 * cos(s * 3.0)).toFloat(), (0.04 * sin(s * 1.5)).toFloat())
			hmd.setRotation(yawQ(10.0 * sin(s)))
			hmd.setVelocity(Vector3((0.10 * cos(s * 2.0)).toFloat(), (-0.06 * sin(s * 3.0)).toFloat(), (0.06 * cos(s * 1.5)).toFloat()))
			hmd.dataTick()
			for (imu in imus) imu.dataTick()
			mgr.feedPackets(all, tNs)
			tNs += 10_000_000L
		}
		mgr.autoHeading.refreshSnapshot()
		assertTrue(mgr.autoHeading.lastSnapshot.bufferFillSec > 0.0, "Expected 25 Hz ring populated before recenter")

		// Snapshot u_hat and appliedYawDeg right before abrupt +90 deg + 0.50 m playspace recenter
		val uBefore = mgr.trackerPositionEstimator.exportOffsetsMap()
		val appliedBefore = mgr.autoHeading.getAppliedYawDeg(0)
		assertTrue(appliedBefore > 3.0, "Expected non-zero live appliedYawDeg before recenter, got $appliedBefore")

		// Inject abrupt +90 deg + 0.50 m playspace recenter -> STALL_HOLD on cut tick, commits at >= 90 ms!
		hmd.position = hmd.position + Vector3(0.50f, 0.0f, 0.0f)
		hmd.setRotation((yawQ(90.0) * hmd.getRotation()).unit())
		hmd.setVelocity(Vector3(0.08f, -0.02f, 0.03f))
		hmd.dataTick()
		mgr.feedPackets(all, tNs)

		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, mgr.hmdRecenterGuard.lastEvent)
		assertTrue(mgr.hmdRecenterGuard.isStabilizing)
		assertFalse(mgr.frontEndBus.hmdSvfUsable, "SVF4 must reset cleanly on recenter cut so no 1000 m/s^2 spike enters Gram")

		// Step calmly through the 90 ms settlement window until RECENTER_SHIFT commits
		var committed = false
		for (i in 1..12) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3((if (i % 2 == 0) 0.0005f else -0.0005f), 0f, 0f)
			hmd.setVelocity(Vector3(0.08f + i * 0.001f, -0.02f, 0.03f))
			hmd.dataTick()
			for (imu in imus) imu.dataTick()
			mgr.feedPackets(all, tNs)
			if (mgr.hmdRecenterGuard.lastEvent == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				committed = true
				break
			}
		}
		assertTrue(committed, "Expected RECENTER_SHIFT commit after 90 ms settlement")
		assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, mgr.hmdRecenterGuard.lastEvent)
		assertTrue(mgr.hmdRecenterGuard.isStabilizing)
		assertFalse(mgr.frontEndBus.hmdSvfUsable, "SVF4 must remain reset on recenter commit")
		mgr.autoHeading.refreshSnapshot()
		assertEquals(0.0, mgr.autoHeading.lastSnapshot.bufferFillSec, 1e-9, "HeadingActuator 25 Hz ring must flush step discontinuity")
		// Live appliedYawDeg stays intact across the recenter (zero avatar snap!)
		assertEquals(appliedBefore, mgr.autoHeading.getAppliedYawDeg(0), 1e-6)

		// Run 20 ticks inside stabilization hold -> u_hat remains 100% uncorrupted (0.0000 mm diff)!
		for (i in 1..20) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.001f, 0f, 0f)
			hmd.setVelocity(Vector3(0.08f + i * 0.001f, 0f, 0f))
			hmd.dataTick()
			for (imu in imus) imu.dataTick()
			mgr.feedPackets(all, tNs)
		}
		val uAfter = mgr.trackerPositionEstimator.exportOffsetsMap()
		assertEquals(uBefore.keys, uAfter.keys)
		for ((k, beforeVals) in uBefore) {
			val afterVals = uAfter[k]!!
			assertEquals(beforeVals.size, afterVals.size)
			for (idx in beforeVals.indices) {
				assertEquals(beforeVals[idx], afterVals[idx], 1e-12, "Strap u_hat[$k][$idx] was corrupted across recenter!")
			}
		}
	}

	@Test
	fun testZeroFalseRecenterTriggersAcrossRealHighRateRecordings105837And230708() {
		assumeTrue(REC_105837.exists(), "Local recording not present: ${REC_105837.path}")
		assumeTrue(REC_230708.exists(), "Local recording not present: ${REC_230708.path}")

		for (file in listOf(REC_105837, REC_230708)) {
			val guard = HmdRecenterGuard()
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val buf = ByteArray(REC_BYTES)
			val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
			var frames = 0L
			var stalls = 0L
			var glitches = 0L

			BufferedInputStream(FileInputStream(file), 1 shl 20).use { bis ->
				var skipped = 0
				while (skipped < HEADER_BYTES) {
					val r = bis.read(buf, 0, HEADER_BYTES - skipped)
					if (r < 0) break
					skipped += r
				}
				while (true) {
					var read = 0
					while (read < REC_BYTES) {
						val r = bis.read(buf, read, REC_BYTES - read)
						if (r < 0) break
						read += r
					}
					if (read < REC_BYTES) break

					val tsNs = bb.getLong(0)
					hmd.position = Vector3(bb.getFloat(24), bb.getFloat(28), bb.getFloat(32))
					hmd.setRotation(Quaternion(bb.getFloat(48), bb.getFloat(36), bb.getFloat(40), bb.getFloat(44)).unit())
					for (j in 0 until 9) {
						val o = 120 + j * 48
						imus[j].setRotation(Quaternion(bb.getFloat(o + 12), bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8)).unit())
					}
					when (guard.update(hmd, imus, tsNs)) {
						HmdRecenterGuard.Event.STALL_HOLD -> stalls++
						HmdRecenterGuard.Event.GLITCH_HOLD -> glitches++
						else -> {}
					}
					frames++
				}
			}

			println(
				"[HmdRecenterGuardTest] ${file.name}: frames=$frames, recenterCount=${guard.recenterCount}, " +
					"stalls=$stalls, glitches=$glitches",
			)
			assertTrue(frames > 10_000L, "Expected > 10k frames in ${file.name}, got $frames")
			assertEquals(
				0L,
				guard.recenterCount,
				"Expected EXACT 0 false recenter triggers across real capture ${file.name}, got ${guard.recenterCount}!",
			)
		}
	}

	private fun makeController(id: Int, pos: Vector3, yawDeg: Double = 0.0): Tracker = Tracker(
		device = null,
		id = id,
		name = "sim_ctrl_$id",
		displayName = "Sim Ctrl $id",
		trackerPosition = if (id == 50) TrackerPosition.LEFT_HAND else TrackerPosition.RIGHT_HAND,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = false,
		allowVelocity = false,
		isHmd = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		position = pos
		setRotation(yawQ(yawDeg))
	}

	private fun rotYVec(v: Vector3, rad: Double): Vector3 {
		val c = cos(rad)
		val s = sin(rad)
		return Vector3(
			(c * v.x + s * v.z).toFloat(),
			v.y,
			(-s * v.x + c * v.z).toFloat(),
		)
	}

	/**
	 * Invariant: A 172 ms VRLink 6-DoF constant-screw linear dead-reckoning streak followed by a
	 * +19.8 deg catch-up snap (with still body IMUs, hasVel=false) must yield 0 RECENTER_SHIFT
	 * triggers both WITH and WITHOUT controllers.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testConstantScrew6DofLinearDeadReckoning172MsHitchRejectedWithAndWithoutControllers() {
		for (withCtrl in listOf(false, true)) {
			val guard = HmdRecenterGuard()
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val lh = if (withCtrl) makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 10.0) else null
			val rh = if (withCtrl) makeController(51, Vector3(0.25f, 1.10f, -0.35f), -10.0) else null
			val dtNs = 6_160_000L // ~162 Hz
			var tNs = 1_000_000_000L

			// 15 normal live ticks with non-screw motion
			for (k in 0 until 15) {
				val s = k * 0.00616
				hmd.position = Vector3((0.002 * sin(s * 9.0)).toFloat(), (1.65 + 0.001 * cos(s * 7.0)).toFloat(), (0.001 * sin(s * 5.0)).toFloat())
				hmd.setRotation(yawQ(0.4 * sin(s * 8.0)))
				lh?.let { it.position = Vector3((-0.25 + 0.001 * sin(s * 6.0)).toFloat(), 1.10f, -0.35f) }
				rh?.let { it.position = Vector3((0.25 + 0.001 * cos(s * 6.0)).toFloat(), 1.10f, -0.35f) }
				assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
				tNs += dtNs
			}

			// 28 frames (~172.5 ms) of 6-DoF constant-screw linear dead-reckoning (exact VRLink 055701 signature)
			val stepPos = Vector3(0.0012f, -0.0003f, 0.0008f)
			val stepRot = EulerAngles(
				EulerOrder.YZX,
				Math.toRadians(0.05).toFloat(),
				Math.toRadians(0.35).toFloat(),
				Math.toRadians(-0.02).toFloat(),
			).toQuaternion().unit()
			for (k in 0 until 28) {
				if (k != 16) { // include realistic 1-frame 6 ms bit-freeze dip mid-DR
					hmd.position = hmd.position + stepPos
					hmd.setRotation((stepRot * hmd.getRotation()).unit())
				}
				lh?.let { it.position = it.position + Vector3(0.0002f, 0f, 0f) }
				rh?.let { it.position = it.position + Vector3(-0.0002f, 0f, 0f) }
				assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
				tNs += dtNs
			}

			val preRots = imus.map { it.getRotation() }
			// Catch-up snap (+19.83 deg, 4.11 cm) while body IMUs are completely still
			hmd.position = hmd.position + Vector3(0.035f, 0.005f, -0.021f)
			hmd.setRotation((yawQ(19.83) * hmd.getRotation()).unit())
			val evSnap = guard.update(hmd, imus, tNs, lh, rh)
			assertEquals(
				HmdRecenterGuard.Event.STALL_HOLD,
				evSnap,
				"172 ms 6-DoF constant-screw DR catch-up must be STALL_HOLD (withCtrl=$withCtrl)",
			)
			assertFalse(guard.isPendingRecenter, "DR catch-up must NEVER enter pending recenter (withCtrl=$withCtrl)")
			assertEquals(0L, guard.recenterCount)

			// Advance 25 calm frames to verify zero delayed trigger
			for (k in 0 until 25) {
				tNs += dtNs
				hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
				guard.update(hmd, imus, tNs, lh, rh)
			}
			assertEquals(0L, guard.recenterCount, "Zero false recenters expected after 172 ms DR hitch (withCtrl=$withCtrl)")
			for (idx in imus.indices) {
				assertEquals(0.0, IkMath.quatAngleDeg(preRots[idx], imus[idx].getRotation()), 1e-6)
			}
		}
	}

	/**
	 * Invariant: Non-rigid optical constellation violation (LH/RH disagreeing with HMD SE(2) step)
	 * must abort pending recenter as STALL_HOLD with 0 yawFix shifts.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testNonRigidControllerSe2ViolationRejectsFalseRecenter() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = false)
		val imus = makeBodyImus(trackRotDirection = false)
		val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 5.0)
		val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), -5.0)
		var tNs = 1_000_000_000L

		for (k in 0 until 20) {
			val s = k * 0.01
			hmd.position = Vector3((0.002 * sin(s * 7.0)).toFloat(), 1.65f, 0f)
			hmd.setRotation(yawQ(0.2 * cos(s * 6.0)))
			lh.position = Vector3((-0.25 + 0.001 * sin(s * 5.0)).toFloat(), 1.10f, -0.35f)
			rh.position = Vector3((0.25 + 0.001 * cos(s * 5.0)).toFloat(), 1.10f, -0.35f)
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
			tNs += 10_000_000L
		}

		// HMD jumps +20 deg, but LH jumps -20 deg (opposite sign) and RH jumps +50 deg -> non-rigid!
		hmd.position = hmd.position + Vector3(0.05f, 0f, 0f)
		hmd.setRotation((yawQ(20.0) * hmd.getRotation()).unit())
		lh.setRotation((yawQ(-20.0) * lh.getRotation()).unit())
		rh.setRotation((yawQ(50.0) * rh.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))
		assertTrue(guard.isPendingRecenter)

		var aborted = false
		for (k in 1..15) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
			val ev = guard.update(hmd, imus, tNs, lh, rh)
			if (ev == HmdRecenterGuard.Event.STALL_HOLD) {
				aborted = true
				break
			}
		}
		assertTrue(aborted, "Non-rigid controller SE(2) violation must abort after 25 ms pipe-stagger grace")
		assertFalse(guard.isPendingRecenter)
		assertEquals(0L, guard.recenterCount)
	}

	/**
	 * Invariant: A G1 bit-identical frozen controller (>= 0.10 s) is excluded cleanly from SE(2)
	 * checking so a genuine playspace recenter with one live controller still commits exact yaw.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testG1FrozenControllerIgnoredCleanlySoRealRecenterSucceeds() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = false)
		val imus = makeBodyImus(trackRotDirection = false)
		val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 0.0)
		val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), 0.0)
		var tNs = 1_000_000_000L

		for (k in 0 until 25) {
			hmd.position = Vector3((0.001f * (k % 3)), 1.65f, 0f)
			// lh stays bit-identical for 0.25 s (>= 0.10 s CTRL_G1_FREEZE_S)
			rh.position = Vector3((0.25f + 0.001f * (k % 3)), 1.10f, -0.35f)
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
			tNs += 10_000_000L
		}

		// Real +60 deg recenter moves HMD and live RH; G1-frozen LH stays stuck at old coords
		val rad = Math.toRadians(60.0)
		val qRy = yawQ(60.0)
		hmd.position = rotYVec(hmd.position, rad)
		hmd.setRotation((qRy * hmd.getRotation()).unit())
		rh.position = rotYVec(rh.position, rad)
		rh.setRotation((qRy * rh.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))

		var committed = false
		for (k in 1..12) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0005f else -0.0005f), 0f, 0f)
			rh.position = rh.position + Vector3((if (k % 2 == 0) 0.0005f else -0.0005f), 0f, 0f)
			if (guard.update(hmd, imus, tNs, lh, rh) == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				committed = true
				break
			}
		}
		assertTrue(committed, "Real recenter with 1 G1-frozen + 1 live controller must succeed")
		assertEquals(1L, guard.recenterCount)
		assertEquals(60.0, guard.totalShiftDeg, 1e-3)
	}

	/**
	 * Invariant: Even with 0 controllers and 0 pre-DR, a high-rate optical snapback (-5.17 deg @ 709 deg/s
	 * at ~45 ms post-cut) must abort pending recenter as GLITCH_HOLD with 0 triggers.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testPostCutSnapbackHighRateImpulseRejectedAsGlitchHold() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = false)
		val imus = makeBodyImus(trackRotDirection = false)
		val dtNs = 7_300_000L // ~137 Hz -> -5.17 deg / 7.3 ms = 708.2 deg/s
		var tNs = 1_000_000_000L

		for (k in 0 until 20) {
			val s = k * 0.0073
			hmd.position = Vector3((0.002 * sin(s * 9.0)).toFloat(), (1.65 + 0.001 * cos(s * 7.0)).toFloat(), 0f)
			hmd.setRotation(yawQ(0.4 * sin(s * 8.0)))
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
			tNs += dtNs
		}

		// Abrupt +20 deg jump (no DR, no controllers) -> STALL_HOLD pending
		hmd.position = Vector3(0.04f, 1.65f, 0.01f)
		hmd.setRotation((yawQ(20.0) * hmd.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs))
		assertTrue(guard.isPendingRecenter)

		// 5 calm frames (~36.5 ms), then -5.17 deg snapback at ~43.8 ms (~708 deg/s > 250 deg/s) -> GLITCH_HOLD!
		for (k in 0 until 5) {
			tNs += dtNs
			hmd.position = hmd.position + Vector3(0.0005f, 0f, 0f)
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs))
		}
		tNs += dtNs
		hmd.setRotation((yawQ(-5.17) * hmd.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.GLITCH_HOLD, guard.update(hmd, imus, tNs))
		assertFalse(guard.isPendingRecenter)
		assertEquals(0L, guard.recenterCount)
	}

	/**
	 * Invariant: Real playspace recenters after >= 0.50 s quiet standing succeed across 0/1/2 controllers
	 * and both hasVel=true/false, committing exact delta-yaw after the 90 ms settlement window.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testRealRecenterMatrixZeroOneTwoControllersVelAndQuietStanding() {
		val shifts = listOf(16.91, -78.18, 45.0, -110.0)
		for (shiftDeg in shifts) {
			for (nCtrl in 0..2) {
				for (hasVel in listOf(false, true)) {
					val guard = HmdRecenterGuard()
					val hmd = makeHmd(allowVelocity = hasVel)
					val imus = makeBodyImus(trackRotDirection = false)
					val lh = if (nCtrl >= 1) makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 15.0) else null
					val rh = if (nCtrl >= 2) makeController(51, Vector3(0.28f, 1.05f, -0.32f), -20.0) else null
					var tNs = 1_000_000_000L

					// 0.55 s quiet standing with micro-noise before recenter
					for (k in 0 until 55) {
						val s = k * 0.01
						hmd.position = Vector3((0.0004 * sin(s * 13.0)).toFloat(), (1.65 + 0.0003 * cos(s * 11.0)).toFloat(), (0.0004 * sin(s * 7.0)).toFloat())
						hmd.setRotation(yawQ(0.08 * sin(s * 9.0)))
						if (hasVel) {
							hmd.setVelocity(Vector3((0.01 + 0.002 * cos(s * 13.0)).toFloat(), (0.001 * sin(s * 11.0)).toFloat(), -0.002f))
						}
						lh?.let { it.position = Vector3((-0.25 + 0.0002 * sin(s * 8.0)).toFloat(), 1.10f, -0.35f) }
						rh?.let { it.position = Vector3((0.28 + 0.0002 * cos(s * 8.0)).toFloat(), 1.05f, -0.32f) }
						assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
						tNs += 10_000_000L
					}

					// Apply rigid SE(2) playspace recenter to HMD + live controllers (IMUs unchanged)
					val rad = Math.toRadians(shiftDeg)
					val qRy = yawQ(shiftDeg)
					val tShift = Vector3(0.30f, 0f, -0.20f)
					hmd.position = rotYVec(hmd.position, rad) + tShift
					hmd.setRotation((qRy * hmd.getRotation()).unit())
					lh?.let {
						it.position = rotYVec(it.position, rad) + tShift
						it.setRotation((qRy * it.getRotation()).unit())
					}
					rh?.let {
						it.position = rotYVec(it.position, rad) + tShift
						it.setRotation((qRy * it.getRotation()).unit())
					}
					assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))

					var committed = false
					for (k in 1..12) {
						tNs += 10_000_000L
						hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0003f else -0.0003f), 0f, 0f)
						if (hasVel) hmd.setVelocity(Vector3((0.01 + 0.001 * k).toFloat(), 0f, 0f))
						lh?.let { it.position = it.position + Vector3((if (k % 2 == 0) 0.0002f else -0.0002f), 0f, 0f) }
						rh?.let { it.position = it.position + Vector3((if (k % 2 == 0) 0.0002f else -0.0002f), 0f, 0f) }
						if (guard.update(hmd, imus, tNs, lh, rh) == HmdRecenterGuard.Event.RECENTER_SHIFT) {
							committed = true
							break
						}
					}
					assertTrue(committed, "Expected commit for shift=$shiftDeg nCtrl=$nCtrl hasVel=$hasVel")
					assertEquals(1L, guard.recenterCount)
					assertEquals(shiftDeg, guard.totalShiftDeg, 0.5, "Shift mismatch for shift=$shiftDeg nCtrl=$nCtrl hasVel=$hasVel")
				}
			}
		}
	}

	/**
	 * Invariant: 500 Hz server polling 90 Hz HMD with 2-tick (4 ms <= 25 ms) controller pipe stagger
	 * commits exact +45.0 deg playspace recenter after 90 ms settlement.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun test500HzServerWith90HzHmdRecenterAndPipeStagger() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = false)
		val imus = makeBodyImus(trackRotDirection = false)
		val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 0.0)
		val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), 0.0)
		var tNs = 1_000_000_000L

		for (k in 0 until 200) {
			tNs += 2_000_000L
			if (k % 5 == 0) {
				val s = k * 0.002
				hmd.position = Vector3((0.001 * sin(s * 11.0)).toFloat(), (1.65 + 0.0005 * cos(s * 9.0)).toFloat(), 0f)
				hmd.setRotation(yawQ(0.15 * sin(s * 7.0)))
				lh.position = Vector3((-0.25 + 0.001 * cos(s * 8.0)).toFloat(), 1.10f, -0.35f)
				rh.position = Vector3((0.25 + 0.001 * sin(s * 8.0)).toFloat(), 1.10f, -0.35f)
			}
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
		}

		// HMD recenters +45 deg on tick 0; controllers receive the transform 2 ticks (4 ms) later
		val rad = Math.toRadians(45.0)
		val qRy = yawQ(45.0)
		tNs += 2_000_000L
		hmd.position = rotYVec(hmd.position, rad)
		hmd.setRotation((qRy * hmd.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))

		var committed = false
		for (k in 1..60) {
			tNs += 2_000_000L
			if (k == 2) {
				lh.position = rotYVec(lh.position, rad)
				lh.setRotation((qRy * lh.getRotation()).unit())
				rh.position = rotYVec(rh.position, rad)
				rh.setRotation((qRy * rh.getRotation()).unit())
			} else if (k % 5 == 0) {
				hmd.position = hmd.position + Vector3((if (k % 10 == 0) 0.0003f else -0.0003f), 0f, 0f)
				lh.position = lh.position + Vector3((if (k % 10 == 0) 0.0003f else -0.0003f), 0f, 0f)
				rh.position = rh.position + Vector3((if (k % 10 == 0) 0.0003f else -0.0003f), 0f, 0f)
			}
			if (guard.update(hmd, imus, tNs, lh, rh) == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				committed = true
				break
			}
		}
		assertTrue(committed, "500 Hz server + 90 Hz HMD + 4 ms pipe stagger must commit recenter")
		assertEquals(1L, guard.recenterCount)
		assertEquals(45.0, guard.totalShiftDeg, 0.5)
	}

	/**
	 * Invariant: A cut-tick controller dropout (preMask != 0, ctrlMaskNow == 0) must NOT vacuously
	 * pass SE(2); if controllers fail to recover rigidly within CTRL_STAGGER_S (25 ms), pending
	 * recenter aborts to STALL_HOLD with 0 recenters.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testCutTickControllerDropoutFollowedByNonRigidRecoveryAbortsToStallHold() {
		for (recoverNonRigid in listOf(true, false)) {
			val guard = HmdRecenterGuard()
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 0.0)
			val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), 0.0)
			var tNs = 1_000_000_000L

			for (k in 0 until 20) {
				val s = k * 0.01
				hmd.position = Vector3((0.002 * sin(s * 7.0)).toFloat(), 1.65f, 0f)
				hmd.setRotation(yawQ(0.2 * cos(s * 6.0)))
				lh.position = Vector3((-0.25 + 0.001 * sin(s * 5.0)).toFloat(), 1.10f, -0.35f)
				rh.position = Vector3((0.25 + 0.001 * cos(s * 5.0)).toFloat(), 1.10f, -0.35f)
				assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
				tNs += 10_000_000L
			}

			// Cut tick (+30 deg HMD jump) while BOTH controllers drop out (ctrlMaskNow == 0)
			hmd.position = hmd.position + Vector3(0.20f, 0f, 0f)
			hmd.setRotation((yawQ(30.0) * hmd.getRotation()).unit())
			lh.status = TrackerStatus.DISCONNECTED
			rh.status = TrackerStatus.DISCONNECTED
			assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))
			assertTrue(guard.isPendingRecenter)

			var aborted = false
			for (k in 1..15) {
				tNs += 10_000_000L
				if (recoverNonRigid && k == 1) {
					lh.status = TrackerStatus.OK
					rh.status = TrackerStatus.OK
					// Non-rigid return: LH rotates opposite sign, RH jumps +20 cm off rigid SE(2)
					lh.setRotation((yawQ(-15.0) * lh.getRotation()).unit())
					rh.position = rh.position + Vector3(0.20f, 0f, 0f)
				}
				hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
				val ev = guard.update(hmd, imus, tNs, lh, rh)
				if (ev == HmdRecenterGuard.Event.STALL_HOLD) {
					aborted = true
					break
				}
			}
			assertTrue(aborted, "Cut-tick controller dropout (recoverNonRigid=$recoverNonRigid) must abort to STALL_HOLD")
			assertFalse(guard.isPendingRecenter)
			assertEquals(0L, guard.recenterCount)
		}
	}

	/**
	 * Invariant: A second jump cut arriving within CTRL_STAGGER_S while the first cut's controllers
	 * are still unverified (!pendCtrlOk) must abort cleanly to STALL_HOLD (never compose unverified yaw).
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun testSub25MsDoubleCutWhilePendingCtrlUnverifiedAbortsToStallHold() {
		val guard = HmdRecenterGuard()
		val hmd = makeHmd(allowVelocity = false)
		val imus = makeBodyImus(trackRotDirection = false)
		val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 0.0)
		val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), 0.0)
		var tNs = 1_000_000_000L

		for (k in 0 until 20) {
			val s = k * 0.01
			hmd.position = Vector3((0.002 * sin(s * 7.0)).toFloat(), 1.65f, 0f)
			hmd.setRotation(yawQ(0.2 * cos(s * 6.0)))
			lh.position = Vector3((-0.25 + 0.001 * sin(s * 5.0)).toFloat(), 1.10f, -0.35f)
			rh.position = Vector3((0.25 + 0.001 * cos(s * 5.0)).toFloat(), 1.10f, -0.35f)
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
			tNs += 10_000_000L
		}

		// Cut 1 (+25 deg HMD jump), controllers do NOT follow -> !pendCtrlOk
		hmd.position = hmd.position + Vector3(0.18f, 0f, 0f)
		hmd.setRotation((yawQ(25.0) * hmd.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))
		assertTrue(guard.isPendingRecenter)

		// 10 ms later (< 25 ms CTRL_STAGGER_S), Cut 2 (+20 deg HMD jump) arrives while !pendCtrlOk -> abort!
		tNs += 10_000_000L
		hmd.position = hmd.position + Vector3(0.18f, 0f, 0f)
		hmd.setRotation((yawQ(20.0) * hmd.getRotation()).unit())
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))
		assertFalse(guard.isPendingRecenter, "Double-cut while !pendCtrlOk must abort pending recenter")
		assertEquals(0L, guard.recenterCount)

		// Advance 120 ms calm frames to confirm zero delayed commit
		for (k in 1..12) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
			assertEquals(HmdRecenterGuard.Event.NONE, guard.update(hmd, imus, tNs, lh, rh))
		}
		assertEquals(0L, guard.recenterCount)
	}

	/**
	 * Invariant: Both 50 Hz (20 ms) and 1000 Hz (1 ms) server ticks polling a 90 Hz HMD preserve
	 * stability (0 false triggers) and commit exact +45 deg rigid playspace recenters after 90 ms.
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 16 MB RAM.
	 */
	@Test
	fun test50HzAnd1000HzServerTicksWith90HzHmd() {
		for (serverHz in listOf(50, 1000)) {
			val dtNs = 1_000_000_000L / serverHz
			val guard = HmdRecenterGuard()
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val lh = makeController(50, Vector3(-0.25f, 1.10f, -0.35f), 0.0)
			val rh = makeController(51, Vector3(0.25f, 1.10f, -0.35f), 0.0)
			var tNs = 1_000_000_000L
			var lastHmdFrame = -1
			val warmTicks = (0.40 * serverHz).toInt()

			for (k in 0 until warmTicks) {
				tNs += dtNs
				val hmdFrame = ((k * 1.0 / serverHz) * 90.0).toInt()
				if (hmdFrame != lastHmdFrame) {
					lastHmdFrame = hmdFrame
					val s = hmdFrame / 90.0
					hmd.position = Vector3((0.001 * sin(s * 11.0)).toFloat(), (1.65 + 0.0005 * cos(s * 9.0)).toFloat(), 0f)
					hmd.setRotation(yawQ(0.15 * sin(s * 7.0)))
					lh.position = Vector3((-0.25 + 0.001 * cos(s * 8.0)).toFloat(), 1.10f, -0.35f)
					rh.position = Vector3((0.25 + 0.001 * sin(s * 8.0)).toFloat(), 1.10f, -0.35f)
				}
				assertEquals(
					HmdRecenterGuard.Event.NONE,
					guard.update(hmd, imus, tNs, lh, rh),
					"No false trigger at serverHz=$serverHz tick=$k",
				)
			}

			// Rigid +45 deg playspace recenter (with 1-tick stagger at 1000 Hz)
			val rad = Math.toRadians(45.0)
			val qRy = yawQ(45.0)
			tNs += dtNs
			hmd.position = rotYVec(hmd.position, rad)
			hmd.setRotation((qRy * hmd.getRotation()).unit())
			if (serverHz == 50) {
				lh.position = rotYVec(lh.position, rad)
				lh.setRotation((qRy * lh.getRotation()).unit())
				rh.position = rotYVec(rh.position, rad)
				rh.setRotation((qRy * rh.getRotation()).unit())
			}
			assertEquals(HmdRecenterGuard.Event.STALL_HOLD, guard.update(hmd, imus, tNs, lh, rh))
			assertTrue(guard.isPendingRecenter)

			var committed = false
			val settleTicks = (0.14 * serverHz).toInt()
			for (k in 1..settleTicks) {
				tNs += dtNs
				if (serverHz == 1000 && k == 3) {
					lh.position = rotYVec(lh.position, rad)
					lh.setRotation((qRy * lh.getRotation()).unit())
					rh.position = rotYVec(rh.position, rad)
					rh.setRotation((qRy * rh.getRotation()).unit())
				} else {
					val hmdFrame = (((warmTicks + k) * 1.0 / serverHz) * 90.0).toInt()
					if (hmdFrame != lastHmdFrame) {
						lastHmdFrame = hmdFrame
						val d = if (hmdFrame % 2 == 0) 0.0003f else -0.0003f
						hmd.position = hmd.position + Vector3(d, 0f, 0f)
						lh.position = lh.position + Vector3(d, 0f, 0f)
						rh.position = rh.position + Vector3(d, 0f, 0f)
					}
				}
				if (guard.update(hmd, imus, tNs, lh, rh) == HmdRecenterGuard.Event.RECENTER_SHIFT) {
					committed = true
					break
				}
			}
			assertTrue(committed, "Recenter must commit cleanly at serverHz=$serverHz")
			assertEquals(1L, guard.recenterCount)
			assertEquals(45.0, guard.totalShiftDeg, 0.5, "Shift mismatch at serverHz=$serverHz")
		}
	}

	/**
	 * Invariant: IkHeadingManager.preUpdatePose wires both assigned (leftHandTracker/rightHandTracker)
	 * and unassigned (fallbackTrackersOverride) controllers into HmdRecenterGuard, aborting non-rigid
	 * +25 deg HMD snaps to 0 recenters, and clearing fallbackTrackersOverride (with server == null)
	 * clears cached hands so a subsequent HMD-only +25 deg recenter commits cleanly (recenterCount == 1).
	 * Tier: Tier 1 (pure data/logic, parallel-safe). Headroom: 1 core, < 32 MB RAM.
	 */
	@Test
	fun testIkHeadingManagerControllerWiringAssignedAndUnassignedFallbackCacheClear() {
		fun makeNamedCtrl(id: Int, name: String, pos: Vector3, tp: TrackerPosition?): Tracker = Tracker(
			device = null,
			id = id,
			name = name,
			displayName = name,
			trackerPosition = tp,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = false,
			allowVelocity = false,
			isHmd = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = pos
			setRotation(Quaternion.IDENTITY)
		}

		// Part A: Assigned leftHandTracker/rightHandTracker -> non-rigid +25 deg HMD snap aborts to 0 recenters
		run {
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val lh = makeNamedCtrl(50, "steam_ctrl_left", Vector3(-0.25f, 1.10f, -0.35f), TrackerPosition.LEFT_HAND)
			val rh = makeNamedCtrl(51, "steam_ctrl_right", Vector3(0.25f, 1.10f, -0.35f), TrackerPosition.RIGHT_HAND)
			val all = ArrayList<Tracker>().apply {
				add(hmd)
				add(lh)
				add(rh)
				addAll(imus)
			}
			val hpm = HumanPoseManager(all)
			val skel = HumanSkeleton(hpm, all)
			val mgr = skel.ikHeadingManager
			try {
				var tNs = 1_000_000_000L
				for (k in 0 until 20) {
					val s = k * 0.01
					hmd.position = Vector3((0.002 * sin(s * 7.0)).toFloat(), 1.65f, 0f)
					hmd.setRotation(yawQ(0.2 * cos(s * 6.0)))
					lh.position = Vector3((-0.25 + 0.001 * sin(s * 5.0)).toFloat(), 1.10f, -0.35f)
					rh.position = Vector3((0.25 + 0.001 * cos(s * 5.0)).toFloat(), 1.10f, -0.35f)
					mgr.preUpdatePose(tNs)
					tNs += 10_000_000L
				}
				// Non-rigid +25 deg HMD snap while assigned controllers stay stationary
				hmd.position = hmd.position + Vector3(0.18f, 0f, 0f)
				hmd.setRotation((yawQ(25.0) * hmd.getRotation()).unit())
				mgr.preUpdatePose(tNs)
				assertEquals(HmdRecenterGuard.Event.STALL_HOLD, mgr.hmdRecenterGuard.lastEvent)
				assertTrue(mgr.hmdRecenterGuard.isPendingRecenter)

				var aborted = false
				for (k in 1..12) {
					tNs += 10_000_000L
					hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
					mgr.preUpdatePose(tNs)
					if (mgr.hmdRecenterGuard.lastEvent == HmdRecenterGuard.Event.STALL_HOLD) {
						aborted = true
						break
					}
				}
				assertTrue(aborted, "Assigned controllers staying stationary must abort non-rigid HMD snap")
				assertFalse(mgr.hmdRecenterGuard.isPendingRecenter)
				assertEquals(0L, mgr.hmdRecenterGuard.recenterCount)
			} finally {
				mgr.shutdown()
			}
		}

		// Part B: Unassigned fallbackTrackersOverride -> non-rigid snap aborts; clearing override clears cache
		run {
			val hmd = makeHmd(allowVelocity = false)
			val imus = makeBodyImus(trackRotDirection = false)
			val lh = makeNamedCtrl(50, "steam_ctrl_left", Vector3(-0.25f, 1.10f, -0.35f), null)
			val rh = makeNamedCtrl(51, "steam_ctrl_right", Vector3(0.25f, 1.10f, -0.35f), null)
			val all = ArrayList<Tracker>().apply {
				add(hmd)
				addAll(imus)
			}
			val hpm = HumanPoseManager(all)
			val skel = HumanSkeleton(hpm, all)
			val mgr = skel.ikHeadingManager
			try {
				skel.highRateRecorder.fallbackTrackersOverride = listOf(lh, rh)
				var tNs = 2_000_000_000L
				for (k in 0 until 20) {
					val s = k * 0.01
					hmd.position = Vector3((0.002 * sin(s * 7.0)).toFloat(), 1.65f, 0f)
					hmd.setRotation(yawQ(0.2 * cos(s * 6.0)))
					lh.position = Vector3((-0.25 + 0.001 * sin(s * 5.0)).toFloat(), 1.10f, -0.35f)
					rh.position = Vector3((0.25 + 0.001 * cos(s * 5.0)).toFloat(), 1.10f, -0.35f)
					mgr.preUpdatePose(tNs)
					tNs += 10_000_000L
				}
				// Non-rigid +25 deg HMD snap while unassigned fallback controllers stay stationary -> aborts!
				hmd.position = hmd.position + Vector3(0.18f, 0f, 0f)
				hmd.setRotation((yawQ(25.0) * hmd.getRotation()).unit())
				mgr.preUpdatePose(tNs)
				assertEquals(HmdRecenterGuard.Event.STALL_HOLD, mgr.hmdRecenterGuard.lastEvent)
				assertTrue(mgr.hmdRecenterGuard.isPendingRecenter)

				var aborted = false
				for (k in 1..12) {
					tNs += 10_000_000L
					hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
					mgr.preUpdatePose(tNs)
					if (mgr.hmdRecenterGuard.lastEvent == HmdRecenterGuard.Event.STALL_HOLD) {
						aborted = true
						break
					}
				}
				assertTrue(aborted, "Unassigned fallback controllers staying stationary must abort non-rigid HMD snap")
				assertFalse(mgr.hmdRecenterGuard.isPendingRecenter)
				assertEquals(0L, mgr.hmdRecenterGuard.recenterCount)

				// Clear fallbackTrackersOverride (server == null) -> cached hands must clear!
				skel.highRateRecorder.fallbackTrackersOverride = null
				for (k in 1..30) {
					tNs += 10_000_000L
					val s = k * 0.01
					hmd.position = hmd.position + Vector3((0.0005 * sin(s * 9.0)).toFloat(), 0f, 0f)
					mgr.preUpdatePose(tNs)
				}
				assertFalse(mgr.hmdRecenterGuard.isStabilizing)

				// Now a rigid HMD-only +25 deg recenter (with old lh/rh still stationary) must commit cleanly!
				hmd.position = hmd.position + Vector3(0.20f, 0f, 0f)
				hmd.setRotation((yawQ(25.0) * hmd.getRotation()).unit())
				mgr.preUpdatePose(tNs)
				assertEquals(HmdRecenterGuard.Event.STALL_HOLD, mgr.hmdRecenterGuard.lastEvent)
				assertTrue(mgr.hmdRecenterGuard.isPendingRecenter)

				var committed = false
				for (k in 1..12) {
					tNs += 10_000_000L
					hmd.position = hmd.position + Vector3((if (k % 2 == 0) 0.0004f else -0.0004f), 0f, 0f)
					mgr.preUpdatePose(tNs)
					if (mgr.hmdRecenterGuard.lastEvent == HmdRecenterGuard.Event.RECENTER_SHIFT) {
						committed = true
						break
					}
				}
				assertTrue(committed, "Clearing fallbackTrackersOverride must clear cached hands so HMD-only recenter commits")
				assertEquals(1L, mgr.hmdRecenterGuard.recenterCount)
				assertEquals(25.0, mgr.hmdRecenterGuard.totalShiftDeg, 0.5)
			} finally {
				mgr.shutdown()
			}
		}
	}
}

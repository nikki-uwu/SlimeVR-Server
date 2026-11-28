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

				val ev = guard.update(hmd, imus, tNs)
				assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, ev, "Expected RECENTER_SHIFT for $shiftDeg deg")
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

		// Cut 1: +30 deg + 0.25 m
		hmd.position = hmd.position + Vector3(0.25f, 0f, 0f)
		hmd.setRotation((yawQ(30.0) * hmd.getRotation()).unit())
		hmd.setVelocity(Vector3(0.03f, 0f, 0f))
		assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, guard.update(hmd, imus, tNs))

		// 50 ms of live ticks, then Cut 2: +20 deg + 0.25 m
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
		assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, guard.update(hmd, imus, tNs))

		val errDeg = IkMath.quatAngleDeg((yawQ(50.0) * preRot0).unit(), imus[0].getRotation())
		assertTrue(errDeg < 1e-3, "Double-cut cumulative error $errDeg deg >= 1e-3 deg")
		assertEquals(2L, guard.recenterCount)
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
		mgr.autoHeading.setAppliedYawDegForTest(DoubleArray(9) { 4.5 })

		var tNs = 1_000_000_000L
		// Feed 1.5 s of smooth live frames so SVF4 is warmed up and ring5 has entries
		for (i in 0 until 150) {
			val s = i * 0.01
			hmd.position = Vector3((0.05 * sin(s * 2.0)).toFloat(), (1.65 + 0.02 * cos(s * 3.0)).toFloat(), (0.04 * sin(s * 1.5)).toFloat())
			hmd.setRotation(yawQ(10.0 * sin(s)))
			hmd.setVelocity(Vector3((0.10 * cos(s * 2.0)).toFloat(), (-0.06 * sin(s * 3.0)).toFloat(), (0.06 * cos(s * 1.5)).toFloat()))
			hmd.dataTick()
			for (imu in imus) imu.dataTick()
			mgr.preUpdatePose(tNs)
			tNs += 10_000_000L
		}
		assertTrue(mgr.autoHeading.getRing5CountForTest() > 0, "Expected ring5 populated before recenter")

		// Snapshot u_hat and appliedYawDeg right before abrupt +90 deg + 0.50 m playspace recenter
		val uBefore = mgr.trackerPositionEstimator.exportOffsetsMap()
		val appliedBefore = mgr.autoHeading.getAppliedYawDegCopy()[0]
		assertTrue(appliedBefore > 3.0, "Expected non-zero live appliedYawDeg before recenter, got $appliedBefore")

		// Inject abrupt +90 deg + 0.50 m playspace recenter!
		hmd.position = hmd.position + Vector3(0.50f, 0.0f, 0.0f)
		hmd.setRotation((yawQ(90.0) * hmd.getRotation()).unit())
		hmd.setVelocity(Vector3(0.08f, -0.02f, 0.03f))
		hmd.dataTick()
		mgr.preUpdatePose(tNs)

		assertEquals(HmdRecenterGuard.Event.RECENTER_SHIFT, mgr.hmdRecenterGuard.lastEvent)
		assertTrue(mgr.hmdRecenterGuard.isStabilizing)
		assertFalse(mgr.trackerPositionEstimator.svfValid, "SVF4 must reset cleanly on recenter so no 1000 m/s^2 spike enters Gram")
		assertEquals(0, mgr.autoHeading.getRing5CountForTest(), "AutoHeading ring5 must flush step discontinuity")
		// Live appliedYawDeg stays intact across the recenter (zero avatar snap!)
		assertEquals(appliedBefore, mgr.autoHeading.getAppliedYawDegCopy()[0], 1e-6)

		// Run 20 ticks inside stabilization hold -> u_hat remains 100% uncorrupted (0.0000 mm diff)!
		for (i in 1..20) {
			tNs += 10_000_000L
			hmd.position = hmd.position + Vector3(0.001f, 0f, 0f)
			hmd.setVelocity(Vector3(0.08f + i * 0.001f, 0f, 0f))
			hmd.dataTick()
			for (imu in imus) imu.dataTick()
			mgr.preUpdatePose(tNs)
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
}

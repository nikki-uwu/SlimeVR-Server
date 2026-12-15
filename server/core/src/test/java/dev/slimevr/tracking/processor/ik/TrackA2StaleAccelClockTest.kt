package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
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
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Closed-loop split-clock stale acceleration freshness verification for Track A2.
 *
 * Invariants verified:
 *  - A2a (TrackerAccelPolarityMonitor): Fresh rotation with stale zero or stale nonzero cached
 *    acceleration must leave `freshMask` bit 0 while preserving `connMask` bit 1 and tracker
 *    binding/hwGen sync, preventing manufactured vertical/3D motion or false quarantine;
 *    quarantined raw sensors (`Rz180`) with fresh rotation + fresh raw accel still recover cleanly
 *    in Stage 2; and aligned / legacy-reflection replay traffic keeps exact parity.
 *  - A2b (HeadingActuator HMD-stabilizing outage path -> SeatedLyingDriftEstimator): Fresh
 *    rotation with stale zero accel leaves `acc[k] = Double.NaN` (blocking `blk5` stillness
 *    admission via cached zero) while keeping `fresh[k] = true` so independent angular checks
 *    (arm angular motion cutoff) and `HIP` dynamic accel fallback still run; stale nonzero accel
 *    during calm posture leaves `acc[k] = Double.NaN` (no false arm high-motion cutoff or walk
 *    veto), and recovery is immediate when fresh accel resumes.
 *
 * Tier: Tier 1 data/logic (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
 */
class TrackA2StaleAccelClockTest {

	companion object {
		private val ROLES_9T = arrayOf(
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

		private val FIELD_LAST_DATA_TICK = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}
		private val FIELD_MAG_N = TrackerAccelPolarityMonitor::class.java.getDeclaredField("magN").apply {
			isAccessible = true
		}
		private val FIELD_SLOT_SVF_INIT = TrackerAccelPolarityMonitor::class.java.getDeclaredField("slotSvfInit").apply {
			isAccessible = true
		}
		private val FIELD_BOUND_TRACKER = TrackerAccelPolarityMonitor::class.java.getDeclaredField("boundTracker").apply {
			isAccessible = true
		}
		private val FIELD_HIGH_MOTION_S = SeatedLyingDriftEstimator::class.java.getDeclaredField("highMotionSinceBlk5S").apply {
			isAccessible = true
		}
		private val FIELD_HIP_WALK_ACTIVE = SeatedLyingDriftEstimator::class.java.getDeclaredField("hipWalkActiveNow").apply {
			isAccessible = true
		}

		private fun eulerDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

		private fun makeTracker(id: Int, pos: TrackerPosition): Tracker {
			val isHmd = (pos == TrackerPosition.HEAD)
			return Tracker(
				device = null,
				id = id,
				name = "a2_${pos.name}_$id",
				displayName = "A2 ${pos.name}",
				trackerPosition = pos,
				hasPosition = isHmd,
				hasRotation = true,
				hasAcceleration = !isHmd,
				isComputed = isHmd,
				allowReset = true,
				allowMounting = false,
				allowVelocity = isHmd,
				isHmd = isHmd,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				needReset = false
				setRotation(Quaternion.IDENTITY)
				if (isHmd) {
					position = Vector3(0f, 1.65f, 0f)
				}
			}
		}

		private fun makeRig9T(): Triple<HumanSkeleton, Tracker, Array<Tracker>> {
			val head = makeTracker(0, TrackerPosition.HEAD)
			val body = Array(9) { k -> makeTracker(k + 1, ROLES_9T[k]) }
			val hpm = HumanPoseManager(listOf(head) + body.toList())
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)
			skel.ikHeadingManager.shutdown()
			return Triple(skel, head, body)
		}

		private fun sensorAccelFromWorld(qRaw: Quaternion, aWorld: Vector3, rzOp: Int = 0): Vector3 {
			// World = qRaw * aSens -> aSens = qRaw.inv() * aWorld
			val aLocal = qRaw.inv().sandwich(aWorld)
			// Apply inverse of rzOp so that applying rzOp recovers aLocal:
			// op=0: I, op=2: Rz(180) (self-inverse: (-x, -y, z))
			return when (rzOp) {
				2 -> Vector3(-aLocal.x, -aLocal.y, aLocal.z)
				else -> aLocal
			}
		}
	}

	@Test
	fun testA2a_1_freshRotationStaleZeroAccelLeavesFreshMaskZeroAndConnMaskOne() {
		val (skel, head, body) = makeRig9T()
		val bus = FrontEndSignalBus()
		val mon = TrackerAccelPolarityMonitor()
		val chestSlot = IkDefaults.IMU_CHEST
		val hipSlot = IkDefaults.IMU_HIP
		val chest = body[chestSlot]

		// Seed a live rotation+accel stamp once, then let chest accel go stale at zero while rotations stay fresh.
		val dtNs = 20_000_000L // 50 Hz
		var tNs = 5_000_000_000L
		val staleAccNs = tNs - 500_000_000L
		chest.setAcceleration(Vector3.NULL)

		val nSteps = 300 // 6.0 s at 50 Hz
		for (step in 0 until nSteps) {
			val tS = step * 0.02
			val w = 2.0 * PI * 1.15
			val yHmd = 1.65 + 0.08 * sin(w * tS)
			val aWorldY = -0.08 * w * w * sin(w * tS)
			val aWorldX = 0.45 * cos(w * tS)
			val aWorld = Vector3(aWorldX.toFloat(), aWorldY.toFloat(), 0f)
			val qTilt = eulerDeg(pitchDeg = 12.0 * sin(w * tS), yawDeg = 5.0 * cos(w * tS), rollDeg = 8.0 * sin(0.7 * w * tS))

			head.position = Vector3(0f, yHmd.toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			head.stampSyntheticReceiptNs(tNs, tNs)

			for (k in 0 until 9) {
				val tr = body[k]
				tr.setRotation(qTilt)
				if (k == chestSlot) {
					// Fresh rotation receipt, stale zero acceleration receipt.
					tr.stampSyntheticReceiptNs(tNs, staleAccNs)
				} else {
					tr.setAcceleration(sensorAccelFromWorld(qTilt, aWorld))
					tr.stampSyntheticReceiptNs(tNs, tNs)
				}
			}
			bus.updateFromSkeleton(skel, tNs)
			mon.updateFromSkeleton(skel, tNs, bus)
			tNs += dtNs
		}

		val magN = FIELD_MAG_N.get(mon) as IntArray
		val svfInit = FIELD_SLOT_SVF_INIT.get(mon) as BooleanArray

		@Suppress("UNCHECKED_CAST")
		val bound = FIELD_BOUND_TRACKER.get(mon) as Array<Tracker?>

		assertTrue(bound[chestSlot] === chest, "CHEST must remain bound and connected during stale accel")
		assertEquals(0, magN[chestSlot], "Stale zero accel must keep CHEST out of freshMask and Stage 1 magN")
		assertFalse(svfInit[chestSlot], "Stale zero accel must keep CHEST slotSvfInit reset (freshMask bit = 0)")
		assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(chestSlot))
		assertTrue(mon.isSlotTrusted(chestSlot), "Stale zero accel must NOT quarantine CHEST")
		assertEquals(0, mon.getResolvedOp(chestSlot))
		assertTrue(magN[hipSlot] > 10, "Healthy fresh-accel HIP peer must still accumulate Stage 1 samples")
		assertTrue(svfInit[hipSlot], "Healthy fresh-accel HIP peer must stay initialized")
	}

	@Test
	fun testA2a_2_freshRotatingGravityStaleNonzeroAccelNoFalseFaultAndCleanRecovery() {
		val (skel, head, body) = makeRig9T()
		val bus = FrontEndSignalBus()
		val mon = TrackerAccelPolarityMonitor()
		val chestSlot = IkDefaults.IMU_CHEST
		val chest = body[chestSlot]

		val dtNs = 20_000_000L
		var tNs = 10_000_000_000L
		val staleAccNs = tNs - 1_000_000_000L
		// Large constant cached nonzero accel that would fabricate strong vertical motion under rotating gravity!
		chest.setAcceleration(Vector3(3.2f, -2.4f, 2.8f))

		// Phase 1 (12 s): aggressive pitch/roll rotation with stale nonzero accel -> must NOT false-fault!
		for (step in 0 until 600) {
			val tS = step * 0.02
			val w = 2.0 * PI * 1.25
			val yHmd = 1.65 + 0.10 * sin(w * tS)
			val aWorldY = -0.10 * w * w * sin(w * tS)
			val aWorld = Vector3(0.3f * cos(w * tS).toFloat(), aWorldY.toFloat(), 0.25f * sin(w * tS).toFloat())
			val qRot = eulerDeg(pitchDeg = 42.0 * sin(w * tS), yawDeg = 20.0 * cos(0.5 * w * tS), rollDeg = 35.0 * cos(w * tS))

			head.position = Vector3(0f, yHmd.toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			head.stampSyntheticReceiptNs(tNs, tNs)

			for (k in 0 until 9) {
				val tr = body[k]
				tr.setRotation(qRot)
				if (k == chestSlot) {
					tr.stampSyntheticReceiptNs(tNs, staleAccNs)
				} else {
					tr.setAcceleration(sensorAccelFromWorld(qRot, aWorld))
					tr.stampSyntheticReceiptNs(tNs, tNs)
				}
			}
			bus.updateFromSkeleton(skel, tNs)
			mon.updateFromSkeleton(skel, tNs, bus)
			tNs += dtNs
		}

		val magN = FIELD_MAG_N.get(mon) as IntArray
		val svfInit = FIELD_SLOT_SVF_INIT.get(mon) as BooleanArray
		assertEquals(0, magN[chestSlot], "Stale nonzero accel + rotating gravity must NOT feed Stage 1 stats")
		assertFalse(svfInit[chestSlot], "Stale nonzero accel must keep slotSvfInit false")
		assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(chestSlot))
		assertTrue(mon.isSlotTrusted(chestSlot), "Stale nonzero accel must NOT falsely quarantine CHEST")
		assertEquals(0, mon.getResolvedOp(chestSlot))

		// Phase 2 (6 s): fresh aligned accel resumes -> normal Stage 1 monitoring resumes cleanly!
		for (step in 0 until 300) {
			val tS = (600 + step) * 0.02
			val w = 2.0 * PI * 1.25
			val yHmd = 1.65 + 0.10 * sin(w * tS)
			val aWorldY = -0.10 * w * w * sin(w * tS)
			val aWorld = Vector3(0.3f * cos(w * tS).toFloat(), aWorldY.toFloat(), 0.25f * sin(w * tS).toFloat())
			val qRot = eulerDeg(pitchDeg = 30.0 * sin(w * tS), yawDeg = 10.0 * cos(0.5 * w * tS), rollDeg = 20.0 * cos(w * tS))

			head.position = Vector3(0f, yHmd.toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			head.stampSyntheticReceiptNs(tNs, tNs)

			for (k in 0 until 9) {
				val tr = body[k]
				tr.setRotation(qRot)
				tr.setAcceleration(sensorAccelFromWorld(qRot, aWorld))
				tr.stampSyntheticReceiptNs(tNs, tNs)
			}
			bus.updateFromSkeleton(skel, tNs)
			mon.updateFromSkeleton(skel, tNs, bus)
			tNs += dtNs
		}

		assertTrue(magN[chestSlot] > 20, "Normal Stage 1 monitoring must resume once fresh accel returns")
		assertTrue(svfInit[chestSlot], "slotSvfInit must recover once fresh accel returns")
		assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(chestSlot))
		assertTrue(mon.isSlotTrusted(chestSlot))
		assertEquals(0, mon.getResolvedOp(chestSlot))
	}

	@Test
	fun testA2a_3_quarantinedRz180RecoversInStage2RoleRebindAndAlignedBaseline() {
		val (skel, head, body) = makeRig9T()
		val bus = FrontEndSignalBus()
		val mon = TrackerAccelPolarityMonitor()
		val hipSlot = IkDefaults.IMU_HIP
		val hip = body[hipSlot]

		// Sideways tilted mount so horizontal PCB X/Y axes project strongly onto world vertical +Y!
		val qSideways = eulerDeg(pitchDeg = 55.0, yawDeg = 0.0, rollDeg = 55.0)
		val dtNs = 20_000_000L
		var tNs = 20_000_000_000L

		fun stepRig(stepIdx: Int, hipAccelStale: Boolean, staleAccStamp: Long, legacyReflectionMode: Boolean = false) {
			val tS = stepIdx * 0.02
			val w1 = 2.0 * PI * 1.10
			val w2 = 2.0 * PI * 1.65
			val yHmd = 1.65 + 0.14 * sin(w1 * tS)
			val xHmd = 0.12 * cos(w2 * tS)
			val zHmd = 0.10 * sin(0.85 * w1 * tS)
			val aWorld = Vector3(
				(-0.12 * w2 * w2 * cos(w2 * tS)).toFloat(),
				(-0.14 * w1 * w1 * sin(w1 * tS)).toFloat(),
				(-0.10 * (0.85 * w1) * (0.85 * w1) * sin(0.85 * w1 * tS)).toFloat(),
			)
			head.position = Vector3(xHmd.toFloat(), yHmd.toFloat(), zHmd.toFloat())
			head.setRotation(Quaternion.IDENTITY)
			if (legacyReflectionMode) {
				FIELD_LAST_DATA_TICK.setLong(head, tNs)
			} else {
				head.stampSyntheticReceiptNs(tNs, tNs)
			}

			for (k in 0 until 9) {
				val tr = body[k]
				val q = if (k == hipSlot) qSideways else Quaternion.IDENTITY
				tr.setRotation(q)
				if (k == hipSlot && hipAccelStale) {
					tr.stampSyntheticReceiptNs(tNs, staleAccStamp)
				} else {
					val rzOp = if (k == hipSlot && !legacyReflectionMode) 2 else 0
					tr.setAcceleration(sensorAccelFromWorld(q, aWorld, rzOp))
					if (legacyReflectionMode) {
						FIELD_LAST_DATA_TICK.setLong(tr, tNs)
					} else {
						tr.stampSyntheticReceiptNs(tNs, tNs)
					}
				}
			}
			bus.updateFromSkeleton(skel, tNs)
			mon.updateFromSkeleton(skel, tNs, bus)
			tNs += dtNs
		}

		// Phase 1: drive HIP Rz(180) until Stage 1 quarantines it.
		var step = 0
		while (step < 1200 && mon.getStage(hipSlot) == TrackerAccelPolarityMonitor.STAGE_MONITORING) {
			stepRig(step++, hipAccelStale = false, staleAccStamp = tNs)
		}
		assertTrue(
			mon.getStage(hipSlot) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED ||
				mon.getStage(hipSlot) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED,
			"HIP Rz(180) must be detected (stage=${mon.getStage(hipSlot)})",
		)

		// If quarantined, verify a transient 3 s stale-accel dropout does NOT trigger STAGE_UNRESOLVABLE,
		// then resuming fresh raw accel (despite accelPolarityTrusted == false!) confirms Rz(180) in Stage 2.
		if (mon.getStage(hipSlot) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
			assertFalse(hip.accelPolarityTrusted, "Quarantined HIP must have accelPolarityTrusted == false")
			val frozenStamp = tNs - 500_000_000L
			for (i in 0 until 150) {
				stepRig(step++, hipAccelStale = true, staleAccStamp = frozenStamp)
			}
			assertEquals(
				TrackerAccelPolarityMonitor.STAGE_QUARANTINED,
				mon.getStage(hipSlot),
				"Stale accel during Stage 2 must pause without burning budget into STAGE_UNRESOLVABLE",
			)
			while (step < 2400 && mon.getStage(hipSlot) != TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				stepRig(step++, hipAccelStale = false, staleAccStamp = tNs)
			}
		}

		assertEquals(
			TrackerAccelPolarityMonitor.STAGE_CONFIRMED,
			mon.getStage(hipSlot),
			"Quarantined raw Rz(180) sensor with fresh accel must recover cleanly in Stage 2",
		)
		assertEquals(2, mon.getResolvedOp(hipSlot), "Resolved op must be Rz(180) (op = 2)")
		assertTrue(mon.isSlotTrusted(hipSlot), "Confirmed Rz(180) must restore trust")
		assertEquals(2, hip.accelPolarityOp)
		assertTrue(hip.accelPolarityTrusted)

		// Part (ii): hwGen bump (role/hardware reset) while accel is stale must still resync slot cleanly.
		val staleNow = tNs - 1_000_000_000L
		hip.resetAccelPolarity()
		assertEquals(0, hip.accelPolarityOp)
		stepRig(step++, hipAccelStale = true, staleAccStamp = staleNow)
		assertEquals(
			TrackerAccelPolarityMonitor.STAGE_MONITORING,
			mon.getStage(hipSlot),
			"hwGen change during stale accel must still resync monitor slot back to STAGE_MONITORING",
		)
		val svfInitAfterRebind = FIELD_SLOT_SVF_INIT.get(mon) as BooleanArray
		assertFalse(svfInitAfterRebind[hipSlot], "Post-rebind stale accel must keep freshMask bit = 0")

		// Part (iii): Legacy reflection replay traffic (setAcceleration + direct lastDataTickNs) stays aligned.
		val (skel2, head2, body2) = makeRig9T()
		val bus2 = FrontEndSignalBus()
		val mon2 = TrackerAccelPolarityMonitor()
		var t2 = 50_000_000_000L
		for (k in 0 until 200) {
			val tS = k * 0.02
			val w = 2.0 * PI * 1.15
			val yHmd = 1.65 + 0.09 * sin(w * tS)
			val aWorld = Vector3(0.3f * cos(w * tS).toFloat(), (-0.09 * w * w * sin(w * tS)).toFloat(), 0f)
			head2.position = Vector3(0f, yHmd.toFloat(), 0f)
			head2.setRotation(Quaternion.IDENTITY)
			FIELD_LAST_DATA_TICK.setLong(head2, t2)
			for (slot in 0 until 9) {
				body2[slot].setRotation(Quaternion.IDENTITY)
				body2[slot].setAcceleration(aWorld)
				FIELD_LAST_DATA_TICK.setLong(body2[slot], t2)
				assertEquals(t2, body2[slot].accelReceiptTickNs(), "Legacy replay stamp must return rotNs")
			}
			bus2.updateFromSkeleton(skel2, t2)
			mon2.updateFromSkeleton(skel2, t2, bus2)
			t2 += dtNs
		}
		val magN2 = FIELD_MAG_N.get(mon2) as IntArray
		assertTrue(magN2[IkDefaults.IMU_CHEST] > 10, "Legacy aligned replay traffic must advance Stage 1 identically")
		assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon2.getStage(IkDefaults.IMU_CHEST))
	}

	@Test
	fun testA2b_1_hmdOutageStaleZeroAccelBlocksBlk5WhilePreservingAngularChecksAndHipFallback() {
		val (skel, head, body) = makeRig9T()
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		val otpe = OnlineTrackerPositionEstimator()
		val seated = SeatedLyingDriftEstimator(staggerBlocks = false)
		val actuator = HeadingActuator(otpe, null, seated, null)
		actuator.setEnabledState(true)
		seated.enabled = true
		otpe.onMountingOrFullReset(skel)
		actuator.onFullReset()

		val dtNs = 10_000_000L // 100 Hz
		var tNs = 10_000_000_000L

		// Prime bus and actuator for 0.5 s while HMD is live so topology & sensors are bound.
		for (step in 0 until 50) {
			head.position = Vector3(0f, 1.10f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			head.stampSyntheticReceiptNs(tNs, tNs)
			for (k in 0 until 9) {
				body[k].setRotation(Quaternion.IDENTITY)
				body[k].setAcceleration(Vector3(0.02f, 0f, 0f))
				body[k].stampSyntheticReceiptNs(tNs, tNs)
			}
			bus.updateFromSkeleton(skel, tNs)
			posture.updateFromSkeleton(skel, tNs, bus)
			actuator.ingestPreHeadingFromSkeleton(skel, tNs, bus, posture)
			tNs += dtNs
		}

		// Enter HMD stabilization outage: frontEndBus is intentionally NOT updated!
		actuator.onHmdStabilizing(true)
		val staleAccNs = tNs - 500_000_000L
		body[IkDefaults.IMU_HIP].setAcceleration(Vector3.NULL)
		body[IkDefaults.IMU_CHEST].setAcceleration(Vector3.NULL)
		body[IkDefaults.IMU_L_UA].setAcceleration(Vector3.NULL)

		// Run 25 s during HMD outage:
		//  - HIP (0) and CHEST (2): fresh quiet rotation, STALE zero accel -> must NOT admit blk5!
		//  - WAIST (1): fresh quiet rotation, FRESH quiet accel -> MUST admit blk5 via HIP fallback!
		//  - L_UA (7): fresh rotating orientation (25 deg/s), STALE zero accel -> angular cutoff MUST still run!
		for (step in 0 until 2500) {
			val tS = step * 0.01
			val armAngleDeg = 25.0 * sin(2.0 * PI * 0.20 * tS) // peak omega ~ 31.4 deg/s > 10 deg/s cutoff
			for (k in 0 until 9) {
				val tr = body[k]
				when (k) {
					IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST -> {
						tr.setRotation(Quaternion.IDENTITY)
						tr.stampSyntheticReceiptNs(tNs, staleAccNs)
					}

					IkDefaults.IMU_L_UA -> {
						tr.setRotation(eulerDeg(pitchDeg = armAngleDeg, yawDeg = 0.0, rollDeg = 0.0))
						tr.stampSyntheticReceiptNs(tNs, staleAccNs)
					}

					else -> {
						tr.setRotation(Quaternion.IDENTITY)
						tr.setAcceleration(Vector3(0.02f, 0f, 0f))
						tr.stampSyntheticReceiptNs(tNs, tNs)
					}
				}
			}
			// Outage path: do NOT advance frontEndBus; call ingestPreHeadingFromSkeleton directly.
			actuator.ingestPreHeadingFromSkeleton(skel, tNs, bus, posture)
			tNs += dtNs
		}

		val tel = seated.getTelemetry()
		val highMotion = FIELD_HIGH_MOTION_S.get(seated) as DoubleArray

		assertEquals(
			0L,
			tel.blk5AdmittedCount[IkDefaults.IMU_CHEST],
			"CHEST with stale zero accel during HMD outage must NOT admit blk5 stillness",
		)
		assertEquals(
			0L,
			tel.blk5AdmittedCount[IkDefaults.IMU_HIP],
			"HIP with stale zero accel during HMD outage must NOT admit blk5 stillness",
		)
		assertEquals(
			0,
			seated.debugBlkFreshCount(IkDefaults.IMU_CHEST),
			"CHEST with stale zero accel must have 0 fresh accel bins",
		)
		assertTrue(
			tel.blk5AdmittedCount[IkDefaults.IMU_WAIST] >= 2L,
			"WAIST with fresh quiet accel must admit blk5 via HIP fallback when HIP accel is stale (got ${tel.blk5AdmittedCount[IkDefaults.IMU_WAIST]})",
		)
		assertTrue(
			highMotion[IkDefaults.IMU_L_UA] > 5.0,
			"L_UA with fresh rotating orientation and stale zero accel must keep angular motion cutoff running (got ${highMotion[IkDefaults.IMU_L_UA]} s)",
		)
		assertEquals(
			0L,
			tel.blk5AdmittedCount[IkDefaults.IMU_L_UA],
			"Moving L_UA with stale zero accel must NOT admit blk5",
		)
	}

	@Test
	fun testA2b_2_hmdOutageStaleNonzeroAccelNoFalseVetoAndImmediateRecovery() {
		val (skel, head, body) = makeRig9T()
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		val otpe = OnlineTrackerPositionEstimator()
		val seated = SeatedLyingDriftEstimator(staggerBlocks = false)
		val actuator = HeadingActuator(otpe, null, seated, null)
		actuator.setEnabledState(true)
		seated.enabled = true
		otpe.onMountingOrFullReset(skel)
		actuator.onFullReset()

		val dtNs = 10_000_000L
		var tNs = 30_000_000_000L

		// Prime for 0.5 s while live.
		for (step in 0 until 50) {
			head.position = Vector3(0f, 1.10f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			head.stampSyntheticReceiptNs(tNs, tNs)
			for (k in 0 until 9) {
				body[k].setRotation(Quaternion.IDENTITY)
				body[k].setAcceleration(Vector3(0.02f, 0f, 0f))
				body[k].stampSyntheticReceiptNs(tNs, tNs)
			}
			bus.updateFromSkeleton(skel, tNs)
			posture.updateFromSkeleton(skel, tNs, bus)
			actuator.ingestPreHeadingFromSkeleton(skel, tNs, bus, posture)
			tNs += dtNs
		}

		// Enter HMD outage with stale 5.0 m/s^2 accel cached on HIP and L_UA while wearer is completely calm!
		actuator.onHmdStabilizing(true)
		val staleAccNs = tNs - 500_000_000L
		body[IkDefaults.IMU_HIP].setAcceleration(Vector3(5.0f, 0f, 0f))
		body[IkDefaults.IMU_L_UA].setAcceleration(Vector3(5.0f, 0f, 0f))

		for (step in 0 until 2500) { // 25 s calm
			for (k in 0 until 9) {
				val tr = body[k]
				tr.setRotation(Quaternion.IDENTITY)
				if (k == IkDefaults.IMU_HIP || k == IkDefaults.IMU_L_UA) {
					tr.stampSyntheticReceiptNs(tNs, staleAccNs)
				} else {
					tr.setAcceleration(Vector3(0.02f, 0f, 0f))
					tr.stampSyntheticReceiptNs(tNs, tNs)
				}
			}
			actuator.ingestPreHeadingFromSkeleton(skel, tNs, bus, posture)
			tNs += dtNs
		}

		val telMid = seated.getTelemetry()
		val highMotionMid = FIELD_HIGH_MOTION_S.get(seated) as DoubleArray
		val hipWalkMid = FIELD_HIP_WALK_ACTIVE.getBoolean(seated)

		assertEquals(
			0.0,
			highMotionMid[IkDefaults.IMU_L_UA],
			1e-9,
			"Stale 5.0 m/s^2 accel on calm L_UA must NOT falsely advance arm highMotionSinceBlk5S",
		)
		assertFalse(hipWalkMid, "Stale 5.0 m/s^2 accel on calm HIP must NOT falsely trip hipWalkActiveNow")
		assertTrue(
			telMid.blk5AdmittedCount[IkDefaults.IMU_CHEST] >= 2L,
			"CHEST with fresh quiet accel must keep admitting blk5 via WAIST fallback when HIP has stale 5.0 m/s^2",
		)
		assertEquals(0L, telMid.blk5AdmittedCount[IkDefaults.IMU_HIP])
		assertEquals(0L, telMid.blk5AdmittedCount[IkDefaults.IMU_L_UA])

		// Phase 2 (12 s): Fresh quiet accel returns on HIP and L_UA during outage -> immediate recovery!
		for (step in 0 until 1200) {
			for (k in 0 until 9) {
				val tr = body[k]
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3(0.02f, 0f, 0f))
				tr.stampSyntheticReceiptNs(tNs, tNs)
			}
			actuator.ingestPreHeadingFromSkeleton(skel, tNs, bus, posture)
			tNs += dtNs
		}

		val telAfter = seated.getTelemetry()
		assertTrue(
			telAfter.blk5AdmittedCount[IkDefaults.IMU_HIP] >= 1L,
			"HIP must immediately resume blk5 admission once fresh quiet accel returns",
		)
		assertTrue(
			telAfter.blk5AdmittedCount[IkDefaults.IMU_L_UA] >= 1L,
			"L_UA must immediately resume blk5 admission once fresh quiet accel returns",
		)
	}
}

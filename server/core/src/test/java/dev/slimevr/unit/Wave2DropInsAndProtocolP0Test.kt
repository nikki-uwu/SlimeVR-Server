package dev.slimevr.unit

import dev.slimevr.VRServer
import dev.slimevr.config.ConfigManager
import dev.slimevr.config.FiltersConfig
import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.ik.BgSamples
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import java.util.Timer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Wave 2 regression suite (Pillars 1-2):
 *  1. Runtime Rz accelerometer polarity verifier, quarantine, and LiveSwapMonitor gating.
 *  2. Unfiltered Tracker.getPhysicsRotation() under SMOOTHING/PREDICTION/yawResetSmoothing + warning.
 */
class Wave2DropInsAndProtocolP0Test : Wave2ProtocolTestBase() {

	// =========================================================================
	// Pillar 1: Rz Accel Polarity Verifier & Quarantine
	// =========================================================================

	@Test
	fun pillar1_rzPolarityVerifier_chestRz180QuarantineBlocksLiveSwapThenConfirmsAndRestoresCanonicalAccel() {
		val head = makeHmd(0)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = idx + 1, pos = pos).apply {
				// Distinct physical PCB tilt & heading per tracker while keeping meanGxy >= 0.75
				val qMount = eulerYzxDeg(
					pitchDeg = 10.0 - idx * 2.5,
					yawDeg = -90.0 + idx * 43.0,
					rollDeg = -8.0 + idx * 3.0,
				)
				setRotation(qMount)
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val hip = imus[0]
		val chest = imus[1]
		val lThigh = imus[2]
		val rThigh = imus[3]
		val lShin = imus[4]
		val rShin = imus[5]

		val skel = makeSkeleton(listOf(head) + imus)
		val monitor = TrackerAccelPolarityMonitor()
		val swapMon = LiveSwapMonitor()

		// Initial per-tracker base raw rotations (standing upright in world after resetFull)
		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 1_000_000_000L

		var quarantinedTick = -1
		var confirmedTick = -1
		var checkedLiveSwapDuringQuarantine = false

		// 24 seconds @ 50 Hz = 1200 frames:
		//  0.0..1.0 s: quiet warmup
		//  1.0..4.5 s: Bout 1 vertical bounce + 3D lateral/fore-aft sway
		//  4.5..8.0 s: quiet separation (> 3.0 s BOUT_SEP_S)
		//  8.0..12.5 s: Bout 2 vertical bounce + 3D sway -> triggers Stage-1 quarantine on CHEST
		// 12.5..24.0 s: sustained 3D + vertical motion -> Stage-2 3D peer confirmation commits R_z(180)
		for (step in 0 until 1200) {
			val t = step * dtS
			val inBout1 = t in 1.0..4.5
			val inBout2 = t in 8.0..12.5
			val inStage2 = t >= 12.5

			val ampY = if (inBout1 || inBout2 || inStage2) 0.12 else 0.0
			val ampX = if (inBout1 || inBout2 || inStage2) 0.09 else 0.0
			val ampZ = if (inBout1 || inBout2 || inStage2) 0.08 else 0.0
			val wY = 2.0 * PI * 1.25
			val wX = 2.0 * PI * 0.95
			val wZ = 2.0 * PI * 1.10

			val px = ampX * sin(wX * t)
			val py = 1.65 + ampY * sin(wY * t)
			val pz = ampZ * sin(wZ * t)

			// True world linear acceleration of body/HMD: d2p/dt2
			val axW = -ampX * wX * wX * sin(wX * t)
			val ayW = -ampY * wY * wY * sin(wY * t)
			val azW = -ampZ * wZ * wZ * sin(wZ * t)
			val aWorld = Vector3(axW.toFloat(), ayW.toFloat(), azW.toFloat())

			head.position = Vector3(px.toFloat(), py.toFloat(), pz.toFloat())
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)

			for (i in imus.indices) {
				val tr = imus[i]
				// Mild gentle body pitch/roll swing (< 10 deg) so qRaw stays realistic and non-static
				val qBodyDelta = eulerYzxDeg(
					pitchDeg = if (ampY > 0.0) 5.0 * sin(wY * t) else 0.0,
					yawDeg = 0.0,
					rollDeg = if (ampX > 0.0) 4.0 * sin(wX * t) else 0.0,
				)
				// Keep world orientation qWorld = qBodyDelta, so qRaw = qWorldFix.inv() * qBodyDelta * (base fix)
				val qRaw = (baseWorldFixes[i].inv() * qBodyDelta * baseWorldFixes[i] * baseRaw[i]).unit()
				tr.setRotation(qRaw)

				// True sensor-local acceleration corresponding to aWorld:
				// TrackerResetsHandler rotates aSens by qWorldFix * qRaw -> so aSensTrue = (qWorldFix * qRaw).inv() * aWorld
				val qFull = (baseWorldFixes[i] * qRaw).unit()
				val aSensTrue = qFull.inv().sandwich(aWorld)
				// user1 hash_A signature: CHEST has R_z(180) = diag(-1, -1, +1) inverted sensor-local accel
				val aSensWire = if (tr === chest) {
					IkDefaults.applyRz(IkDefaults.RZ_180, aSensTrue)
				} else {
					aSensTrue
				}
				tr.setAcceleration(aSensWire)
				setLastDataTickNs(tr, nowNs)
			}

			skel.ikHeadingManager.frontEndBus.updateFromSkeleton(skel, nowNs)
			monitor.updateFromSkeleton(skel, nowNs, skel.ikHeadingManager.frontEndBus)

			if (quarantinedTick < 0 && monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				quarantinedTick = step
				assertFalse(chest.accelPolarityTrusted, "CHEST must be untrusted during quarantine")
				assertEquals(0, chest.accelPolarityOp, "CHEST op must remain 0 until Stage-2 confirms")
				assertEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))
			}

			// Feed LiveSwapMonitor continuously; while CHEST is quarantined, verify LiveSwapMonitor blocks alerts
			swapMon.ingestFromSkeleton(skel, nowNs)
			if (quarantinedTick >= 0 && confirmedTick < 0 && !chest.accelPolarityTrusted) {
				val alert = swapMon.evaluateIfDue(nowS = nowNs * 1e-9, minEvalIntervalS = 0.0, minMotionFrames = 100)
				assertNull(alert, "LiveSwapMonitor must not emit swap alert while core slot CHEST is quarantined")
				checkedLiveSwapDuringQuarantine = true
			}

			if (confirmedTick < 0 && monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				confirmedTick = step
				break
			}

			nowNs += dtNs
		}

		assertTrue(quarantinedTick >= 0, "CHEST with R_z(180) accel must enter Stage-1 quarantine first")
		assertTrue(checkedLiveSwapDuringQuarantine, "Must observe quarantined state before Stage-2 confirmation")
		assertTrue(confirmedTick > quarantinedTick, "CHEST must advance from Stage-1 quarantine to Stage-2 confirmed")
		assertEquals(IkDefaults.RZ_180, chest.accelPolarityOp, "CHEST must resolve exact R_z(180) op")
		assertEquals(IkDefaults.RZ_180, monitor.getResolvedOp(IkDefaults.IMU_CHEST))
		assertTrue(chest.accelPolarityTrusted, "CHEST trust must be restored after Stage-2 confirmation")
		assertNotEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))

		// Verify canonical Tracker.getAcceleration() is restored while Tracker.getRawAcceleration() remains lossless
		val probeWorldAcc = Vector3(2.4f, -3.1f, 1.7f)
		val qChestRaw = chest.getRawRotation()
		val qChestFull = (chest.resetsHandler.getWorldHeadingFix() * qChestRaw).unit()
		val probeSensTrue = qChestFull.inv().sandwich(probeWorldAcc)
		val probeSensInv = IkDefaults.applyRz(IkDefaults.RZ_180, probeSensTrue)
		chest.setAcceleration(probeSensInv)

		val worldCorrected = chest.resetsHandler.getWorldAdjustedAccel(chest.getAcceleration())
		val worldRaw = chest.resetsHandler.getWorldAdjustedAccel(chest.getRawAcceleration())
		val expectedRawWorld = qChestFull.sandwich(probeSensInv)
		assertTrue((worldCorrected - probeWorldAcc).len() < 1e-3f, "Canonical accel must match true world accel, got $worldCorrected vs $probeWorldAcc")
		assertTrue((worldRaw - expectedRawWorld).len() < 1e-3f, "getRawAcceleration must stay lossless (uncorrected)")
		assertTrue((worldRaw - probeWorldAcc).len() > 2.0f, "Raw accel must still differ from canonical accel")
		assertEquals(probeSensInv, chest.getRawSensorAcceleration(), "getRawSensorAcceleration must return exact wire vector")

		// Verify all healthy trackers had ZERO false positives
		val healthyPairs = listOf(
			IkDefaults.IMU_HIP to hip,
			IkDefaults.IMU_L_THIGH to lThigh,
			IkDefaults.IMU_R_THIGH to rThigh,
			IkDefaults.IMU_L_SHIN to lShin,
			IkDefaults.IMU_R_SHIN to rShin,
		)
		for ((slot, tr) in healthyPairs) {
			assertEquals(0, tr.accelPolarityOp, "Healthy slot $slot must remain identity op=0")
			assertTrue(tr.accelPolarityTrusted, "Healthy slot $slot must remain trusted")
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, monitor.getStage(slot))
		}
	}

	@Test
	fun pillar1_rzPolarityVerifier_hipRz180ConfirmsAndHealthyRigHasZeroFalsePositives() {
		val head = makeHmd(10)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 11 + idx, pos = pos).apply {
				setRotation(eulerYzxDeg(pitchDeg = -8.0 + idx * 3.0, yawDeg = 35.0 * idx, rollDeg = 7.0 - idx * 2.0))
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val hip = imus[0]
		val skel = makeSkeleton(listOf(head) + imus)

		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L

		// Part A: HIP inverted with R_z(180) resolves cleanly via healthy CHEST/THIGH peers
		val monitorHip = TrackerAccelPolarityMonitor()
		var nowNs = 2_000_000_000L
		for (step in 0 until 1200) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..24.0)
			val ampY = if (active) 0.11 else 0.0
			val ampX = if (active) 0.08 else 0.0
			val wY = 2.0 * PI * 1.3
			val wX = 2.0 * PI * 0.9
			head.position = Vector3((ampX * sin(wX * t)).toFloat(), (1.65 + ampY * sin(wY * t)).toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3((-ampX * wX * wX * sin(wX * t)).toFloat(), (-ampY * wY * wY * sin(wY * t)).toFloat(), 0f)
			for (i in imus.indices) {
				val tr = imus[i]
				tr.setRotation(baseRaw[i])
				val aSensTrue = (baseWorldFixes[i] * baseRaw[i]).unit().inv().sandwich(aWorld)
				tr.setAcceleration(if (tr === hip) IkDefaults.applyRz(IkDefaults.RZ_180, aSensTrue) else aSensTrue)
				setLastDataTickNs(tr, nowNs)
			}
			skel.ikHeadingManager.frontEndBus.updateFromSkeleton(skel, nowNs)
			monitorHip.updateFromSkeleton(skel, nowNs, skel.ikHeadingManager.frontEndBus)
			if (monitorHip.getStage(IkDefaults.IMU_HIP) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) break
			nowNs += dtNs
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, monitorHip.getStage(IkDefaults.IMU_HIP))
		assertEquals(IkDefaults.RZ_180, hip.accelPolarityOp)
		assertTrue(hip.accelPolarityTrusted)

		// Part B: Reset polarity and feed completely healthy 6T rig -> strictly 0 false positives
		imus.forEach { it.resetAccelPolarity() }
		val monitorClean = TrackerAccelPolarityMonitor()
		nowNs = 50_000_000_000L
		for (step in 0 until 1000) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..18.0)
			val ampY = if (active) 0.13 else 0.0
			val ampX = if (active) 0.10 else 0.0
			val wY = 2.0 * PI * 1.2
			val wX = 2.0 * PI * 0.85
			head.position = Vector3((ampX * sin(wX * t)).toFloat(), (1.65 + ampY * sin(wY * t)).toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3((-ampX * wX * wX * sin(wX * t)).toFloat(), (-ampY * wY * wY * sin(wY * t)).toFloat(), 0f)
			for (i in imus.indices) {
				val tr = imus[i]
				tr.setRotation(baseRaw[i])
				val aSensTrue = (baseWorldFixes[i] * baseRaw[i]).unit().inv().sandwich(aWorld)
				tr.setAcceleration(aSensTrue)
				setLastDataTickNs(tr, nowNs)
			}
			skel.ikHeadingManager.frontEndBus.updateFromSkeleton(skel, nowNs)
			monitorClean.updateFromSkeleton(skel, nowNs, skel.ikHeadingManager.frontEndBus)
			nowNs += dtNs
		}
		for (slot in intArrayOf(0, 2, 3, 4, 5, 6)) {
			assertEquals(0, monitorClean.getResolvedOp(slot), "Healthy rig slot $slot must keep op=0")
			assertTrue(monitorClean.isSlotTrusted(slot), "Healthy rig slot $slot must remain trusted")
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, monitorClean.getStage(slot))
		}
	}

	@Test
	fun pillar1_rzPolarityVerifier_briefTimeoutRebindDoesNotStrandQuarantinedTracker() {
		val head = makeHmd(15)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 16 + idx, pos = pos).apply {
				val qMount = eulerYzxDeg(
					pitchDeg = 9.0 - idx * 2.0,
					yawDeg = -70.0 + idx * 41.0,
					rollDeg = -6.0 + idx * 2.5,
				)
				setRotation(qMount)
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val chest = imus[1]
		val skel = makeSkeleton(listOf(head) + imus)
		val monitor = TrackerAccelPolarityMonitor()

		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 3_000_000_000L

		fun driveStep(tRel: Double, active: Boolean) {
			val ampY = if (active) 0.12 else 0.0
			val ampX = if (active) 0.09 else 0.0
			val ampZ = if (active) 0.08 else 0.0
			val wY = 2.0 * PI * 1.25
			val wX = 2.0 * PI * 0.95
			val wZ = 2.0 * PI * 1.10
			head.position = Vector3(
				(ampX * sin(wX * tRel)).toFloat(),
				(1.65 + ampY * sin(wY * tRel)).toFloat(),
				(ampZ * sin(wZ * tRel)).toFloat(),
			)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3(
				(-ampX * wX * wX * sin(wX * tRel)).toFloat(),
				(-ampY * wY * wY * sin(wY * tRel)).toFloat(),
				(-ampZ * wZ * wZ * sin(wZ * tRel)).toFloat(),
			)
			for (i in imus.indices) {
				val tr = imus[i]
				val qBodyDelta = eulerYzxDeg(
					pitchDeg = if (ampY > 0.0) 5.0 * sin(wY * tRel) else 0.0,
					yawDeg = 0.0,
					rollDeg = if (ampX > 0.0) 4.0 * sin(wX * tRel) else 0.0,
				)
				val qRaw = (baseWorldFixes[i].inv() * qBodyDelta * baseWorldFixes[i] * baseRaw[i]).unit()
				tr.setRotation(qRaw)
				val qFull = (baseWorldFixes[i] * qRaw).unit()
				val aSensTrue = qFull.inv().sandwich(aWorld)
				val aSensWire = if (tr === chest) {
					IkDefaults.applyRz(IkDefaults.RZ_180, aSensTrue)
				} else {
					aSensTrue
				}
				tr.setAcceleration(aSensWire)
				if (tr.status.sendData) {
					setLastDataTickNs(tr, nowNs)
				}
			}
			skel.ikHeadingManager.frontEndBus.updateFromSkeleton(skel, nowNs)
			monitor.updateFromSkeleton(skel, nowNs, skel.ikHeadingManager.frontEndBus)
			nowNs += dtNs
		}

		// Phase 1: Drive CHEST into Stage-1 quarantine
		var quarantined = false
		for (step in 0 until 800) {
			val t = step * dtS
			driveStep(t, active = (t in 1.0..4.5) || (t in 8.0..16.0))
			if (monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				quarantined = true
				break
			}
		}
		assertTrue(quarantined, "CHEST with R_z(180) accel must enter Stage-1 quarantine before timeout")
		assertFalse(chest.accelPolarityTrusted, "CHEST must be untrusted during quarantine")

		// Phase 2: Inject brief TIMED_OUT dropout (5 ticks = 100 ms) to trigger unbind + rebind
		chest.status = TrackerStatus.TIMED_OUT
		for (dropStep in 0 until 5) {
			driveStep(dropStep * dtS, active = false)
		}
		chest.status = TrackerStatus.OK

		// Phase 3: Resume motion with 2 clean bouts + sustained Stage-2 excitation; CHEST must NOT stay stranded
		var confirmed = false
		for (step in 0 until 1300) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..12.5) || (t >= 12.5)
			driveStep(t, active = active)
			if (monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				confirmed = true
				break
			}
		}
		assertTrue(confirmed, "Quarantined CHEST must recover and reach STAGE_CONFIRMED after brief timeout rebind")
		assertEquals(IkDefaults.RZ_180, chest.accelPolarityOp, "CHEST must confirm exact R_z(180) op after rebind")
		assertTrue(chest.accelPolarityTrusted, "CHEST accelPolarityTrusted must be restored after confirmation")
		assertNotEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))
		for (slot in intArrayOf(0, 3, 4, 5, 6)) {
			assertEquals(0, monitor.getResolvedOp(slot), "Healthy slot $slot must remain identity op=0")
			assertTrue(monitor.isSlotTrusted(slot), "Healthy slot $slot must remain trusted")
		}
	}

	// =========================================================================
	// Pillar 2: Unfiltered getPhysicsRotation() + Filtering Warning
	// =========================================================================

	@Test
	fun pillar2_physicsRotationUnfilteredUnderSmoothingPredictionAndYawResetSmoothing() {
		fun runMode(filterType: TrackerFilters) {
			val tr = makePhysicalImu(
				id = 20,
				pos = TrackerPosition.CHEST,
				allowFiltering = true,
				trackRotDirection = true,
			)
			val qInit = eulerYzxDeg(pitchDeg = 8.0, yawDeg = 30.0, rollDeg = -6.0)
			tr.setRotation(qInit)
			tr.resetsHandler.resetFull(Quaternion.IDENTITY)

			val cfg = FiltersConfig().apply {
				type = filterType.configKey
				amount = 0.2f
			}
			tr.filteringHandler.readFilteringConfig(cfg, tr.getPhysicsRotation())
			tr.stayAligned.hideCorrection = false
			tr.stayAligned.yawCorrection = Angle.ofDeg(14f)

			// Feed steady baseline so filter settles, then apply a sharp ramp + step
			for (i in 0 until 20) {
				tr.setRotation(qInit)
				tr.dataTick()
				tr.tick(0.005f)
			}

			val qStep = (qInit * eulerYzxDeg(pitchDeg = 0.0, yawDeg = 42.0, rollDeg = 12.0)).unit()
			tr.setRotation(qStep)
			tr.dataTick()
			tr.tick(0.005f)

			val expectedExact = tr.resetsHandler.getReferenceAdjustedDriftRotationFrom(qStep)
			val phys = tr.getPhysicsRotation()
			val disp = tr.getRotation()

			assertTrue(
				quatAngleDeg(phys, expectedExact) < 1e-4,
				"getPhysicsRotation must equal exact unfiltered reference-adjusted rot under $filterType",
			)
			assertTrue(
				quatAngleDeg(disp, phys) > 5.0,
				"Display getRotation must visibly differ/lag from getPhysicsRotation under $filterType (got ${quatAngleDeg(disp, phys)} deg)",
			)

			// Now also engage yawResetSmoothing (> 0.01 s remaining)
			tr.yawResetSmoothing.interpolate(
				start = yawQuatDeg(28.0),
				end = Quaternion.IDENTITY,
				interval = 0.35f,
			)
			tr.tick(0.01f)
			assertTrue(tr.yawResetSmoothing.remainingTime > 0.01f)

			val physWithSmooth = tr.getPhysicsRotation()
			val dispWithSmooth = tr.getRotation()
			assertTrue(
				quatAngleDeg(physWithSmooth, expectedExact) < 1e-4,
				"getPhysicsRotation must ignore active yawResetSmoothing",
			)
			assertTrue(
				quatAngleDeg(dispWithSmooth, physWithSmooth) > 10.0,
				"Display rotation must include yawResetSmoothing while physics rotation does not",
			)
		}

		runMode(TrackerFilters.SMOOTHING)
		runMode(TrackerFilters.PREDICTION)
	}

	@Test
	fun pillar2_otpeAndBgRefConsumePhysicsRotation() {
		val head = makeHmd(30)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(
				id = 31 + idx,
				pos = pos,
				allowFiltering = true,
				trackRotDirection = true,
			).apply {
				setRotation(Quaternion.IDENTITY)
				resetsHandler.resetFull(Quaternion.IDENTITY)
				filteringHandler.readFilteringConfig(
					FiltersConfig().apply {
						type = TrackerFilters.SMOOTHING.configKey
						amount = 0.85f
					},
					Quaternion.IDENTITY,
				)
			}
		}
		val skel = makeSkeleton(listOf(head) + imus)
		val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset(skel) }
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		val samples = BgSamples()

		val dtNs = 5_000_000L // 200 Hz
		var nowNs = 10_000_000_000L

		// 1. Warm up OTPE (> 1.5 s RESET_WARMUP_S) and BgRef under smooth whole-body yaw turn
		var maxLagSeenDeg = 0.0
		for (step in 0 until 360) {
			val t = step * 0.005
			val yawDeg = 35.0 * sin(2.0 * PI * 0.75 * t)
			val qBody = yawQuatDeg(yawDeg)
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(qBody)
			setLastDataTickNs(head, nowNs)
			for (tr in imus) {
				tr.setRotation(qBody)
				tr.setAcceleration(Vector3.NULL)
				tr.dataTick()
				tr.tick(0.005f)
				setLastDataTickNs(tr, nowNs)
			}
			val chestTr = imus[1]
			val lagDeg = quatAngleDeg(chestTr.getRotation(), chestTr.getPhysicsRotation())
			if (lagDeg > maxLagSeenDeg) maxLagSeenDeg = lagDeg

			bus.updateFromSkeleton(skel, nowNs)
			posture.updateFromSkeleton(skel, nowNs, bus)
			otpe.updateFromSkeleton(skel, nowNs, bus, posture)
			samples.ingest(skel, bus, nowNs, t, skel.ikHeadingManager.onlineMounting)
			nowNs += dtNs
		}

		assertTrue(maxLagSeenDeg > 2.0, "SMOOTHING must create measurable display-vs-physics lag (got $maxLagSeenDeg deg)")
		assertTrue(
			(bus.svfUsableSlotMask and CORE_6T_MASK) == CORE_6T_MASK,
			"FrontEndSignalBus must remain usable under SMOOTHING using unfiltered physics rotation",
		)

		// Verify BgRef recorded unfiltered physics rotation (not lagged display rotation) in live state and ring
		val chestTr = imus[1]
		val qChestPhysNow = chestTr.getPhysicsRotation()
		val qChestDispNow = chestTr.getRotation()
		val o = IkDefaults.IMU_CHEST * 4
		val q = bus.qAdjLatest
		val qBgLastFreshChest = Quaternion(q[o + 3].toFloat(), q[o].toFloat(), q[o + 1].toFloat(), q[o + 2].toFloat())
		assertTrue(samples.end > 0L)
		val at = (samples.end.toInt() - 1) * 3
		val packed = samples.q[IkDefaults.IMU_CHEST]
		val x = packed[at]
		val y = packed[at + 1]
		val z = packed[at + 2]
		val qBgRingChest = Quaternion(sqrt((1f - x * x - y * y - z * z).coerceAtLeast(0f)), x, y, z)
		val bgLiveErrDeg = quatAngleDeg(qBgLastFreshChest, qChestPhysNow)
		val bgRingVsPhysDeg = quatAngleDeg(qBgRingChest, qChestPhysNow)
		val bgRingVsDispDeg = quatAngleDeg(qBgRingChest, qChestDispNow)
		assertTrue(
			bgLiveErrDeg < 0.05,
			"BgRef live physics state must match unfiltered qChestPhysNow (err=$bgLiveErrDeg deg)",
		)
		assertTrue(
			bgRingVsPhysDeg < 5.0,
			"BgRef recorded ring sample must match unfiltered qChestPhysNow within 12 Hz AA delay (err=$bgRingVsPhysDeg deg)",
		)
		assertTrue(
			bgRingVsDispDeg > 10.0 && bgRingVsPhysDeg < bgRingVsDispDeg,
			"BgRef recorded ring sample must diverge from lagged qChestDispNow (ringVsPhys=$bgRingVsPhysDeg deg, ringVsDisp=$bgRingVsDispDeg deg)",
		)
		// Double-check qChestPhysNow was distinct from qChestDispNow
		assertTrue(quatAngleDeg(qChestPhysNow, qChestDispNow) > 0.5)
	}

	@Test
	fun pillar2_trackerGetPhysicsRotation_concurrentSetRotationStressZeroTornQuats() {
		val tr = makePhysicalImu(
			id = 39,
			pos = TrackerPosition.CHEST,
			allowFiltering = true,
			trackRotDirection = true,
		)
		tr.setRotation(eulerYzxDeg(pitchDeg = 14.0, yawDeg = 37.0, rollDeg = -9.0))
		tr.resetsHandler.resetFull(yawQuatDeg(25.0))

		val pool = Array(16) { i ->
			eulerYzxDeg(
				pitchDeg = -35.0 + (i % 4) * 23.0,
				yawDeg = -150.0 + i * 21.0,
				rollDeg = -25.0 + (i / 4) * 18.0,
			)
		}
		val expectedPool = Array(pool.size) { i ->
			tr.setRotation(pool[i])
			tr.getPhysicsRotation()
		}
		tr.setRotation(pool[0])

		val startLatch = CountDownLatch(1)
		val done = AtomicBoolean(false)
		val totalReads = AtomicInteger(0)
		val failure = AtomicReference<String?>(null)

		val writer = Thread(
			{
				try {
					startLatch.await()
					for (iter in 0 until 150_000) {
						tr.setRotation(pool[iter and 15])
					}
				} catch (t: Throwable) {
					failure.compareAndSet(null, "Writer threw ${t.javaClass.simpleName}: ${t.message}")
				} finally {
					done.set(true)
				}
			},
			"phys-rot-writer",
		)

		val readers = Array(2) { rIdx ->
			Thread(
				{
					try {
						startLatch.await()
						var localReads = 0
						while (!done.get() || localReads < 10_000) {
							val q = tr.getPhysicsRotation()
							val finite = q.w.isFinite() && q.x.isFinite() && q.y.isFinite() && q.z.isFinite()
							if (!finite) {
								failure.compareAndSet(null, "Reader $rIdx observed non-finite quat: $q")
								break
							}
							val norm = sqrt(
								q.w.toDouble() *
									q.w +
									q.x.toDouble() *
									q.x +
									q.y.toDouble() *
									q.y +
									q.z.toDouble() *
									q.z,
							)
							if (abs(norm - 1.0) > 1e-4) {
								failure.compareAndSet(null, "Reader $rIdx observed non-unit quat (norm=$norm): $q")
								break
							}
							var bestErr = Double.POSITIVE_INFINITY
							for (j in expectedPool.indices) {
								val err = quatAngleDeg(q, expectedPool[j])
								if (err < bestErr) bestErr = err
							}
							if (bestErr > 1e-2) {
								failure.compareAndSet(null, "Reader $rIdx observed torn/mismatched quat (minErr=$bestErr deg): $q")
								break
							}
							localReads++
						}
						totalReads.addAndGet(localReads)
					} catch (t: Throwable) {
						failure.compareAndSet(null, "Reader $rIdx threw ${t.javaClass.simpleName}: ${t.message}")
					}
				},
				"phys-rot-reader-$rIdx",
			)
		}

		writer.start()
		readers.forEach { it.start() }
		startLatch.countDown()
		writer.join(5_000L)
		readers.forEach { it.join(5_000L) }

		assertFalse(writer.isAlive, "Writer thread must terminate cleanly")
		readers.forEach { assertFalse(it.isAlive, "Reader thread ${it.name} must terminate cleanly") }
		assertNull(failure.get(), failure.get() ?: "Concurrent getPhysicsRotation stress must have 0 failures")
		assertTrue(totalReads.get() >= 20_000, "Stress test must verify >= 20000 concurrent reads (got ${totalReads.get()})")
	}

	@Test
	fun pillar2_filteringWarningFlagsYawResetSmoothTimeAndFilterTypes(@TempDir tmpDir: Path) {
		val cfgPath = tmpDir.resolve("vrconfig_wave2_test.yml").toString()
		val cm = ConfigManager(cfgPath)
		cm.loadConfig()
		cm.vrConfig.filters.type = TrackerFilters.NONE.configKey
		cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.0f
		cm.vrConfig.vrcOSC.enabled = false
		cm.vrConfig.vmc.enabled = false
		cm.vrConfig.oscRouter.enabled = false

		val server = VRServer(configManager = cm)
		try {
			val mgr = server.humanPoseManager.skeleton.ikHeadingManager
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must be false when filters=none and yawResetSmoothTime=0",
			)

			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.25f
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag yawResetSmoothTime > 0.01f even when filters=none",
			)

			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.01f
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must be false at boundary yawResetSmoothTime == 0.01f with filters=none",
			)

			cm.vrConfig.filters.type = TrackerFilters.SMOOTHING.configKey
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag SMOOTHING filter",
			)

			cm.vrConfig.filters.type = TrackerFilters.PREDICTION.configKey
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag PREDICTION filter",
			)

			cm.vrConfig.filters.type = TrackerFilters.NONE.configKey
			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.0f
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must clear once both filters and yawResetSmoothTime are off",
			)
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	// =========================================================================
	// Pillar 3: Independent Accel-Receipt Freshness & Paired (q, a) Snapshots
	// =========================================================================

	/**
	 * Invariant: Rotation-only packets must expire stale linear acceleration while retaining
	 * fresh orientation across FrontEndSignalBus, IkCaptureBuffer, and SharedRawPoseRing;
	 * paired setRotationAndAcceleration writes must never yield torn (q_i, a_j) reads; and
	 * legacy reflection-based synthetic-clock tests must remain backward-compatible.
	 * Tier: Tier 1 data/logic (parallel-safe, zero shared mutable state).
	 * Headroom budget: 3 short-lived stress threads (< 1 s), < 4 MiB heap.
	 */
	@Test
	fun pillar3_rotationOnlyPacketsExpireStaleAccelWhileRetainingOrientationAcrossBusCaptureAndRing() {
		val head = makeHmd(40)
		val chest = makePhysicalImu(id = 41, pos = TrackerPosition.CHEST).apply {
			setRotation(eulerYzxDeg(pitchDeg = 12.0, yawDeg = -45.0, rollDeg = 8.0))
			resetsHandler.resetFull(yawQuatDeg(25.0))
		}
		val skel = makeSkeleton(listOf(head, chest))
		val chestSlot = IkDefaults.IMU_CHEST
		val chestBit = 1 shl chestSlot

		// Verify algebraic equivalence of paired snapshot writers (identity & Rz180 polarity)
		val qProbe = eulerYzxDeg(pitchDeg = -14.0, yawDeg = 63.0, rollDeg = 9.0)
		val aProbe = Vector3(1.8f, -2.4f, 0.9f)
		val rot4 = FloatArray(4)
		val accWorldD = DoubleArray(3)
		val accRawF = FloatArray(3)
		val accCanonF = FloatArray(3)
		for (op in intArrayOf(IkDefaults.O24_IDENTITY, IkDefaults.RZ_180)) {
			chest.accelPolarityOp = op
			chest.setRotationAndAcceleration(qProbe, aProbe)
			val fPhys = chest.writePhysicsRotationAndWorldAccel(rot4, 0, true, accWorldD, 0)
			assertEquals(3, fPhys)
			val qPhysExpected = chest.getPhysicsRotation()
			val qPhysRead = Quaternion(rot4[3], rot4[0], rot4[1], rot4[2])
			assertTrue(quatAngleDeg(qPhysRead, qPhysExpected) < 1e-4, "Paired phys rot mismatch for op=$op")
			val aWorldExpected = chest.resetsHandler.getWorldAdjustedAccel(chest.getAcceleration())
			assertEquals(aWorldExpected.x.toDouble(), accWorldD[0], 1e-4)
			assertEquals(aWorldExpected.y.toDouble(), accWorldD[1], 1e-4)
			assertEquals(aWorldExpected.z.toDouble(), accWorldD[2], 1e-4)

			val fRaw = chest.writeRawRotationAndRawWorldAccel(rot4, 0, true, accRawF, 0)
			assertEquals(3, fRaw)
			assertTrue(quatAngleDeg(Quaternion(rot4[3], rot4[0], rot4[1], rot4[2]), qProbe) < 1e-4)
			val aRawExpected = chest.getRawAcceleration()
			assertEquals(aRawExpected.x, accRawF[0], 1e-4f)
			assertEquals(aRawExpected.y, accRawF[1], 1e-4f)
			assertEquals(aRawExpected.z, accRawF[2], 1e-4f)

			val fCanon = chest.writeRawRotationAndCanonicalAccel(rot4, 0, true, accCanonF, 0)
			assertEquals(3, fCanon)
			assertTrue(quatAngleDeg(Quaternion(rot4[3], rot4[0], rot4[1], rot4[2]), qProbe) < 1e-4)
			val aCanonExpected = chest.getAcceleration()
			assertEquals(aCanonExpected.x, accCanonF[0], 1e-4f)
			assertEquals(aCanonExpected.y, accCanonF[1], 1e-4f)
			assertEquals(aCanonExpected.z, accCanonF[2], 1e-4f)
		}
		chest.resetAccelPolarity()

		// Verify real wall-clock receipt isolation: dataTick(hasAccel=true) vs dataTick() vs accelTick()
		val qA = eulerYzxDeg(pitchDeg = 6.0, yawDeg = 15.0, rollDeg = -4.0)
		val qB = eulerYzxDeg(pitchDeg = -9.0, yawDeg = 50.0, rollDeg = 7.0)
		chest.setRotationAndAcceleration(qA, Vector3(0.6f, -0.4f, 0.5f))
		chest.dataTick(hasAccel = true)
		val rotTick1 = chest.lastDataTickNs
		val accTick1 = chest.lastAccelTickNs
		assertTrue(rotTick1 > 0L && rotTick1 == accTick1)
		assertEquals(accTick1, chest.accelReceiptTickNs())

		while (System.nanoTime() == rotTick1) Thread.yield()
		chest.setRotation(qB)
		chest.dataTick()
		val rotTick2 = chest.lastDataTickNs
		assertTrue(rotTick2 > rotTick1, "Rotation-only dataTick() must advance lastDataTickNs")
		assertEquals(accTick1, chest.lastAccelTickNs, "Rotation-only dataTick() must not advance lastAccelTickNs")
		assertEquals(accTick1, chest.accelReceiptTickNs(), "Rotation-only dataTick() must not advance accelReceiptTickNs")

		val nomBeforeAccelTick = chest.nominalDataIntervalMs
		while (System.nanoTime() == rotTick2) Thread.yield()
		chest.setAcceleration(Vector3(-0.3f, 0.9f, -0.2f))
		chest.accelTick()
		assertEquals(rotTick2, chest.lastDataTickNs, "accelTick() must not advance lastDataTickNs")
		assertEquals(nomBeforeAccelTick, chest.nominalDataIntervalMs, 0f, "accelTick() must not alter nominalDataIntervalMs")
		assertTrue(chest.lastAccelTickNs > accTick1, "accelTick() must advance lastAccelTickNs")
		assertEquals(chest.lastAccelTickNs, chest.accelReceiptTickNs())

		// (a) FrontEndSignalBus retains orientation while expiring stale accel, then recovers on fresh accel
		val bus = FrontEndSignalBus()
		val dtNs = 10_000_000L
		var tNs = 5_000_000_000L
		for (step in 0 until 35) {
			head.stampSyntheticReceiptNs(tNs, tNs)
			chest.setRotationAndAcceleration(qA, Vector3(0.4f, 0.1f, -0.3f))
			chest.stampSyntheticReceiptNs(tNs, tNs)
			bus.updateFromSkeleton(skel, tNs)
			tNs += dtNs
		}
		assertNotEquals(0, bus.orientationFreshMask and chestBit)
		assertTrue(bus.slotFresh[chestSlot], "CHEST must be fresh when both rot and accel advance")
		assertTrue(bus.slotUsable[chestSlot], "CHEST SVF4 must be usable after warmup")
		assertTrue(bus.slotAgeMs[chestSlot] <= 50.0)

		val frozenAccNs = tNs - dtNs
		for (step in 0 until 15) {
			head.stampSyntheticReceiptNs(tNs, tNs)
			chest.setRotation(qB)
			chest.stampSyntheticReceiptNs(tNs, frozenAccNs)
			bus.updateFromSkeleton(skel, tNs)
			tNs += dtNs
		}
		assertNotEquals(0, bus.orientationFreshMask and chestBit, "FrontEndSignalBus must retain fresh orientation when accel expires")
		val qOff = chestSlot * 4
		val qBus = Quaternion(
			bus.qAdjLatest[qOff + 3].toFloat(),
			bus.qAdjLatest[qOff].toFloat(),
			bus.qAdjLatest[qOff + 1].toFloat(),
			bus.qAdjLatest[qOff + 2].toFloat(),
		)
		assertTrue(quatAngleDeg(qBus, chest.getPhysicsRotation()) < 1e-3)
		assertFalse(bus.slotFresh[chestSlot], "FrontEndSignalBus must expire slotFresh when accel is stale")
		assertFalse(bus.slotUsable[chestSlot], "FrontEndSignalBus must expire slotUsable when accel is stale")
		assertTrue(bus.slotAgeMs[chestSlot] >= 1e8, "Stale accel must keep slotAgeMs expired")

		// Recover via fresh accel ticks
		for (step in 0 until 32) {
			head.stampSyntheticReceiptNs(tNs, tNs)
			chest.setAcceleration(Vector3(0.2f, -0.5f, 0.7f))
			chest.stampSyntheticReceiptNs(tNs, tNs)
			bus.updateFromSkeleton(skel, tNs)
			tNs += dtNs
		}
		assertTrue(bus.slotFresh[chestSlot], "FrontEndSignalBus must recover slotFresh once accel resumes")
		assertTrue(bus.slotUsable[chestSlot], "FrontEndSignalBus must recover slotUsable after warmup")

		// (b) IkCaptureBuffer retains orientation bit while writing NaN accel when accel is stale
		val cap = IkCaptureBuffer(slots = 9)
		val sources = arrayOfNulls<Tracker>(9)
		sources[chestSlot] = chest
		val tCap0 = 20_000_000_000L
		head.stampSyntheticReceiptNs(tCap0, tCap0)
		chest.setRotationAndAcceleration(qA, Vector3(0.5f, -0.3f, 0.8f))
		chest.stampSyntheticReceiptNs(tCap0, tCap0)
		assertTrue(cap.read(skel, sources, tCap0))
		val cIdx0 = cap.count - 1
		assertNotEquals(0, cap.valid[cIdx0] and chestBit)
		val cAccOff0 = (cIdx0 * 9 + chestSlot) * 3
		for (j in 0..2) assertTrue(cap.a[cAccOff0 + j].isFinite(), "Fresh capture accel[$j] must be finite")

		val tCap1 = tCap0 + 150_000_000L
		head.stampSyntheticReceiptNs(tCap1, tCap1)
		chest.setRotation(qB)
		chest.stampSyntheticReceiptNs(tCap1, tCap0)
		assertTrue(cap.read(skel, sources, tCap1))
		val cIdx1 = cap.count - 1
		assertNotEquals(0, cap.valid[cIdx1] and chestBit, "IkCaptureBuffer must retain orientation valid bit when accel is stale")
		val cQOff1 = (cIdx1 * 9 + chestSlot) * 4
		val qCap1 = Quaternion(cap.q[cQOff1 + 3], cap.q[cQOff1], cap.q[cQOff1 + 1], cap.q[cQOff1 + 2])
		assertTrue(quatAngleDeg(qCap1, qB) < 1e-4)
		val cAccOff1 = (cIdx1 * 9 + chestSlot) * 3
		for (j in 0..2) assertTrue(cap.a[cAccOff1 + j].isNaN(), "IkCaptureBuffer must write NaN accel[$j] when accel is stale")

		val tCap2 = tCap1 + 20_000_000L
		chest.setAcceleration(Vector3(1.1f, 0.2f, -0.4f))
		chest.stampSyntheticReceiptNs(tCap1, tCap2)
		assertTrue(cap.read(skel, sources, tCap2), "Fresh accel advance alone must satisfy IkCaptureBuffer advanced check")
		val cIdx2 = cap.count - 1
		assertNotEquals(0, cap.valid[cIdx2] and chestBit)
		val cAccOff2 = (cIdx2 * 9 + chestSlot) * 3
		for (j in 0..2) assertTrue(cap.a[cAccOff2 + j].isFinite(), "Recovered capture accel[$j] must be finite")

		// (c) SharedRawPoseRing retains conn/fresh/qPhys7 while writing NaN accel when accel is stale
		val ring = SharedRawPoseRing()
		val tRing0 = 30_000_000_000L
		head.stampSyntheticReceiptNs(tRing0, tRing0)
		chest.setRotationAndAcceleration(qA, Vector3(0.4f, 0.6f, -0.2f))
		chest.stampSyntheticReceiptNs(tRing0, tRing0)
		assertTrue(ring.ingestFromSkeleton(skel, tRing0))
		val rIdx0 = ring.ringIdx(ring.totalWritten - 1L)
		assertNotEquals(0, ring.connMask[rIdx0] and chestBit)
		assertNotEquals(0, ring.freshMask[rIdx0] and chestBit)
		for (j in 0..2) assertTrue(ring.aRaw[rIdx0 * 27 + chestSlot * 3 + j].isFinite())

		val tRing1 = tRing0 + 150_000_000L
		head.stampSyntheticReceiptNs(tRing1, tRing1)
		chest.setRotation(qB)
		chest.stampSyntheticReceiptNs(tRing1, tRing0)
		assertTrue(ring.ingestFromSkeleton(skel, tRing1))
		val rIdx1 = ring.ringIdx(ring.totalWritten - 1L)
		assertNotEquals(0, ring.connMask[rIdx1] and chestBit, "SharedRawPoseRing must retain connMask when accel is stale")
		assertNotEquals(0, ring.freshMask[rIdx1] and chestBit, "SharedRawPoseRing must retain freshMask when accel is stale")
		val qpOff = rIdx1 * 28 + chestSlot * 4
		val qpNormSq = ring.qPhys7[qpOff] *
			ring.qPhys7[qpOff] +
			ring.qPhys7[qpOff + 1] *
			ring.qPhys7[qpOff + 1] +
			ring.qPhys7[qpOff + 2] *
			ring.qPhys7[qpOff + 2] +
			ring.qPhys7[qpOff + 3] *
			ring.qPhys7[qpOff + 3]
		assertTrue(qpNormSq > 0.5f, "SharedRawPoseRing must preserve qPhys7 when accel is stale")
		for (j in 0..2) {
			assertTrue(
				ring.aRaw[rIdx1 * 27 + chestSlot * 3 + j].isNaN(),
				"SharedRawPoseRing must write NaN aRaw[$j] when accel is stale",
			)
		}

		// (d) Paired setRotationAndAcceleration concurrent stress: zero torn (q_i, a_j) pairs
		val stressTr = makePhysicalImu(id = 48, pos = TrackerPosition.CHEST).apply {
			setRotation(eulerYzxDeg(pitchDeg = 10.0, yawDeg = 35.0, rollDeg = -7.0))
			resetsHandler.resetFull(yawQuatDeg(22.0))
		}
		val qPool = Array(16) { i ->
			eulerYzxDeg(
				pitchDeg = -35.0 + (i % 4) * 23.0,
				yawDeg = -150.0 + i * 21.0,
				rollDeg = -25.0 + (i / 4) * 18.0,
			)
		}
		val aPool = Array(16) { i ->
			Vector3(
				1.0f + i * 0.35f,
				-0.8f + (i % 4) * 0.55f,
				0.4f - (i / 4) * 0.65f,
			)
		}
		val expPhysQ = Array(16) { Quaternion.IDENTITY }
		val expWorldA = DoubleArray(16 * 3)
		val expRawQ = Array(16) { Quaternion.IDENTITY }
		val expRawWorldA = FloatArray(16 * 3)
		val tmpRot = FloatArray(4)
		val tmpAccD = DoubleArray(3)
		val tmpAccF = FloatArray(3)
		for (i in 0 until 16) {
			stressTr.setRotationAndAcceleration(qPool[i], aPool[i])
			assertEquals(3, stressTr.writePhysicsRotationAndWorldAccel(tmpRot, 0, true, tmpAccD, 0))
			expPhysQ[i] = Quaternion(tmpRot[3], tmpRot[0], tmpRot[1], tmpRot[2])
			expWorldA[i * 3] = tmpAccD[0]
			expWorldA[i * 3 + 1] = tmpAccD[1]
			expWorldA[i * 3 + 2] = tmpAccD[2]

			assertEquals(3, stressTr.writeRawRotationAndRawWorldAccel(tmpRot, 0, true, tmpAccF, 0))
			expRawQ[i] = Quaternion(tmpRot[3], tmpRot[0], tmpRot[1], tmpRot[2])
			expRawWorldA[i * 3] = tmpAccF[0]
			expRawWorldA[i * 3 + 1] = tmpAccF[1]
			expRawWorldA[i * 3 + 2] = tmpAccF[2]
		}
		stressTr.setRotationAndAcceleration(qPool[0], aPool[0])

		val startLatch = CountDownLatch(1)
		val done = AtomicBoolean(false)
		val totalReads = AtomicInteger(0)
		val failure = AtomicReference<String?>(null)

		val writer = Thread(
			{
				try {
					startLatch.await()
					for (iter in 0 until 120_000) {
						val idx = iter and 15
						stressTr.setRotationAndAcceleration(qPool[idx], aPool[idx])
					}
				} catch (t: Throwable) {
					failure.compareAndSet(null, "Paired writer threw ${t.javaClass.simpleName}: ${t.message}")
				} finally {
					done.set(true)
				}
			},
			"paired-pose-writer",
		)

		val physReader = Thread(
			{
				try {
					startLatch.await()
					val rBuf = FloatArray(4)
					val aBuf = DoubleArray(3)
					var reads = 0
					while (!done.get() || reads < 10_000) {
						val f = stressTr.writePhysicsRotationAndWorldAccel(rBuf, 0, true, aBuf, 0)
						if (f != 3) {
							failure.compareAndSet(null, "Phys reader got flags=$f")
							break
						}
						val qRead = Quaternion(rBuf[3], rBuf[0], rBuf[1], rBuf[2])
						var bestIdx = -1
						var bestErr = Double.POSITIVE_INFINITY
						for (j in 0 until 16) {
							val err = quatAngleDeg(qRead, expPhysQ[j])
							if (err < bestErr) {
								bestErr = err
								bestIdx = j
							}
						}
						if (bestErr > 1e-2) {
							failure.compareAndSet(null, "Phys reader observed torn quat (minErr=$bestErr deg)")
							break
						}
						val dx = abs(aBuf[0] - expWorldA[bestIdx * 3])
						val dy = abs(aBuf[1] - expWorldA[bestIdx * 3 + 1])
						val dz = abs(aBuf[2] - expWorldA[bestIdx * 3 + 2])
						if (dx > 1e-3 || dy > 1e-3 || dz > 1e-3) {
							failure.compareAndSet(null, "Phys reader observed torn (q_$bestIdx, a) pair: d=($dx,$dy,$dz)")
							break
						}
						reads++
					}
					totalReads.addAndGet(reads)
				} catch (t: Throwable) {
					failure.compareAndSet(null, "Phys reader threw ${t.javaClass.simpleName}: ${t.message}")
				}
			},
			"paired-phys-reader",
		)

		val rawReader = Thread(
			{
				try {
					startLatch.await()
					val rBuf = FloatArray(4)
					val aBuf = FloatArray(3)
					var reads = 0
					while (!done.get() || reads < 10_000) {
						val f = stressTr.writeRawRotationAndRawWorldAccel(rBuf, 0, true, aBuf, 0)
						if (f != 3) {
							failure.compareAndSet(null, "Raw reader got flags=$f")
							break
						}
						val qRead = Quaternion(rBuf[3], rBuf[0], rBuf[1], rBuf[2])
						var bestIdx = -1
						var bestErr = Double.POSITIVE_INFINITY
						for (j in 0 until 16) {
							val err = quatAngleDeg(qRead, expRawQ[j])
							if (err < bestErr) {
								bestErr = err
								bestIdx = j
							}
						}
						if (bestErr > 1e-2) {
							failure.compareAndSet(null, "Raw reader observed torn quat (minErr=$bestErr deg)")
							break
						}
						val dx = abs(aBuf[0] - expRawWorldA[bestIdx * 3])
						val dy = abs(aBuf[1] - expRawWorldA[bestIdx * 3 + 1])
						val dz = abs(aBuf[2] - expRawWorldA[bestIdx * 3 + 2])
						if (dx > 1e-3f || dy > 1e-3f || dz > 1e-3f) {
							failure.compareAndSet(null, "Raw reader observed torn (q_$bestIdx, a) pair: d=($dx,$dy,$dz)")
							break
						}
						reads++
					}
					totalReads.addAndGet(reads)
				} catch (t: Throwable) {
					failure.compareAndSet(null, "Raw reader threw ${t.javaClass.simpleName}: ${t.message}")
				}
			},
			"paired-raw-reader",
		)

		writer.start()
		physReader.start()
		rawReader.start()
		startLatch.countDown()
		writer.join(5_000L)
		physReader.join(5_000L)
		rawReader.join(5_000L)
		assertFalse(writer.isAlive, "Paired writer thread must terminate cleanly")
		assertFalse(physReader.isAlive, "Paired phys reader thread must terminate cleanly")
		assertFalse(rawReader.isAlive, "Paired raw reader thread must terminate cleanly")
		assertNull(failure.get(), failure.get() ?: "Concurrent paired pose stress must have 0 failures")
		assertTrue(totalReads.get() >= 20_000, "Stress test must verify >= 20000 concurrent paired reads")

		// (e) Legacy reflection synthetic-clock backward compatibility
		val legacyWithDataTick = makePhysicalImu(id = 49, pos = TrackerPosition.HIP)
		val synthNs1 = 1_234_567_890L
		legacyWithDataTick.setAcceleration(Vector3(0.1f, 0.2f, 0.3f))
		legacyWithDataTick.dataTick()
		setLastDataTickNs(legacyWithDataTick, synthNs1)
		assertEquals(
			synthNs1,
			legacyWithDataTick.accelReceiptTickNs(),
			"Legacy reflection overwrite of lastDataTickNs after dataTick() must remain backward-compatible",
		)

		val legacyNoDataTick = makePhysicalImu(id = 50, pos = TrackerPosition.WAIST)
		val synthNs2 = 2_345_678_901L
		setLastDataTickNs(legacyNoDataTick, synthNs2)
		assertEquals(
			synthNs2,
			legacyNoDataTick.accelReceiptTickNs(),
			"Legacy reflection overwrite of lastDataTickNs without dataTick() must remain backward-compatible",
		)
	}
}

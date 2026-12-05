package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.config.FiltersConfig
import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.OpticalArmCoordinator
import dev.slimevr.tracking.processor.ik.OpticalArmFrame
import dev.slimevr.tracking.processor.ik.OpticalArmTargets
import dev.slimevr.tracking.processor.ik.OpticalArmTrack
import dev.slimevr.tracking.processor.ik.OpticalArmTransport
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory

class OpticalArmTransportTest {
	@Test
	fun packedTrackerPoseMatchesRecorderUnderRotationChanges() {
		val packed = FloatArray(9)
		for (filter in listOf(null, TrackerFilters.NONE, TrackerFilters.SMOOTHING, TrackerFilters.PREDICTION)) {
			for (role in listOf(TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.HEAD)) {
				val tr = Tracker(
					device = null, id = 1, name = "packed-test", displayName = "Packed test", trackerPosition = role,
					hasPosition = true, hasRotation = true, hasAcceleration = true, isHmd = role == TrackerPosition.HEAD,
					isComputed = false, allowReset = true, allowMounting = true, trackRotDirection = filter != null,
				)
				val correction = Quaternion(0.9f, -0.1f, 0.3f, 0.2f).unit()
				if (filter != null) {
					val config = FiltersConfig().apply {
						type = filter.configKey
						amount = 0.5f
					}
					tr.filteringHandler.readFilteringConfig(config, correction)
				}
				tr.resetsHandler.mountingOrientation = correction
				tr.resetsHandler.applyPlayspaceYawShift(0.34f)
				tr.stayAligned.yawCorrection = Angle.ofDeg(13f)
				tr.yawResetSmoothing.interpolate(start = correction, end = Quaternion.IDENTITY, interval = 0.25f)
				val reset = tr.resetsHandler
				fun set(name: String, value: Any) {
					reset.javaClass.getDeclaredField(name).also { it.isAccessible = true }.set(reset, value)
				}
				// Exercise the exact inverse (including norm) and multiplication order.
				for ((name, q) in listOf(
					"mountRotFix" to Quaternion(0.94f, 0.21f, -0.07f, 0.19f),
					"attachmentFix" to Quaternion(0.81f, -0.16f, 0.24f, 0.30f).unit(),
					"gyroFix" to Quaternion.rotationAroundYAxis(-0.74f),
					"constraintFix" to Quaternion.rotationAroundXAxis(-0.18f),
				)) {
					set("$name-w", q.w)
					set("$name-x", q.x)
					set("$name-y", q.y)
					set("$name-z", q.z)
				}
				set("averagedDriftQuat-w", correction.w)
				set("averagedDriftQuat-x", correction.x)
				set("averagedDriftQuat-y", correction.y)
				set("averagedDriftQuat-z", correction.z)
				// A large interval keeps the float ratio at two across consecutive clock reads.
				val driftWindowMs = 1L shl 40
				set("driftSince", System.currentTimeMillis() - 2 * driftWindowMs)
				set("totalDriftTime", driftWindowMs)
				set("driftCompensationEnabled", true)
				set("driftPrediction", false)
				set("driftAmount", 0.71f)
				for (i in 0 until 96) {
					if (i == 48) set("driftPrediction", true)
					val q = Quaternion(0.74f, i * 0.017f, -0.47f, 0.28f).unit()
					tr.setRotation(q)
					tr.position = Vector3(i * 0.01f, 1.3f, -0.45f)
					tr.stayAligned.hideCorrection = i % 2 == 0
					if (filter != null) {
						tr.filteringHandler.dataTick(q)
						tr.filteringHandler.update()
					}
					tr.yawResetSmoothing.tick(0.004f)
					val expected = tr.getRotation()
					tr.writeRotationXyzw(packed, 2)
					assertEquals(expected.x, packed[2], 1e-6f)
					assertEquals(expected.y, packed[3], 1e-6f)
					assertEquals(expected.z, packed[4], 1e-6f)
					assertEquals(expected.w, packed[5], 1e-6f)
					tr.writePositionXyz(packed, 0)
					assertEquals(tr.position.x, packed[0], 0f)
					assertEquals(tr.position.y, packed[1], 0f)
					assertEquals(tr.position.z, packed[2], 0f)
				}
				val mx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
				if (mx != null && mx.isThreadAllocatedMemorySupported) {
					mx.isThreadAllocatedMemoryEnabled = true
					val tid = Thread.currentThread().id
					tr.stayAligned.hideCorrection = false
					tr.yawResetSmoothing.interpolate(start = correction, end = Quaternion.IDENTITY, interval = 0.25f)
					fun readMany(): Double {
						var sum = 0.0
						repeat(10_000) {
							tr.writeRotationXyzw(packed, 0)
							sum += packed[it and 3]
						}
						return sum
					}
					readMany()
					val probe = mx.getThreadAllocatedBytes(tid)
					val overhead = mx.getThreadAllocatedBytes(tid) - probe
					// Class resolution can land in different batches across JVMs. Require
					// three consecutive zero-byte batches once the selected path is warm.
					val measured = LongArray(10)
					var batches = 0
					var steady = 0
					while (batches < measured.size && steady < 3) {
						val input = Quaternion(0.9f, (batches + 1) * 0.07f, -0.1f, 0.2f).unit()
						tr.setRotation(input)
						if (filter != null) {
							tr.filteringHandler.dataTick(input)
							tr.filteringHandler.update()
						}
						val before = mx.getThreadAllocatedBytes(tid)
						val sum = readMany()
						val bytes = mx.getThreadAllocatedBytes(tid) - before - overhead
						measured[batches++] = bytes
						assertTrue(sum.isFinite())
						steady = if (bytes == 0L) steady + 1 else 0
					}
					assertEquals(3, steady, "Packed $role rotation with filter=$filter: ${measured.copyOf(batches).contentToString()}")
				}
			}
		}
	}

	@Test
	fun liveCaptureQueuesTrackerSamplesWithoutAllocatingOnThePoseThread() {
		val mx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(mx != null && mx.isThreadAllocatedMemorySupported)
		mx!!.isThreadAllocatedMemoryEnabled = true
		val roles = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.LEFT_HAND,
			TrackerPosition.RIGHT_HAND,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
		)
		val trackers = roles.mapIndexed { i, role ->
			Tracker(
				device = null, id = i, name = if (role == TrackerPosition.RIGHT_HAND) "r\u0131GhT CoNtRoLLeR" else "optical-$role",
				displayName = "Optical input",
				trackerPosition = if (role == TrackerPosition.RIGHT_HAND) null else role,
				hasPosition = i < 3, hasRotation = true, hasAcceleration = i >= 3,
				isHmd = i == 0, isComputed = false, allowReset = i >= 3, allowMounting = i >= 3,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
		}
		val skeleton = HumanPoseManager(trackers).skeleton
		val decoys = listOf("Left Right Controller", "RiGhT WaIsT Controller", "Vive_Tracker RIGHT").mapIndexed { i, name ->
			Tracker(device = null, id = 100 + i, name = name, trackerPosition = null, hasPosition = true)
				.apply { status = TrackerStatus.OK }
		}
		val candidates = decoys + trackers
		skeleton.highRateRecorder.fallbackTrackersOverride = candidates
		assertTrue(HighRateRecorder.resolveFallbackController(false, candidates, trackers[1]) === trackers[2])
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val coordinator = OpticalArmCoordinator(skeleton, bg, ah, true)
		bg.opticalTask = coordinator
		try {
			var ns = 1_000_000_000L
			val frame = coordinator.javaClass.getDeclaredField("input").also { it.isAccessible = true }.get(coordinator) as OpticalArmFrame
			val revoked = coordinator.javaClass.getDeclaredField("lastInvalid").also { it.isAccessible = true }.get(coordinator) as LongArray
			coordinator.capture(ns)
			assertEquals(trackers[1].id, frame.sourceId[1])
			assertEquals(trackers[2].id, frame.sourceId[2])

			// A left-hand assignment moves to the right while its old cache is still warm.
			trackers[1].trackerPosition = TrackerPosition.RIGHT_HAND
			skeleton.leftHandTracker = null
			skeleton.rightHandTracker = trackers[1]
			ns += 5_000_000L
			coordinator.capture(ns)
			assertEquals(-1, frame.sourceId[1])
			assertEquals(trackers[1].id, frame.sourceId[2])
			assertEquals(ns, revoked[0])
			assertEquals(ns, revoked[1])

			trackers[1].trackerPosition = TrackerPosition.LEFT_HAND
			skeleton.leftHandTracker = trackers[1]
			skeleton.rightHandTracker = null
			ns += 5_000_000L
			coordinator.capture(ns)
			assertEquals(trackers[2].id, frame.sourceId[2])

			// An unassigned right controller receives a body role without changing either hand assignment.
			trackers[2].trackerPosition = TrackerPosition.CHEST
			ns += 5_000_000L
			coordinator.capture(ns)
			assertEquals(-1, frame.sourceId[2])
			assertEquals(0, frame.connected and (1 shl 2))
			assertEquals(ns, revoked[1])
			trackers[2].trackerPosition = null
			ns += 1_000_000_000L
			coordinator.capture(ns)
			assertEquals(trackers[2].id, frame.sourceId[2])

			val tid = Thread.currentThread().id
			fun scanControllers(): Int {
				var matched = 0
				repeat(128) {
					if (HighRateRecorder.resolveFallbackController(false, candidates, trackers[1]) === trackers[2]) matched++
				}
				return matched
			}
			repeat(4) { assertEquals(128, scanControllers()) }
			val beforeScans = mx.getThreadAllocatedBytes(tid)
			val matched = scanControllers()
			val scanBytes = mx.getThreadAllocatedBytes(tid) - beforeScans
			assertEquals(128, matched)
			assertEquals(0L, scanBytes, "Unassigned-controller lookup allocated while scanning candidate names")
			fun captureBatch() {
				repeat(512) {
					ns += 5_000_000L
					coordinator.capture(ns)
				}
			}
			repeat(24) {
				captureBatch()
				coordinator.run()
			}
			val probe = mx.getThreadAllocatedBytes(tid)
			val overhead = mx.getThreadAllocatedBytes(tid) - probe
			var totalBytes = 0L
			var elapsed = 0L
			repeat(20) {
				val begin = mx.getThreadAllocatedBytes(tid)
				val start = System.nanoTime()
				captureBatch()
				elapsed += System.nanoTime() - start
				totalBytes += mx.getThreadAllocatedBytes(tid) - begin - overhead
				// Simulate the independent worker drain outside the pose-thread measurement.
				coordinator.run()
			}
			println("Optical live capture: $totalBytes B across 10240 ticks; ${elapsed / 10240} ns/tick")
			assertEquals(0L, totalBytes, "Live optical capture must reuse tracker and queue storage")
		} finally {
			bg.shutdown()
			ah.stopWorker()
			skeleton.ikHeadingManager.shutdown()
		}
	}

	/** Run acquisition + real optical-gap fusion on the same nine-slot actuator as the pose loop. */
	@Test
	fun activeArmGapFusionAllocatesNoBytesPerTick() {
		val mx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(mx != null && mx.isThreadAllocatedMemorySupported)
		mx!!.isThreadAllocatedMemoryEnabled = true
		val tid = Thread.currentThread().id
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.setEnabledState(true)
		try {
			ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)
			ah.setCouplingForBgTest(false, false, DoubleArray(9), 1.0, false)
			val bg = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				valid = true
				rc = ah.currentRc
				solveSeq = 1L
				armSolveEpoch = 8L
				tPubSec = 1.0
				armCtrlActiveMask = 1
				obsState[2] = BackgroundReferenceEstimator.OBS_OBSERVED
				sigmaBgDeg[2] = 3.0
				lsPub9x9[70] = 300.0
			}
			assertTrue(ah.stepBackgroundHeadingFusion(bg, 1.0, 0.005))
			assertTrue(ah.isArmCtrlAnchoredForTest(0))
			bg.solveSeq++
			bg.armCtrlActiveMask = 0
			bg.obsState[2] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
			val leases = OpticalArmTargets().apply {
				epoch = 8L
				publicationSequence = bg.solveSeq
				active = 1
				heading[0] = 8.0
				precision[0] = 300.0
				chestTime = 1.0
				chestVariance = 9.0
			}
			val pose = OpticalArmTargets()
			fun runTicks(first: Int, limit: Int): Int {
				var applied = 0
				for (i in first until limit) {
					val now = 1.0 + i * 0.005
					if (i % 500 == 0) {
						leases.expiry[0] = now + 4.0
						pose.copyFrom(leases)
					}
					if (ah.stepOpticalBackgroundHeadingFusion(bg, now, 0.005, pose, now, 3, 8L)) applied++
				}
				return applied
			}
			assertEquals(10_000, runTicks(0, 10_000))
			val probe = mx.getThreadAllocatedBytes(tid)
			val overhead = mx.getThreadAllocatedBytes(tid) - probe
			val begin = mx.getThreadAllocatedBytes(tid)
			val start = System.nanoTime()
			val applied = runTicks(10_000, 20_000)
			val elapsed = System.nanoTime() - start
			val bytes = mx.getThreadAllocatedBytes(tid) - begin - overhead
			assertEquals(10_000, applied)
			assertEquals(0L, bytes, "Active optical AHR handoff/fusion allocated bytes")
			println("Optical active fusion: $bytes B over $applied ticks; ${elapsed / applied} ns/tick")
		} finally {
			ah.stopWorker()
		}
	}

	@Test
	fun multiHourWorkerRebasesAndReplacesWithoutAllocation() {
		val mx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(mx != null && mx.isThreadAllocatedMemorySupported)
		mx!!.isThreadAllocatedMemoryEnabled = true
		val tid = Thread.currentThread().id
		val transport = OpticalArmTransport()
		val bg = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			armSolveEpoch = 1L
			for (slot in intArrayOf(2, 7, 8)) {
				obsState[slot] = BackgroundReferenceEstimator.OBS_OBSERVED
				sigmaBgDeg[slot] = 3.0
			}
		}
		transport.syncEpoch(1L)
		for (side in 0..1) transport.syncSources(side, 1L, 0.0, true, true)
		fun runBlocks(first: Int, limit: Int): Int {
			var used = 0
			for (i in first until limit) {
				val t = 32.0 + 8.0 * i
				val donor = i.toLong() / 4
				val replaced = if (i % 4 == 0) -1L else i - 1L
				transport.beginSync(t)
				for (side in 0..1) {
					transport.onWitness(side, 1L, donor, i.toLong(), replaced, 32.0 * donor, t - 0.5, t, 2.0 + i % 4, 4.0)
				}
				if (i % 4 <= 1) {
					bg.solveSeq++
					bg.armCtrlActiveMask = if (i % 4 == 0) 3 else 0
					bg.tPubSec = t - 15.0
					transport.update(t, t, bg, bg.armCtrlActiveMask)
				} else {
					transport.update(t, t)
				}
				if (transport.targets.active == 3) used++
			}
			return used
		}
		assertTrue(runBlocks(0, 400) > 0)
		val probe = mx.getThreadAllocatedBytes(tid)
		val overhead = mx.getThreadAllocatedBytes(tid) - probe
		val begin = mx.getThreadAllocatedBytes(tid)
		val start = System.nanoTime()
		val used = runBlocks(400, 1750)
		val elapsed = System.nanoTime() - start
		val bytes = mx.getThreadAllocatedBytes(tid) - begin - overhead
		assertTrue(used > 650, "Both arms should retain fresh usable witnesses across three simulated hours")
		assertEquals(0L, bytes, "Worker tracking/covariance must reuse its bounded workspace")
		println("Optical bilateral worker: $bytes B over 1350 blocks; ${elapsed / 1350} ns/block, $used active")
	}

	@Test
	fun delayedAnchorAndOverlappingWitnesses() {
		val track = OpticalArmTrack()
		track.reset(0.0)
		assertTrue(track.observe(0, 3, -1, 0.0, 20.0, 20.0, 8.0, 1e-7, 20.0))
		assertTrue(track.absolute(1, 10.0, 22.0, 31.0, 5.0))
		assertTrue(track.estimate(22.0, true))
		assertEquals(35.0, track.target, 1e-5)

		// A later observation describes the first half, leaving seven degrees after t=10.
		assertFalse(track.observe(1, 2, -1, 0.0, 10.0, 23.0, 1.0, 1e-7, 22.0))
		assertTrue(track.observe(1, 2, -1, 0.0, 10.0, 23.0, 1.0, 1e-7, 23.0))
		assertFalse(track.observe(1, 2, -1, 0.0, 10.0, 23.0, 1.0, 1e-7, 24.0))
		assertTrue(track.estimate(24.0, true))
		assertEquals(38.0, track.target, 1e-5)
	}

	@Test
	fun gapCarriesTheAbsoluteLevelAndExpiresWithoutNewEvidence() {
		val track = OpticalArmTrack()
		track.reset(0.0)
		assertTrue(track.absolute(1, 5.0, 20.0, 28.0, 5.0))
		track.startGap(30.0, 8.0)
		assertFalse(track.estimate(32.0, false))
		assertTrue(track.observe(1, 4, -1, 30.0, 38.0, 38.0, -3.0, 1e-7, 38.0))
		assertTrue(track.estimate(38.0, false))
		assertEquals(25.0, track.target, 1e-5)
		assertFalse(track.estimate(50.0, false))
		assertTrue(track.absolute(2, 36.0, 39.0, 20.0, 4.0))
		assertFalse(track.absolute(1, 5.0, 40.0, 28.0, 5.0))
		assertTrue(track.estimate(40.0, true))
		assertEquals(19.25, track.target, 1e-5)
	}

	@Test
	fun repeatedDonorCannotCountTheSameChangeAcrossAnAnchor() {
		val track = OpticalArmTrack()
		track.reset(0.0)
		assertTrue(track.observe(1, 2, -1, 2.0, 15.0, 16.0, 9.0, 1e-7, 16.0))
		assertTrue(track.absolute(3, 18.0, 24.0, 40.0, 4.0))
		assertTrue(track.observe(1, 3, 2, 2.0, 30.0, 31.0, 9.0, 1e-7, 31.0))
		assertFalse(track.observe(1, 4, 2, 2.0, 29.0, 32.0, 100.0, 1e-7, 32.0))
		assertFalse(track.observe(1, 5, 2, 2.0, 35.0, 36.0, 100.0, 1e-7, 36.0))
		assertTrue(track.estimate(36.0, true))
		assertEquals(40.0, track.target, 1e-5)
	}

	@Test
	fun leaseRequiresSameEpochAndHealthySources() {
		val transport = OpticalArmTransport()
		val result = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			armSolveEpoch = 2L
			solveSeq = 1L
			armCtrlActiveMask = 1
			obsState[2] = BackgroundReferenceEstimator.OBS_OBSERVED
			sigmaBgDeg[2] = 4.0
			obsState[7] = BackgroundReferenceEstimator.OBS_OBSERVED
			sigmaBgDeg[7] = 5.0
			psiBgDeg[7] = 27.0
			tPubSec = 100.0
		}
		transport.syncEpoch(2L)
		transport.syncSources(0, 10L, 0.0, true, true)
		transport.beginSync(120.0)
		transport.update(120.0, 115.0, result, 1)
		transport.beginSync(140.0)
		result.solveSeq = 2L
		result.armCtrlActiveMask = 0
		result.obsState[2] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
		transport.setApplied(27.0, 0.0)
		transport.update(140.0, 135.0, result)
		assertEquals(0, transport.targets.active)
		transport.beginSync(145.0)
		transport.onWitness(0, 10L, 2L, 18L, -1L, 140.0, 145.0, 145.0, -2.0, 1e-7)
		transport.update(145.0, 140.0)
		assertEquals(1, transport.targets.select(145.0, 2L, 3, 2L))
		assertEquals(0, transport.targets.select(145.0, 2L, 3, 3L))
		assertEquals(25.0, transport.targets.heading[0], 1e-5)
		assertTrue(transport.targets.permitsChestGap(145.0, 0.0))
		assertFalse(transport.targets.permitsChestGap(145.0, 60.0))
		assertEquals(0, transport.targets.select(145.0, 3L, 3, 2L))
		assertEquals(0, transport.targets.select(145.0, 2L, 2, 2L))
		assertEquals(0, transport.targets.select(145.0, 2L, 3, 2L))
		transport.syncEpoch(3L)
		transport.syncSources(0, 11L, 145.0, true, true)
		transport.beginSync(150.0)
		transport.onWitness(0, 10L, 3L, 19L, -1L, 145.0, 150.0, 150.0, -4.0, 1e-7)
		transport.update(150.0, 145.0)
		assertEquals(0, transport.targets.active)
	}
}

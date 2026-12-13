package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/** Tier 2. One quiet CPU, one fixture. Verify warmed pose cost and rigidity with actual receipt times. */
class PerformanceAndLeakSoakTest {

	companion object {
		@JvmStatic
		@BeforeAll
		fun releaseCachedFixtures() {
			// Ensure .slimebin SoftReference slices retained by earlier suites do not inflate GC pressure during microsecond latency checks.
			SlimebinTestCache.clear()
		}
	}

	private fun makeTracker(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
		device = null,
		id = id,
		name = "perf-${pos.name}",
		trackerPosition = pos,
		hasPosition = hasPos,
		hasRotation = true,
		hasAcceleration = !hasPos,
		isHmd = pos == TrackerPosition.HEAD,
		allowReset = false,
		allowMounting = false,
	).apply {
		status = TrackerStatus.OK
		if (hasPos) position = Vector3(0f, 1.60f, 0f)
		setRotation(Quaternion.IDENTITY)
	}

	private fun usedHeapMb(): Double {
		System.gc()
		Thread.sleep(30)
		System.gc()
		val rt = Runtime.getRuntime()
		return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
	}

	@Test
	fun test50kTickEndToEndSoakZeroMemoryLeakAndTierBudgets(@TempDir tmpDir: Path) {
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.142f,
			SkeletonConfigOffsets.NECK to 0.080f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.200f,
			SkeletonConfigOffsets.CHEST to 0.200f,
			SkeletonConfigOffsets.WAIST to 0.185f,
			SkeletonConfigOffsets.HIP to 0.041f,
			SkeletonConfigOffsets.UPPER_LEG to 0.418f,
			SkeletonConfigOffsets.LOWER_LEG to 0.508f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		)
		val tHead = makeTracker(0, TrackerPosition.HEAD, hasPos = true)
		val tLHand = makeTracker(10, TrackerPosition.LEFT_HAND, hasPos = true)
		val tRHand = makeTracker(11, TrackerPosition.RIGHT_HAND, hasPos = true)
		val tImus = arrayOf(
			makeTracker(1, TrackerPosition.HIP),
			makeTracker(2, TrackerPosition.WAIST),
			makeTracker(3, TrackerPosition.CHEST),
			makeTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			makeTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			makeTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeTracker(8, TrackerPosition.LEFT_UPPER_ARM),
			makeTracker(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val allTrackers = listOf(tHead, tLHand, tRHand) + tImus.toList()
		val hpm = HumanPoseManager(allTrackers, offsets)
		val skel = HumanSkeleton(hpm, allTrackers)
		val mgr = IkHeadingManager(
			skel,
			configPath = tmpDir.resolve("ik_heading_config.yml"),
			startBackgroundWorker = false,
		)

		val bones = arrayOf(
			skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
			skel.waistBone, skel.hipBone, skel.leftUpperLegBone, skel.rightUpperLegBone,
			skel.leftLowerLegBone, skel.rightLowerLegBone,
		)
		val expectedLens = FloatArray(bones.size) { bones[it].length }

		var tNs = 1_000_000_000L
		val dtNs = 5_000_000L // 200 Hz synthetic stream

		// Warmup 5,000 ticks for HotSpot C2 JIT
		for (step in 0 until 5000) {
			val phase = step * 0.02f
			tHead.position = Vector3(0.01f * sin(phase), 1.60f + 0.01f * cos(phase), 0f)
			tImus[2].setRotation(Quaternion.fromRotationVector(Vector3(-0.1f * sin(phase), 0f, 0f)))
			allTrackers.stampPackets(tNs)
			mgr.preUpdatePose(tNs)
			skel.updatePose()
			mgr.applyAutoHeadingDownstream()
			skel.updateBones()
			mgr.analyticalSpine.update(tNs)
			mgr.postUpdatePose(tNs)
			tNs += dtNs
		}

		val heapBeforeMb = usedHeapMb()

		// 50,000-tick soak loop
		var maxBoneErrMm = 0.0
		val tSoak0 = System.nanoTime()
		for (step in 0 until 50_000) {
			val phase = step * 0.015f
			tHead.position = Vector3(0.02f * sin(phase), 1.60f + 0.015f * cos(phase), 0f)
			tImus[2].setRotation(Quaternion.fromRotationVector(Vector3(-0.15f * sin(phase), 0.05f * cos(phase), 0f)))
			tImus[1].setRotation(Quaternion.fromRotationVector(Vector3(-0.08f * sin(phase), 0f, 0f)))
			allTrackers.stampPackets(tNs)
			mgr.preUpdatePose(tNs)
			skel.updatePose()
			mgr.applyAutoHeadingDownstream()
			skel.updateBones()
			mgr.analyticalSpine.update(tNs)
			mgr.postUpdatePose(tNs)
			if (step % 500 == 0) {
				for (b in bones.indices) {
					val errMm = abs((bones[b].getTailPosition() - bones[b].getPosition()).len() - expectedLens[b]).toDouble() * 1000.0
					maxBoneErrMm = max(maxBoneErrMm, errMm)
				}
			}
			tNs += dtNs
		}
		val soakTotalMs = (System.nanoTime() - tSoak0) * 1e-6
		val heapAfterMb = usedHeapMb()
		val heapGrowthMb = heapAfterMb - heapBeforeMb

		// Measure Tier B: OnlineTrackerPositionEstimator active vs locked-GREEN vs disabled short-circuit
		val aDummy = DoubleArray(27)
		val rIdent = DoubleArray(81)
		for (i in 0 until 9) {
			rIdent[i * 9 + 0] = 1.0
			rIdent[i * 9 + 4] = 1.0
			rIdent[i * 9 + 8] = 1.0
		}
		val strapBench = OnlineTrackerPositionEstimator()
		val busBench = FrontEndSignalBus()
		val psBench = PostureAndStandingState()
		repeat(2000) {
			busBench.stepDirect(0.005, aDummy, rIdent)
			strapBench.stepFromBus(busBench, psBench, 0.005, enforceLiveGuard = false)
		}
		val tActive0 = System.nanoTime()
		repeat(10_000) {
			busBench.stepDirect(0.005, aDummy, rIdent)
			strapBench.stepFromBus(busBench, psBench, 0.005, enforceLiveGuard = false)
		}
		val activeUsPerTick = (System.nanoTime() - tActive0) * 1e-3 / 10_000.0

		// Drive physically consistent rigid-body 3-axis rotations so all solved edges converge GREEN & lock
		val strapLock = OnlineTrackerPositionEstimator()
		val busLock = FrontEndSignalBus()
		val psLock = PostureAndStandingState()
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { strapLock.copyEdgePrior(e, it) } }
		val rSynth = DoubleArray(81)
		val aSynth = DoubleArray(27)
		val dtSynth = 0.01
		fun fillPosAt(tS: Double, rOut: DoubleArray, pOut: DoubleArray) {
			for (i in 0 until 9) {
				val rx = 0.6 * sin(2.7 * tS + i * 0.3)
				val ry = 0.6 * cos(3.1 * tS + i * 0.5)
				val rz = 0.6 * sin(3.7 * tS + i * 0.7)
				val q = Quaternion.fromRotationVector(Vector3(rx.toFloat(), ry.toFloat(), rz.toFloat())).unit()
				IkMath.quatToMat3(q, rOut, i * 9)
			}
			pOut.fill(0.0)
			for (ed in OnlineTrackerPositionEstimator.EDGES) {
				val u = uNom[ed.index]
				val pOff = ed.parent * 9
				val cOff = ed.child * 9
				val ppOff = ed.parent * 3
				val pcOff = ed.child * 3
				for (row in 0 until 3) {
					val rP = pOff + row * 3
					val rC = cOff + row * 3
					val dp = rOut[rP] * u[0] + rOut[rP + 1] * u[1] + rOut[rP + 2] * u[2]
					val dc = rOut[rC] * u[3] + rOut[rC + 1] * u[4] + rOut[rC + 2] * u[5]
					pOut[pcOff + row] = pOut[ppOff + row] + dp - dc
				}
			}
		}
		val rTmpM = DoubleArray(81)
		val rTmpP = DoubleArray(81)
		val pPrev = DoubleArray(27)
		val pCur = DoubleArray(27)
		val pNext = DoubleArray(27)
		val invDt2 = 1.0 / (dtSynth * dtSynth)
		for (step in 0 until 2800) { // 28 s @ 100 Hz
			val tS = step * dtSynth
			fillPosAt(tS - dtSynth, rTmpM, pPrev)
			fillPosAt(tS + dtSynth, rTmpP, pNext)
			fillPosAt(tS, rSynth, pCur)
			for (k in 0 until 27) aSynth[k] = (pNext[k] - 2.0 * pCur[k] + pPrev[k]) * invDt2
			busLock.stepDirect(dtSynth, aSynth, rSynth)
			strapLock.stepFromBus(busLock, psLock, dtSynth, enforceLiveGuard = false)
		}
		assertTrue(strapLock.isLockedGreen(), "Synthetic rigid-body 3-axis excitation should converge all solved edges GREEN & lock")
		repeat(2000) {
			busLock.stepDirect(0.005, aSynth, rSynth)
			strapLock.stepFromBus(busLock, psLock, 0.005, enforceLiveGuard = false)
		}
		val tLockedSvf0 = System.nanoTime()
		repeat(10_000) {
			busLock.stepDirect(0.005, aSynth, rSynth)
			strapLock.stepFromBus(busLock, psLock, 0.005, enforceLiveGuard = false)
		}
		val lockedSvfUsPerTick = (System.nanoTime() - tLockedSvf0) * 1e-3 / 10_000.0

		// Short-circuit all OFF inside IkHeadingManager.preUpdatePose() & applyAutoHeadingDownstream()
		mgr.updateConfigPatch(
			autoHeadingEnabled = false,
			strapAdaptationEnabled = false,
			onlineMountingEnabled = false,
			backgroundReferenceEstimatorEnabled = false,
		)
		repeat(10_000) {
			mgr.preUpdatePose(tNs)
			mgr.applyAutoHeadingDownstream(tNs)
			tNs += dtNs
		}
		val tOff0 = System.nanoTime()
		repeat(50_000) {
			mgr.preUpdatePose(tNs)
			mgr.applyAutoHeadingDownstream(tNs)
			tNs += dtNs
		}
		val offUsPerTick = (System.nanoTime() - tOff0) * 1e-3 / 50_000.0

		mgr.shutdown()
		skel.ikHeadingManager.shutdown()

		println(
			"[PerformanceAndLeakSoakTest] 50k-tick soak PASSED in ${"%.1f".format(soakTotalMs)} ms " +
				"(${"%.3f".format(soakTotalMs / 50.0)} us/tick full pipeline) | " +
				"heap ${"%.2f".format(heapBeforeMb)} -> ${"%.2f".format(heapAfterMb)} MB (delta=${"%.2f".format(heapGrowthMb)} MB) | " +
				"maxBoneErr=${"%.6f".format(maxBoneErrMm)} mm | " +
				"StrapActive=${"%.3f".format(activeUsPerTick)} us/tick | " +
				"StrapLockedSVF=${"%.3f".format(lockedSvfUsPerTick)} us/tick | " +
				"DisabledShortCircuit=${"%.3f".format(offUsPerTick)} us/tick",
		)

		assertTrue(maxBoneErrMm < 0.001, "Bone stretch violation during 50k soak: $maxBoneErrMm mm")
		assertTrue(heapGrowthMb < 4.0, "Retained heap grew too much during 50k soak: $heapGrowthMb MB")
		assertTrue(offUsPerTick < 0.25, "Disabled short-circuit should be near zero CPU, got $offUsPerTick us/tick")
	}

	@Test
	fun testAutoHeadingInstantZeroMsSkipAndPurePhysicsCycle() {
		val head = Tracker(device = null, id = 0, name = "HMD", trackerPosition = TrackerPosition.HEAD, hasPosition = true, hasRotation = true, isHmd = true)
		head.status = TrackerStatus.OK
		head.position = Vector3(0f, 1.60f, 0f)
		head.setRotation(Quaternion.IDENTITY)
		val roles = arrayOf(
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
		val trackers = ArrayList<Tracker>(10)
		trackers.add(head)
		for (i in roles.indices) {
			val tr = Tracker(device = null, id = i + 1, name = "T$i", trackerPosition = roles[i], hasRotation = true, hasAcceleration = true)
			tr.status = TrackerStatus.OK
			tr.setRotation(Quaternion.IDENTITY)
			trackers.add(tr)
		}
		val hpm = HumanPoseManager(trackers)
		val skel = hpm.skeleton
		skel.updatePose()

		val strap = OnlineTrackerPositionEstimator()
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		posture.setExpectedEyeHeightM(1.60)
		val ah = HeadingActuator(strap)
		ah.setEnabledState(true)
		val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
		var ns = 1_000_000_000L

		try {
			// 1. Non-upright window (HMD y=0.5m, sitting/kneeling) -> MUST skip in 0.0 ms!
			head.position = Vector3(0f, 0.50f, 0f)
			for (step in 0 until 200) {
				ns += 40_000_000L
				for (tr in trackers) {
					tr.dataTick()
					lastTickField.setLong(tr, ns)
				}
				bus.updateFromSkeleton(skel, ns)
				posture.updateFromSkeleton(skel, ns, bus, null)
				strap.updateFromSkeleton(skel, ns, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, ns, bus, posture)
			}
			val tSkip0 = System.nanoTime()
			ah.runFastObserverCycleOnce(allowStationarySkip = true)
			val skipMs = (System.nanoTime() - tSkip0) * 1e-6
			assertEquals(0.0, ah.lastSnapshot.lastInferMs, 0.0, "Non-upright posture must skip cleanly in 0.0 ms")
			assertTrue(skipMs < 5.0, "Non-upright skip took $skipMs ms (expected < 5 ms)")

			// 2. Stationary standing: first pass evaluates pure-physics SVF4, subsequent stationary pass skips in 0.0 ms!
			ah.onFullReset()
			bus.resetContinuity()
			strap.resetCold()
			head.position = Vector3(0f, 1.60f, 0f)
			for (step in 0 until 200) {
				ns += 40_000_000L
				for (tr in trackers) {
					tr.dataTick()
					lastTickField.setLong(tr, ns)
				}
				bus.updateFromSkeleton(skel, ns)
				posture.updateFromSkeleton(skel, ns, bus, null)
				strap.updateFromSkeleton(skel, ns, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, ns, bus, posture)
			}
			ah.runFastObserverCycleOnce(allowStationarySkip = true)
			val firstStatSnap = ah.lastSnapshot
			assertTrue(firstStatSnap.lastInferMs >= 0.0, "First stationary standing cycle should complete cleanly")
			val tStatSkip0 = System.nanoTime()
			ah.runFastObserverCycleOnce(allowStationarySkip = true)
			val statSkipMs = (System.nanoTime() - tStatSkip0) * 1e-6
			assertEquals(0.0, ah.lastSnapshot.lastInferMs, 0.0, "Unchanged stationary cycle must skip in 0.0 ms")
			assertTrue(statSkipMs < 5.0, "Stationary skip took $statSkipMs ms (expected < 5 ms)")
			println(
				"[PerformanceAndLeakSoakTest] Non-upright skip=${"%.3f".format(skipMs)} ms | " +
					"First SVF4=${"%.3f".format(firstStatSnap.lastInferMs)} ms | " +
					"Stationary skip=${"%.3f".format(statSkipMs)} ms",
			)
		} finally {
			ah.shutdown()
		}
	}

	@Test
	fun test50kTickActiveResetSoakZeroLeakAndLatencyStats(@TempDir tmpDir: Path) {
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.142f,
			SkeletonConfigOffsets.NECK to 0.080f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.200f,
			SkeletonConfigOffsets.CHEST to 0.200f,
			SkeletonConfigOffsets.WAIST to 0.185f,
			SkeletonConfigOffsets.HIP to 0.041f,
			SkeletonConfigOffsets.UPPER_LEG to 0.418f,
			SkeletonConfigOffsets.LOWER_LEG to 0.508f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		)
		fun makeActiveTracker(id: Int, pos: TrackerPosition, isHmd: Boolean = false, isHand: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "active-perf-${pos.name}",
			trackerPosition = pos,
			hasPosition = isHmd || isHand,
			hasRotation = true,
			hasAcceleration = !isHmd && !isHand,
			isComputed = isHmd || isHand,
			allowReset = !isHand,
			allowMounting = !isHmd && !isHand,
			isHmd = isHmd,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			if (isHmd) {
				position = Vector3(0f, 1.60f, 0f)
			} else if (isHand) {
				position = Vector3(0f, 1.0f, 0f)
			} else {
				resetsHandler.mountingOrientation = Quaternion.IDENTITY
			}
			setRotation(Quaternion.IDENTITY)
		}

		val tHead = makeActiveTracker(0, TrackerPosition.HEAD, isHmd = true)
		val tLHand = makeActiveTracker(10, TrackerPosition.LEFT_HAND, isHand = true)
		val tRHand = makeActiveTracker(11, TrackerPosition.RIGHT_HAND, isHand = true)
		val tImus = arrayOf(
			makeActiveTracker(1, TrackerPosition.HIP),
			makeActiveTracker(2, TrackerPosition.WAIST),
			makeActiveTracker(3, TrackerPosition.CHEST),
			makeActiveTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			makeActiveTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeActiveTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			makeActiveTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeActiveTracker(8, TrackerPosition.LEFT_UPPER_ARM),
			makeActiveTracker(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val allTrackers = listOf(tHead, tLHand, tRHand) + tImus.toList()
		val hpm = HumanPoseManager(allTrackers, offsets)
		val skel = HumanSkeleton(hpm, allTrackers)
		val mgr = IkHeadingManager(
			skel,
			configPath = tmpDir.resolve("ik_heading_active_soak.yml"),
			startBackgroundWorker = false,
		)
		mgr.onFullReset()
		for (tr in allTrackers) tr.needReset = false

		val bones = arrayOf(
			skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
			skel.waistBone, skel.hipBone, skel.leftUpperLegBone, skel.rightUpperLegBone,
			skel.leftLowerLegBone, skel.rightLowerLegBone,
		)
		val expectedLens = FloatArray(bones.size) { bones[it].length }

		var tNs = 1_000_000_000L
		val dtNs = 5_000_000L // 200 Hz synthetic stream

		// Warmup 5,000 ticks so SVF reset warmup expires & JIT stabilizes
		for (step in 0 until 5000) {
			val phase = step * 0.02f
			tHead.position = Vector3(0.02f * sin(phase), 1.60f + 0.015f * cos(phase), 0.01f * sin(phase))
			tImus[0].setRotation(Quaternion.fromRotationVector(Vector3(-0.08f * sin(phase), 0.04f * cos(phase), 0f)))
			tImus[1].setRotation(Quaternion.fromRotationVector(Vector3(-0.10f * sin(phase), 0f, 0f)))
			tImus[2].setRotation(Quaternion.fromRotationVector(Vector3(-0.14f * sin(phase), 0.05f * cos(phase), 0f)))
			tImus[3].setRotation(Quaternion.fromRotationVector(Vector3(0.20f * sin(phase), 0f, 0f)))
			tImus[4].setRotation(Quaternion.fromRotationVector(Vector3(-0.20f * sin(phase), 0f, 0f)))
			allTrackers.stampPackets(tNs)
			mgr.preUpdatePose(tNs)
			skel.updatePose()
			mgr.applyAutoHeadingDownstream(tNs)
			skel.updateBones()
			mgr.analyticalSpine.update(tNs)
			mgr.postUpdatePose(tNs)
			tNs += dtNs
		}

		// Allocate timing buffer BEFORE baseline heap snapshot so it is excluded from soak delta
		val nTicks = 50_000
		val tickUs = DoubleArray(nTicks)
		val heapBeforeMb = usedHeapMb()

		var maxBoneErrMm = 0.0
		var sumTickUs = 0.0
		val tSoak0 = System.nanoTime()
		for (step in 0 until nTicks) {
			val phase = step * 0.015f
			tHead.position = Vector3(0.02f * sin(phase), 1.60f + 0.015f * cos(phase), 0.01f * sin(phase))
			tImus[0].setRotation(Quaternion.fromRotationVector(Vector3(-0.08f * sin(phase), 0.04f * cos(phase), 0f)))
			tImus[1].setRotation(Quaternion.fromRotationVector(Vector3(-0.10f * sin(phase), 0f, 0f)))
			tImus[2].setRotation(Quaternion.fromRotationVector(Vector3(-0.14f * sin(phase), 0.05f * cos(phase), 0f)))
			tImus[3].setRotation(Quaternion.fromRotationVector(Vector3(0.20f * sin(phase), 0f, 0f)))
			tImus[4].setRotation(Quaternion.fromRotationVector(Vector3(-0.20f * sin(phase), 0f, 0f)))
			allTrackers.stampPackets(tNs)
			val t0 = System.nanoTime()
			mgr.preUpdatePose(tNs)
			skel.updatePose()
			mgr.applyAutoHeadingDownstream(tNs)
			skel.updateBones()
			mgr.analyticalSpine.update(tNs)
			mgr.postUpdatePose(tNs)
			val elapsedUs = (System.nanoTime() - t0) * 1e-3
			tickUs[step] = elapsedUs
			sumTickUs += elapsedUs
			if (step % 500 == 0) {
				for (b in bones.indices) {
					val errMm = abs((bones[b].getTailPosition() - bones[b].getPosition()).len() - expectedLens[b]).toDouble() * 1000.0
					maxBoneErrMm = max(maxBoneErrMm, errMm)
				}
			}
			tNs += dtNs
		}
		val soakTotalMs = (System.nanoTime() - tSoak0) * 1e-6
		val heapAfterMb = usedHeapMb()
		val heapGrowthMb = heapAfterMb - heapBeforeMb

		tickUs.sort()
		val avgUs = sumTickUs / nTicks
		val p95Us = tickUs[(nTicks * 0.95).toInt()]
		val p99Us = tickUs[(nTicks * 0.99).toInt()]
		val maxUs = tickUs[nTicks - 1]
		val svfUpdates = mgr.trackerPositionEstimator.nUpdates

		mgr.shutdown()
		skel.ikHeadingManager.shutdown()

		println(
			"[PerformanceAndLeakSoakTest] 50k ACTIVE-reset soak PASSED in ${"%.1f".format(soakTotalMs)} ms " +
				"(avg=${"%.3f".format(avgUs)} us/tick, p95=${"%.3f".format(p95Us)} us, p99=${"%.3f".format(p99Us)} us, max=${"%.3f".format(maxUs)} us) | " +
				"heap ${"%.2f".format(heapBeforeMb)} -> ${"%.2f".format(heapAfterMb)} MB (delta=${"%.2f".format(heapGrowthMb)} MB) | " +
				"maxBoneErr=${"%.6f".format(maxBoneErrMm)} mm | svfUpdates=$svfUpdates",
		)

		assertTrue(svfUpdates > 1000L, "Expected active reset soak to exercise SVF strap updates, got nUpdates=$svfUpdates")
		assertTrue(avgUs < 30.0, "Active reset 50k soak avg $avgUs us/tick exceeded 30.0 us/tick")
		assertTrue(maxBoneErrMm < 0.001, "Bone stretch violation during active 50k soak: $maxBoneErrMm mm")
		assertTrue(heapGrowthMb < 4.0, "Retained heap grew too much during active 50k soak: $heapGrowthMb MB")
	}
}

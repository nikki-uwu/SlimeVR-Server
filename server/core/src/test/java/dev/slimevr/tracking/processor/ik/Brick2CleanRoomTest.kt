package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.IMUType
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sin

/**
 * Clean-room Brick 2 verification tests (`alpha/v2`).
 * Invariants covered:
 *  1. Exact SVF4+HP1 linearity for 4-op `R_z(k*90)` polarity (`< 1e-12`), lazy `WorldSvfBank`
 *     (`isWorldSvfAllocated() == false` steady-state + `0 B/tick`), and sequential 2-fault
 *     (`HIP + L_TH`) confirmation with zero post-commit transient.
 *  2. `SharedRawPoseRing` `0 B/tick` ingest (`ThreadMXBean`), `< 512 KiB` G1GC humongous array
 *     ceiling across `SharedRawPoseRing` + `EvalWorkspace`, asymmetric watermarks
 *     (`onPauseOrUnpause`, `onYawResetOrRecenter`, `onPolarityChanged`, `onFullOrMountingReset`),
 *     `SessionShiftDetector` `yStandValid` seated-start guard, `FrontEndSignalBus`
 *     `slotOpticalMask`/`slotAccelTrustedMask`/`anyCoreNeedReset`, and concurrent
 *     `evalLock -> rawRingLock` snapshot safety.
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB heap.
 */
class Brick2CleanRoomTest {

	companion object {
		private val OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14f,
			SkeletonConfigOffsets.NECK to 0.08f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.20f,
			SkeletonConfigOffsets.CHEST to 0.20f,
			SkeletonConfigOffsets.WAIST to 0.18f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.FOOT_SHIFT to 0.05f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
	}

	private fun makeTracker(
		id: Int,
		pos: TrackerPosition,
		isHmd: Boolean = false,
		isOptical: Boolean = false,
	): Tracker {
		val t = Tracker(
			device = null,
			id = id,
			name = "b2-${pos.name}-$id",
			trackerPosition = pos,
			hasPosition = isHmd || isOptical,
			hasRotation = true,
			hasAcceleration = !isHmd && !isOptical,
			isComputed = isHmd,
			allowReset = !isOptical,
			allowMounting = !isHmd && !isOptical,
			isHmd = isHmd,
			trackRotDirection = false,
			imuType = if (isHmd || isOptical) null else IMUType.ICM45686,
		)
		t.status = TrackerStatus.OK
		t.needReset = false
		t.resetsHandler.mountingOrientation = Quaternion.IDENTITY
		if (isHmd) t.position = Vector3(0f, 1.65f, 0f)
		t.setRotation(Quaternion.IDENTITY)
		t.setAcceleration(Vector3.NULL)
		return t
	}

	@Test
	fun polaritySvf4LinearityLazyWorldBankAndSequentialTwoFaultConfirm() {
		// 1. Exact SVF4+HP1 linearity: c0*u0_bp + c1*u90_bp + uz_bp == direct SVF4(R_z(k*90)*a) < 1e-12
		val dt = 0.02
		val wc = 2.0 * PI * 3.0
		val hpWc = 2.0 * PI * 0.30
		val a = wc * dt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0
		val eh = exp(-hpWc * dt)
		val oneMinusEh = 1.0 - eh

		// 9 channels for (u0, u90, uz) + 12 channels for direct ops 0..3
		val linIn = DoubleArray(9)
		val linXPrev = DoubleArray(9)
		val linY1 = DoubleArray(9)
		val linY2 = DoubleArray(9)
		val linY3 = DoubleArray(9)
		val linY4 = DoubleArray(9)
		val linHp = DoubleArray(9)
		val linBp = DoubleArray(9)

		val dirIn = DoubleArray(12)
		val dirXPrev = DoubleArray(12)
		val dirY1 = DoubleArray(12)
		val dirY2 = DoubleArray(12)
		val dirY3 = DoubleArray(12)
		val dirY4 = DoubleArray(12)
		val dirHp = DoubleArray(12)
		val dirBp = DoubleArray(12)

		val c0Arr = doubleArrayOf(1.0, 0.0, -1.0, 0.0)
		val c1Arr = doubleArrayOf(0.0, 1.0, 0.0, -1.0)
		val rMat = DoubleArray(9)
		var maxErr = 0.0
		for (step in 0 until 250) {
			val t = step * dt
			val q = Quaternion.fromRotationVector(
				(0.35 * sin(1.3 * t)).toFloat(),
				(0.50 * cos(0.9 * t)).toFloat(),
				(0.25 * sin(1.7 * t)).toFloat(),
			).unit()
			IkMath.quatToMat3(q, rMat, 0)
			val ax = 2.4 * sin(2.0 * PI * 1.1 * t) + 0.6 * cos(2.0 * PI * 0.4 * t)
			val ay = -1.9 * cos(2.0 * PI * 1.3 * t) + 0.4 * sin(2.0 * PI * 0.7 * t)
			val az = 1.5 * sin(2.0 * PI * 0.85 * t + 0.4)
			for (axis in 0 until 3) {
				val r0 = rMat[axis * 3 + 0]
				val r1 = rMat[axis * 3 + 1]
				val r2 = rMat[axis * 3 + 2]
				linIn[axis] = r0 * ax + r1 * ay // u0
				linIn[3 + axis] = -r0 * ay + r1 * ax // u90
				linIn[6 + axis] = r2 * az // uz
				for (op in 0 until 4) {
					val rx = c0Arr[op] * ax - c1Arr[op] * ay
					val ry = c1Arr[op] * ax + c0Arr[op] * ay
					dirIn[op * 3 + axis] = r0 * rx + r1 * ry + r2 * az
				}
			}
			DspFilters.stepSvf4Hp1Range(linIn, 0, linXPrev, linY1, linY2, linY3, linY4, linHp, linBp, 0, 9, a, e, a2, a3, eh, oneMinusEh)
			DspFilters.stepSvf4Hp1Range(dirIn, 0, dirXPrev, dirY1, dirY2, dirY3, dirY4, dirHp, dirBp, 0, 12, a, e, a2, a3, eh, oneMinusEh)
			for (op in 0 until 4) {
				for (axis in 0 until 3) {
					val combined = c0Arr[op] * linBp[axis] + c1Arr[op] * linBp[3 + axis] + linBp[6 + axis]
					maxErr = max(maxErr, abs(combined - dirBp[op * 3 + axis]))
				}
			}
		}
		assertTrue(maxErr < 1e-12, "SVF4+HP1 4-op R_z linearity error must be < 1e-12, got $maxErr")

		// 2. Lazy WorldSvfBank (not allocated steady-state) + 0 B/tick steady ingest + sequential 2-fault confirm
		val bus = FrontEndSignalBus()
		val mon = TrackerAccelPolarityMonitor()
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val ages = DoubleArray(9)
		val qRaw36 = DoubleArray(36)
		val qWf36 = DoubleArray(36)
		val aSens27 = DoubleArray(27)
		val half = Math.toRadians(18.0) * 0.5
		val qTilt = Quaternion(cos(half).toFloat(), sin(half).toFloat(), 0f, 0f).unit()
		val rmTilt = DoubleArray(9)
		IkMath.quatToMat3(qTilt, rmTilt, 0)
		for (s in 0 until 9) {
			if (s == 0 || s == 3) {
				qRaw36[s * 4 + 0] = qTilt.x.toDouble()
				qRaw36[s * 4 + 3] = qTilt.w.toDouble()
				System.arraycopy(rmTilt, 0, rAdj, s * 9, 9)
			} else {
				qRaw36[s * 4 + 3] = 1.0
				rAdj[s * 9 + 0] = 1.0
				rAdj[s * 9 + 4] = 1.0
				rAdj[s * 9 + 8] = 1.0
			}
			qWf36[s * 4 + 3] = 1.0
		}

		var nowNs = 1_000_000_000L
		var stepIdx = 0
		val wX = 2.0 * PI * 0.95
		val wY = 2.0 * PI * 1.25
		val wZ = 2.0 * PI * 1.10

		fun stepRig(flipMask: Int, active: Boolean) {
			val t = stepIdx * dt
			val amp = if (active) 1.0 else 0.0
			pHmd[0] = amp * 0.09 * sin(wX * t)
			pHmd[1] = 1.65 + amp * 0.12 * sin(wY * t)
			pHmd[2] = amp * 0.08 * sin(wZ * t)
			val axW = -amp * 0.09 * wX * wX * sin(wX * t)
			val ayW = -amp * 0.12 * wY * wY * sin(wY * t)
			val azW = -amp * 0.08 * wZ * wZ * sin(wZ * t)
			for (s in 0 until 9) {
				aW[s * 3 + 0] = axW
				aW[s * 3 + 1] = ayW
				aW[s * 3 + 2] = azW
				val tilted = (s == 0 || s == 3)
				val lx = if (tilted) rmTilt[0] * axW + rmTilt[3] * ayW + rmTilt[6] * azW else axW
				val ly = if (tilted) rmTilt[1] * axW + rmTilt[4] * ayW + rmTilt[7] * azW else ayW
				val lz = if (tilted) rmTilt[2] * axW + rmTilt[5] * ayW + rmTilt[8] * azW else azW
				val flipped = (flipMask and (1 shl s)) != 0
				aSens27[s * 3 + 0] = if (flipped) -lx else lx
				aSens27[s * 3 + 1] = if (flipped) -ly else ly
				aSens27[s * 3 + 2] = lz
			}
			bus.stepDirect(if (stepIdx > 0) dt else 0.0, aW, rAdj, pHmd, qHmd, true, ages, 0.0)
			mon.ingestDirect(nowNs, qRaw36, aSens27, 0x1FF, 0x1FF, qWf36, 0x1FF, bus)
			nowNs += 20_000_000L
			stepIdx++
		}

		// Steady healthy warmup: WorldSvfBank stays unallocated and hot tick allocates 0 B.
		// Warm up 80,000 ticks (1,600 periodic 50-tick evaluateDecisionGates calls) so all
		// steady-state paths reach Tier-4 C2 compilation, then require 2 consecutive 0 B
		// windows out of up to 6 x 2,000-tick windows.
		for (i in 0 until 400) stepRig(flipMask = 0, active = true)
		assertFalse(mon.isWorldSvfAllocated(), "WorldSvfBank must remain unallocated on healthy rig")
		Brick1FoundationTest.assertZeroAllocSteadyState(
			label = "Healthy shared bus and polarity",
			warmupTicks = 80_000,
			windowTicks = 2_000,
		) {
			stepRig(flipMask = 0, active = true)
		}
		assertFalse(mon.isWorldSvfAllocated())

		// Fresh 2-fault rig (HIP=slot 0 + L_TH=slot 3 both wired Rz180): both confirm sequentially, WorldSvfBank releases, healthy slots stay 0
		mon.reset()
		bus.resetContinuity()
		val twoFaultMask = (1 shl 0) or (1 shl 3)
		for (bout in 0 until 8) {
			for (i in 0 until 140) stepRig(flipMask = twoFaultMask, active = true)
			for (i in 0 until 110) stepRig(flipMask = twoFaultMask, active = false)
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(0), "HIP (slot 0) must confirm Rz180")
		assertEquals(IkDefaults.RZ_180, mon.getResolvedOp(0))
		assertTrue(mon.isSlotTrusted(0), "Confirmed HIP must return to trusted")
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(3), "L_TH (slot 3) must confirm Rz180 sequentially")
		assertEquals(IkDefaults.RZ_180, mon.getResolvedOp(3))
		assertTrue(mon.isSlotTrusted(3), "Confirmed L_TH must return to trusted")
		assertFalse(mon.isWorldSvfAllocated(), "WorldSvfBank must release once no slot remains quarantined")
		for (s in intArrayOf(1, 2, 4, 5, 6, 7, 8)) {
			assertEquals(0, mon.getResolvedOp(s), "Healthy slot $s must remain identity")
			assertTrue(mon.isSlotTrusted(s))
		}
		// Post-commit continuation: no false re-quarantine transient on newly confirmed slots
		for (i in 0 until 150) stepRig(flipMask = twoFaultMask, active = true)
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(0))
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, mon.getStage(3))
		assertEquals(0x1FF, mon.accelTrustedMask)
	}

	@Test
	fun sharedRingZeroAllocG1CeilingWatermarksSeatedGuardBusMasksAndConcurrency() {
		// 1. G1GC < 512 KiB single primitive array ceiling across SharedRawPoseRing + EvalWorkspace
		val ring = SharedRawPoseRing()
		val ws = SwapSnapshot()
		fun assertAllPrimitiveArraysBelow512KiB(obj: Any, label: String) {
			for (f in obj.javaClass.declaredFields) {
				f.isAccessible = true
				val v = f.get(obj) ?: continue
				val bytes = when (v) {
					is DoubleArray -> v.size * 8
					is FloatArray -> v.size * 4
					is IntArray -> v.size * 4
					is LongArray -> v.size * 8
					is BooleanArray -> v.size
					is ByteArray -> v.size
					else -> 0
				}
				assertTrue(bytes < 512 * 1024, "$label.${f.name} is $bytes B >= 512 KiB G1GC humongous cliff")
			}
		}
		assertAllPrimitiveArraysBelow512KiB(ring, "SharedRawPoseRing")
		assertAllPrimitiveArraysBelow512KiB(ws, "EvalWorkspace")

		// 2. SharedRawPoseRing 0 B/tick ingest + asymmetric watermarks
		val qRaw36 = FloatArray(36).apply { for (s in 0 until 9) this[s * 4 + 3] = 1f }
		val aRaw27 = FloatArray(27).apply { this[0] = 1.0f }
		val qPhys28 = FloatArray(28).apply { for (s in 0 until 7) this[s * 4 + 3] = 1f }
		var nowNs = 1_000_000_000L
		for (i in 0 until 200) {
			ring.ingestDirect(nowNs, 0.01f * i, 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
			nowNs += 20_000_000L
		}
		var ringStep = 0
		Brick1FoundationTest.assertZeroAllocSteadyState(
			label = "SharedRawPoseRing.ingestDirect",
			warmupTicks = 10_000,
			windowTicks = 500,
		) {
			ring.ingestDirect(nowNs, 0.01f * (ringStep and 255), 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
			nowNs += 20_000_000L
			ringStep++
		}

		// Asymmetric watermark checks
		assertTrue(ring.availableFor(ring.ohMinSeq) > 0)
		assertTrue(ring.availableFor(ring.shiftMinSeq) > 0)
		assertTrue(ring.availableFor(ring.swapMinSeq) > 0)

		ring.onPolarityChanged()
		assertEquals(0, ring.availableFor(ring.swapMinSeq), "onPolarityChanged clears swap window")
		assertTrue(ring.availableFor(ring.ohMinSeq) > 0, "onPolarityChanged preserves ohMinSeq")
		assertTrue(ring.availableFor(ring.shiftMinSeq) > 0, "onPolarityChanged preserves shiftMinSeq")

		ring.onYawResetOrRecenter()
		assertEquals(0, ring.availableFor(ring.ohMinSeq), "onYawResetOrRecenter clears ohMinSeq")
		assertTrue(ring.availableFor(ring.shiftMinSeq) > 0, "onYawResetOrRecenter preserves shiftMinSeq")

		// Re-populate 10 frames then check onPauseOrUnpause (clears oh + swap, preserves shiftMinSeq)
		for (i in 0 until 10) {
			ring.ingestDirect(nowNs, 0.02f * i, 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
			nowNs += 20_000_000L
		}
		ring.onPauseOrUnpause()
		assertEquals(0, ring.availableFor(ring.ohMinSeq), "onPauseOrUnpause clears ohMinSeq")
		assertEquals(0, ring.availableFor(ring.swapMinSeq), "onPauseOrUnpause clears swapMinSeq")
		assertTrue(ring.availableFor(ring.shiftMinSeq) > 0, "onPauseOrUnpause preserves shiftMinSeq")

		ring.onFullOrMountingReset()
		assertEquals(0, ring.count, "onFullOrMountingReset clears count")
		assertEquals(0, ring.availableFor(ring.ohMinSeq))
		assertEquals(0, ring.availableFor(ring.shiftMinSeq))
		assertEquals(0, ring.availableFor(ring.swapMinSeq))

		// 3. SessionShiftDetector yStandValid seated-start guard (seated HMD drop must not trigger bend onset before standing)
		val seatedRing = SharedRawPoseRing()
		val seatedPosture = PostureAndStandingState()
		val seatedDet = SessionShiftDetector(boundRing = seatedRing)
		assertFalse(seatedPosture.yStandValid)
		var seatNs = 2_000_000_000L
		for (i in 0 until 300) {
			seatedRing.ingestDirect(seatNs, 0f, 1.05f, 0f, 1f, 0f, 0f, 0f, true, true, 0x7F, 0x7F, qRaw36, aRaw27, qPhys28)
			seatedDet.stepFromSharedRing(seatedRing, seatedPosture, seatNs)
			seatNs += 20_000_000L
		}
		assertFalse(seatedDet.snapshot().locoFound, "Seated-start with yStandValid=false must never trigger bend onset")
		assertFalse(seatedDet.shiftDetected)

		// 4. FrontEndSignalBus slotOpticalMask / slotAccelTrustedMask / anyCoreNeedReset
		val head = makeTracker(0, TrackerPosition.HEAD, isHmd = true)
		val hipOpt = makeTracker(1, TrackerPosition.HIP, isOptical = true)
		val waist = makeTracker(2, TrackerPosition.WAIST)
		val chest = makeTracker(3, TrackerPosition.CHEST)
		val lTh = makeTracker(4, TrackerPosition.LEFT_UPPER_LEG)
		val rTh = makeTracker(5, TrackerPosition.RIGHT_UPPER_LEG)
		val lSh = makeTracker(6, TrackerPosition.LEFT_LOWER_LEG)
		val rSh = makeTracker(7, TrackerPosition.RIGHT_LOWER_LEG)
		chest.accelPolarityTrusted = false
		lTh.needReset = true
		val all = listOf(head, hipOpt, waist, chest, lTh, rTh, lSh, rSh)
		val skel = HumanSkeleton(HumanPoseManager(all, OFFSETS), all)
		try {
			val bus = FrontEndSignalBus()
			val t0 = 5_000_000_000L
			bus.updateFromSkeleton(skel, t0)
			assertTrue((bus.slotOpticalMask and (1 shl 0)) != 0, "Optical HIP must set bit 0 in slotOpticalMask")
			assertEquals(0, bus.slotAccelTrustedMask and (1 shl 2), "Untrusted CHEST must clear bit 2 in slotAccelTrustedMask")
			assertTrue((bus.slotAccelTrustedMask and (1 shl 1)) != 0, "Trusted WAIST must set bit 1 in slotAccelTrustedMask")
			assertTrue(bus.anyCoreNeedReset, "lTh.needReset=true must set anyCoreNeedReset")
		} finally {
			skel.ikHeadingManager.shutdown()
		}

		// 5. Concurrent evalLock -> rawRingLock snapshot safety (zero deadlock, zero throw)
		val concRing = SharedRawPoseRing()
		val concMon = LiveSwapMonitor(concRing)
		val stop = AtomicBoolean(false)
		val err = AtomicReference<Throwable?>(null)
		val ready = CountDownLatch(1)
		val writer = Thread {
			try {
				var ns = 10_000_000_000L
				ready.countDown()
				var step = 0
				while (!stop.get() && step < 4000) {
					concRing.ingestDirect(ns, 0.01f * (step % 50), 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
					if (step % 500 == 499) concRing.onPolarityChanged()
					ns += 20_000_000L
					step++
				}
			} catch (t: Throwable) {
				err.compareAndSet(null, t)
			}
		}
		writer.start()
		assertTrue(ready.await(5, TimeUnit.SECONDS))
		try {
			for (k in 0 until 20) {
				concMon.evaluateIfDue(nowS = 10.0 + k * 10.0, minEvalIntervalS = 0.0, minMotionFrames = 50, paceEnabled = false)
				if (k % 5 == 4) concMon.releaseWorkspace()
			}
		} catch (t: Throwable) {
			err.compareAndSet(null, t)
		} finally {
			stop.set(true)
			writer.join(10_000L)
		}
		assertFalse(writer.isAlive, "Concurrent writer thread deadlocked!")
		assertEquals(null, err.get(), "Concurrent evalLock -> rawRingLock threw: ${err.get()}")
	}

	/**
	 * Bonus #2 regression test (`LiveSwapMonitor.releaseWorkspace()` `releaseGen` race guard).
	 * Invariant: calling `releaseWorkspace()` clears `snapshot` and prevents an in-flight
	 * `evaluateIfDue()` (allocating `SwapSnapshot` outside `rawRingLock`) from re-publishing
	 * `snapshot` after release.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB heap.
	 */
	@Test
	fun liveSwapMonitorReleaseWorkspacePreventsInFlightSnapshotRepublish() {
		val ring = SharedRawPoseRing()
		val mon = LiveSwapMonitor(ring)
		val qRaw36 = FloatArray(36).apply { for (s in 0 until 9) this[s * 4 + 3] = 1f }
		val aRaw27 = FloatArray(27).apply {
			for (s in 0 until 9) this[s * 3 + 0] = 1.5f
		}
		val qPhys28 = FloatArray(28).apply { for (s in 0 until 7) this[s * 4 + 3] = 1f }
		var nowNs = 10_000_000_000L
		for (i in 0 until 120) {
			val x = 0.05f * sin(0.25 * i).toFloat()
			ring.ingestDirect(nowNs, x, 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
			nowNs += 20_000_000L
		}
		assertTrue(mon.motionSampleCount >= 50, "Expected >= 50 motion frames, got ${mon.motionSampleCount}")

		// 1. Direct release clears allocated snapshot.
		mon.evaluateIfDue(nowS = 10.0, minEvalIntervalS = 0.0, minMotionFrames = 50, paceEnabled = false)
		assertTrue(mon.hasAllocatedWorkspace(), "evaluateIfDue must allocate snapshot workspace")
		mon.releaseWorkspace()
		assertFalse(mon.hasAllocatedWorkspace(), "releaseWorkspace must clear snapshot workspace")

		// 2. Deterministic in-flight race window: bump releaseGen via releaseWorkspace() after
		// evaluateIfDue() exits rawRingLock block #1 (observed via evalStartReleaseGen) and
		// before it enters rawRingLock block #2 to publish `snapshot = ws`.
		val evalStartGenField = LiveSwapMonitor::class.java.getDeclaredField("evalStartReleaseGen").apply {
			isAccessible = true
		}
		val releaseGenField = LiveSwapMonitor::class.java.getDeclaredField("releaseGen").apply {
			isAccessible = true
		}
		var caughtInFlightWindow = false
		for (attempt in 0 until 20) {
			mon.releaseWorkspace()
			val targetGen = releaseGenField.getLong(mon)
			val evalErr = AtomicReference<Throwable?>(null)
			val evalResult = AtomicReference<SwapAlert?>(null)
			val started = CountDownLatch(1)
			// Ensure ring totalWritten advances so evaluateIfDue does not short-circuit on lastSeq.
			ring.ingestDirect(nowNs, 0.02f * attempt, 1.65f, 0f, 1f, 0f, 0f, 0f, true, true, 0x1FF, 0x1FF, qRaw36, aRaw27, qPhys28)
			nowNs += 20_000_000L
			val worker = Thread {
				try {
					started.countDown()
					evalResult.set(
						mon.evaluateIfDue(
							nowS = 100.0 + attempt * 10.0,
							minEvalIntervalS = 0.0,
							minMotionFrames = 50,
							paceEnabled = false,
						),
					)
				} catch (t: Throwable) {
					evalErr.compareAndSet(null, t)
				}
			}
			worker.start()
			assertTrue(started.await(5, TimeUnit.SECONDS))
			val deadlineNs = System.nanoTime() + 5_000_000_000L
			while (System.nanoTime() < deadlineNs) {
				var donePolling = false
				synchronized(ring.rawRingLock) {
					val seenStartGen = evalStartGenField.getLong(mon)
					if (seenStartGen == targetGen) {
						if (!mon.hasAllocatedWorkspace()) {
							// Exact lock-free allocation window caught: release while holding rawRingLock!
							mon.releaseWorkspace()
							caughtInFlightWindow = true
						}
						donePolling = true
					}
				}
				if (donePolling) break
				Thread.onSpinWait()
			}
			worker.join(10_000L)
			assertFalse(worker.isAlive, "evaluateIfDue worker thread deadlocked!")
			assertEquals(null, evalErr.get(), "evaluateIfDue threw: ${evalErr.get()}")
			if (caughtInFlightWindow) {
				assertEquals(null, evalResult.get(), "Stale evaluateIfDue aborted by releaseGen must return null")
				assertFalse(
					mon.hasAllocatedWorkspace(),
					"In-flight evaluateIfDue must NOT re-publish snapshot after releaseWorkspace()",
				)
				break
			}
		}
		assertTrue(caughtInFlightWindow, "Expected to intercept in-flight SwapSnapshot allocation window deterministically")
	}

	/**
	 * P1 regression test (`TrackerRoles.defaultApplySwapsForCandidates` `lrConfident` propagation).
	 * Invariant: an L/R leg mirror candidate (`L_TH <-> R_TH`) at `snrLr = 10.0` (below
	 * `LR_SIDE_MIN_SNR = 15.0`) defaults to `false` on the backward-compatible 3-arg call,
	 * returns `true` when `lrConfident = true` (batch `corroboratedLegCross`), and returns `false`
	 * when `lrConfident = false`.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 64 MB heap.
	 */
	@Test
	fun defaultApplySwapsForCandidatesRespectsLrConfidentOverride() {
		val lthRth = listOf(SwapCandidate(3, 4, "L_TH<->R_TH", 1.2, "Measured joint motion"))
		assertFalse(
			TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 10.0, hasUnassigned = false),
			"Default 3-arg call at snrLr=10.0 (< 15.0) must remain false for L/R mirror swap",
		)
		assertTrue(
			TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 10.0, hasUnassigned = false, lrConfident = true),
			"Explicit lrConfident=true (batch corroboratedLegCross) must return true at snrLr=10.0",
		)
		assertFalse(
			TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 10.0, hasUnassigned = false, lrConfident = false),
			"Explicit lrConfident=false must return false for L/R mirror swap at snrLr=10.0",
		)
		assertFalse(
			TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 20.0, hasUnassigned = false, lrConfident = false),
			"Explicit lrConfident=false must govern even when snrLr >= 15.0",
		)
		assertTrue(
			TrackerRoles.defaultApplySwapsForCandidates(emptyList(), snrLr = 10.0, hasUnassigned = true, lrConfident = true),
			"Explicit lrConfident=true must govern when hasUnassigned=true",
		)
	}
}

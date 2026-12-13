package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.BgSamples
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import java.lang.reflect.Modifier
import java.util.IdentityHashMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tier 1. Each test owns its sensors and clocks. At most two 6.50 MiB windows per case.
 * The allocation test counts only the calling thread, with packet generation outside the count.
 */
class BackgroundReferenceEstimatorTest {
	@Test
	fun lazyActivationRequiresSixAssignedSensorsAndAFreshHead() {
		BackgroundSequence(BackgroundInput(waist = false, left = false, right = false, exclude = 6)).use { run ->
			assertFalse(run.push())
			assertFalse(run.bg.isBuffersAllocated())
			assertEquals(0L, run.bg.totalAllocatedBytes())
		}
		BackgroundSequence(BackgroundInput(waist = false, left = false, right = false)).use { run ->
			val bg = run.bg
			bg.onFullReset()
			assertFalse(bg.isBuffersAllocated())
			assertFalse(bg.ingestFromSkeleton(run.input.skeleton, run.ns, true, false))
			assertFalse(bg.isBuffersAllocated())
			run.rig.rigidWaist6T = true
			run.feed(1500)
			val result = run.solve()
			assertTrue(result.topologyMode6T && !result.hasLeftArm && !result.hasRightArm)
			assertTrue(result.minEigBg[8] > 0.0, "Direct chest to hip observation required")
			assertEquals(0.0, result.minEigBg[0])
			assertEquals(0.0, result.minEigBg[1])
			for (i in 0..6) {
				assertEquals(0.0, result.lsPub7x7[i * 7 + 1])
				assertEquals(0.0, result.lsPub7x7[7 + i])
			}
			bg.setEnabledState(false)
			assertFalse(run.push())
			assertFalse(bg.isBuffersAllocated())
			assertFalse(bg.getLatestResult().valid)
		}
	}

	@Test
	fun delayedPublicationUsesOnlyTheCapturedPrefixAndPublishesOnce() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.feed(1200)
			val before = run.solve()
			val known = before.psiBgDeg.copyOf()
			assertFalse(bg.solveWindowSyncForReplay(run.ns, 0.0), "No repeated vote from an unchanged window")
			run.feed(100)
			val end = run.input.now
			assertTrue(bg.solveWindowSyncForReplay(end, 0.5))
			run.rig.psiDriftDeg.fill(110.0)
			run.feed(25)
			assertFalse(bg.advanceReplayPublish(end + 499_999_999L))
			assertArrayEquals(known, bg.getLatestResult().psiBgDeg, 0.0)
			assertTrue(bg.advanceReplayPublish(end + 500_000_000L))
			assertFalse(bg.advanceReplayPublish(end + 500_000_001L))
			val r = bg.getLatestResult()
			assertTrue(r.solveSeq > before.solveSeq && r.tPubSec <= r.tSolveSec)
			assertEquals(bg.getSimTimeSec(end), r.tSolveSec, 1e-8)
			assertTrue(abs(r.psiBgDeg[2]) < 3.0, "Motion after solve must not enter the published window")
		}
	}

	@Test
	fun staleResultsCannotSurvivePauseOutageRecenterOrChangedSensor() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.feed(1400, 3)
			for (event in 0..5) {
				val previous = run.solve()
				val generation = previous.solveEpoch
				run.feed(50, 3)
				assertTrue(bg.solveWindowSyncForReplay(run.ns, 0.5))
				when (event) {
					0 -> {
						bg.setPausedForTrackingState(true)
						assertFalse(run.push())
						bg.setPausedForTrackingState(false)
					}

					1 -> {
						bg.setHmdStabilizingState(true)
						assertFalse(run.push())
						bg.setHmdStabilizingState(false)
					}

					2 -> bg.onRecenterShift()

					3 -> {
						bg.setPausedForCalibrationState(true)
						assertFalse(run.push())
						bg.setPausedForCalibrationState(false)
					}

					4 -> bg.onSensorReplacement(1 shl 7)

					5 -> bg.onStrapColdReset()
				}
				assertTrue(bg.solveEpoch() > generation)
				assertFalse(bg.getLatestResult().valid)
				assertFalse(bg.advanceReplayPublish(run.ns + 1_000_000_000L))
				run.feed(100, 3)
			}
			assertTrue(run.solve().windowDurSec <= 2.0)
		}
	}

	@Test
	fun resetDuringEitherPauseUsesTheFirstResumedMeasurement() {
		for (case in 0 until 3) {
			BackgroundSequence().use { run ->
				val bg = run.bg
				run.feed(1200)
				val prior = run.solve()
				val mount = prior.mountEpoch
				val rc = prior.rc
				val calibration = case != 1
				if (calibration) bg.setPausedForCalibrationState(true) else bg.setPausedForTrackingState(true)
				run.frame += 500
				when (case) {
					0 -> bg.onMountingReset(false)
					1 -> bg.onFullReset()
					2 -> bg.onYawReset()
				}
				assertFalse(run.push())
				assertFalse(bg.getLatestResult().valid)
				if (calibration) bg.setPausedForCalibrationState(false) else bg.setPausedForTrackingState(false)
				val first = bg.getSimTimeSec(run.ns)
				run.feed(200)
				val r = run.solve()
				assertEquals(rc + 1, r.rc)
				assertEquals(if (case == 2) mount else mount + 1, r.mountEpoch)
				assertTrue(r.tPubSec >= first && r.tPubSec < first + 0.5)
				if (case != 2) assertEquals(3.98, r.windowDurSec, 1e-8)
			}
		}
	}

	@Test
	fun ninthAndLaterResetsDiscardTheOldestGaugeInsteadOfCombiningSamples() {
		BackgroundSequence().use { run ->
			repeat(11) { span ->
				if (span > 0) run.bg.onYawReset()
				run.rig.psiDriftDeg.fill(if (span < 3) 55.0 else 0.0)
				run.feed(200)
			}
			val r = run.solve()
			assertEquals(10, r.rc)
			assertEquals(31.98, r.windowDurSec, 1e-8)
			assertTrue(r.tPubSec >= 40.0)
			assertTrue(abs(r.psiBgDeg[2]) < 3.0)
			assertTrue(r.sigmaBgDeg.all { it.isFinite() && it >= 0.0 })
		}
	}

	@Test
	fun yawResetTransportsTheReferenceAndKeepsStrapGeometry() {
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg.fill(14.0)
			run.feed(1800)
			val first = run.solve()
			assertTrue(abs(first.psiBgDeg[2] - 14.0) < 3.0)
			val strength = first.minEigBg[4]
			assertTrue(strength > 12.0)
			run.bg.onYawReset()
			run.rig.psiDriftDeg.fill(0.0)
			run.feed(850)
			val second = run.solve()
			assertEquals(first.mountEpoch, second.mountEpoch)
			assertTrue(second.minEigBg[4] >= strength * 0.8)
			assertTrue(abs(second.psiBgDeg[2]) < 3.0)
			assertTrue(second.tPubSec >= 36.0)
			run.bg.onMountingReset(false)
			assertEquals(0, run.bg.getSnapshot().ringFrames)
		}
	}

	@Test
	fun dropOneLegWithoutInventingItsMeasurement() {
		BackgroundSequence().use { run ->
			val valid = BooleanArray(9) { it != 5 }
			run.rig.psiDriftDeg[2] = 9.0
			repeat(1900) { assertTrue(run.push(healthy = valid)) }
			val r = run.solve()
			assertTrue(r.obsState[2] > 0)
			assertTrue(abs(r.psiBgDeg[2] - 9.0) < 3.0)
			assertEquals(0, r.obsState[5])
			assertEquals(0.0, r.minEigBg[4])
			assertTrue(r.minEigBg[5] > 12.0)
		}
	}

	@Test
	fun antiAliasResponseRejectsOutOfBandMotionWhileKeepingGait() {
		BackgroundSequence().use { run ->
			val samples = BgSamples()
			val source = run.input
			val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
			val a = DoubleArray(27)
			val p = doubleArrayOf(0.0, 1.65, 0.0)
			for (i in 0 until 1200) {
				val t = i * 0.005
				val ns = 1_000_000_000L + i * 5_000_000L
				p[0] = 0.015 * sin(2 * PI * t)
				a[0] = sin(2 * PI * 2 * t)
				a[1] = sin(2 * PI * 40 * t)
				a[2] = sin(2 * PI * 12 * t)
				assertTrue(source.send(run.bg, ns, q, a, p, q))
				samples.ingest(source.skeleton, source.bus, ns, t, source.skeleton.ikHeadingManager.onlineMounting)
			}
			assertEquals(300L, samples.end)
			fun gain(axis: Int): Double {
				var sum = 0.0
				for (i in 50 until 300) {
					val y = samples.accel[0][3 * i + axis].toDouble()
					sum += y * y
				}
				return sqrt(2.0 * sum / 250)
			}
			assertEquals(1.0, gain(0), 0.01)
			assertTrue(gain(1) < 0.10)
			assertEquals(1 / sqrt(2.0), gain(2), 0.03)
		}
	}

	/** Count primitive payloads by identity, independent of the estimator's budget report.
	 * Exclude external tracker instances, static constants, object headers and pointer sizes. */
	private fun payload(root: Any): Long {
		val seen = IdentityHashMap<Any, Boolean>()
		fun visit(obj: Any?): Long {
			if (obj == null || seen.put(obj, true) != null) return 0L
			val cls = obj.javaClass
			if (cls.isArray) {
				if (obj is Array<*>) return obj.sumOf { visit(it) }
				val bytes = when (obj) {
					is DoubleArray, is LongArray -> 8
					is FloatArray, is IntArray -> 4
					is CharArray, is ShortArray -> 2
					is ByteArray, is BooleanArray -> 1
					else -> error("Unknown array " + cls.name)
				} *
					java.lang.reflect.Array.getLength(obj)
				assertTrue(bytes < 512 * 1024, "Single array at the G1 limit, $bytes bytes")
				return bytes.toLong()
			}
			if (!cls.name.startsWith("dev.slimevr.tracking.processor.ik.") || cls.isEnum) return 0L
			var sum = 0L
			// BodyPrior inherits its two arrays from BodyEstimate.
			var owner: Class<*>? = cls
			while (owner != null && owner.name.startsWith("dev.slimevr.tracking.processor.ik.")) {
				for (field in owner.declaredFields) {
					if (field.type.isPrimitive || Modifier.isStatic(field.modifiers)) continue
					field.isAccessible = true
					sum += visit(field.get(obj))
				}
				owner = owner.superclass
			}
			return sum
		}
		return visit(root)
	}

	@Test
	fun retainedArrayInventoryAndRelease() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			val idle = payload(bg)
			run.feed(2900, 3)
			run.solve()
			val bytes = payload(bg)
			println("Background primitive buffers including results $bytes B, pre-activation $idle B")
			assertTrue(bytes > 4_000_000L, "Inventory must reach the 50 Hz sensor ring")
			assertEquals(bytes, bg.totalAllocatedBytes(), "Each primitive array must be counted once")
			assertTrue(bytes <= 6L * 1024 * 1024, "Background buffers exceed 6 MiB")
			bg.setBoneOffsetsFromSkeleton(run.input.skeleton)
			assertEquals(payload(bg), bg.totalAllocatedBytes(), "Previous geometry survives until the next snapshot")
			run.feed(800, 3)
			run.solve()
			assertEquals(bytes, payload(bg))
			assertEquals(bytes, bg.getSnapshot().allocatedBytes)
			bg.releaseBuffers()
			assertFalse(bg.isBuffersAllocated())
			assertEquals(0L, bg.totalAllocatedBytes())
			assertEquals(idle, payload(bg))
		}
	}

	@Test
	fun oldFilterAndArmRowsCannotAffectNewSpans() {
		// Two isolated windows. Only one runs a full earlier solve before the shared reset.
		BackgroundSequence().use { reused ->
			BackgroundSequence().use { fresh ->
				reused.feed(3000, 3)
				fresh.feed(3000, 3)
				reused.solve()
				fun next(run: BackgroundSequence) {
					run.bg.setCalibratedMountingMode(true)
					run.bg.onFullReset()
					run.feed(641, 3)
					run.bg.onYawReset()
					run.feed(175, 3)
					run.frame++ // One real 40 ms interval amid 20 ms samples.
					run.feed(309, 3)
					run.bg.onYawReset()
					run.feed(1926, 3)
				}
				next(reused)
				next(fresh)
				val a = reused.solve()
				val b = fresh.solve()
				assertTrue(a.obsState[2] > 0)
				assertArrayEquals(b.obsState, a.obsState)
				assertArrayEquals(b.lsPub7x7, a.lsPub7x7, 0.0)
				assertArrayEquals(b.psiBgDeg, a.psiBgDeg, 0.0)
				assertArrayEquals(b.sigmaBgDeg, a.sigmaBgDeg, 0.0)
				assertEquals(b.armCtrlActiveMask, a.armCtrlActiveMask)
				assertArrayEquals(b.armCtrlDeffM, a.armCtrlDeffM, 0f)
				for (i in a.gBg.indices) assertArrayEquals(b.gBg[i], a.gBg[i], 0.0)
			}
		}
	}

	@Test
	fun steadyStateFrontEndAllocation() = checkAllocation(true)

	@Test
	fun steadyStateBackgroundAllocation() = checkAllocation(false)

	private fun checkAllocation(frontEnd: Boolean) {
		val bean = ManagementFactory.getThreadMXBean() as? ThreadMXBean ?: return
		assumeTrue(bean.isThreadAllocatedMemorySupported)
		bean.isThreadAllocatedMemoryEnabled = true
		val id = Thread.currentThread().id
		BackgroundSequence().use { run ->
			val bg = run.bg
			val src = run.input
			run.feed(24000, 3)
			repeat(8) {
				run.feed(100, 3)
				run.solve()
			}
			var inputBytes = 0L
			var sensorBytes = 0L
			repeat(500) {
				val ns = run.ns
				val m = run.rig
				m.sample(run.frame++ * 0.02, 1, 1)
				src.packet(ns, m.qImu, m.aWorld, m.pHmd, m.qHmd, m.pLeftHand, m.pRightHand)
				val beforeSensors = bean.getThreadAllocatedBytes(id)
				src.bus.updateFromSkeleton(src.skeleton, ns)
				val beforeBackground = bean.getThreadAllocatedBytes(id)
				val ok = bg.ingestFromSkeleton(src.skeleton, ns, true, false)
				inputBytes += bean.getThreadAllocatedBytes(id) - beforeBackground
				sensorBytes += beforeBackground - beforeSensors
				check(ok)
			}
			if (frontEnd) {
				assertEquals(0L, sensorBytes, "Steady-state sensor reader allocation")
			} else {
				val start = bean.getThreadAllocatedBytes(id)
				val ok = bg.solveWindowSyncForReplay(src.now, 0.0)
				val bytes = bean.getThreadAllocatedBytes(id) - start
				assertTrue(ok)
				assertEquals(0L, inputBytes, "Steady-state input allocation")
				assertEquals(0L, bytes, "Steady-state solver allocation")
			}
		}
	}
}

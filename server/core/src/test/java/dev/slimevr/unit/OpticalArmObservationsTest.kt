package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.ik.OpticalArmFrame
import dev.slimevr.tracking.processor.ik.OpticalArmObservations
import dev.slimevr.tracking.processor.ik.OpticalArmWitnessSink
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import kotlin.math.cos
import kotlin.math.sin

internal class OpticalArmObservationsTest {
	private data class Event(val side: Int, val source: Long, val target: Long, val angle: Double, val variance: Double)

	private fun frame(): OpticalArmFrame = OpticalArmFrame().apply {
		connected = 63
		upperArmLength = 0.32
		lowerArmLength = 0.28
		shoulderWidth = 0.36
		shoulderDistance = 0.1
		position[1] = 1.6f
		for (i in 0 until 6) rotation[i * 4 + 3] = 1f
	}

	private fun feed(
		observer: OpticalArmObservations,
		frame: OpticalArmFrame,
		sink: OpticalArmWitnessSink,
		first: Int,
		last: Int,
		armYaw: Double = 0.0,
		chestYaw: Double = 0.0,
		changeRightDevice: Boolean = false,
		pollEvery: Int = 25,
	) {
		for (tick in first..last) {
			val now = tick * 20_000_000L
			val phase = 2 * Math.PI * (tick % 400) / 400
			for (side in 0..1) {
				val p = (1 + side) * 3
				frame.position[p] = ((2 * side - 1) * (0.25 + 0.05 * cos(phase))).toFloat()
				frame.position[p + 1] = (1.25 + 0.06 * sin(phase)).toFloat()
				frame.position[p + 2] = (0.32 + 0.02 * sin(phase * 2)).toFloat()
				val a = (4 + side) * 4
				val pitch = Math.toRadians(60.0 + 8.0 * sin(phase)) / 2
				val yaw = Math.toRadians(if (side == 1 && tick >= 1200) armYaw else 0.0) / 2
				frame.rotation[a] = (cos(yaw) * sin(pitch)).toFloat()
				frame.rotation[a + 1] = (sin(yaw) * cos(pitch)).toFloat()
				frame.rotation[a + 2] = (-sin(yaw) * sin(pitch)).toFloat()
				frame.rotation[a + 3] = (cos(yaw) * cos(pitch)).toFloat()
			}
			if (tick >= 1200) {
				frame.rotation[13] = sin(Math.toRadians(chestYaw) / 2).toFloat()
				frame.rotation[15] = cos(Math.toRadians(chestYaw) / 2).toFloat()
				if (changeRightDevice) frame.sourceId[2] = 73
			}
			observer.ingest(now, frame)
			if (pollEvery > 0 && tick % pollEvery == 0) observer.poll(now, sink)
		}
	}

	private fun run(armYaw: Double = 0.0, chestYaw: Double = 0.0, changeRightDevice: Boolean = false): List<Event> {
		val events = mutableListOf<Event>()
		val sink = OpticalArmWitnessSink { side, _, source, target, _, start, end, available, delta, variance ->
			assertTrue(start < end && end <= available)
			events += Event(side, source, target, delta, variance)
		}
		feed(OpticalArmObservations(), frame(), sink, 0, 1650, armYaw, chestYaw, changeRightDevice)
		return events
	}

	@Test
	fun firstPollAfterResetRejectsThePartialReportingBlock() {
		val observer = OpticalArmObservations()
		val f = frame()
		val sources = mutableListOf<Long>()
		val sink = OpticalArmWitnessSink { _, _, src, _, _, _, _, _, _, _ -> sources += src }
		feed(observer, f, sink, 0, 700)
		observer.reset(14_020_000_000L)
		feed(observer, f, sink, 701, 873, pollEvery = 0)
		observer.poll(17_460_000_000L, sink)
		feed(observer, f, sink, 874, 3000)
		assertTrue(sources.isNotEmpty())
		assertEquals(3L, sources.min()) // 24s is the first whole block after the 17.46s poll.
	}

	@Test
	fun populatedFeatureBankEmitsWithoutWorkerHeapAllocation() {
		val mx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(mx != null && mx.isThreadAllocatedMemorySupported)
		mx!!
		mx.isThreadAllocatedMemoryEnabled = true
		val tid = Thread.currentThread().id
		val observer = OpticalArmObservations()
		val f = frame()
		var count = 0
		val sink = OpticalArmWitnessSink { _, _, _, _, _, _, _, _, _, _ -> count++ }
		feed(observer, f, sink, 0, 10_000)
		count = 0
		val before = mx.getThreadAllocatedBytes(tid)
		feed(observer, f, sink, 10_001, 20_000)
		val bytes = mx.getThreadAllocatedBytes(tid) - before
		assertTrue(count > 0)
		assertEquals(0L, bytes)
	}

	@Test
	fun revisitMeasuresTheSignedArmChangeInTheOpticalFrame() {
		val clean = run()
		val perturbed = run(armYaw = 12.0, chestYaw = -17.0)
		assertEquals(2, clean.size)
		assertEquals(2, perturbed.size)
		for (side in 0..1) {
			val a = clean.single { it.side == side }
			val b = perturbed.single { it.side == side }
			assertEquals(0L, a.source)
			assertEquals(3L, a.target)
			assertEquals(a.source, b.source)
			assertEquals(a.target, b.target)
			assertEquals(0.0, a.angle, 0.001)
			assertEquals(if (side == 0) 0.0 else -12.0, b.angle, 0.001)
			assertEquals(a.variance, b.variance, 0.001)
		}
	}

	@Test
	fun changingOneControllerSourceInvalidatesOnlyItsEarlierPoses() {
		val result = run(armYaw = 12.0, changeRightDevice = true)
		assertTrue(result.any { it.side == 0 })
		assertFalse(result.any { it.side == 1 })
	}
}

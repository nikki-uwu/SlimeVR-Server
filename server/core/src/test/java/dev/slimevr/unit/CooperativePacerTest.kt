package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.ik.CooperativePacer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.cos
import kotlin.math.sin

class CooperativePacerTest {

	private class FakePacerHooks(
		private val onPark: ((requestedNs: Long, parkIndex: Int) -> Long)? = null,
	) : CooperativePacer.PacerHooks {
		var nowNs: Long = 1_000_000_000L
		var nanoTimeCalls: Int = 0
		var parkCalls: Int = 0
		var lastRequestedParkNs: Long = 0L

		override fun nanoTime(): Long {
			nanoTimeCalls++
			return nowNs
		}

		override fun parkNanos(nanos: Long) {
			parkCalls++
			lastRequestedParkNs = nanos
			nowNs += if (onPark != null) onPark.invoke(nanos, parkCalls) else nanos
		}
	}

	/**
	 * Realistic 15,000-frame (300 s @ 50 Hz) streaming 2nd-order filter + 6x6 symmetric Gram-matrix
	 * accumulation across 8 body-tree edges. Returns a deterministic flat DoubleArray holding the
	 * 8*(21 + 6) = 216 Gram/RHS accumulators plus 8*3 = 24 final filtered states (240 doubles).
	 */
	private fun runStreamingFilterAndGramPass(
		frames: Int,
		edges: Int,
		pacer: CooperativePacer?,
		epoch: Long,
		out: DoubleArray,
	): Boolean {
		out.fill(0.0)
		val stateA = DoubleArray(edges * 3)
		val stateB = DoubleArray(edges * 3)
		val row = DoubleArray(6)
		val alpha = 0.145
		val beta = 0.085

		pacer?.beginPass(epoch)
		try {
			for (f in 0 until frames) {
				val t = f * 0.02
				for (e in 0 until edges) {
					val phase = t * (1.2 + 0.17 * e) + 0.41 * e
					val sx = sin(phase) + 0.35 * cos(2.3 * phase)
					val sy = cos(phase * 0.85) - 0.25 * sin(1.9 * phase)
					val sz = 0.60 * sin(phase * 1.45 + 0.7)

					val sIdx = e * 3
					val fa0 = stateA[sIdx] + alpha * (sx - stateA[sIdx])
					val fa1 = stateA[sIdx + 1] + alpha * (sy - stateA[sIdx + 1])
					val fa2 = stateA[sIdx + 2] + alpha * (sz - stateA[sIdx + 2])
					stateA[sIdx] = fa0
					stateA[sIdx + 1] = fa1
					stateA[sIdx + 2] = fa2

					val fb0 = stateB[sIdx] + beta * (fa0 - stateB[sIdx])
					val fb1 = stateB[sIdx + 1] + beta * (fa1 - stateB[sIdx + 1])
					val fb2 = stateB[sIdx + 2] + beta * (fa2 - stateB[sIdx + 2])
					stateB[sIdx] = fb0
					stateB[sIdx + 1] = fb1
					stateB[sIdx + 2] = fb2

					row[0] = fa0
					row[1] = fa1
					row[2] = fa2
					row[3] = fb0 - 0.5 * fa1
					row[4] = fb1 + 0.5 * fa2
					row[5] = fb2 - 0.5 * fa0

					val resid = (sx - fb0) * (sx - fb0) + (sy - fb1) * (sy - fb1) + (sz - fb2) * (sz - fb2)
					val w = 1.0 / (1.0 + resid * resid)
					val rhsVal = (sx - fb0) * 0.4 + (sy - fb1) * 0.35 + (sz - fb2) * 0.25

					val base = e * 27
					var gOff = base
					for (r in 0 until 6) {
						val wr = w * row[r]
						for (c in r until 6) {
							out[gOff++] += wr * row[c]
						}
					}
					for (r in 0 until 6) {
						out[base + 21 + r] += w * row[r] * rhsVal
					}
				}
				if (pacer != null && pacer.maybeYield(epoch)) {
					return false
				}
			}
			val stateBase = edges * 27
			for (i in 0 until edges * 3) {
				out[stateBase + i] = stateB[i]
			}
			return true
		} finally {
			pacer?.endPass()
		}
	}

	@Test
	fun testDefaultsAndInvalidArgumentGuards() {
		val pacer = CooperativePacer()
		assertEquals(350_000L, pacer.budgetNs)
		assertEquals(12_000_000L, pacer.parkNs)
		assertEquals(64, pacer.checkStride)

		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(budgetNs = 0L) }
		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(budgetNs = -10L) }
		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(parkNs = 0L) }
		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(parkNs = -1L) }
		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(checkStride = 0) }
		assertThrows(IllegalArgumentException::class.java) { CooperativePacer(checkStride = -8) }
	}

	@Test
	fun testSynthetic15kFrameWorkloadBitIdenticalAndRealClockFlatLoad() {
		val frames = 15_000
		val edges = 8
		val unslicedOut = DoubleArray(edges * 27 + edges * 3)
		val slicedOut = DoubleArray(edges * 27 + edges * 3)

		// Warm up JIT once (both unsliced and paced paths) so real-clock timings reflect steady-state execution
		runStreamingFilterAndGramPass(frames = 2_000, edges = edges, pacer = null, epoch = 1L, out = unslicedOut)
		val warmupPacer = CooperativePacer(budgetNs = 100_000L, parkNs = 100_000L, checkStride = 64)
		runStreamingFilterAndGramPass(frames = 2_000, edges = edges, pacer = warmupPacer, epoch = 1L, out = slicedOut)

		assertTrue(runStreamingFilterAndGramPass(frames = frames, edges = edges, pacer = null, epoch = 1L, out = unslicedOut))

		val pacer = CooperativePacer(
			budgetNs = CooperativePacer.DEFAULT_BUDGET_NS,
			parkNs = CooperativePacer.DEFAULT_PARK_NS,
			checkStride = CooperativePacer.DEFAULT_CHECK_STRIDE,
		)
		val completed = runStreamingFilterAndGramPass(frames = frames, edges = edges, pacer = pacer, epoch = 42L, out = slicedOut)
		assertTrue(completed, "Paced pass must complete without abort")

		// Bit-exact IEEE-754 parity across every Gram entry, RHS entry, and filtered state
		for (i in unslicedOut.indices) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(unslicedOut[i]),
				java.lang.Double.doubleToRawLongBits(slicedOut[i]),
				"Bit mismatch at index $i: unsliced=${unslicedOut[i]} sliced=${slicedOut[i]}",
			)
		}

		// Real-clock flat-load telemetry verification
		val maxSliceMs = pacer.maxSliceNs * 1e-6
		val totalWorkMs = pacer.totalWorkNs * 1e-6
		val totalParkMs = pacer.totalParkNs * 1e-6
		val dutyPct = pacer.dutyCycle() * 100.0
		println(
			"[CooperativePacerTest] 15k-frame real-clock flat-load: " +
				"slices=${pacer.slices}, yields=${pacer.yieldCount}, " +
				"work=${"%.3f".format(totalWorkMs)} ms, maxSlice=${"%.3f".format(maxSliceMs)} ms, " +
				"park=${"%.3f".format(totalParkMs)} ms, duty=${"%.2f".format(dutyPct)}%",
		)

		assertTrue(pacer.slices >= 2L, "Expected multiple cooperative slices on 15k-frame pass, got ${pacer.slices}")
		assertEquals(pacer.yieldCount + 1L, pacer.slices, "Completed pass should have slices == yieldCount + 1")
		assertTrue(pacer.totalWorkNs > 0L, "totalWorkNs must be > 0")
		assertTrue(pacer.totalParkNs > 0L, "totalParkNs must be > 0")
		assertTrue(pacer.maxSliceNs <= pacer.totalWorkNs, "maxSliceNs cannot exceed totalWorkNs")
		assertTrue(pacer.dutyCycle() < 0.25, "Expected low flat-load duty cycle < 25%, got ${"%.2f".format(dutyPct)}%")
	}

	@Test
	fun testHardZeroCatchUpAfter50msAnd120msOsOversleep() {
		val budgetNs = 350_000L
		val parkNs = 12_000_000L
		val checkStride = 10
		val stepWorkNs = 7_000L // 10 steps = 70 us; 5 strides = 350 us exact

		// Simulate severe OS oversleeps (50 ms, 120 ms) and a spurious early wakeup (1 ms)
		val simulatedParksNs = longArrayOf(50_000_000L, 120_000_000L, 1_000_000L, 12_000_000L)
		val hooks = FakePacerHooks { _, parkIdx ->
			simulatedParksNs[(parkIdx - 1).coerceAtMost(simulatedParksNs.size - 1)]
		}
		val pacer = CooperativePacer(
			budgetNs = budgetNs,
			parkNs = parkNs,
			checkStride = checkStride,
			hooks = hooks,
		)

		val sliceWorkDurations = LongArray(8)
		var sliceIdx = 0
		var prevWorkNs = 0L

		pacer.beginPass(epoch = 7L)
		// Run 250 steps = 1.75 ms of work -> 5 exact 0.35 ms slices (4 parks + final endPass)
		for (step in 0 until 250) {
			hooks.nowNs += stepWorkNs
			val yieldsBefore = pacer.yieldCount
			assertFalse(pacer.maybeYield(7L))
			if (pacer.yieldCount > yieldsBefore) {
				sliceWorkDurations[sliceIdx++] = pacer.totalWorkNs - prevWorkNs
				prevWorkNs = pacer.totalWorkNs
			}
		}
		pacer.endPass()
		if (pacer.totalWorkNs > prevWorkNs) {
			sliceWorkDurations[sliceIdx++] = pacer.totalWorkNs - prevWorkNs
		}

		// Note: 250 steps hits exact budget on step 50, 100, 150, 200, 250 (5 yields)
		assertEquals(5L, pacer.yieldCount, "Expected 5 exact cooperative yields across 1.75 ms work")
		assertEquals(budgetNs, pacer.maxSliceNs, "Every slice including post-50ms/120ms oversleep must yield at exact 0.35 ms (ZERO catch-up)")
		for (i in 0 until sliceIdx) {
			assertEquals(
				budgetNs,
				sliceWorkDurations[i],
				"Slice $i violated zero-catch-up rule: ${sliceWorkDurations[i]} ns != $budgetNs ns",
			)
		}

		// Verify actual park durations (including 50 ms + 120 ms oversleeps + 1 ms early wake) were recorded accurately
		val expectedParkNs = 50_000_000L + 120_000_000L + 1_000_000L + 12_000_000L + 12_000_000L
		assertEquals(expectedParkNs, pacer.totalParkNs)
		assertEquals(parkNs, hooks.lastRequestedParkNs)

		// Verify checkStride amortized nanoTime calls: 1 beginPass + 25 stride checks + 5 post-park + 1 endPass = 32 (far below 250)
		assertTrue(
			hooks.nanoTimeCalls <= 40,
			"Expected checkStride=$checkStride to amortize nanoTime calls, got ${hooks.nanoTimeCalls} for 250 steps",
		)
	}

	@Test
	fun testEpochFlipImmediateAbortWithoutParkingAndPostParkAtomicAbort() {
		// 1. Mid-loop epoch flip aborts on the very next call (even before checkStride) without parking
		val hooks1 = FakePacerHooks { req, _ -> req }
		val pacer1 = CooperativePacer(budgetNs = 350_000L, parkNs = 12_000_000L, checkStride = 64, hooks = hooks1)
		pacer1.beginPass(epoch = 100L)
		var exitedAt = -1
		for (i in 0 until 200) {
			hooks1.nowNs += 50_000L
			val curEpoch = if (i >= 17) 101L else 100L
			if (pacer1.maybeYield(curEpoch)) {
				exitedAt = i
				break
			}
		}
		pacer1.endPass()
		assertEquals(17, exitedAt, "Epoch flip must abort immediately on iteration 17 before checkStride=64")
		assertEquals(0, hooks1.parkCalls, "Aborted pass must never call parkNanos")
		assertTrue(pacer1.shouldAbort(100L, 101L))
		assertFalse(pacer1.shouldAbort(100L, 100L))

		// 2. Pre-aborted yieldNow must never park
		assertTrue(pacer1.yieldNow(101L))
		assertEquals(0, hooks1.parkCalls, "yieldNow with mismatched epoch must not park")

		// 3. AtomicLong epoch flip while parked aborts immediately upon wakeup with no phantom slice
		val epochAtomic = AtomicLong(5L)
		val hooks2 = FakePacerHooks { req, _ ->
			epochAtomic.incrementAndGet()
			req
		}
		val pacer2 = CooperativePacer(budgetNs = 100_000L, parkNs = 12_000_000L, checkStride = 1, hooks = hooks2)
		pacer2.beginPass(epoch = 5L)
		hooks2.nowNs += 100_000L
		assertTrue(pacer2.maybeYield(epochAtomic), "Post-park AtomicLong epoch flip must abort immediately on wakeup")
		assertEquals(1, hooks2.parkCalls)
		assertEquals(1L, pacer2.slices)
		pacer2.endPass()
		assertEquals(1L, pacer2.slices, "endPass after post-park abort must not add a phantom slice")
	}

	@Test
	fun testThreadInterruptAbortsImmediatelyAndPreservesInterruptFlag() {
		// 1. Mid-loop interrupt on dedicated worker thread (never mutates JUnit runner thread)
		val hooks = FakePacerHooks { req, _ -> req }
		val pacer = CooperativePacer(budgetNs = 350_000L, parkNs = 12_000_000L, checkStride = 64, hooks = hooks)
		val exitedAt = AtomicLong(-1L)
		val flagPreservedAfterAbort = AtomicBoolean(false)
		val flagPreservedAfterYieldNow = AtomicBoolean(false)
		val worker = Thread(
			{
				pacer.beginPass(epoch = 1L)
				for (i in 0 until 500) {
					if (i == 9) {
						Thread.currentThread().interrupt()
					}
					if (pacer.maybeYield(1L)) {
						exitedAt.set(i.toLong())
						break
					}
				}
				flagPreservedAfterAbort.set(Thread.currentThread().isInterrupted)
				assertTrue(pacer.yieldNow(1L))
				flagPreservedAfterYieldNow.set(Thread.currentThread().isInterrupted)
				pacer.endPass()
			},
			"CooperativePacer-Interrupt-Test",
		).apply { isDaemon = true }
		worker.start()
		worker.join(5_000L)
		assertFalse(worker.isAlive, "Interrupt worker thread did not finish")
		assertEquals(9L, exitedAt.get(), "Interrupted thread must abort immediately at iteration 9")
		assertEquals(0, hooks.parkCalls, "Interrupted thread must never enter parkNanos")
		assertTrue(flagPreservedAfterAbort.get(), "Interrupt status must be preserved after maybeYield abort")
		assertTrue(flagPreservedAfterYieldNow.get(), "Interrupt status must be preserved after yieldNow abort")

		// 2. Interrupting a thread while parked in real LockSupport.parkNanos wakes immediately and preserves flag
		val parkEntered = CountDownLatch(1)
		val parkedAborted = AtomicBoolean(false)
		val parkedFlagPreserved = AtomicBoolean(false)
		val realPacer = CooperativePacer(budgetNs = 1_000L, parkNs = 2_000_000_000L, checkStride = 1)
		val parkWorker = Thread(
			{
				realPacer.beginPass(epoch = 3L)
				parkEntered.countDown()
				parkedAborted.set(realPacer.yieldNow(3L))
				parkedFlagPreserved.set(Thread.currentThread().isInterrupted)
				realPacer.endPass()
			},
			"CooperativePacer-ParkInterrupt-Test",
		).apply { isDaemon = true }
		val t0 = System.nanoTime()
		parkWorker.start()
		assertTrue(parkEntered.await(2, TimeUnit.SECONDS))
		Thread.sleep(15L)
		parkWorker.interrupt()
		parkWorker.join(5_000L)
		val elapsedMs = (System.nanoTime() - t0) * 1e-6
		assertFalse(parkWorker.isAlive, "Parked worker thread should exit immediately upon interrupt")
		assertTrue(parkedAborted.get(), "yieldNow must return true when woken by interrupt")
		assertTrue(parkedFlagPreserved.get(), "Interrupt flag must remain set after LockSupport.parkNanos wakeup")
		assertTrue(elapsedMs < 500.0, "Interrupt wakeup took too long ($elapsedMs ms vs 2000 ms park)")
	}

	@Test
	fun testZeroHeapAllocationsPerSlice() {
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking unsupported")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}

		val fakeHooks = FakePacerHooks()
		val fakePacer = CooperativePacer(budgetNs = 5_000L, parkNs = 1_000L, checkStride = 4, hooks = fakeHooks)
		val realPacer = CooperativePacer(budgetNs = 50_000L, parkNs = 1_000L, checkStride = 32)
		val epochSource = AtomicLong(11L)

		// This checks steady allocation. Exercise both overloads and counters
		// before sampling so the first compiled calls stay in warmup.
		// Tier 2, one worker, under 128 MiB. No change to measured slices.
		for (pass in 0 until 2000) {
			fakePacer.beginPass(11L)
			for (i in 0 until 40) {
				fakeHooks.nowNs += 500L
				if (fakePacer.maybeYield(11L)) break
			}
			for (i in 0 until 40) {
				fakeHooks.nowNs += 500L
				if (fakePacer.maybeYield(epochSource)) break
			}
			fakePacer.yieldNow(11L)
			fakePacer.yieldNow(epochSource)
			fakePacer.endPass()
			check(fakePacer.slices > fakePacer.yieldCount)
		}

		// 2. Small real SystemPacerHooks warmup (~6 real LockSupport.parkNanos calls)
		var sink = 0.0
		realPacer.beginPass(11L)
		var warmIter = 0
		while (realPacer.yieldCount < 2L && warmIter < 5_000_000) {
			sink += sin(warmIter * 0.001)
			warmIter++
			if (realPacer.maybeYield(11L)) break
		}
		warmIter = 0
		while (realPacer.yieldCount < 4L && warmIter < 5_000_000) {
			sink += cos(warmIter * 0.001)
			warmIter++
			if (realPacer.maybeYield(epochSource)) break
		}
		realPacer.yieldNow(11L)
		realPacer.yieldNow(epochSource)
		realPacer.endPass()

		val tid = Thread.currentThread().id
		val b0 = tmx.getThreadAllocatedBytes(tid)
		val b1 = tmx.getThreadAllocatedBytes(tid)
		val baselineDelta = b1 - b0

		// 3. Measure strictly 0 B allocated across 500+ FakePacerHooks slices (all 4 overloads)
		val fakeAllocBefore = tmx.getThreadAllocatedBytes(tid)
		var fakeSlices = 0L
		var fakeYields = 0L
		for (pass in 0 until 100) {
			fakePacer.beginPass(11L)
			for (i in 0 until 40) {
				fakeHooks.nowNs += 500L
				if (fakePacer.maybeYield(11L)) break
			}
			for (i in 0 until 40) {
				fakeHooks.nowNs += 500L
				if (fakePacer.maybeYield(epochSource)) break
			}
			fakePacer.yieldNow(11L)
			fakePacer.yieldNow(epochSource)
			fakePacer.endPass()
			fakeSlices += fakePacer.slices
			fakeYields += fakePacer.yieldCount
		}
		val fakeAllocAfter = tmx.getThreadAllocatedBytes(tid)
		val fakeNetBytes = (fakeAllocAfter - fakeAllocBefore) - baselineDelta

		// 4. Measure strictly 0 B allocated across 20 real LockSupport.parkNanos(1_000L) parks (all 4 overloads)
		val realAllocBefore = tmx.getThreadAllocatedBytes(tid)
		var realSlices = 0L
		var realYields = 0L
		for (pass in 0 until 5) {
			realPacer.beginPass(11L)
			var iter = 0
			while (realPacer.yieldCount < 1L && iter < 5_000_000) {
				sink += cos(iter * 0.001)
				iter++
				if (realPacer.maybeYield(11L)) break
			}
			iter = 0
			while (realPacer.yieldCount < 2L && iter < 5_000_000) {
				sink += sin(iter * 0.001)
				iter++
				if (realPacer.maybeYield(epochSource)) break
			}
			realPacer.yieldNow(11L)
			realPacer.yieldNow(epochSource)
			realPacer.endPass()
			realSlices += realPacer.slices
			realYields += realPacer.yieldCount
		}
		val realAllocAfter = tmx.getThreadAllocatedBytes(tid)
		val realNetBytes = (realAllocAfter - realAllocBefore) - baselineDelta
		val netBytes = fakeNetBytes + realNetBytes

		println(
			"[CooperativePacerTest] Zero-alloc check: netBytes=$netBytes B " +
				"(fake=$fakeNetBytes B across $fakeSlices slices/$fakeYields yields, " +
				"real=$realNetBytes B across $realSlices slices/$realYields real parks, sink=${"%.3f".format(sink)})",
		)
		assertTrue(fakeSlices >= 500L, "Expected >= 500 fake-clock slices during allocation check, got $fakeSlices")
		assertTrue(fakeYields >= 500L, "Expected >= 500 fake-clock yields during allocation check, got $fakeYields")
		assertTrue(realYields in 15L..25L, "Expected 15..25 real LockSupport parks during allocation check, got $realYields")
		assertTrue(realSlices >= 20L, "Expected >= 20 real slices during allocation check, got $realSlices")
		assertEquals(0L, fakeNetBytes, "CooperativePacer fake-clock hot path must allocate strictly 0 bytes, got $fakeNetBytes B")
		assertEquals(0L, realNetBytes, "CooperativePacer real-park hot path must allocate strictly 0 bytes, got $realNetBytes B")
		assertEquals(0L, netBytes, "CooperativePacer hot path must allocate strictly 0 bytes per slice, got $netBytes B")
	}

	@Test
	fun testMaybeYieldNowImmediateClockCheckZeroCatchUpAndZeroAlloc() {
		// 1. Direct clock check triggers on the very first call that crosses budgetNs regardless of checkStride=64
		val hooks = FakePacerHooks { _, _ -> 40_000_000L } // 40 ms oversleep
		val pacer = CooperativePacer(
			budgetNs = 350_000L,
			parkNs = 12_000_000L,
			checkStride = 64,
			hooks = hooks,
		)
		val epochAtomic = AtomicLong(9L)
		pacer.beginPass(epoch = 9L)
		hooks.nowNs += 200_000L
		assertFalse(pacer.maybeYieldNow(epochAtomic), "Below budget must not park")
		assertEquals(0L, pacer.yieldCount)
		hooks.nowNs += 160_000L // total 360 us >= 350 us on call #2 (long before checkStride=64)
		assertFalse(pacer.maybeYieldNow(epochAtomic), "Crossing budget must park and reset slice fresh")
		assertEquals(1L, pacer.yieldCount)
		assertEquals(360_000L, pacer.maxSliceNs)
		// Zero catch-up after 40 ms oversleep: 340 us work must NOT park yet
		hooks.nowNs += 340_000L
		assertFalse(pacer.maybeYieldNow(9L))
		assertEquals(1L, pacer.yieldCount)
		// Epoch mismatch aborts immediately without parking
		epochAtomic.set(10L)
		assertTrue(pacer.maybeYieldNow(epochAtomic))
		assertEquals(1L, pacer.yieldCount)
		pacer.endPass()

		// 2. Zero-allocation verification across maybeYieldNow overloads
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking unsupported")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}
		val zHooks = FakePacerHooks()
		val zPacer = CooperativePacer(budgetNs = 1_000L, parkNs = 1_000L, checkStride = 64, hooks = zHooks)
		val zEpoch = AtomicLong(3L)
		for (pass in 0 until 200) {
			zPacer.beginPass(3L)
			for (i in 0 until 10) {
				zHooks.nowNs += 500L
				if (zPacer.maybeYieldNow(3L)) break
				zHooks.nowNs += 500L
				if (zPacer.maybeYieldNow(zEpoch)) break
			}
			zPacer.endPass()
		}
		val tid = Thread.currentThread().id
		val baseline = tmx.getThreadAllocatedBytes(tid) - tmx.getThreadAllocatedBytes(tid)
		val b0 = tmx.getThreadAllocatedBytes(tid)
		var slices = 0L
		for (pass in 0 until 100) {
			zPacer.beginPass(3L)
			for (i in 0 until 10) {
				zHooks.nowNs += 500L
				if (zPacer.maybeYieldNow(3L)) break
				zHooks.nowNs += 500L
				if (zPacer.maybeYieldNow(zEpoch)) break
			}
			zPacer.endPass()
			slices += zPacer.slices
		}
		val netBytes = (tmx.getThreadAllocatedBytes(tid) - b0) - baseline
		assertTrue(slices >= 500L, "Expected >= 500 slices, got $slices")
		assertEquals(0L, netBytes, "maybeYieldNow hot path must allocate 0 B, got $netBytes B")
	}
}

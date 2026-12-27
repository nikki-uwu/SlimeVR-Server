package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.cos
import kotlin.math.sin

/**
 * Unit tests for [CalibV34Parallel]:
 * - `runPair`, `runWorkers`, `runRanges`, and `runIndexed` determinism & 0-ULP parity across 1..4 workers.
 * - Deadlock-free nested dispatch from both worker 0 (caller thread) and background workers.
 * - Interrupt propagation (`InterruptedException`), interrupt flag preservation, and worker future cancellation.
 * - Exception propagation and sibling cancellation.
 * - Worker thread naming, daemon flag, and `Thread.NORM_PRIORITY - 1` priority.
 *
 * Execution tier: Tier 1 (fast unit suite, zero global `IkThreadSchedulerHook` mutation).
 * Headroom budget: <= 4 threads, <= 16 MiB transient heap, < 3 s runtime.
 */
class CalibV34ParallelTest {

	@Test
	fun testRunPairWorkersRangesAndIndexedDeterminism() {
		assertTrue(CalibV34Parallel.maxConcurrency in 1..4)

		val pairSeq = CalibV34Parallel.runPair({ 11 * 13 }, { 17 * 19 }, maxWorkers = 1)
		val pairPar = CalibV34Parallel.runPair({ 11 * 13 }, { 17 * 19 }, maxWorkers = 2)
		assertEquals(Pair(143, 323), pairSeq)
		assertEquals(pairSeq, pairPar)

		val n = 1024
		val refVals = DoubleArray(n) { i -> sin(i * 0.017) + cos(i * 0.031) }
		val rangeVals = DoubleArray(n)
		val seenWorkers = AtomicInteger(0)
		CalibV34Parallel.runRanges(n, maxWorkers = 4, minChunk = 16) { wIdx, s, e ->
			seenWorkers.orAndGetBit(wIdx)
			for (i in s until e) rangeVals[i] = sin(i * 0.017) + cos(i * 0.031)
		}
		for (i in 0 until n) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(refVals[i]),
				java.lang.Double.doubleToRawLongBits(rangeVals[i]),
				"runRanges mismatch at index $i",
			)
		}
		assertTrue((seenWorkers.get() and 1) != 0, "Caller thread must execute workerIdx 0")
		if (CalibV34Parallel.maxConcurrency >= 2) {
			assertTrue(
				Integer.bitCount(seenWorkers.get()) > 1,
				"Expected > 1 worker bits when maxConcurrency=${CalibV34Parallel.maxConcurrency}, mask=0x${Integer.toHexString(seenWorkers.get())}",
			)
		}

		val indexedVals = DoubleArray(n)
		CalibV34Parallel.runIndexed(n, maxWorkers = 4) { i ->
			indexedVals[i] = sin(i * 0.017) + cos(i * 0.031)
		}
		for (i in 0 until n) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(refVals[i]),
				java.lang.Double.doubleToRawLongBits(indexedVals[i]),
				"runIndexed mismatch at index $i",
			)
		}

		val workerCounts = IntArray(4)
		CalibV34Parallel.runWorkers(4) { wIdx, numW ->
			assertTrue(wIdx in 0 until numW)
			workerCounts[wIdx] = numW
		}
		assertEquals(CalibV34Parallel.maxConcurrency, workerCounts[0])
	}

	@Test
	fun testNestedParallelCallsNeverDeadlockOnCallerOrWorkers() {
		val errRef = AtomicReference<Throwable?>(null)
		val runner = Thread(
			{
				try {
					val outerTotals = IntArray(4)
					CalibV34Parallel.runWorkers(4) { wIdx, _ ->
						var sum = 0
						// Nested runIndexed + runPair inside BOTH worker 0 (caller) and worker 1..3
						val sub = IntArray(16)
						CalibV34Parallel.runIndexed(16, maxWorkers = 4) { idx ->
							val p = CalibV34Parallel.runPair({ idx + 1 }, { (idx + 1) * 2 }, maxWorkers = 2)
							sub[idx] = p.first + p.second
						}
						for (v in sub) sum += v
						outerTotals[wIdx] = sum
					}
					val expected = (1..16).sumOf { it * 3 }
					for (w in 0 until CalibV34Parallel.maxConcurrency) {
						assertEquals(expected, outerTotals[w], "Nested parallel sum mismatch for worker $w")
					}
				} catch (t: Throwable) {
					errRef.set(t)
				}
			},
			"CalibV34Parallel-Nested-Test",
		).apply { isDaemon = true }
		runner.start()
		runner.join(5_000L)
		assertFalse(runner.isAlive, "Nested parallel test timed out (> 5 s) - possible deadlock")
		assertEquals(null, errRef.get(), "Unexpected nested parallel error: ${errRef.get()}")
	}

	@Test
	fun testWorkerThreadPropertiesDaemonPriorityAndNaming() {
		if (CalibV34Parallel.maxConcurrency < 2) return
		val workerName = AtomicReference<String?>(null)
		val workerDaemon = AtomicBoolean(false)
		val workerPrio = AtomicInteger(-1)
		val callerThread = Thread.currentThread()
		val secondThread = AtomicReference<Thread?>(null)

		CalibV34Parallel.runPair(
			first = {
				assertEquals(callerThread, Thread.currentThread())
				1
			},
			second = {
				val t = Thread.currentThread()
				secondThread.set(t)
				workerName.set(t.name)
				workerDaemon.set(t.isDaemon)
				workerPrio.set(t.priority)
				2
			},
			maxWorkers = 2,
		)

		assertTrue(secondThread.get() !== callerThread, "Worker 1 must run on a dedicated pool thread")
		assertTrue(workerName.get()!!.startsWith("CalibV34-Worker-"), "Unexpected worker name: ${workerName.get()}")
		assertTrue(workerDaemon.get(), "CalibV34 worker must be a daemon thread")
		assertEquals(Thread.NORM_PRIORITY - 1, workerPrio.get(), "CalibV34 worker priority must be NORM_PRIORITY - 1")
	}

	@Test
	fun testInterruptPropagatesAndCancelsWorkerFutures() {
		if (CalibV34Parallel.maxConcurrency < 2) return

		// Case A: caller interrupted while blocked inside fSecond.get()
		run {
			val workerStarted = CountDownLatch(1)
			val firstReturned = CountDownLatch(1)
			val workerCancelled = CountDownLatch(1)
			val caughtRef = AtomicReference<Throwable?>(null)
			val interruptedFlagAfter = AtomicBoolean(false)

			val caller = Thread(
				{
					try {
						CalibV34Parallel.runPair(
							first = {
								assertTrue(workerStarted.await(3, TimeUnit.SECONDS))
								firstReturned.countDown()
								// Return immediately so caller blocks inside fSecond.get()
								Unit
							},
							second = {
								workerStarted.countDown()
								try {
									Thread.sleep(10_000L)
								} catch (_: InterruptedException) {
									workerCancelled.countDown()
									Thread.currentThread().interrupt()
								}
								Unit
							},
							maxWorkers = 2,
						)
					} catch (t: Throwable) {
						caughtRef.set(t)
						interruptedFlagAfter.set(Thread.currentThread().isInterrupted)
					}
				},
				"CalibV34Parallel-Interrupt-Await-Test",
			).apply { isDaemon = true }

			caller.start()
			assertTrue(workerStarted.await(3, TimeUnit.SECONDS), "Worker never started")
			assertTrue(firstReturned.await(3, TimeUnit.SECONDS), "Caller slice 0 never returned")
			val deadlineNs = System.nanoTime() + TimeUnit.SECONDS.toNanos(3L)
			while (caller.state != Thread.State.WAITING && System.nanoTime() < deadlineNs) {
				Thread.yield()
			}
			assertEquals(Thread.State.WAITING, caller.state, "Caller did not enter WAITING inside fSecond.get()")
			caller.interrupt()
			caller.join(5_000L)

			assertFalse(caller.isAlive, "Caller hung after interrupt in fSecond.get()")
			assertTrue(workerCancelled.await(3, TimeUnit.SECONDS), "Worker future was not cancelled on caller interrupt")
			assertTrue(
				caughtRef.get() is InterruptedException,
				"Expected InterruptedException, got ${caughtRef.get()}",
			)
			assertTrue(interruptedFlagAfter.get(), "Caller interrupt flag must remain set after fSecond.get() interrupt")
		}

		// Case B: caller interrupted during slice 0 (outer catch unwind restores interrupt flag & cancels worker)
		run {
			val workerStarted = CountDownLatch(1)
			val callerInSlice0 = CountDownLatch(1)
			val workerCancelled = CountDownLatch(1)
			val caughtRef = AtomicReference<Throwable?>(null)
			val interruptedFlagAfter = AtomicBoolean(false)

			val caller = Thread(
				{
					try {
						CalibV34Parallel.runPair(
							first = {
								assertTrue(workerStarted.await(3, TimeUnit.SECONDS))
								callerInSlice0.countDown()
								Thread.sleep(10_000L)
								Unit
							},
							second = {
								workerStarted.countDown()
								try {
									Thread.sleep(10_000L)
								} catch (_: InterruptedException) {
									workerCancelled.countDown()
									Thread.currentThread().interrupt()
								}
								Unit
							},
							maxWorkers = 2,
						)
					} catch (t: Throwable) {
						caughtRef.set(t)
						interruptedFlagAfter.set(Thread.currentThread().isInterrupted)
					}
				},
				"CalibV34Parallel-Interrupt-Slice0-Test",
			).apply { isDaemon = true }

			caller.start()
			assertTrue(callerInSlice0.await(3, TimeUnit.SECONDS), "Caller never entered slice 0")
			val deadlineNs = System.nanoTime() + TimeUnit.SECONDS.toNanos(3L)
			while (caller.state != Thread.State.TIMED_WAITING && System.nanoTime() < deadlineNs) {
				Thread.yield()
			}
			assertEquals(Thread.State.TIMED_WAITING, caller.state, "Caller did not enter sleep in slice 0")
			caller.interrupt()
			caller.join(5_000L)

			assertFalse(caller.isAlive, "Caller hung after slice 0 interrupt")
			assertTrue(workerCancelled.await(3, TimeUnit.SECONDS), "Worker future was not cancelled on slice 0 interrupt")
			assertTrue(
				caughtRef.get() is InterruptedException,
				"Expected InterruptedException from slice 0, got ${caughtRef.get()}",
			)
			assertTrue(interruptedFlagAfter.get(), "Caller interrupt flag must be restored by outer catch unwind")
		}
	}

	@Test
	fun testWorkerExceptionPropagatesAndCancelsSibling() {
		if (CalibV34Parallel.maxConcurrency < 2) return
		val siblingStarted = CountDownLatch(1)
		val siblingCancelled = CountDownLatch(1)
		val caught = AtomicReference<Throwable?>(null)

		try {
			CalibV34Parallel.runPair(
				first = {
					assertTrue(siblingStarted.await(3, TimeUnit.SECONDS))
					throw IllegalStateException("intentional-boom")
				},
				second = {
					siblingStarted.countDown()
					try {
						Thread.sleep(10_000L)
					} catch (_: InterruptedException) {
						siblingCancelled.countDown()
						Thread.currentThread().interrupt()
					}
					Unit
				},
				maxWorkers = 2,
			)
		} catch (t: Throwable) {
			caught.set(t)
		}

		assertTrue(caught.get() is IllegalStateException)
		assertEquals("intentional-boom", caught.get()?.message)
		assertTrue(siblingCancelled.await(3, TimeUnit.SECONDS), "Sibling worker must be cancelled on caller exception")
	}

	@Test
	fun testBackgroundWorkerExecutionExceptionUnwrapsAndCancelsSibling() {
		if (CalibV34Parallel.maxConcurrency < 2) return

		// Case A: runPair background worker throws RuntimeException -> unwrapped cleanly
		val pairCaught = AtomicReference<Throwable?>(null)
		try {
			CalibV34Parallel.runPair(
				first = { 42 },
				second = { throw IllegalArgumentException("bg-pair-boom") },
				maxWorkers = 2,
			)
		} catch (t: Throwable) {
			pairCaught.set(t)
		}
		assertTrue(
			pairCaught.get() is IllegalArgumentException,
			"Expected unwrapped IllegalArgumentException, got ${pairCaught.get()}",
		)
		assertEquals("bg-pair-boom", pairCaught.get()?.message)

		// Case B: runWorkers background worker 1 throws -> unwraps & cancels sleeping sibling worker 2
		if (CalibV34Parallel.maxConcurrency >= 3) {
			val w2Started = CountDownLatch(1)
			val w2Cancelled = CountDownLatch(1)
			val workersCaught = AtomicReference<Throwable?>(null)
			try {
				CalibV34Parallel.runWorkers(3) { wIdx, _ ->
					when (wIdx) {
						0 -> Unit

						1 -> {
							assertTrue(w2Started.await(3, TimeUnit.SECONDS))
							throw IllegalStateException("bg-worker1-boom")
						}

						else -> {
							w2Started.countDown()
							try {
								Thread.sleep(10_000L)
							} catch (_: InterruptedException) {
								w2Cancelled.countDown()
								Thread.currentThread().interrupt()
							}
						}
					}
				}
			} catch (t: Throwable) {
				workersCaught.set(t)
			}
			assertTrue(
				workersCaught.get() is IllegalStateException,
				"Expected unwrapped IllegalStateException, got ${workersCaught.get()}",
			)
			assertEquals("bg-worker1-boom", workersCaught.get()?.message)
			assertTrue(w2Cancelled.await(3, TimeUnit.SECONDS), "Sibling worker 2 was not cancelled on worker 1 failure")
		}
	}

	@Test
	fun testConcurrentExternalCallersBarrierFreeSlices() {
		val n = 512
		val refVals = DoubleArray(n) { i -> sin(i * 0.023) + cos(i * 0.041) }
		val startGate = CountDownLatch(1)
		val readyGate = CountDownLatch(2)
		val errors = arrayOfNulls<Throwable>(2)
		val outA = DoubleArray(n)
		val outB = DoubleArray(n)

		val threads = Array(2) { idx ->
			val target = if (idx == 0) outA else outB
			Thread(
				{
					try {
						readyGate.countDown()
						assertTrue(startGate.await(3, TimeUnit.SECONDS))
						val seen = AtomicInteger(0)
						CalibV34Parallel.runWorkers(4) { wIdx, _ ->
							seen.orAndGetBit(wIdx)
						}
						assertTrue((seen.get() and 1) != 0)
						CalibV34Parallel.runRanges(n, maxWorkers = 4, minChunk = 16) { _, s, e ->
							for (i in s until e) {
								target[i] = sin(i * 0.023) + cos(i * 0.041)
							}
						}
					} catch (t: Throwable) {
						errors[idx] = t
					}
				},
				"CalibV34Parallel-ExtCaller-$idx",
			).apply { isDaemon = true }
		}
		for (t in threads) t.start()
		assertTrue(readyGate.await(3, TimeUnit.SECONDS), "External callers failed to become ready")
		startGate.countDown()
		for (t in threads) {
			t.join(5_000L)
			assertFalse(t.isAlive, "External caller ${t.name} hung (> 5 s)")
		}
		for (idx in 0..1) {
			assertEquals(null, errors[idx], "External caller $idx failed: ${errors[idx]}")
		}
		for (i in 0 until n) {
			val refBits = java.lang.Double.doubleToRawLongBits(refVals[i])
			assertEquals(refBits, java.lang.Double.doubleToRawLongBits(outA[i]), "Caller A mismatch at $i")
			assertEquals(refBits, java.lang.Double.doubleToRawLongBits(outB[i]), "Caller B mismatch at $i")
		}
	}

	private fun AtomicInteger.orAndGetBit(bit: Int) {
		val mask = 1 shl bit
		while (true) {
			val cur = get()
			if (compareAndSet(cur, cur or mask)) return
		}
	}
}

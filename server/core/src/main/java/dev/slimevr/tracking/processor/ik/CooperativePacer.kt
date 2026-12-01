package dev.slimevr.tracking.processor.ik

import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport

/**
 * Zero-allocation cooperative micro-slicing pacer for flat-load background compute threads.
 *
 * Breaks long background passes (such as non-causal sliding-window reference smoothing) into
 * bounded active compute quanta (`budgetNs`, default `0.35 ms`) separated by cooperative OS
 * parks (`parkNs`, default `12 ms`) using `LockSupport.parkNanos` only:
 * - Never busy-spins (`Thread.yield`) and never throws/clears interrupt status (`Thread.sleep`).
 * - Strictly enforces a zero-catch-up rule: after every park (even if the OS oversleeps by
 *   tens of milliseconds), `sliceStartNs` is reset fresh to the post-park monotonic timestamp so
 *   a delayed wakeup never triggers a catch-up compute burst.
 * - Amortizes `System.nanoTime()` calls by checking the clock only every `checkStride` loop
 *   iterations, while checking epoch mismatch and thread interruption immediately on every call.
 * - Keeps all state in primitive fields so hot-path pacing allocates `0` bytes on the heap.
 *
 * Designed for single-thread ownership by a dedicated background worker thread.
 */
class CooperativePacer internal constructor(
	val budgetNs: Long,
	val parkNs: Long,
	val checkStride: Int,
	private val hooks: PacerHooks,
) {
	internal interface PacerHooks {
		fun nanoTime(): Long
		fun parkNanos(nanos: Long)
	}

	private object SystemPacerHooks : PacerHooks {
		override fun nanoTime(): Long = System.nanoTime()

		override fun parkNanos(nanos: Long) {
			LockSupport.parkNanos(nanos)
		}
	}

	@JvmOverloads
	constructor(
		budgetNs: Long = DEFAULT_BUDGET_NS,
		parkNs: Long = DEFAULT_PARK_NS,
		checkStride: Int = DEFAULT_CHECK_STRIDE,
	) : this(budgetNs, parkNs, checkStride, SystemPacerHooks)

	init {
		require(budgetNs > 0L) { "budgetNs must be positive, got $budgetNs" }
		require(parkNs > 0L) { "parkNs must be positive, got $parkNs" }
		require(checkStride > 0) { "checkStride must be positive, got $checkStride" }
	}

	private var expectedEpoch: Long = 0L
	private var sliceStartNs: Long = 0L
	private var checkCounter: Int = 0
	private var passActive: Boolean = false

	/** Number of active compute slices completed during the current/last pass. */
	var slices: Long = 0L
		private set

	/** Cumulative active compute duration (ns) across recorded slices. */
	var totalWorkNs: Long = 0L
		private set

	/** Longest single active compute slice duration (ns) observed in the pass. */
	var maxSliceNs: Long = 0L
		private set

	/** Cumulative actual OS park duration (ns) observed across cooperative yields. */
	var totalParkNs: Long = 0L
		private set

	/** Number of cooperative parks executed during the current/last pass. */
	var yieldCount: Long = 0L
		private set

	/**
	 * Starts a new paced pass bound to [epoch] and resets all primitive telemetry counters.
	 */
	fun beginPass(epoch: Long) {
		expectedEpoch = epoch
		checkCounter = 0
		slices = 0L
		totalWorkNs = 0L
		maxSliceNs = 0L
		totalParkNs = 0L
		yieldCount = 0L
		sliceStartNs = hooks.nanoTime()
		passActive = true
	}

	/**
	 * Returns `true` if [currentEpoch] no longer matches the pass epoch or if the current thread
	 * has been interrupted (preserving the interrupt flag without clearing it).
	 */
	fun shouldAbort(currentEpoch: Long): Boolean = currentEpoch != expectedEpoch || Thread.currentThread().isInterrupted

	/**
	 * Stateless epoch/interrupt abort check comparing explicit [expectedEpoch] vs [currentEpoch]
	 * (preserving the thread interrupt flag without clearing it).
	 */
	fun shouldAbort(expectedEpoch: Long, currentEpoch: Long): Boolean = currentEpoch != expectedEpoch || Thread.currentThread().isInterrupted

	/**
	 * Overload reading the current epoch directly from a lock-free [AtomicLong].
	 */
	fun shouldAbort(epochSource: AtomicLong): Boolean = epochSource.get() != expectedEpoch || Thread.currentThread().isInterrupted

	/**
	 * Cooperative pacing checkpoint for tight compute loops.
	 *
	 * Checks abort immediately on every call (zero syscalls), and checks monotonic elapsed time
	 * every [checkStride] calls. When elapsed slice time reaches [budgetNs], records slice
	 * telemetry, parks via `LockSupport.parkNanos(parkNs)`, resets `sliceStartNs` fresh
	 * (zero catch-up), and re-checks abort upon wakeup.
	 *
	 * @return `true` if the caller must abort the pass immediately, `false` to continue.
	 */
	@JvmOverloads
	fun maybeYield(currentEpoch: Long = expectedEpoch): Boolean {
		if (shouldAbort(currentEpoch)) return true
		if (!passActive) {
			sliceStartNs = hooks.nanoTime()
			passActive = true
			checkCounter = 0
			return false
		}
		val nextCount = checkCounter + 1
		if (nextCount < checkStride) {
			checkCounter = nextCount
			return false
		}
		checkCounter = 0
		val nowNs = hooks.nanoTime()
		val elapsedNs = nowNs - sliceStartNs
		if (elapsedNs < budgetNs) {
			return false
		}
		return parkAndResetSlice(nowNs, elapsedNs, currentEpoch)
	}

	/**
	 * Zero-allocation [AtomicLong] overload of [maybeYield] that also re-reads [epochSource]
	 * immediately after waking from `LockSupport.parkNanos`.
	 */
	fun maybeYield(epochSource: AtomicLong): Boolean {
		val curEpoch = epochSource.get()
		if (shouldAbort(curEpoch)) return true
		if (!passActive) {
			sliceStartNs = hooks.nanoTime()
			passActive = true
			checkCounter = 0
			return false
		}
		val nextCount = checkCounter + 1
		if (nextCount < checkStride) {
			checkCounter = nextCount
			return false
		}
		checkCounter = 0
		val nowNs = hooks.nanoTime()
		val elapsedNs = nowNs - sliceStartNs
		if (elapsedNs < budgetNs) {
			return false
		}
		return parkAndResetSlice(nowNs, elapsedNs, epochSource)
	}

	/**
	 * Direct-clock cooperative pacing checkpoint for callers that already stride checks in their
	 * loop (for example `(k and 63) == 0`) or sit at heavy iteration boundaries (for example 9x9
	 * matrix steps). Checks abort and monotonic elapsed time immediately without waiting for
	 * [checkStride] calls, preserving the strict zero-catch-up `LockSupport.parkNanos` rule.
	 *
	 * @return `true` if the caller must abort the pass immediately, `false` to continue.
	 */
	@JvmOverloads
	fun maybeYieldNow(currentEpoch: Long = expectedEpoch): Boolean {
		if (shouldAbort(currentEpoch)) return true
		if (!passActive) {
			sliceStartNs = hooks.nanoTime()
			passActive = true
			checkCounter = 0
			return false
		}
		checkCounter = 0
		val nowNs = hooks.nanoTime()
		val elapsedNs = nowNs - sliceStartNs
		if (elapsedNs < budgetNs) {
			return false
		}
		return parkAndResetSlice(nowNs, elapsedNs, currentEpoch)
	}

	/**
	 * Zero-allocation [AtomicLong] overload of [maybeYieldNow] that also re-reads [epochSource]
	 * immediately after waking from `LockSupport.parkNanos`.
	 */
	fun maybeYieldNow(epochSource: AtomicLong): Boolean {
		val curEpoch = epochSource.get()
		if (shouldAbort(curEpoch)) return true
		if (!passActive) {
			sliceStartNs = hooks.nanoTime()
			passActive = true
			checkCounter = 0
			return false
		}
		checkCounter = 0
		val nowNs = hooks.nanoTime()
		val elapsedNs = nowNs - sliceStartNs
		if (elapsedNs < budgetNs) {
			return false
		}
		return parkAndResetSlice(nowNs, elapsedNs, epochSource)
	}

	/**
	 * Forces an immediate cooperative park boundary (for example between major solver stages),
	 * updating telemetry and resetting `sliceStartNs` fresh with zero catch-up.
	 * Never parks if [shouldAbort] is already `true`.
	 *
	 * @return `true` if the caller must abort the pass immediately, `false` to continue.
	 */
	@JvmOverloads
	fun yieldNow(currentEpoch: Long = expectedEpoch): Boolean {
		if (shouldAbort(currentEpoch)) return true
		val nowNs = hooks.nanoTime()
		val elapsedNs = if (passActive) nowNs - sliceStartNs else 0L
		checkCounter = 0
		return parkAndResetSlice(nowNs, elapsedNs, currentEpoch)
	}

	/**
	 * Zero-allocation [AtomicLong] overload of [yieldNow] that also re-reads [epochSource]
	 * immediately after waking from `LockSupport.parkNanos`.
	 */
	fun yieldNow(epochSource: AtomicLong): Boolean {
		val curEpoch = epochSource.get()
		if (shouldAbort(curEpoch)) return true
		val nowNs = hooks.nanoTime()
		val elapsedNs = if (passActive) nowNs - sliceStartNs else 0L
		checkCounter = 0
		return parkAndResetSlice(nowNs, elapsedNs, epochSource)
	}

	/**
	 * Closes out the final active slice of the pass and updates `slices`, `totalWorkNs`, and
	 * `maxSliceNs`. Idempotent if no pass is currently active.
	 */
	fun endPass() {
		if (!passActive) return
		val nowNs = hooks.nanoTime()
		val rawElapsedNs = nowNs - sliceStartNs
		val workNs = if (rawElapsedNs > 0L) rawElapsedNs else 0L
		slices++
		totalWorkNs += workNs
		if (workNs > maxSliceNs) {
			maxSliceNs = workNs
		}
		passActive = false
		checkCounter = 0
	}

	/**
	 * Active compute duty cycle `totalWorkNs / (totalWorkNs + totalParkNs)` in `[0.0, 1.0]`.
	 */
	fun dutyCycle(): Double {
		val total = totalWorkNs + totalParkNs
		return if (total > 0L) totalWorkNs.toDouble() / total.toDouble() else 0.0
	}

	private fun parkAndResetSlice(
		beforeParkNs: Long,
		rawElapsedNs: Long,
		currentEpoch: Long,
	): Boolean {
		recordSlice(rawElapsedNs)
		if (shouldAbort(currentEpoch)) {
			passActive = false
			return true
		}
		// Single LockSupport.parkNanos call: avoids spinning on spurious wakeups and allows
		// immediate coordinator wakeup via LockSupport.unpark() on cancellation/shutdown.
		hooks.parkNanos(parkNs)
		val afterParkNs = hooks.nanoTime()
		recordPark(afterParkNs - beforeParkNs)
		// Hard zero-catch-up rule: always anchor the next slice fresh at post-park time.
		sliceStartNs = afterParkNs
		checkCounter = 0
		if (shouldAbort(currentEpoch)) {
			passActive = false
			return true
		}
		passActive = true
		return false
	}

	private fun parkAndResetSlice(
		beforeParkNs: Long,
		rawElapsedNs: Long,
		epochSource: AtomicLong,
	): Boolean {
		recordSlice(rawElapsedNs)
		if (shouldAbort(epochSource.get())) {
			passActive = false
			return true
		}
		hooks.parkNanos(parkNs)
		val afterParkNs = hooks.nanoTime()
		recordPark(afterParkNs - beforeParkNs)
		// Hard zero-catch-up rule: always anchor the next slice fresh at post-park time.
		sliceStartNs = afterParkNs
		checkCounter = 0
		if (shouldAbort(epochSource.get())) {
			passActive = false
			return true
		}
		passActive = true
		return false
	}

	private fun recordSlice(rawElapsedNs: Long) {
		val workNs = if (rawElapsedNs > 0L) rawElapsedNs else 0L
		slices++
		totalWorkNs += workNs
		if (workNs > maxSliceNs) {
			maxSliceNs = workNs
		}
	}

	private fun recordPark(rawParkedNs: Long) {
		val parkedNs = if (rawParkedNs > 0L) rawParkedNs else 0L
		totalParkNs += parkedNs
		yieldCount++
	}

	companion object {
		const val DEFAULT_BUDGET_NS: Long = 350_000L // 0.35 ms active compute quantum
		const val DEFAULT_PARK_NS: Long = 12_000_000L // 12 ms cooperative OS park
		const val DEFAULT_CHECK_STRIDE: Int = 64
	}
}

package dev.slimevr.tracking.processor.ik

import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Future
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * Bounded, zero-leak, Android API-26-clean parallel helper for Unified Calibration v3.4
 * (Ranks 1, 2, 3, and future stages).
 *
 * Design guarantees:
 * - Caller thread always executes slice/worker 0; at most `min(maxConcurrency - 1, 3)`
 *   daemon worker threads are created (`"CalibV34-Worker-*"`, `Thread.NORM_PRIORITY - 1`,
 *   `allowCoreThreadTimeOut(true)`, 15 s idle TTL -> zero lingering threads).
 * - Workers sync [IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER] lazily via a primitive
 *   generation counter on [CalibWorkerThread] (zero `ThreadLocal` buffer retention).
 * - Nested calls from either worker 0 (`inParallelRegion`) or background workers
 *   ([CalibWorkerThread]) automatically run sequentially -> deadlock-free even under
 *   concurrent Tier-1 callers.
 * - Tasks must be barrier-free (no inter-worker barriers across pooled workers) and must
 *   not mutate or reuse shared scratch state immediately after unwinding on cancel/exception.
 * - Zero Java Streams API, zero `ForkJoinPool.commonPool()`, zero Kotlin `Ref$*` boxes.
 * - Propagates `InterruptedException` / worker exceptions cleanly while cancelling all
 *   in-flight worker futures immediately.
 */
internal object CalibV34Parallel {

	private const val MAX_TOTAL_WORKERS = 4
	private const val KEEP_ALIVE_SECONDS = 15L

	val maxConcurrency: Int = min(MAX_TOTAL_WORKERS, Runtime.getRuntime().availableProcessors()).coerceAtLeast(1)

	@Volatile
	var parallelEnabled: Boolean = true

	fun interface WorkerTask {
		fun run(workerIdx: Int, numWorkers: Int)
	}

	fun interface RangeTask {
		fun run(workerIdx: Int, start: Int, end: Int)
	}

	fun interface IntTask {
		fun run(index: Int)
	}

	private class CalibWorkerThread(target: Runnable, name: String) : Thread(target, name) {
		var appliedSchedGen: Int = Int.MIN_VALUE

		init {
			isDaemon = true
			priority = NORM_PRIORITY - 1
		}
	}

	private object CalibWorkerThreadFactory : ThreadFactory {
		private val nextId = AtomicInteger(1)

		override fun newThread(r: Runnable): Thread = CalibWorkerThread(r, "CalibV34-Worker-${nextId.getAndIncrement()}")
	}

	private class PairWorker<B>(private val second: () -> B) : Callable<B> {
		override fun call(): B {
			syncWorkerScheduling()
			checkCalculation()
			return second()
		}
	}

	private class WorkerRunner(
		private val workerIdx: Int,
		private val numWorkers: Int,
		private val task: WorkerTask,
	) : Callable<Unit> {
		override fun call() {
			syncWorkerScheduling()
			checkCalculation()
			task.run(workerIdx, numWorkers)
		}
	}

	private class RangeRunner(
		private val workerIdx: Int,
		private val start: Int,
		private val end: Int,
		private val task: RangeTask,
	) : Callable<Unit> {
		override fun call() {
			syncWorkerScheduling()
			checkCalculation()
			task.run(workerIdx, start, end)
		}
	}

	private class IndexedRunner(
		private val count: Int,
		private val nextIdx: AtomicInteger,
		private val task: IntTask,
	) : Callable<Unit> {
		override fun call() {
			syncWorkerScheduling()
			drainIndexed(count, nextIdx, task)
		}
	}

	private val inParallelRegion: ThreadLocal<Boolean> = ThreadLocal()
	private val poolLock = Any()

	@Volatile
	private var poolRef: ThreadPoolExecutor? = null

	private fun getOrCreatePool(): ThreadPoolExecutor {
		val existing = poolRef
		if (existing != null) return existing
		synchronized(poolLock) {
			val again = poolRef
			if (again != null) return again
			val nPool = (maxConcurrency - 1).coerceAtLeast(1)
			val created = ThreadPoolExecutor(
				nPool,
				nPool,
				KEEP_ALIVE_SECONDS,
				TimeUnit.SECONDS,
				LinkedBlockingQueue(),
				CalibWorkerThreadFactory,
			)
			created.allowCoreThreadTimeOut(true)
			poolRef = created
			return created
		}
	}

	private fun syncWorkerScheduling() {
		val cur = Thread.currentThread()
		if (cur is CalibWorkerThread) {
			val gen = IkThreadSchedulerHook.configGeneration.get()
			if (cur.appliedSchedGen != gen) {
				IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER)
				cur.appliedSchedGen = gen
			}
		}
	}

	private fun effectiveWorkers(requested: Int, maxUseful: Int): Int {
		if (!parallelEnabled || requested <= 1 || maxUseful <= 1 || maxConcurrency <= 1) return 1
		if (inParallelRegion.get() == java.lang.Boolean.TRUE || Thread.currentThread() is CalibWorkerThread) return 1
		return min(min(requested, maxUseful), maxConcurrency).coerceAtLeast(1)
	}

	private fun drainIndexed(count: Int, nextIdx: AtomicInteger, task: IntTask) {
		while (true) {
			checkCalculation()
			val idx = nextIdx.getAndIncrement()
			if (idx >= count) return
			task.run(idx)
		}
	}

	private fun cancelAll(futures: Array<Future<*>?>) {
		for (i in futures.indices) {
			futures[i]?.cancel(true)
		}
	}

	private fun unwrapExecutionException(ee: ExecutionException): Nothing {
		val cause = ee.cause ?: ee
		when (cause) {
			is InterruptedException -> {
				Thread.currentThread().interrupt()
				throw cause
			}

			is Error -> throw cause

			is RuntimeException -> throw cause

			else -> throw RuntimeException(cause)
		}
	}

	private fun awaitFutures(futures: Array<Future<*>?>) {
		for (i in futures.indices) {
			val f = futures[i] ?: continue
			try {
				f.get()
			} catch (ie: InterruptedException) {
				cancelAll(futures)
				Thread.currentThread().interrupt()
				throw ie
			} catch (ee: ExecutionException) {
				cancelAll(futures)
				unwrapExecutionException(ee)
			} catch (t: Throwable) {
				cancelAll(futures)
				throw t
			}
		}
	}

	fun <A, B> runPair(first: () -> A, second: () -> B, maxWorkers: Int = 2): Pair<A, B> {
		checkCalculation()
		val nW = effectiveWorkers(maxWorkers, 2)
		if (nW <= 1) {
			val a = first()
			checkCalculation()
			val b = second()
			return Pair(a, b)
		}
		val pool = getOrCreatePool()
		inParallelRegion.set(java.lang.Boolean.TRUE)
		var fSecond: Future<B>? = null
		try {
			fSecond = pool.submit(PairWorker(second))
			val a = first()
			val b = try {
				fSecond.get()
			} catch (ie: InterruptedException) {
				fSecond.cancel(true)
				Thread.currentThread().interrupt()
				throw ie
			} catch (ee: ExecutionException) {
				fSecond.cancel(true)
				unwrapExecutionException(ee)
			}
			return Pair(a, b)
		} catch (t: Throwable) {
			if (t is InterruptedException) Thread.currentThread().interrupt()
			fSecond?.cancel(true)
			throw t
		} finally {
			inParallelRegion.remove()
		}
	}

	fun runWorkers(workerCount: Int, task: WorkerTask) {
		checkCalculation()
		if (workerCount <= 0) return
		val nW = effectiveWorkers(workerCount, workerCount)
		if (nW <= 1) {
			task.run(0, 1)
			return
		}
		val pool = getOrCreatePool()
		val futures = arrayOfNulls<Future<*>>(nW - 1)
		inParallelRegion.set(java.lang.Boolean.TRUE)
		try {
			for (w in 1 until nW) {
				futures[w - 1] = pool.submit(WorkerRunner(w, nW, task))
			}
			task.run(0, nW)
			awaitFutures(futures)
		} catch (t: Throwable) {
			if (t is InterruptedException) Thread.currentThread().interrupt()
			cancelAll(futures)
			throw t
		} finally {
			inParallelRegion.remove()
		}
	}

	fun runRanges(
		total: Int,
		maxWorkers: Int = MAX_TOTAL_WORKERS,
		minChunk: Int = 1,
		task: RangeTask,
	) {
		checkCalculation()
		if (total <= 0) return
		val effMin = minChunk.coerceAtLeast(1)
		val maxUseful = ((total - 1) / effMin) + 1
		val nW = effectiveWorkers(maxWorkers, maxUseful)
		if (nW <= 1) {
			task.run(0, 0, total)
			return
		}
		val pool = getOrCreatePool()
		val futures = arrayOfNulls<Future<*>>(nW - 1)
		val base = total / nW
		val rem = total % nW
		inParallelRegion.set(java.lang.Boolean.TRUE)
		try {
			var cursor = base + (if (rem > 0) 1 else 0)
			val end0 = cursor
			for (w in 1 until nW) {
				val len = base + (if (w < rem) 1 else 0)
				val s = cursor
				val e = s + len
				cursor = e
				futures[w - 1] = pool.submit(RangeRunner(w, s, e, task))
			}
			task.run(0, 0, end0)
			awaitFutures(futures)
		} catch (t: Throwable) {
			if (t is InterruptedException) Thread.currentThread().interrupt()
			cancelAll(futures)
			throw t
		} finally {
			inParallelRegion.remove()
		}
	}

	fun runIndexed(count: Int, maxWorkers: Int = MAX_TOTAL_WORKERS, task: IntTask) {
		checkCalculation()
		if (count <= 0) return
		val nW = effectiveWorkers(maxWorkers, count)
		if (nW <= 1) {
			for (i in 0 until count) {
				checkCalculation()
				task.run(i)
			}
			return
		}
		val pool = getOrCreatePool()
		val nextIdx = AtomicInteger(0)
		val futures = arrayOfNulls<Future<*>>(nW - 1)
		inParallelRegion.set(java.lang.Boolean.TRUE)
		try {
			for (w in 1 until nW) {
				futures[w - 1] = pool.submit(IndexedRunner(count, nextIdx, task))
			}
			drainIndexed(count, nextIdx, task)
			awaitFutures(futures)
		} catch (t: Throwable) {
			if (t is InterruptedException) Thread.currentThread().interrupt()
			cancelAll(futures)
			throw t
		} finally {
			inParallelRegion.remove()
		}
	}
}

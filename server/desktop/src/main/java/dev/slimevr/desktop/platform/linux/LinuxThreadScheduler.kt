package dev.slimevr.desktop.platform.linux

import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Structure
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import io.eiren.util.logging.LogManager
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Linux thread scheduler hook for flat-load background compute threads.
 *
 * For [IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER] and
 * [IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER]:
 * - Calls `sched_setscheduler(0, SCHED_IDLE, sched_param{sched_priority = 0})` on the calling thread
 *   so background smoothing and periodic heading inference run strictly below normal real-time / VR
 *   workloads (matching Windows EcoQoS / `THREAD_PRIORITY_IDLE`).
 * - If `sched_setscheduler` returns non-zero (for example due to container/seccomp/EPERM policy),
 *   gracefully falls back to `setpriority(PRIO_PROCESS, 0, 19)` (Linux per-thread lowest nice).
 * - Other thread roles remain safe no-ops; all native calls are guarded against any `Throwable`.
 */
object LinuxThreadScheduler {
	const val SCHED_OTHER = 0
	const val SCHED_IDLE = 5
	const val PRIO_PROCESS = 0
	const val NICE_LOWEST = 19

	@Structure.FieldOrder("sched_priority")
	open class SchedParam(priority: Int = 0) : Structure() {
		@JvmField var sched_priority: Int = priority
	}

	data class ApplyResult(
		val supported: Boolean,
		val applied: Boolean,
		val lowImpactEnabled: Boolean,
		val schedIdleSet: Boolean,
		val niceFallbackSet: Boolean,
		val schedOtherRestored: Boolean = false,
	)

	@Suppress("ktlint:standard:function-naming", "FunctionName")
	internal interface LibCSched : Library {
		fun sched_setscheduler(
			pid: Int,
			policy: Int,
			param: SchedParam,
		): Int

		fun setpriority(
			which: Int,
			who: Int,
			prio: Int,
		): Int
	}

	@Volatile
	private var libc: LibCSched? = null

	@Volatile
	private var libcLoadAttempted = false

	private val loggedFallbackFailureOnce = AtomicBoolean(false)

	fun isLinux(): Boolean = (System.getProperty("os.name") ?: "").startsWith("Linux", ignoreCase = true)

	fun install() {
		IkThreadSchedulerHook.install { role, lowImpact ->
			applyToCurrentThread(role, lowImpact)
		}
	}

	@Synchronized
	private fun ensureLibC(): LibCSched? {
		if (!isLinux()) return null
		if (libcLoadAttempted) return libc
		libcLoadAttempted = true
		return try {
			val lib = Native.load("c", LibCSched::class.java)
			libc = lib
			lib
		} catch (t: Throwable) {
			LogManager.warning("[LinuxThreadScheduler] JNA libc unavailable (${t.message})")
			null
		}
	}

	/**
	 * Applies Linux background scheduling policy to the **calling thread** (`pid = 0`).
	 * Safely returns an unsupported no-op on non-Linux hosts and never throws.
	 */
	fun applyToCurrentThread(
		role: IkThreadSchedulerHook.ThreadRole,
		lowImpact: Boolean = IkThreadSchedulerHook.lowImpactScheduling,
	): ApplyResult {
		val lib = ensureLibC()
			?: return ApplyResult(
				supported = false,
				applied = false,
				lowImpactEnabled = lowImpact,
				schedIdleSet = false,
				niceFallbackSet = false,
			)
		return applyWithLibC(role, lowImpact, lib)
	}

	internal fun applyWithLibC(
		role: IkThreadSchedulerHook.ThreadRole,
		lowImpact: Boolean,
		lib: LibCSched,
	): ApplyResult = when (role) {
		IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER,
		IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER,
		IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER,
		-> {
			if (!lowImpact) {
				val restored = safeSetScheduler(lib, SCHED_OTHER, 0)
				ApplyResult(
					supported = true,
					applied = restored,
					lowImpactEnabled = false,
					schedIdleSet = false,
					niceFallbackSet = false,
					schedOtherRestored = restored,
				)
			} else {
				val idleOk = safeSetScheduler(lib, SCHED_IDLE, 0)
				if (idleOk) {
					ApplyResult(
						supported = true,
						applied = true,
						lowImpactEnabled = true,
						schedIdleSet = true,
						niceFallbackSet = false,
					)
				} else {
					val niceOk = safeSetPriority(lib, PRIO_PROCESS, 0, NICE_LOWEST)
					if (!niceOk && loggedFallbackFailureOnce.compareAndSet(false, true)) {
						LogManager.info(
							"[LinuxThreadScheduler] SCHED_IDLE and nice(19) unavailable; continuing at default priority",
						)
					}
					ApplyResult(
						supported = true,
						applied = niceOk,
						lowImpactEnabled = true,
						schedIdleSet = false,
						niceFallbackSet = niceOk,
					)
				}
			}
		}

		IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO,
		IkThreadSchedulerHook.ThreadRole.LATENCY_CRITICAL_SERVER,
		-> ApplyResult(
			supported = true,
			applied = false,
			lowImpactEnabled = lowImpact,
			schedIdleSet = false,
			niceFallbackSet = false,
		)
	}

	private fun safeSetScheduler(lib: LibCSched, policy: Int, priority: Int): Boolean = try {
		val param = SchedParam(priority)
		lib.sched_setscheduler(0, policy, param) == 0
	} catch (_: Throwable) {
		false
	}

	private fun safeSetPriority(lib: LibCSched, which: Int, who: Int, prio: Int): Boolean = try {
		lib.setpriority(which, who, prio) == 0
	} catch (_: Throwable) {
		false
	}
}

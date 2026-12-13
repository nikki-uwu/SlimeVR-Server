package dev.slimevr.tracking.processor.ik

import java.util.concurrent.atomic.AtomicInteger

/**
 * Android-safe hook for optional OS thread priority/affinity tuning.
 * `:server:core` uses a no-op default; `:server:desktop` installs `WindowsThreadScheduler` on
 * Windows and `LinuxThreadScheduler` on Linux at startup.
 */
object IkThreadSchedulerHook {
	enum class ThreadRole {
		CALIB_SOLVER,
		AUTO_HEADING_WORKER,
		BACKGROUND_IO,
		LATENCY_CRITICAL_SERVER,
		BACKGROUND_SMOOTHER,
	}

	fun interface Provider {
		fun applyToCurrentThread(role: ThreadRole, lowImpact: Boolean)
	}

	val configGeneration = AtomicInteger(0)

	@Volatile
	var lowImpactScheduling: Boolean = true
		private set

	@Volatile
	private var provider: Provider = Provider { _, _ -> }

	fun install(p: Provider) {
		provider = p
		configGeneration.incrementAndGet()
	}

	fun setLowImpactEnabled(enabled: Boolean) {
		if (lowImpactScheduling != enabled) {
			lowImpactScheduling = enabled
			configGeneration.incrementAndGet()
		}
	}

	fun applyToCurrentThread(role: ThreadRole) {
		provider.applyToCurrentThread(role, lowImpactScheduling)
	}
}

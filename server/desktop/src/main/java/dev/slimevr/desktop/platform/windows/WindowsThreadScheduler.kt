package dev.slimevr.desktop.platform.windows

import com.sun.jna.IntegerType
import com.sun.jna.Memory
import com.sun.jna.Native
import com.sun.jna.Pointer
import com.sun.jna.Structure
import com.sun.jna.ptr.IntByReference
import com.sun.jna.win32.StdCallLibrary
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import io.eiren.util.logging.LogManager
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min

/**
 * Dynamic, hardware-topology-aware Windows thread scheduler (priority + affinity + EcoQoS + soft ideal hint).
 *
 * Inspects live physical cores, SMT masks, EfficiencyClass (Intel P/E), and L3 cache CCD boundaries
 * via Kernel32 `GetLogicalProcessorInformationEx` (no hardcoded core numbers) so:
 *  - `AutoHeading-Worker` runs on the highest-indexed physical cores (off Core 0 and off CCD0 V-Cache)
 *    at Windows `THREAD_PRIORITY_IDLE` (`-15`), preempted instantaneously by VRChat / SteamVR / `VRServer`.
 *  - `BACKGROUND_SMOOTHER` runs on the same background core pool at `THREAD_PRIORITY_IDLE` (`-15`)
 *    plus one-shot Windows EcoQoS (`SetThreadInformation(..., ThreadPowerThrottling)`), without
 *    ever using `JOB_OBJECT_CPU_RATE_CONTROL` or `THREAD_MODE_BACKGROUND_BEGIN`.
 *  - `CALIB_SOLVER` runs on the same background core pool (off Core 0 / CCD0 V-Cache) at
 *    `THREAD_PRIORITY_BELOW_NORMAL` (`-1`) with EcoQoS explicitly disabled so user-initiated
 *    calibration finishes rapidly without disrupting SteamVR / VRChat frame pacing.
 *  - `HighRateRecorder-IO` and `IkSideband-HTTP` run on the same high-core pool at
 *    `THREAD_PRIORITY_BELOW_NORMAL` (`-1`).
 *  - `VRServer` receives ONLY a soft `SetThreadIdealProcessor` hint toward a high non-Core-0 physical
 *    core (never hard-pinned to 1 core so it can never starve).
 */
object WindowsThreadScheduler {

	const val THREAD_PRIORITY_IDLE = -15
	const val THREAD_PRIORITY_LOWEST = -2
	const val THREAD_PRIORITY_BELOW_NORMAL = -1
	const val THREAD_PRIORITY_NORMAL = 0

	const val THREAD_POWER_THROTTLING_CLASS = 3
	const val THREAD_POWER_THROTTLING_CURRENT_VERSION = 1
	const val THREAD_POWER_THROTTLING_EXECUTION_SPEED = 0x1

	private const val RELATION_PROCESSOR_CORE = 0
	private const val RELATION_CACHE = 2

	enum class ThreadRole {
		CALIB_SOLVER,
		AUTO_HEADING_WORKER,
		BACKGROUND_IO,
		LATENCY_CRITICAL_SERVER,
		BACKGROUND_SMOOTHER,
	}

	@Structure.FieldOrder("Version", "ControlMask", "StateMask")
	class ThreadPowerThrottlingState : Structure() {
		@JvmField var Version: Int = THREAD_POWER_THROTTLING_CURRENT_VERSION

		@JvmField var ControlMask: Int = THREAD_POWER_THROTTLING_EXECUTION_SPEED

		@JvmField var StateMask: Int = THREAD_POWER_THROTTLING_EXECUTION_SPEED
	}

	data class PhysicalCoreInfo(
		val index: Int,
		val logicalMask: Long,
		val primaryLogicalCpu: Int,
		val efficiencyClass: Int,
	)

	data class L3CacheDomain(
		val sizeBytes: Long,
		val logicalMask: Long,
	)

	data class PlacementPlan(
		val physicalCoreCount: Int,
		val logicalCpuCount: Int,
		val processAffinityMask: Long,
		val backgroundAffinityMask: Long,
		val vrServerIdealLogicalCpu: Int,
		val hasHybridEfficiency: Boolean,
		val l3Domains: List<L3CacheDomain>,
	)

	data class ApplyResult(
		val supported: Boolean,
		val applied: Boolean,
		val lowImpactEnabled: Boolean,
		val prioritySet: Boolean,
		val affinitySet: Boolean,
		val idealCpuSet: Int,
		val usedAffinityMask: Long,
		val ecoQosSet: Boolean = false,
	)

	class ULongPtr(value: Long = 0L) : IntegerType(Native.POINTER_SIZE, value, true) {
		override fun toByte(): Byte = toLong().toByte()
		override fun toShort(): Short = toLong().toShort()
	}

	@Suppress("ktlint:standard:function-naming", "FunctionName")
	private interface Kernel32Sched : StdCallLibrary {
		fun GetCurrentThread(): Pointer
		fun GetCurrentProcess(): Pointer
		fun GetProcessAffinityMask(
			hProcess: Pointer,
			lpProcessAffinityMask: Pointer,
			lpSystemAffinityMask: Pointer,
		): Boolean

		fun GetLogicalProcessorInformationEx(
			relationshipType: Int,
			buffer: Pointer?,
			returnedLength: IntByReference,
		): Boolean

		fun SetThreadAffinityMask(
			hThread: Pointer,
			dwThreadAffinityMask: ULongPtr,
		): ULongPtr

		fun SetThreadPriority(
			hThread: Pointer,
			nPriority: Int,
		): Boolean

		fun GetThreadPriority(
			hThread: Pointer,
		): Int

		fun SetThreadIdealProcessor(
			hThread: Pointer,
			dwIdealProcessor: Int,
		): Int

		fun SetThreadInformation(
			hThread: Pointer,
			threadInformationClass: Int,
			threadInformation: Pointer,
			threadInformationSize: Int,
		): Boolean
	}

	@Volatile
	var lowImpactScheduling: Boolean = true
		private set

	val configGeneration = AtomicInteger(0)

	@Volatile
	var cachedPlan: PlacementPlan? = null
		private set

	@Volatile
	private var kernel32: Kernel32Sched? = null

	@Volatile
	private var k32LoadAttempted = false

	@Volatile
	private var loggedPlanOnce = false

	private val loggedEcoQosUnavailableOnce = AtomicBoolean(false)

	fun isWindows(): Boolean = (System.getProperty("os.name") ?: "").startsWith("Windows", ignoreCase = true)

	fun install() {
		IkThreadSchedulerHook.install { role, lowImpact ->
			if (lowImpactScheduling != lowImpact) {
				lowImpactScheduling = lowImpact
				configGeneration.incrementAndGet()
			}
			val mapped = when (role) {
				IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER -> ThreadRole.AUTO_HEADING_WORKER
				IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO -> ThreadRole.BACKGROUND_IO
				IkThreadSchedulerHook.ThreadRole.LATENCY_CRITICAL_SERVER -> ThreadRole.LATENCY_CRITICAL_SERVER
				IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER -> ThreadRole.CALIB_SOLVER
				IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER -> ThreadRole.BACKGROUND_SMOOTHER
			}
			applyToCurrentThread(mapped)
		}
	}

	fun setLowImpactEnabled(enabled: Boolean) {
		if (lowImpactScheduling != enabled) {
			lowImpactScheduling = enabled
			configGeneration.incrementAndGet()
			IkThreadSchedulerHook.setLowImpactEnabled(enabled)
			LogManager.info("[WindowsThreadScheduler] lowImpactScheduling set to $enabled")
		}
	}

	@Synchronized
	private fun ensureKernel32(): Kernel32Sched? {
		if (!isWindows()) return null
		if (k32LoadAttempted) return kernel32
		k32LoadAttempted = true
		return try {
			val k = Native.load("kernel32", Kernel32Sched::class.java)
			kernel32 = k
			k
		} catch (t: Throwable) {
			LogManager.warning("[WindowsThreadScheduler] JNA kernel32 unavailable (${t.message})")
			null
		}
	}

	@Synchronized
	fun getOrDiscoverPlan(forceRefresh: Boolean = false): PlacementPlan? {
		if (!forceRefresh && cachedPlan != null) return cachedPlan
		val k32 = ensureKernel32() ?: return null
		return try {
			val plan = discoverWindowsPlan(k32)
			cachedPlan = plan
			if (!loggedPlanOnce) {
				loggedPlanOnce = true
				val l3Desc = if (plan.l3Domains.isEmpty()) {
					"none"
				} else {
					plan.l3Domains.joinToString(",") { d ->
						"${d.sizeBytes / (1024 * 1024)}MB@0x${java.lang.Long.toHexString(d.logicalMask)}"
					}
				}
				LogManager.info(
					"[WindowsThreadScheduler] Topology: ${plan.physicalCoreCount}P/${plan.logicalCpuCount}L, " +
						"L3=[$l3Desc], hybrid=${plan.hasHybridEfficiency}, " +
						"bgMask=0x${java.lang.Long.toHexString(plan.backgroundAffinityMask)}, " +
						"vrServerIdealCpu=${plan.vrServerIdealLogicalCpu}",
				)
			}
			plan
		} catch (t: Throwable) {
			LogManager.warning("[WindowsThreadScheduler] Topology discovery failed: ${t.message}")
			null
		}
	}

	private fun discoverWindowsPlan(k32: Kernel32Sched): PlacementPlan {
		val hProc = k32.GetCurrentProcess()
		val ptrSize = Native.POINTER_SIZE
		val procMem = Memory(ptrSize.toLong())
		val sysMem = Memory(ptrSize.toLong())
		var procMask = 0L
		if (k32.GetProcessAffinityMask(hProc, procMem, sysMem)) {
			procMask = if (ptrSize == 8) procMem.getLong(0) else (procMem.getInt(0).toLong() and 0xFFFFFFFFL)
		}

		val cores = queryPhysicalCores(k32)
		val l3s = queryL3Domains(k32)
		return computePlacementPlan(cores, l3s, procMask)
	}

	private fun queryPhysicalCores(k32: Kernel32Sched): List<PhysicalCoreInfo> {
		val lenRef = IntByReference(0)
		k32.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, null, lenRef)
		val len = lenRef.value
		if (len <= 0) return emptyList()
		val buf = Memory(len.toLong())
		if (!k32.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf, lenRef)) {
			return emptyList()
		}
		val out = ArrayList<PhysicalCoreInfo>()
		var off = 0
		var idx = 0
		val validLen = lenRef.value
		while (off + 8 <= validLen) {
			val rel = buf.getInt(off.toLong())
			val size = buf.getInt(off.toLong() + 4)
			if (size <= 0 || off + size > validLen) break
			if (rel == RELATION_PROCESSOR_CORE && size >= 8 + 24 + Native.POINTER_SIZE + 8) {
				val effClass = buf.getByte(off.toLong() + 9).toInt() and 0xFF
				val groupCount = buf.getShort(off.toLong() + 30).toInt() and 0xFFFF
				if (groupCount >= 1) {
					val maskOff = off.toLong() + 32L
					val mask = if (Native.POINTER_SIZE == 8) {
						buf.getLong(maskOff)
					} else {
						buf.getInt(maskOff).toLong() and 0xFFFFFFFFL
					}
					val group = buf.getShort(maskOff + Native.POINTER_SIZE).toInt() and 0xFFFF
					if (group == 0 && mask != 0L) {
						val primary = java.lang.Long.numberOfTrailingZeros(mask)
						out.add(PhysicalCoreInfo(idx++, mask, primary, effClass))
					}
				}
			}
			off += size
		}
		return out
	}

	private fun queryL3Domains(k32: Kernel32Sched): List<L3CacheDomain> {
		val lenRef = IntByReference(0)
		k32.GetLogicalProcessorInformationEx(RELATION_CACHE, null, lenRef)
		val len = lenRef.value
		if (len <= 0) return emptyList()
		val buf = Memory(len.toLong())
		if (!k32.GetLogicalProcessorInformationEx(RELATION_CACHE, buf, lenRef)) {
			return emptyList()
		}
		val out = ArrayList<L3CacheDomain>()
		var off = 0
		val validLen = lenRef.value
		while (off + 8 <= validLen) {
			val rel = buf.getInt(off.toLong())
			val size = buf.getInt(off.toLong() + 4)
			if (size <= 0 || off + size > validLen) break
			// CACHE_RELATIONSHIP starts at off+8: Level(1), Assoc(1), Line(2), CacheSize(4), Type(4), Reserved(18), GroupCount(2) -> GroupMask at off+40
			if (rel == RELATION_CACHE && size >= 40 + Native.POINTER_SIZE + 8) {
				val level = buf.getByte(off.toLong() + 8).toInt() and 0xFF
				if (level == 3) {
					val cacheBytes = buf.getInt(off.toLong() + 12).toLong() and 0xFFFFFFFFL
					val mask = if (Native.POINTER_SIZE == 8) {
						buf.getLong(off.toLong() + 40L)
					} else {
						buf.getInt(off.toLong() + 40L).toLong() and 0xFFFFFFFFL
					}
					val group = buf.getShort(off.toLong() + 40L + Native.POINTER_SIZE).toInt() and 0xFFFF
					if (group == 0 && mask != 0L) {
						out.add(L3CacheDomain(cacheBytes, mask))
					}
				}
			}
			off += size
		}
		return out
	}

	/**
	 * Pure topology planner (exposed for deterministic unit testing across 4/8/16-core, X3D, and Intel hybrid layouts).
	 */
	fun computePlacementPlan(
		cores: List<PhysicalCoreInfo>,
		l3Domains: List<L3CacheDomain>,
		processAffinityMask: Long,
	): PlacementPlan {
		if (cores.isEmpty()) {
			val fallbackTotal = max(1, Runtime.getRuntime().availableProcessors())
			return PlacementPlan(
				physicalCoreCount = fallbackTotal,
				logicalCpuCount = fallbackTotal,
				processAffinityMask = processAffinityMask,
				backgroundAffinityMask = processAffinityMask,
				vrServerIdealLogicalCpu = if (fallbackTotal > 2) fallbackTotal - 1 else -1,
				hasHybridEfficiency = false,
				l3Domains = l3Domains,
			)
		}

		val sorted = cores.sortedBy { it.primaryLogicalCpu }
		val nCores = sorted.size
		var logicalTotal = 0
		var allCoresMask = 0L
		for (c in sorted) {
			logicalTotal += java.lang.Long.bitCount(c.logicalMask)
			allCoresMask = allCoresMask or c.logicalMask
		}
		val effProcessMask = if (processAffinityMask != 0L) processAffinityMask else allCoresMask

		val minEff = sorted.minOf { it.efficiencyClass }
		val maxEff = sorted.maxOf { it.efficiencyClass }
		val hasHybrid = maxEff > minEff

		val bgCount = when {
			nCores >= 8 -> max(2, nCores / 4)

			// 16-core -> 4 cores (8 threads); 8-core -> 2 cores (4 threads)
			nCores >= 4 -> 2

			// 4..7 cores -> last 2 cores
			nCores >= 2 -> 1

			// 2..3 cores -> last 1 core
			else -> 0
		}

		val bgCores: List<PhysicalCoreInfo> = if (bgCount <= 0) {
			emptyList()
		} else if (hasHybrid) {
			// Intel P/E hybrid: prefer lowest-efficiency-class (E-cores), highest-indexed first
			val lowEff = sorted.filter { it.efficiencyClass == minEff }
			if (lowEff.size >= bgCount) {
				lowEff.takeLast(bgCount)
			} else {
				sorted.takeLast(bgCount)
			}
		} else {
			// Check asymmetric L3 (e.g. AMD X3D CCD0 96MB V-Cache vs CCD1 32MB):
			// Always prefer the smaller-L3 (non-V-Cache) domain, and take highest-indexed cores within it
			val minL3 = if (l3Domains.size >= 2) l3Domains.minByOrNull { it.sizeBytes } else null
			val maxL3 = if (l3Domains.size >= 2) l3Domains.maxByOrNull { it.sizeBytes } else null
			if (minL3 != null && maxL3 != null && minL3.sizeBytes < maxL3.sizeBytes) {
				val nonVCache = sorted.filter { (it.logicalMask and minL3.logicalMask) != 0L }
				if (nonVCache.size >= bgCount) nonVCache.takeLast(bgCount) else sorted.takeLast(bgCount)
			} else {
				sorted.takeLast(bgCount)
			}
		}

		var rawBgMask = 0L
		for (c in bgCores) {
			rawBgMask = rawBgMask or c.logicalMask
		}
		val maskedBg = rawBgMask and effProcessMask
		val finalBgMask = if (maskedBg != 0L) maskedBg else effProcessMask

		// Soft ideal CPU for VRServer: pick a high non-Core-0 physical core NOT in bgCores (if >= 3 cores)
		val nonBgCores = sorted.filter { (it.logicalMask and rawBgMask) == 0L && (it.logicalMask and effProcessMask) != 0L }
		val idealCore = when {
			nCores <= 1 -> null

			// On asymmetric X3D (>= 8 cores) prefer a non-V-Cache core outside bgCores (e.g. core 11 on 16-core)
			l3Domains.size >= 2 && nonBgCores.isNotEmpty() -> {
				val minL3 = l3Domains.minByOrNull { it.sizeBytes }
				val maxL3 = l3Domains.maxByOrNull { it.sizeBytes }
				if (minL3 != null && maxL3 != null && minL3.sizeBytes < maxL3.sizeBytes) {
					nonBgCores.lastOrNull { (it.logicalMask and minL3.logicalMask) != 0L } ?: nonBgCores.last()
				} else {
					nonBgCores.last()
				}
			}

			nonBgCores.size >= 2 -> nonBgCores.last()

			else -> sorted.lastOrNull { (it.logicalMask and effProcessMask) != 0L && it.index != 0 }
		}
		val idealLogicalCpu = idealCore?.primaryLogicalCpu ?: -1

		return PlacementPlan(
			physicalCoreCount = nCores,
			logicalCpuCount = logicalTotal,
			processAffinityMask = effProcessMask,
			backgroundAffinityMask = finalBgMask,
			vrServerIdealLogicalCpu = idealLogicalCpu,
			hasHybridEfficiency = hasHybrid,
			l3Domains = l3Domains,
		)
	}

	/**
	 * Applies OS priority, affinity, or soft ideal-processor hint to the **calling thread** (`GetCurrentThread()`).
	 * Safe to call repeatedly when `lowImpactScheduling` changes; never throws on any OS or core count.
	 */
	fun applyToCurrentThread(role: ThreadRole): ApplyResult {
		val k32 = ensureKernel32()
			?: return ApplyResult(
				supported = false,
				applied = false,
				lowImpactEnabled = lowImpactScheduling,
				prioritySet = false,
				affinitySet = false,
				idealCpuSet = -1,
				usedAffinityMask = 0L,
			)
		val plan = getOrDiscoverPlan()
		val hThread = k32.GetCurrentThread()
		val enabled = lowImpactScheduling

		if (!enabled) {
			val prioOk = safeSetPriority(k32, hThread, THREAD_PRIORITY_NORMAL)
			val restoreMask = plan?.processAffinityMask ?: 0L
			val affOk = if (restoreMask != 0L && role != ThreadRole.LATENCY_CRITICAL_SERVER) {
				safeSetAffinity(k32, hThread, restoreMask)
			} else {
				true
			}
			if (role == ThreadRole.BACKGROUND_SMOOTHER || role == ThreadRole.CALIB_SOLVER) {
				safeSetThreadEcoQos(k32, hThread, enable = false)
			}
			return ApplyResult(
				supported = true,
				applied = prioOk && affOk,
				lowImpactEnabled = false,
				prioritySet = prioOk,
				affinitySet = affOk,
				idealCpuSet = -1,
				usedAffinityMask = restoreMask,
				ecoQosSet = false,
			)
		}

		return when (role) {
			ThreadRole.CALIB_SOLVER -> {
				val prioOk = safeSetPriority(k32, hThread, THREAD_PRIORITY_BELOW_NORMAL)
				val bgMask = plan?.backgroundAffinityMask ?: 0L
				val affOk = if (bgMask != 0L) safeSetAffinity(k32, hThread, bgMask) else true
				safeSetThreadEcoQos(k32, hThread, enable = false)
				ApplyResult(
					supported = true,
					applied = prioOk || affOk,
					lowImpactEnabled = true,
					prioritySet = prioOk,
					affinitySet = affOk,
					idealCpuSet = -1,
					usedAffinityMask = bgMask,
					ecoQosSet = false,
				)
			}

			ThreadRole.AUTO_HEADING_WORKER -> {
				val prioOk = safeSetPriority(k32, hThread, THREAD_PRIORITY_IDLE)
				val bgMask = plan?.backgroundAffinityMask ?: 0L
				val affOk = if (bgMask != 0L) safeSetAffinity(k32, hThread, bgMask) else true
				ApplyResult(
					supported = true,
					applied = prioOk || affOk,
					lowImpactEnabled = true,
					prioritySet = prioOk,
					affinitySet = affOk,
					idealCpuSet = -1,
					usedAffinityMask = bgMask,
				)
			}

			ThreadRole.BACKGROUND_SMOOTHER -> {
				// One-shot EcoQoS (ThreadPowerThrottling) + THREAD_PRIORITY_IDLE (-15) +
				// E-core / non-V-Cache background affinity. Never uses JOB_OBJECT_CPU_RATE_CONTROL
				// or THREAD_MODE_BACKGROUND_BEGIN.
				val prioOk = safeSetPriority(k32, hThread, THREAD_PRIORITY_IDLE)
				val bgMask = plan?.backgroundAffinityMask ?: 0L
				val affOk = if (bgMask != 0L) safeSetAffinity(k32, hThread, bgMask) else true
				val ecoOk = safeSetThreadEcoQos(k32, hThread, enable = true)
				ApplyResult(
					supported = true,
					applied = prioOk || affOk || ecoOk,
					lowImpactEnabled = true,
					prioritySet = prioOk,
					affinitySet = affOk,
					idealCpuSet = -1,
					usedAffinityMask = bgMask,
					ecoQosSet = ecoOk,
				)
			}

			ThreadRole.BACKGROUND_IO -> {
				val prioOk = safeSetPriority(k32, hThread, THREAD_PRIORITY_BELOW_NORMAL)
				val bgMask = plan?.backgroundAffinityMask ?: 0L
				val affOk = if (bgMask != 0L) safeSetAffinity(k32, hThread, bgMask) else true
				ApplyResult(
					supported = true,
					applied = prioOk || affOk,
					lowImpactEnabled = true,
					prioritySet = prioOk,
					affinitySet = affOk,
					idealCpuSet = -1,
					usedAffinityMask = bgMask,
				)
			}

			ThreadRole.LATENCY_CRITICAL_SERVER -> {
				// Soft ideal-processor hint ONLY (never hard-pin VRServer to 1 core so it can never starve!)
				val idealCpu = plan?.vrServerIdealLogicalCpu ?: -1
				val idealOk = if (idealCpu in 0 until min(64, plan?.logicalCpuCount ?: 64)) {
					try {
						k32.SetThreadIdealProcessor(hThread, idealCpu) != -1
					} catch (_: Throwable) {
						false
					}
				} else {
					false
				}
				ApplyResult(
					supported = true,
					applied = idealOk,
					lowImpactEnabled = true,
					prioritySet = false,
					affinitySet = false,
					idealCpuSet = if (idealOk) idealCpu else -1,
					usedAffinityMask = 0L,
				)
			}
		}
	}

	internal fun getCurrentThreadPriorityOrNull(): Int? {
		val k32 = ensureKernel32() ?: return null
		return try {
			k32.GetThreadPriority(k32.GetCurrentThread())
		} catch (_: Throwable) {
			null
		}
	}

	private fun safeSetPriority(k32: Kernel32Sched, hThread: Pointer, prio: Int): Boolean = try {
		k32.SetThreadPriority(hThread, prio)
	} catch (_: Throwable) {
		false
	}

	private fun safeSetAffinity(k32: Kernel32Sched, hThread: Pointer, mask: Long): Boolean {
		if (mask == 0L) return false
		return try {
			k32.SetThreadAffinityMask(hThread, ULongPtr(mask)).toLong() != 0L
		} catch (_: Throwable) {
			false
		}
	}

	private fun safeSetThreadEcoQos(k32: Kernel32Sched, hThread: Pointer, enable: Boolean): Boolean = try {
		val st = ThreadPowerThrottlingState()
		st.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION
		st.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED
		st.StateMask = if (enable) THREAD_POWER_THROTTLING_EXECUTION_SPEED else 0
		st.write()
		val ok = k32.SetThreadInformation(hThread, THREAD_POWER_THROTTLING_CLASS, st.pointer, st.size())
		if (!ok && enable && loggedEcoQosUnavailableOnce.compareAndSet(false, true)) {
			LogManager.info(
				"[WindowsThreadScheduler] Thread EcoQoS unavailable on this Windows build; continuing with priority/affinity only",
			)
		}
		ok
	} catch (t: Throwable) {
		if (enable && loggedEcoQosUnavailableOnce.compareAndSet(false, true)) {
			LogManager.info("[WindowsThreadScheduler] Thread EcoQoS skipped (${t.message})")
		}
		false
	}
}

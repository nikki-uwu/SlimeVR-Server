package dev.slimevr.desktop

import dev.slimevr.desktop.platform.linux.LinuxThreadScheduler
import dev.slimevr.desktop.platform.windows.WindowsThreadScheduler
import dev.slimevr.tracking.processor.ik.CooperativePacer
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.cos
import kotlin.math.sin

class WindowsEcoQosSchedulerTest {

	private fun runSmallGramWorkload(frames: Int, pacer: CooperativePacer?): Double {
		var acc0 = 0.0
		var acc1 = 0.0
		var acc2 = 0.0
		pacer?.beginPass(1L)
		try {
			for (f in 0 until frames) {
				val t = f * 0.02
				for (e in 0 until 8) {
					val a = sin(t + 0.3 * e)
					val b = cos(t * 1.1 + 0.5 * e)
					val c = a * b + 0.25 * (a - b)
					acc0 += a * a + c * b
					acc1 += b * b - c * a
					acc2 += c * c + 0.1 * a
				}
				if (pacer != null && pacer.maybeYield(1L)) {
					break
				}
			}
			return acc0 + acc1 + acc2
		} finally {
			pacer?.endPass()
		}
	}

	@Test
	fun testThreadPowerThrottlingStateStructLayout() {
		val st = WindowsThreadScheduler.ThreadPowerThrottlingState()
		assertEquals(12, st.size(), "THREAD_POWER_THROTTLING_STATE must be exactly 12 bytes")
		assertEquals(1, st.Version)
		assertEquals(1, st.ControlMask)
		assertEquals(1, st.StateMask)
		assertEquals(3, WindowsThreadScheduler.THREAD_POWER_THROTTLING_CLASS)
		assertEquals(-15, WindowsThreadScheduler.THREAD_PRIORITY_IDLE)
	}

	@Test
	fun testWindowsBackgroundSmootherEcoQosIdleAndCooperativePacerNoStarvation() {
		if (!WindowsThreadScheduler.isWindows()) return

		// Never mutate the JUnit runner thread; record its OS priority before and after to verify isolation.
		val runnerPrioBefore = WindowsThreadScheduler.getCurrentThreadPriorityOrNull()
		val refChecksum = runSmallGramWorkload(frames = 20_000, pacer = null)

		val applyRef = AtomicReference<WindowsThreadScheduler.ApplyResult?>(null)
		val workerPrioRef = AtomicReference<Int?>(null)
		val checksumRef = AtomicReference<Double?>(null)
		val wallMsRef = AtomicReference<Double?>(null)
		val slicesRef = AtomicReference<Long>(0L)
		val yieldsRef = AtomicReference<Long>(0L)
		val maxSliceMsRef = AtomicReference<Double>(0.0)
		val dutyPctRef = AtomicReference<Double>(0.0)
		val errorRef = AtomicReference<Throwable?>(null)

		val worker = Thread(
			{
				try {
					val res = WindowsThreadScheduler.applyToCurrentThread(
						WindowsThreadScheduler.ThreadRole.BACKGROUND_SMOOTHER,
					)
					applyRef.set(res)
					workerPrioRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())

					val pacer = CooperativePacer(
						budgetNs = CooperativePacer.DEFAULT_BUDGET_NS,
						parkNs = CooperativePacer.DEFAULT_PARK_NS,
						checkStride = CooperativePacer.DEFAULT_CHECK_STRIDE,
					)
					val t0 = System.nanoTime()
					val checksum = runSmallGramWorkload(frames = 20_000, pacer = pacer)
					val wallMs = (System.nanoTime() - t0) * 1e-6

					checksumRef.set(checksum)
					wallMsRef.set(wallMs)
					slicesRef.set(pacer.slices)
					yieldsRef.set(pacer.yieldCount)
					maxSliceMsRef.set(pacer.maxSliceNs * 1e-6)
					dutyPctRef.set(pacer.dutyCycle() * 100.0)
				} catch (t: Throwable) {
					errorRef.set(t)
				}
			},
			"WindowsEcoQoS-Smoother-Test",
		).apply { isDaemon = true }

		worker.start()
		worker.join(10_000L)
		assertFalse(worker.isAlive, "EcoQoS + IDLE worker thread starved or hung beyond 10 s")
		assertEquals(null, errorRef.get(), "Unexpected worker error: ${errorRef.get()}")

		val res = applyRef.get()
		assertNotNull(res)
		assertTrue(res!!.supported, "WindowsThreadScheduler must report supported=true on Windows")
		assertTrue(res.applied, "BACKGROUND_SMOOTHER policy must apply on Windows")
		assertTrue(res.prioritySet, "THREAD_PRIORITY_IDLE must apply on Windows")
		assertEquals(
			WindowsThreadScheduler.THREAD_PRIORITY_IDLE,
			workerPrioRef.get(),
			"Dedicated smoother worker must run at THREAD_PRIORITY_IDLE (-15)",
		)
		assertTrue(res.affinitySet, "Background affinity mask must apply on Windows")
		assertTrue(res.usedAffinityMask != 0L, "Background affinity mask must be non-zero")
		assertTrue(res.ecoQosSet, "SetThreadInformation(ThreadPowerThrottling) EcoQoS must succeed on Windows 10/11")

		val wallMs = wallMsRef.get()!!
		println(
			"[WindowsEcoQosSchedulerTest] Windows BACKGROUND_SMOOTHER: " +
				"ecoQos=${res.ecoQosSet}, prio=${workerPrioRef.get()}, " +
				"bgMask=0x${java.lang.Long.toHexString(res.usedAffinityMask)}, " +
				"wall=${"%.1f".format(wallMs)} ms, slices=${slicesRef.get()}, yields=${yieldsRef.get()}, " +
				"maxSlice=${"%.3f".format(maxSliceMsRef.get())} ms, duty=${"%.2f".format(dutyPctRef.get())}%",
		)

		assertTrue(wallMs < 5_000.0, "EcoQoS + IDLE paced workload should complete responsively without starvation (took $wallMs ms)")
		assertTrue(slicesRef.get() >= 2L, "Expected multiple cooperative slices on EcoQoS+IDLE thread, got ${slicesRef.get()}")
		assertTrue(yieldsRef.get() >= 1L, "Expected >= 1 cooperative park on EcoQoS+IDLE thread, got ${yieldsRef.get()}")
		assertTrue(dutyPctRef.get() < 25.0, "Expected low flat-load duty cycle < 25%, got ${dutyPctRef.get()}%")
		assertEquals(
			java.lang.Double.doubleToRawLongBits(refChecksum),
			java.lang.Double.doubleToRawLongBits(checksumRef.get()!!),
			"Paced EcoQoS execution must match un-sliced checksum bit-identically",
		)

		// Verify JUnit runner thread remained untouched
		val runnerPrioAfter = WindowsThreadScheduler.getCurrentThreadPriorityOrNull()
		assertEquals(runnerPrioBefore, runnerPrioAfter, "JUnit runner thread priority must never be mutated")
	}

	@Test
	fun testWindowsBackgroundSmootherLowImpactDisableRestoresNormalPriorityOnDedicatedThread() {
		if (!WindowsThreadScheduler.isWindows()) return

		val runnerPrioBefore = WindowsThreadScheduler.getCurrentThreadPriorityOrNull()
		val enabledResRef = AtomicReference<WindowsThreadScheduler.ApplyResult?>(null)
		val disabledResRef = AtomicReference<WindowsThreadScheduler.ApplyResult?>(null)
		val prioAfterDisableRef = AtomicReference<Int?>(null)
		val errorRef = AtomicReference<Throwable?>(null)

		try {
			val worker = Thread(
				{
					try {
						WindowsThreadScheduler.setLowImpactEnabled(true)
						enabledResRef.set(
							WindowsThreadScheduler.applyToCurrentThread(
								WindowsThreadScheduler.ThreadRole.BACKGROUND_SMOOTHER,
							),
						)
						WindowsThreadScheduler.setLowImpactEnabled(false)
						disabledResRef.set(
							WindowsThreadScheduler.applyToCurrentThread(
								WindowsThreadScheduler.ThreadRole.BACKGROUND_SMOOTHER,
							),
						)
						prioAfterDisableRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
					} catch (t: Throwable) {
						errorRef.set(t)
					}
				},
				"WindowsEcoQoS-Toggle-Test",
			).apply { isDaemon = true }
			worker.start()
			worker.join(5_000L)
			assertFalse(worker.isAlive)
		} finally {
			WindowsThreadScheduler.setLowImpactEnabled(true)
		}

		assertEquals(null, errorRef.get())
		assertTrue(enabledResRef.get()!!.ecoQosSet)
		assertFalse(disabledResRef.get()!!.ecoQosSet)
		assertTrue(disabledResRef.get()!!.applied)
		assertEquals(WindowsThreadScheduler.THREAD_PRIORITY_NORMAL, prioAfterDisableRef.get())
		assertEquals(runnerPrioBefore, WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
	}

	@Test
	fun testIkThreadSchedulerHookDispatchesBackgroundSmootherOnDedicatedThread() {
		if (!WindowsThreadScheduler.isWindows()) return

		val runnerPrioBefore = WindowsThreadScheduler.getCurrentThreadPriorityOrNull()
		WindowsThreadScheduler.install()

		val workerPrioRef = AtomicReference<Int?>(null)
		val errorRef = AtomicReference<Throwable?>(null)
		val worker = Thread(
			{
				try {
					IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
					workerPrioRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
				} catch (t: Throwable) {
					errorRef.set(t)
				}
			},
			"WindowsEcoQoS-Hook-Test",
		).apply { isDaemon = true }
		worker.start()
		worker.join(5_000L)
		assertFalse(worker.isAlive)
		assertEquals(null, errorRef.get())
		assertEquals(WindowsThreadScheduler.THREAD_PRIORITY_IDLE, workerPrioRef.get())
		assertEquals(runnerPrioBefore, WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
	}

	@Test
	fun testWindowsCalibSolverUsesBelowNormalNonEcoQosAndBgAffinityOnDedicatedThread() {
		if (!WindowsThreadScheduler.isWindows()) return

		val runnerPrioBefore = WindowsThreadScheduler.getCurrentThreadPriorityOrNull()
		WindowsThreadScheduler.install()

		val hookPrioRef = AtomicReference<Int?>(null)
		val directResRef = AtomicReference<WindowsThreadScheduler.ApplyResult?>(null)
		val directPrioRef = AtomicReference<Int?>(null)
		val disabledResRef = AtomicReference<WindowsThreadScheduler.ApplyResult?>(null)
		val disabledPrioRef = AtomicReference<Int?>(null)
		val errorRef = AtomicReference<Throwable?>(null)

		try {
			val worker = Thread(
				{
					try {
						WindowsThreadScheduler.setLowImpactEnabled(true)
						IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER)
						hookPrioRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())

						val res = WindowsThreadScheduler.applyToCurrentThread(
							WindowsThreadScheduler.ThreadRole.CALIB_SOLVER,
						)
						directResRef.set(res)
						directPrioRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())

						WindowsThreadScheduler.setLowImpactEnabled(false)
						disabledResRef.set(
							WindowsThreadScheduler.applyToCurrentThread(
								WindowsThreadScheduler.ThreadRole.CALIB_SOLVER,
							),
						)
						disabledPrioRef.set(WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
					} catch (t: Throwable) {
						errorRef.set(t)
					}
				},
				"WindowsCalibSolver-Sched-Test",
			).apply { isDaemon = true }
			worker.start()
			worker.join(5_000L)
			assertFalse(worker.isAlive, "CALIB_SOLVER scheduler test worker hung")
		} finally {
			WindowsThreadScheduler.setLowImpactEnabled(true)
		}

		assertEquals(null, errorRef.get(), "Unexpected worker error: ${errorRef.get()}")
		assertEquals(
			WindowsThreadScheduler.THREAD_PRIORITY_BELOW_NORMAL,
			hookPrioRef.get(),
			"Hook-dispatched CALIB_SOLVER must run at THREAD_PRIORITY_BELOW_NORMAL (-1)",
		)
		val res = directResRef.get()!!
		assertTrue(res.supported)
		assertTrue(res.applied)
		assertTrue(res.prioritySet)
		assertTrue(res.affinitySet)
		assertTrue(res.usedAffinityMask != 0L)
		val expectedBgMask = WindowsThreadScheduler.cachedPlan?.backgroundAffinityMask ?: 0L
		if (expectedBgMask != 0L) {
			assertEquals(
				expectedBgMask,
				res.usedAffinityMask,
				"CALIB_SOLVER must apply the cached background affinity mask",
			)
		}
		assertFalse(res.ecoQosSet, "CALIB_SOLVER must NOT activate Windows EcoQoS")
		assertEquals(WindowsThreadScheduler.THREAD_PRIORITY_BELOW_NORMAL, directPrioRef.get())

		val disabledRes = disabledResRef.get()!!
		assertTrue(disabledRes.applied)
		assertFalse(disabledRes.ecoQosSet)
		val expectedProcMask = WindowsThreadScheduler.cachedPlan?.processAffinityMask ?: 0L
		if (expectedProcMask != 0L) {
			assertTrue(disabledRes.affinitySet, "Disabling low-impact mode must restore process affinity")
			assertEquals(
				expectedProcMask,
				disabledRes.usedAffinityMask,
				"Disabling low-impact mode must restore the full process affinity mask",
			)
		}
		assertEquals(WindowsThreadScheduler.THREAD_PRIORITY_NORMAL, disabledPrioRef.get())
		assertEquals(runnerPrioBefore, WindowsThreadScheduler.getCurrentThreadPriorityOrNull())
	}

	@Test
	fun testLinuxThreadSchedulerLayoutFallbackAndNonLinuxSafety() {
		val param = LinuxThreadScheduler.SchedParam()
		assertEquals(4, param.size(), "Linux struct sched_param must be 4 bytes")
		assertEquals(0, param.sched_priority)
		assertEquals(5, LinuxThreadScheduler.SCHED_IDLE)
		assertEquals(0, LinuxThreadScheduler.SCHED_OTHER)
		assertEquals(0, LinuxThreadScheduler.PRIO_PROCESS)
		assertEquals(19, LinuxThreadScheduler.NICE_LOWEST)

		if (!LinuxThreadScheduler.isLinux()) {
			val noOp = LinuxThreadScheduler.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
			assertFalse(noOp.supported, "LinuxThreadScheduler must safely report unsupported on non-Linux hosts")
			assertFalse(noOp.applied)
			assertFalse(noOp.schedIdleSet)
			assertFalse(noOp.niceFallbackSet)
		}

		// Case 1: sched_setscheduler(0, SCHED_IDLE, {0}) succeeds -> no setpriority fallback needed
		var schedCalls = 0
		var lastPid = -1
		var lastPolicy = -1
		var lastSchedPrio = -1
		var niceCalls = 0
		val mockSuccess = object : LinuxThreadScheduler.LibCSched {
			override fun sched_setscheduler(pid: Int, policy: Int, param: LinuxThreadScheduler.SchedParam): Int {
				schedCalls++
				lastPid = pid
				lastPolicy = policy
				lastSchedPrio = param.sched_priority
				return 0
			}

			override fun setpriority(which: Int, who: Int, prio: Int): Int {
				niceCalls++
				return 0
			}
		}
		val resIdle = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER,
			lowImpact = true,
			lib = mockSuccess,
		)
		assertTrue(resIdle.supported)
		assertTrue(resIdle.applied)
		assertTrue(resIdle.schedIdleSet)
		assertFalse(resIdle.niceFallbackSet)
		assertEquals(1, schedCalls)
		assertEquals(0, lastPid)
		assertEquals(LinuxThreadScheduler.SCHED_IDLE, lastPolicy)
		assertEquals(0, lastSchedPrio)
		assertEquals(0, niceCalls)

		// Case 2: sched_setscheduler fails (-1 / EPERM) -> falls back to setpriority(PRIO_PROCESS, 0, 19)
		var fbWhich = -1
		var fbWho = -1
		var fbPrio = -1
		val mockFallback = object : LinuxThreadScheduler.LibCSched {
			override fun sched_setscheduler(pid: Int, policy: Int, param: LinuxThreadScheduler.SchedParam): Int = -1

			override fun setpriority(which: Int, who: Int, prio: Int): Int {
				fbWhich = which
				fbWho = who
				fbPrio = prio
				return 0
			}
		}
		val resFallback = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER,
			lowImpact = true,
			lib = mockFallback,
		)
		assertTrue(resFallback.supported)
		assertTrue(resFallback.applied)
		assertFalse(resFallback.schedIdleSet)
		assertTrue(resFallback.niceFallbackSet)
		assertEquals(LinuxThreadScheduler.PRIO_PROCESS, fbWhich)
		assertEquals(0, fbWho)
		assertEquals(LinuxThreadScheduler.NICE_LOWEST, fbPrio)

		// Case 3: Both syscalls fail or throw -> gracefully returns applied=false without crashing
		val mockFail = object : LinuxThreadScheduler.LibCSched {
			override fun sched_setscheduler(pid: Int, policy: Int, param: LinuxThreadScheduler.SchedParam): Int = throw UnsatisfiedLinkError("simulated restricted libc")

			override fun setpriority(which: Int, who: Int, prio: Int): Int = -1
		}
		val resFail = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER,
			lowImpact = true,
			lib = mockFail,
		)
		assertTrue(resFail.supported)
		assertFalse(resFail.applied)
		assertFalse(resFail.schedIdleSet)
		assertFalse(resFail.niceFallbackSet)

		// Case 4: lowImpact=false restores SCHED_OTHER cleanly
		val resRestore = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER,
			lowImpact = false,
			lib = mockSuccess,
		)
		assertTrue(resRestore.applied)
		assertTrue(resRestore.schedOtherRestored)
		assertEquals(LinuxThreadScheduler.SCHED_OTHER, lastPolicy)

		// Case 5: AUTO_HEADING_WORKER also receives SCHED_IDLE + nice(19) fallback + SCHED_OTHER restore on Linux
		val resAhIdle = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER,
			lowImpact = true,
			lib = mockSuccess,
		)
		assertTrue(resAhIdle.supported)
		assertTrue(resAhIdle.applied)
		assertTrue(resAhIdle.schedIdleSet)
		assertFalse(resAhIdle.niceFallbackSet)
		assertEquals(LinuxThreadScheduler.SCHED_IDLE, lastPolicy)

		val resAhFallback = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER,
			lowImpact = true,
			lib = mockFallback,
		)
		assertTrue(resAhFallback.supported)
		assertTrue(resAhFallback.applied)
		assertFalse(resAhFallback.schedIdleSet)
		assertTrue(resAhFallback.niceFallbackSet)
		assertEquals(LinuxThreadScheduler.NICE_LOWEST, fbPrio)

		val resAhRestore = LinuxThreadScheduler.applyWithLibC(
			IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER,
			lowImpact = false,
			lib = mockSuccess,
		)
		assertTrue(resAhRestore.applied)
		assertTrue(resAhRestore.schedOtherRestored)
		assertEquals(LinuxThreadScheduler.SCHED_OTHER, lastPolicy)

		// Case 6: Other roles (incl. CALIB_SOLVER) remain safe no-ops without SCHED_IDLE or nice(19)
		val schedBeforeOther = schedCalls
		val niceBeforeOther = niceCalls
		for (otherRole in listOf(
			IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER,
			IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO,
			IkThreadSchedulerHook.ThreadRole.LATENCY_CRITICAL_SERVER,
		)) {
			val r = LinuxThreadScheduler.applyWithLibC(otherRole, lowImpact = true, lib = mockSuccess)
			assertTrue(r.supported)
			assertFalse(r.applied)
			assertFalse(r.schedIdleSet)
			assertFalse(r.niceFallbackSet)
		}
		assertEquals(schedBeforeOther, schedCalls)
		assertEquals(niceBeforeOther, niceCalls)
	}
}

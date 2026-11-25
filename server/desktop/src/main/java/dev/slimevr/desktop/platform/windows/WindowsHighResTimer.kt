package dev.slimevr.desktop.platform.windows

import com.sun.jna.Native
import com.sun.jna.Pointer
import com.sun.jna.Structure
import com.sun.jna.ptr.IntByReference
import com.sun.jna.win32.StdCallLibrary
import io.eiren.util.logging.LogManager
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Unlocks true high-resolution (<= 1 ms) sleep timing on Windows 10/11 - including when
 * `java.exe` runs as a windowless background child of Electron (`slimevr.exe`):
 *   1. Opts out of Windows 11 `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` (0x4) and
 *      `PROCESS_POWER_THROTTLING_EXECUTION_SPEED` (0x1) via `kernel32.SetProcessInformation`,
 *      preventing Windows 11 from coalescing background `Thread.sleep(1)` back to 15.625 ms.
 *   2. Requests 0.5 ms / 1.0 ms timer resolution via `ntdll.NtSetTimerResolution(5000, true)`
 *      and `winmm.timeBeginPeriod(1)`.
 *   3. Logs live `NtQueryTimerResolution` (min/max/current in ms) and restores cleanly on exit.
 */
object WindowsHighResTimer {
	private const val TIMERR_NOERROR = 0
	private const val PROCESS_POWER_THROTTLING_CLASS = 4
	private const val PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
	private const val PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
	private const val PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
	private const val DESIRED_NT_RES_100NS = 5000 // 0.5 ms

	private val enabled = AtomicBoolean(false)

	@Structure.FieldOrder("Version", "ControlMask", "StateMask")
	class ProcessPowerThrottlingState : Structure() {
		@JvmField var Version: Int = PROCESS_POWER_THROTTLING_CURRENT_VERSION

		@JvmField var ControlMask: Int = 0

		@JvmField var StateMask: Int = 0
	}

	@Suppress("ktlint:standard:function-naming", "FunctionName")
	private interface Kernel32Ext : StdCallLibrary {
		fun GetCurrentProcess(): Pointer
		fun SetProcessInformation(
			hProcess: Pointer,
			processInformationClass: Int,
			processInformation: Pointer,
			processInformationSize: Int,
		): Boolean
	}

	private interface WinMM : StdCallLibrary {
		fun timeBeginPeriod(uPeriod: Int): Int
		fun timeEndPeriod(uPeriod: Int): Int
	}

	@Suppress("ktlint:standard:function-naming", "FunctionName")
	private interface NtDll : StdCallLibrary {
		fun NtQueryTimerResolution(
			minResolution: IntByReference,
			maxResolution: IntByReference,
			currentResolution: IntByReference,
		): Int

		fun NtSetTimerResolution(
			desiredResolution: Int,
			setResolution: Boolean,
			currentResolution: IntByReference,
		): Int
	}

	@Volatile
	private var winmm: WinMM? = null

	@Volatile
	private var ntdll: NtDll? = null

	@Volatile
	private var winmmActive = false

	@Volatile
	private var ntActive = false

	fun enable(): Boolean {
		val osName = System.getProperty("os.name") ?: ""
		if (!osName.startsWith("Windows", ignoreCase = true)) return false
		if (!enabled.compareAndSet(false, true)) return true

		var throttleCleared = false
		try {
			val k32 = Native.load("kernel32", Kernel32Ext::class.java)
			val hProc = k32.GetCurrentProcess()
			val st = ProcessPowerThrottlingState()
			st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION
			st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED or PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
			st.StateMask = 0 // Explicitly disable both EcoQoS and IgnoreTimerResolution
			st.write()
			throttleCleared = k32.SetProcessInformation(hProc, PROCESS_POWER_THROTTLING_CLASS, st.pointer, st.size())
			if (!throttleCleared) {
				// Fallback for older Windows 10 builds that only recognize EXECUTION_SPEED (0x1)
				st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED
				st.StateMask = 0
				st.write()
				throttleCleared = k32.SetProcessInformation(hProc, PROCESS_POWER_THROTTLING_CLASS, st.pointer, st.size())
			}
		} catch (t: Throwable) {
			LogManager.warning("[HighResTimer] SetProcessInformation(PowerThrottling) skipped: ${t.message}")
		}

		try {
			val lib = Native.load("winmm", WinMM::class.java)
			if (lib.timeBeginPeriod(1) == TIMERR_NOERROR) {
				winmm = lib
				winmmActive = true
			}
		} catch (t: Throwable) {
			LogManager.warning("[HighResTimer] winmm.timeBeginPeriod(1) failed: ${t.message}")
		}

		var resSummary = "unknown"
		try {
			val nt = Native.load("ntdll", NtDll::class.java)
			ntdll = nt
			val curRef = IntByReference()
			if (nt.NtSetTimerResolution(DESIRED_NT_RES_100NS, true, curRef) == 0) {
				ntActive = true
			}
			val minRef = IntByReference()
			val maxRef = IntByReference()
			val qCurRef = IntByReference()
			if (nt.NtQueryTimerResolution(minRef, maxRef, qCurRef) == 0) {
				resSummary = "current=%.3f ms (min=%.3f ms, max=%.3f ms)".format(
					qCurRef.value / 10000.0,
					maxRef.value / 10000.0,
					minRef.value / 10000.0,
				)
			}
		} catch (t: Throwable) {
			LogManager.warning("[HighResTimer] ntdll.NtSetTimerResolution failed: ${t.message}")
		}

		if (winmmActive || ntActive) {
			try {
				Runtime.getRuntime().addShutdownHook(
					Thread({ disable() }, "WindowsHighResTimer-Cleanup"),
				)
			} catch (_: IllegalStateException) {
			}
			LogManager.info(
				"[HighResTimer] Windows 1 ms timer enabled (powerThrottlingCleared=$throttleCleared, winmm=$winmmActive, nt=$ntActive, $resSummary)",
			)
			return true
		}

		enabled.set(false)
		return false
	}

	fun disable() {
		if (enabled.compareAndSet(true, false)) {
			if (ntActive) {
				ntActive = false
				try {
					ntdll?.NtSetTimerResolution(DESIRED_NT_RES_100NS, false, IntByReference())
				} catch (_: Throwable) {
				}
			}
			if (winmmActive) {
				winmmActive = false
				try {
					winmm?.timeEndPeriod(1)
				} catch (_: Throwable) {
				}
			}
		}
	}
}

package dev.slimevr.tracking.processor.skeleton

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.udp.BoardType
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.io.BufferedOutputStream
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.FileWriter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Paths
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.LockSupport
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Full-Rate (~200 Hz) Zero-GC Incoming-Data Binary Recorder + Offline Replay Tap.
 *
 * Captures every incoming tracker & native HMD/controller packet arrival directly from
 * `HumanSkeleton.updatePose()` with ZERO heap allocation and ZERO disk I/O on the
 * 1000 Hz `VRServer` thread:
 *   - Pre-allocated pool of 512 little-endian 884-byte `ByteBuffer`s shared between sinks.
 *   - Single background daemon thread (`HighRateRecorder-IO`) streams records concurrently to
 *     independent manual (`rec_...`) and calibration (`autocalib_...`) sinks with 2 s flushes.
 *   - Event-driven capture: emits whenever ANY tracked IMU or native device has a new
 *     `Tracker.lastDataTickNs`, throttled only to a 5 ms (200 Hz) minimum interval so
 *     staggered packets across 9 trackers never produce duplicate 1000 Hz bloat (~9.3 MB/min).
 */
class HighRateRecorder(
	private val skeleton: HumanSkeleton,
	val outputDir: File = resolveOutputDirForSkeleton(skeleton),
	autoWatchTrigger: Boolean = (skeleton.humanPoseManager.server != null),
) {
	data class CalibRecordingInfo(val path: String, val fileName: String, val bytes: Long)

	// A frame is packed once. Both sinks may own it until their independent writes finish.
	private class Frame {
		val bytes = ByteBuffer.allocate(RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN)
		val readers = AtomicInteger()
	}

	private class RecordingSink {
		val frames = ArrayBlockingQueue<Frame>(POOL_SIZE)
		val resets = ConcurrentLinkedQueue<String>()
		var failed = false

		@Volatile
		var active: Boolean = false

		@Volatile
		var binFile: File? = null

		@Volatile
		var metaFile: File? = null

		@Volatile
		var resetsFile: File? = null

		@Volatile
		var lastCompletedFileName: String? = null

		@Volatile
		var framesWritten: Long = 0L

		@Volatile
		var startNs: Long = 0L

		var binOut: BufferedOutputStream? = null
		var resetsOut: BufferedWriter? = null
		var startWallMs: Long = 0L
		var startDroppedFrames: Int = 0
		var lastFlushNs: Long = 0L

		@Volatile
		var nativeEverConnMask: Int = 0

		@Volatile
		var nativeEverHasPosMask: Int = 0

		@Volatile
		var nativeModel0: String = ""

		@Volatile
		var nativeModel1: String = ""

		@Volatile
		var nativeModel2: String = ""

		fun getNativeModel(slot: Int): String = when (slot) {
			0 -> nativeModel0
			1 -> nativeModel1
			2 -> nativeModel2
			else -> ""
		}

		fun setNativeModelIfEmpty(slot: Int, model: String) {
			if (model.isEmpty()) return
			when (slot) {
				0 -> if (nativeModel0.isEmpty()) nativeModel0 = model
				1 -> if (nativeModel1.isEmpty()) nativeModel1 = model
				2 -> if (nativeModel2.isEmpty()) nativeModel2 = model
			}
		}
	}

	companion object {
		const val MAGIC = "SLIMEHR2"
		const val FORMAT_VERSION = 2
		const val RECORDER_VERSION = "SHARK-HRR-v1"
		const val HEADER_BYTES = 32
		const val RECORD_BYTES = 884
		const val N_NATIVE = 3
		const val N_IMU = 9
		const val N_OUT_JOINTS = 7

		private const val POOL_SIZE = 512
		private const val IO_BUF_BYTES = 65536
		private const val TRIGGER_POLL_MS = 250L
		private const val FLUSH_INTERVAL_NS = 2_000_000_000L
		private const val SHUTDOWN_JOIN_TIMEOUT_MS = 2_000L
		private const val SHUTDOWN_JOIN_TIMEOUT_NS = SHUTDOWN_JOIN_TIMEOUT_MS * 1_000_000L

		/** Minimum spacing between emitted binary frames (3 ms so 4 ms VRServer cadence stays ~200 Hz). */
		const val MIN_EMIT_INTERVAL_NS = 3_000_000L

		/** Heartbeat fallback if sensors are momentarily quiet (40 ms = 25 Hz). */
		const val MAX_IDLE_INTERVAL_NS = 40_000_000L

		const val ENV_RECORDER_DIR = "SLIMEVR_RECORDER_DIR"
		val DEFAULT_OUTPUT_DIR = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate")

		private val SEMVER_REGEX = Regex("^v?(\\d+\\.\\d+\\.\\d+)$")
		private val RESET_SOURCE_ALLOWLIST = setOf("WebSocketAPI", "TapDetection", "ContinuousAutoMount", "PhysicsProportionsV2", "ClearMounting", "TrackerServer", "Keybinding", "WebSocketVRBridge", "ProtobufBridge", "HmdRecenterGuard")
		private val RESET_TYPE_ALLOWLIST = setOf("full", "yaw", "mounting", "recenter_shift")
		private val FILTER_TYPE_ALLOWLIST = setOf("none", "smoothing", "prediction", "unknown")

		/** Resolves the recorder output directory from [envValue], falling back to [DEFAULT_OUTPUT_DIR]. */
		fun resolveOutputDir(envValue: String? = System.getenv(ENV_RECORDER_DIR)): File {
			val trimmed = envValue?.trim()
			return if (!trimmed.isNullOrEmpty()) File(trimmed) else DEFAULT_OUTPUT_DIR
		}

		fun resolveOutputDirForSkeleton(skeleton: HumanSkeleton, envValue: String? = System.getenv(ENV_RECORDER_DIR)): File {
			val trimmed = envValue?.trim()
			if (!trimmed.isNullOrEmpty()) return File(trimmed)
			if (DEFAULT_OUTPUT_DIR.exists()) return DEFAULT_OUTPUT_DIR
			val vrCfgPath = skeleton.humanPoseManager.server?.configManager?.configPath
			if (!vrCfgPath.isNullOrBlank()) {
				Paths.get(vrCfgPath).toAbsolutePath().parent?.let { return it.resolve("recordings").toFile() }
			}
			return File("recordings").absoluteFile
		}

		private fun defaultOsName(): String? = if (System.getProperty("java.vendor")?.contains("Android", ignoreCase = true) == true) "Android" else System.getProperty("os.name")

		fun classifyOsFamily(osName: String? = defaultOsName()): String {
			val s = osName?.trim()?.lowercase(Locale.ROOT) ?: return "Other"
			return when {
				s.contains("android") -> "Android"
				s.contains("win") -> "Windows"
				s.contains("mac") || s.contains("darwin") || s.contains("os x") -> "macOS"
				s.contains("linux") -> "Linux"
				else -> "Other"
			}
		}

		fun classifyDeviceModel(vararg rawHints: String?): String {
			val sb = StringBuilder(64)
			for (hint in rawHints) {
				if (hint.isNullOrBlank()) continue
				if (sb.isNotEmpty()) sb.append(' ')
				for (ch in hint) sb.append(if (ch == '_' || ch == '-') ' ' else ch.lowercaseChar())
			}
			if (sb.isEmpty()) return "Custom / Unknown"
			val s = sb.toString()
			return when {
				s.contains("quest pro") || s.contains("questpro") -> "Quest Pro"
				s.contains("quest 3s") || s.contains("quest3s") -> "Quest 3S"
				s.contains("quest 3") || s.contains("quest3") -> "Quest 3"
				s.contains("quest 2") || s.contains("quest2") -> "Quest 2"
				s.contains("valve index") || s.contains("indexhmd") || s.contains("index hmd") -> "Valve Index"
				s.contains("steam frame") || s.contains("steamframe") -> "Steam Frame"
				s.contains("pico 4") || s.contains("pico4") -> "Pico 4"
				s.contains("bigscreen beyond") || s.contains("bigscreen") -> "Bigscreen Beyond"
				s.contains("vive pro") || s.contains("vivepro") -> "Vive Pro"
				s.contains("htc vive") || (s.contains("htc") && s.contains("vive")) -> "HTC Vive"
				s.contains("psvr2") || s.contains("psvr 2") || s.contains("playstation vr2") -> "PSVR2"
				s.contains("steam link") || s.contains("steamlink") -> "Steam Link"
				s.contains("virtual desktop") || s.contains("virtualdesktop") -> "Virtual Desktop"
				s.contains("alvr") -> "ALVR"
				else -> "Custom / Unknown"
			}
		}

		fun classifyBoardClass(boardType: BoardType?): String = when (boardType) {
			BoardType.SLIMEVR, BoardType.SLIMEVR_LEGACY, BoardType.SLIMEVR_DEV, BoardType.SLIMEVR_V1_2, BoardType.SLIMEVR_BUTTERFLY, BoardType.SLIMEVR_BUTTERFLY_DEV, BoardType.GLOVE_IMU_SLIMEVR_DEV -> "Official SlimeVR"
			else -> "Custom"
		}

		fun classifyConnectionClass(dev: Device?): String {
			if (dev == null) return "Other"
			if (dev.javaClass.simpleName.contains("Serial", ignoreCase = true)) return "Serial"
			return when (dev.origin) {
				DeviceOrigin.UDP -> "UDP"
				DeviceOrigin.HID -> "HID"
				DeviceOrigin.STEAMVR -> "OpenVR"
				DeviceOrigin.OSC, DeviceOrigin.VRCHAT, DeviceOrigin.VMC -> "OSC"
				DeviceOrigin.SOLARXR, DeviceOrigin.WEBSOCKET -> "Virtual"
			}
		}

		fun sanitizeFirmwareVersion(raw: String?): String {
			if (raw.isNullOrBlank()) return "Unknown"
			val trimmed = raw.trim()
			return if (SEMVER_REGEX.matches(trimmed)) trimmed else "Custom"
		}

		fun sanitizeResetSource(raw: String?): String {
			val trimmed = raw?.trim() ?: return "Other"
			if (trimmed.startsWith("ProtobufBridge:")) return "ProtobufBridge"
			return if (trimmed in RESET_SOURCE_ALLOWLIST) trimmed else "Other"
		}

		fun sanitizeResetType(raw: String?): String = if (raw != null && raw in RESET_TYPE_ALLOWLIST) raw else "other"

		fun buildRawTrackerIdentityKey(tr: Tracker): String {
			val hw = tr.device?.hardwareIdentifier?.takeIf { it.isNotBlank() && !it.equals("Unknown", ignoreCase = true) }
			return "${tr.device?.origin?.name ?: "UNKNOWN"}:${hw ?: tr.name}#${tr.trackerNum}"
		}

		private fun sanitizeCalibKind(kind: String): String = when (kind.trim().lowercase(Locale.ROOT)) {
			"proportions" -> "proportions"
			"mounting" -> "mounting"
			else -> "setup"
		}

		val NATIVE_NAMES = arrayOf("HEAD", "LEFT_HAND", "RIGHT_HAND")
		val IMU_NAMES = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"LEFT_UPPER_LEG",
			"RIGHT_UPPER_LEG",
			"LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG",
			"LEFT_UPPER_ARM",
			"RIGHT_UPPER_ARM",
		)
		val OUT_JOINT_NAMES = arrayOf(
			"CHEST",
			"WAIST",
			"HIP",
			"LEFT_KNEE",
			"RIGHT_KNEE",
			"LEFT_FOOT",
			"RIGHT_FOOT",
		)

		private val FILE_TS_FMT = DateTimeFormatter.ofPattern("yyyy-MM-dd_HHmmss")

		@Volatile
		var serverVersion: String = "unknown"

		private fun jsonEscape(s: String): String = buildString(s.length + 8) {
			for (ch in s) {
				when (ch) {
					'\\' -> append("\\\\")
					'"' -> append("\\\"")
					'\n' -> append("\\n")
					'\r' -> append("\\r")
					'\t' -> append("\\t")
					else -> append(ch)
				}
			}
		}

		private val NON_CONTROLLER_TOKENS = arrayOf(
			"foot",
			"knee",
			"waist",
			"hip",
			"chest",
			"elbow",
			"shoulder",
			"ankle",
			"shin",
			"thigh",
			"pelvis",
			"back",
		)
		private val TRACKER_PUCK_TOKENS = arrayOf(
			"vive_tracker",
			"vive tracker",
			"tundra",
			"lhr-",
		)
		private val CONTROLLER_ALLOW_TOKENS = arrayOf(
			"controller",
			"ctrl",
			"hand",
			"knuckles",
			"touch",
			"wand",
			"quest",
			"index",
			"roy",
			"oculus",
			"pico",
		)

		// Kotlin's case-insensitive contains builds an IntRange for each token search.
		// Use the same region comparison without relying on JVM escape analysis.
		private fun containsControllerToken(text: String, token: String): Boolean {
			val last = text.length - token.length
			var start = 0
			while (start <= last) {
				if (text.regionMatches(start, token, 0, token.length, ignoreCase = true)) return true
				start++
			}
			return false
		}

		private fun containsAnyToken(text: String, tokens: Array<String>): Boolean {
			for (i in 0 until tokens.size) {
				if (containsControllerToken(text, tokens[i])) return true
			}
			return false
		}

		@JvmOverloads
		fun resolveControllerTracker(
			skeleton: HumanSkeleton,
			wantLeft: Boolean,
			exclude: Tracker? = null,
			allTrackersOverride: List<Tracker>? = null,
		): Tracker? {
			val assigned = if (wantLeft) skeleton.leftHandTracker else skeleton.rightHandTracker
			if (assigned != null && assigned !== exclude && assigned.hasPosition && assigned.status.sendData) return assigned
			val allTrackers = allTrackersOverride
				?: skeleton.highRateRecorder.fallbackTrackersOverride
				?: skeleton.humanPoseManager.server?.allTrackers
			return resolveFallbackController(wantLeft = wantLeft, allTrackers = allTrackers, exclude = exclude)
		}

		@JvmOverloads
		fun resolveFallbackController(
			wantLeft: Boolean,
			allTrackers: List<Tracker>?,
			exclude: Tracker? = null,
		): Tracker? {
			if (allTrackers == null) return null
			val targetPos = if (wantLeft) TrackerPosition.LEFT_HAND else TrackerPosition.RIGHT_HAND
			val sideToken = if (wantLeft) "left" else "right"
			val shortToken = if (wantLeft) "handl" else "handr"
			val otherToken = if (wantLeft) "right" else "left"
			val otherShort = if (wantLeft) "handr" else "handl"
			var firstMatchedNonSteam: Tracker? = null
			var firstPosOnlySteam: Tracker? = null
			for (i in 0 until allTrackers.size) {
				val t = allTrackers[i]
				if (t === exclude || t.isInternal || t.isHmd || !t.hasPosition || !t.status.sendData) continue
				val pos = t.trackerPosition
				if (pos != null && pos != targetPos) continue
				val isSteam = (t.device?.origin == DeviceOrigin.STEAMVR)
				val n = t.name
				val d = t.displayName
				if (containsAnyToken(n, NON_CONTROLLER_TOKENS) || containsAnyToken(d, NON_CONTROLLER_TOKENS)) continue
				val hasControllerToken = containsAnyToken(n, CONTROLLER_ALLOW_TOKENS) ||
					containsAnyToken(d, CONTROLLER_ALLOW_TOKENS)
				if (!hasControllerToken &&
					(containsAnyToken(n, TRACKER_PUCK_TOKENS) || containsAnyToken(d, TRACKER_PUCK_TOKENS))
				) {
					continue
				}
				if (pos != targetPos && !hasControllerToken) continue
				val matchesOther = containsControllerToken(n, otherToken) ||
					containsControllerToken(d, otherToken) ||
					containsControllerToken(n, otherShort) ||
					containsControllerToken(d, otherShort)
				val matchesSide = !matchesOther &&
					(
						containsControllerToken(n, sideToken) ||
							containsControllerToken(d, sideToken) ||
							containsControllerToken(n, shortToken) ||
							containsControllerToken(d, shortToken)
						)
				if (matchesSide) {
					if (isSteam) return t
					if (firstMatchedNonSteam == null) firstMatchedNonSteam = t
				} else if (pos == targetPos) {
					if (isSteam && firstPosOnlySteam == null) firstPosOnlySteam = t
					if (!isSteam && firstMatchedNonSteam == null) firstMatchedNonSteam = t
				}
			}
			return firstPosOnlySteam ?: firstMatchedNonSteam
		}
	}

	private class PendingSave(
		val sink: RecordingSink,
		val stoppedNs: Long,
		val dropped: Int,
		val settings: String?,
	) {
		val result = CompletableFuture<CalibRecordingInfo?>()
	}

	private val freePool = ArrayBlockingQueue<Frame>(POOL_SIZE)

	// Bound queued file buffers by the byte budget of the frame pool, in addition
	// to the file the writer is currently closing. Start reserves a slot for Stop.
	private val closing = ArrayBlockingQueue<PendingSave>(POOL_SIZE * RECORD_BYTES / IO_BUF_BYTES)

	// Simultaneous recordings share one stream. A new stream gets its own
	// counters, so a late packet from the previous stream cannot reset them.
	private class StreamClock {
		val lastSeenTickNs = LongArray(N_NATIVE + N_IMU)
		var pendingUpdateMask = 0
		var lastEmitNs = 0L
		var seqNum = 0
		val resetCounter = AtomicInteger()

		@Volatile
		var droppedFrames = 0
	}

	// Snapshot membership once, before reading any sensor or reset event.
	// An old sink can be detached but is never reactivated.
	private class Route(val manual: RecordingSink, val calibration: RecordingSink, val clock: StreamClock) {
		val active get() = manual.active || calibration.active

		@Volatile
		var forceNextFrame = true
	}

	@Volatile
	private var route = Route(RecordingSink(), RecordingSink(), StreamClock())
	private val manualSession get() = route.manual
	private val calibSession get() = route.calibration

	// Only queue routing and detachment. No disk, metadata or draining under this lock.
	private val routeLock = Any()

	@Volatile
	private var apiRecordingRequested: Boolean = false

	@Volatile
	private var shutdownRequested: Boolean = false

	@Volatile
	internal var trackerIdResolver: ((Tracker) -> String)? = null

	private val fallbackIdLock = Any()
	private var fallbackIdSalt: String = ""
	private val fallbackIdMap = LinkedHashMap<String, String>()

	/** Manual Stop is complete only after the file and final metadata are closed. */
	@Volatile
	var isRecording = false
		private set

	val isCalibRecording: Boolean
		get() = calibSession.active

	val currentBinFile: File?
		get() = manualSession.binFile

	val currentMetaFile: File?
		get() = manualSession.metaFile

	val currentCalibBinFile: File?
		get() = calibSession.binFile

	// VRServer-thread-only pre-allocated capture state (zero heap allocation per frame!)
	private val prePosX = FloatArray(N_OUT_JOINTS)
	private val prePosY = FloatArray(N_OUT_JOINTS)
	private val prePosZ = FloatArray(N_OUT_JOINTS)
	private val optPos = Array(N_NATIVE) { FloatArray(3) }
	private val optRotXyzw = Array(N_NATIVE) { FloatArray(4) }
	private val optVel = Array(N_NATIVE) { FloatArray(3) }
	private val optAngVel = Array(N_NATIVE) { FloatArray(3) }
	private val optTickNs = LongArray(N_NATIVE)
	private val optFromOpenVr = BooleanArray(N_NATIVE)
	private var preClock: StreamClock? = null

	@Volatile
	internal var shutdownJoinTimeoutNs: Long = SHUTDOWN_JOIN_TIMEOUT_NS

	@Volatile
	private var ioThread: Thread? = null
	private val sessionLock = ReentrantLock()

	init {
		repeat(POOL_SIZE) {
			freePool.offer(Frame())
		}
		if (autoWatchTrigger) {
			startWatcherThread()
		}
	}

	private fun startWatcherThread() {
		val t = Thread({ watcherLoop() }, "HighRateRecorder-IO")
		t.isDaemon = true
		t.priority = Thread.MIN_PRIORITY + 1
		t.start()
		ioThread = t

		try {
			Runtime.getRuntime().addShutdownHook(
				Thread({
					shutdown()
				}, "HighRateRecorder-Shutdown"),
			)
		} catch (_: IllegalStateException) {
			// JVM already shutting down
		}
	}

	fun shutdown() {
		// The JVM hook and manager can arrive together. Queue the last close before
		// asking the writer to exit. Only shutdown ever waits for that writer.
		val deadlineNs = System.nanoTime() + shutdownJoinTimeoutNs
		val writer = synchronized(this) {
			if (!shutdownRequested) {
				stopCalibRecording()
				shutdownRequested = true
			}
			ioThread
		}
		var interrupted = false
		if (writer != null && writer !== Thread.currentThread()) {
			LockSupport.unpark(writer)
			while (writer.isAlive) {
				val remainingNs = deadlineNs - System.nanoTime()
				if (remainingNs <= 0L) break
				val waitMs = ((remainingNs + 999_999L) / 1_000_000L).coerceAtLeast(1L)
				try {
					writer.join(waitMs)
				} catch (_: InterruptedException) {
					interrupted = true
				}
			}
		}
		if (writer != null && writer !== Thread.currentThread() && writer.isAlive) {
			writer.interrupt()
			synchronized(routeLock) {
				detach(manualSession)
				isRecording = false
			}
			LogManager.warning("[HighRateRecorder] Writer thread did not exit within shutdown timeout; detached manual session without blocking on sessionLock")
		} else {
			val rem = (deadlineNs - System.nanoTime()).coerceAtLeast(0L)
			val locked = try {
				sessionLock.tryLock(rem, TimeUnit.NANOSECONDS)
			} catch (_: InterruptedException) {
				interrupted = true
				false
			}
			if (locked) {
				try {
					closeManual()
				} finally {
					sessionLock.unlock()
				}
			} else {
				synchronized(routeLock) {
					detach(manualSession)
					isRecording = false
				}
				LogManager.warning("[HighRateRecorder] Timed out waiting for sessionLock during shutdown; detached manual session")
			}
		}
		if (interrupted) Thread.currentThread().interrupt()
	}

	private fun triggerPresent(): Boolean {
		val f1 = File(outputDir, "RECORD_ACTIVE")
		if (f1.exists()) return true
		val f2 = File(outputDir, "RECORD_START")
		return f2.exists()
	}

	private fun watcherLoop() {
		var seenSchedGen = -1
		var lastPollMs = 0L
		while (!shutdownRequested) {
			try {
				val curGen = IkThreadSchedulerHook.configGeneration.get()
				if (curGen != seenSchedGen) {
					seenSchedGen = curGen
					IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO)
				}
				val nowMs = System.currentTimeMillis()
				if (nowMs - lastPollMs >= TRIGGER_POLL_MS) {
					lastPollMs = nowMs
					// Serialize the trigger check with UI Stop deleting the file.
					sessionLock.withLock {
						val wantRecord = !shutdownRequested && (apiRecordingRequested || triggerPresent())
						if (wantRecord && !manualSession.active) openManual(outputDir)
						if (!wantRecord && manualSession.active) closeManual()
					}
				}

				// Calibration I/O never takes the manual session lock. A detached
				// sink stays writer-owned even after the next capture starts.
				finishPendingSaves()
				val calibration = calibSession
				if (calibration.active) drain(calibration)
				if (manualSession.active) sessionLock.withLock { drain(manualSession) }
				LockSupport.parkNanos(if (route.active) 20_000_000L else 50_000_000L)
			} catch (e: Exception) {
				LogManager.severe("[HighRateRecorder] Writer loop error: ${e.message}")
			}
		}
		finishPendingSaves()
		sessionLock.withLock {
			val sink = manualSession
			if (sink.active) {
				closeManual()
			} else if (sink.binOut != null || sink.resetsOut != null) {
				runCatching { sink.binOut?.close() }
				sink.binOut = null
				runCatching { sink.resetsOut?.close() }
				sink.resetsOut = null
				isRecording = false
			}
		}
	}

	/**
	 * Starts a recording session directly (used by unit tests or programmatic callers).
	 */
	fun startSession(targetDir: File = outputDir): File {
		sessionLock.withLock {
			check(!shutdownRequested)
			if (manualSession.active) closeManual()
			return openManual(targetDir)
		}
	}

	/**
	 * Flushes all queued frames & resets and closes the active manual recording cleanly.
	 */
	fun stopSession(): Long = sessionLock.withLock {
		closeManual()
	}

	/**
	 * Starts high-rate recording via UI/sideband API (compatible with Start/Stop .cmd scripts).
	 */
	fun startRecording(targetDir: File = outputDir): File {
		sessionLock.withLock {
			check(!shutdownRequested)
			apiRecordingRequested = true
			return if (manualSession.active) manualSession.binFile!! else openManual(targetDir)
		}
	}

	/**
	 * Stops high-rate recording via UI/sideband API and removes any active trigger file.
	 */
	fun stopRecording(): Long {
		sessionLock.withLock {
			apiRecordingRequested = false
			try {
				File(outputDir, "RECORD_ACTIVE").delete()
				File(outputDir, "RECORD_START").delete()
			} catch (_: Exception) {
			}
			return closeManual()
		}
	}

	@Synchronized
	fun startCalibRecording(kind: String, targetDir: File = outputDir): File? {
		if (shutdownRequested) return null
		stopCalibRecording()
		if (closing.remainingCapacity() == 0) {
			LogManager.warning("[HighRateRecorder] Writer backlog full. Continuing calibration without recording.")
			return null
		}
		return try {
			val sink = RecordingSink()
			openSink(sink, targetDir, "autocalib_${sanitizeCalibKind(kind)}")
			attach(sink, manual = false)
			sink.binFile
		} catch (e: Exception) {
			LogManager.warning("[HighRateRecorder] Failed to start calibration recording: ${e.message}")
			null
		}
	}

	/** Freeze membership and settings at Stop. The future belongs to this capture alone. */
	@Synchronized
	fun stopCalibRecording(): CompletableFuture<CalibRecordingInfo?>? {
		val sink = calibSession
		if (!sink.active) return null
		val dropped = detach(sink)
		val stopped = System.nanoTime()
		val settings = runCatching { snapshotSettings(sink) }.getOrNull()
		val save = PendingSave(sink, stopped, dropped, settings)
		closing.add(save)
		val writer = ioThread
		if (writer == null) finishPendingSaves() else LockSupport.unpark(writer)
		return save.result
	}

	private fun finishPendingSaves() {
		while (true) {
			val save = closing.poll() ?: return
			val sink = save.sink
			val bin = sink.binFile
			val completed = try {
				finishSink(sink, save.stoppedNs, save.dropped, save.settings)
				if (sink.failed || bin == null || !bin.isFile) null else CalibRecordingInfo(bin.absolutePath, bin.name, bin.length())
			} catch (e: Exception) {
				LogManager.warning("[HighRateRecorder] Failed to finish calibration recording: ${e.message}")
				null
			}
			save.result.complete(completed)
		}
	}

	fun getElapsedSec(): Double {
		val sink = manualSession
		val startNs = sink.startNs
		if (!sink.active || startNs == 0L) return 0.0
		return ((System.nanoTime() - startNs) * 1e-9).coerceAtLeast(0.0)
	}

	fun getFramesWritten(): Long = manualSession.framesWritten

	fun getLastFileName(): String? = manualSession.binFile?.name ?: manualSession.lastCompletedFileName

	private fun openManual(targetDir: File): File {
		val sink = RecordingSink()
		openSink(sink, targetDir, "rec")
		val attached = synchronized(routeLock) {
			if (shutdownRequested) {
				isRecording = false
				false
			} else {
				attach(sink, manual = true)
				isRecording = true
				true
			}
		}
		if (!attached) {
			runCatching { sink.binOut?.close() }
			sink.binOut = null
			runCatching { sink.resetsOut?.close() }
			sink.resetsOut = null
		}
		return checkNotNull(sink.binFile)
	}

	private fun attach(sink: RecordingSink, manual: Boolean) = synchronized(routeLock) {
		val previous = route
		val clock = if (previous.active) previous.clock else StreamClock()
		sink.startDroppedFrames = clock.droppedFrames
		sink.active = true
		route = if (manual) Route(sink, previous.calibration, clock) else Route(previous.manual, sink, clock)
	}

	private fun detach(sink: RecordingSink): Int = synchronized(routeLock) {
		sink.active = false
		(route.clock.droppedFrames - sink.startDroppedFrames).coerceAtLeast(0)
	}

	private fun openSink(sink: RecordingSink, targetDir: File, prefix: String) {
		if (!targetDir.exists()) {
			targetDir.mkdirs()
		}
		val stamp = LocalDateTime.now().format(FILE_TS_FMT)
		var baseName = "${prefix}_$stamp"
		var suffix = 0
		while (File(targetDir, "$baseName.slimebin").exists()) {
			suffix++
			baseName = "${prefix}_${stamp}_$suffix"
		}

		val binFile = File(targetDir, "$baseName.slimebin")
		val metaFile = File(targetDir, "$baseName.meta.json")
		val resetsFile = File(targetDir, "${baseName}_resets.jsonl")

		var bos: BufferedOutputStream? = null
		var rw: BufferedWriter? = null
		try {
			bos = BufferedOutputStream(FileOutputStream(binFile), IO_BUF_BYTES)
			val hdr = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
			hdr.put(MAGIC.toByteArray(Charsets.US_ASCII))
			hdr.putInt(FORMAT_VERSION)
			hdr.putInt(RECORD_BYTES)
			hdr.putInt(N_NATIVE)
			hdr.putInt(N_IMU)
			hdr.putInt(N_OUT_JOINTS)
			hdr.putInt(0)
			bos.write(hdr.array(), 0, HEADER_BYTES)
			bos.flush()

			rw = BufferedWriter(FileWriter(resetsFile, Charsets.UTF_8))

			val nowNs = System.nanoTime()
			sink.startNs = nowNs
			sink.startWallMs = System.currentTimeMillis()
			sink.framesWritten = 0L
			sink.lastFlushNs = nowNs
			sink.binFile = binFile
			sink.metaFile = metaFile
			sink.resetsFile = resetsFile
			sink.binOut = bos
			sink.resetsOut = rw
			sink.nativeEverConnMask = 0
			sink.nativeEverHasPosMask = 0
			sink.nativeModel0 = ""
			sink.nativeModel1 = ""
			sink.nativeModel2 = ""

			writeMetadataJson(sink, metaFile, binFile.name, resetsFile.name, finished = false)
		} catch (t: Throwable) {
			runCatching { rw?.close() }
			runCatching { bos?.close() }
			sink.startNs = 0L
			sink.binOut = null
			sink.resetsOut = null
			sink.binFile = null
			sink.metaFile = null
			sink.resetsFile = null
			throw t
		}

		LogManager.info("[HighRateRecorder] Recording started: ${binFile.absolutePath}")
	}

	private fun enqueueReset(targets: Route, line: String) {
		synchronized(routeLock) {
			if (targets.manual.active) targets.manual.resets.offer(line)
			if (targets.calibration.active) targets.calibration.resets.offer(line)
		}
	}

	private fun enqueueFrame(frame: Frame, targets: Route): Boolean = synchronized(routeLock) {
		val manual = targets.manual.active
		val calibrating = targets.calibration.active
		if (!manual && !calibrating) {
			freePool.offer(frame)
			return false
		}
		frame.readers.set(if (manual && calibrating) 2 else 1)
		// Each queue has as many slots as there are frames in the entire pool.
		if (manual) targets.manual.frames.add(frame)
		if (calibrating) targets.calibration.frames.add(frame)
		true
	}

	private fun drain(sink: RecordingSink) {
		val now = System.nanoTime()
		val flush = now - sink.lastFlushNs >= FLUSH_INTERVAL_NS
		while (true) {
			val frame = sink.frames.poll() ?: break
			try {
				if (!sink.failed) {
					checkNotNull(sink.binOut).write(frame.bytes.array(), 0, RECORD_BYTES)
					sink.framesWritten++
				}
			} catch (e: Exception) {
				sink.failed = true
				LogManager.warning("[HighRateRecorder] Frame write failed: ${e.message}")
			} finally {
				if (frame.readers.decrementAndGet() == 0) freePool.offer(frame)
			}
		}
		try {
			val writer = sink.resetsOut ?: return
			val hasResets = sink.resets.isNotEmpty()
			while (true) {
				writer.write(sink.resets.poll() ?: break)
				writer.newLine()
			}
			if (flush || hasResets) writer.flush()
			if (flush) {
				sink.binOut?.flush()
				sink.lastFlushNs = now
			}
		} catch (e: Exception) {
			sink.failed = true
			LogManager.warning("[HighRateRecorder] Flush failed: ${e.message}")
		}
	}

	private fun closeManual(): Long {
		val sink = manualSession
		if (!sink.active) return 0L
		val dropped = detach(sink)
		try {
			finishSink(sink, System.nanoTime(), dropped, runCatching { snapshotSettings(sink) }.getOrNull())
			return sink.framesWritten
		} finally {
			isRecording = false
		}
	}

	/** No active producer can append to a detached sink. */
	private fun finishSink(sink: RecordingSink, stopped: Long, dropped: Int, settings: String?) {
		drain(sink)
		runCatching { sink.binOut?.close() }.onFailure { sink.failed = true }
		sink.binOut = null
		runCatching { sink.resetsOut?.close() }.onFailure { sink.failed = true }
		sink.resetsOut = null
		val bin = checkNotNull(sink.binFile)
		val duration = maxOf(1e-6, (stopped - sink.startNs) * 1e-9)
		val hz = sink.framesWritten / duration
		try {
			writeMetadataJson(
				sink, checkNotNull(sink.metaFile), bin.name, checkNotNull(sink.resetsFile).name,
				!sink.failed, sink.framesWritten, dropped, duration, hz, checkNotNull(settings),
			)
		} catch (e: Exception) {
			sink.failed = true
			LogManager.warning("[HighRateRecorder] Metadata write failed: ${e.message}")
		}
		if (!sink.failed) sink.lastCompletedFileName = bin.name
		LogManager.info(
			"[HighRateRecorder] Recording stopped: %d frames, %.2f s, %.1f Hz (dropped=%d) -> %s"
				.format(Locale.US, sink.framesWritten, duration, hz, dropped, bin.absolutePath),
		)
	}

	private fun resolveLocalFallbackTrackerId(tr: Tracker): String {
		val rawKey = buildRawTrackerIdentityKey(tr)
		synchronized(fallbackIdLock) {
			val res = IkHeadingConfigManager.resolveOrAssignTrackerId(fallbackIdSalt, fallbackIdMap, rawKey)
			fallbackIdSalt = res.salt
			return res.id
		}
	}

	private fun resolveTrackerId(tr: Tracker): String = trackerIdResolver?.invoke(tr) ?: resolveLocalFallbackTrackerId(tr)

	private fun writeMetadataJson(
		sink: RecordingSink,
		metaFile: File,
		binName: String,
		resetsName: String,
		finished: Boolean,
		framesWritten: Long = 0L,
		droppedInSink: Int = 0,
		durationS: Double = 0.0,
		effectiveHz: Double = 0.0,
		settings: String = snapshotSettings(sink),
	) {
		val sb = StringBuilder(2048)
		sb.append("{\n")
		sb.append("  \"format\": \"").append(MAGIC).append("\",\n")
		sb.append("  \"version\": ").append(FORMAT_VERSION).append(",\n")
		sb.append("  \"recorderVersion\": \"").append(RECORDER_VERSION).append("\",\n")
		sb.append("  \"osFamily\": \"").append(classifyOsFamily()).append("\",\n")
		sb.append("  \"headerBytes\": ").append(HEADER_BYTES).append(",\n")
		sb.append("  \"recordBytes\": ").append(RECORD_BYTES).append(",\n")
		sb.append("  \"binFile\": \"").append(jsonEscape(binName)).append("\",\n")
		sb.append("  \"resetsFile\": \"").append(jsonEscape(resetsName)).append("\",\n")
		sb.append("  \"serverVersion\": \"").append(jsonEscape(serverVersion)).append("\",\n")
		sb.append("  \"startWallMs\": ").append(sink.startWallMs).append(",\n")
		sb.append("  \"startNanoTime\": ").append(sink.startNs).append(",\n")
		sb.append("  \"minEmitIntervalMs\": ").append(MIN_EMIT_INTERVAL_NS * 1e-6).append(",\n")
		sb.append("  \"finished\": ").append(finished).append(",\n")
		sb.append("  \"framesWritten\": ").append(framesWritten).append(",\n")
		sb.append("  \"droppedFrames\": ").append(droppedInSink).append(",\n")
		sb.append("  \"durationS\": ").append("%.6f".format(Locale.US, durationS)).append(",\n")
		sb.append("  \"effectiveHz\": ").append("%.3f".format(Locale.US, effectiveHz)).append(",\n")

		metaFile.writeText(sb.append(settings).toString(), Charsets.UTF_8)
	}

	/** Snapshot only the allowlisted fields before a new calibration can change the rig. */
	private fun snapshotSettings(sink: RecordingSink): String {
		val hpm = skeleton.humanPoseManager
		val vrCfg = hpm.server?.configManager?.vrConfig
		val rawFilterType = vrCfg?.filters?.type ?: "unknown"
		val filterType = if (rawFilterType in FILTER_TYPE_ALLOWLIST) rawFilterType else "other"
		val filterAmount = vrCfg?.filters?.amount ?: 0f
		val yawResetSmoothTime = vrCfg?.resetsConfig?.yawResetSmoothTime ?: 0f
		val ltStrength = vrCfg?.legTweaks?.correctionStrength ?: 0.3f

		val sb = StringBuilder(2048)
		sb.append("  \"config\": {\n")
		sb.append("    \"filterType\": \"").append(jsonEscape(filterType)).append("\",\n")
		sb.append("    \"filterAmount\": ").append(filterAmount).append(",\n")
		sb.append("    \"yawResetSmoothTime\": ").append(yawResetSmoothTime).append(",\n")
		sb.append("    \"legTweaksCorrectionStrength\": ").append(ltStrength).append(",\n")
		sb.append("    \"rigidPipEnabled\": ").append(skeleton.analyticalSpine.enabled).append(",\n")
		sb.append("    \"rigidPipActive\": ").append(skeleton.analyticalSpine.isActive).append(",\n")
		sb.append("    \"sharkMountingCalibrated\": ").append(skeleton.ikHeadingManager.isSharkMountingCalibrated()).append(",\n")
		sb.append("    \"toggles\": {\n")
		val toggles = SkeletonConfigToggles.values
		for (i in toggles.indices) {
			val t = toggles[i]
			sb.append("      \"").append(t.configKey).append("\": ").append(hpm.getToggle(t))
			sb.append(if (i + 1 < toggles.size) ",\n" else "\n")
		}
		sb.append("    }\n")
		sb.append("  },\n")

		sb.append("  \"boneOffsets\": {\n")
		val offsets = SkeletonConfigOffsets.values
		for (i in offsets.indices) {
			val o = offsets[i]
			sb.append("    \"").append(o.configKey).append("\": ").append(hpm.getOffset(o))
			sb.append(if (i + 1 < offsets.size) ",\n" else "\n")
		}
		sb.append("  },\n")

		sb.append("  \"nativeDevices\": [\n")
		val fallbackList = fallbackTrackersOverride ?: hpm.server?.allTrackers
		val tLh = resolveControllerTracker(skeleton, wantLeft = true, exclude = skeleton.rightHandTracker, allTrackersOverride = fallbackList)
		val tRh = resolveControllerTracker(skeleton, wantLeft = false, exclude = tLh, allTrackersOverride = fallbackList)
		val nativeTrackers = arrayOf(skeleton.headTracker, tLh, tRh)
		for (i in 0 until N_NATIVE) {
			val tr = nativeTrackers[i]?.takeIf { it.status.sendData }
			val bit = 1 shl i
			var deviceModel = ""
			if (tr != null) {
				deviceModel = classifyDeviceModel(tr.displayName, tr.name, tr.device?.name, tr.device?.manufacturer)
				sink.setNativeModelIfEmpty(i, deviceModel)
				sink.nativeEverConnMask = sink.nativeEverConnMask or bit
				if (tr.hasPosition) {
					sink.nativeEverHasPosMask = sink.nativeEverHasPosMask or bit
				}
			} else {
				deviceModel = sink.getNativeModel(i)
			}
			val connected = (tr != null) || ((sink.nativeEverConnMask and bit) != 0)
			val hasPos = (tr?.hasPosition == true) || ((sink.nativeEverHasPosMask and bit) != 0)
			sb.append("    {\"slot\": ").append(i)
				.append(", \"role\": \"").append(NATIVE_NAMES[i]).append("\"")
				.append(", \"connected\": ").append(connected)
				.append(", \"hasPosition\": ").append(hasPos)
				.append(", \"deviceModel\": \"").append(jsonEscape(deviceModel)).append("\"")
				.append("}")
			sb.append(if (i + 1 < N_NATIVE) ",\n" else "\n")
		}
		sb.append("  ],\n")

		sb.append("  \"imuTrackers\": [\n")
		val imuTrackers = getImuTrackersSnapshot()
		for (i in 0 until N_IMU) {
			val tr = imuTrackers[i]?.takeIf { it.status.sendData }
			val connected = tr != null
			val dev = tr?.device
			val udpDev = dev as? UDPDevice
			val tid = if (tr != null) resolveTrackerId(tr) else ""
			val connClass = if (tr != null) classifyConnectionClass(dev) else ""
			val isImu = tr != null && tr.isImu()
			val hasAcc = tr != null && tr.hasAcceleration
			val protoVer = if (tr != null) (udpDev?.protocolVersion ?: 0) else 0
			val imuType = tr?.imuType?.name ?: "UNKNOWN"
			val magStatus = tr?.magStatus?.name ?: "NOT_SUPPORTED"
			val boardClass = if (tr != null) classifyBoardClass(dev?.boardType) else "Custom"
			val fwVer = if (tr != null) sanitizeFirmwareVersion(dev?.firmwareVersion) else "Unknown"
			val trNum = tr?.trackerNum ?: -1
			sb.append("    {\"slot\": ").append(i)
				.append(", \"role\": \"").append(IMU_NAMES[i]).append("\"")
				.append(", \"trackerId\": \"").append(jsonEscape(tid)).append("\"")
				.append(", \"name\": \"").append(jsonEscape(tid)).append("\"")
				.append(", \"connected\": ").append(connected)
				.append(", \"connectionClass\": \"").append(jsonEscape(connClass)).append("\"")
				.append(", \"isImu\": ").append(isImu)
				.append(", \"hasAcceleration\": ").append(hasAcc)
				.append(", \"protocolVersion\": ").append(protoVer)
				.append(", \"imuType\": \"").append(jsonEscape(imuType)).append("\"")
				.append(", \"magStatus\": \"").append(jsonEscape(magStatus)).append("\"")
				.append(", \"boardClass\": \"").append(jsonEscape(boardClass)).append("\"")
				.append(", \"firmwareVersion\": \"").append(jsonEscape(fwVer)).append("\"")
				.append(", \"trackerNum\": ").append(trNum)
				.append("}")
			sb.append(if (i + 1 < N_IMU) ",\n" else "\n")
		}
		sb.append("  ],\n")

		sb.append("  \"outJointNames\": [")
		for (i in OUT_JOINT_NAMES.indices) {
			sb.append("\"").append(OUT_JOINT_NAMES[i]).append("\"")
			if (i + 1 < OUT_JOINT_NAMES.size) sb.append(", ")
		}
		sb.append("]\n")
		sb.append("}\n")

		return sb.toString()
	}

	private fun getImuTrackersSnapshot(): Array<Tracker?> = arrayOf(
		skeleton.hipTracker,
		skeleton.waistTracker,
		skeleton.chestTracker,
		skeleton.leftUpperLegTracker,
		skeleton.rightUpperLegTracker,
		skeleton.leftLowerLegTracker,
		skeleton.rightLowerLegTracker,
		skeleton.leftUpperArmTracker,
		skeleton.rightUpperArmTracker,
	)

	/**
	 * Records a reset event (`full`, `mounting`, `yaw`) with zero blocking on `VRServer`.
	 * Calling with `"recenter_shift"` delegates to [onRecenterShiftEvent] without bumping the reset counter.
	 */
	fun onResetEvent(type: String, source: String?) {
		val targets = route
		if (!targets.active) return
		val safeType = sanitizeResetType(type)
		if (safeType == "recenter_shift") {
			recordRecenter(targets, 0.0, Double.NaN, Double.NaN, 0, source)
			return
		}
		val count = targets.clock.resetCounter.incrementAndGet()
		targets.forceNextFrame = true
		val nowNs = System.nanoTime()
		val wallMs = System.currentTimeMillis()
		val safeSrc = sanitizeResetSource(source)
		enqueueReset(
			targets,
			"{\"nanoTime\":$nowNs,\"wallMs\":$wallMs,\"resetCounter\":$count,\"type\":\"$safeType\",\"source\":\"$safeSrc\"}",
		)
	}

	/**
	 * Records a zero-PII playspace `"recenter_shift"` event in `_resets.jsonl` without incrementing
	 * the reset counter (keeping `.slimebin` `reset_counter` indexing dedicated to user/calibrator resets).
	 */
	@JvmOverloads
	fun onRecenterShiftEvent(
		deltaYawDeg: Double,
		dpM: Double = Double.NaN,
		dRotDeg: Double = Double.NaN,
		shiftedImuCount: Int = 0,
		source: String? = "HmdRecenterGuard",
	) {
		val targets = route
		if (targets.active) recordRecenter(targets, deltaYawDeg, dpM, dRotDeg, shiftedImuCount, source)
	}

	private fun recordRecenter(targets: Route, deltaYawDeg: Double, dpM: Double, dRotDeg: Double, shiftedImuCount: Int, source: String?) {
		targets.forceNextFrame = true
		val nowNs = System.nanoTime()
		val wallMs = System.currentTimeMillis()
		val safeSrc = sanitizeResetSource(source)
		val safeDyaw = if (deltaYawDeg.isFinite()) deltaYawDeg else 0.0
		val sb = StringBuilder(160)
		sb.append("{\"nanoTime\":").append(nowNs)
			.append(",\"wallMs\":").append(wallMs)
			.append(",\"type\":\"recenter_shift\",\"source\":\"").append(safeSrc).append('"')
			.append(",\"deltaYawDeg\":").append(String.format(Locale.US, "%.4f", safeDyaw))
		if (dpM.isFinite()) {
			sb.append(",\"dpM\":").append(String.format(Locale.US, "%.4f", dpM))
		}
		if (dRotDeg.isFinite()) {
			sb.append(",\"dRotDeg\":").append(String.format(Locale.US, "%.3f", dRotDeg))
		}
		if (shiftedImuCount > 0) {
			sb.append(",\"shiftedImuCount\":").append(shiftedImuCount)
		}
		sb.append('}')
		enqueueReset(targets, sb.toString())
	}

	/**
	 * Captures raw open-chain FK positions immediately BEFORE `rigidPip.update()`.
	 * Zero heap allocation! Single volatile boolean check when idle.
	 */
	fun capturePrePip() {
		val targets = route
		if (!targets.active) {
			preClock = null
			return
		}
		storePre(0, skeleton.chestBone.getTailPosition())
		storePre(1, skeleton.waistBone.getTailPosition())
		storePre(2, skeleton.hipBone.getTailPosition())
		storePre(3, skeleton.leftUpperLegBone.getTailPosition())
		storePre(4, skeleton.rightUpperLegBone.getTailPosition())
		storePre(5, skeleton.leftFootBone.getTailPosition())
		storePre(6, skeleton.rightFootBone.getTailPosition())
		preClock = targets.clock
	}

	private fun storePre(slot: Int, v: Vector3) {
		prePosX[slot] = v.x
		prePosY[slot] = v.y
		prePosZ[slot] = v.z
	}

	private fun latchNativeDevices(
		sink: RecordingSink,
		connMask: Int,
		posMask: Int,
		tH: Tracker?,
		tLh: Tracker?,
		tRh: Tracker?,
	) {
		val prevConn = sink.nativeEverConnMask
		val prevPos = sink.nativeEverHasPosMask
		val newConn = connMask and prevConn.inv()
		val newPos = posMask and prevPos.inv()
		if (newConn == 0 && newPos == 0) return
		if ((newConn and 1) != 0 && tH != null && sink.nativeModel0.isEmpty()) {
			sink.setNativeModelIfEmpty(0, classifyDeviceModel(tH.displayName, tH.name, tH.device?.name, tH.device?.manufacturer))
		}
		if ((newConn and 2) != 0 && tLh != null && sink.nativeModel1.isEmpty()) {
			sink.setNativeModelIfEmpty(1, classifyDeviceModel(tLh.displayName, tLh.name, tLh.device?.name, tLh.device?.manufacturer))
		}
		if ((newConn and 4) != 0 && tRh != null && sink.nativeModel2.isEmpty()) {
			sink.setNativeModelIfEmpty(2, classifyDeviceModel(tRh.displayName, tRh.name, tRh.device?.name, tRh.device?.manufacturer))
		}
		sink.nativeEverConnMask = prevConn or connMask
		sink.nativeEverHasPosMask = prevPos or posMask
	}

	/**
	 * Event-driven zero-GC capture at the END of `HumanSkeleton.updatePose()` (after `rigidPip`,
	 * `updateComputedTrackers`, and `legTweaks`).
	 *
	 * @param nowNsOverride Optional monotonic timestamp for deterministic unit testing.
	 * @param forceEmit When true, bypasses the 5 ms throttle and emits immediately.
	 */
	fun capturePostPose(nowNsOverride: Long? = null, forceEmit: Boolean = false): Boolean {
		val targets = route
		if (!targets.active) return false
		val clock = targets.clock
		val manual = targets.manual
		val calibration = targets.calibration

		val nowNs = nowNsOverride ?: System.nanoTime()

		// Check which of the 3 native + 9 IMU devices received a NEW packet since last emit
		val tH = skeleton.headTracker
		val fallbackList = fallbackTrackersOverride ?: skeleton.humanPoseManager.server?.allTrackers
		val tLh = resolveControllerTracker(skeleton, wantLeft = true, exclude = skeleton.rightHandTracker, allTrackersOverride = fallbackList)
		val tRh = resolveControllerTracker(skeleton, wantLeft = false, exclude = tLh, allTrackersOverride = fallbackList)

		var liveNativeConnMask = 0
		var liveNativePosMask = 0
		if (tH != null && tH.status.sendData) {
			liveNativeConnMask = liveNativeConnMask or 1
			if (tH.hasPosition) liveNativePosMask = liveNativePosMask or 1
		}
		if (tLh != null && tLh.status.sendData) {
			liveNativeConnMask = liveNativeConnMask or 2
			if (tLh.hasPosition) liveNativePosMask = liveNativePosMask or 2
		}
		if (tRh != null && tRh.status.sendData) {
			liveNativeConnMask = liveNativeConnMask or 4
			if (tRh.hasPosition) liveNativePosMask = liveNativePosMask or 4
		}
		if (liveNativeConnMask != 0) {
			if (manual.active) {
				latchNativeDevices(manual, liveNativeConnMask, liveNativePosMask, tH, tLh, tRh)
			}
			if (calibration.active) {
				latchNativeDevices(calibration, liveNativeConnMask, liveNativePosMask, tH, tLh, tRh)
			}
		}

		val tHip = skeleton.hipTracker
		val tWai = skeleton.waistTracker
		val tCh = skeleton.chestTracker
		val tLul = skeleton.leftUpperLegTracker
		val tRul = skeleton.rightUpperLegTracker
		val tLll = skeleton.leftLowerLegTracker
		val tRll = skeleton.rightLowerLegTracker
		val tLua = skeleton.leftUpperArmTracker
		val tRua = skeleton.rightUpperArmTracker

		snapshotOptical(0, tH)
		snapshotOptical(1, tLh)
		snapshotOptical(2, tRh)

		var newMask = 0
		if (clock.hasNewOpticalTick(0)) newMask = newMask or (1 shl 0)
		if (clock.hasNewOpticalTick(1)) newMask = newMask or (1 shl 1)
		if (clock.hasNewOpticalTick(2)) newMask = newMask or (1 shl 2)
		if (clock.hasNewTick(3, tHip)) newMask = newMask or (1 shl 3)
		if (clock.hasNewTick(4, tWai)) newMask = newMask or (1 shl 4)
		if (clock.hasNewTick(5, tCh)) newMask = newMask or (1 shl 5)
		if (clock.hasNewTick(6, tLul)) newMask = newMask or (1 shl 6)
		if (clock.hasNewTick(7, tRul)) newMask = newMask or (1 shl 7)
		if (clock.hasNewTick(8, tLll)) newMask = newMask or (1 shl 8)
		if (clock.hasNewTick(9, tRll)) newMask = newMask or (1 shl 9)
		if (clock.hasNewTick(10, tLua)) newMask = newMask or (1 shl 10)
		if (clock.hasNewTick(11, tRua)) newMask = newMask or (1 shl 11)

		clock.pendingUpdateMask = clock.pendingUpdateMask or newMask

		val elapsedNs = if (clock.lastEmitNs == 0L) Long.MAX_VALUE else (nowNs - clock.lastEmitNs)
		val shouldEmit = forceEmit ||
			targets.forceNextFrame ||
			(clock.pendingUpdateMask != 0 && elapsedNs >= MIN_EMIT_INTERVAL_NS) ||
			(elapsedNs >= MAX_IDLE_INTERVAL_NS)

		if (!shouldEmit) return false

		val frame = freePool.poll()
		if (frame == null) {
			clock.droppedFrames++
			return false
		}
		val buf = frame.bytes

		// Commit seen timestamps
		clock.commitOpticalTick(0)
		clock.commitOpticalTick(1)
		clock.commitOpticalTick(2)
		clock.commitTick(3, tHip)
		clock.commitTick(4, tWai)
		clock.commitTick(5, tCh)
		clock.commitTick(6, tLul)
		clock.commitTick(7, tRul)
		clock.commitTick(8, tLll)
		clock.commitTick(9, tRll)
		clock.commitTick(10, tLua)
		clock.commitTick(11, tRua)

		var flags = clock.pendingUpdateMask and 0xFFF
		if (tH != null && tH.status.sendData && tH.hasPosition) flags = flags or (1 shl 12)
		if (tLh != null && tLh.status.sendData && tLh.hasPosition) flags = flags or (1 shl 13)
		if (tRh != null && tRh.status.sendData && tRh.hasPosition) flags = flags or (1 shl 14)
		if (tHip != null && tHip.status.sendData) flags = flags or (1 shl 15)
		if (tWai != null && tWai.status.sendData) flags = flags or (1 shl 16)
		if (tCh != null && tCh.status.sendData) flags = flags or (1 shl 17)
		if (tLul != null && tLul.status.sendData) flags = flags or (1 shl 18)
		if (tRul != null && tRul.status.sendData) flags = flags or (1 shl 19)
		if (tLll != null && tLll.status.sendData) flags = flags or (1 shl 20)
		if (tRll != null && tRll.status.sendData) flags = flags or (1 shl 21)
		if (tLua != null && tLua.status.sendData) flags = flags or (1 shl 22)
		if (tRua != null && tRua.status.sendData) flags = flags or (1 shl 23)
		if (skeleton.ikHeadingManager.isSpineIkActive()) flags = flags or (1 shl 24)
		if (skeleton.getPauseTracking()) flags = flags or (1 shl 25)
		if (optFromOpenVr[0]) flags = flags or (1 shl 26)
		if (optFromOpenVr[1]) flags = flags or (1 shl 27)
		if (optFromOpenVr[2]) flags = flags or (1 shl 28)

		clock.pendingUpdateMask = 0
		clock.lastEmitNs = nowNs
		targets.forceNextFrame = false

		buf.clear()
		// 1. Timing & Flags (24 B)
		buf.putLong(nowNs)
		buf.putLong(System.currentTimeMillis())
		buf.putInt(flags)
		buf.putInt(clock.resetCounter.get())

		// 2. 3 Native 6-DoF Devices (3 * 56 = 168 B)
		writeNative(buf, 0, tH, nowNs)
		writeNative(buf, 1, tLh, nowNs)
		writeNative(buf, 2, tRh, nowNs)

		// 3. 9 Physical IMUs (9 * 52 = 468 B)
		writeImu(buf, tHip, nowNs)
		writeImu(buf, tWai, nowNs)
		writeImu(buf, tCh, nowNs)
		writeImu(buf, tLul, nowNs)
		writeImu(buf, tRul, nowNs)
		writeImu(buf, tLll, nowNs)
		writeImu(buf, tRll, nowNs)
		writeImu(buf, tLua, nowNs)
		writeImu(buf, tRua, nowNs)

		// 4. Pre-RigidPIP Raw Open-Chain FK Snapshot (7 * 12 = 84 B)
		if (preClock !== clock) {
			capturePrePip()
		}
		for (i in 0 until N_OUT_JOINTS) {
			buf.putFloat(prePosX[i])
			buf.putFloat(prePosY[i])
			buf.putFloat(prePosZ[i])
		}

		// 5. Post-RigidPIP + Post-LegTweaks Computed Output Snapshot (7 * 12 = 84 B)
		writeVec3(buf, skeleton.computedChestTracker?.position ?: skeleton.chestTrackerBone.getTailPosition())
		writeVec3(buf, skeleton.waistBone.getTailPosition())
		writeVec3(buf, skeleton.computedHipTracker?.position ?: skeleton.hipTrackerBone.getTailPosition())
		writeVec3(buf, skeleton.computedLeftKneeTracker?.position ?: skeleton.leftKneeTrackerBone.getTailPosition())
		writeVec3(buf, skeleton.computedRightKneeTracker?.position ?: skeleton.rightKneeTrackerBone.getTailPosition())
		writeVec3(buf, skeleton.computedLeftFootTracker?.position ?: skeleton.leftFootTrackerBone.getTailPosition())
		writeVec3(buf, skeleton.computedRightFootTracker?.position ?: skeleton.rightFootTrackerBone.getTailPosition())

		// 6. Active Spine IK 12-float rotvec output (48 B)
		skeleton.ikHeadingManager.writeActiveSpineDeltasTo(buf)

		// 7. Sequence & drop counters (8 B) -> Total = 884 B
		buf.putInt(clock.seqNum++)
		buf.putInt(clock.droppedFrames)

		if (!enqueueFrame(frame, targets)) return false
		val writer = ioThread
		if (writer == null) {
			// A direct recorder without a watcher writes inline on its caller.
			if (manual.active) sessionLock.withLock { drain(manual) }
			if (calibration.active) drain(calibration)
		} else {
			LockSupport.unpark(writer)
		}
		return true
	}

	/** Optional tracker pool override for deterministic unit testing without a full VRServer. */
	@Volatile
	var fallbackTrackersOverride: List<Tracker>? = null

	private fun snapshotOptical(slot: Int, t: Tracker?) {
		if (t != null && t.opticalOpenVrActive) {
			val tickNs = t.copyRealOpticalSnapshot(optPos[slot], optRotXyzw[slot], optVel[slot], optAngVel[slot])
			optFromOpenVr[slot] = true
			optTickNs[slot] = tickNs
		} else {
			optFromOpenVr[slot] = false
			optTickNs[slot] = t?.lastDataTickNs ?: 0L
		}
	}

	private fun StreamClock.hasNewOpticalTick(slot: Int): Boolean {
		val tick = optTickNs[slot]
		return tick != 0L && tick != lastSeenTickNs[slot]
	}

	private fun StreamClock.commitOpticalTick(slot: Int) {
		val tick = optTickNs[slot]
		if (tick != 0L) lastSeenTickNs[slot] = tick
	}

	private fun StreamClock.hasNewTick(slot: Int, t: Tracker?): Boolean {
		if (t == null) return false
		val tick = t.lastDataTickNs
		return tick != 0L && tick != lastSeenTickNs[slot]
	}

	private fun StreamClock.commitTick(slot: Int, t: Tracker?) {
		if (t != null) {
			val tick = t.lastDataTickNs
			if (tick != 0L) lastSeenTickNs[slot] = tick
		}
	}

	private fun packetAgeMs(t: Tracker?, nowNs: Long): Float {
		if (t == null) return -1f
		val tick = t.lastDataTickNs
		if (tick == 0L) return -1f
		return ((nowNs - tick) * 1e-6).toFloat()
	}

	private fun accelAgeMs(t: Tracker?, nowNs: Long): Float {
		if (t == null) return -1f
		val tick = t.lastAccelTickNs
		if (tick == 0L) return -1f
		return ((nowNs - tick) * 1e-6).toFloat()
	}

	private fun writeVec3(buf: ByteBuffer, v: Vector3) {
		buf.putFloat(v.x)
		buf.putFloat(v.y)
		buf.putFloat(v.z)
	}

	private fun writeQuatXyzw(buf: ByteBuffer, q: Quaternion) {
		buf.putFloat(q.x)
		buf.putFloat(q.y)
		buf.putFloat(q.z)
		buf.putFloat(q.w)
	}

	private fun writeNative(buf: ByteBuffer, slot: Int, t: Tracker?, nowNs: Long) {
		if (t == null) {
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(1f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(-1f)
			return
		}
		if (optFromOpenVr[slot]) {
			val p = optPos[slot]
			val q = optRotXyzw[slot]
			val v = optVel[slot]
			val w = optAngVel[slot]
			buf.putFloat(p[0])
			buf.putFloat(p[1])
			buf.putFloat(p[2])
			buf.putFloat(q[0])
			buf.putFloat(q[1])
			buf.putFloat(q[2])
			buf.putFloat(q[3])
			buf.putFloat(v[0])
			buf.putFloat(v[1])
			buf.putFloat(v[2])
			buf.putFloat(w[0])
			buf.putFloat(w[1])
			buf.putFloat(w[2])
		} else {
			writeVec3(buf, t.position)
			writeQuatXyzw(buf, t.getRotation())
			buf.putFloat(t.rawOptLinVelX)
			buf.putFloat(t.rawOptLinVelY)
			buf.putFloat(t.rawOptLinVelZ)
			buf.putFloat(t.rawOptAngVelX)
			buf.putFloat(t.rawOptAngVelY)
			buf.putFloat(t.rawOptAngVelZ)
		}
		val tick = optTickNs[slot]
		buf.putFloat(if (tick == 0L) -1f else ((nowNs - tick) * 1e-6).toFloat())
	}

	private fun writeImu(buf: ByteBuffer, t: Tracker?, nowNs: Long) {
		if (t != null) {
			writeQuatXyzw(buf, t.getRawRotation())
			writeQuatXyzw(buf, t.getRotation())
			writeVec3(buf, t.getRawAcceleration())
			buf.putFloat(packetAgeMs(t, nowNs))
			buf.putFloat(accelAgeMs(t, nowNs))
		} else {
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(1f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(1f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(-1f)
			buf.putFloat(-1f)
		}
	}
}

package dev.slimevr.tracking.processor.skeleton

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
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
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Full-Rate (~200 Hz) Zero-GC Incoming-Data Binary Recorder + Offline Replay Tap.
 *
 * Captures every incoming tracker & native HMD/controller packet arrival directly from
 * `HumanSkeleton.updatePose()` with ZERO heap allocation and ZERO disk I/O on the
 * 1000 Hz `VRServer` thread:
 *   - Pre-allocated pool of 512 little-endian 776-byte `ByteBuffer`s (`freePool` <-> `writeQueue`).
 *   - Background daemon thread (`HighRateRecorder-IO`) polls `RECORD_ACTIVE` (or `RECORD_START`)
 *     every 250 ms and streams records to `rec_YYYY-MM-DD_HHMMSS.slimebin` + `.meta.json` +
 *     `_resets.jsonl`.
 *   - Event-driven capture: emits whenever ANY tracked IMU or native device has a new
 *     `Tracker.lastDataTickNs`, throttled only to a 5 ms (200 Hz) minimum interval so
 *     staggered packets across 9 trackers never produce duplicate 1000 Hz bloat (~9.3 MB/min).
 */
class HighRateRecorder(
	private val skeleton: HumanSkeleton,
	val outputDir: File = resolveOutputDir(),
	autoWatchTrigger: Boolean = (skeleton.humanPoseManager.server != null),
) {
	companion object {
		const val MAGIC = "SLIMEHR1"
		const val FORMAT_VERSION = 1
		const val HEADER_BYTES = 32
		const val RECORD_BYTES = 776
		const val N_NATIVE = 3
		const val N_IMU = 9
		const val N_OUT_JOINTS = 7

		private const val POOL_SIZE = 512
		private const val IO_BUF_BYTES = 65536
		private const val TRIGGER_POLL_MS = 250L

		/** Minimum spacing between emitted binary frames (5 ms = 200 Hz cap). */
		const val MIN_EMIT_INTERVAL_NS = 5_000_000L

		/** Heartbeat fallback if sensors are momentarily quiet (40 ms = 25 Hz). */
		const val MAX_IDLE_INTERVAL_NS = 40_000_000L

		const val ENV_RECORDER_DIR = "SLIMEVR_RECORDER_DIR"
		val DEFAULT_OUTPUT_DIR = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate")

		/**
		 * Resolves the recorder output directory from [envValue] (defaults to
		 * `SLIMEVR_RECORDER_DIR`), falling back to [DEFAULT_OUTPUT_DIR] when unset or blank.
		 */
		fun resolveOutputDir(envValue: String? = System.getenv(ENV_RECORDER_DIR)): File {
			val trimmed = envValue?.trim()
			return if (!trimmed.isNullOrEmpty()) File(trimmed) else DEFAULT_OUTPUT_DIR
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

		private fun containsAnyToken(text: String, tokens: Array<String>): Boolean {
			for (i in 0 until tokens.size) {
				if (text.contains(tokens[i], ignoreCase = true)) return true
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
				val matchesOther = n.contains(otherToken, ignoreCase = true) ||
					d.contains(otherToken, ignoreCase = true) ||
					n.contains(otherShort, ignoreCase = true) ||
					d.contains(otherShort, ignoreCase = true)
				val matchesSide = !matchesOther &&
					(
						n.contains(sideToken, ignoreCase = true) ||
							d.contains(sideToken, ignoreCase = true) ||
							n.contains(shortToken, ignoreCase = true) ||
							d.contains(shortToken, ignoreCase = true)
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

	private val freePool = ArrayBlockingQueue<ByteBuffer>(POOL_SIZE)
	private val writeQueue = ArrayBlockingQueue<ByteBuffer>(POOL_SIZE)
	private val resetQueue = ConcurrentLinkedQueue<String>()

	@Volatile
	var isRecording: Boolean = false
		private set

	@Volatile
	private var apiRecordingRequested: Boolean = false

	@Volatile
	private var shutdownRequested: Boolean = false

	@Volatile
	private var activeBinFile: File? = null

	@Volatile
	private var lastCompletedFileName: String? = null

	@Volatile
	private var activeMetaFile: File? = null

	@Volatile
	private var activeResetsFile: File? = null

	val currentBinFile: File?
		get() = activeBinFile

	val currentMetaFile: File?
		get() = activeMetaFile

	// VRServer-thread-only pre-allocated capture state (zero heap allocation per frame!)
	private val prePosX = FloatArray(N_OUT_JOINTS)
	private val prePosY = FloatArray(N_OUT_JOINTS)
	private val prePosZ = FloatArray(N_OUT_JOINTS)
	private var hasPreSnapshot: Boolean = false

	private val lastSeenTickNs = LongArray(N_NATIVE + N_IMU)
	private var pendingUpdateMask: Int = 0
	private var lastEmitNs: Long = 0L
	private var seqNum: Int = 0
	private var droppedFrames: Int = 0
	private var forceNextFrame: Boolean = true
	private val resetCounter = AtomicInteger(0)

	// Writer-thread-only file handles & session stats
	private var binOut: BufferedOutputStream? = null
	private var resetsOut: BufferedWriter? = null
	private var sessionFramesWritten: Long = 0L
	private var sessionStartNs: Long = 0L
	private var sessionStartWallMs: Long = 0L

	private var ioThread: Thread? = null
	private val sessionLock = Any()

	init {
		repeat(POOL_SIZE) {
			freePool.offer(ByteBuffer.allocate(RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN))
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
		shutdownRequested = true
		ioThread?.interrupt()
		ioThread = null
		synchronized(sessionLock) {
			closeSessionLocked()
		}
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
					val wantRecord = apiRecordingRequested || triggerPresent()
					if (wantRecord && !isRecording) {
						synchronized(sessionLock) {
							if (!isRecording) openSessionLocked(outputDir)
						}
					} else if (!wantRecord && isRecording) {
						synchronized(sessionLock) {
							if (isRecording) closeSessionLocked()
						}
					}
				}

				if (isRecording) {
					val buf = writeQueue.poll(20L, TimeUnit.MILLISECONDS)
					if (buf != null) {
						synchronized(sessionLock) {
							writeBufferLocked(buf)
							// Drain any additional queued frames in a single burst
							var next = writeQueue.poll()
							while (next != null) {
								writeBufferLocked(next)
								next = writeQueue.poll()
							}
							drainResetsLocked()
						}
					} else {
						synchronized(sessionLock) {
							drainResetsLocked()
						}
					}
				} else {
					Thread.sleep(50L)
				}
			} catch (e: InterruptedException) {
				break
			} catch (e: Throwable) {
				LogManager.severe("[HighRateRecorder] Writer loop error: ${e.message}")
				synchronized(sessionLock) {
					closeSessionLocked()
				}
				try {
					Thread.sleep(500L)
				} catch (_: InterruptedException) {
					break
				}
			}
		}
		synchronized(sessionLock) {
			closeSessionLocked()
		}
	}

	/**
	 * Starts a recording session directly (used by unit tests or programmatic callers).
	 */
	fun startSession(targetDir: File = outputDir): File {
		synchronized(sessionLock) {
			if (isRecording) closeSessionLocked()
			openSessionLocked(targetDir)
			return activeBinFile!!
		}
	}

	/**
	 * Flushes all queued frames & resets and closes the active recording cleanly.
	 */
	fun stopSession(): Long {
		synchronized(sessionLock) {
			return closeSessionLocked()
		}
	}

	/**
	 * Starts high-rate recording via UI/sideband API (compatible with Start/Stop .cmd scripts).
	 */
	fun startRecording(targetDir: File = outputDir): File {
		synchronized(sessionLock) {
			apiRecordingRequested = true
			if (!isRecording) {
				openSessionLocked(targetDir)
			}
			return activeBinFile!!
		}
	}

	/**
	 * Stops high-rate recording via UI/sideband API and removes any active trigger file.
	 */
	fun stopRecording(): Long {
		synchronized(sessionLock) {
			apiRecordingRequested = false
			try {
				File(outputDir, "RECORD_ACTIVE").delete()
				File(outputDir, "RECORD_START").delete()
			} catch (_: Exception) {
			}
			return closeSessionLocked()
		}
	}

	fun getElapsedSec(): Double {
		if (!isRecording || sessionStartNs == 0L) return 0.0
		return ((System.nanoTime() - sessionStartNs) * 1e-9).coerceAtLeast(0.0)
	}

	fun getFramesWritten(): Long = sessionFramesWritten

	fun getLastFileName(): String? = activeBinFile?.name ?: lastCompletedFileName

	private fun openSessionLocked(targetDir: File) {
		if (!targetDir.exists()) {
			targetDir.mkdirs()
		}
		val stamp = LocalDateTime.now().format(FILE_TS_FMT)
		var baseName = "rec_$stamp"
		var suffix = 0
		while (File(targetDir, "$baseName.slimebin").exists()) {
			suffix++
			baseName = "rec_${stamp}_$suffix"
		}

		val binFile = File(targetDir, "$baseName.slimebin")
		val metaFile = File(targetDir, "$baseName.meta.json")
		val resetsFile = File(targetDir, "${baseName}_resets.jsonl")

		// Clear stale buffers before opening
		var stale = writeQueue.poll()
		while (stale != null) {
			freePool.offer(stale)
			stale = writeQueue.poll()
		}
		resetQueue.clear()

		val bos = BufferedOutputStream(FileOutputStream(binFile), IO_BUF_BYTES)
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

		val rw = BufferedWriter(FileWriter(resetsFile, Charsets.UTF_8))

		sessionStartNs = System.nanoTime()
		sessionStartWallMs = System.currentTimeMillis()
		sessionFramesWritten = 0L

		// Reset VRServer capture counters
		lastSeenTickNs.fill(0L)
		pendingUpdateMask = 0
		lastEmitNs = 0L
		seqNum = 0
		droppedFrames = 0
		forceNextFrame = true
		resetCounter.set(0)

		activeBinFile = binFile
		activeMetaFile = metaFile
		activeResetsFile = resetsFile
		binOut = bos
		resetsOut = rw

		writeMetadataJson(metaFile, binFile.name, resetsFile.name, finished = false)

		isRecording = true
		LogManager.info("[HighRateRecorder] Recording started: ${binFile.absolutePath}")
	}

	private fun writeBufferLocked(buf: ByteBuffer) {
		val out = binOut
		if (out != null) {
			out.write(buf.array(), 0, RECORD_BYTES)
			sessionFramesWritten++
		}
		freePool.offer(buf)
	}

	private fun drainResetsLocked() {
		val rw = resetsOut ?: return
		var wroteAny = false
		var line = resetQueue.poll()
		while (line != null) {
			rw.write(line)
			rw.newLine()
			wroteAny = true
			line = resetQueue.poll()
		}
		if (wroteAny) rw.flush()
	}

	private fun closeSessionLocked(): Long {
		val wasRecording = isRecording
		isRecording = false

		// Drain any final frames already queued before stopping
		var next = writeQueue.poll()
		while (next != null) {
			writeBufferLocked(next)
			next = writeQueue.poll()
		}
		drainResetsLocked()

		val written = sessionFramesWritten
		val durS = if (sessionStartNs > 0L) maxOf(1e-6, (System.nanoTime() - sessionStartNs) * 1e-9) else 0.0
		val effHz = if (durS > 0.0) written / durS else 0.0

		try {
			binOut?.flush()
			binOut?.close()
		} catch (_: Throwable) {
		}
		binOut = null

		try {
			resetsOut?.flush()
			resetsOut?.close()
		} catch (_: Throwable) {
		}
		resetsOut = null

		val meta = activeMetaFile
		val bin = activeBinFile
		val resets = activeResetsFile
		if (bin != null) {
			lastCompletedFileName = bin.name
		}
		if (wasRecording && meta != null && bin != null && resets != null) {
			try {
				writeMetadataJson(meta, bin.name, resets.name, finished = true, framesWritten = written, durationS = durS, effectiveHz = effHz)
			} catch (_: Throwable) {
			}
			LogManager.info(
				"[HighRateRecorder] Recording stopped: %d frames, %.2f s, %.1f Hz (dropped=%d) -> %s"
					.format(written, durS, effHz, droppedFrames, bin.absolutePath),
			)
		}
		return written
	}

	private fun writeMetadataJson(
		metaFile: File,
		binName: String,
		resetsName: String,
		finished: Boolean,
		framesWritten: Long = 0L,
		durationS: Double = 0.0,
		effectiveHz: Double = 0.0,
	) {
		val hpm = skeleton.humanPoseManager
		val vrCfg = hpm.server?.configManager?.vrConfig
		val filterType = vrCfg?.filters?.type ?: "unknown"
		val filterAmount = vrCfg?.filters?.amount ?: 0f
		val yawResetSmoothTime = vrCfg?.resetsConfig?.yawResetSmoothTime ?: 0f
		val ltStrength = vrCfg?.legTweaks?.correctionStrength ?: 0.3f

		val sb = StringBuilder(2048)
		sb.append("{\n")
		sb.append("  \"format\": \"").append(MAGIC).append("\",\n")
		sb.append("  \"version\": ").append(FORMAT_VERSION).append(",\n")
		sb.append("  \"headerBytes\": ").append(HEADER_BYTES).append(",\n")
		sb.append("  \"recordBytes\": ").append(RECORD_BYTES).append(",\n")
		sb.append("  \"binFile\": \"").append(jsonEscape(binName)).append("\",\n")
		sb.append("  \"resetsFile\": \"").append(jsonEscape(resetsName)).append("\",\n")
		sb.append("  \"serverVersion\": \"").append(jsonEscape(serverVersion)).append("\",\n")
		sb.append("  \"startWallMs\": ").append(sessionStartWallMs).append(",\n")
		sb.append("  \"startNanoTime\": ").append(sessionStartNs).append(",\n")
		sb.append("  \"minEmitIntervalMs\": ").append(MIN_EMIT_INTERVAL_NS * 1e-6).append(",\n")
		sb.append("  \"finished\": ").append(finished).append(",\n")
		sb.append("  \"framesWritten\": ").append(framesWritten).append(",\n")
		sb.append("  \"droppedFrames\": ").append(droppedFrames).append(",\n")
		sb.append("  \"durationS\": ").append("%.6f".format(durationS)).append(",\n")
		sb.append("  \"effectiveHz\": ").append("%.3f".format(effectiveHz)).append(",\n")

		sb.append("  \"config\": {\n")
		sb.append("    \"filterType\": \"").append(jsonEscape(filterType)).append("\",\n")
		sb.append("    \"filterAmount\": ").append(filterAmount).append(",\n")
		sb.append("    \"yawResetSmoothTime\": ").append(yawResetSmoothTime).append(",\n")
		sb.append("    \"legTweaksCorrectionStrength\": ").append(ltStrength).append(",\n")
		sb.append("    \"rigidPipEnabled\": ").append(skeleton.analyticalSpine.enabled).append(",\n")
		sb.append("    \"rigidPipActive\": ").append(skeleton.analyticalSpine.isActive).append(",\n")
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
		val nativeTrackers = arrayOf(skeleton.headTracker, skeleton.leftHandTracker, skeleton.rightHandTracker)
		for (i in 0 until N_NATIVE) {
			val tr = nativeTrackers[i]
			sb.append("    {\"slot\": ").append(i)
				.append(", \"role\": \"").append(NATIVE_NAMES[i]).append("\"")
				.append(", \"name\": \"").append(jsonEscape(tr?.name ?: "")).append("\"")
				.append(", \"displayName\": \"").append(jsonEscape(tr?.displayName ?: "")).append("\"")
				.append(", \"connected\": ").append(tr != null && tr.status.sendData)
				.append(", \"hasPosition\": ").append(tr?.hasPosition ?: false)
				.append("}")
			sb.append(if (i + 1 < N_NATIVE) ",\n" else "\n")
		}
		sb.append("  ],\n")

		sb.append("  \"imuTrackers\": [\n")
		val imuTrackers = getImuTrackersSnapshot()
		for (i in 0 until N_IMU) {
			val tr = imuTrackers[i]
			val dev = tr?.device
			val udpDev = dev as? UDPDevice
			sb.append("    {\"slot\": ").append(i)
				.append(", \"role\": \"").append(IMU_NAMES[i]).append("\"")
				.append(", \"name\": \"").append(jsonEscape(tr?.name ?: "")).append("\"")
				.append(", \"displayName\": \"").append(jsonEscape(tr?.displayName ?: "")).append("\"")
				.append(", \"imuType\": \"").append(jsonEscape(tr?.imuType?.name ?: "")).append("\"")
				.append(", \"deviceOrigin\": \"").append(jsonEscape(dev?.origin?.name ?: "")).append("\"")
				.append(", \"protocolVersion\": ").append(udpDev?.protocolVersion ?: 0)
				.append(", \"firmwareVersion\": \"").append(jsonEscape(dev?.firmwareVersion ?: "")).append("\"")
				.append(", \"boardType\": \"").append(jsonEscape(dev?.boardType?.name ?: "")).append("\"")
				.append(", \"mcuType\": \"").append(jsonEscape(dev?.mcuType?.name ?: "")).append("\"")
				.append(", \"trackerNum\": ").append(tr?.trackerNum ?: -1)
				.append(", \"hasAcceleration\": ").append(tr?.hasAcceleration ?: false)
				.append(", \"magStatus\": \"").append(jsonEscape(tr?.magStatus?.name ?: "")).append("\"")
				.append(", \"connected\": ").append(tr != null && tr.status.sendData)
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

		metaFile.writeText(sb.toString(), Charsets.UTF_8)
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
	 */
	fun onResetEvent(type: String, source: String?) {
		val count = resetCounter.incrementAndGet()
		if (!isRecording) return
		forceNextFrame = true
		val nowNs = System.nanoTime()
		val wallMs = System.currentTimeMillis()
		val src = jsonEscape(source ?: "")
		resetQueue.offer(
			"{\"nanoTime\":$nowNs,\"wallMs\":$wallMs,\"resetCounter\":$count,\"type\":\"$type\",\"source\":\"$src\"}",
		)
	}

	/**
	 * Captures raw open-chain FK positions immediately BEFORE `rigidPip.update()`.
	 * Zero heap allocation! Single volatile boolean check when idle.
	 */
	fun capturePrePip() {
		if (!isRecording) {
			hasPreSnapshot = false
			return
		}
		storePre(0, skeleton.chestBone.getTailPosition())
		storePre(1, skeleton.waistBone.getTailPosition())
		storePre(2, skeleton.hipBone.getTailPosition())
		storePre(3, skeleton.leftUpperLegBone.getTailPosition())
		storePre(4, skeleton.rightUpperLegBone.getTailPosition())
		storePre(5, skeleton.leftFootBone.getTailPosition())
		storePre(6, skeleton.rightFootBone.getTailPosition())
		hasPreSnapshot = true
	}

	private fun storePre(slot: Int, v: Vector3) {
		prePosX[slot] = v.x
		prePosY[slot] = v.y
		prePosZ[slot] = v.z
	}

	/**
	 * Event-driven zero-GC capture at the END of `HumanSkeleton.updatePose()` (after `rigidPip`,
	 * `updateComputedTrackers`, and `legTweaks`).
	 *
	 * @param nowNsOverride Optional monotonic timestamp for deterministic unit testing.
	 * @param forceEmit When true, bypasses the 5 ms throttle and emits immediately.
	 */
	fun capturePostPose(nowNsOverride: Long? = null, forceEmit: Boolean = false): Boolean {
		if (!isRecording) return false

		val nowNs = nowNsOverride ?: System.nanoTime()

		// Check which of the 3 native + 9 IMU devices received a NEW packet since last emit
		val tH = skeleton.headTracker
		val fallbackList = fallbackTrackersOverride ?: skeleton.humanPoseManager.server?.allTrackers
		val tLh = resolveControllerTracker(skeleton, wantLeft = true, exclude = skeleton.rightHandTracker, allTrackersOverride = fallbackList)
		val tRh = resolveControllerTracker(skeleton, wantLeft = false, exclude = tLh, allTrackersOverride = fallbackList)

		val tHip = skeleton.hipTracker
		val tWai = skeleton.waistTracker
		val tCh = skeleton.chestTracker
		val tLul = skeleton.leftUpperLegTracker
		val tRul = skeleton.rightUpperLegTracker
		val tLll = skeleton.leftLowerLegTracker
		val tRll = skeleton.rightLowerLegTracker
		val tLua = skeleton.leftUpperArmTracker
		val tRua = skeleton.rightUpperArmTracker

		var newMask = 0
		if (hasNewTick(0, tH)) newMask = newMask or (1 shl 0)
		if (hasNewTick(1, tLh)) newMask = newMask or (1 shl 1)
		if (hasNewTick(2, tRh)) newMask = newMask or (1 shl 2)
		if (hasNewTick(3, tHip)) newMask = newMask or (1 shl 3)
		if (hasNewTick(4, tWai)) newMask = newMask or (1 shl 4)
		if (hasNewTick(5, tCh)) newMask = newMask or (1 shl 5)
		if (hasNewTick(6, tLul)) newMask = newMask or (1 shl 6)
		if (hasNewTick(7, tRul)) newMask = newMask or (1 shl 7)
		if (hasNewTick(8, tLll)) newMask = newMask or (1 shl 8)
		if (hasNewTick(9, tRll)) newMask = newMask or (1 shl 9)
		if (hasNewTick(10, tLua)) newMask = newMask or (1 shl 10)
		if (hasNewTick(11, tRua)) newMask = newMask or (1 shl 11)

		pendingUpdateMask = pendingUpdateMask or newMask

		val elapsedNs = if (lastEmitNs == 0L) Long.MAX_VALUE else (nowNs - lastEmitNs)
		val shouldEmit = forceEmit ||
			forceNextFrame ||
			(pendingUpdateMask != 0 && elapsedNs >= MIN_EMIT_INTERVAL_NS) ||
			(elapsedNs >= MAX_IDLE_INTERVAL_NS)

		if (!shouldEmit) return false

		val buf = freePool.poll()
		if (buf == null) {
			droppedFrames++
			return false
		}

		// Commit seen timestamps
		commitTick(0, tH)
		commitTick(1, tLh)
		commitTick(2, tRh)
		commitTick(3, tHip)
		commitTick(4, tWai)
		commitTick(5, tCh)
		commitTick(6, tLul)
		commitTick(7, tRul)
		commitTick(8, tLll)
		commitTick(9, tRll)
		commitTick(10, tLua)
		commitTick(11, tRua)

		var flags = pendingUpdateMask and 0xFFF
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

		pendingUpdateMask = 0
		lastEmitNs = nowNs
		forceNextFrame = false

		buf.clear()
		// 1. Timing & Flags (24 B)
		buf.putLong(nowNs)
		buf.putLong(System.currentTimeMillis())
		buf.putInt(flags)
		buf.putInt(resetCounter.get())

		// 2. 3 Native 6-DoF Devices (3 * 32 = 96 B)
		writeNative(buf, tH, nowNs)
		writeNative(buf, tLh, nowNs)
		writeNative(buf, tRh, nowNs)

		// 3. 9 Physical IMUs (9 * 48 = 432 B)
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
		if (!hasPreSnapshot) {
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

		// 7. Sequence & drop counters (8 B) -> Total = 776 B
		buf.putInt(seqNum++)
		buf.putInt(droppedFrames)

		if (ioThread != null) {
			if (!writeQueue.offer(buf)) {
				freePool.offer(buf)
				droppedFrames++
				return false
			}
		} else {
			// Synchronous flush path for unit tests when no background watcher thread is running
			synchronized(sessionLock) {
				writeBufferLocked(buf)
			}
		}
		return true
	}

	/** Optional tracker pool override for deterministic unit testing without a full VRServer. */
	@Volatile
	var fallbackTrackersOverride: List<Tracker>? = null

	private fun hasNewTick(slot: Int, t: Tracker?): Boolean {
		if (t == null) return false
		val tick = t.lastDataTickNs
		return tick != 0L && tick != lastSeenTickNs[slot]
	}

	private fun commitTick(slot: Int, t: Tracker?) {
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

	private fun writeNative(buf: ByteBuffer, t: Tracker?, nowNs: Long) {
		if (t != null) {
			writeVec3(buf, t.position)
			writeQuatXyzw(buf, t.getRotation())
			buf.putFloat(packetAgeMs(t, nowNs))
		} else {
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(0f)
			buf.putFloat(1f)
			buf.putFloat(-1f)
		}
	}

	private fun writeImu(buf: ByteBuffer, t: Tracker?, nowNs: Long) {
		if (t != null) {
			writeQuatXyzw(buf, t.getRawRotation())
			writeQuatXyzw(buf, t.getRotation())
			writeVec3(buf, t.getRawAcceleration())
			buf.putFloat(packetAgeMs(t, nowNs))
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
		}
	}
}

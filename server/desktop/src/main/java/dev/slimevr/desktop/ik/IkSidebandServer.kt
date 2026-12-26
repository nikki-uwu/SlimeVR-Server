package dev.slimevr.desktop.ik

import com.fasterxml.jackson.databind.JsonNode
import com.fasterxml.jackson.databind.ObjectMapper
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkThreadSchedulerHook
import io.eiren.util.logging.LogManager
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.charset.StandardCharsets
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Localhost-only HTTP + SSE Sideband API (`127.0.0.1:21111`) powered by built-in JDK 17
 * `com.sun.net.httpserver.HttpServer` (zero new external Gradle dependencies, zero SolarXR edits).
 *
 * Endpoints:
 *   - `GET  /`                           Minimal standalone HTML status & controls fallback page
 *   - `GET  /api/ik/status`              Current immutable 4 Hz [IkHeadingManager.IkStatusSnapshot] JSON
 *   - `GET  /api/ik/events`              Server-Sent Events (`text/event-stream`) at 4 Hz
 *   - `POST /api/ik/config`              Partial config toggle update -> atomic `ik_heading_config.yml`
 *   - `POST /api/ik/strap/reset`         Cold-reset online tracker position estimator ("I moved my straps")
 *   - `POST /api/ik/proportions/calibrate` `{"action":"start"|"stop"|"cancel"|"apply"|"dismiss","applyMounting"?:boolean}`
 *   - `POST /api/ik/recorder`            `{"action":"start"|"stop"}`
 *   - `POST /api/ik/mounting`            `{"action":"start"|"stop"|"cancel"}`
 *   - `POST /api/ik/setup`               `{"action":"start"|"stop"|"cancel"|"apply","applyMounting"?:boolean,"applySwaps"?:boolean}`
 *   - `POST /api/ik/alerts/dismiss`      `{"target":"shift"|"swap"|"all"}`
 *   - `POST /api/ik/alerts/fix-swap`     `{}`
 *   - `POST /api/ik/custom-driver-prompt-dismiss` `{}` (persists `customDriverPromptShown = true`)
 *   - `POST /api/ik/reset-learned`       Reset all SHARK learned state (keeps user toggles & tracker IDs)
 *   - `GET  /api/ik/support-summary`     Sanitized pure-ASCII support summary JSON `{"summary": "..."}`
 * Threading precondition: [taskDispatcher] MUST marshal mutating actions (such as
 * `/api/ik/mounting`, `/api/ik/proportions/calibrate`, `/api/ik/setup`, and `/api/ik/strap/reset`)
 * onto the `VRServer` pose thread whenever `HumanSkeleton.updatePose()` is active, because
 * [IkHeadingManager] and `BackgroundReferenceEstimator` assume pose-thread writer affinity.
 * Leaving [taskDispatcher] `null` executes directly on the HTTP thread and is only safe in
 * single-threaded unit tests without a concurrent pose loop.
 */
class IkSidebandServer @JvmOverloads constructor(
	private val managerProvider: () -> IkHeadingManager,
	private val taskDispatcher: ((Runnable) -> Unit)? = null,
	private val port: Int = DEFAULT_PORT,
	private val dispatchTimeoutMs: Long = DISPATCH_TIMEOUT_MS,
	private val calibrationDispatchTimeoutMs: Long = CALIBRATION_DISPATCH_TIMEOUT_MS,
	private val sseIntervalMs: Long = SSE_INTERVAL_MS,
) {
	companion object {
		const val DEFAULT_PORT = 21111
		private const val SSE_INTERVAL_MS = 250L
		private const val DISPATCH_TIMEOUT_MS = 5000L

		// Headroom for 24k-frame unified calibration batch dispatches.
		private const val CALIBRATION_DISPATCH_TIMEOUT_MS = 60000L
		private const val MAX_REQUEST_BYTES = 65536
		private const val MAX_SSE_CLIENTS = 16
	}

	private val mapper = ObjectMapper()
	private val running = AtomicBoolean(false)
	private val activeSseCount = AtomicInteger(0)
	private var server: HttpServer? = null
	private var executor: ExecutorService? = null

	private val sseCacheLock = Any()
	private var cachedSnapRef: IkHeadingManager.IkStatusSnapshot? = null
	private var cachedSseBytes: ByteArray = ByteArray(0)

	val boundPort: Int
		get() = server?.address?.port ?: -1

	val activeSseClients: Int
		get() = activeSseCount.get()

	private fun createExecutor(): ExecutorService = Executors.newCachedThreadPool { r ->
		Thread(
			{
				IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO)
				r.run()
			},
			"IkSideband-HTTP",
		).apply {
			isDaemon = true
			priority = Thread.MIN_PRIORITY + 1
		}
	}

	fun start(): Boolean {
		if (!running.compareAndSet(false, true)) return true
		return try {
			val exec = createExecutor()
			executor = exec
			val loopback = InetAddress.getByName("127.0.0.1")
			val srv = HttpServer.create(InetSocketAddress(loopback, port), 16)
			srv.executor = exec
			srv.createContext("/") { ex -> handleRoot(ex) }
			srv.createContext("/api/ik/status") { ex -> handleStatus(ex) }
			srv.createContext("/api/ik/events") { ex -> handleSse(ex) }
			srv.createContext("/api/ik/config") { ex -> handleConfigPost(ex) }
			srv.createContext("/api/ik/strap/reset") { ex -> handleStrapReset(ex) }
			srv.createContext("/api/ik/proportions/calibrate") { ex -> handleProportions(ex) }
			srv.createContext("/api/ik/recorder") { ex -> handleRecorder(ex) }
			srv.createContext("/api/ik/mounting") { ex -> handleMounting(ex) }
			srv.createContext("/api/ik/setup") { ex -> handleSetup(ex) }
			srv.createContext("/api/ik/alerts/dismiss") { ex -> handleAlertsDismiss(ex) }
			srv.createContext("/api/ik/alerts/fix-swap") { ex -> handleAlertsFixSwap(ex) }
			srv.createContext("/api/ik/custom-driver-prompt-dismiss") { ex -> handleCustomDriverPromptDismiss(ex) }
			srv.createContext("/api/ik/reset-learned") { ex -> handleResetLearned(ex) }
			srv.createContext("/api/ik/support-summary") { ex -> handleSupportSummary(ex) }
			srv.start()
			server = srv
			LogManager.info("[IkSideband] Listening strictly on http://127.0.0.1:${srv.address.port}")
			true
		} catch (e: Exception) {
			running.set(false)
			try {
				executor?.shutdownNow()
			} catch (_: Exception) {
			}
			executor = null
			LogManager.warning("[IkSideband] Failed to bind 127.0.0.1:$port (${e.message})")
			false
		}
	}

	fun stop() {
		if (!running.compareAndSet(true, false)) return
		try {
			server?.stop(0)
		} catch (_: Exception) {
		}
		server = null
		try {
			executor?.shutdownNow()
		} catch (_: Exception) {
		}
		executor = null
		synchronized(sseCacheLock) {
			cachedSnapRef = null
			cachedSseBytes = ByteArray(0)
		}
		LogManager.info("[IkSideband] Stopped")
	}

	private fun addCors(ex: HttpExchange) {
		val h = ex.responseHeaders
		h.set("Access-Control-Allow-Origin", "*")
		h.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		h.set("Access-Control-Allow-Headers", "Content-Type")
		h.set("Cache-Control", "no-store")
	}

	private fun handlePreflight(ex: HttpExchange): Boolean {
		addCors(ex)
		if (ex.requestMethod.equals("OPTIONS", ignoreCase = true)) {
			ex.sendResponseHeaders(204, -1)
			ex.close()
			return true
		}
		return false
	}

	private fun sendJson(ex: HttpExchange, status: Int, payload: Any) {
		val bytes = mapper.writeValueAsBytes(payload)
		ex.responseHeaders.set("Content-Type", "application/json; charset=utf-8")
		ex.sendResponseHeaders(status, bytes.size.toLong())
		ex.responseBody.use { it.write(bytes) }
	}

	private fun sendError(ex: HttpExchange, status: Int, msg: String) {
		sendJson(ex, status, mapOf("error" to msg))
	}

	private fun trySendError(ex: HttpExchange, status: Int, msg: String) {
		try {
			if (ex.responseCode < 0) {
				sendError(ex, status, msg)
			}
		} catch (_: Exception) {
		}
	}

	private fun safeClose(ex: HttpExchange) {
		try {
			ex.close()
		} catch (_: Exception) {
		}
	}

	private fun optBool(body: JsonNode, field: String): Boolean? {
		val n = body.get(field) ?: return null
		return if (n.isNull) null else n.asBoolean()
	}

	private fun optText(body: JsonNode, field: String): String? {
		val n = body.get(field) ?: return null
		return if (n.isNull) null else n.asText()
	}

	private fun <T> runOnServerThread(
		timeoutMs: Long = dispatchTimeoutMs,
		block: () -> T,
	): T {
		val disp = taskDispatcher
		if (disp == null) {
			return block()
		}
		val fut = CompletableFuture<T>()
		disp.invoke(
			Runnable {
				try {
					fut.complete(block())
				} catch (t: Throwable) {
					fut.completeExceptionally(t)
				}
			},
		)
		return fut.get(timeoutMs, TimeUnit.MILLISECONDS)
	}

	private fun handleDispatchException(ex: HttpExchange, e: Exception, fallbackStatus: Int = 400) {
		when (e) {
			is TimeoutException -> trySendError(ex, 504, "Server busy, operation timed out")

			is InterruptedException -> {
				Thread.currentThread().interrupt()
				trySendError(ex, 503, "Request interrupted")
			}

			is ExecutionException -> {
				val cause = e.cause
				val msg = cause?.message ?: e.message ?: "Internal server error"
				val st = if (cause is IllegalArgumentException) 400 else 500
				trySendError(ex, st, msg)
			}

			else -> trySendError(ex, fallbackStatus, e.message ?: "Bad request")
		}
	}

	private fun handleStatus(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("GET", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			sendJson(ex, 200, managerProvider().latestSnapshot)
		} catch (e: Exception) {
			trySendError(ex, 500, e.message ?: "Internal error")
		} finally {
			safeClose(ex)
		}
	}

	private fun getOrEncodeSseFrame(snap: IkHeadingManager.IkStatusSnapshot): ByteArray {
		synchronized(sseCacheLock) {
			if (cachedSnapRef === snap && cachedSseBytes.isNotEmpty()) {
				return cachedSseBytes
			}
			val json = mapper.writeValueAsString(snap)
			val frame = "data: $json\n\n".toByteArray(StandardCharsets.UTF_8)
			cachedSnapRef = snap
			cachedSseBytes = frame
			return frame
		}
	}

	private fun handleSse(ex: HttpExchange) {
		var registered = false
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("GET", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			if (activeSseCount.incrementAndGet() > MAX_SSE_CLIENTS) {
				activeSseCount.decrementAndGet()
				sendError(ex, 503, "Too many SSE clients")
				return
			}
			registered = true
			var seenSchedGen = -1
			val h = ex.responseHeaders
			h.set("Content-Type", "text/event-stream; charset=utf-8")
			h.set("Connection", "keep-alive")
			h.set("Cache-Control", "no-cache")
			ex.sendResponseHeaders(200, 0)
			val out = ex.responseBody
			while (running.get()) {
				val curGen = IkThreadSchedulerHook.configGeneration.get()
				if (curGen != seenSchedGen) {
					seenSchedGen = curGen
					IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_IO)
				}
				val frame = getOrEncodeSseFrame(managerProvider().latestSnapshot)
				out.write(frame)
				out.flush()
				Thread.sleep(sseIntervalMs)
			}
		} catch (_: Exception) {
			// Client disconnected or server shutting down
		} finally {
			if (registered) {
				activeSseCount.decrementAndGet()
			}
			try {
				ex.close()
			} catch (_: Exception) {
			}
		}
	}

	private fun readBodyJson(ex: HttpExchange): JsonNode {
		val buf = ByteArray(MAX_REQUEST_BYTES + 1)
		var total = 0
		val inp = ex.requestBody
		while (total < buf.size) {
			val r = inp.read(buf, total, buf.size - total)
			if (r < 0) break
			total += r
		}
		if (total > MAX_REQUEST_BYTES) {
			throw IllegalArgumentException("Request body too large")
		}
		if (total == 0) return mapper.createObjectNode()
		return mapper.readTree(buf, 0, total)
	}

	private fun handleConfigPost(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val ah = optBool(body, "autoHeadingEnabled")
			val st = optBool(body, "strapAdaptationEnabled")
			val sp = optBool(body, "rigidSpineIkEnabled")
			val ws = optBool(body, "warmStartStraps")
			val dp = optBool(body, "proportionsPromptDismissed")
			val li = optBool(body, "lowImpactScheduling")
			val sm = optText(body, "spineIkMode")
			val om = optBool(body, "onlineMountingEnabled")
			val sd = optBool(body, "seatedDriftEnabled")
			val bg = optBool(body, "backgroundReferenceEstimatorEnabled")
			val sh = optBool(body, "sharkEnabled")
			val snap = runOnServerThread {
				managerProvider().updateConfigPatch(ah, st, sp, ws, dp, li, sm, om, sd, bg, sh)
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleStrapReset(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val snap = runOnServerThread {
				managerProvider().resetStrapsCold()
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 500)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleProportions(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val action = optText(body, "action") ?: ""
			if (action.isBlank()) {
				sendError(ex, 400, "Missing action")
				return
			}
			val applyMounting = optBool(body, "applyMounting") ?: true
			val applySwaps = optBool(body, "applySwaps") ?: false
			val snap = runOnServerThread(calibrationDispatchTimeoutMs) {
				managerProvider().handleProportionsAction(action, applyMounting, applySwaps)
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleRecorder(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val action = optText(body, "action") ?: ""
			if (action.isBlank()) {
				sendError(ex, 400, "Missing action")
				return
			}
			val snap = runOnServerThread {
				managerProvider().handleRecorderAction(action)
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleMounting(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val action = optText(body, "action")?.lowercase() ?: ""
			if (action != "start" && action != "stop" && action != "cancel" && action != "apply") {
				sendError(ex, 400, "Invalid action (expected start|stop|cancel|apply)")
				return
			}
			val applySwaps = optBool(body, "applySwaps") ?: false
			// Precondition: production callers provide a VRServer pose-thread taskDispatcher so
			// handleMountingAction / onMountingReset never races ingestFromSkeleton.
			val snap = runOnServerThread(calibrationDispatchTimeoutMs) {
				managerProvider().handleMountingAction(action, applySwaps)
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleSetup(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val action = optText(body, "action")?.lowercase() ?: ""
			if (action != "start" && action != "stop" && action != "cancel" && action != "apply") {
				sendError(ex, 400, "Invalid action (expected start|stop|cancel|apply)")
				return
			}
			val applyMounting = optBool(body, "applyMounting") ?: true
			val applySwaps = optBool(body, "applySwaps")
			val snap = runOnServerThread(calibrationDispatchTimeoutMs) {
				managerProvider().handleFirstTimeSetupAction(action, applyMounting, applySwaps)
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleAlertsDismiss(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			val body = readBodyJson(ex)
			val target = optText(body, "target")?.lowercase() ?: ""
			if (target != "shift" && target != "swap" && target != "all") {
				sendError(ex, 400, "Invalid target (expected shift|swap|all)")
				return
			}
			val snap = runOnServerThread {
				val mgr = managerProvider()
				when (target) {
					"shift" -> mgr.dismissShiftAlert()

					"swap" -> mgr.dismissSwapAlert()

					else -> {
						mgr.dismissShiftAlert()
						mgr.dismissSwapAlert()
					}
				}
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleAlertsFixSwap(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			readBodyJson(ex)
			val snap = runOnServerThread {
				managerProvider().applyLiveSwapFix()
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleCustomDriverPromptDismiss(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals("POST", ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			readBodyJson(ex)
			val snap = runOnServerThread {
				managerProvider().dismissCustomDriverPrompt()
			}
			sendJson(ex, 200, snap)
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 400)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleSimpleDispatch(ex: HttpExchange, method: String, timeoutMs: Long, block: () -> Any) {
		try {
			if (handlePreflight(ex)) return
			if (!ex.requestMethod.equals(method, ignoreCase = true)) {
				sendError(ex, 405, "Method Not Allowed")
				return
			}
			sendJson(ex, 200, runOnServerThread(timeoutMs, block))
		} catch (e: Exception) {
			handleDispatchException(ex, e, fallbackStatus = 500)
		} finally {
			safeClose(ex)
		}
	}

	private fun handleResetLearned(ex: HttpExchange) = handleSimpleDispatch(ex, "POST", calibrationDispatchTimeoutMs) {
		managerProvider().resetAllLearnedState()
	}

	private fun handleSupportSummary(ex: HttpExchange) = handleSimpleDispatch(ex, "GET", dispatchTimeoutMs) {
		mapOf("summary" to managerProvider().buildSupportSummary())
	}

	private fun handleRoot(ex: HttpExchange) {
		try {
			if (handlePreflight(ex)) return
			if (ex.requestURI.path != "/") {
				sendError(ex, 404, "Not Found")
				return
			}
			val html = FALLBACK_HTML.toByteArray(StandardCharsets.UTF_8)
			ex.responseHeaders.set("Content-Type", "text/html; charset=utf-8")
			ex.sendResponseHeaders(200, html.size.toLong())
			ex.responseBody.use { it.write(html) }
		} catch (e: Exception) {
			trySendError(ex, 500, e.message ?: "Internal error")
		} finally {
			safeClose(ex)
		}
	}
}

private val FALLBACK_HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SlimeVR Unified IK &amp; Heading Status</title>
<style>
  body { font-family: system-ui, sans-serif; background: #14161a; color: #e6e9ef; max-width: 780px; margin: 24px auto; padding: 0 16px; }
  .card { background: #1e222a; border: 1px solid #2e3440; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }
  button { background: #4c7bf4; color: #fff; border: 0; border-radius: 6px; padding: 8px 12px; margin-right: 8px; cursor: pointer; }
  button.sec { background: #3b4252; }
  pre { background: #111317; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; }
</style>
</head>
<body>
<h2>SlimeVR Unified IK &amp; Heading Recovery (Localhost Sideband)</h2>
<div class="card">
  <button onclick="toggle('autoHeadingEnabled')">Toggle Auto-Heading</button>
  <button onclick="toggle('strapAdaptationEnabled')">Toggle Tracker Position Estimator</button>
  <button onclick="toggle('rigidSpineIkEnabled')">Toggle Rigid Spine IK</button>
  <button onclick="toggle('onlineMountingEnabled')">Toggle Online Mounting Adaptation</button>
  <button onclick="toggle('seatedDriftEnabled')">Toggle Seated Drift Pre-Comp</button>
  <button class="sec" onclick="post('/api/ik/strap/reset',{})">I Moved My Straps</button>
</div>
<div class="card"><pre id="out">Connecting...</pre></div>
<script>
let last = null;
async function post(u, b) {
  const r = await fetch(u, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(b) });
  last = await r.json();
  render(last);
}
function toggle(k) { if (!last) return; const p = {}; p[k] = !last.config[k]; post('/api/ik/config', p); }
function render(d) { document.getElementById('out').textContent = JSON.stringify(d, null, 2); }
const es = new EventSource('/api/ik/events');
es.onmessage = (e) => { last = JSON.parse(e.data); render(last); };
</script>
</body>
</html>
""".trimIndent()

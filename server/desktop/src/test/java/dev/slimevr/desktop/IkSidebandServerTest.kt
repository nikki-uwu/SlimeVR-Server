package dev.slimevr.desktop

import com.fasterxml.jackson.databind.ObjectMapper
import dev.slimevr.desktop.ik.IkSidebandServer
import dev.slimevr.desktop.platform.windows.WindowsThreadScheduler
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path

class IkSidebandServerTest {

	private val mapper = ObjectMapper()

	private fun request(port: Int, method: String, path: String, body: String? = null): Pair<Int, String> {
		val conn = URL("http://127.0.0.1:$port$path").openConnection() as HttpURLConnection
		conn.requestMethod = method
		conn.connectTimeout = 3000
		conn.readTimeout = 3000
		if (body != null) {
			conn.doOutput = true
			conn.setRequestProperty("Content-Type", "application/json")
			conn.outputStream.use { it.write(body.toByteArray(StandardCharsets.UTF_8)) }
		}
		val code = conn.responseCode
		val stream = if (code in 200..299) conn.inputStream else conn.errorStream
		val text = stream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() } ?: ""
		conn.disconnect()
		return code to text
	}

	@Test
	fun testAllRestSseEndpointsAndAtomicConfigPersistence(@TempDir tmpDir: Path) {
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val hpm = HumanPoseManager(emptyList())
		val skel = HumanSkeleton(hpm, emptyList())
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		val srv = IkSidebandServer(managerProvider = { mgr }, taskDispatcher = null, port = 0)

		assertTrue(srv.start(), "IkSidebandServer failed to start on ephemeral localhost port")
		val port = srv.boundPort
		assertTrue(port > 0)

		try {
			// 1. GET / minimal fallback HTML page
			val (cRoot, html) = request(port, "GET", "/")
			assertEquals(200, cRoot)
			assertTrue(html.contains("SlimeVR Unified IK"))

			// 2. GET /api/ik/status + verify trackerVisuals (all 9 physical IMUs!)
			val (cSt, stJson) = request(port, "GET", "/api/ik/status")
			assertEquals(200, cSt)
			val node = mapper.readTree(stJson)
			assertEquals(1, node.get("schemaVersion").asInt())
			assertTrue(node.get("config").get("autoHeadingEnabled").asBoolean())
			assertTrue(node.get("config").get("rigidSpineIkEnabled").asBoolean())
			assertEquals("RAW_DEFAULT", node.get("proportions").get("status").asText())
			assertTrue(node.get("proportions").get("eyeHeightCm").asDouble() > 140.0)
			assertTrue(node.get("proportions").get("estimatedFullHeightCm").asDouble() > 150.0)
			assertTrue(node.get("proportions").get("shouldPrompt").asBoolean())
			val visuals = node.get("trackerVisuals")
			assertEquals(9, visuals.size(), "trackerVisuals must contain all 9 physical IMUs")
			assertEquals("HIP", visuals[0].get("bodyPart").asText())
			assertEquals(3, visuals[0].get("localOffsetMeters").size())
			assertEquals(3, visuals[0].get("worldPos").size())
			assertEquals(4, visuals[0].get("worldRot").size())
			assertEquals(4, visuals[0].get("pcbLocalRot").size())

			// 3. POST /api/ik/config -> atomic YAML persistence + live module state update
			val (cCfg, cfgResp) = request(
				port,
				"POST",
				"/api/ik/config",
				"""{"autoHeadingEnabled":false,"rigidSpineIkEnabled":false,"proportionsPromptDismissed":true}""",
			)
			assertEquals(200, cCfg)
			val cfgNode = mapper.readTree(cfgResp)
			assertFalse(cfgNode.get("config").get("autoHeadingEnabled").asBoolean())
			assertFalse(cfgNode.get("config").get("rigidSpineIkEnabled").asBoolean())
			assertFalse(cfgNode.get("proportions").get("shouldPrompt").asBoolean())
			assertFalse(mgr.autoHeading.enabled)
			assertFalse(mgr.analyticalSpine.enabled)
			assertTrue(Files.exists(cfgPath), "ik_heading_config.yml must be saved atomically")

			// Verify reload roundtrip from disk
			val mgrReloaded = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
			assertFalse(mgrReloaded.configManager.config.autoHeadingEnabled)
			assertFalse(mgrReloaded.configManager.config.rigidSpineIkEnabled)
			assertTrue(mgrReloaded.configManager.config.proportionsPromptDismissed)

			// 4. POST /api/ik/strap/reset
			val (cRst, rstResp) = request(port, "POST", "/api/ik/strap/reset", "{}")
			assertEquals(200, cRst)
			assertEquals(0, mapper.readTree(rstResp).get("strapSelfId").get("nGreen").asInt())

			// 5. POST /api/ik/proportions/calibrate start -> cancel
			val (cP1, p1Resp) = request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"start"}""")
			assertEquals(200, cP1)
			assertEquals("CAPTURING", mapper.readTree(p1Resp).get("proportions").get("captureState").asText())
			assertTrue(mgr.analyticalSpine.pausedForAutoBone)
			val (cP2, p2Resp) = request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"cancel"}""")
			assertEquals(200, cP2)
			assertEquals("IDLE", mapper.readTree(p2Resp).get("proportions").get("captureState").asText())
			assertFalse(mgr.analyticalSpine.pausedForAutoBone)
			val (cP3, p3Resp) = request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"apply","applyMounting":false}""")
			assertEquals(200, cP3)
			assertEquals("IDLE", mapper.readTree(p3Resp).get("proportions").get("captureState").asText())

			// 5b. Verify "mounting" JSON schema in GET /api/ik/status + POST /api/ik/mounting start -> cancel / stop
			val mntInit = node.get("mounting")
			assertEquals("IDLE", mntInit.get("state").asText())
			assertFalse(mntInit.get("standLocked").asBoolean())
			assertEquals(0, mntInit.get("walkFwdSamples").asInt())
			assertEquals(0, mntInit.get("confidentCount").asInt())
			assertTrue(mntInit.get("perTracker").isArray)

			val (cM1, m1Resp) = request(port, "POST", "/api/ik/mounting", """{"action":"start"}""")
			assertEquals(200, cM1)
			assertEquals("SETTLING", mapper.readTree(m1Resp).get("mounting").get("state").asText())
			assertTrue(mgr.autoHeading.pausedForCalibration)

			val (cM2, m2Resp) = request(port, "POST", "/api/ik/mounting", """{"action":"cancel"}""")
			assertEquals(200, cM2)
			assertEquals("IDLE", mapper.readTree(m2Resp).get("mounting").get("state").asText())
			assertFalse(mgr.autoHeading.pausedForCalibration)
			assertEquals(0, mgr.mounting.bufferedFrameCount)

			val (cM3, _) = request(port, "POST", "/api/ik/mounting", """{"action":"start"}""")
			assertEquals(200, cM3)
			val (cM4, m4Resp) = request(port, "POST", "/api/ik/mounting", """{"action":"stop"}""")
			assertEquals(200, cM4)
			val m4Node = mapper.readTree(m4Resp).get("mounting")
			assertEquals("IDLE", m4Node.get("state").asText())
			assertFalse(mgr.autoHeading.pausedForCalibration)
			assertTrue(m4Node.get("lastResult").has("summary"))
			assertEquals(0, m4Node.get("lastResult").get("appliedCount").asInt())

			val (cMBad, _) = request(port, "POST", "/api/ik/mounting", """{"action":"bogus"}""")
			assertEquals(400, cMBad)

			// 6. GET /api/ik/events SSE stream delivers valid JSON data line immediately
			val sseConn = URL("http://127.0.0.1:$port/api/ik/events").openConnection() as HttpURLConnection
			sseConn.requestMethod = "GET"
			sseConn.connectTimeout = 3000
			sseConn.readTimeout = 3000
			assertEquals(200, sseConn.responseCode)
			BufferedReader(InputStreamReader(sseConn.inputStream, StandardCharsets.UTF_8)).use { br ->
				val line = br.readLine()
				assertTrue(line != null && line.startsWith("data: "), "Expected SSE data line, got: $line")
				val evJson = mapper.readTree(line.removePrefix("data: "))
				assertEquals(1, evJson.get("schemaVersion").asInt())
				assertEquals(9, evJson.get("trackerVisuals").size())
				assertEquals("IDLE", evJson.get("mounting").get("state").asText())
			}
			sseConn.disconnect()
		} finally {
			srv.stop()
			mgr.shutdown()
		}
	}

	@Test
	fun testPcbLocalRotAndVisualOffsetUseRawPcbNormal(@TempDir tmpDir: Path) {
		val lShin = Tracker(
			device = null,
			id = 5,
			name = "lshin",
			trackerPosition = TrackerPosition.LEFT_LOWER_LEG,
			hasRotation = true,
			allowReset = true,
			allowMounting = true,
		).apply {
			status = TrackerStatus.OK
			// Physical PCB rotated -78.8 deg around Y (outer-left-forward) with raw gyroFix
			val qRaw = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(-78.8).toFloat(), 0f).toQuaternion().unit()
			setRotation(qRaw)
			resetsHandler.mountingOrientation = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(78.8).toFloat(), 0f).toQuaternion().unit()
		}
		val hpm = HumanPoseManager(listOf(lShin))
		val skel = HumanSkeleton(hpm, listOf(lShin))
		skel.updatePose()
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		try {
			val snap = mgr.forceRefreshSnapshot()
			val shinVis = snap.trackerVisuals.first { it.bodyPart == "LEFT_LOWER_LEG" }
			assertTrue(shinVis.connected)
			val expectedWorld = (lShin.resetsHandler.getWorldHeadingFix() * lShin.getRawRotation()).unit()
			val expectedLocal = (skel.leftLowerLegBone.getGlobalRotation().inv() * expectedWorld).unit()
			assertEquals(expectedWorld.x.toDouble(), shinVis.worldRot[0], 1e-4)
			assertEquals(expectedWorld.y.toDouble(), shinVis.worldRot[1], 1e-4)
			assertEquals(expectedWorld.z.toDouble(), shinVis.worldRot[2], 1e-4)
			assertEquals(expectedWorld.w.toDouble(), shinVis.worldRot[3], 1e-4)
			assertEquals(expectedLocal.x.toDouble(), shinVis.pcbLocalRot[0], 1e-4)
			assertEquals(expectedLocal.y.toDouble(), shinVis.pcbLocalRot[1], 1e-4)
			assertEquals(expectedLocal.z.toDouble(), shinVis.pcbLocalRot[2], 1e-4)
			assertEquals(expectedLocal.w.toDouble(), shinVis.pcbLocalRot[3], 1e-4)
			// Visual offset should point outward along pcbLocalRot's +Z horizontal normal (~-0.98 X, +0.19 Z) with shin radius 3.5 cm
			val rHz = kotlin.math.hypot(shinVis.localOffsetMeters[0], shinVis.localOffsetMeters[2])
			assertEquals(0.035, rHz, 1e-3)
			assertTrue(shinVis.localOffsetMeters[0] < -0.030, "Expected outer-left -X offset, got ${shinVis.localOffsetMeters[0]}")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testSseClientConnectDisconnectZeroLeak(@TempDir tempDir: Path) {
		val hpm = HumanPoseManager(emptyList())
		val skel = HumanSkeleton(hpm, emptyList())
		val mgr = IkHeadingManager(skel, configPath = tempDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		val server = IkSidebandServer({ mgr }, port = 0)
		assertTrue(server.start(), "IkSidebandServer failed to bind ephemeral port")
		val port = server.boundPort
		try {
			repeat(4) {
				repeat(5) {
					val conn = URL("http://127.0.0.1:$port/api/ik/events").openConnection() as HttpURLConnection
					conn.connectTimeout = 2000
					conn.readTimeout = 2000
					conn.requestMethod = "GET"
					assertEquals(200, conn.responseCode)
					BufferedReader(InputStreamReader(conn.inputStream, StandardCharsets.UTF_8)).use { br ->
						val line = br.readLine()
						assertTrue(line != null && line.startsWith("data: "), "Expected initial SSE data line, got $line")
					}
					conn.disconnect()
				}
				Thread.sleep(350)
			}
			Thread.sleep(500)
			val remaining = server.activeSseClients
			assertEquals(0, remaining, "SSE clients leaked after 20 rapid connect/disconnect cycles: remaining=$remaining")
		} finally {
			server.stop()
			mgr.shutdown()
		}
	}

	@Test
	fun testWindowsThreadSchedulerLiveAndAllCoreTopologies() {
		WindowsThreadScheduler.install()
		val livePlan = WindowsThreadScheduler.getOrDiscoverPlan()
		if (WindowsThreadScheduler.isWindows()) {
			assertTrue(livePlan != null && livePlan.backgroundAffinityMask != 0L, "Live Windows plan must have non-zero bg mask")
			val resBg = WindowsThreadScheduler.applyToCurrentThread(WindowsThreadScheduler.ThreadRole.BACKGROUND_IO)
			val resMain = WindowsThreadScheduler.applyToCurrentThread(WindowsThreadScheduler.ThreadRole.LATENCY_CRITICAL_SERVER)
			assertTrue(resBg.applied, "Background thread policy should apply on Windows")
			assertTrue(resMain.applied, "Main loop ideal-core policy should apply on Windows")
		}

		// 1. Intel hybrid (8 P-cores + 8 E-cores) -> background threads land strictly within E-cores (zero P-cores)!
		val hybridCores = (0 until 8).map { i ->
			WindowsThreadScheduler.PhysicalCoreInfo(i, (3L shl (i * 2)), i * 2, efficiencyClass = 1)
		} +
			(0 until 8).map { i ->
				WindowsThreadScheduler.PhysicalCoreInfo(8 + i, (1L shl (16 + i)), 16 + i, efficiencyClass = 0)
			}
		val pHybrid = WindowsThreadScheduler.computePlacementPlan(hybridCores, emptyList(), 0xFFFFFFL)
		assertTrue(pHybrid.hasHybridEfficiency)
		assertTrue(pHybrid.backgroundAffinityMask != 0L)
		assertEquals(0L, pHybrid.backgroundAffinityMask and 0x00FFFFL, "Hybrid bg mask must stay completely off P-cores")
		assertEquals(pHybrid.backgroundAffinityMask, pHybrid.backgroundAffinityMask and 0xFF0000L)

		// 2. Dual-CCD X3D (96 MB L3 CCD0 + 32 MB L3 CCD1) -> background threads stay completely off V-Cache CCD0!
		val x3dCores = (0 until 16).map { i ->
			WindowsThreadScheduler.PhysicalCoreInfo(i, (3L shl (i * 2)), i * 2, efficiencyClass = 0)
		}
		val x3dL3 = listOf(
			WindowsThreadScheduler.L3CacheDomain(96L * 1024 * 1024, 0x0000FFFFL),
			WindowsThreadScheduler.L3CacheDomain(32L * 1024 * 1024, 0xFFFF0000L),
		)
		val pX3d = WindowsThreadScheduler.computePlacementPlan(x3dCores, x3dL3, 0xFFFFFFFFL)
		assertTrue(pX3d.backgroundAffinityMask != 0L)
		assertEquals(0L, pX3d.backgroundAffinityMask and 0x0000FFFFL, "X3D bg mask must stay completely off 96 MB V-Cache CCD0")
		assertEquals(pX3d.backgroundAffinityMask, pX3d.backgroundAffinityMask and 0xFFFF0000L)

		// 3. Single-CCD 8-core SMT -> background avoids Core 0!
		val singleCores = (0 until 8).map { i ->
			WindowsThreadScheduler.PhysicalCoreInfo(i, (3L shl (i * 2)), i * 2, efficiencyClass = 0)
		}
		val pSingle = WindowsThreadScheduler.computePlacementPlan(singleCores, emptyList(), 0xFFFFL)
		assertTrue((pSingle.backgroundAffinityMask and 0x3L) == 0L, "Background mask must avoid Core 0")
		assertTrue(pSingle.backgroundAffinityMask != 0L)
	}

	@Test
	fun testSidebandConfigSpineModeAlwaysAnalytical(@TempDir tempDir: Path) {
		val hpm = HumanPoseManager(emptyList())
		val skel = HumanSkeleton(hpm, emptyList())
		val mgr = IkHeadingManager(skel, configPath = tempDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		val server = IkSidebandServer({ mgr }, port = 0)
		assertTrue(server.start())
		val port = server.boundPort
		try {
			val (c0, b0) = request(port, "GET", "/api/ik/status")
			assertEquals(200, c0)
			val s0 = mapper.readTree(b0)
			assertEquals(IkHeadingConfig.SPINE_MODE_ANALYTICAL, s0.get("config").get("spineIkMode").asText())
			assertEquals(IkHeadingConfig.SPINE_MODE_ANALYTICAL, s0.get("rigidSpineIk").get("mode").asText())

			// Legacy mode strings sanitize cleanly back to ANALYTICAL
			val (c1, b1) = request(port, "POST", "/api/ik/config", """{"spineIkMode":"NEURAL_V3"}""")
			assertEquals(200, c1)
			val s1 = mapper.readTree(b1)
			assertEquals(IkHeadingConfig.SPINE_MODE_ANALYTICAL, s1.get("config").get("spineIkMode").asText())
			assertEquals(IkHeadingConfig.SPINE_MODE_ANALYTICAL, s1.get("rigidSpineIk").get("mode").asText())
		} finally {
			server.stop()
			mgr.shutdown()
		}
	}
}

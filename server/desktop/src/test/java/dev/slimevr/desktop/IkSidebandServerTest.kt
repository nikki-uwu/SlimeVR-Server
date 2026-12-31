package dev.slimevr.desktop

import com.fasterxml.jackson.databind.ObjectMapper
import dev.slimevr.desktop.ik.IkSidebandServer
import dev.slimevr.desktop.platform.windows.WindowsThreadScheduler
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.BoardType
import dev.slimevr.tracking.trackers.udp.IMUType
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.URL
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path

class IkSidebandServerTest {
	private val packetTime = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }

	private fun stampPackets(all: List<Tracker>, now: Long) {
		for (sensor in all) if (sensor.status.sendData) packetTime.setLong(sensor, now)
	}

	private fun awaitSolver(mgr: IkHeadingManager, now: Long = System.nanoTime()) {
		val limit = System.nanoTime() + 30_000_000_000L
		while (mgr.autoHeading.pausedForCalibration) {
			check(System.nanoTime() < limit)
			Thread.sleep(2)
			mgr.preUpdatePose(now)
		}
		mgr.forceRefreshSnapshot()
	}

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
			assertTrue(node.get("config").get("sharkEnabled").asBoolean())
			assertTrue(node.get("config").get("autoHeadingEnabled").asBoolean())
			assertTrue(node.get("config").get("rigidSpineIkEnabled").asBoolean())
			assertTrue(node.get("config").get("seatedDriftEnabled").asBoolean())
			assertTrue(node.get("seatedDrift").get("enabled").asBoolean())
			assertEquals(9, node.get("seatedDrift").get("estDriftDpm").size())
			assertFalse(node.get("sessionShift").get("shiftDetected").asBoolean())
			assertFalse(node.get("liveSwap").get("active").asBoolean())
			assertEquals(-1, node.get("liveSwap").get("roleA").asInt())
			assertEquals(-1, node.get("liveSwap").get("roleB").asInt())
			assertEquals("IDLE", node.get("firstTimeSetup").get("state").asText())
			assertFalse(node.get("filteringWarning").asBoolean())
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
				"""{"autoHeadingEnabled":false,"rigidSpineIkEnabled":false,"seatedDriftEnabled":false,"proportionsPromptDismissed":true}""",
			)
			assertEquals(200, cCfg)
			val cfgNode = mapper.readTree(cfgResp)
			assertFalse(cfgNode.get("config").get("autoHeadingEnabled").asBoolean())
			assertFalse(cfgNode.get("config").get("rigidSpineIkEnabled").asBoolean())
			assertFalse(cfgNode.get("config").get("seatedDriftEnabled").asBoolean())
			assertFalse(cfgNode.get("seatedDrift").get("enabled").asBoolean())
			assertFalse(cfgNode.get("proportions").get("shouldPrompt").asBoolean())
			assertFalse(mgr.autoHeading.enabled)
			assertFalse(mgr.seatedLyingDrift.enabled)
			assertFalse(mgr.analyticalSpine.enabled)
			assertTrue(Files.exists(cfgPath), "ik_heading_config.yml must be saved atomically")

			// Verify reload roundtrip from disk
			val mgrReloaded = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
			assertFalse(mgrReloaded.configManager.config.autoHeadingEnabled)
			assertFalse(mgrReloaded.configManager.config.rigidSpineIkEnabled)
			assertFalse(mgrReloaded.configManager.config.seatedDriftEnabled)
			assertTrue(mgrReloaded.configManager.config.proportionsPromptDismissed)
			mgrReloaded.shutdown()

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
			assertEquals("SOLVING", mapper.readTree(m4Resp).get("mounting").get("state").asText())
			awaitSolver(mgr)
			val m4Node = mapper.readTree(request(port, "GET", "/api/ik/status").second).get("mounting")
			assertEquals("IDLE", m4Node.get("state").asText())
			assertFalse(mgr.autoHeading.pausedForCalibration)
			assertTrue(m4Node.get("lastResult").has("summary"))
			assertEquals(0, m4Node.get("lastResult").get("appliedCount").asInt())

			val (cMBad, _) = request(port, "POST", "/api/ik/mounting", """{"action":"bogus"}""")
			assertEquals(400, cMBad)

			// 5c. POST /api/ik/setup, /api/ik/alerts/dismiss, /api/ik/alerts/fix-swap
			val (cS1, s1Resp) = request(port, "POST", "/api/ik/setup", """{"action":"start"}""")
			assertEquals(200, cS1)
			assertEquals("CAPTURING", mapper.readTree(s1Resp).get("firstTimeSetup").get("state").asText())
			assertTrue(mgr.autoHeading.pausedForCalibration)
			val (cS2, s2Resp) = request(port, "POST", "/api/ik/setup", """{"action":"cancel"}""")
			assertEquals(200, cS2)
			assertEquals("IDLE", mapper.readTree(s2Resp).get("firstTimeSetup").get("state").asText())
			assertFalse(mgr.autoHeading.pausedForCalibration)
			val (cSBad, _) = request(port, "POST", "/api/ik/setup", """{"action":"invalid"}""")
			assertEquals(400, cSBad)

			val (cD1, d1Resp) = request(port, "POST", "/api/ik/alerts/dismiss", """{"target":"shift"}""")
			assertEquals(200, cD1)
			assertTrue(mapper.readTree(d1Resp).get("sessionShift").get("dismissed").asBoolean())
			val (cD2, d2Resp) = request(port, "POST", "/api/ik/alerts/dismiss", """{"target":"swap"}""")
			assertEquals(200, d2Resp.let { cD2 })
			assertTrue(mapper.readTree(d2Resp).get("liveSwap").get("dismissed").asBoolean())
			val (cD3, d3Resp) = request(port, "POST", "/api/ik/alerts/dismiss", """{"target":"all"}""")
			assertEquals(200, cD3)
			assertTrue(mapper.readTree(d3Resp).get("sessionShift").get("dismissed").asBoolean())
			assertTrue(mapper.readTree(d3Resp).get("liveSwap").get("dismissed").asBoolean())
			val (cDBad, _) = request(port, "POST", "/api/ik/alerts/dismiss", """{"target":"bogus"}""")
			assertEquals(400, cDBad)

			val (cFx, fxResp) = request(port, "POST", "/api/ik/alerts/fix-swap", "{}")
			assertEquals(200, cFx)
			assertFalse(mapper.readTree(fxResp).get("liveSwap").get("active").asBoolean())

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
			skel.ikHeadingManager.shutdown()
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
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSseClientConnectDisconnectZeroLeak(@TempDir tempDir: Path) {
		val hpm = HumanPoseManager(emptyList())
		val skel = HumanSkeleton(hpm, emptyList())
		val mgr = IkHeadingManager(skel, configPath = tempDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		val server = IkSidebandServer({ mgr }, port = 0, sseIntervalMs = 20L)
		assertTrue(server.start(), "IkSidebandServer failed to bind ephemeral port")
		val port = server.boundPort
		fun awaitZeroSseClients(timeoutMs: Long = 2000L) {
			val deadlineNs = System.nanoTime() + timeoutMs * 1_000_000L
			while (server.activeSseClients > 0 && System.nanoTime() < deadlineNs) {
				Thread.sleep(10L)
			}
		}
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
				awaitZeroSseClients()
			}
			awaitZeroSseClients()
			val remaining = server.activeSseClients
			assertEquals(0, remaining, "SSE clients leaked after 20 rapid connect/disconnect cycles: remaining=$remaining")
		} finally {
			server.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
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
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testProportionsApplyClearsStaleMountResultMutualExclusionAndMeasuredFsHz(@TempDir tempDir: Path) {
		fun eulerYzx(pitchDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			0f,
			0f,
		).toQuaternion().unit()

		fun rotV(q: Quaternion, x: Double, y: Double, z: Double): Vector3 = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))

		val tHead = Tracker(
			device = null,
			id = 0,
			name = "HEAD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val posList = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
		)
		val imus = Array(9) { idx ->
			Tracker(
				device = null,
				id = idx + 1,
				name = posList[idx].name,
				trackerPosition = posList[idx],
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
		}
		val all = listOf(tHead) + imus.toList()
		val initOffsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.20f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		)
		val hpm = HumanPoseManager(all, initOffsets)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = tempDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		val server = IkSidebandServer({ mgr }, port = 0)
		assertTrue(server.start())
		val port = server.boundPort
		try {
			// 1. Default measured fsHz is 200.0 before 2 ticks, then tracks actual 162 Hz EMA spacing cleanly
			assertEquals(200.0, mgr.forceRefreshSnapshot().rigidSpineIk.fsHz, 0.01)
			var nowNs = 1_000_000_000L
			val dt162Ns = 6_172_840L
			repeat(40) {
				stampPackets(all, nowNs)
				mgr.preUpdatePose(nowNs)
				nowNs += dt162Ns
			}
			val measuredFs = mgr.forceRefreshSnapshot().rigidSpineIk.fsHz
			assertTrue(measuredFs in 158.0..166.0, "Expected measured fsHz ~162 Hz, got $measuredFs")

			// 2. Create stale failed mounting result ("Stand pose not locked")
			request(port, "POST", "/api/ik/mounting", """{"action":"start"}""")
			val (_, mFailJson) = request(port, "POST", "/api/ik/mounting", """{"action":"stop"}""")
			assertEquals("SOLVING", mapper.readTree(mFailJson).get("mounting").get("state").asText())
			awaitSolver(mgr, nowNs)
			assertEquals("Stand pose not locked", mgr.mounting.lastResult?.summary)

			// 3. Test mutual exclusion between mounting and proportions
			request(port, "POST", "/api/ik/mounting", """{"action":"start"}""")
			assertTrue(mgr.mounting.isActive)
			request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"start"}""")
			assertFalse(mgr.mounting.isActive, "Starting Proportions must cancel active Auto-Mount")
			assertEquals(PhysicsProportionsCalibrator.CaptureState.CAPTURING, mgr.proportions.captureState)
			assertEquals(0, mgr.mounting.bufferedFrameCount)

			// 4. Feed valid squat sequence into Proportions, stop & apply(applyMounting=true) -> clears stale mounting.lastResult!
			val rm = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(35.0).toFloat(), 0f).toQuaternion().unit()
			for (i in 0 until 450) { // 18 s @ 25 Hz
				val t = i * 0.04
				val sq = if (t in 3.0..15.0) kotlin.math.abs(kotlin.math.sin(kotlin.math.PI * (t - 3.0) / 4.0)) else 0.0
				val qHip = eulerYzx(-24.0 * sq)
				val qWa = eulerYzx(-34.0 * sq)
				val qCh = eulerYzx(-42.0 * sq)
				val qTh = eulerYzx(+55.0 * sq)
				val qSh = eulerYzx(-26.0 * sq)
				val qH = eulerYzx(-16.0 * sq)
				val neck = rotV(qSh, 0.0, 0.46, 0.0) + rotV(qTh, 0.0, 0.42, 0.0) + rotV(qHip, 0.0, 0.04, 0.0) + rotV(qWa, 0.0, 0.20, 0.0) + rotV(qCh, 0.0, 0.32, 0.0)
				val headP = Vector3(0f, 0.04f, 0f) + neck + rotV(qH, 0.0, 0.10, 0.0) - rotV(qH, 0.0, 0.0, 0.10)
				val bq = arrayOf(qHip, qWa, qCh, qTh, qTh, qSh, qSh, Quaternion.IDENTITY, Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val qr = (bq[k] * rm).unit()
					imus[k].setRotation(qr)
				}
				tHead.setRotation(qH)
				tHead.position = headP
				nowNs += 40_000_000
				stampPackets(all, nowNs)
				mgr.proportions.captureTickFromSkeleton(skel, nowNs)
			}
			val (cStop, stopResp) = request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"stop"}""")
			assertEquals(200, cStop)
			assertEquals("SOLVING", mapper.readTree(stopResp).get("proportions").get("captureState").asText())
			awaitSolver(mgr, nowNs)
			assertTrue(mgr.latestSnapshot.proportions.proposal?.ok == true)

			val (cApp, appResp) = request(port, "POST", "/api/ik/proportions/calibrate", """{"action":"apply","applyMounting":true}""")
			assertEquals(200, cApp)
			val appNode = mapper.readTree(appResp)
			assertTrue(appNode.get("mounting").get("lastResult").isNull, "Applying Proportions w/ mounting must clear stale mounting.lastResult")
			assertNull(mgr.mounting.lastResult)
		} finally {
			server.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testFirstTimeSetupHttpFlowAndAlertDismissFix(@TempDir tempDir: Path) {
		fun eulerYzx(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

		fun rotV(q: Quaternion, x: Double, y: Double, z: Double): Vector3 = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))

		val tHead = Tracker(
			device = null,
			id = 0,
			name = "HEAD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val unassignedImus = Array(7) { idx ->
			Tracker(
				device = null,
				id = idx + 1,
				name = "blind-imu-$idx",
				trackerPosition = null,
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
		}
		val all = listOf(tHead) + unassignedImus.toList()
		val hpm = HumanPoseManager(all)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		val mgr = IkHeadingManager(skel, configPath = tempDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		val server = IkSidebandServer({ mgr }, port = 0)
		assertTrue(server.start())
		val port = server.boundPort
		try {
			val st0 = mapper.readTree(request(port, "GET", "/api/ik/status").second)
			assertEquals(7, st0.get("firstTimeSetup").get("connectedImuCount").asInt())
			assertEquals(0, st0.get("firstTimeSetup").get("assignedImuCount").asInt())
			assertEquals(7, st0.get("firstTimeSetup").get("unassignedImuCount").asInt())

			val (cStart, startBody) = request(port, "POST", "/api/ik/setup", """{"action":"start"}""")
			assertEquals(200, cStart)
			assertEquals("CAPTURING", mapper.readTree(startBody).get("firstTimeSetup").get("state").asText())

			val lNeck = 0.10
			val lUch = 0.16
			val lCh = 0.16
			val lWa = 0.20
			val lHi = 0.04
			val lTh = 0.42
			val lSn = 0.50
			val wHip = 0.26
			val mMount = Array(7) { idx -> eulerYzx(idx * 25.0 - 60.0, 5.0, -3.0) }
			val dt = 0.02
			val nSteps = 1350 // 27 s @ 50 Hz
			val pPrev = Array(7) { Vector3.NULL }
			val pCur = Array(7) { Vector3.NULL }
			val pNext = Array(7) { Vector3.NULL }

			fun sampleKin(t: Double, outPos: Array<Vector3>, outQ: Array<Quaternion>): Pair<Vector3, Quaternion> {
				val isPlantedSquat = t in 6.0..15.0
				val isTurnWalk = t >= 15.0
				val activeT = kotlin.math.max(0.0, t - 6.0)
				val walkT = kotlin.math.max(0.0, t - 15.0)
				// L5.7 [B1]: gentle physiological postural micro-sway (~0.03-0.05 deg, < 0.4 mm) keeps
				// 0..6 s calm stand physically live under CalibV34Precond FREEZE_MIN_S = 0.15 s hygiene.
				val swayHipP = 0.04 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.29 * t) + 0.02 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.71 * t)
				val swayHipR = 0.03 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.37 * t) + 0.015 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.67 * t)
				val swayWaP = 0.05 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.31 * t + 0.4) + 0.02 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.73 * t)
				val swayWaR = 0.03 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.41 * t + 0.2)
				val swayChP = 0.06 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.27 * t + 0.9) + 0.02 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.61 * t)
				val swayChR = 0.04 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.35 * t + 0.7)
				val swayHeadY = 0.05 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.33 * t + 0.5) + 0.02 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.69 * t)
				val swayHeadP = 0.04 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.29 * t + 1.1) + 0.02 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.63 * t)
				val swayThL = 0.03 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.43 * t + 0.3) + 0.015 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.79 * t)
				val swayThR = 0.03 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.47 * t + 0.8) + 0.015 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.83 * t)
				val swayShL = 0.025 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.53 * t + 1.2) + 0.015 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.89 * t)
				val swayShR = 0.025 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.59 * t + 0.6) + 0.015 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.97 * t)
				val bodyYaw = if (isTurnWalk) {
					110.0 * kotlin.math.sin(0.95 * walkT) + 45.0 * kotlin.math.sin(1.75 * walkT)
				} else {
					0.0
				}
				val walkX = (if (isTurnWalk) 0.35 * kotlin.math.sin(1.7 * walkT) else 0.0) + 0.0003 * kotlin.math.sin(2.0 * kotlin.math.PI * 0.23 * t)
				val walkZ = (if (isTurnWalk) 0.30 * kotlin.math.cos(1.4 * walkT) - 0.30 else 0.0) + 0.0003 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.29 * t)
				val headYaw = bodyYaw + swayHeadY + if (t in 2.5..6.0) 40.0 * kotlin.math.sin(2.0 * kotlin.math.PI * (t - 2.5) / 3.5) else 0.0
				val headPitch = swayHeadP + if (t in 2.5..6.0) 18.0 * kotlin.math.sin(4.0 * kotlin.math.PI * (t - 2.5) / 3.5) else 0.0
				val sq = when {
					isPlantedSquat -> 0.5 * (1.0 - kotlin.math.cos(2.0 * kotlin.math.PI * activeT / 4.5))
					isTurnWalk -> 0.25 * (0.5 - 0.5 * kotlin.math.cos(2.0 * kotlin.math.PI * 0.4 * walkT))
					else -> 0.0
				}
				val stepPh = if (isTurnWalk) 4.2 * walkT else 0.0
				val qHip: Quaternion
				val qWa: Quaternion
				val qCh: Quaternion
				if (isTurnWalk) {
					val wRamp = (walkT / 0.6).coerceIn(0.0, 1.0)
					val wEnv = wRamp * wRamp * (3.0 - 2.0 * wRamp)
					val twHip = kotlin.math.sin(2.6 * walkT)
					val twWa = kotlin.math.sin(2.1 * walkT + 0.8)
					val twCh = kotlin.math.cos(2.9 * walkT)
					val rlHip = kotlin.math.sin(2.3 * walkT)
					val rlWa = kotlin.math.cos(1.9 * walkT)
					val rlCh = kotlin.math.sin(2.7 * walkT + 0.6)
					qHip = eulerYzx(
						bodyYaw + 10.0 * wEnv * twHip,
						-18.0 * sq + 12.0 * wEnv * kotlin.math.sin(3.1 * walkT) + swayHipP,
						12.0 * wEnv * rlHip + swayHipR,
					)
					qWa = eulerYzx(
						bodyYaw + 28.0 * wEnv * twWa,
						-30.0 * sq + 24.0 * wEnv * kotlin.math.sin(2.4 * walkT + 0.7) + swayWaP,
						22.0 * wEnv * rlWa + swayWaR,
					)
					qCh = eulerYzx(
						bodyYaw + 32.0 * wEnv * twWa + 26.0 * wEnv * twCh,
						-40.0 * sq + 28.0 * wEnv * kotlin.math.sin(3.3 * walkT + 1.3) + swayChP,
						28.0 * wEnv * rlCh + swayChR,
					)
				} else {
					qHip = eulerYzx(bodyYaw, -18.0 * sq + swayHipP, swayHipR)
					qWa = eulerYzx(bodyYaw, -30.0 * sq + swayWaP, swayWaR)
					qCh = eulerYzx(bodyYaw, -40.0 * sq + swayChP, swayChR)
				}
				val stepL = if (isTurnWalk) 30.0 * kotlin.math.max(-0.3, kotlin.math.sin(stepPh)) else 0.0
				val stepR = if (isTurnWalk) 30.0 * kotlin.math.max(-0.3, -kotlin.math.sin(stepPh)) else 0.0
				// v4.1 oracle: add smooth 3D hip/knee yaw and abduction/roll motion during turn/walk so legs
				// are not degenerate near-1-DOF X-hinges (0.015 deg sway) under Rao strap/knee observability gates.
				val legRamp = (walkT / 0.6).coerceIn(0.0, 1.0)
				val legEnv = if (isTurnWalk) legRamp * legRamp * (3.0 - 2.0 * legRamp) else 0.0
				val thYawL = 14.0 * legEnv * kotlin.math.sin(2.8 * walkT + 0.4)
				val thYawR = -14.0 * legEnv * kotlin.math.sin(2.8 * walkT + 1.5)
				val thRollL = -12.0 * legEnv * (0.5 + 0.5 * kotlin.math.sin(2.5 * walkT + 0.2))
				val thRollR = 12.0 * legEnv * (0.5 + 0.5 * kotlin.math.sin(2.5 * walkT + 1.3))
				val shYawL = 16.0 * legEnv * kotlin.math.cos(3.2 * walkT + 0.6)
				val shYawR = -16.0 * legEnv * kotlin.math.cos(3.2 * walkT + 1.7)
				val shRollL = -10.0 * legEnv * kotlin.math.sin(2.9 * walkT + 1.0)
				val shRollR = 10.0 * legEnv * kotlin.math.sin(2.9 * walkT + 2.1)
				val qThL = eulerYzx(bodyYaw + thYawL, 55.0 * sq + stepL + swayThL, thRollL + 0.5 * swayThL)
				val qThR = eulerYzx(bodyYaw + thYawR, 55.0 * sq + stepR + swayThR, thRollR - 0.5 * swayThR)
				val shStepL = if (isTurnWalk) 34.0 * kotlin.math.max(0.0, kotlin.math.sin(stepPh + 0.5)) else 0.0
				val shStepR = if (isTurnWalk) 34.0 * kotlin.math.max(0.0, -kotlin.math.sin(stepPh + 0.5)) else 0.0
				val qShL = eulerYzx(bodyYaw + shYawL, -30.0 * sq - shStepL + swayShL, shRollL + 0.5 * swayShL)
				val qShR = eulerYzx(bodyYaw + shYawR, -30.0 * sq - shStepR + swayShR, shRollR - 0.5 * swayShR)
				val qH = eulerYzx(headYaw, headPitch - 12.0 * sq, 0.5 * swayHeadP)

				val sShL = rotV(qShL, 0.0, lSn - 0.04, 0.0)
				val sThL = rotV(qThL, 0.0, lTh, 0.0)
				val xH = rotV(qHip, wHip, 0.0, 0.0)
				val pAnk = Vector3(walkX.toFloat(), 0.04f, walkZ.toFloat())
				val pHpL = pAnk + sShL + sThL
				val pHpMid = pHpL + xH * 0.5f
				val pHpR = pHpMid + xH * 0.5f
				val pWaBot = pHpMid + rotV(qHip, 0.0, lHi, 0.0)
				val pChBot = pWaBot + rotV(qWa, 0.0, lWa, 0.0)
				val pNk = pChBot + rotV(qCh, 0.0, lUch + lCh, 0.0)
				val pHead = pNk + rotV(qH, 0.0, lNeck, -0.10)

				outQ[0] = qHip
				outQ[1] = qWa
				outQ[2] = qCh
				outQ[3] = qThL
				outQ[4] = qThR
				outQ[5] = qShL
				outQ[6] = qShR

				outPos[0] = pHpMid + rotV(qHip, 0.0, 0.02, 0.06)
				outPos[1] = pWaBot + rotV(qWa, 0.0, 0.10, 0.05)
				outPos[2] = pChBot + rotV(qCh, 0.0, 0.16, 0.08)
				outPos[3] = pHpL + rotV(qThL, -0.02, -0.20, 0.04)
				outPos[4] = pHpR + rotV(qThR, 0.02, -0.20, 0.04)
				outPos[5] = (pHpL - sThL) + rotV(qShL, -0.02, -0.25, 0.03)
				outPos[6] = (pHpR - rotV(qThR, 0.0, lTh, 0.0)) + rotV(qShR, 0.02, -0.25, 0.03)
				return pHead to qH
			}

			val qCur = Array(7) { Quaternion.IDENTITY }
			val qDummy = Array(7) { Quaternion.IDENTITY }
			val invDt2 = (1.0 / (dt * dt)).toFloat()
			val t0Ns = System.nanoTime()
			for (i in 0 until nSteps) {
				val t = i * dt
				sampleKin(t - dt, pPrev, qDummy)
				sampleKin(t + dt, pNext, qDummy)
				val (pH, qH) = sampleKin(t, pCur, qCur)
				tHead.position = pH
				tHead.setRotation(qH)
				for (k in 0 until 7) {
					val qr = (qCur[k] * mMount[k]).unit()
					val aWorld = (pNext[k] - pCur[k] * 2f + pPrev[k]) * invDt2
					val aLocal = qr.inv().sandwich(aWorld)
					unassignedImus[k].setRotation(qr)
					unassignedImus[k].setAcceleration(aLocal)
				}
				stampPackets(all, t0Ns + (t * 1e9).toLong())
				mgr.preUpdatePose(t0Ns + (t * 1e9).toLong())
			}

			val (cStop, stopBody) = request(port, "POST", "/api/ik/setup", """{"action":"stop"}""")
			assertEquals(200, cStop)
			assertEquals("SOLVING", mapper.readTree(stopBody).get("firstTimeSetup").get("state").asText())
			awaitSolver(mgr)
			val stopNode = mapper.readTree(request(port, "GET", "/api/ik/status").second).get("firstTimeSetup")
			assertEquals("SOLVED", stopNode.get("state").asText())
			assertTrue(stopNode.get("summary").get("ok").asBoolean())
			assertEquals(7, stopNode.get("summary").get("unassignedDetectedCount").asInt())
			assertTrue(stopNode.get("summary").get("lrConfident").asBoolean())
			val mappingsNode = stopNode.get("summary").get("unassignedMappings")
			assertEquals(7, mappingsNode.size())
			assertEquals("HIP", mappingsNode[0].get("predictedRole").asText())
			assertEquals(0, mappingsNode[0].get("predictedRoleIndex").asInt())

			val (cApp, appBody) = request(port, "POST", "/api/ik/setup", """{"action":"apply","applyMounting":true,"applySwaps":null}""")
			assertEquals(200, cApp)
			val appJson = mapper.readTree(appBody)
			assertEquals("IDLE", appJson.get("firstTimeSetup").get("state").asText())
			assertTrue(appJson.get("strapSelfId").get("allGreen").asBoolean())
			assertEquals(6, appJson.get("strapSelfId").get("nGreen").asInt())
			assertEquals(unassignedImus[0], skel.hipTracker)
			assertEquals(unassignedImus[3], skel.leftUpperLegTracker)
			assertEquals(unassignedImus[4], skel.rightUpperLegTracker)
		} finally {
			server.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testPartialConfigExplicitNullPreservesValuesAndDispatchErrors(@TempDir tmpDir: Path) {
		val hpm = HumanPoseManager(emptyList())
		val skel = HumanSkeleton(hpm, emptyList())
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("null_cfg.yml"), startBackgroundWorker = false)
		val srv = IkSidebandServer(managerProvider = { mgr }, taskDispatcher = null, port = 0)
		assertTrue(srv.start())
		try {
			val port = srv.boundPort
			val (cSet, _) = request(
				port,
				"POST",
				"/api/ik/config",
				"""{"autoHeadingEnabled":false,"strapAdaptationEnabled":false,"rigidSpineIkEnabled":false,"warmStartStraps":false,"lowImpactScheduling":true,"spineIkMode":"analytical","onlineMountingEnabled":false,"seatedDriftEnabled":false}""",
			)
			assertEquals(200, cSet)

			// Explicit JSON nulls must preserve prior values instead of coercing booleans to false
			val (cNull, nullResp) = request(
				port,
				"POST",
				"/api/ik/config",
				"""{"autoHeadingEnabled":null,"strapAdaptationEnabled":null,"rigidSpineIkEnabled":null,"warmStartStraps":null,"proportionsPromptDismissed":true,"lowImpactScheduling":null,"spineIkMode":null,"onlineMountingEnabled":null,"seatedDriftEnabled":null}""",
			)
			assertEquals(200, cNull)
			val cfg = mapper.readTree(nullResp).get("config")
			assertFalse(cfg.get("autoHeadingEnabled").asBoolean())
			assertFalse(cfg.get("strapAdaptationEnabled").asBoolean())
			assertFalse(cfg.get("rigidSpineIkEnabled").asBoolean())
			assertFalse(cfg.get("warmStartStraps").asBoolean())
			assertTrue(cfg.get("proportionsPromptDismissed").asBoolean())
			assertTrue(cfg.get("lowImpactScheduling").asBoolean())
			assertEquals("ANALYTICAL", cfg.get("spineIkMode").asText())
			assertFalse(cfg.get("onlineMountingEnabled").asBoolean())
			assertFalse(cfg.get("seatedDriftEnabled").asBoolean())
		} finally {
			srv.stop()
		}

		// Dispatch ExecutionException returns 500 cleanly without crashing/hanging
		val errSrv = IkSidebandServer(
			managerProvider = { error("boom-manager") },
			taskDispatcher = { task -> task.run() },
			port = 0,
		)
		assertTrue(errSrv.start())
		try {
			val (cErr, errBody) = request(errSrv.boundPort, "POST", "/api/ik/strap/reset", "{}")
			assertEquals(500, cErr)
			assertTrue(errBody.contains("boom-manager"))
		} finally {
			errSrv.stop()
		}

		// Dispatch TimeoutException returns HTTP 504
		val srvTimeout = IkSidebandServer(
			managerProvider = { mgr },
			taskDispatcher = { _ ->
				// Intentionally never run so dispatch hits timeout
			},
			port = 0,
			dispatchTimeoutMs = 150L,
		)
		assertTrue(srvTimeout.start())
		try {
			val conn = URL("http://127.0.0.1:${srvTimeout.boundPort}/api/ik/strap/reset").openConnection() as HttpURLConnection
			conn.requestMethod = "POST"
			conn.connectTimeout = 3000
			conn.readTimeout = 8000
			conn.doOutput = true
			conn.setRequestProperty("Content-Type", "application/json")
			conn.outputStream.use { it.write("{}".toByteArray(StandardCharsets.UTF_8)) }
			val code = conn.responseCode
			val errText = conn.errorStream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() } ?: ""
			conn.disconnect()
			assertEquals(504, code, "Timed-out dispatch must return HTTP 504, got $code ($errText)")
		} finally {
			srvTimeout.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSharkMasterBypassResetLearnedAndSupportSummaryEndpoints(@TempDir tmpDir: Path) {
		val ip = InetAddress.getByName("192.168.55.99")
		val udpDev = UDPDevice(InetSocketAddress(ip, 6969), ip, "AA:11:22:33:44:BB", BoardType.SLIMEVR_V1_2).apply {
			firmwareVersion = "0.5.3-secret-dev-build"
			protocolVersion = 22
		}
		val hmdDev = Device(DeviceOrigin.STEAMVR).apply {
			name = "LHR-99887766"
			manufacturer = "Meta"
		}
		val head = Tracker(
			device = hmdDev,
			id = 1,
			name = "1PASH5D1P99999",
			displayName = "Meta Quest Pro (1PASH5D1P99999)",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			isHmd = true,
		).apply { status = TrackerStatus.OK }
		val hip = Tracker(
			device = udpDev,
			id = 2,
			name = "udp://AA:11:22:33:44:BB/0",
			displayName = "C:\\Users\\alice\\hip_tracker",
			trackerPosition = TrackerPosition.HIP,
			trackerNum = 0,
			hasRotation = true,
			hasAcceleration = true,
			imuType = IMUType.ICM45686,
		).apply { status = TrackerStatus.OK }

		val cfgPath = tmpDir.resolve("support_cfg.yml")
		val hpm = HumanPoseManager(listOf(head, hip))
		val skel = HumanSkeleton(hpm, listOf(head, hip))
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		val srv = IkSidebandServer(managerProvider = { mgr }, taskDispatcher = null, port = 0)
		assertTrue(srv.start())
		val port = srv.boundPort
		try {
			// 1. sharkEnabled bypass roundtrip via POST /api/ik/config
			val (cOff, offResp) = request(port, "POST", "/api/ik/config", """{"sharkEnabled":false}""")
			assertEquals(200, cOff)
			val offJson = mapper.readTree(offResp)
			assertFalse(offJson.get("config").get("sharkEnabled").asBoolean())
			assertTrue(offJson.get("config").get("autoHeadingEnabled").asBoolean())
			assertFalse(mgr.autoHeading.enabled)
			assertFalse(mgr.analyticalSpine.enabled)
			assertFalse(mgr.trackerAccelPolarityMonitor.enabled)

			val (cOn, onResp) = request(port, "POST", "/api/ik/config", """{"sharkEnabled":true}""")
			assertEquals(200, cOn)
			assertTrue(mapper.readTree(onResp).get("config").get("sharkEnabled").asBoolean())
			assertTrue(mgr.autoHeading.enabled)
			assertTrue(mgr.analyticalSpine.enabled)
			assertTrue(mgr.trackerAccelPolarityMonitor.enabled)

			// 2. GET /api/ik/support-summary returns sanitized 200 JSON with zero PII
			val (cSum, sumBody) = request(port, "GET", "/api/ik/support-summary")
			assertEquals(200, cSum)
			val summary = mapper.readTree(sumBody).get("summary").asText()
			assertTrue(summary.contains("SHARK Support Summary"))
			assertTrue(summary.contains("hmd=Quest Pro"))
			assertTrue(summary.contains("trackerId=T1"))
			assertTrue(summary.contains("fw=Custom"))
			val banned = listOf("AA:11:22:33:44:BB", "192.168.55.99", "LHR-99887766", "1PASH5D1P99999", "C:\\Users\\alice", "alice", "secret-dev-build")
			for (b in banned) {
				assertFalse(summary.contains(b), "Support summary leaked PII token: $b\n$summary")
			}
			for (ch in summary) {
				assertTrue(ch.code <= 127, "Support summary must be pure ASCII, found code ${ch.code}")
			}

			// 3. POST /api/ik/reset-learned clears learned state & returns snapshot JSON
			mgr.configManager.update { cfg ->
				cfg.savedMountingTimestampMs = 12345L
				cfg.savedMountingOffsetsDeg = arrayListOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
			}
			val (cRst, rstBody) = request(port, "POST", "/api/ik/reset-learned", "{}")
			assertEquals(200, cRst)
			assertEquals(1, mapper.readTree(rstBody).get("schemaVersion").asInt())
			assertTrue(mgr.configManager.config.savedMountingOffsetsDeg.isEmpty())
			assertEquals(0L, mgr.configManager.config.savedMountingTimestampMs)
			assertTrue(mgr.configManager.config.trackerIdSalt.isNotEmpty())
			assertTrue(mgr.configManager.config.trackerIdMap.isNotEmpty())

			// Method guards (405)
			assertEquals(405, request(port, "GET", "/api/ik/reset-learned").first)
			assertEquals(405, request(port, "POST", "/api/ik/support-summary", "{}").first)
		} finally {
			srv.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Invariant: customDriverPromptShown defaults false, persists across IkHeadingConfigManager
	 * reload and resetAllLearnedState(), and customSteamVrDriverActive reflects sending optical
	 * trackers with opticalOpenVrActive == true.
	 * Tier 1 parallel-safe; budget: 1 core / < 64 MB.
	 */
	@Test
	fun testCustomDriverPromptDismissStatusDetectionAndPersistence(@TempDir tmpDir: Path) {
		val head = Tracker(
			device = null,
			id = 10,
			name = "opt-head",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
		).apply { status = TrackerStatus.OK }
		val leftHand = Tracker(
			device = null,
			id = 11,
			name = "opt-left-hand",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = true,
		).apply { status = TrackerStatus.OK }
		val extraOptical = Tracker(
			device = null,
			id = 12,
			name = "opt-extra-controller",
			trackerPosition = null,
			hasPosition = true,
			hasRotation = true,
		).apply { status = TrackerStatus.OK }

		val cfgPath = tmpDir.resolve("custom_driver_prompt_cfg.yml")
		val trackers = listOf(head, leftHand)
		val hpm = HumanPoseManager(trackers)
		val skel = HumanSkeleton(hpm, trackers)
		assertEquals(leftHand, skel.leftHandTracker)
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		val srv = IkSidebandServer(managerProvider = { mgr }, taskDispatcher = null, port = 0)
		assertTrue(srv.start())
		val port = srv.boundPort
		try {
			// 1. Initial GET /api/ik/status reports both flags false
			val (c0, b0) = request(port, "GET", "/api/ik/status")
			assertEquals(200, c0)
			val j0 = mapper.readTree(b0)
			assertFalse(j0.get("customDriverPromptShown").asBoolean())
			assertFalse(j0.get("customSteamVrDriverActive").asBoolean())

			// 2. Non-sending tracker with opticalOpenVrActive=true must report false
			leftHand.status = TrackerStatus.DISCONNECTED
			leftHand.setOpticalOpenVrActive(true)
			mgr.forceRefreshSnapshot()
			val jDisconn = mapper.readTree(request(port, "GET", "/api/ik/status").second)
			assertFalse(jDisconn.get("customSteamVrDriverActive").asBoolean())

			// 3. Connected/sending tracker with opticalOpenVrActive=true reports true
			leftHand.status = TrackerStatus.OK
			mgr.forceRefreshSnapshot()
			val jHandOn = mapper.readTree(request(port, "GET", "/api/ik/status").second)
			assertTrue(jHandOn.get("customSteamVrDriverActive").asBoolean())

			// 4. Clearing opticalOpenVrActive returns false; unbound sending optical tracker and head each return true
			leftHand.setOpticalOpenVrActive(false)
			mgr.forceRefreshSnapshot()
			assertFalse(mapper.readTree(request(port, "GET", "/api/ik/status").second).get("customSteamVrDriverActive").asBoolean())

			extraOptical.setOpticalOpenVrActive(true)
			skel.highRateRecorder.fallbackTrackersOverride = listOf(head, leftHand, extraOptical)
			mgr.forceRefreshSnapshot()
			assertTrue(mapper.readTree(request(port, "GET", "/api/ik/status").second).get("customSteamVrDriverActive").asBoolean())

			extraOptical.setOpticalOpenVrActive(false)
			skel.highRateRecorder.fallbackTrackersOverride = null
			mgr.forceRefreshSnapshot()
			assertFalse(mapper.readTree(request(port, "GET", "/api/ik/status").second).get("customSteamVrDriverActive").asBoolean())

			head.setOpticalOpenVrActive(true)
			mgr.forceRefreshSnapshot()
			assertTrue(mapper.readTree(request(port, "GET", "/api/ik/status").second).get("customSteamVrDriverActive").asBoolean())

			// 5. Method guard (405) on GET
			assertEquals(405, request(port, "GET", "/api/ik/custom-driver-prompt-dismiss").first)

			// 6. POST /api/ik/custom-driver-prompt-dismiss updates snapshot and persists to disk
			val (cDis, disBody) = request(port, "POST", "/api/ik/custom-driver-prompt-dismiss", "{}")
			assertEquals(200, cDis)
			val jDis = mapper.readTree(disBody)
			assertTrue(jDis.get("customDriverPromptShown").asBoolean())
			assertTrue(jDis.get("customSteamVrDriverActive").asBoolean())

			// Immediate subsequent GET /api/ik/status sees customDriverPromptShown == true
			val jAfter = mapper.readTree(request(port, "GET", "/api/ik/status").second)
			assertTrue(jAfter.get("customDriverPromptShown").asBoolean())

			// Empty body POST also succeeds cleanly (idempotent)
			val (cEmpty, emptyBody) = request(port, "POST", "/api/ik/custom-driver-prompt-dismiss", "")
			assertEquals(200, cEmpty)
			assertTrue(mapper.readTree(emptyBody).get("customDriverPromptShown").asBoolean())

			// Deep copy preserves customDriverPromptShown
			assertTrue(mgr.configManager.config.deepCopy().customDriverPromptShown)

			// Persisted cleanly across IkHeadingConfigManager.load() reload
			val reloadedCfg = IkHeadingConfigManager(cfgPath).load()
			assertTrue(reloadedCfg.customDriverPromptShown, "customDriverPromptShown must persist across disk reload")

			// Preserved across resetAllLearnedState() (POST /api/ik/reset-learned)
			val (cRst, rstBody) = request(port, "POST", "/api/ik/reset-learned", "{}")
			assertEquals(200, cRst)
			assertTrue(mapper.readTree(rstBody).get("customDriverPromptShown").asBoolean())
			assertTrue(IkHeadingConfigManager(cfgPath).load().customDriverPromptShown)

			// Reloading a fresh IkHeadingManager sees customDriverPromptShown == true in its initial snapshot
			val mgrReloaded = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
			try {
				assertTrue(mgrReloaded.latestSnapshot.customDriverPromptShown)
			} finally {
				mgrReloaded.shutdown()
			}
		} finally {
			srv.stop()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}
}

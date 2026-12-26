package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.hid.HIDDevice
import dev.slimevr.tracking.trackers.udp.BoardType
import dev.slimevr.tracking.trackers.udp.IMUType
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.LockSupport
import kotlin.math.abs

class HighRateRecorderTest {

	private fun makeImu(id: Int, name: String, pos: TrackerPosition): Tracker {
		val t = Tracker(
			null,
			id,
			name,
			name,
			pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			allowFiltering = false,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		)
		t.status = TrackerStatus.OK
		return t
	}

	private fun makeNative(id: Int, name: String, pos: TrackerPosition, isHmd: Boolean = false): Tracker {
		val t = Tracker(
			null,
			id,
			name,
			name,
			pos,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowFiltering = false,
			allowReset = false,
			allowMounting = false,
			isHmd = isHmd,
			trackRotDirection = false,
		)
		t.status = TrackerStatus.OK
		return t
	}

	private fun buildRig(): Pair<HumanPoseManager, Map<TrackerPosition, Tracker>> {
		val head = makeNative(1, "test:head", TrackerPosition.HEAD, isHmd = true)
		val lHand = makeNative(2, "test:lhand", TrackerPosition.LEFT_HAND)
		val rHand = makeNative(3, "test:rhand", TrackerPosition.RIGHT_HAND)

		val hip = makeImu(4, "test:hip", TrackerPosition.HIP)
		val waist = makeImu(5, "test:waist", TrackerPosition.WAIST)
		val chest = makeImu(6, "test:chest", TrackerPosition.CHEST)
		val lul = makeImu(7, "test:lul", TrackerPosition.LEFT_UPPER_LEG)
		val rul = makeImu(8, "test:rul", TrackerPosition.RIGHT_UPPER_LEG)
		val lll = makeImu(9, "test:lll", TrackerPosition.LEFT_LOWER_LEG)
		val rll = makeImu(10, "test:rll", TrackerPosition.RIGHT_LOWER_LEG)
		val lua = makeImu(11, "test:lua", TrackerPosition.LEFT_UPPER_ARM)
		val rua = makeImu(12, "test:rua", TrackerPosition.RIGHT_UPPER_ARM)

		val all = listOf(head, lHand, rHand, hip, waist, chest, lul, rul, lll, rll, lua, rua)
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.FOOT_SHIFT to -0.05f,
			SkeletonConfigOffsets.FOOT_LENGTH to 0.05f,
		)
		val hpm = HumanPoseManager(all, offsets)
		val byPos = all.associateBy { it.trackerPosition!! }
		return Pair(hpm, byPos)
	}

	@Test
	fun testBinaryWriteReadRoundtripThrottleAndResets(@TempDir tempDir: File) {
		val (hpm, tr) = buildRig()
		val sk = hpm.skeleton
		val rec = sk.highRateRecorder

		HighRateRecorder.serverVersion = "test-unit-v1"
		val binFile = rec.startSession(tempDir)
		val metaFile = rec.currentMetaFile!!
		assertTrue(rec.isRecording)

		val baseNs = 1_000_000_000_000L
		val expectedChestPos = ArrayList<Vector3>()
		val expectedPostHipPos = ArrayList<Vector3>()
		val expectedDeltas = ArrayList<FloatArray>()
		val expectedHeadPos = ArrayList<Vector3>()
		val expectedChestAcc = ArrayList<Vector3>()

		// Simulate 20 x 5ms frames (200 Hz) with an extra 1ms sub-tick in between that MUST be throttled!
		for (i in 0 until 20) {
			val pHead = Vector3(0.01f * i, 1.63f - 0.005f * i, -0.02f * i)
			val qChest = EulerAngles(EulerOrder.YXZ, (-0.04f * i), 0.02f * i, 0.01f * i).toQuaternion()
			val aChest = Vector3(0.25f * i, -0.10f * i, 0.05f * i)

			tr[TrackerPosition.HEAD]!!.position = pHead
			tr[TrackerPosition.HEAD]!!.setRotation(Quaternion.IDENTITY)
			tr[TrackerPosition.HEAD]!!.dataTick()

			tr[TrackerPosition.CHEST]!!.setRotation(qChest)
			tr[TrackerPosition.CHEST]!!.setAcceleration(aChest)
			tr[TrackerPosition.CHEST]!!.dataTick()

			tr[TrackerPosition.HIP]!!.dataTick()

			// Run open-chain FK + pre-snapshot + RigidPIP + computed trackers
			sk.headBone.setPosition(pHead)
			sk.headBone.setRotation(Quaternion.IDENTITY)
			sk.neckBone.setRotation(Quaternion.IDENTITY)
			sk.upperChestBone.setRotation(qChest)
			sk.chestBone.setRotation(qChest)
			sk.chestTrackerBone.setRotation(qChest)
			sk.waistBone.setRotation(Quaternion.IDENTITY)
			sk.hipBone.setRotation(Quaternion.IDENTITY)
			sk.hipTrackerBone.setRotation(Quaternion.IDENTITY)
			sk.leftHipBone.setRotation(Quaternion.IDENTITY)
			sk.rightHipBone.setRotation(Quaternion.IDENTITY)
			sk.leftUpperLegBone.setRotation(Quaternion.IDENTITY)
			sk.rightUpperLegBone.setRotation(Quaternion.IDENTITY)
			sk.leftLowerLegBone.setRotation(Quaternion.IDENTITY)
			sk.rightLowerLegBone.setRotation(Quaternion.IDENTITY)
			sk.leftFootBone.setRotation(Quaternion.IDENTITY)
			sk.rightFootBone.setRotation(Quaternion.IDENTITY)
			sk.updateBones()

			rec.capturePrePip()
			val preChest = sk.chestBone.getTailPosition()

			sk.analyticalSpine.update(baseNs + i * 20_000_000L)
			// Sync computed trackers
			sk.computedChestTracker?.position = sk.chestTrackerBone.getTailPosition()
			sk.computedHipTracker?.position = sk.hipTrackerBone.getTailPosition()
			sk.computedLeftKneeTracker?.position = sk.leftKneeTrackerBone.getTailPosition()
			sk.computedRightKneeTracker?.position = sk.rightKneeTrackerBone.getTailPosition()
			sk.computedLeftFootTracker?.position = sk.leftFootTrackerBone.getTailPosition()
			sk.computedRightFootTracker?.position = sk.rightFootTrackerBone.getTailPosition()

			val frameNs = baseNs + i * HighRateRecorder.MIN_EMIT_INTERVAL_NS
			val emitted = rec.capturePostPose(nowNsOverride = frameNs)
			assertTrue(emitted, "Frame $i at 5ms spacing must emit")

			expectedHeadPos.add(pHead)
			expectedChestAcc.add(aChest)
			expectedChestPos.add(preChest)
			expectedPostHipPos.add(sk.computedHipTracker!!.position)
			expectedDeltas.add(FloatArray(12).also { sk.analyticalSpine.copyLatestDeltas(it) })

			// 1 ms later with another packet -> MUST be throttled (not duplicated at 1000 Hz!)
			tr[TrackerPosition.WAIST]!!.dataTick()
			val subEmitted = rec.capturePostPose(nowNsOverride = frameNs + 1_000_000L)
			assertFalse(subEmitted, "1ms sub-tick must be throttled below 5ms cap")

			if (i == 9) {
				rec.onResetEvent("full", "unit-test")
			} else if (i == 14) {
				rec.onResetEvent("yaw", "TapDetection")
			}
		}

		val written = rec.stopSession()
		assertFalse(rec.isRecording)
		assertEquals(20L, written)

		// Verify binary header + exact payload size
		val bytes = binFile.readBytes()
		assertEquals(HighRateRecorder.HEADER_BYTES + 20 * HighRateRecorder.RECORD_BYTES, bytes.size)

		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val magicBytes = ByteArray(8)
		bb.get(magicBytes)
		assertEquals("SLIMEHR2", String(magicBytes, Charsets.US_ASCII))
		assertEquals(HighRateRecorder.MAGIC, String(magicBytes, Charsets.US_ASCII))
		assertEquals(2, bb.int)
		assertEquals(HighRateRecorder.RECORD_BYTES, bb.int)
		assertEquals(3, bb.int)
		assertEquals(9, bb.int)
		assertEquals(7, bb.int)
		assertEquals(0, bb.int)

		// Verify every single record bit-for-bit!
		for (i in 0 until 20) {
			val recStart = HighRateRecorder.HEADER_BYTES + i * HighRateRecorder.RECORD_BYTES
			bb.position(recStart)

			val nanoTime = bb.long
			bb.long // wallMs
			val flags = bb.int
			val rstCount = bb.int

			assertEquals(baseNs + i * HighRateRecorder.MIN_EMIT_INTERVAL_NS, nanoTime)
			// rigidPipActive bit 24 must be set
			assertTrue((flags and (1 shl 24)) != 0, "rigidPipActive flag missing on frame $i")
			// HEAD (bit 0), HIP (bit 3), CHEST (bit 5) updated every frame
			assertTrue((flags and (1 shl 0)) != 0)
			assertTrue((flags and (1 shl 3)) != 0)
			assertTrue((flags and (1 shl 5)) != 0)
			// WAIST (bit 4) accumulated from throttled 1ms sub-tick on frame i >= 1!
			if (i >= 1) {
				assertTrue((flags and (1 shl 4)) != 0, "Pending WAIST update bit must carry over across 5ms throttle on frame $i")
			}
			val expectedRst = when {
				i >= 15 -> 2
				i >= 10 -> 1
				else -> 0
			}
			assertEquals(expectedRst, rstCount)

			// Native slot 0 = HEAD pos
			val hx = bb.float
			val hy = bb.float
			val hz = bb.float
			assertEquals(expectedHeadPos[i].x, hx, 1e-6f)
			assertEquals(expectedHeadPos[i].y, hy, 1e-6f)
			assertEquals(expectedHeadPos[i].z, hz, 1e-6f)

			// Jump to IMU slot 2 (CHEST) lin_acc: 24 + 168 + 2*52 + 32 = 328
			bb.position(recStart + 24 + 168 + 2 * 52 + 32)
			val ax = bb.float
			val ay = bb.float
			val az = bb.float
			assertEquals(expectedChestAcc[i].x, ax, 1e-6f)
			assertEquals(expectedChestAcc[i].y, ay, 1e-6f)
			assertEquals(expectedChestAcc[i].z, az, 1e-6f)

			// Jump to pre_pos slot 0 (CHEST): 24 + 168 + 468 = 660
			bb.position(recStart + 660)
			assertEquals(expectedChestPos[i].x, bb.float, 1e-6f)
			assertEquals(expectedChestPos[i].y, bb.float, 1e-6f)
			assertEquals(expectedChestPos[i].z, bb.float, 1e-6f)

			// Jump to post_pos slot 2 (HIP): 744 + 2*12 = 768
			bb.position(recStart + 768)
			assertEquals(expectedPostHipPos[i].x, bb.float, 1e-6f)
			assertEquals(expectedPostHipPos[i].y, bb.float, 1e-6f)
			assertEquals(expectedPostHipPos[i].z, bb.float, 1e-6f)

			// Jump to pip_deltas (828)
			bb.position(recStart + 828)
			for (k in 0 until 12) {
				assertEquals(expectedDeltas[i][k], bb.float, 1e-6f)
			}

			// Tail: seqNum & droppedFrames (876)
			assertEquals(i, bb.int)
			assertEquals(0, bb.int)
		}

		// Verify metadata JSON contains bone offsets & final counts
		val metaText = metaFile.readText(Charsets.UTF_8)
		assertTrue(metaText.contains("\"serverVersion\": \"test-unit-v1\""))
		assertTrue(metaText.contains("\"headShift\": 0.14266"))
		assertTrue(metaText.contains("\"upperLegLength\": 0.41781"))
		assertTrue(metaText.contains("\"lowerLegLength\": 0.50828"))
		assertTrue(metaText.contains("\"framesWritten\": 20"))
		assertTrue(metaText.contains("\"finished\": true"))

		// Verify resets jsonl
		val resetsFile = File(tempDir, binFile.nameWithoutExtension + "_resets.jsonl")
		val resetLines = resetsFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
		assertEquals(2, resetLines.size)
		assertTrue(resetLines[0].contains("\"type\":\"full\""))
		assertTrue(resetLines[1].contains("\"type\":\"yaw\""))

		// Optional: if invoked with SLIMEVR_EXPORT_TEST_SLIMEBIN, export a copy for Python cross-check
		val exportPath = System.getProperty("slimevr.exportTestSlimebin")
			?: System.getenv("SLIMEVR_EXPORT_TEST_SLIMEBIN")
		if (!exportPath.isNullOrBlank()) {
			val dst = File(exportPath)
			dst.parentFile?.mkdirs()
			binFile.copyTo(dst, overwrite = true)
			metaFile.copyTo(File(dst.parentFile, dst.nameWithoutExtension + ".meta.json"), overwrite = true)
			resetsFile.copyTo(File(dst.parentFile, dst.nameWithoutExtension + "_resets.jsonl"), overwrite = true)
		}
	}

	@Test
	fun testTriggerFileAutoStartAndStop(@TempDir tempDir: File) {
		val (hpm, tr) = buildRig()
		val sk = hpm.skeleton
		val rec = HighRateRecorder(sk, outputDir = tempDir, autoWatchTrigger = true)
		assertFalse(rec.isRecording)

		val trigger = File(tempDir, "RECORD_ACTIVE")
		trigger.writeText("start")

		val tStart = System.currentTimeMillis()
		while (!rec.isRecording && System.currentTimeMillis() - tStart < 2000L) {
			Thread.sleep(25L)
		}
		assertTrue(rec.isRecording, "Trigger file RECORD_ACTIVE must start recording within 2s")
		val binFile = rec.currentBinFile
		assertNotNull(binFile)

		val baseNs = System.nanoTime()
		for (i in 0 until 25) {
			tr[TrackerPosition.CHEST]!!.dataTick()
			sk.updateBones()
			rec.capturePrePip()
			rec.capturePostPose(nowNsOverride = baseNs + i * 6_000_000L)
		}

		assertTrue(trigger.delete())
		val tStop = System.currentTimeMillis()
		while (rec.isRecording && System.currentTimeMillis() - tStop < 2000L) {
			Thread.sleep(25L)
		}
		assertFalse(rec.isRecording, "Deleting RECORD_ACTIVE must flush and stop recording within 2s")

		val size = binFile!!.length()
		assertEquals(HighRateRecorder.HEADER_BYTES + 25L * HighRateRecorder.RECORD_BYTES, size)
		assertTrue(abs(size - (32L + 25L * 884L)) == 0L)
	}

	@Test
	fun testResolveOutputDirAndAutoCreateNestedDir(@TempDir tempDir: File) {
		assertEquals(HighRateRecorder.DEFAULT_OUTPUT_DIR, HighRateRecorder.resolveOutputDir(null))
		assertEquals(HighRateRecorder.DEFAULT_OUTPUT_DIR, HighRateRecorder.resolveOutputDir(""))
		assertEquals(HighRateRecorder.DEFAULT_OUTPUT_DIR, HighRateRecorder.resolveOutputDir("   \t  "))

		val nestedDir = File(tempDir, "portable_unpacked/sub/recordings")
		assertFalse(nestedDir.exists())
		val resolved = HighRateRecorder.resolveOutputDir("  ${nestedDir.absolutePath}  ")
		assertEquals(nestedDir.absolutePath, resolved.absolutePath)

		val (hpm, tr) = buildRig()
		val sk = hpm.skeleton
		val rec = HighRateRecorder(sk, outputDir = resolved, autoWatchTrigger = false)
		assertEquals(resolved, rec.outputDir)

		val binFile = rec.startRecording()
		assertTrue(nestedDir.isDirectory, "Recorder must create missing parent directories automatically")
		assertEquals(nestedDir.absolutePath, binFile.parentFile.absolutePath)

		tr[TrackerPosition.CHEST]!!.dataTick()
		sk.updateBones()
		rec.capturePrePip()
		assertTrue(rec.capturePostPose(nowNsOverride = 1_000_000_000L, forceEmit = true))
		rec.onResetEvent("yaw", "unit-test")

		val written = rec.stopRecording()
		assertEquals(1L, written)
		assertTrue(
			binFile.isFile &&
				binFile.length() == (HighRateRecorder.HEADER_BYTES + HighRateRecorder.RECORD_BYTES).toLong(),
		)
		val metaFile = File(nestedDir, binFile.nameWithoutExtension + ".meta.json")
		val resetsFile = File(nestedDir, binFile.nameWithoutExtension + "_resets.jsonl")
		assertTrue(metaFile.isFile && metaFile.length() > 0L)
		assertTrue(resetsFile.isFile && resetsFile.readText(Charsets.UTF_8).contains("\"type\":\"yaw\""))
	}

	@Test
	fun testPrivacyAllowlistMetadataResetsAndStableTrackerIds(@TempDir tempDir: File) {
		assertEquals("Windows", HighRateRecorder.classifyOsFamily("Windows 11"))
		assertEquals("Linux", HighRateRecorder.classifyOsFamily("Linux"))
		assertEquals("macOS", HighRateRecorder.classifyOsFamily("Mac OS X"))
		assertEquals("Android", HighRateRecorder.classifyOsFamily("Android 14"))
		assertEquals("Other", HighRateRecorder.classifyOsFamily("FreeBSD"))
		assertEquals("Other", HighRateRecorder.classifyOsFamily(null))
		assertTrue(HighRateRecorder.classifyOsFamily() in setOf("Windows", "Linux", "macOS", "Android", "Other"))

		assertEquals("Quest 3S", HighRateRecorder.classifyDeviceModel("Meta Quest 3S (1PASH5D1P17365)"))
		assertEquals("Quest 3", HighRateRecorder.classifyDeviceModel("Meta Quest 3"))
		assertEquals("Quest Pro", HighRateRecorder.classifyDeviceModel("Oculus Quest Pro"))
		assertEquals("Vive Pro", HighRateRecorder.classifyDeviceModel("HTC Vive Pro 2"))
		assertEquals("HTC Vive", HighRateRecorder.classifyDeviceModel("Vive", "HTC"))
		assertEquals("Steam Link", HighRateRecorder.classifyDeviceModel("Steam Link HMD"))
		assertEquals("Virtual Desktop", HighRateRecorder.classifyDeviceModel("Virtual Desktop"))
		assertEquals("ALVR", HighRateRecorder.classifyDeviceModel("ALVR"))
		assertEquals("Custom / Unknown", HighRateRecorder.classifyDeviceModel("1PASH5D1P17365", "LHR-DEADBEEF", "C:\\Users\\secretuser\\hmd"))

		assertEquals("Official SlimeVR", HighRateRecorder.classifyBoardClass(BoardType.SLIMEVR))
		assertEquals("Official SlimeVR", HighRateRecorder.classifyBoardClass(BoardType.SLIMEVR_V1_2))
		assertEquals("Official SlimeVR", HighRateRecorder.classifyBoardClass(BoardType.SLIMEVR_BUTTERFLY))
		assertEquals("Custom", HighRateRecorder.classifyBoardClass(BoardType.CUSTOM))
		assertEquals("Custom", HighRateRecorder.classifyBoardClass(BoardType.NODEMCU))
		assertEquals("Custom", HighRateRecorder.classifyBoardClass(null))

		val ip = InetAddress.getByName("192.168.1.42")
		val udpDev = UDPDevice(InetSocketAddress(ip, 6969), ip, "AA:BB:CC:DD:EE:FF", BoardType.SLIMEVR_V1_2).apply {
			firmwareVersion = "0.5.3"
			protocolVersion = 22
		}
		val hidDev = HIDDevice(7).apply {
			hardwareIdentifier = "0123456789AB"
			boardType = BoardType.CUSTOM
			firmwareVersion = "0.5.3-custom-20261202-deadbeef"
		}
		val discDev = UDPDevice(InetSocketAddress(ip, 6970), ip, "FF:EE:DD:CC:BB:AA", BoardType.CUSTOM).apply {
			firmwareVersion = "0.5.3-secret-hash"
		}
		val hmdDev = Device(DeviceOrigin.STEAMVR).apply {
			name = "LHR-DEADBEEF"
			manufacturer = "Meta"
		}
		assertEquals("UDP", HighRateRecorder.classifyConnectionClass(udpDev))
		assertEquals("HID", HighRateRecorder.classifyConnectionClass(hidDev))
		assertEquals("OpenVR", HighRateRecorder.classifyConnectionClass(hmdDev))
		assertEquals("OSC", HighRateRecorder.classifyConnectionClass(Device(DeviceOrigin.OSC)))
		assertEquals("Virtual", HighRateRecorder.classifyConnectionClass(Device(DeviceOrigin.WEBSOCKET)))
		assertEquals("Other", HighRateRecorder.classifyConnectionClass(null))

		assertEquals("0.5.3", HighRateRecorder.sanitizeFirmwareVersion("0.5.3"))
		assertEquals("v1.2.3", HighRateRecorder.sanitizeFirmwareVersion("v1.2.3"))
		assertEquals("Custom", HighRateRecorder.sanitizeFirmwareVersion("0.5.3-custom-20261202-deadbeef"))
		assertEquals("Unknown", HighRateRecorder.sanitizeFirmwareVersion("   "))
		assertEquals("Unknown", HighRateRecorder.sanitizeFirmwareVersion(null))
		assertEquals("TapDetection", HighRateRecorder.sanitizeResetSource("TapDetection"))
		assertEquals("Keybinding", HighRateRecorder.sanitizeResetSource("Keybinding"))
		assertEquals("WebSocketVRBridge", HighRateRecorder.sanitizeResetSource("WebSocketVRBridge"))
		assertEquals("ProtobufBridge", HighRateRecorder.sanitizeResetSource("ProtobufBridge"))
		assertEquals("ProtobufBridge", HighRateRecorder.sanitizeResetSource("ProtobufBridge: CustomBridge"))
		assertEquals("Other", HighRateRecorder.sanitizeResetSource("secret_custom_script"))
		assertEquals("full", HighRateRecorder.sanitizeResetType("full"))
		assertEquals("other", HighRateRecorder.sanitizeResetType("secret_reset"))

		val head = Tracker(hmdDev, 1, "1PASH5D1P17365", "Meta Quest 3S (1PASH5D1P17365)", TrackerPosition.HEAD, hasPosition = true, hasRotation = true, isComputed = true, isHmd = true, trackRotDirection = false).apply {
			status = TrackerStatus.OK
		}
		val lHand = Tracker(hmdDev, 2, "Quest Pro Left 1PASH5D1P17365", "Quest Pro Left Controller", TrackerPosition.LEFT_HAND, hasPosition = true, hasRotation = true, isComputed = true, trackRotDirection = false).apply {
			status = TrackerStatus.OK
		}
		val rHand = Tracker(hmdDev, 3, "LHR-DEADBEEF", "LHR-DEADBEEF Right Hand", TrackerPosition.RIGHT_HAND, hasPosition = true, hasRotation = true, isComputed = true, trackRotDirection = false).apply {
			status = TrackerStatus.OK
		}
		val hip = Tracker(udpDev, 4, "udp://AA:BB:CC:DD:EE:FF/0", "Tracker 89AB", TrackerPosition.HIP, trackerNum = 0, hasRotation = true, hasAcceleration = true, imuType = IMUType.ICM45686, trackRotDirection = false, magStatus = MagnetometerStatus.DISABLED).apply {
			status = TrackerStatus.OK
		}
		val chest = Tracker(hidDev, 5, "hid:0123456789AB", "C:\\Users\\secretuser\\SmolBrainR4-Personal", TrackerPosition.CHEST, trackerNum = 0, hasRotation = true, hasAcceleration = true, imuType = IMUType.BNO085, trackRotDirection = false).apply {
			status = TrackerStatus.OK
		}
		val waistDisc = Tracker(discDev, 6, "udp://FF:EE:DD:CC:BB:AA/0", "SecretDisconnectedTracker", TrackerPosition.WAIST, trackerNum = 0, hasRotation = true, hasAcceleration = true, imuType = IMUType.BMI270, trackRotDirection = false).apply {
			status = TrackerStatus.DISCONNECTED
		}

		val cfgFile = File(tempDir, "ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgFile)
		val resolver: (Tracker) -> String = { tr ->
			val rawKey = HighRateRecorder.buildRawTrackerIdentityKey(tr)
			var assigned = ""
			val cur = cfgMgr.config
			val res = IkHeadingConfigManager.resolveOrAssignTrackerId(cur.trackerIdSalt, LinkedHashMap(cur.trackerIdMap), rawKey)
			if (res.mutated) {
				cfgMgr.update { c ->
					val r2 = IkHeadingConfigManager.resolveOrAssignTrackerId(c.trackerIdSalt, c.trackerIdMap, rawKey)
					c.trackerIdSalt = r2.salt
					assigned = r2.id
				}
			} else {
				assigned = res.id
			}
			assigned
		}

		val recDir = File(tempDir, "secretuser_captures")
		val hpm1 = HumanPoseManager(listOf(head, lHand, rHand, hip, chest, waistDisc), emptyMap())
		val rec1 = HighRateRecorder(hpm1.skeleton, outputDir = recDir, autoWatchTrigger = false)
		rec1.trackerIdResolver = resolver
		val bin1 = rec1.startSession(recDir)
		val meta1 = rec1.currentMetaFile!!
		hip.dataTick()
		hpm1.skeleton.updateBones()
		rec1.capturePrePip()
		assertTrue(rec1.capturePostPose(nowNsOverride = 1_000_000_000L, forceEmit = true))
		rec1.onResetEvent("full", "secret_custom_script")
		rec1.onResetEvent("yaw", "TapDetection")
		rec1.onRecenterShiftEvent(
			deltaYawDeg = 45.25,
			dpM = 0.32,
			dRotDeg = 45.3,
			shiftedImuCount = 9,
			source = "HmdRecenterGuard",
		)
		rec1.onResetEvent("recenter_shift", "secret_custom_script")
		rec1.onResetEvent("mounting", "ContinuousAutoMount")
		assertEquals(1L, rec1.stopSession())

		val metaText1 = meta1.readText(Charsets.UTF_8)
		val resetsText1 = File(recDir, bin1.nameWithoutExtension + "_resets.jsonl").readText(Charsets.UTF_8)
		val cfgText = cfgFile.readText(Charsets.UTF_8)

		val banned = listOf(
			"AA:BB:CC:DD:EE:FF",
			"FF:EE:DD:CC:BB:AA",
			"192.168.1.42",
			"1PASH5D1P17365",
			"LHR-DEADBEEF",
			"0123456789AB",
			"Tracker 89AB",
			"89AB",
			"secretuser",
			"SmolBrainR4-Personal",
			"deadbeef",
			"0.5.3-custom",
			"secret_custom_script",
			"SecretDisconnectedTracker",
		)
		for (token in banned) {
			assertFalse(metaText1.contains(token, ignoreCase = true), "PII token leaked into .meta.json: $token")
			assertFalse(resetsText1.contains(token, ignoreCase = true), "PII token leaked into _resets.jsonl: $token")
			if (token != "89AB") {
				assertFalse(cfgText.contains(token, ignoreCase = true), "PII token leaked into ik_heading_config.yml: $token")
			}
		}
		assertFalse(metaText1.contains("\"displayName\""))
		assertFalse(metaText1.contains("\"hardwareIdentifier\""))
		assertFalse(metaText1.contains("\"mcuType\""))
		assertFalse(metaText1.contains("\"boardType\""))
		assertFalse(metaText1.contains("\"deviceOrigin\""))

		assertTrue(metaText1.contains("\"recorderVersion\": \"SHARK-HRR-v1\""))
		assertTrue(metaText1.contains("\"osFamily\": \"${HighRateRecorder.classifyOsFamily()}\""))
		assertTrue(metaText1.contains("\"role\": \"HEAD\", \"connected\": true, \"hasPosition\": true, \"deviceModel\": \"Quest 3S\""))
		assertTrue(metaText1.contains("\"role\": \"LEFT_HAND\", \"connected\": true, \"hasPosition\": true, \"deviceModel\": \"Quest Pro\""))
		assertTrue(metaText1.contains("\"role\": \"RIGHT_HAND\", \"connected\": true, \"hasPosition\": true, \"deviceModel\": \"Custom / Unknown\""))
		assertTrue(metaText1.contains("\"role\": \"HIP\", \"trackerId\": \"T1\", \"name\": \"T1\", \"connected\": true, \"connectionClass\": \"UDP\", \"isImu\": true, \"hasAcceleration\": true, \"protocolVersion\": 22, \"imuType\": \"ICM45686\", \"magStatus\": \"DISABLED\", \"boardClass\": \"Official SlimeVR\", \"firmwareVersion\": \"0.5.3\", \"trackerNum\": 0"))
		assertTrue(metaText1.contains("\"role\": \"CHEST\", \"trackerId\": \"T2\", \"name\": \"T2\", \"connected\": true, \"connectionClass\": \"HID\", \"isImu\": true, \"hasAcceleration\": true, \"protocolVersion\": 0, \"imuType\": \"BNO085\", \"magStatus\": \"NOT_SUPPORTED\", \"boardClass\": \"Custom\", \"firmwareVersion\": \"Custom\", \"trackerNum\": 0"))
		assertTrue(metaText1.contains("\"role\": \"WAIST\", \"trackerId\": \"\", \"name\": \"\", \"connected\": false, \"connectionClass\": \"\", \"isImu\": false, \"hasAcceleration\": false, \"protocolVersion\": 0, \"imuType\": \"UNKNOWN\", \"magStatus\": \"NOT_SUPPORTED\", \"boardClass\": \"Custom\", \"firmwareVersion\": \"Unknown\", \"trackerNum\": -1"))

		assertTrue(resetsText1.contains("\"type\":\"full\",\"source\":\"Other\""))
		assertTrue(resetsText1.contains("\"type\":\"yaw\",\"source\":\"TapDetection\""))
		assertTrue(
			resetsText1.contains(
				"\"type\":\"recenter_shift\",\"source\":\"HmdRecenterGuard\",\"deltaYawDeg\":45.2500,\"dpM\":0.3200,\"dRotDeg\":45.300,\"shiftedImuCount\":9",
			),
		)
		assertTrue(resetsText1.contains("\"type\":\"recenter_shift\",\"source\":\"Other\",\"deltaYawDeg\":0.0000"))
		val recenterLines = resetsText1.lines().filter { it.contains("\"type\":\"recenter_shift\"") }
		assertEquals(2, recenterLines.size)
		for (rl in recenterLines) {
			assertFalse(rl.contains("\"resetCounter\""), "recenter_shift entries must omit resetCounter so offline reset_counter maps stay clean: $rl")
		}
		assertEquals("recenter_shift", HighRateRecorder.sanitizeResetType("recenter_shift"))
		assertEquals("HmdRecenterGuard", HighRateRecorder.sanitizeResetSource("HmdRecenterGuard"))
		assertTrue(
			resetsText1.contains("\"resetCounter\":3,\"type\":\"mounting\",\"source\":\"ContinuousAutoMount\""),
			"recenter_shift events must not increment resetCounter (expected mounting to be resetCounter=3)",
		)

		// Reload config from disk, swap HIP <-> CHEST slots, and confirm T1 / T2 remain stable
		val reloadedCfg = IkHeadingConfigManager(cfgFile).load()
		assertEquals(32, reloadedCfg.trackerIdSalt.length)
		assertEquals(2, reloadedCfg.trackerIdMap.size)
		assertTrue(reloadedCfg.trackerIdMap.keys.all { it.length == 64 && it.all { ch -> ch in '0'..'9' || ch in 'a'..'f' } })

		hip.trackerPosition = TrackerPosition.CHEST
		chest.trackerPosition = TrackerPosition.HIP
		val hpm2 = HumanPoseManager(listOf(head, lHand, rHand, hip, chest), emptyMap())
		val rec2 = HighRateRecorder(hpm2.skeleton, outputDir = recDir, autoWatchTrigger = false)
		rec2.trackerIdResolver = { tr ->
			IkHeadingConfigManager.resolveOrAssignTrackerId(reloadedCfg.trackerIdSalt, reloadedCfg.trackerIdMap, HighRateRecorder.buildRawTrackerIdentityKey(tr)).id
		}
		rec2.startSession(recDir)
		val meta2 = rec2.currentMetaFile!!
		rec2.stopSession()
		val metaText2 = meta2.readText(Charsets.UTF_8)
		assertTrue(metaText2.contains("\"role\": \"CHEST\", \"trackerId\": \"T1\", \"name\": \"T1\""))
		assertTrue(metaText2.contains("\"role\": \"HIP\", \"trackerId\": \"T2\", \"name\": \"T2\""))
	}

	@Test
	fun testDualSinkConcurrentManualAndCalibRecording(@TempDir tempDir: File) {
		val (hpm, tr) = buildRig()
		val sk = hpm.skeleton
		val rec = HighRateRecorder(sk, outputDir = tempDir, autoWatchTrigger = false)
		var nowNs = 10_000_000_000L

		fun emitFrame() {
			nowNs += HighRateRecorder.MIN_EMIT_INTERVAL_NS
			tr[TrackerPosition.CHEST]!!.dataTick()
			sk.updateBones()
			rec.capturePrePip()
			assertTrue(rec.capturePostPose(nowNsOverride = nowNs))
		}

		// 1. Calibration-only recording must NOT report isRecording or increment manual framesWritten
		val soloCalibFile = rec.startCalibRecording("proportions", tempDir)
		assertNotNull(soloCalibFile)
		assertTrue(rec.isCalibRecording)
		assertFalse(rec.isRecording)
		assertEquals(0L, rec.getFramesWritten())
		repeat(4) { emitFrame() }
		assertEquals(0L, rec.getFramesWritten())
		val soloInfo = rec.stopCalibRecording()?.getNow(null)
		assertNotNull(soloInfo)
		assertFalse(rec.isCalibRecording)
		assertTrue(soloInfo!!.fileName.startsWith("autocalib_proportions_"))
		assertEquals(HighRateRecorder.HEADER_BYTES + 4L * HighRateRecorder.RECORD_BYTES, soloInfo.bytes)
		assertTrue(File(soloInfo.path).isFile)

		// 2. Concurrent manual + calibration recording with independent lifecycles and reset isolation
		val manualBin = rec.startRecording(tempDir)
		assertTrue(rec.isRecording)
		assertFalse(rec.isCalibRecording)
		repeat(5) { emitFrame() }
		rec.onResetEvent("full", "TapDetection")
		assertEquals(5L, rec.getFramesWritten())

		val calibBin = rec.startCalibRecording("mounting", tempDir)
		assertNotNull(calibBin)
		assertTrue(rec.isRecording)
		assertTrue(rec.isCalibRecording)
		repeat(7) { emitFrame() }
		rec.onResetEvent("mounting", "ContinuousAutoMount")
		assertEquals(12L, rec.getFramesWritten())

		val calibInfo = rec.stopCalibRecording()?.getNow(null)
		assertNotNull(calibInfo)
		assertFalse(rec.isCalibRecording)
		assertTrue(rec.isRecording, "Stopping calibSession must not stop active manualSession")
		assertTrue(calibInfo!!.fileName.startsWith("autocalib_mounting_"))
		assertEquals(HighRateRecorder.HEADER_BYTES + 7L * HighRateRecorder.RECORD_BYTES, calibInfo.bytes)
		assertTrue(File(calibInfo.path).isFile, "stopCalibRecording must never delete the calibration recording")
		val calibResets = File(tempDir, File(calibInfo.path).nameWithoutExtension + "_resets.jsonl").readLines(Charsets.UTF_8).filter { it.isNotBlank() }
		assertEquals(1, calibResets.size, "Pre-start manual resets must not bleed into calibSession")
		assertTrue(calibResets[0].contains("\"type\":\"mounting\""))

		repeat(3) { emitFrame() }
		val manualWritten = rec.stopRecording()
		assertFalse(rec.isRecording)
		assertEquals(15L, manualWritten)
		assertEquals(HighRateRecorder.HEADER_BYTES + 15L * HighRateRecorder.RECORD_BYTES, manualBin.length())
		val manualResets = File(tempDir, manualBin.nameWithoutExtension + "_resets.jsonl").readLines(Charsets.UTF_8).filter { it.isNotBlank() }
		assertEquals(2, manualResets.size)
		assertTrue(manualResets[0].contains("\"type\":\"full\""))
		assertTrue(manualResets[1].contains("\"type\":\"mounting\""))

		// 3. shutdown() flushes & closes active calibSession without deleting its file
		val shutCalib = rec.startCalibRecording("setup", tempDir)!!
		repeat(2) { emitFrame() }
		rec.shutdown()
		assertFalse(rec.isCalibRecording)
		assertTrue(shutCalib.isFile)
		assertEquals(HighRateRecorder.HEADER_BYTES + 2L * HighRateRecorder.RECORD_BYTES, shutCalib.length())
	}

	// Tier 1, one producer and the recorder watcher, <8 MiB. Keep the writer busy
	// with a manual open. Neither a full frame pool nor the manual file lock may
	// delay calibration stop or let a restart take the previous session's data.
	@Test
	fun testDetachedCalibrationQueuesSurviveBlockedWriterAndShutdown(@TempDir tempDir: File) {
		val (hpm, _) = buildRig()
		val rec = HighRateRecorder(hpm.skeleton, tempDir, autoWatchTrigger = true)
		val pose = Thread.currentThread()
		val busy = CountDownLatch(1)
		val release = CountDownLatch(1)
		try {
			rec.trackerIdResolver = {
				if (Thread.currentThread() !== pose) {
					busy.countDown()
					release.await(10, TimeUnit.SECONDS)
				}
				"T1"
			}
			File(tempDir, "RECORD_ACTIVE").writeText("start")
			assertTrue(busy.await(5, TimeUnit.SECONDS))
			val first = checkNotNull(rec.startCalibRecording("mounting"))
			repeat(510) { assertTrue(rec.capturePostPose(it.toLong() + 1, forceEmit = true)) }
			rec.onResetEvent("yaw", "TapDetection")
			val firstSave = checkNotNull(rec.stopCalibRecording())
			assertFalse(rec.isCalibRecording)
			assertFalse(firstSave.isDone)
			val second = checkNotNull(rec.startCalibRecording("mounting"))
			assertTrue(first != second)
			rec.onResetEvent("full", "TapDetection")
			repeat(2) { assertTrue(rec.capturePostPose(it.toLong() + 511, forceEmit = true)) }
			assertFalse(rec.capturePostPose(513L, forceEmit = true))
			val secondSave = checkNotNull(rec.stopCalibRecording())
			assertFalse(secondSave.isDone)
			assertFalse(firstSave.isDone)
			// A stalled disk cannot consume unbounded handles on rapid retries.
			// Refuse a new recording before accepting it, never at its Stop.
			val retries = mutableListOf<java.util.concurrent.CompletableFuture<HighRateRecorder.CalibRecordingInfo?>>()
			while (retries.size < 10 && rec.startCalibRecording("setup") != null) {
				retries.add(checkNotNull(rec.stopCalibRecording()))
			}
			assertTrue(retries.size in 1..9)
			assertFalse(rec.isCalibRecording)
			release.countDown()
			rec.shutdown()
			for (save in retries) assertEquals(HighRateRecorder.HEADER_BYTES.toLong(), save.getNow(null)?.bytes)
			val files = listOf(first, second)
			val saves = listOf(firstSave, secondSave)
			for (i in files.indices) {
				val bin = files[i]
				val info = checkNotNull(saves[i].getNow(null))
				assertEquals(bin.absolutePath, info.path)
				assertEquals(bin.length(), info.bytes)
				val frames = if (i == 0) 510 else 2
				val t0 = if (i == 0) 1L else 511L
				assertEquals(HighRateRecorder.HEADER_BYTES + frames.toLong() * HighRateRecorder.RECORD_BYTES, info.bytes)
				val data = ByteBuffer.wrap(bin.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
				for (j in 0 until frames) assertEquals(t0 + j, data.getLong(HighRateRecorder.HEADER_BYTES + j * HighRateRecorder.RECORD_BYTES))
				val reset = File(tempDir, bin.nameWithoutExtension + "_resets.jsonl").readLines().single()
				assertTrue(reset.contains(if (i == 0) "\"type\":\"yaw\"" else "\"type\":\"full\""))
				val meta = File(tempDir, bin.nameWithoutExtension + ".meta.json").readText()
				assertTrue(meta.contains("\"finished\": true"))
				assertTrue(meta.contains("\"droppedFrames\": $i,"))
			}
		} finally {
			release.countDown()
			rec.shutdown()
		}
	}

	// Tier 1, one producer and the recorder watcher, <8 MiB. Both sinks own
	// the overlapping frames even if manual Stop drains them first.
	@Test
	fun testLiveDualSinkFramesAndResetsRemainIndependent(@TempDir tempDir: File) {
		val (hpm, _) = buildRig()
		val rec = HighRateRecorder(hpm.skeleton, tempDir, autoWatchTrigger = true)
		try {
			val manual = rec.startRecording()
			assertTrue(rec.capturePostPose(1L, forceEmit = true))
			rec.onResetEvent("yaw", "TapDetection")
			val calibration = checkNotNull(rec.startCalibRecording("setup"))
			repeat(10) { assertTrue(rec.capturePostPose(2L + it, forceEmit = true)) }
			rec.onResetEvent("mounting", "ContinuousAutoMount")
			val save = checkNotNull(rec.stopCalibRecording())
			rec.onResetEvent("full", "TapDetection")
			assertTrue(rec.capturePostPose(12L, forceEmit = true))
			assertEquals(12L, rec.stopRecording())
			assertEquals(calibration.absolutePath, save.get(5, TimeUnit.SECONDS)?.path)
			val a = manual.readBytes()
			val b = calibration.readBytes()
			val start = HighRateRecorder.HEADER_BYTES
			val width = HighRateRecorder.RECORD_BYTES
			assertEquals(start + 10 * width, b.size)
			assertTrue(a.copyOfRange(start + width, start + 11 * width).contentEquals(b.copyOfRange(start, b.size)))
			val events = File(tempDir, manual.nameWithoutExtension + "_resets.jsonl").readLines()
			assertEquals(3, events.size)
			assertEquals(events[1], File(tempDir, calibration.nameWithoutExtension + "_resets.jsonl").readLines().single())
		} finally {
			rec.shutdown()
		}
	}

	@Test
	fun testCalibrationHoldStopsAtOneHundredMilliseconds() {
		// Tier 1, one core, <8 MiB. A fresh head drives polls of the same hip packet.
		val (hpm, tr) = buildRig()
		val hip = tr.getValue(TrackerPosition.HIP)
		val head = tr.getValue(TrackerPosition.HEAD)
		val b = IkCaptureBuffer(1)
		hip.setRotation(Quaternion.IDENTITY)
		head.setRotation(Quaternion.IDENTITY)
		val receipt = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
		receipt.setLong(hip, 5_000_000_000L)
		assertEquals(50.0, hip.hardPacketAgeMs())
		for (age in longArrayOf(80, 100, 110)) {
			val now = hip.lastDataTickNs + age * 1_000_000L
			receipt.setLong(head, now)
			assertTrue(b.read(hpm.skeleton, arrayOf(hip), now))
		}
		assertEquals(listOf(1, 1, 0), b.valid.take(b.count))
	}

	@Test
	fun testCaptureCompactionPreservesEverySensorAtTheSameSourceTime() {
		val b = IkCaptureBuffer(11)
		val q = FloatArray(44)
		val a = FloatArray(33)
		for (step in 0 until 75_000) {
			q[43] = step.toFloat()
			a[32] = -step.toFloat()
			val i = b.direct(step * 0.005, step, q, a, dev.slimevr.config.ArmsResetModes.BACK)
			if (i < 0) continue
			b.hPos[i * 3] = step.toFloat()
			b.hAge[i] = (step % 30_000).toShort()
			b.qAge[i * 11 + 10] = ((step + 1) % 30_000).toShort()
			b.aAge[i * 11 + 10] = ((step + 2) % 30_000).toShort()
			b.right.position[i * 3 + 2] = step.toFloat()
			b.right.age[i] = ((step + 3) % 30_000).toShort()
			b.left.rotation[i * 4 + 3] = -step.toFloat()
			b.left.age[i] = ((step + 4) % 30_000).toShort()
		}
		assertEquals(18_750, b.count)
		for (i in 0 until b.count) {
			val source = i * 4
			assertEquals(source * 0.005, b.t[i])
			assertEquals(source, b.valid[i])
			assertEquals(source.toFloat(), b.q[i * 44 + 43])
			assertEquals(-source.toFloat(), b.a[i * 33 + 32])
			assertEquals(source.toFloat(), b.hPos[i * 3])
			assertEquals((source % 30_000).toShort(), b.hAge[i])
			assertEquals(((source + 1) % 30_000).toShort(), b.qAge[i * 11 + 10])
			assertEquals(((source + 2) % 30_000).toShort(), b.aAge[i * 11 + 10])
			assertEquals(source.toFloat(), b.right.position[i * 3 + 2])
			assertEquals(((source + 3) % 30_000).toShort(), b.right.age[i])
			assertEquals(-source.toFloat(), b.left.rotation[i * 4 + 3])
			assertEquals(((source + 4) % 30_000).toShort(), b.left.age[i])
		}
	}

	/**
	 * Invariant: HighRateRecorder latches native device connection/position/model (`nativeEverConn`)
	 * so closing SteamVR (`status.sendData = false`) before stopping still preserves `connected: true`,
	 * `hasPosition: true`, and `deviceModel` in `.meta.json`, and resets cleanly on a fresh session.
	 * Tier: Tier 1 (parallel-safe, isolated @TempDir, zero shared mutable state).
	 * Headroom budget: 1 core, < 64 MB RAM.
	 */
	@Test
	fun testNativeEverConnLatchSurvivesSteamVrDisconnectAndResetsOnNewSession(@TempDir tempDir: File) {
		val head = makeNative(1, "Quest Pro HMD", TrackerPosition.HEAD, isHmd = true)
		val lHand = makeNative(2, "Quest Pro Left Controller", TrackerPosition.LEFT_HAND)
		val rHand = makeNative(3, "Quest Pro Right Controller", TrackerPosition.RIGHT_HAND)
		val hip = makeImu(4, "test:hip", TrackerPosition.HIP)
		val waist = makeImu(5, "test:waist", TrackerPosition.WAIST)
		val chest = makeImu(6, "test:chest", TrackerPosition.CHEST)
		val lul = makeImu(7, "test:lul", TrackerPosition.LEFT_UPPER_LEG)
		val rul = makeImu(8, "test:rul", TrackerPosition.RIGHT_UPPER_LEG)
		val lll = makeImu(9, "test:lll", TrackerPosition.LEFT_LOWER_LEG)
		val rll = makeImu(10, "test:rll", TrackerPosition.RIGHT_LOWER_LEG)
		val all = listOf(head, lHand, rHand, hip, waist, chest, lul, rul, lll, rll)
		val hpm = HumanPoseManager(all, emptyMap())
		val sk = hpm.skeleton
		val rec = sk.highRateRecorder

		// Session 1: rHand starts disconnected, connects mid-session (exercising latchNativeDevices()
		// inside capturePostPose()), then SteamVR disconnects all 3 native devices before stop.
		val dir1 = File(tempDir, "sess1").apply { mkdirs() }
		rHand.status = TrackerStatus.DISCONNECTED
		assertFalse(rHand.status.sendData)
		rec.startSession(dir1)
		val meta1 = rec.currentMetaFile!!
		head.position = Vector3(0f, 1.65f, 0f)
		head.setRotation(Quaternion.IDENTITY)
		head.dataTick()
		lHand.position = Vector3(-0.3f, 1.1f, -0.3f)
		lHand.setRotation(Quaternion.IDENTITY)
		lHand.dataTick()
		hip.setRotation(Quaternion.IDENTITY)
		hip.dataTick()

		// Frame 1: head + lHand connected, rHand still disconnected.
		rec.capturePrePip()
		assertTrue(rec.capturePostPose(nowNsOverride = 1_000_000_000L, forceEmit = true))

		// Frame 2: rHand connects mid-session -> latchNativeDevices() in capturePostPose() latches it.
		rHand.status = TrackerStatus.OK
		rHand.position = Vector3(0.3f, 1.1f, -0.3f)
		rHand.setRotation(Quaternion.IDENTITY)
		rHand.dataTick()
		rec.capturePrePip()
		assertTrue(rec.capturePostPose(nowNsOverride = 1_010_000_000L, forceEmit = true))

		// Simulate SteamVR shutting down before the user stops recording, with a post-disconnect frame.
		head.status = TrackerStatus.DISCONNECTED
		lHand.status = TrackerStatus.DISCONNECTED
		rHand.status = TrackerStatus.DISCONNECTED
		assertFalse(head.status.sendData)
		assertFalse(lHand.status.sendData)
		assertFalse(rHand.status.sendData)
		hip.dataTick()
		rec.capturePrePip()
		assertTrue(rec.capturePostPose(nowNsOverride = 1_020_000_000L, forceEmit = true))

		rec.stopSession()
		val json1 = meta1.readText()
		val nativeBlock1 = json1.substringAfter("\"nativeDevices\":").substringBefore("\"imuTrackers\":")
		for (role in listOf("HEAD", "LEFT_HAND", "RIGHT_HAND")) {
			val entry = nativeBlock1.lineSequence().firstOrNull { it.contains("\"role\": \"$role\"") }
			assertNotNull(entry, "Session 1 missing nativeDevices entry for $role")
			assertTrue(entry!!.contains("\"connected\": true"), "Session 1 $role should stay connected=true: $entry")
			assertTrue(entry.contains("\"hasPosition\": true"), "Session 1 $role should stay hasPosition=true: $entry")
			assertTrue(entry.contains("\"deviceModel\": \"Quest Pro\""), "Session 1 $role should preserve Quest Pro model: $entry")
		}

		// Session 2: fresh session while all 3 native devices are disconnected must reset latch cleanly.
		val dir2 = File(tempDir, "sess2").apply { mkdirs() }
		rec.startSession(dir2)
		val meta2 = rec.currentMetaFile!!
		hip.dataTick()
		rec.capturePrePip()
		assertTrue(rec.capturePostPose(nowNsOverride = 2_000_000_000L, forceEmit = true))
		rec.stopSession()

		val json2 = meta2.readText()
		val nativeBlock2 = json2.substringAfter("\"nativeDevices\":").substringBefore("\"imuTrackers\":")
		for (role in listOf("HEAD", "LEFT_HAND", "RIGHT_HAND")) {
			val entry = nativeBlock2.lineSequence().firstOrNull { it.contains("\"role\": \"$role\"") }
			assertNotNull(entry, "Session 2 missing nativeDevices entry for $role")
			assertTrue(entry!!.contains("\"connected\": false"), "Session 2 $role must reset to connected=false: $entry")
			assertTrue(entry.contains("\"hasPosition\": false"), "Session 2 $role must reset to hasPosition=false: $entry")
			assertTrue(entry.contains("\"deviceModel\": \"\""), "Session 2 $role must reset deviceModel to empty: $entry")
		}
	}

	/**
	 * Invariant: HighRateRecorder.shutdown() never blocks indefinitely on sessionLock when
	 * the writer thread is stalled inside openManual() (uninterruptible-style wait), returns
	 * cleanly within shutdownJoinTimeoutNs + grace with isRecording == false, and once the
	 * writer unblocks it exits cleanly without resurrecting isRecording = true.
	 * Tier: Tier 1 (parallel-safe, isolated @TempDir, zero shared mutable state).
	 * Headroom budget: 1 core + 1 daemon writer thread, < 16 MB RAM.
	 */
	@Test
	fun testShutdownReturnsWithinBoundWhenWriterHoldsSessionLock(@TempDir tempDir: File) {
		val (hpm, _) = buildRig()
		val rec = HighRateRecorder(hpm.skeleton, outputDir = tempDir, autoWatchTrigger = true)
		rec.shutdownJoinTimeoutNs = 250_000_000L
		val caller = Thread.currentThread()
		val entered = CountDownLatch(1)
		val released = AtomicBoolean(false)
		val writerRef = AtomicReference<Thread?>(null)

		try {
			rec.trackerIdResolver = {
				if (Thread.currentThread() !== caller) {
					writerRef.compareAndSet(null, Thread.currentThread())
					entered.countDown()
					while (!released.get()) {
						LockSupport.parkNanos(1_000_000L)
					}
				}
				"T1"
			}

			File(tempDir, "RECORD_ACTIVE").writeText("start")
			assertTrue(entered.await(5, TimeUnit.SECONDS), "Writer thread must enter openManual() while holding sessionLock")
			val writer = checkNotNull(writerRef.get())

			val t0 = System.nanoTime()
			rec.shutdown()
			val elapsedNs = System.nanoTime() - t0

			val maxAllowedNs = rec.shutdownJoinTimeoutNs + 1_000_000_000L
			assertTrue(
				elapsedNs < maxAllowedNs,
				"shutdown() must return within bounded timeout (elapsed=${elapsedNs / 1_000_000L} ms, bound=${maxAllowedNs / 1_000_000L} ms)",
			)
			assertFalse(rec.isRecording, "isRecording must be false immediately after bounded shutdown")
			assertTrue(writer.isAlive, "Stalled writer should still be alive until unblocked so timeout path is exercised")

			released.set(true)
			LockSupport.unpark(writer)
			writer.join(5_000L)
			assertFalse(writer.isAlive, "Writer thread must exit cleanly after unblocking")
			assertFalse(rec.isRecording, "Late-unblocking openManual() must not resurrect isRecording = true after shutdown")
		} finally {
			released.set(true)
			writerRef.get()?.let { LockSupport.unpark(it) }
			rec.shutdown()
		}
	}

	@Test
	fun testSlimeHr2OpticalVelocitiesFlagsAndImuAccelAge(@TempDir tempDir: File) {
		val (hpm, tr) = buildRig()
		val sk = hpm.skeleton
		val rec = sk.highRateRecorder
		val head = tr.getValue(TrackerPosition.HEAD)
		val chest = tr.getValue(TrackerPosition.CHEST)
		val binFile = rec.startSession(tempDir)

		chest.setAcceleration(Vector3(0f, 9.81f, 0f))
		val t1 = System.nanoTime()
		head.updateOpticalFromOpenVr(
			posX = 0.1f,
			posY = 1.65f,
			posZ = -0.2f,
			qx = 0f,
			qy = 0f,
			qz = 0f,
			qw = 1f,
			vx = 0.5f,
			vy = -0.1f,
			vz = 0.25f,
			wx = 1.1f,
			wy = -0.4f,
			wz = 0.3f,
			realUpdate = true,
			nowNs = t1,
		)
		val expectedAccelAgeMs = ((t1 + 10_000_000L) - chest.lastAccelTickNs) * 1e-6f
		assertTrue(rec.capturePostPose(nowNsOverride = t1 + 10_000_000L, forceEmit = true))

		// Second poll is NOT a real optical update (extrapolated tick):
		// live pose advances to 0.12f, but recorder MUST emit exact duplicate real pose 0.10f
		// with growing age_ms and updated=0.
		head.updateOpticalFromOpenVr(
			posX = 0.12f,
			posY = 1.65f,
			posZ = -0.2f,
			qx = 0f,
			qy = 0f,
			qz = 0f,
			qw = 1f,
			vx = 0.5f,
			vy = -0.1f,
			vz = 0.25f,
			wx = 1.1f,
			wy = -0.4f,
			wz = 0.3f,
			realUpdate = false,
			nowNs = t1 + 15_000_000L,
		)
		assertTrue(rec.capturePostPose(nowNsOverride = t1 + 15_000_000L, forceEmit = true))

		// Third poll IS a real optical update arriving at 2 ms before emit:
		// recorder emits fresh pose 0.15f with age_ms = 2 ms and updated=1.
		head.updateRealOpticalSnapshot(
			posX = 0.15f,
			posY = 1.66f,
			posZ = -0.21f,
			qx = 0f,
			qy = 0f,
			qz = 0f,
			qw = 1f,
			vx = 0.7f,
			vy = -0.05f,
			vz = 0.20f,
			wx = 1.2f,
			wy = -0.3f,
			wz = 0.25f,
			tickNs = t1 + 18_000_000L,
		)
		assertTrue(rec.capturePostPose(nowNsOverride = t1 + 20_000_000L, forceEmit = true))

		// Frame 3: OpenVR deactivation clears opticalOpenVrActive and zeroes rawOptAngVel*
		head.setOpticalOpenVrActive(false)
		assertEquals(0f, head.rawOptAngVelX, 1e-6f)
		assertEquals(0f, head.rawOptAngVelY, 1e-6f)
		assertEquals(0f, head.rawOptAngVelZ, 1e-6f)
		assertTrue(rec.capturePostPose(nowNsOverride = t1 + 25_000_000L, forceEmit = true))
		assertEquals(4L, rec.stopSession())

		val bb = ByteBuffer.wrap(binFile.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
		val f0 = HighRateRecorder.HEADER_BYTES
		val f1 = f0 + HighRateRecorder.RECORD_BYTES
		val f2 = f1 + HighRateRecorder.RECORD_BYTES
		val f3 = f2 + HighRateRecorder.RECORD_BYTES

		val flags0 = bb.getInt(f0 + 16)
		assertTrue((flags0 and (1 shl 0)) != 0, "Frame 0 HEAD real optical update bit 0 must be set")
		assertTrue((flags0 and (1 shl 26)) != 0, "Frame 0 HEAD opticalOpenVrActive bit 26 must be set")
		assertEquals(0, flags0 and (1 shl 27), "LEFT_HAND opticalOpenVrActive bit 27 must be clear")
		assertEquals(0, flags0 and (1 shl 28), "RIGHT_HAND opticalOpenVrActive bit 28 must be clear")

		// nat[0] pos @ +24, lin_vel @ +52, ang_vel @ +64, age_ms @ +76
		assertEquals(0.1f, bb.getFloat(f0 + 24), 1e-6f)
		assertEquals(0.5f, bb.getFloat(f0 + 52), 1e-6f)
		assertEquals(-0.1f, bb.getFloat(f0 + 56), 1e-6f)
		assertEquals(0.25f, bb.getFloat(f0 + 60), 1e-6f)
		assertEquals(1.1f, bb.getFloat(f0 + 64), 1e-6f)
		assertEquals(-0.4f, bb.getFloat(f0 + 68), 1e-6f)
		assertEquals(0.3f, bb.getFloat(f0 + 72), 1e-6f)
		assertEquals(10.0f, bb.getFloat(f0 + 76), 1e-4f)

		// imu[2] CHEST accel_age_ms @ 24 + 168 + 2*52 + 48 = 344; imu[0] HIP unset sentinel @ 240
		val chestAccelAgeMs = bb.getFloat(f0 + 344)
		assertTrue(chestAccelAgeMs > 0f, "CHEST accel_age_ms must be positive")
		assertEquals(expectedAccelAgeMs, chestAccelAgeMs, 1e-2f)
		assertEquals(-1f, bb.getFloat(f0 + 240), 1e-6f, "Unset IMU accel_age_ms must emit -1f sentinel")

		// Frame 1: realUpdate=false keeps bit 0 clear, exact duplicate real pose 0.1f, age_ms advances to 15 ms
		val flags1 = bb.getInt(f1 + 16)
		assertEquals(0, flags1 and (1 shl 0), "Frame 1 extrapolated poll must not set HEAD updated bit 0")
		assertTrue((flags1 and (1 shl 26)) != 0, "Frame 1 HEAD opticalOpenVrActive bit 26 must stay set")
		assertEquals(0.1f, bb.getFloat(f1 + 24), 1e-6f, "Frame 1 must duplicate non-interpolated real pose, not live 0.12f")
		assertEquals(15.0f, bb.getFloat(f1 + 76), 1e-4f)
		assertEquals(0.12f, head.position.x, 1e-6f, "Live Tracker.position must still hold interpolated 0.12f")

		// Frame 2: real snapshot updated directly (bypassing live pose) emits fresh 0.15f, age_ms = 2 ms, updated=1
		val flags2 = bb.getInt(f2 + 16)
		assertTrue((flags2 and (1 shl 0)) != 0, "Frame 2 real snapshot update must set HEAD updated bit 0")
		assertTrue((flags2 and (1 shl 26)) != 0, "Frame 2 HEAD opticalOpenVrActive bit 26 must stay set")
		assertEquals(0.15f, bb.getFloat(f2 + 24), 1e-6f)
		assertEquals(1.66f, bb.getFloat(f2 + 28), 1e-6f)
		assertEquals(0.7f, bb.getFloat(f2 + 52), 1e-6f)
		assertEquals(2.0f, bb.getFloat(f2 + 76), 1e-4f)

		// Frame 3: after OpenVR deactivation, bit 26 is clear and native.ang_vel emits 0f
		val flags3 = bb.getInt(f3 + 16)
		assertEquals(0, flags3 and (1 shl 26), "Frame 3 HEAD opticalOpenVrActive bit 26 must be clear after deactivation")
		assertEquals(0f, bb.getFloat(f3 + 64), 1e-6f)
		assertEquals(0f, bb.getFloat(f3 + 68), 1e-6f)
		assertEquals(0f, bb.getFloat(f3 + 72), 1e-6f)
	}
}

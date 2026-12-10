package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkSkeletonCaptureHelper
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
		assertEquals(HighRateRecorder.MAGIC, String(magicBytes, Charsets.US_ASCII))
		assertEquals(1, bb.int)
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

			// Jump to IMU slot 2 (CHEST) lin_acc: 24 + 96 + 2*48 + 32 = 248
			bb.position(recStart + 24 + 96 + 2 * 48 + 32)
			val ax = bb.float
			val ay = bb.float
			val az = bb.float
			assertEquals(expectedChestAcc[i].x, ax, 1e-6f)
			assertEquals(expectedChestAcc[i].y, ay, 1e-6f)
			assertEquals(expectedChestAcc[i].z, az, 1e-6f)

			// Jump to pre_pos slot 0 (CHEST): 24 + 96 + 432 = 552
			bb.position(recStart + 552)
			assertEquals(expectedChestPos[i].x, bb.float, 1e-6f)
			assertEquals(expectedChestPos[i].y, bb.float, 1e-6f)
			assertEquals(expectedChestPos[i].z, bb.float, 1e-6f)

			// Jump to post_pos slot 2 (HIP): 636 + 2*12 = 660
			bb.position(recStart + 660)
			assertEquals(expectedPostHipPos[i].x, bb.float, 1e-6f)
			assertEquals(expectedPostHipPos[i].y, bb.float, 1e-6f)
			assertEquals(expectedPostHipPos[i].z, bb.float, 1e-6f)

			// Jump to pip_deltas (720)
			bb.position(recStart + 720)
			for (k in 0 until 12) {
				assertEquals(expectedDeltas[i][k], bb.float, 1e-6f)
			}

			// Tail: seqNum & droppedFrames (768)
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
		assertTrue(abs(size - (32L + 25L * 776L)) == 0L)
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
		val soloInfo = rec.stopCalibRecording()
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

		val calibInfo = rec.stopCalibRecording()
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

	@Test
	fun testIkCaptureBufferCompactHalfInPlaceAndIntervalDoubling() {
		assertEquals(24_000, IkCaptureBuffer.DEFAULT_MAX_FRAMES)

		val buf = IkCaptureBuffer(
			kSlots = 9,
			useBitmasks = true,
			trackFreshMask = true,
			includeHandRotAndReset = true,
			initialCap = 24_000,
			maxFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
		)
		val hPos = FloatArray(3)
		val hRot = FloatArray(4)
		val qRaw = FloatArray(9 * 4)
		val aRaw = FloatArray(9 * 3)
		val hPosL = FloatArray(3)
		val hRotL = FloatArray(4)
		val hPosR = FloatArray(3)
		val hRotR = FloatArray(4)
		for (i in 0 until 24_000) {
			hPos[0] = i * 0.001f
			hPos[1] = 1.6f + i * 1e-5f
			hPos[2] = -i * 0.002f
			hRot[0] = (i % 7) * 0.01f
			hRot[1] = (i % 11) * 0.01f
			hRot[2] = (i % 13) * 0.01f
			hRot[3] = 1.0f
			for (k in 0 until 9) {
				qRaw[k * 4 + 0] = (i + k) * 1e-4f
				qRaw[k * 4 + 1] = (i - k) * 1e-4f
				qRaw[k * 4 + 2] = k * 0.01f
				qRaw[k * 4 + 3] = 1.0f
				aRaw[k * 3 + 0] = (i % 100) * 0.1f + k
				aRaw[k * 3 + 1] = -k * 0.2f
				aRaw[k * 3 + 2] = (i % 50) * 0.05f
			}
			hPosL[0] = i * 0.003f
			hPosL[1] = 1.0f
			hPosL[2] = -0.3f
			hRotL[0] = (i % 5) * 0.02f
			hRotL[3] = 1.0f
			hPosR[0] = -i * 0.003f
			hPosR[1] = 1.1f
			hPosR[2] = 0.3f
			hRotR[1] = (i % 9) * 0.02f
			hRotR[3] = 1.0f
			buf.appendBitmask(
				t = i * 0.005,
				cMask = (i and 0x1FF) or 1,
				fMask = ((i * 3) and 0x1FF),
				hPos3 = hPos,
				hRot4 = hRot,
				qRawFlat = qRaw,
				aRawFlat = aRaw,
				hasL = (i % 4) == 0,
				hPosL3 = hPosL,
				hasRotL = (i % 6) == 0,
				hRotL4 = hRotL,
				needRstL = (i % 8) == 0,
				hasR = (i % 4) == 2,
				hPosR3 = hPosR,
				hasRotR = (i % 6) == 2,
				hRotR4 = hRotR,
				needRstR = (i % 10) == 0,
			)
		}
		assertEquals(24_000, buf.count)
		val capBefore = buf.capacity
		val newCount = buf.compactHalfInPlace()
		assertEquals(12_000, newCount)
		assertEquals(12_000, buf.count)
		assertEquals(capBefore, buf.capacity)

		val tSec = buf.tSec!!
		val hp = buf.hmdPos!!
		val hr = buf.hmdRot!!
		val cm = buf.connMask!!
		val fm = buf.freshMask!!
		val qr = buf.qRaw!!
		val ar = buf.aRaw!!
		val hasL = buf.hasHandL!!
		val pL = buf.handPosL!!
		val hasRL = buf.hasHandRotL!!
		val rL = buf.handRotL!!
		val nrL = buf.handNeedResetL!!
		val hasR = buf.hasHandR!!
		val pR = buf.handPosR!!
		val hasRR = buf.hasHandRotR!!
		val rR = buf.handRotR!!
		val nrR = buf.handNeedResetR!!
		for (d in 0 until 12_000) {
			val orig = d * 2
			assertEquals(orig * 0.005, tSec[d], 1e-12)
			assertEquals(orig * 0.001f, hp[d * 3 + 0], 1e-6f)
			assertEquals((orig % 13) * 0.01f, hr[d * 4 + 2], 1e-6f)
			assertEquals((orig and 0x1FF) or 1, cm[d])
			assertEquals((orig * 3) and 0x1FF, fm[d])
			assertEquals((orig + 8) * 1e-4f, qr[(d * 9 + 8) * 4 + 0], 1e-6f)
			assertEquals((orig % 100) * 0.1f + 5f, ar[(d * 9 + 5) * 3 + 0], 1e-5f)
			assertEquals((orig % 4) == 0, hasL[d])
			assertEquals(orig * 0.003f, pL[d * 3 + 0], 1e-5f)
			assertEquals((orig % 6) == 0, hasRL[d])
			assertEquals((orig % 5) * 0.02f, rL[d * 4 + 0], 1e-6f)
			assertEquals((orig % 8) == 0, nrL[d])
			assertEquals((orig % 4) == 2, hasR[d])
			assertEquals(-orig * 0.003f, pR[d * 3 + 0], 1e-5f)
			assertEquals((orig % 6) == 2, hasRR[d])
			assertEquals((orig % 9) * 0.02f, rR[d * 4 + 1], 1e-6f)
			assertEquals((orig % 10) == 0, nrR[d])
		}

		// Also verify per-slot boolean arrays (useBitmasks = false) on odd frame count 101 -> 51
		val helper = IkSkeletonCaptureHelper(4)
		val perSlotBuf = IkCaptureBuffer(kSlots = 4, useBitmasks = false, trackFreshMask = true, includeHandRotAndReset = false, initialCap = 128, maxFrames = 128)
		for (i in 0 until 101) {
			for (k in 0 until 4) {
				helper.scratchConn[k] = ((i + k) % 2) == 0
				helper.scratchFresh[k] = ((i + k) % 3) == 0
			}
			perSlotBuf.appendFromHelper(i * 0.01, helper, 0, 0, 0, 0)
		}
		assertEquals(51, perSlotBuf.compactHalfInPlace())
		val cPer = perSlotBuf.connPerSlot!!
		val fPer = perSlotBuf.freshPerSlot!!
		for (d in 0 until 51) {
			val orig = d * 2
			assertEquals(orig * 0.01, perSlotBuf.tSec!![d], 1e-12)
			for (k in 0 until 4) {
				assertEquals(((orig + k) % 2) == 0, cPer[d * 4 + k])
				assertEquals(((orig + k) % 3) == 0, fPer[d * 4 + k])
			}
		}

		// Verify IkSkeletonCaptureHelper interval doubling (200 -> 100 -> 50 -> 25 Hz cap) and resetTiming()
		assertEquals(5_000_000L, helper.minSampleIntervalNs)
		val noTrackers = emptyArray<Tracker?>()
		assertTrue(helper.isTickReady200Hz(1_000_000_000L, noTrackers, 0, null))
		helper.recordTickTimestamps(noTrackers, 0, null, null, null, 1_000_000_000L)
		assertFalse(helper.isTickReady200Hz(1_004_000_000L, noTrackers, 0, null))
		assertTrue(helper.isTickReady200Hz(1_005_000_000L, noTrackers, 0, null))

		assertEquals(10_000_000L, helper.doubleSampleInterval())
		assertEquals(10_000_000L, helper.minSampleIntervalNs)
		assertFalse(helper.isTickReady200Hz(1_008_000_000L, noTrackers, 0, null))
		assertTrue(helper.isTickReady200Hz(1_010_000_000L, noTrackers, 0, null))

		assertEquals(20_000_000L, helper.doubleSampleInterval())
		assertEquals(40_000_000L, helper.doubleSampleInterval())
		assertEquals(40_000_000L, helper.doubleSampleInterval())
		helper.resetTiming()
		assertEquals(5_000_000L, helper.minSampleIntervalNs)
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
}

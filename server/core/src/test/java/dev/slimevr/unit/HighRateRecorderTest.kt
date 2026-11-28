package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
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
}

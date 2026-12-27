package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus
import dev.slimevr.tracking.trackers.udp.TrackerDataType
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
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Tier 1 regression suite for the canonical HalfHorizontal (-Z) controller-frame contract:
 *  1. IkCaptureBuffer.Hand.read() emits identical HalfHorizontal (-Z) hand quaternions for both
 *     opticalOpenVrActive=true (RAW OpenVR snapshot) and opticalOpenVrActive=false
 *     (Tracker.getPhysicsRotation / writePhysicsRotationXyzw), while leaving HMD hRot unflipped.
 *  2. CalibV34Bridge.buildArmGripRayAndDist() preserves -Z without double-flip when
 *     handRotRawOpenVrMask=0, converts RAW +Z to -Z when mask!=0, and
 *     extractLowerArmFromGripM() is exact across both frames.
 *  3. Defensive legacy +Z -> -Z auto-correction rescues persisted 223204/225949 raw OpenVR
 *     savedArmGripRayAndDist vectors in BackgroundArmV2, BackgroundReferenceEstimator, and
 *     IkHeadingManager config load without mutating valid -Z vectors or on-disk YAML.
 *
 * Budget: 1 core, < 32 MiB RAM, < 1 s wall time, pure ASCII.
 */
class ControllerFrameHalfHorizontalTest {

	private fun makeSteamVrOpticalTracker(
		id: Int,
		name: String,
		pos: TrackerPosition,
		isHmd: Boolean,
		allowReset: Boolean = true,
	): Tracker = Tracker(
		null,
		id,
		name,
		name,
		pos,
		null,
		hasPosition = true,
		hasRotation = true,
		userEditable = true,
		isComputed = true,
		allowReset = allowReset,
		allowVelocity = isHmd,
		isHmd = isHmd,
		magStatus = MagnetometerStatus.NOT_SUPPORTED,
		trackerDataType = TrackerDataType.ROTATION,
	).apply {
		status = TrackerStatus.OK
	}

	private fun quatAngleDiffRad(
		ax: Float,
		ay: Float,
		az: Float,
		aw: Float,
		bx: Float,
		by: Float,
		bz: Float,
		bw: Float,
	): Double {
		val na = sqrt((ax * ax + ay * ay + az * az + aw * aw).toDouble())
		val nb = sqrt((bx * bx + by * by + bz * bz + bw * bw).toDouble())
		val dot = abs((ax * bx + ay * by + az * bz + aw * bw).toDouble() / (na * nb)).coerceIn(0.0, 1.0)
		return 2.0 * kotlin.math.acos(dot)
	}

	@Test
	fun testIkCaptureBufferHandReadMatchesPhysicsRotationAndLeavesHmdUnflipped() {
		val head = makeSteamVrOpticalTracker(0, "HEAD", TrackerPosition.HEAD, isHmd = true)
		val leftHand = makeSteamVrOpticalTracker(1, "LEFT_HAND", TrackerPosition.LEFT_HAND, isHmd = false)
		val rightHand = makeSteamVrOpticalTracker(2, "RIGHT_HAND", TrackerPosition.RIGHT_HAND, isHmd = false)
		val noResetHand = makeSteamVrOpticalTracker(3, "NO_RESET_HAND", TrackerPosition.LEFT_HAND, isHmd = false, allowReset = false)

		val hpm = HumanPoseManager(listOf(head, leftHand, rightHand), emptyMap<SkeletonConfigOffsets, Float>())
		val skel = hpm.skeleton
		val emptySources = arrayOfNulls<Tracker>(UnifiedCalibrationSolver.MAX_BODY_SLOTS)

		// Diverse non-trivial unit quaternions (xyzw)
		val testQuats = arrayOf(
			floatArrayOf(0.0f, 0.0f, 0.0f, 1.0f),
			floatArrayOf(0.24f, -0.36f, 0.48f, 0.76315135f),
			floatArrayOf(-0.51f, 0.19f, -0.63f, 0.55398554f),
			floatArrayOf(0.61f, 0.52f, -0.17f, -0.5732364f),
		)

		val physOut = FloatArray(4)

		for (idx in testQuats.indices) {
			val q = testQuats[idx]
			val n = sqrt((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).toDouble()).toFloat()
			val qx = q[0] / n
			val qy = q[1] / n
			val qz = q[2] / n
			val qw = q[3] / n
			val rawQ = Quaternion(qw, qx, qy, qz)

			head.position = Vector3(0.0f, 1.60f, 0.0f)
			head.setRotation(rawQ)
			leftHand.position = Vector3(-0.30f, 1.10f, -0.25f)
			leftHand.setRotation(rawQ)
			rightHand.position = Vector3(0.30f, 1.10f, -0.25f)
			rightHand.setRotation(rawQ)
			noResetHand.position = Vector3(-0.25f, 1.15f, -0.20f)
			noResetHand.setRotation(rawQ)

			// First read with opticalOpenVrActive = false (uses getPhysicsRotation -> HalfHorizontal)
			head.setOpticalOpenVrActive(false)
			leftHand.setOpticalOpenVrActive(false)
			rightHand.setOpticalOpenVrActive(false)
			noResetHand.setOpticalOpenVrActive(false)
			head.dataTick()
			leftHand.dataTick()
			rightHand.dataTick()
			noResetHand.dataTick()
			val nowA = System.nanoTime() + 1_000_000L

			val bufOff = IkCaptureBuffer()
			assertTrue(bufOff.read(skel, emptySources, nowA, nowA - 10_000_000L))
			assertEquals(1, bufOff.count)

			// Second read with opticalOpenVrActive = true (uses copyRealOpticalSnapshot RAW OpenVR)
			val tickB = System.nanoTime() + 20_000_000L
			head.updateRealOpticalSnapshot(0.0f, 1.60f, 0.0f, qx, qy, qz, qw, 0f, 0f, 0f, 0f, 0f, 0f, tickB)
			leftHand.updateRealOpticalSnapshot(-0.30f, 1.10f, -0.25f, qx, qy, qz, qw, 0f, 0f, 0f, 0f, 0f, 0f, tickB)
			rightHand.updateRealOpticalSnapshot(0.30f, 1.10f, -0.25f, qx, qy, qz, qw, 0f, 0f, 0f, 0f, 0f, 0f, tickB)
			noResetHand.updateRealOpticalSnapshot(-0.25f, 1.15f, -0.20f, qx, qy, qz, qw, 0f, 0f, 0f, 0f, 0f, 0f, tickB)
			head.setOpticalOpenVrActive(true)
			leftHand.setOpticalOpenVrActive(true)
			rightHand.setOpticalOpenVrActive(true)
			noResetHand.setOpticalOpenVrActive(true)

			val bufOn = IkCaptureBuffer()
			assertTrue(bufOn.read(skel, emptySources, tickB + 1_000_000L, nowA - 10_000_000L))
			assertEquals(1, bufOn.count)

			// 1. Left & right hand rotations match writePhysicsRotationXyzw() AND opticalOpenVrActive=false to < 1e-6
			assertTrue(leftHand.writePhysicsRotationXyzw(physOut, 0))
			val lOff = bufOff.left.rotation
			val lOn = bufOn.left.rotation
			val rOff = bufOff.right.rotation
			val rOn = bufOn.right.rotation
			assertTrue(
				quatAngleDiffRad(lOn[0], lOn[1], lOn[2], lOn[3], lOff[0], lOff[1], lOff[2], lOff[3]) < 1e-6,
				"Left hand OpenVR snapshot must match getPhysicsRotation() in HalfHorizontal (-Z)",
			)
			assertTrue(
				quatAngleDiffRad(lOn[0], lOn[1], lOn[2], lOn[3], physOut[0], physOut[1], physOut[2], physOut[3]) < 1e-6,
				"Left hand OpenVR snapshot must match writePhysicsRotationXyzw() in HalfHorizontal (-Z)",
			)
			assertTrue(rightHand.writePhysicsRotationXyzw(physOut, 0))
			assertTrue(
				quatAngleDiffRad(rOn[0], rOn[1], rOn[2], rOn[3], rOff[0], rOff[1], rOff[2], rOff[3]) < 1e-6,
				"Right hand OpenVR snapshot must match getPhysicsRotation() in HalfHorizontal (-Z)",
			)
			assertTrue(
				quatAngleDiffRad(rOn[0], rOn[1], rOn[2], rOn[3], physOut[0], physOut[1], physOut[2], physOut[3]) < 1e-6,
				"Right hand OpenVR snapshot must match writePhysicsRotationXyzw() in HalfHorizontal (-Z)",
			)

			// 2. HMD hRot is NOT flipped in either branch (matches raw OpenVR quaternion)
			val hOff = bufOff.hRot
			val hOn = bufOn.hRot
			assertTrue(
				quatAngleDiffRad(hOn[0], hOn[1], hOn[2], hOn[3], qx, qy, qz, qw) < 1e-6,
				"HMD hRot must stay unflipped when opticalOpenVrActive=true",
			)
			assertTrue(
				quatAngleDiffRad(hOff[0], hOff[1], hOff[2], hOff[3], qx, qy, qz, qw) < 1e-6,
				"HMD hRot must stay unflipped when opticalOpenVrActive=false",
			)

			// 3. Tracker with allowReset=false is NOT flipped
			val handNoReset = IkCaptureBuffer.Hand()
			handNoReset.read(0, noResetHand, fromController = true, now = tickB + 1_000_000L)
			val nr = handNoReset.rotation
			assertTrue(
				quatAngleDiffRad(nr[0], nr[1], nr[2], nr[3], qx, qy, qz, qw) < 1e-6,
				"allowReset=false hand must not be flipped",
			)

			// 4. Live IkCaptureBuffer.input() leaves handRotRawOpenVrMask == 0
			assertEquals(0, bufOn.input(null).handRotRawOpenVrMask)
		}

		// 5. Non-default mountingOrientation + active reset fix on hand trackers must still match
		// Tracker.writePhysicsRotationXyzw() and opticalOpenVrActive=false to < 1e-6 rad.
		val customHand = makeSteamVrOpticalTracker(4, "CUSTOM_HAND", TrackerPosition.LEFT_HAND, isHmd = false)
		val nonDefaultMount = EulerAngles(EulerOrder.YZX, 0.2f, (Math.PI / 2.0).toFloat(), -0.15f).toQuaternion()
		customHand.resetsHandler.mountingOrientation = nonDefaultMount
		val refReset = EulerAngles(EulerOrder.YZX, 0f, 0.75f, 0f).toQuaternion()
		customHand.setRotation(Quaternion(0.76315135f, 0.24f, -0.36f, 0.48f).unit())
		customHand.resetsHandler.resetFull(refReset)
		val probeQ = Quaternion(0.55398554f, -0.51f, 0.19f, -0.63f).unit()
		customHand.position = Vector3(-0.22f, 1.18f, -0.31f)
		customHand.setRotation(probeQ)
		customHand.setOpticalOpenVrActive(false)
		customHand.dataTick()
		val t0 = System.nanoTime() + 1_000_000L
		val hOffCustom = IkCaptureBuffer.Hand()
		hOffCustom.read(0, customHand, fromController = true, now = t0)

		val t1 = t0 + 10_000_000L
		customHand.updateRealOpticalSnapshot(-0.22f, 1.18f, -0.31f, probeQ.x, probeQ.y, probeQ.z, probeQ.w, 0f, 0f, 0f, 0f, 0f, 0f, t1)
		customHand.setOpticalOpenVrActive(true)
		val hOnCustom = IkCaptureBuffer.Hand()
		hOnCustom.read(0, customHand, fromController = true, now = t1 + 1_000_000L)

		assertTrue(customHand.writePhysicsRotationXyzw(physOut, 0))
		val cOff = hOffCustom.rotation
		val cOn = hOnCustom.rotation
		assertTrue(
			quatAngleDiffRad(cOn[0], cOn[1], cOn[2], cOn[3], cOff[0], cOff[1], cOff[2], cOff[3]) < 1e-6,
			"Non-default mounting + reset fix OpenVR snapshot must match getPhysicsRotation()",
		)
		assertTrue(
			quatAngleDiffRad(cOn[0], cOn[1], cOn[2], cOn[3], physOut[0], physOut[1], physOut[2], physOut[3]) < 1e-6,
			"Non-default mounting + reset fix OpenVR snapshot must match writePhysicsRotationXyzw()",
		)
	}

	private fun writeSyntheticSlimebin(
		path: Path,
		isV2: Boolean,
		frameFlags: IntArray,
	): File {
		val recBytes = if (isV2) 884 else 776
		val hdr = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN)
		hdr.put((if (isV2) "SLIMEHR2" else "SLIMEHR1").toByteArray(Charsets.US_ASCII))
		hdr.putInt(if (isV2) 2 else 1)
		hdr.putInt(recBytes)
		hdr.putInt(3)
		hdr.putInt(9)
		hdr.putInt(7)
		hdr.putInt(0)

		val total = ByteArray(32 + frameFlags.size * recBytes)
		System.arraycopy(hdr.array(), 0, total, 0, 32)
		val bb = ByteBuffer.wrap(total).order(ByteOrder.LITTLE_ENDIAN)
		val natStride = if (isV2) 56 else 32
		val imuBase = 24 + 3 * natStride
		val imuStride = if (isV2) 52 else 48
		val nano0 = 1_000_000_000L
		for (i in frameFlags.indices) {
			val base = 32 + i * recBytes
			bb.putLong(base, nano0 + i.toLong() * 5_000_000L)
			bb.putInt(base + 16, frameFlags[i])
			for (o in 0 until 3) {
				val off = base + 24 + o * natStride
				bb.putFloat(off + 24, 1.0f) // qw = 1
				bb.putFloat(off + natStride - 4, 2.0f) // ageMs = 2
			}
			for (im in 0 until 9) {
				val off = base + imuBase + im * imuStride
				bb.putFloat(off + 12, 1.0f) // qw = 1
				bb.putFloat(off + 44, 2.0f) // ageMs = 2
				if (isV2) bb.putFloat(off + 48, 2.0f)
			}
		}
		Files.write(path, total)
		return path.toFile()
	}

	@Test
	fun testCalibV34SlimebinSourceHandRotRawOpenVrMaskMajorityAndPause(@TempDir tempDir: Path) {
		val connBothHands = (1 shl 12) or (1 shl 13) or (1 shl 14)
		val pauseBit = 1 shl 25
		val ovrL = 1 shl 27
		val ovrR = 1 shl 28

		// 1. SLIMEHR1 -> always 0 (even if bits 27/28 were ever set)
		val fV1 = writeSyntheticSlimebin(
			tempDir.resolve("v1.slimebin"),
			isV2 = false,
			frameFlags = IntArray(4) { connBothHands or ovrL or ovrR },
		)
		val sV1 = CalibV34SlimebinSource(fV1)
		sV1.maxConnectedSampleTimeS()
		assertEquals(0, sV1.handRotRawOpenVrMask, "SLIMEHR1 must always yield handRotRawOpenVrMask=0")
		sV1.loadSensor(1)
		sV1.loadSensor(2)
		assertEquals(0, sV1.handRotRawOpenVrMask)

		// 2. Pure SLIMEHR2 (both hands RAW OpenVR) -> 3
		val fV2Both = writeSyntheticSlimebin(
			tempDir.resolve("v2_both.slimebin"),
			isV2 = true,
			frameFlags = IntArray(4) { connBothHands or ovrL or ovrR },
		)
		val sV2Both = CalibV34SlimebinSource(fV2Both)
		sV2Both.maxConnectedSampleTimeS()
		assertEquals(3, sV2Both.handRotRawOpenVrMask)
		// Standalone loadSensor without maxConnectedSampleTimeS() must agree
		val sV2BothLoadOnly = CalibV34SlimebinSource(fV2Both)
		sV2BothLoadOnly.loadSensor(1)
		sV2BothLoadOnly.loadSensor(2)
		assertEquals(3, sV2BothLoadOnly.handRotRawOpenVrMask)

		// 3. Single-hand SLIMEHR2 (L-only = 1, R-only = 2)
		val fV2L = writeSyntheticSlimebin(
			tempDir.resolve("v2_l.slimebin"),
			isV2 = true,
			frameFlags = IntArray(4) { connBothHands or ovrL },
		)
		val sV2L = CalibV34SlimebinSource(fV2L)
		sV2L.maxConnectedSampleTimeS()
		assertEquals(1, sV2L.handRotRawOpenVrMask)
		sV2L.loadSensor(1)
		sV2L.loadSensor(2)
		assertEquals(1, sV2L.handRotRawOpenVrMask)

		val fV2R = writeSyntheticSlimebin(
			tempDir.resolve("v2_r.slimebin"),
			isV2 = true,
			frameFlags = IntArray(4) { connBothHands or ovrR },
		)
		val sV2R = CalibV34SlimebinSource(fV2R)
		sV2R.maxConnectedSampleTimeS()
		assertEquals(2, sV2R.handRotRawOpenVrMask)
		sV2R.loadSensor(1)
		sV2R.loadSensor(2)
		assertEquals(2, sV2R.handRotRawOpenVrMask)

		// 4. Paused optFromOpenVr frames must be ignored in both maxConnectedSampleTimeS() and loadSensor()
		val fPaused = writeSyntheticSlimebin(
			tempDir.resolve("v2_paused.slimebin"),
			isV2 = true,
			frameFlags = intArrayOf(
				connBothHands or pauseBit or ovrL or ovrR,
				connBothHands or pauseBit or ovrL or ovrR,
				connBothHands or pauseBit or ovrL or ovrR,
				connBothHands or pauseBit or ovrL or ovrR,
				connBothHands,
				connBothHands,
			),
		)
		val sPaused = CalibV34SlimebinSource(fPaused)
		sPaused.maxConnectedSampleTimeS()
		assertEquals(0, sPaused.handRotRawOpenVrMask, "Paused OpenVR frames must not flip mask in maxConnectedSampleTimeS()")
		sPaused.loadSensor(1)
		sPaused.loadSensor(2)
		assertEquals(0, sPaused.handRotRawOpenVrMask, "Paused OpenVR frames must not flip mask in loadSensor()")
		val sPausedLoadOnly = CalibV34SlimebinSource(fPaused)
		sPausedLoadOnly.loadSensor(1)
		sPausedLoadOnly.loadSensor(2)
		assertEquals(0, sPausedLoadOnly.handRotRawOpenVrMask)

		// 5. Mixed-frame majority: L has 2/5 (minority -> 0), R has 3/5 (majority -> 2); tie 2/4 -> 0
		val fMixed = writeSyntheticSlimebin(
			tempDir.resolve("v2_mixed.slimebin"),
			isV2 = true,
			frameFlags = intArrayOf(
				connBothHands or ovrL or ovrR,
				connBothHands or ovrL or ovrR,
				connBothHands or ovrR,
				connBothHands,
				connBothHands,
			),
		)
		val sMixed = CalibV34SlimebinSource(fMixed)
		sMixed.maxConnectedSampleTimeS()
		assertEquals(2, sMixed.handRotRawOpenVrMask, "L=2/5 (minority) must be 0, R=3/5 (majority) must be 1 -> mask=2")
		sMixed.loadSensor(1)
		sMixed.loadSensor(2)
		assertEquals(2, sMixed.handRotRawOpenVrMask)

		val fTie = writeSyntheticSlimebin(
			tempDir.resolve("v2_tie.slimebin"),
			isV2 = true,
			frameFlags = intArrayOf(
				connBothHands or ovrL or ovrR,
				connBothHands or ovrL or ovrR,
				connBothHands,
				connBothHands,
			),
		)
		val sTie = CalibV34SlimebinSource(fTie)
		sTie.maxConnectedSampleTimeS()
		assertEquals(0, sTie.handRotRawOpenVrMask, "Exact 50/50 tie (2/4) must not pass strict majority")
		sTie.loadSensor(1)
		sTie.loadSensor(2)
		assertEquals(0, sTie.handRotRawOpenVrMask)
	}

	private fun makeArmSingleResult(side: Int, dCtrlElbow: DoubleArray): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
		side = side,
		imuSlot = if (side == 0) CalibV34Contracts.IMU_L_UA else CalibV34Contracts.IMU_R_UA,
		solved = true,
		mode = "fts",
		reason = "ok",
		phiRad = 0.0,
		dyRad = 0.0,
		dxRad = 0.0,
		dzRad = 0.0,
		uB = DoubleArray(3),
		uRt = DoubleArray(3),
		lUaM = 0.31,
		kSta = 0.96,
		dCtrlElbow = dCtrlElbow,
		driftMode = "none",
		knotT = DoubleArray(0),
		driftCoeffs = DoubleArray(0),
		driftActive = false,
		driftMaxSpanDeg = 0.0,
		chaFisherRatio = 5.0,
		chaDc = 0.9,
		el3dRmsM = 0.02,
		condNumber = 3.0,
		svMin = 1.0,
		ridgeGated = false,
		localSigmaDeg = 2.0,
		localGamma = 0.98,
		usedVarproGrip = true,
		bentElbowOk = true,
		nCleanGeom = 200,
		armRmsM = 0.02,
	)

	@Test
	fun testCalibV34BridgeBuildArmGripRayAndDistAndExtractLowerArmInvariance() {
		// 223204 raw OpenVR (+Z) vectors and their exact HalfHorizontal (-Z) counterparts
		val dL = 0.4408
		val dR = 0.4212
		val rawL = doubleArrayOf(-0.1287 * dL, 0.5272 * dL, 0.8399 * dL)
		val rawR = doubleArrayOf(0.1418 * dR, 0.6103 * dR, 0.7794 * dR)
		val hhL = doubleArrayOf(-rawL[0], rawL[1], -rawL[2])
		val hhR = doubleArrayOf(-rawR[0], rawR[1], -rawR[2])

		val mountConf = BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { true }

		// Case A: Live IkCaptureBuffer (already HalfHorizontal -Z, mask = 0) -> zero double-flip
		val r9Live = CalibV34ArmsResult(makeArmSingleResult(0, hhL), makeArmSingleResult(1, hhR))
		val outLive = CalibV34Bridge.buildArmGripRayAndDist(r9Live, mountConf, armCalMask = 3, handRotRawOpenVrMask = 0)
		assertNotNull(outLive)
		assertTrue(outLive!![2] < -0.5, "Live HalfHorizontal L grip must stay -Z without double-flip")
		assertTrue(outLive[6] < -0.5, "Live HalfHorizontal R grip must stay -Z without double-flip")

		// Case B: Offline SLIMEHR2 (RAW OpenVR +Z, mask = 3) -> converted to exact HalfHorizontal -Z
		val r9Raw = CalibV34ArmsResult(makeArmSingleResult(0, rawL), makeArmSingleResult(1, rawR))
		val outRaw = CalibV34Bridge.buildArmGripRayAndDist(r9Raw, mountConf, armCalMask = 3, handRotRawOpenVrMask = 3)
		assertNotNull(outRaw)
		for (i in 0 until 8) {
			assertEquals(outLive[i], outRaw!![i], 1e-12, "Index $i must match between live -Z (mask=0) and SLIMEHR2 +Z (mask=3)")
		}

		// Case C: Single-side mask converts ONLY the flagged side
		val r9Mixed = CalibV34ArmsResult(makeArmSingleResult(0, rawL), makeArmSingleResult(1, hhR))
		val outMixed = CalibV34Bridge.buildArmGripRayAndDist(r9Mixed, mountConf, armCalMask = 3, handRotRawOpenVrMask = 1)
		assertNotNull(outMixed)
		for (i in 0 until 8) {
			assertEquals(outLive[i], outMixed!![i], 1e-12, "Single-side mask=1 must flip only L")
		}

		// Case D: extractLowerArmFromGripM is invariant across RAW +Z and HalfHorizontal -Z
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = false,
			initialBoneLengthsM = DoubleArray(CalibV34Contracts.NUM_BONES) { 0.25 },
			handOffsetY = 0.035,
			handOffsetZ = 0.13,
		)
		val lLaRaw = CalibV34Bridge.extractLowerArmFromGripM(r9Raw.left, cfg)
		val lLaHh = CalibV34Bridge.extractLowerArmFromGripM(r9Live.left, cfg)
		val rLaRaw = CalibV34Bridge.extractLowerArmFromGripM(r9Raw.right, cfg)
		val rLaHh = CalibV34Bridge.extractLowerArmFromGripM(r9Live.right, cfg)
		assertTrue(lLaHh.isFinite() && lLaHh in 0.20..0.38)
		assertEquals(lLaHh, lLaRaw, 1e-12, "extractLowerArmFromGripM(L) must be identical in +Z and -Z frames")
		assertEquals(rLaHh, rLaRaw, 1e-12, "extractLowerArmFromGripM(R) must be identical in +Z and -Z frames")
	}

	@Test
	fun testDefensiveLegacyPlusZGuardInBackgroundArmV2AndIkHeadingManager(@TempDir tempDir: Path) {
		// 1. Exact 223204 raw OpenVR (+Z) saved grip vectors
		val legacy223204 = doubleArrayOf(
			-0.1287,
			0.5272,
			0.8399,
			0.4408,
			0.1418,
			0.6103,
			0.7794,
			0.4212,
		)
		val arr = legacy223204.copyOf()
		assertTrue(BackgroundArmV2.normalizeLegacyArmGripArrayInPlace(arr))
		assertTrue(arr[0] > 0.10 && arr[2] < -0.80, "L 223204 ray must be rescued to HalfHorizontal -Z")
		assertTrue(arr[4] < -0.10 && arr[6] < -0.75, "R 223204 ray must be rescued to HalfHorizontal -Z")
		assertEquals(0.4408, arr[3], 1e-12)
		assertEquals(0.4212, arr[7], 1e-12)

		// Valid -Z vectors must remain completely untouched
		val validCopy = arr.copyOf()
		assertFalse(BackgroundArmV2.normalizeLegacyArmGripArrayInPlace(validCopy))
		for (i in 0 until 8) {
			assertEquals(arr[i], validCopy[i], 1e-15)
		}

		// 2. BackgroundReferenceEstimator.setCalibratedArmContext rescues legacy +Z in-place
		val bgRef = BackgroundReferenceEstimator()
		bgRef.setCalibratedArmContext(3, legacy223204)
		val stored = DoubleArray(8)
		assertEquals(3, bgRef.copyCalibratedGripForTest(stored))
		assertEquals(arr[0], stored[0], 1e-6)
		assertEquals(arr[1], stored[1], 1e-6)
		assertEquals(arr[2], stored[2], 1e-6)
		assertEquals(arr[4], stored[4], 1e-6)
		assertEquals(arr[5], stored[5], 1e-6)
		assertEquals(arr[6], stored[6], 1e-6)

		// 3. Direct BackgroundArmV2.resolveGripLever also guards legacy +Z if injected directly into BgWindow
		val w = BgWindow(AtomicLong())
		w.armGripValidMask = 3
		legacy223204.copyInto(w.armGripRayAndDist)
		val armV2 = BackgroundArmV2(w)
		val rayL = DoubleArray(3)
		val rayR = DoubleArray(3)
		val dL = armV2.resolveGripLeverForTest(0, rayL)
		val dR = armV2.resolveGripLeverForTest(1, rayR)
		assertEquals(0.4408, dL, 1e-12)
		assertEquals(0.4212, dR, 1e-12)
		assertEquals(arr[0], rayL[0], 1e-6)
		assertEquals(arr[1], rayL[1], 1e-6)
		assertEquals(arr[2], rayL[2], 1e-6)
		assertEquals(arr[4], rayR[0], 1e-6)
		assertEquals(arr[5], rayR[1], 1e-6)
		assertEquals(arr[6], rayR[2], 1e-6)

		// 4. IkHeadingManager startup config load rescues 225949-like persisted YAML without mutating disk file
		val cfgPath = tempDir.resolve("ik_heading_config.yml")
		val yaml = """
			version: 1
			sharkMountingCalibrated: true
			savedArmCalibratedMask: 3
			savedArmGripRayAndDist:
			- -0.2193
			- 0.7005
			- 0.6791
			- 0.3831
			- 0.1681
			- 0.7104
			- 0.6834
			- 0.3900
		""".trimIndent() + "\n"
		Files.writeString(cfgPath, yaml)
		val bytesBefore = Files.readAllBytes(cfgPath)

		val head = makeSteamVrOpticalTracker(0, "HEAD", TrackerPosition.HEAD, isHmd = true)
		val hpm = HumanPoseManager(listOf(head), emptyMap<SkeletonConfigOffsets, Float>())
		val mgr = IkHeadingManager(hpm.skeleton, cfgPath, startBackgroundWorker = false)
		try {
			val mgrStored = DoubleArray(8)
			val mask = mgr.backgroundReferenceEstimator.copyCalibratedGripForTest(mgrStored)
			assertEquals(3, mask)
			assertTrue(mgrStored[0] > 0.15 && mgrStored[2] < -0.60, "Loaded 225949 L grip must be auto-corrected to -Z")
			assertTrue(mgrStored[4] < -0.10 && mgrStored[6] < -0.60, "Loaded 225949 R grip must be auto-corrected to -Z")
			assertEquals(0.3831, mgrStored[3], 1e-6)
			assertEquals(0.3900, mgrStored[7], 1e-6)
			// Verify YAML on disk was not modified during load
			assertTrue(bytesBefore.contentEquals(Files.readAllBytes(cfgPath)), "Config YAML must not be mutated during load")
		} finally {
			mgr.shutdown()
		}
	}
}

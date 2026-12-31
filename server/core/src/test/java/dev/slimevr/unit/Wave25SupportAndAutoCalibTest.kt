package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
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
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class Wave25SupportAndAutoCalibTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		)

		private val POSITIONS_9T = arrayOf(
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
	}

	private class TestRig(
		val hpm: HumanPoseManager,
		val skeleton: HumanSkeleton,
		val head: Tracker,
		val imus: Array<Tracker>,
		val mgr: IkHeadingManager,
	) {
		fun shutdown() {
			mgr.shutdown()
			if (skeleton.ikHeadingManager !== mgr) {
				skeleton.ikHeadingManager.shutdown()
			}
		}
	}

	private fun makeHead(
		device: Device? = null,
		id: Int = 0,
		name: String = "HEAD",
		displayName: String = name,
	): Tracker = Tracker(
		device = device,
		id = id,
		name = name,
		displayName = displayName,
		trackerPosition = TrackerPosition.HEAD,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = true,
		allowMounting = false,
		allowVelocity = true,
		isHmd = true,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		position = Vector3(0f, 1.65f, 0f)
		setRotation(Quaternion.IDENTITY)
	}

	private fun makeBodyImu(
		id: Int,
		pos: TrackerPosition,
		device: Device? = null,
		name: String = "imu-${pos.name}",
		displayName: String = name,
		imuType: IMUType? = IMUType.ICM45686,
		trackerNum: Int? = 0,
		magStatus: MagnetometerStatus = MagnetometerStatus.NOT_SUPPORTED,
	): Tracker = Tracker(
		device = device,
		id = id,
		name = name,
		displayName = displayName,
		trackerPosition = pos,
		trackerNum = trackerNum,
		hasPosition = false,
		hasRotation = true,
		hasAcceleration = true,
		imuType = imuType,
		allowFiltering = false,
		allowReset = true,
		allowMounting = true,
		trackRotDirection = false,
		magStatus = magStatus,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		resetsHandler.mountingOrientation = Quaternion.IDENTITY
		setRotation(Quaternion.IDENTITY)
		setAcceleration(Vector3.NULL)
	}

	private fun buildNineImuRig(cfgPath: Path): TestRig {
		val head = makeHead()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(head) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		return TestRig(hpm, skel, head, imus, mgr)
	}

	private fun eulerDegYzx(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
		EulerOrder.YZX,
		(pitchDeg * DEG_TO_RAD).toFloat(),
		(yawDeg * DEG_TO_RAD).toFloat(),
		(rollDeg * DEG_TO_RAD).toFloat(),
	).toQuaternion().unit()

	private fun rotateVec(q: Quaternion, x: Double, y: Double, z: Double): DoubleArray {
		val v = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))
		return doubleArrayOf(v.x.toDouble(), v.y.toDouble(), v.z.toDouble())
	}

	private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
		val out = DoubleArray(9)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				out[r * 3 + c] = a[r * 3 + 0] *
					b[0 * 3 + c] +
					a[r * 3 + 1] *
					b[1 * 3 + c] +
					a[r * 3 + 2] *
					b[2 * 3 + c]
			}
		}
		return out
	}

	private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
		a[0], a[3], a[6],
		a[1], a[4], a[7],
		a[2], a[5], a[8],
	)

	private fun rotXMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			1.0, 0.0, 0.0,
			0.0, c, -s,
			0.0, s, c,
		)
	}

	private fun rotYMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			c, 0.0, s,
			0.0, 1.0, 0.0,
			-s, 0.0, c,
		)
	}

	private fun rotZMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			c, -s, 0.0,
			s, c, 0.0,
			0.0, 0.0, 1.0,
		)
	}

	private fun buildValidSavedStrapOffsets(): MutableMap<String, List<Double>> {
		val priors = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			upperLegLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val out = LinkedHashMap<String, List<Double>>(OnlineTrackerPositionEstimator.NUM_EDGES)
		for (e in 0 until OnlineTrackerPositionEstimator.NUM_EDGES) {
			val row = priors[e].copyOf()
			if (e == 2) row[0] += 0.004
			out[OnlineTrackerPositionEstimator.EDGES[e].name] = row.toList()
		}
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(out), "Fixture strap offsets must be valid")
		return out
	}

	private fun mul3Vec(m: DoubleArray, x: Double, y: Double, z: Double): DoubleArray = doubleArrayOf(
		m[0] * x + m[1] * y + m[2] * z,
		m[3] * x + m[4] * y + m[5] * z,
		m[6] * x + m[7] * y + m[8] * z,
	)

	// L5.7 [B1]: Deterministic sub-mm / ~0.02 deg micro-sway preventing bit-identical freeze discard in v3.4 precond.
	private fun applyMicroSwayQuat(q: Quaternion, t: Double, slotSeed: Int): Quaternion {
		val ph = 2.0 * PI * 0.19 * t + slotSeed * 1.13
		val dx = (2.5e-4 * cos(ph)).toFloat()
		val dz = (2.5e-4 * sin(ph)).toFloat()
		return (q * Quaternion(1.0f, dx, 0f, dz).unit()).unit()
	}

	private fun applyMicroSwayPos(p: Vector3, t: Double, seed: Int): Vector3 {
		val ph = 2.0 * PI * 0.17 * t + seed * 1.71
		return Vector3(
			(p.x + 1.5e-4 * cos(ph)).toFloat(),
			p.y,
			(p.z + 1.5e-4 * sin(ph)).toFloat(),
		)
	}

	private fun feedSyntheticMountSquat(
		rig: TestRig,
		startNowNs: Long,
		tickFn: (Long) -> Unit,
	): Long {
		// Physically consistent rigid-body 9-IMU synthetic squat sequence (L5.7 [B1]/[B2]):
		// bottom-up FK tracker positions, central 2nd-difference IMU linear acceleration, and stand micro-sway.
		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrueT = Array(9) { k -> transpose3(rotYMat(-truePhiDeg[k] * DEG_TO_RAD)) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val lHead = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val lNeck = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lChTot =
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble() +
				NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val wHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
		val wSh = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
		val dSh = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
		val lTh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lLleg = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val hAnk = 0.125 * lLleg
		val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
		val footShift = -0.05
		val strapRel = arrayOf(
			doubleArrayOf(0.00, 0.02, -0.09),
			doubleArrayOf(0.00, 0.10, -0.09),
			doubleArrayOf(0.00, 0.18, -0.11),
			doubleArrayOf(-0.05, -0.20, -0.06),
			doubleArrayOf(+0.05, -0.20, -0.06),
			doubleArrayOf(-0.04, -0.21, -0.05),
			doubleArrayOf(+0.04, -0.21, -0.05),
			doubleArrayOf(-0.04, -0.15, 0.02),
			doubleArrayOf(+0.04, -0.15, 0.02),
		)

		val dt = 0.02
		val dtNs = 20_000_000L
		// v4.1 oracle: pure 1D X-pitch collinear squats without yaw/roll/asymmetric leg motion leave
		// legs under-observable (legsObs < 2 -> 0 torso/leg mounts). Run 2.9 s upright stand lock ->
		// 4.0 s (2 C^2 squats with yaw twist + roll lean) -> 2.4 s L-stance with 3D R-leg swing/turn ->
		// 2.4 s R-stance with 3D L-leg swing/turn -> 0.8 s return upright = 12.5 s.
		val n = 625
		val hmdPosArr = Array(n) { Vector3.NULL }
		val hmdQuatArr = Array(n) { Quaternion.IDENTITY }
		val pTrk = Array(9) { DoubleArray(n * 3) }
		val rTorArr = Array(n) { DoubleArray(9) }
		val rThLArr = Array(n) { DoubleArray(9) }
		val rThRArr = Array(n) { DoubleArray(9) }
		val rShLArr = Array(n) { DoubleArray(9) }
		val rShRArr = Array(n) { DoubleArray(9) }
		val rUaLArr = Array(n) { DoubleArray(9) }
		val rUaRArr = Array(n) { DoubleArray(9) }
		val id3 = rotXMat(0.0)

		for (i in 0 until n) {
			val t = i * dt
			val rTor: DoubleArray
			val rThL: DoubleArray
			val rThR: DoubleArray
			val rShL: DoubleArray
			val rShR: DoubleArray
			val rUaL: DoubleArray
			val rUaR: DoubleArray
			val rH: DoubleArray
			val pHipX: Double
			val pHipY: Double
			val pHipZ: Double
			when {
				t in 2.9..6.9 -> {
					val tl = t - 2.9
					val u = tl / 2.0
					val frac = u - kotlin.math.floor(u)
					val env = 0.5 * (1.0 - cos(2.0 * PI * frac))
					val s = env * env
					val tp = 45.0 * s * DEG_TO_RAD
					val th = 60.0 * s * DEG_TO_RAD
					val sh = -30.0 * s * DEG_TO_RAD
					val torYaw = 18.0 * sin(2.0 * PI * tl / 4.0) * env * DEG_TO_RAD
					val torRoll = 10.0 * sin(2.0 * PI * tl / 4.0) * env * DEG_TO_RAD
					val ryTor = rotYMat(torYaw)
					rTor = mul3(ryTor, mul3(rotZMat(torRoll), rotXMat(-tp)))
					rThL = mul3(ryTor, rotXMat(th))
					rThR = rThL
					// v4.1 oracle: true 1-DOF knee hinge on both legs in squat phase.
					rShL = mul3(rThL, rotXMat(-(th - sh)))
					rShR = rShL
					rUaL = mul3(ryTor, rotXMat(-0.7 * tp))
					rUaR = rUaL
					rH = rotYMat(0.6 * torYaw)
					val pAnkX = footShift * rShL[2]
					val pAnkY = hAnk + footShift * rShL[5]
					val pAnkZ = footShift * rShL[8]
					val pKnCx = pAnkX + lTi * rShL[1]
					val pKnCy = pAnkY + lTi * rShL[4]
					val pKnCz = pAnkZ + lTi * rShL[7]
					pHipX = pKnCx + lTh * rThL[1]
					pHipY = pKnCy + lTh * rThL[4]
					pHipZ = pKnCz + lTh * rThL[7]
				}

				t in 6.9..9.3 -> {
					val env = 0.5 * (1.0 - cos(2.0 * PI * (t - 6.9) / 2.4))
					val s = env * env
					val torYaw = 22.0 * s * DEG_TO_RAD
					// v4.1 oracle: mild pelvic hike lifts swing hip so swing ankle clears floor at all frames.
					val torRoll = 6.0 * s * DEG_TO_RAD
					val tp = 12.0 * s * DEG_TO_RAD
					val ryTor = rotYMat(torYaw)
					rTor = mul3(ryTor, mul3(rotZMat(torRoll), rotXMat(-tp)))
					// v4.1 oracle: 3D hip socket (rotY * rotZ * rotX) + true 1-DOF knee hinge on both stance and swing legs.
					rThL = mul3(rotYMat(0.7 * torYaw), rotXMat(20.0 * s * DEG_TO_RAD))
					rShL = mul3(rThL, rotXMat(-32.0 * s * DEG_TO_RAD))
					rThR = mul3(rotYMat(torYaw + 20.0 * s * DEG_TO_RAD), mul3(rotZMat(18.0 * s * DEG_TO_RAD), rotXMat(52.0 * s * DEG_TO_RAD)))
					rShR = mul3(rThR, rotXMat(-107.0 * s * DEG_TO_RAD))
					rUaL = mul3(ryTor, rotXMat(20.0 * s * DEG_TO_RAD))
					rUaR = mul3(ryTor, rotXMat(-22.0 * s * DEG_TO_RAD))
					rH = rotYMat(0.6 * torYaw)
					val pKnLx = -0.5 * wHip + lTi * rShL[1]
					val pKnLy = hAnk + lTi * rShL[4]
					val pKnLz = footShift + lTi * rShL[7]
					val pHsLx = pKnLx + lTh * rThL[1]
					val pHsLy = pKnLy + lTh * rThL[4]
					val pHsLz = pKnLz + lTh * rThL[7]
					pHipX = pHsLx + 0.5 * wHip * rTor[0]
					pHipY = pHsLy + 0.5 * wHip * rTor[3]
					pHipZ = pHsLz + 0.5 * wHip * rTor[6]
				}

				t in 9.3..11.7 -> {
					val env = 0.5 * (1.0 - cos(2.0 * PI * (t - 9.3) / 2.4))
					val s = env * env
					val torYaw = -22.0 * s * DEG_TO_RAD
					// v4.1 oracle: mild pelvic hike lifts swing hip so swing ankle clears floor at all frames.
					val torRoll = -6.0 * s * DEG_TO_RAD
					val tp = 12.0 * s * DEG_TO_RAD
					val ryTor = rotYMat(torYaw)
					rTor = mul3(ryTor, mul3(rotZMat(torRoll), rotXMat(-tp)))
					// v4.1 oracle: 3D hip socket (rotY * rotZ * rotX) + true 1-DOF knee hinge on both stance and swing legs.
					rThR = mul3(rotYMat(0.7 * torYaw), rotXMat(20.0 * s * DEG_TO_RAD))
					rShR = mul3(rThR, rotXMat(-32.0 * s * DEG_TO_RAD))
					rThL = mul3(rotYMat(torYaw - 20.0 * s * DEG_TO_RAD), mul3(rotZMat(-18.0 * s * DEG_TO_RAD), rotXMat(52.0 * s * DEG_TO_RAD)))
					rShL = mul3(rThL, rotXMat(-107.0 * s * DEG_TO_RAD))
					rUaL = mul3(ryTor, rotXMat(-22.0 * s * DEG_TO_RAD))
					rUaR = mul3(ryTor, rotXMat(20.0 * s * DEG_TO_RAD))
					rH = rotYMat(0.6 * torYaw)
					val pKnRx = 0.5 * wHip + lTi * rShR[1]
					val pKnRy = hAnk + lTi * rShR[4]
					val pKnRz = footShift + lTi * rShR[7]
					val pHsRx = pKnRx + lTh * rThR[1]
					val pHsRy = pKnRy + lTh * rThR[4]
					val pHsRz = pKnRz + lTh * rThR[7]
					pHipX = pHsRx - 0.5 * wHip * rTor[0]
					pHipY = pHsRy - 0.5 * wHip * rTor[3]
					pHipZ = pHsRz - 0.5 * wHip * rTor[6]
				}

				else -> {
					rTor = id3
					rThL = id3
					rThR = id3
					rShL = id3
					rShR = id3
					rUaL = id3
					rUaR = id3
					rH = id3
					pHipX = 0.0
					pHipY = hAnk + lTi + lTh
					pHipZ = footShift
				}
			}
			rTorArr[i] = rTor
			rThLArr[i] = rThL
			rThRArr[i] = rThR
			rShLArr[i] = rShL
			rShRArr[i] = rShR
			rUaLArr[i] = rUaL
			rUaRArr[i] = rUaR
			hmdQuatArr[i] = IkMath.mat3ToQuat(rH)
			val pHsLx = pHipX - 0.5 * wHip * rTor[0]
			val pHsLy = pHipY - 0.5 * wHip * rTor[3]
			val pHsLz = pHipZ - 0.5 * wHip * rTor[6]
			val pHsRx = pHipX + 0.5 * wHip * rTor[0]
			val pHsRy = pHipY + 0.5 * wHip * rTor[3]
			val pHsRz = pHipZ + 0.5 * wHip * rTor[6]
			val pKnLx = pHsLx - lTh * rThL[1]
			val pKnLy = pHsLy - lTh * rThL[4]
			val pKnLz = pHsLz - lTh * rThL[7]
			val pKnRx = pHsRx - lTh * rThR[1]
			val pKnRy = pHsRy - lTh * rThR[4]
			val pKnRz = pHsRz - lTh * rThR[7]
			val pWaX = pHipX + lHip * rTor[1]
			val pWaY = pHipY + lHip * rTor[4]
			val pWaZ = pHipZ + lHip * rTor[7]
			val pChX = pWaX + lWa * rTor[1]
			val pChY = pWaY + lWa * rTor[4]
			val pChZ = pWaZ + lWa * rTor[7]
			val pNkX = pChX + lChTot * rTor[1]
			val pNkY = pChY + lChTot * rTor[4]
			val pNkZ = pChZ + lChTot * rTor[7]
			val pShLx = pNkX - 0.5 * wSh * rTor[0] - dSh * rTor[1]
			val pShLy = pNkY - 0.5 * wSh * rTor[3] - dSh * rTor[4]
			val pShLz = pNkZ - 0.5 * wSh * rTor[6] - dSh * rTor[7]
			val pShRx = pNkX + 0.5 * wSh * rTor[0] - dSh * rTor[1]
			val pShRy = pNkY + 0.5 * wSh * rTor[3] - dSh * rTor[4]
			val pShRz = pNkZ + 0.5 * wSh * rTor[6] - dSh * rTor[7]
			val pHmdX = pNkX + lNeck * rH[1] - lHead * rH[2]
			val pHmdY = pNkY + lNeck * rH[4] - lHead * rH[5]
			val pHmdZ = pNkZ + lNeck * rH[7] - lHead * rH[8]
			hmdPosArr[i] = applyMicroSwayPos(Vector3(pHmdX.toFloat(), pHmdY.toFloat(), pHmdZ.toFloat()), t, 11)

			fun writeP(k: Int, rSeg: DoubleArray, ox: Double, oy: Double, oz: Double) {
				val sr = strapRel[k]
				val off = mul3Vec(rSeg, sr[0], sr[1], sr[2])
				pTrk[k][i * 3 + 0] = ox + off[0]
				pTrk[k][i * 3 + 1] = oy + off[1]
				pTrk[k][i * 3 + 2] = oz + off[2]
			}
			writeP(0, rTor, pHipX, pHipY, pHipZ)
			writeP(1, rTor, pWaX, pWaY, pWaZ)
			writeP(2, rTor, pChX, pChY, pChZ)
			writeP(3, rThL, pHsLx, pHsLy, pHsLz)
			writeP(4, rThR, pHsRx, pHsRy, pHsRz)
			writeP(5, rShL, pKnLx, pKnLy, pKnLz)
			writeP(6, rShR, pKnRx, pKnRy, pKnRz)
			writeP(7, rUaL, pShLx, pShLy, pShLz)
			writeP(8, rUaR, pShRx, pShRy, pShRz)
		}

		val invDt2 = 1.0 / (dt * dt)
		var nowNs = startNowNs
		for (i in 0 until n) {
			val t = i * dt
			val ii = i.coerceIn(1, n - 2)
			rig.head.position = hmdPosArr[i]
			rig.head.setRotation(applyMicroSwayQuat(hmdQuatArr[i], t, 11))
			for (k in 0 until 9) {
				val rSeg = when (k) {
					0, 1, 2 -> rTorArr[i]
					3 -> rThLArr[i]
					4 -> rThRArr[i]
					5 -> rShLArr[i]
					6 -> rShRArr[i]
					7 -> rUaLArr[i]
					else -> rUaRArr[i]
				}
				val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
				val qRawK = applyMicroSwayQuat(IkMath.mat3ToQuat(rRaw), t, k)
				rig.imus[k].setRotation(qRawK)
				val pk = pTrk[k]
				val axW = (pk[(ii + 1) * 3 + 0] - 2.0 * pk[ii * 3 + 0] + pk[(ii - 1) * 3 + 0]) * invDt2
				val ayW = (pk[(ii + 1) * 3 + 1] - 2.0 * pk[ii * 3 + 1] + pk[(ii - 1) * 3 + 1]) * invDt2
				val azW = (pk[(ii + 1) * 3 + 2] - 2.0 * pk[ii * 3 + 2] + pk[(ii - 1) * 3 + 2]) * invDt2
				val aDr = mul3Vec(driftMat[k], axW, ayW, azW)
				val phA = 2.0 * PI * 1.3 * t + k * 1.47
				val aWorldRaw = Vector3(
					(aDr[0] + 2.0e-3 * cos(phA)).toFloat(),
					(aDr[1] + 2.0e-3 * sin(phA * 1.13)).toFloat(),
					(aDr[2] + 2.0e-3 * sin(phA)).toFloat(),
				)
				rig.imus[k].setAcceleration(qRawK.inv().sandwich(aWorldRaw))
			}
			rig.skeleton.stampSyntheticPackets(nowNs)
			tickFn(nowNs)
			nowNs += dtNs
		}
		return nowNs
	}

	private fun feedSyntheticProportionsSequence(
		rig: TestRig,
		cal: PhysicsProportionsCalibrator,
		startNowNs: Long,
	) {
		val lHead = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val lNeck = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lUch = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val lCh = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
		val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lTh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lSn = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val wHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
		val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
		val hAnk = (0.025 * eyeH).coerceIn(0.032, 0.048)
		val lShRot = lSn - hAnk

		val mountYaws = doubleArrayOf(50.0, -90.0, 120.0, -45.0, 80.0, -135.0, 35.0, -70.0, 145.0)
		val rm = Array(9) { k -> eulerDegYzx(mountYaws[k], 0.0, 0.0) }
		val dt = 0.04
		val dtNs = 40_000_000L
		val n = 513 // 20.52 s @ 25 Hz

		for (i in 0 until n) {
			val t = i * dt
			var hYaw = 0.0
			var hPitch = 0.0
			if (t in 2.5..6.5) {
				val ph = (t - 2.5) / 4.0
				hYaw = 45.0 * sin(2.0 * PI * ph)
				hPitch = 20.0 * sin(4.0 * PI * ph)
			}
			var chP = 0.0
			var waP = 0.0
			var hiP = 0.0
			var thP = 0.0
			var shP = 0.0
			var chR = 0.0
			var waR = 0.0
			var hiR = 0.0
			var armP = 0.0
			if (t in 6.5..15.0) {
				val sq = max(0.0, sin(PI * ((t - 6.5) / 4.25)))
				val ph = abs(sin(PI * (t - 6.5) / 4.25))
				chP = -42.0 * ph
				waP = -34.0 * ph
				hiP = -24.0 * ph
				thP = 55.0 * ph
				shP = -26.0 * ph
				val sideW = if (t < 10.75) 1.0 else -1.0
				chR = 6.0 * sideW * sq
				waR = 5.0 * sideW * sq
				armP = -25.0 * ph
			} else if (t in 15.0..20.5) {
				val lr = sin(2.0 * PI * (t - 15.0) / 5.5)
				chR = 26.0 * lr
				waR = 18.0 * lr
				hiR = 10.0 * lr
				chP = -22.0 * abs(lr)
			}

			val qHip = eulerDegYzx(0.0, hiP, hiR)
			val qWaist = eulerDegYzx(0.0, waP, waR)
			val qChest = eulerDegYzx(0.0, chP, chR)
			val qThigh = eulerDegYzx(0.0, thP, 0.0)
			val qShin = eulerDegYzx(0.0, shP, 0.0)
			val qArm = eulerDegYzx(0.0, armP, 0.0)
			val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)

			val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
			val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
			val xH = rotateVec(qHip, wHip, 0.0, 0.0)
			val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
			val s3 = rotateVec(qWaist, 0.0, lWa, 0.0)
			val s4 = rotateVec(qChest, 0.0, lUch + lCh, 0.0)
			val s5 = rotateVec(qHead, 0.0, lNeck, 0.0)
			val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)
			val pNeckX = 0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0]
			val pNeckY = hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1]
			val pNeckZ = s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2]

			rig.head.position = Vector3(
				(pNeckX + s5[0] + s6[0]).toFloat(),
				(pNeckY + s5[1] + s6[1]).toFloat(),
				(pNeckZ + s5[2] + s6[2]).toFloat(),
			)
			rig.head.setRotation(qHead)
			val boneQ = arrayOf(qHip, qWaist, qChest, qThigh, qThigh, qShin, qShin, qArm, qArm)
			for (k in 0 until 9) {
				rig.imus[k].setRotation((boneQ[k] * rm[k]).unit())
				rig.imus[k].setAcceleration(Vector3.NULL)
			}
			rig.skeleton.stampSyntheticPackets(startNowNs + i * dtNs)
			cal.captureTickFromSkeleton(rig.skeleton, startNowNs + i * dtNs)
		}
	}

	/** Tier 1. One server fixture and one bounded worker. No acceptance or cancellation may block on a solve. */
	@Test
	fun testCalibrationCancelAndChangedBindingRejectLateMount(@TempDir tempDir: File) {
		val rig = buildNineImuRig(tempDir.toPath().resolve("calibration.yml"))
		val mgr = rig.mgr
		try {
			val before = Array(9) { rig.imus[it].resetsHandler.mountRotFix }
			for (attempt in 0..2) {
				mgr.handleMountingAction("start")
				val start = System.nanoTime() + 10_000_000L
				feedSyntheticMountSquat(rig, start) { mgr.preUpdatePose(it) }
				assertEquals("SOLVING", mgr.handleMountingAction("stop").mounting.state)
				assertTrue(mgr.autoHeading.pausedForCalibration)
				when (attempt) {
					0 -> {
						mgr.handleMountingAction("cancel")
						mgr.handleProportionsAction("start")
						mgr.handleMountingAction("cancel")
						assertEquals("CAPTURING", mgr.forceRefreshSnapshot().proportions.captureState)
						mgr.handleProportionsAction("cancel")
					}

					1 -> mgr.onYawReset()

					else -> {
						rig.imus[3].trackerPosition = null
						mgr.preUpdatePose(start + 31_000_000_000L)
						assertEquals(0, mgr.mounting.lastResult?.appliedCount)
					}
				}
				assertFalse(mgr.autoHeading.pausedForCalibration)
				for (k in 0..8) assertEquals(before[k], rig.imus[k].resetsHandler.mountRotFix)
			}
		} finally {
			mgr.shutdown()
			rig.skeleton.ikHeadingManager.shutdown()
		}
	}

	/** Tier 1. One server fixture and one worker. A stale proposal must never overwrite an edited length. */
	@Test
	fun testCalibrationProposalEpochAndSingleCommit(@TempDir tempDir: File) {
		val rig = buildNineImuRig(tempDir.toPath().resolve("epochs.yml"))
		val mgr = rig.mgr
		try {
			val key = SkeletonConfigOffsets.UPPER_LEG
			val manual = 0.438f
			mgr.handleProportionsAction("start")
			feedSyntheticProportionsSequence(rig, mgr.proportions, 1_000_000_000L)
			assertEquals("SOLVING", mgr.handleProportionsAction("stop").proportions.captureState)
			assertEquals("SOLVED", mgr.awaitCalibration().proportions.captureState)
			rig.hpm.setOffset(key, manual)
			assertEquals("ERROR", mgr.handleProportionsAction("apply").proportions.captureState)
			assertEquals(manual, rig.hpm.getOffset(key))

			mgr.handleProportionsAction("start")
			feedSyntheticProportionsSequence(rig, mgr.proportions, 2_000_000_000L)
			mgr.handleProportionsAction("stop")
			val proposed = mgr.awaitCalibration().proportions.proposal!!.proposedMeters[key]!!
			mgr.handleProportionsAction("apply", applyMounting = false)
			assertEquals(proposed, rig.hpm.getOffset(key))
			rig.hpm.setOffset(key, manual)
			mgr.handleProportionsAction("apply")
			assertEquals(manual, rig.hpm.getOffset(key))
		} finally {
			mgr.shutdown()
			rig.skeleton.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testAutoCalibRecordingPassFailCancelConcurrentManualAndNullServerSkip(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val rig = buildNineImuRig(cfgPath)
		val mgr = rig.mgr
		val rec = rig.skeleton.highRateRecorder

		try {
			// 1. With no server, zero calibration files are written
			assertNull(rig.hpm.server)

			mgr.handleProportionsAction("start")
			assertFalse(rec.isCalibRecording)
			assertNull(rec.currentCalibBinFile)
			mgr.handleProportionsAction("stop")
			val propNullSnap = mgr.awaitCalibration()
			assertNull(propNullSnap.proportions.savedRecordingPath)
			assertNull(propNullSnap.proportions.savedRecordingName)
			assertEquals(0L, propNullSnap.proportions.savedRecordingBytes)

			mgr.handleMountingAction("start")
			assertFalse(rec.isCalibRecording)
			assertNull(rec.currentCalibBinFile)
			mgr.handleMountingAction("stop")
			val mountNullSnap = mgr.awaitCalibration()
			assertNull(mountNullSnap.mounting.savedRecordingPath)
			assertNull(mountNullSnap.mounting.savedRecordingName)
			assertEquals(0L, mountNullSnap.mounting.savedRecordingBytes)

			mgr.handleFirstTimeSetupAction("start")
			assertFalse(rec.isCalibRecording)
			assertNull(rec.currentCalibBinFile)
			mgr.handleFirstTimeSetupAction("stop")
			val setupNullSnap = mgr.awaitCalibration()
			assertNull(setupNullSnap.firstTimeSetup.savedRecordingPath)
			assertNull(setupNullSnap.firstTimeSetup.savedRecordingName)
			assertEquals(0L, setupNullSnap.firstTimeSetup.savedRecordingBytes)

			// 2. Fail case (too few frames) still flushes & preserves autocalib_ .slimebin + .meta.json
			// Start the real recorder explicitly for the headless rig.
			val calibDir = File(tempDir, "autocalib")

			var nowNs = System.nanoTime() + 10_000_000L
			fun stepRecordFrame() {
				mgr.preUpdatePose(nowNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				assertTrue(rec.capturePostPose(nowNsOverride = nowNs, forceEmit = true))
				nowNs += 20_000_000L
			}

			mgr.handleProportionsAction("start")
			rec.startCalibRecording("proportions", calibDir)
			assertTrue(rec.isCalibRecording)
			assertFalse(rec.isRecording)
			repeat(5) { stepRecordFrame() }
			mgr.handleProportionsAction("stop")
			val failSnap = mgr.awaitCalibration()
			assertFalse(rec.isCalibRecording)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR.name, failSnap.proportions.captureState)
			assertNotNull(failSnap.proportions.savedRecordingName)
			assertTrue(failSnap.proportions.savedRecordingName!!.startsWith("autocalib_proportions_"))
			assertNotNull(failSnap.proportions.savedRecordingPath)
			val failBin = File(failSnap.proportions.savedRecordingPath!!)
			assertTrue(failBin.isFile, "Failed calibration must flush and retain .slimebin on disk")
			assertEquals(failBin.length(), failSnap.proportions.savedRecordingBytes)
			assertEquals(HighRateRecorder.HEADER_BYTES + 5L * HighRateRecorder.RECORD_BYTES, failBin.length())
			val failMeta = File(failBin.parentFile, failBin.nameWithoutExtension + ".meta.json")
			assertTrue(failMeta.isFile)
			assertTrue(failMeta.readText(Charsets.UTF_8).contains("\"finished\": true"))

			// 3. Concurrent manual recording (rec_...) + auto-calib start + cancel preserves both files independently
			val manualDir = File(tempDir, "manual")
			val manualBin = rec.startSession(manualDir)
			assertTrue(rec.isRecording)
			assertTrue(manualBin.name.startsWith("rec_"))
			repeat(4) { stepRecordFrame() }
			assertEquals(4L, rec.getFramesWritten())

			mgr.handleMountingAction("start")
			rec.startCalibRecording("mounting", calibDir)
			assertTrue(rec.isRecording, "Starting auto-calib must not interrupt manual recording")
			assertTrue(rec.isCalibRecording)
			val cancelBin = rec.currentCalibBinFile
			assertNotNull(cancelBin)
			assertTrue(cancelBin!!.name.startsWith("autocalib_mounting_"))
			repeat(6) { stepRecordFrame() }
			assertEquals(10L, rec.getFramesWritten())

			val cancelSnap = mgr.handleMountingAction("cancel")
			assertTrue(rec.isRecording, "Cancelling auto-calib must leave manual recording active")
			assertFalse(rec.isCalibRecording)
			assertNull(cancelSnap.mounting.savedRecordingName)
			assertTrue(cancelBin.isFile, "Cancel must flush and preserve autocalib_ file on disk")
			assertEquals(HighRateRecorder.HEADER_BYTES + 6L * HighRateRecorder.RECORD_BYTES, cancelBin.length())
			val cancelMeta = File(cancelBin.parentFile, cancelBin.nameWithoutExtension + ".meta.json")
			assertTrue(cancelMeta.isFile && cancelMeta.readText(Charsets.UTF_8).contains("\"finished\": true"))

			repeat(3) { stepRecordFrame() }
			val manualWritten = rec.stopSession()
			assertFalse(rec.isRecording)
			assertEquals(13L, manualWritten)
			assertTrue(manualBin.isFile)
			assertEquals(HighRateRecorder.HEADER_BYTES + 13L * HighRateRecorder.RECORD_BYTES, manualBin.length())
			val manualMeta = File(manualDir, manualBin.nameWithoutExtension + ".meta.json")
			assertTrue(manualMeta.isFile && manualMeta.readText(Charsets.UTF_8).contains("\"framesWritten\": 13"))

			// 4. Pass case (synthetic standing + squat for valid Auto-Mount solve) populates recording metadata
			mgr.hmdRecenterGuard.reset()
			mgr.handleMountingAction("start")
			rec.startCalibRecording("mounting", calibDir)
			assertTrue(rec.isCalibRecording)
			val passStartNs = System.nanoTime() + 10_000_000L
			feedSyntheticMountSquat(rig, passStartNs) { tickNs ->
				mgr.preUpdatePose(tickNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				rec.capturePostPose(nowNsOverride = tickNs, forceEmit = true)
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, mgr.mounting.state)

			mgr.handleMountingAction("stop")

			val passSnap = mgr.awaitCalibration()
			assertFalse(rec.isCalibRecording)
			assertNotNull(passSnap.mounting.lastResult)
			assertTrue(passSnap.mounting.lastResult!!.appliedCount >= 7, "Synthetic Auto-Mount pass must solve cleanly")
			assertNotNull(passSnap.mounting.savedRecordingName)
			assertTrue(passSnap.mounting.savedRecordingName!!.startsWith("autocalib_mounting_"))
			assertNotNull(passSnap.mounting.savedRecordingPath)
			val passBin = File(passSnap.mounting.savedRecordingPath!!)
			assertTrue(passBin.isFile)
			assertEquals(passBin.length(), passSnap.mounting.savedRecordingBytes)
			assertTrue(passBin.length() > HighRateRecorder.HEADER_BYTES.toLong())
			val passMeta = File(passBin.parentFile, passBin.nameWithoutExtension + ".meta.json")
			assertTrue(passMeta.isFile && passMeta.readText(Charsets.UTF_8).contains("\"finished\": true"))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testHardFiveMinuteAutoStopEvenDuringHmdStabilizingAndIdempotentRace(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val rig = buildNineImuRig(cfgPath)
		val mgr = rig.mgr
		val rec = rig.skeleton.highRateRecorder

		try {
			val calibDir = File(tempDir, "limit_autocalib")

			// Part A: Proportions auto-stops cleanly at limit even while hmdRecenterGuard.isStabilizing == true
			val t0 = System.nanoTime() + 10_000_000L
			mgr.handleProportionsAction("start")
			rec.startCalibRecording("proportions", calibDir)
			assertTrue(rec.isCalibRecording)
			for (i in 0 until 5) {
				val tickNs = t0 + i * 20_000_000L
				mgr.preUpdatePose(tickNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				assertTrue(rec.capturePostPose(nowNsOverride = tickNs, forceEmit = true))
			}
			assertEquals(PhysicsProportionsCalibrator.CaptureState.CAPTURING, mgr.proportions.captureState)

			// Trigger HMD outage so hmdRecenterGuard enters isStabilizing == true before the five-minute limit
			rig.head.status = TrackerStatus.DISCONNECTED
			mgr.preUpdatePose(t0 + 100_000_000L)
			assertTrue(mgr.hmdRecenterGuard.isStabilizing, "HMD outage must put recenter guard into stabilizing")
			assertEquals(PhysicsProportionsCalibrator.CaptureState.CAPTURING, mgr.proportions.captureState)

			// Advance past five minutes while STILL stabilizing
			mgr.preUpdatePose(t0 + 299_999_999_999L)
			assertTrue(rec.isCalibRecording)
			mgr.preUpdatePose(t0 + 300_000_000_000L)
			assertTrue(mgr.hmdRecenterGuard.isStabilizing, "Guard must remain stabilizing during auto-stop")
			assertFalse(rec.isCalibRecording, "Auto-stop must flush and close calibration recording before solve")
			mgr.awaitCalibration()
			assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR, mgr.proportions.captureState)

			val propAutoSnap = mgr.forceRefreshSnapshot()
			assertTrue(propAutoSnap.proportions.autoStoppedAtLimit)
			assertNotNull(propAutoSnap.proportions.savedRecordingName)
			assertTrue(propAutoSnap.proportions.savedRecordingName!!.startsWith("autocalib_proportions_"))
			assertNotNull(propAutoSnap.proportions.savedRecordingPath)
			val propBin = File(propAutoSnap.proportions.savedRecordingPath!!)
			assertTrue(propBin.isFile)
			assertEquals(propBin.length(), propAutoSnap.proportions.savedRecordingBytes)
			assertEquals(HighRateRecorder.HEADER_BYTES + 5L * HighRateRecorder.RECORD_BYTES, propBin.length())

			// Simulate user clicking Stop at 4:59.9 right after auto-stop -> strictly idempotent
			mgr.handleProportionsAction("stop")
			val propRaceSnap = mgr.awaitCalibration()
			assertEquals(propAutoSnap.proportions.captureState, propRaceSnap.proportions.captureState)
			assertEquals(propAutoSnap.proportions.proposal, propRaceSnap.proportions.proposal)
			assertEquals(propAutoSnap.proportions.errorMessage, propRaceSnap.proportions.errorMessage)
			assertEquals(propAutoSnap.proportions.savedRecordingName, propRaceSnap.proportions.savedRecordingName)
			assertEquals(propAutoSnap.proportions.savedRecordingPath, propRaceSnap.proportions.savedRecordingPath)
			assertEquals(propAutoSnap.proportions.savedRecordingBytes, propRaceSnap.proportions.savedRecordingBytes)
			assertTrue(propRaceSnap.proportions.autoStoppedAtLimit)

			// Part B: Auto-Mount auto-stops cleanly at limit even while hmdRecenterGuard.isStabilizing == true
			rig.head.status = TrackerStatus.OK
			mgr.hmdRecenterGuard.reset()
			val t1 = t0 + 301_000_000_000L
			mgr.handleMountingAction("start")
			rec.startCalibRecording("mounting", calibDir)
			assertTrue(mgr.mounting.isActive)
			assertTrue(rec.isCalibRecording)
			for (i in 0 until 5) {
				val tickNs = t1 + i * 20_000_000L
				mgr.preUpdatePose(tickNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				assertTrue(rec.capturePostPose(nowNsOverride = tickNs, forceEmit = true))
			}

			rig.head.status = TrackerStatus.DISCONNECTED
			mgr.preUpdatePose(t1 + 100_000_000L)
			assertTrue(mgr.hmdRecenterGuard.isStabilizing)
			assertTrue(mgr.mounting.isActive)

			mgr.preUpdatePose(t1 + 299_999_999_999L)
			assertTrue(rec.isCalibRecording)
			mgr.preUpdatePose(t1 + 300_000_000_000L)
			assertTrue(mgr.hmdRecenterGuard.isStabilizing)
			assertFalse(mgr.mounting.isActive)
			assertFalse(rec.isCalibRecording)

			val mountAutoSnap = mgr.awaitCalibration()
			assertTrue(mountAutoSnap.mounting.autoStoppedAtLimit)
			assertNotNull(mountAutoSnap.mounting.lastResult)
			assertNotNull(mountAutoSnap.mounting.savedRecordingName)
			assertTrue(mountAutoSnap.mounting.savedRecordingName!!.startsWith("autocalib_mounting_"))
			assertNotNull(mountAutoSnap.mounting.savedRecordingPath)
			val mountBin = File(mountAutoSnap.mounting.savedRecordingPath!!)
			assertTrue(mountBin.isFile)
			assertEquals(mountBin.length(), mountAutoSnap.mounting.savedRecordingBytes)
			assertEquals(HighRateRecorder.HEADER_BYTES + 5L * HighRateRecorder.RECORD_BYTES, mountBin.length())

			mgr.handleMountingAction("stop")

			val mountRaceSnap = mgr.awaitCalibration()
			assertEquals(mountAutoSnap.mounting.lastResult, mountRaceSnap.mounting.lastResult)
			assertEquals(mountAutoSnap.mounting.savedRecordingName, mountRaceSnap.mounting.savedRecordingName)
			assertEquals(mountAutoSnap.mounting.savedRecordingPath, mountRaceSnap.mounting.savedRecordingPath)
			assertEquals(mountAutoSnap.mounting.savedRecordingBytes, mountRaceSnap.mounting.savedRecordingBytes)
			assertTrue(mountRaceSnap.mounting.autoStoppedAtLimit)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testCalibratorStopIdempotencyDirect(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val rig = buildNineImuRig(cfgPath)

		try {
			// 1. Direct double-call idempotency on PhysicsProportionsCalibrator.stopAndSolve() in SOLVED state
			val propCal = PhysicsProportionsCalibrator()
			propCal.startCapture()
			feedSyntheticProportionsSequence(rig, propCal, startNowNs = 1_000_000_000L)
			val firstProp = propCal.stopAndSolve(rig.hpm)
			assertTrue(firstProp.ok, "Expected valid synthetic Proportions solve, got: ${firstProp.message}")
			assertEquals(PhysicsProportionsCalibrator.CaptureState.SOLVED, propCal.captureState)
			assertSame(firstProp, propCal.lastProposal)

			val secondProp = propCal.stopAndSolve(rig.hpm)
			assertSame(firstProp, secondProp)
			assertSame(firstProp, propCal.lastProposal)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.SOLVED, propCal.captureState)
			propCal.cancelCapture()
			assertEquals(PhysicsProportionsCalibrator.CaptureState.IDLE, propCal.captureState)
			assertNull(propCal.lastProposal)

			// Also verify idempotency in ERROR state
			val propErr = PhysicsProportionsCalibrator()
			propErr.startCapture()
			val errFirst = propErr.stopAndSolve(rig.hpm)
			assertFalse(errFirst.ok)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR, propErr.captureState)
			val errMsg = propErr.lastError
			assertNotNull(errMsg)
			val errSecond = propErr.stopAndSolve(rig.hpm)
			assertFalse(errSecond.ok)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR, propErr.captureState)
			assertEquals(errMsg, propErr.lastError)
			assertEquals(errMsg, errSecond.message)

			// 2. Direct double-call idempotency on ContinuousMountingCalibrator.stopAndSolve()
			val mCalSolve = ContinuousMountingCalibrator()
			mCalSolve.start(0L)
			feedSyntheticMountSquat(rig, startNowNs = 0L) { tickNs ->
				mCalSolve.tickFromSkeleton(rig.skeleton, tickNs)
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, mCalSolve.state)
			assertTrue(mCalSolve.snapshot().standLocked)

			val solve1 = mCalSolve.stopAndSolve()
			assertTrue(solve1.valid, "Expected valid Auto-Mount solve, got: ${solve1.result.summary}")
			assertEquals(ContinuousMountingCalibrator.State.IDLE, mCalSolve.state)
			assertSame(solve1.result, mCalSolve.lastResult)

			val solve2 = mCalSolve.stopAndSolve()
			assertSame(solve1, solve2)
			assertSame(solve1.result, mCalSolve.lastResult)
			assertTrue(solve2.valid)
			assertFalse(mCalSolve.lastResult!!.summary.contains("Stand pose not locked"))

			// 3. Direct double-call idempotency on ContinuousMountingCalibrator.stopAndApply()
			val mCalApply = ContinuousMountingCalibrator()
			mCalApply.start(0L)
			feedSyntheticMountSquat(rig, startNowNs = 0L) { tickNs ->
				mCalApply.tickFromSkeleton(rig.skeleton, tickNs)
			}
			val apply1 = mCalApply.stopAndApply(rig.skeleton)
			assertTrue(apply1.valid, "Expected valid Auto-Mount apply, got: ${apply1.result.summary}")
			assertEquals(ContinuousMountingCalibrator.State.IDLE, mCalApply.state)
			val savedApplyRes = mCalApply.lastResult
			assertNotNull(savedApplyRes)

			val apply2 = mCalApply.stopAndApply(rig.skeleton)
			assertSame(apply1, apply2)
			assertSame(savedApplyRes, mCalApply.lastResult)
			assertTrue(apply2.valid)
			assertFalse(mCalApply.lastResult!!.summary.contains("Stand pose not locked"))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testMasterSharkBypassPreservesSavedConfigAndRestoresCleanly(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val savedStraps = buildValidSavedStrapOffsets()
		val savedMounting = mutableListOf(3.5, -2.0, 4.0, -5.5, 6.0, -3.0, 2.5)
		val strapTs = 1_700_000_000_000L
		val mountTs = 1_700_000_001_000L

		IkHeadingConfigManager(cfgPath).save(
			IkHeadingConfig(
				autoHeadingEnabled = true,
				strapAdaptationEnabled = true,
				rigidSpineIkEnabled = true,
				warmStartStraps = true,
				onlineMountingEnabled = true,
				seatedDriftEnabled = true,
				backgroundReferenceEstimatorEnabled = true,
				sharkEnabled = true,
				savedStrapTimestampMs = strapTs,
				savedStrapOffsets = savedStraps,
				savedMountingTimestampMs = mountTs,
				savedMountingOffsetsDeg = savedMounting,
			),
		)

		val rig = buildNineImuRig(cfgPath)
		val mgr = rig.mgr

		try {
			assertTrue(mgr.autoHeading.enabled)
			assertTrue(mgr.analyticalSpine.enabled)
			assertTrue(mgr.onlineMounting.enabled)
			assertTrue(mgr.trackerPositionEstimator.enabled)
			assertTrue(mgr.backgroundReferenceEstimator.enabled)
			assertTrue(mgr.trackerAccelPolarityMonitor.enabled)
			assertTrue(mgr.shouldPauseStockStayAligned())
			assertTrue(mgr.trackerPositionEstimator.warmStarted)
			assertEquals(6.0, mgr.onlineMounting.maxOffsetDeg(), 1e-4)

			// Master SHARK bypass OFF -> all live modules disabled, StayAligned released, YAML prefs & learned offsets preserved
			val offSnap = mgr.updateConfigPatch(sharkEnabled = false)
			assertFalse(offSnap.config.sharkEnabled)
			assertFalse(offSnap.trackerPositionEstimator.enabled)
			assertFalse(mgr.autoHeading.enabled)
			assertFalse(mgr.seatedLyingDrift.enabled)
			assertFalse(mgr.analyticalSpine.enabled)
			assertFalse(mgr.onlineMounting.enabled)
			assertFalse(mgr.trackerPositionEstimator.enabled)
			assertFalse(mgr.backgroundReferenceEstimator.enabled)
			assertFalse(mgr.trackerAccelPolarityMonitor.enabled)
			assertFalse(mgr.shouldPauseStockStayAligned())

			val diskOff = IkHeadingConfigManager(cfgPath).load()
			assertFalse(diskOff.sharkEnabled)
			assertTrue(diskOff.autoHeadingEnabled)
			assertTrue(diskOff.strapAdaptationEnabled)
			assertTrue(diskOff.rigidSpineIkEnabled)
			assertTrue(diskOff.onlineMountingEnabled)
			assertTrue(diskOff.seatedDriftEnabled)
			assertTrue(diskOff.backgroundReferenceEstimatorEnabled)
			assertEquals(strapTs, diskOff.savedStrapTimestampMs)
			assertEquals(savedStraps, diskOff.savedStrapOffsets)
			assertEquals(mountTs, diskOff.savedMountingTimestampMs)
			assertEquals(savedMounting, diskOff.savedMountingOffsetsDeg)

			// Master SHARK bypass ON -> saved toggles and learned offsets restored cleanly
			val onSnap = mgr.updateConfigPatch(sharkEnabled = true)
			assertTrue(onSnap.config.sharkEnabled)
			assertTrue(onSnap.trackerPositionEstimator.enabled)
			assertTrue(onSnap.config.seatedDriftEnabled)
			assertTrue(mgr.autoHeading.enabled)
			assertTrue(mgr.seatedLyingDrift.enabled)
			assertTrue(mgr.analyticalSpine.enabled)
			assertTrue(mgr.onlineMounting.enabled)
			assertTrue(mgr.trackerPositionEstimator.enabled)
			assertTrue(mgr.backgroundReferenceEstimator.enabled)
			assertTrue(mgr.trackerAccelPolarityMonitor.enabled)
			assertTrue(mgr.shouldPauseStockStayAligned())
			assertTrue(mgr.trackerPositionEstimator.warmStarted)
			assertEquals(6.0, mgr.onlineMounting.maxOffsetDeg(), 1e-4)

			val diskOn = IkHeadingConfigManager(cfgPath).load()
			assertTrue(diskOn.sharkEnabled)
			assertEquals(savedStraps, diskOn.savedStrapOffsets)
			assertEquals(savedMounting, diskOn.savedMountingOffsetsDeg)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testResetAllLearnedStateClearsLearnedDataPreservesPrefsAndTrackerIds(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val head = makeHead()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val hip = imus[IkDefaults.IMU_HIP]
		val chest = imus[IkDefaults.IMU_CHEST]

		// Pre-seed anonymized T1 / T2 tracker IDs, learned strap/mounting offsets, and custom user toggles
		val idMap = LinkedHashMap<String, String>()
		val r1 = IkHeadingConfigManager.resolveOrAssignTrackerId("", idMap, HighRateRecorder.buildRawTrackerIdentityKey(hip))
		val r2 = IkHeadingConfigManager.resolveOrAssignTrackerId(r1.salt, idMap, HighRateRecorder.buildRawTrackerIdentityKey(chest))
		assertEquals("T1", r1.id)
		assertEquals("T2", r2.id)
		val expectedSalt = r2.salt
		val expectedMap = LinkedHashMap(idMap)

		val savedStraps = buildValidSavedStrapOffsets()
		val savedMounting = mutableListOf(4.0, -3.0, 2.5, -5.0, 6.0, -2.0, 1.5)
		IkHeadingConfigManager(cfgPath).save(
			IkHeadingConfig(
				seatedDriftEnabled = false,
				sharkEnabled = true,
				savedStrapTimestampMs = 1_700_000_000_000L,
				savedStrapOffsets = savedStraps,
				savedMountingTimestampMs = 1_700_000_001_000L,
				savedMountingOffsetsDeg = savedMounting,
				trackerIdSalt = expectedSalt,
				trackerIdMap = LinkedHashMap(expectedMap),
			),
		)

		val all = listOf(head) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		val rig = TestRig(hpm, skel, head, imus, mgr)

		try {
			assertTrue(mgr.trackerPositionEstimator.warmStarted)
			assertEquals(6.0, mgr.onlineMounting.maxOffsetDeg(), 1e-4)
			assertEquals("T1", mgr.resolveAnonymizedTrackerId(hip))
			assertEquals("T2", mgr.resolveAnonymizedTrackerId(chest))

			// Quarantine and flip polarity on a live tracker
			hip.accelPolarityOp = IkDefaults.RZ_180
			hip.accelPolarityTrusted = false
			assertEquals(IkDefaults.RZ_180, hip.accelPolarityOp)
			assertFalse(hip.accelPolarityTrusted)

			// Seed a prior SOLVED proportions proposal so resetAllLearnedState must clear it
			mgr.proportions.startCapture()
			feedSyntheticProportionsSequence(rig, mgr.proportions, startNowNs = 1_000_000_000L)
			assertTrue(mgr.proportions.stopAndSolve(hpm).ok)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.SOLVED, mgr.proportions.captureState)
			assertNotNull(mgr.proportions.lastProposal)

			val snap = mgr.resetAllLearnedState()

			// Persisted learned offsets and timestamps are cleared on disk
			val diskAfter = IkHeadingConfigManager(cfgPath).load()
			assertTrue(diskAfter.savedStrapOffsets.isEmpty())
			assertEquals(0L, diskAfter.savedStrapTimestampMs)
			assertTrue(diskAfter.savedMountingOffsetsDeg.isEmpty())
			assertEquals(0L, diskAfter.savedMountingTimestampMs)

			// Live tracker accel polarity reset to identity & trusted, live modules reset
			assertEquals(IkDefaults.RZ_IDENTITY, hip.accelPolarityOp)
			assertTrue(hip.accelPolarityTrusted)
			assertFalse(mgr.trackerPositionEstimator.warmStarted)
			assertEquals(0.0, mgr.onlineMounting.maxOffsetDeg(), 1e-9)
			assertNull(mgr.mounting.lastResult)
			assertNull(snap.mounting.lastResult)
			assertEquals(PhysicsProportionsCalibrator.CaptureState.IDLE, mgr.proportions.captureState)
			assertNull(mgr.proportions.lastProposal)
			assertNull(snap.proportions.proposal)

			// User toggles AND anonymized tracker ID salt/map (T1, T2) remain preserved
			assertFalse(diskAfter.seatedDriftEnabled)
			assertTrue(diskAfter.sharkEnabled)
			assertTrue(snap.config.sharkEnabled)
			assertEquals(expectedSalt, diskAfter.trackerIdSalt)
			assertEquals(expectedMap, diskAfter.trackerIdMap)
			assertEquals("T1", mgr.resolveAnonymizedTrackerId(hip))
			assertEquals("T2", mgr.resolveAnonymizedTrackerId(chest))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testBuildSupportSummaryStrictAllowlistZeroPii(@TempDir tempDir: File) {
		val prevServerVer = HighRateRecorder.serverVersion
		HighRateRecorder.serverVersion = "wave25-test-v1"

		val hmdDev = Device(DeviceOrigin.STEAMVR).apply {
			name = "1PASH5D1P17365"
			manufacturer = "Meta"
		}
		val head = makeHead(
			device = hmdDev,
			id = 1,
			name = "1PASH5D1P17365",
			displayName = "Meta Quest Pro (1PASH5D1P17365)",
		)
		val ip = InetAddress.getByName("192.168.1.42")
		val udpDev = UDPDevice(InetSocketAddress(ip, 6969), ip, "AA:BB:CC:DD:EE:FF", BoardType.SLIMEVR_V1_2).apply {
			firmwareVersion = "0.5.3"
			protocolVersion = 22
		}
		val hidDev = HIDDevice(7).apply {
			hardwareIdentifier = "0123456789AB"
			boardType = BoardType.CUSTOM
			firmwareVersion = "0.5.3-dev-20261202-deadbeef"
		}
		val hip = makeBodyImu(
			id = 4,
			pos = TrackerPosition.HIP,
			device = udpDev,
			name = "udp://AA:BB:CC:DD:EE:FF/0",
			displayName = "Tracker 89AB",
			imuType = IMUType.ICM45686,
			trackerNum = 0,
			magStatus = MagnetometerStatus.DISABLED,
		)
		val chest = makeBodyImu(
			id = 5,
			pos = TrackerPosition.CHEST,
			device = hidDev,
			name = "hid:0123456789AB",
			displayName = "C:\\Users\\secretuser\\SlimeVR",
			imuType = IMUType.BNO085,
			trackerNum = 0,
			magStatus = MagnetometerStatus.NOT_SUPPORTED,
		)

		val all = listOf(head, hip, chest)
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)

		try {
			val summary = mgr.buildSupportSummary()

			assertTrue(summary.all { it.code in 0..127 }, "Support summary must be pure ASCII")
			assertTrue(summary.contains("SHARK Support Summary"))
			assertTrue(summary.contains("recorderVersion=SHARK-HRR-v1"))
			assertTrue(summary.contains("hmd=Quest Pro"))
			assertTrue(summary.contains("trackerId=T1"))
			assertTrue(summary.contains("trackerId=T2"))
			assertTrue(summary.contains("fw=0.5.3"))
			assertTrue(summary.contains("fw=Custom"))
			assertTrue(summary.contains("boardClass=Official SlimeVR"))
			assertTrue(summary.contains("boardClass=Custom"))
			assertTrue(summary.contains("settings: "))
			assertTrue(summary.contains("filtering: "))
			assertTrue(summary.contains("warning="))
			assertTrue(summary.contains("status: "))
			assertTrue(summary.contains("filteringWarning="))

			val bannedTokens = listOf(
				"AA:BB:CC:DD:EE:FF",
				"192.168.1.42",
				"1PASH5D1P17365",
				"0123456789AB",
				"Tracker 89AB",
				"89AB",
				"secretuser",
				"C:\\Users",
				"deadbeef",
				"0.5.3-dev",
				"udp://",
				"hid:",
			)
			for (token in bannedTokens) {
				assertFalse(
					summary.contains(token, ignoreCase = true),
					"PII token leaked into buildSupportSummary(): $token\n$summary",
				)
			}

			// Verify newline and non-ASCII bytes in serverVersion are sanitized to printable ASCII on one line
			HighRateRecorder.serverVersion = "wave25-v1\ninjected=1\u00E9"
			val sanitizedSummary = mgr.buildSupportSummary()
			assertTrue(sanitizedSummary.all { it.code in 0..127 }, "Sanitized summary must remain pure ASCII")
			assertTrue(
				sanitizedSummary.contains("serverVersion=wave25-v1_injected=1_ recorderVersion="),
				"Newline and non-ASCII in serverVersion must be sanitized cleanly: $sanitizedSummary",
			)
			assertFalse(
				sanitizedSummary.lines().any { it.startsWith("injected=") },
				"Newline in serverVersion must not inject a separate summary line",
			)
		} finally {
			HighRateRecorder.serverVersion = prevServerVer
			mgr.shutdown()
			if (skel.ikHeadingManager !== mgr) {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	/**
	 * Invariant: IkStatusSnapshotBuilder resolves tracker visual slot ownership structurally
	 * (matching IkDefaults.sensor) while computing per-tracker live connectivity independently.
	 * On 9T HIP RF dropout (TIMED_OUT), HIP reports connected = false without losing its own
	 * learned offset/yaw, WAIST keeps connected = true with its own E1 offset and appliedYawDeg[1]
	 * (no slot-0 leak), and CHEST E8 vertical shift stays unchanged; on 10T dual-chest chestTracker
	 * dropout, CHEST reports connected = false instead of borrowing upperChestTracker; and on 6T
	 * WAIST+CHEST (hipTracker == null), WAIST remains in pelvis slot 0 with chestE8ShiftY == 0.
	 * Tier: Tier 1 (parallel-safe, isolated @TempDir, zero shared mutable state).
	 * Headroom budget: 1 core, < 32 MB RAM.
	 */
	@Test
	fun testStatusSnapshotHipDropoutOn9TDoesNotLeakSlot0IntoWaistAndDualChestDropoutDoesNotBorrowUpperChest(@TempDir tempDir: File) {
		val chestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
		val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()

		fun makeEdgeOffsets(includeE1: Boolean): Array<DoubleArray> = arrayOf(
			doubleArrayOf(0.01, 0.02, -0.05, 0.00, -0.05, -0.05), // E0 HIP->WAIST
			if (includeE1) doubleArrayOf(0.00, -0.11, -0.06, 0.00, -0.08, 0.09) else DoubleArray(0), // E1 WAIST->CHEST
			doubleArrayOf(-0.13, -0.01, -0.055, 0.00, 0.20, 0.055), // E2 HIP->L_TH
			doubleArrayOf(+0.13, -0.01, -0.055, 0.00, 0.20, 0.055), // E3 HIP->R_TH
			doubleArrayOf(0.00, -0.21, 0.055, 0.00, 0.24, 0.035), // E4 L_TH->L_SH
			doubleArrayOf(0.00, -0.21, 0.055, 0.00, 0.24, 0.035), // E5 R_TH->R_SH
			doubleArrayOf(-0.17, 0.02, -0.08, 0.00, 0.14, 0.05), // E6 CHEST->L_UA
			doubleArrayOf(+0.17, 0.02, -0.08, 0.00, 0.14, 0.05), // E7 CHEST->R_UA
			doubleArrayOf(0.00, 0.04, -0.055, 0.00, -0.07, 0.095), // E8 HIP->CHEST
		)

		// Part 1: 9T topology with HIP TIMED_OUT dropout
		val rig9 = buildNineImuRig(tempDir.toPath().resolve("snap_9t.yml"))
		try {
			rig9.skeleton.updateBones()
			rig9.mgr.trackerPositionEstimator.resetCold(rig9.skeleton)
			rig9.mgr.trackerPositionEstimator.seedConvergedStrapsForReplay(
				makeEdgeOffsets(includeE1 = true),
				DoubleArray(9) { 60.0 },
				doubleArrayOf(0.0, 0.0, 0.0),
			)
			rig9.mgr.autoHeading.seedRefEqualizeState(
				doubleArrayOf(12.5, -6.25, 3.75, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5),
				isUprightStart = true,
			)

			val snapOk = rig9.mgr.forceRefreshSnapshot()
			val hipOk = snapOk.trackerVisuals.first { it.bodyPart == "HIP" }
			val waistOk = snapOk.trackerVisuals.first { it.bodyPart == "WAIST" }
			assertTrue(hipOk.connected)
			assertTrue(hipOk.learned)
			assertEquals(12.5, hipOk.appliedYawDeg, 1e-9)
			assertTrue(waistOk.connected)
			assertTrue(waistOk.learned)
			assertEquals(-6.25, waistOk.appliedYawDeg, 1e-9)
			assertEquals(0.11, waistOk.localOffsetMeters[1], 1e-9)

			// Drop HIP tracker: HIP must keep learned offset/yaw with connected=false; WAIST must not borrow slot 0
			rig9.imus[IkDefaults.IMU_HIP].status = TrackerStatus.TIMED_OUT
			val snapHipDrop = rig9.mgr.forceRefreshSnapshot()
			val hipDrop = snapHipDrop.trackerVisuals.first { it.bodyPart == "HIP" }
			val waistDrop = snapHipDrop.trackerVisuals.first { it.bodyPart == "WAIST" }
			assertFalse(hipDrop.connected, "Timed-out HIP must report connected = false")
			assertTrue(hipDrop.learned, "Timed-out HIP must keep its own learned strap flag")
			assertEquals(12.5, hipDrop.appliedYawDeg, 1e-9)
			assertEquals(hipOk.localOffsetMeters[1], hipDrop.localOffsetMeters[1], 1e-9)
			assertTrue(waistDrop.connected, "Online WAIST must remain connected = true during HIP dropout")
			assertTrue(waistDrop.learned, "WAIST must keep its own E1 learned flag during HIP dropout")
			assertEquals(-6.25, waistDrop.appliedYawDeg, 1e-9, "WAIST must keep appliedYawDeg[1] without slot-0 leak")
			assertEquals(waistOk.localOffsetMeters[1], waistDrop.localOffsetMeters[1], 1e-9, "WAIST must keep E1 offset without slot-0 E2/E3 leak")

			// Verify CHEST E8 vertical shift stays unchanged (chestE8ShiftY == 0.5 * lWa) on HIP dropout when E1 is unlearned
			rig9.imus[IkDefaults.IMU_HIP].status = TrackerStatus.OK
			rig9.mgr.trackerPositionEstimator.resetCold(rig9.skeleton)
			rig9.mgr.trackerPositionEstimator.seedConvergedStrapsForReplay(
				makeEdgeOffsets(includeE1 = false),
				DoubleArray(9) { 60.0 },
				doubleArrayOf(0.0, 0.0, 0.0),
			)
			val chestE8Ok = rig9.mgr.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == "CHEST" }
			assertEquals(-chestLen - 0.5 * lWa - (-0.07), chestE8Ok.localOffsetMeters[1], 1e-9)
			rig9.imus[IkDefaults.IMU_HIP].status = TrackerStatus.TIMED_OUT
			val chestE8Drop = rig9.mgr.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == "CHEST" }
			assertEquals(
				chestE8Ok.localOffsetMeters[1],
				chestE8Drop.localOffsetMeters[1],
				1e-9,
				"CHEST E8 shift must not jump by 0.5 * lWa on 9T HIP dropout",
			)
		} finally {
			rig9.shutdown()
		}

		// Part 2: 10T dual-chest dropout (chestTracker TIMED_OUT must not borrow live upperChestTracker)
		val head10 = makeHead()
		val imus10 = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val upperChest10 = makeBodyImu(10, TrackerPosition.UPPER_CHEST)
		val all10 = listOf(head10) + imus10.toList() + listOf(upperChest10)
		val hpm10 = HumanPoseManager(all10, NIKKI_OFFSETS)
		val skel10 = HumanSkeleton(hpm10, all10)
		val mgr10 = IkHeadingManager(skel10, configPath = tempDir.toPath().resolve("snap_10t.yml"), startBackgroundWorker = false)
		try {
			assertNotNull(skel10.chestTracker)
			assertNotNull(skel10.upperChestTracker)
			assertTrue(mgr10.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == "CHEST" }.connected)
			imus10[IkDefaults.IMU_CHEST].status = TrackerStatus.TIMED_OUT
			val chestAfterDrop = mgr10.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == "CHEST" }
			assertFalse(chestAfterDrop.connected, "Dual-chest CHEST dropout must report connected = false instead of borrowing upperChestTracker")
		} finally {
			mgr10.shutdown()
			if (skel10.ikHeadingManager !== mgr10) skel10.ikHeadingManager.shutdown()
		}

		// Part 3: 6T WAIST+CHEST (hipTracker == null) parity
		val head6 = makeHead()
		val waist6 = makeBodyImu(1, TrackerPosition.WAIST)
		val chest6 = makeBodyImu(2, TrackerPosition.CHEST)
		val lul6 = makeBodyImu(3, TrackerPosition.LEFT_UPPER_LEG)
		val rul6 = makeBodyImu(4, TrackerPosition.RIGHT_UPPER_LEG)
		val lll6 = makeBodyImu(5, TrackerPosition.LEFT_LOWER_LEG)
		val rll6 = makeBodyImu(6, TrackerPosition.RIGHT_LOWER_LEG)
		val all6 = listOf(head6, waist6, chest6, lul6, rul6, lll6, rll6)
		val hpm6 = HumanPoseManager(all6, NIKKI_OFFSETS)
		val skel6 = HumanSkeleton(hpm6, all6)
		val mgr6 = IkHeadingManager(skel6, configPath = tempDir.toPath().resolve("snap_6t.yml"), startBackgroundWorker = false)
		try {
			assertNull(skel6.hipTracker)
			assertNotNull(skel6.waistTracker)
			skel6.updateBones()
			mgr6.trackerPositionEstimator.resetCold(skel6)
			val edges6 = makeEdgeOffsets(includeE1 = false)
			edges6[0] = DoubleArray(0)
			edges6[6] = DoubleArray(0)
			edges6[7] = DoubleArray(0)
			mgr6.trackerPositionEstimator.seedConvergedStrapsForReplay(
				edges6,
				DoubleArray(9) { 60.0 },
				doubleArrayOf(0.0, 0.0, 0.0),
			)
			mgr6.autoHeading.seedRefEqualizeState(
				doubleArrayOf(9.25, -4.5, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				isUprightStart = true,
			)
			val snap6 = mgr6.forceRefreshSnapshot()
			val hip6 = snap6.trackerVisuals.first { it.bodyPart == "HIP" }
			val waist6Vis = snap6.trackerVisuals.first { it.bodyPart == "WAIST" }
			val chest6Vis = snap6.trackerVisuals.first { it.bodyPart == "CHEST" }
			assertFalse(hip6.connected)
			assertFalse(hip6.learned)
			assertTrue(waist6Vis.connected)
			assertTrue(waist6Vis.learned)
			assertEquals(9.25, waist6Vis.appliedYawDeg, 1e-9, "6T WAIST+CHEST must read slot-0 appliedYawDeg[0]")
			assertEquals(-(lWa + lHi) - (-0.01), waist6Vis.localOffsetMeters[1], 1e-9, "6T WAIST+CHEST must use pelvis-slot E2/E3 offset")
			assertTrue(chest6Vis.connected)
			assertTrue(chest6Vis.learned)
			assertEquals(-chestLen - (-0.07), chest6Vis.localOffsetMeters[1], 1e-9, "6T WAIST+CHEST CHEST E8 shift must be 0.0")
		} finally {
			mgr6.shutdown()
			if (skel6.ikHeadingManager !== mgr6) skel6.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Invariant: While skeleton.getPauseTracking() is true, preUpdatePose() still advances the
	 * 300 s (MAX_CALIB_DURATION_NS) calibration auto-stop deadline via calibration.tick(nowNs, false),
	 * closes autocalib_* and transitions to SOLVING at 300 s without ingesting any paused frames,
	 * defers committing solved mutations until unpause, and completes cleanly on awaitCalibration().
	 * Tier: Tier 1 (parallel-safe, isolated @TempDir, zero shared mutable state).
	 * Headroom budget: 1 core + 1 bounded CALIB_SOLVER thread, < 32 MB RAM.
	 */
	@Test
	fun testHardFiveMinuteAutoStopDuringPauseTrackingWithoutIngestingPausedFrames(@TempDir tempDir: File) {
		val cfgPath = tempDir.toPath().resolve("pause_autostop_cfg.yml")
		val rig = buildNineImuRig(cfgPath)
		val mgr = rig.mgr
		val rec = rig.skeleton.highRateRecorder

		try {
			val calibDir = File(tempDir, "pause_autocalib")

			// Part A: Proportions calibration auto-stops at 300 s during pauseTracking with 0 paused frames ingested
			val t0 = System.nanoTime() + 10_000_000L
			mgr.handleProportionsAction("start")
			rec.startCalibRecording("proportions", calibDir)
			assertTrue(rec.isCalibRecording)
			for (i in 0 until 5) {
				val tickNs = t0 + i * 20_000_000L
				rig.skeleton.stampSyntheticPackets(tickNs)
				mgr.preUpdatePose(tickNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				assertTrue(rec.capturePostPose(nowNsOverride = tickNs, forceEmit = true))
			}
			assertEquals(PhysicsProportionsCalibrator.CaptureState.CAPTURING, mgr.proportions.captureState)
			val unpausedPropFrames = mgr.proportions.snapshot(rig.hpm).frameCount
			assertEquals(5, unpausedPropFrames, "Expected 5 unpaused Proportions frames before pauseTracking")

			// Enable pauseTracking and feed changing poses up to t0 + 299.999 s
			rig.skeleton.setPauseTracking(true, "unit-test")
			mgr.onPauseTracking()
			assertTrue(rig.skeleton.getPauseTracking())
			for (step in 1..5) {
				val pausedNs = t0 + step * 50_000_000_000L
				rig.head.position = Vector3(0f, (1.65 - 0.12 * step).toFloat(), 0f)
				rig.imus[IkDefaults.IMU_CHEST].setRotation(eulerDegYzx(15.0 * step, -10.0 * step, 0.0))
				rig.skeleton.stampSyntheticPackets(pausedNs)
				mgr.preUpdatePose(pausedNs)
			}
			val justBeforeLimitNs = t0 + 299_999_999_999L
			rig.skeleton.stampSyntheticPackets(justBeforeLimitNs)
			mgr.preUpdatePose(justBeforeLimitNs)
			assertTrue(rec.isCalibRecording, "Calibration recording must stay active before 300 s limit")
			assertEquals(PhysicsProportionsCalibrator.CaptureState.CAPTURING, mgr.proportions.captureState)
			assertEquals(
				unpausedPropFrames,
				mgr.proportions.snapshot(rig.hpm).frameCount,
				"Zero paused frames may be ingested into Proportions while pauseTracking is active",
			)

			// Advance to 300 s while STILL paused -> auto-stop closes autocalib_* and enters SOLVING without committing yet
			val atLimitNs = t0 + 300_000_000_000L
			rig.skeleton.stampSyntheticPackets(atLimitNs)
			mgr.preUpdatePose(atLimitNs)
			assertTrue(rig.skeleton.getPauseTracking())
			assertFalse(rec.isCalibRecording, "300 s auto-stop during pauseTracking must close calibration recording")
			assertEquals(PhysicsProportionsCalibrator.CaptureState.SOLVING, mgr.proportions.captureState)

			// Wait for the background solve to produce a result while still paused,
			// then tick once more to prove pauseTracking deterministically defers commit.
			assertTrue(
				mgr.calibration.awaitActiveSolveJobReadyForTest(),
				"Proportions background solve job must finish before pause-deferral tick",
			)
			mgr.preUpdatePose(atLimitNs + 50_000_000L)
			val pausedPropSnap = mgr.forceRefreshSnapshot()
			assertTrue(pausedPropSnap.proportions.autoStoppedAtLimit)
			assertNotNull(pausedPropSnap.proportions.savedRecordingName)
			assertTrue(pausedPropSnap.proportions.savedRecordingName!!.startsWith("autocalib_proportions_"))
			assertEquals(PhysicsProportionsCalibrator.CaptureState.SOLVING.name, pausedPropSnap.proportions.captureState)

			// Unpause and verify awaitCalibration() publishes cleanly (ERROR since only 5 unpaused frames existed)
			rig.skeleton.setPauseTracking(false, "unit-test")
			mgr.onUnpauseTracking()
			val propDoneSnap = mgr.awaitCalibration()
			assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR, mgr.proportions.captureState)
			assertTrue(propDoneSnap.proportions.autoStoppedAtLimit)
			assertNotNull(propDoneSnap.proportions.savedRecordingPath)
			val propBin = File(propDoneSnap.proportions.savedRecordingPath!!)
			assertTrue(propBin.isFile)
			assertEquals(propBin.length(), propDoneSnap.proportions.savedRecordingBytes)
			assertEquals(HighRateRecorder.HEADER_BYTES + 5L * HighRateRecorder.RECORD_BYTES, propBin.length())

			// Part B: Auto-Mount calibration auto-stops at 300 s during pauseTracking with 0 paused frames ingested
			rig.head.position = Vector3(0f, 1.65f, 0f)
			rig.head.setRotation(Quaternion.IDENTITY)
			for (k in 0 until 9) rig.imus[k].setRotation(Quaternion.IDENTITY)
			mgr.hmdRecenterGuard.reset()

			val t1 = t0 + 301_000_000_000L
			mgr.handleMountingAction("start")
			rec.startCalibRecording("mounting", calibDir)
			assertTrue(mgr.mounting.isActive)
			assertTrue(rec.isCalibRecording)
			for (i in 0 until 6) {
				val tickNs = t1 + i * 20_000_000L
				rig.skeleton.stampSyntheticPackets(tickNs)
				mgr.preUpdatePose(tickNs)
				rig.skeleton.updateBones()
				rec.capturePrePip()
				assertTrue(rec.capturePostPose(nowNsOverride = tickNs, forceEmit = true))
			}
			val mountBeforePause = mgr.mounting.snapshot()
			assertEquals(ContinuousMountingCalibrator.State.STANDING.name, mountBeforePause.state)
			assertTrue(mountBeforePause.elapsedSec > 0.0)

			rig.skeleton.setPauseTracking(true, "unit-test")
			mgr.onPauseTracking()
			for (step in 1..4) {
				val pausedNs = t1 + step * 60_000_000_000L
				rig.head.position = Vector3(0f, 1.05f, 0f)
				for (k in 0 until 9) rig.imus[k].setRotation(eulerDegYzx(0.0, 50.0, 0.0))
				rig.skeleton.stampSyntheticPackets(pausedNs)
				mgr.preUpdatePose(pausedNs)
			}
			val mountBeforeLimitNs = t1 + 299_999_999_999L
			rig.skeleton.stampSyntheticPackets(mountBeforeLimitNs)
			mgr.preUpdatePose(mountBeforeLimitNs)
			assertTrue(rec.isCalibRecording)
			assertTrue(mgr.mounting.isActive)
			val mountStillPaused = mgr.mounting.snapshot()
			assertEquals(ContinuousMountingCalibrator.State.STANDING.name, mountStillPaused.state)
			assertFalse(mountStillPaused.standLocked)
			assertEquals(mountBeforePause.elapsedSec, mountStillPaused.elapsedSec, 1e-9, "Zero paused frames may advance Auto-Mount elapsedSec")
			assertEquals(mountBeforePause.squatPeakDeg, mountStillPaused.squatPeakDeg, 1e-9, "Zero paused frames may update Auto-Mount squatPeakDeg")

			val mountAtLimitNs = t1 + 300_000_000_000L
			rig.skeleton.stampSyntheticPackets(mountAtLimitNs)
			mgr.preUpdatePose(mountAtLimitNs)
			assertFalse(rec.isCalibRecording, "Auto-Mount 300 s auto-stop during pauseTracking must close calibration recording")
			assertEquals(ContinuousMountingCalibrator.State.SOLVING, mgr.mounting.state)
			assertTrue(
				mgr.calibration.awaitActiveSolveJobReadyForTest(),
				"Auto-Mount background solve job must finish before pause-deferral tick",
			)
			mgr.preUpdatePose(mountAtLimitNs + 50_000_000L)
			val pausedMountSnap = mgr.forceRefreshSnapshot()
			assertEquals(ContinuousMountingCalibrator.State.SOLVING.name, pausedMountSnap.mounting.state)
			assertTrue(pausedMountSnap.mounting.autoStoppedAtLimit)
			assertNotNull(pausedMountSnap.mounting.savedRecordingName)
			assertTrue(pausedMountSnap.mounting.savedRecordingName!!.startsWith("autocalib_mounting_"))

			rig.skeleton.setPauseTracking(false, "unit-test")
			mgr.onUnpauseTracking()
			val mountDoneSnap = mgr.awaitCalibration()
			assertFalse(mgr.mounting.isActive)
			assertTrue(mountDoneSnap.mounting.autoStoppedAtLimit)
			assertNotNull(mountDoneSnap.mounting.lastResult)
			assertNotNull(mountDoneSnap.mounting.savedRecordingPath)
			val mountBin = File(mountDoneSnap.mounting.savedRecordingPath!!)
			assertTrue(mountBin.isFile)
			assertEquals(mountBin.length(), mountDoneSnap.mounting.savedRecordingBytes)
			assertEquals(HighRateRecorder.HEADER_BYTES + 6L * HighRateRecorder.RECORD_BYTES, mountBin.length())
		} finally {
			rig.skeleton.setPauseTracking(false, "unit-test-cleanup")
			rig.shutdown()
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.config.FiltersConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator
import dev.slimevr.tracking.processor.ik.SessionShiftDetector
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
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class OvernightUnifiedIntegrationTest {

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

		private fun eulerYzxDeg(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG_TO_RAD).toFloat(),
			(yawDeg * DEG_TO_RAD).toFloat(),
			(rollDeg * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()

		private fun yawQuat(deg: Double): Quaternion = eulerYzxDeg(deg, 0.0, 0.0)

		private fun rotV(q: Quaternion, x: Double, y: Double, z: Double): Vector3 = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))

		private fun makeHeadTracker(): Tracker = Tracker(
			device = null,
			id = 0,
			name = "HEAD",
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
			position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeHandTracker(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = pos.name,
			trackerPosition = pos,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = false,
			allowMounting = false,
			isHmd = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			position = Vector3(0f, 1.0f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeBodyImu(id: Int, pos: TrackerPosition?, allowFilter: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "imu-${pos?.name ?: "unassigned-$id"}",
			trackerPosition = pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			allowReset = true,
			allowMounting = true,
			allowFiltering = allowFilter,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			setRotation(Quaternion.IDENTITY)
		}

		private class MotionSample(
			val n: Int,
			val tSec: DoubleArray,
			val ph: Array<Vector3>,
			val qH: Array<Quaternion>,
			val pLh: Array<Vector3>,
			val pRh: Array<Vector3>,
			val qLh: Array<Quaternion>,
			val qRh: Array<Quaternion>,
			val qRaw: Array<Array<Quaternion>>,
			val aLocal: Array<Array<Vector3>>,
		)

		private fun buildSynthMotion(
			durS: Double = 28.0,
			dt: Double = 0.02,
			turning: Boolean = true,
			mountYaws: DoubleArray = doubleArrayOf(35.0, -70.0, 110.0, -45.0, 80.0, -120.0, 50.0, -90.0, 140.0),
			mountTilts: DoubleArray = doubleArrayOf(4.0, -5.0, 6.0, -4.0, 5.0, -3.0, 4.0, -5.0, 5.0),
			torso3d: Boolean = false,
		): MotionSample {
			val lNeck = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lHead = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lUch = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			val n = (durS / dt).toInt()
			val tSec = DoubleArray(n) { it * dt }
			val ph = Array(n) { Vector3.NULL }
			val qH = Array(n) { Quaternion.IDENTITY }
			val pLh = Array(n) { Vector3.NULL }
			val pRh = Array(n) { Vector3.NULL }
			val qLh = Array(n) { Quaternion.IDENTITY }
			val qRh = Array(n) { Quaternion.IDENTITY }
			val qBone = Array(n) { Array(9) { Quaternion.IDENTITY } }
			val pImu = Array(n) { Array(9) { Vector3.NULL } }

			val mMount = Array(9) { k -> eulerYzxDeg(mountYaws[k], mountTilts[k], -0.4 * mountTilts[k]) }
			val qPsi = Array(9) { k -> yawQuat(if (turning) (k * 29.0 - 90.0) else 0.0) }

			for (i in 0 until n) {
				val t = tSec[i]
				val isStand = t < 6.0
				val isPlantedSquat = t in 6.0..15.0
				val isTurnWalk = turning && t >= 15.0
				val activeT = max(0.0, t - 6.0)
				val walkT = max(0.0, t - 15.0)
				// L5.7 [B1]: gentle continuous physiological breathing/postural micro-sway (~0.03-0.06 deg,
				// < 0.4 mm, < 0.2 deg/s) keeps 0..6 s standing physically live without triggering
				// CalibV34Precond bit-identical ZOH/freeze rejection.
				val swayHipP = 0.04 * sin(2.0 * PI * 0.29 * t) + 0.02 * cos(2.0 * PI * 0.71 * t)
				val swayHipR = 0.03 * cos(2.0 * PI * 0.37 * t) + 0.015 * sin(2.0 * PI * 0.67 * t)
				val swayWaP = 0.05 * sin(2.0 * PI * 0.31 * t + 0.4) + 0.02 * cos(2.0 * PI * 0.73 * t)
				val swayWaR = 0.03 * cos(2.0 * PI * 0.41 * t + 0.2)
				val swayChP = 0.06 * sin(2.0 * PI * 0.27 * t + 0.9) + 0.02 * cos(2.0 * PI * 0.61 * t)
				val swayChR = 0.04 * cos(2.0 * PI * 0.35 * t + 0.7)
				val swayHeadY = 0.05 * sin(2.0 * PI * 0.33 * t + 0.5) + 0.02 * cos(2.0 * PI * 0.69 * t)
				val swayHeadP = 0.04 * cos(2.0 * PI * 0.29 * t + 1.1) + 0.02 * sin(2.0 * PI * 0.63 * t)
				val swayThL = 0.03 * sin(2.0 * PI * 0.43 * t + 0.3) + 0.015 * cos(2.0 * PI * 0.79 * t)
				val swayThR = 0.03 * cos(2.0 * PI * 0.47 * t + 0.8) + 0.015 * sin(2.0 * PI * 0.83 * t)
				val swayShL = 0.025 * sin(2.0 * PI * 0.53 * t + 1.2) + 0.015 * cos(2.0 * PI * 0.89 * t)
				val swayShR = 0.025 * cos(2.0 * PI * 0.59 * t + 0.6) + 0.015 * sin(2.0 * PI * 0.97 * t)
				val swayUaL = 0.05 * sin(2.0 * PI * 0.39 * t + 0.4) + 0.02 * cos(2.0 * PI * 0.77 * t)
				val swayUaR = 0.05 * cos(2.0 * PI * 0.45 * t + 1.0) + 0.02 * sin(2.0 * PI * 0.81 * t)
				val swayElbL = 0.04 * sin(2.0 * PI * 0.51 * t + 0.2)
				val swayElbR = 0.04 * cos(2.0 * PI * 0.57 * t + 0.9)
				val bodyYaw = if (isTurnWalk) {
					110.0 * sin(0.95 * walkT) + 45.0 * sin(1.75 * walkT)
				} else {
					0.0
				}
				val walkX = (if (isTurnWalk) 0.35 * sin(1.7 * walkT) else 0.0) + 0.0003 * sin(2.0 * PI * 0.23 * t)
				val walkZ = (if (isTurnWalk) 0.30 * cos(1.4 * walkT) - 0.30 else 0.0) + 0.0003 * cos(2.0 * PI * 0.29 * t)
				val headYaw = bodyYaw + swayHeadY + if (t in 2.5..6.0) 40.0 * sin(2.0 * PI * (t - 2.5) / 3.5) else 0.0
				val headPitch = swayHeadP + if (t in 2.5..6.0) 18.0 * sin(4.0 * PI * (t - 2.5) / 3.5) else 0.0
				val sq = when {
					isPlantedSquat || (!turning && t >= 6.0) -> 0.5 * (1.0 - cos(2.0 * PI * activeT / 4.5))
					isTurnWalk -> 0.25 * (0.5 - 0.5 * cos(2.0 * PI * 0.4 * walkT))
					else -> 0.0
				}
				val stepPh = if (isTurnWalk) 4.2 * walkT else 0.0
				val rollWave = if (turning && !isStand) sin(2.0 * activeT) else 0.0

				val qHip: Quaternion
				val qWa: Quaternion
				val qCh: Quaternion
				if (torso3d && isTurnWalk) {
					val wRamp = (walkT / 0.6).coerceIn(0.0, 1.0)
					val wEnv = wRamp * wRamp * (3.0 - 2.0 * wRamp)
					val twHip = sin(2.6 * walkT)
					val twWa = sin(2.1 * walkT + 0.8)
					val twCh = cos(2.9 * walkT)
					val rlHip = sin(2.3 * walkT)
					val rlWa = cos(1.9 * walkT)
					val rlCh = sin(2.7 * walkT + 0.6)
					qHip = eulerYzxDeg(
						bodyYaw + 10.0 * wEnv * twHip,
						-18.0 * sq + 12.0 * wEnv * sin(3.1 * walkT) + swayHipP,
						(1.0 - wEnv) * 2.0 * rollWave + 12.0 * wEnv * rlHip + swayHipR,
					)
					qWa = eulerYzxDeg(
						bodyYaw + 28.0 * wEnv * twWa,
						-30.0 * sq + 24.0 * wEnv * sin(2.4 * walkT + 0.7) + swayWaP,
						(1.0 - wEnv) * 3.0 * rollWave + 22.0 * wEnv * rlWa + swayWaR,
					)
					qCh = eulerYzxDeg(
						bodyYaw + 32.0 * wEnv * twWa + 26.0 * wEnv * twCh,
						-40.0 * sq + 28.0 * wEnv * sin(3.3 * walkT + 1.3) + swayChP,
						(1.0 - wEnv) * 4.0 * rollWave + 28.0 * wEnv * rlCh + swayChR,
					)
				} else {
					qHip = eulerYzxDeg(bodyYaw, -18.0 * sq + swayHipP, 2.0 * rollWave + swayHipR)
					qWa = eulerYzxDeg(bodyYaw, -30.0 * sq + swayWaP, 3.0 * rollWave + swayWaR)
					qCh = eulerYzxDeg(bodyYaw, -40.0 * sq + swayChP, 4.0 * rollWave + swayChR)
				}
				val stepL = if (isTurnWalk) 30.0 * max(-0.3, sin(stepPh)) else 0.0
				val stepR = if (isTurnWalk) 30.0 * max(-0.3, -sin(stepPh)) else 0.0
				// v4.1 oracle: add smooth 3D hip/knee yaw and abduction/roll motion during turn/walk so legs
				// are not degenerate near-1-DOF X-hinges (0.015 deg sway) under Rao strap/knee observability gates.
				val legRamp = (walkT / 0.6).coerceIn(0.0, 1.0)
				val legEnv = if (isTurnWalk) legRamp * legRamp * (3.0 - 2.0 * legRamp) else 0.0
				val thYawL = 14.0 * legEnv * sin(2.8 * walkT + 0.4)
				val thYawR = -14.0 * legEnv * sin(2.8 * walkT + 1.5)
				val thRollL = -12.0 * legEnv * (0.5 + 0.5 * sin(2.5 * walkT + 0.2))
				val thRollR = 12.0 * legEnv * (0.5 + 0.5 * sin(2.5 * walkT + 1.3))
				val shYawL = 16.0 * legEnv * cos(3.2 * walkT + 0.6)
				val shYawR = -16.0 * legEnv * cos(3.2 * walkT + 1.7)
				val shRollL = -10.0 * legEnv * sin(2.9 * walkT + 1.0)
				val shRollR = 10.0 * legEnv * sin(2.9 * walkT + 2.1)
				val qThL = eulerYzxDeg(bodyYaw + thYawL, 55.0 * sq + stepL + swayThL, thRollL + 0.5 * swayThL)
				val qThR = eulerYzxDeg(bodyYaw + thYawR, 55.0 * sq + stepR + swayThR, thRollR - 0.5 * swayThR)
				val shStepL = if (isTurnWalk) 34.0 * max(0.0, sin(stepPh + 0.5)) else 0.0
				val shStepR = if (isTurnWalk) 34.0 * max(0.0, -sin(stepPh + 0.5)) else 0.0
				val qShL = eulerYzxDeg(bodyYaw + shYawL, -30.0 * sq - shStepL + swayShL, shRollL + 0.5 * swayShL)
				val qShR = eulerYzxDeg(bodyYaw + shYawR, -30.0 * sq - shStepR + swayShR, shRollR - 0.5 * swayShR)

				val luaP = (if (t >= 6.0) 45.0 * sin(2.1 * activeT) else 0.0) + swayUaL
				val luaR = (if (t >= 6.0) -35.0 * (0.5 + 0.5 * sin(1.5 * activeT)) else -6.0) + 0.5 * swayUaL
				val ruaP = (if (t >= 6.0) 45.0 * cos(2.0 * activeT) else 0.0) + swayUaR
				val ruaR = (if (t >= 6.0) 35.0 * (0.5 + 0.5 * cos(1.4 * activeT)) else 6.0) - 0.5 * swayUaR
				val elbL = (if (t >= 6.0) 85.0 * (0.5 - 0.5 * cos(2.4 * activeT)) else 15.0) + swayElbL
				val elbR = (if (t >= 6.0) 85.0 * (0.5 - 0.5 * sin(2.3 * activeT)) else 15.0) + swayElbR
				val qUaL = eulerYzxDeg(bodyYaw + 10.0 * rollWave, luaP, luaR)
				val qUaR = eulerYzxDeg(bodyYaw - 10.0 * rollWave, ruaP, ruaR)
				val qLaL = eulerYzxDeg(bodyYaw + 10.0 * rollWave, luaP + elbL, luaR)
				val qLaR = eulerYzxDeg(bodyYaw - 10.0 * rollWave, ruaP + elbR, ruaR)
				val qHead = eulerYzxDeg(headYaw, headPitch - 12.0 * sq, 0.5 * swayHeadP)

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

				ph[i] = pNk + rotV(qHead, 0.0, lNeck, -lHead)
				qH[i] = qHead

				val pShL = pNk + rotV(qCh, -0.5 * shW, -shD, 0.0)
				val pShR = pNk + rotV(qCh, 0.5 * shW, -shD, 0.0)
				pLh[i] = pShL + rotV(qUaL, 0.0, -lUa, 0.0) + rotV(qLaL, 0.0, -lLa, 0.0)
				pRh[i] = pShR + rotV(qUaR, 0.0, -lUa, 0.0) + rotV(qLaR, 0.0, -lLa, 0.0)
				qLh[i] = qLaL
				qRh[i] = qLaR

				qBone[i][0] = qHip
				qBone[i][1] = qWa
				qBone[i][2] = qCh
				qBone[i][3] = qThL
				qBone[i][4] = qThR
				qBone[i][5] = qShL
				qBone[i][6] = qShR
				qBone[i][7] = qUaL
				qBone[i][8] = qUaR

				pImu[i][0] = pHpMid + rotV(qHip, 0.0, 0.02, 0.06)
				pImu[i][1] = pWaBot + rotV(qWa, 0.0, 0.5 * lWa, 0.05)
				pImu[i][2] = pChBot + rotV(qCh, 0.0, 0.5 * (lUch + lCh), 0.08)
				pImu[i][3] = pHpL + rotV(qThL, -0.02, -0.21, 0.04)
				pImu[i][4] = pHpR + rotV(qThR, 0.02, -0.21, 0.04)
				pImu[i][5] = (pHpL - sThL) + rotV(qShL, -0.015, -0.25, 0.035)
				pImu[i][6] = (pHpR - rotV(qThR, 0.0, lTh, 0.0)) + rotV(qShR, 0.015, -0.25, 0.035)
				pImu[i][7] = pShL + rotV(qUaL, -0.04, -0.15, -0.02)
				pImu[i][8] = pShR + rotV(qUaR, 0.04, -0.15, -0.02)
			}

			val qRaw = Array(n) { Array(9) { Quaternion.IDENTITY } }
			val aLocal = Array(n) { Array(9) { Vector3.NULL } }
			val invDt2 = (1.0 / (dt * dt)).toFloat()
			for (i in 0 until n) {
				val im = max(0, i - 1)
				val ip = min(n - 1, i + 1)
				for (k in 0 until 9) {
					val qr = (qPsi[k] * qBone[i][k] * mMount[k]).unit()
					qRaw[i][k] = qr
					val aWorld = if (i in 1 until (n - 1)) {
						(pImu[ip][k] - pImu[i][k] * 2f + pImu[im][k]) * invDt2
					} else {
						Vector3.NULL
					}
					val aStartup = qPsi[k].sandwich(aWorld)
					aLocal[i][k] = qr.inv().sandwich(aStartup)
				}
			}
			return MotionSample(n, tSec, ph, qH, pLh, pRh, qLh, qRh, qRaw, aLocal)
		}

		private val SYNTH_28_TURN by lazy { buildSynthMotion(durS = 28.0, dt = 0.02, turning = true) }
		private val SYNTH_28_TURN_TORSO3D by lazy { buildSynthMotion(durS = 28.0, dt = 0.02, turning = true, torso3d = true) }
		private val SYNTH_26_TURN by lazy { buildSynthMotion(durS = 26.0, dt = 0.02, turning = true, torso3d = true) }
		private val SYNTH_24_NO_TURN by lazy { buildSynthMotion(durS = 24.0, dt = 0.02, turning = false) }
		private val SYNTH_22_TURN by lazy { buildSynthMotion(durS = 22.0, dt = 0.02, turning = true) }

		private fun <T> runParallelIndexed(
			count: Int,
			maxThreads: Int = Runtime.getRuntime().availableProcessors().coerceIn(4, 12),
			task: (Int) -> T,
		): List<T> {
			if (count <= 1) return List(count) { task(it) }
			val threads = min(count, maxThreads).coerceAtLeast(1)
			val exec = Executors.newFixedThreadPool(threads)
			var completedNormally = false
			try {
				val futures = ArrayList<Future<T>>(count)
				for (i in 0 until count) {
					futures.add(exec.submit(Callable { task(i) }))
				}
				val out = ArrayList<T>(count)
				for (f in futures) {
					try {
						out.add(f.get())
					} catch (e: ExecutionException) {
						throw (e.cause ?: e)
					}
				}
				completedNormally = true
				return out
			} finally {
				if (completedNormally) {
					exec.shutdown()
				} else {
					exec.shutdownNow()
				}
				exec.awaitTermination(30L, TimeUnit.SECONDS)
			}
		}
	}

	@Test
	fun test1_Track1AndTrack2CoupledOnHumanSkeletonZeroStretchZeroFeedback(@TempDir tmpDir: Path) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = skel.ikHeadingManager

		try {
			mgr.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					seatedDriftEnabled = true,
					strapAdaptationEnabled = true,
					rigidSpineIkEnabled = true,
					onlineMountingEnabled = false,
				),
			)
			skel.resetTrackersFull("test1")

			val strap = mgr.trackerPositionEstimator
			val uNominal = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
				DoubleArray(6).also { strap.copyEdgePrior(e, it) }
			}
			val dt = 0.02
			val dtNs = 20_000_000L
			var nowNs = 1_000_000_000L

			val bones = arrayOf(
				skel.headBone,
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.waistBone,
				skel.hipBone,
				skel.leftUpperLegBone,
				skel.rightUpperLegBone,
				skel.leftLowerLegBone,
				skel.rightLowerLegBone,
			)
			val expectedLens = FloatArray(bones.size) { bones[it].length }
			var maxBoneStretchMm = 0.0

			val bPcbTrue = Array(9) { DoubleArray(3) }
			bPcbTrue[2][1] = 5.0
			bPcbTrue[4][1] = 5.0
			bPcbTrue[4][2] = -5.0

			val driftDeg = DoubleArray(9)
			val gTmp = DoubleArray(3)
			val pImu = Array(9) { Vector3.NULL }
			val pPrev = Array(9) { Vector3.NULL }
			val pNext = Array(9) { Vector3.NULL }
			val qImu = Array(9) { Quaternion.IDENTITY }

			fun sampleCoupledPose(tS: Double, sitBlend: Double, excite: Boolean, outPos: Array<Vector3>, outQ: Array<Quaternion>): Pair<Vector3, Quaternion> {
				val walkYaw = if (excite) 20.0 * sin(1.1 * tS) else 0.0
				val walkX = if (sitBlend < 0.2) 0.25 * sin(1.5 * tS) else 0.0
				val walkZ = if (sitBlend < 0.2) 0.22 * cos(1.3 * tS) else 0.0
				val bend = if (excite) 15.0 * sin(2.3 * tS) else 0.0
				val roll = if (excite) 10.0 * sin(2.9 * tS) else 0.0
				val thSit = 88.0 * sitBlend
				val shSit = -85.0 * sitBlend
				val stepL = if (sitBlend < 0.2) 22.0 * sin(4.0 * tS) else 0.0
				val stepR = if (sitBlend < 0.2) -22.0 * sin(4.0 * tS) else 0.0
				val qHip = eulerYzxDeg(walkYaw, -10.0 * sitBlend + 0.4 * bend, 0.5 * roll)
				val qWa = eulerYzxDeg(walkYaw, -8.0 * sitBlend + 0.7 * bend, 0.7 * roll)
				val qCh = eulerYzxDeg(walkYaw, -5.0 * sitBlend + bend, roll)
				val qThL = eulerYzxDeg(walkYaw, thSit + stepL, 0.3 * roll)
				val qThR = eulerYzxDeg(walkYaw, thSit + stepR, -0.3 * roll)
				val qShL = eulerYzxDeg(walkYaw, shSit - 0.6 * stepL, 0.0)
				val qShR = eulerYzxDeg(walkYaw, shSit - 0.6 * stepR, 0.0)
				val qUaL = eulerYzxDeg(walkYaw, 15.0 * sin(2.5 * tS) * (1.0 - sitBlend), -12.0 - 15.0 * (if (excite) sin(1.9 * tS) else 0.0))
				val qUaR = eulerYzxDeg(walkYaw, 15.0 * cos(2.4 * tS) * (1.0 - sitBlend), 12.0 + 15.0 * (if (excite) cos(1.9 * tS) else 0.0))

				val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
				val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
				val lCh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble() + NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
				val lNk = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
				val lHd = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
				val lTh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
				val lSn = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
				val wHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()

				val pAnk = Vector3(walkX.toFloat(), 0.04f, walkZ.toFloat())
				val pHpL = pAnk + rotV(qShL, 0.0, lSn - 0.04, 0.0) + rotV(qThL, 0.0, lTh, 0.0)
				val pHpMid = pHpL + rotV(qHip, 0.5 * wHip, 0.0, 0.0)
				val pHpR = pHpMid + rotV(qHip, 0.5 * wHip, 0.0, 0.0)
				val pWaBot = pHpMid + rotV(qHip, 0.0, lHi, 0.0)
				val pChBot = pWaBot + rotV(qWa, 0.0, lWa, 0.0)
				val pNk = pChBot + rotV(qCh, 0.0, lCh, 0.0)
				val pHd = pNk + rotV(qCh, 0.0, lNk, -lHd)

				outQ[0] = qHip
				outQ[1] = qWa
				outQ[2] = qCh
				outQ[3] = qThL
				outQ[4] = qThR
				outQ[5] = qShL
				outQ[6] = qShR
				outQ[7] = qUaL
				outQ[8] = qUaR

				outPos[0] = pHpMid + rotV(qHip, uNominal[2][0] + 0.5 * wHip, uNominal[2][1] + lTh * 0.0, uNominal[2][2])
				outPos[1] = pWaBot + rotV(qWa, uNominal[0][3], uNominal[0][4], uNominal[0][5])
				outPos[2] = pChBot + rotV(qCh, uNominal[1][3], uNominal[1][4], uNominal[1][5])
				outPos[3] = pHpL + rotV(qThL, uNominal[2][3], uNominal[2][4], uNominal[2][5])
				outPos[4] = pHpR + rotV(qThR, uNominal[3][3], uNominal[3][4], uNominal[3][5])
				outPos[5] = (pHpL - rotV(qThL, 0.0, lTh, 0.0)) + rotV(qShL, uNominal[4][3], uNominal[4][4], uNominal[4][5])
				outPos[6] = (pHpR - rotV(qThR, 0.0, lTh, 0.0)) + rotV(qShR, uNominal[5][3], uNominal[5][4], uNominal[5][5])
				val pShL = pNk + rotV(qCh, uNominal[6][0], uNominal[6][1], uNominal[6][2])
				val pShR = pNk + rotV(qCh, uNominal[7][0], uNominal[7][1], uNominal[7][2])
				outPos[7] = pShL + rotV(qUaL, uNominal[6][3], uNominal[6][4], uNominal[6][5])
				outPos[8] = pShR + rotV(qUaR, uNominal[7][3], uNominal[7][4], uNominal[7][5])
				return pHd to qCh
			}

			var simT = 0.0
			val qDummy = Array(9) { Quaternion.IDENTITY }
			val invDt2 = (1.0 / (dt * dt)).toFloat()
			val totalSteps = (45 + 120) * 50 // 45s upright excite + 120s sit
			for (step in 0 until totalSteps) {
				simT += dt
				nowNs += dtNs
				val sit = if (simT < 45.0) 0.0 else 1.0
				val excite = simT < 45.0
				sampleCoupledPose(simT - dt, sit, excite, pPrev, qDummy)
				sampleCoupledPose(simT + dt, sit, excite, pNext, qDummy)
				val (pH, qH) = sampleCoupledPose(simT, sit, excite, pImu, qImu)

				headT.position = pH
				headT.setRotation(qH)
				lHandT.position = Vector3(pH.x - 0.25f, pH.y - 0.45f, pH.z)
				rHandT.position = Vector3(pH.x + 0.25f, pH.y - 0.45f, pH.z)

				val expectedRaw = Array(9) { Quaternion.IDENTITY }
				val expectedAcc = Array(9) { Vector3.NULL }
				for (k in 0 until 9) {
					val qk = qImu[k]
					IkMath.computeGpcbFromQuat(
						qk.x.toDouble(),
						qk.y.toDouble(),
						qk.z.toDouble(),
						qk.w.toDouble(),
						gTmp,
					)
					val rateDpm = gTmp[0] * bPcbTrue[k][0] + gTmp[1] * bPcbTrue[k][1] + gTmp[2] * bPcbTrue[k][2]
					driftDeg[k] += (rateDpm / 60.0) * dt
					val qDrifted = (yawQuat(driftDeg[k]) * qImu[k]).unit()
					val aW = (pNext[k] - pImu[k] * 2f + pPrev[k]) * invDt2
					val aLoc = qImu[k].inv().sandwich(aW)
					expectedRaw[k] = qDrifted
					expectedAcc[k] = qDrifted.sandwich(aLoc)
					imus[k].setRotation(qDrifted)
					imus[k].setAcceleration(aLoc)
				}

				all.stampPackets(nowNs)
				skel.updatePose(nowNs)
				if (step % 175 == 0) {
					mgr.autoHeading.runFastObserverCycleOnce(true)
				}

				// Zero upstream feedback invariant: raw rotation and raw accel untouched!
				for (k in 0 until 9) {
					assertEquals(expectedRaw[k].w, imus[k].getRawRotation().w, 1e-6f)
					assertEquals(expectedRaw[k].y, imus[k].getRawRotation().y, 1e-6f)
					assertEquals(expectedAcc[k].x, imus[k].getAcceleration().x, 1e-4f)
				}

				if (step % 100 == 0) {
					for (b in bones.indices) {
						val errMm = abs((bones[b].getTailPosition() - bones[b].getPosition()).len() - expectedLens[b]).toDouble() * 1000.0
						maxBoneStretchMm = max(maxBoneStretchMm, errMm)
					}
				}
			}

			val snap = mgr.forceRefreshSnapshot()
			assertTrue(maxBoneStretchMm < 1e-5, "Expected 0.000000 mm bone stretch, got $maxBoneStretchMm mm")
			assertTrue(snap.seatedDrift.enabled)
			assertTrue(snap.seatedDrift.seatedPostureActive, "Expected seatedPostureActive=true during sit")
			assertTrue(snap.seatedDrift.activeSeatedCount >= 2)
			assertTrue(snap.seatedDrift.appliedSeatedDeg[2] < -4.0, "Expected seated drift comp on CHEST, got ${snap.seatedDrift.appliedSeatedDeg[2]}")
			assertTrue(snap.seatedDrift.appliedSeatedDeg[4] < -4.0, "Expected seated drift comp on R_THIGH, got ${snap.seatedDrift.appliedSeatedDeg[4]}")
			assertFalse(snap.sessionShift.shiftDetected, "Clean coupled run must not trigger false SessionShift")
			assertFalse(snap.liveSwap.active, "Clean coupled run must not trigger false LiveSwap")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun test2_ColdWipeRegressionFixMountingProportionsAndFirstTimeSetupPersistYaml(@TempDir tmpDir: Path) {
		val seq = SYNTH_28_TURN
		// Everyday Auto-Mount gates cold strap locks on dispersion-calibrated Rao observability
		// (strapGamma >= 0.65, minCompGamma >= 0.35), so torso edges require genuine 3D torso twist/roll.
		val seqMount = SYNTH_28_TURN_TORSO3D

		// Run all 6 independent (topology x calibrator) flows in parallel with isolated Trackers/Skeletons/YAML files
		val topoFlags = booleanArrayOf(false, true)
		runParallelIndexed(6) { taskIdx ->
			val is6T = topoFlags[taskIdx / 3]
			val mode = taskIdx % 3
			val slotList = if (is6T) {
				intArrayOf(
					IkDefaults.IMU_HIP,
					IkDefaults.IMU_CHEST,
					IkDefaults.IMU_L_THIGH,
					IkDefaults.IMU_R_THIGH,
					IkDefaults.IMU_L_SHIN,
					IkDefaults.IMU_R_SHIN,
				)
			} else {
				IntArray(9) { it }
			}
			val expectedGreen = if (is6T) 5 else 8

			when (mode) {
				// 2a. Everyday Auto-Mount ("stop")
				0 -> {
					val cfgPath = tmpDir.resolve("cfg_mount_$is6T.yml")
					val headT = makeHeadTracker()
					val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
					val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
					val imus = slotList.map { s -> makeBodyImu(s + 1, POSITIONS_9T[s]) }
					val all = listOf(headT, lHandT, rHandT) + imus
					val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
					try {
						mgr.handleMountingAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seqMount.n) {
							headT.position = seqMount.ph[i]
							headT.setRotation(seqMount.qH[i])
							lHandT.position = seqMount.pLh[i]
							lHandT.setRotation(seqMount.qLh[i])
							rHandT.position = seqMount.pRh[i]
							rHandT.setRotation(seqMount.qRh[i])
							for (j in slotList.indices) {
								val s = slotList[j]
								imus[j].setRotation(seqMount.qRaw[i][s])
								imus[j].setAcceleration(seqMount.aLocal[i][s])
							}
							mgr.feedPackets(all, t0Ns + (seqMount.tSec[i] * 1e9).toLong())
						}
						mgr.handleMountingAction("stop")
						val snap = mgr.awaitCalibration()
						assertTrue(snap.mounting.lastResult?.appliedCount ?: 0 >= expectedGreen)
						assertTrue(mgr.trackerPositionEstimator.isAllGreen(), "Auto-Mount stop must leave all edges GREEN (is6T=$is6T)")
						assertEquals(expectedGreen, mgr.trackerPositionEstimator.nGreenEdges())
					} finally {
						mgr.shutdown()
						skel.ikHeadingManager.shutdown()
					}
					val savedCfg = IkHeadingConfigManager(cfgPath).load()
					assertEquals(expectedGreen, savedCfg.savedStrapOffsets.size, "Auto-Mount stop must persist warm-start offsets to YAML")
				}

				// 2b. Physics Proportions ("apply" with applyMounting = true)
				1 -> {
					val cfgPath = tmpDir.resolve("cfg_prop_$is6T.yml")
					val headT = makeHeadTracker()
					val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
					val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
					val imus = slotList.map { s -> makeBodyImu(s + 1, POSITIONS_9T[s]) }
					val all = listOf(headT, lHandT, rHandT) + imus
					val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
					try {
						mgr.handleProportionsAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seq.n) {
							headT.position = seq.ph[i]
							headT.setRotation(seq.qH[i])
							lHandT.position = seq.pLh[i]
							lHandT.setRotation(seq.qLh[i])
							rHandT.position = seq.pRh[i]
							rHandT.setRotation(seq.qRh[i])
							for (j in slotList.indices) {
								val s = slotList[j]
								imus[j].setRotation(seq.qRaw[i][s])
								imus[j].setAcceleration(seq.aLocal[i][s])
							}
							mgr.feedPackets(all, t0Ns + (seq.tSec[i] * 1e9).toLong())
						}
						mgr.handleProportionsAction("stop")
						val solved = mgr.awaitCalibration()
						assertTrue(
							solved.proportions.proposal?.ok == true,
							"Proportions solve failed (is6T=$is6T): ${solved.proportions.proposal?.message ?: solved.proportions.errorMessage}",
						)
						val applied = mgr.handleProportionsAction("apply", applyMounting = true)
						assertTrue(applied.trackerPositionEstimator.allGreen, "Proportions apply must NOT cold-wipe warm-start (is6T=$is6T)")
						assertEquals(expectedGreen, applied.trackerPositionEstimator.nGreen)
					} finally {
						mgr.shutdown()
						skel.ikHeadingManager.shutdown()
					}
					val savedCfg = IkHeadingConfigManager(cfgPath).load()
					assertEquals(expectedGreen, savedCfg.savedStrapOffsets.size, "Proportions apply must persist warm-start offsets to YAML")
				}

				// 2c. Unified First-Time Setup ("apply" with applyMounting = true) + reload verification
				else -> {
					val cfgPath = tmpDir.resolve("cfg_setup_$is6T.yml")
					val headT = makeHeadTracker()
					val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
					val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
					val imus = slotList.map { s -> makeBodyImu(s + 1, POSITIONS_9T[s]) }
					val all = listOf(headT, lHandT, rHandT) + imus
					val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
					try {
						mgr.handleFirstTimeSetupAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seq.n) {
							headT.position = seq.ph[i]
							headT.setRotation(seq.qH[i])
							lHandT.position = seq.pLh[i]
							lHandT.setRotation(seq.qLh[i])
							rHandT.position = seq.pRh[i]
							rHandT.setRotation(seq.qRh[i])
							for (j in slotList.indices) {
								val s = slotList[j]
								imus[j].setRotation(seq.qRaw[i][s])
								imus[j].setAcceleration(seq.aLocal[i][s])
							}
							mgr.feedPackets(all, t0Ns + (seq.tSec[i] * 1e9).toLong())
						}
						mgr.handleFirstTimeSetupAction("stop")
						val stopSnap = mgr.awaitCalibration()
						assertTrue(stopSnap.firstTimeSetup.summary?.ok == true)
						assertEquals(expectedGreen, stopSnap.firstTimeSetup.summary?.strapWarmStartReadyCount)
						val appSnap = mgr.handleFirstTimeSetupAction("apply", applyMounting = true)
						assertTrue(appSnap.trackerPositionEstimator.allGreen, "FirstTimeSetup apply must keep all edges GREEN (is6T=$is6T)")
						assertEquals(expectedGreen, appSnap.trackerPositionEstimator.nGreen)
					} finally {
						mgr.shutdown()
					}
					val savedCfg = IkHeadingConfigManager(cfgPath).load()
					assertEquals(expectedGreen, savedCfg.savedStrapOffsets.size)

					// Reload into a fresh IkHeadingManager and verify guarded warm-start stays GREEN on reset
					val mgrReload = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
					try {
						assertTrue(mgrReload.trackerPositionEstimator.warmStarted)
						mgrReload.onMountingReset()
						assertTrue(mgrReload.trackerPositionEstimator.isAllGreen())
						assertEquals(expectedGreen, mgrReload.trackerPositionEstimator.nGreenEdges())
					} finally {
						mgrReload.shutdown()
						skel.ikHeadingManager.shutdown()
					}
				}
			}
		}
	}

	@Test
	fun test3_ResetLifecyclePreservesBpcbOnYawAndMountingAndClearsOnFullReset(@TempDir tmpDir: Path) {
		val headT = makeHeadTracker()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)

		try {
			mgr.updateConfigPatch(
				autoHeadingEnabled = true,
				seatedDriftEnabled = true,
				strapAdaptationEnabled = false,
				rigidSpineIkEnabled = false,
				onlineMountingEnabled = false,
			)
			skel.resetTrackersFull("test3")
			mgr.onFullReset()

			// Feed stationary seated CHEST drift (+4.5 dpm) for 180 s so blk5 learns 3D b_pcb cleanly
			val qSitThigh = eulerYzxDeg(0.0, 88.0, 0.0)
			val qSitShin = eulerYzxDeg(0.0, -85.0, 0.0)
			val dt = 0.04
			val dtNs = 40_000_000L
			var nowNs = 2_000_000_000L
			var driftChest = 0.0
			for (step in 0 until (180 * 25)) {
				nowNs += dtNs
				driftChest += (4.5 / 60.0) * dt
				headT.position = Vector3(0f, 1.05f, 0f)
				headT.setRotation(Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val q = when (k) {
						2 -> yawQuat(driftChest)
						3, 4 -> qSitThigh
						5, 6 -> qSitShin
						else -> Quaternion.IDENTITY
					}
					imus[k].setRotation(q)
					imus[k].setAcceleration(Vector3.NULL)
				}
				mgr.feedPackets(all, nowNs)
			}

			val bPcbLearned = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			val normLearned = sqrt(bPcbLearned[0] * bPcbLearned[0] + bPcbLearned[1] * bPcbLearned[1] + bPcbLearned[2] * bPcbLearned[2])
			assertTrue(normLearned > 1.5, "Expected learned ||b_pcb|| > 1.5 dpm on CHEST, got $normLearned")
			assertTrue(mgr.seatedLyingDrift.getTelemetry().learnedAxisCount[2] >= 1)

			// 1. onYawReset preserves b_pcb while clearing applied seated yaw
			mgr.onYawReset()
			val bAfterYaw = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			for (c in 0 until 3) {
				assertEquals(bPcbLearned[c], bAfterYaw[c], 1e-6, "onYawReset must preserve b_pcb[$c]")
			}
			assertEquals(0.0, mgr.autoHeading.getAppliedYawDeg(2), 0.0)
			assertEquals(0.0, mgr.seatedLyingDrift.getTelemetry().appliedSeatedDeg[2], 0.0)

			// 2. onMountingReset preserves b_pcb
			mgr.onMountingReset()
			val bAfterMount = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			for (c in 0 until 3) {
				assertEquals(bPcbLearned[c], bAfterMount[c], 1e-6, "onMountingReset must preserve b_pcb[$c]")
			}

			// 3. onFullReset clears b_pcb back to 0.0 and learnedAxisCount to 0
			mgr.onFullReset()
			val bAfterFull = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			val telFull = mgr.seatedLyingDrift.getTelemetry()
			assertEquals(0, telFull.learnedAxisCount[2])
			for (c in 0 until 3) {
				assertEquals(0.0, bAfterFull[c], 0.0, "onFullReset must wipe b_pcb[$c]")
			}
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test4_HmdRecenterGuardKeepsSeatedPreCompRunningAndTriggersRecenterShift(@TempDir tmpDir: Path) {
		val headT = makeHeadTracker()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)

		try {
			mgr.updateConfigPatch(
				autoHeadingEnabled = true,
				seatedDriftEnabled = true,
				strapAdaptationEnabled = true,
				rigidSpineIkEnabled = false,
				onlineMountingEnabled = false,
			)
			skel.resetTrackersFull("test4")
			mgr.onFullReset()

			val dt = 0.04
			val dtNs = 40_000_000L
			var nowNs = 4_000_000_000L
			val qSitThigh = eulerYzxDeg(0.0, 88.0, 0.0)
			val qSitShin = eulerYzxDeg(0.0, -85.0, 0.0)

			// Seed initial HMD + upright frame so HmdRecenterGuard establishes baseline
			headT.position = Vector3(0f, 1.60f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			repeat(20) { s ->
				nowNs += dtNs
				headT.position = Vector3((0.002 * sin(s * 0.4)).toFloat(), 1.60f, 0f)
				mgr.feedPackets(all, nowNs)
			}

			// Enter seated posture and train blk5 for 45 s so b_pcb > 1.5 dpm
			var driftChest = 0.0
			for (step in 0 until (45 * 25)) {
				nowNs += dtNs
				driftChest += (5.0 / 60.0) * dt
				headT.position = Vector3((0.002 * sin(step * 0.3)).toFloat(), 1.05f, 0f)
				headT.setRotation(Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val q = when (k) {
						2 -> yawQuat(driftChest)
						3, 4 -> qSitThigh
						5, 6 -> qSitShin
						else -> Quaternion.IDENTITY
					}
					imus[k].setRotation(q)
				}
				mgr.feedPackets(all, nowNs)
			}

			val tAccumBeforeOutage = mgr.trackerPositionEstimator.tAccumS
			val swapCountBeforeOutage = mgr.liveSwapMonitor.sampleCount
			val blk5BeforeOutage = mgr.seatedLyingDrift.getTelemetry().blk5AdmittedCount[2]
			val appliedBeforeOutage = mgr.seatedLyingDrift.getTelemetry().appliedSeatedDeg[2]

			// Disconnect HMD -> HmdRecenterGuard enters isStabilizing = true
			headT.status = TrackerStatus.DISCONNECTED
			for (step in 0 until (20 * 25)) {
				nowNs += dtNs
				driftChest += (5.0 / 60.0) * dt
				for (k in 0 until 9) {
					val q = when (k) {
						2 -> yawQuat(driftChest)
						3, 4 -> qSitThigh
						5, 6 -> qSitShin
						else -> Quaternion.IDENTITY
					}
					imus[k].setRotation(q)
				}
				mgr.feedPackets(all, nowNs)
			}

			assertTrue(mgr.hmdRecenterGuard.isStabilizing, "HMD disconnect must hold isStabilizing = true")
			assertEquals(tAccumBeforeOutage, mgr.trackerPositionEstimator.tAccumS, 1e-9, "SVF4 must pause during isStabilizing")
			assertTrue(swapCountBeforeOutage > 0)
			assertEquals(0, mgr.liveSwapMonitor.sampleCount, "An HMD outage invalidates swap history and must not admit new samples")

			val telDuringOutage = mgr.seatedLyingDrift.getTelemetry()
			assertTrue(
				telDuringOutage.blk5AdmittedCount[2] > blk5BeforeOutage,
				"blk5 must continue admitting HMD-independently during outage (${telDuringOutage.blk5AdmittedCount[2]} vs $blk5BeforeOutage)",
			)
			assertTrue(
				telDuringOutage.appliedSeatedDeg[2] < appliedBeforeOutage - 0.5,
				"Seated pre-compensation must keep advancing during HMD outage (${telDuringOutage.appliedSeatedDeg[2]} vs $appliedBeforeOutage)",
			)

			// Reconnect cleanly, wait 0.40s debounce, then execute a clean RECENTER_SHIFT (+50 deg HMD yaw jump)
			headT.status = TrackerStatus.OK
			headT.position = Vector3(0f, 1.60f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			for (k in 0 until 9) {
				imus[k].setRotation(Quaternion.IDENTITY)
			}
			repeat(20) { s ->
				nowNs += dtNs
				headT.position = Vector3((0.002 * sin((s + 1) * 0.5)).toFloat(), 1.60f, 0f)
				mgr.feedPackets(all, nowNs)
			}
			assertFalse(mgr.hmdRecenterGuard.isStabilizing, "Guard must release after debounce")

			// Clean recenter jump > 15 deg while IMUs are still -> STALL_HOLD on cut, commits at >= 90 ms
			val bPcbBeforeRecenter = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			headT.setRotation(yawQuat(50.0))
			nowNs += dtNs
			mgr.feedPackets(all, nowNs)
			assertEquals(HmdRecenterGuard.Event.STALL_HOLD, mgr.hmdRecenterGuard.lastEvent)

			var committed = false
			repeat(4) { s ->
				nowNs += dtNs
				headT.position = Vector3((0.0005 * sin((s + 1) * 1.1)).toFloat(), 1.60f, 0f)
				mgr.feedPackets(all, nowNs)
				if (mgr.hmdRecenterGuard.lastEvent == HmdRecenterGuard.Event.RECENTER_SHIFT) {
					committed = true
				}
			}
			assertTrue(committed, "RECENTER_SHIFT must commit after 90 ms settlement")
			val bPcbAfterRecenter = mgr.seatedLyingDrift.getEstimatedBpcb(2)
			for (c in 0 until 3) {
				assertEquals(bPcbBeforeRecenter[c], bPcbAfterRecenter[c], 1e-6, "RECENTER_SHIFT must preserve b_pcb[$c]")
			}
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test5_FirstTimeSetupUnassignedAutoIdAndSwapsTrueVsFalse(@TempDir tmpDir: Path) {
		// Pre-initialize shared immutable synthetic fixtures before parallel fan-out
		val seq26 = SYNTH_26_TURN
		val seq24 = SYNTH_24_NO_TURN
		val seq28 = SYNTH_28_TURN_TORSO3D

		runParallelIndexed(3) { partIdx ->
			when (partIdx) {
				// Part A: 7 unassigned IMUs with turning + squats -> auto-assigns all 7 + 6/6 GREEN straps
				0 -> {
					val slots7 = intArrayOf(0, 1, 2, 3, 4, 5, 6)
					val headT = makeHeadTracker()
					val imus = Array(7) { idx -> makeBodyImu(idx + 1, pos = null) }
					val all = listOf(headT) + imus.toList()
					val hpm = HumanPoseManager(all)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("setup_7_unassigned.yml"), startBackgroundWorker = false)
					try {
						mgr.handleFirstTimeSetupAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seq26.n) {
							headT.position = seq26.ph[i]
							headT.setRotation(seq26.qH[i])
							for (j in slots7.indices) {
								val s = slots7[j]
								imus[j].setRotation(seq26.qRaw[i][s])
								imus[j].setAcceleration(seq26.aLocal[i][s])
							}
							mgr.feedPackets(all, t0Ns + (seq26.tSec[i] * 1e9).toLong())
						}
						mgr.handleFirstTimeSetupAction("stop")
						val stopSnap = mgr.awaitCalibration()
						assertNotNull(stopSnap.firstTimeSetup.summary, "Setup failed: ${stopSnap.firstTimeSetup.errorMessage}")
						val sum = stopSnap.firstTimeSetup.summary!!
						assertTrue(sum.ok, "Setup failed: ${stopSnap.firstTimeSetup.errorMessage} | ${sum.message}")
						assertEquals(7, stopSnap.firstTimeSetup.unassignedImuCount)
						assertEquals(7, sum.unassignedDetectedCount)
						assertEquals("HIP", sum.unassignedMappings[0].predictedRole)
						assertEquals(0, sum.unassignedMappings[0].predictedRoleIndex)
						assertTrue(sum.lrConfident)
						assertTrue(sum.defaultApplySwaps)
						assertEquals(6, sum.strapWarmStartReadyCount)
						assertEquals(6, sum.strapWarmStartTotalCount)

						val appSnap = mgr.handleFirstTimeSetupAction("apply", applyMounting = true)
						assertEquals("IDLE", appSnap.firstTimeSetup.state)
						assertSame(imus[0], skel.hipTracker)
						assertSame(imus[1], skel.waistTracker)
						assertSame(imus[2], skel.chestTracker)
						assertSame(imus[3], skel.leftUpperLegTracker)
						assertSame(imus[4], skel.rightUpperLegTracker)
						assertSame(imus[5], skel.leftLowerLegTracker)
						assertSame(imus[6], skel.rightLowerLegTracker)
						assertTrue(appSnap.trackerPositionEstimator.allGreen)
						assertEquals(6, appSnap.trackerPositionEstimator.nGreen)
						for (imu in imus) assertFalse(imu.needReset)
					} finally {
						mgr.shutdown()
						skel.ikHeadingManager.shutdown()
					}
				}

				// Part B: 7 unassigned IMUs squats-only (turning = false, lrObservable = false, margin = 0.0)
				// L5.7: Python v3.4 R5 Auto-ID enforces honest all-or-nothing blind identification
				// (CalibV34Pipeline.kt:104) and aborts rather than guessing unexcited blind legs.
				1 -> {
					val headT = makeHeadTracker()
					val imus = Array(7) { idx -> makeBodyImu(idx + 1, pos = null) }
					val all = listOf(headT) + imus.toList()
					val hpm = HumanPoseManager(all)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("setup_7_squat_only.yml"), startBackgroundWorker = false)
					try {
						mgr.handleFirstTimeSetupAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seq24.n) {
							headT.position = seq24.ph[i]
							headT.setRotation(seq24.qH[i])
							for (j in 0 until 7) {
								imus[j].setRotation(seq24.qRaw[i][j])
								imus[j].setAcceleration(seq24.aLocal[i][j])
							}
							mgr.feedPackets(all, t0Ns + (seq24.tSec[i] * 1e9).toLong())
						}
						mgr.handleFirstTimeSetupAction("stop")
						val stopSnap = mgr.awaitCalibration()
						assertEquals("ERROR", stopSnap.firstTimeSetup.state, "Unexcited blind legs must abort honestly")
						assertNull(stopSnap.firstTimeSetup.summary, "Aborted blind setup must not emit a valid summary")
						assertTrue(!stopSnap.firstTimeSetup.errorMessage.isNullOrBlank(), "Aborted blind setup must explain failure")

						mgr.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = null)
						assertNull(skel.hipTracker)
						assertNull(skel.waistTracker)
						assertNull(skel.chestTracker)
						assertNull(skel.leftUpperLegTracker)
						assertNull(skel.rightUpperLegTracker)
						assertNull(skel.leftLowerLegTracker)
						assertNull(skel.rightLowerLegTracker)
					} finally {
						mgr.shutdown()
						skel.ikHeadingManager.shutdown()
					}
				}

				// Part C: 9 assigned IMUs with L_THIGH <-> R_THIGH swapped: applySwaps=false vs applySwaps=true
				else -> {
					val headT = makeHeadTracker()
					val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
					val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
					// Tracker 3 has physical slot 3 motion but is wrongly assigned to RIGHT_UPPER_LEG, tracker 4 vice versa!
					val assignedPos = POSITIONS_9T.copyOf()
					assignedPos[3] = TrackerPosition.RIGHT_UPPER_LEG
					assignedPos[4] = TrackerPosition.LEFT_UPPER_LEG
					val imus = Array(9) { idx -> makeBodyImu(idx + 1, assignedPos[idx]) }
					val all = listOf(headT, lHandT, rHandT) + imus.toList()
					val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
					val skel = HumanSkeleton(hpm, all)
					skel.highRateRecorder.fallbackTrackersOverride = all
					val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("setup_9_swapped.yml"), startBackgroundWorker = false)
					try {
						// First pass: applySwaps = false keeps original (swapped) assignment
						mgr.handleFirstTimeSetupAction("start")
						val t0Ns = System.nanoTime()
						for (i in 0 until seq28.n) {
							headT.position = seq28.ph[i]
							headT.setRotation(seq28.qH[i])
							lHandT.position = seq28.pLh[i]
							lHandT.setRotation(seq28.qLh[i])
							rHandT.position = seq28.pRh[i]
							rHandT.setRotation(seq28.qRh[i])
							for (k in 0 until 9) {
								imus[k].setRotation(seq28.qRaw[i][k])
								imus[k].setAcceleration(seq28.aLocal[i][k])
							}
							mgr.feedPackets(all, t0Ns + (seq28.tSec[i] * 1e9).toLong())
						}
						mgr.handleFirstTimeSetupAction("stop")
						val stop1 = mgr.awaitCalibration()
						val sum1 = stop1.firstTimeSetup.summary!!
						assertTrue(sum1.ok)
						assertTrue(sum1.swapDetected)
						assertTrue(sum1.lrConfident)
						assertTrue(sum1.defaultApplySwaps)
						assertTrue(sum1.swapCandidates.any { it.label == "L_TH<->R_TH" })

						mgr.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = false)
						assertSame(imus[4], skel.leftUpperLegTracker, "applySwaps=false must preserve existing tracker positions")
						assertSame(imus[3], skel.rightUpperLegTracker)

						// Second pass: applySwaps = true swaps them back to true legs, re-solves mounting + 8/8 GREEN straps!
						mgr.handleFirstTimeSetupAction("start")
						val t1Ns = t0Ns + 30_000_000_000L
						for (i in 0 until seq28.n) {
							headT.position = seq28.ph[i]
							headT.setRotation(seq28.qH[i])
							lHandT.position = seq28.pLh[i]
							lHandT.setRotation(seq28.qLh[i])
							rHandT.position = seq28.pRh[i]
							rHandT.setRotation(seq28.qRh[i])
							for (k in 0 until 9) {
								imus[k].setRotation(seq28.qRaw[i][k])
								imus[k].setAcceleration(seq28.aLocal[i][k])
							}
							mgr.feedPackets(all, t1Ns + (seq28.tSec[i] * 1e9).toLong())
						}
						mgr.handleFirstTimeSetupAction("stop")
						val stop2 = mgr.awaitCalibration()
						assertEquals("SOLVED", stop2.firstTimeSetup.state, stop2.firstTimeSetup.errorMessage)
						assertTrue(stop2.firstTimeSetup.summary!!.swapDetected, "Second capture must identify the thigh swap, got ${stop2.firstTimeSetup.summary}")
						val appTrue = mgr.handleFirstTimeSetupAction("apply", applyMounting = true, applySwaps = true)
						assertSame(imus[3], skel.leftUpperLegTracker, "applySwaps=true must fix swapped L_THIGH tracker")
						assertSame(imus[4], skel.rightUpperLegTracker, "applySwaps=true must fix swapped R_THIGH tracker")
						assertEquals(TrackerPosition.LEFT_UPPER_LEG, imus[3].trackerPosition)
						assertEquals(TrackerPosition.RIGHT_UPPER_LEG, imus[4].trackerPosition)
						assertTrue(appTrue.trackerPositionEstimator.allGreen, "Re-solved 9T straps must start at 8/8 GREEN")
						assertEquals(8, appTrue.trackerPositionEstimator.nGreen)
					} finally {
						mgr.shutdown()
						skel.ikHeadingManager.shutdown()
					}
				}
			}
		}
	}

	@Test
	fun test6_SessionShiftLiveSwapAlertsDismissFixAndFilteringWarning(@TempDir tmpDir: Path) {
		val headT = makeHeadTracker()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx], allowFilter = true) }
		val all = listOf(headT) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("alerts_test.yml"), startBackgroundWorker = false)

		try {
			// 1. Fresh FiltersConfig defaults to OFF (none / 0.0f) and filteringWarning toggles cleanly when prediction is enabled
			val defaultFilterCfg = FiltersConfig()
			assertEquals("none", defaultFilterCfg.type)
			assertEquals(0.0f, defaultFilterCfg.amount)
			assertFalse(mgr.forceRefreshSnapshot().filteringWarning)
			imus[2].filteringHandler.readFilteringConfig(defaultFilterCfg, Quaternion.IDENTITY)
			assertFalse(mgr.forceRefreshSnapshot().filteringWarning)
			imus[2].filteringHandler.readFilteringConfig(
				FiltersConfig().apply {
					type = "prediction"
					amount = 0.2f
				},
				Quaternion.IDENTITY,
			)
			assertTrue(mgr.forceRefreshSnapshot().filteringWarning)
			imus[2].filteringHandler.readFilteringConfig(FiltersConfig().apply { type = "none" }, Quaternion.IDENTITY)
			assertFalse(mgr.forceRefreshSnapshot().filteringWarning)

			// 2. SessionShiftDetector alert & dismiss via preUpdatePose
			val qTwist26 = yawQuat(26.0)
			val baseNs = 5_000_000_000L
			var posZ = 0.0
			for (step in 0 until 1400) {
				val t = step * 0.02
				val nowNs = baseNs + step * 20_000_000L
				val isWalk = t >= 4.0
				if (isWalk) posZ -= 0.65 * 0.02
				val phase = 2.0 * PI * 1.45 * max(0.0, t - 4.0)
				headT.position = Vector3(0f, 1.65f, posZ.toFloat())
				headT.setRotation(Quaternion.IDENTITY)
				imus[0].setRotation(Quaternion.IDENTITY)
				imus[1].setRotation(Quaternion.IDENTITY)
				imus[2].setRotation(qTwist26)
				imus[3].setRotation(eulerYzxDeg(0.0, if (isWalk) 28.0 * sin(phase) else 0.0, 0.0))
				imus[4].setRotation(eulerYzxDeg(0.0, if (isWalk) 28.0 * sin(phase + PI) else 0.0, 0.0))
				imus[5].setRotation(eulerYzxDeg(0.0, if (isWalk) -35.0 * sin(phase) else 0.0, 0.0))
				imus[6].setRotation(eulerYzxDeg(0.0, if (isWalk) -35.0 * sin(phase + PI) else 0.0, 0.0))
				mgr.feedPackets(all, nowNs)
			}
			val shiftSnap = mgr.forceRefreshSnapshot()
			assertTrue(shiftSnap.sessionShift.shiftDetected, "Expected SessionShiftDetector to trigger on +26 deg CHEST twist")
			assertTrue(
				shiftSnap.sessionShift.dominantCue == SessionShiftDetector.CUE_TOR_WALK ||
					shiftSnap.sessionShift.dominantCue == SessionShiftDetector.CUE_INTER_TOR,
			)
			val dismissedShiftSnap = mgr.dismissShiftAlert()
			assertTrue(dismissedShiftSnap.sessionShift.dismissed)
			assertFalse(dismissedShiftSnap.sessionShift.shiftDetected)

			// 3. LiveSwapMonitor alert -> dismiss -> reset -> re-detect -> applyLiveSwapFix
			// Swap L_THIGH and R_THIGH physically on skeleton
			imus[3].trackerPosition = TrackerPosition.RIGHT_UPPER_LEG
			imus[4].trackerPosition = TrackerPosition.LEFT_UPPER_LEG
			skel.setTrackersFromList(all)
			for (imu in imus) imu.needReset = false
			mgr.onMountingReset()

			val seq = SYNTH_26_TURN
			val tSwapNs = 50_000_000_000L
			for (i in 0 until seq.n) {
				headT.position = seq.ph[i]
				headT.setRotation(seq.qH[i])
				for (k in 0 until 9) {
					imus[k].setRotation(seq.qRaw[i][k])
					imus[k].setAcceleration(seq.aLocal[i][k])
				}
				mgr.feedPackets(all, tSwapNs + (seq.tSec[i] * 1e9).toLong())
			}

			val swapSnap = mgr.forceRefreshSnapshot()
			assertTrue(swapSnap.liveSwap.active, "Expected LiveSwapMonitor to trigger on swapped thighs")
			assertEquals("L_TH<->R_TH", swapSnap.liveSwap.primaryLabel)
			assertEquals(IkDefaults.IMU_L_THIGH, swapSnap.liveSwap.roleA)
			assertEquals(IkDefaults.IMU_R_THIGH, swapSnap.liveSwap.roleB)
			assertTrue(swapSnap.liveSwap.snrLr >= 15.0)

			val dismissSwapSnap = mgr.dismissSwapAlert()
			assertFalse(dismissSwapSnap.liveSwap.active)
			assertTrue(dismissSwapSnap.liveSwap.dismissed)

			// Reset and re-trigger, then call applyLiveSwapFix()
			mgr.onMountingReset()
			val tFixNs = 100_000_000_000L
			for (i in 0 until seq.n) {
				headT.position = seq.ph[i]
				headT.setRotation(seq.qH[i])
				for (k in 0 until 9) {
					imus[k].setRotation(seq.qRaw[i][k])
					imus[k].setAcceleration(seq.aLocal[i][k])
				}
				mgr.feedPackets(all, tFixNs + (seq.tSec[i] * 1e9).toLong())
			}
			assertTrue(mgr.evaluateLiveAlertsNow().liveSwap.active)
			val fixedSnap = mgr.applyLiveSwapFix()
			assertFalse(fixedSnap.liveSwap.active)
			assertEquals(mgr.autoHeading.currentRc, mgr.backgroundReferenceEstimator.currentRc)
			assertEquals(mgr.trackerPositionEstimator.currentMountEpoch, mgr.backgroundReferenceEstimator.getCurrentMountEpoch())
			val afterSwap = mgr.autoHeading.currentRc
			mgr.feedPackets(all, tFixNs + 26_000_000_000L)
			assertEquals(afterSwap, mgr.autoHeading.currentRc, "The next frame must not repeat the swap reset")
			assertSame(imus[3], skel.leftUpperLegTracker, "applyLiveSwapFix must restore imus[3] to LEFT_UPPER_LEG")
			assertSame(imus[4], skel.rightUpperLegTracker, "applyLiveSwapFix must restore imus[4] to RIGHT_UPPER_LEG")
			assertEquals(TrackerPosition.LEFT_UPPER_LEG, imus[3].trackerPosition)
			assertEquals(TrackerPosition.RIGHT_UPPER_LEG, imus[4].trackerPosition)
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test7_Phase2BufferCleanupNoOpConfigAndClearMountingReset(@TempDir tmpDir: Path) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all

		// 1. Clean 9T FirstTimeSetup (0 unassigned, 0 swaps) releases SoA buffers immediately on stop while apply still succeeds
		val seq = SYNTH_22_TURN
		val mgr = skel.ikHeadingManager
		val mgrIso = IkHeadingManager(skel, configPath = tmpDir.resolve("iso_cleanup.yml"), startBackgroundWorker = false)
		try {
			mgr.handleFirstTimeSetupAction("start")
			val t0Ns = System.nanoTime()
			for (i in 0 until seq.n) {
				headT.position = seq.ph[i]
				headT.setRotation(seq.qH[i])
				lHandT.position = seq.pLh[i]
				lHandT.setRotation(seq.qLh[i])
				rHandT.position = seq.pRh[i]
				rHandT.setRotation(seq.qRh[i])
				for (k in 0 until 9) {
					imus[k].setRotation(seq.qRaw[i][k])
					imus[k].setAcceleration(seq.aLocal[i][k])
				}
				mgr.feedPackets(all, t0Ns + (seq.tSec[i] * 1e9).toLong())
			}
			mgr.handleFirstTimeSetupAction("stop")
			val stopSnap = mgr.awaitCalibration()
			assertTrue(stopSnap.firstTimeSetup.summary?.ok == true)
			assertTrue(stopSnap.firstTimeSetup.elapsedSec > 0.0)
			assertEquals("SOLVED", stopSnap.firstTimeSetup.state)
			assertEquals(
				0,
				mgr.firstTimeSetup.snapshot(skel).frameCount,
				"Clean 9T setup with no swaps must free SoA capture buffers immediately on stop",
			)

			// Switching to proportions calibration when firstTimeSetup is SOLVED cancels firstTimeSetup back to IDLE
			mgr.handleProportionsAction("start")
			assertTrue(mgr.firstTimeSetup.captureState.name == "IDLE", "Starting proportions while setup is SOLVED must cancel setup to IDLE")
			mgr.handleProportionsAction("cancel")

			// No-op AutoHeading config patch must not wipe state
			val ahSnapBefore = mgr.autoHeading.refreshSnapshot()
			assertTrue(ahSnapBefore.enabled)
			val updatedSnap = mgr.updateConfigPatch(proportionsPromptDismissed = true)
			assertTrue(updatedSnap.config.proportionsPromptDismissed)
			assertTrue(mgr.autoHeading.enabled)
			assertEquals(ahSnapBefore.state, updatedSnap.autoHeading.state)

			// clearTrackersMounting on HumanSkeleton resets IK liveSwap/strap/mounting/shift state
			mgr.trackerPositionEstimator.onMountingOrFullReset(skel)
			val now = t0Ns + 30_000_000_000L
			all.stampPackets(now)
			mgr.liveSwapMonitor.ingestFromSkeleton(skel, now)
			assertEquals(1, mgr.liveSwapMonitor.sampleCount)
			skel.clearTrackersMounting("phase2-clear-mounting-test")
			assertEquals(0, mgr.liveSwapMonitor.sampleCount, "clearTrackersMounting must reset LiveSwapMonitor via ikHeadingManager")
			assertEquals(0.0, mgr.onlineMounting.acceptedSec, 1e-12)
			assertFalse(mgr.sessionShiftDetector.evaluated)

			// Switching out of active CAPTURING FirstTimeSetup via proportions start cleans up buffers to IDLE
			mgrIso.handleFirstTimeSetupAction("start")
			assertFalse(mgrIso.firstTimeSetup.captureState.name == "IDLE")
			mgrIso.handleProportionsAction("start")
			assertTrue(mgrIso.firstTimeSetup.captureState.name == "IDLE")
			assertEquals(0, mgrIso.firstTimeSetup.snapshot(skel).frameCount)
			mgrIso.handleProportionsAction("cancel")
		} finally {
			mgrIso.shutdown()
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test8_PreMergeFixes_ChestTrackerBoneAndApplyMountingFalse(@TempDir tmpDir: Path) {
		// 1. 8T+ (UPPER_CHEST + CHEST): AnalyticalSmoothSpine must preserve chestTrackerBone (= upperChestTracker)
		run {
			val head = makeHeadTracker()
			val hip = makeBodyImu(1, TrackerPosition.HIP)
			val waist = makeBodyImu(2, TrackerPosition.WAIST)
			val chest = makeBodyImu(3, TrackerPosition.CHEST)
			val upperChest = makeBodyImu(4, TrackerPosition.UPPER_CHEST)
			val lTh = makeBodyImu(5, TrackerPosition.LEFT_UPPER_LEG)
			val rTh = makeBodyImu(6, TrackerPosition.RIGHT_UPPER_LEG)
			val lSh = makeBodyImu(7, TrackerPosition.LEFT_LOWER_LEG)
			val rSh = makeBodyImu(8, TrackerPosition.RIGHT_LOWER_LEG)
			val all = listOf(head, hip, waist, chest, upperChest, lTh, rTh, lSh, rSh)
			val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
			val skel = HumanSkeleton(hpm, all)
			try {
				skel.legTweaks.enabled = false
				skel.analyticalSpine.enabled = true
				val qHead = eulerYzxDeg(0.0, -48.0, 0.0)
				val qChest = eulerYzxDeg(0.0, -38.0, 0.0)
				val qUpper = eulerYzxDeg(12.0, -14.0, 18.0)
				val qWaist = eulerYzxDeg(0.0, -18.0, 0.0)
				head.position = Vector3(0f, 1.50f, -0.15f)
				head.setRotation(qHead)
				chest.setRotation(qChest)
				upperChest.setRotation(qUpper)
				waist.setRotation(qWaist)
				val t0Ns = 10_000_000_000L
				for (step in 0 until 25) {
					val now = t0Ns + step * 5_000_000L
					all.stampPackets(now)
					skel.updatePose(now)
				}
				assertTrue(skel.analyticalSpine.isActive, "AnalyticalSmoothSpine must engage during crouched forward lean")
				val chChangeDeg = IkMath.quatAngleDeg(skel.chestBone.getLocalRotation(), qChest)
				assertTrue(chChangeDeg > 0.2, "chestBone should be smoothed when active (delta=$chChangeDeg deg)")
				val upperErrDeg = IkMath.quatAngleDeg(skel.upperChestBone.getLocalRotation(), qUpper)
				val trackerBoneErrDeg = IkMath.quatAngleDeg(skel.chestTrackerBone.getLocalRotation(), qUpper)
				assertTrue(upperErrDeg < 1e-4, "upperChestBone must preserve dedicated upperChestTracker (err=$upperErrDeg)")
				assertTrue(trackerBoneErrDeg < 1e-4, "chestTrackerBone must preserve dedicated upperChestTracker (err=$trackerBoneErrDeg)")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 2. applyMounting = false in Proportions and FirstTimeSetup must NOT load warmStart solved in the unapplied mount frame
		val seq = SYNTH_22_TURN
		val sentinelOffsets = mapOf(
			"HIP->WAIST" to listOf(0.0, 0.11, 0.0, 0.0, -0.11, 0.0),
			"WAIST->CHEST" to listOf(0.0, 0.14, 0.0, 0.0, -0.14, 0.0),
			"HIP->L_TH" to listOf(-0.12, -0.05, 0.0, 0.0, 0.21, 0.0),
			"HIP->R_TH" to listOf(0.12, -0.05, 0.0, 0.0, 0.21, 0.0),
			"L_TH->L_SH" to listOf(0.0, -0.21, 0.0, 0.0, 0.25, 0.0),
			"R_TH->R_SH" to listOf(0.0, -0.21, 0.0, 0.0, 0.25, 0.0),
			"CH->L_UA" to listOf(-0.17, 0.06, 0.0, 0.0, 0.16, 0.0),
			"CH->R_UA" to listOf(0.17, 0.06, 0.0, 0.0, 0.16, 0.0),
		)

		fun runApplyMountingFalseCheck(useFirstTimeSetup: Boolean) {
			val headT = makeHeadTracker()
			val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
			val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
			val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
			val all = listOf(headT, lHandT, rHandT) + imus.toList()
			val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
			val skel = HumanSkeleton(hpm, all)
			skel.highRateRecorder.fallbackTrackersOverride = all
			val mgr = IkHeadingManager(
				skel,
				configPath = tmpDir.resolve(if (useFirstTimeSetup) "fts_nomount.yml" else "prop_nomount.yml"),
				startBackgroundWorker = false,
			)
			try {
				if (useFirstTimeSetup) {
					mgr.handleFirstTimeSetupAction("start")
				} else {
					mgr.handleProportionsAction("start")
				}
				val t0Ns = System.nanoTime()
				for (i in 0 until seq.n) {
					headT.position = seq.ph[i]
					headT.setRotation(seq.qH[i])
					lHandT.position = seq.pLh[i]
					lHandT.setRotation(seq.qLh[i])
					rHandT.position = seq.pRh[i]
					rHandT.setRotation(seq.qRh[i])
					for (k in 0 until 9) {
						imus[k].setRotation(seq.qRaw[i][k])
						imus[k].setAcceleration(seq.aLocal[i][k])
					}
					mgr.feedPackets(all, t0Ns + (seq.tSec[i] * 1e9).toLong())
				}
				if (useFirstTimeSetup) {
					mgr.handleFirstTimeSetupAction("stop")
					val stopSnap = mgr.awaitCalibration()
					assertTrue(stopSnap.firstTimeSetup.summary?.ok == true)
					assertTrue((stopSnap.firstTimeSetup.summary?.strapWarmStartReadyCount ?: 0) > 0)
				} else {
					mgr.handleProportionsAction("stop")
					val stopSnap = mgr.awaitCalibration()
					assertTrue(stopSnap.proportions.proposal?.ok == true)
					assertTrue(stopSnap.proportions.proposal?.mountingAvailable == true)
				}
				// Prime a pre-existing warm-started + GREEN edge state in the old mount frame
				assertEquals(8, mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(sentinelOffsets.mapValues { it.value.toDoubleArray() }))
				mgr.trackerPositionEstimator.onMountingOrFullReset(skel)
				assertTrue(mgr.trackerPositionEstimator.isEdgeGreen(2))
				val beforeU = DoubleArray(6)
				mgr.trackerPositionEstimator.copyEdgeU(2, beforeU)

				if (useFirstTimeSetup) {
					mgr.handleFirstTimeSetupAction("apply", applyMounting = false)
				} else {
					mgr.handleProportionsAction("apply", applyMounting = false)
				}
				val afterU = DoubleArray(6)
				mgr.trackerPositionEstimator.copyEdgeU(2, afterU)
				assertTrue(
					mgr.trackerPositionEstimator.isEdgeGreen(2),
					"applyMounting=false must not wipe existing GREEN edge (firstTimeSetup=$useFirstTimeSetup)",
				)
				for (c in 0 until 6) {
					assertEquals(
						beforeU[c],
						afterU[c],
						1e-12,
						"applyMounting=false must not load warm-start from unapplied mount frame (firstTimeSetup=$useFirstTimeSetup, comp=$c)",
					)
				}
			} finally {
				mgr.shutdown()
				skel.ikHeadingManager.shutdown()
			}
		}
		runParallelIndexed(2) { idx ->
			runApplyMountingFalseCheck(useFirstTimeSetup = (idx == 1))
		}
	}
}

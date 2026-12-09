package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.LegTweaksConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BlindTrackerAutoId
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.Topology
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.processor.skeleton.LegTweaksBuffer
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive verification suite for floor-shift robustness across batch calibration
 * (`ContinuousMountingCalibrator`, `BlindTrackerAutoId`) and all 5 live runtime modules
 * (`OnlineTrackerPositionEstimator`, `OnlineMountingEstimator`, `AutoHeadingRecovery`,
 * `AnalyticalSmoothSpine`, `LegTweaks`), including mid-session +/-50 cm Guardian floor steps
 * and seated / kneeling / lying / HMD-on-table negative controls.
 */
class FloorRobustnessTest {

	private class BlindSynthCapture(
		val n: Int,
		val tSec: DoubleArray,
		val ph: FloatArray,
		val hmdRot: FloatArray,
		val connMask: IntArray,
		val freshMask: IntArray,
		val qRaw9x4: FloatArray,
		val aRaw9x3: FloatArray,
		val hasHandL: BooleanArray,
		val handPosL: FloatArray,
		val hasHandR: BooleanArray,
		val handPosR: FloatArray,
	)

	private class BlindCapture(
		val n: Int,
		val k: Int,
		val topology: Topology,
		val tSec: DoubleArray,
		val ph: FloatArray,
		val hmdRot: FloatArray,
		val qBlind: FloatArray,
		val aBlind: FloatArray,
		val freshBlind: BooleanArray,
		val hasHandL: BooleanArray?,
		val handPosL: FloatArray?,
		val hasHandR: BooleanArray?,
		val handPosR: FloatArray?,
		val trueRoles: IntArray,
	)

	private class LegRig(
		val hpm: HumanPoseManager,
		val hmd: Tracker,
		val chest: Tracker,
		val waist: Tracker,
		val hip: Tracker,
		val lThigh: Tracker,
		val rThigh: Tracker,
		val lShin: Tracker,
		val rShin: Tracker,
		val lFoot: Tracker,
		val rFoot: Tracker,
	)

	private class LiveHarness(
		val bus: FrontEndSignalBus,
		val ps: PostureAndStandingState,
		val est: OnlineTrackerPositionEstimator,
		val ome: OnlineMountingEstimator,
		val ah: AutoHeadingRecovery,
		val spine: AnalyticalSmoothSpine,
		val legRig: LegRig,
	) {
		val skel: HumanSkeleton get() = legRig.hpm.skeleton
		var tLiveSec: Double = 0.0
	}

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private val AH_LAST_OFF_HEAD_FIELD = AutoHeadingRecovery::class.java
			.getDeclaredField("lastHmdOffHead")
			.apply { isAccessible = true }

		// Heights in HEIGHT_OFFSETS sum to exact 1.65 m standing HMD eye height
		private val STAND_165_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14f,
			SkeletonConfigOffsets.NECK to 0.08f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.21f,
			SkeletonConfigOffsets.CHEST to 0.21f,
			SkeletonConfigOffsets.WAIST to 0.189f,
			SkeletonConfigOffsets.HIP to 0.041f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)

		private val SPINE_5_160 = doubleArrayOf(0.08, 0.18, 0.18, 0.18, 0.04)

		private fun eulerDegYzx(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG_TO_RAD).toFloat(),
			(yawDeg * DEG_TO_RAD).toFloat(),
			(rollDeg * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()

		private fun pitchX(deg: Double): Quaternion = Quaternion.fromRotationVector((deg * DEG_TO_RAD).toFloat(), 0f, 0f)

		private fun yawY(deg: Double): Quaternion = Quaternion.fromRotationVector(0f, (deg * DEG_TO_RAD).toFloat(), 0f)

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

		private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
			a[0], a[3], a[6],
			a[1], a[4], a[7],
			a[2], a[5], a[8],
		)

		private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
			val out = DoubleArray(9)
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					out[r * 3 + c] =
						a[r * 3 + 0] *
						b[0 * 3 + c] +
						a[r * 3 + 1] *
						b[1 * 3 + c] +
						a[r * 3 + 2] *
						b[2 * 3 + c]
				}
			}
			return out
		}

		private fun randomSo3Quat(rng: Random): Quaternion {
			val u1 = rng.nextDouble()
			val u2 = 2.0 * PI * rng.nextDouble()
			val u3 = 2.0 * PI * rng.nextDouble()
			val s1 = sqrt(1.0 - u1)
			val s2 = sqrt(u1)
			return Quaternion(
				(s2 * cos(u3)).toFloat(),
				(s1 * sin(u2)).toFloat(),
				(s1 * cos(u2)).toFloat(),
				(s2 * sin(u3)).toFloat(),
			).unit()
		}

		private fun rotateVec(q: Quaternion, x: Double, y: Double, z: Double): DoubleArray {
			val v = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))
			return doubleArrayOf(v.x.toDouble(), v.y.toDouble(), v.z.toDouble())
		}

		private fun evalYawErrDeg(
			phiRad: DoubleArray,
			qRawStand: Array<Quaternion>,
			rmGt: Array<DoubleArray>,
		): DoubleArray {
			val errs = DoubleArray(9)
			for (k in 0 until 9) {
				val rStand = DoubleArray(9)
				IkMath.quatToMat3(
					qRawStand[k].x.toDouble(),
					qRawStand[k].y.toDouble(),
					qRawStand[k].z.toDouble(),
					qRawStand[k].w.toDouble(),
					rStand,
				)
				val rmEst = mul3(transpose3(rStand), rotYMat(-phiRad[k]))
				val d = mul3(transpose3(rmGt[k]), rmEst)
				errs[k] = IkMath.wrapDeg(atan2(d[2] - d[6], d[0] + d[8]) * RAD_TO_DEG)
			}
			return errs
		}

		private fun makeNineImuSkeleton(): Pair<HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
			val head = Tracker(
				device = null,
				id = 0,
				name = "HEAD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				allowReset = false,
				allowMounting = false,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }

			val positions = arrayOf(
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
			val imus = Array(9) { k ->
				Tracker(
					device = null,
					id = k + 1,
					name = positions[k].name,
					trackerPosition = positions[k],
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
			val all = listOf(head) + imus.toList()
			val hpm = HumanPoseManager(all, STAND_165_OFFSETS)
			val skel = HumanSkeleton(hpm, all)
			return skel to (head to imus)
		}

		private fun makeLegRig(): LegRig {
			val positions = listOf(
				TrackerPosition.HEAD,
				TrackerPosition.CHEST,
				TrackerPosition.WAIST,
				TrackerPosition.HIP,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
				TrackerPosition.LEFT_FOOT,
				TrackerPosition.RIGHT_FOOT,
			)
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, pos ->
				val isHmd = pos == TrackerPosition.HEAD
				val t = Tracker(
					null,
					idx,
					"floor_test_$pos",
					"Floor Test $pos",
					pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					isComputed = false,
					allowReset = true,
					allowMounting = false,
					trackRotDirection = false,
				).apply {
					status = TrackerStatus.OK
					setRotation(Quaternion.IDENTITY)
					if (isHmd) position = Vector3(0f, 1.65f, 0f)
				}
				map[pos] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list, STAND_165_OFFSETS)
			hpm.skeleton.hasKneeTrackers = true
			hpm.skeleton.legTweaks.setConfig(LegTweaksConfig())
			hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)
			hpm.setToggle(SkeletonConfigToggles.FOOT_PLANT, false)
			hpm.setToggle(SkeletonConfigToggles.TOE_SNAP, false)
			hpm.skeleton.legTweaks.setStepDtOverrideForTest(0.02f)
			return LegRig(
				hpm = hpm,
				hmd = map[TrackerPosition.HEAD]!!,
				chest = map[TrackerPosition.CHEST]!!,
				waist = map[TrackerPosition.WAIST]!!,
				hip = map[TrackerPosition.HIP]!!,
				lThigh = map[TrackerPosition.LEFT_UPPER_LEG]!!,
				rThigh = map[TrackerPosition.RIGHT_UPPER_LEG]!!,
				lShin = map[TrackerPosition.LEFT_LOWER_LEG]!!,
				rShin = map[TrackerPosition.RIGHT_LOWER_LEG]!!,
				lFoot = map[TrackerPosition.LEFT_FOOT]!!,
				rFoot = map[TrackerPosition.RIGHT_FOOT]!!,
			)
		}

		private fun buildBlindSynthCapture(
			seed: Long,
			durS: Double = 32.0,
			fsHz: Double = 100.0,
			baseFloorY: Double = 0.0,
			includeHands: Boolean = true,
		): BlindSynthCapture {
			val rng = Random(seed)
			val n = (durS * fsHz).toInt() + 1
			val tSec = DoubleArray(n) { i -> i / fsHz }
			val ph = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val connMask = IntArray(n) { 0x1FF }
			val freshMask = IntArray(n) { 0x1FF }
			val qRaw = FloatArray(n * 36)
			val aRaw = FloatArray(n * 27)
			val hasHandL = BooleanArray(n) { includeHands }
			val handPosL = FloatArray(n * 3)
			val hasHandR = BooleanArray(n) { includeHands }
			val handPosR = FloatArray(n * 3)

			val lHead = 0.13
			val lNeck = 0.08
			val lUch = 0.16
			val lCh = 0.16
			val lWa = 0.20
			val lHi = 0.04
			val wHip = 0.26
			val lTh = 0.42
			val lSh = 0.50
			val shW = 0.35
			val shD = 0.08
			val lUa = 0.30
			val lLa = 0.28

			val mMount = Array(9) { randomSo3Quat(rng) }
			val psiSensor = DoubleArray(9) { (rng.nextDouble() * 2.0 - 1.0) * PI }
			val qPsi = Array(9) { k -> Quaternion.rotationAroundYAxis(psiSensor[k].toFloat()) }
			val pImuWorld = DoubleArray(n * 27)

			for (i in 0 until n) {
				val t = tSec[i]
				val bodyYawDeg = 105.0 * sin(0.85 * t) + 45.0 * sin(1.65 * t + 0.4)
				val walkX = 0.34 * sin(1.8 * t) + 0.10 * cos(2.9 * t)
				val walkZ = 0.28 * cos(1.5 * t) - 0.28
				val headYawRelDeg = 26.0 * sin(2.4 * t)
				val headPitchDeg = 14.0 * sin(2.9 * t)

				val bendWave = max(0.0, sin(1.8 * t - 0.3))
				val stepPhase = 4.2 * t
				val torsoPitchDeg = -36.0 * bendWave - 8.0 * (0.5 - 0.5 * cos(stepPhase))
				val torsoRollDeg = 8.0 * sin(2.1 * t)
				val hipPitchDeg = -15.0 * bendWave + 5.0 * sin(stepPhase)
				val hipRollDeg = -4.0 * sin(2.1 * t)
				val spineYawRelDeg = 12.0 * sin(1.9 * t)

				val stepL = 30.0 * sin(stepPhase)
				val stepR = -30.0 * sin(stepPhase)
				val lThPitchDeg = 44.0 * bendWave + max(-15.0, stepL)
				val rThPitchDeg = 44.0 * bendWave + max(-15.0, stepR)
				val lThRollDeg = -6.0
				val rThRollDeg = 6.0
				val lShPitchDeg = -26.0 * bendWave - 36.0 * max(0.0, sin(stepPhase + 0.6))
				val rShPitchDeg = -26.0 * bendWave - 36.0 * max(0.0, -sin(stepPhase + 0.6))

				val qHip = eulerDegYzx(bodyYawDeg, hipPitchDeg, hipRollDeg)
				val qWaist = eulerDegYzx(bodyYawDeg + 0.5 * spineYawRelDeg, 0.5 * (hipPitchDeg + torsoPitchDeg), 0.5 * torsoRollDeg)
				val qChest = eulerDegYzx(bodyYawDeg + spineYawRelDeg, torsoPitchDeg, torsoRollDeg)
				val qHead = eulerDegYzx(bodyYawDeg + headYawRelDeg, headPitchDeg + 0.3 * torsoPitchDeg, 0.0)
				val qThL = eulerDegYzx(bodyYawDeg, lThPitchDeg, lThRollDeg)
				val qThR = eulerDegYzx(bodyYawDeg, rThPitchDeg, rThRollDeg)
				val qShL = eulerDegYzx(bodyYawDeg, lShPitchDeg, lThRollDeg * 0.5)
				val qShR = eulerDegYzx(bodyYawDeg, rShPitchDeg, rThRollDeg * 0.5)

				val luaPitch = 40.0 * sin(2.2 * t)
				val luaRoll = -36.0 * (0.5 + 0.5 * sin(1.5 * t))
				val ruaPitch = 40.0 * cos(2.1 * t)
				val ruaRoll = 36.0 * (0.5 + 0.5 * cos(1.4 * t))
				val elbL = 52.0 * (0.5 - 0.5 * cos(1.8 * t))
				val elbR = 52.0 * (0.5 - 0.5 * sin(1.7 * t))
				val qUaL = eulerDegYzx(bodyYawDeg + 12.0 * sin(1.8 * t), luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYawDeg - 12.0 * cos(1.7 * t), ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYawDeg + 12.0 * sin(1.8 * t), luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYawDeg - 12.0 * cos(1.7 * t), ruaPitch + elbR, ruaRoll)

				val pAnkL = doubleArrayOf(walkX - 0.5 * wHip * cos(Math.toRadians(bodyYawDeg)), baseFloorY + 0.04, walkZ + 0.5 * wHip * sin(Math.toRadians(bodyYawDeg)))
				val sShL = rotateVec(qShL, 0.0, lSh, 0.0)
				val sThL = rotateVec(qThL, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val pHpL = doubleArrayOf(pAnkL[0] + sShL[0] + sThL[0], pAnkL[1] + sShL[1] + sThL[1], pAnkL[2] + sShL[2] + sThL[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])

				val sHi = rotateVec(qHip, 0.0, lHi, 0.0)
				val pWaBot = doubleArrayOf(pHpMid[0] + sHi[0], pHpMid[1] + sHi[1], pHpMid[2] + sHi[2])
				val sWa = rotateVec(qWaist, 0.0, lWa, 0.0)
				val pChBot = doubleArrayOf(pWaBot[0] + sWa[0], pWaBot[1] + sWa[1], pWaBot[2] + sWa[2])
				val sCh = rotateVec(qChest, 0.0, lUch + lCh, 0.0)
				val pNeck = doubleArrayOf(pChBot[0] + sCh[0], pChBot[1] + sCh[1], pChBot[2] + sCh[2])
				val sNk = rotateVec(qHead, 0.0, lNeck, -lHead)

				ph[i * 3 + 0] = (pNeck[0] + sNk[0]).toFloat()
				ph[i * 3 + 1] = (pNeck[1] + sNk[1]).toFloat()
				ph[i * 3 + 2] = (pNeck[2] + sNk[2]).toFloat()
				hmdRot[i * 4 + 0] = qHead.x
				hmdRot[i * 4 + 1] = qHead.y
				hmdRot[i * 4 + 2] = qHead.z
				hmdRot[i * 4 + 3] = qHead.w

				val pKnL = doubleArrayOf(pHpL[0] - sThL[0], pHpL[1] - sThL[1], pHpL[2] - sThL[2])
				val sThR = rotateVec(qThR, 0.0, lTh, 0.0)
				val pKnR = doubleArrayOf(pHpR[0] - sThR[0], pHpR[1] - sThR[1], pHpR[2] - sThR[2])

				val boneQ = arrayOf(qHip, qWaist, qChest, qThL, qThR, qShL, qShR, qUaL, qUaR)
				for (k in 0 until 9) {
					val qr = (qPsi[k] * boneQ[k] * mMount[k]).unit()
					val qo = i * 36 + k * 4
					qRaw[qo + 0] = qr.x
					qRaw[qo + 1] = qr.y
					qRaw[qo + 2] = qr.z
					qRaw[qo + 3] = qr.w
				}

				fun setImuPos(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					val dst = i * 27 + slot * 3
					pImuWorld[dst + 0] = base[0] + off[0]
					pImuWorld[dst + 1] = base[1] + off[1]
					pImuWorld[dst + 2] = base[2] + off[2]
				}
				setImuPos(IkDefaults.IMU_HIP, pHpMid, qHip, 0.0, 0.02, 0.07)
				setImuPos(IkDefaults.IMU_WAIST, pWaBot, qWaist, 0.0, 0.5 * lWa, 0.06)
				setImuPos(IkDefaults.IMU_CHEST, pChBot, qChest, 0.0, 0.5 * (lUch + lCh), 0.07)
				setImuPos(IkDefaults.IMU_L_THIGH, pHpL, qThL, -0.02, -0.21, 0.04)
				setImuPos(IkDefaults.IMU_R_THIGH, pHpR, qThR, 0.02, -0.21, 0.04)
				setImuPos(IkDefaults.IMU_L_SHIN, pKnL, qShL, 0.0, -0.24, 0.03)
				setImuPos(IkDefaults.IMU_R_SHIN, pKnR, qShR, 0.0, -0.24, 0.03)
				val pShL = rotateVec(qChest, -0.5 * shW, -shD, 0.0)
				val pShR = rotateVec(qChest, 0.5 * shW, -shD, 0.0)
				setImuPos(IkDefaults.IMU_L_UA, doubleArrayOf(pNeck[0] + pShL[0], pNeck[1] + pShL[1], pNeck[2] + pShL[2]), qUaL, -0.02, -0.15, 0.0)
				setImuPos(IkDefaults.IMU_R_UA, doubleArrayOf(pNeck[0] + pShR[0], pNeck[1] + pShR[1], pNeck[2] + pShR[2]), qUaR, 0.02, -0.15, 0.0)

				if (includeHands) {
					val uaL = rotateVec(qUaL, 0.0, -lUa, 0.0)
					val laL = rotateVec(qLaL, 0.0, -lLa, 0.0)
					handPosL[i * 3 + 0] = (pNeck[0] + pShL[0] + uaL[0] + laL[0]).toFloat()
					handPosL[i * 3 + 1] = (pNeck[1] + pShL[1] + uaL[1] + laL[1]).toFloat()
					handPosL[i * 3 + 2] = (pNeck[2] + pShL[2] + uaL[2] + laL[2]).toFloat()

					val uaR = rotateVec(qUaR, 0.0, -lUa, 0.0)
					val laR = rotateVec(qLaR, 0.0, -lLa, 0.0)
					handPosR[i * 3 + 0] = (pNeck[0] + pShR[0] + uaR[0] + laR[0]).toFloat()
					handPosR[i * 3 + 1] = (pNeck[1] + pShR[1] + uaR[1] + laR[1]).toFloat()
					handPosR[i * 3 + 2] = (pNeck[2] + pShR[2] + uaR[2] + laR[2]).toFloat()
				}
			}

			val aWorld = DoubleArray(n * 27)
			IkMath.centralDiff2NonUniform(pImuWorld, n, 27, tSec, 0.15, aWorld)
			for (i in 0 until n) {
				for (k in 0 until 9) {
					val src = i * 27 + k * 3
					val av = rotateVec(qPsi[k], aWorld[src + 0], aWorld[src + 1], aWorld[src + 2])
					aRaw[src + 0] = av[0].toFloat()
					aRaw[src + 1] = av[1].toFloat()
					aRaw[src + 2] = av[2].toFloat()
				}
			}

			return BlindSynthCapture(
				n = n,
				tSec = tSec,
				ph = ph,
				hmdRot = hmdRot,
				connMask = connMask,
				freshMask = freshMask,
				qRaw9x4 = qRaw,
				aRaw9x3 = aRaw,
				hasHandL = hasHandL,
				handPosL = handPosL,
				hasHandR = hasHandR,
				handPosR = handPosR,
			)
		}

		private fun toBlindCapture(
			cap: BlindSynthCapture,
			topology: Topology,
			seed: Long,
			useHands: Boolean,
		): BlindCapture {
			val slots = BlindTrackerAutoId.slotsForTopology(topology)
			val k = slots.size
			val perm = IntArray(k) { it }
			val rng = Random(seed)
			for (i in k - 1 downTo 1) {
				val j = rng.nextInt(i + 1)
				val tmp = perm[i]
				perm[i] = perm[j]
				perm[j] = tmp
			}
			val trueRoles = IntArray(k) { bi -> slots[perm[bi]] }
			val qBlind = FloatArray(cap.n * k * 4)
			val aBlind = FloatArray(cap.n * k * 3)
			val freshBlind = BooleanArray(cap.n * k)
			for (i in 0 until cap.n) {
				for (bi in 0 until k) {
					val r = trueRoles[bi]
					System.arraycopy(cap.qRaw9x4, i * 36 + r * 4, qBlind, (i * k + bi) * 4, 4)
					System.arraycopy(cap.aRaw9x3, i * 27 + r * 3, aBlind, (i * k + bi) * 3, 3)
					freshBlind[i * k + bi] = (cap.freshMask[i] and (1 shl r)) != 0
				}
			}
			val handsActive = useHands && topology == Topology.T9
			return BlindCapture(
				n = cap.n,
				k = k,
				topology = topology,
				tSec = cap.tSec,
				ph = cap.ph,
				hmdRot = cap.hmdRot,
				qBlind = qBlind,
				aBlind = aBlind,
				freshBlind = freshBlind,
				hasHandL = if (handsActive) cap.hasHandL else null,
				handPosL = if (handsActive) cap.handPosL else null,
				hasHandR = if (handsActive) cap.hasHandR else null,
				handPosR = if (handsActive) cap.handPosR else null,
				trueRoles = trueRoles,
			)
		}

		private fun swapSoaRoles(cap: BlindSynthCapture, roleA: Int, roleB: Int): BlindSynthCapture {
			val qSwapped = cap.qRaw9x4.copyOf()
			val aSwapped = cap.aRaw9x3.copyOf()
			val fSwapped = cap.freshMask.copyOf()
			for (i in 0 until cap.n) {
				val qa = i * 36 + roleA * 4
				val qb = i * 36 + roleB * 4
				for (c in 0 until 4) {
					val tmp = qSwapped[qa + c]
					qSwapped[qa + c] = qSwapped[qb + c]
					qSwapped[qb + c] = tmp
				}
				val aa = i * 27 + roleA * 3
				val ab = i * 27 + roleB * 3
				for (c in 0 until 3) {
					val tmp = aSwapped[aa + c]
					aSwapped[aa + c] = aSwapped[ab + c]
					aSwapped[ab + c] = tmp
				}
			}
			return BlindSynthCapture(
				n = cap.n,
				tSec = cap.tSec,
				ph = cap.ph,
				hmdRot = cap.hmdRot,
				connMask = cap.connMask,
				freshMask = fSwapped,
				qRaw9x4 = qSwapped,
				aRaw9x3 = aSwapped,
				hasHandL = cap.hasHandL,
				handPosL = cap.handPosL,
				hasHandR = cap.hasHandR,
				handPosR = cap.handPosR,
			)
		}

		private fun maskTopology(cap: BlindSynthCapture, topology: Topology): BlindSynthCapture {
			var mask = 0
			for (s in BlindTrackerAutoId.slotsForTopology(topology)) {
				mask = mask or (1 shl s)
			}
			val cOut = IntArray(cap.n) { i -> cap.connMask[i] and mask }
			val fOut = IntArray(cap.n) { i -> cap.freshMask[i] and mask }
			return BlindSynthCapture(
				n = cap.n,
				tSec = cap.tSec,
				ph = cap.ph,
				hmdRot = cap.hmdRot,
				connMask = cOut,
				freshMask = fOut,
				qRaw9x4 = cap.qRaw9x4,
				aRaw9x3 = cap.aRaw9x3,
				hasHandL = cap.hasHandL,
				handPosL = cap.handPosL,
				hasHandR = cap.hasHandR,
				handPosR = cap.handPosR,
			)
		}
	}

	private fun createLiveHarness(): LiveHarness {
		val legRig = makeLegRig()
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState().apply {
			setExpectedEyeHeightM(1.65)
		}
		val est = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(
				0.21,
				0.21,
				0.189,
				0.041,
				0.42,
				0.50,
				0.31,
				0.26,
				0.35,
				useAnatomicalColdPriors = true,
			)
			onMountingOrFullReset()
		}
		val ome = OnlineMountingEstimator()
		val ah = AutoHeadingRecovery(est).apply { setSeatedDriftEnabledState(false) }
		val spine = AnalyticalSmoothSpine(skeleton = null)
		return LiveHarness(bus, ps, est, ome, ah, spine, legRig)
	}

	private fun stepFiveModules(
		h: LiveHarness,
		durationS: Double,
		stepLegRig: Boolean = true,
		poseAt: (tLocal: Double, tAbs: Double) -> LivePose,
	) {
		val dt = 0.02
		val nSteps = (durationS / dt).toInt()
		val aWorld27 = DoubleArray(27)
		val rAdj81 = DoubleArray(81)
		val pHmd3 = DoubleArray(3)
		val qHmd4 = DoubleArray(4)
		val ages9 = DoubleArray(9)
		val hmdPosF = FloatArray(3)
		val hmdRotF = FloatArray(4)
		val bodyRots9 = FloatArray(36)
		val bodyAccs9 = FloatArray(27)
		val bodyAges9 = FloatArray(9) { 5f }
		val bodyValid9 = BooleanArray(9) { true }
		val qImu7 = Array(7) { Quaternion.IDENTITY }

		for (step in 0 until nSteps) {
			val tLocal = step * dt
			val tAbs = h.tLiveSec
			val pose = poseAt(tLocal, tAbs)
			val ph = pose.pHmd
			val qh = pose.qHmd

			pHmd3[0] = ph.x.toDouble()
			pHmd3[1] = ph.y.toDouble()
			pHmd3[2] = ph.z.toDouble()
			hmdPosF[0] = ph.x
			hmdPosF[1] = ph.y
			hmdPosF[2] = ph.z
			hmdRotF[0] = qh.x
			hmdRotF[1] = qh.y
			hmdRotF[2] = qh.z
			hmdRotF[3] = qh.w

			for (k in 0 until 9) {
				val qk = pose.qImu9[k]
				IkMath.quatToMat3(qk, rAdj81, k * 9)
				bodyRots9[k * 4 + 0] = qk.x
				bodyRots9[k * 4 + 1] = qk.y
				bodyRots9[k * 4 + 2] = qk.z
				bodyRots9[k * 4 + 3] = qk.w
				val ax = pose.aWorld27[k * 3 + 0]
				val ay = pose.aWorld27[k * 3 + 1]
				val az = pose.aWorld27[k * 3 + 2]
				aWorld27[k * 3 + 0] = ax
				aWorld27[k * 3 + 1] = ay
				aWorld27[k * 3 + 2] = az
				bodyAccs9[k * 3 + 0] = ax.toFloat()
				bodyAccs9[k * 3 + 1] = ay.toFloat()
				bodyAccs9[k * 3 + 2] = az.toFloat()
			}
			for (k in 0 until 7) qImu7[k] = pose.qImu9[k]

			qHmd4[0] = qh.x.toDouble()
			qHmd4[1] = qh.y.toDouble()
			qHmd4[2] = qh.z.toDouble()
			qHmd4[3] = qh.w.toDouble()
			h.bus.stepDirect(
				dt = if (h.tLiveSec == 0.0 && step == 0) 0.0 else dt,
				aWorld9x3 = aWorld27,
				rAdj9x9 = rAdj81,
				pHmd3 = pHmd3,
				qHmd4 = qHmd4,
				hmdFreshIn = true,
				ageMs9 = ages9,
				hmdAgeMsIn = 0.0,
			)
			h.ps.stepFromRAdjAndBus(
				dtS = dt,
				phX = pHmd3[0],
				phY = pHmd3[1],
				phZ = pHmd3[2],
				hasQHmd = true,
				qhX = qHmd4[0],
				qhY = qHmd4[1],
				qhZ = qHmd4[2],
				qhW = qHmd4[3],
				hmdAgeOk = true,
				rAdj81 = rAdj81,
				hasWaist = true,
				sharedBus = h.bus,
			)
			h.est.stepDirectGuarded(
				dt = dt,
				aWorld9x3 = aWorld27,
				rAdj9x9 = rAdj81,
				pHmd3 = pHmd3,
				qHmd = qh,
				hmdAgeMs = 0.0,
				extHmdOffHead = h.ps.hmdOffHead,
			)
			val tickIdx = (tAbs / dt + 0.5).toInt()
			val push5 = (tickIdx % 10) == 0
			val push25 = (tickIdx % 2) == 0
			h.ah.ingestDirect5HzAnd25Hz(
				qImu9 = pose.qImu9,
				pHmd = ph,
				qHmd = qh,
				pLHand = ph,
				qLHand = qh,
				pRHand = ph,
				qRHand = qh,
				push5Hz = push5,
				push25Hz = push25,
				dtS = dt,
				aWorld27 = aWorld27,
			)
			AH_LAST_OFF_HEAD_FIELD.setBoolean(h.ah, h.ps.hmdOffHead)
			if (tickIdx > 0 && (tickIdx % 175) == 0 && h.ah.getRing5CountForTest() >= AutoHeadingRecovery.MIN_5HZ_FRAMES) {
				h.ah.runInferenceCycleOnce()
			}
			// Wire acyclic PostureAndStandingState.hmdOffHead into coupled OME ingestion;
			// est, spine, and legRig are exercised with full coupled IkHeadingManager wiring
			// in testCoupledIkHeadingManagerAndHumanSkeletonFloorRobustness().
			h.ome.ingestPreHeadingCoupled(
				nowSec = tAbs,
				hmdPos = hmdPosF,
				hmdRot = hmdRotF,
				hmdValid = true,
				bodyRots9 = bodyRots9,
				bodyAccs9 = bodyAccs9,
				bodyAgesMs9 = bodyAges9,
				bodyValid9 = bodyValid9,
				is6T = false,
				autoHeading = h.ah,
				disturbanceFilter = null,
				trackerPositionEstimator = null,
				sharedPosture = h.ps,
			)
			h.spine.stepDirect(
				pHmd = ph,
				qHmd = qh,
				qImu7 = qImu7,
				dtS = dt,
				mode6t = false,
				boneLengths5 = SPINE_5_160,
			)
			if (stepLegRig) {
				h.legRig.hmd.position = ph
				h.legRig.hmd.setRotation(qh)
				h.legRig.hip.setRotation(pose.qImu9[0])
				h.legRig.waist.setRotation(pose.qImu9[1])
				h.legRig.chest.setRotation(pose.qImu9[2])
				h.legRig.lThigh.setRotation(pose.qImu9[3])
				h.legRig.rThigh.setRotation(pose.qImu9[4])
				h.legRig.lShin.setRotation(pose.qImu9[5])
				h.legRig.rShin.setRotation(pose.qImu9[6])
				h.legRig.lFoot.setRotation(Quaternion.IDENTITY)
				h.legRig.rFoot.setRotation(Quaternion.IDENTITY)
				h.legRig.hip.setAcceleration(Vector3(bodyAccs9[0], bodyAccs9[1], bodyAccs9[2]))
				h.legRig.chest.setAcceleration(Vector3(bodyAccs9[6], bodyAccs9[7], bodyAccs9[8]))
				h.legRig.hpm.update()
			}
			h.tLiveSec += dt
		}
	}

	private class LivePose(
		val pHmd: Vector3,
		val qHmd: Quaternion,
		val qImu9: Array<Quaternion>,
		val aWorld27: DoubleArray = DoubleArray(27),
	)

	private fun naturalSwayPose(baseY: Double, tAbs: Double, walkAmpZ: Double = 0.0): LivePose {
		val swayX = (0.015 * sin(2.0 * PI * 0.65 * tAbs)).toFloat()
		val swayZ = (0.015 * cos(2.0 * PI * 0.55 * tAbs) + walkAmpZ * sin(2.2 * tAbs)).toFloat()
		val hyDeg = 2.5 * sin(2.0 * PI * 0.80 * tAbs)
		val hpDeg = 2.0 * cos(2.0 * PI * 0.70 * tAbs)
		return LivePose(
			pHmd = Vector3(swayX, baseY.toFloat(), swayZ),
			qHmd = eulerDegYzx(hyDeg, hpDeg, 0.0),
			qImu9 = Array(9) { Quaternion.IDENTITY },
		)
	}

	@Test
	fun testContinuousMountingBatchAndLiveFloorShiftImmunity() {
		assertEquals(1.60, ContinuousMountingCalibrator.computeExpectedStandingBodyHeightM(), 1e-4)

		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val connAll = BooleanArray(9) { true }
		val armsBack = Array(9) { ArmsResetModes.BACK }
		val dt = 0.02

		// 1. Batch solveBatchWithSmartStand across static -50, 0, +50, +115 cm floor shifts
		fun runBatchShift(floorOffsetM: Double, includeOpposingKickForBoutFallback: Boolean): ContinuousMountingCalibrator.SolveOutcome {
			val standY = 1.60 - floorOffsetM
			val nTotal = (2.5 / dt).toInt() +
				(6.0 / dt).toInt() +
				(if (includeOpposingKickForBoutFallback) (1.5 / dt).toInt() + (1.5 / dt).toInt() + (0.5 / dt).toInt() else 0) +
				(4.0 / dt).toInt() +
				(4.0 / dt).toInt() +
				(1.5 / dt).toInt()
			val tSec = DoubleArray(nTotal)
			val connMask = IntArray(nTotal) { 511 }
			val qRaw = FloatArray(nTotal * 36)
			val aRaw = FloatArray(nTotal * 27)
			val hmdPos = FloatArray(nTotal * 3)
			val hmdRot = FloatArray(nTotal * 4)
			var idx = 0
			var t = 0.0

			fun appendPhase(durS: Double, poseFn: (tLocal: Double) -> Triple<DoubleArray, Double, Triple<Double, Double, Double>>) {
				val nSteps = (durS / dt).toInt()
				for (i in 0 until nSteps) {
					val (hmdP, hyDeg, tilts) = poseFn(i * dt)
					val (tpDeg, thDeg, shDeg) = tilts
					val qH = eulerDegYzx(hyDeg, 0.0, 0.0)
					val qBase = idx * 36
					for (k in 0 until 9) {
						val segPitchRad = when {
							k in 0..2 -> (-tpDeg * DEG_TO_RAD)
							k == 3 || k == 4 -> (thDeg * DEG_TO_RAD)
							k == 5 || k == 6 -> (shDeg * DEG_TO_RAD)
							else -> (-0.7 * max(tpDeg, abs(thDeg)) * DEG_TO_RAD)
						}
						val rRaw = mul3(driftMat[k], mul3(rotXMat(segPitchRad), rmTrueT[k]))
						val qk = IkMath.mat3ToQuat(rRaw)
						qRaw[qBase + k * 4 + 0] = qk.x
						qRaw[qBase + k * 4 + 1] = qk.y
						qRaw[qBase + k * 4 + 2] = qk.z
						qRaw[qBase + k * 4 + 3] = qk.w
					}
					tSec[idx] = t
					val pBase = idx * 3
					hmdPos[pBase + 0] = hmdP[0].toFloat()
					hmdPos[pBase + 1] = hmdP[1].toFloat()
					hmdPos[pBase + 2] = hmdP[2].toFloat()
					val rBase = idx * 4
					hmdRot[rBase + 0] = qH.x
					hmdRot[rBase + 1] = qH.y
					hmdRot[rBase + 2] = qH.z
					hmdRot[rBase + 3] = qH.w
					idx++
					t += dt
				}
			}

			val lHeadB = ContinuousMountingCalibrator.DEFAULT_HEAD_SHIFT_M
			val lNeckB = ContinuousMountingCalibrator.DEFAULT_NECK_LENGTH_M
			val lSpineB =
				ContinuousMountingCalibrator.DEFAULT_HIP_LEN_M +
					ContinuousMountingCalibrator.DEFAULT_WAIST_LEN_M +
					ContinuousMountingCalibrator.DEFAULT_CHEST_LEN_M +
					ContinuousMountingCalibrator.DEFAULT_UPPER_CHEST_LEN_M
			val lThB = ContinuousMountingCalibrator.DEFAULT_UPPER_LEG_LEN_M
			val lLlegB = ContinuousMountingCalibrator.DEFAULT_LOWER_LEG_LEN_M
			val hAnkB = 0.125 * lLlegB
			val lTiB = (lLlegB - hAnkB).coerceAtLeast(0.20)
			val yFloorB = standY - (hAnkB + lTiB + lThB + lSpineB + lNeckB)

			fun fkBatchHmd(tpDeg: Double, thDeg: Double, shDeg: Double): DoubleArray {
				val rTor = rotXMat(-tpDeg * DEG_TO_RAD)
				val rTh = rotXMat(thDeg * DEG_TO_RAD)
				val rSh = rotXMat(shDeg * DEG_TO_RAD)
				val pHipX = lTiB * rSh[1] + lThB * rTh[1]
				val pHipY = yFloorB + hAnkB + lTiB * rSh[4] + lThB * rTh[4]
				val pHipZ = lTiB * rSh[7] + lThB * rTh[7]
				val pNeckX = pHipX + lSpineB * rTor[1]
				val pNeckY = pHipY + lSpineB * rTor[4]
				val pNeckZ = pHipZ + lSpineB * rTor[7]
				return doubleArrayOf(pNeckX, pNeckY + lNeckB, pNeckZ - lHeadB)
			}

			// Upright stand -> walking -> optional non-squat opposing kick -> 30 cm deep squat -> bow -> upright stand
			appendPhase(2.5) { _ ->
				Triple(fkBatchHmd(0.0, 0.0, 0.0), 0.0, Triple(0.0, 0.0, 0.0))
			}
			appendPhase(6.0) { tl ->
				val zWalk = -0.35 * sin(1.6 * tl)
				val stride = 12.0 * sin(5.0 * tl)
				Triple(doubleArrayOf(0.0, standY + 0.01 * sin(8.0 * tl), -lHeadB + zWalk), 0.0, Triple(0.0, stride, -0.5 * stride))
			}
			if (includeOpposingKickForBoutFallback) {
				// L5.7 [PhysicsFirst]: physically consistent alternating single-leg standing backward kicks
				// (stance leg stays planted at standY while kicking leg lifts with knee flexion + swing accel,
				// keeping hmdY at standY so the kick is rejected as a squat while both thighs still see -60 deg).
				fun appendSingleLegKick(durS: Double, kickLeft: Boolean) {
					val nSteps = (durS / dt).toInt()
					val thSlot = if (kickLeft) 3 else 4
					val shSlot = if (kickLeft) 5 else 6
					for (i in 0 until nSteps) {
						val s = sin(PI * ((i * dt) / durS))
						val qH = eulerDegYzx(0.0, 0.0, 0.0)
						val qBase = idx * 36
						for (k in 0 until 9) {
							val segPitchRad = when (k) {
								thSlot -> (-48.0 * s * DEG_TO_RAD)
								shSlot -> (-68.0 * s * DEG_TO_RAD)
								else -> 0.0
							}
							val rRaw = mul3(driftMat[k], mul3(rotXMat(segPitchRad), rmTrueT[k]))
							val qk = IkMath.mat3ToQuat(rRaw)
							qRaw[qBase + k * 4 + 0] = qk.x
							qRaw[qBase + k * 4 + 1] = qk.y
							qRaw[qBase + k * 4 + 2] = qk.z
							qRaw[qBase + k * 4 + 3] = qk.w
						}
						tSec[idx] = t
						val pBase = idx * 3
						hmdPos[pBase + 0] = 0f
						hmdPos[pBase + 1] = standY.toFloat()
						hmdPos[pBase + 2] = (-lHeadB).toFloat()
						val rBase = idx * 4
						hmdRot[rBase + 0] = qH.x
						hmdRot[rBase + 1] = qH.y
						hmdRot[rBase + 2] = qH.z
						hmdRot[rBase + 3] = qH.w
						idx++
						t += dt
					}
				}
				appendSingleLegKick(1.5, kickLeft = true)
				appendSingleLegKick(1.5, kickLeft = false)
				appendPhase(0.5) { _ ->
					Triple(fkBatchHmd(0.0, 0.0, 0.0), 0.0, Triple(0.0, 0.0, 0.0))
				}
			}
			appendPhase(4.0) { tl ->
				val s = sin(PI * (tl / 4.0))
				val tp = 35.0 * s
				val th = 55.0 * s
				val sh = -0.5 * th
				Triple(fkBatchHmd(tp, th, sh), 0.0, Triple(tp, th, sh))
			}
			appendPhase(4.0) { tl ->
				val s = sin(PI * (tl / 4.0))
				val tp = 50.0 * s
				val th = 8.0 * s
				val sh = -4.0 * s
				Triple(fkBatchHmd(tp, th, sh), 0.0, Triple(tp, th, sh))
			}
			appendPhase(1.5) { _ ->
				Triple(fkBatchHmd(0.0, 0.0, 0.0), 0.0, Triple(0.0, 0.0, 0.0))
			}

			return ContinuousMountingCalibrator.solveBatchWithSmartStand(
				nTotal = idx,
				tSec = tSec,
				connMask = connMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connCopy = connAll,
				armsCopy = armsBack,
			)
		}

		for (floorOffsetM in doubleArrayOf(-0.50, 0.0, 0.50, 1.15)) {
			val out = runBatchShift(floorOffsetM, includeOpposingKickForBoutFallback = false)
			assertTrue(out.valid, "Batch mount must succeed at floorOffset=$floorOffsetM m: ${out.result.summary}")
			assertTrue(out.standLocked, "SmartStand must lock at floorOffset=$floorOffsetM m")
			val errs = evalYawErrDeg(out.phiRad, out.qRawStand, rmTrue)
			// L5.7 [PhysicsFirst]: slots 0..6 (torso+legs) are physically observable; controllerless L_UA/R_UA (7..8) are unobservable without controllers.
			val maxErr = (0 until 7).maxOf { abs(errs[it]) }
			val limitDeg = if (floorOffsetM > 1.0) 3.0 else 2.0
			for (k in 0 until 7) {
				assertTrue(out.confident[k], "Observable tracker $k not confident at floorOffset=$floorOffsetM m")
			}
			assertFalse(out.confident[7] || out.confident[8], "Controllerless L_UA/R_UA (7..8) must remain unobservable at floorOffset=$floorOffsetM m")
			assertTrue(
				maxErr < limitDeg,
				"Max mounting error (0..6) at floorOffset=$floorOffsetM m must be < $limitDeg deg, got $maxErr (${errs.take(7)})",
			)
		}

		// Explicitly prove -50 cm floor shift (yStand = 2.10 m) does NOT reject a 30 cm squat in thigh bout fallback
		val boutOut = runBatchShift(-0.50, includeOpposingKickForBoutFallback = true)
		assertTrue(boutOut.valid, "30 cm squat at -50 cm floor shift must succeed through thigh bout fallback")
		assertTrue(
			boutOut.confident[3] && boutOut.confident[4],
			"Both thighs must stay confident on 30 cm squat at -50 cm shift: " +
				"conf=${boutOut.confident.toList()} gamma=${boutOut.mountGamma?.toList()} sigma=${boutOut.mountSigmaDeg?.toList()} peak=${boutOut.peakTiltDeg.toList()}",
		)
		val boutErrs = evalYawErrDeg(boutOut.phiRad, boutOut.qRawStand, rmTrue)
		assertTrue((0 until 7).maxOf { abs(boutErrs[it]) } < 2.0, "Bout fallback max error (0..6) at -50 cm shift must be < 2 deg, got ${boutErrs.take(7)}")

		// 2. Live ContinuousMountingCalibrator (tickFromSkeleton -> stopAndApply) at -50 / 0 / +50 cm
		val lHeadLive = STAND_165_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val lNeckLive = STAND_165_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lSpineLive =
			STAND_165_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble() +
				STAND_165_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble() +
				STAND_165_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble() +
				STAND_165_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val lThLive = STAND_165_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lLlegLive = STAND_165_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val hAnkLive = 0.125 * lLlegLive
		val lTiLive = (lLlegLive - hAnkLive).coerceAtLeast(0.20)
		val hStandLive = hAnkLive + lTiLive + lThLive + lSpineLive + lNeckLive
		for (floorOffsetM in doubleArrayOf(-0.50, 0.0, 0.50)) {
			val standY = 1.60 - floorOffsetM
			val yFloorLive = standY - hStandLive
			val (skel, pair) = makeNineImuSkeleton()
			try {
				val (head, imus) = pair
				val cal = ContinuousMountingCalibrator()
				cal.start(0L)
				var t = 0.0
				val rH = DoubleArray(9)

				fun feedLivePhase(durS: Double, fn: (tLocal: Double) -> Triple<Double, Double, Pair<Double, Double>>) {
					val nSteps = (durS / dt).toInt()
					for (i in 0 until nSteps) {
						val (hyDeg, _, pitches) = fn(i * dt)
						val (tpDeg, thDeg) = pitches
						val qH = eulerDegYzx(hyDeg, 0.0, 0.0)
						IkMath.quatToMat3(qH, rH, 0)
						val rTor = rotXMat(-tpDeg * DEG_TO_RAD)
						val rTh = rotXMat(thDeg * DEG_TO_RAD)
						val rSh = rotXMat(-0.5 * thDeg * DEG_TO_RAD)
						val pHipX = lTiLive * rSh[1] + lThLive * rTh[1]
						val pHipY = yFloorLive + hAnkLive + lTiLive * rSh[4] + lThLive * rTh[4]
						val pHipZ = lTiLive * rSh[7] + lThLive * rTh[7]
						val pNeckX = pHipX + lSpineLive * rTor[1]
						val pNeckY = pHipY + lSpineLive * rTor[4]
						val pNeckZ = pHipZ + lSpineLive * rTor[7]
						val pHmdX = pNeckX + lNeckLive * rH[1] - lHeadLive * rH[2]
						val pHmdY = pNeckY + lNeckLive * rH[4] - lHeadLive * rH[5]
						val pHmdZ = pNeckZ + lNeckLive * rH[7] - lHeadLive * rH[8]
						head.position = Vector3(pHmdX.toFloat(), pHmdY.toFloat(), pHmdZ.toFloat())
						head.setRotation(qH)
						for (k in 0 until 9) {
							val rSeg = when {
								k in 0..2 -> rTor
								k == 3 || k == 4 -> rTh
								k == 5 || k == 6 -> rSh
								else -> rotXMat(-0.7 * tpDeg * DEG_TO_RAD)
							}
							val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
							imus[k].setRotation(IkMath.mat3ToQuat(rRaw))
							imus[k].setAcceleration(Vector3.NULL)
						}
						cal.tickFromSkeleton(skel, (t * 1e9).toLong())
						t += dt
					}
				}

				feedLivePhase(1.0) { _ -> Triple(20.0, standY, 0.0 to 0.0) }
				feedLivePhase(2.5) { _ -> Triple(0.0, standY, 0.0 to 0.0) }
				assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state, "Live calibrator must lock stand at floorOffset=$floorOffsetM")
				feedLivePhase(4.0) { tl ->
					val s = sin(PI * (tl / 4.0))
					Triple(-25.0, standY - 0.30 * s, (45.0 * s) to (55.0 * s))
				}
				feedLivePhase(1.0) { _ -> Triple(0.0, standY, 0.0 to 0.0) }

				val out = cal.stopAndApply(skel)
				assertTrue(out.valid, "Live stopAndApply must succeed at floorOffset=$floorOffsetM")
				assertTrue(out.standLocked)
				// L5.7 [PhysicsFirst]: 7 observable torso+leg trackers (0..6) apply; controllerless L_UA/R_UA (7..8) are skipped.
				assertEquals(7, out.result.appliedCount)
				for (k in 0 until 7) {
					assertTrue(out.confident[k], "Live tracker $k not confident at floorOffset=$floorOffsetM")
				}
				assertFalse(out.confident[7] || out.confident[8], "Controllerless L_UA/R_UA must stay unobservable at floorOffset=$floorOffsetM")
				val liveErrs = evalYawErrDeg(out.phiRad, out.qRawStand, rmTrue)
				val maxLiveErr = (0 until 7).maxOf { abs(liveErrs[it]) }
				assertTrue(maxLiveErr < 2.0, "Live mount error (0..6) at floorOffset=$floorOffsetM must be < 2 deg, got $maxLiveErr")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testBlindTrackerAutoIdAndSwapDetectionFloorShiftImmunity() {
		val shifts = doubleArrayOf(-0.50, 0.0, 0.50)
		for ((sIdx, floorOffsetM) in shifts.withIndex()) {
			val cap9 = buildBlindSynthCapture(
				seed = 1200L + sIdx,
				durS = 32.0,
				fsHz = 100.0,
				baseFloorY = -floorOffsetM,
				includeHands = true,
			)
			if (floorOffsetM > 0.4) {
				// Confirm +50 cm floor shift keeps ph.y below the legacy 1.15 m cutoff
				var maxPhY = -1e9f
				for (i in 0 until cap9.n) {
					val py = cap9.ph[i * 3 + 1]
					if (py > maxPhY) maxPhY = py
				}
				assertTrue(maxPhY < 1.15f, "+50 cm floor shift HMD Y must fall below 1.15 m (max=$maxPhY)")
			}

			val cap7 = maskTopology(cap9, Topology.T7)
			val cap6 = maskTopology(cap9, Topology.T6)
			val cases = listOf(
				Triple(Topology.T9, cap9, true),
				Triple(Topology.T7, cap7, false),
				Triple(Topology.T6, cap6, false),
			)
			for ((tIdx, spec) in cases.withIndex()) {
				val (topo, cap, useHands) = spec
				val blind = toBlindCapture(cap, topo, seed = 4000L + sIdx * 10L + tIdx, useHands = useHands)
				val res = BlindTrackerAutoId.solveFromCapture(
					n = blind.n,
					k = blind.k,
					tSec = blind.tSec,
					ph = blind.ph,
					hmdRot = blind.hmdRot,
					qBlind = blind.qBlind,
					aBlind = blind.aBlind,
					freshBlind = blind.freshBlind,
					hasHandL = blind.hasHandL,
					handPosL = blind.handPosL,
					hasHandR = blind.hasHandR,
					handPosR = blind.handPosR,
					yFloorM = 0.0,
				)
				assertTrue(res.ok, "BlindAutoId failed for $topo at floorOffset=$floorOffsetM m")
				assertTrue(res.lrConfident, "$topo snrLr=${res.snrLr} expected lrConfident=true at floorOffset=$floorOffsetM m")
				assertTrue(res.snrLr >= 15.0, "$topo snrLr=${res.snrLr} < 15 at floorOffset=$floorOffsetM m")
				assertNull(res.promptMessage, "$topo unexpected prompt at floorOffset=$floorOffsetM m")
				assertTrue(res.swapCandidates.isEmpty())
				for (bi in 0 until blind.k) {
					assertEquals(
						blind.trueRoles[bi],
						res.predictedRoles[bi],
						"$topo role mismatch at floorOffset=$floorOffsetM m, slot $bi",
					)
				}
				if (topo == Topology.T9) {
					assertTrue(res.armLrConfident, "9T armLrConfident must be true at floorOffset=$floorOffsetM m")
				}

				val cleanSwaps = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
					n = cap.n,
					tSec = cap.tSec,
					ph = cap.ph,
					hmdRot = cap.hmdRot,
					connMask = cap.connMask,
					freshMask = cap.freshMask,
					qRaw = cap.qRaw9x4,
					aRaw = cap.aRaw9x3,
					hasHandL = if (useHands) cap.hasHandL else null,
					handPosL = if (useHands) cap.handPosL else null,
					hasHandR = if (useHands) cap.hasHandR else null,
					handPosR = if (useHands) cap.handPosR else null,
					yFloorM = 0.0,
				)
				assertTrue(
					cleanSwaps.isEmpty(),
					"Clean $topo at floorOffset=$floorOffsetM m (yFloorM=0.0) produced false swaps: $cleanSwaps",
				)
			}

			// Swapped captures must still be caught cleanly under yFloorM = 0.0 at all floor shifts
			val swapPairs = listOf(
				IkDefaults.IMU_L_THIGH to IkDefaults.IMU_R_THIGH,
				IkDefaults.IMU_L_SHIN to IkDefaults.IMU_R_SHIN,
				IkDefaults.IMU_HIP to IkDefaults.IMU_CHEST,
				IkDefaults.IMU_L_UA to IkDefaults.IMU_R_UA,
			)
			for ((roleA, roleB) in swapPairs) {
				val swapped = swapSoaRoles(cap9, roleA, roleB)
				val detected = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
					n = swapped.n,
					tSec = swapped.tSec,
					ph = swapped.ph,
					hmdRot = swapped.hmdRot,
					connMask = swapped.connMask,
					freshMask = swapped.freshMask,
					qRaw = swapped.qRaw9x4,
					aRaw = swapped.aRaw9x3,
					hasHandL = swapped.hasHandL,
					handPosL = swapped.handPosL,
					hasHandR = swapped.hasHandR,
					handPosR = swapped.handPosR,
					yFloorM = 0.0,
				)
				assertTrue(
					detected.any { (it.roleA == roleA && it.roleB == roleB) || (it.roleA == roleB && it.roleB == roleA) },
					"Swap $roleA<->$roleB missed at floorOffset=$floorOffsetM m (yFloorM=0.0): $detected",
				)
			}
		}
	}

	@Test
	fun testLiveGuardianFloorStepDown50CmAndUp50CmRecoveryAcrossAllFiveModules() {
		val h = createLiveHarness()
		try {
			// Phase A: Upright standing at 0 cm (ph.y = 1.65 m)
			// Pre-warm AH 5 Hz/25 Hz rings for 22 s, then run 3 s with LegTweaks calibrated at 0 cm
			stepFiveModules(h, 22.0, stepLegRig = false) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
			h.legRig.hmd.position = Vector3(0f, 1.65f, 0f)
			h.legRig.hpm.update()
			h.skel.resetTrackersFull("guardian-stand-0cm")
			stepFiveModules(h, 2.9, stepLegRig = true) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
			stepFiveModules(h, 0.1, stepLegRig = true) { _, _ ->
				LivePose(Vector3(0f, 1.65f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}

			val snapA = h.ah.runInferenceCycleOnce()
			assertTrue(h.est.getYStandRefForTest() in 1.55..1.75)
			assertTrue(h.ome.getYStandEmaForTest() in 1.55..1.75)
			assertTrue(snapA.standingHmdY in 1.55..1.75)
			assertTrue(h.spine.getStandingHmdYForTest() in 1.55f..1.75f)
			assertTrue(h.legRig.hpm.skeleton.legTweaks.floorLevel in -0.05f..0.05f)
			assertTrue(h.legRig.hpm.skeleton.legTweaks.isStandingActiveForTest())
			assertEquals(LegTweaksBuffer.LOCKED, h.legRig.hpm.skeleton.legTweaks.bufferHead.leftLegState)

			// Phase B: Sudden -50 cm Guardian step (ph.y = 1.15 m) with natural head sway (NO manual reset)
			stepFiveModules(h, 2.8, stepLegRig = true) { _, tAbs -> naturalSwayPose(1.15, tAbs) }
			val nUpdatesPostRecovB = h.est.nUpdates
			val activeSecPostRecovB = h.ome.activeStandingSec

			// 1.0 s post-recovery window (total 3.8 s <= 4.0 s): gentle upright walk for ome/est/ah/spine,
			// calm stand for LegTweaks lock verification
			stepFiveModules(h, 0.9, stepLegRig = true) { tl, tAbs -> naturalSwayPose(1.15, tAbs, walkAmpZ = 0.22 * sin(PI * tl)) }
			stepFiveModules(h, 0.1, stepLegRig = true) { _, _ ->
				LivePose(Vector3(0f, 1.15f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}

			val snapB = h.ah.runInferenceCycleOnce()
			val lt = h.skel.legTweaks
			assertTrue(h.est.getYStandRefForTest() in 1.05..1.25, "EST failed -50 cm recovery: ${h.est.getYStandRefForTest()}")
			assertTrue(h.est.nUpdates > nUpdatesPostRecovB, "EST nUpdates must keep increasing after -50 cm recovery")
			assertTrue(h.ome.getYStandEmaForTest() in 1.05..1.25, "OME failed -50 cm recovery: ${h.ome.getYStandEmaForTest()}")
			assertTrue(h.ome.activeStandingSec > activeSecPostRecovB, "OME activeStandingSec must increase after -50 cm recovery")
			assertTrue(snapB.standingHmdY in 1.05..1.25, "AH standingHmdY failed -50 cm recovery: ${snapB.standingHmdY}")
			assertTrue(snapB.state != "PAUSED_POSTURE", "AH must not remain PAUSED_POSTURE after -50 cm recovery: ${snapB.state}")
			// Under symmetric tau=1.5 s uprightness EMA, 1.3 s upright after the 2.5 s -50 cm dwell yields ~0.658 > UPRIGHT_FRAC_MIN (0.45)
			assertTrue(snapB.uprightFrac >= 0.60, "AH uprightFrac expected >= 0.60 after -50 cm recovery (tau=1.5 s EMA), got ${snapB.uprightFrac}")
			assertTrue(h.spine.getStandingHmdYForTest() in 1.05f..1.25f, "Spine failed -50 cm recovery: ${h.spine.getStandingHmdYForTest()}")
			assertTrue(h.spine.floorTransitionGain > 0.95f, "Spine floorTransitionGain must be > 0.95f, got ${h.spine.floorTransitionGain}")
			assertTrue(lt.floorLevel in -0.58f..-0.42f, "LegTweaks floorLevel failed -50 cm recovery: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest(), "LegTweaks must remain standing-active after -50 cm recovery")
			assertTrue(lt.getStandingBlendForTest() > 0.95f, "LegTweaks standingBlend must be > 0.95f, got ${lt.getStandingBlendForTest()}")
			assertEquals(LegTweaksBuffer.LOCKED, lt.bufferHead.leftLegState, "LegTweaks left foot must lock cleanly after -50 cm recovery")
			assertEquals(LegTweaksBuffer.LOCKED, lt.bufferHead.rightLegState, "LegTweaks right foot must lock cleanly after -50 cm recovery")

			// Phase C: Sudden +50 cm Guardian step back to 1.65 m (NO manual reset)
			stepFiveModules(h, 2.8, stepLegRig = true) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
			val nUpdatesPostRecovC = h.est.nUpdates
			val activeSecPostRecovC = h.ome.activeStandingSec

			stepFiveModules(h, 0.9, stepLegRig = true) { tl, tAbs -> naturalSwayPose(1.65, tAbs, walkAmpZ = 0.22 * sin(PI * tl)) }
			stepFiveModules(h, 0.1, stepLegRig = true) { _, _ ->
				LivePose(Vector3(0f, 1.65f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}

			val snapC = h.ah.runInferenceCycleOnce()
			assertTrue(h.est.getYStandRefForTest() in 1.55..1.75, "EST failed +50 cm recovery: ${h.est.getYStandRefForTest()}")
			assertTrue(h.est.nUpdates > nUpdatesPostRecovC, "EST nUpdates must increase after +50 cm recovery")
			assertTrue(h.ome.getYStandEmaForTest() in 1.55..1.75, "OME failed +50 cm recovery: ${h.ome.getYStandEmaForTest()}")
			assertTrue(h.ome.activeStandingSec > activeSecPostRecovC, "OME activeStandingSec must increase after +50 cm recovery")
			assertTrue(snapC.standingHmdY in 1.55..1.75, "AH standingHmdY failed +50 cm recovery: ${snapC.standingHmdY}")
			assertTrue(snapC.state != "PAUSED_POSTURE", "AH must not be PAUSED_POSTURE after +50 cm recovery: ${snapC.state}")
			assertTrue(snapC.uprightFrac >= 0.90, "AH uprightFrac expected >= 0.90 after +50 cm recovery, got ${snapC.uprightFrac}")
			assertTrue(h.spine.getStandingHmdYForTest() in 1.55f..1.75f, "Spine failed +50 cm recovery: ${h.spine.getStandingHmdYForTest()}")
			assertTrue(h.spine.floorTransitionGain > 0.95f)
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel failed +50 cm recovery: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest())
			assertTrue(lt.getStandingBlendForTest() > 0.95f)
			assertEquals(LegTweaksBuffer.LOCKED, lt.bufferHead.leftLegState)
			assertEquals(LegTweaksBuffer.LOCKED, lt.bufferHead.rightLegState)
		} finally {
			h.skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testNegativeControlsZeroFalseReanchorAcrossAllFiveModules() {
		fun runNegativeCase(
			label: String,
			durationS: Double,
			expectLegStandingActive: Boolean,
			expectAhOffHeadPause: Boolean,
			poseAt: (tLocal: Double, tAbs: Double) -> LivePose,
		) {
			val h = createLiveHarness()
			try {
				// Lock standing baseline at 1.65 m across all 5 modules
				stepFiveModules(h, 22.0, stepLegRig = false) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
				h.legRig.hmd.position = Vector3(0f, 1.65f, 0f)
				h.legRig.hpm.update()
				h.skel.resetTrackersFull("neg-baseline-$label")
				stepFiveModules(h, 3.0, stepLegRig = true) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
				assertTrue(h.legRig.hpm.skeleton.legTweaks.floorLevel in -0.05f..0.05f)

				// Run negative control well past 2.5 s dwell (>= 6 s)
				stepFiveModules(h, durationS, stepLegRig = true, poseAt = poseAt)
				val snap = h.ah.runInferenceCycleOnce()
				val lt = h.skel.legTweaks

				assertTrue(h.est.getYStandRefForTest() >= 1.58, "$label: EST false re-anchor (${h.est.getYStandRefForTest()})")
				assertTrue(h.ome.getYStandEmaForTest() >= 1.58, "$label: OME false re-anchor (${h.ome.getYStandEmaForTest()})")
				assertTrue(snap.standingHmdY >= 1.58, "$label: AH false re-anchor (${snap.standingHmdY})")
				assertTrue(h.spine.getStandingHmdYForTest() >= 1.58f, "$label: Spine false re-anchor (${h.spine.getStandingHmdYForTest()})")
				assertTrue(lt.floorLevel in -0.05f..0.05f, "$label: LegTweaks false floor shift (${lt.floorLevel})")
				if (!expectLegStandingActive) {
					assertFalse(lt.isStandingActiveForTest(), "$label: LegTweaks must deactivate standing")
				}
				if (expectAhOffHeadPause) {
					assertTrue(h.ps.hmdOffHead, "$label: PostureAndStandingState must flag hmdOffHead")
					assertTrue(h.ah.isHmdOffHeadLatest(), "$label: AutoHeading must flag isHmdOffHeadLatest()")
					assertEquals("PAUSED_POSTURE", snap.state, "$label: AutoHeading must enter PAUSED_POSTURE")
				}
			} finally {
				h.skel.ikHeadingManager.shutdown()
			}
		}

		// 1a. Chair sitting (thighs pitched forward 85 deg, shins vertical, ph.y = 1.15 m with head sway)
		val qSitBoth = Array(9) { k ->
			if (k == 3 || k == 4) pitchX(85.0) else Quaternion.IDENTITY
		}
		runNegativeCase("chair_sit", durationS = 7.0, expectLegStandingActive = false, expectAhOffHeadPause = false) { _, tAbs ->
			val base = naturalSwayPose(1.15, tAbs)
			LivePose(base.pHmd, base.qHmd, qSitBoth)
		}

		// 1b. One-leg-extended chair sitting (L_TH 85 deg, L_SH 80 deg extended, R_TH/R_SH 0 deg vertical, ph.y = 1.15 m)
		val qSitOneLeg = Array(9) { k ->
			when (k) {
				3 -> pitchX(85.0)
				5 -> pitchX(80.0)
				else -> Quaternion.IDENTITY
			}
		}
		runNegativeCase("chair_sit_one_leg_ext", durationS = 7.0, expectLegStandingActive = false, expectAhOffHeadPause = false) { _, tAbs ->
			val base = naturalSwayPose(1.15, tAbs)
			LivePose(base.pHmd, base.qHmd, qSitOneLeg)
		}

		// 2. Kneeling (shins pitched -85 deg backward horizontal, ph.y = 1.05 m with head sway)
		val qKneel = Array(9) { k ->
			if (k == 5 || k == 6) pitchX(-85.0) else Quaternion.IDENTITY
		}
		runNegativeCase("kneeling", durationS = 7.0, expectLegStandingActive = false, expectAhOffHeadPause = false) { _, tAbs ->
			val base = naturalSwayPose(1.05, tAbs)
			LivePose(base.pHmd, base.qHmd, qKneel)
		}

		// 3. Lying (torso + thighs + shins pitched -85 deg horizontal, ph.y = 0.30 m with head sway)
		val qLie = Array(9) { k ->
			if (k in 0..6) pitchX(-85.0) else Quaternion.IDENTITY
		}
		runNegativeCase("lying", durationS = 7.0, expectLegStandingActive = false, expectAhOffHeadPause = false) { _, tAbs ->
			val base = naturalSwayPose(0.30, tAbs)
			LivePose(base.pHmd, base.qHmd, qLie)
		}

		// 4. HMD-on-table (frozen HMD at (0.3, 1.15, -0.5) while upright body sways/rotates; 0.85 m covered in Test 5)
		val tableY = 1.15
		val pTable = Vector3(0.3f, tableY.toFloat(), -0.5f)
		runNegativeCase("hmd_on_table_$tableY", durationS = 18.0, expectLegStandingActive = true, expectAhOffHeadPause = true) { _, tAbs ->
			val qBody = yawY(25.0 * sin(1.8 * tAbs))
			val acc = DoubleArray(27)
			acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
			LivePose(pTable, Quaternion.IDENTITY, Array(9) { qBody }, acc)
		}
	}

	private class CoupledSkeletonRig(
		val hpm: dev.slimevr.tracking.processor.HumanPoseManager,
		val skel: dev.slimevr.tracking.processor.skeleton.HumanSkeleton,
		val head: dev.slimevr.tracking.trackers.Tracker,
		val hip: dev.slimevr.tracking.trackers.Tracker,
		val waist: dev.slimevr.tracking.trackers.Tracker,
		val chest: dev.slimevr.tracking.trackers.Tracker,
		val lThigh: dev.slimevr.tracking.trackers.Tracker,
		val rThigh: dev.slimevr.tracking.trackers.Tracker,
		val lShin: dev.slimevr.tracking.trackers.Tracker,
		val rShin: dev.slimevr.tracking.trackers.Tracker,
		val lFoot: dev.slimevr.tracking.trackers.Tracker,
		val rFoot: dev.slimevr.tracking.trackers.Tracker,
		val lUpperArm: dev.slimevr.tracking.trackers.Tracker,
		val rUpperArm: dev.slimevr.tracking.trackers.Tracker,
		var simNowNs: Long = 1_000_000_000_000L,
		var tLiveSec: Double = 0.0,
		var maxStretchMm: Double = 0.0,
	)

	private fun createCoupledSkeletonRig(scale: Float = 1.0f): CoupledSkeletonRig {
		var nextId = 9000
		fun makeImu(name: String, pos: dev.slimevr.tracking.trackers.TrackerPosition): dev.slimevr.tracking.trackers.Tracker = dev.slimevr.tracking.trackers.Tracker(
			device = null,
			id = nextId++,
			name = name,
			displayName = name,
			trackerPosition = pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			imuType = dev.slimevr.tracking.trackers.udp.IMUType.BNO085,
			allowReset = true,
			allowMounting = true,
			needReset = false,
			trackRotDirection = false,
		).apply {
			status = dev.slimevr.tracking.trackers.TrackerStatus.OK
		}

		val head = dev.slimevr.tracking.trackers.Tracker(
			device = null,
			id = nextId++,
			name = "coupled-head",
			displayName = "coupled-head",
			trackerPosition = dev.slimevr.tracking.trackers.TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			allowReset = true,
			isHmd = true,
			needReset = false,
			trackRotDirection = false,
		).apply {
			status = dev.slimevr.tracking.trackers.TrackerStatus.OK
		}
		val hip = makeImu("coupled-hip", dev.slimevr.tracking.trackers.TrackerPosition.HIP)
		val waist = makeImu("coupled-waist", dev.slimevr.tracking.trackers.TrackerPosition.WAIST)
		val chest = makeImu("coupled-chest", dev.slimevr.tracking.trackers.TrackerPosition.CHEST)
		val lThigh = makeImu("coupled-lthigh", dev.slimevr.tracking.trackers.TrackerPosition.LEFT_UPPER_LEG)
		val rThigh = makeImu("coupled-rthigh", dev.slimevr.tracking.trackers.TrackerPosition.RIGHT_UPPER_LEG)
		val lShin = makeImu("coupled-lshin", dev.slimevr.tracking.trackers.TrackerPosition.LEFT_LOWER_LEG)
		val rShin = makeImu("coupled-rshin", dev.slimevr.tracking.trackers.TrackerPosition.RIGHT_LOWER_LEG)
		val lFoot = makeImu("coupled-lfoot", dev.slimevr.tracking.trackers.TrackerPosition.LEFT_FOOT)
		val rFoot = makeImu("coupled-rfoot", dev.slimevr.tracking.trackers.TrackerPosition.RIGHT_FOOT)
		val lUpperArm = makeImu("coupled-luarm", dev.slimevr.tracking.trackers.TrackerPosition.LEFT_UPPER_ARM)
		val rUpperArm = makeImu("coupled-ruarm", dev.slimevr.tracking.trackers.TrackerPosition.RIGHT_UPPER_ARM)

		val offsets = java.util.EnumMap<dev.slimevr.tracking.processor.config.SkeletonConfigOffsets, Float>(
			dev.slimevr.tracking.processor.config.SkeletonConfigOffsets::class.java,
		)
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.NECK] = 0.10f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.UPPER_CHEST] = 0.16f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.CHEST] = 0.16f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.WAIST] = 0.20f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.HIP] = 0.04f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.UPPER_LEG] = 0.42f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.LOWER_LEG] = 0.50f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.HIPS_WIDTH] = 0.26f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.SHOULDERS_WIDTH] = 0.35f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.UPPER_ARM] = 0.26f * scale
		offsets[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.LOWER_ARM] = 0.26f * scale

		val trackers = listOf(head, hip, waist, chest, lThigh, rThigh, lShin, rShin, lFoot, rFoot, lUpperArm, rUpperArm)
		val hpm = dev.slimevr.tracking.processor.HumanPoseManager(trackers, offsets)
		val skel = hpm.skeleton
		skel.legTweaks.setConfig(dev.slimevr.config.LegTweaksConfig())
		skel.legTweaks.setStepDtOverrideForTest(0.02f)
		skel.ikHeadingManager.autoHeading.setSeatedDriftEnabledState(false)
		return CoupledSkeletonRig(
			hpm = hpm,
			skel = skel,
			head = head,
			hip = hip,
			waist = waist,
			chest = chest,
			lThigh = lThigh,
			rThigh = rThigh,
			lShin = lShin,
			rShin = rShin,
			lFoot = lFoot,
			rFoot = rFoot,
			lUpperArm = lUpperArm,
			rUpperArm = rUpperArm,
		)
	}

	private fun measureMaxBoneStretchMm(skel: dev.slimevr.tracking.processor.skeleton.HumanSkeleton): Double {
		val bones = arrayOf(
			skel.headBone,
			skel.neckBone,
			skel.upperChestBone,
			skel.chestBone,
			skel.waistBone,
			skel.hipBone,
			skel.leftHipBone,
			skel.rightHipBone,
			skel.leftUpperLegBone,
			skel.rightUpperLegBone,
			skel.leftLowerLegBone,
			skel.rightLowerLegBone,
			skel.leftFootBone,
			skel.rightFootBone,
			skel.leftUpperArmBone,
			skel.rightUpperArmBone,
			skel.leftLowerArmBone,
			skel.rightLowerArmBone,
		)
		var maxMm = 0.0
		for (bone in bones) {
			val spanM = (bone.getTailPosition() - bone.getPosition()).len().toDouble()
			val stretchMm = kotlin.math.abs(spanM - bone.length.toDouble()) * 1000.0
			if (stretchMm > maxMm) maxMm = stretchMm
		}
		return maxMm
	}

	private fun stepCoupledSkeleton(
		rig: CoupledSkeletonRig,
		durationS: Double,
		dt: Double = 0.02,
		poseAt: (tLocal: Double, tAbs: Double) -> LivePose,
	) {
		val dtNs = (dt * 1e9 + 0.5).toLong()
		val nSteps = (durationS / dt).toInt()
		val inferPeriod = (3.5 / dt + 0.5).toInt()
		val ikm = rig.skel.ikHeadingManager
		for (step in 0 until nSteps) {
			val tLocal = step * dt
			val tAbs = rig.tLiveSec
			rig.simNowNs += dtNs
			val pose = poseAt(tLocal, tAbs)
			rig.head.position = pose.pHmd
			rig.head.setRotation(pose.qHmd)
			rig.hip.setRotation(pose.qImu9[0])
			rig.waist.setRotation(pose.qImu9[1])
			rig.chest.setRotation(pose.qImu9[2])
			rig.lThigh.setRotation(pose.qImu9[3])
			rig.rThigh.setRotation(pose.qImu9[4])
			rig.lShin.setRotation(pose.qImu9[5])
			rig.rShin.setRotation(pose.qImu9[6])
			rig.lUpperArm.setRotation(pose.qImu9[7])
			rig.rUpperArm.setRotation(pose.qImu9[8])
			rig.lFoot.setRotation(Quaternion.IDENTITY)
			rig.rFoot.setRotation(Quaternion.IDENTITY)
			fun accVec(slot: Int) = Vector3(
				pose.aWorld27[slot * 3 + 0].toFloat(),
				pose.aWorld27[slot * 3 + 1].toFloat(),
				pose.aWorld27[slot * 3 + 2].toFloat(),
			)
			rig.hip.setAcceleration(accVec(0))
			rig.waist.setAcceleration(accVec(1))
			rig.chest.setAcceleration(accVec(2))
			rig.lThigh.setAcceleration(accVec(3))
			rig.rThigh.setAcceleration(accVec(4))
			rig.lShin.setAcceleration(accVec(5))
			rig.rShin.setAcceleration(accVec(6))
			rig.lUpperArm.setAcceleration(accVec(7))
			rig.rUpperArm.setAcceleration(accVec(8))

			rig.skel.updatePose(rig.simNowNs)
			val stretchMm = measureMaxBoneStretchMm(rig.skel)
			if (stretchMm > rig.maxStretchMm) rig.maxStretchMm = stretchMm

			val tickIdx = (tAbs / dt + 0.5).toInt()
			if (tickIdx > 0 && (tickIdx % inferPeriod) == 0 && ikm.autoHeading.getRing5CountForTest() >= AutoHeadingRecovery.MIN_5HZ_FRAMES) {
				ikm.autoHeading.runInferenceCycleOnce()
			}
			rig.tLiveSec += dt
		}
	}

	@Test
	fun testCoupledIkHeadingManagerAndHumanSkeletonFloorRobustness() {
		// Part A: Full coupled IkHeadingManager + HumanSkeleton (~1.58 m bone sum, 1.60 m eye height)
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			val ikm = rig.skel.ikHeadingManager
			val est = ikm.trackerPositionEstimator
			val ome = ikm.onlineMounting
			val ah = ikm.autoHeading
			val spine = ikm.analyticalSpine
			val lt = rig.skel.legTweaks

			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.skel.updatePose(rig.simNowNs)
			rig.skel.resetTrackersFull("coupled-stand-0cm")

			// 22 s pre-warm + 1 s upright sway + 0.6 s forward bow (triggers active M2c Cosserat spine IK)
			stepCoupledSkeleton(rig, 22.4) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			stepCoupledSkeleton(rig, 0.6) { _, tAbs ->
				val base = naturalSwayPose(1.58, tAbs)
				val qImu = base.qImu9.copyOf()
				qImu[2] = pitchX(28.0)
				LivePose(base.pHmd, pitchX(20.0), qImu, base.aWorld27)
			}
			assertTrue(spine.isActive, "Coupled AnalyticalSmoothSpine should activate during forward bow")
			stepCoupledSkeleton(rig, 0.6) { _, tAbs -> naturalSwayPose(1.58, tAbs) }

			val snap0 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 1.48..1.68)
			assertTrue(ome.getYStandEmaForTest() in 1.48..1.68)
			assertTrue(snap0.standingHmdY in 1.48..1.68)
			assertTrue(spine.getStandingHmdYForTest() in 1.48f..1.68f)
			assertTrue(lt.floorLevel in -0.05f..0.05f)

			// -50 cm floor jump (ph.y = 1.08 m); allow > 0.25s guard + 1.5s SVF warmup + 0.2s anchor + 2.5s dwell
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(1.08, tAbs) }
			val snapDown50 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 0.98..1.18, "EST failed -50 cm jump: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() in 0.98..1.18, "OME failed -50 cm jump: ${ome.getYStandEmaForTest()}")
			assertTrue(snapDown50.standingHmdY in 0.98..1.18, "AH failed -50 cm jump: ${snapDown50.standingHmdY}")
			assertTrue(spine.getStandingHmdYForTest() in 0.98f..1.18f, "Spine failed -50 cm jump: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in -0.58f..-0.42f, "LegTweaks failed -50 cm jump: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest())

			// +50 cm recovery back to 0 cm (ph.y = 1.58 m)
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			val snapBack0 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 1.48..1.68, "EST failed +50 cm recovery: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() in 1.48..1.68, "OME failed +50 cm recovery: ${ome.getYStandEmaForTest()}")
			assertTrue(snapBack0.standingHmdY in 1.48..1.68, "AH failed +50 cm recovery: ${snapBack0.standingHmdY}")
			assertTrue(spine.getStandingHmdYForTest() in 1.48f..1.68f, "Spine failed +50 cm recovery: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks failed +50 cm recovery: ${lt.floorLevel}")

			// +115 cm floor jump (ph.y = 2.73 m)
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(2.73, tAbs) }
			val snapUp115 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 2.63..2.83, "EST failed +115 cm jump: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() in 2.63..2.83, "OME failed +115 cm jump: ${ome.getYStandEmaForTest()}")
			assertTrue(snapUp115.standingHmdY in 2.63..2.83, "AH failed +115 cm jump: ${snapUp115.standingHmdY}")
			assertTrue(spine.getStandingHmdYForTest() in 2.63f..2.83f, "Spine failed +115 cm jump: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in 1.07f..1.23f, "LegTweaks failed +115 cm jump: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest())

			// Return to 0 cm baseline before negative controls
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			assertTrue(lt.floorLevel in -0.05f..0.05f)

			// Upright crouch negative control: torso nearly upright, knees bent (thigh +50 deg, shin -45 deg),
			// HMD lowered by -38 cm (1.20 m) for 7.0 s -> must NOT falsely re-anchor yStand downward
			val qCrouch = Array(9) { k ->
				when (k) {
					0, 1 -> pitchX(5.0)
					2 -> pitchX(12.0)
					3, 4 -> pitchX(50.0)
					5, 6 -> pitchX(-45.0)
					else -> Quaternion.IDENTITY
				}
			}
			stepCoupledSkeleton(rig, 7.0) { _, tAbs ->
				val base = naturalSwayPose(1.20, tAbs)
				LivePose(base.pHmd, base.qHmd, qCrouch, base.aWorld27)
			}
			val snapCrouch = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() >= 1.48, "Upright crouch false re-anchor in EST: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() >= 1.48, "Upright crouch false re-anchor in OME: ${ome.getYStandEmaForTest()}")
			assertTrue(snapCrouch.standingHmdY >= 1.48, "Upright crouch false re-anchor in AH: ${snapCrouch.standingHmdY}")
			assertTrue(spine.getStandingHmdYForTest() >= 1.48f, "Upright crouch false re-anchor in Spine: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "Upright crouch false floor shift in LegTweaks: ${lt.floorLevel}")

			// Re-stabilize upright 0 cm, then test live isHmdOffHeadLatest() blocking across all 5 modules:
			// 16.5 s static table pose latches isHmdOffHeadLatest() = true, followed by 4.0 s (> 2.5 s dwell)
			// of micro-jittering table HMD (< 3 cm displacement, > 1.5 cm/s speed so hmdLive/hmdMovingNow=true)
			stepCoupledSkeleton(rig, 4.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			val pTableStatic = Vector3(0.3f, 0.85f, -0.5f)
			stepCoupledSkeleton(rig, 16.5) { _, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				LivePose(pTableStatic, Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			val snapOffPre = ah.runInferenceCycleOnce()
			assertTrue(ikm.postureState.hmdOffHead, "Coupled PostureAndStandingState must flag hmdOffHead on table")
			assertTrue(ah.isHmdOffHeadLatest(), "Coupled AH must flag isHmdOffHeadLatest() on table")
			assertEquals("PAUSED_POSTURE", snapOffPre.state)

			stepCoupledSkeleton(rig, 4.0) { tl, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				val dy = (0.010 * sin(2.5 * tl)).toFloat()
				LivePose(Vector3(0.3f, 0.85f + dy, -0.5f), Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			val snapOffPost = ah.runInferenceCycleOnce()
			assertTrue(ikm.postureState.hmdOffHead, "Live jittering table HMD must keep postureState.hmdOffHead = true")
			assertTrue(ah.isHmdOffHeadLatest(), "Live jittering table HMD must keep isHmdOffHeadLatest() = true")
			assertTrue(est.getYStandRefForTest() >= 1.48, "EST bypassed isHmdOffHeadLatest() block: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() >= 1.48, "OME bypassed isHmdOffHeadLatest() block: ${ome.getYStandEmaForTest()}")
			assertTrue(snapOffPost.standingHmdY >= 1.48, "AH bypassed isHmdOffHeadLatest() block: ${snapOffPost.standingHmdY}")
			assertTrue(spine.getStandingHmdYForTest() >= 1.48f, "Spine bypassed isHmdOffHeadLatest() block: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks bypassed isHmdOffHeadLatest() block: ${lt.floorLevel}")

			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}

		// Part B: Short 1.30 m coupled skeleton live +115 cm floor shift
		val shortScale = 1.28f / 1.58f
		val shortRig = createCoupledSkeletonRig(scale = shortScale)
		try {
			val ikm = shortRig.skel.ikHeadingManager
			val est = ikm.trackerPositionEstimator
			val ome = ikm.onlineMounting
			val ah = ikm.autoHeading
			val spine = ikm.analyticalSpine
			val lt = shortRig.skel.legTweaks

			shortRig.head.position = Vector3(0f, 1.28f, 0f)
			shortRig.skel.updatePose(shortRig.simNowNs)
			shortRig.skel.resetTrackersFull("coupled-short-130cm")

			assertTrue(est.getExpectedEyeHeightM() in 1.28..1.32, "Expected ~1.30 m eye height, got ${est.getExpectedEyeHeightM()}")

			stepCoupledSkeleton(shortRig, 23.0) { _, tAbs -> naturalSwayPose(1.28, tAbs) }
			val snapShort0 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 1.18..1.38)
			assertTrue(ome.getYStandEmaForTest() in 1.18..1.38)
			assertTrue(snapShort0.standingHmdY in 1.18..1.38)
			assertTrue(spine.getStandingHmdYForTest() in 1.18f..1.38f)
			assertTrue(lt.floorLevel in -0.05f..0.05f)

			// Sudden +115 cm floor shift on 1.30 m skeleton (1.28 m -> 2.43 m)
			stepCoupledSkeleton(shortRig, 5.0) { _, tAbs -> naturalSwayPose(2.43, tAbs) }
			val snapShort115 = ah.runInferenceCycleOnce()
			assertTrue(est.getYStandRefForTest() in 2.33..2.53, "Short skeleton EST failed +115 cm: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() in 2.33..2.53, "Short skeleton OME failed +115 cm: ${ome.getYStandEmaForTest()}")
			assertTrue(snapShort115.standingHmdY in 2.33..2.53, "Short skeleton AH failed +115 cm: ${snapShort115.standingHmdY}")
			assertTrue(snapShort115.state != "PAUSED_POSTURE", "Short skeleton AH stuck paused: ${snapShort115.state}")
			assertTrue(spine.getStandingHmdYForTest() in 2.33f..2.53f, "Short skeleton Spine failed +115 cm: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in 1.07f..1.23f, "Short skeleton LegTweaks failed +115 cm: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest())
			assertTrue(shortRig.maxStretchMm <= 0.001, "Short skeleton bone stretch exceeded 0.001 mm: ${shortRig.maxStretchMm} mm")
		} finally {
			shortRig.skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testStaticElevatedGuardianStartupDoesNotFalselyLatchFloorLevel() {
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			rig.hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			rig.hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)
			val lt = rig.skel.legTweaks
			assertEquals(0.0f, lt.floorLevel, 1e-6f)

			// Phase 1 (5.0 s): Static elevated +60 cm Guardian startup WITHOUT resetTrackersFull() (has_full = false)
			// with pre-reset tilted legs placing raw FK feet at ~+0.59..+0.61 m
			val qPreResetTilt = Array(9) { k ->
				when (k) {
					3 -> pitchX(12.0)
					5 -> pitchX(-12.0)
					4 -> pitchX(16.0)
					6 -> pitchX(-16.0)
					else -> Quaternion.IDENTITY
				}
			}
			stepCoupledSkeleton(rig, 5.0) { _, tAbs ->
				val base = naturalSwayPose(2.15, tAbs)
				LivePose(base.pHmd, base.qHmd, qPreResetTilt, base.aWorld27)
			}
			assertTrue(
				lt.floorLevel in -0.02f..0.02f,
				"Static elevated startup must NOT falsely raise floorLevel above 0.0 m, got ${lt.floorLevel}",
			)

			// Yaw reset without resetFloorLevel(), then settle into true upright +53 cm stance
			rig.skel.resetTrackersYaw("static-elevated-yaw")
			stepCoupledSkeleton(rig, 6.0) { _, tAbs -> naturalSwayPose(2.11, tAbs) }

			val fkFootL = rig.skel.leftFootTrackerBone.getTailPosition()
			val fkFootR = rig.skel.rightFootTrackerBone.getTailPosition()
			val fkKneeL = rig.skel.leftKneeTrackerBone.getTailPosition()
			val fkKneeR = rig.skel.rightKneeTrackerBone.getTailPosition()
			val outFootL = rig.skel.computedLeftFootTracker!!.position
			val outFootR = rig.skel.computedRightFootTracker!!.position
			val outKneeL = rig.skel.computedLeftKneeTracker!!.position
			val outKneeR = rig.skel.computedRightKneeTracker!!.position

			assertTrue(
				lt.floorLevel in -0.02f..0.02f,
				"Post-reset +53 cm stance must preserve floorLevel ~0.0 m without over-clipping, got ${lt.floorLevel}",
			)
			assertTrue(
				abs(outFootL.y - fkFootL.y) < 0.002f && abs(outFootR.y - fkFootR.y) < 0.002f,
				"Static elevated startup caused false foot clipping: out=(${outFootL.y}, ${outFootR.y}) vs fk=(${fkFootL.y}, ${fkFootR.y})",
			)
			assertTrue(
				abs(outKneeL.y - fkKneeL.y) < 0.002f && abs(outKneeR.y - fkKneeR.y) < 0.002f,
				"Static elevated startup caused false knee clipping: out=(${outKneeL.y}, ${outKneeR.y}) vs fk=(${fkKneeL.y}, ${fkKneeR.y})",
			)
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testMidSessionDrop77CmRecoversWithStaticPostJumpHmdAndLowestFootAnchor() {
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			rig.hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			rig.hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)
			val lt = rig.skel.legTweaks

			// Phase 1: Establish 0 cm standing baseline
			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.skel.updatePose(rig.simNowNs)
			rig.skel.resetTrackersFull("stand-0cm-baseline")
			stepCoupledSkeleton(rig, 3.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			assertTrue(lt.floorLevel in -0.05f..0.05f, "Baseline floorLevel expected ~0.0 m, got ${lt.floorLevel}")

			// Phase 2 (4.0 s): Sudden -77 cm Guardian floor drop (hmd.y = 0.81 m) with static post-jump HMD
			// (dp = 0.4 mm peak-to-peak) and slightly tilted right leg (L = -0.770 m, R = -0.743 m)
			val qAsym = Array(9) { k ->
				when (k) {
					4 -> pitchX(14.0)
					6 -> pitchX(-14.0)
					else -> Quaternion.IDENTITY
				}
			}
			stepCoupledSkeleton(rig, 4.0) { tl, _ ->
				val dx = (0.0002 * sin(2.0 * tl)).toFloat()
				LivePose(Vector3(dx, 0.81f, 0f), Quaternion.IDENTITY, qAsym)
			}

			val fkFootL = rig.skel.leftFootTrackerBone.getTailPosition()
			val fkFootR = rig.skel.rightFootTrackerBone.getTailPosition()
			val outFootL = rig.skel.computedLeftFootTracker!!.position
			val outFootR = rig.skel.computedRightFootTracker!!.position

			assertTrue(
				lt.floorLevel in -0.78f..-0.76f,
				"LegTweaks must recover -77 cm drop even with static post-jump HMD (dp = 0.4 mm), got ${lt.floorLevel}",
			)
			assertTrue(
				abs(lt.floorLevel - (-0.77f)) < 0.005f,
				"Floor recovery must anchor to lowest planted foot (-0.770 m), got ${lt.floorLevel}",
			)
			assertTrue(lt.isStandingActiveForTest(), "LegTweaks must remain standing-active after -77 cm drop")
			assertTrue(lt.getStandingBlendForTest() > 0.95f, "LegTweaks standingBlend must be > 0.95f")
			assertTrue(
				abs(outFootL.y - fkFootL.y) < 0.002f && abs(outFootR.y - fkFootR.y) < 0.002f,
				"Recovered feet must match FK without upward bias: out=(${outFootL.y}, ${outFootR.y}) vs fk=(${fkFootL.y}, ${fkFootR.y})",
			)
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSlowTorsoTurnWithFrozenTableHmdBlocksFloorRecovery() {
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			val ikm = rig.skel.ikHeadingManager
			val lt = rig.skel.legTweaks
			// Disable SHARK master so PostureAndStandingState's 5.0 s native hmdOffHead detector does not mask
			// LegTweaks's own bodyTurnWhileHmdFrozenDeg > 10.0 deg frozen-table-HMD guard.
			ikm.applyConfigToModules(IkHeadingConfig(sharkEnabled = false))
			rig.hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			rig.hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)

			// Phase 1 (3.0 s): Establish 0 cm standing baseline while HMD moves normally
			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.skel.updatePose(rig.simNowNs)
			rig.skel.resetTrackersFull("slow-turn-table-baseline")
			stepCoupledSkeleton(rig, 3.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			assertTrue(lt.floorLevel in -0.05f..0.05f, "Baseline floorLevel expected ~0.0 m, got ${lt.floorLevel}")

			// Switch LegTweaks & coupled stepping to 200 Hz (0.025 deg/tick at 5 deg/s, where Float acos quantizes to 0)
			val dt200 = 0.005
			lt.setStepDtOverrideForTest(dt200.toFloat())
			val pTable = Vector3(0.3f, 0.85f, -0.5f)

			// Phase 2 (6.0 s @ 200 Hz): Frozen table HMD while torso turns slowly at 5.0 deg/s with slight knee bend
			// (strictUpright=true, veryUpright=false so dwell does not arm while bodyTurnWhileHmdFrozenDeg builds > 10 deg)
			stepCoupledSkeleton(rig, 6.0, dt = dt200) { tl, _ ->
				val yawDeg = 5.0 * tl
				val qBody = yawY(yawDeg)
				val qTh = eulerDegYzx(yawDeg, 20.0, 0.0)
				val qSh = eulerDegYzx(yawDeg, -20.0, 0.0)
				val qImu = Array(9) { k ->
					when (k) {
						3, 4 -> qTh
						5, 6 -> qSh
						else -> qBody
					}
				}
				LivePose(pTable, Quaternion.IDENTITY, qImu)
			}

			// Phase 3 (3.0 s @ 200 Hz): Same frozen table HMD and continuous 5.0 deg/s turn, now standing straight
			// (veryUpright=true for > 1.5 s dwell, minFootY ~ -0.73 m, AH off-head guard still false < 15 s)
			stepCoupledSkeleton(rig, 3.0, dt = dt200) { tl, _ ->
				val qBody = yawY(30.0 + 5.0 * tl)
				LivePose(pTable, Quaternion.IDENTITY, Array(9) { qBody })
			}
			ikm.autoHeading.runInferenceCycleOnce()

			assertFalse(
				ikm.postureState.hmdOffHead,
				"SHARK master disabled -> PostureAndStandingState off-head guard stays false so LegTweaks table guard is tested directly",
			)
			assertFalse(
				ikm.autoHeading.isHmdOffHeadLatest(),
				"SHARK master disabled -> AH off-head guard stays false so LegTweaks table guard is tested directly",
			)
			assertTrue(
				lt.floorLevel in -0.05f..0.05f,
				"Slow 5 deg/s @ 200 Hz torso turn on frozen table HMD must block false -73 cm recovery, got ${lt.floorLevel}",
			)
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Invariant (Tier A acyclic off-head): With AutoHeadingRecovery disabled, PostureAndStandingState
	 * detects a table HMD natively and blocks false downward floor/yStand re-anchoring across OTPE,
	 * OME, AnalyticalSmoothSpine, and LegTweaks.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun testAcyclicOffHeadBlocksFloorReanchorWhenAutoHeadingDisabled() {
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			val ikm = rig.skel.ikHeadingManager
			val est = ikm.trackerPositionEstimator
			val ome = ikm.onlineMounting
			val spine = ikm.analyticalSpine
			val lt = rig.skel.legTweaks

			rig.hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			rig.hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)
			ikm.autoHeading.setEnabledState(false)
			assertFalse(ikm.autoHeading.enabled, "AutoHeadingRecovery must be disabled")

			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.skel.updatePose(rig.simNowNs)
			rig.skel.resetTrackersFull("acyclic-offhead-baseline")

			// Establish 1.58 m standing baseline
			stepCoupledSkeleton(rig, 4.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			assertTrue(ikm.postureState.yStandM in 1.48..1.68)
			assertTrue(lt.floorLevel in -0.05f..0.05f)
			assertFalse(ikm.postureState.hmdOffHead)

			// 16.5 s static table pose latches postureState.hmdOffHead = true without AHR
			val pTableStatic = Vector3(0.3f, 0.85f, -0.5f)
			stepCoupledSkeleton(rig, 16.5) { _, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				LivePose(pTableStatic, Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			assertTrue(ikm.postureState.hmdOffHead, "PostureAndStandingState must flag hmdOffHead with AHR disabled")

			// 4.0 s micro-jittering table HMD (> 2.5 s dwell): all 4 consumers must stay blocked
			stepCoupledSkeleton(rig, 4.0) { tl, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				val dy = (0.010 * sin(2.5 * tl)).toFloat()
				LivePose(Vector3(0.3f, 0.85f + dy, -0.5f), Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			assertTrue(ikm.postureState.hmdOffHead, "Jittering table HMD must keep postureState.hmdOffHead = true with AHR disabled")
			assertTrue(est.getYStandRefForTest() >= 1.48, "OTPE bypassed acyclic hmdOffHead block: ${est.getYStandRefForTest()}")
			assertTrue(ome.getYStandEmaForTest() >= 1.48, "OME bypassed acyclic hmdOffHead block: ${ome.getYStandEmaForTest()}")
			assertTrue(spine.getStandingHmdYForTest() >= 1.48f, "Spine bypassed acyclic hmdOffHead block: ${spine.getStandingHmdYForTest()}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks bypassed acyclic hmdOffHead block: ${lt.floorLevel}")
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}
}

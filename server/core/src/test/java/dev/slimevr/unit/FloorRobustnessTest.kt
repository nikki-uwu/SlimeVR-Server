package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.LegTweaksConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.DspFilters
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing
import dev.slimevr.tracking.processor.ik.TrackerRoles
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.ik.preprocessCapture
import dev.slimevr.tracking.processor.ik.selectStandAnchor
import dev.slimevr.tracking.processor.ik.verifyAndReassignRoles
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
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

/**
 * Comprehensive verification suite for floor-shift robustness across batch calibration
 * (`ContinuousMountingCalibrator`, `TrackerRoles`) and all 5 live runtime modules
 * (`OnlineTrackerPositionEstimator`, `OnlineMountingEstimator`, `HeadingActuator`,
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

	private fun BlindCapture.identify(seeds: IntArray = topology.slots, blindMode: Boolean = true): Pair<dev.slimevr.tracking.processor.ik.RoleCheckResult, IntArray> {
		val mask = IntArray(n)
		for (i in 0 until n) for (j in 0 until k) if (freshBlind[i * k + j]) mask[i] = mask[i] or (1 shl j)
		val input = Solver.CaptureInput(
			n, k, tSec, ph, hmdRot, mask, null, qBlind.captured(), aBlind.captured(),
			hasHandL = hasHandL, handPosL = handPosL, hasHandR = hasHandR, handPosR = handPosR, slotMapping = seeds,
		)
		val proc = checkNotNull(Solver.preprocessCapture(input))
		val result = Solver.verifyAndReassignRoles(proc, Solver.selectStandAnchor(proc, null), BooleanArray(11), blindMode, null)
		val roles = IntArray(k) { i -> result.permToCanonical.indexOf(seeds[i]) }
		return result to roles
	}

	private fun BlindSynthCapture.checkRoles(hands: Boolean = true): List<dev.slimevr.tracking.processor.ik.SwapCandidate> {
		val input = Solver.CaptureInput(
			n, 9, tSec, ph, hmdRot, connMask, freshMask, qRaw9x4.captured(), aRaw9x3.captured(),
			hasHandL = if (hands) hasHandL else null, handPosL = handPosL,
			hasHandR = if (hands) hasHandR else null, handPosR = handPosR,
		)
		val proc = checkNotNull(Solver.preprocessCapture(input))
		return Solver.verifyAndReassignRoles(proc, Solver.selectStandAnchor(proc, null), BooleanArray(11), false, null).swapCandidates
	}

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
		val ring: SharedRawPoseRing,
		val ps: PostureAndStandingState,
		val est: OnlineTrackerPositionEstimator,
		val ome: OnlineMountingEstimator,
		val ah: HeadingActuator,
		val spine: AnalyticalSmoothSpine,
		val legRig: LegRig,
	) {
		val skel: HumanSkeleton get() = legRig.hpm.skeleton
		var tLiveSec: Double = 0.0
	}

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private fun runAndSnap(ah: HeadingActuator): HeadingActuator.HeadingSnapshot {
			ah.runFastObserverCycleOnce(true)
			ah.refreshSnapshot()
			return ah.lastSnapshot
		}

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
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tSec, 0.15, aWorld)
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
			val slots = topology.slots.copyOf()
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
			for (s in topology.slots) {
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
		val ring = SharedRawPoseRing()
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
		val ah = HeadingActuator(est).apply {
			setEnabledState(true)
			setSeatedDriftEnabledState(false)
		}
		val spine = AnalyticalSmoothSpine(skeleton = null, postureState = ps)
		return LiveHarness(bus, ring, ps, est, ome, ah, spine, legRig)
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
		val bodyPhys7 = FloatArray(28)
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
			System.arraycopy(bodyRots9, 0, bodyPhys7, 0, 28)
			h.ring.ingestDirect(
				nowNs = (tAbs * 1e9).toLong() + 1_000_000_000L,
				phX = hmdPosF[0],
				phY = hmdPosF[1],
				phZ = hmdPosF[2],
				hmdW = hmdRotF[3],
				hmdX = hmdRotF[0],
				hmdY = hmdRotF[1],
				hmdZ = hmdRotF[2],
				hmdValid = true,
				hasWaist = true,
				conn = 0x1FF,
				fresh = 0x1FF,
				qRaw36 = bodyRots9,
				aRaw27 = bodyAccs9,
				qPhys28 = bodyPhys7,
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
				sharedRing = h.ring,
			)
			h.est.stepFromBus(h.bus, h.ps, dt, enforceLiveGuard = true)
			val tickIdx = (tAbs / dt + 0.5).toInt()
			val nowNs = (tAbs * 1e9).toLong() + 1_000_000_000L
			val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			h.legRig.hmd.position = ph
			h.legRig.hmd.setRotation(qh)
			h.legRig.hmd.dataTick()
			lastTickField.setLong(h.legRig.hmd, nowNs)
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
			for (tr in arrayOf(h.legRig.hip, h.legRig.waist, h.legRig.chest, h.legRig.lThigh, h.legRig.rThigh, h.legRig.lShin, h.legRig.rShin)) {
				tr.dataTick()
				lastTickField.setLong(tr, nowNs)
			}
			h.ah.ingestPreHeadingFromSkeleton(h.skel, nowNs, h.bus, h.ps)
			if (tickIdx > 0 && (tickIdx % 175) == 0) {
				h.ah.runFastObserverCycleOnce(true)
			}
			// Wire acyclic PostureAndStandingState.hmdOffHead into coupled OME ingestion;
			// est, spine, and legRig are exercised with full coupled IkHeadingManager wiring
			// in testCoupledIkHeadingManagerAndHumanSkeletonFloorRobustness().
			h.ome.stepFromBus(
				nowNs = (tAbs * 1e9).toLong() + 1_000_000_000L,
				bus = h.bus,
				posture = h.ps,
				autoHeading = h.ah,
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
		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val armsBack = Array(9) { ArmsResetModes.BACK }
		val dt = 0.02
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

		fun mul3Vec(m: DoubleArray, x: Double, y: Double, z: Double): DoubleArray = doubleArrayOf(
			m[0] * x + m[1] * y + m[2] * z,
			m[3] * x + m[4] * y + m[5] * z,
			m[6] * x + m[7] * y + m[8] * z,
		)

		// L5.7 [B1]: sub-mm / ~0.014 deg / 6e-5 m/s^2 sensor micro-sway prevents bit-identical
		// freeze/ZOH rejection in CalibV34Precond (FREEZE_MIN_S = 0.15 s) during static stands.
		fun microSwayQuat(q: Quaternion, tS: Double, seed: Int): Quaternion {
			val ph = 2.0 * PI * 0.19 * tS + seed * 1.13
			val dx = (2.5e-4 * cos(ph)).toFloat()
			val dz = (2.5e-4 * sin(ph)).toFloat()
			return (q * Quaternion(1.0f, dx, 0f, dz).unit()).unit()
		}

		fun smoothRamp(tl: Double, rampS: Double = 0.25): Double {
			val u = (tl / rampS).coerceIn(0.0, 1.0)
			return 0.5 * (1.0 - cos(PI * u))
		}

		fun smoothEnv(tl: Double, durS: Double, rampS: Double = 0.35): Double = smoothRamp(tl, rampS) * smoothRamp(durS - tl, rampS)

		// 1. Batch solveBatchWithSmartStand across static -50, 0, +50, +115 cm floor shifts
		// L5.7 [B1]/[B2]: compute physically consistent rigid-body IMU accelerations (d^2 p_trk / dt^2
		// in raw tracker world frame) and realistic sensor micro-sway across all phases.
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
			val pTrk = Array(9) { DoubleArray(nTotal * 3) }
			var idx = 0
			var t = 0.0

			val lHeadB = 0.10
			val lNeckB = 0.10
			val lHipB = 0.04
			val lWaB = 0.20
			val lChB = 0.16 + 0.16
			val lSpineB = lHipB + lWaB + lChB
			val wHipB = 0.26
			val shWB = 0.35
			val shDB = 0.08
			val lThB = 0.42
			val lLlegB = 0.50
			val hAnkB = 0.125 * lLlegB
			val lTiB = (lLlegB - hAnkB).coerceAtLeast(0.20)
			val yFloorB = standY - (hAnkB + lTiB + lThB + lSpineB + lNeckB)

			// v4.1 oracle: Z-axis rotation helper for 3D hip socket (rotY * rotZ * rotX)
			fun rotZMat(rad: Double): DoubleArray {
				val c = cos(rad)
				val s = sin(rad)
				return doubleArrayOf(
					c, -s, 0.0,
					s, c, 0.0,
					0.0, 0.0, 1.0,
				)
			}

			fun writeBatchFrame(
				hyDeg: Double,
				tpDeg: Double,
				thLDeg: Double,
				thRDeg: Double,
				shLDeg: Double,
				shRDeg: Double,
				zWalk: Double,
				kickLeft: Boolean? = null,
				hipYawLDeg: Double = 0.0,
				hipRollLDeg: Double = 0.0,
				hipYawRDeg: Double = 0.0,
				hipRollRDeg: Double = 0.0,
			) {
				val qH = eulerDegYzx(hyDeg, 0.0, 0.0)
				val rH = DoubleArray(9)
				IkMath.quatToMat3(qH, rH, 0)
				val rTor = rotXMat(-tpDeg * DEG_TO_RAD)
				// v4.1 oracle: 3D hip socket (rotY * rotZ * rotX) + true anatomical 1-DOF knee hinge
				val rThL = mul3(rotYMat(hipYawLDeg * DEG_TO_RAD), mul3(rotZMat(hipRollLDeg * DEG_TO_RAD), rotXMat(thLDeg * DEG_TO_RAD)))
				val rThR = mul3(rotYMat(hipYawRDeg * DEG_TO_RAD), mul3(rotZMat(hipRollRDeg * DEG_TO_RAD), rotXMat(thRDeg * DEG_TO_RAD)))
				val kneeFlexLRad = (thLDeg - shLDeg).coerceAtLeast(0.0) * DEG_TO_RAD
				val kneeFlexRRad = (thRDeg - shRDeg).coerceAtLeast(0.0) * DEG_TO_RAD
				val rShL = mul3(rThL, rotXMat(-kneeFlexLRad))
				val rShR = mul3(rThR, rotXMat(-kneeFlexRRad))
				val armPitchDeg = -0.7 * max(tpDeg, max(abs(thLDeg), abs(thRDeg)))
				val rArm = rotXMat(armPitchDeg * DEG_TO_RAD)

				val pHipX: Double
				val pHipY: Double
				val pHipZ: Double
				val pKnLx: Double
				val pKnLy: Double
				val pKnLz: Double
				val pKnRx: Double
				val pKnRy: Double
				val pKnRz: Double
				val pHsLx: Double
				val pHsLy: Double
				val pHsLz: Double
				val pHsRx: Double
				val pHsRy: Double
				val pHsRz: Double

				if (kickLeft != null) {
					// Stance leg stays planted at standY while kicking leg swings backward about hip socket
					pHipX = 0.0
					pHipY = yFloorB + hAnkB + lTiB + lThB
					pHipZ = 0.0
					pHsLx = -0.5 * wHipB
					pHsLy = pHipY
					pHsLz = 0.0
					pHsRx = +0.5 * wHipB
					pHsRy = pHipY
					pHsRz = 0.0
					pKnLx = pHsLx - lThB * rThL[1]
					pKnLy = pHsLy - lThB * rThL[4]
					pKnLz = pHsLz - lThB * rThL[7]
					pKnRx = pHsRx - lThB * rThR[1]
					pKnRy = pHsRy - lThB * rThR[4]
					pKnRz = pHsRz - lThB * rThR[7]
				} else {
					// v4.1 oracle: anchor pelvis height on the lower (stance) ankle so neither ankle penetrates the floor
					val dropL = lTiB * rShL[4] + lThB * rThL[4]
					val dropR = lTiB * rShR[4] + lThB * rThR[4]
					val rThAnchor = if (dropR > dropL) rThR else rThL
					val rShAnchor = if (dropR > dropL) rShR else rShL
					pHipX = 0.0
					pHipY = yFloorB + hAnkB + max(dropL, dropR)
					pHipZ = zWalk + lTiB * rShAnchor[7] + lThB * rThAnchor[7]
					pHsLx = pHipX - 0.5 * wHipB * rTor[0]
					pHsLy = pHipY - 0.5 * wHipB * rTor[3]
					pHsLz = pHipZ - 0.5 * wHipB * rTor[6]
					pHsRx = pHipX + 0.5 * wHipB * rTor[0]
					pHsRy = pHipY + 0.5 * wHipB * rTor[3]
					pHsRz = pHipZ + 0.5 * wHipB * rTor[6]
					pKnLx = pHsLx - lThB * rThL[1]
					pKnLy = pHsLy - lThB * rThL[4]
					pKnLz = pHsLz - lThB * rThL[7]
					pKnRx = pHsRx - lThB * rThR[1]
					pKnRy = pHsRy - lThB * rThR[4]
					pKnRz = pHsRz - lThB * rThR[7]
				}

				val pWaBotX = pHipX + lHipB * rTor[1]
				val pWaBotY = pHipY + lHipB * rTor[4]
				val pWaBotZ = pHipZ + lHipB * rTor[7]
				val pChBotX = pWaBotX + lWaB * rTor[1]
				val pChBotY = pWaBotY + lWaB * rTor[4]
				val pChBotZ = pWaBotZ + lWaB * rTor[7]
				val pNeckX = pChBotX + lChB * rTor[1]
				val pNeckY = pChBotY + lChB * rTor[4]
				val pNeckZ = pChBotZ + lChB * rTor[7]
				val pShLx = pNeckX - 0.5 * shWB * rTor[0] - shDB * rTor[1]
				val pShLy = pNeckY - 0.5 * shWB * rTor[3] - shDB * rTor[4]
				val pShLz = pNeckZ - 0.5 * shWB * rTor[6] - shDB * rTor[7]
				val pShRx = pNeckX + 0.5 * shWB * rTor[0] - shDB * rTor[1]
				val pShRy = pNeckY + 0.5 * shWB * rTor[3] - shDB * rTor[4]
				val pShRz = pNeckZ + 0.5 * shWB * rTor[6] - shDB * rTor[7]

				val rSegs = arrayOf(rTor, rTor, rTor, rThL, rThR, rShL, rShR, rArm, rArm)
				val anchorsX = doubleArrayOf(pHipX, pWaBotX, pChBotX, pHsLx, pHsRx, pKnLx, pKnRx, pShLx, pShRx)
				val anchorsY = doubleArrayOf(pHipY, pWaBotY, pChBotY, pHsLy, pHsRy, pKnLy, pKnRy, pShLy, pShRy)
				val anchorsZ = doubleArrayOf(pHipZ, pWaBotZ, pChBotZ, pHsLz, pHsRz, pKnLz, pKnRz, pShLz, pShRz)

				val qBase = idx * 36
				for (k in 0 until 9) {
					val rRaw = mul3(driftMat[k], mul3(rSegs[k], rmTrueT[k]))
					val qk = microSwayQuat(IkMath.mat3ToQuat(rRaw), t, k)
					qRaw[qBase + k * 4 + 0] = qk.x
					qRaw[qBase + k * 4 + 1] = qk.y
					qRaw[qBase + k * 4 + 2] = qk.z
					qRaw[qBase + k * 4 + 3] = qk.w

					val sr = strapRel[k]
					val off = mul3Vec(rSegs[k], sr[0], sr[1], sr[2])
					pTrk[k][idx * 3 + 0] = anchorsX[k] + off[0]
					pTrk[k][idx * 3 + 1] = anchorsY[k] + off[1]
					pTrk[k][idx * 3 + 2] = anchorsZ[k] + off[2]
				}

				tSec[idx] = t
				val phH = 2.0 * PI * 0.17 * t + 0.37
				val pBase = idx * 3
				hmdPos[pBase + 0] = (pNeckX + lNeckB * rH[1] - lHeadB * rH[2] + 5.0e-5 * cos(phH)).toFloat()
				hmdPos[pBase + 1] = (pNeckY + lNeckB * rH[4] - lHeadB * rH[5]).toFloat()
				hmdPos[pBase + 2] = (pNeckZ + lNeckB * rH[7] - lHeadB * rH[8] + 5.0e-5 * sin(phH)).toFloat()
				val qHLive = microSwayQuat(qH, t, 11)
				val rBase = idx * 4
				hmdRot[rBase + 0] = qHLive.x
				hmdRot[rBase + 1] = qHLive.y
				hmdRot[rBase + 2] = qHLive.z
				hmdRot[rBase + 3] = qHLive.w
				idx++
				t += dt
			}

			// Upright stand -> walking -> optional non-squat opposing kick -> 30 cm deep squats -> bows -> upright stand
			for (i in 0 until (2.5 / dt).toInt()) {
				writeBatchFrame(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
			}
			val nWalk = (6.0 / dt).toInt()
			// v4.1 oracle: asymmetric alternating L/R gait with 3D hip socket and 1-DOF knee flexion
			// (walkAlt > 0, peak ankle rate > 0.90 rad/s, stance ankle planted at floor height).
			val tHalfStride = 1.0
			for (i in 0 until nWalk) {
				val tl = i * dt
				val env = smoothEnv(tl, 6.0, 0.4)
				val zWalk = -0.35 * env * sin(1.6 * tl)
				val cyc = (tl / tHalfStride).toInt()
				val tau = (tl - cyc * tHalfStride) / tHalfStride
				val swing = env * 0.5 * (1.0 - cos(2.0 * PI * tau))
				val isLeftSwing = (cyc % 2) == 0
				val envL = if (isLeftSwing) swing else 0.0
				val envR = if (isLeftSwing) 0.0 else swing
				writeBatchFrame(
					hyDeg = 0.0,
					tpDeg = 0.0,
					thLDeg = 26.0 * envL,
					thRDeg = 26.0 * envR,
					shLDeg = -32.0 * envL,
					shRDeg = -32.0 * envR,
					zWalk = zWalk,
					hipYawLDeg = 8.0 * envL,
					hipRollLDeg = -6.0 * envL,
					hipYawRDeg = -8.0 * envR,
					hipRollRDeg = 6.0 * envR,
				)
			}
			if (includeOpposingKickForBoutFallback) {
				// L5.7 [PhysicsFirst]: physically consistent alternating single-leg standing backward kicks
				// (stance leg stays planted at standY while kicking leg lifts with knee flexion + swing accel,
				// keeping hmdY at standY so the kick is rejected as a squat while both thighs still see -48 deg).
				fun appendSingleLegKick(durS: Double, kickLeft: Boolean) {
					val nSteps = (durS / dt).toInt()
					for (i in 0 until nSteps) {
						val s = 0.5 * (1.0 - cos(2.0 * PI * (i * dt) / durS))
						if (kickLeft) {
							// v4.1 oracle: add mild 3D hip yaw/abduction during single-leg kick
							writeBatchFrame(
								0.0, 0.0, -48.0 * s, 0.0, -68.0 * s, 0.0, 0.0,
								kickLeft = true,
								hipYawLDeg = 6.0 * s,
								hipRollLDeg = -5.0 * s,
							)
						} else {
							// v4.1 oracle: add mild 3D hip yaw/abduction during single-leg kick
							writeBatchFrame(
								0.0, 0.0, 0.0, -48.0 * s, 0.0, -68.0 * s, 0.0,
								kickLeft = false,
								hipYawRDeg = -6.0 * s,
								hipRollRDeg = 5.0 * s,
							)
						}
					}
				}
				appendSingleLegKick(1.5, kickLeft = true)
				appendSingleLegKick(1.5, kickLeft = false)
				for (i in 0 until (0.5 / dt).toInt()) {
					writeBatchFrame(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
				}
			}
			for (i in 0 until (4.0 / dt).toInt()) {
				val s = 0.5 * (1.0 - cos(2.0 * PI * (i * dt) / 2.0))
				val tp = 35.0 * s
				val th = 55.0 * s
				val sh = -0.5 * th
				// v4.1 oracle: symmetric outward 3D hip yaw/abduction with 1-DOF knee flexion in squat
				writeBatchFrame(
					0.0, tp, th, th, sh, sh, 0.0,
					hipYawLDeg = 10.0 * s,
					hipRollLDeg = -7.0 * s,
					hipYawRDeg = -10.0 * s,
					hipRollRDeg = 7.0 * s,
				)
			}
			for (i in 0 until (4.0 / dt).toInt()) {
				val s = 0.5 * (1.0 - cos(2.0 * PI * (i * dt) / 2.0))
				val tp = 50.0 * s
				val th = 8.0 * s
				val sh = -4.0 * s
				writeBatchFrame(0.0, tp, th, th, sh, sh, 0.0)
			}
			for (i in 0 until (1.5 / dt).toInt()) {
				writeBatchFrame(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
			}

			val invDt2 = 1.0 / (dt * dt)
			for (i in 0 until idx) {
				val ii = i.coerceIn(1, idx - 2)
				val ti = tSec[i]
				val aBase = i * 27
				for (k in 0 until 9) {
					val pk = pTrk[k]
					val axW = (pk[(ii + 1) * 3 + 0] - 2.0 * pk[ii * 3 + 0] + pk[(ii - 1) * 3 + 0]) * invDt2
					val ayW = (pk[(ii + 1) * 3 + 1] - 2.0 * pk[ii * 3 + 1] + pk[(ii - 1) * 3 + 1]) * invDt2
					val azW = (pk[(ii + 1) * 3 + 2] - 2.0 * pk[ii * 3 + 2] + pk[(ii - 1) * 3 + 2]) * invDt2
					val aDr = mul3Vec(driftMat[k], axW, ayW, azW)
					val phA = 2.0 * PI * 0.23 * ti + k * 1.47
					aRaw[aBase + k * 3 + 0] = (aDr[0] + 6.0e-5 * cos(phA)).toFloat()
					aRaw[aBase + k * 3 + 1] = aDr[1].toFloat()
					aRaw[aBase + k * 3 + 2] = (aDr[2] + 6.0e-5 * sin(phA)).toFloat()
				}
			}

			return batchMount(
				nTotal = idx,
				tSec = tSec,
				connMask = connMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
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
		val lHipLive = STAND_165_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lWaLive = STAND_165_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lChLive = STAND_165_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble() +
			STAND_165_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val lSpineLive = lHipLive + lWaLive + lChLive
		val wHipLive = STAND_165_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
		val shWLive = STAND_165_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
		val shDLive = 0.08
		val lThLive = STAND_165_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lLlegLive = STAND_165_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val hAnkLive = 0.125 * lLlegLive
		val lTiLive = (lLlegLive - hAnkLive).coerceAtLeast(0.20)
		val hStandLive = hAnkLive + lTiLive + lThLive + lSpineLive + lNeckLive

		// v4.1 oracle: Z-axis rotation helper for live 3D hip socket (rotY * rotZ * rotX)
		fun rotZMatLive(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(
				c, -s, 0.0,
				s, c, 0.0,
				0.0, 0.0, 1.0,
			)
		}
		for (floorOffsetM in doubleArrayOf(-0.50, 0.0, 0.50)) {
			val standY = 1.60 - floorOffsetM
			val yFloorLive = standY - hStandLive
			val (skel, pair) = makeNineImuSkeleton()
			try {
				val (head, imus) = pair
				val cal = ContinuousMountingCalibrator()
				cal.start(0L)
				val nSettle = (1.0 / dt).toInt()
				val nStand = (2.5 / dt).toInt()
				val nSquats = (6.0 / dt).toInt()
				val nMarch = (7.0 / dt).toInt()
				val nEnd = (1.0 / dt).toInt()
				val nLive = nSettle + nStand + nSquats + nMarch + nEnd
				val tLive = DoubleArray(nLive) { it * dt }
				val hmdPosLive = Array(nLive) { Vector3.NULL }
				val qHLiveArr = Array(nLive) { Quaternion.IDENTITY }
				val rSegLive = Array(nLive) { Array(9) { rotXMat(0.0) } }
				val pTrkLive = Array(9) { DoubleArray(nLive * 3) }
				val rH = DoubleArray(9)

				for (i in 0 until nLive) {
					val hyDeg: Double
					val tpDeg: Double
					val rThL: DoubleArray
					val rThR: DoubleArray
					val rShL: DoubleArray
					val rShR: DoubleArray
					if (i < nSettle) {
						val rIdent = rotXMat(0.0)
						hyDeg = 20.0
						tpDeg = 0.0
						rThL = rIdent
						rThR = rIdent
						rShL = rIdent
						rShR = rIdent
					} else if (i < nSettle + nStand) {
						val tl = (i - nSettle) * dt
						val rIdent = rotXMat(0.0)
						hyDeg = 20.0 * (1.0 - smoothRamp(tl, 0.25))
						tpDeg = 0.0
						rThL = rIdent
						rThR = rIdent
						rShL = rIdent
						rShR = rIdent
					} else if (i < nSettle + nStand + nSquats) {
						val tl = (i - nSettle - nStand) * dt
						val s = 0.5 * (1.0 - cos(2.0 * PI * tl / 2.0))
						hyDeg = -25.0 * smoothRamp(tl, 0.25)
						tpDeg = 45.0 * s
						// v4.1 oracle: 3D hip socket (rotY * rotZ * rotX) + true 1-DOF knee hinge during squats.
						val thRad = 55.0 * s * DEG_TO_RAD
						val kneeFlexRad = 82.5 * s * DEG_TO_RAD
						val hipYawRad = 10.0 * s * DEG_TO_RAD
						val hipRollRad = 7.0 * s * DEG_TO_RAD
						rThL = mul3(rotYMat(hipYawRad), mul3(rotZMatLive(-hipRollRad), rotXMat(thRad)))
						rThR = mul3(rotYMat(-hipYawRad), mul3(rotZMatLive(hipRollRad), rotXMat(thRad)))
						rShL = mul3(rThL, rotXMat(-kneeFlexRad))
						rShR = mul3(rThR, rotXMat(-kneeFlexRad))
					} else if (i < nSettle + nStand + nSquats + nMarch) {
						// v4.1 oracle: asymmetric alternating L/R 3D hip socket march with true 1-DOF knee hinge
						// so legs clear P8 obs_dyn + R12 local_obs at every floor offset.
						val tl = (i - nSettle - nStand - nSquats) * dt
						val durMarch = nMarch * dt
						val rampS = 0.4
						val xIn = (tl / rampS).coerceIn(0.0, 1.0)
						val xOut = ((durMarch - tl) / rampS).coerceIn(0.0, 1.0)
						val torsoEnv = (0.5 * (1.0 - cos(PI * xIn))) * (0.5 * (1.0 - cos(PI * xOut)))
						val nHalfSteps = 4
						val stepDur = durMarch / nHalfSteps
						val edgeFrac = 0.20
						val stepIdx = (tl / stepDur).toInt().coerceIn(0, nHalfSteps - 1)
						val u = ((tl - stepIdx * stepDur) / stepDur).coerceIn(0.0, 1.0)
						val env = when {
							u < edgeFrac -> 0.5 * (1.0 - cos(PI * u / edgeFrac))
							u > 1.0 - edgeFrac -> 0.5 * (1.0 - cos(PI * (1.0 - u) / edgeFrac))
							else -> 1.0
						}
						val isRightSwing = (stepIdx % 2 == 0)
						val sgnYaw = if ((stepIdx / 2) % 2 == 0) 1.0 else -1.0
						val oscK = sin(2.0 * PI * 1.5 * u)
						val oscA = cos(2.0 * PI * 1.5 * u)
						val thPitchRad = env * (22.0 + 10.0 * oscK) * DEG_TO_RAD
						val kneeFlexRad = env * (43.0 + 17.0 * oscK) * DEG_TO_RAD
						val abdRad = env * (12.0 + 7.0 * oscA) * DEG_TO_RAD
						val yawRad = env * (sgnYaw * 15.0 * sin(PI * u)) * DEG_TO_RAD
						hyDeg = -25.0
						tpDeg = 6.0 * torsoEnv
						val rIdent = rotXMat(0.0)
						if (isRightSwing) {
							rThL = rIdent
							rShL = rIdent
							rThR = mul3(rotYMat(yawRad), mul3(rotZMatLive(abdRad), rotXMat(thPitchRad)))
							rShR = mul3(rThR, rotXMat(-kneeFlexRad))
						} else {
							rThR = rIdent
							rShR = rIdent
							rThL = mul3(rotYMat(-yawRad), mul3(rotZMatLive(-abdRad), rotXMat(thPitchRad)))
							rShL = mul3(rThL, rotXMat(-kneeFlexRad))
						}
					} else {
						val tl = (i - nSettle - nStand - nSquats - nMarch) * dt
						val rIdent = rotXMat(0.0)
						hyDeg = -25.0 * (1.0 - smoothRamp(tl, 0.25))
						tpDeg = 0.0
						rThL = rIdent
						rThR = rIdent
						rShL = rIdent
						rShR = rIdent
					}
					val qH = eulerDegYzx(hyDeg, 0.0, 0.0)
					qHLiveArr[i] = qH
					IkMath.quatToMat3(qH, rH, 0)
					val rTor = rotXMat(-tpDeg * DEG_TO_RAD)
					val rArm = rotXMat(-0.7 * tpDeg * DEG_TO_RAD)
					// v4.1 oracle: anchor pelvis height on the lower (stance) ankle for asymmetric L/R motion.
					val dropL = lTiLive * rShL[4] + lThLive * rThL[4]
					val dropR = lTiLive * rShR[4] + lThLive * rThR[4]
					val rThAnchor = if (dropR > dropL) rThR else rThL
					val rShAnchor = if (dropR > dropL) rShR else rShL
					val stanceTie = abs(dropR - dropL) < 1e-12
					val pHipX = if (stanceTie) 0.0 else lTiLive * rShAnchor[1] + lThLive * rThAnchor[1]
					val pHipY = yFloorLive + hAnkLive + max(dropL, dropR)
					val pHipZ = if (stanceTie) {
						0.5 * (lTiLive * (rShL[7] + rShR[7]) + lThLive * (rThL[7] + rThR[7]))
					} else {
						lTiLive * rShAnchor[7] + lThLive * rThAnchor[7]
					}
					val pHsLx = pHipX - 0.5 * wHipLive * rTor[0]
					val pHsLy = pHipY - 0.5 * wHipLive * rTor[3]
					val pHsLz = pHipZ - 0.5 * wHipLive * rTor[6]
					val pHsRx = pHipX + 0.5 * wHipLive * rTor[0]
					val pHsRy = pHipY + 0.5 * wHipLive * rTor[3]
					val pHsRz = pHipZ + 0.5 * wHipLive * rTor[6]
					val pKnLx = pHsLx - lThLive * rThL[1]
					val pKnLy = pHsLy - lThLive * rThL[4]
					val pKnLz = pHsLz - lThLive * rThL[7]
					val pKnRx = pHsRx - lThLive * rThR[1]
					val pKnRy = pHsRy - lThLive * rThR[4]
					val pKnRz = pHsRz - lThLive * rThR[7]
					val pWaBotX = pHipX + lHipLive * rTor[1]
					val pWaBotY = pHipY + lHipLive * rTor[4]
					val pWaBotZ = pHipZ + lHipLive * rTor[7]
					val pChBotX = pWaBotX + lWaLive * rTor[1]
					val pChBotY = pWaBotY + lWaLive * rTor[4]
					val pChBotZ = pWaBotZ + lWaLive * rTor[7]
					val pNeckX = pChBotX + lChLive * rTor[1]
					val pNeckY = pChBotY + lChLive * rTor[4]
					val pNeckZ = pChBotZ + lChLive * rTor[7]
					val pShLx = pNeckX - 0.5 * shWLive * rTor[0] - shDLive * rTor[1]
					val pShLy = pNeckY - 0.5 * shWLive * rTor[3] - shDLive * rTor[4]
					val pShLz = pNeckZ - 0.5 * shWLive * rTor[6] - shDLive * rTor[7]
					val pShRx = pNeckX + 0.5 * shWLive * rTor[0] - shDLive * rTor[1]
					val pShRy = pNeckY + 0.5 * shWLive * rTor[3] - shDLive * rTor[4]
					val pShRz = pNeckZ + 0.5 * shWLive * rTor[6] - shDLive * rTor[7]

					val phH = 2.0 * PI * 0.17 * tLive[i] + 0.37
					hmdPosLive[i] = Vector3(
						(pNeckX + lNeckLive * rH[1] - lHeadLive * rH[2] + 5.0e-5 * cos(phH)).toFloat(),
						(pNeckY + lNeckLive * rH[4] - lHeadLive * rH[5]).toFloat(),
						(pNeckZ + lNeckLive * rH[7] - lHeadLive * rH[8] + 5.0e-5 * sin(phH)).toFloat(),
					)
					val segs = arrayOf(rTor, rTor, rTor, rThL, rThR, rShL, rShR, rArm, rArm)
					val axL = doubleArrayOf(pHipX, pWaBotX, pChBotX, pHsLx, pHsRx, pKnLx, pKnRx, pShLx, pShRx)
					val ayL = doubleArrayOf(pHipY, pWaBotY, pChBotY, pHsLy, pHsRy, pKnLy, pKnRy, pShLy, pShRy)
					val azL = doubleArrayOf(pHipZ, pWaBotZ, pChBotZ, pHsLz, pHsRz, pKnLz, pKnRz, pShLz, pShRz)
					rSegLive[i] = segs
					for (k in 0 until 9) {
						val sr = strapRel[k]
						val off = mul3Vec(segs[k], sr[0], sr[1], sr[2])
						pTrkLive[k][i * 3 + 0] = axL[k] + off[0]
						pTrkLive[k][i * 3 + 1] = ayL[k] + off[1]
						pTrkLive[k][i * 3 + 2] = azL[k] + off[2]
					}
				}

				val invDt2 = 1.0 / (dt * dt)
				for (i in 0 until nLive) {
					val ii = i.coerceIn(1, nLive - 2)
					val ti = tLive[i]
					head.position = hmdPosLive[i]
					head.setRotation(microSwayQuat(qHLiveArr[i], ti, 11))
					for (k in 0 until 9) {
						val rRaw = mul3(driftMat[k], mul3(rSegLive[i][k], rmTrueT[k]))
						val qRawK = microSwayQuat(IkMath.mat3ToQuat(rRaw), ti, k)
						imus[k].setRotation(qRawK)
						val pk = pTrkLive[k]
						val axW = (pk[(ii + 1) * 3 + 0] - 2.0 * pk[ii * 3 + 0] + pk[(ii - 1) * 3 + 0]) * invDt2
						val ayW = (pk[(ii + 1) * 3 + 1] - 2.0 * pk[ii * 3 + 1] + pk[(ii - 1) * 3 + 1]) * invDt2
						val azW = (pk[(ii + 1) * 3 + 2] - 2.0 * pk[ii * 3 + 2] + pk[(ii - 1) * 3 + 2]) * invDt2
						val aDr = mul3Vec(driftMat[k], axW, ayW, azW)
						val phA = 2.0 * PI * 0.23 * ti + k * 1.47
						val aWorldRaw = Vector3(
							(aDr[0] + 6.0e-5 * cos(phA)).toFloat(),
							aDr[1].toFloat(),
							(aDr[2] + 6.0e-5 * sin(phA)).toFloat(),
						)
						imus[k].setAcceleration(qRawK.inv().sandwich(aWorldRaw))
					}
					skel.stampSyntheticPackets((ti * 1e9).toLong())
					cal.tickFromSkeleton(skel, (ti * 1e9).toLong())
					if (i == nSettle + nStand - 1) {
						assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state, "Live calibrator must lock stand at floorOffset=$floorOffsetM")
					}
				}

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
	fun testAssignmentAndSwapDetectionFloorShiftImmunity() {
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
				val (res, roles) = blind.identify()
				assertTrue(abs(res.lrSignedM) > 0.06 && res.snrLr >= 15.0, "$topo snrLr=${res.snrLr} expected lrConfident=true at floorOffset=$floorOffsetM m")
				assertTrue(res.snrLr >= 15.0, "$topo snrLr=${res.snrLr} < 15 at floorOffset=$floorOffsetM m")
				for (bi in 0 until blind.k) {
					assertEquals(
						blind.trueRoles[bi],
						roles[bi],
						"$topo role mismatch at floorOffset=$floorOffsetM m, slot $bi",
					)
				}
				if (topo == Topology.T9) {
					assertTrue(res.armKnown, "9T armLrConfident must be true at floorOffset=$floorOffsetM m")
				}

				val cleanSwaps = cap.checkRoles(useHands)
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
				val detected = swapped.checkRoles()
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

			val snapA = runAndSnap(h.ah)
			assertTrue(h.ps.yStandM in 1.55..1.75)
			assertTrue(snapA.standingHmdY in 1.55..1.75)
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

			val snapB = runAndSnap(h.ah)
			val lt = h.skel.legTweaks
			assertTrue(h.est.nUpdates > nUpdatesPostRecovB, "EST nUpdates must keep increasing after -50 cm recovery")
			assertTrue(h.ps.yStandM in 1.05..1.25, "PostureState failed -50 cm recovery: ${h.ps.yStandM}")
			assertTrue(h.ome.activeStandingSec > activeSecPostRecovB, "OME activeStandingSec must increase after -50 cm recovery")
			assertTrue(snapB.standingHmdY in 1.05..1.25, "AH standingHmdY failed -50 cm recovery: ${snapB.standingHmdY}")
			assertTrue(snapB.state != "PAUSED_POSTURE", "AH must not remain PAUSED_POSTURE after -50 cm recovery: ${snapB.state}")
			// Under symmetric tau=1.5 s uprightness EMA, 1.3 s upright after the 2.5 s -50 cm dwell yields ~0.658 > UPRIGHT_FRAC_MIN (0.45)
			assertTrue(snapB.uprightFrac >= 0.60, "AH uprightFrac expected >= 0.60 after -50 cm recovery (tau=1.5 s EMA), got ${snapB.uprightFrac}")
			assertTrue(h.spine.floorTransitionGain > 0.95f, "Spine floorTransitionGain must be > 0.95f, got ${h.spine.floorTransitionGain}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel must remain reset-only during -50 cm step: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest(), "LegTweaks must remain standing-active after -50 cm step")
			assertTrue(lt.getStandingBlendForTest() > 0.95f, "LegTweaks standingBlend must be > 0.95f, got ${lt.getStandingBlendForTest()}")

			// Phase C: Sudden +50 cm Guardian step back to 1.65 m (NO manual reset)
			stepFiveModules(h, 2.8, stepLegRig = true) { _, tAbs -> naturalSwayPose(1.65, tAbs) }
			val nUpdatesPostRecovC = h.est.nUpdates
			val activeSecPostRecovC = h.ome.activeStandingSec

			stepFiveModules(h, 0.9, stepLegRig = true) { tl, tAbs -> naturalSwayPose(1.65, tAbs, walkAmpZ = 0.22 * sin(PI * tl)) }
			stepFiveModules(h, 0.1, stepLegRig = true) { _, _ ->
				LivePose(Vector3(0f, 1.65f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}

			val snapC = runAndSnap(h.ah)
			assertTrue(h.est.nUpdates > nUpdatesPostRecovC, "EST nUpdates must increase after +50 cm recovery")
			assertTrue(h.ps.yStandM in 1.55..1.75, "PostureState failed +50 cm recovery: ${h.ps.yStandM}")
			assertTrue(h.ome.activeStandingSec > activeSecPostRecovC, "OME activeStandingSec must increase after +50 cm recovery")
			assertTrue(snapC.standingHmdY in 1.55..1.75, "AH standingHmdY failed +50 cm recovery: ${snapC.standingHmdY}")
			assertTrue(snapC.state != "PAUSED_POSTURE", "AH must not be PAUSED_POSTURE after +50 cm recovery: ${snapC.state}")
			assertTrue(snapC.uprightFrac >= 0.90, "AH uprightFrac expected >= 0.90 after +50 cm recovery, got ${snapC.uprightFrac}")
			assertTrue(h.spine.floorTransitionGain > 0.95f)
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel must remain unchanged at 0 cm: ${lt.floorLevel}")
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
				val snap = runAndSnap(h.ah)
				val lt = h.skel.legTweaks

				assertTrue(h.ps.yStandM >= 1.58, "$label: PostureState false re-anchor (${h.ps.yStandM})")
				assertTrue(snap.standingHmdY >= 1.58, "$label: AH false re-anchor (${snap.standingHmdY})")
				assertTrue(lt.floorLevel in -0.05f..0.05f, "$label: LegTweaks false floor shift (${lt.floorLevel})")
				if (!expectLegStandingActive) {
					assertFalse(lt.isStandingActiveForTest(), "$label: LegTweaks must deactivate standing")
				}
				if (expectAhOffHeadPause) {
					assertTrue(h.ps.hmdOffHead, "$label: PostureAndStandingState must flag hmdOffHead")
					assertEquals("PAUSED_POSTURE", snap.state, "$label: HeadingActuator must enter PAUSED_POSTURE")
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
		val sources: List<Tracker>,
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
			sources = trackers,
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
			fun accVec(slot: Int) = pose.qImu9[slot].inv().sandwich(
				Vector3(
					pose.aWorld27[slot * 3 + 0].toFloat(),
					pose.aWorld27[slot * 3 + 1].toFloat(),
					pose.aWorld27[slot * 3 + 2].toFloat(),
				),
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

			rig.sources.stampPackets(rig.simNowNs)
			rig.skel.updatePose(rig.simNowNs)
			val stretchMm = measureMaxBoneStretchMm(rig.skel)
			if (stretchMm > rig.maxStretchMm) rig.maxStretchMm = stretchMm

			val tickIdx = (tAbs / dt + 0.5).toInt()
			if (tickIdx > 0 && (tickIdx % inferPeriod) == 0) {
				ikm.autoHeading.runFastObserverCycleOnce(true)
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
			rig.sources.stampPackets(rig.simNowNs)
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

			val snap0 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 1.48..1.68)
			assertTrue(snap0.standingHmdY in 1.48..1.68)
			assertTrue(lt.floorLevel in -0.05f..0.05f)

			// -50 cm floor jump (ph.y = 1.08 m); allow > 0.25s guard + 1.5s SVF warmup + 0.2s anchor + 2.5s dwell
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(1.08, tAbs) }
			val snapDown50 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 0.98..1.18, "PostureState failed -50 cm jump: ${ikm.postureState.yStandM}")
			assertTrue(snapDown50.standingHmdY in 0.98..1.18, "AH failed -50 cm jump: ${snapDown50.standingHmdY}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel must stay reset-only during -50 cm jump: ${lt.floorLevel}")
			assertTrue(lt.isStandingActiveForTest())

			// +50 cm recovery back to 0 cm (ph.y = 1.58 m)
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			val snapBack0 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 1.48..1.68, "PostureState failed +50 cm recovery: ${ikm.postureState.yStandM}")
			assertTrue(snapBack0.standingHmdY in 1.48..1.68, "AH failed +50 cm recovery: ${snapBack0.standingHmdY}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel must stay reset-only at 0 cm: ${lt.floorLevel}")

			// +115 cm floor jump (ph.y = 2.73 m)
			stepCoupledSkeleton(rig, 5.0) { _, tAbs -> naturalSwayPose(2.73, tAbs) }
			val snapUp115 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 2.63..2.83, "PostureState failed +115 cm jump: ${ikm.postureState.yStandM}")
			assertTrue(snapUp115.standingHmdY in 2.63..2.83, "AH failed +115 cm jump: ${snapUp115.standingHmdY}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks floorLevel must stay reset-only during +115 cm jump: ${lt.floorLevel}")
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
			val snapCrouch = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM >= 1.48, "Upright crouch false re-anchor in PostureState: ${ikm.postureState.yStandM}")
			assertTrue(snapCrouch.standingHmdY >= 1.48, "Upright crouch false re-anchor in AH: ${snapCrouch.standingHmdY}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "Upright crouch false floor shift in LegTweaks: ${lt.floorLevel}")

			// Re-stabilize upright 0 cm, then test live acyclic postureState.hmdOffHead blocking across all 5 modules:
			// 16.5 s static table pose latches hmdOffHead = true, followed by 4.0 s (> 2.5 s dwell)
			// of micro-jittering table HMD (< 3 cm displacement, > 1.5 cm/s speed so hmdLive/hmdMovingNow=true)
			stepCoupledSkeleton(rig, 4.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			val pTableStatic = Vector3(0.3f, 0.85f, -0.5f)
			stepCoupledSkeleton(rig, 16.5) { _, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				LivePose(pTableStatic, Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			val snapOffPre = runAndSnap(ah)
			assertTrue(ikm.postureState.hmdOffHead, "Coupled PostureAndStandingState must flag hmdOffHead on table")
			assertEquals("PAUSED_POSTURE", snapOffPre.state)

			stepCoupledSkeleton(rig, 4.0) { tl, tAbs ->
				val qBody = yawY(25.0 * sin(1.8 * tAbs))
				val acc = DoubleArray(27)
				acc[2 * 3 + 0] = 0.55 * sin(4.5 * tAbs)
				val dy = (0.010 * sin(2.5 * tl)).toFloat()
				LivePose(Vector3(0.3f, 0.85f + dy, -0.5f), Quaternion.IDENTITY, Array(9) { qBody }, acc)
			}
			val snapOffPost = runAndSnap(ah)
			assertTrue(ikm.postureState.hmdOffHead, "Live jittering table HMD must keep postureState.hmdOffHead = true")
			assertTrue(ikm.postureState.yStandM >= 1.48, "PostureState bypassed hmdOffHead block: ${ikm.postureState.yStandM}")
			assertTrue(snapOffPost.standingHmdY >= 1.48, "AH bypassed hmdOffHead block: ${snapOffPost.standingHmdY}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks bypassed hmdOffHead block: ${lt.floorLevel}")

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
			shortRig.sources.stampPackets(shortRig.simNowNs)
			shortRig.skel.updatePose(shortRig.simNowNs)
			shortRig.skel.resetTrackersFull("coupled-short-130cm")

			assertTrue(ikm.postureState.expectedEyeHM in 1.28..1.32, "Expected ~1.30 m eye height, got ${ikm.postureState.expectedEyeHM}")

			stepCoupledSkeleton(shortRig, 23.0) { _, tAbs -> naturalSwayPose(1.28, tAbs) }
			val snapShort0 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 1.18..1.38)
			assertTrue(snapShort0.standingHmdY in 1.18..1.38)
			assertTrue(lt.floorLevel in -0.05f..0.05f)

			// Sudden +115 cm floor shift on 1.30 m skeleton (1.28 m -> 2.43 m)
			stepCoupledSkeleton(shortRig, 5.0) { _, tAbs -> naturalSwayPose(2.43, tAbs) }
			val snapShort115 = runAndSnap(ah)
			assertTrue(ikm.postureState.yStandM in 2.33..2.53, "Short skeleton PostureState failed +115 cm: ${ikm.postureState.yStandM}")
			assertTrue(snapShort115.standingHmdY in 2.33..2.53, "Short skeleton AH failed +115 cm: ${snapShort115.standingHmdY}")
			assertTrue(snapShort115.state != "PAUSED_POSTURE", "Short skeleton AH stuck paused: ${snapShort115.state}")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "Short skeleton LegTweaks floorLevel must stay reset-only during +115 cm shift: ${lt.floorLevel}")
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

	/**
	 * Invariant (reset-only LegTweaks floorLevel, stock SlimeVR parity): Mid-session feet poking
	 * >= 0.25 m below floorLevel (chair-headset scenario where headset rests low on a chair while
	 * legs hang or walk below floorLevel = 0), frozen-table HMD torso turns, and elevated standing
	 * (+0.50 m / +1.15 m) NEVER mutate LegTweaks.floorLevel until an explicit resetFloorLevel() call.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun testLegTweaksFloorLevelIsResetOnlyAcrossChairHeadsetDropAndElevatedStanding() {
		val rig = createCoupledSkeletonRig(scale = 1.0f)
		try {
			val ikm = rig.skel.ikHeadingManager
			val lt = rig.skel.legTweaks
			rig.hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			rig.hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)

			// Phase 1: Establish 0 cm standing baseline via explicit full reset
			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.sources.stampPackets(rig.simNowNs)
			rig.skel.updatePose(rig.simNowNs)
			rig.skel.resetTrackersFull("reset-only-floor-baseline")
			stepCoupledSkeleton(rig, 3.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			val baseFloor = lt.floorLevel
			assertTrue(baseFloor in -0.05f..0.05f, "Baseline floorLevel expected ~0.0 m, got $baseFloor")

			// Phase 2a (4.0 s): Chair-headset scenario - headset resting low at 0.81 m so feet poke
			// ~0.77 m (>= 0.25 m) below floorLevel = 0 while legs hang/stand below floor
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
			assertEquals(
				baseFloor,
				lt.floorLevel,
				1e-6f,
				"Chair-headset drop (-0.77 m) must NEVER mutate LegTweaks.floorLevel mid-session",
			)

			// Phase 2b (4.0 s): Chair-headset with upright walking/swaying below floorLevel = 0
			stepCoupledSkeleton(rig, 4.0) { tl, tAbs ->
				naturalSwayPose(0.81, tAbs, walkAmpZ = 0.20 * sin(PI * tl))
			}
			assertEquals(
				baseFloor,
				lt.floorLevel,
				1e-6f,
				"Walking/swaying with feet -0.77 m below floorLevel must NEVER mutate LegTweaks.floorLevel",
			)

			// Phase 2c (4.0 s @ 200 Hz, SHARK disabled): Frozen table HMD with slow torso turn
			ikm.applyConfigToModules(IkHeadingConfig(sharkEnabled = false))
			val dt200 = 0.005
			lt.setStepDtOverrideForTest(dt200.toFloat())
			val pTable = Vector3(0.3f, 0.85f, -0.5f)
			stepCoupledSkeleton(rig, 4.0, dt = dt200) { tl, _ ->
				val qBody = yawY(5.0 * tl)
				LivePose(pTable, Quaternion.IDENTITY, Array(9) { qBody })
			}
			assertEquals(
				baseFloor,
				lt.floorLevel,
				1e-6f,
				"Frozen table HMD with slow torso turn must NEVER mutate LegTweaks.floorLevel",
			)
			ikm.applyConfigToModules(IkHeadingConfig(sharkEnabled = true))
			lt.setStepDtOverrideForTest(0.02f)

			// Phase 3a (4.0 s): Elevated standing +0.50 m (hmd.y = 2.08 m) without reset
			stepCoupledSkeleton(rig, 4.0) { _, tAbs -> naturalSwayPose(2.08, tAbs) }
			assertEquals(
				baseFloor,
				lt.floorLevel,
				1e-6f,
				"Elevated standing (+0.50 m) must NEVER mutate LegTweaks.floorLevel mid-session",
			)

			// Phase 3b (4.0 s): Elevated standing +1.15 m (hmd.y = 2.73 m) without reset
			stepCoupledSkeleton(rig, 4.0) { _, tAbs -> naturalSwayPose(2.73, tAbs) }
			assertEquals(
				baseFloor,
				lt.floorLevel,
				1e-6f,
				"Elevated standing (+1.15 m) must NEVER mutate LegTweaks.floorLevel mid-session",
			)

			// Phase 4: Explicit resetFloorLevel() updates floorLevel on the next pose update
			lt.resetFloorLevel()
			stepCoupledSkeleton(rig, 0.1) { _, _ ->
				LivePose(Vector3(0f, 2.73f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}
			val elevatedFloor = lt.floorLevel
			assertTrue(
				elevatedFloor in 1.10f..1.20f,
				"Explicit resetFloorLevel() must update floorLevel to +1.15 m stance, got $elevatedFloor",
			)

			// Moving back to 0 cm WITHOUT resetFloorLevel() keeps elevatedFloor unchanged
			stepCoupledSkeleton(rig, 3.0) { _, tAbs -> naturalSwayPose(1.58, tAbs) }
			assertEquals(
				elevatedFloor,
				lt.floorLevel,
				1e-6f,
				"Returning to 0 cm without resetFloorLevel() must NOT mutate floorLevel",
			)

			// Explicit resetFloorLevel() back at 0 cm restores floorLevel ~0.0 m
			lt.resetFloorLevel()
			stepCoupledSkeleton(rig, 0.1) { _, _ ->
				LivePose(Vector3(0f, 1.58f, 0f), Quaternion.IDENTITY, Array(9) { Quaternion.IDENTITY })
			}
			assertTrue(
				lt.floorLevel in -0.05f..0.05f,
				"Explicit resetFloorLevel() at 0 cm must restore floorLevel ~0.0 m, got ${lt.floorLevel}",
			)
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Invariant (Tier A acyclic off-head): With HeadingActuator disabled, PostureAndStandingState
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
			assertFalse(ikm.autoHeading.enabled, "HeadingActuator must be disabled")

			rig.head.position = Vector3(0f, 1.58f, 0f)
			rig.sources.stampPackets(rig.simNowNs)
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
			assertTrue(ikm.postureState.yStandM >= 1.48, "PostureState bypassed acyclic hmdOffHead block: ${ikm.postureState.yStandM}")
			assertEquals(0.0, ome.maxOffsetDeg(), "A headset on the desk must not teach mounting")
			assertTrue(lt.floorLevel in -0.05f..0.05f, "LegTweaks bypassed acyclic hmdOffHead block: ${lt.floorLevel}")
			assertTrue(rig.maxStretchMm <= 0.001, "Bone stretch exceeded 0.001 mm: ${rig.maxStretchMm} mm")
		} finally {
			rig.skel.ikHeadingManager.shutdown()
		}
	}
}

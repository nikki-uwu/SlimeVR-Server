package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BoneTier
import dev.slimevr.tracking.processor.ik.DspFilters
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing
import dev.slimevr.tracking.processor.ik.TrackerRoles
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.ik.preprocessCapture
import dev.slimevr.tracking.processor.ik.selectStandAnchor
import dev.slimevr.tracking.processor.ik.verifyAndReassignRoles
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
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.lang.management.ManagementFactory
import java.util.Random
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

internal enum class Topology(val slots: IntArray) {
	T6(intArrayOf(0, 2, 3, 4, 5, 6)),
	T7(IntArray(7) { it }),
	T9(IntArray(9) { it }),
}

/** Role tests exercise the common measured stream and assignment directly. Tier 1, one bounded capture per case. */
class TrackerAssignmentTest {

	private class SynthCapture(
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
		val yFloorM: Double,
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

	private fun SynthCapture.checkRoles(hands: Boolean = true): List<dev.slimevr.tracking.processor.ik.SwapCandidate> {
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
		val yFloorM: Double,
	)

	companion object {
		private val SESSIONS_DIR = SlimebinTestCache.resolveHighrateDir()

		private fun eulerDegYzx(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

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

		private fun buildSynthCapture(
			seed: Long,
			durS: Double = 36.0,
			fsHz: Double = 160.0,
			turning: Boolean = true,
			yFloorM: Double = 0.0,
			includeHands: Boolean = true,
			injectGlitches: Boolean = false,
			armMotion: Boolean = true,
			standPrefixS: Double = 0.0,
		): SynthCapture {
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

			// Anatomical lengths (m)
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

			// Random Haar SO(3) mounting orientation and random yaw per sensor
			val mMount = Array(9) { randomSo3Quat(rng) }
			val psiSensor = DoubleArray(9) { (rng.nextDouble() * 2.0 - 1.0) * PI }
			val qPsi = Array(9) { k -> Quaternion.rotationAroundYAxis(psiSensor[k].toFloat()) }

			val pImuWorld = DoubleArray(n * 27)

			for (i in 0 until n) {
				val t = tSec[i]
				val mEnv = if (standPrefixS > 0.0) {
					val u = ((t - standPrefixS) / 0.5).coerceIn(0.0, 1.0)
					u * u * (3.0 - 2.0 * u)
				} else {
					1.0
				}
				val tAct = if (standPrefixS > 0.0) max(0.0, t - standPrefixS) else t
				val sway = if (standPrefixS > 0.0) 1.0 else 0.0
				val swayHipP = sway * (0.04 * sin(2.0 * PI * 0.29 * t) + 0.02 * cos(2.0 * PI * 0.71 * t))
				val swayChP = sway * (0.05 * sin(2.0 * PI * 0.27 * t + 0.8) + 0.02 * cos(2.0 * PI * 0.61 * t))
				val swayRoll = sway * (0.03 * cos(2.0 * PI * 0.37 * t + 0.4))
				val swayHeadY = sway * (0.05 * sin(2.0 * PI * 0.33 * t + 0.5) + 0.02 * cos(2.0 * PI * 0.69 * t))
				val swayHeadP = sway * (0.04 * cos(2.0 * PI * 0.29 * t + 1.1))
				val swayLegL = sway * (0.03 * sin(2.0 * PI * 0.43 * t + 0.3) + 0.015 * cos(2.0 * PI * 0.79 * t))
				val swayLegR = sway * (0.03 * cos(2.0 * PI * 0.47 * t + 0.8) + 0.015 * sin(2.0 * PI * 0.83 * t))
				val swayWalkX = sway * 0.0003 * sin(2.0 * PI * 0.23 * t)
				val swayWalkZ = sway * 0.0003 * cos(2.0 * PI * 0.29 * t)
				val bodyYawDeg: Double
				val walkX: Double
				val walkZ: Double
				val headYawRelDeg: Double
				val headPitchDeg: Double
				val torsoPitchDeg: Double
				val hipPitchDeg: Double
				val lThPitchDeg: Double
				val rThPitchDeg: Double
				val lThRollDeg: Double
				val rThRollDeg: Double
				val lShPitchDeg: Double
				val rShPitchDeg: Double

				val torsoRollDeg: Double
				val hipRollDeg: Double
				val waistPitchDeg: Double
				val waistRollDeg: Double
				val waistYawRelDeg: Double
				val chestYawRelDeg: Double

				if (turning) {
					// Rich figure-8 turning, stepping, knee swings, and non-collinear 3D lumbar/thoracic motion
					bodyYawDeg = mEnv * (110.0 * sin(0.85 * tAct) + 50.0 * sin(1.65 * tAct + 0.4))
					walkX = mEnv * (0.35 * sin(1.8 * tAct) + 0.12 * cos(2.9 * tAct)) + swayWalkX
					walkZ = mEnv * (0.30 * cos(1.5 * tAct) - 0.30) + swayWalkZ
					headYawRelDeg = mEnv * (28.0 * sin(2.4 * tAct)) + swayHeadY
					headPitchDeg = mEnv * (16.0 * sin(2.9 * tAct)) + swayHeadP

					val bendWave = max(0.0, sin(1.8 * tAct - 0.3))
					val stepPhase = 4.2 * tAct
					val lumbarTw = 26.0 * sin(1.9 * tAct + 0.5)
					val thoracicTw = 24.0 * cos(2.3 * tAct)
					val lumbarFlx = 22.0 * sin(2.5 * tAct + 0.9)
					val thoracicFlx = 24.0 * cos(1.7 * tAct + 0.4)
					val lumbarLat = 20.0 * cos(2.1 * tAct + 0.3)
					val thoracicLat = 22.0 * sin(2.6 * tAct)
					hipPitchDeg = mEnv * (-15.0 * bendWave + 5.0 * sin(stepPhase)) + swayHipP
					hipRollDeg = mEnv * (-4.0 * sin(2.1 * tAct)) - 0.5 * swayRoll
					waistPitchDeg = mEnv * (-26.0 * bendWave + lumbarFlx) + 0.5 * (swayHipP + swayChP)
					waistRollDeg = mEnv * lumbarLat + 0.5 * swayRoll
					torsoPitchDeg = mEnv * (-38.0 * bendWave + 0.5 * lumbarFlx + thoracicFlx - 8.0 * (0.5 - 0.5 * cos(stepPhase))) + swayChP
					torsoRollDeg = mEnv * (0.5 * lumbarLat + thoracicLat) + swayRoll
					waistYawRelDeg = mEnv * lumbarTw
					chestYawRelDeg = mEnv * (lumbarTw + thoracicTw)

					val stepL = 32.0 * sin(stepPhase)
					val stepR = -32.0 * sin(stepPhase)
					lThPitchDeg = mEnv * (44.0 * bendWave + max(-15.0, stepL)) + swayLegL
					rThPitchDeg = mEnv * (44.0 * bendWave + max(-15.0, stepR)) + swayLegR
					lThRollDeg = mEnv * (-6.0) + 0.5 * swayLegL
					rThRollDeg = mEnv * 6.0 - 0.5 * swayLegR
					lShPitchDeg = mEnv * (-26.0 * bendWave - 38.0 * max(0.0, sin(stepPhase + 0.6))) + 0.8 * swayLegL
					rShPitchDeg = mEnv * (-26.0 * bendWave - 38.0 * max(0.0, -sin(stepPhase + 0.6))) + 0.8 * swayLegR
				} else {
					// Sagittal squats/bends only (zero yaw turn -> SNR_LR < 15, HIP roll=0 on planted squats)
					bodyYawDeg = 0.0
					walkX = swayWalkX
					walkZ = swayWalkZ
					headYawRelDeg = swayHeadY
					headPitchDeg = mEnv * (14.0 * sin(2.9 * tAct)) + swayHeadP
					val sq = 0.5 - 0.5 * cos(2.4 * tAct)
					torsoPitchDeg = mEnv * (-42.0 * sq) + swayChP
					torsoRollDeg = swayRoll
					hipPitchDeg = mEnv * (-18.0 * sq) + swayHipP
					hipRollDeg = -0.5 * swayRoll
					waistPitchDeg = 0.5 * (hipPitchDeg + torsoPitchDeg)
					waistRollDeg = 0.5 * torsoRollDeg
					waistYawRelDeg = 0.0
					chestYawRelDeg = 0.0
					lThPitchDeg = mEnv * (62.0 * sq + 10.0 * max(0.0, sin(2.6 * tAct))) + swayLegL
					rThPitchDeg = mEnv * (62.0 * sq - 6.0 * max(0.0, -sin(2.6 * tAct))) + swayLegR
					lThRollDeg = mEnv * (-5.0 * sq) + 0.5 * swayLegL
					rThRollDeg = mEnv * (5.0 * sq) - 0.5 * swayLegR
					lShPitchDeg = mEnv * (-34.0 * sq - 14.0 * max(0.0, sin(2.6 * tAct))) + 0.8 * swayLegL
					rShPitchDeg = mEnv * (-34.0 * sq + 8.0 * max(0.0, -sin(2.6 * tAct))) + 0.8 * swayLegR
				}

				val qHip = eulerDegYzx(bodyYawDeg, hipPitchDeg, hipRollDeg)
				val qWaist = eulerDegYzx(bodyYawDeg + waistYawRelDeg, waistPitchDeg, waistRollDeg)
				val qChest = eulerDegYzx(bodyYawDeg + chestYawRelDeg, torsoPitchDeg, torsoRollDeg)
				val qHead = eulerDegYzx(bodyYawDeg + chestYawRelDeg + headYawRelDeg, headPitchDeg + 0.3 * torsoPitchDeg, 0.0)
				val qThL = eulerDegYzx(bodyYawDeg, lThPitchDeg, lThRollDeg)
				val qThR = eulerDegYzx(bodyYawDeg, rThPitchDeg, rThRollDeg)
				val qShL = eulerDegYzx(bodyYawDeg, lShPitchDeg, lThRollDeg * 0.5)
				val qShR = eulerDegYzx(bodyYawDeg, rShPitchDeg, rThRollDeg * 0.5)

				val luaPitch: Double
				val luaRoll: Double
				val ruaPitch: Double
				val ruaRoll: Double
				val elbL: Double
				val elbR: Double
				if (armMotion) {
					luaPitch = mEnv * (42.0 * sin(2.2 * tAct)) + sway * 0.05 * sin(2.0 * PI * 0.39 * t + 0.4)
					luaRoll = -6.0 + mEnv * (-32.0 * (0.5 + 0.5 * sin(1.5 * tAct))) + sway * 0.03 * cos(2.0 * PI * 0.67 * t)
					ruaPitch = mEnv * (42.0 * cos(2.1 * tAct)) + sway * 0.05 * cos(2.0 * PI * 0.45 * t + 0.9)
					ruaRoll = 6.0 + mEnv * (32.0 * (0.5 + 0.5 * cos(1.4 * tAct))) - sway * 0.03 * sin(2.0 * PI * 0.71 * t)
					elbL = 15.0 + mEnv * (40.0 * (0.5 - 0.5 * cos(1.8 * tAct))) + sway * 0.04 * sin(2.0 * PI * 0.51 * t + 0.2)
					elbR = 15.0 + mEnv * (40.0 * (0.5 - 0.5 * sin(1.7 * tAct))) + sway * 0.04 * cos(2.0 * PI * 0.57 * t + 0.7)
				} else {
					luaPitch = sway * 0.05 * sin(2.0 * PI * 0.39 * t + 0.4)
					luaRoll = -8.0 + sway * 0.03 * cos(2.0 * PI * 0.67 * t)
					ruaPitch = sway * 0.05 * cos(2.0 * PI * 0.45 * t + 0.9)
					ruaRoll = 8.0 - sway * 0.03 * sin(2.0 * PI * 0.71 * t)
					elbL = 15.0
					elbR = 15.0
				}
				val qUaL = eulerDegYzx(bodyYawDeg + mEnv * 12.0 * sin(1.8 * tAct), luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYawDeg - mEnv * 12.0 * cos(1.7 * tAct), ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYawDeg + mEnv * 12.0 * sin(1.8 * tAct), luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYawDeg - mEnv * 12.0 * cos(1.7 * tAct), ruaPitch + elbR, ruaRoll)

				// Forward kinematics from ground up so HMD stays physically upright above floor
				val pAnkL = doubleArrayOf(walkX - 0.5 * wHip * cos(Math.toRadians(bodyYawDeg)), yFloorM + 0.04, walkZ + 0.5 * wHip * sin(Math.toRadians(bodyYawDeg)))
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

			if (injectGlitches && n > 1200) {
				// 1. HMD 6-frame freeze glitch
				for (g in 400..405) {
					System.arraycopy(ph, 399 * 3, ph, g * 3, 3)
					System.arraycopy(hmdRot, 399 * 4, hmdRot, g * 4, 4)
				}
				// 2. Single-frame HMD tracking jump > 0.25 m
				ph[750 * 3 + 0] += 0.65f
				ph[750 * 3 + 1] += 0.40f
				// 3. Stale IMU packets on tracker 3 and 5
				for (g in 900..908) {
					freshMask[g] = freshMask[g] and ((1 shl IkDefaults.IMU_L_THIGH) or (1 shl IkDefaults.IMU_L_SHIN)).inv()
				}
				// 4. Optical hand jump spikes > 0.15 m
				if (includeHands) {
					handPosL[520 * 3 + 1] += 0.35f
					handPosR[680 * 3 + 0] -= 0.42f
				}
			}

			return SynthCapture(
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
				yFloorM = yFloorM,
			)
		}

		private fun toBlindCapture(
			cap: SynthCapture,
			topology: Topology,
			seed: Long,
			useHands: Boolean = true,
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
				yFloorM = cap.yFloorM,
			)
		}

		private fun swapSoaRoles(cap: SynthCapture, roleA: Int, roleB: Int): SynthCapture {
			val qSwapped = cap.qRaw9x4.copyOf()
			val aSwapped = cap.aRaw9x3.copyOf()
			val fSwapped = cap.freshMask.copyOf()
			val cSwapped = cap.connMask.copyOf()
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
				val bitA = 1 shl roleA
				val bitB = 1 shl roleB
				val fHasA = (fSwapped[i] and bitA) != 0
				val fHasB = (fSwapped[i] and bitB) != 0
				fSwapped[i] = (fSwapped[i] and (bitA or bitB).inv()) or
					(if (fHasB) bitA else 0) or
					(if (fHasA) bitB else 0)
			}
			return SynthCapture(
				n = cap.n,
				tSec = cap.tSec,
				ph = cap.ph,
				hmdRot = cap.hmdRot,
				connMask = cSwapped,
				freshMask = fSwapped,
				qRaw9x4 = qSwapped,
				aRaw9x3 = aSwapped,
				hasHandL = cap.hasHandL,
				handPosL = cap.handPosL,
				hasHandR = cap.hasHandR,
				handPosR = cap.handPosR,
				yFloorM = cap.yFloorM,
			)
		}

		private fun maskTopology(cap: SynthCapture, topology: Topology): SynthCapture {
			var mask = 0
			for (s in topology.slots) {
				mask = mask or (1 shl s)
			}
			val cOut = IntArray(cap.n) { i -> cap.connMask[i] and mask }
			val fOut = IntArray(cap.n) { i -> cap.freshMask[i] and mask }
			return SynthCapture(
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
				yFloorM = cap.yFloorM,
			)
		}
	}

	// Tier 1. Each test owns one synthetic recording, one core, <32 MiB of arrays.
	// L5.7: pass already-computed hand tracks on 9T captures so R5 Auto-ID anchors L_UA/R_UA
	// via S_L_CTRL/S_R_CTRL instead of hitting an artificial 0.0 L_UA<->R_UA mirror tie.
	private fun SynthCapture.capture() = Solver.CaptureInput(
		n, 9, tSec, ph, hmdRot, connMask, freshMask, qRaw9x4.captured(), aRaw9x3.captured(),
		hasHandL = hasHandL, handPosL = handPosL, hasHandR = hasHandR, handPosR = handPosR,
	)

	private fun configuration(blind: Boolean = false) = Solver.SolveConfig(
		fixedBoneLengths = true,
		initialBoneLengthsM = doubleArrayOf(0.13, 0.08, 0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26, 0.35, 0.08, 0.30, 0.28),
		blindUnassignedMode = blind,
	)

	@Test
	fun testAllStaleCaptureNeverSeedsMountOrAssignment() {
		val cap = buildSynthCapture(201L, durS = 8.0)
		cap.freshMask.fill(0)
		val result = Solver.solve(cap.capture(), configuration())
		assertFalse(result.solved)
		assertFalse(result.standLocked)
		assertTrue(result.predictedSlots.all { it == -1 })
	}

	@Test
	fun testDisjointStandingSupportCannotCreateAnAnchor() {
		val cap = buildSynthCapture(202L, durS = 9.0)
		// Each sensor has two thirds coverage but no shared pose exists.
		for (i in 0 until cap.n) cap.freshMask[i] = 0x1ff xor (1 shl (i * 3 / cap.n))
		val r = Solver.solve(cap.capture(), configuration())
		assertFalse(r.solved)
	}

	@Test
	fun testMissingArmAccelerationDoesNotEraseOrientationOrOtherJoints() {
		// L5.7: include a 2.0 s calm upright stand prefix so StandAnchor and eRightLoc are well-defined.
		val cap = swapSoaRoles(buildSynthCapture(203L, durS = 26.0, standPrefixS = 2.0), 0, 2)
		for (i in 0 until cap.n) cap.aRaw9x3.fill(Float.NaN, i * 27 + 24, i * 27 + 27)
		val input = cap.capture()
		val result = Solver.solve(input, configuration())
		assertTrue(result.connected[8])
		assertEquals(8, result.rawSlotForCanonical[8])
		assertEquals(listOf("HIP<->CHEST"), result.swapCandidates.map { it.label })
		// With no assigned positions there is no justification to guess the role of the absent source.
		assertFalse(Solver.solve(input, configuration(blind = true)).solved)
	}

	@Test
	fun testLowRateSwapNeedsRealMotionAcrossAllThreeMembers() {
		// L5.7: include a 2.0 s calm upright stand prefix so StandAnchor and eRightLoc are well-defined at 23 Hz.
		val ref = buildSynthCapture(204L, durS = 32.0, fsHz = 23.0, standPrefixS = 2.0)
		val cap = swapSoaRoles(swapSoaRoles(ref, 0, 2), 2, 5)
		val result = Solver.solve(cap.capture(), configuration())
		assertTrue(result.solved)
		assertEquals(listOf(5, 1, 0, 3, 4, 2, 6, 7, 8), result.rawSlotForCanonical.take(9))
		assertEquals(2, result.swapCandidates.size)
	}

	@Test
	fun testMovedThighCannotBiasFitThroughOldStrap() {
		val input = swapSoaRoles(buildSynthCapture(206L, durS = 26.0, standPrefixS = 2.0), 3, 4).capture()
		val priors = dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator.buildAnatColdPriors()
		val config = configuration().copy(uNomPriors = priors, usingLearnedU = true)
		val original = Solver.solve(input, config)
		assertEquals(4, original.rawSlotForCanonical[3])
		priors[2][4] -= 0.12
		val shifted = Solver.solve(input, config)
		assertTrue(shifted.phiWorldRad.contentEquals(original.phiWorldRad))
		assertEquals(original.chi2PerDof, shifted.chi2PerDof)
	}

	@Test
	fun testCancelledIdentificationKeepsInterruptAndPublishesNothing() {
		val input = buildSynthCapture(205L, durS = 8.0).capture()
		Thread.currentThread().interrupt()
		try {
			org.junit.jupiter.api.Assertions.assertThrows(java.util.concurrent.CancellationException::class.java) {
				Solver.solve(input, configuration())
			}
			assertTrue(Thread.currentThread().isInterrupted)
		} finally {
			Thread.interrupted()
		}
	}

	@Test
	fun testBlindAutoId6T7T9TWithAndWithoutHands() {
		val synthHands = buildSynthCapture(seed = 101L, durS = 35.0, turning = true, yFloorM = -0.35, includeHands = true, injectGlitches = true)
		val synthNoHands = buildSynthCapture(seed = 202L, durS = 35.0, turning = true, yFloorM = 0.45, includeHands = false, injectGlitches = true)

		val cases = listOf(
			Triple(Topology.T6, synthNoHands, false),
			Triple(Topology.T7, synthNoHands, false),
			Triple(Topology.T9, synthHands, true),
			Triple(Topology.T9, synthNoHands, false),
		)

		for ((idx, spec) in cases.withIndex()) {
			val (topo, cap, useHands) = spec
			val blind = toBlindCapture(cap, topo, seed = 700L + idx, useHands = useHands)
			val (res, roles) = blind.identify()
			assertTrue(abs(res.lrSignedM) > 0.06 && res.snrLr >= 15.0, "$topo snrLr=${res.snrLr} expected >= 15")
			assertTrue(res.snrLr >= 15.0, "$topo snrLr=${res.snrLr}")
			assertEquals(blind.k, roles.size)
			for (bi in 0 until blind.k) {
				assertEquals(
					blind.trueRoles[bi],
					roles[bi],
					"$topo (hands=$useHands) role mismatch at blind idx $bi: expected ${TrackerRoles.roleLabel(blind.trueRoles[bi])} got ${TrackerRoles.roleLabel(roles[bi])}",
				)
				assertEquals(TrackerRoles.roleToBoneTier(blind.trueRoles[bi]), TrackerRoles.roleToBoneTier(roles[bi]))
			}
			if (topo == Topology.T9) {
				assertTrue(res.armKnown, "9T (hands=$useHands) expected armLrConfident=true")
			}
		}
	}

	@Test
	fun testLowTurnEmitsBoneTiersAndPrompt() {
		val cap = buildSynthCapture(seed = 303L, durS = 28.0, turning = false, yFloorM = 0.0, includeHands = false, injectGlitches = false)
		val blind = toBlindCapture(cap, Topology.T7, seed = 999L, useHands = false)
		val (res, roles) = blind.identify()
		assertFalse(abs(res.lrSignedM) > 0.06 && res.snrLr >= 15.0, "Expected lrConfident=false on zero-turn sagittal capture, got snrLr=${res.snrLr}")
		assertTrue(res.snrLr < 15.0, "Expected snrLr < 15 on zero-turn capture, got ${res.snrLr}")
		for (bi in 0 until blind.k) {
			assertEquals(
				TrackerRoles.roleToBoneTier(blind.trueRoles[bi]),
				TrackerRoles.roleToBoneTier(roles[bi]),
				"BoneTier mismatch on low-turn capture at blind idx $bi",
			)
		}
	}

	@Test
	fun testSwapDetectionBatchAndSoa() {
		val clean9T = buildSynthCapture(seed = 404L, durS = 35.0, turning = true, yFloorM = 0.0, includeHands = true)
		val clean6T = maskTopology(clean9T, Topology.T6)
		val clean7T = maskTopology(clean9T, Topology.T7)

		// Zero false alarms across clean 6T / 7T / 9T
		for ((name, cap) in listOf("6T" to clean6T, "7T" to clean7T, "9T" to clean9T)) {
			val sw = cap.checkRoles()
			assertTrue(sw.isEmpty(), "Clean $name should produce 0 swaps, got: $sw")
		}

		// Swapped captures via assigned capture & shuffled capture(assignedRoles)
		val swapPairs = listOf(
			Triple(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH, "L_TH<->R_TH"),
			Triple(IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN, "L_SH<->R_SH"),
			Triple(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST, "HIP<->CHEST"),
			Triple(IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST, "HIP<->WAIST"),
			Triple(IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA, "L_UA<->R_UA"),
		)
		var thighOnlyCands: List<dev.slimevr.tracking.processor.ik.SwapCandidate>? = null
		var shinOnlyCands: List<dev.slimevr.tracking.processor.ik.SwapCandidate>? = null
		for ((ra, rb, expectedLabel) in swapPairs) {
			val swappedSoa = swapSoaRoles(clean9T, ra, rb)
			val candidates = swappedSoa.checkRoles()
			if (expectedLabel == "L_TH<->R_TH") thighOnlyCands = candidates
			if (expectedLabel == "L_SH<->R_SH") shinOnlyCands = candidates
			assertTrue(
				candidates.any { it.roleA == minOf(ra, rb) && it.roleB == maxOf(ra, rb) && it.label == expectedLabel },
				"Expected $expectedLabel in assigned capture, got $candidates",
			)

			// Also test via shuffled capture(..., assignedRoles = swappedRoles)
			val blind = toBlindCapture(clean9T, Topology.T9, seed = 555L + ra * 17L + rb, useHands = true)
			val wrongAssigned = blind.trueRoles.copyOf()
			val idxA = wrongAssigned.indexOfFirst { it == ra }
			val idxB = wrongAssigned.indexOfFirst { it == rb }
			wrongAssigned[idxA] = rb
			wrongAssigned[idxB] = ra
			val (res, _) = blind.identify(wrongAssigned, false)
			assertTrue(
				res.swapCandidates.any { it.label == expectedLabel },
				"Expected $expectedLabel from shuffled capture(assignedRoles), got ${res.swapCandidates}",
			)
		}

		// Also verify 9T_nohands L_UA<->R_UA swap via shoulder turning lock alone
		val swappedArmNoHands = swapSoaRoles(clean9T, IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA)
		val armNoHandsCands = swappedArmNoHands.checkRoles(false)
		assertTrue(
			armNoHandsCands.any { it.label == "L_UA<->R_UA" },
			"Expected L_UA<->R_UA without controllers via shoulder lock, got $armNoHandsCands",
		)

		// Single-pair leg swap disambiguation: thigh swap must NOT emit L_SH<->R_SH, shin swap must prioritize/solo L_SH<->R_SH
		assertTrue(
			thighOnlyCands!!.any { it.label == "L_TH<->R_TH" } && thighOnlyCands.none { it.label == "L_SH<->R_SH" },
			"Single L_TH<->R_TH swap should not emit L_SH<->R_SH: $thighOnlyCands",
		)
		assertTrue(
			shinOnlyCands!!.isNotEmpty() && shinOnlyCands[0].label == "L_SH<->R_SH" && shinOnlyCands.none { it.label == "L_TH<->R_TH" },
			"Single L_SH<->R_SH swap should report L_SH<->R_SH solo: $shinOnlyCands",
		)
	}

	@Test
	fun testLiveSwapMonitorCleanSwapResetDismissAndZeroAlloc() {
		val capClean = buildSynthCapture(seed = 505L, durS = 54.0, fsHz = 160.0, turning = true, includeHands = true)
		val ring = SharedRawPoseRing()
		val monitor = LiveSwapMonitor(ring)
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		val qPhys28 = FloatArray(28).apply { for (k in 0 until 7) this[k * 4 + 3] = 1f }
		val baseNs = 1_000_000_000L

		// 1. Stationary pre-check: zero-motion frames must not reach minMotionFrames
		for (s in 0 until 450) {
			System.arraycopy(capClean.qRaw9x4, 0, qr36, 0, 36)
			ar27.fill(0f)
			ring.ingestDirect(
				nowNs = baseNs + (s * 25_000_000L),
				phX = capClean.ph[0],
				phY = capClean.ph[1],
				phZ = capClean.ph[2],
				hmdW = capClean.hmdRot[3],
				hmdX = capClean.hmdRot[0],
				hmdY = capClean.hmdRot[1],
				hmdZ = capClean.hmdRot[2],
				hmdValid = true,
				hasWaist = true,
				conn = 0x1FF,
				fresh = 0x1FF,
				qRaw36 = qr36,
				aRaw27 = ar27,
				qPhys28 = qPhys28,
			)
		}
		assertEquals(450, monitor.sampleCount)
		assertTrue(monitor.motionSampleCount < 50, "Stationary samples should yield minimal motion frames, got ${monitor.motionSampleCount}")
		assertNull(monitor.evaluateIfDue(nowS = 12.0))
		monitor.reset()
		ring.onFullOrMountingReset()
		assertEquals(0, monitor.sampleCount)

		// 2. Zero per-tick allocation verification + clean 50s ring wrap-around (exceeding CAP=2048)
		val threadBean = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		var cleanTriggerCount = 0
		// JIT warmup before allocation check (exercise full CAP=2048 ring wrap-around)
		for (iterWarm in 0 until 2) {
			for (i in 0 until capClean.n) {
				System.arraycopy(capClean.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(capClean.aRaw9x3, i * 27, ar27, 0, 27)
				ring.ingestDirect(
					nowNs = baseNs + (capClean.tSec[i] * 1e9).toLong(),
					phX = capClean.ph[i * 3 + 0],
					phY = capClean.ph[i * 3 + 1],
					phZ = capClean.ph[i * 3 + 2],
					hmdW = capClean.hmdRot[i * 4 + 3],
					hmdX = capClean.hmdRot[i * 4 + 0],
					hmdY = capClean.hmdRot[i * 4 + 1],
					hmdZ = capClean.hmdRot[i * 4 + 2],
					hmdValid = true,
					hasWaist = true,
					conn = capClean.connMask[i],
					fresh = capClean.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					qPhys28 = qPhys28,
					hasHL = capClean.hasHandL[i],
					hlX = capClean.handPosL[i * 3 + 0],
					hlY = capClean.handPosL[i * 3 + 1],
					hlZ = capClean.handPosL[i * 3 + 2],
					hasHR = capClean.hasHandR[i],
					hrX = capClean.handPosR[i * 3 + 0],
					hrY = capClean.handPosR[i * 3 + 1],
					hrZ = capClean.handPosR[i * 3 + 2],
				)
			}
			monitor.reset()
			ring.onFullOrMountingReset()
		}

		val tid = Thread.currentThread().id
		if (threadBean != null && threadBean.isThreadAllocatedMemorySupported) {
			threadBean.getThreadAllocatedBytes(tid)
		}
		val allocBefore = if (threadBean != null && threadBean.isThreadAllocatedMemorySupported) {
			threadBean.getThreadAllocatedBytes(tid)
		} else {
			-1L
		}
		for (i in 0 until capClean.n) {
			System.arraycopy(capClean.qRaw9x4, i * 36, qr36, 0, 36)
			System.arraycopy(capClean.aRaw9x3, i * 27, ar27, 0, 27)
			ring.ingestDirect(
				nowNs = baseNs + (capClean.tSec[i] * 1e9).toLong(),
				phX = capClean.ph[i * 3 + 0],
				phY = capClean.ph[i * 3 + 1],
				phZ = capClean.ph[i * 3 + 2],
				hmdW = capClean.hmdRot[i * 4 + 3],
				hmdX = capClean.hmdRot[i * 4 + 0],
				hmdY = capClean.hmdRot[i * 4 + 1],
				hmdZ = capClean.hmdRot[i * 4 + 2],
				hmdValid = true,
				hasWaist = true,
				conn = capClean.connMask[i],
				fresh = capClean.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				qPhys28 = qPhys28,
				hasHL = capClean.hasHandL[i],
				hlX = capClean.handPosL[i * 3 + 0],
				hlY = capClean.handPosL[i * 3 + 1],
				hlZ = capClean.handPosL[i * 3 + 2],
				hasHR = capClean.hasHandR[i],
				hrX = capClean.handPosR[i * 3 + 0],
				hrY = capClean.handPosR[i * 3 + 1],
				hrZ = capClean.handPosR[i * 3 + 2],
			)
		}
		val allocAfter = if (allocBefore >= 0L) threadBean!!.getThreadAllocatedBytes(tid) else -1L
		if (allocBefore >= 0L) {
			val allocDelta = allocAfter - allocBefore
			assertEquals(0L, allocDelta, "SharedRawPoseRing.ingestDirect must allocate 0 bytes across ${capClean.n} ticks, allocated $allocDelta B")
		}
		assertEquals(LiveSwapMonitor.CAP, monitor.sampleCount)
		val alertClean = monitor.evaluateIfDue(nowS = 50.0)
		if (alertClean != null) cleanTriggerCount++
		assertEquals(0, cleanTriggerCount, "Clean capture must trigger 0 alerts, got $alertClean")
		assertNull(monitor.activeAlert)

		// 3. Prompt swap detection + dismiss() + reset() across L_TH<->R_TH, L_SH<->R_SH, HIP<->CHEST, L_UA<->R_UA
		val liveSwaps = listOf(
			Triple(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH, "L_TH<->R_TH"),
			Triple(IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN, "L_SH<->R_SH"),
			Triple(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST, "HIP<->CHEST"),
			Triple(IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA, "L_UA<->R_UA"),
		)
		for ((ra, rb, expectedLabel) in liveSwaps) {
			monitor.reset()
			ring.onFullOrMountingReset()
			val swCap = swapSoaRoles(capClean, ra, rb)
			var detected: dev.slimevr.tracking.processor.ik.SwapAlert? = null
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				ring.ingestDirect(
					nowNs = baseNs + (swCap.tSec[i] * 1e9).toLong(),
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					hmdW = swCap.hmdRot[i * 4 + 3],
					hmdX = swCap.hmdRot[i * 4 + 0],
					hmdY = swCap.hmdRot[i * 4 + 1],
					hmdZ = swCap.hmdRot[i * 4 + 2],
					hmdValid = true,
					hasWaist = true,
					conn = swCap.connMask[i],
					fresh = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					qPhys28 = qPhys28,
					hasHL = swCap.hasHandL[i],
					hlX = swCap.handPosL[i * 3 + 0],
					hlY = swCap.handPosL[i * 3 + 1],
					hlZ = swCap.handPosL[i * 3 + 2],
					hasHR = swCap.hasHandR[i],
					hrX = swCap.handPosR[i * 3 + 0],
					hrY = swCap.handPosR[i * 3 + 1],
					hrZ = swCap.handPosR[i * 3 + 2],
				)
				val al = monitor.evaluateIfDue(nowS = swCap.tSec[i])
				if (al != null && detected == null) {
					detected = al
					break
				}
			}
			assertNotNull(detected, "LiveSwapMonitor failed to detect $expectedLabel")
			assertTrue(detected!!.candidates.any { it.label == expectedLabel }, "Expected $expectedLabel in ${detected.candidates}")
			assertEquals(detected, monitor.activeAlert)

			// Dismiss keeps alert suppressed on subsequent evaluations until reset()
			monitor.dismiss()
			assertNull(monitor.activeAlert)
			assertNull(monitor.evaluateIfDue(nowS = 100.0))
			assertNull(monitor.activeAlert)
		}
	}

	@Test
	fun testLiveSwapMonitorIngestFromSkeleton() {
		fun mkTracker(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = pos.name,
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isHmd = pos == TrackerPosition.HEAD,
			allowReset = !hasPos,
			allowMounting = false,
		).apply {
			status = TrackerStatus.OK
			if (hasPos) position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		val tHead = mkTracker(0, TrackerPosition.HEAD, hasPos = true)
		val tImus = arrayOf(
			mkTracker(1, TrackerPosition.HIP),
			mkTracker(2, TrackerPosition.WAIST),
			mkTracker(3, TrackerPosition.CHEST),
			mkTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			mkTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
			mkTracker(8, TrackerPosition.LEFT_UPPER_ARM),
			mkTracker(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val all = listOf(tHead) + tImus.toList()
		val hpm = HumanPoseManager(all, mapOf(SkeletonConfigOffsets.HEAD to 0.12f))
		val skel = HumanSkeleton(hpm, all)
		try {
			val cap = buildSynthCapture(seed = 606L, durS = 30.0, fsHz = 160.0, turning = true, includeHands = false)
			val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
			val monitor = LiveSwapMonitor()
			val receipt = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			val t0Ns = 1_000_000_000L

			var alert: dev.slimevr.tracking.processor.ik.SwapAlert? = null
			for (i in 0 until swCap.n) {
				tHead.position = Vector3(swCap.ph[i * 3 + 0], swCap.ph[i * 3 + 1], swCap.ph[i * 3 + 2])
				tHead.setRotation(Quaternion(swCap.hmdRot[i * 4 + 3], swCap.hmdRot[i * 4 + 0], swCap.hmdRot[i * 4 + 1], swCap.hmdRot[i * 4 + 2]))
				for (k in 0 until 9) {
					val qo = i * 36 + k * 4
					val ao = i * 27 + k * 3
					tImus[k].setRotation(Quaternion(swCap.qRaw9x4[qo + 3], swCap.qRaw9x4[qo + 0], swCap.qRaw9x4[qo + 1], swCap.qRaw9x4[qo + 2]))
					val world = Vector3(swCap.aRaw9x3[ao], swCap.aRaw9x3[ao + 1], swCap.aRaw9x3[ao + 2])
					tImus[k].setAcceleration(tImus[k].getRawRotation().inv().sandwich(world))
				}
				val nowNs = t0Ns + (swCap.tSec[i] * 1e9).toLong()
				receipt.setLong(tHead, nowNs)
				for (tracker in tImus) receipt.setLong(tracker, nowNs)
				monitor.ingestFromSkeleton(skel, nowNs)
				val al = monitor.evaluateIfDue(nowS = swCap.tSec[i])
				if (al != null && alert == null) {
					alert = al
					break
				}
			}
			assertNotNull(alert, "Expected ingestFromSkeleton LiveSwapMonitor to detect L_TH<->R_TH")
			assertTrue(alert!!.candidates.any { it.label == "L_TH<->R_TH" })
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// Tier 1, one core, one 70 s recording (<32 MiB). A moving limb by itself
	// cannot establish a switch to the torso, even with connected frozen hands.
	@Test
	fun testSeatedMotionWithFrozenHandsDoesNotReassignChest() {
		checkLiveSwap("rec_2026-11-29_004611.slimebin", 1530.0, 1600.0, 1570.0)
	}

	// Tier 1, one core, one 60 s slice (<32 MiB). Hands moving together can
	// suggest an arm mirror that contradicts the measured shoulder turn.
	@Test
	fun testCloseHandsDoNotOverrideMeasuredShoulderSides() {
		checkLiveSwap("rec_2026-11-30_023041.slimebin", 1010.0, 1070.0, 1055.0)
	}

	// Tier 1, one core, <32 MiB. At 1060 s the close hands suggest a false arm
	// exchange. An independent hip/chest exchange must survive in both the
	// warning text and the permutation used when the wearer accepts it.
	@Test
	fun testCloseHandsDoNotHideIndependentSwap() {
		checkLiveSwap("rec_2026-11-30_023041.slimebin", 1010.0, 1060.1, 1060.0, swapTorso = true)
	}

	private fun checkLiveSwap(name: String, start: Double, end: Double, firstCheck: Double, swapTorso: Boolean = false) {
		val file = File(SESSIONS_DIR, name)
		assumeTrue(file.exists(), "Local recording not present")
		val sl = SlimebinTestCache.loadSlice(file, start, end, stride = 1)
		val ring = SharedRawPoseRing()
		val monitor = LiveSwapMonitor(ring)
		val adjusted = FloatArray(28)
		var freshArms = 0
		var next = firstCheck
		val sources = if (swapTorso) intArrayOf(2, 1, 0, 3, 4, 5, 6, 7, 8) else IntArray(9) { it }
		val raw = FloatArray(36)
		val acc = FloatArray(27)
		var checked = false
		for (i in sl.t.indices) {
			var conn = 0
			var fresh = 0
			for (k in 0..8) {
				val src = sources[k]
				sl.qRawFlat[i].copyInto(raw, 4 * k, 4 * src, 4 * src + 4)
				sl.aRawFlat[i].copyInto(acc, 3 * k, 3 * src, 3 * src + 3)
				if (sl.flags[i] and (1 shl (15 + src)) == 0) continue
				val age = sl.ageMsFlat[i][src]
				conn = conn or (1 shl k)
				if (age > -1f && age <= 50f) fresh = fresh or (1 shl k)
			}
			if (fresh and 0x184 == 0x184) freshArms++
			val p = sl.pHmd[i]
			val q = sl.qHmd[i]
			val left = sl.pLHand[i]
			val right = sl.pRHand[i]
			ring.ingestDirect(
				(sl.t[i] * 1e9).toLong(), p.x, p.y, p.z, q.w, q.x, q.y, q.z, true, true,
				conn, fresh, raw, acc, adjusted,
				sl.flags[i] and (1 shl 13) != 0, left.x, left.y, left.z,
				sl.flags[i] and (1 shl 14) != 0, right.x, right.y, right.z,
			)
			if (sl.t[i] >= next) {
				val alert = monitor.evaluateIfDue(sl.t[i], minEvalIntervalS = 0.0)
				if (swapTorso) {
					assertNotNull(alert)
					assertEquals(listOf("HIP<->CHEST"), alert!!.candidates.map { it.label })
					assertEquals(sources.toList(), alert.rawSlotForCanonical.toList())
				} else {
					assertNull(alert, "Unexpected swap at ${sl.t[i]}")
				}
				checked = true
				next += 5.0
			}
		}
		assertTrue(checked)
		assertTrue(freshArms > sl.t.size * 0.9)
		assertTrue(monitor.motionSampleCount >= LiveSwapMonitor.DEFAULT_MIN_MOTION_FRAMES)
	}

	@Test
	fun testRealSlimebinBlindAutoIdAndSwapCheck() {
		val f = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		assumeTrue(f.exists(), "Local recording not present: ${f.path}")

		// Load [70..205 s] via buffered SlimebinTestCache (real full capture with turning + bends + arms, snrLr >= 15)
		val sl = SlimebinTestCache.loadSlice(f, 70.0, 205.0, stride = 1)
		val n = sl.t.size
		assumeTrue(n >= 1000)

		val tSec = DoubleArray(n) { sl.t[it] - 70.0 }
		val ph = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val connMask = IntArray(n)
		val freshMask = IntArray(n)
		val qRaw9x4 = FloatArray(n * 36)
		val aRaw9x3 = FloatArray(n * 27)
		val hasHandL = BooleanArray(n)
		val handPosL = FloatArray(n * 3)
		val hasHandR = BooleanArray(n)
		val handPosR = FloatArray(n * 3)

		for (i in 0 until n) {
			val flags = sl.flags[i]
			val p = sl.pHmd[i]
			val q = sl.qHmd[i]
			ph[i * 3 + 0] = p.x
			ph[i * 3 + 1] = p.y
			ph[i * 3 + 2] = p.z
			hmdRot[i * 4 + 0] = q.x
			hmdRot[i * 4 + 1] = q.y
			hmdRot[i * 4 + 2] = q.z
			hmdRot[i * 4 + 3] = q.w
			hasHandL[i] = (flags and (1 shl 13)) != 0
			handPosL[i * 3 + 0] = sl.pLHand[i].x
			handPosL[i * 3 + 1] = sl.pLHand[i].y
			handPosL[i * 3 + 2] = sl.pLHand[i].z
			hasHandR[i] = (flags and (1 shl 14)) != 0
			handPosR[i * 3 + 0] = sl.pRHand[i].x
			handPosR[i * 3 + 1] = sl.pRHand[i].y
			handPosR[i * 3 + 2] = sl.pRHand[i].z
			var cMask = 0
			var fMask = 0
			val ages = sl.ageMsFlat[i]
			for (j in 0 until 9) {
				val conn = (flags and (1 shl (15 + j))) != 0
				if (conn) cMask = cMask or (1 shl j)
				if (conn && ages[j] in -0.5f..50.0f) fMask = fMask or (1 shl j)
			}
			connMask[i] = cMask
			freshMask[i] = fMask
			System.arraycopy(sl.qRawFlat[i], 0, qRaw9x4, i * 36, 36)
			System.arraycopy(sl.aRawFlat[i], 0, aRaw9x3, i * 27, 27)
		}

		val cap = SynthCapture(
			n = n,
			tSec = tSec,
			ph = ph,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = freshMask,
			qRaw9x4 = qRaw9x4,
			aRaw9x3 = aRaw9x3,
			hasHandL = hasHandL,
			handPosL = handPosL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			yFloorM = 0.0,
		)
		val blind = toBlindCapture(cap, Topology.T9, seed = 20261128L, useHands = true)
		val (res, roles) = blind.identify()
		assertTrue(abs(res.lrSignedM) > 0.06 && res.snrLr >= 15.0, "Real 074153 snrLr=${res.snrLr}")
		assertTrue(roles.contentEquals(blind.trueRoles), "Real 074153 blind ID mismatch!")

		val cleanSwaps = cap.checkRoles()
		assertTrue(cleanSwaps.isEmpty(), "Clean real 074153 produced false swap: $cleanSwaps")

		// Verify LiveSwapMonitor on real 074153: zero false alarms when clean, detects swaps when injected
		val realRing = SharedRawPoseRing()
		val realMon = LiveSwapMonitor(realRing)
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		val qPhys28 = FloatArray(28).apply { for (k in 0 until 7) this[k * 4 + 3] = 1f }
		val baseNs = 1_000_000_000L
		for (i in 0 until cap.n) {
			System.arraycopy(cap.qRaw9x4, i * 36, qr36, 0, 36)
			System.arraycopy(cap.aRaw9x3, i * 27, ar27, 0, 27)
			realRing.ingestDirect(
				nowNs = baseNs + (cap.tSec[i] * 1e9).toLong(),
				phX = cap.ph[i * 3 + 0],
				phY = cap.ph[i * 3 + 1],
				phZ = cap.ph[i * 3 + 2],
				hmdW = cap.hmdRot[i * 4 + 3],
				hmdX = cap.hmdRot[i * 4 + 0],
				hmdY = cap.hmdRot[i * 4 + 1],
				hmdZ = cap.hmdRot[i * 4 + 2],
				hmdValid = true,
				hasWaist = true,
				conn = cap.connMask[i],
				fresh = cap.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				qPhys28 = qPhys28,
				hasHL = cap.hasHandL[i],
				hlX = cap.handPosL[i * 3 + 0],
				hlY = cap.handPosL[i * 3 + 1],
				hlZ = cap.handPosL[i * 3 + 2],
				hasHR = cap.hasHandR[i],
				hrX = cap.handPosR[i * 3 + 0],
				hrY = cap.handPosR[i * 3 + 1],
				hrZ = cap.handPosR[i * 3 + 2],
			)
			assertNull(realMon.evaluateIfDue(cap.tSec[i]), "Real clean 074153 triggered false LiveSwapMonitor alert at t=${cap.tSec[i]}")
		}
		for ((ra, rb, label) in listOf(
			Triple(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH, "L_TH<->R_TH"),
			Triple(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST, "HIP<->CHEST"),
		)) {
			val swReal = swapSoaRoles(cap, ra, rb)
			val swCands = swReal.checkRoles()
			assertTrue(swCands.any { it.label == label }, "Real 074153 swapped $label missed: $swCands")
		}
	}

	@Test
	fun testConcurrentLiveSwapMonitorNonBlockingIngestAndEpochDiscard() {
		val cap = buildSynthCapture(seed = 808L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = true)
		val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
		val ring = SharedRawPoseRing()
		val monitor = LiveSwapMonitor(ring)
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		val qPhys28 = FloatArray(28).apply { for (k in 0 until 7) this[k * 4 + 3] = 1f }
		val baseNs = 1_000_000_000L
		for (i in 0 until swCap.n) {
			System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
			System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
			ring.ingestDirect(
				nowNs = baseNs + (swCap.tSec[i] * 1e9).toLong(),
				phX = swCap.ph[i * 3 + 0],
				phY = swCap.ph[i * 3 + 1],
				phZ = swCap.ph[i * 3 + 2],
				hmdW = swCap.hmdRot[i * 4 + 3],
				hmdX = swCap.hmdRot[i * 4 + 0],
				hmdY = swCap.hmdRot[i * 4 + 1],
				hmdZ = swCap.hmdRot[i * 4 + 2],
				hmdValid = true,
				hasWaist = true,
				conn = swCap.connMask[i],
				fresh = swCap.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				qPhys28 = qPhys28,
				hasHL = swCap.hasHandL[i],
				hlX = swCap.handPosL[i * 3 + 0],
				hlY = swCap.handPosL[i * 3 + 1],
				hlZ = swCap.handPosL[i * 3 + 2],
				hasHR = swCap.hasHandR[i],
				hrX = swCap.handPosR[i * 3 + 0],
				hrY = swCap.handPosR[i * 3 + 1],
				hrZ = swCap.handPosR[i * 3 + 2],
			)
		}

		val workerError = AtomicReference<Throwable?>(null)
		val workerAlertSeen = AtomicBoolean(false)
		val workerDone = AtomicBoolean(false)

		val worker = Thread {
			try {
				for (iter in 0 until 3) {
					val res = monitor.evaluateIfDue(nowS = 100.0 + iter * 10.0, minEvalIntervalS = 0.0)
					if (res != null && res.candidates.any { it.label == "L_TH<->R_TH" }) {
						workerAlertSeen.set(true)
					}
				}
			} catch (t: Throwable) {
				workerError.set(t)
			} finally {
				workerDone.set(true)
			}
		}.apply {
			isDaemon = true
			start()
		}

		var maxIngestMs = 0.0
		var ingestsDuringEval = 0
		var idx = 0
		while (!workerDone.get() && ingestsDuringEval < 500) {
			val s = idx % swCap.n
			System.arraycopy(swCap.qRaw9x4, s * 36, qr36, 0, 36)
			System.arraycopy(swCap.aRaw9x3, s * 27, ar27, 0, 27)
			val tNs0 = System.nanoTime()
			ring.ingestDirect(
				nowNs = baseNs + ((30.0 + idx * 0.005) * 1e9).toLong(),
				phX = swCap.ph[s * 3 + 0],
				phY = swCap.ph[s * 3 + 1],
				phZ = swCap.ph[s * 3 + 2],
				hmdW = swCap.hmdRot[s * 4 + 3],
				hmdX = swCap.hmdRot[s * 4 + 0],
				hmdY = swCap.hmdRot[s * 4 + 1],
				hmdZ = swCap.hmdRot[s * 4 + 2],
				hmdValid = true,
				hasWaist = true,
				conn = swCap.connMask[s],
				fresh = swCap.freshMask[s],
				qRaw36 = qr36,
				aRaw27 = ar27,
				qPhys28 = qPhys28,
				hasHL = swCap.hasHandL[s],
				hlX = swCap.handPosL[s * 3 + 0],
				hlY = swCap.handPosL[s * 3 + 1],
				hlZ = swCap.handPosL[s * 3 + 2],
				hasHR = swCap.hasHandR[s],
				hrX = swCap.handPosR[s * 3 + 0],
				hrY = swCap.handPosR[s * 3 + 1],
				hrZ = swCap.handPosR[s * 3 + 2],
			)
			val dtMs = (System.nanoTime() - tNs0) * 1e-6
			if (dtMs > maxIngestMs) maxIngestMs = dtMs
			ingestsDuringEval++
			idx++
			Thread.sleep(1L)
		}
		worker.join(15_000L)
		assertNull(workerError.get(), "Background evaluateIfDue threw: ${workerError.get()}")
		assertTrue(workerDone.get(), "Background evaluateIfDue worker did not finish in time")
		assertTrue(workerAlertSeen.get(), "Expected background evaluateIfDue to detect L_TH<->R_TH swap")
		assertTrue(maxIngestMs < 15.0, "ingestSample must never block on background solve (max=${"%.2f".format(maxIngestMs)} ms)")

		// Verify dismiss() + reset() epoch guards clear activeAlert cleanly
		monitor.dismiss()
		assertTrue(monitor.isDismissed)
		assertNull(monitor.activeAlert)
		assertNull(monitor.evaluateIfDue(nowS = 200.0, minEvalIntervalS = 0.0))

		monitor.reset()
		assertFalse(monitor.isDismissed)
		assertNull(monitor.activeAlert)
		assertEquals(0, monitor.sampleCount)
		assertEquals(0, monitor.motionSampleCount)
	}

	@Test
	fun testTrackA_LiveSwapMonitorWorkspaceReusePacingParityAndRelease() {
		val cap = buildSynthCapture(seed = 909L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = true)
		val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
		val qPhys28 = FloatArray(28).apply { for (k in 0 until 7) this[k * 4 + 3] = 1f }
		val baseNs = 1_000_000_000L

		fun feedAll(ring: SharedRawPoseRing, extraTicks: Int = 0) {
			val qr36 = FloatArray(36)
			val ar27 = FloatArray(27)
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				ring.ingestDirect(
					nowNs = baseNs + (swCap.tSec[i] * 1e9).toLong(),
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					hmdW = swCap.hmdRot[i * 4 + 3],
					hmdX = swCap.hmdRot[i * 4 + 0],
					hmdY = swCap.hmdRot[i * 4 + 1],
					hmdZ = swCap.hmdRot[i * 4 + 2],
					hmdValid = true,
					hasWaist = true,
					conn = swCap.connMask[i],
					fresh = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					qPhys28 = qPhys28,
					hasHL = swCap.hasHandL[i],
					hlX = swCap.handPosL[i * 3 + 0],
					hlY = swCap.handPosL[i * 3 + 1],
					hlZ = swCap.handPosL[i * 3 + 2],
					hasHR = swCap.hasHandR[i],
					hrX = swCap.handPosR[i * 3 + 0],
					hrY = swCap.handPosR[i * 3 + 1],
					hrZ = swCap.handPosR[i * 3 + 2],
				)
			}
			for (e in 0 until extraTicks) {
				val s = swCap.n - 1
				System.arraycopy(swCap.qRaw9x4, s * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, s * 27, ar27, 0, 27)
				ring.ingestDirect(
					nowNs = baseNs + ((swCap.tSec[s] + (e + 1) * 0.03) * 1e9).toLong(),
					phX = swCap.ph[s * 3 + 0],
					phY = swCap.ph[s * 3 + 1],
					phZ = swCap.ph[s * 3 + 2],
					hmdW = swCap.hmdRot[s * 4 + 3],
					hmdX = swCap.hmdRot[s * 4 + 0],
					hmdY = swCap.hmdRot[s * 4 + 1],
					hmdZ = swCap.hmdRot[s * 4 + 2],
					hmdValid = true,
					hasWaist = true,
					conn = swCap.connMask[s],
					fresh = swCap.freshMask[s],
					qRaw36 = qr36,
					aRaw27 = ar27,
					qPhys28 = qPhys28,
					hasHL = swCap.hasHandL[s],
					hlX = swCap.handPosL[s * 3 + 0],
					hlY = swCap.handPosL[s * 3 + 1],
					hlZ = swCap.handPosL[s * 3 + 2],
					hasHR = swCap.hasHandR[s],
					hrX = swCap.handPosR[s * 3 + 0],
					hrY = swCap.handPosR[s * 3 + 1],
					hrZ = swCap.handPosR[s * 3 + 2],
				)
			}
		}

		// 1. Paced vs unpaced exact behavioral parity + sub-ms CooperativePacer slicing
		val ringUnpaced = SharedRawPoseRing()
		val ringPaced = SharedRawPoseRing()
		val monUnpaced = LiveSwapMonitor(ringUnpaced)
		val monPaced = LiveSwapMonitor(ringPaced)
		assertFalse(monUnpaced.hasAllocatedWorkspace())
		assertFalse(monPaced.hasAllocatedWorkspace())
		feedAll(ringUnpaced)
		feedAll(ringPaced)

		val alertUnpaced = monUnpaced.evaluateIfDue(nowS = 100.0, minEvalIntervalS = 0.0, paceEnabled = false)
		val alertPaced = monPaced.evaluateIfDue(nowS = 100.0, minEvalIntervalS = 0.0, paceEnabled = true)
		assertNotNull(alertUnpaced, "Unpaced evaluateIfDue must detect L_TH<->R_TH swap")
		assertNotNull(alertPaced, "Paced evaluateIfDue must detect L_TH<->R_TH swap")
		assertEquals(
			alertUnpaced!!.candidates.map { it.label },
			alertPaced!!.candidates.map { it.label },
			"Paced vs unpaced candidate labels must match exactly",
		)
		assertEquals(
			alertUnpaced.candidates.first().gapScore,
			alertPaced.candidates.first().gapScore,
			1e-9,
			"Paced vs unpaced swap gapScore must match exactly",
		)
		assertEquals(
			alertUnpaced.snrLr,
			alertPaced.snrLr,
			1e-9,
			"Paced vs unpaced snrLr must match exactly",
		)
		assertTrue(monPaced.hasAllocatedWorkspace(), "Workspace should stay allocated for reuse after eval")
		assertTrue(monPaced.evalPacer.yieldCount > 0L, "Paced LiveSwapMonitor must yield cooperatively")
		// Allow generous OS scheduling headroom under JUnit while catching any multi-ms unpaced regression
		assertTrue(
			monPaced.evalPacer.maxSliceNs < 5_000_000L,
			"Paced maxSliceNs too high: ${monPaced.evalPacer.maxSliceNs * 1e-6} ms",
		)

		// 2. Workspace reuse allocation drop on repeat evaluation (bump ringSeq so full solve re-runs)
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		val sLast = swCap.n - 1
		System.arraycopy(swCap.qRaw9x4, sLast * 36, qr36, 0, 36)
		System.arraycopy(swCap.aRaw9x3, sLast * 27, ar27, 0, 27)
		ringUnpaced.ingestDirect(
			nowNs = baseNs + ((swCap.tSec[sLast] + 0.05) * 1e9).toLong(),
			phX = swCap.ph[sLast * 3 + 0],
			phY = swCap.ph[sLast * 3 + 1],
			phZ = swCap.ph[sLast * 3 + 2],
			hmdW = swCap.hmdRot[sLast * 4 + 3],
			hmdX = swCap.hmdRot[sLast * 4 + 0],
			hmdY = swCap.hmdRot[sLast * 4 + 1],
			hmdZ = swCap.hmdRot[sLast * 4 + 2],
			hmdValid = true,
			hasWaist = true,
			conn = swCap.connMask[sLast],
			fresh = swCap.freshMask[sLast],
			qRaw36 = qr36,
			aRaw27 = ar27,
			qPhys28 = qPhys28,
			hasHL = swCap.hasHandL[sLast],
			hlX = swCap.handPosL[sLast * 3 + 0],
			hlY = swCap.handPosL[sLast * 3 + 1],
			hlZ = swCap.handPosL[sLast * 3 + 2],
			hasHR = swCap.hasHandR[sLast],
			hrX = swCap.handPosR[sLast * 3 + 0],
			hrY = swCap.handPosR[sLast * 3 + 1],
			hrZ = swCap.handPosR[sLast * 3 + 2],
		)
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported) {
			val tid = Thread.currentThread().id
			val b0 = tmx.getThreadAllocatedBytes(tid)
			val alert2 = monUnpaced.evaluateIfDue(nowS = 110.0, minEvalIntervalS = 0.0, paceEnabled = false)
			val b1 = tmx.getThreadAllocatedBytes(tid)
			val reuseBytes = b1 - b0
			assertNotNull(alert2)
			assertTrue(
				reuseBytes < 300_000L,
				"Repeat evaluateIfDue with reused EvalWorkspace must allocate < 300 KB (old 28 MB), got $reuseBytes B",
			)
		}

		// 3. Clean workspace release via releaseWorkspace(), dismiss(), and reset()
		monUnpaced.releaseWorkspace()
		assertFalse(monUnpaced.hasAllocatedWorkspace(), "releaseWorkspace() must free EvalWorkspace")

		monPaced.dismiss()
		assertFalse(monPaced.hasAllocatedWorkspace(), "dismiss() must release EvalWorkspace")

		val ringReset = SharedRawPoseRing()
		val monReset = LiveSwapMonitor(ringReset)
		feedAll(ringReset)
		assertNotNull(monReset.evaluateIfDue(nowS = 100.0, minEvalIntervalS = 0.0, paceEnabled = false))
		assertTrue(monReset.hasAllocatedWorkspace())
		monReset.reset()
		assertFalse(monReset.hasAllocatedWorkspace(), "reset() must release EvalWorkspace")
	}

	@Test
	fun testTrackA_LiveSwapMonitorConcurrentWorkspaceReleaseAndVisibility() {
		val cap = buildSynthCapture(seed = 911L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = true)
		val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
		val qPhys28 = FloatArray(28).apply { for (k in 0 until 7) this[k * 4 + 3] = 1f }
		val baseNs = 1_000_000_000L

		fun feedAll(ring: SharedRawPoseRing) {
			val qr36 = FloatArray(36)
			val ar27 = FloatArray(27)
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				ring.ingestDirect(
					nowNs = baseNs + (swCap.tSec[i] * 1e9).toLong(),
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					hmdW = swCap.hmdRot[i * 4 + 3],
					hmdX = swCap.hmdRot[i * 4 + 0],
					hmdY = swCap.hmdRot[i * 4 + 1],
					hmdZ = swCap.hmdRot[i * 4 + 2],
					hmdValid = true,
					hasWaist = true,
					conn = swCap.connMask[i],
					fresh = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					qPhys28 = qPhys28,
					hasHL = swCap.hasHandL[i],
					hlX = swCap.handPosL[i * 3 + 0],
					hlY = swCap.handPosL[i * 3 + 1],
					hlZ = swCap.handPosL[i * 3 + 2],
					hasHR = swCap.hasHandR[i],
					hrX = swCap.handPosR[i * 3 + 0],
					hrY = swCap.handPosR[i * 3 + 1],
					hrZ = swCap.handPosR[i * 3 + 2],
				)
			}
		}

		// 3. Real concurrent multi-threaded stress: request reset() / releaseWorkspace() while paced evaluateIfDue holds evalLock.
		val ringConc = SharedRawPoseRing()
		val monConc = LiveSwapMonitor(ringConc)
		for (iter in 0 until 4) {
			ringConc.onFullOrMountingReset()
			feedAll(ringConc)
			val started = CountDownLatch(1)
			val workerErr = AtomicReference<Throwable?>(null)
			val worker = Thread(
				{
					started.countDown()
					try {
						monConc.evaluateIfDue(
							nowS = 100.0 + iter * 10.0,
							minEvalIntervalS = 0.0,
							paceEnabled = true,
						)
					} catch (t: Throwable) {
						workerErr.set(t)
					}
				},
				"live-swap-release-race-$iter",
			)
			worker.start()
			assertTrue(started.await(5, TimeUnit.SECONDS), "Worker failed to start on iter=$iter")

			// Spin briefly until worker allocates @Volatile evalWorkspace (or finishes), then trigger release concurrently.
			val deadlineNs = System.nanoTime() + 5_000_000_000L
			while (!monConc.hasAllocatedWorkspace() && worker.isAlive && System.nanoTime() < deadlineNs) {
				Thread.yield()
			}
			if (iter % 2 == 0) {
				monConc.reset()
			} else {
				monConc.releaseWorkspace()
			}

			worker.join(10_000L)
			assertFalse(worker.isAlive, "Worker thread did not finish within 10 s on iter=$iter")
			assertNull(workerErr.get(), "Worker threw unexpected exception on iter=$iter: ${workerErr.get()}")
			assertFalse(
				monConc.hasAllocatedWorkspace(),
				"Concurrent ${if (iter % 2 == 0) "reset()" else "releaseWorkspace()"} must leave hasAllocatedWorkspace() == false (iter=$iter)",
			)
			if (iter % 2 == 0) assertNull(monConc.activeAlert)
		}
	}
}

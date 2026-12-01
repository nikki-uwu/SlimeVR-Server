package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BlindTrackerAutoId
import dev.slimevr.tracking.processor.ik.BoneTier
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.Topology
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
import java.lang.reflect.Modifier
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

class BlindTrackerAutoIdTest {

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
		private val SESSIONS_DIR = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate")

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
				val spineYawRelDeg: Double

				if (turning) {
					// Rich figure-8 turning, stepping, knee swings, and torso bends
					bodyYawDeg = 110.0 * sin(0.85 * t) + 50.0 * sin(1.65 * t + 0.4)
					walkX = 0.35 * sin(1.8 * t) + 0.12 * cos(2.9 * t)
					walkZ = 0.30 * cos(1.5 * t) - 0.30
					headYawRelDeg = 28.0 * sin(2.4 * t)
					headPitchDeg = 16.0 * sin(2.9 * t)

					val bendWave = max(0.0, sin(1.8 * t - 0.3))
					val stepPhase = 4.2 * t
					torsoPitchDeg = -36.0 * bendWave - 8.0 * (0.5 - 0.5 * cos(stepPhase))
					torsoRollDeg = 8.0 * sin(2.1 * t)
					hipPitchDeg = -15.0 * bendWave + 5.0 * sin(stepPhase)
					hipRollDeg = -4.0 * sin(2.1 * t)
					spineYawRelDeg = 12.0 * sin(1.9 * t)

					val stepL = 32.0 * sin(stepPhase)
					val stepR = -32.0 * sin(stepPhase)
					lThPitchDeg = 44.0 * bendWave + max(-15.0, stepL)
					rThPitchDeg = 44.0 * bendWave + max(-15.0, stepR)
					lThRollDeg = -6.0
					rThRollDeg = 6.0
					lShPitchDeg = -26.0 * bendWave - 38.0 * max(0.0, sin(stepPhase + 0.6))
					rShPitchDeg = -26.0 * bendWave - 38.0 * max(0.0, -sin(stepPhase + 0.6))
				} else {
					// Sagittal squats/bends only (zero yaw turn -> SNR_LR < 15)
					bodyYawDeg = 0.0
					walkX = 0.0
					walkZ = 0.0
					headYawRelDeg = 0.0
					headPitchDeg = 14.0 * sin(2.9 * t)
					val sq = 0.5 - 0.5 * cos(2.4 * t)
					torsoPitchDeg = -42.0 * sq
					torsoRollDeg = 0.0
					hipPitchDeg = -18.0 * sq
					hipRollDeg = 0.0
					spineYawRelDeg = 0.0
					lThPitchDeg = 62.0 * sq + 10.0 * max(0.0, sin(2.6 * t))
					rThPitchDeg = 62.0 * sq - 6.0 * max(0.0, -sin(2.6 * t))
					lThRollDeg = -5.0 * sq
					rThRollDeg = 5.0 * sq
					lShPitchDeg = -34.0 * sq - 14.0 * max(0.0, sin(2.6 * t))
					rShPitchDeg = -34.0 * sq + 8.0 * max(0.0, -sin(2.6 * t))
				}

				val qHip = eulerDegYzx(bodyYawDeg, hipPitchDeg, hipRollDeg)
				val qWaist = eulerDegYzx(bodyYawDeg + 0.5 * spineYawRelDeg, 0.5 * (hipPitchDeg + torsoPitchDeg), 0.5 * torsoRollDeg)
				val qChest = eulerDegYzx(bodyYawDeg + spineYawRelDeg, torsoPitchDeg, torsoRollDeg)
				val qHead = eulerDegYzx(bodyYawDeg + headYawRelDeg, headPitchDeg + 0.3 * torsoPitchDeg, 0.0)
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
					luaPitch = 42.0 * sin(2.2 * t)
					luaRoll = -38.0 * (0.5 + 0.5 * sin(1.5 * t))
					ruaPitch = 42.0 * cos(2.1 * t)
					ruaRoll = 38.0 * (0.5 + 0.5 * cos(1.4 * t))
					elbL = 55.0 * (0.5 - 0.5 * cos(1.8 * t))
					elbR = 55.0 * (0.5 - 0.5 * sin(1.7 * t))
				} else {
					luaPitch = 0.0
					luaRoll = -8.0
					ruaPitch = 0.0
					ruaRoll = 8.0
					elbL = 15.0
					elbR = 15.0
				}
				val qUaL = eulerDegYzx(bodyYawDeg + 12.0 * sin(1.8 * t), luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYawDeg - 12.0 * cos(1.7 * t), ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYawDeg + 12.0 * sin(1.8 * t), luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYawDeg - 12.0 * cos(1.7 * t), ruaPitch + elbR, ruaRoll)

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
			for (s in BlindTrackerAutoId.slotsForTopology(topology)) {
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
				yFloorM = blind.yFloorM,
			)
			assertTrue(res.ok, "Auto-ID failed for $topo (hands=$useHands)")
			assertEquals(topo, res.topology)
			assertTrue(res.lrConfident, "$topo snrLr=${res.snrLr} expected >= 15")
			assertTrue(res.snrLr >= 15.0, "$topo snrLr=${res.snrLr}")
			assertNull(res.promptMessage, "$topo unexpected prompt=${res.promptMessage}")
			assertTrue(res.swapCandidates.isEmpty())
			assertEquals(blind.k, res.predictedRoles.size)
			assertEquals(blind.k, res.boneTiers.size)
			for (bi in 0 until blind.k) {
				assertEquals(
					blind.trueRoles[bi],
					res.predictedRoles[bi],
					"$topo (hands=$useHands) role mismatch at blind idx $bi: expected ${BlindTrackerAutoId.roleLabel(blind.trueRoles[bi])} got ${BlindTrackerAutoId.roleLabel(res.predictedRoles[bi])}",
				)
				assertEquals(BlindTrackerAutoId.roleToBoneTier(blind.trueRoles[bi]), res.boneTiers[bi])
			}
			if (topo == Topology.T9) {
				assertTrue(res.armLrConfident, "9T (hands=$useHands) expected armLrConfident=true, snrUa=${res.snrUa}, wUaCm=${res.wUaCm}")
			}
		}
	}

	@Test
	fun testLowTurnEmitsBoneTiersAndPrompt() {
		val cap = buildSynthCapture(seed = 303L, durS = 28.0, turning = false, yFloorM = 0.0, includeHands = false, injectGlitches = false)
		val blind = toBlindCapture(cap, Topology.T7, seed = 999L, useHands = false)
		val res = BlindTrackerAutoId.solveFromCapture(
			n = blind.n,
			k = blind.k,
			tSec = blind.tSec,
			ph = blind.ph,
			hmdRot = blind.hmdRot,
			qBlind = blind.qBlind,
			aBlind = blind.aBlind,
			freshBlind = blind.freshBlind,
			yFloorM = blind.yFloorM,
		)
		assertTrue(res.ok)
		assertFalse(res.lrConfident, "Expected lrConfident=false on zero-turn sagittal capture, got snrLr=${res.snrLr}")
		assertTrue(res.snrLr < 15.0, "Expected snrLr < 15 on zero-turn capture, got ${res.snrLr}")
		assertEquals("Take 2 steps or turn slightly", res.promptMessage)
		assertEquals(blind.k, res.boneTiers.size)
		for (bi in 0 until blind.k) {
			assertEquals(
				BlindTrackerAutoId.roleToBoneTier(blind.trueRoles[bi]),
				res.boneTiers[bi],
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
			val sw = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
				n = cap.n,
				tSec = cap.tSec,
				ph = cap.ph,
				hmdRot = cap.hmdRot,
				connMask = cap.connMask,
				freshMask = cap.freshMask,
				qRaw = cap.qRaw9x4,
				aRaw = cap.aRaw9x3,
				hasHandL = cap.hasHandL,
				handPosL = cap.handPosL,
				hasHandR = cap.hasHandR,
				handPosR = cap.handPosR,
				yFloorM = cap.yFloorM,
			)
			assertTrue(sw.isEmpty(), "Clean $name should produce 0 swaps, got: $sw")
		}

		// Swapped captures via checkAssignedSwapsFromSoa & solveFromCapture(assignedRoles)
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
			val candidates = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
				n = swappedSoa.n,
				tSec = swappedSoa.tSec,
				ph = swappedSoa.ph,
				hmdRot = swappedSoa.hmdRot,
				connMask = swappedSoa.connMask,
				freshMask = swappedSoa.freshMask,
				qRaw = swappedSoa.qRaw9x4,
				aRaw = swappedSoa.aRaw9x3,
				hasHandL = swappedSoa.hasHandL,
				handPosL = swappedSoa.handPosL,
				hasHandR = swappedSoa.hasHandR,
				handPosR = swappedSoa.handPosR,
				yFloorM = swappedSoa.yFloorM,
			)
			if (expectedLabel == "L_TH<->R_TH") thighOnlyCands = candidates
			if (expectedLabel == "L_SH<->R_SH") shinOnlyCands = candidates
			assertTrue(
				candidates.any { it.roleA == minOf(ra, rb) && it.roleB == maxOf(ra, rb) && it.label == expectedLabel },
				"Expected $expectedLabel in checkAssignedSwapsFromSoa, got $candidates",
			)

			// Also test via solveFromCapture(..., assignedRoles = swappedRoles)
			val blind = toBlindCapture(clean9T, Topology.T9, seed = 555L + ra * 17L + rb, useHands = true)
			val wrongAssigned = blind.trueRoles.copyOf()
			val idxA = wrongAssigned.indexOfFirst { it == ra }
			val idxB = wrongAssigned.indexOfFirst { it == rb }
			wrongAssigned[idxA] = rb
			wrongAssigned[idxB] = ra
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
				assignedRoles = wrongAssigned,
			)
			assertTrue(
				res.swapCandidates.any { it.label == expectedLabel },
				"Expected $expectedLabel from solveFromCapture(assignedRoles), got ${res.swapCandidates}",
			)
		}

		// Also verify 9T_nohands L_UA<->R_UA swap via shoulder turning lock alone
		val swappedArmNoHands = swapSoaRoles(clean9T, IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA)
		val armNoHandsCands = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
			n = swappedArmNoHands.n,
			tSec = swappedArmNoHands.tSec,
			ph = swappedArmNoHands.ph,
			hmdRot = swappedArmNoHands.hmdRot,
			connMask = swappedArmNoHands.connMask,
			freshMask = swappedArmNoHands.freshMask,
			qRaw = swappedArmNoHands.qRaw9x4,
			aRaw = swappedArmNoHands.aRaw9x3,
		)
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
		val capClean = buildSynthCapture(seed = 505L, durS = 50.0, fsHz = 160.0, turning = true, includeHands = true)
		val monitor = LiveSwapMonitor()
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		val lh3 = FloatArray(3)
		val rh3 = FloatArray(3)

		// 1. Stationary pre-check: zero-motion frames must not reach minMotionFrames
		for (s in 0 until 450) {
			System.arraycopy(capClean.qRaw9x4, 0, qr36, 0, 36)
			ar27.fill(0f)
			monitor.ingestSample(
				tSec = s * 0.025,
				phX = capClean.ph[0],
				phY = capClean.ph[1],
				phZ = capClean.ph[2],
				qhX = capClean.hmdRot[0],
				qhY = capClean.hmdRot[1],
				qhZ = capClean.hmdRot[2],
				qhW = capClean.hmdRot[3],
				connMask = 0x1FF,
				freshMask = 0x1FF,
				qRaw36 = qr36,
				aRaw27 = ar27,
			)
		}
		assertEquals(450, monitor.sampleCount)
		assertTrue(monitor.motionSampleCount < 50, "Stationary samples should yield minimal motion frames, got ${monitor.motionSampleCount}")
		assertNull(monitor.evaluateIfDue(nowS = 12.0))
		monitor.reset()
		assertEquals(0, monitor.sampleCount)

		// 2. Zero per-tick allocation verification + clean 50s ring wrap-around (exceeding CAP=1800)
		val threadBean = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		var cleanTriggerCount = 0
		// JIT warmup before allocation check (exercise full CAP=1800 ring wrap-around)
		for (iterWarm in 0 until 2) {
			for (i in 0 until capClean.n) {
				System.arraycopy(capClean.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(capClean.aRaw9x3, i * 27, ar27, 0, 27)
				monitor.ingestSample(
					tSec = capClean.tSec[i],
					phX = capClean.ph[i * 3 + 0],
					phY = capClean.ph[i * 3 + 1],
					phZ = capClean.ph[i * 3 + 2],
					qhX = capClean.hmdRot[i * 4 + 0],
					qhY = capClean.hmdRot[i * 4 + 1],
					qhZ = capClean.hmdRot[i * 4 + 2],
					qhW = capClean.hmdRot[i * 4 + 3],
					connMask = capClean.connMask[i],
					freshMask = capClean.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					hasHandL = capClean.hasHandL[i],
					lhX = capClean.handPosL[i * 3 + 0],
					lhY = capClean.handPosL[i * 3 + 1],
					lhZ = capClean.handPosL[i * 3 + 2],
					hasHandR = capClean.hasHandR[i],
					rhX = capClean.handPosR[i * 3 + 0],
					rhY = capClean.handPosR[i * 3 + 1],
					rhZ = capClean.handPosR[i * 3 + 2],
				)
			}
			monitor.reset()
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
			monitor.ingestSample(
				tSec = capClean.tSec[i],
				phX = capClean.ph[i * 3 + 0],
				phY = capClean.ph[i * 3 + 1],
				phZ = capClean.ph[i * 3 + 2],
				qhX = capClean.hmdRot[i * 4 + 0],
				qhY = capClean.hmdRot[i * 4 + 1],
				qhZ = capClean.hmdRot[i * 4 + 2],
				qhW = capClean.hmdRot[i * 4 + 3],
				connMask = capClean.connMask[i],
				freshMask = capClean.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				hasHandL = capClean.hasHandL[i],
				lhX = capClean.handPosL[i * 3 + 0],
				lhY = capClean.handPosL[i * 3 + 1],
				lhZ = capClean.handPosL[i * 3 + 2],
				hasHandR = capClean.hasHandR[i],
				rhX = capClean.handPosR[i * 3 + 0],
				rhY = capClean.handPosR[i * 3 + 1],
				rhZ = capClean.handPosR[i * 3 + 2],
			)
		}
		val allocAfter = if (allocBefore >= 0L) threadBean!!.getThreadAllocatedBytes(tid) else -1L
		if (allocBefore >= 0L) {
			val allocDelta = allocAfter - allocBefore
			assertEquals(0L, allocDelta, "LiveSwapMonitor.ingestSample must allocate 0 bytes across ${capClean.n} ticks, allocated $allocDelta B")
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
			val swCap = swapSoaRoles(capClean, ra, rb)
			var detected: dev.slimevr.tracking.processor.ik.SwapAlert? = null
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				lh3[0] = swCap.handPosL[i * 3 + 0]
				lh3[1] = swCap.handPosL[i * 3 + 1]
				lh3[2] = swCap.handPosL[i * 3 + 2]
				rh3[0] = swCap.handPosR[i * 3 + 0]
				rh3[1] = swCap.handPosR[i * 3 + 1]
				rh3[2] = swCap.handPosR[i * 3 + 2]
				monitor.ingestSample(
					tSec = swCap.tSec[i],
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					qhX = swCap.hmdRot[i * 4 + 0],
					qhY = swCap.hmdRot[i * 4 + 1],
					qhZ = swCap.hmdRot[i * 4 + 2],
					qhW = swCap.hmdRot[i * 4 + 3],
					connMask = swCap.connMask[i],
					freshMask = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					hasHandL = swCap.hasHandL[i],
					lhX = lh3[0],
					lhY = lh3[1],
					lhZ = lh3[2],
					hasHandR = swCap.hasHandR[i],
					rhX = rh3[0],
					rhY = rh3[1],
					rhZ = rh3[2],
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
			allowReset = false,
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
			val cap = buildSynthCapture(seed = 606L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = false)
			val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
			val monitor = LiveSwapMonitor()
			val t0Ns = 1_000_000_000L

			var alert: dev.slimevr.tracking.processor.ik.SwapAlert? = null
			for (i in 0 until swCap.n) {
				tHead.position = Vector3(swCap.ph[i * 3 + 0], swCap.ph[i * 3 + 1], swCap.ph[i * 3 + 2])
				tHead.setRotation(Quaternion(swCap.hmdRot[i * 4 + 3], swCap.hmdRot[i * 4 + 0], swCap.hmdRot[i * 4 + 1], swCap.hmdRot[i * 4 + 2]))
				for (k in 0 until 9) {
					val qo = i * 36 + k * 4
					val ao = i * 27 + k * 3
					tImus[k].setRotation(Quaternion(swCap.qRaw9x4[qo + 3], swCap.qRaw9x4[qo + 0], swCap.qRaw9x4[qo + 1], swCap.qRaw9x4[qo + 2]))
					tImus[k].setAcceleration(Vector3(swCap.aRaw9x3[ao + 0], swCap.aRaw9x3[ao + 1], swCap.aRaw9x3[ao + 2]))
				}
				val nowNs = t0Ns + (swCap.tSec[i] * 1e9).toLong()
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
		)
		assertTrue(res.ok)
		assertTrue(res.lrConfident, "Real 074153 snrLr=${res.snrLr}")
		assertTrue(res.predictedRoles.contentEquals(blind.trueRoles), "Real 074153 blind ID mismatch!")

		val cleanSwaps = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
			n = cap.n,
			tSec = cap.tSec,
			ph = cap.ph,
			hmdRot = cap.hmdRot,
			connMask = cap.connMask,
			freshMask = cap.freshMask,
			qRaw = cap.qRaw9x4,
			aRaw = cap.aRaw9x3,
			hasHandL = cap.hasHandL,
			handPosL = cap.handPosL,
			hasHandR = cap.hasHandR,
			handPosR = cap.handPosR,
		)
		assertTrue(cleanSwaps.isEmpty(), "Clean real 074153 produced false swap: $cleanSwaps")

		// Verify LiveSwapMonitor on real 074153: zero false alarms when clean, detects swaps when injected
		val realMon = LiveSwapMonitor()
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		for (i in 0 until cap.n) {
			System.arraycopy(cap.qRaw9x4, i * 36, qr36, 0, 36)
			System.arraycopy(cap.aRaw9x3, i * 27, ar27, 0, 27)
			realMon.ingestSample(
				tSec = cap.tSec[i],
				phX = cap.ph[i * 3 + 0],
				phY = cap.ph[i * 3 + 1],
				phZ = cap.ph[i * 3 + 2],
				qhX = cap.hmdRot[i * 4 + 0],
				qhY = cap.hmdRot[i * 4 + 1],
				qhZ = cap.hmdRot[i * 4 + 2],
				qhW = cap.hmdRot[i * 4 + 3],
				connMask = cap.connMask[i],
				freshMask = cap.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				hasHandL = cap.hasHandL[i],
				lhX = cap.handPosL[i * 3 + 0],
				lhY = cap.handPosL[i * 3 + 1],
				lhZ = cap.handPosL[i * 3 + 2],
				hasHandR = cap.hasHandR[i],
				rhX = cap.handPosR[i * 3 + 0],
				rhY = cap.handPosR[i * 3 + 1],
				rhZ = cap.handPosR[i * 3 + 2],
			)
			assertNull(realMon.evaluateIfDue(cap.tSec[i]), "Real clean 074153 triggered false LiveSwapMonitor alert at t=${cap.tSec[i]}")
		}
		for ((ra, rb, label) in listOf(
			Triple(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH, "L_TH<->R_TH"),
			Triple(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST, "HIP<->CHEST"),
		)) {
			val swReal = swapSoaRoles(cap, ra, rb)
			val swCands = BlindTrackerAutoId.checkAssignedSwapsFromSoa(
				n = swReal.n,
				tSec = swReal.tSec,
				ph = swReal.ph,
				hmdRot = swReal.hmdRot,
				connMask = swReal.connMask,
				freshMask = swReal.freshMask,
				qRaw = swReal.qRaw9x4,
				aRaw = swReal.aRaw9x3,
				hasHandL = swReal.hasHandL,
				handPosL = swReal.handPosL,
				hasHandR = swReal.hasHandR,
				handPosR = swReal.handPosR,
			)
			assertTrue(swCands.any { it.label == label }, "Real 074153 swapped $label missed: $swCands")
		}
	}

	@Test
	fun testConcurrentLiveSwapMonitorNonBlockingIngestAndEpochDiscard() {
		val cap = buildSynthCapture(seed = 808L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = true)
		val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)
		val monitor = LiveSwapMonitor()
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		for (i in 0 until swCap.n) {
			System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
			System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
			monitor.ingestSample(
				tSec = swCap.tSec[i],
				phX = swCap.ph[i * 3 + 0],
				phY = swCap.ph[i * 3 + 1],
				phZ = swCap.ph[i * 3 + 2],
				qhX = swCap.hmdRot[i * 4 + 0],
				qhY = swCap.hmdRot[i * 4 + 1],
				qhZ = swCap.hmdRot[i * 4 + 2],
				qhW = swCap.hmdRot[i * 4 + 3],
				connMask = swCap.connMask[i],
				freshMask = swCap.freshMask[i],
				qRaw36 = qr36,
				aRaw27 = ar27,
				hasHandL = swCap.hasHandL[i],
				lhX = swCap.handPosL[i * 3 + 0],
				lhY = swCap.handPosL[i * 3 + 1],
				lhZ = swCap.handPosL[i * 3 + 2],
				hasHandR = swCap.hasHandR[i],
				rhX = swCap.handPosR[i * 3 + 0],
				rhY = swCap.handPosR[i * 3 + 1],
				rhZ = swCap.handPosR[i * 3 + 2],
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
			monitor.ingestSample(
				tSec = 30.0 + idx * 0.005,
				phX = swCap.ph[s * 3 + 0],
				phY = swCap.ph[s * 3 + 1],
				phZ = swCap.ph[s * 3 + 2],
				qhX = swCap.hmdRot[s * 4 + 0],
				qhY = swCap.hmdRot[s * 4 + 1],
				qhZ = swCap.hmdRot[s * 4 + 2],
				qhW = swCap.hmdRot[s * 4 + 3],
				connMask = swCap.connMask[s],
				freshMask = swCap.freshMask[s],
				qRaw36 = qr36,
				aRaw27 = ar27,
				hasHandL = swCap.hasHandL[s],
				lhX = swCap.handPosL[s * 3 + 0],
				lhY = swCap.handPosL[s * 3 + 1],
				lhZ = swCap.handPosL[s * 3 + 2],
				hasHandR = swCap.hasHandR[s],
				rhX = swCap.handPosR[s * 3 + 0],
				rhY = swCap.handPosR[s * 3 + 1],
				rhZ = swCap.handPosR[s * 3 + 2],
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

		fun feedAll(mon: LiveSwapMonitor, extraTicks: Int = 0) {
			val qr36 = FloatArray(36)
			val ar27 = FloatArray(27)
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				mon.ingestSample(
					tSec = swCap.tSec[i],
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					qhX = swCap.hmdRot[i * 4 + 0],
					qhY = swCap.hmdRot[i * 4 + 1],
					qhZ = swCap.hmdRot[i * 4 + 2],
					qhW = swCap.hmdRot[i * 4 + 3],
					connMask = swCap.connMask[i],
					freshMask = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					hasHandL = swCap.hasHandL[i],
					lhX = swCap.handPosL[i * 3 + 0],
					lhY = swCap.handPosL[i * 3 + 1],
					lhZ = swCap.handPosL[i * 3 + 2],
					hasHandR = swCap.hasHandR[i],
					rhX = swCap.handPosR[i * 3 + 0],
					rhY = swCap.handPosR[i * 3 + 1],
					rhZ = swCap.handPosR[i * 3 + 2],
				)
			}
			for (e in 0 until extraTicks) {
				val s = swCap.n - 1
				System.arraycopy(swCap.qRaw9x4, s * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, s * 27, ar27, 0, 27)
				mon.ingestSample(
					tSec = swCap.tSec[s] + (e + 1) * 0.03,
					phX = swCap.ph[s * 3 + 0],
					phY = swCap.ph[s * 3 + 1],
					phZ = swCap.ph[s * 3 + 2],
					qhX = swCap.hmdRot[s * 4 + 0],
					qhY = swCap.hmdRot[s * 4 + 1],
					qhZ = swCap.hmdRot[s * 4 + 2],
					qhW = swCap.hmdRot[s * 4 + 3],
					connMask = swCap.connMask[s],
					freshMask = swCap.freshMask[s],
					qRaw36 = qr36,
					aRaw27 = ar27,
					hasHandL = swCap.hasHandL[s],
					lhX = swCap.handPosL[s * 3 + 0],
					lhY = swCap.handPosL[s * 3 + 1],
					lhZ = swCap.handPosL[s * 3 + 2],
					hasHandR = swCap.hasHandR[s],
					rhX = swCap.handPosR[s * 3 + 0],
					rhY = swCap.handPosR[s * 3 + 1],
					rhZ = swCap.handPosR[s * 3 + 2],
				)
			}
		}

		// 1. Paced vs unpaced exact behavioral parity + sub-ms CooperativePacer slicing
		val monUnpaced = LiveSwapMonitor()
		val monPaced = LiveSwapMonitor()
		assertFalse(monUnpaced.hasAllocatedWorkspace())
		assertFalse(monPaced.hasAllocatedWorkspace())
		feedAll(monUnpaced)
		feedAll(monPaced)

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
		monUnpaced.ingestSample(
			tSec = swCap.tSec[sLast] + 0.05,
			phX = swCap.ph[sLast * 3 + 0],
			phY = swCap.ph[sLast * 3 + 1],
			phZ = swCap.ph[sLast * 3 + 2],
			qhX = swCap.hmdRot[sLast * 4 + 0],
			qhY = swCap.hmdRot[sLast * 4 + 1],
			qhZ = swCap.hmdRot[sLast * 4 + 2],
			qhW = swCap.hmdRot[sLast * 4 + 3],
			connMask = swCap.connMask[sLast],
			freshMask = swCap.freshMask[sLast],
			qRaw36 = qr36,
			aRaw27 = ar27,
			hasHandL = swCap.hasHandL[sLast],
			lhX = swCap.handPosL[sLast * 3 + 0],
			lhY = swCap.handPosL[sLast * 3 + 1],
			lhZ = swCap.handPosL[sLast * 3 + 2],
			hasHandR = swCap.hasHandR[sLast],
			rhX = swCap.handPosR[sLast * 3 + 0],
			rhY = swCap.handPosR[sLast * 3 + 1],
			rhZ = swCap.handPosR[sLast * 3 + 2],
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

		val monReset = LiveSwapMonitor()
		feedAll(monReset)
		assertNotNull(monReset.evaluateIfDue(nowS = 100.0, minEvalIntervalS = 0.0, paceEnabled = false))
		assertTrue(monReset.hasAllocatedWorkspace())
		monReset.reset()
		assertFalse(monReset.hasAllocatedWorkspace(), "reset() must release EvalWorkspace")
	}

	@Test
	fun testTrackA_LiveSwapMonitorConcurrentWorkspaceReleaseAndVisibility() {
		// 1. Verify @Volatile visibility on evalWorkspace and workspaceReleaseRequested for lock-free cross-thread reads.
		val evalWsFld = LiveSwapMonitor::class.java.getDeclaredField("evalWorkspace").apply { isAccessible = true }
		val relReqFld = LiveSwapMonitor::class.java.getDeclaredField("workspaceReleaseRequested").apply { isAccessible = true }
		assertTrue(
			Modifier.isVolatile(evalWsFld.modifiers),
			"LiveSwapMonitor.evalWorkspace must be @Volatile so hasAllocatedWorkspace() sees cross-thread updates",
		)
		assertTrue(
			Modifier.isVolatile(relReqFld.modifiers),
			"LiveSwapMonitor.workspaceReleaseRequested must be @Volatile",
		)

		val cap = buildSynthCapture(seed = 911L, durS = 26.0, fsHz = 160.0, turning = true, includeHands = true)
		val swCap = swapSoaRoles(cap, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH)

		fun feedAll(mon: LiveSwapMonitor) {
			val qr36 = FloatArray(36)
			val ar27 = FloatArray(27)
			for (i in 0 until swCap.n) {
				System.arraycopy(swCap.qRaw9x4, i * 36, qr36, 0, 36)
				System.arraycopy(swCap.aRaw9x3, i * 27, ar27, 0, 27)
				mon.ingestSample(
					tSec = swCap.tSec[i],
					phX = swCap.ph[i * 3 + 0],
					phY = swCap.ph[i * 3 + 1],
					phZ = swCap.ph[i * 3 + 2],
					qhX = swCap.hmdRot[i * 4 + 0],
					qhY = swCap.hmdRot[i * 4 + 1],
					qhZ = swCap.hmdRot[i * 4 + 2],
					qhW = swCap.hmdRot[i * 4 + 3],
					connMask = swCap.connMask[i],
					freshMask = swCap.freshMask[i],
					qRaw36 = qr36,
					aRaw27 = ar27,
					hasHandL = swCap.hasHandL[i],
					lhX = swCap.handPosL[i * 3 + 0],
					lhY = swCap.handPosL[i * 3 + 1],
					lhZ = swCap.handPosL[i * 3 + 2],
					hasHandR = swCap.hasHandR[i],
					rhX = swCap.handPosR[i * 3 + 0],
					rhY = swCap.handPosR[i * 3 + 1],
					rhZ = swCap.handPosR[i * 3 + 2],
				)
			}
		}

		// 2. Deterministic regression for the pre-eval release-flag clobber race:
		//    If workspaceReleaseRequested is already true before eval starts (as when a concurrent reset/release
		//    arrives between ringLock exit and evalWorkspace creation), finally MUST still free evalWorkspace.
		val monPreFlag = LiveSwapMonitor()
		feedAll(monPreFlag)
		relReqFld.setBoolean(monPreFlag, true)
		monPreFlag.evaluateIfDue(nowS = 100.0, minEvalIntervalS = 0.0, paceEnabled = false)
		assertFalse(
			monPreFlag.hasAllocatedWorkspace(),
			"Pending workspaceReleaseRequested before eval start must not be clobbered; finally must free evalWorkspace",
		)
		assertFalse(
			relReqFld.getBoolean(monPreFlag),
			"workspaceReleaseRequested must be cleared after evalWorkspace = null in finally",
		)

		// Subsequent normal evaluation (with flag now false) must allocate and retain workspace cleanly.
		val sLast = swCap.n - 1
		val qr36 = FloatArray(36)
		val ar27 = FloatArray(27)
		System.arraycopy(swCap.qRaw9x4, sLast * 36, qr36, 0, 36)
		System.arraycopy(swCap.aRaw9x3, sLast * 27, ar27, 0, 27)
		monPreFlag.ingestSample(
			tSec = swCap.tSec[sLast] + 0.05,
			phX = swCap.ph[sLast * 3 + 0],
			phY = swCap.ph[sLast * 3 + 1],
			phZ = swCap.ph[sLast * 3 + 2],
			qhX = swCap.hmdRot[sLast * 4 + 0],
			qhY = swCap.hmdRot[sLast * 4 + 1],
			qhZ = swCap.hmdRot[sLast * 4 + 2],
			qhW = swCap.hmdRot[sLast * 4 + 3],
			connMask = swCap.connMask[sLast],
			freshMask = swCap.freshMask[sLast],
			qRaw36 = qr36,
			aRaw27 = ar27,
		)
		assertNotNull(monPreFlag.evaluateIfDue(nowS = 110.0, minEvalIntervalS = 0.0, paceEnabled = false))
		assertTrue(monPreFlag.hasAllocatedWorkspace(), "Normal eval after release must cache EvalWorkspace again")
		monPreFlag.releaseWorkspace()
		assertFalse(monPreFlag.hasAllocatedWorkspace())

		// 3. Real concurrent multi-threaded stress: request reset() / releaseWorkspace() while paced evaluateIfDue holds evalLock.
		val monConc = LiveSwapMonitor()
		for (iter in 0 until 4) {
			feedAll(monConc)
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
			assertFalse(
				relReqFld.getBoolean(monConc),
				"workspaceReleaseRequested must be false once workspace is freed (iter=$iter)",
			)
		}
	}
}

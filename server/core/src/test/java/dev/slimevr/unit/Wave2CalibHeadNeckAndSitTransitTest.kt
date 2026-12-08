package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

/**
 * Wave 2 regression suite (Pillar 7):
 *  7. Drop-In #5 calibration cliff cleanups (cervical head/neck speed gate and squat-to-sit corridor).
 */
class Wave2CalibHeadNeckAndSitTransitTest : Wave2ProtocolTestBase() {

	// =========================================================================
	// Pillar 7: Drop-In #5 Calibration Cliff Cleanups
	// =========================================================================

	@Test
	fun pillar7_physicsProportionsSolveHeadNeckClean_retainsCalmHeadTurnRejectsWalking() {
		val n = 250 // 5.0 s @ 50 Hz (1.0 s upright stand + 4.0 s head turns)
		val dt = 0.02
		val trueNeck = 0.095
		val trueHeadShift = 0.135
		val defaultNeck = STD_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val defaultHeadShift = STD_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val pNeckY = 1.55
		val hpm = HumanPoseManager(emptyList(), STD_OFFSETS)
		val rTmp = DoubleArray(9)

		fun runCase(walkVelX: Double, walkingTorsoMotion: Boolean): Pair<PhysicsProportionsCalibrator.CalibrationProposal, Double> {
			val cal = PhysicsProportionsCalibrator()
			cal.startCapture()
			val tSec = DoubleArray(n) { it * dt }
			val ph = DoubleArray(n * 3)
			val qRaw = FloatArray(9 * 4)
			val aRaw = FloatArray(9 * 3)
			for (i in 0 until n) {
				val t = tSec[i]
				val active = t >= 1.0
				val tAct = if (active) (t - 1.0) else 0.0
				// ~126 deg/s peak yaw turn (amp=42 deg at 0.48 Hz) + gentle pitch nod
				val yawDeg = if (active) 42.0 * sin(2.0 * PI * 0.48 * tAct) else 0.0
				val pitchDeg = if (active) 18.0 * sin(2.0 * PI * 0.35 * tAct + 0.5) else 0.0
				val qh = eulerYzxDeg(pitchDeg = pitchDeg, yawDeg = yawDeg, rollDeg = 0.0)
				IkMath.quatToMat3(qh, rTmp, 0)
				val pNeckX = if (active) walkVelX * tAct else 0.0
				val px = pNeckX + trueNeck * rTmp[1] - trueHeadShift * rTmp[2]
				val py = pNeckY + trueNeck * rTmp[4] - trueHeadShift * rTmp[5]
				val pz = trueNeck * rTmp[7] - trueHeadShift * rTmp[8]
				ph[i * 3 + 0] = px
				ph[i * 3 + 1] = py
				ph[i * 3 + 2] = pz

				val torsoYawDeg = if (active && walkingTorsoMotion) 7.0 * sin(2.0 * PI * 0.9 * tAct) else 0.0
				val torsoRollDeg = if (active && walkingTorsoMotion) 5.0 * cos(2.0 * PI * 0.9 * tAct) else 0.0
				val qTorso = eulerYzxDeg(pitchDeg = 0.0, yawDeg = torsoYawDeg, rollDeg = torsoRollDeg)
				val walkAccY = if (active && walkingTorsoMotion) (1.6 * sin(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				val walkAccX = if (active && walkingTorsoMotion) (0.9 * cos(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				for (k in 0 until 9) {
					val qk = if (k == 0 || k == 2) qTorso else Quaternion.IDENTITY
					qRaw[k * 4 + 0] = qk.x
					qRaw[k * 4 + 1] = qk.y
					qRaw[k * 4 + 2] = qk.z
					qRaw[k * 4 + 3] = qk.w
					if (k == 0 || k == 2) {
						aRaw[k * 3 + 0] = walkAccX
						aRaw[k * 3 + 1] = walkAccY
						aRaw[k * 3 + 2] = 0f
					} else {
						aRaw[k * 3 + 0] = 0f
						aRaw[k * 3 + 1] = 0f
						aRaw[k * 3 + 2] = 0f
					}
				}
				cal.addDirectSampleV2(
					tS = t,
					connectedMask = CORE_6T_MASK,
					phX = px,
					phY = py,
					phZ = pz,
					qH = qh,
					qRaw9x4 = qRaw,
					aRaw9x3 = aRaw,
				)
			}
			var peakRawHmdSpeed = 0.0
			for (i in 4 until n - 4) {
				val dx = ph[(i + 4) * 3 + 0] - ph[(i - 4) * 3 + 0]
				val dz = ph[(i + 4) * 3 + 2] - ph[(i - 4) * 3 + 2]
				val spd = hypot(dx, dz) / (tSec[i + 4] - tSec[i - 4])
				if (spd > peakRawHmdSpeed) peakRawHmdSpeed = spd
			}
			val prop = cal.stopAndSolve(hpm, yFloorM = 0.0)
			return Pair(prop, peakRawHmdSpeed)
		}

		// Case 1: Calm head turn (p_neck stationary, raw HMD speed peaks > 0.20 m/s!)
		val (propCalm, peakRawHmdSpeed) = runCase(walkVelX = 0.0, walkingTorsoMotion = false)
		assertTrue(
			peakRawHmdSpeed > 0.20,
			"Synthetic calm head turn must exceed 0.20 m/s raw HMD speed (got $peakRawHmdSpeed m/s)",
		)
		assertTrue(propCalm.ok, "Calm head turn solve must succeed: ${propCalm.message}")
		assertTrue(propCalm.headTurnFrames >= 80, "Calm ~126 deg/s head turn must retain frames (nUsed=${propCalm.headTurnFrames})")
		val solvedNeck = propCalm.proposedMeters[SkeletonConfigOffsets.NECK]!!.toDouble()
		val solvedHeadShift = propCalm.proposedMeters[SkeletonConfigOffsets.HEAD]!!.toDouble()
		assertTrue(
			abs(solvedNeck - trueNeck) < 0.015,
			"Solved neck length ($solvedNeck m) must match truth ($trueNeck m) within 1.5 cm",
		)
		assertTrue(
			abs(solvedHeadShift - trueHeadShift) < 0.015,
			"Solved head shift ($solvedHeadShift m) must match truth ($trueHeadShift m) within 1.5 cm",
		)

		// Case 2: Walking translation (0.55 m/s + torso stride sway/bounce) -> body stillness gate rejects walking
		val (propWalk, _) = runCase(walkVelX = 0.55, walkingTorsoMotion = true)
		assertTrue(propWalk.ok, "Walking capture must still return valid Bayesian MAP proposal: ${propWalk.message}")
		assertTrue(
			propWalk.headTurnFrames <= 10,
			"Walking translation must be rejected by body-stillness R1 gate (got headTurnFrames=${propWalk.headTurnFrames})",
		)
		val walkNeck = propWalk.proposedMeters[SkeletonConfigOffsets.NECK]!!.toDouble()
		val walkHeadShift = propWalk.proposedMeters[SkeletonConfigOffsets.HEAD]!!.toDouble()
		assertTrue(
			abs(walkNeck - defaultNeck) < 0.015,
			"Walking capture must keep neck near prior ($defaultNeck m), got $walkNeck m",
		)
		assertTrue(
			abs(walkHeadShift - defaultHeadShift) < 0.015,
			"Walking capture must keep headShift near prior ($defaultHeadShift m), got $walkHeadShift m",
		)
	}

	@Test
	fun pillar7_continuousMountingSquatToSitTransitCorridorRecoversAndPureChairSitRejects() {
		// Known non-zero mounting phi angles on 6T slots (HIP, CHEST, L_THIGH, R_THIGH, L_SHIN, R_SHIN)
		// Convention from TrackerResetsHandler.applyContinuousMountingFromStand:
		//   qAdj(t) = Ry(hmdYawStand + phi) * qRaw(t) * qRawStand.inv() * Ry(-phi)
		// Therefore synthetic IMU raw quaternion is qRaw(t) = Ry(-phi) * qBone(t) * qPcbMount.
		val trueMountDeg = doubleArrayOf(
			35.0, // 0 HIP
			0.0, // 1 WAIST (absent in 6T)
			-30.0, // 2 CHEST
			85.0, // 3 L_THIGH
			-65.0, // 4 R_THIGH
			45.0, // 5 L_SHIN
			-80.0, // 6 R_SHIN
			0.0, // 7 L_UA
			0.0, // 8 R_UA
		)
		val qImuWorld = Array(9) { k -> yawQuatDeg(-trueMountDeg[k]) }
		val qPcbMount = Array(9) { k -> eulerYzxDeg(pitchDeg = 4.0, yawDeg = (k * 37.0) - 90.0, rollDeg = -3.0) }
		val connCopy = BooleanArray(9) { k -> (CORE_6T_MASK and (1 shl k)) != 0 }
		val armsCopy = Array(9) { ArmsResetModes.BACK }

		fun runBatch(
			n: Int,
			dt: Double,
			// (hmdPos3, pitchDeg9, thighSplayYawDeg, headYawDeg)
			poseAt: (t: Double) -> Pair<Pair<DoubleArray, DoubleArray>, Pair<Double, Double>>,
		): ContinuousMountingCalibrator.SolveOutcome {
			val tSec = DoubleArray(n) { it * dt }
			val connMask = IntArray(n) { CORE_6T_MASK }
			val qRaw = FloatArray(n * 36)
			val aRaw = FloatArray(n * 27)
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			for (i in 0 until n) {
				val (hp, yh) = poseAt(tSec[i])
				val (hmdP, pitch9) = hp
				val (thighSplayYaw, hYaw) = yh
				hmdPos[i * 3 + 0] = hmdP[0].toFloat()
				hmdPos[i * 3 + 1] = hmdP[1].toFloat()
				hmdPos[i * 3 + 2] = hmdP[2].toFloat()
				val qh = yawQuatDeg(hYaw)
				hmdRot[i * 4 + 0] = qh.x
				hmdRot[i * 4 + 1] = qh.y
				hmdRot[i * 4 + 2] = qh.z
				hmdRot[i * 4 + 3] = qh.w
				for (k in 0 until 9) {
					if (!connCopy[k]) continue
					// World bone pitches around +X; optional seated knee-splay yaw rotates thighs off-plane when > 85 deg
					val boneYaw = if (k == 3 || k == 4) hYaw + thighSplayYaw else hYaw
					val qBone = (yawQuatDeg(boneYaw) * eulerYzxDeg(pitchDeg = pitch9[k], yawDeg = 0.0, rollDeg = 0.0)).unit()
					val qr = (qImuWorld[k] * qBone * qPcbMount[k]).unit()
					val qo = (i * 9 + k) * 4
					qRaw[qo + 0] = qr.x
					qRaw[qo + 1] = qr.y
					qRaw[qo + 2] = qr.z
					qRaw[qo + 3] = qr.w
				}
			}
			return ContinuousMountingCalibrator.solveBatchWithSmartStand(
				nTotal = n,
				tSec = tSec,
				connMask = connMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connCopy = connCopy,
				armsCopy = armsCopy,
			)
		}

		// Case 1: Squat -> Sit bout (epPk = 105 deg > 92 deg) with lateral knee splay ONLY during the seated
		// hold (> 85 deg) so global Stage-1 planarity fails (< 3.0) and Drop-In #5's [12..70 deg] upright-shin
		// sagittal transit corridor must isolate the clean descent/ascent and recover phiRad accurately.
		val lHead = ContinuousMountingCalibrator.DEFAULT_HEAD_SHIFT_M
		val lNeck = ContinuousMountingCalibrator.DEFAULT_NECK_LENGTH_M
		val lSpine =
			ContinuousMountingCalibrator.DEFAULT_HIP_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_WAIST_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_CHEST_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_UPPER_CHEST_LEN_M
		val lTh = ContinuousMountingCalibrator.DEFAULT_UPPER_LEG_LEN_M
		val lLleg = ContinuousMountingCalibrator.DEFAULT_LOWER_LEG_LEN_M
		val hAnk = 0.125 * lLleg
		val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
		val yFloor = 1.65 - (hAnk + lTi + lTh + lSpine + lNeck)

		val dt = 0.02
		val nSquatSit = 750 // 15.0 s @ 50 Hz
		val outcomeSquatSit = runBatch(nSquatSit, dt) { t ->
			// 0.0..3.0 s: upright stand (y = 1.65 m)
			// 3.0..5.5 s: smooth sagittal descent 0 -> 60 -> 105 deg (transit 12..70 deg clean & upright shins)
			// 5.5..9.5 s: seated hold at 105 deg with +/-65 deg lateral knee splay (breaks global planarity)
			// 9.5..12.0 s: stand back up 105 -> 60 -> 0 deg (clean sagittal transit)
			// 12.0..15.0 s: upright stand
			val thPitch: Double
			val shPitch: Double
			val torsoPitch: Double
			var splayYaw = 0.0
			when {
				t < 3.0 -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}

				t < 5.5 -> {
					val u = (t - 3.0) / 2.5
					thPitch = 105.0 * u
					shPitch = -28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -22.0 * sin(PI * min(1.0, u))
				}

				t < 9.5 -> {
					thPitch = 105.0
					shPitch = -5.0
					torsoPitch = -8.0
					splayYaw = 65.0 * sin(2.0 * PI * 0.75 * (t - 5.5))
				}

				t < 12.0 -> {
					val u = 1.0 - (t - 9.5) / 2.5
					thPitch = 105.0 * u
					shPitch = -28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -22.0 * sin(PI * min(1.0, u))
				}

				else -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}
			}
			val torRad = torsoPitch * DEG_TO_RAD
			val thRad = thPitch * DEG_TO_RAD
			val shRad = shPitch * DEG_TO_RAD
			val hmdY = yFloor + hAnk + lTi * cos(shRad) + lTh * cos(thRad) + lSpine * cos(torRad) + lNeck
			val hmdZ = lTi * sin(shRad) + lTh * sin(thRad) + lSpine * sin(torRad) - lHead
			val p9 = doubleArrayOf(torsoPitch, 0.0, torsoPitch, thPitch, thPitch, shPitch, shPitch, 0.0, 0.0)
			Pair(Pair(doubleArrayOf(0.0, hmdY, hmdZ), p9), Pair(splayYaw, 0.0))
		}

		assertTrue(outcomeSquatSit.valid, "Squat-to-sit bout with [12..70 deg] transit corridor must solve validly")
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_L_THIGH],
			"L_THIGH must recover via [12..70 deg] sagittal transit corridor when epPk = 105 deg > 92 deg",
		)
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_R_THIGH],
			"R_THIGH must recover via [12..70 deg] sagittal transit corridor when epPk = 105 deg > 92 deg",
		)
		val lThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_L_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_L_THIGH]))
		val rThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_R_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_R_THIGH]))
		assertTrue(lThErr < 8.0, "L_THIGH solved mounting error must be < 8 deg (got $lThErr deg)")
		assertTrue(rThErr < 8.0, "R_THIGH solved mounting error must be < 8 deg (got $rThErr deg)")

		// Case 2: Pure chair-sit bout (fast 0.20 s < 0.45 s reclined chair flop with shins kicked out at 78 deg > 65 deg
		// and seated lateral knee splay -> fails Stage-1 planarity and must be rejected by Stage-2 transit gate)
		val nChairSit = 500 // 10.0 s @ 50 Hz
		val outcomePureChair = runBatch(nChairSit, dt) { t ->
			val thPitch: Double
			val shPitch: Double
			val hmdDrop: Double
			var splayYaw = 0.0
			when {
				t < 2.5 -> {
					thPitch = 0.0
					shPitch = 0.0
					hmdDrop = 0.0
				}

				t < 2.7 -> {
					val u = (t - 2.5) / 0.20
					thPitch = 104.0 * u
					shPitch = 78.0 * u
					hmdDrop = 0.40 * u
				}

				else -> {
					thPitch = 104.0 + 3.0 * sin(2.0 * PI * 0.3 * t)
					shPitch = 78.0
					hmdDrop = 0.40
					splayYaw = 65.0 * sin(2.0 * PI * 0.6 * (t - 2.7))
				}
			}
			val p9 = doubleArrayOf(0.0, 0.0, 0.0, thPitch, thPitch, shPitch, shPitch, 0.0, 0.0)
			Pair(Pair(doubleArrayOf(0.0, 1.65 - hmdDrop, 0.0), p9), Pair(splayYaw, 0.0))
		}
		assertFalse(
			outcomePureChair.confident[IkDefaults.IMU_L_THIGH],
			"Pure chair-sit bout without upright-shin squat transit must be rejected on L_THIGH (0 FA)",
		)
		assertFalse(
			outcomePureChair.confident[IkDefaults.IMU_R_THIGH],
			"Pure chair-sit bout without upright-shin squat transit must be rejected on R_THIGH (0 FA)",
		)
	}
}

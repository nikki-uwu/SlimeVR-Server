package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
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

	// L5.7 [B1]: Deterministic MEMS/optical micro-noise (~0.03 deg / ~0.15 mm / ~0.008 m/s^2, < 0.9 deg/s)
	// so synthetic static stands and calm head turns avoid v3.4 bit-identical freeze/ZOH deduplication.
	private fun microNoiseQuat(t: Double, seed: Int): Quaternion {
		val ph = seed.toDouble()
		return eulerYzxDeg(
			pitchDeg = 0.030 * sin(2.0 * PI * 1.7 * t + ph * 0.73),
			yawDeg = 0.035 * sin(2.0 * PI * 2.3 * t + ph * 1.17),
			rollDeg = 0.035 * cos(2.0 * PI * 2.9 * t + ph * 1.61),
		)
	}

	private fun microNoisePosX(t: Double, seed: Int): Double = 0.00015 * sin(2.0 * PI * 3.1 * t + seed * 0.53)

	private fun microNoisePosY(t: Double, seed: Int): Double = 0.00012 * cos(2.0 * PI * 2.7 * t + seed * 0.97)

	private fun microNoisePosZ(t: Double, seed: Int): Double = 0.00015 * cos(2.0 * PI * 3.7 * t + seed * 1.41)

	private fun microNoiseAccX(t: Double, seed: Int): Float = (0.008 * sin(2.0 * PI * 4.1 * t + seed * 0.67)).toFloat()

	private fun microNoiseAccY(t: Double, seed: Int): Float = (0.008 * cos(2.0 * PI * 3.7 * t + seed * 1.13)).toFloat()

	private fun microNoiseAccZ(t: Double, seed: Int): Float = (0.008 * sin(2.0 * PI * 4.7 * t + seed * 1.79)).toFloat()

	private fun smoothCosRamp(tl: Double, rampS: Double = 0.25): Double {
		val u = (tl / rampS).coerceIn(0.0, 1.0)
		return 0.5 * (1.0 - cos(PI * u))
	}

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
				val ramp = if (active) smoothCosRamp(tAct, 0.15) else 0.0
				// ~126 deg/s peak yaw turn (amp=42 deg at 0.48 Hz) + gentle pitch nod
				val yawDeg = if (active) 42.0 * sin(2.0 * PI * 0.48 * tAct) else 0.0
				val pitchDeg = if (active) ramp * 18.0 * sin(2.0 * PI * 0.35 * tAct + 0.5) else 0.0
				val qh = eulerYzxDeg(pitchDeg = pitchDeg, yawDeg = yawDeg, rollDeg = 0.0)
				IkMath.quatToMat3(qh, rTmp, 0)
				val pNeckX = if (active) walkVelX * tAct else 0.0
				val px = pNeckX + trueNeck * rTmp[1] - trueHeadShift * rTmp[2] + microNoisePosX(t, 11)
				val py = pNeckY + trueNeck * rTmp[4] - trueHeadShift * rTmp[5] + microNoisePosY(t, 11)
				val pz = trueNeck * rTmp[7] - trueHeadShift * rTmp[8] + microNoisePosZ(t, 11)
				ph[i * 3 + 0] = px
				ph[i * 3 + 1] = py
				ph[i * 3 + 2] = pz
				val qhMeas = (qh * microNoiseQuat(t, 11)).unit()

				val torsoYawDeg = if (active && walkingTorsoMotion) 7.0 * sin(2.0 * PI * 0.9 * tAct) else 0.0
				val torsoRollDeg = if (active && walkingTorsoMotion) 5.0 * cos(2.0 * PI * 0.9 * tAct) else 0.0
				val qTorso = eulerYzxDeg(pitchDeg = 0.0, yawDeg = torsoYawDeg, rollDeg = torsoRollDeg)
				val walkAccY = if (active && walkingTorsoMotion) (1.6 * sin(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				val walkAccX = if (active && walkingTorsoMotion) (0.9 * cos(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				// L5.7: Realistic walking leg swing (omega + pitch swing + stride accel) on L_TH/R_TH/L_SH/R_SH
				// so walking does not look like rigidly vertical planted feet (pl = 1.0) during R1_HEAD gating.
				val stridePhase = 2.0 * PI * 0.9 * tAct
				val qLTh = if (active && walkingTorsoMotion) {
					eulerYzxDeg(pitchDeg = 28.0 * ramp * sin(stridePhase), yawDeg = 0.0, rollDeg = 0.0)
				} else {
					Quaternion.IDENTITY
				}
				val qRTh = if (active && walkingTorsoMotion) {
					eulerYzxDeg(pitchDeg = -28.0 * ramp * sin(stridePhase), yawDeg = 0.0, rollDeg = 0.0)
				} else {
					Quaternion.IDENTITY
				}
				val qLSh = if (active && walkingTorsoMotion) {
					eulerYzxDeg(pitchDeg = -35.0 * ramp * sin(stridePhase - 0.6), yawDeg = 0.0, rollDeg = 0.0)
				} else {
					Quaternion.IDENTITY
				}
				val qRSh = if (active && walkingTorsoMotion) {
					eulerYzxDeg(pitchDeg = 35.0 * ramp * sin(stridePhase - 0.6), yawDeg = 0.0, rollDeg = 0.0)
				} else {
					Quaternion.IDENTITY
				}
				val legAccThZ = if (active && walkingTorsoMotion) (1.8 * ramp * sin(stridePhase)).toFloat() else 0f
				val legAccShZ = if (active && walkingTorsoMotion) (2.8 * ramp * sin(stridePhase - 0.6)).toFloat() else 0f
				val legAccY = if (active && walkingTorsoMotion) (1.6 * ramp * cos(2.0 * stridePhase)).toFloat() else 0f
				for (k in 0 until 9) {
					val baseQ = when (k) {
						0, 2 -> qTorso
						3 -> qLTh
						4 -> qRTh
						5 -> qLSh
						6 -> qRSh
						else -> Quaternion.IDENTITY
					}
					val qk = if ((CORE_6T_MASK and (1 shl k)) != 0) (baseQ * microNoiseQuat(t, k)).unit() else baseQ
					qRaw[k * 4 + 0] = qk.x
					qRaw[k * 4 + 1] = qk.y
					qRaw[k * 4 + 2] = qk.z
					qRaw[k * 4 + 3] = qk.w
					if ((CORE_6T_MASK and (1 shl k)) != 0) {
						val axExtra = if (k == 0 || k == 2) walkAccX else 0f
						val ayExtra = when (k) {
							0, 2 -> walkAccY
							3, 4, 5, 6 -> legAccY
							else -> 0f
						}
						val azExtra = when (k) {
							3 -> legAccThZ
							4 -> -legAccThZ
							5 -> legAccShZ
							6 -> -legAccShZ
							else -> 0f
						}
						aRaw[k * 3 + 0] = axExtra + microNoiseAccX(t, k)
						aRaw[k * 3 + 1] = ayExtra + microNoiseAccY(t, k)
						aRaw[k * 3 + 2] = azExtra + microNoiseAccZ(t, k)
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
					qH = qhMeas,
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

		// Case 2: Walking translation (0.75 m/s so v_hmd_xz > 0.35 m/s even against +-0.30 m/s head turn +
		// realistic torso/leg stride) -> body stillness & planted-foot R1 gates reject walking cleanly.
		val (propWalk, _) = runCase(walkVelX = 0.75, walkingTorsoMotion = true)
		assertTrue(propWalk.ok, "Walking capture must still return valid Bayesian MAP proposal: ${propWalk.message}")
		assertTrue(
			propWalk.headTurnFrames <= 10,
			"Walking translation must be rejected by body-stillness R1 gate (got headTurnFrames=${propWalk.headTurnFrames})",
		)
		val walkNeck = propWalk.proposedMeters[SkeletonConfigOffsets.NECK]!!.toDouble()
		val walkHeadShift = propWalk.proposedMeters[SkeletonConfigOffsets.HEAD]!!.toDouble()
		// v4.1 oracle: FTS intentionally removed forced PRIOR_BONES (CalibV34BodySolver.kt:6673, neck bounds
		// [0.03, 0.16] m), so with walking frames rejected by R1 (headTurnFrames <= 10) neck drifts mildly
		// to ~0.119 m vs 0.090 m x0 instead of being pinned; keep it bounded and un-railed.
		assertTrue(
			abs(walkNeck - defaultNeck) < 0.035 && walkNeck in 0.04..0.15,
			"Walking capture must keep neck bounded and un-railed near prior ($defaultNeck m), got $walkNeck m",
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

		val lHead = 0.10
		val lNeck = 0.10
		val lHip = 0.04
		val lWa = 0.20
		val lChTot = 0.32
		val lSpine = lHip + lWa + lChTot
		val wHip = 0.26
		val lTh = 0.42
		val lLleg = 0.50
		val hAnk = 0.125 * lLleg
		val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
		val yFloor = 1.65 - (hAnk + lTi + lTh + lSpine + lNeck)
		val yStandHip = yFloor + hAnk + lTi + lTh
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

		// Physically consistent rigid-body 6T batch synthesizer (L5.7 [B1]/[B2]):
		// computes bottom-up FK tracker positions, central 2nd-difference IMU world accelerations
		// mapped via qImuWorld[k], and realistic MEMS/optical micro-noise on all connected slots.
		fun runBatch(
			n: Int,
			dt: Double,
			reclinedChairHipDrop: Boolean,
			// [torsoPitchDeg, thPitchDeg, shPitchDeg, thighSplayYawDeg, hYawDeg, chairHipDropM]
			poseAt: (t: Double) -> DoubleArray,
		): ContinuousMountingCalibrator.SolveOutcome {
			val tSec = DoubleArray(n) { it * dt }
			val connMask = IntArray(n) { CORE_6T_MASK }
			val qRaw = FloatArray(n * 36)
			val aRaw = FloatArray(n * 27)
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val pTrk = Array(9) { DoubleArray(n * 3) }
			val rTor = DoubleArray(9)
			val rThSag = DoubleArray(9)
			val rTh = DoubleArray(9)
			val rSh = DoubleArray(9)
			val rH = DoubleArray(9)

			for (i in 0 until n) {
				val t = tSec[i]
				val p = poseAt(t)
				val torsoPitch = p[0]
				val thPitch = p[1]
				val shPitch = p[2]
				val thighSplayYaw = p[3]
				val hYaw = p[4]
				val chairHipDrop = p[5]

				val qh = yawQuatDeg(hYaw)
				val qhMeas = (qh * microNoiseQuat(t, 11)).unit()
				IkMath.quatToMat3(qh, rH, 0)
				val qTor = (yawQuatDeg(hYaw) * eulerYzxDeg(pitchDeg = torsoPitch, yawDeg = 0.0, rollDeg = 0.0)).unit()
				val qThSag = (yawQuatDeg(hYaw) * eulerYzxDeg(pitchDeg = thPitch, yawDeg = 0.0, rollDeg = 0.0)).unit()
				val qTh = (yawQuatDeg(hYaw + thighSplayYaw) * eulerYzxDeg(pitchDeg = thPitch, yawDeg = 0.0, rollDeg = 0.0)).unit()
				val qSh = (yawQuatDeg(hYaw) * eulerYzxDeg(pitchDeg = shPitch, yawDeg = 0.0, rollDeg = 0.0)).unit()
				IkMath.quatToMat3(qTor, rTor, 0)
				IkMath.quatToMat3(qThSag, rThSag, 0)
				IkMath.quatToMat3(qTh, rTh, 0)
				IkMath.quatToMat3(qSh, rSh, 0)

				val pHipX: Double
				val pHipY: Double
				val pHipZ: Double
				if (reclinedChairHipDrop) {
					pHipX = 0.0
					pHipY = yStandHip - chairHipDrop
					pHipZ = 0.0
				} else {
					pHipX = lTi * rSh[1] + lTh * rThSag[1]
					pHipY = yFloor + hAnk + lTi * rSh[4] + lTh * rThSag[4]
					pHipZ = lTi * rSh[7] + lTh * rThSag[7]
				}
				val pHsLx = pHipX - 0.5 * wHip * rTor[0]
				val pHsLy = pHipY - 0.5 * wHip * rTor[3]
				val pHsLz = pHipZ - 0.5 * wHip * rTor[6]
				val pHsRx = pHipX + 0.5 * wHip * rTor[0]
				val pHsRy = pHipY + 0.5 * wHip * rTor[3]
				val pHsRz = pHipZ + 0.5 * wHip * rTor[6]
				val pKnLx = pHsLx - lTh * rTh[1]
				val pKnLy = pHsLy - lTh * rTh[4]
				val pKnLz = pHsLz - lTh * rTh[7]
				val pKnRx = pHsRx - lTh * rTh[1]
				val pKnRy = pHsRy - lTh * rTh[4]
				val pKnRz = pHsRz - lTh * rTh[7]
				val pWaX = pHipX + lHip * rTor[1]
				val pWaY = pHipY + lHip * rTor[4]
				val pWaZ = pHipZ + lHip * rTor[7]
				val pChX = pWaX + lWa * rTor[1]
				val pChY = pWaY + lWa * rTor[4]
				val pChZ = pWaZ + lWa * rTor[7]
				val pNkX = pChX + lChTot * rTor[1]
				val pNkY = pChY + lChTot * rTor[4]
				val pNkZ = pChZ + lChTot * rTor[7]
				val pHmdX = pNkX + lNeck * rH[1] - lHead * rH[2] + microNoisePosX(t, 11)
				val pHmdY = pNkY + lNeck * rH[4] - lHead * rH[5] + microNoisePosY(t, 11)
				val pHmdZ = pNkZ + lNeck * rH[7] - lHead * rH[8] + microNoisePosZ(t, 11)

				hmdPos[i * 3 + 0] = pHmdX.toFloat()
				hmdPos[i * 3 + 1] = pHmdY.toFloat()
				hmdPos[i * 3 + 2] = pHmdZ.toFloat()
				hmdRot[i * 4 + 0] = qhMeas.x
				hmdRot[i * 4 + 1] = qhMeas.y
				hmdRot[i * 4 + 2] = qhMeas.z
				hmdRot[i * 4 + 3] = qhMeas.w

				fun writeSlotP(k: Int, rSeg: DoubleArray, ox: Double, oy: Double, oz: Double) {
					val sr = strapRel[k]
					pTrk[k][i * 3 + 0] = ox + rSeg[0] * sr[0] + rSeg[1] * sr[1] + rSeg[2] * sr[2]
					pTrk[k][i * 3 + 1] = oy + rSeg[3] * sr[0] + rSeg[4] * sr[1] + rSeg[5] * sr[2]
					pTrk[k][i * 3 + 2] = oz + rSeg[6] * sr[0] + rSeg[7] * sr[1] + rSeg[8] * sr[2]
				}
				writeSlotP(0, rTor, pHipX, pHipY, pHipZ)
				writeSlotP(2, rTor, pChX, pChY, pChZ)
				writeSlotP(3, rTh, pHsLx, pHsLy, pHsLz)
				writeSlotP(4, rTh, pHsRx, pHsRy, pHsRz)
				writeSlotP(5, rSh, pKnLx, pKnLy, pKnLz)
				writeSlotP(6, rSh, pKnRx, pKnRy, pKnRz)

				for (k in 0 until 9) {
					if (!connCopy[k]) continue
					val qBone = when (k) {
						0, 2 -> qTor
						3, 4 -> qTh
						5, 6 -> qSh
						else -> qTor
					}
					val qr = (qImuWorld[k] * qBone * qPcbMount[k] * microNoiseQuat(t, k)).unit()
					val qo = (i * 9 + k) * 4
					qRaw[qo + 0] = qr.x
					qRaw[qo + 1] = qr.y
					qRaw[qo + 2] = qr.z
					qRaw[qo + 3] = qr.w
				}
			}

			val invDt2 = 1.0 / (dt * dt)
			for (i in 0 until n) {
				val t = tSec[i]
				val ii = i.coerceIn(1, n - 2)
				for (k in 0 until 9) {
					if (!connCopy[k]) continue
					val pk = pTrk[k]
					val axW = (pk[(ii + 1) * 3 + 0] - 2.0 * pk[ii * 3 + 0] + pk[(ii - 1) * 3 + 0]) * invDt2
					val ayW = (pk[(ii + 1) * 3 + 1] - 2.0 * pk[ii * 3 + 1] + pk[(ii - 1) * 3 + 1]) * invDt2
					val azW = (pk[(ii + 1) * 3 + 2] - 2.0 * pk[ii * 3 + 2] + pk[(ii - 1) * 3 + 2]) * invDt2
					val aRawVec = qImuWorld[k].sandwich(Vector3(axW.toFloat(), ayW.toFloat(), azW.toFloat()))
					val ao = (i * 9 + k) * 3
					aRaw[ao + 0] = aRawVec.x + microNoiseAccX(t, k)
					aRaw[ao + 1] = aRawVec.y + microNoiseAccY(t, k)
					aRaw[ao + 2] = aRawVec.z + microNoiseAccZ(t, k)
				}
			}
			return batchMount(
				nTotal = n,
				tSec = tSec,
				connMask = connMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				armsCopy = armsCopy,
			)
		}

		// Case 1 (L5.7 alignment for v3.4 continuous nonSeatedW):
		// Legacy v2 relied on a retired Stage-2 zero-accel [12..70 deg] transit-corridor heuristic.
		// Under v3.4, a physical squat-before-sit bout (2 clean squats -> smooth [12..70 deg] descent to
		// 105 deg seated hold with +/-65 deg lateral knee splay -> stand back up) with rigid-body IMU
		// acceleration and [B1] micro-noise must smoothly gate out the 105 deg splayed seated hold via
		// nonSeatedW while recovering L_THIGH and R_THIGH mounting accurately.
		val dt = 0.02
		val nSquatSit = 850 // 17.0 s @ 50 Hz
		val outcomeSquatSit = runBatch(nSquatSit, dt, reclinedChairHipDrop = false) { t ->
			val thPitch: Double
			val shPitch: Double
			val torsoPitch: Double
			var splayYaw = 0.0
			when {
				t < 2.5 -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}

				t < 6.5 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 2.5) / 2.0))
					thPitch = 62.0 * s
					shPitch = -31.0 * s
					torsoPitch = -42.0 * s
				}

				t < 9.0 -> {
					val u = 0.5 * (1.0 - cos(PI * (t - 6.5) / 2.5))
					thPitch = 105.0 * u
					shPitch = -5.0 * u - 28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -8.0 * u - 22.0 * sin(PI * u)
				}

				t < 12.5 -> {
					val tl = t - 9.0
					val env = smoothCosRamp(tl, 0.25) * smoothCosRamp(3.5 - tl, 0.25)
					thPitch = 105.0
					shPitch = -5.0
					torsoPitch = -8.0
					splayYaw = 65.0 * env * sin(2.0 * PI * 0.75 * tl)
				}

				t < 15.0 -> {
					val u = 0.5 * (1.0 + cos(PI * (t - 12.5) / 2.5))
					thPitch = 105.0 * u
					shPitch = -5.0 * u - 28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -8.0 * u - 22.0 * sin(PI * u)
				}

				else -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}
			}
			doubleArrayOf(torsoPitch, thPitch, shPitch, splayYaw, 0.0, 0.0)
		}

		assertTrue(outcomeSquatSit.valid, "Squat-to-sit bout with [12..70 deg] transit corridor must solve validly")
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_L_THIGH],
			"L_THIGH must recover cleanly across squat-to-sit bout while gating 105 deg splayed chair hold",
		)
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_R_THIGH],
			"R_THIGH must recover cleanly across squat-to-sit bout while gating 105 deg splayed chair hold",
		)
		val lThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_L_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_L_THIGH]))
		val rThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_R_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_R_THIGH]))
		assertTrue(lThErr < 8.0, "L_THIGH solved mounting error must be < 8 deg (got $lThErr deg)")
		assertTrue(rThErr < 8.0, "R_THIGH solved mounting error must be < 8 deg (got $rThErr deg)")

		// Case 2: Pure chair-sit bout (fast 0.20 s reclined chair flop with shins kicked out at 78 deg
		// and seated lateral knee splay -> nonSeatedW collapses < 0.01 and must strictly reject with 0 FA)
		val nChairSit = 500 // 10.0 s @ 50 Hz
		val outcomePureChair = runBatch(nChairSit, dt, reclinedChairHipDrop = true) { t ->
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
					val u = 0.5 * (1.0 - cos(PI * (t - 2.5) / 0.20))
					thPitch = 104.0 * u
					shPitch = 78.0 * u
					hmdDrop = 0.40 * u
				}

				else -> {
					val tl = t - 2.7
					thPitch = 104.0 + 3.0 * sin(2.0 * PI * 0.3 * tl)
					shPitch = 78.0
					hmdDrop = 0.40
					splayYaw = 65.0 * smoothCosRamp(tl, 0.25) * sin(2.0 * PI * 0.6 * tl)
				}
			}
			doubleArrayOf(0.0, thPitch, shPitch, splayYaw, 0.0, hmdDrop)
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

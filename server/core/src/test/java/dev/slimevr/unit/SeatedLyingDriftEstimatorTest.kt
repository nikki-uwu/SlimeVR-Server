package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.DspFilters
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator
import dev.slimevr.tracking.processor.ik.Stage2QuietObserver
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
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class SeatedLyingDriftEstimatorTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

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
		)

		private fun axisAngleQuat(ax: Double, ay: Double, az: Double, angleRad: Double): Quaternion {
			val norm = sqrt(ax * ax + ay * ay + az * az)
			if (norm < 1e-12 || abs(angleRad) < 1e-15) return Quaternion.IDENTITY
			val inv = 1.0 / norm
			val h = 0.5 * angleRad
			val s = sin(h)
			return Quaternion(cos(h).toFloat(), (ax * inv * s).toFloat(), (ay * inv * s).toFloat(), (az * inv * s).toFloat()).unit()
		}

		private fun yawQuat(deg: Double): Quaternion = axisAngleQuat(0.0, 1.0, 0.0, deg * DEG_TO_RAD)

		private fun eulerQuatDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG_TO_RAD).toFloat(),
			(yawDeg * DEG_TO_RAD).toFloat(),
			(rollDeg * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()

		private fun fromToQuat(ux: Double, uy: Double, uz: Double, vx: Double, vy: Double, vz: Double): Quaternion {
			val nu = sqrt(ux * ux + uy * uy + uz * uz)
			val nv = sqrt(vx * vx + vy * vy + vz * vz)
			val ax = ux / nu
			val ay = uy / nu
			val az = uz / nu
			val bx = vx / nv
			val by = vy / nv
			val bz = vz / nv
			val dot = (ax * bx + ay * by + az * bz).coerceIn(-1.0, 1.0)
			if (dot > 1.0 - 1e-12) return Quaternion.IDENTITY
			if (dot < -1.0 + 1e-12) {
				var ox = 1.0
				var oy = 0.0
				var oz = 0.0
				if (abs(ax) > 0.9) {
					ox = 0.0
					oy = 1.0
				}
				val cx = ay * oz - az * oy
				val cy = az * ox - ax * oz
				val cz = ax * oy - ay * ox
				return axisAngleQuat(cx, cy, cz, PI)
			}
			val cx = ay * bz - az * by
			val cy = az * bx - ax * bz
			val cz = ax * by - ay * bx
			return axisAngleQuat(cx, cy, cz, acos(dot))
		}

		private fun axisAngleQuatD(ax: Double, ay: Double, az: Double, angleRad: Double): DoubleArray {
			val norm = sqrt(ax * ax + ay * ay + az * az)
			if (norm < 1e-12 || abs(angleRad) < 1e-15) return doubleArrayOf(1.0, 0.0, 0.0, 0.0)
			val h = 0.5 * angleRad
			val s = sin(h) / norm
			return doubleArrayOf(cos(h), ax * s, ay * s, az * s)
		}

		private fun mulQuatD(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
			a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
			a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
			a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
			a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
		)

		private fun dot3(a: DoubleArray, b: DoubleArray): Double = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

		private fun norm3(a: DoubleArray): Double = sqrt(dot3(a, a))

		private fun makeTracker(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "sd-${pos.name}",
			displayName = "SD ${pos.name}",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isComputed = isHmd,
			allowReset = true,
			allowMounting = !isHmd,
			allowVelocity = isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			if (isHmd) {
				position = Vector3(0f, 1.60f, 0f)
			} else {
				resetsHandler.mountingOrientation = Quaternion.IDENTITY
			}
			setRotation(Quaternion.IDENTITY)
		}

		private fun makeFullSkeleton(): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val positions = listOf(
				TrackerPosition.HEAD,
				TrackerPosition.HIP,
				TrackerPosition.WAIST,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
				TrackerPosition.LEFT_UPPER_ARM,
				TrackerPosition.RIGHT_UPPER_ARM,
				TrackerPosition.LEFT_HAND,
				TrackerPosition.RIGHT_HAND,
			)
			val map = LinkedHashMap<TrackerPosition, Tracker>(positions.size)
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, p ->
				val isHmd = (p == TrackerPosition.HEAD)
				val isHand = (p == TrackerPosition.LEFT_HAND || p == TrackerPosition.RIGHT_HAND)
				val t = if (isHand) {
					Tracker(
						device = null,
						id = idx,
						name = "sd-${p.name}",
						displayName = "SD ${p.name}",
						trackerPosition = p,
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
				} else {
					makeTracker(idx, p, isHmd = isHmd)
				}
				map[p] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list, NIKKI_OFFSETS)
			val skel = hpm.skeleton
			skel.analyticalSpine.enabled = false
			skel.legTweaks.enabled = false
			skel.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					strapAdaptationEnabled = true,
					rigidSpineIkEnabled = false,
					onlineMountingEnabled = false,
				),
			)
			return skel to map
		}

		private class StepBuffers {
			val rawQx = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQy = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQz = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val accNorm = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val fresh = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { true }
			val adjYawDeg = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val adjUpY = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val curApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val deltaApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val delivered = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rateOut = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val matTmp = DoubleArray(9)

			fun stepHold(
				est: SeatedLyingDriftEstimator,
				dtS: Double,
				hasWaist: Boolean = true,
				inHold: Boolean = true,
				holdMask: Int = if (inHold) (1 shl SeatedLyingDriftEstimator.NUM_IMUS) - 1 else 0,
			) {
				if (!inHold) delivered.fill(0.0)
				est.evaluateStage2HoldSteps(dtS, holdMask, fresh, delivered, deltaApplied, rateOut)
				for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
					val s = deltaApplied[k]
					if (s.isFinite() && s != 0.0) {
						curApplied[k] = IkMath.wrapDeg(curApplied[k] + s)
						delivered[k] += s
					}
				}
				est.recordStage2CommittedSteps(hasWaist, deltaApplied, rateOut)
			}

			fun setSlotQuat(slot: Int, q: Quaternion) {
				rawQx[slot] = q.x.toDouble()
				rawQy[slot] = q.y.toDouble()
				rawQz[slot] = q.z.toDouble()
				rawQw[slot] = q.w.toDouble()
				IkMath.quatToMat3(q, matTmp, 0)
				adjUpY[slot] = matTmp[4]
				adjYawDeg[slot] = IkMath.verticalYawDegFromMat3(matTmp, 0)
			}

			fun setAllQuat(q: Quaternion) {
				for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
					setSlotQuat(k, q)
				}
			}
		}

		private class WalkingKinematics(
			private val uNominal: Array<DoubleArray>,
			private val headShiftM: Double,
			private val neckLengthM: Double,
		) {
			val qBones = Array(9) { Quaternion.IDENTITY }
			val pImu = Array(9) { DoubleArray(3) }
			val pImuM = Array(9) { DoubleArray(3) }
			val pImuP = Array(9) { DoubleArray(3) }
			val aWorld = Array(9) { DoubleArray(3) }
			val pHmd = DoubleArray(3)
			var qHmd: Quaternion = Quaternion.IDENTITY
			val pLHand = DoubleArray(3)
			val pRHand = DoubleArray(3)
			val rTmp = Array(9) { DoubleArray(9) }
			val rHmdTmp = DoubleArray(9)

			private fun fillEulerRyRxRzMat3(pitchDeg: Double, yawDeg: Double, rollDeg: Double, out9: DoubleArray) {
				val px = pitchDeg * DEG_TO_RAD
				val py = yawDeg * DEG_TO_RAD
				val pz = rollDeg * DEG_TO_RAD
				val cx = cos(px)
				val sx = sin(px)
				val cy = cos(py)
				val sy = sin(py)
				val cz = cos(pz)
				val sz = sin(pz)
				// R = Ry(yaw) * Rx(pitch) * Rz(roll)
				out9[0] = cy * cz + sy * sx * sz
				out9[1] = -cy * sz + sy * sx * cz
				out9[2] = sy * cx
				out9[3] = cx * sz
				out9[4] = cx * cz
				out9[5] = -sx
				out9[6] = -sy * cz + cy * sx * sz
				out9[7] = sy * sz + cy * sx * cz
				out9[8] = cy * cx
			}

			private fun evalAt(
				t: Double,
				walkBlend: Double,
				sitBlend: Double,
				pOut: Array<DoubleArray>,
				qOut: Array<Quaternion>,
				pHmdOut: DoubleArray,
				pLHandOut: DoubleArray,
				pRHandOut: DoubleArray,
				exciteBlend: Double = 0.0,
			): Quaternion {
				// Smooth figure-8 walking trajectory (~0.9 m/s walk, balanced left/right turns)
				val wPath = 0.35
				val ax = 2.20
				val az = 1.10
				val xPath = ax * sin(wPath * t) * walkBlend
				val zPath = az * sin(2.0 * wPath * t) * walkBlend
				val vx = ax * wPath * cos(wPath * t)
				val vz = 2.0 * az * wPath * cos(2.0 * wPath * t)
				val pathYawDeg = kotlin.math.atan2(-vx, -vz) * RAD_TO_DEG
				val bodyYawDeg = pathYawDeg * walkBlend

				val wGait = 2.0 * PI * 1.15
				val gPh = wGait * t
				val bobY = 0.035 * sin(2.0 * gPh) * walkBlend
				val latSway = 0.038 * sin(gPh) * walkBlend
				val sitDrop = 0.55 * sitBlend
				val hipY = 0.95 + bobY - sitDrop
				val yawRad = bodyYawDeg * DEG_TO_RAD
				val swayX = cos(yawRad) * latSway
				val swayZ = -sin(yawRad) * latSway

				pOut[0][0] = xPath + swayX
				pOut[0][1] = hipY
				pOut[0][2] = zPath + swayZ

				val breathT = 2.0 * PI * 0.25 * t
				val chestPitchSit = 5.0 * sitBlend + 0.5 * sin(breathT) * sitBlend
				val chestRollSit = 0.25 * cos(breathT) * sitBlend
				val chestYawSit = 0.20 * sin(breathT) * sitBlend

				fun exP(idx: Int): Double = if (exciteBlend > 0.0) exciteBlend * 20.0 * sin(7.2 * t + idx * 1.4) else 0.0
				fun exY(idx: Int): Double = if (exciteBlend > 0.0) exciteBlend * 20.0 * cos(8.7 * t + idx * 1.7) else 0.0
				fun exR(idx: Int): Double = if (exciteBlend > 0.0) exciteBlend * 20.0 * sin(10.1 * t + idx * 2.1) else 0.0

				fillEulerRyRxRzMat3(2.0 * walkBlend + 3.0 * sitBlend + exP(0), bodyYawDeg + exY(0), 3.5 * sin(gPh) * walkBlend + exR(0), rTmp[0])
				fillEulerRyRxRzMat3(2.5 * walkBlend + 4.0 * sitBlend + exP(1), bodyYawDeg + exY(1), 2.5 * sin(gPh) * walkBlend + exR(1), rTmp[1])
				fillEulerRyRxRzMat3(
					3.0 * walkBlend + chestPitchSit + exP(2),
					bodyYawDeg + chestYawSit + exY(2),
					3.5 * cos(gPh) * walkBlend + chestRollSit + exR(2),
					rTmp[2],
				)
				val lThWalk = 30.0 * sin(gPh)
				val rThWalk = -30.0 * sin(gPh)
				val lKneeFlex = 25.0 + 20.0 * cos(gPh)
				val rKneeFlex = 25.0 - 20.0 * cos(gPh)
				val lThPitch = lThWalk * walkBlend + 88.0 * sitBlend
				val rThPitch = rThWalk * walkBlend + 88.0 * sitBlend
				val lShPitch = (lThWalk - lKneeFlex) * walkBlend - 2.0 * sitBlend
				val rShPitch = (rThWalk - rKneeFlex) * walkBlend - 2.0 * sitBlend
				val lUaPitch = -18.0 * sin(gPh) * walkBlend + 25.0 * sitBlend
				val rUaPitch = 18.0 * sin(gPh) * walkBlend + 25.0 * sitBlend

				fillEulerRyRxRzMat3(lThPitch + exP(3), bodyYawDeg + exY(3), 3.0 * walkBlend + exR(3), rTmp[3])
				fillEulerRyRxRzMat3(rThPitch + exP(4), bodyYawDeg + exY(4), -3.0 * walkBlend + exR(4), rTmp[4])
				fillEulerRyRxRzMat3(lShPitch + exP(5), bodyYawDeg + exY(5), exR(5), rTmp[5])
				fillEulerRyRxRzMat3(rShPitch + exP(6), bodyYawDeg + exY(6), exR(6), rTmp[6])
				fillEulerRyRxRzMat3(lUaPitch + exP(7), bodyYawDeg + exY(7), 4.0 * walkBlend + exR(7), rTmp[7])
				fillEulerRyRxRzMat3(rUaPitch + exP(8), bodyYawDeg + exY(8), -4.0 * walkBlend + exR(8), rTmp[8])

				for (i in 0 until 9) {
					qOut[i] = IkMath.mat3ToQuat(rTmp[i])
				}
				for (ed in OnlineTrackerPositionEstimator.EDGES) {
					val p = ed.parent
					val c = ed.child
					val u = uNominal[ed.index]
					val rp = rTmp[p]
					val rc = rTmp[c]
					for (row in 0 until 3) {
						val row3 = row * 3
						val dp = rp[row3] * u[0] + rp[row3 + 1] * u[1] + rp[row3 + 2] * u[2]
						val dc = rc[row3] * u[3] + rc[row3 + 1] * u[4] + rc[row3 + 2] * u[5]
						pOut[c][row] = pOut[p][row] + dp - dc
					}
				}

				// Chest -> cervical neck base -> HMD position
				val lCh = 0.19991 + 0.19991
				val uChY = max(0.14, lCh * 0.45)
				val rCh = rTmp[2]
				val pNeckX = pOut[2][0] + rCh[1] * uChY
				val pNeckY = pOut[2][1] + rCh[4] * uChY
				val pNeckZ = pOut[2][2] + rCh[7] * uChY

				val headYaw = bodyYawDeg + 6.0 * sin(0.35 * t) * walkBlend
				val headPitch = 3.0 * sin(0.8 * t) * walkBlend - 5.0 * sitBlend
				fillEulerRyRxRzMat3(headPitch, headYaw, 0.0, rHmdTmp)
				val qHead = IkMath.mat3ToQuat(rHmdTmp)
				pHmdOut[0] = pNeckX - headShiftM * rHmdTmp[2] + neckLengthM * rHmdTmp[1]
				pHmdOut[1] = pNeckY - headShiftM * rHmdTmp[5] + neckLengthM * rHmdTmp[4]
				pHmdOut[2] = pNeckZ - headShiftM * rHmdTmp[8] + neckLengthM * rHmdTmp[7]

				val rLua = rTmp[7]
				val rRua = rTmp[8]
				pLHandOut[0] = pOut[7][0] - rLua[1] * 0.35
				pLHandOut[1] = pOut[7][1] - rLua[4] * 0.35
				pLHandOut[2] = pOut[7][2] - rLua[7] * 0.35
				pRHandOut[0] = pOut[8][0] - rRua[1] * 0.35
				pRHandOut[1] = pOut[8][1] - rRua[4] * 0.35
				pRHandOut[2] = pOut[8][2] - rRua[7] * 0.35
				return qHead
			}

			fun sample(t: Double, walkBlend: Double, sitBlend: Double, exciteBlend: Double = 0.0) {
				val eps = 1e-4
				val invEps2 = 1.0 / (eps * eps)
				evalAt(t - eps, walkBlend, sitBlend, pImuM, qBones, pHmd, pLHand, pRHand, exciteBlend)
				evalAt(t + eps, walkBlend, sitBlend, pImuP, qBones, pHmd, pLHand, pRHand, exciteBlend)
				qHmd = evalAt(t, walkBlend, sitBlend, pImu, qBones, pHmd, pLHand, pRHand, exciteBlend)
				for (i in 0 until 9) {
					for (c in 0 until 3) {
						aWorld[i][c] = (pImuP[i][c] - 2.0 * pImu[i][c] + pImuM[i][c]) * invEps2
					}
				}
			}
		}
	}

	@Test
	fun test1_PureMathAndFftStftParity() {
		// 1a. quatDeltaOmegaDps on exact identity and Float32 1-ULP jitter (no 0.40 deg/s spikes)
		val outOmega = DoubleArray(3)
		val qBase = EulerAngles(EulerOrder.YZX, 0.41f, -1.17f, 0.28f).toQuaternion().unit()
		IkMath.quatDeltaOmegaDps(
			qBase.w.toDouble(),
			qBase.x.toDouble(),
			qBase.y.toDouble(),
			qBase.z.toDouble(),
			qBase.w.toDouble(),
			qBase.x.toDouble(),
			qBase.y.toDouble(),
			qBase.z.toDouble(),
			0.04,
			outOmega,
		)
		assertEquals(0.0, outOmega[0], 1e-12)
		assertEquals(0.0, outOmega[1], 1e-12)
		assertEquals(0.0, outOmega[2], 1e-12)

		val qJitter = Quaternion(
			Math.nextUp(qBase.w),
			Math.nextDown(qBase.x),
			Math.nextUp(qBase.y),
			Math.nextDown(qBase.z),
		).unit()
		IkMath.quatDeltaOmegaDps(
			qJitter.w.toDouble(),
			qJitter.x.toDouble(),
			qJitter.y.toDouble(),
			qJitter.z.toDouble(),
			qBase.w.toDouble(),
			qBase.x.toDouble(),
			qBase.y.toDouble(),
			qBase.z.toDouble(),
			0.04,
			outOmega,
		)
		val jitterMag = sqrt(outOmega[0] * outOmega[0] + outOmega[1] * outOmega[1] + outOmega[2] * outOmega[2])
		assertTrue(jitterMag < 1e-3, "1-ULP Float32 jitter spiked omega to $jitterMag deg/s (expected < 1e-3)")

		// 1b. Known multi-axis rotation recovery
		val qPrev = axisAngleQuatD(1.0, -2.0, 0.5, 0.73)
		val wTrueDps = doubleArrayOf(18.0, -27.5, 11.25)
		val dtS = 0.04
		val wNormDps = norm3(wTrueDps)
		val dqSmall = axisAngleQuatD(wTrueDps[0], wTrueDps[1], wTrueDps[2], wNormDps * DEG_TO_RAD * dtS)
		val qCur = mulQuatD(dqSmall, qPrev)
		IkMath.quatDeltaOmegaDps(
			qCur[0],
			qCur[1],
			qCur[2],
			qCur[3],
			qPrev[0],
			qPrev[1],
			qPrev[2],
			qPrev[3],
			dtS,
			outOmega,
		)
		assertEquals(wTrueDps[0], outOmega[0], 1e-8)
		assertEquals(wTrueDps[1], outOmega[1], 1e-8)
		assertEquals(wTrueDps[2], outOmega[2], 1e-8)

		// Larger step multi-axis rotation (dtS = 0.50 s -> 17.5 deg)
		val dtLarge = 0.50
		val dqLarge = axisAngleQuatD(wTrueDps[0], wTrueDps[1], wTrueDps[2], wNormDps * DEG_TO_RAD * dtLarge)
		val qCurLarge = mulQuatD(dqLarge, qPrev)
		IkMath.quatDeltaOmegaDps(
			qCurLarge[0],
			qCurLarge[1],
			qCurLarge[2],
			qCurLarge[3],
			qPrev[0],
			qPrev[1],
			qPrev[2],
			qPrev[3],
			dtLarge,
			outOmega,
		)
		assertEquals(wTrueDps[0], outOmega[0], 1e-8)
		assertEquals(wTrueDps[1], outOmega[1], 1e-8)
		assertEquals(wTrueDps[2], outOmega[2], 1e-8)

		// 1c. radix2FftInPlace parity against direct DFT sum (< 1e-9)
		val nFft = 256
		val reFft = DoubleArray(nFft)
		val imFft = DoubleArray(nFft)
		val reIn = DoubleArray(nFft)
		val imIn = DoubleArray(nFft)
		for (i in 0 until nFft) {
			val vRe = 1.7 * cos(2.0 * PI * 7.0 * i / nFft) - 0.9 * sin(2.0 * PI * 23.0 * i / nFft) + 0.35
			val vIm = -1.2 * sin(2.0 * PI * 13.0 * i / nFft) + 0.6 * cos(2.0 * PI * 41.0 * i / nFft)
			reIn[i] = vRe
			imIn[i] = vIm
			reFft[i] = vRe
			imFft[i] = vIm
		}
		val cosT = DoubleArray(nFft ushr 1)
		val sinT = DoubleArray(nFft ushr 1)
		DspFilters.initRadix2FftTables(nFft, cosT, sinT)
		DspFilters.radix2FftInPlace(reFft, imFft, cosT, sinT)

		var maxDftErr = 0.0
		for (k in 0 until nFft) {
			var sRe = 0.0
			var sIm = 0.0
			for (m in 0 until nFft) {
				val ang = 2.0 * PI * k * m / nFft
				val c = cos(ang)
				val s = sin(ang)
				sRe += reIn[m] * c + imIn[m] * s
				sIm += imIn[m] * c - reIn[m] * s
			}
			maxDftErr = max(maxDftErr, abs(reFft[k] - sRe))
			maxDftErr = max(maxDftErr, abs(imFft[k] - sIm))
		}
		assertTrue(maxDftErr < 1e-9, "FFT vs direct DFT max error $maxDftErr >= 1e-9")

		// 1d. computeStftRatioDcPost parity: 0.25 Hz breathing + 4.5 dpm drift vs 30 deg / 120 s slow turn
		val est = SeatedLyingDriftEstimator()
		val nWin = SeatedLyingDriftEstimator.STFT_WIN_CAP
		val breathSamples = DoubleArray(nWin) { i ->
			val t = i * SeatedLyingDriftEstimator.SAMPLE_DT_S
			4.5 + 24.0 * sin(2.0 * PI * 0.25 * t)
		}
		val rPostBreath = est.computeStftRatioDcPost(breathSamples, nWin)
		assertTrue(rPostBreath < 0.25, "0.25 Hz breathing + 4.5 dpm drift yielded r_post=$rPostBreath (expected < 0.25)")

		// Central 60 s window [30..90 s] of 30 deg / 120 s minimum-jerk turn
		val turnSamples = DoubleArray(nWin) { i ->
			val t = 30.0 + i * SeatedLyingDriftEstimator.SAMPLE_DT_S
			val u = t / 120.0
			val dsDu = 30.0 * u * u * (1.0 - u) * (1.0 - u)
			val wyDpm = (30.0 * dsDu / 120.0) * 60.0
			wyDpm + 14.0 * sin(2.0 * PI * 0.25 * t)
		}
		val rPostTurn = est.computeStftRatioDcPost(turnSamples, nWin)
		assertTrue(rPostTurn > 0.40, "30 deg / 120 s slow turn yielded r_post=$rPostTurn (expected > 0.40)")
	}

	@Test
	fun test2_CleanZeroDpmControlImmunity() {
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val nTicks = 600 * 25 // 10 min @ 25 Hz
		var rng = 0x5EED1234L
		fun nextNoise(scale: Double): Double {
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val u = ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) * 2.0 - 1.0
			return u * scale
		}

		for (i in 0 until nTicks) {
			val t = i * SeatedLyingDriftEstimator.SAMPLE_DT_S
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				// Independent per-tracker quiet breathing frequency & uncorrelated yaw micro-jitter
				val wk = 2.0 * PI * (0.23 + k * 0.017) * t + k * 0.71
				val pitch = 0.35 * sin(wk) + 0.08 * sin(1.7 * wk)
				val yaw = nextNoise(0.08)
				val roll = 0.25 * sin(wk + 1.1)
				buf.setSlotQuat(k, eulerQuatDeg(pitch, yaw, roll))
				buf.accNorm[k] = abs(nextNoise(0.02))
			}
			est.stepTick(
				dtS = SeatedLyingDriftEstimator.SAMPLE_DT_S,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, SeatedLyingDriftEstimator.SAMPLE_DT_S, inHold = true)
		}

		val tel = est.getTelemetry()
		for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
			assertTrue(tel.blk5AdmittedCount[k] >= 50, "Slot $k expected >=50 committed blocks, got ${tel.blk5AdmittedCount[k]}")
			assertTrue(abs(tel.estDriftDpm[k]) < 0.5, "Slot $k false drift est=${tel.estDriftDpm[k]} dpm")
			assertTrue(abs(tel.appliedSeatedDeg[k]) < 1.5, "Slot $k residual=${tel.appliedSeatedDeg[k]} deg >= 1.5 deg")
		}
	}

	@Test
	fun test3_AsymmetricChestBreathingColliderImmunity() {
		// Construct asymmetric 0.30 Hz waveform with non-zero corr(wy, wz) and high |wxz| during wy > 0
		val fBreath = 0.30
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val nTicks = 600 * 25 // 10 min @ 25 Hz

		fun evalAsymmetricPose(t: Double): Quaternion {
			val w = 2.0 * PI * fBreath * t
			val wave = sin(w) + 0.45 * sin(2.0 * w)
			val pitch = 0.30 * wave
			val roll = 0.22 * wave
			val yaw = 0.22 * wave
			return eulerQuatDeg(pitch, yaw, roll)
		}

		// Sanity-check that the collider has positive corr(wy, wz) and would bias a frame-level |wxz| gate to -3..-6 dpm
		var sumWy = 0.0
		var sumWz = 0.0
		var sumWy2 = 0.0
		var sumWz2 = 0.0
		var sumWyWz = 0.0
		var gatedSum = 0.0
		var gatedCnt = 0
		val om = DoubleArray(3)
		val nCheck = 500
		var qPrev = evalAsymmetricPose(0.0)
		for (i in 1..nCheck) {
			val qCur = evalAsymmetricPose(i * dt)
			IkMath.quatDeltaOmegaDps(
				qCur.w.toDouble(),
				qCur.x.toDouble(),
				qCur.y.toDouble(),
				qCur.z.toDouble(),
				qPrev.w.toDouble(),
				qPrev.x.toDouble(),
				qPrev.y.toDouble(),
				qPrev.z.toDouble(),
				dt,
				om,
			)
			val wyDpm = om[1] * 60.0
			val wzDps = om[2]
			val wxz = sqrt(om[0] * om[0] + om[2] * om[2])
			sumWy += wyDpm
			sumWz += wzDps
			sumWy2 += wyDpm * wyDpm
			sumWz2 += wzDps * wzDps
			sumWyWz += wyDpm * wzDps
			if (wxz < 0.45) {
				gatedSum += wyDpm
				gatedCnt++
			}
			qPrev = qCur
		}
		val meanWy = sumWy / nCheck
		val meanWz = sumWz / nCheck
		val corrWyWz = (sumWyWz / nCheck - meanWy * meanWz) /
			sqrt((sumWy2 / nCheck - meanWy * meanWy) * (sumWz2 / nCheck - meanWz * meanWz))
		val naiveFrameGatedBiasDpm = gatedSum / max(1, gatedCnt)
		assertTrue(corrWyWz > 0.7, "Expected strong non-zero corr(wy, wz), got $corrWyWz")
		assertTrue(
			naiveFrameGatedBiasDpm in -7.0..-2.5,
			"Expected frame-level gate to fabricate -3..-6 dpm negative bias, got $naiveFrameGatedBiasDpm",
		)

		fun runBreathingCollider(driftDpm: Double): SeatedLyingDriftEstimator.SeatedDriftTelemetry {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			buf.setAllQuat(Quaternion.IDENTITY)
			for (i in 0 until nTicks) {
				val t = i * dt
				val driftDeg = driftDpm * (t / 60.0)
				val qPose = evalAsymmetricPose(t)
				val qRaw = (yawQuat(driftDeg) * qPose).unit()
				// Apply asymmetric chest breathing + drift on CHEST only (peers stationary -> non-swivel)
				buf.setSlotQuat(IkDefaults.IMU_CHEST, qRaw)
				buf.accNorm.fill(0.02)
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				buf.stepHold(est, dt, inHold = true)
			}
			return est.getTelemetry()
		}

		// 3a. At 0 dpm true drift over 10 min -> upstream B2 sway screening drops R^2=1.0 collider -> residual < 1.5 deg
		val tel0 = runBreathingCollider(0.0)
		assertTrue(abs(tel0.estDriftDpm[2]) < 0.5, "0 dpm collider est=${tel0.estDriftDpm[2]} dpm >= 0.5 dpm")
		assertTrue(abs(tel0.appliedSeatedDeg[2]) < 1.5, "0 dpm collider residual=${tel0.appliedSeatedDeg[2]} deg >= 1.5 deg")

		// Exact same breathing motion, opposite drift signs. Neither phase may gain extra weight.
		// Over 10 min at +-4.5 dpm (+-45 deg), Stage 2 tracks cleanly up to its 35.0 deg HOLD safety rail.
		for (sign in doubleArrayOf(-1.0, 1.0)) {
			val tel = runBreathingCollider(sign * 4.5)
			assertTrue(tel.blk5AdmittedCount[2] >= 50)
			assertTrue(sign * tel.appliedSeatedDeg[2] < -33.0, "Sign $sign applied=${tel.appliedSeatedDeg[2]} deg")
			assertTrue(sign * tel.estDriftDpm[2] > 4.0, "Sign $sign estimate ${tel.estDriftDpm[2]} dpm")
		}
	}

	@Test
	fun test4_ThreeAxisPcbMultiPostureAndLargeSeatedDrift() {
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val slot = IkDefaults.IMU_CHEST

		// Non-identity tracker PCB mounting R_mount
		val qMount = eulerQuatDeg(35.0, -50.0, 28.0)

		// Orthonormal world-up body orientations -> PCB gravity basis {g0, g1, g2} + diagonal g3
		val qPose0 = Quaternion.IDENTITY // g0 = R_mount^T * (0,1,0)
		val qPose1 = fromToQuat(0.0, 0.0, 1.0, 0.0, 1.0, 0.0) // sitting tilt (orthogonal)
		val qPose2 = fromToQuat(1.0, 0.0, 0.0, 0.0, 1.0, 0.0) // lying orthogonal
		val invSqrt3 = 1.0 / sqrt(3.0)
		val qPose3 = fromToQuat(invSqrt3, invSqrt3, invSqrt3, 0.0, 1.0, 0.0) // diagonal (g0+g1+g2)/sqrt(3)

		fun computeGpcb(qPose: Quaternion): DoubleArray {
			val g = DoubleArray(3)
			val q = (qPose * qMount).unit()
			IkMath.computeGpcbFromQuat(
				q.x.toDouble(),
				q.y.toDouble(),
				q.z.toDouble(),
				q.w.toDouble(),
				g,
			)
			return g
		}

		val g0 = computeGpcb(qPose0)
		val g1 = computeGpcb(qPose1)
		val g2 = computeGpcb(qPose2)
		val g3 = computeGpcb(qPose3)

		// Verify orthonormal basis & diagonal g3 == (g0 + g1 + g2) / sqrt(3)
		assertEquals(0.0, dot3(g0, g1), 1e-5)
		assertEquals(0.0, dot3(g0, g2), 1e-5)
		assertEquals(0.0, dot3(g1, g2), 1e-5)
		for (c in 0 until 3) {
			assertEquals((g0[c] + g1[c] + g2[c]) * invSqrt3, g3[c], 1e-5)
		}

		// Plant 3D PCB bias vector so g3 . b_pcb_true == +6.0 dpm exact
		val bPcbTrue = DoubleArray(3) { c -> 6.0 * g3[c] }
		var cumDriftDeg = 0.0
		var simTimeS = 0.0
		val svfCor = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val svfMask = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { it == slot }
		val svfInfo = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 400.0 }

		fun stepPhase(durationS: Double, qPose: Quaternion, seated: Boolean, accVal: Double, resetHold: Boolean) {
			val g = computeGpcb(qPose)
			val rateDpm = dot3(g, bPcbTrue)
			val nSteps = (durationS / dt).toInt()
			if (resetHold) {
				buf.delivered.fill(0.0)
				est.resetStage2HoldSlot(slot)
			}
			buf.setAllQuat(Quaternion.IDENTITY)
			for (i in 0 until nSteps) {
				cumDriftDeg += (rateDpm / 60.0) * dt
				simTimeS += dt
				val qRaw = (yawQuat(cumDriftDeg) * qPose * qMount).unit()
				// Independent CHEST posture + 3D drift (peers stationary -> non-swivel)
				buf.setSlotQuat(slot, qRaw)
				buf.accNorm.fill(accVal)
				est.stepTick(
					dtS = dt,
					seatedPosture = seated,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				buf.stepHold(est, dt, inHold = seated)
			}
		}

		assertEquals(0, est.getTelemetry().learnedAxisCount[slot])

		// Phase 1: Quiet standing along g0 (Stage 2 learns strictly from quiet blk5)
		stepPhase(durationS = 180.0, qPose = qPose0, seated = false, accVal = 0.01, resetHold = false)
		assertEquals(1, est.getTelemetry().learnedAxisCount[slot], "Expected 1 learned axis after g0 quiet phase")

		// Phase 2: Sitting along g1
		stepPhase(durationS = 180.0, qPose = qPose1, seated = true, accVal = 0.0, resetHold = true)
		assertEquals(2, est.getTelemetry().learnedAxisCount[slot], "Expected 2 learned axes after g1 sitting phase")

		// Phase 3: Orthogonal lying along g2
		stepPhase(durationS = 180.0, qPose = qPose2, seated = true, accVal = 0.0, resetHold = true)
		assertEquals(3, est.getTelemetry().learnedAxisCount[slot], "Expected 3 learned axes after g2 lying phase")

		// Phase 4: Diagonal 3D PCB tilt (g3) for 5 min (300 s) with +6.0 dpm -> 30.0 deg cumulative drift
		val driftBeforePhase4 = cumDriftDeg
		val appliedBeforePhase4 = est.getTelemetry().appliedSeatedDeg[slot]
		stepPhase(durationS = 300.0, qPose = qPose3, seated = true, accVal = 0.0, resetHold = true)

		val telEnd = est.getTelemetry()
		val bEst = est.getEstimatedBpcb(slot)
		val bErr = sqrt(
			(bEst[0] - bPcbTrue[0]) *
				(bEst[0] - bPcbTrue[0]) +
				(bEst[1] - bPcbTrue[1]) *
				(bEst[1] - bPcbTrue[1]) +
				(bEst[2] - bPcbTrue[2]) *
				(bEst[2] - bPcbTrue[2]),
		)
		val driftPhase4 = cumDriftDeg - driftBeforePhase4
		val appliedPhase4 = telEnd.appliedSeatedDeg[slot] - appliedBeforePhase4
		val residualPhase4 = abs(driftPhase4 + appliedPhase4)

		assertEquals(3, telEnd.learnedAxisCount[slot])
		assertTrue(bErr < 1.2, "3D b_pcb error=$bErr dpm >= 1.2 dpm (est=${bEst.toList()}, true=${bPcbTrue.toList()})")
		assertEquals(30.0, driftPhase4, 0.2)
		assertTrue(residualPhase4 < 4.0, "5 min 30 deg diagonal 3D seated drift residual=$residualPhase4 deg >= 4.0 deg")
	}

	@Test
	fun test5_WalkingOnlySeparationBwalkVsBpcb() {
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val slot = IkDefaults.IMU_HIP
		val qPoseStand = Quaternion.IDENTITY
		val qPoseSit = eulerQuatDeg(-85.0, 0.0, 0.0)
		val svfCor = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val svfMask = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { it == slot }
		val svfInfo = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 500.0 }
		var cumWalkDriftDeg = 0.0

		fun runStandingOrWalking(durationS: Double, hipAcc: Double, driftRateDpm: Double) {
			val nSteps = (durationS / dt).toInt()
			for (i in 0 until nSteps) {
				cumWalkDriftDeg += (driftRateDpm / 60.0) * dt
				val qRaw = (yawQuat(cumWalkDriftDeg) * qPoseStand).unit()
				buf.setAllQuat(qRaw)
				buf.accNorm.fill(hipAcc)
				est.stepTick(
					dtS = dt,
					seatedPosture = false,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				if ((i + 1) % 125 == 0) {
					svfCor[slot] = IkMath.wrapDeg(-cumWalkDriftDeg)
					est.feedSvfAnchors(
						svfCorObsDeg = svfCor,
						svfMaskObs = svfMask,
						svfNodeInfo = svfInfo,
						svfChInfo = 500.0,
						minEdgeInfo = IkDefaults.MIN_EDGE_INFO,
						dropWaist = false,
						dropLeftArm = false,
						dropRightArm = false,
					)
				}
			}
		}

		// Interleaved 2 min walking (+5.0 dpm, a_rms=1.8 > 0.55) and 2 min quiet standing (0 dpm, a_rms=0.05)
		repeat(2) {
			runStandingOrWalking(durationS = 120.0, hipAcc = 1.80, driftRateDpm = 5.0)
			runStandingOrWalking(durationS = 120.0, hipAcc = 0.05, driftRateDpm = 0.0)
		}

		// Followed by 10 min sitting with b_pcb_true = 0 (keep HIP along g0 so any leakage into b_pcb would act directly!)
		val sitSteps = 600 * 25
		for (i in 0 until sitSteps) {
			buf.setAllQuat(qPoseStand)
			buf.setSlotQuat(IkDefaults.IMU_L_THIGH, qPoseSit)
			buf.setSlotQuat(IkDefaults.IMU_R_THIGH, qPoseSit)
			buf.accNorm.fill(0.05)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}

		// Stage 2 decouples walking SVF4 drift completely (b_walk retired -> 0.0); zero walking leakage into b_pcb or seated HOLD!
		val bWalkEst = est.getEstimatedBWalk(slot)
		val bPcbEst = est.getEstimatedBpcb(slot)
		val bPcbNorm = norm3(bPcbEst)
		val seatedErrDeg = abs(est.getTelemetry().appliedSeatedDeg[slot])
		assertEquals(0.0, bWalkEst, 1e-12, "Retired b_walk must remain 0.0 dpm")
		assertTrue(bPcbNorm < 0.6, "Expected b_pcb near 0.0 dpm, got norm=$bPcbNorm dpm (${bPcbEst.toList()})")
		assertTrue(seatedErrDeg < 2.0, "Expected 10 min seated drift error < 2.0 deg, got $seatedErrDeg deg")
	}

	@Test
	fun test6_SlowTurn30Deg120SecStftVeto() {
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val preS = 30.0 // fill STFT >= 500 samples cleanly before slow turn begins
		val turnS = 120.0
		val postS = 30.0
		val totalS = preS + turnS + postS
		val nSteps = (totalS / dt).toInt()

		for (i in 0 until nSteps) {
			val t = i * dt
			val u = ((t - preS) / turnS).coerceIn(0.0, 1.0)
			val s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
			val turnYawDeg = 30.0 * s
			val wBreath = 2.0 * PI * 0.25 * t
			val qPose = eulerQuatDeg(
				pitchDeg = 0.40 * sin(wBreath),
				yawDeg = turnYawDeg + 0.12 * sin(wBreath),
				rollDeg = 0.30 * cos(wBreath),
			)
			buf.setAllQuat(qPose)
			buf.accNorm.fill(0.01)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				buf.curApplied[k] = IkMath.wrapDeg(buf.curApplied[k] + buf.deltaApplied[k])
			}
		}

		val tel = est.getTelemetry()
		assertTrue(tel.stftVetoCount[2] > 0L, "Expected STFT slow-turn veto to fire (count=${tel.stftVetoCount[2]})")
		assertTrue(abs(tel.appliedSeatedDeg[2]) < 4.0, "False turn absorption ${tel.appliedSeatedDeg[2]} deg >= 4.0 deg")
	}

	@Test
	fun test7_HmdOutageStabilizingAndPlayspaceYawShift() {
		val (skel, tMap) = makeFullSkeleton()
		try {
			val ah = skel.ikHeadingManager.autoHeading
			val chipEstimator = skel.ikHeadingManager.seatedLyingDrift
			val strap = skel.ikHeadingManager.trackerPositionEstimator
			skel.resetTrackersFull("test7")

			val uNominal = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
				DoubleArray(6).also { strap.copyEdgePrior(e, it) }
			}
			val kin = WalkingKinematics(
				uNominal = uNominal,
				headShiftM = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble(),
				neckLengthM = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble(),
			)
			val bodyTrackers = arrayOf(
				tMap[TrackerPosition.HIP]!!,
				tMap[TrackerPosition.WAIST]!!,
				tMap[TrackerPosition.CHEST]!!,
				tMap[TrackerPosition.LEFT_UPPER_LEG]!!,
				tMap[TrackerPosition.RIGHT_UPPER_LEG]!!,
				tMap[TrackerPosition.LEFT_LOWER_LEG]!!,
				tMap[TrackerPosition.RIGHT_LOWER_LEG]!!,
				tMap[TrackerPosition.LEFT_UPPER_ARM]!!,
				tMap[TrackerPosition.RIGHT_UPPER_ARM]!!,
			)
			val headT = tMap[TrackerPosition.HEAD]!!
			val lHandT = tMap[TrackerPosition.LEFT_HAND]!!
			val rHandT = tMap[TrackerPosition.RIGHT_HAND]!!

			val dt = 0.04
			val dtNs = 40_000_000L
			var nowNs = 1_000_000_000L
			var simT = 0.0
			val driftDeg = DoubleArray(9)
			val driftRateStand = doubleArrayOf(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

			val headTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }

			fun pushPoseToTrackers(walkBlend: Double, sitBlend: Double, hmdStale: Boolean, driftRate: DoubleArray) {
				kin.sample(simT, walkBlend, sitBlend)
				for (k in 0 until 9) {
					driftDeg[k] += (driftRate[k] / 60.0) * dt
					val qBone = kin.qBones[k]
					val qDrifted = (yawQuat(driftDeg[k]) * qBone).unit()
					val aW = kin.aWorld[k]
					val aLocal = qBone.inv().sandwich(Vector3(aW[0].toFloat(), aW[1].toFloat(), aW[2].toFloat()))
					bodyTrackers[k].setRotation(qDrifted)
					bodyTrackers[k].setAcceleration(aLocal)
					headTickField.setLong(bodyTrackers[k], nowNs)
				}
				headT.position = Vector3(kin.pHmd[0].toFloat(), kin.pHmd[1].toFloat(), kin.pHmd[2].toFloat())
				headT.setRotation(kin.qHmd)
				headTickField.setLong(headT, if (hmdStale) nowNs - 200_000_000L else nowNs)
				lHandT.position = Vector3(kin.pLHand[0].toFloat(), kin.pLHand[1].toFloat(), kin.pLHand[2].toFloat())
				lHandT.setRotation(kin.qBones[7])
				rHandT.position = Vector3(kin.pRHand[0].toFloat(), kin.pRHand[1].toFloat(), kin.pRHand[2].toFloat())
				rHandT.setRotation(kin.qBones[8])
			}

			val bus = FrontEndSignalBus()
			val posture = PostureAndStandingState()

			// 1. Train b_pcb via HeadingActuator during 45 s walking + 60 s quiet standing + 30 s walking (+5.0 dpm on CHEST)
			//    (interleaving quiet standing separates b_pcb from b_walk cleanly!)
			for (i in 0 until (135 * 25)) {
				simT += dt
				nowNs += dtNs
				val wb = if (i < 45 * 25 || i >= 105 * 25) 1.0 else 0.0
				pushPoseToTrackers(walkBlend = wb, sitBlend = 0.0, hmdStale = false, driftRate = driftRateStand)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
				if ((i + 1) % 88 == 0) {
					ah.runFastObserverCycleOnce(true)
				}
			}
			assertTrue(ah.isCalLocked(), "HeadingActuator must lock baseline in upright phase")
			// Stage 2 decouples active SVF4 anchors and learns CHEST b_pcb purely from the quiet standing blk5 window
			assertEquals(0L, chipEstimator.getTelemetry().svfAnchorCount[2])
			assertTrue(chipEstimator.getTelemetry().blk5AdmittedCount[2] > 0L, "Expected quiet standing blk5 blocks on CHEST")
			assertTrue(abs(chipEstimator.getEstimatedBpcb(2)[1] - 5.0) < 1.2, "CHEST b_pcb.y=${chipEstimator.getEstimatedBpcb(2)[1]}")

			// 2. Sit down so inSeatedMode == true (4 s seated with live HMD to trigger recentPostureHold)
			for (i in 0 until (4 * 25)) {
				simT += dt
				nowNs += dtNs
				pushPoseToTrackers(walkBlend = 0.0, sitBlend = 1.0, hmdStale = false, driftRate = driftRateStand)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
			}
			assertTrue(chipEstimator.getTelemetry().seatedPostureActive, "Expected seated posture active after sitting down")

			// 3. Simulate HMD packet outage (>50 ms stale) + onHmdStabilizing(true) for 30 s
			val blkBeforeOutage = chipEstimator.getTelemetry().blk5AdmittedCount[2]
			val svfBeforeOutage = chipEstimator.getTelemetry().svfAnchorCount[2]
			val appliedBeforeOutage = ah.getAppliedYawDeg(2)
			ah.onHmdStabilizing(true)
			for (i in 0 until (30 * 25)) {
				simT += dt
				nowNs += dtNs
				pushPoseToTrackers(walkBlend = 0.0, sitBlend = 1.0, hmdStale = true, driftRate = driftRateStand)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
				if ((i + 1) % 88 == 0) {
					ah.runFastObserverCycleOnce(true)
				}
			}
			val telOutage = chipEstimator.getTelemetry()
			assertTrue(
				telOutage.blk5AdmittedCount[2] > blkBeforeOutage,
				"blk5 must advance during HMD outage (before=$blkBeforeOutage, after=${telOutage.blk5AdmittedCount[2]})",
			)
			assertTrue(
				abs(IkMath.wrapDeg(ah.getAppliedYawDeg(2) - appliedBeforeOutage)) > 1.5,
				"Seated pre-comp must keep advancing HMD-independently during outage",
			)
			assertEquals(
				svfBeforeOutage,
				telOutage.svfAnchorCount[2],
				"SVF4 anchor updates MUST pause while hmdStabilizing == true",
			)

			// 4. Test onPlayspaceYawShift() -> preserves b_pcb & appliedYawDeg, Schur-marginalizes c_0 (phi_pcb==0, phi_walk==0)
			ah.onHmdStabilizing(false)
			val bPcbBeforeShift = chipEstimator.getEstimatedBpcb(2)
			val appliedBeforeShift = ah.getAppliedYawDeg(2)
			ah.onHmdRecenterShift()

			val bPcbAfterShift = chipEstimator.getEstimatedBpcb(2)
			val appliedAfterShift = ah.getAppliedYawDeg(2)
			assertEquals(appliedBeforeShift, appliedAfterShift, 1e-6, "onPlayspaceYawShift must preserve appliedYawDeg")
			for (c in 0 until 3) {
				assertEquals(bPcbBeforeShift[c], bPcbAfterShift[c], 1e-6, "onPlayspaceYawShift must preserve b_pcb[$c]")
			}

			val s2Field = SeatedLyingDriftEstimator::class.java.getDeclaredField("stage2").apply { isAccessible = true }
			val s2 = s2Field.get(chipEstimator) as Stage2QuietObserver
			val x4Field = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }
			val p4Field = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
			val holdField = Stage2QuietObserver::class.java.getDeclaredField("holdActive").apply { isAccessible = true }

			@Suppress("UNCHECKED_CAST")
			val x4Arr = x4Field.get(s2) as Array<DoubleArray>

			@Suppress("UNCHECKED_CAST")
			val p4Arr = p4Field.get(s2) as Array<DoubleArray>
			val holdArr = holdField.get(s2) as BooleanArray
			for (k in 0 until 9) {
				assertEquals(0.0, x4Arr[k][0], 0.0, "onRecenterShift must reset Delta_theta on slot $k")
				assertEquals(0.0, p4Arr[k][0], 0.0, "onRecenterShift must reset P_00 on slot $k")
				assertFalse(holdArr[k], "onRecenterShift must reset holdActive on slot $k")
			}

			// 5. Subsequent SVF4 anchors after recenter shift (with shifted post-recenter baseline) keep b_pcb accurate
			val playspaceShiftDeg = 45.0
			for (i in 0 until (20 * 25)) {
				simT += dt
				nowNs += dtNs
				pushPoseToTrackers(walkBlend = 1.0, sitBlend = 0.0, hmdStale = false, driftRate = driftRateStand)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
			}
			val svfBeforePostShift = chipEstimator.getTelemetry().svfAnchorCount[2]
			val postShiftCor = DoubleArray(9) { k ->
				if (k == 2) IkMath.wrapDeg(-(driftDeg[2] + playspaceShiftDeg)) else 0.0
			}
			chipEstimator.feedSvfAnchors(
				svfCorObsDeg = postShiftCor,
				svfMaskObs = BooleanArray(9) { it == 2 },
				svfNodeInfo = DoubleArray(9) { 500.0 },
				svfChInfo = 500.0,
				minEdgeInfo = IkDefaults.MIN_EDGE_INFO,
				dropWaist = false,
				dropLeftArm = false,
				dropRightArm = false,
			)
			for (i in 0 until (15 * 25)) {
				simT += dt
				nowNs += dtNs
				pushPoseToTrackers(walkBlend = 1.0, sitBlend = 0.0, hmdStale = false, driftRate = driftRateStand)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
			}
			val postShiftCor2 = DoubleArray(9) { k ->
				if (k == 2) IkMath.wrapDeg(-(driftDeg[2] + playspaceShiftDeg)) else 0.0
			}
			chipEstimator.feedSvfAnchors(
				svfCorObsDeg = postShiftCor2,
				svfMaskObs = BooleanArray(9) { it == 2 },
				svfNodeInfo = DoubleArray(9) { 500.0 },
				svfChInfo = 500.0,
				minEdgeInfo = IkDefaults.MIN_EDGE_INFO,
				dropWaist = false,
				dropLeftArm = false,
				dropRightArm = false,
			)
			// Stage 2 decouples quiet 4x4 learning from active SVF4 anchors (feedSvfAnchors is an intentional no-op)
			assertEquals(svfBeforePostShift, chipEstimator.getTelemetry().svfAnchorCount[2])
			assertTrue(
				abs(chipEstimator.getEstimatedBpcb(2)[1] - 5.0) < 1.0,
				"Post-recenter SVF4 anchors corrupted b_pcb=${chipEstimator.getEstimatedBpcb(2)[1]}",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	/** Tier 1, one core, <128 MiB. A single measured arc may cross two grid boundaries. */
	@Test
	fun bracketedHitchPreservesFiveSecondBlocksAndSignedRate() {
		fun run(hitch: Boolean): Double {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val b = StepBuffers()
			var time = 0.0
			fun sample(dt: Double) {
				time += dt
				val half = 3.0 * DEG_TO_RAD * time / 120.0
				b.rawQy[2] = sin(half)
				b.rawQw[2] = cos(half)
				est.stepTick(
					dt, false, true, true, true, b.rawQx, b.rawQy, b.rawQz, b.rawQw,
					b.accNorm, b.fresh, b.adjYawDeg, b.adjUpY, b.curApplied, b.deltaApplied,
				)
			}
			sample(0.005)
			repeat(124) { sample(0.04) }
			sample(0.039)
			assertEquals(0L, est.latestTelemetry.blk5AdmittedCount[2])
			if (hitch) sample(0.042) else repeat(7) { sample(0.006) }
			assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2])
			repeat(123) { sample(0.04) }
			sample(0.039)
			assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[2])
			return est.getEstimatedBpcb(2)[1]
		}
		val regular = run(false)
		assertTrue(regular > 0.0)
		assertEquals(regular, run(true), 1e-9)
	}

	/** Tier 1, one core, <128 MiB. Only a gap across every chip restarts the staggered grid. */
	@Test
	fun simultaneousReceiptGapRestartsAtNextSeed() {
		val est = SeatedLyingDriftEstimator()
		val b = StepBuffers()
		fun tick(dt: Double) {
			est.stepTick(
				dt, false, true, true, true, b.rawQx, b.rawQy, b.rawQz, b.rawQw,
				b.accNorm, b.fresh, b.adjYawDeg, b.adjUpY, b.curApplied, b.deltaApplied,
			)
		}
		tick(0.005)
		repeat(150) { tick(0.04) }
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
		b.fresh.fill(false)
		tick(0.055)
		b.fresh.fill(true)
		tick(0.005) // New seed, no time credited over the gap.
		repeat(124) { tick(0.04) }
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2])
		tick(0.04)
		assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[0])
		// Stage 2 uses a strictly synchronized 0.000 s-skew grid across all slots.
		assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[2])
	}

	/**
	 * Invariant: A repeated chest receipt across a delayed (> 40 ms) tick is never credited as fresh,
	 * a sustained repeated-receipt outage (> BLK_MAX_GAP_BINS) cannot certify quiet or preserve STFT,
	 * and a true pose clock break (> MAX_STEP_DT_S) resets partial blocks cleanly.
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MiB RAM).
	 */
	@Test
	fun lateRepeatedChestPacketAndPoseClockBreakDoNotBridgeMissingMotion() {
		val (skel, trackers) = makeFullSkeleton()
		try {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val strap = OnlineTrackerPositionEstimator()
			strap.onMountingOrFullReset(skel)
			val heading = HeadingActuator(strap, seatedDriftEstimator = est)
			val bus = FrontEndSignalBus()
			val posture = PostureAndStandingState()
			val receipt = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			var now = 1_000_000_000L
			fun tick(ms: Long, holdChest: Boolean = false) {
				now += ms * 1_000_000L
				for ((role, tracker) in trackers) {
					if (!holdChest || role != TrackerPosition.CHEST) receipt.setLong(tracker, now)
				}
				bus.updateFromSkeleton(skel, now)
				heading.ingestPreHeadingFromSkeleton(skel, now, bus, posture)
			}
			repeat(113) { tick(40) }
			assertEquals(111, est.debugBlkFreshCount(0))
			assertEquals(111, est.debugBlkFreshCount(2))
			// Single delayed 41 ms tick with repeated CHEST receipt (still <= 50 ms bus limit) must NOT credit CHEST fresh.
			tick(41, holdChest = true)
			assertEquals(112, est.debugBlkFreshCount(0))
			assertEquals(111, est.debugBlkFreshCount(2))
			// Extend repeated-receipt outage past BLK_MAX_GAP_BINS (14 bins > 12) to complete the 125-bin block.
			repeat(13) { tick(41, holdChest = true) }
			assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
			assertEquals(0L, est.latestTelemetry.blk5AdmittedCount[2])
			assertEquals(0, est.debugStftCount(2))
			repeat(124) { tick(40) }
			tick(300)
			repeat(3) { tick(40) }
			assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
			repeat(123) { tick(40) }
			assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[0])
			assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2])
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test8_TrackerPacketDropoutUnder80PercentFreshness() {
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val dropSlot = IkDefaults.IMU_CHEST
		val healthySlot = IkDefaults.IMU_L_THIGH
		val driftDeg = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)

		// Warm up 60 s seated (+1 init tick so exact 12 blocks close and next phase starts at bin 0)
		buf.setAllQuat(Quaternion.IDENTITY)
		for (i in 0 until (60 * 25 + 1)) {
			for (k in intArrayOf(dropSlot, healthySlot)) {
				driftDeg[k] += (5.0 / 60.0) * dt
				buf.setSlotQuat(k, yawQuat(driftDeg[k]))
			}
			buf.accNorm.fill(0.0)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}

		val blkDropBefore = est.getTelemetry().blk5AdmittedCount[dropSlot]
		val blkHealthyBefore = est.getTelemetry().blk5AdmittedCount[healthySlot]
		val bPcbBefore = est.getEstimatedBpcb(dropSlot)

		// 5 s block (125 ticks): drop 44 packets on dropSlot (81/125 = 0.648 < 0.80) with fake +12 dpm drift
		for (i in 0 until 125) {
			val isDropped = i in 40 until 84 // 44 dropped -> contiguous 1.76 s outage
			val thetaBeforeTick = est.getThetaPredDeg(dropSlot)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				val rate = when (k) {
					dropSlot -> 12.0
					healthySlot -> 5.0
					else -> 0.0
				}
				if (rate != 0.0) {
					driftDeg[k] += (rate / 60.0) * dt
					buf.setSlotQuat(k, yawQuat(driftDeg[k]))
				}
				buf.fresh[k] = !(k == dropSlot && isDropped)
			}
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
			if (isDropped) {
				assertEquals(thetaBeforeTick, est.getThetaPredDeg(dropSlot), 0.0, "Stale tick must freeze thetaPredDeg")
				assertEquals(0.0, buf.deltaApplied[dropSlot], 0.0, "Stale tick must output 0 deltaApplied")
			}
		}

		val telAfterDrop = est.getTelemetry()
		assertEquals(blkDropBefore, telAfterDrop.blk5AdmittedCount[dropSlot], "65% fresh block must NOT admit")
		assertEquals(blkHealthyBefore + 1L, telAfterDrop.blk5AdmittedCount[healthySlot], "100% fresh healthy slot must admit")

		// Verify recovery tick caused no SO(3) jump into b_pcb
		val bPcbAfter = est.getEstimatedBpcb(dropSlot)
		assertEquals(bPcbBefore[1], bPcbAfter[1], 0.05, "Recovery after dropout must not jump b_pcb")
	}

	@Test
	fun test9_PauseTrackingLifecycle() {
		val (skel, tMap) = makeFullSkeleton()
		try {
			val headT = tMap[TrackerPosition.HEAD]!!
			val bodyTrackers = arrayOf(
				tMap[TrackerPosition.HIP]!!,
				tMap[TrackerPosition.WAIST]!!,
				tMap[TrackerPosition.CHEST]!!,
				tMap[TrackerPosition.LEFT_UPPER_LEG]!!,
				tMap[TrackerPosition.RIGHT_UPPER_LEG]!!,
				tMap[TrackerPosition.LEFT_LOWER_LEG]!!,
				tMap[TrackerPosition.RIGHT_LOWER_LEG]!!,
				tMap[TrackerPosition.LEFT_UPPER_ARM]!!,
				tMap[TrackerPosition.RIGHT_UPPER_ARM]!!,
			)
			val bus = FrontEndSignalBus()
			val posture = PostureAndStandingState()
			val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset() }
			val chipEstimator = SeatedLyingDriftEstimator()
			val ah = HeadingActuator(otpe, seatedDriftEstimator = chipEstimator)
			val dt = 0.04
			val dtNs = 40_000_000L
			var nowNs = 1_000_000_000L
			val qSitThigh = eulerQuatDeg(-88.0, 0.0, 0.0)
			val pHmd = Vector3(0f, 1.05f, 0f)
			val driftDeg = DoubleArray(9)

			val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			fun stepOneSeated(driftRateDpm: Double) {
				nowNs += dtNs
				driftDeg[2] += (driftRateDpm / 60.0) * dt
				headT.position = pHmd
				headT.setRotation(Quaternion.IDENTITY)
				lastTickField.setLong(headT, nowNs - 500_000_000L)
				for (k in 0 until 9) {
					val q = when (k) {
						2 -> yawQuat(driftDeg[2])
						3, 4 -> qSitThigh
						else -> Quaternion.IDENTITY
					}
					bodyTrackers[k].setRotation(q)
					bodyTrackers[k].setAcceleration(Vector3.NULL)
					bodyTrackers[k].dataTick()
					lastTickField.setLong(bodyTrackers[k], nowNs)
				}
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
			}

			// Pre-train +4.5 dpm seated + enter inSeatedMode + run 20 s + 60 ticks into partial block
			chipEstimator.onFullReset()
			val initSteps = 60 * 25 + 60
			for (i in 0 until initSteps) stepOneSeated(4.5)

			val blkBeforePause = chipEstimator.getTelemetry().blk5AdmittedCount[2]
			val vetoBeforePause = chipEstimator.getTelemetry().stftVetoCount[2]
			val appliedBeforePause = ah.getAppliedYawDeg(2)
			val seatedAppliedBefore = chipEstimator.getTelemetry().appliedSeatedDeg[2]
			val thetaPredBeforePause = chipEstimator.getThetaPredDeg(2)
			val bPcbBeforePause = chipEstimator.getEstimatedBpcb(2)
			assertTrue(blkBeforePause >= 10L)
			assertTrue(abs(bPcbBeforePause[1] - 4.5) < 0.8)

			// Pause tracking mid-sit and feed rotations/drift for 10 s
			ah.onPauseTrackingChanged(true)
			for (i in 0 until (10 * 25)) stepOneSeated(15.0)
			ah.runFastObserverCycleOnce(true)

			val telPaused = chipEstimator.getTelemetry()
			assertEquals(blkBeforePause, telPaused.blk5AdmittedCount[2], "blk5AdmittedCount must freeze while paused")
			assertEquals(vetoBeforePause, telPaused.stftVetoCount[2], "stftVetoCount must freeze while paused")
			assertEquals(appliedBeforePause, ah.getAppliedYawDeg(2), 0.0, "appliedYawDeg must freeze while paused")
			assertEquals(seatedAppliedBefore, telPaused.appliedSeatedDeg[2], 0.0, "appliedSeatedDeg must freeze while paused")
			assertEquals(thetaPredBeforePause, chipEstimator.getThetaPredDeg(2), 0.0, "thetaPredDeg must freeze while paused")

			// Jump orientation by +25 deg before unpausing -> partial block must reset cleanly without SO(3) spike
			driftDeg[2] += 25.0
			ah.onPauseTrackingChanged(false)

			assertEquals(appliedBeforePause, ah.getAppliedYawDeg(2), 0.0)
			assertEquals(bPcbBeforePause[1], chipEstimator.getEstimatedBpcb(2)[1], 1e-9)

			// Feed 70 ticks (70 + 60 = 130 > 125 if partial block hadn't been cleared!)
			for (i in 0 until 70) stepOneSeated(4.5)
			assertEquals(
				blkBeforePause,
				chipEstimator.getTelemetry().blk5AdmittedCount[2],
				"Partial pre-pause block must reset cleanly on unpause",
			)

			// On Stage 2's synchronized grid, 60 more ticks (70 + 60 = 130 >= 125) completes one clean 5 s block.
			repeat(60) { stepOneSeated(4.5) }
			assertEquals(blkBeforePause + 1L, chipEstimator.getTelemetry().blk5AdmittedCount[2])
			assertEquals(bPcbBeforePause[1], chipEstimator.getEstimatedBpcb(2)[1], 0.15)
			ah.shutdown()
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test10_ResetLifecycleYawMountingVsFullReset() {
		val (skel, tMap) = makeFullSkeleton()
		try {
			val headT = tMap[TrackerPosition.HEAD]!!
			val bodyTrackers = arrayOf(
				tMap[TrackerPosition.HIP]!!,
				tMap[TrackerPosition.WAIST]!!,
				tMap[TrackerPosition.CHEST]!!,
				tMap[TrackerPosition.LEFT_UPPER_LEG]!!,
				tMap[TrackerPosition.RIGHT_UPPER_LEG]!!,
				tMap[TrackerPosition.LEFT_LOWER_LEG]!!,
				tMap[TrackerPosition.RIGHT_LOWER_LEG]!!,
				tMap[TrackerPosition.LEFT_UPPER_ARM]!!,
				tMap[TrackerPosition.RIGHT_UPPER_ARM]!!,
			)
			val bus = FrontEndSignalBus()
			val posture = PostureAndStandingState()
			val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset() }
			val chipEstimator = SeatedLyingDriftEstimator()
			val ah = HeadingActuator(otpe, seatedDriftEstimator = chipEstimator)
			val dt = 0.04
			val dtNs = 40_000_000L
			var nowNs = 1_000_000_000L
			val qSitThigh = eulerQuatDeg(-88.0, 0.0, 0.0)
			val pHmd = Vector3(0f, 1.05f, 0f)
			var driftDeg = 0.0

			val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			fun stepSeated(durationS: Double) {
				val n = (durationS / dt).toInt()
				for (i in 0 until n) {
					nowNs += dtNs
					driftDeg += (4.5 / 60.0) * dt
					headT.position = pHmd
					headT.setRotation(Quaternion.IDENTITY)
					lastTickField.setLong(headT, nowNs - 500_000_000L)
					for (k in 0 until 9) {
						val q = when (k) {
							2 -> yawQuat(driftDeg)
							3, 4 -> qSitThigh
							else -> Quaternion.IDENTITY
						}
						bodyTrackers[k].setRotation(q)
						bodyTrackers[k].setAcceleration(Vector3.NULL)
						bodyTrackers[k].dataTick()
						lastTickField.setLong(bodyTrackers[k], nowNs)
					}
					bus.updateFromSkeleton(skel, nowNs)
					posture.updateFromSkeleton(skel, nowNs, bus)
					ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
				}
			}

			// Train b_pcb ~ +4.5 dpm and accumulate appliedSeatedDeg
			stepSeated(120.0)
			val bPcbLearned = chipEstimator.getEstimatedBpcb(2)
			assertTrue(abs(bPcbLearned[1] - 4.5) < 0.6, "Expected b_pcb ~ +4.5 dpm, got ${bPcbLearned[1]}")
			assertTrue(chipEstimator.getTelemetry().appliedSeatedDeg[2] < -6.0)
			assertTrue(ah.getAppliedYawDeg(2) < -6.0)

			// 1. onYawReset zeroes appliedYawDeg, appliedSeatedDeg, thetaPredDeg while preserving b_pcb
			ah.onYawReset()
			assertEquals(0.0, ah.getAppliedYawDeg(2), 0.0)
			assertEquals(0.0, chipEstimator.getTelemetry().appliedSeatedDeg[2], 0.0)
			assertEquals(0.0, chipEstimator.getThetaPredDeg(2), 0.0)
			val bPcbAfterYaw = chipEstimator.getEstimatedBpcb(2)
			for (c in 0 until 3) {
				assertEquals(bPcbLearned[c], bPcbAfterYaw[c], 1e-6, "onYawReset altered b_pcb[$c]")
			}

			// Re-accumulate while seated
			stepSeated(60.0)
			assertTrue(chipEstimator.getTelemetry().appliedSeatedDeg[2] < -3.0)
			assertTrue(ah.getAppliedYawDeg(2) < -3.0)

			// 2. onMountingReset zeroes appliedYawDeg, appliedSeatedDeg, thetaPredDeg while preserving b_pcb
			val bPcbPreMount = chipEstimator.getEstimatedBpcb(2)
			ah.onMountingReset()
			assertEquals(0.0, ah.getAppliedYawDeg(2), 0.0)
			assertEquals(0.0, chipEstimator.getTelemetry().appliedSeatedDeg[2], 0.0)
			assertEquals(0.0, chipEstimator.getThetaPredDeg(2), 0.0)
			val bPcbAfterMount = chipEstimator.getEstimatedBpcb(2)
			for (c in 0 until 3) {
				assertEquals(bPcbPreMount[c], bPcbAfterMount[c], 1e-6, "onMountingReset altered b_pcb[$c]")
			}

			// 3. onFullReset wipes b_pcb -> 0.0, learnedAxisCount -> 0, appliedYawDeg -> 0.0
			ah.onFullReset()
			val telFull = chipEstimator.getTelemetry()
			val bPcbAfterFull = chipEstimator.getEstimatedBpcb(2)
			assertEquals(0.0, ah.getAppliedYawDeg(2), 0.0)
			assertEquals(0.0, telFull.appliedSeatedDeg[2], 0.0)
			assertEquals(0.0, chipEstimator.getThetaPredDeg(2), 0.0)
			assertEquals(0, telFull.learnedAxisCount[2])
			for (c in 0 until 3) {
				assertEquals(0.0, bPcbAfterFull[c], 0.0)
			}
			ah.shutdown()
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test11_CoupledSitToStandHandoffInAutoHeadingAndHumanSkeleton() {
		val (skel, tMap) = makeFullSkeleton()
		try {
			val ah = skel.ikHeadingManager.autoHeading
			val chipEstimator = skel.ikHeadingManager.seatedLyingDrift
			val strap = skel.ikHeadingManager.trackerPositionEstimator
			skel.resetTrackersFull("test11")

			val uNominal = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
				DoubleArray(6).also { strap.copyEdgePrior(e, it) }
			}
			val kin = WalkingKinematics(
				uNominal = uNominal,
				headShiftM = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble(),
				neckLengthM = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble(),
			)
			val bodyTrackers = arrayOf(
				tMap[TrackerPosition.HIP]!!,
				tMap[TrackerPosition.WAIST]!!,
				tMap[TrackerPosition.CHEST]!!,
				tMap[TrackerPosition.LEFT_UPPER_LEG]!!,
				tMap[TrackerPosition.RIGHT_UPPER_LEG]!!,
				tMap[TrackerPosition.LEFT_LOWER_LEG]!!,
				tMap[TrackerPosition.RIGHT_LOWER_LEG]!!,
				tMap[TrackerPosition.LEFT_UPPER_ARM]!!,
				tMap[TrackerPosition.RIGHT_UPPER_ARM]!!,
			)
			val headT = tMap[TrackerPosition.HEAD]!!
			val lHandT = tMap[TrackerPosition.LEFT_HAND]!!
			val rHandT = tMap[TrackerPosition.RIGHT_HAND]!!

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
			val expectedBoneLens = FloatArray(bones.size) { bones[it].length }

			// Planted 3D PCB biases:
			// CHEST(2) upright -> +5.0 dpm; R_THIGH(4) +5.0 dpm both upright (y) and 88-deg seated (-z)
			val bPcbTrue = Array(9) { DoubleArray(3) }
			bPcbTrue[2][1] = 5.0
			bPcbTrue[4][1] = 5.0
			bPcbTrue[4][2] = -5.0

			val dt = 0.02 // 50 Hz coupled HumanSkeleton loop
			val dtNs = 20_000_000L
			var nowNs = 1_000_000_000L
			var simT = 0.0
			val driftDeg = DoubleArray(9)
			val prevApplied = DoubleArray(9)
			val gTmp = DoubleArray(3)
			val tickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }

			var maxStepDuringTransition = 0.0
			var minAppliedChest = 0.0
			var minAppliedRThigh = 0.0
			var maxBoneStretchMm = 0.0
			var inferAccum = 0.0

			fun stepCoupled(
				walkBlend: Double,
				sitBlend: Double,
				recordTransitionStats: Boolean,
				driftScale: Double = 1.0,
				exciteBlend: Double = 0.0,
			) {
				simT += dt
				nowNs += dtNs
				kin.sample(simT, walkBlend, sitBlend, exciteBlend)
				for (k in 0 until 9) {
					val qBone = kin.qBones[k]
					IkMath.computeGpcbFromQuat(
						qBone.x.toDouble(),
						qBone.y.toDouble(),
						qBone.z.toDouble(),
						qBone.w.toDouble(),
						gTmp,
					)
					val rateDpm = dot3(gTmp, bPcbTrue[k]) * driftScale
					driftDeg[k] += (rateDpm / 60.0) * dt
					val qDrifted = (yawQuat(driftDeg[k]) * qBone).unit()
					val aW = kin.aWorld[k]
					val aLocal = qBone.inv().sandwich(Vector3(aW[0].toFloat(), aW[1].toFloat(), aW[2].toFloat()))
					bodyTrackers[k].setRotation(qDrifted)
					bodyTrackers[k].setAcceleration(aLocal)
				}
				headT.position = Vector3(kin.pHmd[0].toFloat(), kin.pHmd[1].toFloat(), kin.pHmd[2].toFloat())
				headT.setRotation(kin.qHmd)
				lHandT.position = Vector3(kin.pLHand[0].toFloat(), kin.pLHand[1].toFloat(), kin.pLHand[2].toFloat())
				lHandT.setRotation(kin.qBones[7])
				rHandT.position = Vector3(kin.pRHand[0].toFloat(), kin.pRHand[1].toFloat(), kin.pRHand[2].toFloat())
				rHandT.setRotation(kin.qBones[8])

				for (tr in tMap.values) tickField.setLong(tr, nowNs)
				skel.updatePose(nowNs)

				inferAccum += dt
				if (inferAccum >= 3.5) {
					inferAccum = 0.0
					ah.runFastObserverCycleOnce(true)
				}

				for (b in bones.indices) {
					val errMm = abs((bones[b].getTailPosition() - bones[b].getPosition()).len() - expectedBoneLens[b]).toDouble() * 1000.0
					maxBoneStretchMm = max(maxBoneStretchMm, errMm)
				}

				val appCh = ah.getAppliedYawDeg(2)
				val appRt = ah.getAppliedYawDeg(4)
				if (recordTransitionStats) {
					maxStepDuringTransition = max(maxStepDuringTransition, abs(IkMath.wrapDeg(appCh - prevApplied[2])))
					maxStepDuringTransition = max(maxStepDuringTransition, abs(IkMath.wrapDeg(appRt - prevApplied[4])))
					minAppliedChest = min(minAppliedChest, appCh)
					minAppliedRThigh = min(minAppliedRThigh, appRt)
				}
				prevApplied[2] = appCh
				prevApplied[4] = appRt
			}

			// Establish the heading baseline with ordinary walking before the large
			// three-axis strap calibration swings, which exceed the heading motion band.
			for (i in 0 until (36 * 50)) {
				val swing = if (i < 18 * 50) 0.0 else 1.0
				stepCoupled(walkBlend = 1.0, sitBlend = 0.0, recordTransitionStats = false, driftScale = 0.0, exciteBlend = swing)
			}
			// Phase 1: Stand 28 s + walk 114 s cleanly (+5.0 dpm on CHEST & R_THIGH -> SVF4 & AutoHeading converge ~ -10 deg)
			for (i in 0 until (28 * 50)) {
				stepCoupled(walkBlend = 0.0, sitBlend = 0.0, recordTransitionStats = false, exciteBlend = 0.0)
			}
			for (i in 0 until (111 * 50)) {
				stepCoupled(walkBlend = 1.0, sitBlend = 0.0, recordTransitionStats = false, exciteBlend = 0.0)
			}
			ah.runFastObserverCycleOnce(true)
			for (i in 0 until (3 * 50)) {
				stepCoupled(walkBlend = 1.0, sitBlend = 0.0, recordTransitionStats = false, exciteBlend = 0.0)
			}
			assertTrue(ah.isCalLocked(), "SVF4 baseline failed to lock")
			assertTrue(ah.isSvfBandOk(), "SVF4 band not active after Phase 1 walk")
			val standAppCh = ah.getAppliedYawDeg(2)
			val standAppRt = ah.getAppliedYawDeg(4)
			assertTrue(standAppCh in -12.0..-4.0, "Expected Phase 1 CHEST appliedYaw ~ -7.5 deg, got $standAppCh")
			assertTrue(standAppRt in -12.0..-4.0, "Expected Phase 1 R_THIGH appliedYaw ~ -7.5 deg, got $standAppRt")

			// Phase 2: Smooth 1 s sit-down + 10 min (600 s) sit (+50 deg additional drift -> ~ -57.5 deg)
			for (i in 1..50) {
				val u = i / 50.0
				stepCoupled(walkBlend = 1.0 - u, sitBlend = u, recordTransitionStats = false)
			}
			for (i in 0 until (600 * 50)) {
				stepCoupled(walkBlend = 0.0, sitBlend = 1.0, recordTransitionStats = (i > 150))
			}

			val telSit = chipEstimator.getTelemetry()
			val sitAppCh = ah.getAppliedYawDeg(2)
			val sitAppRt = ah.getAppliedYawDeg(4)
			assertTrue(telSit.seatedPostureActive, "Expected seatedPostureActive == true while sitting")
			assertTrue(telSit.activeSeatedCount >= 2, "Expected >=2 active seated slots, got ${telSit.activeSeatedCount}")
			assertTrue(abs(telSit.estDriftDpm[2] - 5.0) < 1.2, "CHEST estDriftDpm=${telSit.estDriftDpm[2]}")
			assertTrue(abs(telSit.estDriftDpm[4] - 5.0) < 1.2, "R_THIGH estDriftDpm=${telSit.estDriftDpm[4]}")
			assertTrue(telSit.learnedAxisCount[2] >= 1, "CHEST learnedAxisCount=${telSit.learnedAxisCount[2]}")
			assertTrue(telSit.learnedAxisCount[4] >= 1, "R_THIGH learnedAxisCount=${telSit.learnedAxisCount[4]}")
			// Stage 2 single-HOLD-episode safety rail caps seated compensation at 35.0 deg (+ brief pre-sit HOLD)
			assertTrue(telSit.appliedSeatedDeg[2] <= -34.0, "CHEST appliedSeatedDeg=${telSit.appliedSeatedDeg[2]}")
			assertTrue(telSit.appliedSeatedDeg[4] <= -34.0, "R_THIGH appliedSeatedDeg=${telSit.appliedSeatedDeg[4]}")
			assertTrue(sitAppCh in -52.0..-38.0, "Seated CHEST appliedYaw=$sitAppCh (expected ~ -43 deg at 35 deg HOLD rail)")
			assertTrue(sitAppRt in -52.0..-38.0, "Seated R_THIGH appliedYaw=$sitAppRt (expected ~ -43 deg at 35 deg HOLD rail)")
			assertTrue(maxBoneStretchMm < 0.001, "Bone stretch violation: $maxBoneStretchMm mm")

			// Phase 3: Smooth 1 s stand-up + 30 s walk (SVF4 + TinyOri observe -57.5..-60 deg)
			for (i in 1..50) {
				val u = i / 50.0
				stepCoupled(walkBlend = u, sitBlend = 1.0 - u, recordTransitionStats = true)
			}
			for (i in 0 until (30 * 50)) {
				stepCoupled(walkBlend = 1.0, sitBlend = 0.0, recordTransitionStats = true)
			}

			val postStandCh = ah.getAppliedYawDeg(2)
			val postStandRt = ah.getAppliedYawDeg(4)
			assertTrue(
				maxStepDuringTransition <= 0.1,
				"Sit-to-stand step jump detected! max |dApplied| = $maxStepDuringTransition deg (> 0.1 deg)",
			)
			assertTrue(
				minAppliedChest >= -68.0 && postStandCh in -68.0..-50.0,
				"Double-correction or drop on CHEST! min=$minAppliedChest, final=$postStandCh",
			)
			assertTrue(
				minAppliedRThigh >= -68.0 && postStandRt in -68.0..-50.0,
				"Double-correction or drop on R_THIGH! min=$minAppliedRThigh, final=$postStandRt",
			)
			assertTrue(maxBoneStretchMm < 0.001, "Bone stretch violation after stand-up: $maxBoneStretchMm mm")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test12_OptionalRelaxedTorsoSafetyFence() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S

		// 12a. Clean 22 deg torso twist (|CH - HP| = 22 deg <= 25 deg) -> exact 0.000 deg pull
		run {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			val qZero = Quaternion.IDENTITY
			val qTwist22 = yawQuat(22.0)
			for (i in 0 until (35 * 25)) {
				buf.setAllQuat(qZero)
				buf.setSlotQuat(IkDefaults.IMU_CHEST, qTwist22)
				buf.adjUpY[0] = 0.95
				buf.adjUpY[1] = 0.95
				buf.adjUpY[2] = 0.95
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				assertEquals(0.0, buf.deltaApplied[2], 0.0, "22 deg twist must produce 0.000 deg fence pull")
			}
			assertEquals(0.0, est.getTelemetry().appliedSeatedDeg[2], 0.0)
		}

		// 12b. Lying flat (R_hp_y = 0.20 <= 0.35) -> exact 0.000 deg pull even with 35 deg mismatch
		run {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			for (i in 0 until (35 * 25)) {
				buf.setAllQuat(Quaternion.IDENTITY)
				buf.adjUpY[0] = 0.20
				buf.adjUpY[1] = 0.20
				buf.adjUpY[2] = 0.20
				buf.adjYawDeg[2] = 35.0
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				assertEquals(0.0, buf.deltaApplied[2], 0.0, "Lying flat must produce 0.000 deg fence pull")
			}
			assertEquals(0.0, est.getTelemetry().appliedSeatedDeg[2], 0.0)
		}

		// 12c. A fast reclined twist and sustained hold do not establish drift.
		run {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			// Turn 40 degrees in two seconds.
			for (i in 0 until 50) {
				val yawRamp = (i / 49.0) * 40.0
				buf.setAllQuat(Quaternion.IDENTITY)
				buf.setSlotQuat(IkDefaults.IMU_CHEST, yawQuat(yawRamp))
				buf.adjUpY[0] = 0.42
				buf.adjUpY[1] = 0.48
				buf.adjUpY[2] = 0.65
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				assertEquals(0.0, buf.deltaApplied[2], 0.0, "Correction during turn at tick $i")
			}

			for (i in 0 until (50 * 25)) {
				buf.setAllQuat(Quaternion.IDENTITY)
				buf.setSlotQuat(IkDefaults.IMU_CHEST, yawQuat(40.0))
				buf.adjUpY[0] = 0.42
				buf.adjUpY[1] = 0.48
				buf.adjUpY[2] = 0.65
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				assertEquals(0.0, buf.deltaApplied[2], 0.0, "Correction during hold at tick $i")
			}
			assertEquals(0.0, est.getTelemetry().appliedSeatedDeg[2], 0.0)
		}
	}

	@Test
	fun test13_ZeroPerTickHeapAllocationsOnHotPath() {
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking not supported on this JVM")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}

		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		var driftDeg = 0.0
		val dYawPerTick = (5.0 / 60.0) * dt

		// Warm up for 2,000 ticks (16 blk5 evals) so JIT compiles and both telemetry double-buffer slots stabilize
		for (i in 0 until 2000) {
			driftDeg += dYawPerTick
			val h = 0.5 * driftDeg * DEG_TO_RAD
			val qy = sin(h)
			val qw = cos(h)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				buf.rawQx[k] = 0.0
				buf.rawQy[k] = qy
				buf.rawQz[k] = 0.0
				buf.rawQw[k] = qw
				buf.adjYawDeg[k] = driftDeg
				buf.adjUpY[k] = 1.0
				buf.accNorm[k] = 0.0
				buf.fresh[k] = true
			}
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
		}

		val tid = Thread.currentThread().id
		val allocBefore = tmx.getThreadAllocatedBytes(tid)
		for (i in 0 until 10_000) {
			driftDeg += dYawPerTick
			val h = 0.5 * driftDeg * DEG_TO_RAD
			val qy = sin(h)
			val qw = cos(h)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				buf.rawQy[k] = qy
				buf.rawQw[k] = qw
				buf.adjYawDeg[k] = driftDeg
			}
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
		}
		val allocAfter = tmx.getThreadAllocatedBytes(tid)
		val bytesAllocated = allocAfter - allocBefore
		assertEquals(0L, est.debugSlouchVetoCount(IkDefaults.IMU_CHEST), "Steady zero-tilt drift must trigger 0 slouch vetoes")
		assertEquals(0L, bytesAllocated, "Expected 0 bytes allocated inside 10,000 stepTick calls, got $bytesAllocated bytes")
	}

	@Test
	fun test14_ConstantBiasMicroFidgetAdmissionAndSwayRejection() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val estDrift = SeatedLyingDriftEstimator()
		val bufDrift = StepBuffers()
		var cumDriftDeg = 0.0
		// 6 min seated with +4.5 dpm constant bias + gentle 0.35 deg/s postural micro-fidgets on CHEST (peers stationary -> non-swivel)
		bufDrift.setAllQuat(Quaternion.IDENTITY)
		for (i in 0 until (360 * 25)) {
			val t = i * dt
			cumDriftDeg += (4.5 / 60.0) * dt
			val w = 2.0 * PI * 0.22 * t
			val qPose = eulerQuatDeg(0.22 * sin(w), 0.14 * cos(w), 0.18 * sin(w + 0.7))
			val qRaw = (yawQuat(cumDriftDeg) * qPose).unit()
			bufDrift.setSlotQuat(IkDefaults.IMU_CHEST, qRaw)
			bufDrift.accNorm.fill(0.02)
			estDrift.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufDrift.rawQx,
				rawQy = bufDrift.rawQy,
				rawQz = bufDrift.rawQz,
				rawQw = bufDrift.rawQw,
				accNormMps2 = bufDrift.accNorm,
				freshMask = bufDrift.fresh,
				adjYawDeg = bufDrift.adjYawDeg,
				adjUpY = bufDrift.adjUpY,
				curAppliedYawDeg = bufDrift.curApplied,
				outDeltaAppliedDeg = bufDrift.deltaApplied,
			)
			bufDrift.stepHold(estDrift, dt, inHold = true)
		}
		val telDrift = estDrift.getTelemetry()
		assertTrue(
			telDrift.stftVetoCount[2] == 0L,
			"Constant 4.5 dpm bias with micro-fidgets must not be vetoed by STFT (vetos=${telDrift.stftVetoCount[2]})",
		)
		assertTrue(telDrift.blk5AdmittedCount[2] >= 65L, "Expected >=65 admitted blocks, got ${telDrift.blk5AdmittedCount[2]}")
		assertTrue(abs(cumDriftDeg + telDrift.appliedSeatedDeg[2]) < 5.0, "Residual too high: ${cumDriftDeg + telDrift.appliedSeatedDeg[2]}")

		// 2 min torso sway (wxz ~ 1.8 deg/s) at 0 dpm must be rejected by tightened wxzRms gate
		val estSway = SeatedLyingDriftEstimator()
		val bufSway = StepBuffers()
		for (i in 0 until (120 * 25)) {
			val t = i * dt
			val w = 2.0 * PI * 0.25 * t
			val qSway = eulerQuatDeg(1.45 * sin(w), 0.50 * sin(w), 1.05 * cos(w))
			bufSway.setAllQuat(qSway)
			bufSway.accNorm.fill(0.03)
			estSway.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufSway.rawQx,
				rawQy = bufSway.rawQy,
				rawQz = bufSway.rawQz,
				rawQw = bufSway.rawQw,
				accNormMps2 = bufSway.accNorm,
				freshMask = bufSway.fresh,
				adjYawDeg = bufSway.adjYawDeg,
				adjUpY = bufSway.adjUpY,
				curAppliedYawDeg = bufSway.curApplied,
				outDeltaAppliedDeg = bufSway.deltaApplied,
			)
		}
		assertEquals(0L, estSway.getTelemetry().blk5AdmittedCount[2], "1.8 deg/s torso sway must be rejected")

		// Pure walking SVF4 collinearity (blk5 == 0, only walking SVF4 with noisy offset) must suppress false b_pcb leakage
		val estWalk = SeatedLyingDriftEstimator()
		val bufWalk = StepBuffers()
		val svfCor = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val svfMask = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { it == IkDefaults.IMU_L_UA }
		val svfInfo = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 400.0 }
		for (i in 0 until (300 * 25)) {
			bufWalk.setAllQuat(Quaternion.IDENTITY)
			bufWalk.accNorm.fill(1.6)
			estWalk.stepTick(
				dtS = dt,
				seatedPosture = false,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufWalk.rawQx,
				rawQy = bufWalk.rawQy,
				rawQz = bufWalk.rawQz,
				rawQw = bufWalk.rawQw,
				accNormMps2 = bufWalk.accNorm,
				freshMask = bufWalk.fresh,
				adjYawDeg = bufWalk.adjYawDeg,
				adjUpY = bufWalk.adjUpY,
				curAppliedYawDeg = bufWalk.curApplied,
				outDeltaAppliedDeg = bufWalk.deltaApplied,
			)
			if ((i + 1) % 200 == 0) {
				svfCor[IkDefaults.IMU_L_UA] = -(i * dt / 60.0) * 5.0
				estWalk.feedSvfAnchors(
					svfCorObsDeg = svfCor,
					svfMaskObs = svfMask,
					svfNodeInfo = svfInfo,
					svfChInfo = 400.0,
					minEdgeInfo = IkDefaults.MIN_EDGE_INFO,
					dropWaist = false,
					dropLeftArm = false,
					dropRightArm = false,
				)
			}
		}
		assertTrue(
			abs(estWalk.getTelemetry().estDriftDpm[IkDefaults.IMU_L_UA]) < 2.0,
			"Collinear walk-only SVF4 leaked into estDriftDpm=${estWalk.getTelemetry().estDriftDpm[IkDefaults.IMU_L_UA]}",
		)

		// Active upper-arm motion after brief rest (< MIN_BLK5_ARM = 4 blocks) must not extrapolate static bias
		val estArm = SeatedLyingDriftEstimator()
		val bufArm = StepBuffers()
		bufArm.setAllQuat(Quaternion.IDENTITY)
		var armYaw = 0.0
		for (i in 0 until (15 * 25)) {
			armYaw += (4.5 / 60.0) * dt
			bufArm.setSlotQuat(IkDefaults.IMU_L_UA, yawQuat(armYaw))
			bufArm.accNorm.fill(0.02)
			estArm.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufArm.rawQx,
				rawQy = bufArm.rawQy,
				rawQz = bufArm.rawQz,
				rawQw = bufArm.rawQw,
				accNormMps2 = bufArm.accNorm,
				freshMask = bufArm.fresh,
				adjYawDeg = bufArm.adjYawDeg,
				adjUpY = bufArm.adjUpY,
				curAppliedYawDeg = bufArm.curApplied,
				outDeltaAppliedDeg = bufArm.deltaApplied,
			)
			bufArm.stepHold(estArm, dt, inHold = true)
		}
		for (i in 0 until (300 * 25)) {
			val t = i * dt
			bufArm.setAllQuat(Quaternion.IDENTITY)
			bufArm.setSlotQuat(IkDefaults.IMU_L_UA, eulerQuatDeg(25.0 * sin(2.0 * PI * 0.4 * t), 0.0, 0.0))
			bufArm.accNorm.fill(0.02)
			estArm.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufArm.rawQx,
				rawQy = bufArm.rawQy,
				rawQz = bufArm.rawQz,
				rawQw = bufArm.rawQw,
				accNormMps2 = bufArm.accNorm,
				freshMask = bufArm.fresh,
				adjYawDeg = bufArm.adjYawDeg,
				adjUpY = bufArm.adjUpY,
				curAppliedYawDeg = bufArm.curApplied,
				outDeltaAppliedDeg = bufArm.deltaApplied,
			)
			bufArm.stepHold(estArm, dt, inHold = true)
		}
		assertEquals(0.0, estArm.getTelemetry().appliedSeatedDeg[IkDefaults.IMU_L_UA], 1e-9)

		// Locked arm (10 >= 8 blocks) must continue through calm >30 s fidgets (< 10 deg/s)
		// while gating active sustained arm waving (> 10 deg/s for > 20 s) well below un-gated drift.
		val estArmGated = SeatedLyingDriftEstimator()
		val bufArmGated = StepBuffers()
		bufArmGated.setAllQuat(Quaternion.IDENTITY)
		var gatedYaw = 0.0
		for (i in 0 until (50 * 25)) {
			gatedYaw += (4.5 / 60.0) * dt
			bufArmGated.setSlotQuat(IkDefaults.IMU_L_UA, yawQuat(gatedYaw))
			bufArmGated.accNorm.fill(0.02)
			estArmGated.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufArmGated.rawQx,
				rawQy = bufArmGated.rawQy,
				rawQz = bufArmGated.rawQz,
				rawQw = bufArmGated.rawQw,
				accNormMps2 = bufArmGated.accNorm,
				freshMask = bufArmGated.fresh,
				adjYawDeg = bufArmGated.adjYawDeg,
				adjUpY = bufArmGated.adjUpY,
				curAppliedYawDeg = bufArmGated.curApplied,
				outDeltaAppliedDeg = bufArmGated.deltaApplied,
			)
			bufArmGated.stepHold(estArmGated, dt, inHold = true)
		}
		assertTrue(estArmGated.getTelemetry().blk5AdmittedCount[IkDefaults.IMU_L_UA] >= 8L)
		val afterCalmLock = estArmGated.getTelemetry().appliedSeatedDeg[IkDefaults.IMU_L_UA]
		for (i in 0 until (45 * 25)) {
			val t = i * dt
			gatedYaw += (4.5 / 60.0) * dt
			val qFidget = (yawQuat(gatedYaw) * eulerQuatDeg(2.0 * sin(2.0 * PI * 0.28 * t), 0.0, 0.0)).unit()
			bufArmGated.setSlotQuat(IkDefaults.IMU_L_UA, qFidget)
			bufArmGated.accNorm.fill(0.03)
			estArmGated.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufArmGated.rawQx,
				rawQy = bufArmGated.rawQy,
				rawQz = bufArmGated.rawQz,
				rawQw = bufArmGated.rawQw,
				accNormMps2 = bufArmGated.accNorm,
				freshMask = bufArmGated.fresh,
				adjYawDeg = bufArmGated.adjYawDeg,
				adjUpY = bufArmGated.adjUpY,
				curAppliedYawDeg = bufArmGated.curApplied,
				outDeltaAppliedDeg = bufArmGated.deltaApplied,
			)
			bufArmGated.stepHold(estArmGated, dt, inHold = true)
		}
		val calmGapComp = abs(estArmGated.getTelemetry().appliedSeatedDeg[IkDefaults.IMU_L_UA] - afterCalmLock)
		assertTrue(calmGapComp > 2.5, "Calm >30 s arm gap should continue compensating (got $calmGapComp deg)")

		val beforeWave = estArmGated.getTelemetry().appliedSeatedDeg[IkDefaults.IMU_L_UA]
		for (i in 0 until (300 * 25)) {
			val t = i * dt
			bufArmGated.setAllQuat(Quaternion.IDENTITY)
			bufArmGated.setSlotQuat(IkDefaults.IMU_L_UA, eulerQuatDeg(25.0 * sin(2.0 * PI * 0.4 * t), 0.0, 0.0))
			bufArmGated.accNorm.fill(0.02)
			estArmGated.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufArmGated.rawQx,
				rawQy = bufArmGated.rawQy,
				rawQz = bufArmGated.rawQz,
				rawQw = bufArmGated.rawQw,
				accNormMps2 = bufArmGated.accNorm,
				freshMask = bufArmGated.fresh,
				adjYawDeg = bufArmGated.adjYawDeg,
				adjUpY = bufArmGated.adjUpY,
				curAppliedYawDeg = bufArmGated.curApplied,
				outDeltaAppliedDeg = bufArmGated.deltaApplied,
			)
			bufArmGated.stepHold(estArmGated, dt, inHold = true)
		}
		val waveExtrap = abs(estArmGated.getTelemetry().appliedSeatedDeg[IkDefaults.IMU_L_UA] - beforeWave)
		assertTrue(waveExtrap < 2.5, "Active 300 s arm waving extrapolated $waveExtrap deg >= 2.5 deg")
	}

	@Test
	fun test15_StaggeredBlk5PhaseAvoidsMultiSlotSpikeAndPreservesParity() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val nTicks = 600 * 25 // 10 min @ 25 Hz
		val estSync = SeatedLyingDriftEstimator(staggerBlocks = false)
		val estStagger = SeatedLyingDriftEstimator(staggerBlocks = true)
		val bufSync = StepBuffers()
		val bufStagger = StepBuffers()

		var maxSyncSameTick = 0
		var maxStaggerSameTick = 0
		var prevSyncBlk = LongArray(SeatedLyingDriftEstimator.NUM_IMUS)
		var prevStaggerBlk = LongArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val driftDeg = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)

		for (i in 0 until nTicks) {
			val t = i * dt
			val w = 2.0 * PI * 0.25 * t
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				val sgn = if (k % 2 == 0) 1.0 else -1.0
				driftDeg[k] += sgn * (4.5 / 60.0) * dt
				val wk = w + k * 0.71
				val qPose = eulerQuatDeg(0.40 * sin(wk), 0.20 * cos(wk), 0.30 * sin(wk + 0.5))
				val qRaw = (yawQuat(driftDeg[k]) * qPose).unit()
				bufSync.setSlotQuat(k, qRaw)
				bufStagger.setSlotQuat(k, qRaw)
			}
			bufSync.accNorm.fill(0.02)
			bufStagger.accNorm.fill(0.02)

			estSync.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufSync.rawQx,
				rawQy = bufSync.rawQy,
				rawQz = bufSync.rawQz,
				rawQw = bufSync.rawQw,
				accNormMps2 = bufSync.accNorm,
				freshMask = bufSync.fresh,
				adjYawDeg = bufSync.adjYawDeg,
				adjUpY = bufSync.adjUpY,
				curAppliedYawDeg = bufSync.curApplied,
				outDeltaAppliedDeg = bufSync.deltaApplied,
			)
			bufSync.stepHold(estSync, dt, inHold = true)
			estStagger.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufStagger.rawQx,
				rawQy = bufStagger.rawQy,
				rawQz = bufStagger.rawQz,
				rawQw = bufStagger.rawQw,
				accNormMps2 = bufStagger.accNorm,
				freshMask = bufStagger.fresh,
				adjYawDeg = bufStagger.adjYawDeg,
				adjUpY = bufStagger.adjUpY,
				curAppliedYawDeg = bufStagger.curApplied,
				outDeltaAppliedDeg = bufStagger.deltaApplied,
			)
			bufStagger.stepHold(estStagger, dt, inHold = true)

			val curSyncBlk = estSync.latestTelemetry.blk5AdmittedCount
			val curStaggerBlk = estStagger.latestTelemetry.blk5AdmittedCount
			var syncCompleted = 0
			var staggerCompleted = 0
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				if (curSyncBlk[k] > prevSyncBlk[k]) syncCompleted++
				if (curStaggerBlk[k] > prevStaggerBlk[k]) staggerCompleted++
			}
			maxSyncSameTick = max(maxSyncSameTick, syncCompleted)
			maxStaggerSameTick = max(maxStaggerSameTick, staggerCompleted)
			if (syncCompleted > 0) prevSyncBlk = curSyncBlk.copyOf()
			if (staggerCompleted > 0) prevStaggerBlk = curStaggerBlk.copyOf()
		}

		// Stage 2 strictly synchronizes all 9 slots (0.000 s peer skew) regardless of legacy staggerBlocks flag.
		assertTrue(maxSyncSameTick >= 2, "Synchronized Stage 2 estimator completes multiple slots simultaneously (got $maxSyncSameTick)")
		assertEquals(maxSyncSameTick, maxStaggerSameTick, "Legacy staggerBlocks constructor arg stays bit-exact synchronized")

		val telSync = estSync.getTelemetry()
		val telStagger = estStagger.getTelemetry()
		for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
			val sgn = if (k % 2 == 0) 1.0 else -1.0
			assertTrue(telStagger.blk5AdmittedCount[k] >= 25L, "Slot $k admitted=${telStagger.blk5AdmittedCount[k]}")
			assertTrue(sgn * telSync.appliedSeatedDeg[k] <= -33.0, "Slot $k sync applied=${telSync.appliedSeatedDeg[k]} deg")
			assertEquals(
				telSync.appliedSeatedDeg[k],
				telStagger.appliedSeatedDeg[k],
				1e-12,
				"Synchronized constructor parity diverged on slot $k",
			)
		}
	}

	@Test
	fun test16_LowDriftSkipsStftAndZeroQuatAndNaNGuardsAndCalPauseSilence() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S

		// 1. Low-drift (|wyBlkMean| <= 2.0 dpm) skips STFT even when 60 s STFT ring holds prior slow-turn energy
		val estSkip = SeatedLyingDriftEstimator()
		val bufSkip = StepBuffers()
		bufSkip.setAllQuat(Quaternion.IDENTITY)
		var yawDeg = 0.0
		for (i in 0 until (55 * 25)) {
			val rateDpm = 16.0 * (1.0 - i.toDouble() / (55 * 25))
			yawDeg += (rateDpm / 60.0) * dt
			bufSkip.setSlotQuat(IkDefaults.IMU_CHEST, yawQuat(yawDeg))
			bufSkip.accNorm.fill(0.01)
			estSkip.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufSkip.rawQx,
				rawQy = bufSkip.rawQy,
				rawQz = bufSkip.rawQz,
				rawQw = bufSkip.rawQw,
				accNormMps2 = bufSkip.accNorm,
				freshMask = bufSkip.fresh,
				adjYawDeg = bufSkip.adjYawDeg,
				adjUpY = bufSkip.adjUpY,
				curAppliedYawDeg = bufSkip.curApplied,
				outDeltaAppliedDeg = bufSkip.deltaApplied,
			)
		}
		val vetoBefore = estSkip.getTelemetry().stftVetoCount[2]
		val blkBefore = estSkip.getTelemetry().blk5AdmittedCount[2]
		for (i in 0 until 125) {
			yawDeg += (1.2 / 60.0) * dt
			val qPose = eulerQuatDeg(0.25 * sin(2.0 * PI * 0.25 * (i * dt)), 0.0, 0.0)
			bufSkip.setSlotQuat(IkDefaults.IMU_CHEST, (yawQuat(yawDeg) * qPose).unit())
			bufSkip.accNorm.fill(0.01)
			estSkip.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufSkip.rawQx,
				rawQy = bufSkip.rawQy,
				rawQz = bufSkip.rawQz,
				rawQw = bufSkip.rawQw,
				accNormMps2 = bufSkip.accNorm,
				freshMask = bufSkip.fresh,
				adjYawDeg = bufSkip.adjYawDeg,
				adjUpY = bufSkip.adjUpY,
				curAppliedYawDeg = bufSkip.curApplied,
				outDeltaAppliedDeg = bufSkip.deltaApplied,
			)
		}
		val telAfterLowDrift = estSkip.getTelemetry()
		assertEquals(blkBefore + 1L, telAfterLowDrift.blk5AdmittedCount[2], "Calm +1.2 dpm block should be admitted cleanly")
		assertEquals(vetoBefore, telAfterLowDrift.stftVetoCount[2], "Low-drift |wy| <= 2.0 dpm must skip STFT check")

		// 2. feedSvfAnchors NaN guard (no-op) + 3. Zero/NaN quaternion rejection without corrupting learned state
		val estGuard = SeatedLyingDriftEstimator()
		val bufGuard = StepBuffers()
		bufGuard.setAllQuat(Quaternion.IDENTITY)
		var gYaw = 0.0
		for (i in 0 until (60 * 25)) {
			gYaw += (4.5 / 60.0) * dt
			bufGuard.setSlotQuat(IkDefaults.IMU_CHEST, yawQuat(gYaw))
			bufGuard.accNorm.fill(0.01)
			estGuard.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufGuard.rawQx,
				rawQy = bufGuard.rawQy,
				rawQz = bufGuard.rawQz,
				rawQw = bufGuard.rawQw,
				accNormMps2 = bufGuard.accNorm,
				freshMask = bufGuard.fresh,
				adjYawDeg = bufGuard.adjYawDeg,
				adjUpY = bufGuard.adjUpY,
				curAppliedYawDeg = bufGuard.curApplied,
				outDeltaAppliedDeg = bufGuard.deltaApplied,
			)
			bufGuard.stepHold(estGuard, dt, inHold = true)
		}
		val telLearned = estGuard.getTelemetry()

		val svfCor = DoubleArray(9) { -3.0 }
		svfCor[IkDefaults.IMU_L_THIGH] = Double.POSITIVE_INFINITY
		val svfMask = BooleanArray(9) { true }
		val svfInfo = DoubleArray(9) { 400.0 }
		svfInfo[IkDefaults.IMU_CHEST] = Double.NaN
		estGuard.feedSvfAnchors(
			svfCorObsDeg = svfCor,
			svfMaskObs = svfMask,
			svfNodeInfo = svfInfo,
			svfChInfo = 400.0,
			minEdgeInfo = IkDefaults.MIN_EDGE_INFO,
			dropWaist = false,
			dropLeftArm = false,
			dropRightArm = false,
		)
		val telSvf = estGuard.getTelemetry()
		assertEquals(0L, telSvf.svfAnchorCount[IkDefaults.IMU_HIP])
		assertEquals(0L, telSvf.svfAnchorCount[IkDefaults.IMU_CHEST], "NaN svfNodeInfo on CHEST must be rejected")
		assertEquals(0L, telSvf.svfAnchorCount[IkDefaults.IMU_L_THIGH], "Infinite svfCorObsDeg on L_THIGH must be rejected")
		for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
			assertTrue(telSvf.estDriftDpm[k].isFinite(), "estDriftDpm[$k] became non-finite")
			assertTrue(telSvf.bPcbNormDpm[k].isFinite(), "bPcbNormDpm[$k] became non-finite")
			assertTrue(telSvf.bWalkDpm[k].isFinite(), "bWalkDpm[$k] became non-finite")
		}

		// Inject 250 ticks of (0,0,0,0) quaternion on CHEST and NaN quaternion on L_THIGH
		for (i in 0 until 250) {
			bufGuard.setAllQuat(yawQuat(gYaw))
			bufGuard.rawQx[IkDefaults.IMU_CHEST] = 0.0
			bufGuard.rawQy[IkDefaults.IMU_CHEST] = 0.0
			bufGuard.rawQz[IkDefaults.IMU_CHEST] = 0.0
			bufGuard.rawQw[IkDefaults.IMU_CHEST] = 0.0
			bufGuard.rawQx[IkDefaults.IMU_L_THIGH] = Double.NaN
			bufGuard.fresh[IkDefaults.IMU_CHEST] = true
			bufGuard.fresh[IkDefaults.IMU_L_THIGH] = true
			estGuard.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufGuard.rawQx,
				rawQy = bufGuard.rawQy,
				rawQz = bufGuard.rawQz,
				rawQw = bufGuard.rawQw,
				accNormMps2 = bufGuard.accNorm,
				freshMask = bufGuard.fresh,
				adjYawDeg = bufGuard.adjYawDeg,
				adjUpY = bufGuard.adjUpY,
				curAppliedYawDeg = bufGuard.curApplied,
				outDeltaAppliedDeg = bufGuard.deltaApplied,
			)
		}
		val telAfterBadQuat = estGuard.getTelemetry()
		assertEquals(0.0, telAfterBadQuat.estDriftDpm[IkDefaults.IMU_CHEST], 0.0, "Zero quaternion must mark slot non-fresh")
		assertEquals(0.0, telAfterBadQuat.estDriftDpm[IkDefaults.IMU_L_THIGH], 0.0, "NaN quaternion must mark slot non-fresh")
		assertEquals(
			telLearned.appliedSeatedDeg[IkDefaults.IMU_CHEST],
			telAfterBadQuat.appliedSeatedDeg[IkDefaults.IMU_CHEST],
			0.0,
			"Zero quaternion must not mutate appliedSeatedDeg",
		)
		for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
			assertTrue(telAfterBadQuat.bPcbNormDpm[k].isFinite())
		}

		// 4. pausedForCalibration = true while seated must report seatedPostureActive == false without per-tick alloc churn
		assertTrue(estGuard.latestTelemetry.seatedPostureActive)
		estGuard.setPausedForCalibration(true)
		assertFalse(estGuard.latestTelemetry.seatedPostureActive)
		assertFalse(estGuard.getTelemetry().seatedPostureActive)
		bufGuard.setAllQuat(Quaternion.IDENTITY)
		for (i in 0 until 20) {
			estGuard.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufGuard.rawQx,
				rawQy = bufGuard.rawQy,
				rawQz = bufGuard.rawQz,
				rawQw = bufGuard.rawQw,
				accNormMps2 = bufGuard.accNorm,
				freshMask = bufGuard.fresh,
				adjYawDeg = bufGuard.adjYawDeg,
				adjUpY = bufGuard.adjUpY,
				curAppliedYawDeg = bufGuard.curApplied,
				outDeltaAppliedDeg = bufGuard.deltaApplied,
			)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				assertEquals(0.0, bufGuard.deltaApplied[k], 0.0)
			}
		}
		assertFalse(estGuard.latestTelemetry.seatedPostureActive)
		assertFalse(estGuard.getTelemetry().seatedPostureActive)

		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported) {
			if (!tmx.isThreadAllocatedMemoryEnabled) tmx.isThreadAllocatedMemoryEnabled = true
			val tid = Thread.currentThread().id
			val a0 = tmx.getThreadAllocatedBytes(tid)
			for (i in 0 until 200) {
				estGuard.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = bufGuard.rawQx,
					rawQy = bufGuard.rawQy,
					rawQz = bufGuard.rawQz,
					rawQw = bufGuard.rawQw,
					accNormMps2 = bufGuard.accNorm,
					freshMask = bufGuard.fresh,
					adjYawDeg = bufGuard.adjYawDeg,
					adjUpY = bufGuard.adjUpY,
					curAppliedYawDeg = bufGuard.curApplied,
					outDeltaAppliedDeg = bufGuard.deltaApplied,
				)
			}
			val a1 = tmx.getThreadAllocatedBytes(tid)
			assertEquals(0L, a1 - a0, "Paused calibration while seated must allocate 0 bytes/tick")
		}
	}

	@Test
	fun testVerticalYawDegFromMat3FrobeniusSingularityReturnsZero() {
		// Exact / near-180-deg roll/pitch flips with negative c = r00 + r22 <= -0.0 yield +-180 deg without the 1e-12 guard.
		val flipNegZero = doubleArrayOf(-0.0, 0.0, -0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -0.0)
		val flipNearPiNegC = doubleArrayOf(1.0 - 1e-13, 0.0, -0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
		val flipPitchNearPi = doubleArrayOf(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0 - 1e-13)
		assertEquals(0, java.lang.Double.compare(0.0, IkMath.verticalYawDegFromMat3(flipNegZero)))
		assertEquals(0, java.lang.Double.compare(0.0, IkMath.verticalYawDegFromMat3(flipNearPiNegC)))
		assertEquals(0, java.lang.Double.compare(0.0, IkMath.verticalYawDegFromMat3(flipPitchNearPi)))
		val rotY30 = doubleArrayOf(cos(30.0 * DEG_TO_RAD), 0.0, sin(30.0 * DEG_TO_RAD), 0.0, 1.0, 0.0, -sin(30.0 * DEG_TO_RAD), 0.0, cos(30.0 * DEG_TO_RAD))
		assertEquals(30.0, IkMath.verticalYawDegFromMat3(rotY30), 1e-9)
	}

	/**
	 * Invariant: Active arm angular swinging (> 10 deg/s for > 20 s) with untrusted NaN
	 * acceleration must still accumulate highMotionSinceBlk5S from quaternion deltas and
	 * cut off seated extrapolation without admitting quiet blocks, and an unsupported delayed
	 * tick (dt > 40 ms with zero spanning slots) must reset the grid with 0.0 deg ghost step.
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MB RAM).
	 */
	@Test
	fun testArmHighMotionCutoffWorksWithUntrustedNanAccel() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val arm = IkDefaults.IMU_L_UA
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		var yawDeg = 0.0

		// Phase 1: Learn static bias calmly for 55 s seated (+1 init tick so Phase 2 starts cleanly on bin 0).
		buf.setAllQuat(Quaternion.IDENTITY)
		for (i in 0 until (55 * 25 + 1)) {
			yawDeg += (4.5 / 60.0) * dt
			buf.setSlotQuat(arm, yawQuat(yawDeg))
			buf.accNorm.fill(0.02)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}
		val telLearned = est.getTelemetry()
		assertTrue(telLearned.blk5AdmittedCount[arm] >= 8L, "Expected >= 8 calm arm blocks, got ${telLearned.blk5AdmittedCount[arm]}")
		assertTrue(telLearned.estDriftDpm[arm] > 3.0, "Expected learned arm drift > 3.0 dpm, got ${telLearned.estDriftDpm[arm]}")

		// Phase 2: Swing L_UA actively (> 10 deg/s) while its accelerometer is untrusted (NaN).
		val blkBeforeSwing = telLearned.blk5AdmittedCount[arm]
		val appliedBeforeSwing = telLearned.appliedSeatedDeg[arm]
		for (i in 0 until (60 * 25)) {
			val t = i * dt
			buf.setAllQuat(Quaternion.IDENTITY)
			buf.setSlotQuat(arm, eulerQuatDeg(25.0 * sin(2.0 * PI * 0.4 * t), 0.0, 0.0))
			buf.accNorm.fill(0.02)
			buf.accNorm[arm] = Double.NaN
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
			if (i >= 30 * 25) {
				assertEquals(
					0.0,
					buf.deltaApplied[arm],
					0.0,
					"Active arm swing with NaN accel must cut off seated extrapolation after 20 s (tick $i)",
				)
			}
		}
		val telAfterSwing = est.getTelemetry()
		assertEquals(blkBeforeSwing, telAfterSwing.blk5AdmittedCount[arm], "Untrusted NaN accel must never admit a quiet blk5 block")
		val swingExtrap = abs(telAfterSwing.appliedSeatedDeg[arm] - appliedBeforeSwing)
		assertTrue(swingExtrap < 2.5, "Active 60 s NaN-accel arm swing extrapolated $swingExtrap deg >= 2.5 deg")

		// Phase 3: Unsupported delayed tick (dt > 40 ms, zero spanning slots) must not emit a ghost seated step.
		val estDelay = SeatedLyingDriftEstimator()
		val bufDelay = StepBuffers()
		bufDelay.setAllQuat(Quaternion.IDENTITY)
		val chest = IkDefaults.IMU_CHEST
		var delayYaw = 0.0
		for (i in 0 until (55 * 25)) {
			delayYaw += (4.5 / 60.0) * dt
			bufDelay.setSlotQuat(chest, yawQuat(delayYaw))
			bufDelay.accNorm.fill(0.02)
			bufDelay.fresh.fill(true)
			estDelay.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = bufDelay.rawQx,
				rawQy = bufDelay.rawQy,
				rawQz = bufDelay.rawQz,
				rawQw = bufDelay.rawQw,
				accNormMps2 = bufDelay.accNorm,
				freshMask = bufDelay.fresh,
				adjYawDeg = bufDelay.adjYawDeg,
				adjUpY = bufDelay.adjUpY,
				curAppliedYawDeg = bufDelay.curApplied,
				outDeltaAppliedDeg = bufDelay.deltaApplied,
			)
			bufDelay.stepHold(estDelay, dt, inHold = true)
		}
		assertTrue(estDelay.getTelemetry().estDriftDpm[chest] > 3.0)
		// Drop all slots for one tick so no slot has a spanning previous quaternion.
		bufDelay.fresh.fill(false)
		estDelay.stepTick(
			dtS = dt,
			seatedPosture = true,
			hasWaist = true,
			hasLeftArm = true,
			hasRightArm = true,
			rawQx = bufDelay.rawQx,
			rawQy = bufDelay.rawQy,
			rawQz = bufDelay.rawQz,
			rawQw = bufDelay.rawQw,
			accNormMps2 = bufDelay.accNorm,
			freshMask = bufDelay.fresh,
			adjYawDeg = bufDelay.adjYawDeg,
			adjUpY = bufDelay.adjUpY,
			curAppliedYawDeg = bufDelay.curApplied,
			outDeltaAppliedDeg = bufDelay.deltaApplied,
		)
		val appliedBeforeDelay = estDelay.getTelemetry().appliedSeatedDeg[chest]
		val thetaBeforeDelay = estDelay.getThetaPredDeg(chest)
		// Delayed tick (> 40 ms) with CHEST fresh for the first time (zero spanning slots).
		bufDelay.fresh.fill(false)
		bufDelay.fresh[chest] = true
		estDelay.stepTick(
			dtS = 0.055,
			seatedPosture = true,
			hasWaist = true,
			hasLeftArm = true,
			hasRightArm = true,
			rawQx = bufDelay.rawQx,
			rawQy = bufDelay.rawQy,
			rawQz = bufDelay.rawQz,
			rawQw = bufDelay.rawQw,
			accNormMps2 = bufDelay.accNorm,
			freshMask = bufDelay.fresh,
			adjYawDeg = bufDelay.adjYawDeg,
			adjUpY = bufDelay.adjUpY,
			curAppliedYawDeg = bufDelay.curApplied,
			outDeltaAppliedDeg = bufDelay.deltaApplied,
		)
		assertEquals(0.0, bufDelay.deltaApplied[chest], 0.0, "Unsupported delayed tick must not emit a ghost seated step")
		assertEquals(appliedBeforeDelay, estDelay.getTelemetry().appliedSeatedDeg[chest], 0.0)
		assertEquals(thetaBeforeDelay, estDelay.getThetaPredDeg(chest), 0.0)
	}

	/**
	 * Invariant: Calling onYawReset() while an arm's high-motion cutoff is active must
	 * preserve the cutoff across the yaw reset (0.0 deg seated extrapolation while swinging)
	 * until the arm rests long enough to admit a new qualified quiet blk5 block.
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MB RAM).
	 */
	@Test
	fun testYawResetPreservesArmHighMotionCutoffUntilQuietBlock() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val arm = IkDefaults.IMU_L_UA
		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		var yawDeg = 0.0

		// Phase 1: Learn static bias calmly for 55 s seated (+1 init tick so Phase 2 starts cleanly on bin 0).
		buf.setAllQuat(Quaternion.IDENTITY)
		for (i in 0 until (55 * 25 + 1)) {
			yawDeg += (4.5 / 60.0) * dt
			buf.setSlotQuat(arm, yawQuat(yawDeg))
			buf.accNorm.fill(0.02)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}
		assertTrue(est.getTelemetry().blk5AdmittedCount[arm] >= 8L)
		assertTrue(est.getTelemetry().estDriftDpm[arm] > 3.0)

		// Phase 2: Swing L_UA actively for 30 s to engage the 20 s high-motion cutoff.
		for (i in 0 until (30 * 25)) {
			val t = i * dt
			buf.setAllQuat(Quaternion.IDENTITY)
			buf.setSlotQuat(arm, eulerQuatDeg(25.0 * sin(2.0 * PI * 0.4 * t), 0.0, 0.0))
			buf.accNorm.fill(0.02)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}
		assertEquals(0.0, buf.deltaApplied[arm], 0.0, "High-motion cutoff must be active after 30 s swing")

		// Phase 3: Yaw-only reset while swinging must preserve cutoff (zero extrapolation for 30 s).
		est.onYawReset()
		buf.delivered.fill(0.0)
		val telAfterReset = est.getTelemetry()
		assertEquals(0.0, telAfterReset.appliedSeatedDeg[arm], 0.0)
		assertTrue(telAfterReset.estDriftDpm[arm] > 3.0, "Yaw reset must preserve learned arm b_pcb")
		val blkAfterReset = telAfterReset.blk5AdmittedCount[arm]

		for (i in 0 until (30 * 25)) {
			val t = i * dt
			buf.setAllQuat(Quaternion.IDENTITY)
			buf.setSlotQuat(arm, eulerQuatDeg(25.0 * sin(2.0 * PI * 0.4 * t), 0.0, 0.0))
			buf.accNorm.fill(0.02)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
			assertEquals(
				0.0,
				buf.deltaApplied[arm],
				0.0,
				"Yaw reset must preserve active arm high-motion cutoff while arm keeps swinging (tick $i)",
			)
		}
		assertEquals(0.0, est.getTelemetry().appliedSeatedDeg[arm], 0.0)
		assertEquals(blkAfterReset, est.getTelemetry().blk5AdmittedCount[arm])

		// Phase 4: Return to calm stillness for 30 s -> admits new quiet blk5 and resumes seated compensation.
		buf.setAllQuat(Quaternion.IDENTITY)
		var calmYaw = 0.0
		for (i in 0 until (30 * 25)) {
			calmYaw += (4.5 / 60.0) * dt
			buf.setSlotQuat(arm, yawQuat(calmYaw))
			buf.accNorm.fill(0.02)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			buf.stepHold(est, dt, inHold = true)
		}
		val telResumed = est.getTelemetry()
		assertTrue(
			telResumed.blk5AdmittedCount[arm] > blkAfterReset,
			"Calm stillness after yaw reset must admit a new quiet blk5 block",
		)
		assertTrue(
			telResumed.appliedSeatedDeg[arm] < -0.4,
			"Seated arm compensation must resume after a new quiet blk5 block admits (got ${telResumed.appliedSeatedDeg[arm]})",
		)
	}

	/**
	 * Invariant: Pure-Y zero-mean cancelling twists (38.1 deg/s peak) and sparse single-bin
	 * (subCnt = 1) 20 deg/s pulses inside a 0.20 s sub-block must be rejected by the support-matched
	 * wySubRmsDps < 0.90 deg/s guard with 0 admitted blocks and 0.00 deg false heading movement,
	 * while the exact same 4-bin wireless hole under quiet +4.5 dpm drift still admits and corrects.
	 * Tier 1 (pure data/logic, parallel-safe, zero shared mutable state, <= 1 core, < 128 MiB RAM).
	 */
	@Test
	fun testPureYCancellingTwistAndSparsePulseGuard() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val chest = IkDefaults.IMU_CHEST

		// (a) 38.1 deg/s peak zero-mean pure-Y cancelling twist (0.4 Hz, wx = wz = 0, acc = 0) over 120 s.
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			val freqHz = 0.4
			val ampDeg = 38.1 / (2.0 * PI * freqHz)
			var maxAbsApplied = 0.0
			for (i in 0..(120 * 25)) {
				val t = i * dt
				val yaw = ampDeg * sin(2.0 * PI * freqHz * t)
				buf.setAllQuat(yawQuat(yaw))
				buf.accNorm.fill(0.0)
				buf.fresh.fill(true)
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
					buf.curApplied[k] = IkMath.wrapDeg(buf.curApplied[k] + buf.deltaApplied[k])
				}
				maxAbsApplied = maxOf(maxAbsApplied, abs(buf.curApplied[chest]))
			}
			val tel = est.getTelemetry()
			assertEquals(0L, tel.blk5AdmittedCount[chest], "38.1 dps pure-Y cancelling twist must admit 0 blocks")
			assertEquals(0.0, tel.appliedSeatedDeg[chest], 0.0, "38.1 dps pure-Y cancelling twist must apply 0.0 deg")
			assertEquals(0.0, maxAbsApplied, 0.0, "Integrated output heading must remain 0.0 deg across full episode")
		}

		// (b) Sparse subCnt = 1 20 deg/s 40 ms pulse flanked by 4 missing bins (121/125 >= 107 fill).
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			var maxAbsApplied = 0.0
			// Seed tick at t = 0
			buf.setAllQuat(yawQuat(0.0))
			buf.accNorm.fill(0.01)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			for (blk in 0 until 24) {
				for (b in 0 until SeatedLyingDriftEstimator.BLK_SAMPLES) {
					val pulseBin = (b == 50)
					val dropBin = (b in 51..53)
					val chestYaw = if (pulseBin) 20.0 * dt else 0.0
					buf.setAllQuat(yawQuat(0.0))
					buf.setSlotQuat(chest, yawQuat(chestYaw))
					buf.accNorm.fill(0.01)
					buf.fresh.fill(true)
					buf.fresh[chest] = !dropBin
					est.stepTick(
						dtS = dt,
						seatedPosture = true,
						hasWaist = true,
						hasLeftArm = true,
						hasRightArm = true,
						rawQx = buf.rawQx,
						rawQy = buf.rawQy,
						rawQz = buf.rawQz,
						rawQw = buf.rawQw,
						accNormMps2 = buf.accNorm,
						freshMask = buf.fresh,
						adjYawDeg = buf.adjYawDeg,
						adjUpY = buf.adjUpY,
						curAppliedYawDeg = buf.curApplied,
						outDeltaAppliedDeg = buf.deltaApplied,
					)
					for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
						buf.curApplied[k] = IkMath.wrapDeg(buf.curApplied[k] + buf.deltaApplied[k])
					}
					maxAbsApplied = maxOf(maxAbsApplied, abs(buf.curApplied[chest]))
				}
			}
			val tel = est.getTelemetry()
			assertEquals(0L, tel.blk5AdmittedCount[chest], "Sparse subCnt=1 20 deg/s pulse must admit 0 blocks")
			assertEquals(0.0, tel.appliedSeatedDeg[chest], 0.0, "Sparse subCnt=1 20 deg/s pulse must apply 0.0 deg")
			assertEquals(0.0, maxAbsApplied, 0.0, "Integrated heading must remain 0.0 deg on sparse pulse trajectory")
		}

		// (c) Positive control: exact same 4-bin drop hole under quiet +4.5 dpm drift admits and corrects.
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			var yaw = 0.0
			buf.setAllQuat(yawQuat(0.0))
			buf.accNorm.fill(0.01)
			buf.fresh.fill(true)
			est.stepTick(
				dtS = dt,
				seatedPosture = true,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
			for (blk in 0 until 24) {
				for (b in 0 until SeatedLyingDriftEstimator.BLK_SAMPLES) {
					yaw += (4.5 / 60.0) * dt
					val dropBin = (b in 51..53)
					buf.setSlotQuat(chest, yawQuat(yaw))
					buf.accNorm.fill(0.01)
					buf.fresh.fill(true)
					buf.fresh[chest] = !dropBin
					est.stepTick(
						dtS = dt,
						seatedPosture = true,
						hasWaist = true,
						hasLeftArm = true,
						hasRightArm = true,
						rawQx = buf.rawQx,
						rawQy = buf.rawQy,
						rawQz = buf.rawQz,
						rawQw = buf.rawQw,
						accNormMps2 = buf.accNorm,
						freshMask = buf.fresh,
						adjYawDeg = buf.adjYawDeg,
						adjUpY = buf.adjUpY,
						curAppliedYawDeg = buf.curApplied,
						outDeltaAppliedDeg = buf.deltaApplied,
					)
					buf.stepHold(est, dt, inHold = true)
				}
			}
			val tel = est.getTelemetry()
			assertEquals(24L, tel.blk5AdmittedCount[chest], "Quiet +4.5 dpm with 121/125 fill must admit all 24 blocks")
			assertTrue(
				buf.curApplied[chest] < -4.0,
				"Integrated chest heading must track +4.5 dpm drift despite 4-bin drop hole (got ${buf.curApplied[chest]})",
			)
		}
	}

	/**
	 * Invariant: 50-90 Hz wireless streams with BNO085-like short packet drops (<= 12 bins, >= 107/125 fill)
	 * must admit blocks and track true drift, preserve the STFT slow-turn veto via ZOH hold, wipe STFT and
	 * reject blocks on real > 0.48 s (> 12 bin) holes, and fall back to WAIST/CHEST when physical HIP drops.
	 * Tier 1 (pure data/logic, parallel-safe, zero shared mutable state, <= 1 core, < 128 MiB RAM).
	 */
	@Test
	fun testWirelessDropsStftZohAndHipFallbackTrajectories() {
		val chest = IkDefaults.IMU_CHEST
		val hip = IkDefaults.IMU_HIP
		val waist = IkDefaults.IMU_WAIST

		// (a) 50 Hz and 90 Hz cadences with periodic short drops track genuine +5.0 dpm CHEST drift cleanly.
		for (hz in doubleArrayOf(50.0, 90.0)) {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			buf.setAllQuat(Quaternion.IDENTITY)
			val dt = 1.0 / hz
			val totalSteps = (120.0 * hz).toInt()
			val dropPeriod = (2.0 * hz).toInt()
			var yaw = 0.0
			for (i in 0 until totalSteps) {
				yaw += (5.0 / 60.0) * dt
				buf.setSlotQuat(chest, yawQuat(yaw))
				buf.accNorm.fill(0.02)
				buf.fresh.fill(true)
				val phaseInPeriod = i % dropPeriod
				if (phaseInPeriod == 0 || phaseInPeriod == 1) {
					buf.fresh[chest] = false
					buf.fresh[hip] = false
				}
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				buf.stepHold(est, dt, inHold = true)
			}
			val tel = est.getTelemetry()
			assertTrue(
				tel.blk5AdmittedCount[chest] >= 18L,
				"Expected >= 18 admitted blocks at $hz Hz with short drops, got ${tel.blk5AdmittedCount[chest]}",
			)
			assertTrue(
				buf.curApplied[chest] < -4.5,
				"Expected integrated chest compensation < -4.5 deg at $hz Hz, got ${buf.curApplied[chest]}",
			)
		}

		// (b) Slow turn under periodic 1-tick wireless drops every 4 s preserves STFT ZOH veto.
		run {
			val est = SeatedLyingDriftEstimator()
			val buf = StepBuffers()
			buf.setAllQuat(Quaternion.IDENTITY)
			val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
			val preS = 30.0
			val turnS = 120.0
			val postS = 30.0
			val nSteps = ((preS + turnS + postS) / dt).toInt()
			for (i in 0 until nSteps) {
				val t = i * dt
				val u = ((t - preS) / turnS).coerceIn(0.0, 1.0)
				val s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
				val turnYawDeg = 30.0 * s
				val wBreath = 2.0 * PI * 0.25 * t
				val qPose = eulerQuatDeg(
					pitchDeg = 0.40 * sin(wBreath),
					yawDeg = turnYawDeg + 0.12 * sin(wBreath),
					rollDeg = 0.30 * cos(wBreath),
				)
				buf.setAllQuat(qPose)
				buf.accNorm.fill(0.01)
				buf.fresh.fill(true)
				// Periodic 1-tick drop every 4 s (would have wiped STFT to 0 every 4 s before ZOH hold).
				if (i > 0 && i % 100 == 0) buf.fresh[chest] = false
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
				buf.stepHold(est, dt, inHold = true)
			}
			val tel = est.getTelemetry()
			assertTrue(
				tel.stftVetoCount[chest] > 0L,
				"STFT ZOH hold must preserve slow-turn veto across 4 s wireless drops (vetos=${tel.stftVetoCount[chest]})",
			)
			assertTrue(
				abs(buf.curApplied[chest]) < 4.0,
				"Integrated false turn pull must stay < 4.0 deg with STFT ZOH veto (got ${buf.curApplied[chest]})",
			)
		}

		// (c) Real > 0.48 s (> 12 bins) outage wipes STFT and rejects that block.
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			buf.setAllQuat(Quaternion.IDENTITY)
			val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
			var yaw = 0.0
			for (i in 0..250) {
				yaw += (4.5 / 60.0) * dt
				buf.setSlotQuat(chest, yawQuat(yaw))
				buf.accNorm.fill(0.01)
				buf.fresh.fill(true)
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
			}
			val blkBeforeHole = est.getTelemetry().blk5AdmittedCount[chest]
			assertEquals(250, est.debugStftCount(chest), "STFT must accumulate 250 samples over 10 s")
			// Drop 15 contiguous ticks (0.60 s > 0.48 s) -> STFT must wipe on bin 13 and block must not admit.
			for (i in 0 until 15) {
				yaw += (4.5 / 60.0) * dt
				buf.setSlotQuat(chest, yawQuat(yaw))
				buf.accNorm.fill(0.01)
				buf.fresh.fill(true)
				buf.fresh[chest] = false
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
			}
			assertEquals(0, est.debugStftCount(chest), "Contiguous > 0.48 s hole must wipe STFT buffer")
			for (i in 0 until (SeatedLyingDriftEstimator.BLK_SAMPLES - 15)) {
				yaw += (4.5 / 60.0) * dt
				buf.setSlotQuat(chest, yawQuat(yaw))
				buf.accNorm.fill(0.01)
				buf.fresh.fill(true)
				est.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = buf.rawQx,
					rawQy = buf.rawQy,
					rawQz = buf.rawQz,
					rawQw = buf.rawQw,
					accNormMps2 = buf.accNorm,
					freshMask = buf.fresh,
					adjYawDeg = buf.adjYawDeg,
					adjUpY = buf.adjUpY,
					curAppliedYawDeg = buf.curApplied,
					outDeltaAppliedDeg = buf.deltaApplied,
				)
			}
			assertEquals(
				blkBeforeHole,
				est.getTelemetry().blk5AdmittedCount[chest],
				"Block with > 12 contiguous invalid bins must NOT admit",
			)
		}

		// (d) Physical HIP accel dropout/quarantine blocks HIP admission while independent quiet CHEST tracks +5 dpm; walking WAIST (1.20 m/s^2) blocks WAIST only.
		run {
			val estQuiet = SeatedLyingDriftEstimator()
			val estWalk = SeatedLyingDriftEstimator()
			val bQuiet = StepBuffers()
			val bWalk = StepBuffers()
			bQuiet.setAllQuat(Quaternion.IDENTITY)
			bWalk.setAllQuat(Quaternion.IDENTITY)
			val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
			var yaw = 0.0
			for (i in 0..(120 * 25)) {
				yaw += (5.0 / 60.0) * dt
				bQuiet.setSlotQuat(chest, yawQuat(yaw))
				bQuiet.accNorm.fill(0.02)
				bQuiet.accNorm[hip] = Double.NaN // physical (non-optical) HIP accel unavailable/quarantined
				bQuiet.fresh.fill(true)
				estQuiet.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = bQuiet.rawQx,
					rawQy = bQuiet.rawQy,
					rawQz = bQuiet.rawQz,
					rawQw = bQuiet.rawQw,
					accNormMps2 = bQuiet.accNorm,
					freshMask = bQuiet.fresh,
					adjYawDeg = bQuiet.adjYawDeg,
					adjUpY = bQuiet.adjUpY,
					curAppliedYawDeg = bQuiet.curApplied,
					outDeltaAppliedDeg = bQuiet.deltaApplied,
				)
				bQuiet.stepHold(estQuiet, dt, inHold = true)

				bWalk.setSlotQuat(chest, yawQuat(yaw))
				bWalk.accNorm.fill(0.02)
				bWalk.accNorm[hip] = Double.NaN
				bWalk.accNorm[waist] = 1.20 // walking acceleration on fallback WAIST
				bWalk.fresh.fill(true)
				estWalk.stepTick(
					dtS = dt,
					seatedPosture = true,
					hasWaist = true,
					hasLeftArm = true,
					hasRightArm = true,
					rawQx = bWalk.rawQx,
					rawQy = bWalk.rawQy,
					rawQz = bWalk.rawQz,
					rawQw = bWalk.rawQw,
					accNormMps2 = bWalk.accNorm,
					freshMask = bWalk.fresh,
					adjYawDeg = bWalk.adjYawDeg,
					adjUpY = bWalk.adjUpY,
					curAppliedYawDeg = bWalk.curApplied,
					outDeltaAppliedDeg = bWalk.deltaApplied,
				)
				bWalk.stepHold(estWalk, dt, inHold = true)
			}
			val telQuiet = estQuiet.getTelemetry()
			assertTrue(
				telQuiet.blk5AdmittedCount[chest] >= 20L,
				"Per-tracker quiet CHEST must still admit blk5 when physical HIP accel is unavailable",
			)
			assertTrue(
				bQuiet.curApplied[chest] < -4.5,
				"Quiet CHEST must track +5.0 dpm drift despite physical HIP accel unavailable (got ${bQuiet.curApplied[chest]})",
			)
			val telWalk = estWalk.getTelemetry()
			assertEquals(
				0L,
				telWalk.blk5AdmittedCount[waist],
				"Walking WAIST (1.20 m/s^2) must NOT admit quiet blk5 blocks",
			)
			assertTrue(
				telWalk.blk5AdmittedCount[chest] >= 20L,
				"Independent quiet CHEST must still admit blk5 while WAIST walks (got ${telWalk.blk5AdmittedCount[chest]})",
			)
			assertEquals(
				0L,
				telQuiet.blk5AdmittedCount[hip],
				"Unavailable NaN-accel HIP must NOT admit quiet blk5 blocks",
			)
		}
	}

	/**
	 * Invariant: Precomputed telemetry header views must incur strictly 0 B heap allocations across
	 * warmed enabled/disabled, seated/standing, and active-slot-count (0..9) state transitions.
	 * Tier 1 (pure data/logic, parallel-safe, zero shared mutable state, <= 1 core, < 128 MiB RAM).
	 */
	@Test
	fun testZeroTelemetryTransitionAllocations() {
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking not supported on this JVM")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}

		val est = SeatedLyingDriftEstimator()
		val buf = StepBuffers()
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		var driftDeg = 0.0
		val dYawPerTick = (5.0 / 60.0) * dt

		fun runStep(seated: Boolean, freshCount: Int) {
			driftDeg += dYawPerTick
			val hPos = 0.5 * driftDeg * DEG_TO_RAD
			val qyPos = sin(hPos)
			val qwPos = cos(hPos)
			for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
				val sgn = if (k % 2 == 0) 1.0 else -1.0
				buf.rawQx[k] = 0.0
				buf.rawQy[k] = sgn * qyPos
				buf.rawQz[k] = 0.0
				buf.rawQw[k] = qwPos
				buf.adjYawDeg[k] = sgn * driftDeg
				buf.adjUpY[k] = 1.0
				buf.accNorm[k] = 0.0
				buf.fresh[k] = k < freshCount
			}
			est.stepTick(
				dtS = dt,
				seatedPosture = seated,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = buf.rawQx,
				rawQy = buf.rawQy,
				rawQz = buf.rawQz,
				rawQw = buf.rawQw,
				accNormMps2 = buf.accNorm,
				freshMask = buf.fresh,
				adjYawDeg = buf.adjYawDeg,
				adjUpY = buf.adjUpY,
				curAppliedYawDeg = buf.curApplied,
				outDeltaAppliedDeg = buf.deltaApplied,
			)
		}

		// Warm up RLS state, telemetry views, and JIT across all transition branches.
		for (i in 0 until 2000) runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
		for (c in 0 until 5) {
			runStep(seated = false, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			runStep(seated = true, freshCount = 3)
			runStep(seated = true, freshCount = 0)
			est.enabled = false
			runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			est.enabled = true
			runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
		}

		var seenDisabled = false
		var seenIdle = false
		var seenActiveZero = false
		var seenActivePartial = false
		var seenActiveFull = false

		val tid = Thread.currentThread().id
		val allocBefore = tmx.getThreadAllocatedBytes(tid)
		for (c in 0 until 40) {
			runStep(seated = false, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			val tIdle = est.latestTelemetry
			if (tIdle.enabled && !tIdle.seatedPostureActive && tIdle.activeSeatedCount == 0) seenIdle = true

			runStep(seated = true, freshCount = 0)
			val tZero = est.latestTelemetry
			if (tZero.enabled && tZero.seatedPostureActive && tZero.activeSeatedCount == 0) seenActiveZero = true

			runStep(seated = false, freshCount = 3)
			runStep(seated = true, freshCount = 3)
			val tPart = est.latestTelemetry
			if (tPart.enabled && tPart.seatedPostureActive && tPart.activeSeatedCount in 1..4) seenActivePartial = true

			runStep(seated = false, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			val tFull = est.latestTelemetry
			if (tFull.enabled && tFull.seatedPostureActive && tFull.activeSeatedCount >= 5) seenActiveFull = true

			est.enabled = false
			runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
			val tDis = est.latestTelemetry
			if (!tDis.enabled && !tDis.seatedPostureActive && tDis.activeSeatedCount == 0) seenDisabled = true

			est.enabled = true
			runStep(seated = true, freshCount = SeatedLyingDriftEstimator.NUM_IMUS)
		}
		val allocAfter = tmx.getThreadAllocatedBytes(tid)
		val bytesAllocated = allocAfter - allocBefore
		assertTrue(seenDisabled, "Expected disabled telemetry transition")
		assertTrue(seenIdle, "Expected enabled idle telemetry transition")
		assertTrue(seenActiveZero, "Expected seated activeCount == 0 telemetry transition")
		assertTrue(seenActivePartial, "Expected seated partial activeCount telemetry transition")
		assertTrue(seenActiveFull, "Expected seated full activeCount telemetry transition")
		assertEquals(
			0L,
			bytesAllocated,
			"Expected 0 bytes allocated across 40 telemetry state/count transitions, got $bytesAllocated bytes",
		)
	}

	/**
	 * Phase 2 closed-loop full-episode tests (Piece 1: 20 s quiet-gated slow-slouch gate):
	 * - Invariant 1: 20 s quiet-gated slow-slouch gate blocks gradual couch-sink gravity shifts
	 *   (exact 0.00 deg false yaw drift on pure sink, strong reduction on coupled slump yaw)
	 *   and recovers cleanly on real drift after settling.
	 * - Invariant 2: Stand-to-sit transitions and reset/pause/gap boundaries reset slouchRing
	 *   cleanly with 0 false slouch vetoes on dead-still seated drift (Bug 2C guard).
	 * Tier 1 (pure data/logic, parallel-safe, zero shared mutable state, <= 1 core, < 128 MiB RAM).
	 */
	private fun stepClosedLoopTickD(
		est: SeatedLyingDriftEstimator,
		buf: StepBuffers,
		dt: Double,
		seatedPosture: Boolean,
		yawDeg: Double,
		pitchDeg: Double = 0.0,
		chestYawDeg: Double = yawDeg,
		chestPitchDeg: Double = pitchDeg,
		accAll: Double = 0.0,
		hipAcc: Double = accAll,
		chestFresh: Boolean = true,
	) {
		// Keep peers stationary in yaw so CHEST pitch/yaw trajectories do not trigger whole-body swivel veto
		val qPeer = axisAngleQuatD(1.0, 0.0, 0.0, pitchDeg * DEG_TO_RAD)
		val qCh = mulQuatD(axisAngleQuatD(0.0, 1.0, 0.0, chestYawDeg * DEG_TO_RAD), axisAngleQuatD(1.0, 0.0, 0.0, chestPitchDeg * DEG_TO_RAD))
		for (k in 0 until SeatedLyingDriftEstimator.NUM_IMUS) {
			val q = if (k == IkDefaults.IMU_CHEST) qCh else qPeer
			buf.rawQw[k] = q[0]
			buf.rawQx[k] = q[1]
			buf.rawQy[k] = q[2]
			buf.rawQz[k] = q[3]
			buf.adjYawDeg[k] = if (k == IkDefaults.IMU_CHEST) chestYawDeg else 0.0
			val pRad = (if (k == IkDefaults.IMU_CHEST) chestPitchDeg else pitchDeg) * DEG_TO_RAD
			buf.adjUpY[k] = cos(pRad)
			buf.accNorm[k] = if (k == IkDefaults.IMU_HIP) hipAcc else accAll
			buf.fresh[k] = if (k == IkDefaults.IMU_CHEST) chestFresh else true
		}
		est.stepTick(
			dtS = dt,
			seatedPosture = seatedPosture,
			hasWaist = true,
			hasLeftArm = true,
			hasRightArm = true,
			rawQx = buf.rawQx,
			rawQy = buf.rawQy,
			rawQz = buf.rawQz,
			rawQw = buf.rawQw,
			accNormMps2 = buf.accNorm,
			freshMask = buf.fresh,
			adjYawDeg = buf.adjYawDeg,
			adjUpY = buf.adjUpY,
			curAppliedYawDeg = buf.curApplied,
			outDeltaAppliedDeg = buf.deltaApplied,
		)
		buf.stepHold(est, dt, inHold = seatedPosture)
	}

	@Test
	fun testSlowSlouch20sCouchSinkZeroFalseYawDrift() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val chest = IkDefaults.IMU_CHEST

		// Part A: Pure 40 s couch-sink gravity rotation (0.20 deg/s = 4.0 deg / 20 s) with 0.0 dpm true yaw drift.
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			var maxAbsApplied = 0.0
			var pitch = 0.0
			val totalTicks = (15 + 40 + 20) * 25
			for (i in 0..totalTicks) {
				val t = i * dt
				if (t in 15.0..55.0) {
					pitch = 0.20 * (t - 15.0)
				} else if (t > 55.0) {
					pitch = 8.0
				}
				stepClosedLoopTickD(est, buf, dt, seatedPosture = true, yawDeg = 0.0, pitchDeg = pitch)
				maxAbsApplied = max(maxAbsApplied, abs(buf.curApplied[chest]))
			}
			val tel = est.getTelemetry()
			assertTrue(
				est.debugSlouchVetoCount(chest) >= 5L,
				"Expected >= 5 slouch vetoes during 40 s couch sink, got ${est.debugSlouchVetoCount(chest)}",
			)
			assertEquals(0.0, tel.estDriftDpm[chest], 0.0, "Pure couch sink must estimate 0.0 dpm")
			assertEquals(0.0, tel.appliedSeatedDeg[chest], 0.0, "Pure couch sink must apply 0.0 deg")
			assertEquals(0.0, maxAbsApplied, 0.0, "Pure couch sink closed-loop yaw must remain 0.0 deg")
		}

		// Part B: Coupled slump yaw (+3.4 dpm, inside STFT constant-bias bypass, during 60 s sink) vs un-gated control,
		// then clean post-settle recovery on real +5.0 dpm drift.
		run {
			val estSlouch = SeatedLyingDriftEstimator(staggerBlocks = false)
			val bufSlouch = StepBuffers()
			val estCtrl = SeatedLyingDriftEstimator(staggerBlocks = false)
			val bufCtrl = StepBuffers()

			var yaw = 0.0
			var pitch = 0.0
			// 15 s steady quiet seated
			for (i in 0..(15 * 25)) {
				stepClosedLoopTickD(estSlouch, bufSlouch, dt, seatedPosture = true, yawDeg = 0.0, pitchDeg = 0.0)
				stepClosedLoopTickD(estCtrl, bufCtrl, dt, seatedPosture = true, yawDeg = 0.0, pitchDeg = 0.0)
			}
			// 60 s gradual couch sink (0.18 deg/s pitch = 3.6 deg / 20 s) coupled with +3.4 dpm false slump yaw
			for (i in 1..(60 * 25)) {
				pitch = 0.18 * (i * dt)
				yaw += (3.4 / 60.0) * dt
				stepClosedLoopTickD(estSlouch, bufSlouch, dt, seatedPosture = true, yawDeg = yaw, pitchDeg = pitch)
				stepClosedLoopTickD(estCtrl, bufCtrl, dt, seatedPosture = true, yawDeg = yaw, pitchDeg = 0.0)
			}
			val sinkVetoes = estSlouch.debugSlouchVetoCount(chest)
			val sinkAppliedSlouch = abs(bufSlouch.curApplied[chest])
			val sinkAppliedCtrl = abs(bufCtrl.curApplied[chest])
			assertTrue(sinkVetoes >= 8L, "Expected >= 8 slouch vetoes during 60 s coupled slump, got $sinkVetoes")
			assertTrue(sinkAppliedCtrl > 0.40, "Control without slouch should absorb > 0.40 deg, got $sinkAppliedCtrl")
			assertTrue(
				sinkAppliedSlouch < 0.35 * sinkAppliedCtrl,
				"Slouch gate must strongly reduce false slump yaw (slouch=$sinkAppliedSlouch vs ctrl=$sinkAppliedCtrl)",
			)

			// 25 s settled at pitch = 10.8 deg (with physical +3.4 dpm drift continuing after posture settles)
			// so slouch ring clears naturally (~20 s), then 50 s real +5.0 dpm gyro drift at steady pitch = 10.8 deg.
			for (i in 1..(25 * 25)) {
				yaw += (3.4 / 60.0) * dt
				stepClosedLoopTickD(estSlouch, bufSlouch, dt, seatedPosture = true, yawDeg = yaw, pitchDeg = 10.8)
			}
			val admittedBeforeRec = estSlouch.getTelemetry().blk5AdmittedCount[chest]
			val appliedBeforeRec = bufSlouch.curApplied[chest]

			for (i in 1..(50 * 25)) {
				yaw += (5.0 / 60.0) * dt
				stepClosedLoopTickD(estSlouch, bufSlouch, dt, seatedPosture = true, yawDeg = yaw, pitchDeg = 10.8)
			}
			val telRec = estSlouch.getTelemetry()
			val deltaRecApplied = bufSlouch.curApplied[chest] - appliedBeforeRec
			assertTrue(
				telRec.blk5AdmittedCount[chest] - admittedBeforeRec >= 8L,
				"Post-settle quiet blocks must resume admission cleanly, got delta=${telRec.blk5AdmittedCount[chest] - admittedBeforeRec}",
			)
			assertTrue(
				telRec.estDriftDpm[chest] > 2.5,
				"Post-settle real +5.0 dpm drift must be tracked, got ${telRec.estDriftDpm[chest]} dpm",
			)
			assertTrue(
				deltaRecApplied < -1.5,
				"Closed-loop heading must compensate real post-settle +5.0 dpm drift, got delta=$deltaRecApplied deg",
			)
		}
	}

	@Test
	fun testStandToSitPostureTransitionNoSlouchRingPoisoning() {
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val chest = IkDefaults.IMU_CHEST

		// Part A: 30 s upright standing -> 6 s sit-down transition -> 25 s dead-still seated (+5.0 dpm persistent gyro bias)
		run {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			var yaw = 0.0

			// 30 s upright standing (populates slouchRing at pitch = 0 with physical +5.0 dpm gyro bias)
			for (i in 0..(30 * 25)) {
				if (i > 0) yaw += (5.0 / 60.0) * dt
				stepClosedLoopTickD(est, buf, dt, seatedPosture = false, yawDeg = yaw, pitchDeg = 0.0)
			}
			// 6 s sit-down transition (45 deg tilt at 7.5 deg/s, dynamic hip accel)
			for (i in 1..(6 * 25)) {
				val pitch = 7.5 * (i * dt)
				yaw += (5.0 / 60.0) * dt
				stepClosedLoopTickD(est, buf, dt, seatedPosture = false, yawDeg = yaw, pitchDeg = pitch, accAll = 0.8)
			}
			val admittedAtSitStart = est.getTelemetry().blk5AdmittedCount[chest]
			// 25 s dead-still seated with +5.0 dpm true drift
			for (i in 1..(25 * 25)) {
				yaw += (5.0 / 60.0) * dt
				stepClosedLoopTickD(est, buf, dt, seatedPosture = true, yawDeg = yaw, pitchDeg = 45.0)
			}
			val tel = est.getTelemetry()
			assertEquals(0L, est.debugSlouchVetoCount(chest), "Stand-to-sit transition must not poison slouchRing")
			assertTrue(
				tel.blk5AdmittedCount[chest] - admittedAtSitStart >= 4L,
				"Seated blocks must admit immediately without 20-30 s lockout, got ${tel.blk5AdmittedCount[chest] - admittedAtSitStart}",
			)
			assertTrue(
				buf.curApplied[chest] < -0.3,
				"Closed-loop seated compensation must engage immediately, got ${buf.curApplied[chest]} deg",
			)
		}

		// Part B: onYawReset, onClockGap, and pause/unpause clear slouchRing cleanly.
		for (mode in 0..2) {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val buf = StepBuffers()
			// Populate slouchRing at pitch = 0 deg over 15 s
			for (i in 0..(15 * 25)) {
				stepClosedLoopTickD(est, buf, dt, seatedPosture = true, yawDeg = 0.0, pitchDeg = 0.0)
			}
			when (mode) {
				0 -> est.onYawReset()

				1 -> est.onClockGap(1.0)

				2 -> {
					est.setPausedForTracking(true)
					est.setPausedForTracking(false)
				}
			}
			// Immediate quiet 5 s block at +3.5 deg tilt (> 2.0 deg slouch threshold) must NOT veto after reset/gap/pause
			for (i in 0..(6 * 25)) {
				stepClosedLoopTickD(est, buf, dt, seatedPosture = true, yawDeg = 0.0, pitchDeg = 3.5)
			}
			assertEquals(0L, est.debugSlouchVetoCount(chest), "Lifecycle clear mode=$mode must reset slouchRing")
		}
	}
}

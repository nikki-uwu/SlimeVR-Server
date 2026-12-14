package dev.slimevr.tracking.processor.ik

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Clean-room Tier 1 black-box verification suite for Brick 5 [HeadingActuator] +
 * [Svf4FastObserver] + [IkMath.woodburyInfoPredictInPlace].
 *
 * Invariants tested:
 *  1. Exp-1 `7x7` body graph (`6T`/`7T`/`9T` topology, `meanEdgeR` over body edges, arms `7..8`
 *     driven strictly by `BgRef` / `SeatedDrift` / `HOLD` with zero `E6/E7` accel pull).
 *  2. Exp-2 unified `18 deg / 0.40 s` debounced gaze (`sidewaysGazeOnline` vs drift-aware
 *     `sidewaysGazeBg` with `psiChEff`) and exact `0.000 deg` HOLD (`strict_zero` zero-bleed)
 *     across quiet, non-upright, acyclic `posture.hmdOffHead`, and `pauseTracking` regimes.
 *  3. Exp-3 single `thetaApp[0..8]` + pure pre-BgRef shadow `thetaOnlineDeg[0..6]` (`OME`
 *     `234658` decoupling), publish-cadence `7x7` Woodbury + scalar 1D arm fusion, ONE `200 Hz`
 *     `C^1` slew actuator, and `clearBackgroundDelta()` clean revert.
 *  4. `MOUNTING_ONLY` (`yawResetIncluded = false`: `0.000 deg` bumpless continuity) vs
 *     `onYawReset()` and `onFullReset()`.
 *  5. `Event C` `YawGaugeLedger` `om_yaw_comp` subtraction, `seedRefEqualizeState`,
 *     `copyHighConfSlewFlags`, `0.000000 mm` pure `SO(3)` bone apply, and
 *     [IkMath.woodburyInfoPredictInPlace] (`n = 7`) accuracy + `0 B` allocation.
 *  6. `pauseTracking` freeze + `< 0.15 s` brief-pause ring flush.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
 */
class HeadingActuatorTest {

	internal class ActuatorRig(
		val hasWaist: Boolean = true,
		val hasArms: Boolean = true,
		attachBg: Boolean = false,
		val hasLeft: Boolean = hasArms,
		val hasRight: Boolean = hasArms,
	) {
		val hpm: HumanPoseManager
		val skeleton: HumanSkeleton
		val head: Tracker
		val bodyTrackers = arrayOfNulls<Tracker>(9)
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		val ledger = YawGaugeLedger()
		val otpe = OnlineTrackerPositionEstimator()
		val seated = SeatedLyingDriftEstimator()
		val bgRef: BackgroundReferenceEstimator? = if (attachBg) {
			BackgroundReferenceEstimator(startBackgroundWorker = false)
		} else {
			null
		}
		val actuator: HeadingActuator
		var publication: BackgroundReferenceEstimator.BackgroundReferenceResult? = null
		var lastUsed = false
		var sessionStartS = 0.0

		val yawDriftDeg = DoubleArray(9)
		val uTrue = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val uChTrue = doubleArrayOf(0.0, 0.25, 0.0)
		var hmdYawDeg = 0.0
		var hmdYOffsetM = 0.0
		var ampScale = 1.0
		var leftArmSwing = 0.0
		var timeNs = 1_000_000_000L

		private val pNow = DoubleArray(27)
		private val pPlus = DoubleArray(27)
		private val pMinus = DoubleArray(27)
		private val rTmp = DoubleArray(81)
		private val aWorld = DoubleArray(27)

		init {
			head = makeTracker(0, "HMD", TrackerPosition.HEAD, isHmd = true)
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)

			val roles = arrayOf(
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
			val trackers = ArrayList<Tracker>(10)
			trackers.add(head)
			for (k in 0 until 9) {
				if (k == IkDefaults.IMU_WAIST && !hasWaist) continue
				if ((k == IkDefaults.IMU_L_UA && !hasLeft) || (k == IkDefaults.IMU_R_UA && !hasRight)) continue
				val t = makeTracker(k + 1, "T$k", roles[k], isHmd = false)
				bodyTrackers[k] = t
				trackers.add(t)
			}
			hpm = HumanPoseManager(trackers)
			skeleton = hpm.skeleton
			skeleton.updatePose()

			otpe.setActiveTopology(hasWaist, hasLeft, hasRight)
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
				otpe.copyEdgePrior(e, uTrue[e])
			}
			bgRef?.let {
				it.setEnabledState(true)
				it.setBoneOffsetsFromSkeleton(skeleton)
			}
			actuator = HeadingActuator(otpe, ledger, seated, bgRef)
			actuator.setEnabledState(true)
		}

		fun seedConvergedStraps() {
			val me = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
				val active = when (e) {
					0, 1 -> hasWaist
					6, 7 -> false
					else -> true
				}
				me[e] = if (active) 60.0 else 0.0
			}
			otpe.seedConvergedStrapsForReplay(uTrue, me, uChTrue)
		}

		private fun evalR(t: Double, s: Int, dst: DoubleArray, off: Int) {
			val amp = 0.22 * (if (s == IkDefaults.IMU_L_UA) ampScale + leftArmSwing else ampScale)
			val rx = amp * sin(2.0 * PI * (1.10 + 0.11 * s) * t + 0.6 * s)
			val ry = amp * sin(2.0 * PI * (1.25 + 0.09 * ((s + 2) % 9)) * t + 1.1 * s)
			val rz = amp * sin(2.0 * PI * (1.35 + 0.08 * ((s + 4) % 9)) * t + 1.7 * s)
			val cx = cos(rx)
			val sx = sin(rx)
			val cy = cos(ry)
			val sy = sin(ry)
			val cz = cos(rz)
			val sz = sin(rz)
			dst[off + 0] = cy * cz + sy * sx * sz
			dst[off + 1] = -cy * sz + sy * sx * cz
			dst[off + 2] = sy * cx
			dst[off + 3] = cx * sz
			dst[off + 4] = cx * cz
			dst[off + 5] = -sx
			dst[off + 6] = -sy * cz + cy * sx * sz
			dst[off + 7] = sy * sz + cy * sx * cz
			dst[off + 8] = cy * cx
		}

		private fun evalPositions(t: Double, outP: DoubleArray, outHmd: DoubleArray) {
			for (s in 0 until 9) evalR(t, s, rTmp, s * 9)
			val ax = 0.14 * ampScale * sin(2.0 * PI * 1.45 * t)
			val ay = 0.08 * ampScale * sin(2.0 * PI * 1.70 * t + 0.5)
			val az = 0.16 * ampScale * sin(2.0 * PI * 1.20 * t + 1.1)
			outP[0] = ax
			outP[1] = 0.95 + hmdYOffsetM + ay
			outP[2] = az

			fun link(e: Int, p: Int, c: Int) {
				val u = uTrue[e]
				val rp = p * 9
				val rc = c * 9
				val pOff = p * 3
				val cOff = c * 3
				for (axis in 0..2) {
					val rpu = rTmp[rp + axis * 3 + 0] *
						u[0] +
						rTmp[rp + axis * 3 + 1] *
						u[1] +
						rTmp[rp + axis * 3 + 2] *
						u[2]
					val rcu = rTmp[rc + axis * 3 + 0] *
						u[3] +
						rTmp[rc + axis * 3 + 1] *
						u[4] +
						rTmp[rc + axis * 3 + 2] *
						u[5]
					outP[cOff + axis] = outP[pOff + axis] + rpu - rcu
				}
			}
			if (hasWaist) {
				link(0, IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST)
				link(1, IkDefaults.IMU_WAIST, IkDefaults.IMU_CHEST)
			} else {
				link(IkDefaults.EDGE_HIP_CHEST_DIRECT, IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST)
				outP[3] = outP[0]
				outP[4] = outP[1]
				outP[5] = outP[2]
			}
			link(2, IkDefaults.IMU_HIP, IkDefaults.IMU_L_THIGH)
			link(3, IkDefaults.IMU_HIP, IkDefaults.IMU_R_THIGH)
			link(4, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_L_SHIN)
			link(5, IkDefaults.IMU_R_THIGH, IkDefaults.IMU_R_SHIN)
			if (hasArms) {
				link(6, IkDefaults.IMU_CHEST, IkDefaults.IMU_L_UA)
				link(7, IkDefaults.IMU_CHEST, IkDefaults.IMU_R_UA)
			}
			val chR = IkDefaults.IMU_CHEST * 9
			val chP = IkDefaults.IMU_CHEST * 3
			for (axis in 0..2) {
				val off = rTmp[chR + axis * 3 + 0] *
					uChTrue[0] +
					rTmp[chR + axis * 3 + 1] *
					uChTrue[1] +
					rTmp[chR + axis * 3 + 2] *
					uChTrue[2]
				outHmd[axis] = outP[chP + axis] + off
			}
		}

		fun stepTicks(
			count: Int,
			dtS: Double = 0.005,
			runObserverEvery: Int = 0,
			applyBones: Boolean = false,
		) {
			val eps = 1e-4
			val hmdNow = DoubleArray(3)
			val hmdTmp = DoubleArray(3)
			val local = DoubleArray(3)
			val rDrifted = DoubleArray(9)
			val rYaw = DoubleArray(9)

			for (step in 1..count) {
				timeNs += (dtS * 1e9).toLong()
				val t = (timeNs - 1_000_000_000L) * 1e-9
				evalPositions(t + eps, pPlus, hmdTmp)
				evalPositions(t - eps, pMinus, hmdTmp)
				evalPositions(t, pNow, hmdNow)

				val invEps2 = 1.0 / (eps * eps)
				for (s in 0 until 9) {
					val o = s * 3
					aWorld[o + 0] = (pPlus[o + 0] - 2.0 * pNow[o + 0] + pMinus[o + 0]) * invEps2
					aWorld[o + 1] = (pPlus[o + 1] - 2.0 * pNow[o + 1] + pMinus[o + 1]) * invEps2
					aWorld[o + 2] = (pPlus[o + 2] - 2.0 * pNow[o + 2] + pMinus[o + 2]) * invEps2
				}

				val hyRad = hmdYawDeg * PI / 180.0
				val qHead = Quaternion(cos(0.5 * hyRad).toFloat(), 0f, sin(0.5 * hyRad).toFloat(), 0f)
				head.position = Vector3(hmdNow[0].toFloat(), (hmdNow[1] + 0.10).toFloat(), hmdNow[2].toFloat())
				head.setRotation(qHead)
				head.dataTick()
				LAST_DATA_TICK_FIELD.setLong(head, timeNs)

				for (s in 0 until 9) {
					val tr = bodyTrackers[s] ?: continue
					val driftRad = yawDriftDeg[s] * PI / 180.0
					IkMath.rotYMat3(-driftRad, rYaw, 0)
					IkMath.mat3Mul(rYaw, 0, rTmp, s * 9, rDrifted, 0)
					val qTr = IkMath.mat3ToQuat(rDrifted, 0)
					tr.setRotation(qTr)

					// The tracker accepts chip-local acceleration. Its drifted
					// rotation carries that vector back into the measured world.
					val offset = s * 3
					IkMath.mat3MulTransVec(rTmp, s * 9, aWorld[offset], aWorld[offset + 1], aWorld[offset + 2], local)
					tr.setAcceleration(Vector3(local[0].toFloat(), local[1].toFloat(), local[2].toFloat()))
					tr.dataTick()
					LAST_DATA_TICK_FIELD.setLong(tr, timeNs)
				}

				bus.updateFromSkeleton(skeleton, timeNs)
				posture.updateFromSkeleton(skeleton, timeNs, bus, null)
				otpe.updateFromSkeleton(skeleton, timeNs, bus, posture)
				actuator.ingestPreHeadingFromSkeleton(skeleton, timeNs, bus, posture)
				lastUsed = actuator.stepHeading(publication ?: bgRef?.getLatestResult(), sessionStartS + t, dtS)
				if (runObserverEvery > 0 && step % runObserverEvery == 0) {
					actuator.runFastObserverCycleOnce(allowStationarySkip = false)
				}
				if (applyBones) {
					skeleton.updatePose()
					actuator.applyDownstream(skeleton, null)
				}
			}
		}

		fun publishSyntheticBg(
			psiBodyDeg: DoubleArray,
			obsBody: IntArray = IntArray(7) { 2 },
			sigmaBodyDeg: Double = 2.0,
			bodyDiagPrec: Double = 400.0,
			armMask: Int = 0,
			psiArmL: Double = 0.0,
			psiArmR: Double = 0.0,
			armDiagPrec: Double = 400.0,
			minEigBg: DoubleArray? = null,
		) {
			val bg = bgRef ?: error("bgRef not attached")
			val res = BackgroundReferenceEstimator.BackgroundReferenceResult()
			res.valid = true
			res.solveSeq = (publication?.solveSeq ?: 0L) + 1L
			res.rc = actuator.currentRc
			res.mountEpoch = bg.getCurrentMountEpoch()
			res.armEpoch[0] = bg.getArmEpoch(0)
			res.armEpoch[1] = bg.getArmEpoch(1)
			res.tPubSec = sessionStartS + (timeNs - 1_000_000_000L) * 1e-9
			res.tSolveSec = res.tPubSec
			res.windowEndTSec = res.tPubSec
			res.windowDurSec = 30.0
			res.topologyMode6T = !hasWaist
			res.hasLeftArm = hasLeft
			res.hasRightArm = hasRight
			res.lsPub7x7.fill(0.0)
			if (minEigBg != null) {
				minEigBg.copyInto(res.minEigBg, 0, 0, minOf(minEigBg.size, res.minEigBg.size))
				res.slipCleanBg.fill(true)
			}
			for (k in 0 until 7) {
				res.psiBgDeg[k] = psiBodyDeg[k]
				res.obsState[k] = obsBody[k]
				res.sigmaBgDeg[k] = if (obsBody[k] > 0) sigmaBodyDeg else 90.0
				if (obsBody[k] > 0) {
					res.lsPub7x7[k * 7 + k] = bodyDiagPrec
				}
			}
			res.armCtrlActiveMask = armMask
			res.armGuardHeldMask = 0
			res.solveEpoch = bg.solveEpoch()
			res.psiBgDeg[7] = psiArmL
			res.psiBgDeg[8] = psiArmR
			res.obsState[7] = if ((armMask and 1) != 0) 2 else 0
			res.obsState[8] = if ((armMask and 2) != 0) 2 else 0
			res.sigmaBgDeg[7] = if ((armMask and 1) != 0) 2.5 else 90.0
			res.sigmaBgDeg[8] = if ((armMask and 2) != 0) 2.5 else 90.0
			for (side in 0..1) {
				if (armMask and (1 shl side) == 0) continue
				res.armDiagPrec[side] = armDiagPrec
				res.armEvidenceSec[side] = res.tPubSec
				res.armCtrlSigmaDeg[side] = 2.5f
			}
			publication = res
		}

		fun shutdown() {
			actuator.shutdown()
			bgRef?.shutdown()
		}

		companion object {
			private val LAST_DATA_TICK_FIELD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }

			private fun makeTracker(id: Int, name: String, pos: TrackerPosition, isHmd: Boolean): Tracker {
				val tr = Tracker(
					device = null,
					id = id,
					name = name,
					trackerPosition = pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					allowReset = !isHmd,
					allowMounting = !isHmd,
				)
				tr.status = TrackerStatus.OK
				if (!isHmd) tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
				tr.setRotation(Quaternion.IDENTITY)
				return tr
			}
		}
	}

	@Test
	fun testExp1_7x7BodyGraphAndZeroArmAccelPullAcross9TAnd6T() {
		// 9T: body slots 0..6 recover yaw drift; arms 7..8 must stay 0.000 deg (zero E6/E7 accel pull).
		val rig9 = ActuatorRig(hasWaist = true, hasArms = true, attachBg = false)
		try {
			rig9.seedConvergedStraps()
			rig9.ampScale = 0.08
			val drift = doubleArrayOf(12.0, 12.0, 12.0, 14.0, -10.0, 14.0, -10.0, 25.0, -25.0)
			System.arraycopy(drift, 0, rig9.yawDriftDeg, 0, 9)
			// Use the live 3.5 s dispatch interval, including a complete slew
			// interval after the first ten seconds of reference collection.
			rig9.stepTicks(count = 2800, dtS = 0.005, runObserverEvery = 700)

			assertTrue(rig9.actuator.isOperational(rig9.skeleton), "HeadingActuator should be operational on 9T")
			assertTrue(rig9.actuator.getSvfUpdates() > 0, "Svf4FastObserver should complete updates")
			assertTrue(rig9.actuator.getMeanEdgeR() > 0.70, "Expected high body meanEdgeR, got ${rig9.actuator.getMeanEdgeR()}")
			assertTrue(
				rig9.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST) > 1.0,
				"Expected CHEST yaw recovery toward +12 deg, got ${rig9.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST)}",
			)
			assertEquals(0.0, rig9.actuator.getSvfObsDeg(IkDefaults.IMU_L_UA), 1e-9, "L_UA SVF4 obs must stay 0.0 (E6 deleted)")
			assertEquals(0.0, rig9.actuator.getSvfObsDeg(IkDefaults.IMU_R_UA), 1e-9, "R_UA SVF4 obs must stay 0.0 (E7 deleted)")
			assertEquals(0.0, rig9.actuator.getSvfNodeInfo(IkDefaults.IMU_L_UA), 1e-9, "L_UA node info must be 0.0")
			assertEquals(0.0, rig9.actuator.getSvfNodeInfo(IkDefaults.IMU_R_UA), 1e-9, "R_UA node info must be 0.0")
			assertEquals(0.0, rig9.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-9, "L_UA must have zero E6 accel pull")
			assertEquals(0.0, rig9.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-9, "R_UA must have zero E7 accel pull")
		} finally {
			rig9.shutdown()
		}

		// 6T: the displayed waist follows the single pelvis measurement.
		val rig6 = ActuatorRig(hasWaist = false, hasArms = false, attachBg = false)
		try {
			rig6.seedConvergedStraps()
			val seed = doubleArrayOf(11.0, 0.0, 11.0, 9.0, -8.0, 9.0, -8.0, 0.0, 0.0)
			rig6.actuator.seedRefEqualizeState(seed, isUprightStart = true)
			rig6.stepTicks(2)
			assertEquals(11.0, rig6.actuator.getAppliedYawDeg(1), 1e-12)
		} finally {
			rig6.shutdown()
		}
	}

	@Test
	fun testExp2_Unified18DegGazeDebounceAndExactHoldZeroBleed() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.0
			rig.stepTicks(count = 100, dtS = 0.005) // 0.5 s calm upright baseline
			assertFalse(rig.actuator.isSidewaysGaze(), "Straight gaze must not trigger sidewaysGaze")

			// 25 deg > 18 deg triggers sidewaysGaze immediately (0 ms onset) and holds for 0.40 s on return.
			rig.hmdYawDeg = 25.0
			rig.stepTicks(count = 10, dtS = 0.005)
			assertTrue(rig.actuator.isSidewaysGaze(), "Glance > 18 deg must trigger sidewaysGaze immediately")

			// Return straight for only 0.20 s (< 0.40 s trailing release hold): must still be true.
			rig.hmdYawDeg = 0.0
			rig.stepTicks(count = 40, dtS = 0.005)
			assertTrue(rig.actuator.isSidewaysGaze(), "0.20 s after returning straight must still hold (< 0.40 s debounce)")

			// Continue straight past 0.40 s (total 0.55 s): must clear cleanly.
			rig.stepTicks(count = 70, dtS = 0.005)
			assertFalse(rig.actuator.isSidewaysGaze(), "Returning HMD straight > 0.40 s must clear sidewaysGaze")

			// Exact 0.000 deg HOLD across quiet, non-upright, acyclic off-head, and pauseTracking.
			val seeded = doubleArrayOf(14.0, 14.0, 14.0, -12.0, 10.0, -12.0, 10.0, 9.0, -9.0)
			rig.actuator.seedRefEqualizeState(seeded, isUprightStart = true)
			val app = DoubleArray(9)
			val tgt = DoubleArray(9)

			// (a) Quiet standing (zero accel evidence)
			rig.ampScale = 0.0
			rig.stepTicks(count = 400, dtS = 0.005, runObserverEvery = 200)
			rig.actuator.getAppliedYawDegCopy(app)
			rig.actuator.getTargetYawDegCopy(tgt)
			for (k in 0 until 9) {
				assertEquals(seeded[k], app[k], 1e-6, "Quiet standing must hold slot $k with 0.000 deg bleed")
				assertEquals(seeded[k], tgt[k], 1e-6, "Quiet standing target must hold slot $k (0 strict_zero bleed)")
			}

			// (b) Non-upright / seated (HMD dropped 0.55 m)
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(count = 400, dtS = 0.005, runObserverEvery = 200)
			assertTrue(rig.actuator.isPausedPosture(), "Dropped HMD posture should enter paused posture")
			rig.actuator.getAppliedYawDegCopy(app)
			for (k in 0 until 9) {
				assertEquals(seeded[k], app[k], 1e-6, "Non-upright posture must hold slot $k at 0.000 deg bleed")
			}

			// (c) Acyclic posture.hmdOffHead hold
			rig.hmdYOffsetM = 0.0
			rig.posture.setHmdOffHead(true)
			rig.stepTicks(count = 200, dtS = 0.005, runObserverEvery = 100)
			rig.actuator.getAppliedYawDegCopy(app)
			for (k in 0 until 9) {
				assertEquals(seeded[k], app[k], 1e-6, "Acyclic posture.hmdOffHead must hold slot $k")
			}
			rig.posture.setHmdOffHead(false)

			// (d) Drift-aware sidewaysGazeBg: raw chest at 0 deg, true chest drift +24 deg, HMD at +24 deg (straight in world)
			rig.actuator.onFullReset()
			rig.ampScale = 0.08
			rig.hmdYawDeg = 24.0
			val bgPsi = DoubleArray(7) { 24.0 }
			rig.publishSyntheticBg(psiBodyDeg = bgPsi)
			rig.stepTicks(count = 700, dtS = 0.005) // 3.5 s (2.4 s upright EMA warmup + 1.1 s slew)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST) > 0.5,
				"Drift-aware sidewaysGazeBg must allow +24 deg CHEST BgRef recovery when HMD aligns with drifted chest",
			)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testExp3_SingleThetaAppPreBgShadowDecouplingAndClearBackgroundDelta() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(count = 500, dtS = 0.005) // 2.5 s active upright prewarm (past 2.4 s upright EMA)

			val bgBody = doubleArrayOf(15.0, 15.0, 15.0, 16.0, -14.0, 16.0, -14.0)
			rig.publishSyntheticBg(
				psiBodyDeg = bgBody,
				armMask = 2, // right arm controller active
				psiArmR = 18.0,
			)
			rig.stepTicks(count = 400, dtS = 0.005) // 2.0 s @ 200 Hz

			assertTrue(rig.actuator.getBgSolvesApplied() >= 1, "BgRef publish must be applied")
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST) > 0.5,
				"Expected CHEST thetaApp to slew toward +15 deg, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST)}",
			)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) > 0.5,
				"Expected R_UA thetaApp to slew toward +18 deg, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)}",
			)
			assertEquals(
				0.0,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA),
				1e-9,
				"Inactive L_UA must remain 0.000 deg",
			)

			// CRITICAL 234658 OME decoupling: pre-BgRef shadow thetaOnlineDeg[0..6] must stay strictly 0.000 deg!
			val onlineCopy = DoubleArray(9)
			rig.actuator.getOnlineAppliedYawDegCopy(onlineCopy)
			for (k in 0 until 7) {
				assertEquals(
					0.0,
					rig.actuator.getOnlineAppliedYawDeg(k),
					1e-9,
					"Pre-BgRef thetaOnlineDeg[$k] must stay decoupled from BgRef (OME 234658)",
				)
				assertEquals(0.0, onlineCopy[k], 1e-9)
			}

			// clearBackgroundDelta() must cleanly revert thetaApp[0..6] -> thetaOnline and arms -> 0.0
			rig.actuator.clearBackgroundDelta()
			for (k in 0 until 7) {
				assertEquals(
					rig.actuator.getOnlineAppliedYawDeg(k),
					rig.actuator.getAppliedYawDeg(k),
					1e-9,
					"clearBackgroundDelta must revert body slot $k to thetaOnline",
				)
			}
			assertEquals(0.0, rig.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-9)
			assertEquals(0.0, rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-9)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testMountingOnlyBumplessContinuityVsYawAndFullReset() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = false)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.0
			val seeded = doubleArrayOf(12.0, 12.0, 12.0, -9.0, 8.0, -9.0, 8.0, 6.0, -6.0)
			rig.actuator.seedRefEqualizeState(seeded, isUprightStart = true)

			// MOUNTING_ONLY (yawResetIncluded = false): exact 0.000 deg bumpless preservation
			rig.actuator.onMountingReset(yawResetIncluded = false)
			for (k in 0 until 9) {
				assertEquals(seeded[k], rig.actuator.getAppliedYawDeg(k), 1e-9, "MOUNTING_ONLY must preserve thetaApp[$k]")
			}
			for (k in 0 until 7) {
				assertEquals(seeded[k], rig.actuator.getOnlineAppliedYawDeg(k), 1e-9, "MOUNTING_ONLY must preserve thetaOnline[$k]")
			}
			rig.stepTicks(count = 100, dtS = 0.005)
			for (k in 0 until 9) {
				assertEquals(seeded[k], rig.actuator.getAppliedYawDeg(k), 1e-6, "Post-MOUNTING_ONLY quiet ticks must remain bumpless")
			}

			// onYawReset(): zeroes applied and online yaw
			rig.actuator.onYawReset()
			for (k in 0 until 9) {
				assertEquals(0.0, rig.actuator.getAppliedYawDeg(k), 1e-9, "onYawReset must zero slot $k")
			}

			// onFullReset(): zeroes applied and online yaw
			rig.actuator.seedRefEqualizeState(seeded, isUprightStart = true)
			rig.actuator.onFullReset()
			for (k in 0 until 9) {
				assertEquals(0.0, rig.actuator.getAppliedYawDeg(k), 1e-9, "onFullReset must zero slot $k")
			}
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testEventCOmYawCompSubtractionBoneRigidityAndPauseRingFlush() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(count = 160, dtS = 0.005)

			// Event C: latch +10 deg om_yaw_comp on CHEST via YawGaugeLedger, then publish raw psiBg=+10 deg.
			// Effective residual psiEff = 10 - 10 = 0 deg -> actuator must NOT double-count!
			rig.ledger.setMHatRad(IkDefaults.IMU_CHEST, 10.0 * PI / 180.0)
			rig.ledger.onYawReset()
			assertEquals(10.0 * PI / 180.0, rig.ledger.getOmYawCompRad(IkDefaults.IMU_CHEST), 1e-9)
			rig.publishSyntheticBg(psiBodyDeg = doubleArrayOf(0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0))
			rig.stepTicks(count = 300, dtS = 0.005)
			assertTrue(
				abs(rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST)) < 0.25,
				"Event C om_yaw_comp subtraction must prevent 2x mount double-count, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST)}",
			)

			// Pure SO(3) bone apply: 0.000000 mm stretch & copyHighConfSlewFlags smoke
			val seeded = doubleArrayOf(15.0, 15.0, 15.0, -18.0, 12.0, -18.0, 12.0, 10.0, -10.0)
			rig.actuator.seedRefEqualizeState(seeded, isUprightStart = true)
			val highConf = BooleanArray(7)
			rig.actuator.copyHighConfSlewFlags(highConf)

			val bones = arrayOf(
				rig.skeleton.hipBone,
				rig.skeleton.waistBone,
				rig.skeleton.chestBone,
				rig.skeleton.upperChestBone,
				rig.skeleton.leftUpperLegBone,
				rig.skeleton.rightUpperLegBone,
				rig.skeleton.leftLowerLegBone,
				rig.skeleton.rightLowerLegBone,
				rig.skeleton.leftUpperArmBone,
				rig.skeleton.rightUpperArmBone,
			)
			rig.skeleton.updatePose()
			val lenBefore = DoubleArray(bones.size) { i ->
				val p = bones[i].getPosition()
				val t = bones[i].getTailPosition()
				val dx = (t.x - p.x).toDouble()
				val dy = (t.y - p.y).toDouble()
				val dz = (t.z - p.z).toDouble()
				sqrt(dx * dx + dy * dy + dz * dz)
			}
			rig.actuator.applyDownstream(rig.skeleton, null)
			var maxStretchMm = 0.0
			for (i in bones.indices) {
				val p = bones[i].getPosition()
				val t = bones[i].getTailPosition()
				val dx = (t.x - p.x).toDouble()
				val dy = (t.y - p.y).toDouble()
				val dz = (t.z - p.z).toDouble()
				val lenAfter = sqrt(dx * dx + dy * dy + dz * dz)
				maxStretchMm = max(maxStretchMm, abs(lenAfter - lenBefore[i]) * 1000.0)
			}
			assertTrue(maxStretchMm < 1e-4, "Pure SO(3) bone apply must keep 0.000000 mm stretch, got $maxStretchMm mm")

			// pauseTracking freeze + < 0.15 s brief-pause ring flush
			rig.ampScale = 1.0
			rig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(0.0, rig.actuator.refreshSnapshot().bufferFillSec, "Reset transients must be excluded")
			rig.stepTicks(count = 300, dtS = 0.005) // 1.5 s reset warmup, then 0.5 s of settled data
			rig.actuator.refreshSnapshot()
			assertTrue(rig.actuator.lastSnapshot.bufferFillSec > 0.2, "Expected non-empty 25 Hz ring before pause")
			val yawBeforePause = DoubleArray(9)
			rig.actuator.getAppliedYawDegCopy(yawBeforePause)

			rig.actuator.onPauseTrackingChanged(true)
			rig.stepTicks(count = 12, dtS = 0.005) // 60 ms (< 0.15 s brief pause)
			for (k in 0 until 9) {
				assertEquals(yawBeforePause[k], rig.actuator.getAppliedYawDeg(k), 1e-9, "Paused yaw[$k] must stay frozen")
			}
			rig.actuator.onPauseTrackingChanged(false)
			rig.actuator.refreshSnapshot()
			assertEquals(
				0.0,
				rig.actuator.lastSnapshot.bufferFillSec,
				1e-9,
				"Unpause after < 0.15 s pause must flush 25 Hz ring",
			)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun finalDirectionAndSignedCrossing() {
		for (sign in doubleArrayOf(-1.0, 1.0)) {
			val held = sign * 4.0
			assertEquals(held, HeadingActuator.fastTarget(held, sign * 5.0, 1.0, 0.0, 0.0))
			assertEquals(0.0, HeadingActuator.fastTarget(sign * 6.16, -sign * 5.0, 1.0, 1.0, 0.0), 1e-10)
			assertEquals(held, HeadingActuator.fastTarget(held, 0.0, 0.0, 1.0, 0.0))
			assertEquals(-179.0 * sign, HeadingActuator.fastTarget(179.0 * sign, -179.0 * sign, 1.0, 0.0, 0.0), 1e-9)
		}
	}

	@Test
	fun missingShinLeavesTheOtherBranchConnected() {
		val graph = BodyHeading()
		for (e in BodyHeading.edges) {
			graph.info[e] = 100.0
			graph.weight[e] = 1.0
		}
		graph.weight[4] = 0.0
		graph.delta[8] = 0.03
		graph.delta[3] = 0.30
		graph.delta[5] = 0.45
		assertEquals(0x5f, graph.solve(0.5, 120.0, 0.1))
		assertEquals(0.48, graph.yaw[0], 1e-7)
		assertEquals(1.23, graph.yaw[6], 1e-7)
		assertEquals(0, graph.solve(0.5, 0.0, 0.1))
	}

	@Test
	fun lossOfOneSourceHoldsTheReachedAngleAndMountOnlyPreservesBothTrajectories() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			val turns = DoubleArray(7) { 12.0 }
			rig.publishSyntheticBg(turns, armMask = 1, psiArmL = 15.0)
			rig.publication!!.apply {
				armGuardHeldMask = 1
				armCtrlActiveMask = 0
				armDiagPrec[0] = 0.0
				armEvidenceSec[0] = Double.NEGATIVE_INFINITY
			}
			rig.stepTicks(250)
			val reached = rig.actuator.getAppliedYawDeg(5)
			assertTrue(reached > 0.0)
			assertEquals(0.0, rig.actuator.getAppliedYawDeg(7))
			rig.publishSyntheticBg(turns, IntArray(7) { if (it == 5) 0 else 2 })
			rig.stepTicks(100)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(5))
			assertTrue(rig.actuator.getAppliedYawDeg(6) > reached)
			rig.actuator.onMountingReset(false)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(5))
			assertEquals(0.0, rig.actuator.getOnlineAppliedYawDeg(5))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun completedObservationCannotCrossReset() {
		val rig = ActuatorRig()
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.yawDriftDeg.fill(12.0)
			rig.stepTicks(1600)
			assertTrue(rig.actuator.runFastObserverCycleOnce(false))
			rig.actuator.onYawReset()
			rig.stepTicks(600)
			assertEquals(0L, rig.actuator.getSvfUpdates())
			assertEquals(0.0, rig.actuator.getAppliedYawDeg(2))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testWoodburyInfoPredict7x7AccuracyAndZeroAlloc() {
		val n = 7
		val lPost = DoubleArray(n * n)
		val qDiag = doubleArrayOf(0.04, 0.05, 0.02, 0.09, 0.09, 0.12, 0.12)
		// Construct a well-conditioned coupled SPD 7x7 precision matrix.
		for (i in 0 until n) {
			lPost[i * n + i] = 2.0 + 0.3 * i
			if (i + 1 < n) {
				lPost[i * n + (i + 1)] = -0.35
				lPost[(i + 1) * n + i] = -0.35
			}
		}
		lPost[0 * n + 2] = -0.25
		lPost[2 * n + 0] = -0.25

		val outLPred = DoubleArray(n * n)
		val workM = DoubleArray(n * n)
		val workLm = DoubleArray(n * n)
		val workY = DoubleArray(n * n)
		assertTrue(
			IkMath.woodburyInfoPredictInPlace(n, lPost, qDiag, outLPred, workM, workLm, workY),
			"woodburyInfoPredictInPlace(7) must succeed on SPD input",
		)

		// Verify exact identity: outLPred * (L_post^-1 + diag(qDiag)) == I_7
		val lInv = DoubleArray(n * n)
		val rhs = DoubleArray(n)
		val col = DoubleArray(n)
		val chol = DoubleArray(n * n)
		for (j in 0 until n) {
			rhs.fill(0.0)
			rhs[j] = 1.0
			assertTrue(IkMath.solveSpdCholeskyInPlace(n, lPost, rhs, col, chol))
			for (i in 0 until n) lInv[i * n + j] = col[i]
		}
		for (i in 0 until n) lInv[i * n + i] += qDiag[i]

		var maxErr = 0.0
		for (i in 0 until n) {
			for (j in 0 until n) {
				var sum = 0.0
				for (k in 0 until n) sum += outLPred[i * n + k] * lInv[k * n + j]
				val expect = if (i == j) 1.0 else 0.0
				maxErr = max(maxErr, abs(sum - expect))
			}
		}
		assertTrue(maxErr < 1e-10, "Woodbury 7x7 inverse check failed: maxErr=$maxErr")

		// Zero-allocation check over 1,000 calls via ThreadMXBean
		val bean = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (bean != null && bean.isThreadAllocatedMemorySupported) {
			val tid = Thread.currentThread().id
			repeat(200) {
				IkMath.woodburyInfoPredictInPlace(n, lPost, qDiag, outLPred, workM, workLm, workY)
			}
			val b0 = bean.getThreadAllocatedBytes(tid)
			repeat(1000) {
				IkMath.woodburyInfoPredictInPlace(n, lPost, qDiag, outLPred, workM, workLm, workY)
			}
			val b1 = bean.getThreadAllocatedBytes(tid)
			assertEquals(0L, b1 - b0, "IkMath.woodburyInfoPredictInPlace(7) must allocate 0 B")
		}
	}

	@Test
	fun testSingleTickShoulderReadyFlickerRecoversWithinSameSolveSeq() {
		// Invariant: a transient 1-tick shoulderReady=false flicker holds on that tick
		// and re-arms cleanly within the same solveSeq once cleared, while sustained
		// chest loss (>= 0.25 s) still retires the solve permanently.
		// Tier 1 (parallel-safe, <= 1 core, < 128 MB RAM).
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(count = 500, dtS = 0.005)
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 18.0)
			rig.stepTicks(count = 100, dtS = 0.005)

			val beforeFlicker = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(beforeFlicker > 0.0, "R_UA should start advancing before flicker, got $beforeFlicker")

			// 1-tick chest credibility flicker (> 35 deg) on the same solveSeq: hold on flicker tick.
			val pub = rig.publication!!
			val origChest = pub.psiBgDeg[IkDefaults.IMU_CHEST]
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = 40.0
			rig.stepTicks(count = 1, dtS = 0.005)
			assertEquals(
				beforeFlicker,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Arm must hold on the shoulderReady=false flicker tick",
			)

			// Flicker clears on the exact same solveSeq: arm must resume advancing cleanly.
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = origChest
			rig.stepTicks(count = 100, dtS = 0.005)
			val afterRecovery = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(
				afterRecovery > beforeFlicker + 0.1,
				"Arm must resume within same solveSeq after 1-tick flicker ($beforeFlicker -> $afterRecovery)",
			)

			// Sustained chest loss (0.30 s >= 0.25 s) must retire the solve permanently.
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = 40.0
			rig.stepTicks(count = 60, dtS = 0.005)
			assertEquals(afterRecovery, rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = origChest
			rig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				afterRecovery,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Sustained chest loss must keep the retired solve held until a new solve arrives",
			)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testLaggedObsBridgedDoesNotWipeDisplayFastMaskAndZeroCrossingClampHolds() {
		// Invariant: (1) a barely-non-reducing lagged OBS_BRIDGED estimate must not enter
		// fusionMask or wipe displayFastMask when fresh SVF4 requests a larger same-sign step;
		// (2) backgroundStep's fresh-fast boundary clamp stays active across a zero-crossing.
		// Tier 1 (parallel-safe, <= 1 core, < 128 MB RAM).
		val rig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.10
			rig.actuator.seedRefEqualizeState(
				doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -15.85, 0.0, 0.0),
				isUprightStart = true,
			)
			rig.yawDriftDeg[IkDefaults.IMU_R_SHIN] = -21.41
			rig.stepTicks(count = 2800, dtS = 0.005, runObserverEvery = 2800)

			// Publish lagged OBS_BRIDGED at -15.97 (0.12 deg past -15.85, non-reducing) with high precision.
			val obsBody = IntArray(7) {
				if (it == IkDefaults.IMU_R_SHIN) BackgroundReferenceEstimator.OBS_BRIDGED else BackgroundReferenceEstimator.OBS_OBSERVED
			}
			val psiBody = DoubleArray(7) { if (it == IkDefaults.IMU_R_SHIN) -15.97 else 0.0 }
			rig.publishSyntheticBg(psiBodyDeg = psiBody, obsBody = obsBody, sigmaBodyDeg = 1.0, bodyDiagPrec = 4000.0)
			rig.stepTicks(count = 1, dtS = 0.005)

			val target = DoubleArray(9)
			rig.actuator.getTargetYawDegCopy(target)
			assertTrue(
				target[IkDefaults.IMU_R_SHIN] < -20.0,
				"Fresh SVF4 target must survive lagged OBS_BRIDGED, got target=${target[IkDefaults.IMU_R_SHIN]}",
			)
			rig.stepTicks(count = 399, dtS = 0.005)
			val reached = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)
			assertTrue(
				reached < -16.6,
				"R_SH must continue slewing toward fresh -21.41 instead of trapping at -15.97, got $reached",
			)
		} finally {
			rig.shutdown()
		}

		// Part 2: zero-crossing clamp in backgroundStep stays active after crossing 0.0.
		val crossRig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			crossRig.seedConvergedStraps()
			crossRig.ampScale = 0.10
			crossRig.actuator.seedRefEqualizeState(
				doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0),
				isUprightStart = true,
			)
			crossRig.yawDriftDeg[IkDefaults.IMU_R_SHIN] = 0.4
			crossRig.stepTicks(count = 2800, dtS = 0.005, runObserverEvery = 2800)
			crossRig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7) { if (it == IkDefaults.IMU_R_SHIN) 20.0 else 0.0 },
				sigmaBodyDeg = 2.5,
			)
			crossRig.stepTicks(count = 1, dtS = 0.005)
			val boundary = crossRig.actuator.getSvfObsDeg(IkDefaults.IMU_R_SHIN)
			assertTrue(boundary > 0.1, "Expected positive fresh boundary across zero, got $boundary")
			repeat(180) {
				crossRig.stepTicks(count = 1, dtS = 0.005)
				assertTrue(
					crossRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN) <= boundary + 1e-9,
					"Zero-crossing reduction must stay clamped at fresh boundary $boundary, got ${crossRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)}",
				)
			}
			assertEquals(boundary, crossRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN), 1e-9)
		} finally {
			crossRig.shutdown()
		}
	}

	/**
	 * Invariant: BodyHeading.strapWeights loop ramp uses C^1 smoothstep(0.0, 1.5, min(E0, E1, E8)),
	 * returning 0.0 at 0.0, < 1e-5 at 0.001 noise, smoothstep(0.05/1.5) at 0.05, 0.5*torsoSupport
	 * at 0.75, full torsoSupport at >= 1.5, and 0.0 on NaN.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testBodyHeadingStrapWeightsMinEigFloor() {
		val out = DoubleArray(7)
		val zero = DoubleArray(9) { 0.0 }
		BodyHeading.strapWeights(zero, hasWaist = true, out = out, torsoSupport = 1.0)
		assertEquals(1.0, out[IkDefaults.IMU_CHEST], 1e-12)
		assertEquals(0.0, out[IkDefaults.IMU_HIP], 1e-12, "Zero minEig must give 0.0 HIP strapWeight")
		assertEquals(0.0, out[IkDefaults.IMU_WAIST], 1e-12, "Zero minEig must give 0.0 WAIST strapWeight")
		for (k in 3..6) assertEquals(0.0, out[k], 1e-12, "Leg slot $k must inherit 0.0 torso strapWeight")

		val noise = DoubleArray(9) { 0.001 }
		BodyHeading.strapWeights(noise, hasWaist = true, out = out, torsoSupport = 1.0)
		assertTrue(out[IkDefaults.IMU_HIP] > 0.0 && out[IkDefaults.IMU_HIP] < 1e-5, "0.001 noise must be < 1e-5, got ${out[IkDefaults.IMU_HIP]}")
		assertTrue(out[IkDefaults.IMU_WAIST] > 0.0 && out[IkDefaults.IMU_WAIST] < 1e-5, "0.001 noise must be < 1e-5, got ${out[IkDefaults.IMU_WAIST]}")

		val low = DoubleArray(9) { 0.05 }
		BodyHeading.strapWeights(low, hasWaist = true, out = out, torsoSupport = 1.0)
		val expectLow = PostureAndStandingState.smoothstep(0.05 / BodyHeading.LOOP_STRAP_EIG_HI)
		assertEquals(expectLow, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(expectLow, out[IkDefaults.IMU_WAIST], 1e-12)

		val mid = doubleArrayOf(0.75, 0.75, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 0.75)
		BodyHeading.strapWeights(mid, hasWaist = true, out = out, torsoSupport = 0.85)
		assertEquals(0.5 * 0.85, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(0.5 * 0.85, out[IkDefaults.IMU_WAIST], 1e-12)
		assertEquals(0.5 * 0.85, out[IkDefaults.IMU_L_THIGH], 1e-12)

		val atHi = doubleArrayOf(1.5, 1.5, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 1.5)
		BodyHeading.strapWeights(atHi, hasWaist = true, out = out, torsoSupport = 0.85)
		assertEquals(0.85, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(0.85, out[IkDefaults.IMU_WAIST], 1e-12)
		assertEquals(0.85, out[IkDefaults.IMU_L_THIGH], 1e-12)

		val aboveHi = doubleArrayOf(2.99, 12.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 2.99)
		BodyHeading.strapWeights(aboveHi, hasWaist = true, out = out, torsoSupport = 0.85)
		assertEquals(0.85, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(1.0, out[IkDefaults.IMU_WAIST], 1e-12)

		val withNan = doubleArrayOf(Double.NaN, 5.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 5.0)
		BodyHeading.strapWeights(withNan, hasWaist = true, out = out, torsoSupport = 1.0)
		assertEquals(0.0, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(0.0, out[IkDefaults.IMU_WAIST], 1e-12)

		BodyHeading.strapWeights(atHi, hasWaist = true, out = out, torsoSupport = Double.NaN)
		assertEquals(0.0, out[IkDefaults.IMU_HIP], 1e-12)
		assertEquals(0.0, out[IkDefaults.IMU_WAIST], 1e-12)
	}

	/**
	 * Invariant: HeadingActuator.blendBody is decoupled from fast Svf4FastObserver.torsoSupport,
	 * so OBS_BRIDGED and isReducing are not unlocked on unconverged torso (minEig < 3.0 / < 12.0)
	 * even when fast torsoSupport is near 1.0.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testBlendBodyDecoupledFromFastTorsoSupport() {
		val rig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			rig.otpe.onMountingOrFullReset()
			rig.ampScale = 0.10
			val seeded = doubleArrayOf(12.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
			rig.yawDriftDeg[IkDefaults.IMU_HIP] = 12.0
			rig.yawDriftDeg[IkDefaults.IMU_WAIST] = 12.0
			rig.actuator.seedRefEqualizeState(seeded, isUprightStart = true)
			rig.stepTicks(count = 4000, dtS = 0.005, runObserverEvery = 1000)
			rig.stepTicks(count = 1, dtS = 0.005)

			val obsField = HeadingActuator::class.java.getDeclaredField("observation").apply { isAccessible = true }
			val obs = obsField.get(rig.actuator) as? Svf4FastObserver.Result
			assertTrue(obs != null && obs.torsoSupport > 0.9, "Expected strong fast torsoSupport > 0.9, got ${obs?.torsoSupport}")

			val onlineEig = DoubleArray(9)
			rig.otpe.copyOnlineGreenMinEig9(onlineEig)
			assertEquals(0.0, onlineEig[0], 1e-9, "E0 must remain unconverged online")
			assertEquals(0.0, onlineEig[1], 1e-9, "E1 must remain unconverged online")
			assertEquals(0.0, onlineEig[8], 1e-9, "E8 must remain unconverged online")

			// Case A: OBS_BRIDGED at +25 deg with minEigBg = 2.0 (< 3.0, >= 1.5) must NOT unlock HIP/WAIST.
			val eigUnconverged = doubleArrayOf(2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0)
			rig.publishSyntheticBg(
				psiBodyDeg = doubleArrayOf(25.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				obsBody = intArrayOf(
					BackgroundReferenceEstimator.OBS_BRIDGED,
					BackgroundReferenceEstimator.OBS_BRIDGED,
					BackgroundReferenceEstimator.OBS_OBSERVED,
					0,
					0,
					0,
					0,
				),
				sigmaBodyDeg = 2.0,
				bodyDiagPrec = 4000.0,
				minEigBg = eigUnconverged,
			)
			rig.stepTicks(count = 400, dtS = 0.005)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_HIP) < 13.0,
				"OBS_BRIDGED must not unlock unconverged HIP via fast torsoSupport, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_HIP)}",
			)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_WAIST) < 13.0,
				"OBS_BRIDGED must not unlock unconverged WAIST via fast torsoSupport, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_WAIST)}",
			)

			// Case B: isReducing OBS_OBSERVED toward 0 deg with minEigBg = 4.0 (strap < 1.0) must NOT unlock reduction.
			val eigPartial = doubleArrayOf(4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0)
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = intArrayOf(
					BackgroundReferenceEstimator.OBS_OBSERVED,
					BackgroundReferenceEstimator.OBS_OBSERVED,
					BackgroundReferenceEstimator.OBS_OBSERVED,
					0,
					0,
					0,
					0,
				),
				sigmaBodyDeg = 2.0,
				bodyDiagPrec = 4000.0,
				minEigBg = eigPartial,
			)
			rig.stepTicks(count = 400, dtS = 0.005)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_HIP) > 11.0,
				"isReducing must not unlock partially converged HIP via fast torsoSupport, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_HIP)}",
			)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_WAIST) > 11.0,
				"isReducing must not unlock partially converged WAIST via fast torsoSupport, got ${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_WAIST)}",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Invariant: Svf4FastObserver torsoSupport is gated by min(roomInfo, E8, min(E0, E1)) over
	 * [MIN_EDGE_INFO = 180.0, FULL_EDGE_INFO = 281.25], returning 0.0 at <= 180.0, 0.5 at 230.625,
	 * and 1.0 at >= 281.25 for ideal closure and consistency.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testSvf4FastObserverYawInfoGate() {
		val scale = 6.0 * IkDefaults.DEG_TO_RAD
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(180.0, 400.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(400.0, 180.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(400.0, 400.0, 180.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(120.0, 400.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.5, Svf4FastObserver.torsoLoopSupport(230.625, 400.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.5, Svf4FastObserver.torsoLoopSupport(400.0, 230.625, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.5, Svf4FastObserver.torsoLoopSupport(400.0, 400.0, 230.625, 0.0, 0.98, scale), 1e-12)
		assertEquals(1.0, Svf4FastObserver.torsoLoopSupport(281.25, 400.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(1.0, Svf4FastObserver.torsoLoopSupport(500.0, 500.0, 500.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.25, Svf4FastObserver.torsoLoopSupport(230.625, 400.0, 400.0, scale, 0.98, scale), 1e-12)
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(Double.NaN, 400.0, 400.0, 0.0, 0.98, scale), 1e-12)
		assertEquals(0.0, Svf4FastObserver.torsoLoopSupport(400.0, 0.0, 400.0, 0.0, 0.98, scale), 1e-12)
	}

	/**
	 * Invariant: (1) CHEST/HIP gain ramps smoothly from 0.0 at local=135.0 to 0.80 at
	 * local=180.0 with zero discontinuity across 180.0 and exact C5 gain for local>=180.0;
	 * (2) brief pause (5 s <= MAX_CAL_PAUSE_S = 10 s) freezes active integration and still
	 * calibrates within 60 s wall age, while long pause (70 s > 10 s) rejects stale baseline writes.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testSvf4FastObserverSmoothGainRampAndPauseFrozenCalWindow() {
		for (slot in intArrayOf(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST)) {
			assertEquals(0.0, Svf4FastObserver.nodeGain(slot, 90.0, 90.0, 1.0), 1e-12)
			assertEquals(0.0, Svf4FastObserver.nodeGain(slot, 134.99, 250.0, 1.0), 1e-12)
			assertEquals(0.0, Svf4FastObserver.nodeGain(slot, 135.0, 250.0, 1.0), 1e-12)
			val justAboveFloor = Svf4FastObserver.nodeGain(slot, 135.5, 250.0, 1.0)
			assertTrue(
				justAboveFloor > 0.0 && justAboveFloor < 0.02,
				"Slot $slot must start smoothly above 135.0, got $justAboveFloor",
			)
			val below180 = Svf4FastObserver.nodeGain(slot, 179.5, 260.0, 1.0)
			val at180 = Svf4FastObserver.nodeGain(slot, 180.0, 260.0, 1.0)
			val above180 = Svf4FastObserver.nodeGain(slot, 180.5, 260.0, 1.0)
			assertEquals(0.80, at180, 1e-12, "Slot $slot must preserve exact C5 gain 0.80 at local=180.0")
			assertTrue(abs(at180 - below180) < 0.02, "Slot $slot cliff below 180: $below180 -> $at180")
			assertTrue(abs(above180 - at180) < 0.02, "Slot $slot cliff above 180: $at180 -> $above180")
			assertEquals(1.0, Svf4FastObserver.nodeGain(slot, 195.0, 260.0, 1.0), 1e-12)
			var prev = 0.0
			for (step in 135..260) {
				val local = step.toDouble()
				val room = if (slot == IkDefaults.IMU_CHEST) local else 260.0
				val g = Svf4FastObserver.nodeGain(slot, local, room, 1.0)
				assertTrue(g >= prev - 1e-12, "Slot $slot gain must be non-decreasing at local=$local")
				assertTrue(g - prev < 0.03, "Slot $slot gain discontinuity at local=$local: ${g - prev}")
				prev = g
			}
			assertEquals(1.0, Svf4FastObserver.nodeGain(slot, 260.0, 260.0, 1.0), 1e-12)
		}
		assertEquals(0.0, Svf4FastObserver.nodeGain(IkDefaults.IMU_L_SHIN, 180.0, 250.0, 1.0), 1e-12)
		val limbPartial = Svf4FastObserver.nodeGain(IkDefaults.IMU_L_SHIN, 300.0, 150.0, 1.0)
		assertTrue(limbPartial > 0.1 && limbPartial < 0.5, "Limb partial-room cap out of range: $limbPartial")

		// (a) Brief pause (5 s <= MAX_CAL_PAUSE_S = 10 s) after 5 s active: freezes integration
		// and still calibrates once active elapsed reaches >= 10 s within 60 s wall age.
		val briefRig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = false)
		try {
			briefRig.seedConvergedStraps()
			briefRig.ampScale = 0.08
			briefRig.yawDriftDeg.fill(10.0)
			briefRig.actuator.onFullReset(headingAligned = true)
			briefRig.stepTicks(count = 1000, dtS = 0.005)
			briefRig.actuator.onPauseTrackingChanged(true)
			briefRig.timeNs += 5_000_000_000L
			briefRig.actuator.onPauseTrackingChanged(false)
			// Only 3 s active after unpause (8 s total active < 10 s, 13 s wall): must NOT lock yet.
			briefRig.stepTicks(count = 600, dtS = 0.005, runObserverEvery = 600)
			briefRig.stepTicks(count = 1, dtS = 0.005)
			assertFalse(briefRig.actuator.isCalLocked(), "Brief pause must freeze active elapsed below 10 s")
			// Add 6 s more active (14 s total active >= 10 s, 19 s wall <= 60 s): must lock cleanly.
			briefRig.stepTicks(count = 1200, dtS = 0.005, runObserverEvery = 600)
			briefRig.stepTicks(count = 1, dtS = 0.005)
			assertTrue(briefRig.actuator.isCalLocked(), "Brief 5 s pause within 60 s wall age must still calibrate")
		} finally {
			briefRig.shutdown()
		}

		// (b) Long pause (70 s > MAX_CAL_PAUSE_S = 10 s) after 5 s active: rejects stale baseline writes.
		val longRig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = false)
		try {
			longRig.seedConvergedStraps()
			longRig.ampScale = 0.08
			longRig.yawDriftDeg.fill(10.0)
			longRig.actuator.onFullReset(headingAligned = true)
			longRig.stepTicks(count = 1000, dtS = 0.005)
			longRig.actuator.onPauseTrackingChanged(true)
			longRig.timeNs += 70_000_000_000L
			longRig.actuator.onPauseTrackingChanged(false)
			longRig.stepTicks(count = 2800, dtS = 0.005, runObserverEvery = 700)
			longRig.stepTicks(count = 1, dtS = 0.005)
			assertFalse(longRig.actuator.isCalLocked(), "Long 70 s pause must reject stale baseline zero writes")
		} finally {
			longRig.shutdown()
		}
	}

	/**
	 * Invariant (134932 regression): an edge unseen before a 70 s pause must NOT adopt its
	 * post-pause drifted angle as a zero reference baseline once it becomes observed.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testLongPauseBlocksUnseenEdgeZeroBaselineAdoption() {
		val rig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = false)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.10
			rig.yawDriftDeg.fill(0.0)
			rig.bodyTrackers[IkDefaults.IMU_R_SHIN]!!.status = TrackerStatus.TIMED_OUT
			rig.actuator.onFullReset(headingAligned = true)
			rig.stepTicks(count = 3600, dtS = 0.005, runObserverEvery = 900)
			rig.stepTicks(count = 1, dtS = 0.005)
			assertTrue(rig.actuator.isCalLocked(), "Healthy edges must calibrate while R_SHIN is unseen")

			// 70 s pause: physical wall age exceeds CAL_WINDOW_MAX_S and MAX_CAL_PAUSE_S.
			rig.actuator.onPauseTrackingChanged(true)
			rig.timeNs += 70_000_000_000L
			rig.actuator.onPauseTrackingChanged(false)

			// Unseen R_SHIN returns with +18 deg drift: must NOT be adopted as zero baseline.
			rig.bodyTrackers[IkDefaults.IMU_R_SHIN]!!.status = TrackerStatus.OK
			rig.yawDriftDeg[IkDefaults.IMU_R_SHIN] = 18.0
			rig.stepTicks(count = 3600, dtS = 0.005, runObserverEvery = 900)
			rig.stepTicks(count = 1, dtS = 0.005)
			assertTrue(
				rig.actuator.getSvfObsDeg(IkDefaults.IMU_R_SHIN) > 12.0,
				"Unseen edge after 70 s pause must not adopt +18 deg drift as zero, got obs=${rig.actuator.getSvfObsDeg(IkDefaults.IMU_R_SHIN)}",
			)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN) > 2.0,
				"Unseen edge after 70 s pause must recover drift, got applied=${rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)}",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Invariant: onSensorBindingsChanged preserves the shared chip clock and unchanged slot receipts
	 * while clearing only changed slot receipts, so (a) a 300 ms gap after replacing R_UA triggers
	 * onClockGap on HIP with 0 block admissions, and (b) normal 5 ms / delayed 45 ms ticks keep
	 * unchanged CHEST/HIP continuous while rejecting only replaced R_UA's stale receipt.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testSensorBindingChangePreservesSharedChipClockAndUnchangedReceipts() {
		// (a) Replacing R_UA + 300 ms gap triggers onClockGap on HIP with 0 block admissions.
		val gapRig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = false)
		try {
			gapRig.seedConvergedStraps()
			gapRig.ampScale = 0.0
			gapRig.stepTicks(count = 600, dtS = 0.005) // 3.0 s quiet accumulation
			assertTrue(gapRig.seated.debugStftCount(IkDefaults.IMU_HIP) > 50)
			assertTrue(gapRig.seated.debugBlkFreshCount(IkDefaults.IMU_HIP) > 50)

			gapRig.actuator.onSensorBindingsChanged(1 shl IkDefaults.IMU_R_UA)
			gapRig.timeNs += 295_000_000L // +5 ms inside stepTicks = 300 ms > MAX_STEP_DT_S (250 ms)
			gapRig.stepTicks(count = 1, dtS = 0.005)
			assertEquals(0, gapRig.seated.debugStftCount(IkDefaults.IMU_HIP), "300 ms gap after binding change must fire onClockGap")
			assertEquals(0, gapRig.seated.debugBlkFreshCount(IkDefaults.IMU_HIP), "300 ms gap must clear partial HIP block")
			assertEquals(0L, gapRig.seated.getTelemetry().blk5AdmittedCount[IkDefaults.IMU_HIP], "0 block admissions on 300 ms gap")
		} finally {
			gapRig.shutdown()
		}

		// (b) Replacing R_UA + normal 5 ms ticks keeps unchanged CHEST/HIP continuous while clearing only R_UA receipt.
		val contRig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = false)
		try {
			contRig.seedConvergedStraps()
			contRig.ampScale = 0.0
			contRig.stepTicks(count = 200, dtS = 0.005) // 1.0 s: HIP=25, CHEST=53, R_UA=12 (well away from 125 wrap)
			val hipBlkBefore = contRig.seated.debugBlkFreshCount(IkDefaults.IMU_HIP)
			val chestBlkBefore = contRig.seated.debugBlkFreshCount(IkDefaults.IMU_CHEST)
			val armBlkBefore = contRig.seated.debugBlkFreshCount(IkDefaults.IMU_R_UA)
			val hipStftBefore = contRig.seated.debugStftCount(IkDefaults.IMU_HIP)

			// Delayed 45 ms tick (> SAMPLE_DT_S = 40 ms, < hardPacketAgeMs = 50 ms) checks preserved chipReceipt.
			contRig.actuator.onSensorBindingsChanged(1 shl IkDefaults.IMU_R_UA)
			contRig.stepTicks(count = 1, dtS = 0.045)
			assertTrue(
				contRig.seated.debugBlkFreshCount(IkDefaults.IMU_HIP) > hipBlkBefore,
				"Unchanged HIP receipt must stay valid across R_UA binding change",
			)
			assertTrue(
				contRig.seated.debugBlkFreshCount(IkDefaults.IMU_CHEST) > chestBlkBefore,
				"Unchanged CHEST receipt must stay valid across R_UA binding change",
			)
			assertEquals(
				armBlkBefore,
				contRig.seated.debugBlkFreshCount(IkDefaults.IMU_R_UA),
				"Cleared R_UA receipt must block stale interpolation on the first post-change tick",
			)
			assertTrue(
				contRig.seated.debugStftCount(IkDefaults.IMU_HIP) > hipStftBefore,
				"Shared chip clock must stay continuous on valid post-change tick",
			)

			// Normal 5 ms ticks right after a binding change continue smoothly to admit a complete 5 s block.
			// Slot 2 (CHEST) starts staggered at bin 28 (3.88 s initial partial + 5.00 s full = 8.88 s).
			contRig.actuator.onSensorBindingsChanged(1 shl IkDefaults.IMU_R_UA)
			val hipStftMid = contRig.seated.debugStftCount(IkDefaults.IMU_HIP)
			contRig.stepTicks(count = 1, dtS = 0.005)
			assertTrue(contRig.seated.debugStftCount(IkDefaults.IMU_HIP) >= hipStftMid, "5 ms tick must preserve continuity")
			contRig.stepTicks(count = 1650, dtS = 0.005)
			val tel = contRig.seated.getTelemetry()
			assertTrue(tel.blk5AdmittedCount[IkDefaults.IMU_HIP] >= 1L, "Continuous HIP must admit 5 s block")
			assertTrue(tel.blk5AdmittedCount[IkDefaults.IMU_CHEST] >= 1L, "Continuous CHEST must admit 5 s block")
		} finally {
			contRig.shutdown()
		}
	}

	/**
	 * Invariant (59.600 s pause bug): pause/unpause, calibration pause, and HMD stabilization retain
	 * arm.evidence and arm.acquired in the same sensor frame so a post-pause publication carrying the
	 * exact same armEvidenceSec is rejected, while genuinely newer evidence is accepted.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testPauseRetainsArmEvidenceAndBlocksStaleReconsumption() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.sessionStartS = 57.1
			rig.stepTicks(count = 500, dtS = 0.005) // nowSec = 59.600 s
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 18.0)
			val staleEvidence = rig.publication!!.armEvidenceSec[1]
			assertEquals(59.600, staleEvidence, 1e-6)
			rig.stepTicks(count = 60, dtS = 0.005)
			val reached = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(reached > 0.2, "R_UA should advance before pause, got $reached")

			// Tracking pause + unpause must retain arm.evidence (59.600 s).
			rig.actuator.onPauseTrackingChanged(true)
			rig.stepTicks(count = 20, dtS = 0.005)
			rig.actuator.onPauseTrackingChanged(false)
			rig.stepTicks(count = 100, dtS = 0.005)

			// New solveSeq carrying the exact same 59.600 s armEvidenceSec must be rejected.
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 25.0)
			rig.publication!!.armEvidenceSec[1] = staleEvidence
			rig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				reached,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Tracking pause must not allow stale 59.600 s arm evidence reconsumption",
			)

			// Calibration pause and HMD stabilizing must also retain arm.evidence.
			rig.actuator.setPausedForCalibrationState(true)
			rig.actuator.setPausedForCalibrationState(false)
			rig.actuator.onHmdStabilizing(true)
			rig.actuator.onHmdStabilizing(false)
			rig.stepTicks(count = 100, dtS = 0.005)
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 25.0)
			rig.publication!!.armEvidenceSec[1] = staleEvidence
			rig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				reached,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Calibration pause / HMD stabilizing must retain arm.evidence",
			)

			// Genuinely fresher evidence (> 59.600 s) is accepted cleanly.
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 25.0)
			rig.stepTicks(count = 100, dtS = 0.005)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) > reached + 0.2,
				"Fresher arm evidence after pause must resume advancing",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Invariant: bumping Left armEpoch in BackgroundReferenceEstimator withdraws ONLY the Left arm
	 * and clears Left acquired state without mutating the already-published result, while body (0..6)
	 * and Right arm continue slewing cleanly.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testSelectiveLeftArmEpochRetirementLeavesBodyAndRightArmActive() {
		val rig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(count = 500, dtS = 0.005)
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7) { 15.0 },
				armMask = 3,
				psiArmL = 18.0,
				psiArmR = -18.0,
			)
			rig.stepTicks(count = 80, dtS = 0.005)

			val chestBefore = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST)
			val leftBefore = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rightBefore = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(chestBefore > 0.2, "CHEST should advance before Left epoch bump")
			assertTrue(leftBefore > 0.2, "L_UA should advance before Left epoch bump")
			assertTrue(rightBefore < -0.2, "R_UA should advance before Left epoch bump")

			val bg = rig.bgRef!!
			val pub = rig.publication!!
			val leftEpochField = BackgroundReferenceEstimator::class.java.getDeclaredField("armEpochLeft").apply { isAccessible = true }
			val armMaskField = BackgroundReferenceEstimator::class.java.getDeclaredField("armMask").apply { isAccessible = true }
			assertEquals(3, armMaskField.getInt(bg), "Both arms should be acquired before Left epoch bump")

			// Bump ONLY Left armEpoch without mutating already-published latest result.
			leftEpochField.setLong(bg, 1L)
			assertEquals(0L, pub.armEpoch[0], "Published result must remain unmutated")
			rig.stepTicks(count = 100, dtS = 0.005)

			assertEquals(leftBefore, rig.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Retired Left arm must hold")
			assertEquals(2, armMaskField.getInt(bg), "Left acquired must clear while Right acquired stays set")
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST) > chestBefore + 0.1,
				"Body CHEST must continue slewing when Left arm retires",
			)
			assertTrue(
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rightBefore - 0.1,
				"Right arm must continue slewing when Left arm retires",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Invariant (065729 RF blip + arm-lifecycle):
	 * (a) a 500 ms transient chest RF dropout (TIMED_OUT) strictly holds the arm during the
	 *     dropout and resumes cleanly on reconnect within the same solveSeq;
	 * (b) a 5 ms angular disagreement flicker (> 35 deg) holds and resumes within the same solveSeq;
	 * (c) sustained 500 ms angular disagreement (> 35 deg) permanently retires an accepted solveSeq;
	 * (d) sustained 500 ms pre-acceptance angular disagreement AND invalid background chest
	 *     (!rChestValid) permanently retire solveSeq before initial acceptance (coldStart(false))
	 *     without poisoning arm.evidence.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testShoulderDebouncePausesTransientChestRfDropoutAndRetiresUnacceptedDisagreement() {
		// (a) 500 ms transient chest RF dropout holds strictly (0.0 deg slew) and resumes on reconnect (065729).
		// (b) 5 ms angular disagreement flicker resumes cleanly.
		// (c) Sustained 500 ms angular disagreement permanently retires accepted solveSeq.
		val liveRig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			liveRig.seedConvergedStraps()
			liveRig.ampScale = 0.08
			liveRig.stepTicks(count = 500, dtS = 0.005)
			liveRig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 18.0)
			liveRig.stepTicks(count = 80, dtS = 0.005)
			val beforeDropout = liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(beforeDropout > 0.2, "R_UA should advance before chest RF dropout")

			// (a) 500 ms chest RF dropout (TIMED_OUT): exact HOLD during dropout, clean resume on reconnect.
			liveRig.bodyTrackers[IkDefaults.IMU_CHEST]!!.status = TrackerStatus.TIMED_OUT
			liveRig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				beforeDropout,
				liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Transient 500 ms chest RF dropout must hold arm with 0.0 deg slew",
			)
			liveRig.bodyTrackers[IkDefaults.IMU_CHEST]!!.status = TrackerStatus.OK
			liveRig.stepTicks(count = 160, dtS = 0.005)
			val afterDropout = liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(
				afterDropout > beforeDropout + 0.1,
				"Arm must resume on same solveSeq after transient 500 ms chest RF dropout ($beforeDropout -> $afterDropout)",
			)

			// (b) 5 ms angular disagreement flicker (> 35 deg): holds on flicker tick, resumes on same solveSeq.
			val pub = liveRig.publication!!
			val origChest = pub.psiBgDeg[IkDefaults.IMU_CHEST]
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = 40.0
			liveRig.stepTicks(count = 1, dtS = 0.005)
			assertEquals(afterDropout, liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = origChest
			liveRig.stepTicks(count = 80, dtS = 0.005)
			val afterFlicker = liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(
				afterFlicker > afterDropout + 0.1,
				"5 ms angular disagreement flicker must resume cleanly ($afterDropout -> $afterFlicker)",
			)

			// (c) Sustained 500 ms angular disagreement (> 35 deg): permanently retires accepted solveSeq.
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = 40.0
			liveRig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(afterFlicker, liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)
			pub.psiBgDeg[IkDefaults.IMU_CHEST] = origChest
			liveRig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				afterFlicker,
				liveRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Sustained 500 ms angular disagreement must permanently retire accepted solveSeq",
			)
		} finally {
			liveRig.shutdown()
		}

		// (d1) Sustained 500 ms pre-acceptance angular disagreement retires solveSeq permanently (coldStart(false)).
		val coldAngleRig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			coldAngleRig.seedConvergedStraps()
			coldAngleRig.ampScale = 0.08
			coldAngleRig.stepTicks(count = 500, dtS = 0.005)
			coldAngleRig.publishSyntheticBg(
				psiBodyDeg = doubleArrayOf(0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 0.0),
				armMask = 2,
				psiArmR = 18.0,
			)
			val retiredEvidence = coldAngleRig.publication!!.armEvidenceSec[1]
			coldAngleRig.stepTicks(count = 100, dtS = 0.005) // 500 ms pre-acceptance angular disagreement
			assertEquals(0.0, coldAngleRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)

			// Recovery on the exact same solveSeq MUST NOT wake it up.
			coldAngleRig.publication!!.psiBgDeg[IkDefaults.IMU_CHEST] = 0.0
			coldAngleRig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				0.0,
				coldAngleRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Pre-acceptance 500 ms angular disagreement must permanently retire solveSeq",
			)

			// A new solveSeq even with the same evidence timestamp must succeed because retirement did not poison evidence.
			coldAngleRig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 18.0)
			coldAngleRig.publication!!.armEvidenceSec[1] = retiredEvidence
			coldAngleRig.stepTicks(count = 80, dtS = 0.005)
			assertTrue(
				coldAngleRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) > 0.2,
				"Fresh solveSeq after pre-acceptance retirement must accept cleanly",
			)
		} finally {
			coldAngleRig.shutdown()
		}

		// (d2) Invalid background chest (!rChestValid) permanently retires unaccepted solveSeq immediately (coldStart(false)).
		val invalidChestRig = ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			invalidChestRig.seedConvergedStraps()
			invalidChestRig.ampScale = 0.08
			invalidChestRig.stepTicks(count = 500, dtS = 0.005)
			invalidChestRig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = intArrayOf(2, 2, BackgroundReferenceEstimator.OBS_UNOBSERVABLE, 2, 2, 2, 2),
				armMask = 2,
				psiArmR = 18.0,
			)
			val retiredEvidence = invalidChestRig.publication!!.armEvidenceSec[1]
			invalidChestRig.stepTicks(count = 1, dtS = 0.005) // Immediate !rChestValid retirement
			assertEquals(0.0, invalidChestRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)

			// Even if chest observation fields later appear valid on the same solveSeq, it MUST stay retired.
			invalidChestRig.publication!!.obsState[IkDefaults.IMU_CHEST] = BackgroundReferenceEstimator.OBS_OBSERVED
			invalidChestRig.publication!!.sigmaBgDeg[IkDefaults.IMU_CHEST] = 2.0
			invalidChestRig.stepTicks(count = 100, dtS = 0.005)
			assertEquals(
				0.0,
				invalidChestRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Invalid background chest (!rChestValid) must permanently retire unaccepted solveSeq",
			)

			// Fresh solveSeq activates cleanly without poisoned evidence.
			invalidChestRig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = 18.0)
			invalidChestRig.publication!!.armEvidenceSec[1] = retiredEvidence
			invalidChestRig.stepTicks(count = 80, dtS = 0.005)
			assertTrue(
				invalidChestRig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) > 0.2,
				"Fresh solveSeq after !rChestValid retirement must accept cleanly",
			)
		} finally {
			invalidChestRig.shutdown()
		}
	}

	/**
	 * Invariant (Item A): HeadingActuator.projectedYaw() uses exact Frobenius vertical-yaw
	 * (finite across upright, supine, supine chin-up, prone, and left/right side lying; NaN on
	 * zeroed/disconnected or 180-deg inverted matrices), and end-to-end isSidewaysGaze() /
	 * displayGlance stay false when straight (including drift-matched supine psiBg=+24 deg)
	 * and true on +30 deg turns or NaN/disconnected/inverted matrices.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testProjectedYawAndDisplayGlanceAcrossAllOrientations() {
		fun rotX(deg: Double): DoubleArray {
			val r = deg * IkDefaults.DEG_TO_RAD
			val c = cos(r)
			val s = sin(r)
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
		}

		fun rotZ(deg: Double): DoubleArray {
			val r = deg * IkDefaults.DEG_TO_RAD
			val c = cos(r)
			val s = sin(r)
			return doubleArrayOf(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
		}

		fun mul(a: DoubleArray, b: DoubleArray): DoubleArray {
			val out = DoubleArray(9)
			IkMath.mat3Mul(a, 0, b, 0, out, 0)
			return out
		}

		fun yawOf(yawDeg: Double, pitchXDeg: Double = 0.0, rollZDeg: Double = 0.0): DoubleArray {
			val ry = DoubleArray(9)
			IkMath.rotYMat3(yawDeg * IkDefaults.DEG_TO_RAD, ry, 0)
			var m = ry
			if (pitchXDeg != 0.0) m = mul(m, rotX(pitchXDeg))
			if (rollZDeg != 0.0) m = mul(m, rotZ(rollZDeg))
			return m
		}

		// Direct unit assertions on HeadingActuator.projectedYaw().
		assertEquals(0.0, HeadingActuator.projectedYaw(yawOf(0.0), 0), 1e-9)
		assertEquals(30.0, HeadingActuator.projectedYaw(yawOf(30.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, pitchXDeg = 35.0, rollZDeg = 30.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, pitchXDeg = 90.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, pitchXDeg = 110.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, pitchXDeg = -90.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, rollZDeg = 90.0), 0), 1e-9)
		assertEquals(40.0, HeadingActuator.projectedYaw(yawOf(40.0, rollZDeg = -90.0), 0), 1e-9)
		assertTrue(HeadingActuator.projectedYaw(DoubleArray(9), 0).isNaN(), "Zeroed matrix must yield NaN")
		assertTrue(HeadingActuator.projectedYaw(rotX(180.0), 0).isNaN(), "180 deg headstand must yield NaN")

		// End-to-end isSidewaysGaze() and displayGlance verification across all orientations.
		val displayGlanceField = HeadingActuator::class.java.getDeclaredField("displayGlance").apply { isAccessible = true }
		val lastDataTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
		val rig = ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			rig.seedConvergedStraps()

			fun runOrientationCase(
				hmdR: DoubleArray,
				chestR: DoubleArray?,
				psiBgChestDeg: Double = Double.NaN,
			): Pair<Boolean, Double> {
				rig.actuator.onFullReset(headingAligned = true)
				rig.publication = null
				val qHmd = IkMath.mat3ToQuat(hmdR, 0)
				val qChest = if (chestR != null) IkMath.mat3ToQuat(chestR, 0) else Quaternion.IDENTITY
				val chestTracker = rig.bodyTrackers[IkDefaults.IMU_CHEST]!!
				chestTracker.status = if (chestR != null) TrackerStatus.OK else TrackerStatus.TIMED_OUT
				if (psiBgChestDeg.isFinite()) {
					rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7) { psiBgChestDeg })
				}
				val dtS = 0.005
				for (step in 1..120) {
					rig.timeNs += 5_000_000L
					val t = (rig.timeNs - 1_000_000_000L) * 1e-9
					rig.head.position = Vector3(0f, 1.65f, 0f)
					rig.head.setRotation(qHmd)
					rig.head.dataTick()
					lastDataTickField.setLong(rig.head, rig.timeNs)
					for (s in 0 until 7) {
						val tr = rig.bodyTrackers[s] ?: continue
						if (s == IkDefaults.IMU_CHEST && chestR == null) continue
						tr.setRotation(if (s == IkDefaults.IMU_CHEST) qChest else Quaternion.IDENTITY)
						tr.setAcceleration(Vector3.NULL)
						tr.dataTick()
						lastDataTickField.setLong(tr, rig.timeNs)
					}
					rig.bus.updateFromSkeleton(rig.skeleton, rig.timeNs)
					rig.posture.updateFromSkeleton(rig.skeleton, rig.timeNs, rig.bus, null)
					rig.otpe.updateFromSkeleton(rig.skeleton, rig.timeNs, rig.bus, rig.posture)
					rig.actuator.ingestPreHeadingFromSkeleton(rig.skeleton, rig.timeNs, rig.bus, rig.posture)
					rig.actuator.stepHeading(rig.publication, rig.sessionStartS + t, dtS)
				}
				chestTracker.status = TrackerStatus.OK
				return Pair(rig.actuator.isSidewaysGaze(), displayGlanceField.getDouble(rig.actuator))
			}

			// Upright straight (0 deg) -> false; upright sideways (+30 deg) -> true.
			assertFalse(runOrientationCase(yawOf(0.0), yawOf(0.0)).first, "Upright straight must be false")
			assertTrue(runOrientationCase(yawOf(30.0), yawOf(0.0)).first, "Upright +30 deg must be true")

			// Supine straight (R_y(40)*R_x(+90)) -> false; supine chin-up (+110 deg) -> false.
			val supineBase = yawOf(40.0, pitchXDeg = 90.0)
			assertFalse(runOrientationCase(supineBase, supineBase).first, "Supine straight must be false")
			val supineChinUp = yawOf(40.0, pitchXDeg = 110.0)
			assertFalse(runOrientationCase(supineChinUp, supineChinUp).first, "Supine chin-up +110 deg must be false")

			// Supine +24 deg drift (raw chest at 40-24=16 deg) + psiBg=+24 deg -> displayGlance == 0.0 (false).
			val supineDriftedChest = yawOf(16.0, pitchXDeg = 90.0)
			val supineDrifted = runOrientationCase(supineBase, supineDriftedChest, psiBgChestDeg = 24.0)
			assertTrue(supineDrifted.first, "Raw online gaze at +24 deg without fast obs must still be true")
			assertEquals(0.0, supineDrifted.second, 1e-9, "Supine +24 deg drift with psiBg=+24 deg must clear displayGlance")

			// Supine +30 deg neck turn -> true.
			val supineTurn30 = mul(supineBase, yawOf(30.0))
			assertTrue(runOrientationCase(supineTurn30, supineBase).first, "Supine +30 deg neck turn must be true")

			// Prone straight -> false; prone +30 deg turn -> true.
			val proneBase = yawOf(40.0, pitchXDeg = -90.0)
			assertFalse(runOrientationCase(proneBase, proneBase).first, "Prone straight must be false")
			assertTrue(runOrientationCase(yawOf(70.0, pitchXDeg = -90.0), proneBase).first, "Prone +30 deg turn must be true")

			// Left-side straight -> false; left-side +30 deg turn -> true.
			val leftSideBase = yawOf(40.0, rollZDeg = 90.0)
			assertFalse(runOrientationCase(leftSideBase, leftSideBase).first, "Left-side straight must be false")
			assertTrue(runOrientationCase(yawOf(70.0, rollZDeg = 90.0), leftSideBase).first, "Left-side +30 deg turn must be true")

			// Right-side straight -> false; right-side +30 deg turn -> true.
			val rightSideBase = yawOf(40.0, rollZDeg = -90.0)
			assertFalse(runOrientationCase(rightSideBase, rightSideBase).first, "Right-side straight must be false")
			assertTrue(runOrientationCase(yawOf(70.0, rollZDeg = -90.0), rightSideBase).first, "Right-side +30 deg turn must be true")

			// Zeroed/disconnected chest matrix -> NaN -> true.
			assertTrue(runOrientationCase(yawOf(0.0), null).first, "Disconnected/zeroed chest must fail closed to true")

			// Exact 180 deg headstand -> NaN -> true.
			assertTrue(runOrientationCase(rotX(180.0), rotX(180.0)).first, "180 deg headstand must fail closed to true")
		} finally {
			rig.shutdown()
		}
	}
}

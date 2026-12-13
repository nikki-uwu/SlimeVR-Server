package dev.slimevr.unit

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Step 1 (Event C) regression tests: resetYaw() <-> OnlineMountingEstimator seam.
 *
 * Verifies:
 *  1. Uncalibrated mode: latching yawComp on resetTrackersYaw() gives 0.00 deg standing jump
 *     and preserves 3D knee hinge axes across consecutive yaw resets in both 9T and 6T.
 *  2. Calibrated mode: extraYawOffsetRad preserves standing pose and 3D knee hinge without
 *     mutating tracker.resetsHandler.yawResetOffsetRad and without latching yawComp.
 *  3. Pause / recenter / unpause / needReset preserve yawComp; mounting reset, full reset,
 *     loadSavedOffsetsDeg, optical slot, and disabled state clear/zero yawComp.
 *  4. Downstream pipeline (AutoHeading + OnlineMounting + HighDisturbance + ExtendedModels +
 *     AnalyticalSmoothSpine) composes effLeftYaw = ahYaw + yawComp once without double-apply.
 *  5. Zone 1B walking torso observation includes +yawComp so post-reset walking preserves mHat.
 */
class ResetYawOnlineMountingTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private val SLOTS_9T = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val SLOTS_6T = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private fun qRotY(rad: Double): Quaternion {
			val h = 0.5 * rad
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
		}

		private fun qRotX(rad: Double): Quaternion {
			val h = 0.5 * rad
			return Quaternion(cos(h).toFloat(), sin(h).toFloat(), 0f, 0f)
		}

		private fun quatAngleDeg(q1: Quaternion, q2: Quaternion): Double {
			val dot = min(1.0, abs(q1.w.toDouble() * q2.w + q1.x.toDouble() * q2.x + q1.y.toDouble() * q2.y + q1.z.toDouble() * q2.z))
			return 2.0 * acos(dot) * RAD_TO_DEG
		}

		private fun boneWorldRot(bone: Bone): Quaternion {
			val lr = bone.getLocalRotation()
			val ro = bone.rotationOffset
			return if (ro == Quaternion.IDENTITY) lr.unit() else (lr * ro.inv()).unit()
		}

		private fun boneYawDeg(bone: Bone): Double {
			val q = boneWorldRot(bone)
			val m9 = DoubleArray(9)
			IkMath.quatToMat3(q, m9, 0)
			return atan2(m9[2] - m9[6], m9[0] + m9[8]) * RAD_TO_DEG
		}

		private fun slotBone(skel: HumanSkeleton, slot: Int): Bone = when (slot) {
			0 -> skel.hipBone
			1 -> skel.waistBone
			2 -> skel.chestBone
			3 -> skel.leftUpperLegBone
			4 -> skel.rightUpperLegBone
			5 -> skel.leftLowerLegBone
			6 -> skel.rightLowerLegBone
			else -> error("Invalid slot $slot")
		}

		private class Rig(
			val skel: HumanSkeleton,
			val mgr: IkHeadingManager,
			val head: Tracker,
			val slotMap: Map<Int, Tracker>,
		)

		private fun buildRig(tmpDir: Path, is6T: Boolean): Rig {
			val head = Tracker(
				device = null,
				id = 0,
				name = "HMD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				hasAcceleration = false,
				isHmd = true,
				allowReset = false,
				allowMounting = false,
			).apply {
				status = TrackerStatus.OK
				position = Vector3(0f, 1.65f, 0f)
				setRotation(Quaternion.IDENTITY)
			}

			val positions = if (is6T) SLOTS_6T else SLOTS_9T
			val trackers = ArrayList<Tracker>(positions.size + 1)
			trackers.add(head)
			val slotMap = LinkedHashMap<Int, Tracker>()
			var tNum = 1
			for (pos in positions) {
				val tr = Tracker(
					device = null,
					id = tNum++,
					name = "T$tNum",
					trackerPosition = pos,
					hasPosition = false,
					hasRotation = true,
					hasAcceleration = true,
					isHmd = false,
					allowReset = true,
					allowMounting = true,
				).apply {
					status = TrackerStatus.OK
					resetsHandler.mountingOrientation = Quaternion.IDENTITY
					setRotation(Quaternion.IDENTITY)
				}
				trackers.add(tr)
				val s = when (pos) {
					TrackerPosition.HIP -> 0
					TrackerPosition.WAIST -> 1
					TrackerPosition.CHEST -> 2
					TrackerPosition.LEFT_UPPER_LEG -> 3
					TrackerPosition.RIGHT_UPPER_LEG -> 4
					TrackerPosition.LEFT_LOWER_LEG -> 5
					TrackerPosition.RIGHT_LOWER_LEG -> 6
					else -> -1
				}
				if (s >= 0) slotMap[s] = tr
			}

			val hpm = HumanPoseManager(trackers)
			val skel = HumanSkeleton(hpm, trackers)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)
			hpm.setToggle(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)

			// Use the skeleton's own IkHeadingManager (which is wired to resetTrackersYaw)
			val mgr = skel.ikHeadingManager
			mgr.autoHeading.shutdown()
			mgr.backgroundReferenceEstimator.shutdown()
			return Rig(skel, mgr, head, slotMap)
		}

		private val updateTransformsMethod = HumanSkeleton::class.java.getDeclaredMethod("updateTransforms").apply {
			isAccessible = true
		}

		private fun setPhysicalPose(
			head: Tracker,
			slotMap: Map<Int, Tracker>,
			hmdYawDeg: Double,
			mountErrDeg7: DoubleArray,
			driftDeg7: DoubleArray,
			pitchDeg7: DoubleArray,
			nowNs: Long,
		): Map<Int, Quaternion> {
			val qh = qRotY(hmdYawDeg * DEG_TO_RAD)
			head.setRotation(qh)
			head.dataTick()
			val trueRots = LinkedHashMap<Int, Quaternion>()
			for ((s, tr) in slotMap) {
				val rt = (qRotY(hmdYawDeg * DEG_TO_RAD) * qRotX(pitchDeg7[s] * DEG_TO_RAD)).unit()
				trueRots[s] = rt
				val qd = qRotY(-driftDeg7[s] * DEG_TO_RAD)
				val qm = qRotY(mountErrDeg7[s] * DEG_TO_RAD)
				val rm = (qd * rt * qm).unit()
				tr.setRotation(rm)
				tr.dataTick()
			}
			return trueRots
		}

		private fun runPoseTick(skel: HumanSkeleton, mgr: IkHeadingManager, nowNs: Long) {
			updateTransformsMethod.invoke(skel)
			mgr.applyAutoHeadingDownstream(nowNs)
			skel.updateBones()
		}
	}

	@Test
	fun testResetYawUncalibratedZeroJumpAndKneeHingePreserved9TAnd6T(@TempDir tmpDir: Path) {
		for (is6T in booleanArrayOf(false, true)) {
			val rig = buildRig(tmpDir, is6T = is6T)
			try {
				rig.mgr.syncCalibratedMountingMode(false)
				val mountErr = doubleArrayOf(9.0, if (is6T) 0.0 else -7.0, 11.0, -10.5, 13.0, -8.2, 17.85)
				val zero7 = DoubleArray(7)
				var nowNs = 1_000_000_000L

				setPhysicalPose(rig.head, rig.slotMap, 0.0, mountErr, zero7, zero7, nowNs)
				rig.skel.resetTrackersFull("test")
				assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))

				val cases = arrayOf(
					35.0 to doubleArrayOf(6.0, -5.0, 8.0, -12.0, 14.0, -9.0, 16.0),
					-50.0 to doubleArrayOf(-11.0, 9.0, -7.0, 15.0, -13.0, 10.0, -18.0),
				)
				for ((idx, pair) in cases.withIndex()) {
					val (hmdYaw, drift) = pair
					nowNs += 20_000_000L
					val trueStand = setPhysicalPose(rig.head, rig.slotMap, hmdYaw, mountErr, drift, zero7, nowNs)
					rig.skel.resetTrackersYaw("test")

					for ((s, tr) in rig.slotMap) {
						assertEquals(mountErr[s], rig.mgr.onlineMounting.getYawCompRad(s) * RAD_TO_DEG, 1e-4)
						assertEquals(mountErr[s], rig.mgr.getDownstreamYawRadForTracker(tr) * RAD_TO_DEG, 1e-4)
					}

					runPoseTick(rig.skel, rig.mgr, nowNs)
					for (s in rig.slotMap.keys) {
						val bone = slotBone(rig.skel, s)
						val yawErr = abs(IkMath.wrapDeg(boneYawDeg(bone) - hmdYaw))
						assertTrue(yawErr < 0.05, "is6T=$is6T reset#${idx + 1} slot $s standing jump $yawErr deg")
						val rotErr = quatAngleDeg(boneWorldRot(bone), trueStand[s]!!)
						assertTrue(rotErr < 0.05, "is6T=$is6T reset#${idx + 1} slot $s standing 3D err $rotErr deg")
					}

					nowNs += 20_000_000L
					val pitches = doubleArrayOf(0.0, 0.0, 0.0, 55.0, 50.0, -65.0, -60.0)
					val trueBent = setPhysicalPose(rig.head, rig.slotMap, hmdYaw, mountErr, drift, pitches, nowNs)
					runPoseTick(rig.skel, rig.mgr, nowNs)
					for (s in intArrayOf(3, 4, 5, 6)) {
						val bone = slotBone(rig.skel, s)
						val rotErr = quatAngleDeg(boneWorldRot(bone), trueBent[s]!!)
						assertTrue(rotErr < 0.05, "is6T=$is6T reset#${idx + 1} slot $s bent-knee 3D err $rotErr deg")
					}
				}
			} finally {
				rig.mgr.shutdown()
			}
		}
	}

	@Test
	fun testResetYawCalibratedModeZeroJumpAndPreservesYawResetOffset(@TempDir tmpDir: Path) {
		val rig = buildRig(tmpDir, is6T = false)
		try {
			val mountErr = doubleArrayOf(8.0, -6.0, 10.0, -11.0, 12.0, -8.5, 17.85)
			val zero7 = DoubleArray(7)
			var nowNs = 1_000_000_000L

			setPhysicalPose(rig.head, rig.slotMap, 0.0, mountErr, zero7, zero7, nowNs)
			rig.skel.resetTrackersFull("test")
			rig.mgr.syncCalibratedMountingMode(true)
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))

			val cases = arrayOf(
				25.0 to doubleArrayOf(5.0, -4.0, 7.0, -10.0, 11.0, -8.0, 15.0),
				-40.0 to doubleArrayOf(-9.0, 6.0, -5.0, 12.0, -14.0, 9.0, -12.0),
			)
			for ((hmdYaw, drift) in cases) {
				nowNs += 20_000_000L
				val trueStand = setPhysicalPose(rig.head, rig.slotMap, hmdYaw, mountErr, drift, zero7, nowNs)
				rig.skel.resetTrackersYaw("test")

				for (s in 0 until 7) {
					assertEquals(0f, rig.mgr.onlineMounting.getYawCompRad(s), 1e-7f)
					assertEquals(0f, rig.slotMap[s]!!.resetsHandler.yawResetOffsetRad, 1e-7f)
				}

				runPoseTick(rig.skel, rig.mgr, nowNs)
				for (s in 0 until 7) {
					val bone = slotBone(rig.skel, s)
					val yawErr = abs(IkMath.wrapDeg(boneYawDeg(bone) - hmdYaw))
					assertTrue(yawErr < 0.05, "calMode slot $s standing jump $yawErr deg")
					val rotErr = quatAngleDeg(boneWorldRot(bone), trueStand[s]!!)
					assertTrue(rotErr < 0.05, "calMode slot $s standing 3D err $rotErr deg")
				}

				nowNs += 20_000_000L
				val pitches = doubleArrayOf(0.0, 0.0, 0.0, 50.0, 45.0, -60.0, -55.0)
				val trueBent = setPhysicalPose(rig.head, rig.slotMap, hmdYaw, mountErr, drift, pitches, nowNs)
				runPoseTick(rig.skel, rig.mgr, nowNs)
				for (s in intArrayOf(3, 4, 5, 6)) {
					val bone = slotBone(rig.skel, s)
					val rotErr = quatAngleDeg(boneWorldRot(bone), trueBent[s]!!)
					assertTrue(rotErr < 0.05, "calMode slot $s bent-knee 3D err $rotErr deg")
				}
			}
		} finally {
			rig.mgr.shutdown()
		}
	}

	@Test
	fun testPauseRecenterPreservesYawCompAndResetsOrDisableClearIt(@TempDir tmpDir: Path) {
		val rig = buildRig(tmpDir, is6T = false)
		try {
			val mountErr = doubleArrayOf(10.0, -5.0, 12.0, -9.0, 11.0, -8.0, 17.85)
			val zero7 = DoubleArray(7)
			val nowNs = 1_000_000_000L

			setPhysicalPose(rig.head, rig.slotMap, 0.0, mountErr, zero7, zero7, nowNs)
			rig.skel.resetTrackersFull("test")
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))
			rig.skel.resetTrackersYaw("test")

			for (s in 0 until 7) {
				assertEquals(mountErr[s], rig.mgr.onlineMounting.getYawCompRad(s) * RAD_TO_DEG, 1e-4)
			}

			// Pause, recenter, unpause, and ingest while paused/needReset must preserve yawComp
			rig.mgr.onlineMounting.onYawOrRecenterPause()
			rig.mgr.onUnpauseTracking()
			rig.skel.setPauseTracking(true, "test")
			rig.mgr.preUpdatePose(nowNs + 50_000_000L)
			rig.skel.setPauseTracking(false, "test")
			rig.slotMap[0]!!.needReset = true
			rig.mgr.frontEndBus.updateFromSkeleton(rig.skel, nowNs + 100_000_000L)
			rig.mgr.postureState.updateFromSkeleton(rig.skel, nowNs + 100_000_000L, rig.mgr.frontEndBus)
			rig.mgr.onlineMounting.stepFromBus(nowNs + 100_000_000L, rig.mgr.frontEndBus, rig.mgr.postureState)
			rig.slotMap[0]!!.needReset = false

			for (s in 0 until 7) {
				assertEquals(mountErr[s], rig.mgr.onlineMounting.getYawCompRad(s) * RAD_TO_DEG, 1e-4)
			}

			// Disabling OM removes both mHat and yawComp downstream
			rig.mgr.onlineMounting.enabled = false
			for (s in 0 until 7) {
				assertEquals(0f, rig.mgr.onlineMounting.getYawCompRad(s), 1e-7f)
				assertEquals(0.0, rig.mgr.onlineMounting.getAppliedMountOffsetDeg(s), 1e-9)
				assertEquals(0f, rig.mgr.getDownstreamYawRadForTracker(rig.slotMap[s]), 1e-7f)
			}

			// Re-enable and verify mounting reset clears both mHat and yawComp
			rig.mgr.onlineMounting.enabled = true
			rig.mgr.onMountingReset(yawResetIncluded = false)
			for (s in 0 until 7) {
				assertEquals(0f, rig.mgr.onlineMounting.getYawCompRad(s), 1e-7f)
				assertEquals(0.0, rig.mgr.onlineMounting.getAppliedMountOffsetDeg(s), 1e-9)
			}

			// Latch again and verify full reset clears both
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))
			rig.skel.resetTrackersYaw("test")
			assertEquals(17.85, rig.mgr.onlineMounting.getYawCompRad(6) * RAD_TO_DEG, 1e-4)
			rig.mgr.onFullReset()
			for (s in 0 until 7) {
				assertEquals(0f, rig.mgr.onlineMounting.getYawCompRad(s), 1e-7f)
				assertEquals(0.0, rig.mgr.onlineMounting.getAppliedMountOffsetDeg(s), 1e-9)
			}

			// Latch again and verify loadSavedOffsetsDeg clears yawComp
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))
			rig.skel.resetTrackersYaw("test")
			assertEquals(17.85, rig.mgr.onlineMounting.getYawCompRad(6) * RAD_TO_DEG, 1e-4)
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))
			for (s in 0 until 7) {
				assertEquals(0f, rig.mgr.onlineMounting.getYawCompRad(s), 1e-7f)
			}
		} finally {
			rig.mgr.shutdown()
		}
	}

	@Test
	fun testPipelineComposesAhrAndYawCompOnceWithDisturbanceAndSpine(@TempDir tmpDir: Path) {
		val rig = buildRig(tmpDir, is6T = false)
		try {
			val mountErr = doubleArrayOf(6.0, -4.0, 9.0, -10.0, 12.0, -8.0, 17.85)
			val zero7 = DoubleArray(7)
			val nowNs = 1_000_000_000L

			setPhysicalPose(rig.head, rig.slotMap, 20.0, mountErr, zero7, zero7, nowNs)
			rig.skel.resetTrackersFull("test")
			assertTrue(rig.mgr.onlineMounting.loadSavedOffsetsDeg(mountErr.toList()))
			rig.skel.resetTrackersYaw("test")

			val ahrDeg = 5.0
			rig.mgr.autoHeading.seedRefEqualizeState(DoubleArray(9) { ahrDeg }, isUprightStart = true)

			val driftPost = DoubleArray(7) { ahrDeg }
			val pitches = doubleArrayOf(0.0, 0.0, 0.0, 45.0, 40.0, -55.0, -50.0)
			val trueBent = setPhysicalPose(rig.head, rig.slotMap, 20.0, mountErr, driftPost, pitches, nowNs + 20_000_000L)
			runPoseTick(rig.skel, rig.mgr, nowNs + 20_000_000L)
			rig.mgr.applySpineIk(nowNs + 20_000_000L)

			// Verify getDownstreamYawRadForTracker equals ahrDeg + mountErr[s]
			for (s in 0 until 7) {
				assertEquals(
					ahrDeg + mountErr[s],
					rig.mgr.getDownstreamYawRadForTracker(rig.slotMap[s]) * RAD_TO_DEG,
					1e-3,
				)
			}
			// Verify leg bones match trueBent with zero double-application
			for (s in intArrayOf(3, 4, 5, 6)) {
				val rotErr = quatAngleDeg(boneWorldRot(slotBone(rig.skel, s)), trueBent[s]!!)
				assertTrue(rotErr < 0.05, "pipeline slot $s rot err $rotErr deg")
			}
		} finally {
			rig.mgr.shutdown()
		}
	}

	@Test
	fun testZone1BTorsoObservationKeepsMHatAfterYawReset() {
		val om = OnlineMountingEstimator()
		val mDeg = floatArrayOf(12f, 0f, 14f, 0f, 0f, 0f, 0f)
		assertTrue(om.loadSavedOffsetsDeg(mDeg.map { it.toDouble() }))
		om.onYawReset(latchYawComp = true)
		assertEquals(12.0, om.getYawCompRad(0) * RAD_TO_DEG, 1e-4)
		assertEquals(14.0, om.getYawCompRad(2) * RAD_TO_DEG, 1e-4)

		val twValidArr = om.javaClass.getDeclaredField("twValid").apply { isAccessible = true }.get(om) as BooleanArray
		// Verify OME Zone 1B yawCompRad preservation by injecting settled coupling fields on OME
		// cleanly without white-box HeadingActuator test hooks.
		val omCls = om.javaClass
		fun setOmBool(name: String, v: Boolean) {
			omCls.getDeclaredField(name).apply { isAccessible = true }.setBoolean(om, v)
		}
		val ahNodeInfoArr = omCls.getDeclaredField("ahSvfNodeInfo9").apply { isAccessible = true }.get(om) as DoubleArray
		val stepAt50HzM = omCls.getDeclaredMethod(
			"stepAt50Hz",
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			FrontEndSignalBus::class.java,
			PostureAndStandingState::class.java,
		).apply { isAccessible = true }
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState()
		ps.setExpectedEyeHeightM(1.60)
		val rAdj = DoubleArray(81) { idx ->
			val m = idx % 9
			if (m == 0 || m == 4 || m == 8) 1.0 else 0.0
		}
		val aWorld = DoubleArray(27)
		val ages = DoubleArray(9)
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

		setOmBool("ahCouplingActive", true)
		setOmBool("ahCalLocked", true)
		setOmBool("ahSvfBandOk", true)
		setOmBool("ahPausedPosture", false)
		setOmBool("ahSidewaysGaze", false)
		ahNodeInfoArr.fill(250.0)

		// Step at 50 Hz walking straight forward (-Z) at 0.6 m/s with ahYaw == ahSvf == 0 (6T topology)
		for (i in 0 until 260) {
			val t = i * 0.02
			val dt = if (i == 0) 0.0 else 0.02
			pHmd[0] = 0.0
			pHmd[1] = 1.60
			pHmd[2] = -0.60 * t
			bus.stepDirect(
				dt = dt,
				aWorld9x3 = aWorld,
				rAdj9x9 = rAdj,
				pHmd3 = pHmd,
				qHmd4 = qHmd,
				hmdFreshIn = true,
				ageMs9 = ages,
				hmdAgeMsIn = 0.0,
				hasWaistIn = false,
			)
			ps.stepFromRAdjAndBus(
				dtS = dt,
				phX = pHmd[0],
				phY = pHmd[1],
				phZ = pHmd[2],
				hasQHmd = true,
				qhX = 0.0,
				qhY = 0.0,
				qhZ = 0.0,
				qhW = 1.0,
				hmdAgeOk = true,
				rAdj81 = rAdj,
				hasWaist = false,
				sharedBus = bus,
			)
			stepAt50HzM.invoke(om, 1.0 + t, if (i == 0) 0.02 else dt, bus, ps)
		}

		// Confirm Zone 1B fired and did NOT decay hip (12 deg) or chest (14 deg) toward 0
		var anyHipTw = false
		var anyChTw = false
		for (p in 0 until twValidArr.size / 3) {
			if (twValidArr[p * 3 + 0]) anyHipTw = true
			if (twValidArr[p * 3 + 2]) anyChTw = true
		}
		assertTrue(anyHipTw && anyChTw, "Zone 1B should fire during straight post-reset walk")
		assertEquals(12.0, om.getAppliedMountOffsetDeg(0), 0.5)
		assertEquals(14.0, om.getAppliedMountOffsetDeg(2), 0.5)
	}
}

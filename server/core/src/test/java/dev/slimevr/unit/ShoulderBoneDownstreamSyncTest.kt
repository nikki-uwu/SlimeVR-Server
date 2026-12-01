package dev.slimevr.unit

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class ShoulderBoneDownstreamSyncTest {

	companion object {
		private fun yawQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f).unit()
		}

		private fun pitchQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), sin(h).toFloat(), 0f, 0f).unit()
		}

		private fun eulerDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			isHmd: Boolean = false,
			hasPos: Boolean = isHmd,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "sh_$pos",
			displayName = "SH $pos",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isComputed = isHmd,
			allowReset = false,
			allowMounting = false,
			allowVelocity = isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			if (isHmd) {
				position = Vector3(0f, 1.65f, 0f)
			} else if (hasPos) {
				position = Vector3(if (pos == TrackerPosition.LEFT_HAND) -0.30f else 0.30f, 1.15f, -0.25f)
			}
		}

		private fun makeRig(
			positions: List<TrackerPosition>,
			posHands: Set<TrackerPosition> = emptySet(),
			enforceConstraints: Boolean = false,
		): Triple<HumanPoseManager, HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, p ->
				val isHmd = (p == TrackerPosition.HEAD)
				val t = makeTracker(idx + 1, p, isHmd = isHmd, hasPos = isHmd || p in posHands)
				map[p] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.analyticalSpine.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, enforceConstraints)
			skel.updateToggleState(SkeletonConfigToggles.FORCE_ARMS_FROM_HMD, false)
			return Triple(hpm, skel, map)
		}

		private fun maxBoneStretchMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone,
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.waistBone,
				skel.hipBone,
				skel.leftUpperShoulderBone,
				skel.rightUpperShoulderBone,
				skel.leftShoulderBone,
				skel.rightShoulderBone,
				skel.leftUpperArmBone,
				skel.rightUpperArmBone,
				skel.leftLowerArmBone,
				skel.rightLowerArmBone,
				skel.leftHandBone,
				skel.rightHandBone,
				skel.leftUpperLegBone,
				skel.rightUpperLegBone,
				skel.leftLowerLegBone,
				skel.rightLowerLegBone,
				skel.leftFootBone,
				skel.rightFootBone,
			)
			var mx = 0.0
			for (b in bones) {
				val h = b.getPosition()
				val t = b.getTailPosition()
				assertTrue(h.x.isFinite() && h.y.isFinite() && h.z.isFinite(), "Non-finite head on ${b.boneType}")
				assertTrue(t.x.isFinite() && t.y.isFinite() && t.z.isFinite(), "Non-finite tail on ${b.boneType}")
				mx = max(mx, abs((t - h).len() - b.length).toDouble() * 1000.0)
			}
			return mx
		}

		private fun posErrMm(a: Vector3, b: Vector3): Double = (a - b).len().toDouble() * 1000.0

		private fun boneWorldRot(b: Bone): Quaternion = (b.getLocalRotation() * b.rotationOffset.inv()).unit()

		private fun assertQuatNear(actual: Quaternion, expected: Quaternion, tolDeg: Double, label: String) {
			val errDeg = IkMath.quatAngleDeg(actual, expected)
			assertTrue(errDeg < tolDeg, "$label exceeded $tolDeg deg: got $errDeg deg")
		}

		private fun assertPosNearMm(actual: Vector3, expected: Vector3, tolMm: Double, label: String) {
			val errMm = posErrMm(actual, expected)
			assertTrue(errMm < tolMm, "$label exceeded $tolMm mm: got $errMm mm")
		}
	}

	@Test
	fun test9TAutoHeadingChestYawSyncsShouldersSocketsAnd9THands() {
		val pos9 = listOf(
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
		)
		val (_, skelAh, mapAh) = makeRig(pos9, enforceConstraints = true)
		val (_, skelRef, mapRef) = makeRig(pos9, enforceConstraints = true)
		val (_, skelRaw, mapRaw) = makeRig(pos9, enforceConstraints = true)
		try {
			val shOffDeg = IkMath.quatAngleDeg(skelAh.leftShoulderBone.rotationOffset, Quaternion.IDENTITY)
			assertTrue(shOffDeg > 45.0, "Expected non-identity shoulder rotationOffset (>45 deg), got $shOffDeg deg")

			val qHead = eulerDeg(-4.0, 12.0, 2.0)
			val qHip = eulerDeg(-8.0, 10.0, 3.0)
			val qWaist = eulerDeg(-10.0, 11.0, 2.0)
			val qChest = eulerDeg(-14.0, 15.0, 4.0)
			val qLTh = eulerDeg(-12.0, 8.0, 2.0)
			val qRTh = eulerDeg(-10.0, 12.0, -2.0)
			val qLSh = eulerDeg(10.0, 6.0, 1.0)
			val qRSh = eulerDeg(8.0, 14.0, -1.0)
			val qLua = eulerDeg(-20.0, 5.0, 12.0)
			val qRua = eulerDeg(-18.0, 22.0, -10.0)

			val baseRots = mapOf(
				TrackerPosition.HEAD to qHead,
				TrackerPosition.HIP to qHip,
				TrackerPosition.WAIST to qWaist,
				TrackerPosition.CHEST to qChest,
				TrackerPosition.LEFT_UPPER_LEG to qLTh,
				TrackerPosition.RIGHT_UPPER_LEG to qRTh,
				TrackerPosition.LEFT_LOWER_LEG to qLSh,
				TrackerPosition.RIGHT_LOWER_LEG to qRSh,
				TrackerPosition.LEFT_UPPER_ARM to qLua,
				TrackerPosition.RIGHT_UPPER_ARM to qRua,
			)
			val yawDeg = doubleArrayOf(0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 15.0, -12.0)
			val yawByPos = mapOf(
				TrackerPosition.CHEST to 20.0,
				TrackerPosition.LEFT_UPPER_ARM to 15.0,
				TrackerPosition.RIGHT_UPPER_ARM to -12.0,
			)
			for ((pos, q) in baseRots) {
				mapAh[pos]!!.setRotation(q)
				mapRaw[pos]!!.setRotation(q)
				val dYaw = yawByPos[pos] ?: 0.0
				mapRef[pos]!!.setRotation(if (dYaw == 0.0) q else (yawQ(dYaw) * q).unit())
			}

			skelAh.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
			skelAh.updatePose()

			skelRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelRef.updatePose()

			skelRaw.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelRaw.updatePose()

			// Sanity: unfixed raw shoulder sockets would have drifted by ~60 mm (6 cm) at 20 deg yaw
			val unfixedSocketDriftMm = posErrMm(skelRaw.leftUpperArmBone.getPosition(), skelRef.leftUpperArmBone.getPosition())
			assertTrue(
				unfixedSocketDriftMm > 50.0,
				"Expected unfixed 20-deg chest yaw shoulder socket drift > 50 mm, got $unfixedSocketDriftMm mm",
			)

			// Verify shoulder rotations (no rotationOffset squaring) and socket positions match pre-rotated ground truth
			assertQuatNear(skelAh.leftUpperShoulderBone.getLocalRotation(), skelRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "9T L_UPPER_SHOULDER")
			assertQuatNear(skelAh.rightUpperShoulderBone.getLocalRotation(), skelRef.rightUpperShoulderBone.getLocalRotation(), 0.01, "9T R_UPPER_SHOULDER")
			assertQuatNear(skelAh.leftShoulderBone.getLocalRotation(), skelRef.leftShoulderBone.getLocalRotation(), 0.01, "9T L_SHOULDER")
			assertQuatNear(skelAh.rightShoulderBone.getLocalRotation(), skelRef.rightShoulderBone.getLocalRotation(), 0.01, "9T R_SHOULDER")
			assertQuatNear(boneWorldRot(skelAh.leftShoulderBone), boneWorldRot(skelAh.upperChestBone), 0.01, "9T L_SHOULDER world == upperChest")
			assertQuatNear(boneWorldRot(skelAh.rightShoulderBone), boneWorldRot(skelAh.upperChestBone), 0.01, "9T R_SHOULDER world == upperChest")
			assertPosNearMm(skelAh.leftUpperArmBone.getPosition(), skelRef.leftUpperArmBone.getPosition(), 0.001, "9T L shoulder socket")
			assertPosNearMm(skelAh.rightUpperArmBone.getPosition(), skelRef.rightUpperArmBone.getPosition(), 0.001, "9T R shoulder socket")

			// Verify 9T hand bones follow slot 7 / slot 8 when forearm & hand trackers are absent
			assertQuatNear(skelAh.leftUpperArmBone.getLocalRotation(), skelRef.leftUpperArmBone.getLocalRotation(), 0.01, "9T L_UPPER_ARM")
			assertQuatNear(skelAh.leftLowerArmBone.getLocalRotation(), skelRef.leftLowerArmBone.getLocalRotation(), 0.01, "9T L_LOWER_ARM")
			assertQuatNear(skelAh.leftHandBone.getLocalRotation(), skelRef.leftHandBone.getLocalRotation(), 0.01, "9T L_HAND")
			assertQuatNear(skelAh.leftHandTrackerBone.getLocalRotation(), skelRef.leftHandTrackerBone.getLocalRotation(), 0.01, "9T L_HAND_TRACKER")
			assertQuatNear(skelAh.rightHandBone.getLocalRotation(), skelRef.rightHandBone.getLocalRotation(), 0.01, "9T R_HAND")
			assertQuatNear(skelAh.rightHandTrackerBone.getLocalRotation(), skelRef.rightHandTrackerBone.getLocalRotation(), 0.01, "9T R_HAND_TRACKER")
			assertPosNearMm(skelAh.leftHandBone.getTailPosition(), skelRef.leftHandBone.getTailPosition(), 0.01, "9T L hand tip")
			assertPosNearMm(skelAh.rightHandBone.getTailPosition(), skelRef.rightHandBone.getTailPosition(), 0.01, "9T R hand tip")

			assertTrue(maxBoneStretchMm(skelAh) < 1e-4, "Bone stretch violation: ${maxBoneStretchMm(skelAh)} mm")
		} finally {
			skelAh.ikHeadingManager.shutdown()
			skelRef.ikHeadingManager.shutdown()
			skelRaw.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test6TAnd7TFallbackArmBonesFollowCorrectedUpperChest() {
		for (hasWaist in listOf(false, true)) {
			val positions = ArrayList<TrackerPosition>().apply {
				add(TrackerPosition.HEAD)
				add(TrackerPosition.HIP)
				if (hasWaist) add(TrackerPosition.WAIST)
				add(TrackerPosition.CHEST)
				add(TrackerPosition.LEFT_UPPER_LEG)
				add(TrackerPosition.RIGHT_UPPER_LEG)
				add(TrackerPosition.LEFT_LOWER_LEG)
				add(TrackerPosition.RIGHT_LOWER_LEG)
			}
			val (_, skelAh, mapAh) = makeRig(positions, enforceConstraints = true)
			val (_, skelRef, mapRef) = makeRig(positions, enforceConstraints = true)
			try {
				val qChest = eulerDeg(-18.0, 14.0, 6.0)
				val yawDeg = DoubleArray(9).apply { this[2] = 20.0 }
				for (p in positions) {
					val q = if (p == TrackerPosition.CHEST) qChest else eulerDeg(-5.0, 8.0, 1.0)
					mapAh[p]!!.setRotation(q)
					mapRef[p]!!.setRotation(if (p == TrackerPosition.CHEST) (yawQ(20.0) * q).unit() else q)
				}

				skelAh.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
				skelAh.updatePose()

				skelRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelRef.updatePose()

				val tag = if (hasWaist) "7T" else "6T"
				assertQuatNear(skelAh.leftUpperShoulderBone.getLocalRotation(), skelRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "$tag L_UPPER_SHOULDER")
				assertQuatNear(skelAh.rightUpperShoulderBone.getLocalRotation(), skelRef.rightUpperShoulderBone.getLocalRotation(), 0.01, "$tag R_UPPER_SHOULDER")
				assertQuatNear(skelAh.leftShoulderBone.getLocalRotation(), skelRef.leftShoulderBone.getLocalRotation(), 0.01, "$tag L_SHOULDER")
				assertQuatNear(skelAh.rightShoulderBone.getLocalRotation(), skelRef.rightShoulderBone.getLocalRotation(), 0.01, "$tag R_SHOULDER")
				assertQuatNear(skelAh.leftUpperArmBone.getLocalRotation(), skelRef.leftUpperArmBone.getLocalRotation(), 0.01, "$tag L_UPPER_ARM")
				assertQuatNear(skelAh.leftElbowTrackerBone.getLocalRotation(), skelRef.leftElbowTrackerBone.getLocalRotation(), 0.01, "$tag L_ELBOW_TRK")
				assertQuatNear(skelAh.leftLowerArmBone.getLocalRotation(), skelRef.leftLowerArmBone.getLocalRotation(), 0.01, "$tag L_LOWER_ARM")
				assertQuatNear(skelAh.leftHandBone.getLocalRotation(), skelRef.leftHandBone.getLocalRotation(), 0.01, "$tag L_HAND")
				assertQuatNear(skelAh.leftHandTrackerBone.getLocalRotation(), skelRef.leftHandTrackerBone.getLocalRotation(), 0.01, "$tag L_HAND_TRK")
				assertQuatNear(skelAh.rightUpperArmBone.getLocalRotation(), skelRef.rightUpperArmBone.getLocalRotation(), 0.01, "$tag R_UPPER_ARM")
				assertQuatNear(skelAh.rightElbowTrackerBone.getLocalRotation(), skelRef.rightElbowTrackerBone.getLocalRotation(), 0.01, "$tag R_ELBOW_TRK")
				assertQuatNear(skelAh.rightLowerArmBone.getLocalRotation(), skelRef.rightLowerArmBone.getLocalRotation(), 0.01, "$tag R_LOWER_ARM")
				assertQuatNear(skelAh.rightHandBone.getLocalRotation(), skelRef.rightHandBone.getLocalRotation(), 0.01, "$tag R_HAND")
				assertQuatNear(skelAh.rightHandTrackerBone.getLocalRotation(), skelRef.rightHandTrackerBone.getLocalRotation(), 0.01, "$tag R_HAND_TRK")

				assertPosNearMm(skelAh.leftUpperArmBone.getPosition(), skelRef.leftUpperArmBone.getPosition(), 0.001, "$tag L shoulder socket")
				assertPosNearMm(skelAh.rightUpperArmBone.getPosition(), skelRef.rightUpperArmBone.getPosition(), 0.001, "$tag R shoulder socket")
				assertPosNearMm(skelAh.leftHandBone.getTailPosition(), skelRef.leftHandBone.getTailPosition(), 0.001, "$tag L hand tip")
				assertPosNearMm(skelAh.rightHandBone.getTailPosition(), skelRef.rightHandBone.getTailPosition(), 0.001, "$tag R hand tip")
				assertTrue(maxBoneStretchMm(skelAh) < 1e-4, "$tag bone stretch violation: ${maxBoneStretchMm(skelAh)} mm")
			} finally {
				skelAh.ikHeadingManager.shutdown()
				skelRef.ikHeadingManager.shutdown()
			}
		}

		// 7T with an HMD-mode IMU leftHandTracker (hasPosition = false): left hand stays on physical tracker while right hand follows chest
		val pos7LHand = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_HAND,
		)
		val (_, skelH, mapH) = makeRig(pos7LHand, posHands = emptySet(), enforceConstraints = false)
		try {
			val qChest = eulerDeg(-10.0, 5.0, 0.0)
			val qLHand = eulerDeg(25.0, -35.0, 15.0)
			mapH[TrackerPosition.CHEST]!!.setRotation(qChest)
			mapH[TrackerPosition.LEFT_HAND]!!.setRotation(qLHand)
			skelH.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelH.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			skelH.updatePose()

			assertQuatNear(boneWorldRot(skelH.leftHandBone), qLHand, 0.01, "7T+IMU L_HAND preserved")
			assertQuatNear(boneWorldRot(skelH.leftHandTrackerBone), qLHand, 0.01, "7T+IMU L_HAND_TRK preserved")
			assertQuatNear(boneWorldRot(skelH.rightHandBone), (yawQ(20.0) * qChest).unit(), 0.01, "7T+IMU R_HAND follows chest")
		} finally {
			skelH.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testPhysicalShoulderTrackersSymmetricAndAsymmetricLeftOnly() {
		// 1. Both L + R physical shoulder trackers
		val posBoth = listOf(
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
			TrackerPosition.LEFT_SHOULDER,
			TrackerPosition.RIGHT_SHOULDER,
		)
		val (_, skelBoth, mapBoth) = makeRig(posBoth, enforceConstraints = false)
		val (_, skelBothRef, mapBothRef) = makeRig(posBoth, enforceConstraints = false)
		try {
			val qChest = eulerDeg(-10.0, 5.0, 2.0)
			val qLShTrk = eulerDeg(6.0, -18.0, 9.0)
			val qRShTrk = eulerDeg(-4.0, 28.0, -7.0)
			mapBoth[TrackerPosition.CHEST]!!.setRotation(qChest)
			mapBoth[TrackerPosition.LEFT_SHOULDER]!!.setRotation(qLShTrk)
			mapBoth[TrackerPosition.RIGHT_SHOULDER]!!.setRotation(qRShTrk)
			mapBothRef[TrackerPosition.CHEST]!!.setRotation((yawQ(20.0) * qChest).unit())
			mapBothRef[TrackerPosition.LEFT_SHOULDER]!!.setRotation(qLShTrk)
			mapBothRef[TrackerPosition.RIGHT_SHOULDER]!!.setRotation(qRShTrk)

			skelBoth.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelBoth.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			skelBoth.updatePose()

			skelBothRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelBothRef.updatePose()

			// Upper shoulders follow corrected upperChest (constraint parent frame); shoulder bones keep physical tracker
			assertQuatNear(skelBoth.leftUpperShoulderBone.getLocalRotation(), skelBothRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "L+R sh: L_UPPER_SHOULDER")
			assertQuatNear(skelBoth.rightUpperShoulderBone.getLocalRotation(), skelBothRef.rightUpperShoulderBone.getLocalRotation(), 0.01, "L+R sh: R_UPPER_SHOULDER")
			assertQuatNear(boneWorldRot(skelBoth.leftShoulderBone), qLShTrk, 0.01, "L+R sh: L_SHOULDER keeps physical tracker")
			assertQuatNear(boneWorldRot(skelBoth.rightShoulderBone), qRShTrk, 0.01, "L+R sh: R_SHOULDER keeps physical tracker")
			assertQuatNear(skelBoth.leftShoulderBone.getLocalRotation(), skelBothRef.leftShoulderBone.getLocalRotation(), 0.01, "L+R sh: L_SHOULDER exact ref")
			assertQuatNear(skelBoth.rightShoulderBone.getLocalRotation(), skelBothRef.rightShoulderBone.getLocalRotation(), 0.01, "L+R sh: R_SHOULDER exact ref")
			assertTrue(maxBoneStretchMm(skelBoth) < 1e-4, "L+R sh bone stretch: ${maxBoneStretchMm(skelBoth)} mm")
		} finally {
			skelBoth.ikHeadingManager.shutdown()
			skelBothRef.ikHeadingManager.shutdown()
		}

		// 2. Asymmetric L-only physical shoulder tracker (left preserved, right follows corrected chest)
		val posLeftOnly = posBoth.filter { it != TrackerPosition.RIGHT_SHOULDER }
		val (_, skelAsym, mapAsym) = makeRig(posLeftOnly, enforceConstraints = false)
		val (_, skelAsymRef, mapAsymRef) = makeRig(posLeftOnly, enforceConstraints = false)
		try {
			val qChest = eulerDeg(-12.0, 8.0, 3.0)
			val qLShTrk = eulerDeg(8.0, -22.0, 5.0)
			mapAsym[TrackerPosition.CHEST]!!.setRotation(qChest)
			mapAsym[TrackerPosition.LEFT_SHOULDER]!!.setRotation(qLShTrk)
			mapAsymRef[TrackerPosition.CHEST]!!.setRotation((yawQ(20.0) * qChest).unit())
			mapAsymRef[TrackerPosition.LEFT_SHOULDER]!!.setRotation(qLShTrk)

			skelAsym.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelAsym.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			skelAsym.updatePose()

			skelAsymRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelAsymRef.updatePose()

			assertQuatNear(skelAsym.leftUpperShoulderBone.getLocalRotation(), skelAsymRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "Asym L-only: L_UPPER_SHOULDER")
			assertQuatNear(boneWorldRot(skelAsym.leftShoulderBone), qLShTrk, 0.01, "Asym L-only: L_SHOULDER keeps physical tracker")
			assertQuatNear(skelAsym.rightUpperShoulderBone.getLocalRotation(), skelAsymRef.rightUpperShoulderBone.getLocalRotation(), 0.01, "Asym L-only: R_UPPER_SHOULDER")
			assertQuatNear(skelAsym.rightShoulderBone.getLocalRotation(), skelAsymRef.rightShoulderBone.getLocalRotation(), 0.01, "Asym L-only: R_SHOULDER follows chest")
			assertPosNearMm(skelAsym.rightUpperArmBone.getPosition(), skelAsymRef.rightUpperArmBone.getPosition(), 0.001, "Asym L-only: R shoulder socket")
			assertTrue(maxBoneStretchMm(skelAsym) < 1e-4, "Asym L-only bone stretch: ${maxBoneStretchMm(skelAsym)} mm")
		} finally {
			skelAsym.ikHeadingManager.shutdown()
			skelAsymRef.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testControllerArmModeZeroCompoundingAcross100Ticks() {
		// 1. Both arms from 6-DoF controllers: 100 ticks with active CHEST/UA yaw + CHEST mount -> ZERO compounding
		val posCtrl = listOf(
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
		val (_, skelCtrl, mapCtrl) = makeRig(
			posCtrl,
			posHands = setOf(TrackerPosition.LEFT_HAND, TrackerPosition.RIGHT_HAND),
			enforceConstraints = false,
		)
		try {
			assertTrue(skelCtrl.isTrackingLeftArmFromController, "Expected left arm tracked from controller")
			assertTrue(skelCtrl.isTrackingRightArmFromController, "Expected right arm tracked from controller")

			mapCtrl[TrackerPosition.CHEST]!!.setRotation(eulerDeg(-10.0, 15.0, 4.0))
			mapCtrl[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(eulerDeg(-15.0, 8.0, 6.0))
			mapCtrl[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(eulerDeg(-12.0, -9.0, -5.0))
			mapCtrl[TrackerPosition.LEFT_HAND]!!.setRotation(eulerDeg(5.0, 20.0, 10.0))
			mapCtrl[TrackerPosition.RIGHT_HAND]!!.setRotation(eulerDeg(-5.0, -18.0, -8.0))

			skelCtrl.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					onlineMountingEnabled = true,
					rigidSpineIkEnabled = false,
					poseDisagreementGuardEnabled = false,
				),
			)
			skelCtrl.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
				doubleArrayOf(0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 15.0, -12.0),
			)
			skelCtrl.ikHeadingManager.onlineMounting.setOffsetsDegForTest(
				floatArrayOf(0f, 0f, 18f, 0f, 0f, 0f, 0f),
			)

			var nowNs = 1_000_000_000L
			skelCtrl.updatePose(nowNs)
			val snap = mapOf(
				"L_UPPER_SHOULDER" to skelCtrl.leftUpperShoulderBone.getLocalRotation(),
				"R_UPPER_SHOULDER" to skelCtrl.rightUpperShoulderBone.getLocalRotation(),
				"L_SHOULDER" to skelCtrl.leftShoulderBone.getLocalRotation(),
				"R_SHOULDER" to skelCtrl.rightShoulderBone.getLocalRotation(),
				"L_UPPER_ARM" to skelCtrl.leftUpperArmBone.getLocalRotation(),
				"R_UPPER_ARM" to skelCtrl.rightUpperArmBone.getLocalRotation(),
				"L_ELBOW_TRK" to skelCtrl.leftElbowTrackerBone.getLocalRotation(),
				"R_ELBOW_TRK" to skelCtrl.rightElbowTrackerBone.getLocalRotation(),
				"L_LOWER_ARM" to skelCtrl.leftLowerArmBone.getLocalRotation(),
				"R_LOWER_ARM" to skelCtrl.rightLowerArmBone.getLocalRotation(),
				"L_HAND" to skelCtrl.leftHandBone.getLocalRotation(),
				"R_HAND" to skelCtrl.rightHandBone.getLocalRotation(),
			)
			repeat(100) {
				nowNs += 5_000_000L
				skelCtrl.updatePose(nowNs)
			}
			val after = mapOf(
				"L_UPPER_SHOULDER" to skelCtrl.leftUpperShoulderBone.getLocalRotation(),
				"R_UPPER_SHOULDER" to skelCtrl.rightUpperShoulderBone.getLocalRotation(),
				"L_SHOULDER" to skelCtrl.leftShoulderBone.getLocalRotation(),
				"R_SHOULDER" to skelCtrl.rightShoulderBone.getLocalRotation(),
				"L_UPPER_ARM" to skelCtrl.leftUpperArmBone.getLocalRotation(),
				"R_UPPER_ARM" to skelCtrl.rightUpperArmBone.getLocalRotation(),
				"L_ELBOW_TRK" to skelCtrl.leftElbowTrackerBone.getLocalRotation(),
				"R_ELBOW_TRK" to skelCtrl.rightElbowTrackerBone.getLocalRotation(),
				"L_LOWER_ARM" to skelCtrl.leftLowerArmBone.getLocalRotation(),
				"R_LOWER_ARM" to skelCtrl.rightLowerArmBone.getLocalRotation(),
				"L_HAND" to skelCtrl.leftHandBone.getLocalRotation(),
				"R_HAND" to skelCtrl.rightHandBone.getLocalRotation(),
			)
			for ((name, q0) in snap) {
				assertQuatNear(after[name]!!, q0, 1e-4, "Controller-mode 100-tick $name compounding")
			}
			assertTrue(maxBoneStretchMm(skelCtrl) < 1e-4, "Controller-mode bone stretch: ${maxBoneStretchMm(skelCtrl)} mm")
		} finally {
			skelCtrl.ikHeadingManager.shutdown()
		}

		// 2. Asymmetric controller mode (L from controller, R from HMD): L untouched, R shoulder follows chest
		val posAsymCtrl = posCtrl.filter { it != TrackerPosition.RIGHT_HAND }
		val (_, skelAc, mapAc) = makeRig(
			posAsymCtrl,
			posHands = setOf(TrackerPosition.LEFT_HAND),
			enforceConstraints = false,
		)
		try {
			assertTrue(skelAc.isTrackingLeftArmFromController)
			assertTrue(!skelAc.isTrackingRightArmFromController)
			val qChest = eulerDeg(-12.0, 10.0, 2.0)
			mapAc[TrackerPosition.CHEST]!!.setRotation(qChest)
			skelAc.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelAc.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			val lShBefore = skelAc.leftShoulderBone.getLocalRotation()
			skelAc.updatePose()
			assertQuatNear(skelAc.leftShoulderBone.getLocalRotation(), lShBefore, 1e-4, "Asym ctrl: L_SHOULDER untouched")
			assertQuatNear(boneWorldRot(skelAc.rightUpperShoulderBone), (yawQ(20.0) * qChest).unit(), 0.01, "Asym ctrl: R_UPPER_SHOULDER follows chest")
			assertQuatNear(boneWorldRot(skelAc.rightShoulderBone), (yawQ(20.0) * qChest).unit(), 0.01, "Asym ctrl: R_SHOULDER follows chest")
		} finally {
			skelAc.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testDualChestPreservesDedicatedUpperChestAndSingleUpperChestOnlyStillSyncs() {
		// 1. Dual chest (CHEST + dedicated UPPER_CHEST): slot 2 corrections must NOT rotate upperChest or shoulders
		val posDual = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.UPPER_CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM,
			TrackerPosition.RIGHT_UPPER_ARM,
		)
		val (_, skelDual, mapDual) = makeRig(posDual, enforceConstraints = false)
		try {
			val qChest = eulerDeg(-15.0, 5.0, 0.0)
			val qDedUch = eulerDeg(-6.0, 35.0, 8.0)
			mapDual[TrackerPosition.CHEST]!!.setRotation(qChest)
			mapDual[TrackerPosition.UPPER_CHEST]!!.setRotation(qDedUch)

			skelDual.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					onlineMountingEnabled = true,
					rigidSpineIkEnabled = false,
					poseDisagreementGuardEnabled = false,
				),
			)
			skelDual.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			skelDual.ikHeadingManager.onlineMounting.setOffsetsDegForTest(floatArrayOf(0f, 0f, 18f, 0f, 0f, 0f, 0f))
			skelDual.updatePose()

			// chestBone receives slot 2 yaw + mount (-mHat), while upperChestBone, chestTrackerBone & shoulders stay on dedicated UPPER_CHEST
			val expectedChest = ((yawQ(20.0) * qChest).unit() * yawQ(-18.0)).unit()
			assertQuatNear(boneWorldRot(skelDual.chestBone), expectedChest, 0.01, "Dual chest: chestBone rotated by slot 2")
			assertQuatNear(boneWorldRot(skelDual.upperChestBone), qDedUch, 0.01, "Dual chest: upperChestBone preserved")
			assertQuatNear(boneWorldRot(skelDual.chestTrackerBone), qDedUch, 0.01, "Dual chest: chestTrackerBone preserved")
			assertQuatNear(boneWorldRot(skelDual.leftUpperShoulderBone), qDedUch, 0.01, "Dual chest: L_UPPER_SHOULDER preserved")
			assertQuatNear(boneWorldRot(skelDual.rightUpperShoulderBone), qDedUch, 0.01, "Dual chest: R_UPPER_SHOULDER preserved")
			assertQuatNear(boneWorldRot(skelDual.leftShoulderBone), qDedUch, 0.01, "Dual chest: L_SHOULDER preserved")
			assertQuatNear(boneWorldRot(skelDual.rightShoulderBone), qDedUch, 0.01, "Dual chest: R_SHOULDER preserved")
		} finally {
			skelDual.ikHeadingManager.shutdown()
		}

		// 2. Single UPPER_CHEST-only user (chestTracker == null, upperChestTracker != null): slot 2 drives upperChest + shoulders
		val posUchOnly = posDual.filter { it != TrackerPosition.CHEST }
		val (_, skelUch, mapUch) = makeRig(posUchOnly, enforceConstraints = false)
		val (_, skelUchRef, mapUchRef) = makeRig(posUchOnly, enforceConstraints = false)
		try {
			val qUch = eulerDeg(-16.0, 12.0, 5.0)
			val qUchExpected = ((yawQ(20.0) * qUch).unit() * yawQ(-18.0)).unit()
			mapUch[TrackerPosition.UPPER_CHEST]!!.setRotation(qUch)
			mapUchRef[TrackerPosition.UPPER_CHEST]!!.setRotation(qUchExpected)

			skelUch.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					onlineMountingEnabled = true,
					rigidSpineIkEnabled = false,
					poseDisagreementGuardEnabled = false,
				),
			)
			skelUch.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9).apply { this[2] = 20.0 })
			skelUch.ikHeadingManager.onlineMounting.setOffsetsDegForTest(floatArrayOf(0f, 0f, 18f, 0f, 0f, 0f, 0f))
			skelUch.updatePose()

			skelUchRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			skelUchRef.updatePose()

			assertQuatNear(skelUch.upperChestBone.getLocalRotation(), skelUchRef.upperChestBone.getLocalRotation(), 0.01, "Single UPPER_CHEST: upperChestBone")
			assertQuatNear(skelUch.leftUpperShoulderBone.getLocalRotation(), skelUchRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "Single UPPER_CHEST: L_UPPER_SHOULDER")
			assertQuatNear(skelUch.leftShoulderBone.getLocalRotation(), skelUchRef.leftShoulderBone.getLocalRotation(), 0.01, "Single UPPER_CHEST: L_SHOULDER")
			assertQuatNear(skelUch.rightShoulderBone.getLocalRotation(), skelUchRef.rightShoulderBone.getLocalRotation(), 0.01, "Single UPPER_CHEST: R_SHOULDER")
			assertPosNearMm(skelUch.leftUpperArmBone.getPosition(), skelUchRef.leftUpperArmBone.getPosition(), 0.001, "Single UPPER_CHEST: L socket")
			assertPosNearMm(skelUch.rightUpperArmBone.getPosition(), skelUchRef.rightUpperArmBone.getPosition(), 0.001, "Single UPPER_CHEST: R socket")
		} finally {
			skelUch.ikHeadingManager.shutdown()
			skelUchRef.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSiblingModulesOnlineMountingDisturbanceFilterSmoothSpineAndPauseTracking() {
		val pos9 = listOf(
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
		)

		// 1. OnlineMountingEstimator local-Y chest mount on tilted 3D chest (non-commuting shoulder rotationOffset)
		run {
			val (_, skelOm, mapOm) = makeRig(pos9, enforceConstraints = true)
			val (_, skelRef, mapRef) = makeRig(pos9, enforceConstraints = true)
			try {
				val qChestTilted = eulerDeg(-25.0, 12.0, 15.0)
				val mountDeg = 22.0
				mapOm[TrackerPosition.CHEST]!!.setRotation(qChestTilted)
				mapRef[TrackerPosition.CHEST]!!.setRotation((qChestTilted * yawQ(-mountDeg)).unit())

				skelOm.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(
						autoHeadingEnabled = false,
						onlineMountingEnabled = true,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					),
				)
				skelOm.ikHeadingManager.onlineMounting.setOffsetsDegForTest(
					floatArrayOf(0f, 0f, mountDeg.toFloat(), 0f, 0f, 0f, 0f),
				)
				skelOm.updatePose()

				skelRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelRef.updatePose()

				// Prove naive wrong-order right-multiply on shoulderBone would diverge strongly (>15 deg)
				val wrongOrderLSh = (skelOm.leftShoulderBone.rotationOffset * yawQ(mountDeg)).unit()
				val rightOrderLSh = (yawQ(mountDeg) * skelOm.leftShoulderBone.rotationOffset).unit()
				assertTrue(
					IkMath.quatAngleDeg(wrongOrderLSh, rightOrderLSh) > 15.0,
					"Expected non-commuting shoulder rotationOffset test geometry",
				)

				assertQuatNear(skelOm.leftUpperShoulderBone.getLocalRotation(), skelRef.leftUpperShoulderBone.getLocalRotation(), 0.01, "OnlineMounting L_UPPER_SHOULDER")
				assertQuatNear(skelOm.rightUpperShoulderBone.getLocalRotation(), skelRef.rightUpperShoulderBone.getLocalRotation(), 0.01, "OnlineMounting R_UPPER_SHOULDER")
				assertQuatNear(skelOm.leftShoulderBone.getLocalRotation(), skelRef.leftShoulderBone.getLocalRotation(), 0.01, "OnlineMounting L_SHOULDER")
				assertQuatNear(skelOm.rightShoulderBone.getLocalRotation(), skelRef.rightShoulderBone.getLocalRotation(), 0.01, "OnlineMounting R_SHOULDER")
				assertPosNearMm(skelOm.leftUpperArmBone.getPosition(), skelRef.leftUpperArmBone.getPosition(), 0.001, "OnlineMounting L socket")
				assertPosNearMm(skelOm.rightUpperArmBone.getPosition(), skelRef.rightUpperArmBone.getPosition(), 0.001, "OnlineMounting R socket")
				assertTrue(maxBoneStretchMm(skelOm) < 1e-4, "OnlineMounting bone stretch: ${maxBoneStretchMm(skelOm)} mm")
			} finally {
				skelOm.ikHeadingManager.shutdown()
				skelRef.ikHeadingManager.shutdown()
			}
		}

		// 2. HighDisturbanceTrackerFilter +55 deg chest poke damping syncs shoulders to damped upperChest
		run {
			val (_, skelDf, mapDf) = makeRig(pos9, enforceConstraints = false)
			try {
				skelDf.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(
						autoHeadingEnabled = false,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = true,
					),
				)
				val dtNs = 5_000_000L // 200 Hz
				var nowNs = 10_000_000_000L
				// Clean 1.0 s warmup so K9_Final V2 filters boot past 0.36 s span-boot warmup
				for (i in 0 until 200) {
					mapDf[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in pos9) {
						mapDf[p]!!.setRotation(Quaternion.IDENTITY)
						if (p != TrackerPosition.HEAD) mapDf[p]!!.setAcceleration(Vector3.NULL)
					}
					skelDf.updatePose(nowNs)
					nowNs += dtNs
				}
				// Inject abrupt +55 deg chest poke (isolated to CHEST tracker while WAIST/HIP/HMD stay still)
				var dampedObserved = false
				for (i in 0 until 20) {
					val frac = ((i + 1) / 4.0).coerceAtMost(1.0)
					val pokeDeg = 55.0 * frac
					mapDf[TrackerPosition.CHEST]!!.setRotation(eulerDeg(pokeDeg * 0.5, pokeDeg, pokeDeg * 0.3))
					mapDf[TrackerPosition.CHEST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
					skelDf.updatePose(nowNs)
					nowNs += dtNs
					if (skelDf.ikHeadingManager.highDisturbanceFilter.isSlotDamped(2)) {
						val qUch = boneWorldRot(skelDf.upperChestBone)
						val rawDiffDeg = IkMath.quatAngleDeg(qUch, mapDf[TrackerPosition.CHEST]!!.getRotation())
						if (rawDiffDeg > 5.0) {
							dampedObserved = true
							assertQuatNear(boneWorldRot(skelDf.leftUpperShoulderBone), qUch, 0.01, "DisturbanceFilter L_UPPER_SHOULDER")
							assertQuatNear(boneWorldRot(skelDf.rightUpperShoulderBone), qUch, 0.01, "DisturbanceFilter R_UPPER_SHOULDER")
							assertQuatNear(boneWorldRot(skelDf.leftShoulderBone), qUch, 0.01, "DisturbanceFilter L_SHOULDER")
							assertQuatNear(boneWorldRot(skelDf.rightShoulderBone), qUch, 0.01, "DisturbanceFilter R_SHOULDER")
							assertTrue(maxBoneStretchMm(skelDf) < 1e-4, "DisturbanceFilter bone stretch: ${maxBoneStretchMm(skelDf)} mm")
						}
					}
				}
				assertTrue(dampedObserved, "Expected HighDisturbanceTrackerFilter to damp +55 deg chest poke (>5 deg attenuation)")
			} finally {
				skelDf.ikHeadingManager.shutdown()
			}
		}

		// 3. AnalyticalSmoothSpine deep forward bend syncs shoulders to Cosserat-smoothed upperChest
		run {
			val (_, skelSp, mapSp) = makeRig(pos9, enforceConstraints = false)
			try {
				skelSp.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(
						autoHeadingEnabled = false,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = true,
						poseDisagreementGuardEnabled = false,
					),
				)
				val dtNs = 20_000_000L
				var nowNs = 20_000_000_000L
				// Establish standing posture
				for (i in 0 until 25) {
					mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in pos9) mapSp[p]!!.setRotation(Quaternion.IDENTITY)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}
				// Deep forward bow
				val qHeadBow = eulerDeg(-52.0, 0.0, 0.0)
				val qChestBow = eulerDeg(-48.0, 0.0, 0.0)
				val qWaistBow = eulerDeg(-28.0, 0.0, 0.0)
				val qHipBow = eulerDeg(-12.0, 0.0, 0.0)
				for (i in 0 until 30) {
					mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.38f, -0.28f)
					mapSp[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					mapSp[TrackerPosition.CHEST]!!.setRotation(qChestBow)
					mapSp[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
					mapSp[TrackerPosition.HIP]!!.setRotation(qHipBow)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}
				assertTrue(skelSp.analyticalSpine.isActive, "AnalyticalSmoothSpine must engage on deep forward bow")
				assertTrue(skelSp.ikHeadingManager.didSpineIkModifyBones(), "AnalyticalSmoothSpine must modify spine bones")
				val qUchSmoothed = boneWorldRot(skelSp.upperChestBone)
				val bendShiftDeg = IkMath.quatAngleDeg(qUchSmoothed, qChestBow)
				assertTrue(bendShiftDeg > 1.0, "Expected smoothed upperChest to differ from raw chest by >1 deg, got $bendShiftDeg deg")

				assertQuatNear(boneWorldRot(skelSp.leftUpperShoulderBone), qUchSmoothed, 0.01, "SmoothSpine L_UPPER_SHOULDER")
				assertQuatNear(boneWorldRot(skelSp.rightUpperShoulderBone), qUchSmoothed, 0.01, "SmoothSpine R_UPPER_SHOULDER")
				assertQuatNear(boneWorldRot(skelSp.leftShoulderBone), qUchSmoothed, 0.01, "SmoothSpine L_SHOULDER")
				assertQuatNear(boneWorldRot(skelSp.rightShoulderBone), qUchSmoothed, 0.01, "SmoothSpine R_SHOULDER")
				assertTrue(maxBoneStretchMm(skelSp) < 1e-4, "SmoothSpine bone stretch: ${maxBoneStretchMm(skelSp)} mm")
			} finally {
				skelSp.ikHeadingManager.shutdown()
			}
		}

		// 4. pauseTracking 100-tick zero compounding on shoulders, upperChest, and arms
		run {
			val (hpmPause, skelPause, mapPause) = makeRig(pos9, enforceConstraints = true)
			try {
				mapPause[TrackerPosition.CHEST]!!.setRotation(eulerDeg(-14.0, 12.0, 4.0))
				mapPause[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(eulerDeg(-18.0, 8.0, 10.0))
				mapPause[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(eulerDeg(-16.0, -8.0, -10.0))
				skelPause.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(
						autoHeadingEnabled = true,
						onlineMountingEnabled = true,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					),
				)
				skelPause.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
					doubleArrayOf(0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 15.0, -12.0),
				)
				skelPause.ikHeadingManager.onlineMounting.setOffsetsDegForTest(
					floatArrayOf(0f, 0f, 15f, 0f, 0f, 0f, 0f),
				)
				var nowNs = 30_000_000_000L
				skelPause.updatePose(nowNs)

				hpmPause.setPauseTracking(true, "shoulder-sync-unit-test")
				val pausedSnap = mapOf(
					"UPPER_CHEST" to skelPause.upperChestBone.getLocalRotation(),
					"L_UPPER_SHOULDER" to skelPause.leftUpperShoulderBone.getLocalRotation(),
					"R_UPPER_SHOULDER" to skelPause.rightUpperShoulderBone.getLocalRotation(),
					"L_SHOULDER" to skelPause.leftShoulderBone.getLocalRotation(),
					"R_SHOULDER" to skelPause.rightShoulderBone.getLocalRotation(),
					"L_UPPER_ARM" to skelPause.leftUpperArmBone.getLocalRotation(),
					"R_UPPER_ARM" to skelPause.rightUpperArmBone.getLocalRotation(),
					"L_HAND" to skelPause.leftHandBone.getLocalRotation(),
					"R_HAND" to skelPause.rightHandBone.getLocalRotation(),
				)
				repeat(100) {
					nowNs += 5_000_000L
					skelPause.updatePose(nowNs)
				}
				val pausedAfter = mapOf(
					"UPPER_CHEST" to skelPause.upperChestBone.getLocalRotation(),
					"L_UPPER_SHOULDER" to skelPause.leftUpperShoulderBone.getLocalRotation(),
					"R_UPPER_SHOULDER" to skelPause.rightUpperShoulderBone.getLocalRotation(),
					"L_SHOULDER" to skelPause.leftShoulderBone.getLocalRotation(),
					"R_SHOULDER" to skelPause.rightShoulderBone.getLocalRotation(),
					"L_UPPER_ARM" to skelPause.leftUpperArmBone.getLocalRotation(),
					"R_UPPER_ARM" to skelPause.rightUpperArmBone.getLocalRotation(),
					"L_HAND" to skelPause.leftHandBone.getLocalRotation(),
					"R_HAND" to skelPause.rightHandBone.getLocalRotation(),
				)
				for ((name, q0) in pausedSnap) {
					assertQuatNear(pausedAfter[name]!!, q0, 1e-4, "pauseTracking 100-tick $name compounding")
				}
				assertTrue(maxBoneStretchMm(skelPause) < 1e-4, "pauseTracking bone stretch: ${maxBoneStretchMm(skelPause)} mm")
			} finally {
				skelPause.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testSmoothSpineShoulderSyncDoesNotDoubleClampArmsAtTwistBranchCut() {
		// Reproduces 074153 f=27832 -> 27833 asymmetric Pass-1 + Pass-2 double-clamp:
		// deep forward bow tilts upperChestBone (~10-18 deg around world X), while abducted L_UA
		// aligns its local -Y twist axis with world X and crosses the +/-180 deg TWIST_SWING cut.
		val pos9 = listOf(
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
		)
		val (_, skel, map) = makeRig(pos9, enforceConstraints = true)
		val (_, skelSinglePass, mapSp) = makeRig(pos9, enforceConstraints = false)
		try {
			val cfg = IkHeadingConfig(
				autoHeadingEnabled = false,
				onlineMountingEnabled = false,
				rigidSpineIkEnabled = true,
				poseDisagreementGuardEnabled = false,
			)
			skel.ikHeadingManager.applyConfigToModules(cfg)
			skelSinglePass.ikHeadingManager.applyConfigToModules(cfg)

			val dtNs = 20_000_000L
			var nowNs = 40_000_000_000L
			// Standing warmup
			for (i in 0 until 25) {
				map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
				mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
				for (p in pos9) {
					map[p]!!.setRotation(Quaternion.IDENTITY)
					mapSp[p]!!.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose(nowNs)
				skelSinglePass.updatePose(nowNs)
				nowNs += dtNs
			}

			// Deep forward bow (looking forward while torso bends sharply) so AnalyticalSmoothSpine
			// tilts upperChestBone strongly (~12-20 deg) around world X relative to raw chest
			val qHeadBow = eulerDeg(-5.0, 0.0, 0.0)
			val qChestBow = eulerDeg(-75.0, 0.0, 0.0)
			val qWaistBow = eulerDeg(-45.0, 0.0, 0.0)
			val qHipBow = eulerDeg(-20.0, 0.0, 0.0)
			val pHeadBow = Vector3(0f, 1.32f, -0.36f)
			for (i in 0 until 35) {
				for (m in listOf(map, mapSp)) {
					m[TrackerPosition.HEAD]!!.position = pHeadBow
					m[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
					m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
					m[TrackerPosition.HIP]!!.setRotation(qHipBow)
				}
				skel.updatePose(nowNs)
				skelSinglePass.updatePose(nowNs)
				nowNs += dtNs
			}
			assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "AnalyticalSmoothSpine must be active during deep bow")
			val spineTiltDeg = IkMath.quatAngleDeg(boneWorldRot(skel.upperChestBone), qChestBow)
			assertTrue(spineTiltDeg > 8.0, "Expected >8 deg upperChest spine tilt on deep bow, got $spineTiltDeg deg")

			// Sweep L_UA twist across the +/-180 deg branch cut with arm abducted 90 deg around Z
			// so upperChest X-pitch projects directly onto L_UA's -Y twist axis.
			val uaOff = skel.leftUpperArmBone.rotationOffset
			val swing90Z = Quaternion.fromRotationVector(Vector3(0f, 0f, (PI * 0.5).toFloat())).unit()
			fun luaWorldForPreSpineTwist(twDeg: Double): Quaternion {
				val qTwistNegY = Quaternion.fromRotationVector(Vector3(0f, -Math.toRadians(twDeg).toFloat(), 0f)).unit()
				return (qChestBow * uaOff * swing90Z * qTwistNegY * uaOff.inv()).unit()
			}

			// Sweep across both the pre-spine and post-spine +/-180 deg branch cuts in 1-deg steps
			var maxLuaStepDeg = 0.0
			var maxLlaStepDeg = 0.0
			var prevLua: Quaternion? = null
			var prevLla: Quaternion? = null
			var maxSinglePassParityErrDeg = 0.0
			for (stepIdx in -25..25) {
				val twDeg = 180.0 + stepIdx.toDouble() // 155..205 deg (crosses +/-180 deg relative to both pre- and post-spine shoulders)
				val qLua = luaWorldForPreSpineTwist(twDeg)
				map[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(qLua)
				mapSp[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(qLua)

				skel.updatePose(nowNs)

				// Ground-truth single-pass constraint reference: run spine IK unconstrained, then constrain ONCE
				skelSinglePass.updatePose(nowNs)
				skelSinglePass.headBone.updateWithConstraints(false)

				val curLua = skel.leftUpperArmBone.getLocalRotation()
				val curLla = skel.leftLowerArmBone.getLocalRotation()
				val curLHand = skel.leftHandBone.getLocalRotation()
				val refLua = skelSinglePass.leftUpperArmBone.getLocalRotation()
				val refLla = skelSinglePass.leftLowerArmBone.getLocalRotation()
				val refLHand = skelSinglePass.leftHandBone.getLocalRotation()

				maxSinglePassParityErrDeg = max(maxSinglePassParityErrDeg, IkMath.quatAngleDeg(curLua, refLua))
				maxSinglePassParityErrDeg = max(maxSinglePassParityErrDeg, IkMath.quatAngleDeg(curLla, refLla))
				maxSinglePassParityErrDeg = max(maxSinglePassParityErrDeg, IkMath.quatAngleDeg(curLHand, refLHand))

				if (prevLua != null && prevLla != null) {
					maxLuaStepDeg = max(maxLuaStepDeg, IkMath.quatAngleDeg(prevLua, curLua))
					maxLlaStepDeg = max(maxLlaStepDeg, IkMath.quatAngleDeg(prevLla, curLla))
				}
				prevLua = curLua
				prevLla = curLla
				assertTrue(maxBoneStretchMm(skel) < 1e-4, "Double-clamp sweep bone stretch: ${maxBoneStretchMm(skel)} mm")
				nowNs += dtNs
			}

			// Single-pass 120 deg twist clamp bounds the +/-180 deg branch-cut flip to <= 121.0 deg
			// (never inflated to ~135-138 deg by asymmetric Pass-1 + Pass-2 double clamping),
			// and L_LA LOOSE_HINGE (40 deg allowed deviation) stays <= 40.5 deg (never ~58 deg).
			assertTrue(
				maxSinglePassParityErrDeg < 0.05,
				"Arm bones must match single-pass post-spine constraint reference (<0.05 deg), got $maxSinglePassParityErrDeg deg",
			)
			assertTrue(
				maxLuaStepDeg <= 121.0,
				"L_UA single-frame branch-cut step must stay <= 121.0 deg (never double-clamped ~138 deg), got $maxLuaStepDeg deg",
			)
			assertTrue(
				maxLlaStepDeg <= 40.5,
				"L_LA single-frame branch-cut step must stay <= 40.5 deg (never double-clamped ~58 deg), got $maxLlaStepDeg deg",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
			skelSinglePass.ikHeadingManager.shutdown()
		}
	}
}

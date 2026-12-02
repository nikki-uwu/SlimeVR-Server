package dev.slimevr.unit

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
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
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class SixTSpineAndConstraintParityTest {

	companion object {
		private val POS_6T_WAIST_CHEST = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val POS_6T_HIP_CHEST = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val POS_6T_HIP_UPPER_CHEST = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.UPPER_CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val POS_7T = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val POS_9T = listOf(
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

		private val POS_DUAL_CHEST = listOf(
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

		private fun yawQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f).unit()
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
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "sixt_$pos",
			displayName = "SIXT $pos",
			trackerPosition = pos,
			hasPosition = isHmd,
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
			}
		}

		private fun makeRig(
			positions: List<TrackerPosition>,
			enforceConstraints: Boolean = false,
			extSpine: Boolean = true,
			extPelvis: Boolean = true,
		): Triple<HumanPoseManager, HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, p ->
				val isHmd = (p == TrackerPosition.HEAD)
				val t = makeTracker(idx + 1, p, isHmd = isHmd)
				map[p] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.analyticalSpine.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, enforceConstraints)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, extSpine)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, extPelvis)
			skel.updateToggleState(SkeletonConfigToggles.FORCE_ARMS_FROM_HMD, false)
			return Triple(hpm, skel, map)
		}

		private fun boneWorldRot(b: Bone): Quaternion = (b.getLocalRotation() * b.rotationOffset.inv()).unit()

		private fun posErrMm(a: Vector3, b: Vector3): Double = (a - b).len().toDouble() * 1000.0

		private fun assertQuatNear(actual: Quaternion, expected: Quaternion, tolDeg: Double, label: String) {
			val errDeg = IkMath.quatAngleDeg(actual, expected)
			assertTrue(errDeg < tolDeg, "$label exceeded $tolDeg deg: got $errDeg deg")
		}

		private fun assertPosNearMm(actual: Vector3, expected: Vector3, tolMm: Double, label: String) {
			val errMm = posErrMm(actual, expected)
			assertTrue(errMm < tolMm, "$label exceeded $tolMm mm: got $errMm mm")
		}

		private fun maxBoneStretchMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone,
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.chestTrackerBone,
				skel.waistBone,
				skel.hipBone,
				skel.hipTrackerBone,
				skel.leftHipBone,
				skel.rightHipBone,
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

		private fun warmupDisturbanceFilter(
			skel: HumanSkeleton,
			map: Map<TrackerPosition, Tracker>,
			cleanPose: Map<TrackerPosition, Quaternion>,
			startNs: Long,
			dtNs: Long = 5_000_000L,
			ticks: Int = 200,
		): Long {
			var nowNs = startNs
			for (i in 0 until ticks) {
				map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
				for ((p, t) in map) {
					t.setRotation(cleanPose[p] ?: Quaternion.IDENTITY)
					if (p != TrackerPosition.HEAD) t.setAcceleration(Vector3.NULL)
				}
				skel.updatePose(nowNs)
				nowNs += dtNs
			}
			return nowNs
		}
	}

	@Test
	fun test6TWaistChestWaistPokeDampsWaistBoneAndChestPokeDoesNotClobberWaist() {
		val qWaistClean = eulerDeg(-8.0, 25.0, 3.0)
		val qChestClean = eulerDeg(-14.0, -15.0, -4.0)
		assertTrue(
			IkMath.quatAngleDeg(qWaistClean, qChestClean) > 35.0,
			"Expected distinct waist and chest poses (>35 deg apart)",
		)
		val cleanPose = mapOf(
			TrackerPosition.HEAD to Quaternion.IDENTITY,
			TrackerPosition.WAIST to qWaistClean,
			TrackerPosition.CHEST to qChestClean,
			TrackerPosition.LEFT_UPPER_LEG to eulerDeg(-5.0, 10.0, 1.0),
			TrackerPosition.RIGHT_UPPER_LEG to eulerDeg(-5.0, 10.0, -1.0),
			TrackerPosition.LEFT_LOWER_LEG to eulerDeg(5.0, 10.0, 0.0),
			TrackerPosition.RIGHT_LOWER_LEG to eulerDeg(5.0, 10.0, 0.0),
		)
		val dfCfg = IkHeadingConfig(
			autoHeadingEnabled = false,
			onlineMountingEnabled = false,
			rigidSpineIkEnabled = false,
			poseDisagreementGuardEnabled = true,
		)
		val dtNs = 5_000_000L

		for (extSpine in listOf(true, false)) {
			// Subcase A: abrupt +55 deg poke on WAIST only (CHEST clean)
			run {
				val (_, skel, map) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
				try {
					skel.ikHeadingManager.applyConfigToModules(dfCfg)
					var nowNs = warmupDisturbanceFilter(skel, map, cleanPose, 10_000_000_000L, dtNs)
					var dampedObserved = false
					for (i in 0 until 20) {
						val frac = ((i + 1) / 4.0).coerceAtMost(1.0)
						val pokeDeg = 55.0 * frac
						val qWaistPoked = (eulerDeg(pokeDeg * 0.4, pokeDeg, pokeDeg * 0.3) * qWaistClean).unit()
						map[TrackerPosition.WAIST]!!.setRotation(qWaistPoked)
						map[TrackerPosition.WAIST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
						skel.updatePose(nowNs)
						nowNs += dtNs

						val df = skel.ikHeadingManager.highDisturbanceFilter
						if (df.isSlotDamped(0)) {
							assertFalse(df.isSlotDamped(2), "extSpine=$extSpine: CHEST slot 2 must not damp on WAIST poke")
							val qEff0 = df.getEffectiveSlotQuat(0)
							val rawAttenDeg = IkMath.quatAngleDeg(qEff0, qWaistPoked)
							if (rawAttenDeg > 5.0) {
								dampedObserved = true
								assertQuatNear(boneWorldRot(skel.waistBone), qEff0, 0.05, "extSpine=$extSpine: WAIST bone must follow damped slot 0")
								val waistFromClean = IkMath.quatAngleDeg(boneWorldRot(skel.waistBone), qWaistClean)
								assertTrue(
									waistFromClean < 25.0,
									"extSpine=$extSpine: WAIST bone must be attenuated (<25 deg from clean), got $waistFromClean deg",
								)
								assertQuatNear(boneWorldRot(skel.chestBone), qChestClean, 0.5, "extSpine=$extSpine: CHEST must stay clean")
								assertQuatNear(map[TrackerPosition.WAIST]!!.getRotation(), qWaistPoked, 1e-3, "Raw WAIST tracker must stay unmutated")
								assertTrue(maxBoneStretchMm(skel) < 1e-4, "Bone stretch exceeded 1e-4 mm")
							}
						}
					}
					assertTrue(dampedObserved, "extSpine=$extSpine: expected slot 0 damping on +55 deg WAIST poke")
				} finally {
					skel.ikHeadingManager.shutdown()
				}
			}

			// Subcase B: abrupt +55 deg poke on CHEST only (WAIST clean)
			run {
				val (_, skel, map) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
				try {
					skel.ikHeadingManager.applyConfigToModules(dfCfg)
					var nowNs = warmupDisturbanceFilter(skel, map, cleanPose, 20_000_000_000L, dtNs)
					var dampedObserved = false
					for (i in 0 until 20) {
						val frac = ((i + 1) / 4.0).coerceAtMost(1.0)
						val pokeDeg = 55.0 * frac
						val qChestPoked = (eulerDeg(pokeDeg * 0.5, pokeDeg, pokeDeg * 0.3) * qChestClean).unit()
						map[TrackerPosition.CHEST]!!.setRotation(qChestPoked)
						map[TrackerPosition.CHEST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
						skel.updatePose(nowNs)
						nowNs += dtNs

						val df = skel.ikHeadingManager.highDisturbanceFilter
						if (df.isSlotDamped(2)) {
							assertFalse(df.isSlotDamped(0), "extSpine=$extSpine: WAIST slot 0 must not damp on CHEST poke")
							val qEff2 = df.getEffectiveSlotQuat(2)
							if (IkMath.quatAngleDeg(qEff2, qChestPoked) > 5.0) {
								dampedObserved = true
								assertQuatNear(
									boneWorldRot(skel.waistBone),
									qWaistClean,
									0.05,
									"extSpine=$extSpine: CHEST poke must not clobber clean WAIST bone",
								)
								assertQuatNear(
									boneWorldRot(skel.chestBone),
									qEff2,
									0.05,
									"extSpine=$extSpine: CHEST bone must follow damped slot 2",
								)
								assertTrue(maxBoneStretchMm(skel) < 1e-4, "Bone stretch exceeded 1e-4 mm")
							}
						}
					}
					assertTrue(dampedObserved, "extSpine=$extSpine: expected slot 2 damping on +55 deg CHEST poke")
				} finally {
					skel.ikHeadingManager.shutdown()
				}
			}

			// Subcase C: simultaneous WAIST + CHEST poke
			run {
				val (_, skel, map) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
				try {
					skel.ikHeadingManager.applyConfigToModules(dfCfg)
					var nowNs = warmupDisturbanceFilter(skel, map, cleanPose, 30_000_000_000L, dtNs)
					var bothDampedObserved = false
					for (i in 0 until 20) {
						val frac = ((i + 1) / 4.0).coerceAtMost(1.0)
						val pokeDeg = 55.0 * frac
						val qWaistPoked = (eulerDeg(pokeDeg * 0.4, pokeDeg, pokeDeg * 0.25) * qWaistClean).unit()
						val qChestPoked = (eulerDeg(-pokeDeg * 0.35, -pokeDeg, pokeDeg * 0.3) * qChestClean).unit()
						map[TrackerPosition.WAIST]!!.setRotation(qWaistPoked)
						map[TrackerPosition.WAIST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
						map[TrackerPosition.CHEST]!!.setRotation(qChestPoked)
						map[TrackerPosition.CHEST]!!.setAcceleration(Vector3(-11f * cos(i * 0.5).toFloat(), 0f, 11f * sin(i * 0.5).toFloat()))
						skel.updatePose(nowNs)
						nowNs += dtNs

						val df = skel.ikHeadingManager.highDisturbanceFilter
						if (df.isSlotDamped(0) && df.isSlotDamped(2)) {
							bothDampedObserved = true
							assertQuatNear(boneWorldRot(skel.waistBone), df.getEffectiveSlotQuat(0), 0.05, "extSpine=$extSpine: WAIST must follow slot 0")
							assertQuatNear(boneWorldRot(skel.chestBone), df.getEffectiveSlotQuat(2), 0.05, "extSpine=$extSpine: CHEST must follow slot 2")
							assertTrue(maxBoneStretchMm(skel) < 1e-4, "Bone stretch exceeded 1e-4 mm")
						}
					}
					assertTrue(bothDampedObserved, "extSpine=$extSpine: expected both slot 0 and slot 2 damping")
				} finally {
					skel.ikHeadingManager.shutdown()
				}
			}
		}
	}

	@Test
	fun test6THipChestAndHipUpperChestExtSpineFalseDampingPlus7TInvariance() {
		val dfCfg = IkHeadingConfig(
			autoHeadingEnabled = false,
			onlineMountingEnabled = false,
			rigidSpineIkEnabled = false,
			poseDisagreementGuardEnabled = true,
		)
		val dtNs = 5_000_000L
		val qHipClean = eulerDeg(-7.0, 22.0, 3.0)
		val qWaistClean = eulerDeg(-10.0, 2.0, 1.0)
		val qChestClean = eulerDeg(-14.0, -20.0, -4.0)

		// 1. 6T HIP+CHEST (extSpine=false): CHEST drives waistBone (slot 2), HIP poke does not clobber waistBone
		run {
			val cleanPose = mapOf(
				TrackerPosition.HEAD to Quaternion.IDENTITY,
				TrackerPosition.HIP to qHipClean,
				TrackerPosition.CHEST to qChestClean,
			)
			// 1a. CHEST poke damps waistBone from slot 2
			val (_, skelCh, mapCh) = makeRig(POS_6T_HIP_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				skelCh.ikHeadingManager.applyConfigToModules(dfCfg)
				var nowNs = warmupDisturbanceFilter(skelCh, mapCh, cleanPose, 11_000_000_000L, dtNs)
				var seen = false
				for (i in 0 until 20) {
					val poke = 55.0 * ((i + 1) / 4.0).coerceAtMost(1.0)
					mapCh[TrackerPosition.CHEST]!!.setRotation((eulerDeg(poke * 0.4, poke, poke * 0.3) * qChestClean).unit())
					mapCh[TrackerPosition.CHEST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
					skelCh.updatePose(nowNs)
					nowNs += dtNs
					val df = skelCh.ikHeadingManager.highDisturbanceFilter
					if (df.isSlotDamped(2)) {
						seen = true
						assertQuatNear(boneWorldRot(skelCh.waistBone), df.getEffectiveSlotQuat(2), 0.05, "6T HIP+CHEST waistBone must track damped slot 2")
						assertQuatNear(boneWorldRot(skelCh.hipBone), qHipClean, 0.5, "6T HIP+CHEST hipBone must stay clean")
					}
				}
				assertTrue(seen, "Expected CHEST poke damping in 6T HIP+CHEST")
			} finally {
				skelCh.ikHeadingManager.shutdown()
			}

			// 1b. HIP poke must NOT clobber waistBone (remains clean CHEST)
			val (_, skelHp, mapHp) = makeRig(POS_6T_HIP_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				skelHp.ikHeadingManager.applyConfigToModules(dfCfg)
				var nowNs = warmupDisturbanceFilter(skelHp, mapHp, cleanPose, 12_000_000_000L, dtNs)
				var seen = false
				for (i in 0 until 20) {
					val poke = 55.0 * ((i + 1) / 4.0).coerceAtMost(1.0)
					mapHp[TrackerPosition.HIP]!!.setRotation((eulerDeg(poke * 0.4, poke, poke * 0.3) * qHipClean).unit())
					mapHp[TrackerPosition.HIP]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
					skelHp.updatePose(nowNs)
					nowNs += dtNs
					val df = skelHp.ikHeadingManager.highDisturbanceFilter
					if (df.isSlotDamped(0)) {
						seen = true
						assertQuatNear(boneWorldRot(skelHp.hipBone), df.getEffectiveSlotQuat(0), 0.05, "6T HIP+CHEST hipBone must track damped slot 0")
						assertQuatNear(boneWorldRot(skelHp.waistBone), qChestClean, 0.05, "6T HIP+CHEST HIP poke must not clobber waistBone")
					}
				}
				assertTrue(seen, "Expected HIP poke damping in 6T HIP+CHEST")
			} finally {
				skelHp.ikHeadingManager.shutdown()
			}
		}

		// 2. 6T HIP+UPPER_CHEST (extSpine=false): HIP drives waistBone (slot 0), UPPER_CHEST poke does not clobber waistBone
		run {
			val cleanPose = mapOf(
				TrackerPosition.HEAD to Quaternion.IDENTITY,
				TrackerPosition.HIP to qHipClean,
				TrackerPosition.UPPER_CHEST to qChestClean,
			)
			// 2a. HIP poke damps waistBone from slot 0
			val (_, skelHp, mapHp) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				skelHp.ikHeadingManager.applyConfigToModules(dfCfg)
				var nowNs = warmupDisturbanceFilter(skelHp, mapHp, cleanPose, 13_000_000_000L, dtNs)
				var seen = false
				for (i in 0 until 20) {
					val poke = 55.0 * ((i + 1) / 4.0).coerceAtMost(1.0)
					mapHp[TrackerPosition.HIP]!!.setRotation((eulerDeg(poke * 0.4, poke, poke * 0.3) * qHipClean).unit())
					mapHp[TrackerPosition.HIP]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
					skelHp.updatePose(nowNs)
					nowNs += dtNs
					val df = skelHp.ikHeadingManager.highDisturbanceFilter
					if (df.isSlotDamped(0)) {
						seen = true
						assertQuatNear(boneWorldRot(skelHp.waistBone), df.getEffectiveSlotQuat(0), 0.05, "6T HIP+UPPER_CHEST waistBone must track damped slot 0")
						assertQuatNear(boneWorldRot(skelHp.chestBone), qChestClean, 0.5, "6T HIP+UPPER_CHEST chestBone must stay clean")
					}
				}
				assertTrue(seen, "Expected HIP poke damping in 6T HIP+UPPER_CHEST")
			} finally {
				skelHp.ikHeadingManager.shutdown()
			}

			// 2b. UPPER_CHEST poke must NOT clobber waistBone (remains clean HIP)
			val (_, skelUc, mapUc) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				skelUc.ikHeadingManager.applyConfigToModules(dfCfg)
				var nowNs = warmupDisturbanceFilter(skelUc, mapUc, cleanPose, 14_000_000_000L, dtNs)
				var seen = false
				for (i in 0 until 20) {
					val poke = 55.0 * ((i + 1) / 4.0).coerceAtMost(1.0)
					mapUc[TrackerPosition.UPPER_CHEST]!!.setRotation((eulerDeg(poke * 0.4, poke, poke * 0.3) * qChestClean).unit())
					mapUc[TrackerPosition.UPPER_CHEST]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
					skelUc.updatePose(nowNs)
					nowNs += dtNs
					val df = skelUc.ikHeadingManager.highDisturbanceFilter
					if (df.isSlotDamped(2)) {
						seen = true
						assertQuatNear(boneWorldRot(skelUc.chestBone), df.getEffectiveSlotQuat(2), 0.05, "6T HIP+UPPER_CHEST chestBone must track damped slot 2")
						assertQuatNear(boneWorldRot(skelUc.waistBone), qHipClean, 0.05, "6T HIP+UPPER_CHEST UPPER_CHEST poke must not clobber waistBone")
					}
				}
				assertTrue(seen, "Expected UPPER_CHEST poke damping in 6T HIP+UPPER_CHEST")
			} finally {
				skelUc.ikHeadingManager.shutdown()
			}
		}

		// 3. 7T invariance (extSpine=true and false): HIP -> slot 0, WAIST -> slot 1, CHEST -> slot 2 independently
		val clean7T = mapOf(
			TrackerPosition.HEAD to Quaternion.IDENTITY,
			TrackerPosition.HIP to qHipClean,
			TrackerPosition.WAIST to qWaistClean,
			TrackerPosition.CHEST to qChestClean,
		)
		for (extSpine in listOf(true, false)) {
			for (pokedPos in listOf(TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST)) {
				val (_, skel7, map7) = makeRig(POS_7T, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
				try {
					skel7.ikHeadingManager.applyConfigToModules(dfCfg)
					var nowNs = warmupDisturbanceFilter(skel7, map7, clean7T, 15_000_000_000L, dtNs)
					val expectedSlot = when (pokedPos) {
						TrackerPosition.HIP -> 0
						TrackerPosition.WAIST -> 1
						else -> 2
					}
					val baseQ = clean7T[pokedPos]!!
					var seen = false
					for (i in 0 until 20) {
						val poke = 55.0 * ((i + 1) / 4.0).coerceAtMost(1.0)
						map7[pokedPos]!!.setRotation((eulerDeg(poke * 0.4, poke, poke * 0.3) * baseQ).unit())
						map7[pokedPos]!!.setAcceleration(Vector3(12f * sin(i * 0.6).toFloat(), 0f, 10f * cos(i * 0.6).toFloat()))
						skel7.updatePose(nowNs)
						nowNs += dtNs
						val df = skel7.ikHeadingManager.highDisturbanceFilter
						if (df.isSlotDamped(expectedSlot)) {
							seen = true
							when (pokedPos) {
								TrackerPosition.HIP -> {
									assertQuatNear(boneWorldRot(skel7.hipBone), df.getEffectiveSlotQuat(0), 0.05, "7T HIP poke hipBone")
									assertQuatNear(boneWorldRot(skel7.waistBone), qWaistClean, 0.5, "7T HIP poke waistBone clean")
									assertQuatNear(boneWorldRot(skel7.chestBone), qChestClean, 0.5, "7T HIP poke chestBone clean")
								}

								TrackerPosition.WAIST -> {
									assertQuatNear(boneWorldRot(skel7.waistBone), df.getEffectiveSlotQuat(1), 0.05, "7T WAIST poke waistBone")
									assertQuatNear(boneWorldRot(skel7.hipBone), qHipClean, 0.5, "7T WAIST poke hipBone clean")
									assertQuatNear(boneWorldRot(skel7.chestBone), qChestClean, 0.5, "7T WAIST poke chestBone clean")
								}

								else -> {
									assertQuatNear(boneWorldRot(skel7.chestBone), df.getEffectiveSlotQuat(2), 0.05, "7T CHEST poke chestBone")
									assertQuatNear(boneWorldRot(skel7.upperChestBone), df.getEffectiveSlotQuat(2), 0.05, "7T CHEST poke upperChestBone")
									assertQuatNear(boneWorldRot(skel7.waistBone), qWaistClean, 0.5, "7T CHEST poke waistBone clean")
									assertQuatNear(boneWorldRot(skel7.hipBone), qHipClean, 0.5, "7T CHEST poke hipBone clean")
								}
							}
						}
					}
					assertTrue(seen, "7T extSpine=$extSpine expected damping on $pokedPos")
				} finally {
					skel7.ikHeadingManager.shutdown()
				}
			}
		}
	}

	@Test
	fun test6THipChestAutoHeadingWaistBoneMatchesStockFkWithExtSpineOffAndOn() {
		val baseRots = mapOf(
			TrackerPosition.HEAD to eulerDeg(-4.0, 5.0, 1.0),
			TrackerPosition.HIP to eulerDeg(-8.0, 18.0, 3.0),
			TrackerPosition.CHEST to eulerDeg(-14.0, -12.0, -4.0),
			TrackerPosition.LEFT_UPPER_LEG to eulerDeg(-12.0, 8.0, 2.0),
			TrackerPosition.RIGHT_UPPER_LEG to eulerDeg(-10.0, 12.0, -2.0),
			TrackerPosition.LEFT_LOWER_LEG to eulerDeg(10.0, 6.0, 1.0),
			TrackerPosition.RIGHT_LOWER_LEG to eulerDeg(8.0, 14.0, -1.0),
		)
		val yawDeg = doubleArrayOf(-22.0, 9.0, 18.0, -7.0, 11.0, -5.0, 8.0, 0.0, 0.0)
		val yawByPos = mapOf(
			TrackerPosition.HIP to -22.0,
			TrackerPosition.CHEST to 18.0,
			TrackerPosition.LEFT_UPPER_LEG to -7.0,
			TrackerPosition.RIGHT_UPPER_LEG to 11.0,
			TrackerPosition.LEFT_LOWER_LEG to -5.0,
			TrackerPosition.RIGHT_LOWER_LEG to 8.0,
		)

		for (extSpine in listOf(false, true)) {
			val (_, skelAh, mapAh) = makeRig(POS_6T_HIP_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = true)
			val (_, skelRef, mapRef) = makeRig(POS_6T_HIP_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = true)
			try {
				for ((pos, q) in baseRots) {
					mapAh[pos]!!.setRotation(q)
					val dy = yawByPos[pos] ?: 0.0
					mapRef[pos]!!.setRotation(if (dy == 0.0) q else (yawQ(dy) * q).unit())
				}
				skelAh.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
				skelAh.updatePose()

				skelRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelRef.updatePose()

				assertQuatNear(boneWorldRot(skelAh.waistBone), boneWorldRot(skelRef.waistBone), 0.05, "extSpine=$extSpine waistBone")
				assertQuatNear(boneWorldRot(skelAh.hipBone), boneWorldRot(skelRef.hipBone), 0.05, "extSpine=$extSpine hipBone")
				assertQuatNear(boneWorldRot(skelAh.chestBone), boneWorldRot(skelRef.chestBone), 0.05, "extSpine=$extSpine chestBone")
				assertQuatNear(boneWorldRot(skelAh.upperChestBone), boneWorldRot(skelRef.upperChestBone), 0.05, "extSpine=$extSpine upperChestBone")
				assertQuatNear(boneWorldRot(skelAh.leftUpperShoulderBone), boneWorldRot(skelRef.leftUpperShoulderBone), 0.05, "extSpine=$extSpine L_UPPER_SHOULDER")
				assertQuatNear(boneWorldRot(skelAh.rightUpperShoulderBone), boneWorldRot(skelRef.rightUpperShoulderBone), 0.05, "extSpine=$extSpine R_UPPER_SHOULDER")
				assertTrue(maxBoneStretchMm(skelAh) < 1e-4, "extSpine=$extSpine bone stretch exceeded 1e-4 mm")
			} finally {
				skelAh.ikHeadingManager.shutdown()
				skelRef.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun test6TWaistChestAutoHeadingUsesSlot0ForWaistBoneExtendedRecomputeAndSmoothSpine() {
		val baseRots = mapOf(
			TrackerPosition.HEAD to eulerDeg(-5.0, 4.0, 1.0),
			TrackerPosition.WAIST to eulerDeg(-9.0, 14.0, 3.0),
			TrackerPosition.CHEST to eulerDeg(-16.0, -10.0, -3.0),
			TrackerPosition.LEFT_UPPER_LEG to eulerDeg(-12.0, 6.0, 2.0),
			TrackerPosition.RIGHT_UPPER_LEG to eulerDeg(-10.0, 12.0, -2.0),
			TrackerPosition.LEFT_LOWER_LEG to eulerDeg(10.0, 5.0, 1.0),
			TrackerPosition.RIGHT_LOWER_LEG to eulerDeg(8.0, 11.0, -1.0),
		)
		// Stale/opposing slot 1 (-17 deg) vs active slot 0 (+22 deg) must NEVER leak into WAIST/HIP!
		val yawDeg = doubleArrayOf(22.0, -17.0, -14.0, -8.0, 11.0, -6.0, 9.0, 0.0, 0.0)
		val yawByPos = mapOf(
			TrackerPosition.WAIST to 22.0,
			TrackerPosition.CHEST to -14.0,
			TrackerPosition.LEFT_UPPER_LEG to -8.0,
			TrackerPosition.RIGHT_UPPER_LEG to 11.0,
			TrackerPosition.LEFT_LOWER_LEG to -6.0,
			TrackerPosition.RIGHT_LOWER_LEG to 9.0,
		)

		// 1. All 4 combinations of (EXTENDED_SPINE_MODEL, EXTENDED_PELVIS_MODEL) via BOTH updatePose() AND direct applyDownstreamToSkeleton()
		for (extSpine in listOf(false, true)) {
			for (extPelvis in listOf(false, true)) {
				val (_, skelAh, mapAh) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = extPelvis)
				val (_, skelDirect, mapDirect) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = extPelvis)
				val (_, skelRef, mapRef) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = extPelvis)
				try {
					for ((pos, q) in baseRots) {
						mapAh[pos]!!.setRotation(q)
						mapDirect[pos]!!.setRotation(q)
						val dy = yawByPos[pos] ?: 0.0
						mapRef[pos]!!.setRotation(if (dy == 0.0) q else (yawQ(dy) * q).unit())
					}
					val ahCfg = IkHeadingConfig(
						autoHeadingEnabled = true,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					)
					val refCfg = IkHeadingConfig(
						autoHeadingEnabled = false,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					)

					// Path A: production updatePose() -> applyDownstreamWithDisturbanceFilter (L4977)
					skelAh.ikHeadingManager.applyConfigToModules(ahCfg)
					skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
					skelAh.updatePose()

					// Path B: direct applyDownstreamToSkeleton (L4944) after baseline updatePose()
					skelDirect.ikHeadingManager.applyConfigToModules(refCfg)
					skelDirect.updatePose()
					skelDirect.ikHeadingManager.applyConfigToModules(ahCfg)
					skelDirect.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
					skelDirect.ikHeadingManager.autoHeading.applyDownstreamToSkeleton(skelDirect)
					skelDirect.updateBones()

					// Ground-truth pre-rotated stock FK reference
					skelRef.ikHeadingManager.applyConfigToModules(refCfg)
					skelRef.updatePose()

					val tag = "extSpine=$extSpine extPelvis=$extPelvis"
					for ((name, skelTest) in listOf("updatePose" to skelAh, "direct" to skelDirect)) {
						assertQuatNear(boneWorldRot(skelTest.waistBone), boneWorldRot(skelRef.waistBone), 0.05, "$tag [$name] waistBone")
						assertQuatNear(boneWorldRot(skelTest.hipBone), boneWorldRot(skelRef.hipBone), 0.05, "$tag [$name] hipBone")
						assertQuatNear(boneWorldRot(skelTest.hipTrackerBone), boneWorldRot(skelRef.hipTrackerBone), 0.05, "$tag [$name] hipTrackerBone")
						assertQuatNear(boneWorldRot(skelTest.leftHipBone), boneWorldRot(skelRef.leftHipBone), 0.05, "$tag [$name] leftHipBone")
						assertQuatNear(boneWorldRot(skelTest.rightHipBone), boneWorldRot(skelRef.rightHipBone), 0.05, "$tag [$name] rightHipBone")
						assertQuatNear(boneWorldRot(skelTest.chestBone), boneWorldRot(skelRef.chestBone), 0.05, "$tag [$name] chestBone")
						assertQuatNear(boneWorldRot(skelTest.upperChestBone), boneWorldRot(skelRef.upperChestBone), 0.05, "$tag [$name] upperChestBone")
						assertTrue(maxBoneStretchMm(skelTest) < 1e-4, "$tag [$name] bone stretch exceeded 1e-4 mm")
					}
				} finally {
					skelAh.ikHeadingManager.shutdown()
					skelDirect.ikHeadingManager.shutdown()
					skelRef.ikHeadingManager.shutdown()
				}
			}
		}

		// 2. AnalyticalSmoothSpine.kt:511 sibling fix: in 6T WAIST+CHEST with rigidSpineIkEnabled=true
		//    and stale/NaN slot-1 AH yaw, packImu7Rot(1, waist, ...) must use slot 0 (not slot 1).
		run {
			val (_, skelSp, mapSp) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = true, extPelvis = true)
			val (_, skelSpRef, mapSpRef) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = true, extPelvis = true)
			try {
				skelSp.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, onlineMountingEnabled = false, rigidSpineIkEnabled = true, poseDisagreementGuardEnabled = false),
				)
				skelSp.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
					doubleArrayOf(22.0, Double.NaN, -14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				)
				skelSpRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = true, poseDisagreementGuardEnabled = false),
				)

				val dtNs = 20_000_000L
				var nowNs = 40_000_000_000L
				// Warmup upright
				for (i in 0 until 25) {
					mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					mapSpRef[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in POS_6T_WAIST_CHEST) {
						mapSp[p]!!.setRotation(Quaternion.IDENTITY)
						val dy = when (p) {
							TrackerPosition.WAIST -> 22.0
							TrackerPosition.CHEST -> -14.0
							else -> 0.0
						}
						mapSpRef[p]!!.setRotation(if (dy == 0.0) Quaternion.IDENTITY else yawQ(dy))
					}
					skelSp.updatePose(nowNs)
					skelSpRef.updatePose(nowNs)
					nowNs += dtNs
				}

				// Deep forward bow
				val qHeadBow = eulerDeg(-15.0, 0.0, 0.0)
				val qChestBow = eulerDeg(-62.0, 0.0, 0.0)
				val qWaistBow = eulerDeg(-34.0, 0.0, 0.0)
				val pHeadBow = Vector3(0f, 1.32f, -0.34f)
				for (i in 0 until 35) {
					mapSp[TrackerPosition.HEAD]!!.position = pHeadBow
					mapSpRef[TrackerPosition.HEAD]!!.position = pHeadBow
					mapSp[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					mapSpRef[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					mapSp[TrackerPosition.CHEST]!!.setRotation(qChestBow)
					mapSpRef[TrackerPosition.CHEST]!!.setRotation((yawQ(-14.0) * qChestBow).unit())
					mapSp[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
					mapSpRef[TrackerPosition.WAIST]!!.setRotation((yawQ(22.0) * qWaistBow).unit())
					skelSp.updatePose(nowNs)
					skelSpRef.updatePose(nowNs)
					nowNs += dtNs
				}

				assertTrue(
					skelSp.ikHeadingManager.didSpineIkModifyBones(),
					"6T WAIST+CHEST AnalyticalSmoothSpine must stay active despite NaN slot-1 yaw",
				)
				assertQuatNear(boneWorldRot(skelSp.upperChestBone), boneWorldRot(skelSpRef.upperChestBone), 0.05, "6T WAIST+CHEST SmoothSpine upperChest")
				assertQuatNear(boneWorldRot(skelSp.chestBone), boneWorldRot(skelSpRef.chestBone), 0.05, "6T WAIST+CHEST SmoothSpine chest")
				assertQuatNear(boneWorldRot(skelSp.waistBone), boneWorldRot(skelSpRef.waistBone), 0.05, "6T WAIST+CHEST SmoothSpine waist")
				assertTrue(maxBoneStretchMm(skelSp) < 1e-4, "6T WAIST+CHEST SmoothSpine bone stretch exceeded 1e-4 mm")
			} finally {
				skelSp.ikHeadingManager.shutdown()
				skelSpRef.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun test6THipUpperChestExtSpineFalseAutoHeadingAndOnlineMountingPlus9TInvariance() {
		// 1. 6T HIP+UPPER_CHEST (extSpine=false): AutoHeading + OnlineMounting both drive waistBone from slot 0 (HIP)
		run {
			val qHip = eulerDeg(-8.0, 14.0, 2.0)
			val qUch = eulerDeg(-16.0, -10.0, -3.0)

			// 1a. AutoHeadingRecovery
			val (_, skelAh, mapAh) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			val (_, skelRef, mapRef) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				mapAh[TrackerPosition.HIP]!!.setRotation(qHip)
				mapAh[TrackerPosition.UPPER_CHEST]!!.setRotation(qUch)
				mapRef[TrackerPosition.HIP]!!.setRotation((yawQ(-20.0) * qHip).unit())
				mapRef[TrackerPosition.UPPER_CHEST]!!.setRotation((yawQ(16.0) * qUch).unit())

				skelAh.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
					doubleArrayOf(-20.0, 9.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				)
				skelAh.updatePose()

				skelRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelRef.updatePose()

				assertQuatNear(boneWorldRot(skelAh.waistBone), boneWorldRot(skelRef.waistBone), 0.05, "6T HIP+UPPER_CHEST AH waistBone must match slot 0")
				assertQuatNear(boneWorldRot(skelAh.chestBone), boneWorldRot(skelRef.chestBone), 0.05, "6T HIP+UPPER_CHEST AH chestBone must match slot 2")
				assertTrue(maxBoneStretchMm(skelAh) < 1e-4, "6T HIP+UPPER_CHEST AH stretch exceeded 1e-4 mm")
			} finally {
				skelAh.ikHeadingManager.shutdown()
				skelRef.ikHeadingManager.shutdown()
			}

			// 1b. OnlineMountingEstimator
			val (_, skelOm, mapOm) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			val (_, skelOmRef, mapOmRef) = makeRig(POS_6T_HIP_UPPER_CHEST, enforceConstraints = false, extSpine = false, extPelvis = false)
			try {
				mapOm[TrackerPosition.HIP]!!.setRotation(qHip)
				mapOm[TrackerPosition.UPPER_CHEST]!!.setRotation(qUch)
				// OnlineMountingEstimator applies local-Y right-multiply by yawQ(-offsetDeg)
				mapOmRef[TrackerPosition.HIP]!!.setRotation((qHip * yawQ(12.0)).unit())
				mapOmRef[TrackerPosition.UPPER_CHEST]!!.setRotation((qUch * yawQ(-14.0)).unit())

				skelOm.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelOm.ikHeadingManager.onlineMounting.setOffsetsDegForTest(floatArrayOf(-12f, 5f, 14f, 0f, 0f, 0f, 0f))
				skelOm.updatePose()

				skelOmRef.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skelOmRef.updatePose()

				assertQuatNear(boneWorldRot(skelOm.waistBone), boneWorldRot(skelOmRef.waistBone), 0.05, "6T HIP+UPPER_CHEST OM waistBone must match SLOT_HIP (0)")
				assertQuatNear(boneWorldRot(skelOm.chestBone), boneWorldRot(skelOmRef.chestBone), 0.05, "6T HIP+UPPER_CHEST OM chestBone must match SLOT_CHEST (2)")
				assertTrue(maxBoneStretchMm(skelOm) < 1e-4, "6T HIP+UPPER_CHEST OM stretch exceeded 1e-4 mm")
			} finally {
				skelOm.ikHeadingManager.shutdown()
				skelOmRef.ikHeadingManager.shutdown()
			}
		}

		// 2. 9T invariance (extSpine=true and false): AH + OM slot 0 -> hip, slot 1 -> waist, slot 2 -> chest/upperChest
		for (extSpine in listOf(true, false)) {
			val (_, skel9, map9) = makeRig(POS_9T, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
			val (_, skel9Ref, map9Ref) = makeRig(POS_9T, enforceConstraints = false, extSpine = extSpine, extPelvis = false)
			try {
				val qHip = eulerDeg(-8.0, 12.0, 2.0)
				val qWaist = eulerDeg(-11.0, 5.0, 1.0)
				val qChest = eulerDeg(-15.0, -9.0, -3.0)
				map9[TrackerPosition.HIP]!!.setRotation(qHip)
				map9[TrackerPosition.WAIST]!!.setRotation(qWaist)
				map9[TrackerPosition.CHEST]!!.setRotation(qChest)

				// Pre-apply both AH world-Y (left-mul) and OM local-Y (right-mul) on reference rig
				map9Ref[TrackerPosition.HIP]!!.setRotation((yawQ(-18.0) * qHip * yawQ(9.0)).unit())
				map9Ref[TrackerPosition.WAIST]!!.setRotation((yawQ(14.0) * qWaist * yawQ(-11.0)).unit())
				map9Ref[TrackerPosition.CHEST]!!.setRotation((yawQ(-12.0) * qChest * yawQ(15.0)).unit())

				skel9.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, onlineMountingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skel9.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
					doubleArrayOf(-18.0, 14.0, -12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				)
				skel9.ikHeadingManager.onlineMounting.setOffsetsDegForTest(floatArrayOf(-9f, 11f, -15f, 0f, 0f, 0f, 0f))
				skel9.updatePose()

				skel9Ref.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)
				skel9Ref.updatePose()

				assertQuatNear(boneWorldRot(skel9.hipBone), boneWorldRot(skel9Ref.hipBone), 0.05, "9T extSpine=$extSpine hipBone")
				assertQuatNear(boneWorldRot(skel9.waistBone), boneWorldRot(skel9Ref.waistBone), 0.05, "9T extSpine=$extSpine waistBone")
				assertQuatNear(boneWorldRot(skel9.chestBone), boneWorldRot(skel9Ref.chestBone), 0.05, "9T extSpine=$extSpine chestBone")
				assertQuatNear(boneWorldRot(skel9.upperChestBone), boneWorldRot(skel9Ref.upperChestBone), 0.05, "9T extSpine=$extSpine upperChestBone")
				assertTrue(maxBoneStretchMm(skel9) < 1e-4, "9T extSpine=$extSpine bone stretch exceeded 1e-4 mm")
			} finally {
				skel9.ikHeadingManager.shutdown()
				skel9Ref.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testSmoothSpineChestTrackerBonePreservesNonZeroSkeletonOffsetChestOffsetAndDualChest() {
		val spineCfg = IkHeadingConfig(
			autoHeadingEnabled = false,
			onlineMountingEnabled = false,
			rigidSpineIkEnabled = true,
			poseDisagreementGuardEnabled = false,
		)
		val dtNs = 20_000_000L

		// 1. Non-dual-chest (9T and 6T HIP+CHEST): test SKELETON_OFFSET in {-0.05, 0.0, +0.05, +0.10}
		//    and CHEST_OFFSET = -0.20 (with CHEST = 0.16 so chestTrackerBone.rotationOffset == I, 180 deg)
		data class OffsetCase(val label: String, val skelOff: Float, val chestOff: Float, val expectRotOffDegMin: Double)
		val cases = listOf(
			OffsetCase("zero", 0.0f, 0.0f, 0.0),
			OffsetCase("neg_skel_off", -0.05f, 0.0f, 15.0),
			OffsetCase("pos_skel_off", 0.05f, 0.0f, 15.0),
			OffsetCase("large_skel_off", 0.10f, 0.0f, 30.0),
			OffsetCase("inverted_chest_off", 0.0f, -0.20f, 175.0),
		)

		for (positions in listOf(POS_9T, POS_6T_HIP_CHEST)) {
			for (c in cases) {
				val (hpm, skel, map) = makeRig(positions, enforceConstraints = true, extSpine = true, extPelvis = true)
				try {
					hpm.setOffset(SkeletonConfigOffsets.CHEST, 0.16f)
					hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, c.skelOff)
					hpm.setOffset(SkeletonConfigOffsets.CHEST_OFFSET, c.chestOff)

					val rotOffDeg = IkMath.quatAngleDeg(skel.chestTrackerBone.rotationOffset, Quaternion.IDENTITY)
					assertTrue(
						rotOffDeg >= c.expectRotOffDegMin,
						"${c.label}: expected chestTrackerBone.rotationOffset >= ${c.expectRotOffDegMin} deg, got $rotOffDeg deg",
					)

					skel.ikHeadingManager.applyConfigToModules(spineCfg)
					var nowNs = 50_000_000_000L
					for (i in 0 until 25) {
						map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
						for (p in positions) map[p]!!.setRotation(Quaternion.IDENTITY)
						skel.updatePose(nowNs)
						nowNs += dtNs
					}

					val qHeadBow = eulerDeg(-10.0, 8.0, 0.0)
					val qChestBow = eulerDeg(-68.0, 15.0, 4.0)
					val qWaistBow = eulerDeg(-42.0, 12.0, 2.0)
					val qHipBow = eulerDeg(-20.0, 10.0, 0.0)
					val pHeadBow = Vector3(0f, 1.30f, -0.36f)
					for (i in 0 until 35) {
						map[TrackerPosition.HEAD]!!.position = pHeadBow
						map[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
						map[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						map[TrackerPosition.WAIST]?.setRotation(qWaistBow)
						map[TrackerPosition.HIP]!!.setRotation(qHipBow)
						skel.updatePose(nowNs)
						nowNs += dtNs
					}

					assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "${c.label}: expected SmoothSpine active")
					val qChestWorld = boneWorldRot(skel.chestBone)
					val upperChestTiltDeg = IkMath.quatAngleDeg(boneWorldRot(skel.upperChestBone), qChestBow)
					assertTrue(upperChestTiltDeg > 5.0, "${c.label}: expected strong SmoothSpine activity (>5 deg upperChest tilt), got $upperChestTiltDeg deg")
					val chestTiltDeg = IkMath.quatAngleDeg(qChestWorld, qChestBow)
					assertTrue(chestTiltDeg > 0.2, "${c.label}: expected non-trivial chest smoothing (>0.2 deg), got $chestTiltDeg deg")

					val compChest = skel.computedChestTracker!!
					assertQuatNear(
						compChest.getRotation(),
						qChestWorld,
						0.01,
						"${c.label}: computedChestTracker rot must match solved chestBone world rot",
					)
					val expectedOffsetLocal = Vector3(0f, -c.chestOff - 0.16f, -c.skelOff)
					val expectedTail = skel.upperChestBone.getTailPosition() + qChestWorld.sandwich(expectedOffsetLocal)
					assertPosNearMm(
						skel.chestTrackerBone.getTailPosition(),
						expectedTail,
						0.01,
						"${c.label}: chestTrackerBone tail must preserve SKELETON_OFFSET/CHEST_OFFSET",
					)
					assertPosNearMm(compChest.position, expectedTail, 0.01, "${c.label}: computedChestTracker position")
					assertTrue(maxBoneStretchMm(skel) < 1e-4, "${c.label}: bone stretch exceeded 1e-4 mm")
				} finally {
					skel.ikHeadingManager.shutdown()
				}
			}
		}

		// 2. Dual-chest guard (8T+: CHEST + dedicated UPPER_CHEST with SKELETON_OFFSET = +0.05)
		run {
			val (hpm, skel, map) = makeRig(POS_DUAL_CHEST, enforceConstraints = true, extSpine = true, extPelvis = true)
			try {
				hpm.setOffset(SkeletonConfigOffsets.CHEST, 0.16f)
				hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, 0.05f)
				hpm.setOffset(SkeletonConfigOffsets.CHEST_OFFSET, 0.0f)

				skel.ikHeadingManager.applyConfigToModules(spineCfg)
				var nowNs = 60_000_000_000L
				for (i in 0 until 25) {
					map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in POS_DUAL_CHEST) map[p]!!.setRotation(Quaternion.IDENTITY)
					skel.updatePose(nowNs)
					nowNs += dtNs
				}

				val qHeadBow = eulerDeg(-12.0, 0.0, 0.0)
				val qUpperChestBow = eulerDeg(-50.0, 8.0, 3.0)
				val qChestBow = eulerDeg(-72.0, -5.0, -2.0)
				val qWaistBow = eulerDeg(-40.0, 0.0, 0.0)
				val qHipBow = eulerDeg(-18.0, 0.0, 0.0)
				val pHeadBow = Vector3(0f, 1.30f, -0.36f)
				for (i in 0 until 35) {
					map[TrackerPosition.HEAD]!!.position = pHeadBow
					map[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					map[TrackerPosition.UPPER_CHEST]!!.setRotation(qUpperChestBow)
					map[TrackerPosition.CHEST]!!.setRotation(qChestBow)
					map[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
					map[TrackerPosition.HIP]!!.setRotation(qHipBow)
					skel.updatePose(nowNs)
					nowNs += dtNs
				}

				assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "Dual-chest: expected SmoothSpine active")
				val compChest = skel.computedChestTracker!!
				assertQuatNear(
					compChest.getRotation(),
					qUpperChestBow,
					0.01,
					"Dual-chest: computedChestTracker must stay pinned to dedicated UPPER_CHEST tracker",
				)
				val expectedTail = skel.upperChestBone.getTailPosition() + qUpperChestBow.sandwich(Vector3(0f, -0.16f, -0.05f))
				assertPosNearMm(skel.chestTrackerBone.getTailPosition(), expectedTail, 0.01, "Dual-chest: chestTrackerBone tail offset")
				assertTrue(maxBoneStretchMm(skel) < 1e-4, "Dual-chest: bone stretch exceeded 1e-4 mm")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testSmoothSpineDoesNotDoubleClampHipAndLowerBodyDuringDeepBentTwist() {
		val (_, skel, map) = makeRig(POS_9T, enforceConstraints = true, extSpine = true, extPelvis = false)
		val (_, skelSinglePass, mapSp) = makeRig(POS_9T, enforceConstraints = false, extSpine = true, extPelvis = false)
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
			var nowNs = 70_000_000_000L
			for (i in 0 until 25) {
				map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
				mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
				for (p in POS_9T) {
					map[p]!!.setRotation(Quaternion.IDENTITY)
					mapSp[p]!!.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose(nowNs)
				skelSinglePass.updatePose(nowNs)
				nowNs += dtNs
			}

			// Deep 3D bent torso so AnalyticalSmoothSpine strongly tilts waistBone in 3D
			val qHeadBow = eulerDeg(-8.0, 0.0, 0.0)
			val qChestBow = eulerDeg(-75.0, 0.0, -20.0)
			val qWaistBow = eulerDeg(-60.0, 0.0, -20.0)
			val pHeadBow = Vector3(0f, 1.30f, -0.36f)
			for (i in 0 until 35) {
				for (m in listOf(map, mapSp)) {
					m[TrackerPosition.HEAD]!!.position = pHeadBow
					m[TrackerPosition.HEAD]!!.setRotation(qHeadBow)
					m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
					m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
					m[TrackerPosition.HIP]!!.setRotation(eulerDeg(-30.0, 0.0, 0.0))
				}
				skel.updatePose(nowNs)
				skelSinglePass.updatePose(nowNs)
				nowNs += dtNs
			}
			assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "Expected SmoothSpine active on deep 3D bow")
			val waistTiltDeg = IkMath.quatAngleDeg(boneWorldRot(skel.waistBone), qWaistBow)
			assertTrue(waistTiltDeg > 5.0, "Expected >5 deg waistBone spine tilt, got $waistTiltDeg deg")

			// Sweep HIP yaw across BOTH moderate >60 deg twist (65..120 deg) AND +/-180 deg branch cut (160..200 deg)
			val yawAngles = ArrayList<Double>()
			for (deg in 65..120 step 5) yawAngles.add(deg.toDouble())
			for (deg in 160..200 step 2) yawAngles.add(deg.toDouble())

			var maxParityErrDeg = 0.0
			var observedActiveHipClamp = false
			for (hipYaw in yawAngles) {
				val qHip = eulerDeg(-30.0, hipYaw, 0.0)
				val qLth = eulerDeg(-20.0, hipYaw * 0.4, 5.0)
				val qRth = eulerDeg(-22.0, hipYaw * 0.4, -5.0)
				for (m in listOf(map, mapSp)) {
					m[TrackerPosition.HIP]!!.setRotation(qHip)
					m[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(qLth)
					m[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(qRth)
				}

				skel.updatePose(nowNs)
				skelSinglePass.updatePose(nowNs)
				skelSinglePass.headBone.updateWithConstraints(false)

				if (IkMath.quatAngleDeg(boneWorldRot(skel.hipBone), qHip) > 10.0) {
					observedActiveHipClamp = true
				}

				val actualLower = arrayOf(
					skel.hipBone,
					skel.hipTrackerBone,
					skel.leftHipBone,
					skel.rightHipBone,
					skel.leftUpperLegBone,
					skel.rightUpperLegBone,
					skel.leftLowerLegBone,
					skel.rightLowerLegBone,
					skel.leftFootBone,
					skel.rightFootBone,
				)
				val refLower = arrayOf(
					skelSinglePass.hipBone,
					skelSinglePass.hipTrackerBone,
					skelSinglePass.leftHipBone,
					skelSinglePass.rightHipBone,
					skelSinglePass.leftUpperLegBone,
					skelSinglePass.rightUpperLegBone,
					skelSinglePass.leftLowerLegBone,
					skelSinglePass.rightLowerLegBone,
					skelSinglePass.leftFootBone,
					skelSinglePass.rightFootBone,
				)
				for (k in actualLower.indices) {
					val err = IkMath.quatAngleDeg(actualLower[k].getLocalRotation(), refLower[k].getLocalRotation())
					maxParityErrDeg = max(maxParityErrDeg, err)
					assertTrue(
						err < 0.05,
						"hipYaw=$hipYaw bone=${actualLower[k].boneType} diverged from single-pass reference by $err deg",
					)
				}
				assertQuatNear(
					skel.computedHipTracker!!.getRotation(),
					boneWorldRot(skelSinglePass.hipTrackerBone),
					0.05,
					"hipYaw=$hipYaw computedHipTracker",
				)
				assertTrue(maxBoneStretchMm(skel) < 1e-4, "hipYaw=$hipYaw bone stretch exceeded 1e-4 mm")
				nowNs += dtNs
			}

			assertTrue(observedActiveHipClamp, "Test geometry must exercise active TWIST_SWING(60, 120) clamping on hipBone")
			assertTrue(maxParityErrDeg < 0.05, "Max lower-body single-pass parity error was $maxParityErrDeg deg")
		} finally {
			skel.ikHeadingManager.shutdown()
			skelSinglePass.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSmoothSpineDoesNotDoubleClampSpineBonesOnHeadLookBackChestWaistTwistAndDualChest() {
		val cfg = IkHeadingConfig(
			autoHeadingEnabled = false,
			onlineMountingEnabled = false,
			rigidSpineIkEnabled = true,
			poseDisagreementGuardEnabled = false,
		)
		val dtNs = 20_000_000L

		fun assertWholeSkeletonSinglePassParity(
			skel: HumanSkeleton,
			skelRef: HumanSkeleton,
			tag: String,
		) {
			val bonesA = arrayOf(
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.chestTrackerBone,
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
			)
			val bonesR = arrayOf(
				skelRef.neckBone,
				skelRef.upperChestBone,
				skelRef.chestBone,
				skelRef.chestTrackerBone,
				skelRef.waistBone,
				skelRef.hipBone,
				skelRef.leftHipBone,
				skelRef.rightHipBone,
				skelRef.leftUpperLegBone,
				skelRef.rightUpperLegBone,
				skelRef.leftLowerLegBone,
				skelRef.rightLowerLegBone,
				skelRef.leftFootBone,
				skelRef.rightFootBone,
				skelRef.leftUpperShoulderBone,
				skelRef.rightUpperShoulderBone,
				skelRef.leftShoulderBone,
				skelRef.rightShoulderBone,
				skelRef.leftUpperArmBone,
				skelRef.rightUpperArmBone,
				skelRef.leftLowerArmBone,
				skelRef.rightLowerArmBone,
				skelRef.leftHandBone,
				skelRef.rightHandBone,
			)
			for (k in bonesA.indices) {
				assertQuatNear(
					bonesA[k].getLocalRotation(),
					bonesR[k].getLocalRotation(),
					0.05,
					"$tag ${bonesA[k].boneType}",
				)
			}
			assertTrue(maxBoneStretchMm(skel) < 1e-4, "$tag bone stretch exceeded 1e-4 mm")
		}

		// Subcase A + B: 9T deep bend with HEAD look-back (>90 deg HC twist) AND CHEST->WAIST twist (>60 deg + branch cut)
		run {
			val (_, skel, map) = makeRig(POS_9T, enforceConstraints = true, extSpine = true, extPelvis = false)
			val (_, skelSp, mapSp) = makeRig(POS_9T, enforceConstraints = false, extSpine = true, extPelvis = false)
			try {
				skel.ikHeadingManager.applyConfigToModules(cfg)
				skelSp.ikHeadingManager.applyConfigToModules(cfg)

				var nowNs = 80_000_000_000L
				for (i in 0 until 25) {
					map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in POS_9T) {
						map[p]!!.setRotation(Quaternion.IDENTITY)
						mapSp[p]!!.setRotation(Quaternion.IDENTITY)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}

				val pHeadBow = Vector3(0f, 1.30f, -0.36f)
				val qChestBow = eulerDeg(-72.0, 0.0, -15.0)
				val qWaistBow = eulerDeg(-48.0, 0.0, -10.0)
				val qHipBow = eulerDeg(-24.0, 0.0, 0.0)
				for (i in 0 until 35) {
					for (m in listOf(map, mapSp)) {
						m[TrackerPosition.HEAD]!!.position = pHeadBow
						m[TrackerPosition.HEAD]!!.setRotation(eulerDeg(-8.0, 0.0, 0.0))
						m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
						m[TrackerPosition.HIP]!!.setRotation(qHipBow)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}
				assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "Expected SmoothSpine active")

				// Subcase A: HEAD looking back 110..170 deg (exceeds upperChest TWIST_SWING 90 deg)
				var hcClampObserved = false
				for (headYaw in listOf(110.0, 130.0, 150.0, 165.0, 175.0)) {
					val qHead = eulerDeg(-12.0, headYaw, 0.0)
					for (m in listOf(map, mapSp)) {
						m[TrackerPosition.HEAD]!!.setRotation(qHead)
						m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
						m[TrackerPosition.HIP]!!.setRotation(qHipBow)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					skelSp.headBone.updateWithConstraints(false)
					if (IkMath.quatAngleDeg(boneWorldRot(skel.upperChestBone), boneWorldRot(skelSp.chestBone)) > 10.0 ||
						IkMath.quatAngleDeg(boneWorldRot(skel.upperChestBone), qChestBow) > 20.0
					) {
						hcClampObserved = true
					}
					assertWholeSkeletonSinglePassParity(skel, skelSp, "HC_lookback=$headYaw")
					nowNs += dtNs
				}
				assertTrue(hcClampObserved, "Expected active HEAD->UPPER_CHEST twist constraint")

				// Subcase B: CHEST->WAIST twist 75..195 deg (exceeds waist TWIST_SWING 60 deg + branch cut)
				for (waistYaw in listOf(75.0, 95.0, 120.0, 165.0, 178.0, 182.0, 195.0)) {
					val qHead = eulerDeg(-8.0, 0.0, 0.0)
					val qWaistTw = eulerDeg(-48.0, waistYaw, -12.0)
					val qHipTw = eulerDeg(-24.0, waistYaw * 0.6, 0.0)
					for (m in listOf(map, mapSp)) {
						m[TrackerPosition.HEAD]!!.setRotation(qHead)
						m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						m[TrackerPosition.WAIST]!!.setRotation(qWaistTw)
						m[TrackerPosition.HIP]!!.setRotation(qHipTw)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					skelSp.headBone.updateWithConstraints(false)
					assertWholeSkeletonSinglePassParity(skel, skelSp, "CW_twist=$waistYaw")
					nowNs += dtNs
				}
			} finally {
				skel.ikHeadingManager.shutdown()
				skelSp.ikHeadingManager.shutdown()
			}
		}

		// Subcase C: Dual-chest (UPPER_CHEST + CHEST, !hasDedicatedNeck) with HEAD->UPPER_CHEST > 90 deg
		run {
			val (_, skel, map) = makeRig(POS_DUAL_CHEST, enforceConstraints = true, extSpine = true, extPelvis = false)
			val (_, skelSp, mapSp) = makeRig(POS_DUAL_CHEST, enforceConstraints = false, extSpine = true, extPelvis = false)
			try {
				skel.ikHeadingManager.applyConfigToModules(cfg)
				skelSp.ikHeadingManager.applyConfigToModules(cfg)

				var nowNs = 90_000_000_000L
				for (i in 0 until 25) {
					map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					mapSp[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					for (p in POS_DUAL_CHEST) {
						map[p]!!.setRotation(Quaternion.IDENTITY)
						mapSp[p]!!.setRotation(Quaternion.IDENTITY)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}

				val pHeadBow = Vector3(0f, 1.30f, -0.36f)
				val qUchBow = eulerDeg(-56.0, 0.0, -12.0)
				val qChestBow = eulerDeg(-70.0, 0.0, -10.0)
				val qWaistBow = eulerDeg(-44.0, 0.0, -6.0)
				val qHipBow = eulerDeg(-20.0, 0.0, 0.0)
				for (i in 0 until 35) {
					for (m in listOf(map, mapSp)) {
						m[TrackerPosition.HEAD]!!.position = pHeadBow
						m[TrackerPosition.HEAD]!!.setRotation(eulerDeg(-8.0, 0.0, 0.0))
						m[TrackerPosition.UPPER_CHEST]!!.setRotation(qUchBow)
						m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
						m[TrackerPosition.HIP]!!.setRotation(qHipBow)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					nowNs += dtNs
				}
				assertTrue(skel.ikHeadingManager.didSpineIkModifyBones(), "Dual-chest: expected SmoothSpine active")

				for (headYaw in listOf(115.0, 145.0, 175.0)) {
					val qHead = eulerDeg(-10.0, headYaw, 0.0)
					for (m in listOf(map, mapSp)) {
						m[TrackerPosition.HEAD]!!.setRotation(qHead)
						m[TrackerPosition.UPPER_CHEST]!!.setRotation(qUchBow)
						m[TrackerPosition.CHEST]!!.setRotation(qChestBow)
						m[TrackerPosition.WAIST]!!.setRotation(qWaistBow)
						m[TrackerPosition.HIP]!!.setRotation(qHipBow)
					}
					skel.updatePose(nowNs)
					skelSp.updatePose(nowNs)
					skelSp.headBone.updateWithConstraints(false)
					assertWholeSkeletonSinglePassParity(skel, skelSp, "dualChest_headYaw=$headYaw")
					nowNs += dtNs
				}
			} finally {
				skel.ikHeadingManager.shutdown()
				skelSp.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testIdleFastExitAndPauseTrackingRemainUnaffectedWithPreConstraintSaves() {
		// 1. Upright idle fast-exit (wSm < 1e-6): didSpineIkModifyBones == false and bit-exact match vs rigidSpineIkEnabled=false
		run {
			val (_, skelOn, mapOn) = makeRig(POS_9T, enforceConstraints = true, extSpine = true, extPelvis = true)
			val (_, skelOff, mapOff) = makeRig(POS_9T, enforceConstraints = true, extSpine = true, extPelvis = true)
			try {
				skelOn.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = true, poseDisagreementGuardEnabled = false),
				)
				skelOff.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = false, onlineMountingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
				)

				val dtNs = 20_000_000L
				var nowNs = 100_000_000_000L
				val qHead = eulerDeg(0.0, 15.0, 0.0)
				val qChest = eulerDeg(0.0, 10.0, 0.0)
				val qWaist = eulerDeg(0.0, 8.0, 0.0)
				val qHip = eulerDeg(0.0, 90.0, 0.0) // exercises Pass-1 hip constraint even while upright idle
				for (i in 0 until 25) {
					for (m in listOf(mapOn, mapOff)) {
						m[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
						m[TrackerPosition.HEAD]!!.setRotation(qHead)
						m[TrackerPosition.CHEST]!!.setRotation(qChest)
						m[TrackerPosition.WAIST]!!.setRotation(qWaist)
						m[TrackerPosition.HIP]!!.setRotation(qHip)
					}
					skelOn.updatePose(nowNs)
					skelOff.updatePose(nowNs)
					nowNs += dtNs
				}
				assertFalse(skelOn.ikHeadingManager.didSpineIkModifyBones(), "Idle upright tick must skip spine bone writes")
				assertQuatNear(skelOn.upperChestBone.getLocalRotation(), skelOff.upperChestBone.getLocalRotation(), 1e-4, "Idle upperChest")
				assertQuatNear(skelOn.chestBone.getLocalRotation(), skelOff.chestBone.getLocalRotation(), 1e-4, "Idle chest")
				assertQuatNear(skelOn.waistBone.getLocalRotation(), skelOff.waistBone.getLocalRotation(), 1e-4, "Idle waist")
				assertQuatNear(skelOn.hipBone.getLocalRotation(), skelOff.hipBone.getLocalRotation(), 1e-4, "Idle hip")
				assertQuatNear(skelOn.leftHipBone.getLocalRotation(), skelOff.leftHipBone.getLocalRotation(), 1e-4, "Idle leftHip")
				assertQuatNear(skelOn.rightHipBone.getLocalRotation(), skelOff.rightHipBone.getLocalRotation(), 1e-4, "Idle rightHip")
			} finally {
				skelOn.ikHeadingManager.shutdown()
				skelOff.ikHeadingManager.shutdown()
			}
		}

		// 2. pauseTracking = true over 100 ticks: 0.0000 deg compounding on spine & lower-body bones
		run {
			val (_, skel, map) = makeRig(POS_9T, enforceConstraints = true, extSpine = true, extPelvis = true)
			try {
				skel.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(autoHeadingEnabled = true, onlineMountingEnabled = true, rigidSpineIkEnabled = true, poseDisagreementGuardEnabled = false),
				)
				skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
					doubleArrayOf(15.0, -10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
				)
				skel.ikHeadingManager.onlineMounting.setOffsetsDegForTest(floatArrayOf(8f, -6f, 12f, 0f, 0f, 0f, 0f))

				val dtNs = 20_000_000L
				var nowNs = 110_000_000_000L
				for (i in 0 until 20) {
					map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
					skel.updatePose(nowNs)
					nowNs += dtNs
				}
				// Enter deep bow briefly then pause tracking
				map[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.32f, -0.35f)
				map[TrackerPosition.CHEST]!!.setRotation(eulerDeg(-65.0, 0.0, 0.0))
				map[TrackerPosition.WAIST]!!.setRotation(eulerDeg(-40.0, 0.0, 0.0))
				map[TrackerPosition.HIP]!!.setRotation(eulerDeg(-20.0, 75.0, 0.0))
				for (i in 0 until 20) {
					skel.updatePose(nowNs)
					nowNs += dtNs
				}

				skel.setPauseTracking(true, "unit_test")
				skel.updatePose(nowNs)
				nowNs += dtNs

				val snapUch = skel.upperChestBone.getLocalRotation()
				val snapCh = skel.chestBone.getLocalRotation()
				val snapChT = skel.chestTrackerBone.getLocalRotation()
				val snapWa = skel.waistBone.getLocalRotation()
				val snapHp = skel.hipBone.getLocalRotation()
				val snapLHp = skel.leftHipBone.getLocalRotation()

				for (i in 0 until 100) {
					map[TrackerPosition.HEAD]!!.setRotation(eulerDeg(-5.0, (i % 10).toDouble(), 0.0))
					skel.updatePose(nowNs)
					nowNs += dtNs
				}

				assertQuatNear(skel.upperChestBone.getLocalRotation(), snapUch, 1e-4, "Paused upperChest")
				assertQuatNear(skel.chestBone.getLocalRotation(), snapCh, 1e-4, "Paused chest")
				assertQuatNear(skel.chestTrackerBone.getLocalRotation(), snapChT, 1e-4, "Paused chestTracker")
				assertQuatNear(skel.waistBone.getLocalRotation(), snapWa, 1e-4, "Paused waist")
				assertQuatNear(skel.hipBone.getLocalRotation(), snapHp, 1e-4, "Paused hip")
				assertQuatNear(skel.leftHipBone.getLocalRotation(), snapLHp, 1e-4, "Paused leftHip")
				assertTrue(maxBoneStretchMm(skel) < 1e-4, "Paused bone stretch exceeded 1e-4 mm")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testOppositeHemisphereExtendedSpineAndPelvisNoFlip() {
		// Upright near-180 deg yaw pose with tiny pitch/roll noise (exact trigger for long-arc interpQ / raw sum)
		val qChestPos = Quaternion(0.0567f, 0.0286f, 0.9880f, 0.1409f).unit()
		val qHipNeg = Quaternion(-0.0354f, -0.0097f, -0.9972f, 0.0652f).unit()
		assertTrue(qChestPos.dot(qHipNeg) < -0.95f, "Expected antipodal hemisphere pair")

		val qLegLPos = Quaternion(0.05f, 0.03f, 0.996f, 0.06f).unit()
		val qLegRNeg = Quaternion(-0.04f, -0.02f, -0.997f, -0.05f).unit()
		assertTrue(qLegLPos.dot(qLegRNeg) < -0.95f, "Expected antipodal thigh pair")

		fun upY(b: Bone): Float = boneWorldRot(b).sandwich(Vector3(0f, 1f, 0f)).y

		// 1. 6T (CHEST + HIP, no WAIST): both pre-AH and post-AH primitive paths must keep WAIST upright
		for (enableAhYaw in listOf(false, true)) {
			val (_, skel, map) = makeRig(POS_6T_HIP_CHEST, enforceConstraints = false, extSpine = true, extPelvis = true)
			try {
				skel.ikHeadingManager.applyConfigToModules(
					IkHeadingConfig(
						autoHeadingEnabled = enableAhYaw,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					),
				)
				if (enableAhYaw) {
					skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(
						doubleArrayOf(8.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					)
				}
				map[TrackerPosition.HEAD]!!.setRotation(qChestPos)
				map[TrackerPosition.CHEST]!!.setRotation(qChestPos)
				map[TrackerPosition.HIP]!!.setRotation(qHipNeg)
				map[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(qLegLPos)
				map[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(qLegRNeg)
				skel.updatePose(120_000_000_000L)

				val wUp = upY(skel.waistBone)
				assertTrue(wUp > 0.95f, "6T ah=$enableAhYaw: WAIST flipped under antipodal CHEST/HIP! upY=$wUp")
				val expectedWaist = boneWorldRot(skel.chestBone).interpR(boneWorldRot(skel.hipBone), 0.30f)
				assertQuatNear(boneWorldRot(skel.waistBone), expectedWaist, 0.25, "6T ah=$enableAhYaw: WAIST must follow shortest-arc interpR")
				assertTrue(maxBoneStretchMm(skel) < 1e-4, "6T ah=$enableAhYaw: bone stretch exceeded 1e-4 mm")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 2. 5T (CHEST + L/R legs, no WAIST, no HIP): chest+legs lerpR + interpR + extendedPelvisYawRoll twinNearest
		val pos5T = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)
		for (enableAhYaw in listOf(false, true)) {
			val (_, skelAnti, mapAnti) = makeRig(pos5T, enforceConstraints = false, extSpine = true, extPelvis = true)
			val (_, skelSame, mapSame) = makeRig(pos5T, enforceConstraints = false, extSpine = true, extPelvis = true)
			try {
				val cfg = IkHeadingConfig(
					autoHeadingEnabled = enableAhYaw,
					onlineMountingEnabled = false,
					rigidSpineIkEnabled = false,
					poseDisagreementGuardEnabled = false,
				)
				skelAnti.ikHeadingManager.applyConfigToModules(cfg)
				skelSame.ikHeadingManager.applyConfigToModules(cfg)
				if (enableAhYaw) {
					val yaws = doubleArrayOf(0.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0)
					skelAnti.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaws)
					skelSame.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaws)
				}
				for ((m, rLeg) in listOf(mapAnti to qLegRNeg, mapSame to -qLegRNeg)) {
					m[TrackerPosition.HEAD]!!.setRotation(qChestPos)
					m[TrackerPosition.CHEST]!!.setRotation(qChestPos)
					m[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(qLegLPos)
					m[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(rLeg)
				}
				skelAnti.updatePose(121_000_000_000L)
				skelSame.updatePose(121_000_000_000L)

				assertTrue(upY(skelAnti.waistBone) > 0.95f, "5T ah=$enableAhYaw: WAIST flipped! upY=${upY(skelAnti.waistBone)}")
				assertTrue(upY(skelAnti.hipBone) > 0.95f, "5T ah=$enableAhYaw: HIP flipped! upY=${upY(skelAnti.hipBone)}")
				assertQuatNear(boneWorldRot(skelAnti.waistBone), boneWorldRot(skelSame.waistBone), 0.05, "5T ah=$enableAhYaw: WAIST hemisphere invariance")
				assertQuatNear(boneWorldRot(skelAnti.hipBone), boneWorldRot(skelSame.hipBone), 0.05, "5T ah=$enableAhYaw: HIP hemisphere invariance")
				assertTrue(maxBoneStretchMm(skelAnti) < 1e-4, "5T ah=$enableAhYaw: bone stretch exceeded 1e-4 mm")
			} finally {
				skelAnti.ikHeadingManager.shutdown()
				skelSame.ikHeadingManager.shutdown()
			}
		}

		// 3. 6T WAIST+CHEST (no HIP): waist+legs lerpR + interpR AND isolated extendedPelvisYawRoll
		for (extSpine in listOf(true, false)) {
			for (enableAhYaw in listOf(false, true)) {
				val (_, skelAnti, mapAnti) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = true)
				val (_, skelSame, mapSame) = makeRig(POS_6T_WAIST_CHEST, enforceConstraints = false, extSpine = extSpine, extPelvis = true)
				try {
					val cfg = IkHeadingConfig(
						autoHeadingEnabled = enableAhYaw,
						onlineMountingEnabled = false,
						rigidSpineIkEnabled = false,
						poseDisagreementGuardEnabled = false,
					)
					skelAnti.ikHeadingManager.applyConfigToModules(cfg)
					skelSame.ikHeadingManager.applyConfigToModules(cfg)
					if (enableAhYaw) {
						val yaws = doubleArrayOf(0.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0, 0.0, 0.0)
						skelAnti.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaws)
						skelSame.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaws)
					}
					for ((m, rLeg) in listOf(mapAnti to qLegRNeg, mapSame to -qLegRNeg)) {
						m[TrackerPosition.HEAD]!!.setRotation(qChestPos)
						m[TrackerPosition.CHEST]!!.setRotation(qChestPos)
						m[TrackerPosition.WAIST]!!.setRotation(qHipNeg)
						m[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(qLegLPos)
						m[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(rLeg)
					}
					skelAnti.updatePose(122_000_000_000L)
					skelSame.updatePose(122_000_000_000L)

					assertTrue(upY(skelAnti.hipBone) > 0.95f, "WAIST-no-HIP extSpine=$extSpine ah=$enableAhYaw: HIP flipped! upY=${upY(skelAnti.hipBone)}")
					assertQuatNear(
						boneWorldRot(skelAnti.hipBone),
						boneWorldRot(skelSame.hipBone),
						0.05,
						"WAIST-no-HIP extSpine=$extSpine ah=$enableAhYaw: HIP hemisphere invariance",
					)
					assertTrue(maxBoneStretchMm(skelAnti) < 1e-4, "WAIST-no-HIP bone stretch exceeded 1e-4 mm")
				} finally {
					skelAnti.ikHeadingManager.shutdown()
					skelSame.ikHeadingManager.shutdown()
				}
			}
		}
	}
}

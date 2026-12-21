package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerRole
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Tier 1. Synthetic gravity rows and headless rigs, one core/test, <64 MiB.
 * No recording, target width, GUI, future samples, or controller required.
 */
class LegRollObserverTest {
	private class Rig {
		val observer = LegRollObserver()
		private val r = DoubleArray(81)
		private var tick = 0L
		var maxStep = 0.0

		private fun row(i: Int, pitch: Double, roll: Double) {
			val a = pitch * PI / 180.0
			val b = roll * PI / 180.0
			val j = 9 * i + 3
			r[j] = cos(a) * sin(b)
			r[j + 1] = cos(a) * cos(b)
			r[j + 2] = sin(a)
		}

		fun play(seconds: Int, thigh: Double, shin: Double = 0.0, moving: Boolean = true, fresh: Boolean = true) {
			repeat(200 * seconds) {
				if (tick % 20L == 0L) {
					val phase = tick * PI / 180.0
					val t = if (moving) 13.0 * (cos(phase) - 1.0) else 0.0
					val s = if (moving) 10.0 * (1.0 - cos(phase + 0.91)) else 0.0
					row(3, t, thigh)
					row(4, t, 0.0)
					row(5, s, shin)
					row(6, s, 0.0)
				}
				val before = observer.degrees(0)
				observer.step(++tick * 5_000_000L, r, fresh)
				maxStep = max(maxStep, abs(observer.degrees(0) - before))
			}
		}
	}

	@Test
	fun repeatedMovementHasNoIntegralCreepAndSurvivesHourWithoutEvidence() {
		val rig = Rig()
		rig.play(240, 8.0)
		val early = rig.observer.degrees(0)
		assertTrue(early in -8.5..-7.0, "Early correction $early")
		rig.play(3600, 8.0)
		val late = rig.observer.degrees(0)
		assertEquals(early, late, 0.1)
		rig.play(3600, 8.0, moving = false)
		assertEquals(late, rig.observer.degrees(0), 0.1)
		rig.play(120, -7.0, fresh = false)
		assertEquals(late, rig.observer.degrees(0), 0.1)
		rig.play(420, -7.0)
		assertTrue(rig.observer.degrees(0) in 5.8..7.5)
		assertEquals(0.0, rig.observer.degrees(1))
		assertTrue(rig.maxStep <= 0.00250001)
		rig.observer.clear()
		assertEquals(0.0, rig.observer.degrees(0))
	}

	@Test
	fun unavailableEvidenceAndSingleShankTiltCannotPullThigh() {
		val rig = Rig()
		rig.play(180, 8.0, moving = false)
		assertEquals(0.0, rig.observer.degrees(0))
		rig.observer.clear()
		rig.play(180, 0.0, shin = -8.0)
		assertEquals(0.0, rig.observer.degrees(0))
	}

	@Test
	fun symmetricUnchangedStanceDoesNotSetALegWidth() {
		val rig = Rig()
		rig.play(300, 1.5)
		assertEquals(0.0, rig.observer.degrees(0))
		assertEquals(0.0, rig.observer.degrees(1))
	}

	@Test
	fun conflictingFitFreezesOldSlewWhileAwaitingConfirmation() {
		val delivery = LegRollObserver.Delivery()
		for (k in 1..3) delivery.offer(k * 5_000_000_000L, 8.0, 1L, k * 5_000_000_000L)
		delivery.tick(15_005_000_000L, 0.005)
		val prior = delivery.applied
		assertTrue(prior > 0.0)
		delivery.offer(20_000_000_000L, -5.0, 1L, 20_000_000_000L)
		delivery.tick(20_005_000_000L, 0.005)
		assertEquals(prior, delivery.applied)
		delivery.offer(25_000_000_000L, -5.0, 1L, 25_000_000_000L)
		delivery.tick(25_005_000_000L, 0.005)
		assertEquals(prior, delivery.applied)
		delivery.tick(36_000_000_000L, 0.005)
		assertEquals(prior, delivery.applied)
	}

	@Test
	fun isolatedMatchingFitCountsOnlyWhileItsDataRemainsInTheCurrentFit() {
		val delivery = LegRollObserver.Delivery()
		fun offer(s: Long, estimate: Double, first: Long, last: Long = s) {
			delivery.offer(s * 1_000_000_000L, estimate, first * 1_000_000_000L, last * 1_000_000_000L)
			delivery.tick(s * 1_000_000_000L + 5_000_000L, 0.005)
		}

		offer(15L, 7.0, 1L)
		offer(105L, 8.0, 10L)
		assertEquals(0.0, delivery.applied)
		offer(110L, 8.0, 15L)
		val moved = delivery.applied
		assertTrue(moved > 0.0)
		delivery.tick(121_000_000_000L, 0.005)
		assertEquals(moved, delivery.applied)
		offer(150L, 8.0, 40L)
		assertEquals(moved, delivery.applied)

		delivery.clear()
		offer(15L, 7.0, 1L)
		offer(105L, 8.0, 10L)
		offer(110L, 8.0, 16L)
		assertEquals(0.0, delivery.applied)
		offer(115L, 8.0, 20L, 110L)
		assertEquals(0.0, delivery.applied)

		delivery.clear()
		offer(15L, 7.0, 1L)
		offer(105L, 8.0, 85L)
		offer(110L, 8.0, 5L)
		assertEquals(0.0, delivery.applied)

		delivery.clear()
		offer(15L, 7.0, 1L)
		delivery.discardVotes()
		offer(105L, 8.0, 10L)
		offer(110L, 8.0, 15L)
		assertEquals(0.0, delivery.applied)

		delivery.clear()
		offer(15L, 5.0, 1L)
		offer(105L, 7.0, 10L)
		offer(110L, 9.0, 15L)
		assertEquals(0.0, delivery.applied)
	}

	private fun sensors(): List<Tracker> = listOf(
		TrackerPosition.HEAD,
		TrackerPosition.HIP,
		TrackerPosition.CHEST,
		TrackerPosition.LEFT_UPPER_LEG,
		TrackerPosition.RIGHT_UPPER_LEG,
		TrackerPosition.LEFT_LOWER_LEG,
		TrackerPosition.RIGHT_LOWER_LEG,
	).mapIndexed { i, role ->
		Tracker(
			device = null,
			id = i,
			name = role.name,
			trackerPosition = role,
			hasPosition = i == 0,
			hasRotation = true,
			hasAcceleration = i != 0,
			isHmd = i == 0,
			allowReset = false,
			allowMounting = false,
		).apply { status = TrackerStatus.OK }
	}

	@Test
	fun changingLegHardwareRequiresCalibratedMountingAgain() {
		val all = sensors()
		val skeleton = HumanPoseManager(all).skeleton
		val ah = skeleton.ikHeadingManager.autoHeading
		ah.setEnabledState(true)
		ah.setCalibratedMountingMode(true)
		assertTrue(ah.isOperational(skeleton))
		assertTrue(ah.hasCalibratedLegs(skeleton))
		ah.onPauseTrackingChanged(true)
		ah.onPauseTrackingChanged(false)
		assertTrue(ah.hasCalibratedLegs(skeleton))
		all[6].status = TrackerStatus.DISCONNECTED
		assertTrue(ah.hasCalibratedLegs(skeleton))
		skeleton.setTrackersFromList(all.dropLast(1))
		assertFalse(ah.hasCalibratedLegs(skeleton))
		skeleton.setTrackersFromList(
			all.dropLast(1) +
				Tracker(
					device = null,
					id = 91,
					name = "Optical",
					trackerPosition = TrackerPosition.RIGHT_LOWER_LEG,
					hasPosition = true,
					hasRotation = true,
					hasAcceleration = false,
					isHmd = false,
					allowReset = false,
					allowMounting = false,
				).apply { status = TrackerStatus.OK },
		)
		assertFalse(ah.hasCalibratedLegs(skeleton))
		skeleton.setTrackersFromList(all.dropLast(1) + sensors().last())
		ah.onSensorBindingsChanged(1 shl 6)
		ah.onYawReset()
		ah.onPauseTrackingChanged(true)
		ah.onPauseTrackingChanged(false)
		assertFalse(ah.hasCalibratedLegs(skeleton))
		ah.onMountingReset(yawResetIncluded = true)
		assertTrue(ah.hasCalibratedLegs(skeleton))
		ah.onSensorBindingsChanged(1 shl 3)
		assertFalse(ah.hasCalibratedLegs(skeleton))
	}

	@Test
	fun nonExtendedKneesEmitOffsetFreeOrientationAndCorrectTrackerPosition() {
		val hpm = HumanPoseManager(sensors())
		val s = hpm.skeleton
		hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, 0.05f)
		s.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, false)
		s.leftUpperLegBone.setRotation(Quaternion.IDENTITY)
		s.rightUpperLegBone.setRotation(Quaternion.IDENTITY)
		s.leftKneeTrackerBone.setRotation(Quaternion.IDENTITY)
		s.rightKneeTrackerBone.setRotation(Quaternion.IDENTITY)
		val angle = 0.12
		s.recomputeExtendedModelsPostAutoHeadingPrimitive(false, FloatArray(7), FloatArray(7), null, angle, -angle)
		s.updateBones()
		s.javaClass.getDeclaredMethod("updateComputedTrackers").also { it.isAccessible = true }.invoke(s)
		for (left in listOf(true, false)) {
			val tracker = s.getComputedTracker(if (left) TrackerRole.LEFT_KNEE else TrackerRole.RIGHT_KNEE)
			val bone = if (left) s.leftUpperLegBone else s.rightUpperLegBone
			val p = bone.getTailPosition()
			val q = tracker.getRawRotation()
			assertEquals(cos(angle / 2).toFloat(), q.w, 1e-5f)
			assertEquals(0f, q.x, 1e-5f)
			assertEquals(0f, q.y, 1e-5f)
			assertEquals((if (left) 1 else -1) * sin(angle / 2).toFloat(), q.z, 1e-5f)
			assertEquals(p.x, tracker.position.x, 1e-5f)
			assertEquals(p.y, tracker.position.y, 1e-5f)
			assertEquals(p.z - 0.05f, tracker.position.z, 1e-5f)
		}
	}

	/**
	 * Tier 1, one core, <64 MiB. With extendedKneeModel disabled and non-zero
	 * thigh roll, upperLegBone must preserve its rotationOffset (setRotation,
	 * not setRotationRaw) and keep exact bone length (0.000000 mm stretch).
	 */
	@Test
	fun nonExtendedRolledUpperLegPreservesRotationOffsetAndBoneLength() {
		val all = sensors()
		val hpm = HumanPoseManager(all)
		val s = hpm.skeleton
		s.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, false)
		val baseRot = Quaternion(cos(0.15).toFloat(), sin(0.15).toFloat(), 0f, 0f)
		all[3].setRotation(baseRot)
		all[4].setRotation(baseRot)
		all[3].dataTick()
		all[4].dataTick()
		val thighOffset = Quaternion(cos(0.2).toFloat(), 0f, 0f, sin(0.2).toFloat())
		val kneeOffset = Quaternion(cos(-0.1).toFloat(), 0f, sin(-0.1).toFloat(), 0f)
		s.leftUpperLegBone.rotationOffset = thighOffset
		s.rightUpperLegBone.rotationOffset = thighOffset.inv()
		s.leftKneeTrackerBone.rotationOffset = kneeOffset
		s.rightKneeTrackerBone.rotationOffset = kneeOffset.inv()
		s.leftUpperLegBone.length = 0.42f
		s.rightUpperLegBone.length = 0.42f

		val leftAngle = 0.12
		val rightAngle = -0.10
		s.recomputeExtendedModelsPostAutoHeadingPrimitive(
			false,
			FloatArray(7),
			FloatArray(7),
			null,
			leftRoll = leftAngle,
			rightRoll = rightAngle,
		)
		s.updateBones()

		for (case in listOf(
			Triple(s.leftUpperLegBone, s.leftKneeTrackerBone, leftAngle),
			Triple(s.rightUpperLegBone, s.rightKneeTrackerBone, rightAngle),
		)) {
			val upperBone = case.first
			val kneeBone = case.second
			val angle = case.third
			val rollQ = Quaternion(cos(0.5 * angle).toFloat(), 0f, 0f, sin(0.5 * angle).toFloat())
			val expectedUpper = (baseRot * rollQ).unit()
			val expectedLocal = expectedUpper * upperBone.rotationOffset
			val actualLocal = upperBone.getLocalRotation()
			assertEquals(expectedLocal.w, actualLocal.w, 1e-6f)
			assertEquals(expectedLocal.x, actualLocal.x, 1e-6f)
			assertEquals(expectedLocal.y, actualLocal.y, 1e-6f)
			assertEquals(expectedLocal.z, actualLocal.z, 1e-6f)
			val expectedKnee = expectedUpper * kneeBone.rotationOffset
			val actualKnee = kneeBone.getLocalRotation()
			assertEquals(expectedKnee.w, actualKnee.w, 1e-6f)
			assertEquals(expectedKnee.x, actualKnee.x, 1e-6f)
			assertEquals(expectedKnee.y, actualKnee.y, 1e-6f)
			assertEquals(expectedKnee.z, actualKnee.z, 1e-6f)
			val span = (upperBone.getTailPosition() - upperBone.getPosition()).len()
			assertEquals(0.42f, span, 1e-6f)
		}
	}

	@Test
	fun changeInAnatomicalAngleAndThighSlipHaveDifferentPitchSignatures() {
		// At extension these cases have the same apparent inward angle.
		// A varied real bend changes their projections differently.
		val anatomy = LegRollObserver()
		val slip = LegRollObserver()
		val r = DoubleArray(81)
		fun set(i: Int, pitch: Double, stance: Double, mounting: Double) {
			val a = stance * PI / 180.0
			val b = pitch * PI / 180.0
			val c = mounting * PI / 180.0
			val j = i * 9 + 3
			r[j] = sin(a) * cos(c) + cos(a) * cos(b) * sin(c)
			r[j + 1] = -sin(a) * sin(c) + cos(a) * cos(b) * cos(c)
			r[j + 2] = -cos(a) * sin(b)
		}
		var peak = 0.0
		var detected = false
		repeat(420 * 200) { i ->
			val now = i * 5_000_000L + 1L
			val t = i * 0.005
			val stance = if (t % 30.0 < 15.0) 0.0 else 10.0 * sin(t * 0.85) + 12.0
			val bend = 20.0 * (sin(t * 2.3) + 1.0)
			val tilt = 9.0 * sin(t * 1.35)
			val change = if (t > 120.0 && t < 330.0) 8.0 else 0.0
			set(4, bend * 0.65, -stance, 0.0)
			set(5, -bend * 0.35 + tilt, stance, 0.0)
			set(6, -bend * 0.35, -stance, 0.0)
			set(3, bend * 0.65 + tilt, stance + change, 0.0)
			anatomy.step(now, r, true)
			peak = max(peak, abs(anatomy.degrees(0)))
			set(3, bend * 0.65 + tilt, stance, change)
			slip.step(now, r, true)
			if (t < 190.0 && slip.degrees(0) < -7.0) detected = true
		}
		assertEquals(0.0, peak)
		assertTrue(detected)
		assertTrue(abs(slip.degrees(0)) < 0.1)
	}

	/**
	 * Tier 1. Invariant: LegRollObserver still detects an 8 deg thigh slip and
	 * holds 0.000 deg on quiet/anatomical controls under jittery 50 Hz (18-26 ms)
	 * and 20% random packet drops + short bursts (<150 ms). 1 core, <64 MiB.
	 */
	@Test
	fun detectsThighSlipAndHoldsQuietUnderJittery50HzAndDrops() {
		fun set(r: DoubleArray, i: Int, pitch: Double, stance: Double, mounting: Double) {
			val a = stance * PI / 180.0
			val b = pitch * PI / 180.0
			val c = mounting * PI / 180.0
			val j = i * 9 + 3
			r[j] = sin(a) * cos(c) + cos(a) * cos(b) * sin(c)
			r[j + 1] = -sin(a) * sin(c) + cos(a) * cos(b) * cos(c)
			r[j + 2] = -cos(a) * sin(b)
		}

		// Case 1: Jittery 50 Hz (18-26 ms) + 20% random drop + 2-3 pkt bursts
		val slip = LegRollObserver()
		val quiet = LegRollObserver()
		val r = DoubleArray(81)
		var rng = 0xB085_2026L
		var nowNs = 1_000_000_000L
		var detected = false
		var quietPeak = 0.0
		while (nowNs < 241_000_000_000L) {
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val stepMs = 18L + ((rng ushr 33) % 9L) // 18..26 ms
			nowNs += stepMs * 1_000_000L
			val t = (nowNs - 1_000_000_000L) * 1e-9
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val drop = ((rng ushr 33) % 100L) < 20L
			val burst = ((t * 1000.0).toLong() % 5000L) in 1000L..1060L
			if (drop || burst) continue
			val stance = if (t % 30.0 < 15.0) 0.0 else 10.0 * sin(t * 0.85) + 12.0
			val bend = 20.0 * (sin(t * 2.3) + 1.0)
			val tilt = 9.0 * sin(t * 1.35)
			val change = if (t > 60.0) 8.0 else 0.0
			set(r, 4, bend * 0.65, -stance, 0.0)
			set(r, 5, -bend * 0.35 + tilt, stance, 0.0)
			set(r, 6, -bend * 0.35, -stance, 0.0)
			set(r, 3, bend * 0.65 + tilt, stance, change)
			slip.step(nowNs, r, true)
			if (slip.degrees(0) < -7.0) detected = true
			set(r, 3, bend * 0.65 + tilt, stance, 0.0)
			quiet.step(nowNs, r, true)
			quietPeak = max(quietPeak, abs(quiet.degrees(0)))
		}
		assertTrue(detected, "Expected LegRollObserver to detect slip under jittery 50 Hz + 20% drops (got ${slip.degrees(0)})")
		assertEquals(0.0, quietPeak, "Expected zero false positive on quiet control")

		// Case 2: 20% random drop on stationary pose stays strictly 0.0
		val still = LegRollObserver()
		var sRng = 0x5111_0002L
		set(r, 3, 0.0, 0.0, 8.0)
		set(r, 4, 0.0, 0.0, 0.0)
		set(r, 5, 0.0, 0.0, 0.0)
		set(r, 6, 0.0, 0.0, 0.0)
		repeat(200 * 180) { i ->
			sRng = sRng * 6364136223846793005L + 1442695040888963407L
			if (((sRng ushr 33) % 100L) >= 20L) {
				still.step(1_000_000_000L + (i + 1) * 5_000_000L, r, true)
				assertEquals(0.0, still.degrees(0))
				assertEquals(0.0, still.degrees(1))
			}
		}
	}
}

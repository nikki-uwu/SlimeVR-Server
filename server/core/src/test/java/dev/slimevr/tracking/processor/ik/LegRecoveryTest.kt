package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.cos
import kotlin.math.sin

/**
 * Tier 1. Independent fixtures, one core and <64 MiB per test.
 * Exercise the physical owner of the gravity error, the missing opposite
 * limb and both stock foot paths. No preferred knee spacing is supplied.
 */
class LegRecoveryTest {
	private class PairRig {
		val observer = LegRollObserver()
		private var tick = 0L
		val r = DoubleArray(81)

		private fun row(slot: Int, pitch: Double, roll: Double) {
			val a = pitch * IkDefaults.DEG_TO_RAD
			val b = roll * IkDefaults.DEG_TO_RAD
			val j = 9 * slot + 3
			r[j] = cos(a) * sin(b)
			r[j + 1] = cos(a) * cos(b)
			r[j + 2] = sin(a)
		}

		fun play(seconds: Int, thigh: Double, shin: Double, fresh: Int = 3, still: Boolean = false, leftShin: Double = 0.0) {
			repeat(seconds * 200) {
				val phase = tick * 0.016
				val a = if (still) 0.0 else 13.0 * (cos(phase) - 1.0)
				val b = if (still) 0.0 else 10.0 * (1.0 - cos(phase + 0.91))
				row(3, a, thigh)
				row(5, b, leftShin)
				row(4, a, 0.0)
				row(6, b, shin)
				if (fresh == 1) r[39] = Double.NaN
				observer.step(++tick * 5_000_000L, r, fresh)
			}
		}
		fun smallMotion(seconds: Int) {
			repeat(seconds * 200) {
				val jitter = sin(6.0 * Math.PI * tick / 200.0)
				row(3, -12.0 - jitter, 0.0)
				row(5, 12.0 + jitter, -8.0)
				observer.step(++tick * 5_000_000L, r, 1)
			}
		}
	}

	@Test
	fun delayedShinHasItsOwnEvidenceAndKeepsItsAngleWhenThighIsRepaired() {
		val rig = PairRig()
		val o = rig.observer
		rig.play(120, 8.0, 0.0)
		assertTrue(o.degrees(0) in -8.5..-7.0)
		assertEquals(0.0, o.shinDegrees(0))
		rig.play(260, 8.0, 0.0, leftShin = 3.0)
		assertEquals(-8.0, o.degrees(0), 0.1)
		assertEquals(-3.0, o.shinDegrees(0), 0.1)
		rig.play(260, 0.0, 0.0, leftShin = 3.0)
		assertEquals(0.0, o.degrees(0), 0.1)
		assertEquals(-3.0, o.shinDegrees(0), 0.1)
	}

	@Test
	fun oldMotionCannotApproveAChangeInAnUnexcitedArc() {
		val rig = PairRig()
		rig.play(33, 8.0, 0.0)
		val prior = rig.observer.degrees(0)
		assertTrue(prior in -6.0..-1.0)
		rig.observer.suspendEvidence()
		rig.smallMotion(150)
		assertEquals(prior, rig.observer.degrees(0))
		assertEquals(0.0, rig.observer.shinDegrees(0))
	}

	@Test
	fun naturalLeanWithOppositeScrewHomeSignsCannotCreateAPairShift() {
		val o = LegRollObserver()
		val r = DoubleArray(81)
		val lean = 8.0 * IkDefaults.DEG_TO_RAD
		repeat(150 * 200) { i ->
			val phase = i * 0.016
			val x = 13.0 * (cos(phase) - 1.0)
			val y = 10.0 * (1.0 - cos(phase + 0.91))
			val toe = 6.0 * (1.0 - ((y - x - 5.0) / 25.0).coerceIn(0.0, 1.0))
			for (slot in 3..6) {
				val sign = if (slot % 2 == 0) 1 else -1
				val a = (if (slot <= 4) x else y) * IkDefaults.DEG_TO_RAD
				val b = if (slot <= 4) 0.0 else -sign * toe * IkDefaults.DEG_TO_RAD
				val lateral = sign * sin(lean)
				val forward = sin(a) * cos(lean)
				val j = 9 * slot + 3
				r[j] = lateral * cos(b) - forward * sin(b)
				r[j + 1] = cos(a) * cos(lean)
				r[j + 2] = lateral * sin(b) + forward * cos(b)
			}
			o.step((i + 1) * 5_000_000L, r, true)
			for (side in 0..1) {
				assertEquals(0.0, o.degrees(side))
				assertEquals(0.0, o.shinDegrees(side))
			}
		}
	}

	@Test
	fun sensorAlreadyTiltedAtStartAndItsPhysicalRepair() {
		val rig = PairRig()
		rig.play(150, 8.0, -8.0)
		val o = rig.observer
		assertTrue(o.degrees(0) in -8.5..-7.0, "thigh ${o.degrees(0)}")
		assertTrue(o.shinDegrees(1) in 7.0..8.5, "shin ${o.shinDegrees(1)}")
		assertEquals(0.0, o.degrees(1))
		assertEquals(0.0, o.shinDegrees(0))
		rig.play(200, 0.0, 0.0)
		assertEquals(0.0, o.degrees(0))
		assertEquals(0.0, o.shinDegrees(1))
	}

	@Test
	fun oppositeLegAbsenceAndInvalidSamplesAreLocal() {
		val control = PairRig()
		val missing = PairRig()
		control.play(180, -8.0, 8.0)
		missing.play(180, -8.0, 8.0, 1)
		assertTrue(control.observer.shinDegrees(1) in -8.5..-7.0)
		assertTrue(missing.observer.degrees(0) in 7.0..8.5)
		assertEquals(control.observer.degrees(0), missing.observer.degrees(0))
		assertEquals(0.0, missing.observer.shinDegrees(1))
		control.observer.clear(1)
		assertEquals(missing.observer.degrees(0), control.observer.degrees(0))
		assertEquals(0.0, control.observer.shinDegrees(1))
	}

	@Test
	fun interruptedDeliveryAndStaticAsymmetryHoldTheLastAppliedAngles() {
		val rig = PairRig()
		rig.play(33, 8.0, -8.0)
		val o = rig.observer
		val upper = o.degrees(0)
		val lower = o.shinDegrees(1)
		assertTrue(upper < 0 && upper > -7 && lower > 0 && lower < 7)
		rig.play(3, 0.0, 0.0, 0)
		o.suspendEvidence()
		rig.play(300, -10.0, 12.0, still = true)
		assertEquals(upper, o.degrees(0))
		assertEquals(lower, o.shinDegrees(1))
		assertEquals(0.0, o.degrees(1))
		assertEquals(0.0, o.shinDegrees(0))
	}

	@Test
	fun aPhysicalFootKeepsItsOwnOrientationAndAReplacementOnlyInvalidatesItsSide() {
		val trackers = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.RIGHT_FOOT,
		).mapIndexed { i, role ->
			Tracker(
				device = null, id = i, name = role.name, trackerPosition = role,
				hasPosition = i == 0, hasRotation = true, hasAcceleration = i != 0, isHmd = i == 0,
				allowReset = false, allowMounting = false, trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
		}
		val hpm = HumanPoseManager(trackers)
		val s = hpm.skeleton
		hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, 0.05f)
		val physical = Quaternion(cos(0.1).toFloat(), 0f, sin(0.1).toFloat(), 0f)
		for (extended in listOf(false, true)) {
			s.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, extended)
			s.leftLowerLegBone.setRotation(Quaternion.IDENTITY)
			s.rightLowerLegBone.setRotation(Quaternion.IDENTITY)
			s.rightFootBone.setRotation(physical)
			s.rightFootTrackerBone.setRotation(physical)
			val prior = s.rightFootBone.getLocalRotation()
			val trackerPrior = s.rightFootTrackerBone.getLocalRotation()
			s.recomputeExtendedModelsPostAutoHeadingPrimitive(false, FloatArray(7), FloatArray(7), leftShin = 0.1, rightShin = -0.1)
			assertEquals(sin(0.05).toFloat(), (s.leftLowerLegBone.getLocalRotation() * s.leftLowerLegBone.rotationOffset.inv()).z, 1e-6f)
			assertEquals(-sin(0.05).toFloat(), (s.rightLowerLegBone.getLocalRotation() * s.rightLowerLegBone.rotationOffset.inv()).z, 1e-6f)
			assertEquals(prior, s.rightFootBone.getLocalRotation())
			assertEquals(trackerPrior, s.rightFootTrackerBone.getLocalRotation())
			val derived = s.leftFootBone.getLocalRotation() * s.leftFootBone.rotationOffset.inv()
			val ankle = s.leftFootTrackerBone.getLocalRotation() * s.leftFootTrackerBone.rotationOffset.inv()
			assertEquals(sin(0.05).toFloat(), derived.z, 1e-6f)
			assertEquals(sin(0.05).toFloat(), ankle.z, 1e-6f)
		}
		// The scalar rolled-knee path must agree with the original
		// shortest-arc blend, including antipodes and mixed-axis bends.
		val lowerRoll = Quaternion(cos(0.05).toFloat(), 0f, 0f, sin(0.05).toFloat())
		s.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
		repeat(120) { i ->
			val t = i * 0.17
			val sign = if (i % 2 == 0) 1f else -1f
			val upper = Quaternion(cos(t).toFloat(), 0f, sin(t).toFloat(), 0f)
			val lower = Quaternion(0.9f, sin(t).toFloat(), cos(t).toFloat(), 0.1f).unit() * sign
			trackers[3].setRotation(upper)
			trackers[5].setRotation(lower)
			assertEquals(upper, trackers[3].getRotation())
			assertEquals(lower, trackers[5].getRotation())
			val rolled = (lower * lowerRoll).unit()
			val r = upper.inv() * rolled
			val extended = (upper * r * Quaternion(r.w, -r.x, 0f, 0f)).unit()
			val expected = upper.interpR(extended, 0.85f)
			s.recomputeExtendedModelsPostAutoHeadingPrimitive(false, FloatArray(7), FloatArray(7), leftShin = 0.1)
			val actual = s.leftKneeTrackerBone.getLocalRotation() * s.leftKneeTrackerBone.rotationOffset.inv()
			assertEquals(expected.w, actual.w, 2e-6f)
			assertEquals(expected.x, actual.x, 2e-6f)
			assertEquals(expected.y, actual.y, 2e-6f)
			assertEquals(expected.z, actual.z, 2e-6f)
		}
		val ah = s.ikHeadingManager.autoHeading
		ah.setCalibratedMountingMode(true)
		ah.onSensorBindingsChanged(1 shl 6)
		ah.onYawReset()
		assertTrue(ah.hasCalibratedLeg(s, 0))
		assertFalse(ah.hasCalibratedLeg(s, 1))
	}
}

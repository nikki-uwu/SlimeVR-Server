package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.HeadingActuatorTest.ActuatorRig
import dev.slimevr.tracking.trackers.TrackerStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/** Tier 1. Independent rigs, one core, <128 MB heap, no GPU. */
class HeadingAcquisitionTest {
	private fun movingLegs(): ActuatorRig {
		val rig = ActuatorRig(attachBg = true)
		rig.seedConvergedStraps()
		rig.ampScale = 0.10
		rig.actuator.seedRefEqualizeState(DoubleArray(9), true)
		rig.yawDriftDeg[5] = 25.0
		rig.yawDriftDeg[6] = -25.0
		// Four observation periods give both sides a resolved leg fit.
		rig.stepTicks(2800, runObserverEvery = 700)
		return rig
	}

	@Test
	fun fastAcquisitionInBothDirectionsStopsOnGazeOrLossOfAParent() {
		val rig = movingLegs()
		try {
			val a = rig.actuator
			val left = a.getAppliedYawDeg(5)
			val right = a.getAppliedYawDeg(6)
			rig.stepTicks(200)
			assertEquals(25.0, a.getSvfObsDeg(5), 1.0)
			assertEquals(-25.0, a.getSvfObsDeg(6), 1.0)
			val reached = a.getAppliedYawDeg(5)
			// One second of active acquisition exceeds the single-history
			// cap but stays within the 3.5 deg/s display envelope.
			assertTrue(reached - left > 1.75 && reached - left <= 3.50001)
			val rightTurn = right - a.getAppliedYawDeg(6)
			assertTrue(rightTurn > 1.75 && rightTurn <= 3.50001)
			assertEquals(0.0, a.getAppliedYawDeg(7))
			rig.bodyTrackers[3]!!.status = TrackerStatus.DISCONNECTED
			val other = a.getAppliedYawDeg(6)
			rig.stepTicks(100)
			assertEquals(reached, a.getAppliedYawDeg(5))
			assertTrue(a.getAppliedYawDeg(6) < other)
			rig.hmdYawDeg = 45.0
			val held = a.getAppliedYawDeg(6)
			rig.stepTicks(100)
			assertEquals(held, a.getAppliedYawDeg(6))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun observedHistoryCannotReverseAFreshOpposingCorrection() {
		val rig = movingLegs()
		val fastOnly = movingLegs()
		try {
			val a = rig.actuator
			rig.stepTicks(1)
			fastOnly.stepTicks(1)
			val before = a.getAppliedYawDeg(5)
			assertTrue(before > 0.0)
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 5) -25.0 else 0.0 }, sigmaBodyDeg = 2.5)
			rig.stepTicks(200)
			fastOnly.stepTicks(200)
			assertTrue(a.getAppliedYawDeg(5) > before)
			assertEquals(fastOnly.actuator.getAppliedYawDeg(5), a.getAppliedYawDeg(5), 1e-9)
			assertEquals(fastOnly.actuator.getOnlineAppliedYawDeg(5), a.getOnlineAppliedYawDeg(5), 1e-9)

			// A gap retires the fit on this branch. After the path recovers
			// an independent observed reduction no longer has an opponent.
			val leftThigh = rig.bodyTrackers[3]!!
			leftThigh.status = TrackerStatus.TIMED_OUT
			val held = a.getAppliedYawDeg(5)
			rig.stepTicks(10)
			assertEquals(held, a.getAppliedYawDeg(5))
			leftThigh.status = TrackerStatus.OK
			rig.publishSyntheticBg(DoubleArray(7), sigmaBodyDeg = 2.5)
			rig.stepTicks(140)
			assertTrue(a.getAppliedYawDeg(5) < held)
		} finally {
			fastOnly.shutdown()
			rig.shutdown()
		}
	}

	@Test
	fun cachedReductionStopsAtTheFreshObservationOnBothSides() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.10
			val a = rig.actuator
			a.seedRefEqualizeState(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 25.6, -0.8, 0.0, 0.0), true)
			rig.yawDriftDeg[5] = 25.0
			rig.yawDriftDeg[6] = -0.2
			rig.stepTicks(2800, runObserverEvery = 2800)
			// Both fits call for a reduction at first. The right side
			// would cross zero if it continued past the fresh angle.
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 6) 20.0 else 0.0 }, sigmaBodyDeg = 2.5)
			rig.stepTicks(1)
			val target = DoubleArray(9)
			val boundary = DoubleArray(2) { a.getSvfObsDeg(5 + it) }
			a.getTargetYawDegCopy(target)
			for (k in 5..6) {
				// Only the shin has injected drift. The thigh shares the
				// same room and pelvis fit, which cancels at the knee.
				val angle = boundary[k - 5]
				val knee = IkMath.wrapDeg(angle - a.getSvfObsDeg(k - 2))
				assertEquals(rig.yawDriftDeg[k], knee, 0.15)
				val sign = if (k == 5) 1.0 else -1.0
				val measured = sign * angle
				assertTrue(measured > 0.0 && measured < sign * a.getAppliedYawDeg(k))
				assertTrue(sign * target[k] < measured)
			}
			// The actuator moves in the room frame. Use the actual fresh
			// angles as fixed boundaries throughout the cached interval.
			repeat(170) {
				rig.stepTicks(1)
				assertTrue(a.getAppliedYawDeg(5) >= boundary[0])
				assertTrue(a.getAppliedYawDeg(6) <= boundary[1])
			}
			a.getTargetYawDegCopy(target)
			for (k in 5..6) {
				assertEquals(boundary[k - 5], a.getAppliedYawDeg(k), 1e-9)
				assertEquals(a.getAppliedYawDeg(k), target[k], 1e-9)
			}
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun clearKneeMotionGetsOnlyPartialAuthorityWithWeakRoomTranslation() {
		val rig = ActuatorRig()
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.10
			rig.yawDriftDeg[5] = 25.0
			rig.actuator.onFullReset(headingAligned = false)
			// Rotate the head about the neck pivot fast enough to exclude
			// the room cue while the leg builds a strong relative fit.
			// ActuatorRig places the headset 10 cm directly above the pivot.
			// The bus reads both offsets from the skeleton on every tick.
			rig.hpm.setOffset(SkeletonConfigOffsets.HEAD, 0f)
			rig.hpm.setOffset(SkeletonConfigOffsets.NECK, 0.10f)
			repeat(2800) {
				rig.hmdYawDeg = 1.2 * (kotlin.math.abs(it % 100 - 50) - 25)
				rig.stepTicks(1)
			}
			val a = rig.actuator
			val target = DoubleArray(9)
			assertTrue(a.runFastObserverCycleOnce(false))
			rig.stepTicks(1)
			assertEquals(0.0, a.getSvfNodeInfo(2))
			assertEquals(0.0, a.getAppliedYawDeg(5))
			rig.hmdYawDeg = 0.0
			repeat(70) {
				rig.stepTicks(39)
				val before = a.getAppliedYawDeg(5)
				a.runFastObserverCycleOnce(false)
				rig.stepTicks(1)
				val room = a.getSvfNodeInfo(2)
				if (room in 120.0..175.0) {
					assertEquals(room, a.getSvfNodeInfo(5), 1e-9)
					assertEquals(25.0, a.getSvfObsDeg(5), 1.0)
					assertEquals(25.0, a.getSvfObsDeg(5) - a.getSvfObsDeg(3), 1.0)
					a.getTargetYawDegCopy(target)
					// Below the midpoint of the room ramp, a strong leg
					// can request less than half the measured correction.
					assertTrue(target[5] > before)
					assertTrue(target[5] - before < 0.5 * (a.getSvfObsDeg(5) - before))
					return
				}
			}
			error("The fixture never reached partial room support")
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun expiredFastCommandCannotKeepTurning() {
		val rig = movingLegs()
		try {
			rig.stepTicks(900)
			val reached = rig.actuator.getAppliedYawDeg(5)
			assertTrue(reached > 0.0 && reached < 24.0)
			rig.stepTicks(200)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(5))
		} finally {
			rig.shutdown()
		}
	}
}

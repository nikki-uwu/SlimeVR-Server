package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Invariant: partial-support torso fits (135 < info < 180) taper smoothly by
 * correlation without mutating rawInfo (feeding tapered effInfo into baseline,
 * fit.info, fit.weight, and edgeInfo), drop weak torso loops, never enable legs,
 * and update display fastTarget/applied without modifying causal onlineTarget,
 * online[], or anchorMask.
 * Tier 1 (parallel-safe, zero shared mutable state): independent filtered
 * windows and ActuatorRig per case, <= 1 CPU core, < 128 MiB RAM, 0 GPU VRAM.
 */
class PartialTorsoProofTest {
	private fun Any.field(key: String) = javaClass.getDeclaredField(key).apply { isAccessible = true }
	private fun Any.array(key: String) = field(key).get(this) as DoubleArray

	private data class WindowRun(val observer: Svf4FastObserver, val result: Svf4FastObserver.Result)

	private fun windowRun(
		info: Double = 155.0,
		r: Double = 1.0,
		waist: Double = 0.0,
		calibrating: Boolean = false,
		now: Long = 17_000_000_000L,
	): WindowRun {
		val obs = Svf4FastObserver()
		val n = 400
		val a = sqrt(info / (2 * n))
		val out = Svf4FastObserver.Result(1L, now, waist > 0.0)
		if (!calibrating) out.reference.useCalibratedMounts()
		obs.field("n").setInt(obs, n)
		obs.field("elapsed").setDouble(obs, 16.0)
		obs.field("wallElapsed").setDouble(obs, 16.0)
		obs.array("strength").fill(100.0)
		val frames = obs.field("recent").get(obs)
		val times = frames.field("time").get(frames) as LongArray
		val masks = frames.field("mask").get(frames) as IntArray
		val up = frames.field("upright").get(frames) as BooleanArray
		val acc = frames.array("acc")
		val neck = frames.array("neck")
		val forward = frames.array("forward")
		for (i in 0 until n) {
			times[i] = now - (n - 1 - i) * 40_000_000L
			masks[i] = if (waist > 0.0) 0x27f else 0x27d
			up[i] = true
			val phase = i * 2.0 * PI / 25.0
			neck[3 * i] = 0.80 * cos(phase)
			neck[3 * i + 2] = 0.80 * sin(phase)
			forward[4 * i] = 1.0
			forward[4 * i + 2] = 1.0
			for (k in 0..6) {
				val off = i * 21 + 3 * k
				val amp = when (k) {
					0, 2 -> a
					1 -> waist
					else -> 0.75
				}
				val theta = phase - (if (k == 0) 12.0 else 0.0) * PI / 180.0
				acc[off] = amp * cos(theta)
				acc[off + 2] = amp * sin(theta)
				if (k == 0) acc[off + 1] = a * sqrt(2.0 * (1.0 / (r * r) - 1.0)) * sin(phase)
			}
		}
		val estimate = obs.javaClass.getDeclaredMethod("estimate", out.javaClass)
		estimate.isAccessible = true
		estimate.invoke(obs, out)
		assertTrue(out.motion && out.accepted[2], "Fixture requires a reliable room anchor")
		return WindowRun(obs, out)
	}

	private fun window(
		info: Double = 155.0,
		r: Double = 1.0,
		waist: Double = 0.0,
		calibrating: Boolean = false,
		now: Long = 17_000_000_000L,
	): Svf4FastObserver.Result = windowRun(info, r, waist, calibrating, now).result

	@Test
	fun directSixTrackerPathTapersAndCannotEnableLegs() {
		val hi = window(r = 0.95)
		val mid = window(r = 0.91)
		val lo = window(r = 0.879)
		val below = window(info = 134.9)
		assertEquals(155.0, hi.info[0], 1e-8)
		assertEquals(145.0, mid.info[0], 1e-8)
		assertEquals(-12.0, hi.angle[0], 1e-8)
		assertTrue(hi.accepted[0] && mid.accepted[0] && hi.gain[0] > mid.gain[0])
		assertFalse(lo.accepted[0] || below.accepted[0])
		assertEquals(1, hi.partialTorsoMask)
		assertFalse(hi.accepted[1])
		for (k in 3..6) {
			assertFalse(hi.accepted[k])
			assertEquals(0.0, hi.info[k], 0.0)
		}
	}

	@Test
	fun strongerConnectedPathDropsTheWeakLoop() {
		val strong = window(waist = 0.75)
		val via = 800.0 * sqrt(155.0 / 800.0) * 0.75
		assertTrue(strong.accepted[0] && strong.accepted[1])
		assertEquals(0, strong.partialTorsoMask)
		assertEquals(via, strong.info[0], 1e-8, "Partial E8 cannot add a loop bonus")
		assertEquals(0.0, strong.torsoSupport, 0.0)
		for (k in 3..6) assertTrue(strong.accepted[k])
	}

	@Test
	fun partialCannotBecomeCalibrationOrCausalEvidence() {
		val boot = window(calibrating = true)
		assertEquals(0.0, boot.reference.support[8], 0.0)
		assertTrue(boot.reference.support[2] > 180.0)
		val out = window(waist = 0.43)
		assertEquals(3, out.partialTorsoMask)
		val ah = HeadingActuator(OnlineTrackerPositionEstimator(), YawGaugeLedger(), SeatedLyingDriftEstimator(), null)
		ah.field("roomMask").setInt(ah, 127)
		ah.field("upright").setBoolean(ah, true)
		ah.array("online")[0] = 2.0
		ah.array("online")[1] = -1.0
		val accept = ah.javaClass.getDeclaredMethod("acceptFast", out.javaClass)
		accept.isAccessible = true
		accept.invoke(ah, out)
		val anchor = ah.field("anchorMask").get(ah) as BooleanArray
		assertFalse(anchor[0] || anchor[1])
		assertTrue(anchor[2])
		assertEquals(2.0, ah.array("onlineTarget")[0], 0.0)
		assertEquals(-1.0, ah.array("onlineTarget")[1], 0.0)
		assertTrue(abs(ah.array("fastTarget")[0]) > 0.0, "Display can still move")
	}

	@Test
	fun partialTaperingKeepsRawInfoReadOnlyAndTapersFitInfoAndWeight() {
		// Regression for L2.4: rawInfo must stay read-only while tapered effInfo
		// feeds baseline, fit.info, fit.weight, and edgeInfo uniformly.
		val hiRun = windowRun(info = 155.0, r = 0.95)
		val midRun = windowRun(info = 155.0, r = 0.91)
		val hiFit = hiRun.observer.field("fit").get(hiRun.observer) as BodyHeading
		val midFit = midRun.observer.field("fit").get(midRun.observer) as BodyHeading

		assertEquals(155.0, midRun.observer.array("rawInfo")[8], 1e-8, "rawInfo[8] must never be mutated in place")
		assertEquals(145.0, midRun.observer.array("effInfo")[8], 1e-8, "effInfo[8] must hold the tapered score")
		val expectedMidFitInfo = 2.0 * 145.0 * 1000.0 / (145.0 + 1000.0)
		assertEquals(expectedMidFitInfo, midFit.info[8], 1e-8, "fit.info[8] must use tapered effInfo")
		assertTrue(midFit.info[8] < hiFit.info[8], "Tapered fit.info[8] must be strictly smaller than full-coherence fit.info[8]")
		assertTrue(midFit.weight[8] < hiFit.weight[8], "Tapered fit.weight[8] must reflect tapered fit.info[8]")
	}

	@Test
	fun actuatorRigClosedLoopPartialVsFullTorsoMask() {
		// End-to-end closed-loop ActuatorRig check: a partial-torso Result
		// (partialTorsoMask != 0) advances display applied[] via fastTarget[]
		// without moving causal onlineTarget[]/online[] or setting anchorMask[],
		// whereas a full-torso Result updates both display and causal online[].
		fun runClosedLoop(waistAmp: Double, expectPartial: Boolean) {
			val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = false)
			try {
				rig.seedConvergedStraps()
				rig.ampScale = 0.08
				rig.stepTicks(200)
				val ah = rig.actuator
				val out = window(waist = waistAmp, now = rig.timeNs)
				out.revision = rig.otpe.headingRevision
				if (expectPartial) {
					assertEquals(3, out.partialTorsoMask)
				} else {
					assertEquals(0, out.partialTorsoMask)
				}
				ah.array("online")[0] = 2.0
				ah.array("online")[1] = -1.0
				ah.array("onlineTarget")[0] = 2.0
				ah.array("onlineTarget")[1] = -1.0
				val accept = ah.javaClass.getDeclaredMethod("acceptFast", out.javaClass)
				accept.isAccessible = true
				accept.invoke(ah, out)

				val anchor = ah.field("anchorMask").get(ah) as BooleanArray
				assertTrue(anchor[2], "Room-anchored CHEST must always be a valid anchor")
				if (expectPartial) {
					assertFalse(anchor[0] || anchor[1], "Partial torso must not set anchorMask")
					assertEquals(2.0, ah.array("onlineTarget")[0], 0.0)
					assertEquals(-1.0, ah.array("onlineTarget")[1], 0.0)
					assertTrue(ah.array("fastTarget")[0] < -1.0, "Partial torso must command display fastTarget")
				} else {
					assertTrue(anchor[0] && anchor[1], "Full torso must set anchorMask")
					assertTrue(ah.array("onlineTarget")[0] < 2.0, "Full torso must update causal onlineTarget")
					assertTrue(ah.array("fastTarget")[0] < -1.0, "Full torso must command display fastTarget")
				}

				val startApplied0 = ah.getAppliedYawDeg(0)
				rig.stepTicks(400)
				val endApplied0 = ah.getAppliedYawDeg(0)
				val endOnline0 = ah.getOnlineAppliedYawDeg(0)
				val endOnline1 = ah.getOnlineAppliedYawDeg(1)
				assertTrue(endApplied0 < startApplied0 - 0.5, "Display applied[0] must slew toward -12 deg, got $endApplied0")
				if (expectPartial) {
					assertEquals(2.0, endOnline0, 0.0, "Partial torso must leave causal online[0] untouched")
					assertEquals(-1.0, endOnline1, 0.0, "Partial torso must leave causal online[1] untouched")
				} else {
					assertTrue(endOnline0 < 1.5, "Full torso must slew causal online[0] toward -12 deg, got $endOnline0")
				}
			} finally {
				rig.shutdown()
			}
		}

		runClosedLoop(waistAmp = 0.43, expectPartial = true)
		runClosedLoop(waistAmp = 0.75, expectPartial = false)
	}
}

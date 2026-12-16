package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Invariant: Stage2QuietObserver HMD yaw-rate input consumes deg/s (zero pull
 * under slow +-3 dpm rigid swivel + reversal) and HIP bias stopping from +5 dpm
 * to 0 dpm bounds wrong-way overshoot below 1.0 deg without polluting online[].
 * Tier 1 (parallel-safe, zero shared mutable state): independent 100 Hz hold
 * trajectories, <= 1 CPU core, < 128 MiB RAM, 0 GPU VRAM.
 */
class QuietMotionUnitsTest {
	private class Hold {
		val seated = SeatedLyingDriftEstimator()
		val ah = HeadingActuator(OnlineTrackerPositionEstimator(), YawGaugeLedger(), seated, null)
		fun field(name: String) = ah.javaClass.getDeclaredField(name).apply { isAccessible = true }
		val dtField = field("lastChipDtS")
		val deliver = ah.javaClass.declaredMethods.single { it.name.startsWith("stepStage2HoldDrift") }.apply { isAccessible = true }
		val applied = field("applied").get(ah) as DoubleArray
		val online = field("online").get(ah) as DoubleArray
		val fresh = field("fresh").get(ah) as BooleanArray
		val yaw = field("yaw").get(ah) as DoubleArray
		val up = field("up").get(ah) as DoubleArray
		val q = Array(4) { DoubleArray(9) }
		val acc = DoubleArray(9) { if (it == 2) 0.02 else 0.01 }
		val pred = DoubleArray(9)
		val prior = DoubleArray(9)
		val integrated = DoubleArray(9)
		var seed = 123456789L
		var maxPull = 0.0
		var maxPrior = 0.0

		init {
			ah.setSeatedDriftEnabledState(true)
			field("hasWaist").setBoolean(ah, true)
			field("inSeat").setBoolean(ah, true)
			fresh.fill(true)
		}

		fun move(tick: Int, swivelDpm: Double, biasDpm: Double) {
			val dt = 0.01
			val swivelDps = swivelDpm / 60.0
			for (k in 0..8) {
				seed = seed * 6364136223846793005L + 1442695040888963407L
				val noiseDps = ((seed ushr 33).toDouble() / (1L shl 31) - 0.5) * 0.03
				val driftDps = if (k == 0) biasDpm / 60.0 else 0.0
				integrated[k] += dt * (swivelDps + driftDps + noiseDps)
				yaw[k] = IkMath.wrapDeg(integrated[k])
				val y = yaw[k] * PI / 360.0
				val p = if (k == 2) 0.35 * sin(0.5 * PI * tick * dt) * PI / 360.0 else 0.0
				q[0][k] = cos(y) * sin(p)
				q[1][k] = sin(y) * cos(p)
				q[2][k] = -sin(y) * sin(p)
				q[3][k] = cos(y) * cos(p)
				up[k] = cos(2 * p)
			}
			seated.setHmdIntervalYawRate(swivelDps, true)
			pred.fill(0.0)
			prior.fill(0.0)
			seated.stepTick(dt, true, true, false, false, q[0], q[1], q[2], q[3], acc, fresh, yaw, up, applied, pred, 0, prior, 0)
			dtField.setDouble(ah, dt)
			deliver.invoke(ah, dt, 1_000_000_000L + tick * 10_000_000L, 0, 0, true)
			for (v in applied) maxPull = max(maxPull, abs(v))
			for (v in online) maxPrior = max(maxPrior, abs(v))
		}
	}

	@Test
	fun slowRigidSwivelAndReversal() {
		val h = Hold()
		for (tick in 1..60000) {
			h.move(tick, if (tick <= 30000) 3.0 else -3.0, 0.0)
			if (tick == 30000) println("rigid +3 dpm, 300s, max pull = ${h.maxPull} deg")
		}
		println("rigid +3 to -3 dpm, 600s, max pull = ${h.maxPull} deg, prior = ${h.maxPrior} deg")
		assertEquals(0.0, h.maxPrior, 0.0)
		assertEquals(0.0, h.maxPull, 1e-9)
	}

	@Test
	fun biasStops() {
		val h = Hold()
		var start = 0.0
		var overshoot = 0.0
		for (tick in 1..60000) {
			h.move(tick, 0.0, if (tick <= 30000) 5.0 else 0.0)
			if (tick == 30000) start = h.applied[0]
			if (tick > 30000) overshoot = max(overshoot, start - h.applied[0])
		}
		println("HIP bias +5 to 0.0 dpm at 300s, applied at change = $start deg, overshoot = $overshoot deg, at 600s = ${h.applied[0]} deg, prior = ${h.maxPrior} deg")
		assertTrue(start < 0.0)
		assertTrue(overshoot < 1.0, "Further wrong-way travel must stay below one degree")
		assertEquals(0.0, h.maxPrior, 0.0)
	}
}

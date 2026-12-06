package dev.slimevr.unit

import com.google.flatbuffers.FlatBufferBuilder
import dev.slimevr.config.TapDetectionConfig
import dev.slimevr.protocol.rpc.settings.createTapDetectionSettings
import dev.slimevr.reset.ResetTimerManager
import dev.slimevr.reset.resetTimer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import solarxr_protocol.rpc.TapDetectionSettings

/**
 * Invariant: TapDetectionConfig defaults to 2.0f yaw reset delay, explicit 0.0f yaw reset delay
 * survives FlatBuffers serialization without vtable omission (while restoring forceDefaults=false
 * for subsequent tables), and non-positive ResetTimer delays complete immediately without throwing.
 * Tier 1 (parallel-safe, <10 ms, 1 thread, <1 MB RAM).
 */
class TapDetectionSettingsWireRoundTripTest {

	@Test
	fun testDefaultYawResetDelayAndZeroWireRoundTrip() {
		val cfg = TapDetectionConfig()
		assertEquals(2.0f, cfg.yawResetDelay, 1e-6f, "Default yawResetDelay must be 2.0f")

		cfg.yawResetDelay = 0.0f
		val fbb = FlatBufferBuilder(256)
		val off = createTapDetectionSettings(fbb, cfg)
		fbb.finish(off)

		val wire = TapDetectionSettings.getRootAsTapDetectionSettings(fbb.dataBuffer())
		assertTrue(wire.hasYawResetDelay(), "Explicit 0.0f yawResetDelay must be present in FlatBuffers vtable")
		assertEquals(0.0f, wire.yawResetDelay(), 1e-6f, "Deserialized yawResetDelay must equal 0.0f")

		// Verify forceDefaults was restored to false so other RPC messages are unaffected
		val fbbAfter = fbb.apply { clear() }
		val rawOff = TapDetectionSettings.createTapDetectionSettings(
			fbbAfter,
			1.0f, true, 3,
			0.0f, true, 2,
			1.0f, true, 3,
			false, 1, 0, 0, 0,
		)
		fbbAfter.finish(rawOff)
		val rawWire = TapDetectionSettings.getRootAsTapDetectionSettings(fbbAfter.dataBuffer())
		assertFalse(rawWire.hasYawResetDelay(), "forceDefaults must be restored to false after createTapDetectionSettings")
	}

	@Test
	fun testResetTimerNonPositiveDelayCompletesImmediately() {
		val mgr = ResetTimerManager()
		try {
			var completed = 0
			resetTimer(mgr, 0L, onTick = {}, onComplete = { completed++ })
			resetTimer(mgr, -100L, onTick = {}, onComplete = { completed++ })
			assertEquals(2, completed, "Zero and negative delays must invoke onComplete immediately")
		} finally {
			mgr.cancelTimers()
			mgr.timer.cancel()
		}
	}
}

package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.cos
import kotlin.math.sin

/**
 * Tier 1. One core per independent test, under 32 MiB retained.
 * Both boards measure acceleration of the same moving knee. An injected
 * mounting rotation is about the IMU center, so its physical acceleration
 * is unchanged. An unrelated local world yaw rotates both sensor channels.
 */
class KneeAccelerationTest {
	private var simultaneous = false
	private val r = DoubleArray(81)
	private val a = DoubleArray(108)
	private val q = DoubleArray(9)
	private val lever = DoubleArray(3)
	private val prev = DoubleArray(6)
	private val mid = DoubleArray(6)
	private val next = DoubleArray(6)

	private fun board(t: Double, shin: Boolean) {
		val phase = 3.2 * t
		val pitch = if (shin) 10.0 * (1.0 - cos(phase + 0.91)) else 13.0 * (cos(phase) - 1.0)
		val h = IkDefaults.DEG_TO_RAD / 2.0
		// In the cadence case the two links have distinct horizontal
		// travel to identify both levers without a changing axial twist.
		val extra = if (simultaneous && shin) 9.0 * sin(5.7 * t) else 0.0
		val yaw = h * (22.0 * sin(1.7 * t) + 11.0 * cos(4.5 * t) + extra)
		val lean = (if (simultaneous) h / 2.0 else h) * (9.0 * cos(3.0 * t) + 6.0 * sin(4.2 * t) + 4.0 * cos(2.7 * t))
		val bend = -h * pitch
		val twist = if (shin && !simultaneous) h * (5.0 * sin(5.7 * t) + 3.0 * sin(6.9 * t)) else 0.0
		val u = Quaternion(cos(yaw).toFloat(), 0f, sin(yaw).toFloat(), 0f)
		val v = Quaternion(cos(lean).toFloat(), 0f, 0f, sin(lean).toFloat())
		val w = Quaternion(cos(bend).toFloat(), sin(bend).toFloat(), 0f, 0f)
		val rot = Quaternion(cos(twist).toFloat(), 0f, sin(twist).toFloat(), 0f)
		IkMath.quatToMat3((u * v * w * rot).unit(), q)
		for (axis in 0..2) {
			val j = 3 * axis
			lever[axis] = q[j] * 0.062 + q[j + 1] * (if (shin) 0.312 else -0.13) + q[j + 2] * 0.047
		}
	}

	private fun samples(i: Int, moved: Int, roll: Double, yaw: Boolean) {
		val t = i * 0.005
		for (k in 0..1) {
			val offset = k * 3
			val slot = 3 + 2 * k
			val start = 9 * slot
			val raw = 12 * slot
			board(t + 0.005, k == 1)
			lever.copyInto(next, offset)
			board(t, k == 1)
			val z = if ((k == moved && t >= 120) || (simultaneous && k == 0)) roll * IkDefaults.DEG_TO_RAD else 0.0
			for (axis in 0..2) {
				val j = 3 * axis
				r[start + j] = cos(z) * q[j] + sin(z) * q[j + 1]
				r[start + j + 1] = -sin(z) * q[j] + cos(z) * q[j + 1]
				r[start + j + 2] = q[j + 2]
				val joint = when (axis) {
					0 -> 1.7 * sin(5.7 * t)
					1 -> 2.1 * cos(7.1 * t)
					else -> 2.4 * sin(5.3 * t)
				}
				a[raw + axis] = if (i == 0) joint else joint - (next[offset + axis] + prev[offset + axis] - 2 * lever[axis]) * 40000
				mid[offset + axis] = lever[axis]
			}
			if (yaw) {
				val angle = 1.75 * sin((i / 1000 + k * 3) * 4.27)
				for (j in 0..2) rotate(r, start + j, 6, angle)
				rotate(a, raw, 2, angle)
			}
		}
		mid.copyInto(prev)
	}

	private fun rotate(x: DoubleArray, i: Int, stride: Int, angle: Double) {
		val h = x[i]
		val v = x[i + stride]
		x[i] = cos(angle) * h + sin(angle) * v
		x[i + stride] = cos(angle) * v - sin(angle) * h
	}

	private fun checkChange(link: Int, angle: Double, yaw: Boolean) {
		val cue = KneeAcceleration(0)
		var count = 0
		repeat(42000) { i ->
			samples(i, link, angle, yaw)
			cue.step(1_000_000_000L + i * 5_000_000L, r, a)
			if (cue.carrier != 0) {
				assertTrue(i >= 24000)
				assertEquals(link + 1, cue.carrier)
				assertTrue(cue.delta * angle * (if (link == 0) 1 else -1) > 0.0)
				count++
			}
		}
		assertTrue(count > 0)
		cue.clear()
		assertEquals(0, cue.carrier)
	}

	@Test
	fun identifiesThighMovement() = checkChange(0, 8.0, false)

	@Test
	fun identifiesShinAcrossIndependentBoutsOfRoomYaw() = checkChange(1, -8.0, true)

	@Test
	fun synchronizedSolvesRetainIndependentVotesButFreezeDeliveryOnLostAcceleration() {
		// At an exact 5 ms spacing the gravity and acceleration windows
		// start together. The former sees mixed placement history until
		// the latter can explain a second 8 degree shift on the shin.
		simultaneous = true
		val observer = LegRollObserver()
		var interrupted = 0
		var pausedAt = 0.0
		repeat(48000) { i ->
			samples(i, 1, 8.0, false)
			val prior = observer.shinDegrees(0)
			if (interrupted == 0 && prior < -0.5) {
				pausedAt = prior
				interrupted = 1
			}
			val gap = interrupted in 1..200
			observer.step(1_000_000_000L + i * 5_000_000L, r, 1, a, if (gap) 0 else 1)
			if (i == 23999) {
				assertTrue(observer.degrees(0) < -7.0)
				assertEquals(0.0, observer.shinDegrees(0))
			}
			if (gap) {
				assertEquals(pausedAt, observer.shinDegrees(0))
				interrupted++
			}
		}
		assertEquals(201, interrupted)
		assertTrue(observer.degrees(0) < -7.0)
		assertTrue(observer.shinDegrees(0) < -1.0)
	}

	@Test
	fun staleOrCorruptAccelerationCannotPublish() {
		val cue = KneeAcceleration(0)
		var seen = false
		repeat(44000) { i ->
			samples(i, 1, 8.0, false)
			val invalid = i >= 24000 && i % 1000 in 120..150
			val missing = i >= 24000 && i % 1000 in 10..110
			if (invalid) a[60] = Double.NaN
			cue.step(1_000_000_000L + i * 5_000_000L, r, if (missing) null else a)
			if (invalid || missing) {
				assertEquals(0, cue.carrier)
				assertEquals(0L, cue.time)
			} else if (cue.carrier != 0) {
				seen = true
			}
		}
		assertTrue(seen)
	}

	private fun exactSamples(i: Int, moved: Int, roll: Double, yaw: Boolean) {
		val t = i * 0.005
		for (k in 0..1) {
			val offset = k * 3
			val slot = 3 + 2 * k
			val start = 9 * slot
			val raw = 12 * slot
			board(t - 0.005, k == 1)
			lever.copyInto(prev, offset)
			board(t + 0.005, k == 1)
			lever.copyInto(next, offset)
			board(t, k == 1)
			val z = if ((k == moved && t >= 120) || (simultaneous && k == 0)) roll * IkDefaults.DEG_TO_RAD else 0.0
			for (axis in 0..2) {
				val j = 3 * axis
				r[start + j] = cos(z) * q[j] + sin(z) * q[j + 1]
				r[start + j + 1] = -sin(z) * q[j] + cos(z) * q[j + 1]
				r[start + j + 2] = q[j + 2]
				val joint = when (axis) {
					0 -> 1.7 * sin(5.7 * t)
					1 -> 2.1 * cos(7.1 * t)
					else -> 2.4 * sin(5.3 * t)
				}
				a[raw + axis] = joint - (next[offset + axis] + prev[offset + axis] - 2 * lever[axis]) * 40000
			}
			if (yaw) {
				val angle = 1.75 * sin((i / 1000 + k * 3) * 4.27)
				for (j in 0..2) rotate(r, start + j, 6, angle)
				rotate(a, raw, 2, angle)
			}
		}
	}

	/**
	 * Tier 1. Invariant: 100 Hz decimation (10 ms spacing) preserves shin-shift
	 * identification with zero false authority before t = 120 s. 1 core, <32 MiB.
	 */
	@Test
	fun identifiesShinAt100HzDecimation() {
		val cue = KneeAcceleration(0)
		var count = 0
		repeat(42000) { i ->
			if (i % 2 != 0) return@repeat
			exactSamples(i, 1, -8.0, true)
			cue.step(1_000_000_000L + i * 5_000_000L, r, a)
			if (cue.carrier != 0) {
				assertTrue(i >= 24000)
				assertEquals(2, cue.carrier)
				assertTrue(cue.delta * -8.0 * -1 > 0.0)
				count++
			}
		}
		assertTrue(count > 0, "Expected 100 Hz decimated shin detection")
	}

	/**
	 * Tier 1. Invariant: Jittery 50 Hz stream (18-26 ms uneven spacing simulating
	 * wireless BNO085 arrival jitter causing empty 20 ms bins) still identifies
	 * an injected -8 deg shin shift. 1 core, <32 MiB.
	 */
	@Test
	fun identifiesShinUnderJittery50Hz() {
		val cue = KneeAcceleration(0)
		var rng = 0x5EED_501DL
		var i = 0
		var count = 0
		while (i < 42000) {
			exactSamples(i, 1, -8.0, true)
			// Deterministic jitter in 18..26 ms using 5 ms sample grid plus +/-2 ms jitter
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val jitterNs = (((rng ushr 33) % 5L) - 2L) * 1_000_000L
			val now = 1_000_000_000L + i * 5_000_000L + jitterNs
			cue.step(now, r, a)
			if (cue.carrier != 0) {
				assertTrue(i >= 24000)
				assertEquals(2, cue.carrier)
				assertTrue(cue.delta * -8.0 * -1 > 0.0)
				count++
			}
			rng = rng * 6364136223846793005L + 1442695040888963407L
			// Advance 4 or 5 ticks (20 or 25 ms; with jitter spans 18..27 ms)
			i += if ((rng ushr 63) == 0L) 4 else 5
		}
		assertTrue(count > 0, "Expected jittery 50 Hz shin detection (empty 20 ms bins)")
	}

	/**
	 * Tier 1. Invariant: 15% random drops + short 2-3 packet bursts (<150 ms) on
	 * 50 Hz wireless stream still detect injected shin shift, while >150 ms real
	 * gaps interrupt cleanly without false positives. 1 core, <32 MiB.
	 */
	@Test
	fun identifiesShinUnder50HzPacketDropsAndResetsOnLargeGap() {
		// Part A: 15% random drop + periodic 2-packet (40-60 ms) bursts at 50 Hz
		val cue = KneeAcceleration(0)
		var rng = 0xD209_15A5L
		var i = 0
		var count = 0
		while (i < 42000) {
			exactSamples(i, 1, -8.0, true)
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val drop = ((rng ushr 33) % 100L) < 15L
			val burst = (i % 1000) in 200..211 // 2-3 dropped 50 Hz packets (<= 60 ms)
			if (!drop && !burst) {
				cue.step(1_000_000_000L + i * 5_000_000L, r, a)
				if (cue.carrier != 0) {
					assertTrue(i >= 24000)
					assertEquals(2, cue.carrier)
					assertTrue(cue.delta * -8.0 * -1 > 0.0)
					count++
				}
			}
			i += 4
		}
		assertTrue(count > 0, "Expected 50 Hz shin detection under 15% drops + short bursts")

		// Part B: 20% random drop on 200 Hz clean stream with no shift stays zero
		val quiet = KneeAcceleration(0)
		var qRng = 0x71E7_0001L
		repeat(42000) { idx ->
			exactSamples(idx, 1, 0.0, true)
			qRng = qRng * 6364136223846793005L + 1442695040888963407L
			if (((qRng ushr 33) % 100L) >= 20L) {
				quiet.step(1_000_000_000L + idx * 5_000_000L, r, a)
				assertEquals(0, quiet.carrier, "Unexpected false positive under 20% drops")
			}
		}

		// Part C: real >150 ms gap (220 ms) clears active carrier cleanly
		val gapped = KneeAcceleration(0)
		var gapTriggered = false
		repeat(42000) { idx ->
			exactSamples(idx, 1, -8.0, true)
			val isGap = idx in 32000..32044 // 220 ms gap (> 150 ms cap)
			if (isGap) return@repeat
			if (idx == 32045) {
				gapped.step(1_000_000_000L + idx * 5_000_000L, r, a)
				assertEquals(0, gapped.carrier, "Expected >150 ms gap to interrupt carrier")
				gapTriggered = true
			} else {
				gapped.step(1_000_000_000L + idx * 5_000_000L, r, a)
			}
		}
		assertTrue(gapTriggered)
	}

	/**
	 * Tier 1. Invariant: 200 Hz server ticks carrying ZOH-repeated 50 Hz packets
	 * (with 15% random drops and periodic 100 ms bursts exceeding hardPacketAgeMs)
	 * deduplicate repeated timestamps so the 50 Hz gap bridge still identifies an
	 * injected -8 deg shin shift. 1 core, <32 MiB.
	 */
	@Test
	fun identifiesShinAt200HzWith50HzZohRepeatsAnd100msBurstDrops() {
		val cue = KneeAcceleration(0)
		var rng = 0x2005_0100L
		var nextPacketIdx = 0
		var pktStamp = 0L
		var count = 0
		repeat(42000) { i ->
			val now = 1_000_000_000L + i * 5_000_000L
			val burst = (i % 2000) in 400..419 // 100 ms gap (between 80 ms and 150 ms)
			if (i >= nextPacketIdx && !burst) {
				rng = rng * 6364136223846793005L + 1442695040888963407L
				val drop = ((rng ushr 33) % 100L) < 15L
				if (!drop) {
					exactSamples(i, 1, -8.0, true)
					pktStamp = now
				}
				nextPacketIdx = i + 4 // 50 Hz arrival cadence
			}
			cue.step(now, r, a, thighStampNs = pktStamp, shinStampNs = pktStamp)
			if (cue.carrier != 0) {
				assertTrue(i >= 24000)
				assertEquals(2, cue.carrier)
				assertTrue(cue.delta * -8.0 * -1 > 0.0)
				count++
			}
		}
		assertTrue(count > 0, "Expected 200 Hz ZOH-deduped 50 Hz shin detection with 100 ms bursts")
	}
}

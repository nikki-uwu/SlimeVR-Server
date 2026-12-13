package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.BgSamples
import dev.slimevr.tracking.processor.ik.HAND_CARRIED
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/** Tier 1. One caller and at most two background rings, less than 16 MiB per test. */
class BackgroundSupportTest {
	@Test
	fun shortBurstsCannotImpersonateFilteredAccelerations() {
		BackgroundSequence().use { run ->
			val valid = BooleanArray(9) { true }
			repeat(1900) { i ->
				// Six-packet bursts are too short to filter, even though most polls are valid.
				valid[5] = i % 7 != 6
				assertTrue(run.push(healthy = valid))
			}
			val result = run.solve()
			assertEquals(0, result.obsState[5])
			assertEquals(0.0, result.minEigBg[4])
			assertTrue(result.minEigBg[5] > 12.0)
		}
	}

	@Test
	fun repeatedReceiptCanDriveTheFilterButIsNotNewEvidence() {
		BackgroundInput().use { source ->
			val samples = BgSamples()
			val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
			val a = DoubleArray(27)
			val p = doubleArrayOf(0.0, 1.65, 0.0)
			val hand = doubleArrayOf(0.35, 1.2, -0.3)
			val start = 1_000_000_000L
			for (i in 0..3) {
				val ns = start + i * 20_000_000L
				p[0] = 0.001 * i
				source.packet(ns, q, a, p, q, right = hand)
				if (i < 3) {
					BackgroundInput.mark(source.imu[5]!!, start)
					BackgroundInput.mark(source.hands[1], start)
				}
				source.bus.updateFromSkeleton(source.skeleton, ns)
				samples.ingest(source.skeleton, source.bus, ns, i * 0.02, source.skeleton.ikHeadingManager.onlineMounting)
			}
			val repeated = (1 shl 5) or (1 shl 11)
			assertEquals(repeated, samples.flags[2] and repeated)
			assertEquals(0, samples.measured[2].toInt() and repeated)
			assertEquals(repeated, samples.measured[3].toInt() and repeated)
			assertTrue(samples.measured[2].toInt() and (1 shl 6) != 0)
			assertEquals(0, samples.measured[0].toInt() and (HAND_CARRIED shl 1))
			assertEquals(HAND_CARRIED shl 1, samples.measured[1].toInt() and (HAND_CARRIED shl 1))
			assertEquals(0, samples.measured[3].toInt() and (HAND_CARRIED shl 1))
		}
	}

	@Test
	fun singleHeldHandPacketDoesNotRenewArmEvidenceAcrossWindowParity() {
		// Invariant: a single held optical hand packet carried across alternating even/odd
		// 25 Hz decimation phases keeps its physical receipt timestamp and cannot advance
		// armEvidenceSec by +20 ms to renew arm authority. Tier 1, single window (< 6 MiB).
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(11, 0)
			run.frame += 12000
			run.feed(2498, 3)
			val lastFreshNs = run.input.now
			val lastFreshTime = run.bg.getSimTimeSec(lastFreshNs)
			val lastLeft = run.rig.pLeftHand.copyOf()
			val lastRight = run.rig.pRightHand.copyOf()

			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			assertEquals(lastFreshTime, first.armEvidenceSec[0], 1e-9)
			assertEquals(lastFreshTime, first.armEvidenceSec[1], 1e-9)
			assertEquals(6_291_456L, BackgroundReferenceEstimator.MAX_ARENA_BYTES)
			assertTrue(run.bg.totalAllocatedBytes() <= BackgroundReferenceEstimator.MAX_ARENA_BYTES)

			// Push one adjacent odd-parity slot holding the exact same physical hand packet.
			// First solve advanced next.until past the initial 11-frame prefix, so the next
			// window starts on odd ring index 11 and samples odd slots including this held row.
			val heldNs = run.ns
			run.rig.sample(run.frame * 0.02, 0, 0)
			run.input.packet(heldNs, run.rig.qImu, run.rig.aWorld, run.rig.pHmd, run.rig.qHmd, lastLeft, lastRight)
			BackgroundInput.mark(run.input.hands[0], lastFreshNs)
			BackgroundInput.mark(run.input.hands[1], lastFreshNs)
			run.input.bus.updateFromSkeleton(run.input.skeleton, heldNs)
			assertTrue(run.bg.ingestFromSkeleton(run.input.skeleton, heldNs, true, false))
			run.frame++

			val second = run.solve()
			assertEquals(0, second.armCtrlActiveMask)
			assertFalse(second.armEvidenceSec[0].isFinite())
			assertFalse(second.armEvidenceSec[1].isFinite())
		}
	}

	@Test
	fun handReplacementMidSolveCannotReviveStaleArmAuthority() {
		// Invariant: replacing an optical hand tracker during an in-flight solve immediately
		// invalidates existing latest authority, rejects the pre-replacement commit, and
		// prevents pre-replacement arm priors from reviving on the next solve. Tier 1 (< 6 MiB).
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			val generation = first.solveEpoch

			run.feed(20, 3)
			val inFlight = bg.takeWindow(paced = false)!!
			inFlight.run()
			assertTrue(inFlight.result.valid)
			assertEquals(3, inFlight.result.armCtrlActiveMask)

			val replacement = Tracker(
				device = null,
				id = 99,
				name = "signal_99",
				trackerPosition = TrackerPosition.LEFT_HAND,
				hasRotation = true,
				hasPosition = true,
				hasAcceleration = false,
				isComputed = true,
				isHmd = false,
				allowReset = false,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				needReset = false
				setRotation(Quaternion.IDENTITY)
			}
			run.input.hands[0] = replacement
			run.input.skeleton.leftHandTracker = replacement
			assertTrue(run.push(3))

			assertTrue(bg.solveEpoch() > generation)
			assertFalse(bg.getLatestResult().valid)
			assertFalse(bg.commit(inFlight, run.input.now, System.nanoTime()))
			assertFalse(bg.getLatestResult().valid)

			run.feed(40, 3)
			val after = run.solve()
			assertEquals(0, after.armCtrlActiveMask and 1)
			assertEquals(0.0, after.armDiagPrec[0])
			assertFalse(after.armEvidenceSec[0].isFinite())
			assertEquals(2, after.armCtrlActiveMask and 2)
			assertTrue(after.armEvidenceSec[1] > first.armEvidenceSec[1])
		}
	}

	@Test
	fun chestSlipMidSolveCannotReviveStaleArmAuthority() {
		// Invariant: a chest slip starting during an in-flight solve immediately retires
		// existing latest authority, rejects the pre-slip commit, and keeps arms unobservable
		// across both sustained slip commits and immediate post-slip solves. Tier 1 (< 6 MiB).
		val slipField = OnlineMountingEstimator::class.java.getDeclaredField("slipActive").apply { isAccessible = true }
		BackgroundSequence().use { run ->
			val bg = run.bg
			val slipActive = slipField.get(run.input.skeleton.ikHeadingManager.onlineMounting) as BooleanArray
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			val generation = first.solveEpoch

			run.feed(20, 3)
			val inFlight = bg.takeWindow(paced = false)!!
			inFlight.run()
			assertTrue(inFlight.result.valid)
			assertEquals(3, inFlight.result.armCtrlActiveMask)

			slipActive[OnlineMountingEstimator.SLOT_CHEST] = true
			assertTrue(run.push(3))

			assertTrue(bg.solveEpoch() > generation)
			assertFalse(bg.getLatestResult().valid)
			assertFalse(bg.commit(inFlight, run.input.now, System.nanoTime()))
			assertFalse(bg.getLatestResult().valid)

			// Sustained chest slip: a solve started while slipping may still commit body state,
			// while arms remain strictly unobservable even as chestChanged advances mid-solve.
			run.feed(20, 3)
			val duringSlip = bg.takeWindow(paced = false)!!
			duringSlip.run()
			run.feed(5, 3)
			assertTrue(bg.commit(duringSlip, run.input.now, System.nanoTime()))
			assertTrue(bg.advanceReplayPublish(run.input.now))
			val publishedDuringSlip = bg.getLatestResult()
			assertTrue(publishedDuringSlip.valid)
			assertEquals(0, publishedDuringSlip.armCtrlActiveMask)
			assertFalse(publishedDuringSlip.armEvidenceSec[0].isFinite())
			assertFalse(publishedDuringSlip.armEvidenceSec[1].isFinite())

			slipActive[OnlineMountingEstimator.SLOT_CHEST] = false
			run.feed(40, 3)
			val after = run.solve()
			assertEquals(0, after.armCtrlActiveMask)
			assertEquals(0.0, after.armDiagPrec[0])
			assertEquals(0.0, after.armDiagPrec[1])
			assertFalse(after.armEvidenceSec[0].isFinite())
			assertFalse(after.armEvidenceSec[1].isFinite())
		}
	}
}

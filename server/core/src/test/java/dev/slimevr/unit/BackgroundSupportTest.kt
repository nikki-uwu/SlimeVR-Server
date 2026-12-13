package dev.slimevr.unit

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ArmBin
import dev.slimevr.tracking.processor.ik.ArmDistribution
import dev.slimevr.tracking.processor.ik.BackgroundArms
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.BgSamples
import dev.slimevr.tracking.processor.ik.BgWindow
import dev.slimevr.tracking.processor.ik.HAND_CARRIED
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Tier 1. One caller and at most two background rings, less than 16 MiB per test. */
class BackgroundSupportTest {
	companion object {
		private val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
		private val slipField = OnlineMountingEstimator::class.java.getDeclaredField("slipActive").apply { isAccessible = true }
		private val sidesField = BackgroundArms::class.java.getDeclaredField("sides").apply { isAccessible = true }
		private val pureOutField = BackgroundArms::class.java.getDeclaredField("pureOut").apply { isAccessible = true }
		private val fusedOutField = BackgroundArms::class.java.getDeclaredField("fusedOut").apply { isAccessible = true }
		private val supportedMethod = BackgroundArms::class.java.getDeclaredMethod("supported", ArmBin::class.java).apply { isAccessible = true }

		private fun arenaOf(bg: BackgroundReferenceEstimator): BgWindow = arenaField.get(bg) as BgWindow

		private fun replacementHand(id: Int, role: TrackerPosition) = Tracker(
			device = null,
			id = id,
			name = "signal_$id",
			trackerPosition = role,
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

		private fun sidePlaneWeights(arms: BackgroundArms, side: Int): DoubleArray {
			val sides = sidesField.get(arms) as Array<*>
			val item = sides[side]!!
			val size = item.javaClass.getDeclaredField("size").apply { isAccessible = true }.getInt(item)
			val bins = item.javaClass.getDeclaredField("bins").apply { isAccessible = true }.get(item) as Array<*>
			return DoubleArray(size) { m -> (bins[m] as ArmBin).planeWeight }
		}
	}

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
		// Invariant: replacing an optical hand tracker during an in-flight solve bumps only
		// that side's armEpoch, leaves published body and opposite-arm authority immutable,
		// commits body and the unaffected arm cleanly while stripping the replaced arm, and
		// prevents pre-replacement priors from reviving on the next solve. Tier 1 (< 6 MiB).
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			val generation = first.solveEpoch
			val leftEpoch = bg.getArmEpoch(0)
			val rightEpoch = bg.getArmEpoch(1)

			run.feed(20, 3)
			val inFlight = bg.takeWindow(paced = false)!!
			inFlight.run()
			assertTrue(inFlight.result.valid)
			assertEquals(3, inFlight.result.armCtrlActiveMask)

			val replacement = replacementHand(99, TrackerPosition.LEFT_HAND)
			run.input.hands[0] = replacement
			run.input.skeleton.leftHandTracker = replacement
			assertTrue(run.push(3))

			assertEquals(generation, bg.solveEpoch())
			assertEquals(leftEpoch + 1L, bg.getArmEpoch(0))
			assertEquals(rightEpoch, bg.getArmEpoch(1))
			assertTrue(bg.getLatestResult().valid)
			assertEquals(3, bg.getLatestResult().armCtrlActiveMask)
			assertEquals(leftEpoch, bg.getLatestResult().armEpoch[0])
			assertEquals(rightEpoch, bg.getLatestResult().armEpoch[1])

			assertTrue(bg.commit(inFlight, run.input.now, System.nanoTime()))
			assertTrue(bg.advanceReplayPublish(run.input.now))
			val committed = bg.getLatestResult()
			assertTrue(committed.valid)
			assertTrue(committed.obsState[2] > 0)
			assertEquals(2, committed.armCtrlActiveMask)
			assertEquals(0.0, committed.armDiagPrec[0])
			assertFalse(committed.armEvidenceSec[0].isFinite())
			assertEquals(leftEpoch + 1L, committed.armEpoch[0])
			assertTrue(committed.armDiagPrec[1] > 0.0)
			assertTrue(committed.armEvidenceSec[1] > first.armEvidenceSec[1])
			assertEquals(rightEpoch, committed.armEpoch[1])

			run.feed(40, 3)
			val after = run.solve()
			assertEquals(0, after.armCtrlActiveMask and 1)
			assertEquals(0.0, after.armDiagPrec[0])
			assertFalse(after.armEvidenceSec[0].isFinite())
			assertEquals(2, after.armCtrlActiveMask and 2)
			assertTrue(after.armEvidenceSec[1] > committed.armEvidenceSec[1])
		}
	}

	@Test
	fun chestSlipMidSolveCannotReviveStaleArmAuthority() {
		// Invariant: a chest slip starting during an in-flight solve bumps both arm epochs
		// without wiping body authority, commits body cleanly while clearing both arms, and
		// keeps arms unobservable across sustained slip and post-slip solves. Tier 1 (< 6 MiB).
		BackgroundSequence().use { run ->
			val bg = run.bg
			val slipActive = slipField.get(run.input.skeleton.ikHeadingManager.onlineMounting) as BooleanArray
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			val generation = first.solveEpoch
			val leftEpoch = bg.getArmEpoch(0)
			val rightEpoch = bg.getArmEpoch(1)

			run.feed(20, 3)
			val inFlight = bg.takeWindow(paced = false)!!
			inFlight.run()
			assertTrue(inFlight.result.valid)
			assertEquals(3, inFlight.result.armCtrlActiveMask)

			slipActive[OnlineMountingEstimator.SLOT_CHEST] = true
			assertTrue(run.push(3))

			assertEquals(generation, bg.solveEpoch())
			assertEquals(leftEpoch + 1L, bg.getArmEpoch(0))
			assertEquals(rightEpoch + 1L, bg.getArmEpoch(1))
			assertTrue(bg.getLatestResult().valid)
			assertEquals(leftEpoch, bg.getLatestResult().armEpoch[0])
			assertEquals(rightEpoch, bg.getLatestResult().armEpoch[1])

			assertTrue(bg.commit(inFlight, run.input.now, System.nanoTime()))
			assertTrue(bg.advanceReplayPublish(run.input.now))
			val committed = bg.getLatestResult()
			assertTrue(committed.valid)
			assertTrue(committed.obsState[2] > 0)
			assertEquals(0, committed.armCtrlActiveMask)
			assertEquals(0.0, committed.armDiagPrec[0])
			assertEquals(0.0, committed.armDiagPrec[1])
			assertFalse(committed.armEvidenceSec[0].isFinite())
			assertFalse(committed.armEvidenceSec[1].isFinite())
			assertEquals(leftEpoch + 1L, committed.armEpoch[0])
			assertEquals(rightEpoch + 1L, committed.armEpoch[1])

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
			assertTrue(publishedDuringSlip.obsState[2] > 0)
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

	/**
	 * Invariant: replacing only the Left hand bumps armEpochLeft without wiping published
	 * body/Right authority or bumping armEpochRight, clears only Left on delayed replay
	 * advanceReplayPublish while publishing body + Right, and performs a one-shot ArmPrior
	 * retirement (retiredSeq) so solve 2 preserves the newly learned post-replacement prior
	 * even while retired[10] > start.
	 * Tier 1 (parallel-safe, 1 thread, single BgRef window < 6 MiB).
	 */
	@Test
	fun testSingleHandReplacementClearsPriorOnceAndPreservesBodyAndOtherArm() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			assertTrue(first.obsState[2] > 0)
			assertEquals(0L, bg.getArmEpoch(0))
			assertEquals(0L, bg.getArmEpoch(1))

			// Queue a delayed replay publication before replacing only the Left hand.
			run.feed(50, 3)
			val queuedAtNs = run.input.now
			assertTrue(bg.solveWindowSyncForReplay(queuedAtNs, 0.5))

			val replacement = replacementHand(101, TrackerPosition.LEFT_HAND)
			run.input.hands[0] = replacement
			run.input.skeleton.leftHandTracker = replacement
			assertTrue(run.push(3))

			// Global epoch and published latest remain intact; only Left armEpoch bumped.
			assertEquals(first.solveEpoch, bg.solveEpoch())
			assertEquals(1L, bg.getArmEpoch(0))
			assertEquals(0L, bg.getArmEpoch(1))
			assertTrue(bg.getLatestResult() === first)
			assertTrue(first.valid && first.obsState[2] > 0)
			assertEquals(3, first.armCtrlActiveMask)
			assertEquals(0L, first.armEpoch[0])
			assertEquals(0L, first.armEpoch[1])

			// Delayed publish clears only Left while publishing body and Right cleanly.
			assertTrue(bg.advanceReplayPublish(queuedAtNs + 500_000_000L))
			val delayed = bg.getLatestResult()
			assertTrue(delayed.valid && delayed.obsState[2] > 0)
			assertEquals(2, delayed.armCtrlActiveMask)
			assertEquals(0.0, delayed.armDiagPrec[0])
			assertFalse(delayed.armEvidenceSec[0].isFinite())
			assertEquals(1L, delayed.armEpoch[0])
			assertTrue(delayed.armDiagPrec[1] > 0.0)
			assertTrue(delayed.armEvidenceSec[1] > first.armEvidenceSec[1])
			assertEquals(0L, delayed.armEpoch[1])

			// Solve 1 post-replacement learns a fresh Left prior while retired[10] > start.
			run.feed(2400, 3)
			val postReplace1 = run.solve()
			assertEquals(3, postReplace1.armCtrlActiveMask)
			assertEquals(1L, postReplace1.armEpoch[0])
			val arena = arenaOf(bg)
			val retiredLeftSeq = arena.ring.retired[10]
			assertTrue(arena.start < retiredLeftSeq)
			val learnedLeftRadius = arena.prior.arms[0].radius
			val learnedLeftEvidence = arena.prior.arms[0].lastEvidence
			assertTrue(learnedLeftRadius > 0.0 && learnedLeftEvidence.isFinite())
			assertEquals(retiredLeftSeq, arena.prior.arms[0].retiredSeq)

			// Solve 2 with Left hand absent while retired[10] > start MUST NOT wipe the
			// newly learned Left prior or re-publish stale Left evidence.
			run.feed(40, 2)
			val postReplace2 = run.solve()
			assertTrue(arena.start < arena.ring.retired[10])
			assertEquals(0, postReplace2.armCtrlActiveMask and 1)
			assertEquals(2, postReplace2.armCtrlActiveMask and 2)
			assertEquals(learnedLeftRadius, arena.prior.arms[0].radius, 0.0)
			assertEquals(learnedLeftEvidence, arena.prior.arms[0].lastEvidence, 0.0)
			assertEquals(retiredLeftSeq, arena.prior.arms[0].retiredSeq)
		}
	}

	/**
	 * Invariant: triggering 8 yaw resets (9 spans, dropPrior = true) after an online chest
	 * slip preserves BgHistory.shoulderSince and prevents arms from publishing pre-slip samples.
	 * Tier 1 (parallel-safe, 1 thread, single BgRef window < 6 MiB).
	 */
	@Test
	fun testNineSpanTruncationPreservesChestSlipCutoff() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			val slipActive = slipField.get(run.input.skeleton.ikHeadingManager.onlineMounting) as BooleanArray
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0

			// Span 0 (oldest, truncated once 9 spans exist) + Span 1 (strong pre-slip arm data).
			run.feed(100, 3)
			bg.onYawReset()
			run.feed(2400, 3)
			val beforeSlip = run.solve()
			assertEquals(3, beforeSlip.armCtrlActiveMask)

			// Trigger online chest slip at the end of Span 1.
			slipActive[OnlineMountingEstimator.SLOT_CHEST] = true
			run.feed(5, 3)
			val slipTime = bg.getSimTimeSec(run.input.now)
			slipActive[OnlineMountingEstimator.SLOT_CHEST] = false

			// Seven more yaw resets create 9 total spans inside the 300 s window (dropPrior = true).
			repeat(7) {
				bg.onYawReset()
				run.feed(40, 0)
			}
			val afterNineSpans = run.solve()
			val arena = arenaOf(bg)
			assertTrue(afterNineSpans.valid && afterNineSpans.obsState[2] > 0)
			assertEquals(8, arena.spans)
			assertEquals(slipTime, arena.prior.shoulderSince, 1e-6)
			assertEquals(0, afterNineSpans.armCtrlActiveMask)
			assertEquals(0.0, afterNineSpans.armDiagPrec[0])
			assertEquals(0.0, afterNineSpans.armDiagPrec[1])
			assertFalse(afterNineSpans.armEvidenceSec[0].isFinite())
			assertFalse(afterNineSpans.armEvidenceSec[1].isFinite())
		}
	}

	/**
	 * Invariant: when 9-span truncation (dropPrior = true) retains an interior non-yaw reset
	 * (head > 0 in BackgroundArms.prepare()), restoring arms[side].gauge alongside lastEvidence
	 * prevents prepare() from wiping lastEvidence and re-publishing stale pre-truncation arm
	 * evidence, while truncated distance/combined/twist priors remain cleared.
	 * Tier 1 (parallel-safe, 1 thread, single BgRef window < 6 MiB).
	 */
	@Test
	fun testNineSpanTruncationWithHeadResetPreservesArmGaugeAndLastEvidence() {
		BackgroundSequence().use { run ->
			val bg = run.bg
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0

			// Span 0 (truncated at 9 spans), Span 1 (yaw), Span 2 (yaw across >0.15 s gap -> part.yaw = false -> head = 1 > 0 after dropPrior).
			run.feed(100, 0)
			bg.onYawReset()
			run.feed(60, 0)
			run.frame += 50
			bg.onYawReset()
			run.feed(2400, 3)

			val first = run.solve()
			assertEquals(3, first.armCtrlActiveMask)
			val arena = arenaOf(bg)
			val headGauge0 = arena.prior.arms[0].gauge
			val headGauge1 = arena.prior.arms[1].gauge
			val lastEv0 = arena.prior.arms[0].lastEvidence
			val lastEv1 = arena.prior.arms[1].lastEvidence
			assertTrue(headGauge0 >= 0 && headGauge0 == headGauge1)
			assertTrue(lastEv0.isFinite() && lastEv1.isFinite())

			// Six more yaw resets create 9 total spans (dropPrior = true); surviving spans are 1..8 with head = 1.
			repeat(6) {
				bg.onYawReset()
				run.feed(40, 0)
			}
			val afterNine = run.solve()
			assertTrue(afterNine.valid && afterNine.obsState[2] > 0)
			assertEquals(8, arena.spans)
			assertEquals(0, afterNine.armCtrlActiveMask, "Stale arm evidence must not re-publish after dropPrior with head > 0")
			assertFalse(afterNine.armEvidenceSec[0].isFinite())
			assertFalse(afterNine.armEvidenceSec[1].isFinite())
			assertEquals(headGauge0, arena.prior.arms[0].gauge)
			assertEquals(headGauge1, arena.prior.arms[1].gauge)
			assertEquals(lastEv0, arena.prior.arms[0].lastEvidence, 0.0)
			assertEquals(lastEv1, arena.prior.arms[1].lastEvidence, 0.0)
			assertEquals(-1, arena.prior.arms[0].distance.gauge)
			assertEquals(-1, arena.prior.arms[0].combined.gauge)
			assertTrue(arena.prior.arms[0].twist.isNaN())
		}
	}

	/**
	 * Invariant: a cold (anchored == 0, twist == NaN) arm solve rejected by weakTurn/mirage/guard.hold
	 * rolls back calibration state so unverified twist never leaks into ArmPrior, while a valid
	 * non-collinear cold solve with sigma <= 8.0 deg calibrates finite twist and engages plane(),
	 * keeping the 8.0 deg Ch2 calibration sigma floor strictly intact.
	 * Tier 1 (parallel-safe, 1 thread, single BgRef window < 6 MiB).
	 */
	@Test
	fun testColdArmSolveDoesNotSelfReinforceElbowPlaneBeforeGuards() {
		val upper = 0.28
		val forearm = 0.265
		val radius = 0.36
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.08f,
			SkeletonConfigOffsets.NECK to 0.145f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
			SkeletonConfigOffsets.UPPER_ARM to upper.toFloat(),
			SkeletonConfigOffsets.LOWER_ARM to forearm.toFloat(),
		)

		fun feedBentAbductedArm(
			run: BackgroundSequence,
			yawDeg: Double,
			varyAzimuth: Boolean,
			frames: Int,
		) {
			val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
			val a = DoubleArray(27)
			val head = doubleArrayOf(0.0, 1.70, 0.0)
			val right = DoubleArray(3)
			val rTrue = DoubleArray(9)
			repeat(frames) {
				val t = run.frame * 0.02
				val w = 2 * PI * 0.68
				head[0] = 0.07 * sin(w * t)
				head[2] = 0.07 * cos(w * t)
				for (k in 0..6) {
					a[k * 3] = -w * w * head[0]
					a[k * 3 + 2] = -w * w * head[2]
				}
				val trueYaw: Double
				val pitchRad: Double
				val rollRad: Double
				val latMod: Double
				if (varyAzimuth) {
					trueYaw = 0.35 * sin(2 * PI * 0.23 * t)
					pitchRad = Math.toRadians(-28.0)
					rollRad = Math.toRadians(-32.0 * cos(2 * PI * 0.31 * t))
					latMod = 0.0
				} else {
					trueYaw = 0.0
					pitchRad = Math.toRadians(-12.0 * sin(2 * PI * 0.29 * t))
					rollRad = Math.toRadians(-40.0)
					latMod = 0.15 * cos(2 * PI * 0.29 * t)
				}
				val measYaw = trueYaw + Math.toRadians(yawDeg)

				// Compose Ry(yaw) * Rx(pitch) * Rz(roll) so tilt stays in [28, 42] deg (< 45 deg)
				// and the bent elbow (~90 deg forward along local -Z) excites Ch2 strongly.
				val qx = Quaternion(cos(pitchRad / 2.0).toFloat(), sin(pitchRad / 2.0).toFloat(), 0f, 0f)
				val qz = Quaternion(cos(rollRad / 2.0).toFloat(), 0f, 0f, sin(rollRad / 2.0).toFloat())
				val qxz = qx * qz
				val qMeas = Quaternion(cos(measYaw / 2.0).toFloat(), 0f, sin(measYaw / 2.0).toFloat(), 0f) * qxz
				val qTrue = Quaternion(cos(trueYaw / 2.0).toFloat(), 0f, sin(trueYaw / 2.0).toFloat(), 0f) * qxz
				q[32] = qMeas.x.toDouble()
				q[33] = qMeas.y.toDouble()
				q[34] = qMeas.z.toDouble()
				q[35] = qMeas.w.toDouble()

				IkMath.quatToMat3(
					qTrue.x.toDouble(),
					qTrue.y.toDouble(),
					qTrue.z.toDouble(),
					qTrue.w.toDouble(),
					rTrue,
				)
				val jx = rTrue[0]
				val jy = rTrue[3]
				val jz = rTrue[6]
				val ux = rTrue[1]
				val uy = rTrue[4]
				val uz = rTrue[7]
				val fx = -rTrue[2]
				val fy = -rTrue[5]
				val fz = -rTrue[8]
				val bendMod = 0.25 * sin(2 * PI * 0.41 * t)
				val cB = cos(bendMod)
				val sB = sin(bendMod)
				val cL = cos(latMod)
				val sL = sin(latMod)
				val shX = head[0] + 0.175
				val shY = head[1] - 0.145 - 0.08
				val shZ = head[2] + 0.08
				right[0] = shX - upper * ux + radius * (cL * (cB * fx + sB * ux) + sL * jx)
				right[1] = shY - upper * uy + radius * (cL * (cB * fy + sB * uy) + sL * jy)
				right[2] = shZ - upper * uz + radius * (cL * (cB * fz + sB * uz) + sL * jz)
				assertTrue(run.input.send(run.bg, run.ns, q, a, head, q, right = right))
				run.frame++
			}
		}

		// Case 1: Cold weak turn (yaw = 5.5 deg, raw Ch1 sigma < 8 deg but same-sign slope -> weakTurn = true).
		// Disjoint calibration excludes raised poses, weakTurn rejects the solve, and rollback keeps prior twist NaN.
		val bgColdReject = BackgroundReferenceEstimator(startBackgroundWorker = false)
		BackgroundSequence(BackgroundInput(left = false, offsets = offsets), bgColdReject).use { run ->
			bgColdReject.setBoneOffsetsFromSkeleton(run.input.skeleton)
			bgColdReject.setAppliedArmState(0.0, 0.0, false, false)
			feedBentAbductedArm(run, yawDeg = 5.5, varyAzimuth = false, frames = 6400)
			val result = run.solve()
			assertTrue(result.obsState[2] > 0)
			assertEquals(0, result.armCtrlActiveMask and 2)
			val arena = arenaOf(bgColdReject)
			val planes = sidePlaneWeights(arena.arms, 1)
			assertTrue(planes.isNotEmpty() && planes.all { it == 0.0 })
			assertTrue(arena.prior.arms[1].twist.isNaN())
			assertEquals(0.0, arena.prior.arms[1].support)
			assertFalse(arena.prior.arms[1].calibrationTime.isFinite())
		}

		// Case 2: Cold valid non-collinear rescue (yaw = 24 deg, raised sigma <= 8 deg -> calibrates twist
		// and bridges Ch1 -> Ch2 plane), while keeping the 8.0 deg calibration sigma floor strictly intact.
		val bgColdAccept = BackgroundReferenceEstimator(startBackgroundWorker = false)
		BackgroundSequence(BackgroundInput(left = false, offsets = offsets), bgColdAccept).use { run ->
			bgColdAccept.setBoneOffsetsFromSkeleton(run.input.skeleton)
			bgColdAccept.setAppliedArmState(0.0, 0.0, false, false)
			feedBentAbductedArm(run, yawDeg = 24.0, varyAzimuth = true, frames = 6400)
			val coldResult = run.solve()
			assertEquals(2, coldResult.armCtrlActiveMask and 2)
			val arena = arenaOf(bgColdAccept)
			val coldPlanes = sidePlaneWeights(arena.arms, 1)
			assertTrue(coldPlanes.any { it > 0.0 })
			assertTrue(arena.prior.arms[1].twist.isFinite())

			val probe = ArmBin().apply {
				time = coldResult.tPubSec
				swap = false
				local = 0.95
				margin = 5.0
				sigma = 8.0
			}
			assertTrue(supportedMethod.invoke(arena.arms, probe) as Boolean)
			probe.sigma = 8.01
			assertFalse(supportedMethod.invoke(arena.arms, probe) as Boolean)
		}

		// Case 3: Cold solve calibrates twist and runs plane() (planes > 0, exiting fusedOut != pureOut),
		// then gets rejected before publication. Rollback must restore BOTH (twist, support, calibrationTime)
		// AND history.combined from pureOut so rolled-back plane() scores never leak into ArmPrior.combined.
		val bgColdRollback = BackgroundReferenceEstimator(startBackgroundWorker = false)
		BackgroundSequence(BackgroundInput(left = false, offsets = offsets), bgColdRollback).use { run ->
			bgColdRollback.setBoneOffsetsFromSkeleton(run.input.skeleton)
			bgColdRollback.setAppliedArmState(0.0, 0.0, false, false)
			// 310 s of Case 2 motion: exits past the 300 s window (w.exit = 40 s) so both pureOut and
			// fusedOut are populated with plane() active before deterministic cold rejection.
			feedBentAbductedArm(run, yawDeg = 24.0, varyAzimuth = true, frames = 15500)
			val arena = arenaOf(bgColdRollback)
			arena.prior.arms[1].lastEvidence = 1_000.0

			val rbResult = run.solve()
			assertTrue(rbResult.obsState[2] > 0)
			assertEquals(0, rbResult.armCtrlActiveMask and 2)
			val rbPlanes = sidePlaneWeights(arena.arms, 1)
			assertTrue(rbPlanes.any { it > 0.0 }, "Expected plane() to engage before cold rollback")
			val pureOut = pureOutField.get(arena.arms) as ArmDistribution
			val fusedOut = fusedOutField.get(arena.arms) as ArmDistribution
			assertTrue(pureOut.gauge >= 0, "Expected exiting pureOut distribution")
			assertTrue(fusedOut.gauge >= 0, "Expected exiting fusedOut distribution")
			assertFalse(fusedOut.same(pureOut), "Expected fusedOut to differ from pureOut when plane() ran")
			assertTrue(arena.prior.arms[1].twist.isNaN())
			assertEquals(0.0, arena.prior.arms[1].support)
			assertFalse(arena.prior.arms[1].calibrationTime.isFinite())
			assertTrue(
				arena.prior.arms[1].combined.same(pureOut),
				"Cold rollback must restore history.combined from pureOut rather than leaking fusedOut",
			)
		}
	}
}

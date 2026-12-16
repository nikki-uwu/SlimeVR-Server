package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Invariant: standing carry-to-HOLD handoff, confirmation (including when
 * standing slewing reaches or passes firstObservation[k]), gaze/dropout/reset
 * gating, and bounded seated delivery never pollute online[] or
 * holdDriftDeliveredDeg[].
 * Tier 1 (parallel-safe, zero shared mutable state): one independent
 * ActuatorRig per case, <= 1 CPU core, < 256 MiB RAM, 0 GPU VRAM.
 */
class CarryTransitionTest {
	private fun HeadingActuator.read(name: String): DoubleArray = javaClass.getDeclaredField(name).apply { isAccessible = true }.get(this) as DoubleArray

	private fun walkToSeat(gaze: Double, waist: Boolean, seatedGlance: Boolean = false) {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = waist, hasArms = false, attachBg = true)
		val ah = rig.actuator
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			rig.publishSyntheticBg(DoubleArray(7) { if (it <= 2) 12.0 else 0.0 })
			rig.stepTicks(100)
			assertTrue(ah.getBgSolvesApplied() > 0, "Require a real fusion event")
			assertTrue(ah.read("carrySign")[2] > 0, "Require a pending CHEST goal")
			rig.ampScale = 0.0
			rig.hmdYawDeg = if (seatedGlance) 0.0 else gaze
			rig.stepTicks(20)
			if (gaze > 0.0 && !seatedGlance) assertTrue(ah.isSidewaysGaze())
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(400)
			assertTrue(ah.isInSeatedMode())
			if (seatedGlance) {
				rig.hmdYawDeg = gaze
				rig.stepTicks(2)
			}
			val start = ah.read("applied").copyOf()
			val ledger = ah.read("holdDriftDeliveredDeg").copyOf()
			val goal = ah.read("carryGoal").copyOf()
			val prior = ah.read("online").copyOf()
			rig.stepTicks(400)
			val end = ah.read("applied")
			val delta = end[2] - start[2]
			println("after=$seatedGlance waist=$waist gaze=$gaze sideways=${ah.isSidewaysGaze()} start=${start[2]} goal=${goal[2]} end=${end[2]} delta=$delta")
			for (k in 0..6) {
				assertEquals(ledger[k], ah.read("holdDriftDeliveredDeg")[k], 0.0)
				assertEquals(prior[k], ah.read("online")[k], 0.0)
				if (k > 2) assertEquals(start[k], end[k], 0.0)
			}
			if (gaze > 0.0) {
				assertEquals(0.0, delta, 1e-10, "No CHEST completion under a sustained sideways glance")
				assertTrue(end[0] > start[0], "A head turn alone must not spend or clear HIP evidence")
				rig.hmdYawDeg = 0.0
				val beforeReturn = end[2]
				rig.stepTicks(400)
				assertEquals(beforeReturn, ah.read("applied")[2], 0.0, "Looking forward cannot revive the old CHEST goal")
			} else {
				assertTrue(delta > 0.0 && delta <= 0.30000001 && end[2] <= goal[2])
				if (!waist) assertEquals(end[0], end[1], 0.0)
			}
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun seatedCompletionSixTrackers() = walkToSeat(0.0, false)

	@Test
	fun seatedCompletionSevenTrackers() = walkToSeat(0.0, true)

	@Test
	fun glanceBeforeSittingSuppressesChest() = walkToSeat(45.0, true)

	@Test
	fun glanceWhileSeatedSuppressesChest() = walkToSeat(45.0, true, true)

	private fun withGoal(body: (HeadingActuatorTest.ActuatorRig) -> Unit) {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			rig.publishSyntheticBg(DoubleArray(7) { if (it <= 2) 12.0 else 0.0 })
			rig.stepTicks(100)
			assertTrue(rig.actuator.read("carrySign").take(3).all { it == 1.0 })
			body(rig)
		} finally {
			rig.shutdown()
		}
	}

	private fun dropSlot(duringSeat: Boolean, ticks: Int = 200) = withGoal { rig ->
		val ah = rig.actuator
		rig.ampScale = 0.0
		if (duringSeat) {
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(400)
		}
		// Stop packet generation without removing the tracker from the skeleton.
		val tracker = rig.bodyTrackers[0]!!
		rig.bodyTrackers[0] = null
		var prior = ""
		var chestDuringFalseSeat = 0.0
		val ages = ah.javaClass.getDeclaredField("carryNs").apply { isAccessible = true }.get(ah) as LongArray
		val receipt = ages[0]
		var spendWhileMissing = 0.0
		var falseSeat = false
		fun trace(note: String) {
			val current = "mask=${rig.bus.orientationFreshMask} seat=${ah.isInSeatedMode()} pose=${rig.posture.uprightAhr} signs=${ah.read("carrySign").take(3)}"
			if (current != prior) println("Drop test during=$duringSeat ticks=$ticks $note $current")
			prior = current
		}
		repeat(ticks) {
			val before = ah.read("applied")[2]
			val hipBefore = ah.read("applied")[0]
			rig.stepTicks(1)
			if (rig.bus.orientationFreshMask and 1 == 0) {
				spendWhileMissing += kotlin.math.abs(ah.read("applied")[0] - hipBefore)
				assertTrue(ages[0] <= receipt, "No fresh receipt while the tracker is missing")
			}
			if (!duringSeat && ah.isInSeatedMode()) chestDuringFalseSeat += ah.read("applied")[2] - before
			trace("drop$it")
			falseSeat = falseSeat || (!duringSeat && ah.isInSeatedMode())
		}
		assertTrue(rig.bus.orientationFreshMask and 1 == 0)
		val stale = ah.read("carrySign")[0]
		rig.bodyTrackers[0] = tracker
		repeat(100) {
			rig.stepTicks(1)
			trace("recover$it")
		}
		rig.hmdYOffsetM = -0.55
		rig.stepTicks(400)
		assertTrue(ah.isInSeatedMode())
		val start = ah.read("applied").copyOf()
		rig.stepTicks(400)
		val hip = ah.read("applied")[0] - start[0]
		val chest = ah.read("applied")[2] - start[2]
		println("HIP dropout inSeat=$duringSeat stale=$stale falseSeat=$falseSeat duringFalseSeatChest=$chestDuringFalseSeat invalidHip=$spendWhileMissing receiptDiff=${ages[0] - receipt} after recovery HIP=$hip CHEST=$chest")
		assertEquals(0.0, spendWhileMissing, 1e-10)
		assertTrue(ages[0] <= receipt, "Recovering a slot must not refresh old evidence")
		if (duringSeat || falseSeat) {
			assertEquals(0.0, hip, 1e-10, "Dropped while in HOLD or exited HOLD")
		} else {
			// A brief upright interruption retains the original date and goal.
			assertTrue(hip > 0.0 && hip <= 0.30000001)
			assertEquals(receipt, ages[0])
		}
		if (falseSeat) {
			// A long HIP outage can itself trigger the legacy posture detector.
			// Packet recovery exits the synthetic HOLD and retires all goals.
			assertEquals(0.0, chestDuringFalseSeat, 1e-10, "Losing HIP packets must not count as sitting down")
			assertEquals(0.0, chest, 1e-10, "Exiting HOLD must retire any commands")
		} else {
			assertTrue(chest > 0.0, "Independent healthy chest must retain a real destination")
		}
	}

	@Test
	fun hipRfLossBeforeSitting() = dropSlot(false)

	@Test
	fun hipRfLossWhileSeated() = dropSlot(true)

	@Test
	fun hipBriefRfLossBeforeSitting() = dropSlot(false, 40)

	@Test
	fun repeatedPublicationCannotRefreshAge() = withGoal { rig ->
		val ah = rig.actuator
		val ages = ah.javaClass.getDeclaredField("carryNs").apply { isAccessible = true }.get(ah) as LongArray
		val first = ages[0]
		rig.stepTicks(300)
		assertEquals(first, ages[0])
		rig.ampScale = 0.0
		rig.stepTicks(4200)
		assertEquals(0.0, ah.read("carrySign")[0], 0.0)
	}

	@Test
	fun opposingBackgroundCancels() = withGoal { rig ->
		val ah = rig.actuator
		rig.publishSyntheticBg(DoubleArray(7) { if (it <= 2) -12.0 else 0.0 })
		rig.stepTicks(100)
		println("opposing BG goal sign HIP=${ah.read("carrySign")[0]} applied=${ah.read("applied")[0]}")
		assertTrue(ah.read("carrySign")[0] <= 0.0)
	}

	private fun reset(f: (HeadingActuator) -> Unit) = withGoal { rig ->
		f(rig.actuator)
		assertTrue(rig.actuator.read("carrySign").all { it == 0.0 })
	}

	@Test
	fun pauseClears() = reset { it.onPauseTrackingChanged(true) }

	@Test
	fun fullClears() = reset { it.onFullReset() }

	@Test
	fun yawClears() = reset { it.onYawReset() }

	@Test
	fun mountingClears() = reset { it.onMountingReset(false) }

	@Test
	fun hmdStabilizationClears() = reset { it.onHmdStabilizing(true) }

	@Test
	fun recenterClears() = reset { it.onHmdRecenterShift() }

	@Test
	fun clearBgClears() = reset { it.clearBackgroundDelta() }

	@Test
	fun disableServerClears() = reset { it.setEnabledState(false) }

	@Test
	fun disableClears() = reset { it.setSeatedDriftEnabledState(false) }

	@Test
	fun calibrationClears() = reset { it.setPausedForCalibrationState(true) }

	@Test
	fun sensorRebindClears() = reset { it.onSensorBindingsChanged(1) }

	@Test
	fun signedDestinationIsFiniteAndDoesNotWindUp() = withGoal { rig ->
		val ah = rig.actuator
		val goal = ah.read("carryGoal")[0]
		rig.ampScale = 0.0
		rig.hmdYOffsetM = -0.55
		rig.stepTicks(400)
		assertTrue(ah.isInSeatedMode())
		val start = ah.read("applied")[0]
		val applied = ah.read("applied")
		var last = start
		repeat(20000) {
			rig.stepTicks(1)
			assertTrue(applied[0] >= last && applied[0] <= goal + 1e-9)
			assertTrue(applied[0] - last <= 0.00075001)
			last = applied[0]
		}
		println("HIP finite goal start=$start goal=$goal 100s=$last")
		assertTrue(last > start)
		assertEquals(0.0, ah.read("holdDriftDeliveredDeg")[0], 0.0)
		assertEquals(0.0, ah.read("online")[0], 0.0)
	}

	@Test
	fun oldSolveAcrossYawResetIsNeverEligible() = withGoal { rig ->
		val ah = rig.actuator
		val old = rig.publication!!
		ah.onYawReset()
		rig.stepTicks(500)
		assertTrue(ah.currentRc != old.rc)
		assertTrue(ah.read("carrySign").all { it == 0.0 })
		rig.ampScale = 0.0
		rig.hmdYOffsetM = -0.55
		rig.stepTicks(800)
		assertTrue(ah.isInSeatedMode())
		for (k in 0..6) assertEquals(0.0, ah.read("applied")[k], 1e-10)
	}

	@Test
	fun stoppedAndResumedLocomotionRetiresOldDestination() = withGoal { rig ->
		val ah = rig.actuator
		rig.ampScale = 0.0
		rig.hmdYOffsetM = -0.55
		rig.stepTicks(400)
		assertTrue(ah.isInSeatedMode())
		assertTrue(ah.read("carrySign")[0] != 0.0)
		rig.hmdYOffsetM = 0.0
		rig.ampScale = 0.08
		rig.stepTicks(1600)
		assertTrue(!ah.isInSeatedMode())
		assertTrue(ah.read("carrySign").all { it == 0.0 })
	}

	@Test
	fun hmdRfLossRetiresAll() = withGoal { rig ->
		// Ingest the skeleton without any fresh HMD packets, beyond the age bound.
		repeat(100) {
			rig.timeNs += 5_000_000L
			rig.bus.updateFromSkeleton(rig.skeleton, rig.timeNs)
			rig.posture.updateFromSkeleton(rig.skeleton, rig.timeNs, rig.bus, null)
			rig.actuator.ingestPreHeadingFromSkeleton(rig.skeleton, rig.timeNs, rig.bus, rig.posture)
		}
		assertTrue(!rig.bus.hmdFresh)
		assertTrue(rig.actuator.read("carrySign").all { it == 0.0 })
	}

	/** A single fresh observation can steer during motion. Entering HOLD
	 * after an actual yaw reset needs separate confirmation of the sign.
	 */
	private fun afterReset(second: Double?, resetAgain: Boolean = false) {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		val ah = rig.actuator
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			ah.onYawReset()
			rig.stepTicks(500)
			val priorCount = ah.getBgSolvesApplied()
			// Vary HIP only. A 25 degree CHEST publication triggers the separate gaze veto.
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 12.0 else 0.0 })
			rig.stepTicks(200)
			assertTrue(ah.getBgSolvesApplied() > priorCount)
			assertTrue(ah.read("applied")[0] > 0.0)
			val firstSign = ah.read("carrySign")[0]
			if (resetAgain) {
				ah.onYawReset()
				rig.stepTicks(500)
			}
			if (second != null) {
				val count = ah.getBgSolvesApplied()
				rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) second else 0.0 })
				rig.stepTicks(100)
				assertTrue(ah.getBgSolvesApplied() > count)
			}
			val active = ah.read("carrySign")[0]
			rig.ampScale = 0.0
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(400)
			assertTrue(ah.isInSeatedMode())
			val start = ah.read("applied")[0]
			rig.stepTicks(400)
			val change = ah.read("applied")[0] - start
			println("reset repeat=$resetAgain second=$second sign1=$firstSign sign2=$active spent=$change")
			if (second != null && second > 0.0 && kotlin.math.abs(12.0 - second) < 10.0 && !resetAgain) {
				assertTrue(change > 0.0 && change <= 0.30000001)
			} else {
				assertEquals(0.0, change, 1e-10, "No unconfirmed destination may enter HOLD")
			}
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun onePostResetPublicationIsNotConfirmation() = afterReset(null)

	@Test
	fun twoConcordantPublicationsConfirm() = afterReset(11.0)

	@Test
	fun contradictoryPublicationsDoNotConfirm() = afterReset(-12.0)

	@Test
	fun publicationsCannotConfirmAcrossReset() = afterReset(11.0, true)

	@Test
	fun conflictingMagnitudesDoNotConfirm() = afterReset(25.0)

	@Test
	fun confirmationSurvivesWhenStandingSlewReachesOrPassesFirstObservation() {
		// Regression for L2.4/L4.3: after a yaw reset, if standing slewing reaches
		// (HIP: applied == prior) or passes (WAIST: applied > prior) firstObservation[k]
		// before solve #2 arrives in the same direction, confirmation must still succeed.
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		val ah = rig.actuator
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			ah.onYawReset()
			rig.stepTicks(500)

			// Solve #1: +6.0 deg on HIP and WAIST records firstObservation = +6.0, firstSign = +1.0.
			rig.publishSyntheticBg(DoubleArray(7) { if (it <= 1) 6.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0, "Solve #1 alone must not arm HIP carry")
			assertEquals(0.0, ah.read("carrySign")[1], 0.0, "Solve #1 alone must not arm WAIST carry")
			assertTrue(ah.read("applied")[0] > 0.0 && ah.read("applied")[1] > 0.0)

			// Simulate standing slew reaching prior on HIP (6.0) and passing prior on WAIST (6.2).
			ah.read("applied")[0] = 6.0
			ah.read("applied")[1] = 6.2

			// Solve #2: +10.0 deg (same direction, within 10 deg of +6.0).
			rig.publishSyntheticBg(DoubleArray(7) { if (it <= 1) 10.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(1.0, ah.read("carrySign")[0], 0.0, "Exact-reach solve #2 must confirm on HIP")
			assertEquals(1.0, ah.read("carrySign")[1], 0.0, "Slew-past-prior solve #2 must confirm on WAIST")

			// Enter seated HOLD and confirm both slots deliver bounded residual cleanly.
			rig.ampScale = 0.0
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(400)
			assertTrue(ah.isInSeatedMode())
			val startHip = ah.read("applied")[0]
			val startWaist = ah.read("applied")[1]
			rig.stepTicks(400)
			val dHip = ah.read("applied")[0] - startHip
			val dWaist = ah.read("applied")[1] - startWaist
			assertTrue(dHip > 0.0 && dHip <= 0.30000001, "Confirmed HIP goal must advance in HOLD, got $dHip")
			assertTrue(dWaist > 0.0 && dWaist <= 0.30000001, "Confirmed WAIST goal must advance in HOLD, got $dWaist")

			// Opposite-direction solve #2 must still fail confirmation and re-arm firstSign.
			ah.onYawReset()
			rig.hmdYOffsetM = 0.0
			rig.ampScale = 0.08
			rig.stepTicks(500)
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 6.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0)
			ah.read("applied")[0] = 6.2
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) -2.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0, "Opposite-direction solve #2 must fail confirmation")

			// A third solve agreeing with the re-armed negative direction confirms cleanly.
			ah.read("applied")[0] = -2.2
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) -6.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(-1.0, ah.read("carrySign")[0], 0.0, "Re-armed negative solve #3 must confirm even past prior")
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun existingQuietRequestAndCrossedTargetDisarmIndependently() = withGoal { rig ->
		// Isolate the interface immediately after Stage 2 has selected a nonzero
		// HIP request. WAIST has crossed its goal. CHEST can continue normally.
		val ah = rig.actuator
		val proposed = ah.read("s2ProposedStep")
		proposed.fill(0.0)
		proposed[0] = -0.0004
		ah.read("applied")[1] = ah.read("carryGoal")[1] + 0.1
		val finish = ah.javaClass.declaredMethods.single { it.name == "finishGoals" }.apply { isAccessible = true }
		val mask = finish.invoke(ah, rig.timeNs, 7, 0.005) as Int
		assertEquals(4, mask)
		assertEquals(-0.0004, proposed[0], 0.0)
		assertEquals(0.0, proposed[1], 0.0)
		assertTrue(proposed[2] > 0.0)
		assertEquals(0.0, ah.read("carrySign")[0], 0.0)
		assertEquals(0.0, ah.read("carrySign")[1], 0.0)
	}

	@Test
	fun legBelowUncertaintyMarginCannotMove() {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			val bg = doubleArrayOf(0.0, 0.0, 0.0, 2.0, 9.0, 2.0, 9.0)
			rig.publishSyntheticBg(bg, sigmaBodyDeg = 2.0)
			rig.stepTicks(100)
			val ah = rig.actuator
			assertTrue(ah.read("carrySign")[3] > 0.0 && ah.read("carrySign")[4] > 0.0)
			rig.ampScale = 0.0
			rig.hmdYOffsetM = -0.55
			rig.stepTicks(400)
			assertTrue(ah.isInSeatedMode())
			val start = ah.read("applied").copyOf()
			rig.stepTicks(400)
			val end = ah.read("applied")
			println("insufficient leg delta=${end[3] - start[3]} sufficient delta=${end[4] - start[4]}")
			assertEquals(start[3], end[3], 0.0)
			assertTrue(end[4] > start[4] && end[4] - start[4] <= 0.30000001)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun seatedHandoffUsesShortestRemainingDistance() = withGoal { rig ->
		// Isolate the transition predicate from the standing servo. Use two
		// wraps and an exact boundary, then keep one genuine zero-start goal.
		val ah = rig.actuator
		val expire = ah.javaClass.declaredMethods.single { it.name == "expireStandingGoals" }.apply { isAccessible = true }
		val applied = ah.read("applied")
		val goal = ah.read("carryGoal")
		val sign = ah.read("carrySign")
		applied[0] = 179.85
		goal[0] = -179.85
		applied[1] = -179.85
		goal[1] = 179.85
		sign[1] = -1.0
		applied[2] = 0.0
		sign[3] = 1.0
		goal[3] = 0.5
		expire.invoke(ah, rig.timeNs, false)
		assertTrue(sign.take(4).all { it != 0.0 })
		expire.invoke(ah, rig.timeNs, true)
		assertEquals(0.0, sign[0], 0.0)
		assertEquals(0.0, sign[1], 0.0)
		assertEquals(1.0, sign[2], 0.0)
		assertEquals(0.0, sign[3], 0.0)
	}

	@Test
	fun seatedGlanceAgainstAppliedChestClearsCarry() = withGoal { rig ->
		val ah = rig.actuator
		rig.ampScale = 0.0
		rig.hmdYOffsetM = -0.55
		rig.stepTicks(400)
		assertTrue(ah.isInSeatedMode())
		assertEquals(1.0, ah.read("carrySign")[2], 0.0, "Require pending CHEST carry in seat")
		assertEquals(0.0, ah.read("online")[2], 1e-9, "Causal online[2] stays near zero")

		// Diverge BgRef-driven applied[2] > 18 deg from online[2] while keeping
		// head yaw aligned with online[2] (0 deg). Seated glance must compare
		// against applied[2] as well as online[2] and clear CHEST carry only.
		ah.read("applied")[2] = 25.0
		ah.read("carryGoal")[2] = 30.0
		val startHip = ah.read("applied")[0]
		rig.hmdYawDeg = 0.0
		rig.stepTicks(400)

		assertEquals(0.0, ah.read("carrySign")[2], 0.0, "Glance relative to applied[2] must retire CHEST carry")
		assertEquals(25.0, ah.read("applied")[2], 0.0, "Retired CHEST carry must not move applied[2]")
		assertTrue(ah.read("applied")[0] > startHip, "Independent HIP carry must still complete")

		rig.hmdYawDeg = 25.0
		rig.stepTicks(400)
		assertEquals(25.0, ah.read("applied")[2], 0.0, "Re-aligning head cannot revive retired CHEST carry")
	}

	@Test
	fun opposingFastAndBgClearsStaleFirstObservationBeforeReArm() {
		// Regression for L2.4/L4.3: after post-reset S1 seeds firstObservation/firstSign,
		// an opposing fastOk/bg S2 clears firstObservation/firstSign so a subsequent S3
		// matching S1 re-arms rather than falsely confirming; only S4 confirms.
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = false, attachBg = true)
		val ah = rig.actuator
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			ah.onYawReset()
			rig.stepTicks(500)

			// S1: +12.0 deg on HIP seeds firstObservation[0] = 12.0, firstSign[0] = +1.0.
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 12.0 else 0.0 })
			rig.stepTicks(100)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0, "S1 alone must not arm carry")
			assertEquals(12.0, ah.read("firstObservation")[0], 1e-9)
			assertEquals(1.0, ah.read("firstSign")[0], 0.0)

			// Inject opposing fast observation (HIP = -12.0 deg) expiring naturally after ~400 ms,
			// then publish S2 (HIP = +11.5 deg). Conflict must clear firstObservation/firstSign.
			val obs = Svf4FastObserver.Result(1L, rig.timeNs - HeadingActuator.SVF_DISPATCH_INTERVAL_NS, true)
			obs.revision = rig.otpe.headingRevision
			obs.reference.useCalibratedMounts()
			obs.stable = true
			obs.motion = true
			obs.accepted[0] = true
			obs.angle[0] = -12.0
			obs.gain[0] = 0.8
			obs.info[0] = 300.0
			obs.accepted[2] = true
			obs.angle[2] = 0.0
			obs.gain[2] = 0.8
			obs.info[2] = 300.0
			val accept = ah.javaClass.getDeclaredMethod("acceptFast", obs.javaClass).apply { isAccessible = true }
			accept.invoke(ah, obs)

			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 11.5 else 0.0 })
			rig.stepTicks(10)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0, "Conflicting S2 must not arm carry")
			assertTrue(ah.read("firstObservation")[0].isNaN(), "Conflicting S2 must clear stale firstObservation")
			assertEquals(0.0, ah.read("firstSign")[0], 0.0, "Conflicting S2 must clear stale firstSign")

			// Let opposing fast observation expire naturally past FAST_LIFETIME_NS (3.9 s).
			rig.stepTicks(100)
			val obsField = ah.javaClass.getDeclaredField("observation").apply { isAccessible = true }
			assertTrue(obsField.get(ah) == null, "Opposing fast observation must expire before S3")

			// S3 returning to +12.0 deg must re-arm rather than falsely confirm against stale S1.
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 12.0 else 0.0 })
			rig.stepTicks(50)
			assertEquals(0.0, ah.read("carrySign")[0], 0.0, "S3 must re-arm instead of falsely confirming against cleared S1")
			assertEquals(12.0, ah.read("firstObservation")[0], 1e-9)
			assertEquals(1.0, ah.read("firstSign")[0], 0.0)

			// S4 matching re-armed S3 (+11.5 deg) confirms cleanly.
			rig.publishSyntheticBg(DoubleArray(7) { if (it == 0) 11.5 else 0.0 })
			rig.stepTicks(50)
			assertEquals(1.0, ah.read("carrySign")[0], 0.0, "S4 must confirm against re-armed S3")
		} finally {
			rig.shutdown()
		}
	}
}

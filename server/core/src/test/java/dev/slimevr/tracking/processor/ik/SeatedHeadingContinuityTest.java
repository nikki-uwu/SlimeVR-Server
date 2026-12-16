package dev.slimevr.tracking.processor.ik;

import java.util.Arrays;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;


/**
 * Tier 1. Each test uses one or two isolated actuator rigs, one core, less than
 * 128 MiB of heap and no GPU. Sample the whole motion at each input tick,
 * including the transitions and the quiet tail.
 */
class SeatedHeadingContinuityTest {
	private static final int HIP = 0;
	private static final int CHEST = 2;

	private static final class Peak {
		double value;
		double time;
		double first = Double.NaN;
		double firstOverOne = Double.NaN;
		double secondsOverOne;
		double last;
		double exit;
		double maxStep;

		void sample(double angle, double seconds, double dt) {
			observe(angle, seconds);
			if (Math.abs(angle) > 1e-8 && Double.isNaN(first))
				first = seconds;
			if (Math.abs(angle) > 1.0) {
				if (Double.isNaN(firstOverOne))
					firstOverOne = seconds;
				secondsOverOne += dt;
			}
			maxStep = Math.max(maxStep, Math.abs(angle - last));
			last = angle;
		}

		@Override
		public String toString() {
			return "first="
				+ first
				+ " peak="
				+ value
				+ " at="
				+ time
				+ " firstOverOne="
				+ firstOverOne
				+ " secondsOverOne="
				+ secondsOverOne
				+ " exit="
				+ exit
				+ " final="
				+ last
				+ " maxStep="
				+ maxStep;
		}

		void observe(double angle, double seconds) {
			if (!Double.isFinite(angle))
				throw new AssertionError("Invalid yaw at " + seconds + " s");
			if (Math.abs(angle) > Math.abs(value)) {
				value = angle;
				time = seconds;
			}
		}

		void check(String label, double limit) {
			assertTrue(
				Math.abs(value) <= limit,
				label + " " + this
			);
		}
	}

	private static double smooth(double u) {
		return 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, Math.min(1, u)));
	}

	private static void chestMotion(int layout, boolean fence, int sign, int entry, int rate) {
		boolean arms = layout == 9;
		var rig = new HeadingActuatorTest.ActuatorRig(layout != 6, arms, true, arms, arms);
		try {
			rig.seedConvergedStraps();
			rig.getSeated().setTorsoSafetyFenceEnabled(fence);
			rig.setAmpScale(0.08);
			rig.stepTicks(3500, 0.005, 0, false);
			rig.setAmpScale(0);
			rig.setHmdYOffsetM(-0.55);
			Peak display = new Peak();
			Peak online = new Peak();
			int duration = rate == 0 ? 110 : 390;
			int start = entry == 0 ? 5 : 15;
			int seated = 0;
			for (int i = 1; i <= duration * 100; i++) {
				double t = i * 0.01;
				double turn = sign * smooth((t - start) / 3) * smooth((71 - t) / 3);
				double initial = smooth((9 - t) / 3);
				if (rate == 0) {
					rig.getYawDriftDeg()[1] = -10 * turn - entry * initial;
					rig.getYawDriftDeg()[CHEST] = -42 * turn
						- (entry == 12 ? 28 : 2 * entry) * initial;
				} else {
					rig.getYawDriftDeg()[CHEST] = -Math.min(360, t) * rate / 60;
				}
				if (t > duration - 10)
					rig.setHmdYOffsetM(0);
				rig.stepTicks(1, 0.01, 0, false);
				if (rig.getSeated().getLatestTelemetry().getSeatedPostureActive())
					seated++;
				display.sample(rig.getActuator().getAppliedYawDeg(CHEST), t, 0.01);
				online.sample(rig.getActuator().getOnlineAppliedYawDeg(CHEST), t, 0.01);
				if (i == (rate == 0 ? 71 : 368) * 100) {
					display.exit = display.last;
					online.exit = online.last;
				}
			}
			String label = layout
				+ "T fence="
				+ fence
				+ " turn="
				+ sign
				+ " entry="
				+ entry
				+ " rate="
				+ rate;
			System.out.println(label + " display " + display + " online " + online);
			assertTrue(seated > (duration - 12) * 100 && !rig.getActuator().isInSeatedMode());
			if (rate == 0) {
				display.check(label, 1e-8);
				online.check(label, 1e-8);
			} else if (rate < 18) {
				// At least three quarters of an isolated slow bias must be
				// corrected, up to Stage 2's 35.0 deg single-HOLD safety rail.
				double minRecoveryDeg = Math.min(34.0, 4.5 * rate);
				assertTrue(
					display.first < 90
						&& display.exit < -minRecoveryDeg
						&& display.last <= display.exit
				);
				assertTrue(display.maxStep <= 12.0 / 6000 + 1e-9);
				// Stage 2 HOLD drift stays strictly isolated from causal
				// online[] (OnlineMountingEstimator).
				online.check(label + " online isolation", 1e-8);
			} else {
				// Outside the observable rate band the old pose pull is
				// deliberately absent.
				display.check(label, 1e-8);
				online.check(label, 1e-8);
			}
		} finally {
			rig.shutdown();
		}
	}

	@Test
	void asymmetricTwistAndReturn() {
		chestMotion(9, true, 1, 0, 0);
		chestMotion(9, true, -1, 0, 0);
		chestMotion(9, false, 1, 0, 0);
	}

	@Test
	void partialTopologiesHoldThroughTwist() {
		chestMotion(6, true, 1, 0, 0);
		chestMotion(7, true, 1, 0, 0);
	}

	@Test
	void twistedEntryAndUntwistGiveNoAuthority() {
		chestMotion(9, true, 1, 12, 0);
		chestMotion(9, true, 1, 30, 0);
	}

	@Test
	void independentChestBiasStillCorrects() {
		chestMotion(9, true, 1, 0, 5);
		chestMotion(9, true, 1, 0, 8);
		chestMotion(9, true, 1, 0, 20);
	}

	private static double[] channel(HeadingActuator actuator, String name) {
		try {
			var field = HeadingActuator.class.getDeclaredField(name);
			field.setAccessible(true);
			return (double[]) field.get(actuator);
		} catch (ReflectiveOperationException e) {
			throw new AssertionError(e);
		}
	}

	// Run the original 15 independent solves and a single solve after a real
	// yaw reset. Both have a nonzero historical offset and an unpaid residual.
	// Only the confirmed case may finish the residual in HOLD.
	private static double hipTrace(
		double offset,
		double rate,
		double[] causal,
		boolean record,
		boolean confirmed
	) {
		var rig = new HeadingActuatorTest.ActuatorRig(true, true, true, true, true);
		try {
			rig.seedConvergedStraps();
			rig.setAmpScale(0.08);
			if (!confirmed)
				rig.getActuator().onYawReset();
			rig.stepTicks(500, 0.005, 0, false);
			double[] yaw = new double[7];
			yaw[HIP] = offset;
			int[] obs = new int[7];
			Arrays.fill(obs, 2);
			for (int i = 0; i < 15; i++) {
				if (confirmed || i == 0)
					rig.publishSyntheticBg(yaw, obs, 1, 4000, 0, 0, 0, 400, null);
				rig.stepTicks(200, 0.005, 0, false);
			}
			assertTrue(rig.getPublication().solveSeq == (confirmed ? 15 : 1));
			rig.setPublication(null);
			rig.setAmpScale(0);
			rig.setHmdYOffsetM(-0.55);
			HeadingActuator actuator = rig.getActuator();
			double start = actuator.getAppliedYawDeg(HIP);
			assertTrue(offset == 0 ? start == 0 : start > 15 && start < 25);
			double[] sign = channel(actuator, "carrySign");
			double[] goal = channel(actuator, "carryGoal");
			double[] quiet = channel(actuator, "holdDriftDeliveredDeg");
			boolean eligible = confirmed && offset > 0;
			assertTrue(eligible ? sign[HIP] > 0 : sign[HIP] == 0);
			double remaining = goal[HIP] - start;
			if (offset > 0) {
				assertTrue(offset > start);
				if (confirmed)
					assertTrue(remaining > 0 && goal[HIP] <= offset);
			}
			double prior = start;
			double paid = 0;
			boolean retired = false;
			Peak accounting = new Peak();
			Peak online = new Peak();
			Peak display = new Peak();
			for (int i = 0; i < causal.length; i++) {
				double t = i / 100.0;
				double stand = causal.length / 100.0 - 5;
				double phase = Math.max(0, Math.min(1, Math.min(t - 4, stand - 1 - t) / 2));
				rig.getYawDriftDeg()[HIP] = -12 * phase - rate * t / 60;
				if (t >= stand)
					rig.setHmdYOffsetM(0);
				rig.stepTicks(1, 0.01, 0, false);
				double chip = actuator.getOnlineAppliedYawDeg(HIP);
				if (record)
					causal[i] = chip;
				online.sample(chip - causal[i], t, 0.01);
				double shown = actuator.getAppliedYawDeg(HIP);
				// Classify a step from the controller state, then verify the
				// accounting independently against the actual quiet ledger.
				if (sign[HIP] == 0)
					retired = true;
				if (retired)
					assertTrue(sign[HIP] == 0);
				if (actuator.isInSeatedMode() && sign[HIP] != 0) {
					double step = shown - prior;
					assertTrue(eligible && step >= 0 && step <= 0.0015 + 1e-8);
					assertTrue(quiet[HIP] == 0);
					paid += step;
					assertTrue(paid <= remaining + 1e-8);
				}
				prior = shown;
				double drift = shown - start - paid;
				accounting.sample(drift - quiet[HIP], t, 0.01);
				display.sample(drift, t, 0.01);
				if (i == causal.length - 800)
					display.exit = display.last;
			}
			assertTrue(eligible ? paid > 0 : paid == 0);
			assertTrue(retired);
			accounting.check("Display equals quiet delivery plus one bounded destination", 1e-8);
			online.check("Causal offset sensitivity", 1e-8);
			System.out
				.println(
					"Hip rate="
						+ rate
						+ " offset="
						+ offset
						+ " confirmed="
						+ confirmed
						+ " paid="
						+ paid
						+ " "
						+ display
				);
			if (rate == 0)
				display.check("Healthy hip", 1e-8);
			return display.exit;
		} finally {
			rig.shutdown();
		}
	}

	@Test
	void displayedFenceCannotContaminateOnlineYawThroughStandUp() {
		hipTrace(22, 0, new double[4500], false, false);
	}

	@Test
	void confirmedDestinationNeverChargesQuietOrOnline() {
		hipTrace(22, 0, new double[4500], false, true);
	}

	@Test
	void extendedHoldCannotExtrapolateAPaidDestination() {
		hipTrace(22, 0, new double[120000], false, true);
	}

	@Test
	void onlyOutwardPredictionsAreLimited() {
		double[] causal = new double[12000];
		double normal = hipTrace(0, -5, causal, true, true);
		double limited = hipTrace(22, -5, causal, false, true);
		assertTrue(normal > 2.0 && limited < normal - 1.0 && limited >= 0);
	}

	private static void compareInward(boolean confirmed) {
		double[] causal = new double[12000];
		double normal = hipTrace(0, 5, causal, true, confirmed);
		double allowed = hipTrace(22, 5, causal, false, confirmed);
		assertTrue(normal < -2.0 && Math.abs(allowed - normal) < 1e-8);
	}

	@Test
	void inwardCorrectionPassesWithHistoricalOffset() {
		compareInward(false);
	}

	@Test
	void confirmedDestinationPreservesInwardQuietResponse() {
		compareInward(true);
	}

	// Change only head yaw. Body input includes genuine single-sensor drift
	// and a brief torso turn. Report all three angles over the full seated run.
	private static void pairedGaze(int slot, double rate) {
		var still = new HeadingActuatorTest.ActuatorRig(true, true, true, true, true);
		var moving = new HeadingActuatorTest.ActuatorRig(true, true, true, true, true);
		var rigs = new HeadingActuatorTest.ActuatorRig[] { still, moving };
		try {
			for (var rig : rigs) {
				rig.seedConvergedStraps();
				rig.setAmpScale(0.08);
				rig.stepTicks(3500, 0.005, 0, false);
				rig.setAmpScale(0);
				rig.setHmdYOffsetM(-0.55);
			}
			Peak display = new Peak();
			Peak online = new Peak();
			Peak recovery = new Peak();
			for (int i = 1; i <= 18000; i++) {
				double t = i / 100.0;
				double twist = smooth((t - 70) / 2) * smooth((145 - t) / 2);
				double head = smooth((t - 73) / 1.25) * smooth((142 - t) / 1.25);
				moving.setHmdYawDeg(115 * head);
				for (var rig : rigs) {
					rig.getYawDriftDeg()[HIP] = 0;
					rig.getYawDriftDeg()[1] = -20 * twist;
					rig.getYawDriftDeg()[CHEST] = -40 * twist;
					rig.getYawDriftDeg()[slot] -= rate * t / 60;
					if (t >= 170)
						rig.setHmdYOffsetM(0);
					rig.stepTicks(1, 0.01, 0, false);
					if (t > 5 && t < 170 && !rig.getActuator().isInSeatedMode())
						throw new AssertionError("Lost seated posture at " + t);
				}
				var a = still.getActuator();
				var b = moving.getActuator();
				for (int k = 0; k < 3; k++) {
					display.observe(a.getAppliedYawDeg(k) - b.getAppliedYawDeg(k), t);
					online.observe(a.getOnlineAppliedYawDeg(k) - b.getOnlineAppliedYawDeg(k), t);
				}
				recovery.sample(b.getAppliedYawDeg(slot), t, 0.01);
				if (i == 14500)
					recovery.exit = recovery.last;
			}
			System.out.println("Gaze slot=" + slot + " recovery " + recovery);
			display.check("Displayed head dependence", 1e-8);
			online.check("Online head dependence", 1e-8);
			assertTrue(
				rate * recovery.exit < -10 && rate * recovery.last < rate * recovery.exit,
				recovery.toString()
			);
		} finally {
			still.shutdown();
			moving.shutdown();
		}
	}

	@Test
	void headTurnCannotDriveHipBiasCorrection() {
		pairedGaze(HIP, 4);
	}

	@Test
	void headTurnCannotDriveChestBiasCorrection() {
		pairedGaze(CHEST, -4);
	}
}

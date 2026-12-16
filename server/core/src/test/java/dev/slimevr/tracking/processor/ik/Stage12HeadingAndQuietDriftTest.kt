package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Permanent Tier-1 regression suite for Stage 1 (`S1_FastWaist`) and Stage 2 (`S2_Interval_k125` v1).
 *
 * Invariants verified:
 * - Stage 1 (`S1_FastWaist`):
 *   1. Settled small-angle `HeadingActuator.fastTarget` display-only softening (`soften > 0` boosts
 *      small resolved angles while `soften = 0` preserves causal `online[]` path unchanged).
 *   2. `WAIST` (slot 1) `Svf4FastObserver.nodeGain` torso parity (`slot in 0..2` uses `MIN_TORSO_INFO`
 *      while leg slots `3..6` preserve `MIN_EDGE_INFO`).
 *   3. Untouched `Svf4FastObserver` energy `[0.20, 1.25]` and `meanR >= 0.85` admission floors.
 * - Stage 2 (`S2_Interval_k125` v1):
 *   4. 4x4 covariance `[Delta_theta, b_x, b_y, b_z]` + exact Dianetti & Crassidis integrated `Q_d`
 *      propagation (symmetry, SPD positive diagonals, exact `T^3/3` / `T^2/2` cross-terms, FTZ `< 1e-20`).
 *   5. `Delta_theta` strict separation from inherited entry error `e_0` (`Delta_theta = 0, P_{0,*} = 0` on HOLD entry).
 *   6. Synchronized 5 s swivel veto (`0.0000 deg` pull under `+3 dpm` whole-body + HMD `w || g` swivel).
 *   7. 60 deg sit-to-recline flip (`>= 90%` pre-flip recovery at 300 s, `< 0.2 deg` post-flip unwind).
 *   8. Mid-sit VQF rest-lock `+5 -> 0 dpm` 3D Page-CUSUM changepoint (`< 1.0 deg` overshoot, rapid detection).
 *   9. `0.000000` `online[]` torso-fence isolation (blocked steps never leak into `online[]`).
 *   10. Uncertainty-interval clamping (`k = 1.25`): holds earned compensation during blind coasting when
 *       `sigma` grows, and unwinds cleanly on corroborated contradictory evidence.
 *   11. `setSeatedDriftEnabledState(false)` & `-Dprobe.seated=false` isolation parity (`0.0000` delta + clean reset).
 *   12. Continuous 0 -> 60 deg tilt ramp incrementally inflates `P_perp` against fixed `tiltRefG` without double-inflating.
 *   13. Parked `pendValid` high-breathing block does not increment `admittedCount` or refresh coast age until paired commit.
 *   14. Mid-sit `onHmdStabilizing(true) -> false` and `onSensorBindingsChanged(1 shl 7)` never desync or double-apply HOLD.
 *   15. Converged actively `BgRef`-controlled arm (`applied == angle`, uncertainty <= 15 deg) stays in `activeControlMask`
 *       with `0.0000 deg` Stage-2 HOLD nudge (zero 1-tick chatter).
 *   16. Mid-block `Stage2QuietObserver.resetSlot(k)` zeroes `binValid`/`binWyRaw`/`bin*Bp` and seeds gap counters from
 *       `syncBinIdx` so pre-reset samples cannot contaminate or bypass gap gating on the closed `blk5`.
 *
 * Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 core, < 128 MiB RAM.
 */
class Stage12HeadingAndQuietDriftTest {

	companion object {
		private const val N = SeatedLyingDriftEstimator.NUM_IMUS
		private const val DEG_TO_RAD = PI / 180.0

		private fun yawPitchToQuat(yawRad: Double, pitchRad: Double, out4: DoubleArray) {
			val cy = cos(0.5 * yawRad)
			val sy = sin(0.5 * yawRad)
			val cp = cos(0.5 * pitchRad)
			val sp = sin(0.5 * pitchRad)
			out4[0] = cy * sp
			out4[1] = sy * cp
			out4[2] = -sy * sp
			out4[3] = cy * cp
		}

		private class DirectActuatorHarness(val seatedEnabledInit: Boolean = true) {
			val strap = OnlineTrackerPositionEstimator()
			val ledger = YawGaugeLedger()
			val seated = SeatedLyingDriftEstimator()
			val ah = HeadingActuator(strap, ledger, seated, null)

			val applied: DoubleArray
			val target: DoubleArray
			val online: DoubleArray
			val fresh: BooleanArray
			val yaw: DoubleArray
			val up: DoubleArray
			private val fLastChipDt = HeadingActuator::class.java.getDeclaredField("lastChipDtS").apply { isAccessible = true }
			private val mStepS2 = HeadingActuator::class.java.declaredMethods
				.first { it.name.startsWith("stepStage2HoldDrift") }.apply { isAccessible = true }
			val cusumEpoch: IntArray

			val rawX = DoubleArray(N)
			val rawY = DoubleArray(N)
			val rawZ = DoubleArray(N)
			val rawW = DoubleArray(N) { 1.0 }
			val acc = DoubleArray(N) { 0.01 }
			val pred = DoubleArray(N)
			val onlinePred = DoubleArray(N)
			val yawDeg = DoubleArray(N)
			val trueDriftDeg = DoubleArray(N)
			val qTmp = DoubleArray(4)

			init {
				ah.setSeatedDriftEnabledState(seatedEnabledInit)
				HeadingActuator::class.java.getDeclaredField("hasWaist").apply { isAccessible = true }.setBoolean(ah, true)
				HeadingActuator::class.java.getDeclaredField("inSeat").apply { isAccessible = true }.setBoolean(ah, true)
				applied = HeadingActuator::class.java.getDeclaredField("applied").apply { isAccessible = true }.get(ah) as DoubleArray
				target = HeadingActuator::class.java.getDeclaredField("target").apply { isAccessible = true }.get(ah) as DoubleArray
				online = HeadingActuator::class.java.getDeclaredField("online").apply { isAccessible = true }.get(ah) as DoubleArray
				fresh = HeadingActuator::class.java.getDeclaredField("fresh").apply { isAccessible = true }.get(ah) as BooleanArray
				yaw = HeadingActuator::class.java.getDeclaredField("yaw").apply { isAccessible = true }.get(ah) as DoubleArray
				up = HeadingActuator::class.java.getDeclaredField("up").apply { isAccessible = true }.get(ah) as DoubleArray
				fresh.fill(true)
				up.fill(1.0)
				cusumEpoch = Stage2QuietObserver::class.java.getDeclaredField("cusumEpoch")
					.apply { isAccessible = true }.get(seated.stage2) as IntArray
			}

			fun step(dt: Double, nowNs: Long, hmdRateDpm: Double) {
				seated.setHmdIntervalYawRate(hmdRateDpm / 60.0, true)
				pred.fill(0.0)
				onlinePred.fill(0.0)
				seated.stepTick(
					dt, true, true, false, false,
					rawX, rawY, rawZ, rawW, acc, fresh, yaw, up, applied, pred, 0, onlinePred, 0,
				)
				fLastChipDt.setDouble(ah, dt)
				mStepS2.invoke(ah, dt, nowNs, 0, 0, true)
			}

			fun maxOnlineAbs(): Double {
				var m = 0.0
				for (k in 0 until 7) m = max(m, abs(online[k]))
				return m
			}
		}
	}

	@Test
	fun testStage1_FastTargetDisplaySofteningAndOnlineIsolation() {
		// At observed = 4.0 deg (inside retired TinyOri [3.2, 13.5] deadzone), soften = 0 preserves legacy damping,
		// while soften = 1.0 restores resolved small-angle authority (`m^3 / (m^2 + 4)` = 64 / 20 = 3.2 deg).
		val legacy = HeadingActuator.fastTarget(hold = 0.0, observed = 4.0, support = 1.0, unwind = 1.0, strong = 0.0, soften = 0.0)
		val softened = HeadingActuator.fastTarget(hold = 0.0, observed = 4.0, support = 1.0, unwind = 1.0, strong = 0.0, soften = 1.0)
		assertTrue(legacy < 1.0, "Legacy fastTarget(4.0 deg, soften=0) should stay damped (< 1.0 deg), got $legacy")
		assertEquals(3.2, softened, 1e-9, "Softened fastTarget(4.0 deg, soften=1) must resolve to m^3/(m^2+4)=3.2 deg")

		// Symmetry for negative angles and preservation of unwind / support / zero-soften identity
		val negSoftened = HeadingActuator.fastTarget(hold = 0.0, observed = -4.0, support = 1.0, unwind = 1.0, strong = 0.0, soften = 1.0)
		assertEquals(-softened, negSoftened, 1e-12)
		val defaultArg = HeadingActuator.fastTarget(hold = 0.0, observed = 4.0, support = 1.0, unwind = 1.0, strong = 0.0)
		assertEquals(legacy, defaultArg, 0.0, "Default soften=0.0 must stay bit-exact for causal online[] path")
		assertEquals(1.0, HeadingActuator.fastTarget(hold = 1.0, observed = 4.0, support = 0.0, unwind = 1.0, strong = 0.0, soften = 1.0), 0.0)
	}

	@Test
	fun testStage1_WaistNodeGainTorsoParityAndAdmissionFloorsUntouched() {
		// Local info 140.0 sits strictly between MIN_TORSO_INFO (120.0) and MIN_EDGE_INFO (180.0).
		// HIP (0), WAIST (1), and CHEST (2) must all share identical torso gain; leg slots (3..6) must stay 0.0.
		val gHip = Svf4FastObserver.nodeGain(slot = 0, local = 140.0, roomInfo = 400.0, strap = 1.0)
		val gWaist = Svf4FastObserver.nodeGain(slot = 1, local = 140.0, roomInfo = 400.0, strap = 1.0)
		val gChest = Svf4FastObserver.nodeGain(slot = 2, local = 140.0, roomInfo = 400.0, strap = 1.0)
		assertTrue(gHip > 0.0, "Torso HIP must engage at local=140 > MIN_TORSO_INFO")
		assertEquals(gHip, gWaist, 0.0, "WAIST (slot 1) must match HIP torso nodeGain exactly")
		assertEquals(gHip, gChest, 0.0, "WAIST (slot 1) must match CHEST torso nodeGain exactly")
		for (leg in 3..6) {
			assertEquals(
				0.0,
				Svf4FastObserver.nodeGain(slot = leg, local = 140.0, roomInfo = 400.0, strap = 1.0),
				0.0,
				"Leg slot $leg must remain gated by MIN_EDGE_INFO (180.0)",
			)
		}

		// Untouched Svf4FastObserver admission floors: quiet/low-energy motion (< 0.20 m/s^2) never unlocks fast motion.
		val rig = HeadingActuatorTest.ActuatorRig(true, false, true, false, false)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.0 // 0.0 m/s^2 energy -> strictly below [0.20, 1.25] floor
			rig.stepTicks(1000, 0.005, 0, false)
			assertFalse(rig.actuator.isSvfBandOk(), "Zero-energy motion must not pass untouched [0.20, 1.25] / meanR>=0.85 floors")
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testStage2_4x4CovarianceDianettiCrassidisQdAndFtz() {
		val obs = Stage2QuietObserver()
		val pField = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
		val xField = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }
		val admittedField = Stage2QuietObserver::class.java.getDeclaredField("admittedCount").apply { isAccessible = true }
		val lastTimeField = Stage2QuietObserver::class.java.getDeclaredField("lastAdmittedTimeS").apply { isAccessible = true }

		@Suppress("UNCHECKED_CAST")
		val p4 = pField.get(obs) as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val x4 = xField.get(obs) as Array<DoubleArray>
		val admitted = admittedField.get(obs) as LongArray
		val lastTime = lastTimeField.get(obs) as DoubleArray

		val k = 0
		val g = doubleArrayOf(0.0, 1.0, 0.0)
		// Seed a fresh admitted block so freshScale == 1.0 and zero initial P_bb to isolate pure Q_d contribution
		admitted[k] = 5L
		lastTime[k] = 10.0
		x4[k][1] = 0.0
		x4[k][2] = 3.0
		x4[k][3] = 0.0
		p4[k].fill(0.0)

		val dtS = 6.0 // 0.1 min
		obs.propagateTickLocked(k, dtS, inHold = true, gSlot = g, totalTimeS = 16.0, isArm = false, highMotionSinceBlk5S = 0.0)

		val tMin = dtS / 60.0
		val expectedQ00 = 0.03 * tMin + 0.050 * (tMin * tMin * tMin) / 3.0
		val expectedQ0b = 0.050 * (tMin * tMin) * 0.5
		val expectedPyy = 0.050 * tMin
		val expectedPxx = 0.015 * tMin
		val p = p4[k]

		assertEquals(3.0 * tMin, x4[k][0], 1e-12, "Delta_theta must integrate rate * tMin")
		assertEquals(expectedQ00, p[0], 1e-12, "Exact Dianetti & Crassidis Q_d[0,0] = Q_theta*T + Q_par*T^3/3")
		assertEquals(expectedQ0b, p[2], 1e-12, "Exact Dianetti & Crassidis Q_d[0,y] = Q_par*T^2/2")
		assertEquals(p[2], p[8], 0.0, "Covariance P must stay exactly symmetric")
		assertEquals(expectedPxx, p[5], 1e-12, "Perpendicular axis Q_perp*T")
		assertEquals(expectedPyy, p[10], 1e-12, "Parallel axis Q_par*T")
		assertEquals(expectedPxx, p[15], 1e-12, "Perpendicular Z axis Q_perp*T")

		// Check SPD + symmetry + finite + FTZ (< 1e-20 flushed to exact 0.0)
		p[6] = 1e-25
		p[9] = 1e-25
		obs.propagateTickLocked(k, 0.01, inHold = true, gSlot = g, totalTimeS = 16.01, isArm = false, highMotionSinceBlk5S = 0.0)
		assertEquals(0.0, p[6], 0.0, "Subnormal off-diagonal < 1e-20 must flush to exact 0.0 (FTZ)")
		for (r in 0..3) {
			assertTrue(p[r * 4 + r].isFinite() && p[r * 4 + r] > 0.0, "Diagonal P[$r,$r] must stay finite positive")
			for (c in 0..3) {
				assertTrue(p[r * 4 + c].isFinite())
				assertEquals(p[r * 4 + c], p[c * 4 + r], 1e-15, "Symmetry P[$r,$c] == P[$c,$r]")
			}
		}
	}

	@Test
	fun testStage2_DeltaThetaSeparatedFromInheritedEntryErrorE0() {
		val obs = Stage2QuietObserver()
		val pField = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
		val xField = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }

		@Suppress("UNCHECKED_CAST")
		val p4 = pField.get(obs) as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val x4 = xField.get(obs) as Array<DoubleArray>

		val k = 2
		val g = doubleArrayOf(0.0, 1.0, 0.0)
		// Enter HOLD first so holdActive[k] == true, then populate Delta_theta and b_y = +4.0 dpm
		obs.propagateTickLocked(k, 0.01, inHold = true, gSlot = g, totalTimeS = 1.0, isArm = false, highMotionSinceBlk5S = 0.0)
		// Suppose tracker carries learned b_y = +4.0 dpm and previously accumulated Delta_theta = 12.0 deg
		x4[k][0] = 12.0
		x4[k][2] = 4.0
		p4[k][0] = 9.0
		p4[k][2] = 1.5
		p4[k][8] = 1.5

		// Exiting HOLD (active motion) MUST reset Delta_theta = 0 and P_{0,*} = 0 while preserving b_pcb = +4.0 dpm
		obs.propagateTickLocked(k, 0.04, inHold = false, gSlot = g, totalTimeS = 10.0, isArm = false, highMotionSinceBlk5S = 0.0)
		assertEquals(0.0, x4[k][0], 0.0)
		assertEquals(0.0, p4[k][0], 0.0)
		assertEquals(0.0, p4[k][2], 0.0)
		assertEquals(0.0, p4[k][8], 0.0)
		assertEquals(4.0, x4[k][2], 1e-12, "Exiting HOLD must preserve learned b_pcb")

		// Re-entering HOLD starts fresh from Delta_theta = 0 (strictly separated from inherited entry error e_0)
		obs.propagateTickLocked(k, 0.01, inHold = true, gSlot = g, totalTimeS = 10.01, isArm = false, highMotionSinceBlk5S = 0.0)
		assertEquals(0.0, x4[k][0], 1e-9, "HOLD entry must start from Delta_theta = 0 regardless of prior e_0")
	}

	@Test
	fun testStage2_Synchronized5sSwivelVetoZeroPull() {
		val h = DirectActuatorHarness()
		val dt = 0.01
		var rng = 123456789L
		var maxHip = 0.0
		var maxCh = 0.0
		for (step in 0..30000) {
			val t = step * dt
			for (k in 0 until N) {
				var pitchDeg = if (k == 2) 0.35 * sin(2.0 * PI * 0.25 * t) else 0.0
				rng = rng * 6364136223846793005L + 1442695040888963407L
				val noiseDps = (((rng ushr 33).toDouble() / (1L shl 31).toDouble()) - 0.5) * 0.03
				if (step > 0) h.yawDeg[k] += (3.0 / 60.0 + noiseDps) * dt
				val pitchRad = pitchDeg * DEG_TO_RAD
				yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, pitchRad, h.qTmp)
				h.rawX[k] = h.qTmp[0]
				h.rawY[k] = h.qTmp[1]
				h.rawZ[k] = h.qTmp[2]
				h.rawW[k] = h.qTmp[3]
				h.acc[k] = if (k == 2) 0.02 else 0.01
				h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
				h.up[k] = cos(pitchRad)
			}
			if (step > 0) h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 3.0)
			maxHip = max(maxHip, abs(h.applied[0]))
			maxCh = max(maxCh, abs(h.applied[2]))
		}
		assertEquals(0.0, maxHip, 1e-9, "Synchronized +3 dpm whole-body swivel must yield 0.0000 deg HIP pull")
		assertEquals(0.0, maxCh, 1e-9, "Synchronized +3 dpm whole-body swivel must yield 0.0000 deg CHEST pull")
		assertEquals(0.0, h.maxOnlineAbs(), 0.0)
	}

	@Test
	fun testStage2_PostureFlip60DegRecoveryAndZeroUnwind() {
		val h = DirectActuatorHarness()
		val dt = 0.01
		var rng = 123456789L
		var appAt300 = 0.0
		var trueAt300 = 0.0
		var maxPostUnwind = 0.0
		for (step in 0..60000) {
			val t = step * dt
			for (k in 0 until N) {
				val rateDpm = if (t < 300.0 && k == 0) 4.0 else 0.0
				var pitchDeg = when {
					t < 300.0 -> 0.0
					t < 302.0 -> 60.0 * ((t - 300.0) / 2.0)
					else -> 60.0
				}
				if (k == 2) pitchDeg += 0.35 * sin(2.0 * PI * 0.25 * t)
				rng = rng * 6364136223846793005L + 1442695040888963407L
				val noiseDps = (((rng ushr 33).toDouble() / (1L shl 31).toDouble()) - 0.5) * 0.03
				if (step > 0) {
					h.yawDeg[k] += (rateDpm / 60.0 + noiseDps) * dt
					h.trueDriftDeg[k] += (rateDpm / 60.0) * dt
				}
				val pitchRad = pitchDeg * DEG_TO_RAD
				yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, pitchRad, h.qTmp)
				h.rawX[k] = h.qTmp[0]
				h.rawY[k] = h.qTmp[1]
				h.rawZ[k] = h.qTmp[2]
				h.rawW[k] = h.qTmp[3]
				h.acc[k] = if (k == 2) 0.02 else 0.01
				h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
				h.up[k] = cos(pitchRad)
			}
			if (step > 0) h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
			if (step == 30000) {
				appAt300 = h.applied[0]
				trueAt300 = h.trueDriftDeg[0]
			} else if (step > 30200) {
				maxPostUnwind = max(maxPostUnwind, abs(h.applied[0] - appAt300))
			}
		}
		val recPct = (-appAt300 / trueAt300) * 100.0
		assertTrue(recPct >= 90.0, "Expected >= 90% pre-flip recovery at 300 s, got $recPct%")
		assertTrue(maxPostUnwind < 0.20, "Expected < 0.20 deg post-flip unwind, got $maxPostUnwind deg")
	}

	@Test
	fun testStage2_MidSitVqfLock5To0CusumRapidDetectionAndLowOvershoot() {
		val h = DirectActuatorHarness()
		val dt = 0.01
		var rng = 123456789L
		var appAt300 = 0.0
		var maxPostOvershoot = 0.0
		var cusumDetectLatencyS = -1.0
		var epochAt300 = 0
		for (step in 0..90000) {
			val t = step * dt
			for (k in 0 until N) {
				val rateDpm = if (k == 0 && t < 300.0) 5.0 else 0.0
				val pitchDeg = if (k == 2) 0.35 * sin(2.0 * PI * 0.25 * t) else 0.0
				rng = rng * 6364136223846793005L + 1442695040888963407L
				val noiseDps = (((rng ushr 33).toDouble() / (1L shl 31).toDouble()) - 0.5) * 0.03
				if (step > 0) {
					h.yawDeg[k] += (rateDpm / 60.0 + noiseDps) * dt
					h.trueDriftDeg[k] += (rateDpm / 60.0) * dt
				}
				val pitchRad = pitchDeg * DEG_TO_RAD
				yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, pitchRad, h.qTmp)
				h.rawX[k] = h.qTmp[0]
				h.rawY[k] = h.qTmp[1]
				h.rawZ[k] = h.qTmp[2]
				h.rawW[k] = h.qTmp[3]
				h.acc[k] = if (k == 2) 0.02 else 0.01
				h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
				h.up[k] = cos(pitchRad)
			}
			if (step > 0) h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
			if (step == 30000) {
				appAt300 = h.applied[0]
				epochAt300 = h.cusumEpoch[0]
			} else if (step > 30000) {
				if (cusumDetectLatencyS < 0.0 && h.cusumEpoch[0] > epochAt300) {
					cusumDetectLatencyS = t - 300.0
				}
				// Overshoot = further negative movement beyond appAt300 after drift dropped to 0 dpm
				val over = -(h.applied[0] - appAt300)
				if (over > maxPostOvershoot) maxPostOvershoot = over
			}
		}
		assertTrue(cusumDetectLatencyS in 0.0..30.0, "3D CUSUM must detect +5->0 VQF lock rapidly (< 30 s), got $cusumDetectLatencyS s")
		assertTrue(maxPostOvershoot < 1.0, "Post-VQF-lock overshoot must stay < 1.0 deg, got $maxPostOvershoot deg")
	}

	@Test
	fun testStage2_ZeroOnlineFenceIsolation() {
		// HIP drifts +4.0 dpm alone against stationary WAIST/CHEST -> hits 25 deg torso fence & 35 deg rail;
		// online[] must remain strictly 0.000000 on every single slot throughout the entire 10 min episode!
		val h = DirectActuatorHarness()
		// Seed a pre-existing historical HIP display offset of +40 deg to trigger active torso fence clamping immediately
		h.applied[0] = -40.0
		val dt = 0.01
		var rng = 123456789L
		var maxOnline = 0.0
		var appAt180s = 0.0
		for (step in 0..60000) {
			val t = step * dt
			for (k in 0 until N) {
				val rateDpm = if (k == 0) 4.0 else 0.0
				val pitchDeg = if (k == 2) 0.35 * sin(2.0 * PI * 0.25 * t) else 0.0
				rng = rng * 6364136223846793005L + 1442695040888963407L
				val noiseDps = (((rng ushr 33).toDouble() / (1L shl 31).toDouble()) - 0.5) * 0.03
				if (step > 0) h.yawDeg[k] += (rateDpm / 60.0 + noiseDps) * dt
				val pitchRad = pitchDeg * DEG_TO_RAD
				yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, pitchRad, h.qTmp)
				h.rawX[k] = h.qTmp[0]
				h.rawY[k] = h.qTmp[1]
				h.rawZ[k] = h.qTmp[2]
				h.rawW[k] = h.qTmp[3]
				h.acc[k] = if (k == 2) 0.02 else 0.01
				h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
				h.up[k] = cos(pitchRad)
			}
			if (step > 0) h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
			if (step == 18000) appAt180s = h.applied[0]
			maxOnline = max(maxOnline, h.maxOnlineAbs())
		}
		val finalEffSep = IkMath.wrapDeg(h.yaw[0] + h.applied[0])
		assertEquals(0.0, maxOnline, 0.0, "Blocked torso-fence HOLD steps must NEVER leak into online[]")
		assertEquals(-40.0, appAt180s, 1e-6, "While |yEff| > 25 deg (t <= 180 s), torso fence must block outward HIP step at -40 deg")
		assertTrue(finalEffSep >= -25.1, "After crossing -25 deg, torso fence must hold effective separation >= -25.1 deg (got $finalEffSep)")
		assertTrue(h.applied[0] >= -66.0, "HIP applied must stay clamped by 25 deg fence (got ${h.applied[0]})")
	}

	@Test
	fun testStage2_UncertaintyIntervalClampHoldsOnCoastAndUnwindsOnContradiction() {
		val obs = Stage2QuietObserver()
		val xField = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }
		val pField = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
		val holdField = Stage2QuietObserver::class.java.getDeclaredField("holdActive").apply { isAccessible = true }
		val memG = Stage2QuietObserver::class.java.getDeclaredField("memGy").apply { isAccessible = true }.get(obs) as DoubleArray
		val memValid = Stage2QuietObserver::class.java.getDeclaredField("memValid").apply { isAccessible = true }.get(obs) as BooleanArray
		val memTime = Stage2QuietObserver::class.java.getDeclaredField("memTimeS").apply { isAccessible = true }.get(obs) as DoubleArray
		val memVar = Stage2QuietObserver::class.java.getDeclaredField("memRateVar").apply { isAccessible = true }.get(obs) as DoubleArray

		@Suppress("UNCHECKED_CAST")
		val x4 = xField.get(obs) as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val p4 = pField.get(obs) as Array<DoubleArray>
		val holdActive = holdField.get(obs) as BooleanArray

		val k = 0
		val g = doubleArrayOf(0.0, 1.0, 0.0)
		holdActive[k] = true
		for (i in 0..3) {
			memG[i] = 1.0
			memValid[i] = true
			memTime[i] = 100.0
			memVar[i] = 0.5
		}
		// Tight posterior: mu_corr = -Delta_theta = -10.0 deg, sigma = 1.0 deg -> band = [-11.25, -8.75]
		x4[k][0] = 10.0
		p4[k][0] = 1.0
		p4[k][10] = 0.5
		val earned = -8.75

		// Case A (Blind coasting): uncertainty grows (sigma = 1.0 -> 5.0 deg -> band = [-16.25, -3.75]).
		// Because earned (-8.75) lies inside [-16.25, -3.75], clamp MUST hold earned compensation (step == 0.0)!
		p4[k][0] = 25.0
		val coastStep = obs.computeHoldStepLocked(k, dtS = 1.0, gSlot = g, totalTimeS = 120.0, cCurrentDeg = earned, isArm = false, highMotionSinceBlk5S = 0.0)
		assertEquals(0.0, coastStep, 1e-12, "Interval clamp must hold earned compensation when sigma grows during blind coasting")

		// Case B (Corroborated contradictory evidence): mu_corr shifts to -2.0 deg with tight sigma = 1.0 deg -> band = [-3.25, -0.75].
		// Earned (-8.75) now lies outside the band -> clamp MUST unwind cleanly toward -3.25 at <= MAX_SLEW_DEG_PER_S!
		x4[k][0] = 2.0
		p4[k][0] = 1.0
		val unwindStep = obs.computeHoldStepLocked(k, dtS = 1.0, gSlot = g, totalTimeS = 125.0, cCurrentDeg = earned, isArm = false, highMotionSinceBlk5S = 0.0)
		assertEquals(
			Stage2QuietObserver.MAX_SLEW_DEG_PER_S,
			unwindStep,
			1e-12,
			"Corroborated contradictory evidence must unwind cleanly at capped slew rate",
		)
	}

	@Test
	fun testStage2_DisabledIsolationAndProbeSeatedPropertyParity() {
		// 1. Disabling via HeadingActuator.setSeatedDriftEnabledState(false) produces exact 0.0000 deg across 5 min +5 dpm drift.
		val h = DirectActuatorHarness(seatedEnabledInit = false)
		val dt = 0.01
		for (step in 0..30000) {
			val t = step * dt
			for (k in 0 until N) {
				val rateDpm = if (k == 0) 5.0 else 0.0
				if (step > 0) h.yawDeg[k] += (rateDpm / 60.0) * dt
				yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, 0.0, h.qTmp)
				h.rawX[k] = h.qTmp[0]
				h.rawY[k] = h.qTmp[1]
				h.rawZ[k] = h.qTmp[2]
				h.rawW[k] = h.qTmp[3]
				h.acc[k] = 0.01
				h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
				h.up[k] = 1.0
			}
			if (step > 0) h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
		}
		for (k in 0 until N) {
			assertEquals(0.0, h.applied[k], 0.0, "Disabled Stage 2 must emit exact 0.0 deg on slot $k")
			assertEquals(0L, h.seated.getTelemetry().blk5AdmittedCount[k])
		}
		assertFalse(h.seated.getTelemetry().enabled)

		// 2. Runtime toggle OFF mid-session resets HOLD cleanly and emits 0.0 on subsequent ticks
		val hMid = DirectActuatorHarness(seatedEnabledInit = true)
		for (step in 1..6000) {
			hMid.yawDeg[0] += (5.0 / 60.0) * dt
			yawPitchToQuat(hMid.yawDeg[0] * DEG_TO_RAD, 0.0, hMid.qTmp)
			hMid.rawX[0] = hMid.qTmp[0]
			hMid.rawY[0] = hMid.qTmp[1]
			hMid.rawZ[0] = hMid.qTmp[2]
			hMid.rawW[0] = hMid.qTmp[3]
			hMid.yaw[0] = IkMath.wrapDeg(hMid.yawDeg[0])
			hMid.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
		}
		assertTrue(hMid.applied[0] < -1.0, "Active Stage 2 must compensate before disable")
		val appBeforeOff = hMid.applied[0]
		hMid.ah.setSeatedDriftEnabledState(false)
		assertFalse(hMid.seated.getTelemetry().enabled)
		for (step in 6001..9000) {
			hMid.yawDeg[0] += (5.0 / 60.0) * dt
			yawPitchToQuat(hMid.yawDeg[0] * DEG_TO_RAD, 0.0, hMid.qTmp)
			hMid.rawX[0] = hMid.qTmp[0]
			hMid.rawY[0] = hMid.qTmp[1]
			hMid.rawZ[0] = hMid.qTmp[2]
			hMid.rawW[0] = hMid.qTmp[3]
			hMid.yaw[0] = IkMath.wrapDeg(hMid.yawDeg[0])
			hMid.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
		}
		assertEquals(appBeforeOff, hMid.applied[0], 0.0, "Disabling mid-session must freeze applied[] with zero drift step")
		assertEquals(0.0, hMid.maxOnlineAbs(), 0.0)

		// 3. Default JVM property check (parallel-safe read-only: never mutate global System properties in Tier 1!)
		assertFalse(SeatedLyingDriftEstimator.isProbeSeatedDisabled())
	}

	@Test
	fun testStage2_ContinuousTiltRampInflatesOrthogonalCovariance() {
		// Invariant (L2.4/L4.3): A smooth 200 Hz continuous 0 -> 60 deg sit-to-recline ramp must inflate P_perp
		// incrementally to ~0.75 * smoothstep((60 - 35) / 40) (~0.513) against fixed tiltRefG, NOT ~1e-7.
		val obs = Stage2QuietObserver()
		val pField = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
		val refField = Stage2QuietObserver::class.java.getDeclaredField("tiltRefG").apply { isAccessible = true }
		val hasRefField = Stage2QuietObserver::class.java.getDeclaredField("hasTiltRefG").apply { isAccessible = true }

		@Suppress("UNCHECKED_CAST")
		val p4 = pField.get(obs) as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val tiltRefG = refField.get(obs) as Array<DoubleArray>
		val hasTiltRefG = hasRefField.get(obs) as BooleanArray

		val k = 2
		tiltRefG[k][0] = 0.0
		tiltRefG[k][1] = 1.0
		tiltRefG[k][2] = 0.0
		hasTiltRefG[k] = true
		p4[k].fill(0.0)
		p4[k][5] = 0.50
		p4[k][10] = 0.50
		p4[k][15] = 0.50

		val g = DoubleArray(3)
		val dt = 0.005 // 200 Hz
		for (step in 1..400) {
			val tiltRad = (60.0 * step / 400.0) * DEG_TO_RAD
			g[0] = 0.0
			g[1] = cos(tiltRad)
			g[2] = sin(tiltRad)
			obs.propagateTickLocked(k, dt, inHold = false, gSlot = g, totalTimeS = step * dt, isArm = false, highMotionSinceBlk5S = 0.0)
		}
		val dPxx = p4[k][5] - 0.50
		val dPzz = p4[k][15] - 0.50
		val expectedQ = 0.75 * PostureAndStandingState.smoothstep((60.0 - 35.0) / 40.0)
		assertTrue(dPxx > 0.45 && dPxx < 0.60, "Expected continuous 0->60 deg ramp P_xx inflation ~$expectedQ, got $dPxx")
		assertTrue(dPzz > 0.45 && dPzz < 0.60, "Expected continuous 0->60 deg ramp P_zz inflation ~$expectedQ, got $dPzz")
		assertEquals(0.0, tiltRefG[k][0], 0.0, "tiltRefG must stay anchored to last update")
		assertEquals(1.0, tiltRefG[k][1], 0.0, "tiltRefG must stay anchored to last update")
		assertEquals(0.0, tiltRefG[k][2], 0.0, "tiltRefG must stay anchored to last update")

		// Holding steady at 60 deg for 100 more ticks must NOT double-inflate P_perp
		val pxxAt60 = p4[k][5]
		for (step in 401..500) {
			obs.propagateTickLocked(k, dt, inHold = false, gSlot = g, totalTimeS = step * dt, isArm = false, highMotionSinceBlk5S = 0.0)
		}
		assertTrue(p4[k][5] - pxxAt60 < 0.01, "Holding at 60 deg must not double-inflate P_perp (delta=${p4[k][5] - pxxAt60})")
	}

	@Test
	fun testStage2_ParkedPendValidBlockDoesNotIncrementAdmittedOrRefreshCoastAge() {
		// Invariant (L2.2): Parking a high-breathing 5 s block in pendValid without calling update4x4JosephLocked
		// MUST NOT increment admittedCount/blk5AdmittedCount or refresh lastAdmittedTimeS (coast age).
		val owner = SeatedLyingDriftEstimator(staggerBlocks = false)
		val obs = owner.stage2
		val ingestMethod = Stage2QuietObserver::class.java.getDeclaredMethod(
			"ingestIntervalBlockLocked",
			Int::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			SeatedLyingDriftEstimator::class.java,
		).apply { isAccessible = true }
		val pendField = Stage2QuietObserver::class.java.getDeclaredField("pendValid").apply { isAccessible = true }
		val cntField = Stage2QuietObserver::class.java.getDeclaredField("admittedCount").apply { isAccessible = true }
		val lastTimeField = Stage2QuietObserver::class.java.getDeclaredField("lastAdmittedTimeS").apply { isAccessible = true }
		val pendValid = pendField.get(obs) as BooleanArray
		val admittedCount = cntField.get(obs) as LongArray
		val lastAdmittedTimeS = lastTimeField.get(obs) as DoubleArray

		val k = 2
		val tMin = 5.0 / 60.0
		// 1. Commit one normal low-breathing block at t = 50.0 s
		val committed1 = ingestMethod.invoke(
			obs,
			k,
			0.0,
			tMin,
			0.0,
			0.0,
			1.0,
			0.0,
			0.30,
			0.01,
			1.0,
			0.5,
			50.0,
			owner,
		) as Boolean
		assertTrue(committed1)
		assertFalse(pendValid[k])
		assertEquals(1L, admittedCount[k])
		assertEquals(50.0, lastAdmittedTimeS[k], 0.0)

		// 2. Feed a high-breathing block at t = 120.0 s (LEAK_5S * 10.0 = 3.072 > sigmaRateDpm = 1.0) -> parks in pendValid
		val committedPark = ingestMethod.invoke(
			obs,
			k,
			0.0,
			tMin,
			0.0,
			0.0,
			1.0,
			0.0,
			0.30,
			0.01,
			1.0,
			10.0,
			120.0,
			owner,
		) as Boolean
		assertFalse(committedPark, "Parked block must return false")
		assertTrue(pendValid[k], "Parked block must set pendValid[k] = true")
		assertEquals(1L, admittedCount[k], "Parked block must NOT increment admittedCount")
		assertEquals(50.0, lastAdmittedTimeS[k], 0.0, "Parked block must NOT refresh lastAdmittedTimeS (coast age)")

		// 3. Matching same-pose second block at t = 125.0 s pairs & commits ONCE
		val committedPair = ingestMethod.invoke(
			obs,
			k,
			0.0,
			tMin,
			0.0,
			0.0,
			1.0,
			0.0,
			0.30,
			0.01,
			1.0,
			10.0,
			125.0,
			owner,
		) as Boolean
		assertTrue(committedPair, "Paired 10 s displacement block must commit")
		assertFalse(pendValid[k], "Paired commit must clear pendValid[k]")
		assertEquals(2L, admittedCount[k], "Paired commit must increment admittedCount once")
		assertEquals(125.0, lastAdmittedTimeS[k], 0.0, "Paired commit must update lastAdmittedTimeS")
	}

	@Test
	fun testStage2_HmdStabilizingAndArmRebindMidSitNeverDoubleApplyHold() {
		val fDelivered = HeadingActuator::class.java.getDeclaredField("holdDriftDeliveredDeg").apply { isAccessible = true }
		val fHoldWas = HeadingActuator::class.java.getDeclaredField("s2HoldWasActive").apply { isAccessible = true }
		val fInSeat = HeadingActuator::class.java.getDeclaredField("inSeat").apply { isAccessible = true }
		val fX4 = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }
		val fP4 = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }
		val fHoldActive = Stage2QuietObserver::class.java.getDeclaredField("holdActive").apply { isAccessible = true }

		val dt = 0.01
		fun driveSit(h: DirectActuatorHarness, startStep: Int, endStep: Int, hipRateDpm: Double) {
			for (step in startStep..endStep) {
				val t = step * dt
				for (k in 0 until N) {
					val rateDpm = if (k == 0) hipRateDpm else 0.0
					val pitchDeg = if (k == 2) 0.35 * sin(2.0 * PI * 0.25 * t) else 0.0
					h.yawDeg[k] += (rateDpm / 60.0) * dt
					val pitchRad = pitchDeg * DEG_TO_RAD
					yawPitchToQuat(h.yawDeg[k] * DEG_TO_RAD, pitchRad, h.qTmp)
					h.rawX[k] = h.qTmp[0]
					h.rawY[k] = h.qTmp[1]
					h.rawZ[k] = h.qTmp[2]
					h.rawW[k] = h.qTmp[3]
					h.acc[k] = if (k == 2) 0.02 else 0.01
					h.yaw[k] = IkMath.wrapDeg(h.yawDeg[k])
					h.up[k] = cos(pitchRad)
				}
				h.step(dt, 1_000_000_000L + step * 10_000_000L, hmdRateDpm = 0.0)
			}
		}

		// (i) onHmdStabilizing(true) -> false mid-sit must reset Stage 2 Delta_theta in sync with holdDriftDeliveredDeg
		run {
			val h = DirectActuatorHarness()
			val delivered = fDelivered.get(h.ah) as DoubleArray
			val holdWas = fHoldWas.get(h.ah) as BooleanArray

			@Suppress("UNCHECKED_CAST")
			val x4 = fX4.get(h.seated.stage2) as Array<DoubleArray>

			@Suppress("UNCHECKED_CAST")
			val p4 = fP4.get(h.seated.stage2) as Array<DoubleArray>
			val holdActive = fHoldActive.get(h.seated.stage2) as BooleanArray

			driveSit(h, 1, 12000, hipRateDpm = 4.0)
			assertTrue(h.applied[0] < -4.0, "HIP must accumulate substantial HOLD compensation before stabilizing (got ${h.applied[0]})")
			assertTrue(delivered[0] < -4.0, "holdDriftDeliveredDeg[0] must track delivered offset (got ${delivered[0]})")
			assertTrue(x4[0][0] > 4.0, "Stage 2 Delta_theta[0] must track episode drift (got ${x4[0][0]})")
			val appBefore = h.applied[0]

			h.ah.onHmdStabilizing(true)
			assertEquals(0.0, delivered[0], 0.0, "onHmdStabilizing(true) must clear holdDriftDeliveredDeg[0]")
			assertFalse(holdWas[0], "onHmdStabilizing(true) must clear s2HoldWasActive[0]")
			assertEquals(0.0, x4[0][0], 0.0, "onHmdStabilizing(true) must reset Stage 2 Delta_theta[0] in sync")
			assertEquals(0.0, p4[0][0], 0.0, "onHmdStabilizing(true) must reset Stage 2 P[0,0] in sync")
			assertFalse(holdActive[0], "onHmdStabilizing(true) must clear Stage 2 holdActive[0]")
			assertTrue(x4[0][2] > 2.5, "onHmdStabilizing(true) must preserve learned b_pcb (got ${x4[0][2]})")

			h.ah.onHmdStabilizing(false)
			fInSeat.setBoolean(h.ah, true)
			// First 1 s after stabilization clears with 0 dpm drift must NOT double-apply prior compensation
			driveSit(h, 12001, 12100, hipRateDpm = 0.0)
			assertTrue(
				abs(h.applied[0] - appBefore) < 0.15,
				"Resuming after onHmdStabilizing must NOT double-apply HIP HOLD (before=$appBefore, after1s=${h.applied[0]})",
			)
		}

		// (ii) onSensorBindingsChanged(1 shl 7) (arm rebind) mid-sit must keep HIP HOLD bumpless and reset only slot 7
		run {
			val h = DirectActuatorHarness()
			val delivered = fDelivered.get(h.ah) as DoubleArray
			val holdWas = fHoldWas.get(h.ah) as BooleanArray

			@Suppress("UNCHECKED_CAST")
			val x4 = fX4.get(h.seated.stage2) as Array<DoubleArray>
			val holdActive = fHoldActive.get(h.seated.stage2) as BooleanArray

			driveSit(h, 1, 12000, hipRateDpm = 4.0)
			val appBefore = h.applied[0]
			val deliveredBefore = delivered[0]
			val x4Before = x4[0][0]
			assertTrue(deliveredBefore < -4.0 && x4Before > 4.0)

			// Seed active HOLD state on left upper arm (slot 7) before rebinding ONLY slot 7
			val armSlot = IkDefaults.IMU_L_UA
			delivered[armSlot] = -3.5
			holdWas[armSlot] = true
			x4[armSlot][0] = 3.5
			holdActive[armSlot] = true

			h.ah.onSensorBindingsChanged(1 shl armSlot)

			// Rebound slot 7 must be cleared in both HeadingActuator and Stage2QuietObserver
			assertEquals(0.0, delivered[armSlot], 0.0, "Rebound slot 7 must clear holdDriftDeliveredDeg")
			assertFalse(holdWas[armSlot], "Rebound slot 7 must clear s2HoldWasActive")
			assertEquals(0.0, x4[armSlot][0], 0.0, "Rebound slot 7 must reset Stage 2 Delta_theta")
			assertFalse(holdActive[armSlot], "Rebound slot 7 must clear Stage 2 holdActive")

			// Unchanged HIP slot 0 must stay completely intact and bumpless
			assertEquals(appBefore, h.applied[0], 0.0, "Arm rebind must not alter HIP applied[0]")
			assertEquals(deliveredBefore, delivered[0], 0.0, "Arm rebind must preserve HIP holdDriftDeliveredDeg[0]")
			assertTrue(holdWas[0], "Arm rebind must preserve HIP s2HoldWasActive[0]")
			assertEquals(x4Before, x4[0][0], 0.0, "Arm rebind must preserve HIP Stage 2 Delta_theta[0]")

			fInSeat.setBoolean(h.ah, true)
			driveSit(h, 12001, 12100, hipRateDpm = 0.0)
			assertTrue(
				abs(h.applied[0] - appBefore) < 0.15,
				"Resuming after arm rebind must NOT double-apply HIP HOLD (before=$appBefore, after1s=${h.applied[0]})",
			)
		}
	}

	@Test
	fun testStage2_ConvergedActiveBgRefArmStaysInActiveControlMaskZeroChatter() {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.sessionStartS = 57.1
			rig.stepTicks(count = 500, dtS = 0.005) // nowSec = 59.600 s

			val armSlot = IkDefaults.IMU_R_UA
			val targetYaw = 12.0
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), armMask = 2, psiArmR = targetYaw)
			rig.stepTicks(count = 2, dtS = 0.005) // accept BgRef arm publication

			// Pin R_UA right at the converged BgRef angle (error == 0.0) while BgRef uncertainty is well <= 15 deg
			val fApplied = HeadingActuator::class.java.getDeclaredField("applied").apply { isAccessible = true }
			val fHoldWas = HeadingActuator::class.java.getDeclaredField("s2HoldWasActive").apply { isAccessible = true }
			val fDelivered = HeadingActuator::class.java.getDeclaredField("holdDriftDeliveredDeg").apply { isAccessible = true }
			val applied = fApplied.get(rig.actuator) as DoubleArray
			val holdWas = fHoldWas.get(rig.actuator) as BooleanArray
			val delivered = fDelivered.get(rig.actuator) as DoubleArray
			applied[armSlot] = targetYaw

			// Seed strong Stage-2 bias on R_UA so any drop from activeControlMask would immediately trigger HOLD chatter
			val s2 = rig.seated.stage2

			@Suppress("UNCHECKED_CAST")
			val x4 = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }.get(s2) as Array<DoubleArray>

			@Suppress("UNCHECKED_CAST")
			val p4 = Stage2QuietObserver::class.java.getDeclaredField("p4").apply { isAccessible = true }.get(s2) as Array<DoubleArray>
			val holdActive = Stage2QuietObserver::class.java.getDeclaredField("holdActive").apply { isAccessible = true }.get(s2) as BooleanArray
			val admitted = Stage2QuietObserver::class.java.getDeclaredField("admittedCount").apply { isAccessible = true }.get(s2) as LongArray
			val lastTime = Stage2QuietObserver::class.java.getDeclaredField("lastAdmittedTimeS").apply { isAccessible = true }.get(s2) as DoubleArray
			val memValid = Stage2QuietObserver::class.java.getDeclaredField("memValid").apply { isAccessible = true }.get(s2) as BooleanArray
			val memGy = Stage2QuietObserver::class.java.getDeclaredField("memGy").apply { isAccessible = true }.get(s2) as DoubleArray
			val memTime = Stage2QuietObserver::class.java.getDeclaredField("memTimeS").apply { isAccessible = true }.get(s2) as DoubleArray
			val memVar = Stage2QuietObserver::class.java.getDeclaredField("memRateVar").apply { isAccessible = true }.get(s2) as DoubleArray

			val memCap = memValid.size / N
			val mBase = armSlot * memCap
			for (i in 0..3) {
				memValid[mBase + i] = true
				memGy[mBase + i] = 1.0
				memTime[mBase + i] = 2.5
				memVar[mBase + i] = 0.05
			}
			x4[armSlot][0] = 0.0
			x4[armSlot][2] = 6.0
			p4[armSlot][10] = 0.01
			admitted[armSlot] = 20L
			lastTime[armSlot] = 2.5

			// Step 400 consecutive ticks (2.0 s) while converged: R_UA must stay owned in activeControlMask with 0 HOLD chatter
			for (tick in 1..400) {
				rig.stepTicks(count = 1, dtS = 0.005)
				assertFalse(holdWas[armSlot], "Converged BgRef arm must stay in activeControlMask at tick $tick")
				assertFalse(holdActive[armSlot], "Converged BgRef arm must never enter Stage 2 HOLD at tick $tick")
				assertEquals(0.0, delivered[armSlot], 0.0, "Converged BgRef arm must receive 0.0000 deg HOLD nudge at tick $tick")
				assertEquals(targetYaw, applied[armSlot], 0.0, "Converged BgRef arm must have zero 1-tick oscillation at tick $tick")
			}
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testStage2_MidBlockResetSlotClearsBinRingAndSeedsGapCounters() {
		val fBinValid = Stage2QuietObserver::class.java.getDeclaredField("binValid").apply { isAccessible = true }
		val fBinWyRaw = Stage2QuietObserver::class.java.getDeclaredField("binWyRaw").apply { isAccessible = true }
		val fBinWyBp = Stage2QuietObserver::class.java.getDeclaredField("binWyBp").apply { isAccessible = true }
		val fBinWxBp = Stage2QuietObserver::class.java.getDeclaredField("binWxBp").apply { isAccessible = true }
		val fBinWzBp = Stage2QuietObserver::class.java.getDeclaredField("binWzBp").apply { isAccessible = true }
		val fConsecInv = Stage2QuietObserver::class.java.getDeclaredField("blkConsecInv").apply { isAccessible = true }
		val fMaxConsecInv = Stage2QuietObserver::class.java.getDeclaredField("blkMaxConsecInv").apply { isAccessible = true }
		val fAdmitted = Stage2QuietObserver::class.java.getDeclaredField("admittedCount").apply { isAccessible = true }
		val fX4 = Stage2QuietObserver::class.java.getDeclaredField("x4").apply { isAccessible = true }

		val blkSamples = SeatedLyingDriftEstimator.BLK_SAMPLES
		val slot = IkDefaults.IMU_CHEST
		val gUp = Array(N) { doubleArrayOf(0.0, 1.0, 0.0) }
		val allActive = BooleanArray(N) { it < 7 }
		val allFresh = BooleanArray(N) { it < 7 }
		val allValidG = BooleanArray(N) { it < 7 }

		// Case 1: Mid-block resetSlot(k) at syncBinIdx = 10 zeroes bins [0..9] and prevents pre-reset +30 dpm contamination
		run {
			val owner = SeatedLyingDriftEstimator(staggerBlocks = false)
			val obs = owner.stage2
			val binValid = fBinValid.get(obs) as BooleanArray
			val binWyRaw = fBinWyRaw.get(obs) as DoubleArray
			val binWyBp = fBinWyBp.get(obs) as DoubleArray
			val binWxBp = fBinWxBp.get(obs) as DoubleArray
			val binWzBp = fBinWzBp.get(obs) as DoubleArray
			val consecInv = fConsecInv.get(obs) as IntArray
			val maxConsecInv = fMaxConsecInv.get(obs) as IntArray

			@Suppress("UNCHECKED_CAST")
			val x4 = fX4.get(obs) as Array<DoubleArray>

			for (m in 0 until 10) {
				obs.setHmdIntervalYawRate(0.0, true)
				obs.addHmdPart(SeatedLyingDriftEstimator.SAMPLE_DT_S)
				obs.finishHmdSyncBin()
				for (k in 0 until 7) {
					val wy = if (k == slot) 0.50 else 0.0 // +30.0 dpm pre-reset spike on slot 2
					val wx = if (k == slot) 0.20 else 0.0
					val wz = if (k == slot) -0.15 else 0.0
					obs.ingestSyncBinSlot(k, true, wx, wy, wz, 0.0001, gUp[k], true)
				}
				assertFalse(obs.advanceSyncBinAndMaybeClose((m + 1) * 0.04, true, allActive, allFresh, allValidG, gUp, owner))
			}
			assertEquals(10, obs.debugSyncBinIdx())
			assertTrue(binValid[slot * blkSamples + 9])
			assertEquals(30.0, binWyRaw[slot * blkSamples + 9], 1e-9)

			// Reset slot 2 mid-block at syncBinIdx == 10
			obs.resetSlot(slot)
			val bStart = slot * blkSamples
			for (m in 0 until blkSamples) {
				assertFalse(binValid[bStart + m], "resetSlot must clear binValid[$m]")
				assertEquals(0.0, binWyRaw[bStart + m], 0.0, "resetSlot must zero binWyRaw[$m]")
				assertEquals(0.0, binWyBp[bStart + m], 0.0, "resetSlot must zero binWyBp[$m]")
				assertEquals(0.0, binWxBp[bStart + m], 0.0, "resetSlot must zero binWxBp[$m]")
				assertEquals(0.0, binWzBp[bStart + m], 0.0, "resetSlot must zero binWzBp[$m]")
			}
			assertEquals(10, consecInv[slot], "resetSlot at syncBinIdx=10 must seed blkConsecInv=10")
			assertEquals(10, maxConsecInv[slot], "resetSlot at syncBinIdx=10 must seed blkMaxConsecInv=10")

			// Feed remaining 115 bins with pure 0.0 dpm quiet signal -> closed blk5 must stay uncontaminated (~0.0 dpm)
			var closed = false
			for (m in 10 until blkSamples) {
				obs.setHmdIntervalYawRate(0.0, true)
				obs.addHmdPart(SeatedLyingDriftEstimator.SAMPLE_DT_S)
				obs.finishHmdSyncBin()
				for (k in 0 until 7) {
					obs.ingestSyncBinSlot(k, true, 0.0, 0.0, 0.0, 0.0001, gUp[k], true)
				}
				closed = obs.advanceSyncBinAndMaybeClose((m + 1) * 0.04, true, allActive, allFresh, allValidG, gUp, owner)
			}
			assertTrue(closed, "Block must close at bin 125")
			assertEquals(0.0, x4[slot][2], 1e-9, "Pre-reset +30 dpm bins must not contaminate closed blk5")
		}

		// Case 2: Mid-block resetSlot(k) at syncBinIdx = 15 (> BLK_MAX_GAP_BINS = 12) must reject the partial block
		run {
			val owner = SeatedLyingDriftEstimator(staggerBlocks = false)
			val obs = owner.stage2
			val consecInv = fConsecInv.get(obs) as IntArray
			val maxConsecInv = fMaxConsecInv.get(obs) as IntArray
			val admitted = fAdmitted.get(obs) as LongArray

			for (m in 0 until 15) {
				obs.setHmdIntervalYawRate(0.0, true)
				obs.addHmdPart(SeatedLyingDriftEstimator.SAMPLE_DT_S)
				obs.finishHmdSyncBin()
				for (k in 0 until 7) {
					obs.ingestSyncBinSlot(k, true, 0.0, 0.0, 0.0, 0.0001, gUp[k], true)
				}
				obs.advanceSyncBinAndMaybeClose((m + 1) * 0.04, true, allActive, allFresh, allValidG, gUp, owner)
			}
			assertEquals(15, obs.debugSyncBinIdx())
			obs.resetSlot(slot)
			assertEquals(15, consecInv[slot])
			assertEquals(15, maxConsecInv[slot])

			// Remaining 110 valid bins (>= 107) still have a 15-bin contiguous pre-reset hole (> 12) -> must NOT admit!
			for (m in 15 until blkSamples) {
				obs.setHmdIntervalYawRate(0.0, true)
				obs.addHmdPart(SeatedLyingDriftEstimator.SAMPLE_DT_S)
				obs.finishHmdSyncBin()
				for (k in 0 until 7) {
					obs.ingestSyncBinSlot(k, true, 0.0, 0.0, 0.0, 0.0001, gUp[k], true)
				}
				obs.advanceSyncBinAndMaybeClose((m + 1) * 0.04, true, allActive, allFresh, allValidG, gUp, owner)
			}
			assertEquals(0L, admitted[slot], "Mid-block resetSlot at syncBinIdx=15 (>12) must reject partial blk5")
		}
	}
}

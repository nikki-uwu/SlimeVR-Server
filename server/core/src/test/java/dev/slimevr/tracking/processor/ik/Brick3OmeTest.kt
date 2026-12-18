package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.tan

/**
 * Brick 3C clean-room verification tests for [OnlineMountingEstimator] and [YawGaugeLedger].
 *
 * Invariants tested:
 *  1. `B2.2` Butterworth TPT-SVF separation: [DspFilters.stepButter4TptVec3] at 50 Hz / 4.2 Hz
 *     matches the exact 2-stage Cytomic TPT-SVF Butterworth reference to `< 1e-12`, preserves
 *     `|H(2 Hz)| ~ 0.999` (distinct from [FrontEndSignalBus] 3 Hz Crit4 `~0.480`), initializes
 *     HMD position at DC steady-state with zero startup spike, and resets `hmdSvfInit`/`lagCount`
 *     cleanly on `!hmdFresh` outages without pulling `hmdPosF` toward `(0, 0, 0)`.
 *  2. [YawGaugeLedger] single-authority `Event C` `om_yaw_comp` latch/clear across yaw reset
 *     (uncalibrated vs calibrated), mounting/full reset, and OME disable, plus strict pre-BgRef
 *     decoupling (`HeadingActuator.getOnlineAppliedYawDeg`, 0.000 deg pull from `BgRef`).
 *  3. Calibrated-session [OnlineMountingEstimator] lock (`calibratedMountingMode`) + stale saved
 *     offset cleanup on [IkHeadingManager] init (keeping `SessionShiftDetector` active and
 *     preserving uncalibrated saved offsets).
 *  4. Contraction-safe `!hasObs` slew recovery: static/seated hold (`0.0000 deg`), full upright
 *     active unwind of stale offset to `~0 deg` with opposite-sign zero clamp, and zero outward
 *     `!hasObs` runaway on brief `!slipActive` blips.
 *  5. Low-excitation thigh (`0.70 < l1Sqrt < 1.00`) world-plane reference does not veto a clean
 *     shin (`+15 deg`), while off-plane shin (`> 18 deg`) or poked thigh still rejects shin.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM.
 */
class Brick3OmeTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0
		private const val SVF_Q1 = 0.541196100146197
		private const val SVF_Q2 = 1.3065629648763766

		private fun refStepButter4TptVec3(
			x0: Double,
			x1: Double,
			x2: Double,
			dtRaw: Double,
			fc: Double,
			s1: DoubleArray,
			s2: DoubleArray,
			out3: DoubleArray,
		) {
			val dt = dtRaw.coerceIn(1e-3, 0.05)
			val g = tan(PI * kotlin.math.min(fc, 0.4 / dt) * dt)
			var y0 = x0
			var y1 = x1
			var y2 = x2
			for (stage in 0..1) {
				val k = 1.0 / (if (stage == 0) SVF_Q1 else SVF_Q2)
				val a1 = 1.0 / (1.0 + g * (g + k))
				val a2 = g * a1
				val a3 = g * a2
				val o = stage * 3
				val v30 = y0 - s2[o + 0]
				val v10 = a1 * s1[o + 0] + a2 * v30
				val v20 = s2[o + 0] + a2 * s1[o + 0] + a3 * v30
				s1[o + 0] = 2.0 * v10 - s1[o + 0]
				s2[o + 0] = 2.0 * v20 - s2[o + 0]
				y0 = v20

				val v31 = y1 - s2[o + 1]
				val v11 = a1 * s1[o + 1] + a2 * v31
				val v21 = s2[o + 1] + a2 * s1[o + 1] + a3 * v31
				s1[o + 1] = 2.0 * v11 - s1[o + 1]
				s2[o + 1] = 2.0 * v21 - s2[o + 1]
				y1 = v21

				val v32 = y2 - s2[o + 2]
				val v12 = a1 * s1[o + 2] + a2 * v32
				val v22 = s2[o + 2] + a2 * s1[o + 2] + a3 * v32
				s1[o + 2] = 2.0 * v12 - s1[o + 2]
				s2[o + 2] = 2.0 * v22 - s2[o + 2]
				y2 = v22
			}
			out3[0] = y0
			out3[1] = y1
			out3[2] = y2
		}

		private fun quatRightMulY(q: Quaternion, rad: Double): Quaternion {
			val h = 0.5 * rad
			return (q * Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)).unit()
		}

		private fun quatLeftMulY(rad: Double, q: Quaternion): Quaternion {
			val h = 0.5 * rad
			return (Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f) * q).unit()
		}

		private fun make9TrackerSkeleton(tmpDir: Path, cfgName: String = "brick3_ome.yml"): Pair<HumanSkeleton, IkHeadingManager> {
			val head = Tracker(
				device = null,
				id = 0,
				name = "HMD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				hasAcceleration = false,
				isHmd = true,
				allowReset = false,
				allowMounting = false,
			).apply {
				status = TrackerStatus.OK
				position = Vector3(0f, 1.65f, 0f)
				setRotation(Quaternion.IDENTITY)
			}
			val roles = arrayOf(
				TrackerPosition.HIP,
				TrackerPosition.WAIST,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
				TrackerPosition.LEFT_UPPER_ARM,
				TrackerPosition.RIGHT_UPPER_ARM,
			)
			val all = ArrayList<Tracker>(roles.size + 1)
			all.add(head)
			for ((idx, role) in roles.withIndex()) {
				all.add(
					Tracker(
						device = null,
						id = idx + 1,
						name = "IMU_${role.name}",
						trackerPosition = role,
						hasPosition = false,
						hasRotation = true,
						hasAcceleration = true,
						isHmd = false,
						allowReset = true,
						allowMounting = true,
					).apply {
						status = TrackerStatus.OK
						resetsHandler.mountingOrientation = Quaternion.IDENTITY
						setRotation(Quaternion.IDENTITY)
						setAcceleration(Vector3.NULL)
					},
				)
			}
			val hpm = HumanPoseManager(all)
			val skel = HumanSkeleton(hpm, all)
			val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve(cfgName), startBackgroundWorker = false)
			return skel to mgr
		}
	}

	@Test
	fun testB22Butter4TptMagnitudeParityAndHmdDcInitOutageReset() {
		// 1. Exact parity with 2-stage Cytomic TPT-SVF Butterworth reference + |H(2 Hz)| ~ 0.999 vs 3 Hz Crit4 ~ 0.480
		val dt = 0.02
		val fc = OnlineMountingEstimator.SVF_CHEST_FC // 4.2 Hz
		val fTest = 2.0
		val s1A = DoubleArray(6)
		val s2A = DoubleArray(6)
		val outA = DoubleArray(3)
		val s1R = DoubleArray(6)
		val s2R = DoubleArray(6)
		val outR = DoubleArray(3)

		val critX = DoubleArray(1)
		val critXPrev = DoubleArray(1)
		val critY1 = DoubleArray(1)
		val critY2 = DoubleArray(1)
		val critY3 = DoubleArray(1)
		val critY4 = DoubleArray(1)
		val aCrit = FrontEndSignalBus.WC * dt
		val eCrit = kotlin.math.exp(-aCrit)

		var maxDiff = 0.0
		var butterPeak = 0.0
		var critPeak = 0.0
		for (i in 0 until 500) {
			val t = i * dt
			val x0 = sin(2.0 * PI * fTest * t)
			val x1 = 0.5 * sin(2.0 * PI * 1.1 * t)
			val x2 = -0.7 * sin(2.0 * PI * 2.5 * t)
			DspFilters.stepButter4TptVec3(x0, x1, x2, dt, fc, s1A, s2A, outA)
			refStepButter4TptVec3(x0, x1, x2, dt, fc, s1R, s2R, outR)
			for (c in 0..2) {
				maxDiff = max(maxDiff, abs(outA[c] - outR[c]))
			}
			critX[0] = x0
			DspFilters.stepSvf4ChannelRange(critX, critXPrev, critY1, critY2, critY3, critY4, 0, 1, aCrit, eCrit)
			if (i >= 250) {
				butterPeak = max(butterPeak, abs(outA[0]))
				critPeak = max(critPeak, abs(critY4[0]))
			}
		}
		assertTrue(maxDiff < 1e-12, "stepButter4TptVec3 diverged from reference: maxDiff=$maxDiff")
		assertTrue(butterPeak in 0.985..1.005, "Expected 4.2 Hz Butter4 |H(2 Hz)| ~ 0.999, got $butterPeak")
		assertTrue(critPeak in 0.44..0.52, "Expected 3.0 Hz Crit4 |H(2 Hz)| ~ 0.480, got $critPeak")
		assertTrue(butterPeak / critPeak > 1.9, "B2.2 passband separation must stay > 1.9x (got ${butterPeak / critPeak})")

		// 2. HMD DC steady-state init (0 startup transient) + !hmdFresh outage reset (zero (0,0,0) spike)
		val ome = OnlineMountingEstimator()
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState().apply { setExpectedEyeHeightM(1.65) }
		val rAdj = DoubleArray(81) { idx ->
			val m = idx % 9
			if (m == 0 || m == 4 || m == 8) 1.0 else 0.0
		}
		val aWorld = DoubleArray(27)
		val ages = DoubleArray(9)
		val pHmd = doubleArrayOf(1.25, 1.65, -0.80)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val hmdPosFField = OnlineMountingEstimator::class.java.getDeclaredField("hmdPosF").apply { isAccessible = true }
		val hmdInitField = OnlineMountingEstimator::class.java.getDeclaredField("hmdSvfInit").apply { isAccessible = true }
		val lagCountField = OnlineMountingEstimator::class.java.getDeclaredField("lagCount").apply { isAccessible = true }
		val hmdPosF = hmdPosFField.get(ome) as DoubleArray

		var nowNs = 1_000_000_000L
		for (i in 0 until 40) {
			val d = if (i == 0) 0.0 else dt
			bus.stepDirect(d, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
			ps.stepFromRAdjAndBus(d, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
			ome.stepFromBus(nowNs, bus, ps)
			assertEquals(1.25, hmdPosF[0], 1e-9, "DC steady-state init must have 0 transient on X at step $i")
			assertEquals(1.65, hmdPosF[1], 1e-9, "DC steady-state init must have 0 transient on Y at step $i")
			assertEquals(-0.80, hmdPosF[2], 1e-9, "DC steady-state init must have 0 transient on Z at step $i")
			nowNs += 20_000_000L
		}
		assertTrue(hmdInitField.getBoolean(ome), "hmdSvfInit must be true after valid HMD frames")
		assertTrue(lagCountField.getInt(ome) > 10, "lagCount must accumulate during valid HMD frames")

		// Outage with (0, 0, 0) and hmdFresh = false -> resets hmdSvfInit & lagCount without contaminating hmdPosF
		bus.stepDirect(dt, aWorld, rAdj, doubleArrayOf(0.0, 0.0, 0.0), qHmd, false, ages, 1e9)
		ome.stepFromBus(nowNs, bus, ps)
		assertFalse(hmdInitField.getBoolean(ome), "Outage must reset hmdSvfInit to false")
		assertEquals(0, lagCountField.getInt(ome), "Outage must reset lagCount to 0")
		assertEquals(1.65, hmdPosF[1], 1e-9, "Outage must not filter (0, 0, 0) into hmdPosF")

		// Recovery at real HMD pose re-initializes cleanly at DC steady-state
		nowNs += 20_000_000L
		bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
		ps.stepFromRAdjAndBus(dt, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
		ome.stepFromBus(nowNs, bus, ps)
		assertTrue(hmdInitField.getBoolean(ome))
		assertEquals(1.65, hmdPosF[1], 1e-9)
	}

	@Test
	fun testYawGaugeLedgerEventCLatchClearAndPreBgRefDecoupling(@TempDir tmpDir: Path) {
		val (skel, mgr) = make9TrackerSkeleton(tmpDir)
		try {
			val ledger = mgr.yawGaugeLedger
			val om = mgr.onlineMounting
			val ah = mgr.autoHeading
			val bg = mgr.backgroundReferenceEstimator
			om.enabled = true
			ah.setEnabledState(true)
			bg.setEnabledState(true)

			// 1. Uncalibrated mode: onYawReset latches mHat -> ledger om_yaw_comp and propagates to AHR & BgRef
			mgr.syncCalibratedMountingMode(false)
			assertTrue(om.loadSavedOffsetsDeg(listOf(6.0, -4.0, 11.5, -8.0, 9.5, -7.0, 14.0)))
			assertEquals(11.5, ledger.getMHatRad(OnlineMountingEstimator.SLOT_CHEST) * RAD_TO_DEG, 1e-5)
			assertFalse(ledger.hasNonZeroComp)

			mgr.onYawReset()
			assertTrue(ledger.hasNonZeroComp, "Uncalibrated onYawReset must latch ledger om_yaw_comp")
			assertEquals(11.5, ledger.getOmYawCompRad(OnlineMountingEstimator.SLOT_CHEST) * RAD_TO_DEG, 1e-5)
			assertEquals(14.0, om.getYawCompRad(OnlineMountingEstimator.SLOT_R_SH) * RAD_TO_DEG, 1e-4)
			assertTrue(ah.yawGaugeLedger?.hasNonZeroComp == true, "AHR must observe latched om_yaw_comp through YawGaugeLedger")
			assertTrue(bg.hasOmYawComp, "BgRef must record latched om_yaw_comp from YawGaugeLedger")

			// Disabling OME clears om_yaw_comp across ledger, AHR, and BgRef without wiping learned mHat
			mgr.updateConfigPatch(onlineMountingEnabled = false)
			assertFalse(ledger.hasNonZeroComp, "Disabling OME must clear ledger om_yaw_comp")
			assertFalse(ah.yawGaugeLedger?.hasNonZeroComp == true, "Disabling OME must clear AHR om_yaw_comp")
			assertFalse(bg.hasOmYawComp, "Disabling OME must clear BgRef om_yaw_comp")
			assertEquals(11.5, ledger.getMHatRad(OnlineMountingEstimator.SLOT_CHEST) * RAD_TO_DEG, 1e-5)

			// Re-enable in calibrated mode: onYawReset must NOT latch om_yaw_comp
			mgr.updateConfigPatch(onlineMountingEnabled = true)
			mgr.syncCalibratedMountingMode(true)
			mgr.onYawReset()
			assertFalse(ledger.hasNonZeroComp, "Calibrated onYawReset must keep ledger om_yaw_comp == 0")
			assertFalse(ah.yawGaugeLedger?.hasNonZeroComp == true)
			assertFalse(bg.hasOmYawComp)

			// Mounting reset & full reset clear both mHat and om_yaw_comp
			mgr.syncCalibratedMountingMode(false)
			mgr.onYawReset()
			assertTrue(ledger.hasNonZeroComp)
			mgr.onMountingReset(yawResetIncluded = false)
			assertFalse(ledger.hasNonZeroComp)
			assertEquals(0.0, ledger.getMHatRad(OnlineMountingEstimator.SLOT_CHEST), 1e-9)

			// 2. Pre-BgRef decoupling: large BgRef yaw (+10 deg) with onlineAppliedYawDeg == 0 must produce
			//    strictly 0.000 deg Cue C torso pull in OnlineMountingEstimator.
			val strap = OnlineTrackerPositionEstimator()
			strap.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			val uSeed = Array(IkDefaults.TOTAL_EDGE_SLOTS) { e -> DoubleArray(6).also { strap.copyEdgePrior(e, it) } }
			val meSeed = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { 45.0 }
			strap.seedConvergedStrapsForReplay(uSeed, meSeed, doubleArrayOf(0.0, 0.25, 0.0))
			val bgDec = BackgroundReferenceEstimator(startBackgroundWorker = false)
			bgDec.setEnabledState(true)
			val ahDec = HeadingActuator(strap, null, null, bgDec)
			ahDec.setEnabledState(true)
			val bus = FrontEndSignalBus()
			val ps = PostureAndStandingState()
			ps.setExpectedEyeHeightM(1.65)
			val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult()
			bgRes.valid = true
			bgRes.solveSeq = 1L
			bgRes.rc = bgDec.currentRc
			bgRes.mountEpoch = bgDec.getCurrentMountEpoch()
			bgRes.solveEpoch = bgDec.solveEpoch()
			bgRes.tPubSec = 50.0
			bgRes.tSolveSec = 60.0
			for (k in 0 until 7) {
				bgRes.psiBgDeg[k] = 10.0
				bgRes.sigmaBgDeg[k] = 1.5
				bgRes.obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				bgRes.lsPub7x7[k * 7 + k] = 400.0
			}
			val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
			var tNs = 1_000_000_000L
			for (step in 0 until 500) {
				tNs += 20_000_000L
				val tSway = step * 0.02
				val axSway = (0.75 * sin(2.0 * PI * 1.15 * tSway)).toFloat()
				val azSway = (0.75 * sin(2.0 * PI * 1.15 * tSway + 0.5 * PI)).toFloat()
				skel.headTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.hipTracker?.let {
					it.setAcceleration(Vector3(axSway, 0f, azSway))
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.waistTracker?.let {
					it.setAcceleration(Vector3(axSway, 0f, azSway))
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.chestTracker?.let {
					it.setAcceleration(Vector3(axSway, 0f, azSway))
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.leftUpperLegTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.rightUpperLegTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.leftLowerLegTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.rightLowerLegTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.leftUpperArmTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				skel.rightUpperArmTracker?.let {
					it.dataTick()
					lastTickField.setLong(it, tNs)
				}
				bus.updateFromSkeleton(skel, tNs)
				ps.updateFromSkeleton(skel, tNs, bus, null)
				ahDec.ingestPreHeadingFromSkeleton(skel, tNs, bus, ps)
				ahDec.stepHeading(bgRes, 60.0 + step * 0.02, 0.02)
			}
			assertTrue(abs(ahDec.getAppliedYawDeg(OnlineMountingEstimator.SLOT_CHEST)) > 2.0, "Expected non-trivial BgRef applied yaw")
			assertEquals(0.0, ahDec.getOnlineAppliedYawDeg(OnlineMountingEstimator.SLOT_CHEST), 1e-9)

			val omDec = OnlineMountingEstimator()
			val bus2 = FrontEndSignalBus()
			val ps2 = PostureAndStandingState()
			ps2.setExpectedEyeHeightM(1.65)
			val rAdj = DoubleArray(81) { idx ->
				val m = idx % 9
				if (m == 0 || m == 4 || m == 8) 1.0 else 0.0
			}
			val aWorld = DoubleArray(27)
			val ages = DoubleArray(9)
			val pHmd = DoubleArray(3)
			val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			for (step in 0 until 400) {
				val t = step * 0.02
				val d = if (step == 0) 0.0 else 0.02
				pHmd[0] = 0.0
				pHmd[1] = 1.65
				pHmd[2] = -0.80 * t
				bus2.stepDirect(d, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
				ps2.stepFromRAdjAndBus(d, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus2)
				omDec.stepFromBus((t * 1e9).toLong() + 1_000_000_000L, bus2, ps2, ahDec)
			}
			ahDec.shutdown()
			bgDec.shutdown()
			for (k in 0 until 3) {
				assertEquals(
					0.0,
					omDec.getAppliedMountOffsetDeg(k),
					1e-6,
					"Pre-BgRef decoupling must hold torso slot $k at 0.000 deg despite large BgRef yaw",
				)
			}
			assertTrue(skel.hipBone.getLocalRotation().w.isFinite())
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testCalibratedSessionOmeLockAndInitStaleCleanup(@TempDir tmpDir: Path) {
		val (skel, mgr) = make9TrackerSkeleton(tmpDir, "cal_lock.yml")
		try {
			val om = mgr.onlineMounting
			val ledger = mgr.yawGaugeLedger
			val shift = mgr.sessionShiftDetector
			om.enabled = true
			var persistCalls = 0
			om.setPersistCallback { persistCalls++ }

			// 1. Calibrated mounting reset locks OME; stepFromBus is a strict no-op with 0 persistence.
			mgr.onMountingReset(yawResetIncluded = true, sharkCalibrated = true)
			assertTrue(om.calibratedMountingMode, "Calibrated mounting reset must lock OME")
			assertTrue(shift.enabled, "SessionShiftDetector must remain active when OME is calibrated-locked")

			val bus = FrontEndSignalBus()
			val ps = PostureAndStandingState().apply { setExpectedEyeHeightM(1.65) }
			val rAdj = DoubleArray(81)
			val aWorld = DoubleArray(27)
			val ages = DoubleArray(9) { 5.0 }
			val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
			val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val qTwist20 = quatRightMulY(Quaternion.IDENTITY, 20.0 * DEG_TO_RAD)
			for (step in 0 until 450) {
				val t = step * 0.02
				val dt = if (step == 0) 0.0 else 0.02
				pHmd[2] = if (step < 100) 0.0 else -0.65 * (t - 2.0)
				val phase = 2.0 * PI * 1.45 * max(0.0, t - 2.0)
				val qRTh = quatRightMulY(EulerAngles(EulerOrder.YZX, (0.48 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion(), 20.0 * DEG_TO_RAD)
				val qRSh = quatRightMulY(EulerAngles(EulerOrder.YZX, (-0.55 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion(), 20.0 * DEG_TO_RAD)
				val qLTh = quatRightMulY(EulerAngles(EulerOrder.YZX, (0.48 * sin(phase)).toFloat(), 0f, 0f).toQuaternion(), -20.0 * DEG_TO_RAD)
				val qLSh = quatRightMulY(EulerAngles(EulerOrder.YZX, (-0.55 * sin(phase)).toFloat(), 0f, 0f).toQuaternion(), -20.0 * DEG_TO_RAD)
				val qs = arrayOf(Quaternion.IDENTITY, Quaternion.IDENTITY, qTwist20, qLTh, qRTh, qLSh, qRSh, Quaternion.IDENTITY, Quaternion.IDENTITY)
				for (k in 0 until 9) IkMath.quatToMat3(qs[k], rAdj, k * 9)
				bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
				ps.stepFromRAdjAndBus(dt, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
				om.stepFromBus((t * 1e9).toLong() + 1_000_000_000L, bus, ps, null)
			}
			assertEquals(0.0, om.acceptedSec, 1e-9, "Calibrated-locked OME must accept 0.0 s")
			assertEquals(0, persistCalls, "Calibrated-locked OME must trigger 0 persist callbacks")
			for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
				assertEquals(0.0f, om.offsetsDeg[k], 1e-6f, "Calibrated-locked slot $k must stay 0.0 deg")
			}

			// 2. onYawReset keeps calibrated lock & latchYawComp == false; onFullReset & manual mount unlock it.
			mgr.onYawReset()
			assertTrue(om.calibratedMountingMode, "onYawReset must keep calibratedMountingMode == true")
			assertFalse(ledger.hasNonZeroComp, "Calibrated onYawReset must not latch om_yaw_comp")
			assertEquals(0.0f, om.getYawCompRad(OnlineMountingEstimator.SLOT_CHEST), 1e-6f)

			mgr.onFullReset()
			assertFalse(om.calibratedMountingMode, "onFullReset must unlock calibratedMountingMode")

			mgr.onMountingReset(yawResetIncluded = true, sharkCalibrated = true)
			assertTrue(om.calibratedMountingMode)
			mgr.onMountingReset(yawResetIncluded = false)
			assertFalse(om.calibratedMountingMode, "Manual onMountingReset must unlock calibratedMountingMode")
		} finally {
			mgr.shutdown()
		}

		// 3. IkHeadingManager.init() clears stale savedMountingOffsetsDeg when sharkMountingCalibrated=true,
		//    and preserves them when sharkMountingCalibrated=false.
		val calCfgPath = tmpDir.resolve("init_cal_true.yml")
		IkHeadingConfigManager(calCfgPath).save(
			IkHeadingConfig().apply {
				sharkMountingCalibrated = true
				savedMountingOffsetsDeg = arrayListOf(0.0, 25.0, -25.0, 0.0, 20.0, 0.0, 0.0)
				savedMountingTimestampMs = 123456789L
			},
		)
		val (_, mgrCal) = make9TrackerSkeleton(tmpDir, "init_cal_true.yml")
		try {
			assertTrue(mgrCal.onlineMounting.calibratedMountingMode)
			for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
				assertEquals(0.0f, mgrCal.onlineMounting.offsetsDeg[k], 1e-6f, "Init with sharkMountingCalibrated=true must clear slot $k")
			}
			val reloaded = IkHeadingConfigManager(calCfgPath).load()
			assertTrue(reloaded.savedMountingOffsetsDeg.isEmpty(), "Stale savedMountingOffsetsDeg must be cleared on disk")
			assertEquals(0L, reloaded.savedMountingTimestampMs, "Stale savedMountingTimestampMs must be cleared on disk")
		} finally {
			mgrCal.shutdown()
		}

		val uncalCfgPath = tmpDir.resolve("init_cal_false.yml")
		IkHeadingConfigManager(uncalCfgPath).save(
			IkHeadingConfig().apply {
				sharkMountingCalibrated = false
				savedMountingOffsetsDeg = arrayListOf(1.5, 12.0, -10.0, 2.0, 8.0, -3.0, 4.0)
				savedMountingTimestampMs = 987654321L
			},
		)
		val (_, mgrUncal) = make9TrackerSkeleton(tmpDir, "init_cal_false.yml")
		try {
			assertFalse(mgrUncal.onlineMounting.calibratedMountingMode)
			assertEquals(12.0f, mgrUncal.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_WAIST], 1e-4f)
			assertEquals(-10.0f, mgrUncal.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-4f)
			assertEquals(8.0f, mgrUncal.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_R_TH], 1e-4f)
			val reloadedUncal = IkHeadingConfigManager(uncalCfgPath).load()
			assertEquals(7, reloadedUncal.savedMountingOffsetsDeg.size, "Uncalibrated savedMountingOffsetsDeg must be preserved")
		} finally {
			mgrUncal.shutdown()
		}
		assertTrue(skel.hipBone.getLocalRotation().w.isFinite())
	}

	@Test
	fun testContractionSafeSlewRecoveryStaticHoldAndNoOutwardBlipRunaway() {
		val mEstField = OnlineMountingEstimator::class.java.getDeclaredField("mEst").apply { isAccessible = true }
		val mHatField = OnlineMountingEstimator::class.java.getDeclaredField("mHat").apply { isAccessible = true }
		val evField = OnlineMountingEstimator::class.java.getDeclaredField("evidenceS").apply { isAccessible = true }
		val minEvField = OnlineMountingEstimator::class.java.getDeclaredField("lastMinEvReq").apply { isAccessible = true }

		// Part A & B: Seed stale CHEST = -20 deg, snap mEst near 0 deg via brief clean forward bend,
		// verify static & seated hold (0.0000 deg), then verify active upright walk (!hasObs) unwinds cleanly to ~0 deg.
		val ome = OnlineMountingEstimator()
		assertTrue(ome.loadSavedOffsetsDeg(listOf(0.0, 0.0, -20.0, 0.0, 0.0, 0.0, 0.0)))
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState().apply { setExpectedEyeHeightM(1.65) }
		val rAdj = DoubleArray(81)
		val aWorld = DoubleArray(27)
		val ages = DoubleArray(9) { 5.0 }
		val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

		fun setIdentityAll() {
			for (k in 0 until 9) IkMath.quatToMat3(Quaternion.IDENTITY, rAdj, k * 9)
		}

		var step = 0
		fun runStep(dt: Double) {
			val t = step * 0.02
			bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
			ps.stepFromRAdjAndBus(dt, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
			ome.stepFromBus((t * 1e9).toLong() + 1_000_000_000L, bus, ps, null)
			step++
		}

		// Warmup upright standing (2 s)
		setIdentityAll()
		for (i in 0 until 100) runStep(if (i == 0) 0.0 else 0.02)

		// Brief forward bend (1.4 s held at -40 deg pitch, 0 deg mount error -> mEst snaps near 0, mHat still lags < -14 deg)
		for (i in 0 until 100) {
			val frac = when {
				i < 15 -> i / 15.0
				i < 85 -> 1.0
				else -> (100 - i) / 15.0
			}
			val qBend = EulerAngles(EulerOrder.YZX, (-0.70 * frac).toFloat(), 0f, 0f).toQuaternion()
			setIdentityAll()
			IkMath.quatToMat3(qBend, rAdj, OnlineMountingEstimator.SLOT_HIP * 9)
			IkMath.quatToMat3(qBend, rAdj, OnlineMountingEstimator.SLOT_WAIST * 9)
			IkMath.quatToMat3(qBend, rAdj, OnlineMountingEstimator.SLOT_CHEST * 9)
			pHmd[1] = 1.65 - 0.35 * frac
			pHmd[2] = -0.25 * frac
			runStep(0.02)
		}
		pHmd[1] = 1.65
		pHmd[2] = 0.0
		setIdentityAll()

		val mEstArr = mEstField.get(ome) as DoubleArray
		val mHatArr = mHatField.get(ome) as DoubleArray
		val evArr = evField.get(ome) as DoubleArray
		val chIdx = OnlineMountingEstimator.SLOT_CHEST
		assertTrue(abs(mEstArr[chIdx] * RAD_TO_DEG) < 3.0, "Expected brief bend to pull CHEST mEst near 0 (got ${mEstArr[chIdx] * RAD_TO_DEG})")
		val hatAfterBendDeg = mHatArr[chIdx] * RAD_TO_DEG
		assertTrue(hatAfterBendDeg < -14.0, "Expected CHEST mHat to still lag < -14 deg after brief bend (got $hatAfterBendDeg)")

		// (a1) Static standing for 6 s: mHat must hold strictly 0.0000 deg change
		for (i in 0 until 300) runStep(0.02)
		assertEquals(hatAfterBendDeg, mHatArr[chIdx] * RAD_TO_DEG, 1e-6, "Static standing must hold mHat strictly frozen")

		// (a2) Seated / low-height posture (hRatio < 0.55) with torso yaw wiggle: mHat must hold strictly 0.0000 deg change
		pHmd[1] = 0.85
		for (i in 0 until 200) {
			val qWig = EulerAngles(EulerOrder.YZX, 0f, (0.35 * sin(2.0 * PI * 0.8 * i * 0.02)).toFloat(), 0f).toQuaternion()
			setIdentityAll()
			IkMath.quatToMat3(qWig, rAdj, chIdx * 9)
			runStep(0.02)
		}
		assertEquals(hatAfterBendDeg, mHatArr[chIdx] * RAD_TO_DEG, 1e-6, "Low/seated posture must hold mHat strictly frozen")

		// (b) Active upright slow walk (0.35 m/s: > SLEW_ACTIVE_SPD_MIN=0.25, < SPD_MIN=0.48 => !hasObs) for 10 s:
		//     mHat must unwind all the way to ~0 deg cleanly.
		setIdentityAll()
		pHmd[1] = 1.65
		val zStart = pHmd[2]
		for (i in 0 until 500) {
			pHmd[2] = zStart - 0.35 * (i * 0.02)
			runStep(0.02)
		}
		assertTrue(abs(mHatArr[chIdx] * RAD_TO_DEG) <= 0.5, "Active upright walk must unwind stale CHEST mHat to <= 0.5 deg (got ${mHatArr[chIdx] * RAD_TO_DEG})")

		// (c) No outward blip runaway from mHat=0 (!slipActive) & opposite-sign unwind clamps at 0.0 deg
		val ome2 = OnlineMountingEstimator()
		val mEst2 = mEstField.get(ome2) as DoubleArray
		val mHat2 = mHatField.get(ome2) as DoubleArray
		val ev2 = evField.get(ome2) as DoubleArray
		val minEv2 = minEvField.get(ome2) as DoubleArray
		val bus2 = FrontEndSignalBus()
		val ps2 = PostureAndStandingState().apply { setExpectedEyeHeightM(1.65) }
		val p2 = doubleArrayOf(0.0, 1.65, 0.0)
		setIdentityAll()
		for (i in 0 until 100) {
			val dt = if (i == 0) 0.0 else 0.02
			bus2.stepDirect(dt, aWorld, rAdj, p2, qHmd, true, ages, 0.0)
			ps2.stepFromRAdjAndBus(dt, p2[0], p2[1], p2[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus2)
			ome2.stepFromBus((i * 0.02 * 1e9).toLong() + 1_000_000_000L, bus2, ps2, null)
		}
		// Inject outward blip on R_TH (mHat=0, mEst=+16, ev=1.4, !slipActive) and opposite-sign unwind on L_TH (mHat=+10, mEst=-4, ev=2.0)
		val rTh = OnlineMountingEstimator.SLOT_R_TH
		val lTh = OnlineMountingEstimator.SLOT_L_TH
		mHat2[rTh] = 0.0
		mEst2[rTh] = 16.0 * DEG_TO_RAD
		ev2[rTh] = 1.4
		minEv2[rTh] = 0.55
		mHat2[lTh] = 10.0 * DEG_TO_RAD
		mEst2[lTh] = -4.0 * DEG_TO_RAD
		ev2[lTh] = 2.0
		minEv2[lTh] = 0.55

		for (i in 100 until 500) {
			p2[2] = -0.35 * ((i - 100) * 0.02)
			bus2.stepDirect(0.02, aWorld, rAdj, p2, qHmd, true, ages, 0.0)
			ps2.stepFromRAdjAndBus(0.02, p2[0], p2[1], p2[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus2)
			ome2.stepFromBus((i * 0.02 * 1e9).toLong() + 1_000_000_000L, bus2, ps2, null)
		}
		assertEquals(0.0, mHat2[rTh] * RAD_TO_DEG, 1e-6, "Brief outward blip (!slipActive) must NOT slew mHat outward on !hasObs ticks")
		assertEquals(0.0, mHat2[lTh] * RAD_TO_DEG, 1e-6, "Opposite-sign unwind (!slipActive) must clamp cleanly at 0.0 deg without crossing zero")
		assertTrue(evArr[chIdx] >= 0.6)
	}

	@Test
	fun testLowExcitationThighDoesNotVetoCleanShinAndOffPlaneOrPokeStillRejects() {
		fun runLegSwingCase(shinWorldYawOffsetDeg: Double, pokeRightThigh: Boolean): FloatArray {
			val est = OnlineMountingEstimator()
			val bus = FrontEndSignalBus()
			val ps = PostureAndStandingState().apply { setExpectedEyeHeightM(1.65) }
			val rAdj = DoubleArray(81)
			val aWorld = DoubleArray(27)
			val ages = DoubleArray(9) { 5.0 }
			val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
			val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

			// 2 s upright warmup
			for (i in 0 until 100) {
				val dt = if (i == 0) 0.0 else 0.02
				for (k in 0 until 9) IkMath.quatToMat3(Quaternion.IDENTITY, rAdj, k * 9)
				bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
				ps.stepFromRAdjAndBus(dt, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
				est.stepFromBus((i * 0.02 * 1e9).toLong() + 1_000_000_000L, bus, ps, null)
			}

			// 10 s straight walk at 0.58 m/s:
			// R_TH amplitude 0.132 rad at 1.45 Hz -> l1Sqrt ~ 0.85 rad/s (0.70 < 0.85 < 1.00 = L1_TH_MIN)
			// R_SH amplitude -0.45 rad at 1.45 Hz -> l1Sqrt ~ 2.90 rad/s (> 1.35 = L1_SH_MIN), +15 deg mount offset
			for (i in 100 until 600) {
				val t = i * 0.02
				val phase = 2.0 * PI * 1.45 * (t - 2.0)
				pHmd[0] = 0.0
				pHmd[1] = 1.65 + 0.015 * sin(2.0 * phase)
				pHmd[2] = -0.58 * (t - 2.0)

				val qRTh = EulerAngles(EulerOrder.YZX, (0.132 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion()
				val qRShBase = EulerAngles(EulerOrder.YZX, (-0.45 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion()
				val qRShWorld = if (abs(shinWorldYawOffsetDeg) > 1e-6) {
					quatLeftMulY(shinWorldYawOffsetDeg * DEG_TO_RAD, qRShBase)
				} else {
					qRShBase
				}
				val qRSh = quatRightMulY(qRShWorld, 15.0 * DEG_TO_RAD)
				val qLTh = EulerAngles(EulerOrder.YZX, (0.45 * sin(phase)).toFloat(), 0f, 0f).toQuaternion()
				val qLSh = EulerAngles(EulerOrder.YZX, (-0.50 * sin(phase)).toFloat(), 0f, 0f).toQuaternion()

				val qs = arrayOf(Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, qLTh, qRTh, qLSh, qRSh, Quaternion.IDENTITY, Quaternion.IDENTITY)
				for (k in 0 until 9) {
					IkMath.quatToMat3(qs[k], rAdj, k * 9)
					ages[k] = 5.0
				}
				if (pokeRightThigh && i % 15 == 0) {
					ages[OnlineMountingEstimator.SLOT_R_TH] = 1e9
				}
				aWorld[6] = 0.0
				aWorld[7] = 0.35 * sin(phase)
				aWorld[8] = -0.45 * cos(phase)
				bus.stepDirect(0.02, aWorld, rAdj, pHmd, qHmd, true, ages, 0.0)
				ps.stepFromRAdjAndBus(0.02, pHmd[0], pHmd[1], pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, rAdj, true, bus)
				est.stepFromBus((t * 1e9).toLong() + 1_000_000_000L, bus, ps, null)
			}
			return est.offsetsDeg
		}

		// 1. Aligned world plane + soft R_TH (l1 ~ 0.85): R_SH adapts cleanly (> 5 deg), R_TH stays 0.0 deg
		val aligned = runLegSwingCase(shinWorldYawOffsetDeg = 0.0, pokeRightThigh = false)
		assertTrue(aligned[OnlineMountingEstimator.SLOT_R_SH] > 5.0f, "Clean R_SH must adapt despite low-l1 R_TH (got ${aligned[6]})")
		assertEquals(0.0f, aligned[OnlineMountingEstimator.SLOT_R_TH], 1e-4f, "Sub-threshold R_TH (l1 ~ 0.85 < 1.00) must not adapt itself")

		// 2. Off-plane R_SH (+30 deg world swing mismatch > 18 deg): R_SH must be rejected
		val offPlane = runLegSwingCase(shinWorldYawOffsetDeg = 30.0, pokeRightThigh = false)
		assertEquals(0.0f, offPlane[OnlineMountingEstimator.SLOT_R_SH], 1e-4f, "Off-plane R_SH (> 18 deg world mismatch) must stay 0.0 deg")

		// 3. Poked R_TH (repeated dropout cooldown): R_SH must be rejected
		val poked = runLegSwingCase(shinWorldYawOffsetDeg = 0.0, pokeRightThigh = true)
		assertEquals(0.0f, poked[OnlineMountingEstimator.SLOT_R_SH], 1e-4f, "Poked R_TH must veto R_SH adaptation")
	}
}

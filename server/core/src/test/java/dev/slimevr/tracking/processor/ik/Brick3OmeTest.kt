package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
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

		private fun make9TrackerSkeleton(tmpDir: Path): Pair<HumanSkeleton, IkHeadingManager> {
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
			val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("brick3_ome.yml"), startBackgroundWorker = false)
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
}

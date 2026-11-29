package dev.slimevr.unit

import dev.slimevr.config.LegTweaksConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.skeleton.LegTweaksBuffer
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerRole
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class LegTweaksSeatedKneeTest {

	companion object {
		private val OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14f,
			SkeletonConfigOffsets.NECK to 0.08f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.20f,
			SkeletonConfigOffsets.CHEST to 0.20f,
			SkeletonConfigOffsets.WAIST to 0.185f,
			SkeletonConfigOffsets.HIP to 0.041f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)

		private val REC_043013 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_043013.slimebin",
		)
		private val REC_031027 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_031027.slimebin",
		)
		private val REC_105837 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_105837.slimebin",
		)

		private fun pitchX(deg: Float): Quaternion = Quaternion.fromRotationVector(Math.toRadians(deg.toDouble()).toFloat(), 0f, 0f)

		private fun rollZ(deg: Float): Quaternion = Quaternion.fromRotationVector(0f, 0f, Math.toRadians(deg.toDouble()).toFloat())

		private data class Rig(
			val hpm: HumanPoseManager,
			val hmd: Tracker,
			val chest: Tracker,
			val waist: Tracker,
			val hip: Tracker,
			val lThigh: Tracker,
			val rThigh: Tracker,
			val lShin: Tracker,
			val rShin: Tracker,
			val lFoot: Tracker,
			val rFoot: Tracker,
		)

		private fun makeRig(preAdjustedReplay: Boolean = false): Rig {
			val positions = listOf(
				TrackerPosition.HEAD,
				TrackerPosition.CHEST,
				TrackerPosition.WAIST,
				TrackerPosition.HIP,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
				TrackerPosition.LEFT_FOOT,
				TrackerPosition.RIGHT_FOOT,
			)
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, pos ->
				val isHmd = pos == TrackerPosition.HEAD
				val t = Tracker(
					null,
					idx,
					"seat_test_$pos",
					"Seat Test $pos",
					pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					isComputed = false,
					allowReset = !preAdjustedReplay,
					allowMounting = false,
					trackRotDirection = false,
				).apply {
					status = TrackerStatus.OK
					if (preAdjustedReplay && !isHmd) {
						resetsHandler.mountingOrientation = Quaternion.IDENTITY
					}
					setRotation(Quaternion.IDENTITY)
					if (isHmd) position = Vector3(0f, 1.65f, 0f)
				}
				map[pos] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list, OFFSETS)
			hpm.skeleton.hasKneeTrackers = true
			hpm.skeleton.legTweaks.setConfig(LegTweaksConfig())
			hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, true)
			hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, true)
			hpm.setToggle(SkeletonConfigToggles.FOOT_PLANT, false)
			hpm.setToggle(SkeletonConfigToggles.TOE_SNAP, false)
			hpm.skeleton.legTweaks.setStepDtOverrideForTest(0.02f)
			return Rig(
				hpm = hpm,
				hmd = map[TrackerPosition.HEAD]!!,
				chest = map[TrackerPosition.CHEST]!!,
				waist = map[TrackerPosition.WAIST]!!,
				hip = map[TrackerPosition.HIP]!!,
				lThigh = map[TrackerPosition.LEFT_UPPER_LEG]!!,
				rThigh = map[TrackerPosition.RIGHT_UPPER_LEG]!!,
				lShin = map[TrackerPosition.LEFT_LOWER_LEG]!!,
				rShin = map[TrackerPosition.RIGHT_LOWER_LEG]!!,
				lFoot = map[TrackerPosition.LEFT_FOOT]!!,
				rFoot = map[TrackerPosition.RIGHT_FOOT]!!,
			)
		}

		private fun maxSkeletonLegStretchMm(hpm: HumanPoseManager): Float {
			val s = hpm.skeleton
			val dLTh = abs((s.leftUpperLegBone.getTailPosition() - s.leftUpperLegBone.getPosition()).len() - s.leftUpperLegBone.length)
			val dRTh = abs((s.rightUpperLegBone.getTailPosition() - s.rightUpperLegBone.getPosition()).len() - s.rightUpperLegBone.length)
			val dLSh = abs((s.leftLowerLegBone.getTailPosition() - s.leftLowerLegBone.getPosition()).len() - s.leftLowerLegBone.length)
			val dRSh = abs((s.rightLowerLegBone.getTailPosition() - s.rightLowerLegBone.getPosition()).len() - s.rightLowerLegBone.length)
			return max(max(dLTh, dRTh), max(dLSh, dRSh)) * 1000f
		}

		private fun stepFrame(rig: Rig) {
			rig.hpm.update()
		}
	}

	private val createdManagers = ArrayList<HumanPoseManager>()

	private fun newRig(preAdjustedReplay: Boolean = false): Rig = makeRig(preAdjustedReplay).also {
		createdManagers.add(it.hpm)
	}

	@AfterEach
	fun tearDownManagers() {
		for (hpm in createdManagers) {
			hpm.skeleton.ikHeadingManager.shutdown()
		}
		createdManagers.clear()
	}

	@Test
	fun chairSitAndCrossedSitDisableKneeOvershootWithZeroBoneStretch() {
		val rig = newRig()
		val skel = rig.hpm.skeleton
		val lt = skel.legTweaks
		val standHmdY = rig.hpm.userHeightFromConfig

		// Calibrate standing floor
		rig.hmd.position = Vector3(0f, standHmdY, 0f)
		stepFrame(rig)
		skel.resetTrackersFull("test-stand")
		repeat(5) { stepFrame(rig) }
		assertTrue(lt.isStandingActiveForTest(), "Standing baseline must keep LegTweaks active")
		assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)

		// Transition into realistic office chair sitting: hip still > 35% of standing height
		// (so stock STANDING_CUTOFF_VERTICAL = 0.65f falsely stayed true!)
		val seatHmdY = standHmdY - 0.36f
		val thSitQ = pitchX(82f)
		val shSitQ = pitchX(6f)
		rig.hmd.position = Vector3(0f, seatHmdY, 0f)
		rig.lThigh.setRotation(thSitQ)
		rig.rThigh.setRotation(thSitQ)
		rig.lShin.setRotation(shSitQ)
		rig.rShin.setRotation(shSitQ)

		// Run 0.5 s at dt = 0.02 s -> standingBlend ramps down smoothly to 0
		repeat(25) { stepFrame(rig) }
		assertFalse(lt.isStandingActiveForTest(), "Chair sit with horizontal thighs must deactivate LegTweaks")
		assertEquals(0.0f, lt.getStandingBlendForTest(), 1e-4f)
		assertEquals(LegTweaksBuffer.UNLOCKED, lt.bufferHead.leftLegState)
		assertEquals(LegTweaksBuffer.UNLOCKED, lt.bufferHead.rightLegState)

		// Inject hip/foot lateral sway & knee swings while seated: knees must match raw FK exactly (0 overshoot!)
		val cKneeL = rig.hpm.getComputedTracker(TrackerRole.LEFT_KNEE)
		val cKneeR = rig.hpm.getComputedTracker(TrackerRole.RIGHT_KNEE)
		val cFootL = rig.hpm.getComputedTracker(TrackerRole.LEFT_FOOT)
		val cFootR = rig.hpm.getComputedTracker(TrackerRole.RIGHT_FOOT)
		var maxKneeDiffM = 0f
		var maxFootDiffM = 0f
		var maxStretchMm = 0f
		for (k in 0 until 20) {
			val phase = k * 0.25f
			rig.hmd.position = Vector3(0.04f * sin(phase), seatHmdY, 0.05f * cos(phase))
			rig.lThigh.setRotation(pitchX(80f + 12f * sin(phase)))
			rig.rThigh.setRotation(pitchX(78f - 10f * cos(phase)))
			rig.lShin.setRotation(pitchX(5f + 15f * sin(phase)))
			rig.rShin.setRotation(pitchX(-8f + 10f * cos(phase)))
			stepFrame(rig)

			val fkKneeL = skel.leftKneeTrackerBone.getTailPosition()
			val fkKneeR = skel.rightKneeTrackerBone.getTailPosition()
			val fkFootL = skel.leftFootTrackerBone.getTailPosition()
			val fkFootR = skel.rightFootTrackerBone.getTailPosition()
			maxKneeDiffM = max(maxKneeDiffM, (cKneeL.position - fkKneeL).len())
			maxKneeDiffM = max(maxKneeDiffM, (cKneeR.position - fkKneeR).len())
			maxFootDiffM = max(maxFootDiffM, (cFootL.position - fkFootL).len())
			maxFootDiffM = max(maxFootDiffM, (cFootR.position - fkFootR).len())
			maxStretchMm = max(maxStretchMm, maxSkeletonLegStretchMm(rig.hpm))
		}
		assertTrue(maxKneeDiffM < 1e-5f, "Seated knees must match exact raw FK with 0 overshoot, diff=${maxKneeDiffM}m")
		assertTrue(maxFootDiffM < 1e-5f, "Seated feet must match exact raw FK without skating/clipping, diff=${maxFootDiffM}m")
		assertTrue(maxStretchMm < 1e-4f, "Seated leg stretch must be 0.000000 mm, got $maxStretchMm mm")

		// Crossed / single-leg-extended chair sit
		rig.hmd.position = Vector3(0f, seatHmdY, 0f)
		rig.lThigh.setRotation(pitchX(82f))
		rig.lShin.setRotation(rollZ(55f)) // crossed shin horizontally across other knee
		rig.rThigh.setRotation(pitchX(50f))
		rig.rShin.setRotation(pitchX(-5f))
		repeat(15) { stepFrame(rig) }
		assertFalse(lt.isStandingActiveForTest(), "Crossed chair sit must stay disengaged")
		assertEquals(0.0f, lt.getStandingBlendForTest(), 1e-4f)

		// Seated floor/yaw reset (preserving seated limb orientation) must remain disengaged
		skel.resetTrackersYaw("test-seated-yaw-reset")
		lt.resetFloorLevel()
		lt.resetBuffer()
		repeat(5) { stepFrame(rig) }
		assertFalse(lt.isStandingActiveForTest(), "Resetting floor level while chair-seated must stay disengaged")
		assertEquals(0.0f, lt.getStandingBlendForTest(), 1e-4f)
	}

	@Test
	fun sitToStandAndStandToSitTransitionsAreSmoothWithoutSnaps() {
		val rig = newRig()
		val skel = rig.hpm.skeleton
		val lt = skel.legTweaks
		val standHmdY = rig.hpm.userHeightFromConfig
		val cKneeL = rig.hpm.getComputedTracker(TrackerRole.LEFT_KNEE)

		// Calibrate standing
		rig.hmd.position = Vector3(0f, standHmdY, 0f)
		stepFrame(rig)
		skel.resetTrackersFull("test-trans")
		repeat(5) { stepFrame(rig) }
		assertTrue(lt.isStandingActiveForTest())

		// Lock left foot on ground and move hip/knee slightly so skating correction holds nonzero foot XZ delta
		rig.hmd.position = Vector3(0.05f, standHmdY, 0.04f)
		stepFrame(rig)
		rig.hmd.position = Vector3(0.06f, standHmdY, 0.05f)
		stepFrame(rig)

		// Smooth stand -> chair sit over 50 frames with planted feet (hip translates back onto chair while lowering)
		var prevKneeL = cKneeL.position
		var prevFkKneeL = skel.leftKneeTrackerBone.getTailPosition()
		var maxExcessStepM = 0f
		var prevBlend = lt.getStandingBlendForTest()
		val thighLen = skel.leftUpperLegBone.length
		val seatDrop = 0.38f

		for (i in 1..50) {
			val u = (i / 30f).coerceAtMost(1f)
			val thDeg = 80f * u
			val hipBackZ = thighLen * sin(Math.toRadians(thDeg.toDouble())).toFloat()
			rig.hmd.position = Vector3(0.06f, standHmdY - u * seatDrop, 0.05f + hipBackZ)
			rig.lThigh.setRotation(pitchX(thDeg))
			rig.rThigh.setRotation(pitchX(thDeg))
			rig.lShin.setRotation(pitchX(4f * u))
			rig.rShin.setRotation(pitchX(4f * u))
			stepFrame(rig)

			val curBlend = lt.getStandingBlendForTest()
			assertTrue(curBlend <= prevBlend + 1e-5f, "standingBlend must decrease monotonically during stand-to-sit")
			prevBlend = curBlend

			val curKneeL = cKneeL.position
			val curFkKneeL = skel.leftKneeTrackerBone.getTailPosition()
			val outStep = (curKneeL - prevKneeL).len()
			val fkStep = (curFkKneeL - prevFkKneeL).len()
			if (outStep - fkStep > 0.012f) {
				println(
					"  [s2s i=$i] blend=${"%.3f".format(curBlend)} stL=${lt.bufferHead.leftLegState} " +
						"err=${"%.4f".format((curKneeL - curFkKneeL).len())} ex=${"%.4f".format(outStep - fkStep)}",
				)
			}
			maxExcessStepM = max(maxExcessStepM, outStep - fkStep)
			prevKneeL = curKneeL
			prevFkKneeL = curFkKneeL
			assertTrue(maxSkeletonLegStretchMm(rig.hpm) < 1e-3f)
		}
		assertFalse(lt.isStandingActiveForTest())
		assertEquals(0.0f, lt.getStandingBlendForTest(), 1e-4f)
		assertTrue(maxExcessStepM < 0.015f, "Stand-to-sit must have zero unlock snap, excess step=${maxExcessStepM * 100f} cm")

		// Smooth sit -> stand over 50 frames (ramp 0..1 then settle)
		prevBlend = lt.getStandingBlendForTest()
		maxExcessStepM = 0f
		for (i in 1..50) {
			val u = (1f - i / 35f).coerceAtLeast(0f)
			val thDeg = 80f * u
			val hipBackZ = thighLen * sin(Math.toRadians(thDeg.toDouble())).toFloat()
			rig.hmd.position = Vector3(0.06f, standHmdY - u * seatDrop, 0.05f + hipBackZ)
			rig.lThigh.setRotation(pitchX(thDeg))
			rig.rThigh.setRotation(pitchX(thDeg))
			rig.lShin.setRotation(pitchX(4f * u))
			rig.rShin.setRotation(pitchX(4f * u))
			stepFrame(rig)

			val curBlend = lt.getStandingBlendForTest()
			assertTrue(curBlend >= prevBlend - 1e-5f, "standingBlend must increase monotonically during sit-to-stand")
			prevBlend = curBlend

			val curKneeL = cKneeL.position
			val curFkKneeL = skel.leftKneeTrackerBone.getTailPosition()
			val outStep = (curKneeL - prevKneeL).len()
			val fkStep = (curFkKneeL - prevFkKneeL).len()
			if (outStep - fkStep > 0.012f) {
				println(
					"  [s2s i=$i] blend=${"%.3f".format(curBlend)} stL=${lt.bufferHead.leftLegState} " +
						"err=${"%.4f".format((curKneeL - curFkKneeL).len())} ex=${"%.4f".format(outStep - fkStep)}",
				)
			}
			maxExcessStepM = max(maxExcessStepM, outStep - fkStep)
			prevKneeL = curKneeL
			prevFkKneeL = curFkKneeL
			assertTrue(maxSkeletonLegStretchMm(rig.hpm) < 1e-3f)
		}
		assertTrue(lt.isStandingActiveForTest(), "Sit-to-stand must re-engage standing cleanly")
		assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)
		assertTrue(maxExcessStepM < 0.015f, "Sit-to-stand must transition smoothly without snap, excess step=${maxExcessStepM * 100f} cm")
	}

	@Test
	fun standingWalkHighKneeRaiseAndDynamicSquatRemainActive() {
		val rig = newRig()
		val skel = rig.hpm.skeleton
		val lt = skel.legTweaks
		val standHmdY = rig.hpm.userHeightFromConfig

		rig.hmd.position = Vector3(0f, standHmdY, 0f)
		stepFrame(rig)
		skel.resetTrackersFull("test-walk")
		repeat(5) { stepFrame(rig) }
		assertTrue(lt.isStandingActiveForTest())
		assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)

		// 1. Standing walking swing
		for (k in 0 until 20) {
			val ph = k * 0.35f
			rig.hmd.position = Vector3(0.02f * sin(ph), standHmdY - 0.02f * abs(sin(ph)), 0.08f * ph)
			rig.lThigh.setRotation(pitchX(25f * sin(ph)))
			rig.rThigh.setRotation(pitchX(-25f * sin(ph)))
			rig.lShin.setRotation(pitchX(-20f * max(0f, -sin(ph))))
			rig.rShin.setRotation(pitchX(-20f * max(0f, sin(ph))))
			stepFrame(rig)
			assertTrue(lt.isStandingActiveForTest(), "Walking must remain active")
			assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)
		}

		// 2. Standing high knee raise: left thigh horizontal, right support leg near vertical
		rig.hmd.position = Vector3(0f, standHmdY, 0f)
		rig.lThigh.setRotation(pitchX(90f))
		rig.lShin.setRotation(pitchX(0f))
		rig.rThigh.setRotation(pitchX(2f))
		rig.rShin.setRotation(pitchX(0f))
		repeat(15) {
			stepFrame(rig)
			assertTrue(lt.isStandingActiveForTest(), "Standing high knee raise must remain active")
			assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)
		}

		// 3. Athletic ski/mounting squat (hipRatio ~ 0.72, thigh ~ 58 deg forward -> thY ~ 0.53)
		rig.hmd.position = Vector3(0f, standHmdY - 0.25f, 0f)
		rig.lThigh.setRotation(pitchX(58f))
		rig.rThigh.setRotation(pitchX(58f))
		rig.lShin.setRotation(pitchX(-22f))
		rig.rShin.setRotation(pitchX(-22f))
		repeat(15) {
			stepFrame(rig)
			assertTrue(lt.isStandingActiveForTest(), "Standing ski squat must remain active")
			assertEquals(1.0f, lt.getStandingBlendForTest(), 1e-4f)
		}

		// 4. Planted stationary standing stance verifies skating foot lock still engages normally
		rig.hmd.position = Vector3(0f, standHmdY, 0f)
		rig.lThigh.setRotation(Quaternion.IDENTITY)
		rig.rThigh.setRotation(Quaternion.IDENTITY)
		rig.lShin.setRotation(Quaternion.IDENTITY)
		rig.rShin.setRotation(Quaternion.IDENTITY)
		repeat(4) { stepFrame(rig) }
		assertTrue(lt.isStandingActiveForTest())
		assertEquals(LegTweaksBuffer.LOCKED, lt.bufferHead.leftLegState, "Standing stationary foot lock must still engage")
	}

	private fun replayCapture(
		rig: Rig,
		sl: Session10HardeningTest.Companion.SlimebinSlice,
		tStart: Double,
		tEnd: Double,
		calWindowStart: Double? = null,
	): Pair<Float, Float> {
		var prevT = sl.t.first()
		var prevRc = sl.rc.first()
		var didCal = false
		var nWin = 0
		var nActive = 0
		var maxStretchMm = 0f
		val lt = rig.hpm.skeleton.legTweaks

		for (idx in sl.t.indices) {
			val tS = sl.t[idx]
			val rc = sl.rc[idx]
			val dt = (tS - prevT).toFloat().coerceIn(0.002f, 0.05f)
			prevT = tS
			lt.setStepDtOverrideForTest(dt)
			rig.hmd.position = sl.pHmd[idx]
			rig.hmd.setRotation(sl.qHmd[idx])
			val qf = sl.qAdjFlat[idx]
			fun qSlot(j: Int): Quaternion = Quaternion(qf[j * 4 + 3], qf[j * 4 + 0], qf[j * 4 + 1], qf[j * 4 + 2]).unit()
			rig.hip.setRotation(qSlot(0))
			rig.waist.setRotation(qSlot(1))
			rig.chest.setRotation(qSlot(2))
			rig.lThigh.setRotation(qSlot(3))
			rig.rThigh.setRotation(qSlot(4))
			rig.lShin.setRotation(qSlot(5))
			rig.rShin.setRotation(qSlot(6))
			val aw = sl.aWorldAll[idx]
			rig.lShin.setAcceleration(Vector3(aw[5 * 3 + 0].toFloat(), aw[5 * 3 + 1].toFloat(), aw[5 * 3 + 2].toFloat()))
			rig.rShin.setAcceleration(Vector3(aw[6 * 3 + 0].toFloat(), aw[6 * 3 + 1].toFloat(), aw[6 * 3 + 2].toFloat()))
			val simNs = 1_000_000_000_000L + (tS * 1e9).toLong()
			if (!didCal && ((calWindowStart == null && idx == 0) || (calWindowStart != null && tS >= calWindowStart))) {
				didCal = true
				rig.hpm.skeleton.updatePose(simNs)
				lt.resetFloorLevel()
				lt.resetBuffer()
			} else if (rc != prevRc) {
				lt.resetFloorLevel()
				lt.resetBuffer()
			}
			prevRc = rc
			rig.hpm.skeleton.updatePose(simNs)
			if (tS in tStart..tEnd) {
				nWin++
				if (lt.isStandingActiveForTest()) nActive++
				maxStretchMm = max(maxStretchMm, maxSkeletonLegStretchMm(rig.hpm))
			}
		}
		val activeFrac = if (nWin > 0) nActive.toFloat() / nWin.toFloat() else 0f
		return activeFrac to maxStretchMm
	}

	@Test
	fun realRecordingsSeatedSitWalkAndKneeRaiseParity() {
		assumeTrue(
			REC_043013.exists() && REC_031027.exists() && REC_105837.exists(),
			"Local real .slimebin captures not present",
		)

		// 1. 043013: Init Sit (0..44 s), Walk (48..56 s), Sit KneeSwing (72..80 & 100..124 s, skipping brief 91..93 s stand), Sit2 (212..232 s)
		val f0430 = Session10HardeningTest.loadSlimebinSlice(REC_043013, 0.0, 233.0, stride = 4)
		val (actInitSit, stInitSit) = replayCapture(newRig(true), f0430, 1.0, 43.0)
		val (actWalk0430, _) = replayCapture(newRig(true), f0430, 48.0, 56.0, calWindowStart = 48.0)
		val (actSitSwing1, stSwing1) = replayCapture(newRig(true), f0430, 72.0, 80.0, calWindowStart = 48.0)
		val (actSitSwing2, stSwing2) = replayCapture(newRig(true), f0430, 100.0, 124.0, calWindowStart = 48.0)
		val (actSit2, stSit2) = replayCapture(newRig(true), f0430, 212.0, 232.0, calWindowStart = 140.0)
		println(
			"[Fix6 043013] initSit=${"%.3f".format(actInitSit)}, walk=${"%.3f".format(actWalk0430)}, " +
				"sitSwing1=${"%.3f".format(actSitSwing1)}, sitSwing2=${"%.3f".format(actSitSwing2)}, sit2=${"%.3f".format(actSit2)}",
		)
		assertTrue(actInitSit < 0.02f, "043013 Init_Sit must disengage cleanly, active=$actInitSit")
		assertTrue(actWalk0430 > 0.95f, "043013 standing walk must stay active, active=$actWalk0430")
		assertTrue(actSitSwing1 < 0.02f, "043013 Sit_KneeSwing1 (72..80) must stay disengaged, active=$actSitSwing1")
		assertTrue(actSitSwing2 < 0.02f, "043013 Sit_KneeSwing2 (100..124) must stay disengaged, active=$actSitSwing2")
		assertTrue(actSit2 < 0.02f, "043013 Sit2 must stay disengaged, active=$actSit2")
		assertTrue(max(max(stInitSit, stSwing1), max(stSwing2, stSit2)) < 1e-3f, "Bone stretch must stay < 1e-3 mm")

		// 2. 031027: Chair Sit1 (655..818 s) and Standing + KneeRaise (2838..2943 s)
		val f0310 = Session10HardeningTest.loadSlimebinSlice(REC_031027, 20.0, 820.0, stride = 6)
		val (actSit0310, st0310) = replayCapture(newRig(true), f0310, 656.0, 818.0, calWindowStart = 25.0)
		assertTrue(actSit0310 < 0.02f, "031027 Sit1 must disengage cleanly, active=$actSit0310")
		assertTrue(st0310 < 1e-3f)

		val f0310Kr = Session10HardeningTest.loadSlimebinSlice(REC_031027, 2825.0, 2945.0, stride = 4)
		val (actKr1, _) = replayCapture(newRig(true), f0310Kr, 2869.0, 2876.0, calWindowStart = 2838.0)
		val (actKr2, _) = replayCapture(newRig(true), f0310Kr, 2933.0, 2943.0, calWindowStart = 2838.0)
		println("[Fix6 031027] sit1=${"%.3f".format(actSit0310)}, kr1=${"%.3f".format(actKr1)}, kr2=${"%.3f".format(actKr2)}")
		assertTrue(actKr1 > 0.98f, "031027 KneeRaise1 must stay standing-active, active=$actKr1")
		assertTrue(actKr2 > 0.98f, "031027 KneeRaise2 must stay standing-active, active=$actKr2")

		// 3. 105837: Walk (15..114 s) + SkiSquat (137.4..145.6 s) must stay 100% standing-active
		val f1058 = Session10HardeningTest.loadSlimebinSlice(REC_105837, 0.0, 148.0, stride = 4)
		val (actWalk1058, _) = replayCapture(newRig(true), f1058, 15.0, 114.0, calWindowStart = 2.0)
		val (actSki1058, _) = replayCapture(newRig(true), f1058, 137.4, 145.6, calWindowStart = 2.0)
		println("[Fix6 105837] walk=${"%.3f".format(actWalk1058)}, skiMount=${"%.3f".format(actSki1058)}")
		assertTrue(actWalk1058 > 0.98f, "105837 Walk must stay active, active=$actWalk1058")
		assertTrue(actSki1058 > 0.98f, "105837 SkiMount squat must stay active, active=$actSki1058")
	}
}

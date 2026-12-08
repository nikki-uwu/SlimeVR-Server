package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor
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
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Targeted regression suite for Fix #2A (TrackerAccelPolarityMonitor) and Fix #3 (AnalyticalSmoothSpine).
 *
 * Invariants verified:
 *  - Fix #2A: Stage-2 mutual-excitation & amplitude-ratio gate blocks uncoupled seated chair kicks
 *    from burning the 300-sample Stage-2 budget into STAGE_UNRESOLVABLE; cooldown-paced re-probing
 *    recovers from STAGE_UNRESOLVABLE and commits exact Rz(180) once clean upright walking resumes,
 *    while planted-shin squats yield 0 Stage-1 false positives and genuinely corrupt non-O24 sensors
 *    stay safely quarantined (trusted = false, op = 0).
 *  - Fix #3: AnalyticalSmoothSpine uses true hasSeparateWaist = (hipLive != null && waistLive != null)
 *    so 6T WAIST+CHEST matches 6T HIP+CHEST bit-for-bit, guards every tracker read with
 *    status.sendData (disengaging cleanly on L_SH 5T dropouts), and guards against
 *    hmdRecenterGuard.isStabilizing with smooth ramp-back and 0.000000 mm bone stretch.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB heap.
 */
class FriendPolarityAndSpineFixesTest {

	companion object {
		private val CORE_6T_HIP_CHEST = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private val CORE_6T_WAIST_CHEST = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private fun eulerDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

		private fun makeTracker(id: Int, pos: TrackerPosition): Tracker {
			val isHmd = (pos == TrackerPosition.HEAD)
			return Tracker(
				device = null,
				id = id,
				name = "fix_${pos.name}",
				displayName = "Fix ${pos.name}",
				trackerPosition = pos,
				hasPosition = isHmd,
				hasRotation = true,
				hasAcceleration = !isHmd,
				isComputed = isHmd,
				allowReset = false,
				allowMounting = false,
				allowVelocity = isHmd,
				isHmd = isHmd,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
				if (isHmd) {
					position = Vector3(0f, 1.65f, 0f)
				}
			}
		}

		private fun makeRig(
			positions: List<TrackerPosition>,
			extSpine: Boolean = false,
			extPelvis: Boolean = false,
		): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, p ->
				val tr = makeTracker(idx + 1, p)
				map[p] = tr
				list.add(tr)
			}
			val hpm = HumanPoseManager(list)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, extSpine)
			skel.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, extPelvis)
			skel.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = false,
					onlineMountingEnabled = false,
					rigidSpineIkEnabled = true,
					poseDisagreementGuardEnabled = false,
				),
			)
			return skel to map
		}

		private fun maxBoneStretchMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone,
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.chestTrackerBone,
				skel.waistBone,
				skel.hipBone,
				skel.leftUpperLegBone,
				skel.rightUpperLegBone,
				skel.leftLowerLegBone,
				skel.rightLowerLegBone,
			)
			var mx = 0.0
			for (b in bones) {
				val h = b.getPosition()
				val t = b.getTailPosition()
				assertTrue(h.x.isFinite() && h.y.isFinite() && h.z.isFinite())
				assertTrue(t.x.isFinite() && t.y.isFinite() && t.z.isFinite())
				mx = max(mx, abs((t - h).len() - b.length).toDouble() * 1000.0)
			}
			return mx
		}

		private fun quatInvRotate(q: Quaternion, vx: Double, vy: Double, vz: Double): DoubleArray {
			val qi = q.inv().unit()
			val res = qi.sandwich(Vector3(vx.toFloat(), vy.toFloat(), vz.toFloat()))
			return doubleArrayOf(res.x.toDouble(), res.y.toDouble(), res.z.toDouble())
		}
	}

	@Test
	fun fix2a_polaritySeatedKicksAndUnresolvableReprobeConfirmRz180() {
		val mon = TrackerAccelPolarityMonitor()
		val dt = 0.02
		val dtNs = 20_000_000L
		var nowNs = 1_000_000_000L

		val slots6t = intArrayOf(0, 2, 3, 4, 5, 6)
		val mask6t = (1 shl 0) or (1 shl 2) or (1 shl 3) or (1 shl 4) or (1 shl 5) or (1 shl 6)
		val qBase = Array(9) { s ->
			if (s in slots6t) eulerDeg(7.0 - 1.5 * s, 28.0 * s, -5.0 + s) else Quaternion.IDENTITY
		}
		val qRaw36 = DoubleArray(36)
		val qWf36 = DoubleArray(36)
		val qWfTwist36 = DoubleArray(36)
		for (s in 0 until 9) {
			val q = qBase[s]
			qRaw36[s * 4 + 0] = q.x.toDouble()
			qRaw36[s * 4 + 1] = q.y.toDouble()
			qRaw36[s * 4 + 2] = q.z.toDouble()
			qRaw36[s * 4 + 3] = q.w.toDouble()
			qWf36[s * 4 + 3] = 1.0
			qWfTwist36[s * 4 + 3] = 1.0
		}
		val qTwist80 = eulerDeg(0.0, 80.0, 0.0)
		qWfTwist36[0] = qTwist80.x.toDouble()
		qWfTwist36[1] = qTwist80.y.toDouble()
		qWfTwist36[2] = qTwist80.z.toDouble()
		qWfTwist36[3] = qTwist80.w.toDouble()

		val pHmd3 = DoubleArray(3)
		val qHmd4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val aSens27 = DoubleArray(27)
		val aWorldSlots = DoubleArray(27)
		val tmpO24 = DoubleArray(3)

		fun feedStep(px: Double, py: Double, pz: Double, qWfReport: DoubleArray = qWf36) {
			pHmd3[0] = px
			pHmd3[1] = py
			pHmd3[2] = pz
			aSens27.fill(0.0)
			for (s in slots6t) {
				// True world accel -> sensor-local accel using true identity world fix
				val sv = quatInvRotate(qBase[s], aWorldSlots[s * 3], aWorldSlots[s * 3 + 1], aWorldSlots[s * 3 + 2])
				if (s == 0) {
					IkDefaults.applyO24Into(IkDefaults.O24_RZ_180, sv[0], sv[1], sv[2], tmpO24, 0)
					aSens27[0] = tmpO24[0]
					aSens27[1] = tmpO24[1]
					aSens27[2] = tmpO24[2]
				} else {
					aSens27[s * 3 + 0] = sv[0]
					aSens27[s * 3 + 1] = sv[1]
					aSens27[s * 3 + 2] = sv[2]
				}
			}
			mon.ingestDirect(nowNs, pHmd3, qHmd4, true, qRaw36, aSens27, mask6t, mask6t, qWfReport, mask6t)
			nowNs += dtNs
		}

		val wy = 2.0 * PI * 1.25
		val wx = 2.0 * PI * 0.95
		val wz = 2.0 * PI * 1.10

		// Phase 1: 2 bouts -> HIP enters STAGE_QUARANTINED with candidate Rz(180)
		var tCur = 0.0
		var quarantined = false
		for (step in 0 until 800) {
			tCur = step * dt
			val active = (tCur in 1.0..4.5) || (tCur in 8.0..15.0)
			val axM = if (active) 0.09 else 0.0
			val ayM = if (active) 0.12 else 0.0
			val azM = if (active) 0.08 else 0.0
			val axW = -axM * wx * wx * sin(wx * tCur)
			val ayW = -ayM * wy * wy * sin(wy * tCur)
			val azW = -azM * wz * wz * sin(wz * tCur)
			for (s in slots6t) {
				aWorldSlots[s * 3 + 0] = axW
				aWorldSlots[s * 3 + 1] = ayW
				aWorldSlots[s * 3 + 2] = azW
			}
			feedStep(axM * sin(wx * tCur), 1.65 + ayM * sin(wy * tCur), azM * sin(wz * tCur))
			if (mon.getStage(0) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				quarantined = true
				break
			}
		}
		assertTrue(quarantined, "HIP with Rz(180) must enter STAGE_QUARANTINED")
		assertEquals(IkDefaults.O24_RZ_180, mon.getCandidateOp(0))
		assertFalse(mon.isSlotTrusted(0))

		// Phase 2: 10 s chair kicks (L_THIGH kicks vigorously while HIP sits nearly still)
		for (k in 0 until 500) {
			tCur += dt
			aWorldSlots.fill(0.0)
			aWorldSlots[0] = 0.12 * sin(wy * tCur)
			aWorldSlots[1] = 0.10 * cos(wx * tCur)
			aWorldSlots[2] = 0.08 * sin(wz * tCur)
			aWorldSlots[3 * 3 + 0] = 2.2 * sin(wy * tCur)
			aWorldSlots[3 * 3 + 1] = 1.5 * cos(wy * tCur)
			aWorldSlots[3 * 3 + 2] = 1.8 * sin(wz * tCur)
			aWorldSlots[5 * 3 + 0] = aWorldSlots[3 * 3 + 0] * 1.4
			aWorldSlots[5 * 3 + 1] = aWorldSlots[3 * 3 + 1] * 1.4
			aWorldSlots[5 * 3 + 2] = aWorldSlots[3 * 3 + 2] * 1.4
			feedStep(0.0, 1.05, 0.0)
		}
		assertEquals(
			TrackerAccelPolarityMonitor.STAGE_QUARANTINED,
			mon.getStage(0),
			"Uncoupled seated chair kicks must not burn Stage-2 budget into STAGE_UNRESOLVABLE",
		)

		// Phase 3: 8 s yaw-twisted sway -> enters STAGE_UNRESOLVABLE safely (trusted = false)
		for (k in 0 until 420) {
			tCur += dt
			val axW = -0.08 * wx * wx * sin(wx * tCur)
			val ayW = -0.02 * wy * wy * sin(wy * tCur)
			val azW = -0.08 * wz * wz * sin(wz * tCur)
			for (s in slots6t) {
				aWorldSlots[s * 3 + 0] = axW
				aWorldSlots[s * 3 + 1] = ayW
				aWorldSlots[s * 3 + 2] = azW
			}
			feedStep(0.08 * sin(wx * tCur), 1.60 + 0.02 * sin(wy * tCur), 0.08 * sin(wz * tCur), qWfTwist36)
			if (mon.getStage(0) == TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE) break
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mon.getStage(0))
		assertFalse(mon.isSlotTrusted(0))
		assertEquals(0, mon.getResolvedOp(0))

		// Phase 4: 11 s cooldown, then clean upright walking -> re-probes and confirms exact Rz(180)
		aWorldSlots.fill(0.0)
		for (k in 0 until 550) {
			tCur += dt
			feedStep(0.0, 1.65, 0.0)
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, mon.getStage(0))
		assertFalse(mon.isSlotTrusted(0))

		var confirmed = false
		for (k in 0 until 400) {
			tCur += dt
			val axW = -0.10 * wx * wx * sin(wx * tCur)
			val ayW = -0.11 * wy * wy * sin(wy * tCur)
			val azW = -0.09 * wz * wz * sin(wz * tCur)
			for (s in slots6t) {
				aWorldSlots[s * 3 + 0] = axW
				aWorldSlots[s * 3 + 1] = ayW
				aWorldSlots[s * 3 + 2] = azW
			}
			feedStep(0.10 * sin(wx * tCur), 1.65 + 0.11 * sin(wy * tCur), 0.09 * sin(wz * tCur))
			if (mon.getStage(0) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				confirmed = true
				break
			}
		}
		assertTrue(confirmed, "STAGE_UNRESOLVABLE must re-probe and confirm Rz(180) on clean upright walk")
		assertEquals(IkDefaults.O24_RZ_180, mon.getResolvedOp(0))
		assertTrue(mon.isSlotTrusted(0))
		for (s in intArrayOf(2, 3, 4, 5, 6)) {
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(s))
			assertEquals(0, mon.getResolvedOp(s))
			assertTrue(mon.isSlotTrusted(s))
		}
	}

	@Test
	fun fix2a_polarityPlantedShinZeroFpAndCorruptSensorStaysQuarantined() {
		// Part A: Planted L_SHIN at 12% of HMD squat acceleration with 90-deg orthogonal tilt -> 0 FP
		val mon = TrackerAccelPolarityMonitor()
		val dt = 0.02
		val dtNs = 20_000_000L
		var nowNs = 2_000_000_000L
		val mask6t = (1 shl 0) or (1 shl 2) or (1 shl 3) or (1 shl 4) or (1 shl 5) or (1 shl 6)
		val qRaw36 = DoubleArray(36)
		for (s in 0 until 9) qRaw36[s * 4 + 3] = 1.0
		val pHmd3 = DoubleArray(3)
		val qHmd4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val aSens27 = DoubleArray(27)
		val wy = 2.0 * PI * 1.2

		for (step in 0 until 900) {
			val t = step * dt
			val active = (t in 1.0..5.0) || (t in 8.5..14.0)
			val ay = if (active) -0.14 * wy * wy * sin(wy * t) else 0.0
			pHmd3[1] = 1.65 + (if (active) 0.14 * sin(wy * t) else 0.0)
			aSens27.fill(0.0)
			for (s in intArrayOf(0, 2, 3, 4, 6)) {
				aSens27[s * 3 + 1] = ay
			}
			aSens27[5 * 3 + 0] = 0.12 * ay
			aSens27[5 * 3 + 1] = -0.02 * ay
			mon.ingestDirect(nowNs, pHmd3, qHmd4, true, qRaw36, aSens27, mask6t, mask6t)
			nowNs += dtNs
		}
		for (s in intArrayOf(0, 2, 3, 4, 5, 6)) {
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, mon.getStage(s))
			assertEquals(0, mon.getResolvedOp(s))
			assertTrue(mon.isSlotTrusted(s))
		}

		// Part B: Corrupt HIP that quarantines then emits band-limited uncorrelated orthogonal signal across > 35 s stays UNRESOLVABLE
		val monBad = TrackerAccelPolarityMonitor()
		nowNs = 5_000_000_000L
		var qEntered = false
		var tCur = 0.0
		for (step in 0 until 800) {
			tCur = step * dt
			val active = (tCur in 1.0..4.5) || (tCur in 8.0..15.0)
			val ay = if (active) -0.12 * wy * wy * sin(wy * tCur) else 0.0
			pHmd3[1] = 1.65 + (if (active) 0.12 * sin(wy * tCur) else 0.0)
			aSens27.fill(0.0)
			for (s in intArrayOf(2, 3, 4, 5, 6)) aSens27[s * 3 + 1] = ay
			aSens27[1] = -ay // Rz(180) triggers Stage-1 quarantine on HIP
			monBad.ingestDirect(nowNs, pHmd3, qHmd4, true, qRaw36, aSens27, mask6t, mask6t, qRaw36, mask6t)
			nowNs += dtNs
			if (monBad.getStage(0) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				qEntered = true
				break
			}
		}
		assertTrue(qEntered, "Precondition: HIP must enter Stage-1 quarantine")
		val wBad = 2.0 * PI * 1.73
		val ampBad = 0.12 * wy * wy
		for (k in 0 until 1800) {
			tCur += dt
			val ay = -0.12 * wy * wy * sin(wy * tCur)
			pHmd3[1] = 1.65 + 0.12 * sin(wy * tCur)
			aSens27.fill(0.0)
			for (s in intArrayOf(2, 3, 4, 5, 6)) aSens27[s * 3 + 1] = ay
			aSens27[0] = ampBad * cos(wBad * tCur)
			aSens27[1] = 0.0
			aSens27[2] = ampBad * sin(wBad * tCur)
			monBad.ingestDirect(nowNs, pHmd3, qHmd4, true, qRaw36, aSens27, mask6t, mask6t, qRaw36, mask6t)
			nowNs += dtNs
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_UNRESOLVABLE, monBad.getStage(0))
		assertFalse(monBad.isSlotTrusted(0))
		assertEquals(0, monBad.getResolvedOp(0))
	}

	@Test
	fun fix3_spine6tWaistOnlyMatchesHipOnlyHasSeparateWaistAndZeroStretch() {
		val (skelHip, mapHip) = makeRig(CORE_6T_HIP_CHEST, extSpine = false, extPelvis = false)
		val (skelWaist, mapWaist) = makeRig(CORE_6T_WAIST_CHEST, extSpine = false, extPelvis = false)
		try {
			val qHead = eulerDeg(-15.0, 0.0, 0.0)
			val qChest = eulerDeg(-62.0, 4.0, -3.0)
			val qPelvis = eulerDeg(-28.0, 0.0, 0.0)
			val pBow = Vector3(0f, 1.32f, -0.34f)
			var nowNs = 10_000_000_000L

			for (i in 0 until 30) {
				mapHip[TrackerPosition.HEAD]!!.position = pBow
				mapHip[TrackerPosition.HEAD]!!.setRotation(qHead)
				mapHip[TrackerPosition.CHEST]!!.setRotation(qChest)
				mapHip[TrackerPosition.HIP]!!.setRotation(qPelvis)

				mapWaist[TrackerPosition.HEAD]!!.position = pBow
				mapWaist[TrackerPosition.HEAD]!!.setRotation(qHead)
				mapWaist[TrackerPosition.CHEST]!!.setRotation(qChest)
				mapWaist[TrackerPosition.WAIST]!!.setRotation(qPelvis)

				skelHip.updatePose(nowNs)
				skelWaist.updatePose(nowNs)
				nowNs += 20_000_000L
			}

			assertTrue(skelHip.analyticalSpine.didModifyBonesLastTick)
			assertTrue(skelWaist.analyticalSpine.didModifyBonesLastTick)
			val qH = DoubleArray(16)
			val qW = DoubleArray(16)
			skelHip.analyticalSpine.copyLastSolvedQuats(qH)
			skelWaist.analyticalSpine.copyLastSolvedQuats(qW)
			for (i in 0 until 16) {
				assertEquals(
					qH[i],
					qW[i],
					1e-5,
					"6T WAIST+CHEST solved spine quat[$i] must match 6T HIP+CHEST (hasSeparateWaist=false)",
				)
			}
			assertTrue(maxBoneStretchMm(skelHip) < 1e-4, "HIP+CHEST spine bone stretch must be 0.000 mm")
			assertTrue(maxBoneStretchMm(skelWaist) < 1e-4, "WAIST+CHEST spine bone stretch must be 0.000 mm")
		} finally {
			skelHip.ikHeadingManager.shutdown()
			skelWaist.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun fix3_spineSendDataDropoutAndHmdStabilizingGuards() {
		val (skel, map) = makeRig(CORE_6T_HIP_CHEST, extSpine = true, extPelvis = true)
		try {
			val head = map[TrackerPosition.HEAD]!!
			val hip = map[TrackerPosition.HIP]!!
			val chest = map[TrackerPosition.CHEST]!!
			val lSh = map[TrackerPosition.LEFT_LOWER_LEG]!!
			val qHeadBow = eulerDeg(-14.0, 0.0, 0.0)
			val qChestBow = eulerDeg(-62.0, 0.0, 0.0)
			val qHipBow = eulerDeg(-25.0, 0.0, 0.0)
			var nowNs = 20_000_000_000L

			// Warm up upright standing height
			for (i in 0 until 10) {
				head.position = Vector3(0.002f * i, 1.65f, 0f)
				head.setRotation(Quaternion.IDENTITY)
				skel.updatePose(nowNs)
				nowNs += 20_000_000L
			}
			val standY = skel.analyticalSpine.getStandingHmdYForTest()
			assertTrue(standY > 1.5f, "Expected standingHmdY > 1.5 m, got $standY")

			// Engage deep forward bow
			for (i in 0 until 25) {
				head.position = Vector3(0f, 1.35f, -0.32f)
				head.setRotation(qHeadBow)
				chest.setRotation(qChestBow)
				hip.setRotation(qHipBow)
				skel.updatePose(nowNs)
				nowNs += 20_000_000L
			}
			assertTrue(skel.analyticalSpine.isActive)
			assertTrue(skel.analyticalSpine.didModifyBonesLastTick)
			assertTrue(skel.analyticalSpine.getWsmForTest() > 0.5)

			// Part A: L_SH disconnects (status = DISCONNECTED -> !status.sendData) with frozen horizontal quat
			lSh.status = TrackerStatus.DISCONNECTED
			lSh.setRotation(eulerDeg(88.0, 0.0, 0.0))
			skel.updatePose(nowNs)
			nowNs += 20_000_000L
			assertFalse(skel.analyticalSpine.isActive, "AnalyticalSmoothSpine must disengage when L_SH !status.sendData")
			assertFalse(skel.analyticalSpine.didModifyBonesLastTick)
			assertEquals(0.0, skel.analyticalSpine.getWsmForTest(), 1e-12)
			assertEquals(standY, skel.analyticalSpine.getStandingHmdYForTest(), 1e-6f)
			assertTrue(maxBoneStretchMm(skel) < 1e-4)

			// Reconnect L_SH and re-engage cleanly
			lSh.status = TrackerStatus.OK
			lSh.setRotation(Quaternion.IDENTITY)
			for (i in 0 until 20) {
				skel.updatePose(nowNs)
				nowNs += 20_000_000L
			}
			assertTrue(skel.analyticalSpine.isActive && skel.analyticalSpine.didModifyBonesLastTick)
			assertTrue(skel.analyticalSpine.getWsmForTest() > 0.5)

			// Part B: Trigger HmdRecenterGuard.isStabilizing (without isHmdLost) via large HMD yaw+pos jump
			val guard = skel.ikHeadingManager.hmdRecenterGuard
			val bodyList = listOf(hip, chest, map[TrackerPosition.LEFT_UPPER_LEG]!!, map[TrackerPosition.RIGHT_UPPER_LEG]!!, lSh, map[TrackerPosition.RIGHT_LOWER_LEG]!!)
			// Seed guard baseline on current pose
			for (i in 0 until 5) {
				guard.update(head, bodyList, nowNs)
				nowNs += 20_000_000L
			}
			head.position = Vector3(2.5f, 1.35f, -0.32f)
			head.setRotation(eulerDeg(-14.0, 95.0, 0.0))
			guard.update(head, bodyList, nowNs)
			assertTrue(guard.isStabilizing && !guard.isHmdLost, "Expected isStabilizing=true and isHmdLost=false")
			skel.analyticalSpine.update(nowNs)
			nowNs += 20_000_000L
			assertFalse(skel.analyticalSpine.isActive, "AnalyticalSmoothSpine must pause during hmdRecenterGuard.isStabilizing")
			assertFalse(skel.analyticalSpine.didModifyBonesLastTick)
			assertEquals(0.0, skel.analyticalSpine.getWsmForTest(), 1e-12)
			assertEquals(standY, skel.analyticalSpine.getStandingHmdYForTest(), 1e-6f)
			assertTrue(maxBoneStretchMm(skel) < 1e-4)

			// Once guard stabilizes, spine ramps smoothly back from 0 without 1-tick snap
			guard.reset()
			head.position = Vector3(0f, 1.35f, -0.32f)
			head.setRotation(qHeadBow)
			skel.updatePose(nowNs)
			assertTrue(skel.analyticalSpine.isActive)
			val wFirst = skel.analyticalSpine.getWsmForTest()
			assertTrue(wFirst > 0.0 && wFirst < 0.5, "Expected smooth ramp-back after stabilizing, got wSm=$wFirst")
			assertTrue(maxBoneStretchMm(skel) < 1e-4)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}
}

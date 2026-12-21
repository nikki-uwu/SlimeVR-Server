package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * Targeted regression suite for 3D tracker preview fixes in [IkStatusSnapshotBuilder]:
 *
 * Exact invariants verified:
 * 1. Bug A (Shin tibial-bow 180-deg flip): outer-front outward-+Z shin trackers whose solved
 *    kinematic lever arm `rawLoc = -u_c` has posterior tibial bow (`uz > 0`) MUST stay outer-front
 *    regardless of whether `ux` is slightly medial (`074619`/`075400`) OR properly outer
 *    (`073402 L_SH`, `nikki_231106 R_SH`); inner-front outward-+Z shins with matching lateral sign
 *    (`ux * nx >= 0`) stay inner-front; `user2` outward-+Z inner ankles stay inner; and genuinely
 *    inward--Z DIY PCBs (`user1 134508` / `054027` outer-back, pure outer, outer-front, pure back
 *    calf) still flip 180 deg onto the true skin side. Also verifies the documented protocol limit
 *    (`user1_063513 R_SH` where inward -Z normal and medial rawLoc yield positive dot).
 * 2. Bug C (Hip vs Waist spine-consistent depth): `HIP` visual prefers well-conditioned `E2`/`E3`
 *    for axial `Y` while reading spine-centerline `E0` (`7T`/`9T`) or `E8` (`6T HIP+CHEST`) for
 *    horizontal `(X, Z)` so `HIP` and `WAIST` (`E1`) render in the same spine-centerline depth
 *    frame (~1 cm on `073402`/`074619`/`075400` instead of a +5 cm `rMax` step); `6T WAIST+CHEST`
 *    (slot 0) applies the same `E8` horizontal + `E2`/`E3` axial rule; unlearned `E0`/`E8` falls
 *    back cleanly to `E2`/`E3`; and `CHEST`/thigh/shin/arm visuals remain unaffected.
 *
 * Tier: Tier 1 (pure data/logic, parallel-safe, isolated `@TempDir`, zero shared mutable state).
 * Headroom budget: 1 CPU core, < 64 MB RAM.
 */
class IkStatusSnapshotBuilderVisualFixTest {

	companion object {
		private val LAST_DATA_TICK_FLD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.127f,
			SkeletonConfigOffsets.NECK to 0.069f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.097f,
			SkeletonConfigOffsets.CHEST to 0.096f,
			SkeletonConfigOffsets.WAIST to 0.1983f,
			SkeletonConfigOffsets.HIP to 0.0322f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.285f,
			SkeletonConfigOffsets.UPPER_LEG to 0.415f,
			SkeletonConfigOffsets.LOWER_LEG to 0.490f,
			SkeletonConfigOffsets.UPPER_ARM to 0.306f,
			SkeletonConfigOffsets.LOWER_ARM to 0.279f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.338f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.140f,
		)

		private val SLOTS_9T = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
		private val SLOTS_7T = intArrayOf(0, 1, 2, 3, 4, 5, 6)
		private val SLOTS_6T = intArrayOf(0, 2, 3, 4, 5, 6)

		private val POS_BY_SLOT = arrayOf(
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

		private fun setLastDataTickNs(tr: Tracker, nowNs: Long) {
			LAST_DATA_TICK_FLD.setLong(tr, nowNs)
		}

		private fun qRotY(deg: Double): Quaternion {
			val half = 0.5 * deg * PI / 180.0
			return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f).unit()
		}

		private fun makeImu(id: Int, pos: TrackerPosition, nowNs: Long): Tracker = Tracker(
			device = null,
			id = id,
			name = "test_${pos.name}",
			displayName = pos.name,
			trackerPosition = pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			allowFiltering = false,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			setAcceleration(Vector3.NULL)
			setLastDataTickNs(this, nowNs)
		}

		private data class Rig(
			val skel: HumanSkeleton,
			val mgr: IkHeadingManager,
			val head: Tracker,
			val imus: Array<Tracker?>,
			val nowNs: Long,
		) {
			fun shutdown() {
				mgr.shutdown()
				if (skel.ikHeadingManager !== mgr) {
					skel.ikHeadingManager.shutdown()
				}
			}
		}

		private fun buildRig(
			activeSlots: IntArray,
			cfgPath: Path,
			waistInSlot0: Boolean = false,
		): Rig {
			val nowNs = System.nanoTime()
			val head = Tracker(
				device = null,
				id = 100,
				name = "test_HMD",
				displayName = "HMD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				allowFiltering = false,
				isHmd = true,
				allowReset = false,
				allowMounting = false,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				position = Vector3(0f, 1.62f, 0f)
				setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(this, nowNs)
			}
			val imus = arrayOfNulls<Tracker>(9)
			val all = ArrayList<Tracker>(10).apply { add(head) }
			for (s in activeSlots) {
				val pos = if (waistInSlot0 && s == 0) TrackerPosition.WAIST else POS_BY_SLOT[s]
				val tr = makeImu(s + 1, pos, nowNs)
				imus[s] = tr
				all.add(tr)
			}
			val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			for (toggle in arrayOf(
				SkeletonConfigToggles.EXTENDED_SPINE_MODEL,
				SkeletonConfigToggles.EXTENDED_PELVIS_MODEL,
				SkeletonConfigToggles.EXTENDED_KNEE_MODEL,
				SkeletonConfigToggles.SKATING_CORRECTION,
				SkeletonConfigToggles.FLOOR_CLIP,
				SkeletonConfigToggles.TOE_SNAP,
				SkeletonConfigToggles.FOOT_PLANT,
				SkeletonConfigToggles.SELF_LOCALIZATION,
			)) {
				skel.updateToggleState(toggle, false)
			}
			val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
			return Rig(skel, mgr, head, imus, nowNs)
		}

		private fun orientTrackerNormal(tr: Tracker, nx: Double, nz: Double, nowNs: Long) {
			val qPcb = qRotY(Math.toDegrees(atan2(nx, nz)))
			tr.setRotation(qPcb)
			setLastDataTickNs(tr, nowNs)
			tr.resetsHandler.applyContinuousMountingFromStand(
				qRawStand = qPcb,
				hmdYawStandRad = 0f,
				mountPhiRad = 0f,
			)
		}
	}

	@Test
	fun testTiltedChestPreviewFollowsWorldYawExactlyOnce(@TempDir tmpDir: Path) {
		val rig = buildRig(SLOTS_9T, tmpDir.resolve("chest_heading.yml"))
		try {
			rig.skel.updatePose(rig.nowNs)
			val chest = rig.imus[2]!!
			val mount = qRotY(150.0)
			chest.resetsHandler.applyContinuousMountingFromStand(
				qRawStand = mount,
				hmdYawStandRad = Math.toRadians(23.0).toFloat(),
				mountPhiRad = 0f,
			)
			// Hold the corrected bone fixed. World yaw and this 30-degree lean do not commute.
			val lean = Quaternion(cos(PI / 12).toFloat(), sin(PI / 12).toFloat(), 0f, 0f)
			val pose = qRotY(23.0) * lean
			rig.skel.chestBone.setRotationRaw(pose)
			rig.skel.chestBone.update()

			fun preview() = rig.mgr.forceRefreshSnapshot().trackerVisuals.single { it.bodyPart == "CHEST" }

			fun assertRotation(expected: Quaternion, xyzw: DoubleArray, label: String) {
				val dot = expected.x * xyzw[0] + expected.y * xyzw[1] + expected.z * xyzw[2] + expected.w * xyzw[3]
				assertEquals(1.0, abs(dot), 1e-6, label)
			}

			chest.setRotation(lean * mount)
			val baseline = preview()
			assertRotation(pose * mount, baseline.worldRot, "Zero correction preserves the stock heading fix")
			assertEquals(0.050, baseline.localOffsetMeters[0], 1e-5, "Off-center PCB on a 10 cm radius")
			for (drift in listOf(90.0, -41.0)) {
				chest.setRotation(qRotY(drift) * lean * mount)
				val corrections = DoubleArray(9)
				corrections[2] = -drift
				rig.mgr.autoHeading.seedRefEqualizeState(corrections, isUprightStart = true)
				val corrected = preview()
				assertRotation(pose * mount, corrected.worldRot, "World PCB rotation at $drift deg")
				assertRotation(mount, corrected.pcbLocalRot, "Bone-relative PCB rotation at $drift deg")
				assertArrayEquals(baseline.localOffsetMeters, corrected.localOffsetMeters, 1e-5, "Chest placement at $drift deg")
				assertArrayEquals(baseline.worldPos, corrected.worldPos, 1e-5, "World placement at $drift deg")
			}

			// A tracking pause holds the corrected body pose. This rig has a separate snapshot manager.
			rig.skel.setPauseTracking(true, "test")
			rig.mgr.onPauseTracking()
			val held = preview()
			assertRotation(pose * mount, held.worldRot, "Tracking pause retains the delivered heading")
			assertArrayEquals(baseline.worldPos, held.worldPos, 1e-5, "Stationary PCB stays put during tracking pause")
			rig.skel.setPauseTracking(false, "test")
			rig.mgr.onUnpauseTracking()

			// During Auto-Mount the actuator retains its last correction but no longer applies it.
			rig.mgr.autoHeading.setPausedForCalibrationState(true)
			assertRotation(qRotY(-41.0) * pose * mount, preview().worldRot, "Paused preview uses stock heading")
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testShinVisualTibialBowAndInwardPcbMatrix(@TempDir tmpDir: Path) {
		data class ShinCase(
			val label: String,
			val slot: Int,
			val nx: Double,
			val nz: Double,
			val rawUx: Double,
			val rawUy: Double,
			val rawUz: Double,
			val expectXSign: Int,
			val expectZSign: Int,
		)

		val cases = listOf(
			// 073402 L_SH: outward +Z PCB on outer-front with OUTER rawLoc.x (-0.66 cm) + posterior bow (+5.03 cm)
			ShinCase("073402_L_SH_outer_front_outer_ux", 5, -0.915, -0.405, -0.0066, -0.3477, +0.0503, -1, -1),
			// 074619 L_SH & 075400 L_SH: outward +Z PCB on outer-front with slightly medial rawLoc.x
			ShinCase("074619_L_SH_outer_front_medial_ux", 5, -0.902, -0.432, +0.0165, -0.3468, +0.0570, -1, -1),
			ShinCase("075400_L_SH_outer_front_medial_ux", 5, -0.861, -0.508, +0.0143, -0.3478, +0.0463, -1, -1),
			// nikki_231106 R_SH: outward +Z PCB on outer-front with OUTER rawLoc.x (+0.73 cm) + posterior bow (+4.23 cm)
			ShinCase("231106_R_SH_outer_front_outer_ux", 6, +0.847, -0.532, +0.0073, -0.3011, +0.0423, +1, -1),
			// user2 inner ankles: outward +Z PCB worn on INNER ankles (dot > 0 -> must stay INNER)
			ShinCase("user2_235518_L_SH_inner", 5, +0.998, +0.065, +0.0203, -0.2647, +0.0672, +1, +1),
			ShinCase("user2_235518_R_SH_inner", 6, -1.000, +0.029, -0.0493, -0.2654, +0.0548, -1, +1),
			ShinCase("user2_235908_L_SH_inner", 5, +0.998, +0.064, +0.0467, -0.2701, +0.0737, +1, +1),
			ShinCase("user2_235908_R_SH_inner", 6, -0.989, +0.151, -0.0545, -0.2836, +0.0460, -1, +1),
			// Outward +Z PCB on INNER-FRONT ankle where lateral sign agrees (ux*nx > 0) while tibial bow uz > 0 drags dot < 0
			ShinCase("outward_L_SH_inner_front_bow", 5, +0.850, -0.527, +0.0150, -0.3000, +0.0500, +1, -1),
			ShinCase("outward_R_SH_inner_front_bow", 6, -0.850, -0.527, -0.0150, -0.3000, +0.0500, -1, -1),
			// user1 inward -Z PCBs worn on outer/outer-back ankles -> MUST flip 180 deg onto OUTER
			ShinCase("user1_134508_L_SH_inward_outer", 5, +0.977, +0.213, -0.0341, -0.3501, +0.0282, -1, -1),
			ShinCase("user1_134508_R_SH_inward_outer", 6, -0.964, +0.267, +0.0172, -0.3497, +0.0282, +1, -1),
			// user1_054027 R_SH: inward -Z PCB with slight anterior nz = -0.125 and opposing ux*nx < 0 -> MUST flip to OUTER
			ShinCase("user1_054027_R_SH_inward_outer_neg_nz", 6, -0.992, -0.125, +0.0325, -0.3755, +0.0396, +1, +1),
			// Inward -Z PCB on pure outer, outer-front, and pure back calf -> MUST flip 180 deg onto true skin side
			ShinCase("inward_L_SH_pure_outer", 5, +1.000, 0.000, -0.0450, -0.2800, 0.0000, -1, 0),
			ShinCase("inward_L_SH_outer_front", 5, +0.850, +0.527, -0.0300, -0.2800, -0.0200, -1, -1),
			ShinCase("inward_L_SH_pure_calf_back", 5, 0.000, -1.000, 0.0000, -0.2500, +0.0600, 0, +1),
			// Documented protocol limit: user1_063513 R_SH (inward -Z normal + medial rawLoc -> positive dot, indistinguishable from user2 inner)
			ShinCase("user1_063513_R_SH_ambiguous_pos_dot", 6, -0.999, -0.036, -0.0108, -0.3298, -0.0061, -1, -1),
		)

		for ((idx, c) in cases.withIndex()) {
			val rig = buildRig(SLOTS_9T, tmpDir.resolve("shin_$idx.yml"))
			try {
				for (s in SLOTS_9T) {
					orientTrackerNormal(rig.imus[s]!!, 0.0, if (s == 0 || s == 1) 1.0 else -1.0, rig.nowNs)
				}
				orientTrackerNormal(rig.imus[c.slot]!!, c.nx, c.nz, rig.nowNs)
				rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)
				val edgeName = if (c.slot == 5) "L_TH->L_SH" else "R_TH->R_SH"
				val loaded = rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					mapOf(
						edgeName to doubleArrayOf(
							0.0,
							-0.21,
							0.045,
							-c.rawUx,
							-c.rawUy,
							-c.rawUz,
						),
					),
					skeleton = rig.skel,
				)
				assertEquals(1, loaded, "${c.label}: shin edge warm start must load")
				rig.skel.updatePose(rig.nowNs)
				val bodyPart = if (c.slot == 5) "LEFT_LOWER_LEG" else "RIGHT_LOWER_LEG"
				val vis = rig.mgr.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == bodyPart }
				assertTrue(vis.learned, "${c.label}: visual must be learned")
				assertEquals(c.rawUy, vis.localOffsetMeters[1], 1e-5, "${c.label}: axial Y must match -u_c.y")
				val vx = vis.localOffsetMeters[0]
				val vz = vis.localOffsetMeters[2]
				assertTrue(vx.isFinite() && vz.isFinite(), "${c.label}: visual XZ must be finite")
				val rVis = kotlin.math.hypot(vx, vz)
				assertTrue(rVis <= 0.065 + 1e-6, "${c.label}: radial max clamp violated, rVis=$rVis")
				if (c.expectXSign < 0) {
					assertTrue(vx < -0.015, "${c.label}: expected -X, got $vx")
				} else if (c.expectXSign > 0) {
					assertTrue(vx > +0.015, "${c.label}: expected +X, got $vx")
				} else {
					assertTrue(abs(vx) < 1e-4, "${c.label}: expected ~0 X, got $vx")
				}
				if (c.expectZSign < 0) {
					assertTrue(vz < -0.0005, "${c.label}: expected -Z, got $vz")
				} else if (c.expectZSign > 0) {
					assertTrue(vz > +0.0005, "${c.label}: expected +Z, got $vz")
				} else {
					assertTrue(abs(vz) < 1e-4, "${c.label}: expected ~0 Z, got $vz")
				}
			} finally {
				rig.shutdown()
			}
		}
	}

	@Test
	fun testShinVisualContinuityAcrossFormerBinaryBoundaries(@TempDir tmpDir: Path) {
		val rig = buildRig(SLOTS_9T, tmpDir.resolve("shin_cont.yml"))
		try {
			for (s in SLOTS_9T) {
				orientTrackerNormal(rig.imus[s]!!, 0.0, if (s == 0 || s == 1) 1.0 else -1.0, rig.nowNs)
			}
			rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)

			fun evalShinXZ(slot: Int, nx: Double, nz: Double, ux: Double, uy: Double, uz: Double): Pair<Double, Double> {
				orientTrackerNormal(rig.imus[slot]!!, nx, nz, rig.nowNs)
				val edgeName = if (slot == 5) "L_TH->L_SH" else "R_TH->R_SH"
				rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
					mapOf(edgeName to doubleArrayOf(0.0, -0.21, 0.045, -ux, -uy, -uz)),
					skeleton = rig.skel,
				)
				rig.skel.updatePose(rig.nowNs)
				val bodyPart = if (slot == 5) "LEFT_LOWER_LEG" else "RIGHT_LOWER_LEG"
				val vis = rig.mgr.forceRefreshSnapshot().trackerVisuals.first { it.bodyPart == bodyPart }
				return vis.localOffsetMeters[0] to vis.localOffsetMeters[2]
			}

			fun assertSmooth(label: String, pts: List<Pair<Double, Double>>, maxStepM: Double) {
				for (i in 1 until pts.size) {
					val step = kotlin.math.hypot(pts[i].first - pts[i - 1].first, pts[i].second - pts[i - 1].second)
					assertTrue(step < maxStepM, "$label: discontinuity at i=$i, step=$step >= $maxStepM")
				}
			}

			// 1. nz crossing 0.0 (former isShinTibialBow gate)
			assertSmooth(
				"nz_cross_0",
				(-4..4).map { k -> evalShinXZ(5, -0.99, k * 0.005, -0.010, -0.34, +0.050) },
				0.005,
			)
			// 2. uz crossing 0.0
			assertSmooth(
				"uz_cross_0",
				(-5..5).map { k -> evalShinXZ(5, -0.85, -0.527, +0.015, -0.34, k * 0.001) },
				0.005,
			)
			// 3. outerSign * nx crossing 0.15
			assertSmooth(
				"outer_nx_cross_015",
				(-5..5).map { k ->
					val nx = -0.15 + k * 0.01
					val nz = -kotlin.math.sqrt(1.0 - nx * nx)
					evalShinXZ(5, nx, nz, +0.015, -0.34, +0.050)
				},
				0.005,
			)
			// 4. ux crossing 0.0
			assertSmooth(
				"ux_cross_0",
				(-5..5).map { k -> evalShinXZ(5, -0.90, -0.436, k * 0.001, -0.34, +0.050) },
				0.005,
			)
			// 5. rU crossing 5..20 mm blend band on worst-case opposing inward -Z PCB
			val uDirX = -0.77
			val uDirZ = +0.638
			assertSmooth(
				"rU_blend_5_to_20mm",
				(0..47).map { k ->
					val r = 0.003 + k * 0.0004
					evalShinXZ(5, +0.977, +0.213, uDirX * r, -0.34, uDirZ * r)
				},
				0.005,
			)
			// 6. sDot crossing 0.0 with wBowKeep = 1.0 (outer-facing shin with bow keep active)
			assertSmooth(
				"sDot_cross_0",
				(-5..5).map { k -> evalShinXZ(5, -0.915, -0.405, -0.022131 + k * 0.001, -0.34, +0.050) },
				0.005,
			)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun testHipAndWaistShareSpineCenterlineDepthAcrossTopologies(@TempDir tmpDir: Path) {
		val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lWa = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lCh = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()

		// 1. 9T & 7T (exact 073402 torso numbers: anterior E2/E3 = 13.65 cm vs spine E0 = 4.96 cm vs waist E1 = 3.71 cm)
		for (slots in listOf(SLOTS_9T, SLOTS_7T)) {
			val tag = if (slots.size == 9) "9T" else "7T"
			val rig = buildRig(slots, tmpDir.resolve("torso_$tag.yml"))
			try {
				for (s in slots) {
					val nz = if (s == 0 || s == 1) 1.0 else -1.0
					orientTrackerNormal(rig.imus[s]!!, 0.0, nz, rig.nowNs)
				}
				orientTrackerNormal(rig.imus[0]!!, -0.090, +0.996, rig.nowNs)
				orientTrackerNormal(rig.imus[1]!!, -0.102, +0.995, rig.nowNs)
				rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)
				val ws = linkedMapOf(
					"HIP->WAIST" to doubleArrayOf(-0.0041, +0.0322, -0.0496, -0.0082, -0.0559, -0.0371),
					"WAIST->CHEST" to doubleArrayOf(+0.0149, +0.0760, -0.0371, -0.0250, -0.0747, +0.1480),
					"HIP->L_TH" to doubleArrayOf(-0.1279, -0.1306, -0.1398, +0.010, +0.220, +0.055),
					"HIP->R_TH" to doubleArrayOf(+0.1572, -0.1025, -0.1332, -0.010, +0.220, +0.055),
				)
				assertEquals(4, rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(ws, skeleton = rig.skel))
				rig.skel.updatePose(rig.nowNs)
				val byPart = rig.mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				val hipVis = byPart["HIP"]!!
				val waistVis = byPart["WAIST"]!!
				val chestVis = byPart["CHEST"]!!

				assertTrue(hipVis.learned, "$tag HIP must be learned")
				assertTrue(waistVis.learned, "$tag WAIST must be learned")
				assertTrue(chestVis.learned, "$tag CHEST must be learned")

				val hipR = hypot(hipVis.localOffsetMeters[0], hipVis.localOffsetMeters[2])
				val waistR = hypot(waistVis.localOffsetMeters[0], waistVis.localOffsetMeters[2])
				// HIP must use E0 spine depth (~4.90 cm), NOT anterior E2/E3 clamped at rMax = 9.00 cm
				assertEquals(0.0490, hipR, 0.0015, "$tag HIP radial depth must follow spine E0, not E2/E3 rMax")
				assertEquals(0.0400, waistR, 0.0010, "$tag WAIST radial depth must follow spine E1 (clamped at rMin)")
				assertTrue(abs(hipR - waistR) < 0.012, "$tag HIP vs WAIST depth gap must be ~1 cm, got ${(hipR - waistR) * 100} cm")
				assertTrue(hipVis.localOffsetMeters[2] > 0.04, "$tag HIP must render on back (+Z)")
				// Axial Y of HIP still comes from well-conditioned E2/E3 (-lHi - avg(u_p.y))
				val expectedHipY = -lHi - 0.5 * (-0.1306 + -0.1025)
				assertEquals(expectedHipY, hipVis.localOffsetMeters[1], 1e-4, "$tag HIP axial Y must keep E2/E3 conditioning")
				// CHEST visual unaffected
				assertEquals(-lCh - (-0.0747), chestVis.localOffsetMeters[1], 1e-4, "$tag CHEST axial Y unaffected")
				assertTrue(chestVis.localOffsetMeters[2] < -0.14, "$tag CHEST front depth unaffected")
			} finally {
				rig.shutdown()
			}
		}

		// 2. 6T HIP+CHEST (user2 back-hip & front-hip): E8 spine-centerline XZ + E2/E3 axial Y
		for (frontHip in booleanArrayOf(false, true)) {
			val tag = if (frontHip) "6T_HIP_FRONT" else "6T_HIP_BACK"
			val rig = buildRig(SLOTS_6T, tmpDir.resolve("torso_$tag.yml"))
			try {
				for (s in SLOTS_6T) {
					orientTrackerNormal(rig.imus[s]!!, 0.0, -1.0, rig.nowNs)
				}
				orientTrackerNormal(rig.imus[0]!!, 0.0, if (frontHip) -1.0 else +1.0, rig.nowNs)
				rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)
				val e8UpZ = if (frontHip) +0.0748 else -0.0644
				val e2UpZ = if (frontHip) +0.0384 else -0.1104
				val e3UpZ = if (frontHip) +0.0388 else -0.0974
				val ws = linkedMapOf(
					"HIP->CHEST" to doubleArrayOf(0.0, +0.1159, e8UpZ, 0.0, -0.1100, +0.0950),
					"HIP->L_TH" to doubleArrayOf(-0.1167, -0.0975, e2UpZ, 0.0, +0.220, +0.055),
					"HIP->R_TH" to doubleArrayOf(+0.0801, -0.1056, e3UpZ, 0.0, +0.220, +0.055),
				)
				assertEquals(3, rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(ws, skeleton = rig.skel))
				rig.skel.updatePose(rig.nowNs)
				val byPart = rig.mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				val hipVis = byPart["HIP"]!!
				assertTrue(hipVis.learned, "$tag HIP must be learned")
				val expectedZ = -e8UpZ
				assertEquals(expectedZ, hipVis.localOffsetMeters[2], 1e-4, "$tag HIP Z must follow spine E8")
				val expectedY = -lHi - 0.5 * (-0.0975 + -0.1056)
				assertEquals(expectedY, hipVis.localOffsetMeters[1], 1e-4, "$tag HIP axial Y must keep E2/E3")
			} finally {
				rig.shutdown()
			}
		}

		// 3. 6T WAIST+CHEST (WAIST occupies slot 0): E8 spine-centerline XZ + E2/E3 axial Y
		run {
			val rig = buildRig(SLOTS_6T, tmpDir.resolve("torso_6t_waist0.yml"), waistInSlot0 = true)
			try {
				for (s in SLOTS_6T) {
					orientTrackerNormal(rig.imus[s]!!, 0.0, if (s == 0) +1.0 else -1.0, rig.nowNs)
				}
				rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)
				val ws = linkedMapOf(
					"HIP->CHEST" to doubleArrayOf(0.0, +0.1000, -0.0580, 0.0, -0.1050, +0.0950),
					"HIP->L_TH" to doubleArrayOf(-0.1300, -0.0150, -0.1350, 0.0, +0.220, +0.055),
					"HIP->R_TH" to doubleArrayOf(+0.1300, -0.0150, -0.1350, 0.0, +0.220, +0.055),
				)
				assertEquals(3, rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(ws, skeleton = rig.skel))
				rig.skel.updatePose(rig.nowNs)
				val byPart = rig.mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				val waistVis = byPart["WAIST"]!!
				assertFalse(byPart["HIP"]!!.learned, "6T WAIST+CHEST absent HIP must stay unlearned")
				assertTrue(waistVis.learned, "6T WAIST+CHEST slot-0 WAIST must be learned")
				assertEquals(+0.0580, waistVis.localOffsetMeters[2], 1e-4, "6T WAIST+CHEST Z must follow spine E8")
				assertEquals(-(lWa + lHi) - (-0.0150), waistVis.localOffsetMeters[1], 1e-4, "6T WAIST+CHEST Y must keep E2/E3")
			} finally {
				rig.shutdown()
			}
		}

		// 4. Fallback when E0 and E8 are unlearned/absent: HIP cleanly falls back to E2/E3 for (X, Y, Z)
		run {
			val rig = buildRig(SLOTS_9T, tmpDir.resolve("torso_e2e3_fallback.yml"))
			try {
				for (s in SLOTS_9T) {
					orientTrackerNormal(rig.imus[s]!!, 0.0, if (s == 0 || s == 1) +1.0 else -1.0, rig.nowNs)
				}
				rig.mgr.trackerPositionEstimator.setNominalPriorsFromSkeleton(rig.skel)
				val ws = linkedMapOf(
					"HIP->L_TH" to doubleArrayOf(-0.140, -0.020, -0.062, 0.0, +0.220, +0.055),
					"HIP->R_TH" to doubleArrayOf(+0.140, -0.020, -0.068, 0.0, +0.220, +0.055),
				)
				assertEquals(2, rig.mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(ws, skeleton = rig.skel))
				rig.skel.updatePose(rig.nowNs)
				val byPart = rig.mgr.forceRefreshSnapshot().trackerVisuals.associateBy { it.bodyPart }
				val hipVis = byPart["HIP"]!!
				assertTrue(hipVis.learned, "HIP must fall back to E2/E3 when E0/E8 are unlearned")
				assertEquals(0.065, hipVis.localOffsetMeters[2], 1e-4, "HIP E2/E3 fallback Z must average E2/E3")
				assertEquals(-lHi - (-0.020), hipVis.localOffsetMeters[1], 1e-4, "HIP E2/E3 fallback Y must match E2/E3")
			} finally {
				rig.shutdown()
			}
		}
	}
}

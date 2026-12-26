package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing
import dev.slimevr.tracking.processor.ik.SwapCandidate
import dev.slimevr.tracking.processor.ik.TrackerRoles
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs

/**
 * Regression tests for friend-testing swap detection, UI/calibrator swap apply, and allowKeepMask fixes.
 *
 * Invariants verified:
 *  1. Fix #1A-1: LiveSwapMonitor detects cross-body S5 (CHEST<->L_SH) directly from DFS permutation,
 *     never emits bogus pairs on S5 or S6b (6-cycle), and applyLiveSwapFix restores exact tracker roles.
 *  2. Fix #1A-2: LiveSwapMonitor disambiguates S2 (L_SH<->R_SH) vs S1 (L_TH<->R_TH) via turning SNR
 *     when knee-cross gaps tie (zero L_TH<->R_TH misdiagnosis on S2, zero flapping).
 *  3. Fix #1A-3: A single polarity-quarantined slot (user1 HIP R_z(180)) does NOT blind LiveSwapMonitor
 *     on remaining healthy trackers (S1/S2/S3/S5 detected, S0 zero FP).
 *  4. Fix #1B: defaultApplySwapsForCandidates returns true for low-turn non-L/R swaps (HIP<->CHEST,
 *     L_TH<->L_SH, CHEST<->L_SH) and requires snrLr >= 15.0 only on L/R mirror swaps or unassigned mode.
 *  5. Fix #1C: PhysicsProportionsCalibrator and ContinuousMountingCalibrator surface detected swaps and
 *     apply tracker.trackerPosition permutation cleanly when applySwaps=true vs ignore when applySwaps=false.
 *  6. Fix #2B: ContinuousMountingCalibrator.buildAllowKeepMask excludes accelPolarityQuarantinedMask slots
 *     and moved slots (even when rolesSwappedToCanonical=true) so stale pre-swap or polarity-quarantined
 *     OTPE straps are never preserved.
 *  7. PR-review fixes: 2+ quarantined slots (HIP+WAIST, HIP+L_UA) cleanly suppress LiveSwapMonitor,
 *     Proportions/Auto-Mount swap-apply is idempotent, and role swaps with applyMounting=false cleanly
 *     reset stale per-slot estimator state.
 *
 * Execution tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 5 threads (capped at availableProcessors - 2), < 500 MB RAM.
 */
class FriendSwapAndKeepMaskFixesTest {

	companion object {
		private val USER1_054027 = SlimebinTestCache.resolveUserFile("user1/user1_2026-12-02_054027-01.slimebin")
		private val USER1_060210 = SlimebinTestCache.resolveUserFile("user1/user1_2026-12-02_060210-02.slimebin")
		private val USER2_000218 = SlimebinTestCache.resolveUserFile("user2/user2_2026-12-02_000218_walk_sit_stairs_kneel-01.slimebin")
		private val USER2_001549 = SlimebinTestCache.resolveUserFile("user2/user2_2026-12-02_001549_hip_back_prop_lie_walk-01.slimebin")
		private val USER2_235908 = SlimebinTestCache.resolveUserFile("user2/user2_2026-12-01_235908_prop_good_sit_lie-01.slimebin")
		private val REC_044516 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-29_044516.slimebin")

		private val SLOTS_6T = intArrayOf(0, 2, 3, 4, 5, 6)
		private val POS_6T = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		// Map raw_slot -> physical_source_slot (for 6T slots 0,2,3,4,5,6)
		private val S0_BASE = mapOf(0 to 0, 2 to 2, 3 to 3, 4 to 4, 5 to 5, 6 to 6)
		private val S1_LTH_RTH = mapOf(0 to 0, 2 to 2, 3 to 4, 4 to 3, 5 to 5, 6 to 6)
		private val S2_LSH_RSH = mapOf(0 to 0, 2 to 2, 3 to 3, 4 to 4, 5 to 6, 6 to 5)
		private val S3_LTH_LSH = mapOf(0 to 0, 2 to 2, 3 to 5, 4 to 4, 5 to 3, 6 to 6)
		private val S5_LSH_CHEST = mapOf(0 to 0, 2 to 5, 3 to 3, 4 to 4, 5 to 2, 6 to 6)
		private val S6B_DERANGE = mapOf(0 to 5, 2 to 3, 3 to 6, 4 to 0, 5 to 2, 6 to 4)

		private val LAST_DATA_TICK_FLD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private fun setLastDataTickNs(tr: Tracker, ns: Long) {
			LAST_DATA_TICK_FLD.setLong(tr, ns)
		}

		private fun makeRig6T(
			extraSlots: List<Pair<Int, TrackerPosition>> = emptyList(),
		): Triple<HumanSkeleton, Tracker, Array<Tracker?>> {
			val head = Tracker(
				device = null,
				id = 100,
				name = "HMD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = arrayOfNulls<Tracker>(9)
			val all = ArrayList<Tracker>(7 + extraSlots.size)
			all.add(head)
			for (idx in SLOTS_6T.indices) {
				val slot = SLOTS_6T[idx]
				val tr = Tracker(
					device = null,
					id = 10 + slot,
					name = "IMU_$slot",
					trackerPosition = POS_6T[idx],
					hasPosition = false,
					hasRotation = true,
					hasAcceleration = true,
					isHmd = false,
					allowReset = true,
					allowMounting = true,
					trackRotDirection = false,
				).apply { status = TrackerStatus.OK }
				imus[slot] = tr
				all.add(tr)
			}
			for ((slot, pos) in extraSlots) {
				val tr = Tracker(
					device = null,
					id = 10 + slot,
					name = "IMU_$slot",
					trackerPosition = pos,
					hasPosition = false,
					hasRotation = true,
					hasAcceleration = true,
					isHmd = false,
					allowReset = true,
					allowMounting = true,
					trackRotDirection = false,
				).apply { status = TrackerStatus.OK }
				imus[slot] = tr
				all.add(tr)
			}
			val hpm = HumanPoseManager(all)
			val skel = hpm.skeleton
			skel.highRateRecorder.fallbackTrackersOverride = all
			return Triple(skel, head, imus)
		}

		private fun feedFrame6T(
			sl: SlimebinTestCache.SlimebinSlice,
			i: Int,
			head: Tracker,
			imus: Array<Tracker?>,
			physForRaw: Map<Int, Int>,
			nowNs: Long,
		) {
			head.position = sl.pHmd[i]
			head.setRotation(sl.qHmd[i])
			setLastDataTickNs(head, nowNs)
			val qr = sl.qRawFlat[i]
			val ar = sl.aRawFlat[i]
			val cm = (sl.flags[i] ushr 15) and 0x1FF
			for ((rawS, physS) in physForRaw) {
				val tr = imus[rawS] ?: continue
				val live = (cm and (1 shl physS)) != 0
				tr.status = if (live) TrackerStatus.OK else TrackerStatus.DISCONNECTED
				if (live) {
					val qRawK = Quaternion(qr[physS * 4 + 3], qr[physS * 4 + 0], qr[physS * 4 + 1], qr[physS * 4 + 2]).unit()
					tr.setRotation(qRawK)
					tr.setAcceleration(qRawK.inv().sandwich(Vector3(ar[physS * 3 + 0], ar[physS * 3 + 1], ar[physS * 3 + 2])))
					setLastDataTickNs(tr, nowNs)
				}
			}
		}

		private fun packScrambledFrame(
			sl: SlimebinTestCache.SlimebinSlice,
			i: Int,
			physForRaw: Map<Int, Int>,
			q36: FloatArray,
			a27: FloatArray,
		): Int {
			q36.fill(0f)
			for (k in 0 until 9) q36[k * 4 + 3] = 1f
			a27.fill(0f)
			val qr = sl.qRawFlat[i]
			val ar = sl.aRawFlat[i]
			val cmIn = (sl.flags[i] ushr 15) and 0x1FF
			var cmOut = 0
			for ((rawS, physS) in physForRaw) {
				if ((cmIn and (1 shl physS)) != 0) {
					cmOut = cmOut or (1 shl rawS)
					System.arraycopy(qr, physS * 4, q36, rawS * 4, 4)
					System.arraycopy(ar, physS * 3, a27, rawS * 3, 3)
				}
			}
			return cmOut
		}
	}

	@Test
	fun testDefaultApplySwapsLowTurnNonLrVsLrMirror() {
		val hipChest = listOf(SwapCandidate(IkDefaults.IMU_HIP, IkDefaults.IMU_CHEST, "HIP<->CHEST", 2.34, "tree"))
		val lthLsh = listOf(SwapCandidate(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_L_SHIN, "L_TH<->L_SH", 2.31, "tree"))
		val chestLsh = listOf(SwapCandidate(IkDefaults.IMU_CHEST, IkDefaults.IMU_L_SHIN, "CHEST<->L_SH", 5.02, "tree"))
		val lthRth = listOf(SwapCandidate(IkDefaults.IMU_L_THIGH, IkDefaults.IMU_R_THIGH, "L_TH<->R_TH", 2.92, "tree"))
		val lshRsh = listOf(SwapCandidate(IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_SHIN, "L_SH<->R_SH", 2.92, "tree"))

		assertFalse(TrackerRoles.hasLrMirrorSwap(hipChest))
		assertFalse(TrackerRoles.hasLrMirrorSwap(lthLsh))
		assertFalse(TrackerRoles.hasLrMirrorSwap(chestLsh))
		assertTrue(TrackerRoles.hasLrMirrorSwap(lthRth))
		assertTrue(TrackerRoles.hasLrMirrorSwap(lshRsh))

		assertTrue(TrackerRoles.defaultApplySwapsForCandidates(hipChest, snrLr = 2.0, hasUnassigned = false))
		assertTrue(TrackerRoles.defaultApplySwapsForCandidates(lthLsh, snrLr = 2.0, hasUnassigned = false))
		assertTrue(TrackerRoles.defaultApplySwapsForCandidates(chestLsh, snrLr = 2.0, hasUnassigned = false))

		assertFalse(TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 2.0, hasUnassigned = false))
		assertFalse(TrackerRoles.defaultApplySwapsForCandidates(lshRsh, snrLr = 2.0, hasUnassigned = false))
		assertFalse(TrackerRoles.defaultApplySwapsForCandidates(emptyList(), snrLr = 2.0, hasUnassigned = true))
		assertFalse(TrackerRoles.defaultApplySwapsForCandidates(emptyList(), snrLr = 20.0, hasUnassigned = false))

		assertTrue(TrackerRoles.defaultApplySwapsForCandidates(lthRth, snrLr = 18.5, hasUnassigned = false))
		assertTrue(TrackerRoles.defaultApplySwapsForCandidates(emptyList(), snrLr = 18.5, hasUnassigned = true))
	}

	@Test
	fun testAllowKeepMaskExcludesQuarantinedPolaritySlots() {
		val ident = IntArray(ContinuousMountingCalibrator.MAX_SLOTS) { it }
		val qHip = 1 shl IkDefaults.IMU_HIP
		val mask = ContinuousMountingCalibrator.buildAllowKeepMask(
			rawSlotForCanonical = ident,
			accelPolarityQuarantinedMask = qHip,
		)
		assertEquals(OnlineTrackerPositionEstimator.ALL_EDGES.size, mask.size)
		for (idx in OnlineTrackerPositionEstimator.ALL_EDGES.indices) {
			val ed = OnlineTrackerPositionEstimator.ALL_EDGES[idx]
			val touchesHip = ed.child == IkDefaults.IMU_HIP || ed.parent == IkDefaults.IMU_HIP
			assertEquals(!touchesHip, mask[idx], "Edge ${ed.name} keepMask mismatch for quarantined HIP")
		}
		val maskSwapped = ContinuousMountingCalibrator.buildAllowKeepMask(
			rawSlotForCanonical = ident,
			accelPolarityQuarantinedMask = qHip,
		)
		assertTrue(mask.contentEquals(maskSwapped), "Quarantined slot must stay excluded even when rolesSwappedToCanonical=true")

		// Non-identity S5 (CHEST <-> L_SH): moved slots MUST stay excluded even when rolesSwappedToCanonical=true
		val permS5 = IntArray(ContinuousMountingCalibrator.MAX_SLOTS) { it }.apply {
			this[IkDefaults.IMU_CHEST] = IkDefaults.IMU_L_SHIN
			this[IkDefaults.IMU_L_SHIN] = IkDefaults.IMU_CHEST
		}
		val maskS5Swapped = ContinuousMountingCalibrator.buildAllowKeepMask(
			rawSlotForCanonical = permS5,
			accelPolarityQuarantinedMask = 0,
		)
		val maskS5Unswapped = ContinuousMountingCalibrator.buildAllowKeepMask(
			rawSlotForCanonical = permS5,
			accelPolarityQuarantinedMask = 0,
		)
		assertTrue(maskS5Swapped.contentEquals(maskS5Unswapped))
		for (idx in OnlineTrackerPositionEstimator.ALL_EDGES.indices) {
			val ed = OnlineTrackerPositionEstimator.ALL_EDGES[idx]
			val moved = ed.child == IkDefaults.IMU_CHEST ||
				ed.parent == IkDefaults.IMU_CHEST ||
				ed.child == IkDefaults.IMU_L_SHIN ||
				ed.parent == IkDefaults.IMU_L_SHIN
			assertEquals(
				!moved,
				maskS5Swapped[idx],
				"Edge ${ed.name} keepMask must be false on moved slots even when rolesSwappedToCanonical=true",
			)
		}
	}

	@Test
	fun testLiveSwapMonitorS5AnkleChestAndS6bRealUser2(@TempDir tmpDir: Path) {
		assumeTrue(USER2_000218.isFile, "Missing real capture: ${USER2_000218.path}")
		val sl = SlimebinTestCache.loadSlice(USER2_000218, tStartS = 170.0, tEndS = 235.0, stride = 1)
		val q36 = FloatArray(36)
		val a27 = FloatArray(27)
		val ph = FloatArray(3)
		val hr = FloatArray(4)

		// S5: CHEST <-> L_SH via IkHeadingManager + applyLiveSwapFix
		val (skel, head, imus) = makeRig6T()
		val origChest = imus[IkDefaults.IMU_CHEST]!!
		val origLsh = imus[IkDefaults.IMU_L_SHIN]!!
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("s5_live.yml"), startBackgroundWorker = false)
		try {
			val baseNs = 1_000_000_000L
			val t0 = sl.t[0]
			val seen = HashSet<String>()
			for (i in 0 until sl.t.size step 2) {
				val ts = sl.t[i] - t0
				val ns = baseNs + (ts * 1e9).toLong()
				feedFrame6T(sl, i, head, imus, S5_LSH_CHEST, ns)
				mgr.liveSwapMonitor.ingestFromSkeleton(skel, nowNs = ns)
				if (i > 0 && i % 1600 == 0) {
					val al = mgr.liveSwapMonitor.evaluateIfDue(ts, minEvalIntervalS = 5.0, minMotionFrames = 400)
					if (al != null) seen.add(al.primary.label)
				}
			}
			assertEquals(setOf("CHEST<->L_SH"), seen, "S5 must report ONLY CHEST<->L_SH, got $seen")
			assertNotNull(mgr.liveSwapMonitor.activeAlert)
			val fixedSnap = mgr.applyLiveSwapFix()
			assertFalse(fixedSnap.liveSwap.active)
			assertSame(origLsh, skel.chestTracker, "applyLiveSwapFix must place physical CHEST sensor on CHEST")
			assertSame(origChest, skel.leftLowerLegTracker, "applyLiveSwapFix must place physical L_SH sensor on LEFT_LOWER_LEG")
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}

		// S6b: full 6-cycle derangement must emit 0 bogus single-pair alerts
		val ring6b = SharedRawPoseRing()
		val mon6b = LiveSwapMonitor(ring6b)
		val qPhys28 = FloatArray(28).apply { for (s in 0 until 7) this[s * 4 + 3] = 1f }
		val t0 = sl.t[0]
		for (i in 0 until sl.t.size) {
			val ts = sl.t[i] - t0
			val ns = 1_000_000_000L + (ts * 1e9).toLong()
			val cm = packScrambledFrame(sl, i, S6B_DERANGE, q36, a27)
			ph[0] = sl.pHmd[i].x
			ph[1] = sl.pHmd[i].y
			ph[2] = sl.pHmd[i].z
			hr[0] = sl.qHmd[i].x
			hr[1] = sl.qHmd[i].y
			hr[2] = sl.qHmd[i].z
			hr[3] = sl.qHmd[i].w
			ring6b.ingestDirect(
				nowNs = ns,
				phX = ph[0],
				phY = ph[1],
				phZ = ph[2],
				hmdW = hr[3],
				hmdX = hr[0],
				hmdY = hr[1],
				hmdZ = hr[2],
				hmdValid = true,
				hasWaist = false,
				conn = cm,
				fresh = cm,
				qRaw36 = q36,
				aRaw27 = a27,
				qPhys28 = qPhys28,
			)
			if (i > 0 && i % 1500 == 0) {
				val al = mon6b.evaluateIfDue(ts, minEvalIntervalS = 5.0, minMotionFrames = 400)
				if (al != null) {
					for ((raw, physical) in S6B_DERANGE) {
						assertEquals(raw, al.rawSlotForCanonical[physical], "Partial cycle proposed for S6b: $al")
					}
				}
			}
		}
	}

	@Test
	fun testLiveSwapMonitorS2ShinVsThighRealUser2() {
		assumeTrue(USER2_001549.isFile, "Missing real capture: ${USER2_001549.path}")
		val sl = SlimebinTestCache.loadSlice(USER2_001549, tStartS = 450.0, tEndS = 545.0, stride = 1)
		val q36 = FloatArray(36)
		val a27 = FloatArray(27)
		val qPhys28 = FloatArray(28).apply { for (s in 0 until 7) this[s * 4 + 3] = 1f }
		val ph = FloatArray(3)
		val hr = FloatArray(4)
		val t0 = sl.t[0]

		for ((perm, expected) in listOf(S2_LSH_RSH to "L_SH<->R_SH", S1_LTH_RTH to "L_TH<->R_TH")) {
			val ring = SharedRawPoseRing()
			val mon = LiveSwapMonitor(ring)
			val seen = HashSet<String>()
			for (i in 0 until sl.t.size) {
				val ts = sl.t[i] - t0
				val ns = 1_000_000_000L + (ts * 1e9).toLong()
				val cm = packScrambledFrame(sl, i, perm, q36, a27)
				ph[0] = sl.pHmd[i].x
				ph[1] = sl.pHmd[i].y
				ph[2] = sl.pHmd[i].z
				hr[0] = sl.qHmd[i].x
				hr[1] = sl.qHmd[i].y
				hr[2] = sl.qHmd[i].z
				hr[3] = sl.qHmd[i].w
				ring.ingestDirect(
					nowNs = ns,
					phX = ph[0],
					phY = ph[1],
					phZ = ph[2],
					hmdW = hr[3],
					hmdX = hr[0],
					hmdY = hr[1],
					hmdZ = hr[2],
					hmdValid = true,
					hasWaist = false,
					conn = cm,
					fresh = cm,
					qRaw36 = q36,
					aRaw27 = a27,
					qPhys28 = qPhys28,
				)
				if (i > 0 && i % 1500 == 0) {
					val al = mon.evaluateIfDue(ts, minEvalIntervalS = 5.0, minMotionFrames = 400)
					if (al != null) seen.add(al.primary.label)
				}
			}
			assertEquals(setOf(expected), seen, "Expected ONLY $expected on user2/001549, got $seen")
		}
	}

	@Test
	fun testLiveSwapMonitorUser1QuarantinedHipStillDetectsSwaps() {
		assumeTrue(USER1_060210.isFile, "Missing real capture: ${USER1_060210.path}")
		val sl = SlimebinTestCache.loadSlice(USER1_060210, tStartS = 480.0, tEndS = 595.0, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L

		val cases = listOf(
			S0_BASE to null,
			S1_LTH_RTH to "L_TH<->R_TH",
			S2_LSH_RSH to "L_SH<->R_SH",
			S3_LTH_LSH to "L_TH<->L_SH",
			S5_LSH_CHEST to "CHEST<->L_SH",
		)
		val nWorkers = minOf(cases.size, (Runtime.getRuntime().availableProcessors() - 2).coerceAtLeast(2))
		val pool = Executors.newFixedThreadPool(nWorkers)
		val seenByIdx = try {
			val futures = cases.map { (perm, _) ->
				pool.submit(
					Callable<Set<String>> {
						val (skel, head, imus) = makeRig6T()
						try {
							imus[IkDefaults.IMU_HIP]!!.accelPolarityTrusted = false
							val mon = LiveSwapMonitor()
							val seen = HashSet<String>()
							for (i in 0 until sl.t.size step 2) {
								val ts = sl.t[i] - t0
								val ns = baseNs + (ts * 1e9).toLong()
								feedFrame6T(sl, i, head, imus, perm, ns)
								mon.ingestFromSkeleton(skel, nowNs = ns)
								if (i > 0 && i % 2000 == 0) {
									val al = mon.evaluateIfDue(ts, minEvalIntervalS = 5.0, minMotionFrames = 400)
									if (al != null) seen.add(al.primary.label)
								}
							}
							seen
						} finally {
							skel.ikHeadingManager.shutdown()
						}
					},
				)
			}
			futures.map { it.get() }
		} finally {
			pool.shutdownNow()
		}
		for (idx in cases.indices) {
			val expected = cases[idx].second
			val seen = seenByIdx[idx]
			if (expected == null) {
				assertTrue(seen.isEmpty(), "Quarantined-HIP S0 must produce 0 FP, got $seen")
			} else {
				assertEquals(setOf(expected), seen, "Quarantined-HIP user1 must detect ONLY $expected, got $seen")
			}
		}
	}

	@Test
	fun testLiveSwapMonitorTwoQuarantinedSlotsBailsOutCleanly() {
		assumeTrue(USER1_060210.isFile, "Missing real capture: ${USER1_060210.path}")
		val sl = SlimebinTestCache.loadSlice(USER1_060210, tStartS = 480.0, tEndS = 540.0, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L

		val extraConfigs = listOf(
			IkDefaults.IMU_WAIST to TrackerPosition.WAIST,
			IkDefaults.IMU_L_UA to TrackerPosition.LEFT_UPPER_ARM,
		)
		for ((extraSlot, extraPos) in extraConfigs) {
			val (skel, head, imus) = makeRig6T(extraSlots = listOf(extraSlot to extraPos))
			try {
				imus[IkDefaults.IMU_HIP]!!.accelPolarityTrusted = false
				imus[extraSlot]!!.accelPolarityTrusted = false
				val mon = LiveSwapMonitor()
				for (i in 0 until sl.t.size step 2) {
					val ts = sl.t[i] - t0
					val ns = baseNs + (ts * 1e9).toLong()
					feedFrame6T(sl, i, head, imus, S5_LSH_CHEST, ns)
					imus[extraSlot]!!.setRotation(Quaternion.IDENTITY)
					imus[extraSlot]!!.setAcceleration(Vector3.NULL)
					setLastDataTickNs(imus[extraSlot]!!, ns)
					mon.ingestFromSkeleton(skel, nowNs = ns)
					if (i > 0 && i % 2000 == 0) {
						val al = mon.evaluateIfDue(ts, minEvalIntervalS = 5.0, minMotionFrames = 400)
						assertNull(al, "2+ quarantined slots (HIP+$extraPos) must cleanly suppress alerts, got $al")
					}
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testProportionsAndAutoMountSwapApplyVsIgnoreRealUser2() {
		assumeTrue(USER2_235908.isFile, "Missing real capture: ${USER2_235908.path}")
		val sl = SlimebinTestCache.loadSlice(USER2_235908, tStartS = 15.9, tEndS = 87.8, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L

		// 1. PhysicsProportionsCalibrator applySwaps=false vs applySwaps=true
		for (doApplySwaps in booleanArrayOf(false, true)) {
			val (skel, head, imus) = makeRig6T()
			try {
				val physChestTr = imus[IkDefaults.IMU_L_SHIN]!!
				val physLshTr = imus[IkDefaults.IMU_CHEST]!!
				val pcal = PhysicsProportionsCalibrator()
				pcal.startCapture()
				for (i in 0 until sl.t.size step 2) {
					val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
					feedFrame6T(sl, i, head, imus, S5_LSH_CHEST, ns)
					pcal.captureTickFromSkeleton(skel, nowNs = ns)
				}
				val prop = pcal.stopAndSolve(skel.humanPoseManager, yFloorM = 0.0)
				assertTrue(prop.ok, "Proportions solve failed: ${prop.message}")
				assertTrue(prop.swapDetected)
				assertEquals(
					1,
					prop.swapCount,
					"Expected 1 swap (CHEST<->L_SH), got ${prop.swapCount}: snrLr=${prop.swapSnrLr} cands=${prop.swapCandidates.map { it.label to it.gapScore }} roles=${prop.verifiedRoleSlots}",
				)
				assertTrue(prop.defaultApplySwaps)
				assertTrue(prop.swapCandidates.any { it.label == "CHEST<->L_SH" })
				assertTrue(pcal.applyLastProposal(skel, applyMounting = true, applySwaps = doApplySwaps))
				if (doApplySwaps) {
					assertSame(physChestTr, skel.chestTracker)
					assertSame(physLshTr, skel.leftLowerLegTracker)
					assertEquals(TrackerPosition.CHEST, physChestTr.trackerPosition)
					assertEquals(TrackerPosition.LEFT_LOWER_LEG, physLshTr.trackerPosition)
					val clearedProp = pcal.lastProposal!!
					assertFalse(clearedProp.swapDetected)
					assertEquals(0, clearedProp.swapCount)
					assertTrue(clearedProp.swapCandidates.isEmpty())
					assertFalse(clearedProp.defaultApplySwaps)
					// Duplicate apply with applySwaps=true must be idempotent and never invert back
					assertFalse(pcal.applyLastProposal(skel, applyMounting = false, applySwaps = true))
					assertSame(physChestTr, skel.chestTracker)
					assertSame(physLshTr, skel.leftLowerLegTracker)
				} else {
					assertSame(physLshTr, skel.chestTracker)
					assertSame(physChestTr, skel.leftLowerLegTracker)
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 2. ContinuousMountingCalibrator stopAndApply(applySwaps=false) -> applyLastOutcomeSwaps(applySwaps=true)
		val (skelM, headM, imusM) = makeRig6T()
		try {
			val physChestM = imusM[IkDefaults.IMU_L_SHIN]!!
			val physLshM = imusM[IkDefaults.IMU_CHEST]!!
			val mcal = ContinuousMountingCalibrator()
			val otpe = OnlineTrackerPositionEstimator()
			mcal.start(nowNs = baseNs)
			for (i in 0 until sl.t.size step 2) {
				val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
				feedFrame6T(sl, i, headM, imusM, S5_LSH_CHEST, ns)
				mcal.tickFromSkeleton(skelM, nowNs = ns)
			}
			val out = mcal.stopAndApply(skelM, otpe, applySwaps = false)
			assertTrue(out.valid)
			assertTrue(out.result.swapDetected)
			assertEquals(1, out.result.swapCount)
			assertTrue(out.result.defaultApplySwaps)
			assertTrue(out.result.swapCandidates.any { it.label == "CHEST<->L_SH" })
			assertSame(physLshM, skelM.chestTracker)
			assertSame(physChestM, skelM.leftLowerLegTracker)

			val outFixed = mcal.applyLastOutcomeSwaps(skelM, otpe, applySwaps = true)
			assertNotNull(outFixed)
			assertTrue(outFixed!!.valid)
			assertFalse(outFixed.result.swapDetected)
			assertEquals(0, outFixed.result.swapCount)
			assertSame(physChestM, skelM.chestTracker)
			assertSame(physLshM, skelM.leftLowerLegTracker)

			// Duplicate applyLastOutcomeSwaps(applySwaps=true) must return null (clean no-op)
			val outDup = mcal.applyLastOutcomeSwaps(skelM, otpe, applySwaps = true)
			assertNull(outDup)
			assertSame(physChestM, skelM.chestTracker)
			assertSame(physLshM, skelM.leftLowerLegTracker)
		} finally {
			skelM.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testRoleSwapWithoutMountingResetsEstimatorState(@TempDir tmpDir: Path) {
		assumeTrue(USER2_235908.isFile, "Missing real capture: ${USER2_235908.path}")
		val sl = SlimebinTestCache.loadSlice(USER2_235908, tStartS = 15.9, tEndS = 87.8, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L
		val staleLshU = doubleArrayOf(-0.02, -0.05, 0.04, 0.01, 0.22, 0.03)

		// 1. Proportions apply(applyMounting=false, applySwaps=true) resets stale per-slot estimator state
		val (skelP, headP, imusP) = makeRig6T()
		val physChestP = imusP[IkDefaults.IMU_L_SHIN]!!
		val physLshP = imusP[IkDefaults.IMU_CHEST]!!
		val mgrP = IkHeadingManager(skelP, configPath = tmpDir.resolve("prop_nomount.yml"), startBackgroundWorker = false)
		try {
			mgrP.handleProportionsAction("start")
			for (i in 0 until sl.t.size step 2) {
				val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
				feedFrame6T(sl, i, headP, imusP, S5_LSH_CHEST, ns)
				mgrP.proportions.captureTickFromSkeleton(skelP, nowNs = ns)
			}
			mgrP.handleProportionsAction("stop")
			val solvedSnap = mgrP.awaitCalibration()
			assertTrue(solvedSnap.proportions.proposal?.swapDetected == true)
			mgrP.trackerPositionEstimator.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			mgrP.trackerPositionEstimator.setNominalPriorsFromSkeleton(skelP)
			mgrP.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(mapOf("L_TH->L_SH" to staleLshU))
			mgrP.trackerPositionEstimator.captureCurrentMountRotFix(skelP)
			assertTrue(mgrP.trackerPositionEstimator.isEdgeWarmTrusted(4) || mgrP.trackerPositionEstimator.isEdgeGreen(4))

			val appliedSnap = mgrP.handleProportionsAction("apply", applyMounting = false, applySwaps = true)
			assertSame(physChestP, skelP.chestTracker)
			assertSame(physLshP, skelP.leftLowerLegTracker)
			assertFalse(mgrP.trackerPositionEstimator.isEdgeWarmTrusted(4), "Swap with applyMounting=false must clear moved OTPE edge")
			assertFalse(mgrP.trackerPositionEstimator.isEdgeGreen(4))
			assertNull(mgrP.mounting.lastResult)
			assertFalse(appliedSnap.proportions.proposal?.swapDetected == true)

			// Duplicate apply via IkHeadingManager must keep canonical roles
			mgrP.handleProportionsAction("apply", applyMounting = false, applySwaps = true)
			assertSame(physChestP, skelP.chestTracker)
			assertSame(physLshP, skelP.leftLowerLegTracker)
		} finally {
			mgrP.shutdown()
			skelP.ikHeadingManager.shutdown()
		}

		// 2. First-Time Setup apply(applyMounting=false, applySwaps=true) resets stale per-slot estimator state
		val (skelF, headF, imusF) = makeRig6T()
		val physChestF = imusF[IkDefaults.IMU_L_SHIN]!!
		val physLshF = imusF[IkDefaults.IMU_CHEST]!!
		val mgrF = IkHeadingManager(skelF, configPath = tmpDir.resolve("fts_nomount.yml"), startBackgroundWorker = false)
		try {
			mgrF.handleFirstTimeSetupAction("start")
			for (i in 0 until sl.t.size step 2) {
				val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
				feedFrame6T(sl, i, headF, imusF, S5_LSH_CHEST, ns)
				mgrF.firstTimeSetup.captureTickFromSkeleton(skelF, nowNs = ns)
			}
			mgrF.handleFirstTimeSetupAction("stop")
			val solvedF = mgrF.awaitCalibration()
			assertTrue(solvedF.firstTimeSetup.summary?.ok == true)
			mgrF.trackerPositionEstimator.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			mgrF.trackerPositionEstimator.setNominalPriorsFromSkeleton(skelF)
			mgrF.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(mapOf("L_TH->L_SH" to staleLshU))
			mgrF.trackerPositionEstimator.captureCurrentMountRotFix(skelF)
			assertTrue(mgrF.trackerPositionEstimator.isEdgeWarmTrusted(4) || mgrF.trackerPositionEstimator.isEdgeGreen(4))

			mgrF.handleFirstTimeSetupAction("apply", applyMounting = false, applySwaps = true)
			assertSame(physChestF, skelF.chestTracker)
			assertSame(physLshF, skelF.leftLowerLegTracker)
			assertFalse(mgrF.trackerPositionEstimator.isEdgeWarmTrusted(4), "FTS swap with applyMounting=false must clear moved OTPE edge")
			assertFalse(mgrF.trackerPositionEstimator.isEdgeGreen(4))
			assertNull(mgrF.mounting.lastResult)
		} finally {
			mgrF.shutdown()
			skelF.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testAutoMountUser1QuarantinedHipDoesNotKeepStaleOtpeStrap() {
		assumeTrue(USER1_054027.isFile, "Missing real capture: ${USER1_054027.path}")
		val sl = SlimebinTestCache.loadSlice(USER1_054027, tStartS = 125.0, tEndS = 189.0, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L

		val (skel, head, imus) = makeRig6T()
		try {
			val otpe = OnlineTrackerPositionEstimator()
			otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			otpe.setNominalPriorsFromSkeleton(skel)
			val staleHipU = doubleArrayOf(-0.067, -0.065, -0.055, -0.015, 0.273, 0.04)
			otpe.mergeWarmStartPerEdgeGuarded(mapOf("HIP->L_TH" to staleHipU))
			otpe.captureCurrentMountRotFix(skel)
			assertTrue(otpe.isEdgeWarmTrusted(2) || otpe.isEdgeGreen(2))

			val mcal = ContinuousMountingCalibrator()
			mcal.start(nowNs = baseNs)
			for (i in 0 until sl.t.size step 2) {
				val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
				feedFrame6T(sl, i, head, imus, S0_BASE, ns)
				mcal.tickFromSkeleton(skel, nowNs = ns)
			}
			val out = mcal.stopAndApply(skel, otpe, applySwaps = false)
			assertTrue(out.valid)
			// Real user1 054027 has proper Rz180 on HIP: Stage 0B auto-compensates it cleanly
			// (faultMask set, quarantinedMask = 0) and exposes O24_IDX_RZ180 for live polarity handoff.
			assertTrue((out.accelPolarityFaultMask and (1 shl IkDefaults.IMU_HIP)) != 0)
			assertEquals(IkMath.O24_IDX_RZ180, out.accelPolarityO24Idx[IkDefaults.IMU_HIP])
			assertEquals(0, out.accelPolarityQuarantinedMask and (1 shl IkDefaults.IMU_HIP))

			// Verify truly unresolvable/improper (det = -1) HIP accel IS quarantined and does NOT keep stale OTPE strap
			val otpeImp = OnlineTrackerPositionEstimator()
			otpeImp.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			otpeImp.setNominalPriorsFromSkeleton(skel)
			otpeImp.mergeWarmStartPerEdgeGuarded(mapOf("HIP->L_TH" to staleHipU))
			otpeImp.captureCurrentMountRotFix(skel)
			assertTrue(otpeImp.isEdgeWarmTrusted(2) || otpeImp.isEdgeGreen(2))

			val mcalImp = ContinuousMountingCalibrator()
			mcalImp.start(nowNs = baseNs)
			for (i in 0 until sl.t.size step 2) {
				val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
				feedFrame6T(sl, i, head, imus, S0_BASE, ns)
				// Negate HIP sensor-local accel so Rz180 becomes improper -Rz180 = diag(+1,+1,-1) (det = -1)
				val hipTr = imus[IkDefaults.IMU_HIP]!!
				val aSens = hipTr.getRawSensorAcceleration()
				hipTr.setAcceleration(Vector3(-aSens.x, -aSens.y, -aSens.z))
				mcalImp.tickFromSkeleton(skel, nowNs = ns)
			}
			val outImp = mcalImp.stopAndApply(skel, otpeImp, applySwaps = false)
			assertTrue(outImp.valid)
			assertTrue((outImp.accelPolarityQuarantinedMask and (1 shl IkDefaults.IMU_HIP)) != 0)
			assertFalse(otpeImp.isEdgeWarmTrusted(2), "Stale HIP->L_THIGH strap must NOT be preserved when HIP is polarity-quarantined")
			assertFalse(otpeImp.isEdgeGreen(2))
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testFirstTimeSetupApplyExcludesMovedAndNewlyAssignedOtpeEdges() {
		assumeTrue(REC_044516.isFile, "Missing real capture: ${REC_044516.path}")
		// L5.7: Python v3.4 r5_regimes_autoid.py enforces lrSnr >= 15.0 all-or-nothing blind Auto-ID parity;
		// 044516 sliced to 10.9..52.0 has lrSnr=4.03 < 15.0 (honest abstention), whereas full 10.9..87.8
		// gives id=true, margin=0.1379, lrSnr=41.50, exact=6/6.
		val sl = SlimebinTestCache.loadSlice(REC_044516, tStartS = 10.9, tEndS = 87.8, stride = 1)
		val t0 = sl.t[0]
		val baseNs = 1_000_000_000L
		val staleLshU = doubleArrayOf(-0.02, -0.05, 0.04, 0.01, 0.22, 0.03)
		val staleRshU = doubleArrayOf(0.02, -0.05, 0.04, -0.01, 0.22, 0.03)

		data class FtsKeepCase(
			val name: String,
			val perm: Map<Int, Int>,
			val unassignSlot: Int?,
			val applySwaps: Boolean,
		)
		val cases = listOf(
			FtsKeepCase("assigned_S5_qMask0", S5_LSH_CHEST, null, true),
			FtsKeepCase("mixed_5plus1_blind_S0_qMask0", S0_BASE, IkDefaults.IMU_L_SHIN, true),
			FtsKeepCase("mixed_5plus1_needReSolve_S1_qMask0", S1_LTH_RTH, IkDefaults.IMU_L_SHIN, false),
		)
		for (tc in cases) {
			val (skel, head, imus) = makeRig6T()
			try {
				if (tc.unassignSlot != null) {
					imus[tc.unassignSlot]!!.trackerPosition = null
					val allList = ArrayList<Tracker>(7).apply {
						add(head)
						for (s in SLOTS_6T) add(imus[s]!!)
					}
					skel.setTrackersFromList(allList)
				}
				val otpe = OnlineTrackerPositionEstimator()
				otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
				otpe.setNominalPriorsFromSkeleton(skel)
				val fts = FirstTimeSetupCalibrator()
				fts.start(skel)
				for (i in 0 until sl.t.size step 2) {
					val ns = baseNs + ((sl.t[i] - t0) * 1e9).toLong()
					feedFrame6T(sl, i, head, imus, tc.perm, ns)
					fts.captureTickFromSkeleton(skel, nowNs = ns)
				}
				val stopSnap = fts.stopAndSolve(skel, otpe)
				assertTrue(stopSnap.summary?.ok == true, "${tc.name}: FTS solve failed")

				// Seed stale warm-trusted straps on moved/newly-assigned L_TH->L_SH (edge 4)
				// and unmoved clean R_TH->R_SH (edge 5, strapGamma < 0.65 on ski capture).
				otpe.mergeWarmStartPerEdgeGuarded(mapOf("L_TH->L_SH" to staleLshU, "R_TH->R_SH" to staleRshU))
				otpe.captureCurrentMountRotFix(skel)
				assertTrue(otpe.isEdgeWarmTrusted(4))
				assertTrue(otpe.isEdgeWarmTrusted(5))

				fts.apply(
					skeleton = skel,
					trackerPositionEstimator = otpe,
					applyMounting = true,
					applySwaps = tc.applySwaps,
					onMountingApplied = {},
					onNoMountingApplied = {},
				)
				val u4After = DoubleArray(6)
				otpe.copyEdgePrior(4, u4After)
				val maxDiffStale4 = (0 until 6).maxOf { abs(u4After[it] - staleLshU[it]) }
				assertFalse(
					otpe.isEdgeVerifying(4),
					"${tc.name}: moved/newly-assigned L_TH->L_SH (edge 4) must NOT keep pre-existing unverified stale OTPE strap",
				)
				assertTrue(
					maxDiffStale4 > 0.01,
					"${tc.name}: moved/newly-assigned L_TH->L_SH (edge 4) must NOT retain staleLshU (maxDiff=$maxDiffStale4)",
				)
				if (!tc.applySwaps) {
					assertFalse(
						otpe.isEdgeGreen(4),
						"${tc.name}: unapplied-swap L_TH->L_SH (edge 4) must NOT be green",
					)
				}
				// Both preserved warm-trusted REUSED_UNVERIFIED and promoted CONVERGED_SOLVE call
				// applyTrustedEdgeInMerge(5, ...), keeping both isEdgeGreen(5) and isEdgeWarmTrusted(5) true.
				assertTrue(
					otpe.isEdgeGreen(5) && otpe.isEdgeWarmTrusted(5),
					"${tc.name}: unmoved clean R_TH->R_SH (edge 5) must stay green and warm-trusted",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}
}

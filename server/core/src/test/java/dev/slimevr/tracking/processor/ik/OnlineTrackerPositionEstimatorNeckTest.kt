package dev.slimevr.tracking.processor.ik

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Closed-loop full-episode verification suite for `VA_Decouple` independent chest-to-neck (`u_ch`)
 * lever learning in [OnlineTrackerPositionEstimator].
 *
 * Invariants tested:
 *  1. Verified Auto-Mount / First-Time Setup (`verifiedMask = 0x3F`, `isLockedGreen() == true`)
 *     never strands `u_ch` at `0` samples: `isUChLocked() == false` on entry, converges `< 2.0 cm`
 *     to `isUChLocked() == true`, publishes via `copyHeadingSnapshot`, and allocates `0 B/tick`
 *     across 1 Hz `solveAndCheckUCh` ticks (`ThreadMXBean`).
 *  2. Cold-start lock + Proportions (`applyMounting = false`) no-wipe + `> 5 mm` `HEAD`/`NECK`
 *     pivot reopen via both `setNominalPriorsFromSkeleton` and live `bus.setHeadNeckOffsets`
 *     without snapping `uChHat` back to `u_z = 0`, followed by re-convergence and re-lock.
 *  3. Mount transport independent of `anyKept` (`strapGamma = 0.90`), exact `R(M_new)*u_new == R(M_old)*u_old`
 *     `< 1e-12`, rotated `uChPrior` retention across quiet upright ticks (`< 5 mm`), `> 75 deg` cold
 *     invalidation, and chest role-swap cold reset (`!chestCanKeep`).
 *  4. High-G (`||a_ch|| > 6.0 m/s^2`) and fast upright spin (`250 deg/s > 220 deg/s`, `LESSONS_LEARNED`
 *     Sec 14 P1) complete rejection (`uChMinEig == 0.0`, prior preserved `< 1e-12`), plus 3D `K_xyz`
 *     Cauchy-4 chest poke rejection (`uChErr < 2.0 cm`).
 *  5. Sign-symmetric convergence (`< 2.0 cm`, `isUChLocked() == true`) for both back-chest
 *     (`u_z = -11 cm`) and inward-PCB front-chest (`u_z = +10 cm`) with zero PCB-normal assumptions.
 *  6. Lifecycle isolation across `onYawReset`, non-chest `resetEdgesTouchingSlot`, chest polarity
 *     confirm (`preservePrior = true`), chest swap (`preservePrior = false`), and `resetCold`.
 *  7. Mid-session unchanged-mount verified Auto-Mount preserves `uChLocked == true`, while
 *     Auto-Mount Rao `shiftedMask` on either chest edge (`E1` or `E8`) reopens `uChLocked == false` keeping anchor.
 *  8. Manual `onMountingOrFullReset` after high-`minEig` (`>> 40`) convergence clears `gramCh` so quiet
 *     ticks never re-lock prematurely (requires `>= 40.0` fresh excitation), and leg-only `verifiedMask = 0x3C`
 *     (chest edges `E1`/`E8` unverified) reopens `uChLocked == false` while preserving valid anchor.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
 */
class OnlineTrackerPositionEstimatorNeckTest {

	private class NeckHarness(
		uChInit: DoubleArray = doubleArrayOf(0.01, 0.19, 0.10),
	) {
		val uTrue = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val uChTrue = uChInit.copyOf()
		var headShiftTrueM = 0.10
		var neckLenTrueM = 0.10
		var hmdFollowsChest = true
		var chestYawDriftRad = 0.0
		var chestSpinDegS = 0.0
		var orbitRadiusM = 0.0
		var orbitFreqHz = 0.80
		var rotAmpScale = 1.0
		var rootOscScale = 1.0

		val aWorld = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState()
		val otpe = OnlineTrackerPositionEstimator()

		private val pNow = DoubleArray(27)
		private val pPlus = DoubleArray(27)
		private val pMinus = DoubleArray(27)
		private val rTmp = DoubleArray(81)

		init {
			otpe.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
				otpe.copyEdgePrior(e, uTrue[e])
				if (e < 6 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) {
					val s = if (e % 2 == 0) 1.0 else -1.0
					uTrue[e][0] += 0.018 * s
					uTrue[e][1] += 0.012 * s
					uTrue[e][2] -= 0.015 * s
					uTrue[e][3] -= 0.016 * s
					uTrue[e][4] -= 0.012 * s
					uTrue[e][5] += 0.016 * s
				}
			}
		}

		private fun evalR(t: Double, s: Int, dst: DoubleArray, off: Int) {
			val amp = 0.22 * rotAmpScale
			val rx = amp * sin(2.0 * PI * (0.85 + 0.09 * s) * t + 0.7 * s)
			val ryBase = amp * sin(2.0 * PI * (1.03 + 0.08 * ((s + 3) % 9)) * t + 1.3 * s + 0.4)
			val ry = if (s == 2 && chestSpinDegS != 0.0) {
				Math.toRadians(chestSpinDegS) * t + 0.06 * sin(2.0 * PI * 0.9 * t)
			} else {
				ryBase
			}
			val rz = amp * sin(2.0 * PI * (1.17 + 0.07 * ((s + 5) % 9)) * t + 2.1 * s + 0.9)
			val cx = cos(rx)
			val sx = sin(rx)
			val cy = cos(ry)
			val sy = sin(ry)
			val cz = cos(rz)
			val sz = sin(rz)
			dst[off + 0] = cy * cz + sy * sx * sz
			dst[off + 1] = -cy * sz + sy * sx * cz
			dst[off + 2] = sy * cx
			dst[off + 3] = cx * sz
			dst[off + 4] = cx * cz
			dst[off + 5] = -sx
			dst[off + 6] = -sy * cz + cy * sx * sz
			dst[off + 7] = sy * sz + cy * sx * cz
			dst[off + 8] = cy * cx
		}

		private fun addMatVec(r: DoubleArray, rOff: Int, u: DoubleArray, uOff: Int, sign: Double, p: DoubleArray, pOff: Int) {
			val ux = u[uOff]
			val uy = u[uOff + 1]
			val uz = u[uOff + 2]
			p[pOff + 0] += sign * (r[rOff + 0] * ux + r[rOff + 1] * uy + r[rOff + 2] * uz)
			p[pOff + 1] += sign * (r[rOff + 3] * ux + r[rOff + 4] * uy + r[rOff + 5] * uz)
			p[pOff + 2] += sign * (r[rOff + 6] * ux + r[rOff + 7] * uy + r[rOff + 8] * uz)
		}

		private fun linkEdge(e: Int, par: Int, ch: Int, rBuf: DoubleArray, pBuf: DoubleArray) {
			System.arraycopy(pBuf, par * 3, pBuf, ch * 3, 3)
			addMatVec(rBuf, par * 9, uTrue[e], 0, 1.0, pBuf, ch * 3)
			addMatVec(rBuf, ch * 9, uTrue[e], 3, -1.0, pBuf, ch * 3)
		}

		private fun evalAllPos(t: Double, rBuf: DoubleArray, pBuf: DoubleArray, pHmdOut: DoubleArray?, qHmdOut: DoubleArray?) {
			for (s in 0 until 9) evalR(t, s, rBuf, s * 9)
			if (orbitRadiusM > 0.0) {
				val w = 2.0 * PI * orbitFreqHz * t
				pBuf[0] = orbitRadiusM * cos(w)
				pBuf[1] = 1.00
				pBuf[2] = orbitRadiusM * sin(w)
			} else {
				pBuf[0] = 0.08 * rootOscScale * sin(2.0 * PI * 0.55 * t)
				pBuf[1] = 1.00 + 0.025 * rootOscScale * sin(2.0 * PI * 0.70 * t)
				pBuf[2] = 0.08 * rootOscScale * cos(2.0 * PI * 0.55 * t)
			}
			linkEdge(0, 0, 1, rBuf, pBuf)
			linkEdge(1, 1, 2, rBuf, pBuf)
			linkEdge(2, 0, 3, rBuf, pBuf)
			linkEdge(3, 0, 4, rBuf, pBuf)
			linkEdge(4, 3, 5, rBuf, pBuf)
			linkEdge(5, 4, 6, rBuf, pBuf)
			linkEdge(6, 2, 7, rBuf, pBuf)
			linkEdge(7, 2, 8, rBuf, pBuf)
			if (pHmdOut != null) {
				System.arraycopy(pBuf, 6, pHmdOut, 0, 3)
				addMatVec(rBuf, 18, uChTrue, 0, 1.0, pHmdOut, 0)
				if (hmdFollowsChest) {
					// Head rides on chest -> p_neck(bus) = p_ch + R_ch * (uChTrue + [0, neckTrue - neckBus, headBus - headTrue])
					pHmdOut[0] += neckLenTrueM * rBuf[18 + 1] - headShiftTrueM * rBuf[18 + 2]
					pHmdOut[1] += neckLenTrueM * rBuf[18 + 4] - headShiftTrueM * rBuf[18 + 5]
					pHmdOut[2] += neckLenTrueM * rBuf[18 + 7] - headShiftTrueM * rBuf[18 + 8]
					if (qHmdOut != null) {
						IkMath.mat3ToQuatInto(rBuf, 18, qHmdOut, 0)
					}
				} else {
					pHmdOut[1] += neckLenTrueM
					pHmdOut[2] -= headShiftTrueM
					if (qHmdOut != null) {
						qHmdOut[0] = 0.0
						qHmdOut[1] = 0.0
						qHmdOut[2] = 0.0
						qHmdOut[3] = 1.0
					}
				}
			}
		}

		fun sample(t: Double) {
			val h = 1e-4
			val invH2 = 1.0 / (h * h)
			evalAllPos(t + h, rTmp, pPlus, null, null)
			evalAllPos(t - h, rTmp, pMinus, null, null)
			evalAllPos(t, rAdj, pNow, pHmd, qHmd)
			for (s in 0 until 9) {
				val aOff = s * 3
				val ax = (pPlus[aOff] - 2.0 * pNow[aOff] + pMinus[aOff]) * invH2
				val ay = (pPlus[aOff + 1] - 2.0 * pNow[aOff + 1] + pMinus[aOff + 1]) * invH2
				val az = (pPlus[aOff + 2] - 2.0 * pNow[aOff + 2] + pMinus[aOff + 2]) * invH2
				val psi = if (s == 2) chestYawDriftRad else 0.0
				if (psi != 0.0) {
					val c = cos(psi)
					val sn = sin(psi)
					aWorld[aOff] = c * ax + sn * az
					aWorld[aOff + 1] = ay
					aWorld[aOff + 2] = -sn * ax + c * az
					val rOff = s * 9
					for (col in 0 until 3) {
						val rx = rAdj[rOff + col]
						val rz = rAdj[rOff + 6 + col]
						rAdj[rOff + col] = c * rx + sn * rz
						rAdj[rOff + 6 + col] = -sn * rx + c * rz
					}
				} else {
					aWorld[aOff] = ax
					aWorld[aOff + 1] = ay
					aWorld[aOff + 2] = az
				}
			}
		}

		fun step(t: Double, dt: Double, chestPokeX: Double = 0.0, chestPokeZ: Double = 0.0) {
			sample(t)
			if (chestPokeX != 0.0 || chestPokeZ != 0.0) {
				aWorld[6] += chestPokeX
				aWorld[8] += chestPokeZ
			}
			bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, null, 0.0, true, true, true)
			ps.updateDirect(dt, pHmd[0], pHmd[1], pHmd[2], true, qHmd[0], qHmd[1], qHmd[2], qHmd[3], true, rAdj, true, bus)
			otpe.stepFromBus(bus, ps, dt, enforceLiveGuard = true)
		}

		fun uChErrM(target3: DoubleArray = uChTrue): Double = vec3DiffNorm(otpe.uChHat, target3)

		fun savedOffsetsMap(): Map<String, DoubleArray> {
			val map = LinkedHashMap<String, DoubleArray>()
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				map[ed.name] = uTrue[ed.index].copyOf()
			}
			return map
		}
	}

	private fun makeFull9Skeleton(): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
		val positions = listOf(
			TrackerPosition.HEAD,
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
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>(positions.size)
		for ((idx, pos) in positions.withIndex()) {
			val hmd = (pos == TrackerPosition.HEAD)
			val tr = Tracker(
				device = null,
				id = idx + 1,
				name = pos.name,
				trackerPosition = pos,
				hasPosition = hmd,
				hasRotation = true,
				hasAcceleration = !hmd,
				isHmd = hmd,
				allowReset = !hmd,
				allowMounting = !hmd,
				needReset = false,
				trackRotDirection = false,
			)
			tr.status = TrackerStatus.OK
			map[pos] = tr
			list.add(tr)
		}
		return Pair(HumanSkeleton(HumanPoseManager(list), list), map)
	}

	companion object {
		private fun quatAxisY(deg: Double): Quaternion {
			val half = Math.toRadians(deg) * 0.5
			return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f).unit()
		}

		private fun vec3DiffNorm(a: DoubleArray, b: DoubleArray): Double = sqrt(
			(a[0] - b[0]) *
				(a[0] - b[0]) +
				(a[1] - b[1]) *
				(a[1] - b[1]) +
				(a[2] - b[2]) *
				(a[2] - b[2]),
		)

		private fun quat4MatVec3(q4: DoubleArray, v3: DoubleArray): DoubleArray {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q4[0], q4[1], q4[2], q4[3], m, 0)
			return doubleArrayOf(
				m[0] * v3[0] + m[1] * v3[1] + m[2] * v3[2],
				m[3] * v3[0] + m[4] * v3[1] + m[5] * v3[2],
				m[6] * v3[0] + m[7] * v3[1] + m[8] * v3[2],
			)
		}
	}

	@Test
	fun test1_VerifiedAutoMountZeroSampleStrandingEliminatedAndZeroAlloc() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
			val baseHead = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val baseNeck = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			h.headShiftTrueM = baseHead
			h.neckLenTrueM = baseNeck
			h.bus.setHeadNeckOffsets(baseHead, baseNeck)

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
				verifiedMask = 0x3F,
			)
			h.otpe.onMountingOrFullReset(skel)

			assertTrue(h.otpe.isLockedGreen(), "Verified Auto-Mount must lock E0..E5 body edges")
			assertFalse(h.otpe.isUChLocked(), "VA_Decouple must leave u_ch unlocked after verified Auto-Mount")

			// Warm up 7 s at 200 Hz so 1.5 s reset warmup and 5.0 s aux-E8 grace both finish while u_ch is still learning
			val dt = 0.005
			var t = 0.0
			for (k in 0 until 1400) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isLockedGreen())
			assertFalse(h.otpe.isUChLocked(), "u_ch must still be open after 7 s (requires 10 s stability)")

			// Verify 0 B/tick allocation on hot 200 Hz ticks INCLUDING 1 Hz solveAndCheckUCh + publishHeadingSnapshot!
			val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
			if (tmx != null && tmx.isThreadAllocatedMemorySupported && tmx.isThreadAllocatedMemoryEnabled) {
				val tid = Thread.currentThread().id
				repeat(8) { tmx.getThreadAllocatedBytes(tid) }
				var minNetBytes = Long.MAX_VALUE
				repeat(3) {
					val b0 = tmx.getThreadAllocatedBytes(tid)
					val overhead = max(0L, tmx.getThreadAllocatedBytes(tid) - b0)
					val before = tmx.getThreadAllocatedBytes(tid)
					for (k in 0 until 250) {
						h.step(t, dt)
						t += dt
					}
					val netBytes = max(0L, (tmx.getThreadAllocatedBytes(tid) - before) - overhead)
					if (netBytes < minNetBytes) minNetBytes = netBytes
				}
				assertFalse(h.otpe.isUChLocked(), "Measured 0 B/tick window must have run while u_ch was actively solving")
				assertEquals(
					0L,
					minNetBytes,
					"Post-lock u_ch learning + 1 Hz solveAndCheckUCh must allocate 0 B/tick (got min $minNetBytes B / 250 ticks)",
				)
			}

			// Continue through 45 s total -> u_ch must converge < 2.0 cm and lock independently
			while (t < 45.0) {
				h.step(t, dt)
				t += dt
			}
			val errM = h.uChErrM()
			assertTrue(errM < 0.020, "uChHat must converge < 2.0 cm after verified Auto-Mount: ${errM * 100.0} cm")
			assertTrue(
				h.otpe.getUChMinEig() >= OnlineTrackerPositionEstimator.UCH_SIGMA_MIN_THRESH,
				"uChMinEig must reach >= 40.0: ${h.otpe.getUChMinEig()}",
			)
			assertTrue(h.otpe.isUChLocked(), "u_ch must lock independently once excited and stable")

			val snapEdges = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
			val snapUCh = DoubleArray(3)
			val snapMinEig = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
			h.otpe.copyHeadingSnapshot(snapEdges, snapUCh, snapMinEig)
			assertTrue(vec3DiffNorm(snapUCh, h.otpe.uChHat) < 1e-12, "copyHeadingSnapshot must publish converged uChHat")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test2_ColdStartLockProportionsNoWipeAndHeadNeckPivotReopen() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
			val hpm = skel.humanPoseManager
			val baseHead = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val baseNeck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			h.headShiftTrueM = baseHead
			h.neckLenTrueM = baseNeck
			h.bus.setHeadNeckOffsets(baseHead, baseNeck)

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.onMountingOrFullReset(skel)
			var t = 0.0
			val dt = 0.01
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isLockedGreen(), "Cold-start body edges must lock")
			assertTrue(h.otpe.isUChLocked(), "Cold-start u_ch must lock")
			assertTrue(h.uChErrM() < 0.020, "Cold-start uChHat error: ${h.uChErrM() * 100.0} cm")

			// Proportions update changing CHEST and UPPER_LEG only (HEAD/NECK unchanged) must NOT wipe or unlock u_ch
			val convergedBeforeProp = h.otpe.uChHat.copyOf()
			hpm.setOffset(SkeletonConfigOffsets.CHEST, hpm.getOffset(SkeletonConfigOffsets.CHEST) + 0.03f)
			hpm.setOffset(SkeletonConfigOffsets.UPPER_LEG, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG) + 0.02f)
			h.otpe.setNominalPriorsFromSkeleton(skel)
			assertTrue(h.otpe.isUChLocked(), "Unchanged HEAD/NECK proportions update must keep u_ch locked")
			assertTrue(
				vec3DiffNorm(h.otpe.uChHat, convergedBeforeProp) < 1e-12,
				"Unchanged HEAD/NECK proportions update must not overwrite uChHat",
			)

			// Shift HEAD by +20 mm via setNominalPriorsFromSkeleton -> reopen without snapping to u_z = 0, then re-converge
			val newHead = baseHead + 0.020
			hpm.setOffset(SkeletonConfigOffsets.HEAD, newHead.toFloat())
			h.otpe.setNominalPriorsFromSkeleton(skel)
			assertFalse(h.otpe.isUChLocked(), "HEAD +20 mm shift must reopen u_ch")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
			assertTrue(
				vec3DiffNorm(h.otpe.uChHat, convergedBeforeProp) < 1e-12,
				"Reopen must retain prior converged uChHat as initial anchor (no snap to u_z = 0)",
			)
			h.bus.setHeadNeckOffsets(newHead, baseNeck)
			val targetAfterHead = doubleArrayOf(h.uChTrue[0], h.uChTrue[1], h.uChTrue[2] + 0.020)
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked(), "u_ch must re-lock after HEAD pivot shift")
			assertTrue(
				h.uChErrM(targetAfterHead) < 0.020,
				"u_ch must re-converge to shifted HEAD pivot: ${h.uChErrM(targetAfterHead) * 100.0} cm",
			)

			// Shift NECK by +15 mm directly via live bus.setHeadNeckOffsets (UI slider edit) -> reopen and re-converge
			val convergedBeforeNeck = h.otpe.uChHat.copyOf()
			val newNeck = baseNeck + 0.015
			h.bus.setHeadNeckOffsets(newHead, newNeck)
			h.step(t, dt)
			t += dt
			assertFalse(h.otpe.isUChLocked(), "Live bus NECK +15 mm slider edit must reopen u_ch")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
			assertTrue(
				vec3DiffNorm(h.otpe.uChHat, convergedBeforeNeck) < 1e-12,
				"Live pivot reopen must preserve uChHat anchor",
			)
			val targetAfterNeck = doubleArrayOf(h.uChTrue[0], h.uChTrue[1] - 0.015, h.uChTrue[2] + 0.020)
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked(), "u_ch must re-lock after live NECK slider edit")
			assertTrue(
				h.uChErrM(targetAfterNeck) < 0.020,
				"u_ch must re-converge to shifted NECK pivot: ${h.uChErrM(targetAfterNeck) * 100.0} cm",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test3_MountTransportWithoutAnyKeptPriorRotationAndInvalidation() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			val chestTr = trackers[TrackerPosition.CHEST]!!
			chestTr.resetsHandler.mountingOrientation = quatAxisY(10.0)

			val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
			val baseHead = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val baseNeck = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			h.headShiftTrueM = baseHead
			h.neckLenTrueM = baseNeck
			h.bus.setHeadNeckOffsets(baseHead, baseNeck)

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.onMountingOrFullReset(skel)
			var t = 0.0
			val dt = 0.01
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked(), "Pre-transport u_ch must be locked")

			// Exact live Auto-Mount call order with strapGamma = 0.90 (anyKept == false!) and +25 deg chest mount change
			val oldQ = DoubleArray(4).also { chestTr.resetsHandler.copyRightMountRotD(it) }
			val uChOld = h.otpe.uChHat.copyOf()
			chestTr.resetsHandler.mountingOrientation = quatAxisY(35.0) // +25 deg
			val newQ = DoubleArray(4).also { chestTr.resetsHandler.copyRightMountRotD(it) }

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.90 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
			)
			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.onMountingOrFullReset(skel)

			assertFalse(h.otpe.isUChLocked(), "Mount transport must reopen u_ch for verification/re-learning")
			val uChTransported = h.otpe.uChHat.copyOf()
			val invErr = vec3DiffNorm(quat4MatVec3(newQ, uChTransported), quat4MatVec3(oldQ, uChOld))
			assertTrue(invErr < 1e-12, "Exact algebraic transport R(M_new)*u_new == R(M_old)*u_old failed: $invErr")

			// Step 3 s of quiet upright ticks: uChHat must NOT snap back to u_z = 0 (proves uChPrior was rotated too)
			h.rotAmpScale = 0.01
			h.rootOscScale = 0.01
			for (k in 0 until 300) {
				h.step(t, dt)
				t += dt
			}
			val quietDriftM = vec3DiffNorm(h.otpe.uChHat, uChTransported)
			assertTrue(
				quietDriftM < 0.005,
				"Quiet upright ticks after +25 deg transport must hold rotated uChPrior (< 5 mm): ${quietDriftM * 1000.0} mm",
			)

			// > 75 deg (+90 deg) chest mount change must cold-reset u_ch to [0, nomY, 0]
			val nomY = max(
				0.14,
				(
					skel.humanPoseManager.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble() +
						skel.humanPoseManager.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
					) *
					0.45,
			)
			chestTr.resetsHandler.mountingOrientation = quatAxisY(125.0) // +90 deg from 35 deg
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
			)
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked())
			assertEquals(0.0, h.otpe.uChHat[0], 1e-12)
			assertEquals(nomY, h.otpe.uChHat[1], 1e-12)
			assertEquals(0.0, h.otpe.uChHat[2], 1e-12)

			// Re-converge, then chest role swap (!chestCanKeep -> allowKeepMask[1,6,7,8] = false) must cold-reset u_ch
			h.rotAmpScale = 1.0
			h.rootOscScale = 1.0
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked())
			val swapMask = BooleanArray(9) { true }
			swapMask[1] = false
			swapMask[6] = false
			swapMask[7] = false
			swapMask[IkDefaults.EDGE_HIP_CHEST_DIRECT] = false
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.20 },
				skeleton = skel,
				allowKeepMask = swapMask,
			)
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked(), "Chest role swap must unlock u_ch")
			assertEquals(0.0, h.otpe.uChHat[0], 1e-12)
			assertEquals(nomY, h.otpe.uChHat[1], 1e-12)
			assertEquals(0.0, h.otpe.uChHat[2], 1e-12)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test4_HighGFastSpinAndChestPokeRejection3DKxyz() {
		// Case A: 250 deg/s constant upright spin with 20 deg drifted chest yaw (LESSONS_LEARNED Sec 14 P1)
		val hSpin = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
		hSpin.hmdFollowsChest = false
		hSpin.chestSpinDegS = 250.0
		hSpin.chestYawDriftRad = Math.toRadians(20.0)
		hSpin.rotAmpScale = 0.25
		hSpin.rootOscScale = 0.0
		hSpin.otpe.onMountingOrFullReset()
		val spinPrior = hSpin.otpe.uChHat.copyOf()
		for (k in 0 until 1500) {
			hSpin.step(k * 0.01, 0.01)
		}
		assertEquals(0.0, hSpin.otpe.getUChMinEig(), 1e-12, "250 deg/s upright spin must accumulate 0 Gram")
		assertTrue(
			vec3DiffNorm(hSpin.otpe.uChHat, spinPrior) < 1e-12,
			"250 deg/s upright spin must leave uChHat at exact prior",
		)
		assertFalse(hSpin.otpe.isUChLocked())

		// Case B: High-G circular orbital motion (||a_ch|| >= 8.1 m/s^2 > 6.0 m/s^2) with moderate chest angular speed
		val hHighG = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
		hHighG.orbitRadiusM = 0.50
		hHighG.orbitFreqHz = 0.80
		hHighG.rotAmpScale = 0.50
		hHighG.otpe.onMountingOrFullReset()
		val highGPrior = hHighG.otpe.uChHat.copyOf()
		for (k in 0 until 1500) {
			hHighG.step(k * 0.01, 0.01)
		}
		assertEquals(0.0, hHighG.otpe.getUChMinEig(), 1e-12, "High-G ||a_ch|| > 6.0 m/s^2 must accumulate 0 Gram")
		assertTrue(
			vec3DiffNorm(hHighG.otpe.uChHat, highGPrior) < 1e-12,
			"High-G centripetal regime must leave uChHat at exact prior",
		)
		assertFalse(hHighG.otpe.isUChLocked())

		// Case C: Clean 3D motion punctuated by 15 m/s^2 in-place chest pokes -> 3D Cauchy-4 rejects pokes cleanly
		val hPoke = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
		hPoke.otpe.onMountingOrFullReset()
		for (k in 0 until 4500) {
			val mod = k % 100
			val poke = when {
				mod in 40..44 -> 15.0
				mod in 80..83 -> 4.5
				else -> 0.0
			}
			hPoke.step(k * 0.01, 0.01, chestPokeX = poke, chestPokeZ = -0.6 * poke)
		}
		assertTrue(hPoke.otpe.isUChLocked(), "Chest pokes must not prevent u_ch lock")
		assertTrue(hPoke.uChErrM() < 0.020, "3D Cauchy-4 must reject chest pokes (< 2.0 cm): ${hPoke.uChErrM() * 100.0} cm")
	}

	@Test
	fun test5_BackChestAndInwardPcbFrontChestConvergence() {
		// Back-chest strap (u_z = -11 cm)
		val hBack = NeckHarness(doubleArrayOf(0.00, 0.20, -0.11))
		hBack.otpe.onMountingOrFullReset()
		for (k in 0 until 4500) {
			hBack.step(k * 0.01, 0.01)
		}
		assertTrue(hBack.otpe.isUChLocked(), "Back-chest u_ch must lock")
		assertTrue(hBack.uChErrM() < 0.020, "Back-chest u_ch error must be < 2.0 cm: ${hBack.uChErrM() * 100.0} cm")

		// Inward-PCB front-chest strap (u_z = +10 cm)
		val hFront = NeckHarness(doubleArrayOf(-0.01, 0.19, 0.10))
		hFront.otpe.onMountingOrFullReset()
		for (k in 0 until 4500) {
			hFront.step(k * 0.01, 0.01)
		}
		assertTrue(hFront.otpe.isUChLocked(), "Front-chest u_ch must lock")
		assertTrue(hFront.uChErrM() < 0.020, "Front-chest u_ch error must be < 2.0 cm: ${hFront.uChErrM() * 100.0} cm")
	}

	@Test
	fun test6_PauseUnpauseYawResetPolarityConfirmAndResetCold() {
		val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
		h.otpe.onMountingOrFullReset()
		val nomY = h.otpe.uChHat[1]
		var t = 0.0
		val dt = 0.01
		for (k in 0 until 4500) {
			h.step(t, dt)
			t += dt
		}
		assertTrue(h.otpe.isUChLocked())
		val lockedUCh = h.otpe.uChHat.copyOf()

		// onYawReset (also invoked on unpause/recenter) preserves uChHat and uChLocked
		h.otpe.onYawReset()
		assertTrue(h.otpe.isUChLocked(), "onYawReset must preserve uChLocked")
		assertTrue(vec3DiffNorm(h.otpe.uChHat, lockedUCh) < 1e-12, "onYawReset must preserve uChHat")

		// Non-chest slot reset (slot 4 = R_THIGH) must leave u_ch untouched
		h.otpe.resetEdgesTouchingSlot(4, preservePrior = false)
		assertTrue(h.otpe.isUChLocked(), "Non-chest slot reset must preserve uChLocked")
		assertTrue(vec3DiffNorm(h.otpe.uChHat, lockedUCh) < 1e-12, "Non-chest slot reset must preserve uChHat")

		// Chest polarity confirm (preservePrior = true) reopens u_ch while keeping valid uChHat as uChPrior
		h.otpe.resetEdgesTouchingSlot(2, preservePrior = true)
		assertFalse(h.otpe.isUChLocked(), "Chest polarity confirm must reopen u_ch")
		assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
		assertTrue(vec3DiffNorm(h.otpe.uChHat, lockedUCh) < 1e-12, "Chest preservePrior must retain uChHat")

		// Quiet ticks verify uChPrior retained (no snap back to u_z = 0), then active motion re-locks
		h.rotAmpScale = 0.01
		h.rootOscScale = 0.01
		for (k in 0 until 300) {
			h.step(t, dt)
			t += dt
		}
		assertTrue(vec3DiffNorm(h.otpe.uChHat, lockedUCh) < 0.005, "Quiet ticks after preservePrior must keep uChPrior")

		h.rotAmpScale = 1.0
		h.rootOscScale = 1.0
		for (k in 0 until 4500) {
			h.step(t, dt)
			t += dt
		}
		assertTrue(h.otpe.isUChLocked(), "u_ch must re-lock after polarity confirm")

		// Chest swap (preservePrior = false) must hard-reset u_ch to cold nominal
		h.otpe.resetEdgesTouchingSlot(2, preservePrior = false)
		assertFalse(h.otpe.isUChLocked(), "Chest swap must unlock u_ch")
		assertEquals(0.0, h.otpe.uChHat[0], 1e-12)
		assertEquals(nomY, h.otpe.uChHat[1], 1e-12)
		assertEquals(0.0, h.otpe.uChHat[2], 1e-12)

		// Re-converge, then resetCold() resets u_ch to cold nominal and unlocks
		for (k in 0 until 4500) {
			h.step(t, dt)
			t += dt
		}
		assertTrue(h.otpe.isUChLocked())
		h.otpe.resetCold()
		assertFalse(h.otpe.isUChLocked(), "resetCold must unlock u_ch")
		assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
		assertEquals(0.0, h.otpe.uChHat[0], 1e-12)
		assertEquals(nomY, h.otpe.uChHat[1], 1e-12)
		assertEquals(0.0, h.otpe.uChHat[2], 1e-12)
	}

	@Test
	fun test7_AutoMountUnchangedVerifiedKeepsLockWhileChestShiftedReopens() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
			val baseHead = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val baseNeck = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			h.headShiftTrueM = baseHead
			h.neckLenTrueM = baseNeck
			h.bus.setHeadNeckOffsets(baseHead, baseNeck)

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.onMountingOrFullReset(skel)
			var t = 0.0
			val dt = 0.01
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked())
			val converged = h.otpe.uChHat.copyOf()

			// Mid-session unchanged-mount verified Auto-Mount preserves uChLocked == true
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
				verifiedMask = 0x3F,
				shiftedMask = 0,
			)
			h.otpe.onMountingOrFullReset(skel)
			assertTrue(h.otpe.isUChLocked(), "Unchanged-mount verified Auto-Mount must preserve already-locked u_ch")
			assertTrue(vec3DiffNorm(h.otpe.uChHat, converged) < 1e-12)

			// Auto-Mount Rao chest-edge shift (shiftedMask bit 1 = WAIST->CHEST) reopens u_ch keeping valid anchor
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
				verifiedMask = 0,
				shiftedMask = 1 shl 1,
			)
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked(), "Chest-edge shiftedMask must reopen u_ch")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
			assertTrue(vec3DiffNorm(h.otpe.uChHat, converged) < 1e-12, "Reopen on shift must keep anchor without jump")

			// Re-lock, then check 9T WAIST-dropout fallback: E8 (HIP->CHEST direct) shiftedMask also reopens u_ch
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked())
			val convergedE8 = h.otpe.uChHat.copyOf()
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
				verifiedMask = 0,
				shiftedMask = 1 shl IkDefaults.EDGE_HIP_CHEST_DIRECT,
			)
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked(), "E8 direct chest shiftedMask must reopen u_ch even on 9T")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
			assertTrue(vec3DiffNorm(h.otpe.uChHat, convergedE8) < 1e-12)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test8_ManualResetClearsGramAndLegOnlyVerifyReopensUCh() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			val h = NeckHarness(doubleArrayOf(0.01, 0.19, 0.10))
			val baseHead = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val baseNeck = skel.humanPoseManager.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			h.headShiftTrueM = baseHead
			h.neckLenTrueM = baseNeck
			h.bus.setHeadNeckOffsets(baseHead, baseNeck)

			h.otpe.setNominalPriorsFromSkeleton(skel)
			h.otpe.onMountingOrFullReset(skel)
			var t = 0.0
			val dt = 0.01
			// Drive well past high minEig (>> 160) so stale 0.25*gramCh retention would falsely stay >= 40
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked())
			assertTrue(h.otpe.getUChMinEig() > 160.0, "Pre-reset minEig must exceed 160: ${h.otpe.getUChMinEig()}")
			val converged = h.otpe.uChHat.copyOf()

			// (a) Manual onMountingOrFullReset with unchanged mount clears gramCh completely -> quiet ticks MUST NOT re-lock
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked(), "Manual mount/full reset must unlock u_ch")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0, "Manual mount/full reset must clear gramCh")
			assertTrue(vec3DiffNorm(h.otpe.uChHat, converged) < 1e-12, "Manual reset must preserve valid uChHat anchor")

			h.rotAmpScale = 0.01
			h.rootOscScale = 0.01
			for (k in 0 until 1500) {
				h.step(t, dt)
				t += dt
			}
			assertFalse(h.otpe.isUChLocked(), "Quiet ticks after manual reset must NOT re-lock prematurely")
			assertTrue(
				h.otpe.getUChMinEig() < OnlineTrackerPositionEstimator.UCH_SIGMA_MIN_THRESH,
				"Quiet post-reset minEig must stay below 40: ${h.otpe.getUChMinEig()}",
			)
			assertTrue(vec3DiffNorm(h.otpe.uChHat, converged) < 0.005, "Quiet ticks must hold preserved uChPrior anchor")

			// Fresh active excitation (>= 40.0 minEig + 10 s stability) re-locks cleanly
			h.rotAmpScale = 1.0
			h.rootOscScale = 1.0
			for (k in 0 until 4500) {
				h.step(t, dt)
				t += dt
			}
			assertTrue(h.otpe.isUChLocked(), "Fresh active excitation must re-lock u_ch")
			val relocked = h.otpe.uChHat.copyOf()

			// (b) Leg-only verifiedMask = 0x3C (E2..E5 verified, chest edges E1 & E8 NOT verified) must reopen u_ch keeping anchor
			h.otpe.mergeWarmStartPerEdgeGuarded(
				savedOffsets = h.savedOffsetsMap(),
				strapGamma = DoubleArray(9) { 0.25 },
				skeleton = skel,
				allowKeepMask = BooleanArray(9) { true },
				verifiedMask = 0x3C,
				shiftedMask = 0,
			)
			h.otpe.onMountingOrFullReset(skel)
			assertFalse(h.otpe.isUChLocked(), "Leg-only verifiedMask=0x3C (chest unverified) must reopen u_ch")
			assertEquals(0.0, h.otpe.getUChMinEig(), 0.0)
			assertTrue(vec3DiffNorm(h.otpe.uChHat, relocked) < 1e-12, "Leg-only reopen must keep valid uChHat anchor")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}
}

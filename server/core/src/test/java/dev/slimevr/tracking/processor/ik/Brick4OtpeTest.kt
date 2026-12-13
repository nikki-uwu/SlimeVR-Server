package dev.slimevr.tracking.processor.ik

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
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
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Clean-room black-box verification suite for Brick 4 [OnlineTrackerPositionEstimator] (`OTPE`),
 * exercised exclusively via [FrontEndSignalBus] + [PostureAndStandingState] + `stepFromBus` /
 * `updateFromSkeleton`.
 *
 * Invariants tested:
 *  1. 6T/7T/9T topology (`E0..E5, E8` solved; `E6/E7` static priors, `isLockedGreen()` gated on active torso+leg edges).
 *  2. Continuous Cauchy-4 poke rejection scaled by observed `||y||`.
 *  3. Quiet BCLS torso debiasing & pre-lock `0.25x` non-upright `E0` bootstrap.
 *  4. `EB_VER` verify-instead-of-wipe (excluded from `isTorsoLegAllGreen()`) & polarity `preservePrior=true` vs swap `false`.
 *  5. Post-GREEN 2-bout yaw-aligned slip detection (zero false slip under 35 deg yaw drift) & 12 cm shift re-learn.
 *  6. Full `R_right` `75 deg` transport & Day-2 cold-boot unmounted slot masking (`!hasResetApplied`).
 *  7. Unified `mergeWarmStartPerEdgeGuarded` + one-shot `autocalVerifiedMask` handoff.
 *  8. `uChHat` convergence + `[0.25, 0.90] Hz` CoM band-pass + `< 1e-20` FTZ flush.
 *  9. `BgRef` capped `6x6` fusion & `clearBackgroundState()` exact revert.
 * 10. `M4a` 2-window disjoint re-anchor (`E0..E5` only, `E6..E8` excluded).
 * 11. `seedConvergedStrapsForReplay` & `0 B/tick` hot-path allocation check (`ThreadMXBean`).
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 128 MB RAM, 0 GPU VRAM.
 */
class Brick4OtpeTest {

	private class OtpeHarness(val hasWaist: Boolean = true, val hasArms: Boolean = true) {
		val uTrue = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val uChTrue = doubleArrayOf(0.025, 0.285, -0.020)
		val aWorld = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val yawDriftRad = DoubleArray(9)
		val basePitchRad = DoubleArray(9)
		var hmdYOffsetM = 0.0
		var ampScale = 1.0
		var rootOscScale = 1.0
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState()
		val otpe = OnlineTrackerPositionEstimator()
		private val pNow = DoubleArray(27)
		private val pPlus = DoubleArray(27)
		private val pMinus = DoubleArray(27)
		private val rTmp = DoubleArray(81)

		init {
			otpe.setActiveTopology(hasWaist, hasArms, hasArms)
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
				otpe.copyEdgePrior(e, uTrue[e])
				if (e < 6 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) {
					val s = if (e % 2 == 0) 1.0 else -1.0
					uTrue[e][0] += 0.022 * s
					uTrue[e][1] += 0.015 * s
					uTrue[e][2] -= 0.018 * s
					uTrue[e][3] -= 0.020 * s
					uTrue[e][4] -= 0.015 * s
					uTrue[e][5] += 0.020 * s
				}
			}
		}

		private fun evalR(t: Double, s: Int, dst: DoubleArray, off: Int) {
			val amp = 0.24 * ampScale
			val rx = basePitchRad[s] + amp * sin(2.0 * PI * (1.05 + 0.13 * s) * t + 0.7 * s)
			val ry = amp * sin(2.0 * PI * (1.23 + 0.11 * ((s + 3) % 9)) * t + 1.3 * s + 0.4)
			val rz = amp * sin(2.0 * PI * (1.37 + 0.09 * ((s + 5) % 9)) * t + 2.1 * s + 0.9)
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

		private fun evalAllPos(t: Double, rBuf: DoubleArray, pBuf: DoubleArray, pHmdOut: DoubleArray?) {
			for (s in 0 until 9) evalR(t, s, rBuf, s * 9)
			pBuf[0] = 0.12 * rootOscScale * sin(2.0 * PI * 0.55 * t)
			pBuf[1] = 1.00 + 0.03 * rootOscScale * sin(2.0 * PI * 0.70 * t)
			pBuf[2] = 0.12 * rootOscScale * cos(2.0 * PI * 0.55 * t)
			fun link(e: Int, par: Int, ch: Int) {
				System.arraycopy(pBuf, par * 3, pBuf, ch * 3, 3)
				addMatVec(rBuf, par * 9, uTrue[e], 0, 1.0, pBuf, ch * 3)
				addMatVec(rBuf, ch * 9, uTrue[e], 3, -1.0, pBuf, ch * 3)
			}
			if (hasWaist) {
				link(0, 0, 1)
				link(1, 1, 2)
			} else {
				System.arraycopy(pBuf, 0, pBuf, 3, 3)
				System.arraycopy(rBuf, 0, rBuf, 9, 9)
				link(IkDefaults.EDGE_HIP_CHEST_DIRECT, 0, 2)
			}
			link(2, 0, 3)
			link(3, 0, 4)
			link(4, 3, 5)
			link(5, 4, 6)
			link(6, 2, 7)
			link(7, 2, 8)
			if (pHmdOut != null) {
				System.arraycopy(pBuf, 6, pHmdOut, 0, 3)
				addMatVec(rBuf, 18, uChTrue, 0, 1.0, pHmdOut, 0)
				pHmdOut[1] += 0.10 + hmdYOffsetM
				pHmdOut[2] -= 0.10
			}
		}

		fun sample(t: Double) {
			val h = 1e-4
			val invH2 = 1.0 / (h * h)
			evalAllPos(t + h, rTmp, pPlus, null)
			evalAllPos(t - h, rTmp, pMinus, null)
			evalAllPos(t, rAdj, pNow, pHmd)
			for (s in 0 until 9) {
				val aOff = s * 3
				val ax = (pPlus[aOff] - 2.0 * pNow[aOff] + pMinus[aOff]) * invH2
				val ay = (pPlus[aOff + 1] - 2.0 * pNow[aOff + 1] + pMinus[aOff + 1]) * invH2
				val az = (pPlus[aOff + 2] - 2.0 * pNow[aOff + 2] + pMinus[aOff + 2]) * invH2
				val psi = yawDriftRad[s]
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

		fun step(t: Double, dt: Double, enforceLiveGuard: Boolean = true, pokeSlot: Int = -1, pokeAcc: Double = 0.0) {
			sample(t)
			if (pokeSlot in 0 until 9 && pokeAcc != 0.0) {
				aWorld[pokeSlot * 3 + 0] += pokeAcc
				aWorld[pokeSlot * 3 + 2] -= 0.7 * pokeAcc
			}
			bus.stepDirect(dt, aWorld, rAdj, pHmd, qHmd, true, null, 0.0, hasWaist, hasArms, hasArms)
			ps.updateDirect(dt, pHmd[0], pHmd[1], pHmd[2], true, qHmd[0], qHmd[1], qHmd[2], qHmd[3], true, rAdj, hasWaist, bus)
			otpe.stepFromBus(bus, ps, dt, enforceLiveGuard)
		}

		fun errM(e: Int, target6: DoubleArray = uTrue[e]): Double {
			val est = DoubleArray(6)
			otpe.copyEdgeU(e, est)
			val ep = sqrt(
				(est[0] - target6[0]) *
					(est[0] - target6[0]) +
					(est[1] - target6[1]) *
					(est[1] - target6[1]) +
					(est[2] - target6[2]) *
					(est[2] - target6[2]),
			)
			val ec = sqrt(
				(est[3] - target6[3]) *
					(est[3] - target6[3]) +
					(est[4] - target6[4]) *
					(est[4] - target6[4]) +
					(est[5] - target6[5]) *
					(est[5] - target6[5]),
			)
			return max(ep, ec)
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

	private fun quatAxisY(deg: Double): Quaternion {
		val half = Math.toRadians(deg) * 0.5
		return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f).unit()
	}

	@Test
	fun test1_Topology6T7T9TStaticArmPriorsAndConvergence() {
		val h9 = OtpeHarness(hasWaist = true, hasArms = true)
		h9.otpe.onMountingOrFullReset()
		assertFalse(h9.otpe.isEdgeSolved(6))
		assertFalse(h9.otpe.isEdgeSolved(7))
		val e6Prior = DoubleArray(6).also { h9.otpe.copyEdgePrior(6, it) }
		val e7Prior = DoubleArray(6).also { h9.otpe.copyEdgePrior(7, it) }

		for (k in 0 until 2400) h9.step(k * 0.01, 0.01)
		assertTrue(h9.otpe.isAllGreen() && h9.otpe.isTorsoLegAllGreen() && h9.otpe.isLockedGreen())
		for (e in 0 until 6) assertTrue(h9.errM(e) < 0.020, "9T edge $e err=${h9.errM(e) * 100.0} cm")
		val e6Now = DoubleArray(6).also { h9.otpe.copyEdgeU(6, it) }
		val e7Now = DoubleArray(6).also { h9.otpe.copyEdgeU(7, it) }
		assertEquals(0.0, h9.otpe.getEdgeOnlineMinEig(6), 0.0)
		assertEquals(0.0, h9.otpe.getEdgeOnlineMinEig(7), 0.0)
		for (i in 0 until 6) {
			assertEquals(e6Prior[i], e6Now[i], 1e-12)
			assertEquals(e7Prior[i], e7Now[i], 1e-12)
		}

		h9.otpe.setActiveTopology(waist = true, leftArm = false, rightArm = false)
		assertEquals(6, h9.otpe.activeEdgeCount(), "7T has 6 active edges E0..E5")

		val h6 = OtpeHarness(hasWaist = false, hasArms = false)
		h6.otpe.onMountingOrFullReset()
		assertFalse(h6.otpe.isEdgeActive(0) || h6.otpe.isEdgeActive(1))
		assertTrue(h6.otpe.isEdgeActive(IkDefaults.EDGE_HIP_CHEST_DIRECT))
		assertEquals(5, h6.otpe.activeEdgeCount(), "6T has 5 active edges E2..E5, E8")
		for (k in 0 until 2400) h6.step(k * 0.01, 0.01)
		assertTrue(h6.otpe.isAllGreen() && h6.otpe.isLockedGreen())
		for (e in intArrayOf(2, 3, 4, 5, IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
			assertTrue(h6.errM(e) < 0.025, "6T edge $e err=${h6.errM(e) * 100.0} cm")
		}
	}

	@Test
	fun test2_Cauchy4PokeRejectionScaledByObservedY() {
		val hClean = OtpeHarness()
		val hPoked = OtpeHarness()
		hClean.otpe.onMountingOrFullReset()
		hPoked.otpe.onMountingOrFullReset()
		for (k in 0 until 2400) {
			val t = k * 0.01
			hClean.step(t, 0.01)
			val inPoke = (k in 300..2100) && (k % 200 in 0..19)
			hPoked.step(t, 0.01, pokeSlot = if (inPoke) 5 else -1, pokeAcc = 16.0)
		}
		assertTrue(hClean.errM(4) < 0.020)
		assertTrue(hPoked.errM(4) < 0.035, "Cauchy-4 must resist E4 pokes: err=${hPoked.errM(4) * 100.0} cm")
	}

	@Test
	fun test3_QuietBclsTorsoDebiasingAndNonUprightE0Bootstrap() {
		val hQuiet = OtpeHarness().apply {
			ampScale = 0.008
			rootOscScale = 0.02
			otpe.onMountingOrFullReset()
		}
		for (k in 0 until 600) hQuiet.step(k * 0.01, 0.01)
		assertFalse(hQuiet.otpe.isEdgeGreen(0), "Quiet noise alone must never lock torso edge E0")
		assertTrue(hQuiet.otpe.getEdgeOnlineMinEig(0) < OnlineTrackerPositionEstimator.TORSO_SIGMA_MIN_THRESH)

		val hBend = OtpeHarness().apply {
			ampScale = 0.01
			rootOscScale = 0.0
			otpe.onMountingOrFullReset()
		}
		var t = 0.0
		for (k in 0 until 200) {
			hBend.step(t, 0.01, enforceLiveGuard = true)
			t += 0.01
		}
		assertTrue(hBend.ps.uprightOtpe)
		hBend.ampScale = 0.85
		hBend.rootOscScale = 0.4
		hBend.basePitchRad[0] = Math.toRadians(35.0)
		hBend.basePitchRad[1] = Math.toRadians(35.0)
		hBend.basePitchRad[2] = Math.toRadians(35.0)
		hBend.hmdYOffsetM = -0.38
		var sawNonUpright = false
		for (k in 0 until 600) {
			hBend.step(t, 0.01, enforceLiveGuard = true)
			if (!hBend.ps.uprightOtpe) sawNonUpright = true
			t += 0.01
		}
		assertTrue(sawNonUpright)
		hBend.ampScale = 0.005
		hBend.rootOscScale = 0.0
		hBend.basePitchRad.fill(0.0)
		hBend.hmdYOffsetM = 0.0
		for (k in 0 until 150) {
			hBend.step(t, 0.01, enforceLiveGuard = true)
			t += 0.01
		}
		assertTrue(hBend.otpe.getEdgeOnlineMinEig(0) > 5.0, "Non-upright 0.25x bootstrap must accumulate E0 Gram")
		for (e in 1..5) assertEquals(0.0, hBend.otpe.getEdgeOnlineMinEig(e), 1e-6, "Non-E0 edge $e must stay 0 during bend")
	}

	@Test
	fun test4_EbVerVerifyInsteadOfWipeAndPolarityVsSwapReset() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 60.0 }, h.uChTrue)
		val uBeforeE2 = DoubleArray(6).also { h.otpe.copyEdgeU(2, it) }

		// Polarity preservePrior=true -> EB_VER, excluded from isTorsoLegAllGreen(), preserves uHat
		h.otpe.resetEdgesTouchingSlot(0, preservePrior = true)
		assertTrue(h.otpe.isEdgeVerifying(0) && h.otpe.isEdgeVerifying(2) && h.otpe.isEdgeVerifying(3))
		assertFalse(h.otpe.isTorsoLegAllGreen(), "EB_VER edges must be excluded from isTorsoLegAllGreen()")
		assertFalse(h.otpe.isLockedGreen())
		val uPreserved = DoubleArray(6).also { h.otpe.copyEdgeU(2, it) }
		for (i in 0 until 6) assertEquals(uBeforeE2[i], uPreserved[i], 1e-12)

		for (k in 0 until 750) h.step(k * 0.01, 0.01)
		assertFalse(h.otpe.isEdgeVerifying(0) || h.otpe.isEdgeVerifying(2) || h.otpe.isEdgeVerifying(3))
		assertTrue(h.otpe.isTorsoLegAllGreen())

		// Swap preservePrior=false -> hard-wipe to nominal prior
		val nomE2 = DoubleArray(6).also { OnlineTrackerPositionEstimator().copyEdgePrior(2, it) }
		h.otpe.resetEdgesTouchingSlot(0, preservePrior = false)
		assertFalse(h.otpe.isEdgeVerifying(2) || h.otpe.isEdgeGreen(2))
		assertEquals(0.0, h.otpe.getEdgeOnlineMinEig(2), 0.0)
		val uWiped = DoubleArray(6).also { h.otpe.copyEdgeU(2, it) }
		for (i in 0 until 6) assertEquals(nomE2[i], uWiped[i], 1e-12)
	}

	@Test
	fun test5_PostGreen2BoutYawAlignedSlipDetectionAndRelearn() {
		// Subcase A: 35 deg yaw drift on L_SH with unchanged strap -> ZERO false slip
		val hDrift = OtpeHarness()
		hDrift.otpe.seedConvergedStrapsForReplay(hDrift.uTrue, DoubleArray(9) { 65.0 }, hDrift.uChTrue)
		hDrift.yawDriftRad[5] = Math.toRadians(35.0)
		for (k in 0 until 1200) hDrift.step(k * 0.02, 0.02)
		assertFalse(hDrift.otpe.isEdgeSuspectedSlip(4), "35 deg yaw drift must NOT trigger false slip")
		assertTrue(hDrift.otpe.isEdgeGreen(4) && hDrift.errM(4) < 1e-9)

		// Subcase B: 12 cm axial physical shift on L_SH (inward within [0.075, 0.45] m shin bounds, relRms >= 0.30) -> 2-bout slip & re-learn
		val hSlip = OtpeHarness()
		hSlip.otpe.seedConvergedStrapsForReplay(hSlip.uTrue, DoubleArray(9) { 65.0 }, hSlip.uChTrue)
		val shifted = hSlip.uTrue[4].copyOf().also { it[4] -= 0.12 }
		System.arraycopy(shifted, 0, hSlip.uTrue[4], 0, 6)
		var sawSlip = false
		for (k in 0 until 2400) {
			hSlip.step(k * 0.02, 0.02)
			if (hSlip.otpe.isEdgeSuspectedSlip(4)) sawSlip = true
		}
		assertTrue(sawSlip, "12 cm shift must trigger post-GREEN 2-bout slip on E4")
		assertTrue(hSlip.errM(4, shifted) < 0.035, "E4 must re-learn to shifted lever arm: err=${hSlip.errM(4, shifted) * 100.0} cm")
	}

	@Test
	fun test6_FullRRight75DegTransportAndDay2ColdBootUnmountedMasking() {
		val (skel, trackers) = makeFull9Skeleton()
		try {
			val lSh = trackers[TrackerPosition.LEFT_LOWER_LEG]!!
			val hRef = OtpeHarness()
			val savedMap = LinkedHashMap<String, DoubleArray>()
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) savedMap[ed.name] = hRef.uTrue[ed.index].copyOf()

			// Day-2 cold boot (!hasResetApplied) with random power-on mount -> saved straps survive Auto-Mount
			val otpeDay2 = OnlineTrackerPositionEstimator()
			assertTrue(otpeDay2.mergeWarmStartPerEdgeGuarded(savedMap) >= 6)
			lSh.resetsHandler.mountingOrientation = quatAxisY(115.0)
			assertFalse(lSh.resetsHandler.hasResetApplied)
			otpeDay2.captureCurrentMountRotFix(skel)
			val hasFlags = BooleanArray(9).also { otpeDay2.copyHasMountFlags(it) }
			assertFalse(hasFlags[5], "Cold-boot unmounted slot must be masked out")
			lSh.resetsHandler.mountingOrientation = Quaternion.IDENTITY
			otpeDay2.onMountingOrFullReset(skel)
			val gotDay2 = DoubleArray(6).also { otpeDay2.copyEdgeU(4, it) }
			for (i in 0 until 6) assertEquals(hRef.uTrue[4][i], gotDay2[i], 1e-9, "Day-2 Auto-Mount must NOT wipe E4")

			// Same-day clean reset -> 60 deg (< 75 deg) R_right transport preserves GREEN & exact rotated u_c
			val otpeSame = OnlineTrackerPositionEstimator()
			otpeSame.seedConvergedStrapsForReplay(hRef.uTrue, DoubleArray(9) { 60.0 }, hRef.uChTrue)
			trackers.values.forEach { it.resetsHandler.lastResetQuaternion = Quaternion.IDENTITY }
			lSh.resetsHandler.mountingOrientation = quatAxisY(20.0)
			otpeSame.captureCurrentMountRotFix(skel)
			val oldQ = DoubleArray(4).also { lSh.resetsHandler.copyRightMountRotD(it) }
			lSh.resetsHandler.mountingOrientation = quatAxisY(80.0)
			val newQ = DoubleArray(4).also { lSh.resetsHandler.copyRightMountRotD(it) }
			otpeSame.onMountingOrFullReset(skel)
			assertTrue(otpeSame.isEdgeGreen(4), "60 deg (< 75 deg) R_right transport must preserve E4 GREEN")
			val dmR = DoubleArray(9)
			IkMath.quatToMat3(
				newQ[3] * oldQ[0] - newQ[0] * oldQ[3] - newQ[1] * oldQ[2] + newQ[2] * oldQ[1],
				newQ[3] * oldQ[1] + newQ[0] * oldQ[2] - newQ[1] * oldQ[3] - newQ[2] * oldQ[0],
				newQ[3] * oldQ[2] - newQ[0] * oldQ[1] + newQ[1] * oldQ[0] - newQ[2] * oldQ[3],
				newQ[3] * oldQ[3] + newQ[0] * oldQ[0] + newQ[1] * oldQ[1] + newQ[2] * oldQ[2],
				dmR,
				0,
			)
			val uOld = hRef.uTrue[4]
			val gotE4 = DoubleArray(6).also { otpeSame.copyEdgeU(4, it) }
			assertEquals(dmR[0] * uOld[3] + dmR[1] * uOld[4] + dmR[2] * uOld[5], gotE4[3], 1e-7)
			assertEquals(dmR[3] * uOld[3] + dmR[4] * uOld[4] + dmR[5] * uOld[5], gotE4[4], 1e-7)
			assertEquals(dmR[6] * uOld[3] + dmR[7] * uOld[4] + dmR[8] * uOld[5], gotE4[5], 1e-7)

			// > 75 deg mount jump (100 deg) must invalidate E4 cleanly
			lSh.resetsHandler.mountingOrientation = quatAxisY(180.0)
			otpeSame.onMountingOrFullReset(skel)
			assertFalse(otpeSame.isEdgeGreen(4), "> 75 deg mount jump must invalidate E4")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun test7_UnifiedMergeWarmStartPerEdgeGuardedAndAutocalVerifiedMask() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 60.0 }, h.uChTrue)
		assertEquals(
			0,
			OnlineTrackerPositionEstimator().mergeWarmStartPerEdgeGuarded(
				mapOf("L_TH->L_SH" to doubleArrayOf(0.50, 0.0, 0.50, 0.0, 0.10, 0.0)),
			),
		)

		val candE0 = h.uTrue[0].copyOf().also { it[0] += 0.005 }
		val candE4 = h.uTrue[4].copyOf().also { it[3] -= 0.015 }
		val gamma = DoubleArray(9) { 0.30 }.also { it[4] = 0.90 }
		val loaded = h.otpe.mergeWarmStartPerEdgeGuarded(
			savedOffsets = mapOf("HIP->WAIST" to candE0, "L_TH->L_SH" to candE4),
			strapGamma = gamma,
			skeleton = null,
			allowKeepMask = BooleanArray(9) { true },
			verifiedMask = (1 shl 0),
			shiftedMask = (1 shl 3),
		)
		assertTrue(loaded > 0)
		assertEquals(1 shl 0, h.otpe.getAutoCalVerifiedMask())
		assertTrue(h.otpe.isEdgeKeptInLastMerge(2))
		assertFalse(h.otpe.isEdgeGreen(3))
		val gotE4 = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		assertEquals(candE4[3], gotE4[3], 1e-9)

		h.otpe.onMountingOrFullReset()
		assertEquals(0, h.otpe.getAutoCalVerifiedMask(), "autocalVerifiedMask must consume one-shot")
		assertTrue(h.otpe.isEdgeGreen(0) && !h.otpe.isEdgeVerifying(0))
	}

	@Test
	fun onlyMeasuredArmsSurviveReloadAndWeakCalibration() {
		val h = OtpeHarness()
		val cold = h.otpe.exportOffsetsMap()
		assertEquals(6, cold.size)
		val offsets = cold.mapValues { it.value.toDoubleArray() }.toMutableMap()
		val left = h.uTrue[6].copyOf().also { it[4] += 0.02 }
		offsets["CH->L_UA"] = left
		offsets["CH->R_UA"] = h.uTrue[7]

		// Plausible legacy values do not prove that either arm was measured.
		h.otpe.mergeWarmStartPerEdgeGuarded(offsets)
		h.otpe.onYawReset()
		h.otpe.onMountingOrFullReset()
		assertFalse(h.otpe.isEdgeGreen(6) || h.otpe.isEdgeGreen(7))
		assertEquals(6, h.otpe.exportOffsetsMap().size)

		h.otpe.mergeWarmStartPerEdgeGuarded(offsets, measuredArmMask = 1 shl 6)
		h.otpe.onMountingOrFullReset()
		h.otpe.mergeWarmStartPerEdgeGuarded(emptyMap(), strapGamma = DoubleArray(9))
		h.otpe.onMountingOrFullReset()
		assertEquals(left.toList(), h.otpe.exportOffsetsMap()["CH->L_UA"])
		assertFalse(h.otpe.isEdgeWarmTrusted(7))
		assertFalse("CH->R_UA" in h.otpe.exportOffsetsMap())
	}

	@Test
	fun pendingVerificationDoesNotPublishPriorStrengthAcrossYawReset() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 60.0 }, h.uChTrue)
		val lever = Array(9) { DoubleArray(6) }
		val strength = DoubleArray(9)
		val neck = DoubleArray(3)
		val initial = h.otpe.copyHeadingSnapshot(lever, neck, strength)
		assertEquals(60.0, strength[8])
		h.otpe.onMountingOrFullReset()
		assertTrue(h.otpe.isEdgeVerifying(8))
		assertTrue(h.otpe.copyHeadingSnapshot(lever, neck, strength) > initial)
		assertEquals(0.0, strength[8])
		for (k in 0 until 360) h.step(k * 0.01, 0.01)
		assertTrue(h.otpe.isEdgeVerifying(2))
		h.otpe.onYawReset()
		h.otpe.copyHeadingSnapshot(lever, neck, strength)
		assertEquals(0.0, strength[2])
		assertTrue(lever[2].contentEquals(h.uTrue[2]))
		for (k in 360 until 720) h.step(k * 0.01, 0.01)
		assertTrue(h.otpe.isEdgeVerifying(2), "Two short bouts in different yaw frames must not combine")
		for (k in 720 until 2400) h.step(k * 0.01, 0.01)
		assertFalse(h.otpe.isEdgeVerifying(2))
		assertTrue(h.otpe.isEdgeGreen(2))
	}

	@Test
	fun test8_UChHatConvergenceComBandpassAndDenormalFtz() {
		val h = OtpeHarness()
		h.otpe.onMountingOrFullReset()
		var maxComAmp = 0.0
		for (k in 0 until 800) {
			h.step(k * 0.02, 0.02)
			if (h.otpe.comValid) maxComAmp = max(maxComAmp, abs(h.otpe.aComCh[0]) + abs(h.otpe.ahCom[0]))
		}
		assertTrue(h.otpe.comValid && maxComAmp > 0.25, "CoM bandpass must pass 0.55 Hz oscillation: $maxComAmp")
		val uChErr = sqrt(
			(h.otpe.uChHat[0] - h.uChTrue[0]) *
				(h.otpe.uChHat[0] - h.uChTrue[0]) +
				(h.otpe.uChHat[1] - h.uChTrue[1]) *
				(h.otpe.uChHat[1] - h.uChTrue[1]) +
				(h.otpe.uChHat[2] - h.uChTrue[2]) *
				(h.otpe.uChHat[2] - h.uChTrue[2]),
		)
		assertTrue(uChErr < 0.025, "uChHat error must be < 2.5 cm: ${uChErr * 100.0} cm")

		// 40 s stationary pose -> CoM bandpass rejects DC and FTZ-flushes cleanly to exact 0.0
		val aZero = DoubleArray(27)
		val rIdent = DoubleArray(81) { idx -> if (idx % 9 == 0 || idx % 9 == 4 || idx % 9 == 8) 1.0 else 0.0 }
		val pStat = doubleArrayOf(0.0, 1.65, 0.0)
		val qIdent = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		for (k in 0 until 2000) {
			h.bus.stepDirect(0.02, aZero, rIdent, pStat, qIdent)
			h.ps.updateDirect(0.02, pStat[0], pStat[1], pStat[2], true, 0.0, 0.0, 0.0, 1.0, true, rIdent, true, h.bus)
			h.otpe.stepFromBus(h.bus, h.ps, 0.02, enforceLiveGuard = false)
		}
		for (i in 0 until 3) {
			assertEquals(0.0, h.otpe.aComCh[i], 0.0)
			assertEquals(0.0, h.otpe.ahCom[i], 0.0)
		}
		for (i in 0 until 9) assertEquals(0.0, h.otpe.kComCh[i], 0.0)
	}

	@Test
	fun test9_BgRefCapped6x6FusionAndClearBackgroundStateExactRevert() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 60.0 }, h.uChTrue)
		val uBefore = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		val meBefore = h.otpe.getEdgeMinEig(4)

		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult()
		bgRes.valid = true
		bgRes.solveSeq = 1L
		bgRes.mountEpoch = h.otpe.currentMountEpoch
		bgRes.windowEndTSec = 120.0
		bgRes.slipCleanBg[4] = true
		bgRes.minEigBg[4] = 80.0
		for (i in 0 until 6) bgRes.uBg[4][i] = uBefore[i]
		bgRes.uBg[4][4] += 0.030
		for (i in 0 until 6) bgRes.gBg[4][i * 6 + i] = if (i == 4) 1200.0 else 80.0

		assertTrue(h.otpe.applyBackgroundStrapEstimate(bgRes))
		val uFused = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		val shiftY = uFused[4] - uBefore[4]
		assertTrue(shiftY > 0.002 && shiftY < 0.015, "Capped BgRef fusion must pull < 50%: ${shiftY * 100.0} cm")

		h.otpe.clearBackgroundState()
		val uRev = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		for (i in 0 until 6) assertEquals(uBefore[i], uRev[i], 1e-12)
		assertEquals(meBefore, h.otpe.getEdgeMinEig(4), 1e-12)
	}

	@Test
	fun test10_M4aTwoWindowDisjointReanchorE0ToE5Only() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 60.0 }, h.uChTrue)
		val u4Orig = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		val u8Orig = DoubleArray(6).also { h.otpe.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, it) }

		fun winRes(seq: Long, tEndS: Double): BackgroundReferenceEstimator.BackgroundReferenceResult {
			val r = BackgroundReferenceEstimator.BackgroundReferenceResult()
			r.valid = true
			r.solveSeq = seq
			r.mountEpoch = h.otpe.currentMountEpoch
			r.windowEndTSec = tEndS
			r.windowStrapClean[4] = true
			r.windowStrapClean[IkDefaults.EDGE_HIP_CHEST_DIRECT] = true
			for (i in 0 until 6) {
				r.uWinBg[4 * 6 + i] = u4Orig[i]
				r.uWinBg[IkDefaults.EDGE_HIP_CHEST_DIRECT * 6 + i] = u8Orig[i]
			}
			r.uWinBg[4 * 6 + 4] += 0.070
			r.uWinBg[IkDefaults.EDGE_HIP_CHEST_DIRECT * 6 + 4] += 0.070
			return r
		}

		h.otpe.applyBackgroundStrapEstimate(winRes(1L, 100.0))
		assertEquals(0, h.otpe.m4aReanchorCount)
		h.otpe.applyBackgroundStrapEstimate(winRes(2L, 250.0))
		assertEquals(0, h.otpe.m4aReanchorCount)
		h.otpe.applyBackgroundStrapEstimate(winRes(3L, 410.0))
		assertEquals(1, h.otpe.m4aReanchorCount)
		assertEquals(1 shl 4, h.otpe.consumePendingBgPriorReanchorMask())
		assertEquals(0, h.otpe.consumePendingBgPriorReanchorMask())
		val u4New = DoubleArray(6).also { h.otpe.copyEdgeU(4, it) }
		val u8New = DoubleArray(6).also { h.otpe.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, it) }
		assertTrue(abs(u4New[4] - (u4Orig[4] + 0.070)) < 0.015)
		assertEquals(u8Orig[4], u8New[4], 1e-12)
	}

	@Test
	fun test11_SeedConvergedStrapsForReplayAndZeroBytesPerTickHotPath() {
		val h = OtpeHarness()
		h.otpe.seedConvergedStrapsForReplay(h.uTrue, DoubleArray(9) { 55.0 }, h.uChTrue)
		assertTrue(h.otpe.isLockedGreen())
		val snapBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
		assertTrue((h.otpe.copyOnlineStrapSnapshot(snapBuf) and 0x3F) == 0x3F)
		for (i in 0 until 3) assertEquals(h.uChTrue[i], h.otpe.uChHat[i], 1e-12)

		h.sample(1.0)
		val dt = 0.005
		for (i in 0 until 5000) {
			h.bus.stepDirect(dt, h.aWorld, h.rAdj, h.pHmd, h.qHmd)
			h.ps.updateDirect(dt, h.pHmd[0], h.pHmd[1], h.pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, h.rAdj, true, h.bus)
			h.otpe.stepFromBus(h.bus, h.ps, dt, enforceLiveGuard = true)
		}
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported && tmx.isThreadAllocatedMemoryEnabled) {
			val tid = Thread.currentThread().id
			repeat(8) { tmx.getThreadAllocatedBytes(tid) }
			var minNetBytes = Long.MAX_VALUE
			repeat(3) {
				val b0 = tmx.getThreadAllocatedBytes(tid)
				val callOverhead = max(0L, tmx.getThreadAllocatedBytes(tid) - b0)
				val before = tmx.getThreadAllocatedBytes(tid)
				for (i in 0 until 2000) {
					h.bus.stepDirect(dt, h.aWorld, h.rAdj, h.pHmd, h.qHmd)
					h.ps.updateDirect(dt, h.pHmd[0], h.pHmd[1], h.pHmd[2], true, 0.0, 0.0, 0.0, 1.0, true, h.rAdj, true, h.bus)
					h.otpe.stepFromBus(h.bus, h.ps, dt, enforceLiveGuard = true)
				}
				val netBytes = max(0L, (tmx.getThreadAllocatedBytes(tid) - before) - callOverhead)
				if (netBytes < minNetBytes) minNetBytes = netBytes
			}
			assertEquals(0L, minNetBytes, "Hot 200 Hz bus+posture+OTPE tick must allocate 0 B/tick (got min $minNetBytes B / 2000 ticks)")
		}
	}
}

package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tier-1 unit tests for Option B live physics fixes (1-to-1 Kotlin port of SHARK @ 7be0b84):
 *
 * Invariants verified:
 * 1. Fix 1 (Polarity verify-instead-of-wipe & EB_VER strapAllGreen decoupling):
 *    - Two-event polarity transition (`preservePrior = true`: Stage-1 quarantine + Stage-2 confirm)
 *      preserves clean warm/verified strap priors into `edgeGreen = true`, `edgeVerifying = true`,
 *      `edgeVerifiedLock = false`, clears corrupted `gram`/`rhs`/`edgeWeightedDt`/`bgLast*`,
 *      withholds unverified edges from `copyOnlineStrapSnapshot` locked mask, and sets
 *      `isTorsoLegAllGreen() == false` while keeping `isAllGreen() == true` and `nGreenEdges() == 5`.
 *    - Default `preservePrior = false` (swap callers) still hard-wipes touched edges to `uNominal`.
 *    - Cold unverified edges are still hard-wiped even when `preservePrior = true`.
 * 2. Fix 1 (Shifted-strap rejection + poke-guarded bout-seed re-learn):
 *    - A 10 cm pre-confirm shifted strap is rejected by `edgeVerifying` in `< 6.0 s`, bout-seeded
 *      cleanly (`edgeWeightedDt > 0`, `!edgeGreen`, `coldYawAlignActive`, immediate error < 50% of
 *      nominal error), and re-learns to `< 3.5 cm`.
 *    - A high-residual non-rigid poke bout (`rrBu > VERIFY_MAX_REL_RMS`) is rejected from seeding
 *      (`gram`/`rhs`/`edgeWeightedDt == 0.0`).
 * 3. Fix 2 (Smooth BgRef strap-confidence fusion in `AutoHeadingRecovery.solveBgFusionStep`):
 *    - `BG_STRAP_ME_LO == 3.0`, exact zero activation at `nodeMe <= 3.0`, monotonic ramp across
 *      `4.0 / 7.5 / 12.0` with SPD symmetric `bgLsMasked` congruence scaling (`sqrt(w_i) * sqrt(w_j)`).
 *    - Parent-child shin coupling uses `min(effMe[2], effMe[4])` / `min(effMe[3], effMe[5])`.
 *    - `OBS_BRIDGED` is withheld while `wStrap < 1.0` and allowed once `nodeMe >= 12.0`.
 *    - `< 0.15 deg` zero-guard holds `curBg` when `wStrap < 1.0` and clamps to `+-0.15 deg` at `1.0`.
 *    - Quiet-stand (`svfBandOk = false`) holds strictly `0.000 deg` delta.
 *
 * Tier: Tier 1 (parallel-safe, zero shared mutable state, zero background worker threads).
 * Headroom budget: 1 core, < 64 MB RAM.
 */
class OptionBSmoothBgAndPolarityVerifyTest {

	private fun makeSeeded6tOtpe(): OnlineTrackerPositionEstimator {
		val otpe = OnlineTrackerPositionEstimator()
		otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		val warmMap = LinkedHashMap<String, DoubleArray>()
		for (e in intArrayOf(2, 3, 4, 5, IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
			val u = DoubleArray(6)
			otpe.copyNominalUForTest(e, u)
			when (e) {
				IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
					u[0] = 0.02
					u[1] = 0.08
					u[2] = 0.06
					u[3] = -0.01
					u[4] = -0.10
					u[5] = 0.05
				}

				2 -> {
					u[0] = -0.08
					u[1] = -0.02
					u[2] = 0.05
					u[3] = 0.02
					u[4] = 0.14
					u[5] = 0.06
				}

				3 -> {
					u[0] = 0.08
					u[1] = -0.02
					u[2] = 0.05
					u[3] = -0.02
					u[4] = 0.14
					u[5] = 0.06
				}
			}
			warmMap[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = u
		}
		assertEquals(5, otpe.loadWarmStartDoubleArrays(warmMap))
		val gam = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { 0.90 }
		val keep = BooleanArray(IkDefaults.TOTAL_EDGE_SLOTS) { true }
		val verified6tMask = (1 shl 2) or (1 shl 3) or (1 shl 4) or (1 shl 5) or (1 shl IkDefaults.EDGE_HIP_CHEST_DIRECT)
		otpe.mergeWarmStartPerEdgeGuarded(
			savedOffsets = warmMap,
			strapGamma = gam,
			skeleton = null,
			allowKeepMask = keep,
			verifiedMask = verified6tMask,
			shiftedMask = 0,
		)
		otpe.onMountingOrFullReset(null)
		return otpe
	}

	private fun rotMat(ax: Double, ay: Double, az: Double): DoubleArray {
		val ang = sqrt(ax * ax + ay * ay + az * az)
		if (ang < 1e-12) {
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
		}
		val ux = ax / ang
		val uy = ay / ang
		val uz = az / ang
		val c = cos(ang)
		val s = sin(ang)
		val t = 1.0 - c
		return doubleArrayOf(
			t * ux * ux + c,
			t * ux * uy - s * uz,
			t * ux * uz + s * uy,
			t * ux * uy + s * uz,
			t * uy * uy + c,
			t * uy * uz - s * ux,
			t * ux * uz - s * uy,
			t * uy * uz + s * ux,
			t * uz * uz + c,
		)
	}

	private fun normDiff3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int): Double {
		val dx = a[aOff] - b[bOff]
		val dy = a[aOff + 1] - b[bOff + 1]
		val dz = a[aOff + 2] - b[bOff + 2]
		return sqrt(dx * dx + dy * dy + dz * dz)
	}

	@Test
	fun testFix1PolarityTwoEventPreservePriorAndSwapHardWipe() {
		val otpe = makeSeeded6tOtpe()
		val touched = intArrayOf(IkDefaults.EDGE_HIP_CHEST_DIRECT, 2, 3)
		val origU = touched.associateWith { e -> DoubleArray(6).also { otpe.copyEdgeU(e, it) } }

		assertTrue(otpe.isTorsoLegAllGreen(), "Verified locked 6T must start with isTorsoLegAllGreen() == true")
		assertTrue(otpe.isAllGreen())
		assertEquals(5, otpe.nGreenEdges())

		for (e in touched) {
			otpe.seedDirtyEdgeAccumForTest(e, gramVal = 123.0, rhsVal = -45.0, wdtVal = 7.5, bgDirty = true)
		}

		// Event A: Stage-1 quarantine on HIP (slot 0) with preservePrior = true
		otpe.resetEdgesTouchingSlot(0, preservePrior = true)
		val snapBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
		val lmask = otpe.copyOnlineStrapSnapshot(snapBuf)
		for (e in touched) {
			val uNow = DoubleArray(6).also { otpe.copyEdgeU(e, it) }
			val uExp = origU.getValue(e)
			assertTrue(otpe.isEdgeGreen(e), "Edge $e must keep edgeGreen=true on polarity quarantine")
			assertTrue(otpe.isEdgeVerifying(e), "Edge $e must enter edgeVerifying=true on polarity quarantine")
			assertFalse(otpe.isEdgeVerifiedLockForTest(e), "Edge $e must clear edgeVerifiedLock on polarity quarantine")
			for (i in 0 until 6) {
				assertEquals(uExp[i], uNow[i], 1e-12, "Edge $e uHat[$i] must be preserved")
			}
			assertEquals(0.0, otpe.getEdgeGramMaxAbsForTest(e), 1e-12, "Edge $e gram must be cleared")
			assertEquals(0.0, otpe.getEdgeRhsMaxAbsForTest(e), 1e-12, "Edge $e rhs must be cleared")
			assertEquals(0.0, otpe.getEdgeWeightedDtForTest(e), 1e-12, "Edge $e edgeWeightedDt must be cleared")
			assertFalse(otpe.getBgLastHasRhsForTest(e), "Edge $e bgLastHasRhs must be cleared")
			assertEquals(0, lmask and (1 shl e), "Edge $e must be withheld from locked online strap snapshot while verifying")
		}

		// Unverified edgeVerifying edges MUST make isTorsoLegAllGreen() == false while isAllGreen()/nGreenEdges() stay intact
		assertFalse(otpe.isTorsoLegAllGreen(), "Unverified edgeVerifying edges must return false from isTorsoLegAllGreen()")
		assertTrue(otpe.isAllGreen(), "isAllGreen() snapshot invariant must remain true")
		assertEquals(5, otpe.nGreenEdges(), "nGreenEdges() snapshot invariant must remain 5")

		// Event B: Stage-2 confirm on HIP (slot 0) 4 s later with preservePrior = true
		otpe.resetEdgesTouchingSlot(0, preservePrior = true)
		for (e in touched) {
			val uNow = DoubleArray(6).also { otpe.copyEdgeU(e, it) }
			val uExp = origU.getValue(e)
			assertTrue(otpe.isEdgeGreen(e), "Edge $e must stay edgeGreen=true on Stage-2 confirm")
			assertTrue(otpe.isEdgeVerifying(e), "Edge $e must stay edgeVerifying=true on Stage-2 confirm")
			assertFalse(otpe.isEdgeVerifiedLockForTest(e), "Edge $e must stay edgeVerifiedLock=false on Stage-2 confirm")
			for (i in 0 until 6) {
				assertEquals(uExp[i], uNow[i], 1e-12, "Edge $e uHat[$i] must survive two-event preservePrior")
			}
		}
		assertFalse(otpe.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain false while verifying")

		// Swap-only default preservePrior = false MUST hard-wipe touched edges to nominal
		otpe.resetEdgesTouchingSlot(0)
		for (e in touched) {
			val uNow = DoubleArray(6).also { otpe.copyEdgeU(e, it) }
			val uNom = DoubleArray(6).also { otpe.copyNominalUForTest(e, it) }
			assertFalse(otpe.isEdgeGreen(e), "Default preservePrior=false must wipe edgeGreen on edge $e")
			assertFalse(otpe.isEdgeVerifying(e), "Default preservePrior=false must wipe edgeVerifying on edge $e")
			assertFalse(otpe.isEdgeWarmTrusted(e), "Default preservePrior=false must wipe edgeWarmTrusted on edge $e")
			for (i in 0 until 6) {
				assertEquals(uNom[i], uNow[i], 1e-12, "Default preservePrior=false must restore uNominal[$i] on edge $e")
			}
		}
		assertFalse(otpe.isTorsoLegAllGreen())
	}

	@Test
	fun testFix1ColdUnverifiedEdgeStillHardWipedWithPreservePrior() {
		val otpe = OnlineTrackerPositionEstimator()
		otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		otpe.seedDirtyEdgeAccumForTest(2, gramVal = 50.0, rhsVal = 12.0, wdtVal = 4.0, bgDirty = true)
		assertFalse(otpe.isEdgeGreen(2))
		assertFalse(otpe.isEdgeWarmTrusted(2))

		otpe.resetEdgesTouchingSlot(0, preservePrior = true)

		assertFalse(otpe.isEdgeGreen(2), "Cold unverified edge must NOT become GREEN under preservePrior=true")
		assertFalse(otpe.isEdgeVerifying(2), "Cold unverified edge must NOT enter edgeVerifying under preservePrior=true")
		assertEquals(0.0, otpe.getEdgeGramMaxAbsForTest(2), 1e-12)
		assertEquals(0.0, otpe.getEdgeRhsMaxAbsForTest(2), 1e-12)
		assertEquals(0.0, otpe.getEdgeWeightedDtForTest(2), 1e-12)
		val uNow = DoubleArray(6).also { otpe.copyEdgeU(2, it) }
		val uNom = DoubleArray(6).also { otpe.copyNominalUForTest(2, it) }
		for (i in 0 until 6) {
			assertEquals(uNom[i], uNow[i], 1e-12)
		}
	}

	@Test
	fun testFix1ShiftedStrap10cmRejectedBoutSeededRelearnedAndPokeRejected() {
		val otpe = makeSeeded6tOtpe()
		otpe.resetEdgesTouchingSlot(0, preservePrior = true)
		otpe.resetEdgesTouchingSlot(0, preservePrior = true)
		assertTrue(otpe.isEdgeVerifying(2))
		assertTrue(otpe.isEdgeWarmTrusted(2))

		val uTrue = DoubleArray(6).also { otpe.copyEdgeU(2, it) }
		uTrue[3] += 0.08
		uTrue[5] += 0.06 // 10.0 cm physical shift on child thigh strap

		val dt = 0.005
		val nSteps = 2000
		val rP = Array(nSteps + 2) { idx ->
			val t = idx * dt
			rotMat(
				0.18 * sin(2.0 * PI * 1.1 * t),
				0.22 * sin(2.0 * PI * 1.5 * t + 0.5),
				0.16 * sin(2.0 * PI * 1.9 * t + 1.1),
			)
		}
		val rC = Array(nSteps + 2) { idx ->
			val t = idx * dt
			rotMat(
				0.30 * sin(2.0 * PI * 1.4 * t + 0.3),
				0.26 * sin(2.0 * PI * 1.8 * t + 1.2),
				0.28 * sin(2.0 * PI * 2.1 * t + 2.0),
			)
		}

		val r81 = DoubleArray(81)
		val a27 = DoubleArray(27)
		val pHmd = doubleArrayOf(0.0, 1.60, 0.0)
		val uNow = DoubleArray(6)
		var rejectedAtS: Double? = null
		var immediateErrCm: Double? = null

		for (i in 1..nSteps) {
			val t = i * dt
			val aj0 = 1.5 * sin(2.0 * PI * 1.3 * t)
			val aj1 = 0.4 * sin(2.0 * PI * 1.0 * t)
			val aj2 = 1.5 * cos(2.0 * PI * 1.6 * t)
			val invDt2 = 1.0 / (dt * dt)

			val rpPrev = rP[i - 1]
			val rpCur = rP[i]
			val rpNext = rP[i + 1]
			val rcPrev = rC[i - 1]
			val rcCur = rC[i]
			val rcNext = rC[i + 1]

			var ap0 = aj0
			var ap1 = aj1
			var ap2 = aj2
			var ac0 = aj0
			var ac1 = aj1
			var ac2 = aj2
			for (col in 0 until 3) {
				val ddp0 = (rpNext[col] - 2.0 * rpCur[col] + rpPrev[col]) * invDt2
				val ddp1 = (rpNext[3 + col] - 2.0 * rpCur[3 + col] + rpPrev[3 + col]) * invDt2
				val ddp2 = (rpNext[6 + col] - 2.0 * rpCur[6 + col] + rpPrev[6 + col]) * invDt2
				ap0 -= ddp0 * uTrue[col]
				ap1 -= ddp1 * uTrue[col]
				ap2 -= ddp2 * uTrue[col]

				val ddc0 = (rcNext[col] - 2.0 * rcCur[col] + rcPrev[col]) * invDt2
				val ddc1 = (rcNext[3 + col] - 2.0 * rcCur[3 + col] + rcPrev[3 + col]) * invDt2
				val ddc2 = (rcNext[6 + col] - 2.0 * rcCur[6 + col] + rcPrev[6 + col]) * invDt2
				ac0 -= ddc0 * uTrue[3 + col]
				ac1 -= ddc1 * uTrue[3 + col]
				ac2 -= ddc2 * uTrue[3 + col]
			}

			r81.fill(0.0)
			for (s in 0 until 9) {
				r81[s * 9 + 0] = 1.0
				r81[s * 9 + 4] = 1.0
				r81[s * 9 + 8] = 1.0
			}
			System.arraycopy(rpCur, 0, r81, 0, 9)
			System.arraycopy(rpCur, 0, r81, 9, 9)
			System.arraycopy(rcCur, 0, r81, 27, 9)

			a27.fill(0.0)
			a27[0] = ap0
			a27[1] = ap1
			a27[2] = ap2
			a27[3] = ap0
			a27[4] = ap1
			a27[5] = ap2
			a27[9] = ac0
			a27[10] = ac1
			a27[11] = ac2

			otpe.stepDirect(dt, a27, r81, pHmd)
			if (rejectedAtS == null && !otpe.isEdgeVerifying(2)) {
				rejectedAtS = i * dt
				assertFalse(otpe.isEdgeGreen(2), "Rejected shifted edge must clear edgeGreen")
				assertFalse(otpe.isEdgeWarmTrusted(2), "Rejected shifted edge must clear edgeWarmTrusted")
				assertTrue(otpe.isColdYawAlignActiveForTest(2), "Rejected shifted edge must enable coldYawAlignActive")
				assertTrue(otpe.getEdgeWeightedDtForTest(2) > 0.0, "Clean rigid-body rejection bout must seed edgeWeightedDt > 0")
				otpe.copyEdgeU(2, uNow)
				immediateErrCm = normDiff3(uNow, 3, uTrue, 3) * 100.0
			}
		}

		val uNom = DoubleArray(6).also { otpe.copyNominalUForTest(2, it) }
		val nomErrCm = normDiff3(uNom, 3, uTrue, 3) * 100.0
		assertNotNull(rejectedAtS, "10 cm shift must be rejected by edgeVerifying")
		assertTrue(rejectedAtS!! < 6.0, "10 cm shift must be rejected in < 6.0 s, got ${rejectedAtS}s")
		assertNotNull(immediateErrCm)
		assertTrue(
			immediateErrCm!! < 0.5 * nomErrCm,
			"Bout-seed must cut immediate error >2x vs uNominal ($immediateErrCm cm vs $nomErrCm cm)",
		)
		otpe.copyEdgeU(2, uNow)
		val finalErrM = normDiff3(uNow, 3, uTrue, 3)
		assertTrue(finalErrM < 0.035, "Re-learned shifted strap error must be < 3.5 cm, got ${finalErrM * 100.0} cm")

		// Non-rigid high-residual poke bout (rrBu > VERIFY_MAX_REL_RMS) MUST NOT seed gram/rhs/edgeWeightedDt
		val pokeOtpe = makeSeeded6tOtpe()
		pokeOtpe.seedDirtyEdgeAccumForTest(2, gramVal = 99.0, rhsVal = 99.0, wdtVal = 5.0, bgDirty = false)
		val b0 = DoubleArray(16)
		val b1 = DoubleArray(16)
		for (d in 0 until 4) {
			b0[d * 4 + d] = if (d == 0) 500.0 else 30.0
			b1[d * 4 + d] = if (d == 0) 500.0 else 30.0
		}
		val rrPoke = pokeOtpe.evalBoutInnovationForTest(2, 1.0, b0, b1)
		assertTrue(rrPoke.isFinite() && rrPoke > 0.8, "Expected high-residual poke bout rr > 0.8, got $rrPoke")
		assertEquals(0.0, pokeOtpe.getEdgeGramMaxAbsForTest(2), 1e-12, "High-residual poke bout must zero gram")
		assertEquals(0.0, pokeOtpe.getEdgeRhsMaxAbsForTest(2), 1e-12, "High-residual poke bout must zero rhs")
		assertEquals(0.0, pokeOtpe.getEdgeWeightedDtForTest(2), 1e-12, "High-residual poke bout must zero edgeWeightedDt")
	}

	@Test
	fun testFix2SmoothBgRefStrapConfidenceFusionSpdParentChildZeroGuardAndQuietHold() {
		assertEquals(3.0, AutoHeadingRecovery.BG_STRAP_ME_LO, 1e-12)
		assertEquals(12.0, BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, 1e-12)

		fun buildBgRes(
			minEigArr: DoubleArray,
			obsArr: IntArray,
			psiValDeg: DoubleArray = doubleArrayOf(15.0, 0.0, 15.0, 12.0, 12.0, 10.0, 10.0, 0.0, 0.0),
			diagPrec: Double = 100.0,
			seq: Long = 1L,
		): BackgroundReferenceEstimator.BackgroundReferenceResult {
			val r = BackgroundReferenceEstimator.BackgroundReferenceResult()
			r.valid = true
			r.solveSeq = seq
			r.rc = 0
			r.tPubSec = 10.0
			r.tSolveSec = 10.0
			r.topologyMode6T = true
			for (i in 0 until 9) {
				r.psiBgDeg[i] = psiValDeg[i]
				r.sigmaBgDeg[i] = 2.0
				r.obsState[i] = obsArr[i]
				r.minEigBg[i] = minEigArr[i]
				if (i < 7 && i != 1) {
					r.lsPub9x9[i * 9 + i] = diagPrec
				}
			}
			r.lsPub9x9[0 * 9 + 3] = -25.0
			r.lsPub9x9[3 * 9 + 0] = -25.0
			r.lsPub9x9[3 * 9 + 5] = -25.0
			r.lsPub9x9[5 * 9 + 3] = -25.0
			return r
		}

		data class BgRunRes(
			val active: Boolean,
			val anchored: BooleanArray,
			val target: DoubleArray,
			val lsMasked: DoubleArray,
			val bgDelta: DoubleArray,
		)

		fun runSingle(
			minEigArr: DoubleArray,
			obsArr: IntArray,
			svfBandOk: Boolean = true,
			psiValDeg: DoubleArray = doubleArrayOf(15.0, 0.0, 15.0, 12.0, 12.0, 10.0, 10.0, 0.0, 0.0),
			diagPrec: Double = 100.0,
			initAppliedDeg: DoubleArray? = null,
		): BgRunRes {
			val otpe = OnlineTrackerPositionEstimator()
			otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			val ah = AutoHeadingRecovery(otpe)
			try {
				ah.setEnabledState(true)
				ah.setPausedForTrackingState(false)
				ah.setActiveTopologyForTest(waist = false, leftArm = false, rightArm = false)
				ah.setCouplingForBgTest(
					svfBandOk = svfBandOk,
					pausedPosture = false,
					svfNodeInfo9 = DoubleArray(9) { 0.0 },
					uprightFrac = 1.0,
					seated = false,
				)
				if (initAppliedDeg != null) {
					ah.setAppliedYawDegForTest(initAppliedDeg)
				}
				val bgRes = buildBgRes(minEigArr, obsArr, psiValDeg, diagPrec)
				val active = ah.stepBackgroundHeadingFusion(bgRes, nowSec = 10.0, dtS = 0.05)
				return BgRunRes(
					active = active,
					anchored = ah.getBgAnchoredCopyForTest(),
					target = ah.getBgDeltaTargetDegCopyForTest(),
					lsMasked = ah.getBgLsMaskedCopyForTest(),
					bgDelta = ah.getBgDeltaDegCopyForTest(),
				)
			} finally {
				ah.stopWorker()
			}
		}

		val obsAll = intArrayOf(
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_OBSERVED,
			BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
			BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
		)

		// 1. At or below BG_STRAP_ME_LO (3.0) -> exact zero activation
		val resLo = runSingle(DoubleArray(9) { AutoHeadingRecovery.BG_STRAP_ME_LO }, obsAll)
		assertFalse(resLo.active, "nodeMe <= BG_STRAP_ME_LO must not activate BgRef body fusion")
		for (k in 0 until 9) {
			assertFalse(resLo.anchored[k], "Slot $k must not anchor at nodeMe == BG_STRAP_ME_LO")
		}

		// 2. Monotonic ramp across 4.0 / 7.5 / 12.0 with SPD symmetric bgLsMasked
		var prevTgt3 = -1.0
		val rampLevels = doubleArrayOf(4.0, 7.5, 12.0)
		val eigsScratch = DoubleArray(9)
		val jacWork = DoubleArray(81)
		for (lvl in rampLevels) {
			val res = runSingle(DoubleArray(9) { lvl }, obsAll)
			assertTrue(res.active, "Fusion must activate at nodeMe = $lvl")
			assertTrue(res.anchored[3] && res.anchored[5], "Left thigh & shin must anchor at nodeMe = $lvl")
			val lsm = res.lsMasked
			for (i in 0 until 9) {
				for (j in 0 until 9) {
					assertEquals(lsm[i * 9 + j], lsm[j * 9 + i], 1e-12, "bgLsMasked must be symmetric at nodeMe=$lvl")
				}
			}
			val okEig = IkMath.cyclicJacobiSymmetric(9, lsm, 0, eigsScratch, jacWork, null, ascending = true, maxSweeps = 30)
			assertTrue(okEig, "Jacobi eigensolve must succeed")
			assertTrue(eigsScratch[0] >= -1e-10, "bgLsMasked must be PSD/SPD (minEig=${eigsScratch[0]} at nodeMe=$lvl)")
			assertTrue(res.target[3] > prevTgt3 + 1e-6, "Target must ramp monotonically across 4.0/7.5/12.0 ($prevTgt3 -> ${res.target[3]})")
			prevTgt3 = res.target[3]
		}

		// 3. Parent-child shin coupling: E2 <= 3.0 must block L_TH (3) AND L_SH (5) even when E4 = 50.0
		val mePc = DoubleArray(9) { 50.0 }
		mePc[2] = AutoHeadingRecovery.BG_STRAP_ME_LO - 0.5
		val resPc = runSingle(mePc, obsAll)
		assertTrue(resPc.active)
		assertFalse(resPc.anchored[3], "L_TH must stay unanchored when E2 < BG_STRAP_ME_LO")
		assertFalse(resPc.anchored[5], "L_SH must stay unanchored via min(E2, E4) when E2 < BG_STRAP_ME_LO")
		assertTrue(resPc.anchored[4] && resPc.anchored[6], "Right leg must remain anchored")

		// 4. OBS_BRIDGED withheld while wStrap < 1.0, allowed once nodeMe >= 12.0
		val obsBr = obsAll.copyOf()
		obsBr[3] = BackgroundReferenceEstimator.OBS_BRIDGED
		val resBrMid = runSingle(DoubleArray(9) { 7.5 }, obsBr)
		assertFalse(resBrMid.anchored[3], "OBS_BRIDGED must be withheld when wStrap < 1.0")
		val resBrHi = runSingle(DoubleArray(9) { 12.0 }, obsBr)
		assertTrue(resBrHi.anchored[3], "OBS_BRIDGED must be allowed once wStrap >= 1.0")

		// 5. < 0.15 deg zero-guard: holds curBg when wStrap < 1.0, clamps to +-0.15 deg when wStrap == 1.0
		val initApp = DoubleArray(9)
		initApp[3] = 5.0
		val zeroPsi = DoubleArray(9) { 0.0 }
		val resGuardMid = runSingle(
			minEigArr = DoubleArray(9) { 7.5 },
			obsArr = obsAll,
			psiValDeg = zeroPsi,
			diagPrec = 5000.0,
			initAppliedDeg = initApp,
		)
		assertEquals(0.0, resGuardMid.target[3], 1e-9, "< 0.15 deg zero-guard must hold curBg=0.0 while wStrap < 1.0")

		val resGuardHi = runSingle(
			minEigArr = DoubleArray(9) { 12.0 },
			obsArr = obsAll,
			psiValDeg = zeroPsi,
			diagPrec = 5000.0,
			initAppliedDeg = initApp,
		)
		assertEquals(-4.85, resGuardHi.target[3], 1e-6, "< 0.15 deg zero-guard must clamp fused target to +0.15 deg at wStrap == 1.0")

		// 6. Quiet-stand hold (svfBandOk = false): strictly 0.000 deg delta
		val resQuiet = runSingle(
			minEigArr = DoubleArray(9) { 12.0 },
			obsArr = obsAll,
			svfBandOk = false,
		)
		assertFalse(resQuiet.active, "Quiet stand (svfBandOk=false) must hold BgRef body fusion")
		for (k in 0 until 9) {
			assertEquals(0.0, abs(resQuiet.bgDelta[k]), 1e-12, "Quiet stand must hold 0.000 deg delta on slot $k")
		}
	}
}

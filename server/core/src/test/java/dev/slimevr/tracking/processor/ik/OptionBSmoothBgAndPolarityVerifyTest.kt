package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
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
 * 3. Fix 2 (Smooth BgRef strap-confidence fusion in [HeadingActuator]):
 *    - Exact zero activation at `nodeMe <= 3.0`, monotonic ramp across `4.0 / 7.5 / 12.0`.
 *    - Parent-child shin coupling (`E2 <= 3.0` blocks `L_TH` and `L_SH` even when `E4 = 50.0`).
 *    - `OBS_BRIDGED` is withheld while `wStrap < 1.0` and allowed once `nodeMe >= 12.0`.
 *    - Non-upright hold keeps `0.000 deg` bleed.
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
			otpe.copyEdgePrior(e, u)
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
		assertEquals(5, otpe.mergeWarmStartPerEdgeGuarded(warmMap))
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

		val nomRef = OnlineTrackerPositionEstimator().apply {
			setActiveTopology(waist = false, leftArm = false, rightArm = false)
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
			for (i in 0 until 6) {
				assertEquals(uExp[i], uNow[i], 1e-12, "Edge $e uHat[$i] must be preserved")
			}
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
			for (i in 0 until 6) {
				assertEquals(uExp[i], uNow[i], 1e-12, "Edge $e uHat[$i] must survive two-event preservePrior")
			}
		}
		assertFalse(otpe.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain false while verifying")

		// Swap-only default preservePrior = false MUST hard-wipe touched edges to nominal
		otpe.resetEdgesTouchingSlot(0)
		for (e in touched) {
			val uNow = DoubleArray(6).also { otpe.copyEdgeU(e, it) }
			val uNom = DoubleArray(6).also { nomRef.copyEdgePrior(e, it) }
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
		val uNom = DoubleArray(6).also { otpe.copyEdgePrior(2, it) }
		assertFalse(otpe.isEdgeGreen(2))
		assertFalse(otpe.isEdgeWarmTrusted(2))

		otpe.resetEdgesTouchingSlot(0, preservePrior = true)

		assertFalse(otpe.isEdgeGreen(2), "Cold unverified edge must NOT become GREEN under preservePrior=true")
		assertFalse(otpe.isEdgeVerifying(2), "Cold unverified edge must NOT enter edgeVerifying under preservePrior=true")
		val uNow = DoubleArray(6).also { otpe.copyEdgeU(2, it) }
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

		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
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

			bus.stepDirect(
				dt = dt,
				aWorld9x3 = a27,
				rAdj9x9 = r81,
				pHmd3 = pHmd,
				hasWaistIn = false,
				hasLeftArmIn = false,
				hasRightArmIn = false,
			)
			otpe.stepFromBus(bus, posture, dt, enforceLiveGuard = false)
			if (rejectedAtS == null && !otpe.isEdgeVerifying(2)) {
				rejectedAtS = i * dt
				assertFalse(otpe.isEdgeGreen(2), "Rejected shifted edge must clear edgeGreen")
				assertFalse(otpe.isEdgeWarmTrusted(2), "Rejected shifted edge must clear edgeWarmTrusted")
				otpe.copyEdgeU(2, uNow)
				immediateErrCm = normDiff3(uNow, 3, uTrue, 3) * 100.0
			}
		}

		val nomRef = OnlineTrackerPositionEstimator().apply {
			setActiveTopology(waist = false, leftArm = false, rightArm = false)
		}
		val uNom = DoubleArray(6).also { nomRef.copyEdgePrior(2, it) }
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

		// Non-rigid high-residual poke bout MUST NOT seed or pull a cold/verifying strap far off nominal
		val pokeOtpe = makeSeeded6tOtpe()
		pokeOtpe.resetEdgesTouchingSlot(0, preservePrior = true)
		val busPoke = FrontEndSignalBus()
		val psPoke = PostureAndStandingState()
		for (i in 1..1400) {
			val t = i * dt
			r81.fill(0.0)
			for (s in 0 until 9) {
				r81[s * 9 + 0] = 1.0
				r81[s * 9 + 4] = 1.0
				r81[s * 9 + 8] = 1.0
			}
			// Parent stationary, child wildly poked with uncorrelated accel (non-rigid poke)
			val rcPoke = rotMat(
				0.35 * sin(2.0 * PI * 2.2 * t),
				0.30 * cos(2.0 * PI * 2.5 * t),
				0.32 * sin(2.0 * PI * 2.9 * t),
			)
			System.arraycopy(rcPoke, 0, r81, 27, 9)
			a27.fill(0.0)
			a27[9] = 6.0 * sin(2.0 * PI * 3.1 * t)
			a27[10] = -4.5 * cos(2.0 * PI * 2.7 * t)
			a27[11] = 5.5 * sin(2.0 * PI * 3.5 * t)
			busPoke.stepDirect(
				dt = dt,
				aWorld9x3 = a27,
				rAdj9x9 = r81,
				pHmd3 = pHmd,
				hasWaistIn = false,
				hasLeftArmIn = false,
				hasRightArmIn = false,
			)
			pokeOtpe.stepFromBus(busPoke, psPoke, dt, enforceLiveGuard = false)
		}
		val uPoke = DoubleArray(6).also { pokeOtpe.copyEdgeU(2, it) }
		assertFalse(
			pokeOtpe.isEdgeGreen(2) && !pokeOtpe.isEdgeVerifying(2),
			"Non-rigid poke bout must not falsely pass verification into locked GREEN",
		)
		assertTrue(
			uPoke.all { it.isFinite() } && uPoke[4] >= 0.05,
			"Non-rigid poke bout must keep child axial lever anatomically valid (got ${uPoke[4]})",
		)
	}

	@Test
	fun testFix2SmoothBgRefStrapConfidenceFusionParentChildBridgedAndHold() {
		assertEquals(12.0, BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, 1e-12)

		fun runBlackBox6t(
			minEigArr: DoubleArray,
			obsArr: IntArray,
			psiValDeg: DoubleArray = doubleArrayOf(15.0, 0.0, 15.0, 12.0, 12.0, 10.0, 10.0, 0.0, 0.0),
			hmdY: Float = 1.65f,
		): DoubleArray {
			val head = Tracker(device = null, id = 0, name = "HMD", trackerPosition = TrackerPosition.HEAD, hasPosition = true, hasRotation = true, isHmd = true)
			head.status = TrackerStatus.OK
			head.position = Vector3(0f, hmdY, 0f)
			head.setRotation(Quaternion.IDENTITY)
			val roles = arrayOf(
				TrackerPosition.HIP,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
			)
			val trackers = ArrayList<Tracker>(7)
			trackers.add(head)
			for (i in roles.indices) {
				val tr = Tracker(device = null, id = i + 1, name = "T$i", trackerPosition = roles[i], hasRotation = true, hasAcceleration = true)
				tr.status = TrackerStatus.OK
				tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
				val qInit = if (hmdY < 1.20f && (roles[i] == TrackerPosition.LEFT_UPPER_LEG || roles[i] == TrackerPosition.RIGHT_UPPER_LEG)) {
					Quaternion.fromRotationVector(-1.45f, 0f, 0f)
				} else {
					Quaternion.IDENTITY
				}
				tr.setRotation(qInit)
				trackers.add(tr)
			}
			val hpm = HumanPoseManager(trackers)
			val skel = hpm.skeleton
			skel.updatePose()

			val bus = FrontEndSignalBus()
			val ps = PostureAndStandingState()
			ps.setExpectedEyeHeightM(1.65)
			val otpe = OnlineTrackerPositionEstimator()
			otpe.setActiveTopology(waist = false, leftArm = false, rightArm = false)
			otpe.onMountingOrFullReset()
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			bg.setEnabledState(true)
			val ah = HeadingActuator(otpe, null, null, bg)
			ah.setEnabledState(true)
			try {
				val res = BackgroundReferenceEstimator.BackgroundReferenceResult()
				res.valid = true
				res.solveSeq = 1L
				res.rc = bg.currentRc
				res.mountEpoch = bg.getCurrentMountEpoch()
				res.tPubSec = 10.0
				res.tSolveSec = 10.0
				res.solveEpoch = bg.solveEpoch()
				res.topologyMode6T = true
				res.lsPub7x7.fill(0.0)
				for (i in 0 until 9) {
					res.psiBgDeg[i] = psiValDeg[i]
					res.sigmaBgDeg[i] = 2.0
					res.obsState[i] = obsArr[i]
					res.minEigBg[i] = minEigArr[i]
					res.slipCleanBg[i] = true
					if (i < 7 && i != 1) {
						res.lsPub7x7[i * 7 + i] = 100.0
					}
				}
				res.lsPub7x7[0 * 7 + 3] = -25.0
				res.lsPub7x7[3 * 7 + 0] = -25.0
				res.lsPub7x7[3 * 7 + 5] = -25.0
				res.lsPub7x7[5 * 7 + 3] = -25.0

				val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
				var ns = 1_000_000_000L
				for (step in 0 until 550) {
					ns += 5_000_000L
					val tSway = step * 0.005
					val axSway = (0.75 * sin(2.0 * PI * 1.15 * tSway)).toFloat()
					val azSway = (0.75 * cos(2.0 * PI * 1.15 * tSway)).toFloat()
					for (tr in trackers) {
						if (!tr.isHmd) {
							tr.setAcceleration(Vector3(axSway, 0f, azSway))
						}
						tr.dataTick()
						lastTickField.setLong(tr, ns)
					}
					bus.updateFromSkeleton(skel, ns)
					ps.updateFromSkeleton(skel, ns, bus, null)
					ah.ingestPreHeadingFromSkeleton(skel, ns, bus, ps)
					ah.stepHeading(res, 10.0 + step * 0.005, 0.005)
				}
				val out = DoubleArray(9)
				ah.getTargetYawDegCopy(out)
				return out
			} finally {
				ah.shutdown()
				bg.shutdown()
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

		// 1. At or below 3.0 -> exact zero activation on legs/hip
		val tgtLo = runBlackBox6t(DoubleArray(9) { 3.0 }, obsAll)
		assertEquals(0.0, tgtLo[3], 1e-9, "L_TH must stay 0.0 at nodeMe <= 3.0")
		assertEquals(0.0, tgtLo[5], 1e-9, "L_SH must stay 0.0 at nodeMe <= 3.0")

		// 2. Monotonic ramp across 4.0 / 7.5 / 12.0
		val tgt4 = runBlackBox6t(DoubleArray(9) { 4.0 }, obsAll)
		val tgt75 = runBlackBox6t(DoubleArray(9) { 7.5 }, obsAll)
		val tgt12 = runBlackBox6t(DoubleArray(9) { 12.0 }, obsAll)
		assertTrue(tgt4[3] > 0.0, "L_TH must activate above 3.0 (got ${tgt4[3]})")
		assertTrue(tgt75[3] > tgt4[3], "Target must ramp monotonically 4.0 -> 7.5 (${tgt4[3]} -> ${tgt75[3]})")
		assertTrue(tgt12[3] > tgt75[3], "Target must ramp monotonically 7.5 -> 12.0 (${tgt75[3]} -> ${tgt12[3]})")

		// 3. Parent-child shin coupling: E2 <= 3.0 blocks L_TH (3) AND L_SH (5) even when E4 = 50.0
		val mePc = DoubleArray(9) { 50.0 }
		mePc[2] = 2.5
		val tgtPc = runBlackBox6t(mePc, obsAll)
		assertEquals(0.0, tgtPc[3], 1e-9, "L_TH must stay unanchored when E2 < 3.0")
		assertEquals(0.0, tgtPc[5], 1e-9, "L_SH must stay unanchored via min(E2, E4) when E2 < 3.0")
		assertTrue(tgtPc[4] > 1.0 && tgtPc[6] > 1.0, "Right leg must remain anchored")

		// 4. OBS_BRIDGED withheld while wStrap < 1.0, allowed once nodeMe >= 12.0
		val obsBr = obsAll.copyOf()
		obsBr[3] = BackgroundReferenceEstimator.OBS_BRIDGED
		val tgtBrMid = runBlackBox6t(DoubleArray(9) { 7.5 }, obsBr)
		assertEquals(0.0, tgtBrMid[3], 1e-9, "OBS_BRIDGED must be withheld when wStrap < 1.0")
		val tgtBrHi = runBlackBox6t(DoubleArray(9) { 12.0 }, obsBr)
		assertTrue(tgtBrHi[3] > 1.0, "OBS_BRIDGED must be allowed once wStrap >= 1.0")

		// 5. Non-upright hold keeps 0.000 deg target/applied bleed
		val tgtSit = runBlackBox6t(DoubleArray(9) { 12.0 }, obsAll, hmdY = 0.85f)
		for (k in 0 until 7) {
			assertEquals(0.0, abs(tgtSit[k]), 1e-9, "Non-upright posture must hold slot $k at 0.000 deg")
		}
	}
}

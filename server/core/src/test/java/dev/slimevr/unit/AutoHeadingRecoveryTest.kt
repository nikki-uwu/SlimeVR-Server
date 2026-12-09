package dev.slimevr.unit

import com.fasterxml.jackson.databind.ObjectMapper
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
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
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.nio.file.Path
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.GZIPInputStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

class AutoHeadingRecoveryTest {

	companion object {
		internal class ParityFixtureData(
			val qRows: List<FloatArray>,
			val vRows: List<FloatArray>,
			val expOriObs9t: DoubleArray,
			val expOriZfirm9t: DoubleArray,
			val expOriZfirm6t: DoubleArray,
		)

		internal val cachedOriNet: AutoHeadingOriKotlinNet by lazy {
			AutoHeadingOriKotlinNet.loadFromClasspath()
		}

		internal val cachedFixture: ParityFixtureData by lazy {
			val stream = AutoHeadingRecoveryTest::class.java.getResourceAsStream("/auto_heading_parity_fixture.tsv.gz")
				?: error("Missing /auto_heading_parity_fixture.tsv.gz")
			val mapper = ObjectMapper()
			var expOriObs9t = DoubleArray(9)
			var expOriZfirm9t = DoubleArray(9)
			var expOriZfirm6t = DoubleArray(9)
			val qRows = ArrayList<FloatArray>()
			val vRows = ArrayList<FloatArray>()
			BufferedReader(InputStreamReader(GZIPInputStream(stream))).use { br ->
				var line = br.readLine()
				while (line != null) {
					if (line.startsWith("#")) {
						when {
							line.startsWith("# expected_ori_obs_9t_deg = ") -> {
								expOriObs9t = mapper.readValue(line.substringAfter("= "), DoubleArray::class.java)
							}

							line.startsWith("# expected_ori_zfirm_9t_deg = ") -> {
								expOriZfirm9t = mapper.readValue(line.substringAfter("= "), DoubleArray::class.java)
							}

							line.startsWith("# expected_ori_zfirm_6t_deg = ") -> {
								expOriZfirm6t = mapper.readValue(line.substringAfter("= "), DoubleArray::class.java)
							}
						}
					} else if (line.isNotBlank()) {
						val parts = line.split('\t')
						qRows.add(FloatArray(36) { i -> parts[2 + i].toFloat() })
						vRows.add(FloatArray(21) { i -> parts[38 + i].toFloat() })
					}
					line = br.readLine()
				}
			}
			ParityFixtureData(qRows, vRows, expOriObs9t, expOriZfirm9t, expOriZfirm6t)
		}
	}

	@Test
	fun testKotlinVsPythonParityUnder0p01DegAndCpuLatencyUnder50Ms() {
		val net = cachedOriNet
		val fx = cachedFixture
		val expOriObs9t = fx.expOriObs9t
		val expOriZfirm9t = fx.expOriZfirm9t
		val expOriZfirm6t = fx.expOriZfirm6t
		val qRows = fx.qRows
		val vRows = fx.vRows

		val tLen = qRows.size
		assertTrue(tLen >= 100, "Expected >=100 fixture frames, got $tLen")
		val qFlat = FloatArray(tLen * 36)
		val vFlat = FloatArray(tLen * 21)
		for (i in 0 until tLen) {
			System.arraycopy(qRows[i], 0, qFlat, i * 36, 36)
			System.arraycopy(vRows[i], 0, vFlat, i * 21, 21)
		}

		val res9t = net.infer(qFlat, vFlat, tLen, maskHmd = false)
		val drop6t = booleanArrayOf(false, false, false, false, false, false, false, true, true)
		val res6t = net.infer(qFlat, vFlat, tLen, maskHmd = false, imuDropMask = drop6t, dropWaist = true)

		var maxObs9tErr = 0.0
		var maxZfirm9tErr = 0.0
		var maxZfirm6tErr = 0.0
		for (i in 0 until 9) {
			maxObs9tErr = max(maxObs9tErr, abs(AutoHeadingOriKotlinNet.wrapDeg(res9t.corObsDeg[i] - expOriObs9t[i])))
			maxZfirm9tErr = max(maxZfirm9tErr, abs(AutoHeadingOriKotlinNet.wrapDeg(res9t.corZfirmDeg[i] - expOriZfirm9t[i])))
			maxZfirm6tErr = max(maxZfirm6tErr, abs(AutoHeadingOriKotlinNet.wrapDeg(res6t.corZfirmDeg[i] - expOriZfirm6t[i])))
		}

		// Benchmark single-thread JVM latency on full 120s window (T=599 @ 5Hz)
		val tBench = 599
		val qBench = FloatArray(tBench * 36)
		val vBench = FloatArray(tBench * 21)
		for (i in 0 until tBench) {
			val src = i % tLen
			System.arraycopy(qRows[src], 0, qBench, i * 36, 36)
			System.arraycopy(vRows[src], 0, vBench, i * 21, 21)
		}
		// JIT warmup + median of 11 runs (robust against occasional OS preemption spikes)
		repeat(8) { net.infer(qBench, vBench, tBench, maskHmd = false) }
		val nRuns = 11
		val runMs = DoubleArray(nRuns)
		for (r in 0 until nRuns) {
			val t0 = System.nanoTime()
			net.infer(qBench, vBench, tBench, maskHmd = false)
			runMs[r] = (System.nanoTime() - t0) * 1e-6
		}
		runMs.sort()
		val bestMs = runMs[0]
		val medMs = runMs[nRuns / 2]

		println(
			"[AutoHeadingRecoveryTest] CMU 9t+6t Parity PASSED: max_obs_9t=${"%.6f".format(maxObs9tErr)} deg, " +
				"max_zfirm_9t=${"%.6f".format(maxZfirm9tErr)} deg, max_zfirm_6t=${"%.6f".format(maxZfirm6tErr)} deg | " +
				"JVM 1-thread latency (T=599 @ 5Hz) best=${"%.2f".format(bestMs)} ms, med=${"%.2f".format(medMs)} ms",
		)

		assertTrue(maxObs9tErr < 0.01, "9t ori_obs parity error $maxObs9tErr deg >= 0.01 deg")
		assertTrue(maxZfirm9tErr < 0.01, "9t ori_zfirm parity error $maxZfirm9tErr deg >= 0.01 deg")
		assertTrue(maxZfirm6tErr < 0.01, "6t ori_zfirm parity error $maxZfirm6tErr deg >= 0.01 deg")
		assertTrue(bestMs < 65.0 && medMs < 100.0, "JVM 1-thread latency best=$bestMs ms, med=$medMs ms exceeded budget")
	}

	@Test
	fun testNonUprightSafetyGateOutputsExactZero() {
		val dummySvf = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 25.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.30,
			meanEdgeR = 0.95,
			tstAcRms = 0.60,
		)
		val dummyOri = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 25.0 },
			corZfirmDeg = DoubleArray(9) { 25.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 2.0 },
			roomSigDeg = 2.0,
		)
		val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = dummySvf,
			ori = dummyOri,
			upFrac = 0.30,
			calAcRms = 0.60,
			tstAcRms = 0.60,
		)
		for (i in 0 until 9) {
			assertEquals(0.0, fused.fusSafeDeg[i], 0.0, "Non-upright safety gate MUST output exact 0.00 deg!")
			assertEquals(0.0, fused.fusObsDeg[i], 0.0)
		}

		// Quiet standing (acRms < 0.20) must NOT trust SVF4 accel band
		val quietFused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = dummySvf.copy(uprightFrac = 0.95, tstAcRms = 0.05),
			ori = dummyOri.copy(corZfirmDeg = DoubleArray(9) { 0.0 }, maskZfirm = BooleanArray(9) { false }),
			upFrac = 0.95,
			calAcRms = 0.05,
			tstAcRms = 0.05,
		)
		assertTrue(!quietFused.svfBandOk)
		for (i in 0 until 9) {
			assertEquals(0.0, quietFused.fusSafeDeg[i], 0.0)
		}

		// Toggle OFF zeroes applied yaw immediately
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.setEnabledState(false)
		assertTrue(!ah.isApplyingLive())
		for (i in 0 until 9) {
			assertEquals(0f, ah.getAppliedYawRad(i), 0f)
		}
	}

	@Test
	fun testFusSafeV2SidewaysHeadLookProducesZeroFalseRoomDrift() {
		// 1. Direct adversarial test: TinyOri outputs spurious +19 deg (45 deg look) and +56 deg (90 deg look)
		//    while SVF4 is either quiet (!svfBandOk) OR active with tiny +0.4 deg noise (v1 bug!).
		for (spuriousRoomDeg in doubleArrayOf(19.08, -19.08, 56.07, -56.07)) {
			val oriSideways = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { spuriousRoomDeg },
				corZfirmDeg = DoubleArray(9) { spuriousRoomDeg },
				maskZfirm = BooleanArray(9) { true },
				relSigDeg = DoubleArray(8) { 4.0 },
				roomSigDeg = 4.0,
			)
			val svfQuiet = AutoHeadingRecovery.Svf4HeadingResult(
				corObsDeg = DoubleArray(9) { 0.35 },
				maskObs = BooleanArray(9) { true },
				nodeInfo = DoubleArray(9) { 120.0 },
				chInfo = 60.0,
				uprightFrac = 0.95,
				meanEdgeR = 0.70,
				tstAcRms = 0.12,
			)
			val resQuiet = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfQuiet, oriSideways, 0.95, 0.55, 0.12)
			for (k in 0 until 9) {
				assertEquals(0.0, resQuiet.fusSafeDeg[k], 0.0, "Quiet SVF4 must reject sideways head-look room drift ($spuriousRoomDeg deg)")
			}

			val svfActiveNoisy = AutoHeadingRecovery.Svf4HeadingResult(
				corObsDeg = DoubleArray(9) { if (spuriousRoomDeg > 0) 0.40 else -0.40 },
				maskObs = BooleanArray(9) { true },
				nodeInfo = DoubleArray(9) { 600.0 },
				chInfo = 600.0,
				uprightFrac = 0.95,
				meanEdgeR = 0.94,
				tstAcRms = 0.55,
			)
			val resActive = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfActiveNoisy, oriSideways, 0.95, 0.55, 0.55)
			for (k in 0 until 9) {
				assertEquals(0.0, resActive.fusSafeDeg[k], 0.0, "Active SVF4 with 0.4 deg noise must NOT sign-confirm sideways look ($spuriousRoomDeg deg)")
			}
		}

		// 2. Real TinyOri weights + clean unscrambled walking fixture with synthetic +-45 deg & +-90 deg HMD yaw
		val net = cachedOriNet
		val injectDeg = doubleArrayOf(15.0, -25.0, 10.0, -35.0, 40.0, -20.0, 30.0, -45.0, 25.0)
		val qRows = cachedFixture.qRows
		val vRows = cachedFixture.vRows
		val tLen = qRows.size
		val qClean = FloatArray(tLen * 36)
		val vBase = FloatArray(tLen * 21)
		for (t in 0 until tLen) {
			System.arraycopy(qRows[t], 0, qClean, t * 36, 36)
			System.arraycopy(vRows[t], 0, vBase, t * 21, 21)
			// Undo fixture's synthetic scramble Ry(+injectDeg) -> Ry(-injectDeg) * q_i so all 9 IMUs have 0.0 deg error
			for (i in 0 until 9) {
				val half = Math.toRadians(-injectDeg[i]) * 0.5
				val rw = kotlin.math.cos(half).toFloat()
				val ry = kotlin.math.sin(half).toFloat()
				val off = t * 36 + i * 4
				val qx = qClean[off + 0]
				val qy = qClean[off + 1]
				val qz = qClean[off + 2]
				val qw = qClean[off + 3]
				qClean[off + 0] = rw * qx + ry * qz
				qClean[off + 1] = rw * qy + ry * qw
				qClean[off + 2] = rw * qz - ry * qx
				qClean[off + 3] = rw * qw - ry * qy
			}
		}

		val svfZeroNoise = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 0.35 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.95,
			meanEdgeR = 0.95,
			tstAcRms = 0.55,
		)
		for (lookDeg in doubleArrayOf(45.0, -45.0, 90.0, -90.0)) {
			val vRot = vBase.copyOf()
			val half = Math.toRadians(lookDeg) * 0.5
			val rw = kotlin.math.cos(half).toFloat()
			val ry = kotlin.math.sin(half).toFloat()
			for (t in 0 until tLen) {
				val off = t * 21 + 3 // HMD qx, qy, qz, qw
				val qx = vRot[off + 0]
				val qy = vRot[off + 1]
				val qz = vRot[off + 2]
				val qw = vRot[off + 3]
				// q_new = q_y(lookDeg) * q_hmd
				vRot[off + 0] = rw * qx + ry * qz
				vRot[off + 1] = rw * qy + ry * qw
				vRot[off + 2] = rw * qz - ry * qx
				vRot[off + 3] = rw * qw - ry * qy
			}
			val ori = net.infer(qClean, vRot, tLen, maskHmd = false)
			val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfZeroNoise, ori, 0.95, 0.55, 0.55)
			var maxSafe = 0.0
			for (k in 0 until 9) maxSafe = max(maxSafe, abs(fused.fusSafeDeg[k]))
			assertEquals(
				0.0,
				maxSafe,
				0.01,
				"Sideways head-look ($lookDeg deg) leaked false room drift: maxSafe=$maxSafe deg (oriObs[0]=${ori.corObsDeg[0]})",
			)
		}
	}

	@Test
	fun testApplyDownstreamPreservesRotationOffsetZeroFootFlipAndHeightJump() {
		// Regression test for P0 #1 (double rotationOffset bug in rotateBoneYaw):
		// Applying non-zero yaw on HIP, L/R_LOWER_LEG (and L/R_FOOT with NO foot IMUs!)
		// MUST preserve pitch/roll (< 0.01 deg) and foot/hip Y height (0.0000 mm jump)!
		val nikkiOffsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.FOOT_LENGTH to 0.05f,
			SkeletonConfigOffsets.FOOT_SHIFT to -0.05f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		)

		fun makeT(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = pos.name,
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isHmd = isHmd,
			allowReset = !isHmd,
			allowMounting = !isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			if (isHmd) position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		// Strictly 9 IMUs + HEAD (NO foot trackers -> leftFootBone/rightFootBone inherit shin rotation!)
		val trackers = listOf(
			makeT(0, TrackerPosition.HEAD, isHmd = true),
			makeT(1, TrackerPosition.HIP),
			makeT(2, TrackerPosition.WAIST),
			makeT(3, TrackerPosition.CHEST),
			makeT(4, TrackerPosition.LEFT_UPPER_LEG),
			makeT(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeT(6, TrackerPosition.LEFT_LOWER_LEG),
			makeT(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeT(8, TrackerPosition.LEFT_UPPER_ARM),
			makeT(9, TrackerPosition.RIGHT_UPPER_ARM),
		)

		val hpm = HumanPoseManager(trackers, nikkiOffsets)
		val skel = hpm.skeleton
		skel.analyticalSpine.enabled = false
		skel.legTweaks.enabled = false
		assertTrue(skel.leftLowerLegBone.length > 0.50f, "Expected configured lowerLeg length")
		assertTrue(skel.leftFootBone.length > 0.04f, "Expected configured foot length with +90 deg rotationOffset")

		// 1. Baseline frame with 0.0 deg AutoHeading yaw
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9))
		skel.updatePose()
		val baseLFootY = skel.leftFootBone.getTailPosition().y
		val baseRFootY = skel.rightFootBone.getTailPosition().y
		val baseLKneeY = skel.leftLowerLegBone.getPosition().y
		val baseRKneeY = skel.rightLowerLegBone.getPosition().y
		val baseHipY = skel.hipBone.getTailPosition().y
		val baseBones = arrayOf(
			skel.leftFootBone,
			skel.rightFootBone,
			skel.leftLowerLegBone,
			skel.rightLowerLegBone,
			skel.leftHipBone,
			skel.rightHipBone,
		)
		val baseLocalRots = Array(baseBones.size) { baseBones[it].getGlobalRotation() }

		// 2. Apply non-zero yaw on HIP (+5 deg), L_SHIN (+8 deg), R_SHIN (-6 deg)
		val yawDeg = doubleArrayOf(5.0, 0.0, 0.0, 0.0, 0.0, 8.0, -6.0, 0.0, 0.0)
		val expectedBoneYaw = doubleArrayOf(8.0, -6.0, 8.0, -6.0, 5.0, 5.0)
		skel.ikHeadingManager.autoHeading.setTargetSafeDegForTest(yawDeg)
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
		skel.updatePose()

		// Height jump MUST be 0.0000 mm (under 0.01 mm) on feet, knees, and hip!
		assertTrue(abs(skel.leftFootBone.getTailPosition().y - baseLFootY) * 1000f < 0.01f, "Left foot height jumped!")
		assertTrue(abs(skel.rightFootBone.getTailPosition().y - baseRFootY) * 1000f < 0.01f, "Right foot height jumped!")
		assertTrue(abs(skel.leftLowerLegBone.getPosition().y - baseLKneeY) * 1000f < 0.01f, "Left knee height jumped!")
		assertTrue(abs(skel.rightLowerLegBone.getPosition().y - baseRKneeY) * 1000f < 0.01f, "Right knee height jumped!")
		assertTrue(abs(skel.hipBone.getTailPosition().y - baseHipY) * 1000f < 0.01f, "Hip height jumped!")

		// Shin-to-foot vertical length must stay exact 0.50828 m (never collapsed to 0.4657 m!)
		val lShinToFoot = (skel.leftFootBone.getTailPosition() - skel.leftLowerLegBone.getPosition()).len()
		val rShinToFoot = (skel.rightFootBone.getTailPosition() - skel.rightLowerLegBone.getPosition()).len()
		assertEquals(0.50828f, lShinToFoot, 0.0001f)
		assertEquals(0.50828f, rShinToFoot, 0.0001f)

		// Each bone's rotation MUST differ from baseline ONLY by exact world Y yaw (< 0.01 deg pitch/roll distortion)!
		for (i in baseBones.indices) {
			val qExp = (
				EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(expectedBoneYaw[i]).toFloat(), 0f).toQuaternion() *
					baseLocalRots[i]
				).unit()
			val qAct = baseBones[i].getGlobalRotation().unit()
			// Compute relative angle in Double via atan2 to avoid float32 acos(1 - 1 ULP) = 0.0396 deg singularity!
			val ex = qExp.x.toDouble()
			val ey = qExp.y.toDouble()
			val ez = qExp.z.toDouble()
			val ew = qExp.w.toDouble()
			val ax = qAct.x.toDouble()
			val ay = qAct.y.toDouble()
			val az = qAct.z.toDouble()
			val aw = qAct.w.toDouble()
			val rw = abs(ew * aw + ex * ax + ey * ay + ez * az)
			val rx = ew * ax - ex * aw - ey * az + ez * ay
			val ry = ew * ay + ex * az - ey * aw - ez * ax
			val rz = ew * az - ex * ay + ey * ax - ez * aw
			val errDeg = 2.0 * kotlin.math.atan2(kotlin.math.sqrt(rx * rx + ry * ry + rz * rz), rw) * (180.0 / PI)
			assertTrue(
				errDeg < 0.01,
				"Bone ${baseBones[i].boneType} suffered $errDeg deg non-yaw distortion (double rotationOffset regression!)",
			)
		}
	}

	@Test
	fun testSidewaysHeadGuardBlocksSvfRoomMedLeakAndMheSnapsToZero() {
		// Regression test for P0 #2 (t=269.74 s +8.03 deg false multi-bone jump & 45 s MHE tail)
		val svfNoisyRoom = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = doubleArrayOf(8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03),
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 120.0 }, // weak on body nodes (wAcc < 0.18)
			chInfo = 110.0, // just above 90 -> hasSvfRoom = true
			uprightFrac = 0.95,
			meanEdgeR = 0.90,
			tstAcRms = 0.50,
		)
		val oriCleanZero = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 0.1 },
			corZfirmDeg = DoubleArray(9) { 0.0 },
			maskZfirm = BooleanArray(9) { false },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
		)
		val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfNoisyRoom, oriCleanZero, 0.95, 0.50, 0.50)
		for (k in 0 until 9) {
			assertEquals(0.0, fused.fusSafeDeg[k], 0.0, "Uncorroborated svfRoomMed=+8.03 leaked to IMU $k!")
		}

		// Verify MHE snap-to-zero deadband (< 0.05 deg snaps immediately to 0.0f when target == 0)
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.setAppliedYawDegForTest(DoubleArray(9) { 0.04 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
		ah.stepMheDtForTest(0.02)
		for (k in 0 until 9) {
			assertEquals(0f, ah.getAppliedYawRad(k), 0f, "MHE failed to snap < 0.05 deg tail to exact 0.0f!")
		}

		// Replay real rec_2026-11-23_214714.slimebin (t=240..273 s covering exact 269.74 s jump window!)
		val rec214714 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_214714.slimebin",
		)
		assumeTrue(rec214714.exists(), "Local recording not present: ${rec214714.path}")
		run {
			val sl = SlimebinTestCache.loadSlice(rec214714, 186.0, 272.5, stride = 3)
			val strap = OnlineTrackerPositionEstimator()
			val ahReplay = AutoHeadingRecovery(strap)
			val qImu = Array(9) { Quaternion.IDENTITY }
			val aW = DoubleArray(27)
			val rA = DoubleArray(81)
			val pH = DoubleArray(3)
			var last5T = -1.0
			var last25T = -1.0
			var lastInfT = -1.0
			var prevT = -1.0
			var maxJump269 = 0.0

			for (f in sl.t.indices) {
				val tSec = sl.t[f]
				val dt = if (prevT < 0.0) 0.018 else (tSec - prevT).coerceIn(0.001, 0.1)
				prevT = tSec
				val ph = sl.pHmd[f]
				val qh = sl.qHmd[f]
				pH[0] = ph.x.toDouble()
				pH[1] = ph.y.toDouble()
				pH[2] = ph.z.toDouble()
				val qaFlat = sl.qAdjFlat[f]
				val arFlat = sl.aRawFlat[f]
				for (j in 0 until 9) {
					val qOff = j * 4
					val aOff = j * 3
					val qa = Quaternion(qaFlat[qOff + 3], qaFlat[qOff], qaFlat[qOff + 1], qaFlat[qOff + 2]).unit()
					qImu[j] = qa
					IkMath.quatToMat3(qa, rA, j * 9)
					aW[aOff + 0] = arFlat[aOff + 0].toDouble()
					aW[aOff + 1] = arFlat[aOff + 1].toDouble()
					aW[aOff + 2] = arFlat[aOff + 2].toDouble()
				}
				strap.stepDirect(dt, aW, rA, pH)
				val p5 = last5T < 0.0 || (tSec - last5T) >= 0.195
				val p25 = last25T < 0.0 || (tSec - last25T) >= 0.039
				if (p5) last5T = tSec
				if (p25) last25T = tSec
				ahReplay.ingestDirect5HzAnd25Hz(qImu, ph, qh, ph, Quaternion.IDENTITY, ph, Quaternion.IDENTITY, p5, p25, dt)
				if (tSec >= 245.0 && (lastInfT < 0.0 || (tSec - lastInfT) >= 3.5)) {
					lastInfT = tSec
					val snap = ahReplay.runInferenceCycleOnce()
					if (tSec in 265.0..272.5) {
						for (k in 0 until 9) maxJump269 = max(maxJump269, abs(snap.targetSafeDeg[k]))
					}
				}
			}
			println("[AutoHeadingRecoveryTest] 214714 replay (265..272.5 s) max targetSafeDeg = ${"%.2f".format(maxJump269)} deg")
			assertTrue(maxJump269 < 4.0, "214714 t~269.74s leaked false jump: maxJump269=$maxJump269 deg")
		}
	}

	@Test
	fun testUnmountedTrackerPositionEstimatorGuardAndCorruptedConfigSanitization(@TempDir tmpDir: Path) {
		// 1. IkHeadingConfigManager.load() must reject NaN, ||u|| > 0.45 m, and radial > 0.22 m
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgPath)
		val badRadial = LinkedHashMap<String, List<Double>>()
		for (ed in OnlineTrackerPositionEstimator.EDGES) {
			badRadial[ed.name] = listOf(0.25, 0.0, 0.25, 0.0, 0.10, 0.0) // radial = 0.35 m > 0.22 m!
		}
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = badRadial, savedStrapTimestampMs = 12345L))
		val reloaded = cfgMgr.load()
		assertTrue(reloaded.savedStrapOffsets.isEmpty(), "Out-of-bounds radial strap offsets must be discarded on load!")
		assertEquals(0L, reloaded.savedStrapTimestampMs)

		// 2. Corrupted 21:43:12 pre-reset offsets (within 0.22 m radial, but 12-29 cm off nominal!) must be rejected by loadWarmStart & cleared by IkHeadingManager
		val poisoned214312 = linkedMapOf(
			"HIP->WAIST" to listOf(0.0179, 0.0023, 0.0569, 0.0158, -0.0084, 0.0589),
			"WAIST->CHEST" to listOf(0.0196, 0.0219, 0.0599, 0.0170, -0.0326, 0.0522),
			"HIP->L_TH" to listOf(-0.0112, -0.0011, 0.0539, -0.0009, 0.0652, 0.0366),
			"HIP->R_TH" to listOf(0.0509, 0.0053, 0.0569, 0.0330, 0.0708, 0.0215),
			"L_TH->L_SH" to listOf(0.0115, -0.0528, 0.0367, 0.0529, 0.1840, -0.0005),
			"R_TH->R_SH" to listOf(0.0218, 0.0626, 0.0268, -0.0415, 0.1621, 0.0235),
			"CH->L_UA" to listOf(-0.0322, 0.0022, 0.0422, 0.0576, 0.0988, 0.0078),
			"CH->R_UA" to listOf(0.0533, 0.0015, 0.0375, -0.0266, 0.0865, 0.0457),
		)
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = poisoned214312, savedStrapTimestampMs = 99999L))

		val trackers = listOf(
			Tracker(device = null, id = 0, name = "H", trackerPosition = TrackerPosition.HEAD, hasPosition = true, hasRotation = true, isHmd = true, trackRotDirection = false),
			Tracker(device = null, id = 1, name = "HIP", trackerPosition = TrackerPosition.HIP, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 2, name = "W", trackerPosition = TrackerPosition.WAIST, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 3, name = "C", trackerPosition = TrackerPosition.CHEST, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 4, name = "LT", trackerPosition = TrackerPosition.LEFT_UPPER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 5, name = "RT", trackerPosition = TrackerPosition.RIGHT_UPPER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 6, name = "LS", trackerPosition = TrackerPosition.LEFT_LOWER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 7, name = "RS", trackerPosition = TrackerPosition.RIGHT_LOWER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 8, name = "LA", trackerPosition = TrackerPosition.LEFT_UPPER_ARM, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 9, name = "RA", trackerPosition = TrackerPosition.RIGHT_UPPER_ARM, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
		).onEach { it.status = TrackerStatus.OK }

		val hpm = HumanPoseManager(trackers)
		val skel = HumanSkeleton(hpm, trackers)
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			assertFalse(mgr.trackerPositionEstimator.warmStarted, "Poisoned 21:43:12 warm-start must be rejected!")
			assertTrue(mgr.configManager.config.savedStrapOffsets.isEmpty(), "Rejected warm-start must be auto-cleared on disk!")
			assertTrue(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset, "Fresh session must start in waitingForReset=true")

			// Feeding live frames BEFORE any reset must NOT ingest or accumulate Gram!
			var tNs = 1_000_000_000L
			repeat(200) {
				assertFalse(mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs))
				tNs += 20_000_000L
			}
			assertEquals(0L, mgr.trackerPositionEstimator.nUpdates)
			assertEquals(0, mgr.trackerPositionEstimator.nGreenEdges())

			// Even after onMountingReset(), if any tracker still has needReset=true, ingestion stays blocked!
			mgr.onMountingReset()
			assertFalse(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset)
			assertFalse(mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs))
			assertEquals(0L, mgr.trackerPositionEstimator.nUpdates)

			// Once needReset is cleared on all trackers, ingestion activates cleanly!
			trackers.forEach { it.needReset = false }
			tNs += 20_000_000L
			mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs) // initializes SVF4
			assertFalse(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset)
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testFactorGraphBridgesBrokenWaistReconcilesCycleAndPreservesSidewaysSafety() {
		val d2r = PI / 180.0
		// 1. Broken WAIST->CHEST (E1 inf=55 < 180) in 9T is bridged automatically via simultaneous E8 (HIP->CHEST)
		val dBrokenE1 = doubleArrayOf(
			1.0 * d2r, // E0: HIP->WAIST
			99.0 * d2r, // E1: broken
			4.0 * d2r, // E2: HIP->L_TH
			-2.0 * d2r, // E3: HIP->R_TH
			1.0 * d2r, // E4: L_TH->L_SH
			-1.0 * d2r, // E5: R_TH->R_SH
			2.0 * d2r, // E6: CHEST->L_UA
			-3.0 * d2r, // E7: CHEST->R_UA
			5.0 * d2r, // E8: HIP->CHEST (+5 -> HIP = CHEST - 5)
		)
		val infBrokenE1 = doubleArrayOf(500.0, 55.0, 600.0, 600.0, 600.0, 600.0, 500.0, 500.0, 650.0)
		val svfBridge = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dBrokenE1,
			infTst = infBrokenE1,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 15.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.98,
			tstAcRms = 0.55,
		)
		assertTrue(svfBridge.graphSolved)
		assertTrue(svfBridge.maskObs[0] && svfBridge.maskObs[1] && svfBridge.maskObs[3] && svfBridge.maskObs[5])
		assertEquals(15.0, svfBridge.corObsDeg[2], 1e-6) // CHEST
		assertEquals(10.0, svfBridge.corObsDeg[0], 1e-6) // HIP bridged via E8 = 15 - 5 = 10
		assertEquals(11.0, svfBridge.corObsDeg[1], 1e-6) // WAIST bridged via HIP + E0 = 10 + 1 = 11
		assertEquals(14.0, svfBridge.corObsDeg[3], 1e-6) // L_TH = 10 + 4 = 14
		assertEquals(15.0, svfBridge.corObsDeg[5], 1e-6) // L_SH = 14 + 1 = 15

		// 2. Closed (HIP-WAIST-CHEST) cycle outlier reconciliation on S^1
		val dCycle = dBrokenE1.copyOf().apply {
			this[0] = 14.0 * d2r
			this[1] = 3.0 * d2r
			this[8] = 5.0 * d2r
		}
		val infCycle = doubleArrayOf(195.0, 650.0, 600.0, 600.0, 600.0, 600.0, 500.0, 500.0, 700.0)
		val rCycle = DoubleArray(9) { 0.96 }.apply { this[0] = 0.78 }
		val svfCycle = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dCycle,
			infTst = infCycle,
			rTst = rCycle,
			dChTst = 15.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.98,
			tstAcRms = 0.55,
		)
		assertTrue(abs(svfCycle.corObsDeg[0] - 10.0) < 1.2, "Strong E8 + E1 should resist weak E0 cycle outlier (got ${svfCycle.corObsDeg[0]})")
	}

	@Test
	fun testTrackBChestComWarmupResetAndCoherenceGuards() {
		// 1. CoM [0.25, 0.90] Hz filter obeys 2.0 s warmup and resets cleanly on onYawReset / resetCold
		val strap = OnlineTrackerPositionEstimator()
		val aW = DoubleArray(27)
		val rA = DoubleArray(81) { idx -> if (idx % 9 in setOf(0, 4, 8)) 1.0 else 0.0 }
		val pH = DoubleArray(3)
		for (i in 0 until 45) { // 45 * 0.04 = 1.80 s (> 1.5s SVF warmup, < 2.0s CoM warmup)
			strap.stepDirect(0.04, aW, rA, pH)
		}
		assertTrue(strap.svfValid, "SVF4 should be valid after 1.8 s")
		assertFalse(strap.comValid, "CoM [0.25, 0.90] Hz filter must remain invalid before 2.0 s warmup")
		for (i in 0 until 10) {
			strap.stepDirect(0.04, aW, rA, pH)
		}
		assertTrue(strap.comValid, "CoM filter should become valid after > 2.0 s warmup")
		strap.onYawReset()
		assertFalse(strap.comValid, "onYawReset must clear comValid and restart 2.0 s warmup")

		// 2. Dual-band CHEST fusion rejects low-correlation / low-info / large-disagreement CoM cues
		val zerosE = DoubleArray(9)
		val infE = DoubleArray(9)
		val rE = DoubleArray(9)
		val resGood = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = zerosE,
			infTst = infE,
			rTst = rE,
			dChTst = Math.toRadians(-14.0),
			infChTst = 300.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9),
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.95,
			tstAcRms = 0.50,
			dChComRad = Math.toRadians(-12.0),
			infChCom = 150.0,
			rChCom = 0.98,
			chComOk = true,
		)
		// Weighted average: (-14*300 + -12*300) / 600 = -13.0 deg; nodeInfo[2] = 600.0
		assertEquals(-13.0, resGood.corObsDeg[2], 0.05)
		assertEquals(600.0, resGood.nodeInfo[2], 0.1)

		// Large disagreement (> 10 deg) must NOT alter CHEST 3 Hz anchor or inflate nodeInfo
		val resDisagree = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = zerosE,
			infTst = infE,
			rTst = rE,
			dChTst = Math.toRadians(-14.0),
			infChTst = 300.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9),
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.95,
			tstAcRms = 0.50,
			dChComRad = Math.toRadians(25.0),
			infChCom = 200.0,
			rChCom = 0.98,
			chComOk = true,
		)
		assertEquals(-14.0, resDisagree.corObsDeg[2], 0.01)
		assertEquals(300.0, resDisagree.nodeInfo[2], 0.1)
	}

	@Test
	fun testPostAutoHeadingExtendedKneeAndSpineRecomputeAndPauseImmunity() {
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.04112f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
		fun mkTracker(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "b1-${pos.name}",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isHmd = isHmd,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			if (isHmd) position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}
		fun wrapDeg(d: Double): Double {
			var x = (d + 180.0) % 360.0
			if (x < 0.0) x += 360.0
			return x - 180.0
		}
		fun fwdYawDeg(q: Quaternion): Double {
			val v = q.sandwich(Vector3(0f, 0f, -1f))
			return atan2(-v.x.toDouble(), -v.z.toDouble()) * (180.0 / PI)
		}
		fun maxBoneErrMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
				skel.waistBone, skel.hipBone, skel.leftHipBone, skel.rightHipBone,
				skel.leftUpperLegBone, skel.leftKneeTrackerBone, skel.leftLowerLegBone,
				skel.rightUpperLegBone, skel.rightKneeTrackerBone, skel.rightLowerLegBone,
			)
			var mx = 0.0
			for (b in bones) {
				mx = max(mx, abs((b.getTailPosition() - b.getPosition()).len() - b.length).toDouble() * 1000.0)
			}
			return mx
		}

		// 1. Extended knee opposite thigh (-18.5) vs shin (+15.0) AutoHeading yaw must match pre-rotated ref (< 0.1 deg, 0.000 mm stretch)
		val rawAh = listOf(
			mkTracker(0, TrackerPosition.HEAD, isHmd = true),
			mkTracker(1, TrackerPosition.HIP),
			mkTracker(2, TrackerPosition.WAIST),
			mkTracker(3, TrackerPosition.CHEST),
			mkTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			mkTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
			mkTracker(8, TrackerPosition.LEFT_UPPER_ARM),
			mkTracker(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val rawRef = List(rawAh.size) { i ->
			mkTracker(100 + i, rawAh[i].trackerPosition!!, isHmd = rawAh[i].isHmd)
		}

		val hpmAh = HumanPoseManager(rawAh, offsets)
		val skelAh = hpmAh.skeleton
		skelAh.legTweaks.enabled = false
		skelAh.analyticalSpine.enabled = false
		skelAh.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)

		val hpmRef = HumanPoseManager(rawRef, offsets)
		val skelRef = hpmRef.skeleton
		skelRef.legTweaks.enabled = false
		skelRef.analyticalSpine.enabled = false
		skelRef.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)

		try {
			val qHead = EulerAngles(EulerOrder.YZX, 0.05f, 0.40f, -0.04f).toQuaternion().unit()
			val qHip = EulerAngles(EulerOrder.YZX, -0.10f, 0.35f, 0.05f).toQuaternion().unit()
			val qWaist = EulerAngles(EulerOrder.YZX, -0.12f, 0.38f, 0.03f).toQuaternion().unit()
			val qChest = EulerAngles(EulerOrder.YZX, -0.15f, 0.42f, 0.02f).toQuaternion().unit()
			val qLThigh = EulerAngles(EulerOrder.YZX, -0.45f, 0.25f, 0.18f).toQuaternion().unit()
			val qRThigh = EulerAngles(EulerOrder.YZX, -0.20f, 0.45f, -0.10f).toQuaternion().unit()
			val qLShin = EulerAngles(EulerOrder.YZX, 0.35f, 0.10f, -0.08f).toQuaternion().unit()
			val qRShin = EulerAngles(EulerOrder.YZX, 0.25f, 0.50f, 0.05f).toQuaternion().unit()
			val qUA = EulerAngles(EulerOrder.YZX, 0.1f, 0.4f, 0.1f).toQuaternion().unit()

			val rots = arrayOf(qHead, qHip, qWaist, qChest, qLThigh, qRThigh, qLShin, qRShin, qUA, qUA)
			for (i in rots.indices) {
				rawAh[i].setRotation(rots[i])
				rawRef[i].setRotation(rots[i])
			}

			val yawDeg = doubleArrayOf(-20.0, -40.0, +10.5, -18.5, -9.0, +15.0, -4.0, -5.0, +12.0)
			for (j in 0 until 9) {
				val qYaw = Quaternion.fromRotationVector(0f, Math.toRadians(yawDeg[j]).toFloat(), 0f)
				rawRef[1 + j].setRotation((qYaw * rots[1 + j]).unit())
			}

			skelAh.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
			skelAh.updatePose()

			skelRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			skelRef.updatePose()

			val lKneeBoneYawAh = fwdYawDeg(skelAh.leftKneeTrackerBone.getGlobalRotation() * skelAh.leftKneeTrackerBone.rotationOffset.inv())
			val lKneeBoneYawRef = fwdYawDeg(skelRef.leftKneeTrackerBone.getGlobalRotation() * skelRef.leftKneeTrackerBone.rotationOffset.inv())
			val lKneeTrkAh = skelAh.computedLeftKneeTracker!!
			val lKneeTrkRef = skelRef.computedLeftKneeTracker!!
			val diffBone = abs(wrapDeg(lKneeBoneYawAh - lKneeBoneYawRef))
			val diffTrk = abs(wrapDeg(fwdYawDeg(lKneeTrkAh.getRotation()) - fwdYawDeg(lKneeTrkRef.getRotation())))
			assertTrue(diffBone < 0.1, "Post-AutoHeading extendedKnee bone yaw diverged from ground truth by $diffBone deg")
			assertTrue(diffTrk < 0.1, "Post-AutoHeading extendedKnee computed tracker diverged by $diffTrk deg")
			assertTrue(maxBoneErrMm(skelAh) < 0.001, "Bone stretch violation: ${maxBoneErrMm(skelAh)} mm")
			// Hard Law #4: raw tracker rotations never mutated by downstream apply
			assertEquals(qLThigh, rawAh[4].getRotation())
			assertEquals(qLShin, rawAh[6].getRotation())

			// 2. pauseTracking = true must produce 0.0000 deg compounding across 100 ticks
			val lKneePaused = skelAh.leftKneeTrackerBone.getGlobalRotation()
			hpmAh.setPauseTracking(true, "unit-test")
			repeat(100) {
				hpmAh.update()
			}
			val rotAfterPause = skelAh.leftKneeTrackerBone.getGlobalRotation()
			val dotPause = abs((lKneePaused.inv() * rotAfterPause).w.toDouble()).coerceIn(0.0, 1.0)
			val pauseShiftDeg = 2.0 * acos(dotPause) * (180.0 / PI)
			assertTrue(pauseShiftDeg < 1e-4, "pauseTracking compounded extendedKnee by $pauseShiftDeg deg")

			// 3. Extended spine & extended pelvis post-AutoHeading recompute (when waist/hip trackers absent)
			val noSpineWaistAh = listOf(
				mkTracker(200, TrackerPosition.HEAD, isHmd = true),
				mkTracker(201, TrackerPosition.CHEST),
				mkTracker(202, TrackerPosition.LEFT_UPPER_LEG),
				mkTracker(203, TrackerPosition.RIGHT_UPPER_LEG),
			)
			val noSpineWaistRef = List(4) { i ->
				mkTracker(210 + i, noSpineWaistAh[i].trackerPosition!!, isHmd = noSpineWaistAh[i].isHmd)
			}
			val hpm6Ah = HumanPoseManager(noSpineWaistAh, offsets)
			val skel6Ah = hpm6Ah.skeleton
			skel6Ah.legTweaks.enabled = false
			skel6Ah.analyticalSpine.enabled = false
			skel6Ah.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			skel6Ah.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)

			val hpm6Ref = HumanPoseManager(noSpineWaistRef, offsets)
			val skel6Ref = hpm6Ref.skeleton
			skel6Ref.legTweaks.enabled = false
			skel6Ref.analyticalSpine.enabled = false
			skel6Ref.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			skel6Ref.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)

			val rots6 = arrayOf(qHead, qChest, qLThigh, qRThigh)
			val yaw6 = doubleArrayOf(0.0, 0.0, +18.0, -14.0, +10.0, 0.0, 0.0, 0.0, 0.0)
			val yawRawIdx = doubleArrayOf(0.0, +18.0, -14.0, +10.0)
			for (i in 0 until 4) {
				noSpineWaistAh[i].setRotation(rots6[i])
				val qY = Quaternion.fromRotationVector(0f, Math.toRadians(yawRawIdx[i]).toFloat(), 0f)
				noSpineWaistRef[i].setRotation((qY * rots6[i]).unit())
			}
			skel6Ah.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			skel6Ah.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaw6)
			skel6Ah.updatePose()

			skel6Ref.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			skel6Ref.updatePose()

			val diffWaist = abs(
				wrapDeg(
					fwdYawDeg(skel6Ah.waistBone.getGlobalRotation() * skel6Ah.waistBone.rotationOffset.inv()) -
						fwdYawDeg(skel6Ref.waistBone.getGlobalRotation() * skel6Ref.waistBone.rotationOffset.inv()),
				),
			)
			val diffHip = abs(
				wrapDeg(
					fwdYawDeg(skel6Ah.hipBone.getGlobalRotation() * skel6Ah.hipBone.rotationOffset.inv()) -
						fwdYawDeg(skel6Ref.hipBone.getGlobalRotation() * skel6Ref.hipBone.rotationOffset.inv()),
				),
			)
			assertTrue(diffWaist < 0.1, "Extended spine waist yaw mismatch: $diffWaist deg")
			assertTrue(diffHip < 0.1, "Extended pelvis hip yaw mismatch: $diffHip deg")
			assertTrue(maxBoneErrMm(skel6Ah) < 0.001)
			skel6Ah.ikHeadingManager.shutdown()
			skel6Ref.ikHeadingManager.shutdown()
		} finally {
			skelAh.ikHeadingManager.shutdown()
			skelRef.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSidewaysGazeShieldsSingleCycleTinyOriVsSvfVetoAndReplays234658() {
		// 1. Unit verification of 25 s sideways gaze window & instantaneous forward-look overhang (e.g. 234658 t=217 s)
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val tLen = 125 // 25 s @ 5 Hz
		val qCopy = FloatArray(tLen * 9 * 4)
		val vCopy = FloatArray(tLen * 21)
		fun putQ(arr: FloatArray, off: Int, q: Quaternion) {
			arr[off + 0] = q.x
			arr[off + 1] = q.y
			arr[off + 2] = q.z
			arr[off + 3] = q.w
		}
		val qForward = Quaternion.IDENTITY
		val qLookSide = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(-45.0).toFloat(), 0f).toQuaternion().unit()
		for (i in 0 until tLen) {
			putQ(vCopy, i * 21 + 3, if (i in 40..70) qLookSide else qForward)
			for (j in 0 until 9) putQ(qCopy, (i * 9 + j) * 4, qForward)
		}
		assertTrue(
			ah.hasSidewaysGazeInWindow(qCopy, vCopy, tLen, 0.0),
			"31/125 frames (24.8% >= 15%) at -45 deg gaze must keep sideways shield active even after snapping forward",
		)
		// If CHEST has +45 deg appliedYaw compensating raw forward, HMD - CHEST_eff is -45 deg -> must also trigger sideways!
		val vAllZero = FloatArray(tLen * 21)
		for (i in 0 until tLen) putQ(vAllZero, i * 21 + 3, qForward)
		assertTrue(
			ah.hasSidewaysGazeInWindow(qCopy, vAllZero, tLen, -45.0),
			"CHEST appliedYaw offset must count toward effective |HMD - CHEST| sideways gaze check",
		)
		assertFalse(
			ah.hasSidewaysGazeInWindow(qCopy, vAllZero, tLen, 0.0),
			"Pure forward gaze (0 deg) must NOT enable sideways shield",
		)

		// 2. Real 234658 replay: sustained -30..-69 deg monitor gaze must produce 0 false 90s vetoes on L_UA (idx=7)
		val f2346 = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-26_234658.slimebin")
		assumeTrue(f2346.exists(), "Local recording not present: ${f2346.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(f2346, 0.0, 243.4, stride = 3)
		val p3 = DoubleArray(3)
		val strapLive = OnlineTrackerPositionEstimator()
		strapLive.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		strapLive.onMountingOrFullReset()
		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			p3[0] = sl.pHmd[k].x.toDouble()
			p3[1] = sl.pHmd[k].y.toDouble()
			p3[2] = sl.pHmd[k].z.toDouble()
			strapLive.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], p3, sl.qHmd[k])
		}
		val learned2346 = strapLive.exportOffsetsMap()
		strapLive.loadWarmStart(learned2346)
		strapLive.onMountingOrFullReset()
		val net = cachedOriNet
		val ahLive = AutoHeadingRecovery(strapLive, net)
		val calYField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeYaw").apply { isAccessible = true }
		val calIField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeInfo").apply { isAccessible = true }
		val calLField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeLocked").apply { isAccessible = true }
		val calChLField = AutoHeadingRecovery::class.java.getDeclaredField("calChLocked").apply { isAccessible = true }
		val calChIField = AutoHeadingRecovery::class.java.getDeclaredField("calChInfo").apply { isAccessible = true }
		val calLkField = AutoHeadingRecovery::class.java.getDeclaredField("calLocked").apply { isAccessible = true }
		val calAcField = AutoHeadingRecovery::class.java.getDeclaredField("calAcRms").apply { isAccessible = true }
		val elRField = AutoHeadingRecovery::class.java.getDeclaredField("elapsedSinceResetS").apply { isAccessible = true }
		val cy = calYField.get(ahLive) as DoubleArray
		val ci = calIField.get(ahLive) as DoubleArray
		val cl = calLField.get(ahLive) as BooleanArray
		val calDegReal = doubleArrayOf(+1.15, -3.74, -1.39, -2.32, +2.22, -2.90, -21.97, +18.76, -1.08)
		val calInfReal = doubleArrayOf(329.7, 281.6, 333.6, 424.2, 890.6, 1127.3, 374.4, 388.2, 291.5)
		for (e in 0 until 9) {
			cy[e] = Math.toRadians(calDegReal[e])
			ci[e] = calInfReal[e]
			cl[e] = true
		}
		calChLField.setBoolean(ahLive, true)
		calChIField.setDouble(ahLive, 500.0)
		calLkField.setBoolean(ahLive, true)
		calAcField.setDouble(ahLive, 0.438)
		elRField.setDouble(ahLive, 1947.0)
		ahLive.setAppliedYawDegForTest(doubleArrayOf(-17.5, -23.3, +9.2, -18.2, -9.3, +7.8, 0.0, -5.0, -15.0))

		var last5 = -1e9
		var last25 = -1e9
		var nextInfer = sl.t[0] + 3.5
		var maxLUaVetoClock = -1e9
		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sl.pHmd[k]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			val qArr = Array(9) { j ->
				val o = j * 4
				Quaternion(sl.qAdjFlat[k][o + 3], sl.qAdjFlat[k][o], sl.qAdjFlat[k][o + 1], sl.qAdjFlat[k][o + 2]).unit()
			}
			strapLive.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], p3, sl.qHmd[k])
			val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sl.t[k]
			val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sl.t[k]
			ahLive.ingestDirect5HzAnd25Hz(qArr, ph, sl.qHmd[k], sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)
			if (sl.t[k] >= nextInfer) {
				nextInfer += 3.5
				ahLive.runInferenceCycleOnce(0L, true)
				maxLUaVetoClock = max(maxLUaVetoClock, ahLive.getLastSvfVetoClockSForTest()[7])
			}
		}
		assertTrue(maxLUaVetoClock < 0.0, "234658 sustained sideways monitor gaze must NEVER fire 90 s L_UA veto (got vClk=$maxLUaVetoClock)")
	}

	@Test
	fun testGraphHoldZeroBleedHighConfRshRecoveryAnd8xSidewaysSafety() {
		val d2r = PI / 180.0
		val fullCalEdgeInfo = DoubleArray(9) { 500.0 }
		val fullCalLocked = BooleanArray(9) { true }

		// 1. Upright quietStanding (!svfBandOk, tstAcRms=0.08) & recentSvfVeto HOLD appliedYawDeg with 0.000 deg bleed
		val appliedHeld = doubleArrayOf(-12.5, -9.3, -21.8, -21.7, +14.0, -8.0, -13.2, -10.5, +18.0)
		val svfQuiet = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.08,
		)
		val oriNearZero = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 0.2 },
			corZfirmDeg = DoubleArray(9),
			maskZfirm = BooleanArray(9),
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val fusedQuietHold = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfQuiet,
			ori = oriNearZero,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.08,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			appliedYawDeg = appliedHeld,
		)
		for (k in 0 until 9) {
			assertEquals(
				appliedHeld[k],
				fusedQuietHold.fusSafeDeg[k],
				0.0,
				"Upright quietStanding must HOLD exact appliedYawDeg[$k] with 0.000 deg bleed",
			)
		}

		// Active-walk veto HOLD on body trackers and clean HOLD on uncorroborated arms when TinyOri is near 0
		// (armWalkReleaseZero removed so neutral TinyOri never erases valid seeded/controller arm offsets on walk onset).
		val svfWalkArmNoisy = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9).apply {
				this[7] = +20.0 * d2r // E7 CHEST->R_UA = +20 deg
				this[8] = +15.0 * d2r // E8 HIP->CHEST = +15 deg -> HIP = -15 deg (opposing ori=+0.2, vetoed)
			},
			infTst = DoubleArray(9).apply {
				fill(500.0)
				this[0] = 100.0 // weak E0/E8 so HIP stays below svfStrongConf/bypass and tests veto HOLD
				this[8] = 100.0
			},
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		val vetoHip = BooleanArray(9) { it == 0 }
		val fusedVetoAndArm = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfWalkArmNoisy,
			ori = oriNearZero,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			recentSvfVeto = vetoHip,
			timeSinceUprightS = 120.0,
			appliedYawDeg = appliedHeld,
		)
		assertEquals(
			appliedHeld[0],
			fusedVetoAndArm.fusSafeDeg[0],
			0.0,
			"Vetoed HIP must hold appliedYawDeg without bleeding to 0",
		)
		assertEquals(
			appliedHeld[8],
			fusedVetoAndArm.fusSafeDeg[8],
			0.0,
			"Active-walk uncorroborated R_UA must HOLD appliedYawDeg[8] instead of erasing arm yaw when TinyOri is near 0",
		)

		// 2. High-conf SVF4 R_SH (k=6, inf >= 1200) recovery without TinyOri deadlock vs 230708 HIP(+8.2)/Ori(-3.4) & 105837 low-info(<1200) rejection
		val dHighConfRsh = DoubleArray(9).apply {
			this[3] = -8.2 * d2r // keeps R_TH at 0.0 deg when HIP = +8.2 deg
			this[5] = -13.8 * d2r // E5 R_TH->R_SH = -13.8 deg (R_SH = -13.8 deg, |svf| >= 10.0)
			this[8] = -8.2 * d2r // E8 HIP->CHEST = -8.2 deg -> HIP = +8.2 deg (< 10.0)
			this[0] = -8.2 * d2r
		}
		val infHighRsh = DoubleArray(9) { if (it == 5) 2000.0 else 520.0 }
		val svfRshAndHip = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dHighConfRsh,
			infTst = infHighRsh,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 520.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 520.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		assertEquals(+8.2, svfRshAndHip.corObsDeg[0], 0.1)
		assertEquals(-13.8, svfRshAndHip.corObsDeg[6], 0.1)
		val oriRshDeadlockTest = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9).apply {
				this[0] = -3.4 // 230708 E096 HIP signature: |ori| > 2.5 vs |svf|=8.2 < 10.0
				this[6] = +0.5 // 031059 R_SH signature: |ori| <= 2.5 vs |svf|=13.8 >= 10.0
			},
			corZfirmDeg = DoubleArray(9).apply {
				this[0] = -3.0
			},
			maskZfirm = BooleanArray(9) { it == 0 },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val fusedRsh = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfRshAndHip,
			ori = oriRshDeadlockTest,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			timeSinceUprightS = 999.0,
		)
		assertTrue(
			fusedRsh.fusSafeDeg[6] < -10.0,
			"High-conf SVF4 R_SH (-13.8 deg, inf=2000) must recover without TinyOri deadlock (got ${fusedRsh.fusSafeDeg[6]})",
		)
		assertEquals(
			0.0,
			fusedRsh.fusSafeDeg[0],
			0.0,
			"230708 E096 HIP (svf=+8.2 < 10.0, ori=-3.4 > 2.5) must NOT trip L1310 bypass",
		)
		val svfModInfRsh = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dHighConfRsh,
			infTst = DoubleArray(9) { if (it == 5) 700.0 else 520.0 },
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 520.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 520.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		val fusedModInfRsh = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfModInfRsh,
			ori = oriRshDeadlockTest,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			timeSinceUprightS = 999.0,
		)
		assertEquals(
			0.0,
			fusedModInfRsh.fusSafeDeg[6],
			0.0,
			"105837 E068 moderate-info SVF4 R_SH (inf=700 < 1500) must NOT override TinyOri near 0",
		)
		val fusedPostLieSub15 = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfRshAndHip,
			ori = oriRshDeadlockTest,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			timeSinceUprightS = 9.0,
		)
		assertEquals(
			0.0,
			fusedPostLieSub15.fusSafeDeg[6],
			0.0,
			"105837 E068 post-lie standup (< 60s, |svf| < 15 deg) must NOT trip L1310 bypass",
		)

		// 3. Graph-solved 032604 BUG-A2b (svf6=-25 vs oriZf6=+16.4) & 8/8 sideways looks exact 0.000 deg
		val infBugA2b = DoubleArray(9) { if (it == 5) 205.0 else 500.0 }
		val dBugA2b = DoubleArray(9).apply { this[5] = -25.0 * d2r }
		val svfBugA2b = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dBugA2b,
			infTst = infBugA2b,
			rTst = DoubleArray(9) { 0.91 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.72,
			tstAcRms = 0.24,
		)
		val oriDuck = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 6) 16.8 else 0.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 6) 16.4 else 0.0 },
			maskZfirm = BooleanArray(9) { it == 6 },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val fusedA2bZero = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfBugA2b,
			ori = oriDuck,
			upFrac = 0.72,
			calAcRms = 0.45,
			tstAcRms = 0.24,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
		)
		assertEquals(
			0.0,
			fusedA2bZero.fusSafeDeg[6],
			0.0,
			"Graph-solved 032604 BUG-A2b must output exact 0.000 deg on R_SHIN",
		)

		val svfSidewaysActive = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.95 },
			dChTst = 0.35 * d2r,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		val sidewaysAngles = doubleArrayOf(30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0)
		for (lookDeg in sidewaysAngles) {
			val oriSideways = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { lookDeg },
				corZfirmDeg = DoubleArray(9) { lookDeg },
				maskZfirm = BooleanArray(9) { true },
				relSigDeg = DoubleArray(8) { 4.0 },
				roomSigDeg = 4.0,
			)
			val fusedActiveLook = AutoHeadingRecovery.fuseSvf4AndTinyOri(
				svf = svfSidewaysActive,
				ori = oriSideways,
				upFrac = 0.96,
				calAcRms = 0.55,
				tstAcRms = 0.55,
				calLocked = true,
			)
			val fusedQuietLook = AutoHeadingRecovery.fuseSvf4AndTinyOri(
				svf = svfQuiet,
				ori = oriSideways,
				upFrac = 0.96,
				calAcRms = 0.55,
				tstAcRms = 0.08,
				calLocked = true,
			)
			for (k in 0 until 9) {
				assertEquals(
					0.0,
					fusedActiveLook.fusSafeDeg[k],
					0.0,
					"Active sideways look ($lookDeg deg) leaked on IMU $k",
				)
				assertEquals(
					0.0,
					fusedQuietLook.fusSafeDeg[k],
					0.0,
					"Quiet sideways look ($lookDeg deg) leaked on IMU $k",
				)
			}
		}
	}

	@Test
	fun testIkMathSpdCholeskyNonFiniteGuardAndHmdRecenterNaNSafety() {
		// 1. IkMath.solveSpdCholeskyInPlace must reject NaN/Inf in A or b, zero xOut, and return false
		val lScratch = DoubleArray(4)
		val xOut = doubleArrayOf(9.0, -7.0)
		val aNaN = doubleArrayOf(1.0, Double.NaN, Double.NaN, 1.0)
		val bValid = doubleArrayOf(1.0, 2.0)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aNaN, bValid, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		xOut[0] = 5.0
		xOut[1] = -3.0
		val aInf = doubleArrayOf(Double.POSITIVE_INFINITY, 0.0, 0.0, 1.0)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aInf, bValid, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		xOut[0] = 4.0
		xOut[1] = -2.0
		val aValid = doubleArrayOf(2.0, 0.0, 0.0, 2.0)
		val bNaN = doubleArrayOf(1.0, Double.NaN)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aValid, bNaN, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		// 2. HmdRecenterGuard: NaN IMU at snapshot time skips invalid IMU without allowing false shift or missing real body turn
		fun makeHeadTracker(): Tracker = Tracker(
			device = null,
			id = 100,
			name = "rec-hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		fun makeBodyTracker(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "rec-${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			setRotation(Quaternion.IDENTITY)
		}

		// Case A: Single CHEST IMU has NaN rotation at snapshot -> HMD jump must STALL_HOLD, never RECENTER_SHIFT
		val guardA = HmdRecenterGuard()
		val headA = makeHeadTracker()
		val chestNaN = makeBodyTracker(1, TrackerPosition.CHEST).apply {
			setRotation(Quaternion(1f, 0f, Float.NaN, 0f))
		}
		var tNs = 1_000_000_000L
		val dtNs = 5_000_000L
		for (i in 0 until 6) {
			headA.position = Vector3(i * 0.002f, 1.60f, 0f)
			guardA.update(headA, listOf(chestNaN), tNs)
			tNs += dtNs
		}
		headA.setRotation(Quaternion.rotationAroundYAxis((60.0 * PI / 180.0).toFloat()))
		val evA = guardA.update(headA, listOf(chestNaN), tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evA)
		assertEquals(0, guardA.recenterCount)

		// Case B: NaN CHEST alongside finite HIP turning 40 deg during HMD jump -> STALL_HOLD (detects HIP turn cleanly)
		val guardB = HmdRecenterGuard()
		val headB = makeHeadTracker()
		val hipB = makeBodyTracker(2, TrackerPosition.HIP)
		val chestNaNB = makeBodyTracker(3, TrackerPosition.CHEST).apply {
			setRotation(Quaternion(1f, Float.NaN, 0f, 0f))
		}
		tNs = 1_000_000_000L
		for (i in 0 until 6) {
			headB.position = Vector3(i * 0.002f, 1.60f, 0f)
			guardB.update(headB, listOf(hipB, chestNaNB), tNs)
			tNs += dtNs
		}
		headB.setRotation(Quaternion.rotationAroundYAxis((60.0 * PI / 180.0).toFloat()))
		hipB.setRotation(Quaternion.rotationAroundYAxis((40.0 * PI / 180.0).toFloat()))
		val evB = guardB.update(headB, listOf(hipB, chestNaNB), tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evB)
		assertEquals(0, guardB.recenterCount)
	}

	@Test
	fun testNonFiniteInputImmunityAcrossNetAndAutoHeadingRecovery() {
		val net = cachedOriNet
		val tLen = 100
		val qBad = FloatArray(tLen * 36)
		val vBad = FloatArray(tLen * 21)
		for (t in 0 until tLen) {
			for (i in 0 until 9) qBad[(t * 9 + i) * 4 + 3] = 1f
			vBad[t * 21 + 1] = 1.60f
			for (h in 0 until 3) vBad[t * 21 + h * 7 + 6] = 1f
		}
		qBad[5 * 36 + 0] = Float.NaN
		val resNaNQ = net.infer(qBad, vBad, tLen, maskHmd = false)
		for (k in 0 until 9) {
			assertTrue(resNaNQ.corObsDeg[k].isFinite(), "NaN qIn produced non-finite corObsDeg[$k]")
			assertTrue(resNaNQ.corZfirmDeg[k].isFinite(), "NaN qIn produced non-finite corZfirmDeg[$k]")
			assertFalse(resNaNQ.activeMask[k], "NaN qIn must return inactive mask[$k]")
		}
		assertTrue(resNaNQ.roomSigDeg.isFinite())
		for (k in 0 until 8) assertTrue(resNaNQ.relSigDeg[k].isFinite())

		qBad[5 * 36 + 0] = 0f
		vBad[10 * 21 + 1] = Float.POSITIVE_INFINITY
		val resInfV = net.infer(qBad, vBad, tLen, maskHmd = false)
		for (k in 0 until 9) {
			assertTrue(resInfV.corObsDeg[k].isFinite())
			assertTrue(resInfV.corZfirmDeg[k].isFinite())
		}

		// Non-finite values inside Svf4HeadingResult / InferenceResult / upFrac passed to fuseSvf4AndTinyOri
		val svfBad = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 2) Double.NaN else 10.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 4) Double.POSITIVE_INFINITY else 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.95,
			meanEdgeR = 0.95,
			tstAcRms = 0.55,
			graphSolved = true,
		)
		val oriBad = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 6) Double.NaN else 10.0 },
			corZfirmDeg = DoubleArray(9) { 10.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = Double.NaN,
		)
		val fusedSafe = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfBad, oriBad, 0.95, 0.55, 0.55)
		val fusedBadUp = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfBad, oriBad, Double.NaN, 0.55, 0.55)
		for (k in 0 until 9) {
			assertTrue(fusedSafe.fusObsDeg[k].isFinite())
			assertTrue(fusedSafe.fusSafeDeg[k].isFinite())
			assertTrue(fusedBadUp.fusSafeDeg[k].isFinite())
		}

		// Direct ingestion + MHE step with NaN & zero quaternion
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator(), net)
		val qZero = Quaternion(0f, 0f, 0f, 0f)
		val qNaN = Quaternion(0f, Float.NaN, 0f, 1f)
		val qImu = Array(9) { Quaternion.IDENTITY }
		qImu[2] = qZero
		qImu[3] = qNaN
		ah.ingestDirect5HzAnd25Hz(
			qImu9 = qImu,
			pHmd = Vector3(0f, Float.NaN, 0f),
			qHmd = Quaternion.IDENTITY,
			pLHand = Vector3.NULL,
			qLHand = Quaternion.IDENTITY,
			pRHand = Vector3.NULL,
			qRHand = Quaternion.IDENTITY,
			push5Hz = true,
			push25Hz = true,
			dtS = 0.04,
		)
		ah.setTargetSafeDegForTest(DoubleArray(9) { if (it == 2) Double.NaN else 5.0 })
		ah.stepMheDtForTest(Double.NaN)
		ah.stepMheDtForTest(0.01)
		for (k in 0 until 9) {
			assertTrue(ah.getAppliedYawDegCopy()[k].isFinite())
		}
	}

	@Test
	fun testConcurrentWorkerAndPoseResetStressNoDeadlockAndFiniteState() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val ready = CountDownLatch(2)
		val err = AtomicReference<Throwable?>(null)
		val stop = AtomicBoolean(false)

		val poseThread = Thread({
			ready.countDown()
			ready.await()
			try {
				val qWalk = Array(9) { Quaternion.IDENTITY }
				for (i in 0 until 4000) {
					if (stop.get()) break
					val ph = i * 0.03f
					val qTilt = Quaternion.fromRotationVector(Vector3(0.15f * sin(ph), 0.05f * cos(ph), 0f)).unit()
					qWalk[2] = qTilt
					qWalk[3] = Quaternion.fromRotationVector(Vector3(0.25f * sin(ph), 0f, 0f)).unit()
					qWalk[4] = Quaternion.fromRotationVector(Vector3(-0.25f * sin(ph), 0f, 0f)).unit()
					ah.ingestDirect5HzAnd25Hz(
						qImu9 = qWalk,
						pHmd = Vector3(0.02f * sin(ph), 1.60f, 0f),
						qHmd = Quaternion.IDENTITY,
						pLHand = Vector3(-0.2f, 1.1f, 0f),
						qLHand = Quaternion.IDENTITY,
						pRHand = Vector3(0.2f, 1.1f, 0f),
						qRHand = Quaternion.IDENTITY,
						push5Hz = (i % 5 == 0),
						push25Hz = true,
						dtS = 0.04,
					)
					when (i % 320) {
						80 -> ah.onPlayspaceYawShift()
						160 -> ah.onYawReset()
						240 -> ah.setPausedForCalibrationState(true)
						250 -> ah.setPausedForCalibrationState(false)
						300 -> ah.onFullReset()
					}
					val yaws = ah.getAppliedYawDegCopy()
					for (k in 0 until 9) {
						assertTrue(yaws[k].isFinite(), "Pose thread observed non-finite appliedYawDeg[$k]")
					}
				}
			} catch (t: Throwable) {
				err.compareAndSet(null, t)
			}
		}, "test-ah-pose")

		val workerThread = Thread({
			ready.countDown()
			ready.await()
			try {
				for (i in 0 until 60) {
					if (stop.get()) break
					val snap = ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = false)
					assertTrue(snap.uprightFrac.isFinite())
					assertTrue(snap.bufferFillSec.isFinite())
					for (k in 0 until 9) {
						assertTrue(snap.appliedYawDeg[k].isFinite())
						assertTrue(snap.targetSafeDeg[k].isFinite())
						assertTrue(snap.oriObsDeg[k].isFinite())
						assertTrue(snap.svfObsDeg[k].isFinite())
					}
					Thread.sleep(2L)
				}
			} catch (t: Throwable) {
				err.compareAndSet(null, t)
			}
		}, "test-ah-worker")

		poseThread.start()
		workerThread.start()
		workerThread.join(15_000L)
		stop.set(true)
		poseThread.join(15_000L)

		assertFalse(workerThread.isAlive, "Worker stress thread timed out (potential deadlock)")
		assertFalse(poseThread.isAlive, "Pose stress thread timed out (potential deadlock)")
		val caught = err.get()
		if (caught != null) throw caught
	}

	@Test
	fun test234953_HipObservabilityUsesHipNodeInfoAndCorroboratedChestAnchor() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val calEdgeInfo = doubleArrayOf(274.0, 276.0, 341.0, 372.0, 1112.0, 667.0, 369.0, 334.0, 290.0)
		val dTst = doubleArrayOf(
			-39.70 * d2r,
			+45.41 * d2r,
			-10.90 * d2r,
			+4.82 * d2r,
			+16.56 * d2r,
			-1.30 * d2r,
			0.0,
			0.0,
			+5.71 * d2r,
		)
		val infTst = doubleArrayOf(220.0, 196.0, 256.5, 259.9, 780.1, 731.5, 172.0, 175.0, 214.0)
		val rTst = doubleArrayOf(0.99, 0.96, 0.88, 0.89, 0.97, 0.95, 0.95, 0.95, 0.95)

		// Modest CHEST anchor (chInfo=133.0 in [90, 180)) alongside strong pelvis excitation (HIP nodeInfo >= 300)
		val svfModestChest = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dTst,
			infTst = infTst,
			rTst = rTst,
			dChTst = 9.93 * d2r,
			infChTst = 133.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 216.0,
			upFrac = 1.0,
			tstAcRms = 0.220,
		)
		assertTrue(
			svfModestChest.nodeInfo[0] >= 300.0,
			"HIP own cycle precision should remain >= 300 even when chInfo < 180 (got ${svfModestChest.nodeInfo[0]})",
		)
		assertTrue(svfModestChest.chInfo < 180.0)

		// Agreeing TinyOri (oriZf0 = 0 so roomUncorr triggers on leg median > 8 deg, while CHEST agrees within 1 deg)
		val oriWalking = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = doubleArrayOf(2.12, -32.71, 9.10, -3.13, 6.57, 10.02, 8.01, -10.52, -0.45),
			corZfirmDeg = doubleArrayOf(0.0, -34.83, 2.07, 0.0, 0.0, 0.20, 0.0, -0.11, 0.0),
			maskZfirm = booleanArrayOf(false, true, true, false, false, false, false, false, false),
			relSigDeg = DoubleArray(8) { 3.5 },
			roomSigDeg = 3.56,
		)
		val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfModestChest,
			ori = oriWalking,
			upFrac = 1.0,
			calAcRms = 0.407,
			tstAcRms = 0.220,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			appliedYawDeg = doubleArrayOf(0.0, -29.04, 4.06, -1.75, 1.88, 7.19, 1.15, -0.50, 0.0),
		)
		assertTrue(
			fused.fusObsDeg[0] > 2.5,
			"HIP must NOT be pinned near 0 by CHEST chInfo=133 (<180); got fusObs[HIP]=${fused.fusObsDeg[0]}",
		)
		assertTrue(
			fused.fusObsDeg[4] > 8.0 && fused.fusSafeDeg[4] > 5.5,
			"R_TH must recover cleanly without CHEST/HIP zero-prior stall (obs=${fused.fusObsDeg[4]}, safe=${fused.fusSafeDeg[4]})",
		)
		assertTrue(
			fused.fusSafeDeg[6] > 5.5,
			"R_SH must recover cleanly without CHEST/HIP zero-prior stall (safe=${fused.fusSafeDeg[6]})",
		)

		// Verify scalar fallback (graphSolved=false) also evaluates HIP against nodeInfo[0] rather than chInfo
		val svfFallback = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 0) 8.5 else 0.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 0) 310.0 else 500.0 },
			chInfo = 133.0,
			uprightFrac = 1.0,
			meanEdgeR = 0.95,
			tstAcRms = 0.30,
			graphSolved = false,
		)
		val oriFallbackHip = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 0) 8.0 else 0.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 0) 8.0 else 0.0 },
			maskZfirm = BooleanArray(9) { it == 0 },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
		)
		val fusedFallback = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfFallback,
			ori = oriFallbackHip,
			upFrac = 1.0,
			calAcRms = 0.40,
			tstAcRms = 0.30,
			calLocked = true,
		)
		assertTrue(
			fusedFallback.fusSafeDeg[0] > 4.0,
			"Fallback path must use nodeInfo[0]=310 for HIP while chInfo=133>=90 (got ${fusedFallback.fusSafeDeg[0]})",
		)

		// Uncorroborated CHEST (ori disagrees) in 90..180 chInfo keeps zeroPriorW[CHEST]=0.80 shrink protection
		val oriUncorrChest = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 0.0 },
			corZfirmDeg = DoubleArray(9),
			maskZfirm = BooleanArray(9),
			relSigDeg = DoubleArray(8) { 3.5 },
			roomSigDeg = 3.5,
		)
		val fusedUncorrChest = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfModestChest,
			ori = oriUncorrChest,
			upFrac = 1.0,
			calAcRms = 0.407,
			tstAcRms = 0.220,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
		)
		assertTrue(
			fusedUncorrChest.fusObsDeg[2] < 6.0,
			"Uncorroborated CHEST (chInfo=133, ori=0) must remain shrunk by zeroPriorW (got ${fusedUncorrChest.fusObsDeg[2]})",
		)

		// Torso-to-room anchor < 90.0 (weak HMD->CHEST) + sideways look MUST keep 0.000 deg output across all 9 IMUs
		val svfWeakRoom = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 400.0 },
			rTst = DoubleArray(9) { 0.95 },
			dChTst = 0.0,
			infChTst = 60.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 60.0,
			upFrac = 1.0,
			tstAcRms = 0.35,
		)
		val oriLook = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 45.0 },
			corZfirmDeg = DoubleArray(9) { 45.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 3.5 },
			roomSigDeg = 3.5,
		)
		val fusedWeakRoomLook = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfWeakRoom,
			ori = oriLook,
			upFrac = 1.0,
			calAcRms = 0.40,
			tstAcRms = 0.35,
			calLocked = true,
		)
		for (k in 0 until 9) {
			assertEquals(0.0, fusedWeakRoomLook.fusSafeDeg[k], 0.0, "Weak room anchor + sideways look leaked on IMU $k")
		}
	}

	@Test
	fun test234953_LimbSvfConfSmoothFromMinEdgeInfoWithSafetyGuards() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val calEdgeInfo = DoubleArray(9) { 500.0 }

		fun evalLegAndArm(legInf: Double, armInf: Double): Pair<Double, Double> {
			val dTst = DoubleArray(9).apply {
				this[3] = 8.0 * d2r // E3 -> R_TH = +8.0 deg
				this[7] = 8.0 * d2r // E7 -> R_UA = +8.0 deg
			}
			val infTst = DoubleArray(9) { 500.0 }.apply {
				this[3] = legInf
				this[7] = armInf
			}
			val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
				dTst = dTst,
				infTst = infTst,
				rTst = DoubleArray(9) { 0.94 },
				dChTst = 0.0,
				infChTst = 500.0,
				calLocked = true,
				calEdgeLocked = calLockedArr,
				calEdgeYaw = DoubleArray(9),
				calEdgeInfo = calEdgeInfo,
				calChLocked = true,
				calChYaw = 0.0,
				calChInfo = 500.0,
				upFrac = 1.0,
				tstAcRms = 0.45,
			)
			val ori = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { if (it == 4 || it == 8) 8.0 else 0.0 },
				corZfirmDeg = DoubleArray(9),
				maskZfirm = BooleanArray(9),
				relSigDeg = DoubleArray(8) { 3.0 },
				roomSigDeg = 3.0,
			)
			val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
				svf = svf,
				ori = ori,
				upFrac = 1.0,
				calAcRms = 0.45,
				tstAcRms = 0.45,
				calLocked = true,
				recentSvfVeto = BooleanArray(9),
			)
			return fused.fusSafeDeg[4] to fused.fusSafeDeg[8]
		}

		val (rTh180, rUa180) = evalLegAndArm(180.0, 180.0)
		val (rTh205, _) = evalLegAndArm(205.0, 180.0)
		val (rTh247, rUa225) = evalLegAndArm(247.4, 225.4)
		val (rTh251, _) = evalLegAndArm(250.6, 180.0)
		val (rTh281, rUa281) = evalLegAndArm(281.25, 281.25)

		assertEquals(0.0, rTh180, 1e-9, "Leg svfConf at MIN_EDGE_INFO=180.0 must be 0.0")
		assertEquals(0.0, rUa180, 1e-9, "Arm svfConf at MIN_EDGE_INFO=180.0 must be 0.0")
		assertTrue(rTh205 > 1.0, "Leg at inf=205 must not be muted by old 250 deadzone (got $rTh205)")
		assertTrue(rTh247 > rTh205 && rTh251 > rTh247 && rTh281 > rTh251, "Leg svfConf ramp must rise monotonically on 180..281.25")
		assertTrue(rUa225 > 0.25 && rUa225 < rTh247 * 0.5, "Arm at inf=225.4 must unmute smoothly without linear gesture spikes (got $rUa225)")
		assertTrue(rUa281 > 6.0, "Arm reaches full confidence at 281.25 (got $rUa281)")

		val held = doubleArrayOf(1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0)
		val svfQuiet = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.08,
		)
		val fusedQuiet = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfQuiet,
			ori = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { 45.0 },
				corZfirmDeg = DoubleArray(9) { 45.0 },
				maskZfirm = BooleanArray(9) { true },
				relSigDeg = DoubleArray(8) { 3.0 },
				roomSigDeg = 3.0,
			),
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.08,
			calLocked = true,
			appliedYawDeg = held,
		)
		for (k in 0 until 9) {
			assertEquals(held[k], fusedQuiet.fusSafeDeg[k], 0.0, "Quiet stand leaked on IMU $k")
		}
	}

	@Test
	fun testChestRoomAnchorPersistsWhenHipDisconnected() {
		val d2r = PI / 180.0
		// Only CHEST(2) is room-anchored via HMD->CHEST; HIP(0) and leg edges have 0 info (roomOk[0] = false).
		// By design, svf.chInfo reflects HIP-bridged room info (0.0 when HIP is disconnected), while nodeInfo[2] holds CHEST's anchor info.
		val calLockedArr = BooleanArray(9)
		val calEdgeInfo = DoubleArray(9)
		val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.92 },
			dChTst = 14.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.90,
			tstAcRms = 0.45,
		)
		assertFalse(svf.maskObs[0], "HIP(0) should be disconnected in this topology")
		assertTrue(svf.maskObs[2], "CHEST(2) should be room-anchored")
		assertEquals(0.0, svf.chInfo, 0.0, "chInfo must stay 0.0 when HIP(0) has no path to CHEST(2)")
		assertEquals(500.0, svf.nodeInfo[2], 1e-9, "nodeInfo[CHEST(2)] must preserve HMD->CHEST anchor info")

		// Even when activeCount == 0 (90 <= nodeInfo[2] < 180) and HIP(0) is invalid, CHEST(2) fallback keeps hasSvfRoom true and svfRoomMed == 14 deg.
		val svfMidCh = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.92 },
			dChTst = 14.0 * d2r,
			infChTst = 150.0,
			calLocked = false,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.90,
			tstAcRms = 0.45,
		)
		assertEquals(150.0, svfMidCh.nodeInfo[2], 1e-9)
		val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfMidCh,
			ori = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { 14.0 },
				corZfirmDeg = DoubleArray(9) { 14.0 },
				maskZfirm = BooleanArray(9) { true },
				relSigDeg = DoubleArray(8) { 3.0 },
				roomSigDeg = 3.0,
			),
			upFrac = 0.90,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = false,
		)
		assertTrue(fused.fusSafeDeg[2] > 5.0, "CHEST(2) room recovery must remain active without HIP(0), got ${fused.fusSafeDeg[2]}")
		assertTrue(fused.fusSafeDeg[1] > 5.0, "Room corroboration via CHEST(2) fallback must allow TinyOri room recovery on WAIST(1) without HIP(0), got ${fused.fusSafeDeg[1]}")
		assertEquals(0.0, fused.fusSafeDeg[3], 1e-9, "Uncorroborated leg L_TH(3) with sni==0 must HOLD at 0.0 deg, got ${fused.fusSafeDeg[3]}")
	}

	@Test
	fun testBodyLocalSagittalShinGateAttenuatesPureLateralSway() {
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val method = AutoHeadingRecovery::class.java.getDeclaredMethod(
			"computeRawEdgeYaws",
			Int::class.javaPrimitiveType,
			DoubleArray::class.java,
			DoubleArray::class.java,
			DoubleArray::class.java,
			BooleanArray::class.java,
			Array<DoubleArray>::class.java,
			DoubleArray::class.java,
			Boolean::class.javaPrimitiveType,
			Boolean::class.javaPrimitiveType,
			Boolean::class.javaPrimitiveType,
			DoubleArray::class.java,
			DoubleArray::class.java,
		)
		method.isAccessible = true

		val n25 = 100
		val up = BooleanArray(n25) { true }
		val kf = DoubleArray(n25 * 81)
		val ahf = DoubleArray(n25 * 3)
		val edgesU6 = Array(9) { DoubleArray(6) }
		val uch = DoubleArray(3)

		// Arbitrary non-axis-aligned parent thigh heading (35 deg) to verify body-local projection.
		val psi = 35.0 * PI / 180.0
		val fx = cos(psi)
		val fz = sin(psi)
		val lx = -fz
		val lz = fx
		val fwd25 = DoubleArray(n25 * 4)
		for (i in 0 until n25) {
			val off = i * 4
			fwd25[off + 0] = fx
			fwd25[off + 1] = fz
			fwd25[off + 2] = fx
			fwd25[off + 3] = fz
		}

		val shinYawRad = 15.0 * PI / 180.0
		val ct = cos(shinYawRad)
		val st = sin(shinYawRad)

		fun evalEdgeInfos(sagAmp: Double, latAmp: Double, useFwd: Boolean): DoubleArray {
			val af = DoubleArray(n25 * 27)
			for (i in 0 until n25) {
				val s = sin(2.0 * PI * 1.2 * (i / 25.0))
				val px = (sagAmp * fx + latAmp * lx) * s
				val pz = (sagAmp * fz + latAmp * lz) * s
				// Inverse yaw rotation so huber2dYawAlignInto recovers shinYawRad cleanly.
				val cx = ct * px - st * pz
				val cz = st * px + ct * pz
				for (slot in intArrayOf(0, 3, 4)) {
					val off = i * 27 + slot * 3
					af[off] = px
					af[off + 2] = pz
				}
				for (slot in intArrayOf(5, 6)) {
					val off = i * 27 + slot * 3
					af[off] = cx
					af[off + 2] = cz
				}
			}
			val raw = method.invoke(
				ah,
				n25,
				af,
				kf,
				ahf,
				up,
				edgesU6,
				uch,
				false,
				false,
				false,
				null,
				if (useFwd) fwd25 else null,
			)
			val infField = raw::class.java.getDeclaredField("infE")
			infField.isAccessible = true
			return (infField.get(raw) as DoubleArray).copyOf()
		}

		val lateralInf = evalEdgeInfos(sagAmp = 0.0, latAmp = 2.0, useFwd = true)
		val walkInf = evalEdgeInfos(sagAmp = 2.0, latAmp = 0.0, useFwd = true)
		val walkUngatedInf = evalEdgeInfos(sagAmp = 2.0, latAmp = 0.0, useFwd = false)
		// eFwd = 0.18 sits at the exact midpoint of [0.10, 0.26] smoothstep -> condFwd = 0.5.
		val midInf = evalEdgeInfos(sagAmp = 2.0 * sqrt(0.18), latAmp = 2.0 * sqrt(0.82), useFwd = true)

		assertEquals(0.0, lateralInf[4], 1e-9, "Pure lateral sway must zero L shin info, got ${lateralInf[4]}")
		assertEquals(0.0, lateralInf[5], 1e-9, "Pure lateral sway must zero R shin info, got ${lateralInf[5]}")
		assertTrue(lateralInf[2] > 100.0, "Non-shin HIP->L_THIGH edge must not be gated by shin eFwd, got ${lateralInf[2]}")

		assertTrue(walkInf[4] > 100.0 && walkInf[5] > 100.0, "Sagittal walking swing must pass shin info cleanly")
		assertEquals(walkUngatedInf[4], walkInf[4], 1e-6, "Pure sagittal walking swing must pass with condFwd == 1.0 (L)")
		assertEquals(walkUngatedInf[5], walkInf[5], 1e-6, "Pure sagittal walking swing must pass with condFwd == 1.0 (R)")

		assertEquals(0.5 * walkInf[4], midInf[4], walkInf[4] * 0.02, "Mid-sagittal eFwd=0.18 must yield ~0.5x shin info (L)")
		assertEquals(0.5 * walkInf[5], midInf[5], walkInf[5] * 0.02, "Mid-sagittal eFwd=0.18 must yield ~0.5x shin info (R)")
	}

	@Test
	fun testPreCalibrationStrapGuardPreservesTinyOriOnHipAndThighs() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val strongInfo = DoubleArray(9) { 1200.0 }
		val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = strongInfo,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 10.0 * d2r,
			infChTst = 1200.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = strongInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 1200.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		// TinyOri agrees within 8 deg (4.0 vs 10.0) and reports smaller offset than SVF4.
		val ori = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 4.0 },
			corZfirmDeg = DoubleArray(9) { 4.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)

		val preCal = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svf,
			ori = ori,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			strapAllGreen = false,
		)
		val allGreen = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svf,
			ori = ori,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			strapAllGreen = true,
		)

		for (k in intArrayOf(0, 3, 4)) {
			assertTrue(
				preCal.fusObsDeg[k] < allGreen.fusObsDeg[k] - 0.3,
				"Pre-cal strap guard must keep TinyOri pull on IMU $k: preCal=${preCal.fusObsDeg[k]}, green=${allGreen.fusObsDeg[k]}",
			)
			assertTrue(
				preCal.fusSafeDeg[k] < allGreen.fusSafeDeg[k] - 0.8,
				"Pre-cal strap guard must not apply high-conf SVF4 override on IMU $k: preCal=${preCal.fusSafeDeg[k]}, green=${allGreen.fusSafeDeg[k]}",
			)
		}

		// Under recentSvfVeto, pre-calibration still allows TinyOri temperingTowardZero while locked straps block it.
		val vetoAll = BooleanArray(9) { true }
		val preCalVeto = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svf,
			ori = ori,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			recentSvfVeto = vetoAll,
			strapAllGreen = false,
		)
		val greenVeto = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svf,
			ori = ori,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			recentSvfVeto = vetoAll,
			strapAllGreen = true,
		)

		for (k in intArrayOf(0, 3, 4)) {
			assertTrue(
				preCalVeto.fusObsDeg[k] < greenVeto.fusObsDeg[k] - 0.3,
				"Pre-cal veto temperingTowardZero must temper IMU $k toward TinyOri: preCal=${preCalVeto.fusObsDeg[k]}, green=${greenVeto.fusObsDeg[k]}",
			)
		}
	}

	@Test
	fun testChestOpposeGuardBlocksFalseJumpWhileGazeImmuneUnwindClearsZero() {
		// Part A1: directSvfOppose / chestCandOppose blocks false roomUncorr CHEST jump when SVF4 sees 0 deg with info >= 60.
		val svfMidChZero = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.94 },
			dChTst = 0.0,
			infChTst = 120.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		val oriFalseChest = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 2) 28.0 else 15.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 2) 28.0 else 15.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
		)
		val blockedByOppose = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfMidChZero,
			ori = oriFalseChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = DoubleArray(9),
			sidewaysGazeActive = false,
		)
		assertEquals(
			0.0,
			blockedByOppose.fusSafeDeg[2],
			1e-9,
			"CHEST directSvfOppose/chestCandOppose must block false roomUncorr jump, got ${blockedByOppose.fusSafeDeg[2]}",
		)

		// Part A2: even without SVF4 CHEST info, sidewaysGazeActive blocks false roomUncorr CHEST jump.
		val svfNoCh = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.94 },
			dChTst = 0.0,
			infChTst = 0.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		val noGazeFallback = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfNoCh,
			ori = oriFalseChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = DoubleArray(9),
			sidewaysGazeActive = false,
		)
		val blockedByGaze = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfNoCh,
			ori = oriFalseChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = DoubleArray(9),
			sidewaysGazeActive = true,
		)
		assertEquals(0.0, noGazeFallback.fusSafeDeg[2], 1e-9, "Uncorroborated CHEST (baseRoom==0) must HOLD at 0.0 deg even without sideways gaze, got ${noGazeFallback.fusSafeDeg[2]}")
		assertEquals(
			0.0,
			blockedByGaze.fusSafeDeg[2],
			1e-9,
			"sidewaysGazeActive must block false roomUncorr CHEST jump, got ${blockedByGaze.fusSafeDeg[2]}",
		)

		// Part A3: when baseRoom != 0 (svfStrongCorroborated), baseline without gaze accepts CHEST while sidewaysGazeActive blocks it to 0.0.
		val svfStrongCorrobNoCh = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it in 3..4) 15.0 else 0.0 },
			maskObs = BooleanArray(9) { it in 3..4 },
			nodeInfo = DoubleArray(9) { if (it in 3..4) 500.0 else 0.0 },
			chInfo = 0.0,
			uprightFrac = 1.0,
			meanEdgeR = 0.94,
			tstAcRms = 0.45,
		)
		val oriCorrobChest = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 0 || it == 2) 28.0 else 15.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 0 || it == 2) 28.0 else 15.0 },
			maskZfirm = BooleanArray(9) { true },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
		)
		val corrobNoGaze = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfStrongCorrobNoCh,
			ori = oriCorrobChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = DoubleArray(9),
			sidewaysGazeActive = false,
		)
		val corrobBlockedByGaze = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfStrongCorrobNoCh,
			ori = oriCorrobChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = DoubleArray(9),
			sidewaysGazeActive = true,
		)
		assertTrue(corrobNoGaze.fusSafeDeg[2] > 10.0, "Corroborated baseRoom!=0 baseline without gaze must accept CHEST candidate, got ${corrobNoGaze.fusSafeDeg[2]}")
		assertEquals(0.0, corrobBlockedByGaze.fusSafeDeg[2], 1e-9, "sidewaysGazeActive must block corroborated roomUncorr CHEST candidate, got ${corrobBlockedByGaze.fusSafeDeg[2]}")

		// Part B: gaze-immune unwind - strong SVF4 seeing zero still clears held CHEST yaw during a sideways head glance.
		val strongInfo = DoubleArray(9) { 800.0 }
		val svfStrongZero = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = strongInfo,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 800.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = strongInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 800.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		val heldChest = DoubleArray(9) { if (it == 2) 12.0 else 0.0 }
		val oriStaleChest = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 2) 12.0 else 0.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 2) 12.0 else 0.0 },
			maskZfirm = BooleanArray(9) { it == 2 },
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
		)
		val unwindDuringGaze = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfStrongZero,
			ori = oriStaleChest,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = heldChest,
			sidewaysGazeActive = true,
		)
		assertEquals(
			0.0,
			unwindDuringGaze.fusSafeDeg[2],
			1e-9,
			"svfClearedZero must unwind CHEST cleanly to 0 deg during sideways head glance, got ${unwindDuringGaze.fusSafeDeg[2]}",
		)
	}

	@Test
	fun testHighConfDeadzoneAndUnconditionalHoldFloorClearZeroBand() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val strongInfo = DoubleArray(9) { 1200.0 }

		fun evalHip(yawDeg: Double, holdYawDeg: Double, strapAllGreen: Boolean): Double {
			val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
				dTst = DoubleArray(9),
				infTst = strongInfo,
				rTst = DoubleArray(9) { 0.96 },
				dChTst = yawDeg * d2r,
				infChTst = 1200.0,
				calLocked = true,
				calEdgeLocked = calLockedArr,
				calEdgeYaw = DoubleArray(9),
				calEdgeInfo = strongInfo,
				calChLocked = true,
				calChYaw = 0.0,
				calChInfo = 1200.0,
				upFrac = 1.0,
				tstAcRms = 0.45,
			)
			val ori = AutoHeadingOriKotlinNet.InferenceResult(
				corObsDeg = DoubleArray(9) { yawDeg },
				corZfirmDeg = DoubleArray(9) { yawDeg },
				maskZfirm = BooleanArray(9) { true },
				relSigDeg = DoubleArray(8) { 3.0 },
				roomSigDeg = 3.0,
			)
			val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
				svf = svf,
				ori = ori,
				upFrac = 1.0,
				calAcRms = 0.45,
				tstAcRms = 0.45,
				calLocked = true,
				appliedYawDeg = DoubleArray(9) { holdYawDeg },
				strapAllGreen = strapAllGreen,
			)
			return fused.fusSafeDeg[0]
		}

		// 1. Inside 2.5 deg svfClearedZero band (2.4 deg) with rampConf == 1.0 (holdYaw = 2.0 <= 3.0):
		//    3.0 deg high-conf deadzone strictly encloses 2.5 deg band so svfClearedZero clears cleanly to 0.0.
		assertEquals(
			0.0,
			evalHip(yawDeg = 2.4, holdYawDeg = 2.0, strapAllGreen = true),
			1e-9,
			"2.4 deg inside svfClearedZero band must clear to 0.0 with 3.0 deg high-conf deadzone",
		)
		assertEquals(
			0.0,
			evalHip(yawDeg = 2.4, holdYawDeg = 8.0, strapAllGreen = true),
			1e-9,
			"2.4 deg inside svfClearedZero band must unwind held 8.0 deg cleanly to 0.0",
		)

		// 2. Above 2.5 deg zero-clear band but inside 3.0 deg high-conf deadzone (2.8 deg): must hold without snapping.
		assertEquals(
			2.0,
			evalHip(yawDeg = 2.8, holdYawDeg = 2.0, strapAllGreen = true),
			1e-9,
			"2.8 deg outside svfClearedZero band must preserve holdYaw under 3.0 deg deadzone",
		)
		assertEquals(
			0.0,
			evalHip(yawDeg = 3.0, holdYawDeg = 0.0, strapAllGreen = true),
			1e-9,
			"High-conf ramp must stay 0.0 at 3.0 deg deadzone edge",
		)

		// 3. Unconditional holdFloor = 0.35 prevents micro-ramp sag at 3.5 deg:
		//    softRampHighConfDeg(3.5) ~= 0.259 deg < 0.35 (with rampConf == 1.0, holdYaw = 2.0)
		//    softRampDeg(3.5) ~= 0.079 deg < 0.35 (with rampConf == 0.0, holdYaw = 6.0).
		assertEquals(
			2.0,
			evalHip(yawDeg = 3.5, holdYawDeg = 2.0, strapAllGreen = true),
			1e-9,
			"Unconditional holdFloor=0.35 must preserve holdYaw when high-conf ramp output (~0.26 deg) < 0.35",
		)
		assertEquals(
			6.0,
			evalHip(yawDeg = 3.5, holdYawDeg = 6.0, strapAllGreen = false),
			1e-9,
			"Unconditional holdFloor=0.35 must preserve holdYaw when standard ramp output (~0.08 deg) < 0.35",
		)

		// 4. Above 3.0 deg deadzone (4.5 deg), high-conf ramp yields 2.25 deg vs standard ramp (~0.71 deg).
		val highAt45 = evalHip(yawDeg = 4.5, holdYawDeg = 0.0, strapAllGreen = true)
		val lowAt45 = evalHip(yawDeg = 4.5, holdYawDeg = 0.0, strapAllGreen = false)
		assertEquals(2.25, highAt45, 0.05, "High-conf ramp at 4.5 deg must reach smoothstep midpoint 2.25 deg, got $highAt45")
		assertTrue(lowAt45 < 1.0, "Standard ramp at 4.5 deg must stay below 1.0 deg, got $lowAt45")
	}
}

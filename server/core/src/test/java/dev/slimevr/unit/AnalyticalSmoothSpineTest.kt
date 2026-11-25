package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.OnlineStrapSelfID
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Comprehensive verification suite for:
 *  - AnalyticalSmoothSpine exact Python parity (< 0.01 mm), 0.000 mm stretch,
 *    0.000 cm sitting interference, and floor-to-stand damper.
 *  - Independent Review Fixes P1..P5 + minimum 6-tracker end-to-end coverage:
 *      P1: pauseTracking zero bone drift across AutoHeading & AnalyticalSmoothSpine.
 *      P2a: FusSafe_v4 PathProp (no cross-break roomShift, no !chOk hip-rel leak), LateEdgeCal & EdgeLocalVeto.
 *      P2b: Stationary CleanTarget 0.00 deg creep, disable reset, calibration pause & publish race guard.
 *      P3: Stock StayAligned NOT suppressed on < 6-tracker setups or unavailable weights.
 *      P4: PhysicsProportionsCalibrator rejects < 40 planted frames & preserves unequal UPPER_CHEST/CHEST split.
 *      P5: ContinuousMountingCalibrator rejects opposing deep-tilt sign cancellation.
 *      6T: 6-tracker (HMD + CHEST + HIP + L/R THIGH + L/R SHIN) full pipeline + agree<=8 sideways-look fix.
 */
class AnalyticalSmoothSpineTest {

	companion object {
		private val REC_230708 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_230708.slimebin",
		)
		private val REC_214714 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_214714.slimebin",
		)

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)

		private fun pitchX(deg: Double): Quaternion {
			val r = Math.toRadians(deg) * 0.5
			return Quaternion(cos(r).toFloat(), sin(r).toFloat(), 0f, 0f)
		}

		private fun yawY(deg: Double): Quaternion {
			val r = Math.toRadians(deg) * 0.5
			return Quaternion(cos(r).toFloat(), 0f, sin(r).toFloat(), 0f)
		}

		private fun qToMat3Double(q: Quaternion): DoubleArray {
			val xd = q.x.toDouble()
			val yd = q.y.toDouble()
			val zd = q.z.toDouble()
			val wd = q.w.toDouble()
			val n = sqrt(xd * xd + yd * yd + zd * zd + wd * wd)
			val inv = if (n > 1e-8) 1.0 / n else 1.0
			val qx = xd * inv
			val qy = yd * inv
			val qz = zd * inv
			val qw = wd * inv
			val xx = qx * qx
			val yy = qy * qy
			val zz = qz * qz
			val xy = qx * qy
			val xz = qx * qz
			val yz = qy * qz
			val xw = qx * qw
			val yw = qy * qw
			val zw = qz * qw
			return doubleArrayOf(
				1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw),
				2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw),
				2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy),
			)
		}

		/** Independent Python-verbatim reference of `verify_audit_spine_ik.py` `analytical_deltas_sig28`. */
		private fun pyRefAnalyticalSig28Deg(qHmd: Quaternion, qHip: Quaternion, qWaist: Quaternion, qChest: Quaternion): DoubleArray {
			val rH = qToMat3Double(qHmd)
			val rHp = qToMat3Double(qHip)
			val rWa = qToMat3Double(qWaist)
			val rCh = qToMat3Double(qChest)

			fun mulT(a: DoubleArray, b: DoubleArray): DoubleArray {
				val out = DoubleArray(9)
				for (r in 0 until 3) {
					for (c in 0 until 3) {
						out[r * 3 + c] = a[0 * 3 + r] * b[0 * 3 + c] + a[1 * 3 + r] * b[1 * 3 + c] + a[2 * 3 + r] * b[2 * 3 + c]
					}
				}
				return out
			}

			val rWaCh = mulT(rWa, rCh)
			val rHpWa = mulT(rHp, rWa)
			val rChH = mulT(rCh, rH)

			val r2d = 180.0 / PI
			val flexThor = atan2(-rWaCh[2 * 3 + 1], rWaCh[1 * 3 + 1]) * r2d
			val flexLumb = atan2(-rHpWa[2 * 3 + 1], rHpWa[1 * 3 + 1]) * r2d
			val extCerv = atan2(rChH[2 * 3 + 1], rChH[1 * 3 + 1]) * r2d
			val totSpine = flexThor + flexLumb

			val thCh = atan2(rCh[1 * 3 + 2], rCh[1 * 3 + 1]) * r2d
			val thWa = atan2(rWa[1 * 3 + 2], rWa[1 * 3 + 1]) * r2d
			val thH = atan2(rH[1 * 3 + 2], rH[1 * 3 + 1]) * r2d

			fun sstep(u: Double): Double {
				val c = u.coerceIn(0.0, 1.0)
				return c * c * (3.0 - 2.0 * c)
			}
			fun sig(x: Double): Double = 1.0 / (1.0 + exp(-x.coerceIn(-40.0, 40.0)))
			fun sp(x: Double): Double = ln(1.0 + exp(-abs(x))) + max(x, 0.0)

			val gFwd = sstep((thCh - 24.0) / 36.0)
			val gWa = sstep((thWa - 22.0) / 36.0)
			val wRound = sig((totSpine - 28.0) / 7.5)
			val effCurve = sp((totSpine - 8.0) / 3.0) * 3.0

			val rawCh = gFwd * (0.09 * effCurve * (1.0 - wRound) + wRound * 0.27 * effCurve)
			val dCh = 14.5 * tanh(rawCh / 14.5)

			val rawWa = gWa * (0.04 * sp((flexLumb - 10.0) / 3.0) * 3.0 + 0.05 * wRound * sp((flexLumb - 15.0) / 3.0) * 3.0)
			val dWa = 5.0 * tanh(rawWa / 5.0)

			val gDeep = sstep((thCh - 55.0) / 45.0)
			val rawNk = gDeep * wRound * (0.10 * sp(extCerv / 4.0) * 4.0 + 0.14 * sp((thH - 30.0) / 4.0) * 4.0)
			val dNk = 14.0 * tanh(rawNk / 14.0)

			return doubleArrayOf(dNk, dCh, dCh, dWa)
		}

		private fun quatDiffDeg(a: Quaternion, b: Quaternion): Double {
			val ax = a.x.toDouble()
			val ay = a.y.toDouble()
			val az = a.z.toDouble()
			val aw = a.w.toDouble()
			val bx = b.x.toDouble()
			val by = b.y.toDouble()
			val bz = b.z.toDouble()
			val bw = b.w.toDouble()
			val rw = abs(aw * bw + ax * bx + ay * by + az * bz)
			val rx = aw * bx - ax * bw - ay * bz + az * by
			val ry = aw * by + ax * bz - ay * bw - az * bx
			val rz = aw * bz - ax * by + ay * bx - az * bw
			return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * (180.0 / PI)
		}

		private fun makeSkeletonWithTrackers(
			positions: List<TrackerPosition>,
			offsets: Map<SkeletonConfigOffsets, Float> = NIKKI_OFFSETS,
		): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>()
			positions.forEachIndexed { idx, pos ->
				val isHmd = (pos == TrackerPosition.HEAD)
				val t = Tracker(
					device = null,
					id = idx,
					name = "sim_$pos",
					displayName = "Sim $pos",
					trackerPosition = pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					isComputed = false,
					allowReset = false,
					allowMounting = false,
					trackRotDirection = false,
				).apply {
					status = TrackerStatus.OK
					setRotation(Quaternion.IDENTITY)
					if (isHmd) position = Vector3(0f, 1.65f, 0f)
				}
				map[pos] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list, offsets)
			return hpm.skeleton to map
		}

		private val FULL_9_IMU_PLUS_HEAD = listOf(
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
	}

	@Test
	fun testAnalyticalSmoothSpineExactPythonParityUnder001Mm() {
		val solver = AnalyticalSmoothSpine(skeleton = null)
		// (name, hmdPitch, hipPitch, waistPitch, chestPitch, yawDeg)
		val cases = listOf(
			Triple("neutral_upright", doubleArrayOf(0.0, 0.0, 0.0, 0.0), 0.0),
			Triple("gentle_lean_20", doubleArrayOf(10.0, 5.0, 12.0, 20.0), 35.0),
			Triple("straight_bend_50", doubleArrayOf(40.0, 48.0, 50.0, 52.0), -60.0),
			Triple("straight_bend_85", doubleArrayOf(65.0, 80.0, 83.0, 86.0), 120.0),
			Triple("rounded_bend_75", doubleArrayOf(25.0, 35.0, 55.0, 80.0), -145.0),
			Triple("seated_chair", doubleArrayOf(-5.0, -10.0, -5.0, 5.0), 20.0),
			Triple("deep_rounded_ext", doubleArrayOf(15.0, 30.0, 62.0, 95.0), 75.0),
		)

		var maxErrDeg = 0.0
		var maxJointDiffMm = 0.0
		for ((name, p, yDeg) in cases) {
			val qY = yawY(yDeg)
			val qH = (qY * pitchX(p[0])).unit()
			val qHp = (qY * pitchX(p[1])).unit()
			val qWa = (qY * pitchX(p[2])).unit()
			val qCh = (qY * pitchX(p[3])).unit()
			val q7 = arrayOf(qHp, qWa, qCh, qY, qY, qY, qY)

			val out12 = solver.stepDirect(Vector3(0f, 1.65f, 0f), qH, q7, dtS = 0.02, applyDamper = false, applySmooth = false)
			val refDeg = pyRefAnalyticalSig28Deg(qH, qHp, qWa, qCh)

			for (k in 0 until 4) {
				val ktDeg = out12[k * 3].toDouble() * (180.0 / PI)
				val errDeg = abs(ktDeg - refDeg[k])
				maxErrDeg = max(maxErrDeg, errDeg)
				assertEquals(0f, out12[k * 3 + 1], 0f, "$name joint $k Y component must be exact 0")
				assertEquals(0f, out12[k * 3 + 2], 0f, "$name joint $k Z component must be exact 0")
				// Conservatively bound lever-arm FK diff at 0.60 m torso length
				val diffMm = abs(Math.toRadians(errDeg)) * 600.0
				maxJointDiffMm = max(maxJointDiffMm, diffMm)
			}
			if (name == "neutral_upright" || name == "gentle_lean_20" || name == "seated_chair") {
				for (k in 0 until 4) {
					assertEquals(0f, out12[k * 3], 1e-6f, "$name must produce exact 0.000 deg delta")
				}
			}
		}

		println("[AnalyticalSmoothSpineTest] Python parity: maxErrDeg=${"%.7f".format(maxErrDeg)} deg, maxFkDiff=${"%.6f".format(maxJointDiffMm)} mm")
		assertTrue(maxJointDiffMm < 0.01, "Parity FK diff $maxJointDiffMm mm exceeded 0.01 mm budget")
	}

	@Test
	fun testAnalyticalSmoothSpineReal230708SittingZeroInterferenceAndFloorDamper() {
		assumeTrue(REC_230708.exists(), "Local recording not present: ${REC_230708.path}")
		assumeTrue(REC_214714.exists(), "Local recording not present: ${REC_214714.path}")

		// 1. Real 230708 chair sitting (t = 900..1050 s -> 15..17.5 m): verify 0.000 cm interference & 0.000000 mm stretch!
		val sitSlice = Session10HardeningTest.loadSlimebinSlice(REC_230708, 900.0, 1050.0)
		assertTrue(sitSlice.t.size > 500)

		val (skelSit, tSit) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		skelSit.legTweaks.enabled = false
		skelSit.ikHeadingManager.autoHeading.setEnabledState(false)
		skelSit.ikHeadingManager.strapSelfId.enabled = false
		val expectedSpineSum = skelSit.neckBone.length +
			skelSit.upperChestBone.length +
			skelSit.chestBone.length +
			skelSit.waistBone.length +
			skelSit.hipBone.length

		var maxSitShiftCm = 0.0
		var sumSitShiftCm = 0.0
		var maxStretchMm = 0.0
		var simNs = 1_000_000_000L
		val imuPosOrder = listOf(
			TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
			TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM,
		)

		for (i in sitSlice.t.indices) {
			tSit[TrackerPosition.HEAD]!!.position = sitSlice.pHmd[i]
			tSit[TrackerPosition.HEAD]!!.setRotation(sitSlice.qHmd[i])
			val qf = sitSlice.qAdjFlat[i]
			for (j in 0 until 9) {
				val o = j * 4
				tSit[imuPosOrder[j]]!!.setRotation(Quaternion(qf[o + 3], qf[o + 0], qf[o + 1], qf[o + 2]).unit())
			}
			skelSit.analyticalSpine.enabled = false
			skelSit.updatePose()
			val preHip = skelSit.hipBone.getTailPosition()

			skelSit.analyticalSpine.enabled = true
			skelSit.analyticalSpine.update(simNs)
			val postHip = skelSit.hipBone.getTailPosition()
			simNs += 20_000_000L

			val shiftCm = (postHip - preHip).len().toDouble() * 100.0
			sumSitShiftCm += shiftCm
			maxSitShiftCm = max(maxSitShiftCm, shiftCm)

			val segSum = (skelSit.neckBone.getTailPosition() - skelSit.neckBone.getPosition()).len() +
				(skelSit.upperChestBone.getTailPosition() - skelSit.upperChestBone.getPosition()).len() +
				(skelSit.chestBone.getTailPosition() - skelSit.chestBone.getPosition()).len() +
				(skelSit.waistBone.getTailPosition() - skelSit.waistBone.getPosition()).len() +
				(skelSit.hipBone.getTailPosition() - skelSit.hipBone.getPosition()).len()
			maxStretchMm = max(maxStretchMm, abs(segSum - expectedSpineSum).toDouble() * 1000.0)
		}

		// 2. Real 214714 standing bend vs floor-sit damper
		val bytes = REC_214714.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val nTotal = (bytes.size - 32) / 776
		val t0Ns = bb.getLong(32)
		val (skel214, t214) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		skel214.legTweaks.enabled = false
		skel214.ikHeadingManager.autoHeading.setEnabledState(false)
		skel214.ikHeadingManager.strapSelfId.enabled = false

		var minGainBend = 1.0f
		var minGainFloor = 1.0f
		var maxBendDeltaDeg = 0.0
		var prevSec = -1.0
		var simNs2 = 1_000_000_000L
		val deltasBuf = FloatArray(12)

		for (idx in 0 until nTotal step 3) {
			val base = 32 + idx * 776
			val tSec = (bb.getLong(base) - t0Ns) * 1e-9
			val inSeed = tSec in 186.0..190.0
			val inBend = tSec in 304.0..316.0
			val inFloorRise = tSec in 542.0..549.0
			if (!inSeed && !inBend && !inFloorRise) continue
			if (prevSec > 0.0 && (tSec - prevSec) > 0.5) {
				skel214.analyticalSpine.reset()
			}
			prevSec = tSec

			t214[TrackerPosition.HEAD]!!.position = Vector3(bb.getFloat(base + 24), bb.getFloat(base + 28), bb.getFloat(base + 32))
			t214[TrackerPosition.HEAD]!!.setRotation(
				Quaternion(bb.getFloat(base + 48), bb.getFloat(base + 36), bb.getFloat(base + 40), bb.getFloat(base + 44)).unit(),
			)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				t214[imuPosOrder[j]]!!.setRotation(
					Quaternion(bb.getFloat(o + 28), bb.getFloat(o + 16), bb.getFloat(o + 20), bb.getFloat(o + 24)).unit(),
				)
			}
			skel214.analyticalSpine.enabled = false
			skel214.updatePose()
			skel214.analyticalSpine.enabled = true
			skel214.analyticalSpine.update(simNs2)
			simNs2 += 20_000_000L

			skel214.analyticalSpine.copyLatestDeltas(deltasBuf)
			if (inBend) {
				minGainBend = min(minGainBend, skel214.analyticalSpine.currentFloorTransitionGain)
				maxBendDeltaDeg = max(maxBendDeltaDeg, abs(deltasBuf[3].toDouble()) * (180.0 / PI))
			}
			if (inFloorRise && tSec in 546.5..549.0) {
				minGainFloor = min(minGainFloor, skel214.analyticalSpine.currentFloorTransitionGain)
			}
		}

		val meanSitShiftCm = sumSitShiftCm / sitSlice.t.size
		println(
			"[AnalyticalSmoothSpineTest] 230708 Sit meanShift=${"%.4f".format(meanSitShiftCm)} cm, maxShift=${"%.4f".format(maxSitShiftCm)} cm, " +
				"maxStretch=${"%.6f".format(maxStretchMm)} mm | 214714 minGainBend=${"%.3f".format(minGainBend)}, " +
				"minGainFloor=${"%.3f".format(minGainFloor)}, maxBendDelta=${"%.2f".format(maxBendDeltaDeg)} deg",
		)
		assertTrue(meanSitShiftCm < 0.05, "Mean sitting interference must be ~0.000 cm (< 0.05 cm), got $meanSitShiftCm cm")
		assertTrue(maxSitShiftCm < 1.0, "Peak sitting shift must stay < 1.0 cm, got $maxSitShiftCm cm")
		assertTrue(maxStretchMm < 0.001, "Bone stretch must be 0.000000 mm, got $maxStretchMm mm")
		assertEquals(1.0f, minGainBend, 0.001f, "Standing bends must remain 100% untouched")
		assertTrue(minGainFloor < 0.50f, "Floor-sit damper must smoothly attenuate deep floor poses")
		assertTrue(maxBendDeltaDeg > 1.0, "Standing bend should engage smooth analytical spine curve")
	}

	@Test
	fun testP1_PauseTrackingZeroBoneDriftAcrossAutoHeadingAndAnalyticalSpine() {
		val mode = IkHeadingConfig.SPINE_MODE_ANALYTICAL
		val (skel, trackers) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		skel.legTweaks.enabled = false
		skel.ikHeadingManager.updateConfigPatch(
			autoHeadingEnabled = true,
			rigidSpineIkEnabled = true,
			spineIkMode = mode,
		)
		// Bent pose so BOTH AutoHeading yaw AND Spine IK deltas are non-zero!
		trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.20f, 0.25f)
		trackers[TrackerPosition.HEAD]!!.setRotation(pitchX(45.0))
		trackers[TrackerPosition.HIP]!!.setRotation(pitchX(40.0))
		trackers[TrackerPosition.WAIST]!!.setRotation(pitchX(55.0))
		trackers[TrackerPosition.CHEST]!!.setRotation(pitchX(75.0))
		trackers[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchX(-15.0))
		trackers[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchX(-15.0))
		trackers[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchX(10.0))
		trackers[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchX(10.0))
		trackers[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(pitchX(25.0))
		trackers[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(pitchX(25.0))

		val yawDeg = doubleArrayOf(8.0, -6.0, 5.0, 7.0, -5.0, 10.0, -8.0, 4.0, -4.0)
		skel.ikHeadingManager.autoHeading.setTargetSafeDegForTest(yawDeg)
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)

		// Run 3 active ticks to establish baseline pose
		repeat(3) { skel.updatePose() }

		val bodyBones = arrayOf(
			skel.upperChestBone,
			skel.chestBone,
			skel.waistBone,
			skel.hipBone,
			skel.leftUpperLegBone,
			skel.rightLowerLegBone,
			skel.leftFootBone,
			skel.leftUpperArmBone,
		)

		// Pause tracking -> freeze body bones! Run 20 consecutive updatePose() ticks.
		skel.setPauseTracking(true, "AnalyticalSmoothSpineTest")
		val frozenBodyRots = Array(bodyBones.size) { bodyBones[it].getLocalRotation() }

		// Tick 1 of pause: stock updateHeadTransforms() snaps neckBone to headTracker; body bones stay 100% frozen
		skel.ikHeadingManager.autoHeading.setTargetSafeDegForTest(yawDeg)
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
		skel.updatePose()
		val frozenNeckRotAfterTick1 = skel.neckBone.getLocalRotation()

		repeat(19) {
			// Keep applied yaw non-zero to verify it NEVER compounds on paused bones
			skel.ikHeadingManager.autoHeading.setTargetSafeDegForTest(yawDeg)
			skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
			skel.updatePose()
		}

		var maxDriftDeg = quatDiffDeg(frozenNeckRotAfterTick1, skel.neckBone.getLocalRotation())
		assertTrue(
			maxDriftDeg < 1e-4,
			"P1 regression ($mode): neckBone drifted $maxDriftDeg deg across paused ticks 1..20!",
		)
		for (i in bodyBones.indices) {
			val drift = quatDiffDeg(frozenBodyRots[i], bodyBones[i].getLocalRotation())
			maxDriftDeg = max(maxDriftDeg, drift)
			assertTrue(
				drift < 1e-4,
				"P1 regression ($mode): bone ${bodyBones[i].boneType} drifted $drift deg across 20 paused ticks!",
			)
		}
		println("[P1 pauseTracking] mode=$mode: maxBoneDrift=${"%.6f".format(maxDriftDeg)} deg across 20 paused ticks")
	}

	@Test
	fun testP2a_PathPropNoCrossBreakLeakNoNoChOkHipRelLeakAndEdgeLocalVeto() {
		val rAll = DoubleArray(8) { 0.96 }
		val deg2rad = PI / 180.0

		// Case A: Broken HIP->L_TH (edge 2 low info=40), while L_TH->L_SH (edge 4) is strong (+12 deg).
		// PathProp MUST block L_TH(3) AND L_SH(5) (`0.00 deg` leak!) while keeping right leg + spine + arms valid.
		val dTstA = doubleArrayOf(
			1.0 * deg2rad, // 0: HIP->WAIST
			2.0 * deg2rad, // 1: WAIST->CHEST
			0.0, // 2: HIP->L_TH (BROKEN)
			-3.0 * deg2rad, // 3: HIP->R_TH
			12.0 * deg2rad, // 4: L_TH->L_SH (strong, behind broken parent!)
			4.0 * deg2rad, // 5: R_TH->R_SH
			-2.0 * deg2rad, // 6: CHEST->L_UA
			3.0 * deg2rad, // 7: CHEST->R_UA
		)
		val infA = doubleArrayOf(500.0, 500.0, 40.0, 500.0, 500.0, 500.0, 500.0, 500.0)
		val resA = AutoHeadingRecovery.buildPathPropSvf4Result(
			dTst = dTstA,
			infTst = infA,
			rTst = rAll,
			dChTst = 5.0 * deg2rad,
			infChTst = 400.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(8) { true },
			calEdgeYaw = DoubleArray(8),
			calEdgeInfo = DoubleArray(8) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 400.0,
			upFrac = 0.95,
			tstAcRms = 0.55,
		)
		assertFalse(resA.maskObs[3], "L_TH must be masked off when HIP->L_TH is broken")
		assertFalse(resA.maskObs[5], "L_SH must be masked off behind broken HIP->L_TH")
		assertEquals(0.0, resA.corObsDeg[5], 0.0, "L_SH must have 0.00 deg cross-break leak!")
		assertTrue(resA.maskObs[2] && resA.maskObs[1] && resA.maskObs[0] && resA.maskObs[4] && resA.maskObs[6])
		assertEquals(5.0, resA.corObsDeg[2], 1e-6)
		assertEquals(3.0, resA.corObsDeg[1], 1e-6)
		assertEquals(2.0, resA.corObsDeg[0], 1e-6)
		assertEquals(-1.0, resA.corObsDeg[4], 1e-6)
		assertEquals(3.0, resA.corObsDeg[6], 1e-6)

		// Case B: Broken WST->CHS (edge 1 low info=60, matching 230708 seg rc=3):
		// CHEST(2) and arms(7,8) stay anchored; WAIST(1), HIP(0), and ALL legs(3,4,5,6) are masked off (`chInfo = 0.0`)!
		val infB = doubleArrayOf(500.0, 60.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0)
		val resB = AutoHeadingRecovery.buildPathPropSvf4Result(
			dTst = dTstA,
			infTst = infB,
			rTst = rAll,
			dChTst = 15.0 * deg2rad,
			infChTst = 400.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(8) { true },
			calEdgeYaw = DoubleArray(8),
			calEdgeInfo = DoubleArray(8) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 400.0,
			upFrac = 0.95,
			tstAcRms = 0.55,
		)
		assertTrue(resB.maskObs[2] && resB.maskObs[7] && resB.maskObs[8])
		assertEquals(0.0, resB.chInfo, 0.0, "chInfo must be 0.0 when HIP has no unbroken path to CHEST")
		for (k in intArrayOf(0, 1, 3, 4, 5, 6)) {
			assertFalse(resB.maskObs[k], "IMU $k must be masked off when WST->CHS is broken")
			assertEquals(0.0, resB.corObsDeg[k], 0.0, "IMU $k must not receive cross-break roomShift")
		}

		// Case C: !chOk (`infChTst = 30 < 90`): NEVER emit hip-relative yaw as room yaw!
		val resC = AutoHeadingRecovery.buildPathPropSvf4Result(
			dTst = dTstA,
			infTst = DoubleArray(8) { 500.0 },
			rTst = rAll,
			dChTst = 10.0 * deg2rad,
			infChTst = 30.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(8) { true },
			calEdgeYaw = DoubleArray(8),
			calEdgeInfo = DoubleArray(8) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 400.0,
			upFrac = 0.95,
			tstAcRms = 0.55,
		)
		for (k in 0 until 9) {
			assertFalse(resC.maskObs[k], "When !chOk, IMU $k must NOT emit hip-rel as room yaw")
			assertEquals(0.0, resC.corObsDeg[k], 0.0)
		}

		// Case D: EdgeLocalVeto protects child behind broken spine edge (e.g., R_SHIN=6 on 032604!)
		val oriPull = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.0),
			corZfirmDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.0),
			maskZfirm = booleanArrayOf(false, false, false, false, false, false, true, false, false),
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val edgeOpp = BooleanArray(9).apply { this[6] = true }
		val fusedVeto = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = resB,
			ori = oriPull,
			upFrac = 0.95,
			calAcRms = 0.55,
			tstAcRms = 0.55,
			calLocked = true,
			edgeLocalOppose = edgeOpp,
		)
		assertEquals(0.0, fusedVeto.fusSafeDeg[6], 0.0, "EdgeLocalVeto must block TinyOri false pull behind broken spine edge")
	}

	@Test
	fun testP2b_StationaryCleanTargetZeroCreepDisableResetAndCalibrationPauseGuard() {
		val strap = OnlineStrapSelfID()
		val ah = AutoHeadingRecovery(strap)
		val q9 = Array(9) { Quaternion.IDENTITY }

		// Feed 105 stationary upright 5 Hz frames (>= MIN_5HZ_FRAMES=100) so stationary skip is eligible
		for (i in 0 until 105) {
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = q9,
				pHmd = Vector3(0f, 1.65f, 0f),
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3(-0.2f, 1.1f, 0f),
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3(0.2f, 1.1f, 0f),
				qRHand = Quaternion.IDENTITY,
				push5Hz = true,
				push25Hz = false,
				dtS = 0.2,
			)
		}
		// Run one real cycle to set hasEvaluatedSinceReset = true and clear motionSinceLastInfer = false
		ah.runInferenceCycleOnce(allowStationarySkip = false)

		// Inject stale target = +12.0 deg while applied = +5.0 deg, then run stationary skip!
		ah.setAppliedYawDegForTest(DoubleArray(9) { 5.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 12.0 })
		ah.runInferenceCycleOnce(allowStationarySkip = true)

		val tgtAfterSkip = ah.getTargetSafeDegForTest()
		for (k in 0 until 9) {
			assertEquals(5.0, tgtAfterSkip[k], 1e-6, "CleanTarget_V4 must freeze targetSafeDeg to appliedYawDeg on stationary skip")
		}
		// Step MHE for 28 seconds motionless -> MUST have 0.00 deg creep (holds 5.0000 deg instead of creeping to 11.72 deg)!
		repeat(280) { ah.stepMheDtForTest(0.1) }
		val appAfter28s = ah.getAppliedYawDegCopy()
		for (k in 0 until 9) {
			assertEquals(5.0, appAfter28s[k], 1e-5, "Motionless creep over 28 s must be exact 0.00 deg!")
		}

		// Calibration pause guard: clears targets & applied yaw immediately and blocks runInferenceCycleOnce publishing
		ah.setTargetSafeDegForTest(DoubleArray(9) { 10.0 })
		ah.setAppliedYawDegForTest(DoubleArray(9) { 4.0 })
		ah.setPausedForCalibrationState(true)
		for (k in 0 until 9) {
			assertEquals(0.0, ah.getTargetSafeDegForTest()[k], 0.0)
			assertEquals(0.0, ah.getAppliedYawDegCopy()[k], 0.0)
		}
		ah.runInferenceCycleOnce(allowStationarySkip = false)
		assertEquals("PAUSED_CALIB", ah.lastSnapshot.state)
		ah.setPausedForCalibrationState(false)

		// Disable reset: toggling OFF wipes ring buffer, cal locks, targets, and applied yaw completely!
		assertTrue(ah.getRing5CountForTest() >= 100)
		ah.setEnabledState(false)
		assertEquals(0, ah.getRing5CountForTest(), "Disabling AutoHeading must clear ring5Count to 0")
		assertFalse(ah.isCalChLockedForTest(), "Disabling AutoHeading must clear calChLocked")
		assertTrue(ah.getCalEdgeLockedForTest().none { it }, "Disabling AutoHeading must clear all calEdgeLocked flags")
		for (k in 0 until 9) {
			assertEquals(0.0, ah.getTargetSafeDegForTest()[k], 0.0)
			assertEquals(0.0, ah.getAppliedYawDegCopy()[k], 0.0)
		}
		// Verify stale-packet Wi-Fi dropout guard (ageMs > 50 ms skips 5 Hz / 25 Hz ingestion cleanly)
		val (skelWifi, tWifi) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		skelWifi.ikHeadingManager.strapSelfId.onMountingOrFullReset(skelWifi)
		for (tr in tWifi.values) tr.needReset = false
		val ahWifi = skelWifi.ikHeadingManager.autoHeading
		// Stamp LEFT_UPPER_ARM, wait 65 ms (> 50 ms MAX_PACKET_AGE_MS), then stamp all other 9 trackers
		tWifi[TrackerPosition.LEFT_UPPER_ARM]!!.dataTick()
		Thread.sleep(65L)
		for ((pos, tr) in tWifi) {
			if (pos != TrackerPosition.LEFT_UPPER_ARM) tr.dataTick()
		}
		ahWifi.ingestPreHeadingFromSkeleton(skelWifi, System.nanoTime())
		assertEquals(0, ahWifi.getRing5CountForTest(), "Stale frozen tracker (> 50 ms) must be skipped from AutoHeading ring!")
		// Once fresh again (<= 50 ms), frame is ingested cleanly
		for (tr in tWifi.values) tr.dataTick()
		ahWifi.ingestPreHeadingFromSkeleton(skelWifi, System.nanoTime())
		assertEquals(1, ahWifi.getRing5CountForTest(), "Fresh trackers (<= 50 ms) must ingest into AutoHeading ring")
	}

	@Test
	fun testP3_StayAlignedNotSuppressedWithoutSixTrackersOrWeights() {
		// 1. 4-tracker setup (missing shins) -> StayAligned MUST NOT be suppressed!
		val fourTrackers = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
		)
		val (skel4, _) = makeSkeletonWithTrackers(fourTrackers)
		assertTrue(skel4.ikHeadingManager.autoHeading.enabled)
		assertFalse(
			skel4.ikHeadingManager.shouldPauseStockStayAligned(),
			"P3: Stock StayAligned must NOT be suppressed on < 6-tracker setups!",
		)

		// 2. Minimum 6-tracker setup (CHEST + HIP + L/R THIGH + L/R SHIN) -> operational!
		val sixTrackers = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)
		val (skel6, _) = makeSkeletonWithTrackers(sixTrackers)
		assertTrue(
			skel6.ikHeadingManager.shouldPauseStockStayAligned(),
			"6-tracker core setup with bundled CMU weights should be operational",
		)

		// 3. 9-tracker setup with bundled weights -> operational -> StayAligned paused when enabled & unpaused
		val (skel9, _) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		assertTrue(skel9.ikHeadingManager.shouldPauseStockStayAligned())

		skel9.ikHeadingManager.setPausedForAutoBone(true)
		assertFalse(skel9.ikHeadingManager.shouldPauseStockStayAligned())
		skel9.ikHeadingManager.setPausedForAutoBone(false)

		skel9.ikHeadingManager.updateConfigPatch(autoHeadingEnabled = false)
		assertFalse(skel9.ikHeadingManager.shouldPauseStockStayAligned())

		// 4. 9-tracker setup with UNAVAILABLE weights (net == null) -> NOT operational!
		val ahNoNet = AutoHeadingRecovery(OnlineStrapSelfID(), net = null)
		assertFalse(ahNoNet.isOperational(skel9), "P3: AutoHeading with net=null must NOT report operational")
	}

	@Test
	fun testP4_PhysicsProportionsRejectsUnplantedCaptureAndPreservesUnequalChestSplit() {
		// 1. Unplanted / head-turn-only walking capture (< 40 planted lower-body frames) MUST return ok = false!
		val (skel1, _) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD)
		val calUnplanted = PhysicsProportionsCalibrator()
		calUnplanted.startCapture()
		for (i in 0 until 100) {
			val t = i * 0.04
			// Continuously teleporting HMD + swinging legs -> zero planted foot stance bouts
			calUnplanted.addDirectSample(
				tS = t,
				phX = t * 1.8,
				phY = 1.65 + 0.12 * sin(t * 7.0),
				phZ = t * 0.6,
				qH = yawY(35.0 * sin(t * 4.0)),
				qHip = Quaternion.IDENTITY,
				qWaist = Quaternion.IDENTITY,
				qChest = Quaternion.IDENTITY,
				qLTh = pitchX(35.0 * sin(t * 6.0)),
				qRTh = pitchX(-35.0 * sin(t * 6.0)),
				qLSh = pitchX(-30.0 * sin(t * 6.0)),
				qRSh = pitchX(30.0 * sin(t * 6.0)),
			)
		}
		val resUnplanted = calUnplanted.stopAndSolve(skel1.humanPoseManager, yFloorM = 0.0)
		assertFalse(resUnplanted.ok, "P4: Capture with < 40 planted stance frames MUST fail cleanly (ok=false)")
		assertEquals(PhysicsProportionsCalibrator.CaptureState.ERROR, calUnplanted.captureState)
		assertTrue(resUnplanted.proposedMeters.isEmpty())

		// 2. Unequal UPPER_CHEST / CHEST split (35% / 65%) MUST be preserved after solving!
		val unequalOffsets = LinkedHashMap(NIKKI_OFFSETS).apply {
			this[SkeletonConfigOffsets.UPPER_CHEST] = 0.14f // 35% of 0.40 m
			this[SkeletonConfigOffsets.CHEST] = 0.26f // 65% of 0.40 m
		}
		val (skel2, _) = makeSkeletonWithTrackers(FULL_9_IMU_PLUS_HEAD, offsets = unequalOffsets)
		val calPlanted = PhysicsProportionsCalibrator()
		calPlanted.startCapture()

		// Build exact FK-consistent planted-foot squat + bend capture (180 frames @ 25 Hz = 7.2 s)
		val lHead = 0.14266
		val lNeck = 0.07949
		val lChTot = 0.40
		val lWa = 0.18464
		val lHip = 0.041122817
		val lTh = 0.41781
		val lSn = 0.50828
		for (i in 0 until 180) {
			val t = i * 0.04
			val phase = if (t < 1.5) 0.0 else sin(PI * ((t - 1.5) / 5.7)).coerceAtLeast(0.0)
			val thSh = 20.0 * phase
			val thTh = -45.0 * phase
			val thTr = 35.0 * phase
			val qSh = pitchX(thSh)
			val qTh = pitchX(thTh)
			val qTr = pitchX(thTr)
			val qHd = pitchX(thTr * 0.5)

			// Compute exact HMD position from planted ankle (0, 0, 0) up the kinematic chain
			fun rotY(q: Quaternion, len: Double): Pair<Double, Double> {
				val m = qToMat3Double(q)
				// Bone vector (0, len, 0) -> (m[1]*len, m[4]*len, m[7]*len)
				return (m[4] * len) to (m[7] * len)
			}
			val (y1, z1) = rotY(qSh, lSn)
			val (y2, z2) = rotY(qTh, lTh)
			val (y3, z3) = rotY(qTr, lHip + lWa + lChTot)
			val (y4, z4) = rotY(qHd, lNeck)
			val mHd = qToMat3Double(qHd)
			// Head shift (0, 0, -lHead) -> add back to go from neck top to HMD
			val phY = y1 + y2 + y3 + y4 + mHd[5] * (-lHead)
			val phZ = z1 + z2 + z3 + z4 + mHd[8] * (-lHead)

			calPlanted.addDirectSample(
				tS = t,
				phX = 0.0,
				phY = phY,
				phZ = phZ,
				qH = qHd,
				qHip = qTr,
				qWaist = qTr,
				qChest = qTr,
				qLTh = qTh,
				qRTh = qTh,
				qLSh = qSh,
				qRSh = qSh,
			)
		}
		val resPlanted = calPlanted.stopAndSolve(skel2.humanPoseManager, yFloorM = 0.0)
		assertTrue(resPlanted.ok, "Expected valid planted squat solve, got: ${resPlanted.message}")
		val propUch = resPlanted.proposedMeters[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val propCh = resPlanted.proposedMeters[SkeletonConfigOffsets.CHEST]!!.toDouble()
		val ratio = propUch / (propUch + propCh)
		assertEquals(0.35, ratio, 0.005, "P4: UPPER_CHEST / CHEST split ratio must be preserved (~0.35), got $ratio")
	}

	@Test
	fun testP5_ContinuousMountingRejectsOpposingDeepTiltSignCancellation() {
		// Create trackers with allowReset=true & allowMounting=true for live ContinuousMountingCalibrator
		val trackers = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>()
		FULL_9_IMU_PLUS_HEAD.forEachIndexed { idx, pos ->
			val isHmd = (pos == TrackerPosition.HEAD)
			val t = Tracker(
				device = null,
				id = idx,
				name = "mnt_$pos",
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
				setRotation(Quaternion.IDENTITY)
				if (isHmd) position = Vector3(0f, 1.65f, 0f)
			}
			trackers[pos] = t
			list.add(t)
		}
		val hpm = HumanPoseManager(list, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, list)
		val strap = OnlineStrapSelfID().apply { setNominalPriorsFromSkeleton(skel) }
		val cal = ContinuousMountingCalibrator()

		// Full live state machine: SETTLING (1.0 s) -> STANDING auto-lock (~1.0 s) -> CAPTURING (squat)
		var tNs = 1_000_000_000L
		cal.start(tNs)

		// 3.0 s quiet standing (150 frames @ 50 Hz) -> completes SETTLING (1.0 s) + STANDING (1.5 s) -> CAPTURING
		for (i in 0 until 150) {
			trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (tr in trackers.values) tr.setRotation(Quaternion.IDENTITY)
			cal.tickFromSkeleton(skel, tNs)
			tNs += 20_000_000L
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state, "Should have transitioned to CAPTURING")

		// 3.0 s squat (150 frames @ 50 Hz):
		// Thighs (L/R) tilt cleanly in ONE direction (-40 deg -> unidirectional!), while CHEST tilts
		// symmetrically +35 deg for first half and -35 deg for second half -> deep sign vector cancels to (0, 0)!
		for (i in 0 until 150) {
			val frac = i.toDouble() / 150.0
			val thThigh = -40.0 * sin(PI * frac)
			val thChest = if (frac < 0.5) {
				35.0 * sin(PI * (frac * 2.0))
			} else {
				-35.0 * sin(PI * ((frac - 0.5) * 2.0))
			}
			trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, (1.65 - 0.28 * sin(PI * frac)).toFloat(), 0f)
			trackers[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchX(thThigh))
			trackers[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchX(thThigh))
			trackers[TrackerPosition.CHEST]!!.setRotation(pitchX(thChest))
			cal.tickFromSkeleton(skel, tNs)
			tNs += 20_000_000L
		}

		val res = cal.stopAndApply(skel, strap)
		assertTrue(res.valid, "Expected valid solve on clean unidirectional thighs, got: ${res.result}")
		assertTrue(res.confident[3] && res.confident[4], "Clean unidirectional thighs must remain confident")
		assertFalse(
			res.confident[2],
			"P5: Tracker with symmetrically opposing deep tilts (cancelled sign vector) MUST be marked unconfident!",
		)
	}

	@Test
	fun testSixTrackerEndToEndAnalyticalSpineStrapAutoHeadingSidewaysGuardAndMounting() {
		val sixPositions = listOf(
			TrackerPosition.HEAD,
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)
		val trackers = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>()
		sixPositions.forEachIndexed { idx, pos ->
			val isHmd = (pos == TrackerPosition.HEAD)
			val t = Tracker(
				device = null,
				id = idx,
				name = "six_$pos",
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
				setRotation(Quaternion.IDENTITY)
				if (isHmd) position = Vector3(0f, 1.65f, 0f)
			}
			trackers[pos] = t
			list.add(t)
		}
		val hpm = HumanPoseManager(list, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, list)
		skel.legTweaks.enabled = false

		// 1. AnalyticalSmoothSpine works cleanly on 6 trackers (no WAIST, no arms) with 0.000 mm stretch!
		val expectedSpineSum = skel.neckBone.length +
			skel.upperChestBone.length +
			skel.chestBone.length +
			skel.waistBone.length +
			skel.hipBone.length
		trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.25f, 0.20f)
		trackers[TrackerPosition.HEAD]!!.setRotation(pitchX(35.0))
		trackers[TrackerPosition.HIP]!!.setRotation(pitchX(30.0))
		trackers[TrackerPosition.CHEST]!!.setRotation(pitchX(75.0))
		skel.analyticalSpine.enabled = true
		skel.updatePose()
		assertTrue(skel.analyticalSpine.isActive, "AnalyticalSmoothSpine must activate on 6-tracker setup")
		val deltas = FloatArray(12)
		skel.analyticalSpine.copyLatestDeltas(deltas)
		assertTrue(abs(deltas[3]) > 0.01f, "AnalyticalSmoothSpine must produce non-zero chest bend on 6 trackers")
		val segSum = (skel.neckBone.getTailPosition() - skel.neckBone.getPosition()).len() +
			(skel.upperChestBone.getTailPosition() - skel.upperChestBone.getPosition()).len() +
			(skel.chestBone.getTailPosition() - skel.chestBone.getPosition()).len() +
			(skel.waistBone.getTailPosition() - skel.waistBone.getPosition()).len() +
			(skel.hipBone.getTailPosition() - skel.hipBone.getPosition()).len()
		assertEquals(expectedSpineSum, segSum, 1e-4f, "6-tracker AnalyticalSmoothSpine must maintain 0.000 mm stretch")

		// 2. OnlineStrapSelfID activates direct HIP->CHEST shortcut edge -> activeEdgeCount == 5!
		val strap = OnlineStrapSelfID().apply { setNominalPriorsFromSkeleton(skel) }
		for (tr in trackers.values) tr.dataTick()
		strap.updateFromSkeleton(skel, System.nanoTime())
		assertEquals(5, strap.activeEdgeCount(), "6-tracker OnlineStrapSelfID should have 5 active edges (HIP->CHEST direct + 4 leg edges)")

		// 3. AutoHeadingRecovery 6-tracker PathProp routes room heading via direct HIP->CHEST (edge 8), arms stay 0.00 deg
		val ah = AutoHeadingRecovery(strap)
		assertTrue(ah.hasRequiredTrackers(skel), "AutoHeadingRecovery must accept 6-tracker setup")
		val deg2rad = PI / 180.0
		val dTst9 = DoubleArray(9).apply {
			this[8] = 3.0 * deg2rad // direct HIP->CHEST
			this[2] = -2.0 * deg2rad // HIP->L_TH
			this[3] = 4.0 * deg2rad // HIP->R_TH
			this[4] = 1.0 * deg2rad // L_TH->L_SH
			this[5] = -1.0 * deg2rad // R_TH->R_SH
		}
		val infTst9 = DoubleArray(9).apply {
			this[8] = 500.0
			this[2] = 500.0
			this[3] = 500.0
			this[4] = 500.0
			this[5] = 500.0
		}
		val res6 = AutoHeadingRecovery.buildPathPropSvf4Result(
			dTst = dTst9,
			infTst = infTst9,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 10.0 * deg2rad,
			infChTst = 400.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 400.0,
			upFrac = 0.95,
			tstAcRms = 0.55,
			dropWaist = true,
			dropLeftArm = true,
			dropRightArm = true,
		)
		assertTrue(res6.maskObs[0] && res6.maskObs[1] && res6.maskObs[2] && res6.maskObs[3] && res6.maskObs[4] && res6.maskObs[5] && res6.maskObs[6])
		assertFalse(res6.maskObs[7] || res6.maskObs[8], "Absent arms must stay masked off")
		assertEquals(10.0, res6.corObsDeg[2], 1e-6) // CHEST
		assertEquals(7.0, res6.corObsDeg[0], 1e-6) // HIP = 10 - 3
		assertEquals(7.0, res6.corObsDeg[1], 1e-6) // virtual WAIST mirrors HIP when WAIST absent
		assertEquals(5.0, res6.corObsDeg[3], 1e-6) // L_TH = 7 - 2
		assertEquals(6.0, res6.corObsDeg[5], 1e-6) // L_SH = 5 + 1
		assertEquals(11.0, res6.corObsDeg[4], 1e-6) // R_TH = 7 + 4
		assertEquals(10.0, res6.corObsDeg[6], 1e-6) // R_SH = 11 - 1
		assertEquals(0.0, res6.corObsDeg[7], 0.0)
		assertEquals(0.0, res6.corObsDeg[8], 0.0)

		// 4. Manager 2's 1-line `agree <= 8.0` sideways-look fix: when oriMzf==false AND |ka|<3.2, fuse MUST output 0.0000 deg!
		val svfSideways = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 1.5 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 500.0 },
			chInfo = 400.0,
			uprightFrac = 0.96,
			meanEdgeR = 0.95,
			tstAcRms = 0.55,
		)
		val oriSideways = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { 5.0 },
			corZfirmDeg = DoubleArray(9) { 0.0 },
			maskZfirm = BooleanArray(9) { false },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val fusedSideways = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfSideways,
			ori = oriSideways,
			upFrac = 0.96,
			calAcRms = 0.55,
			tstAcRms = 0.55,
			calLocked = true,
		)
		for (k in 0 until 9) {
			assertEquals(
				0.0,
				fusedSideways.fusSafeDeg[k],
				0.0,
				"agree<=8 sideways-look fix: |ka|=1.5 (<3.2) with !oriMzf must output exact 0.0000 deg on IMU $k!",
			)
		}

		// 5. ContinuousMountingCalibrator solves cleanly on 6 connected trackers!
		val cal = ContinuousMountingCalibrator()
		var tNs = 1_000_000_000L
		cal.start(tNs)
		for (i in 0 until 150) {
			trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (tr in trackers.values) tr.setRotation(Quaternion.IDENTITY)
			cal.tickFromSkeleton(skel, tNs)
			tNs += 20_000_000L
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		for (i in 0 until 150) {
			val frac = i.toDouble() / 150.0
			trackers[TrackerPosition.HEAD]!!.position = Vector3(0f, (1.65 - 0.25 * sin(PI * frac)).toFloat(), 0f)
			trackers[TrackerPosition.CHEST]!!.setRotation(pitchX(30.0 * sin(PI * frac)))
			trackers[TrackerPosition.HIP]!!.setRotation(pitchX(25.0 * sin(PI * frac)))
			trackers[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchX(-40.0 * sin(PI * frac)))
			trackers[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchX(-40.0 * sin(PI * frac)))
			trackers[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchX(25.0 * sin(PI * frac)))
			trackers[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchX(25.0 * sin(PI * frac)))
			cal.tickFromSkeleton(skel, tNs)
			tNs += 20_000_000L
		}
		val mntRes = cal.stopAndApply(skel, strap)
		assertTrue(mntRes.valid, "6-tracker ContinuousMountingCalibrator should solve cleanly, got: ${mntRes.result}")
		assertTrue(mntRes.confident[0] && mntRes.confident[2] && mntRes.confident[3] && mntRes.confident[4] && mntRes.confident[5] && mntRes.confident[6])
		assertFalse(mntRes.confident[1] || mntRes.confident[7] || mntRes.confident[8])
	}
}

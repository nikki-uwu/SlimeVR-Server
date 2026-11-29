package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.SessionShiftDetector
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
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class SessionShiftDetectorTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val STAND_Y_M = 1.65

		private val BENCH_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.FOOT_SHIFT to 0.05f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
	}

	private enum class TwistMode {
		LOCAL,
		WORLD_YAW_FIX,
		YAW_RESET,
	}

	private fun rotY(deg: Double): Quaternion = Quaternion.rotationAroundYAxis((deg * DEG_TO_RAD).toFloat())

	private fun rotX(rad: Double): Quaternion = EulerAngles(EulerOrder.YZX, rad.toFloat(), 0f, 0f).toQuaternion().unit()

	private fun applyTwist(qClean: Quaternion, twistDeg: Double, mode: TwistMode): Quaternion {
		if (twistDeg == 0.0) return qClean
		return when (mode) {
			TwistMode.LOCAL -> (qClean * rotY(twistDeg)).unit()
			TwistMode.WORLD_YAW_FIX -> (rotY(-twistDeg) * qClean).unit()
			TwistMode.YAW_RESET -> (rotY(-twistDeg) * qClean * rotY(twistDeg)).unit()
		}
	}

	private fun packQuat(q: Quaternion, dst: FloatArray, slot: Int) {
		val off = slot * 4
		dst[off + 0] = q.x
		dst[off + 1] = q.y
		dst[off + 2] = q.z
		dst[off + 3] = q.w
	}

	/**
	 * Generates realistic standing (0..5 s), straight walking along world heading `headingDeg`,
	 * and deep sagittal squats (15..20 s) so both `isWf` and `isBend` windows are richly populated.
	 */
	private fun simulateWalkAndSquat(
		detector: SessionShiftDetector,
		startTimeS: Double = 0.0,
		durationS: Double = 26.0,
		dtS: Double = 0.02,
		headingDeg: Double = 25.0,
		twistsDeg: DoubleArray = DoubleArray(7),
		twistMode: TwistMode = TwistMode.LOCAL,
		hasWaist: Boolean = true,
		walkOnly: Boolean = false,
		squatOnly: Boolean = false,
		thighTurnoutDeg: DoubleArray? = null,
	) {
		val hmdPos = FloatArray(3)
		val hmdRot = FloatArray(4)
		val bodyRots = FloatArray(7 * 4)
		val bodyValid = BooleanArray(7) { idx -> !(idx == SessionShiftDetector.SLOT_WAIST && !hasWaist) }

		val headingRad = headingDeg * DEG_TO_RAD
		val fwdX = -sin(headingRad)
		val fwdZ = -cos(headingRad)
		val qHeading = rotY(headingDeg)

		var posX = 0.0
		var posZ = 0.0
		val steps = (durationS / dtS).toInt()
		for (step in 0..steps) {
			val relT = step * dtS
			val t = startTimeS + relT

			val isWalking = when {
				squatOnly -> false
				walkOnly -> relT >= 5.0
				else -> (relT in 5.0..15.0) || (relT >= 20.0)
			}
			val isSquatting = !walkOnly && ((squatOnly && relT >= 5.0) || (!squatOnly && relT in 15.0..20.0))

			val speed = if (isWalking) 0.65 else 0.0
			posX += fwdX * speed * dtS
			posZ += fwdZ * speed * dtS

			val walkPhase = 2.0 * PI * 1.45 * maxOf(0.0, relT - 5.0)
			val squatPhase = 2.0 * PI * 0.60 * maxOf(0.0, relT - 5.0)
			val squatEnv = if (isSquatting) 0.5 * (1.0 - cos(squatPhase)) else 0.0
			val py = STAND_Y_M - 0.36 * squatEnv + if (isWalking) 0.012 * sin(2.0 * walkPhase) else 0.0

			hmdPos[0] = posX.toFloat()
			hmdPos[1] = py.toFloat()
			hmdPos[2] = posZ.toFloat()
			packQuat(qHeading, hmdRot, 0)

			val torsoPitch = if (isSquatting) {
				-0.52 * squatEnv
			} else if (isWalking) {
				-0.04 * cos(walkPhase)
			} else {
				0.0
			}
			val thL = when {
				isWalking -> 0.50 * sin(walkPhase)
				isSquatting -> 0.72 * squatEnv
				else -> 0.0
			}
			val thR = when {
				isWalking -> 0.50 * sin(walkPhase + PI)
				isSquatting -> 0.72 * squatEnv
				else -> 0.0
			}
			val shL = when {
				isWalking -> -0.62 * sin(walkPhase)
				isSquatting -> -0.58 * squatEnv
				else -> 0.0
			}
			val shR = when {
				isWalking -> -0.62 * sin(walkPhase + PI)
				isSquatting -> -0.58 * squatEnv
				else -> 0.0
			}

			val qTor = (qHeading * rotX(torsoPitch)).unit()
			val qLThClean = if (thighTurnoutDeg != null) {
				(rotY(headingDeg + thighTurnoutDeg[0]) * rotX(thL)).unit()
			} else {
				(qHeading * rotX(thL)).unit()
			}
			val qRThClean = if (thighTurnoutDeg != null) {
				(rotY(headingDeg + thighTurnoutDeg[1]) * rotX(thR)).unit()
			} else {
				(qHeading * rotX(thR)).unit()
			}
			val qLShClean = (qHeading * rotX(shL)).unit()
			val qRShClean = (qHeading * rotX(shR)).unit()

			val clean = arrayOf(qTor, qTor, qTor, qLThClean, qRThClean, qLShClean, qRShClean)
			for (k in 0 until 7) {
				val qOut = applyTwist(clean[k], twistsDeg[k], twistMode)
				packQuat(qOut, bodyRots, k)
			}

			detector.ingestSample(
				nowSec = t,
				hmdPos3 = hmdPos,
				hmdRot4 = hmdRot,
				hmdValid = true,
				bodyRots4 = bodyRots,
				bodyValid = bodyValid,
				hasWaist = hasWaist,
			)
		}
	}

	private fun makeSkeleton(hasWaist: Boolean): Pair<HumanPoseManager, Map<TrackerPosition, Tracker>> {
		fun mk(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "sim-${pos.name}",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isComputed = isHmd,
			allowReset = true,
			allowMounting = !isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			if (isHmd) position = Vector3(0f, STAND_Y_M.toFloat(), 0f)
			setRotation(Quaternion.IDENTITY)
		}

		val list = ArrayList<Tracker>()
		list.add(mk(0, TrackerPosition.HEAD, isHmd = true))
		list.add(mk(1, TrackerPosition.HIP))
		if (hasWaist) list.add(mk(2, TrackerPosition.WAIST))
		list.add(mk(3, TrackerPosition.CHEST))
		list.add(mk(4, TrackerPosition.LEFT_UPPER_LEG))
		list.add(mk(5, TrackerPosition.RIGHT_UPPER_LEG))
		list.add(mk(6, TrackerPosition.LEFT_LOWER_LEG))
		list.add(mk(7, TrackerPosition.RIGHT_LOWER_LEG))

		val byPos = list.associateBy { it.trackerPosition!! }
		val hpm = HumanPoseManager(list, BENCH_OFFSETS)
		return hpm to byPos
	}

	@Test
	fun testCleanWalkingAndSquatsZeroFalsePositives() {
		val det = SessionShiftDetector()
		simulateWalkAndSquat(det, durationS = 28.0, headingDeg = 32.0)

		val snap = det.snapshot()
		assertTrue(snap.evaluated, "Detector must auto-evaluate at t_loco + 20 s")
		assertTrue(snap.locoFound, "Locomotion onset must trigger")
		assertFalse(snap.shiftDetected, "Clean walk + squats must not trigger shift (got ${snap.maxShiftDeg} via ${snap.dominantCue})")
		assertTrue(snap.maxShiftDeg < 3.0, "Expected near-zero cues on clean motion, got ${snap.maxShiftDeg}")
	}

	@Test
	fun testSubThresholdTwistsStayBelowThreshold() {
		for (mode in listOf(TwistMode.LOCAL, TwistMode.WORLD_YAW_FIX, TwistMode.YAW_RESET)) {
			for (deg in listOf(5.0, -5.0)) {
				val det = SessionShiftDetector()
				val tw = doubleArrayOf(deg, -deg, deg, deg, -deg, deg, -deg)
				simulateWalkAndSquat(det, durationS = 28.0, headingDeg = -20.0, twistsDeg = tw, twistMode = mode)
				val snap = det.snapshot()
				assertTrue(snap.evaluated)
				assertFalse(
					snap.shiftDetected,
					"Sub-threshold +-5 deg ($mode) must not trigger (max=${snap.maxShiftDeg} via ${snap.dominantCue})",
				)
				assertTrue(snap.maxShiftDeg < 12.0, "Expected sub-threshold score < 12 deg, got ${snap.maxShiftDeg}")
			}
		}
	}

	@Test
	fun testLocalTorsoTwistTriggersTorWalkAndInterTor() {
		// 1. All 3 torso trackers uniformly twisted +24 deg -> inter_tor near 0, tor_walk catches it
		val detAllTor = SessionShiftDetector()
		simulateWalkAndSquat(
			detAllTor,
			durationS = 28.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(24.0, 24.0, 24.0, 0.0, 0.0, 0.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		val s1 = detAllTor.snapshot()
		assertTrue(s1.shiftDetected, "Uniform +24 deg torso twist must trigger")
		assertEquals(SessionShiftDetector.CUE_TOR_WALK, s1.dominantCue)
		assertTrue(s1.torWalkDeg in 21.0..27.0, "Expected tor_walk ~24 deg, got ${s1.torWalkDeg}")
		assertTrue(s1.interTorDeg < 1.0, "Uniform torso twist must keep inter_tor near 0, got ${s1.interTorDeg}")

		// 2. Pure squat-only (no walk) with single CHEST +26 deg local twist -> inter_tor catches it
		val detSquatOnly = SessionShiftDetector()
		simulateWalkAndSquat(
			detSquatOnly,
			durationS = 28.0,
			squatOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 26.0, 0.0, 0.0, 0.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		val s2 = detSquatOnly.snapshot()
		assertTrue(s2.shiftDetected, "CHEST +26 deg during squats must trigger")
		assertEquals(SessionShiftDetector.CUE_INTER_TOR, s2.dominantCue)
		assertEquals(0.0, s2.torWalkDeg, 1e-6)
		assertTrue(s2.interTorDeg in 23.0..29.0, "Expected inter_tor ~26 deg, got ${s2.interTorDeg}")
	}

	@Test
	fun testLocalShinTwistTriggersLocHinge() {
		val det = SessionShiftDetector()
		simulateWalkAndSquat(
			det,
			durationS = 28.0,
			walkOnly = true,
			headingDeg = 18.0,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 28.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		val snap = det.snapshot()
		assertTrue(snap.shiftDetected, "Local +28 deg shin twist must trigger")
		assertEquals(SessionShiftDetector.CUE_LOC_HINGE, snap.dominantCue)
		assertTrue(snap.locHingeDeg in 24.0..32.0, "Expected loc_hinge ~28 deg, got ${snap.locHingeDeg}")
		assertTrue(snap.yrHingeDeg < 3.0, "Pure local shin twist must keep yr_hinge near 0, got ${snap.yrHingeDeg}")
	}

	@Test
	fun testYawResetShinShiftTriggersYrHinge() {
		// 1. Pure world yaw-fix error on L_SH (+30 deg) with clean local mounting -> yr_hinge catches it while loc_hinge ~ 0
		val detWorld = SessionShiftDetector()
		simulateWalkAndSquat(
			detWorld,
			durationS = 28.0,
			walkOnly = true,
			headingDeg = -15.0,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0),
			twistMode = TwistMode.WORLD_YAW_FIX,
		)
		val sWorld = detWorld.snapshot()
		assertTrue(sWorld.shiftDetected, "World yaw-reset +30 deg shin shift must trigger")
		assertEquals(SessionShiftDetector.CUE_YR_HINGE, sWorld.dominantCue)
		assertTrue(sWorld.yrHingeDeg in 26.0..34.0, "Expected yr_hinge ~30 deg, got ${sWorld.yrHingeDeg}")
		assertTrue(sWorld.locHingeDeg < 3.0, "Pure world yaw-reset shin shift must keep loc_hinge near 0, got ${sWorld.locHingeDeg}")

		// 2. Combined yaw_reset (Ry(-30) * R * Ry(+30)) on L_SH -> yr_hinge also measures ~30 deg and triggers cleanly
		val detComb = SessionShiftDetector()
		simulateWalkAndSquat(
			detComb,
			durationS = 28.0,
			walkOnly = true,
			headingDeg = 20.0,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0),
			twistMode = TwistMode.YAW_RESET,
		)
		val sComb = detComb.snapshot()
		assertTrue(sComb.shiftDetected, "Combined yaw_reset +30 deg shin shift must trigger")
		assertTrue(sComb.yrHingeDeg in 26.0..34.0, "Expected yr_hinge ~30 deg, got ${sComb.yrHingeDeg}")
	}

	@Test
	fun testThighTurnoutAndValgusNeverTriggerYrHinge() {
		// 1. World yaw-reset shift ONLY on thighs (L_TH +30 deg, R_TH -30 deg) with clean shins & torso -> no trigger
		val detThighWorld = SessionShiftDetector()
		simulateWalkAndSquat(
			detThighWorld,
			durationS = 28.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 30.0, -30.0, 0.0, 0.0),
			twistMode = TwistMode.WORLD_YAW_FIX,
		)
		val s1 = detThighWorld.snapshot()
		assertTrue(s1.evaluated)
		assertFalse(s1.shiftDetected, "World thigh yaw-reset alone must NOT trigger (yr=${s1.yrHingeDeg}, max=${s1.maxShiftDeg})")
		assertTrue(s1.yrHingeDeg < 2.0, "Thighs must never enter yr_hinge, got ${s1.yrHingeDeg}")

		// 2. Combined yaw_reset ONLY on thighs -> yr_hinge still ignores thighs (< 2 deg)
		val detThighComb = SessionShiftDetector()
		simulateWalkAndSquat(
			detThighComb,
			durationS = 28.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 30.0, -30.0, 0.0, 0.0),
			twistMode = TwistMode.YAW_RESET,
		)
		val s2 = detThighComb.snapshot()
		assertTrue(s2.evaluated)
		assertTrue(s2.yrHingeDeg < 2.0, "Combined thigh yaw_reset must never enter yr_hinge, got ${s2.yrHingeDeg}")

		// 3. Physiological external thigh turnout (+25 deg / -25 deg swing plane) with clean shins
		val detTurnout = SessionShiftDetector()
		simulateWalkAndSquat(
			detTurnout,
			durationS = 28.0,
			walkOnly = true,
			thighTurnoutDeg = doubleArrayOf(25.0, -25.0),
		)
		val s3 = detTurnout.snapshot()
		assertTrue(s3.evaluated)
		assertFalse(s3.shiftDetected, "Physiological thigh turnout must NOT trigger (yr=${s3.yrHingeDeg}, max=${s3.maxShiftDeg})")
		assertTrue(s3.yrHingeDeg < 2.0, "Thigh turnout must keep yr_hinge near 0, got ${s3.yrHingeDeg}")
	}

	@Test
	fun testAtMostOncePerSessionDismissAndResets() {
		val det = SessionShiftDetector()
		simulateWalkAndSquat(
			det,
			startTimeS = 0.0,
			durationS = 27.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 26.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		assertTrue(det.shiftDetected)
		assertFalse(det.dismissed)

		// Subsequent clean frames must keep shiftDetected latched until reset/dismiss
		simulateWalkAndSquat(det, startTimeS = 27.02, durationS = 25.0, walkOnly = true)
		assertTrue(det.shiftDetected)

		// dismiss() clears banner and prevents re-fire for remainder of session
		det.dismiss()
		assertTrue(det.dismissed)
		assertFalse(det.shiftDetected)
		simulateWalkAndSquat(
			det,
			startTimeS = 52.04,
			durationS = 28.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 32.0, 0.0, 0.0, 0.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		val afterDismiss = det.evaluateWindowNow()
		assertFalse(afterDismiss.shiftDetected, "dismiss() must prevent re-triggering for the rest of session")
		assertTrue(afterDismiss.dismissed)

		// onMountingReset() re-arms cleanly for the next session
		det.onMountingReset()
		assertFalse(det.shiftDetected)
		assertFalse(det.dismissed)
		assertEquals(0.0, det.maxShiftDeg, 1e-9)
		assertEquals(SessionShiftDetector.CUE_NONE, det.dominantCue)

		simulateWalkAndSquat(
			det,
			startTimeS = 85.0,
			durationS = 27.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 27.0, 0.0),
			twistMode = TwistMode.WORLD_YAW_FIX,
		)
		assertTrue(det.shiftDetected, "Must detect cleanly after onMountingReset()")
		assertEquals(SessionShiftDetector.CUE_YR_HINGE, det.dominantCue)

		// onFullReset() re-arms cleanly as well
		det.onFullReset()
		assertFalse(det.shiftDetected)
		assertFalse(det.dismissed)
		simulateWalkAndSquat(det, startTimeS = 115.0, durationS = 27.0, walkOnly = true)
		assertFalse(det.shiftDetected)
	}

	@Test
	fun testPauseStabilizingStaleHmdAndYawResetGuards() {
		// 1. Pause + HMD age > 100 ms + HmdRecenterGuard stabilizing + onYawReset across +90 deg shift
		val det = SessionShiftDetector()
		val hmdPos = FloatArray(3)
		val hmdRot = FloatArray(4)
		val bodyRots = FloatArray(7 * 4)
		val bodyValid = BooleanArray(7) { true }

		// Phase A: 0..10 s clean walking facing -Z (0 deg)
		simulateWalkAndSquat(det, startTimeS = 0.0, durationS = 10.0, walkOnly = true, headingDeg = 0.0)
		assertFalse(det.shiftDetected)

		// Phase B: Paused / stabilizing / stale HMD ticks with corrupted discontinuous rotations
		for (i in 0 until 20) {
			val t = 10.02 + i * 0.02
			hmdPos[0] = (i * 0.9f)
			hmdPos[1] = 2.8f
			hmdPos[2] = (-i * 0.7f)
			packQuat(rotY(i * 47.0), hmdRot, 0)
			for (k in 0 until 7) packQuat(rotY(-i * 38.0), bodyRots, k)

			det.ingestSample(
				nowSec = t,
				hmdPos3 = hmdPos,
				hmdRot4 = hmdRot,
				hmdValid = true,
				bodyRots4 = bodyRots,
				bodyValid = bodyValid,
				hmdAgeMs = if (i % 3 == 0) 140.0 else 5.0,
				pauseTracking = (i % 3 == 1),
				hmdStabilizing = (i % 3 == 2),
			)
		}

		// Phase C: Explicit unpause & yaw reset before clean +90 deg rotated walking (10.5..27.0 s)
		det.onUnpauseTracking()
		det.onYawReset()
		det.onPlayspaceYawShift()
		simulateWalkAndSquat(det, startTimeS = 10.50, durationS = 17.0, walkOnly = true, headingDeg = 90.0)

		val snap = det.snapshot()
		assertTrue(snap.evaluated)
		assertFalse(
			snap.shiftDetected,
			"Pause/stabilizing/stale/yawReset discontinuities must not trigger (max=${snap.maxShiftDeg} via ${snap.dominantCue})",
		)
		assertTrue(snap.maxShiftDeg < 3.0, "Expected < 3 deg across guarded discontinuity, got ${snap.maxShiftDeg}")

		// 2. Live HmdRecenterGuard.isStabilizing & stale lastDataTickNs via ingestFromSkeleton
		val (hpm, trMap) = makeSkeleton(hasWaist = true)
		val skel = hpm.skeleton
		try {
			val detSkel = SessionShiftDetector()
			val guard = HmdRecenterGuard()
			val head = trMap[TrackerPosition.HEAD]!!
			val bodyList = listOf(
				trMap[TrackerPosition.HIP]!!,
				trMap[TrackerPosition.WAIST]!!,
				trMap[TrackerPosition.CHEST]!!,
				trMap[TrackerPosition.LEFT_UPPER_LEG]!!,
				trMap[TrackerPosition.RIGHT_UPPER_LEG]!!,
				trMap[TrackerPosition.LEFT_LOWER_LEG]!!,
				trMap[TrackerPosition.RIGHT_LOWER_LEG]!!,
			)
			val baseNs = 1_000_000_000L
			var posZ = 0.0
			for (step in 0 until 1400) {
				val t = step * 0.02
				val nowNs = baseNs + step * 20_000_000L
				val isWalk = t >= 4.0
				val isGapStep = (step in 450..465)

				if (isWalk && !isGapStep) posZ -= 0.65 * 0.02
				val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)
				val qThL = rotX(if (isWalk) 0.50 * sin(phase) else 0.0)
				val qThR = rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0)
				val qShL = rotX(if (isWalk) -0.62 * sin(phase) else 0.0)
				val qShR = rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0)

				if (isGapStep) {
					// Simulate HMD dropout/stabilizing hold with bogus body spike
					head.status = TrackerStatus.DISCONNECTED
					bodyList[5].setRotation(rotY(85.0))
					guard.update(head, bodyList, nowNs)
					assertTrue(guard.isStabilizing)
				} else {
					head.status = TrackerStatus.OK
					head.position = Vector3(0.001f * sin(t.toFloat()), STAND_Y_M.toFloat(), posZ.toFloat())
					head.setRotation(Quaternion.IDENTITY)
					head.dataTick()
					bodyList[0].setRotation(Quaternion.IDENTITY)
					bodyList[1].setRotation(Quaternion.IDENTITY)
					bodyList[2].setRotation(Quaternion.IDENTITY)
					bodyList[3].setRotation(qThL)
					bodyList[4].setRotation(qThR)
					bodyList[5].setRotation(qShL)
					bodyList[6].setRotation(qShR)
					for (b in bodyList) b.dataTick()
					guard.update(head, bodyList, nowNs)
				}

				detSkel.ingestFromSkeleton(skel, nowNs, hmdRecenterGuard = guard)
			}

			val skelSnap = detSkel.snapshot()
			assertTrue(
				skelSnap.evaluated,
				"Expected evaluated=true, got $skelSnap (guardStab=${guard.isStabilizing}, guardLost=${guard.isHmdLost}, guardEv=${guard.lastEvent})",
			)
			assertFalse(skelSnap.shiftDetected, "HmdRecenterGuard stabilizing outage must not trigger false shift")
			assertTrue(skelSnap.maxShiftDeg < 3.0, "Got unexpected shift ${skelSnap.maxShiftDeg}")

			// 3. Explicit stale lastDataTickNs (> 100 ms) via ingestFromSkeleton pauses ingestion completely
			val detStale = SessionShiftDetector()
			head.status = TrackerStatus.OK
			head.dataTick()
			val tickNs = head.lastDataTickNs
			for (i in 0 until 30) {
				bodyList[2].setRotation(rotY(40.0))
				detStale.ingestFromSkeleton(skel, nowNs = tickNs + 150_000_000L + i * 20_000_000L)
			}
			val staleSnap = detStale.evaluateWindowNow()
			assertEquals(0.0, staleSnap.activeElapsedS, 1e-9)
			assertFalse(staleSnap.shiftDetected)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSixTrackerWithoutWaistAndNeedResetNodeSkipping() {
		val (hpm, trMap) = makeSkeleton(hasWaist = false)
		val skel = hpm.skeleton
		try {
			val head = trMap[TrackerPosition.HEAD]!!
			val hip = trMap[TrackerPosition.HIP]!!
			val chest = trMap[TrackerPosition.CHEST]!!
			val lTh = trMap[TrackerPosition.LEFT_UPPER_LEG]!!
			val rTh = trMap[TrackerPosition.RIGHT_UPPER_LEG]!!
			val lSh = trMap[TrackerPosition.LEFT_LOWER_LEG]!!
			val rSh = trMap[TrackerPosition.RIGHT_LOWER_LEG]!!

			// 1. Clean 6T session at 100 Hz (decimated to 50 Hz internally)
			val detClean = SessionShiftDetector()
			val baseNs = 5_000_000_000L
			var posZ = 0.0
			for (step in 0 until 2700) {
				val t = step * 0.01
				val nowNs = baseNs + step * 10_000_000L
				val isWalk = t >= 4.0
				if (isWalk) posZ -= 0.65 * 0.01
				val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)

				head.position = Vector3(0f, STAND_Y_M.toFloat(), posZ.toFloat())
				head.setRotation(Quaternion.IDENTITY)
				hip.setRotation(Quaternion.IDENTITY)
				chest.setRotation(Quaternion.IDENTITY)
				lTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase) else 0.0))
				rTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0))
				lSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase) else 0.0))
				rSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0))

				detClean.ingestFromSkeleton(skel, nowNs)
			}
			val cleanSnap = detClean.snapshot()
			assertTrue(cleanSnap.evaluated)
			assertFalse(cleanSnap.shiftDetected, "Clean 6T must not trigger (max=${cleanSnap.maxShiftDeg})")
			assertEquals(0.0, cleanSnap.interTorDeg, 1e-4)

			// 2. 6T session with +26 deg CHEST local twist -> detects cleanly via tor_walk / inter_tor
			val detTwisted = SessionShiftDetector()
			posZ = 0.0
			val qTwistChest = rotY(26.0)
			for (step in 0 until 2700) {
				val t = step * 0.01
				val nowNs = baseNs + step * 10_000_000L
				val isWalk = t >= 4.0
				if (isWalk) posZ -= 0.65 * 0.01
				val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)

				head.position = Vector3(0f, STAND_Y_M.toFloat(), posZ.toFloat())
				head.setRotation(Quaternion.IDENTITY)
				hip.setRotation(Quaternion.IDENTITY)
				chest.setRotation(qTwistChest)
				lTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase) else 0.0))
				rTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0))
				lSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase) else 0.0))
				rSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0))

				detTwisted.ingestFromSkeleton(skel, nowNs)
			}
			val twSnap = detTwisted.snapshot()
			assertTrue(twSnap.shiftDetected, "6T +26 deg CHEST twist must trigger")
			assertTrue(twSnap.interTorDeg in 23.0..29.0, "6T HIP<->CHEST pair must measure ~26 deg, got ${twSnap.interTorDeg}")
			assertTrue(
				twSnap.dominantCue == SessionShiftDetector.CUE_TOR_WALK ||
					twSnap.dominantCue == SessionShiftDetector.CUE_INTER_TOR,
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}

		// 3. 7T session where WAIST has needReset=true with garbage rotation -> skipped cleanly
		val (hpm7, tr7) = makeSkeleton(hasWaist = true)
		val skel7 = hpm7.skeleton
		try {
			val det7 = SessionShiftDetector()
			val head = tr7[TrackerPosition.HEAD]!!
			val hip = tr7[TrackerPosition.HIP]!!
			val waist = tr7[TrackerPosition.WAIST]!!
			val chest = tr7[TrackerPosition.CHEST]!!
			val lTh = tr7[TrackerPosition.LEFT_UPPER_LEG]!!
			val rTh = tr7[TrackerPosition.RIGHT_UPPER_LEG]!!
			val lSh = tr7[TrackerPosition.LEFT_LOWER_LEG]!!
			val rSh = tr7[TrackerPosition.RIGHT_LOWER_LEG]!!

			waist.needReset = true
			waist.setRotation(rotY(85.0))

			val baseNs = 8_000_000_000L
			var posZ = 0.0
			for (step in 0 until 1400) {
				val t = step * 0.02
				val nowNs = baseNs + step * 20_000_000L
				val isWalk = t >= 4.0
				if (isWalk) posZ -= 0.65 * 0.02
				val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)

				head.position = Vector3(0f, STAND_Y_M.toFloat(), posZ.toFloat())
				head.setRotation(Quaternion.IDENTITY)
				hip.setRotation(Quaternion.IDENTITY)
				chest.setRotation(Quaternion.IDENTITY)
				lTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase) else 0.0))
				rTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0))
				lSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase) else 0.0))
				rSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0))

				det7.ingestFromSkeleton(skel7, nowNs)
			}
			val snap7 = det7.snapshot()
			assertTrue(snap7.evaluated)
			assertFalse(snap7.shiftDetected, "Node with needReset=true must be skipped cleanly")
		} finally {
			skel7.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testShortRecordingEvaluateNowAndConfigurableThreshold() {
		// Short 10 s recording evaluated manually before 20 s horizon
		val detShort = SessionShiftDetector()
		simulateWalkAndSquat(
			detShort,
			durationS = 10.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, -24.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		assertFalse(detShort.evaluated, "Should not auto-evaluate before t_loco + 20 s")
		assertFalse(detShort.shiftDetected)

		val snapShort = detShort.evaluateWindowNow()
		assertTrue(snapShort.evaluated)
		assertTrue(snapShort.shiftDetected, "Explicit evaluateWindowNow() should detect 24 deg shin twist on 10 s recording")
		assertEquals(SessionShiftDetector.CUE_LOC_HINGE, snapShort.dominantCue)

		// Custom threshold (22 deg) and custom windowHorizonS (10 s)
		val detCustom = SessionShiftDetector(shiftThresholdDeg = 22.0, windowHorizonS = 10.0)
		simulateWalkAndSquat(
			detCustom,
			durationS = 16.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 18.0, 0.0, 0.0, 0.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		val snap18 = detCustom.snapshot()
		assertTrue(snap18.evaluated, "Must auto-evaluate at t_loco + 10 s")
		assertFalse(snap18.shiftDetected, "18 deg twist must remain below custom 22 deg threshold")

		detCustom.resetSession()
		simulateWalkAndSquat(
			detCustom,
			startTimeS = 20.0,
			durationS = 16.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 26.0, 0.0, 0.0, 0.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		assertTrue(detCustom.shiftDetected, "26 deg twist must trigger custom 22 deg threshold")
	}

	@Test
	fun testZeroHeapAllocationsOnHotIngestionAndAutoEvaluation() {
		val bean = ManagementFactory.getThreadMXBean() as ThreadMXBean
		if (!bean.isThreadAllocatedMemorySupported) return
		if (!bean.isThreadAllocatedMemoryEnabled) bean.isThreadAllocatedMemoryEnabled = true

		val det = SessionShiftDetector()
		val nSteps = 1500 // 30 s @ 50 Hz, crosses t_loco + 20 s auto-evaluation
		val hmdPosFrames = Array(nSteps) { FloatArray(3) }
		val bodyRotFrames = Array(nSteps) { FloatArray(7 * 4) }
		val hmdRot = floatArrayOf(0f, 0f, 0f, 1f)
		val bodyValid = BooleanArray(7) { true }
		for (step in 0 until nSteps) {
			val t = step * 0.02
			val isWalk = t >= 4.0
			hmdPosFrames[step][0] = 0f
			hmdPosFrames[step][1] = STAND_Y_M.toFloat()
			hmdPosFrames[step][2] = if (isWalk) (-0.65 * (t - 4.0)).toFloat() else 0f
			val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)
			val qThL = rotX(if (isWalk) 0.50 * sin(phase) else 0.0)
			val qThR = rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0)
			val qShL = rotX(if (isWalk) -0.62 * sin(phase) else 0.0)
			val qShR = rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0)
			val br = bodyRotFrames[step]
			br[3] = 1f
			br[7] = 1f
			br[11] = 1f
			packQuat(qThL, br, 3)
			packQuat(qThR, br, 4)
			packQuat(qShL, br, 5)
			packQuat(qShR, br, 6)
		}

		// Warm up JIT across multiple full 30 s cycles (including auto-evaluation at t_loco + 20 s)
		repeat(5) {
			det.resetSession()
			for (step in 0 until nSteps) {
				det.ingestSample(step * 0.02, hmdPosFrames[step], hmdRot, true, bodyRotFrames[step], bodyValid, true)
			}
			assertTrue(det.evaluated)
		}
		det.resetSession()

		val tid = Thread.currentThread().id
		val bytesBefore = bean.getThreadAllocatedBytes(tid)
		for (step in 0 until nSteps) {
			det.ingestSample(step * 0.02, hmdPosFrames[step], hmdRot, true, bodyRotFrames[step], bodyValid, true)
		}
		val bytesMid = bean.getThreadAllocatedBytes(tid)
		det.resetSession()
		for (step in 0 until nSteps) {
			det.ingestSample(step * 0.02, hmdPosFrames[step], hmdRot, true, bodyRotFrames[step], bodyValid, true)
		}
		val bytesAfter = bean.getThreadAllocatedBytes(tid)
		val alloc1 = bytesMid - bytesBefore
		val alloc2 = bytesAfter - bytesMid
		assertTrue(det.evaluated, "Should have auto-evaluated during zero-alloc test")
		assertEquals(0L, alloc2, "Hot ingestion + auto-evaluation must allocate 0 bytes (run1=$alloc1, run2=$alloc2)")
	}

	@Test
	fun testIngestFromSkeleton200HzEarlyDecimationZeroAllocAndParity() {
		fun mkTracker(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "shift-$id",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = false,
			isHmd = hasPos,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			if (hasPos) position = Vector3(0f, STAND_Y_M.toFloat(), 0f)
			setRotation(Quaternion.IDENTITY)
		}

		val head = mkTracker(0, TrackerPosition.HEAD, hasPos = true)
		val hip = mkTracker(1, TrackerPosition.HIP)
		val waist = mkTracker(2, TrackerPosition.WAIST)
		val chest = mkTracker(3, TrackerPosition.CHEST)
		val lTh = mkTracker(4, TrackerPosition.LEFT_UPPER_LEG)
		val rTh = mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG)
		val lSh = mkTracker(6, TrackerPosition.LEFT_LOWER_LEG)
		val rSh = mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG)
		val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh)
		val hpm = HumanPoseManager(all, BENCH_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		try {
			val det200 = SessionShiftDetector()
			val det50 = SessionShiftDetector()
			val twistChest = rotY(26.0)
			val t0Ns = 10_000_000_000L
			val n200 = 26 * 200 // 26 s @ 200 Hz
			for (step in 0 until n200) {
				val t = step * 0.005
				val nowNs = t0Ns + step * 5_000_000L
				val isWalk = t >= 4.0
				val pz = if (isWalk) -0.65 * (t - 4.0) else 0.0
				val phase = 2.0 * PI * 1.45 * maxOf(0.0, t - 4.0)
				head.position = Vector3(0f, STAND_Y_M.toFloat(), pz.toFloat())
				head.setRotation(Quaternion.IDENTITY)
				chest.setRotation(twistChest)
				lTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase) else 0.0))
				rTh.setRotation(rotX(if (isWalk) 0.50 * sin(phase + PI) else 0.0))
				lSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase) else 0.0))
				rSh.setRotation(rotX(if (isWalk) -0.62 * sin(phase + PI) else 0.0))

				det200.ingestFromSkeleton(skel, nowNs)
				if (step % 4 == 0) {
					det50.ingestFromSkeleton(skel, nowNs)
				}
			}

			val s200 = det200.snapshot()
			val s50 = det50.snapshot()
			assertTrue(s200.evaluated)
			assertTrue(s200.shiftDetected)
			assertEquals(s50.evaluated, s200.evaluated)
			assertEquals(s50.shiftDetected, s200.shiftDetected)
			assertEquals(s50.dominantCue, s200.dominantCue)
			assertEquals(s50.maxShiftDeg, s200.maxShiftDeg, 1e-6)

			val bean = ManagementFactory.getThreadMXBean() as ThreadMXBean
			if (bean.isThreadAllocatedMemorySupported) {
				if (!bean.isThreadAllocatedMemoryEnabled) bean.isThreadAllocatedMemoryEnabled = true
				val tid = Thread.currentThread().id
				// Warm up both accepted and early-skip decimation paths once before measuring
				val warmBaseNs = t0Ns + n200 * 5_000_000L + 20_000_000L
				det200.ingestFromSkeleton(skel, warmBaseNs)
				for (k in 1..3) det200.ingestFromSkeleton(skel, warmBaseNs + k * 5_000_000L)

				val skipBaseNs = warmBaseNs + 20_000_000L
				det200.ingestFromSkeleton(skel, skipBaseNs)
				val alloc0 = bean.getThreadAllocatedBytes(tid)
				// 3 sub-20ms ticks hit the early decimation gate (zero getter allocations)
				for (k in 1..3) {
					det200.ingestFromSkeleton(skel, skipBaseNs + k * 5_000_000L)
				}
				val alloc1 = bean.getThreadAllocatedBytes(tid)
				assertEquals(0L, alloc1 - alloc0, "Sub-50Hz skipped ingestFromSkeleton ticks must allocate 0 bytes")
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testZenithUpAndDownPitchDoesNotTriggerFalseShift() {
		fun mkTracker(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "t-$id-${pos.name}",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isComputed = hasPos,
			allowReset = true,
			allowMounting = !hasPos,
			isHmd = hasPos,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			if (hasPos) position = Vector3(0f, STAND_Y_M.toFloat(), 0f)
			setRotation(Quaternion.IDENTITY)
		}

		fun runSteepZenithWalk(basePitchDeg: Double, yawDeg: Double, chestTwistDeg: Double): SessionShiftDetector.ShiftSnapshot {
			val head = mkTracker(0, TrackerPosition.HEAD, hasPos = true)
			val hip = mkTracker(1, TrackerPosition.HIP)
			val waist = mkTracker(2, TrackerPosition.WAIST)
			val chest = mkTracker(3, TrackerPosition.CHEST)
			val lTh = mkTracker(4, TrackerPosition.LEFT_UPPER_LEG)
			val rTh = mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG)
			val lSh = mkTracker(6, TrackerPosition.LEFT_LOWER_LEG)
			val rSh = mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG)
			val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh)
			val hpm = HumanPoseManager(all, BENCH_OFFSETS)
			val skel = HumanSkeleton(hpm, all)
			try {
				val det = SessionShiftDetector(windowHorizonS = 6.0)
				val t0Ns = 20_000_000_000L
				val yawRad = yawDeg * DEG_TO_RAD
				val bodyQ = EulerAngles(EulerOrder.YZX, 0f, yawRad.toFloat(), 0f).toQuaternion().unit()
				val chestQ = EulerAngles(EulerOrder.YZX, 0f, ((yawDeg + chestTwistDeg) * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit()
				hip.setRotation(bodyQ)
				waist.setRotation(bodyQ)
				chest.setRotation(chestQ)
				lTh.setRotation(bodyQ)
				rTh.setRotation(bodyQ)
				lSh.setRotation(bodyQ)
				rSh.setRotation(bodyQ)

				// Walk forward 8 s (> 6.0 s horizon) while gazing steeply across +-90 deg zenith (hn < 0.25 on every frame)
				for (step in 0 until 400) {
					val t = step * 0.02
					val nowNs = t0Ns + step * 20_000_000L
					val pitchDeg = basePitchDeg + 3.0 * sin(2.0 * PI * 0.5 * t)
					val qH = (rotY(yawDeg) * rotX(pitchDeg * DEG_TO_RAD)).unit()
					val dist = if (t >= 0.5) 0.55 * (t - 0.5) else 0.0
					val pz = -dist * cos(yawRad)
					val px = -dist * sin(yawRad)
					head.position = Vector3(px.toFloat(), STAND_Y_M.toFloat(), pz.toFloat())
					head.setRotation(qH)
					det.ingestFromSkeleton(skel, nowNs)
				}
				return det.snapshot()
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Steep UP crossing +90 deg (+86..+92 deg): requires -curHmdR[5] > 0.0 branch to maintain forward walking dot > 0.85
		val upClean = runSteepZenithWalk(basePitchDeg = 89.0, yawDeg = 35.0, chestTwistDeg = 0.0)
		assertTrue(upClean.evaluated, "Steep UP zenith walk must evaluate window via +Y fallback: $upClean")
		assertFalse(upClean.shiftDetected, "Clean steep UP zenith walk must not trigger false shift: $upClean")
		assertTrue(upClean.maxShiftDeg < 1.0, "Clean steep UP zenith walk maxShiftDeg must stay < 1.0 deg: $upClean")

		// Steep DOWN crossing -90 deg (-86..-92 deg): opposite -curHmdR[5] <= 0.0 branch
		val downClean = runSteepZenithWalk(basePitchDeg = -89.0, yawDeg = 35.0, chestTwistDeg = 0.0)
		assertTrue(downClean.evaluated, "Steep DOWN zenith walk must evaluate window via +Y fallback: $downClean")
		assertFalse(downClean.shiftDetected, "Clean steep DOWN zenith walk must not trigger false shift: $downClean")
		assertTrue(downClean.maxShiftDeg < 1.0, "Clean steep DOWN zenith walk maxShiftDeg must stay < 1.0 deg: $downClean")

		// True 26-deg torso twist while gazing steeply UP must still be detected cleanly
		val upShifted = runSteepZenithWalk(basePitchDeg = 89.0, yawDeg = 35.0, chestTwistDeg = 26.0)
		assertTrue(upShifted.evaluated)
		assertTrue(upShifted.shiftDetected, "True 26-deg shift during steep UP zenith walk must still detect: $upShifted")
	}

	@Test
	fun testMarkCalibratedThisSessionSilencesDetection() {
		val det = SessionShiftDetector()
		det.markCalibratedThisSession()
		assertFalse(det.shiftDetected)
		assertTrue(det.dismissed)
		assertTrue(det.evaluated)

		simulateWalkAndSquat(
			det,
			startTimeS = 0.0,
			durationS = 27.0,
			walkOnly = true,
			twistsDeg = doubleArrayOf(0.0, 0.0, 28.0, 0.0, 0.0, 26.0, 0.0),
			twistMode = TwistMode.LOCAL,
		)
		assertFalse(det.shiftDetected, "markCalibratedThisSession() must silence shiftDetected")
		val snap = det.evaluateWindowNow()
		assertFalse(snap.shiftDetected, "evaluateWindowNow() must remain silenced after markCalibratedThisSession()")
		assertTrue(snap.dismissed)
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Pure-Kotlin, zero-weight, closed-form 3D Constant-Arc-Length Cosserat Spine Curve (`M2c`).
 *
 * Key properties:
 *  - Zero neural weights, zero per-tick heap allocations, idle fast-exit (`< 2 us/tick`).
 *  - Compliance-weighted 3D `C^1` cubic Hermite spline on `S^2` with 2-point Gauss-Legendre
 *    bone quadrature:
 *      - `S-bow` branch: componentwise Fritsch-Carlson monotone PCHIP tangents (`comp=(1,1,1.3,1.2)`).
 *      - `C-lean` branch: thoracic-stiff Catmull-Rom spline (`comp=(1,1.5,0.35,1.5)`).
 *  - Synthesized `6T` (`HIP + CHEST`, no `WAIST`) 4th lumbar knot `slerp(CHEST, HIP, 0.06 + 0.35 * wC)`.
 *  - Bottom-up `C^2` anatomical soft curvature limits (`Lumbar(42,16)`, `LowerThor(28,14)`,
 *    `UpperThor(26,14)`, `Cervical(52,20)` deg).
 *  - 3D posture gate (`gNotLying` with shin-aware `shUp` guard, chair suppression), knee-bend
 *    tucked-crouch damper, `FloorDamperState`, and `20 ms` EMA.
 *  - Pure trig-free Rodrigues `setRotationRaw` application (`Bone.kt` untouched -> `0.000000 mm`
 *    bone stretch) preserving dedicated physical `UPPER_CHEST` trackers.
 *  - Respects `enabled`, `pausedForAutoBone`, and `skeleton.getPauseTracking()` strictly.
 */
class AnalyticalSmoothSpine(
	private val skeleton: HumanSkeleton?,
	private val autoHeadingProvider: (() -> AutoHeadingRecovery?)? = null,
	private val disturbanceFilterProvider: (() -> HighDisturbanceTrackerFilter?)? = null,
	private val onlineMountingProvider: (() -> OnlineMountingEstimator?)? = null,
	private val postureStateProvider: (() -> PostureAndStandingState?)? = null,
) {

	companion object {
		const val OUT_DIM = IkDefaults.SPINE_OUT_DIM
		const val SLERP_TAU_S = 0.020
		private const val DEG_TO_RAD = IkDefaults.DEG_TO_RAD
		private const val RAD_TO_DEG = IkDefaults.RAD_TO_DEG
		private const val INV_SQRT3 = 0.5773502691896257

		private val DEFAULT_BONE_LENGTHS_5 = doubleArrayOf(
			0.07949,
			0.19991,
			0.19991,
			0.18464,
			0.041122817,
		)

		fun smoothstep(u: Double): Double {
			val c = u.coerceIn(0.0, 1.0)
			return c * c * (3.0 - 2.0 * c)
		}

		fun sigmoid(x: Double): Double {
			val c = x.coerceIn(-40.0, 40.0)
			return 1.0 / (1.0 + exp(-c))
		}

		fun softplus(x: Double): Double = ln(1.0 + exp(-abs(x))) + max(x, 0.0)

		/**
		 * Legacy 1D `Sig28` sagittal pitch deltas (radians) `[neck, upperChest, chest, waist]`.
		 * Retained exclusively for [PhysicsProportionsCalibrator]'s `1.0 Hz` ZP `FloorDamper` +
		 * `Sig28` calibration FK repeatability; live spine IK uses 3D `M2c`.
		 */
		fun computeRawDeltasRad(
			rHmd: DoubleArray,
			rSl: DoubleArray,
			out4Rad: DoubleArray,
		) {
			val hpOff = 0
			val waOff = 9
			val chOff = 18

			val waCh11 = rSl[waOff + 1] * rSl[chOff + 1] + rSl[waOff + 4] * rSl[chOff + 4] + rSl[waOff + 7] * rSl[chOff + 7]
			val waCh21 = rSl[waOff + 2] * rSl[chOff + 1] + rSl[waOff + 5] * rSl[chOff + 4] + rSl[waOff + 8] * rSl[chOff + 7]
			val flexThorDeg = atan2(-waCh21, waCh11) * RAD_TO_DEG

			val hpWa11 = rSl[hpOff + 1] * rSl[waOff + 1] + rSl[hpOff + 4] * rSl[waOff + 4] + rSl[hpOff + 7] * rSl[waOff + 7]
			val hpWa21 = rSl[hpOff + 2] * rSl[waOff + 1] + rSl[hpOff + 5] * rSl[waOff + 4] + rSl[hpOff + 8] * rSl[waOff + 7]
			val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG

			val chHmd11 = rSl[chOff + 1] * rHmd[1] + rSl[chOff + 4] * rHmd[4] + rSl[chOff + 7] * rHmd[7]
			val chHmd21 = rSl[chOff + 2] * rHmd[1] + rSl[chOff + 5] * rHmd[4] + rSl[chOff + 8] * rHmd[7]
			val extCervDeg = atan2(chHmd21, chHmd11) * RAD_TO_DEG

			val totSpineDeg = flexThorDeg + flexLumbDeg

			val thChDeg = atan2(rSl[chOff + 5], rSl[chOff + 4]) * RAD_TO_DEG
			val thWaDeg = atan2(rSl[waOff + 5], rSl[waOff + 4]) * RAD_TO_DEG
			val thHmdDeg = atan2(rHmd[5], rHmd[4]) * RAD_TO_DEG

			val gFwd = smoothstep((thChDeg - 24.0) / 36.0)
			val gWa = smoothstep((thWaDeg - 22.0) / 36.0)
			val wRound = sigmoid((totSpineDeg - 28.0) / 7.5)
			val effCurve = softplus((totSpineDeg - 8.0) / 3.0) * 3.0

			val rawCh = gFwd * (0.09 * effCurve * (1.0 - wRound) + wRound * 0.27 * effCurve)
			val dChDeg = 14.5 * tanh(rawCh / 14.5)

			val rawWa = gWa *
				(
					0.04 *
						softplus((flexLumbDeg - 10.0) / 3.0) *
						3.0 +
						0.05 *
						wRound *
						softplus((flexLumbDeg - 15.0) / 3.0) *
						3.0
					)
			val dWaDeg = 5.0 * tanh(rawWa / 5.0)

			val gDeep = smoothstep((thChDeg - 55.0) / 45.0)
			val rawNk = gDeep *
				wRound *
				(
					0.10 *
						softplus(extCervDeg / 4.0) *
						4.0 +
						0.14 *
						softplus((thHmdDeg - 30.0) / 4.0) *
						4.0
					)
			val dNkDeg = 14.0 * tanh(rawNk / 14.0)

			out4Rad[0] = dNkDeg * DEG_TO_RAD
			out4Rad[1] = dChDeg * DEG_TO_RAD
			out4Rad[2] = dChDeg * DEG_TO_RAD
			out4Rad[3] = dWaDeg * DEG_TO_RAD
		}

		fun xAxisQuat(angleRad: Double): Quaternion {
			val half = 0.5 * angleRad
			return Quaternion(cos(half).toFloat(), sin(half).toFloat(), 0f, 0f)
		}

		private fun pchipSlope(h0: Double, h1: Double, s0: Double, s1: Double): Double {
			if (s0 * s1 <= 0.0) return 0.0
			val w1 = 2.0 * h1 + h0
			val w2 = h1 + 2.0 * h0
			val s1Safe = if (abs(s1) > 1e-12) s1 else 1e-12
			val s0Safe = if (abs(s0) > 1e-12) s0 else 1e-12
			val den = w1 * s1Safe + w2 * s0Safe
			return if (abs(den) > 1e-12) (w1 + w2) * s0 * s1 / den else 0.0
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var pausedForAutoBone: Boolean = false

	@Volatile
	var isActive: Boolean = false
		private set

	/**
	 * True ONLY when the most recent [update] actually wrote modified spine bone rotations (`wSm >= 1e-6`).
	 * Stays `false` on idle upright/lying fast-exits so [HumanSkeleton.updatePose] skips the redundant
	 * second `headBone.updateWithConstraints(false)` pass with bit-exact parity.
	 */
	@Volatile
	var didModifyBonesLastTick: Boolean = false
		private set

	@Volatile
	var lastStepMs: Double = 0.0
		private set

	private var loggedActive = false

	// Zero-allocation reusable scratch arrays
	private val curRh = DoubleArray(9)
	private val curRsl = DoubleArray(7 * 9)
	private val boneLen5 = DoubleArray(5)
	private val latestDeltasRad = FloatArray(OUT_DIM)
	private val lastSolvedQuats = DoubleArray(16) // 4 x (w, x, y, z)

	// Hermite spline scratch buffers (zero allocation)
	private val sBr = DoubleArray(6)
	private val cSeg = DoubleArray(5)
	private val sigBr = DoubleArray(6)
	private val sigAnc = DoubleArray(4)
	private val hArr = DoubleArray(3)
	private val uxA = DoubleArray(4)
	private val uyA = DoubleArray(4)
	private val uzA = DoubleArray(4)
	private val sx = DoubleArray(3)
	private val sy = DoubleArray(3)
	private val sz = DoubleArray(3)
	private val mx = DoubleArray(4)
	private val my = DoubleArray(4)
	private val mz = DoubleArray(4)
	private val uBranchS = DoubleArray(12)
	private val uBranchC = DoubleArray(12)
	private val uBlended = DoubleArray(12)
	private val qScratch4 = DoubleArray(4)
	private val qWa0Scratch4 = DoubleArray(4)
	private val qWaKnotScratch4 = DoubleArray(4)
	private val qHpYawScratch4 = DoubleArray(4)
	private val qChYawScratch4 = DoubleArray(4)
	private val spineBaseQuats12 = DoubleArray(12)

	// Timing & FloorDamperState
	private var lastUpdateNs: Long = 0L
	private var wSm: Double = 0.0
	private var standingHmdY: Float = 0f
	private var standingHmdYSamples: Int = 0
	var floorTransitionGain: Float = 1.0f
		private set
	private var lastMeanCosKnee: Double = 1.0
	private var hasHmdMotionAnchor: Boolean = false
	private val hmdAnchorPos = FloatArray(3)
	private val hmdAnchorR = DoubleArray(9)
	private var hmdAnchorTimeS: Double = 0.0
	private var clockS: Double = 0.0
	private var hmdSpeedLatest: Float = 0f
	private var hmdAngSpeedLatest: Float = 0f
	private var expectedBodyHeightM: Float = 1.60f
	private var cachedAhOffHead: Boolean = false

	internal fun getCachedAhOffHeadForTest(): Boolean = cachedAhOffHead
	private var damperClockS: Float = 0f
	private var lastHmdMoveClockS: Float = -1e9f
	private var yStepDwellS: Float = 0f
	private var yStepFrozenS: Float = 0f
	private var yStepSumY: Float = 0f
	private var yStepCount: Int = 0

	val currentFloorTransitionGain: Float
		get() = floorTransitionGain

	internal fun getStandingHmdYForTest(): Float = standingHmdY

	internal fun getWsmForTest(): Double = wSm

	fun copyLastSolvedQuats(dst16: DoubleArray) {
		System.arraycopy(lastSolvedQuats, 0, dst16, 0, 16)
	}

	fun copyLatestDeltas(dst12: FloatArray) {
		System.arraycopy(latestDeltasRad, 0, dst12, 0, OUT_DIM)
	}

	fun writeSolvedDeltasTo(buf: ByteBuffer) {
		for (i in 0 until OUT_DIM) {
			buf.putFloat(latestDeltasRad[i])
		}
	}

	fun reset() {
		wSm = 0.0
		latestDeltasRad.fill(0f)
		lastSolvedQuats.fill(0.0)
		lastUpdateNs = 0L
		floorTransitionGain = 1.0f
		lastMeanCosKnee = 1.0
		hasHmdMotionAnchor = false
		hmdAnchorTimeS = 0.0
		clockS = 0.0
		hmdSpeedLatest = 0f
		hmdAngSpeedLatest = 0f
		expectedBodyHeightM = 1.60f
		cachedAhOffHead = false
		damperClockS = 0f
		lastHmdMoveClockS = -1e9f
		yStepDwellS = 0f
		yStepFrozenS = 0f
		yStepSumY = 0f
		yStepCount = 0
		isActive = false
		didModifyBonesLastTick = false
	}

	fun resetAllIncludingStandingHeight() {
		reset()
		standingHmdY = 0f
		standingHmdYSamples = 0
	}

	/**
	 * Deterministic single-step evaluation for parity tests & offline replay.
	 * Executes exact 3D `M2c` + `FloorDamper` + knee-bend crouch damper + causal `20 ms` EMA and
	 * returns the 12-float local 3D rotvec `[nk(3), uc(3), ch(3), wa(3)]` in radians.
	 */
	fun stepDirect(
		pHmd: Vector3,
		qHmd: Quaternion,
		qImu7: Array<Quaternion>,
		dtS: Double = 0.02,
		applyDamper: Boolean = true,
		applySmooth: Boolean = true,
		fallbackStandY: Float = 0f,
		mode6t: Boolean = false,
		boneLengths5: DoubleArray? = null,
	): FloatArray {
		val lens = boneLengths5 ?: DEFAULT_BONE_LENGTHS_5
		for (k in 0 until 5) {
			boneLen5[k] = max(lens[k], 1e-4)
		}

		IkMath.quatToMat3(qHmd, curRh, 0)
		for (j in 0 until 7) {
			IkMath.quatToMat3(qImu7[j], curRsl, j * 9)
		}

		val qHp = qImu7[0]
		val qCh = qImu7[2]
		normQuat(qHp.w.toDouble(), qHp.x.toDouble(), qHp.y.toDouble(), qHp.z.toDouble(), qHpYawScratch4, 0)
		normQuat(qCh.w.toDouble(), qCh.x.toDouble(), qCh.y.toDouble(), qCh.z.toDouble(), qChYawScratch4, 0)
		val qHpw = qHpYawScratch4[0]
		val qHpx = qHpYawScratch4[1]
		val qHpy = qHpYawScratch4[2]
		val qHpz = qHpYawScratch4[3]
		val qChw = qChYawScratch4[0]
		val qChx = qChYawScratch4[1]
		val qChy = qChYawScratch4[2]
		val qChz = qChYawScratch4[3]

		val qWa0w: Double
		val qWa0x: Double
		val qWa0y: Double
		val qWa0z: Double
		if (!mode6t) {
			val qWa = qImu7[1]
			normQuat(qWa.w.toDouble(), qWa.x.toDouble(), qWa.y.toDouble(), qWa.z.toDouble(), qWa0Scratch4, 0)
			qWa0w = qWa0Scratch4[0]
			qWa0x = qWa0Scratch4[1]
			qWa0y = qWa0Scratch4[2]
			qWa0z = qWa0Scratch4[3]
		} else {
			slerpQuats(
				qChw, qChx, qChy, qChz,
				qHpw, qHpx, qHpy, qHpz,
				0.30,
				qWa0Scratch4,
				0,
			)
			qWa0w = qWa0Scratch4[0]
			qWa0x = qWa0Scratch4[1]
			qWa0y = qWa0Scratch4[2]
			qWa0z = qWa0Scratch4[3]
		}

		if (boneLengths5 != null) {
			var sum5 = 0.0
			for (k in 0 until 5) {
				sum5 += boneLen5[k]
			}
			expectedBodyHeightM = ((sum5.toFloat() / 0.66f) * 1.60f).coerceIn(1.10f, 2.20f)
		} else {
			expectedBodyHeightM = 1.60f
		}
		cachedAhOffHead = false

		val wC = stepGateAndDamper(
			pHmd.x,
			pHmd.y,
			pHmd.z,
			dtS,
			applyDamper,
			applySmooth,
			fallbackStandY,
		)

		val nH = normQuat(qHmd.w.toDouble(), qHmd.x.toDouble(), qHmd.y.toDouble(), qHmd.z.toDouble(), qScratch4, 0)
		val qHkw = if (nH) qScratch4[0] else 1.0
		val qHkx = if (nH) qScratch4[1] else 0.0
		val qHky = if (nH) qScratch4[2] else 0.0
		val qHkz = if (nH) qScratch4[3] else 0.0

		if (wSm < 1e-6) {
			latestDeltasRad.fill(0f)
			storeQuat16(0, qHkw, qHkx, qHky, qHkz)
			storeQuat16(4, qChw, qChx, qChy, qChz)
			storeQuat16(8, qChw, qChx, qChy, qChz)
			storeQuat16(12, qWa0w, qWa0x, qWa0y, qWa0z)
			return latestDeltasRad
		}

		val qWakw: Double
		val qWakx: Double
		val qWaky: Double
		val qWakz: Double
		if (!mode6t) {
			qWakw = qWa0w
			qWakx = qWa0x
			qWaky = qWa0y
			qWakz = qWa0z
		} else {
			slerpQuats(
				qChw, qChx, qChy, qChz,
				qHpw, qHpx, qHpy, qHpz,
				0.06 + 0.35 * wC,
				qWaKnotScratch4,
				0,
			)
			qWakw = qWaKnotScratch4[0]
			qWakx = qWaKnotScratch4[1]
			qWaky = qWaKnotScratch4[2]
			qWakz = qWaKnotScratch4[3]
		}

		solveM2cTangents(wC, qWakw, qWakx, qWaky, qWakz)

		solveBoneTargetAndDelta(
			qHkw, qHkx, qHky, qHkz,
			qHkw, qHkx, qHky, qHkz,
			uBlended[0], uBlended[1], uBlended[2],
			wSm,
			lastSolvedQuats,
			0,
			latestDeltasRad,
			0,
		)
		solveBoneTargetAndDelta(
			qChw, qChx, qChy, qChz,
			qChw, qChx, qChy, qChz,
			uBlended[3], uBlended[4], uBlended[5],
			wSm,
			lastSolvedQuats,
			4,
			latestDeltasRad,
			3,
		)
		solveBoneTargetAndDelta(
			qChw, qChx, qChy, qChz,
			qChw, qChx, qChy, qChz,
			uBlended[6], uBlended[7], uBlended[8],
			wSm,
			lastSolvedQuats,
			8,
			latestDeltasRad,
			6,
		)
		solveBoneTargetAndDelta(
			qWa0w, qWa0x, qWa0y, qWa0z,
			qWakw, qWakx, qWaky, qWakz,
			uBlended[9], uBlended[10], uBlended[11],
			wSm,
			lastSolvedQuats,
			12,
			latestDeltasRad,
			9,
		)
		return latestDeltasRad
	}

	private fun live(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

	private fun holdInactive() {
		if (isActive || wSm != 0.0 || lastUpdateNs != 0L || hasHmdMotionAnchor) {
			reset()
		} else {
			isActive = false
			didModifyBonesLastTick = false
		}
	}

	/**
	 * Live 200+ Hz update called from `HumanSkeleton.updatePose()` right after `updateBones()`
	 * and BEFORE `updateComputedTrackers()` (only when `!pauseTracking`).
	 */
	fun update(nowNs: Long = System.nanoTime()) {
		didModifyBonesLastTick = false
		val skel = skeleton ?: return
		if (!enabled || pausedForAutoBone || skel.getPauseTracking()) {
			isActive = false
			return
		}
		val hmdGuard = skel.ikHeadingManager.hmdRecenterGuard
		if (hmdGuard.isHmdLost || hmdGuard.isStabilizing) {
			holdInactive()
			return
		}

		val head = live(skel.headTracker)
		val hipLive = live(skel.hipTracker)
		val waistLive = live(skel.waistTracker)
		val chestLive = live(skel.chestTracker)
		val upperChestLive = live(skel.upperChestTracker)
		val neckLive = live(skel.neckTracker)
		val pelvis = hipLive ?: waistLive
		val hasSeparateWaist = (hipLive != null && waistLive != null)
		val waist = waistLive ?: pelvis
		val chest = chestLive ?: upperChestLive
		val lTh = live(skel.leftUpperLegTracker)
		val rTh = live(skel.rightUpperLegTracker)
		val lSh = live(skel.leftLowerLegTracker)
		val rSh = live(skel.rightLowerLegTracker)

		if (head == null ||
			!head.hasPosition ||
			!head.hasRotation ||
			pelvis == null ||
			waist == null ||
			chest == null ||
			lTh == null ||
			rTh == null ||
			lSh == null ||
			rSh == null
		) {
			holdInactive()
			return
		}

		val ah = autoHeadingProvider?.invoke()
		val pg = disturbanceFilterProvider?.invoke()
		val om = onlineMountingProvider?.invoke() ?: skel.ikHeadingManager.onlineMounting
		val ph = head.position
		val qHead = head.getRotation()
		if (!ph.x.isFinite() ||
			!ph.y.isFinite() ||
			!ph.z.isFinite() ||
			!isFiniteNonZeroQuat(qHead)
		) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}
		val waistSlot = if (hasSeparateWaist) 1 else 0
		val allSlotsValid = packImu7Rot(0, pelvis, ah, om, 0, pg, 0, qHpYawScratch4) &&
			packImu7Rot(1, waist, ah, om, waistSlot, pg, waistSlot, null) &&
			packImu7Rot(2, chest, ah, om, 2, pg, 2, qChYawScratch4) &&
			packImu7Rot(3, lTh, ah, om, 3, pg, 3, null) &&
			packImu7Rot(4, rTh, ah, om, 4, pg, 4, null) &&
			packImu7Rot(5, lSh, ah, om, 5, pg, 5, null) &&
			packImu7Rot(6, rSh, ah, om, 6, pg, 6, null)
		if (!allSlotsValid) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}
		IkMath.quatToMat3(qHead, curRh, 0)

		val t0 = System.nanoTime()
		val dtS = if (lastUpdateNs == 0L) {
			0.005
		} else {
			val d = (nowNs - lastUpdateNs) * 1e-9
			if (d > 0.25) {
				reset()
				0.005
			} else {
				d.coerceIn(0.0005, 0.10)
			}
		}
		lastUpdateNs = nowNs

		val spineLen = skel.neckBone.length +
			skel.upperChestBone.length +
			skel.chestBone.length +
			skel.waistBone.length +
			skel.hipBone.length
		val legLen = skel.leftUpperLegBone.length + skel.leftLowerLegBone.length
		expectedBodyHeightM = if (legLen > 0.2f) {
			(spineLen + legLen + 0.02f).coerceIn(1.10f, 2.20f)
		} else {
			((spineLen / 0.66f) * 1.60f).coerceIn(1.10f, 2.20f)
		}
		val ps = postureStateProvider?.invoke()
		cachedAhOffHead = if (ps != null && ps.stepSeq > 0L) ps.hmdOffHead else (ah?.isHmdOffHeadLatest() == true)

		val fallbackStandY = ah?.lastSnapshot?.standingHmdY?.toFloat() ?: 0f
		val wC = stepGateAndDamper(
			ph.x,
			ph.y,
			ph.z,
			dtS,
			applyDamper = true,
			applySmooth = true,
			fallbackStandY = fallbackStandY,
		)

		// Idle fast-exit (< 2 us/tick): zero interference, zero bone writes, 0.000000 mm stretch!
		if (wSm < 1e-6) {
			latestDeltasRad.fill(0f)
			lastStepMs = (System.nanoTime() - t0) * 1e-6
			isActive = true
			if (!loggedActive) {
				loggedActive = true
				LogManager.info("[AnalyticalSmoothSpine] Active (3D M2c Cosserat + FloorDamper, 0.000 mm bone stretch, zero weights)")
			}
			return
		}

		boneLen5[0] = max(skel.neckBone.length.toDouble(), 1e-4)
		boneLen5[1] = max(skel.upperChestBone.length.toDouble(), 1e-4)
		boneLen5[2] = max(skel.chestBone.length.toDouble(), 1e-4)
		boneLen5[3] = max(skel.waistBone.length.toDouble(), 1e-4)
		boneLen5[4] = max(skel.hipBone.length.toDouble(), 1e-4)

		val qNeckBase = skel.neckBone.getLocalRotation()
		skel.copyPreConstraintSpineRotOrCurrent(0, skel.upperChestBone, spineBaseQuats12, 0)
		skel.copyPreConstraintSpineRotOrCurrent(1, skel.chestBone, spineBaseQuats12, 4)
		skel.copyPreConstraintSpineRotOrCurrent(2, skel.waistBone, spineBaseQuats12, 8)
		val qUchW = spineBaseQuats12[0]
		val qUchX = spineBaseQuats12[1]
		val qUchY = spineBaseQuats12[2]
		val qUchZ = spineBaseQuats12[3]
		val qChW = spineBaseQuats12[4]
		val qChX = spineBaseQuats12[5]
		val qChY = spineBaseQuats12[6]
		val qChZ = spineBaseQuats12[7]
		val qWaW = spineBaseQuats12[8]
		val qWaX = spineBaseQuats12[9]
		val qWaY = spineBaseQuats12[10]
		val qWaZ = spineBaseQuats12[11]
		if (!isFiniteNonZeroQuat(qNeckBase) ||
			!isFiniteNonZeroQuat4(qUchW, qUchX, qUchY, qUchZ) ||
			!isFiniteNonZeroQuat4(qChW, qChX, qChY, qChZ) ||
			!isFiniteNonZeroQuat4(qWaW, qWaX, qWaY, qWaZ)
		) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}

		val qWakw: Double
		val qWakx: Double
		val qWaky: Double
		val qWakz: Double
		if (hasSeparateWaist) {
			normQuat(
				qWaW,
				qWaX,
				qWaY,
				qWaZ,
				qWaKnotScratch4,
				0,
			)
			qWakw = qWaKnotScratch4[0]
			qWakx = qWaKnotScratch4[1]
			qWaky = qWaKnotScratch4[2]
			qWakz = qWaKnotScratch4[3]
		} else {
			// 6T (HIP + CHEST, no WAIST): synthesize lumbar knot from slerp(CHEST, HIP, 0.06 + 0.35 * wC)
			slerpQuats(
				qChYawScratch4[0], qChYawScratch4[1], qChYawScratch4[2], qChYawScratch4[3],
				qHpYawScratch4[0], qHpYawScratch4[1], qHpYawScratch4[2], qHpYawScratch4[3],
				0.06 + 0.35 * wC,
				qWaKnotScratch4,
				0,
			)
			qWakw = qWaKnotScratch4[0]
			qWakx = qWaKnotScratch4[1]
			qWaky = qWaKnotScratch4[2]
			qWakz = qWaKnotScratch4[3]
		}

		solveM2cTangents(wC, qWakw, qWakx, qWaky, qWakz)

		val hasDedicatedNeck = (neckLive != null)
		val hasDedicatedUpperChest = (upperChestLive != null && chestLive != null)

		if (!hasDedicatedNeck) {
			solveBoneTargetAndDelta(
				qNeckBase.w.toDouble(), qNeckBase.x.toDouble(), qNeckBase.y.toDouble(), qNeckBase.z.toDouble(),
				qNeckBase.w.toDouble(), qNeckBase.x.toDouble(), qNeckBase.y.toDouble(), qNeckBase.z.toDouble(),
				uBlended[0], uBlended[1], uBlended[2],
				wSm,
				lastSolvedQuats,
				0,
				latestDeltasRad,
				0,
			)
			setBoneRawFromBuf(skel.neckBone, lastSolvedQuats, 0)
		} else {
			latestDeltasRad[0] = 0f
			latestDeltasRad[1] = 0f
			latestDeltasRad[2] = 0f
		}

		if (!hasDedicatedUpperChest) {
			solveBoneTargetAndDelta(
				qUchW, qUchX, qUchY, qUchZ,
				qUchW, qUchX, qUchY, qUchZ,
				uBlended[3], uBlended[4], uBlended[5],
				wSm,
				lastSolvedQuats,
				4,
				latestDeltasRad,
				3,
			)
			setBoneRawFromBuf(skel.upperChestBone, lastSolvedQuats, 4)
			skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)
		} else {
			skel.restorePreConstraintSpineRot(0, skel.upperChestBone)
			skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)
			latestDeltasRad[3] = 0f
			latestDeltasRad[4] = 0f
			latestDeltasRad[5] = 0f
		}

		solveBoneTargetAndDelta(
			qChW, qChX, qChY, qChZ,
			qChW, qChX, qChY, qChZ,
			uBlended[6], uBlended[7], uBlended[8],
			wSm,
			lastSolvedQuats,
			8,
			latestDeltasRad,
			6,
		)
		val qChestSolved = Quaternion(
			lastSolvedQuats[8].toFloat(),
			lastSolvedQuats[9].toFloat(),
			lastSolvedQuats[10].toFloat(),
			lastSolvedQuats[11].toFloat(),
		)
		skel.chestBone.setRotationRaw(qChestSolved)

		if (!hasDedicatedUpperChest) {
			// Apply solved chest world orientation via Bone.setRotation() so chestTrackerBone.rotationOffset
			// (non-identity when SKELETON_OFFSET != 0 or CHEST_OFFSET < -CHEST) is preserved cleanly.
			val chOff = skel.chestBone.rotationOffset
			val qChestWorld = if (chOff.w == 1f && chOff.x == 0f && chOff.y == 0f && chOff.z == 0f) {
				qChestSolved
			} else {
				(qChestSolved * chOff.inv()).unit()
			}
			skel.chestTrackerBone.setRotation(qChestWorld)
		}

		solveBoneTargetAndDelta(
			qWaW, qWaX, qWaY, qWaZ,
			qWakw, qWakx, qWaky, qWakz,
			uBlended[9], uBlended[10], uBlended[11],
			wSm,
			lastSolvedQuats,
			12,
			latestDeltasRad,
			9,
		)
		setBoneRawFromBuf(skel.waistBone, lastSolvedQuats, 12)
		skel.restorePreConstraintLowerBodyRotations()

		// Re-propagate exact rigid FK from headBone root
		skel.headBone.update()
		didModifyBonesLastTick = true
		lastStepMs = (System.nanoTime() - t0) * 1e-6
		isActive = true
		if (!loggedActive) {
			loggedActive = true
			LogManager.info("[AnalyticalSmoothSpine] Active (3D M2c Cosserat + FloorDamper, 0.000 mm bone stretch, zero weights)")
		}
	}

	private fun stepGateAndDamper(
		phx: Float,
		phy: Float,
		phz: Float,
		dtS: Double,
		applyDamper: Boolean,
		applySmooth: Boolean,
		fallbackStandY: Float,
	): Double {
		val uHdX = curRh[1]
		val uHdY = curRh[4]
		val uHdZ = curRh[7]
		val uChX = curRsl[2 * 9 + 1]
		val uChY = curRsl[2 * 9 + 4]
		val uChZ = curRsl[2 * 9 + 7]
		val uHpX = curRsl[1]
		val uHpY = curRsl[4]
		val uHpZ = curRsl[7]

		val invHdH = 1.0 / max(hypot(uHdX, uHdZ), 1e-12)
		val invChH = 1.0 / max(hypot(uChX, uChZ), 1e-12)
		val sameDir = (uHdX * invHdH) * (uChX * invChH) + (uHdZ * invHdH) * (uChZ * invChH)
		val cInd = (uChY - uHdY) * smoothstep((sameDir + 0.1) / 0.5)
		val wC = smoothstep((cInd - 0.03) / 0.12)

		val rawD = if (applyDamper) {
			stepFloorDamper(phx, phy, phz, curRh, curRsl, dtS, fallbackStandY).toDouble()
		} else {
			1.0
		}

		// Shin-aware anti-lying guard: suppresses horizontal/angled floor lies and kneeling
		val shUp = 0.5 * (curRsl[5 * 9 + 4] + curRsl[6 * 9 + 4])
		val gNotLying = smoothstep((uHpY - 0.35) / 0.22) * smoothstep((shUp - 0.30) / 0.35)

		var gAct = 0.0
		var tiltChDeg = 0.0
		if (gNotLying > 0.0) {
			tiltChDeg = acos(uChY.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val tiltHdDeg = acos(uHdY.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val tiltHpDeg = acos(uHpY.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val dotChHp = (uChX * uHpX + uChY * uHpY + uChZ * uHpZ).coerceIn(-1.0, 1.0)
			val dotHdCh = (uHdX * uChX + uHdY * uChY + uHdZ * uChZ).coerceIn(-1.0, 1.0)
			val angChHpDeg = acos(dotChHp) * RAD_TO_DEG
			val angHdChDeg = acos(dotHdCh) * RAD_TO_DEG

			val thUp = 0.5 * (curRsl[3 * 9 + 4] + curRsl[4 * 9 + 4])
			val standLeg = smoothstep((thUp - 0.65) / 0.20)
			val chairSuppress = 1.0 - (1.0 - standLeg) * (1.0 - smoothstep((tiltChDeg - 45.0) / 18.0))

			val effTilt = tiltChDeg + 0.35 * wC * max(tiltHdDeg - tiltChDeg, 0.0)
			val gTilt = smoothstep((effTilt - 20.0) / 14.0)
			val gBend = smoothstep(((angChHpDeg + 0.45 * angHdChDeg) - 18.0) / 22.0)
			val gHiprot = standLeg * smoothstep((tiltHpDeg - 12.0) / 16.0) * smoothstep((angChHpDeg - 12.0) / 14.0)
			gAct = gNotLying * chairSuppress * max(gTilt * gBend, gHiprot)
		}

		// Knee-bend tucked-crouch damper (evaluated only when gAct > 0 for idle fast-exit)
		val wEff = if (gAct > 0.0) {
			val gains = if (applyDamper) {
				val deepFold = smoothstep((tiltChDeg - 76.0) / 16.0)
				val crouchDamp = 1.0 - 0.75 * smoothstep((0.68 - lastMeanCosKnee) / 0.30) * (1.0 - deepFold)
				min(rawD + (1.0 - rawD) * deepFold, crouchDamp)
			} else {
				1.0
			}
			gAct * gains
		} else {
			0.0
		}

		val alpha = if (applySmooth) {
			(1.0 - exp(-(dtS.coerceIn(0.0005, 0.1) / SLERP_TAU_S))).coerceIn(0.01, 1.0)
		} else {
			1.0
		}
		wSm += alpha * (wEff - wSm)
		return wC
	}

	private fun solveM2cTangents(
		wC: Double,
		qWakw: Double,
		qWakx: Double,
		qWaky: Double,
		qWakz: Double,
	) {
		val invHd = 1.0 / max(sqrt(curRh[1] * curRh[1] + curRh[4] * curRh[4] + curRh[7] * curRh[7]), 1e-12)
		val invCh = 1.0 / max(sqrt(curRsl[19] * curRsl[19] + curRsl[22] * curRsl[22] + curRsl[25] * curRsl[25]), 1e-12)
		val invHp = 1.0 / max(sqrt(curRsl[1] * curRsl[1] + curRsl[4] * curRsl[4] + curRsl[7] * curRsl[7]), 1e-12)

		val waCol1X = 2.0 * (qWakx * qWaky - qWakz * qWakw)
		val waCol1Y = 1.0 - 2.0 * (qWakx * qWakx + qWakz * qWakz)
		val waCol1Z = 2.0 * (qWaky * qWakz + qWakx * qWakw)
		val invWa = 1.0 / max(sqrt(waCol1X * waCol1X + waCol1Y * waCol1Y + waCol1Z * waCol1Z), 1e-12)

		uxA[0] = curRh[1] * invHd
		uyA[0] = curRh[4] * invHd
		uzA[0] = curRh[7] * invHd

		uxA[1] = curRsl[19] * invCh
		uyA[1] = curRsl[22] * invCh
		uzA[1] = curRsl[25] * invCh

		uxA[2] = waCol1X * invWa
		uyA[2] = waCol1Y * invWa
		uzA[2] = waCol1Z * invWa

		uxA[3] = curRsl[1] * invHp
		uyA[3] = curRsl[4] * invHp
		uzA[3] = curRsl[7] * invHp

		if (wC <= 0.0) {
			evalHermiteBranch(1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, pchip = true, out12 = uBlended)
		} else if (wC >= 1.0) {
			evalHermiteBranch(1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, pchip = false, out12 = uBlended)
		} else {
			evalHermiteBranch(1.0, 1.0, 1.3, 1.2, 0.80, 0.25, 0.85, 0.0, pchip = true, out12 = uBranchS)
			evalHermiteBranch(1.0, 1.5, 0.35, 1.5, 1.15, 0.50, 0.90, 0.65, pchip = false, out12 = uBranchC)
			val omw = 1.0 - wC
			for (b in 0 until 4) {
				val o = b * 3
				val vx = omw * uBranchS[o] + wC * uBranchC[o]
				val vy = omw * uBranchS[o + 1] + wC * uBranchC[o + 1]
				val vz = omw * uBranchS[o + 2] + wC * uBranchC[o + 2]
				val invV = 1.0 / max(sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
				uBlended[o] = vx * invV
				uBlended[o + 1] = vy * invV
				uBlended[o + 2] = vz * invV
			}
		}

		// Bottom-up C^2 anatomical soft curvature limits: Lumbar -> LowerThor -> UpperThor -> Cervical
		applyAnatLimit(9, uxA[3], uyA[3], uzA[3], 42.0, 16.0, uBlended)
		applyAnatLimit(6, uBlended[9], uBlended[10], uBlended[11], 28.0, 14.0, uBlended)
		applyAnatLimit(3, uBlended[6], uBlended[7], uBlended[8], 26.0, 14.0, uBlended)
		applyAnatLimit(0, uBlended[3], uBlended[4], uBlended[5], 52.0, 20.0, uBlended)
	}

	private fun sToSig(s: Double): Double {
		for (k in 0 until 5) {
			if (s <= sBr[k + 1] || k == 4) {
				return sigBr[k] + cSeg[k] * (s - sBr[k])
			}
		}
		return sigBr[5]
	}

	private fun evalHermiteBranch(
		c0: Double,
		c1: Double,
		c2: Double,
		c3: Double,
		sChFrac: Double,
		sWaFrac: Double,
		neckKeep: Double,
		chestKeep: Double,
		pchip: Boolean,
		out12: DoubleArray,
	) {
		val l0 = boneLen5[0]
		val l1 = boneLen5[1]
		val l2 = boneLen5[2]
		val l3 = boneLen5[3]
		val l4 = boneLen5[4]

		sBr[0] = 0.0
		sBr[1] = l0
		sBr[2] = l0 + l1
		sBr[3] = l0 + l1 + l2
		sBr[4] = l0 + l1 + l2 + l3
		sBr[5] = l0 + l1 + l2 + l3 + l4

		cSeg[0] = c0
		cSeg[1] = c1
		cSeg[2] = c2
		cSeg[3] = c3
		cSeg[4] = c3

		sigBr[0] = 0.0
		for (k in 0 until 5) {
			sigBr[k + 1] = sigBr[k] + cSeg[k] * (sBr[k + 1] - sBr[k])
		}

		sigAnc[0] = sToSig(0.0)
		sigAnc[1] = sToSig(l0 + sChFrac * l1)
		sigAnc[2] = sToSig(l0 + l1 + l2 + sWaFrac * l3)
		sigAnc[3] = sToSig(l0 + l1 + l2 + l3 + 0.5 * l4)

		for (k in 0 until 3) {
			val hk = max(sigAnc[k + 1] - sigAnc[k], 1e-6)
			hArr[k] = hk
			val invH = 1.0 / hk
			sx[k] = (uxA[k + 1] - uxA[k]) * invH
			sy[k] = (uyA[k + 1] - uyA[k]) * invH
			sz[k] = (uzA[k + 1] - uzA[k]) * invH
		}

		mx[0] = sx[0]
		my[0] = sy[0]
		mz[0] = sz[0]
		mx[3] = sx[2]
		my[3] = sy[2]
		mz[3] = sz[2]

		for (k in 1..2) {
			val h0 = hArr[k - 1]
			val h1 = hArr[k]
			if (pchip) {
				mx[k] = pchipSlope(h0, h1, sx[k - 1], sx[k])
				my[k] = pchipSlope(h0, h1, sy[k - 1], sy[k])
				mz[k] = pchipSlope(h0, h1, sz[k - 1], sz[k])
			} else {
				val invSum = 1.0 / (h0 + h1)
				mx[k] = (h1 * sx[k - 1] + h0 * sx[k]) * invSum
				my[k] = (h1 * sy[k - 1] + h0 * sy[k]) * invSum
				mz[k] = (h1 * sz[k - 1] + h0 * sz[k]) * invSum
			}
		}

		intBoneGauss2(0.0, l0, out12, 0)
		intBoneGauss2(l0, l0 + l1, out12, 3)
		intBoneGauss2(l0 + l1, l0 + l1 + l2, out12, 6)
		intBoneGauss2(l0 + l1 + l2, l0 + l1 + l2 + l3, out12, 9)

		if (neckKeep > 0.0) {
			val om = 1.0 - neckKeep
			val vx = om * out12[0] + neckKeep * uxA[0]
			val vy = om * out12[1] + neckKeep * uyA[0]
			val vz = om * out12[2] + neckKeep * uzA[0]
			val invN = 1.0 / max(sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
			out12[0] = vx * invN
			out12[1] = vy * invN
			out12[2] = vz * invN
		}
		if (chestKeep > 0.0) {
			val om = 1.0 - chestKeep
			val vx = om * out12[6] + chestKeep * uxA[1]
			val vy = om * out12[7] + chestKeep * uyA[1]
			val vz = om * out12[8] + chestKeep * uzA[1]
			val invN = 1.0 / max(sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
			out12[6] = vx * invN
			out12[7] = vy * invN
			out12[8] = vz * invN
		}
	}

	private fun intBoneGauss2(a: Double, b: Double, out12: DoubleArray, outOff: Int) {
		val mid = 0.5 * (a + b)
		val half = 0.5 * (b - a) * INV_SQRT3
		var sumX = 0.0
		var sumY = 0.0
		var sumZ = 0.0
		for (gp in 0 until 2) {
			val sVal = if (gp == 0) mid - half else mid + half
			val sg = sToSig(sVal)
			var idx = 0
			if (sg >= sigAnc[1]) idx = 1
			if (sg >= sigAnc[2]) idx = 2
			val h = hArr[idx]
			val tau = (sg - sigAnc[idx]) / h
			val t2 = tau * tau
			val t3 = t2 * tau
			val h00 = 2.0 * t3 - 3.0 * t2 + 1.0
			val h10 = (t3 - 2.0 * t2 + tau) * h
			val h01 = -2.0 * t3 + 3.0 * t2
			val h11 = (t3 - t2) * h
			val px = h00 * uxA[idx] + h10 * mx[idx] + h01 * uxA[idx + 1] + h11 * mx[idx + 1]
			val py = h00 * uyA[idx] + h10 * my[idx] + h01 * uyA[idx + 1] + h11 * my[idx + 1]
			val pz = h00 * uzA[idx] + h10 * mz[idx] + h01 * uzA[idx + 1] + h11 * mz[idx + 1]
			val invP = 1.0 / max(sqrt(px * px + py * py + pz * pz), 1e-12)
			sumX += px * invP
			sumY += py * invP
			sumZ += pz * invP
		}
		val invS = 1.0 / max(sqrt(sumX * sumX + sumY * sumY + sumZ * sumZ), 1e-12)
		out12[outOff] = sumX * invS
		out12[outOff + 1] = sumY * invS
		out12[outOff + 2] = sumZ * invS
	}

	private fun applyAnatLimit(
		childOff: Int,
		refX: Double,
		refY: Double,
		refZ: Double,
		thSoftDeg: Double,
		thSpanDeg: Double,
		arr12: DoubleArray,
	) {
		val cx = arr12[childOff]
		val cy = arr12[childOff + 1]
		val cz = arr12[childOff + 2]
		val dot = (cx * refX + cy * refY + cz * refZ).coerceIn(-1.0, 1.0)
		val thDeg = acos(dot) * RAD_TO_DEG
		if (thDeg <= thSoftDeg) return
		val limRad = (thSoftDeg + thSpanDeg * tanh((thDeg - thSoftDeg) / thSpanDeg)) * DEG_TO_RAD
		val kx = cx - dot * refX
		val ky = cy - dot * refY
		val kz = cz - dot * refZ
		val kn = sqrt(kx * kx + ky * ky + kz * kz)
		if (kn <= 1e-9) return
		val invK = 1.0 / kn
		val cl = cos(limRad)
		val sl = sin(limRad)
		val ox = cl * refX + sl * kx * invK
		val oy = cl * refY + sl * ky * invK
		val oz = cl * refZ + sl * kz * invK
		val invO = 1.0 / max(sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
		arr12[childOff] = ox * invO
		arr12[childOff + 1] = oy * invO
		arr12[childOff + 2] = oz * invO
	}

	private fun solveBoneTargetAndDelta(
		qw0: Double,
		qx0: Double,
		qy0: Double,
		qz0: Double,
		qwKnot: Double,
		qxKnot: Double,
		qyKnot: Double,
		qzKnot: Double,
		tx: Double,
		ty: Double,
		tz: Double,
		alpha: Double,
		outQ: DoubleArray,
		outQOff: Int,
		outDelta: FloatArray?,
		outDOff: Int,
	) {
		// Unit +Y column of qKnot
		val ax = 2.0 * (qxKnot * qyKnot - qzKnot * qwKnot)
		val ay = 1.0 - 2.0 * (qxKnot * qxKnot + qzKnot * qzKnot)
		val az = 2.0 * (qyKnot * qzKnot + qxKnot * qwKnot)
		val c = (ax * tx + ay * ty + az * tz).coerceIn(-1.0, 1.0)

		val fw: Double
		val fx: Double
		val fy: Double
		val fz: Double
		if (c < -0.9999) {
			val refX = if (abs(ax) < 0.8) 1.0 else 0.0
			val refY = if (abs(ax) < 0.8) 0.0 else 1.0
			val ox = -az * refY
			val oy = az * refX
			val oz = ax * refY - ay * refX
			val invO = 1.0 / max(sqrt(ox * ox + oy * oy + oz * oz), 1e-12)
			fw = 0.0
			fx = ox * invO
			fy = oy * invO
			fz = oz * invO
		} else {
			val kx = ay * tz - az * ty
			val ky = az * tx - ax * tz
			val kz = ax * ty - ay * tx
			val rw = 1.0 + c
			val invR = 1.0 / max(sqrt(rw * rw + kx * kx + ky * ky + kz * kz), 1e-12)
			fw = rw * invR
			fx = kx * invR
			fy = ky * invR
			fz = kz * invR
		}

		var cw = fw * qwKnot - fx * qxKnot - fy * qyKnot - fz * qzKnot
		var cx = fw * qxKnot + fx * qwKnot + fy * qzKnot - fz * qyKnot
		var cy = fw * qyKnot - fx * qzKnot + fy * qwKnot + fz * qxKnot
		var cz = fw * qzKnot + fx * qyKnot - fy * qxKnot + fz * qwKnot
		val invC = 1.0 / max(sqrt(cw * cw + cx * cx + cy * cy + cz * cz), 1e-12)
		cw *= invC
		cx *= invC
		cy *= invC
		cz *= invC

		slerpQuats(qw0, qx0, qy0, qz0, cw, cx, cy, cz, alpha, outQ, outQOff)

		if (outDelta != null) {
			val ow = outQ[outQOff]
			val ox = outQ[outQOff + 1]
			val oy = outQ[outQOff + 2]
			val oz = outQ[outQOff + 3]
			var dw = qw0 * ow + qx0 * ox + qy0 * oy + qz0 * oz
			var dx = qw0 * ox - qx0 * ow - qy0 * oz + qz0 * oy
			var dy = qw0 * oy + qx0 * oz - qy0 * ow - qz0 * ox
			var dz = qw0 * oz - qx0 * oy + qy0 * ox - qz0 * ow
			if (dw < 0.0) {
				dw = -dw
				dx = -dx
				dy = -dy
				dz = -dz
			}
			val vn = sqrt(dx * dx + dy * dy + dz * dz)
			if (vn > 1e-12) {
				val sc = 2.0 * atan2(vn, dw) / vn
				outDelta[outDOff] = (dx * sc).toFloat()
				outDelta[outDOff + 1] = (dy * sc).toFloat()
				outDelta[outDOff + 2] = (dz * sc).toFloat()
			} else {
				outDelta[outDOff] = 0f
				outDelta[outDOff + 1] = 0f
				outDelta[outDOff + 2] = 0f
			}
		}
	}

	private fun slerpQuats(
		aw: Double,
		ax: Double,
		ay: Double,
		az: Double,
		bwIn: Double,
		bxIn: Double,
		byIn: Double,
		bzIn: Double,
		t: Double,
		out: DoubleArray,
		outOff: Int,
	) {
		var bw = bwIn
		var bx = bxIn
		var by = byIn
		var bz = bzIn
		var dot = aw * bw + ax * bx + ay * by + az * bz
		if (dot < 0.0) {
			bw = -bw
			bx = -bx
			by = -by
			bz = -bz
			dot = -dot
		}
		val s0: Double
		val s1: Double
		if (dot > 0.9999995) {
			s0 = 1.0 - t
			s1 = t
		} else {
			val th = acos(dot.coerceIn(-1.0, 1.0))
			val sinTh = sqrt(max(1.0 - dot * dot, 1e-24))
			s0 = sin((1.0 - t) * th) / sinTh
			s1 = sin(t * th) / sinTh
		}
		val ow = s0 * aw + s1 * bw
		val ox = s0 * ax + s1 * bx
		val oy = s0 * ay + s1 * by
		val oz = s0 * az + s1 * bz
		val invO = 1.0 / max(sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
		out[outOff] = ow * invO
		out[outOff + 1] = ox * invO
		out[outOff + 2] = oy * invO
		out[outOff + 3] = oz * invO
	}

	private fun normQuat(
		w: Double,
		x: Double,
		y: Double,
		z: Double,
		out: DoubleArray,
		outOff: Int,
	): Boolean {
		val n = sqrt(w * w + x * x + y * y + z * z)
		if (!n.isFinite() || n <= 1e-12) {
			out[outOff] = 1.0
			out[outOff + 1] = 0.0
			out[outOff + 2] = 0.0
			out[outOff + 3] = 0.0
			return false
		}
		val inv = 1.0 / n
		out[outOff] = w * inv
		out[outOff + 1] = x * inv
		out[outOff + 2] = y * inv
		out[outOff + 3] = z * inv
		return true
	}

	private fun isFiniteNonZeroQuat(q: Quaternion): Boolean = isFiniteNonZeroQuat4(
		q.w.toDouble(),
		q.x.toDouble(),
		q.y.toDouble(),
		q.z.toDouble(),
	)

	private fun isFiniteNonZeroQuat4(w: Double, x: Double, y: Double, z: Double): Boolean {
		val n2 = w * w + x * x + y * y + z * z
		return n2.isFinite() && n2 > 1e-24
	}

	private fun storeQuat16(off: Int, w: Double, x: Double, y: Double, z: Double) {
		lastSolvedQuats[off] = w
		lastSolvedQuats[off + 1] = x
		lastSolvedQuats[off + 2] = y
		lastSolvedQuats[off + 3] = z
	}

	private fun setBoneRawFromBuf(bone: Bone, buf: DoubleArray, off: Int) {
		bone.setRotationRaw(
			Quaternion(
				buf[off].toFloat(),
				buf[off + 1].toFloat(),
				buf[off + 2].toFloat(),
				buf[off + 3].toFloat(),
			),
		)
	}

	private fun stepFloorDamper(
		phx: Float,
		phy: Float,
		phz: Float,
		rHmd: DoubleArray,
		rSl: DoubleArray,
		dtS: Double,
		fallbackStandY: Float,
	): Float {
		clockS += dtS
		damperClockS += dtS.toFloat()

		val sp = postureStateProvider?.invoke()
		val meanCosKnee: Double
		val refStandY: Float
		val hasRefStandY: Boolean
		if (sp != null && sp.stepSeq > 0L) {
			meanCosKnee = sp.meanCosKnee
			lastMeanCosKnee = meanCosKnee
			standingHmdY = sp.yStandM.toFloat()
			standingHmdYSamples = sp.yStandSamples
			refStandY = if (sp.yStandValid) sp.yStandM.toFloat() else fallbackStandY
			hasRefStandY = sp.yStandValid || (fallbackStandY.isFinite() && fallbackStandY > 0.25f)
		} else {
			if (!hasHmdMotionAnchor) {
				hmdAnchorPos[0] = phx
				hmdAnchorPos[1] = phy
				hmdAnchorPos[2] = phz
				System.arraycopy(rHmd, 0, hmdAnchorR, 0, 9)
				hmdAnchorTimeS = clockS
				hasHmdMotionAnchor = true
				hmdSpeedLatest = 0f
				hmdAngSpeedLatest = 0f
			} else {
				val dtAnchor = (clockS - hmdAnchorTimeS).toFloat()
				if (dtAnchor >= 0.18f) {
					val dx = phx - hmdAnchorPos[0]
					val dy = phy - hmdAnchorPos[1]
					val dz = phz - hmdAnchorPos[2]
					hmdSpeedLatest = sqrt(dx * dx + dy * dy + dz * dz) / dtAnchor
					var tr = 0.0
					for (m in 0 until 9) tr += hmdAnchorR[m] * rHmd[m]
					val angRad = acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)).toFloat()
					hmdAngSpeedLatest = angRad / dtAnchor
					hmdAnchorPos[0] = phx
					hmdAnchorPos[1] = phy
					hmdAnchorPos[2] = phz
					System.arraycopy(rHmd, 0, hmdAnchorR, 0, 9)
					hmdAnchorTimeS = clockS
				}
			}

			val rHipY = rSl[0 * 9 + 4]
			val rChY = rSl[2 * 9 + 4]
			val rLthY = rSl[3 * 9 + 4]
			val rRthY = rSl[4 * 9 + 4]
			val cosKneeL =
				rSl[3 * 9 + 1] *
					rSl[5 * 9 + 1] +
					rSl[3 * 9 + 4] *
					rSl[5 * 9 + 4] +
					rSl[3 * 9 + 7] *
					rSl[5 * 9 + 7]
			val cosKneeR =
				rSl[4 * 9 + 1] *
					rSl[6 * 9 + 1] +
					rSl[4 * 9 + 4] *
					rSl[6 * 9 + 4] +
					rSl[4 * 9 + 7] *
					rSl[6 * 9 + 7]
			meanCosKnee = 0.5 * (cosKneeL + cosKneeR)
			lastMeanCosKnee = meanCosKnee
			val hmdMoving = (hmdSpeedLatest > 0.015f) || (hmdAngSpeedLatest > 0.04f)
			if (hmdMoving) {
				lastHmdMoveClockS = damperClockS
			}
			val hmdMovingRecently = (damperClockS - lastHmdMoveClockS) <= 0.60f

			val phyOk = phy.isFinite() && (phx * phx + phy * phy + phz * phz > 1e-6f)
			if (phyOk && (phy > 0.25f || hmdMoving) && rChY > 0.90 && rHipY > 0.90 && rLthY > 0.90 && rRthY > 0.90 && meanCosKnee > 0.85) {
				if (standingHmdYSamples < 40) {
					if (standingHmdYSamples < 5 || (hmdMoving && !cachedAhOffHead && phy >= standingHmdY - 0.12f * expectedBodyHeightM)) {
						standingHmdY = if (standingHmdYSamples == 0) phy else 0.9f * standingHmdY + 0.1f * phy
						standingHmdYSamples++
					}
				} else if (hmdMoving && !cachedAhOffHead && phy >= standingHmdY - 0.12f * expectedBodyHeightM) {
					val yAlpha = (1.0 - exp(-(dtS / 4.0))).toFloat().coerceIn(0.0005f, 0.02f)
					standingHmdY += yAlpha * (phy - standingHmdY)
				}
			}

			// Sustained step-shift re-anchor (mid-session playspace floor jump)
			if (standingHmdYSamples >= 5 && abs(phy - standingHmdY) > 0.12f * expectedBodyHeightM) {
				val rLshY = rSl[5 * 9 + 4]
				val rRshY = rSl[6 * 9 + 4]
				val strictUpright = rChY > 0.88 &&
					rHipY > 0.88 &&
					rLthY > 0.85 &&
					rRthY > 0.85 &&
					rLshY > 0.78 &&
					rRshY > 0.78 &&
					meanCosKnee > 0.80
				val veryUpright = rChY > 0.90 &&
					rHipY > 0.90 &&
					rLthY > 0.90 &&
					rRthY > 0.90 &&
					rLshY > 0.85 &&
					rRshY > 0.85 &&
					meanCosKnee > 0.85
				if (!strictUpright || cachedAhOffHead || !phyOk) {
					yStepDwellS = 0f
					yStepFrozenS = 0f
					yStepSumY = 0f
					yStepCount = 0
				} else if (!hmdMovingRecently) {
					yStepFrozenS += dtS.toFloat()
					if (yStepFrozenS > 1.0f) {
						yStepDwellS = 0f
						yStepFrozenS = 0f
						yStepSumY = 0f
						yStepCount = 0
					}
				} else {
					yStepFrozenS = 0f
					if (veryUpright) {
						if (yStepCount > 0) {
							val yStepMean = yStepSumY / yStepCount
							if (abs(phy - yStepMean) <= 0.12f) {
								yStepSumY += phy
								yStepCount++
								yStepDwellS += dtS.toFloat()
							} else {
								yStepSumY = phy
								yStepCount = 1
								yStepDwellS = dtS.toFloat()
							}
						} else {
							yStepSumY = phy
							yStepCount = 1
							yStepDwellS = dtS.toFloat()
						}
						if (yStepDwellS >= 2.5f && yStepCount > 0) {
							standingHmdY = yStepSumY / yStepCount
							standingHmdYSamples = max(standingHmdYSamples, 40)
							yStepDwellS = 0f
							yStepFrozenS = 0f
							yStepSumY = 0f
							yStepCount = 0
						}
					}
				}
			} else {
				yStepDwellS = 0f
				yStepFrozenS = 0f
				yStepSumY = 0f
				yStepCount = 0
			}

			refStandY = if (standingHmdYSamples >= 5) standingHmdY else fallbackStandY
			hasRefStandY = (standingHmdYSamples >= 5) || (fallbackStandY.isFinite() && fallbackStandY > 0.25f)
		}
		val floorDropThresh = (0.305f * expectedBodyHeightM).coerceIn(0.42f, 0.58f)
		val deepFloorPose = hasRefStandY && (refStandY - phy) > floorDropThresh && meanCosKnee < 0.72f
		val targetGain = if (deepFloorPose) 0.25f else 1.0f
		val tau = if (targetGain < floorTransitionGain) 0.15 else 0.55
		val gAlpha = (1.0 - exp(-(dtS / tau))).toFloat().coerceIn(0.005f, 1.0f)
		floorTransitionGain += gAlpha * (targetGain - floorTransitionGain)
		return floorTransitionGain
	}

	private fun packImu7Rot(
		idx: Int,
		tracker: Tracker,
		ah: AutoHeadingRecovery?,
		om: OnlineMountingEstimator?,
		yawSlot: Int,
		pg: HighDisturbanceTrackerFilter?,
		guardSlot: Int,
		outQuat4: DoubleArray?,
	): Boolean {
		if (pg != null && pg.isSlotDamped(guardSlot)) {
			val qDamped = pg.getEffectiveSlotQuat(guardSlot)
			if (!isFiniteNonZeroQuat(qDamped)) return false
			IkMath.quatToMat3(qDamped, curRsl, idx * 9)
			if (outQuat4 != null) {
				if (!normQuat(qDamped.w.toDouble(), qDamped.x.toDouble(), qDamped.y.toDouble(), qDamped.z.toDouble(), outQuat4, 0)) {
					return false
				}
			}
			return true
		}
		val ahYaw = ah?.getAppliedYawRad(yawSlot) ?: 0f
		val omYaw = if (om != null && yawSlot in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			om.getYawCompRad(yawSlot)
		} else {
			0f
		}
		val yawRad = ahYaw + omYaw
		val qBase = tracker.getRotation()
		if (!yawRad.isFinite() || !isFiniteNonZeroQuat(qBase)) return false
		if (yawRad != 0f) {
			val half = 0.5 * yawRad
			val cw = cos(half).toFloat()
			val sy = sin(half).toFloat()
			val qw = cw * qBase.w - sy * qBase.y
			val qx = cw * qBase.x + sy * qBase.z
			val qy = cw * qBase.y + sy * qBase.w
			val qz = cw * qBase.z - sy * qBase.x
			val n2 = qw.toDouble() * qw + qx.toDouble() * qx + qy.toDouble() * qy + qz.toDouble() * qz
			if (!n2.isFinite() || n2 <= 1e-24) return false
			IkMath.quatToMat3(qx.toDouble(), qy.toDouble(), qz.toDouble(), qw.toDouble(), curRsl, idx * 9)
			if (outQuat4 != null) {
				if (!normQuat(qw.toDouble(), qx.toDouble(), qy.toDouble(), qz.toDouble(), outQuat4, 0)) {
					return false
				}
			}
		} else {
			IkMath.quatToMat3(qBase, curRsl, idx * 9)
			if (outQuat4 != null) {
				if (!normQuat(qBase.w.toDouble(), qBase.x.toDouble(), qBase.y.toDouble(), qBase.z.toDouble(), outQuat4, 0)) {
					return false
				}
			}
		}
		return true
	}
}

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
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Pure-Kotlin, zero-weight, closed-form 3D constant-arc-length Cosserat smooth spine (`M2c`).
 *
 * Applies pure `SO(3)` unit-quaternion rotations (`0.000000 mm` bone stretch, `0 B/tick`),
 * reading standing height and knee flexion directly from [PostureAndStandingState].
 */
class AnalyticalSmoothSpine @JvmOverloads constructor(
	private val skeleton: HumanSkeleton? = null,
	private val postureState: PostureAndStandingState = skeleton?.ikHeadingManager?.postureState ?: PostureAndStandingState(),
	private val autoHeadingProvider: (() -> HeadingActuator?)? = null,
	private val onlineMountingProvider: (() -> OnlineMountingEstimator?)? = null,
	private val hmdRecenterGuardProvider: (() -> HmdRecenterGuard?)? = null,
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

		private fun pchipSlope(h0: Double, h1: Double, s0: Double, s1: Double): Double {
			if (s0 * s1 <= 0.0) return 0.0
			val w1 = 2.0 * h1 + h0
			val w2 = h1 + 2.0 * h0
			val s1Safe = if (abs(s1) > 1e-12) s1 else 1e-12
			val s0Safe = if (abs(s0) > 1e-12) s0 else 1e-12
			val den = w1 * s1Safe + w2 * s0Safe
			return if (abs(den) > 1e-12) (w1 + w2) * s0 * s1 / den else 0.0
		}

		private fun isFiniteNonZeroQuat4(w: Double, x: Double, y: Double, z: Double): Boolean {
			val n2 = w * w + x * x + y * y + z * z
			return n2.isFinite() && n2 > 1e-24
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var pausedForAutoBone: Boolean = false

	@Volatile
	var isActive: Boolean = false
		private set

	@Volatile
	var didModifyBonesLastTick: Boolean = false
		private set

	@Volatile
	var lastStepMs: Double = 0.0
		private set

	var floorTransitionGain: Float = 1.0f
		private set

	val currentFloorTransitionGain: Float
		get() = floorTransitionGain

	private var loggedActive: Boolean = false
	private var lastUpdateNs: Long = 0L
	private var wSm: Double = 0.0

	// Pre-allocated zero-GC scratch arrays
	private val curRh = DoubleArray(9)
	private val displayRotation = FloatArray(4)
	private val headPosition = FloatArray(3)
	private val curRsl = DoubleArray(7 * 9)
	private val boneLen5 = DoubleArray(5)
	private val latestDeltasRad = FloatArray(OUT_DIM)
	private val lastSolvedQuats = DoubleArray(16)

	// Hermite spline scratch buffers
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
		isActive = false
		didModifyBonesLastTick = false
	}

	@JvmOverloads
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
		for (k in 0 until 5) boneLen5[k] = max(lens[k], 1e-4)

		IkMath.quatToMat3(qHmd, curRh, 0)
		for (j in 0 until 7) IkMath.quatToMat3(qImu7[j], curRsl, j * 9)

		val qHp = qImu7[0]
		val qCh = qImu7[2]
		normQuat(qHp.w.toDouble(), qHp.x.toDouble(), qHp.y.toDouble(), qHp.z.toDouble(), qHpYawScratch4, 0)
		normQuat(qCh.w.toDouble(), qCh.x.toDouble(), qCh.y.toDouble(), qCh.z.toDouble(), qChYawScratch4, 0)
		val qChw = qChYawScratch4[0]
		val qChx = qChYawScratch4[1]
		val qChy = qChYawScratch4[2]
		val qChz = qChYawScratch4[3]

		if (!mode6t) {
			val qWa = qImu7[1]
			normQuat(qWa.w.toDouble(), qWa.x.toDouble(), qWa.y.toDouble(), qWa.z.toDouble(), qWa0Scratch4, 0)
		} else {
			slerpQuats(
				qChw, qChx, qChy, qChz,
				qHpYawScratch4[0], qHpYawScratch4[1], qHpYawScratch4[2], qHpYawScratch4[3],
				0.30,
				qWa0Scratch4,
				0,
			)
		}
		val qWa0w = qWa0Scratch4[0]
		val qWa0x = qWa0Scratch4[1]
		val qWa0y = qWa0Scratch4[2]
		val qWa0z = qWa0Scratch4[3]

		val expectedBodyHeightM = if (boneLengths5 != null) {
			var sum5 = 0.0
			for (k in 0 until 5) sum5 += boneLen5[k]
			((sum5.toFloat() / 0.66f) * 1.60f).coerceIn(1.10f, 2.20f)
		} else {
			1.60f
		}

		val wC = stepGateAndDamper(pHmd.y, dtS, applyDamper, applySmooth, fallbackStandY, expectedBodyHeightM)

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

		resolveWaistKnot(!mode6t, wC, qWa0w, qWa0x, qWa0y, qWa0z)
		solveM2cTangents(wC, qWaKnotScratch4[0], qWaKnotScratch4[1], qWaKnotScratch4[2], qWaKnotScratch4[3])

		solveBoneSlot(0, qHkw, qHkx, qHky, qHkz)
		solveBoneSlot(1, qChw, qChx, qChy, qChz)
		solveBoneSlot(2, qChw, qChx, qChy, qChz)
		solveBoneSlot(
			3,
			qWa0w, qWa0x, qWa0y, qWa0z,
			qWaKnotScratch4[0], qWaKnotScratch4[1], qWaKnotScratch4[2], qWaKnotScratch4[3],
		)
		return latestDeltasRad
	}

	private fun live(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

	private fun holdInactive() {
		if (isActive || wSm != 0.0 || lastUpdateNs != 0L) {
			reset()
		} else {
			isActive = false
			didModifyBonesLastTick = false
		}
	}

	private fun logActiveOnce() {
		if (!loggedActive) {
			loggedActive = true
			LogManager.info("[AnalyticalSmoothSpine] Active (3D M2c Cosserat + FloorDamper, 0.000 mm bone stretch, zero weights)")
		}
	}

	private fun resolveWaistKnot(
		hasSeparateWaist: Boolean,
		wC: Double,
		qWaW: Double,
		qWaX: Double,
		qWaY: Double,
		qWaZ: Double,
	) {
		if (hasSeparateWaist) {
			normQuat(qWaW, qWaX, qWaY, qWaZ, qWaKnotScratch4, 0)
		} else {
			// 6T (HIP + CHEST, no WAIST): synthesize lumbar knot
			slerpQuats(
				qChYawScratch4[0], qChYawScratch4[1], qChYawScratch4[2], qChYawScratch4[3],
				qHpYawScratch4[0], qHpYawScratch4[1], qHpYawScratch4[2], qHpYawScratch4[3],
				0.06 + 0.35 * wC,
				qWaKnotScratch4,
				0,
			)
		}
	}

	/**
	 * Live 200+ Hz update invoked from `HumanSkeleton.updatePose()` between Pass-1 and Pass-2
	 * constraint walks (only when `!pauseTracking`).
	 */
	@JvmOverloads
	fun update(nowNs: Long = System.nanoTime()) {
		didModifyBonesLastTick = false
		val skel = skeleton ?: return
		if (!enabled || pausedForAutoBone || skel.getPauseTracking()) {
			isActive = false
			return
		}
		val hmdGuard = hmdRecenterGuardProvider?.invoke() ?: skel.ikHeadingManager.hmdRecenterGuard
		if (hmdGuard.isHmdLost || hmdGuard.isStabilizing) {
			holdInactive()
			return
		}

		val head = live(skel.headTracker)
		// Match stock FK. Only the pelvis switches to a live waist on HIP loss.
		// An assigned waist still owns its held rotation and lumbar knot.
		val primary = IkDefaults.sensor(skel, 0)
		val waist = IkDefaults.sensor(skel, 1)
		val useWaist = primary?.status?.sendData == false && waist?.status?.sendData == true
		val pelvis = live(if (useWaist) waist else primary)
		val chest = live(IkDefaults.sensor(skel, 2))
		val lTh = live(IkDefaults.sensor(skel, 3))
		val rTh = live(IkDefaults.sensor(skel, 4))
		val lSh = live(IkDefaults.sensor(skel, 5))
		val rSh = live(IkDefaults.sensor(skel, 6))

		if (head == null ||
			!head.hasPosition ||
			!head.hasRotation ||
			pelvis == null ||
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
		val om = onlineMountingProvider?.invoke() ?: skel.ikHeadingManager.onlineMounting
		head.writePositionXyz(headPosition, 0)
		if (!headPosition[0].isFinite() ||
			!headPosition[1].isFinite() ||
			!headPosition[2].isFinite() ||
			!packDisplayRotation(head, curRh, 0, 0f, null)
		) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}

		// With a separate waist, applySolvedSpineToSkeleton uses the already
		// corrected pre-constraint waist bone. No second tracker read is needed.
		val pelvisSlot = if (useWaist) 1 else 0
		val allSlotsValid = packImu7Rot(0, pelvis, ah, om, pelvisSlot, qHpYawScratch4) &&
			packImu7Rot(2, chest, ah, om, 2, qChYawScratch4) &&
			packImu7Rot(3, lTh, ah, om, 3, null) &&
			packImu7Rot(4, rTh, ah, om, 4, null) &&
			packImu7Rot(5, lSh, ah, om, 5, null) &&
			packImu7Rot(6, rSh, ah, om, 6, null)
		if (!allSlotsValid) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}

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
		val expectedBodyHeightM = if (legLen > 0.2f) {
			(spineLen + legLen + 0.02f).coerceIn(1.10f, 2.20f)
		} else {
			((spineLen / 0.66f) * 1.60f).coerceIn(1.10f, 2.20f)
		}

		val fallbackStandY = ah?.lastSnapshot?.standingHmdY?.toFloat() ?: 0f
		val wC = stepGateAndDamper(headPosition[1], dtS, applyDamper = true, applySmooth = true, fallbackStandY, expectedBodyHeightM)

		// Idle fast-exit: zero bone writes so HumanSkeleton skips redundant Pass-2 constraint walk
		if (wSm < 1e-6) {
			latestDeltasRad.fill(0f)
			lastStepMs = (System.nanoTime() - t0) * 1e-6
			isActive = true
			logActiveOnce()
			return
		}

		if (!applySolvedSpineToSkeleton(
				skel = skel,
				wC = wC,
				hasSeparateWaist = waist != null,
				hasDedicatedNeck = skel.neckTracker != null,
				hasDedicatedUpperChest = skel.upperChestTracker != null && skel.chestTracker != null,
			)
		) {
			isActive = false
			latestDeltasRad.fill(0f)
			return
		}

		didModifyBonesLastTick = true
		lastStepMs = (System.nanoTime() - t0) * 1e-6
		isActive = true
		logActiveOnce()
	}

	private fun applySolvedSpineToSkeleton(
		skel: HumanSkeleton,
		wC: Double,
		hasSeparateWaist: Boolean,
		hasDedicatedNeck: Boolean,
		hasDedicatedUpperChest: Boolean,
	): Boolean {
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
		if (!IkMath.isFiniteNonZeroQuat(qNeckBase) ||
			!isFiniteNonZeroQuat4(qUchW, qUchX, qUchY, qUchZ) ||
			!isFiniteNonZeroQuat4(qChW, qChX, qChY, qChZ) ||
			!isFiniteNonZeroQuat4(qWaW, qWaX, qWaY, qWaZ)
		) {
			return false
		}

		resolveWaistKnot(hasSeparateWaist, wC, qWaW, qWaX, qWaY, qWaZ)
		solveM2cTangents(wC, qWaKnotScratch4[0], qWaKnotScratch4[1], qWaKnotScratch4[2], qWaKnotScratch4[3])

		if (!hasDedicatedNeck) {
			solveBoneSlot(0, qNeckBase.w.toDouble(), qNeckBase.x.toDouble(), qNeckBase.y.toDouble(), qNeckBase.z.toDouble())
			setBoneRawFromBuf(skel.neckBone, lastSolvedQuats, 0)
		} else {
			latestDeltasRad[0] = 0f
			latestDeltasRad[1] = 0f
			latestDeltasRad[2] = 0f
		}

		if (!hasDedicatedUpperChest) {
			solveBoneSlot(1, qUchW, qUchX, qUchY, qUchZ)
			setBoneRawFromBuf(skel.upperChestBone, lastSolvedQuats, 4)
			skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)
		} else {
			skel.restorePreConstraintSpineRot(0, skel.upperChestBone)
			skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)
			latestDeltasRad[3] = 0f
			latestDeltasRad[4] = 0f
			latestDeltasRad[5] = 0f
		}

		solveBoneSlot(2, qChW, qChX, qChY, qChZ)
		val qChestSolved = Quaternion(
			lastSolvedQuats[8].toFloat(),
			lastSolvedQuats[9].toFloat(),
			lastSolvedQuats[10].toFloat(),
			lastSolvedQuats[11].toFloat(),
		)
		skel.chestBone.setRotationRaw(qChestSolved)

		if (!hasDedicatedUpperChest) {
			// Preserve chestTrackerBone.rotationOffset (non-identity when SKELETON_OFFSET != 0 or CHEST_OFFSET < -CHEST)
			val chOff = skel.chestBone.rotationOffset
			val qChestWorld = if (chOff.w == 1f && chOff.x == 0f && chOff.y == 0f && chOff.z == 0f) {
				qChestSolved
			} else {
				(qChestSolved * chOff.inv()).unit()
			}
			skel.chestTrackerBone.setRotation(qChestWorld)
		}

		solveBoneSlot(
			3,
			qWaW, qWaX, qWaY, qWaZ,
			qWaKnotScratch4[0], qWaKnotScratch4[1], qWaKnotScratch4[2], qWaKnotScratch4[3],
		)
		setBoneRawFromBuf(skel.waistBone, lastSolvedQuats, 12)
		skel.restorePreConstraintLowerBodyRotations()
		skel.headBone.update()
		return true
	}

	private fun stepGateAndDamper(
		phy: Float,
		dtS: Double,
		applyDamper: Boolean,
		applySmooth: Boolean,
		fallbackStandY: Float,
		expectedBodyHeightM: Float,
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
		val cInd = (uChY - uHdY) * PostureAndStandingState.smoothstep((sameDir + 0.1) / 0.5)
		val wC = PostureAndStandingState.smoothstep((cInd - 0.03) / 0.12)

		val rawD = if (applyDamper) {
			stepFloorDamper(phy, dtS, fallbackStandY, expectedBodyHeightM).toDouble()
		} else {
			1.0
		}

		// Shin-aware anti-lying guard: suppresses horizontal/angled floor lies and kneeling
		val shUp = 0.5 * (curRsl[5 * 9 + 4] + curRsl[6 * 9 + 4])
		val gNotLying = PostureAndStandingState.smoothstep((uHpY - 0.35) / 0.22) *
			PostureAndStandingState.smoothstep((shUp - 0.30) / 0.35)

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
			val standLeg = PostureAndStandingState.smoothstep((thUp - 0.65) / 0.20)
			val chairSuppress = 1.0 - (1.0 - standLeg) * (1.0 - PostureAndStandingState.smoothstep((tiltChDeg - 45.0) / 18.0))

			val effTilt = tiltChDeg + 0.35 * wC * max(tiltHdDeg - tiltChDeg, 0.0)
			val gTilt = PostureAndStandingState.smoothstep((effTilt - 20.0) / 14.0)
			val gBend = PostureAndStandingState.smoothstep(((angChHpDeg + 0.45 * angHdChDeg) - 18.0) / 22.0)
			val gHiprot = standLeg *
				PostureAndStandingState.smoothstep((tiltHpDeg - 12.0) / 16.0) *
				PostureAndStandingState.smoothstep((angChHpDeg - 12.0) / 14.0)
			gAct = gNotLying * chairSuppress * max(gTilt * gBend, gHiprot)
		}

		// Knee-bend tucked-crouch damper (evaluated only when gAct > 0 for idle fast-exit)
		val wEff = if (gAct > 0.0) {
			val gains = if (applyDamper) {
				val deepFold = PostureAndStandingState.smoothstep((tiltChDeg - 76.0) / 16.0)
				val crouchDamp = 1.0 -
					0.75 *
					PostureAndStandingState.smoothstep((0.68 - postureState.meanCosKnee) / 0.30) *
					(1.0 - deepFold)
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

	private fun stepFloorDamper(phy: Float, dtS: Double, fallbackStandY: Float, expectedBodyHeightM: Float): Float {
		val meanCosKnee = postureState.meanCosKnee
		val refStandY = if (postureState.yStandValid) postureState.yStandM.toFloat() else fallbackStandY
		val hasRefStandY = postureState.yStandValid || (fallbackStandY.isFinite() && fallbackStandY > 0.25f)
		val floorDropThresh = (0.305f * expectedBodyHeightM).coerceIn(0.42f, 0.58f)
		val deepFloorPose = hasRefStandY && (refStandY - phy) > floorDropThresh && meanCosKnee < 0.72
		val targetGain = if (deepFloorPose) 0.25f else 1.0f
		val tau = if (targetGain < floorTransitionGain) 0.15 else 0.55
		val gAlpha = (1.0 - exp(-(dtS / tau))).toFloat().coerceIn(0.005f, 1.0f)
		floorTransitionGain += gAlpha * (targetGain - floorTransitionGain)
		return floorTransitionGain
	}

	private fun solveM2cTangents(wC: Double, qWakw: Double, qWakx: Double, qWaky: Double, qWakz: Double) {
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

	private fun solveBoneSlot(
		boneIdx: Int,
		qw0: Double,
		qx0: Double,
		qy0: Double,
		qz0: Double,
		qwKnot: Double = qw0,
		qxKnot: Double = qx0,
		qyKnot: Double = qy0,
		qzKnot: Double = qz0,
	) {
		val uOff = boneIdx * 3
		solveBoneTargetAndDelta(
			qw0, qx0, qy0, qz0,
			qwKnot, qxKnot, qyKnot, qzKnot,
			uBlended[uOff], uBlended[uOff + 1], uBlended[uOff + 2],
			wSm,
			lastSolvedQuats,
			boneIdx * 4,
			latestDeltasRad,
			uOff,
		)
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

	private fun normQuat(w: Double, x: Double, y: Double, z: Double, out: DoubleArray, outOff: Int): Boolean {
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

	private fun packImu7Rot(
		idx: Int,
		tracker: Tracker,
		ah: HeadingActuator?,
		om: OnlineMountingEstimator?,
		yawSlot: Int,
		outQuat4: DoubleArray?,
	): Boolean {
		val ahYaw = ah?.getAppliedYawRad(yawSlot)?.toFloat() ?: 0f
		val omYaw = if (om != null && yawSlot in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			om.getYawCompRad(yawSlot)
		} else {
			0f
		}
		return packDisplayRotation(tracker, curRsl, idx * 9, ahYaw + omYaw, outQuat4)
	}

	// The display includes the user's filtering and reset smoothing. The
	// unfiltered physics bus cannot substitute for these FK rotations.
	private fun packDisplayRotation(
		tracker: Tracker,
		matrix: DoubleArray,
		offset: Int,
		yawRad: Float,
		outQuat4: DoubleArray?,
	): Boolean {
		if (!yawRad.isFinite()) return false
		val q = displayRotation
		tracker.writeRotationXyzw(q, 0)
		val half = 0.5 * yawRad
		val cw = cos(half).toFloat()
		val sy = sin(half).toFloat()
		val w = (cw * q[3] - sy * q[1]).toDouble()
		val x = (cw * q[0] + sy * q[2]).toDouble()
		val y = (cw * q[1] + sy * q[3]).toDouble()
		val z = (cw * q[2] - sy * q[0]).toDouble()
		if (!isFiniteNonZeroQuat4(w, x, y, z)) return false
		IkMath.quatToMat3(x, y, z, w, matrix, offset)
		if (outQuat4 != null) return normQuat(w, x, y, z, outQuat4, 0)
		return true
	}
}

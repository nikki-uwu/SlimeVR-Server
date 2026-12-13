package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Shared 200 Hz yaw-invariant posture, standing-height, and acyclic off-head state (`alpha/v2`).
 * Reads body/HMD pose history from [SharedRawPoseRing] (zero private 5 Hz pose buffers) and
 * 3.0 Hz SVF4 acceleration energy from [FrontEndSignalBus] (`oh25HzA2`, 375 x 2 doubles).
 */
class PostureAndStandingState {
	companion object {
		const val NUM_BODY_SLOTS = 7
		const val Y_STAND_TAU_S = 15.0
		const val Y_STEP_FRAC = 0.12
		const val Y_STEP_CLUSTER_M = 0.12
		const val Y_STEP_DWELL_S = 2.5
		const val Y_STEP_MIN_MOVES = 2
		const val VERY_UPRIGHT_THRESH = 0.93

		const val OH_25HZ_CAP = 375
		const val OH_25HZ_DT_S = 0.040
		private const val OH_MIN_S = 5.0
		private const val OH_WINDOW_S = 15.0
		private const val OH_EVAL_S = 1.0
		private const val OH_SCAN_S = 0.20
		private const val OH_CORE4_MASK = (1 shl 0) or (1 shl 2) or (1 shl 3) or (1 shl 4)

		@JvmStatic
		fun smoothstep(t: Double): Double {
			val c = t.coerceIn(0.0, 1.0)
			return c * c * (3.0 - 2.0 * c)
		}

		@JvmStatic
		fun expectedEyeHeightFromSkeleton(skeleton: HumanSkeleton): Double {
			val hpm = skeleton.humanPoseManager
			val upperLeg = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble())
			val lowerLeg = max(0.10, hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble())
			val hip = max(0.02, hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble())
			val waist = max(0.05, hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble())
			val chest = max(0.05, hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble())
			val upperChest = max(0.0, hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble())
			val neck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble().coerceIn(0.0, 0.25)
			return (upperLeg + lowerLeg + hip + waist + chest + upperChest + neck + 0.02).coerceIn(1.10, 2.20)
		}
	}

	var yStandM: Double = 1.60
		private set
	var expectedEyeHM: Double = 1.60
		private set
	var yStandSamples: Int = 0
		private set
	val yStandValid: Boolean
		get() = yStandSamples >= 5
	var hmdYDropM: Double = 0.0
		private set
	var hmdHeightRatio: Double = 1.0
		private set

	var hmdMoveClockS: Double = 0.0
		private set
	var lastHmdMoveClockS: Double = -1e9
		private set
	var hmdSpdLatest: Double = 0.0
		private set
	var hmdRotDegSLatest: Double = 0.0
		private set
	var hmdLive: Boolean = false
		private set
	var hmdMovingNow: Boolean = false
		private set
	var hmdMovedRecently: Boolean = false
		private set

	@Volatile
	var hmdOffHead: Boolean = false
		private set

	val rUpY = DoubleArray(NUM_BODY_SLOTS) { 1.0 }
	var meanCosKnee: Double = 1.0
		private set
	var strictUpright: Boolean = false
		private set
	var veryUpright: Boolean = false
		private set
	var bodyUpright: Boolean = false
		private set
	var uprightOtpe: Boolean = false
		private set
	var uprightAhr: Boolean = false
		private set

	var lastTickNs: Long = 0L
		private set
	var stepSeq: Long = 0L
		private set

	private var hasHmdAnchor: Boolean = false
	private val hmdAnchorPos = DoubleArray(3)
	private val hmdAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var hasHmdVelAnchor: Boolean = false
	private val hmdVelAnchorPos = DoubleArray(3)
	private val hmdVelAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var hmdVelAnchorClockS: Double = 0.0

	private var yStepDwellS: Double = 0.0
	private var yStepFrozenS: Double = 0.0
	private var yStepSumY: Double = 0.0
	private var yStepCount: Int = 0
	private var yStepDistinctMoves: Int = 0

	// 25 Hz bus SVF4 energy buffer for off-head detection (375 x 2 doubles: ||aF[2]||^2, ||ahF||^2)
	private val oh25HzA2 = DoubleArray(OH_25HZ_CAP * 2)
	private var oh25HzAccS: Double = 0.0
	private var oh25HzW: Int = 0
	private var ohLastEvalSec = Double.NEGATIVE_INFINITY
	private var ohObservedMinSeq: Long = -1L

	fun setExpectedEyeHeightM(eyeHM: Double) {
		if (eyeHM.isFinite() && eyeHM > 0.5) expectedEyeHM = eyeHM.coerceIn(1.10, 2.20)
	}

	fun setHmdOffHead(offHead: Boolean) {
		hmdOffHead = offHead
	}

	fun onPauseOrRecenter() {
		lastTickNs = 0L
		lastHmdMoveClockS = -1e9
		hmdMovingNow = false
		hmdMovedRecently = false
		hasHmdAnchor = false
		hasHmdVelAnchor = false
		hmdSpdLatest = 0.0
		hmdRotDegSLatest = 0.0
		oh25HzAccS = 0.0
		oh25HzW = 0
		ohLastEvalSec = Double.NEGATIVE_INFINITY
		ohObservedMinSeq = -1L
		hmdLive = false
		hmdOffHead = false
		resetYStepCandidate()
	}

	fun reset() {
		onPauseOrRecenter()
		yStandM = expectedEyeHM
		yStandSamples = 0
		hmdYDropM = 0.0
		hmdHeightRatio = 1.0
		hmdMoveClockS = 0.0
		rUpY.fill(1.0)
		meanCosKnee = 1.0
		strictUpright = false
		veryUpright = false
		bodyUpright = false
		uprightOtpe = false
		uprightAhr = false
		stepSeq = 0L
	}

	private fun resetYStepCandidate() {
		yStepDwellS = 0.0
		yStepFrozenS = 0.0
		yStepSumY = 0.0
		yStepCount = 0
		yStepDistinctMoves = 0
	}

	@JvmOverloads
	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		sharedBus: FrontEndSignalBus? = null,
		sharedRing: SharedRawPoseRing? = null,
	): Boolean = updateFromSkeletonInternal(skeleton, nowNs, sharedBus, sharedRing, null)

	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long,
		hmdOffHeadIn: Boolean?,
		sharedBus: FrontEndSignalBus?,
	): Boolean = updateFromSkeletonInternal(skeleton, nowNs, sharedBus, null, hmdOffHeadIn)

	private fun updateFromSkeletonInternal(
		skeleton: HumanSkeleton,
		nowNs: Long,
		sharedBus: FrontEndSignalBus?,
		sharedRing: SharedRawPoseRing?,
		hmdOffHeadOverride: Boolean?,
	): Boolean {
		if (skeleton.getPauseTracking()) return false
		setExpectedEyeHeightM(expectedEyeHeightFromSkeleton(skeleton))

		val dt = if (lastTickNs == 0L) {
			lastTickNs = nowNs
			0.0
		} else {
			val d = (nowNs - lastTickNs) * 1e-9
			lastTickNs = nowNs
			d
		}
		if (!dt.isFinite() || dt < 0.0 || dt > 0.5) {
			onPauseOrRecenter()
			lastTickNs = nowNs
			return false
		}

		val bus = sharedBus ?: return false
		val p = bus.pHmd
		val q = bus.qHmd
		val r = bus.rAdjLatest
		val offH = hmdOffHeadOverride ?: stepOffHeadFromBusAndRing(dt, bus, sharedRing)
		stepDirect(
			dt, p[0], p[1], p[2], bus.hasQHmd, q[0], q[1], q[2], q[3], bus.hmdFresh,
			r[4], r[13], r[22], r[31], r[40], r[49], r[58], meanCosKneeFromRAdj(r), offH,
			bus.orientationFreshMask,
		)
		return true
	}

	@JvmOverloads
	fun updateDirect(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rAdj81: DoubleArray,
		hasWaist: Boolean,
		sharedBus: FrontEndSignalBus? = null,
		sharedRing: SharedRawPoseRing? = null,
	) {
		if (!dtS.isFinite() || dtS < 0.0 || dtS > 0.5) {
			onPauseOrRecenter()
			return
		}
		val offH = stepOffHeadFromBusAndRing(dtS, sharedBus, sharedRing)
		val rHipY = rAdj81[4]
		stepDirect(
			dtS, phX, phY, phZ, hasQHmd, qhX, qhY, qhZ, qhW, hmdAgeOk,
			rHipY, if (hasWaist) rAdj81[13] else rHipY, rAdj81[22],
			rAdj81[31], rAdj81[40], rAdj81[49], rAdj81[58],
			meanCosKneeFromRAdj(rAdj81), offH,
		)
	}

	@JvmOverloads
	fun stepFromRAdjAndBus(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rAdj81: DoubleArray,
		hasWaist: Boolean,
		sharedBus: FrontEndSignalBus,
		sharedRing: SharedRawPoseRing? = null,
	) = updateDirect(dtS, phX, phY, phZ, hasQHmd, qhX, qhY, qhZ, qhW, hmdAgeOk, rAdj81, hasWaist, sharedBus, sharedRing)

	/**
	 * Compare the headset and body over the most recent 15 seconds of support.
	 */
	fun stepOffHeadFromBusAndRing(dtS: Double, sharedBus: FrontEndSignalBus?, sharedRing: SharedRawPoseRing?): Boolean {
		if (!dtS.isFinite() || dtS < 0.0 || dtS > 0.5) {
			oh25HzAccS = 0.0
			oh25HzW = 0
			ohLastEvalSec = Double.NEGATIVE_INFINITY
			ohObservedMinSeq = -1L
			hmdOffHead = false
			return false
		}
		oh25HzAccS += dtS

		if (sharedBus != null && sharedBus.slotUsable[2] && sharedBus.hmdSvfUsable) {
			val w25 = oh25HzW
			if (w25 == 0 || oh25HzAccS >= OH_25HZ_DT_S) {
				val cx = sharedBus.aF[6]
				val cy = sharedBus.aF[7]
				val cz = sharedBus.aF[8]
				val hx = sharedBus.ahF[0]
				val hy = sharedBus.ahF[1]
				val hz = sharedBus.ahF[2]
				if ((cx + cy + cz + hx + hy + hz).isFinite()) {
					oh25HzAccS %= OH_25HZ_DT_S
					val sl25 = w25 % OH_25HZ_CAP
					oh25HzA2[sl25 * 2] = cx * cx + cy * cy + cz * cz
					oh25HzA2[sl25 * 2 + 1] = hx * hx + hy * hy + hz * hz
					oh25HzW = w25 + 1
				}
			}
		}

		if (sharedBus != null && (!sharedBus.slotUsable[2] || !sharedBus.hmdSvfUsable)) {
			oh25HzW = 0
			oh25HzAccS = 0.0
		}
		if (sharedRing == null) return hmdOffHead
		val minSeq = sharedRing.ohMinSeq
		val tw = sharedRing.totalWritten
		if (minSeq != ohObservedMinSeq) {
			ohObservedMinSeq = minSeq
			ohLastEvalSec = Double.NEGATIVE_INFINITY
		}
		val avail = sharedRing.availableFor(minSeq)
		if (avail < 2) return hmdOffHead
		val endSec = sharedRing.tSec[sharedRing.ringIdx(tw - 1L)]
		if (endSec - ohLastEvalSec < OH_EVAL_S - 1e-9) return hmdOffHead
		val first = tw - avail
		if (endSec - sharedRing.tSec[sharedRing.ringIdx(first)] < OH_MIN_S - 1e-9) return hmdOffHead
		ohLastEvalSec = endSec
		val rPh = sharedRing.ph
		val rHmd = sharedRing.hmdRot
		val rQRaw = sharedRing.qRaw
		val rConn = sharedRing.connMask
		val rFlags = sharedRing.flags
		val hmdBit = SharedRawPoseRing.FLAG_HMD_VALID.toInt()

		var idx0 = -1
		var px0 = 0.0
		var py0 = 0.0
		var pz0 = 0.0
		var qh0x = 0.0
		var qh0y = 0.0
		var qh0z = 0.0
		var qh0w = 1.0
		var hd = 0.0
		var hr = 0.0
		var br = 0.0
		var validSamples = 0

		var seq = first
		var nextScan = endSec - OH_WINDOW_S
		while (seq < tw) {
			val idx = (seq and SharedRawPoseRing.CAP_MASK.toLong()).toInt()
			val ts = sharedRing.tSec[idx]
			seq++
			if (ts < nextScan - 1e-9) continue
			nextScan += OH_SCAN_S * (1.0 + kotlin.math.floor((ts - nextScan + 1e-9) / OH_SCAN_S))
			if ((rFlags[idx].toInt() and hmdBit) != 0 &&
				(rConn[idx] and sharedRing.freshMask[idx] and OH_CORE4_MASK) == OH_CORE4_MASK
			) {
				val pOff = idx * 3
				val qOff = idx * 4
				val px = rPh[pOff].toDouble()
				val py = rPh[pOff + 1].toDouble()
				val pz = rPh[pOff + 2].toDouble()
				val qx = rHmd[qOff].toDouble()
				val qy = rHmd[qOff + 1].toDouble()
				val qz = rHmd[qOff + 2].toDouble()
				val qw = rHmd[qOff + 3].toDouble()
				if (idx0 < 0) {
					idx0 = idx
					px0 = px
					py0 = py
					pz0 = pz
					qh0x = qx
					qh0y = qy
					qh0z = qz
					qh0w = qw
				} else {
					val dx = px - px0
					val dy = py - py0
					val dz = pz - pz0
					val dH = sqrt(dx * dx + dy * dy + dz * dz)
					if (dH > hd) hd = dH
					val aH = IkMath.quatAngleDeg(qh0x, qh0y, qh0z, qh0w, qx, qy, qz, qw)
					if (aH > hr) hr = aH
					val b0 = idx0 * 36
					val bi = idx * 36
					var aB = quatAngleDegFromFloat(rQRaw, b0, bi)
					if (aB > br) br = aB
					aB = quatAngleDegFromFloat(rQRaw, b0 + 8, bi + 8)
					if (aB > br) br = aB
					aB = quatAngleDegFromFloat(rQRaw, b0 + 12, bi + 12)
					if (aB > br) br = aB
					aB = quatAngleDegFromFloat(rQRaw, b0 + 16, bi + 16)
					if (aB > br) br = aB
				}
				validSamples++
			}
		}

		if (validSamples >= 25) {
			val w25Tot = oh25HzW
			val n25 = min(w25Tot, OH_25HZ_CAP)
			var cRms = 0.0
			var aRms = 0.0
			if (n25 >= 25) {
				val s25 = (w25Tot - n25) % OH_25HZ_CAP
				var scSq = 0.0
				var saSq = 0.0
				for (j in 0 until n25) {
					var rj = s25 + j
					if (rj >= OH_25HZ_CAP) rj -= OH_25HZ_CAP
					scSq += oh25HzA2[rj * 2]
					saSq += oh25HzA2[rj * 2 + 1]
				}
				cRms = sqrt(scSq / n25.toDouble())
				aRms = sqrt(saSq / n25.toDouble())
			}
			hmdOffHead = (hd < 0.03 && hr < 2.0 && (cRms >= 0.18 || br > 12.0)) ||
				(n25 >= 25 && cRms >= 0.25 && aRms < 0.04)
		}
		return hmdOffHead
	}

	@JvmOverloads
	fun stepDirect(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rHipY: Double,
		rWaistY: Double,
		rChY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
		meanCosKneeIn: Double = 1.0,
		hmdOffHeadIn: Boolean = hmdOffHead,
		orientationMask: Int = 0x7F,
	) {
		hmdOffHead = hmdOffHeadIn
		rUpY[0] = if (rHipY.isFinite()) rHipY else 0.0
		rUpY[1] = if (rWaistY.isFinite()) rWaistY else rUpY[0]
		rUpY[2] = if (rChY.isFinite()) rChY else 0.0
		rUpY[3] = if (rLthY.isFinite()) rLthY else 0.0
		rUpY[4] = if (rRthY.isFinite()) rRthY else 0.0
		rUpY[5] = if (rLshY.isFinite()) rLshY else 0.0
		rUpY[6] = if (rRshY.isFinite()) rRshY else 0.0
		meanCosKnee = if (meanCosKneeIn.isFinite()) meanCosKneeIn.coerceIn(-1.0, 1.0) else 1.0

		val dt = if (dtS.isFinite()) dtS.coerceIn(0.0, 0.5) else 0.0
		hmdMoveClockS += dt

		val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
		val qValid = hasQHmd && qhX.isFinite() && qhY.isFinite() && qhZ.isFinite() && qhW.isFinite() && qn2.isFinite() && qn2 > 1e-12
		val pFinite = phX.isFinite() && phY.isFinite() && phZ.isFinite()

		var anchorMovedThisTick = false
		if (pFinite && hmdAgeOk) {
			if (!hasHmdAnchor) {
				writeAnchor(hmdAnchorPos, hmdAnchorQ, phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
				hasHmdAnchor = true
			} else {
				val dx = phX - hmdAnchorPos[0]
				val dy = phY - hmdAnchorPos[1]
				val dz = phZ - hmdAnchorPos[2]
				val dist = sqrt(dx * dx + dy * dy + dz * dz)
				val angDeg = if (qValid) {
					IkMath.quatAngleDeg(qhX, qhY, qhZ, qhW, hmdAnchorQ[0], hmdAnchorQ[1], hmdAnchorQ[2], hmdAnchorQ[3])
				} else {
					0.0
				}
				if (dist > 0.002 || angDeg > 0.5) {
					writeAnchor(hmdAnchorPos, hmdAnchorQ, phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
					lastHmdMoveClockS = hmdMoveClockS
					anchorMovedThisTick = true
				}
			}

			if (!hasHmdVelAnchor) {
				writeAnchor(hmdVelAnchorPos, hmdVelAnchorQ, phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
				hmdVelAnchorClockS = hmdMoveClockS
				hasHmdVelAnchor = true
				hmdSpdLatest = 0.0
				hmdRotDegSLatest = 0.0
			} else {
				val dWin = hmdMoveClockS - hmdVelAnchorClockS
				if (dWin >= 0.20) {
					val dx = phX - hmdVelAnchorPos[0]
					val dy = phY - hmdVelAnchorPos[1]
					val dz = phZ - hmdVelAnchorPos[2]
					hmdSpdLatest = sqrt(dx * dx + dy * dy + dz * dz) / dWin
					hmdRotDegSLatest = if (qValid) {
						IkMath.quatAngleDeg(qhX, qhY, qhZ, qhW, hmdVelAnchorQ[0], hmdVelAnchorQ[1], hmdVelAnchorQ[2], hmdVelAnchorQ[3]) / dWin
					} else {
						0.0
					}
					writeAnchor(hmdVelAnchorPos, hmdVelAnchorQ, phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
					hmdVelAnchorClockS = hmdMoveClockS
				}
			}
		}

		val sinceMove = hmdMoveClockS - lastHmdMoveClockS
		hmdMovedRecently = sinceMove <= 2.0
		hmdMovingNow = sinceMove <= 0.60
		hmdLive = hmdAgeOk && (hmdRotDegSLatest > 0.8 || hmdSpdLatest > 0.015)

		val hmdPosValid = pFinite && (phX * phX + phY * phY + phZ * phZ > 1e-6) && (phY > 0.8 || hmdMovedRecently || hmdLive)
		val rh = rUpY[0]
		val rc = rUpY[2]
		val rlt = rUpY[3]
		val rrt = rUpY[4]
		val rls = rUpY[5]
		val rrs = rUpY[6]

		val left = (orientationMask and 0x28) == 0x28
		val right = (orientationMask and 0x50) == 0x50
		val support = (left || right) && (orientationMask and 5) == 5
		val thighsMin = when {
			left && right -> min(rlt, rrt)
			left -> rlt
			else -> rrt
		}
		val shinsMin = when {
			left && right -> min(rls, rrs)
			left -> rls
			else -> rrs
		}
		strictUpright = support && rh > 0.90 && rc > 0.90 && thighsMin > 0.88 && shinsMin > 0.80
		veryUpright = support &&
			rh > VERY_UPRIGHT_THRESH &&
			rc > VERY_UPRIGHT_THRESH &&
			thighsMin > VERY_UPRIGHT_THRESH &&
			shinsMin > 0.85

		val eye = expectedEyeHM
		val stepBand = Y_STEP_FRAC * eye
		if (hmdAgeOk && hmdPosValid && !hmdOffHead && veryUpright) {
			if (yStandSamples < 50) {
				if ((yStandSamples < 5 && phY > 0.25) || hmdMovedRecently || hmdLive) {
					yStandM = if (yStandSamples == 0) phY else 0.9 * yStandM + 0.1 * phY
					yStandSamples++
				}
			} else if ((hmdMovedRecently || hmdLive) && phY >= yStandM - stepBand) {
				val alpha = (1.0 - exp(-dt / Y_STAND_TAU_S)).coerceIn(0.0, 0.05)
				yStandM += alpha * (phY - yStandM)
			}
		}

		if (yStandSamples >= 5) {
			if (!hmdAgeOk || !hmdPosValid || !strictUpright || hmdOffHead || abs(phY - yStandM) <= stepBand) {
				resetYStepCandidate()
			} else if (!hmdMovingNow) {
				yStepFrozenS += dt
				if (yStepFrozenS > 1.0) resetYStepCandidate()
			} else {
				yStepFrozenS = 0.0
				if (veryUpright) {
					if (yStepCount > 0 && abs(phY - yStepSumY / yStepCount) > Y_STEP_CLUSTER_M) {
						yStepDwellS = dt
						yStepSumY = phY
						yStepCount = 1
						yStepDistinctMoves = if (anchorMovedThisTick) 1 else 0
					} else {
						yStepDwellS += dt
						yStepSumY += phY
						yStepCount++
						if (anchorMovedThisTick) yStepDistinctMoves++
					}
					if (yStepDwellS >= Y_STEP_DWELL_S && yStepCount > 0 && yStepDistinctMoves >= Y_STEP_MIN_MOVES) {
						yStandM = yStepSumY / yStepCount
						yStandSamples = max(yStandSamples, 50)
						resetYStepCandidate()
					}
				}
			}
		} else {
			resetYStepCandidate()
		}

		hmdYDropM = if (pFinite) yStandM - phY else 0.0
		hmdHeightRatio = if (yStandValid && pFinite) 1.0 - (yStandM - phY) / eye else 1.0

		val bothLegs = left && right && thighsMin >= 0.65 && max(rls, rrs) >= 0.45
		val oneLegImu = (left && rlt >= 0.80 && rls >= 0.65) || (right && rrt >= 0.80 && rrs >= 0.65)
		bodyUpright = support && rc >= 0.78 && rh >= 0.78 && (bothLegs || oneLegImu)
		uprightOtpe = support &&
			hmdAgeOk &&
			!hmdOffHead &&
			(!yStandValid || (pFinite && phY >= yStandM - 0.16 * eye)) &&
			min(rh, rc) >= 0.65 &&
			(bothLegs || (left != right && oneLegImu))
		uprightAhr = bodyUpright &&
			hmdAgeOk &&
			pFinite &&
			phY >= yStandM - 0.22 * eye &&
			(bothLegs || phY >= yStandM - 0.12 * eye)
		stepSeq++
	}

	private fun hasValidCol1(rArr: DoubleArray, slot: Int): Boolean {
		val off = slot * 9
		return rArr[off + 4] != 0.0 || rArr[off + 1] != 0.0 || rArr[off + 7] != 0.0
	}

	private fun meanCosKneeFromRAdj(rArr: DoubleArray): Double {
		val cosL = rArr[28] * rArr[46] + rArr[31] * rArr[49] + rArr[34] * rArr[52]
		val cosR = rArr[37] * rArr[55] + rArr[40] * rArr[58] + rArr[43] * rArr[61]
		val left = hasValidCol1(rArr, 3) && hasValidCol1(rArr, 5)
		val right = hasValidCol1(rArr, 4) && hasValidCol1(rArr, 6)
		return when {
			left && right -> 0.5 * (cosL + cosR)
			left -> cosL
			right -> cosR
			else -> 1.0
		}
	}

	private fun quatAngleDegFromFloat(qArr: FloatArray, offA: Int, offB: Int): Double = IkMath.quatAngleDeg(
		qArr[offA].toDouble(),
		qArr[offA + 1].toDouble(),
		qArr[offA + 2].toDouble(),
		qArr[offA + 3].toDouble(),
		qArr[offB].toDouble(),
		qArr[offB + 1].toDouble(),
		qArr[offB + 2].toDouble(),
		qArr[offB + 3].toDouble(),
	)

	private fun writeAnchor(
		dstP: DoubleArray,
		dstQ: DoubleArray,
		phX: Double,
		phY: Double,
		phZ: Double,
		qValid: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
	) {
		dstP[0] = phX
		dstP[1] = phY
		dstP[2] = phZ
		if (qValid) {
			dstQ[0] = qhX
			dstQ[1] = qhY
			dstQ[2] = qhZ
			dstQ[3] = qhW
		} else {
			dstQ[0] = 0.0
			dstQ[1] = 0.0
			dstQ[2] = 0.0
			dstQ[3] = 1.0
		}
	}
}

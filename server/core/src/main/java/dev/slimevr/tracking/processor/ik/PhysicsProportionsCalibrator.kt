package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Physics-based Body Proportions Detector & Better AutoBone Solver (Phase 4 Track 1).
 *
 * 1. Detects whether active `vrconfig.yml` `skeleton.offsets` are:
 *    - `RAW_DEFAULT`: identical to SlimeVR stock defaults (< 0.3 cm max diff)
 *    - `HEIGHT_SCALED_ONLY`: uniform Drillis-Contini height scaling only (< 0.8 cm residual)
 *    - `CALIBRATED`: genuinely individualized body proportions (auto-suppresses calibration prompt!)
 * 2. Server-side Better AutoBone capture buffer (25 Hz, up to 3 min) + pure-Kotlin damped
 *    Gauss-Newton Huber-IRLS solver (head-turns -> headShift/neckLength + floor-closed
 *    squats/bends -> upperChest/chest/waist/upperLeg/lowerLeg/hipsWidth) + 1-click Apply
 *    via `humanPoseManager.setOffset(...)`.
 */
class PhysicsProportionsCalibrator {

	enum class ProportionsStatus {
		RAW_DEFAULT,
		HEIGHT_SCALED_ONLY,
		CALIBRATED,
	}

	enum class CaptureState {
		IDLE,
		CAPTURING,
		SOLVED,
		ERROR,
	}

	data class DetectorResult(
		val status: ProportionsStatus,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
	)

	data class OffsetDiff(
		val key: String,
		val oldCm: Double,
		val proposedCm: Double,
		val deltaCm: Double,
	)

	data class CalibrationProposal(
		val ok: Boolean,
		val message: String,
		val hmdHeightCm: Double,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val diffs: List<OffsetDiff>,
		val proposedMeters: Map<SkeletonConfigOffsets, Float>,
	)

	data class CalibratorSnapshot(
		val status: String,
		val captureState: String,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
		val elapsedSec: Double,
		val frameCount: Int,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val readyToSolve: Boolean,
		val proposal: CalibrationProposal?,
		val errorMessage: String?,
	)

	private class SampleFrame(
		val tS: Double,
		val phX: Double,
		val phY: Double,
		val phZ: Double,
		val rH: DoubleArray, // 9
		val rHip: DoubleArray, // 9
		val rWaist: DoubleArray, // 9
		val rChest: DoubleArray, // 9
		val rLTh: DoubleArray, // 9
		val rRTh: DoubleArray, // 9
		val rLSh: DoubleArray, // 9
		val rRSh: DoubleArray, // 9
	)

	companion object {
		const val DEFAULT_HEIGHT_M = 1.58 // 0.10 + 0.16 + 0.16 + 0.20 + 0.04 + 0.42 + 0.50
		const val MAX_FRAMES = 4500 // 3 min @ 25 Hz
		const val SAMPLE_INTERVAL_NS = 40_000_000L // 25 Hz
		private const val RAD_TO_DEG = 180.0 / PI

		private val SCALABLE_KEYS = arrayOf(
			SkeletonConfigOffsets.NECK,
			SkeletonConfigOffsets.UPPER_CHEST,
			SkeletonConfigOffsets.CHEST,
			SkeletonConfigOffsets.WAIST,
			SkeletonConfigOffsets.HIP,
			SkeletonConfigOffsets.UPPER_LEG,
			SkeletonConfigOffsets.LOWER_LEG,
			SkeletonConfigOffsets.UPPER_ARM,
			SkeletonConfigOffsets.LOWER_ARM,
		)

		private val FIXED_KEYS = arrayOf(
			SkeletonConfigOffsets.HEAD,
			SkeletonConfigOffsets.HIPS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE,
		)

		fun detectStatus(hpm: HumanPoseManager): DetectorResult {
			val heightM = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}
			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		fun detectStatusFromMap(offsets: Map<SkeletonConfigOffsets, Double>): DetectorResult {
			fun get(k: SkeletonConfigOffsets): Double = offsets[k] ?: k.defaultValue.toDouble()
			val heightM = get(SkeletonConfigOffsets.NECK) +
				get(SkeletonConfigOffsets.UPPER_CHEST) +
				get(SkeletonConfigOffsets.CHEST) +
				get(SkeletonConfigOffsets.WAIST) +
				get(SkeletonConfigOffsets.HIP) +
				get(SkeletonConfigOffsets.UPPER_LEG) +
				get(SkeletonConfigOffsets.LOWER_LEG)
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}

			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		private fun quatToMat9(q: Quaternion): DoubleArray {
			val out = DoubleArray(9)
			OnlineStrapSelfID.quatToRowMajor3x3(q, out, 0)
			return out
		}

		private fun angSpeedDeg(rPrev: DoubleArray, rCur: DoubleArray, dt: Double): Double {
			// tr(rPrev^T * rCur)
			var tr = 0.0
			for (c in 0 until 3) {
				tr += rPrev[0 + c] * rCur[0 + c] + rPrev[3 + c] * rCur[3 + c] + rPrev[6 + c] * rCur[6 + c]
			}
			val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(cosA) * RAD_TO_DEG / max(dt, 1e-3)
		}
	}

	private val frames = ArrayList<SampleFrame>(1024)

	@Volatile
	var captureState: CaptureState = CaptureState.IDLE
		private set

	@Volatile
	var lastProposal: CalibrationProposal? = null
		private set

	@Volatile
	var lastError: String? = null
		private set

	private var startNs: Long = 0L
	private var lastSampleNs: Long = 0L
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0

	@Synchronized
	fun startCapture() {
		frames.clear()
		lastProposal = null
		lastError = null
		startNs = 0L
		lastSampleNs = 0L
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		captureState = CaptureState.CAPTURING
	}

	@Synchronized
	fun cancelCapture() {
		frames.clear()
		captureState = CaptureState.IDLE
		lastError = null
	}

	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != CaptureState.CAPTURING) return
		if (frames.size >= MAX_FRAMES) return
		if (lastSampleNs != 0L && (nowNs - lastSampleNs) < SAMPLE_INTERVAL_NS) return

		val head = skeleton.headTracker ?: return
		if (!head.hasPosition || !head.hasRotation) return
		val hip = skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = skeleton.waistTracker ?: hip
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return

		if (startNs == 0L) startNs = nowNs
		lastSampleNs = nowNs
		val tS = (nowNs - startNs) * 1e-9
		val ph = head.position
		val f = SampleFrame(
			tS = tS,
			phX = ph.x.toDouble(),
			phY = ph.y.toDouble(),
			phZ = ph.z.toDouble(),
			rH = quatToMat9(head.getRotation()),
			rHip = quatToMat9(hip.getRotation()),
			rWaist = quatToMat9(waist.getRotation()),
			rChest = quatToMat9(chest.getRotation()),
			rLTh = quatToMat9(lTh.getRotation()),
			rRTh = quatToMat9(rTh.getRotation()),
			rLSh = quatToMat9(lSh.getRotation()),
			rRSh = quatToMat9(rSh.getRotation()),
		)
		if (frames.isNotEmpty()) {
			val prev = frames[frames.size - 1]
			val dt = max(f.tS - prev.tS, 1e-3)
			val wh = angSpeedDeg(prev.rH, f.rH, dt)
			val wc = angSpeedDeg(prev.rChest, f.rChest, dt)
			val whip = angSpeedDeg(prev.rHip, f.rHip, dt)
			val upright = (f.rChest[4] > 0.92 && f.rLTh[4] > 0.92 && f.rRTh[4] > 0.92)
			if (upright && wh > 25.0 && wc < 15.0 && whip < 12.0) {
				liveHeadTurnFrames++
			}
			val bentOrSquat = (f.rChest[4] < 0.94 || f.rLTh[4] < 0.94 || f.rRTh[4] < 0.94) &&
				(f.rHip[4] > 0.15 && f.rLSh[4] > 0.45 && f.rRSh[4] > 0.45)
			if (bentOrSquat) {
				liveSquatBendFrames++
			}
		}
		frames.add(f)
	}

	/**
	 * Direct frame injection for deterministic JUnit tests.
	 */
	@Synchronized
	fun addDirectSample(
		tS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qHip: Quaternion,
		qWaist: Quaternion,
		qChest: Quaternion,
		qLTh: Quaternion,
		qRTh: Quaternion,
		qLSh: Quaternion,
		qRSh: Quaternion,
	) {
		if (captureState != CaptureState.CAPTURING) captureState = CaptureState.CAPTURING
		val f = SampleFrame(
			tS, phX, phY, phZ,
			quatToMat9(qH), quatToMat9(qHip), quatToMat9(qWaist), quatToMat9(qChest),
			quatToMat9(qLTh), quatToMat9(qRTh), quatToMat9(qLSh), quatToMat9(qRSh),
		)
		if (frames.isNotEmpty()) {
			val prev = frames[frames.size - 1]
			val dt = max(f.tS - prev.tS, 1e-3)
			val wh = angSpeedDeg(prev.rH, f.rH, dt)
			val wc = angSpeedDeg(prev.rChest, f.rChest, dt)
			val whip = angSpeedDeg(prev.rHip, f.rHip, dt)
			if (f.rChest[4] > 0.92 && f.rLTh[4] > 0.92 && f.rRTh[4] > 0.92 && wh > 25.0 && wc < 15.0 && whip < 12.0) {
				liveHeadTurnFrames++
			}
			if ((f.rChest[4] < 0.94 || f.rLTh[4] < 0.94 || f.rRTh[4] < 0.94) && f.rHip[4] > 0.15 && f.rLSh[4] > 0.45 && f.rRSh[4] > 0.45) {
				liveSquatBendFrames++
			}
		}
		frames.add(f)
	}

	@Synchronized
	fun stopAndSolve(hpm: HumanPoseManager, yFloorM: Double = 0.0): CalibrationProposal {
		if (frames.size < 60) {
			captureState = CaptureState.ERROR
			lastError = "Not enough frames captured (${frames.size}). Record at least 5 seconds of standing, head turns, and squats/bends."
			return CalibrationProposal(false, lastError!!, 0.0, 0.0, 0.0, liveHeadTurnFrames, liveSquatBendFrames, emptyList(), emptyMap())
		}

		val curHeadShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val curNeck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		val curUch = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
		val curCh = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val curWaist = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val curHip = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val curUleg = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val curLleg = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val curHipsW = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()

		// 1. Estimate standing HMD height above floor
		val upYs = ArrayList<Double>()
		for (f in frames) {
			if (f.rChest[4] > 0.96 && f.rHip[4] > 0.96 && f.rLTh[4] > 0.96 && f.rRTh[4] > 0.96 && f.rLSh[4] > 0.96 && f.rRSh[4] > 0.96) {
				upYs.add(f.phY - yFloorM)
			}
		}
		if (upYs.size < 10) {
			for (f in frames) {
				if (f.rChest[4] > 0.92 && f.rLTh[4] > 0.92 && f.rRTh[4] > 0.92) {
					upYs.add(f.phY - yFloorM)
				}
			}
		}
		val hmdHeightM = if (upYs.isNotEmpty()) {
			upYs.sort()
			upYs[upYs.size / 2]
		} else {
			curNeck + curUch + curCh + curWaist + curHip + curUleg + curLleg
		}

		// 2. Solve Head/Neck from head-turn frames (IRLS 2-param [neckLength, headShift])
		val (solvedNeck, solvedHeadShift, nHeadUsed) = solveHeadNeck(curNeck, curHeadShift, curUch + curCh + curWaist + curHip)

		// 3. Detect contiguous planted-foot stance bouts (handles walking between squats cleanly!)
		val curParams = doubleArrayOf(curUch + curCh, curWaist, curUleg, curHipsW)
		val plantedSegments = detectPlantedStanceSegments(
			refParams = curParams,
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			hipLength = curHip,
			hmdHeightM = hmdHeightM,
			yFloorM = yFloorM,
		)
		var totalPlantedFrames = 0
		for (seg in plantedSegments) {
			totalPlantedFrames += (seg.endIdx - seg.startIdx)
		}
		if (plantedSegments.isEmpty() || totalPlantedFrames < 40) {
			captureState = CaptureState.ERROR
			lastError = "Not enough planted lower-body stance frames ($totalPlantedFrames < 40). Keep feet planted while squatting/bending."
			return CalibrationProposal(
				ok = false,
				message = lastError!!,
				hmdHeightCm = hmdHeightM * 100.0,
				footSlideOldCm = 0.0,
				footSlideNewCm = 0.0,
				headTurnFrames = nHeadUsed,
				squatBendFrames = liveSquatBendFrames,
				diffs = emptyList(),
				proposedMeters = emptyMap(),
			)
		}

		// 4. Solve Lower Body & Spine via damped Gauss-Newton Huber-IRLS with per-bout demeaning & exact floor closure
		val footSlideOld = evalFootSlideRmsCm(curParams, plantedSegments, solvedNeck, solvedHeadShift, curHip, hmdHeightM)

		val solvedParams = solveLowerBodyIrls(
			initParams = curParams.copyOf(),
			segments = plantedSegments,
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			hipLength = curHip,
			hmdHeightM = hmdHeightM,
			yFloorM = yFloorM,
		)
		val footSlideNew = evalFootSlideRmsCm(solvedParams, plantedSegments, solvedNeck, solvedHeadShift, curHip, hmdHeightM)

		val lChTot = solvedParams[0]
		val lWa = solvedParams[1]
		val lTh = solvedParams[2]
		val wHip = solvedParams[3]
		val lSn = (hmdHeightM - solvedNeck - (lChTot + lWa + curHip) - lTh).coerceIn(0.30, 0.62)

		// Preserve user's existing UPPER_CHEST / CHEST split ratio instead of forcing 50/50
		val curChTot = curUch + curCh
		val uchFrac = if (curChTot > 1e-4) (curUch / curChTot).coerceIn(0.2, 0.8) else 0.5
		val newUch = uchFrac * lChTot
		val newCh = (1.0 - uchFrac) * lChTot

		val proposedMap = LinkedHashMap<SkeletonConfigOffsets, Float>()
		proposedMap[SkeletonConfigOffsets.HEAD] = solvedHeadShift.toFloat()
		proposedMap[SkeletonConfigOffsets.NECK] = solvedNeck.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_CHEST] = newUch.toFloat()
		proposedMap[SkeletonConfigOffsets.CHEST] = newCh.toFloat()
		proposedMap[SkeletonConfigOffsets.WAIST] = lWa.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_LEG] = lTh.toFloat()
		proposedMap[SkeletonConfigOffsets.LOWER_LEG] = lSn.toFloat()
		proposedMap[SkeletonConfigOffsets.HIPS_WIDTH] = wHip.toFloat()

		val diffs = listOf(
			makeDiff("headShift", curHeadShift, solvedHeadShift),
			makeDiff("neckLength", curNeck, solvedNeck),
			makeDiff("upperChestLength", curUch, newUch),
			makeDiff("chestLength", curCh, newCh),
			makeDiff("waistLength", curWaist, lWa),
			makeDiff("upperLegLength", curUleg, lTh),
			makeDiff("lowerLegLength", curLleg, lSn),
			makeDiff("hipsWidth", curHipsW, wHip),
		)

		val prop = CalibrationProposal(
			ok = true,
			message = "Solved from ${frames.size} frames (headTurns=$nHeadUsed, squats/bends=$liveSquatBendFrames)",
			hmdHeightCm = hmdHeightM * 100.0,
			footSlideOldCm = footSlideOld,
			footSlideNewCm = footSlideNew,
			headTurnFrames = nHeadUsed,
			squatBendFrames = liveSquatBendFrames,
			diffs = diffs,
			proposedMeters = proposedMap,
		)
		lastProposal = prop
		captureState = CaptureState.SOLVED
		lastError = null
		frames.clear()
		return prop
	}

	@Synchronized
	fun applyLastProposal(hpm: HumanPoseManager): Boolean {
		val prop = lastProposal ?: return false
		if (!prop.ok || prop.proposedMeters.isEmpty()) return false
		for ((key, value) in prop.proposedMeters) {
			hpm.setOffset(key, value)
		}
		hpm.saveConfig()
		captureState = CaptureState.IDLE
		return true
	}

	@Synchronized
	fun snapshot(hpm: HumanPoseManager): CalibratorSnapshot {
		val det = detectStatus(hpm)
		val elapsed = if (frames.size >= 2) frames[frames.size - 1].tS - frames[0].tS else 0.0
		val ready = captureState == CaptureState.CAPTURING &&
			frames.size >= 150 &&
			(liveSquatBendFrames >= 25 || liveHeadTurnFrames >= 20)
		return CalibratorSnapshot(
			status = det.status.name,
			captureState = captureState.name,
			maxDiffRawCm = det.maxDiffRawCm,
			maxDiffScaledCm = det.maxDiffScaledCm,
			currentHeightCm = det.currentHeightCm,
			elapsedSec = elapsed,
			frameCount = frames.size,
			headTurnFrames = liveHeadTurnFrames,
			squatBendFrames = liveSquatBendFrames,
			readyToSolve = ready,
			proposal = lastProposal,
			errorMessage = lastError,
		)
	}

	private fun makeDiff(key: String, oldM: Double, newM: Double): OffsetDiff = OffsetDiff(
		key = key,
		oldCm = oldM * 100.0,
		proposedCm = newM * 100.0,
		deltaCm = (newM - oldM) * 100.0,
	)

	private data class PlantedSegment(
		val side: Int,
		val startIdx: Int,
		val endIdx: Int, // exclusive
		val weight: Double,
	)

	private fun solveHeadNeck(defaultNeck: Double, defaultHeadShift: Double, lTorsoEst: Double): Triple<Double, Double, Int> {
		val nF = frames.size
		if (nF < 25) return Triple(defaultNeck, defaultHeadShift, 0)

		val upright = BooleanArray(nF)
		val wH = DoubleArray(nF)
		val wC = DoubleArray(nF)
		val wHip = DoubleArray(nF)
		val matchedIdx = ArrayList<Int>()
		for (i in 1 until nF) {
			val prev = frames[i - 1]
			val cur = frames[i]
			val dt = max(cur.tS - prev.tS, 1e-3)
			wH[i] = angSpeedDeg(prev.rH, cur.rH, dt)
			wC[i] = angSpeedDeg(prev.rChest, cur.rChest, dt)
			wHip[i] = angSpeedDeg(prev.rHip, cur.rHip, dt)
			val up = cur.rChest[4] > 0.92 && cur.rLTh[4] > 0.92 && cur.rRTh[4] > 0.92
			upright[i] = up
			if (up && wH[i] > 25.0 && wC[i] < 15.0 && wHip[i] < 12.0) {
				matchedIdx.add(i)
			}
		}
		if (matchedIdx.size < 20) {
			return Triple(defaultNeck, defaultHeadShift, matchedIdx.size)
		}

		// Segment into contiguous stationary-chest head-turn bouts (gap <= 0.8 s, >= 20 frames each)
		val bouts = ArrayList<IntArray>()
		fun finalizeBout(cur: List<Int>) {
			if (cur.size < 20) return
			val expanded = ArrayList<Int>(cur.last() - cur.first() + 1)
			for (idx in cur.first()..cur.last()) {
				if (upright[idx] && wC[idx] < 20.0) {
					expanded.add(idx)
				}
			}
			if (expanded.size >= 20) {
				bouts.add(expanded.toIntArray())
			}
		}
		var curBout = ArrayList<Int>()
		curBout.add(matchedIdx[0])
		for (m in 1 until matchedIdx.size) {
			val k = matchedIdx[m]
			val prevK = curBout[curBout.size - 1]
			if (frames[k].tS - frames[prevK].tS <= 0.8) {
				curBout.add(k)
			} else {
				finalizeBout(curBout)
				curBout = ArrayList()
				curBout.add(k)
			}
		}
		finalizeBout(curBout)

		if (bouts.isEmpty()) {
			return Triple(defaultNeck, defaultHeadShift, matchedIdx.size)
		}

		var totalN = 0
		for (b in bouts) totalN += b.size

		// Demean R_h cols 1,2 and torso-compensated head position WITHIN EACH BOUT independently
		val dr1 = Array(totalN) { DoubleArray(3) }
		val dr2 = Array(totalN) { DoubleArray(3) }
		val dptc = Array(totalN) { DoubleArray(3) }
		var outIdx = 0
		for (b in bouts) {
			val nb = b.size
			val mR1 = DoubleArray(3)
			val mR2 = DoubleArray(3)
			val mP = DoubleArray(3)
			val br1 = Array(nb) { DoubleArray(3) }
			val br2 = Array(nb) { DoubleArray(3) }
			val bptc = Array(nb) { DoubleArray(3) }
			for (k in 0 until nb) {
				val f = frames[b[k]]
				for (a in 0 until 3) {
					val uTo = (0.57143 * f.rChest[a * 3 + 1] + 0.35714 * f.rWaist[a * 3 + 1] + 0.07143 * f.rHip[a * 3 + 1])
					val pVal = when (a) {
						0 -> f.phX
						1 -> f.phY
						else -> f.phZ
					} -
						lTorsoEst *
						uTo
					br1[k][a] = f.rH[a * 3 + 1]
					br2[k][a] = f.rH[a * 3 + 2]
					bptc[k][a] = pVal
					mR1[a] += br1[k][a]
					mR2[a] += br2[k][a]
					mP[a] += pVal
				}
			}
			for (a in 0 until 3) {
				mR1[a] /= nb
				mR2[a] /= nb
				mP[a] /= nb
			}
			for (k in 0 until nb) {
				for (a in 0 until 3) {
					dr1[outIdx][a] = br1[k][a] - mR1[a]
					dr2[outIdx][a] = br2[k][a] - mR2[a]
					dptc[outIdx][a] = bptc[k][a] - mP[a]
				}
				outIdx++
			}
		}

		// Huber-IRLS 2x2 solve for h = [-neckLength, +headShift]
		var h0 = -defaultNeck
		var h1 = defaultHeadShift
		val weights = DoubleArray(totalN * 3) { 1.0 }
		val fScale = 0.015
		for (it in 0 until 8) {
			var a00 = 1e-4
			var a01 = 0.0
			var a11 = 1e-4
			var b0 = 0.0
			var b1 = 0.0
			for (k in 0 until totalN) {
				for (a in 0 until 3) {
					val w = weights[k * 3 + a]
					val c0 = dr1[k][a]
					val c1 = dr2[k][a]
					val y = -dptc[k][a]
					a00 += w * c0 * c0
					a01 += w * c0 * c1
					a11 += w * c1 * c1
					b0 += w * c0 * y
					b1 += w * c1 * y
				}
			}
			val det = a00 * a11 - a01 * a01
			if (abs(det) < 1e-12) break
			h0 = ((a11 * b0 - a01 * b1) / det).coerceIn(-0.18, -0.03)
			h1 = ((-a01 * b0 + a00 * b1) / det).coerceIn(0.04, 0.20)
			for (k in 0 until totalN) {
				for (a in 0 until 3) {
					val res = dr1[k][a] * h0 + dr2[k][a] * h1 + dptc[k][a]
					val u = abs(res) / fScale
					weights[k * 3 + a] = 1.0 / sqrt(1.0 + u * u)
				}
			}
		}
		return Triple(-h0, h1, totalN)
	}

	/**
	 * Segments capture into contiguous planted-foot stance bouts (`v_foot < 0.25 m/s`,
	 * `|y_foot - y_floor| < 0.12 m`, contiguous `>= 0.8 s`), matching `eval_slimevr_calib_20261123.py` (`calib25`).
	 * Falls back to velocity-only contiguous bouts if `yFloorM` is uncalibrated.
	 */
	private fun detectPlantedStanceSegments(
		refParams: DoubleArray,
		neckLength: Double,
		headShift: Double,
		hipLength: Double,
		hmdHeightM: Double,
		yFloorM: Double,
	): List<PlantedSegment> {
		val n = frames.size
		if (n < 10) return emptyList()

		val dts = DoubleArray(n - 1) { i -> max(1e-3, frames[i + 1].tS - frames[i].tS) }
		dts.sort()
		val dtMed = dts[dts.size / 2].coerceIn(0.01, 0.20)
		val step = max(1, (0.20 / dtMed + 0.5).toInt())
		val minRunFrames = max(5, (0.8 / dtMed + 0.5).toInt())

		val lCh = refParams[0]
		val lWa = refParams[1]
		val lTh = refParams[2]
		val wHip = refParams[3]
		val lSn = (hmdHeightM - neckLength - (lCh + lWa + hipLength) - lTh).coerceIn(0.30, 0.62)

		fun extractSegments(enforceFloorBand: Boolean): List<PlantedSegment> {
			val segs = ArrayList<PlantedSegment>()
			for (side in 0..1) {
				val sgn = if (side == 0) -0.5 else +0.5
				val pf = Array(n) { i ->
					footPos(frames[i], side, sgn, neckLength, headShift, lCh, lWa, hipLength, lTh, lSn, wHip)
				}
				val vel = DoubleArray(n)
				if (n > step) {
					for (i in step until n) {
						val dtWin = max(frames[i].tS - frames[i - step].tS, 1e-3)
						val dx = pf[i][0] - pf[i - step][0]
						val dy = pf[i][1] - pf[i - step][1]
						val dz = pf[i][2] - pf[i - step][2]
						vel[i] = sqrt(dx * dx + dy * dy + dz * dz) / dtWin
					}
					for (i in 0 until step) vel[i] = vel[step]
				}
				val mask = BooleanArray(n) { i ->
					val f = frames[i]
					val shUp = if (side == 0) f.rLSh[4] else f.rRSh[4]
					val yRel = pf[i][1] - yFloorM
					val floorOk = !enforceFloorBand || (yRel < 0.12 && yRel > -0.10)
					(f.rHip[4] > 0.15) && (shUp > 0.45) && (vel[i] < 0.25) && floorOk
				}
				var i = 0
				while (i < n) {
					if (!mask[i]) {
						i++
						continue
					}
					val a = i
					i++
					while (i < n && mask[i] && (frames[i].tS - frames[i - 1].tS) <= 0.30) {
						i++
					}
					val b = i
					val durS = frames[b - 1].tS - frames[a].tS
					if ((b - a) >= minRunFrames || ((b - a) >= 5 && durS >= 0.75)) {
						var nDyn = 0
						for (k in a until b) {
							val f = frames[k]
							val rTh = if (side == 0) f.rLTh else f.rRTh
							if (f.rChest[4] < 0.96 || rTh[4] < 0.96) nDyn++
						}
						val dynFrac = nDyn.toDouble() / (b - a)
						val wSeg = if (dynFrac > 0.15) 2.0 else 1.0
						segs.add(PlantedSegment(side, a, b, wSeg))
					}
				}
			}
			return segs
		}

		val primary = extractSegments(enforceFloorBand = true)
		if (primary.isNotEmpty()) return primary
		return extractSegments(enforceFloorBand = false)
	}

	private fun evalFootSlideRmsCm(
		params: DoubleArray,
		segments: List<PlantedSegment>,
		neckLength: Double,
		headShift: Double,
		hipLength: Double,
		hmdHeightM: Double,
	): Double {
		val lCh = params[0]
		val lWa = params[1]
		val lTh = params[2]
		val wHip = params[3]
		val lSn = (hmdHeightM - neckLength - (lCh + lWa + hipLength) - lTh).coerceIn(0.30, 0.62)
		var sumSq = 0.0
		var cnt = 0
		for (seg in segments) {
			val m = seg.endIdx - seg.startIdx
			if (m < 5) continue
			val sgn = if (seg.side == 0) -0.5 else +0.5
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			val pts = Array(m) { idx ->
				val p = footPos(frames[seg.startIdx + idx], seg.side, sgn, neckLength, headShift, lCh, lWa, hipLength, lTh, lSn, wHip)
				mx += p[0]
				my += p[1]
				mz += p[2]
				p
			}
			mx /= m
			my /= m
			mz /= m
			for (idx in 0 until m) {
				val dx = (pts[idx][0] - mx) * 100.0
				val dy = (pts[idx][1] - my) * 100.0
				val dz = (pts[idx][2] - mz) * 100.0
				sumSq += dx * dx + dy * dy + dz * dz
				cnt++
			}
		}
		return if (cnt > 0) sqrt(sumSq / cnt) else 0.0
	}

	private fun footPos(
		f: SampleFrame,
		side: Int,
		sgn: Double,
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHi: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
	): DoubleArray {
		val rTh = if (side == 0) f.rLTh else f.rRTh
		val rSh = if (side == 0) f.rLSh else f.rRSh
		val out = DoubleArray(3)
		for (a in 0 until 3) {
			val pH = when (a) {
				0 -> f.phX
				1 -> f.phY
				else -> f.phZ
			}
			val pNeck = pH + f.rH[a * 3 + 2] * headShift - f.rH[a * 3 + 1] * neckLength
			out[a] = pNeck -
				lCh *
				f.rChest[a * 3 + 1] -
				lWa *
				f.rWaist[a * 3 + 1] -
				lHi *
				f.rHip[a * 3 + 1] +
				wHip *
				sgn *
				f.rHip[a * 3 + 0] -
				lTh *
				rTh[a * 3 + 1] -
				lSn *
				rSh[a * 3 + 1]
		}
		return out
	}

	/**
	 * Pure-Kotlin bounded damped Gauss-Newton Huber-IRLS solver for `[L_ch_tot, L_wa, L_th, w_hip]`
	 * with per-bout demeaning and exact standing height closure
	 * `L_sn = hmdHeightM - neckLength - L_ch_tot - L_wa - L_hi - L_th`.
	 */
	private fun solveLowerBodyIrls(
		initParams: DoubleArray,
		segments: List<PlantedSegment>,
		neckLength: Double,
		headShift: Double,
		hipLength: Double,
		hmdHeightM: Double,
		yFloorM: Double,
	): DoubleArray {
		val lb = doubleArrayOf(0.22, 0.12, 0.32, 0.16)
		val ub = doubleArrayOf(0.48, 0.32, 0.54, 0.34)
		val x = DoubleArray(4) { i -> initParams[i].coerceIn(lb[i], ub[i]) }
		val xPrior = x.copyOf()

		var totalPlanted = 0
		for (seg in segments) totalPlanted += (seg.endIdx - seg.startIdx)
		if (totalPlanted < 20) return x

		val fScale = 2.0 // cm
		val jtJ = DoubleArray(16)
		val jtR = DoubleArray(4)
		val jRow = DoubleArray(4)
		val delta = DoubleArray(4)

		for (iter in 0 until 15) {
			val lCh = x[0]
			val lWa = x[1]
			val lTh = x[2]
			val wHip = x[3]
			val lSn = hmdHeightM - neckLength - (lCh + lWa + hipLength) - lTh
			if (lSn < 0.30 || lSn > 0.62) break

			jtJ.fill(0.0)
			jtR.fill(0.0)
			// Weak dimensionally-consistent Tikhonov prior toward current offsets (prevents singular step if no squats)
			val priorHess = 250.0 // corresponds to 0.025-frame cm^2/m^2 soft anchor
			for (p in 0 until 4) {
				jtJ[p * 4 + p] += priorHess
				jtR[p] += priorHess * (x[p] - xPrior[p])
			}

			for (seg in segments) {
				val m = seg.endIdx - seg.startIdx
				if (m < 5) continue
				val side = seg.side
				val sgn = if (side == 0) -0.5 else +0.5
				val wSeg = seg.weight

				// Mean foot position and mean Jacobian WITHIN THIS PLANTED STANCE BOUT ONLY
				val meanP = DoubleArray(3)
				val meanJ = Array(3) { DoubleArray(4) }
				for (idx in seg.startIdx until seg.endIdx) {
					val f = frames[idx]
					val rTh = if (side == 0) f.rLTh else f.rRTh
					val rSh = if (side == 0) f.rLSh else f.rRSh
					val p = footPos(f, side, sgn, neckLength, headShift, lCh, lWa, hipLength, lTh, lSn, wHip)
					for (a in 0 until 3) {
						meanP[a] += p[a]
						meanJ[a][0] += (-f.rChest[a * 3 + 1] + rSh[a * 3 + 1])
						meanJ[a][1] += (-f.rWaist[a * 3 + 1] + rSh[a * 3 + 1])
						meanJ[a][2] += (-rTh[a * 3 + 1] + rSh[a * 3 + 1])
						meanJ[a][3] += (sgn * f.rHip[a * 3 + 0])
					}
				}
				for (a in 0 until 3) {
					meanP[a] /= m
					for (k in 0 until 4) meanJ[a][k] /= m
				}

				for (idx in seg.startIdx until seg.endIdx) {
					val f = frames[idx]
					val rTh = if (side == 0) f.rLTh else f.rRTh
					val rSh = if (side == 0) f.rLSh else f.rRSh
					val p = footPos(f, side, sgn, neckLength, headShift, lCh, lWa, hipLength, lTh, lSn, wHip)

					// 3D no-slip residuals within this bout (cm)
					for (a in 0 until 3) {
						val resCm = (p[a] - meanP[a]) * 100.0 * wSeg
						val wHub = 1.0 / sqrt(1.0 + (resCm / fScale) * (resCm / fScale))
						jRow[0] = ((-f.rChest[a * 3 + 1] + rSh[a * 3 + 1]) - meanJ[a][0]) * 100.0 * wSeg
						jRow[1] = ((-f.rWaist[a * 3 + 1] + rSh[a * 3 + 1]) - meanJ[a][1]) * 100.0 * wSeg
						jRow[2] = ((-rTh[a * 3 + 1] + rSh[a * 3 + 1]) - meanJ[a][2]) * 100.0 * wSeg
						jRow[3] = ((sgn * f.rHip[a * 3 + 0]) - meanJ[a][3]) * 100.0 * wSeg
						accumNormal4(jtJ, jtR, jRow, resCm, wHub)
					}
					// Floor height constancy y == yFloorM (cm)
					val resYCm = (p[1] - yFloorM) * 100.0 * wSeg
					val wHubY = 1.0 / sqrt(1.0 + (resYCm / fScale) * (resYCm / fScale))
					jRow[0] = (-f.rChest[4] + rSh[4]) * 100.0 * wSeg
					jRow[1] = (-f.rWaist[4] + rSh[4]) * 100.0 * wSeg
					jRow[2] = (-rTh[4] + rSh[4]) * 100.0 * wSeg
					jRow[3] = (sgn * f.rHip[3]) * 100.0 * wSeg
					accumNormal4(jtJ, jtR, jRow, resYCm, wHubY)
				}
			}

			// Levenberg-Marquardt damping
			for (p in 0 until 4) jtJ[p * 4 + p] += 10.0
			if (!solve4x4(jtJ, jtR, delta)) break
			var maxStep = 0.0
			for (p in 0 until 4) {
				val stepM = (-delta[p]).coerceIn(-0.04, 0.04)
				val nx = (x[p] + stepM).coerceIn(lb[p], ub[p])
				maxStep = max(maxStep, abs(nx - x[p]))
				x[p] = nx
			}
			// Keep L_sn within [0.30, 0.62]
			val newSn = hmdHeightM - neckLength - (x[0] + x[1] + hipLength) - x[2]
			if (newSn < 0.30) {
				val deficit = 0.30 - newSn
				x[2] = max(lb[2], x[2] - deficit)
			} else if (newSn > 0.62) {
				val excess = newSn - 0.62
				x[2] = min(ub[2], x[2] + excess)
			}
			if (maxStep < 1e-4) break
		}
		return x
	}

	private fun accumNormal4(jtJ: DoubleArray, jtR: DoubleArray, j: DoubleArray, res: Double, w: Double) {
		for (r in 0 until 4) {
			val wjr = w * j[r]
			jtR[r] += wjr * res
			for (c in r until 4) {
				val v = wjr * j[c]
				jtJ[r * 4 + c] += v
				if (c != r) jtJ[c * 4 + r] += v
			}
		}
	}

	private fun solve4x4(aIn: DoubleArray, bIn: DoubleArray, xOut: DoubleArray): Boolean {
		val mat = Array(4) { r -> DoubleArray(4) { c -> aIn[r * 4 + c] } }
		val sol = IkMath.solveLinearSystem(mat, bIn, DoubleArray(4) { Double.NaN })
		for (i in 0 until 4) {
			if (!sol[i].isFinite()) return false
			xOut[i] = sol[i]
		}
		return true
	}
}

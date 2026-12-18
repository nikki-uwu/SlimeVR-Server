package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import java.util.concurrent.CancellationException
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

internal const val LR_SIDE_MIN_M = 0.06
internal const val LR_SIDE_MIN_SNR = 15.0

private val SPH_COS_24 = DoubleArray(24) { cos(-PI + 2.0 * PI * it / 24.0) }
private val SPH_SIN_24 = DoubleArray(24) { sin(-PI + 2.0 * PI * it / 24.0) }
private val EMPTY_DOUBLE_ARRAY = DoubleArray(0)

// -----------------------------------------------------------------------
// Stage 1A: Floor-Invariant Stand Anchor t_0 + Optional StandLock Passthrough
// -----------------------------------------------------------------------

/** Stage 1A stand-anchor scratch (~1.3 MiB at 300 s @ 40 Hz, max array 94.08 KiB < 512 KiB). */
internal class StandAnchorScratch(val n: Int) {
	val hy = DoubleArray(n)
	val hmdVxz = DoubleArray(n)
	val wBody = DoubleArray(n)
	val wArm = DoubleArray(n)
	val hmdTilt = DoubleArray(n)
	val wSm = DoubleArray(n)
	val wArmSm = DoubleArray(n)
	val vSm = DoubleArray(n)
	val ySm = DoubleArray(n)
	val tiltSm = DoubleArray(n)
	val hmdWSm = DoubleArray(n)
	val levelY = DoubleArray(n)
	val coreSc = DoubleArray(n)
	val supported = BooleanArray(n)
	val cumulative = DoubleArray(n + 1)
	val rTmp = DoubleArray(9)
	val sum9 = DoubleArray(9)
	val workMtM = DoubleArray(9)
	val workA = DoubleArray(9)
	val workV = DoubleArray(9)
	val workE = DoubleArray(3)
}

internal fun Solver.selectStandAnchor(
	proc: PreprocessedStream,
	standAnchor: StandAnchorInput? = null,
	work: RoleScratch,
	useAllSlotsForCore: Boolean = true,
): StandAnchorResult = selectStandAnchor(proc, standAnchor, work.standScratch, useAllSlotsForCore)

internal fun Solver.selectStandAnchor(
	proc: PreprocessedStream,
	standAnchor: StandAnchorInput? = null,
	work: StandAnchorScratch = StandAnchorScratch(proc.n),
	useAllSlotsForCore: Boolean = true,
): StandAnchorResult {
	val n = proc.n
	val hy = work.hy
	val hmdVxz = work.hmdVxz
	for (i in 0 until n) {
		hy[i] = proc.hmdPos[i * 3 + 1].toDouble()
		hmdVxz[i] = hypot(proc.hmdVel[i * 3].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
	}

	// Separate core body/leg slots (`0..6`, plus feet if present) from upper-arm slots (`7..8`)
	// unless blind scrambled mode (`useAllSlotsForCore`) requires treating all slots symmetrically.
	// Core slots own `wBody` and `supported` so 1-arm vs 2-arm topologies stay invariant (`A5_05`/`A5_06`),
	// while arm stillness breaks ties inside the quiet core+hands-down plateau.
	var nCoreSlots = 0
	var nArmSlots = 0
	for (k in proc.activeSlots) {
		if (k == SLOT_L_UA || k == SLOT_R_UA) nArmSlots++ else nCoreSlots++
	}
	val splitCoreArms = !useAllSlotsForCore && nCoreSlots > 0
	val reqCoreCount = if (splitCoreArms) nCoreSlots else proc.activeSlots.size

	val wBody = work.wBody
	val wArm = work.wArm
	val supported = work.supported
	for (i in 0 until n) {
		var s2Core = 0.0
		var cCore = 0
		var s2Arm = 0.0
		var cArm = 0
		for (k in proc.activeSlots) {
			if (proc.imuOk[k]?.get(i) == false) continue
			val wf = proc.wFilt[k]!!
			val wx = wf[i * 3].toDouble()
			val wy = wf[i * 3 + 1].toDouble()
			val wz = wf[i * 3 + 2].toDouble()
			val s2 = wx * wx + wy * wy + wz * wz
			if (splitCoreArms && (k == SLOT_L_UA || k == SLOT_R_UA)) {
				s2Arm += s2
				cArm++
			} else {
				s2Core += s2
				cCore++
			}
		}
		supported[i] = proc.hmdOk[i] && cCore == reqCoreCount
		wBody[i] = sqrt(s2Core / max(1, cCore).toDouble())
		wArm[i] = if (cArm > 0) {
			sqrt(s2Arm / cArm.toDouble())
		} else if (splitCoreArms && nArmSlots > 0) {
			1.0
		} else {
			0.0
		}
	}

	val win = max(3, (0.35 * proc.fs).roundToInt())
	val hmdTilt = work.hmdTilt
	val rTmp = work.rTmp
	for (i in 0 until n) {
		IkMath.quatToMat3F(proc.hmdQuat, i * 4, rTmp, 0)
		hmdTilt[i] = acos(rTmp[4].coerceIn(-1.0, 1.0))
	}
	rollingMeanSame(wBody, win, work.wSm, n, work.cumulative)
	val hasArmTieBreak = splitCoreArms && nArmSlots > 0
	if (hasArmTieBreak) {
		rollingMeanSame(wArm, win, work.wArmSm, n, work.cumulative)
	} else {
		work.wArmSm.fill(0.0)
	}
	rollingMeanSame(hmdVxz, win, work.vSm, n, work.cumulative)
	rollingMeanSame(hy, win, work.ySm, n, work.cumulative)
	rollingMeanSame(hmdTilt, win, work.tiltSm, n, work.cumulative)
	// Reuse levelY as temporary scratch for SO(3)-invariant HMD angular speed ||omega_hmd|| before yHigh fills it.
	val hmdWMag = work.levelY
	for (i in 0 until n) {
		val o = i * 3
		val wx = proc.hmdW[o].toDouble()
		val wy = proc.hmdW[o + 1].toDouble()
		val wz = proc.hmdW[o + 2].toDouble()
		hmdWMag[i] = if (proc.hmdOk[i] && wx.isFinite() && wy.isFinite() && wz.isFinite()) {
			sqrt(wx * wx + wy * wy + wz * wz)
		} else {
			0.0
		}
	}
	rollingMeanSame(hmdWMag, win, work.hmdWSm, n, work.cumulative)

	// Compute 95th-percentile standing height over level-head frames (tilt <= 18 deg) so looking up at the ceiling
	// during head-nod calibration cannot bias yHigh / StandLock upward by +3..+5 cm.
	val levelY = work.levelY
	var levelCnt = 0
	for (i in 0 until n) if (proc.hmdOk[i] && work.tiltSm[i] <= 0.314159265) levelY[levelCnt++] = work.ySm[i]
	if (levelCnt < 10) {
		levelCnt = 0
		for (i in 0 until n) if (proc.hmdOk[i]) levelY[levelCnt++] = work.ySm[i]
	}
	IkMath.sortInPlace(levelY, levelCnt)
	val yHigh = IkMath.percentileSorted(levelY, levelCnt, 95.0)
	val isLiveStandLock = standAnchor != null && !standAnchor.hasExplicitStandWindow
	val bestI0 = pickStandAnchorIndex(proc, work, yHigh, isLiveStandLock, max(4, win / 2), hasArmTieBreak)

	val hw = max(1, (0.15 * proc.fs).roundToInt())
	var lo = bestI0
	var hi = bestI0 + 1
	while (lo > 0 && bestI0 - lo < hw && supported[lo - 1]) lo--
	while (hi < n && hi - bestI0 <= hw && supported[hi]) hi++
	val cnt = max(1, hi - lo).toDouble()

	val rRaw0 = averageStandSlotRotations(proc, standAnchor, work, bestI0, lo, hi)
	val sum9 = work.sum9
	sum9.fill(0.0)
	var yMean = 0.0
	for (i in lo until hi) {
		IkMath.quatToMat3F(proc.hmdQuat, i * 4, rTmp, 0)
		for (c in 0 until 9) sum9[c] += rTmp[c]
		yMean += hy[i]
	}
	for (c in 0 until 9) sum9[c] /= cnt
	val rHmd0 = DoubleArray(9)
	IkMath.projectToSo3InPlace(sum9, 0, rHmd0, 0, work.workMtM, work.workA, work.workV, work.workE)

	val yStand = if (standAnchor != null && standAnchor.yStandM.isFinite() && standAnchor.yStandM > 0.3) standAnchor.yStandM else yMean / cnt
	val psiHmd0 = if (standAnchor != null && standAnchor.hmdYawStandRad.isFinite()) IkMath.wrapRad(standAnchor.hmdYawStandRad) else IkMath.hmdYawRadFromMat3(rHmd0, 0)
	return StandAnchorResult(
		i0 = bestI0,
		t0Sec = if (isLiveStandLock) proc.tSec[0] else proc.tSec[bestI0],
		yStandHmd = yStand,
		yHighP95 = yHigh,
		rHmd0 = rHmd0,
		psiHmd0 = psiHmd0,
		rRaw0 = rRaw0,
	)
}

private fun handDropSq(hyI: Double, cp: FloatArray, i: Int): Double {
	val drop = hyI - cp[i * 3 + 1].toDouble()
	if (drop >= 0.55) return 0.0
	val r = (0.55 - drop) / 0.18
	return r * r
}

private fun pickStandAnchorIndex(
	proc: PreprocessedStream,
	work: StandAnchorScratch,
	yHigh: Double,
	isLiveStandLock: Boolean,
	edge: Int,
	hasArmTieBreak: Boolean,
): Int {
	val n = proc.n
	val supported = work.supported
	val hy = work.hy
	val ySm = work.ySm
	val wSm = work.wSm
	val vSm = work.vSm
	val tiltSm = work.tiltSm
	val hmdWSm = work.hmdWSm
	val coreSc = work.coreSc
	val cpL = proc.ctrlPos[0]
	val cvL = proc.ctrlValid[0]
	val cpR = proc.ctrlPos[1]
	val cvR = proc.ctrlValid[1]
	var bestI0 = 0
	var bestCoreHand = Double.POSITIVE_INFINITY
	for (i in 0 until n) {
		if (!supported[i]) {
			coreSc[i] = Double.POSITIVE_INFINITY
			continue
		}
		val dyDown = max(0.0, yHigh - ySm[i])
		val tiltPen = tiltSm[i] / 0.18
		var sc = (dyDown / 0.05) * (dyDown / 0.05) + (wSm[i] / 0.12) * (wSm[i] / 0.12) + (vSm[i] / 0.12) * (vSm[i] / 0.12) + tiltPen * tiltPen
		// Uncapped symmetric hands-down penalty: 0.0 when hands hang down (>= 55 cm below HMD),
		// huge when hands are raised/overhead, and 1-arm/2-arm invariant via mean over active hands.
		// Paired with a C^1 bounded SO(3)-invariant active-head-turn penalty [0, 0.50] over
		// ||omega_hmd|| in [0.25, 0.70] rad/s (~14..40 deg/s): zero on calm standing micro-sway,
		// so calm forward-gaze frames beat active pure-yaw head turns without perturbing calm
		// anchors or overriding uprightness / hands-down / continuous-motion captures.
		if (!isLiveStandLock) {
			sc += 0.50 * PostureAndStandingState.smoothstep((hmdWSm[i] - 0.25) / 0.45)
			var sumR2 = 0.0
			var nHands = 0
			if (cpL != null && cvL[i]) {
				nHands++
				sumR2 += handDropSq(hy[i], cpL, i)
			}
			if (cpR != null && cvR[i]) {
				nHands++
				sumR2 += handDropSq(hy[i], cpR, i)
			}
			if (nHands > 0) sc += sumR2 / nHands.toDouble()
		}
		if (n > 2 * edge + 4 && (i < edge || i >= n - edge)) sc += 1e3
		coreSc[i] = sc
		if (sc < bestCoreHand) {
			bestCoreHand = sc
			bestI0 = i
		}
	}
	if (!hasArmTieBreak || !bestCoreHand.isFinite() || bestCoreHand > 2.0) return bestI0
	// Bounded arm-stillness tie-break strictly inside the quiet core+hands plateau.
	val plateauCap = bestCoreHand + 0.35
	val wArmSm = work.wArmSm
	var bestScore = Double.POSITIVE_INFINITY
	for (i in 0 until n) {
		val base = coreSc[i]
		if (base > plateauCap) continue
		val wa = wArmSm[i] / 0.12
		val armPen = min(0.25, 0.25 * wa * wa)
		val sc = base + armPen
		if (sc < bestScore) {
			bestScore = sc
			bestI0 = i
		}
	}
	return bestI0
}

private fun averageStandSlotRotations(
	proc: PreprocessedStream,
	standAnchor: StandAnchorInput?,
	work: StandAnchorScratch,
	bestI0: Int,
	lo: Int,
	hi: Int,
): Array<DoubleArray> {
	val n = proc.n
	val sum9 = work.sum9
	val rTmp = work.rTmp
	val rRaw0 = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
	for (k in proc.activeSlots) {
		val extQ = standAnchor?.qRawStand?.getOrNull(k)
		if (extQ != null && IkMath.isFiniteNonZeroQuat(extQ)) {
			IkMath.quatToMat3(extQ, rRaw0[k], 0)
			continue
		}
		sum9.fill(0.0)
		val qf = proc.qFilt[k]!!
		val okK = proc.imuOk[k]
		var validCnt = 0
		for (i in lo until hi) {
			if (okK != null && !okK[i]) continue
			IkMath.quatToMat3F(qf, i * 4, rTmp, 0)
			for (c in 0 until 9) sum9[c] += rTmp[c]
			validCnt++
		}
		if (validCnt > 0) {
			val inv = 1.0 / validCnt.toDouble()
			for (c in 0 until 9) sum9[c] *= inv
			IkMath.projectToSo3InPlace(sum9, 0, rRaw0[k], 0, work.workMtM, work.workA, work.workV, work.workE)
		} else {
			// Arm or foot slot had 0 valid frames in [lo, hi): fall back to nearest valid imuOk[k] frame.
			var nearest = -1
			if (okK != null) {
				var d = 1
				while (bestI0 - d >= 0 || bestI0 + d < n) {
					if (bestI0 - d >= 0 && okK[bestI0 - d]) {
						nearest = bestI0 - d
						break
					}
					if (bestI0 + d < n && okK[bestI0 + d]) {
						nearest = bestI0 + d
						break
					}
					d++
				}
			}
			IkMath.quatToMat3F(qf, (if (nearest >= 0) nearest else bestI0) * 4, rRaw0[k], 0)
		}
	}
	return rRaw0
}

// -----------------------------------------------------------------------
// Stage 1B: Centered Bayes-Factor Role Verification + Forearm Sphere
// -----------------------------------------------------------------------

internal fun Solver.activeTreeEdges(active: IntArray): List<Pair<Int, Int>> {
	val s = active.toSet()
	val edges = ArrayList<Pair<Int, Int>>(10)
	if (SLOT_CHEST in s && SLOT_WAIST in s) {
		edges.add(SLOT_CHEST to SLOT_WAIST)
		if (SLOT_HIP in s) edges.add(SLOT_WAIST to SLOT_HIP)
	} else if (SLOT_CHEST in s && SLOT_HIP in s) {
		edges.add(SLOT_CHEST to SLOT_HIP)
	}
	if (SLOT_HIP in s) {
		if (SLOT_L_TH in s) edges.add(SLOT_HIP to SLOT_L_TH)
		if (SLOT_R_TH in s) edges.add(SLOT_HIP to SLOT_R_TH)
	}
	if (SLOT_L_TH in s && SLOT_L_SH in s) edges.add(SLOT_L_TH to SLOT_L_SH)
	if (SLOT_R_TH in s && SLOT_R_SH in s) edges.add(SLOT_R_TH to SLOT_R_SH)
	if (SLOT_CHEST in s) {
		if (SLOT_L_UA in s) edges.add(SLOT_CHEST to SLOT_L_UA)
		if (SLOT_R_UA in s) edges.add(SLOT_CHEST to SLOT_R_UA)
	}
	if (SLOT_L_SH in s && SLOT_L_FOOT in s) edges.add(SLOT_L_SH to SLOT_L_FOOT)
	if (SLOT_R_SH in s && SLOT_R_FOOT in s) edges.add(SLOT_R_SH to SLOT_R_FOOT)
	return edges
}

private fun accumSymScatter(g: DoubleArray, x: Double, y: Double, z: Double) {
	g[0] += x * x
	g[1] += x * y
	g[2] += x * z
	g[4] += y * y
	g[5] += y * z
	g[8] += z * z
}

private fun crossNorm3(x: Double, y: Double, z: Double, jx: Double, jy: Double, jz: Double): Double {
	val cx = y * jz - z * jy
	val cy = z * jx - x * jz
	val cz = x * jy - y * jx
	return sqrt(cx * cx + cy * cy + cz * cz)
}

internal fun Solver.hingeAxisResidual(w1: FloatArray, w2: FloatArray, n: Int, valid1: BooleanArray, valid2: BooleanArray): Double = hingeAxisResidualInto(w1, w2, n, valid1, valid2, DoubleArray(9), DoubleArray(9), DoubleArray(3), DoubleArray(9), DoubleArray(9), DoubleArray(9))

private fun hingeAxisResidualInto(
	w1: FloatArray,
	w2: FloatArray,
	n: Int,
	valid1: BooleanArray,
	valid2: BooleanArray,
	g1: DoubleArray,
	g2: DoubleArray,
	eigs: DoubleArray,
	workA: DoubleArray,
	v1: DoubleArray,
	v2: DoubleArray,
): Double {
	g1.fill(0.0)
	g2.fill(0.0)
	var actCnt = 0
	for (i in 0 until n) {
		if (!valid1[i] || !valid2[i]) continue
		val o = i * 3
		val x1 = w1[o].toDouble()
		val y1 = w1[o + 1].toDouble()
		val z1 = w1[o + 2].toDouble()
		val x2 = w2[o].toDouble()
		val y2 = w2[o + 1].toDouble()
		val z2 = w2[o + 2].toDouble()
		if (sqrt(x1 * x1 + y1 * y1 + z1 * z1) + sqrt(x2 * x2 + y2 * y2 + z2 * z2) > 0.6) {
			actCnt++
			accumSymScatter(g1, x1, y1, z1)
			accumSymScatter(g2, x2, y2, z2)
		}
	}
	if (actCnt < 20) return 0.5
	g1[3] = g1[1]
	g1[6] = g1[2]
	g1[7] = g1[5]
	g2[3] = g2[1]
	g2[6] = g2[2]
	g2[7] = g2[5]
	if (!IkMath.cyclicJacobiSymmetric(3, g1, 0, eigs, workA, v1, ascending = false)) return 0.5
	if (!IkMath.cyclicJacobiSymmetric(3, g2, 0, eigs, workA, v2, ascending = false)) return 0.5
	var sumC1 = 0.0
	var sumC2 = 0.0
	var sumDiff2 = 0.0
	for (i in 0 until n) {
		if (!valid1[i] || !valid2[i]) continue
		val o = i * 3
		val x1 = w1[o].toDouble()
		val y1 = w1[o + 1].toDouble()
		val z1 = w1[o + 2].toDouble()
		val x2 = w2[o].toDouble()
		val y2 = w2[o + 1].toDouble()
		val z2 = w2[o + 2].toDouble()
		if (sqrt(x1 * x1 + y1 * y1 + z1 * z1) + sqrt(x2 * x2 + y2 * y2 + z2 * z2) <= 0.6) continue
		val c1 = crossNorm3(x1, y1, z1, v1[0], v1[3], v1[6])
		val c2 = crossNorm3(x2, y2, z2, v2[0], v2[3], v2[6])
		sumC1 += c1 * c1
		sumC2 += c2 * c2
		val d = c1 - c2
		sumDiff2 += d * d
	}
	val invCnt = 1.0 / actCnt.toDouble()
	return sqrt(sumDiff2 * invCnt) / (sqrt((sumC1 + sumC2) * invCnt) + 0.1)
}

/**
 * Filter both sides of a(t) + R''(t) u in the same passband. Differentiating a
 * smoothed angular velocity twice while smoothing translation just once biases width.
 * Process a single 3-column slice at a time and never span missing data.
 */
internal class JointMotion(n: Int) {
	private val scratch = ZpFilterScratch(n)
	private val raw = DoubleArray(n * 3)
	private val smooth = DoubleArray(n * 3)
	private val derivative = DoubleArray(n * 3)
	private val time = DoubleArray(n)
	private val r = DoubleArray(9)
	private val rt = DoubleArray(9)

	fun tracker(proc: PreprocessedStream, stand: StandAnchorResult, slot: Int, sel: IntArray, k: DoubleArray, a: DoubleArray, pacer: CooperativePacer?, fullK: FloatArray, fullA: FloatArray) {
		val q = proc.qFilt[slot]!!
		val acc = proc.aFilt[slot]!!
		val valid = proc.accelOk[slot]!!
		for (column in 0..3) {
			var next = 0
			// Width uses the full joint history, including runs with no selected
			// pair-fit samples. Overwrite every valid entry on every evaluation.
			var begin = 0
			while (begin < proc.n) {
				if (!valid[begin]) {
					begin++
					continue
				}
				var end = begin + 1
				while (end < proc.n && valid[end]) end++
				for (i in begin until end) {
					if (i and 255 == 0) checkCalculation(pacer)
					val off = (i - begin) * 3
					time[i - begin] = proc.tSec[i]
					if (column == 3) {
						for (j in 0..2) raw[off + j] = acc[3 * i + j].toDouble()
					} else {
						IkMath.quatToMat3F(q, i * 4, r, 0)
						IkMath.mat3MulTransB(r, 0, stand.rRaw0[slot], 0, rt, 0)
						for (j in 0..2) raw[off + j] = rt[3 * j + column]
					}
				}
				filter(end - begin, pacer)
				for (i in begin until end) {
					for (j in 0..2) {
						val source = (i - begin) * 3 + j
						if (column == 3) fullA[i * 3 + j] = smooth[source].toFloat() else fullK[i * 9 + j * 3 + column] = derivative[source].toFloat()
					}
				}
				while (next < sel.size && sel[next] < end) {
					val t = next++
					val source = (sel[t] - begin) * 3
					for (j in 0..2) {
						if (column == 3) a[3 * t + j] = smooth[source + j] else k[9 * t + 3 * j + column] = derivative[source + j]
					}
				}
				begin = end
			}
		}
	}

	fun neck(proc: PreprocessedStream, sel: IntArray, a: DoubleArray, pacer: CooperativePacer?) {
		val q = proc.hmdQuat
		var next = 0
		while (next < sel.size) {
			var begin = sel[next]
			while (begin > 0 && proc.hmdOk[begin - 1]) begin--
			var end = sel[next] + 1
			while (end < proc.n && proc.hmdOk[end]) end++
			for (i in begin until end) {
				time[i - begin] = proc.tSec[i]
				IkMath.quatToMat3F(q, i * 4, r, 0)
				for (j in 0..2) raw[(i - begin) * 3 + j] = proc.hmdPos[3 * i + j] - 0.085 * r[3 * j + 1] + 0.11 * r[3 * j + 2]
			}
			filter(end - begin, pacer)
			while (next < sel.size && sel[next] < end) {
				System.arraycopy(derivative, (sel[next] - begin) * 3, a, next * 3, 3)
				next++
			}
		}
	}

	private fun filter(n: Int, pacer: CooperativePacer?) {
		if (!DspFilters.zpSvf4AndAccel(raw, n, 3, time, outFilt = smooth, outD2 = derivative, scratch = scratch, pacer = pacer)) {
			throw CancellationException()
		}
	}
}

/** Stage 1B role-verification scratch (~10.1 MiB at 300 s @ 40 Hz, max array jac[k] = 423.32 KiB < 512 KiB). */
internal class RoleScratch(val n: Int) {
	val standScratch: StandAnchorScratch = StandAnchorScratch(n)
	val motion = JointMotion(n)
	val pair = PairFitScratch()
	val rmsA = DoubleArray(MAX_BODY_SLOTS)
	var neckRms = 0.0
	val sine = DoubleArray(n)
	val cosine = DoubleArray(n)
	val jac = Array(MAX_BODY_SLOTS) { FloatArray(n * 9) }
	val acc = Array(MAX_BODY_SLOTS) { FloatArray(n * 3) }
	val k = Array(MAX_BODY_SLOTS) { DoubleArray(700 * 9) }
	val a = Array(MAX_BODY_SLOTS) { DoubleArray(700 * 3) }
	val matrix = DoubleArray(220 * 9)
	val aNeck = DoubleArray(700 * 3)
	val kHand = DoubleArray(220 * 9)
	val aHand = DoubleArray(220 * 3)
	val controller = DoubleArray(220 * 3)
	val norms = DoubleArray(max(n, 700))
	val leverage = DoubleArray(n * 3)
	val diff = DoubleArray(n * 3)
	val sphereDp = DoubleArray(160 * 3)
	val sphereY = DoubleArray(160 * 3)
	val sphereNull = DoubleArray(160)
	val sphereDist = DoubleArray(160)
	val idxBuf = IntArray(n)
	val hingeG1 = DoubleArray(9)
	val hingeG2 = DoubleArray(9)
	val hingeEigs = DoubleArray(3)
	val hingeWorkA = DoubleArray(9)
	val hingeV1 = DoubleArray(9)
	val hingeV2 = DoubleArray(9)
}

internal class RoleCheckResult(
	val swapped: Boolean,
	val permToCanonical: IntArray, // length MAX_BODY_SLOTS: canonical slot c -> raw slot r (-1 if inactive)
	val margin: Double,
	val lrSignedM: Double,
	val swapCandidates: List<SwapCandidate>,
	val snrLr: Double = 0.0,
	val userLrM: Double = 0.0,
	val armKnown: Boolean = false,
	val identified: Boolean = false,
	val lrConfident: Boolean = abs(lrSignedM) > LR_SIDE_MIN_M && snrLr >= LR_SIDE_MIN_SNR,
)

internal fun Solver.verifyAndReassignRoles(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	quarantined: BooleanArray,
	blindMode: Boolean,
	pacer: CooperativePacer?,
	work: RoleScratch = RoleScratch(proc.n),
	enable: Boolean = true,
	liveWarning: Boolean = false,
): RoleCheckResult {
	val active = proc.activeSlots
	val idMap = IntArray(MAX_BODY_SLOTS) { -1 }
	for (k in active) idMap[k] = k
	if (!enable || active.size < 4) return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())

	val accelOk = BooleanArray(MAX_BODY_SLOTS) { k ->
		proc.rawIdxForSlot[k] >= 0 && proc.slotIsImu[k] && proc.slotHasAccel[k] && proc.aFilt[k] != null && !quarantined[k]
	}
	val cleanAccelSlots = active.filter { accelOk[it] }
	val n = proc.n
	// A seed for a blind capture is only a storage location. No identity
	// may be inferred by leaving an unsupported sensor in that location.
	if (blindMode && cleanAccelSlots.size != active.size) return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())

	val exc = jointExcitation(proc, cleanAccelSlots)
	val rawSel = selectExcitedIndices(exc, thresh = 0.30, minCount = 40, maxCount = 700, fallbackTop = 180)
	var m = 0
	for (i in rawSel) {
		if (!proc.hmdOk[i]) continue
		var allOk = true
		for (k in active) {
			if (!proc.imuOk[k]!![i] || (accelOk[k] && !proc.accelOk[k]!![i])) {
				allOk = false
				break
			}
		}
		if (allOk) work.idxBuf[m++] = i
	}
	if (m < 10 || (!blindMode && (n < 60 || m < 30))) return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())
	val sel = work.idxBuf.copyOf(m)

	val roleCtx = buildRoleVerificationContext(proc, stand, quarantined, blindMode, pacer, work, active, idMap, accelOk, cleanAccelSlots, sel)
	val search = RoleSearch(roleCtx)
	search.solve()
	return search.resolve(liveWarning)
}

private fun Solver.buildRoleVerificationContext(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	quarantined: BooleanArray,
	blindMode: Boolean,
	pacer: CooperativePacer?,
	work: RoleScratch,
	active: IntArray,
	idMap: IntArray,
	accelOk: BooleanArray,
	cleanAccelSlots: List<Int>,
	sel: IntArray,
): RoleVerificationContext {
	val cAcc = DoubleArray(MAX_BODY_SLOTS)
	val cAng = DoubleArray(MAX_BODY_SLOTS)
	computeSlotMotionAndRms(proc, stand, active, accelOk, sel, work, pacer, cAcc, cAng)

	val nres = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { Solver.NR_NULL_EDGE } }
	val pairPsi = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) }
	val pairUi = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val pairUj = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val hmdNres = DoubleArray(MAX_BODY_SLOTS) { Solver.NR_NULL_EDGE }
	val hmdPsi = DoubleArray(MAX_BODY_SLOTS)
	val hmdU = Array(MAX_BODY_SLOTS) { DoubleArray(3) }
	val hingeMat = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { 0.5 } }
	val cAccHmd = computePairHmdAndHingeEvidence(proc, active, accelOk, sel, work, pacer, nres, pairPsi, pairUi, pairUj, hmdNres, hmdPsi, hmdU, hingeMat)

	val hasCtrl = BooleanArray(2) { s ->
		if (proc.ctrlPos[s] == null) {
			false
		} else {
			var c = 0
			for (i in 0 until proc.n) if (proc.ctrlValid[s][i]) c++
			c.toDouble() / proc.n.toDouble() > 0.25
		}
	}
	val ctrlNres = Array(MAX_BODY_SLOTS) { DoubleArray(2) { Solver.NR_NULL_CTRL } }
	val ctrlObsW = Array(MAX_BODY_SLOTS) { DoubleArray(2) }
	val ctrlSub = computeControllerRoleEvidence(proc, stand, active, accelOk, cleanAccelSlots, hasCtrl, work, pacer, ctrlNres, ctrlObsW)

	return RoleVerificationContext(
		work, pacer, proc, stand, active, active.toSet(), activeTreeEdges(active), idMap, quarantined, accelOk,
		work.rmsA, cAcc, cAccHmd, cAng, hmdNres, hmdPsi, hmdU, hasCtrl, ctrlObsW, ctrlNres, ctrlSub,
		nres, pairPsi, pairUi, pairUj, hingeMat, blindMode, SPH_COS_24, SPH_SIN_24,
	)
}

private fun computeSlotMotionAndRms(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	active: IntArray,
	accelOk: BooleanArray,
	sel: IntArray,
	work: RoleScratch,
	pacer: CooperativePacer?,
	cAcc: DoubleArray,
	cAng: DoubleArray,
) {
	val m = sel.size
	val rmsA = work.rmsA
	rmsA.fill(0.0)
	for (k in active) {
		val ktk = work.k[k]
		val ak = work.a[k]
		if (accelOk[k]) work.motion.tracker(proc, stand, k, sel, ktk, ak, pacer, work.jac[k], work.acc[k])
		var sa2 = 0.0
		var sw2 = 0.0
		val wf = proc.wFilt[k]!!
		val aNormTmp = if (accelOk[k]) work.norms else null
		for (t in 0 until m) {
			val ao = t * 3
			if (aNormTmp != null) aNormTmp[t] = sqrt(ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2])
			val wi = sel[t] * 3
			val wx = wf[wi].toDouble()
			val wy = wf[wi + 1].toDouble()
			val wz = wf[wi + 2].toDouble()
			sw2 += wx * wx + wy * wy + wz * wz
		}
		if (aNormTmp != null) {
			val sortedN = aNormTmp.copyInto(work.diff, endIndex = m)
			IkMath.sortInPlace(sortedN, m)
			val capA = max(2.5, 3.0 * IkMath.percentileSorted(sortedN, m, 75.0))
			for (t in 0 until m) {
				val v = min(aNormTmp[t], capA)
				sa2 += v * v
			}
		}
		rmsA[k] = sqrt(sa2 / m.toDouble())
		val rmsWk = sqrt(sw2 / m.toDouble())
		cAcc[k] = if (accelOk[k]) (rmsA[k] * rmsA[k]) / (rmsA[k] * rmsA[k] + 0.09 * 0.09) else 0.0
		cAng[k] = (rmsWk * rmsWk) / (rmsWk * rmsWk + 0.12 * 0.12)
	}
}

private fun Solver.computePairHmdAndHingeEvidence(
	proc: PreprocessedStream,
	active: IntArray,
	accelOk: BooleanArray,
	sel: IntArray,
	work: RoleScratch,
	pacer: CooperativePacer?,
	nres: Array<DoubleArray>,
	pairPsi: Array<DoubleArray>,
	pairUi: Array<Array<DoubleArray>>,
	pairUj: Array<Array<DoubleArray>>,
	hmdNres: DoubleArray,
	hmdPsi: DoubleArray,
	hmdU: Array<DoubleArray>,
	hingeMat: Array<DoubleArray>,
): Double {
	val m = sel.size
	val rmsA = work.rmsA
	val pfScratch = work.pair
	for (aiIdx in active.indices) {
		val i = active[aiIdx]
		val wi = proc.wFilt[i]!!
		val oki = proc.imuOk[i]!!
		for (ajIdx in aiIdx + 1 until active.size) {
			val j = active[ajIdx]
			checkCalculation(pacer)
			if (accelOk[i] && accelOk[j]) {
				val pf = pairAccelFitFast(work.a[i], work.k[i], work.a[j], work.k[j], m, nYaw = 12, ridge = 0.04, sc = pfScratch, robustCauchy = true)
				val nr = sqrt(pf.err) / sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j]) + 0.08 * 0.08)
				nres[i][j] = nr
				nres[j][i] = nr
				pairPsi[i][j] = pf.psi
				pairPsi[j][i] = IkMath.wrapRad(-pf.psi)
				pairUi[i][j] = pf.ui
				pairUj[i][j] = pf.uj
				pairUi[j][i] = pf.uj
				pairUj[j][i] = pf.ui
			}
			// Orientation-only hinge coupling (works even for optical trackers and quarantined slots).
			val hr = hingeAxisResidualInto(wi, proc.wFilt[j]!!, proc.n, oki, proc.imuOk[j]!!, work.hingeG1, work.hingeG2, work.hingeEigs, work.hingeWorkA, work.hingeV1, work.hingeV2)
			hingeMat[i][j] = hr
			hingeMat[j][i] = hr
		}
	}

	val aNeckNom = work.aNeck
	work.motion.neck(proc, sel, aNeckNom, pacer)
	var sh2 = 0.0
	for (i in 0 until 3 * m) sh2 += aNeckNom[i] * aNeckNom[i]
	val rmsH = sqrt(sh2 / m.toDouble())
	work.neckRms = rmsH
	for (i in active) {
		if (!accelOk[i]) continue
		checkCalculation(pacer)
		val pf = pairAccelFitFast(work.a[i], work.k[i], aNeckNom, EMPTY_DOUBLE_ARRAY, m, zeroKj = true, nYaw = 12, ridge = 0.06, sc = pfScratch, robustCauchy = true)
		hmdNres[i] = sqrt(pf.err) / sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsH * rmsH) + 0.08 * 0.08)
		hmdPsi[i] = pf.psi
		hmdU[i] = pf.ui
	}
	return (rmsH * rmsH) / (rmsH * rmsH + 0.09 * 0.09)
}

private fun Solver.computeControllerRoleEvidence(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	active: IntArray,
	accelOk: BooleanArray,
	cleanAccelSlots: List<Int>,
	hasCtrl: BooleanArray,
	work: RoleScratch,
	pacer: CooperativePacer?,
	ctrlNres: Array<DoubleArray>,
	ctrlObsW: Array<DoubleArray>,
): Array<IntArray?> {
	val n = proc.n
	val validIdx = work.idxBuf
	val ctrlSub = arrayOfNulls<IntArray>(2)
	for (s in 0 until 2) {
		if (!hasCtrl[s]) continue
		var count = 0
		for (i in 0 until n) {
			if (!proc.ctrlValid[s][i] || !proc.hmdOk[i]) continue
			var allOk = true
			for (idx in cleanAccelSlots.indices) {
				if (!proc.accelOk[cleanAccelSlots[idx]]!![i]) {
					allOk = false
					break
				}
			}
			if (allOk) validIdx[count++] = i
		}
		if (count >= 25) {
			val ca = proc.ctrlAcc[s]!!
			val excC = DoubleArray(count) { idx ->
				val f = validIdx[idx]
				val x = ca[f * 3].toDouble()
				val y = ca[f * 3 + 1].toDouble()
				val z = ca[f * 3 + 2].toDouble()
				sqrt(x * x + y * y + z * z)
			}
			val localSel = selectExcitedIndices(excC, thresh = 0.35, minCount = 35, maxCount = 220, fallbackTop = 160)
			val csel = IntArray(localSel.size) { validIdx[localSel[it]] }
			val mc = csel.size
			val ac = work.controller
			var sc2 = 0.0
			for (t in 0 until mc) {
				val f = csel[t]
				val x = ca[f * 3].toDouble()
				val y = ca[f * 3 + 1].toDouble()
				val z = ca[f * 3 + 2].toDouble()
				ac[t * 3] = x
				ac[t * 3 + 1] = y
				ac[t * 3 + 2] = z
				sc2 += x * x + y * y + z * z
			}
			val rmsC = sqrt(sc2 / mc.toDouble())
			val cCtrlS = (rmsC * rmsC) / (rmsC * rmsC + 0.35 * 0.35)
			for (i in active) {
				if (!accelOk[i]) continue
				checkCalculation(pacer)
				sliceSlotMatricesAndK(proc, i, csel, rRaw0 = stand.rRaw0[i], outR = work.matrix, outK = work.kHand, outA = work.aHand)
				var sai2 = 0.0
				for (t in 0 until mc) {
					val o = t * 3
					sai2 += work.aHand[o] * work.aHand[o] + work.aHand[o + 1] * work.aHand[o + 1] + work.aHand[o + 2] * work.aHand[o + 2]
				}
				val rmsAiC = sqrt(sai2 / mc.toDouble())
				val cAiC = (rmsAiC * rmsAiC) / (rmsAiC * rmsAiC + 0.09 * 0.09)
				val pf = pairAccelFitFast(work.aHand, work.kHand, ac, EMPTY_DOUBLE_ARRAY, mc, zeroKj = true, nYaw = 12, ridge = 0.05, uCap = 0.55, sc = work.pair, robustCauchy = true)
				ctrlNres[i][s] = sqrt(pf.err) / sqrt(0.5 * (rmsAiC * rmsAiC + rmsC * rmsC) + 0.10 * 0.10)
				ctrlObsW[i][s] = sqrt(cCtrlS * cAiC)
			}
		}

		// Subsampled frame indices for lazy Forearm-Sphere Bayes factor (works for BOTH IMU & optical UA).
		var sphCnt = 0
		for (i in 0 until n) {
			if (!proc.ctrlValid[s][i] || !proc.hmdOk[i]) continue
			var allImu = true
			for (k in active) {
				if (!proc.imuOk[k]!![i]) {
					allImu = false
					break
				}
			}
			if (allImu) validIdx[sphCnt++] = i
		}
		if (sphCnt >= 25) {
			val take = min(160, sphCnt)
			ctrlSub[s] = IntArray(take) { j -> validIdx[j * (sphCnt - 1) / (take - 1)] }
		}
	}
	return ctrlSub
}

internal class RoleVerificationContext(
	val work: RoleScratch,
	val pacer: CooperativePacer?,
	val proc: PreprocessedStream,
	val stand: StandAnchorResult,
	val active: IntArray,
	val activeSet: Set<Int>,
	val treeEdges: List<Pair<Int, Int>>,
	val idMap: IntArray,
	val quarantined: BooleanArray,
	val accelOk: BooleanArray,
	val rmsA: DoubleArray,
	val cAcc: DoubleArray,
	val cAccHmd: Double,
	val cAng: DoubleArray,
	val hmdNres: DoubleArray,
	val hmdPsi: DoubleArray,
	val hmdU: Array<DoubleArray>,
	val hasCtrl: BooleanArray,
	val ctrlObsW: Array<DoubleArray>,
	val ctrlNres: Array<DoubleArray>,
	val ctrlSub: Array<IntArray?>,
	val nres: Array<DoubleArray>,
	val pairPsi: Array<DoubleArray>,
	val pairUi: Array<Array<DoubleArray>>,
	val pairUj: Array<Array<DoubleArray>>,
	val hingeMat: Array<DoubleArray>,
	val blindMode: Boolean,
	val sphCos24: DoubleArray,
	val sphSin24: DoubleArray,
) {
	val sphereCache: Array<DoubleArray?> = arrayOfNulls(Solver.MAX_BODY_SLOTS * 2)
	val v3 = DoubleArray(3)
}

internal fun Solver.pairAccWeight(accelOk: BooleanArray, rmsA: DoubleArray, i: Int, j: Int): Double {
	if (!accelOk[i] || !accelOk[j]) return 0.0
	val p2 = 0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j])
	return p2 / (p2 + 0.10 * 0.10)
}

/**
 * Shared upright circular-median body heading anchored to a torso tracker (slot [slot],
 * typically CHEST). Reused by Stage 1B role sphere scoring and Stage 1C heading init.
 */
internal fun estimateChestAnchorHeading(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	slot: Int,
	phiCh: Double,
	sinBuf: DoubleArray = DoubleArray(proc.n),
	cosBuf: DoubleArray = DoubleArray(proc.n),
	pacer: CooperativePacer? = null,
): Double {
	val n = proc.n
	val qCh = proc.qFilt[slot] ?: return stand.psiHmd0
	val okCh = proc.imuOk[slot]
	val r0Ch = stand.rRaw0[slot]
	val rTmp = DoubleArray(9)
	val rt = DoubleArray(9)
	val rH = DoubleArray(9)
	var upCnt = 0
	val cp = cos(phiCh)
	val sp = sin(phiCh)
	for (i in 0 until n) {
		if ((i and 255) == 0) checkCalculation(pacer)
		if (!proc.hmdOk[i] || (okCh != null && !okCh[i])) continue
		val qo = i * 4
		IkMath.quatToMat3F(qCh, qo, rTmp, 0)
		// rt[1,1] = row1(rTmp) . row1(r0Ch)
		val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
		if (!rt11.isFinite() || rt11 <= 0.85) continue
		IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rt, 0)
		val r02 = cp * rt[2] + sp * rt[8]
		val r22 = -sp * rt[2] + cp * rt[8]
		if (!r02.isFinite() || !r22.isFinite() || r02 * r02 + r22 * r22 < 1e-12) continue
		val dpsi = IkMath.wrapRad(atan2(r02, r22) - phiCh)
		IkMath.quatToMat3F(proc.hmdQuat, qo, rH, 0)
		val hmdYaw = IkMath.hmdYawRadFromMat3(rH, 0)
		if (!hmdYaw.isFinite()) continue
		val cand = IkMath.wrapRad(hmdYaw - dpsi)
		sinBuf[upCnt] = sin(cand)
		cosBuf[upCnt] = cos(cand)
		upCnt++
	}
	if (upCnt < 15) return stand.psiHmd0
	val medS = IkMath.medianInPlace(sinBuf, upCnt)
	val medC = IkMath.medianInPlace(cosBuf, upCnt)
	if (!medS.isFinite() || !medC.isFinite() || medS * medS + medC * medC < 1e-12) return stand.psiHmd0
	return atan2(medS, medC)
}

internal fun Solver.computeRobustBodyHeadingForChest(ctx: RoleVerificationContext, rch: Int, phiCh: Double): Double = estimateChestAnchorHeading(ctx.proc, ctx.stand, rch, phiCh, ctx.work.sine, ctx.work.cosine, ctx.pacer)

internal fun Solver.getRoleSphereScores(ctx: RoleVerificationContext, rch: Int, sideS: Int): DoubleArray {
	val key = rch * 2 + sideS
	ctx.sphereCache[key]?.let { return it }
	val scores = DoubleArray(MAX_BODY_SLOTS)
	val sub = ctx.ctrlSub[sideS] ?: run {
		ctx.sphereCache[key] = scores
		return scores
	}
	val proc = ctx.proc
	val stand = ctx.stand
	val v3 = ctx.v3
	val ms = sub.size
	val invMs = 1.0 / ms.toDouble()
	val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
	val psiB0 = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
	val ryLeft = DoubleArray(9)
	val ryRight = DoubleArray(9)
	IkMath.rotYMat3(phiCh, ryLeft, 0)
	IkMath.rotYMat3(psiB0 - phiCh, ryRight, 0)
	val signS = if (sideS == 0) -1.0 else 1.0
	val dpSh = ctx.work.sphereDp
	val nullD = ctx.work.sphereNull
	val rTmp = DoubleArray(9)
	val rtTmp = DoubleArray(9)
	val rChW = DoubleArray(9)
	val qCh = proc.qFilt[rch]!!
	val r0Ch = stand.rRaw0[rch]
	val cpArr = proc.ctrlPos[sideS]!!
	var muDpX = 0.0
	var muDpY = 0.0
	var muDpZ = 0.0
	var nullSum = 0.0
	for (t in 0 until ms) {
		val f = sub[t]
		val qo = f * 4
		val po = f * 3
		IkMath.quatToMat3F(proc.hmdQuat, qo, rTmp, 0)
		IkMath.mat3MulVec(rTmp, 0, 0.0, -0.085, 0.11, v3, 0)
		val pnx = proc.hmdPos[po].toDouble() + v3[0]
		val pny = proc.hmdPos[po + 1].toDouble() + v3[1]
		val pnz = proc.hmdPos[po + 2].toDouble() + v3[2]

		IkMath.quatToMat3F(qCh, qo, rTmp, 0)
		IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtTmp, 0)
		IkMath.mat3Mul(ryLeft, 0, rtTmp, 0, rTmp, 0)
		IkMath.mat3Mul(rTmp, 0, ryRight, 0, rChW, 0)
		val dpx = cpArr[po].toDouble() - (pnx + 0.18 * signS * rChW[0] - 0.09 * rChW[1])
		val dpy = cpArr[po + 1].toDouble() - (pny + 0.18 * signS * rChW[3] - 0.09 * rChW[4])
		val dpz = cpArr[po + 2].toDouble() - (pnz + 0.18 * signS * rChW[6] - 0.09 * rChW[7])
		dpSh[t * 3] = dpx
		dpSh[t * 3 + 1] = dpy
		dpSh[t * 3 + 2] = dpz
		muDpX += dpx
		muDpY += dpy
		muDpZ += dpz
		val dn = sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
		nullD[t] = dn
		nullSum += dn
	}
	muDpX *= invMs
	muDpY *= invMs
	muDpZ *= invMs
	var dpVar = 0.0
	val nullMu = nullSum * invMs
	var nullVar = 0.0
	for (t in 0 until ms) {
		val dx = dpSh[t * 3] - muDpX
		val dy = dpSh[t * 3 + 1] - muDpY
		val dz = dpSh[t * 3 + 2] - muDpZ
		dpVar += dx * dx + dy * dy + dz * dz
		val dn = nullD[t] - nullMu
		nullVar += dn * dn
	}
	val dpStd = sqrt(dpVar * invMs)
	val wSph = (dpStd * dpStd) / (dpStd * dpStd + 0.12 * 0.12)
	val nullErr = sqrt(nullVar * invMs) + 0.8 * (max(0.0, 0.22 - nullMu) + max(0.0, nullMu - 0.58))
	val denom = max(nullErr, 0.05)

	val uyK = ctx.work.sphereY
	val dists = ctx.work.sphereDist
	for (k in ctx.active) {
		checkCalculation(ctx.pacer)
		val qk = proc.qFilt[k]!!
		val r0k = stand.rRaw0[k]
		for (t in 0 until ms) {
			IkMath.quatToMat3F(qk, sub[t] * 4, rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0k, 0, rtTmp, 0)
			uyK[t * 3] = rtTmp[1]
			uyK[t * 3 + 1] = rtTmp[4]
			uyK[t * 3 + 2] = rtTmp[7]
		}
		var bestErr = Double.POSITIVE_INFINITY
		for (g in 0 until 24) {
			val cg = ctx.sphCos24[g]
			val sg = ctx.sphSin24[g]
			var sumD = 0.0
			for (t in 0 until ms) {
				val u0 = uyK[t * 3]
				val u1 = uyK[t * 3 + 1]
				val u2 = uyK[t * 3 + 2]
				val ex = dpSh[t * 3] + 0.30 * (cg * u0 + sg * u2)
				val ey = dpSh[t * 3 + 1] + 0.30 * u1
				val ez = dpSh[t * 3 + 2] + 0.30 * (-sg * u0 + cg * u2)
				val dn = sqrt(ex * ex + ey * ey + ez * ez)
				dists[t] = dn
				sumD += dn
			}
			val muD = sumD * invMs
			var varD = 0.0
			for (t in 0 until ms) {
				val d = dists[t] - muD
				varD += d * d
			}
			val errG = sqrt(varD * invMs) + 0.8 * (max(0.0, 0.22 - muD) + max(0.0, muD - 0.58))
			if (errG < bestErr) bestErr = errG
		}
		scores[k] = wSph * ((bestErr - nullErr) / denom).coerceIn(-0.8, 0.4)
	}
	ctx.sphereCache[key] = scores
	return scores
}

/**
 * Single assignment objective for blind identification, validation and live proposals.
 * Every partial price is a lower bound. Pin optical sources and unresolved accelerometers
 * so a missing edge can never improve the price by moving the missing sensor.
 */
private class RoleSearch(val ctx: RoleVerificationContext) {
	private val slots = ctx.active
	private val movable = ctx.accelOk
	private val order = intArrayOf(
		SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_L_SH, SLOT_R_TH, SLOT_R_SH,
		SLOT_L_UA, SLOT_R_UA, SLOT_L_FOOT, SLOT_R_FOOT,
	).filter { it in ctx.activeSet }.toIntArray()
	private val parent = IntArray(MAX_BODY_SLOTS) { -1 }
	private val available = Array(MAX_BODY_SLOTS) { c ->
		if (movable[c]) slots.filter { movable[it] }.toIntArray() else intArrayOf(c)
	}
	private val prices = Array(MAX_BODY_SLOTS) { DoubleArray((MAX_BODY_SLOTS + 1) * MAX_BODY_SLOTS) }
	private val cheapest = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS + 1) { Double.POSITIVE_INFINITY } }
	private val bothLegs = (SLOT_L_TH..SLOT_R_SH).all { it in ctx.activeSet }
	private val mirrorLegs = bothLegs &&
		(SLOT_L_TH..SLOT_R_SH).all { movable[it] } &&
		((SLOT_L_FOOT !in ctx.activeSet && SLOT_R_FOOT !in ctx.activeSet) || (movable[SLOT_L_FOOT] && movable[SLOT_R_FOOT]))
	private val trial = IntArray(MAX_BODY_SLOTS) { -1 }
	private val legMin = DoubleArray(MAX_BODY_SLOTS * MAX_BODY_SLOTS)
	private var lowerLegBound = 0.0
	private var visits = 0
	val best = ctx.idMap.copyOf()
	var bestScore = Double.POSITIVE_INFINITY
	val userScore: Double

	init {
		for ((p, c) in ctx.treeEdges) parent[c] = p
		for (c in order) {
			val p = parent[c]
			val parents = if (p < 0) intArrayOf(-1) else available[p]
			for (i in parents) {
				for (j in available[c]) {
					if (i == j) continue
					val cost = price(c, i, j)
					prices[c][(i + 1) * MAX_BODY_SLOTS + j] = cost
					// The hand sphere is evaluated lazily and can improve the score by at most 0.8.
					val side = c - SLOT_L_UA
					val bound = if (side in 0..1 && ctx.ctrlSub[side] != null) cost - 0.8 else cost
					cheapest[c][i + 1] = min(cheapest[c][i + 1], bound)
					cheapest[c][0] = min(cheapest[c][0], bound)
				}
			}
		}
		if (bothLegs) {
			for (a in slots) {
				val worst = ctx.nres[a].maxOrNull()!!
				for (b in slots) {
					if (a == b) continue
					val bound = 0.8 * sqrt(weight(a, b)) * (ctx.nres[a][b] - worst)
					legMin[a * MAX_BODY_SLOTS + b] = bound
					lowerLegBound = min(lowerLegBound, bound)
				}
			}
		}
		userScore = score(best)
		bestScore = userScore
	}

	private fun weight(a: Int, b: Int) = Solver.pairAccWeight(ctx.accelOk, ctx.rmsA, a, b)

	private fun price(c: Int, i: Int, j: Int): Double {
		if (c == SLOT_CHEST) {
			val w = sqrt(ctx.cAcc[j] * ctx.cAccHmd)
			return 1.8 * w * (ctx.hmdNres[j] - Solver.NR_NULL_EDGE) + 0.6 * w * ctx.cAng[j] * max(0.0, -ctx.hmdU[j][1] - 0.06)
		}
		val side = c - SLOT_L_UA
		var value = 0.0
		if (side in 0..1 && ctx.hasCtrl[side]) {
			value = 1.2 * ctx.ctrlObsW[j][side] * (ctx.ctrlNres[j][side] - Solver.NR_NULL_CTRL)
			val other = 1 - side
			if (ctx.hasCtrl[other]) value -= 0.4 * ctx.ctrlObsW[j][other] * (ctx.ctrlNres[j][other] - Solver.NR_NULL_CTRL)
		}
		if (i < 0) return value
		val wa = weight(i, j)
		val ww = sqrt(ctx.cAng[i] * ctx.cAng[j])
		val scale = if (parent[c] <= SLOT_CHEST) 1.6 else 1.4
		value += scale * wa * (ctx.nres[i][j] - Solver.NR_NULL_EDGE)
		if (side !in 0..1) {
			val a = ctx.pairUi[i][j][1]
			val b = ctx.pairUj[i][j][1]
			value += sqrt(wa * ww) * (2.5 * max(0.0, a - b - 0.02) + 1.5 * (max(0.0, a - 0.06) + max(0.0, -b - 0.06)))
		}
		if (c == SLOT_L_SH || c == SLOT_R_SH) {
			val hinge = if (ctx.blindMode || ctx.quarantined[i] || ctx.quarantined[j]) ww else ww * wa
			value += 0.6 * hinge * (ctx.hingeMat[i][j] - Solver.NR_NULL_HINGE)
		}
		return value
	}

	private fun delta(c: Int, map: IntArray): Double {
		val p = parent[c]
		val i = if (p < 0) -1 else map[p]
		val j = map[c]
		var value = prices[c][(i + 1) * MAX_BODY_SLOTS + j]
		val side = c - SLOT_L_UA
		if (side in 0..1 && i >= 0 && ctx.accelOk[i] && ctx.ctrlSub[side] != null) {
			value += Solver.getRoleSphereScores(ctx, i, side)[j]
		}
		if (bothLegs && c == SLOT_R_SH) {
			val lt = map[SLOT_L_TH]
			val ls = map[SLOT_L_SH]
			val nr = ctx.nres
			value += 0.8 * sqrt(weight(lt, ls) * weight(i, j)) * (nr[lt][ls] + nr[i][j] - nr[lt][j] - nr[i][ls])
		}
		return value
	}

	fun score(map: IntArray): Double {
		var sum = 0.0
		for (c in order) sum += delta(c, map)
		return sum
	}

	fun solve(depth: Int = 0, used: Int = 0, sum: Double = 0.0) {
		if (++visits and 127 == 0) checkCalculation(ctx.pacer)
		if (depth == order.size) {
			if (sum < bestScore - 1e-9 || (abs(sum - bestScore) <= 1e-9 && agreement(trial) > agreement(best))) {
				bestScore = sum
				trial.copyInto(best)
			}
			return
		}
		var bound = sum
		for (d in depth until order.size) {
			val c = order[d]
			val p = parent[c]
			bound += cheapest[c][if (p < 0) 0 else trial[p] + 1]
		}
		if (bothLegs && trial[SLOT_R_SH] < 0) {
			bound += lowerLegBound + if (trial[SLOT_L_SH] < 0) lowerLegBound else legMin[trial[SLOT_L_TH] * MAX_BODY_SLOTS + trial[SLOT_L_SH]]
		}
		if (bound > bestScore + 1e-9) return
		val c = order[depth]
		for (j in available[c]) {
			if (used and (1 shl j) != 0) continue
			if (mirrorLegs && c == SLOT_R_TH && j < trial[SLOT_L_TH]) continue
			trial[c] = j
			solve(depth + 1, used or (1 shl j), sum + delta(c, trial))
		}
		trial[c] = -1
	}

	private fun agreement(map: IntArray) = slots.count { map[it] == it }

	private fun mirror(map: IntArray, a: Int, b: Int) {
		val tmp = map[a]
		map[a] = map[b]
		map[b] = tmp
	}

	fun resolve(liveWarning: Boolean): RoleCheckResult {
		val user = ctx.idMap
		val original = width(user, false)
		val map = best.copyOf()
		var legs = width(map, false)
		if (mirrorLegs) {
			val mirrored = map.copyOf()
			mirror(mirrored, SLOT_L_TH, SLOT_R_TH)
			mirror(mirrored, SLOT_L_SH, SLOT_R_SH)
			if (map[SLOT_L_FOOT] >= 0) mirror(mirrored, SLOT_L_FOOT, SLOT_R_FOOT)
			// Choose a basin by the sign of a measurable socket separation. Confidence
			// to act on a mirror-only live alert is a separate, stronger requirement.
			if (legs.signed < -LR_SIDE_MIN_M || (abs(legs.signed) <= LR_SIDE_MIN_M && agreement(mirrored) > agreement(map))) {
				mirrored.copyInto(map)
				legs = legs.reversed()
			}
		}

		// Hands can identify arm sides independently. Without them, resolve the mirror
		// from differential shoulder acceleration during turns, exactly as for hip sockets.
		val bothArms = movable[SLOT_L_UA] && movable[SLOT_R_UA] && map[SLOT_L_UA] >= 0 && map[SLOT_R_UA] >= 0
		var armKnown = !bothArms
		var armTurn = false
		var handSwap = false
		if (bothArms) {
			val mirrored = map.copyOf()
			mirror(mirrored, SLOT_L_UA, SLOT_R_UA)
			val handMargin = score(mirrored) - score(map)
			armKnown = abs(handMargin) >= 0.10
			handSwap = handMargin >= 0.40 && map[SLOT_L_UA] == SLOT_R_UA && map[SLOT_R_UA] == SLOT_L_UA
			if (!armKnown) {
				val arms = width(map, true)
				armKnown = arms.shoulderSidesKnown
				if ((armKnown && arms.signed < 0.0) || (!armKnown && agreement(mirrored) > agreement(map))) mirrored.copyInto(map)
				armTurn = armKnown && map[SLOT_L_UA] == SLOT_R_UA && map[SLOT_R_UA] == SLOT_L_UA
			}
		}

		val result = supportedCycles(map, original, legs, armKnown, armTurn, handSwap, liveWarning)
		if (!liveWarning || !result.swapped || armTurn) return result
		val final = result.permToCanonical
		if (final[SLOT_L_UA] != SLOT_R_UA || final[SLOT_R_UA] != SLOT_L_UA) return result
		// A nearly constant grip distance can favor an exchange on the wrong side
		// of the measured shoulders. Undo only this complete two-arm cycle.
		val shoulders = width(final, true)
		if (!shoulders.shoulderSidesKnown || shoulders.signed >= 0.0) return result
		mirror(final, SLOT_L_UA, SLOT_R_UA)
		return supportedCycles(final, original, width(final, false), armKnown, armTurn = false, handSwap = false, liveWarning = liveWarning)
	}

	private fun decomposeAndPruneCycles(map: IntArray, original: Width, legs: Width, armTurn: Boolean, cyclesOut: ArrayList<IntArray>): Boolean {
		cyclesOut.clear()
		val seen = BooleanArray(MAX_BODY_SLOTS)
		var prunedAny = false
		for (k in slots) {
			if (map[k] == k || seen[k]) continue
			val cycle = IntArray(slots.size)
			var n = 0
			var c = k
			do {
				cycle[n++] = c
				seen[c] = true
				c = map[c]
			} while (c != k)
			val members = cycle.copyOf(n)
			if (!ctx.blindMode) {
				val without = map.copyOf()
				for (s in members) without[s] = s
				val needsSide = n == 2 && (k == SLOT_L_TH || k == SLOT_L_SH) && map[k] == k + 1
				val sideAmbiguous = abs(legs.signed) <= LR_SIDE_MIN_M
				val breaksTurn = legs.sideKnown && legs.signed > 0.12 && width(without, false).signed < -LR_SIDE_MIN_M
				val restoresPelvis = k == SLOT_HIP && map[k] == SLOT_WAIST && legs.sideKnown && !original.sideKnown
				if ((needsSide && sideAmbiguous) || (!restoresPelvis && !breaksTurn && !(k == SLOT_L_UA && armTurn) && score(without) - score(map) < 0.40)) {
					without.copyInto(map)
					prunedAny = true
					continue
				}
			}
			cyclesOut.add(members)
		}
		return prunedAny
	}

	private fun isMemberSupported(c: Int, prev: Int, delta: Double, without: IntArray, legs: Width): Boolean {
		if (delta >= 0.40) return true
		val isHipWaistAdj = (c == SLOT_HIP && prev == SLOT_WAIST) || (c == SLOT_WAIST && prev == SLOT_HIP)
		if (!isHipWaistAdj) return false
		val wWithout = width(without, false)
		val widthNonDegrading = legs.signed >= wWithout.signed - 0.02 || !wWithout.sideKnown
		return (delta >= 0.12 && widthNonDegrading) || (legs.sideKnown && !wWithout.sideKnown)
	}

	private fun supportedCycles(
		map: IntArray,
		original: Width,
		legsIn: Width,
		armKnown: Boolean,
		armTurn: Boolean,
		handSwap: Boolean,
		liveWarning: Boolean,
	): RoleCheckResult {
		val user = ctx.idMap
		var legs = legsIn
		val cycles = ArrayList<IntArray>()

		if (liveWarning) {
			// Live VR warnings must never contract a noisy >= 3-cycle into a partial swap alert:
			// require every member of any >= 3-cycle to independently earn >= 0.40 (strict completeness).
			decomposeAndPruneCycles(map, original, legs, armTurn, cycles)
			var complete = true
			if (!ctx.blindMode) {
				val mapScore = score(map)
				for (cycle in cycles) {
					if (cycle.size <= 2) continue
					for (i in cycle.indices) {
						val without = map.copyOf()
						val c = cycle[i]
						without[cycle[(i + cycle.size - 1) % cycle.size]] = map[c]
						without[c] = c
						if (score(without) - mapScore < 0.40) complete = false
					}
				}
			}
			if (!complete) cycles.clear()
		} else {
			// Batch calibration: bounded iterative cycle contraction removes unsupported members
			// from >= 3-cycles without discarding valid shorter swaps inside a noisy longer cycle.
			for (iter in 0..slots.size * 2) {
				if (decomposeAndPruneCycles(map, original, legs, armTurn, cycles)) {
					legs = width(map, false)
					continue
				}
				if (ctx.blindMode) break

				val mapScore = score(map)
				var bestUnsupportedWithout: IntArray? = null
				var minUnsupportedDelta = Double.POSITIVE_INFINITY
				for (cycle in cycles) {
					if (cycle.size < 3) continue
					for (i in cycle.indices) {
						val without = map.copyOf()
						val c = cycle[i]
						val prev = cycle[(i + cycle.size - 1) % cycle.size]
						without[prev] = map[c]
						without[c] = c
						val dScore = score(without) - mapScore
						if (!isMemberSupported(c, prev, dScore, without, legs) && dScore < minUnsupportedDelta) {
							minUnsupportedDelta = dScore
							bestUnsupportedWithout = without
						}
					}
				}
				if (bestUnsupportedWithout != null) {
					bestUnsupportedWithout.copyInto(map)
					legs = width(map, false)
				} else {
					break
				}
			}
		}

		val margin = userScore - score(map)
		val legTurn = legs.sideKnown && legs.signed > 0.12 && original.signed < -0.12
		val restoresPelvis = map[SLOT_HIP] == SLOT_WAIST && legs.sideKnown && !original.sideKnown

		// Batch-only corroborated single-tier cross-knee gate: knee-break margin >= 0.40 proves
		// a cross-knee swap occurred while signed hip width (snr >= 8.0) disambiguates thigh vs shin.
		val isSingleTierThighSwap = cycles.size == 1 &&
			cycles[0].size == 2 &&
			map[SLOT_L_TH] == SLOT_R_TH &&
			map[SLOT_R_TH] == SLOT_L_TH &&
			map[SLOT_L_SH] == SLOT_L_SH &&
			map[SLOT_R_SH] == SLOT_R_SH
		val isSingleTierShinSwap = cycles.size == 1 &&
			cycles[0].size == 2 &&
			map[SLOT_L_SH] == SLOT_R_SH &&
			map[SLOT_R_SH] == SLOT_L_SH &&
			map[SLOT_L_TH] == SLOT_L_TH &&
			map[SLOT_R_TH] == SLOT_R_TH
		val legWidthConfirmsTier = (isSingleTierThighSwap && legs.signed > 0.12 && original.signed < -0.12) ||
			(isSingleTierShinSwap && legs.signed > 0.12 && original.signed > 0.12)
		val corroboratedLegCross = !liveWarning &&
			(isSingleTierThighSwap || isSingleTierShinSwap) &&
			margin >= 0.40 &&
			legs.snr >= 8.0 &&
			legWidthConfirmsTier

		val accept = cycles.isNotEmpty() &&
			(
				ctx.blindMode ||
					margin > 0.65 ||
					corroboratedLegCross ||
					(margin >= -0.05 && (legTurn || armTurn || handSwap || restoresPelvis))
				)
		val swaps = ArrayList<SwapCandidate>()
		if (accept) {
			for (cycle in cycles) {
				for (i in 0 until cycle.lastIndex) {
					val a = cycle[i]
					val b = cycle[i + 1]
					swaps.add(SwapCandidate(a, b, Solver.SLOT_NAMES[a] + "<->" + Solver.SLOT_NAMES[b], margin, "Measured joint motion"))
				}
			}
		}
		val final = if (accept) map else user
		val pelvis = if (!accept || !ctx.blindMode) width(final, false) else legs
		return RoleCheckResult(
			swapped = accept,
			permToCanonical = final,
			margin = margin,
			lrSignedM = pelvis.signed,
			swapCandidates = swaps,
			snrLr = pelvis.snr,
			userLrM = original.signed,
			armKnown = armKnown,
			identified = true,
			lrConfident = pelvis.sideKnown || (accept && corroboratedLegCross),
		)
	}

	private data class Width(val signed: Double = 0.0, val snr: Double = 0.0) {
		val sideKnown get() = abs(signed) > LR_SIDE_MIN_M && snr >= LR_SIDE_MIN_SNR
		val shoulderSidesKnown get() = snr >= 20.0 && abs(signed) >= 0.12
		fun reversed() = Width(-signed, snr)
	}

	/**
	 * Differential acceleration of the two reconstructed joints equals
	 * K_parent * right * signedWidth. A sagittal-only squat leaves width unobservable.
	 */
	private fun width(map: IntArray, arms: Boolean): Width {
		val left = map[if (arms) SLOT_L_UA else SLOT_L_TH]
		val right = map[if (arms) SLOT_R_UA else SLOT_R_TH]
		val chest = map[SLOT_CHEST]
		val hip = map[SLOT_HIP]
		val waist = map[SLOT_WAIST]
		if (left < 0 || right < 0 || chest < 0 || !ctx.accelOk[left] || !ctx.accelOk[right] || !ctx.accelOk[chest]) return Width()
		val ref = when {
			arms -> chest
			hip >= 0 && ctx.accelOk[hip] -> hip
			waist >= 0 && ctx.accelOk[waist] -> waist
			else -> chest
		}
		val chestYaw = -ctx.hmdPsi[chest]
		val body = Solver.computeRobustBodyHeadingForChest(ctx, chest, chestYaw)
		val psi = if (ref == hip && waist >= 0 && ctx.accelOk[waist]) {
			chestYaw + ctx.pairPsi[chest][waist] + ctx.pairPsi[waist][hip]
		} else {
			chestYaw + ctx.pairPsi[chest][ref]
		}
		val x = cos(body - psi)
		val z = -sin(body - psi)
		val work = ctx.work
		val jac = work.jac[ref]
		val g = work.leverage
		val y = work.diff
		val residual = work.norms
		var m = 0
		for (t in 0 until ctx.proc.n) {
			if (t and 255 == 0) checkCalculation(ctx.pacer)
			if (!ctx.proc.accelOk[left]!![t] || !ctx.proc.accelOk[right]!![t] || !ctx.proc.accelOk[ref]!![t]) continue
			val o = 9 * t
			var power = 0.0
			for (i in o until o + 9) power += jac[i] * jac[i]
			if (power <= 0.25) continue
			for (j in 0..2) g[3 * m + j] = jac[o + j * 3] * x + jac[o + j * 3 + 2] * z
			joint(t, ref, right, y, 3 * m, 1.0)
			joint(t, ref, left, y, 3 * m, -1.0)
			m++
		}
		if (m < 10) return Width()
		var signed = 0.0
		var power = 0.0
		for (pass in 0..4) {
			var numerator = 0.0
			var denominator = 1e-6
			for (i in 0 until m) {
				val w = if (pass == 0) 1.0 else 1.0 / max(0.5, residual[i])
				for (j in 3 * i until 3 * i + 3) {
					numerator += w * g[j] * y[j]
					denominator += w * g[j] * g[j]
				}
			}
			if (pass == 0) power = denominator - 1e-6
			signed = numerator / denominator
			for (i in 0 until m) {
				var distance = 0.0
				for (j in 3 * i until 3 * i + 3) {
					val e = y[j] - signed * g[j]
					distance += e * e
				}
				if (pass < 4) {
					residual[i] = sqrt(distance)
				} else {
					// Only noise along the width sensitivity affects the one-dimensional estimate.
					var projection = 0.0
					var gain = 0.0
					for (j in 3 * i until 3 * i + 3) {
						projection += g[j] * (y[j] - signed * g[j])
						gain += g[j] * g[j]
					}
					residual[i] = if (gain > 1e-12) abs(projection) / sqrt(gain) else sqrt(distance)
				}
			}
		}
		// This is a relative turning score, not a posterior variance.
		return Width(signed, abs(signed) * sqrt(power) / max(0.30, 1.4826 * IkMath.medianInPlace(residual, m)))
	}

	private fun joint(t: Int, ref: Int, limb: Int, y: DoubleArray, offset: Int, sign: Double) {
		val u = ctx.pairUj[ref][limb]
		val v = ctx.v3
		val k = ctx.work.jac[limb]
		for (i in 0..2) {
			val o = t * 9 + i * 3
			v[i] = ctx.work.acc[limb][3 * t + i] + k[o] * u[0] + k[o + 1] * u[1] + k[o + 2] * u[2]
		}
		val c = cos(ctx.pairPsi[ref][limb])
		val s = sin(ctx.pairPsi[ref][limb])
		if (sign > 0) y.fill(0.0, offset, offset + 3)
		y[offset] += sign * (c * v[0] + s * v[2])
		y[offset + 1] += sign * v[1]
		y[offset + 2] += sign * (-s * v[0] + c * v[2])
	}
}

internal fun Solver.applyRolePermutationInPlace(proc: PreprocessedStream, stand: StandAnchorResult, pol: PolarityReport, perm: IntArray) {
	val origQ = proc.qFilt.copyOf()
	val origA = proc.aFilt.copyOf()
	val origW = proc.wFilt.copyOf()
	val origAl = proc.alphaFilt.copyOf()
	val origOk = proc.imuOk.copyOf()
	val origAccelOk = proc.accelOk.copyOf()
	val origQRawU = proc.qRawU.copyOf()
	val origARawU = proc.aRawU.copyOf()
	val origQFiltOk = proc.qFiltOk.copyOf()
	val origAFiltOk = proc.aFiltOk.copyOf()
	val origIsImu = proc.slotIsImu.copyOf()
	val origHasAcc = proc.slotHasAccel.copyOf()
	val origRawIdx = proc.rawIdxForSlot.copyOf()
	val origArmsModes = proc.armsResetModes.copyOf()
	val origPriorO24 = proc.priorPolarityO24Idx.copyOf()
	val origPriorQuar = proc.priorPolarityQuarantined.copyOf()
	val origR0 = stand.rRaw0.copyOf()
	val origQuar = pol.quarantinedForSolver.copyOf()
	val origO24 = pol.o24Idx.copyOf()
	val origEval = pol.evaluatedForSlot.copyOf()
	val rawToCanon = IntArray(MAX_BODY_SLOTS) { it }

	for (c in proc.activeSlots) {
		val r = perm[c]
		rawToCanon[r] = c
		proc.qFilt[c] = origQ[r]
		proc.aFilt[c] = origA[r]
		proc.wFilt[c] = origW[r]
		proc.alphaFilt[c] = origAl[r]
		proc.imuOk[c] = origOk[r]
		proc.accelOk[c] = origAccelOk[r]
		proc.qRawU[c] = origQRawU[r]
		proc.aRawU[c] = origARawU[r]
		proc.qFiltOk[c] = origQFiltOk[r]
		proc.aFiltOk[c] = origAFiltOk[r]
		proc.slotIsImu[c] = origIsImu[r]
		proc.slotHasAccel[c] = origHasAcc[r]
		proc.rawIdxForSlot[c] = origRawIdx[r]
		proc.armsResetModes[c] = origArmsModes[r]
		proc.priorPolarityO24Idx[c] = origPriorO24[r]
		proc.priorPolarityQuarantined[c] = origPriorQuar[r]
		stand.rRaw0[c] = origR0[r]
		pol.quarantinedForSolver[c] = origQuar[r]
		pol.o24Idx[c] = origO24[r]
		pol.evaluatedForSlot[c] = origEval[r]
	}
	if (pol.faults.isNotEmpty()) {
		pol.faults = pol.faults.map { f ->
			val newSlot = if (f.slot in 0 until MAX_BODY_SLOTS) rawToCanon[f.slot] else f.slot
			f.copy(slot = newSlot)
		}
	}
}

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
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

// -----------------------------------------------------------------------
// Stage 1A: Floor-Invariant Stand Anchor t_0 + Optional StandLock Passthrough
// -----------------------------------------------------------------------

internal fun Solver.selectStandAnchor(
	proc: PreprocessedStream,
	standAnchor: StandAnchorInput?,
	work: RoleScratch = RoleScratch(proc.n),
): StandAnchorResult {
	val n = proc.n
	val hy = work.hy
	for (i in 0 until n) hy[i] = proc.hmdPos[i * 3 + 1].toDouble()
	val hmdVxz = work.hmdVxz
	for (i in 0 until n) hmdVxz[i] = hypot(proc.hmdVel[i * 3].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
	// Pure body angular speed (excludes HMD so head shakes never starve stand lock)
	val wBody = work.wBody
	val supported = work.supported
	for (i in 0 until n) {
		var s2 = 0.0
		var count = 0
		for (k in proc.activeSlots) {
			if (proc.imuOk[k]?.get(i) == false) continue
			count++
			val wf = proc.wFilt[k]!!
			val wx = wf[i * 3 + 0].toDouble()
			val wy = wf[i * 3 + 1].toDouble()
			val wz = wf[i * 3 + 2].toDouble()
			s2 += wx * wx + wy * wy + wz * wz
		}
		supported[i] = proc.hmdOk[i] && count == proc.activeSlots.size
		wBody[i] = sqrt(s2 / max(1, count))
	}

	val win = max(3, (0.35 * proc.fs).roundToInt())
	val hmdTilt = work.hmdTilt
	val rTmp0 = DoubleArray(9)
	for (i in 0 until n) {
		val o = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[o].toDouble(),
			proc.hmdQuat[o + 1].toDouble(),
			proc.hmdQuat[o + 2].toDouble(),
			proc.hmdQuat[o + 3].toDouble(),
			rTmp0,
			0,
		)
		hmdTilt[i] = acos(rTmp0[4].coerceIn(-1.0, 1.0))
	}
	val wSm = work.wSm
	val vSm = work.vSm
	val ySm = work.ySm
	val tiltSm = work.tiltSm
	rollingMeanSame(wBody, win, wSm, n, work.cumulative)
	rollingMeanSame(hmdVxz, win, vSm, n, work.cumulative)
	rollingMeanSame(hy, win, ySm, n, work.cumulative)
	rollingMeanSame(hmdTilt, win, tiltSm, n, work.cumulative)

	// Compute 95th-percentile standing height over level-head frames (tilt <= 18 deg) so looking up at the ceiling
	// during head-nod calibration cannot bias yHigh / StandLock upward by +3..+5 cm.
	val levelY = work.levelY
	var levelCnt = 0
	for (i in 0 until n) {
		if (proc.hmdOk[i] && tiltSm[i] <= 0.314159265) levelY[levelCnt++] = ySm[i]
	}
	if (levelCnt < 10) {
		levelCnt = 0
		for (i in 0 until n) if (proc.hmdOk[i]) levelY[levelCnt++] = ySm[i]
	}
	IkMath.sortInPlace(levelY, levelCnt)
	val yHigh = IkMath.percentileSorted(levelY, levelCnt, 95.0)
	val isLiveStandLock = standAnchor != null && !standAnchor.hasExplicitStandWindow
	val edge = max(4, win / 2)
	val cpL = proc.ctrlPos[0]
	val cvL = proc.ctrlValid[0]
	val cpR = proc.ctrlPos[1]
	val cvR = proc.ctrlValid[1]
	var bestI0 = 0
	var bestScore = Double.POSITIVE_INFINITY
	for (i in 0 until n) {
		if (!supported[i]) continue
		val dyDown = max(0.0, yHigh - ySm[i])
		val tiltPen = tiltSm[i] / 0.18
		var sc = (dyDown / 0.05) *
			(dyDown / 0.05) +
			(wSm[i] / 0.12) *
			(wSm[i] / 0.12) +
			(vSm[i] / 0.12) *
			(vSm[i] / 0.12) +
			tiltPen *
			tiltPen
		// Prefer hands-down relaxed standing when controllers are tracked so raised UI clicks do not bias rRaw0[L_UA/R_UA]
		if (!isLiveStandLock && cpL != null && cvL[i]) {
			val dropL = hy[i] - cpL[i * 3 + 1].toDouble()
			if (dropL < 0.55) {
				val r = (0.55 - dropL) / 0.18
				sc += 0.5 * r * r
			}
		}
		if (!isLiveStandLock && cpR != null && cvR[i]) {
			val dropR = hy[i] - cpR[i * 3 + 1].toDouble()
			if (dropR < 0.55) {
				val r = (0.55 - dropR) / 0.18
				sc += 0.5 * r * r
			}
		}
		if (n > 2 * edge + 4 && (i < edge || i >= n - edge)) sc += 1e3
		if (sc < bestScore) {
			bestScore = sc
			bestI0 = i
		}
	}

	val hw = max(1, (0.15 * proc.fs).roundToInt())
	var lo = bestI0
	var hi = bestI0 + 1
	while (lo > 0 && bestI0 - lo < hw && supported[lo - 1]) lo--
	while (hi < n && hi - bestI0 <= hw && supported[hi]) hi++
	val cnt = max(1, hi - lo).toDouble()

	val workMtM = DoubleArray(9)
	val workA = DoubleArray(9)
	val workV = DoubleArray(9)
	val workE = DoubleArray(3)
	val sum9 = DoubleArray(9)
	val rTmp = DoubleArray(9)

	val rRaw0 = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
	for (k in proc.activeSlots) {
		// If external StandLock provides a valid stand quaternion for this slot, use it directly
		val extQ = standAnchor?.qRawStand?.getOrNull(k)
		if (extQ != null && IkMath.isFiniteNonZeroQuat(extQ)) {
			IkMath.quatToMat3(extQ, rRaw0[k], 0)
		} else {
			sum9.fill(0.0)
			val qf = proc.qFilt[k]!!
			for (i in lo until hi) {
				val o = i * 4
				IkMath.quatToMat3(qf[o].toDouble(), qf[o + 1].toDouble(), qf[o + 2].toDouble(), qf[o + 3].toDouble(), rTmp, 0)
				for (c in 0 until 9) sum9[c] += rTmp[c]
			}
			for (c in 0 until 9) sum9[c] /= cnt
			IkMath.projectToSo3InPlace(sum9, 0, rRaw0[k], 0, workMtM, workA, workV, workE)
		}
	}

	sum9.fill(0.0)
	var yMean = 0.0
	for (i in lo until hi) {
		val o = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[o].toDouble(),
			proc.hmdQuat[o + 1].toDouble(),
			proc.hmdQuat[o + 2].toDouble(),
			proc.hmdQuat[o + 3].toDouble(),
			rTmp,
			0,
		)
		for (c in 0 until 9) sum9[c] += rTmp[c]
		yMean += hy[i]
	}
	for (c in 0 until 9) sum9[c] /= cnt
	val rHmd0 = DoubleArray(9)
	IkMath.projectToSo3InPlace(sum9, 0, rHmd0, 0, workMtM, workA, workV, workE)

	val yStand = if (standAnchor != null && standAnchor.yStandM.isFinite() && standAnchor.yStandM > 0.3) {
		standAnchor.yStandM
	} else {
		yMean / cnt
	}
	val psiHmd0 = if (standAnchor != null && standAnchor.hmdYawStandRad.isFinite()) {
		IkMath.wrapRad(standAnchor.hmdYawStandRad)
	} else {
		IkMath.hmdYawRadFromMat3(rHmd0, 0)
	}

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

internal fun Solver.hingeAxisResidual(w1: FloatArray, w2: FloatArray, n: Int, valid1: BooleanArray, valid2: BooleanArray): Double {
	var actCnt = 0
	val g1 = DoubleArray(9)
	val g2 = DoubleArray(9)
	for (i in 0 until n) {
		if (!valid1[i] || !valid2[i]) continue
		val o = i * 3
		val x1 = w1[o].toDouble()
		val y1 = w1[o + 1].toDouble()
		val z1 = w1[o + 2].toDouble()
		val x2 = w2[o].toDouble()
		val y2 = w2[o + 1].toDouble()
		val z2 = w2[o + 2].toDouble()
		val n1 = sqrt(x1 * x1 + y1 * y1 + z1 * z1)
		val n2 = sqrt(x2 * x2 + y2 * y2 + z2 * z2)
		if (n1 + n2 > 0.6) {
			actCnt++
			g1[0] += x1 * x1
			g1[1] += x1 * y1
			g1[2] += x1 * z1
			g1[4] += y1 * y1
			g1[5] += y1 * z1
			g1[8] += z1 * z1
			g2[0] += x2 * x2
			g2[1] += x2 * y2
			g2[2] += x2 * z2
			g2[4] += y2 * y2
			g2[5] += y2 * z2
			g2[8] += z2 * z2
		}
	}
	if (actCnt < 20) return 0.5
	g1[3] = g1[1]
	g1[6] = g1[2]
	g1[7] = g1[5]
	g2[3] = g2[1]
	g2[6] = g2[2]
	g2[7] = g2[5]
	val eigs = DoubleArray(3)
	val workA = DoubleArray(9)
	val v1 = DoubleArray(9)
	val v2 = DoubleArray(9)
	if (!IkMath.cyclicJacobiSymmetric(3, g1, 0, eigs, workA, v1, ascending = false)) return 0.5
	if (!IkMath.cyclicJacobiSymmetric(3, g2, 0, eigs, workA, v2, ascending = false)) return 0.5
	val j1x = v1[0]
	val j1y = v1[3]
	val j1z = v1[6]
	val j2x = v2[0]
	val j2y = v2[3]
	val j2z = v2[6]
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
		val cx1 = y1 * j1z - z1 * j1y
		val cy1 = z1 * j1x - x1 * j1z
		val cz1 = x1 * j1y - y1 * j1x
		val c1 = sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1)
		val cx2 = y2 * j2z - z2 * j2y
		val cy2 = z2 * j2x - x2 * j2z
		val cz2 = x2 * j2y - y2 * j2x
		val c2 = sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2)
		sumC1 += c1 * c1
		sumC2 += c2 * c2
		val d = c1 - c2
		sumDiff2 += d * d
	}
	val invCnt = 1.0 / actCnt.toDouble()
	val denom = sqrt((sumC1 + sumC2) * invCnt) + 0.1
	return sqrt(sumDiff2 * invCnt) / denom
}

/** Filter both sides of a(t) + R''(t) u in the same passband. Differentiating a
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
						val o = i * 4
						IkMath.quatToMat3(q[o].toDouble(), q[o + 1].toDouble(), q[o + 2].toDouble(), q[o + 3].toDouble(), r, 0)
						IkMath.mat3MulTransB(r, 0, stand.rRaw0[slot], 0, rt, 0)
						for (j in 0..2) raw[off + j] = rt[3 * j + column]
					}
				}
				filter(end - begin, pacer)
				for (i in begin until end) {
					for (j in 0..2) {
						val source = (i - begin) * 3 + j
						if (column == 3) {
							fullA[i * 3 + j] = smooth[source].toFloat()
						} else {
							fullK[i * 9 + j * 3 + column] = derivative[source].toFloat()
						}
					}
				}
				while (next < sel.size && sel[next] < end) {
					val t = next++
					val source = (sel[t] - begin) * 3
					for (j in 0..2) {
						if (column == 3) {
							a[3 * t + j] = smooth[source + j]
						} else {
							k[9 * t + 3 * j + column] = derivative[source + j]
						}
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
				val o = i * 4
				time[i - begin] = proc.tSec[i]
				IkMath.quatToMat3(q[o].toDouble(), q[o + 1].toDouble(), q[o + 2].toDouble(), q[o + 3].toDouble(), r, 0)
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
			throw java.util.concurrent.CancellationException()
		}
	}
}

internal class RoleScratch(n: Int) {
	val motion = JointMotion(n)
	val pair = PairFitScratch()
	val rmsA = DoubleArray(MAX_BODY_SLOTS)
	var neckRms = 0.0
	val hy = DoubleArray(n)
	val hmdVxz = DoubleArray(n)
	val wBody = DoubleArray(n)
	val hmdTilt = DoubleArray(n)
	val wSm = DoubleArray(n)
	val vSm = DoubleArray(n)
	val ySm = DoubleArray(n)
	val tiltSm = DoubleArray(n)
	val levelY = DoubleArray(n)
	val supported = BooleanArray(n)
	val cumulative = DoubleArray(n + 1)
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
	if (!enable || active.size < 4) {
		return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())
	}

	// Accel-eligible slots: IMU + accel + not quarantined
	val accelOk = BooleanArray(MAX_BODY_SLOTS) { k ->
		proc.rawIdxForSlot[k] >= 0 && proc.slotIsImu[k] && proc.slotHasAccel[k] && proc.aFilt[k] != null && !quarantined[k]
	}
	val cleanAccelSlots = active.filter { accelOk[it] }

	val n = proc.n
	// A seed for a blind capture is only a storage location. No identity
	// may be inferred by leaving an unsupported sensor in that location.
	if (blindMode && cleanAccelSlots.size != active.size) return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())
	val exc = jointExcitation(proc, cleanAccelSlots)
	val sel = selectExcitedIndices(exc, thresh = 0.30, minCount = 40, maxCount = 700, fallbackTop = 180)
		.filter { i -> proc.hmdOk[i] && active.all { proc.imuOk[it]!![i] && (!accelOk[it] || proc.accelOk[it]!![i]) } }.toIntArray()
	val m = sel.size
	if (m < 10 || (!blindMode && (n < 60 || m < 30))) return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())

	val ktSel = work.k
	val aSel = work.a
	val rmsA = work.rmsA
	rmsA.fill(0.0)
	val rmsW = DoubleArray(MAX_BODY_SLOTS)
	val cAcc = DoubleArray(MAX_BODY_SLOTS)
	val cAng = DoubleArray(MAX_BODY_SLOTS)

	for (k in active) {
		val ktk = ktSel[k]
		val ak = aSel[k]
		if (accelOk[k]) work.motion.tracker(proc, stand, k, sel, ktk, ak, pacer, work.jac[k], work.acc[k])
		var sa2 = 0.0
		var sw2 = 0.0
		val wf = proc.wFilt[k]!!
		val aNormTmp = if (accelOk[k]) work.norms else null
		for (t in 0 until m) {
			val ao = t * 3
			if (accelOk[k] && aNormTmp != null) {
				aNormTmp[t] = sqrt(ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2])
			}
			val wi = sel[t] * 3
			val wx = wf[wi].toDouble()
			val wy = wf[wi + 1].toDouble()
			val wz = wf[wi + 2].toDouble()
			sw2 += wx * wx + wy * wy + wz * wz
		}
		if (accelOk[k] && aNormTmp != null) {
			val sortedN = aNormTmp.copyInto(work.diff, endIndex = m)
			IkMath.sortInPlace(sortedN, m)
			val capA = max(2.5, 3.0 * IkMath.percentileSorted(sortedN, m, 75.0))
			for (t in 0 until m) {
				val v = min(aNormTmp[t], capA)
				sa2 += v * v
			}
		}
		rmsA[k] = sqrt(sa2 / m.toDouble())
		rmsW[k] = sqrt(sw2 / m.toDouble())
		cAcc[k] = if (accelOk[k]) (rmsA[k] * rmsA[k]) / (rmsA[k] * rmsA[k] + 0.09 * 0.09) else 0.0
		cAng[k] = (rmsW[k] * rmsW[k]) / (rmsW[k] * rmsW[k] + 0.12 * 0.12)
	}

	// Pairwise accel coupling matrices
	val nres = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE } }
	val pairPsi = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) }
	val pairUi = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val pairUj = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val pfScratch = work.pair

	for (aiIdx in active.indices) {
		val i = active[aiIdx]
		for (ajIdx in aiIdx + 1 until active.size) {
			val j = active[ajIdx]
			checkCalculation(pacer)
			if (!accelOk[i] || !accelOk[j]) {
				nres[i][j] = NR_NULL_EDGE
				nres[j][i] = NR_NULL_EDGE
				continue
			}
			val pf = pairAccelFitFast(aSel[i], ktSel[i], aSel[j], ktSel[j], m, nYaw = 12, ridge = 0.04, sc = pfScratch, robustCauchy = true)
			val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j]) + 0.08 * 0.08)
			val nr = sqrt(pf.err) / scale
			nres[i][j] = nr
			nres[j][i] = nr
			pairPsi[i][j] = pf.psi
			pairPsi[j][i] = IkMath.wrapRad(-pf.psi)
			pairUi[i][j] = pf.ui
			pairUj[i][j] = pf.uj
			pairUi[j][i] = pf.uj
			pairUj[j][i] = pf.ui
		}
	}

	// HMD -> node coupling
	val aNeckNom = work.aNeck
	work.motion.neck(proc, sel, aNeckNom, pacer)
	var sh2 = 0.0
	for (i in 0 until 3 * m) sh2 += aNeckNom[i] * aNeckNom[i]
	val rmsH = sqrt(sh2 / m.toDouble())
	work.neckRms = rmsH
	val cAccHmd = (rmsH * rmsH) / (rmsH * rmsH + 0.09 * 0.09)
	val hmdNres = DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE }
	val hmdPsi = DoubleArray(MAX_BODY_SLOTS)
	val hmdU = Array(MAX_BODY_SLOTS) { DoubleArray(3) }
	val emptyK = DoubleArray(0)
	for (i in active) {
		if (!accelOk[i]) continue
		checkCalculation(pacer)
		val pf = pairAccelFitFast(aSel[i], ktSel[i], aNeckNom, emptyK, m, zeroKj = true, nYaw = 12, ridge = 0.06, sc = pfScratch, robustCauchy = true)
		val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsH * rmsH) + 0.08 * 0.08)
		hmdNres[i] = sqrt(pf.err) / scale
		hmdPsi[i] = pf.psi
		hmdU[i] = pf.ui
	}

	// Hinge coupling matrix (orientation-only: works even for optical trackers and quarantined slots!)
	val hingeMat = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { 0.5 } }
	for (aiIdx in active.indices) {
		val i = active[aiIdx]
		for (ajIdx in aiIdx + 1 until active.size) {
			val j = active[ajIdx]
			checkCalculation(pacer)
			val hr = hingeAxisResidual(proc.wFilt[i]!!, proc.wFilt[j]!!, n, proc.imuOk[i]!!, proc.imuOk[j]!!)
			hingeMat[i][j] = hr
			hingeMat[j][i] = hr
		}
	}

	// Controller-to-arm coupling (independent controller-excited frame selection!)
	val ctrlNres = Array(MAX_BODY_SLOTS) { DoubleArray(2) { NR_NULL_CTRL } }
	val ctrlObsW = Array(MAX_BODY_SLOTS) { DoubleArray(2) }
	val hasCtrl = BooleanArray(2) { s ->
		if (proc.ctrlPos[s] == null) {
			false
		} else {
			var c = 0
			for (i in 0 until n) if (proc.ctrlValid[s][i]) c++
			c.toDouble() / n.toDouble() > 0.25
		}
	}
	for (s in 0 until 2) {
		if (!hasCtrl[s]) continue
		val validIdx = IntArray(n)
		var count = 0
		for (i in 0 until n) {
			if (!proc.ctrlValid[s][i] || !proc.hmdOk[i]) continue
			if (cleanAccelSlots.all { proc.accelOk[it]!![i] }) validIdx[count++] = i
		}
		if (count < 25) continue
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
			ac[t * 3 + 0] = x
			ac[t * 3 + 1] = y
			ac[t * 3 + 2] = z
			sc2 += x * x + y * y + z * z
		}
		val rmsC = sqrt(sc2 / mc.toDouble())
		val cCtrlS = (rmsC * rmsC) / (rmsC * rmsC + 0.35 * 0.35)
		val rtTmp = work.matrix
		val ktTmp = work.kHand
		val aiTmp = work.aHand
		for (i in active) {
			if (!accelOk[i]) continue
			checkCalculation(pacer)
			sliceSlotMatricesAndK(proc, i, csel, rRaw0 = stand.rRaw0[i], outR = rtTmp, outK = ktTmp, outA = aiTmp)
			var sai2 = 0.0
			for (t in 0 until mc) {
				val o = t * 3
				sai2 += aiTmp[o] * aiTmp[o] + aiTmp[o + 1] * aiTmp[o + 1] + aiTmp[o + 2] * aiTmp[o + 2]
			}
			val rmsAiC = sqrt(sai2 / mc.toDouble())
			val cAiC = (rmsAiC * rmsAiC) / (rmsAiC * rmsAiC + 0.09 * 0.09)
			val pf = pairAccelFitFast(aiTmp, ktTmp, ac, emptyK, mc, zeroKj = true, nYaw = 12, ridge = 0.05, uCap = 0.55, sc = pfScratch, robustCauchy = true)
			val scale = sqrt(0.5 * (rmsAiC * rmsAiC + rmsC * rmsC) + 0.10 * 0.10)
			ctrlNres[i][s] = sqrt(pf.err) / scale
			ctrlObsW[i][s] = sqrt(cCtrlS * cAiC)
		}
	}

	// Lazy-cached Forearm-Sphere Distance-Constancy Bayes factor (works for BOTH IMU & optical UA!)
	val ctrlSub = arrayOfNulls<IntArray>(2)
	for (s in 0 until 2) {
		if (!hasCtrl[s]) continue
		val vs = IntArray(n)
		var count = 0
		for (i in 0 until n) if (proc.ctrlValid[s][i] && proc.hmdOk[i] && active.all { proc.imuOk[it]!![i] }) vs[count++] = i
		if (count >= 25) {
			val take = min(160, count)
			ctrlSub[s] = IntArray(take) { j -> vs[j * (count - 1) / (take - 1)] }
		}
	}
	val sphCos24 = DoubleArray(24) { cos(-PI + 2.0 * PI * it / 24.0) }
	val sphSin24 = DoubleArray(24) { sin(-PI + 2.0 * PI * it / 24.0) }
	val treeEdges = activeTreeEdges(active)
	val activeSet = active.toSet()

	val roleCtx = RoleVerificationContext(
		work = work,
		pacer = pacer,
		proc = proc,
		stand = stand,
		active = active,
		activeSet = activeSet,
		treeEdges = treeEdges,
		idMap = idMap,
		quarantined = quarantined,
		accelOk = accelOk,
		rmsA = rmsA,
		cAcc = cAcc,
		cAccHmd = cAccHmd,
		cAng = cAng,
		hmdNres = hmdNres,
		hmdPsi = hmdPsi,
		hmdU = hmdU,
		hasCtrl = hasCtrl,
		ctrlObsW = ctrlObsW,
		ctrlNres = ctrlNres,
		ctrlSub = ctrlSub,
		nres = nres,
		pairPsi = pairPsi,
		pairUi = pairUi,
		pairUj = pairUj,
		hingeMat = hingeMat,
		blindMode = blindMode,
		sphCos24 = sphCos24,
		sphSin24 = sphSin24,
	)

	val search = RoleSearch(roleCtx)
	search.solve()
	return search.resolve(liveWarning)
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

internal fun Solver.computeRobustBodyHeadingForChest(ctx: RoleVerificationContext, rch: Int, phiCh: Double): Double {
	val proc = ctx.proc
	val stand = ctx.stand
	val n = proc.n
	val qCh = proc.qFilt[rch]!!
	val r0Ch = stand.rRaw0[rch]
	val rTmp = DoubleArray(9)
	val rt = DoubleArray(9)
	val rH = DoubleArray(9)
	val sinList = ctx.work.sine
	val cosList = ctx.work.cosine
	var upCnt = 0
	val cp = cos(phiCh)
	val sp = sin(phiCh)
	for (i in 0 until n) {
		if (!proc.hmdOk[i] || !proc.imuOk[rch]!![i]) continue
		val qo = i * 4
		IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
		// rt[1,1] = row1(rTmp) . row1(r0Ch)
		val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
		if (rt11 <= 0.85) continue
		IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rt, 0)
		val r02 = cp * rt[2] + sp * rt[8]
		val r22 = -sp * rt[2] + cp * rt[8]
		if (!r02.isFinite() || !r22.isFinite() || r02 * r02 + r22 * r22 < 1e-12) continue
		val dpsi = IkMath.wrapRad(atan2(r02, r22) - phiCh)
		IkMath.quatToMat3(
			proc.hmdQuat[qo].toDouble(),
			proc.hmdQuat[qo + 1].toDouble(),
			proc.hmdQuat[qo + 2].toDouble(),
			proc.hmdQuat[qo + 3].toDouble(),
			rH,
			0,
		)
		val hmdYaw = IkMath.hmdYawRadFromMat3(rH, 0)
		if (!hmdYaw.isFinite()) continue
		val cand = IkMath.wrapRad(hmdYaw - dpsi)
		sinList[upCnt] = sin(cand)
		cosList[upCnt] = cos(cand)
		upCnt++
	}
	if (upCnt < 15) return stand.psiHmd0
	val medS = IkMath.medianInPlace(sinList, upCnt)
	val medC = IkMath.medianInPlace(cosList, upCnt)
	if (medS * medS + medC * medC < 1e-12) return stand.psiHmd0
	return atan2(medS, medC)
}

internal fun Solver.getRoleSphereScores(ctx: RoleVerificationContext, rch: Int, sideS: Int): DoubleArray {
	val key = rch * 2 + sideS
	val cached = ctx.sphereCache[key]
	if (cached != null) return cached
	val scores = DoubleArray(MAX_BODY_SLOTS)
	val sub = ctx.ctrlSub[sideS]
	if (sub == null) {
		ctx.sphereCache[key] = scores
		return scores
	}
	val proc = ctx.proc
	val stand = ctx.stand
	val v3 = ctx.v3
	val ms = sub.size
	val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
	val psiB0 = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
	val ryLeft = DoubleArray(9)
	val ryRight = DoubleArray(9)
	IkMath.rotYMat3(phiCh, ryLeft, 0)
	IkMath.rotYMat3(psiB0 - phiCh, ryRight, 0)
	val signS = if (sideS == 0) -1.0 else 1.0
	val dpSh = ctx.work.sphereDp
	val rTmp = DoubleArray(9)
	val rtTmp = DoubleArray(9)
	val rChW = DoubleArray(9)
	val qCh = proc.qFilt[rch]!!
	val r0Ch = stand.rRaw0[rch]
	val cpArr = proc.ctrlPos[sideS]!!
	var muDpX = 0.0
	var muDpY = 0.0
	var muDpZ = 0.0
	val nullD = ctx.work.sphereNull
	var nullSum = 0.0
	for (t in 0 until ms) {
		val f = sub[t]
		val qo = f * 4
		val po = f * 3
		IkMath.quatToMat3(
			proc.hmdQuat[qo].toDouble(),
			proc.hmdQuat[qo + 1].toDouble(),
			proc.hmdQuat[qo + 2].toDouble(),
			proc.hmdQuat[qo + 3].toDouble(),
			rTmp,
			0,
		)
		IkMath.mat3MulVec(rTmp, 0, 0.0, -0.085, 0.11, v3, 0)
		val pnx = proc.hmdPos[po + 0].toDouble() + v3[0]
		val pny = proc.hmdPos[po + 1].toDouble() + v3[1]
		val pnz = proc.hmdPos[po + 2].toDouble() + v3[2]

		IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
		IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtTmp, 0)
		IkMath.mat3Mul(ryLeft, 0, rtTmp, 0, rTmp, 0)
		IkMath.mat3Mul(rTmp, 0, ryRight, 0, rChW, 0)
		val psx = pnx + 0.18 * signS * rChW[0] - 0.09 * rChW[1]
		val psy = pny + 0.18 * signS * rChW[3] - 0.09 * rChW[4]
		val psz = pnz + 0.18 * signS * rChW[6] - 0.09 * rChW[7]

		val dpx = cpArr[po + 0].toDouble() - psx
		val dpy = cpArr[po + 1].toDouble() - psy
		val dpz = cpArr[po + 2].toDouble() - psz
		dpSh[t * 3 + 0] = dpx
		dpSh[t * 3 + 1] = dpy
		dpSh[t * 3 + 2] = dpz
		muDpX += dpx
		muDpY += dpy
		muDpZ += dpz
		val dn = sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
		nullD[t] = dn
		nullSum += dn
	}
	muDpX /= ms.toDouble()
	muDpY /= ms.toDouble()
	muDpZ /= ms.toDouble()
	var dpVar = 0.0
	for (t in 0 until ms) {
		val dx = dpSh[t * 3 + 0] - muDpX
		val dy = dpSh[t * 3 + 1] - muDpY
		val dz = dpSh[t * 3 + 2] - muDpZ
		dpVar += dx * dx + dy * dy + dz * dz
	}
	val dpStd = sqrt(dpVar / ms.toDouble())
	val wSph = (dpStd * dpStd) / (dpStd * dpStd + 0.12 * 0.12)
	val nullMu = nullSum / ms.toDouble()
	var nullVar = 0.0
	for (t in 0 until ms) {
		val d = nullD[t] - nullMu
		nullVar += d * d
	}
	val nullErr = sqrt(nullVar / ms.toDouble()) + 0.8 * (max(0.0, 0.22 - nullMu) + max(0.0, nullMu - 0.58))
	val denom = max(nullErr, 0.05)

	val uyK = ctx.work.sphereY
	val dists = ctx.work.sphereDist
	val sphCos24 = ctx.sphCos24
	val sphSin24 = ctx.sphSin24
	for (k in ctx.active) {
		checkCalculation(ctx.pacer)
		val qk = proc.qFilt[k]!!
		val r0k = stand.rRaw0[k]
		for (t in 0 until ms) {
			val f = sub[t]
			val qo = f * 4
			IkMath.quatToMat3(qk[qo].toDouble(), qk[qo + 1].toDouble(), qk[qo + 2].toDouble(), qk[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0k, 0, rtTmp, 0)
			uyK[t * 3 + 0] = rtTmp[1]
			uyK[t * 3 + 1] = rtTmp[4]
			uyK[t * 3 + 2] = rtTmp[7]
		}
		var bestErr = Double.POSITIVE_INFINITY
		for (g in 0 until 24) {
			val cg = sphCos24[g]
			val sg = sphSin24[g]
			var sumD = 0.0
			for (t in 0 until ms) {
				val u0 = uyK[t * 3 + 0]
				val u1 = uyK[t * 3 + 1]
				val u2 = uyK[t * 3 + 2]
				val vx = (cg * u0 + sg * u2) * (-0.30)
				val vy = u1 * (-0.30)
				val vz = (-sg * u0 + cg * u2) * (-0.30)
				val ex = dpSh[t * 3 + 0] - vx
				val ey = dpSh[t * 3 + 1] - vy
				val ez = dpSh[t * 3 + 2] - vz
				val dn = sqrt(ex * ex + ey * ey + ez * ez)
				dists[t] = dn
				sumD += dn
			}
			val muD = sumD / ms.toDouble()
			var varD = 0.0
			for (t in 0 until ms) {
				val d = dists[t] - muD
				varD += d * d
			}
			val pen = max(0.0, 0.22 - muD) + max(0.0, muD - 0.58)
			val errG = sqrt(varD / ms.toDouble()) + 0.8 * pen
			if (errG < bestErr) bestErr = errG
		}
		val relImp = ((bestErr - nullErr) / denom).coerceIn(-0.8, 0.4)
		scores[k] = 1.0 * wSph * relImp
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
			return 1.8 *
				w *
				(ctx.hmdNres[j] - Solver.NR_NULL_EDGE) +
				0.6 *
				w *
				ctx.cAng[j] *
				max(0.0, -ctx.hmdU[j][1] - 0.06)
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
			val w = sqrt(weight(lt, ls) * weight(i, j))
			value += 0.8 * w * (nr[lt][ls] + nr[i][j] - nr[lt][j] - nr[i][ls])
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
			if (legs.signed < -0.06 || (abs(legs.signed) <= 0.06 && agreement(mirrored) > agreement(map))) {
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
			// A controller-supported mirror competes with the other arm, not with torso topology.
			handSwap = handMargin >= 0.40 && map[SLOT_L_UA] == SLOT_R_UA && map[SLOT_R_UA] == SLOT_L_UA
			if (!armKnown) {
				val arms = width(map, true)
				armKnown = arms.shoulderSidesKnown
				if ((armKnown && arms.signed < 0.0) || (!armKnown && agreement(mirrored) > agreement(map))) mirrored.copyInto(map)
				armTurn = armKnown && map[SLOT_L_UA] == SLOT_R_UA && map[SLOT_R_UA] == SLOT_L_UA
			}
		}

		val result = supportedCycles(map, original, legs, armKnown, armTurn, handSwap)
		if (!liveWarning || !result.swapped || armTurn) return result
		val final = result.permToCanonical
		if (final[SLOT_L_UA] != SLOT_R_UA || final[SLOT_R_UA] != SLOT_L_UA) return result
		// A nearly constant grip distance can favor an exchange on the wrong side
		// of the measured shoulders. Undo only this complete two-arm cycle.
		val shoulders = width(final, true)
		if (!shoulders.shoulderSidesKnown || shoulders.signed >= 0.0) return result
		mirror(final, SLOT_L_UA, SLOT_R_UA)
		// Recheck disjoint moves without the arm score or its acceptance exception.
		return supportedCycles(final, original, width(final, false), armKnown, armTurn = false, handSwap = false)
	}

	private fun supportedCycles(map: IntArray, original: Width, legs: Width, armKnown: Boolean, armTurn: Boolean, handSwap: Boolean): RoleCheckResult {
		val user = ctx.idMap
		// Remove unsupported independent cycles. Never emit a fraction of a cycle.
		val cycles = ArrayList<IntArray>()
		val seen = BooleanArray(MAX_BODY_SLOTS)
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
				val sideAmbiguous = abs(legs.signed) <= 0.06
				val breaksTurn = legs.sideKnown && legs.signed > 0.12 && width(without, false).signed < -0.06
				val restoresPelvis = k == SLOT_HIP && map[k] == SLOT_WAIST && legs.sideKnown && !original.sideKnown
				if ((needsSide && sideAmbiguous) || (!restoresPelvis && !breaksTurn && !(k == SLOT_L_UA && armTurn) && score(without) - score(map) < 0.40)) {
					without.copyInto(map)
					continue
				}
			}
			cycles.add(members)
		}
		val margin = userScore - score(map)
		val legTurn = legs.sideKnown && legs.signed > 0.12 && original.signed < -0.12
		val restoresPelvis = map[SLOT_HIP] == SLOT_WAIST && legs.sideKnown && !original.sideKnown
		// A longer cycle may explain no more motion than a shorter one. Test
		// every member against the cycle with that one sensor left in place.
		var complete = true
		if (!ctx.blindMode) {
			for (cycle in cycles) {
				if (cycle.size <= 2) continue
				for (i in cycle.indices) {
					val without = map.copyOf()
					val c = cycle[i]
					without[cycle[(i + cycle.size - 1) % cycle.size]] = map[c]
					without[c] = c
					if (score(without) - score(map) < 0.40) complete = false
				}
			}
		}
		val accept = complete && cycles.isNotEmpty() && (ctx.blindMode || margin > 0.65 || (margin >= -0.05 && (legTurn || armTurn || handSwap || restoresPelvis)))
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
			accept, final, margin, pelvis.signed, swaps, pelvis.snr, original.signed, armKnown,
			identified = true,
		)
	}

	private data class Width(val signed: Double = 0.0, val snr: Double = 0.0) {
		val sideKnown get() = abs(signed) > 0.06 && snr >= 15.0
		val shoulderSidesKnown get() = snr >= 20.0 && abs(signed) >= 0.12
		fun reversed() = Width(-signed, snr)
	}

	/** Differential acceleration of the two reconstructed joints equals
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

internal fun Solver.applyRolePermutationInPlace(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	pol: PolarityReport,
	perm: IntArray,
) {
	val origQ = proc.qFilt.copyOf()
	val origA = proc.aFilt.copyOf()
	val origW = proc.wFilt.copyOf()
	val origAl = proc.alphaFilt.copyOf()
	val origOk = proc.imuOk.copyOf()
	val origAccelOk = proc.accelOk.copyOf()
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

// -----------------------------------------------------------------------
// Stage 2: Per-Chain Pose-Space FPS ("White Balls on Water") + Foot Mobility
// -----------------------------------------------------------------------

/** Store features by axis. Even 300 seconds at 40 Hz is under 96 KiB per column. */
private class PoseCloud(val n: Int, val d: Int) {
	val axis = Array(d) { DoubleArray(n) }

	fun distanceSquared(a: Int, b: Int): Double {
		var d2 = 0.0
		for (column in axis) {
			val delta = column[a] - column[b]
			d2 += delta * delta
		}
		return d2
	}
}

internal class FpsResult(
	val idx: IntArray,
	val w: DoubleArray,
	val nEff: Double,
)

private fun Solver.fpsWhiteBalls(
	z: PoseCloud,
	validW: DoubleArray,
	h: Double,
	maxBalls: Int,
): FpsResult {
	val n = z.n
	val d = z.d
	val good = IntArray((0 until n).count { validW[it] > 0.04 })
	var count = 0
	for (i in 0 until n) if (validW[i] > 0.04) good[count++] = i
	val m = good.size
	if (m == 0) return FpsResult(IntArray(0), DoubleArray(0), 0.0)

	if (m <= 1) {
		val w = doubleArrayOf(validW[good[0]])
		return FpsResult(good, w, w[0])
	}

	// Component-wise median in pose space to pick calm representative start ball
	val med = DoubleArray(d)
	val colBuf = DoubleArray(m)
	for (c in 0 until d) {
		for (i in 0 until m) colBuf[i] = z.axis[c][good[i]]
		med[c] = IkMath.medianInPlace(colBuf, m)
	}
	var start = 0
	var bestStartScore = Double.POSITIVE_INFINITY
	for (i in 0 until m) {
		var d0 = 0.0
		for (c in 0 until d) {
			val diff = z.axis[c][good[i]] - med[c]
			d0 += diff * diff
		}
		val sc = d0 / (validW[good[i]] + 1e-3)
		if (sc < bestStartScore) {
			bestStartScore = sc
			start = i
		}
	}

	val chosen = IntArray(min(maxBalls, m))
	var nChosen = 1
	chosen[0] = start
	val minD2 = DoubleArray(m) { Double.POSITIVE_INFINITY }
	var limit = min(m, maxBalls)
	var radius = h
	// Refine sparsely covered arcs at most once. Tiny motions stay sparse.
	while (nChosen < limit) {
		checkCalculation()
		val center = good[chosen[nChosen - 1]]
		var next = -1
		var distance = -1.0
		for (i in 0 until m) {
			val sample = good[i]
			minD2[i] = min(minD2[i], z.distanceSquared(center, sample))
			if (validW[sample] > 0.18 && minD2[i] > distance) {
				distance = minD2[i]
				next = i
			}
		}
		if (next < 0) break
		if (distance < radius * radius) {
			if (radius != h || nChosen !in 8..35) break
			radius = 0.18 * h
			limit = min(limit, 130)
			if (distance < radius * radius) break
		}
		chosen[nChosen++] = next
	}

	val idx = IntArray(nChosen) { good[chosen[it]] }
	idx.sort()

	// Voronoi cell support mass for smooth spike damping
	val kBalls = idx.size
	val ballSumW = DoubleArray(kBalls)
	for (i in 0 until m) {
		val gIdx = good[i]
		var bestB = 0
		var bestD2 = Double.POSITIVE_INFINITY
		for (b in 0 until kBalls) {
			val d2 = z.distanceSquared(gIdx, idx[b])
			if (d2 < bestD2) {
				bestD2 = d2
				bestB = b
			}
		}
		ballSumW[bestB] += validW[gIdx]
	}
	val wBall = DoubleArray(kBalls) { b ->
		val damp = ballSumW[b] / (ballSumW[b] + 1.5)
		(damp * validW[idx[b]]).coerceIn(0.05, 1.0)
	}
	return FpsResult(idx, wBall, wBall.sum())
}

internal class ArmCoresetData(
	val side: Int,
	val sign: Double,
	val slot: Int,
	val m: Int,
	val tSec: DoubleArray,
	val w: DoubleArray,
	val pHmd: DoubleArray, // m * 3
	val rHmd: DoubleArray, // m * 9
	val pHand: DoubleArray, // m * 3
	val rtCh: DoubleArray, // m * 9
	val rtUa: DoubleArray, // m * 9
	val rHand: DoubleArray? = null, // m * 9 optional filtered controller/hand rotation
	val needReset: BooleanArray? = null, // m optional controller needReset
	val handRotUsable: Boolean = false,
	var usesWristPos: Boolean = false,
	val armIdx: IntArray? = null, // m frame indices into proc
	val hasRtHip: Boolean = false,
	val rtHip: DoubleArray? = null, // m * 9
	val hasRtWa: Boolean = false,
	val rtWa: DoubleArray? = null, // m * 9
	var damperGain: DoubleArray? = null, // m (updated by computeKneeFlexionDamperGain)
)

internal class ChainCoresets(
	// Head R1
	val mHead: Int,
	val headW: DoubleArray,
	val headEp: IntArray,
	val pHmdHead: DoubleArray,
	val rHmdHead: DoubleArray,
	val headTurnFrames: Int,
	// Lower R2/R3/R6
	val mLower: Int,
	val lowerIdx: IntArray,
	val lowerT: DoubleArray,
	val lowerW: DoubleArray,
	val lowerSpL: DoubleArray,
	val lowerSpR: DoubleArray,
	val footQL: DoubleArray, // max(0, mLower - 1)
	val footQR: DoubleArray,
	val pHmdLower: DoubleArray,
	val rHmdLower: DoubleArray,
	val vHmdLowerXZ: DoubleArray,
	val vHmdLowerY: DoubleArray,
	val rtLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 9)
	val wLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 3)
	val squatBendFrames: Int,
	// Arms R4
	val arms: List<ArmCoresetData>,
	val totalArmFrames: Int,
	// zpSVF4 R5
	val mSvf: Int,
	val svfT: DoubleArray,
	val svfW: DoubleArray,
	val aHmdSvf: DoubleArray,
	val kHmdSvf: DoubleArray,
	val aSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 3)
	val ktSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 9)
	val svfValid: IntArray,
	val svfIsWalk: BooleanArray, // mSvf upright forward-walk mask
	// Diagnostics computed before releasing full stream
	val peakTiltDeg: DoubleArray,
	val planarity: DoubleArray,
	val tiltSignCancelled: BooleanArray,
	val walkFwdSamples: Int,
	val headT: DoubleArray = DoubleArray(0),
	val hasRtHead: BooleanArray = BooleanArray(Solver.MAX_BODY_SLOTS),
	val rtHead: Array<DoubleArray?> = arrayOfNulls(Solver.MAX_BODY_SLOTS),
)

internal fun ChainCoresets.observed(i: Int, parent: Int, child: Int): Boolean {
	val mask = svfValid[i]
	return (mask and (1 shl child)) != 0 && (parent < 0 || (mask and (1 shl parent)) != 0)
}

internal fun Solver.computeSlotRt11(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	slot: Int,
	frame: Int,
	rTmp: DoubleArray,
): Double {
	val qf = proc.qFilt[slot]!!
	val r0 = stand.rRaw0[slot]
	val qo = frame * 4
	IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
	return (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
}

internal fun Solver.computePlantedAndRockerRates(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	sPlantL: DoubleArray,
	sPlantR: DoubleArray,
	mFootRateL: DoubleArray,
	mFootRateR: DoubleArray,
	rockRateL: DoubleArray,
	rockRateR: DoubleArray,
	legImuOkL: BooleanArray,
	legImuOkR: BooleanArray,
) {
	val n = proc.n
	val smWin = max(3, (0.18 * proc.fs).roundToInt())
	val aBuf = DoubleArray(n)
	val wBuf = DoubleArray(n)
	val wyBuf = DoubleArray(n)
	val aSm = DoubleArray(n)
	val wSm = DoubleArray(n)
	val wySm = DoubleArray(n)
	val rTmp = DoubleArray(9)
	val chOk = if (SLOT_CHEST in activeSet) proc.imuOk[SLOT_CHEST] else null
	val hpOk = if (SLOT_HIP in activeSet) proc.imuOk[SLOT_HIP] else null
	val shSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val thSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
	for (sIdx in 0 until 2) {
		val shK = shSlots[sIdx]
		val thK = thSlots[sIdx]
		if (shK !in activeSet) continue
		val aSh = proc.aFilt[shK]
		val wSh = proc.wFilt[shK]!!
		val shOk = proc.imuOk[shK]
		val thOk = if (thK in activeSet) proc.imuOk[thK] else null
		for (i in 0 until n) {
			if (shOk != null && !shOk[i]) {
				aBuf[i] = 0.0
				wBuf[i] = 0.0
				wyBuf[i] = 0.0
				continue
			}
			val o = i * 3
			aBuf[i] = if (aSh != null && proc.accelOk[shK]!![i]) {
				sqrt(aSh[o] * aSh[o] + aSh[o + 1] * aSh[o + 1] + aSh[o + 2] * aSh[o + 2]).toDouble()
			} else {
				0.0
			}
			val wx = wSh[o].toDouble()
			val wy = wSh[o + 1].toDouble()
			val wz = wSh[o + 2].toDouble()
			wBuf[i] = sqrt(wx * wx + wy * wy + wz * wz)
			wyBuf[i] = abs(wy)
		}
		rollingMeanSame(aBuf, smWin, aSm)
		rollingMeanSame(wBuf, smWin, wSm)
		rollingMeanSame(wyBuf, smWin, wySm)
		val spDst = if (sIdx == 0) sPlantL else sPlantR
		val mrDst = if (sIdx == 0) mFootRateL else mFootRateR
		val rockDst = if (sIdx == 0) rockRateL else rockRateR
		val legOkDst = if (sIdx == 0) legImuOkL else legImuOkR
		for (i in 0 until n) {
			val legImuOk = (shOk == null || shOk[i]) &&
				(thOk == null || thOk[i]) &&
				(chOk == null || chOk[i]) &&
				(hpOk == null || hpOk[i])
			legOkDst[i] = legImuOk
			val rShY = computeSlotRt11(proc, stand, shK, i, rTmp)
			val rThY = if (thK in activeSet) computeSlotRt11(proc, stand, thK, i, rTmp) else 1.0
			val wUp = sigmoid((rShY - 0.52) / 0.08)
			val wThNotInv = sigmoid((rThY + 0.15) / 0.15)
			val exWPl = max(0.0, wSm[i] - 0.85)
			spDst[i] = if (proc.hmdOk[i] && legImuOk) {
				exp(-0.5 * (aSm[i] / 1.15) * (aSm[i] / 1.15)) *
					exp(-0.5 * (exWPl / 1.45) * (exWPl / 1.45)) *
					wUp *
					wThNotInv
			} else {
				0.0
			}
			val exA = softplus(aSm[i] - 0.80, 7.0)
			val exW = softplus(wSm[i] - 0.95, 6.0)
			val exWy = softplus(wySm[i] - 0.55, 7.0)
			val exUp = softplus(0.68 - rShY, 12.0)
			mrDst[i] = (exA / 0.80) *
				(exA / 0.80) +
				(exW / 1.05) *
				(exW / 1.05) +
				(exWy / 0.70) *
				(exWy / 0.70) +
				(exUp / 0.20) *
				(exUp / 0.20)
			val vx = if (proc.hmdOk[i]) {
				hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			} else {
				0.0
			}
			val vWalk = (vx * vx) / (vx * vx + 0.20 * 0.20)
			val rRockSq = (0.050 * 0.050) * vWalk
			val rPivSq = 0.040 * 0.040
			rockDst[i] = if (shOk == null || shOk[i]) (rRockSq * wBuf[i] + rPivSq * wyBuf[i]) else 0.0
		}
	}
	// Monotonic heel-toe rocker / pivot foot progression requires single-support unweighting of the opposite leg;
	// during double-support flat-foot squats (both sPlantL and sPlantR > 0.9), dorsiflexion is reversible with zero net drift.
	if (SLOT_L_SH in activeSet && SLOT_R_SH in activeSet) {
		for (i in 0 until n) {
			rockRateL[i] *= sigmoid((0.55 - sPlantR[i]) / 0.06)
			rockRateR[i] *= sigmoid((0.55 - sPlantL[i]) / 0.06)
		}
	}
}

internal fun Solver.buildLowerValidImuMask(
	proc: PreprocessedStream,
	activeSet: Set<Int>,
): BooleanArray {
	val n = proc.n
	val coreOk = BooleanArray(n)
	coreOk.fill(true)
	val coreSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
	for (s in coreSlots) {
		if (s !in activeSet) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) {
			if (!okArr[i]) coreOk[i] = false
		}
	}
	val footSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
	var hasFootMask = false
	for (s in footSlots) {
		if (s in activeSet && proc.imuOk[s] != null) hasFootMask = true
	}
	if (!hasFootMask) return coreOk
	val allOk = coreOk.copyOf()
	for (s in footSlots) {
		if (s !in activeSet) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) {
			if (!okArr[i]) allOk[i] = false
		}
	}
	var allCnt = 0
	for (i in 0 until n) {
		if (allOk[i]) allCnt++
	}
	return if (allCnt >= 10) allOk else coreOk
}

internal class HeadCoresetBundle(
	val mHead: Int,
	val headW: DoubleArray,
	val headEp: IntArray,
	val pHmdHead: DoubleArray,
	val rHmdHead: DoubleArray,
	val headTurnFrames: Int,
	val headT: DoubleArray,
	val hasRtHead: BooleanArray,
	val rtHead: Array<DoubleArray?>,
)

internal class LowerDiagnosticsBundle(
	val thTiltAvg: DoubleArray,
	val peakTiltDeg: DoubleArray,
	val planarity: DoubleArray,
	val tiltSignCancelled: BooleanArray,
	val walkFwdSamples: Int,
	val squatBendFrames: Int,
)

internal class LowerCoresetBundle(
	val mLower: Int,
	val lowerIdx: IntArray,
	val lowerT: DoubleArray,
	val lowerW: DoubleArray,
	val lowerSpL: DoubleArray,
	val lowerSpR: DoubleArray,
	val footQL: DoubleArray,
	val footQR: DoubleArray,
	val pHmdLower: DoubleArray,
	val rHmdLower: DoubleArray,
	val vHmdLowerXZ: DoubleArray,
	val vHmdLowerY: DoubleArray,
	val rtLower: Array<DoubleArray?>,
	val wLower: Array<DoubleArray?>,
	val diag: LowerDiagnosticsBundle,
)

internal class ArmCoresetBundle(
	val arms: ArrayList<ArmCoresetData>,
	val totalArmFrames: Int,
)

internal class SvfCoresetBundle(
	val mSvf: Int,
	val svfT: DoubleArray,
	val svfW: DoubleArray,
	val aHmdSvf: DoubleArray,
	val kHmdSvf: DoubleArray,
	val aSvf: Array<DoubleArray?>,
	val ktSvf: Array<DoubleArray?>,
	val svfValid: IntArray,
	val svfIsWalk: BooleanArray,
)

internal fun Solver.buildHeadNeckCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): HeadCoresetBundle {
	val n = proc.n
	// 1. Body stillness score for Head-Neck R1 (ZERO HMD speed gate!)
	val sBodyStill = DoubleArray(n)
	val wChArr = proc.wFilt[SLOT_CHEST]
	val wHpArr = proc.wFilt[SLOT_HIP]
	val aChArr = proc.aFilt[SLOT_CHEST]
	val chOkH = proc.imuOk[SLOT_CHEST]
	val hpOkH = proc.imuOk[SLOT_HIP]
	for (i in 0 until n) {
		if (!proc.hmdOk[i] || (chOkH != null && !chOkH[i]) || (hpOkH != null && !hpOkH[i])) continue
		val o = i * 3
		val wCh = if (wChArr != null) sqrt(wChArr[o] * wChArr[o] + wChArr[o + 1] * wChArr[o + 1] + wChArr[o + 2] * wChArr[o + 2]).toDouble() else 0.0
		val wHp = if (wHpArr != null) sqrt(wHpArr[o] * wHpArr[o] + wHpArr[o + 1] * wHpArr[o + 1] + wHpArr[o + 2] * wHpArr[o + 2]).toDouble() else 0.0
		val aCh = if (aChArr != null && proc.accelOk[SLOT_CHEST]!![i]) sqrt(aChArr[o] * aChArr[o] + aChArr[o + 1] * aChArr[o + 1] + aChArr[o + 2] * aChArr[o + 2]).toDouble() else 0.0
		sBodyStill[i] = exp(-0.5 * (wCh / 0.30) * (wCh / 0.30)) *
			exp(-0.5 * (wHp / 0.30) * (wHp / 0.30)) *
			exp(-0.5 * (aCh / 0.60) * (aCh / 0.60))
	}
	val headEpAll = IntArray(n)
	var epId = 0
	var inGap = false
	var gapLen = 0
	val minHeadGap = max(1, (0.35 * proc.fs).roundToInt())
	for (i in 0 until n) {
		if (sBodyStill[i] < 0.25) {
			gapLen++
			if (gapLen >= minHeadGap) inGap = true
		} else {
			if (inGap) {
				epId++
				inGap = false
			}
			gapLen = 0
		}
		headEpAll[i] = epId
	}

	// Head pose feature log(R_hmd * R_hmd0^T)
	val zHead = PoseCloud(n, 3)
	val rv = DoubleArray(3)
	var headTurnFrames = 0
	for (i in 0 until n) {
		val qo = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[qo].toDouble(),
			proc.hmdQuat[qo + 1].toDouble(),
			proc.hmdQuat[qo + 2].toDouble(),
			proc.hmdQuat[qo + 3].toDouble(),
			rTmp,
			0,
		)
		IkMath.mat3MulTransB(rTmp, 0, stand.rHmd0, 0, rtTmp, 0)
		IkMath.so3Log(rtTmp, 0, rv, 0)
		for (axis in 0..2) zHead.axis[axis][i] = rv[axis]
		val ang = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
		if (sBodyStill[i] > 0.35 && ang > 0.20) headTurnFrames++
	}
	val headFps = fpsWhiteBalls(zHead, sBodyStill, h = 0.14, maxBalls = 180)

	// Extract FP64 head chain arrays
	val mHead = headFps.idx.size
	val pHmdHead = DoubleArray(mHead * 3)
	val rHmdHead = DoubleArray(mHead * 9)
	val headEp = IntArray(mHead)
	for (m in 0 until mHead) {
		val f = headFps.idx[m]
		headEp[m] = headEpAll[f]
		pHmdHead[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
		pHmdHead[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
		pHmdHead[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
		IkMath.quatToMat3(
			proc.hmdQuat[f * 4 + 0].toDouble(),
			proc.hmdQuat[f * 4 + 1].toDouble(),
			proc.hmdQuat[f * 4 + 2].toDouble(),
			proc.hmdQuat[f * 4 + 3].toDouble(),
			rHmdHead,
			m * 9,
		)
	}
	val headT = DoubleArray(mHead) { proc.tSec[headFps.idx[it]] }
	val hasRtHead = BooleanArray(MAX_BODY_SLOTS)
	val rtHead = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	if (mHead > 0) {
		val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST)
		for (k in torsoSlots) {
			val qf = if (k in activeSet) proc.qFilt[k] else null
			if (qf != null) {
				val rtk = DoubleArray(mHead * 9)
				val r0 = stand.rRaw0[k]
				for (m in 0 until mHead) {
					val f = headFps.idx[m]
					val qo = f * 4
					IkMath.quatToMat3(
						qf[qo].toDouble(),
						qf[qo + 1].toDouble(),
						qf[qo + 2].toDouble(),
						qf[qo + 3].toDouble(),
						rTmp,
						0,
					)
					IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtk, m * 9)
				}
				rtHead[k] = rtk
				hasRtHead[k] = true
			}
		}
	}
	return HeadCoresetBundle(
		mHead = mHead,
		headW = headFps.w,
		headEp = headEp,
		pHmdHead = pHmdHead,
		rHmdHead = rHmdHead,
		headTurnFrames = headTurnFrames,
		headT = headT,
		hasRtHead = hasRtHead,
		rtHead = rtHead,
	)
}

internal fun Solver.computeLowerStreamDiagnostics(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	sPlantL: DoubleArray,
	sPlantR: DoubleArray,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): LowerDiagnosticsBundle {
	val n = proc.n
	// Per-tracker diagnostics (peakTiltDeg, planarity, tiltSignCancelled, walkFwdSamples) computed cleanly on stream
	// Row 1 of rtTmp (rtTmp[3], rtTmp[4], rtTmp[5]) = rtTmp^T * e_y is identically invariant to arbitrary body-Y turns.
	val peakTiltDeg = DoubleArray(MAX_BODY_SLOTS)
	val planarity = DoubleArray(MAX_BODY_SLOTS)
	val tiltSignCancelled = BooleanArray(MAX_BODY_SLOTS)
	val scOut4 = DoubleArray(4)
	val gxBuf = DoubleArray(n)
	val gzBuf = DoubleArray(n)
	val tiltBuf = DoubleArray(n)
	val isUprightWalk = BooleanArray(n)
	val thTiltAvg = DoubleArray(n)
	run {
		val hasLTh = SLOT_L_TH in activeSet
		val hasRTh = SLOT_R_TH in activeSet
		if (hasLTh || hasRTh) {
			val thValidCnt = IntArray(n)
			for (thK in intArrayOf(SLOT_L_TH, SLOT_R_TH)) {
				if (thK !in activeSet) continue
				val qf = proc.qFilt[thK]!!
				val r0 = stand.rRaw0[thK]
				val thOk = proc.imuOk[thK]
				for (i in 0 until n) {
					if (thOk != null && !thOk[i]) continue
					val qo = i * 4
					IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
					val uy = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
					thTiltAvg[i] += acos(uy) * IkDefaults.RAD_TO_DEG
					thValidCnt[i]++
				}
			}
			for (i in 0 until n) {
				if (thValidCnt[i] > 0) thTiltAvg[i] /= thValidCnt[i].toDouble()
			}
		}
		for (i in 0 until n) {
			if (!proc.hmdOk[i]) continue
			val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			if (vxz > 0.35 && proc.hmdPos[i * 3 + 1].toDouble() >= stand.yHighP95 - 0.24 && thTiltAvg[i] < 25.0) {
				isUprightWalk[i] = true
			}
		}
	}
	for (k in proc.activeSlots) {
		val qf = proc.qFilt[k]!!
		val r0 = stand.rRaw0[k]
		val kOk = proc.imuOk[k]
		var pk = 0.0
		var sxxAct = 0.0
		var sxzAct = 0.0
		var szzAct = 0.0
		var nAct = 0
		var sxxAll = 0.0
		var sxzAll = 0.0
		var szzAll = 0.0
		var bestBoutPlan = 0.0
		var bSxx = 0.0
		var bSxz = 0.0
		var bSzz = 0.0
		var bPeak = 0.0
		var bCnt = 0
		for (i in 0 until n) {
			if (kOk != null && !kOk[i]) {
				gxBuf[i] = 0.0
				gzBuf[i] = 0.0
				tiltBuf[i] = -1.0
				if (bPeak >= 15.0 && bCnt >= 5) {
					IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
					val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
					if (bp > bestBoutPlan) bestBoutPlan = bp
				}
				bSxx = 0.0
				bSxz = 0.0
				bSzz = 0.0
				bPeak = 0.0
				bCnt = 0
				continue
			}
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtTmp, 0)
			val uy = rtTmp[4].coerceIn(-1.0, 1.0)
			val tilt = acos(uy) * IkDefaults.RAD_TO_DEG
			if (tilt > pk) pk = tilt
			val gx = rtTmp[3]
			val gz = rtTmp[5]
			gxBuf[i] = gx
			gzBuf[i] = gz
			tiltBuf[i] = tilt
			sxxAll += gx * gx
			sxzAll += gx * gz
			szzAll += gz * gz
			if (tilt >= 3.0) {
				sxxAct += gx * gx
				sxzAct += gx * gz
				szzAct += gz * gz
				nAct++
			}
			if (!isUprightWalk[i] && tilt >= 5.0) {
				if (tilt > bPeak) bPeak = tilt
				bSxx += gx * gx
				bSxz += gx * gz
				bSzz += gz * gz
				bCnt++
			} else {
				if (bPeak >= 15.0 && bCnt >= 5) {
					IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
					val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
					if (bp > bestBoutPlan) bestBoutPlan = bp
				}
				bSxx = 0.0
				bSxz = 0.0
				bSzz = 0.0
				bPeak = 0.0
				bCnt = 0
			}
		}
		if (bPeak >= 15.0 && bCnt >= 5) {
			IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
			val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
			if (bp > bestBoutPlan) bestBoutPlan = bp
		}
		peakTiltDeg[k] = pk
		if (bestBoutPlan > 0.0) {
			planarity[k] = bestBoutPlan
		} else {
			if (nAct >= 5) {
				IkMath.svd2x2ScatterInto(sxxAct, sxzAct, szzAct, scOut4)
			} else {
				IkMath.svd2x2ScatterInto(sxxAll, sxzAll, szzAll, scOut4)
			}
			planarity[k] = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
		}
		if (pk >= 10.0 && nAct >= 5) {
			val deepCut = 0.70 * pk
			var sxDeep = 0.0
			var szDeep = 0.0
			var nDeep = 0
			for (i in 0 until n) {
				if (tiltBuf[i] >= deepCut) {
					sxDeep += gxBuf[i]
					szDeep += gzBuf[i]
					nDeep++
				}
			}
			if (nDeep > 0) {
				val signNorm = hypot(sxDeep / nDeep, szDeep / nDeep)
				val rmsTilt = sqrt(max(0.0, (sxxAct + szzAct) / nAct))
				if (signNorm < max(0.08, 0.25 * rmsTilt)) {
					tiltSignCancelled[k] = true
				}
			}
		}
	}

	var walkFwdSamples = 0
	var squatBendFrames = 0
	for (i in 0 until n) {
		if (!proc.hmdOk[i]) continue
		val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
		if (vxz > 0.20) walkFwdSamples++
		val dy = stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()
		if (dy > 0.08 && max(sPlantL[i], sPlantR[i]) > 0.3) squatBendFrames++
	}
	return LowerDiagnosticsBundle(
		thTiltAvg = thTiltAvg,
		peakTiltDeg = peakTiltDeg,
		planarity = planarity,
		tiltSignCancelled = tiltSignCancelled,
		walkFwdSamples = walkFwdSamples,
		squatBendFrames = squatBendFrames,
	)
}

internal fun Solver.buildLowerBodyCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): LowerCoresetBundle {
	val n = proc.n
	// 2. Purely shin-driven planted score s_plant, shuffle mobility rate m_foot_rate, and rocker rate
	val sPlantL = DoubleArray(n)
	val sPlantR = DoubleArray(n)
	val mFootRateL = DoubleArray(n)
	val mFootRateR = DoubleArray(n)
	val rockRateL = DoubleArray(n)
	val rockRateR = DoubleArray(n)
	val legImuOkL = BooleanArray(n)
	val legImuOkR = BooleanArray(n)
	legImuOkL.fill(true)
	legImuOkR.fill(true)
	val dtWork = 1.0 / max(proc.fs, 1.0)
	computePlantedAndRockerRates(
		proc = proc,
		stand = stand,
		activeSet = activeSet,
		sPlantL = sPlantL,
		sPlantR = sPlantR,
		mFootRateL = mFootRateL,
		mFootRateR = mFootRateR,
		rockRateL = rockRateL,
		rockRateR = rockRateR,
		legImuOkL = legImuOkL,
		legImuOkR = legImuOkR,
	)

	val diag = computeLowerStreamDiagnostics(proc, stand, activeSet, sPlantL, sPlantR, rTmp, rtTmp)

	// Lower-body pose feature for FPS
	val lowerFeatureSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
		.filter { it in activeSet }.toIntArray()
	val hasCh = SLOT_CHEST in activeSet
	val dLow = lowerFeatureSlots.size + 1 + (if (hasCh) 2 else 0)
	val invScaleLow = 1.0 / sqrt((lowerFeatureSlots.size + 1).toDouble())
	val zLower = PoseCloud(n, dLow)
	for (si in lowerFeatureSlots.indices) {
		val k = lowerFeatureSlots[si]
		val qf = proc.qFilt[k]!!
		val r0 = stand.rRaw0[k]
		for (i in 0 until n) {
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			val rt11 = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
			zLower.axis[si][i] = acos(rt11) * invScaleLow
		}
	}
	for (i in 0 until n) {
		val base = lowerFeatureSlots.size
		zLower.axis[base][i] = ((stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()) / 0.35) * invScaleLow
		if (hasCh) {
			val qf = proc.qFilt[SLOT_CHEST]!!
			val r0 = stand.rRaw0[SLOT_CHEST]
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			val rt01 = rTmp[0] * r0[3] + rTmp[1] * r0[4] + rTmp[2] * r0[5]
			val rt21 = rTmp[6] * r0[3] + rTmp[7] * r0[4] + rTmp[8] * r0[5]
			zLower.axis[base + 1][i] = 0.15 * rt01 * invScaleLow
			zLower.axis[base + 2][i] = 0.15 * rt21 * invScaleLow
		}
	}
	val lowerImuOk = buildLowerValidImuMask(proc, activeSet)
	val hasAnyShin = SLOT_L_SH in activeSet || SLOT_R_SH in activeSet
	val sLowerValid = DoubleArray(n)
	for (i in 0 until n) {
		if (!proc.hmdOk[i] || !lowerImuOk[i]) {
			sPlantL[i] = 0.0
			sPlantR[i] = 0.0
			sLowerValid[i] = 0.0
		} else if (hasAnyShin) {
			sLowerValid[i] = max(sPlantL[i], sPlantR[i])
		} else {
			sLowerValid[i] = 1.0
		}
	}
	val lowFps = fpsWhiteBalls(zLower, sLowerValid, h = 0.055, maxBalls = 220)

	// Guarantee stand anchor i0 is represented in lower coreset
	var lowerIdx = lowFps.idx
	var lowerW = lowFps.w
	if (lowerIdx.none { it == stand.i0 }) {
		val ins = lowerIdx.binarySearch(stand.i0).let { if (it < 0) -(it + 1) else it }
		val newIdx = IntArray(lowerIdx.size + 1)
		val newW = DoubleArray(lowerW.size + 1)
		System.arraycopy(lowerIdx, 0, newIdx, 0, ins)
		System.arraycopy(lowerW, 0, newW, 0, ins)
		newIdx[ins] = stand.i0
		newW[ins] = 1.0
		System.arraycopy(lowerIdx, ins, newIdx, ins + 1, lowerIdx.size - ins)
		System.arraycopy(lowerW, ins, newW, ins + 1, lowerW.size - ins)
		lowerIdx = newIdx
		lowerW = newW
	}
	val mLower = lowerIdx.size

	// Prefix-sum transition variance foot_Q[m] [m^2]
	val footQL = DoubleArray(max(0, mLower - 1)) { 1e-4 }
	val footQR = DoubleArray(max(0, mLower - 1)) { 1e-4 }
	if (mLower > 1) {
		val csumL = DoubleArray(n + 1)
		val csumR = DoubleArray(n + 1)
		val csumRockL = DoubleArray(n + 1)
		val csumRockR = DoubleArray(n + 1)
		val csumBadL = IntArray(n + 1)
		val csumBadR = IntArray(n + 1)
		for (i in 0 until n) {
			csumL[i + 1] = csumL[i] + mFootRateL[i] * dtWork
			csumR[i + 1] = csumR[i] + mFootRateR[i] * dtWork
			csumRockL[i + 1] = csumRockL[i] + rockRateL[i] * dtWork
			csumRockR[i + 1] = csumRockR[i] + rockRateR[i] * dtWork
			csumBadL[i + 1] = csumBadL[i] + (if (proc.hmdOk[i] && legImuOkL[i]) 0 else 1)
			csumBadR[i + 1] = csumBadR[i] + (if (proc.hmdOk[i] && legImuOkR[i]) 0 else 1)
		}
		for (m in 0 until mLower - 1) {
			val iA = lowerIdx[m]
			val iB = lowerIdx[m + 1]
			val dtL = max(proc.tSec[iB] - proc.tSec[iA], dtWork)
			val sL = max(0.0, csumL[iB] - csumL[iA])
			val sR = max(0.0, csumR[iB] - csumR[iA])
			val rockL = max(0.0, csumRockL[iB] - csumRockL[iA])
			val rockR = max(0.0, csumRockR[iB] - csumRockR[iA])
			val gapBreakQL = if (csumBadL[iB] > csumBadL[iA]) 4.0 else 0.0
			val gapBreakQR = if (csumBadR[iB] > csumBadR[iA]) 4.0 else 0.0
			footQL[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sL + rockL + gapBreakQL
			footQR[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sR + rockR + gapBreakQR
		}
	}

	// Extract FP64 lower chain arrays
	val lowerT = DoubleArray(mLower) { proc.tSec[lowerIdx[it]] }
	val lowerSpL = DoubleArray(mLower) { sPlantL[lowerIdx[it]] }
	val lowerSpR = DoubleArray(mLower) { sPlantR[lowerIdx[it]] }
	val pHmdLower = DoubleArray(mLower * 3)
	val rHmdLower = DoubleArray(mLower * 9)
	val vHmdLowerXZ = DoubleArray(mLower)
	val vHmdLowerY = DoubleArray(mLower)
	for (m in 0 until mLower) {
		val f = lowerIdx[m]
		pHmdLower[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
		pHmdLower[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
		pHmdLower[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
		IkMath.quatToMat3(
			proc.hmdQuat[f * 4 + 0].toDouble(),
			proc.hmdQuat[f * 4 + 1].toDouble(),
			proc.hmdQuat[f * 4 + 2].toDouble(),
			proc.hmdQuat[f * 4 + 3].toDouble(),
			rHmdLower,
			m * 9,
		)
		vHmdLowerXZ[m] = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
		vHmdLowerY[m] = abs(proc.hmdVel[f * 3 + 1].toDouble())
	}
	val rtLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val wLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	for (k in proc.activeSlots) {
		val rtk = DoubleArray(mLower * 9)
		val wk = DoubleArray(mLower * 3)
		val qf = proc.qFilt[k]!!
		val wf = proc.wFilt[k]!!
		val r0 = stand.rRaw0[k]
		for (m in 0 until mLower) {
			val f = lowerIdx[m]
			val qo = f * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtk, m * 9)
			wk[m * 3 + 0] = wf[f * 3 + 0].toDouble()
			wk[m * 3 + 1] = wf[f * 3 + 1].toDouble()
			wk[m * 3 + 2] = wf[f * 3 + 2].toDouble()
		}
		rtLower[k] = rtk
		wLower[k] = wk
	}
	return LowerCoresetBundle(
		mLower = mLower,
		lowerIdx = lowerIdx,
		lowerT = lowerT,
		lowerW = lowerW,
		lowerSpL = lowerSpL,
		lowerSpR = lowerSpR,
		footQL = footQL,
		footQR = footQR,
		pHmdLower = pHmdLower,
		rHmdLower = rHmdLower,
		vHmdLowerXZ = vHmdLowerXZ,
		vHmdLowerY = vHmdLowerY,
		rtLower = rtLower,
		wLower = wLower,
		diag = diag,
	)
}

internal fun Solver.buildArmCoresets(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	rTmp: DoubleArray,
): ArmCoresetBundle {
	val n = proc.n
	// 3. Independent arm coresets (L_UA, R_UA + controllers)
	val arms = ArrayList<ArmCoresetData>(2)
	var totalArmFrames = 0
	val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
	val chOkA = proc.imuOk[SLOT_CHEST]
	for (sideIdx in 0 until 2) {
		val uaK = uaSlots[sideIdx]
		if (uaK !in activeSet || SLOT_CHEST !in activeSet) continue
		val cp = proc.ctrlPos[sideIdx] ?: continue
		val cv = DoubleArray(n)
		var cvSum = 0.0
		val uaOkA = proc.imuOk[uaK]
		for (i in 0 until n) {
			if (proc.ctrlValid[sideIdx][i] &&
				proc.hmdOk[i] &&
				(chOkA == null || chOkA[i]) &&
				(uaOkA == null || uaOkA[i])
			) {
				cv[i] = 1.0
				cvSum += 1.0
			}
		}
		if (cvSum < 25.0) continue
		totalArmFrames += cvSum.toInt()
		val zArm = PoseCloud(n, 6)
		val invS2 = 1.0 / sqrt(2.0)
		val qCh = proc.qFilt[SLOT_CHEST]!!
		val r0Ch = stand.rRaw0[SLOT_CHEST]
		val qUa = proc.qFilt[uaK]!!
		val r0Ua = stand.rRaw0[uaK]
		for (i in 0 until n) {
			val qo = i * 4
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			val rtCh11 = (rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]).coerceIn(-1.0, 1.0)
			IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
			val rtUa11 = (rTmp[3] * r0Ua[3] + rTmp[4] * r0Ua[4] + rTmp[5] * r0Ua[5]).coerceIn(-1.0, 1.0)
			val dx = (cp[i * 3 + 0] - proc.hmdPos[i * 3 + 0]).toDouble() / 0.45
			val dy = (cp[i * 3 + 1] - proc.hmdPos[i * 3 + 1]).toDouble() / 0.45
			val dz = (cp[i * 3 + 2] - proc.hmdPos[i * 3 + 2]).toDouble() / 0.45
			zArm.axis[0][i] = acos(rtUa11) * invS2
			zArm.axis[1][i] = acos(rtCh11) * invS2
			zArm.axis[2][i] = sqrt(dx * dx + dy * dy + dz * dz) * invS2
			zArm.axis[3][i] = dx * invS2
			zArm.axis[4][i] = dy * invS2
			zArm.axis[5][i] = dz * invS2
		}
		val aFpsRaw = fpsWhiteBalls(zArm, cv, h = 0.14, maxBalls = 160)
		val aFps = stratifyArmFpsIfSaturated(
			aFpsRaw = aFpsRaw,
			zArm = zArm,
			n = n,
			cv = cv,
			cp = cp,
			hmdPos = proc.hmdPos,
			yStandHmd = stand.yStandHmd,
		)
		val ma = aFps.idx.size
		val tArm = DoubleArray(ma)
		val pHmdA = DoubleArray(ma * 3)
		val rHmdA = DoubleArray(ma * 9)
		val pHandA = DoubleArray(ma * 3)
		val rtChA = DoubleArray(ma * 9)
		val rtUaA = DoubleArray(ma * 9)
		val qHpA = if (SLOT_HIP in activeSet) proc.qFilt[SLOT_HIP] else null
		val hasRtHipA = qHpA != null
		val rtHipA = if (hasRtHipA) DoubleArray(ma * 9) else null
		val r0HpA = if (hasRtHipA) stand.rRaw0[SLOT_HIP] else null
		val qWaA = if (SLOT_WAIST in activeSet) proc.qFilt[SLOT_WAIST] else null
		val hasRtWaA = qWaA != null
		val rtWaA = if (hasRtWaA) DoubleArray(ma * 9) else null
		val r0WaA = if (hasRtWaA) stand.rRaw0[SLOT_WAIST] else null
		val rotUsable = proc.hasHandRotInput && proc.ctrlRotUsable[sideIdx] && proc.ctrlRot[sideIdx] != null
		val rHandA = if (rotUsable) DoubleArray(ma * 9) else null
		val nrA = if (rotUsable) BooleanArray(ma) else null
		val cRot = if (rotUsable) proc.ctrlRot[sideIdx]!! else null
		val cNr = if (rotUsable) proc.ctrlNeedReset[sideIdx] else null
		for (m in 0 until ma) {
			val f = aFps.idx[m]
			tArm[m] = proc.tSec[f]
			val po = f * 3
			val qo = f * 4
			pHmdA[m * 3 + 0] = proc.hmdPos[po + 0].toDouble()
			pHmdA[m * 3 + 1] = proc.hmdPos[po + 1].toDouble()
			pHmdA[m * 3 + 2] = proc.hmdPos[po + 2].toDouble()
			pHandA[m * 3 + 0] = cp[po + 0].toDouble()
			pHandA[m * 3 + 1] = cp[po + 1].toDouble()
			pHandA[m * 3 + 2] = cp[po + 2].toDouble()
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rHmdA,
				m * 9,
			)
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtChA, m * 9)
			IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0Ua, 0, rtUaA, m * 9)
			if (rtHipA != null && qHpA != null && r0HpA != null) {
				IkMath.quatToMat3(qHpA[qo].toDouble(), qHpA[qo + 1].toDouble(), qHpA[qo + 2].toDouble(), qHpA[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0HpA, 0, rtHipA, m * 9)
			}
			if (rtWaA != null && qWaA != null && r0WaA != null) {
				IkMath.quatToMat3(qWaA[qo].toDouble(), qWaA[qo + 1].toDouble(), qWaA[qo + 2].toDouble(), qWaA[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0WaA, 0, rtWaA, m * 9)
			}
			if (rHandA != null && cRot != null && nrA != null) {
				IkMath.quatToMat3(
					cRot[qo + 0].toDouble(),
					cRot[qo + 1].toDouble(),
					cRot[qo + 2].toDouble(),
					cRot[qo + 3].toDouble(),
					rHandA,
					m * 9,
				)
				nrA[m] = if (cNr != null && f < cNr.size) cNr[f] else true
			}
		}
		arms.add(
			ArmCoresetData(
				side = sideIdx,
				sign = if (sideIdx == 0) -1.0 else 1.0,
				slot = uaK,
				m = ma,
				tSec = tArm,
				w = aFps.w,
				pHmd = pHmdA,
				rHmd = rHmdA,
				pHand = pHandA,
				rtCh = rtChA,
				rtUa = rtUaA,
				rHand = rHandA,
				needReset = nrA,
				handRotUsable = rotUsable,
				usesWristPos = false,
				armIdx = aFps.idx.copyOf(),
				hasRtHip = hasRtHipA,
				rtHip = rtHipA,
				hasRtWa = hasRtWaA,
				rtWa = rtWaA,
				damperGain = DoubleArray(ma) { 1.0 },
			),
		)
	}
	return ArmCoresetBundle(
		arms = arms,
		totalArmFrames = totalArmFrames,
	)
}

private fun Solver.stratifyArmFpsIfSaturated(
	aFpsRaw: FpsResult,
	zArm: PoseCloud,
	n: Int,
	cv: DoubleArray,
	cp: FloatArray,
	hmdPos: FloatArray,
	yStandHmd: Double,
): FpsResult {
	val aIdx = aFpsRaw.idx
	if (aIdx.size < 160) return aFpsRaw
	val standH = max(1.10, yStandHmd)
	val bentMask = BooleanArray(n)
	var nBentAll = 0
	var nRestAll = 0
	for (i in 0 until n) {
		if (cv[i] <= 0.0) continue
		val po = i * 3
		val dxSh = cp[po + 0].toDouble() - hmdPos[po + 0].toDouble()
		val dySh = cp[po + 1].toDouble() - (hmdPos[po + 1].toDouble() - 0.14 * standH)
		val dzSh = cp[po + 2].toDouble() - hmdPos[po + 2].toDouble()
		val dRel = sqrt(dxSh * dxSh + dySh * dySh + dzSh * dzSh) / standH
		if (dRel < 0.38) {
			bentMask[i] = true
			nBentAll++
		} else {
			nRestAll++
		}
	}
	var nBentSel = 0
	for (k in aIdx.indices) {
		if (bentMask[aIdx[k]]) nBentSel++
	}
	if (nBentSel >= 32 || nBentAll <= 0 || nRestAll <= 0) return aFpsRaw
	val cvBent = DoubleArray(n)
	val cvRest = DoubleArray(n)
	for (i in 0 until n) {
		if (cv[i] > 0.0) {
			if (bentMask[i]) cvBent[i] = 1.0 else cvRest[i] = 1.0
		}
	}
	val fpsB = fpsWhiteBalls(zArm, cvBent, h = 0.14, maxBalls = 40)
	val remBalls = max(1, 160 - fpsB.idx.size)
	val fpsR = fpsWhiteBalls(zArm, cvRest, h = 0.14, maxBalls = remBalls)
	val nB = fpsB.idx.size
	val nR = fpsR.idx.size
	val tot = nB + nR
	val mergedIdx = IntArray(tot)
	val mergedW = DoubleArray(tot)
	System.arraycopy(fpsB.idx, 0, mergedIdx, 0, nB)
	System.arraycopy(fpsR.idx, 0, mergedIdx, nB, nR)
	System.arraycopy(fpsB.w, 0, mergedW, 0, nB)
	System.arraycopy(fpsR.w, 0, mergedW, nB, nR)
	for (i in 1 until tot) {
		val keyIdx = mergedIdx[i]
		val keyW = mergedW[i]
		var j = i - 1
		while (j >= 0 && mergedIdx[j] > keyIdx) {
			mergedIdx[j + 1] = mergedIdx[j]
			mergedW[j + 1] = mergedW[j]
			j--
		}
		mergedIdx[j + 1] = keyIdx
		mergedW[j + 1] = keyW
	}
	return FpsResult(mergedIdx, mergedW, fpsB.nEff + fpsR.nEff)
}

internal fun Solver.computeTorsoYawTravelDeg(proc: PreprocessedStream): Double {
	val n = proc.n
	if (n < 2) return 0.0
	var wArr: FloatArray? = null
	var okArr: BooleanArray? = null
	val candidates = intArrayOf(SLOT_CHEST, SLOT_HIP, SLOT_WAIST)
	for (sl in candidates) {
		val wf = proc.wFilt[sl]
		val ok = proc.imuOk[sl]
		if (wf != null && ok != null) {
			wArr = wf
			okArr = ok
			break
		}
	}
	val wUse = wArr ?: proc.hmdW
	val okUse = okArr ?: proc.hmdOk
	val tSec = proc.tSec
	var sumRad = 0.0
	for (i in 1 until n) {
		if (!okUse[i - 1] || !okUse[i]) continue
		val dt = tSec[i] - tSec[i - 1]
		if (!dt.isFinite() || dt <= 0.0 || dt > 0.15) continue
		val wy = wUse[i * 3 + 1].toDouble()
		if (!wy.isFinite()) continue
		sumRad += abs(wy) * dt
	}
	return sumRad * IkDefaults.RAD_TO_DEG
}

internal fun Solver.buildSvfExcitedCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	thTiltAvg: DoubleArray,
): SvfCoresetBundle {
	val n = proc.n
	val wChArr = proc.wFilt[SLOT_CHEST]
	// 4. zpSVF4 excited motion coreset
	val accelSlots = proc.activeSlots.filter { proc.slotHasAccel[it] && proc.aFilt[it] != null }
	val evidence = IntArray(n)
	for (k in accelSlots) {
		val valid = proc.accelOk[k]!!
		for (i in 0 until n) if (valid[i]) evidence[i] = evidence[i] or (1 shl k)
	}
	val sExc = DoubleArray(n)
	val zSvf = PoseCloud(n, 7)
	val invS3 = 1.0 / sqrt(3.0)
	val anTmp = DoubleArray(max(1, accelSlots.size))
	val wnTmp = DoubleArray(proc.activeSlots.size)
	for (i in 0 until n) {
		val po = i * 3
		if (!proc.hmdOk[i] || evidence[i] == 0) continue
		var na = 0
		var nw = 0
		for (k in proc.activeSlots) {
			if (proc.imuOk[k]!![i]) {
				val w = proc.wFilt[k]!!
				wnTmp[nw++] = sqrt(w[po] * w[po] + w[po + 1] * w[po + 1] + w[po + 2] * w[po + 2]).toDouble()
			}
			if ((evidence[i] and (1 shl k)) != 0) {
				val a = proc.aFilt[k]!!
				anTmp[na++] = sqrt(a[po] * a[po] + a[po + 1] * a[po + 1] + a[po + 2] * a[po + 2]).toDouble()
			}
		}
		IkMath.sortInPlace(anTmp, na)
		IkMath.sortInPlace(wnTmp, nw)
		val excA = IkMath.percentileSorted(anTmp, na, 75.0)
		val excW = IkMath.percentileSorted(wnTmp, nw, 75.0)
		sExc[i] =
			((excA * excA) / (excA * excA + 0.35 * 0.35)) * 0.7 + ((excW * excW) / (excW * excW + 0.80 * 0.80)) * 0.3
		val ahx = proc.hmdAcc[po + 0].toDouble()
		val ahy = proc.hmdAcc[po + 1].toDouble()
		val ahz = proc.hmdAcc[po + 2].toDouble()
		val ahn = sqrt(ahx * ahx + ahy * ahy + ahz * ahz) + 0.3
		zSvf.axis[0][i] = (ahx / ahn) * invS3
		zSvf.axis[1][i] = (ahy / ahn) * invS3
		zSvf.axis[2][i] = (ahz / ahn) * invS3
		if (wChArr != null && proc.imuOk[SLOT_CHEST]!![i]) {
			val wcx = wChArr[po + 0].toDouble()
			val wcy = wChArr[po + 1].toDouble()
			val wcz = wChArr[po + 2].toDouble()
			val wcn = sqrt(wcx * wcx + wcy * wcy + wcz * wcz) + 0.3
			zSvf.axis[3][i] = (wcx / wcn) * invS3
			zSvf.axis[4][i] = (wcy / wcn) * invS3
			zSvf.axis[5][i] = (wcz / wcn) * invS3
		}
		zSvf.axis[6][i] = tanh(excA / 2.0) * invS3
	}
	val svfFps = fpsWhiteBalls(zSvf, sExc, h = 0.22, maxBalls = 180)
	val mSvf = svfFps.idx.size
	val svfT = DoubleArray(mSvf) { proc.tSec[svfFps.idx[it]] }
	val svfIsWalk = BooleanArray(mSvf) { m ->
		val f = svfFps.idx[m]
		val vxz = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
		proc.hmdOk[f] && vxz > 0.20 && thTiltAvg[f] < 35.0
	}
	val rHmdSvf = DoubleArray(mSvf * 9)
	val kHmdSvf = DoubleArray(mSvf * 9)
	val aHmdSvf = DoubleArray(mSvf * 3)
	sliceHmdKAndA(proc, svfFps.idx, rHmdSvf, kHmdSvf, aHmdSvf)
	val aSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val ktSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val rtSvfTmp = DoubleArray(mSvf * 9)
	for (k in proc.activeSlots) {
		checkCalculation()
		val kt = DoubleArray(mSvf * 9)
		val ak = DoubleArray(mSvf * 3)
		sliceSlotMatricesAndK(proc, k, svfFps.idx, rRaw0 = stand.rRaw0[k], outR = rtSvfTmp, outK = kt, outA = ak)
		aSvf[k] = ak
		ktSvf[k] = kt
	}
	return SvfCoresetBundle(
		mSvf = mSvf,
		svfT = svfT,
		svfW = svfFps.w,
		aHmdSvf = aHmdSvf,
		kHmdSvf = kHmdSvf,
		aSvf = aSvf,
		ktSvf = ktSvf,
		svfValid = IntArray(mSvf) { evidence[svfFps.idx[it]] },
		svfIsWalk = svfIsWalk,
	)
}

internal fun Solver.buildChainCoresets(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
): ChainCoresets {
	val activeSet = proc.activeSlots.toSet()
	val rTmp = DoubleArray(9)
	val rtTmp = DoubleArray(9)

	val head = buildHeadNeckCoreset(proc, stand, activeSet, rTmp, rtTmp)
	val lower = buildLowerBodyCoreset(proc, stand, activeSet, rTmp, rtTmp)
	val arm = buildArmCoresets(proc, stand, activeSet, rTmp)
	val svf = buildSvfExcitedCoreset(proc, stand, lower.diag.thTiltAvg)

	return ChainCoresets(
		mHead = head.mHead,
		headW = head.headW,
		headEp = head.headEp,
		pHmdHead = head.pHmdHead,
		rHmdHead = head.rHmdHead,
		headTurnFrames = head.headTurnFrames,
		mLower = lower.mLower,
		lowerIdx = lower.lowerIdx,
		lowerT = lower.lowerT,
		lowerW = lower.lowerW,
		lowerSpL = lower.lowerSpL,
		lowerSpR = lower.lowerSpR,
		footQL = lower.footQL,
		footQR = lower.footQR,
		pHmdLower = lower.pHmdLower,
		rHmdLower = lower.rHmdLower,
		vHmdLowerXZ = lower.vHmdLowerXZ,
		vHmdLowerY = lower.vHmdLowerY,
		rtLower = lower.rtLower,
		wLower = lower.wLower,
		squatBendFrames = lower.diag.squatBendFrames,
		arms = arm.arms,
		totalArmFrames = arm.totalArmFrames,
		mSvf = svf.mSvf,
		svfT = svf.svfT,
		svfW = svf.svfW,
		aHmdSvf = svf.aHmdSvf,
		kHmdSvf = svf.kHmdSvf,
		aSvf = svf.aSvf,
		ktSvf = svf.ktSvf,
		svfValid = svf.svfValid,
		svfIsWalk = svf.svfIsWalk,
		peakTiltDeg = lower.diag.peakTiltDeg,
		planarity = lower.diag.planarity,
		tiltSignCancelled = lower.diag.tiltSignCancelled,
		walkFwdSamples = lower.diag.walkFwdSamples,
		headT = head.headT,
		hasRtHead = head.hasRtHead,
		rtHead = head.rtHead,
	)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.GAP_RESET_S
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
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.math.tanh
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

// -----------------------------------------------------------------------
// O(M) Thomas Tridiagonal VarPro foot-anchor elimination
// -----------------------------------------------------------------------

internal class TridiagVarPro(
	val m: Int,
	val lam: DoubleArray,
	val sqrtLam: DoubleArray,
	val kap: DoubleArray,
	val sqrtKap: DoubleArray,
	val off: DoubleArray,
	val invD: DoubleArray,
	val cp: DoubleArray,
) {
	fun solveXZ(
		px: DoubleArray,
		pz: DoubleArray,
		cxOut: DoubleArray,
		czOut: DoubleArray,
		yxWork: DoubleArray,
		yzWork: DoubleArray,
	) {
		if (m <= 0) return
		if (m == 1) {
			cxOut[0] = px[0]
			czOut[0] = pz[0]
			return
		}
		yxWork[0] = lam[0] * px[0] * invD[0]
		yzWork[0] = lam[0] * pz[0] * invD[0]
		for (i in 1 until m) {
			val o = off[i - 1]
			val id = invD[i]
			yxWork[i] = (lam[i] * px[i] - o * yxWork[i - 1]) * id
			yzWork[i] = (lam[i] * pz[i] - o * yzWork[i - 1]) * id
		}
		cxOut[m - 1] = yxWork[m - 1]
		czOut[m - 1] = yzWork[m - 1]
		for (i in m - 2 downTo 0) {
			val cpi = cp[i]
			cxOut[i] = yxWork[i] - cpi * cxOut[i + 1]
			czOut[i] = yzWork[i] - cpi * czOut[i + 1]
		}
	}

	fun evalCostXZ(
		px: DoubleArray,
		pz: DoubleArray,
		cx: DoubleArray,
		cz: DoubleArray,
		yx: DoubleArray,
		yz: DoubleArray,
	): Double {
		if (m <= 0) return 0.0
		solveXZ(px, pz, cx, cz, yx, yz)
		var cost = 0.0
		var totW = 1e-9
		for (i in 0 until m) {
			val dx = px[i] - cx[i]
			val dz = pz[i] - cz[i]
			val li = lam[i]
			cost += li * (dx * dx + dz * dz)
			totW += li
		}
		for (i in 0 until m - 1) {
			val dx = cx[i + 1] - cx[i]
			val dz = cz[i + 1] - cz[i]
			cost += kap[i] * (dx * dx + dz * dz)
		}
		return cost / totW
	}

	companion object {
		fun factor(lamIn: DoubleArray, kapIn: DoubleArray): TridiagVarPro {
			val m = lamIn.size
			val lam = DoubleArray(m) { max(0.0, lamIn[it]) }
			val sqrtLam = DoubleArray(m) { sqrt(lam[it]) }
			val kapLen = max(0, m - 1)
			val kap = DoubleArray(kapLen) { max(1e-9, kapIn[it]) }
			val sqrtKap = DoubleArray(kapLen) { sqrt(kap[it]) }
			if (m <= 1) {
				return TridiagVarPro(
					m = m,
					lam = lam,
					sqrtLam = sqrtLam,
					kap = kap,
					sqrtKap = sqrtKap,
					off = DoubleArray(0),
					invD = DoubleArray(m) { 1.0 },
					cp = DoubleArray(0),
				)
			}
			val d = DoubleArray(m) { lam[it] + 1e-9 }
			for (i in 0 until m - 1) {
				d[i] += kap[i]
				d[i + 1] += kap[i]
			}
			val off = DoubleArray(m - 1) { -kap[it] }
			val invD = DoubleArray(m)
			val cp = DoubleArray(m - 1)
			invD[0] = 1.0 / d[0]
			cp[0] = off[0] * invD[0]
			for (i in 1 until m) {
				val denom = d[i] - off[i - 1] * cp[i - 1]
				invD[i] = 1.0 / max(denom, 1e-12)
				if (i < m - 1) cp[i] = off[i] * invD[i]
			}
			return TridiagVarPro(m, lam, sqrtLam, kap, sqrtKap, off, invD, cp)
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
	var pHandRaw: DoubleArray? = null, // m * 3 unprojected controller position before wrist projection
	// Optional 1.5 Hz zpSVF4 rigid-elbow acceleration channel (Ch A, arms only)
	val hasChA: Boolean = false,
	val chAAHmd: DoubleArray? = null, // m * 3
	val chAKHmd: DoubleArray? = null, // m * 9
	val chAKCh: DoubleArray? = null, // m * 9
	val chAKUa: DoubleArray? = null, // m * 9
	val chAACtrl: DoubleArray? = null, // m * 3
	val chAKCtrl: DoubleArray? = null, // m * 9 (optional when ctrlRotUsable)
	val chAValid: BooleanArray? = null, // m
	val chAUCtrlEl: DoubleArray = DoubleArray(3), // frozen outer-loop unit vector grip -> elbow in ctrl frame
	val chACtrlElVec: DoubleArray = DoubleArray(3), // frozen outer-loop weighted mean R_ctrl^T * (pElbow - pRaw) in ctrl frame for rigid grips
	val chAUseRot: Boolean = false,
	var chACtrlIsWrist: Boolean = false, // true when raw chAACtrl is an optical wrist center (lever = lLa, not dEffCtrl)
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
	// Band-2 linear 2x zpButter2 (4.2 Hz, 8th-order) R5 slice for post-convergence strap polish & observability
	val aStrap: Array<DoubleArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x (mSvf * 3)
	val ktStrap: Array<DoubleArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x (mSvf * 9)
	// Per-side planted-stance score & upright shin Y at svfIdx (for v5 ankle-to-knee accel; ~2.8 KB)
	val svfSpL: FloatArray = FloatArray(0),
	val svfSpR: FloatArray = FloatArray(0),
	val svfShYL: FloatArray = FloatArray(0),
	val svfShYR: FloatArray = FloatArray(0),
	// Diagnostics computed before releasing full stream
	val peakTiltDeg: DoubleArray,
	val planarity: DoubleArray,
	val tiltSignCancelled: BooleanArray,
	val walkFwdSamples: Int,
	val headT: DoubleArray = DoubleArray(0),
	val hasRtHead: BooleanArray = BooleanArray(MAX_BODY_SLOTS),
	val rtHead: Array<DoubleArray?> = arrayOfNulls(MAX_BODY_SLOTS),
)

internal const val SVF_HMD_TAIL_MASK_BIT = 1 shl 16

internal fun ChainCoresets.observed(i: Int, parent: Int, child: Int): Boolean {
	val mask = svfValid[i]
	return (mask and (1 shl child)) != 0 &&
		(if (parent < 0) (mask and SVF_HMD_TAIL_MASK_BIT) == 0 else (mask and (1 shl parent)) != 0)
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
	IkMath.quatToMat3F(qf, frame * 4, rTmp, 0)
	return (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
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
		if (!dt.isFinite() || dt <= 0.0 || dt > GAP_RESET_S) continue
		val wy = wUse[i * 3 + 1].toDouble()
		if (!wy.isFinite()) continue
		sumRad += abs(wy) * dt
	}
	return sumRad * IkDefaults.RAD_TO_DEG
}

private fun fpsWhiteBalls(
	z: PoseCloud,
	validW: DoubleArray,
	h: Double,
	maxBalls: Int,
	vectorColMask: Int = 0,
): FpsResult {
	val n = z.n
	val d = z.d
	var m = 0
	for (i in 0 until n) if (validW[i] > 0.04) m++
	if (m == 0) return FpsResult(IntArray(0), DoubleArray(0), 0.0)
	val good = IntArray(m)
	var count = 0
	for (i in 0 until n) if (validW[i] > 0.04) good[count++] = i

	if (m <= 1) {
		val w = doubleArrayOf(validW[good[0]])
		return FpsResult(good, w, w[0])
	}

	// Component-wise median on scalar columns, sample mean on rotated 2D horizontal vector pairs
	// (`vectorColMask`) so the start ball center is strictly SO(2)-equivariant under world/tracker left-yaw.
	val med = DoubleArray(d)
	val colBuf = DoubleArray(m)
	for (c in 0 until d) {
		if ((vectorColMask and (1 shl c)) != 0) {
			var sum = 0.0
			for (i in 0 until m) sum += z.axis[c][good[i]]
			med[c] = sum / m.toDouble()
		} else {
			for (i in 0 until m) colBuf[i] = z.axis[c][good[i]]
			med[c] = IkMath.medianInPlace(colBuf, m)
		}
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

private const val MAX_ALL_LOWER_FRAMES = 2400
private const val MAX_ALL_HEAD_FRAMES = 2400

private fun buildLowerBodyAllCleanFrames(
	z: PoseCloud,
	validW: DoubleArray,
	standI0: Int,
	h: Double,
	vectorColMask: Int,
): FpsResult {
	val n = z.n
	val d = z.d
	var candTotal = 0
	for (i in 0 until n) if (validW[i] > 0.18) candTotal++
	val stride = if (candTotal > MAX_ALL_LOWER_FRAMES) {
		(candTotal + MAX_ALL_LOWER_FRAMES - 1) / MAX_ALL_LOWER_FRAMES
	} else {
		1
	}
	var m = 0
	var candSeen = 0
	for (i in 0 until n) {
		if (validW[i] > 0.18) {
			if (stride <= 1 || (candSeen % stride) == 0 || i == standI0) m++
			candSeen++
		}
	}
	if (m == 0) {
		val idx = intArrayOf(standI0)
		val w = doubleArrayOf(0.05)
		return FpsResult(idx, w, 0.05)
	}
	val validIdx = IntArray(m)
	val s = DoubleArray(m)
	var count = 0
	candSeen = 0
	for (i in 0 until n) {
		if (validW[i] > 0.18) {
			if (stride <= 1 || (candSeen % stride) == 0 || i == standI0) {
				validIdx[count] = i
				s[count] = validW[i]
				count++
			}
			candSeen++
		}
	}
	// Flatten valid feature rows into row-major array for cache-friendly symmetric KDE
	val feat = DoubleArray(m * d)
	for (i in 0 until m) {
		val g = validIdx[i]
		val base = i * d
		for (c in 0 until d) feat[base + c] = z.axis[c][g]
	}
	val h2 = h * h
	val invTwoH2 = 1.0 / (2.0 * h2)
	val d2Cut = 25.0 * h2
	val rho = s.copyOf()
	for (i in 0 until m) {
		if ((i and 255) == 0) checkCalculation()
		val bi = i * d
		val si = s[i]
		var rhoI = rho[i]
		for (j in (i + 1) until m) {
			val bj = j * d
			var d2 = 0.0
			for (c in 0 until d) {
				val diff = feat[bi + c] - feat[bj + c]
				d2 += diff * diff
			}
			if (d2 <= d2Cut) {
				val wK = exp(-d2 * invTwoH2)
				rhoI += s[j] * wK
				rho[j] += si * wK
			}
		}
		rho[i] = rhoI
	}
	val baseSumW = fpsWhiteBalls(z, validW, h = 0.055, maxBalls = 220, vectorColMask = vectorColMask).nEff
	val rawW = DoubleArray(m) { i -> s[i] / (rho[i] + 1.5) }
	var rawSumW = 0.0
	for (i in 0 until m) rawSumW += rawW[i]
	val effScale = if (rawSumW > 1e-12 && baseSumW.isFinite() && baseSumW > 1e-12) {
		baseSumW / rawSumW
	} else {
		1.0
	}
	val wBal = DoubleArray(m) { i ->
		(rawW[i] * effScale).coerceIn(1e-4, 10.0)
	}
	var idx = validIdx
	var w = wBal
	val pos = idx.binarySearch(standI0)
	if (pos < 0) {
		val ins = -(pos + 1)
		val newIdx = IntArray(idx.size + 1)
		val newW = DoubleArray(w.size + 1)
		System.arraycopy(idx, 0, newIdx, 0, ins)
		System.arraycopy(w, 0, newW, 0, ins)
		newIdx[ins] = standI0
		newW[ins] = 0.05
		System.arraycopy(idx, ins, newIdx, ins + 1, idx.size - ins)
		System.arraycopy(w, ins, newW, ins + 1, w.size - ins)
		idx = newIdx
		w = newW
	}
	var sumW = 0.0
	for (i in w.indices) sumW += w[i]
	return FpsResult(idx, w, sumW)
}

private fun buildHeadNeckAllCleanFrames(
	z: PoseCloud,
	validW: DoubleArray,
	standI0: Int,
	h: Double,
): FpsResult {
	val n = z.n
	val d = z.d
	var candTotal = 0
	for (i in 0 until n) if (validW[i] > 0.18) candTotal++
	val stride = if (candTotal > MAX_ALL_HEAD_FRAMES) {
		(candTotal + MAX_ALL_HEAD_FRAMES - 1) / MAX_ALL_HEAD_FRAMES
	} else {
		1
	}
	var m = 0
	var candSeen = 0
	for (i in 0 until n) {
		if (validW[i] > 0.18) {
			if (stride <= 1 || (candSeen % stride) == 0 || i == standI0) m++
			candSeen++
		}
	}
	if (m == 0) {
		val idx = intArrayOf(standI0)
		val w = doubleArrayOf(0.05)
		return FpsResult(idx, w, 0.05)
	}
	val validIdx = IntArray(m)
	val s = DoubleArray(m)
	var count = 0
	candSeen = 0
	for (i in 0 until n) {
		if (validW[i] > 0.18) {
			if (stride <= 1 || (candSeen % stride) == 0 || i == standI0) {
				validIdx[count] = i
				s[count] = validW[i]
				count++
			}
			candSeen++
		}
	}
	val feat = DoubleArray(m * d)
	for (i in 0 until m) {
		val g = validIdx[i]
		val base = i * d
		for (c in 0 until d) feat[base + c] = z.axis[c][g]
	}
	val h2 = h * h
	val invTwoH2 = 1.0 / (2.0 * h2)
	val d2Cut = 25.0 * h2
	val rho = s.copyOf()
	for (i in 0 until m) {
		if ((i and 255) == 0) checkCalculation()
		val bi = i * d
		val si = s[i]
		var rhoI = rho[i]
		for (j in (i + 1) until m) {
			val bj = j * d
			var d2 = 0.0
			for (c in 0 until d) {
				val diff = feat[bi + c] - feat[bj + c]
				d2 += diff * diff
			}
			if (d2 <= d2Cut) {
				val wK = exp(-d2 * invTwoH2)
				rhoI += s[j] * wK
				rho[j] += si * wK
			}
		}
		rho[i] = rhoI
	}
	val baseSumW = fpsWhiteBalls(z, validW, h = 0.14, maxBalls = 180).nEff
	val rawW = DoubleArray(m) { i ->
		val damp = rho[i] / (rho[i] + 1.5)
		s[i] * damp / (rho[i] + 1.5)
	}
	var rawSumW = 0.0
	var rawMass = 0.0
	for (i in 0 until m) {
		rawSumW += rawW[i]
		rawMass += s[i]
	}
	val effScale = if (baseSumW.isFinite() && baseSumW > 1e-12 && rawSumW > 1e-12) {
		min(baseSumW / rawSumW, rawMass / rawSumW)
	} else {
		1.0
	}
	val wBal = DoubleArray(m) { i ->
		(rawW[i] * effScale).coerceIn(1e-4, 1.0)
	}
	var sumW = 0.0
	for (i in wBal.indices) sumW += wBal[i]
	return FpsResult(validIdx, wBal, sumW)
}

// -----------------------------------------------------------------------
// Shared Coreset Extraction & Diagnostic Helpers
// -----------------------------------------------------------------------

private fun extractHmdCoreset(
	proc: PreprocessedStream,
	idx: IntArray,
	pOut: DoubleArray,
	rOut: DoubleArray,
) {
	for (m in idx.indices) {
		val f = idx[m]
		val po = f * 3
		val dstP = m * 3
		pOut[dstP + 0] = proc.hmdPos[po + 0].toDouble()
		pOut[dstP + 1] = proc.hmdPos[po + 1].toDouble()
		pOut[dstP + 2] = proc.hmdPos[po + 2].toDouble()
		IkMath.quatToMat3F(proc.hmdQuat, f * 4, rOut, m * 9)
	}
}

private fun extractRelativeSlotMats(
	qf: FloatArray,
	r0: DoubleArray,
	idx: IntArray,
	rTmp: DoubleArray,
	out: DoubleArray,
) {
	for (m in idx.indices) {
		IkMath.quatToMat3F(qf, idx[m] * 4, rTmp, 0)
		IkMath.mat3MulTransB(rTmp, 0, r0, 0, out, m * 9)
	}
}

private fun evalScatterPlanarity(
	sxx: Double,
	sxz: Double,
	szz: Double,
	scOut4: DoubleArray,
): Double {
	IkMath.svd2x2ScatterInto(sxx, sxz, szz, scOut4)
	return if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
}

private fun flushBoutPlanarity(
	bPeak: Double,
	bCnt: Int,
	bSxx: Double,
	bSxz: Double,
	bSzz: Double,
	bestBoutPlan: Double,
	scOut4: DoubleArray,
): Double {
	if (bPeak < 15.0 || bCnt < 5) return bestBoutPlan
	val bp = evalScatterPlanarity(bSxx, bSxz, bSzz, scOut4)
	return if (bp > bestBoutPlan) bp else bestBoutPlan
}

private fun rollingMeanMasked(
	src: DoubleArray,
	valid: BooleanArray,
	win: Int,
	out: DoubleArray,
	n: Int,
	psum: DoubleArray,
	pcnt: IntArray,
) {
	if (n == 0) return
	val w = max(1, win)
	val halfL = w / 2
	val halfR = w - 1 - halfL
	psum[0] = 0.0
	pcnt[0] = 0
	for (i in 0 until n) {
		if (valid[i]) {
			psum[i + 1] = psum[i] + src[i]
			pcnt[i + 1] = pcnt[i] + 1
		} else {
			psum[i + 1] = psum[i]
			pcnt[i + 1] = pcnt[i]
		}
	}
	for (i in 0 until n) {
		val lo = max(0, i - halfL)
		val hi = min(n, i + halfR + 1)
		val cnt = pcnt[hi] - pcnt[lo]
		out[i] = if (cnt > 0) (psum[hi] - psum[lo]) / cnt.toDouble() else 0.0
	}
}

private fun computePlantedAndRockerRates(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeMask: Int,
	sPlantL: DoubleArray,
	sPlantR: DoubleArray,
	mFootRateL: DoubleArray,
	mFootRateR: DoubleArray,
	rockRateL: DoubleArray,
	rockRateR: DoubleArray,
	legImuOkL: BooleanArray,
	legImuOkR: BooleanArray,
	rTmp: DoubleArray,
	shYLOut: DoubleArray? = null,
	shYROut: DoubleArray? = null,
) {
	val n = proc.n
	val smWin = max(3, (0.18 * proc.fs).roundToInt())
	val aBuf = DoubleArray(n)
	val wBuf = DoubleArray(n)
	val wyBuf = DoubleArray(n)
	val aSm = DoubleArray(n)
	val wSm = DoubleArray(n)
	val wySm = DoubleArray(n)
	val psum = DoubleArray(n + 1)
	val pcnt = IntArray(n + 1)
	val validA = BooleanArray(n)
	val validW = BooleanArray(n)
	val chOk = if ((activeMask and (1 shl SLOT_CHEST)) != 0) proc.imuOk[SLOT_CHEST] else null
	val hpOk = if ((activeMask and (1 shl SLOT_HIP)) != 0) proc.imuOk[SLOT_HIP] else null
	val shSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val thSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
	for (sIdx in 0 until 2) {
		val shK = shSlots[sIdx]
		val thK = thSlots[sIdx]
		if ((activeMask and (1 shl shK)) == 0) continue
		val hasTh = (activeMask and (1 shl thK)) != 0
		val aSh = proc.aFilt[shK]
		val aShOk = if (aSh != null) proc.accelOk[shK] else null
		val wSh = proc.wFilt[shK]!!
		val shOk = proc.imuOk[shK]
		val thOk = if (hasTh) proc.imuOk[thK] else null
		for (i in 0 until n) {
			val sOk = shOk == null || shOk[i]
			validW[i] = sOk
			if (!sOk) {
				validA[i] = false
				aBuf[i] = 0.0
				wBuf[i] = 0.0
				wyBuf[i] = 0.0
				continue
			}
			val o = i * 3
			if (aSh != null) {
				val accValid = aShOk == null || aShOk[i]
				validA[i] = accValid
				aBuf[i] = if (accValid) {
					sqrt(aSh[o] * aSh[o] + aSh[o + 1] * aSh[o + 1] + aSh[o + 2] * aSh[o + 2]).toDouble()
				} else {
					0.0
				}
			} else {
				validA[i] = true
				aBuf[i] = 0.0
			}
			val wx = wSh[o].toDouble()
			val wy = wSh[o + 1].toDouble()
			val wz = wSh[o + 2].toDouble()
			wBuf[i] = sqrt(wx * wx + wy * wy + wz * wz)
			wyBuf[i] = abs(wy)
		}
		rollingMeanMasked(aBuf, validA, smWin, aSm, n, psum, pcnt)
		val wHalfL = max(1, smWin) / 2
		val wHalfR = max(1, smWin) - 1 - wHalfL
		val hasAccelWin = BooleanArray(n)
		if (aSh != null) {
			for (i in 0 until n) {
				val lo = max(0, i - wHalfL)
				val hi = min(n, i + wHalfR + 1)
				hasAccelWin[i] = pcnt[hi] > pcnt[lo]
			}
		} else {
			hasAccelWin.fill(true)
		}
		rollingMeanMasked(wBuf, validW, smWin, wSm, n, psum, pcnt)
		rollingMeanMasked(wyBuf, validW, smWin, wySm, n, psum, pcnt)
		val spDst = if (sIdx == 0) sPlantL else sPlantR
		val mrDst = if (sIdx == 0) mFootRateL else mFootRateR
		val rockDst = if (sIdx == 0) rockRateL else rockRateR
		val legOkDst = if (sIdx == 0) legImuOkL else legImuOkR
		val shYDst = if (sIdx == 0) shYLOut else shYROut
		for (i in 0 until n) {
			val legImuOk = (shOk == null || shOk[i]) &&
				(thOk == null || thOk[i]) &&
				(chOk == null || chOk[i]) &&
				(hpOk == null || hpOk[i])
			legOkDst[i] = legImuOk
			val rShY = Solver.computeSlotRt11(proc, stand, shK, i, rTmp)
			if (shYDst != null) shYDst[i] = rShY
			val rThY = if (hasTh) Solver.computeSlotRt11(proc, stand, thK, i, rTmp) else 1.0
			val wUp = Solver.sigmoid((rShY - 0.52) / 0.08)
			val wThNotInv = Solver.sigmoid((rThY + 0.15) / 0.15)
			val exWPl = max(0.0, wSm[i] - 0.85)
			spDst[i] = if (proc.hmdOk[i] && legImuOk && hasAccelWin[i]) {
				exp(-0.5 * (aSm[i] / 1.15) * (aSm[i] / 1.15)) *
					exp(-0.5 * (exWPl / 1.45) * (exWPl / 1.45)) *
					wUp *
					wThNotInv
			} else {
				0.0
			}
			val exA = Solver.softplus(aSm[i] - 0.80, 7.0)
			val exW = Solver.softplus(wSm[i] - 0.95, 6.0)
			val exWy = Solver.softplus(wySm[i] - 0.55, 7.0)
			val exUp = Solver.softplus(0.68 - rShY, 12.0)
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
	if ((activeMask and (1 shl SLOT_L_SH)) != 0 && (activeMask and (1 shl SLOT_R_SH)) != 0) {
		for (i in 0 until n) {
			rockRateL[i] *= Solver.sigmoid((0.55 - sPlantR[i]) / 0.06)
			rockRateR[i] *= Solver.sigmoid((0.55 - sPlantL[i]) / 0.06)
		}
	}
}

private fun buildLowerValidImuMask(
	proc: PreprocessedStream,
	activeMask: Int,
): BooleanArray {
	val n = proc.n
	val coreOk = BooleanArray(n) { true }
	val coreSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
	for (s in coreSlots) {
		if ((activeMask and (1 shl s)) == 0) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) if (!okArr[i]) coreOk[i] = false
	}
	val footSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
	var hasFootMask = false
	for (s in footSlots) {
		if ((activeMask and (1 shl s)) != 0 && proc.imuOk[s] != null) hasFootMask = true
	}
	if (!hasFootMask) return coreOk
	val allOk = coreOk.copyOf()
	for (s in footSlots) {
		if ((activeMask and (1 shl s)) == 0) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) if (!okArr[i]) allOk[i] = false
	}
	var allCnt = 0
	for (i in 0 until n) if (allOk[i]) allCnt++
	return if (allCnt >= 10) allOk else coreOk
}

private fun buildLowerPoseCloud(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeMask: Int,
	rTmp: DoubleArray,
): PoseCloud {
	val n = proc.n
	val allCandidates = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
	var nFeat = 0
	for (s in allCandidates) if ((activeMask and (1 shl s)) != 0) nFeat++
	val lowerFeatureSlots = IntArray(nFeat)
	var fi = 0
	for (s in allCandidates) if ((activeMask and (1 shl s)) != 0) lowerFeatureSlots[fi++] = s
	val hasCh = (activeMask and (1 shl SLOT_CHEST)) != 0
	val dLow = nFeat + 1 + (if (hasCh) 2 else 0)
	val invScaleLow = 1.0 / sqrt((nFeat + 1).toDouble())
	val zLower = PoseCloud(n, dLow)
	for (si in 0 until nFeat) {
		val k = lowerFeatureSlots[si]
		for (i in 0 until n) {
			zLower.axis[si][i] = acos(Solver.computeSlotRt11(proc, stand, k, i, rTmp)) * invScaleLow
		}
	}
	val qCh = if (hasCh) proc.qFilt[SLOT_CHEST] else null
	val r0Ch = if (hasCh) stand.rRaw0[SLOT_CHEST] else null
	for (i in 0 until n) {
		zLower.axis[nFeat][i] = ((stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()) / 0.35) * invScaleLow
		if (qCh != null && r0Ch != null) {
			IkMath.quatToMat3F(qCh, i * 4, rTmp, 0)
			val rt01 = rTmp[0] * r0Ch[3] + rTmp[1] * r0Ch[4] + rTmp[2] * r0Ch[5]
			val rt21 = rTmp[6] * r0Ch[3] + rTmp[7] * r0Ch[4] + rTmp[8] * r0Ch[5]
			zLower.axis[nFeat + 1][i] = 0.15 * rt01 * invScaleLow
			zLower.axis[nFeat + 2][i] = 0.15 * rt21 * invScaleLow
		}
	}
	return zLower
}

/**
 * Compute prefix-sum planted-foot transition variances `footQL` / `footQR` [m^2].
 *
 * Bug #3 Part 5: `gapBreakQ = 4.0 m^2` triggers ONLY on genuine single-sensor or HMD outages
 * exceeding `GAP_RESET_S` (`>= 6` contiguous invalid frames at 40 Hz on the SAME tracker or HMD,
 * or a direct timestamp jump `> GAP_RESET_S`) or `proc.spliceBreakTimes`, NEVER on 1-tick `!imuOk`
 * packet flicker (even when independent 1-tick flickers across 4 leg-chain trackers occur on
 * adjacent ticks).
 */
private fun computeFootTransitionVariances(
	proc: PreprocessedStream,
	activeMask: Int,
	lowerIdx: IntArray,
	mFootRateL: DoubleArray,
	mFootRateR: DoubleArray,
	rockRateL: DoubleArray,
	rockRateR: DoubleArray,
	footQL: DoubleArray,
	footQR: DoubleArray,
) {
	val mLower = lowerIdx.size
	if (mLower <= 1) return
	val n = proc.n
	val dtWork = 1.0 / max(proc.fs, 1.0)
	// At 40 Hz, 5 invalid bins span 6 * 0.025 = 0.150 s (<= GAP_RESET_S, bridged by Brick 1);
	// 6 contiguous invalid bins span 7 * 0.025 = 0.175 s (> GAP_RESET_S, genuine outage).
	val minGapFrames = max(2, ceil(GAP_RESET_S * proc.fs - 1e-9).toInt())
	val csumL = DoubleArray(n + 1)
	val csumR = DoubleArray(n + 1)
	val csumRockL = DoubleArray(n + 1)
	val csumRockR = DoubleArray(n + 1)
	val csumGapL = IntArray(n + 1)
	val csumGapR = IntArray(n + 1)
	val chOk = if ((activeMask and (1 shl SLOT_CHEST)) != 0) proc.imuOk[SLOT_CHEST] else null
	val hpOk = if ((activeMask and (1 shl SLOT_HIP)) != 0) proc.imuOk[SLOT_HIP] else null
	val lThOk = if ((activeMask and (1 shl SLOT_L_TH)) != 0) proc.imuOk[SLOT_L_TH] else null
	val rThOk = if ((activeMask and (1 shl SLOT_R_TH)) != 0) proc.imuOk[SLOT_R_TH] else null
	val lShOk = if ((activeMask and (1 shl SLOT_L_SH)) != 0) proc.imuOk[SLOT_L_SH] else null
	val rShOk = if ((activeMask and (1 shl SLOT_R_SH)) != 0) proc.imuOk[SLOT_R_SH] else null
	var badHmd = 0
	var badCh = 0
	var badHp = 0
	var badLTh = 0
	var badRTh = 0
	var badLSh = 0
	var badRSh = 0
	for (i in 0 until n) {
		csumL[i + 1] = csumL[i] + mFootRateL[i] * dtWork
		csumR[i + 1] = csumR[i] + mFootRateR[i] * dtWork
		csumRockL[i + 1] = csumRockL[i] + rockRateL[i] * dtWork
		csumRockR[i + 1] = csumRockR[i] + rockRateR[i] * dtWork
		val dtJump = i + 1 < n && (proc.tSec[i + 1] - proc.tSec[i]) > GAP_RESET_S + 1e-9
		badHmd = if (proc.hmdOk[i]) 0 else badHmd + 1
		badCh = if (chOk == null || chOk[i]) 0 else badCh + 1
		badHp = if (hpOk == null || hpOk[i]) 0 else badHp + 1
		badLTh = if (lThOk == null || lThOk[i]) 0 else badLTh + 1
		badRTh = if (rThOk == null || rThOk[i]) 0 else badRTh + 1
		badLSh = if (lShOk == null || lShOk[i]) 0 else badLSh + 1
		badRSh = if (rShOk == null || rShOk[i]) 0 else badRSh + 1
		val sharedOut = dtJump || badHmd >= minGapFrames || badCh >= minGapFrames || badHp >= minGapFrames
		val gapL = sharedOut || badLTh >= minGapFrames || badLSh >= minGapFrames
		val gapR = sharedOut || badRTh >= minGapFrames || badRSh >= minGapFrames
		csumGapL[i + 1] = csumGapL[i] + (if (gapL) 1 else 0)
		csumGapR[i + 1] = csumGapR[i] + (if (gapR) 1 else 0)
	}
	val spliceBreaks = proc.spliceBreakTimes
	for (m in 0 until mLower - 1) {
		val iA = lowerIdx[m]
		val iB = lowerIdx[m + 1]
		val tA = proc.tSec[iA]
		val tB = proc.tSec[iB]
		val dtL = max(tB - tA, dtWork)
		val sL = max(0.0, csumL[iB] - csumL[iA])
		val sR = max(0.0, csumR[iB] - csumR[iA])
		val rockL = max(0.0, csumRockL[iB] - csumRockL[iA])
		val rockR = max(0.0, csumRockR[iB] - csumRockR[iA])
		var spliceBreak = false
		for (tb in spliceBreaks) {
			if (tb > tA && tb <= tB) {
				spliceBreak = true
				break
			}
		}
		val gapBreakQL = if (spliceBreak || csumGapL[iB] > csumGapL[iA]) 4.0 else 0.0
		val gapBreakQR = if (spliceBreak || csumGapR[iB] > csumGapR[iA]) 4.0 else 0.0
		footQL[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sL + rockL + gapBreakQL
		footQR[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sR + rockR + gapBreakQR
	}
}

private fun stratifyArmFpsIfSaturated(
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
	for (k in aIdx.indices) if (bentMask[aIdx[k]]) nBentSel++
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

// -----------------------------------------------------------------------
// Stage 2 Builder (Zero Intermediate Wrapper Bundles)
// -----------------------------------------------------------------------

private fun computeEdgeDist(ok: BooleanArray, n: Int): IntArray {
	val dist = IntArray(n)
	var run = 0
	for (i in 0 until n) {
		if (ok[i]) {
			run++
			dist[i] = run
		} else {
			run = 0
			dist[i] = 0
		}
	}
	run = 0
	for (i in n - 1 downTo 0) {
		if (ok[i]) {
			run++
			if (run < dist[i]) dist[i] = run
		} else {
			run = 0
			dist[i] = 0
		}
	}
	return dist
}

private class CoresetBuilder(
	private val proc: PreprocessedStream,
	private val stand: StandAnchorResult,
) {
	private val n = proc.n
	private val activeMask: Int = run {
		var mask = 0
		for (k in proc.activeSlots) mask = mask or (1 shl k)
		mask
	}
	private val rTmp = DoubleArray(9)
	private val rtTmp = DoubleArray(9)

	// Head R1 outputs
	private var mHead = 0
	private var headW = DoubleArray(0)
	private var headEp = IntArray(0)
	private var pHmdHead = DoubleArray(0)
	private var rHmdHead = DoubleArray(0)
	private var headTurnFrames = 0
	private var headT = DoubleArray(0)
	private val hasRtHead = BooleanArray(MAX_BODY_SLOTS)
	private val rtHead = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)

	// Lower R2/R3/R6 + stream diagnostic outputs
	private var mLower = 0
	private var lowerIdx = IntArray(0)
	private var lowerT = DoubleArray(0)
	private var lowerW = DoubleArray(0)
	private var lowerSpL = DoubleArray(0)
	private var lowerSpR = DoubleArray(0)
	private var footQL = DoubleArray(0)
	private var footQR = DoubleArray(0)
	private var pHmdLower = DoubleArray(0)
	private var rHmdLower = DoubleArray(0)
	private var vHmdLowerXZ = DoubleArray(0)
	private var vHmdLowerY = DoubleArray(0)
	private val rtLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private val wLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private val thTiltAvg = DoubleArray(n)
	private val peakTiltDeg = DoubleArray(MAX_BODY_SLOTS)
	private val planarity = DoubleArray(MAX_BODY_SLOTS)
	private val tiltSignCancelled = BooleanArray(MAX_BODY_SLOTS)
	private var walkFwdSamples = 0
	private var squatBendFrames = 0

	// Arms R4 outputs
	private val arms = ArrayList<ArmCoresetData>(2)
	private var totalArmFrames = 0

	// zpSVF4 R5 outputs
	private var mSvf = 0
	private var svfT = DoubleArray(0)
	private var svfW = DoubleArray(0)
	private var aHmdSvf = DoubleArray(0)
	private var kHmdSvf = DoubleArray(0)
	private val aSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private val ktSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private val aStrap = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private val ktStrap = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	private var svfValid = IntArray(0)
	private var svfIsWalk = BooleanArray(0)
	private var sPlantLFull = DoubleArray(0)
	private var sPlantRFull = DoubleArray(0)
	private var shYFullL = DoubleArray(0)
	private var shYFullR = DoubleArray(0)
	private var svfSpL = FloatArray(0)
	private var svfSpR = FloatArray(0)
	private var svfShYL = FloatArray(0)
	private var svfShYR = FloatArray(0)

	private fun hasSlot(slot: Int): Boolean = (activeMask and (1 shl slot)) != 0

	fun build(): ChainCoresets {
		buildHeadNeck()
		buildLowerBody()
		buildArms()
		buildSvfExcited()
		return ChainCoresets(
			mHead = mHead,
			headW = headW,
			headEp = headEp,
			pHmdHead = pHmdHead,
			rHmdHead = rHmdHead,
			headTurnFrames = headTurnFrames,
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
			squatBendFrames = squatBendFrames,
			arms = arms,
			totalArmFrames = totalArmFrames,
			mSvf = mSvf,
			svfT = svfT,
			svfW = svfW,
			aHmdSvf = aHmdSvf,
			kHmdSvf = kHmdSvf,
			aSvf = aSvf,
			ktSvf = ktSvf,
			svfValid = svfValid,
			svfIsWalk = svfIsWalk,
			aStrap = aStrap,
			ktStrap = ktStrap,
			svfSpL = svfSpL,
			svfSpR = svfSpR,
			svfShYL = svfShYL,
			svfShYR = svfShYR,
			peakTiltDeg = peakTiltDeg,
			planarity = planarity,
			tiltSignCancelled = tiltSignCancelled,
			walkFwdSamples = walkFwdSamples,
			headT = headT,
			hasRtHead = hasRtHead,
			rtHead = rtHead,
		)
	}

	private fun buildHeadNeck() {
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
			val wCh = if (wChArr != null) {
				sqrt(wChArr[o] * wChArr[o] + wChArr[o + 1] * wChArr[o + 1] + wChArr[o + 2] * wChArr[o + 2]).toDouble()
			} else {
				0.0
			}
			val wHp = if (wHpArr != null) {
				sqrt(wHpArr[o] * wHpArr[o] + wHpArr[o + 1] * wHpArr[o + 1] + wHpArr[o + 2] * wHpArr[o + 2]).toDouble()
			} else {
				0.0
			}
			val aCh = if (aChArr != null && proc.accelOk[SLOT_CHEST]!![i]) {
				sqrt(aChArr[o] * aChArr[o] + aChArr[o + 1] * aChArr[o + 1] + aChArr[o + 2] * aChArr[o + 2]).toDouble()
			} else {
				0.0
			}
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
		for (i in 0 until n) {
			IkMath.quatToMat3F(proc.hmdQuat, i * 4, rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, stand.rHmd0, 0, rtTmp, 0)
			IkMath.so3Log(rtTmp, 0, rv, 0)
			zHead.axis[0][i] = rv[0]
			zHead.axis[1][i] = rv[1]
			zHead.axis[2][i] = rv[2]
			val ang = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
			if (sBodyStill[i] > 0.35 && ang > 0.20) headTurnFrames++
		}
		val headFps = buildHeadNeckAllCleanFrames(zHead, sBodyStill, stand.i0, h = 0.14)
		val idx = headFps.idx
		mHead = idx.size
		headW = headFps.w
		headEp = IntArray(mHead) { headEpAll[idx[it]] }
		headT = DoubleArray(mHead) { proc.tSec[idx[it]] }
		pHmdHead = DoubleArray(mHead * 3)
		rHmdHead = DoubleArray(mHead * 9)
		extractHmdCoreset(proc, idx, pHmdHead, rHmdHead)

		if (mHead > 0) {
			val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST)
			for (k in torsoSlots) {
				val qf = if (hasSlot(k)) proc.qFilt[k] else null
				if (qf != null) {
					val rtk = DoubleArray(mHead * 9)
					extractRelativeSlotMats(qf, stand.rRaw0[k], idx, rTmp, rtk)
					rtHead[k] = rtk
					hasRtHead[k] = true
				}
			}
		}
	}

	private fun computeLowerStreamDiagnostics(
		sPlantL: DoubleArray,
		sPlantR: DoubleArray,
	) {
		val scOut4 = DoubleArray(4)
		val gxBuf = DoubleArray(n)
		val gzBuf = DoubleArray(n)
		val tiltBuf = DoubleArray(n)
		val isUprightWalk = BooleanArray(n)
		if (hasSlot(SLOT_L_TH) || hasSlot(SLOT_R_TH)) {
			val thValidCnt = IntArray(n)
			for (thK in intArrayOf(SLOT_L_TH, SLOT_R_TH)) {
				if (!hasSlot(thK)) continue
				val thOk = proc.imuOk[thK]
				for (i in 0 until n) {
					if (thOk != null && !thOk[i]) continue
					val uy = Solver.computeSlotRt11(proc, stand, thK, i, rTmp)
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
					bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
					continue
				}
				IkMath.quatToMat3F(qf, i * 4, rTmp, 0)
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
					bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
				}
			}
			bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
			peakTiltDeg[k] = pk
			planarity[k] = if (bestBoutPlan > 0.0) {
				bestBoutPlan
			} else if (nAct >= 5) {
				evalScatterPlanarity(sxxAct, sxzAct, szzAct, scOut4)
			} else {
				evalScatterPlanarity(sxxAll, sxzAll, szzAll, scOut4)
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

		for (i in 0 until n) {
			if (!proc.hmdOk[i]) continue
			val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			if (vxz > 0.20) walkFwdSamples++
			val dy = stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()
			if (dy > 0.08 && max(sPlantL[i], sPlantR[i]) > 0.3) squatBendFrames++
		}
	}

	private fun buildLowerBody() {
		// 2. Purely shin-driven planted score s_plant, shuffle mobility rate m_foot_rate, and rocker rate
		val sPlantL = DoubleArray(n)
		val sPlantR = DoubleArray(n)
		val shYL = DoubleArray(n) { 1.0 }
		val shYR = DoubleArray(n) { 1.0 }
		val mFootRateL = DoubleArray(n)
		val mFootRateR = DoubleArray(n)
		val rockRateL = DoubleArray(n)
		val rockRateR = DoubleArray(n)
		val legImuOkL = BooleanArray(n) { true }
		val legImuOkR = BooleanArray(n) { true }
		computePlantedAndRockerRates(
			proc = proc,
			stand = stand,
			activeMask = activeMask,
			sPlantL = sPlantL,
			sPlantR = sPlantR,
			mFootRateL = mFootRateL,
			mFootRateR = mFootRateR,
			rockRateL = rockRateL,
			rockRateR = rockRateR,
			legImuOkL = legImuOkL,
			legImuOkR = legImuOkR,
			rTmp = rTmp,
			shYLOut = shYL,
			shYROut = shYR,
		)
		computeLowerStreamDiagnostics(sPlantL, sPlantR)

		val zLower = buildLowerPoseCloud(proc, stand, activeMask, rTmp)
		val lowerImuOk = buildLowerValidImuMask(proc, activeMask)
		val hasAnyShin = hasSlot(SLOT_L_SH) || hasSlot(SLOT_R_SH)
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
		val lowerVecMask = if (hasSlot(SLOT_CHEST)) (1 shl (zLower.d - 2)) or (1 shl (zLower.d - 1)) else 0
		val lowFps = buildLowerBodyAllCleanFrames(zLower, sLowerValid, stand.i0, h = 0.0275, vectorColMask = lowerVecMask)

		// Guarantee stand anchor i0 is represented in lower coreset
		var idx = lowFps.idx
		var w = lowFps.w
		val pos = idx.binarySearch(stand.i0)
		if (pos < 0) {
			val ins = -(pos + 1)
			val newIdx = IntArray(idx.size + 1)
			val newW = DoubleArray(w.size + 1)
			System.arraycopy(idx, 0, newIdx, 0, ins)
			System.arraycopy(w, 0, newW, 0, ins)
			newIdx[ins] = stand.i0
			newW[ins] = 1.0
			System.arraycopy(idx, ins, newIdx, ins + 1, idx.size - ins)
			System.arraycopy(w, ins, newW, ins + 1, w.size - ins)
			idx = newIdx
			w = newW
		}
		mLower = idx.size
		lowerIdx = idx
		lowerW = w
		footQL = DoubleArray(max(0, mLower - 1)) { 1e-4 }
		footQR = DoubleArray(max(0, mLower - 1)) { 1e-4 }
		computeFootTransitionVariances(
			proc = proc,
			activeMask = activeMask,
			lowerIdx = idx,
			mFootRateL = mFootRateL,
			mFootRateR = mFootRateR,
			rockRateL = rockRateL,
			rockRateR = rockRateR,
			footQL = footQL,
			footQR = footQR,
		)

		// Extract FP64 lower chain arrays
		lowerT = DoubleArray(mLower) { proc.tSec[idx[it]] }
		lowerSpL = DoubleArray(mLower) { sPlantL[idx[it]] }
		lowerSpR = DoubleArray(mLower) { sPlantR[idx[it]] }
		sPlantLFull = sPlantL
		sPlantRFull = sPlantR
		shYFullL = shYL
		shYFullR = shYR
		pHmdLower = DoubleArray(mLower * 3)
		rHmdLower = DoubleArray(mLower * 9)
		extractHmdCoreset(proc, idx, pHmdLower, rHmdLower)
		vHmdLowerXZ = DoubleArray(mLower)
		vHmdLowerY = DoubleArray(mLower)
		for (m in 0 until mLower) {
			val f = idx[m]
			vHmdLowerXZ[m] = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
			vHmdLowerY[m] = abs(proc.hmdVel[f * 3 + 1].toDouble())
		}
		for (k in proc.activeSlots) {
			val rtk = DoubleArray(mLower * 9)
			extractRelativeSlotMats(proc.qFilt[k]!!, stand.rRaw0[k], idx, rTmp, rtk)
			rtLower[k] = rtk
			val wk = DoubleArray(mLower * 3)
			val wf = proc.wFilt[k]!!
			for (m in 0 until mLower) {
				val po = idx[m] * 3
				val dst = m * 3
				wk[dst + 0] = wf[po + 0].toDouble()
				wk[dst + 1] = wf[po + 1].toDouble()
				wk[dst + 2] = wf[po + 2].toDouble()
			}
			wLower[k] = wk
		}
	}

	private fun buildArms() {
		// 3. Independent arm coresets (L_UA, R_UA + controllers, 0/1/2 x 0/1/2 independent)
		val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
		val chOkA = proc.imuOk[SLOT_CHEST]
		val invS2 = 1.0 / sqrt(2.0)
		for (sideIdx in 0 until 2) {
			val uaK = uaSlots[sideIdx]
			if (!hasSlot(uaK) || !hasSlot(SLOT_CHEST)) continue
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
			for (i in 0 until n) {
				val rtCh11 = Solver.computeSlotRt11(proc, stand, SLOT_CHEST, i, rTmp)
				val rtUa11 = Solver.computeSlotRt11(proc, stand, uaK, i, rTmp)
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
			val idx = aFps.idx
			val armW = aFps.w
			val ma = idx.size
			val pHmdA = DoubleArray(ma * 3)
			val rHmdA = DoubleArray(ma * 9)
			extractHmdCoreset(proc, idx, pHmdA, rHmdA)

			val rtChA = DoubleArray(ma * 9)
			extractRelativeSlotMats(proc.qFilt[SLOT_CHEST]!!, stand.rRaw0[SLOT_CHEST], idx, rTmp, rtChA)
			val rtUaA = DoubleArray(ma * 9)
			extractRelativeSlotMats(proc.qFilt[uaK]!!, stand.rRaw0[uaK], idx, rTmp, rtUaA)

			val qHpA = if (hasSlot(SLOT_HIP)) proc.qFilt[SLOT_HIP] else null
			val rtHipA = if (qHpA != null) {
				DoubleArray(ma * 9).also { extractRelativeSlotMats(qHpA, stand.rRaw0[SLOT_HIP], idx, rTmp, it) }
			} else {
				null
			}
			val qWaA = if (hasSlot(SLOT_WAIST)) proc.qFilt[SLOT_WAIST] else null
			val rtWaA = if (qWaA != null) {
				DoubleArray(ma * 9).also { extractRelativeSlotMats(qWaA, stand.rRaw0[SLOT_WAIST], idx, rTmp, it) }
			} else {
				null
			}

			val tArm = DoubleArray(ma)
			val pHandA = DoubleArray(ma * 3)
			val rotUsable = proc.hasHandRotInput && proc.ctrlRotUsable[sideIdx] && proc.ctrlRot[sideIdx] != null
			val rHandA = if (rotUsable) DoubleArray(ma * 9) else null
			val nrA = if (rotUsable) BooleanArray(ma) else null
			val cRot = if (rotUsable) proc.ctrlRot[sideIdx] else null
			val cNr = if (rotUsable) proc.ctrlNeedReset[sideIdx] else null
			for (m in 0 until ma) {
				val f = idx[m]
				tArm[m] = proc.tSec[f]
				val po = f * 3
				pHandA[m * 3 + 0] = cp[po + 0].toDouble()
				pHandA[m * 3 + 1] = cp[po + 1].toDouble()
				pHandA[m * 3 + 2] = cp[po + 2].toDouble()
				if (rHandA != null && cRot != null && nrA != null) {
					IkMath.quatToMat3F(cRot, f * 4, rHandA, m * 9)
					nrA[m] = if (cNr != null && f < cNr.size) cNr[f] else true
				}
			}
			var hasChA = false
			var chAAHmd: DoubleArray? = null
			var chAKHmd: DoubleArray? = null
			var chAKCh: DoubleArray? = null
			var chAKUa: DoubleArray? = null
			var chAACtrl: DoubleArray? = null
			var chAKCtrl: DoubleArray? = null
			var chAValid: BooleanArray? = null
			if (proc.hmdPosRaw != null &&
				proc.hmdQuatRaw != null &&
				proc.hmdFiltOk != null &&
				proc.ctrlPosRaw[sideIdx] != null &&
				proc.ctrlFiltOk[sideIdx] != null &&
				proc.qRawU[SLOT_CHEST] != null &&
				proc.qFiltOk[SLOT_CHEST] != null &&
				proc.qRawU[uaK] != null &&
				proc.qFiltOk[uaK] != null
			) {
				val pack = buildArmChA15Slice(sideIdx, uaK, idx, rotUsable)
				hasChA = true
				chAAHmd = pack.aHmd
				chAKHmd = pack.kHmd
				chAKCh = pack.kCh
				chAKUa = pack.kUa
				chAACtrl = pack.aCtrl
				chAKCtrl = pack.kCtrl
				chAValid = pack.valid
			}
			arms.add(
				ArmCoresetData(
					side = sideIdx,
					sign = if (sideIdx == 0) -1.0 else 1.0,
					slot = uaK,
					m = ma,
					tSec = tArm,
					w = armW,
					pHmd = pHmdA,
					rHmd = rHmdA,
					pHand = pHandA,
					rtCh = rtChA,
					rtUa = rtUaA,
					rHand = rHandA,
					needReset = nrA,
					handRotUsable = rotUsable,
					usesWristPos = false,
					armIdx = idx.copyOf(),
					hasRtHip = rtHipA != null,
					rtHip = rtHipA,
					hasRtWa = rtWaA != null,
					rtWa = rtWaA,
					damperGain = DoubleArray(ma) { 1.0 },
					hasChA = hasChA,
					chAAHmd = chAAHmd,
					chAKHmd = chAKHmd,
					chAKCh = chAKCh,
					chAKUa = chAKUa,
					chAACtrl = chAACtrl,
					chAKCtrl = chAKCtrl,
					chAValid = chAValid,
					chAUseRot = chAKCtrl != null,
				),
			)
		}
	}

	private class ChA15Pack(
		val aHmd: DoubleArray,
		val kHmd: DoubleArray,
		val kCh: DoubleArray,
		val kUa: DoubleArray,
		val aCtrl: DoubleArray,
		val kCtrl: DoubleArray?,
		val valid: BooleanArray,
	)

	private fun filterMat3D2At15(
		qRaw: FloatArray,
		rRaw0: DoubleArray?,
		qOk: BooleanArray,
		idx: IntArray,
		fcHz: Double,
		zp: ZpFilterScratch,
		buf3: DoubleArray,
		d2Buf: DoubleArray,
		chunkIn: DoubleArray,
		chunkD2: DoubleArray,
		chunkT: DoubleArray,
	): DoubleArray {
		val ma = idx.size
		val outK = DoubleArray(ma * 9)
		val rM = DoubleArray(9)
		val rRel = DoubleArray(9)
		for (row in 0 until 3) {
			checkCalculation()
			val rOff = row * 3
			for (i in 0 until n) {
				IkMath.quatToMat3F(qRaw, i * 4, rM, 0)
				val src = if (rRaw0 != null) {
					IkMath.mat3MulTransB(rM, 0, rRaw0, 0, rRel, 0)
					rRel
				} else {
					rM
				}
				val bo = i * 3
				buf3[bo + 0] = src[rOff + 0]
				buf3[bo + 1] = src[rOff + 1]
				buf3[bo + 2] = src[rOff + 2]
			}
			Solver.zeroPhaseSvf4Chunks3(buf3, n, proc.tSec, qOk, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
			for (m in 0 until ma) {
				val so = idx[m] * 3
				val ko = m * 9 + rOff
				outK[ko + 0] = d2Buf[so + 0]
				outK[ko + 1] = d2Buf[so + 1]
				outK[ko + 2] = d2Buf[so + 2]
			}
		}
		return outK
	}

	private fun buildArmChA15Slice(sideIdx: Int, uaK: Int, idx: IntArray, rotUsable: Boolean): ChA15Pack {
		val ma = idx.size
		val fcHz = 1.5
		val tSec = proc.tSec
		val zp = ZpFilterScratch(n)
		val buf3 = DoubleArray(n * 3)
		val d2Buf = DoubleArray(n * 3)
		val chunkIn = DoubleArray(n * 3)
		val chunkD2 = DoubleArray(n * 3)
		val chunkT = DoubleArray(n)

		val hmdPosRaw = proc.hmdPosRaw!!
		val hmdQuatRaw = proc.hmdQuatRaw!!
		val hmdOk = proc.hmdFiltOk!!
		for (i in 0 until n * 3) buf3[i] = hmdPosRaw[i].toDouble()
		Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, hmdOk, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
		val aHmd = DoubleArray(ma * 3)
		for (m in 0 until ma) {
			val so = idx[m] * 3
			val mo = m * 3
			aHmd[mo + 0] = d2Buf[so + 0]
			aHmd[mo + 1] = d2Buf[so + 1]
			aHmd[mo + 2] = d2Buf[so + 2]
		}
		val kHmd = filterMat3D2At15(hmdQuatRaw, null, hmdOk, idx, fcHz, zp, buf3, d2Buf, chunkIn, chunkD2, chunkT)
		val kCh = filterMat3D2At15(proc.qRawU[SLOT_CHEST]!!, stand.rRaw0[SLOT_CHEST], proc.qFiltOk[SLOT_CHEST]!!, idx, fcHz, zp, buf3, d2Buf, chunkIn, chunkD2, chunkT)
		val kUa = filterMat3D2At15(proc.qRawU[uaK]!!, stand.rRaw0[uaK], proc.qFiltOk[uaK]!!, idx, fcHz, zp, buf3, d2Buf, chunkIn, chunkD2, chunkT)

		val cpRaw = proc.ctrlPosRaw[sideIdx]!!
		val cOk = proc.ctrlFiltOk[sideIdx]!!
		for (i in 0 until n * 3) buf3[i] = cpRaw[i].toDouble()
		Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, cOk, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
		val aCtrl = DoubleArray(ma * 3)
		for (m in 0 until ma) {
			val so = idx[m] * 3
			val mo = m * 3
			aCtrl[mo + 0] = d2Buf[so + 0]
			aCtrl[mo + 1] = d2Buf[so + 1]
			aCtrl[mo + 2] = d2Buf[so + 2]
		}
		val cRotRaw = proc.ctrlRotRaw[sideIdx]
		val cRotOk = proc.ctrlRotFiltOk[sideIdx]
		val kCtrl = if (rotUsable && cRotRaw != null && cRotOk != null) {
			filterMat3D2At15(cRotRaw, null, cRotOk, idx, fcHz, zp, buf3, d2Buf, chunkIn, chunkD2, chunkT)
		} else {
			null
		}
		val fullPad = (1.10 * proc.fs).roundToInt()
		val chOk = proc.qFiltOk[SLOT_CHEST]!!
		val uaOk = proc.qFiltOk[uaK]!!
		val uaAOk = proc.aFiltOk[uaK]
		val cVal = proc.ctrlValid[sideIdx]
		val allOk = BooleanArray(n) { g ->
			cOk[g] &&
				cVal[g] &&
				hmdOk[g] &&
				chOk[g] &&
				uaOk[g] &&
				(uaAOk == null || uaAOk[g]) &&
				(kCtrl == null || cRotOk!![g])
		}
		// Compute distance to nearest invalid boundary so interior 1.5 Hz d2/dt2 filter tails
		// (>= 1.10 s) are discarded cleanly without starving short clean segments/captures.
		val valid = BooleanArray(ma)
		var fullOkCnt = 0
		for (m in 0 until ma) {
			val f = idx[m]
			var ok = f >= fullPad && f + fullPad < n
			if (ok) {
				val lo = f - fullPad
				val hi = f + fullPad
				for (g in lo..hi) {
					if (!allOk[g]) {
						ok = false
						break
					}
				}
			}
			valid[m] = ok
			if (ok) fullOkCnt++
		}
		if (fullOkCnt < min(8, ma)) {
			val shortPad = min(fullPad, max(0, (n - 8) / 4))
			for (m in 0 until ma) {
				val f = idx[m]
				var ok = f >= shortPad && f + shortPad < n
				if (ok) {
					val lo = f - shortPad
					val hi = f + shortPad
					for (g in lo..hi) {
						if (!allOk[g]) {
							ok = false
							break
						}
					}
				}
				valid[m] = ok
			}
		}
		return ChA15Pack(aHmd, kHmd, kCh, kUa, aCtrl, kCtrl, valid)
	}

	private fun buildSvfExcited() {
		// 4. zpSVF4 excited motion coreset
		val wChArr = proc.wFilt[SLOT_CHEST]
		val accelSlots = proc.activeSlots.filter { proc.slotHasAccel[it] && proc.aFilt[it] != null }
		val evidence = IntArray(n)
		for (k in accelSlots) {
			val valid = proc.accelOk[k]!!
			for (i in 0 until n) if (valid[i]) evidence[i] = evidence[i] or (1 shl k)
		}
		val svfPairs = Solver.activeTreeEdges(proc.activeSlots)
		val bodyPad = max(8, (0.50 * proc.fs).roundToInt())
		val hmdFiltOkSvf = proc.hmdFiltOk
		val svfEdgeDist = if (hmdFiltOkSvf != null) {
			computeEdgeDist(hmdFiltOkSvf, n)
		} else {
			null
		}
		// Track per-slot filter-chunk boundaries so >= 0.50 s filter tails stay out without
		// turning bridged <= 0.15 s flickers into 1.0 s holes; point-wise flags stay point-wise.
		val slotEdgeDist = arrayOfNulls<IntArray>(MAX_BODY_SLOTS)
		for (k in accelSlots) {
			val qOkK = proc.qFiltOk[k]
			val aOkK = proc.aFiltOk[k]
			if (qOkK != null || aOkK != null) {
				val baseK = BooleanArray(n) { i ->
					(qOkK == null || qOkK[i]) &&
						(aOkK == null || aOkK[i])
				}
				slotEdgeDist[k] = computeEdgeDist(baseK, n)
			}
		}
		var bodyEdgePadEff = bodyPad
		if (svfEdgeDist != null || accelSlots.any { slotEdgeDist[it] != null }) {
			var passCnt = 0
			for (i in 0 until n) {
				var evFilt = 0
				for (k in accelSlots) {
					val sd = slotEdgeDist[k]
					if ((evidence[i] and (1 shl k)) != 0 && (sd == null || sd[i] > bodyPad)) {
						evFilt = evFilt or (1 shl k)
					}
				}
				if (evFilt != 0) passCnt++
			}
			if (passCnt < min(24, n / 2)) {
				bodyEdgePadEff = 0
			}
		}
		val sExc = DoubleArray(n)
		val zSvf = PoseCloud(n, 7)
		val evFiltered = IntArray(n)
		val invS3 = 1.0 / sqrt(3.0)
		val anTmp = DoubleArray(max(1, accelSlots.size))
		val wnTmp = DoubleArray(proc.activeSlots.size)
		for (i in 0 until n) {
			val po = i * 3
			var ev = evidence[i]
			if (ev == 0) continue
			// Mask HMD and each IMU slot strictly independently so a single sensor dropout/tail
			// only drops edges touching that sensor (never unrelated body-to-body pairs).
			val hmdOkI = proc.hmdOk[i] && (svfEdgeDist == null || bodyEdgePadEff <= 0 || svfEdgeDist[i] > bodyEdgePadEff)
			if (bodyEdgePadEff > 0) {
				for (k in accelSlots) {
					val sd = slotEdgeDist[k]
					if (sd != null && sd[i] <= bodyEdgePadEff) {
						ev = ev and (1 shl k).inv()
					}
				}
				if (ev == 0) continue
			}
			evFiltered[i] = ev or (if (hmdOkI) 0 else SVF_HMD_TAIL_MASK_BIT)
			var hasPair = false
			for (e in svfPairs.indices) {
				val pair = svfPairs[e]
				val pK = pair.first
				val cK = pair.second
				val pOk = if (pK < 0) hmdOkI else (ev and (1 shl pK)) != 0
				if (pOk && cK >= 0 && (ev and (1 shl cK)) != 0) {
					hasPair = true
					break
				}
			}
			if (!hasPair) continue
			var na = 0
			var nw = 0
			for (k in proc.activeSlots) {
				if (proc.imuOk[k]!![i]) {
					val w = proc.wFilt[k]!!
					wnTmp[nw++] = sqrt(w[po] * w[po] + w[po + 1] * w[po + 1] + w[po + 2] * w[po + 2]).toDouble()
				}
				if ((ev and (1 shl k)) != 0) {
					val a = proc.aFilt[k]!!
					anTmp[na++] = sqrt(a[po] * a[po] + a[po + 1] * a[po + 1] + a[po + 2] * a[po + 2]).toDouble()
				}
			}
			IkMath.sortInPlace(anTmp, na)
			IkMath.sortInPlace(wnTmp, nw)
			val excA = IkMath.percentileSorted(anTmp, na, 75.0)
			val excW = IkMath.percentileSorted(wnTmp, nw, 75.0)
			sExc[i] = ((excA * excA) / (excA * excA + 0.35 * 0.35)) *
				0.7 +
				((excW * excW) / (excW * excW + 0.80 * 0.80)) *
				0.3
			if (hmdOkI) {
				val ahx = proc.hmdAcc[po + 0].toDouble()
				val ahy = proc.hmdAcc[po + 1].toDouble()
				val ahz = proc.hmdAcc[po + 2].toDouble()
				val ahn = sqrt(ahx * ahx + ahy * ahy + ahz * ahz) + 0.3
				zSvf.axis[0][i] = (ahx / ahn) * invS3
				zSvf.axis[1][i] = (ahy / ahn) * invS3
				zSvf.axis[2][i] = (ahz / ahn) * invS3
			}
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
		val svfFps = fpsWhiteBalls(zSvf, sExc, h = 0.22, maxBalls = 180, vectorColMask = (1 shl 0) or (1 shl 2) or (1 shl 3) or (1 shl 5))
		val idx = svfFps.idx
		mSvf = idx.size
		svfT = DoubleArray(mSvf) { proc.tSec[idx[it]] }
		svfW = svfFps.w
		svfValid = IntArray(mSvf) { evFiltered[idx[it]] }
		svfIsWalk = BooleanArray(mSvf) { m ->
			val f = idx[m]
			val vxz = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
			(evFiltered[f] and SVF_HMD_TAIL_MASK_BIT) == 0 && vxz > 0.20 && thTiltAvg[f] < 35.0
		}
		svfSpL = if (sPlantLFull.size == n) FloatArray(mSvf) { m -> sPlantLFull[idx[m]].toFloat() } else FloatArray(0)
		svfSpR = if (sPlantRFull.size == n) FloatArray(mSvf) { m -> sPlantRFull[idx[m]].toFloat() } else FloatArray(0)
		svfShYL = if (shYFullL.size == n) FloatArray(mSvf) { m -> shYFullL[idx[m]].toFloat() } else FloatArray(0)
		svfShYR = if (shYFullR.size == n) FloatArray(mSvf) { m -> shYFullR[idx[m]].toFloat() } else FloatArray(0)
		kHmdSvf = DoubleArray(mSvf * 9)
		aHmdSvf = DoubleArray(mSvf * 3)
		fillLinearSvf4Coreset(idx)
	}

	/**
	 * Exact linear zero-phase SVF4 (`2x Crit2`, `zeta = 1.0`, `gapResetS = 0.15 s`) for `R5` and
	 * Stage 1 accel-yaw fitting: applies the identical linear operator `L` to both sides of
	 * `a_joint(t) = a_imu(t) + d2/dt2(R_rel(t)) * u`, streamed `d = 3` channels at a time so every
	 * scratch buffer stays `< 290 KiB` (well below G1GC's `512 KiB` humongous threshold at `-Xmx128M`).
	 */
	private fun fillLinearSvf4Coreset(idx: IntArray) {
		if (mSvf <= 0) {
			for (k in proc.activeSlots) {
				aSvf[k] = DoubleArray(0)
				ktSvf[k] = DoubleArray(0)
				aStrap[k] = DoubleArray(0)
				ktStrap[k] = DoubleArray(0)
			}
			return
		}
		val hmdPosRaw = proc.hmdPosRaw
		val hmdQuatRaw = proc.hmdQuatRaw
		val hmdFiltOk = proc.hmdFiltOk
		if (hmdPosRaw == null || hmdQuatRaw == null || hmdFiltOk == null) {
			val rHmdSvf = DoubleArray(mSvf * 9)
			Solver.sliceHmdKAndA(proc, idx, rHmdSvf, kHmdSvf, aHmdSvf)
			val rtSvfTmp = DoubleArray(mSvf * 9)
			for (k in proc.activeSlots) {
				checkCalculation()
				val kt = DoubleArray(mSvf * 9)
				val ak = DoubleArray(mSvf * 3)
				Solver.sliceSlotMatricesAndK(proc, k, idx, rRaw0 = stand.rRaw0[k], outR = rtSvfTmp, outK = kt, outA = ak)
				aSvf[k] = ak
				ktSvf[k] = kt
				aStrap[k] = ak
				ktStrap[k] = kt
			}
			return
		}

		val fcHz = Solver.DEFAULT_R5_SVF_FC_HZ
		val fcStrapHz = Solver.DEFAULT_STRAP_BUTTER2_FC_HZ
		val strapPasses = Solver.DEFAULT_STRAP_BUTTER2_PASSES
		val tSec = proc.tSec
		val zp = ZpFilterScratch(n)
		val buf3 = DoubleArray(n * 3)
		val out3 = DoubleArray(n * 3)
		val d2Buf = DoubleArray(n * 3)
		val chunkIn = DoubleArray(n * 3)
		val chunkOut = DoubleArray(n * 3)
		val chunkD2 = DoubleArray(n * 3)
		val chunkT = DoubleArray(n)
		val rTmp = DoubleArray(9)
		val rRel = DoubleArray(9)

		// 1. HMD: aHmdSvf = d2/dt2(zpSVF4(pHmd)), kHmdSvf = d2/dt2(zpSVF4(R_hmd))
		for (i in 0 until n * 3) buf3[i] = hmdPosRaw[i].toDouble()
		Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, hmdFiltOk, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
		for (m in 0 until mSvf) {
			val so = idx[m] * 3
			val mo = m * 3
			aHmdSvf[mo + 0] = d2Buf[so + 0]
			aHmdSvf[mo + 1] = d2Buf[so + 1]
			aHmdSvf[mo + 2] = d2Buf[so + 2]
		}
		for (row in 0 until 3) {
			checkCalculation()
			val rOff = row * 3
			for (i in 0 until n) {
				IkMath.quatToMat3F(hmdQuatRaw, i * 4, rTmp, 0)
				val bo = i * 3
				buf3[bo + 0] = rTmp[rOff + 0]
				buf3[bo + 1] = rTmp[rOff + 1]
				buf3[bo + 2] = rTmp[rOff + 2]
			}
			Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, hmdFiltOk, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
			for (m in 0 until mSvf) {
				val so = idx[m] * 3
				val ko = m * 9 + rOff
				kHmdSvf[ko + 0] = d2Buf[so + 0]
				kHmdSvf[ko + 1] = d2Buf[so + 1]
				kHmdSvf[ko + 2] = d2Buf[so + 2]
			}
		}

		// 2. Body/arm slots:
		//    Band 1 (mounting phi): aSvf = zpSVF4(aRaw), ktSvf = d2/dt2(zpSVF4(R_raw * R_raw0^T))
		//    Band 2 (strap u & gamma): aStrap = 2x zpButter2(aRaw), ktStrap = d2/dt2(2x zpButter2(R_raw * R_raw0^T))
		var rtFallback: DoubleArray? = null
		for (k in proc.activeSlots) {
			checkCalculation()
			val qRawK = proc.qRawU[k]
			val qOkK = proc.qFiltOk[k]
			val kt = DoubleArray(mSvf * 9)
			val ak = DoubleArray(mSvf * 3)
			if (qRawK == null || qOkK == null) {
				var rtTmp = rtFallback
				if (rtTmp == null) {
					rtTmp = DoubleArray(mSvf * 9)
					rtFallback = rtTmp
				}
				Solver.sliceSlotMatricesAndK(proc, k, idx, rRaw0 = stand.rRaw0[k], outR = rtTmp, outK = kt, outA = ak)
				aSvf[k] = ak
				ktSvf[k] = kt
				aStrap[k] = ak
				ktStrap[k] = kt
				continue
			}
			val ktB2 = DoubleArray(mSvf * 9)
			val akB2 = DoubleArray(mSvf * 3)
			val aRawK = proc.aRawU[k]
			val aOkK = proc.aFiltOk[k]
			if (aRawK != null && aOkK != null) {
				for (i in 0 until n * 3) buf3[i] = aRawK[i].toDouble()
				Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, aOkK, fcHz, zp, out3, null, chunkIn, chunkOut, null, chunkT, null)
				for (m in 0 until mSvf) {
					val so = idx[m] * 3
					val mo = m * 3
					ak[mo + 0] = out3[so + 0]
					ak[mo + 1] = out3[so + 1]
					ak[mo + 2] = out3[so + 2]
				}
				Solver.zeroPhaseButter2Chunks3(buf3, n, tSec, aOkK, fcStrapHz, zp, out3, null, chunkIn, chunkOut, null, chunkT, null, passes = strapPasses)
				for (m in 0 until mSvf) {
					val so = idx[m] * 3
					val mo = m * 3
					akB2[mo + 0] = out3[so + 0]
					akB2[mo + 1] = out3[so + 1]
					akB2[mo + 2] = out3[so + 2]
				}
			}
			val rRaw0 = stand.rRaw0[k]
			for (row in 0 until 3) {
				checkCalculation()
				val rOff = row * 3
				for (i in 0 until n) {
					IkMath.quatToMat3F(qRawK, i * 4, rTmp, 0)
					IkMath.mat3MulTransB(rTmp, 0, rRaw0, 0, rRel, 0)
					val bo = i * 3
					buf3[bo + 0] = rRel[rOff + 0]
					buf3[bo + 1] = rRel[rOff + 1]
					buf3[bo + 2] = rRel[rOff + 2]
				}
				Solver.zeroPhaseSvf4Chunks3(buf3, n, tSec, qOkK, fcHz, zp, null, d2Buf, chunkIn, null, chunkD2, chunkT, null)
				for (m in 0 until mSvf) {
					val so = idx[m] * 3
					val ko = m * 9 + rOff
					kt[ko + 0] = d2Buf[so + 0]
					kt[ko + 1] = d2Buf[so + 1]
					kt[ko + 2] = d2Buf[so + 2]
				}
				Solver.zeroPhaseButter2Chunks3(buf3, n, tSec, qOkK, fcStrapHz, zp, null, d2Buf, chunkIn, chunkOut, chunkD2, chunkT, null, passes = strapPasses)
				for (m in 0 until mSvf) {
					val so = idx[m] * 3
					val ko = m * 9 + rOff
					ktB2[ko + 0] = d2Buf[so + 0]
					ktB2[ko + 1] = d2Buf[so + 1]
					ktB2[ko + 2] = d2Buf[so + 2]
				}
			}
			aSvf[k] = ak
			ktSvf[k] = kt
			aStrap[k] = akB2
			ktStrap[k] = ktB2
		}
	}
}

internal fun Solver.buildChainCoresets(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
): ChainCoresets = CoresetBuilder(proc, stand).build()

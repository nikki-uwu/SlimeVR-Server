package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Pairwise 6-DoF joint-center accel coupling fit (shared by Stage 0B/1B/1C)
// -----------------------------------------------------------------------

internal class PairFitResult(
	val err: Double,
	val psi: Double,
	val ui: DoubleArray,
	val uj: DoubleArray,
)

internal class PairFitScratch {
	val weights = DoubleArray(700)
	val norms = DoubleArray(700)
	val sort = DoubleArray(700)

	val h6 = DoubleArray(36)
	val l6 = DoubleArray(36)
	val g6 = DoubleArray(6)
	val u6 = DoubleArray(6)
	val bestU = DoubleArray(6)
	val ktkI = DoubleArray(9)
	val ktkJ = DoubleArray(9)
}

internal fun UnifiedCalibrationSolver.fillPairFitKtk(
	ki: DoubleArray,
	kj: DoubleArray,
	m: Int,
	zeroKj: Boolean,
	rDiag: Double,
	weights: DoubleArray?,
	ktkI: DoubleArray,
	ktkJ: DoubleArray,
) {
	ktkI.fill(0.0)
	ktkJ.fill(0.0)
	ktkI[0] = rDiag
	ktkI[4] = rDiag
	ktkI[8] = rDiag
	ktkJ[0] = rDiag
	ktkJ[4] = rDiag
	ktkJ[8] = rDiag
	for (t in 0 until m) {
		val wt = weights?.get(t) ?: 1.0
		val o = t * 9
		for (r in 0 until 3) {
			val k0 = ki[o + r * 3 + 0]
			val k1 = ki[o + r * 3 + 1]
			val k2 = ki[o + r * 3 + 2]
			ktkI[0] += wt * k0 * k0
			ktkI[1] += wt * k0 * k1
			ktkI[2] += wt * k0 * k2
			ktkI[4] += wt * k1 * k1
			ktkI[5] += wt * k1 * k2
			ktkI[8] += wt * k2 * k2
		}
		if (!zeroKj) {
			for (r in 0 until 3) {
				val k0 = kj[o + r * 3 + 0]
				val k1 = kj[o + r * 3 + 1]
				val k2 = kj[o + r * 3 + 2]
				ktkJ[0] += wt * k0 * k0
				ktkJ[1] += wt * k0 * k1
				ktkJ[2] += wt * k0 * k2
				ktkJ[4] += wt * k1 * k1
				ktkJ[5] += wt * k1 * k2
				ktkJ[8] += wt * k2 * k2
			}
		}
	}
	ktkI[3] = ktkI[1]
	ktkI[6] = ktkI[2]
	ktkI[7] = ktkI[5]
	ktkJ[3] = ktkJ[1]
	ktkJ[6] = ktkJ[2]
	ktkJ[7] = ktkJ[5]
}

private fun evalPairFitLossAndWeights(
	ai: DoubleArray,
	ki: DoubleArray,
	aj: DoubleArray,
	kj: DoubleArray,
	m: Int,
	zeroKj: Boolean,
	cp: Double,
	sp: Double,
	u6: DoubleArray,
	robustCauchy: Boolean,
	cauchyC2: Double,
	outWeights: DoubleArray?,
): Double {
	var sumLoss = 0.0
	val u0 = u6[0]
	val u1 = u6[1]
	val u2 = u6[2]
	val u3 = u6[3]
	val u4 = u6[4]
	val u5 = u6[5]
	for (t in 0 until m) {
		val ao = t * 3
		val ko = t * 9
		var r0 = ai[ao + 0] + ki[ko + 0] * u0 + ki[ko + 1] * u1 + ki[ko + 2] * u2
		var r1 = ai[ao + 1] + ki[ko + 3] * u0 + ki[ko + 4] * u1 + ki[ko + 5] * u2
		var r2 = ai[ao + 2] + ki[ko + 6] * u0 + ki[ko + 7] * u1 + ki[ko + 8] * u2
		val aj0 = aj[ao + 0] + if (zeroKj) 0.0 else (kj[ko + 0] * u3 + kj[ko + 1] * u4 + kj[ko + 2] * u5)
		val aj1 = aj[ao + 1] + if (zeroKj) 0.0 else (kj[ko + 3] * u3 + kj[ko + 4] * u4 + kj[ko + 5] * u5)
		val aj2 = aj[ao + 2] + if (zeroKj) 0.0 else (kj[ko + 6] * u3 + kj[ko + 7] * u4 + kj[ko + 8] * u5)
		r0 -= (cp * aj0 + sp * aj2)
		r1 -= aj1
		r2 -= (-sp * aj0 + cp * aj2)
		val r2t = r0 * r0 + r1 * r1 + r2 * r2
		if (outWeights != null) {
			outWeights[t] = 1.0 / (1.0 + r2t / cauchyC2)
		} else {
			sumLoss += if (robustCauchy) cauchyC2 * ln1p(r2t / cauchyC2) else r2t
		}
	}
	return sumLoss / m.toDouble()
}

internal fun UnifiedCalibrationSolver.solvePairFitWeightedAtYaw(
	ai: DoubleArray,
	ki: DoubleArray,
	aj: DoubleArray,
	kj: DoubleArray,
	m: Int,
	zeroKj: Boolean,
	rDiag: Double,
	uCap: Double,
	robustCauchy: Boolean,
	cauchyC2: Double,
	psi: Double,
	weights: DoubleArray?,
	updateKtk: Boolean,
	sc: PairFitScratch,
): Double {
	val ktkI = sc.ktkI
	val ktkJ = sc.ktkJ
	if (updateKtk) fillPairFitKtk(ki, kj, m, zeroKj, rDiag, weights, ktkI, ktkJ)
	val h6 = sc.h6
	val l6 = sc.l6
	val g6 = sc.g6
	val u6 = sc.u6
	val cp = cos(psi)
	val sp = sin(psi)
	h6.fill(0.0)
	g6.fill(0.0)
	for (r in 0 until 3) {
		for (c in 0 until 3) {
			h6[r * 6 + c] = ktkI[r * 3 + c]
			h6[(r + 3) * 6 + (c + 3)] = ktkJ[r * 3 + c]
		}
	}
	for (t in 0 until m) {
		val wt = weights?.get(t) ?: 1.0
		val ao = t * 3
		val ko = t * 9
		val aj0 = aj[ao + 0]
		val aj1 = aj[ao + 1]
		val aj2 = aj[ao + 2]
		val d0 = (cp * aj0 + sp * aj2 - ai[ao + 0]) * wt
		val d1 = (aj1 - ai[ao + 1]) * wt
		val d2 = (-sp * aj0 + cp * aj2 - ai[ao + 2]) * wt

		val ki00 = ki[ko + 0]
		val ki01 = ki[ko + 1]
		val ki02 = ki[ko + 2]
		val ki10 = ki[ko + 3]
		val ki11 = ki[ko + 4]
		val ki12 = ki[ko + 5]
		val ki20 = ki[ko + 6]
		val ki21 = ki[ko + 7]
		val ki22 = ki[ko + 8]

		g6[0] += ki00 * d0 + ki10 * d1 + ki20 * d2
		g6[1] += ki01 * d0 + ki11 * d1 + ki21 * d2
		g6[2] += ki02 * d0 + ki12 * d1 + ki22 * d2

		if (!zeroKj) {
			val kj00 = cp * kj[ko + 0] + sp * kj[ko + 6]
			val kj01 = cp * kj[ko + 1] + sp * kj[ko + 7]
			val kj02 = cp * kj[ko + 2] + sp * kj[ko + 8]
			val kj10 = kj[ko + 3]
			val kj11 = kj[ko + 4]
			val kj12 = kj[ko + 5]
			val kj20 = -sp * kj[ko + 0] + cp * kj[ko + 6]
			val kj21 = -sp * kj[ko + 1] + cp * kj[ko + 7]
			val kj22 = -sp * kj[ko + 2] + cp * kj[ko + 8]

			g6[3] -= kj00 * d0 + kj10 * d1 + kj20 * d2
			g6[4] -= kj01 * d0 + kj11 * d1 + kj21 * d2
			g6[5] -= kj02 * d0 + kj12 * d1 + kj22 * d2

			h6[0 * 6 + 3] -= wt * (ki00 * kj00 + ki10 * kj10 + ki20 * kj20)
			h6[0 * 6 + 4] -= wt * (ki00 * kj01 + ki10 * kj11 + ki20 * kj21)
			h6[0 * 6 + 5] -= wt * (ki00 * kj02 + ki10 * kj12 + ki20 * kj22)
			h6[1 * 6 + 3] -= wt * (ki01 * kj00 + ki11 * kj10 + ki21 * kj20)
			h6[1 * 6 + 4] -= wt * (ki01 * kj01 + ki11 * kj11 + ki21 * kj21)
			h6[1 * 6 + 5] -= wt * (ki01 * kj02 + ki11 * kj12 + ki21 * kj22)
			h6[2 * 6 + 3] -= wt * (ki02 * kj00 + ki12 * kj10 + ki22 * kj20)
			h6[2 * 6 + 4] -= wt * (ki02 * kj01 + ki12 * kj11 + ki22 * kj21)
			h6[2 * 6 + 5] -= wt * (ki02 * kj02 + ki12 * kj12 + ki22 * kj22)
		}
	}
	for (r in 0 until 3) {
		for (c in 0 until 3) {
			h6[(c + 3) * 6 + r] = h6[r * 6 + (c + 3)]
		}
	}
	val ok = if (zeroKj) {
		val ok3 = IkMath.solveSpdCholeskyInPlace(3, ktkI, g6, u6, l6, regEps = 1e-12)
		u6[3] = 0.0
		u6[4] = 0.0
		u6[5] = 0.0
		ok3
	} else {
		IkMath.solveSpdCholeskyInPlace(6, h6, g6, u6, l6, regEps = 1e-12)
	}
	if (!ok) return 1e18
	for (c in 0 until 6) u6[c] = u6[c].coerceIn(-uCap, uCap)
	return evalPairFitLossAndWeights(ai, ki, aj, kj, m, zeroKj, cp, sp, u6, robustCauchy, cauchyC2, null)
}

internal fun UnifiedCalibrationSolver.pairAccelFitFast(
	ai: DoubleArray,
	ki: DoubleArray,
	aj: DoubleArray,
	kj: DoubleArray,
	m: Int,
	zeroKj: Boolean = false,
	nYaw: Int = 12,
	ridge: Double = 0.05,
	uCap: Double = 0.45,
	sc: PairFitScratch,
	robustCauchy: Boolean = false,
): PairFitResult {
	if (m <= 0) return PairFitResult(1e9, 0.0, DoubleArray(3), DoubleArray(3))
	val wFrame = if (robustCauchy) sc.weights.also { it.fill(1.0, 0, m) } else null
	var cauchyC2 = 0.0
	if (robustCauchy && wFrame != null) {
		val normMax = sc.norms
		for (t in 0 until m) {
			val ao = t * 3
			val ni = sqrt(ai[ao] * ai[ao] + ai[ao + 1] * ai[ao + 1] + ai[ao + 2] * ai[ao + 2])
			val nj = sqrt(aj[ao] * aj[ao] + aj[ao + 1] * aj[ao + 1] + aj[ao + 2] * aj[ao + 2])
			normMax[t] = max(ni, nj)
		}
		val sorted = normMax.copyInto(sc.sort, endIndex = m)
		IkMath.sortInPlace(sorted, m)
		val p75 = IkMath.percentileSorted(sorted, m, 75.0)
		val cap = max(2.5, 2.5 * p75)
		val cCauchy = max(0.35, 1.0 * p75)
		cauchyC2 = cCauchy * cCauchy
		for (t in 0 until m) {
			val nm = normMax[t]
			if (nm > cap) {
				val r = cap / nm
				wFrame[t] = r * r
			}
		}
	}
	val rDiag = ridge * m
	fillPairFitKtk(ki, kj, m, zeroKj, rDiag, wFrame, sc.ktkI, sc.ktkJ)

	var bestE = 1e18
	var bestPsi = 0.0
	val bestU = sc.bestU
	bestU.fill(0.0)
	val u6 = sc.u6

	for (g in 0 until nYaw) {
		val psi = -PI + 2.0 * PI * g.toDouble() / nYaw.toDouble()
		val e = solvePairFitWeightedAtYaw(
			ai, ki, aj, kj, m, zeroKj, rDiag, uCap, robustCauchy, cauchyC2, psi,
			wFrame, updateKtk = false, sc = sc,
		)
		if (e < bestE) {
			bestE = e
			bestPsi = psi
			System.arraycopy(u6, 0, bestU, 0, 6)
		}
	}
	var half = PI / nYaw
	for (level in 0 until 5) {
		val center = bestPsi
		for (sign in -1..1 step 2) {
			val psi = IkMath.wrapRad(center + sign * half)
			val e = solvePairFitWeightedAtYaw(
				ai, ki, aj, kj, m, zeroKj, rDiag, uCap, robustCauchy, cauchyC2, psi,
				wFrame, updateKtk = false, sc = sc,
			)
			if (e < bestE) {
				bestE = e
				bestPsi = psi
				System.arraycopy(u6, 0, bestU, 0, 6)
			}
		}
		half *= 0.5
	}

	if (robustCauchy && bestE < 1e17) {
		val wIrls = sc.weights
		val cp = cos(bestPsi)
		val sp = sin(bestPsi)
		for (it in 0 until 2) {
			evalPairFitLossAndWeights(ai, ki, aj, kj, m, zeroKj, cp, sp, bestU, true, cauchyC2, wIrls)
			val eRef = solvePairFitWeightedAtYaw(
				ai, ki, aj, kj, m, zeroKj, rDiag, uCap, robustCauchy, cauchyC2, bestPsi,
				wIrls, updateKtk = true, sc = sc,
			)
			if (eRef < bestE) {
				bestE = eRef
				System.arraycopy(u6, 0, bestU, 0, 6)
			}
		}
	}

	return PairFitResult(
		err = bestE,
		psi = bestPsi,
		ui = doubleArrayOf(bestU[0], bestU[1], bestU[2]),
		uj = doubleArrayOf(bestU[3], bestU[4], bestU[5]),
	)
}

// -----------------------------------------------------------------------
// Pre-factored 6x6 Cholesky all-48 (24 proper + 24 improper) Stage 0B solver (Bug #1)
// -----------------------------------------------------------------------

internal class All48PairResult(
	var eI: Double = 1e18,
	var bestO: Int = IkMath.O24_IDX_IDENTITY,
	var bestE: Double = 1e18,
	var ePrior: Double = 1e30,
	var bestImpO: Int = IkMath.O24_IDX_IDENTITY,
	var bestImpE: Double = Double.POSITIVE_INFINITY,
)

/**
 * L1-resident (`< 10 KiB`) exact pre-factored `6x6` Cholesky Gram cache for unweighted Stage 0B
 * (`ridge = 0.05`, `uCap = 0.45`, `regEps = 1e-12`, `strictSpd = false`).
 * Evaluates 100% of all `24` proper `O_24` + `24` improper `-O_24` ops across `12` coarse yaws
 * in `O(1)` per `(op, yaw)` with `5`-level yaw bisection and direct `O(m)` winner verification.
 */
internal class PairGramCache {
	companion object {
		private const val N_YAW = 12
		private const val RIDGE = 0.05
		private const val U_CAP = 0.45
		private const val REG_EPS = 1e-12
	}

	private val psiGrid = DoubleArray(N_YAW) { -PI + 2.0 * PI * it.toDouble() / N_YAW.toDouble() }
	private val cosGrid = DoubleArray(N_YAW) { cos(psiGrid[it]) }
	private val sinGrid = DoubleArray(N_YAW) { sin(psiGrid[it]) }

	private val ktkK = DoubleArray(9)
	private val ktkR = DoubleArray(9)
	private val mC = DoubleArray(9)
	private val mS = DoubleArray(9)
	private val mY = DoubleArray(9)
	private val vK = DoubleArray(IkMath.O24_COUNT * 3)
	private val vKrc = DoubleArray(3)
	private val vKrs = DoubleArray(3)
	private val vKry = DoubleArray(3)
	private val vRr = DoubleArray(3)
	private val wC = DoubleArray(IkMath.O24_COUNT * 3)
	private val wS = DoubleArray(IkMath.O24_COUNT * 3)
	private val wY = DoubleArray(IkMath.O24_COUNT * 3)
	private val cXz = DoubleArray(IkMath.O24_COUNT)
	private val sXz = DoubleArray(IkMath.O24_COUNT)
	private val yDot = DoubleArray(IkMath.O24_COUNT)

	private val h6UnregGrid = Array(N_YAW) { DoubleArray(36) }
	private val l6Grid = Array(N_YAW) { DoubleArray(36) }
	private val gridOk = BooleanArray(N_YAW)

	private val h6UnregTmp = DoubleArray(36)
	private val h6RegTmp = DoubleArray(36)
	private val l6Tmp = DoubleArray(36)
	private val g6Tmp = DoubleArray(6)
	private val u6Tmp = DoubleArray(6)
	private val bestUTmp = DoubleArray(6)

	private val coarseEProp = DoubleArray(IkMath.O24_COUNT)
	private val coarsePsiProp = DoubleArray(IkMath.O24_COUNT)
	private val coarseEImp = DoubleArray(IkMath.O24_COUNT)
	private val coarsePsiImp = DoubleArray(IkMath.O24_COUNT)

	private var sumA2K = 0.0
	private var sumA2R = 0.0
	private var curM = 0
	private var curRDiag = 0.0

	fun prepareCandidateSlot(kk: DoubleArray, acAll: Array<DoubleArray>, rawSumA2K: Double, m: Int) {
		sumA2K = rawSumA2K
		curM = m
		curRDiag = RIDGE * m.toDouble()
		ktkK.fill(0.0)
		for (t in 0 until m) {
			val ko = t * 9
			for (r in 0 until 3) {
				val k0 = kk[ko + r * 3 + 0]
				val k1 = kk[ko + r * 3 + 1]
				val k2 = kk[ko + r * 3 + 2]
				ktkK[0] += k0 * k0
				ktkK[1] += k0 * k1
				ktkK[2] += k0 * k2
				ktkK[4] += k1 * k1
				ktkK[5] += k1 * k2
				ktkK[8] += k2 * k2
			}
		}
		ktkK[3] = ktkK[1]
		ktkK[6] = ktkK[2]
		ktkK[7] = ktkK[5]

		for (o in 0 until IkMath.O24_COUNT) {
			val ac = acAll[o]
			var v0 = 0.0
			var v1 = 0.0
			var v2 = 0.0
			for (t in 0 until m) {
				val ao = t * 3
				val ko = t * 9
				val ax = ac[ao + 0]
				val ay = ac[ao + 1]
				val az = ac[ao + 2]
				v0 += kk[ko + 0] * ax + kk[ko + 3] * ay + kk[ko + 6] * az
				v1 += kk[ko + 1] * ax + kk[ko + 4] * ay + kk[ko + 7] * az
				v2 += kk[ko + 2] * ax + kk[ko + 5] * ay + kk[ko + 8] * az
			}
			val vo = o * 3
			vK[vo + 0] = v0
			vK[vo + 1] = v1
			vK[vo + 2] = v2
		}
	}

	private fun accumulatePairGrams(kk: DoubleArray, ar: DoubleArray, kr: DoubleArray, acAll: Array<DoubleArray>, m: Int) {
		ktkR.fill(0.0)
		mC.fill(0.0)
		mS.fill(0.0)
		mY.fill(0.0)
		vKrc.fill(0.0)
		vKrs.fill(0.0)
		vKry.fill(0.0)
		vRr.fill(0.0)

		for (t in 0 until m) {
			val ao = t * 3
			val ko = t * 9
			val ar0 = ar[ao + 0]
			val ar1 = ar[ao + 1]
			val ar2 = ar[ao + 2]

			val kk00 = kk[ko + 0]
			val kk01 = kk[ko + 1]
			val kk02 = kk[ko + 2]
			val kk10 = kk[ko + 3]
			val kk11 = kk[ko + 4]
			val kk12 = kk[ko + 5]
			val kk20 = kk[ko + 6]
			val kk21 = kk[ko + 7]
			val kk22 = kk[ko + 8]

			val kr00 = kr[ko + 0]
			val kr01 = kr[ko + 1]
			val kr02 = kr[ko + 2]
			val kr10 = kr[ko + 3]
			val kr11 = kr[ko + 4]
			val kr12 = kr[ko + 5]
			val kr20 = kr[ko + 6]
			val kr21 = kr[ko + 7]
			val kr22 = kr[ko + 8]

			ktkR[0] += kr00 * kr00 + kr10 * kr10 + kr20 * kr20
			ktkR[1] += kr00 * kr01 + kr10 * kr11 + kr20 * kr21
			ktkR[2] += kr00 * kr02 + kr10 * kr12 + kr20 * kr22
			ktkR[4] += kr01 * kr01 + kr11 * kr11 + kr21 * kr21
			ktkR[5] += kr01 * kr02 + kr11 * kr12 + kr21 * kr22
			ktkR[8] += kr02 * kr02 + kr12 * kr12 + kr22 * kr22

			vRr[0] += kr00 * ar0 + kr10 * ar1 + kr20 * ar2
			vRr[1] += kr01 * ar0 + kr11 * ar1 + kr21 * ar2
			vRr[2] += kr02 * ar0 + kr12 * ar1 + kr22 * ar2

			vKrc[0] += kk00 * ar0 + kk20 * ar2
			vKrc[1] += kk01 * ar0 + kk21 * ar2
			vKrc[2] += kk02 * ar0 + kk22 * ar2
			vKrs[0] += kk00 * ar2 - kk20 * ar0
			vKrs[1] += kk01 * ar2 - kk21 * ar0
			vKrs[2] += kk02 * ar2 - kk22 * ar0
			vKry[0] += kk10 * ar1
			vKry[1] += kk11 * ar1
			vKry[2] += kk12 * ar1

			mC[0] += kk00 * kr00 + kk20 * kr20
			mC[1] += kk00 * kr01 + kk20 * kr21
			mC[2] += kk00 * kr02 + kk20 * kr22
			mC[3] += kk01 * kr00 + kk21 * kr20
			mC[4] += kk01 * kr01 + kk21 * kr21
			mC[5] += kk01 * kr02 + kk21 * kr22
			mC[6] += kk02 * kr00 + kk22 * kr20
			mC[7] += kk02 * kr01 + kk22 * kr21
			mC[8] += kk02 * kr02 + kk22 * kr22

			mS[0] += kk00 * kr20 - kk20 * kr00
			mS[1] += kk00 * kr21 - kk20 * kr01
			mS[2] += kk00 * kr22 - kk20 * kr02
			mS[3] += kk01 * kr20 - kk21 * kr00
			mS[4] += kk01 * kr21 - kk21 * kr01
			mS[5] += kk01 * kr22 - kk21 * kr02
			mS[6] += kk02 * kr20 - kk22 * kr00
			mS[7] += kk02 * kr21 - kk22 * kr01
			mS[8] += kk02 * kr22 - kk22 * kr02

			mY[0] += kk10 * kr10
			mY[1] += kk10 * kr11
			mY[2] += kk10 * kr12
			mY[3] += kk11 * kr10
			mY[4] += kk11 * kr11
			mY[5] += kk11 * kr12
			mY[6] += kk12 * kr10
			mY[7] += kk12 * kr11
			mY[8] += kk12 * kr12
		}
		ktkR[3] = ktkR[1]
		ktkR[6] = ktkR[2]
		ktkR[7] = ktkR[5]

		for (o in 0 until IkMath.O24_COUNT) {
			val ac = acAll[o]
			var wc0 = 0.0
			var wc1 = 0.0
			var wc2 = 0.0
			var ws0 = 0.0
			var ws1 = 0.0
			var ws2 = 0.0
			var wy0 = 0.0
			var wy1 = 0.0
			var wy2 = 0.0
			var cxz = 0.0
			var sxz = 0.0
			var yd = 0.0
			for (t in 0 until m) {
				val ao = t * 3
				val ko = t * 9
				val ak0 = ac[ao + 0]
				val ak1 = ac[ao + 1]
				val ak2 = ac[ao + 2]
				val ar0 = ar[ao + 0]
				val ar1 = ar[ao + 1]
				val ar2 = ar[ao + 2]
				cxz += ak0 * ar0 + ak2 * ar2
				sxz += ak0 * ar2 - ak2 * ar0
				yd += ak1 * ar1

				val kr00 = kr[ko + 0]
				val kr01 = kr[ko + 1]
				val kr02 = kr[ko + 2]
				val kr10 = kr[ko + 3]
				val kr11 = kr[ko + 4]
				val kr12 = kr[ko + 5]
				val kr20 = kr[ko + 6]
				val kr21 = kr[ko + 7]
				val kr22 = kr[ko + 8]
				wc0 += kr00 * ak0 + kr20 * ak2
				wc1 += kr01 * ak0 + kr21 * ak2
				wc2 += kr02 * ak0 + kr22 * ak2
				ws0 += kr20 * ak0 - kr00 * ak2
				ws1 += kr21 * ak0 - kr01 * ak2
				ws2 += kr22 * ak0 - kr02 * ak2
				wy0 += kr10 * ak1
				wy1 += kr11 * ak1
				wy2 += kr12 * ak1
			}
			val vo = o * 3
			wC[vo + 0] = wc0
			wC[vo + 1] = wc1
			wC[vo + 2] = wc2
			wS[vo + 0] = ws0
			wS[vo + 1] = ws1
			wS[vo + 2] = ws2
			wY[vo + 0] = wy0
			wY[vo + 1] = wy1
			wY[vo + 2] = wy2
			cXz[o] = cxz
			sXz[o] = sxz
			yDot[o] = yd
		}
	}

	private fun buildH6AtTrig(cp: Double, sp: Double, outUnreg: DoubleArray, outReg: DoubleArray) {
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				val kVal = ktkK[r * 3 + c]
				val rVal = ktkR[r * 3 + c]
				val cVal = -(cp * mC[r * 3 + c] + sp * mS[r * 3 + c] + mY[r * 3 + c])
				val i0 = r * 6 + c
				val i1 = (r + 3) * 6 + (c + 3)
				val i2 = r * 6 + (c + 3)
				val i3 = (c + 3) * 6 + r
				outUnreg[i0] = kVal
				outUnreg[i1] = rVal
				outUnreg[i2] = cVal
				outUnreg[i3] = cVal
				outReg[i0] = if (r == c) kVal + curRDiag else kVal
				outReg[i1] = if (r == c) rVal + curRDiag else rVal
				outReg[i2] = cVal
				outReg[i3] = cVal
			}
		}
	}

	private fun evalFromFactored(o: Int, sgn: Double, cp: Double, sp: Double, l6: DoubleArray, h6Unreg: DoubleArray): Double {
		val vo = o * 3
		g6Tmp[0] = (cp * vKrc[0] + sp * vKrs[0] + vKry[0]) - sgn * vK[vo + 0]
		g6Tmp[1] = (cp * vKrc[1] + sp * vKrs[1] + vKry[1]) - sgn * vK[vo + 1]
		g6Tmp[2] = (cp * vKrc[2] + sp * vKrs[2] + vKry[2]) - sgn * vK[vo + 2]
		g6Tmp[3] = -vRr[0] + sgn * (cp * wC[vo + 0] + sp * wS[vo + 0] + wY[vo + 0])
		g6Tmp[4] = -vRr[1] + sgn * (cp * wC[vo + 1] + sp * wS[vo + 1] + wY[vo + 1])
		g6Tmp[5] = -vRr[2] + sgn * (cp * wC[vo + 2] + sp * wS[vo + 2] + wY[vo + 2])
		if (!IkMath.solveFromCholeskyInPlace(6, l6, g6Tmp, u6Tmp)) return 1e18
		for (c in 0 until 6) u6Tmp[c] = u6Tmp[c].coerceIn(-U_CAP, U_CAP)
		var uDotG = 0.0
		var uHu = 0.0
		for (r in 0 until 6) {
			val ur = u6Tmp[r]
			uDotG += ur * g6Tmp[r]
			val rOff = r * 6
			var rowDot = 0.0
			for (c in 0 until 6) rowDot += h6Unreg[rOff + c] * u6Tmp[c]
			uHu += ur * rowDot
		}
		val dNorm2 = sumA2K + sumA2R - 2.0 * sgn * (cp * cXz[o] + sp * sXz[o] + yDot[o])
		val sse = dNorm2 - 2.0 * uDotG + uHu
		return if (sse > 0.0) sse / curM.toDouble() else 0.0
	}

	private fun evalAtArbitraryYaw(o: Int, sgn: Double, psi: Double): Double {
		val cp = cos(psi)
		val sp = sin(psi)
		buildH6AtTrig(cp, sp, h6UnregTmp, h6RegTmp)
		if (!IkMath.choleskyFactorSpdInPlace(6, h6RegTmp, l6Tmp, REG_EPS, false)) return 1e18
		return evalFromFactored(o, sgn, cp, sp, l6Tmp, h6UnregTmp)
	}

	private fun refineAndVerifyDirect(
		o: Int,
		sgn: Double,
		initPsi: Double,
		ac: DoubleArray,
		kk: DoubleArray,
		ar: DoubleArray,
		kr: DoubleArray,
		m: Int,
	): Double {
		var bestPsi = initPsi
		var bestE = evalAtArbitraryYaw(o, sgn, initPsi)
		System.arraycopy(u6Tmp, 0, bestUTmp, 0, 6)
		var half = PI / N_YAW.toDouble()
		for (level in 0 until 5) {
			val center = bestPsi
			for (sign in -1..1 step 2) {
				val psi = IkMath.wrapRad(center + sign * half)
				val e = evalAtArbitraryYaw(o, sgn, psi)
				if (e < bestE) {
					bestE = e
					bestPsi = psi
					System.arraycopy(u6Tmp, 0, bestUTmp, 0, 6)
				}
			}
			half *= 0.5
		}
		if (bestE >= 1e17) return bestE
		// Direct O(m) residual verification eliminates any floating-point cancellation error.
		val cp = cos(bestPsi)
		val sp = sin(bestPsi)
		val u0 = bestUTmp[0]
		val u1 = bestUTmp[1]
		val u2 = bestUTmp[2]
		val u3 = bestUTmp[3]
		val u4 = bestUTmp[4]
		val u5 = bestUTmp[5]
		var sumSq = 0.0
		for (t in 0 until m) {
			val ao = t * 3
			val ko = t * 9
			var r0 = sgn * ac[ao + 0] + kk[ko + 0] * u0 + kk[ko + 1] * u1 + kk[ko + 2] * u2
			var r1 = sgn * ac[ao + 1] + kk[ko + 3] * u0 + kk[ko + 4] * u1 + kk[ko + 5] * u2
			var r2 = sgn * ac[ao + 2] + kk[ko + 6] * u0 + kk[ko + 7] * u1 + kk[ko + 8] * u2
			val aj0 = ar[ao + 0] + kr[ko + 0] * u3 + kr[ko + 1] * u4 + kr[ko + 2] * u5
			val aj1 = ar[ao + 1] + kr[ko + 3] * u3 + kr[ko + 4] * u4 + kr[ko + 5] * u5
			val aj2 = ar[ao + 2] + kr[ko + 6] * u3 + kr[ko + 7] * u4 + kr[ko + 8] * u5
			r0 -= (cp * aj0 + sp * aj2)
			r1 -= aj1
			r2 -= (-sp * aj0 + cp * aj2)
			sumSq += r0 * r0 + r1 * r1 + r2 * r2
		}
		return sumSq / m.toDouble()
	}

	fun evalAll48AgainstRef(
		acAll: Array<DoubleArray>,
		kk: DoubleArray,
		ar: DoubleArray,
		kr: DoubleArray,
		rawSumA2R: Double,
		m: Int,
		priorOp: Int,
		hasPriorOp: Boolean,
		out: All48PairResult,
	) {
		sumA2R = rawSumA2R
		accumulatePairGrams(kk, ar, kr, acAll, m)
		for (g in 0 until N_YAW) {
			buildH6AtTrig(cosGrid[g], sinGrid[g], h6UnregGrid[g], h6RegTmp)
			gridOk[g] = IkMath.choleskyFactorSpdInPlace(6, h6RegTmp, l6Grid[g], REG_EPS, false)
		}

		// Exact coarse sweep across all 24 proper and 24 improper ops.
		for (o in 0 until IkMath.O24_COUNT) {
			var bestP = 1e18
			var psiP = 0.0
			var bestN = 1e18
			var psiN = 0.0
			for (g in 0 until N_YAW) {
				if (!gridOk[g]) continue
				val cp = cosGrid[g]
				val sp = sinGrid[g]
				val eP = evalFromFactored(o, 1.0, cp, sp, l6Grid[g], h6UnregGrid[g])
				if (eP < bestP) {
					bestP = eP
					psiP = psiGrid[g]
				}
				val eN = evalFromFactored(o, -1.0, cp, sp, l6Grid[g], h6UnregGrid[g])
				if (eN < bestN) {
					bestN = eN
					psiN = psiGrid[g]
				}
			}
			coarseEProp[o] = bestP
			coarsePsiProp[o] = psiP
			coarseEImp[o] = bestN
			coarsePsiImp[o] = psiN
		}

		var topP1 = -1
		var topP2 = -1
		var eP1 = Double.POSITIVE_INFINITY
		var eP2 = Double.POSITIVE_INFINITY
		for (o in 1 until IkMath.O24_COUNT) {
			val e = coarseEProp[o]
			if (e < eP1) {
				eP2 = eP1
				topP2 = topP1
				eP1 = e
				topP1 = o
			} else if (e < eP2) {
				eP2 = e
				topP2 = o
			}
		}

		var topN1 = 0
		var topN2 = -1
		var eN1 = Double.POSITIVE_INFINITY
		var eN2 = Double.POSITIVE_INFINITY
		for (o in 0 until IkMath.O24_COUNT) {
			val e = coarseEImp[o]
			if (e < eN1) {
				eN2 = eN1
				topN2 = topN1
				eN1 = e
				topN1 = o
			} else if (e < eN2) {
				eN2 = e
				topN2 = o
			}
		}

		val eI = refineAndVerifyDirect(IkMath.O24_IDX_IDENTITY, 1.0, coarsePsiProp[0], acAll[0], kk, ar, kr, m)
		var bestO = IkMath.O24_IDX_IDENTITY
		var bestE = eI
		var ePrior = 1e30

		if (topP1 in 1 until IkMath.O24_COUNT) {
			val e = refineAndVerifyDirect(topP1, 1.0, coarsePsiProp[topP1], acAll[topP1], kk, ar, kr, m)
			if (hasPriorOp && topP1 == priorOp) ePrior = e
			if (e < bestE) {
				bestE = e
				bestO = topP1
			}
		}
		if (topP2 in 1 until IkMath.O24_COUNT && topP2 != topP1) {
			val e = refineAndVerifyDirect(topP2, 1.0, coarsePsiProp[topP2], acAll[topP2], kk, ar, kr, m)
			if (hasPriorOp && topP2 == priorOp) ePrior = e
			if (e < bestE) {
				bestE = e
				bestO = topP2
			}
		}
		if (hasPriorOp && priorOp != topP1 && priorOp != topP2) {
			val e = refineAndVerifyDirect(priorOp, 1.0, coarsePsiProp[priorOp], acAll[priorOp], kk, ar, kr, m)
			ePrior = e
			if (e < bestE) {
				bestE = e
				bestO = priorOp
			}
		}

		var bestImpO = topN1
		var bestImpE = refineAndVerifyDirect(topN1, -1.0, coarsePsiImp[topN1], acAll[topN1], kk, ar, kr, m)
		if (topN2 in 0 until IkMath.O24_COUNT && topN2 != topN1) {
			val e = refineAndVerifyDirect(topN2, -1.0, coarsePsiImp[topN2], acAll[topN2], kk, ar, kr, m)
			if (e < bestImpE) {
				bestImpE = e
				bestImpO = topN2
			}
		}

		out.eI = eI
		out.bestO = bestO
		out.bestE = bestE
		out.ePrior = ePrior
		out.bestImpO = bestImpO
		out.bestImpE = bestImpE
	}
}

// -----------------------------------------------------------------------
// Shared matrix/K slicing & zero-boxing excited frame selection
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.sliceSlotMatricesAndK(
	proc: PreprocessedStream,
	slot: Int,
	sel: IntArray,
	rRaw0: DoubleArray?,
	outR: DoubleArray,
	outK: DoubleArray,
	outA: DoubleArray?,
) {
	val qArr = proc.qFilt[slot]!!
	val wArr = proc.wFilt[slot]!!
	val alArr = proc.alphaFilt[slot]!!
	val aArr = proc.aFilt[slot]
	val rTmp = DoubleArray(9)
	for (si in sel.indices) {
		val i = sel[si]
		IkMath.quatToMat3F(qArr, i * 4, rTmp, 0)
		val ro = si * 9
		if (rRaw0 != null) {
			IkMath.mat3MulTransB(rTmp, 0, rRaw0, 0, outR, ro)
		} else {
			System.arraycopy(rTmp, 0, outR, ro, 9)
		}
		val wOff = i * 3
		buildKWorldOnMat3(
			outR,
			ro,
			wArr[wOff + 0].toDouble(),
			wArr[wOff + 1].toDouble(),
			wArr[wOff + 2].toDouble(),
			alArr[wOff + 0].toDouble(),
			alArr[wOff + 1].toDouble(),
			alArr[wOff + 2].toDouble(),
			outK,
			ro,
		)
		if (outA != null) {
			val ao = si * 3
			if (aArr != null) {
				outA[ao + 0] = aArr[wOff + 0].toDouble()
				outA[ao + 1] = aArr[wOff + 1].toDouble()
				outA[ao + 2] = aArr[wOff + 2].toDouble()
			} else {
				outA[ao + 0] = 0.0
				outA[ao + 1] = 0.0
				outA[ao + 2] = 0.0
			}
		}
	}
}

internal fun UnifiedCalibrationSolver.sliceHmdKAndA(
	proc: PreprocessedStream,
	sel: IntArray,
	outR: DoubleArray,
	outK: DoubleArray,
	outA: DoubleArray,
) {
	for (si in sel.indices) {
		val i = sel[si]
		val ro = si * 9
		IkMath.quatToMat3F(proc.hmdQuat, i * 4, outR, ro)
		val wOff = i * 3
		buildKWorldOnMat3(
			outR,
			ro,
			proc.hmdW[wOff + 0].toDouble(),
			proc.hmdW[wOff + 1].toDouble(),
			proc.hmdW[wOff + 2].toDouble(),
			proc.hmdAlpha[wOff + 0].toDouble(),
			proc.hmdAlpha[wOff + 1].toDouble(),
			proc.hmdAlpha[wOff + 2].toDouble(),
			outK,
			ro,
		)
		outA[si * 3 + 0] = proc.hmdAcc[wOff + 0].toDouble()
		outA[si * 3 + 1] = proc.hmdAcc[wOff + 1].toDouble()
		outA[si * 3 + 2] = proc.hmdAcc[wOff + 2].toDouble()
	}
}

private fun norm3F(v: FloatArray, o: Int): Double {
	val x = v[o].toDouble()
	val y = v[o + 1].toDouble()
	val z = v[o + 2].toDouble()
	return sqrt(x * x + y * y + z * z)
}

/** Rank physical motion without treating an absent accelerometer as a zero reading. */
internal fun UnifiedCalibrationSolver.jointExcitation(proc: PreprocessedStream, slots: List<Int>): DoubleArray {
	val values = DoubleArray(slots.size)
	return DoubleArray(proc.n) { i ->
		if (!proc.hmdOk[i]) return@DoubleArray 0.0
		val o = i * 3
		var count = 0
		for (index in slots.indices) {
			val k = slots[index]
			if (!proc.accelOk[k]!![i]) return@DoubleArray 0.0
			val a = proc.aFilt[k]!!
			values[count++] = norm3F(a, o)
		}
		val body = if (count > 0) IkMath.medianInPlace(values, count) else 0.0
		max(body, norm3F(proc.hmdAcc, o))
	}
}

/** Zero-boxing in-place heapsort of [idx] in descending order of [exc] (higher index wins exact ties). */
private fun sortIdxByExcDescInPlace(idx: IntArray, exc: DoubleArray, count: Int) {
	if (count <= 1) return
	fun isLowerPriority(a: Int, b: Int): Boolean {
		val ea = exc[a]
		val eb = exc[b]
		return ea < eb || (ea == eb && a < b)
	}
	fun siftDown(rootStart: Int, end: Int) {
		var root = rootStart
		while (true) {
			val left = (root shl 1) + 1
			if (left > end) return
			var smallest = root
			if (isLowerPriority(idx[left], idx[smallest])) smallest = left
			val right = left + 1
			if (right <= end && isLowerPriority(idx[right], idx[smallest])) smallest = right
			if (smallest == root) return
			val tmp = idx[root]
			idx[root] = idx[smallest]
			idx[smallest] = tmp
			root = smallest
		}
	}
	for (start in (count - 2) ushr 1 downTo 0) siftDown(start, count - 1)
	for (end in count - 1 downTo 1) {
		val tmp = idx[0]
		idx[0] = idx[end]
		idx[end] = tmp
		siftDown(0, end - 1)
	}
}

internal fun UnifiedCalibrationSolver.selectExcitedIndices(
	exc: DoubleArray,
	thresh: Double,
	minCount: Int,
	maxCount: Int,
	fallbackTop: Int,
): IntArray {
	val n = exc.size
	if (n == 0) return IntArray(0)
	var cnt = 0
	for (i in 0 until n) if (exc[i] > thresh) cnt++
	if (cnt < minCount) {
		var posCnt = 0
		for (i in 0 until n) if (exc[i] > 0.0) posCnt++
		if (posCnt == 0) return IntArray(0)
		val posIdx = IntArray(posCnt)
		var p = 0
		for (i in 0 until n) if (exc[i] > 0.0) posIdx[p++] = i
		val take = min(fallbackTop, posCnt)
		sortIdxByExcDescInPlace(posIdx, exc, posCnt)
		val out = IntArray(take) { posIdx[it] }
		out.sort()
		return out
	}
	val rawSel = IntArray(cnt)
	var p = 0
	for (i in 0 until n) if (exc[i] > thresh) rawSel[p++] = i
	if (cnt <= maxCount) return rawSel
	return IntArray(maxCount) { j ->
		val pos = if (maxCount > 1) ((j.toLong() * (cnt - 1).toLong()) / (maxCount - 1).toLong()).toInt() else 0
		rawSel[pos]
	}
}

package dev.slimevr.tracking.processor.ik

import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Legacy zero-phase batch `zpSVF4` (`fc = 4.5 Hz`) warm-start solver extracted out of
 * [OnlineTrackerPositionEstimator] (zero production callers; retained for regression and
 * `-Xmx128M` heap-ballast streaming verification in unit tests).
 */
object OtpeLegacyBatchWarmStart {
	private const val BATCH_MIN_K_FROB = 2.0
	private const val BATCH_WEAK_EIG_REF = 25.0
	private const val BATCH_WEAK_EIG_POW = 1.5
	private const val BATCH_BCLS_RAW_MIN = 12.0
	private const val BATCH_BCLS_NOISE_MULT = 2.5

	private class FilteredTrackerSlot(
		val aF: FloatArray,
		val kF: FloatArray,
		val fresh: BooleanArray,
	)

	private fun clampRadialAndNorm3(v: DoubleArray, off: Int, maxRad: Double, maxNorm: Double) {
		val rad = hypot(v[off], v[off + 2])
		if (rad > maxRad && rad > 1e-12) {
			val sr = maxRad / rad
			v[off] *= sr
			v[off + 2] *= sr
		}
		IkDefaults.clampVec3Norm(v, off, maxNorm)
	}

	private fun maxWarmStartRadial(e: Int, isChild: Boolean): Double = when (e) {
		0 -> 0.13
		1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> if (isChild) 0.22 else 0.14
		2, 3 -> if (isChild) 0.13 else 0.295
		4, 5 -> if (isChild) 0.11 else 0.13
		6, 7 -> if (isChild) 0.13 else 0.295
		else -> 0.295
	}

	private fun clampEndpointDeviation3(v: DoubleArray, off: Int, nom: DoubleArray, maxDev: Double) {
		val dx = v[off] - nom[off]
		val dy = v[off + 1] - nom[off + 1]
		val dz = v[off + 2] - nom[off + 2]
		val dist = sqrt(dx * dx + dy * dy + dz * dz)
		if (dist > maxDev && dist > 1e-12) {
			val s = maxDev / dist
			v[off] = nom[off] + dx * s
			v[off + 1] = nom[off + 1] + dy * s
			v[off + 2] = nom[off + 2] + dz * s
		}
	}

	/**
	 * Solves batch zero-phase 8th-order SVF4 (`fc = 4.5 Hz`) 3D strap lever arms with Cauchy-4 IRLS
	 * and quiet-calibrated BCLS debiasing, returning an active-topology map safe for `loadWarmStart*`.
	 */
	fun solveBatchZpSvf4WarmStart(
		n: Int,
		tSec: DoubleArray,
		rAligned: DoubleArray,
		aWorld: DoubleArray,
		freshMask: IntArray,
		hasWaist: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		upperChestLen: Double,
		chestLen: Double,
		waistLen: Double,
		hipLen: Double,
		upperLegLen: Double,
		lowerLegLen: Double,
		upperArmLen: Double,
		hipsWidth: Double,
		shouldersWidth: Double,
		uPriors: Array<DoubleArray>? = null,
	): Map<String, DoubleArray> {
		if (n < 25 || tSec.size < n || rAligned.size < n * 81 || aWorld.size < n * 27 || freshMask.size < n) {
			return solveBatchZpSvf4WarmStartStreaming(
				n = 0,
				tSec = tSec,
				freshMask = freshMask,
				extractTracker = { _, _, _, _ -> },
				hasWaist = hasWaist,
				hasLeftArm = hasLeftArm,
				hasRightArm = hasRightArm,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				upperArmLen = upperArmLen,
				hipsWidth = hipsWidth,
				shouldersWidth = shouldersWidth,
				uPriors = uPriors,
			)
		}
		return solveBatchZpSvf4WarmStartStreaming(
			n = n,
			tSec = tSec,
			freshMask = freshMask,
			extractTracker = { k, outR9, outA3, outFresh ->
				val bit = 1 shl k
				for (i in 0 until n) {
					val aOff = i * 27 + k * 3
					val rOff = i * 81 + k * 9
					var ok = (freshMask[i] and bit) != 0
					if (ok) {
						for (m in 0 until 3) {
							if (!aWorld[aOff + m].isFinite()) {
								ok = false
								break
							}
						}
					}
					if (ok) {
						for (m in 0 until 9) {
							if (!rAligned[rOff + m].isFinite()) {
								ok = false
								break
							}
						}
					}
					outFresh[i] = ok
					val dstA = i * 3
					val dstR = i * 9
					if (ok) {
						outA3[dstA + 0] = aWorld[aOff + 0]
						outA3[dstA + 1] = aWorld[aOff + 1]
						outA3[dstA + 2] = aWorld[aOff + 2]
						System.arraycopy(rAligned, rOff, outR9, dstR, 9)
					} else {
						outA3[dstA + 0] = 0.0
						outA3[dstA + 1] = 0.0
						outA3[dstA + 2] = 0.0
						outR9.fill(0.0, dstR, dstR + 9)
						outR9[dstR + 0] = 1.0
						outR9[dstR + 4] = 1.0
						outR9[dstR + 8] = 1.0
					}
				}
			},
			hasWaist = hasWaist,
			hasLeftArm = hasLeftArm,
			hasRightArm = hasRightArm,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			upperArmLen = upperArmLen,
			hipsWidth = hipsWidth,
			shouldersWidth = shouldersWidth,
			uPriors = uPriors,
		)
	}

	/**
	 * Memory-bounded tree-ordered batch `zpSVF4` (`fc = 4.5 Hz`) warm-start solver.
	 * Filters at most one tracker at a time (`d = 9` / `d = 3`) via [IkMath.zpSvf4AndAccelOptional]
	 * and holds at most 3 compact `FloatArray` tracker slots simultaneously across the body tree.
	 */
	internal fun solveBatchZpSvf4WarmStartStreaming(
		n: Int,
		tSec: DoubleArray,
		freshMask: IntArray,
		extractTracker: (k: Int, outR9: DoubleArray, outA3: DoubleArray, outFresh: BooleanArray) -> Unit,
		hasWaist: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		upperChestLen: Double,
		chestLen: Double,
		waistLen: Double,
		hipLen: Double,
		upperLegLen: Double,
		lowerLegLen: Double,
		upperArmLen: Double,
		hipsWidth: Double,
		shouldersWidth: Double,
		uPriors: Array<DoubleArray>? = null,
	): Map<String, DoubleArray> {
		val anatCold = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			upperArmLen = upperArmLen,
			hipsWidth = hipsWidth,
			shouldersWidth = shouldersWidth,
		)
		val priors = if (uPriors != null && uPriors.size >= IkDefaults.TOTAL_EDGE_SLOTS) uPriors else anatCold
		val edges = OnlineTrackerPositionEstimator.EDGES
		val edgeHipChest = OnlineTrackerPositionEstimator.EDGE_HIP_CHEST
		val activeEdges = ArrayList<OnlineTrackerPositionEstimator.EdgeDef>(8).apply {
			if (hasWaist) {
				add(edges[0])
				add(edges[1])
			} else {
				add(edgeHipChest)
			}
			add(edges[2])
			add(edges[3])
			add(edges[4])
			add(edges[5])
			if (hasLeftArm) add(edges[6])
			if (hasRightArm) add(edges[7])
		}
		val out = LinkedHashMap<String, DoubleArray>(activeEdges.size)
		for (ed in activeEdges) {
			out[ed.name] = anatCold[ed.index].copyOf()
		}
		if (n < 25 || tSec.size < n || freshMask.size < n) {
			return out
		}

		val lHp = max(0.02, hipLen)
		val lCh = max(0.10, upperChestLen + chestLen)
		val lTh = max(0.10, upperLegLen)
		val lSn = max(0.10, lowerLegLen)
		val lUa = max(0.10, upperArmLen)

		val maxDtS = OnlineTrackerPositionEstimator.MAX_DT_S
		val dtV = DoubleArray(n)
		val dt0 = if (n >= 2) tSec[1] - tSec[0] else 0.006
		dtV[0] = if (dt0.isFinite()) dt0.coerceIn(0.0, maxDtS) else 0.0
		for (i in 1 until n) {
			val d = tSec[i] - tSec[i - 1]
			dtV[i] = if (d.isFinite()) d.coerceIn(0.0, maxDtS) else 0.0
		}

		val t0 = tSec[0]
		val tEnd = tSec[n - 1]
		val interior = BooleanArray(n)
		var interiorCount = 0
		for (i in 0 until n) {
			val inWin = tSec[i] >= t0 + 0.35 && tSec[i] <= tEnd - 0.35
			interior[i] = inWin
			if (inWin) interiorCount++
		}
		if (interiorCount < 30) {
			interior.fill(true)
		}

		// Single-tracker Double filter scratch (reused in-place across all trackers) + 3 compact FloatArray tree slots.
		val rBuf = DoubleArray(n * 9)
		val aBuf = DoubleArray(n * 3)
		val slotHip = FilteredTrackerSlot(FloatArray(n * 3), FloatArray(n * 9), BooleanArray(n))
		val slotA = FilteredTrackerSlot(FloatArray(n * 3), FloatArray(n * 9), BooleanArray(n))
		val slotB = FilteredTrackerSlot(FloatArray(n * 3), FloatArray(n * 9), BooleanArray(n))

		val sigK = Array(OnlineTrackerPositionEstimator.NUM_TRACKERS) { DoubleArray(9) }
		val quietFrobSq = OnlineTrackerPositionEstimator.BCLS_QUIET_K_FROB_MAX * OnlineTrackerPositionEstimator.BCLS_QUIET_K_FROB_MAX

		fun prepareTrackerSlot(k: Int, dst: FilteredTrackerSlot) {
			extractTracker(k, rBuf, aBuf, dst.fresh)
			IkMath.zpSvf4AndAccelOptional(
				x = aBuf,
				n = n,
				d = 3,
				t = tSec,
				fcHz = 4.5,
				gapResetS = maxDtS,
				outFilt = aBuf,
				outD2 = null,
			)
			IkMath.zpSvf4AndAccelOptional(
				x = rBuf,
				n = n,
				d = 9,
				t = tSec,
				fcHz = 4.5,
				gapResetS = maxDtS,
				outFilt = null,
				outD2 = rBuf,
			)

			var qDtSum = 0.0
			val sig = sigK[k]
			sig.fill(0.0)
			val fresh = dst.fresh
			for (i in 0 until n) {
				if (!interior[i] || !fresh[i]) continue
				val kOff = i * 9
				var kSq = 0.0
				for (m in 0 until 9) {
					val kv = rBuf[kOff + m]
					kSq += kv * kv
				}
				if (!kSq.isFinite() || kSq >= quietFrobSq) continue
				val dt = dtV[i]
				if (dt <= 0.0) continue
				qDtSum += dt
				for (r in 0 until 3) {
					val k0r = rBuf[kOff + r]
					val k1r = rBuf[kOff + 3 + r]
					val k2r = rBuf[kOff + 6 + r]
					for (c in r until 3) {
						val v = dt * (k0r * rBuf[kOff + c] + k1r * rBuf[kOff + 3 + c] + k2r * rBuf[kOff + 6 + c])
						sig[r * 3 + c] += v
						if (c != r) sig[c * 3 + r] += v
					}
				}
			}
			if (qDtSum >= OnlineTrackerPositionEstimator.BCLS_MIN_QUIET_DT_S) {
				val inv = 1.0 / qDtSum
				for (m in 0 until 9) sig[m] *= inv
			} else {
				sig.fill(0.0)
				sig[0] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
				sig[4] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
				sig[8] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
			}

			val aDst = dst.aF
			for (i in 0 until n * 3) aDst[i] = aBuf[i].toFloat()
			val kDst = dst.kF
			for (i in 0 until n * 9) kDst[i] = rBuf[i].toFloat()
		}

		val charLens = doubleArrayOf(0.24, 0.32, 0.42, 0.42, 0.46, 0.46, 0.30, 0.30, 0.56)
		val lam = OnlineTrackerPositionEstimator.COLD_LAMBDA
		val gRaw = DoubleArray(36)
		val rhsE = DoubleArray(6)
		val bias6 = DoubleArray(36)
		val matBiasFlat = DoubleArray(36)
		val matDiffFlat = DoubleArray(36)
		val matDebFlat = DoubleArray(36)
		val workA6 = DoubleArray(36)
		val vMat6 = DoubleArray(36)
		val eigs6 = DoubleArray(6)
		val lFlat6 = DoubleArray(36)
		val sol6 = DoubleArray(6)
		val rhsDeb = DoubleArray(6)
		val aMat = DoubleArray(18)
		val yVec = DoubleArray(3)
		val ebFl = DoubleArray(6)
		val lamMode = DoubleArray(6)
		val uPr = DoubleArray(6)
		val uCur = DoubleArray(6)

		fun solveEdge(ed: OnlineTrackerPositionEstimator.EdgeDef, pSlot: FilteredTrackerSlot, cSlot: FilteredTrackerSlot) {
			val e = ed.index
			val p = ed.parent
			val c = ed.child
			val nom = anatCold[e]
			val pFresh = pSlot.fresh
			val cFresh = cSlot.fresh
			val pAF = pSlot.aF
			val pKF = pSlot.kF
			val cAF = cSlot.aF
			val cKF = cSlot.kF
			var validCount = 0
			for (i in 0 until n) {
				if (interior[i] && pFresh[i] && cFresh[i]) validCount++
			}
			if (validCount < 25) {
				out[ed.name] = nom.copyOf()
				return
			}

			val srcPrior = if (priors[e].size == 6) priors[e] else nom
			System.arraycopy(srcPrior, 0, uPr, 0, 6)
			System.arraycopy(srcPrior, 0, uCur, 0, 6)

			val dBase = max(
				OnlineTrackerPositionEstimator.CAUCHY_FLOOR_MPS2,
				OnlineTrackerPositionEstimator.CAUCHY_EDGE_LEN_COEFF * charLens[e],
			)
			val maxAccSq = OnlineTrackerPositionEstimator.MAX_ACC_MPS2 * OnlineTrackerPositionEstimator.MAX_ACC_MPS2
			val maxKFrobSq = OnlineTrackerPositionEstimator.MAX_K_FROB * OnlineTrackerPositionEstimator.MAX_K_FROB
			var wDtSum = 0.0
			for (iter in 0 until 4) {
				gRaw.fill(0.0)
				rhsE.fill(0.0)
				wDtSum = 0.0
				for (i in 0 until n) {
					if (!interior[i] || !pFresh[i] || !cFresh[i]) continue
					val dt = dtV[i]
					if (dt <= 0.0) continue
					val kOff = i * 9
					val aOff = i * 3
					var apSq = 0.0
					var acSq = 0.0
					for (m in 0 until 3) {
						val ap = pAF[aOff + m].toDouble()
						val ac = cAF[aOff + m].toDouble()
						apSq += ap * ap
						acSq += ac * ac
					}
					if (!apSq.isFinite() || !acSq.isFinite() || apSq > maxAccSq || acSq > maxAccSq) {
						continue
					}
					var kpSq = 0.0
					var kcSq = 0.0
					for (m in 0 until 9) {
						val kpVal = pKF[kOff + m].toDouble()
						val kcVal = cKF[kOff + m].toDouble()
						kpSq += kpVal * kpVal
						kcSq += kcVal * kcVal
					}
					if (!kpSq.isFinite() || !kcSq.isFinite() || kpSq > maxKFrobSq || kcSq > maxKFrobSq) {
						continue
					}
					val kp = sqrt(kpSq)
					val kc = sqrt(kcSq)
					if (max(kp, kc) < BATCH_MIN_K_FROB) continue
					if (e in 2..5 && kc < BATCH_MIN_K_FROB) continue

					var rSq = 0.0
					var ySq = 0.0
					for (row in 0 until 3) {
						val kRow = kOff + row * 3
						val aRow = row * 6
						aMat[aRow + 0] = pKF[kRow + 0].toDouble()
						aMat[aRow + 1] = pKF[kRow + 1].toDouble()
						aMat[aRow + 2] = pKF[kRow + 2].toDouble()
						aMat[aRow + 3] = -cKF[kRow + 0].toDouble()
						aMat[aRow + 4] = -cKF[kRow + 1].toDouble()
						aMat[aRow + 5] = -cKF[kRow + 2].toDouble()
						val yVal = cAF[aOff + row].toDouble() - pAF[aOff + row].toDouble()
						yVec[row] = yVal
						ySq += yVal * yVal
						val pred = aMat[aRow + 0] *
							uCur[0] +
							aMat[aRow + 1] *
							uCur[1] +
							aMat[aRow + 2] *
							uCur[2] +
							aMat[aRow + 3] *
							uCur[3] +
							aMat[aRow + 4] *
							uCur[4] +
							aMat[aRow + 5] *
							uCur[5]
						val res = yVal - pred
						rSq += res * res
					}
					if (!rSq.isFinite() || !ySq.isFinite()) continue
					val dSc = dBase + OnlineTrackerPositionEstimator.CAUCHY_Y_ALPHA * sqrt(ySq)
					val ratioSq = rSq / (dSc * dSc)
					val dtC = dt / (1.0 + ratioSq * ratioSq)
					wDtSum += dtC
					for (a in 0 until 6) {
						val a0 = aMat[a]
						val a1 = aMat[6 + a]
						val a2 = aMat[12 + a]
						rhsE[a] += dtC * (a0 * yVec[0] + a1 * yVec[1] + a2 * yVec[2])
						for (b in a until 6) {
							val v = dtC * (a0 * aMat[b] + a1 * aMat[6 + b] + a2 * aMat[12 + b])
							gRaw[a * 6 + b] += v
							if (b != a) gRaw[b * 6 + a] += v
						}
					}
				}

				bias6.fill(0.0)
				val sigP = sigK[p]
				val sigC = sigK[c]
				for (r in 0 until 3) {
					for (col in 0 until 3) {
						bias6[r * 6 + col] = wDtSum * sigP[r * 3 + col]
						bias6[(3 + r) * 6 + (3 + col)] = wDtSum * sigC[r * 3 + col]
					}
				}

				if (!IkMath.cyclicJacobiSymmetric(6, gRaw, 0, eigs6, workA6, vMat6, ascending = false)) {
					System.arraycopy(nom, 0, uCur, 0, 6)
					break
				}
				for (k in 0 until 6) {
					val rawD = max(0.0, eigs6[k])
					var bD = 0.0
					for (r in 0 until 6) {
						val vr = vMat6[r * 6 + k]
						var bvc = 0.0
						for (col in 0 until 6) {
							bvc += bias6[r * 6 + col] * vMat6[col * 6 + k]
						}
						bD += vr * bvc
					}
					val bPos = max(0.0, bD)
					// Apply BCLS subtraction only along modes cleanly above noise floor; ramp Tikhonov ridge on weak axes.
					val debD = if (wDtSum > 1e-6 && rawD > BATCH_BCLS_NOISE_MULT * bPos && rawD >= BATCH_BCLS_RAW_MIN) {
						max(rawD - bPos, OnlineTrackerPositionEstimator.BCLS_RAW_FLOOR_FRAC * rawD)
					} else {
						rawD
					}
					ebFl[k] = debD
					lamMode[k] = if (debD < BATCH_WEAK_EIG_REF) {
						min(lam * 100.0, lam * (BATCH_WEAK_EIG_REF / max(debD, 0.5)).pow(BATCH_WEAK_EIG_POW))
					} else {
						lam
					}
				}
				for (r in 0 until 6) {
					for (col in r until 6) {
						var sumA = 0.0
						var sumL = 0.0
						for (k in 0 until 6) {
							val vr = vMat6[r * 6 + k]
							val vc = vMat6[col * 6 + k]
							val lK = lamMode[k]
							sumA += (ebFl[k] + lK) * vr * vc
							sumL += lK * vr * vc
						}
						matDebFlat[r * 6 + col] = sumA
						matDebFlat[col * 6 + r] = sumA
						matBiasFlat[r * 6 + col] = sumL
						matBiasFlat[col * 6 + r] = sumL
					}
				}
				for (r in 0 until 6) {
					var lp = 0.0
					for (col in 0 until 6) {
						lp += matBiasFlat[r * 6 + col] * uPr[col]
					}
					rhsDeb[r] = rhsE[r] + lp
				}
				val okSol = IkMath.solveSpdCholeskyInPlace(6, matDebFlat, rhsDeb, sol6, lFlat6)
				System.arraycopy(if (okSol) sol6 else uPr, 0, uCur, 0, 6)
				IkDefaults.clampEdgeAnatomical(
					e = e,
					u6 = uCur,
					boneHipLen = lHp,
					boneLCh = lCh,
					boneUpperLegLen = lTh,
					boneLowerLegLen = lSn,
					boneUpperArmLen = lUa,
					maxLeverM = OnlineTrackerPositionEstimator.MAX_LEVER_M,
					anatAxialFrac = OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC,
				)
			}

			for (idx in 0 until 36) {
				matDiffFlat[idx] = gRaw[idx] - bias6[idx]
			}
			val okFinal = IkMath.cyclicJacobiSymmetric(6, matDiffFlat, 0, eigs6, workA6, vMat6, ascending = true)
			var minEig = if (okFinal) Double.POSITIVE_INFINITY else Double.NaN
			if (okFinal) {
				for (k in 0 until 6) {
					var rawD = 0.0
					for (r in 0 until 6) {
						val vr = vMat6[r * 6 + k]
						var gvc = 0.0
						for (col in 0 until 6) {
							gvc += gRaw[r * 6 + col] * vMat6[col * 6 + k]
						}
						rawD += vr * gvc
					}
					val chk = eigs6[k].coerceIn(0.0, max(0.0, rawD))
					if (chk < minEig) minEig = chk
				}
			}

			var allFinite = true
			for (m in 0 until 6) if (!uCur[m].isFinite()) allFinite = false
			if (!minEig.isFinite() || minEig < 2.0 || !allFinite) {
				System.arraycopy(nom, 0, uCur, 0, 6)
			}

			// Guard exported offsets within anatomical limb radii, loadWarmStart, and IkHeadingConfigManager limits.
			val maxP = if (e == 6 || e == 7) 0.28 else 0.15
			val maxC = if (e == 1 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) 0.23 else 0.15
			val maxRadP = maxWarmStartRadial(e, isChild = false)
			val maxRadC = maxWarmStartRadial(e, isChild = true)
			clampRadialAndNorm3(uCur, 0, maxRadP, 0.445)
			clampRadialAndNorm3(uCur, 3, maxRadC, 0.445)
			clampEndpointDeviation3(uCur, 0, nom, maxP)
			clampEndpointDeviation3(uCur, 3, nom, maxC)
			clampRadialAndNorm3(uCur, 0, maxRadP, 0.445)
			clampRadialAndNorm3(uCur, 3, maxRadC, 0.445)
			if (!OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(e, uCur[0], uCur[1], uCur[2], uCur[3], uCur[4], uCur[5])) {
				System.arraycopy(nom, 0, uCur, 0, 6)
			}
			out[ed.name] = uCur.copyOf()
		}

		// Tree traversal: each active tracker filtered exactly once while holding <= 3 tracker slots.
		prepareTrackerSlot(0, slotHip)

		prepareTrackerSlot(3, slotA)
		solveEdge(edges[2], slotHip, slotA)
		prepareTrackerSlot(5, slotB)
		solveEdge(edges[4], slotA, slotB)

		prepareTrackerSlot(4, slotA)
		solveEdge(edges[3], slotHip, slotA)
		prepareTrackerSlot(6, slotB)
		solveEdge(edges[5], slotA, slotB)

		if (hasWaist) {
			prepareTrackerSlot(1, slotA)
			solveEdge(edges[0], slotHip, slotA)
			prepareTrackerSlot(2, slotB)
			solveEdge(edges[1], slotA, slotB)
		} else {
			prepareTrackerSlot(2, slotB)
			solveEdge(edgeHipChest, slotHip, slotB)
		}

		if (hasLeftArm) {
			prepareTrackerSlot(7, slotA)
			solveEdge(edges[6], slotB, slotA)
		}
		if (hasRightArm) {
			prepareTrackerSlot(8, slotA)
			solveEdge(edges[7], slotB, slotA)
		}
		return out
	}
}

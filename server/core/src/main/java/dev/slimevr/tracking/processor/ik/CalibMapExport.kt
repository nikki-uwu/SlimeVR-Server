package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Brick 4C: Stage 4 Export, Floor Tie-In, Z_2 Check & Rao Strap Report
// Strictly acyclic: depends only on CalibMapOptimizer, CalibMapResiduals,
// Brick 2/3, IkMath, PostureAndStandingState, and UnifiedCalibrationSolver DTOs.
// -----------------------------------------------------------------------

internal class MapSolveOutput(
	val bones13: DoubleArray,
	val bonesSigma13: DoubleArray,
	val bonesGamma13: DoubleArray,
	val eyeHeightM: Double,
	val eyeHeightSigmaM: Double,
	val eyeHeightGamma: Double,
	val yFloorM: Double,
	val rawFloorOffsetM: Double,
	val yFloorSigmaM: Double,
	val yFloorRawSigmaM: Double,
	val zFloor: Double,
	val floorBranch: String,
	val w6t: Double,
	val psiBody0: Double,
	val phiWorld: DoubleArray, // MAX_BODY_SLOTS
	val stanceDy: DoubleArray, // MAX_BODY_SLOTS
	val slouchXZ: DoubleArray, // MAX_BODY_SLOTS * 2
	val endDrift: DoubleArray, // MAX_BODY_SLOTS
	val mountSigmaDeg: DoubleArray, // MAX_BODY_SLOTS
	val mountGamma: DoubleArray, // MAX_BODY_SLOTS
	val strapWarmStart: Map<String, DoubleArray>?,
	val strapGamma: DoubleArray,
	val footSlideOldCm: Double,
	val footSlideNewCm: Double,
	val armRmsCm: Double,
	val armBentElbowOk: Boolean,
	val chi2PerDof: Double,
	val lmIterations: Int,
	val armGripRayAndDist: DoubleArray? = null,
)

internal class RaoEdgeNormalEq(
	val gMat: DoubleArray,
	val bVec: DoubleArray,
	val y2: Double,
	val inflRao: Double,
	val uOptOtpe: DoubleArray,
)

internal class UnifiedMapInternalBundle(
	val ctx: MapSolveContext,
	val stage3: Stage3Result,
	val mapOut: MapSolveOutput,
	val minCompGamma: DoubleArray,
	val strapEdgeEqs: Array<RaoEdgeNormalEq?> = arrayOfNulls(IkDefaults.TOTAL_EDGE_SLOTS),
)

private val RAO_LAMBDA_PRIOR_DIAG = doubleArrayOf(
	1.0 / (0.07 * 0.07),
	1.0 / (0.20 * 0.20),
	1.0 / (0.09 * 0.09),
	1.0 / (0.07 * 0.07),
	1.0 / (0.20 * 0.20),
	1.0 / (0.09 * 0.09),
)

private val RAO_PERM_SWAP = intArrayOf(3, 4, 5, 0, 1, 2)

// -----------------------------------------------------------------------
// Arm Conditioning (Fix B) & Post-Solve Diagnostics
// -----------------------------------------------------------------------

private fun isSingleArmExcited(
	ad: ArmCoresetData,
	rUaYArr: DoubleArray,
	swArm: DoubleArray?,
	armSumW: Double,
	armCnt: Int,
	muxIn: Double,
	muyIn: Double,
	muzIn: Double,
	mpxIn: Double,
	mpyIn: Double,
	mpzIn: Double,
): Boolean {
	val ma = ad.m
	if (armCnt < 8 || !(armSumW > 1e-12)) return false
	val invW = 1.0 / armSumW
	val mux = muxIn * invW
	val muy = muyIn * invW
	val muz = muzIn * invW
	val mpx = mpxIn * invW
	val mpy = mpyIn * invW
	val mpz = mpzIn * invW
	val muN = sqrt(mux * mux + muy * muy + muz * muz).coerceAtLeast(1e-6)
	val nx = mux / muN
	val ny = muy / muN
	val nz = muz / muN
	val angs = DoubleArray(armCnt)
	var aPos = 0
	var pVar = 0.0
	for (m in 0 until ma) {
		val wm = if (swArm != null) {
			val s = swArm[m]
			s * s
		} else {
			1.0
		}
		if (!(wm > 0.0) || !wm.isFinite()) continue
		val ux = rUaYArr[m * 3 + 0]
		val uy = rUaYArr[m * 3 + 1]
		val uz = rUaYArr[m * 3 + 2]
		angs[aPos++] = acos((ux * nx + uy * ny + uz * nz).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
		val dx = ad.pHand[m * 3 + 0] - mpx
		val dy = ad.pHand[m * 3 + 1] - mpy
		val dz = ad.pHand[m * 3 + 2] - mpz
		pVar += (dx * dx + dy * dy + dz * dz) * wm
	}
	if (aPos < 8) return false
	angs.sort(0, aPos)
	val ang95 = angs[((aPos - 1) * 95) / 100]
	val posStdM = sqrt(pVar * invW)
	return ang95 >= 20.0 && posStdM >= 0.05
}

internal fun UnifiedCalibrationSolver.computeArmBentElbowOk(ctx: MapSolveContext, xOpt: DoubleArray): Boolean {
	val iChF = ctx.slotPos[SLOT_CHEST]
	if (ctx.activeArms.isEmpty() || ctx.rLayout.r4Len <= 0 || iChF < 0) return false
	computeSlotRRight(ctx, xOpt)
	var totalArmBalls = 0
	var nActiveArms = 0
	var bentCount = 0
	var sumW = 0.0
	var g00 = 0.0
	var g01 = 0.0
	var g11 = 0.0
	var anyArmExcited = false

	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val ma = ad.m
		val iUa = ctx.slotPos[ad.slot]
		if (iUa < 0 || ma <= 0) continue
		nActiveArms++
		val swArm: DoubleArray? = if (aIdx < ctx.sqrtWArms.size) ctx.sqrtWArms[aIdx] else null
		val csFlags = prepareArmChainDrifts(ctx, aIdx, ad, xOpt)
		var armSumW = 0.0
		var armCnt = 0
		var mux = 0.0
		var muy = 0.0
		var muz = 0.0
		var mpx = 0.0
		var mpy = 0.0
		var mpz = 0.0
		val rUaYArr = DoubleArray(ma * 3)
		for (m in 0 until ma) {
			val wm = if (swArm != null) {
				val s = swArm[m]
				s * s
			} else {
				1.0
			}
			if (!(wm > 0.0) || !wm.isFinite()) continue
			val faD = evalArmElbowKinematicsAt(ctx, ad, xOpt, m, csFlags).coerceAtLeast(1e-6)
			val ux = ctx.armUaOut[0]
			val uy = ctx.armUaOut[1]
			val uz = ctx.armUaOut[2]
			rUaYArr[m * 3 + 0] = ux
			rUaYArr[m * 3 + 1] = uy
			rUaYArr[m * 3 + 2] = uz
			mux += ux * wm
			muy += uy * wm
			muz += uz * wm
			mpx += ad.pHand[m * 3 + 0] * wm
			mpy += ad.pHand[m * 3 + 1] * wm
			mpz += ad.pHand[m * 3 + 2] * wm

			val dotUa = (ctx.v3Tmp[0] * ux + ctx.v3Tmp[1] * uy + ctx.v3Tmp[2] * uz) / faD
			val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
			if (flexDeg in 65.0..135.0) {
				bentCount++
			}
			val j0 = dotUa * 100.0
			val j1 = -100.0
			g00 += j0 * j0 * wm
			g01 += j0 * j1 * wm
			g11 += j1 * j1 * wm
			armSumW += wm
			armCnt++
			sumW += wm
			totalArmBalls++
		}
		if (!anyArmExcited && isSingleArmExcited(ad, rUaYArr, swArm, armSumW, armCnt, mux, muy, muz, mpx, mpy, mpz)) {
			anyArmExcited = true
		}
	}
	if (totalArmBalls < 12 || !(sumW > 1e-12) || !anyArmExcited) return false
	val invW = 1.0 / sumW
	val svdOut4 = DoubleArray(4)
	IkMath.svd2x2ScatterInto(g00 * invW, g01 * invW, g11 * invW, svdOut4)
	val sv0 = sqrt(svdOut4[2])
	val sv1 = sqrt(svdOut4[3])
	val cond = if (sv1 > 1e-6) sv0 / sv1 else 999.0
	val capBent = if (nActiveArms >= 2) 12 else 8
	val reqBent = min(capBent, max(8, ceil(0.10 * totalArmBalls).toInt()))
	val ok = bentCount >= reqBent && sv1 >= 12.0 && cond <= 12.0
	return ok
}

/**
 * Estimates calibrated controller-to-elbow grip ray (`c_hat_el`) and effective distance (`d_eff_cal`)
 * in controller local frame on post-Stage-3 bent-elbow coreset balls:
 * `[L_cx, L_cy, L_cz, L_dEff, R_cx, R_cy, R_cz, R_dEff]`.
 * Returns `null` when neither side has `>= 20` valid bent-elbow frames with usable controller rotation
 * (e.g. optical hand tracking or insufficient bent arm motion).
 */
internal fun UnifiedCalibrationSolver.computeCalibratedArmGripRayAndDist(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
): DoubleArray? {
	val iChF = ctx.slotPos[SLOT_CHEST]
	if (ctx.activeArms.isEmpty() || ctx.rLayout.r4Len <= 0 || iChF < 0) return null
	computeSlotRRight(ctx, xOpt)
	val lUa = xOpt[11]
	if (!lUa.isFinite() || lUa <= 0.05) return null
	val cos25 = 0.9063077870366499 // cos(25 deg)
	val out8 = DoubleArray(8)
	var anyValid = false

	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val side = ad.side
		if (side !in 0..1) continue
		val rh = ad.rHand ?: continue
		if (!ad.handRotUsable || ad.m < 20) continue
		if (ctx.slotPos[ad.slot] < 0) continue
		val ma = ad.m
		val pCtrl = ad.pHandRaw ?: ad.pHand
		if (pCtrl.size < ma * 3 || rh.size < ma * 9) continue

		val csFlags = prepareArmChainDrifts(ctx, aIdx, ad, xOpt)
		val lxArr = DoubleArray(ma)
		val lyArr = DoubleArray(ma)
		val lzArr = DoubleArray(ma)
		val dArr = DoubleArray(ma)
		var nValid = 0

		for (m in 0 until ma) {
			evalArmElbowKinematicsAt(ctx, ad, xOpt, m, csFlags)
			val po = m * 3
			val elX = ctx.armPShOut[0] - lUa * ctx.armUaOut[0]
			val elY = ctx.armPShOut[1] - lUa * ctx.armUaOut[1]
			val elZ = ctx.armPShOut[2] - lUa * ctx.armUaOut[2]
			val vx = elX - pCtrl[po + 0]
			val vy = elY - pCtrl[po + 1]
			val vz = elZ - pCtrl[po + 2]
			val d = sqrt(vx * vx + vy * vy + vz * vz)
			if (!d.isFinite() || d <= 0.20 || d >= 0.55) continue
			val invD = 1.0 / d
			val ux = vx * invD
			val uy = vy * invD
			val uz = vz * invD
			// ua_dir = (p_el - p_sh) / L_ua = -armUaOut, fa_dir = (p_ctrl - p_el) / d = -u_c2e
			// => dot(ua_dir, fa_dir) = dot(armUaOut, u_c2e)
			val cosBend = (ctx.armUaOut[0] * ux + ctx.armUaOut[1] * uy + ctx.armUaOut[2] * uz).coerceIn(-1.0, 1.0)
			val bendDeg = acos(cosBend) * IkDefaults.RAD_TO_DEG
			if (!bendDeg.isFinite() || bendDeg < 45.0) continue

			val ro = m * 9
			val r00 = rh[ro + 0]
			val r01 = rh[ro + 1]
			val r02 = rh[ro + 2]
			val r10 = rh[ro + 3]
			val r11 = rh[ro + 4]
			val r12 = rh[ro + 5]
			val r20 = rh[ro + 6]
			val r21 = rh[ro + 7]
			val r22 = rh[ro + 8]
			// Controller local frame: u_loc = R_ctrl^T * u_c2e
			val lx = r00 * ux + r10 * uy + r20 * uz
			val ly = r01 * ux + r11 * uy + r21 * uz
			val lz = r02 * ux + r12 * uy + r22 * uz
			val ln = sqrt(lx * lx + ly * ly + lz * lz)
			if (!ln.isFinite() || ln <= 0.5) continue
			val invL = 1.0 / ln
			lxArr[nValid] = lx * invL
			lyArr[nValid] = ly * invL
			lzArr[nValid] = lz * invL
			dArr[nValid] = d
			nValid++
		}
		if (nValid < 20) continue

		val medBuf = DoubleArray(nValid)
		System.arraycopy(lxArr, 0, medBuf, 0, nValid)
		var fx = IkMath.medianInPlace(medBuf, nValid)
		System.arraycopy(lyArr, 0, medBuf, 0, nValid)
		var fy = IkMath.medianInPlace(medBuf, nValid)
		System.arraycopy(lzArr, 0, medBuf, 0, nValid)
		var fz = IkMath.medianInPlace(medBuf, nValid)
		var fn = sqrt(fx * fx + fy * fy + fz * fz)
		if (!fn.isFinite() || fn <= 1e-6) continue
		fx /= fn
		fy /= fn
		fz /= fn

		for (pass in 0 until 2) {
			var sx = 0.0
			var sy = 0.0
			var sz = 0.0
			var inl = 0
			for (i in 0 until nValid) {
				val dot = lxArr[i] * fx + lyArr[i] * fy + lzArr[i] * fz
				if (dot > cos25) {
					sx += lxArr[i]
					sy += lyArr[i]
					sz += lzArr[i]
					inl++
				}
			}
			if (inl >= 20) {
				val sn = sqrt(sx * sx + sy * sy + sz * sz)
				if (sn.isFinite() && sn > 1e-6) {
					fx = sx / sn
					fy = sy / sn
					fz = sz / sn
				}
			}
		}

		val dEff = IkMath.medianInPlace(dArr, nValid)
		fn = sqrt(fx * fx + fy * fy + fz * fz)
		if (fn.isFinite() && fn > 0.99 && dEff.isFinite() && dEff > 0.20 && dEff < 0.55) {
			val base = side * 4
			out8[base + 0] = fx
			out8[base + 1] = fy
			out8[base + 2] = fz
			out8[base + 3] = dEff
			anyValid = true
		}
	}
	return if (anyValid) out8 else null
}

internal fun UnifiedCalibrationSolver.computeArmRmsCm(
	res: DoubleArray,
	rLayout: ResidualLayout,
	arms: List<ArmCoresetData>,
	sqrtWArms: Array<DoubleArray>,
	invSigArmDist: DoubleArray,
): Double {
	if (arms.isEmpty() || rLayout.r4Len == 0) return 0.0
	var ptr = rLayout.r4Start
	var sumSq = 0.0
	var cnt = 0
	for (aIdx in arms.indices) {
		val ad = arms[aIdx]
		val ma = ad.m
		val sw = sqrtWArms[aIdx]
		val invSig = invSigArmDist[aIdx]
		for (m in 0 until ma) {
			val v = res[ptr + m]
			val scale = sw[m] * invSig
			if (scale > 1e-4) {
				val d = v / scale
				sumSq += d * d
				cnt++
			}
		}
		ptr += (if (ad.hasChA) 6 else 3) * ma
	}
	return if (cnt > 0) sqrt(sumSq / cnt.toDouble()) * 100.0 else 0.0
}

// -----------------------------------------------------------------------
// Pure-Data Z_2 Subtree 180-deg Ambiguity Check
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.evalPureDataDeviance(
	ctx: MapSolveContext,
	res: DoubleArray,
	blockMask: Int,
): Double {
	val c2 = 2.5 * 2.5
	val r5DataLen = ctx.layout.svfEdges.size * ctx.mS * 3
	var d = 0.0
	for (b in 0 until 4) {
		if ((blockMask and ctx.blockBits[b]) == 0) continue
		val st = ctx.blockStarts[b]
		val len = if (b == 3) min(ctx.blockLens[b], r5DataLen) else ctx.blockLens[b]
		val en = st + len
		for (rIdx in st until en) {
			val r = res[rIdx]
			d += c2 * ln1p((r * r) / c2)
		}
	}
	return d
}

internal fun UnifiedCalibrationSolver.buildConnectedZ2CutMasks(activeSlots: IntArray): IntArray {
	var activeMask = 0
	for (sl in activeSlots) activeMask = activeMask or (1 shl sl)
	val rawCuts = ArrayList<Int>(activeSlots.size + 10)
	for (sl in activeSlots) rawCuts.add(1 shl sl)
	val bitHip = 1 shl SLOT_HIP
	val bitWa = 1 shl SLOT_WAIST
	val bitCh = 1 shl SLOT_CHEST
	val bitLegL = (1 shl SLOT_L_TH) or (1 shl SLOT_L_SH) or (1 shl SLOT_L_FOOT)
	val bitLegR = (1 shl SLOT_R_TH) or (1 shl SLOT_R_SH) or (1 shl SLOT_R_FOOT)
	val bitLegs = bitLegL or bitLegR
	val bodyMask = activeMask and (bitCh or bitWa or bitHip or bitLegs)
	val coupled = intArrayOf(
		bitHip or bitWa,
		bitWa or bitCh,
		bitHip or bitWa or bitCh,
		bitLegL,
		bitLegR,
		bitLegs,
		bitHip or bitLegs,
		bitWa or bitHip or bitLegs,
	)
	for (cand in coupled) {
		val m = cand and activeMask
		if (Integer.bitCount(m) >= 2 && m != bodyMask && !rawCuts.contains(m)) rawCuts.add(m)
	}
	return rawCuts.toIntArray()
}

private fun fillZ2FlipVariantA(ctx: MapSolveContext, xOpt: DoubleArray, cutMask: Int, xWork: DoubleArray) {
	val layout = ctx.layout
	System.arraycopy(xOpt, 0, xWork, 0, ctx.pDim)
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		if ((cutMask and (1 shl slot)) == 0) continue
		val pIdx = layout.phiStart + i
		val dxIdx = layout.dxzStart + 2 * i
		xWork[pIdx] = IkMath.wrapRad(xOpt[pIdx] + PI)
		xWork[dxIdx] = -xOpt[dxIdx]
		xWork[dxIdx + 1] = -xOpt[dxIdx + 1]
	}
	var uPtr = layout.uEdgesStart
	for ((pK, cK) in layout.svfEdges) {
		if (pK != UnifiedCalibrationSolver.SLOT_HMD) {
			if ((cutMask and (1 shl pK)) != 0) {
				xWork[uPtr] = -xOpt[uPtr]
				xWork[uPtr + 2] = -xOpt[uPtr + 2]
			}
			uPtr += 3
		}
		if ((cutMask and (1 shl cK)) != 0) {
			xWork[uPtr] = -xOpt[uPtr]
			xWork[uPtr + 2] = -xOpt[uPtr + 2]
		}
		uPtr += 3
	}
}

internal fun UnifiedCalibrationSolver.applySubtreeZ2AmbiguityCheck(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	chi2PerDof: Double,
	mountSigmaDeg: DoubleArray,
	mountGamma: DoubleArray,
) {
	val layout = ctx.layout
	val dataBitMask = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5
	val s2Eff = max(1.0, chi2PerDof)

	// Evaluate pure physical data deviance once at xOpt (excludes synthetic priors & hasHipWidthR5)
	evalResiduals(ctx, xOpt, dataWeights = null, chainMask = dataBitMask, outRes = ctx.rTrial)
	val blockDOpt = DoubleArray(4) { b -> evalPureDataDeviance(ctx, ctx.rTrial, ctx.blockBits[b]) }

	val cutMasks = buildConnectedZ2CutMasks(ctx.activeSlots)
	val xWork = DoubleArray(ctx.pDim)
	for (cutMask in cutMasks) {
		var anyConf = false
		var maskS = 0
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			if (mountGamma[slot] >= 0.35 && mountSigmaDeg[slot] <= 20.0) anyConf = true
			maskS = maskS or (layout.paramMask[layout.phiStart + i] and dataBitMask)
		}
		if ((cutMask and ((1 shl SLOT_L_UA) or (1 shl SLOT_R_UA))) == 0) {
			maskS = maskS and BIT_R4.inv()
		}
		if (!anyConf || maskS == 0) continue

		var dOptS = 0.0
		for (b in 0 until 4) {
			if ((maskS and ctx.blockBits[b]) != 0) dOptS += blockDOpt[b]
		}

		// Variant A: exact Z_2 conjugate (phi += pi, (dx, dz) -> (-dx, -dz), (ux, uz) -> (-ux, -uz) on S)
		fillZ2FlipVariantA(ctx, xOpt, cutMask, xWork)
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarA = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

		// Variant B: unflipped (dx, dz), flipped (ux, uz) on S
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			val dxIdx = layout.dxzStart + 2 * i
			xWork[dxIdx] = xOpt[dxIdx]
			xWork[dxIdx + 1] = xOpt[dxIdx + 1]
		}
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarB = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

		val dFlip = min(dVarA, dVarB)
		if ((dFlip - dOptS) / s2Eff < 4.0) {
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if ((cutMask and (1 shl slot)) != 0) {
					mountGamma[slot] = 0.0
					mountSigmaDeg[slot] = 180.0
				}
			}
		}
	}

	// Single-slot symmetric zero-mean tilt-sign cancellation guard
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val hasHandArm = (slot == SLOT_L_UA || slot == SLOT_R_UA) && ctx.activeArms.any { it.slot == slot }
		if (!hasHandArm && ctx.coresets.tiltSignCancelled[slot]) {
			mountGamma[slot] = 0.0
			mountSigmaDeg[slot] = 180.0
		}
	}
}

// -----------------------------------------------------------------------
// Strap Warm-Start Projection & Export
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.clampStrapRadial(
	v: DoubleArray,
	off: Int,
	maxRad: Double,
) {
	val rad = hypot(v[off], v[off + 2])
	if (rad > maxRad && rad > 1e-12) {
		val sr = maxRad / rad
		v[off] *= sr
		v[off + 2] *= sr
	}
}

internal fun UnifiedCalibrationSolver.projectStrapEdgeWarmStart(
	eIdx: Int,
	raw6: DoubleArray,
	bonesOut: DoubleArray,
): DoubleArray {
	// MAP already applies Bayesian shrinkage toward uEdgePrior (uNomPriors or anatCold),
	// so no second g6 blend or 15 cm midpoint deviation clamp is applied here.
	val lHpB = max(0.02, bonesOut[BONE_HIP])
	val lWaB = max(0.05, bonesOut[BONE_WAIST])
	val lChB = max(0.10, bonesOut[BONE_UPPER_CHEST] + bonesOut[BONE_CHEST])
	val lThB = max(0.10, bonesOut[BONE_UPPER_LEG])
	val lSnB = max(0.10, bonesOut[BONE_LOWER_LEG])
	val lUaB = max(0.10, bonesOut[BONE_UPPER_ARM])
	val arr6 = raw6.copyOf(6)

	val isChestEdge = (eIdx == 1) || (eIdx == IkDefaults.EDGE_HIP_CHEST_DIRECT)
	val maxRadP = when {
		isChestEdge -> 0.14
		eIdx == 2 || eIdx == 3 || eIdx == 6 || eIdx == 7 -> 0.295
		else -> 0.13
	}
	val maxRadC = when {
		isChestEdge -> 0.22
		eIdx == 4 || eIdx == 5 -> 0.11
		else -> 0.13
	}

	clampStrapRadial(arr6, 0, maxRadP)
	clampStrapRadial(arr6, 3, maxRadC)

	when (eIdx) {
		0 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, lHpB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lWaB, 0.02)
		}

		1 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, 0.95 * lWaB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lChB, -0.10 * lChB)
		}

		IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
			val lHpWa = max(0.05, lHpB + lWaB)
			val lWaCh = max(0.10, lWaB + lChB)
			arr6[1] = arr6[1].coerceIn(-0.02, min(0.42, 0.95 * lHpWa))
			arr6[4] = arr6[4].coerceIn(-min(0.42, 0.95 * lWaCh), -0.10 * lChB)
		}

		2, 3 -> {
			arr6[1] = arr6[1].coerceIn(-0.18, 0.10)
			arr6[4] = arr6[4].coerceIn(0.10 * lThB, 0.95 * lThB)
		}

		4, 5 -> {
			arr6[1] = arr6[1].coerceIn(-0.95 * lThB, -0.10 * lThB)
			arr6[4] = arr6[4].coerceIn(0.10 * lSnB, 0.95 * lSnB)
		}

		6, 7 -> {
			arr6[1] = arr6[1].coerceIn(-0.05, 0.95 * lChB)
			arr6[4] = arr6[4].coerceIn(0.10 * lUaB, 0.95 * lUaB)
		}
	}

	IkDefaults.clampVec3Norm(arr6, 0, 0.44)
	IkDefaults.clampVec3Norm(arr6, 3, 0.44)

	when {
		isChestEdge -> if (arr6[4] >= -1e-3) arr6[4] = -max(1e-2, 0.10 * lChB)

		eIdx == 2 || eIdx == 3 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lThB)

		eIdx == 4 || eIdx == 5 -> {
			if (arr6[1] >= -1e-3) arr6[1] = -max(1e-2, 0.10 * lThB)
			if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lSnB)
		}

		eIdx == 6 || eIdx == 7 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lUaB)
	}
	return arr6
}

private class Band2StrapEdgeScratch(mS: Int) {
	val aP = DoubleArray(mS * 9)
	val aC = DoubleArray(mS * 9)
	val aPW = DoubleArray(mS * 3)
	val aCW = DoubleArray(mS * 3)
	val obs = BooleanArray(mS)
	val rWeighted = DoubleArray(mS * 3)
	val kPRr = DoubleArray(9)
	val kCRr = DoubleArray(9)
	val row6 = DoubleArray(6)
	val gRaw = DoubleArray(36)
	val bRaw = DoubleArray(6)
	val hSys = DoubleArray(36)
	val lSys = DoubleArray(36)
	val rhs = DoubleArray(6)
	val uCur = DoubleArray(6)
	val uNext = DoubleArray(6)
	val accDisp = DoubleArray(4)
	val gCluster = Array(6) { DoubleArray(6) }
	val clusterActive = IntArray(6)
	val zCol = DoubleArray(6)
	val eCol = DoubleArray(6)
}

private fun precomputeBand2EdgeDesign(
	ctx: MapSolveContext,
	pK: Int,
	cK: Int,
	sc: Band2StrapEdgeScratch,
): Boolean {
	val coresets = ctx.coresets
	val mS = ctx.mS
	if (mS <= 0) return false
	val aP = coresets.aStrap[pK] ?: coresets.aSvf[pK] ?: return false
	val ktP = coresets.ktStrap[pK] ?: coresets.ktSvf[pK] ?: return false
	val aC = coresets.aStrap[cK] ?: coresets.aSvf[cK] ?: return false
	val ktC = coresets.ktStrap[cK] ?: coresets.ktSvf[cK] ?: return false
	val ip = ctx.slotPos[pK]
	val ic = ctx.slotPos[cK]
	if (ip < 0 || ic < 0) return false

	val pCos = ctx.rySvfCos[ip]
	val pSin = ctx.rySvfSin[ip]
	val cCos = ctx.rySvfCos[ic]
	val cSin = ctx.rySvfSin[ic]
	val rOffP = ip * 9
	val rOffC = ic * 9

	for (m in 0 until mS) {
		val observed = coresets.observed(m, pK, cK)
		sc.obs[m] = observed
		if (!observed) continue
		val ao = m * 3
		val ko = m * 9
		IkMath.mat3Mul(ktP, ko, ctx.rRight, rOffP, sc.kPRr, 0)
		IkMath.mat3Mul(ktC, ko, ctx.rRight, rOffC, sc.kCRr, 0)
		val cp = pCos[m]
		val sp = pSin[m]
		val cc = cCos[m]
		val scSin = cSin[m]
		for (c in 0 until 3) {
			sc.aP[ko + c] = cp * sc.kPRr[c] + sp * sc.kPRr[6 + c]
			sc.aP[ko + 3 + c] = sc.kPRr[3 + c]
			sc.aP[ko + 6 + c] = -sp * sc.kPRr[c] + cp * sc.kPRr[6 + c]
			sc.aC[ko + c] = cc * sc.kCRr[c] + scSin * sc.kCRr[6 + c]
			sc.aC[ko + 3 + c] = sc.kCRr[3 + c]
			sc.aC[ko + 6 + c] = -scSin * sc.kCRr[c] + cc * sc.kCRr[6 + c]
		}
		sc.aPW[ao + 0] = cp * aP[ao + 0] + sp * aP[ao + 2]
		sc.aPW[ao + 1] = aP[ao + 1]
		sc.aPW[ao + 2] = -sp * aP[ao + 0] + cp * aP[ao + 2]
		sc.aCW[ao + 0] = cc * aC[ao + 0] + scSin * aC[ao + 2]
		sc.aCW[ao + 1] = aC[ao + 1]
		sc.aCW[ao + 2] = -scSin * aC[ao + 0] + cc * aC[ao + 2]
	}
	return true
}

private fun solveBand2StrapIrls(
	ctx: MapSolveContext,
	sc: Band2StrapEdgeScratch,
	uPtr: Int,
	uPriorOff: Int,
	xOpt: DoubleArray,
) {
	val mS = ctx.mS
	val uPrior = ctx.uEdgePrior
	for (a in 0 until 6) {
		val uInit = xOpt[uPtr + a]
		sc.uCur[a] = if (uInit.isFinite()) uInit.coerceIn(-0.45, 0.45) else 0.0
	}

	// 3-pass closed-form linear strap polish (Pass 0 Huber init -> Pass 1 & 2 Cauchy c = 2.5)
	// holding Stage 3 mounting azimuth phi, stanceDy, slouch, drift, and bone lengths strictly fixed.
	for (pass in 0 until 3) {
		sc.gRaw.fill(0.0)
		sc.bRaw.fill(0.0)
		for (m in 0 until mS) {
			if (!sc.obs[m]) continue
			val ao = m * 3
			val ko = m * 9
			val wBase = ctx.swS[m]
			for (r in 0 until 3) {
				val ro = ko + r * 3
				val ap0 = sc.aP[ro + 0]
				val ap1 = sc.aP[ro + 1]
				val ap2 = sc.aP[ro + 2]
				val ac0 = sc.aC[ro + 0]
				val ac1 = sc.aC[ro + 1]
				val ac2 = sc.aC[ro + 2]
				val yr = sc.aCW[ao + r] - sc.aPW[ao + r]
				val r0 = wBase *
					(
						ap0 *
							sc.uCur[0] +
							ap1 *
							sc.uCur[1] +
							ap2 *
							sc.uCur[2] -
							ac0 *
							sc.uCur[3] -
							ac1 *
							sc.uCur[4] -
							ac2 *
							sc.uCur[5] -
							yr
						)
				val wE = if (pass == 0) {
					val ar = abs(r0)
					if (ar <= 2.0) 1.0 else sqrt(2.0 / max(ar, 1e-12))
				} else {
					val uC = r0 / 2.5
					1.0 / sqrt(1.0 + uC * uC)
				}
				val wTot = wBase * wE
				sc.row6[0] = ap0 * wTot
				sc.row6[1] = ap1 * wTot
				sc.row6[2] = ap2 * wTot
				sc.row6[3] = -ac0 * wTot
				sc.row6[4] = -ac1 * wTot
				sc.row6[5] = -ac2 * wTot
				val yw = yr * wTot
				for (a in 0 until 6) {
					val ra = sc.row6[a]
					sc.bRaw[a] += ra * yw
					val gOff = a * 6
					for (b in a until 6) sc.gRaw[gOff + b] += ra * sc.row6[b]
				}
			}
		}
		for (a in 0 until 6) {
			val lamA = RAO_LAMBDA_PRIOR_DIAG[a]
			sc.rhs[a] = sc.bRaw[a] + lamA * uPrior[uPriorOff + a]
			val aOff = a * 6
			for (b in a until 6) {
				val v = sc.gRaw[aOff + b]
				sc.hSys[aOff + b] = if (a == b) v + lamA else v
				sc.hSys[b * 6 + a] = sc.hSys[aOff + b]
			}
		}
		if (IkMath.solveSpdCholeskyInPlace(6, sc.hSys, sc.rhs, sc.uNext, sc.lSys, 1e-12, strictSpd = false) &&
			isAllFinite6(sc.uNext)
		) {
			for (a in 0 until 6) sc.uCur[a] = sc.uNext[a].coerceIn(-0.45, 0.45)
		}
	}
}

private fun UnifiedCalibrationSolver.evalBand2StrapObsAndRao(
	ctx: MapSolveContext,
	sc: Band2StrapEdgeScratch,
	pK: Int,
	cK: Int,
	dofRatio: Double,
	outGammaMinMax2: DoubleArray,
): RaoEdgeNormalEq {
	val mS = ctx.mS
	val coresets = ctx.coresets
	val nbS = min(6, mS).coerceAtLeast(1)
	for (cid in 0 until nbS) sc.gCluster[cid].fill(0.0)
	sc.gRaw.fill(0.0)
	sc.bRaw.fill(0.0)
	sc.rWeighted.fill(0.0)

	var y2Val = 0.0
	var sumWEff = 0.0
	var crossE = 0.0
	var selfP = 0.0
	var selfC = 0.0

	for (m in 0 until mS) {
		if (!sc.obs[m]) continue
		val ao = m * 3
		val ko = m * 9
		val wBase = ctx.swS[m]
		val svfWEst = coresets.svfW[m]
		val cid = (m * nbS) / mS
		val gc = sc.gCluster[cid]
		for (r in 0 until 3) {
			val ro = ko + r * 3
			val ap0 = sc.aP[ro + 0]
			val ap1 = sc.aP[ro + 1]
			val ap2 = sc.aP[ro + 2]
			val ac0 = sc.aC[ro + 0]
			val ac1 = sc.aC[ro + 1]
			val ac2 = sc.aC[ro + 2]
			val ajp = sc.aPW[ao + r] + ap0 * sc.uCur[0] + ap1 * sc.uCur[1] + ap2 * sc.uCur[2]
			val ajc = sc.aCW[ao + r] + ac0 * sc.uCur[3] + ac1 * sc.uCur[4] + ac2 * sc.uCur[5]
			val r0 = wBase * (ajp - ajc)
			val uC = r0 / 2.5
			val wE = 1.0 / sqrt(1.0 + uC * uC)
			sumWEff += svfWEst * (wE * wE)
			val wTot = wBase * wE
			val rw = r0 * wE
			sc.rWeighted[ao + r] = rw
			if (r != 1) {
				val wt2 = wTot * wTot
				crossE += wt2 * (ajp * ajc)
				selfP += wt2 * (ajp * ajp)
				selfC += wt2 * (ajc * ajc)
			}
			sc.row6[0] = ap0 * wTot
			sc.row6[1] = ap1 * wTot
			sc.row6[2] = ap2 * wTot
			sc.row6[3] = -ac0 * wTot
			sc.row6[4] = -ac1 * wTot
			sc.row6[5] = -ac2 * wTot
			val yw = (sc.aCW[ao + r] - sc.aPW[ao + r]) * wTot
			y2Val += yw * yw
			for (a in 0 until 6) {
				val ra = sc.row6[a]
				sc.bRaw[a] += ra * yw
				gc[a] += ra * rw
				val gOff = a * 6
				for (b in a until 6) sc.gRaw[gOff + b] += ra * sc.row6[b]
			}
		}
	}
	for (a in 0 until 6) {
		for (b in (a + 1) until 6) sc.gRaw[b * 6 + a] = sc.gRaw[a * 6 + b]
	}

	val selfMean = 0.5 * (selfP + selfC)
	val kappaEdge = if (selfMean > 1e-9) (max(0.0, crossE) / selfMean).coerceIn(0.0, 1.0) else 0.0
	sc.accDisp.fill(0.0)
	accSeriesDispAndAutocorr(sc.rWeighted, 0, mS, 3, sc.accDisp)
	val inflEdge = finalizeBlockInflate(sc.accDisp, mS * 3, dofRatio)
	val inflRao = finalizeEdgeRaoDispersion(sc.accDisp, mS * 3, dofRatio, sumWEff)

	var activeClusters = 0
	for (cid in 0 until nbS) {
		val gc = sc.gCluster[cid]
		var n2 = 0.0
		for (a in 0 until 6) n2 += gc[a] * gc[a]
		if (n2 > 1e-18) sc.clusterActive[activeClusters++] = cid
	}
	val clusterScale = if (activeClusters > 1) activeClusters.toDouble() / (activeClusters - 1).toDouble() else 1.0

	for (a in 0 until 6) {
		val aOff = a * 6
		for (b in 0 until 6) {
			val base = kappaEdge * sc.gRaw[aOff + b]
			sc.hSys[aOff + b] = if (a == b) base + RAO_LAMBDA_PRIOR_DIAG[a] else base
		}
	}
	sc.eCol.fill(0.0)
	sc.eCol[0] = 1.0
	val okPost = IkMath.solveSpdCholeskyInPlace(6, sc.hSys, sc.eCol, sc.zCol, sc.lSys, 1e-12, strictSpd = false)

	var gSum = 0.0
	var gMin = 1.0
	for (c in 0 until 6) {
		val var0 = 1.0 / RAO_LAMBDA_PRIOR_DIAG[c]
		val gVal = if (okPost) {
			val solved = if (c == 0) {
				true
			} else {
				sc.eCol.fill(0.0)
				sc.eCol[c] = 1.0
				IkMath.solveFromCholeskyInPlace(6, sc.lSys, sc.eCol, sc.zCol)
			}
			if (solved && isAllFinite6(sc.zCol)) {
				val varNaive = max(1e-12, sc.zCol[c])
				var zPriorQuad = 0.0
				for (a in 0 until 6) zPriorQuad += RAO_LAMBDA_PRIOR_DIAG[a] * sc.zCol[a] * sc.zCol[a]
				val varDisp = max(0.0, inflEdge * quadForm6(sc.zCol, sc.gRaw)) + zPriorQuad
				var meatQuad = 0.0
				for (ai in 0 until activeClusters) {
					val d = dot6(sc.gCluster[sc.clusterActive[ai]], sc.zCol)
					meatQuad += clusterScale * d * d
				}
				val varMeat = meatQuad + zPriorQuad
				val varPost = max(varNaive, max(varDisp, varMeat))
				(1.0 - min(varPost, var0) / var0).coerceIn(0.0, 1.0)
			} else {
				0.0
			}
		} else {
			0.0
		}
		gSum += gVal
		if (gVal < gMin) gMin = gVal
	}
	outGammaMinMax2[0] = gSum / 6.0
	outGammaMinMax2[1] = gMin

	val swapPc = svfEdgeSwapsPc(pK, cK)
	val gMat = DoubleArray(36)
	val bVec = DoubleArray(6)
	val uOptOtpe = DoubleArray(6)
	for (a in 0 until 6) {
		val pa = if (swapPc) RAO_PERM_SWAP[a] else a
		bVec[a] = sc.bRaw[pa]
		uOptOtpe[a] = sc.uCur[pa]
		for (b in 0 until 6) {
			val pb = if (swapPc) RAO_PERM_SWAP[b] else b
			gMat[a * 6 + b] = 0.5 * (sc.gRaw[pa * 6 + pb] + sc.gRaw[pb * 6 + pa])
		}
	}
	return RaoEdgeNormalEq(gMat, bVec, y2Val, inflRao, uOptOtpe)
}

internal fun UnifiedCalibrationSolver.buildStrapWarmStart(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	bonesOut: DoubleArray,
	lap: LaplaceState,
	strapGamma: DoubleArray,
	minCompGamma: DoubleArray? = null,
	outEdgeEqs: Array<RaoEdgeNormalEq?>? = null,
): Map<String, DoubleArray>? {
	val layout = ctx.layout
	if (layout.svfEdges.isEmpty()) return null

	val map = LinkedHashMap<String, DoubleArray>()
	val qSlot = DoubleArray(ctx.pDim)
	val raw6 = DoubleArray(6)
	val gamma2 = DoubleArray(2)
	val mS = ctx.mS
	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	val sc = if (mS > 0) {
		computeSlotRRight(ctx, xOpt)
		precomputeSvfSinCos(ctx, xOpt)
		Band2StrapEdgeScratch(mS)
	} else {
		null
	}
	var uPtr = layout.uEdgesStart
	var uPriorOff = 0
	for ((pK, cK) in layout.svfEdges) {
		if (pK == SLOT_HMD) {
			uPtr += 3
			uPriorOff += 3
			continue
		}
		val curUPtr = uPtr
		val curUPriorOff = uPriorOff
		uPtr += 6
		uPriorOff += 6

		if (!ctx.slotIsImu[pK] || !ctx.slotHasAccel[pK] || !ctx.slotIsImu[cK] || !ctx.slotHasAccel[cK]) continue
		if (((ctx.quarantinedMask and (1 shl pK)) != 0) || ((ctx.quarantinedMask and (1 shl cK)) != 0)) continue

		val eIdx = svfEdgeToOtpeIndex(pK, cK)
		if (eIdx < 0) continue

		if (sc != null && precomputeBand2EdgeDesign(ctx, pK, cK, sc)) {
			solveBand2StrapIrls(ctx, sc, curUPtr, curUPriorOff, xOpt)
			val eq = evalBand2StrapObsAndRao(ctx, sc, pK, cK, dofRatio, gamma2)
			strapGamma[eIdx] = gamma2[0]
			if (minCompGamma != null && eIdx < minCompGamma.size) minCompGamma[eIdx] = gamma2[1]
			if (outEdgeEqs != null && eIdx < outEdgeEqs.size) outEdgeEqs[eIdx] = eq
			map[OnlineTrackerPositionEstimator.ALL_EDGES[eIdx].name] = projectStrapEdgeWarmStart(eIdx, eq.uOptOtpe, bonesOut)
			continue
		}

		// Fallback when mS == 0 or Band-2 edge data is unavailable: preserve Stage 3 MAP + Laplace query
		var gSum = 0.0
		var gMin = 1.0
		for (c in 0 until 6) {
			qSlot.fill(0.0)
			qSlot[curUPtr + c] = 1.0
			val gVal = queryLaplaceObs(lap, solveBones = true, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
				.second.coerceIn(0.0, 1.0)
			gSum += gVal
			if (gVal < gMin) gMin = gVal
		}
		val up0 = xOpt[curUPtr + 0]
		val up1 = xOpt[curUPtr + 1]
		val up2 = xOpt[curUPtr + 2]
		val uc0 = xOpt[curUPtr + 3]
		val uc1 = xOpt[curUPtr + 4]
		val uc2 = xOpt[curUPtr + 5]
		if (svfEdgeSwapsPc(pK, cK)) {
			raw6[0] = uc0
			raw6[1] = uc1
			raw6[2] = uc2
			raw6[3] = up0
			raw6[4] = up1
			raw6[5] = up2
		} else {
			raw6[0] = up0
			raw6[1] = up1
			raw6[2] = up2
			raw6[3] = uc0
			raw6[4] = uc1
			raw6[5] = uc2
		}
		strapGamma[eIdx] = gSum / 6.0
		if (minCompGamma != null && eIdx < minCompGamma.size) minCompGamma[eIdx] = gMin
		map[OnlineTrackerPositionEstimator.ALL_EDGES[eIdx].name] = projectStrapEdgeWarmStart(eIdx, raw6, bonesOut)
	}
	return if (map.isNotEmpty()) map else null
}

// -----------------------------------------------------------------------
// 3.5-Sigma Rao-Score Saved-Strap Verification & Transport
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.buildEmptyStrapFitReport(
	strapGamma: DoubleArray? = null,
	minCompGamma: DoubleArray? = null,
): StrapPriorFitReport {
	val sg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (strapGamma != null) {
		System.arraycopy(strapGamma, 0, sg, 0, min(IkDefaults.TOTAL_EDGE_SLOTS, strapGamma.size))
	}
	val mcg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (minCompGamma != null) {
		System.arraycopy(minCompGamma, 0, mcg, 0, min(IkDefaults.TOTAL_EDGE_SLOTS, minCompGamma.size))
	}
	return StrapPriorFitReport(
		statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code },
		strapGamma = sg,
		minCompGamma = mcg,
		dEff = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsPrior = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsMap = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		duMaxM = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Score = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Crit = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		verifiedMask = 0,
		shiftedMask = 0,
		uResolved = emptyMap(),
	)
}

private fun unpackPriorRRightOldMat3(priorRRightOld: DoubleArray, slot: Int, outMat9: DoubleArray) {
	if (priorRRightOld.size == 81 && slot in 0 until 9) {
		System.arraycopy(priorRRightOld, slot * 9, outMat9, 0, 9)
		return
	}
	val off = slot * 4
	if (off + 3 < priorRRightOld.size) {
		val x = priorRRightOld[off + 0]
		val y = priorRRightOld[off + 1]
		val z = priorRRightOld[off + 2]
		val w = priorRRightOld[off + 3]
		val n2 = x * x + y * y + z * z + w * w
		if (n2.isFinite() && n2 >= 1e-12) {
			val inv = 1.0 / sqrt(n2)
			IkMath.quatToMat3(x * inv, y * inv, z * inv, w * inv, outMat9, 0)
			return
		}
	}
	outMat9.fill(0.0)
	outMat9[0] = 1.0
	outMat9[4] = 1.0
	outMat9[8] = 1.0
}

private fun isAllFinite6(v: DoubleArray): Boolean = v.size >= 6 &&
	v[0].isFinite() &&
	v[1].isFinite() &&
	v[2].isFinite() &&
	v[3].isFinite() &&
	v[4].isFinite() &&
	v[5].isFinite()

private fun dot6(a: DoubleArray, b: DoubleArray): Double = a[0] *
	b[0] +
	a[1] *
	b[1] +
	a[2] *
	b[2] +
	a[3] *
	b[3] +
	a[4] *
	b[4] +
	a[5] *
	b[5]

private fun quadForm6(u: DoubleArray, gMat: DoubleArray): Double {
	var total = 0.0
	for (r in 0 until 6) {
		val rOff = r * 6
		var s = 0.0
		for (c in 0 until 6) s += gMat[rOff + c] * u[c]
		total += u[r] * s
	}
	return total
}

internal fun UnifiedCalibrationSolver.buildRaoEdgeNormalEqs(
	ctx: MapSolveContext,
	stage3: Stage3Result,
): Array<RaoEdgeNormalEq?> {
	val out = arrayOfNulls<RaoEdgeNormalEq>(IkDefaults.TOTAL_EDGE_SLOTS)
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val mS = ctx.mS
	if (mS <= 0 || rLayout.r5Len <= 0 || layout.svfEdges.isEmpty()) return out

	computeSlotRRight(ctx, stage3.xOpt)
	precomputeSvfSinCos(ctx, stage3.xOpt)

	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	val sc = Band2StrapEdgeScratch(mS)
	val gamma2 = DoubleArray(2)
	var uPtr = layout.uEdgesStart
	var uPriorOff = 0

	for ((pK, cK) in layout.svfEdges) {
		if (pK == SLOT_HMD) {
			uPtr += 3
			uPriorOff += 3
			continue
		}
		val curUPtr = uPtr
		val curUPriorOff = uPriorOff
		uPtr += 6
		uPriorOff += 6
		if (!ctx.slotIsImu[pK] || !ctx.slotHasAccel[pK] || !ctx.slotIsImu[cK] || !ctx.slotHasAccel[cK]) continue
		if (((ctx.quarantinedMask and (1 shl pK)) != 0) || ((ctx.quarantinedMask and (1 shl cK)) != 0)) continue
		val eIdx = svfEdgeToOtpeIndex(pK, cK)
		if (eIdx >= 0 && precomputeBand2EdgeDesign(ctx, pK, cK, sc)) {
			solveBand2StrapIrls(ctx, sc, curUPtr, curUPriorOff, stage3.xOpt)
			out[eIdx] = evalBand2StrapObsAndRao(ctx, sc, pK, cK, dofRatio, gamma2)
		}
	}
	return out
}

private class StrapFitContext(
	val ctx: MapSolveContext,
	val bonesOut: DoubleArray,
	val uAnatAll: Array<DoubleArray>,
	val strapWarmStart: Map<String, DoubleArray>?,
	val priorRoles: IntArray,
	val mountConfident: BooleanArray?,
	val priorArr: Array<DoubleArray>?,
	val effPriorMask: Int,
	val useTransport: Boolean,
	val dmSlot9: DoubleArray,
	val dmDeg: DoubleArray,
	val sgOut: DoubleArray,
	val mcgOut: DoubleArray,
	val statusCode: IntArray,
	val dEffArr: DoubleArray,
	val relRmsPriorArr: DoubleArray,
	val relRmsMapArr: DoubleArray,
	val duMaxArr: DoubleArray,
	val t2ScoreArr: DoubleArray,
	val t2CritArr: DoubleArray,
	val uResolved: LinkedHashMap<String, DoubleArray>,
)

private fun transportAndValidatePriorEdge(sf: StrapFitContext, ed: OnlineTrackerPositionEstimator.EdgeDef): DoubleArray? {
	val eIdx = ed.index
	val ps = ed.parent
	val cs = ed.child
	val priorArr = sf.priorArr ?: return null
	if ((sf.effPriorMask and (1 shl eIdx)) == 0) return null
	if ((sf.ctx.quarantinedMask and ((1 shl ps) or (1 shl cs))) != 0) return null
	if (sf.priorRoles.getOrNull(ps) != ps || sf.priorRoles.getOrNull(cs) != cs) return null
	if (sf.useTransport && max(sf.dmDeg[ps], sf.dmDeg[cs]) > OnlineTrackerPositionEstimator.MOUNT_ROT_INVALIDATE_DEG) {
		return null
	}
	val upRaw = priorArr[eIdx]
	val uCand = DoubleArray(6)
	if (sf.useTransport) {
		IkMath.mat3MulVec(sf.dmSlot9, ps * 9, upRaw[0], upRaw[1], upRaw[2], uCand, 0)
		IkMath.mat3MulVec(sf.dmSlot9, cs * 9, upRaw[3], upRaw[4], upRaw[5], uCand, 3)
	} else {
		System.arraycopy(upRaw, 0, uCand, 0, 6)
	}
	val normSq = dot6(uCand, uCand)
	val valid = isAllFinite6(uCand) &&
		normSq > 1e-8 &&
		OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, uCand[0], uCand[1], uCand[2], uCand[3], uCand[4], uCand[5])
	return if (valid) uCand else null
}

private class RaoEdgeEvalResult(
	val dEffE: Double,
	val fitOk: Boolean,
	val gPlusLam: DoubleArray,
	val lMap: DoubleArray,
)

private fun evalEdgeRaoStatistics(
	sf: StrapFitContext,
	eIdx: Int,
	rec: RaoEdgeNormalEq,
	uPriorE: DoubleArray?,
): RaoEdgeEvalResult {
	val gMat = rec.gMat
	val bVec = rec.bVec
	val y2E = rec.y2
	val inflRao = rec.inflRao
	val uOptOtpe = rec.uOptOtpe

	val hEff = DoubleArray(36)
	val aSys = DoubleArray(36)
	val gPlusLam = DoubleArray(36)
	for (r in 0 until 6) {
		val rOff = r * 6
		for (c in 0 until 6) {
			val gRc = gMat[rOff + c]
			val hRc = gRc / inflRao
			hEff[rOff + c] = hRc
			val diagAdd = if (r == c) RAO_LAMBDA_PRIOR_DIAG[r] else 0.0
			aSys[rOff + c] = hRc + diagAdd
			gPlusLam[rOff + c] = gRc + diagAdd
		}
	}

	val lSys = DoubleArray(36)
	val colB = DoubleArray(6)
	val xCol = DoubleArray(6)
	var dEffE = 0.0
	var sysFactorOk = false
	for (r in 0 until 6) colB[r] = hEff[r * 6]
	if (IkMath.solveSpdCholeskyInPlace(6, aSys, colB, xCol, lSys, 1e-12, strictSpd = true)) {
		sysFactorOk = true
		var trM = xCol[0]
		for (j in 1 until 6) {
			for (r in 0 until 6) colB[r] = hEff[r * 6 + j]
			if (!IkMath.solveFromCholeskyInPlace(6, lSys, colB, xCol)) {
				sysFactorOk = false
				break
			}
			trM += xCol[j]
		}
		dEffE = if (sysFactorOk && trM.isFinite()) max(0.0, trM) else 0.0
	}
	sf.dEffArr[eIdx] = dEffE

	val rssMap = max(0.0, quadForm6(uOptOtpe, gMat) - 2.0 * dot6(bVec, uOptOtpe) + y2E)
	val relRmsMapE = if (y2E > 1e-12) sqrt(rssMap / max(1e-12, y2E)) else 0.0
	sf.relRmsMapArr[eIdx] = relRmsMapE

	val t2CritE = dEffE + 3.5 * sqrt(2.0 * max(dEffE, 1e-6))
	sf.t2CritArr[eIdx] = t2CritE

	var fitOk = true
	val lMap = DoubleArray(36)
	if (uPriorE != null) {
		val gradRaw = DoubleArray(6)
		val gEffE = DoubleArray(6)
		for (r in 0 until 6) {
			val rOff = r * 6
			var gu = 0.0
			for (c in 0 until 6) gu += gMat[rOff + c] * uPriorE[c]
			val gr = bVec[r] - gu
			gradRaw[r] = gr
			gEffE[r] = gr / inflRao
		}
		val duRaoE = DoubleArray(6)
		if (!sysFactorOk || !IkMath.solveFromCholeskyInPlace(6, lSys, gEffE, duRaoE)) duRaoE.fill(0.0)
		val duMapE = DoubleArray(6)
		if (!IkMath.solveSpdCholeskyInPlace(6, gPlusLam, gradRaw, duMapE, lMap, 1e-12, strictSpd = true)) duMapE.fill(0.0)
		val duP = sqrt(duMapE[0] * duMapE[0] + duMapE[1] * duMapE[1] + duMapE[2] * duMapE[2])
		val duC = sqrt(duMapE[3] * duMapE[3] + duMapE[4] * duMapE[4] + duMapE[5] * duMapE[5])
		val duMaxE = max(duP, duC)
		val t2ScoreE = max(0.0, dot6(gEffE, duRaoE))
		val rssPrior = max(0.0, quadForm6(uPriorE, gMat) - 2.0 * dot6(bVec, uPriorE) + y2E)
		val relRmsPriorE = if (y2E > 1e-12) sqrt(rssPrior / max(1e-12, y2E)) else 0.0

		sf.duMaxArr[eIdx] = duMaxE
		sf.t2ScoreArr[eIdx] = t2ScoreE
		sf.relRmsPriorArr[eIdx] = relRmsPriorE
		val statFail = t2ScoreE > t2CritE
		val physFail = (duMaxE > 0.055) || (relRmsPriorE > max(0.65, relRmsMapE + 0.12))
		fitOk = !(statFail && physFail)
	}
	return RaoEdgeEvalResult(dEffE, fitOk, gPlusLam, lMap)
}

private fun UnifiedCalibrationSolver.classifySingleEdgeStrapFit(
	sf: StrapFitContext,
	ed: OnlineTrackerPositionEstimator.EdgeDef,
	rec: RaoEdgeNormalEq?,
): Int {
	val eIdx = ed.index
	val ps = ed.parent
	val cs = ed.child
	val edgeName = ed.name

	val uPriorE = transportAndValidatePriorEdge(sf, ed)
	val hasValidPrior = uPriorE != null

	if (rec == null) {
		if (uPriorE != null) {
			sf.statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
			sf.uResolved[edgeName] = uPriorE
		}
		return 0
	}

	val stats = evalEdgeRaoStatistics(sf, eIdx, rec, uPriorE)
	val dEffE = stats.dEffE
	val fitOk = stats.fitOk

	val y2Ok = rec.y2 >= 3.0
	val allAxesVerified = sf.mcgOut[eIdx] >= 0.50 && dEffE >= 3.0 && y2Ok
	val partialAxesTestable = dEffE >= 1.5 && y2Ok

	val uMapProj = sf.strapWarmStart?.get(edgeName) ?: projectStrapEdgeWarmStart(eIdx, rec.uOptOtpe, sf.bonesOut)
	val validUMap = isAllFinite6(uMapProj) &&
		OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(
			eIdx,
			uMapProj[0],
			uMapProj[1],
			uMapProj[2],
			uMapProj[3],
			uMapProj[4],
			uMapProj[5],
		)

	var mountOk = true
	val mc = sf.mountConfident
	if (mc != null) {
		if (ps < mc.size && !mc[ps]) mountOk = false
		if (cs < mc.size && !mc[cs]) mountOk = false
	}

	// 5-way mutually exclusive classification:
	// CONVERGED_SOLVE -> VERIFIED_PRIOR -> PRIOR_MISMATCH_SHIFTED -> REUSED_UNVERIFIED -> COLD_UNOBSERVED
	return when {
		mountOk &&
			sf.sgOut[eIdx] >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH &&
			sf.mcgOut[eIdx] >= 0.35 &&
			y2Ok &&
			validUMap -> {
			sf.statusCode[eIdx] = StrapFitCode.CONVERGED_SOLVE.code
			val needColdRefit = (hasValidPrior && !fitOk) ||
				(!hasValidPrior && sf.ctx.config.usingLearnedU && sf.ctx.config.uNomPriors != null)
			val needTransportRefit = hasValidPrior &&
				fitOk &&
				sf.useTransport &&
				max(sf.dmDeg[ps], sf.dmDeg[cs]) > 1.0
			if (needColdRefit || needTransportRefit) {
				val uRefPrior = if (needColdRefit) sf.uAnatAll[eIdx] else uPriorE!!
				val rRefit = DoubleArray(6) { a -> rec.bVec[a] + RAO_LAMBDA_PRIOR_DIAG[a] * uRefPrior[a] }
				val uClean = DoubleArray(6)
				if (IkMath.solveSpdCholeskyInPlace(6, stats.gPlusLam, rRefit, uClean, stats.lMap, 1e-12, strictSpd = false) &&
					isAllFinite6(uClean)
				) {
					sf.uResolved[edgeName] = projectStrapEdgeWarmStart(eIdx, uClean, sf.bonesOut)
				} else {
					sf.uResolved[edgeName] = uMapProj.copyOf()
				}
			} else {
				sf.uResolved[edgeName] = uMapProj.copyOf()
			}
			1
		}

		mountOk && uPriorE != null && allAxesVerified && fitOk -> {
			sf.statusCode[eIdx] = StrapFitCode.VERIFIED_PRIOR.code
			sf.uResolved[edgeName] = uPriorE.copyOf()
			1
		}

		mountOk && uPriorE != null && partialAxesTestable && !fitOk -> {
			sf.statusCode[eIdx] = StrapFitCode.PRIOR_MISMATCH_SHIFTED.code
			2
		}

		uPriorE != null && (!mountOk || (!allAxesVerified && (!partialAxesTestable || fitOk))) -> {
			sf.statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
			sf.uResolved[edgeName] = uPriorE.copyOf()
			0
		}

		else -> {
			sf.statusCode[eIdx] = StrapFitCode.COLD_UNOBSERVED.code
			0
		}
	}
}

private fun buildPriorTransportRotations(
	rSensorToBone: Array<DoubleArray>,
	mountConfident: BooleanArray?,
	priorRRightOldQ4: DoubleArray?,
	priorHasMnt: BooleanArray?,
	dmSlot9: DoubleArray,
	dmDeg: DoubleArray,
): Boolean {
	for (k in 0 until 9) {
		dmSlot9[k * 9 + 0] = 1.0
		dmSlot9[k * 9 + 4] = 1.0
		dmSlot9[k * 9 + 8] = 1.0
	}
	if (priorHasMnt == null || priorRRightOldQ4 == null) return false
	val rOld9 = DoubleArray(9)
	val log3 = DoubleArray(3)
	val nSlots = min(9, priorHasMnt.size)
	for (k in 0 until nSlots) {
		// Unconfident trackers stay on R_right_old during applyOutcomeToSkeleton, so keep dM_k = I, dmDeg = 0.0.
		if (mountConfident != null && k < mountConfident.size && !mountConfident[k]) continue
		if (!priorHasMnt[k]) continue
		unpackPriorRRightOldMat3(priorRRightOldQ4, k, rOld9)
		val off = k * 9
		IkMath.mat3MulTransA(rSensorToBone[k], 0, rOld9, 0, dmSlot9, off)
		IkMath.so3Log(dmSlot9, off, log3, 0)
		dmDeg[k] = sqrt(log3[0] * log3[0] + log3[1] * log3[1] + log3[2] * log3[2]) * IkDefaults.RAD_TO_DEG
	}
	return true
}

internal fun UnifiedCalibrationSolver.evaluateStrapPriorFitReport(
	ctx: MapSolveContext,
	stage3: Stage3Result,
	bonesOut: DoubleArray,
	strapGamma: DoubleArray,
	minCompGamma: DoubleArray,
	strapWarmStart: Map<String, DoubleArray>?,
	rSensorToBone: Array<DoubleArray>,
	priorRoles: IntArray,
	mountConfident: BooleanArray? = null,
	priorUInBnew: Array<DoubleArray>? = null,
	priorValidMask: Int = 0,
	priorRRightOldQ4: DoubleArray? = null,
	priorHasMnt: BooleanArray? = null,
	precomputedEdgeEqs: Array<RaoEdgeNormalEq?>? = null,
): StrapPriorFitReport {
	var priorArr: Array<DoubleArray>? = null
	if (priorUInBnew != null && priorUInBnew.isNotEmpty()) {
		val arr = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val nCopy = min(IkDefaults.TOTAL_EDGE_SLOTS, priorUInBnew.size)
		for (e in 0 until nCopy) {
			val row = priorUInBnew[e]
			if (row.size >= 6) System.arraycopy(row, 0, arr[e], 0, 6)
		}
		priorArr = arr
	}

	val dmSlot9 = DoubleArray(9 * 9)
	val dmDeg = DoubleArray(9)
	val useTransport = buildPriorTransportRotations(
		rSensorToBone = rSensorToBone,
		mountConfident = mountConfident,
		priorRRightOldQ4 = priorRRightOldQ4,
		priorHasMnt = priorHasMnt,
		dmSlot9 = dmSlot9,
		dmDeg = dmDeg,
	)

	val uAnatAll = OnlineTrackerPositionEstimator.buildAnatColdPriors(
		upperChestLen = bonesOut[BONE_UPPER_CHEST],
		chestLen = bonesOut[BONE_CHEST],
		waistLen = bonesOut[BONE_WAIST],
		hipLen = bonesOut[BONE_HIP],
		upperLegLen = bonesOut[BONE_UPPER_LEG],
		lowerLegLen = bonesOut[BONE_LOWER_LEG],
		upperArmLen = bonesOut[BONE_UPPER_ARM],
		hipsWidth = bonesOut[BONE_HIPS_WIDTH],
		shouldersWidth = bonesOut[BONE_SHOULDERS_WIDTH],
	)

	val sf = StrapFitContext(
		ctx = ctx,
		bonesOut = bonesOut,
		uAnatAll = uAnatAll,
		strapWarmStart = strapWarmStart,
		priorRoles = priorRoles,
		mountConfident = mountConfident,
		priorArr = priorArr,
		effPriorMask = priorValidMask,
		useTransport = useTransport,
		dmSlot9 = dmSlot9,
		dmDeg = dmDeg,
		sgOut = strapGamma.copyOf(),
		mcgOut = minCompGamma.copyOf(),
		statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code },
		dEffArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsPriorArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsMapArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		duMaxArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2ScoreArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2CritArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		uResolved = LinkedHashMap(),
	)

	val edgeData = precomputedEdgeEqs ?: buildRaoEdgeNormalEqs(ctx, stage3)
	var verifiedMask = 0
	var shiftedMask = 0
	for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
		val flag = classifySingleEdgeStrapFit(sf, ed, edgeData[ed.index])
		if (flag == 1) {
			verifiedMask = verifiedMask or (1 shl ed.index)
		} else if (flag == 2) {
			shiftedMask = shiftedMask or (1 shl ed.index)
		}
	}

	return StrapPriorFitReport(
		statusCode = sf.statusCode,
		strapGamma = sf.sgOut,
		minCompGamma = sf.mcgOut,
		dEff = sf.dEffArr,
		relRmsPrior = sf.relRmsPriorArr,
		relRmsMap = sf.relRmsMapArr,
		duMaxM = sf.duMaxArr,
		t2Score = sf.t2ScoreArr,
		t2Crit = sf.t2CritArr,
		verifiedMask = verifiedMask,
		shiftedMask = shiftedMask,
		uResolved = sf.uResolved,
	)
}

// -----------------------------------------------------------------------
// Exogenous Tukey Biweight Floor Tie-In, Bone Unpacking & Final Output
// -----------------------------------------------------------------------

// Exogenous 1-step dispersion-corrected Kalman floor tie-in gated by Tukey Biweight (z_c = 2.5).
// Reuses Stage 4's already-computed sandwich covariance Sigma_disp = P_BB^-1 (H_dataDisp_BB + H_prior_BB) P_BB^-1
// with zero extra LM solve, zero step cliffs (|dg/dz| <= 1.000), and zero mutation of floor-free diagnostics.
internal fun UnifiedCalibrationSolver.computeFloorTieInState(
	ctx: MapSolveContext,
	lap: LaplaceState,
	zFloorRaw: Double,
): FloorTieInState {
	val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
	if (ctx.config.fixedBoneLengths || hStandM !in 0.80..2.30 || zFloorRaw >= 2.5 || !lap.okLPostBB) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val uZ = zFloorRaw / 2.5
	val om = 1.0 - uZ * uZ
	val alphaFl = om * om
	if (alphaFl <= 1e-6) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	val pB = lap.pB
	val subFl = ctx.layout.paramToSubIdx[ctx.layout.idxFloor]
	if (subFl !in 0 until pB) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	val eFl = DoubleArray(pB)
	eFl[subFl] = 1.0
	val uNaive = DoubleArray(pB)
	if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, eFl, uNaive)) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val mB = DoubleArray(pB)
	for (a in 0 until pB) {
		var s = 0.0
		val aOff = a * pB
		for (c in 0 until pB) s += (lap.hDataDispBB[aOff + c] + lap.hPriorBB[aOff + c]) * uNaive[c]
		mB[a] = s
	}
	val uDisp = DoubleArray(pB)
	if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, mB, uDisp)) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val vDisp = uDisp[subFl]
	if (!vDisp.isFinite() || vDisp <= 1e-12) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	return FloorTieInState(alphaFl, uDisp, vDisp, true)
}

internal fun UnifiedCalibrationSolver.applyFloorTieIn(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	rawFloorOffsetM: Double,
	lap: LaplaceState,
	floorTie: FloorTieInState,
): DoubleArray {
	if (!floorTie.active) return xOpt
	val layout = ctx.layout
	val xp = xOpt.copyOf()
	val scale = floorTie.alphaFl * rawFloorOffsetM / floorTie.vDisp
	for (j in 0..8) {
		val subJ = layout.paramToSubIdx[j]
		if (subJ in 0 until lap.pB) {
			xp[j] = (xOpt[j] - scale * floorTie.uDisp[subJ]).coerceIn(ctx.lb[j], ctx.ub[j])
		}
	}
	xp[layout.idxFloor] = xOpt[layout.idxFloor] - floorTie.alphaFl * rawFloorOffsetM
	return xp
}

internal fun UnifiedCalibrationSolver.populateSolvedBones(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	gLl: Double,
	lap: LaplaceState,
	floorTie: FloorTieInState,
	bonesOut: DoubleArray,
	bonesSigma: DoubleArray,
	bonesGamma: DoubleArray,
) {
	if (ctx.config.fixedBoneLengths) {
		for (j in 0 until NUM_BONES) {
			bonesOut[j] = ctx.config.initialBoneLengthsM.getOrElse(j) { 0.0 }
			bonesSigma[j] = 0.0
			bonesGamma[j] = 1.0
		}
		return
	}
	val lHead = xOpt[0]
	val lNeck = xOpt[1]
	val lSp = xOpt[2]
	val dSpl = xOpt[3]
	val lHip = xOpt[4]
	val wHip = xOpt[5]
	val lTh = xOpt[6]
	val lTi = xOpt[7]
	val hAnk = xOpt[8]
	val wSh = xOpt[9]
	val dSh = xOpt[10]
	val lUa = xOpt[11]
	val lLa = xOpt[12]

	val lChTot = 0.6154 * lSp + dSpl
	val initUch = ctx.config.initialBoneLengthsM.getOrElse(BONE_UPPER_CHEST) { 0.0 }
	val initCh = ctx.config.initialBoneLengthsM.getOrElse(BONE_CHEST) { 0.0 }
	val initChSum = initUch + initCh
	val uchRatio = if (initUch.isFinite() && initCh.isFinite() && initChSum > 1e-4) {
		(initUch / initChSum).coerceIn(0.15, 0.85)
	} else {
		0.5
	}
	val chRatio = 1.0 - uchRatio
	bonesOut[BONE_HEAD] = lHead
	bonesOut[BONE_NECK] = lNeck
	bonesOut[BONE_UPPER_CHEST] = uchRatio * lChTot
	bonesOut[BONE_CHEST] = chRatio * lChTot
	bonesOut[BONE_WAIST] = 0.3846 * lSp - dSpl
	bonesOut[BONE_HIP] = lHip
	bonesOut[BONE_UPPER_LEG] = lTh
	bonesOut[BONE_LOWER_LEG] = lTi + hAnk
	bonesOut[BONE_HIPS_WIDTH] = wHip
	bonesOut[BONE_SHOULDERS_WIDTH] = wSh
	bonesOut[BONE_SHOULDERS_DISTANCE] = dSh
	bonesOut[BONE_UPPER_ARM] = lUa
	bonesOut[BONE_LOWER_ARM] = lLa

	val qv = DoubleArray(ctx.pDim)
	val unitBonePairs = intArrayOf(
		BONE_HEAD, 0,
		BONE_NECK, 1,
		BONE_HIP, 4,
		BONE_UPPER_LEG, 6,
		BONE_HIPS_WIDTH, 5,
		BONE_SHOULDERS_WIDTH, 9,
		BONE_SHOULDERS_DISTANCE, 10,
		BONE_UPPER_ARM, 11,
		BONE_LOWER_ARM, 12,
	)
	var uIdx = 0
	while (uIdx < unitBonePairs.size) {
		val boneIdx = unitBonePairs[uIdx]
		val pIdx = unitBonePairs[uIdx + 1]
		qv.fill(0.0)
		qv[pIdx] = 1.0
		val boneFloorTie = if (pIdx <= 8) floorTie else null
		val (s, g) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = boneFloorTie)
		bonesSigma[boneIdx] = s
		bonesGamma[boneIdx] = g
		uIdx += 2
	}

	qv.fill(0.0)
	qv[2] = uchRatio * 0.6154
	qv[3] = uchRatio
	val (sUch, gUch) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_UPPER_CHEST] = sUch
	bonesGamma[BONE_UPPER_CHEST] = gUch

	qv.fill(0.0)
	qv[2] = chRatio * 0.6154
	qv[3] = chRatio
	val (sCh, gCh) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_CHEST] = sCh
	bonesGamma[BONE_CHEST] = gCh

	qv.fill(0.0)
	qv[2] = 0.3846
	qv[3] = -1.0
	val (sWa, gWa) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_WAIST] = sWa
	bonesGamma[BONE_WAIST] = gWa

	qv.fill(0.0)
	qv[7] = 1.0
	qv[8] = 1.0
	val (sLl, _) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_LOWER_LEG] = sLl
	bonesGamma[BONE_LOWER_LEG] = gLl
}

// Convex exogenous standing-height fallback strictly for whole-stature unobservable captures
// (e.g. StandOnly / zero-motion aborts where neither thighs/shins nor spine observe stature).
// Strictly 0.0 on all excited captures and on shallow-bend captures where thighs observe stature.
internal fun UnifiedCalibrationSolver.applyConvexStandHeightFallback(
	ctx: MapSolveContext,
	eyeHeightM: Double,
	eyeGam: Double,
	yFloorRawSig: Double,
	bonesOut: DoubleArray,
	bonesGamma: DoubleArray,
): Double {
	if (ctx.config.fixedBoneLengths) return eyeHeightM
	val gUl = bonesGamma[BONE_UPPER_LEG]
	val gLl = bonesGamma[BONE_LOWER_LEG]
	val sGam = PostureAndStandingState.smoothstep((0.35 - eyeGam) / 0.25)
	val sSig = PostureAndStandingState.smoothstep((yFloorRawSig - 0.09) / 0.08)
	val sLeg = PostureAndStandingState.smoothstep((0.30 - max(gUl, gLl)) / 0.20)
	val wUnobs = sSig * max(sGam, sLeg)
	val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
	if (wUnobs <= 1e-4 || hStandM !in 1.00..2.25) return eyeHeightM
	val hTarget = eyeHeightM + wUnobs * (hStandM - eyeHeightM)
	val scaleH = (hTarget / max(eyeHeightM, 0.80)).coerceIn(0.75, 1.35)
	val scaleBones = intArrayOf(
		BONE_NECK,
		BONE_UPPER_CHEST,
		BONE_CHEST,
		BONE_WAIST,
		BONE_HIP,
		BONE_UPPER_LEG,
		BONE_LOWER_LEG,
		BONE_HIPS_WIDTH,
		BONE_SHOULDERS_DISTANCE,
		BONE_UPPER_ARM,
		BONE_LOWER_ARM,
	)
	for (bi in scaleBones) bonesOut[bi] *= scaleH
	if (!ctx.calibratedWShM.isFinite()) bonesOut[BONE_SHOULDERS_WIDTH] *= scaleH
	return bonesOut[BONE_NECK] +
		bonesOut[BONE_UPPER_CHEST] +
		bonesOut[BONE_CHEST] +
		bonesOut[BONE_WAIST] +
		bonesOut[BONE_HIP] +
		bonesOut[BONE_UPPER_LEG] +
		bonesOut[BONE_LOWER_LEG]
}

private fun UnifiedCalibrationSolver.populateMountOutputs(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	lap: LaplaceState,
	phiWorld: DoubleArray,
	stanceDy: DoubleArray,
	slouchXZ: DoubleArray,
	endDrift: DoubleArray,
	mountSigmaDeg: DoubleArray,
	mountGamma: DoubleArray,
) {
	val layout = ctx.layout
	val qSlot = DoubleArray(ctx.pDim)
	val refMountRad = 35.0 * IkDefaults.DEG_TO_RAD
	val varRefMount = refMountRad * refMountRad
	var anyBreak = false
	for (bk in ctx.driftIsBreak) {
		if (bk) {
			anyBreak = true
			break
		}
	}
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		phiWorld[slot] = IkMath.wrapRad(xOpt[layout.phiStart + i])
		stanceDy[slot] = IkMath.wrapRad(xOpt[layout.dyStart + i])
		slouchXZ[slot * 2 + 0] = xOpt[layout.dxzStart + 2 * i]
		slouchXZ[slot * 2 + 1] = xOpt[layout.dxzStart + 2 * i + 1]
		val dsi = layout.driftSlotIndex[i]
		if (dsi >= 0 && layout.enableDrift && ctx.nFreeK > 0) {
			ctx.fullDriftC.fill(0.0)
			val base = layout.driftStart + dsi * ctx.nFreeK
			for (c in 0 until ctx.nFreeK) ctx.fullDriftC[ctx.freeCols[c]] = xOpt[base + c]
			var edVal = ctx.fullDriftC[layout.nKnots - 1]
			if (!edVal.isFinite()) {
				edVal = 0.0
			} else if (!anyBreak) {
				val dtEnd = abs(layout.knotT[layout.nKnots - 1] - layout.knotT[layout.fixedKnotIdx])
				val useTightArmBound = ctx.config.fixedBoneLengths && (slot == SLOT_L_UA || slot == SLOT_R_UA)
				val limEnd = maxPhysicalDriftRad(dtEnd, useTightArmBound)
				edVal = edVal.coerceIn(-limEnd, limEnd)
			}
			endDrift[slot] = edVal
		}
		// Gauge-invariant sensor-to-bone mounting azimuth alphaMount = psi0 + dy_i - phi_i.
		// Compare posterior variance against operational 35 deg reference scale (never 143 deg stabilizer).
		qSlot.fill(0.0)
		qSlot[layout.phiStart + i] = 1.0
		qSlot[layout.idxPsi0] = -1.0
		qSlot[layout.dyStart + i] = -1.0
		val (sigPhi, _) = queryLaplaceObs(lap, solveBones = true, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
		val varPhi = sigPhi * sigPhi
		mountSigmaDeg[slot] = sigPhi * IkDefaults.RAD_TO_DEG
		mountGamma[slot] = (1.0 - min(varPhi, varRefMount) / varRefMount).coerceIn(0.0, 1.0)
	}
}

private fun UnifiedCalibrationSolver.polishMountingWithDyCoherence(
	ctx: MapSolveContext,
	stage3: Stage3Result,
	lapBase: LaplaceState,
): Pair<DoubleArray, LaplaceState> {
	val needPolish = !ctx.config.fixedBoneLengths &&
		(ctx.slotTbl.torsoDyCohPairs.isNotEmpty() || ctx.slotTbl.legBilateralDyCohPairs.isNotEmpty())
	if (!needPolish) return stage3.xOpt to lapBase

	ctx.enableDyCoherence = true
	val bodyPol = runStage3Irls(
		ctx = ctx,
		xStart = stage3.xOpt,
		nOuter = 2,
		stageMode = STAGE_BODY,
		baseWIrls = stage3.wIrlsOpt,
		freezeBones = true,
	)
	val finalPol = if (ctx.layout.pA > 0) {
		runStage3Irls(
			ctx = ctx,
			xStart = bodyPol.x,
			nOuter = 2,
			stageMode = STAGE_ARM,
			baseWIrls = bodyPol.wIrls,
			freezeBones = true,
		)
	} else {
		bodyPol
	}
	val xMount = finalPol.x
	updateFrozenWeights(ctx, xMount, updateR3Roll = true)
	val lapMount = computeLaplacePrecision(
		ctx = ctx,
		xEval = xMount,
		wIrlsEval = finalPol.wIrls,
		factorEyeCond = true,
	)
	return xMount to lapMount
}

internal fun UnifiedCalibrationSolver.assembleMapSolveOutput(
	ctx: MapSolveContext,
	stage3: Stage3Result,
	gLl: Double,
	lap: LaplaceState,
	minCompGammaOut: DoubleArray? = null,
	strapEdgeEqsOut: Array<RaoEdgeNormalEq?>? = null,
	xMountOut: DoubleArray? = null,
): MapSolveOutput {
	val layout = ctx.layout
	val xOpt = stage3.xOpt

	// Compute chi2PerDof from weighted floor-free residuals left in ctx.r0 by computeLaplacePrecision
	var sumDataSq = 0.0
	for (i in 0 until ctx.nData) sumDataSq += ctx.r0[i] * ctx.r0[i]
	val dof = max(1, ctx.nData - ctx.pDim).toDouble()
	val chi2PerDof = sumDataSq / dof

	// Unweighted residuals for foot-slide & arm-RMS diagnostics (leaves ctx.r0 intact)
	evalResiduals(ctx, xOpt, dataWeights = null, chainMask = BIT_ALL_WITH_TORSO, outRes = ctx.rTrial)
	val footSlideNewCm = computeFootSlideCm(
		ctx.rTrial,
		ctx.rLayout,
		ctx.mL,
		ctx.hasLegL,
		ctx.hasLegR,
		ctx.hasFootL,
		ctx.hasFootR,
		ctx.r2Fac,
	)
	val armRmsCm = computeArmRmsCm(ctx.rTrial, ctx.rLayout, ctx.activeArms, ctx.sqrtWArms, ctx.invSigArmDist)
	val armBentElbowOk = computeArmBentElbowOk(ctx, xOpt)

	// Frozen 100% shift-invariant floor-free statistics for mismatch detection and exogenous Tukey gate
	val qFl = DoubleArray(ctx.pDim)
	qFl[layout.idxFloor] = 1.0
	val (yFloorRawSig, _) = queryLaplaceObs(lap, solveBones = true, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior)
	val rFl = stage3.rawFloorOffsetM
	val zFloor = abs(rFl) / max(yFloorRawSig, 1e-4)
	val floorTie = computeFloorTieInState(ctx, lap, zFloor)
	val xPost = applyFloorTieIn(ctx, xOpt, rFl, lap, floorTie)

	val bonesOut = DoubleArray(NUM_BONES)
	val bonesSigma = DoubleArray(NUM_BONES)
	val bonesGamma = DoubleArray(NUM_BONES)
	populateSolvedBones(ctx, xPost, gLl, lap, floorTie, bonesOut, bonesSigma, bonesGamma)

	val eyeHeightRawM = bonesOut[BONE_NECK] +
		bonesOut[BONE_UPPER_CHEST] +
		bonesOut[BONE_CHEST] +
		bonesOut[BONE_WAIST] +
		bonesOut[BONE_HIP] +
		bonesOut[BONE_UPPER_LEG] +
		bonesOut[BONE_LOWER_LEG]
	val (eyeSig, eyeGam) = if (!ctx.config.fixedBoneLengths) {
		queryLaplaceObs(lap, solveBones = true, lap.gEye, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	} else {
		0.0 to 1.0
	}

	val yFloorSig = if (floorTie.active) {
		queryLaplaceObs(lap, solveBones = true, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie).first
	} else {
		yFloorRawSig
	}
	val yFloorHat = xPost[layout.idxFloor]
	val eyeHeightM = applyConvexStandHeightFallback(
		ctx = ctx,
		eyeHeightM = eyeHeightRawM,
		eyeGam = eyeGam,
		yFloorRawSig = yFloorRawSig,
		bonesOut = bonesOut,
		bonesGamma = bonesGamma,
	)

	// Post-proportions fixed-bone mounting polish: enforce torso/leg stanceDy coherence with
	// solved bone lengths frozen so FirstTimeSetup/PhysicsProportions achieve ContinuousMounting
	// hip-vs-leg parity without perturbing bone lengths or floor offset.
	val (xMount, lapMount) = polishMountingWithDyCoherence(ctx, stage3, lap)
	if (xMountOut != null) System.arraycopy(xMount, 0, xMountOut, 0, min(xMount.size, xMountOut.size))
	val armGripRayAndDist = computeCalibratedArmGripRayAndDist(ctx, xMount)

	val phiWorld = DoubleArray(MAX_BODY_SLOTS)
	val stanceDy = DoubleArray(MAX_BODY_SLOTS)
	val slouchXZ = DoubleArray(MAX_BODY_SLOTS * 2)
	val endDrift = DoubleArray(MAX_BODY_SLOTS)
	val mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 }
	val mountGamma = DoubleArray(MAX_BODY_SLOTS)
	populateMountOutputs(ctx, xMount, lapMount, phiWorld, stanceDy, slouchXZ, endDrift, mountSigmaDeg, mountGamma)
	applySubtreeZ2AmbiguityCheck(ctx, xMount, chi2PerDof, mountSigmaDeg, mountGamma)

	val strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val strapWarmStart = buildStrapWarmStart(ctx, xMount, bonesOut, lapMount, strapGamma, minCompGammaOut, strapEdgeEqsOut)

	return MapSolveOutput(
		bones13 = bonesOut,
		bonesSigma13 = bonesSigma,
		bonesGamma13 = bonesGamma,
		eyeHeightM = eyeHeightM,
		eyeHeightSigmaM = eyeSig,
		eyeHeightGamma = eyeGam,
		yFloorM = yFloorHat,
		rawFloorOffsetM = stage3.rawFloorOffsetM,
		yFloorSigmaM = yFloorSig,
		yFloorRawSigmaM = yFloorRawSig,
		zFloor = zFloor,
		floorBranch = stage3.floorBranch,
		w6t = xOpt[layout.idxW6t],
		psiBody0 = IkMath.wrapRad(xMount[layout.idxPsi0]),
		phiWorld = phiWorld,
		stanceDy = stanceDy,
		slouchXZ = slouchXZ,
		endDrift = endDrift,
		mountSigmaDeg = mountSigmaDeg,
		mountGamma = mountGamma,
		strapWarmStart = strapWarmStart,
		strapGamma = strapGamma,
		footSlideOldCm = stage3.footSlideOldCm,
		footSlideNewCm = footSlideNewCm,
		armRmsCm = armRmsCm,
		armBentElbowOk = armBentElbowOk,
		chi2PerDof = chi2PerDof,
		lmIterations = ctx.totalLmIters,
		armGripRayAndDist = armGripRayAndDist,
	)
}

private fun UnifiedCalibrationSolver.evalScaledCauchyDataDeviance(
	ctx: MapSolveContext,
	res: DoubleArray,
	blockMask: Int,
): Double {
	val c2 = 2.5 * 2.5
	val r5DataLen = ctx.layout.svfEdges.size * ctx.mS * 3
	val scales = ctx.rowIrlsScale
	var d = 0.0
	for (b in 0 until 4) {
		if ((blockMask and ctx.blockBits[b]) == 0) continue
		val st = ctx.blockStarts[b]
		val len = if (b == 3) min(ctx.blockLens[b], r5DataLen) else ctx.blockLens[b]
		val en = st + len
		for (rIdx in st until en) {
			val r = res[rIdx]
			val sc = if (scales != null && rIdx < scales.size && scales[rIdx] > 1e-12) scales[rIdx] else 1.0
			val invSc2 = 1.0 / (sc * sc)
			val rs = r * sc
			d += invSc2 * (0.5 * c2 * ln1p((rs * rs) / c2))
		}
	}
	return d
}

private fun UnifiedCalibrationSolver.escapeTrappedZ2BasinIfFound(
	ctx: MapSolveContext,
	stage3: Stage3Result,
): Stage3Result {
	val layout = ctx.layout
	val dataBitMask = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5
	evalResiduals(ctx, stage3.xOpt, dataWeights = stage3.wIrlsOpt, chainMask = dataBitMask, outRes = ctx.rTrial)
	val r5DataLen = layout.svfEdges.size * ctx.mS * 3
	var rss = 0.0
	var nObs = 0
	for (b in 0 until 4) {
		val st = ctx.blockStarts[b]
		val len = if (b == 3) min(ctx.blockLens[b], r5DataLen) else ctx.blockLens[b]
		for (rIdx in st until st + len) {
			val v = ctx.rTrial[rIdx]
			rss += v * v
			if (abs(v) > 1e-12) nObs++
		}
	}
	val dof = max(1, nObs - ctx.pDim)
	val s2Eff = max(1.0, rss / dof.toDouble())
	evalResiduals(ctx, stage3.xOpt, dataWeights = null, chainMask = dataBitMask, outRes = ctx.rTrial)
	val blockDOpt = DoubleArray(4) { b -> evalScaledCauchyDataDeviance(ctx, ctx.rTrial, ctx.blockBits[b]) }
	val cutMasks = buildConnectedZ2CutMasks(ctx.activeSlots)
	val xWork = DoubleArray(ctx.pDim)
	var bestGainNorm = 0.0
	var bestSeed: DoubleArray? = null
	for (cutMask in cutMasks) {
		var maskS = 0
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			maskS = maskS or (layout.paramMask[layout.phiStart + i] and dataBitMask)
		}
		if ((cutMask and ((1 shl SLOT_L_UA) or (1 shl SLOT_R_UA))) == 0) {
			maskS = maskS and BIT_R4.inv()
		}
		if (maskS == 0) continue
		var dOptS = 0.0
		for (b in 0 until 4) {
			if ((maskS and ctx.blockBits[b]) != 0) dOptS += blockDOpt[b]
		}
		fillZ2FlipVariantA(ctx, stage3.xOpt, cutMask, xWork)
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarA = evalScaledCauchyDataDeviance(ctx, ctx.rTrial, maskS)
		val gainANorm = (dOptS - dVarA) / s2Eff
		if (gainANorm > 4.0 && gainANorm > bestGainNorm) {
			bestGainNorm = gainANorm
			bestSeed = xWork.copyOf()
		}
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			val dxIdx = layout.dxzStart + 2 * i
			xWork[dxIdx] = stage3.xOpt[dxIdx]
			xWork[dxIdx + 1] = stage3.xOpt[dxIdx + 1]
		}
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarB = evalScaledCauchyDataDeviance(ctx, ctx.rTrial, maskS)
		val gainBNorm = (dOptS - dVarB) / s2Eff
		if (gainBNorm > 4.0 && gainBNorm > bestGainNorm) {
			bestGainNorm = gainBNorm
			bestSeed = xWork.copyOf()
		}
	}
	val seed = bestSeed ?: return stage3
	val lockCalBones = ctx.useCalibratedFixedRatios
	updateFrozenWeights(ctx, seed, updateR3Roll = false)
	val xBodyHuber = runBoxLm(ctx, seed, dataWeights = null, huberK = 2.0, maxIter = 45, ftol = 1e-5, xtol = 1e-5, stageMode = STAGE_BODY, freezeBoneLengthsOnly = lockCalBones)
	val bodyIrls = runStage3Irls(ctx, xBodyHuber, nOuter = 3, stageMode = STAGE_BODY, freezeBoneLengthsOnly = lockCalBones)
	val finalIrls = runStage3Arms(ctx, bodyIrls.x, bodyIrls.wIrls, freezeBoneLengthsOnly = lockCalBones)
	evalResiduals(ctx, finalIrls.x, dataWeights = null, chainMask = dataBitMask, outRes = ctx.rTrial)
	val dNew = evalScaledCauchyDataDeviance(ctx, ctx.rTrial, dataBitMask)
	val dOld = blockDOpt[0] + blockDOpt[1] + blockDOpt[2] + blockDOpt[3]
	if ((dOld - dNew) / s2Eff <= 0.5) return stage3
	val rawFloorOffsetM = finalIrls.x[ctx.layout.idxFloor] - ctx.yFloorHint
	return Stage3Result(finalIrls.x, finalIrls.wIrls, stage3.floorBranch, rawFloorOffsetM, stage3.footSlideOldCm)
}

internal fun UnifiedCalibrationSolver.solveUnifiedMap(
	activeSlots: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	quarantined: BooleanArray,
	quarantinedMask: Int,
	durSec: Double,
	tStartSec: Double,
	tEndSec: Double,
	spliceBreakTimes: DoubleArray,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	s1Init: S1InitResult,
	config: SolveConfig,
	torsoYawTravelDeg: Double = 0.0,
): UnifiedMapInternalBundle {
	val ctx = buildMapSolveContext(
		activeSlots = activeSlots,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		quarantined = quarantined,
		quarantinedMask = quarantinedMask,
		durSec = durSec,
		tStartSec = tStartSec,
		tEndSec = tEndSec,
		spliceBreakTimes = spliceBreakTimes,
		stand = stand,
		coresets = coresets,
		s1Init = s1Init,
		config = config,
		torsoYawTravelDeg = torsoYawTravelDeg,
	)
	val stage3Init = runStage3FloorFree(ctx)
	val stage3Bout = runV5WholeBodyBoutGate(ctx, stage3Init)
	val stage3 = escapeTrappedZ2BasinIfFound(ctx, stage3Bout)
	updateFrozenWeights(ctx, stage3.xOpt, updateR3Roll = true)
	val lap = computeLaplacePrecision(
		ctx = ctx,
		xEval = stage3.xOpt,
		wIrlsEval = stage3.wIrlsOpt,
		factorEyeCond = true,
	)
	val gLl = computeLowerLegObsFromLaplace(ctx, lap)
	val minCompGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val strapEdgeEqs = arrayOfNulls<RaoEdgeNormalEq>(IkDefaults.TOTAL_EDGE_SLOTS)
	val xMountOut = DoubleArray(stage3.xOpt.size)
	val mapOut = assembleMapSolveOutput(ctx, stage3, gLl, lap, minCompGammaOut = minCompGamma, strapEdgeEqsOut = strapEdgeEqs, xMountOut = xMountOut)
	val stage3Export = Stage3Result(xMountOut, stage3.wIrlsOpt, stage3.floorBranch, stage3.rawFloorOffsetM, stage3.footSlideOldCm)
	return UnifiedMapInternalBundle(ctx, stage3Export, mapOut, minCompGamma, strapEdgeEqs)
}

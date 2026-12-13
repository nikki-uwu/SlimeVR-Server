package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.AccelPolarityFault
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

private fun isSlotConnectedRaw(input: CaptureInput, frame: Int, rawSlot: Int): Boolean {
	val mask = 1 shl rawSlot
	return ((input.connMask?.get(frame) ?: -1) and (input.freshMask?.get(frame) ?: -1) and mask) != 0
}

/** Shared filter scratch and worker-owned output storage. Only [PreprocessedStream.n] entries are live. */
internal class IdentificationScratch(val limit: Int = SharedRawPoseRing.CAP) {
	val zp = ZpFilterScratch(limit)
	val work4A = DoubleArray(limit * 4)
	val work4B = DoubleArray(limit * 4)
	val work3A = DoubleArray(limit * 3)
	val work3B = DoubleArray(limit * 3)
	val work3C = DoubleArray(limit * 3)
	val chunkIn = DoubleArray(limit * 4)
	val chunkOut = DoubleArray(limit * 4)
	val chunkT = DoubleArray(limit)
	val quatValid = BooleanArray(limit)
	val accelValid = BooleanArray(limit)

	val hmdPosOut = FloatArray(limit * 3)
	val hmdVelOut = FloatArray(limit * 3)
	val hmdAccOut = FloatArray(limit * 3)
	val hmdQuatOut = FloatArray(limit * 4)
	val hmdWOut = FloatArray(limit * 3)
	val hmdAlphaOut = FloatArray(limit * 3)
	val ctrlPosOut = Array(2) { FloatArray(limit * 3) }
	val ctrlAccOut = Array(2) { FloatArray(limit * 3) }
	val qFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 4) }
	val wFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val alphaFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val aFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val qOk = Array(MAX_BODY_SLOTS) { BooleanArray(limit) }
	val aOk = Array(MAX_BODY_SLOTS) { BooleanArray(limit) }
}

internal fun UnifiedCalibrationSolver.computeMaxHmdNorm(input: CaptureInput): Double {
	var maxNorm2 = 0.0
	for (i in 0 until input.nFrames) {
		val px = input.hmdPos[i * 3 + 0].toDouble()
		val py = input.hmdPos[i * 3 + 1].toDouble()
		val pz = input.hmdPos[i * 3 + 2].toDouble()
		if (px.isFinite() && py.isFinite() && pz.isFinite()) {
			val n2 = px * px + py * py + pz * pz
			if (n2 > maxNorm2) maxNorm2 = n2
		}
	}
	return sqrt(maxNorm2)
}

internal fun UnifiedCalibrationSolver.isHmdFrameUninitialized(input: CaptureInput, ri: Int, maxHmdNorm: Double): Boolean {
	val px = input.hmdPos[ri * 3 + 0].toDouble()
	val py = input.hmdPos[ri * 3 + 1].toDouble()
	val pz = input.hmdPos[ri * 3 + 2].toDouble()
	if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) return true
	return maxHmdNorm > 0.25 && abs(px) < 1e-6 && abs(py) < 1e-6 && abs(pz) < 1e-6
}

internal fun UnifiedCalibrationSolver.buildStartupUninitializedImuMask(
	input: CaptureInput,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	maxHmdNorm: Double,
): BooleanArray {
	val nRaw = input.nFrames
	val uninitMask = BooleanArray(nRaw)
	if (activeSlots.size < 3 || nRaw < 2) return uninitMask
	val qStride = input.kSlots * 4
	var prefixEnd = 0
	var hmdWasUninit = false
	while (prefixEnd < nRaw) {
		if (isHmdFrameUninitialized(input, prefixEnd, maxHmdNorm)) hmdWasUninit = true
		var identCnt = 0
		for (kSlot in activeSlots) {
			val bi = rawIdxForSlot[kSlot]
			if (!isSlotConnectedRaw(input, prefixEnd, bi)) continue
			val o = prefixEnd * qStride + bi * 4
			val qx = input.qRaw[o + 0].toDouble()
			val qy = input.qRaw[o + 1].toDouble()
			val qz = input.qRaw[o + 2].toDouble()
			val qw = input.qRaw[o + 3].toDouble()
			if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
				identCnt++
			}
		}
		if (identCnt >= 3) {
			prefixEnd++
		} else {
			break
		}
	}
	if (prefixEnd <= 0 || prefixEnd >= nRaw) return uninitMask
	// Only classify an identity prefix as uninitialized startup telemetry if trackers connect via
	// a real single-frame discontinuity (> 10 deg snap) or accompanied by uninitialized (0,0,0) HMD frames,
	// so smooth synthetic recordings starting upright at identity R_mount = I are untouched.
	// Check each slot at its own identity-prefix exit so staggered tracker connects are still caught.
	var jumpCnt = 0
	for (kSlot in activeSlots) {
		val bi = rawIdxForSlot[kSlot]
		var sEnd = 0
		var hadIdent = false
		while (sEnd < nRaw) {
			if (!isSlotConnectedRaw(input, sEnd, bi)) {
				sEnd++
				continue
			}
			val o = sEnd * qStride + bi * 4
			val qx = input.qRaw[o + 0].toDouble()
			val qy = input.qRaw[o + 1].toDouble()
			val qz = input.qRaw[o + 2].toDouble()
			val qw = input.qRaw[o + 3].toDouble()
			if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
				hadIdent = true
				sEnd++
			} else {
				break
			}
		}
		if (!hadIdent || sEnd <= 0 || sEnd >= nRaw) continue
		val riCheckEnd = min(nRaw - 1, sEnd + 4)
		var jumped = false
		for (ri1 in sEnd..riCheckEnd) {
			if (!isSlotConnectedRaw(input, ri1, bi)) continue
			val o1 = ri1 * qStride + bi * 4
			val bx = input.qRaw[o1 + 0].toDouble()
			val by = input.qRaw[o1 + 1].toDouble()
			val bz = input.qRaw[o1 + 2].toDouble()
			val bw = input.qRaw[o1 + 3].toDouble()
			val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
			if (nb <= 1e-9) continue
			val dotI: Double
			if (isSlotConnectedRaw(input, ri1 - 1, bi)) {
				val o0 = (ri1 - 1) * qStride + bi * 4
				val ax = input.qRaw[o0 + 0].toDouble()
				val ay = input.qRaw[o0 + 1].toDouble()
				val az = input.qRaw[o0 + 2].toDouble()
				val aw = input.qRaw[o0 + 3].toDouble()
				val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
				if (na <= 1e-9) continue
				dotI = (abs(ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
			} else if (ri1 == sEnd) {
				dotI = (abs(bw) / nb).coerceIn(0.0, 1.0)
			} else {
				continue
			}
			if (dotI < 0.9962) {
				jumped = true
				break
			}
		}
		if (jumped) jumpCnt++
	}
	if (jumpCnt >= 3 || hmdWasUninit) {
		for (i in 0 until prefixEnd) uninitMask[i] = true
	}
	return uninitMask
}

internal fun UnifiedCalibrationSolver.maskPerSlotStartupIdentityPrefix(
	work4A: DoubleArray,
	okU: BooleanArray,
	nU: Int,
	hadGlobalUninit: Boolean,
) {
	var slotPrefixEnd = 0
	var hasUnmaskedIdent = false
	while (slotPrefixEnd < nU) {
		if (!okU[slotPrefixEnd]) {
			slotPrefixEnd++
			continue
		}
		val o = slotPrefixEnd * 4
		val qx = work4A[o + 0]
		val qy = work4A[o + 1]
		val qz = work4A[o + 2]
		val qw = work4A[o + 3]
		if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
			hasUnmaskedIdent = true
			slotPrefixEnd++
		} else {
			break
		}
	}
	if (!hasUnmaskedIdent || slotPrefixEnd <= 0 || slotPrefixEnd >= nU) return
	var slotConnectJump = hadGlobalUninit
	if (!slotConnectJump) {
		val checkEnd = min(nU - 1, slotPrefixEnd + 3)
		for (uj in slotPrefixEnd..checkEnd) {
			if (!okU[uj]) continue
			val cOff = uj * 4
			val dotStep = if (okU[uj - 1]) {
				val pOff = (uj - 1) * 4
				abs(
					work4A[pOff + 0] *
						work4A[cOff + 0] +
						work4A[pOff + 1] *
						work4A[cOff + 1] +
						work4A[pOff + 2] *
						work4A[cOff + 2] +
						work4A[pOff + 3] *
						work4A[cOff + 3],
				)
			} else if (uj == slotPrefixEnd) {
				abs(work4A[cOff + 3])
			} else {
				1.0
			}
			if (dotStep < 0.9962) {
				slotConnectJump = true
				break
			}
		}
	}
	if (slotConnectJump) {
		for (u in 0 until slotPrefixEnd) okU[u] = false
	}
}

internal fun UnifiedCalibrationSolver.detectHmdStepAndSpliceBreaks(
	input: CaptureInput,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	nearIdx: IntArray,
	tU: DoubleArray,
	trim: Int,
	maxHmdNorm: Double,
	uninitImuMask: BooleanArray,
	gapOk: BooleanArray,
	yStepCorr: DoubleArray,
): ArrayList<Double> {
	val nRaw = input.nFrames
	val nU = nearIdx.size
	var cumStepY = 0.0
	var lastFinIdx = -1
	var lastFinX = 0.0
	var lastFinY = 0.0
	var lastFinZ = 0.0
	val preMedBuf = DoubleArray(5)
	val postMedBuf = DoubleArray(5)
	for (i in 0 until nRaw) {
		if (!isHmdFrameUninitialized(input, i, maxHmdNorm)) {
			val px = input.hmdPos[i * 3 + 0].toDouble()
			val py = input.hmdPos[i * 3 + 1].toDouble()
			val pz = input.hmdPos[i * 3 + 2].toDouble()
			if (lastFinIdx >= 0) {
				val dtStep = input.tSec[i] - input.tSec[lastFinIdx]
				val dyStep = py - lastFinY
				val dxzStep = hypot(px - lastFinX, pz - lastFinZ)
				if (dtStep in 1e-6..0.10 && abs(dyStep) > 0.12 && dxzStep < 0.08) {
					var nPre = 0
					var p = lastFinIdx
					while (p >= 0 && nPre < 5 && (input.tSec[lastFinIdx] - input.tSec[p]) <= 0.15) {
						if (!isHmdFrameUninitialized(input, p, maxHmdNorm)) {
							preMedBuf[nPre++] = input.hmdPos[p * 3 + 1].toDouble()
						}
						p--
					}
					var nPost = 0
					var q = i
					while (q < nRaw && nPost < 5 && (input.tSec[q] - input.tSec[i]) <= 0.15) {
						if (!isHmdFrameUninitialized(input, q, maxHmdNorm)) {
							postMedBuf[nPost++] = input.hmdPos[q * 3 + 1].toDouble()
						}
						q++
					}
					if (nPre >= 2 && nPost >= 2) {
						val mPre = IkMath.medianInPlace(preMedBuf, nPre)
						val mPost = IkMath.medianInPlace(postMedBuf, nPost)
						if (abs(mPost - mPre) > 0.12) {
							cumStepY += dyStep
						}
					}
				}
			}
			lastFinIdx = i
			lastFinX = px
			lastFinY = py
			lastFinZ = pz
		}
		yStepCorr[i] = cumStepY
	}

	// Split filter/derivative chunks cleanly on non-physical single-tick 3D HMD teleports or recenter/splice jumps
	val spliceBreaksList = ArrayList<Double>(2)
	val qStride = input.kSlots * 4
	for (u in 1 until nU) {
		if (!gapOk[u] || !gapOk[u - 1]) continue
		val ri0 = nearIdx[u - 1]
		val ri1 = nearIdx[u]
		val isStartupConnect = isHmdFrameUninitialized(input, ri0, maxHmdNorm) ||
			isHmdFrameUninitialized(input, ri1, maxHmdNorm) ||
			uninitImuMask[ri0] ||
			uninitImuMask[ri1]
		val dx = input.hmdPos[ri1 * 3 + 0].toDouble() - input.hmdPos[ri0 * 3 + 0].toDouble()
		val dz = input.hmdPos[ri1 * 3 + 2].toDouble() - input.hmdPos[ri0 * 3 + 2].toDouble()
		val dHmdXz = if (dx.isFinite() && dz.isFinite()) hypot(dx, dz) else 0.0
		var rotJump = false
		val q0x = input.hmdRot[ri0 * 4 + 0].toDouble()
		val q0y = input.hmdRot[ri0 * 4 + 1].toDouble()
		val q0z = input.hmdRot[ri0 * 4 + 2].toDouble()
		val q0w = input.hmdRot[ri0 * 4 + 3].toDouble()
		val q1x = input.hmdRot[ri1 * 4 + 0].toDouble()
		val q1y = input.hmdRot[ri1 * 4 + 1].toDouble()
		val q1z = input.hmdRot[ri1 * 4 + 2].toDouble()
		val q1w = input.hmdRot[ri1 * 4 + 3].toDouble()
		val n0 = sqrt(q0x * q0x + q0y * q0y + q0z * q0z + q0w * q0w)
		val n1 = sqrt(q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w)
		if (n0 > 1e-9 && n1 > 1e-9) {
			val dotH = (abs(q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w) / (n0 * n1)).coerceIn(0.0, 1.0)
			if (dotH < 0.976) rotJump = true // > 25 deg single-tick HMD jump
		}
		val isSpliceJump = dHmdXz > 0.12 || rotJump
		if (isSpliceJump) {
			gapOk[u - 1] = false
			gapOk[u] = false
		}
		// Only add a drift-knot decoupler on a true mid-capture multi-body splice jump, never on
		// startup (0,0,0) HMD or identity-IMU connect transitions or HMD-only head glances.
		if (!isStartupConnect && dHmdXz > 0.10) {
			var imuJumpCnt = 0
			for (kSlot in activeSlots) {
				val bi = rawIdxForSlot[kSlot]
				if (!isSlotConnectedRaw(input, ri0, bi) || !isSlotConnectedRaw(input, ri1, bi)) continue
				val o0 = ri0 * qStride + bi * 4
				val o1 = ri1 * qStride + bi * 4
				val ax = input.qRaw[o0 + 0].toDouble()
				val ay = input.qRaw[o0 + 1].toDouble()
				val az = input.qRaw[o0 + 2].toDouble()
				val aw = input.qRaw[o0 + 3].toDouble()
				val bx = input.qRaw[o1 + 0].toDouble()
				val by = input.qRaw[o1 + 1].toDouble()
				val bz = input.qRaw[o1 + 2].toDouble()
				val bw = input.qRaw[o1 + 3].toDouble()
				val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
				val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
				if (na > 1e-9 && nb > 1e-9) {
					val dotI = (abs(ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
					if (dotI < 0.9962) imuJumpCnt++ // > 10 deg single-tick IMU jump
				}
			}
			if (imuJumpCnt >= 3) {
				gapOk[u - 1] = false
				gapOk[u] = false
				val tBreak = tU[u] - tU[trim]
				if (tBreak > 0.0 && (spliceBreaksList.isEmpty() || (tBreak - spliceBreaksList.last()) >= 0.5) && spliceBreaksList.size < 2) {
					spliceBreaksList.add(tBreak)
				}
			}
		}
	}
	return spliceBreaksList
}

internal fun UnifiedCalibrationSolver.copyTrimFloat(src: DoubleArray, d: Int, trim: Int, nTrim: Int, out: FloatArray = FloatArray(nTrim * d)): FloatArray {
	for (i in 0 until nTrim) {
		val sOff = (trim + i) * d
		val dOff = i * d
		for (c in 0 until d) out[dOff + c] = src[sOff + c].toFloat()
	}
	return out
}

internal fun UnifiedCalibrationSolver.prepCtrlPos(
	tRaw: DoubleArray,
	tU: DoubleArray,
	nearIdx: IntArray,
	gapOk: BooleanArray,
	yStepCorr: DoubleArray,
	hh: BooleanArray,
	hp: FloatArray,
	hmdPosRaw: FloatArray,
	hmdPosTrim: FloatArray,
	trim: Int,
	nTrim: Int,
	fsWork: Double,
	work3A: DoubleArray,
	validU: BooleanArray,
	filtValidU: BooleanArray,
	coresetValidU: BooleanArray,
): Boolean {
	val nU = tU.size
	val cc = BooleanArray(nU)
	var ccCnt = 0
	for (u in 0 until nU) {
		val ri = nearIdx[u]
		if (ri < hh.size && hh[ri] && ri * 3 + 2 < hp.size) {
			val cx = hp[ri * 3 + 0].toDouble()
			val cy = hp[ri * 3 + 1].toDouble() - yStepCorr[ri]
			val cz = hp[ri * 3 + 2].toDouble()
			val fin = cx.isFinite() && cy.isFinite() && cz.isFinite()
			if (gapOk[u] && fin) {
				cc[u] = true
				ccCnt++
			}
			work3A[u * 3 + 0] = if (fin) cx else 0.0
			work3A[u * 3 + 1] = if (fin) cy else 0.0
			work3A[u * 3 + 2] = if (fin) cz else 0.0
		} else {
			work3A[u * 3 + 0] = 0.0
			work3A[u * 3 + 1] = 0.0
			work3A[u * 3 + 2] = 0.0
		}
	}
	if (ccCnt.toDouble() / nU.toDouble() <= 0.05) return false

	// Check freeze against previous sample and jump/teleport against last clean sample
	val jumpU = BooleanArray(nU)
	var runFreeze = 0
	var lastGoodU = -1
	for (u in 0 until nU) {
		val dxPrev = if (u > 0) work3A[u * 3 + 0] - work3A[(u - 1) * 3 + 0] else 0.0
		val dyPrev = if (u > 0) work3A[u * 3 + 1] - work3A[(u - 1) * 3 + 1] else 0.0
		val dzPrev = if (u > 0) work3A[u * 3 + 2] - work3A[(u - 1) * 3 + 2] else 0.0
		val dpPrev = sqrt(dxPrev * dxPrev + dyPrev * dyPrev + dzPrev * dzPrev)
		if (u > 0 && dpPrev < 1e-7) runFreeze++ else runFreeze = 0
		val frozen = runFreeze >= 3
		if (runFreeze == 3) {
			val fbLo = max(0, u - 2)
			for (fb in fbLo until u) {
				validU[fb] = false
			}
		}
		var jump = false
		if (lastGoodU >= 0) {
			val dtGood = tU[u] - tU[lastGoodU]
			if (dtGood > 0.0) {
				val gx = work3A[u * 3 + 0] - work3A[lastGoodU * 3 + 0]
				val gy = work3A[u * 3 + 1] - work3A[lastGoodU * 3 + 1]
				val gz = work3A[u * 3 + 2] - work3A[lastGoodU * 3 + 2]
				val dGood = sqrt(gx * gx + gy * gy + gz * gz)
				if (dGood > max(0.14, 4.0 * dtGood)) jump = true
			}
		}
		val ri = nearIdx[u]
		if (!jump && ri > 0 && ri < hh.size && ri * 3 + 2 < hp.size && hh[ri] && hh[ri - 1]) {
			val dtRaw = tRaw[ri] - tRaw[ri - 1]
			if (dtRaw > 0.0 && dtRaw < 0.015) {
				val rdx = hp[ri * 3 + 0] - hp[(ri - 1) * 3 + 0]
				val rdy = hp[ri * 3 + 1] - hp[(ri - 1) * 3 + 1]
				val rdz = hp[ri * 3 + 2] - hp[(ri - 1) * 3 + 2]
				if (rdx * rdx + rdy * rdy + rdz * rdz > 0.05f * 0.05f) jump = true
			}
		}
		val hOff = if (u in trim until trim + nTrim) (u - trim) * 3 else -1
		val hx = if (hOff >= 0) hmdPosTrim[hOff + 0].toDouble() else hmdPosRaw[ri * 3 + 0].toDouble()
		val hy = if (hOff >= 0) hmdPosTrim[hOff + 1].toDouble() else hmdPosRaw[ri * 3 + 1].toDouble() - yStepCorr[ri]
		val hz = if (hOff >= 0) hmdPosTrim[hOff + 2].toDouble() else hmdPosRaw[ri * 3 + 2].toDouble()
		val rx = work3A[u * 3 + 0] - hx
		val ry = work3A[u * 3 + 1] - hy
		val rz = work3A[u * 3 + 2] - hz
		val reach = sqrt(rx * rx + ry * ry + rz * rz)
		val isValid = cc[u] && !frozen && !jump && reach > 0.08 && reach < 1.55
		validU[u] = isValid
		jumpU[u] = jump
		if (isValid) lastGoodU = u
	}

	// Bridge short <= 4-frame invalid/teleport runs by linear interpolation ONLY for zero-phase filtering
	// so 10% isolated teleports do not fragment chunks below len=12 or smear spikes into uniformGrad;
	// validU stays untouched so teleport frames remain excluded from coresets.
	System.arraycopy(validU, 0, filtValidU, 0, nU)
	var u = 0
	while (u < nU) {
		if (validU[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !validU[v]) v++
		val gapLen = v - u
		if (gapLen <= 4 && u > 0 && v < nU && (tU[v] - tU[u - 1]) <= GAP_RESET_S) {
			val p0 = (u - 1) * 3
			val p1 = v * 3
			val invSpan = 1.0 / (gapLen + 1).toDouble()
			for (g in u until v) {
				val alpha = (g - (u - 1)).toDouble() * invSpan
				work3A[g * 3 + 0] = work3A[p0 + 0] + alpha * (work3A[p1 + 0] - work3A[p0 + 0])
				work3A[g * 3 + 1] = work3A[p0 + 1] + alpha * (work3A[p1 + 1] - work3A[p0 + 1])
				work3A[g * 3 + 2] = work3A[p0 + 2] + alpha * (work3A[p1 + 2] - work3A[p0 + 2])
				filtValidU[g] = true
			}
		}
		u = v
	}

	// Exclude ~0.125 s (5 samples) around non-bridged tracking step jumps from coreset eligibility
	// so zero-phase filter edge mismatch between optical hand jumps and IMU streams never leaks into R4.
	System.arraycopy(validU, 0, coresetValidU, 0, nU)
	val padSamples = max(3, (0.125 * fsWork).roundToInt())
	for (idx in 0 until nU) {
		val isEdge = idx > 0 && (filtValidU[idx] != filtValidU[idx - 1])
		if ((jumpU[idx] && !filtValidU[idx]) || isEdge) {
			val lo = max(0, idx - padSamples)
			val hi = min(nU - 1, idx + padSamples)
			for (g in lo..hi) coresetValidU[g] = false
		}
	}
	return true
}

internal fun UnifiedCalibrationSolver.preprocessControllerHandRot(
	input: CaptureInput,
	pacer: CooperativePacer?,
	sideS: Int,
	rawIdxForSlot: IntArray,
	nearIdx: IntArray,
	tU: DoubleArray,
	validU: BooleanArray,
	filtValidU: BooleanArray,
	hhr: BooleanArray,
	hr: FloatArray,
	hnr: BooleanArray?,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	scratch: ZpFilterScratch,
	work4A: DoubleArray,
	work4B: DoubleArray,
	chunkIn: DoubleArray,
	chunkOut: DoubleArray,
	chunkT: DoubleArray,
	ctrlRotOut: Array<FloatArray?>,
	ctrlNeedResetOut: Array<BooleanArray?>,
	ctrlRotUsableOut: BooleanArray,
) {
	val nU = tU.size
	val qStrideIn = input.kSlots * 4
	val uaBi = rawIdxForSlot[if (sideS == 0) SLOT_L_UA else SLOT_R_UA]
	var validCnt = 0
	var rotNonIdentCount = 0
	var adjStepCount = 0
	var noisyJumpCount = 0
	var prevValidU = -1
	var prevQx = 0.0
	var prevQy = 0.0
	var prevQz = 0.0
	var prevQw = 1.0
	for (u in 0 until nU) {
		if (!validU[u]) continue
		validCnt++
		val ri = nearIdx[u]
		if (ri >= hhr.size || !hhr[ri] || ri * 4 + 3 >= hr.size) {
			prevValidU = -1
			continue
		}
		val qx = hr[ri * 4 + 0].toDouble()
		val qy = hr[ri * 4 + 1].toDouble()
		val qz = hr[ri * 4 + 2].toDouble()
		val qw = hr[ri * 4 + 3].toDouble()
		val qNormSq = qx * qx + qy * qy + qz * qz + qw * qw
		val qVecSq = qx * qx + qy * qy + qz * qz
		if (!qNormSq.isFinite() || qNormSq <= 1e-12) {
			prevValidU = -1
			continue
		}
		val invNm = 1.0 / sqrt(qNormSq)
		val ux = qx * invNm
		val uy = qy * invNm
		val uz = qz * invNm
		val uw = qw * invNm
		if ((qVecSq / qNormSq) > 1e-8) rotNonIdentCount++
		if (prevValidU >= 0) {
			val dtStep = tU[u] - tU[prevValidU]
			if (dtStep > 0.0 && dtStep <= 0.2) {
				adjStepCount++
				val dotH = abs(prevQx * ux + prevQy * uy + prevQz * uz + prevQw * uw).coerceIn(0.0, 1.0)
				val handJumpDeg = 2.0 * acos(dotH) * IkDefaults.RAD_TO_DEG
				if (handJumpDeg > 30.0) {
					var uaJumpDeg = 0.0
					if (uaBi >= 0) {
						val riPrev = nearIdx[prevValidU]
						val oPrev = riPrev * qStrideIn + uaBi * 4
						val oCur = ri * qStrideIn + uaBi * 4
						val px = input.qRaw[oPrev + 0].toDouble()
						val py = input.qRaw[oPrev + 1].toDouble()
						val pz = input.qRaw[oPrev + 2].toDouble()
						val pw = input.qRaw[oPrev + 3].toDouble()
						val cx = input.qRaw[oCur + 0].toDouble()
						val cy = input.qRaw[oCur + 1].toDouble()
						val cz = input.qRaw[oCur + 2].toDouble()
						val cw = input.qRaw[oCur + 3].toDouble()
						val pn = sqrt(px * px + py * py + pz * pz + pw * pw)
						val cn = sqrt(cx * cx + cy * cy + cz * cz + cw * cw)
						if (pn > 1e-9 && cn > 1e-9) {
							val dotU = abs((px * cx + py * cy + pz * cz + pw * cw) / (pn * cn)).coerceIn(0.0, 1.0)
							uaJumpDeg = 2.0 * acos(dotU) * IkDefaults.RAD_TO_DEG
						}
					}
					if (uaJumpDeg < max(15.0, 0.5 * handJumpDeg)) {
						noisyJumpCount++
					}
				}
			}
		}
		prevValidU = u
		prevQx = ux
		prevQy = uy
		prevQz = uz
		prevQw = uw
	}
	val rotPresent = validCnt > 0 && rotNonIdentCount >= max(10, validCnt / 10)
	val rotNoisy = adjStepCount > 0 && noisyJumpCount > 0.10 * adjStepCount
	val usable = rotPresent && !rotNoisy
	ctrlRotUsableOut[sideS] = usable
	if (!usable) return

	var lastQx = 0.0
	var lastQy = 0.0
	var lastQz = 0.0
	var lastQw = 1.0
	for (u in 0 until nU) {
		val ri = nearIdx[u]
		if (validU[u] && ri < hhr.size && hhr[ri] && ri * 4 + 3 < hr.size) {
			var qx = hr[ri * 4 + 0].toDouble()
			var qy = hr[ri * 4 + 1].toDouble()
			var qz = hr[ri * 4 + 2].toDouble()
			var qw = hr[ri * 4 + 3].toDouble()
			val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (nm.isFinite() && nm > 1e-12) {
				qx /= nm
				qy /= nm
				qz /= nm
				qw /= nm
				if (qx * lastQx + qy * lastQy + qz * lastQz + qw * lastQw < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
				lastQx = qx
				lastQy = qy
				lastQz = qz
				lastQw = qw
			}
		}
		work4A[u * 4 + 0] = lastQx
		work4A[u * 4 + 1] = lastQy
		work4A[u * 4 + 2] = lastQz
		work4A[u * 4 + 3] = lastQw
	}
	// NLERP-bridge short <= 4-frame invalid/teleport runs matching filtValidU
	var u = 0
	while (u < nU) {
		if (validU[u] || !filtValidU[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !validU[v] && filtValidU[v]) v++
		val gapLen = v - u
		if (gapLen > 0 && u > 0 && v < nU) {
			val p0 = (u - 1) * 4
			val p1 = v * 4
			val q0x = work4A[p0 + 0]
			val q0y = work4A[p0 + 1]
			val q0z = work4A[p0 + 2]
			val q0w = work4A[p0 + 3]
			var q1x = work4A[p1 + 0]
			var q1y = work4A[p1 + 1]
			var q1z = work4A[p1 + 2]
			var q1w = work4A[p1 + 3]
			if (q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w < 0.0) {
				q1x = -q1x
				q1y = -q1y
				q1z = -q1z
				q1w = -q1w
			}
			val invSpan = 1.0 / (gapLen + 1).toDouble()
			for (g in u until v) {
				val alpha = (g - (u - 1)).toDouble() * invSpan
				var qx = q0x + alpha * (q1x - q0x)
				var qy = q0y + alpha * (q1y - q0y)
				var qz = q0z + alpha * (q1z - q0z)
				var qw = q0w + alpha * (q1w - q0w)
				val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				if (nm > 1e-12) {
					qx /= nm
					qy /= nm
					qz /= nm
					qw /= nm
				}
				work4A[g * 4 + 0] = qx
				work4A[g * 4 + 1] = qy
				work4A[g * 4 + 2] = qz
				work4A[g * 4 + 3] = qw
			}
		}
		u = v
	}
	zeroPhaseFilterChunks(work4A, nU, 4, tU, filtValidU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, pacer)
	for (i in 0 until nU) {
		val o = i * 4
		val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
		if (nm > 1e-12) {
			work4B[o] /= nm
			work4B[o + 1] /= nm
			work4B[o + 2] /= nm
			work4B[o + 3] /= nm
		} else {
			work4B[o] = 0.0
			work4B[o + 1] = 0.0
			work4B[o + 2] = 0.0
			work4B[o + 3] = 1.0
		}
	}
	ctrlRotOut[sideS] = copyTrimFloat(work4B, 4, trim, nTrim)
	ctrlNeedResetOut[sideS] = BooleanArray(nTrim) { i ->
		val ri = nearIdx[trim + i]
		if (hnr != null && ri < hnr.size) hnr[ri] else true
	}
}

internal fun UnifiedCalibrationSolver.preprocessBodyTrackers(
	input: CaptureInput,
	pacer: CooperativePacer?,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	slotHasAccel: BooleanArray,
	nearIdx: IntArray,
	binStart: IntArray,
	binEnd: IntArray,
	gapOk: BooleanArray,
	uninitImuMask: BooleanArray,
	hadGlobalUninit: Boolean,
	tU: DoubleArray,
	dt: Double,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	scratch: ZpFilterScratch,
	work4A: DoubleArray,
	work4B: DoubleArray,
	work3A: DoubleArray,
	work3B: DoubleArray,
	work3C: DoubleArray,
	chunkIn: DoubleArray,
	chunkOut: DoubleArray,
	chunkT: DoubleArray,
	qFilt: Array<FloatArray?>,
	aFilt: Array<FloatArray?>,
	wFilt: Array<FloatArray?>,
	alphaFilt: Array<FloatArray?>,
	imuOkOut: Array<BooleanArray?>,
	work: IdentificationScratch,
	accelOk: Array<BooleanArray?>,
) {
	val nU = tU.size
	val okU = work.accelValid
	val qStride = input.kSlots * 4
	val aStride = input.kSlots * 3
	for (k in activeSlots) {
		checkCalculation(pacer)
		val bi = rawIdxForSlot[k]
		val qOkU = work.quatValid
		for (u in 0 until nU) {
			val ri = nearIdx[u]
			okU[u] = gapOk[u] && !uninitImuMask[ri] && isSlotConnectedRaw(input, ri, bi)
			val qOff = ri * qStride + bi * 4
			var qx = input.qRaw[qOff + 0].toDouble()
			var qy = input.qRaw[qOff + 1].toDouble()
			var qz = input.qRaw[qOff + 2].toDouble()
			var qw = input.qRaw[qOff + 3].toDouble()
			val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (nm.isFinite() && nm > 1e-12) {
				qx /= nm
				qy /= nm
				qz /= nm
				qw /= nm
			} else {
				okU[u] = false
				qx = 0.0
				qy = 0.0
				qz = 0.0
				qw = 1.0
			}
			work4A[u * 4 + 0] = qx
			work4A[u * 4 + 1] = qy
			work4A[u * 4 + 2] = qz
			work4A[u * 4 + 3] = qw
		}
		maskPerSlotStartupIdentityPrefix(work4A, okU, nU, hadGlobalUninit)
		for (u in 0 until nU) {
			qOkU[u] = okU[u]
			if (u > 0) {
				val pOff = (u - 1) * 4
				val cOff = u * 4
				val dotPrev = work4A[pOff + 0] *
					work4A[cOff + 0] +
					work4A[pOff + 1] *
					work4A[cOff + 1] +
					work4A[pOff + 2] *
					work4A[cOff + 2] +
					work4A[pOff + 3] *
					work4A[cOff + 3]
				if (dotPrev < 0.0) {
					work4A[cOff + 0] = -work4A[cOff + 0]
					work4A[cOff + 1] = -work4A[cOff + 1]
					work4A[cOff + 2] = -work4A[cOff + 2]
					work4A[cOff + 3] = -work4A[cOff + 3]
				}
				// Split zero-phase filter chunk on impossible instantaneous >35 deg orientation snaps (>1400 deg/s)
				if (okU[u] && okU[u - 1] && abs(dotPrev) < 0.9537) {
					qOkU[u] = false
				}
			}
		}
		zeroPhaseFilterChunks(work4A, nU, 4, tU, qOkU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, pacer)
		for (u in 0 until nU) {
			val o = u * 4
			val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
			if (nm > 1e-12) {
				work4B[o] /= nm
				work4B[o + 1] /= nm
				work4B[o + 2] /= nm
				work4B[o + 3] /= nm
			} else {
				work4B[o] = 0.0
				work4B[o + 1] = 0.0
				work4B[o + 2] = 0.0
				work4B[o + 3] = 1.0
			}
		}
		qFilt[k] = copyTrimFloat(work4B, 4, trim, nTrim, work.qFilt[k])

		omegaWorldFromQuats(work4B, nU, dt, work3A, qOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, qOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
		wFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim, work.wFilt[k])

		uniformGrad(work3B, nU, 3, dt, work3A, qOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, qOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, pacer)
		alphaFilt[k] = copyTrimFloat(work3C, 3, trim, nTrim, work.alphaFilt[k])

		if (slotHasAccel[k]) {
			var sumSqA = 0.0
			var cntA = 0
			val maxPhysicalAccelMps2 = 35.0
			val maxPhysicalAccelSq = maxPhysicalAccelMps2 * maxPhysicalAccelMps2
			val maxImpulseRejectSq = 80.0 * 80.0
			for (u in 0 until nU) {
				val b0 = binStart[u]
				val b1 = binEnd[u]
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				var nClean = 0
				var sxClamped = 0.0
				var syClamped = 0.0
				var szClamped = 0.0
				var nClamped = 0
				for (ri in b0 until b1) {
					if (!isSlotConnectedRaw(input, ri, bi)) continue
					val aOff = ri * aStride + bi * 3
					val ax = input.aRaw[aOff + 0].toDouble()
					val ay = input.aRaw[aOff + 1].toDouble()
					val az = input.aRaw[aOff + 2].toDouble()
					if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) continue
					val magSq = ax * ax + ay * ay + az * az
					if (magSq <= maxPhysicalAccelSq) {
						sx += ax
						sy += ay
						sz += az
						nClean++
					} else if (magSq <= maxImpulseRejectSq) {
						val sc = maxPhysicalAccelMps2 / sqrt(magSq)
						sxClamped += ax * sc
						syClamped += ay * sc
						szClamped += az * sc
						nClamped++
					}
				}
				val fx: Double
				val fy: Double
				val fz: Double
				if (nClean > 0) {
					val invN = 1.0 / nClean.toDouble()
					fx = sx * invN
					fy = sy * invN
					fz = sz * invN
				} else if (nClamped > 0) {
					val invN = 1.0 / nClamped.toDouble()
					fx = sxClamped * invN
					fy = syClamped * invN
					fz = szClamped * invN
				} else {
					// No observation. Keep a finite placeholder outside the filter and likelihood.
					fx = 0.0
					fy = 0.0
					fz = 0.0
				}
				work3A[u * 3 + 0] = fx
				work3A[u * 3 + 1] = fy
				work3A[u * 3 + 2] = fz
				okU[u] = qOkU[u] && nClean + nClamped > 0
				if (okU[u]) {
					sumSqA += fx * fx + fy * fy + fz * fz
					cntA++
				}
			}
			val rmsA = if (cntA > 0) sqrt(sumSqA / cntA.toDouble()) else 0.0
			if (rmsA < 0.01) {
				slotHasAccel[k] = false
				aFilt[k] = null
			} else {
				zeroPhaseFilterChunks(work3A, nU, 3, tU, okU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
				accelOk[k] = work.aOk[k]
				okU.copyInto(work.aOk[k], 0, trim, trim + nTrim)
				aFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim, work.aFilt[k])
			}
		}

		imuOkOut[k] = work.qOk[k]
		qOkU.copyInto(work.qOk[k], 0, trim, trim + nTrim)
	}
}

internal fun UnifiedCalibrationSolver.preprocessCapture(input: CaptureInput, pacer: CooperativePacer? = null, workspace: IdentificationScratch? = null): PreprocessedStream? {
	checkCalculation(pacer)
	val nRaw = input.nFrames
	if (nRaw < 8) return null
	val t0Raw = input.tSec[0]
	val tEndRaw = input.tSec[nRaw - 1]
	val dur = tEndRaw - t0Raw
	if (!dur.isFinite() || dur < 0.25 || dur > 301.0) return null
	for (i in 1 until nRaw) {
		if (!input.tSec[i].isFinite() || input.tSec[i] < input.tSec[i - 1]) return null
	}

	val fsWork = 40.0
	val dt = 1.0 / fsWork
	val nU = max(12, (dur * fsWork).toInt() + 1)
	val tU = DoubleArray(nU) { it * dt }
	val work = workspace ?: IdentificationScratch(nU)
	if (work.limit < nU) return null

	// Nearest raw sample index map + bin bounds [binStart[u], binEnd[u]) for anti-aliased 40 Hz resampling
	val nearIdx = IntArray(nU)
	val binStart = IntArray(nU)
	val binEnd = IntArray(nU)
	val gapOk = BooleanArray(nU)
	var rPtr = 0
	var bPtrL = 0
	var bPtrR = 0
	val halfDt = 0.5 * dt
	// A lower-rate capture can legitimately hold a sample over more than one 25 ms bin.
	// Use its observed cadence, never extend the hold through a genuine interruption.
	val intervals = DoubleArray(nRaw - 1) { input.tSec[it + 1] - input.tSec[it] }
	val period = IkMath.medianInPlace(intervals, intervals.size).coerceIn(0.0, GAP_RESET_S)
	val support = max(halfDt, period)
	for (u in 0 until nU) {
		val targetT = t0Raw + tU[u]
		while (rPtr + 1 < nRaw && input.tSec[rPtr + 1] < targetT) rPtr++
		var best = rPtr
		if (rPtr + 1 < nRaw && abs(input.tSec[rPtr + 1] - targetT) < abs(input.tSec[rPtr] - targetT)) {
			best = rPtr + 1
		}
		nearIdx[u] = best
		val distance = abs(input.tSec[best] - targetT)
		val bracket = rPtr + 1 < nRaw && input.tSec[rPtr + 1] - input.tSec[rPtr] <= GAP_RESET_S
		gapOk[u] = distance <= halfDt || (bracket && distance <= support)
		val tLo = targetT - halfDt
		val tHi = targetT + halfDt
		while (bPtrL < nRaw && input.tSec[bPtrL] < tLo) bPtrL++
		while (bPtrR < nRaw && input.tSec[bPtrR] <= tHi) bPtrR++
		if (bPtrR == bPtrL && gapOk[u] && period > dt) {
			binStart[u] = best
			binEnd[u] = best + 1
		} else {
			binStart[u] = bPtrL
			binEnd[u] = bPtrR
		}
	}

	// Determine active canonical slots 0..10
	val kIn = if (input.slotMapping != null) {
		min(input.kSlots, input.slotMapping.size)
	} else {
		min(input.kSlots, MAX_BODY_SLOTS)
	}
	val rawIdxForSlot = IntArray(MAX_BODY_SLOTS) { -1 }
	val slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true }
	val slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { true }
	val activeList = ArrayList<Int>(MAX_BODY_SLOTS)
	for (bi in 0 until kIn) {
		val canSlot = if (input.slotMapping != null && bi < input.slotMapping.size) {
			input.slotMapping[bi]
		} else {
			bi
		}
		if (canSlot !in 0 until MAX_BODY_SLOTS) continue
		if (rawIdxForSlot[canSlot] >= 0) continue
		var connCnt = 0
		for (u in 0 until nU) {
			if (gapOk[u] && isSlotConnectedRaw(input, nearIdx[u], bi)) connCnt++
		}
		if (connCnt.toDouble() / nU.toDouble() > 0.5) {
			rawIdxForSlot[canSlot] = bi
			val imuFlag = if (input.isImu != null && bi < input.isImu.size) input.isImu[bi] else true
			val accFlag = if (input.hasAcceleration != null && bi < input.hasAcceleration.size) input.hasAcceleration[bi] else true
			slotIsImu[canSlot] = imuFlag
			slotHasAccel[canSlot] = imuFlag && accFlag
			activeList.add(canSlot)
		}
	}
	activeList.sort()
	val activeSlots = activeList.toIntArray()
	if (activeSlots.isEmpty()) return null

	val fcEff = min(FC_WORK_HZ, 0.45 * fsWork)
	val tauS = 1.0 / (2.0 * PI * fcEff)
	val scratch = work.zp
	val work4A = work.work4A
	val work4B = work.work4B
	val work3A = work.work3A
	val work3B = work.work3B
	val work3C = work.work3C
	val chunkIn = work.chunkIn
	val chunkOut = work.chunkOut
	val chunkT = work.chunkT

	// Boundary trim (0.4 s) matching proto.py
	val rawTrim = min(16, nU / 10)
	val trim = if (nU - 2 * rawTrim >= 20) rawTrim else 0
	val nTrim = nU - 2 * trim
	val tTrim = DoubleArray(nTrim) { tU[trim + it] - tU[trim] }

	// 0. Guard startup (0,0,0) HMD / identity-IMU connect prefixes, stitch pure vertical Guardian steps,
	// and split true mid-capture multi-body splice breaks.
	val maxHmdNorm = computeMaxHmdNorm(input)
	val uninitImuMask = buildStartupUninitializedImuMask(input, activeSlots, rawIdxForSlot, maxHmdNorm)
	var hadGlobalUninit = false
	for (ri in 0 until nRaw) {
		if (uninitImuMask[ri]) {
			hadGlobalUninit = true
			break
		}
	}
	val yStepCorr = DoubleArray(nRaw)
	val spliceBreaksList = detectHmdStepAndSpliceBreaks(
		input = input,
		activeSlots = activeSlots,
		rawIdxForSlot = rawIdxForSlot,
		nearIdx = nearIdx,
		tU = tU,
		trim = trim,
		maxHmdNorm = maxHmdNorm,
		uninitImuMask = uninitImuMask,
		gapOk = gapOk,
		yStepCorr = yStepCorr,
	)

	// 1. HMD pose & kinematics
	val hmdOkU = BooleanArray(nU)
	for (u in 0 until nU) {
		val ri = nearIdx[u]
		val offset = ri * 4
		var norm2 = 0.0
		for (j in offset until offset + 4) {
			val q = input.hmdRot[j].toDouble()
			norm2 += q * q
		}
		val hmdValid = norm2.isFinite() && norm2 > 1e-24 && !isHmdFrameUninitialized(input, ri, maxHmdNorm)
		val px = input.hmdPos[ri * 3 + 0].toDouble()
		val py = input.hmdPos[ri * 3 + 1].toDouble() - yStepCorr[ri]
		val pz = input.hmdPos[ri * 3 + 2].toDouble()
		hmdOkU[u] = gapOk[u] && hmdValid
		work3A[u * 3 + 0] = if (hmdValid) px else 0.0
		work3A[u * 3 + 1] = if (hmdValid) py else 0.0
		work3A[u * 3 + 2] = if (hmdValid) pz else 0.0
	}
	zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
	val hmdPosOut = copyTrimFloat(work3B, 3, trim, nTrim, work.hmdPosOut)

	uniformGrad(work3B, nU, 3, dt, work3A, hmdOkU)
	zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, pacer)
	val hmdVelOut = copyTrimFloat(work3C, 3, trim, nTrim, work.hmdVelOut)

	uniformGrad(work3C, nU, 3, dt, work3A, hmdOkU)
	zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
	val hmdAccOut = copyTrimFloat(work3B, 3, trim, nTrim, work.hmdAccOut)

	// HMD orientation
	for (u in 0 until nU) {
		val ri = nearIdx[u]
		var qx = input.hmdRot[ri * 4 + 0].toDouble()
		var qy = input.hmdRot[ri * 4 + 1].toDouble()
		var qz = input.hmdRot[ri * 4 + 2].toDouble()
		var qw = input.hmdRot[ri * 4 + 3].toDouble()
		val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		if (nm.isFinite() && nm > 1e-12) {
			qx /= nm
			qy /= nm
			qz /= nm
			qw /= nm
		} else {
			hmdOkU[u] = false
			qx = 0.0
			qy = 0.0
			qz = 0.0
			qw = 1.0
		}
		if (u > 0) {
			val pOff = (u - 1) * 4
			if (work4A[pOff] * qx + work4A[pOff + 1] * qy + work4A[pOff + 2] * qz + work4A[pOff + 3] * qw < 0.0) {
				qx = -qx
				qy = -qy
				qz = -qz
				qw = -qw
			}
		}
		work4A[u * 4 + 0] = qx
		work4A[u * 4 + 1] = qy
		work4A[u * 4 + 2] = qz
		work4A[u * 4 + 3] = qw
	}
	zeroPhaseFilterChunks(work4A, nU, 4, tU, hmdOkU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, pacer)
	for (u in 0 until nU) {
		val o = u * 4
		val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
		if (nm > 1e-12) {
			work4B[o] /= nm
			work4B[o + 1] /= nm
			work4B[o + 2] /= nm
			work4B[o + 3] /= nm
		} else {
			work4B[o] = 0.0
			work4B[o + 1] = 0.0
			work4B[o + 2] = 0.0
			work4B[o + 3] = 1.0
		}
	}
	val hmdQuatOut = copyTrimFloat(work4B, 4, trim, nTrim, work.hmdQuatOut)

	omegaWorldFromQuats(work4B, nU, dt, work3A, hmdOkU)
	zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
	val hmdWOut = copyTrimFloat(work3B, 3, trim, nTrim, work.hmdWOut)

	uniformGrad(work3B, nU, 3, dt, work3A, hmdOkU)
	zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, pacer)
	val hmdAlphaOut = copyTrimFloat(work3C, 3, trim, nTrim, work.hmdAlphaOut)
	val hmdOkOut = BooleanArray(nTrim) { hmdOkU[trim + it] }

	// 2. Controllers with G1 bit-identical freeze, G2 jump despiker & optional hand-rotation filtering
	val ctrlPosOut = arrayOfNulls<FloatArray>(2)
	val ctrlAccOut = arrayOfNulls<FloatArray>(2)
	val ctrlValidOut = Array(2) { BooleanArray(nTrim) }
	val hasHandRotInput = input.hasHandRotL != null || input.hasHandRotR != null
	val ctrlRotOut = arrayOfNulls<FloatArray>(2)
	val ctrlNeedResetOut = arrayOfNulls<BooleanArray>(2)
	val ctrlRotUsableOut = BooleanArray(2)
	val hasHands = arrayOf(input.hasHandL, input.hasHandR)
	val handPoss = arrayOf(input.handPosL, input.handPosR)
	val hasHandRots = arrayOf(input.hasHandRotL, input.hasHandRotR)
	val handRots = arrayOf(input.handRotL, input.handRotR)
	val handNeedRsts = arrayOf(input.handNeedResetL, input.handNeedResetR)
	val validU = BooleanArray(nU)
	val filtValidU = BooleanArray(nU)
	val coresetValidU = BooleanArray(nU)
	for (s in 0 until 2) {
		val hh = hasHands[s] ?: continue
		val hp = handPoss[s] ?: continue
		if (!prepCtrlPos(
				tRaw = input.tSec,
				tU = tU,
				nearIdx = nearIdx,
				gapOk = gapOk,
				yStepCorr = yStepCorr,
				hh = hh,
				hp = hp,
				hmdPosRaw = input.hmdPos,
				hmdPosTrim = hmdPosOut,
				trim = trim,
				nTrim = nTrim,
				fsWork = fsWork,
				work3A = work3A,
				validU = validU,
				filtValidU = filtValidU,
				coresetValidU = coresetValidU,
			)
		) {
			continue
		}
		zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
		ctrlPosOut[s] = copyTrimFloat(work3B, 3, trim, nTrim, work.ctrlPosOut[s])

		uniformGrad(work3B, nU, 3, dt, work3A, filtValidU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, pacer)
		uniformGrad(work3C, nU, 3, dt, work3A, filtValidU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, pacer)
		ctrlAccOut[s] = copyTrimFloat(work3B, 3, trim, nTrim, work.ctrlAccOut[s])

		for (i in 0 until nTrim) ctrlValidOut[s][i] = coresetValidU[trim + i]

		val hhr = hasHandRots[s]
		val hr = handRots[s]
		if (hasHandRotInput && hhr != null && hr != null) {
			preprocessControllerHandRot(
				input = input,
				pacer = pacer,
				sideS = s,
				rawIdxForSlot = rawIdxForSlot,
				nearIdx = nearIdx,
				tU = tU,
				validU = validU,
				filtValidU = filtValidU,
				hhr = hhr,
				hr = hr,
				hnr = handNeedRsts[s],
				trim = trim,
				nTrim = nTrim,
				tauS = tauS,
				scratch = scratch,
				work4A = work4A,
				work4B = work4B,
				chunkIn = chunkIn,
				chunkOut = chunkOut,
				chunkT = chunkT,
				ctrlRotOut = ctrlRotOut,
				ctrlNeedResetOut = ctrlNeedResetOut,
				ctrlRotUsableOut = ctrlRotUsableOut,
			)
		}
	}

	// 3. Active body trackers (streamed one tracker at a time reusing single-tracker scratch!)
	val qFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val aFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val wFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val alphaFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val imuOkOut = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	val accelOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	preprocessBodyTrackers(
		input = input,
		pacer = pacer,
		activeSlots = activeSlots,
		rawIdxForSlot = rawIdxForSlot,
		slotHasAccel = slotHasAccel,
		nearIdx = nearIdx,
		binStart = binStart,
		binEnd = binEnd,
		gapOk = gapOk,
		uninitImuMask = uninitImuMask,
		hadGlobalUninit = hadGlobalUninit,
		tU = tU,
		dt = dt,
		trim = trim,
		nTrim = nTrim,
		tauS = tauS,
		scratch = scratch,
		work4A = work4A,
		work4B = work4B,
		work3A = work3A,
		work3B = work3B,
		work3C = work3C,
		chunkIn = chunkIn,
		chunkOut = chunkOut,
		chunkT = chunkT,
		qFilt = qFilt,
		aFilt = aFilt,
		wFilt = wFilt,
		alphaFilt = alphaFilt,
		imuOkOut = imuOkOut,
		work = work,
		accelOk = accelOk,
	)

	if (hmdOkOut.none { it }) return null
	val usable = activeSlots.filter { k ->
		var count = 0
		for (i in 0 until nTrim) if (work.qOk[k][i]) count++
		if (count <= nTrim / 2) rawIdxForSlot[k] = -1
		count > nTrim / 2
	}.toIntArray()
	// All stand-relative rotations must be anchored in one observed physical pose.
	if (usable.isEmpty() || (0 until nTrim).none { i -> hmdOkOut[i] && usable.all { work.qOk[it][i] } }) return null
	val armsModesOut = Array(MAX_BODY_SLOTS) { k ->
		val bi = rawIdxForSlot[k]
		val arr = input.armsResetModes
		if (bi >= 0 && arr != null && bi < arr.size) arr[bi] else ArmsResetModes.BACK
	}

	val priorPolO24 = IntArray(MAX_BODY_SLOTS)
	val priorPolQuar = BooleanArray(MAX_BODY_SLOTS)
	val priorO24In = input.priorPolarityO24Idx
	val priorQuarIn = input.priorPolarityQuarantined
	if (priorO24In != null || priorQuarIn != null) {
		for (k in usable) {
			if (!slotIsImu[k] || !slotHasAccel[k]) continue
			val bi = rawIdxForSlot[k]
			if (bi < 0) continue
			val qFlag = priorQuarIn != null && bi < priorQuarIn.size && priorQuarIn[bi]
			priorPolQuar[k] = qFlag
			val rawOp = if (qFlag) {
				0
			} else if (priorO24In != null && bi < priorO24In.size) {
				priorO24In[bi]
			} else {
				0
			}
			priorPolO24[k] = if (rawOp in 1 until IkMath.O24_COUNT) rawOp else 0
		}
	}

	return PreprocessedStream(
		fs = fsWork,
		dt = dt,
		n = nTrim,
		tSec = tTrim,
		activeSlots = usable,
		rawIdxForSlot = rawIdxForSlot,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		hmdPos = hmdPosOut,
		hmdVel = hmdVelOut,
		hmdAcc = hmdAccOut,
		hmdQuat = hmdQuatOut,
		hmdW = hmdWOut,
		hmdAlpha = hmdAlphaOut,
		hmdOk = hmdOkOut,
		ctrlPos = ctrlPosOut,
		ctrlAcc = ctrlAccOut,
		ctrlValid = ctrlValidOut,
		hasHandRotInput = hasHandRotInput,
		ctrlRot = ctrlRotOut,
		ctrlNeedReset = ctrlNeedResetOut,
		ctrlRotUsable = ctrlRotUsableOut,
		qFilt = qFilt,
		aFilt = aFilt,
		wFilt = wFilt,
		alphaFilt = alphaFilt,
		imuOk = imuOkOut,
		accelOk = accelOk,
		armsResetModes = armsModesOut,
		spliceBreakTimes = DoubleArray(spliceBreaksList.size) { spliceBreaksList[it] },
		priorPolarityO24Idx = priorPolO24,
		priorPolarityQuarantined = priorPolQuar,
	)
}

// -----------------------------------------------------------------------
// Pairwise 6-DoF joint-center accel coupling fit (shared by Stage 0/1B/1C)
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
		val ajr0 = cp * aj0 + sp * aj2
		val ajr1 = aj1
		val ajr2 = -sp * aj0 + cp * aj2
		val d0 = (ajr0 - ai[ao + 0]) * wt
		val d1 = (ajr1 - ai[ao + 1]) * wt
		val d2 = (ajr2 - ai[ao + 2]) * wt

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
			// Kj_r = R_y(psi) * Kj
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

			// C = -Ki^T * Kj_r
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
		sumLoss += if (robustCauchy) cauchyC2 * ln1p(r2t / cauchyC2) else r2t
	}
	return sumLoss / m.toDouble()
}

internal fun UnifiedCalibrationSolver.pairAccelFitFast(
	ai: DoubleArray, // m * 3
	ki: DoubleArray, // m * 9
	aj: DoubleArray, // m * 3
	kj: DoubleArray, // m * 9 (may be empty if zeroK_j = true)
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
	var cauchyC2Init = 0.0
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
		cauchyC2Init = cCauchy * cCauchy
		for (t in 0 until m) {
			val nm = normMax[t]
			if (nm > cap) {
				val r = cap / nm
				wFrame[t] = r * r
			}
		}
	}
	val cauchyC2 = cauchyC2Init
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
			ai,
			ki,
			aj,
			kj,
			m,
			zeroKj,
			rDiag,
			uCap,
			robustCauchy,
			cauchyC2,
			psi,
			wFrame,
			updateKtk = false,
			sc = sc,
		)
		if (e < bestE) {
			bestE = e
			bestPsi = psi
			System.arraycopy(u6, 0, bestU, 0, 6)
		}
	}
	// The relative yaw is a continuous nuisance angle. Refine both sides of the
	// same coarse minimum so grid phase cannot be mistaken for limb separation.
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

	// 2-iteration Cauchy IRLS refinement at bestPsi so transient single-tracker impulses/belly-pinches cannot bias u or err
	if (robustCauchy && bestE < 1e17) {
		val wIrls = sc.weights
		val cp = cos(bestPsi)
		val sp = sin(bestPsi)
		for (it in 0 until 2) {
			val u0 = bestU[0]
			val u1 = bestU[1]
			val u2 = bestU[2]
			val u3 = bestU[3]
			val u4 = bestU[4]
			val u5 = bestU[5]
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
				wIrls[t] = 1.0 / (1.0 + r2t / cauchyC2)
			}
			val eRef = solvePairFitWeightedAtYaw(
				ai,
				ki,
				aj,
				kj,
				m,
				zeroKj,
				rDiag,
				uCap,
				robustCauchy,
				cauchyC2,
				bestPsi,
				wIrls,
				updateKtk = true,
				sc = sc,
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

internal fun UnifiedCalibrationSolver.sliceSlotMatricesAndK(
	proc: PreprocessedStream,
	slot: Int,
	sel: IntArray,
	rRaw0: DoubleArray?, // if non-null, computes R_tilde = R_raw * R_raw0^T and K_tilde
	outR: DoubleArray, // sel.size * 9
	outK: DoubleArray, // sel.size * 9
	outA: DoubleArray?, // sel.size * 3 (optional)
) {
	val qArr = proc.qFilt[slot]!!
	val wArr = proc.wFilt[slot]!!
	val alArr = proc.alphaFilt[slot]!!
	val aArr = proc.aFilt[slot]
	val rTmp = DoubleArray(9)
	for (si in sel.indices) {
		val i = sel[si]
		val qOff = i * 4
		IkMath.quatToMat3(
			qArr[qOff + 0].toDouble(),
			qArr[qOff + 1].toDouble(),
			qArr[qOff + 2].toDouble(),
			qArr[qOff + 3].toDouble(),
			rTmp,
			0,
		)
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
		val qOff = i * 4
		val ro = si * 9
		IkMath.quatToMat3(
			proc.hmdQuat[qOff + 0].toDouble(),
			proc.hmdQuat[qOff + 1].toDouble(),
			proc.hmdQuat[qOff + 2].toDouble(),
			proc.hmdQuat[qOff + 3].toDouble(),
			outR,
			ro,
		)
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
			values[count++] = norm3(a, o)
		}
		val body = if (count > 0) IkMath.medianInPlace(values, count) else 0.0
		max(body, norm3(proc.hmdAcc, o))
	}
}

private fun norm3(v: FloatArray, o: Int): Double {
	val x = v[o].toDouble()
	val y = v[o + 1].toDouble()
	val z = v[o + 2].toDouble()
	return sqrt(x * x + y * y + z * z)
}

internal fun UnifiedCalibrationSolver.selectExcitedIndices(exc: DoubleArray, thresh: Double, minCount: Int, maxCount: Int, fallbackTop: Int): IntArray {
	val n = exc.size
	if (n == 0) return IntArray(0)
	var cnt = 0
	for (i in 0 until n) if (exc[i] > thresh) cnt++
	if (cnt < minCount) {
		val take = min(fallbackTop, n)
		val order = IntArray(n) { it }
		// Partial sort / simple sort by exc descending (n <= 12000; quick primitive indices)
		val sortedIdx = order.sortedBy { exc[it] }
		val out = IntArray(take) { sortedIdx[n - take + it] }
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

// -----------------------------------------------------------------------
// Stage 0: O_24 Accel Polarity Verification via Iterative Sparse Peeling
// -----------------------------------------------------------------------

internal class PolarityReport(
	val o24Idx: IntArray,
	var faults: List<AccelPolarityFault>,
	val quarantinedForSolver: BooleanArray, // true if excluded from Stage 1/3 zpSVF4
	val faultDetectedMask: Int, // bitmask of ALL slots with hardware polarity faults (compensated or quarantined)
	val evaluatedForSlot: BooleanArray = BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS),
) {
	val ops: IntArray get() = o24Idx
}

internal fun UnifiedCalibrationSolver.applyO24ToSlotStreamInPlace(
	proc: PreprocessedStream,
	k: Int,
	o24Op: Int,
	aSelK: DoubleArray?,
	aPcbSelK: DoubleArray?,
	rSelK: DoubleArray?,
	sel: IntArray?,
	m: Int,
	v3: DoubleArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
) {
	val aFull = proc.aFilt[k] ?: return
	val qFull = proc.qFilt[k] ?: return
	val aOk = proc.accelOk[k]
	val rTmp = DoubleArray(9)
	val oOff = o24Op * 9
	for (i in 0 until proc.n) {
		if (aOk != null && !aOk[i]) continue
		val qOff = i * 4
		val aOff = i * 3
		IkMath.quatToMat3(
			qFull[qOff + 0].toDouble(),
			qFull[qOff + 1].toDouble(),
			qFull[qOff + 2].toDouble(),
			qFull[qOff + 3].toDouble(),
			rTmp,
			0,
		)
		IkMath.mat3MulTransVec(rTmp, 0, aFull[aOff].toDouble(), aFull[aOff + 1].toDouble(), aFull[aOff + 2].toDouble(), v3, 0)
		IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
		IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
		aFull[aOff + 0] = rw3[0].toFloat()
		aFull[aOff + 1] = rw3[1].toFloat()
		aFull[aOff + 2] = rw3[2].toFloat()
	}
	if (aSelK != null && aPcbSelK != null && rSelK != null && sel != null) {
		for (t in 0 until m) {
			val i = sel[t]
			val ao = t * 3
			aSelK[ao + 0] = aFull[i * 3 + 0].toDouble()
			aSelK[ao + 1] = aFull[i * 3 + 1].toDouble()
			aSelK[ao + 2] = aFull[i * 3 + 2].toDouble()
			IkMath.mat3MulTransVec(rSelK, t * 9, aSelK[ao], aSelK[ao + 1], aSelK[ao + 2], v3, 0)
			aPcbSelK[ao + 0] = v3[0]
			aPcbSelK[ao + 1] = v3[1]
			aPcbSelK[ao + 2] = v3[2]
		}
	}
}

internal fun UnifiedCalibrationSolver.finalizeUnpeeledSlotsAndSurvivingPriors(
	proc: PreprocessedStream,
	mode: String,
	unresolved: List<Int>,
	decidedIdentity: BooleanArray,
	o24Idx: IntArray,
	quarantined: BooleanArray,
	evaluated: BooleanArray,
	initialFaultMask: Int,
	v3: DoubleArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
): Int {
	var faultMask = initialFaultMask
	for (k in unresolved) {
		if (decidedIdentity[k]) {
			o24Idx[k] = IkMath.O24_IDX_IDENTITY
			quarantined[k] = false
			evaluated[k] = true
		} else {
			evaluated[k] = false
			val priorQuar = proc.priorPolarityQuarantined[k]
			val pOp = proc.priorPolarityO24Idx[k]
			if (priorQuar) {
				o24Idx[k] = IkMath.O24_IDX_IDENTITY
				quarantined[k] = true
				faultMask = faultMask or (1 shl k)
			} else if (pOp in 1 until IkMath.O24_COUNT) {
				o24Idx[k] = pOp
				faultMask = faultMask or (1 shl k)
				if (mode == "auto") {
					applyO24ToSlotStreamInPlace(proc, k, pOp, null, null, null, null, 0, v3, mp3, rw3)
					quarantined[k] = false
				} else {
					quarantined[k] = true
				}
			} else {
				o24Idx[k] = IkMath.O24_IDX_IDENTITY
				quarantined[k] = false
			}
		}
	}
	return faultMask
}

internal fun UnifiedCalibrationSolver.detectAndHandleAccelPolarity(
	proc: PreprocessedStream,
	mode: String = "auto",
): PolarityReport {
	val o24Idx = IntArray(MAX_BODY_SLOTS)
	val quarantined = BooleanArray(MAX_BODY_SLOTS)
	val evaluated = BooleanArray(MAX_BODY_SLOTS)
	val decidedIdentity = BooleanArray(MAX_BODY_SLOTS)
	val faults = ArrayList<AccelPolarityFault>()
	val imuAccelSlots = proc.activeSlots.filter { proc.slotIsImu[it] && proc.slotHasAccel[it] && proc.aFilt[it] != null }
	if (mode == "off") {
		return PolarityReport(o24Idx, faults, quarantined, 0, evaluated)
	}
	val unresolved = imuAccelSlots.toMutableList()
	val v3 = DoubleArray(3)
	val mp3 = DoubleArray(3)
	val rw3 = DoubleArray(3)
	var faultMask = 0
	if (imuAccelSlots.size < 2) {
		faultMask = finalizeUnpeeledSlotsAndSurvivingPriors(
			proc, mode, unresolved, decidedIdentity, o24Idx, quarantined, evaluated, faultMask, v3, mp3, rw3,
		)
		return PolarityReport(o24Idx, faults, quarantined, faultMask, evaluated)
	}

	// Select up to 220 excited frames across IMU-accel slots + HMD
	val exc = jointExcitation(proc, imuAccelSlots)
	val sel = selectExcitedIndices(exc, thresh = 0.35, minCount = 30, maxCount = 220, fallbackTop = 120)
		.filter { i -> proc.hmdOk[i] && imuAccelSlots.all { proc.accelOk[it]!![i] } }.toIntArray()
	val m = sel.size
	if (m < 10) {
		faultMask = finalizeUnpeeledSlotsAndSurvivingPriors(
			proc, mode, unresolved, decidedIdentity, o24Idx, quarantined, evaluated, faultMask, v3, mp3, rw3,
		)
		return PolarityReport(o24Idx, faults, quarantined, faultMask, evaluated)
	}

	val rHmdSel = DoubleArray(m * 9)
	val kHmdSel = DoubleArray(m * 9)
	val aHmdSel = DoubleArray(m * 3)
	sliceHmdKAndA(proc, sel, rHmdSel, kHmdSel, aHmdSel)

	val rSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val kSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val aSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val aPcbSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val rmsA = DoubleArray(MAX_BODY_SLOTS)
	for (k in imuAccelSlots) {
		val rk = DoubleArray(m * 9)
		val kk = DoubleArray(m * 9)
		val ak = DoubleArray(m * 3)
		sliceSlotMatricesAndK(proc, k, sel, rRaw0 = null, outR = rk, outK = kk, outA = ak)
		val apk = DoubleArray(m * 3)
		var sum2 = 0.0
		for (t in 0 until m) {
			val ao = t * 3
			val ax = ak[ao + 0]
			val ay = ak[ao + 1]
			val az = ak[ao + 2]
			sum2 += ax * ax + ay * ay + az * az
			IkMath.mat3MulTransVec(rk, t * 9, ax, ay, az, v3, 0)
			apk[ao + 0] = v3[0]
			apk[ao + 1] = v3[1]
			apk[ao + 2] = v3[2]
		}
		rSel[k] = rk
		kSel[k] = kk
		aSel[k] = ak
		aPcbSel[k] = apk
		rmsA[k] = sqrt(sum2 / m.toDouble())
	}

	val validRefs = imuAccelSlots.toMutableSet()
	val princ180 = intArrayOf(IkMath.O24_IDX_RX180, IkMath.O24_IDX_RY180, IkMath.O24_IDX_RZ180)
	val pfScratch = PairFitScratch()
	val acAll = Array(IkMath.O24_COUNT) { DoubleArray(m * 3) }
	val acNeg = DoubleArray(m * 3)
	val preE = DoubleArray(IkMath.O24_COUNT)
	val preEImp = DoubleArray(IkMath.O24_COUNT)

	class VoteEntry(val ratio: Double, val r2: Double, val vertCorr: Double)
	class SlotCand(val slot: Int, val bestO: Int, val votes: List<VoteEntry>, val strongIdAgree: Int)

	fun scoreSlot(k: Int): SlotCand? {
		decidedIdentity[k] = false
		if (rmsA[k] < 0.16) return null
		val rk = rSel[k]!!
		val apk = aPcbSel[k]!!
		val kk = kSel[k]!!
		val ak = aSel[k]!!
		val priorOp = proc.priorPolarityO24Idx[k]
		val priorQuar = proc.priorPolarityQuarantined[k]
		val hasPriorOp = (priorOp in 1 until IkMath.O24_COUNT) && !priorQuar
		var varK = 0.0
		for (t in 0 until m) {
			val ao = t * 3
			varK += ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2]
		}
		varK = varK / m.toDouble() + 1e-6

		// Precompute transformed candidate world accelerations for all 24 O_24 elements
		for (o in 0 until IkMath.O24_COUNT) {
			val oOff = o * 9
			val dst = acAll[o]
			for (t in 0 until m) {
				val ao = t * 3
				IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, apk[ao], apk[ao + 1], apk[ao + 2], mp3, 0)
				IkMath.mat3MulVec(rk, t * 9, mp3[0], mp3[1], mp3[2], rw3, 0)
				dst[ao + 0] = rw3[0]
				dst[ao + 1] = rw3[1]
				dst[ao + 2] = rw3[2]
			}
		}

		val refAs = ArrayList<DoubleArray>(validRefs.size + 1)
		val refKs = ArrayList<DoubleArray>(validRefs.size + 1)
		refAs.add(aHmdSel)
		refKs.add(kHmdSel)
		for (j in imuAccelSlots) {
			if (j != k && j in validRefs) {
				refAs.add(aSel[j]!!)
				refKs.add(kSel[j]!!)
			}
		}

		val votesByO = HashMap<Int, ArrayList<VoteEntry>>()
		var strongIdAgree = 0
		var maxStrongIdR2 = 0.0
		var affIdAgree = 0
		var maxAffIdR2 = 0.0
		var totalFaultVotes = 0
		var refEvalCount = 0
		for (ri in refAs.indices) {
			checkCalculation()
			val ar = refAs[ri]
			val kr = refKs[ri]
			var varR = 0.0
			for (t in 0 until m) {
				val ao = t * 3
				varR += ar[ao] * ar[ao] + ar[ao + 1] * ar[ao + 1] + ar[ao + 2] * ar[ao + 2]
			}
			varR = varR / m.toDouble() + 1e-6
			if (sqrt(varR) < 0.16) continue
			refEvalCount++

			val eI = pairAccelFitFast(ak, kk, ar, kr, m, nYaw = 12, ridge = 0.05, uCap = 0.45, sc = pfScratch).err

			// Fast 2D yaw pre-screen over all 24 proper O_24 rotations and their 24 improper reflections (-M)
			for (o in 0 until IkMath.O24_COUNT) {
				val ac = acAll[o]
				var cSum = 0.0
				var sSum = 0.0
				for (t in 0 until m) {
					val ao = t * 3
					cSum += ac[ao + 0] * ar[ao + 0] + ac[ao + 2] * ar[ao + 2]
					sSum += ac[ao + 0] * ar[ao + 2] - ac[ao + 2] * ar[ao + 0]
				}
				val psiPre = atan2(sSum, cSum)
				val cp = cos(psiPre)
				val sp = sin(psiPre)
				var sePos = 0.0
				var seNeg = 0.0
				for (t in 0 until m) {
					val ao = t * 3
					val dx = ac[ao + 0] - (cp * ar[ao + 0] + sp * ar[ao + 2])
					val dy = ac[ao + 1] - ar[ao + 1]
					val dyImp = -ac[ao + 1] - ar[ao + 1]
					val dz = ac[ao + 2] - (-sp * ar[ao + 0] + cp * ar[ao + 2])
					val xz2 = dx * dx + dz * dz
					sePos += xz2 + dy * dy
					seNeg += xz2 + dyImp * dyImp
				}
				preE[o] = sePos / m.toDouble()
				preEImp[o] = seNeg / m.toDouble()
			}

			val order = (0 until IkMath.O24_COUNT).sortedBy { preE[it] }
			val topCands = LinkedHashSet<Int>(13)
			for (j in 0 until min(8, order.size)) topCands.add(order[j])
			for (p in princ180) topCands.add(p)
			if (hasPriorOp) topCands.add(priorOp)

			var bestO = IkMath.O24_IDX_IDENTITY
			var bestE = eI
			var ePrior = 1e30
			for (o in topCands) {
				if (o == IkMath.O24_IDX_IDENTITY) continue
				val eO = pairAccelFitFast(acAll[o], kk, ar, kr, m, nYaw = 12, ridge = 0.05, uCap = 0.45, sc = pfScratch).err
				if (hasPriorOp && o == priorOp) ePrior = eO
				if (eO < bestE) {
					bestE = eO
					bestO = o
				}
			}

			// Evaluate top improper reflection candidates (-M, det = -1) strictly for quarantine guard
			val impOrder = (0 until IkMath.O24_COUNT).sortedBy { preEImp[it] }
			val impCands = LinkedHashSet<Int>(8)
			for (j in 0 until min(4, impOrder.size)) impCands.add(impOrder[j])
			impCands.add(IkMath.O24_IDX_IDENTITY)
			for (p in princ180) impCands.add(p)
			var bestImpO = IkMath.O24_IDX_IDENTITY
			var bestImpE = Double.POSITIVE_INFINITY
			for (o in impCands) {
				val src = acAll[o]
				for (idx in 0 until m * 3) acNeg[idx] = -src[idx]
				val eImp = pairAccelFitFast(acNeg, kk, ar, kr, m, nYaw = 12, ridge = 0.05, uCap = 0.45, sc = pfScratch).err
				if (eImp < bestImpE) {
					bestImpE = eImp
					bestImpO = o
				}
			}

			val ratio = bestE / (eI + 1e-12)
			val r2B = 1.0 - bestE / varR
			val r2Imp = 1.0 - bestImpE / varR
			val ratioImp = bestImpE / (eI + 1e-12)
			val r2IBoth = 1.0 - eI / min(varK, varR)

			// Vertical correlation for best proper O_24 and best improper -M
			var numP = 0.0
			var d1P = 0.0
			var d2R = 0.0
			var numImp = 0.0
			var d1Imp = 0.0
			val acBest = acAll[bestO]
			val acImpSrc = acAll[bestImpO]
			for (t in 0 until m) {
				val ayP = acBest[t * 3 + 1]
				val ayImp = -acImpSrc[t * 3 + 1]
				val ayR = ar[t * 3 + 1]
				numP += ayP * ayR
				d1P += ayP * ayP
				numImp += ayImp * ayR
				d1Imp += ayImp * ayImp
				d2R += ayR * ayR
			}
			val vcProper = if (d1P > 1e-12 && d2R > 1e-12) numP / sqrt(d1P * d2R) else 0.0
			val vcImp = if (d1Imp > 1e-12 && d2R > 1e-12) numImp / sqrt(d1Imp * d2R) else 0.0
			val impBeatsProper = r2Imp >= 0.35 &&
				ratioImp < 0.55 &&
				bestImpE < bestE &&
				(
					(r2Imp > r2B + 0.10 && (r2Imp >= 0.70 || vcImp > 0.0)) ||
						(bestImpE < 0.50 * bestE && vcImp > 0.35) ||
						(vcProper < -0.25 && vcImp > 0.35)
					)

			if (impBeatsProper) {
				votesByO.getOrPut(-(bestImpO + 1)) { ArrayList() }.add(VoteEntry(ratioImp, r2Imp, vcImp))
				totalFaultVotes++
			} else if (bestO != IkMath.O24_IDX_IDENTITY && ratio < 0.55 && r2B > 0.25) {
				votesByO.getOrPut(bestO) { ArrayList() }.add(VoteEntry(ratio, r2B, vcProper))
				totalFaultVotes++
			} else if (r2IBoth > 0.65 && ratio >= 0.80) {
				strongIdAgree++
				if (r2IBoth > maxStrongIdR2) maxStrongIdR2 = r2IBoth
				if (ratioImp >= 0.80) {
					var priorBeaten = true
					if (hasPriorOp && !(eI < 0.55 * ePrior)) priorBeaten = false
					if (priorQuar && !(eI < 0.70 * bestImpE)) priorBeaten = false
					if (priorBeaten) {
						affIdAgree++
						if (r2IBoth > maxAffIdR2) maxAffIdR2 = r2IBoth
					}
				}
			}
		}

		decidedIdentity[k] = (affIdAgree >= 2 && affIdAgree > totalFaultVotes) ||
			(refEvalCount == 1 && affIdAgree == 1 && totalFaultVotes == 0 && maxAffIdR2 >= 0.75)

		if (votesByO.isEmpty()) return null
		var topCandR2 = Double.NEGATIVE_INFINITY
		for (list in votesByO.values) {
			for (v in list) {
				if (v.r2 > topCandR2) topCandR2 = v.r2
			}
		}
		val anchorR2 = max(topCandR2, maxStrongIdR2)
		val minKeepR2 = if (anchorR2 >= 0.80) anchorR2 - 0.15 else Double.NEGATIVE_INFINITY
		var bestO = IkMath.O24_IDX_IDENTITY
		var bestList: List<VoteEntry> = emptyList()
		var bestMeanRat = 1e9
		for ((o, list) in votesByO) {
			val candMaxR2 = list.maxOf { it.r2 }
			if (candMaxR2 < minKeepR2) continue
			val meanRat = list.sumOf { it.ratio } / list.size.toDouble()
			if (list.size > bestList.size || (list.size == bestList.size && meanRat < bestMeanRat)) {
				bestO = o
				bestList = list
				bestMeanRat = meanRat
			}
		}
		if (bestList.isEmpty()) return null
		return SlotCand(k, bestO, bestList, strongIdAgree)
	}

	// Iterative sparse peeling: peel single strongest consensus fault per round
	for (round in 0 until imuAccelSlots.size) {
		val cands = ArrayList<SlotCand>()
		for (k in unresolved) {
			val sc = scoreSlot(k)
			if (sc != null) cands.add(sc)
		}
		if (cands.isEmpty()) break

		// Priority 1: multi-voter consensus
		val multi = cands.filter { it.votes.size >= 2 && it.votes.size > it.strongIdAgree }
		val chosen: SlotCand? = if (multi.isNotEmpty()) {
			multi.maxWithOrNull(
				compareBy<SlotCand> { it.votes.size - it.strongIdAgree }
					.thenBy { it.votes.size }
					.thenBy { -(it.votes.sumOf { v -> v.ratio } / it.votes.size.toDouble()) },
			)
		} else {
			// Priority 2: leaf-only fallback only after all multi-vote outliers are peeled
			val leaf = cands.filter {
				it.votes.size == 1 && it.strongIdAgree == 0 && it.votes[0].ratio < 0.32 && it.votes[0].r2 > 0.55
			}
			leaf.maxWithOrNull(compareBy<SlotCand> { -it.votes[0].ratio }.thenBy { it.votes[0].r2 })
		}
		if (chosen == null) break

		val k = chosen.slot
		val bestO = chosen.bestO
		val maxR2 = chosen.votes.maxOf { it.r2 }
		val meanVert = chosen.votes.sumOf { it.vertCorr } / chosen.votes.size.toDouble()
		val isImproper = bestO < 0
		o24Idx[k] = if (isImproper) IkMath.O24_IDX_IDENTITY else bestO
		faultMask = faultMask or (1 shl k)
		evaluated[k] = true
		faults.add(
			AccelPolarityFault(
				slot = k,
				o24Index = if (isImproper) IkMath.O24_IDX_IDENTITY else bestO,
				label = if (isImproper) "IMPROPER_REFLECTION" else IkMath.OCTAHEDRAL_O24_LABELS[bestO],
				votes = chosen.votes.size,
				r2 = maxR2,
				vertCorr = meanVert,
			),
		)
		unresolved.remove(k)

		if (!isImproper && mode == "auto" && maxR2 >= 0.42) {
			// Auto-correct full stream in-place and update aSel/aPcbSel for subsequent peeling rounds
			applyO24ToSlotStreamInPlace(proc, k, bestO, aSel[k], aPcbSel[k], rSel[k], sel, m, v3, mp3, rw3)
		} else {
			validRefs.remove(k)
			quarantined[k] = true
		}
	}

	faultMask = finalizeUnpeeledSlotsAndSurvivingPriors(
		proc, mode, unresolved, decidedIdentity, o24Idx, quarantined, evaluated, faultMask, v3, mp3, rw3,
	)
	return PolarityReport(o24Idx, faults, quarantined, faultMask, evaluated)
}

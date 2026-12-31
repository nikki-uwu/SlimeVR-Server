package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.GRID_HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Full-3D Block-25 BCLS inertial arm, shoulder-width, upper-arm-length, and
 * matched-filter S-curve evidence estimator for FTS (`shoulder_inertia.py` v4.1).
 *
 * Honors SHARK's Two-Band Law:
 * 1. Per-arm UA <-> CTRL elbow grip & yaw on `arm_1_5hz` (strictly independent per side).
 * 2. Optional bilateral CHEST <-> UA shoulder width on `body_3_5hz` (all 3 axes X, Y, Z,
 *    elev < 40 deg) with continuous roll-dominant bend tapering and joint 13x13 radial
 *    flare (`c_cf * (+/- wy^2 * chest_x)`) solve.
 * 3. Optional matched-filter full-3D bilateral S-curve BCLS (`1 - cos(elev_ch)`).
 * 4. Optional pure IMU-IMU upper-arm length `l_ua = ||u_ua_sh - u_ua_el||`.
 *
 * Memory design (`-Xmx128M`):
 * - Uses existing `armBand` directly for step 1.
 * - Builds a temporary 5-sensor `body_3_5hz` band copy only when bilateral width is requested
 *   and releases it unconditionally in `finally`.
 * - Compact `FloatArray` buffers per scalar component (`<= 317 KiB` @ 79,200 frames).
 */
internal object CalibV34ShoulderInertia {

	private const val RAD_TO_DEG = 180.0 / PI
	private const val DEG_TO_RAD = PI / 180.0
	private const val G_NORM_MIN_M = 0.18
	private const val G_NORM_MAX_M = 0.50
	private const val WIDTH_MIN_M = 0.20
	private const val WIDTH_MAX_M = 0.52
	private const val L_UA_MIN_M = 0.18
	private const val L_UA_MAX_M = 0.42
	private const val BCLS_SNR_MIN = 2.5
	private const val BCLS_EIG_FLOOR_FRAC = 0.25
	private const val BCLS_G6_FLOOR_FRAC = 0.10
	private const val DEFAULT_LOW_ELEV_DEG = 40.0
	private const val ROLL_EPS_DPS2 = 1.0
	private const val ROLL_MID_HZ = 1.5
	private val ROLL_ALPHA_EPS_DPS2 = (2.0 * PI * ROLL_MID_HZ) * (2.0 * PI * ROLL_MID_HZ) * ROLL_EPS_DPS2
	private const val CF_GBB_MIN = 1e-3
	private const val SCURVE_OBS_MIN_N60 = 25
	private const val SCURVE_OBS_MIN_E_ACC = 0.08
	private const val BODY_FC_HZ = 3.5
	private const val SOS_CHUNK = 2048
	private const val SOS_GUARD = 300
	private const val SOS_TILE = SOS_CHUNK + 2 * SOS_GUARD

	private val SOS_BODY_3_5HZ: DoubleArray = CalibV34Precond.buildSos(
		isButter = false,
		fcHz = BODY_FC_HZ,
		fsHz = GRID_HZ,
	)

	internal val SCURVE_NAMES: Array<String> = arrayOf("c_up_abd", "c_in_abd", "c_bk_abd", "c_up_flx")

	internal class ElbowObs(
		val grip: DoubleArray,
		val gripStd: Double,
		val phiRad: Double,
		val yawStd: Double,
		val uUa: DoubleArray,
		val covU9: DoubleArray,
		val snrU: Double,
		val snrV: Double,
		val rms: Double,
		val driftSpreadDeg: Double,
	)

	internal class BilateralWidthObs(
		val widthM: Double,
		val widthStdM: Double,
		val rawStdM: Double,
		val dvNormM: Double,
		val support: Double,
		val supportL: Double,
		val supportR: Double,
		val source3d: String,
		val usedLt40: Boolean,
		val cfJoint13: Boolean,
		val cCfCm: Double,
		val cCfStdCm: Double,
		val corrWCcf: Double,
		val cond13Scaled: Double,
		val nFramesLt40L: Int,
		val nFramesLt40R: Int,
		val nEffLt40L: Double,
		val nEffLt40R: Double,
		val vL: DoubleArray,
		val vR: DoubleArray,
	)

	internal class ScurveObs(
		val available: Boolean,
		val abdActive: Boolean,
		val flxActive: Boolean,
		val scActiveIdx: IntArray,
		val cHatM: DoubleArray,
		val cStdM: DoubleArray,
		val covSc16: DoubleArray,
		val wShM: Double,
		val wShStdM: Double,
		val corrS: Double,
		val dtS: Double,
		val usedCf: Boolean,
		val source3d: String,
	)

	internal class FullEvidence(
		val left: ElbowObs?,
		val right: ElbowObs?,
		val bilateralWidth: BilateralWidthObs?,
		val scurveObs: ScurveObs?,
		val lUaObsL: CalibV34ShoulderLuaObs?,
		val lUaObsR: CalibV34ShoulderLuaObs?,
	) {
		fun bySide(side: Int): ElbowObs? = if (side == 0) left else right
		fun lUaBySide(side: Int): CalibV34ShoulderLuaObs? = if (side == 0) lUaObsL else lUaObsR

		fun toSummary(): CalibV34ShoulderEvidence {
			val bwSummary = bilateralWidth?.let {
				CalibV34ShoulderWidthObs(
					widthM = it.widthM,
					sigmaM = it.widthStdM,
					snr = 0.0,
					nBlocks = 0,
					source = it.source3d,
				)
			}
			val scValid = scurveObs != null && scurveObs.available && scurveObs.scActiveIdx.isNotEmpty()
			val scParams = if (scValid) scurveObs!!.cHatM.copyOf() else null
			val scCov = if (scValid) scurveObs!!.covSc16.copyOf() else null
			val avail = left != null ||
				right != null ||
				bilateralWidth != null ||
				scurveObs != null ||
				lUaObsL != null ||
				lUaObsR != null
			return CalibV34ShoulderEvidence(
				available = avail,
				bilateralWidth = bwSummary,
				lUaObsL = lUaObsL,
				lUaObsR = lUaObsR,
				scurveObsValid = scValid,
				scurveParams = scParams,
				scurveCovFlat = scCov,
			)
		}
	}

	private class StreamEntry(
		val ax: FloatArray,
		val ay: FloatArray,
		val az: FloatArray,
		val k: Array<FloatArray>,
		val flags: ByteArray,
		val valid: BooleanArray,
		val sig9: DoubleArray?,
	)

	private class PairFit(
		val u: DoubleArray,
		val v: DoubleArray,
		val cov49: DoubleArray,
		val yawGlobal: Double,
		val yawsB: DoubleArray,
		val dt: Double,
		val t0: Double,
		val span: Double,
		val driftSpreadRad: Double,
		val snrA: Double,
		val snrB: Double,
		val rms: Double,
		val nEff: Double,
	) {
		fun blockOf(frameIdx: Int): Int {
			val nBlk = yawsB.size
			if (nBlk <= 1) return 0
			val ti = frameIdx * dt
			return (((ti - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
		}

		fun yawAt(frameIdx: Int): Double = yawsB[blockOf(frameIdx)]
	}

	private class Cf13Result(
		val uL: DoubleArray,
		val vL: DoubleArray,
		val uR: DoubleArray,
		val vR: DoubleArray,
		val cCfM: Double,
		val cCfStdM: Double,
		val varWM2: Double,
		val covUL9: DoubleArray,
		val covUR9: DoubleArray,
		val corrWCcf: Double,
		val condScaled: Double,
		val rms: Double,
	)

	/**
	 * Two-stack sliding-window sum accumulator for Bartlett moving-block covariance.
	 * Avoids allocating full-run score or prefix-sum arrays and eliminates
	 * catastrophic subtraction cancellation.
	 */
	private class MovingBlockCovState(
		private val dim: Int,
		cap: Int,
		private val invG: DoubleArray,
	) {
		private val backVals = Array(dim) { DoubleArray(cap) }
		private val frontSums = Array(dim) { DoubleArray(cap) }
		private val backSums = DoubleArray(dim)
		private val diff = DoubleArray(dim)
		private val resp = DoubleArray(dim)
		private val covResp = DoubleArray(dim * dim)
		private var backLen = 0
		private var frontLen = 0

		fun push(vals: DoubleArray) {
			for (p in 0 until dim) {
				val v = vals[p]
				backVals[p][backLen] = v
				backSums[p] += v
			}
			backLen++
		}

		fun pop() {
			if (frontLen == 0) {
				var f = 0
				for (b in backLen - 1 downTo 0) {
					if (f == 0) {
						for (p in 0 until dim) frontSums[p][0] = backVals[p][b]
					} else {
						for (p in 0 until dim) frontSums[p][f] = frontSums[p][f - 1] + backVals[p][b]
					}
					f++
				}
				frontLen = backLen
				backLen = 0
				backSums.fill(0.0)
			}
			frontLen--
		}

		fun accumulate() {
			if (frontLen > 0) {
				val top = frontLen - 1
				for (p in 0 until dim) diff[p] = frontSums[p][top] + backSums[p]
			} else {
				for (p in 0 until dim) diff[p] = backSums[p]
			}
			for (p in 0 until dim) {
				var s = 0.0
				for (q in 0 until dim) s += diff[q] * invG[q * dim + p]
				resp[p] = s
			}
			for (p in 0 until dim) {
				val rp = resp[p]
				for (q in p until dim) covResp[p * dim + q] += rp * resp[q]
			}
		}

		fun finish(invSz: Double, nuggetScale: Double): DoubleArray? {
			val cov = DoubleArray(dim * dim)
			for (p in 0 until dim) {
				for (q in p until dim) {
					val v = covResp[p * dim + q] * invSz + invG[p * dim + q] * nuggetScale
					if (!v.isFinite()) return null
					cov[p * dim + q] = v
					cov[q * dim + p] = v
				}
			}
			return cov
		}
	}

	/**
	 * Fixed-size overlap-save tile cache for filtering the 12 S-curve basis channels
	 * on `body_3_5hz` without full-run `n`-length arrays.
	 */
	private class ScurveTileState(
		private val n: Int,
		private val dt: Double,
		private val wantPad: Int,
		private val sCh: StreamEntry,
		private val sUa: StreamEntry,
		private val chPs: CalibV34PrecondSensor,
		private val uaPs: CalibV34PrecondSensor,
		private val lateral: DoubleArray,
		private val upChLocal: DoubleArray,
		private val fwdChLocal: DoubleArray,
		private val uUaLoc: DoubleArray,
		private val sgn: Double,
		private val idxLt: IntArray,
		private val fit: PairFit,
		private val blkUw: DoubleArray,
	) {
		private val invDt2 = 1.0 / (dt * dt)
		private val fb = Array(12) { DoubleArray(SOS_TILE) }
		private val leftPad = DoubleArray(wantPad)
		private val rightPad = DoubleArray(wantPad)
		private val cxW = DoubleArray(3)
		private val cyW = DoubleArray(3)
		private val czW = DoubleArray(3)
		private val uW = DoubleArray(3)
		private var runStart = 0
		private var runEnd = 0
		private var runLen = 0
		private var outStart = 0
		private var outEnd = 0
		private var winStart = 0
		private var winEnd = 0
		private var curNeedAbd = false
		private var curNeedAbdUpOnly = false
		private var curNeedFlx = false
		private var scanLtPtr = 0

		fun reset() {
			runStart = 0
			runEnd = 0
			runLen = 0
			outStart = 0
			outEnd = 0
			winStart = 0
			winEnd = 0
			scanLtPtr = 0
		}

		fun ensureTile(t: Int, needAbd: Boolean, needAbdUpOnly: Boolean, needFlx: Boolean) {
			if (t in outStart until outEnd &&
				needAbd == curNeedAbd &&
				needAbdUpOnly == curNeedAbdUpOnly &&
				needFlx == curNeedFlx
			) {
				return
			}
			if (t < runStart || t >= runEnd) {
				var rs = t
				while (rs > runEnd && isCokPairAt(sCh, sUa, chPs, uaPs, rs - 1)) rs--
				var re = t + 1
				while (re < n && isCokPairAt(sCh, sUa, chPs, uaPs, re)) re++
				runStart = rs
				runEnd = re
				runLen = re - rs
			}
			val kTile = (t - runStart) / SOS_CHUNK
			outStart = runStart + kTile * SOS_CHUNK
			outEnd = min(runEnd, outStart + SOS_CHUNK)
			winStart = max(runStart, outStart - SOS_GUARD)
			winEnd = min(runEnd, outEnd + SOS_GUARD)
			val winLen = winEnd - winStart
			curNeedAbd = needAbd
			curNeedAbdUpOnly = needAbdUpOnly
			curNeedFlx = needFlx

			var ltPtr = if (winStart >= idxLt[scanLtPtr]) scanLtPtr else 0
			for (k in 0 until winLen) {
				val tk = winStart + k
				while (ltPtr + 1 < idxLt.size && idxLt[ltPtr + 1] < tk) ltPtr++
				val yaw = interpYawBlock(tk, idxLt, fit, blkUw, ltPtr)
				quatMat3MulVec(chPs, tk, lateral, cxW)
				quatMat3MulVec(chPs, tk, upChLocal, cyW)
				quatMat3MulVec(chPs, tk, fwdChLocal, czW)
				quatMat3MulVec(uaPs, tk, uUaLoc, uW)
				val cy = cos(yaw)
				val sy = sin(yaw)
				val dDn0 = -(cy * uW[0] + sy * uW[2])
				val dDn1 = -uW[1]
				val dDn2 = -(-sy * uW[0] + cy * uW[2])
				val dLat = sgn * (dDn0 * cxW[0] + dDn1 * cxW[1] + dDn2 * cxW[2])
				val dUp = dDn0 * cyW[0] + dDn1 * cyW[1] + dDn2 * cyW[2]
				val dBk = dDn0 * czW[0] + dDn1 * czW[1] + dDn2 * czW[2]
				val elevRad = acos((-dUp).coerceIn(-1.0, 1.0))
				val sEl = (1.0 - cos(elevRad)).coerceIn(0.0, 2.0)
				val h2 = max(dLat * dLat + dBk * dBk, 1e-6)
				if (needAbd || needAbdUpOnly) {
					val fAbd = if (dLat > 0.0) (dLat * dLat) / h2 else 0.0
					val fa = sEl * fAbd
					for (c in 0..2) {
						val v0 = fa * cyW[c]
						fb[c][k] = if (v0.isFinite()) v0 else 0.0
					}
					if (needAbd) {
						for (c in 0..2) {
							val v1 = -sgn * fa * cxW[c]
							val v2 = fa * czW[c]
							fb[3 + c][k] = if (v1.isFinite()) v1 else 0.0
							fb[6 + c][k] = if (v2.isFinite()) v2 else 0.0
						}
					}
				}
				if (needFlx) {
					val fFlx = if (dBk < 0.0) (dBk * dBk) / h2 else 0.0
					val ff = sEl * fFlx
					for (c in 0..2) {
						val v3 = ff * cyW[c]
						fb[9 + c][k] = if (v3.isFinite()) v3 else 0.0
					}
				}
			}
			scanLtPtr = ltPtr

			if (runLen >= 12) {
				val padlen = min(winLen - 1, wantPad)
				for (ch in 0 until 12) {
					val active = when {
						ch < 3 -> needAbd || needAbdUpOnly
						ch < 9 -> needAbd
						else -> needFlx
					}
					if (active) {
						sosFiltFiltInPlace(fb[ch], winLen, SOS_BODY_3_5HZ, padlen, leftPad, rightPad)
						sosFiltFiltInPlace(fb[ch], winLen, SOS_BODY_3_5HZ, padlen, leftPad, rightPad)
					}
				}
			}
		}

		fun d2At(ch: Int, t: Int): Double {
			if (runLen < 3) return 0.0
			val arr = fb[ch]
			val idx = t - winStart
			return when {
				t == runStart -> (arr[idx + 2] - 2.0 * arr[idx + 1] + arr[idx]) * invDt2
				t == runEnd - 1 -> (arr[idx] - 2.0 * arr[idx - 1] + arr[idx - 2]) * invDt2
				else -> (arr[idx + 1] - 2.0 * arr[idx] + arr[idx - 1]) * invDt2
			}
		}
	}

	fun observe(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy?,
		segmentMask: CalibV34SegmentMask?,
		correlationS: Double = 0.30,
		includeBilateralWidth: Boolean = false,
		blockS: Double = 25.0,
		lowElevDeg: Double = DEFAULT_LOW_ELEV_DEG,
		supportOnAllValid: Boolean = true,
		sigmaFloorM: Double = 0.015,
		ctrlFaultKeepL: BooleanArray? = null,
		ctrlFaultKeepR: BooleanArray? = null,
		maskArmR10InBilat: Boolean = false,
	): FullEvidence? {
		if (armBand == null) return null
		val n = precond.nGrid
		val dt = if (balance.dtS > 1e-6 && balance.dtS.isFinite()) balance.dtS else DT_GRID
		val armMasks = balance.bandMasks[CalibV34Contracts.BAND_ARM_1_5HZ]
		val bodyMasks = balance.bandMasks[BAND_BODY_3_5HZ]
		val geomMasks = balance.bandMasks[BAND_GEOM]

		fun isImuUsable(imuSlot: Int, sensorIdx: Int, band: CalibV34BandCopy): Boolean {
			if (band.sensors[sensorIdx] == null || precond.sensors[sensorIdx] == null) return false
			if (polarity.quarantined[imuSlot]) return false
			if (precond.sensors[sensorIdx]?.hasAcceleration != true) return false
			return true
		}

		fun buildStream(
			band: CalibV34BandCopy,
			bandMasks: Array<ByteArray?>,
			sensorIdx: Int,
			segKey: String,
		): StreamEntry? {
			val bs = band.sensors[sensorIdx] ?: return null
			val k = bs.k ?: return null
			val bm = bandMasks[sensorIdx] ?: return null
			val sm = segmentMask?.get(segKey)
			val valid = BooleanArray(n)
			for (i in 0 until n) {
				var ok = (bm[i].toInt() and FLAG_DERIV_OBS) != 0
				if (ok && sm != null && sm.size == n) ok = sm[i]
				if (ok) {
					ok = bs.ax[i].isFinite() && bs.ay[i].isFinite() && bs.az[i].isFinite()
					if (ok) {
						for (c in 0 until 9) {
							if (!k[c][i].isFinite()) {
								ok = false
								break
							}
						}
					}
				}
				valid[i] = ok
			}
			val ps = precond.sensors[sensorIdx]
			val sig9 = estimateQuietSigmaK(k, bs.ax, bs.ay, bs.az, valid, ps, dt)
			return StreamEntry(bs.ax, bs.ay, bs.az, k, bs.flags, valid, sig9)
		}

		val segNames = arrayOf("L_UA", "R_UA")
		val ctrlNames = arrayOf("L_CTRL", "R_CTRL")
		val uaImuSlots = intArrayOf(IMU_L_UA, IMU_R_UA)
		val uaSensorSlots = intArrayOf(S_L_UA, S_R_UA)
		val ctrlSensorSlots = intArrayOf(S_L_CTRL, S_R_CTRL)
		val armSegNames = arrayOf("ARM_L", "ARM_R")
		val ctrlFaults = arrayOf(ctrlFaultKeepL, ctrlFaultKeepR)

		val elbowObs = arrayOfNulls<ElbowObs>(2)

		// 1. Per-arm UA <-> CTRL elbow grip & yaw on arm_1_5hz (independent per side).
		for (side in 0..1) {
			val uaS = uaSensorSlots[side]
			val ctS = ctrlSensorSlots[side]
			if (!isImuUsable(uaImuSlots[side], uaS, armBand) || armBand.sensors[ctS] == null) continue
			val sUa = buildStream(armBand, armMasks, uaS, segNames[side]) ?: continue
			val sCt = buildStream(armBand, armMasks, ctS, ctrlNames[side]) ?: continue
			val smA = segmentMask?.get(armSegNames[side])
			val cfM = ctrlFaults[side]
			val keepIdx = collectValidIdx(n, sUa.valid, sCt.valid, smA, cfM)
			if (keepIdx.size * dt < 7.0 * correlationS) continue
			val fit = solveSharedUvBlockYawBcls(
				sUa,
				sCt,
				keepIdx,
				dt,
				blockS,
				correlationS,
				weights = null,
			) ?: continue
			val grip = fit.v.copyOf()
			val gNorm = sqrt(grip[0] * grip[0] + grip[1] * grip[1] + grip[2] * grip[2])
			val gripVar = fit.cov49[3 * 7 + 3] + fit.cov49[4 * 7 + 4] + fit.cov49[5 * 7 + 5]
			val yawVar = fit.cov49[6 * 7 + 6]
			if (gNorm in G_NORM_MIN_M..G_NORM_MAX_M &&
				gripVar.isFinite() &&
				gripVar > 1e-12 &&
				yawVar.isFinite() &&
				yawVar > 1e-12
			) {
				val gripStd = sqrt(gripVar)
				val yawStd = hypot(sqrt(yawVar), fit.driftSpreadRad)
				if (gripStd.isFinite() && gripStd > 1e-6 && yawStd.isFinite() && yawStd > 1e-6) {
					val covU9 = DoubleArray(9)
					for (r in 0..2) {
						for (c in 0..2) covU9[r * 3 + c] = fit.cov49[r * 7 + c]
					}
					elbowObs[side] = ElbowObs(
						grip = grip,
						gripStd = gripStd,
						phiRad = fit.yawGlobal,
						yawStd = yawStd,
						uUa = fit.u.copyOf(),
						covU9 = covU9,
						snrU = fit.snrA,
						snrV = fit.snrB,
						rms = fit.rms,
						driftSpreadDeg = fit.driftSpreadRad * RAD_TO_DEG,
					)
				}
			}
		}

		// 2. Optional bilateral CHEST <-> UA shoulder width + S-curve + pure IMU-IMU l_ua on body_3_5hz.
		var bilatWidth: BilateralWidthObs? = null
		var scurveObs: ScurveObs? = null
		val lUaObs = arrayOfNulls<CalibV34ShoulderLuaObs>(2)
		val chestActive = r8.activeImus.contains(IMU_CHEST)

		if (includeBilateralWidth &&
			chestActive &&
			precond.sensors[S_CHEST]?.hasAcceleration == true &&
			!polarity.quarantined[IMU_CHEST] &&
			precond.sensors[S_L_UA]?.hasAcceleration == true &&
			!polarity.quarantined[IMU_L_UA] &&
			precond.sensors[S_R_UA]?.hasAcceleration == true &&
			!polarity.quarantined[IMU_R_UA]
		) {
			val bilatMask = (1 shl S_CHEST) or (1 shl S_L_UA) or (1 shl S_R_UA) or
				(1 shl S_L_CTRL) or (1 shl S_R_CTRL)
			var bodyBand: CalibV34BandCopy? = null
			try {
				bodyBand = CalibV34Precond.buildBandCopy(
					precond = precond,
					band = BAND_BODY_3_5HZ,
					sensorMask = bilatMask,
					includeQuat = false,
					includeK = true,
					includeOmega = false,
				)
				val res = runBilateralAndLua(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					r8 = r8,
					bodyBand = bodyBand,
					bodyMasks = bodyMasks,
					geomMasks = geomMasks,
					segmentMask = segmentMask,
					elbowObs = elbowObs,
					dt = dt,
					correlationS = correlationS,
					blockS = blockS,
					lowElevDeg = lowElevDeg,
					supportOnAllValid = supportOnAllValid,
					sigmaFloorM = sigmaFloorM,
					ctrlFaultKeepL = ctrlFaultKeepL,
					ctrlFaultKeepR = ctrlFaultKeepR,
					maskArmR10InBilat = maskArmR10InBilat,
					buildStream = ::buildStream,
				)
				bilatWidth = res.first
				scurveObs = res.second
				lUaObs[0] = res.third[0]
				lUaObs[1] = res.third[1]
			} finally {
				bodyBand?.release()
			}
		}

		if (elbowObs[0] == null &&
			elbowObs[1] == null &&
			bilatWidth == null &&
			scurveObs == null &&
			lUaObs[0] == null &&
			lUaObs[1] == null
		) {
			return null
		}
		return FullEvidence(
			left = elbowObs[0],
			right = elbowObs[1],
			bilateralWidth = bilatWidth,
			scurveObs = scurveObs,
			lUaObsL = lUaObs[0],
			lUaObsR = lUaObs[1],
		)
	}

	private fun runBilateralAndLua(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		bodyBand: CalibV34BandCopy,
		bodyMasks: Array<ByteArray?>,
		geomMasks: Array<ByteArray?>,
		segmentMask: CalibV34SegmentMask?,
		elbowObs: Array<ElbowObs?>,
		dt: Double,
		correlationS: Double,
		blockS: Double,
		lowElevDeg: Double,
		supportOnAllValid: Boolean,
		sigmaFloorM: Double,
		ctrlFaultKeepL: BooleanArray?,
		ctrlFaultKeepR: BooleanArray?,
		maskArmR10InBilat: Boolean,
		buildStream: (CalibV34BandCopy, Array<ByteArray?>, Int, String) -> StreamEntry?,
	): Triple<BilateralWidthObs?, ScurveObs?, Array<CalibV34ShoulderLuaObs?>> {
		val n = precond.nGrid
		val lUaObs = arrayOfNulls<CalibV34ShoulderLuaObs>(2)
		val sCh = buildStream(bodyBand, bodyMasks, S_CHEST, "CHEST")
			?: return Triple(null, null, lUaObs)
		val chPs = precond.sensors[S_CHEST]
			?: return Triple(null, null, lUaObs)

		val psi = r8.psiBody0Rad + r8.dyRad[IMU_CHEST] - r8.phiRad[IMU_CHEST]
		val rStandCh = r8.rStand[IMU_CHEST]
		val latW = doubleArrayOf(cos(psi), 0.0, -sin(psi))
		val lateral = DoubleArray(3)
		val upChLocal = DoubleArray(3)
		for (j in 0..2) {
			lateral[j] = latW[0] * rStandCh[j] + latW[2] * rStandCh[6 + j]
			upChLocal[j] = rStandCh[3 + j]
		}
		val fwdChLocal = doubleArrayOf(
			lateral[1] * upChLocal[2] - lateral[2] * upChLocal[1],
			lateral[2] * upChLocal[0] - lateral[0] * upChLocal[2],
			lateral[0] * upChLocal[1] - lateral[1] * upChLocal[0],
		)
		val fn = max(vecNorm3(fwdChLocal), 1e-12)
		fwdChLocal[0] /= fn
		fwdChLocal[1] /= fn
		fwdChLocal[2] /= fn

		// Filter unprojected CHEST R_lin on body_3_5hz via overlap-save tiles matching r3_filter_bank.
		val wCont = FloatArray(n)
		val wyRpsCh = FloatArray(n)
		val chestXX = FloatArray(n)
		val chestXY = FloatArray(n)
		val chestXZ = FloatArray(n)
		computeChestRollWeightsAndWyTiled(
			chPs, sCh.flags, lateral, upChLocal, fwdChLocal, dt, n,
			chestXX, chestXY, chestXZ, wyRpsCh, wCont,
		)

		val i0 = regimes.standAnchorIdx
		val chObsMask = geomMasks[S_CHEST]
		val elevLim = if (lowElevDeg > 0.0) lowElevDeg else DEFAULT_LOW_ELEV_DEG
		val uaImuSlots = intArrayOf(IMU_L_UA, IMU_R_UA)
		val uaSensorSlots = intArrayOf(S_L_UA, S_R_UA)
		val ctrlSensorSlots = intArrayOf(S_L_CTRL, S_R_CTRL)
		val segNames = arrayOf("L_UA", "R_UA")
		val ctrlNames = arrayOf("L_CTRL", "R_CTRL")
		val armSegNames = arrayOf("ARM_L", "ARM_R")
		val ctrlFaults = arrayOf(ctrlFaultKeepL, ctrlFaultKeepR)

		val uaStreams = arrayOfNulls<StreamEntry>(2)
		val shFits = arrayOfNulls<PairFit>(2)
		val lt40Idx = arrayOfNulls<IntArray>(2)
		val uaStandIdx = IntArray(2)
		val supports = DoubleArray(2)
		val varsV = DoubleArray(2)
		val nFrames = IntArray(2)
		val nEffs = DoubleArray(2)
		var allOk = true

		for (side in 0..1) {
			val uaS = uaSensorSlots[side]
			val sUa = buildStream(bodyBand, bodyMasks, uaS, segNames[side])
			val uaPs = precond.sensors[uaS]
			val standMask = geomMasks[uaS]
			if (sUa == null || uaPs == null || standMask == null || chObsMask == null) {
				allOk = false
				continue
			}
			uaStreams[side] = sUa
			val sIdx = findNearestObservedIdx(standMask, n, i0)
			if (sIdx < 0) {
				allOk = false
				continue
			}
			uaStandIdx[side] = sIdx
			val smA = if (maskArmR10InBilat) segmentMask?.get(armSegNames[side]) else null
			val yLoc = quatMat3Row(uaPs, sIdx, 1)
			val ltList = IntArray(n)
			var ltCnt = 0
			var supNum = 0.0
			var supDen = 0.0
			for (t in 0 until n) {
				var v = sCh.valid[t] && sUa.valid[t]
				if (v && smA != null && smA.size == n) v = smA[t]
				if (!v) continue
				val chOk = (chObsMask[t].toInt() and FLAG_OBSERVED) != 0
				val uaOk = (standMask[t].toInt() and FLAG_OBSERVED) != 0
				if (!chOk || !uaOk) continue
				val upY = quatMat3MulVecY(uaPs, t, yLoc)
				if (!upY.isFinite()) continue
				val elev = acos(upY.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				val isLt = elev < elevLim
				if (isLt) {
					ltList[ltCnt++] = t
				}
				if (supportOnAllValid && t > 0 && t < n - 1) {
					val chPrevOk = (chPs.flags[t - 1].toInt() and FLAG_CHUNK_OK) != 0
					val chMidOk = (chPs.flags[t].toInt() and FLAG_CHUNK_OK) != 0
					val chNextOk = (chPs.flags[t + 1].toInt() and FLAG_CHUNK_OK) != 0
					if (chPrevOk && chMidOk && chNextOk) {
						val wyG = abs(computeGeomChestWyAt(chPs, t, upChLocal, dt))
						if (wyG > 0.05) {
							supDen += 1.0
							if (isLt) supNum += 1.0
						}
					}
				}
			}
			nFrames[side] = ltCnt
			if (ltCnt * dt < 7.0 * correlationS) {
				allOk = false
				continue
			}
			supports[side] = if (supportOnAllValid) {
				if (supDen > 0.0) (supNum / max(supDen, 1.0)).coerceIn(0.05, 1.0) else 0.0
			} else {
				1.0
			}
			val idxSub = ltList.copyOf(ltCnt)
			val wSub = DoubleArray(ltCnt) { wCont[idxSub[it]].toDouble() }
			val fit = solveSharedUvBlockYawBcls(
				sUa,
				sCh,
				idxSub,
				dt,
				blockS,
				correlationS,
				weights = wSub,
			)
			if (fit == null) {
				allOk = false
				continue
			}
			shFits[side] = fit
			lt40Idx[side] = idxSub
			nEffs[side] = fit.nEff
			var vv = 0.0
			for (r in 0..2) {
				for (c in 0..2) vv += lateral[r] * fit.cov49[(3 + r) * 7 + (3 + c)] * lateral[c]
			}
			varsV[side] = vv
		}

		var bilatWidth: BilateralWidthObs? = null
		var scurveObs: ScurveObs? = null

		if (allOk && shFits[0] != null && shFits[1] != null) {
			val fitL = shFits[0]!!
			val fitR = shFits[1]!!
			val sUaL = uaStreams[0]!!
			val sUaR = uaStreams[1]!!
			val idxL = lt40Idx[0]!!
			val idxR = lt40Idx[1]!!

			val cf13 = solveBilatCfBcls13(
				sCh, sUaL, sUaR, idxL, idxR, wCont, wyRpsCh,
				chestXX, chestXY, chestXZ, fitL, fitR, lateral, dt, correlationS, n,
			)
			val vLUse: DoubleArray
			val vRUse: DoubleArray
			val vSum: Double
			if (cf13 != null) {
				vLUse = cf13.vL
				vRUse = cf13.vR
				vSum = cf13.varWM2
				fitL.u[0] = cf13.uL[0]
				fitL.u[1] = cf13.uL[1]
				fitL.u[2] = cf13.uL[2]
				fitL.v[0] = cf13.vL[0]
				fitL.v[1] = cf13.vL[1]
				fitL.v[2] = cf13.vL[2]
				for (r in 0..2) for (c in 0..2) fitL.cov49[r * 7 + c] = cf13.covUL9[r * 3 + c]
				fitR.u[0] = cf13.uR[0]
				fitR.u[1] = cf13.uR[1]
				fitR.u[2] = cf13.uR[2]
				fitR.v[0] = cf13.vR[0]
				fitR.v[1] = cf13.vR[1]
				fitR.v[2] = cf13.vR[2]
				for (r in 0..2) for (c in 0..2) fitR.cov49[r * 7 + c] = cf13.covUR9[r * 3 + c]
			} else {
				vLUse = fitL.v
				vRUse = fitR.v
				vSum = varsV[0] + varsV[1]
			}
			val dv = doubleArrayOf(vRUse[0] - vLUse[0], vRUse[1] - vLUse[1], vRUse[2] - vLUse[2])
			val wM = lateral[0] * dv[0] + lateral[1] * dv[1] + lateral[2] * dv[2]
			val dvNorm = vecNorm3(dv)
			val supMin = min(supports[0], supports[1])
			if (supMin > 0.0 && wM in WIDTH_MIN_M..WIDTH_MAX_M && vSum.isFinite() && vSum > 1e-12) {
				val rawStd = sqrt(vSum)
				val wStd = hypot(rawStd / supMin, sigmaFloorM)
				bilatWidth = BilateralWidthObs(
					widthM = wM,
					widthStdM = wStd,
					rawStdM = rawStd,
					dvNormM = dvNorm,
					support = supMin,
					supportL = supports[0],
					supportR = supports[1],
					source3d = "chest_ua_3d_body_3_5hz",
					usedLt40 = true,
					cfJoint13 = cf13 != null,
					cCfCm = if (cf13 != null) cf13.cCfM * 100.0 else 0.0,
					cCfStdCm = if (cf13 != null) cf13.cCfStdM * 100.0 else 0.0,
					corrWCcf = cf13?.corrWCcf ?: 0.0,
					cond13Scaled = cf13?.condScaled ?: 0.0,
					nFramesLt40L = nFrames[0],
					nFramesLt40R = nFrames[1],
					nEffLt40L = nEffs[0],
					nEffLt40R = nEffs[1],
					vL = vLUse.copyOf(),
					vR = vRUse.copyOf(),
				)
			}

			val uaPsL = precond.sensors[S_L_UA]
			val uaPsR = precond.sensors[S_R_UA]
			val uaMaskL = geomMasks[S_L_UA]
			val uaMaskR = geomMasks[S_R_UA]
			if (uaPsL != null && uaPsR != null && chObsMask != null && uaMaskL != null && uaMaskR != null) {
				scurveObs = solveBilatScurveBcls17(
					n = n,
					dt = dt,
					corrS = correlationS,
					sCh = sCh,
					sUaL = sUaL,
					sUaR = sUaR,
					chPs = chPs,
					uaPsL = uaPsL,
					uaPsR = uaPsR,
					uaStandIdxL = uaStandIdx[0],
					uaStandIdxR = uaStandIdx[1],
					chObsMask = chObsMask,
					uaObsMaskL = uaMaskL,
					uaObsMaskR = uaMaskR,
					lateral = lateral,
					upChLocal = upChLocal,
					fwdChLocal = fwdChLocal,
					chestXX = chestXX,
					chestXY = chestXY,
					chestXZ = chestXZ,
					wCont = wCont,
					wyRpsCh = wyRpsCh,
					idxLt40L = idxL,
					idxLt40R = idxR,
					fitL = fitL,
					fitR = fitR,
				)
			}
		}

		// 3. Pure IMU-IMU upper-arm length l_ua = ||u_ua_sh - u_ua_el|| (zero optical, zero w_sh).
		for (side in 0..1) {
			val fitSh = shFits[side] ?: continue
			val uaS = uaSensorSlots[side]
			val ctS = ctrlSensorSlots[side]
			val sUa = uaStreams[side] ?: continue
			var uEl: DoubleArray? = null
			var covEl9: DoubleArray? = null
			if (bodyBand.sensors[ctS] != null &&
				!polarity.quarantined[uaImuSlots[side]] &&
				precond.sensors[uaS]?.hasAcceleration == true
			) {
				val sCt = buildStream(bodyBand, bodyMasks, ctS, ctrlNames[side])
				if (sCt != null) {
					val smA = segmentMask?.get(armSegNames[side])
					val keep35 = collectValidIdx(n, sUa.valid, sCt.valid, smA, ctrlFaults[side])
					if (keep35.size * dt >= 7.0 * correlationS) {
						val fitEl35 = solveSharedUvBlockYawBcls(
							sUa,
							sCt,
							keep35,
							dt,
							blockS,
							correlationS,
							weights = null,
						)
						if (fitEl35 != null) {
							uEl = fitEl35.u
							covEl9 = DoubleArray(9)
							for (r in 0..2) for (c in 0..2) covEl9[r * 3 + c] = fitEl35.cov49[r * 7 + c]
						}
					}
				}
			}
			if (uEl == null && elbowObs[side] != null) {
				uEl = elbowObs[side]!!.uUa
				covEl9 = elbowObs[side]!!.covU9
			}
			if (uEl == null || covEl9 == null) continue
			val lVec = doubleArrayOf(fitSh.u[0] - uEl[0], fitSh.u[1] - uEl[1], fitSh.u[2] - uEl[2])
			val lM = vecNorm3(lVec)
			if (!lM.isFinite() || lM !in L_UA_MIN_M..L_UA_MAX_M) continue
			val dHat = doubleArrayOf(lVec[0] / max(lM, 1e-9), lVec[1] / max(lM, 1e-9), lVec[2] / max(lM, 1e-9))
			var lVar = 0.0
			for (r in 0..2) {
				for (c in 0..2) {
					lVar += dHat[r] * (fitSh.cov49[r * 7 + c] + covEl9[r * 3 + c]) * dHat[c]
				}
			}
			if (!lVar.isFinite() || lVar < 0.0) continue
			val lRawStd = sqrt(lVar)
			val lStd = hypot(lRawStd, sigmaFloorM)
			var lAxial = Double.NaN
			val uaPs = precond.sensors[uaS]
			val standMask = geomMasks[uaS]
			if (uaPs != null && standMask != null) {
				val sIdx = findNearestObservedIdx(standMask, n, i0)
				if (sIdx >= 0) {
					val yLoc = quatMat3Row(uaPs, sIdx, 1)
					lAxial = lVec[0] * yLoc[0] + lVec[1] * yLoc[1] + lVec[2] * yLoc[2]
				}
			}
			lUaObs[side] = CalibV34ShoulderLuaObs(
				lUaM = lM,
				lUaStdM = lStd,
				lUaRawStdM = lRawStd,
				lAxialM = lAxial,
			)
		}

		return Triple(bilatWidth, scurveObs, lUaObs)
	}

	private fun estimateQuietSigmaK(
		k: Array<FloatArray>,
		ax: FloatArray,
		ay: FloatArray,
		az: FloatArray,
		valid: BooleanArray,
		ps: CalibV34PrecondSensor?,
		dt: Double,
	): DoubleArray? {
		val n = valid.size
		var nValid = 0
		for (i in 0 until n) if (valid[i]) nValid++
		if (nValid < 80) return null
		val dtEff = if (dt.isFinite() && dt > 1e-4) dt else 0.01
		val wN = max(5, round(0.50 / dtEff).toInt())

		val a2 = DoubleArray(n)
		val okF = DoubleArray(n)
		for (i in 0 until n) {
			if (valid[i]) {
				val x = ax[i].toDouble()
				val y = ay[i].toDouble()
				val z = az[i].toDouble()
				a2[i] = x * x + y * y + z * z
				okF[i] = 1.0
			}
		}
		val cnt = boxFilterNearest(okF, wN)
		val a2Mean = boxFilterNearest(a2, wN)

		val hasR = ps != null && ps.nGrid == n
		val rotRad = if (hasR) computeBoxRotSpread(ps!!, valid, wN, n) else null
		val cntR = if (hasR) rotRad!!.second else null
		val rSpread = if (hasR) rotRad!!.first else null

		val scoreCand = DoubleArray(nValid)
		val candIdx = IntArray(nValid)
		var fullCnt = 0
		val fullIdx = IntArray(nValid)
		val fullScore = DoubleArray(nValid)
		var cAll = 0
		for (i in 0 until n) {
			if (!valid[i]) continue
			val rmsA = sqrt(max(0.0, a2Mean[i] / max(cnt[i], 1e-6)))
			val sc = if (rSpread != null) rmsA + 2.0 * rSpread[i] else rmsA
			candIdx[cAll] = i
			scoreCand[cAll] = sc
			cAll++
			val winFull = cnt[i] >= 0.5 && (cntR == null || cntR[i] >= 0.5)
			if (winFull) {
				fullIdx[fullCnt] = i
				fullScore[fullCnt] = sc
				fullCnt++
			}
		}
		val useFull = fullCnt >= max(50, (0.10 * nValid).toInt())
		val nUse = if (useFull) fullCnt else cAll
		val idxArr = if (useFull) fullIdx else candIdx
		val scArr = if (useFull) fullScore else scoreCand

		val scCopy = scArr.copyOf(nUse)
		scCopy.sort()
		val thr = percentileSorted(scCopy, 15.0)
		val s9 = DoubleArray(9)
		var qCnt = 0
		for (m in 0 until nUse) {
			if (scArr[m] <= thr) {
				val t = idxArr[m]
				for (j in 0..2) {
					for (l in j..2) {
						var acc = 0.0
						for (r in 0..2) {
							acc += k[r * 3 + j][t].toDouble() * k[r * 3 + l][t].toDouble()
						}
						s9[j * 3 + l] += acc
					}
				}
				qCnt++
			}
		}
		if (qCnt < 30) return null
		val invQ = 1.0 / qCnt
		for (j in 0..2) {
			for (l in j..2) {
				val v = s9[j * 3 + l] * invQ
				if (!v.isFinite()) return null
				s9[j * 3 + l] = v
				s9[l * 3 + j] = v
			}
		}
		return s9
	}

	private fun computeBoxRotSpread(
		ps: CalibV34PrecondSensor,
		valid: BooleanArray,
		wN: Int,
		n: Int,
	): Pair<DoubleArray, DoubleArray> {
		val rOkF = DoubleArray(n)
		val sumR2 = DoubleArray(n)
		val col = DoubleArray(n)
		for (i in 0 until n) {
			if (valid[i] &&
				ps.qx[i].isFinite() &&
				ps.qy[i].isFinite() &&
				ps.qz[i].isFinite() &&
				ps.qw[i].isFinite()
			) {
				rOkF[i] = 1.0
			}
		}
		val cntR = boxFilterNearest(rOkF, wN)
		for (c in 0 until 9) {
			for (i in 0 until n) {
				col[i] = if (rOkF[i] > 0.0) {
					quatMat3Elem(ps.qx[i].toDouble(), ps.qy[i].toDouble(), ps.qz[i].toDouble(), ps.qw[i].toDouble(), c)
				} else {
					0.0
				}
			}
			val mean = boxFilterNearest(col, wN)
			for (i in 0 until n) {
				val d = mean[i] / max(cntR[i], 1e-6)
				sumR2[i] += d * d
			}
		}
		val spread = DoubleArray(n) { sqrt(max(0.0, 3.0 - sumR2[it]) * 0.5) }
		return Pair(spread, cntR)
	}

	private fun solveSharedUvBlockYawBcls(
		sA: StreamEntry,
		sB: StreamEntry,
		idx: IntArray,
		dt: Double,
		blockS: Double,
		corrS: Double,
		weights: DoubleArray?,
	): PairFit? {
		val sigA = sA.sig9 ?: return null
		val sigB = sB.sig9 ?: return null
		val n = idx.size
		if (n < 30 || (n * dt) < 7.0 * corrS) return null

		var nEff = 0.0
		if (weights == null) {
			nEff = n.toDouble()
		} else {
			if (weights.size != n) return null
			for (i in 0 until n) {
				val wi = weights[i]
				if (!wi.isFinite()) return null
				nEff += max(wi, 0.0)
			}
			if (nEff < 30.0 || (nEff * dt) < 3.0 * corrS) return null
		}

		// Step 1: Global single-yaw OLS profile (4-deg grid + bounded Brent refinement).
		val aa = DoubleArray(16)
		val bb = DoubleArray(16)
		val co = DoubleArray(16)
		val si = DoubleArray(16)
		val ve = DoubleArray(16)
		val paRow = DoubleArray(4)
		val pbRow = DoubleArray(4)
		val pa0 = DoubleArray(4)
		val pa2 = DoubleArray(4)
		val pb0 = DoubleArray(4)
		val pb2 = DoubleArray(4)
		for (i in 0 until n) {
			val t = idx[i]
			val s = if (weights == null) 1.0 else sqrt(max(weights[i], 0.0))
			for (r in 0..2) {
				for (c in 0..2) {
					paRow[c] = sA.k[r * 3 + c][t].toDouble() * s
					pbRow[c] = sB.k[r * 3 + c][t].toDouble() * s
				}
				paRow[3] = vec3Comp(sA.ax, sA.ay, sA.az, r, t) * s
				pbRow[3] = vec3Comp(sB.ax, sB.ay, sB.az, r, t) * s
				for (j in 0..3) {
					val aj = paRow[j]
					val bj = pbRow[j]
					val off = j * 4
					for (k in 0..3) {
						aa[off + k] += aj * paRow[k]
						bb[off + k] += bj * pbRow[k]
					}
				}
				if (r == 0) {
					for (j in 0..3) {
						pa0[j] = paRow[j]
						pb0[j] = pbRow[j]
					}
				} else if (r == 1) {
					for (j in 0..3) {
						val aj = paRow[j]
						val off = j * 4
						for (k in 0..3) ve[off + k] += aj * pbRow[k]
					}
				} else {
					for (j in 0..3) {
						pa2[j] = paRow[j]
						pb2[j] = pbRow[j]
					}
				}
			}
			for (j in 0..3) {
				val off = j * 4
				for (k in 0..3) {
					co[off + k] += pa0[j] * pb0[k] + pa2[j] * pb2[k]
					si[off + k] += pa2[j] * pb0[k] - pa0[j] * pb2[k]
				}
			}
		}

		val g6 = DoubleArray(36)
		val rhs6 = DoubleArray(6)
		val x6 = DoubleArray(6)
		fun profileLoss(yaw: Double): Double {
			val c = cos(yaw)
			val s = sin(yaw)
			for (r in 0..2) {
				for (col in 0..2) {
					g6[r * 6 + col] = aa[r * 4 + col]
					g6[(r + 3) * 6 + (col + 3)] = bb[r * 4 + col]
					val cr = ve[r * 4 + col] + c * co[r * 4 + col] + s * si[r * 4 + col]
					g6[r * 6 + (col + 3)] = -cr
					g6[(col + 3) * 6 + r] = -cr
				}
				rhs6[r] = (ve[r * 4 + 3] + c * co[r * 4 + 3] + s * si[r * 4 + 3]) - aa[r * 4 + 3]
				rhs6[r + 3] = (ve[3 * 4 + r] + c * co[3 * 4 + r] + s * si[3 * 4 + r]) - bb[r * 4 + 3]
			}
			if (!solveLinear(g6, rhs6, x6, 6)) return Double.POSITIVE_INFINITY
			val cr33 = ve[15] + c * co[15] + s * si[15]
			var dot = 0.0
			for (j in 0..5) dot += x6[j] * rhs6[j]
			return aa[15] + bb[15] - 2.0 * cr33 - dot
		}

		var bestLoss = Double.POSITIVE_INFINITY
		var bestYaw = 0.0
		val stepRad = 4.0 * DEG_TO_RAD
		for (k in 0 until 90) {
			val y = (-180.0 + 4.0 * k) * DEG_TO_RAD
			val lv = profileLoss(y)
			if (!lv.isFinite()) return null
			if (lv < bestLoss) {
				bestLoss = lv
				bestYaw = y
			}
		}
		val yaw0 = IkMath.wrapRad(boundedScalarMin1D(bestYaw - stepRad, bestYaw + stepRad, 1e-9, ::profileLoss))
		if (!yaw0.isFinite() || !profileLoss(yaw0).isFinite()) return null
		val u = doubleArrayOf(x6[0], x6[1], x6[2])
		val v = doubleArrayOf(x6[3], x6[4], x6[5])

		// Step 2: Block partitioning (deterministic).
		val dur = (idx[n - 1] - idx[0]) * dt
		val nBlk: Int
		val t0: Double
		val span: Double
		if (blockS > 0.0 && dur > 1.4 * blockS) {
			nBlk = max(2, round(dur / blockS).toInt())
			t0 = idx[0] * dt
			val tEnd = idx[n - 1] * dt + 1e-6
			span = max(tEnd - t0, 1e-9)
		} else {
			nBlk = 1
			t0 = 0.0
			span = 1.0
		}
		val yawsB = DoubleArray(nBlk) { yaw0 }
		val blkW = DoubleArray(nBlk)

		// Precompute invariant self-Gram blocks (Y(yaw)^T Y(yaw) == I).
		val gAaOls = DoubleArray(9)
		val gBbOls = DoubleArray(9)
		for (j in 0..2) {
			for (k in 0..2) {
				gAaOls[j * 3 + k] = 0.5 * (aa[j * 4 + k] + aa[k * 4 + j])
				gBbOls[j * 3 + k] = 0.5 * (bb[j * 4 + k] + bb[k * 4 + j])
			}
		}
		val nsA = DoubleArray(9) { nEff * sigA[it] }
		val nsB = DoubleArray(9) { nEff * sigB[it] }
		val evGa = DoubleArray(3)
		val evNa = DoubleArray(3)
		val evGb = DoubleArray(3)
		val evNb = DoubleArray(3)
		jacobiEigenSym(gAaOls, 3, evGa, null)
		jacobiEigenSym(nsA, 3, evNa, null)
		jacobiEigenSym(gBbOls, 3, evGb, null)
		jacobiEigenSym(nsB, 3, evNb, null)
		if (!allFinite(evGa) || !allFinite(evNa) || !allFinite(evGb) || !allFinite(evNb)) return null
		val denomA = max(evNa[2], 1e-12)
		val denomB = max(evNb[2], 1e-12)
		val snrA = evGa[0] / denomA
		val snrB = evGb[0] / denomB
		if (evGa[0] <= BCLS_SNR_MIN * denomA || evGb[0] <= BCLS_SNR_MIN * denomB) return null

		val gAaSub = DoubleArray(9)
		val gBbSub = DoubleArray(9)
		for (j in 0..2) {
			for (k in 0..2) {
				gAaSub[j * 3 + k] = 0.5 * ((gAaOls[j * 3 + k] - nsA[j * 3 + k]) + (gAaOls[k * 3 + j] - nsA[k * 3 + j]))
				gBbSub[j * 3 + k] = 0.5 * ((gBbOls[j * 3 + k] - nsB[j * 3 + k]) + (gBbOls[k * 3 + j] - nsB[k * 3 + j]))
			}
		}
		val evSubA = DoubleArray(3)
		val evSubB = DoubleArray(3)
		jacobiEigenSym(gAaSub, 3, evSubA, null)
		jacobiEigenSym(gBbSub, 3, evSubB, null)
		if (evSubA[0] <= BCLS_EIG_FLOOR_FRAC * evGa[0] || evSubB[0] <= BCLS_EIG_FLOOR_FRAC * evGb[0]) return null

		val blkCnt = IntArray(nBlk)
		val blkC = DoubleArray(nBlk)
		val blkS = DoubleArray(nBlk)
		for (i in 0 until n) {
			val bi = if (nBlk == 1) 0 else (((idx[i] * dt - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
			blkCnt[bi]++
		}

		fun updateBlockYaws() {
			blkC.fill(0.0)
			blkS.fill(0.0)
			for (i in 0 until n) {
				val t = idx[i]
				val bi = if (nBlk == 1) 0 else (((t * dt - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
				val s = if (weights == null) 1.0 else sqrt(max(weights[i], 0.0))
				val pAx = (sA.ax[t].toDouble() + sA.k[0][t] * u[0] + sA.k[1][t] * u[1] + sA.k[2][t] * u[2]) * s
				val pAz = (sA.az[t].toDouble() + sA.k[6][t] * u[0] + sA.k[7][t] * u[1] + sA.k[8][t] * u[2]) * s
				val pBx = (sB.ax[t].toDouble() + sB.k[0][t] * v[0] + sB.k[1][t] * v[1] + sB.k[2][t] * v[2]) * s
				val pBz = (sB.az[t].toDouble() + sB.k[6][t] * v[0] + sB.k[7][t] * v[1] + sB.k[8][t] * v[2]) * s
				blkC[bi] += pAx * pBx + pAz * pBz
				blkS[bi] += pAz * pBx - pAx * pBz
			}
			for (bi in 0 until nBlk) {
				if (nBlk > 1 && blkCnt[bi] < 20) continue
				val wBi = hypot(blkC[bi], blkS[bi])
				if (wBi > 1e-3) {
					yawsB[bi] = atan2(blkS[bi], blkC[bi])
					blkW[bi] = wBi
				}
			}
		}

		val gAb = DoubleArray(9)
		val rhsUv = DoubleArray(6)
		val g6Sub = DoubleArray(36)
		val g6Ols = DoubleArray(36)
		val ev6 = DoubleArray(6)
		val ev6Ols = DoubleArray(6)
		val xSol = DoubleArray(6)

		fun solveUvGivenYaw(): Boolean {
			gAb.fill(0.0)
			rhsUv.fill(0.0)
			for (i in 0 until n) {
				val t = idx[i]
				val bi = if (nBlk == 1) 0 else (((t * dt - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
				val s = if (weights == null) 1.0 else sqrt(max(weights[i], 0.0))
				val c = cos(yawsB[bi])
				val sn = sin(yawsB[bi])
				val aa0 = sA.ax[t].toDouble() * s
				val aa1 = sA.ay[t].toDouble() * s
				val aa2 = sA.az[t].toDouble() * s
				val yaa0 = c * aa0 + sn * aa2
				val yaa1 = aa1
				val yaa2 = -sn * aa0 + c * aa2
				val d0 = sB.ax[t].toDouble() * s - yaa0
				val d1 = sB.ay[t].toDouble() * s - yaa1
				val d2 = sB.az[t].toDouble() * s - yaa2
				for (j in 0..2) {
					val ka0 = sA.k[j][t].toDouble() * s
					val ka1 = sA.k[3 + j][t].toDouble() * s
					val ka2 = sA.k[6 + j][t].toDouble() * s
					val yka0 = c * ka0 + sn * ka2
					val yka1 = ka1
					val yka2 = -sn * ka0 + c * ka2
					rhsUv[j] += yka0 * d0 + yka1 * d1 + yka2 * d2
					val kb0 = sB.k[j][t].toDouble() * s
					val kb1 = sB.k[3 + j][t].toDouble() * s
					val kb2 = sB.k[6 + j][t].toDouble() * s
					rhsUv[3 + j] -= kb0 * d0 + kb1 * d1 + kb2 * d2
					for (k in 0..2) {
						val kb0k = sB.k[k][t].toDouble() * s
						val kb1k = sB.k[3 + k][t].toDouble() * s
						val kb2k = sB.k[6 + k][t].toDouble() * s
						gAb[j * 3 + k] -= yka0 * kb0k + yka1 * kb1k + yka2 * kb2k
					}
				}
			}
			for (r in 0..2) {
				for (c in 0..2) {
					g6Sub[r * 6 + c] = gAaSub[r * 3 + c]
					g6Sub[(r + 3) * 6 + (c + 3)] = gBbSub[r * 3 + c]
					g6Sub[r * 6 + (c + 3)] = gAb[r * 3 + c]
					g6Sub[(c + 3) * 6 + r] = gAb[r * 3 + c]
					g6Ols[r * 6 + c] = gAaOls[r * 3 + c]
					g6Ols[(r + 3) * 6 + (c + 3)] = gBbOls[r * 3 + c]
					g6Ols[r * 6 + (c + 3)] = gAb[r * 3 + c]
					g6Ols[(c + 3) * 6 + r] = gAb[r * 3 + c]
				}
			}
			symmetrizeInPlace(g6Sub, 6)
			symmetrizeInPlace(g6Ols, 6)
			jacobiEigenSym(g6Sub, 6, ev6, null)
			jacobiEigenSym(g6Ols, 6, ev6Ols, null)
			if (!allFinite(ev6) || !allFinite(ev6Ols)) return false
			if (ev6[0] <= 1e-6 || ev6[0] <= BCLS_G6_FLOOR_FRAC * max(ev6Ols[0], 1e-9)) return false
			if (!solveLinear(g6Sub, rhsUv, xSol, 6) || !allFinite(xSol)) return false
			u[0] = xSol[0]
			u[1] = xSol[1]
			u[2] = xSol[2]
			v[0] = xSol[3]
			v[1] = xSol[4]
			v[2] = xSol[5]
			return true
		}

		// Step 3: Alternating coordinate updates (4 passes multi-block, 2+1 passes single-block).
		if (nBlk > 1) {
			for (it in 0 until 4) {
				updateBlockYaws()
				if (!solveUvGivenYaw()) return null
			}
		} else {
			for (it in 0 until 2) {
				if (!solveUvGivenYaw()) return null
				updateBlockYaws()
			}
			if (!solveUvGivenYaw()) return null
		}

		// Step 4: Global pooled yaw and weighted block yaw spread.
		var cAll = 0.0
		var sAll = 0.0
		for (i in 0 until n) {
			val t = idx[i]
			val s = if (weights == null) 1.0 else sqrt(max(weights[i], 0.0))
			val pAx = (sA.ax[t].toDouble() + sA.k[0][t] * u[0] + sA.k[1][t] * u[1] + sA.k[2][t] * u[2]) * s
			val pAz = (sA.az[t].toDouble() + sA.k[6][t] * u[0] + sA.k[7][t] * u[1] + sA.k[8][t] * u[2]) * s
			val pBx = (sB.ax[t].toDouble() + sB.k[0][t] * v[0] + sB.k[1][t] * v[1] + sB.k[2][t] * v[2]) * s
			val pBz = (sB.az[t].toDouble() + sB.k[6][t] * v[0] + sB.k[7][t] * v[1] + sB.k[8][t] * v[2]) * s
			cAll += pAx * pBx + pAz * pBz
			sAll += pAz * pBx - pAx * pBz
		}
		val yawGlobal = if (hypot(cAll, sAll) > 1e-3) atan2(sAll, cAll) else yaw0
		var blkWSum = 0.0
		for (bi in 0 until nBlk) blkWSum += blkW[bi]
		val driftSpreadRad = if (nBlk > 1 && blkWSum > 1e-6) {
			var acc = 0.0
			for (bi in 0 until nBlk) {
				val dB = IkMath.wrapRad(yawsB[bi] - yawGlobal)
				acc += blkW[bi] * dB * dB
			}
			sqrt(acc / blkWSum)
		} else {
			0.0
		}

		// Step 5: Streaming moving-block 7x7 score covariance (two-pass, O(window) memory).
		val gram7 = DoubleArray(49)
		val jRow = DoubleArray(21) // 3 x 7
		val err = DoubleArray(3)
		var err2Tot = 0.0
		for (i in 0 until n) {
			val t = idx[i]
			val bi = if (nBlk == 1) 0 else (((t * dt - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
			val s = if (weights == null) 1.0 else sqrt(max(weights[i], 0.0))
			val c = cos(yawsB[bi])
			val sn = sin(yawsB[bi])
			val pAx = (sA.ax[t].toDouble() + sA.k[0][t] * u[0] + sA.k[1][t] * u[1] + sA.k[2][t] * u[2]) * s
			val pAy = (sA.ay[t].toDouble() + sA.k[3][t] * u[0] + sA.k[4][t] * u[1] + sA.k[5][t] * u[2]) * s
			val pAz = (sA.az[t].toDouble() + sA.k[6][t] * u[0] + sA.k[7][t] * u[1] + sA.k[8][t] * u[2]) * s
			val pred0 = c * pAx + sn * pAz
			val pred1 = pAy
			val pred2 = -sn * pAx + c * pAz
			err[0] = pred0 - (sB.ax[t].toDouble() + sB.k[0][t] * v[0] + sB.k[1][t] * v[1] + sB.k[2][t] * v[2]) * s
			err[1] = pred1 - (sB.ay[t].toDouble() + sB.k[3][t] * v[0] + sB.k[4][t] * v[1] + sB.k[5][t] * v[2]) * s
			err[2] = pred2 - (sB.az[t].toDouble() + sB.k[6][t] * v[0] + sB.k[7][t] * v[1] + sB.k[8][t] * v[2]) * s
			err2Tot += err[0] * err[0] + err[1] * err[1] + err[2] * err[2]
			for (j in 0..2) {
				val ka0 = sA.k[j][t].toDouble() * s
				val ka1 = sA.k[3 + j][t].toDouble() * s
				val ka2 = sA.k[6 + j][t].toDouble() * s
				jRow[0 * 7 + j] = c * ka0 + sn * ka2
				jRow[1 * 7 + j] = ka1
				jRow[2 * 7 + j] = -sn * ka0 + c * ka2
				jRow[0 * 7 + (3 + j)] = -sB.k[j][t].toDouble() * s
				jRow[1 * 7 + (3 + j)] = -sB.k[3 + j][t].toDouble() * s
				jRow[2 * 7 + (3 + j)] = -sB.k[6 + j][t].toDouble() * s
			}
			jRow[0 * 7 + 6] = pred2
			jRow[1 * 7 + 6] = 0.0
			jRow[2 * 7 + 6] = -pred0
			for (p in 0..6) {
				for (q in p..6) {
					gram7[p * 7 + q] += jRow[p] * jRow[q] + jRow[7 + p] * jRow[7 + q] + jRow[14 + p] * jRow[14 + q]
				}
			}
		}
		for (p in 0..6) for (q in p + 1..6) gram7[q * 7 + p] = gram7[p * 7 + q]
		val inv7 = invertMatrix(gram7, 7) ?: return null
		val ev7 = DoubleArray(7)
		jacobiEigenSym(gram7, 7, ev7, null)
		if (!allFinite(ev7) || ev7[0] <= 1e-12 * max(ev7[6], 1.0)) return null

		val meanErr2 = err2Tot / max(3.0 * nEff, 1e-9)
		val size = max(10, round(5.0 * corrS / max(dt, 1e-4)).toInt())
		val half = size / 2
		val covState = MovingBlockCovState(7, min(max(1, 2 * half), n) + 2, inv7)
		val scBuf = DoubleArray(7)
		var nextPush = 0
		var popIdx = 0
		for (i in 0 until n) {
			val hi = min(i + half, n)
			val lo = max(i - half, 0)
			while (popIdx < lo) {
				covState.pop()
				popIdx++
			}
			while (nextPush < hi) {
				val t = idx[nextPush]
				val bi = if (nBlk == 1) 0 else (((t * dt - t0) / span) * nBlk).toInt().coerceIn(0, nBlk - 1)
				val s = if (weights == null) 1.0 else sqrt(max(weights[nextPush], 0.0))
				val c = cos(yawsB[bi])
				val sn = sin(yawsB[bi])
				val pAx = (sA.ax[t].toDouble() + sA.k[0][t] * u[0] + sA.k[1][t] * u[1] + sA.k[2][t] * u[2]) * s
				val pAy = (sA.ay[t].toDouble() + sA.k[3][t] * u[0] + sA.k[4][t] * u[1] + sA.k[5][t] * u[2]) * s
				val pAz = (sA.az[t].toDouble() + sA.k[6][t] * u[0] + sA.k[7][t] * u[1] + sA.k[8][t] * u[2]) * s
				val pred0 = c * pAx + sn * pAz
				val pred1 = pAy
				val pred2 = -sn * pAx + c * pAz
				err[0] = pred0 - (sB.ax[t].toDouble() + sB.k[0][t] * v[0] + sB.k[1][t] * v[1] + sB.k[2][t] * v[2]) * s
				err[1] = pred1 - (sB.ay[t].toDouble() + sB.k[3][t] * v[0] + sB.k[4][t] * v[1] + sB.k[5][t] * v[2]) * s
				err[2] = pred2 - (sB.az[t].toDouble() + sB.k[6][t] * v[0] + sB.k[7][t] * v[1] + sB.k[8][t] * v[2]) * s
				for (j in 0..2) {
					val ka0 = sA.k[j][t].toDouble() * s
					val ka1 = sA.k[3 + j][t].toDouble() * s
					val ka2 = sA.k[6 + j][t].toDouble() * s
					jRow[0 * 7 + j] = c * ka0 + sn * ka2
					jRow[1 * 7 + j] = ka1
					jRow[2 * 7 + j] = -sn * ka0 + c * ka2
					jRow[0 * 7 + (3 + j)] = -sB.k[j][t].toDouble() * s
					jRow[1 * 7 + (3 + j)] = -sB.k[3 + j][t].toDouble() * s
					jRow[2 * 7 + (3 + j)] = -sB.k[6 + j][t].toDouble() * s
				}
				// [0,1,0] x pred = [pred2, 0, -pred0]
				jRow[0 * 7 + 6] = pred2
				jRow[1 * 7 + 6] = 0.0
				jRow[2 * 7 + 6] = -pred0
				for (p in 0..6) {
					scBuf[p] = (jRow[p] * err[0] + jRow[7 + p] * err[1] + jRow[14 + p] * err[2]).toFloat().toDouble()
				}
				covState.push(scBuf)
				nextPush++
			}
			covState.accumulate()
		}
		val cov = covState.finish(1.0 / size.toDouble(), meanErr2 * corrS / max(dt, 1e-4))
			?: return null
		return PairFit(
			u = u,
			v = v,
			cov49 = cov,
			yawGlobal = IkMath.wrapRad(yawGlobal),
			yawsB = yawsB,
			dt = dt,
			t0 = t0,
			span = span,
			driftSpreadRad = driftSpreadRad,
			snrA = snrA,
			snrB = snrB,
			rms = sqrt(meanErr2),
			nEff = nEff,
		)
	}

	private fun solveBilatCfBcls13(
		sCh: StreamEntry,
		sL: StreamEntry,
		sR: StreamEntry,
		idxL: IntArray,
		idxR: IntArray,
		wCont: FloatArray,
		wyRps: FloatArray,
		chestXX: FloatArray,
		chestXY: FloatArray,
		chestXZ: FloatArray,
		fitL: PairFit,
		fitR: PairFit,
		lateral: DoubleArray,
		dt: Double,
		corrS: Double,
		nAll: Int,
	): Cf13Result? {
		val nL = idxL.size
		val nR = idxR.size
		var nEffL = 0.0
		var nEffR = 0.0
		for (i in 0 until nL) nEffL += max(wCont[idxL[i]].toDouble(), 0.0)
		for (i in 0 until nR) nEffR += max(wCont[idxR[i]].toDouble(), 0.0)
		if (nEffL < 30.0 || nEffR < 30.0) return null
		val sigCh = sCh.sig9 ?: return null
		val sigL = sL.sig9 ?: return null
		val sigR = sR.sig9 ?: return null

		var gBb = 0.0
		for (i in 0 until nL) {
			val t = idxL[i]
			val wp = max(wCont[t].toDouble(), 0.0)
			val wy2 = wyRps[t].toDouble() * wyRps[t].toDouble()
			val bx = wy2 * chestXX[t]
			val by = wy2 * chestXY[t]
			val bz = wy2 * chestXZ[t]
			gBb += (bx * bx + by * by + bz * bz) * wp
		}
		for (i in 0 until nR) {
			val t = idxR[i]
			val wp = max(wCont[t].toDouble(), 0.0)
			val wy2 = wyRps[t].toDouble() * wyRps[t].toDouble()
			val bx = -wy2 * chestXX[t]
			val by = -wy2 * chestXY[t]
			val bz = -wy2 * chestXZ[t]
			gBb += (bx * bx + by * by + bz * bz) * wp
		}
		if (!gBb.isFinite() || gBb <= CF_GBB_MIN) return null

		val g = DoubleArray(169)
		val gOls = DoubleArray(169)
		val rhs = DoubleArray(13)

		fun accumSide(
			off: Int,
			sgnB: Double,
			sU: StreamEntry,
			idx: IntArray,
			fit: PairFit,
			nEff: Double,
			sigU: DoubleArray,
		) {
			val guuO = DoubleArray(9)
			val gvvO = DoubleArray(9)
			val guv = DoubleArray(9)
			val gub = DoubleArray(3)
			val gvb = DoubleArray(3)
			val rhsU = DoubleArray(3)
			val rhsV = DoubleArray(3)
			var rhsB = 0.0
			for (i in 0 until idx.size) {
				val t = idx[i]
				val sw = sqrt(max(wCont[t].toDouble(), 0.0))
				val yaw = fit.yawAt(t)
				val c = cos(yaw)
				val sn = sin(yaw)
				val aa0 = sU.ax[t].toDouble() * sw
				val aa1 = sU.ay[t].toDouble() * sw
				val aa2 = sU.az[t].toDouble() * sw
				val ya0 = c * aa0 + sn * aa2
				val ya1 = aa1
				val ya2 = -sn * aa0 + c * aa2
				val ac0 = sCh.ax[t].toDouble() * sw
				val ac1 = sCh.ay[t].toDouble() * sw
				val ac2 = sCh.az[t].toDouble() * sw
				val d0 = ac0 - ya0
				val d1 = ac1 - ya1
				val d2 = ac2 - ya2
				val wy2 = sgnB * wyRps[t].toDouble() * wyRps[t].toDouble() * sw
				val b0 = wy2 * chestXX[t]
				val b1 = wy2 * chestXY[t]
				val b2 = wy2 * chestXZ[t]
				rhsB -= b0 * d0 + b1 * d1 + b2 * d2
				for (j in 0..2) {
					val ku0 = sU.k[j][t].toDouble() * sw
					val ku1 = sU.k[3 + j][t].toDouble() * sw
					val ku2 = sU.k[6 + j][t].toDouble() * sw
					val yku0 = c * ku0 + sn * ku2
					val yku1 = ku1
					val yku2 = -sn * ku0 + c * ku2
					val kc0 = sCh.k[j][t].toDouble() * sw
					val kc1 = sCh.k[3 + j][t].toDouble() * sw
					val kc2 = sCh.k[6 + j][t].toDouble() * sw
					rhsU[j] += yku0 * d0 + yku1 * d1 + yku2 * d2
					rhsV[j] -= kc0 * d0 + kc1 * d1 + kc2 * d2
					gub[j] -= yku0 * b0 + yku1 * b1 + yku2 * b2
					gvb[j] += kc0 * b0 + kc1 * b1 + kc2 * b2
					for (k in 0..2) {
						val kuk0 = sU.k[k][t].toDouble() * sw
						val kuk1 = sU.k[3 + k][t].toDouble() * sw
						val kuk2 = sU.k[6 + k][t].toDouble() * sw
						val ykuk0 = c * kuk0 + sn * kuk2
						val ykuk1 = kuk1
						val ykuk2 = -sn * kuk0 + c * kuk2
						val kck0 = sCh.k[k][t].toDouble() * sw
						val kck1 = sCh.k[3 + k][t].toDouble() * sw
						val kck2 = sCh.k[6 + k][t].toDouble() * sw
						guuO[j * 3 + k] += yku0 * ykuk0 + yku1 * ykuk1 + yku2 * ykuk2
						gvvO[j * 3 + k] += kc0 * kck0 + kc1 * kck1 + kc2 * kck2
						guv[j * 3 + k] -= yku0 * kck0 + yku1 * kck1 + yku2 * kck2
					}
				}
			}
			for (r in 0..2) {
				rhs[off + r] = rhsU[r]
				rhs[off + 3 + r] = rhsV[r]
				g[(off + r) * 13 + 12] = gub[r]
				g[12 * 13 + (off + r)] = gub[r]
				g[(off + 3 + r) * 13 + 12] = gvb[r]
				g[12 * 13 + (off + 3 + r)] = gvb[r]
				gOls[(off + r) * 13 + 12] = gub[r]
				gOls[12 * 13 + (off + r)] = gub[r]
				gOls[(off + 3 + r) * 13 + 12] = gvb[r]
				gOls[12 * 13 + (off + 3 + r)] = gvb[r]
				for (c in 0..2) {
					val gu = 0.5 * (guuO[r * 3 + c] + guuO[c * 3 + r])
					val gv = 0.5 * (gvvO[r * 3 + c] + gvvO[c * 3 + r])
					val gus = gu - 0.5 * nEff * (sigU[r * 3 + c] + sigU[c * 3 + r])
					val gvs = gv - 0.5 * nEff * (sigCh[r * 3 + c] + sigCh[c * 3 + r])
					g[(off + r) * 13 + (off + c)] = gus
					g[(off + 3 + r) * 13 + (off + 3 + c)] = gvs
					g[(off + r) * 13 + (off + 3 + c)] = guv[r * 3 + c]
					g[(off + 3 + c) * 13 + (off + r)] = guv[r * 3 + c]
					gOls[(off + r) * 13 + (off + c)] = gu
					gOls[(off + 3 + r) * 13 + (off + 3 + c)] = gv
					gOls[(off + r) * 13 + (off + 3 + c)] = guv[r * 3 + c]
					gOls[(off + 3 + c) * 13 + (off + r)] = guv[r * 3 + c]
				}
			}
			rhs[12] += rhsB
		}

		accumSide(0, +1.0, sL, idxL, fitL, nEffL, sigL)
		accumSide(6, -1.0, sR, idxR, fitR, nEffR, sigR)
		g[12 * 13 + 12] = gBb
		gOls[12 * 13 + 12] = gBb
		symmetrizeInPlace(g, 13)
		symmetrizeInPlace(gOls, 13)

		val ev = DoubleArray(13)
		val evOls = DoubleArray(13)
		jacobiEigenSym(g, 13, ev, null)
		jacobiEigenSym(gOls, 13, evOls, null)
		if (!allFinite(ev) || !allFinite(evOls)) return null
		if (ev[0] <= 1e-6 || ev[0] <= BCLS_G6_FLOOR_FRAC * max(evOls[0], 1e-9)) return null

		val x = DoubleArray(13)
		if (!solveLinear(g, rhs, x, 13) || !allFinite(x)) return null
		val invG = invertMatrix(g, 13) ?: return null
		if (!allFinite(invG)) return null

		val condS = computeScaledCond(g, 13)

		// Union timeline streaming moving-block 13x13 score covariance (O(window) memory).
		var nu = 0
		var pL = 0
		var pR = 0
		var err2Tot = 0.0
		val scBuf = DoubleArray(13)
		while (pL < nL || pR < nR) {
			val tL = if (pL < nL) idxL[pL] else Int.MAX_VALUE
			val tR = if (pR < nR) idxR[pR] else Int.MAX_VALUE
			if (tL <= tR) {
				err2Tot += accumCf13ScoreVec(0, +1.0, sCh, sL, tL, fitL.yawAt(tL), wCont[tL], wyRps[tL], chestXX[tL], chestXY[tL], chestXZ[tL], x, null)
				pL++
			}
			if (tR <= tL) {
				err2Tot += accumCf13ScoreVec(6, -1.0, sCh, sR, tR, fitR.yawAt(tR), wCont[tR], wyRps[tR], chestXX[tR], chestXY[tR], chestXZ[tR], x, null)
				pR++
			}
			nu++
		}
		if (nu < 30) return null

		val meanErr2 = err2Tot / max(3.0 * (nEffL + nEffR), 1e-9)
		val size = max(10, round(5.0 * corrS / max(dt, 1e-4)).toInt())
		val half = size / 2
		val covState = MovingBlockCovState(13, min(max(1, 2 * half), nu) + 2, invG)
		var nextPush = 0
		var popIdx = 0
		pL = 0
		pR = 0
		for (i in 0 until nu) {
			val hi = min(i + half, nu)
			val lo = max(i - half, 0)
			while (popIdx < lo) {
				covState.pop()
				popIdx++
			}
			while (nextPush < hi) {
				scBuf.fill(0.0)
				val tL = if (pL < nL) idxL[pL] else Int.MAX_VALUE
				val tR = if (pR < nR) idxR[pR] else Int.MAX_VALUE
				if (tL <= tR) {
					accumCf13ScoreVec(0, +1.0, sCh, sL, tL, fitL.yawAt(tL), wCont[tL], wyRps[tL], chestXX[tL], chestXY[tL], chestXZ[tL], x, scBuf)
					pL++
				}
				if (tR <= tL) {
					accumCf13ScoreVec(6, -1.0, sCh, sR, tR, fitR.yawAt(tR), wCont[tR], wyRps[tR], chestXX[tR], chestXY[tR], chestXZ[tR], x, scBuf)
					pR++
				}
				for (p in 0 until 13) scBuf[p] = scBuf[p].toFloat().toDouble()
				covState.push(scBuf)
				nextPush++
			}
			covState.accumulate()
		}
		val cov13 = covState.finish(1.0 / size.toDouble(), meanErr2 * corrS / max(dt, 1e-4))
			?: return null

		val dw = DoubleArray(13)
		for (j in 0..2) {
			dw[3 + j] = -lateral[j]
			dw[9 + j] = lateral[j]
		}
		var varW = 0.0
		var covWC = 0.0
		for (r in 0..12) {
			covWC += dw[r] * cov13[r * 13 + 12]
			for (c in 0..12) varW += dw[r] * cov13[r * 13 + c] * dw[c]
		}
		val varC = cov13[12 * 13 + 12]
		if (!varW.isFinite() || varW <= 1e-12) return null
		val corrWC = covWC / sqrt(max(varW * max(varC, 1e-30), 1e-30))
		val covUL9 = DoubleArray(9)
		val covUR9 = DoubleArray(9)
		for (r in 0..2) {
			for (c in 0..2) {
				covUL9[r * 3 + c] = cov13[r * 13 + c]
				covUR9[r * 3 + c] = cov13[(6 + r) * 13 + (6 + c)]
			}
		}
		return Cf13Result(
			uL = doubleArrayOf(x[0], x[1], x[2]),
			vL = doubleArrayOf(x[3], x[4], x[5]),
			uR = doubleArrayOf(x[6], x[7], x[8]),
			vR = doubleArrayOf(x[9], x[10], x[11]),
			cCfM = x[12],
			cCfStdM = sqrt(max(varC, 0.0)),
			varWM2 = varW,
			covUL9 = covUL9,
			covUR9 = covUR9,
			corrWCcf = corrWC,
			condScaled = condS,
			rms = sqrt(meanErr2),
		)
	}

	private fun accumCf13ScoreVec(
		off: Int,
		sgnB: Double,
		sCh: StreamEntry,
		sU: StreamEntry,
		t: Int,
		yaw: Double,
		wT: Float,
		wyR: Float,
		cxx: Float,
		cxy: Float,
		cxz: Float,
		x: DoubleArray,
		outScore: DoubleArray?,
	): Double {
		val sw = sqrt(max(wT.toDouble(), 0.0))
		val c = cos(yaw)
		val sn = sin(yaw)
		val aa0 = (sU.ax[t].toDouble() + sU.k[0][t] * x[off] + sU.k[1][t] * x[off + 1] + sU.k[2][t] * x[off + 2]) * sw
		val aa1 = (sU.ay[t].toDouble() + sU.k[3][t] * x[off] + sU.k[4][t] * x[off + 1] + sU.k[5][t] * x[off + 2]) * sw
		val aa2 = (sU.az[t].toDouble() + sU.k[6][t] * x[off] + sU.k[7][t] * x[off + 1] + sU.k[8][t] * x[off + 2]) * sw
		val pred0 = c * aa0 + sn * aa2
		val pred1 = aa1
		val pred2 = -sn * aa0 + c * aa2
		val ac0 = (sCh.ax[t].toDouble() + sCh.k[0][t] * x[off + 3] + sCh.k[1][t] * x[off + 4] + sCh.k[2][t] * x[off + 5]) * sw
		val ac1 = (sCh.ay[t].toDouble() + sCh.k[3][t] * x[off + 3] + sCh.k[4][t] * x[off + 4] + sCh.k[5][t] * x[off + 5]) * sw
		val ac2 = (sCh.az[t].toDouble() + sCh.k[6][t] * x[off + 3] + sCh.k[7][t] * x[off + 4] + sCh.k[8][t] * x[off + 5]) * sw
		val wy2 = sgnB * wyR.toDouble() * wyR.toDouble() * sw
		val b0 = wy2 * cxx
		val b1 = wy2 * cxy
		val b2 = wy2 * cxz
		val e0 = pred0 - ac0 - b0 * x[12]
		val e1 = pred1 - ac1 - b1 * x[12]
		val e2 = pred2 - ac2 - b2 * x[12]
		if (outScore != null) {
			for (j in 0..2) {
				val ku0 = sU.k[j][t].toDouble() * sw
				val ku1 = sU.k[3 + j][t].toDouble() * sw
				val ku2 = sU.k[6 + j][t].toDouble() * sw
				val yku0 = c * ku0 + sn * ku2
				val yku1 = ku1
				val yku2 = -sn * ku0 + c * ku2
				outScore[off + j] += yku0 * e0 + yku1 * e1 + yku2 * e2
				val kc0 = sCh.k[j][t].toDouble() * sw
				val kc1 = sCh.k[3 + j][t].toDouble() * sw
				val kc2 = sCh.k[6 + j][t].toDouble() * sw
				outScore[off + 3 + j] -= kc0 * e0 + kc1 * e1 + kc2 * e2
			}
			outScore[12] -= b0 * e0 + b1 * e1 + b2 * e2
		}
		return e0 * e0 + e1 * e1 + e2 * e2
	}

	private fun solveBilatScurveBcls17(
		n: Int,
		dt: Double,
		corrS: Double,
		sCh: StreamEntry,
		sUaL: StreamEntry,
		sUaR: StreamEntry,
		chPs: CalibV34PrecondSensor,
		uaPsL: CalibV34PrecondSensor,
		uaPsR: CalibV34PrecondSensor,
		uaStandIdxL: Int,
		uaStandIdxR: Int,
		chObsMask: ByteArray,
		uaObsMaskL: ByteArray,
		uaObsMaskR: ByteArray,
		lateral: DoubleArray,
		upChLocal: DoubleArray,
		fwdChLocal: DoubleArray,
		chestXX: FloatArray,
		chestXY: FloatArray,
		chestXZ: FloatArray,
		wCont: FloatArray,
		wyRpsCh: FloatArray,
		idxLt40L: IntArray,
		idxLt40R: IntArray,
		fitL: PairFit,
		fitR: PairFit,
	): ScurveObs? {
		val sigCh = sCh.sig9 ?: return null
		val sigUaL = sUaL.sig9 ?: return null
		val sigUaR = sUaR.sig9 ?: return null
		if (idxLt40L.size < 2 || idxLt40R.size < 2) return null
		val wantPad = max(12, round(3.0 / (2.0 * PI * BODY_FC_HZ) * GRID_HZ).toInt())

		val sUas = arrayOf(sUaL, sUaR)
		val uaPss = arrayOf(uaPsL, uaPsR)
		val uaStands = intArrayOf(uaStandIdxL, uaStandIdxR)
		val uaMasks = arrayOf(uaObsMaskL, uaObsMaskR)
		val idxsLt = arrayOf(idxLt40L, idxLt40R)
		val fits = arrayOf(fitL, fitR)
		val sigUas = arrayOf(sigUaL, sigUaR)
		val sgns = doubleArrayOf(-1.0, +1.0)
		val blkUws = arrayOf(buildBlkUw(idxLt40L, fitL), buildBlkUw(idxLt40R, fitR))
		val uUaLocs = arrayOf(
			quatMat3Row(uaPsL, uaStands[0], 1),
			quatMat3Row(uaPsR, uaStands[1], 1),
		)
		val tiles = arrayOf(
			ScurveTileState(n, dt, wantPad, sCh, sUaL, chPs, uaPsL, lateral, upChLocal, fwdChLocal, uUaLocs[0], sgns[0], idxLt40L, fitL, blkUws[0]),
			ScurveTileState(n, dt, wantPad, sCh, sUaR, chPs, uaPsR, lateral, upChLocal, fwdChLocal, uUaLocs[1], sgns[1], idxLt40R, fitR, blkUws[1]),
		)

		val nAbd60 = IntArray(2)
		val nFlx60 = IntArray(2)
		val aEUpA = DoubleArray(2)
		val aEUpF = DoubleArray(2)
		var gBb = 0.0
		val statsD = DoubleArray(3)
		val statsI = IntArray(3)
		for (side in 0..1) {
			scanScurveSideStats(
				n, dt, sCh, sUas[side], chPs, uaPss[side], chObsMask, uaMasks[side],
				lateral, upChLocal, fwdChLocal, uUaLocs[side], sgns[side],
				chestXX, chestXY, chestXZ, wCont, wyRpsCh,
				idxsLt[side], fits[side], blkUws[side], tiles[side], statsD, statsI,
			)
			if (statsI[0] * dt < 7.0 * corrS) return null
			nAbd60[side] = statsI[1]
			nFlx60[side] = statsI[2]
			aEUpA[side] = statsD[0]
			aEUpF[side] = statsD[1]
			gBb += statsD[2]
		}

		val useCf = gBb.isFinite() && gBb > CF_GBB_MIN
		val abdActive = nAbd60[0] >= SCURVE_OBS_MIN_N60 &&
			nAbd60[1] >= SCURVE_OBS_MIN_N60 &&
			aEUpA[0] >= SCURVE_OBS_MIN_E_ACC &&
			aEUpA[1] >= SCURVE_OBS_MIN_E_ACC
		val flxActive = nFlx60[0] >= SCURVE_OBS_MIN_N60 &&
			nFlx60[1] >= SCURVE_OBS_MIN_N60 &&
			aEUpF[0] >= SCURVE_OBS_MIN_E_ACC &&
			aEUpF[1] >= SCURVE_OBS_MIN_E_ACC
		val actList = IntArray(4)
		var nSc = 0
		if (abdActive) {
			actList[nSc++] = 0
			actList[nSc++] = 1
			actList[nSc++] = 2
		}
		if (flxActive) {
			actList[nSc++] = 3
		}
		val scActiveIdx = actList.copyOf(nSc)
		val nCf = if (useCf) 1 else 0
		if (nSc == 0) {
			return ScurveObs(
				available = false,
				abdActive = false,
				flxActive = false,
				scActiveIdx = IntArray(0),
				cHatM = DoubleArray(4),
				cStdM = DoubleArray(4) { Double.NaN },
				covSc16 = DoubleArray(16) { Double.NaN },
				wShM = Double.NaN,
				wShStdM = Double.NaN,
				corrS = corrS,
				dtS = dt,
				usedCf = useCf,
				source3d = "fallback_${12 + nCf}_body_3_5hz",
			)
		}

		val ke = nCf + nSc
		val mU = 12 + ke
		val g = DoubleArray(mU * mU)
		val gOls = DoubleArray(mU * mU)
		val rhs = DoubleArray(mU)
		var nEffTot = 0.0

		for (side in 0..1) {
			tiles[side].reset()
			val nEffSide = accumScurveSideNormalEqs(
				n, side, sCh, sUas[side], chPs, uaPss[side], chObsMask, uaMasks[side],
				chestXX, chestXY, chestXZ, wCont, wyRpsCh, sgns[side],
				idxsLt[side], fits[side], blkUws[side], tiles[side],
				sigUa = sigUas[side], sigCh = sigCh,
				useCf = useCf, scActiveIdx = scActiveIdx,
				abdActive = abdActive, flxActive = flxActive,
				ke = ke, mU = mU, g = g, gOls = gOls, rhs = rhs,
			) ?: return null
			nEffTot += nEffSide
		}

		symmetrizeInPlace(g, mU)
		symmetrizeInPlace(gOls, mU)
		val ev = DoubleArray(mU)
		val evOls = DoubleArray(mU)
		jacobiEigenSym(g, mU, ev, null)
		jacobiEigenSym(gOls, mU, evOls, null)
		if (!allFinite(ev) || !allFinite(evOls)) return null
		if (ev[0] <= 1e-6 || ev[0] <= BCLS_G6_FLOOR_FRAC * max(evOls[0], 1e-9)) return null

		val x = DoubleArray(mU)
		if (!solveLinear(g, rhs, x, mU) || !allFinite(x)) return null
		val invG = invertMatrix(g, mU) ?: return null
		if (!allFinite(invG)) return null

		val cov = computeScurveScoreCov(
			n, dt, corrS, sCh, sUas, chPs, uaPss, chObsMask, uaMasks,
			chestXX, chestXY, chestXZ, wCont, wyRpsCh, sgns,
			idxsLt, fits, blkUws, tiles,
			useCf, scActiveIdx, abdActive, flxActive, ke, mU, x, invG, nEffTot,
		) ?: return null

		val dw = DoubleArray(mU)
		for (j in 0..2) {
			dw[3 + j] = -lateral[j]
			dw[9 + j] = lateral[j]
		}
		var wShM = 0.0
		var varW = 0.0
		for (r in 0 until mU) {
			wShM += dw[r] * x[r]
			for (c in 0 until mU) varW += dw[r] * cov[r * mU + c] * dw[c]
		}

		val scOff = 12 + nCf
		val cHat = DoubleArray(4)
		val cStd = DoubleArray(4) { Double.NaN }
		val covSc16 = DoubleArray(16) { Double.NaN }
		for (p in 0 until nSc) {
			val ip = scActiveIdx[p]
			cHat[ip] = x[scOff + p]
			cStd[ip] = sqrt(max(cov[(scOff + p) * mU + (scOff + p)], 0.0))
			for (q in 0 until nSc) {
				val iq = scActiveIdx[q]
				covSc16[ip * 4 + iq] = cov[(scOff + p) * mU + (scOff + q)]
			}
		}
		return ScurveObs(
			available = true,
			abdActive = abdActive,
			flxActive = flxActive,
			scActiveIdx = scActiveIdx,
			cHatM = cHat,
			cStdM = cStd,
			covSc16 = covSc16,
			wShM = wShM,
			wShStdM = sqrt(max(varW, 0.0)),
			corrS = corrS,
			dtS = dt,
			usedCf = useCf,
			source3d = "chest_ua_scurve_${mU}_body_3_5hz",
		)
	}

	private fun scanScurveSideStats(
		n: Int,
		dt: Double,
		sCh: StreamEntry,
		sUa: StreamEntry,
		chPs: CalibV34PrecondSensor,
		uaPs: CalibV34PrecondSensor,
		chObsMask: ByteArray,
		uaMask: ByteArray,
		lateral: DoubleArray,
		upChLocal: DoubleArray,
		fwdChLocal: DoubleArray,
		uUaLoc: DoubleArray,
		sgn: Double,
		chestXX: FloatArray,
		chestXY: FloatArray,
		chestXZ: FloatArray,
		wCont: FloatArray,
		wyRpsCh: FloatArray,
		idxLt: IntArray,
		fit: PairFit,
		blkUw: DoubleArray,
		tile: ScurveTileState,
		outD: DoubleArray,
		outI: IntArray,
	) {
		val cxW = DoubleArray(3)
		val cyW = DoubleArray(3)
		val czW = DoubleArray(3)
		val uW = DoubleArray(3)
		var ltPtr = 0
		var actualVal = 0
		var nAbd60 = 0
		var nFlx60 = 0
		var aEUpA = 0.0
		var aEUpF = 0.0
		var gBb = 0.0
		tile.reset()
		for (t in 0 until n) {
			if (!isScurveValidAt(sCh, sUa, chPs, uaPs, chObsMask, uaMask, t)) continue
			while (ltPtr + 1 < idxLt.size && idxLt[ltPtr + 1] < t) ltPtr++
			val yaw = interpYawBlock(t, idxLt, fit, blkUw, ltPtr)
			quatMat3MulVec(chPs, t, lateral, cxW)
			quatMat3MulVec(chPs, t, upChLocal, cyW)
			quatMat3MulVec(chPs, t, fwdChLocal, czW)
			quatMat3MulVec(uaPs, t, uUaLoc, uW)
			val cy = cos(yaw)
			val sy = sin(yaw)
			val dDn0 = -(cy * uW[0] + sy * uW[2])
			val dDn1 = -uW[1]
			val dDn2 = -(-sy * uW[0] + cy * uW[2])
			val dLat = sgn * (dDn0 * cxW[0] + dDn1 * cxW[1] + dDn2 * cxW[2])
			val dUp = dDn0 * cyW[0] + dDn1 * cyW[1] + dDn2 * cyW[2]
			val dBk = dDn0 * czW[0] + dDn1 * czW[1] + dDn2 * czW[2]
			val eDeg = acos((-dUp).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val h2 = max(dLat * dLat + dBk * dBk, 1e-6)
			val fAbd = if (dLat > 0.0) (dLat * dLat) / h2 else 0.0
			val fFlx = if (dBk < 0.0) (dBk * dBk) / h2 else 0.0
			if (eDeg >= 60.0 && fAbd >= 0.5) nAbd60++
			if (eDeg >= 60.0 && fFlx >= 0.5) nFlx60++
			val wT = max(wCont[t].toDouble(), 0.0)
			val wy2 = -sgn * wyRpsCh[t].toDouble() * wyRpsCh[t].toDouble()
			val bx = wy2 * chestXX[t]
			val by = wy2 * chestXY[t]
			val bz = wy2 * chestXZ[t]
			gBb += (bx * bx + by * by + bz * bz) * wT
			tile.ensureTile(t, needAbd = false, needAbdUpOnly = true, needFlx = true)
			val fa0 = tile.d2At(0, t)
			val fa1 = tile.d2At(1, t)
			val fa2 = tile.d2At(2, t)
			val ff0 = tile.d2At(9, t)
			val ff1 = tile.d2At(10, t)
			val ff2 = tile.d2At(11, t)
			aEUpA += fa0 * fa0 + fa1 * fa1 + fa2 * fa2
			aEUpF += ff0 * ff0 + ff1 * ff1 + ff2 * ff2
			actualVal++
		}
		outD[0] = aEUpA * dt
		outD[1] = aEUpF * dt
		outD[2] = gBb
		outI[0] = actualVal
		outI[1] = nAbd60
		outI[2] = nFlx60
	}

	private fun accumScurveSideNormalEqs(
		n: Int,
		side: Int,
		sCh: StreamEntry,
		sUa: StreamEntry,
		chPs: CalibV34PrecondSensor,
		uaPs: CalibV34PrecondSensor,
		chObsMask: ByteArray,
		uaMask: ByteArray,
		chestXX: FloatArray,
		chestXY: FloatArray,
		chestXZ: FloatArray,
		wCont: FloatArray,
		wyRpsCh: FloatArray,
		sgn: Double,
		idxLt: IntArray,
		fit: PairFit,
		blkUw: DoubleArray,
		tile: ScurveTileState,
		sigUa: DoubleArray,
		sigCh: DoubleArray,
		useCf: Boolean,
		scActiveIdx: IntArray,
		abdActive: Boolean,
		flxActive: Boolean,
		ke: Int,
		mU: Int,
		g: DoubleArray,
		gOls: DoubleArray,
		rhs: DoubleArray,
	): Double? {
		val off = side * 6
		var nEff = 0.0
		val guuO = DoubleArray(9)
		val gvvO = DoubleArray(9)
		val guv = DoubleArray(9)
		val gue = DoubleArray(3 * ke)
		val gve = DoubleArray(3 * ke)
		val gee = DoubleArray(ke * ke)
		val eVec = DoubleArray(3 * ke)
		var ltPtr = 0
		for (t in 0 until n) {
			if (!isScurveValidAt(sCh, sUa, chPs, uaPs, chObsMask, uaMask, t)) continue
			while (ltPtr + 1 < idxLt.size && idxLt[ltPtr + 1] < t) ltPtr++
			val yaw = interpYawBlock(t, idxLt, fit, blkUw, ltPtr)
			val cy = cos(yaw)
			val sy = sin(yaw)
			val wt = max(wCont[t].toDouble(), 0.0)
			nEff += wt
			val sw = sqrt(wt)
			val aa0 = sUa.ax[t].toDouble()
			val aa1 = sUa.ay[t].toDouble()
			val aa2 = sUa.az[t].toDouble()
			val d0 = (sCh.ax[t].toDouble() - (cy * aa0 + sy * aa2)) * sw
			val d1 = (sCh.ay[t].toDouble() - aa1) * sw
			val d2 = (sCh.az[t].toDouble() - (-sy * aa0 + cy * aa2)) * sw
			var eCol = 0
			if (useCf) {
				val wy2 = -sgn * wyRpsCh[t].toDouble() * wyRpsCh[t].toDouble()
				eVec[eCol] = wy2 * chestXX[t] * sw
				eVec[ke + eCol] = wy2 * chestXY[t] * sw
				eVec[2 * ke + eCol] = wy2 * chestXZ[t] * sw
				eCol++
			}
			tile.ensureTile(t, needAbd = abdActive, needAbdUpOnly = false, needFlx = flxActive)
			for (idxSc in scActiveIdx) {
				val base = idxSc * 3
				eVec[eCol] = tile.d2At(base, t) * sw
				eVec[ke + eCol] = tile.d2At(base + 1, t) * sw
				eVec[2 * ke + eCol] = tile.d2At(base + 2, t) * sw
				eCol++
			}
			for (j in 0..2) {
				val ku0 = sUa.k[j][t].toDouble()
				val ku1 = sUa.k[3 + j][t].toDouble()
				val ku2 = sUa.k[6 + j][t].toDouble()
				val yku0 = (cy * ku0 + sy * ku2) * sw
				val yku1 = ku1 * sw
				val yku2 = (-sy * ku0 + cy * ku2) * sw
				val kc0 = sCh.k[j][t].toDouble() * sw
				val kc1 = sCh.k[3 + j][t].toDouble() * sw
				val kc2 = sCh.k[6 + j][t].toDouble() * sw
				rhs[off + j] += yku0 * d0 + yku1 * d1 + yku2 * d2
				rhs[off + 3 + j] -= kc0 * d0 + kc1 * d1 + kc2 * d2
				for (k in 0..2) {
					val kuk0 = sUa.k[k][t].toDouble()
					val kuk1 = sUa.k[3 + k][t].toDouble()
					val kuk2 = sUa.k[6 + k][t].toDouble()
					val ykuk0 = (cy * kuk0 + sy * kuk2) * sw
					val ykuk1 = kuk1 * sw
					val ykuk2 = (-sy * kuk0 + cy * kuk2) * sw
					val kck0 = sCh.k[k][t].toDouble() * sw
					val kck1 = sCh.k[3 + k][t].toDouble() * sw
					val kck2 = sCh.k[6 + k][t].toDouble() * sw
					guuO[j * 3 + k] += yku0 * ykuk0 + yku1 * ykuk1 + yku2 * ykuk2
					gvvO[j * 3 + k] += kc0 * kck0 + kc1 * kck1 + kc2 * kck2
					guv[j * 3 + k] -= yku0 * kck0 + yku1 * kck1 + yku2 * kck2
				}
				for (e in 0 until ke) {
					val ev0 = eVec[e]
					val ev1 = eVec[ke + e]
					val ev2 = eVec[2 * ke + e]
					gue[j * ke + e] -= yku0 * ev0 + yku1 * ev1 + yku2 * ev2
					gve[j * ke + e] += kc0 * ev0 + kc1 * ev1 + kc2 * ev2
				}
			}
			for (e in 0 until ke) {
				val ev0 = eVec[e]
				val ev1 = eVec[ke + e]
				val ev2 = eVec[2 * ke + e]
				rhs[12 + e] -= ev0 * d0 + ev1 * d1 + ev2 * d2
				for (f in e until ke) {
					gee[e * ke + f] += ev0 * eVec[f] + ev1 * eVec[ke + f] + ev2 * eVec[2 * ke + f]
				}
			}
		}
		if (nEff < 30.0) return null
		symmetrizeInPlace(guuO, 3)
		symmetrizeInPlace(gvvO, 3)
		val nsUa = DoubleArray(9) { nEff * sigUa[it] }
		val nsCh = DoubleArray(9) { nEff * sigCh[it] }
		val evGa = DoubleArray(3)
		val evNa = DoubleArray(3)
		val evGb = DoubleArray(3)
		val evNb = DoubleArray(3)
		jacobiEigenSym(guuO, 3, evGa, null)
		jacobiEigenSym(nsUa, 3, evNa, null)
		jacobiEigenSym(gvvO, 3, evGb, null)
		jacobiEigenSym(nsCh, 3, evNb, null)
		if (!allFinite(evGa) || !allFinite(evNa) || !allFinite(evGb) || !allFinite(evNb)) return null
		if (evGa[0] <= BCLS_SNR_MIN * max(evNa[2], 1e-12)) return null
		if (evGb[0] <= BCLS_SNR_MIN * max(evNb[2], 1e-12)) return null
		val guuS = DoubleArray(9) { guuO[it] - nsUa[it] }
		val gvvS = DoubleArray(9) { gvvO[it] - nsCh[it] }
		symmetrizeInPlace(guuS, 3)
		symmetrizeInPlace(gvvS, 3)
		val evSa = DoubleArray(3)
		val evSb = DoubleArray(3)
		jacobiEigenSym(guuS, 3, evSa, null)
		jacobiEigenSym(gvvS, 3, evSb, null)
		if (evSa[0] <= BCLS_EIG_FLOOR_FRAC * evGa[0] || evSb[0] <= BCLS_EIG_FLOOR_FRAC * evGb[0]) return null

		for (r in 0..2) {
			for (c in 0..2) {
				g[(off + r) * mU + (off + c)] = guuS[r * 3 + c]
				g[(off + 3 + r) * mU + (off + 3 + c)] = gvvS[r * 3 + c]
				g[(off + r) * mU + (off + 3 + c)] = guv[r * 3 + c]
				g[(off + 3 + c) * mU + (off + r)] = guv[r * 3 + c]
				gOls[(off + r) * mU + (off + c)] = guuO[r * 3 + c]
				gOls[(off + 3 + r) * mU + (off + 3 + c)] = gvvO[r * 3 + c]
				gOls[(off + r) * mU + (off + 3 + c)] = guv[r * 3 + c]
				gOls[(off + 3 + c) * mU + (off + r)] = guv[r * 3 + c]
			}
			for (e in 0 until ke) {
				g[(off + r) * mU + (12 + e)] = gue[r * ke + e]
				g[(12 + e) * mU + (off + r)] = gue[r * ke + e]
				g[(off + 3 + r) * mU + (12 + e)] = gve[r * ke + e]
				g[(12 + e) * mU + (off + 3 + r)] = gve[r * ke + e]
				gOls[(off + r) * mU + (12 + e)] = gue[r * ke + e]
				gOls[(12 + e) * mU + (off + r)] = gue[r * ke + e]
				gOls[(off + 3 + r) * mU + (12 + e)] = gve[r * ke + e]
				gOls[(12 + e) * mU + (off + 3 + r)] = gve[r * ke + e]
			}
		}
		for (e in 0 until ke) {
			for (f in e until ke) {
				val v = gee[e * ke + f]
				g[(12 + e) * mU + (12 + f)] += v
				gOls[(12 + e) * mU + (12 + f)] += v
				if (f != e) {
					g[(12 + f) * mU + (12 + e)] += v
					gOls[(12 + f) * mU + (12 + e)] += v
				}
			}
		}
		return nEff
	}

	private fun computeScurveScoreCov(
		n: Int,
		dt: Double,
		corrS: Double,
		sCh: StreamEntry,
		sUas: Array<StreamEntry>,
		chPs: CalibV34PrecondSensor,
		uaPss: Array<CalibV34PrecondSensor>,
		chObsMask: ByteArray,
		uaMasks: Array<ByteArray>,
		chestXX: FloatArray,
		chestXY: FloatArray,
		chestXZ: FloatArray,
		wCont: FloatArray,
		wyRpsCh: FloatArray,
		sgns: DoubleArray,
		idxsLt: Array<IntArray>,
		fits: Array<PairFit>,
		blkUws: Array<DoubleArray>,
		tiles: Array<ScurveTileState>,
		useCf: Boolean,
		scActiveIdx: IntArray,
		abdActive: Boolean,
		flxActive: Boolean,
		ke: Int,
		mU: Int,
		x: DoubleArray,
		invG: DoubleArray,
		nEffTot: Double,
	): DoubleArray? {
		var nu = 0
		var err2Tot = 0.0
		val eVec = DoubleArray(3 * ke)
		val ltPtrs = IntArray(2)
		tiles[0].reset()
		tiles[1].reset()
		for (t in 0 until n) {
			val okL = isScurveValidAt(sCh, sUas[0], chPs, uaPss[0], chObsMask, uaMasks[0], t)
			val okR = isScurveValidAt(sCh, sUas[1], chPs, uaPss[1], chObsMask, uaMasks[1], t)
			if (!okL && !okR) continue
			for (side in 0..1) {
				if (if (side == 0) !okL else !okR) continue
				while (ltPtrs[side] + 1 < idxsLt[side].size && idxsLt[side][ltPtrs[side] + 1] < t) ltPtrs[side]++
				val yaw = interpYawBlock(t, idxsLt[side], fits[side], blkUws[side], ltPtrs[side])
				err2Tot += accumScurveSideScoreVec(
					side, t, sCh, sUas[side], yaw, wCont[t], wyRpsCh[t], sgns[side],
					chestXX[t], chestXY[t], chestXZ[t], tiles[side],
					useCf, scActiveIdx, abdActive, flxActive, ke, x, eVec, null,
				)
			}
			nu++
		}
		if (nu < 30) return null

		val meanErr2 = err2Tot / max(3.0 * nEffTot, 1e-9)
		val size = max(10, round(5.0 * corrS / max(dt, 1e-4)).toInt())
		val half = size / 2
		val covState = MovingBlockCovState(mU, min(max(1, 2 * half), nu) + 2, invG)
		val scBuf = DoubleArray(mU)
		var nextPush = 0
		var popIdx = 0
		var tCursor = 0
		ltPtrs[0] = 0
		ltPtrs[1] = 0
		tiles[0].reset()
		tiles[1].reset()
		for (i in 0 until nu) {
			val hi = min(i + half, nu)
			val lo = max(i - half, 0)
			while (popIdx < lo) {
				covState.pop()
				popIdx++
			}
			while (nextPush < hi) {
				var okL = false
				var okR = false
				while (tCursor < n) {
					okL = isScurveValidAt(sCh, sUas[0], chPs, uaPss[0], chObsMask, uaMasks[0], tCursor)
					okR = isScurveValidAt(sCh, sUas[1], chPs, uaPss[1], chObsMask, uaMasks[1], tCursor)
					if (okL || okR) break
					tCursor++
				}
				val t = tCursor
				tCursor++
				scBuf.fill(0.0)
				for (side in 0..1) {
					if (if (side == 0) !okL else !okR) continue
					while (ltPtrs[side] + 1 < idxsLt[side].size && idxsLt[side][ltPtrs[side] + 1] < t) ltPtrs[side]++
					val yaw = interpYawBlock(t, idxsLt[side], fits[side], blkUws[side], ltPtrs[side])
					accumScurveSideScoreVec(
						side, t, sCh, sUas[side], yaw, wCont[t], wyRpsCh[t], sgns[side],
						chestXX[t], chestXY[t], chestXZ[t], tiles[side],
						useCf, scActiveIdx, abdActive, flxActive, ke, x, eVec, scBuf,
					)
				}
				for (p in 0 until mU) scBuf[p] = scBuf[p].toFloat().toDouble()
				covState.push(scBuf)
				nextPush++
			}
			covState.accumulate()
		}
		return covState.finish(1.0 / size.toDouble(), meanErr2 * corrS / max(dt, 1e-4))
	}

	private fun accumScurveSideScoreVec(
		side: Int,
		t: Int,
		sCh: StreamEntry,
		sUa: StreamEntry,
		yaw: Double,
		wT: Float,
		wyR: Float,
		sgn: Double,
		cxx: Float,
		cxy: Float,
		cxz: Float,
		tile: ScurveTileState,
		useCf: Boolean,
		scActiveIdx: IntArray,
		abdActive: Boolean,
		flxActive: Boolean,
		ke: Int,
		x: DoubleArray,
		eVec: DoubleArray,
		outScore: DoubleArray?,
	): Double {
		val off = side * 6
		val sw = sqrt(max(wT.toDouble(), 0.0))
		val cy = cos(yaw)
		val sy = sin(yaw)
		val aa0 = sUa.ax[t].toDouble()
		val aa1 = sUa.ay[t].toDouble()
		val aa2 = sUa.az[t].toDouble()
		var e0 = ((cy * aa0 + sy * aa2) - sCh.ax[t].toDouble()) * sw
		var e1 = (aa1 - sCh.ay[t].toDouble()) * sw
		var e2 = ((-sy * aa0 + cy * aa2) - sCh.az[t].toDouble()) * sw
		for (j in 0..2) {
			val ku0 = sUa.k[j][t].toDouble()
			val ku1 = sUa.k[3 + j][t].toDouble()
			val ku2 = sUa.k[6 + j][t].toDouble()
			val yku0 = cy * ku0 + sy * ku2
			val yku1 = ku1
			val yku2 = -sy * ku0 + cy * ku2
			e0 += (yku0 * x[off + j] - sCh.k[j][t].toDouble() * x[off + 3 + j]) * sw
			e1 += (yku1 * x[off + j] - sCh.k[3 + j][t].toDouble() * x[off + 3 + j]) * sw
			e2 += (yku2 * x[off + j] - sCh.k[6 + j][t].toDouble() * x[off + 3 + j]) * sw
		}
		var eCol = 0
		if (useCf) {
			val wy2 = -sgn * wyR.toDouble() * wyR.toDouble() * sw
			val b0 = wy2 * cxx
			val b1 = wy2 * cxy
			val b2 = wy2 * cxz
			eVec[eCol] = b0
			eVec[ke + eCol] = b1
			eVec[2 * ke + eCol] = b2
			e0 -= b0 * x[12 + eCol]
			e1 -= b1 * x[12 + eCol]
			e2 -= b2 * x[12 + eCol]
			eCol++
		}
		tile.ensureTile(t, needAbd = abdActive, needAbdUpOnly = false, needFlx = flxActive)
		for (idxSc in scActiveIdx) {
			val base = idxSc * 3
			val b0 = tile.d2At(base, t) * sw
			val b1 = tile.d2At(base + 1, t) * sw
			val b2 = tile.d2At(base + 2, t) * sw
			eVec[eCol] = b0
			eVec[ke + eCol] = b1
			eVec[2 * ke + eCol] = b2
			e0 -= b0 * x[12 + eCol]
			e1 -= b1 * x[12 + eCol]
			e2 -= b2 * x[12 + eCol]
			eCol++
		}
		if (outScore != null) {
			for (j in 0..2) {
				val ku0 = sUa.k[j][t].toDouble()
				val ku1 = sUa.k[3 + j][t].toDouble()
				val ku2 = sUa.k[6 + j][t].toDouble()
				val yku0 = cy * ku0 + sy * ku2
				val yku1 = ku1
				val yku2 = -sy * ku0 + cy * ku2
				outScore[off + j] += (yku0 * e0 + yku1 * e1 + yku2 * e2) * sw
				outScore[off + 3 + j] -= (sCh.k[j][t].toDouble() * e0 + sCh.k[3 + j][t].toDouble() * e1 + sCh.k[6 + j][t].toDouble() * e2) * sw
			}
			for (e in 0 until ke) {
				outScore[12 + e] -= eVec[e] * e0 + eVec[ke + e] * e1 + eVec[2 * ke + e] * e2
			}
		}
		return e0 * e0 + e1 * e1 + e2 * e2
	}

	private fun computeChestRollWeightsAndWyTiled(
		chPs: CalibV34PrecondSensor,
		chFlags: ByteArray,
		lateral: DoubleArray,
		upChLocal: DoubleArray,
		fwdChLocal: DoubleArray,
		dt: Double,
		n: Int,
		outCx: FloatArray,
		outCy: FloatArray,
		outCz: FloatArray,
		outWyRps: FloatArray,
		outWCont: FloatArray,
	) {
		val wantPad = max(12, round(3.0 / (2.0 * PI * BODY_FC_HZ) * GRID_HZ).toInt())
		val rLin = Array(9) { DoubleArray(SOS_TILE) }
		val leftPad = DoubleArray(wantPad)
		val rightPad = DoubleArray(wantPad)
		val cxA = DoubleArray(3)
		val cyA = DoubleArray(3)
		val czA = DoubleArray(3)
		val wT = DoubleArray(3)
		val wP = DoubleArray(3)
		val wM = DoubleArray(3)
		val inv2Dt = 0.5 / max(dt, 1e-6)
		val omScale = 0.5 / (2.0 * dt)

		var i = 0
		while (i < n) {
			if ((chFlags[i].toInt() and FLAG_CHUNK_OK) == 0) {
				outCx[i] = lateral[0].toFloat()
				outCy[i] = lateral[1].toFloat()
				outCz[i] = lateral[2].toFloat()
				outWyRps[i] = 0f
				outWCont[i] = 1f
				i++
				continue
			}
			var runEnd = i + 1
			while (runEnd < n && (chFlags[runEnd].toInt() and FLAG_CHUNK_OK) != 0) runEnd++
			val runStart = i
			val runLen = runEnd - runStart
			var outStart = runStart
			while (outStart < runEnd) {
				val outEnd = min(runEnd, outStart + SOS_CHUNK)
				val winStart = max(runStart, outStart - SOS_GUARD)
				val winEnd = min(runEnd, outEnd + SOS_GUARD)
				val winLen = winEnd - winStart
				for (k in 0 until winLen) {
					val tk = winStart + k
					val qx = chPs.qx[tk].toDouble()
					val qy = chPs.qy[tk].toDouble()
					val qz = chPs.qz[tk].toDouble()
					val qw = chPs.qw[tk].toDouble()
					for (c in 0 until 9) {
						rLin[c][k] = quatMat3Elem(qx, qy, qz, qw, c)
					}
				}
				if (runLen >= 12) {
					val padlen = min(winLen - 1, wantPad)
					for (c in 0 until 9) {
						sosFiltFiltInPlace(rLin[c], winLen, SOS_BODY_3_5HZ, padlen, leftPad, rightPad)
						sosFiltFiltInPlace(rLin[c], winLen, SOS_BODY_3_5HZ, padlen, leftPad, rightPad)
					}
				}
				for (t in outStart until outEnd) {
					val idx = t - winStart
					for (r in 0..2) {
						val base = r * 3
						val m0 = rLin[base][idx]
						val m1 = rLin[base + 1][idx]
						val m2 = rLin[base + 2][idx]
						cxA[r] = m0 * lateral[0] + m1 * lateral[1] + m2 * lateral[2]
						cyA[r] = m0 * upChLocal[0] + m1 * upChLocal[1] + m2 * upChLocal[2]
						czA[r] = m0 * fwdChLocal[0] + m1 * fwdChLocal[1] + m2 * fwdChLocal[2]
					}
					outCx[t] = cxA[0].toFloat()
					outCy[t] = cxA[1].toFloat()
					outCz[t] = cxA[2].toFloat()
					if (t > runStart && t < runEnd - 1 && dt > 1e-6) {
						computeChestOmegaAt(rLin, idx, omScale, wT)
						if (t + 1 < runEnd - 1) computeChestOmegaAt(rLin, idx + 1, omScale, wP) else wP.fill(0.0)
						if (t - 1 > runStart) computeChestOmegaAt(rLin, idx - 1, omScale, wM) else wM.fill(0.0)
					} else {
						wT.fill(0.0)
						wP.fill(0.0)
						wM.fill(0.0)
					}
					val wxD = (wT[0] * cxA[0] + wT[1] * cxA[1] + wT[2] * cxA[2]) * RAD_TO_DEG
					val wyR = wT[0] * cyA[0] + wT[1] * cyA[1] + wT[2] * cyA[2]
					val wyD = wyR * RAD_TO_DEG
					val wzD = (wT[0] * czA[0] + wT[1] * czA[1] + wT[2] * czA[2]) * RAD_TO_DEG
					outWyRps[t] = wyR.toFloat()
					val axW = (wP[0] - wM[0]) * inv2Dt
					val ayW = (wP[1] - wM[1]) * inv2Dt
					val azW = (wP[2] - wM[2]) * inv2Dt
					val axD = (axW * cxA[0] + ayW * cxA[1] + azW * cxA[2]) * RAD_TO_DEG
					val ayD = (axW * cyA[0] + ayW * cyA[1] + azW * cyA[2]) * RAD_TO_DEG
					val azD = (axW * czA[0] + ayW * czA[1] + azW * czA[2]) * RAD_TO_DEG
					val wOm = (wxD * wxD + wyD * wyD + ROLL_EPS_DPS2) / (wxD * wxD + wyD * wyD + wzD * wzD + ROLL_EPS_DPS2)
					val wAl = (axD * axD + ayD * ayD + ROLL_ALPHA_EPS_DPS2) / (axD * axD + ayD * ayD + azD * azD + ROLL_ALPHA_EPS_DPS2)
					val wMin = min(wOm, wAl)
					outWCont[t] = if (wMin.isFinite()) wMin.coerceIn(0.0, 1.0).toFloat() else 0f
				}
				outStart = outEnd
			}
			i = runEnd
		}
	}

	private fun computeChestOmegaAt(rLin: Array<DoubleArray>, idx: Int, scale: Double, outW: DoubleArray) {
		val ip = idx + 1
		val im = idx - 1
		val r21 = rLin[6][ip] * rLin[3][im] + rLin[7][ip] * rLin[4][im] + rLin[8][ip] * rLin[5][im]
		val r12 = rLin[3][ip] * rLin[6][im] + rLin[4][ip] * rLin[7][im] + rLin[5][ip] * rLin[8][im]
		val r02 = rLin[0][ip] * rLin[6][im] + rLin[1][ip] * rLin[7][im] + rLin[2][ip] * rLin[8][im]
		val r20 = rLin[6][ip] * rLin[0][im] + rLin[7][ip] * rLin[1][im] + rLin[8][ip] * rLin[2][im]
		val r10 = rLin[3][ip] * rLin[0][im] + rLin[4][ip] * rLin[1][im] + rLin[5][ip] * rLin[2][im]
		val r01 = rLin[0][ip] * rLin[3][im] + rLin[1][ip] * rLin[4][im] + rLin[2][ip] * rLin[5][im]
		outW[0] = (r21 - r12) * scale
		outW[1] = (r02 - r20) * scale
		outW[2] = (r10 - r01) * scale
	}

	private fun sosFiltFiltInPlace(
		data: DoubleArray,
		m: Int,
		sos: DoubleArray,
		padlen: Int,
		leftPad: DoubleArray,
		rightPad: DoubleArray,
	) {
		val x0 = data[0]
		val xLast = data[m - 1]
		for (p in 0 until padlen) {
			leftPad[p] = 2.0 * x0 - data[padlen - p]
			rightPad[p] = 2.0 * xLast - data[m - 2 - p]
		}
		val b0 = sos[0]
		val b1 = sos[1]
		val b2 = sos[2]
		val a1 = sos[3]
		val a2 = sos[4]
		val zi0 = sos[5]
		val zi1 = sos[6]
		var s0 = DspFilters.flushDenormal(zi0 * leftPad[0])
		var s1 = DspFilters.flushDenormal(zi1 * leftPad[0])
		for (p in 0 until padlen) {
			val x = leftPad[p]
			val y = b0 * x + s0
			s0 = DspFilters.flushDenormal(b1 * x - a1 * y + s1)
			s1 = DspFilters.flushDenormal(b2 * x - a2 * y)
		}
		for (k in 0 until m) {
			val x = data[k]
			val y = b0 * x + s0
			s0 = DspFilters.flushDenormal(b1 * x - a1 * y + s1)
			s1 = DspFilters.flushDenormal(b2 * x - a2 * y)
			data[k] = y
		}
		for (p in 0 until padlen) {
			val x = rightPad[p]
			val y = b0 * x + s0
			s0 = DspFilters.flushDenormal(b1 * x - a1 * y + s1)
			s1 = DspFilters.flushDenormal(b2 * x - a2 * y)
			rightPad[p] = y
		}
		s0 = DspFilters.flushDenormal(zi0 * rightPad[padlen - 1])
		s1 = DspFilters.flushDenormal(zi1 * rightPad[padlen - 1])
		for (p in padlen - 1 downTo 0) {
			val x = rightPad[p]
			val y = b0 * x + s0
			s0 = DspFilters.flushDenormal(b1 * x - a1 * y + s1)
			s1 = DspFilters.flushDenormal(b2 * x - a2 * y)
		}
		for (k in m - 1 downTo 0) {
			val x = data[k]
			val y = b0 * x + s0
			s0 = DspFilters.flushDenormal(b1 * x - a1 * y + s1)
			s1 = DspFilters.flushDenormal(b2 * x - a2 * y)
			data[k] = y
		}
	}

	private fun isCokPairAt(
		sCh: StreamEntry,
		sUa: StreamEntry,
		chPs: CalibV34PrecondSensor,
		uaPs: CalibV34PrecondSensor,
		t: Int,
	): Boolean = (sCh.flags[t].toInt() and FLAG_CHUNK_OK) != 0 &&
		(sUa.flags[t].toInt() and FLAG_CHUNK_OK) != 0 &&
		chPs.qx[t].isFinite() &&
		chPs.qy[t].isFinite() &&
		chPs.qz[t].isFinite() &&
		chPs.qw[t].isFinite() &&
		uaPs.qx[t].isFinite() &&
		uaPs.qy[t].isFinite() &&
		uaPs.qz[t].isFinite() &&
		uaPs.qw[t].isFinite()

	private fun isScurveValidAt(
		sCh: StreamEntry,
		sUa: StreamEntry,
		chPs: CalibV34PrecondSensor,
		uaPs: CalibV34PrecondSensor,
		chObsMask: ByteArray,
		uaObsMask: ByteArray,
		t: Int,
	): Boolean = sCh.valid[t] &&
		sUa.valid[t] &&
		(chObsMask[t].toInt() and FLAG_OBSERVED) != 0 &&
		(uaObsMask[t].toInt() and FLAG_OBSERVED) != 0 &&
		isCokPairAt(sCh, sUa, chPs, uaPs, t)

	private fun buildBlkUw(idxLt: IntArray, fit: PairFit): DoubleArray {
		val blkUw = DoubleArray(fit.yawsB.size)
		if (idxLt.isEmpty() || fit.yawsB.isEmpty()) return blkUw
		var prevB = fit.blockOf(idxLt[0])
		var prevUw = fit.yawsB[prevB]
		blkUw[prevB] = prevUw
		for (k in 1 until idxLt.size) {
			val b = fit.blockOf(idxLt[k])
			if (b != prevB) {
				prevUw += IkMath.wrapRad(fit.yawsB[b] - fit.yawsB[prevB])
				blkUw[b] = prevUw
				prevB = b
			}
		}
		return blkUw
	}

	private fun interpYawBlock(t: Int, idxs: IntArray, fit: PairFit, blkUw: DoubleArray, hint: Int): Double {
		val n = idxs.size
		if (t <= idxs[0]) return blkUw[fit.blockOf(idxs[0])]
		if (t >= idxs[n - 1]) return blkUw[fit.blockOf(idxs[n - 1])]
		var lo = hint.coerceIn(0, n - 2)
		while (lo + 1 < n - 1 && idxs[lo + 1] < t) lo++
		val x0 = idxs[lo]
		val x1 = idxs[lo + 1]
		val y0 = blkUw[fit.blockOf(x0)]
		val y1 = blkUw[fit.blockOf(x1)]
		val alpha = if (x1 > x0) (t - x0).toDouble() / (x1 - x0).toDouble() else 0.0
		return y0 + alpha * (y1 - y0)
	}

	private fun collectValidIdx(
		n: Int,
		vA: BooleanArray,
		vB: BooleanArray,
		smA: BooleanArray?,
		cfM: BooleanArray?,
	): IntArray {
		val tmp = IntArray(n)
		var c = 0
		for (i in 0 until n) {
			var ok = vA[i] && vB[i]
			if (ok && smA != null && smA.size == n) ok = smA[i]
			if (ok && cfM != null && cfM.size == n) ok = cfM[i]
			if (ok) tmp[c++] = i
		}
		return tmp.copyOf(c)
	}

	private fun findNearestObservedIdx(mask: ByteArray, n: Int, i0: Int): Int {
		var best = -1
		var bestD = Int.MAX_VALUE
		for (i in 0 until n) {
			if ((mask[i].toInt() and FLAG_OBSERVED) != 0) {
				val d = abs(i - i0)
				if (d < bestD) {
					bestD = d
					best = i
				}
			}
		}
		return best
	}

	private fun computeGeomChestWyAt(ps: CalibV34PrecondSensor, t: Int, upLocal: DoubleArray, dt: Double): Double {
		val rp = DoubleArray(9)
		val rm = DoubleArray(9)
		for (c in 0 until 9) {
			rp[c] = quatMat3Elem(ps.qx[t + 1].toDouble(), ps.qy[t + 1].toDouble(), ps.qz[t + 1].toDouble(), ps.qw[t + 1].toDouble(), c)
			rm[c] = quatMat3Elem(ps.qx[t - 1].toDouble(), ps.qy[t - 1].toDouble(), ps.qz[t - 1].toDouble(), ps.qw[t - 1].toDouble(), c)
		}
		val scale = 0.5 / (2.0 * dt)
		val wx = ((rp[6] * rm[3] + rp[7] * rm[4] + rp[8] * rm[5]) - (rp[3] * rm[6] + rp[4] * rm[7] + rp[5] * rm[8])) * scale
		val wy = ((rp[0] * rm[6] + rp[1] * rm[7] + rp[2] * rm[8]) - (rp[6] * rm[0] + rp[7] * rm[1] + rp[8] * rm[2])) * scale
		val wz = ((rp[3] * rm[0] + rp[4] * rm[1] + rp[5] * rm[2]) - (rp[0] * rm[3] + rp[1] * rm[4] + rp[2] * rm[5])) * scale
		val upW = DoubleArray(3)
		quatMat3MulVec(ps, t, upLocal, upW)
		return wx * upW[0] + wy * upW[1] + wz * upW[2]
	}

	private fun boxFilterNearest(x: DoubleArray, size: Int): DoubleArray {
		val n = x.size
		val out = DoubleArray(n)
		if (n == 0) return out
		val w = max(1, size)
		val halfLeft = w / 2
		val prefix = DoubleArray(n + 1)
		for (i in 0 until n) prefix[i + 1] = prefix[i] + x[i]
		val invW = 1.0 / w.toDouble()
		for (i in 0 until n) {
			val start = i - halfLeft
			val end = start + w
			var s = 0.0
			if (start < 0) s += (-start) * x[0]
			if (end > n) s += (end - n) * x[n - 1]
			val lo = max(0, start)
			val hi = min(n, end)
			if (hi > lo) s += prefix[hi] - prefix[lo]
			out[i] = s * invW
		}
		return out
	}

	private fun percentileSorted(sorted: DoubleArray, pct: Double): Double {
		val n = sorted.size
		if (n == 0) return Double.NaN
		if (n == 1) return sorted[0]
		val pos = (pct / 100.0) * (n - 1)
		val lo = pos.toInt().coerceIn(0, n - 2)
		val frac = pos - lo
		return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo])
	}

	private fun quatMat3Elem(qx: Double, qy: Double, qz: Double, qw: Double, idx: Int): Double = when (idx) {
		0 -> 1.0 - 2.0 * (qy * qy + qz * qz)
		1 -> 2.0 * (qx * qy - qw * qz)
		2 -> 2.0 * (qx * qz + qw * qy)
		3 -> 2.0 * (qx * qy + qw * qz)
		4 -> 1.0 - 2.0 * (qx * qx + qz * qz)
		5 -> 2.0 * (qy * qz - qw * qx)
		6 -> 2.0 * (qx * qz - qw * qy)
		7 -> 2.0 * (qy * qz + qw * qx)
		else -> 1.0 - 2.0 * (qx * qx + qy * qy)
	}

	private fun quatMat3Row(ps: CalibV34PrecondSensor, t: Int, row: Int): DoubleArray {
		val qx = ps.qx[t].toDouble()
		val qy = ps.qy[t].toDouble()
		val qz = ps.qz[t].toDouble()
		val qw = ps.qw[t].toDouble()
		val base = row * 3
		return doubleArrayOf(
			quatMat3Elem(qx, qy, qz, qw, base),
			quatMat3Elem(qx, qy, qz, qw, base + 1),
			quatMat3Elem(qx, qy, qz, qw, base + 2),
		)
	}

	private fun quatMat3MulVec(ps: CalibV34PrecondSensor, t: Int, v: DoubleArray, out: DoubleArray) {
		val qx = ps.qx[t].toDouble()
		val qy = ps.qy[t].toDouble()
		val qz = ps.qz[t].toDouble()
		val qw = ps.qw[t].toDouble()
		for (r in 0..2) {
			val base = r * 3
			out[r] = quatMat3Elem(qx, qy, qz, qw, base) *
				v[0] +
				quatMat3Elem(qx, qy, qz, qw, base + 1) *
				v[1] +
				quatMat3Elem(qx, qy, qz, qw, base + 2) *
				v[2]
		}
	}

	private fun quatMat3MulVecY(ps: CalibV34PrecondSensor, t: Int, v: DoubleArray): Double {
		val qx = ps.qx[t].toDouble()
		val qy = ps.qy[t].toDouble()
		val qz = ps.qz[t].toDouble()
		val qw = ps.qw[t].toDouble()
		return quatMat3Elem(qx, qy, qz, qw, 3) *
			v[0] +
			quatMat3Elem(qx, qy, qz, qw, 4) *
			v[1] +
			quatMat3Elem(qx, qy, qz, qw, 5) *
			v[2]
	}

	private fun vec3Comp(ax: FloatArray, ay: FloatArray, az: FloatArray, c: Int, t: Int): Double = when (c) {
		0 -> ax[t].toDouble()
		1 -> ay[t].toDouble()
		else -> az[t].toDouble()
	}

	private fun vecNorm3(v: DoubleArray): Double = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

	private fun allFinite(a: DoubleArray): Boolean {
		for (v in a) if (!v.isFinite()) return false
		return true
	}

	private fun symmetrizeInPlace(a: DoubleArray, n: Int) {
		for (r in 0 until n) {
			for (c in r + 1 until n) {
				val v = 0.5 * (a[r * n + c] + a[c * n + r])
				a[r * n + c] = v
				a[c * n + r] = v
			}
		}
	}

	private fun computeScaledCond(g: DoubleArray, n: Int): Double {
		val dd = DoubleArray(n) { sqrt(max(abs(g[it * n + it]), 1e-18)) }
		val gs = DoubleArray(n * n)
		for (r in 0 until n) {
			for (c in 0 until n) gs[r * n + c] = g[r * n + c] / (dd[r] * dd[c])
		}
		val ev = DoubleArray(n)
		jacobiEigenSym(gs, n, ev, null)
		val eMin = max(abs(ev[0]), 1e-18)
		val eMax = abs(ev[n - 1])
		return eMax / eMin
	}

	internal fun jacobiEigenSym(
		aIn: DoubleArray,
		n: Int,
		outVals: DoubleArray,
		outVecs: DoubleArray?,
	) {
		val a = aIn.copyOf()
		if (outVecs != null) {
			outVecs.fill(0.0)
			for (i in 0 until n) outVecs[i * n + i] = 1.0
		}
		val maxSweeps = 60 * n * n
		for (sw in 0 until maxSweeps) {
			var p = 0
			var q = 1
			var maxOff = 0.0
			for (r in 0 until n) {
				for (c in r + 1 until n) {
					val v = abs(a[r * n + c])
					if (v > maxOff) {
						maxOff = v
						p = r
						q = c
					}
				}
			}
			if (maxOff <= 1e-15) break
			val app = a[p * n + p]
			val aqq = a[q * n + q]
			val apq = a[p * n + q]
			val tau = (aqq - app) / (2.0 * apq)
			val t = if (tau >= 0.0) 1.0 / (tau + hypot(1.0, tau)) else -1.0 / (-tau + hypot(1.0, tau))
			val c = 1.0 / hypot(1.0, t)
			val s = t * c
			a[p * n + p] = app - t * apq
			a[q * n + q] = aqq + t * apq
			a[p * n + q] = 0.0
			a[q * n + p] = 0.0
			for (r in 0 until n) {
				if (r != p && r != q) {
					val arp = a[r * n + p]
					val arq = a[r * n + q]
					a[r * n + p] = c * arp - s * arq
					a[p * n + r] = a[r * n + p]
					a[r * n + q] = s * arp + c * arq
					a[q * n + r] = a[r * n + q]
				}
			}
			if (outVecs != null) {
				for (r in 0 until n) {
					val vrp = outVecs[r * n + p]
					val vrq = outVecs[r * n + q]
					outVecs[r * n + p] = c * vrp - s * vrq
					outVecs[r * n + q] = s * vrp + c * vrq
				}
			}
		}
		for (i in 0 until n) outVals[i] = a[i * n + i]
		// Sort ascending (matching np.linalg.eigvalsh / eigh).
		for (i in 0 until n - 1) {
			var minIdx = i
			for (j in i + 1 until n) if (outVals[j] < outVals[minIdx]) minIdx = j
			if (minIdx != i) {
				val tv = outVals[i]
				outVals[i] = outVals[minIdx]
				outVals[minIdx] = tv
				if (outVecs != null) {
					for (r in 0 until n) {
						val tmp = outVecs[r * n + i]
						outVecs[r * n + i] = outVecs[r * n + minIdx]
						outVecs[r * n + minIdx] = tmp
					}
				}
			}
		}
	}

	private fun solveLinear(aIn: DoubleArray, bIn: DoubleArray, outX: DoubleArray, n: Int): Boolean {
		val a = aIn.copyOf()
		val b = bIn.copyOf()
		for (col in 0 until n) {
			var piv = col
			var maxAbs = abs(a[col * n + col])
			for (r in col + 1 until n) {
				val v = abs(a[r * n + col])
				if (v > maxAbs) {
					maxAbs = v
					piv = r
				}
			}
			if (maxAbs <= 1e-18 || !maxAbs.isFinite()) return false
			if (piv != col) {
				for (c in col until n) {
					val tmp = a[col * n + c]
					a[col * n + c] = a[piv * n + c]
					a[piv * n + c] = tmp
				}
				val tb = b[col]
				b[col] = b[piv]
				b[piv] = tb
			}
			val diag = a[col * n + col]
			for (r in col + 1 until n) {
				val f = a[r * n + col] / diag
				a[r * n + col] = 0.0
				for (c in col + 1 until n) a[r * n + c] -= f * a[col * n + c]
				b[r] -= f * b[col]
			}
		}
		for (r in n - 1 downTo 0) {
			var s = b[r]
			for (c in r + 1 until n) s -= a[r * n + c] * outX[c]
			val v = s / a[r * n + r]
			if (!v.isFinite()) return false
			outX[r] = v
		}
		return true
	}

	private fun invertMatrix(aIn: DoubleArray, n: Int): DoubleArray? {
		val a = aIn.copyOf()
		val inv = DoubleArray(n * n)
		for (i in 0 until n) inv[i * n + i] = 1.0
		for (col in 0 until n) {
			var piv = col
			var maxAbs = abs(a[col * n + col])
			for (r in col + 1 until n) {
				val v = abs(a[r * n + col])
				if (v > maxAbs) {
					maxAbs = v
					piv = r
				}
			}
			if (maxAbs <= 1e-18 || !maxAbs.isFinite()) return null
			if (piv != col) {
				for (c in 0 until n) {
					val ta = a[col * n + c]
					a[col * n + c] = a[piv * n + c]
					a[piv * n + c] = ta
					val ti = inv[col * n + c]
					inv[col * n + c] = inv[piv * n + c]
					inv[piv * n + c] = ti
				}
			}
			val dInv = 1.0 / a[col * n + col]
			for (c in 0 until n) {
				a[col * n + c] *= dInv
				inv[col * n + c] *= dInv
			}
			for (r in 0 until n) {
				if (r == col) continue
				val f = a[r * n + col]
				if (f == 0.0) continue
				for (c in 0 until n) {
					a[r * n + c] -= f * a[col * n + c]
					inv[r * n + c] -= f * inv[col * n + c]
				}
			}
		}
		return if (allFinite(inv)) inv else null
	}

	private fun boundedScalarMin1D(lo: Double, hi: Double, tol: Double, fn: (Double) -> Double): Double {
		val gold = 0.5 * (3.0 - sqrt(5.0))
		var a = lo
		var b = hi
		var x = a + gold * (b - a)
		var w = x
		var v = x
		var fx = fn(x)
		var fw = fx
		var fv = fx
		var d = 0.0
		var e = 0.0
		for (iter in 0 until 80) {
			val xm = 0.5 * (a + b)
			val tol1 = tol * abs(x) + 1e-10
			val tol2 = 2.0 * tol1
			if (abs(x - xm) <= tol2 - 0.5 * (b - a)) break
			var useGolden = true
			var u = x
			if (abs(e) > tol1) {
				val r = (x - w) * (fx - fv)
				var q = (x - v) * (fx - fw)
				var p = (x - v) * q - (x - w) * r
				q = 2.0 * (q - r)
				if (q > 0.0) p = -p
				q = abs(q)
				val eTemp = e
				e = d
				if (abs(p) < abs(0.5 * q * eTemp) && p > q * (a - x) && p < q * (b - x)) {
					d = p / q
					u = x + d
					if ((u - a) < tol2 || (b - u) < tol2) d = if (xm - x >= 0.0) tol1 else -tol1
					useGolden = false
				}
			}
			if (useGolden) {
				e = if (x >= xm) a - x else b - x
				d = gold * e
			}
			u = if (abs(d) >= tol1) x + d else x + (if (d >= 0.0) tol1 else -tol1)
			val fu = fn(u)
			if (fu <= fx) {
				if (u >= x) a = x else b = x
				v = w
				fv = fw
				w = x
				fw = fx
				x = u
				fx = fu
			} else {
				if (u < x) a = u else b = u
				if (fu <= fw || w == x) {
					v = w
					fv = fw
					w = u
					fw = fu
				} else if (fu <= fv || v == x || v == w) {
					v = u
					fv = fu
				}
			}
		}
		return x
	}
}

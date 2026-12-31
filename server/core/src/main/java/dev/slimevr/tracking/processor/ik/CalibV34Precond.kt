package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_FILT_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.GRID_HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_OPT
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import java.util.Arrays
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Brick 1 (Stage R1..R3): Input hygiene (R2A), universal 100 Hz (40 Hz BW)
 * Kaiser polyphase FIR resampling (R2B), uniform 100 Hz zero-phase 8-pole
 * SOS filter bank (R3), and opt-in OpenVR pose-vs-vel lead tau alignment,
 * with per-sensor tiled streaming for `-Xmx128M` safety.
 */
internal object CalibV34Precond {

	const val FS_MID_DEFAULT: Double = 1000.0
	const val PRECOND_FC_HZ: Double = 40.0
	const val KAISER_BETA: Double = 8.0
	const val HALF_WIN_S: Double = 0.25

	const val MAX_AGE_MS: Double = 50.0
	const val MAX_BRIDGE_S: Double = 0.15
	const val MAX_REPAIR_S: Double = 0.35
	const val FREEZE_MIN_S: Double = 0.15
	const val MIN_DT_S: Double = 5e-4
	const val QUAT_NORM_TOL: Double = 0.05
	const val IMU_IMPACT_MPS2: Double = 45.0
	const val IMU_FLATCLIP_MPS2: Double = 7.8 * 9.80665
	const val IMU_RAIL_MPS2: Double = 7.0 * 9.80665
	const val IMPACT_PAD_S: Double = 0.015
	const val OPT_JUMP_PAD_S: Double = 0.020
	const val OPT_JUMP_V_HEAD: Double = 3.5
	const val OPT_JUMP_OM_HEAD_DPS: Double = 550.0
	const val OPT_JUMP_V_HAND: Double = 10.0
	const val OPT_JUMP_OM_HAND_DPS: Double = 2000.0
	const val ACCEL_BIAS_DA_THRESH_MPS2: Double = 0.12
	const val ACCEL_BIAS_OMEGA_THRESH_DPS: Double = 5.0
	const val ACCEL_BIAS_MIN_INLIERS_Y: Int = 150
	const val ACCEL_BIAS_MAX_ABS_Y_MPS2: Double = 0.50

	private const val TILE_OUT_SAMPLES: Int = 400
	private const val FTZ_EPS: Double = 1e-20
	private const val PRECOND_EXTRA_HEAP_BUDGET_BYTES: Long = 10L * 1024L * 1024L
	private const val PRECOND_PAR_MAX_NGRID: Int = 20_000
	private const val PRECOND_PAR_MAX_NRAW: Int = 45_000
	private const val FUSED3_MAX_KNOTS: Int = 32_000

	@Volatile
	internal var fused3Enabled: Boolean = true

	// Precomputed exact 100 Hz 2nd-order SOS coefficients [b0, b1, b2, a1, a2, zi0, zi1]
	private val SOS_BODY_3_5HZ: DoubleArray = buildSos(isButter = false, fcHz = 3.5, fsHz = GRID_HZ)
	private val SOS_ARM_1_5HZ: DoubleArray = buildSos(isButter = false, fcHz = 1.5, fsHz = GRID_HZ)
	private val SOS_STRAP_4_2HZ: DoubleArray = buildSos(isButter = true, fcHz = 4.2, fsHz = GRID_HZ)

	internal class RawHygieneResult(
		val valid: BooleanArray,
		val artifactBad: BooleanArray,
		val droppedBaseBad: Int,
		val droppedArtifactFault: Int,
		val validRawCount: Int,
		val dropHandRot: Boolean = false,
	)

	internal class ResampleVecResult(
		val out: Array<FloatArray>,
		val chunkOk: BooleanArray,
		val bridged: BooleanArray,
		val discarded: BooleanArray,
	)

	private class ResampleQuatResult(
		val qx: FloatArray,
		val qy: FloatArray,
		val qz: FloatArray,
		val qw: FloatArray,
		val chunkOk: BooleanArray,
		val bridged: BooleanArray,
		val discarded: BooleanArray,
	)

	private class DedupResult(
		val idx: IntArray,
		val tU: DoubleArray,
		val count: Int,
	)

	internal class SplineWorkspace(
		var cPrime: DoubleArray = DoubleArray(0),
		var m2: DoubleArray = DoubleArray(0),
		var yChunk: DoubleArray = DoubleArray(0),
		var m2B: DoubleArray = DoubleArray(0),
		var m2C: DoubleArray = DoubleArray(0),
		var yChunkB: DoubleArray = DoubleArray(0),
		var yChunkC: DoubleArray = DoubleArray(0),
		var tileBufB: DoubleArray = DoubleArray(0),
		var tileBufC: DoubleArray = DoubleArray(0),
	) {
		fun ensure(k: Int) {
			if (cPrime.size < k) cPrime = DoubleArray(k)
			if (m2.size < k + 2) m2 = DoubleArray(k + 2)
		}

		fun ensure3(k: Int) {
			ensure(k)
			if (m2B.size < k + 2) m2B = DoubleArray(k + 2)
			if (m2C.size < k + 2) m2C = DoubleArray(k + 2)
		}

		fun ensureY(k: Int): DoubleArray {
			if (yChunk.size < k) yChunk = DoubleArray(k)
			return yChunk
		}

		fun ensureY3(k: Int) {
			if (yChunk.size < k) yChunk = DoubleArray(k)
			if (yChunkB.size < k) yChunkB = DoubleArray(k)
			if (yChunkC.size < k) yChunkC = DoubleArray(k)
		}

		fun ensureTile3(sz: Int) {
			if (tileBufB.size < sz) tileBufB = DoubleArray(sz)
			if (tileBufC.size < sz) tileBufC = DoubleArray(sz)
		}
	}

	fun preconditionStreams(source: CalibV34RawSensorSource): CalibV34PrecondResult {
		val tMax = source.maxConnectedSampleTimeS()
		val nGrid = max(1, floor(tMax * GRID_HZ).toInt() + 1)
		val builtSensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)

		val estPerWorkerBytes = source.nRaw.toLong() * 140L + nGrid.toLong() * 66L
		val capWorkers = if (nGrid > PRECOND_PAR_MAX_NGRID || source.nRaw > PRECOND_PAR_MAX_NRAW) {
			1
		} else {
			min(4, 1 + (PRECOND_EXTRA_HEAP_BUDGET_BYTES / max(estPerWorkerBytes, 1L)).toInt())
		}
		val effWorkers = min(capWorkers, min(CalibV34Parallel.maxConcurrency, NUM_SENSORS)).coerceAtLeast(1)

		if (effWorkers <= 1 || !CalibV34Parallel.parallelEnabled) {
			val sw = SplineWorkspace()
			for (s in 0 until NUM_SENSORS) {
				checkCalculation()
				val raw = source.loadSensor(s)
				if (raw != null) {
					builtSensors[s] = preconditionSingleSensor(raw, nGrid, sw)
				}
			}
		} else {
			val nextS = AtomicInteger(0)
			CalibV34Parallel.runWorkers(effWorkers) { _, _ ->
				val sw = SplineWorkspace()
				while (true) {
					checkCalculation()
					val s = nextS.getAndIncrement()
					if (s >= NUM_SENSORS) break
					val raw = source.loadSensor(s)
					if (raw != null) {
						builtSensors[s] = preconditionSingleSensor(raw, nGrid, sw)
					}
				}
			}
		}

		val sensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		var emptyZero: FloatArray? = null
		var emptyOne: FloatArray? = null
		var emptyDisc: ByteArray? = null
		for (s in 0 until NUM_SENSORS) {
			val built = builtSensors[s]
			sensors[s] = if (built != null) {
				built
			} else {
				if (emptyZero == null) {
					emptyZero = FloatArray(nGrid)
					emptyOne = FloatArray(nGrid) { 1f }
					emptyDisc = ByteArray(nGrid) { FLAG_DISCARDED.toByte() }
				}
				emptyPrecondSensor(s, nGrid, emptyZero, emptyOne!!, emptyDisc!!)
			}
		}
		return CalibV34PrecondResult(
			recordingId = source.recordingId,
			isSlimeHr2 = source.isSlimeHr2,
			nRaw = source.nRaw,
			nGrid = nGrid,
			durationS = source.durationS,
			nativeHzMedian = source.nativeHzMedian,
			sensors = sensors,
		)
	}

	private fun emptyPrecondSensor(
		sensorIdx: Int,
		nGrid: Int,
		emptyZero: FloatArray,
		emptyOne: FloatArray,
		emptyDisc: ByteArray,
	): CalibV34PrecondSensor {
		val isOpt = CalibV34Contracts.isOptical(sensorIdx)
		return CalibV34PrecondSensor(
			sensorIdx = sensorIdx,
			isOptical = isOpt,
			hasAcceleration = !isOpt,
			present = false,
			nGrid = nGrid,
			qx = emptyZero,
			qy = emptyZero,
			qz = emptyZero,
			qw = emptyOne,
			vx = emptyZero,
			vy = emptyZero,
			vz = emptyZero,
			omegaMagDps = FloatArray(0),
			flags = emptyDisc,
			bqFlags = if (isOpt) null else emptyDisc,
		)
	}

	private fun preconditionSingleSensor(
		raw: CalibV34RawSingleSensor,
		nGrid: Int,
		sw: SplineWorkspace,
	): CalibV34PrecondSensor? {
		val isHead = raw.sensorIdx == S_HEAD
		val isHand = raw.sensorIdx == S_L_CTRL || raw.sensorIdx == S_R_CTRL
		val hyg = detectRawValidMask(raw, isHead = isHead)
		if (hyg.validRawCount == 0) return null
		val clockLoss = computeClockLoss(raw)
		val skipHandRot = raw.isOptical && isHand && (!raw.hasRotation || hyg.dropHandRot)

		val rqQx: FloatArray
		val rqQy: FloatArray
		val rqQz: FloatArray
		val rqQw: FloatArray
		val vx: FloatArray
		val vy: FloatArray
		val vz: FloatArray
		val flags: ByteArray
		val bqFlags: ByteArray?
		if (skipHandRot) {
			rqQx = FloatArray(nGrid)
			rqQy = FloatArray(nGrid)
			rqQz = FloatArray(nGrid)
			rqQw = FloatArray(nGrid) { 1f }
			val rv = precondResampleVec3100Hz(
				raw.tSampleS,
				raw.vx,
				raw.vy,
				raw.vz,
				nGrid,
				hyg.valid,
				hyg.artifactBad,
				sw,
				isPosition = true,
				clockLoss = clockLoss,
			)
			vx = rv.out[0]
			vy = rv.out[1]
			vz = rv.out[2]
			flags = packSingleChannelFlags(rv.chunkOk, rv.bridged, rv.discarded)
			bqFlags = null
		} else {
			val rq = precondResampleQuat100Hz(
				raw.tSampleS,
				raw.qx,
				raw.qy,
				raw.qz,
				raw.qw,
				nGrid,
				hyg.valid,
				hyg.artifactBad,
				sw,
				clockLoss = clockLoss,
			)
			rqQx = rq.qx
			rqQy = rq.qy
			rqQz = rq.qz
			rqQw = rq.qw
			if (raw.isOptical) {
				val rv = precondResampleVec3100Hz(
					raw.tSampleS,
					raw.vx,
					raw.vy,
					raw.vz,
					nGrid,
					hyg.valid,
					hyg.artifactBad,
					sw,
					isPosition = true,
					clockLoss = clockLoss,
				)
				vx = rv.out[0]
				vy = rv.out[1]
				vz = rv.out[2]
				flags = mergeChannelFlags(rq.chunkOk, rq.bridged, rq.discarded, rv.chunkOk, rv.bridged, rv.discarded)
				bqFlags = null
			} else {
				bqFlags = packBqFlags(rq.chunkOk, rq.bridged, rq.discarded)
				if (raw.hasAcceleration) {
					val rv = precondResampleVec3100Hz(
						raw.tSampleAccS,
						raw.vx,
						raw.vy,
						raw.vz,
						nGrid,
						hyg.valid,
						hyg.artifactBad,
						sw,
						isPosition = false,
						clockLoss = clockLoss,
					)
					vx = rv.out[0]
					vy = rv.out[1]
					vz = rv.out[2]
					flags = mergeChannelFlags(rq.chunkOk, rq.bridged, rq.discarded, rv.chunkOk, rv.bridged, rv.discarded)
				} else {
					vx = FloatArray(nGrid)
					vy = FloatArray(nGrid)
					vz = FloatArray(nGrid)
					flags = packSingleChannelFlags(rq.chunkOk, rq.bridged, rq.discarded)
				}
			}
		}

		var anyOk = false
		for (i in 0 until nGrid) {
			if ((flags[i].toInt() and FLAG_CHUNK_OK) != 0) {
				anyOk = true
				break
			}
		}
		return CalibV34PrecondSensor(
			sensorIdx = raw.sensorIdx,
			isOptical = raw.isOptical,
			hasAcceleration = raw.hasAcceleration,
			present = anyOk,
			nGrid = nGrid,
			qx = rqQx,
			qy = rqQy,
			qz = rqQz,
			qw = rqQw,
			vx = vx,
			vy = vy,
			vz = vz,
			omegaMagDps = FloatArray(0),
			flags = flags,
			bqFlags = bqFlags,
			droppedBaseBad = hyg.droppedBaseBad,
			droppedArtifactFault = hyg.droppedArtifactFault,
			validRawCount = hyg.validRawCount,
		)
	}

	/** Re-run R2B on polarity-corrected raw IMU lin_acc and re-merge masks with saved bqFlags. */
	internal fun updateImuLinAcc100Hz(
		sensor: CalibV34PrecondSensor,
		tSampleAccS: DoubleArray,
		axCorr: FloatArray,
		ayCorr: FloatArray,
		azCorr: FloatArray,
		validMask: BooleanArray,
		artifactBad: BooleanArray,
		clockLoss: BooleanArray,
	) {
		val nGrid = sensor.nGrid
		val rv = precondResampleVec3100Hz(
			tSampleAccS,
			axCorr,
			ayCorr,
			azCorr,
			nGrid,
			validMask,
			artifactBad,
			isPosition = false,
			clockLoss = clockLoss,
		)
		val bqf = sensor.bqFlags
		val ckq = BooleanArray(nGrid)
		val bq = BooleanArray(nGrid)
		val dq = BooleanArray(nGrid)
		if (bqf != null && bqf.size == nGrid) {
			for (i in 0 until nGrid) {
				val f = bqf[i].toInt()
				ckq[i] = (f and FLAG_CHUNK_OK) != 0
				bq[i] = (f and FLAG_BRIDGED) != 0
				dq[i] = (f and FLAG_DISCARDED) != 0
			}
		} else {
			for (i in 0 until nGrid) {
				val f = sensor.flags[i].toInt()
				ckq[i] = (f and FLAG_CHUNK_OK) != 0
				bq[i] = (f and FLAG_BRIDGED) != 0
				dq[i] = (f and FLAG_DISCARDED) != 0
			}
		}
		sensor.vx = rv.out[0]
		sensor.vy = rv.out[1]
		sensor.vz = rv.out[2]
		sensor.flags = mergeChannelFlags(ckq, bq, dq, rv.chunkOk, rv.bridged, rv.discarded)
		if (sensor.omegaMagDps.size == nGrid) {
			computeOmegaMagDpsFromQuat(sensor.qx, sensor.qy, sensor.qz, sensor.qw, sensor.flags, sensor.omegaMagDps)
		}
	}

	/**
	 * Estimate 100 Hz pose-free vertical (+Y) accel DC bias via differential gate + 1.5*IQR fence
	 * and subtract [0, appliedY, 0] in-place on polarity-corrected precond streams (`pipeline_r1_r4.py`).
	 * Horizontal X and Z components are never subtracted.
	 */
	internal fun estimateAndApplyVerticalAccelBias(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		daThresh: Double = ACCEL_BIAS_DA_THRESH_MPS2,
		omegaThresh: Double = ACCEL_BIAS_OMEGA_THRESH_DPS,
		minInliersY: Int = ACCEL_BIAS_MIN_INLIERS_Y,
		maxAbsY: Double = ACCEL_BIAS_MAX_ABS_Y_MPS2,
	) {
		val n = precond.nGrid
		val numImu = CalibV34Contracts.NUM_IMU
		for (imuSlot in 0 until numImu) {
			precond.accelBiasAppliedYMps2[imuSlot] = 0.0
			precond.accelBiasReason[imuSlot] = "missing_data"
			precond.accelBiasNQuiet[imuSlot] = 0
			precond.accelBiasNInliersY[imuSlot] = 0
			val ps = precond.sensors[3 + imuSlot] ?: continue
			if (!ps.present || ps.isOptical || !ps.hasAcceleration) continue
			if (polarity.quarantined[imuSlot]) {
				precond.accelBiasReason[imuSlot] = "r4_quarantined"
				continue
			}
			if (n < 2 || ps.vy.size < n || ps.flags.size < n) continue

			val ax = ps.vx
			val ay = ps.vy
			val az = ps.vz
			val qx = ps.qx
			val qy = ps.qy
			val qz = ps.qz
			val qw = ps.qw
			val fl = ps.flags
			val tickOk = BooleanArray(n)
			for (i in 0 until n) {
				val f = fl[i].toInt()
				tickOk[i] = (f and FLAG_OBSERVED) != 0 &&
					(f and FLAG_DERIV_OBS) != 0 &&
					ax[i].isFinite() &&
					ay[i].isFinite() &&
					az[i].isFinite() &&
					qx[i].isFinite() &&
					qy[i].isFinite() &&
					qz[i].isFinite() &&
					qw[i].isFinite()
			}

			var nQuiet = 0
			for (i in 0 until n - 1) {
				if (!tickOk[i] || !tickOk[i + 1]) continue
				val dx = ax[i + 1].toDouble() - ax[i].toDouble()
				val dy = ay[i + 1].toDouble() - ay[i].toDouble()
				val dz = az[i + 1].toDouble() - az[i].toDouble()
				val da = sqrt(dx * dx + dy * dy + dz * dz)
				val om = quatAngleDegAtan2(
					qx[i].toDouble(),
					qy[i].toDouble(),
					qz[i].toDouble(),
					qw[i].toDouble(),
					qx[i + 1].toDouble(),
					qy[i + 1].toDouble(),
					qz[i + 1].toDouble(),
					qw[i + 1].toDouble(),
				) /
					DT_GRID
				if (da <= daThresh && om <= omegaThresh) nQuiet++
			}
			precond.accelBiasNQuiet[imuSlot] = nQuiet
			if (nQuiet < minInliersY) {
				precond.accelBiasReason[imuSlot] = "few_quiet"
				continue
			}

			val quietY = FloatArray(nQuiet)
			var w = 0
			for (i in 0 until n - 1) {
				if (!tickOk[i] || !tickOk[i + 1]) continue
				val dx = ax[i + 1].toDouble() - ax[i].toDouble()
				val dy = ay[i + 1].toDouble() - ay[i].toDouble()
				val dz = az[i + 1].toDouble() - az[i].toDouble()
				val da = sqrt(dx * dx + dy * dy + dz * dz)
				val om = quatAngleDegAtan2(
					qx[i].toDouble(),
					qy[i].toDouble(),
					qz[i].toDouble(),
					qw[i].toDouble(),
					qx[i + 1].toDouble(),
					qy[i + 1].toDouble(),
					qz[i + 1].toDouble(),
					qw[i + 1].toDouble(),
				) /
					DT_GRID
				if (da <= daThresh && om <= omegaThresh) {
					quietY[w++] = ay[i + 1]
				}
			}
			Arrays.sort(quietY, 0, w)
			val q1 = percentileSortedFloat(quietY, w, 25.0)
			val q3 = percentileSortedFloat(quietY, w, 75.0)
			val iqr = q3 - q1
			val lo = q1 - 1.5 * iqr
			val hi = q3 + 1.5 * iqr
			var sumInl = 0.0
			var nInl = 0
			for (k in 0 until w) {
				val v = quietY[k].toDouble()
				if (v in lo..hi) {
					sumInl += v
					nInl++
				}
			}
			precond.accelBiasNInliersY[imuSlot] = nInl
			if (nInl < minInliersY) {
				precond.accelBiasReason[imuSlot] = "few_inliers_y"
				continue
			}
			val bY = sumInl / nInl.toDouble()
			if (!bY.isFinite() || abs(bY) > maxAbsY) {
				precond.accelBiasReason[imuSlot] = "abs_y_exceeds_limit"
				continue
			}
			precond.accelBiasAppliedYMps2[imuSlot] = bY
			precond.accelBiasReason[imuSlot] = "ok"
			for (i in 0 until n) {
				if ((fl[i].toInt() and FLAG_CHUNK_OK) != 0 && ay[i].isFinite()) {
					ay[i] = (ay[i].toDouble() - bY).toFloat()
				}
			}
		}
	}

	private fun percentileSortedFloat(sorted: FloatArray, count: Int, pct: Double): Double {
		if (count <= 0) return 0.0
		if (count == 1) return sorted[0].toDouble()
		val pos = (pct / 100.0) * (count - 1).toDouble()
		val lo = floor(pos).toInt().coerceIn(0, count - 1)
		val hi = min(count - 1, lo + 1)
		val frac = pos - lo.toDouble()
		return sorted[lo].toDouble() + frac * (sorted[hi].toDouble() - sorted[lo].toDouble())
	}

	/**
	 * Precompute controller 3DoF/glide-back tracking loss as a boolean hygiene mask
	 * (`pipeline_r1_r4._detect_ctrl_glide_mask_r4`). Returns Pair(keep, nFlagged) where
	 * `true` = clean, `false` = glide fault. Native lin_vel_mps never enters solver kinematics.
	 */
	internal fun detectCtrlGlideMaskR4(
		precond: CalibV34PrecondResult,
		sensorIdx: Int,
		raw: CalibV34RawSingleSensor,
		dvThreshMps: Double = 0.35,
		ratioThresh: Double = 1.5,
		minDispM: Double = 0.06,
		reacqWindowS: Double = 2.0,
		padS: Double = 0.35,
	): Pair<BooleanArray, Int> {
		val n = precond.nGrid
		val keep = BooleanArray(n) { true }
		val lvxRaw = raw.linVelX ?: return Pair(keep, 0)
		val lvyRaw = raw.linVelY ?: return Pair(keep, 0)
		val lvzRaw = raw.linVelZ ?: return Pair(keep, 0)
		val tsRaw = raw.tSampleS
		val upd = raw.updated
		val geom = precond.sensors[sensorIdx] ?: return Pair(keep, 0)
		if (n < 2 || geom.vx.size < n || geom.flags.size < n) return Pair(keep, 0)

		var nUpd = 0
		for (i in 0 until raw.nRaw) {
			if (upd[i] && tsRaw[i].isFinite() && lvxRaw[i].isFinite() && lvyRaw[i].isFinite() && lvzRaw[i].isFinite()) {
				nUpd++
			}
		}
		if (nUpd < 20) return Pair(keep, 0)

		val tIdx = IntArray(nUpd)
		var w = 0
		for (i in 0 until raw.nRaw) {
			if (upd[i] && tsRaw[i].isFinite() && lvxRaw[i].isFinite() && lvyRaw[i].isFinite() && lvzRaw[i].isFinite()) {
				tIdx[w++] = i
			}
		}
		sortRawIdxByTime(tIdx, w, tsRaw)
		var uCnt = 1
		for (k in 1 until w) {
			if (tsRaw[tIdx[k]] - tsRaw[tIdx[uCnt - 1]] > 1e-6) {
				tIdx[uCnt++] = tIdx[k]
			}
		}
		val tU = DoubleArray(uCnt)
		val lvUx = FloatArray(uCnt)
		val lvUy = FloatArray(uCnt)
		val lvUz = FloatArray(uCnt)
		for (k in 0 until uCnt) {
			val r = tIdx[k]
			tU[k] = tsRaw[r]
			lvUx[k] = lvxRaw[r]
			lvUy[k] = lvyRaw[r]
			lvUz[k] = lvzRaw[r]
		}

		val win = max(5, round(0.11 / DT_GRID).toInt())
		val lvSmX = interpAndBoxSmoothNearest(n, tU, lvUx, uCnt, win)
		val lvSmY = interpAndBoxSmoothNearest(n, tU, lvUy, uCnt, win)
		val lvSmZ = interpAndBoxSmoothNearest(n, tU, lvUz, uCnt, win)

		val px = geom.vx
		val py = geom.vy
		val pz = geom.vz
		val fl = geom.flags
		val ck = BooleanArray(n) { i ->
			(fl[i].toInt() and FLAG_CHUNK_OK) != 0 && px[i].isFinite() && py[i].isFinite() && pz[i].isFinite()
		}
		val half = max(2, round(0.05 / DT_GRID).toInt())
		val inv2h = 1.0 / (2.0 * half * DT_GRID)
		val dv = FloatArray(n)
		val rawBad = BooleanArray(n)
		val inReacq = BooleanArray(n)
		if (reacqWindowS > 0.0 && n > 1) {
			val reacqTicks = floor(reacqWindowS / DT_GRID + 1e-9).toInt()
			for (i in 1 until n) {
				if (!ck[i - 1] && ck[i] && i * DT_GRID > 0.5) {
					val hi = min(n - 1, i + reacqTicks)
					for (g in i..hi) inReacq[g] = true
				}
			}
		}
		val rawReacqBad = BooleanArray(n)
		if (n > 2 * half) {
			for (i in half until n - half) {
				if (!(ck[i - half] && ck[i + half] && ck[i])) continue
				val dpx = (px[i + half].toDouble() - px[i - half].toDouble()) * inv2h
				val dpy = (py[i + half].toDouble() - py[i - half].toDouble()) * inv2h
				val dpz = (pz[i + half].toDouble() - pz[i - half].toDouble()) * inv2h
				val lx = lvSmX[i].toDouble()
				val ly = lvSmY[i].toDouble()
				val lz = lvSmZ[i].toDouble()
				val ex = dpx - lx
				val ey = dpy - ly
				val ez = dpz - lz
				val dvi = sqrt(ex * ex + ey * ey + ez * ez)
				val dpn = sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
				val lvn = sqrt(lx * lx + ly * ly + lz * lz)
				dv[i] = dvi.toFloat()
				if (dvi > dvThreshMps && dpn > ratioThresh * lvn + 0.15) rawBad[i] = true
				if (inReacq[i] && dvi > dvThreshMps) rawReacqBad[i] = true
			}
		}

		val runOk = BooleanArray(n)
		markRunsAboveMinDisp(rawBad, dv, DT_GRID, minDispM, runOk)
		markRunsAboveMinDisp(rawReacqBad, dv, DT_GRID, minDispM, runOk)
		var anyRun = false
		for (v in runOk) {
			if (v) {
				anyRun = true
				break
			}
		}
		if (!anyRun) return Pair(keep, 0)
		val padN = max(1, round(padS / DT_GRID).toInt())
		var flagged = 0
		for (i in 0 until n) {
			val lo = max(0, i - padN)
			val hi = min(n - 1, i + padN)
			var bad = false
			for (g in lo..hi) {
				if (runOk[g]) {
					bad = true
					break
				}
			}
			if (bad) {
				keep[i] = false
				flagged++
			}
		}
		return Pair(keep, flagged)
	}

	/** Load L/R controller raw streams briefly to populate `ctrlFaultKeepL/R` on [precond]. */
	internal fun populateCtrlGlideMasksR4(
		precond: CalibV34PrecondResult,
		source: CalibV34RawSensorSource,
	) {
		val n = precond.nGrid
		val rawL = source.loadSensor(S_L_CTRL)
		if (rawL != null) {
			val (kl, fl) = detectCtrlGlideMaskR4(precond, S_L_CTRL, rawL)
			precond.ctrlFaultKeepL = kl
			precond.ctrlFaultFlaggedCountL = fl
		} else {
			precond.ctrlFaultKeepL = BooleanArray(n) { true }
			precond.ctrlFaultFlaggedCountL = 0
		}
		val rawR = source.loadSensor(S_R_CTRL)
		if (rawR != null) {
			val (kr, fr) = detectCtrlGlideMaskR4(precond, S_R_CTRL, rawR)
			precond.ctrlFaultKeepR = kr
			precond.ctrlFaultFlaggedCountR = fr
		} else {
			precond.ctrlFaultKeepR = BooleanArray(n) { true }
			precond.ctrlFaultFlaggedCountR = 0
		}
	}

	private fun sortRawIdxByTime(idx: IntArray, count: Int, ts: DoubleArray) {
		// In-place iterative quicksort on indices to avoid boxing Comparator allocations
		if (count <= 1) return
		val stackLo = IntArray(64)
		val stackHi = IntArray(64)
		var sp = 0
		stackLo[sp] = 0
		stackHi[sp] = count - 1
		sp++
		while (sp > 0) {
			sp--
			var lo = stackLo[sp]
			var hi = stackHi[sp]
			while (lo < hi) {
				val pivot = ts[idx[(lo + hi) ushr 1]]
				var i = lo
				var j = hi
				while (i <= j) {
					while (ts[idx[i]] < pivot) i++
					while (ts[idx[j]] > pivot) j--
					if (i <= j) {
						val tmp = idx[i]
						idx[i] = idx[j]
						idx[j] = tmp
						i++
						j--
					}
				}
				if (j - lo < hi - i) {
					if (i < hi) {
						stackLo[sp] = i
						stackHi[sp] = hi
						sp++
					}
					hi = j
				} else {
					if (lo < j) {
						stackLo[sp] = lo
						stackHi[sp] = j
						sp++
					}
					lo = i
				}
			}
		}
	}

	private fun interpAndBoxSmoothNearest(
		n: Int,
		tU: DoubleArray,
		vU: FloatArray,
		uCnt: Int,
		win: Int,
	): FloatArray {
		val g = FloatArray(n)
		var k = 0
		val tFirst = tU[0]
		val tLast = tU[uCnt - 1]
		for (i in 0 until n) {
			val ti = i * DT_GRID
			if (ti <= tFirst) {
				g[i] = vU[0]
			} else if (ti >= tLast) {
				g[i] = vU[uCnt - 1]
			} else {
				while (k + 1 < uCnt - 1 && tU[k + 1] <= ti) k++
				val dt = tU[k + 1] - tU[k]
				val a = if (dt > 0.0) (ti - tU[k]) / dt else 0.0
				g[i] = (vU[k].toDouble() + a * (vU[k + 1].toDouble() - vU[k].toDouble())).toFloat()
			}
		}
		// Match scipy.ndimage.uniform_filter1d(size=win, mode="nearest")
		val origin = -(win / 2)
		val out = FloatArray(n)
		val invW = 1.0 / win.toDouble()
		for (i in 0 until n) {
			var s = 0.0
			for (off in 0 until win) {
				val j = (i + origin + off).coerceIn(0, n - 1)
				s += g[j].toDouble()
			}
			out[i] = (s * invW).toFloat()
		}
		return out
	}

	private fun markRunsAboveMinDisp(
		mask: BooleanArray,
		dv: FloatArray,
		dtS: Double,
		minDispM: Double,
		out: BooleanArray,
	) {
		val n = mask.size
		var i = 0
		while (i < n) {
			if (!mask[i]) {
				i++
				continue
			}
			val s = i
			var sumDv = 0.0
			while (i < n && mask[i]) {
				sumDv += dv[i].toDouble()
				i++
			}
			if (sumDv * dtS >= minDispM) {
				for (g in s until i) out[g] = true
			}
		}
	}

	internal fun detectRawValidMask(
		raw: CalibV34RawSingleSensor,
		isHead: Boolean = false,
	): RawHygieneResult {
		val n = raw.nRaw
		val structOk = BooleanArray(n)
		val tS = raw.tSampleS
		val age = raw.ageMs
		val qx = raw.qx
		val qy = raw.qy
		val qz = raw.qz
		val qw = raw.qw
		for (i in 0 until n) {
			val a = age[i].toDouble()
			val x = qx[i].toDouble()
			val y = qy[i].toDouble()
			val z = qz[i].toDouble()
			val w = qw[i].toDouble()
			if (raw.connected[i] &&
				!raw.pauseTracking[i] &&
				a.isFinite() &&
				a > -0.5 &&
				tS[i].isFinite() &&
				x.isFinite() &&
				y.isFinite() &&
				z.isFinite() &&
				w.isFinite()
			) {
				val qn = sqrt(x * x + y * y + z * z + w * w)
				structOk[i] = abs(qn - 1.0) <= QUAT_NORM_TOL
			}
		}
		return if (raw.isOptical) {
			detectOpticalValidMask(raw, structOk, isHead)
		} else {
			detectImuValidMask(raw, structOk)
		}
	}

	private fun detectOpticalValidMask(
		raw: CalibV34RawSingleSensor,
		structOk: BooleanArray,
		isHead: Boolean,
	): RawHygieneResult {
		val n = raw.nRaw
		val tS = raw.tSampleS
		val age = raw.ageMs
		val px = raw.vx
		val py = raw.vy
		val pz = raw.vz
		val qx = raw.qx
		val qy = raw.qy
		val qz = raw.qz
		val qw = raw.qw
		val baseOk = BooleanArray(n)
		var baseBadCnt = 0
		for (i in 0 until n) {
			val pFin = px[i].isFinite() && py[i].isFinite() && pz[i].isFinite()
			val sOk = structOk[i] && pFin
			structOk[i] = sOk
			val bOk = sOk && age[i].toDouble() <= MAX_AGE_MS
			baseOk[i] = bOk
			if (!bOk) baseBadCnt++
		}

		val freeze = BooleanArray(n)
		if (n >= 2) {
			var i = 0
			while (i < n - 1) {
				if (sameOptSample(px, py, pz, qx, qy, qz, qw, baseOk, i)) {
					val s = i
					while (i < n - 1 && sameOptSample(px, py, pz, qx, qy, qz, qw, baseOk, i)) {
						i++
					}
					val e = i
					if (tS[e] - tS[s] > FREEZE_MIN_S) {
						val target = tS[s] + FREEZE_MIN_S
						var cut = s
						while (cut <= e && tS[cut] <= target) cut++
						val startF = max(s + 1, cut)
						for (k in startF..e) freeze[k] = true
					}
				} else {
					i++
				}
			}
		}

		val isV2 = raw.angVelX != null && raw.linVelX != null
		val cand = BooleanArray(n)
		if (isV2) {
			val lvx = raw.linVelX
			val lvy = raw.linVelY!!
			val lvz = raw.linVelZ!!
			val avx = raw.angVelX
			val avy = raw.angVelY!!
			val avz = raw.angVelZ!!
			for (i in 0 until n) {
				val velOk = lvx[i].isFinite() &&
					lvy[i].isFinite() &&
					lvz[i].isFinite() &&
					avx[i].isFinite() &&
					avy[i].isFinite() &&
					avz[i].isFinite()
				cand[i] = baseOk[i] && !freeze[i] && raw.updated[i] && velOk
			}
		} else {
			val eligible = BooleanArray(n) { baseOk[it] && !freeze[it] }
			val fresh = dedupStrictTimeIndices(tS, eligible)
			for (k in 0 until fresh.count) cand[fresh.idx[k]] = true
		}

		var jump = BooleanArray(n)
		var dropHandRot = false
		val ded = dedupStrictTimeIndices(tS, cand)
		if (ded.count >= 2) {
			val isHand = raw.sensorIdx == S_L_CTRL || raw.sensorIdx == S_R_CTRL
			if (isHand) {
				dropHandRot = detectHandOpticalJumps(raw, ded, jump)
				var anyJump = false
				for (i in 0 until n) {
					if (jump[i]) {
						anyJump = true
						break
					}
				}
				if (anyJump) {
					jump = padMaskTime(tS, jump, OPT_JUMP_PAD_S)
				}
			} else {
				val vLim = if (isHead) OPT_JUMP_V_HEAD else OPT_JUMP_V_HAND
				val omLim = if (isHead) OPT_JUMP_OM_HEAD_DPS else OPT_JUMP_OM_HAND_DPS
				var anyJump = false
				for (k in 0 until ded.count - 1) {
					val i0 = ded.idx[k]
					val i1 = ded.idx[k + 1]
					val dt = ded.tU[k + 1] - ded.tU[k]
					val dx = px[i1].toDouble() - px[i0].toDouble()
					val dy = py[i1].toDouble() - py[i0].toDouble()
					val dz = pz[i1].toDouble() - pz[i0].toDouble()
					val v = sqrt(dx * dx + dy * dy + dz * dz) / dt
					val om = quatAngleDegAtan2(
						qx[i0].toDouble(),
						qy[i0].toDouble(),
						qz[i0].toDouble(),
						qw[i0].toDouble(),
						qx[i1].toDouble(),
						qy[i1].toDouble(),
						qz[i1].toDouble(),
						qw[i1].toDouble(),
					) /
						dt
					if (v > vLim || om > omLim) {
						jump[i1] = true
						anyJump = true
					}
				}
				if (anyJump) {
					jump = padMaskTime(tS, jump, OPT_JUMP_PAD_S)
				}
			}
		}

		val valid = BooleanArray(n)
		val artifactBad = BooleanArray(n)
		var faultCnt = 0
		var validCnt = 0
		for (i in 0 until n) {
			val v = cand[i] && !jump[i]
			val bad = !(structOk[i] && !freeze[i] && !jump[i])
			valid[i] = v
			artifactBad[i] = bad
			if (v) validCnt++
			if (bad) faultCnt++
		}
		return RawHygieneResult(valid, artifactBad, baseBadCnt, faultCnt, validCnt, dropHandRot)
	}

	private fun detectHandOpticalJumps(
		raw: CalibV34RawSingleSensor,
		ded: DedupResult,
		outJump: BooleanArray,
	): Boolean {
		val n = raw.nRaw
		val px = raw.vx
		val py = raw.vy
		val pz = raw.vz
		val qx = raw.qx
		val qy = raw.qy
		val qz = raw.qz
		val qw = raw.qw
		val validPairCount = ded.count - 1
		val rotJump = if (raw.hasRotation) BooleanArray(n) else null
		var rotJumpCount = 0
		for (k in 0 until validPairCount) {
			val i0 = ded.idx[k]
			val i1 = ded.idx[k + 1]
			val dt = ded.tU[k + 1] - ded.tU[k]
			val dx = px[i1].toDouble() - px[i0].toDouble()
			val dy = py[i1].toDouble() - py[i0].toDouble()
			val dz = pz[i1].toDouble() - pz[i0].toDouble()
			val v = sqrt(dx * dx + dy * dy + dz * dz) / dt
			if (v > OPT_JUMP_V_HAND) {
				outJump[i1] = true
			}
			if (rotJump != null) {
				val om = quatAngleDegAtan2(
					qx[i0].toDouble(),
					qy[i0].toDouble(),
					qz[i0].toDouble(),
					qw[i0].toDouble(),
					qx[i1].toDouble(),
					qy[i1].toDouble(),
					qz[i1].toDouble(),
					qw[i1].toDouble(),
				) /
					dt
				if (om > OPT_JUMP_OM_HAND_DPS) {
					rotJump[i1] = true
					rotJumpCount++
				}
			}
		}
		val dropHandRot = rotJump != null && rotJumpCount > max(10, validPairCount / 4)
		if (rotJump != null && !dropHandRot && rotJumpCount > 0) {
			for (i in 0 until n) {
				if (rotJump[i]) outJump[i] = true
			}
		}
		return dropHandRot
	}

	private fun sameQuatSignInvariant(
		x1: Float,
		y1: Float,
		z1: Float,
		w1: Float,
		x2: Float,
		y2: Float,
		z2: Float,
		w2: Float,
	): Boolean = (x1 == x2 && y1 == y2 && z1 == z2 && w1 == w2) ||
		(x1 == -x2 && y1 == -y2 && z1 == -z2 && w1 == -w2)

	private fun sameOptSample(
		px: FloatArray,
		py: FloatArray,
		pz: FloatArray,
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		baseOk: BooleanArray,
		i: Int,
	): Boolean {
		val j = i + 1
		return baseOk[j] &&
			baseOk[i] &&
			px[j] == px[i] &&
			py[j] == py[i] &&
			pz[j] == pz[i] &&
			sameQuatSignInvariant(qx[j], qy[j], qz[j], qw[j], qx[i], qy[i], qz[i], qw[i])
	}

	private fun detectImuValidMask(
		raw: CalibV34RawSingleSensor,
		structOk: BooleanArray,
	): RawHygieneResult {
		val n = raw.nRaw
		val age = raw.ageMs
		val baseOk = BooleanArray(n)
		for (i in 0 until n) {
			baseOk[i] = structOk[i] && age[i].toDouble() <= MAX_AGE_MS
		}

		val accBad = BooleanArray(n)
		if (raw.hasAcceleration) {
			val ax = raw.vx
			val ay = raw.vy
			val az = raw.vz
			val aAge = raw.accelAgeMs ?: age
			val tSa = raw.tSampleAccS
			val flatClip = BooleanArray(n)
			val impactSeed = BooleanArray(n)
			var anyImpact = false
			for (i in 0 until n) {
				val aa = aAge[i].toDouble()
				val x = ax[i].toDouble()
				val y = ay[i].toDouble()
				val z = az[i].toDouble()
				val aOk = x.isFinite() && y.isFinite() && z.isFinite() && aa.isFinite() && aa > -0.5 && tSa[i].isFinite()
				structOk[i] = structOk[i] && aOk
				val bOk = baseOk[i] && aOk && aa <= MAX_AGE_MS
				baseOk[i] = bOk
				if (bOk) {
					val amag = sqrt(x * x + y * y + z * z)
					if (amag > IMU_FLATCLIP_MPS2) flatClip[i] = true
					if (amag > IMU_IMPACT_MPS2) {
						impactSeed[i] = true
						anyImpact = true
					}
				}
			}
			val dedA = dedupStrictTimeIndices(tSa, baseOk)
			if (dedA.count >= 3) {
				for (k in 1 until dedA.count - 1) {
					val i0 = dedA.idx[k - 1]
					val i1 = dedA.idx[k]
					val i2 = dedA.idx[k + 1]
					val d01x = ax[i1].toDouble() - ax[i0].toDouble()
					val d01y = ay[i1].toDouble() - ay[i0].toDouble()
					val d01z = az[i1].toDouble() - az[i0].toDouble()
					val d12x = ax[i2].toDouble() - ax[i1].toDouble()
					val d12y = ay[i2].toDouble() - ay[i1].toDouble()
					val d12z = az[i2].toDouble() - az[i1].toDouble()
					val am = sqrt(
						ax[i1].toDouble() *
							ax[i1].toDouble() +
							ay[i1].toDouble() *
							ay[i1].toDouble() +
							az[i1].toDouble() *
							az[i1].toDouble(),
					)
					if (sqrt(d01x * d01x + d01y * d01y + d01z * d01z) < 1e-4 &&
						sqrt(d12x * d12x + d12y * d12y + d12z * d12z) < 1e-4 &&
						am > IMU_RAIL_MPS2
					) {
						flatClip[i1] = true
					}
				}
			}
			val impact = if (anyImpact) padMaskTime(tSa, impactSeed, IMPACT_PAD_S) else impactSeed
			for (i in 0 until n) {
				accBad[i] = flatClip[i] || impact[i]
			}
		}

		val valid = BooleanArray(n)
		val artifactBad = BooleanArray(n)
		var baseBadCnt = 0
		var faultCnt = 0
		var validCnt = 0
		for (i in 0 until n) {
			if (!baseOk[i]) baseBadCnt++
			val v = baseOk[i] && !accBad[i]
			val bad = !(structOk[i] && !accBad[i])
			valid[i] = v
			artifactBad[i] = bad
			if (v) validCnt++
			if (bad) faultCnt++
		}
		return RawHygieneResult(valid, artifactBad, baseBadCnt, faultCnt, validCnt)
	}

	private fun quatMat3Elem(qx: Double, qy: Double, qz: Double, qw: Double, c: Int): Double {
		val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		val inv = if (n > 1e-12) 1.0 / n else 1.0
		val ux = qx * inv
		val uy = qy * inv
		val uz = qz * inv
		val uw = qw * inv
		return when (c) {
			0 -> 1.0 - 2.0 * (uy * uy + uz * uz)
			1 -> 2.0 * (ux * uy - uz * uw)
			2 -> 2.0 * (ux * uz + uy * uw)
			3 -> 2.0 * (ux * uy + uz * uw)
			4 -> 1.0 - 2.0 * (ux * ux + uz * uz)
			5 -> 2.0 * (uy * uz - ux * uw)
			6 -> 2.0 * (ux * uz - uy * uw)
			7 -> 2.0 * (uy * uz + ux * uw)
			else -> 1.0 - 2.0 * (ux * ux + uy * uy)
		}
	}

	private fun padMaskTime(tS: DoubleArray, bad: BooleanArray, padS: Double): BooleanArray {
		if (padS <= 0.0) return bad
		val n = tS.size
		var nBad = 0
		for (i in 0 until n) {
			if (bad[i] && tS[i].isFinite()) nBad++
		}
		if (nBad == 0) return bad
		val tBad = DoubleArray(nBad)
		var w = 0
		for (i in 0 until n) {
			if (bad[i] && tS[i].isFinite()) tBad[w++] = tS[i]
		}
		IkMath.sortInPlace(tBad, nBad)
		val lo = DoubleArray(nBad)
		val hi = DoubleArray(nBad)
		var nInt = 0
		lo[0] = tBad[0] - padS
		hi[0] = tBad[0] + padS
		for (k in 1 until nBad) {
			val a = tBad[k] - padS
			val b = tBad[k] + padS
			if (a <= hi[nInt]) {
				if (b > hi[nInt]) hi[nInt] = b
			} else {
				nInt++
				lo[nInt] = a
				hi[nInt] = b
			}
		}
		nInt++
		val out = bad.copyOf()
		for (i in 0 until n) {
			if (out[i]) continue
			val ti = tS[i]
			if (!ti.isFinite()) continue
			// Binary search for largest interval with lo[m] <= ti
			var l = 0
			var r = nInt - 1
			var pos = -1
			while (l <= r) {
				val mid = (l + r) ushr 1
				if (lo[mid] <= ti) {
					pos = mid
					l = mid + 1
				} else {
					r = mid - 1
				}
			}
			if (pos >= 0 && ti <= hi[pos]) out[i] = true
		}
		return out
	}

	/**
	 * Packets whose only defect is a missing sample clock (`r2_precond._missing_timestamp_only`).
	 * Clock loss alone splits native filter support without acting as a hard fault.
	 */
	internal fun computeClockLoss(raw: CalibV34RawSingleSensor): BooleanArray {
		val n = raw.nRaw
		val out = BooleanArray(n)
		val tS = raw.tSampleS
		val qx = raw.qx
		val qy = raw.qy
		val qz = raw.qz
		val qw = raw.qw
		val isOpt = raw.isOptical
		val hasAcc = !isOpt && raw.hasAcceleration
		val impPad = if (hasAcc) {
			val seed = BooleanArray(n)
			var anyImp = false
			for (i in 0 until n) {
				val ax = raw.vx[i].toDouble()
				val ay = raw.vy[i].toDouble()
				val az = raw.vz[i].toDouble()
				if (ax.isFinite() && ay.isFinite() && az.isFinite() && sqrt(ax * ax + ay * ay + az * az) > IMU_IMPACT_MPS2) {
					seed[i] = true
					anyImp = true
				}
			}
			if (anyImp) padMaskTime(raw.tSampleAccS, seed, IMPACT_PAD_S) else seed
		} else {
			null
		}
		for (i in 0 until n) {
			if (!raw.connected[i] || raw.pauseTracking[i]) continue
			val x = qx[i].toDouble()
			val y = qy[i].toDouble()
			val z = qz[i].toDouble()
			val w = qw[i].toDouble()
			if (!x.isFinite() || !y.isFinite() || !z.isFinite() || !w.isFinite()) continue
			if (abs(sqrt(x * x + y * y + z * z + w * w) - 1.0) > QUAT_NORM_TOL) continue
			var missing = !tS[i].isFinite()
			val sound: Boolean
			if (isOpt) {
				sound = raw.vx[i].isFinite() && raw.vy[i].isFinite() && raw.vz[i].isFinite()
			} else if (hasAcc) {
				missing = missing || !raw.tSampleAccS[i].isFinite()
				val ax = raw.vx[i].toDouble()
				val ay = raw.vy[i].toDouble()
				val az = raw.vz[i].toDouble()
				val am = if (ax.isFinite() && ay.isFinite() && az.isFinite()) sqrt(ax * ax + ay * ay + az * az) else Double.NaN
				sound = am.isFinite() && am <= IMU_IMPACT_MPS2 && !impPad!![i]
			} else {
				sound = true
			}
			if (sound && missing) out[i] = true
		}
		return out
	}

	private fun dedupStrictTimeIndices(tS: DoubleArray, validMask: BooleanArray): DedupResult {
		val n = tS.size
		var cnt = 0
		for (i in 0 until n) {
			if (validMask[i] && tS[i].isFinite()) cnt++
		}
		if (cnt == 0) return DedupResult(IntArray(0), DoubleArray(0), 0)
		val idx = IntArray(cnt)
		var w = 0
		for (i in 0 until n) {
			if (validMask[i] && tS[i].isFinite()) idx[w++] = i
		}
		return enforceMinDt(idx, w, tS)
	}

	private fun enforceMinDt(idx: IntArray, rawCount: Int, tS: DoubleArray): DedupResult {
		val tU = DoubleArray(rawCount)
		for (k in 0 until rawCount) tU[k] = tS[idx[k]]
		if (rawCount <= 1) return DedupResult(idx, tU, rawCount)
		var allOk = true
		for (k in 1 until rawCount) {
			if (tU[k] - tU[k - 1] < MIN_DT_S) {
				allOk = false
				break
			}
		}
		if (allOk) return DedupResult(idx, tU, rawCount)
		var w = 1
		var lastT = tU[0]
		for (k in 1 until rawCount) {
			val ti = tU[k]
			if (ti - lastT >= MIN_DT_S) {
				idx[w] = idx[k]
				tU[w] = ti
				lastT = ti
				w++
			}
		}
		return DedupResult(idx, tU, w)
	}

	private fun buildHardFaultMask(artifactBad: BooleanArray, clockLoss: BooleanArray?): BooleanArray {
		if (clockLoss == null) return artifactBad
		val n = artifactBad.size
		return BooleanArray(n) { artifactBad[it] && !clockLoss[it] }
	}

	private fun blockHardFaultTicks(
		tRaw: DoubleArray,
		hardFault: BooleanArray,
		observed: BooleanArray,
		repairable: BooleanArray,
	) {
		val nGrid = observed.size
		var nBad = 0
		for (r in hardFault.indices) {
			if (hardFault[r] && tRaw[r].isFinite()) nBad++
		}
		if (nBad == 0) return
		val tBad = DoubleArray(nBad)
		var w = 0
		for (r in hardFault.indices) {
			if (hardFault[r] && tRaw[r].isFinite()) tBad[w++] = tRaw[r]
		}
		IkMath.sortInPlace(tBad, nBad)
		val thresh = 0.75 * DT_GRID
		var k = 0
		for (g in 0 until nGrid) {
			val tg = g * DT_GRID
			while (k < nBad - 1 && tBad[k] < tg) k++
			val d0 = abs(tBad[k] - tg)
			val d1 = if (k > 0) abs(tBad[k - 1] - tg) else d0
			if (min(d0, d1) <= thresh) {
				observed[g] = false
				repairable[g] = false
			}
		}
	}

	private fun pickNearestIslandTick(tU: DoubleArray, s: Int, e: Int): Pair<Int, Int> {
		var bestJ = s
		var bestErr = Double.POSITIVE_INFINITY
		for (k in s until e) {
			val gp = tU[k] * GRID_HZ
			val err = abs(gp - Math.rint(gp))
			if (err < bestErr) {
				bestErr = err
				bestJ = k
			}
		}
		val i0 = round(tU[bestJ] * GRID_HZ).toInt()
		return Pair(bestJ, i0)
	}

	private fun findSplitFlags(
		ded: DedupResult,
		medDt: Double,
		hardFault: BooleanArray,
		clockLoss: BooleanArray?,
		maxGapS: Double,
		hardOut: BooleanArray,
		splitOut: BooleanArray,
	) {
		val nRaw = hardFault.size
		val badCs = IntArray(nRaw + 1)
		for (r in 0 until nRaw) badCs[r + 1] = badCs[r] + (if (hardFault[r]) 1 else 0)
		var anyLost = false
		var lostCs: IntArray? = null
		if (clockLoss != null) {
			for (v in clockLoss) {
				if (v) {
					anyLost = true
					break
				}
			}
			if (anyLost) {
				val lcs = IntArray(nRaw + 1)
				for (r in 0 until nRaw) lcs[r + 1] = lcs[r] + (if (clockLoss[r]) 1 else 0)
				lostCs = lcs
			}
		}
		val gapTh = min(0.95 * MAX_BRIDGE_S, max(2.5 * medDt, 0.045))
		for (k in 0 until ded.count - 1) {
			val dt = ded.tU[k + 1] - ded.tU[k]
			val r0 = ded.idx[k]
			val r1 = ded.idx[k + 1]
			val fault = (badCs[r1 + 1] - badCs[r0]) > 0
			val hard = fault || dt > maxGapS + 1e-9
			val lost = lostCs != null && (lostCs[r1 + 1] - lostCs[r0]) > 0
			hardOut[k] = hard
			splitOut[k] = hard || dt > gapTh || lost
		}
	}

	private fun computePchipSlopes(
		tU: DoubleArray,
		s: Int,
		mKnots: Int,
		y: DoubleArray,
		dOut: DoubleArray,
	) {
		if (mKnots <= 1) {
			if (mKnots == 1) dOut[0] = 0.0
			return
		}
		if (mKnots == 2) {
			val slope = (y[1] - y[0]) / max(tU[s + 1] - tU[s], 1e-12)
			dOut[0] = slope
			dOut[1] = slope
			return
		}
		var hPrev = max(tU[s + 1] - tU[s], 1e-12)
		var mkPrev = (y[1] - y[0]) / hPrev
		val h0 = hPrev
		val mk0 = mkPrev
		val h1Init = max(tU[s + 2] - tU[s + 1], 1e-12)
		val mk1Init = (y[2] - y[1]) / h1Init
		dOut[0] = pchipEdgeSlope(h0, h1Init, mk0, mk1Init)

		var hCur = h1Init
		var mkCur = mk1Init
		for (k in 1 until mKnots - 1) {
			if (k > 1) {
				hPrev = hCur
				mkPrev = mkCur
				hCur = max(tU[s + k + 1] - tU[s + k], 1e-12)
				mkCur = (y[k + 1] - y[k]) / hCur
			}
			if (mkPrev == 0.0 || mkCur == 0.0 || sign(mkPrev) != sign(mkCur)) {
				dOut[k] = 0.0
			} else {
				val w1 = 2.0 * hCur + hPrev
				val w2 = hCur + 2.0 * hPrev
				dOut[k] = (w1 + w2) / (w1 / mkPrev + w2 / mkCur)
			}
		}
		dOut[mKnots - 1] = pchipEdgeSlope(hCur, hPrev, mkCur, mkPrev)
	}

	private fun pchipEdgeSlope(h0: Double, h1: Double, mk0: Double, mk1: Double): Double {
		var d = ((2.0 * h0 + h1) * mk0 - h0 * mk1) / (h0 + h1)
		if (sign(d) != sign(mk0)) {
			d = 0.0
		} else if (sign(mk0) != sign(mk1) && abs(d) > abs(3.0 * mk0)) {
			d = 3.0 * mk0
		}
		return d
	}

	private fun evalPchipAtKnot(
		tU: DoubleArray,
		s: Int,
		y: DoubleArray,
		d: DoubleArray,
		tj: Double,
		k: Int,
	): Double {
		val tk = tU[s + k]
		val h = tU[s + k + 1] - tk
		if (h <= 0.0) return y[k]
		val u = ((tj - tk) / h).coerceIn(0.0, 1.0)
		val om = 1.0 - u
		val om2 = om * om
		val u2 = u * u
		val h00 = (1.0 + 2.0 * u) * om2
		val h10 = u * om2
		val h01 = u2 * (3.0 - 2.0 * u)
		val h11 = u2 * (u - 1.0)
		return h00 * y[k] + h10 * h * d[k] + h01 * y[k + 1] + h11 * h * d[k + 1]
	}

	private fun resampleChunkChannelPchipTiled(
		tU: DoubleArray,
		s: Int,
		mKnots: Int,
		yChunk: DoubleArray,
		i0: Int,
		i1: Int,
		mFactor: Int,
		hFir: DoubleArray,
		tileBuf: DoubleArray,
		sw: SplineWorkspace,
		dst: FloatArray,
		dstOff: Int,
	) {
		val nOut = i1 - i0
		sw.ensure(mKnots)
		val slopes = sw.m2
		computePchipSlopes(tU, s, mKnots, yChunk, slopes)
		val tMin = tU[s]
		val tMax = tU[s + mKnots - 1]
		if (nOut == 1) {
			val tq = (i0 * DT_GRID).coerceIn(tMin, tMax)
			var k = 0
			while (k + 1 < mKnots - 1 && tU[s + k + 1] <= tq) k++
			dst[dstOff] = evalPchipAtKnot(tU, s, yChunk, slopes, tq, k).toFloat()
			return
		}
		val fsM = mFactor * GRID_HZ
		val invFsM = 1.0 / fsM
		val tStart = i0 * DT_GRID
		val nIn = (nOut - 1) * mFactor + 1
		val halfL = (hFir.size - 1) / 2
		val taps = hFir.size

		val t0Clamped = tStart.coerceIn(tMin, tMax)
		var k0 = 0
		while (k0 + 1 < mKnots - 1 && tU[s + k0 + 1] <= t0Clamped) k0++
		val x0 = evalPchipAtKnot(tU, s, yChunk, slopes, t0Clamped, k0)
		val tLClamped = (tStart + (nIn - 1) * invFsM).coerceIn(tMin, tMax)
		var kL = mKnots - 2
		while (kL > 0 && tU[s + kL] > tLClamped) kL--
		val xLast = evalPchipAtKnot(tU, s, yChunk, slopes, tLClamped, kL)
		val slopeEnd = if (nIn > 1) (xLast - x0) / (nIn - 1).toDouble() else 0.0

		var kStart = 0
		var knotHint = 0
		while (kStart < nOut) {
			val kEnd = min(nOut, kStart + TILE_OUT_SAMPLES)
			val jLo = max(0, kStart * mFactor - halfL)
			val jHi = min(nIn - 1, (kEnd - 1) * mFactor + halfL)
			var kHint = knotHint
			for (j in jLo..jHi) {
				val tj = (tStart + j * invFsM).coerceIn(tMin, tMax)
				while (kHint + 1 < mKnots - 1 && tU[s + kHint + 1] <= tj) kHint++
				while (kHint > 0 && tU[s + kHint] > tj) kHint--
				tileBuf[j - jLo] = evalPchipAtKnot(tU, s, yChunk, slopes, tj, kHint)
			}
			knotHint = max(0, kHint - 2)

			for (k in kStart until kEnd) {
				val center = k * mFactor
				var acc = 0.0
				if (center - halfL >= 0 && center + halfL < nIn) {
					val base = center - halfL - jLo
					for (t in 0 until taps) acc += hFir[t] * tileBuf[base + t]
				} else {
					for (t in 0 until taps) {
						val j = center + (t - halfL)
						val v = when {
							j < 0 -> x0 + j * slopeEnd
							j >= nIn -> xLast + (j - (nIn - 1)) * slopeEnd
							else -> tileBuf[j - jLo]
						}
						acc += hFir[t] * v
					}
				}
				dst[dstOff + k] = acc.toFloat()
			}
			kStart = kEnd
		}
	}

	private fun slerpQuatAtKnot(
		tU: DoubleArray,
		s: Int,
		qx: DoubleArray,
		qy: DoubleArray,
		qz: DoubleArray,
		qw: DoubleArray,
		tj: Double,
		k: Int,
		outQ: DoubleArray,
	) {
		val tk = tU[s + k]
		val h = tU[s + k + 1] - tk
		val alpha = if (h > 0.0) ((tj - tk) / h).coerceIn(0.0, 1.0) else 0.0
		val x0 = qx[k]
		val y0 = qy[k]
		val z0 = qz[k]
		val w0 = qw[k]
		var x1 = qx[k + 1]
		var y1 = qy[k + 1]
		var z1 = qz[k + 1]
		var w1 = qw[k + 1]
		var dot = (x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1).coerceIn(-1.0, 1.0)
		if (dot < 0.0) {
			x1 = -x1
			y1 = -y1
			z1 = -z1
			w1 = -w1
			dot = -dot
		}
		val c0: Double
		val c1: Double
		if (dot > 1.0 - 1e-8) {
			c0 = 1.0 - alpha
			c1 = alpha
		} else {
			val theta = acos(dot)
			val sinT = sin(theta)
			if (sinT < 1e-12) {
				c0 = 1.0 - alpha
				c1 = alpha
			} else {
				val invSin = 1.0 / sinT
				c0 = sin((1.0 - alpha) * theta) * invSin
				c1 = sin(alpha * theta) * invSin
			}
		}
		val rx = c0 * x0 + c1 * x1
		val ry = c0 * y0 + c1 * y1
		val rz = c0 * z0 + c1 * z1
		val rw = c0 * w0 + c1 * w1
		val invN = 1.0 / max(sqrt(rx * rx + ry * ry + rz * rz + rw * rw), 1e-12)
		outQ[0] = rx * invN
		outQ[1] = ry * invN
		outQ[2] = rz * invN
		outQ[3] = rw * invN
	}

	private fun resampleChunkQuatSlerpTiled(
		tU: DoubleArray,
		s: Int,
		mKnots: Int,
		qx: DoubleArray,
		qy: DoubleArray,
		qz: DoubleArray,
		qw: DoubleArray,
		i0: Int,
		i1: Int,
		mFactor: Int,
		hFir: DoubleArray,
		tileBufs: Array<DoubleArray>,
		rLinChunk: Array<FloatArray>,
	) {
		val nOut = i1 - i0
		val tMin = tU[s]
		val tMax = tU[s + mKnots - 1]
		val qTmp = DoubleArray(4)
		if (nOut == 1) {
			val tq = (i0 * DT_GRID).coerceIn(tMin, tMax)
			var k = 0
			while (k + 1 < mKnots - 1 && tU[s + k + 1] <= tq) k++
			slerpQuatAtKnot(tU, s, qx, qy, qz, qw, tq, k, qTmp)
			for (c in 0 until 9) {
				rLinChunk[c][0] = quatMat3Elem(qTmp[0], qTmp[1], qTmp[2], qTmp[3], c).toFloat()
			}
			return
		}
		val fsM = mFactor * GRID_HZ
		val invFsM = 1.0 / fsM
		val tStart = i0 * DT_GRID
		val nIn = (nOut - 1) * mFactor + 1
		val halfL = (hFir.size - 1) / 2
		val taps = hFir.size

		val x0 = DoubleArray(9)
		val xLast = DoubleArray(9)
		val slope = DoubleArray(9)
		val t0Clamped = tStart.coerceIn(tMin, tMax)
		var k0 = 0
		while (k0 + 1 < mKnots - 1 && tU[s + k0 + 1] <= t0Clamped) k0++
		slerpQuatAtKnot(tU, s, qx, qy, qz, qw, t0Clamped, k0, qTmp)
		for (c in 0 until 9) x0[c] = quatMat3Elem(qTmp[0], qTmp[1], qTmp[2], qTmp[3], c)
		val tLClamped = (tStart + (nIn - 1) * invFsM).coerceIn(tMin, tMax)
		var kL = mKnots - 2
		while (kL > 0 && tU[s + kL] > tLClamped) kL--
		slerpQuatAtKnot(tU, s, qx, qy, qz, qw, tLClamped, kL, qTmp)
		for (c in 0 until 9) {
			xLast[c] = quatMat3Elem(qTmp[0], qTmp[1], qTmp[2], qTmp[3], c)
			slope[c] = if (nIn > 1) (xLast[c] - x0[c]) / (nIn - 1).toDouble() else 0.0
		}

		var kStart = 0
		var knotHint = 0
		while (kStart < nOut) {
			val kEnd = min(nOut, kStart + TILE_OUT_SAMPLES)
			val jLo = max(0, kStart * mFactor - halfL)
			val jHi = min(nIn - 1, (kEnd - 1) * mFactor + halfL)
			var kHint = knotHint
			for (j in jLo..jHi) {
				val tj = (tStart + j * invFsM).coerceIn(tMin, tMax)
				while (kHint + 1 < mKnots - 1 && tU[s + kHint + 1] <= tj) kHint++
				while (kHint > 0 && tU[s + kHint] > tj) kHint--
				slerpQuatAtKnot(tU, s, qx, qy, qz, qw, tj, kHint, qTmp)
				val o = j - jLo
				val ux = qTmp[0]
				val uy = qTmp[1]
				val uz = qTmp[2]
				val uw = qTmp[3]
				tileBufs[0][o] = 1.0 - 2.0 * (uy * uy + uz * uz)
				tileBufs[1][o] = 2.0 * (ux * uy - uz * uw)
				tileBufs[2][o] = 2.0 * (ux * uz + uy * uw)
				tileBufs[3][o] = 2.0 * (ux * uy + uz * uw)
				tileBufs[4][o] = 1.0 - 2.0 * (ux * ux + uz * uz)
				tileBufs[5][o] = 2.0 * (uy * uz - ux * uw)
				tileBufs[6][o] = 2.0 * (ux * uz - uy * uw)
				tileBufs[7][o] = 2.0 * (uy * uz + ux * uw)
				tileBufs[8][o] = 1.0 - 2.0 * (ux * ux + uy * uy)
			}
			knotHint = max(0, kHint - 2)

			for (k in kStart until kEnd) {
				val center = k * mFactor
				if (center - halfL >= 0 && center + halfL < nIn) {
					val base = center - halfL - jLo
					for (c in 0 until 9) {
						val tb = tileBufs[c]
						var acc = 0.0
						for (t in 0 until taps) acc += hFir[t] * tb[base + t]
						rLinChunk[c][k] = acc.toFloat()
					}
				} else {
					for (c in 0 until 9) {
						val tb = tileBufs[c]
						val x0c = x0[c]
						val xLc = xLast[c]
						val slc = slope[c]
						var acc = 0.0
						for (t in 0 until taps) {
							val j = center + (t - halfL)
							val v = when {
								j < 0 -> x0c + j * slc
								j >= nIn -> xLc + (j - (nIn - 1)) * slc
								else -> tb[j - jLo]
							}
							acc += hFir[t] * v
						}
						rLinChunk[c][k] = acc.toFloat()
					}
				}
			}
			kStart = kEnd
		}
	}

	private fun applyRepairableGapsVec3(
		out: Array<FloatArray>,
		observed: BooleanArray,
		repairable: BooleanArray,
		isPosition: Boolean,
		bridged: BooleanArray,
	) {
		val nGrid = observed.size
		var i = 0
		while (i < nGrid) {
			if (!(observed[i] || repairable[i])) {
				i++
				continue
			}
			val a = i
			var anyRep = false
			while (i < nGrid && (observed[i] || repairable[i])) {
				if (repairable[i]) anyRep = true
				i++
			}
			val b = i
			if (!anyRep) continue
			val len = b - a
			val sx = out[0].copyOfRange(a, b)
			val sy = out[1].copyOfRange(a, b)
			val sz = out[2].copyOfRange(a, b)
			val miss = BooleanArray(len) { !observed[a + it] }
			val est = if (isPosition) {
				CalibV34GapFiller.fillVec3GapWhittakerInPlace(sx, sy, sz, miss)
			} else {
				CalibV34GapFiller.fillVec3GapLinearInPlace(sx, sy, sz, miss)
			}
			for (k in 0 until len) {
				if (est[k]) {
					val g = a + k
					out[0][g] = sx[k]
					out[1][g] = sy[k]
					out[2][g] = sz[k]
					bridged[g] = true
				}
			}
		}
	}

	private fun applyRepairableGapsQuat(
		outQx: FloatArray,
		outQy: FloatArray,
		outQz: FloatArray,
		outQw: FloatArray,
		observed: BooleanArray,
		repairable: BooleanArray,
		bridged: BooleanArray,
	) {
		val nGrid = observed.size
		var i = 0
		while (i < nGrid) {
			if (!(observed[i] || repairable[i])) {
				i++
				continue
			}
			val a = i
			var anyRep = false
			while (i < nGrid && (observed[i] || repairable[i])) {
				if (repairable[i]) anyRep = true
				i++
			}
			val b = i
			if (!anyRep) continue
			val len = b - a
			val sx = outQx.copyOfRange(a, b)
			val sy = outQy.copyOfRange(a, b)
			val sz = outQz.copyOfRange(a, b)
			val sw = outQw.copyOfRange(a, b)
			val miss = BooleanArray(len) { !observed[a + it] }
			val est = CalibV34GapFiller.fillQuatGapInPlace(sx, sy, sz, sw, miss)
			for (k in 0 until len) {
				if (est[k]) {
					val g = a + k
					outQx[g] = sx[k]
					outQy[g] = sy[k]
					outQz[g] = sz[k]
					outQw[g] = sw[k]
					bridged[g] = true
				}
			}
		}
	}

	private fun precondResampleVec3100Hz(
		tRaw: DoubleArray,
		vx: FloatArray,
		vy: FloatArray,
		vz: FloatArray,
		nGrid: Int,
		validMask: BooleanArray,
		artifactBad: BooleanArray,
		sw: SplineWorkspace = SplineWorkspace(),
		isPosition: Boolean = false,
		clockLoss: BooleanArray? = null,
		maxGapS: Double = MAX_REPAIR_S,
	): ResampleVecResult {
		val ded = dedupStrictTimeIndices(tRaw, validMask)
		val hardFault = buildHardFaultMask(artifactBad, clockLoss)
		val out = Array(3) { FloatArray(nGrid) }
		val observed = BooleanArray(nGrid)
		val repairable = BooleanArray(nGrid)
		val hardBreakTicks = BooleanArray(nGrid)

		if (ded.count >= 2) {
			val mInfo = computePolyphaseParams(ded.tU, ded.count)
			val mFactor = mInfo.mFactor
			val hFir = mInfo.hFir
			val halfL = (hFir.size - 1) / 2
			val tileBuf = DoubleArray(TILE_OUT_SAMPLES * mFactor + 2 * halfL + 4)
			val srcArrs = arrayOf(vx, vy, vz)
			val hard = BooleanArray(ded.count - 1)
			val split = BooleanArray(ded.count - 1)
			findSplitFlags(ded, mInfo.medDt, hardFault, clockLoss, maxGapS, hard, split)

			var prevEnd = -1
			var lastObsEnd = -1
			var pendingHardBreak = false
			var s = 0
			while (s < ded.count) {
				if (s > 0 && hard[s - 1]) {
					prevEnd = -1
					pendingHardBreak = true
				}
				var e = s + 1
				while (e < ded.count && !split[e - 1]) e++
				val mKnots = e - s
				var i0 = lowerBoundGrid(nGrid, ded.tU[s])
				var i1 = upperBoundGrid(nGrid, ded.tU[e - 1])
				var validSpan = true
				if (mKnots == 1 || i1 <= i0) {
					if (s == 0 || e == ded.count || ((s > 0 && hard[s - 1]) && (e < ded.count && hard[e - 1]))) {
						validSpan = false
					} else {
						val (bestJ, tick) = pickNearestIslandTick(ded.tU, s, e)
						if (tick !in 0 until nGrid || observed[tick] || (lastObsEnd >= 0 && tick < lastObsEnd)) {
							validSpan = false
						} else {
							i0 = tick
							i1 = tick + 1
							val r = ded.idx[bestJ]
							out[0][tick] = vx[r]
							out[1][tick] = vy[r]
							out[2][tick] = vz[r]
						}
					}
				} else {
					val yChunk = sw.ensureY(mKnots)
					for (c in 0 until 3) {
						val src = srcArrs[c]
						for (k in 0 until mKnots) yChunk[k] = src[ded.idx[s + k]].toDouble()
						resampleChunkChannelPchipTiled(
							ded.tU, s, mKnots, yChunk, i0, i1, mFactor, hFir, tileBuf, sw, out[c], i0,
						)
					}
				}
				if (validSpan) {
					if (pendingHardBreak) {
						if (lastObsEnd >= 0 && i0 <= lastObsEnd) {
							for (g in max(0, lastObsEnd - 1) until min(nGrid, i0 + 1)) hardBreakTicks[g] = true
						}
						pendingHardBreak = false
					}
					if (prevEnd >= 0) {
						for (g in prevEnd until i0) repairable[g] = true
					}
					for (g in i0 until i1) observed[g] = true
					prevEnd = i1
					lastObsEnd = i1
				}
				s = e
			}
		}

		blockHardFaultTicks(tRaw, hardFault, observed, repairable)
		for (g in 0 until nGrid) {
			if (hardBreakTicks[g]) {
				observed[g] = false
				repairable[g] = false
			}
		}
		val bridged = BooleanArray(nGrid)
		applyRepairableGapsVec3(out, observed, repairable, isPosition, bridged)
		val chunkOk = BooleanArray(nGrid) { observed[it] || bridged[it] }
		val discarded = BooleanArray(nGrid) { !chunkOk[it] }
		return ResampleVecResult(out, chunkOk, bridged, discarded)
	}

	private fun precondResampleQuat100Hz(
		tRaw: DoubleArray,
		qxIn: FloatArray,
		qyIn: FloatArray,
		qzIn: FloatArray,
		qwIn: FloatArray,
		nGrid: Int,
		validMask: BooleanArray,
		artifactBad: BooleanArray,
		sw: SplineWorkspace = SplineWorkspace(),
		clockLoss: BooleanArray? = null,
		maxGapS: Double = MAX_REPAIR_S,
	): ResampleQuatResult {
		val ded = dedupStrictTimeIndices(tRaw, validMask)
		val hardFault = buildHardFaultMask(artifactBad, clockLoss)
		val outQx = FloatArray(nGrid)
		val outQy = FloatArray(nGrid)
		val outQz = FloatArray(nGrid)
		val outQw = FloatArray(nGrid) { 1f }
		val observed = BooleanArray(nGrid)
		val repairable = BooleanArray(nGrid)
		val hardBreakTicks = BooleanArray(nGrid)

		if (ded.count >= 2) {
			val mInfo = computePolyphaseParams(ded.tU, ded.count)
			val mFactor = mInfo.mFactor
			val hFir = mInfo.hFir
			val halfL = (hFir.size - 1) / 2
			val tileLen = TILE_OUT_SAMPLES * mFactor + 2 * halfL + 4
			val tileBufs = Array(9) { DoubleArray(tileLen) }
			val hard = BooleanArray(ded.count - 1)
			val split = BooleanArray(ded.count - 1)
			findSplitFlags(ded, mInfo.medDt, hardFault, clockLoss, maxGapS, hard, split)

			val m9 = DoubleArray(9)
			val proj9 = DoubleArray(9)
			val wMtM = DoubleArray(9)
			val wA = DoubleArray(9)
			val wV = DoubleArray(9)
			val wEigs = DoubleArray(3)
			val q4 = DoubleArray(4)
			val rLinChunk = Array(9) { FloatArray(0) }
			var qxBuf = DoubleArray(0)
			var qyBuf = DoubleArray(0)
			var qzBuf = DoubleArray(0)
			var qwBuf = DoubleArray(0)
			var hasPrevQ = false
			var pqx = 0.0
			var pqy = 0.0
			var pqz = 0.0
			var pqw = 1.0

			var prevEnd = -1
			var lastObsEnd = -1
			var pendingHardBreak = false
			var s = 0
			while (s < ded.count) {
				if (s > 0 && hard[s - 1]) {
					prevEnd = -1
					pendingHardBreak = true
				}
				var e = s + 1
				while (e < ded.count && !split[e - 1]) e++
				val mKnots = e - s
				var i0 = lowerBoundGrid(nGrid, ded.tU[s])
				var i1 = upperBoundGrid(nGrid, ded.tU[e - 1])
				var validSpan = true
				if (mKnots == 1 || i1 <= i0) {
					if (s == 0 || e == ded.count || ((s > 0 && hard[s - 1]) && (e < ded.count && hard[e - 1]))) {
						validSpan = false
					} else {
						val (bestJ, tick) = pickNearestIslandTick(ded.tU, s, e)
						if (tick !in 0 until nGrid || observed[tick] || (lastObsEnd >= 0 && tick < lastObsEnd)) {
							validSpan = false
						} else {
							i0 = tick
							i1 = tick + 1
							val r = ded.idx[bestJ]
							var qxr = qxIn[r].toDouble()
							var qyr = qyIn[r].toDouble()
							var qzr = qzIn[r].toDouble()
							var qwr = qwIn[r].toDouble()
							val inv = 1.0 / max(sqrt(qxr * qxr + qyr * qyr + qzr * qzr + qwr * qwr), 1e-12)
							qxr *= inv
							qyr *= inv
							qzr *= inv
							qwr *= inv
							if (hasPrevQ && qxr * pqx + qyr * pqy + qzr * pqz + qwr * pqw < 0.0) {
								qxr = -qxr
								qyr = -qyr
								qzr = -qzr
								qwr = -qwr
							} else if (!hasPrevQ && qwr < 0.0) {
								qxr = -qxr
								qyr = -qyr
								qzr = -qzr
								qwr = -qwr
							}
							pqx = qxr
							pqy = qyr
							pqz = qzr
							pqw = qwr
							hasPrevQ = true
							outQx[tick] = pqx.toFloat()
							outQy[tick] = pqy.toFloat()
							outQz[tick] = pqz.toFloat()
							outQw[tick] = pqw.toFloat()
						}
					}
				} else {
					val cLen = i1 - i0
					if (rLinChunk[0].size < cLen) {
						for (c in 0 until 9) rLinChunk[c] = FloatArray(cLen)
					}
					if (qxBuf.size < mKnots) {
						qxBuf = DoubleArray(mKnots)
						qyBuf = DoubleArray(mKnots)
						qzBuf = DoubleArray(mKnots)
						qwBuf = DoubleArray(mKnots)
					}
					for (k in 0 until mKnots) {
						val r = ded.idx[s + k]
						var qxr = qxIn[r].toDouble()
						var qyr = qyIn[r].toDouble()
						var qzr = qzIn[r].toDouble()
						var qwr = qwIn[r].toDouble()
						val inv = 1.0 / max(sqrt(qxr * qxr + qyr * qyr + qzr * qzr + qwr * qwr), 1e-12)
						qxr *= inv
						qyr *= inv
						qzr *= inv
						qwr *= inv
						if (k > 0 && qxr * qxBuf[k - 1] + qyr * qyBuf[k - 1] + qzr * qzBuf[k - 1] + qwr * qwBuf[k - 1] < 0.0) {
							qxr = -qxr
							qyr = -qyr
							qzr = -qzr
							qwr = -qwr
						}
						qxBuf[k] = qxr
						qyBuf[k] = qyr
						qzBuf[k] = qzr
						qwBuf[k] = qwr
					}
					resampleChunkQuatSlerpTiled(
						ded.tU, s, mKnots, qxBuf, qyBuf, qzBuf, qwBuf, i0, i1, mFactor, hFir, tileBufs, rLinChunk,
					)
					for (j in 0 until cLen) {
						for (c in 0 until 9) m9[c] = rLinChunk[c][j].toDouble()
						val det = mat3Det(m9)
						val ok = det.isFinite() &&
							det > 1e-6 &&
							IkMath.projectToSo3InPlace(m9, 0, proj9, 0, wMtM, wA, wV, wEigs)
						if (ok) {
							IkMath.mat3ToQuatInto(proj9, 0, q4, 0)
						} else {
							q4[0] = 0.0
							q4[1] = 0.0
							q4[2] = 0.0
							q4[3] = 1.0
						}
						if (hasPrevQ) {
							if (q4[0] * pqx + q4[1] * pqy + q4[2] * pqz + q4[3] * pqw < 0.0) {
								q4[0] = -q4[0]
								q4[1] = -q4[1]
								q4[2] = -q4[2]
								q4[3] = -q4[3]
							}
						} else if (q4[3] < 0.0) {
							q4[0] = -q4[0]
							q4[1] = -q4[1]
							q4[2] = -q4[2]
							q4[3] = -q4[3]
						}
						pqx = q4[0]
						pqy = q4[1]
						pqz = q4[2]
						pqw = q4[3]
						hasPrevQ = true
						val g = i0 + j
						outQx[g] = pqx.toFloat()
						outQy[g] = pqy.toFloat()
						outQz[g] = pqz.toFloat()
						outQw[g] = pqw.toFloat()
					}
				}
				if (validSpan) {
					if (pendingHardBreak) {
						if (lastObsEnd >= 0 && i0 <= lastObsEnd) {
							for (g in max(0, lastObsEnd - 1) until min(nGrid, i0 + 1)) hardBreakTicks[g] = true
						}
						pendingHardBreak = false
					}
					if (prevEnd >= 0) {
						for (g in prevEnd until i0) repairable[g] = true
					}
					for (g in i0 until i1) observed[g] = true
					prevEnd = i1
					lastObsEnd = i1
				}
				s = e
			}
		}

		blockHardFaultTicks(tRaw, hardFault, observed, repairable)
		for (g in 0 until nGrid) {
			if (hardBreakTicks[g]) {
				observed[g] = false
				repairable[g] = false
			}
		}
		val bridged = BooleanArray(nGrid)
		applyRepairableGapsQuat(outQx, outQy, outQz, outQw, observed, repairable, bridged)
		val chunkOk = BooleanArray(nGrid) { observed[it] || bridged[it] }
		val discarded = BooleanArray(nGrid) { !chunkOk[it] }
		return ResampleQuatResult(outQx, outQy, outQz, outQw, chunkOk, bridged, discarded)
	}

	private class PolyphaseParams(
		val medDt: Double,
		val mFactor: Int,
		val hFir: DoubleArray,
	)

	private fun computePolyphaseParams(tU: DoubleArray, count: Int): PolyphaseParams {
		val dts = DoubleArray(count - 1)
		var okCnt = 0
		for (k in 0 until count - 1) {
			val dt = tU[k + 1] - tU[k]
			if (dt > 0.0 && dt <= MAX_BRIDGE_S) dts[okCnt++] = dt
		}
		val medDt = if (okCnt > 0) IkMath.medianInPlace(dts, okCnt) else DT_GRID
		val fsRaw = 1.0 / max(medDt, 1e-6)
		var fcEff = if (fsRaw < 60.0) min(PRECOND_FC_HZ, 0.44 * fsRaw) else PRECOND_FC_HZ
		fcEff = max(0.5, min(fcEff, 0.49 * GRID_HZ))
		val mFactor = max(1, max(round(FS_MID_DEFAULT / GRID_HZ).toInt(), ceil(2.0 * fsRaw / GRID_HZ).toInt()))
		val fsM = mFactor * GRID_HZ
		val halfTaps = round(HALF_WIN_S * fsM).toInt()
		val taps = 2 * halfTaps + 1
		val fcRounded = round(fcEff * 1e6) / 1e6
		val hFir = buildKaiserFir(taps, fcRounded, fsM, KAISER_BETA)
		return PolyphaseParams(medDt, mFactor, hFir)
	}

	private fun resampleChunkChannelTiled(
		tU: DoubleArray,
		s: Int,
		mKnots: Int,
		yChunk: DoubleArray,
		i0: Int,
		i1: Int,
		mFactor: Int,
		hFir: DoubleArray,
		tileBuf: DoubleArray,
		sw: SplineWorkspace,
		dst: FloatArray,
		dstOff: Int,
	) {
		val nOut = i1 - i0
		if (nOut == 1) {
			dst[dstOff] = linearInterp(tU, s, mKnots, yChunk, i0 * DT_GRID).toFloat()
			return
		}
		val useSpline = mKnots >= 4
		if (useSpline) {
			solveCubicSplineM2(tU, s, mKnots, yChunk, notAKnot = true, sw = sw)
		}
		val fsM = mFactor * GRID_HZ
		val invFsM = 1.0 / fsM
		val tStart = i0 * DT_GRID
		val nIn = (nOut - 1) * mFactor + 1
		val halfL = (hFir.size - 1) / 2
		val taps = hFir.size

		val x0 = evalInterp(tU, s, mKnots, yChunk, sw.m2, useSpline, tStart, 0)
		val xLast = evalInterp(tU, s, mKnots, yChunk, sw.m2, useSpline, tStart + (nIn - 1) * invFsM, mKnots - 2)
		val slope = if (nIn > 1) (xLast - x0) / (nIn - 1).toDouble() else 0.0

		var kStart = 0
		var knotHint = 0
		while (kStart < nOut) {
			val kEnd = min(nOut, kStart + TILE_OUT_SAMPLES)
			val jLo = max(0, kStart * mFactor - halfL)
			val jHi = min(nIn - 1, (kEnd - 1) * mFactor + halfL)
			var kHint = knotHint
			for (j in jLo..jHi) {
				val tj = tStart + j * invFsM
				while (kHint + 1 < mKnots - 1 && tU[s + kHint + 1] <= tj) kHint++
				while (kHint > 0 && tU[s + kHint] > tj) kHint--
				tileBuf[j - jLo] = evalInterpAtKnot(tU, s, yChunk, sw.m2, useSpline, tj, kHint)
			}
			knotHint = max(0, kHint - 2)

			for (k in kStart until kEnd) {
				val center = k * mFactor
				var acc = 0.0
				if (center - halfL >= 0 && center + halfL < nIn) {
					val base = center - halfL - jLo
					for (t in 0 until taps) {
						acc += hFir[t] * tileBuf[base + t]
					}
				} else {
					for (t in 0 until taps) {
						val j = center + (t - halfL)
						val v = when {
							j < 0 -> x0 + j * slope
							j >= nIn -> xLast + (j - (nIn - 1)) * slope
							else -> tileBuf[j - jLo]
						}
						acc += hFir[t] * v
					}
				}
				dst[dstOff + k] = acc.toFloat()
			}
			kStart = kEnd
		}
	}

	private fun resampleChunk3ChannelsTiled(
		tU: DoubleArray,
		s: Int,
		mKnots: Int,
		y0: DoubleArray,
		y1: DoubleArray,
		y2: DoubleArray,
		i0: Int,
		i1: Int,
		mFactor: Int,
		hFir: DoubleArray,
		tileBuf0: DoubleArray,
		sw: SplineWorkspace,
		dst0: FloatArray,
		dst1: FloatArray,
		dst2: FloatArray,
		dstOff: Int,
	) {
		val nOut = i1 - i0
		if (nOut == 1) {
			val tq = i0 * DT_GRID
			dst0[dstOff] = linearInterp(tU, s, mKnots, y0, tq).toFloat()
			dst1[dstOff] = linearInterp(tU, s, mKnots, y1, tq).toFloat()
			dst2[dstOff] = linearInterp(tU, s, mKnots, y2, tq).toFloat()
			return
		}
		val useSpline = mKnots >= 4
		if (useSpline) {
			solveCubicSplineM2x3(tU, s, mKnots, y0, y1, y2, sw)
		}
		sw.ensureTile3(tileBuf0.size)
		val tileBuf1 = sw.tileBufB
		val tileBuf2 = sw.tileBufC
		val m20 = sw.m2
		val m21 = sw.m2B
		val m22 = sw.m2C

		val fsM = mFactor * GRID_HZ
		val invFsM = 1.0 / fsM
		val tStart = i0 * DT_GRID
		val nIn = (nOut - 1) * mFactor + 1
		val halfL = (hFir.size - 1) / 2
		val taps = hFir.size

		val tLast = tStart + (nIn - 1) * invFsM
		val x00 = evalInterp(tU, s, mKnots, y0, m20, useSpline, tStart, 0)
		val x01 = evalInterp(tU, s, mKnots, y1, m21, useSpline, tStart, 0)
		val x02 = evalInterp(tU, s, mKnots, y2, m22, useSpline, tStart, 0)
		val xL0 = evalInterp(tU, s, mKnots, y0, m20, useSpline, tLast, mKnots - 2)
		val xL1 = evalInterp(tU, s, mKnots, y1, m21, useSpline, tLast, mKnots - 2)
		val xL2 = evalInterp(tU, s, mKnots, y2, m22, useSpline, tLast, mKnots - 2)
		val invNm1 = (nIn - 1).toDouble()
		val sl0 = if (nIn > 1) (xL0 - x00) / invNm1 else 0.0
		val sl1 = if (nIn > 1) (xL1 - x01) / invNm1 else 0.0
		val sl2 = if (nIn > 1) (xL2 - x02) / invNm1 else 0.0

		var kStart = 0
		var knotHint = 0
		while (kStart < nOut) {
			val kEnd = min(nOut, kStart + TILE_OUT_SAMPLES)
			val jLo = max(0, kStart * mFactor - halfL)
			val jHi = min(nIn - 1, (kEnd - 1) * mFactor + halfL)
			var kHint = knotHint
			for (j in jLo..jHi) {
				val tj = tStart + j * invFsM
				while (kHint + 1 < mKnots - 1 && tU[s + kHint + 1] <= tj) kHint++
				while (kHint > 0 && tU[s + kHint] > tj) kHint--
				val tk = tU[s + kHint]
				val h = tU[s + kHint + 1] - tk
				val dx = tj - tk
				val outIdx = j - jLo
				if (!useSpline) {
					val alpha = if (h > 0.0) (dx / h).coerceIn(0.0, 1.0) else 0.0
					tileBuf0[outIdx] = y0[kHint] + alpha * (y0[kHint + 1] - y0[kHint])
					tileBuf1[outIdx] = y1[kHint] + alpha * (y1[kHint + 1] - y1[kHint])
					tileBuf2[outIdx] = y2[kHint] + alpha * (y2[kHint + 1] - y2[kHint])
				} else {
					val h6 = 6.0 * h
					val mk0 = m20[kHint]
					val mk01 = m20[kHint + 1]
					val c10 = (y0[kHint + 1] - y0[kHint]) / h - h * (2.0 * mk0 + mk01) / 6.0
					tileBuf0[outIdx] = y0[kHint] + dx * (c10 + dx * (0.5 * mk0 + dx * ((mk01 - mk0) / h6)))

					val mk1 = m21[kHint]
					val mk11 = m21[kHint + 1]
					val c11 = (y1[kHint + 1] - y1[kHint]) / h - h * (2.0 * mk1 + mk11) / 6.0
					tileBuf1[outIdx] = y1[kHint] + dx * (c11 + dx * (0.5 * mk1 + dx * ((mk11 - mk1) / h6)))

					val mk2 = m22[kHint]
					val mk21 = m22[kHint + 1]
					val c12 = (y2[kHint + 1] - y2[kHint]) / h - h * (2.0 * mk2 + mk21) / 6.0
					tileBuf2[outIdx] = y2[kHint] + dx * (c12 + dx * (0.5 * mk2 + dx * ((mk21 - mk2) / h6)))
				}
			}
			knotHint = max(0, kHint - 2)

			for (k in kStart until kEnd) {
				val center = k * mFactor
				var acc0 = 0.0
				var acc1 = 0.0
				var acc2 = 0.0
				if (center - halfL >= 0 && center + halfL < nIn) {
					val base = center - halfL - jLo
					for (t in 0 until taps) {
						val ht = hFir[t]
						val idx = base + t
						acc0 += ht * tileBuf0[idx]
						acc1 += ht * tileBuf1[idx]
						acc2 += ht * tileBuf2[idx]
					}
				} else {
					for (t in 0 until taps) {
						val ht = hFir[t]
						val j = center + (t - halfL)
						when {
							j < 0 -> {
								acc0 += ht * (x00 + j * sl0)
								acc1 += ht * (x01 + j * sl1)
								acc2 += ht * (x02 + j * sl2)
							}

							j >= nIn -> {
								val dj = j - (nIn - 1)
								acc0 += ht * (xL0 + dj * sl0)
								acc1 += ht * (xL1 + dj * sl1)
								acc2 += ht * (xL2 + dj * sl2)
							}

							else -> {
								val idx = j - jLo
								acc0 += ht * tileBuf0[idx]
								acc1 += ht * tileBuf1[idx]
								acc2 += ht * tileBuf2[idx]
							}
						}
					}
				}
				dst0[dstOff + k] = acc0.toFloat()
				dst1[dstOff + k] = acc1.toFloat()
				dst2[dstOff + k] = acc2.toFloat()
			}
			kStart = kEnd
		}
	}

	private fun computeResampleMasks(
		tRaw: DoubleArray,
		ded: DedupResult,
		medDt: Double,
		artifactBad: BooleanArray,
		chunkOk: BooleanArray,
		bridged: BooleanArray,
		discarded: BooleanArray,
	) {
		val nGrid = chunkOk.size
		var anyOk = false
		for (g in 0 until nGrid) {
			if (chunkOk[g]) {
				anyOk = true
			} else {
				discarded[g] = true
			}
		}
		if (ded.count >= 2 && anyOk) {
			val gapTh = min(0.95 * MAX_BRIDGE_S, max(2.5 * medDt, 0.045))
			val nRaw = artifactBad.size
			val badCs = IntArray(nRaw + 1)
			for (r in 0 until nRaw) {
				badCs[r + 1] = badCs[r] + (if (artifactBad[r]) 1 else 0)
			}
			var hi = 1
			for (g in 0 until nGrid) {
				if (!chunkOk[g]) continue
				val tg = g * DT_GRID
				while (hi < ded.count - 1 && ded.tU[hi] < tg) hi++
				val h = hi.coerceIn(1, ded.count - 1)
				val hasBadBetween = (badCs[ded.idx[h] + 1] - badCs[ded.idx[h - 1]]) > 0
				val bigGap = (ded.tU[h] - ded.tU[h - 1]) > gapTh
				bridged[g] = hasBadBetween || bigGap
			}
		}

		var nBad = 0
		for (r in artifactBad.indices) {
			if (artifactBad[r] && tRaw[r].isFinite()) nBad++
		}
		if (nBad > 0) {
			val tBad = DoubleArray(nBad)
			var w = 0
			for (r in artifactBad.indices) {
				if (artifactBad[r] && tRaw[r].isFinite()) tBad[w++] = tRaw[r]
			}
			IkMath.sortInPlace(tBad, nBad)
			val thresh = 0.75 * DT_GRID
			var k = 0
			for (g in 0 until nGrid) {
				val tg = g * DT_GRID
				while (k < nBad - 1 && tBad[k] < tg) k++
				val d0 = abs(tBad[k] - tg)
				val d1 = if (k > 0) abs(tBad[k - 1] - tg) else d0
				if (min(d0, d1) <= thresh) discarded[g] = true
			}
		}
		for (g in 0 until nGrid) {
			if (discarded[g]) bridged[g] = false
		}
	}

	private fun packBqFlags(ck: BooleanArray, br: BooleanArray, disc: BooleanArray): ByteArray {
		val n = ck.size
		val out = ByteArray(n)
		for (i in 0 until n) {
			var f = 0
			if (ck[i]) f = f or FLAG_CHUNK_OK
			if (br[i]) f = f or FLAG_BRIDGED
			if (disc[i]) f = f or FLAG_DISCARDED
			out[i] = f.toByte()
		}
		return out
	}

	private fun packSingleChannelFlags(ck: BooleanArray, brIn: BooleanArray, discIn: BooleanArray): ByteArray {
		val n = ck.size
		val disc = BooleanArray(n) { discIn[it] || !ck[it] }
		val br = BooleanArray(n) { brIn[it] && !disc[it] }
		return packFullFlags(ck, br, disc)
	}

	private fun mergeChannelFlags(
		ckq: BooleanArray,
		bq: BooleanArray,
		dq: BooleanArray,
		ckv: BooleanArray,
		bv: BooleanArray,
		dv: BooleanArray,
	): ByteArray {
		val n = ckq.size
		val ck = BooleanArray(n)
		val disc = BooleanArray(n)
		val br = BooleanArray(n)
		for (i in 0 until n) {
			val c = ckq[i] && ckv[i]
			val d = dq[i] || dv[i] || !c
			ck[i] = c
			disc[i] = d
			br[i] = (bq[i] || bv[i]) && !d
		}
		return packFullFlags(ck, br, disc)
	}

	private fun packFullFlags(ck: BooleanArray, br: BooleanArray, disc: BooleanArray): ByteArray {
		val n = ck.size
		val out = ByteArray(n)
		for (i in 0 until n) {
			val d = disc[i]
			val b = br[i] && !d
			val obs = !(d || b)
			val nonObsPrev = if (i > 0) (disc[i - 1] || br[i - 1]) else false
			val nonObsNext = if (i + 1 < n) (disc[i + 1] || br[i + 1]) else false
			val derivObs = obs && !nonObsPrev && !nonObsNext
			var f = 0
			if (ck[i]) f = f or FLAG_CHUNK_OK
			if (obs) f = f or FLAG_OBSERVED
			if (b) f = f or FLAG_BRIDGED
			if (d) f = f or FLAG_DISCARDED
			if (derivObs) f = f or FLAG_DERIV_OBS
			if (ck[i] && !d) f = f or FLAG_FILT_OK
			out[i] = f.toByte()
		}
		return out
	}

	private class BandFilterScratch(
		val ck: BooleanArray,
		val br: BooleanArray,
		val disc: BooleanArray,
		val buf: DoubleArray,
		val extBuf: DoubleArray,
		val rLinF: Array<FloatArray>?,
	)

	fun buildBandCopy(
		precond: CalibV34PrecondResult,
		band: Int,
		sensorMask: Int = (1 shl NUM_SENSORS) - 1,
		includeQuat: Boolean = true,
		includeK: Boolean = false,
		includeOmega: Boolean = true,
	): CalibV34BandCopy {
		val sensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		var scratch: BandFilterScratch? = null
		for (s in 0 until NUM_SENSORS) {
			if ((sensorMask and (1 shl s)) == 0) continue
			val ps = precond.sensors[s] ?: continue
			if (band != BAND_GEOM && scratch == null) {
				val n = ps.nGrid
				val fcHz = when (band) {
					BAND_BODY_3_5HZ -> 3.5
					BAND_ARM_1_5HZ -> 1.5
					BAND_STRAP_4_2HZ -> 4.2
					else -> error("Unknown band: $band")
				}
				val wantPad = max(12, round(3.0 / (2.0 * PI * fcHz) * GRID_HZ).toInt())
				scratch = BandFilterScratch(
					ck = BooleanArray(n),
					br = BooleanArray(n),
					disc = BooleanArray(n),
					buf = DoubleArray(n),
					extBuf = DoubleArray(n + 2 * wantPad + 4),
					rLinF = if (includeQuat) Array(9) { FloatArray(n) } else null,
				)
			}
			sensors[s] = filterSingleSensorBandWithScratch(
				ps,
				band,
				includeQuat = includeQuat,
				includeK = includeK,
				includeOmega = includeOmega,
				scratch = scratch,
			)
		}
		return CalibV34BandCopy(band = band, nGrid = precond.nGrid, sensors = sensors)
	}

	fun filterSingleSensorBand(
		sensor: CalibV34PrecondSensor,
		band: Int,
		includeQuat: Boolean = true,
		includeK: Boolean = false,
		includeOmega: Boolean = true,
	): CalibV34BandSensor = filterSingleSensorBandWithScratch(
		sensor = sensor,
		band = band,
		includeQuat = includeQuat,
		includeK = includeK,
		includeOmega = includeOmega,
		scratch = null,
	)

	private fun filterSingleSensorBandWithScratch(
		sensor: CalibV34PrecondSensor,
		band: Int,
		includeQuat: Boolean,
		includeK: Boolean,
		includeOmega: Boolean,
		scratch: BandFilterScratch?,
	): CalibV34BandSensor {
		val n = sensor.nGrid
		val isOpt = sensor.isOptical
		val hasImuAcc = sensor.hasAcceleration
		val ck = if (scratch != null && scratch.ck.size == n) scratch.ck else BooleanArray(n)
		val br = if (scratch != null && scratch.br.size == n) scratch.br else BooleanArray(n)
		val disc = if (scratch != null && scratch.disc.size == n) scratch.disc else BooleanArray(n)
		for (i in 0 until n) {
			val f = sensor.flags[i].toInt()
			ck[i] = (f and FLAG_CHUNK_OK) != 0
			br[i] = (f and FLAG_BRIDGED) != 0
			disc[i] = (f and FLAG_DISCARDED) != 0
		}

		val tailN: Int
		val minLen: Int
		val sos: DoubleArray?
		val fcHz: Double
		when (band) {
			BAND_GEOM -> {
				tailN = 0
				minLen = 3
				sos = null
				fcHz = 0.0
			}

			BAND_BODY_3_5HZ -> {
				tailN = 50
				minLen = max(12, 2 * tailN + 4)
				sos = SOS_BODY_3_5HZ
				fcHz = 3.5
			}

			BAND_ARM_1_5HZ -> {
				tailN = 110
				minLen = max(12, 2 * tailN + 4)
				sos = SOS_ARM_1_5HZ
				fcHz = 1.5
			}

			BAND_STRAP_4_2HZ -> {
				tailN = 50
				minLen = max(12, 2 * tailN + 4)
				sos = SOS_STRAP_4_2HZ
				fcHz = 4.2
			}

			else -> error("Unknown band: $band")
		}

		applyChunkTailMask(ck, br, disc, minLen, tailN)
		val outFlags = packFullFlags(ck, br, disc)

		if (sos == null) {
			return buildGeomBandSensor(sensor, outFlags, includeQuat, includeK)
		}

		val wantPad = max(12, round(3.0 / (2.0 * PI * fcHz) * GRID_HZ).toInt())
		val needExt = n + 2 * wantPad + 4
		val buf = if (scratch != null && scratch.buf.size >= n) scratch.buf else DoubleArray(n)
		val extBuf = if (scratch != null && scratch.extBuf.size >= needExt) scratch.extBuf else DoubleArray(needExt)

		val ax = FloatArray(n)
		val ay = FloatArray(n)
		val az = FloatArray(n)
		var px: FloatArray? = null
		var py: FloatArray? = null
		var pz: FloatArray? = null

		if (isOpt) {
			px = FloatArray(n)
			py = FloatArray(n)
			pz = FloatArray(n)
			filterOptAxis(sensor.vx, ck, outFlags, sos, wantPad, buf, extBuf, px, ax)
			filterOptAxis(sensor.vy, ck, outFlags, sos, wantPad, buf, extBuf, py, ay)
			filterOptAxis(sensor.vz, ck, outFlags, sos, wantPad, buf, extBuf, pz, az)
		} else if (hasImuAcc) {
			filterScalarChannel(sensor.vx, ck, sos, wantPad, buf, extBuf, ax)
			filterScalarChannel(sensor.vy, ck, sos, wantPad, buf, extBuf, ay)
			filterScalarChannel(sensor.vz, ck, sos, wantPad, buf, extBuf, az)
		}

		var outQx: FloatArray? = null
		var outQy: FloatArray? = null
		var outQz: FloatArray? = null
		var outQw: FloatArray? = null
		var outOm: FloatArray? = null
		val outK: Array<FloatArray>? = if (includeK) Array(9) { FloatArray(n) } else null

		if (includeQuat || includeK) {
			val rLinF: Array<FloatArray>? = if (includeQuat) {
				val cached = scratch?.rLinF
				if (cached != null && cached[0].size == n) cached else Array(9) { FloatArray(n) }
			} else {
				null
			}
			for (c in 0 until 9) {
				for (i in 0 until n) {
					if (ck[i]) {
						buf[i] = quatMat3Elem(
							sensor.qx[i].toDouble(),
							sensor.qy[i].toDouble(),
							sensor.qz[i].toDouble(),
							sensor.qw[i].toDouble(),
							c,
						)
					} else {
						buf[i] = if (c == 0 || c == 4 || c == 8) 1.0 else 0.0
					}
				}
				applySos2PassChunked(buf, ck, sos, wantPad, buf, extBuf)
				if (outK != null) {
					d2DoubleChunkedToFloat(buf, ck, outK[c])
				}
				if (rLinF != null) {
					val dst = rLinF[c]
					for (i in 0 until n) dst[i] = buf[i].toFloat()
				}
			}
			if (rLinF != null) {
				outQx = FloatArray(n)
				outQy = FloatArray(n)
				outQz = FloatArray(n)
				outQw = FloatArray(n) { 1f }
				outOm = if (includeOmega) FloatArray(n) else null
				projectRLinToQuatAndOmega(rLinF, ck, outFlags, outQx, outQy, outQz, outQw, outOm)
			}
		}

		return CalibV34BandSensor(
			sensorIdx = sensor.sensorIdx,
			band = band,
			nGrid = n,
			ax = ax,
			ay = ay,
			az = az,
			flags = outFlags,
			qx = outQx,
			qy = outQy,
			qz = outQz,
			qw = outQw,
			px = px,
			py = py,
			pz = pz,
			omegaMagDps = outOm,
			k = outK,
		)
	}

	private fun buildGeomBandSensor(
		sensor: CalibV34PrecondSensor,
		outFlags: ByteArray,
		includeQuat: Boolean,
		includeK: Boolean,
	): CalibV34BandSensor {
		val n = sensor.nGrid
		val ax = FloatArray(n)
		val ay = FloatArray(n)
		val az = FloatArray(n)
		var px: FloatArray? = null
		var py: FloatArray? = null
		var pz: FloatArray? = null
		if (sensor.isOptical) {
			px = sensor.vx.copyOf()
			py = sensor.vy.copyOf()
			pz = sensor.vz.copyOf()
			d2UniformChunked(px, outFlags, ax)
			d2UniformChunked(py, outFlags, ay)
			d2UniformChunked(pz, outFlags, az)
			for (i in 0 until n) {
				if ((outFlags[i].toInt() and FLAG_DERIV_OBS) == 0) {
					ax[i] = 0f
					ay[i] = 0f
					az[i] = 0f
				}
			}
		} else if (sensor.hasAcceleration) {
			System.arraycopy(sensor.vx, 0, ax, 0, n)
			System.arraycopy(sensor.vy, 0, ay, 0, n)
			System.arraycopy(sensor.vz, 0, az, 0, n)
		}

		val outQx = if (includeQuat) sensor.qx.copyOf() else null
		val outQy = if (includeQuat) sensor.qy.copyOf() else null
		val outQz = if (includeQuat) sensor.qz.copyOf() else null
		val outQw = if (includeQuat) sensor.qw.copyOf() else null
		val outOm = if (includeQuat) {
			val om = FloatArray(n)
			computeOmegaMagDpsFromQuat(sensor.qx, sensor.qy, sensor.qz, sensor.qw, outFlags, om)
			om
		} else {
			null
		}
		val outK: Array<FloatArray>? = if (includeK) {
			val kArr = Array(9) { FloatArray(n) }
			val ck = BooleanArray(n) { (outFlags[it].toInt() and FLAG_CHUNK_OK) != 0 }
			val buf = DoubleArray(n)
			val m9 = DoubleArray(9)
			for (c in 0 until 9) {
				for (i in 0 until n) {
					if (ck[i]) {
						IkMath.quatToMat3(
							sensor.qx[i].toDouble(),
							sensor.qy[i].toDouble(),
							sensor.qz[i].toDouble(),
							sensor.qw[i].toDouble(),
							m9,
							0,
						)
						buf[i] = m9[c]
					} else {
						buf[i] = if (c == 0 || c == 4 || c == 8) 1.0 else 0.0
					}
				}
				d2DoubleChunkedToFloat(buf, ck, kArr[c])
			}
			kArr
		} else {
			null
		}

		return CalibV34BandSensor(
			sensorIdx = sensor.sensorIdx,
			band = BAND_GEOM,
			nGrid = n,
			ax = ax,
			ay = ay,
			az = az,
			flags = outFlags,
			qx = outQx,
			qy = outQy,
			qz = outQz,
			qw = outQw,
			px = px,
			py = py,
			pz = pz,
			omegaMagDps = outOm,
			k = outK,
		)
	}

	private fun filterOptAxis(
		src: FloatArray,
		ck: BooleanArray,
		outFlags: ByteArray,
		sos: DoubleArray,
		wantPad: Int,
		buf: DoubleArray,
		extBuf: DoubleArray,
		dstPos: FloatArray,
		dstAcc: FloatArray,
	) {
		val n = src.size
		for (i in 0 until n) buf[i] = src[i].toDouble()
		applySos2PassChunked(buf, ck, sos, wantPad, buf, extBuf)
		for (i in 0 until n) dstPos[i] = buf[i].toFloat()
		d2DoubleChunkedToFloat(buf, ck, dstAcc)
		for (i in 0 until n) {
			if ((outFlags[i].toInt() and FLAG_DERIV_OBS) == 0) dstAcc[i] = 0f
		}
	}

	private fun filterScalarChannel(
		src: FloatArray,
		ck: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		buf: DoubleArray,
		extBuf: DoubleArray,
		dst: FloatArray,
	) {
		val n = src.size
		for (i in 0 until n) buf[i] = src[i].toDouble()
		applySos2PassChunked(buf, ck, sos, wantPad, buf, extBuf)
		for (i in 0 until n) dst[i] = buf[i].toFloat()
	}

	private fun projectRLinToQuatAndOmega(
		rLinF: Array<FloatArray>,
		ck: BooleanArray,
		outFlags: ByteArray,
		outQx: FloatArray,
		outQy: FloatArray,
		outQz: FloatArray,
		outQw: FloatArray,
		outOm: FloatArray?,
	) {
		val n = ck.size
		val m9 = DoubleArray(9)
		val proj9 = DoubleArray(9)
		val wMtM = DoubleArray(9)
		val wA = DoubleArray(9)
		val wV = DoubleArray(9)
		val wEigs = DoubleArray(3)
		val q4 = DoubleArray(4)
		var hasPrev = false
		var pqx = 0.0
		var pqy = 0.0
		var pqz = 0.0
		var pqw = 1.0
		for (i in 0 until n) {
			if (!ck[i]) {
				hasPrev = false
				continue
			}
			for (c in 0 until 9) m9[c] = rLinF[c][i].toDouble()
			val det = mat3Det(m9)
			val ok = det.isFinite() &&
				det > 1e-6 &&
				IkMath.projectToSo3InPlace(m9, 0, proj9, 0, wMtM, wA, wV, wEigs)
			if (ok) {
				IkMath.mat3ToQuatInto(proj9, 0, q4, 0)
			} else {
				q4[0] = 0.0
				q4[1] = 0.0
				q4[2] = 0.0
				q4[3] = 1.0
			}
			if (hasPrev) {
				if (q4[0] * pqx + q4[1] * pqy + q4[2] * pqz + q4[3] * pqw < 0.0) {
					q4[0] = -q4[0]
					q4[1] = -q4[1]
					q4[2] = -q4[2]
					q4[3] = -q4[3]
				}
			} else if (q4[3] < 0.0) {
				q4[0] = -q4[0]
				q4[1] = -q4[1]
				q4[2] = -q4[2]
				q4[3] = -q4[3]
			}
			pqx = q4[0]
			pqy = q4[1]
			pqz = q4[2]
			pqw = q4[3]
			hasPrev = true
			outQx[i] = pqx.toFloat()
			outQy[i] = pqy.toFloat()
			outQz[i] = pqz.toFloat()
			outQw[i] = pqw.toFloat()
		}
		if (outOm != null) {
			computeOmegaMagDpsFromQuat(outQx, outQy, outQz, outQw, outFlags, outOm)
		}
	}

	private fun applyChunkTailMask(
		ck: BooleanArray,
		br: BooleanArray,
		disc: BooleanArray,
		minLen: Int,
		tailN: Int,
	) {
		val n = ck.size
		var i = 0
		while (i < n) {
			if (!ck[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ck[i]) i++
			val e = i
			if (e - s <= minLen) {
				for (k in s until e) {
					disc[k] = true
					br[k] = false
				}
			} else if (tailN > 0) {
				val lEnd = min(e, s + tailN)
				for (k in s until lEnd) {
					disc[k] = true
					br[k] = false
				}
				val rStart = max(s, e - tailN)
				for (k in rStart until e) {
					disc[k] = true
					br[k] = false
				}
			}
		}
		for (k in 0 until n) {
			if (disc[k]) br[k] = false
		}
	}

	private fun applySos2PassChunked(
		src: DoubleArray,
		ck: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		dst: DoubleArray,
		extBuf: DoubleArray,
	) {
		val n = ck.size
		if (dst !== src) System.arraycopy(src, 0, dst, 0, n)
		var i = 0
		while (i < n) {
			if (!ck[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ck[i]) i++
			val m = i - s
			if (m < 12) continue
			val padlen = min(m - 1, wantPad)
			sosFiltFiltOnce(src, s, m, sos, padlen, dst, s, extBuf)
			sosFiltFiltOnce(dst, s, m, sos, padlen, dst, s, extBuf)
		}
	}

	private fun sosFiltFiltOnce(
		src: DoubleArray,
		srcOff: Int,
		m: Int,
		sos: DoubleArray,
		padlen: Int,
		dst: DoubleArray,
		dstOff: Int,
		ext: DoubleArray,
	) {
		val x0 = src[srcOff]
		val xLast = src[srcOff + m - 1]
		for (j in 0 until padlen) {
			ext[j] = 2.0 * x0 - src[srcOff + padlen - j]
		}
		System.arraycopy(src, srcOff, ext, padlen, m)
		for (j in 0 until padlen) {
			ext[padlen + m + j] = 2.0 * xLast - src[srcOff + m - 2 - j]
		}
		val extLen = m + 2 * padlen
		val b0 = sos[0]
		val b1 = sos[1]
		val b2 = sos[2]
		val a1 = sos[3]
		val a2 = sos[4]
		val zi0 = sos[5]
		val zi1 = sos[6]

		var z0 = zi0 * ext[0]
		var z1 = zi1 * ext[0]
		for (j in 0 until extLen) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			ext[j] = y
		}

		z0 = zi0 * ext[extLen - 1]
		z1 = zi1 * ext[extLen - 1]
		for (j in extLen - 1 downTo 0) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			if (j >= padlen && j < padlen + m) {
				dst[dstOff + (j - padlen)] = y
			}
		}
	}

	/** Centered 2nd derivative on uniform 100 Hz scalar array per contiguous chunk_ok run. */
	fun d2UniformChunked(src: FloatArray, flags: ByteArray, dst: FloatArray) {
		val n = src.size
		Arrays.fill(dst, 0f)
		val invDt2 = 1.0 / (DT_GRID * DT_GRID)
		var i = 0
		while (i < n) {
			if ((flags[i].toInt() and FLAG_CHUNK_OK) == 0) {
				i++
				continue
			}
			val s = i
			while (i < n && (flags[i].toInt() and FLAG_CHUNK_OK) != 0) i++
			val e = i
			if (e - s < 3) continue
			for (k in s + 1 until e - 1) {
				val v = (src[k + 1].toDouble() - 2.0 * src[k].toDouble() + src[k - 1].toDouble()) * invDt2
				dst[k] = v.toFloat()
			}
			dst[s] = dst[s + 1]
			dst[e - 1] = dst[e - 2]
		}
	}

	private fun d2DoubleChunkedToFloat(src: DoubleArray, ck: BooleanArray, dst: FloatArray) {
		val n = src.size
		Arrays.fill(dst, 0f)
		val invDt2 = 1.0 / (DT_GRID * DT_GRID)
		var i = 0
		while (i < n) {
			if (!ck[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ck[i]) i++
			val e = i
			if (e - s < 3) continue
			for (k in s + 1 until e - 1) {
				dst[k] = ((src[k + 1] - 2.0 * src[k] + src[k - 1]) * invDt2).toFloat()
			}
			dst[s] = dst[s + 1]
			dst[e - 1] = dst[e - 2]
		}
	}

	internal fun computeOmegaMagDpsFromQuat(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		outOmDps: FloatArray,
	) {
		val n = flags.size
		Arrays.fill(outOmDps, Float.NaN)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val dR = DoubleArray(9)
		val w3 = DoubleArray(3)
		val radToDeg = IkDefaults.RAD_TO_DEG
		var i = 0
		while (i < n) {
			if ((flags[i].toInt() and FLAG_CHUNK_OK) == 0) {
				i++
				continue
			}
			val s = i
			while (i < n && (flags[i].toInt() and FLAG_CHUNK_OK) != 0) i++
			val e = i
			if (e - s < 3) continue
			for (k in s until e) {
				if ((flags[k].toInt() and FLAG_DERIV_OBS) == 0) continue
				val kPrev: Int
				val kNext: Int
				val dt: Double
				when (k) {
					s -> {
						kPrev = s
						kNext = s + 1
						dt = DT_GRID
					}

					e - 1 -> {
						kPrev = e - 2
						kNext = e - 1
						dt = DT_GRID
					}

					else -> {
						kPrev = k - 1
						kNext = k + 1
						dt = 2.0 * DT_GRID
					}
				}
				IkMath.quatToMat3(
					qx[kPrev].toDouble(),
					qy[kPrev].toDouble(),
					qz[kPrev].toDouble(),
					qw[kPrev].toDouble(),
					rA,
					0,
				)
				IkMath.quatToMat3(
					qx[kNext].toDouble(),
					qy[kNext].toDouble(),
					qz[kNext].toDouble(),
					qw[kNext].toDouble(),
					rB,
					0,
				)
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, w3, 0)
				val mag = sqrt(w3[0] * w3[0] + w3[1] * w3[1] + w3[2] * w3[2]) / dt * radToDeg
				outOmDps[k] = mag.toFloat()
			}
		}
	}

	/**
	 * Estimate pure OpenVR pose-vs-vel optical lead `tau` (zero IMU dependency)
	 * and shift optical `qx..qw`, `vx..vz`, `flags`, and `omegaMagDps` in place on [precond].
	 */
	fun applyOpenVrPoseLeadTau(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
	): DoubleArray {
		val tauBySlot = DoubleArray(NUM_OPT)
		if (!source.isSlimeHr2 || source.nRaw < 200) {
			System.arraycopy(tauBySlot, 0, precond.opticalTauBySlotS, 0, NUM_OPT)
			return tauBySlot
		}
		val dtMed = if (source.nativeHzMedian > 0.0) 1.0 / source.nativeHzMedian else 0.005
		if (dtMed !in 0.001..0.025) {
			System.arraycopy(tauBySlot, 0, precond.opticalTauBySlotS, 0, NUM_OPT)
			return tauBySlot
		}

		for (o in 0 until NUM_OPT) {
			val raw = source.loadSensor(o) ?: continue
			tauBySlot[o] = estimateSingleOpticalLeadTau(raw, maxLagMs = 60, minSamples = 200)
			precond.opticalTauBySlotS[o] = tauBySlot[o]
			val ps = precond.sensors[o]
			if (ps != null && abs(tauBySlot[o]) >= 1e-12) {
				shiftPrecondOpticalInPlace(ps, tauBySlot[o])
			}
		}
		return tauBySlot
	}

	private fun estimateSingleOpticalLeadTau(
		raw: CalibV34RawSingleSensor,
		maxLagMs: Int,
		minSamples: Int,
	): Double {
		val lvx = raw.linVelX ?: return 0.0
		val lvy = raw.linVelY ?: return 0.0
		val lvz = raw.linVelZ ?: return 0.0
		if (raw.angVelX == null) return 0.0
		val n = raw.nRaw
		val okIdx = IntArray(n)
		var nOk = 0
		var maxLv = 0.0
		val ovrAct = raw.openVrActive
		for (r in 0 until n) {
			if (!raw.connected[r] || (ovrAct != null && !ovrAct[r])) continue
			val px = raw.vx[r].toDouble()
			val py = raw.vy[r].toDouble()
			val pz = raw.vz[r].toDouble()
			val qx = raw.qx[r].toDouble()
			val qy = raw.qy[r].toDouble()
			val qz = raw.qz[r].toDouble()
			val qw = raw.qw[r].toDouble()
			val vx = lvx[r].toDouble()
			val vy = lvy[r].toDouble()
			val vz = lvz[r].toDouble()
			if (!px.isFinite() ||
				!py.isFinite() ||
				!pz.isFinite() ||
				!qx.isFinite() ||
				!qy.isFinite() ||
				!qz.isFinite() ||
				!qw.isFinite() ||
				!vx.isFinite() ||
				!vy.isFinite() ||
				!vz.isFinite()
			) {
				continue
			}
			val qn = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (qn <= 0.5 || !raw.tSampleS[r].isFinite()) continue
			val vm = sqrt(vx * vx + vy * vy + vz * vz)
			if (vm > maxLv) maxLv = vm
			okIdx[nOk++] = r
		}
		if (nOk < minSamples || maxLv < 0.05) return 0.0

		// Strip duplicate pose updates
		val iu = IntArray(nOk)
		var nU = 0
		iu[nU++] = okIdx[0]
		for (k in 1 until nOk) {
			val cur = okIdx[k]
			val prev = okIdx[k - 1]
			if (raw.vx[cur] != raw.vx[prev] ||
				raw.vy[cur] != raw.vy[prev] ||
				raw.vz[cur] != raw.vz[prev] ||
				!sameQuatSignInvariant(
					raw.qx[cur],
					raw.qy[cur],
					raw.qz[cur],
					raw.qw[cur],
					raw.qx[prev],
					raw.qy[prev],
					raw.qz[prev],
					raw.qw[prev],
				)
			) {
				iu[nU++] = cur
			}
		}
		if (nU < max(80, minSamples / 2)) return 0.0

		// Stable sort by t_r = tSampleS (already t_rec - age*1e-3 when valid)
		val tR = DoubleArray(nU) { raw.tSampleS[iu[it]] }
		val order = sortIndicesByTime(tR, nU)
		val iuSorted = IntArray(nU)
		val tSorted = DoubleArray(nU)
		var nKeep = 0
		for (k in 0 until nU) {
			val oi = order[k]
			val tk = tR[oi]
			if (nKeep == 0 || tk - tSorted[nKeep - 1] > 1e-4) {
				iuSorted[nKeep] = iu[oi]
				tSorted[nKeep] = tk
				nKeep++
			}
		}
		if (nKeep < 80 || (tSorted[nKeep - 1] - tSorted[0]) < 2.0) return 0.0

		val dt2 = 0.005
		val tStart = tSorted[0] + 0.05
		val tEnd = tSorted[nKeep - 1] - 0.05
		val n2 = ceil((tEnd - tStart) / dt2).toInt()
		if (n2 < minSamples) return 0.0

		val p2x = DoubleArray(n2)
		val p2y = DoubleArray(n2)
		val p2z = DoubleArray(n2)
		val lv2x = DoubleArray(n2)
		val lv2y = DoubleArray(n2)
		val lv2z = DoubleArray(n2)
		val r2 = Array(9) { DoubleArray(n2) }
		resampleOptical200Hz(raw, iuSorted, tSorted, nKeep, tStart, dt2, n2, p2x, p2y, p2z, lv2x, lv2y, lv2z, r2)

		val dp2x = DoubleArray(n2)
		val dp2y = DoubleArray(n2)
		val dp2z = DoubleArray(n2)
		val dw2x = DoubleArray(n2)
		val dw2y = DoubleArray(n2)
		val dw2z = DoubleArray(n2)
		computeOptical200HzDerivs(p2x, p2y, p2z, r2, dt2, n2, dp2x, dp2y, dp2z, dw2x, dw2y, dw2z)

		val gapOk = BooleanArray(n2) { true }
		val padS = 2.0 * dt2
		for (gi in 0 until nKeep - 1) {
			if (tSorted[gi + 1] - tSorted[gi] > 0.15) {
				val gLo = tSorted[gi] - padS
				val gHi = tSorted[gi + 1] + padS
				for (i in 0 until n2) {
					val ti = tStart + i * dt2
					if (ti >= gLo && ti <= gHi) gapOk[i] = false
				}
			}
		}

		val ma = BooleanArray(n2)
		var nMa = 0
		for (i in 0 until n2) {
			if (!gapOk[i]) continue
			val vmag = sqrt(lv2x[i] * lv2x[i] + lv2y[i] * lv2y[i] + lv2z[i] * lv2z[i])
			val wmag = sqrt(dw2x[i] * dw2x[i] + dw2y[i] * dw2y[i] + dw2z[i] * dw2z[i])
			if (vmag > 0.12 || wmag > 0.35) {
				ma[i] = true
				nMa++
			}
		}
		if (nMa < 150) return 0.0

		val drOut = DoubleArray(3)
		val rms0 = evalOpticalLeadShift(0, n2, dp2x, dp2y, dp2z, lv2x, lv2y, lv2z, r2, dw2x, dw2y, dw2z, ma, gapOk, drOut)
		var bestMs = 0
		var bestRms = rms0
		var bestDNorm = sqrt(drOut[0] * drOut[0] + drOut[1] * drOut[1] + drOut[2] * drOut[2])
		var sMs = -maxLagMs
		while (sMs <= maxLagMs) {
			val rms = evalOpticalLeadShift(sMs, n2, dp2x, dp2y, dp2z, lv2x, lv2y, lv2z, r2, dw2x, dw2y, dw2z, ma, gapOk, drOut)
			if (rms < bestRms) {
				bestRms = rms
				bestMs = sMs
				bestDNorm = sqrt(drOut[0] * drOut[0] + drOut[1] * drOut[1] + drOut[2] * drOut[2])
			}
			sMs += 5
		}
		val impr = (rms0 - bestRms) / max(rms0, 1e-9)
		return if (impr >= 0.05 && bestDNorm <= 0.15 && bestRms.isFinite()) {
			-bestMs.toDouble() * 1e-3
		} else {
			0.0
		}
	}

	private fun resampleOptical200Hz(
		raw: CalibV34RawSingleSensor,
		iu: IntArray,
		tSorted: DoubleArray,
		nKeep: Int,
		tStart: Double,
		dt2: Double,
		n2: Int,
		p2x: DoubleArray,
		p2y: DoubleArray,
		p2z: DoubleArray,
		lv2x: DoubleArray,
		lv2y: DoubleArray,
		lv2z: DoubleArray,
		r2: Array<DoubleArray>,
	) {
		val lvx = raw.linVelX!!
		val lvy = raw.linVelY!!
		val lvz = raw.linVelZ!!
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rOut = DoubleArray(9)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)
		var seg = 0
		var cachedSeg = -1
		for (i in 0 until n2) {
			val ti = (tStart + i * dt2).coerceIn(tSorted[0], tSorted[nKeep - 1])
			while (seg + 1 < nKeep - 1 && tSorted[seg + 1] <= ti) seg++
			val t0 = tSorted[seg]
			val t1 = tSorted[seg + 1]
			val alpha = if (t1 > t0) ((ti - t0) / (t1 - t0)).coerceIn(0.0, 1.0) else 0.0
			val i0 = iu[seg]
			val i1 = iu[seg + 1]
			val oneM = 1.0 - alpha
			p2x[i] = oneM * raw.vx[i0] + alpha * raw.vx[i1]
			p2y[i] = oneM * raw.vy[i0] + alpha * raw.vy[i1]
			p2z[i] = oneM * raw.vz[i0] + alpha * raw.vz[i1]
			lv2x[i] = oneM * lvx[i0] + alpha * lvx[i1]
			lv2y[i] = oneM * lvy[i0] + alpha * lvy[i1]
			lv2z[i] = oneM * lvz[i0] + alpha * lvz[i1]
			if (cachedSeg != seg) {
				IkMath.quatToMat3(raw.qx[i0].toDouble(), raw.qy[i0].toDouble(), raw.qz[i0].toDouble(), raw.qw[i0].toDouble(), rA, 0)
				IkMath.quatToMat3(raw.qx[i1].toDouble(), raw.qy[i1].toDouble(), raw.qz[i1].toDouble(), raw.qw[i1].toDouble(), rB, 0)
				cachedSeg = seg
			}
			IkMath.slerpMat3(rA, 0, rB, 0, alpha, rOut, 0, w9, w3)
			for (c in 0 until 9) r2[c][i] = rOut[c]
		}
	}

	private fun computeOptical200HzDerivs(
		p2x: DoubleArray,
		p2y: DoubleArray,
		p2z: DoubleArray,
		r2: Array<DoubleArray>,
		dt2: Double,
		n2: Int,
		dp2x: DoubleArray,
		dp2y: DoubleArray,
		dp2z: DoubleArray,
		dw2x: DoubleArray,
		dw2y: DoubleArray,
		dw2z: DoubleArray,
	) {
		val inv2Dt = 1.0 / (2.0 * dt2)
		val invDt = 1.0 / dt2
		for (i in 0 until n2) {
			val iPrev: Int
			val iNext: Int
			val scale: Double
			when (i) {
				0 -> {
					iPrev = 0
					iNext = 1
					scale = invDt
				}

				n2 - 1 -> {
					iPrev = n2 - 2
					iNext = n2 - 1
					scale = invDt
				}

				else -> {
					iPrev = i - 1
					iNext = i + 1
					scale = inv2Dt
				}
			}
			dp2x[i] = (p2x[iNext] - p2x[iPrev]) * scale
			dp2y[i] = (p2y[iNext] - p2y[iPrev]) * scale
			dp2z[i] = (p2z[iNext] - p2z[iPrev]) * scale
			val dr00 = (r2[0][iNext] - r2[0][iPrev]) * scale
			val dr01 = (r2[1][iNext] - r2[1][iPrev]) * scale
			val dr02 = (r2[2][iNext] - r2[2][iPrev]) * scale
			val dr10 = (r2[3][iNext] - r2[3][iPrev]) * scale
			val dr11 = (r2[4][iNext] - r2[4][iPrev]) * scale
			val dr12 = (r2[5][iNext] - r2[5][iPrev]) * scale
			val dr20 = (r2[6][iNext] - r2[6][iPrev]) * scale
			val dr21 = (r2[7][iNext] - r2[7][iPrev]) * scale
			val dr22 = (r2[8][iNext] - r2[8][iPrev]) * scale
			// W = dR * R^T; dw = [W[2,1], W[0,2], W[1,0]]
			dw2x[i] = dr20 * r2[3][i] + dr21 * r2[4][i] + dr22 * r2[5][i]
			dw2y[i] = dr00 * r2[6][i] + dr01 * r2[7][i] + dr02 * r2[8][i]
			dw2z[i] = dr10 * r2[0][i] + dr11 * r2[1][i] + dr12 * r2[2][i]
		}
	}

	private fun evalOpticalLeadShift(
		sMs: Int,
		n2: Int,
		dp2x: DoubleArray,
		dp2y: DoubleArray,
		dp2z: DoubleArray,
		lv2x: DoubleArray,
		lv2y: DoubleArray,
		lv2z: DoubleArray,
		r2: Array<DoubleArray>,
		dw2x: DoubleArray,
		dw2y: DoubleArray,
		dw2z: DoubleArray,
		ma: BooleanArray,
		gapOk: BooleanArray,
		drOut: DoubleArray,
	): Double {
		val k = round(sMs / 5.0).toInt()
		val dpOff = if (k >= 0) 0 else -k
		val lvOff = if (k >= 0) k else 0
		val len = n2 - abs(k)
		if (len < 100) return Double.POSITIVE_INFINITY
		var cnt = 0
		for (j in 0 until len) {
			if (ma[dpOff + j] && gapOk[lvOff + j]) cnt++
		}
		if (cnt < 100) return Double.POSITIVE_INFINITY
		val stride = if (cnt > 4000) max(1, cnt / 4000) else 1

		val h9 = DoubleArray(9)
		val rhs = DoubleArray(3)
		val l9 = DoubleArray(9)
		var seen = 0
		for (j in 0 until len) {
			val di = dpOff + j
			val li = lvOff + j
			if (!ma[di] || !gapOk[li]) continue
			val take = (seen % stride) == 0
			seen++
			if (!take) continue
			val r00 = r2[0][di]
			val r01 = r2[1][di]
			val r02 = r2[2][di]
			val r10 = r2[3][di]
			val r11 = r2[4][di]
			val r12 = r2[5][di]
			val r20 = r2[6][di]
			val r21 = r2[7][di]
			val r22 = r2[8][di]
			val wx = r00 * dw2x[di] + r10 * dw2y[di] + r20 * dw2z[di]
			val wy = r01 * dw2x[di] + r11 * dw2y[di] + r21 * dw2z[di]
			val wz = r02 * dw2x[di] + r12 * dw2y[di] + r22 * dw2z[di]
			val dx = dp2x[di] - lv2x[li]
			val dy = dp2y[di] - lv2y[li]
			val dz = dp2z[di] - lv2z[li]
			val rbx = r00 * dx + r10 * dy + r20 * dz
			val rby = r01 * dx + r11 * dy + r21 * dz
			val rbz = r02 * dx + r12 * dy + r22 * dz
			h9[0] += wy * wy + wz * wz
			h9[4] += wx * wx + wz * wz
			h9[8] += wx * wx + wy * wy
			h9[1] -= wx * wy
			h9[2] -= wx * wz
			h9[5] -= wy * wz
			rhs[0] += wz * rby - wy * rbz
			rhs[1] += -wz * rbx + wx * rbz
			rhs[2] += wy * rbx - wx * rby
		}
		h9[0] += 1e-4
		h9[4] += 1e-4
		h9[8] += 1e-4
		h9[3] = h9[1]
		h9[6] = h9[2]
		h9[7] = h9[5]
		if (!IkMath.solveSpdCholeskyInPlace(3, h9, rhs, drOut, l9, 1e-12, false)) {
			return Double.POSITIVE_INFINITY
		}
		val drx = drOut[0]
		val dry = drOut[1]
		val drz = drOut[2]
		var sumSq = 0.0
		var nUsed = 0
		seen = 0
		for (j in 0 until len) {
			val di = dpOff + j
			val li = lvOff + j
			if (!ma[di] || !gapOk[li]) continue
			val take = (seen % stride) == 0
			seen++
			if (!take) continue
			val r00 = r2[0][di]
			val r01 = r2[1][di]
			val r02 = r2[2][di]
			val r10 = r2[3][di]
			val r11 = r2[4][di]
			val r12 = r2[5][di]
			val r20 = r2[6][di]
			val r21 = r2[7][di]
			val r22 = r2[8][di]
			val wx = r00 * dw2x[di] + r10 * dw2y[di] + r20 * dw2z[di]
			val wy = r01 * dw2x[di] + r11 * dw2y[di] + r21 * dw2z[di]
			val wz = r02 * dw2x[di] + r12 * dw2y[di] + r22 * dw2z[di]
			val dx = dp2x[di] - lv2x[li]
			val dy = dp2y[di] - lv2y[li]
			val dz = dp2z[di] - lv2z[li]
			val rbx = r00 * dx + r10 * dy + r20 * dz - (wy * drz - wz * dry)
			val rby = r01 * dx + r11 * dy + r21 * dz - (wz * drx - wx * drz)
			val rbz = r02 * dx + r12 * dy + r22 * dz - (wx * dry - wy * drx)
			sumSq += rbx * rbx + rby * rby + rbz * rbz
			nUsed++
		}
		return if (nUsed > 0) sqrt(sumSq / nUsed.toDouble()) else Double.POSITIVE_INFINITY
	}

	internal fun shiftPrecondOpticalInPlace(ps: CalibV34PrecondSensor, tauS: Double) {
		val n = ps.nGrid
		if (n < 2) return
		val tMax = (n - 1) * DT_GRID
		val tQ = DoubleArray(n) { (it * DT_GRID + tauS).coerceIn(0.0, tMax) }
		val idxN = IntArray(n) { round(tQ[it] / DT_GRID).toInt().coerceIn(0, n - 1) }

		val oldFlags = ps.flags
		val newFlags = ByteArray(n) { oldFlags[idxN[it]] }
		ps.flags = newFlags

		ps.vx = shiftFloatNaturalSpline(ps.vx, tQ, idxN)
		ps.vy = shiftFloatNaturalSpline(ps.vy, tQ, idxN)
		ps.vz = shiftFloatNaturalSpline(ps.vz, tQ, idxN)
		shiftQuatSlerpInPlace(ps, tQ, idxN)
		if (ps.omegaMagDps.size == n) {
			computeOmegaMagDpsFromQuat(ps.qx, ps.qy, ps.qz, ps.qw, ps.flags, ps.omegaMagDps)
		}
	}

	private fun shiftFloatNaturalSpline(src: FloatArray, tQ: DoubleArray, idxN: IntArray): FloatArray {
		val n = src.size
		val fin = BooleanArray(n)
		var nFin = 0
		for (i in 0 until n) {
			if (src[i].isFinite()) {
				fin[i] = true
				nFin++
			}
		}
		val out = FloatArray(n) { Float.NaN }
		if (nFin < 2) return out
		val tV = DoubleArray(nFin)
		val yV = DoubleArray(nFin)
		var w = 0
		for (i in 0 until n) {
			if (fin[i]) {
				tV[w] = i * DT_GRID
				yV[w] = src[i].toDouble()
				w++
			}
		}
		val useSpline = nFin >= 4
		val sw = SplineWorkspace()
		if (useSpline) {
			solveCubicSplineM2(tV, 0, nFin, yV, notAKnot = false, sw = sw)
		}
		var hint = 0
		for (i in 0 until n) {
			if (!fin[idxN[i]]) continue
			val tq = tQ[i]
			while (hint + 1 < nFin - 1 && tV[hint + 1] <= tq) hint++
			while (hint > 0 && tV[hint] > tq) hint--
			out[i] = evalInterpAtKnot(tV, 0, yV, sw.m2, useSpline, tq, hint).toFloat()
		}
		return out
	}

	private fun shiftQuatSlerpInPlace(ps: CalibV34PrecondSensor, tQ: DoubleArray, idxN: IntArray) {
		val n = ps.nGrid
		val fin = BooleanArray(n)
		var nFin = 0
		for (i in 0 until n) {
			val x = ps.qx[i].toDouble()
			val y = ps.qy[i].toDouble()
			val z = ps.qz[i].toDouble()
			val w = ps.qw[i].toDouble()
			if (x.isFinite() && y.isFinite() && z.isFinite() && w.isFinite() && (x * x + y * y + z * z + w * w) > 0.25) {
				fin[i] = true
				nFin++
			}
		}
		if (nFin == 0) return
		val idxV = IntArray(nFin)
		var w = 0
		for (i in 0 until n) {
			if (fin[i]) idxV[w++] = i
		}
		val outQx = FloatArray(n)
		val outQy = FloatArray(n)
		val outQz = FloatArray(n)
		val outQw = FloatArray(n) { 1f }
		if (nFin == 1) {
			val only = idxV[0]
			for (i in 0 until n) {
				if (fin[idxN[i]]) {
					outQx[i] = ps.qx[only]
					outQy[i] = ps.qy[only]
					outQz[i] = ps.qz[only]
					outQw[i] = ps.qw[only]
				}
			}
			ps.qx = outQx
			ps.qy = outQy
			ps.qz = outQz
			ps.qw = outQw
			return
		}
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rOut = DoubleArray(9)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)
		val q4 = DoubleArray(4)
		val tFirst = idxV[0] * DT_GRID
		val tLast = idxV[nFin - 1] * DT_GRID
		var seg = 0
		var cachedSeg = -1
		var hasPrev = false
		var pqx = 0.0
		var pqy = 0.0
		var pqz = 0.0
		var pqw = 1.0
		for (i in 0 until n) {
			if (!fin[idxN[i]]) {
				hasPrev = false
				continue
			}
			val tq = tQ[i].coerceIn(tFirst, tLast)
			while (seg + 1 < nFin - 1 && idxV[seg + 1] * DT_GRID <= tq) seg++
			val i0 = idxV[seg]
			val i1 = idxV[seg + 1]
			val t0 = i0 * DT_GRID
			val t1 = i1 * DT_GRID
			val alpha = if (t1 > t0) ((tq - t0) / (t1 - t0)).coerceIn(0.0, 1.0) else 0.0
			if (cachedSeg != seg) {
				IkMath.quatToMat3(ps.qx[i0].toDouble(), ps.qy[i0].toDouble(), ps.qz[i0].toDouble(), ps.qw[i0].toDouble(), rA, 0)
				IkMath.quatToMat3(ps.qx[i1].toDouble(), ps.qy[i1].toDouble(), ps.qz[i1].toDouble(), ps.qw[i1].toDouble(), rB, 0)
				cachedSeg = seg
			}
			IkMath.slerpMat3(rA, 0, rB, 0, alpha, rOut, 0, w9, w3)
			IkMath.mat3ToQuatInto(rOut, 0, q4, 0)
			if (hasPrev && (q4[0] * pqx + q4[1] * pqy + q4[2] * pqz + q4[3] * pqw) < 0.0) {
				q4[0] = -q4[0]
				q4[1] = -q4[1]
				q4[2] = -q4[2]
				q4[3] = -q4[3]
			}
			pqx = q4[0]
			pqy = q4[1]
			pqz = q4[2]
			pqw = q4[3]
			hasPrev = true
			outQx[i] = pqx.toFloat()
			outQy[i] = pqy.toFloat()
			outQz[i] = pqz.toFloat()
			outQw[i] = pqw.toFloat()
		}
		ps.qx = outQx
		ps.qy = outQy
		ps.qz = outQz
		ps.qw = outQw
	}

	// ---- Exact mathematical building blocks (also unit-tested directly) ----

	internal fun besselI0(x: Double): Double {
		val ax = abs(x)
		val quarterX2 = 0.25 * ax * ax
		var sum = 1.0
		var term = 1.0
		var k = 1
		while (k < 64) {
			term *= quarterX2 / (k.toDouble() * k.toDouble())
			sum += term
			if (term <= 1e-16 * sum) break
			k++
		}
		return sum
	}

	internal fun buildKaiserFir(numTaps: Int, fcHz: Double, fsHz: Double, beta: Double): DoubleArray {
		val h = DoubleArray(numTaps)
		val alpha = 0.5 * (numTaps - 1)
		val fNorm = 2.0 * fcHz / fsHz
		val invI0Beta = 1.0 / besselI0(beta)
		var sum = 0.0
		for (k in 0 until numTaps) {
			val m = k.toDouble() - alpha
			val fm = fNorm * m
			val sinc = if (abs(fm) < 1e-12) 1.0 else sin(PI * fm) / (PI * fm)
			val ratio = if (alpha > 0.0) m / alpha else 0.0
			val arg = max(0.0, 1.0 - ratio * ratio)
			val win = besselI0(beta * sqrt(arg)) * invI0Beta
			val v = fNorm * sinc * win
			h[k] = v
			sum += v
		}
		if (abs(sum) > 1e-15) {
			val invSum = 1.0 / sum
			for (k in 0 until numTaps) h[k] *= invSum
		}
		return h
	}

	internal fun buildSos(isButter: Boolean, fcHz: Double, fsHz: Double): DoubleArray {
		val k = tan(PI * fcHz / fsHz)
		val k2 = k * k
		val b0: Double
		val b1: Double
		val b2: Double
		val a1: Double
		val a2: Double
		if (isButter) {
			val sq2 = sqrt(2.0)
			val d = 1.0 + sq2 * k + k2
			b0 = k2 / d
			b1 = 2.0 * b0
			b2 = b0
			a1 = 2.0 * (k2 - 1.0) / d
			a2 = (1.0 - sq2 * k + k2) / d
		} else {
			val opk = 1.0 + k
			val d = opk * opk
			val omk = 1.0 - k
			b0 = k2 / d
			b1 = 2.0 * b0
			b2 = b0
			a1 = 2.0 * (k2 - 1.0) / d
			a2 = (omk * omk) / d
		}
		val ySs = (b0 + b1 + b2) / (1.0 + a1 + a2)
		val zi0 = ySs - b0
		val zi1 = b2 - a2 * ySs
		return doubleArrayOf(b0, b1, b2, a1, a2, zi0, zi1)
	}

	internal fun solveCubicSplineM2(
		t: DoubleArray,
		tOff: Int,
		n: Int,
		y: DoubleArray,
		notAKnot: Boolean,
		sw: SplineWorkspace,
	) {
		val kCnt = n - 2
		sw.ensure(kCnt)
		val cPrime = sw.cPrime
		val m2 = sw.m2
		for (j in 0 until kCnt) {
			val idx = j + 1
			val hL = t[tOff + idx] - t[tOff + idx - 1]
			val hR = t[tOff + idx + 1] - t[tOff + idx]
			val rhs = 6.0 * ((y[idx + 1] - y[idx]) / hR - (y[idx] - y[idx - 1]) / hL)
			val a: Double
			val b: Double
			val c: Double
			if (notAKnot && j == 0) {
				a = 0.0
				b = (hL + hR) * (hL + 2.0 * hR) / hR
				c = (hR * hR - hL * hL) / hR
			} else if (notAKnot && j == kCnt - 1) {
				a = (hL * hL - hR * hR) / hL
				b = (hL + hR) * (2.0 * hL + hR) / hL
				c = 0.0
			} else {
				a = if (j == 0) 0.0 else hL
				b = 2.0 * (hL + hR)
				c = if (j == kCnt - 1) 0.0 else hR
			}
			if (j == 0) {
				val invB = 1.0 / b
				cPrime[0] = c * invB
				m2[1] = rhs * invB
			} else {
				val invDen = 1.0 / (b - a * cPrime[j - 1])
				cPrime[j] = c * invDen
				m2[j + 1] = (rhs - a * m2[j]) * invDen
			}
		}
		for (j in kCnt - 2 downTo 0) {
			m2[j + 1] -= cPrime[j] * m2[j + 2]
		}
		if (notAKnot) {
			val h0 = t[tOff + 1] - t[tOff]
			val h1 = t[tOff + 2] - t[tOff + 1]
			m2[0] = ((h0 + h1) * m2[1] - h0 * m2[2]) / h1
			val hNm3 = t[tOff + n - 2] - t[tOff + n - 3]
			val hNm2 = t[tOff + n - 1] - t[tOff + n - 2]
			m2[n - 1] = ((hNm3 + hNm2) * m2[n - 2] - hNm2 * m2[n - 3]) / hNm3
		} else {
			m2[0] = 0.0
			m2[n - 1] = 0.0
		}
	}

	private fun solveCubicSplineM2x3(
		t: DoubleArray,
		tOff: Int,
		n: Int,
		y0: DoubleArray,
		y1: DoubleArray,
		y2: DoubleArray,
		sw: SplineWorkspace,
	) {
		val kCnt = n - 2
		sw.ensure3(kCnt)
		val cPrime = sw.cPrime
		val m20 = sw.m2
		val m21 = sw.m2B
		val m22 = sw.m2C
		for (j in 0 until kCnt) {
			val idx = j + 1
			val hL = t[tOff + idx] - t[tOff + idx - 1]
			val hR = t[tOff + idx + 1] - t[tOff + idx]
			val rhs0 = 6.0 * ((y0[idx + 1] - y0[idx]) / hR - (y0[idx] - y0[idx - 1]) / hL)
			val rhs1 = 6.0 * ((y1[idx + 1] - y1[idx]) / hR - (y1[idx] - y1[idx - 1]) / hL)
			val rhs2 = 6.0 * ((y2[idx + 1] - y2[idx]) / hR - (y2[idx] - y2[idx - 1]) / hL)
			val a: Double
			val b: Double
			val c: Double
			if (j == 0) {
				a = 0.0
				b = (hL + hR) * (hL + 2.0 * hR) / hR
				c = (hR * hR - hL * hL) / hR
			} else if (j == kCnt - 1) {
				a = (hL * hL - hR * hR) / hL
				b = (hL + hR) * (2.0 * hL + hR) / hL
				c = 0.0
			} else {
				a = hL
				b = 2.0 * (hL + hR)
				c = hR
			}
			if (j == 0) {
				val invB = 1.0 / b
				cPrime[0] = c * invB
				m20[1] = rhs0 * invB
				m21[1] = rhs1 * invB
				m22[1] = rhs2 * invB
			} else {
				val invDen = 1.0 / (b - a * cPrime[j - 1])
				cPrime[j] = c * invDen
				m20[j + 1] = (rhs0 - a * m20[j]) * invDen
				m21[j + 1] = (rhs1 - a * m21[j]) * invDen
				m22[j + 1] = (rhs2 - a * m22[j]) * invDen
			}
		}
		for (j in kCnt - 2 downTo 0) {
			val cp = cPrime[j]
			m20[j + 1] -= cp * m20[j + 2]
			m21[j + 1] -= cp * m21[j + 2]
			m22[j + 1] -= cp * m22[j + 2]
		}
		val h0 = t[tOff + 1] - t[tOff]
		val h1 = t[tOff + 2] - t[tOff + 1]
		m20[0] = ((h0 + h1) * m20[1] - h0 * m20[2]) / h1
		m21[0] = ((h0 + h1) * m21[1] - h0 * m21[2]) / h1
		m22[0] = ((h0 + h1) * m22[1] - h0 * m22[2]) / h1
		val hNm3 = t[tOff + n - 2] - t[tOff + n - 3]
		val hNm2 = t[tOff + n - 1] - t[tOff + n - 2]
		m20[n - 1] = ((hNm3 + hNm2) * m20[n - 2] - hNm2 * m20[n - 3]) / hNm3
		m21[n - 1] = ((hNm3 + hNm2) * m21[n - 2] - hNm2 * m21[n - 3]) / hNm3
		m22[n - 1] = ((hNm3 + hNm2) * m22[n - 2] - hNm2 * m22[n - 3]) / hNm3
	}

	internal fun evalCubicSpline(
		t: DoubleArray,
		tOff: Int,
		n: Int,
		y: DoubleArray,
		notAKnot: Boolean,
		tQuery: DoubleArray,
	): DoubleArray {
		val sw = SplineWorkspace()
		val useSpline = n >= 4
		if (useSpline) {
			solveCubicSplineM2(t, tOff, n, y, notAKnot, sw)
		}
		val out = DoubleArray(tQuery.size)
		var hint = 0
		for (i in tQuery.indices) {
			val tq = tQuery[i]
			while (hint + 1 < n - 1 && t[tOff + hint + 1] <= tq) hint++
			while (hint > 0 && t[tOff + hint] > tq) hint--
			out[i] = evalInterpAtKnot(t, tOff, y, sw.m2, useSpline, tq, hint)
		}
		return out
	}

	private fun evalInterp(
		t: DoubleArray,
		tOff: Int,
		n: Int,
		y: DoubleArray,
		m2: DoubleArray,
		useSpline: Boolean,
		tq: Double,
		hint: Int,
	): Double {
		var k = hint.coerceIn(0, n - 2)
		while (k + 1 < n - 1 && t[tOff + k + 1] <= tq) k++
		while (k > 0 && t[tOff + k] > tq) k--
		return evalInterpAtKnot(t, tOff, y, m2, useSpline, tq, k)
	}

	private fun evalInterpAtKnot(
		t: DoubleArray,
		tOff: Int,
		y: DoubleArray,
		m2: DoubleArray,
		useSpline: Boolean,
		tq: Double,
		k: Int,
	): Double {
		val tk = t[tOff + k]
		val h = t[tOff + k + 1] - tk
		val dx = tq - tk
		if (!useSpline) {
			val alpha = if (h > 0.0) (dx / h).coerceIn(0.0, 1.0) else 0.0
			return y[k] + alpha * (y[k + 1] - y[k])
		}
		val mk = m2[k]
		val mk1 = m2[k + 1]
		val c1 = (y[k + 1] - y[k]) / h - h * (2.0 * mk + mk1) / 6.0
		val c2 = 0.5 * mk
		val c3 = (mk1 - mk) / (6.0 * h)
		return y[k] + dx * (c1 + dx * (c2 + dx * c3))
	}

	private fun linearInterp(t: DoubleArray, tOff: Int, n: Int, y: DoubleArray, tq: Double): Double {
		if (tq <= t[tOff]) return y[0]
		if (tq >= t[tOff + n - 1]) return y[n - 1]
		var l = 0
		var r = n - 2
		while (l <= r) {
			val mid = (l + r) ushr 1
			if (t[tOff + mid] <= tq) l = mid + 1 else r = mid - 1
		}
		val k = r.coerceIn(0, n - 2)
		val h = t[tOff + k + 1] - t[tOff + k]
		val alpha = if (h > 0.0) (tq - t[tOff + k]) / h else 0.0
		return y[k] + alpha * (y[k + 1] - y[k])
	}

	private fun lowerBoundGrid(nGrid: Int, target: Double): Int {
		var l = 0
		var r = nGrid
		while (l < r) {
			val mid = (l + r) ushr 1
			if (mid * DT_GRID < target) l = mid + 1 else r = mid
		}
		return l
	}

	private fun upperBoundGrid(nGrid: Int, target: Double): Int {
		var l = 0
		var r = nGrid
		while (l < r) {
			val mid = (l + r) ushr 1
			if (mid * DT_GRID <= target) l = mid + 1 else r = mid
		}
		return l
	}

	private fun quatAngleDegAtan2(
		ax: Double,
		ay: Double,
		az: Double,
		aw: Double,
		bx: Double,
		by: Double,
		bz: Double,
		bw: Double,
	): Double {
		val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
		val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
		if (na <= 1e-12 || nb <= 1e-12) return 0.0
		val ia = 1.0 / na
		val ib = 1.0 / nb
		val axn = ax * ia
		val ayn = ay * ia
		val azn = az * ia
		val awn = aw * ia
		val bxn = bx * ib
		val byn = by * ib
		val bzn = bz * ib
		val bwn = bw * ib
		// q_rel = conj(a) * b
		val rw = abs(awn * bwn + axn * bxn + ayn * byn + azn * bzn)
		val rx = awn * bxn - axn * bwn - ayn * bzn + azn * byn
		val ry = awn * byn + axn * bzn - ayn * bwn - azn * bxn
		val rz = awn * bzn - axn * byn + ayn * bxn - azn * bwn
		return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * IkDefaults.RAD_TO_DEG
	}

	private fun mat3Det(m: DoubleArray): Double = m[0] *
		(m[4] * m[8] - m[5] * m[7]) -
		m[1] *
		(m[3] * m[8] - m[5] * m[6]) +
		m[2] *
		(m[3] * m[7] - m[4] * m[6])

	private fun sortIndicesByTime(t: DoubleArray, n: Int): IntArray {
		val idx = IntArray(n) { it }
		val tmp = IntArray(n)
		mergeSortIdx(idx, tmp, t, 0, n)
		return idx
	}

	private fun mergeSortIdx(idx: IntArray, tmp: IntArray, key: DoubleArray, lo: Int, hi: Int) {
		val len = hi - lo
		if (len <= 16) {
			for (i in lo + 1 until hi) {
				val v = idx[i]
				val kv = key[v]
				var j = i - 1
				while (j >= lo && key[idx[j]] > kv) {
					idx[j + 1] = idx[j]
					j--
				}
				idx[j + 1] = v
			}
			return
		}
		val mid = (lo + hi) ushr 1
		mergeSortIdx(idx, tmp, key, lo, mid)
		mergeSortIdx(idx, tmp, key, mid, hi)
		var i = lo
		var j = mid
		var k = lo
		while (i < mid && j < hi) {
			if (key[idx[i]] <= key[idx[j]]) {
				tmp[k++] = idx[i++]
			} else {
				tmp[k++] = idx[j++]
			}
		}
		while (i < mid) tmp[k++] = idx[i++]
		while (j < hi) tmp[k++] = idx[j++]
		System.arraycopy(tmp, lo, idx, lo, len)
	}
}

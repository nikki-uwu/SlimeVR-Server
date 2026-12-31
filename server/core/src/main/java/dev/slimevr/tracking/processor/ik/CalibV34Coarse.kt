package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.ALL_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_L
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_R
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_LOWER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_STRAP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_SVF_BODY
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.isOptical
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.sensorToImu
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Selected yaw reference epoch for R_stand across R7, R8, R10, and R12. */
internal data class RStandAnchorSelection(
	val i0: Int,
	val source: String,
	val hmdYawStandRad: Double,
)

/** Returns true when R5 flagged the capture as lying-only. */
internal fun isLyingOnlyClip(regimes: CalibV34RegimesResult): Boolean = regimes.lyingOnlyClip

/** Select the R_stand yaw epoch only; drift time, height, and slip retention stay separate. */
internal fun resolveRStandAnchor(
	regimes: CalibV34RegimesResult,
	nGrid: Int,
	fallbackI0: Int,
): RStandAnchorSelection {
	val lyingOnly = isLyingOnlyClip(regimes)
	if (!lyingOnly &&
		!regimes.standAnchorCleanUsedFallback &&
		regimes.standAnchorCleanIdx in 0 until nGrid &&
		regimes.hmdYawStandCleanRad.isFinite()
	) {
		return RStandAnchorSelection(
			i0 = regimes.standAnchorCleanIdx,
			source = "stand_anchor_clean",
			hmdYawStandRad = regimes.hmdYawStandCleanRad,
		)
	}
	val i0Fb = fallbackI0.coerceIn(0, max(0, nGrid - 1))
	return RStandAnchorSelection(
		i0 = i0Fb,
		source = "stand_anchor",
		hmdYawStandRad = regimes.hmdYawStandRad,
	)
}

/**
 * Brick 2 (Stage R7): Scale-free 72-bin full-circle S^1 coarse heading search,
 * Hermitian synchronization (via 2N x 2N real symmetric Jacobi), and decoupled
 * local/global observability excitation gates.
 */
internal object CalibV34Coarse {

	private const val EPS = 1e-12
	private const val RAD_TO_DEG = 180.0 / PI
	private const val DEG_TO_RAD = PI / 180.0
	private const val N_GRID_S1 = 72
	private const val RIDGE = 0.05
	private const val MIN_AVG_POW = 0.02
	private const val MIN_BASIN_SEP_DEG = 45.0

	private class EdgeSpec(
		val sa: Int,
		val sb: Int,
		val band: Int,
		val subsys: Int,
		val isOptAnchor: Boolean,
		val fallbackOnly: Boolean,
		val pairedKey: String?,
	)

	private val EDGE_SPECS = arrayOf(
		EdgeSpec(S_HEAD, S_CHEST, BAND_BODY_3_5HZ, SUBSYS_HEAD, true, false, "head_chest_body"),
		EdgeSpec(S_L_CTRL, S_L_UA, BAND_ARM_1_5HZ, SUBSYS_ARM_L, true, false, "arm_L_ch_a"),
		EdgeSpec(S_R_CTRL, S_R_UA, BAND_ARM_1_5HZ, SUBSYS_ARM_R, true, false, "arm_R_ch_a"),
		EdgeSpec(S_CHEST, S_WAIST, BAND_BODY_3_5HZ, SUBSYS_SVF_BODY, false, false, "chest_waist_body"),
		EdgeSpec(S_WAIST, S_HIP, BAND_BODY_3_5HZ, SUBSYS_SVF_BODY, false, false, "waist_hip_body"),
		EdgeSpec(S_CHEST, S_HIP, BAND_BODY_3_5HZ, SUBSYS_SVF_BODY, false, false, "chest_hip_body"),
		EdgeSpec(S_HIP, S_L_TH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, false, "hip_th_L_body"),
		EdgeSpec(S_HIP, S_R_TH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, false, "hip_th_R_body"),
		EdgeSpec(S_WAIST, S_L_TH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, true, null),
		EdgeSpec(S_WAIST, S_R_TH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, true, null),
		EdgeSpec(S_L_TH, S_L_SH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, false, "th_sh_L_body"),
		EdgeSpec(S_R_TH, S_R_SH, BAND_BODY_3_5HZ, SUBSYS_LOWER, false, false, "th_sh_R_body"),
		EdgeSpec(S_CHEST, S_L_UA, BAND_ARM_1_5HZ, SUBSYS_ARM_L, false, false, "chest_ua_L_arm"),
		EdgeSpec(S_CHEST, S_R_UA, BAND_ARM_1_5HZ, SUBSYS_ARM_R, false, false, "chest_ua_R_arm"),
	)

	private class EdgeResult(
		val sa: Int,
		val sb: Int,
		val isOptAnchor: Boolean,
		val usable: Boolean,
		val strong: Boolean,
		val dpsiRad: Double,
		val dpsi2Rad: Double,
		val r2: Double,
		val basinMargin: Double,
		val fimCurvNorm: Double,
		val graphWeight: Double,
	)

	private class VarProMoments(
		val gII: DoubleArray, // 9
		val gJJ: DoubleArray, // 9
		val gVecI: DoubleArray, // 3
		val gVecJ: DoubleArray, // 3
		val cII: Double,
		val cJJ: Double,
		val m0BB: DoubleArray, // 9
		val mcBB: DoubleArray, // 9
		val msBB: DoubleArray, // 9
		val m0BA: DoubleArray, // 3
		val mcBA: DoubleArray, // 3
		val msBA: DoubleArray, // 3
		val m0AB: DoubleArray, // 3
		val mcAB: DoubleArray, // 3
		val msAB: DoubleArray, // 3
		val c0AA: Double,
		val ccAA: Double,
		val csAA: Double,
	)

	private class SyncResult(
		val phiRel: DoubleArray, // length 9
		val inMainComp: BooleanArray, // length 9
	)

	private class YawTravelStats(
		val psiBody0Rad: Double,
		val standDiffDeg: Double,
		val torsoYawRangeDeg: Double,
		val hmdHorizTravelM: Double,
		val hmdHorizTravelFrac: Double,
		val hmdHorizSpanFrac: Double,
	)

	fun runCoarseSearch(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		bodyBand: CalibV34BandCopy,
		armBand: CalibV34BandCopy?,
		calibratedBonesM: DoubleArray? = null,
		scaleSource: String = "none",
		opticalFrameStatus: String? = null,
	): CalibV34CoarseResult {
		val effOpticalFrameStatus = opticalFrameStatus
			?: estimateOpticalFrameStatusFromPrecond(precond, balance.dtS)
		val n = precond.nGrid

		// Lazily stream 1.5 Hz arm sensors ONLY if armBand == null and arm IMUs are present
		val localArmSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		val armNeeded = armBand == null &&
			(
				isPrecondSensorUsable(precond, polarity, S_L_UA) ||
					isPrecondSensorUsable(precond, polarity, S_R_UA)
				)
		if (armNeeded) {
			for (s in intArrayOf(S_CHEST, S_L_UA, S_R_UA, S_L_CTRL, S_R_CTRL)) {
				val ps = precond.sensors[s]
				if (ps != null && isPrecondSensorUsable(precond, polarity, s)) {
					localArmSensors[s] = CalibV34Regimes.filterSingleSensorSos(
						ps,
						BAND_ARM_1_5HZ,
						kindSvf4 = true,
						fcHz = 1.5,
						tailS = 1.10,
						computeK = true,
					)
				}
			}
		}

		fun getBandSensor(band: Int, s: Int): CalibV34BandSensor? = when (band) {
			BAND_BODY_3_5HZ -> bodyBand.sensors[s]
			BAND_ARM_1_5HZ -> armBand?.sensors?.get(s) ?: localArmSensors[s]
			else -> null
		}

		// Identify active usable IMUs in canonical ALL_IMU_ORDER
		val isActive = BooleanArray(NUM_IMU)
		var nActive = 0
		for (imu in ALL_IMU_ORDER) {
			val s = imuToSensor(imu)
			val b = if (imu == IMU_L_UA || imu == IMU_R_UA) BAND_ARM_1_5HZ else BAND_BODY_3_5HZ
			if (isSensorUsableForR7(precond, polarity, getBandSensor(b, s), s)) {
				isActive[imu] = true
				nActive++
			}
		}

		// Cache fallback K arrays if any band sensor lacks precomputed K
		val bodyKCache = arrayOfNulls<Array<FloatArray>>(NUM_SENSORS)
		val armKCache = arrayOfNulls<Array<FloatArray>>(NUM_SENSORS)
		fun getK(band: Int, s: Int, bs: CalibV34BandSensor): Array<FloatArray> {
			val pre = bs.k
			if (pre != null) return pre
			val cache = if (band == BAND_BODY_3_5HZ) bodyKCache else armKCache
			val hit = cache[s]
			if (hit != null) return hit
			val ps = precond.sensors[s]!!
			val built = CalibV34Regimes.d2UniformChunkedFromQuats(
				bs.qx ?: ps.qx,
				bs.qy ?: ps.qy,
				bs.qz ?: ps.qz,
				bs.qw ?: ps.qw,
				bs.flags,
				DT_GRID,
			)
			cache[s] = built
			return built
		}

		// --- R7a: Pairwise S^1 VarPro edge evaluation ---
		val edges = ArrayList<EdgeResult>(EDGE_SPECS.size)
		var hcEdge: EdgeResult? = null
		val hipOk = isActive[IMU_HIP]

		for (spec in EDGE_SPECS) {
			if (spec.fallbackOnly && hipOk) continue
			val bsA = getBandSensor(spec.band, spec.sa)
			val bsB = getBandSensor(spec.band, spec.sb)
			if (!isSensorUsableForR7(precond, polarity, bsA, spec.sa) ||
				!isSensorUsableForR7(precond, polarity, bsB, spec.sb)
			) {
				continue
			}
			val pairOk = buildPairedDerivMask(balance, spec.band, spec.sa, spec.sb, spec.pairedKey, n)
			val pairCount = countTrue(pairOk)
			if (pairCount < 10) continue

			val wBuf = FloatArray(n)
			var nEffInit = selectEdgeWeights(balance, pairOk, pairCount, spec.subsys, spec.isOptAnchor, wBuf)
			val kA = getK(spec.band, spec.sa, bsA!!)
			val kB = getK(spec.band, spec.sb, bsB!!)

			// Walking makes HEAD-CHEST dynamic accel observable even when stationary-head
			// pose weight is zero (r7_coarse_search.py:935-938).
			if (spec.sa == S_HEAD && spec.sb == S_CHEST) {
				var pSum = 0.0
				for (i in 0 until n) {
					if (!pairOk[i]) continue
					val ax = bsB.ax[i].toDouble()
					val az = bsB.az[i].toDouble()
					pSum += ax * ax + az * az
				}
				if (pSum / pairCount.toDouble() >= MIN_AVG_POW) {
					val u = (1.0 / pairCount.toDouble()).toFloat()
					for (i in 0 until n) wBuf[i] = if (pairOk[i]) u else 0f
					nEffInit = pairCount.toDouble()
				}
			}

			val er = solveEdgeS1VarPro(spec, bsA, kA, bsB, kB, pairOk, wBuf, nEffInit, n)
			if (er != null) {
				edges.add(er)
				if (spec.sa == S_HEAD && spec.sb == S_CHEST) hcEdge = er
			}
		}

		// Release temporary streamed arm sensors immediately
		for (s in localArmSensors.indices) {
			localArmSensors[s]?.release()
			localArmSensors[s] = null
		}

		// Synchronize internal IMU-to-IMU graph (decoupled from room yaw)
		val refImu = when {
			isActive[IMU_HIP] -> IMU_HIP

			isActive[IMU_CHEST] -> IMU_CHEST

			else -> {
				var first = -1
				for (imu in ALL_IMU_ORDER) {
					if (isActive[imu]) {
						first = imu
						break
					}
				}
				first
			}
		}
		val sync = syncS1Graph(isActive, edges, refImu)

		// --- R7c: Decoupled optical room-yaw anchor ---
		var voteCos = 0.0
		var voteSin = 0.0
		var nRoomVotes = 0
		for (e in edges) {
			if (!e.isOptAnchor || !e.usable || e.graphWeight <= 0.0) continue
			val imuB = sensorToImu(e.sb)
			if (imuB in 0 until NUM_IMU && sync.inMainComp[imuB]) {
				val dk = IkMath.wrapRad(e.dpsiRad - sync.phiRel[imuB])
				voteCos += e.graphWeight * cos(dk)
				voteSin += e.graphWeight * sin(dk)
				nRoomVotes++
			}
		}
		val deltaRoomRad = if (nRoomVotes > 0 && voteCos * voteCos + voteSin * voteSin > EPS) {
			atan2(voteSin, voteCos)
		} else {
			0.0
		}

		val phiInitRad = DoubleArray(NUM_IMU)
		val directOptAnchored = BooleanArray(NUM_IMU)
		for (imu in 0 until NUM_IMU) {
			if (!isActive[imu]) continue
			if (sync.inMainComp[imu]) {
				phiInitRad[imu] = IkMath.wrapRad(sync.phiRel[imu] + deltaRoomRad)
			} else {
				var bestW = -1.0
				var bestDpsi = 0.0
				for (e in edges) {
					if (e.isOptAnchor && e.usable && e.graphWeight > bestW && sensorToImu(e.sb) == imu) {
						bestW = e.graphWeight
						bestDpsi = e.dpsiRad
					}
				}
				if (bestW > 0.0) {
					phiInitRad[imu] = IkMath.wrapRad(bestDpsi)
					directOptAnchored[imu] = true
				} else {
					phiInitRad[imu] = IkMath.wrapRad(sync.phiRel[imu] + deltaRoomRad)
				}
			}
		}

		// Per-IMU top-2 distinct basins for R8 opposing-start handoff
		val top2AltPhiRad = DoubleArray(NUM_IMU)
		val hasTop2Alt = BooleanArray(NUM_IMU)
		for (imu in 0 until NUM_IMU) {
			if (!isActive[imu]) continue
			hasTop2Alt[imu] = true
			val sImu = imuToSensor(imu)
			var repEdge: EdgeResult? = null
			for (e in edges) {
				if (!e.usable) continue
				if (e.sa == sImu || e.sb == sImu) {
					if (repEdge == null || e.basinMargin < repEdge.basinMargin) repEdge = e
				}
			}
			if (repEdge == null) {
				top2AltPhiRad[imu] = IkMath.wrapRad(phiInitRad[imu] + PI)
			} else {
				val b2Rel = if (repEdge.sb == sImu) {
					repEdge.dpsi2Rad - repEdge.dpsiRad
				} else {
					-(repEdge.dpsi2Rad - repEdge.dpsiRad)
				}
				top2AltPhiRad[imu] = IkMath.wrapRad(phiInitRad[imu] + b2Rel)
			}
		}

		// Strictly !hasAcceleration-gated omega coarse heading init for mixed 6-DoF optical
		// body trackers (zero execution on all-IMU captures; leaves isActive unchanged).
		initOpticalBodyPhiFromOmega(precond, polarity, isActive, phiInitRad, top2AltPhiRad, hasTop2Alt)

		// --- R7b: Optional FK confirmation (verified scale only; strictly diagnostic) ---
		checkOptionalFkConfirmation(precond, balance, isActive, calibratedBonesM, scaleSource)

		// --- Global torso heading & dual observability gates ---
		val jump = effOpticalFrameStatus == "shared_yaw_jump" ||
			effOpticalFrameStatus == "unconfirmed_yaw_jump" ||
			effOpticalFrameStatus == "missing_jump_evidence"
		val bendGraph = if (jump) {
			"optical_yaw_discontinuity"
		} else {
			bendGraphStatus(refImu, sync.inMainComp, edges, hcEdge)
		}
		val yawStats = estimatePsiBody0AndYawTravel(precond, regimes, balance, phiInitRad, isActive, bendGraph)

		var allLocalOk = nActive > 0
		for (imu in 0 until NUM_IMU) {
			if (!isActive[imu]) continue
			val sImu = imuToSensor(imu)
			var hasStrong = false
			for (e in edges) {
				if (e.strong && (e.sa == sImu || e.sb == sImu)) {
					hasStrong = true
					break
				}
			}
			val nodeOk = hasStrong && (sync.inMainComp[imu] || directOptAnchored[imu])
			if (!nodeOk) allLocalOk = false
		}

		val hcOk = hcEdge != null && hcEdge.usable
		val hcR2 = if (hcOk) hcEdge.r2 else 0.0
		val hcMargin = if (hcOk) hcEdge.basinMargin else 0.0
		val hcFim = if (hcOk) hcEdge.fimCurvNorm else 0.0

		val hasOptAnchor = nRoomVotes >= 1
		val torsoTurnOk = yawStats.torsoYawRangeDeg >= 35.0
		val hcExcOk = hcOk && hcR2 >= 0.15 && hcMargin >= 0.015 && hcFim >= 0.05
		val hmdTravelOk = yawStats.hmdHorizTravelFrac >= 0.60 && yawStats.hmdHorizSpanFrac >= 0.25
		val globalOk = hasOptAnchor && hcExcOk && (torsoTurnOk || hmdTravelOk) && !jump

		return CalibV34CoarseResult(
			psiBody0Rad = yawStats.psiBody0Rad,
			phiInitRad = phiInitRad,
			top2AltPhiRad = top2AltPhiRad,
			hasTop2Alt = hasTop2Alt,
			globalExcited = globalOk,
			travelM = yawStats.hmdHorizTravelM,
			turnDeg = yawStats.torsoYawRangeDeg,
			localS2sObs = allLocalOk,
			globalRoomYawObs = globalOk,
			standAgreeDeg = yawStats.standDiffDeg,
		)
	}

	// =========================================================================
	// Sensor Usability, Masks & Edge Weighting
	// =========================================================================

	private fun isPrecondSensorUsable(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		sensorIdx: Int,
	): Boolean {
		val ps = precond.sensors[sensorIdx] ?: return false
		if (countFlag(ps.flags, FLAG_OBSERVED) < 10) return false
		if (!isOptical(sensorIdx)) {
			val imu = sensorToImu(sensorIdx)
			if (polarity.quarantined[imu] || !ps.hasAcceleration) return false
		}
		return true
	}

	private fun isSensorUsableForR7(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		bs: CalibV34BandSensor?,
		sensorIdx: Int,
	): Boolean {
		if (bs == null) return false
		if (countFlag(bs.flags, FLAG_OBSERVED) < 10) return false
		if (!isOptical(sensorIdx)) {
			val ps = precond.sensors[sensorIdx] ?: return false
			val imu = sensorToImu(sensorIdx)
			if (polarity.quarantined[imu] || !ps.hasAcceleration) return false
		}
		return true
	}

	private fun buildPairedDerivMask(
		balance: CalibV34BalanceResult,
		band: Int,
		sa: Int,
		sb: Int,
		pairedKey: String?,
		n: Int,
	): BooleanArray {
		val mA = balance.bandMasks[band][sa]
		val mB = balance.bandMasks[band][sb]
		val out = BooleanArray(n)
		if (mA == null || mB == null) return out
		val pm = if (pairedKey != null) balance.pairedMasks[pairedKey] else null
		for (i in 0 until n) {
			val ok = hasFlag(mA, i, FLAG_DERIV_OBS) &&
				hasFlag(mB, i, FLAG_DERIV_OBS) &&
				(pm == null || hasFlag(pm, i, FLAG_DERIV_OBS))
			out[i] = ok
		}
		return out
	}

	private fun selectEdgeWeights(
		balance: CalibV34BalanceResult,
		pairOk: BooleanArray,
		pairCount: Int,
		subsys: Int,
		isOptAnchor: Boolean,
		outW: FloatArray,
	): Double {
		val cands = when {
			isOptAnchor && subsys == SUBSYS_HEAD -> intArrayOf(SUBSYS_HEAD, SUBSYS_SVF_BODY, SUBSYS_STRAP)
			subsys == SUBSYS_LOWER -> intArrayOf(SUBSYS_LOWER, SUBSYS_SVF_BODY, SUBSYS_STRAP)
			subsys == SUBSYS_ARM_L || subsys == SUBSYS_ARM_R -> intArrayOf(subsys, SUBSYS_SVF_BODY, SUBSYS_STRAP)
			else -> intArrayOf(subsys, SUBSYS_STRAP, SUBSYS_LOWER)
		}
		val n = pairOk.size
		val dtS = balance.dtS
		for (subIdx in cands) {
			val sc = balance.subsystems[subIdx]
			if (!sc.available) continue
			val wb = sc.wBal
			val needCap = !isOptAnchor && (subIdx == SUBSYS_ARM_L || subIdx == SUBSYS_ARM_R)
			var nPos = 0
			var nZero = 0
			var sw = 0.0
			var sw2 = 0.0
			for (i in 0 until n) {
				if (!pairOk[i]) continue
				val v = wb[i].toDouble()
				if (v.isFinite() && v > 0.0) {
					sw += v
					sw2 += v * v
					nPos++
				} else {
					nZero++
				}
			}
			var capFill = 0.0
			if (needCap && nZero > 0 && nPos > 0) {
				val posArr = DoubleArray(nPos)
				var pw = 0
				for (i in 0 until n) {
					if (!pairOk[i]) continue
					val v = wb[i].toDouble()
					if (v.isFinite() && v > 0.0) posArr[pw++] = v
				}
				IkMath.sortInPlace(posArr, pw)
				val medPos = IkMath.percentileSorted(posArr, pw, 50.0)
				val limit = dtS / (dtS * nZero.toDouble() + 0.0375)
				capFill = min(medPos, limit)
				sw += capFill * nZero.toDouble()
				sw2 += capFill * capFill * nZero.toDouble()
			}
			val nEff = if (sw2 > EPS) (sw * sw) / sw2 else 0.0
			if (sw > EPS && nEff >= 8.0) {
				val invSw = 1.0 / sw
				for (i in 0 until n) {
					if (!pairOk[i]) continue
					val v = wb[i].toDouble()
					outW[i] = if (v.isFinite() && v > 0.0) {
						(v * invSw).toFloat()
					} else {
						(capFill * invSw).toFloat()
					}
				}
				return nEff
			}
		}
		val u = (1.0 / pairCount.toDouble()).toFloat()
		for (i in 0 until n) {
			if (pairOk[i]) outW[i] = u
		}
		return pairCount.toDouble()
	}

	// =========================================================================
	// Exact 1st-Harmonic 6x6 Gram VarPro S^1 Solver
	// =========================================================================

	private fun solveEdgeS1VarPro(
		spec: EdgeSpec,
		bsI: CalibV34BandSensor,
		kI: Array<FloatArray>,
		bsJ: CalibV34BandSensor,
		kJ: Array<FloatArray>,
		pairOk: BooleanArray,
		wBuf: FloatArray,
		nEffInit: Double,
		n: Int,
	): EdgeResult? {
		// Validate finiteness and re-normalize weights if any sample was dropped
		var nFin = 0
		var sw = 0.0
		var sw2 = 0.0
		var droppedAny = false
		for (i in 0 until n) {
			if (!pairOk[i]) continue
			val wi = wBuf[i].toDouble()
			val fin = wi.isFinite() &&
				wi > 0.0 &&
				bsI.ax[i].isFinite() &&
				bsI.ay[i].isFinite() &&
				bsI.az[i].isFinite() &&
				bsJ.ax[i].isFinite() &&
				bsJ.ay[i].isFinite() &&
				bsJ.az[i].isFinite() &&
				isKFiniteAt(kI, i) &&
				isKFiniteAt(kJ, i)
			if (fin) {
				nFin++
				sw += wi
				sw2 += wi * wi
			} else {
				wBuf[i] = 0f
				droppedAny = true
			}
		}
		if (nFin < 10 || sw <= EPS) return null
		val nEff = if (droppedAny) {
			val invSw = 1.0 / sw
			for (i in 0 until n) {
				if (wBuf[i] > 0f) wBuf[i] = (wBuf[i].toDouble() * invSw).toFloat()
			}
			if (sw2 > EPS) (sw * sw) / sw2 else 0.0
		} else {
			nEffInit
		}

		val mom = precomputeVarProMoments(bsI, kI, bsJ, kJ, wBuf, n)
		val avgPow = 0.5 * (mom.cII + mom.cJJ)

		val h6 = DoubleArray(36)
		val l6 = DoubleArray(36)
		val b6 = DoubleArray(6)
		val u6 = DoubleArray(6)

		val stepRad = (2.0 * PI) / N_GRID_S1.toDouble()
		val jGrid = DoubleArray(N_GRID_S1)
		var g0 = 0
		var bestGridJ = Double.POSITIVE_INFINITY
		for (k in 0 until N_GRID_S1) {
			val psi = k.toDouble() * stepRad
			val jv = evalVarProSingle(mom, psi, RIDGE, h6, l6, b6, u6)
			jGrid[k] = jv
			if (jv < bestGridJ) {
				bestGridJ = jv
				g0 = k
			}
		}

		// Circular parabolic seed around g0
		val jPrev = jGrid[(g0 - 1 + N_GRID_S1) % N_GRID_S1]
		val jMid = jGrid[g0]
		val jNext = jGrid[(g0 + 1) % N_GRID_S1]
		val denom = jPrev - 2.0 * jMid + jNext
		val delta = if (denom > EPS) (0.5 * (jPrev - jNext) / denom).coerceIn(-0.5, 0.5) else 0.0
		var psiOpt = IkMath.wrapRad(g0.toDouble() * stepRad + delta * stepRad)

		// 2-stage local bracket refine (11 points each)
		val halfWidths = doubleArrayOf(stepRad * 0.6, stepRad * 0.12)
		for (hw in halfWidths) {
			var bestP = psiOpt
			var bestJ = Double.POSITIVE_INFINITY
			for (k in 0 until 11) {
				val cand = psiOpt - hw + (2.0 * hw) * (k.toDouble() / 10.0)
				val jv = evalVarProSingle(mom, cand, RIDGE, h6, l6, b6, u6)
				if (jv < bestJ) {
					bestJ = jv
					bestP = cand
				}
			}
			psiOpt = IkMath.wrapRad(bestP)
		}

		// Exact final evaluation + 180-deg + finite-difference FIM curvature
		val hCurv = 0.01
		val jBest = evalVarProSingle(mom, psiOpt, RIDGE, h6, l6, b6, u6)
		val j180 = evalVarProSingle(mom, IkMath.wrapRad(psiOpt + PI), RIDGE, h6, l6, b6, u6)
		val jMinus = evalVarProSingle(mom, IkMath.wrapRad(psiOpt - hCurv), RIDGE, h6, l6, b6, u6)
		val jPlus = evalVarProSingle(mom, IkMath.wrapRad(psiOpt + hCurv), RIDGE, h6, l6, b6, u6)
		val d2jDpsi2 = max(0.0, (jMinus - 2.0 * jBest + jPlus) / (hCurv * hCurv))
		val fimCurvNorm = d2jDpsi2 / max(avgPow, EPS)

		// Secondary distinct local minimum separated by >= MIN_BASIN_SEP_DEG
		val minSepRad = MIN_BASIN_SEP_DEG * DEG_TO_RAD
		var g2Local = -1
		var j2Local = Double.POSITIVE_INFINITY
		var g2Far = -1
		var j2Far = Double.POSITIVE_INFINITY
		for (k in 0 until N_GRID_S1) {
			val psiK = k.toDouble() * stepRad
			if (abs(IkMath.wrapRad(psiK - psiOpt)) < minSepRad) continue
			val jk = jGrid[k]
			if (jk < j2Far) {
				j2Far = jk
				g2Far = k
			}
			val prevK = jGrid[(k - 1 + N_GRID_S1) % N_GRID_S1]
			val nextK = jGrid[(k + 1) % N_GRID_S1]
			if (jk <= prevK && jk <= nextK && jk < j2Local) {
				j2Local = jk
				g2Local = k
			}
		}

		val jSec: Double
		val psi2: Double
		when {
			g2Local >= 0 -> {
				jSec = j2Local
				psi2 = IkMath.wrapRad(g2Local.toDouble() * stepRad)
			}

			g2Far >= 0 -> {
				jSec = j2Far
				psi2 = IkMath.wrapRad(g2Far.toDouble() * stepRad)
			}

			else -> {
				jSec = j180
				psi2 = IkMath.wrapRad(psiOpt + PI)
			}
		}

		val basinMargin = (jSec - jBest) / max(avgPow, EPS)
		val r2 = if (avgPow < MIN_AVG_POW) 0.0 else max(0.0, 1.0 - jBest / (avgPow + 0.01))
		val usable = avgPow >= MIN_AVG_POW && nFin >= 10
		val strong = usable && r2 >= 0.15 && basinMargin >= 0.02 && fimCurvNorm >= 0.05
		var graphW = if (usable) {
			(r2 * r2) * min(fimCurvNorm, 2.0) * min(1.0, nEff / 100.0)
		} else {
			0.0
		}
		if (graphW > 0.0 && !strong) graphW *= 0.25

		return EdgeResult(
			sa = spec.sa,
			sb = spec.sb,
			isOptAnchor = spec.isOptAnchor,
			usable = usable,
			strong = strong,
			dpsiRad = psiOpt,
			dpsi2Rad = psi2,
			r2 = r2,
			basinMargin = basinMargin,
			fimCurvNorm = fimCurvNorm,
			graphWeight = graphW,
		)
	}

	private fun precomputeVarProMoments(
		bsI: CalibV34BandSensor,
		kI: Array<FloatArray>,
		bsJ: CalibV34BandSensor,
		kJ: Array<FloatArray>,
		wBuf: FloatArray,
		n: Int,
	): VarProMoments {
		val gII = DoubleArray(9)
		val gJJ = DoubleArray(9)
		val gVecI = DoubleArray(3)
		val gVecJ = DoubleArray(3)
		val m0BB = DoubleArray(9)
		val mcBB = DoubleArray(9)
		val msBB = DoubleArray(9)
		val m0BA = DoubleArray(3)
		val mcBA = DoubleArray(3)
		val msBA = DoubleArray(3)
		val m0AB = DoubleArray(3)
		val mcAB = DoubleArray(3)
		val msAB = DoubleArray(3)
		var cII = 0.0
		var cJJ = 0.0
		var c0AA = 0.0
		var ccAA = 0.0
		var csAA = 0.0

		for (i in 0 until n) {
			val w = wBuf[i].toDouble()
			if (w <= 0.0) continue

			val ai0 = bsI.ax[i].toDouble()
			val ai1 = bsI.ay[i].toDouble()
			val ai2 = bsI.az[i].toDouble()
			val aj0 = bsJ.ax[i].toDouble()
			val aj1 = bsJ.ay[i].toDouble()
			val aj2 = bsJ.az[i].toDouble()

			cII += w * (ai0 * ai0 + ai1 * ai1 + ai2 * ai2)
			cJJ += w * (aj0 * aj0 + aj1 * aj1 + aj2 * aj2)
			c0AA += w * (ai1 * aj1)
			ccAA += w * (ai0 * aj0 + ai2 * aj2)
			csAA += w * (ai0 * aj2 - ai2 * aj0)

			val i00 = kI[0][i].toDouble()
			val i01 = kI[1][i].toDouble()
			val i02 = kI[2][i].toDouble()
			val i10 = kI[3][i].toDouble()
			val i11 = kI[4][i].toDouble()
			val i12 = kI[5][i].toDouble()
			val i20 = kI[6][i].toDouble()
			val i21 = kI[7][i].toDouble()
			val i22 = kI[8][i].toDouble()

			val j00 = kJ[0][i].toDouble()
			val j01 = kJ[1][i].toDouble()
			val j02 = kJ[2][i].toDouble()
			val j10 = kJ[3][i].toDouble()
			val j11 = kJ[4][i].toDouble()
			val j12 = kJ[5][i].toDouble()
			val j20 = kJ[6][i].toDouble()
			val j21 = kJ[7][i].toDouble()
			val j22 = kJ[8][i].toDouble()

			gVecI[0] += w * (i00 * ai0 + i10 * ai1 + i20 * ai2)
			gVecI[1] += w * (i01 * ai0 + i11 * ai1 + i21 * ai2)
			gVecI[2] += w * (i02 * ai0 + i12 * ai1 + i22 * ai2)

			gVecJ[0] += w * (j00 * aj0 + j10 * aj1 + j20 * aj2)
			gVecJ[1] += w * (j01 * aj0 + j11 * aj1 + j21 * aj2)
			gVecJ[2] += w * (j02 * aj0 + j12 * aj1 + j22 * aj2)

			m0BA[0] += w * (i10 * aj1)
			m0BA[1] += w * (i11 * aj1)
			m0BA[2] += w * (i12 * aj1)
			mcBA[0] += w * (i00 * aj0 + i20 * aj2)
			mcBA[1] += w * (i01 * aj0 + i21 * aj2)
			mcBA[2] += w * (i02 * aj0 + i22 * aj2)
			msBA[0] += w * (i00 * aj2 - i20 * aj0)
			msBA[1] += w * (i01 * aj2 - i21 * aj0)
			msBA[2] += w * (i02 * aj2 - i22 * aj0)

			m0AB[0] += w * (ai1 * j10)
			m0AB[1] += w * (ai1 * j11)
			m0AB[2] += w * (ai1 * j12)
			mcAB[0] += w * (ai0 * j00 + ai2 * j20)
			mcAB[1] += w * (ai0 * j01 + ai2 * j21)
			mcAB[2] += w * (ai0 * j02 + ai2 * j22)
			msAB[0] += w * (ai0 * j20 - ai2 * j00)
			msAB[1] += w * (ai0 * j21 - ai2 * j01)
			msAB[2] += w * (ai0 * j22 - ai2 * j02)

			for (b in 0 until 3) {
				val ib0 = when (b) {
					0 -> i00
					1 -> i01
					else -> i02
				}
				val ib1 = when (b) {
					0 -> i10
					1 -> i11
					else -> i12
				}
				val ib2 = when (b) {
					0 -> i20
					1 -> i21
					else -> i22
				}
				val jb0 = when (b) {
					0 -> j00
					1 -> j01
					else -> j02
				}
				val jb1 = when (b) {
					0 -> j10
					1 -> j11
					else -> j12
				}
				val jb2 = when (b) {
					0 -> j20
					1 -> j21
					else -> j22
				}
				val row = b * 3
				for (d in 0 until 3) {
					val id0 = when (d) {
						0 -> i00
						1 -> i01
						else -> i02
					}
					val id1 = when (d) {
						0 -> i10
						1 -> i11
						else -> i12
					}
					val id2 = when (d) {
						0 -> i20
						1 -> i21
						else -> i22
					}
					val jd0 = when (d) {
						0 -> j00
						1 -> j01
						else -> j02
					}
					val jd1 = when (d) {
						0 -> j10
						1 -> j11
						else -> j12
					}
					val jd2 = when (d) {
						0 -> j20
						1 -> j21
						else -> j22
					}
					gII[row + d] += w * (ib0 * id0 + ib1 * id1 + ib2 * id2)
					gJJ[row + d] += w * (jb0 * jd0 + jb1 * jd1 + jb2 * jd2)
					m0BB[row + d] += w * (ib1 * jd1)
					mcBB[row + d] += w * (ib0 * jd0 + ib2 * jd2)
					msBB[row + d] += w * (ib0 * jd2 - ib2 * jd0)
				}
			}
		}

		return VarProMoments(
			gII, gJJ, gVecI, gVecJ, cII, cJJ,
			m0BB, mcBB, msBB,
			m0BA, mcBA, msBA,
			m0AB, mcAB, msAB,
			c0AA, ccAA, csAA,
		)
	}

	private fun evalVarProSingle(
		mom: VarProMoments,
		psi: Double,
		ridge: Double,
		h6: DoubleArray,
		l6: DoubleArray,
		b6: DoubleArray,
		u6: DoubleArray,
	): Double {
		val cp = cos(psi)
		val sp = sin(psi)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				val idx3 = r * 3 + c
				h6[r * 6 + c] = mom.gII[idx3] + if (r == c) ridge else 0.0
				h6[(r + 3) * 6 + (c + 3)] = mom.gJJ[idx3] + if (r == c) ridge else 0.0
				val gij = -(mom.m0BB[idx3] + cp * mom.mcBB[idx3] + sp * mom.msBB[idx3])
				h6[r * 6 + (c + 3)] = gij
				h6[(c + 3) * 6 + r] = gij
			}
			b6[r] = (mom.m0BA[r] + cp * mom.mcBA[r] + sp * mom.msBA[r]) - mom.gVecI[r]
			b6[r + 3] = (mom.m0AB[r] + cp * mom.mcAB[r] + sp * mom.msAB[r]) - mom.gVecJ[r]
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, h6, b6, u6, l6, 1e-12, false)) {
			return Double.POSITIVE_INFINITY
		}
		val cIJ = mom.c0AA + cp * mom.ccAA + sp * mom.csAA
		var bu = 0.0
		for (k in 0 until 6) bu += b6[k] * u6[k]
		return max(0.0, mom.cII + mom.cJJ - 2.0 * cIJ - bu)
	}

	// =========================================================================
	// Weighted S^1 Hermitian Graph Synchronization (2N x 2N Real Jacobi + GN)
	// =========================================================================

	private fun syncS1Graph(
		isActive: BooleanArray,
		edges: List<EdgeResult>,
		refImu: Int,
	): SyncResult {
		// Filter active IMU-IMU edges
		val imuEdges = ArrayList<EdgeResult>(edges.size)
		for (e in edges) {
			if (e.isOptAnchor || !e.usable || e.graphWeight <= 0.0) continue
			val ia = sensorToImu(e.sa)
			val ib = sensorToImu(e.sb)
			if (ia in 0 until NUM_IMU && ib in 0 until NUM_IMU && isActive[ia] && isActive[ib]) {
				imuEdges.add(e)
			}
		}

		// Connected components via DFS
		val visited = BooleanArray(NUM_IMU)
		val comps = ArrayList<IntArray>()
		val stack = IntArray(NUM_IMU)
		for (imu in ALL_IMU_ORDER) {
			if (!isActive[imu] || visited[imu]) continue
			val members = IntArray(NUM_IMU)
			var mCnt = 0
			var top = 0
			stack[top++] = imu
			visited[imu] = true
			while (top > 0) {
				val u = stack[--top]
				members[mCnt++] = u
				for (e in imuEdges) {
					val a = sensorToImu(e.sa)
					val b = sensorToImu(e.sb)
					val v = when (u) {
						a -> b
						b -> a
						else -> -1
					}
					if (v >= 0 && !visited[v]) {
						visited[v] = true
						stack[top++] = v
					}
				}
			}
			val comp = members.copyOf(mCnt)
			comp.sort()
			comps.add(comp)
		}

		// Pick main component containing refImu (else largest)
		var mainComp = IntArray(0)
		for (c in comps) {
			if (refImu in c) {
				mainComp = c
				break
			}
		}
		if (mainComp.isEmpty() && comps.isNotEmpty()) {
			mainComp = comps[0]
			for (c in comps) {
				if (c.size > mainComp.size) mainComp = c
			}
		}
		val anchor = if (refImu in mainComp) {
			refImu
		} else if (mainComp.isNotEmpty()) {
			mainComp[0]
		} else {
			-1
		}
		val inMainComp = BooleanArray(NUM_IMU)
		for (imu in mainComp) inMainComp[imu] = true

		val phiRel = DoubleArray(NUM_IMU)
		for (comp in comps) {
			val m = comp.size
			if (m <= 1) continue
			solveComponentS1Sync(comp, imuEdges, anchor, phiRel)
		}

		return SyncResult(phiRel, inMainComp)
	}

	private fun solveComponentS1Sync(
		comp: IntArray,
		imuEdges: List<EdgeResult>,
		anchor: Int,
		outPhiRel: DoubleArray,
	) {
		val m = comp.size
		val localIdx = IntArray(NUM_IMU) { -1 }
		for (k in 0 until m) localIdx[comp[k]] = k

		val matA = DoubleArray(m * m)
		val matB = DoubleArray(m * m)
		val deg = DoubleArray(m)
		for (e in imuEdges) {
			val i = localIdx[sensorToImu(e.sa)]
			val j = localIdx[sensorToImu(e.sb)]
			if (i < 0 || j < 0) continue
			val w = e.graphWeight
			val cw = w * cos(e.dpsiRad)
			val sw = w * sin(e.dpsiRad)
			// H[i, j] += w * exp(-i * dpsi), H[j, i] += w * exp(+i * dpsi)
			matA[i * m + j] += cw
			matA[j * m + i] += cw
			matB[i * m + j] -= sw
			matB[j * m + i] += sw
			deg[i] += w
			deg[j] += w
		}

		val dInvSqrt = DoubleArray(m) { k -> if (deg[k] > EPS) 1.0 / sqrt(deg[k]) else 0.0 }
		val dim = 2 * m
		val symM = DoubleArray(dim * dim)
		for (i in 0 until m) {
			val di = dInvSqrt[i]
			for (j in 0 until m) {
				val s = di * dInvSqrt[j]
				val aij = matA[i * m + j] * s
				val bij = matB[i * m + j] * s
				symM[i * dim + j] = aij
				symM[i * dim + (m + j)] = -bij
				symM[(m + i) * dim + j] = bij
				symM[(m + i) * dim + (m + j)] = aij
			}
		}

		val eigs = DoubleArray(dim)
		val workA = DoubleArray(dim * dim)
		val vecs = DoubleArray(dim * dim)
		IkMath.cyclicJacobiSymmetric(dim, symM, 0, eigs, workA, vecs, ascending = false, maxSweeps = 40)

		val phi = DoubleArray(m)
		for (k in 0 until m) {
			val x = vecs[k * dim + 0] * dInvSqrt[k]
			val y = vecs[(m + k) * dim + 0] * dInvSqrt[k]
			phi[k] = atan2(y, x)
		}

		val locRef = if (anchor >= 0 && localIdx[anchor] >= 0) localIdx[anchor] else 0
		val ref0 = phi[locRef]
		for (k in 0 until m) phi[k] = IkMath.wrapRad(phi[k] - ref0)

		// Circular Gauss-Newton refinement (anchored at locRef)
		val freeCount = m - 1
		if (freeCount > 0) {
			val freeMap = IntArray(freeCount)
			var f = 0
			for (k in 0 until m) {
				if (k != locRef) freeMap[f++] = k
			}
			val grad = DoubleArray(m)
			val hess = DoubleArray(m * m)
			val hFF = DoubleArray(freeCount * freeCount)
			val gF = DoubleArray(freeCount)
			val step = DoubleArray(freeCount)
			val lFF = DoubleArray(freeCount * freeCount)

			for (it in 0 until 15) {
				grad.fill(0.0)
				hess.fill(0.0)
				for (e in imuEdges) {
					val i = localIdx[sensorToImu(e.sa)]
					val j = localIdx[sensorToImu(e.sb)]
					if (i < 0 || j < 0) continue
					val w = e.graphWeight
					val err = IkMath.wrapRad(phi[j] - phi[i] - e.dpsiRad)
					val sE = sin(err)
					val cE = max(0.05, cos(err))
					grad[i] -= w * sE
					grad[j] += w * sE
					hess[i * m + i] += w * cE
					hess[j * m + j] += w * cE
					hess[i * m + j] -= w * cE
					hess[j * m + i] -= w * cE
				}
				for (r in 0 until freeCount) {
					val fr = freeMap[r]
					gF[r] = -grad[fr]
					for (c in 0 until freeCount) {
						val fc = freeMap[c]
						hFF[r * freeCount + c] = hess[fr * m + fc] + if (r == c) 1e-9 else 0.0
					}
				}
				if (!IkMath.solveSpdCholeskyInPlace(freeCount, hFF, gF, step, lFF, 1e-12, false)) break
				var maxAbs = 0.0
				for (r in 0 until freeCount) {
					val st = step[r].coerceIn(-0.35, 0.35)
					val fr = freeMap[r]
					phi[fr] = IkMath.wrapRad(phi[fr] + st)
					val a = abs(st)
					if (a > maxAbs) maxAbs = a
				}
				if (maxAbs < 1e-8) break
			}
		}

		for (k in 0 until m) {
			outPhiRel[comp[k]] = IkMath.wrapRad(phi[k])
		}
	}

	// =========================================================================
	// Global Torso Heading (psi_body0) & Yaw/Travel Excitation
	// =========================================================================

	private fun weightedCircModeMedianRad(angles: FloatArray, weights: FloatArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count < 20) {
			var c = 0.0
			var s = 0.0
			for (i in 0 until count) {
				val w = weights[i].toDouble()
				val a = angles[i].toDouble()
				c += w * cos(a)
				s += w * sin(a)
			}
			return if (c * c + s * s <= EPS) 0.0 else atan2(s, c)
		}
		val nBins = 72
		val hist = DoubleArray(nBins)
		val invSpan = nBins.toDouble() / (2.0 * PI)
		for (i in 0 until count) {
			val aw = IkMath.wrapRad(angles[i].toDouble())
			val b = ((aw + PI) * invSpan).toInt().coerceIn(0, nBins - 1)
			hist[b] += weights[i].toDouble()
		}
		var bestK = 0
		var bestH = -1.0
		for (k in 0 until nBins) {
			val hm = hist[(k + nBins - 1) % nBins]
			val hp = hist[(k + 1) % nBins]
			val sm = 0.25 * hp + 0.5 * hist[k] + 0.25 * hm
			if (sm > bestH) {
				bestH = sm
				bestK = k
			}
		}
		val mu = -PI + (bestK.toDouble() + 0.5) * (2.0 * PI / nBins.toDouble())
		val rel = FloatArray(count) { IkMath.wrapRad(angles[it].toDouble() - mu).toFloat() }
		val order = IntArray(count) { it }
		sortIndicesByFloat(order, rel, count)
		var totW = 0.0
		for (i in 0 until count) totW += weights[i].toDouble()
		val halfW = 0.5 * totW
		var cw = 0.0
		var medRel = rel[order[count - 1]].toDouble()
		for (k in 0 until count) {
			val idx = order[k]
			cw += weights[idx].toDouble()
			if (cw >= halfW) {
				medRel = rel[idx].toDouble()
				break
			}
		}
		return IkMath.wrapRad(mu + medRel)
	}

	private fun sortIndicesByFloat(order: IntArray, values: FloatArray, count: Int) {
		// Iterative quicksort avoiding Comparator boxing
		if (count <= 1) return
		val sLo = IntArray(64)
		val sHi = IntArray(64)
		var sp = 0
		sLo[sp] = 0
		sHi[sp] = count - 1
		sp++
		while (sp > 0) {
			sp--
			var lo = sLo[sp]
			var hi = sHi[sp]
			while (lo < hi) {
				val pivot = values[order[(lo + hi) ushr 1]]
				var i = lo
				var j = hi
				while (i <= j) {
					while (values[order[i]] < pivot) i++
					while (values[order[j]] > pivot) j--
					if (i <= j) {
						val tmp = order[i]
						order[i] = order[j]
						order[j] = tmp
						i++
						j--
					}
				}
				if (j - lo < hi - i) {
					if (i < hi) {
						sLo[sp] = i
						sHi[sp] = hi
						sp++
					}
					hi = j
				} else {
					if (lo < j) {
						sLo[sp] = lo
						sHi[sp] = j
						sp++
					}
					lo = i
				}
			}
		}
	}

	private fun bendGraphStatus(
		refImu: Int,
		inMainComp: BooleanArray,
		edges: List<EdgeResult>,
		hcEdge: EdgeResult?,
	): String {
		if (refImu < 0 || !inMainComp[IMU_CHEST] || !inMainComp[IMU_L_TH] || !inMainComp[IMU_R_TH]) {
			return "missing_or_disconnected_bend_imu"
		}
		if (hcEdge == null || !hcEdge.strong || !hcEdge.usable || hcEdge.graphWeight <= 0.0) {
			return "weak_head_chest_anchor"
		}
		val reached = BooleanArray(NUM_IMU)
		reached[refImu] = true
		while (true) {
			var changed = false
			for (e in edges) {
				if (!e.strong || !e.usable || e.graphWeight <= 0.0) continue
				val ia = sensorToImu(e.sa)
				val ib = sensorToImu(e.sb)
				if (ia !in 0 until NUM_IMU || ib !in 0 until NUM_IMU) continue
				if (reached[ia] && !reached[ib]) {
					reached[ib] = true
					changed = true
				} else if (reached[ib] && !reached[ia]) {
					reached[ia] = true
					changed = true
				}
			}
			if (reached[IMU_CHEST] && reached[IMU_L_TH] && reached[IMU_R_TH]) return "anchored"
			if (!changed) return "weak_bend_path"
		}
	}

	private fun estimatePsiBody0AndYawTravel(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		phiInitRad: DoubleArray,
		isActive: BooleanArray,
		bendGraph: String = "unchecked_graph",
	): YawTravelStats {
		val n = precond.nGrid
		val anchorSel = resolveRStandAnchor(regimes, n, regimes.standAnchorIdx)
		val i0 = anchorSel.i0
		val hmdYawStandRad = anchorSel.hmdYawStandRad

		val primaryImu = when {
			isActive[IMU_HIP] -> IMU_HIP
			isActive[IMU_WAIST] -> IMU_WAIST
			isActive[IMU_CHEST] -> IMU_CHEST
			else -> -1
		}
		val psH = precond.sensors[S_HEAD]
		val mh = balance.bandMasks[BAND_GEOM][S_HEAD]
		if (primaryImu < 0 || psH == null || mh == null || n == 0) {
			return YawTravelStats(
				psiBody0Rad = IkMath.wrapRad(hmdYawStandRad),
				standDiffDeg = 0.0,
				torsoYawRangeDeg = 0.0,
				hmdHorizTravelM = 0.0,
				hmdHorizTravelFrac = 0.0,
				hmdHorizSpanFrac = 0.0,
			)
		}

		val yh = max(regimes.heightScaleM, 0.80)
		var hmdCumM = 0.0
		var hasPrevH = false
		var prevX = 0.0
		var prevZ = 0.0
		var minX = Double.POSITIVE_INFINITY
		var maxX = Double.NEGATIVE_INFINITY
		var minZ = Double.POSITIVE_INFINITY
		var maxZ = Double.NEGATIVE_INFINITY
		var okHCnt = 0
		for (i in 0 until n) {
			if (!hasFlag(mh, i, FLAG_OBSERVED)) continue
			val px = psH.vx[i].toDouble()
			val pz = psH.vz[i].toDouble()
			if (hasPrevH) {
				val dp = hypot(px - prevX, pz - prevZ)
				if (dp < 0.25) hmdCumM += dp
			}
			prevX = px
			prevZ = pz
			hasPrevH = true
			if (px < minX) minX = px
			if (px > maxX) maxX = px
			if (pz < minZ) minZ = pz
			if (pz > maxZ) maxZ = pz
			okHCnt++
		}
		val hmdSpanM = if (okHCnt >= 2) hypot(maxX - minX, maxZ - minZ) else 0.0

		val sT = imuToSensor(primaryImu)
		val psT = precond.sensors[sT]!!
		val mt = balance.bandMasks[BAND_GEOM][sT]!!
		val rT0 = DoubleArray(9)
		var iRef = i0
		if (!hasFlag(mt, i0, FLAG_OBSERVED)) {
			var bestDist = Int.MAX_VALUE
			for (i in 0 until n) {
				if (hasFlag(mt, i, FLAG_OBSERVED)) {
					val d = abs(i - i0)
					if (d < bestDist) {
						bestDist = d
						iRef = i
					}
				}
			}
		}
		IkMath.quatToMat3(psT.qx[iRef].toDouble(), psT.qy[iRef].toDouble(), psT.qz[iRef].toDouble(), psT.qw[iRef].toDouble(), rT0, 0)

		val phiP = phiInitRad[primaryImu]
		val cp = cos(phiP)
		val sp = sin(phiP)
		val hmdWDps = CalibV34Regimes.computeHmdYawRateDps(precond)

		val rT = DoubleArray(9)
		val rRel = DoubleArray(9)
		val rH = DoubleArray(9)

		var okYCnt = 0
		var calmCnt = 0
		val yawUwBuf = DoubleArray(n)
		val calmDiffBuf = FloatArray(n)
		val calmWBuf = FloatArray(n)
		var uwAcc = 0.0
		var prevYaw = 0.0

		for (i in 0 until n) {
			if (!hasFlag(mt, i, FLAG_OBSERVED) || !hasFlag(mh, i, FLAG_OBSERVED)) continue
			IkMath.quatToMat3(psT.qx[i].toDouble(), psT.qy[i].toDouble(), psT.qz[i].toDouble(), psT.qw[i].toDouble(), rT, 0)
			IkMath.mat3MulTransB(rT, 0, rT0, 0, rRel, 0)

			val col20 = -sp * rRel[0] + cp * rRel[2]
			val col22 = -sp * rRel[6] + cp * rRel[8]
			val r02 = cp * col20 + sp * col22
			val r22 = -sp * col20 + cp * col22
			val tiltDeg = acos(rRel[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			if (tiltDeg > 35.0 || r02 * r02 + r22 * r22 < 1e-8) continue

			val yawRel = IkMath.wrapRad(atan2(r02, r22))
			if (okYCnt == 0) {
				uwAcc = yawRel
			} else {
				uwAcc += IkMath.wrapRad(yawRel - prevYaw)
			}
			prevYaw = yawRel
			yawUwBuf[okYCnt++] = uwAcc

			val wDps = hmdWDps[i].toDouble()
			if (abs(wDps) <= 20.0 && tiltDeg <= 20.0) {
				IkMath.quatToMat3(psH.qx[i].toDouble(), psH.qy[i].toDouble(), psH.qz[i].toDouble(), psH.qw[i].toDouble(), rH, 0)
				val hmdYaw = atan2(rH[2], rH[8])
				calmDiffBuf[calmCnt] = IkMath.wrapRad(hmdYaw - yawRel).toFloat()
				calmWBuf[calmCnt] = exp(-0.5 * (wDps / 10.0) * (wDps / 10.0)).toFloat()
				calmCnt++
			}
		}

		val torsoRangeDeg = if (okYCnt > 0) {
			IkMath.sortInPlace(yawUwBuf, okYCnt)
			val p98 = IkMath.percentileSorted(yawUwBuf, okYCnt, 98.0)
			val p02 = IkMath.percentileSorted(yawUwBuf, okYCnt, 2.0)
			(p98 - p02) * RAD_TO_DEG
		} else {
			0.0
		}

		var psiBody0Rad: Double
		val standDiffDeg: Double
		if (calmCnt >= 20) {
			psiBody0Rad = weightedCircModeMedianRad(calmDiffBuf, calmWBuf, calmCnt)
			standDiffDeg = IkMath.wrapDeg((psiBody0Rad - hmdYawStandRad) * RAD_TO_DEG)
		} else {
			psiBody0Rad = IkMath.wrapRad(hmdYawStandRad)
			standDiffDeg = 0.0
		}

		// Corroborated 3-sensor forward-bend front cue (r7_coarse_search.py:780-810)
		if (bendGraph == "anchored") {
			val mg = balance.bandMasks[BAND_GEOM]
			val mCh = mg[S_CHEST]
			val mLt = mg[S_L_TH]
			val mRt = mg[S_R_TH]
			val sagGuard = regimes.chestSagGuardW
			if (mCh != null &&
				mLt != null &&
				mRt != null &&
				sagGuard != null &&
				sagGuard.size >= n &&
				hasFlag(mh, i0, FLAG_OBSERVED) &&
				hasFlag(mCh, i0, FLAG_OBSERVED) &&
				hasFlag(mLt, i0, FLAG_OBSERVED) &&
				hasFlag(mRt, i0, FLAG_OBSERVED)
			) {
				val keep = BooleanArray(n) { i ->
					hasFlag(mh, i, FLAG_OBSERVED) &&
						hasFlag(mCh, i, FLAG_OBSERVED) &&
						hasFlag(mLt, i, FLAG_OBSERVED) &&
						hasFlag(mRt, i, FLAG_OBSERVED) &&
						regimes.bendExcW[i] > 0.5f &&
						regimes.nonSeatedW[i] > 0.5f &&
						sagGuard[i] > 0.5f &&
						regimes.dropFrac[i] > 0.10f
				}
				var nShared = 0
				for (v in keep) if (v) nShared++
				if (nShared >= 50) {
					val slots = intArrayOf(IMU_CHEST, IMU_L_TH, IMU_R_TH)
					val signs = doubleArrayOf(-1.0, 1.0, 1.0)
					val dirs = DoubleArray(3)
					val rI = DoubleArray(9)
					val r0 = DoubleArray(9)
					var okAll = true
					for (k in 0 until 3) {
						val imu = slots[k]
						val ps = precond.sensors[imuToSensor(imu)]
						if (ps == null) {
							okAll = false
							break
						}
						var mx = 0.0
						var my = 0.0
						var mz = 0.0
						for (i in 0 until n) {
							if (!keep[i]) continue
							IkMath.quatToMat3(ps.qx[i].toDouble(), ps.qy[i].toDouble(), ps.qz[i].toDouble(), ps.qw[i].toDouble(), rI, 0)
							mx += rI[3]
							my += rI[4]
							mz += rI[5]
						}
						val invN = signs[k] / nShared.toDouble()
						mx *= invN
						my *= invN
						mz *= invN
						IkMath.quatToMat3(ps.qx[i0].toDouble(), ps.qy[i0].toDouble(), ps.qz[i0].toDouble(), ps.qw[i0].toDouble(), r0, 0)
						val vx = r0[0] * mx + r0[1] * my + r0[2] * mz
						val vz = r0[6] * mx + r0[7] * my + r0[8] * mz
						val phi = phiInitRad[imu]
						val cpI = cos(phi)
						val spI = sin(phi)
						val hvx = cpI * vx + spI * vz
						val hvz = -spI * vx + cpI * vz
						if (!hvx.isFinite() || !hvz.isFinite() || hypot(hvx, hvz) < 0.25) {
							okAll = false
							break
						}
						dirs[k] = atan2(-hvx, -hvz)
					}
					if (okAll) {
						val cSum = cos(dirs[0]) + cos(dirs[1]) + cos(dirs[2])
						val sSum = sin(dirs[0]) + sin(dirs[1]) + sin(dirs[2])
						val meanDir = atan2(sSum, cSum)
						val maxDev = max(
							abs(IkMath.wrapRad(dirs[0] - meanDir)),
							max(abs(IkMath.wrapRad(dirs[1] - meanDir)), abs(IkMath.wrapRad(dirs[2] - meanDir))),
						)
						if (maxDev <= 20.0 * DEG_TO_RAD) {
							psiBody0Rad = IkMath.wrapRad(meanDir)
						}
					}
				}
			}
		}

		return YawTravelStats(
			psiBody0Rad = psiBody0Rad,
			standDiffDeg = standDiffDeg,
			torsoYawRangeDeg = torsoRangeDeg,
			hmdHorizTravelM = hmdCumM,
			hmdHorizTravelFrac = hmdCumM / yh,
			hmdHorizSpanFrac = hmdSpanM / yh,
		)
	}

	private fun checkOptionalFkConfirmation(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		isActive: BooleanArray,
		calibratedBonesM: DoubleArray?,
		scaleSource: String,
	): Boolean {
		if (calibratedBonesM == null || (scaleSource != "calibrated" && scaleSource != "user_height")) {
			return false
		}
		if (calibratedBonesM.size <= BONE_LOWER_LEG) return false
		if (calibratedBonesM[BONE_UPPER_LEG] <= 0.05 || calibratedBonesM[BONE_LOWER_LEG] <= 0.05) {
			return false
		}
		val mg = balance.bandMasks[BAND_GEOM]
		if (precond.sensors[S_HEAD] != null && isActive[IMU_HIP] && isActive[IMU_CHEST]) {
			val mh = mg[S_HEAD]
			val mc = mg[S_CHEST]
			val mp = mg[S_HIP]
			if (mh != null && mc != null && mp != null) {
				var okCnt = 0
				for (i in 0 until precond.nGrid) {
					if (hasFlag(mh, i, FLAG_OBSERVED) && hasFlag(mc, i, FLAG_OBSERVED) && hasFlag(mp, i, FLAG_OBSERVED)) {
						okCnt++
					}
				}
				if (okCnt >= 20) {
					val lSp = calibratedBonesM[BONE_CHEST] + calibratedBonesM[BONE_UPPER_CHEST] + calibratedBonesM[BONE_WAIST]
					return lSp > 0.10
				}
			}
		}
		return true
	}

	private fun isKFiniteAt(k: Array<FloatArray>, i: Int): Boolean {
		for (c in 0 until 9) {
			if (!k[c][i].isFinite()) return false
		}
		return true
	}

	private fun countFlag(flags: ByteArray, bit: Int): Int {
		var c = 0
		for (i in flags.indices) {
			if ((flags[i].toInt() and bit) != 0) c++
		}
		return c
	}

	internal fun initOpticalBodyPhiFromOmega(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		isActive: BooleanArray,
		phiInitRad: DoubleArray,
		top2AltPhiRad: DoubleArray,
		hasTop2Alt: BooleanArray,
	) {
		val n = precond.nGrid
		if (n < 4) return
		for (imu in ALL_IMU_ORDER) {
			if (isActive[imu] || polarity.quarantined[imu]) continue
			val psOpt = precond.sensors[imuToSensor(imu)] ?: continue
			if (!psOpt.present || psOpt.hasAcceleration) continue
			val nbrs = when (imu) {
				IMU_HIP -> intArrayOf(IMU_WAIST, 1, IMU_CHEST, 1)
				IMU_WAIST -> intArrayOf(IMU_CHEST, 1, IMU_HIP, 1)
				IMU_CHEST -> intArrayOf(IMU_WAIST, 1, IMU_HIP, 1)
				IMU_L_TH -> intArrayOf(IMU_L_SH, -1, IMU_HIP, -1)
				IMU_R_TH -> intArrayOf(IMU_R_SH, -1, IMU_HIP, -1)
				IMU_L_SH -> intArrayOf(IMU_L_TH, -1)
				IMU_R_SH -> intArrayOf(IMU_R_TH, -1)
				IMU_L_UA -> intArrayOf(IMU_CHEST, 1)
				IMU_R_UA -> intArrayOf(IMU_CHEST, 1)
				else -> continue
			}
			var cSum = 0.0
			var sSum = 0.0
			var powO = 0.0
			var powN = 0.0
			var k = 0
			while (k + 1 < nbrs.size) {
				val nbr = nbrs[k]
				val sign = nbrs[k + 1].toDouble()
				k += 2
				if (!isActive[nbr]) continue
				val psNbr = precond.sensors[imuToSensor(nbr)] ?: continue
				if (!psNbr.present) continue
				val cPhi = cos(phiInitRad[nbr])
				val sPhi = sin(phiInitRad[nbr])
				for (i in 0 until n - 1) {
					if (!hasFlag(psOpt.flags, i, FLAG_OBSERVED) ||
						!hasFlag(psOpt.flags, i + 1, FLAG_OBSERVED) ||
						!hasFlag(psNbr.flags, i, FLAG_OBSERVED) ||
						!hasFlag(psNbr.flags, i + 1, FLAG_OBSERVED)
					) {
						continue
					}
					val ox1 = psOpt.qx[i].toDouble()
					val oy1 = psOpt.qy[i].toDouble()
					val oz1 = psOpt.qz[i].toDouble()
					val ow1 = psOpt.qw[i].toDouble()
					val ox2 = psOpt.qx[i + 1].toDouble()
					val oy2 = psOpt.qy[i + 1].toDouble()
					val oz2 = psOpt.qz[i + 1].toDouble()
					val ow2 = psOpt.qw[i + 1].toDouble()
					val o1N2 = ox1 * ox1 + oy1 * oy1 + oz1 * oz1 + ow1 * ow1
					val o2N2 = ox2 * ox2 + oy2 * oy2 + oz2 * oz2 + ow2 * ow2
					if (!o1N2.isFinite() || !o2N2.isFinite() || o1N2 < 1e-12 || o2N2 < 1e-12) continue
					val nx1 = psNbr.qx[i].toDouble()
					val ny1 = psNbr.qy[i].toDouble()
					val nz1 = psNbr.qz[i].toDouble()
					val nw1 = psNbr.qw[i].toDouble()
					val nx2 = psNbr.qx[i + 1].toDouble()
					val ny2 = psNbr.qy[i + 1].toDouble()
					val nz2 = psNbr.qz[i + 1].toDouble()
					val nw2 = psNbr.qw[i + 1].toDouble()
					val n1N2 = nx1 * nx1 + ny1 * ny1 + nz1 * nz1 + nw1 * nw1
					val n2N2 = nx2 * nx2 + ny2 * ny2 + nz2 * nz2 + nw2 * nw2
					if (!n1N2.isFinite() || !n2N2.isFinite() || n1N2 < 1e-12 || n2N2 < 1e-12) continue
					val invO = 1.0 / sqrt(o1N2 * o2N2)
					val invN = 1.0 / sqrt(n1N2 * n2N2)
					val dOw = ow2 * ow1 + ox2 * ox1 + oy2 * oy1 + oz2 * oz1
					var dOx = (ox2 * ow1 - ow2 * ox1 - oy2 * oz1 + oz2 * oy1) * invO
					var dOz = (oz2 * ow1 - ow2 * oz1 - ox2 * oy1 + oy2 * ox1) * invO
					if (dOw < 0.0) {
						dOx = -dOx
						dOz = -dOz
					}
					val dNw = nw2 * nw1 + nx2 * nx1 + ny2 * ny1 + nz2 * nz1
					var dNxRaw = (nx2 * nw1 - nw2 * nx1 - ny2 * nz1 + nz2 * ny1) * invN
					var dNzRaw = (nz2 * nw1 - nw2 * nz1 - nx2 * ny1 + ny2 * nx1) * invN
					if (dNw < 0.0) {
						dNxRaw = -dNxRaw
						dNzRaw = -dNzRaw
					}
					val dNx = cPhi * dNxRaw + sPhi * dNzRaw
					val dNz = -sPhi * dNxRaw + cPhi * dNzRaw
					cSum += sign * (dOx * dNx + dOz * dNz)
					sSum += sign * (dOz * dNx - dOx * dNz)
					powO += dOx * dOx + dOz * dOz
					powN += dNx * dNx + dNz * dNz
				}
			}
			val crossMag = hypot(cSum, sSum)
			val denom = sqrt(powO * powN)
			if (powO >= 1e-4 && powN >= 1e-4 && denom > 1e-12 && crossMag / denom >= 0.25) {
				val phi = IkMath.wrapRad(atan2(sSum, cSum))
				phiInitRad[imu] = phi
				top2AltPhiRad[imu] = IkMath.wrapRad(phi + PI)
				hasTop2Alt[imu] = true
			}
		}
	}

	// =========================================================================
	// Optical Frame Jump Status (port of r7_coarse_search.py:_optical_frame_status)
	// =========================================================================

	private class OpticalChanges(
		val times: DoubleArray,
		val dt: DoubleArray,
		val yawDeg: DoubleArray,
		val dx: FloatArray,
		val dy: FloatArray,
		val dz: FloatArray,
		val count: Int,
	)

	private class OpticalJumpEvents(
		val times: DoubleArray,
		val yawDeg: DoubleArray,
		val dx: FloatArray,
		val dy: FloatArray,
		val dz: FloatArray,
		val dist: DoubleArray,
		val rapid: BooleanArray,
		val count: Int,
	)

	/**
	 * Check R2-flagged HMD jumps on native raw timestamps before the padded gap,
	 * streaming one optical sensor at a time for `-Xmx128M` safety.
	 */
	internal fun computeOpticalFrameStatus(
		source: CalibV34RawSensorSource,
		dtS: Double,
	): String {
		val headRaw = source.loadSensor(S_HEAD) ?: return "no_head_jump"
		if (!hasNativeOpticalHeadJump(headRaw)) return "no_head_jump"
		val headHygiene = CalibV34Precond.detectRawValidMask(headRaw, isHead = true)
		val headChanges = buildOpticalChangesFromRaw(headRaw, headHygiene.artifactBad)
			?: return "missing_jump_evidence"
		val jumps = collectHeadJumpEvents(headChanges, dtS)
		if (jumps.count == 0) return "head_jump_below_yaw_limit"

		val rotCount = IntArray(jumps.count)
		val rotAll = BooleanArray(jumps.count) { true }
		val trCount = IntArray(jumps.count)
		val trAll = BooleanArray(jumps.count) { true }
		for (handSlot in intArrayOf(S_L_CTRL, S_R_CTRL)) {
			val handRaw = source.loadSensor(handSlot) ?: continue
			val handHygiene = CalibV34Precond.detectRawValidMask(handRaw, isHead = false)
			val handChanges = buildOpticalChangesFromRaw(handRaw, handHygiene.artifactBad) ?: continue
			matchHandChangesToJumps(jumps, handChanges, rotCount, rotAll, trCount, trAll)
		}
		return classifyOpticalJumpStatus(jumps, rotCount, rotAll, trCount, trAll)
	}

	/**
	 * Fallback check on the 100 Hz preconditioned grid when a direct caller omits
	 * `opticalFrameStatus` and does not supply `CalibV34RawSensorSource`.
	 */
	private fun estimateOpticalFrameStatusFromPrecond(
		precond: CalibV34PrecondResult,
		dtS: Double,
	): String {
		val head = precond.sensors[S_HEAD] ?: return "no_head_jump"
		if (!head.present) return "no_head_jump"
		val headChanges = buildOpticalChangesFromPrecond(head) ?: return "no_head_jump"
		val jumps = collectHeadJumpEvents(headChanges, dtS)
		if (jumps.count == 0) return "no_head_jump"

		val rotCount = IntArray(jumps.count)
		val rotAll = BooleanArray(jumps.count) { true }
		val trCount = IntArray(jumps.count)
		val trAll = BooleanArray(jumps.count) { true }
		for (handSlot in intArrayOf(S_L_CTRL, S_R_CTRL)) {
			val hand = precond.sensors[handSlot] ?: continue
			if (!hand.present) continue
			val handChanges = buildOpticalChangesFromPrecond(hand) ?: continue
			matchHandChangesToJumps(jumps, handChanges, rotCount, rotAll, trCount, trAll)
		}
		return classifyOpticalJumpStatus(jumps, rotCount, rotAll, trCount, trAll)
	}

	private fun hasNativeOpticalHeadJump(raw: CalibV34RawSingleSensor): Boolean {
		val n = raw.nRaw
		if (n < 2) return false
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
		for (i in 0 until n) {
			val a = age[i].toDouble()
			val x = qx[i].toDouble()
			val y = qy[i].toDouble()
			val z = qz[i].toDouble()
			val w = qw[i].toDouble()
			val ok = raw.connected[i] &&
				!raw.pauseTracking[i] &&
				a.isFinite() &&
				a > -0.5 &&
				a <= CalibV34Precond.MAX_AGE_MS &&
				tS[i].isFinite() &&
				px[i].isFinite() &&
				py[i].isFinite() &&
				pz[i].isFinite() &&
				x.isFinite() &&
				y.isFinite() &&
				z.isFinite() &&
				w.isFinite() &&
				abs(sqrt(x * x + y * y + z * z + w * w) - 1.0) <= CalibV34Precond.QUAT_NORM_TOL
			baseOk[i] = ok
		}
		val freeze = BooleanArray(n)
		var i = 0
		while (i < n - 1) {
			if (sameRawOpticalPose(px, py, pz, qx, qy, qz, qw, baseOk, i)) {
				val s = i
				while (i < n - 1 && sameRawOpticalPose(px, py, pz, qx, qy, qz, qw, baseOk, i)) {
					i++
				}
				if (tS[i] - tS[s] > CalibV34Precond.FREEZE_MIN_S) {
					val target = tS[s] + CalibV34Precond.FREEZE_MIN_S
					var cut = s
					while (cut <= i && tS[cut] <= target) cut++
					val startF = max(s + 1, cut)
					for (k in startF..i) freeze[k] = true
				}
			} else {
				i++
			}
		}
		val isV2 = raw.angVelX != null && raw.linVelX != null
		val cand = BooleanArray(n)
		if (isV2) {
			val lvx = raw.linVelX!!
			val lvy = raw.linVelY!!
			val lvz = raw.linVelZ!!
			val avx = raw.angVelX!!
			val avy = raw.angVelY!!
			val avz = raw.angVelZ!!
			for (k in 0 until n) {
				cand[k] = baseOk[k] &&
					!freeze[k] &&
					raw.updated[k] &&
					lvx[k].isFinite() &&
					lvy[k].isFinite() &&
					lvz[k].isFinite() &&
					avx[k].isFinite() &&
					avy[k].isFinite() &&
					avz[k].isFinite()
			}
		} else {
			for (k in 0 until n) cand[k] = baseOk[k] && !freeze[k]
		}
		var prev = -1
		for (k in 0 until n) {
			if (!cand[k]) continue
			if (prev < 0) {
				prev = k
				continue
			}
			val dt = tS[k] - tS[prev]
			if (dt < CalibV34Precond.MIN_DT_S) continue
			val dx = px[k].toDouble() - px[prev].toDouble()
			val dy = py[k].toDouble() - py[prev].toDouble()
			val dz = pz[k].toDouble() - pz[prev].toDouble()
			val v = sqrt(dx * dx + dy * dy + dz * dz) / dt
			val om = quatRelWorldAngleDeg(
				qx[prev].toDouble(),
				qy[prev].toDouble(),
				qz[prev].toDouble(),
				qw[prev].toDouble(),
				qx[k].toDouble(),
				qy[k].toDouble(),
				qz[k].toDouble(),
				qw[k].toDouble(),
			) /
				dt
			if (v > CalibV34Precond.OPT_JUMP_V_HEAD || om > CalibV34Precond.OPT_JUMP_OM_HEAD_DPS) {
				return true
			}
			prev = k
		}
		return false
	}

	private fun sameRawOpticalPose(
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
		if (!baseOk[i] || !baseOk[j]) return false
		if (px[j] != px[i] || py[j] != py[i] || pz[j] != pz[i]) return false
		return (qx[j] == qx[i] && qy[j] == qy[i] && qz[j] == qz[i] && qw[j] == qw[i]) ||
			(qx[j] == -qx[i] && qy[j] == -qy[i] && qz[j] == -qz[i] && qw[j] == -qw[i])
	}

	private fun buildOpticalChangesFromRaw(
		raw: CalibV34RawSingleSensor,
		artifactBad: BooleanArray,
	): OpticalChanges? {
		val n = raw.nRaw
		if (n < 2) return null
		val tS = raw.tSampleS
		val px = raw.vx
		val py = raw.vy
		val pz = raw.vz
		val qx = raw.qx
		val qy = raw.qy
		val qz = raw.qz
		val qw = raw.qw
		val isV2 = raw.angVelX != null && raw.linVelX != null
		val lvx = raw.linVelX
		val lvy = raw.linVelY
		val lvz = raw.linVelZ
		val avx = raw.angVelX
		val avy = raw.angVelY
		val avz = raw.angVelZ

		val idx = IntArray(n)
		var m = 0
		var lastT = Double.NEGATIVE_INFINITY
		for (i in 0 until n) {
			val ti = tS[i]
			if (!raw.connected[i] || raw.pauseTracking[i] || !ti.isFinite()) continue
			if (!px[i].isFinite() || !py[i].isFinite() || !pz[i].isFinite()) continue
			val x = qx[i].toDouble()
			val y = qy[i].toDouble()
			val z = qz[i].toDouble()
			val w = qw[i].toDouble()
			if (!x.isFinite() || !y.isFinite() || !z.isFinite() || !w.isFinite()) continue
			if (x * x + y * y + z * z + w * w <= 1e-24) continue
			val isReal = if (isV2) {
				raw.updated[i] &&
					lvx!![i].isFinite() &&
					lvy!![i].isFinite() &&
					lvz!![i].isFinite() &&
					avx!![i].isFinite() &&
					avy!![i].isFinite() &&
					avz!![i].isFinite()
			} else {
				true
			}
			if (!isReal && !artifactBad[i]) continue
			if (m > 0 && ti - lastT < CalibV34Precond.MIN_DT_S) continue
			idx[m++] = i
			lastT = ti
		}
		if (m < 2) return null

		val c = m - 1
		val times = DoubleArray(c)
		val dt = DoubleArray(c)
		val yawDeg = DoubleArray(c)
		val dx = FloatArray(c)
		val dy = FloatArray(c)
		val dz = FloatArray(c)
		for (k in 0 until c) {
			val i0 = idx[k]
			val i1 = idx[k + 1]
			times[k] = tS[i1]
			dt[k] = tS[i1] - tS[i0]
			yawDeg[k] = quatRelWorldYawDeg(
				qx[i0].toDouble(),
				qy[i0].toDouble(),
				qz[i0].toDouble(),
				qw[i0].toDouble(),
				qx[i1].toDouble(),
				qy[i1].toDouble(),
				qz[i1].toDouble(),
				qw[i1].toDouble(),
			)
			dx[k] = px[i1] - px[i0]
			dy[k] = py[i1] - py[i0]
			dz[k] = pz[i1] - pz[i0]
		}
		return OpticalChanges(times, dt, yawDeg, dx, dy, dz, c)
	}

	private fun buildOpticalChangesFromPrecond(sens: CalibV34PrecondSensor): OpticalChanges? {
		val n = sens.nGrid
		if (n < 2) return null
		val px = sens.vx
		val py = sens.vy
		val pz = sens.vz
		val qx = sens.qx
		val qy = sens.qy
		val qz = sens.qz
		val qw = sens.qw
		val idx = IntArray(n)
		var m = 0
		for (i in 0 until n) {
			if (!hasFlag(sens.flags, i, FLAG_OBSERVED)) continue
			if (!px[i].isFinite() || !py[i].isFinite() || !pz[i].isFinite()) continue
			if (!qx[i].isFinite() || !qy[i].isFinite() || !qz[i].isFinite() || !qw[i].isFinite()) continue
			idx[m++] = i
		}
		if (m < 2) return null
		val c = m - 1
		val times = DoubleArray(c)
		val dt = DoubleArray(c)
		val yawDeg = DoubleArray(c)
		val dx = FloatArray(c)
		val dy = FloatArray(c)
		val dz = FloatArray(c)
		for (k in 0 until c) {
			val i0 = idx[k]
			val i1 = idx[k + 1]
			val t0 = i0 * DT_GRID
			val t1 = i1 * DT_GRID
			times[k] = t1
			dt[k] = t1 - t0
			yawDeg[k] = quatRelWorldYawDeg(
				qx[i0].toDouble(),
				qy[i0].toDouble(),
				qz[i0].toDouble(),
				qw[i0].toDouble(),
				qx[i1].toDouble(),
				qy[i1].toDouble(),
				qz[i1].toDouble(),
				qw[i1].toDouble(),
			)
			dx[k] = px[i1] - px[i0]
			dy[k] = py[i1] - py[i0]
			dz[k] = pz[i1] - pz[i0]
		}
		return OpticalChanges(times, dt, yawDeg, dx, dy, dz, c)
	}

	private fun collectHeadJumpEvents(head: OpticalChanges, dtS: Double): OpticalJumpEvents {
		var nJump = 0
		for (k in 0 until head.count) {
			val dtK = head.dt[k]
			val d = sqrt(
				head.dx[k].toDouble() *
					head.dx[k].toDouble() +
					head.dy[k].toDouble() *
					head.dy[k].toDouble() +
					head.dz[k].toDouble() *
					head.dz[k].toDouble(),
			)
			val rapid = abs(head.yawDeg[k]) > CalibV34Precond.OPT_JUMP_OM_HEAD_DPS * max(dtK, dtS)
			if (rapid || d > CalibV34Precond.OPT_JUMP_V_HEAD * dtK) nJump++
		}
		if (nJump == 0) {
			return OpticalJumpEvents(
				DoubleArray(0),
				DoubleArray(0),
				FloatArray(0),
				FloatArray(0),
				FloatArray(0),
				DoubleArray(0),
				BooleanArray(0),
				0,
			)
		}
		val jTimes = DoubleArray(nJump)
		val jYaw = DoubleArray(nJump)
		val jDx = FloatArray(nJump)
		val jDy = FloatArray(nJump)
		val jDz = FloatArray(nJump)
		val jDist = DoubleArray(nJump)
		val jRapid = BooleanArray(nJump)
		var w = 0
		for (k in 0 until head.count) {
			val dtK = head.dt[k]
			val d = sqrt(
				head.dx[k].toDouble() *
					head.dx[k].toDouble() +
					head.dy[k].toDouble() *
					head.dy[k].toDouble() +
					head.dz[k].toDouble() *
					head.dz[k].toDouble(),
			)
			val rapid = abs(head.yawDeg[k]) > CalibV34Precond.OPT_JUMP_OM_HEAD_DPS * max(dtK, dtS)
			if (rapid || d > CalibV34Precond.OPT_JUMP_V_HEAD * dtK) {
				jTimes[w] = head.times[k]
				jYaw[w] = head.yawDeg[k]
				jDx[w] = head.dx[k]
				jDy[w] = head.dy[k]
				jDz[w] = head.dz[k]
				jDist[w] = d
				jRapid[w] = rapid
				w++
			}
		}
		return OpticalJumpEvents(jTimes, jYaw, jDx, jDy, jDz, jDist, jRapid, nJump)
	}

	private fun matchHandChangesToJumps(
		jumps: OpticalJumpEvents,
		hand: OpticalChanges,
		rotCount: IntArray,
		rotAll: BooleanArray,
		trCount: IntArray,
		trAll: BooleanArray,
	) {
		val pad = CalibV34Precond.OPT_JUMP_PAD_S
		val maxHandDt = 2.0 * pad
		val hTimes = hand.times
		val hCount = hand.count
		if (hCount == 0) return
		for (q in 0 until jumps.count) {
			val tq = jumps.times[q]
			val j = findNearestTimeIndex(hTimes, hCount, tq)
			if (abs(hTimes[j] - tq) > pad || hand.dt[j] > maxHandDt) continue
			rotCount[q]++
			if (abs(hand.yawDeg[j] - jumps.yawDeg[q]) >= 0.5 * abs(jumps.yawDeg[q])) {
				rotAll[q] = false
			}
			trCount[q]++
			val ex = hand.dx[j].toDouble() - jumps.dx[q].toDouble()
			val ey = hand.dy[j].toDouble() - jumps.dy[q].toDouble()
			val ez = hand.dz[j].toDouble() - jumps.dz[q].toDouble()
			if (sqrt(ex * ex + ey * ey + ez * ez) >= 0.5 * jumps.dist[q]) {
				trAll[q] = false
			}
		}
	}

	private fun classifyOpticalJumpStatus(
		jumps: OpticalJumpEvents,
		rotCount: IntArray,
		rotAll: BooleanArray,
		trCount: IntArray,
		trAll: BooleanArray,
	): String {
		var status = "head_jump_below_yaw_limit"
		for (q in 0 until jumps.count) {
			if (jumps.rapid[q]) {
				if (rotCount[q] > 0 && rotAll[q]) return "shared_yaw_jump"
				if (rotCount[q] == 0 || abs(jumps.yawDeg[q]) >= 20.0) return "unconfirmed_yaw_jump"
				status = "inconsistent_optical_step"
			} else if (trCount[q] > 0 && trAll[q]) {
				status = "shared_position_jump"
			}
		}
		return status
	}

	private fun findNearestTimeIndex(times: DoubleArray, count: Int, target: Double): Int {
		var lo = 0
		var hi = count - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (times[mid] < target) lo = mid + 1 else hi = mid
		}
		if (lo > 0 && abs(times[lo - 1] - target) <= abs(times[lo] - target)) {
			return lo - 1
		}
		return lo
	}

	private fun quatRelWorldYawDeg(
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
		val inv = 1.0 / (na * nb)
		// q_rel = q_b * conj(q_a) (world-frame rotation increment)
		var rw = (bw * aw + bx * ax + by * ay + bz * az) * inv
		var rx = (bx * aw - bw * ax - by * az + bz * ay) * inv
		var ry = (by * aw - bw * ay - bz * ax + bx * az) * inv
		var rz = (bz * aw - bw * az - bx * ay + by * ax) * inv
		if (rw < 0.0) {
			rw = -rw
			rx = -rx
			ry = -ry
			rz = -rz
		}
		val s = sqrt(rx * rx + ry * ry + rz * rz)
		if (s <= 1e-12) return 2.0 * ry * RAD_TO_DEG
		return (2.0 * atan2(s, rw) * RAD_TO_DEG) * (ry / s)
	}

	private fun quatRelWorldAngleDeg(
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
		val inv = 1.0 / (na * nb)
		val rw = abs((bw * aw + bx * ax + by * ay + bz * az) * inv)
		val rx = (bx * aw - bw * ax - by * az + bz * ay) * inv
		val ry = (by * aw - bw * ay - bz * ax + bx * az) * inv
		val rz = (bz * aw - bw * az - bx * ay + by * ax) * inv
		return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * RAD_TO_DEG
	}

	private fun countTrue(arr: BooleanArray): Int {
		var c = 0
		for (b in arr) if (b) c++
		return c
	}
}

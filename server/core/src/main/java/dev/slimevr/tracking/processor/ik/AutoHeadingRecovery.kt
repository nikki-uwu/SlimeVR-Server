package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-DLL, strictly non-feedback Fused Auto-Heading Recovery.
 *
 * Combines:
 *  - Kinematic causal SVF4 (`OnlineTrackerPositionEstimator`: filtered bone accelerations, strap moments, and head-relative closure)
 *  - Stateless 5 Hz orientation-only neural estimator (`AutoHeadingOriKotlinNet`) on a single `Thread.MIN_PRIORITY`
 *    background daemon worker (`AutoHeading-Worker`) at 0.5 Hz (every 2 seconds)
 *  - Pure physical Upright + Non-Impact Gate (`0.00 deg` on kneeling, sitting, bends, cat-cow, crouch)
 *  - Walking-band + yaw-invariant closure `r >= 0.85` + excitation-gated baseline debiasing
 *  - Rate-limited `<= 0.5 deg/s` non-feedback yaw state applied only downstream of raw/adjusted inputs
 */
class AutoHeadingRecovery(
	private val trackerPositionEstimator: OnlineTrackerPositionEstimator,
	private val net: AutoHeadingOriKotlinNet? = loadNetSafely(),
) {

	data class Svf4HeadingResult(
		val corObsDeg: DoubleArray,
		val maskObs: BooleanArray,
		val nodeInfo: DoubleArray,
		val chInfo: Double,
		val uprightFrac: Double,
		val meanEdgeR: Double,
		val tstAcRms: Double,
		val testNodeInfo: DoubleArray = nodeInfo,
		val edgeOk: BooleanArray = BooleanArray(NUM_EDGES),
		val dNetRad: DoubleArray = DoubleArray(NUM_EDGES),
		val edgeCalInfo: DoubleArray = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		val edgeTstInfo: DoubleArray = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		val edgeR: DoubleArray = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		val calChInfo: Double = chInfo,
		val graphSolved: Boolean = false,
		val chComOk: Boolean = false,
		val chComYawDeg: Double = 0.0,
		val chComInfo: Double = 0.0,
		val chComR: Double = 0.0,
	)

	data class FusedHeadingResult(
		val fusObsDeg: DoubleArray,
		val fusSafeDeg: DoubleArray,
		val maskSafe: BooleanArray,
		val svfBandOk: Boolean,
	)

	data class HeadingSnapshot(
		val enabled: Boolean,
		val active: Boolean,
		val state: String, // "OFF" | "WARMING" | "MONITORING" | "CORRECTING" | "PAUSED_POSTURE"
		val uprightFrac: Double,
		val svfBandOk: Boolean,
		val bufferFillSec: Double,
		val lastInferMs: Double,
		val maxAppliedDeg: Double,
		val appliedYawDeg: DoubleArray,
		val targetSafeDeg: DoubleArray,
		val oriObsDeg: DoubleArray,
		val svfObsDeg: DoubleArray,
		val standingHmdY: Double,
	)

	companion object {
		const val NUM_IMUS = 9
		const val NUM_EDGES = 8
		const val SAMPLE_HZ_5 = 5.0
		const val SAMPLE_DT_5 = 0.2
		const val RING_5HZ_CAP = 600 // 120 s @ 5 Hz
		const val MIN_5HZ_FRAMES = 100 // 20 s @ 5 Hz minimum
		const val POST_SIT_MIN_5HZ_FRAMES = 30 // 6 s @ 5 Hz clean upright post-sit minimum
		const val SAMPLE_HZ_25 = 25.0
		const val SAMPLE_DT_25 = 0.04
		const val RING_25HZ_CAP = 750 // 30 s @ 25 Hz
		const val POST_SIT_MIN_25HZ_FRAMES = 150 // 6 s @ 25 Hz clean upright tail minimum
		const val CAL_WINDOW_MAX_S = 60.0 // Max post-reset window to capture static baseline before 0.0 fallback
		const val WORKER_INTERVAL_MS = 3500L
		const val WORKER_PACE_SLICE_NS = 15_000_000L
		const val MAX_SLEW_DEG_PER_S = 0.5
		const val POST_SIT_BURST_SLEW_DEG_PER_S = 1.5
		const val POST_SIT_RESCUE_WINDOW_S = 60.0
		const val POST_SIT_BURST_WINDOW_S = 45.0
		const val POST_SIT_MIN_INFO = 340.0
		const val POST_SIT_MIN_DRIFT_DEG = 15.0
		const val SUSTAINED_NON_UPRIGHT_MIN_S = 15.0
		const val SUSTAINED_5HZ_SIT_MIN_S = 75.0
		const val RECENT_POSTURE_25HZ_FRAMES = 50 // 2.0 s @ 25 Hz
		const val RECENT_POSTURE_UPRIGHT_MIN = 0.30
		const val MHE_GAIN = 0.12
		const val MIN_EDGE_INFO = 180.0
		const val UPRIGHT_FRAC_MIN = 0.45
		const val MAX_PACKET_AGE_MS = OnlineTrackerPositionEstimator.MAX_AGE_MS
		const val COM_DELTA_HUB = 0.15
		const val COM_MAG_THRESH = 0.10
		const val COM_MIN_FRAMES = 75
		const val COM_MIN_AH_RMS = 0.15
		const val COM_MIN_BODY_RMS = 0.12
		const val COM_CH_MIN_R = 0.92
		const val COM_CH_MIN_INFO = 80.0
		const val COM_CH_INFO_WEIGHT = 2.0
		const val COM_CH_MAX_AGREE_DEG = 10.0
		const val COM_CH_SOLO_MIN_R = 0.95
		const val COM_CH_SOLO_MIN_INFO = 120.0
		const val SIDEWAYS_GAZE_THRESH_DEG = 25.0
		const val SIDEWAYS_GAZE_FRAC_MIN = 0.15
		const val SIDEWAYS_GAZE_WINDOW_FRAMES = 125 // 25 s @ 5 Hz
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		// Background Reference Estimator live fusion constants (precision-weighted, strict HOLD gate)
		const val BG_Q_PROP_DEG_RT_S = 0.70
		private const val BG_Q_PROP_VAR_PER_S = (BG_Q_PROP_DEG_RT_S * DEG_TO_RAD) * (BG_Q_PROP_DEG_RT_S * DEG_TO_RAD)
		const val BG_SIGMA_SYS_DEG = 6.0
		private const val BG_L_CAP = 1.0 / ((BG_SIGMA_SYS_DEG * DEG_TO_RAD) * (BG_SIGMA_SYS_DEG * DEG_TO_RAD))
		const val BG_SIGMA_FLOOR_DEG = 15.0
		private const val BG_L_FLOOR = 1.0 / ((BG_SIGMA_FLOOR_DEG * DEG_TO_RAD) * (BG_SIGMA_FLOOR_DEG * DEG_TO_RAD))
		const val BG_C_SNI = 0.15
		const val BG_SLEW_MAX_DEG_S = 0.5
		const val BG_GAZE_THRESH_DEG = 18.0
		const val BG_GAZE_HOLD_S = 0.40
		const val BG_TAU_BLEND_S = 2.0
		const val BG_STRAP_ME_LO = 3.0
		const val NON_UPRIGHT_MHE_FREEZE_S = 0.15 // 150 ms hysteresis before freezing MHE slew on sit/lie onset
		private const val BG_SOLVE_INTERVAL_S = 0.019 // <= 50 Hz 9x9 Woodbury solve cadence; smooth slew every tick

		// Continuous arm target persistence & confidence-scaled slew (Subsystem 1)
		const val ARM_PERSIST_Q_DEG_SQRT_S = 0.70
		const val ARM_PERSIST_SIG_HALF_DEG = 12.0
		const val ARM_SLEW_BOOST_MAX = 2.5
		const val ARM_SLEW_SIG_LO_DEG = 4.5
		const val ARM_SLEW_SIG_HI_DEG = 10.0
		const val ARM_SLEW_Z_LO = 2.0
		const val ARM_SLEW_Z_HI = 5.0
		private val OFF_HEAD_BODY_SLOTS = intArrayOf(0, 2, 3, 4)

		internal fun smoothstep(e0: Double, e1: Double, x: Double): Double {
			if (!x.isFinite()) return 0.0
			if (e1 == e0) return if (x >= e1) 1.0 else 0.0
			val t = ((x - e0) / (e1 - e0)).coerceIn(0.0, 1.0)
			return t * t * (3.0 - 2.0 * t)
		}

		internal fun uprightEmaRing25(ringUp: BooleanArray, head25: Int, n25: Int): Double {
			val m = if (n25 < 150) n25 else 150
			if (m <= 0) return 0.0
			val decay = exp(-0.04 / 1.5)
			var w = 1.0
			var num = 0.0
			var den = 0.0
			for (k in 0 until m) {
				val idx = ((head25 - 1 - k) % RING_25HZ_CAP + RING_25HZ_CAP) % RING_25HZ_CAP
				if (ringUp[idx]) num += w
				den += w
				w *= decay
			}
			return if (den > 0.0) num / den else 0.0
		}

		internal fun liveMotionOkRing25(ringAf: DoubleArray, ringUp: BooleanArray, head25: Int, n25: Int): Boolean {
			val m = if (n25 < 50) n25 else 50
			if (m < 12) return false
			var nu = 0
			var sSq = 0.0
			for (k in 0 until m) {
				val idx = ((head25 - 1 - k) % RING_25HZ_CAP + RING_25HZ_CAP) % RING_25HZ_CAP
				if (ringUp[idx]) {
					val base = idx * 27
					val ax = ringAf[base + 6]
					val az = ringAf[base + 8]
					val v = ax * ax + az * az
					if (v.isFinite()) {
						sSq += v
						nu++
					}
				}
			}
			if (nu < 12) return false
			val rmsAcc = sqrt(sSq / nu.toDouble())
			return rmsAcc in 0.20..1.50
		}

		private fun loadNetSafely(): AutoHeadingOriKotlinNet? = try {
			AutoHeadingOriKotlinNet.loadFromClasspath()
		} catch (e: Exception) {
			LogManager.severe("[AutoHeading] Failed to load bundled orientation weights: ${e.message}", e)
			null
		}

		internal fun isEdgeActiveForTopology(e: Int, dropWaist: Boolean, dropLeftArm: Boolean, dropRightArm: Boolean): Boolean = IkDefaults.isEdgeActiveForTopology(e, !dropWaist, !dropLeftArm, !dropRightArm, includeLoopChord = true)

		private fun isReportedMeanEdge(e: Int, dropWaist: Boolean, dropLeftArm: Boolean, dropRightArm: Boolean): Boolean = when (e) {
			0, 1 -> !dropWaist
			2, 3, 4, 5 -> true
			6 -> !dropLeftArm
			7 -> !dropRightArm
			IkDefaults.EDGE_HIP_CHEST_DIRECT -> dropWaist
			else -> false
		}

		private fun vec2dPearsonR(ax: DoubleArray, az: DoubleArray, bx: DoubleArray, bz: DoubleArray, n: Int): Double {
			var num = 0.0
			var na2 = 0.0
			var nb2 = 0.0
			for (i in 0 until n) {
				val axi = ax[i]
				val azi = az[i]
				val bxi = bx[i]
				val bzi = bz[i]
				if (!axi.isFinite() || !azi.isFinite() || !bxi.isFinite() || !bzi.isFinite()) continue
				num += axi * bxi + azi * bzi
				na2 += axi * axi + azi * azi
				nb2 += bxi * bxi + bzi * bzi
			}
			val r = num / (sqrt(na2) * sqrt(nb2) + 1e-12)
			return if (r.isFinite()) r else 0.0
		}

		/**
		 * Circular Weighted Least-Squares / Cauchy-IRLS Gauss-Newton SVF4 Solver on S^1.
		 * Combines dual-band `[0.25, 0.90] Hz` `CHEST` CoM + `3.0 Hz` `HMD -> CHEST(2)` room anchoring
		 * with simultaneous `HIP <-> WAIST` (`E0`), `WAIST <-> CHEST` (`E1`), and `HIP <-> CHEST` (`E8`) cycle closure.
		 */
		internal fun buildFactorGraphSvf4Result(
			dTst: DoubleArray,
			infTst: DoubleArray,
			rTst: DoubleArray,
			dChTst: Double,
			infChTst: Double,
			calLocked: Boolean,
			calEdgeLocked: BooleanArray,
			calEdgeYaw: DoubleArray,
			calEdgeInfo: DoubleArray,
			calChLocked: Boolean,
			calChYaw: Double,
			calChInfo: Double,
			upFrac: Double,
			tstAcRms: Double,
			dropWaist: Boolean = false,
			dropLeftArm: Boolean = false,
			dropRightArm: Boolean = false,
			dChComRad: Double = 0.0,
			infChCom: Double = 0.0,
			rChCom: Double = 0.0,
			chComOk: Boolean = false,
			inCalWindow: Boolean = false,
		): Svf4HeadingResult {
			val nEdgeSlots = dTst.size
			val dNet = DoubleArray(nEdgeSlots)
			val edgeOk = BooleanArray(nEdgeSlots)
			val edgeCalCopy = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
			val edgeTstCopy = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
			val edgeRCopy = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
			val infHarm = DoubleArray(nEdgeSlots)
			val wBase = DoubleArray(nEdgeSlots)

			for (e in 0 until nEdgeSlots) {
				val dTstE = dTst[e]
				val infTstE = infTst[e]
				val rTstE = rTst[e]
				val finiteTstE = dTstE.isFinite() && infTstE.isFinite() && rTstE.isFinite()
				if (e < IkDefaults.TOTAL_EDGE_SLOTS) {
					edgeTstCopy[e] = if (infTstE.isFinite()) infTstE else 0.0
					edgeRCopy[e] = if (rTstE.isFinite()) rTstE else 0.0
					if (e < calEdgeInfo.size && calEdgeInfo[e].isFinite()) edgeCalCopy[e] = calEdgeInfo[e]
				}
				if (!isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm)) continue
				val isArmEdge = (e == 6 || e == 7)
				val rawCalYawE = if (e < calEdgeYaw.size) calEdgeYaw[e] else 0.0
				val rawCalInfE = if (e < calEdgeInfo.size) calEdgeInfo[e] else 0.0
				val hasLockedCalE = e < calEdgeLocked.size &&
					calEdgeLocked[e] &&
					rawCalYawE.isFinite() &&
					rawCalInfE.isFinite() &&
					rawCalInfE >= MIN_EDGE_INFO
				// While inside the active [0, CAL_WINDOW_MAX_S] calibration window, skip unlocked body edges
				// so partially-locked edges never mix calYaw = 0.0 with already-locked siblings. Once outside
				// the cal window, body edges fall back to undebiased SVF4 (calYaw = 0.0, infC = infTstE);
				// arm edges E6/E7 always stay gated on locked calEdgeYaw to avoid uncalibrated scapula bias.
				val calOkE = !calLocked || hasLockedCalE || (!isArmEdge && !inCalWindow)
				if (finiteTstE && calOkE && infTstE >= MIN_EDGE_INFO) {
					val useCalE = calLocked && hasLockedCalE
					val effCalYawE = if (useCalE) rawCalYawE else 0.0
					dNet[e] = IkMath.wrapRad(dTstE - effCalYawE)
					edgeOk[e] = true
					val infC = if (useCalE) rawCalInfE else infTstE
					val ih = 2.0 * infTstE * infC / max(1.0, infTstE + infC)
					infHarm[e] = ih
					val rC = rTstE.coerceIn(0.5, 0.999)
					val qR = max(0.10, (rC - 0.50) / 0.50)
					wBase[e] = (ih / 500.0).coerceIn(0.10, 3.0) * (qR * qR)
				}
			}

			var effDChTst = if (dChTst.isFinite()) dChTst else 0.0
			var effInfChTst = if (dChTst.isFinite() && infChTst.isFinite()) infChTst else 0.0
			val chComFinite = dChComRad.isFinite() && infChCom.isFinite() && rChCom.isFinite()
			val chComDeg = if (chComFinite) wrapDeg(dChComRad * RAD_TO_DEG) else 0.0
			if (chComOk && chComFinite && infChCom >= COM_CH_MIN_INFO && rChCom >= COM_CH_MIN_R) {
				val wL = infChCom * COM_CH_INFO_WEIGHT
				if (effInfChTst >= MIN_EDGE_INFO * 0.5) {
					val diffDeg = wrapDeg((dChComRad - effDChTst) * RAD_TO_DEG)
					if (abs(diffDeg) <= COM_CH_MAX_AGREE_DEG) {
						effDChTst = IkMath.wrapRad(effDChTst + (wL / (effInfChTst + wL)) * (diffDeg * DEG_TO_RAD))
						effInfChTst += wL
					}
				} else if (rChCom >= COM_CH_SOLO_MIN_R && infChCom >= COM_CH_SOLO_MIN_INFO) {
					effDChTst = dChComRad
					effInfChTst = wL
				}
			}

			val calChFinite = calChYaw.isFinite() && calChInfo.isFinite()
			val chOk = if (calLocked) {
				calChLocked && calChFinite && (effInfChTst >= MIN_EDGE_INFO * 0.5) && (calChInfo >= MIN_EDGE_INFO * 0.5)
			} else {
				effInfChTst >= MIN_EDGE_INFO * 0.5
			}
			val dChNet = if (chOk) {
				if (calLocked) IkMath.wrapRad(effDChTst - calChYaw) else IkMath.wrapRad(effDChTst)
			} else {
				0.0
			}

			val roomRad = DoubleArray(NUM_IMUS)
			val roomOk = BooleanArray(NUM_IMUS)
			val nodeInfo = DoubleArray(NUM_IMUS)
			val testNodeInfo = DoubleArray(NUM_IMUS)

			if (chOk) {
				// 1. Widest-path Dijkstra spanning-tree initialization on S^1 rooted at CHEST(2)
				val bestBot = DoubleArray(NUM_IMUS)
				val visited = BooleanArray(NUM_IMUS)
				roomOk[IkDefaults.IMU_CHEST] = true
				roomRad[IkDefaults.IMU_CHEST] = dChNet
				bestBot[IkDefaults.IMU_CHEST] = effInfChTst

				for (step in 0 until NUM_IMUS) {
					var bestU = -1
					var bestVal = 0.0
					for (k in 0 until NUM_IMUS) {
						if (dropWaist && k == IkDefaults.IMU_WAIST) continue
						if (dropLeftArm && k == IkDefaults.IMU_L_UA) continue
						if (dropRightArm && k == IkDefaults.IMU_R_UA) continue
						if (!visited[k] && bestBot[k] > bestVal) {
							bestVal = bestBot[k]
							bestU = k
						}
					}
					if (bestU < 0) break
					visited[bestU] = true

					for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
						val e = ed.index
						if (e >= nEdgeSlots || !edgeOk[e]) continue
						val p = ed.parent
						val c = ed.child
						if (dropWaist && (p == IkDefaults.IMU_WAIST || c == IkDefaults.IMU_WAIST)) continue
						if (dropLeftArm && (p == IkDefaults.IMU_L_UA || c == IkDefaults.IMU_L_UA)) continue
						if (dropRightArm && (p == IkDefaults.IMU_R_UA || c == IkDefaults.IMU_R_UA)) continue
						val candBot = min(bestVal, infHarm[e])
						if (bestU == p && !visited[c] && candBot > bestBot[c]) {
							bestBot[c] = candBot
							roomRad[c] = IkMath.wrapRad(roomRad[p] + dNet[e])
							roomOk[c] = true
						} else if (bestU == c && !visited[p] && candBot > bestBot[p]) {
							bestBot[p] = candBot
							roomRad[p] = IkMath.wrapRad(roomRad[c] - dNet[e])
							roomOk[p] = true
						}
					}
				}

				// 2. 8 iterations of Cauchy-IRLS Circular Gauss-Newton on (S^1)^9 (CHEST(2) gauge anchored to dChNet)
				val hMat = DoubleArray(NUM_IMUS * NUM_IMUS)
				val lMat = DoubleArray(NUM_IMUS * NUM_IMUS)
				val rhsVec = DoubleArray(NUM_IMUS)
				val dxVec = DoubleArray(NUM_IMUS)
				val isFree = BooleanArray(NUM_IMUS) { k ->
					k != IkDefaults.IMU_CHEST &&
						roomOk[k] &&
						!(dropWaist && k == IkDefaults.IMU_WAIST) &&
						!(dropLeftArm && k == IkDefaults.IMU_L_UA) &&
						!(dropRightArm && k == IkDefaults.IMU_R_UA)
				}
				val deltaCauchyRad = 6.0 * DEG_TO_RAD

				for (it in 0 until 8) {
					hMat.fill(0.0)
					rhsVec.fill(0.0)
					for (k in 0 until NUM_IMUS) {
						if (!isFree[k]) hMat[k * NUM_IMUS + k] = 1.0
					}
					for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
						val e = ed.index
						if (e >= nEdgeSlots || !edgeOk[e]) continue
						val p = ed.parent
						val c = ed.child
						if (!roomOk[p] || !roomOk[c]) continue
						if (dropWaist && (p == IkDefaults.IMU_WAIST || c == IkDefaults.IMU_WAIST)) continue
						if (dropLeftArm && (p == IkDefaults.IMU_L_UA || c == IkDefaults.IMU_L_UA)) continue
						if (dropRightArm && (p == IkDefaults.IMU_R_UA || c == IkDefaults.IMU_R_UA)) continue
						val res = IkMath.wrapRad(roomRad[c] - roomRad[p] - dNet[e])
						val rRat = res / deltaCauchyRad
						val w = wBase[e] / (1.0 + rRat * rRat)
						if (isFree[c]) {
							rhsVec[c] -= w * res
							hMat[c * NUM_IMUS + c] += w
						}
						if (isFree[p]) {
							rhsVec[p] += w * res
							hMat[p * NUM_IMUS + p] += w
						}
						if (isFree[p] && isFree[c]) {
							hMat[p * NUM_IMUS + c] -= w
							hMat[c * NUM_IMUS + p] -= w
						}
					}
					if (!IkMath.solveSpdCholeskyInPlace(NUM_IMUS, hMat, rhsVec, dxVec, lMat, regEps = 1e-9)) break
					var maxStep = 0.0
					for (k in 0 until NUM_IMUS) {
						if (isFree[k]) {
							val d = dxVec[k].coerceIn(-0.35, 0.35)
							roomRad[k] = IkMath.wrapRad(roomRad[k] + d)
							maxStep = max(maxStep, abs(d))
						}
					}
					if (maxStep < 1e-7) break
				}

				// 3. Monotonic cycle-aware node precision (`E8 // (E0 + E1)` boost on torso cycle)
				nodeInfo[IkDefaults.IMU_CHEST] = effInfChTst
				testNodeInfo[IkDefaults.IMU_CHEST] = effInfChTst

				val eDir = IkDefaults.EDGE_HIP_CHEST_DIRECT
				val hasDir = eDir < nEdgeSlots && edgeOk[eDir]
				if (dropWaist) {
					if (roomOk[IkDefaults.IMU_HIP] && hasDir) {
						nodeInfo[IkDefaults.IMU_HIP] = infTst[eDir]
						testNodeInfo[IkDefaults.IMU_HIP] = infTst[eDir]
						roomOk[IkDefaults.IMU_WAIST] = true
						roomRad[IkDefaults.IMU_WAIST] = roomRad[IkDefaults.IMU_HIP]
						nodeInfo[IkDefaults.IMU_WAIST] = nodeInfo[IkDefaults.IMU_HIP]
						testNodeInfo[IkDefaults.IMU_WAIST] = testNodeInfo[IkDefaults.IMU_HIP]
					}
				} else {
					val has01 = (nEdgeSlots >= 2) && edgeOk[0] && edgeOk[1]
					val twoHopHip = if (has01) min(infTst[0], infTst[1]) else 0.0
					val dirHip = if (hasDir) infTst[eDir] else 0.0
					if (roomOk[IkDefaults.IMU_HIP]) {
						val hipInf = if (dirHip > 0.0 && twoHopHip > 0.0) {
							max(dirHip, twoHopHip) + 0.5 * min(dirHip, twoHopHip)
						} else {
							max(dirHip, twoHopHip)
						}
						nodeInfo[IkDefaults.IMU_HIP] = hipInf
						testNodeInfo[IkDefaults.IMU_HIP] = hipInf
					}
					if (roomOk[IkDefaults.IMU_WAIST]) {
						val dirWaist = if (nEdgeSlots > 1 && edgeOk[1]) infTst[1] else 0.0
						val viaHipWaist = if (nEdgeSlots > 0 && edgeOk[0] && hasDir) min(infTst[0], infTst[eDir]) else 0.0
						val waistInf = if (dirWaist > 0.0) dirWaist else viaHipWaist
						nodeInfo[IkDefaults.IMU_WAIST] = waistInf
						testNodeInfo[IkDefaults.IMU_WAIST] = waistInf
					}
				}

				if (!dropLeftArm && roomOk[IkDefaults.IMU_L_UA] && nEdgeSlots > 6 && edgeOk[6]) {
					val uaInf = min(infTst[6], nodeInfo[IkDefaults.IMU_CHEST])
					nodeInfo[IkDefaults.IMU_L_UA] = uaInf
					testNodeInfo[IkDefaults.IMU_L_UA] = uaInf
				}
				if (!dropRightArm && roomOk[IkDefaults.IMU_R_UA] && nEdgeSlots > 7 && edgeOk[7]) {
					val uaInf = min(infTst[7], nodeInfo[IkDefaults.IMU_CHEST])
					nodeInfo[IkDefaults.IMU_R_UA] = uaInf
					testNodeInfo[IkDefaults.IMU_R_UA] = uaInf
				}
				if (roomOk[IkDefaults.IMU_HIP]) {
					if (roomOk[IkDefaults.IMU_L_THIGH] && nEdgeSlots > 2 && edgeOk[2]) {
						nodeInfo[IkDefaults.IMU_L_THIGH] = infTst[2]
						testNodeInfo[IkDefaults.IMU_L_THIGH] = infTst[2]
						if (roomOk[IkDefaults.IMU_L_SHIN] && nEdgeSlots > 4 && edgeOk[4]) {
							nodeInfo[IkDefaults.IMU_L_SHIN] = infTst[4]
							testNodeInfo[IkDefaults.IMU_L_SHIN] = infTst[4]
						}
					}
					if (roomOk[IkDefaults.IMU_R_THIGH] && nEdgeSlots > 3 && edgeOk[3]) {
						nodeInfo[IkDefaults.IMU_R_THIGH] = infTst[3]
						testNodeInfo[IkDefaults.IMU_R_THIGH] = infTst[3]
						if (roomOk[IkDefaults.IMU_R_SHIN] && nEdgeSlots > 5 && edgeOk[5]) {
							nodeInfo[IkDefaults.IMU_R_SHIN] = infTst[5]
							testNodeInfo[IkDefaults.IMU_R_SHIN] = infTst[5]
						}
					}
				}
			}

			val corObsDeg = DoubleArray(NUM_IMUS) { k ->
				if (roomOk[k] && roomRad[k].isFinite()) {
					wrapDeg(roomRad[k] * RAD_TO_DEG)
				} else {
					roomOk[k] = false
					0.0
				}
			}
			var meanR = 0.0
			var activeCount = 0
			for (e in 0 until nEdgeSlots) {
				if (isReportedMeanEdge(e, dropWaist, dropLeftArm, dropRightArm) && rTst[e].isFinite()) {
					meanR += rTst[e]
					activeCount++
				}
			}
			if (activeCount > 0) meanR /= activeCount
			val chInfoOut = if (roomOk[0] && effInfChTst.isFinite()) effInfChTst else 0.0

			return Svf4HeadingResult(
				corObsDeg = corObsDeg,
				maskObs = roomOk,
				nodeInfo = nodeInfo,
				chInfo = chInfoOut,
				uprightFrac = if (upFrac.isFinite()) upFrac else 0.0,
				meanEdgeR = if (meanR.isFinite()) meanR else 0.0,
				tstAcRms = if (tstAcRms.isFinite()) tstAcRms else 0.0,
				testNodeInfo = testNodeInfo,
				edgeOk = edgeOk,
				dNetRad = dNet,
				edgeCalInfo = edgeCalCopy,
				edgeTstInfo = edgeTstCopy,
				edgeR = edgeRCopy,
				calChInfo = if (calLocked) (if (calChFinite) calChInfo else 0.0) else effInfChTst,
				graphSolved = true,
				chComOk = chComOk && chComFinite,
				chComYawDeg = if (chComOk && chComFinite) chComDeg else 0.0,
				chComInfo = if (chComFinite) infChCom else 0.0,
				chComR = if (chComFinite) rChCom else 0.0,
			)
		}

		/**
		 * Fuses physical SVF4 yaw estimates with the 5 Hz orientation model (`AutoHeadingOriKotlinNet`).
		 * When `svf.graphSolved == true`, jointly solves the Unified 9-Variable Circular Factor Graph
		 * on S^1 across dual-band `HMD->CHEST`, all 9 kinematic edges (including `E8` `HIP<->CHEST`),
		 * and safety-gated `TinyOri` room + relative factors, followed by C1-continuous safety gating.
		 */
		fun fuseSvf4AndTinyOri(
			svf: Svf4HeadingResult,
			ori: AutoHeadingOriKotlinNet.InferenceResult,
			upFrac: Double,
			calAcRms: Double,
			tstAcRms: Double,
			calLocked: Boolean = false,
			recentSvfVeto: BooleanArray? = null,
			timeSinceUprightS: Double = 999.0,
			edgeLocalOppose: BooleanArray? = null,
			dropWaist: Boolean = false,
			dropLeftArm: Boolean = false,
			dropRightArm: Boolean = false,
			appliedYawDeg: DoubleArray? = null,
			sidewaysGazeActive: Boolean = false,
			strapAllGreen: Boolean = true,
		): FusedHeadingResult {
			if (!upFrac.isFinite() || upFrac < UPRIGHT_FRAC_MIN || !tstAcRms.isFinite() || !calAcRms.isFinite()) {
				val holdSafe = DoubleArray(NUM_IMUS) { k ->
					val raw = if (appliedYawDeg != null && k < appliedYawDeg.size) appliedYawDeg[k] else 0.0
					val v = when {
						dropLeftArm && k == IkDefaults.IMU_L_UA -> 0.0

						dropRightArm && k == IkDefaults.IMU_R_UA -> 0.0

						dropWaist && k == IkDefaults.IMU_WAIST -> {
							if (appliedYawDeg != null && IkDefaults.IMU_HIP < appliedYawDeg.size) appliedYawDeg[IkDefaults.IMU_HIP] else 0.0
						}

						else -> raw
					}
					if (v.isFinite()) v else 0.0
				}
				return FusedHeadingResult(
					fusObsDeg = DoubleArray(NUM_IMUS),
					fusSafeDeg = holdSafe,
					maskSafe = BooleanArray(NUM_IMUS) { k -> abs(holdSafe[k]) > 0.25 },
					svfBandOk = false,
				)
			}
			val svfYawDeg = DoubleArray(NUM_IMUS) { k ->
				val v = svf.corObsDeg.getOrElse(k) { 0.0 }
				if (v.isFinite()) v else 0.0
			}
			val svfValid = BooleanArray(NUM_IMUS) { k ->
				svf.maskObs.getOrElse(k) { false } &&
					svf.corObsDeg.getOrElse(k) { Double.NaN }.isFinite() &&
					svf.nodeInfo.getOrElse(k) { Double.NaN }.isFinite()
			}
			val svfNodeInfo = DoubleArray(NUM_IMUS) { k ->
				val v = svf.nodeInfo.getOrElse(k) { 0.0 }
				if (v.isFinite()) v else 0.0
			}
			val svfTestNodeInfo = DoubleArray(NUM_IMUS) { k ->
				val v = svf.testNodeInfo.getOrElse(k) { 0.0 }
				if (v.isFinite()) v else 0.0
			}
			val oriYawDeg = DoubleArray(NUM_IMUS) { k ->
				val v = ori.corObsDeg.getOrElse(k) { 0.0 }
				if (v.isFinite()) v else 0.0
			}
			val oriZeroFirmDeg = DoubleArray(NUM_IMUS) { k ->
				val v = ori.corZfirmDeg.getOrElse(k) { 0.0 }
				if (v.isFinite()) v else 0.0
			}
			val oriZeroFirmMask = BooleanArray(NUM_IMUS) { k ->
				ori.maskZfirm.getOrElse(k) { false } &&
					ori.corObsDeg.getOrElse(k) { Double.NaN }.isFinite() &&
					ori.corZfirmDeg.getOrElse(k) { Double.NaN }.isFinite()
			}
			val oriActive = ori.activeMask
			val roomSigSafe = if (ori.roomSigDeg.isFinite() && ori.roomSigDeg > 0.0) ori.roomSigDeg else 120.0
			val oriSigmaDeg = DoubleArray(NUM_IMUS) { idx ->
				val raw = if (idx == 0) roomSigSafe else ori.relSigDeg.getOrElse(idx - 1) { 120.0 }
				if (raw.isFinite() && raw > 0.0) raw else 120.0
			}
			val svfMeanEdgeR = if (svf.meanEdgeR.isFinite()) svf.meanEdgeR else 0.0
			val svfChInfo = if (svf.chInfo.isFinite()) svf.chInfo else 0.0

			val svfBandOk = (calAcRms in 0.20..1.25) && (tstAcRms in 0.20..1.25) && (svfMeanEdgeR >= 0.85)
			val oriRoomZeroFirmDeg = oriZeroFirmDeg[0]

			fun isSlotActive(j: Int): Boolean {
				if (j == IkDefaults.IMU_WAIST && dropWaist) return false
				if (j == IkDefaults.IMU_L_UA && dropLeftArm) return false
				if (j == IkDefaults.IMU_R_UA && dropRightArm) return false
				return j >= oriActive.size || oriActive[j]
			}

			// Compute room-yaw consensus strictly across active physical trackers (skipping mirrored hip and dropped arms).
			val activeSvfVals = DoubleArray(NUM_IMUS)
			var activeCount = 0
			val activeOriZeroFirmVals = DoubleArray(NUM_IMUS)
			var activeOriCount = 0
			for (j in 0 until NUM_IMUS) {
				if (!isSlotActive(j)) continue
				activeOriZeroFirmVals[activeOriCount++] = oriZeroFirmDeg[j]
				val nodeInfo = if (j == IkDefaults.IMU_CHEST) max(svfNodeInfo[j], svfChInfo) else svfNodeInfo[j]
				val nodeWeight = if (svfValid[j] && svfBandOk && nodeInfo >= MIN_EDGE_INFO) {
					0.50 * min(1.0, max(0.0, (nodeInfo - MIN_EDGE_INFO) / 500.0))
				} else {
					0.0
				}
				if (nodeWeight >= 0.18) {
					activeSvfVals[activeCount++] = svfYawDeg[j]
				}
			}
			val chRoomInfo = max(svfNodeInfo[IkDefaults.IMU_CHEST], svfChInfo)
			val hasSvfRoom = (activeCount >= 2) || (svfValid[IkDefaults.IMU_CHEST] && svfBandOk && chRoomInfo >= 90.0)
			val svfRoomMed = if (activeCount > 0) IkMath.medianInPlace(activeSvfVals, activeCount) else svfYawDeg[IkDefaults.IMU_CHEST]
			val oriMedianZeroFirmDeg = if (activeOriCount > 0) IkMath.medianInPlace(activeOriZeroFirmVals, activeOriCount) else 0.0

			if (svf.graphSolved) {
				return fuseUnifiedFactorGraph(
					svf = svf,
					ori = ori,
					svfYawDeg = svfYawDeg,
					svfValid = svfValid,
					svfNodeInfo = svfNodeInfo,
					svfTestNodeInfo = svfTestNodeInfo,
					oriYawDeg = oriYawDeg,
					oriZeroFirmDeg = oriZeroFirmDeg,
					oriZeroFirmMask = oriZeroFirmMask,
					oriSigmaDeg = oriSigmaDeg,
					oriRoomZeroFirmDeg = oriRoomZeroFirmDeg,
					oriMedianZeroFirmDeg = oriMedianZeroFirmDeg,
					svfBandOk = svfBandOk,
					hasSvfRoom = hasSvfRoom,
					activeCount = activeCount,
					svfRoomMed = svfRoomMed,
					tstAcRms = tstAcRms,
					calLocked = calLocked,
					recentSvfVeto = recentSvfVeto,
					timeSinceUprightS = timeSinceUprightS,
					edgeLocalOppose = edgeLocalOppose,
					dropWaist = dropWaist,
					dropLeftArm = dropLeftArm,
					dropRightArm = dropRightArm,
					appliedYawDeg = appliedYawDeg,
					sidewaysGazeActive = sidewaysGazeActive,
					strapAllGreen = strapAllGreen,
					isSlotActive = ::isSlotActive,
				)
			}

			// Fallback scalar fusion when invoked from unit tests with hand-constructed Svf4HeadingResult (graphSolved = false).
			val fusObs = DoubleArray(NUM_IMUS)
			val fusSafe = DoubleArray(NUM_IMUS)
			val maskSafe = BooleanArray(NUM_IMUS)

			for (k in 0 until NUM_IMUS) {
				if (dropLeftArm && k == IkDefaults.IMU_L_UA) continue
				if (dropRightArm && k == IkDefaults.IMU_R_UA) continue
				if (dropWaist && k == IkDefaults.IMU_WAIST) continue
				val rawHoldVal = if (appliedYawDeg != null && k < appliedYawDeg.size) appliedYawDeg[k] else 0.0
				val holdYaw = if (rawHoldVal.isFinite()) rawHoldVal else 0.0

				val edgeInfo = if (k == IkDefaults.IMU_CHEST) max(svfNodeInfo[k], svfChInfo) else svfNodeInfo[k]
				val testEdgeInfo = if (k == IkDefaults.IMU_CHEST) max(svfTestNodeInfo[k], svfChInfo) else svfTestNodeInfo[k]
				val svfEdgeValid = svfValid[k] && svfBandOk && (edgeInfo >= MIN_EDGE_INFO) && (k != IkDefaults.IMU_HIP || svfChInfo >= MIN_EDGE_INFO * 0.5)
				val effectiveEdgeInfo = if (k == 0 || k == 2) edgeInfo * 1.45 else edgeInfo
				val svfWeight = if (svfEdgeValid) 0.80 * min(1.0, max(0.0, (effectiveEdgeInfo - MIN_EDGE_INFO) / 450.0)) else 0.0

				val agreeDeg = abs(wrapDeg(svfYawDeg[k] - oriYawDeg[k]))
				val sameSign = (svfYawDeg[k] * oriYawDeg[k]) > 0.0
				val blendedYawDeg = if (svfEdgeValid && abs(svfYawDeg[k]) >= 18.0 && oriSigmaDeg[k] > 14.0) {
					svfYawDeg[k]
				} else {
					wrapDeg(oriYawDeg[k] + svfWeight * wrapDeg(svfYawDeg[k] - oriYawDeg[k]))
				}
				// Prevent uncorroborated orientation-model overshoots from pulling past physical SVF4 heading.
				val fusedYawDeg = if (svfEdgeValid && svfWeight >= 0.18 && agreeDeg > 8.0 && sameSign && abs(oriYawDeg[k]) > abs(svfYawDeg[k])) {
					svfYawDeg[k]
				} else {
					blendedYawDeg
				}
				fusObs[k] = fusedYawDeg

				val vetoedK = (recentSvfVeto != null && k < recentSvfVeto.size && recentSvfVeto[k])
				val edgeOppK = (edgeLocalOppose != null && k < edgeLocalOppose.size && edgeLocalOppose[k])
				val directSvfOppose = (svfEdgeValid && agreeDeg > 8.0) ||
					(k == IkDefaults.IMU_CHEST && svfValid[k] && svfBandOk && edgeInfo >= 60.0 && agreeDeg > 8.0) ||
					edgeOppK
				val quietStanding = !svfBandOk && tstAcRms < 0.20

				if (svfEdgeValid && svfWeight >= 0.18) {
					// Require either shrunk-model confirmation or >= 3.2 deg physical SVF4 drift before pulling.
					if ((agreeDeg <= 8.0 && (oriZeroFirmMask[k] || abs(svfYawDeg[k]) >= 3.2)) || (sameSign && min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 4.0)) {
						val r = softRampDeg(fusedYawDeg)
						fusSafe[k] = if (abs(r) < 1e-6 && abs(holdYaw) > 0.25 && !(abs(svfYawDeg[k]) <= 2.5 && abs(oriYawDeg[k]) <= 2.5)) {
							holdYaw
						} else {
							r
						}
					} else if (abs(svfYawDeg[k]) >= 18.0 && (oriSigmaDeg[k] > 12.0 || abs(oriYawDeg[k]) > 12.0)) {
						fusSafe[k] = svfYawDeg[k]
					} else if (calLocked &&
						timeSinceUprightS <= POST_SIT_RESCUE_WINDOW_S &&
						testEdgeInfo >= POST_SIT_MIN_INFO &&
						abs(svfYawDeg[k]) >= POST_SIT_MIN_DRIFT_DEG
					) {
						// Right after standing up, trust high-information physical SVF4 (>= 15 deg) over stale seated orientation history.
						fusSafe[k] = svfYawDeg[k]
					} else if (oriZeroFirmMask[k] && (svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0) && abs(svfYawDeg[k]) >= 3.2) {
						// Cap orientation-model pull to physical SVF4 magnitude and apply the same 3.2 deg soft ramp.
						val cappedYawDeg = if (abs(oriZeroFirmDeg[k]) > abs(svfYawDeg[k])) svfYawDeg[k] else oriZeroFirmDeg[k]
						val ramped = softRampDeg(cappedYawDeg)
						fusSafe[k] = if (abs(ramped) < 1e-6 && abs(holdYaw) > 0.25) holdYaw else ramped
					} else {
						fusSafe[k] = holdYaw
					}
				} else {
					val roomUncorr = !svfBandOk || !hasSvfRoom || abs(wrapDeg(oriRoomZeroFirmDeg - svfRoomMed)) > 8.0
					val svfStrongCorroborated = svfBandOk &&
						activeCount >= 2 &&
						abs(svfRoomMed) >= 12.0 &&
						(svfRoomMed * oriRoomZeroFirmDeg > 0.0)
					val chestZfOppose = k == IkDefaults.IMU_CHEST &&
						svfValid[k] &&
						svfBandOk &&
						edgeInfo >= 60.0 &&
						abs(wrapDeg(svfYawDeg[k] - oriZeroFirmDeg[k])) > 8.0
					val oriFiniteK = ori.corObsDeg.getOrElse(k) { Double.NaN }.isFinite()
					fusSafe[k] = computeOriFallbackSafe(
						k = k,
						holdYaw = holdYaw,
						roomUncorr = roomUncorr,
						quietStanding = quietStanding,
						vetoedK = vetoedK,
						directSvfOppose = directSvfOppose,
						chestZfOppose = chestZfOppose,
						sidewaysGazeActive = sidewaysGazeActive,
						svfStrongCorroborated = svfStrongCorroborated,
						svfRoomMed = svfRoomMed,
						oriYawK = oriYawDeg[k],
						oriZeroFirmK = oriZeroFirmDeg[k],
						oriZeroFirmMaskK = oriZeroFirmMask[k],
						oriMedianZeroFirmDeg = oriMedianZeroFirmDeg,
						oriFiniteK = oriFiniteK,
						svfValidK = svfValid[k],
						svfBandOk = svfBandOk,
						nodeEdgeInfoK = edgeInfo,
						svfYawK = svfYawDeg[k],
					)
				}
				maskSafe[k] = abs(fusSafe[k]) > 0.25
			}
			if (dropWaist) {
				fusObs[IkDefaults.IMU_WAIST] = fusObs[IkDefaults.IMU_HIP]
				fusSafe[IkDefaults.IMU_WAIST] = fusSafe[IkDefaults.IMU_HIP]
			}
			for (k in 0 until NUM_IMUS) {
				if (!fusObs[k].isFinite()) fusObs[k] = 0.0
				if (!fusSafe[k].isFinite()) {
					val raw = if (appliedYawDeg != null && k < appliedYawDeg.size) appliedYawDeg[k] else 0.0
					fusSafe[k] = if (raw.isFinite()) raw else 0.0
				}
				maskSafe[k] = abs(fusSafe[k]) > 0.25
			}
			return FusedHeadingResult(fusObs, fusSafe, maskSafe, svfBandOk)
		}

		private fun softRampDeg(yawDeg: Double): Double {
			val mag = abs(yawDeg)
			if (mag <= 3.2) return 0.0
			val rLow = min(1.0, (mag - 3.2) / 4.5)
			val yLow = (mag - 2.4 * (1.0 - 0.5 * rLow)) * rLow
			val tHigh = ((mag - 13.5) / 7.0).coerceIn(0.0, 1.0)
			val sHigh = tHigh * tHigh * (3.0 - 2.0 * tHigh)
			return sign(yawDeg) * (yLow + sHigh * (mag - yLow))
		}

		private fun softRampHighConfDeg(yawDeg: Double): Double {
			val mag = abs(yawDeg)
			if (mag <= 3.0) return 0.0
			val t = ((mag - 3.0) / 3.0).coerceIn(0.0, 1.0)
			val s = t * t * (3.0 - 2.0 * t)
			return sign(yawDeg) * (mag * s)
		}

		private fun softRampBlendDeg(yawDeg: Double, strongConf: Double): Double {
			val rLow = softRampDeg(yawDeg)
			if (strongConf <= 1e-6) return rLow
			val rHigh = softRampHighConfDeg(yawDeg)
			return rLow + strongConf.coerceIn(0.0, 1.0) * (rHigh - rLow)
		}

		private fun rampOrHold(
			yawDeg: Double,
			holdYaw: Double,
			allowClearZero: Boolean,
			strongConf: Double = 0.0,
		): Double {
			val r = softRampBlendDeg(yawDeg, strongConf)
			val holdFloor = 0.35
			return if (abs(r) < holdFloor && abs(holdYaw) > 0.25 && !allowClearZero) holdYaw else r
		}

		private fun computeOriFallbackSafe(
			k: Int,
			holdYaw: Double,
			roomUncorr: Boolean,
			quietStanding: Boolean,
			vetoedK: Boolean,
			directSvfOppose: Boolean,
			chestZfOppose: Boolean,
			sidewaysGazeActive: Boolean,
			svfStrongCorroborated: Boolean,
			svfRoomMed: Double,
			oriYawK: Double,
			oriZeroFirmK: Double,
			oriZeroFirmMaskK: Boolean,
			oriMedianZeroFirmDeg: Double,
			oriFiniteK: Boolean,
			svfValidK: Boolean,
			svfBandOk: Boolean,
			nodeEdgeInfoK: Double,
			svfYawK: Double,
		): Double {
			if (k >= 7) return holdYaw
			// Leg slots (3..6) lack an external world anchor and carry large natural
			// stance/crouch/leg-crossing yaw DOF; hold when acceleration observability
			// (!svfEdgeValid[k]) is absent rather than letting uncorroborated TinyOri drag legs.
			if (k in 3..6) return holdYaw
			if (roomUncorr) {
				if (quietStanding || vetoedK || directSvfOppose || (k == IkDefaults.IMU_CHEST && sidewaysGazeActive)) {
					return holdYaw
				}
				val baseRoom = if (svfStrongCorroborated) svfRoomMed else 0.0
				if (k == IkDefaults.IMU_CHEST && abs(baseRoom) < 1e-9) return holdYaw
				val relOnly = wrapDeg(oriZeroFirmK - oriMedianZeroFirmDeg)
				val rawCand = if (abs(relOnly) > 0.25) wrapDeg(baseRoom + relOnly) else baseRoom
				val cand = if (baseRoom == 0.0) {
					if (oriZeroFirmMaskK && oriFiniteK && rawCand * oriZeroFirmK > 0.0 && rawCand * oriYawK > 0.0) {
						val capMag = min(abs(oriZeroFirmK), abs(oriYawK))
						if (abs(rawCand) > capMag) sign(rawCand) * capMag else rawCand
					} else {
						0.0
					}
				} else {
					rawCand
				}
				val chestCandOppose = k == IkDefaults.IMU_CHEST &&
					svfValidK &&
					svfBandOk &&
					nodeEdgeInfoK >= 60.0 &&
					abs(wrapDeg(svfYawK - cand)) > 8.0
				val acceptCand = !chestCandOppose &&
					abs(cand) > 0.25 &&
					(abs(relOnly) > 0.25 || abs(baseRoom) >= 3.2) &&
					!(baseRoom == 0.0 && abs(cand) <= 2.5)
				val antiUnwind = abs(holdYaw) > 0.25 &&
					(cand * holdYaw <= 0.0 || abs(cand) < abs(holdYaw))
				return if (acceptCand && !antiUnwind) cand else holdYaw
			}
			if (oriZeroFirmMaskK && !vetoedK && !directSvfOppose && !chestZfOppose) {
				val candZf = oriZeroFirmK
				val zfUnwind = abs(holdYaw) > 0.25 && (candZf * holdYaw <= 0.0 || abs(candZf) < abs(holdYaw))
				if (!zfUnwind) return candZf
				val oriSameSign = oriFiniteK && (oriYawK * holdYaw > 0.0)
				val oriSupportsHold = oriSameSign && abs(oriYawK) >= abs(holdYaw) - 3.0
				val svfSupportsHold = svfBandOk &&
					svfValidK &&
					nodeEdgeInfoK >= 60.0 &&
					(svfYawK * holdYaw > 0.0) &&
					abs(svfYawK) >= abs(holdYaw) - 3.0
				if (oriSupportsHold || svfSupportsHold) return holdYaw
				if (oriSameSign && abs(candZf) < abs(oriYawK) - 1.5) {
					return sign(holdYaw) * min(abs(holdYaw), abs(oriYawK))
				}
				return candZf
			}
			return holdYaw
		}

		private inline fun isSlotBitActive(activeSlotMask: Int, k: Int): Boolean = (activeSlotMask and (1 shl k)) != 0

		private fun fuseUnifiedFactorGraph(
			svf: Svf4HeadingResult,
			ori: AutoHeadingOriKotlinNet.InferenceResult,
			svfYawDeg: DoubleArray,
			svfValid: BooleanArray,
			svfNodeInfo: DoubleArray,
			svfTestNodeInfo: DoubleArray,
			oriYawDeg: DoubleArray,
			oriZeroFirmDeg: DoubleArray,
			oriZeroFirmMask: BooleanArray,
			oriSigmaDeg: DoubleArray,
			oriRoomZeroFirmDeg: Double,
			oriMedianZeroFirmDeg: Double,
			svfBandOk: Boolean,
			hasSvfRoom: Boolean,
			activeCount: Int,
			svfRoomMed: Double,
			tstAcRms: Double,
			calLocked: Boolean,
			recentSvfVeto: BooleanArray?,
			timeSinceUprightS: Double,
			edgeLocalOppose: BooleanArray?,
			dropWaist: Boolean,
			dropLeftArm: Boolean,
			dropRightArm: Boolean,
			appliedYawDeg: DoubleArray?,
			sidewaysGazeActive: Boolean,
			strapAllGreen: Boolean,
			isSlotActive: (Int) -> Boolean,
		): FusedHeadingResult {
			var activeSlotMask = 0
			for (k in 0 until NUM_IMUS) {
				if (isSlotActive(k)) activeSlotMask = activeSlotMask or (1 shl k)
			}

			val quietStanding = !svfBandOk && tstAcRms < 0.20
			val svfStrongCorroborated = svfBandOk &&
				activeCount >= 2 &&
				abs(svfRoomMed) >= 12.0 &&
				(svfRoomMed * oriRoomZeroFirmDeg > 0.0)
			val roomUncorr = !svfBandOk || !hasSvfRoom || abs(wrapDeg(oriRoomZeroFirmDeg - svfRoomMed)) > 8.0

			val nodeEdgeInfo = DoubleArray(NUM_IMUS)
			val nodeTestInfo = DoubleArray(NUM_IMUS)
			val svfEdgeValid = BooleanArray(NUM_IMUS)
			val svfStrongConf = DoubleArray(NUM_IMUS)
			val vetoed = BooleanArray(NUM_IMUS)
			val edgeOpp = BooleanArray(NUM_IMUS)
			val agreeDeg = DoubleArray(NUM_IMUS)
			val sameSign = BooleanArray(NUM_IMUS)
			val agreeOk = BooleanArray(NUM_IMUS)
			val sameSignMin4 = BooleanArray(NUM_IMUS)
			val oriAgrees = BooleanArray(NUM_IMUS)
			val isPostSitRescue = BooleanArray(NUM_IMUS)
			val oriRoomW = DoubleArray(NUM_IMUS)
			val oriRoomTarget = DoubleArray(NUM_IMUS)
			val zeroPriorW = DoubleArray(NUM_IMUS) { 1e-4 }

			fun edgeOkAt(e: Int): Boolean = e < svf.edgeOk.size && svf.edgeOk[e]
			fun edgeCalAt(e: Int): Double = svf.edgeCalInfo.getOrNull(e)?.takeIf { it.isFinite() } ?: 0.0
			fun edgeRAt(e: Int): Double = svf.edgeR.getOrNull(e)?.takeIf { it.isFinite() } ?: 0.0

			var nOriRoomSvfNodes = 0
			val chInfoSafe = if (svf.chInfo.isFinite()) svf.chInfo else 0.0
			val calChInfoSafe = if (svf.calChInfo.isFinite()) svf.calChInfo else 0.0
			val meanEdgeRSafe = if (svf.meanEdgeR.isFinite()) svf.meanEdgeR else 0.0
			val chComRSafe = if (svf.chComR.isFinite()) svf.chComR else 0.0
			val roomSigEff = max(if (ori.roomSigDeg.isFinite() && ori.roomSigDeg > 0.0) ori.roomSigDeg else 120.0, 2.5)
			val oriRelSigSafe = DoubleArray(NUM_IMUS - 1) { j ->
				val s = ori.relSigDeg.getOrElse(j) { 120.0 }
				if (s.isFinite() && s > 0.0) s else 120.0
			}
			val oriFinite = BooleanArray(NUM_IMUS) { k ->
				ori.corObsDeg.getOrElse(k) { Double.NaN }.isFinite()
			}
			for (k in 0 until NUM_IMUS) {
				val eInfo = if (k == IkDefaults.IMU_CHEST) max(svfNodeInfo[k], chInfoSafe) else svfNodeInfo[k]
				val tInfo = if (k == IkDefaults.IMU_CHEST) max(svfTestNodeInfo[k], chInfoSafe) else svfTestNodeInfo[k]
				nodeEdgeInfo[k] = eInfo
				nodeTestInfo[k] = tInfo
				svfEdgeValid[k] = svfValid[k] && svfBandOk && (eInfo >= MIN_EDGE_INFO) && (k != IkDefaults.IMU_HIP || chInfoSafe >= MIN_EDGE_INFO * 0.5)
				if (k <= 6 && svfEdgeValid[k] && calLocked) {
					val tEff = if (k == IkDefaults.IMU_HIP) min(tInfo, chInfoSafe) else tInfo
					// HMD->CHEST baseline yaw is fixed 0.0 deg
					val cInfo = when (k) {
						IkDefaults.IMU_CHEST -> chInfoSafe

						IkDefaults.IMU_HIP -> {
							val c8 = if (edgeOkAt(IkDefaults.EDGE_HIP_CHEST_DIRECT)) edgeCalAt(IkDefaults.EDGE_HIP_CHEST_DIRECT) else 0.0
							val c01 = if (edgeOkAt(0) && edgeOkAt(1)) min(edgeCalAt(0), edgeCalAt(1)) else 0.0
							max(c8, c01)
						}

						IkDefaults.IMU_WAIST -> {
							if (edgeOkAt(1)) {
								edgeCalAt(1)
							} else if (edgeOkAt(0) && edgeOkAt(IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
								min(edgeCalAt(0), edgeCalAt(IkDefaults.EDGE_HIP_CHEST_DIRECT))
							} else {
								0.0
							}
						}

						IkDefaults.IMU_L_THIGH -> edgeCalAt(2)

						IkDefaults.IMU_R_THIGH -> edgeCalAt(3)

						IkDefaults.IMU_L_SHIN -> edgeCalAt(4)

						IkDefaults.IMU_R_SHIN -> edgeCalAt(5)

						IkDefaults.IMU_L_UA -> edgeCalAt(6)

						IkDefaults.IMU_R_UA -> edgeCalAt(7)

						else -> 0.0
					}
					val rNode = when (k) {
						IkDefaults.IMU_CHEST -> {
							val rDir = if (edgeOkAt(IkDefaults.EDGE_HIP_CHEST_DIRECT)) edgeRAt(IkDefaults.EDGE_HIP_CHEST_DIRECT) else meanEdgeRSafe
							if (svf.chComOk && chComRSafe >= COM_CH_MIN_R) max(rDir, chComRSafe) else rDir
						}

						IkDefaults.IMU_HIP -> {
							val r8 = if (edgeOkAt(IkDefaults.EDGE_HIP_CHEST_DIRECT)) edgeRAt(IkDefaults.EDGE_HIP_CHEST_DIRECT) else 0.0
							val r01 = if (edgeOkAt(0) && edgeOkAt(1)) min(edgeRAt(0), edgeRAt(1)) else 0.0
							max(r8, r01)
						}

						IkDefaults.IMU_WAIST -> {
							if (edgeOkAt(1)) {
								edgeRAt(1)
							} else if (edgeOkAt(0) && edgeOkAt(IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
								min(edgeRAt(0), edgeRAt(IkDefaults.EDGE_HIP_CHEST_DIRECT))
							} else {
								0.0
							}
						}

						IkDefaults.IMU_L_THIGH -> edgeRAt(2)

						IkDefaults.IMU_R_THIGH -> edgeRAt(3)

						IkDefaults.IMU_L_SHIN -> edgeRAt(4)

						IkDefaults.IMU_R_SHIN -> edgeRAt(5)

						IkDefaults.IMU_L_UA -> edgeRAt(6)

						IkDefaults.IMU_R_UA -> edgeRAt(7)

						else -> 0.0
					}
					val harmInf = if (k == IkDefaults.IMU_CHEST) {
						tEff
					} else if (cInfo > 0.0) {
						2.0 * tEff * cInfo / max(1.0, tEff + cInfo)
					} else {
						0.0
					}
					val infLow = 190.0
					val infSpan = 140.0
					val qInf = ((harmInf - infLow) / infSpan).coerceIn(0.0, 1.0)
					val qAc = ((tstAcRms - 0.23) / 0.14).coerceIn(0.0, 1.0)
					val qR = ((rNode - 0.85) / 0.05).coerceIn(0.0, 1.0)
					svfStrongConf[k] = qInf * qAc * qR
				}
				vetoed[k] = (recentSvfVeto != null && k < recentSvfVeto.size && recentSvfVeto[k])
				edgeOpp[k] = (edgeLocalOppose != null && k < edgeLocalOppose.size && edgeLocalOppose[k])
				agreeDeg[k] = abs(wrapDeg(svfYawDeg[k] - oriYawDeg[k]))
				sameSign[k] = (svfYawDeg[k] * oriYawDeg[k]) > 0.0
				agreeOk[k] = agreeDeg[k] <= 8.0 && (oriZeroFirmMask[k] || abs(svfYawDeg[k]) >= 3.2)
				sameSignMin4[k] = sameSign[k] && min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 4.0
				oriAgrees[k] = oriFinite[k] && (agreeOk[k] || sameSignMin4[k])
				// Post-sit SVF4 rescue activates ONLY when TinyOri is still stale or disagreeing
				isPostSitRescue[k] = !oriAgrees[k] &&
					calLocked &&
					svfEdgeValid[k] &&
					timeSinceUprightS <= POST_SIT_RESCUE_WINDOW_S &&
					tInfo >= POST_SIT_MIN_INFO &&
					abs(svfYawDeg[k]) >= POST_SIT_MIN_DRIFT_DEG

				if (!isSlotBitActive(activeSlotMask, k)) {
					zeroPriorW[k] = 1.0
					continue
				}
				if (svfEdgeValid[k]) {
					val temperingTowardZero = oriAgrees[k] &&
						abs(oriYawDeg[k]) < abs(svfYawDeg[k]) &&
						(!strapAllGreen || sidewaysGazeActive || svfStrongConf[k] < 0.50)
					val vetoBlockOri = (vetoed[k] || edgeOpp[k]) && !temperingTowardZero
					val allowOri = oriFinite[k] &&
						!vetoBlockOri &&
						!isPostSitRescue[k] &&
						!(abs(svfYawDeg[k]) >= 18.0 && oriSigmaDeg[k] > 14.0) &&
						(
							oriAgrees[k] ||
								(sameSign[k] && min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 3.0 && abs(oriYawDeg[k]) <= abs(svfYawDeg[k]) + 2.0)
							)
					if (allowOri) {
						val sigEff = max(oriSigmaDeg[k], 2.5)
						val aRat = agreeDeg[k] / 8.0
						val baseGain = if (k >= 7) 7.5 else 5.5
						val atten = if (k >= 7 && sameSignMin4[k]) 0.15 else 0.50
						val edgeFade = if (!sameSignMin4[k] && agreeDeg[k] > 6.0) {
							((8.0 - agreeDeg[k]) / 2.0).coerceIn(0.0, 1.0)
						} else {
							1.0
						}
						oriRoomW[k] = (baseGain / (sigEff * sigEff)).coerceIn(0.10, 0.95) * edgeFade / (1.0 + atten * aRat * aRat)
						oriRoomTarget[k] = oriYawDeg[k]
						nOriRoomSvfNodes++
					}
				} else if (!quietStanding && !vetoed[k] && !edgeOpp[k]) {
					val directOpp = (svfEdgeValid[k] && agreeDeg[k] > 8.0) || edgeOpp[k]
					if (!directOpp) {
						if (k >= 7) {
							zeroPriorW[k] = 1.0
						} else if (!roomUncorr && oriZeroFirmMask[k]) {
							val sigEff = max(oriSigmaDeg[k], 2.5)
							oriRoomW[k] = (4.5 / (sigEff * sigEff)).coerceIn(0.15, 0.70)
							oriRoomTarget[k] = oriZeroFirmDeg[k]
						} else if (svfStrongCorroborated) {
							oriRoomW[k] = 0.70
							oriRoomTarget[k] = svfRoomMed
						} else if (!svfBandOk && tstAcRms > 1.25 && oriZeroFirmMask[k]) {
							oriRoomW[k] = 1.0
							oriRoomTarget[k] = oriZeroFirmDeg[k]
						} else if (k == IkDefaults.IMU_CHEST && svfBandOk && svfValid[k] && svfNodeInfo[k] >= MIN_EDGE_INFO * 0.5 && oriAgrees[k]) {
							// Corroborated HMD->CHEST (`svfChActive` + `oriAgrees`) actively anchors CHEST; avoid 0.80 zero bias.
							zeroPriorW[k] = 1e-4
						} else {
							zeroPriorW[k] = 0.80
						}
					} else {
						zeroPriorW[k] = 1.0
					}
				} else {
					zeroPriorW[k] = 1.0
				}
			}

			// Precompute SVF4 anchor & edge precision weights inside the joint graph
			val chNodeInfo = svfNodeInfo[IkDefaults.IMU_CHEST]
			val svfChActive = svfBandOk && svfValid[IkDefaults.IMU_CHEST] && chNodeInfo >= MIN_EDGE_INFO * 0.5
			val svfChW = if (svfChActive) {
				val chInfEff = if (calLocked && calChInfoSafe > 0.0) {
					2.0 * chNodeInfo * calChInfoSafe / max(1.0, chNodeInfo + calChInfoSafe)
				} else {
					chNodeInfo
				}
				(chInfEff / 240.0).coerceIn(0.35, 3.0)
			} else {
				0.0
			}
			val nEdges = min(svf.edgeOk.size, IkDefaults.TOTAL_EDGE_SLOTS)
			val svfEdgeW = DoubleArray(nEdges)
			val svfEdgeDeg = DoubleArray(nEdges)
			if (svfBandOk) {
				for (e in 0 until nEdges) {
					if (!svf.edgeOk[e]) continue
					if (!isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm)) continue
					val dRad = svf.dNetRad.getOrNull(e) ?: continue
					if (!dRad.isFinite()) continue
					val tInf = svf.edgeTstInfo.getOrNull(e)?.takeIf { it.isFinite() && it > 0.0 } ?: 500.0
					val cInf = svf.edgeCalInfo.getOrNull(e)?.takeIf { it.isFinite() && it > 0.0 } ?: tInf
					val ih = if (calLocked) 2.0 * tInf * cInf / max(1.0, tInf + cInf) else tInf
					val rE = (svf.edgeR.getOrNull(e)?.takeIf { it.isFinite() && it > 0.0 } ?: 0.90).coerceIn(0.5, 0.999)
					val qR = ((rE - 0.50) / 0.45).coerceIn(0.35, 1.0)
					svfEdgeW[e] = when (e) {
						6, 7 -> (ih / 620.0).coerceIn(0.20, 0.90) * qR
						4, 5 -> (ih / 220.0).coerceIn(0.45, 3.2) * qR
						else -> (ih / 220.0).coerceIn(0.45, 3.8) * qR
					}
					svfEdgeDeg[e] = wrapDeg(dRad * RAD_TO_DEG)
				}
			}

			val oriRelW = DoubleArray(NUM_IMUS)
			val oriRelTarget = DoubleArray(NUM_IMUS)
			buildTinyOriFactorWeights(
				activeSlotMask = activeSlotMask,
				nOriRoomSvfNodes = nOriRoomSvfNodes,
				svfChActive = svfChActive,
				svfChW = svfChW,
				nEdges = nEdges,
				svfEdgeW = svfEdgeW,
				svfEdgeValid = svfEdgeValid,
				svfValid = svfValid,
				nodeEdgeInfo = nodeEdgeInfo,
				svfStrongConf = svfStrongConf,
				svfYawDeg = svfYawDeg,
				oriYawDeg = oriYawDeg,
				oriZeroFirmDeg = oriZeroFirmDeg,
				oriZeroFirmMask = oriZeroFirmMask,
				oriFinite = oriFinite,
				oriRelSigSafe = oriRelSigSafe,
				oriAgrees = oriAgrees,
				sameSignMin4 = sameSignMin4,
				agreeDeg = agreeDeg,
				vetoed = vetoed,
				edgeOpp = edgeOpp,
				isPostSitRescue = isPostSitRescue,
				roomSigEff = roomSigEff,
				svfBandOk = svfBandOk,
				quietStanding = quietStanding,
				tstAcRms = tstAcRms,
				sidewaysGazeActive = sidewaysGazeActive,
				strapAllGreen = strapAllGreen,
				oriRoomW = oriRoomW,
				oriRelW = oriRelW,
				oriRelTarget = oriRelTarget,
			)

			val theta = DoubleArray(NUM_IMUS) { k ->
				when {
					!isSlotBitActive(activeSlotMask, k) -> 0.0
					svfBandOk && svf.maskObs[k] -> svfYawDeg[k]
					oriRoomW[k] > 0.0 -> oriRoomTarget[k]
					else -> 0.0
				}
			}
			solveCircularFactorGraphIrls(
				activeSlotMask = activeSlotMask,
				zeroPriorW = zeroPriorW,
				svfChActive = svfChActive,
				svfChW = svfChW,
				svfYawDeg = svfYawDeg,
				svfValid = svfValid,
				nEdges = nEdges,
				svfEdgeW = svfEdgeW,
				svfEdgeDeg = svfEdgeDeg,
				oriRoomW = oriRoomW,
				oriRoomTarget = oriRoomTarget,
				oriAgrees = oriAgrees,
				oriRelW = oriRelW,
				oriRelTarget = oriRelTarget,
				dropWaist = dropWaist,
				outTheta = theta,
			)

			val fusObs = DoubleArray(NUM_IMUS) { k -> theta[k] }
			val fusSafe = DoubleArray(NUM_IMUS)
			val maskSafe = BooleanArray(NUM_IMUS)
			applyPostGraphSafetyEnvelope(
				fusObs = fusObs,
				svfYawDeg = svfYawDeg,
				svfValid = svfValid,
				svfEdgeValid = svfEdgeValid,
				nodeEdgeInfo = nodeEdgeInfo,
				nodeTestInfo = nodeTestInfo,
				svfStrongConf = svfStrongConf,
				oriYawDeg = oriYawDeg,
				oriZeroFirmDeg = oriZeroFirmDeg,
				oriZeroFirmMask = oriZeroFirmMask,
				oriSigmaDeg = oriSigmaDeg,
				oriMedianZeroFirmDeg = oriMedianZeroFirmDeg,
				oriFinite = oriFinite,
				oriAgrees = oriAgrees,
				sameSign = sameSign,
				agreeDeg = agreeDeg,
				vetoed = vetoed,
				edgeOpp = edgeOpp,
				isPostSitRescue = isPostSitRescue,
				appliedYawDeg = appliedYawDeg,
				roomUncorr = roomUncorr,
				quietStanding = quietStanding,
				svfBandOk = svfBandOk,
				svfStrongCorroborated = svfStrongCorroborated,
				svfRoomMed = svfRoomMed,
				timeSinceUprightS = timeSinceUprightS,
				sidewaysGazeActive = sidewaysGazeActive,
				strapAllGreen = strapAllGreen,
				dropWaist = dropWaist,
				dropLeftArm = dropLeftArm,
				dropRightArm = dropRightArm,
				outFusSafe = fusSafe,
				outMaskSafe = maskSafe,
			)
			return FusedHeadingResult(fusObs, fusSafe, maskSafe, svfBandOk)
		}

		private fun buildTinyOriFactorWeights(
			activeSlotMask: Int,
			nOriRoomSvfNodes: Int,
			svfChActive: Boolean,
			svfChW: Double,
			nEdges: Int,
			svfEdgeW: DoubleArray,
			svfEdgeValid: BooleanArray,
			svfValid: BooleanArray,
			nodeEdgeInfo: DoubleArray,
			svfStrongConf: DoubleArray,
			svfYawDeg: DoubleArray,
			oriYawDeg: DoubleArray,
			oriZeroFirmDeg: DoubleArray,
			oriZeroFirmMask: BooleanArray,
			oriFinite: BooleanArray,
			oriRelSigSafe: DoubleArray,
			oriAgrees: BooleanArray,
			sameSignMin4: BooleanArray,
			agreeDeg: DoubleArray,
			vetoed: BooleanArray,
			edgeOpp: BooleanArray,
			isPostSitRescue: BooleanArray,
			roomSigEff: Double,
			svfBandOk: Boolean,
			quietStanding: Boolean,
			tstAcRms: Double,
			sidewaysGazeActive: Boolean,
			strapAllGreen: Boolean,
			oriRoomW: DoubleArray,
			oriRelW: DoubleArray,
			oriRelTarget: DoubleArray,
		) {
			// Normalize correlated TinyOri unary room weights separately on torso+legs (0..6) vs arms (7..8),
			// then attenuate TinyOri unary pull whenever physical SVF4 has strong locked walk excitation & coherence.
			if (nOriRoomSvfNodes > 0) {
				var sumTorsoLegW = 0.0
				for (k in 0..6) {
					if (svfEdgeValid[k] && oriRoomW[k] > 0.0) {
						sumTorsoLegW += oriRoomW[k]
					}
				}
				val maxTorsoLegRoomW = (3.6 / (roomSigEff * roomSigEff)).coerceIn(0.10, 0.55)
				if (sumTorsoLegW > maxTorsoLegRoomW && sumTorsoLegW > 1e-9) {
					val scale = maxTorsoLegRoomW / sumTorsoLegW
					for (k in 0..6) {
						if (svfEdgeValid[k] && oriRoomW[k] > 0.0) oriRoomW[k] *= scale
					}
				}
				if (svfChActive && svfEdgeValid[IkDefaults.IMU_CHEST] && oriRoomW[IkDefaults.IMU_CHEST] > 0.0 && oriAgrees[IkDefaults.IMU_CHEST]) {
					val chTargetRatioW = if (strapAllGreen && !sidewaysGazeActive && agreeDeg[IkDefaults.IMU_CHEST] < 30.0) {
						(0.19 * svfChW * (1.0 - 0.70 * svfStrongConf[IkDefaults.IMU_CHEST])).coerceIn(0.0, 0.55)
					} else {
						val qDriftCh = ((abs(svfYawDeg[IkDefaults.IMU_CHEST]) - 14.5) / 6.0).coerceIn(0.0, 1.0)
						(0.19 * svfChW * (1.0 - 0.60 * svfStrongConf[IkDefaults.IMU_CHEST] * qDriftCh)).coerceIn(0.0, 0.55)
					}
					if (oriRoomW[IkDefaults.IMU_CHEST] < chTargetRatioW) {
						oriRoomW[IkDefaults.IMU_CHEST] = chTargetRatioW
					}
				}
				val maxPerArmRoomW = 0.5 * max(1.10, 7.0 / (roomSigEff * roomSigEff)).coerceIn(1.10, 1.80)
				for (k in 7..8) {
					if (svfEdgeValid[k] && oriRoomW[k] > 0.0) {
						if (sameSignMin4[k]) {
							val eArm = k - 1
							val wEdgeArm = if (eArm < nEdges) svfEdgeW[eArm] else 0.0
							val svfFrac = 0.80 * ((nodeEdgeInfo[k] - MIN_EDGE_INFO) / 450.0).coerceIn(0.0, 1.0)
							if (wEdgeArm > 0.0 && svfFrac > 1e-3) {
								val ratio = ((1.0 - svfFrac) / svfFrac).coerceIn(0.25, 1.25)
								val armWant = (wEdgeArm * ratio).coerceIn(0.15, 1.15)
								if (oriRoomW[k] < armWant) oriRoomW[k] = armWant
							}
						}
						if (oriRoomW[k] > maxPerArmRoomW) {
							oriRoomW[k] = maxPerArmRoomW
						}
					}
				}
				for (k in 0..6) {
					if (svfEdgeValid[k] && svfStrongConf[k] > 0.0 && oriRoomW[k] > 0.0) {
						if (strapAllGreen && k <= 4 && !sidewaysGazeActive && agreeDeg[k] < 30.0) {
							oriRoomW[k] *= (1.0 - 0.75 * svfStrongConf[k])
						} else {
							val qDriftK = ((abs(svfYawDeg[k]) - 14.5) / 6.0).coerceIn(0.0, 1.0)
							val effStrongK = svfStrongConf[k] * qDriftK
							if (effStrongK > 0.0) {
								oriRoomW[k] *= (1.0 - 0.65 * effStrongK)
							}
						}
					}
				}
			}

			// Safety-gated & correlation-normalized TinyOri relative-to-HIP factors (j in 1..8)
			if (!quietStanding) {
				var sumRelW = 0.0
				for (j in 1 until NUM_IMUS) {
					if (!isSlotBitActive(activeSlotMask, j) || vetoed[j] || vetoed[0] || edgeOpp[j] || isPostSitRescue[j] || isPostSitRescue[0]) continue
					if (!oriFinite[j] || !oriFinite[0]) continue
					if (j >= 7 && !svfEdgeValid[j]) continue
					val relOri = wrapDeg(oriYawDeg[j] - oriYawDeg[0])
					if (svfBandOk) {
						if (svfValid[j] && svfValid[0] && nodeEdgeInfo[j] >= MIN_EDGE_INFO) {
							val relSvf = wrapDeg(svfYawDeg[j] - svfYawDeg[0])
							val relDiff = abs(wrapDeg(relOri - relSvf))
							if (relDiff <= 8.0 && (oriZeroFirmMask[j] || abs(svfYawDeg[j]) >= 3.2)) {
								val sigRel = max(oriRelSigSafe[j - 1], 2.5)
								val rRat = relDiff / 8.0
								val wRel = (2.0 / (sigRel * sigRel)).coerceIn(0.03, 0.25) / (1.0 + 0.5 * rRat * rRat)
								oriRelW[j] = wRel
								oriRelTarget[j] = relOri
								sumRelW += wRel
							}
						}
					} else if (tstAcRms > 1.25 && (oriZeroFirmMask[j] || oriZeroFirmMask[0])) {
						val relZf = wrapDeg(oriZeroFirmDeg[j] - oriZeroFirmDeg[0])
						val sigRel = max(oriRelSigSafe[j - 1], 2.5)
						oriRelW[j] = (3.5 / (sigRel * sigRel)).coerceIn(0.06, 0.55)
						oriRelTarget[j] = relZf
					}
				}
				if (svfBandOk && sumRelW > 1e-9) {
					val maxTotalRelW = (3.0 / (roomSigEff * roomSigEff)).coerceIn(0.08, 0.45)
					if (sumRelW > maxTotalRelW) {
						val relScale = maxTotalRelW / sumRelW
						for (j in 1 until NUM_IMUS) oriRelW[j] *= relScale
					}
					for (j in 1..6) {
						if (oriRelW[j] <= 0.0) continue
						if (strapAllGreen && j <= 4 && !sidewaysGazeActive && agreeDeg[j] < 30.0 && agreeDeg[0] < 30.0) {
							val pairStrong = min(svfStrongConf[j], svfStrongConf[0])
							if (pairStrong > 0.0) {
								oriRelW[j] *= (1.0 - 0.70 * pairStrong)
							}
						} else {
							val qDriftPair = ((max(abs(svfYawDeg[j]), abs(svfYawDeg[0])) - 14.5) / 6.0).coerceIn(0.0, 1.0)
							val pairStrong = min(svfStrongConf[j], svfStrongConf[0]) * qDriftPair
							if (pairStrong > 0.0) {
								oriRelW[j] *= (1.0 - 0.65 * pairStrong)
							}
						}
					}
				}
			}
		}

		private fun solveCircularFactorGraphIrls(
			activeSlotMask: Int,
			zeroPriorW: DoubleArray,
			svfChActive: Boolean,
			svfChW: Double,
			svfYawDeg: DoubleArray,
			svfValid: BooleanArray,
			nEdges: Int,
			svfEdgeW: DoubleArray,
			svfEdgeDeg: DoubleArray,
			oriRoomW: DoubleArray,
			oriRoomTarget: DoubleArray,
			oriAgrees: BooleanArray,
			oriRelW: DoubleArray,
			oriRelTarget: DoubleArray,
			dropWaist: Boolean,
			outTheta: DoubleArray,
		) {
			// Solve Unified 9-Variable Circular Factor Graph on S^1 (6 Cauchy-IRLS Gauss-Newton steps)
			val hMat = DoubleArray(NUM_IMUS * NUM_IMUS)
			val lMat = DoubleArray(NUM_IMUS * NUM_IMUS)
			val rhsVec = DoubleArray(NUM_IMUS)
			val dxVec = DoubleArray(NUM_IMUS)

			for (it in 0 until 6) {
				hMat.fill(0.0)
				rhsVec.fill(0.0)

				// Weak gauge & dropped-slot constraints
				for (k in 0 until NUM_IMUS) {
					if (!isSlotBitActive(activeSlotMask, k)) {
						hMat[k * NUM_IMUS + k] = 1.0
					} else {
						val wz = zeroPriorW[k]
						val rz = wrapDeg(outTheta[k])
						hMat[k * NUM_IMUS + k] += wz
						rhsVec[k] -= wz * rz
					}
				}

				// 1. SVF4 dual-band CHEST(2) -> HMD anchor factor
				if (svfChActive) {
					val r = wrapDeg(outTheta[IkDefaults.IMU_CHEST] - svfYawDeg[IkDefaults.IMU_CHEST])
					val w = svfChW / (1.0 + (r / 8.0) * (r / 8.0))
					hMat[IkDefaults.IMU_CHEST * NUM_IMUS + IkDefaults.IMU_CHEST] += w
					rhsVec[IkDefaults.IMU_CHEST] -= w * r
				}

				// 2. SVF4 kinematic edges connecting anchored components (including simultaneous E8 HIP<->CHEST)
				for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
					val e = ed.index
					if (e >= nEdges || svfEdgeW[e] <= 0.0) continue
					val p = ed.parent
					val c = ed.child
					if (!isSlotBitActive(activeSlotMask, p) || !isSlotBitActive(activeSlotMask, c) || !svfValid[p] || !svfValid[c]) continue
					val r = wrapDeg(outTheta[c] - outTheta[p] - svfEdgeDeg[e])
					val w = svfEdgeW[e] / (1.0 + (r / 6.0) * (r / 6.0))
					hMat[c * NUM_IMUS + c] += w
					hMat[p * NUM_IMUS + p] += w
					hMat[p * NUM_IMUS + c] -= w
					hMat[c * NUM_IMUS + p] -= w
					rhsVec[c] -= w * r
					rhsVec[p] += w * r
				}

				// 3. Safety-gated TinyOri unary room factors (wider Cauchy window on corroborated CHEST/arms for linear blending)
				for (k in 0 until NUM_IMUS) {
					val baseW = oriRoomW[k]
					if (baseW <= 0.0 || !isSlotBitActive(activeSlotMask, k)) continue
					val r = wrapDeg(outTheta[k] - oriRoomTarget[k])
					val oriScale = if ((k == IkDefaults.IMU_CHEST || k >= 7) && oriAgrees[k]) 16.0 else 8.0
					val w = baseW / (1.0 + (r / oriScale) * (r / oriScale))
					hMat[k * NUM_IMUS + k] += w
					rhsVec[k] -= w * r
				}

				// 4. Safety-gated TinyOri relative-to-HIP factors
				for (j in 1 until NUM_IMUS) {
					val baseW = oriRelW[j]
					if (baseW <= 0.0 || !isSlotBitActive(activeSlotMask, j) || !isSlotBitActive(activeSlotMask, 0)) continue
					val r = wrapDeg(outTheta[j] - outTheta[0] - oriRelTarget[j])
					val w = baseW / (1.0 + (r / 6.0) * (r / 6.0))
					hMat[j * NUM_IMUS + j] += w
					hMat[0] += w
					hMat[0 * NUM_IMUS + j] -= w
					hMat[j * NUM_IMUS + 0] -= w
					rhsVec[j] -= w * r
					rhsVec[0] += w * r
				}

				if (!IkMath.solveSpdCholeskyInPlace(NUM_IMUS, hMat, rhsVec, dxVec, lMat, regEps = 1e-9)) break
				var maxStep = 0.0
				for (k in 0 until NUM_IMUS) {
					if (isSlotBitActive(activeSlotMask, k)) {
						val d = dxVec[k].coerceIn(-20.0, 20.0)
						outTheta[k] = wrapDeg(outTheta[k] + d)
						maxStep = max(maxStep, abs(d))
					}
				}
				if (maxStep < 1e-4) break
			}

			if (dropWaist) {
				outTheta[IkDefaults.IMU_WAIST] = outTheta[IkDefaults.IMU_HIP]
			}
		}

		private fun applyPostGraphSafetyEnvelope(
			fusObs: DoubleArray,
			svfYawDeg: DoubleArray,
			svfValid: BooleanArray,
			svfEdgeValid: BooleanArray,
			nodeEdgeInfo: DoubleArray,
			nodeTestInfo: DoubleArray,
			svfStrongConf: DoubleArray,
			oriYawDeg: DoubleArray,
			oriZeroFirmDeg: DoubleArray,
			oriZeroFirmMask: BooleanArray,
			oriSigmaDeg: DoubleArray,
			oriMedianZeroFirmDeg: Double,
			oriFinite: BooleanArray,
			oriAgrees: BooleanArray,
			sameSign: BooleanArray,
			agreeDeg: DoubleArray,
			vetoed: BooleanArray,
			edgeOpp: BooleanArray,
			isPostSitRescue: BooleanArray,
			appliedYawDeg: DoubleArray?,
			roomUncorr: Boolean,
			quietStanding: Boolean,
			svfBandOk: Boolean,
			svfStrongCorroborated: Boolean,
			svfRoomMed: Double,
			timeSinceUprightS: Double,
			sidewaysGazeActive: Boolean,
			strapAllGreen: Boolean,
			dropWaist: Boolean,
			dropLeftArm: Boolean,
			dropRightArm: Boolean,
			outFusSafe: DoubleArray,
			outMaskSafe: BooleanArray,
		) {
			// Post-graph C1-continuous safety & deadband envelope (HOLD appliedYawDeg instead of bleeding to 0.0!)
			for (k in 0 until NUM_IMUS) {
				if (dropWaist && k == IkDefaults.IMU_WAIST) continue
				if (dropLeftArm && k == IkDefaults.IMU_L_UA) continue
				if (dropRightArm && k == IkDefaults.IMU_R_UA) continue

				val rawHoldVal = if (appliedYawDeg != null && k < appliedYawDeg.size) appliedYawDeg[k] else 0.0
				val holdYaw = if (rawHoldVal.isFinite()) rawHoldVal else 0.0
				val directSvfOppose = (svfEdgeValid[k] && agreeDeg[k] > 8.0) ||
					(k == IkDefaults.IMU_CHEST && svfValid[k] && svfBandOk && nodeEdgeInfo[k] >= 60.0 && agreeDeg[k] > 8.0) ||
					edgeOpp[k]
				val chestZfOppose = k == IkDefaults.IMU_CHEST &&
					svfValid[k] &&
					svfBandOk &&
					nodeEdgeInfo[k] >= 60.0 &&
					abs(wrapDeg(svfYawDeg[k] - oriZeroFirmDeg[k])) > 8.0
				val oriFallbackSafe = computeOriFallbackSafe(
					k = k,
					holdYaw = holdYaw,
					roomUncorr = roomUncorr,
					quietStanding = quietStanding,
					vetoedK = vetoed[k],
					directSvfOppose = directSvfOppose,
					chestZfOppose = chestZfOppose,
					sidewaysGazeActive = sidewaysGazeActive,
					svfStrongCorroborated = svfStrongCorroborated,
					svfRoomMed = svfRoomMed,
					oriYawK = oriYawDeg[k],
					oriZeroFirmK = oriZeroFirmDeg[k],
					oriZeroFirmMaskK = oriZeroFirmMask[k],
					oriMedianZeroFirmDeg = oriMedianZeroFirmDeg,
					oriFiniteK = oriFinite[k],
					svfValidK = svfValid[k],
					svfBandOk = svfBandOk,
					nodeEdgeInfoK = nodeEdgeInfo[k],
					svfYawK = svfYawDeg[k],
				)

				if (svfEdgeValid[k]) {
					val eInfo = nodeEdgeInfo[k]
					val effInfo = if (k == 0 || k == 2) eInfo * 1.45 else eInfo
					val baseSvfConf = ((effInfo - MIN_EDGE_INFO) / 101.25).coerceIn(0.0, 1.0)
					// Open-chain upper arms cube the [180..281.25] ramp: zero deadzone, full 1.0 by 281.25, muted 180..230 gesture noise.
					val svfConf = if (k <= 6) baseSvfConf else baseSvfConf * baseSvfConf * baseSvfConf
					val strongK = svfStrongConf[k]
					var cand = fusObs[k]
					if (agreeDeg[k] > 8.0 && sameSign[k] && abs(cand) > abs(svfYawDeg[k])) {
						cand = svfYawDeg[k]
					}
					val pullingTowardZero = abs(holdYaw) > 3.0 && (abs(cand) < abs(holdYaw) || cand * holdYaw <= 0.0)
					val strapOkK = strapAllGreen || k == IkDefaults.IMU_CHEST
					val rampConf = if (strapOkK && k <= 4 && !sidewaysGazeActive && !pullingTowardZero && strongK >= 0.45 && nodeTestInfo[k] >= 600.0) {
						((strongK - 0.45) / 0.55).coerceIn(0.0, 1.0)
					} else {
						0.0
					}
					val svfClearedZero = strongK >= 0.35 &&
						(abs(svfYawDeg[k]) <= 2.5 || (holdYaw * svfYawDeg[k] <= 0.0 && abs(svfYawDeg[k]) <= 3.2))
					val oriNearZeroK = abs(oriYawDeg[k]) <= 2.5 && (!oriZeroFirmMask[k] || abs(oriZeroFirmDeg[k]) <= 2.5)
					val oriWeakSameSignK = sameSign[k] &&
						abs(oriYawDeg[k]) <= abs(svfYawDeg[k]) + 2.0 &&
						(!oriZeroFirmMask[k] || svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0 || abs(oriZeroFirmDeg[k]) <= 2.5)
					val svfSafeK = if (oriAgrees[k]) {
						rampOrHold(cand, holdYaw, svfClearedZero, rampConf)
					} else if (isPostSitRescue[k] && svfConf >= 0.99) {
						cand
					} else if (svfConf >= 0.99 && abs(svfYawDeg[k]) >= 18.0 && (oriSigmaDeg[k] > 12.0 || abs(oriYawDeg[k]) > 12.0)) {
						svfYawDeg[k]
					} else if (k <= 6 && strongK >= 0.50 && nodeTestInfo[k] >= 1500.0 && timeSinceUprightS > POST_SIT_RESCUE_WINDOW_S && abs(svfYawDeg[k]) >= 10.0 && oriNearZeroK) {
						rampOrHold(cand, holdYaw, svfClearedZero, rampConf)
					} else if (k == IkDefaults.IMU_CHEST && !sidewaysGazeActive && !pullingTowardZero && strongK >= 0.60 && nodeTestInfo[k] >= 650.0 && timeSinceUprightS > POST_SIT_RESCUE_WINDOW_S && abs(svfYawDeg[k]) >= 5.5 && agreeDeg[k] < 30.0 && (oriNearZeroK || oriWeakSameSignK)) {
						rampOrHold(cand, holdYaw, svfClearedZero, rampConf)
					} else if (sameSign[k] && min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 3.0) {
						val baseMin = ((min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) - 3.0) / 1.0).coerceIn(0.0, 1.0)
						val ramped = softRampBlendDeg(cand, rampConf)
						val holdFloor = 0.35
						if (abs(ramped) < holdFloor && !svfClearedZero) {
							holdYaw
						} else {
							holdYaw + baseMin * (ramped - holdYaw)
						}
					} else if (oriZeroFirmMask[k] && (svfYawDeg[k] * oriZeroFirmDeg[k] > 0.0) && abs(svfYawDeg[k]) >= 3.2) {
						val cappedYawDeg = if (abs(oriZeroFirmDeg[k]) > abs(svfYawDeg[k])) svfYawDeg[k] else oriZeroFirmDeg[k]
						val targetYaw = if (strapOkK && k <= 4 && !sidewaysGazeActive && !pullingTowardZero && agreeDeg[k] < 30.0 && strongK >= 0.45) {
							cappedYawDeg + strongK * (cand - cappedYawDeg)
						} else {
							cappedYawDeg
						}
						val r = rampOrHold(targetYaw, holdYaw, svfClearedZero, rampConf)
						if (abs(holdYaw) > 0.25 && !svfClearedZero && (holdYaw * svfYawDeg[k] > 0.0) && abs(svfYawDeg[k]) >= abs(holdYaw) && abs(r) < abs(holdYaw)) {
							holdYaw
						} else {
							r
						}
					} else {
						if (svfClearedZero) 0.0 else holdYaw
					}
					outFusSafe[k] = (1.0 - svfConf) * oriFallbackSafe + svfConf * svfSafeK
				} else {
					outFusSafe[k] = oriFallbackSafe
				}
			}

			if (dropWaist) {
				fusObs[IkDefaults.IMU_WAIST] = fusObs[IkDefaults.IMU_HIP]
				outFusSafe[IkDefaults.IMU_WAIST] = outFusSafe[IkDefaults.IMU_HIP]
			}
			for (k in 0 until NUM_IMUS) {
				if (!fusObs[k].isFinite()) fusObs[k] = 0.0
				if (!outFusSafe[k].isFinite()) {
					val raw = if (appliedYawDeg != null && k < appliedYawDeg.size) appliedYawDeg[k] else 0.0
					outFusSafe[k] = if (raw.isFinite()) raw else 0.0
				}
				outMaskSafe[k] = abs(outFusSafe[k]) > 0.25
			}
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var pausedForCalibration: Boolean = false

	@Volatile
	var pausedForTracking: Boolean = false
		private set

	@Volatile
	var seatedDriftEnabled: Boolean = true

	@Volatile
	var hmdStabilizing: Boolean = false
		private set

	val seatedLyingDrift: SeatedLyingDriftEstimator = SeatedLyingDriftEstimator(staggerBlocks = true)

	// Strictly ordered locks: inferScratchLock -> ringLock -> applyStateLock
	private val inferScratchLock = Any()
	private val ringLock = Any()
	private val applyStateLock = Any()

	// Non-feedback applied yaw state (degrees & radians):
	// `appliedYawDeg[k] = wrapDeg(onlineAppliedYawDeg[k] + bgDeltaDeg[k])` keeps causal MHE/seated
	// trajectory cleanly decoupled from BackgroundReferenceEstimator fusion (zero double-counting / fighting).
	private val onlineAppliedYawDeg = DoubleArray(NUM_IMUS)
	private val bgDeltaDeg = DoubleArray(NUM_IMUS)
	private val bgDeltaTargetDeg = DoubleArray(NUM_IMUS)
	private val bgAnchored = BooleanArray(NUM_IMUS)
	private val armCtrlAnchored = BooleanArray(2)
	private val appliedYawDeg = DoubleArray(NUM_IMUS)
	private val appliedYawRad = FloatArray(NUM_IMUS)
	private val combinedTargetYawDeg = DoubleArray(NUM_IMUS)
	private val targetSafeDeg = DoubleArray(NUM_IMUS)
	private val lastOriObsDeg = DoubleArray(NUM_IMUS)
	private val lastSvfObsDeg = DoubleArray(NUM_IMUS)

	// Background Reference Estimator live fusion scratch (0 B/tick, pose-thread owned)
	@Volatile
	var currentRc: Int = 0
		private set

	@Volatile
	private var liveUprightNow: Boolean = false

	@Volatile
	private var bgFusionActive: Boolean = false
	private var lastBgBodyAllowed: Boolean = false
	private var lastBgArmCtrlMask: Int = 0
	private var liveSidewaysGazeHoldS: Double = 0.0
	private var bgSidewaysGazeHoldS: Double = 0.0
	private var lastHmdYawDeg: Double = Double.NaN
	private var lastChRawYawDeg: Double = Double.NaN
	private val lastOnlineStepDeg = DoubleArray(NUM_IMUS)
	private var hasBgTarget: Boolean = false
	private var lastBgSolvedSeq: Long = -1L
	private var bgFuseAccumDtS: Double = 0.0
	private val bgLsMasked = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgLbgProp = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgMatA = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgMatB = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgMatC = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgFuseMat = DoubleArray(NUM_IMUS * NUM_IMUS)
	private val bgVecQDiag = DoubleArray(NUM_IMUS)
	private val bgVecRhs = DoubleArray(NUM_IMUS)
	private val bgVecSol = DoubleArray(NUM_IMUS)
	private val bgVecRes = DoubleArray(NUM_IMUS)
	private val bgLiveDiag = DoubleArray(NUM_IMUS)
	private val bgOnlineSnap = DoubleArray(NUM_IMUS)
	private val wsOtMe9 = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	private val bgEffMe9 = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	private val bgWStrap9 = DoubleArray(NUM_IMUS)
	private val bgYcSnap7 = DoubleArray(7)
	private var armTgtTpubL: Double = Double.NaN
	private var armTgtTpubR: Double = Double.NaN
	private var armTgtVar0L: Double = Double.NaN
	private var armTgtVar0R: Double = Double.NaN

	// Event C online-mounting yaw-comp offset (rad, slots 0..6; guarded by ringLock, 0 B/tick)
	private val omYcRad7 = DoubleArray(7)
	private val wsOmYcRad7 = DoubleArray(7)

	@Volatile
	private var hasOmYc: Boolean = false

	// Standing HMD height tracker (auto-calibrated from upright active-HMD frames)
	@Volatile
	private var yStandM: Double = 1.60
	private var yStandSamples: Int = 0
	private var lastStandTickNs: Long = 0L
	private var hasHmdStandAnchor: Boolean = false
	private val hmdStandAnchorPos = FloatArray(3)
	private val hmdStandAnchorQ = FloatArray(4) { if (it == 3) 1f else 0f }
	private var hmdMoveClockS: Double = 0.0
	private var lastHmdMoveClockS: Double = -1e9
	private var yStepDwellS: Double = 0.0
	private var yStepSumY: Double = 0.0
	private var yStepCount: Int = 0
	private var yStepDistinctMoves: Int = 0

	@Volatile
	private var lastHmdOffHead: Boolean = false

	// Per-tracker recent SVF4 disagreement memory (blocks quiet-stand duck-foot oscillation for 90 s)
	private val lastSvfVetoClockS = DoubleArray(NUM_IMUS) { -1e9 }
	private val recentSvfVetoBuf = BooleanArray(NUM_IMUS)
	private val edgeLocalOpposeBuf = BooleanArray(NUM_IMUS)

	// Post-sit stand-up transition state for fast upright recovery and bounded 1.5 deg/s per-tracker burst slew
	private var nonUprightAccumS: Double = 0.0
	private var lastNonUpDurS: Double = 0.0
	private var hadNonUprightStretch: Boolean = false
	private var standSeenClockS: Double = Double.NaN

	private class ControlTarget(
		val targetSafeDeg: DoubleArray,
		val postSitBurst: BooleanArray,
	)

	private class CouplingState(
		val svfObsDeg: DoubleArray = DoubleArray(NUM_IMUS),
		val svfNodeInfo: DoubleArray = DoubleArray(NUM_IMUS),
		val svfTestNodeInfo: DoubleArray = DoubleArray(NUM_IMUS),
		var svfChInfo: Double = 0.0,
		var svfBandOk: Boolean = false,
		var calLocked: Boolean = false,
		var pausedPosture: Boolean = false,
		var sidewaysGaze: Boolean = false,
	)

	private val zeroBurstFlags = BooleanArray(NUM_IMUS)

	@Volatile
	private var liveControl: ControlTarget = ControlTarget(DoubleArray(NUM_IMUS), zeroBurstFlags)

	private val couplingSlots = arrayOf(CouplingState(), CouplingState())
	private var couplingWriteIdx = 0

	@Volatile
	private var liveCoupling: CouplingState = couplingSlots[0]

	// 5 Hz rolling ring buffer (synchronized by ringLock, touched only at 5 Hz!)
	private val ringQ5 = FloatArray(RING_5HZ_CAP * NUM_IMUS * 4)
	private val ringV5 = FloatArray(RING_5HZ_CAP * 3 * 7)
	private var ring5Write = 0
	private var ring5Count = 0

	@Volatile
	private var ring5Gen = 0
	private var monotonic5HzTicks: Long = 0L

	// 25 Hz SVF4 rolling ring buffer (30 s) for online SVF4 yaw alignment & baseline lock
	private val ringAf = DoubleArray(RING_25HZ_CAP * NUM_IMUS * 3)
	private val ringKf = DoubleArray(RING_25HZ_CAP * NUM_IMUS * 9)
	private val ringFwd25 = DoubleArray(RING_25HZ_CAP * 4) // L_THIGH & R_THIGH horizontal forward (fx, fz) at 25 Hz
	private val ringAhf = DoubleArray(RING_25HZ_CAP * 3)
	private val ringAComCh = DoubleArray(RING_25HZ_CAP * 3)
	private val ringKComCh = DoubleArray(RING_25HZ_CAP * 9)
	private val ringAhCom = DoubleArray(RING_25HZ_CAP * 3)
	private val ringUp = BooleanArray(RING_25HZ_CAP)
	private val ringWh = DoubleArray(RING_25HZ_CAP)
	private val ringComOk = BooleanArray(RING_25HZ_CAP)
	private val ring25SlotMask = IntArray(RING_25HZ_CAP) { 0x3FF }
	private var ring25Write = 0
	private var ring25Count = 0

	@Volatile
	private var ring25ReadyForHold: Boolean = false

	// Post-reset baseline lock `b0` (per-edge late acquisition + early 45 s refinement; 0..7 + 8 direct HIP->CHEST)
	private val totalEdges = IkDefaults.TOTAL_EDGE_SLOTS
	private val calEdgeYaw = DoubleArray(totalEdges)
	private val calEdgeInfo = DoubleArray(totalEdges)
	private val calEdgeLocked = BooleanArray(totalEdges)
	private var calChYaw = 0.0
	private var calChInfo = 0.0
	private var calChLocked = false
	private var calAcRms = 0.0
	private var calLocked = false
	private var calN25Locked = 0

	@Volatile
	private var calLockedByMountOnly: Boolean = false

	@Volatile
	private var calibratedMountingMode: Boolean = false

	@Volatile
	private var elapsedSinceResetS = 0.0

	@Volatile
	var hasWaist: Boolean = true
		private set

	@Volatile
	var hasLeftArm: Boolean = true
		private set

	@Volatile
	var hasRightArm: Boolean = true
		private set

	/** 9-bit mask of canonical IMU slots 0..8 currently occupied by external 6-DoF optical trackers. */
	@Volatile
	var optical6DofMask: Int = 0
		private set

	// Timing & worker lifecycle
	private var last5HzNs: Long = 0L
	private var last25HzNs: Long = 0L
	private var lastMheNs: Long = 0L

	@Volatile
	private var lastWorkerInferMs: Double = 0.0

	@Volatile
	private var lastUprightFrac: Double = 0.0

	@Volatile
	private var lastSvfBandOk: Boolean = false

	@Volatile
	private var recentPostureHold: Boolean = false

	@Volatile
	private var liveSidewaysGazeActive: Boolean = false

	@Volatile
	private var bgSidewaysGazeActive: Boolean = false
	private val workerRunning = AtomicBoolean(false)
	private var workerThread: Thread? = null

	// Stationary & 0.0ms skip state + pre-allocated worker scratch (zero 660KB cycle allocs!)
	private var motionSinceLastInfer: Boolean = true

	@Volatile
	private var hasEvaluatedSinceReset: Boolean = false
	private var hasPrev5HzMotionSample: Boolean = false
	private val prev5HzQ = FloatArray(NUM_IMUS * 4)
	private val prev5HzHmdPos = FloatArray(3)
	private val wsQ = FloatArray(RING_5HZ_CAP * NUM_IMUS * 4)
	private val wsV = FloatArray(RING_5HZ_CAP * 21)
	private val wsAf = DoubleArray(RING_25HZ_CAP * 27)
	private val wsKf = DoubleArray(RING_25HZ_CAP * 81)
	private val wsFwd25 = DoubleArray(RING_25HZ_CAP * 4)
	private val wsPFwdX = DoubleArray(RING_25HZ_CAP)
	private val wsPFwdZ = DoubleArray(RING_25HZ_CAP)
	private val wsAhf = DoubleArray(RING_25HZ_CAP * 3)
	private val wsAComCh = DoubleArray(RING_25HZ_CAP * 3)
	private val wsKComCh = DoubleArray(RING_25HZ_CAP * 9)
	private val wsAhCom = DoubleArray(RING_25HZ_CAP * 3)
	private val wsUp = BooleanArray(RING_25HZ_CAP)
	private val wsWh = DoubleArray(RING_25HZ_CAP)
	private val wsComOk = BooleanArray(RING_25HZ_CAP)
	private val wsSlotMask = IntArray(RING_25HZ_CAP) { 0x3FF }
	private val wsMb = BooleanArray(RING_25HZ_CAP)
	private val wsAcXz2 = DoubleArray(RING_25HZ_CAP)
	private val wsApX = DoubleArray(RING_25HZ_CAP)
	private val wsApY = DoubleArray(RING_25HZ_CAP)
	private val wsApZ = DoubleArray(RING_25HZ_CAP)
	private val wsAcX = DoubleArray(RING_25HZ_CAP)
	private val wsAcY = DoubleArray(RING_25HZ_CAP)
	private val wsAcZ = DoubleArray(RING_25HZ_CAP)
	private val wsActIdx = IntArray(RING_25HZ_CAP)
	private val wsHubW = DoubleArray(RING_25HZ_CAP)
	private val wsHubOut2 = DoubleArray(2)
	private val wsEdgesU6 = Array(totalEdges) { DoubleArray(6) }
	private val wsUCh3 = DoubleArray(3)
	private val wsCurApplied = DoubleArray(NUM_IMUS)
	private val wsCalEdgeYaw = DoubleArray(totalEdges)
	private val wsCalEdgeInfo = DoubleArray(totalEdges)
	private val wsCalEdgeLocked = BooleanArray(totalEdges)
	private val wsLastSvfVetoClockS = DoubleArray(NUM_IMUS) { -1e9 }

	// Pre-allocated worker scratch owned strictly under inferScratchLock (eliminates per-cycle allocs)
	private val wsImuDropMask = BooleanArray(NUM_IMUS)
	private var wsGenStart: Int = 0
	private val wsAbortCheck: () -> Boolean = {
		ring5Gen != wsGenStart || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing
	}
	private var wsBurstUseMb: Boolean = false
	private val wsRawDE = DoubleArray(totalEdges)
	private val wsRawInfE = DoubleArray(totalEdges)
	private val wsRawRE = DoubleArray(totalEdges)

	// Cached Y-axis yaw quaternions to avoid 18x sin/cos per 200Hz tick
	private val cachedYawRad = FloatArray(NUM_IMUS)
	private val cachedYawQuatW = FloatArray(NUM_IMUS) { 1f }
	private val cachedYawQuatY = FloatArray(NUM_IMUS)
	private val downstreamYawW7 = FloatArray(7) { 1f }
	private val downstreamYawY7 = FloatArray(7)

	// Pre-allocated scratch arrays for zero-allocation SeatedLyingDriftEstimator stepping
	private val sdRawQx = DoubleArray(NUM_IMUS)
	private val sdRawQy = DoubleArray(NUM_IMUS)
	private val sdRawQz = DoubleArray(NUM_IMUS)
	private val sdRawQw = DoubleArray(NUM_IMUS)
	private val sdAccNorm = DoubleArray(NUM_IMUS)
	private val sdFresh = BooleanArray(NUM_IMUS)
	private val sdAdjYawDeg = DoubleArray(NUM_IMUS)
	private val sdAdjUpY = DoubleArray(NUM_IMUS)
	private val sdCurApplied = DoubleArray(NUM_IMUS)
	private val sdDeltaAppliedDeg = DoubleArray(NUM_IMUS)
	private val sdRAdjTmp = DoubleArray(9)
	private var lastSeatedTickNs: Long = 0L
	private var bodyNonUprightAccumS: Double = 0.0

	@Volatile
	private var wasInSeatedMode: Boolean = false
	private var pendingSeatedSyncDeg: Double = 0.0

	@Volatile
	var lastSnapshot: HeadingSnapshot = buildSnapshot()
		private set

	fun isApplyingLive(): Boolean = enabled && !pausedForCalibration && net != null

	private inline fun liveTracker(t: Tracker?): Tracker? = IkDefaults.liveTracker(t)

	/**
	 * True when minimum 6 live core trackers (`CHEST`, `HIP`/`WAIST`, `L/R_THIGH`, `L/R_SHIN`)
	 * with at least one physical IMU plus a live 6-DoF `HEAD` tracker are connected. Optional
	 * `WAIST` & `L/R_UPPER_ARM` are supported seamlessly.
	 */
	fun hasRequiredTrackers(skeleton: HumanSkeleton): Boolean {
		val head = liveTracker(skeleton.headTracker) ?: return false
		if (!head.hasPosition || !head.hasRotation) return false
		val pelvis = liveTracker(skeleton.hipTracker) ?: liveTracker(skeleton.waistTracker) ?: return false
		val chest = liveTracker(skeleton.chestTracker) ?: liveTracker(skeleton.upperChestTracker) ?: return false
		val lTh = liveTracker(skeleton.leftUpperLegTracker) ?: return false
		val rTh = liveTracker(skeleton.rightUpperLegTracker) ?: return false
		val lSh = liveTracker(skeleton.leftLowerLegTracker) ?: return false
		val rSh = liveTracker(skeleton.rightLowerLegTracker) ?: return false
		if (!pelvis.hasRotation ||
			!chest.hasRotation ||
			!lTh.hasRotation ||
			!rTh.hasRotation ||
			!lSh.hasRotation ||
			!rSh.hasRotation
		) {
			return false
		}
		val allCoreOptical = IkDefaults.isExternal6DofOptical(pelvis) &&
			IkDefaults.isExternal6DofOptical(chest) &&
			IkDefaults.isExternal6DofOptical(lTh) &&
			IkDefaults.isExternal6DofOptical(rTh) &&
			IkDefaults.isExternal6DofOptical(lSh) &&
			IkDefaults.isExternal6DofOptical(rSh)
		return !allCoreOptical
	}

	fun isOperational(skeleton: HumanSkeleton): Boolean = isApplyingLive() && hasRequiredTrackers(skeleton)

	internal fun setActiveTopologyForTest(waist: Boolean, leftArm: Boolean, rightArm: Boolean) {
		synchronized(ringLock) {
			hasWaist = waist
			hasLeftArm = leftArm
			hasRightArm = rightArm
			if (!leftArm || !rightArm) {
				var targetCleared = false
				if (!leftArm && (targetSafeDeg[IkDefaults.IMU_L_UA] != 0.0 || liveControl.targetSafeDeg[IkDefaults.IMU_L_UA] != 0.0)) {
					targetSafeDeg[IkDefaults.IMU_L_UA] = 0.0
					targetCleared = true
				}
				if (!rightArm && (targetSafeDeg[IkDefaults.IMU_R_UA] != 0.0 || liveControl.targetSafeDeg[IkDefaults.IMU_R_UA] != 0.0)) {
					targetSafeDeg[IkDefaults.IMU_R_UA] = 0.0
					targetCleared = true
				}
				if (targetCleared) {
					publishControlLocked()
				}
				synchronized(applyStateLock) {
					if (!leftArm) {
						armCtrlAnchored[0] = false
						onlineAppliedYawDeg[IkDefaults.IMU_L_UA] = 0.0
						lastOnlineStepDeg[IkDefaults.IMU_L_UA] = 0.0
						bgDeltaDeg[IkDefaults.IMU_L_UA] = 0.0
						bgDeltaTargetDeg[IkDefaults.IMU_L_UA] = 0.0
						bgAnchored[IkDefaults.IMU_L_UA] = false
						clearArmPersistLocked(clearL = true, clearR = false)
					}
					if (!rightArm) {
						armCtrlAnchored[1] = false
						onlineAppliedYawDeg[IkDefaults.IMU_R_UA] = 0.0
						lastOnlineStepDeg[IkDefaults.IMU_R_UA] = 0.0
						bgDeltaDeg[IkDefaults.IMU_R_UA] = 0.0
						bgDeltaTargetDeg[IkDefaults.IMU_R_UA] = 0.0
						bgAnchored[IkDefaults.IMU_R_UA] = false
						clearArmPersistLocked(clearL = false, clearR = true)
					}
					recomputeCombinedAppliedLocked()
				}
			}
		}
		trackerPositionEstimator.setActiveTopology(waist, leftArm, rightArm)
	}

	fun getAppliedYawRad(imuIdx: Int): Float = if (isApplyingLive() && imuIdx in 0 until NUM_IMUS) {
		synchronized(applyStateLock) { appliedYawRad[imuIdx] }
	} else {
		0f
	}

	fun getAppliedYawDeg(slot: Int): Double = if (isApplyingLive() && slot in 0 until NUM_IMUS) {
		synchronized(applyStateLock) { appliedYawDeg[slot] }
	} else {
		0.0
	}

	/** Returns pure pre-background causal online applied yaw (excluding BackgroundReferenceEstimator delta, deg). */
	fun getOnlineAppliedYawDeg(slot: Int): Double = if (isApplyingLive() && slot in 0 until NUM_IMUS) {
		synchronized(applyStateLock) { onlineAppliedYawDeg[slot] }
	} else {
		0.0
	}

	fun getSvfObsDeg(slot: Int): Double = if (enabled && !pausedForCalibration && slot in 0 until NUM_IMUS) liveCoupling.svfObsDeg[slot] else 0.0

	fun getSvfNodeInfo(slot: Int): Double = if (enabled && !pausedForCalibration && slot in 0 until NUM_IMUS) liveCoupling.svfNodeInfo[slot] else 0.0

	fun isSvfBandOk(): Boolean = enabled && !pausedForCalibration && liveCoupling.svfBandOk

	fun isCalLocked(): Boolean = enabled && !pausedForCalibration && liveCoupling.calLocked

	fun isPausedPosture(): Boolean = !enabled || pausedForCalibration || pausedForTracking || recentPostureHold || liveCoupling.pausedPosture

	fun isSidewaysGaze(): Boolean = enabled && !pausedForCalibration && liveCoupling.sidewaysGaze

	internal fun isHmdOffHeadLatest(): Boolean = lastHmdOffHead

	fun getAppliedYawDegCopy(): DoubleArray = synchronized(applyStateLock) { appliedYawDeg.copyOf() }

	fun getSeatedDriftTelemetry(): SeatedLyingDriftEstimator.SeatedDriftTelemetry = seatedLyingDrift.getTelemetry()

	fun getLatestSeatedDriftTelemetry(): SeatedLyingDriftEstimator.SeatedDriftTelemetry = seatedLyingDrift.latestTelemetry

	fun isCalibratedMountingMode(): Boolean = calibratedMountingMode

	fun hasOmYawComp(): Boolean = hasOmYc

	/**
	 * Sets Event C latched online-mounting yaw compensation (`rad`, slots `0..6`) so SVF4/CoM
	 * and BgRef heading fusion shift into the post-`omYawComp` residual frame without double-counting
	 * downstream `effYaw = appliedYaw + omYawComp`. Pass `null` to clear. Zero heap allocation.
	 */
	fun setOmYawCompRad7(yc7: DoubleArray?) {
		synchronized(ringLock) {
			if (yc7 == null) {
				omYcRad7.fill(0.0)
				hasOmYc = false
				return
			}
			var anyNz = false
			for (k in 0 until 7) {
				val v = if (k < yc7.size) yc7[k] else 0.0
				if (!v.isFinite() || abs(v) <= 1e-9) {
					omYcRad7[k] = 0.0
				} else {
					omYcRad7[k] = v
					anyNz = true
				}
			}
			hasOmYc = anyNz
		}
	}

	private fun clearArmPersistLocked(clearL: Boolean, clearR: Boolean) {
		if (clearL) {
			armTgtTpubL = Double.NaN
			armTgtVar0L = Double.NaN
		}
		if (clearR) {
			armTgtTpubR = Double.NaN
			armTgtVar0R = Double.NaN
		}
	}

	/**
	 * Keeps AutoHeading's post-reset cal-debias policy in lockstep with
	 * [BackgroundReferenceEstimator.setCalibratedMountingMode]: when true (SHARK calibrated
	 * mounting), body edges lock immediately at 0.0 rad instead of learning `[0..60 s]`
	 * `calEdgeYaw` from post-reset standing/walking stance, while arm edges `E6/E7` remain
	 * unlocked to prevent uncalibrated scapula bias. Idempotent no-op if unchanged.
	 */
	fun setCalibratedMountingMode(calibrated: Boolean) {
		if (calibratedMountingMode == calibrated) return
		synchronized(ringLock) {
			if (calibratedMountingMode == calibrated) return
			calibratedMountingMode = calibrated
			if (calibrated && enabled) {
				lockCalibratedBodyEdgesZeroLocked()
				publishCouplingLocked(
					null,
					null,
					lastSvfBandOk,
					calLocked,
					pausedForCalibration || recentPostureHold || lastUprightFrac < UPRIGHT_FRAC_MIN,
					liveCoupling.sidewaysGaze,
					preserveInfo = true,
				)
			}
		}
		lastSnapshot = buildSnapshot()
	}

	fun setSeatedDriftEnabledState(enable: Boolean) {
		seatedDriftEnabled = enable
		seatedLyingDrift.enabled = enabled && enable
		if (!enable) {
			wasInSeatedMode = false
			pendingSeatedSyncDeg = 0.0
		}
	}

	fun onHmdStabilizing(isStabilizing: Boolean) {
		val changed = (hmdStabilizing != isStabilizing)
		hmdStabilizing = isStabilizing
		if (changed) {
			lastMheNs = 0L
			if (isStabilizing) {
				last5HzNs = 0L
				last25HzNs = 0L
				liveUprightNow = false
				bgFusionActive = false
				liveSidewaysGazeActive = false
				liveSidewaysGazeHoldS = 0.0
				bgSidewaysGazeActive = false
				bgSidewaysGazeHoldS = 0.0
				lastHmdYawDeg = Double.NaN
				lastChRawYawDeg = Double.NaN
				synchronized(applyStateLock) {
					lastOnlineStepDeg.fill(0.0)
					clearArmPersistLocked(clearL = true, clearR = true)
				}
			}
		}
	}

	fun startWorker() {
		if (net == null) return
		if (!workerRunning.compareAndSet(false, true)) return
		val t = Thread({ workerLoop() }, "AutoHeading-Worker")
		t.isDaemon = true
		t.priority = Thread.MIN_PRIORITY
		workerThread = t
		t.start()
		LogManager.info("[AutoHeading] Background worker started (0.29 Hz, 3.5s cadence, THREAD_PRIORITY_IDLE)")
	}

	fun stopWorker() {
		workerRunning.set(false)
		workerThread?.interrupt()
		workerThread = null
	}

	private fun workerLoop() {
		var seenSchedGen = -1
		while (workerRunning.get()) {
			val curGen = IkThreadSchedulerHook.configGeneration.get()
			if (curGen != seenSchedGen) {
				seenSchedGen = curGen
				IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.AUTO_HEADING_WORKER)
			}
			try {
				Thread.sleep(WORKER_INTERVAL_MS)
			} catch (_: InterruptedException) {
				if (!workerRunning.get()) break
			}
			if (!workerRunning.get()) break
			if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) continue
			try {
				val paceNs = if (IkThreadSchedulerHook.lowImpactScheduling) WORKER_PACE_SLICE_NS else 0L
				runInferenceCycleOnce(paceSliceNs = paceNs, allowStationarySkip = true)
			} catch (e: Exception) {
				LogManager.warning("[AutoHeading] Worker cycle warning: ${e.message}")
			}
		}
	}

	private fun publishControlLocked(burst: BooleanArray = zeroBurstFlags) {
		liveControl = ControlTarget(targetSafeDeg.copyOf(), burst)
	}

	private fun publishCouplingLocked(
		svfInfo: DoubleArray?,
		svfTestInfo: DoubleArray?,
		svfBandOk: Boolean,
		calLockedVal: Boolean,
		pausedPostureVal: Boolean,
		sidewaysGazeVal: Boolean,
		preserveInfo: Boolean = false,
		svfChInfo: Double = 0.0,
	) {
		val prev = liveCoupling
		val dst = couplingSlots[couplingWriteIdx]
		couplingWriteIdx = couplingWriteIdx xor 1
		System.arraycopy(lastSvfObsDeg, 0, dst.svfObsDeg, 0, NUM_IMUS)
		when {
			svfInfo != null -> {
				System.arraycopy(svfInfo, 0, dst.svfNodeInfo, 0, NUM_IMUS)
				dst.svfChInfo = if (svfChInfo.isFinite()) svfChInfo else 0.0
			}

			preserveInfo -> {
				System.arraycopy(prev.svfNodeInfo, 0, dst.svfNodeInfo, 0, NUM_IMUS)
				dst.svfChInfo = prev.svfChInfo
			}

			else -> {
				dst.svfNodeInfo.fill(0.0)
				dst.svfChInfo = 0.0
			}
		}
		when {
			svfTestInfo != null -> System.arraycopy(svfTestInfo, 0, dst.svfTestNodeInfo, 0, NUM_IMUS)
			preserveInfo -> System.arraycopy(prev.svfTestNodeInfo, 0, dst.svfTestNodeInfo, 0, NUM_IMUS)
			else -> dst.svfTestNodeInfo.fill(0.0)
		}
		dst.svfBandOk = svfBandOk
		dst.calLocked = calLockedVal
		dst.pausedPosture = pausedPostureVal
		dst.sidewaysGaze = sidewaysGazeVal
		liveCoupling = dst
	}

	private fun resetYStepCandidate() {
		yStepDwellS = 0.0
		yStepSumY = 0.0
		yStepCount = 0
		yStepDistinctMoves = 0
	}

	private fun lockCalibratedBodyEdgesZeroLocked() {
		calEdgeYaw.fill(0.0)
		calEdgeInfo.fill(0.0)
		calEdgeLocked.fill(false)
		for (e in 0 until totalEdges) {
			// Never force-lock unexcited arm edges E6/E7 to 0.0:
			// doing so exposes raw uncalibrated scapula/protraction bias (~13-22 deg).
			if (e == 6 || e == 7) continue
			calEdgeInfo[e] = 1000.0
			calEdgeLocked[e] = true
		}
		calChYaw = 0.0
		calChInfo = 1000.0
		calChLocked = true
		calAcRms = 0.50
		calLocked = true
	}

	private fun clearAutoHeadingCoreLocked(applyCalibratedMode: Boolean = true) {
		omYcRad7.fill(0.0)
		hasOmYc = false
		ring5Write = 0
		ring5Count = 0
		ring5Gen++
		monotonic5HzTicks = 0L
		ring25Write = 0
		ring25Count = 0
		ring25ReadyForHold = false
		calLocked = false
		calEdgeLocked.fill(false)
		calChLocked = false
		calN25Locked = 0
		calLockedByMountOnly = false
		calEdgeYaw.fill(0.0)
		calEdgeInfo.fill(0.0)
		calChYaw = 0.0
		calChInfo = 0.0
		calAcRms = 0.0
		elapsedSinceResetS = 0.0
		targetSafeDeg.fill(0.0)
		synchronized(applyStateLock) {
			onlineAppliedYawDeg.fill(0.0)
			bgDeltaDeg.fill(0.0)
			bgDeltaTargetDeg.fill(0.0)
			bgAnchored.fill(false)
			armCtrlAnchored.fill(false)
			hasBgTarget = false
			bgFusionActive = false
			lastBgBodyAllowed = false
			lastBgArmCtrlMask = 0
			lastOnlineStepDeg.fill(0.0)
			lastBgSolvedSeq = -1L
			bgFuseAccumDtS = 0.0
			clearArmPersistLocked(clearL = true, clearR = true)
			appliedYawDeg.fill(0.0)
			appliedYawRad.fill(0f)
			combinedTargetYawDeg.fill(0.0)
		}
		lastOriObsDeg.fill(0.0)
		lastSvfObsDeg.fill(0.0)
		lastUprightFrac = 0.0
		lastSvfBandOk = false
		motionSinceLastInfer = true
		hasEvaluatedSinceReset = false
		hasPrev5HzMotionSample = false
		lastSvfVetoClockS.fill(-1e9)
		hasHmdStandAnchor = false
		lastHmdMoveClockS = -1e9
		lastHmdOffHead = false
		resetYStepCandidate()
		nonUprightAccumS = 0.0
		lastNonUpDurS = 0.0
		hadNonUprightStretch = false
		recentPostureHold = false
		liveUprightNow = false
		liveSidewaysGazeActive = false
		liveSidewaysGazeHoldS = 0.0
		bgSidewaysGazeActive = false
		bgSidewaysGazeHoldS = 0.0
		lastHmdYawDeg = Double.NaN
		lastChRawYawDeg = Double.NaN
		standSeenClockS = Double.NaN
		if (applyCalibratedMode && calibratedMountingMode) {
			lockCalibratedBodyEdgesZeroLocked()
		}
		publishControlLocked()
		publishCouplingLocked(null, null, false, calLocked, false, false)
	}

	private fun clearSeatedTickClocks() {
		last5HzNs = 0L
		last25HzNs = 0L
		lastMheNs = 0L
		lastStandTickNs = 0L
		lastSeatedTickNs = 0L
		bodyNonUprightAccumS = 0.0
		wasInSeatedMode = false
		pendingSeatedSyncDeg = 0.0
	}

	/**
	 * Full cold reset: clears AutoHeading state AND wipes learned seated 3D PCB RLS biases.
	 */
	fun onFullReset() {
		synchronized(ringLock) {
			currentRc++
			clearAutoHeadingCoreLocked()
		}
		seatedLyingDrift.onFullReset()
		clearSeatedTickClocks()
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Yaw reset: clears applied yaw and rolling buffers while preserving learned seated 3D PCB biases.
	 */
	fun onYawReset() {
		synchronized(ringLock) {
			currentRc++
			clearAutoHeadingCoreLocked()
		}
		seatedLyingDrift.onYawReset()
		clearSeatedTickClocks()
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Mounting reset:
	 * - When [yawResetIncluded] is true (ContinuousAutoMount, Proportions, First-Time Setup, or
	 *   legacy replay callers), hardware yawFix was also reset so AutoHeading clears applied yaw
	 *   and starts a fresh post-reset calibration window while preserving seated 3D PCB biases.
	 * - When [yawResetIncluded] is false (pure manual stock resetMounting / clearMounting, which
	 *   mutates mountRotFix via conjugation without resetting yawFix), preserves total appliedYawDeg
	 *   bumplessly at Frame 0 (folding bgDeltaDeg into onlineAppliedYawDeg), clears stale pre-mount
	 *   calEdgeYaw and locks body edges 0..5, 8 at 0.0 (keeping E6/E7 unlocked and
	 *   calLockedByMountOnly = true so un-reset yaw drift is never baked into calEdgeYaw),
	 *   preserves elapsedSinceResetS, and flushes rolling windows across the mount discontinuity.
	 */
	@JvmOverloads
	fun onMountingReset(yawResetIncluded: Boolean = true) {
		if (yawResetIncluded) {
			synchronized(ringLock) {
				currentRc++
				clearAutoHeadingCoreLocked()
			}
			seatedLyingDrift.onMountingReset()
			clearSeatedTickClocks()
			lastSnapshot = buildSnapshot()
			return
		}
		synchronized(ringLock) {
			currentRc++
			clearAutoHeadingForMountOnlyLocked()
		}
		seatedLyingDrift.onRecenterShift()
		last5HzNs = 0L
		last25HzNs = 0L
		lastMheNs = 0L
		lastSeatedTickNs = 0L
		bodyNonUprightAccumS = 0.0
		wasInSeatedMode = false
		pendingSeatedSyncDeg = 0.0
		lastSnapshot = buildSnapshot()
	}

	private fun clearAutoHeadingForMountOnlyLocked() {
		omYcRad7.fill(0.0)
		hasOmYc = false
		calLockedByMountOnly = true
		lockCalibratedBodyEdgesZeroLocked()
		ring5Write = 0
		ring5Count = 0
		ring5Gen++
		ring25Write = 0
		ring25Count = 0
		ring25ReadyForHold = false
		lastUprightFrac = 1.0
		hasPrev5HzMotionSample = false
		hasHmdStandAnchor = false
		lastHmdMoveClockS = -1e9
		resetYStepCandidate()
		recentPostureHold = false
		liveUprightNow = false
		liveSidewaysGazeActive = false
		liveSidewaysGazeHoldS = 0.0
		bgSidewaysGazeActive = false
		bgSidewaysGazeHoldS = 0.0
		lastHmdYawDeg = Double.NaN
		lastChRawYawDeg = Double.NaN
		lastHmdOffHead = false
		motionSinceLastInfer = true
		synchronized(applyStateLock) {
			for (i in 0 until NUM_IMUS) {
				val hold = if (appliedYawDeg[i].isFinite()) appliedYawDeg[i] else 0.0
				onlineAppliedYawDeg[i] = hold
				targetSafeDeg[i] = hold
				combinedTargetYawDeg[i] = hold
			}
			bgDeltaDeg.fill(0.0)
			bgDeltaTargetDeg.fill(0.0)
			bgAnchored.fill(false)
			armCtrlAnchored.fill(false)
			hasBgTarget = false
			bgFusionActive = false
			lastBgBodyAllowed = false
			lastBgArmCtrlMask = 0
			lastOnlineStepDeg.fill(0.0)
			lastBgSolvedSeq = -1L
			bgFuseAccumDtS = 0.0
			clearArmPersistLocked(clearL = true, clearR = true)
			recomputeCombinedAppliedLocked()
		}
		publishControlLocked()
		publishCouplingLocked(null, null, false, calLocked, false, false)
	}

	/**
	 * Called on backward-compatible cold user reset: delegates to [onFullReset].
	 */
	fun onUserReset() {
		onFullReset()
	}

	/**
	 * Called when [HmdRecenterGuard] applies a playspace world-Y yaw shift to all IMUs:
	 * flushes the rolling 5 Hz / 25 Hz step discontinuity cleanly so neither SVF4 nor TinyOri
	 * sees a fake teleport impulse, holds [targetSafeDeg] at current [appliedYawDeg] during refill,
	 * keeps [monotonic5HzTicks] monotonic, and Schur-marginalizes `c_0` on [seatedLyingDrift].
	 */
	fun onPlayspaceYawShift() {
		synchronized(ringLock) {
			ring5Write = 0
			ring5Count = 0
			ring5Gen++
			ring25Write = 0
			ring25Count = 0
			ring25ReadyForHold = false
			hasPrev5HzMotionSample = false
			hasHmdStandAnchor = false
			lastHmdMoveClockS = -1e9
			resetYStepCandidate()
			recentPostureHold = false
			liveUprightNow = false
			bgFusionActive = false
			liveSidewaysGazeActive = false
			liveSidewaysGazeHoldS = 0.0
			bgSidewaysGazeActive = false
			bgSidewaysGazeHoldS = 0.0
			lastHmdYawDeg = Double.NaN
			lastChRawYawDeg = Double.NaN
			lastHmdOffHead = false
			motionSinceLastInfer = true
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
				clearArmPersistLocked(clearL = true, clearR = true)
				System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
			}
			publishControlLocked()
			publishCouplingLocked(null, null, false, calLocked, false, false)
		}
		seatedLyingDrift.onRecenterShift()
		last5HzNs = 0L
		last25HzNs = 0L
		lastSeatedTickNs = 0L
	}

	fun onRecenterShift() {
		onPlayspaceYawShift()
	}

	/**
	 * Called when user toggles AutoHeading OFF/ON.
	 * Disabling bumps `ring5Gen` and resets rolling windows, baseline lock, veto memory, and targets
	 * so any in-flight background inference cannot publish and re-enabling starts 100% fresh.
	 */
	fun setEnabledState(enable: Boolean) {
		val changed = (enabled != enable)
		if (!changed) {
			seatedLyingDrift.enabled = enable && seatedDriftEnabled
			return
		}
		enabled = enable
		seatedLyingDrift.enabled = enable && seatedDriftEnabled
		if (!enable) {
			backgroundRefEstimator?.clearAppliedArmState()
			synchronized(ringLock) {
				clearAutoHeadingCoreLocked(applyCalibratedMode = false)
				lastWorkerInferMs = 0.0
			}
			seatedLyingDrift.onFullReset()
			clearSeatedTickClocks()
		} else {
			synchronized(ringLock) {
				motionSinceLastInfer = true
				hasEvaluatedSinceReset = false
				if (calibratedMountingMode) {
					lockCalibratedBodyEdgesZeroLocked()
					publishCouplingLocked(null, null, false, calLocked, false, false)
				}
			}
		}
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Called when entering or leaving calibration pause (AutoBone / Continuous Mounting):
	 * entering pause bumps `ring5Gen` and clears live targets/offsets atomically so any in-flight
	 * background worker cycle is discarded cleanly.
	 */
	fun setPausedForCalibrationState(paused: Boolean) {
		if (pausedForCalibration == paused) return
		pausedForCalibration = paused
		seatedLyingDrift.setPausedForCalibration(paused)
		if (paused) {
			synchronized(ringLock) {
				ring5Gen++
				recentPostureHold = false
				liveUprightNow = false
				liveSidewaysGazeActive = false
				liveSidewaysGazeHoldS = 0.0
				bgSidewaysGazeActive = false
				bgSidewaysGazeHoldS = 0.0
				lastHmdYawDeg = Double.NaN
				lastChRawYawDeg = Double.NaN
				targetSafeDeg.fill(0.0)
				synchronized(applyStateLock) {
					onlineAppliedYawDeg.fill(0.0)
					bgDeltaDeg.fill(0.0)
					bgDeltaTargetDeg.fill(0.0)
					bgAnchored.fill(false)
					armCtrlAnchored.fill(false)
					hasBgTarget = false
					bgFusionActive = false
					lastBgBodyAllowed = false
					lastBgArmCtrlMask = 0
					lastOnlineStepDeg.fill(0.0)
					lastBgSolvedSeq = -1L
					bgFuseAccumDtS = 0.0
					clearArmPersistLocked(clearL = true, clearR = true)
					appliedYawDeg.fill(0.0)
					appliedYawRad.fill(0f)
					combinedTargetYawDeg.fill(0.0)
				}
				publishControlLocked()
				publishCouplingLocked(null, null, false, calLocked, true, false)
			}
			lastSeatedTickNs = 0L
			wasInSeatedMode = false
			pendingSeatedSyncDeg = 0.0
		} else {
			synchronized(ringLock) {
				publishCouplingLocked(null, null, lastSvfBandOk, calLocked, recentPostureHold || lastUprightFrac < UPRIGHT_FRAC_MIN, false, preserveInfo = true)
			}
		}
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Freezes ingestion, worker inference, and MHE slew when SlimeVR tracking is paused
	 * while holding currently converged [appliedYawDeg] intact.
	 */
	fun setPausedForTrackingState(paused: Boolean) {
		val changed = (pausedForTracking != paused)
		pausedForTracking = paused
		seatedLyingDrift.setPausedForTracking(paused)
		if (!changed) return
		if (paused) {
			synchronized(ringLock) {
				ring5Gen++
				recentPostureHold = false
				liveUprightNow = false
				bgFusionActive = false
				liveSidewaysGazeActive = false
				liveSidewaysGazeHoldS = 0.0
				bgSidewaysGazeActive = false
				bgSidewaysGazeHoldS = 0.0
				lastHmdYawDeg = Double.NaN
				lastChRawYawDeg = Double.NaN
				motionSinceLastInfer = false
				synchronized(applyStateLock) {
					lastOnlineStepDeg.fill(0.0)
					clearArmPersistLocked(clearL = true, clearR = true)
					System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
				}
				publishControlLocked()
				publishCouplingLocked(null, null, lastSvfBandOk, calLocked, true, false, preserveInfo = true)
			}
			last5HzNs = 0L
			last25HzNs = 0L
			lastMheNs = 0L
			lastStandTickNs = 0L
			lastSeatedTickNs = 0L
			bodyNonUprightAccumS = 0.0
			pendingSeatedSyncDeg = 0.0
		}
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Flushes rolling 5 Hz / 25 Hz windows on tracking resume so stale pre-pause samples
	 * never mix with post-pause frames, while preserving [appliedYawDeg] and monotonic timers.
	 */
	fun onUnpauseTracking() {
		pausedForTracking = false
		seatedLyingDrift.onUnpauseTracking()
		synchronized(ringLock) {
			val prevOff = lastHmdOffHead
			ring5Write = 0
			ring5Count = 0
			ring5Gen++
			ring25Write = 0
			ring25Count = 0
			ring25ReadyForHold = false
			hasPrev5HzMotionSample = false
			hasHmdStandAnchor = false
			lastHmdMoveClockS = -1e9
			resetYStepCandidate()
			recentPostureHold = false
			liveUprightNow = false
			bgFusionActive = false
			liveSidewaysGazeActive = false
			liveSidewaysGazeHoldS = 0.0
			bgSidewaysGazeActive = false
			bgSidewaysGazeHoldS = 0.0
			lastHmdYawDeg = Double.NaN
			lastChRawYawDeg = Double.NaN
			lastHmdOffHead = prevOff
			motionSinceLastInfer = true
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
				clearArmPersistLocked(clearL = true, clearR = true)
				System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
			}
			publishControlLocked()
			publishCouplingLocked(null, null, false, calLocked, false, false)
		}
		last5HzNs = 0L
		last25HzNs = 0L
		lastMheNs = 0L
		lastStandTickNs = 0L
		lastSeatedTickNs = 0L
		bodyNonUprightAccumS = 0.0
		pendingSeatedSyncDeg = 0.0
		lastSnapshot = buildSnapshot()
	}

	private fun isBodyUprightByImus(
		rChY: Double,
		rHipY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
	): Boolean {
		if (rChY < 0.78 || rHipY < 0.78) return false
		val bothLegs = (min(rLthY, rRthY) >= 0.65) && (max(rLshY, rRshY) >= 0.45)
		val oneLegStance = (rLthY >= 0.80 && rLshY >= 0.65) || (rRthY >= 0.80 && rRshY >= 0.65)
		return bothLegs || oneLegStance
	}

	private inline fun isFiniteNonZeroQuat(q: Quaternion): Boolean = IkMath.isFiniteNonZeroQuat(q, 1e-12)

	private inline fun isFiniteVec3(v: Vector3): Boolean = IkMath.isFiniteVec3(v)

	private fun packSeatedBodySlotFromTracker(slot: Int, tracker: Tracker?, nowNs: Long, useRAdjLatest: Boolean) {
		if (tracker == null) {
			sdFresh[slot] = false
			sdRawQx[slot] = 0.0
			sdRawQy[slot] = 0.0
			sdRawQz[slot] = 0.0
			sdRawQw[slot] = 1.0
			sdAccNorm[slot] = 0.0
			sdAdjYawDeg[slot] = 0.0
			sdAdjUpY[slot] = 1.0
			return
		}
		val qRaw = tracker.getRawRotation()
		val qRawOk = isFiniteNonZeroQuat(qRaw)
		val fresh = tracker.status.sendData && isFreshPacket(tracker, nowNs) && qRawOk
		sdFresh[slot] = fresh
		if (qRawOk) {
			sdRawQx[slot] = qRaw.x.toDouble()
			sdRawQy[slot] = qRaw.y.toDouble()
			sdRawQz[slot] = qRaw.z.toDouble()
			sdRawQw[slot] = qRaw.w.toDouble()
		} else {
			sdRawQx[slot] = 0.0
			sdRawQy[slot] = 0.0
			sdRawQz[slot] = 0.0
			sdRawQw[slot] = 1.0
		}
		val acc = tracker.getAcceleration()
		val accLen = if (isFiniteVec3(acc)) acc.len().toDouble() else 0.0
		sdAccNorm[slot] = if (accLen.isFinite()) accLen else 0.0
		val rOff = slot * 9
		val rAdj = trackerPositionEstimator.rAdjLatest
		// Require this slot's column-2 entries to be finite and non-zero (SO(3) col norm == 1) so a single
		// zeroed dropout slot still falls back to tracker.getRotation() even when slot 0 is populated.
		val slotHasRAdj = useRAdjLatest &&
			rAdj[rOff + 2].isFinite() &&
			rAdj[rOff + 5].isFinite() &&
			rAdj[rOff + 8].isFinite() &&
			(rAdj[rOff + 2] != 0.0 || rAdj[rOff + 5] != 0.0 || rAdj[rOff + 8] != 0.0)
		if (slotHasRAdj) {
			val upY = rAdj[rOff + 4]
			val yawDeg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(rAdj, rOff)
			if (upY.isFinite() && yawDeg.isFinite()) {
				sdAdjUpY[slot] = upY
				sdAdjYawDeg[slot] = yawDeg
			} else {
				sdAdjUpY[slot] = 1.0
				sdAdjYawDeg[slot] = 0.0
				sdFresh[slot] = false
			}
		} else {
			val qAdj = tracker.getPhysicsRotation()
			if (isFiniteNonZeroQuat(qAdj)) {
				IkMath.quatToMat3(qAdj, sdRAdjTmp, 0)
				val upY = sdRAdjTmp[4]
				val yawDeg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(sdRAdjTmp, 0)
				if (upY.isFinite() && yawDeg.isFinite()) {
					sdAdjUpY[slot] = upY
					sdAdjYawDeg[slot] = yawDeg
				} else {
					sdAdjUpY[slot] = 1.0
					sdAdjYawDeg[slot] = 0.0
					sdFresh[slot] = false
				}
			} else {
				sdAdjUpY[slot] = 1.0
				sdAdjYawDeg[slot] = 0.0
				sdFresh[slot] = false
			}
		}
	}

	private fun stepSeatedDriftAndApply(
		dtS: Double,
		inSeatedMode: Boolean,
		hasSeparateWaist: Boolean,
		hasLeft: Boolean,
		hasRight: Boolean,
		anyFresh: Boolean,
	) {
		val seatedActive = enabled && seatedDriftEnabled
		seatedLyingDrift.enabled = seatedActive
		if (!seatedActive || !anyFresh || !dtS.isFinite() || dtS <= 0.0) {
			if (!seatedActive) {
				wasInSeatedMode = false
				pendingSeatedSyncDeg = 0.0
			}
			return
		}

		val optMask = optical6DofMask
		synchronized(applyStateLock) {
			System.arraycopy(onlineAppliedYawDeg, 0, sdCurApplied, 0, NUM_IMUS)
		}
		seatedLyingDrift.stepTick(
			dtS = dtS,
			seatedPosture = inSeatedMode,
			hasWaist = hasSeparateWaist,
			hasLeftArm = hasLeft,
			hasRightArm = hasRight,
			rawQx = sdRawQx,
			rawQy = sdRawQy,
			rawQz = sdRawQz,
			rawQw = sdRawQw,
			accNormMps2 = sdAccNorm,
			freshMask = sdFresh,
			adjYawDeg = sdAdjYawDeg,
			adjUpY = sdAdjUpY,
			curAppliedYawDeg = sdCurApplied,
			outDeltaAppliedDeg = sdDeltaAppliedDeg,
			opticalSlotMask = optMask,
		)

		var maxDelta = 0.0
		if (inSeatedMode && isApplyingLive()) {
			synchronized(applyStateLock) {
				for (k in 0 until NUM_IMUS) {
					if ((optMask and (1 shl k)) != 0) continue
					if (!hasSeparateWaist && k == IkDefaults.IMU_WAIST) continue
					if (!hasLeft && k == IkDefaults.IMU_L_UA) continue
					if (!hasRight && k == IkDefaults.IMU_R_UA) continue
					val d = sdDeltaAppliedDeg[k]
					if (d.isFinite() && d != 0.0) {
						val cur = onlineAppliedYawDeg[k]
						val curSafe = if (cur.isFinite()) cur else 0.0
						val next = wrapDeg(curSafe + d)
						if (next.isFinite()) {
							onlineAppliedYawDeg[k] = next
							maxDelta = max(maxDelta, abs(d))
						}
					}
				}
				if (!hasSeparateWaist) {
					onlineAppliedYawDeg[IkDefaults.IMU_WAIST] = onlineAppliedYawDeg[IkDefaults.IMU_HIP]
					bgDeltaDeg[IkDefaults.IMU_WAIST] = bgDeltaDeg[IkDefaults.IMU_HIP]
				}
				if (!hasLeft) {
					onlineAppliedYawDeg[IkDefaults.IMU_L_UA] = 0.0
					bgDeltaDeg[IkDefaults.IMU_L_UA] = 0.0
					bgDeltaTargetDeg[IkDefaults.IMU_L_UA] = 0.0
					bgAnchored[IkDefaults.IMU_L_UA] = false
					armCtrlAnchored[0] = false
				}
				if (!hasRight) {
					onlineAppliedYawDeg[IkDefaults.IMU_R_UA] = 0.0
					bgDeltaDeg[IkDefaults.IMU_R_UA] = 0.0
					bgDeltaTargetDeg[IkDefaults.IMU_R_UA] = 0.0
					bgAnchored[IkDefaults.IMU_R_UA] = false
					armCtrlAnchored[1] = false
				}
				recomputeCombinedAppliedLocked()
			}
			pendingSeatedSyncDeg += maxDelta
		}

		val exitingSeated = wasInSeatedMode && !inSeatedMode
		if (exitingSeated || (inSeatedMode && pendingSeatedSyncDeg >= 0.1)) {
			synchronized(ringLock) {
				synchronized(applyStateLock) {
					System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
				}
				publishControlLocked()
			}
			pendingSeatedSyncDeg = 0.0
		}
		wasInSeatedMode = inSeatedMode
	}

	internal var backgroundRefEstimator: BackgroundReferenceEstimator? = null

	private fun pushAppliedArmStateToBg(bg: BackgroundReferenceEstimator) {
		if (!isApplyingLive()) {
			bg.setAppliedArmState(0.0, 0.0, false, false)
			return
		}
		val lDeg: Double
		val rDeg: Double
		val lAnch: Boolean
		val rAnch: Boolean
		synchronized(applyStateLock) {
			lDeg = appliedYawDeg[IkDefaults.IMU_L_UA]
			rDeg = appliedYawDeg[IkDefaults.IMU_R_UA]
			lAnch = armCtrlAnchored[0]
			rAnch = armCtrlAnchored[1]
		}
		bg.setAppliedArmState(lDeg, rDeg, lAnch, rAnch)
	}

	private fun hasWaistHipYawDiff(): Boolean = synchronized(applyStateLock) {
		abs(wrapDeg(appliedYawDeg[IkDefaults.IMU_WAIST] - appliedYawDeg[IkDefaults.IMU_HIP])) > 1e-6
	}

	private fun updateTopologyIfNeeded(
		effHasWaist: Boolean,
		hasL: Boolean,
		hasR: Boolean,
		optMaskChanged: Boolean,
	) {
		if (!optMaskChanged && hasWaist == effHasWaist && hasLeftArm == hasL && hasRightArm == hasR) return
		synchronized(ringLock) {
			hasWaist = effHasWaist
			hasLeftArm = hasL
			hasRightArm = hasR
			if (optMaskChanged || !effHasWaist || !hasL || !hasR) {
				var targetCleared = false
				if (!effHasWaist &&
					(
						targetSafeDeg[IkDefaults.IMU_WAIST] != targetSafeDeg[IkDefaults.IMU_HIP] ||
							liveControl.targetSafeDeg[IkDefaults.IMU_WAIST] != liveControl.targetSafeDeg[IkDefaults.IMU_HIP]
						)
				) {
					targetSafeDeg[IkDefaults.IMU_WAIST] = targetSafeDeg[IkDefaults.IMU_HIP]
					targetCleared = true
				}
				if (!hasL && (targetSafeDeg[IkDefaults.IMU_L_UA] != 0.0 || liveControl.targetSafeDeg[IkDefaults.IMU_L_UA] != 0.0)) {
					targetSafeDeg[IkDefaults.IMU_L_UA] = 0.0
					targetCleared = true
				}
				if (!hasR && (targetSafeDeg[IkDefaults.IMU_R_UA] != 0.0 || liveControl.targetSafeDeg[IkDefaults.IMU_R_UA] != 0.0)) {
					targetSafeDeg[IkDefaults.IMU_R_UA] = 0.0
					targetCleared = true
				}
				if (targetCleared) {
					publishControlLocked()
				}
				synchronized(applyStateLock) {
					if (!effHasWaist) {
						onlineAppliedYawDeg[IkDefaults.IMU_WAIST] = onlineAppliedYawDeg[IkDefaults.IMU_HIP]
						lastOnlineStepDeg[IkDefaults.IMU_WAIST] = lastOnlineStepDeg[IkDefaults.IMU_HIP]
						bgDeltaDeg[IkDefaults.IMU_WAIST] = bgDeltaDeg[IkDefaults.IMU_HIP]
						bgDeltaTargetDeg[IkDefaults.IMU_WAIST] = bgDeltaTargetDeg[IkDefaults.IMU_HIP]
						bgAnchored[IkDefaults.IMU_WAIST] = bgAnchored[IkDefaults.IMU_HIP]
					}
					if (!hasL) {
						armCtrlAnchored[0] = false
						onlineAppliedYawDeg[IkDefaults.IMU_L_UA] = 0.0
						lastOnlineStepDeg[IkDefaults.IMU_L_UA] = 0.0
						bgDeltaDeg[IkDefaults.IMU_L_UA] = 0.0
						bgDeltaTargetDeg[IkDefaults.IMU_L_UA] = 0.0
						bgAnchored[IkDefaults.IMU_L_UA] = false
						clearArmPersistLocked(clearL = true, clearR = false)
					}
					if (!hasR) {
						armCtrlAnchored[1] = false
						onlineAppliedYawDeg[IkDefaults.IMU_R_UA] = 0.0
						lastOnlineStepDeg[IkDefaults.IMU_R_UA] = 0.0
						bgDeltaDeg[IkDefaults.IMU_R_UA] = 0.0
						bgDeltaTargetDeg[IkDefaults.IMU_R_UA] = 0.0
						bgAnchored[IkDefaults.IMU_R_UA] = false
						clearArmPersistLocked(clearL = false, clearR = true)
					}
					recomputeCombinedAppliedLocked()
				}
			}
		}
	}

	/**
	 * Called from 200 Hz `HumanSkeleton.updatePose()` BEFORE any AutoHeading yaw is applied
	 * (strictly non-feedback!). Subsamples to 5 Hz & 25 Hz, steps HMD-independent seated/lying
	 * 3D PCB drift estimation, and advances smooth MHE.
	 */
	@JvmOverloads
	fun ingestPreHeadingFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		sharedPosture: PostureAndStandingState? = null,
	) {
		val bg = backgroundRefEstimator
		if (bg != null && bg.enabled && enabled) {
			pushAppliedArmStateToBg(bg)
		}
		if (!enabled || pausedForTracking || skeleton.getPauseTracking()) {
			liveUprightNow = false
			bgFusionActive = false
			lastMheNs = 0L
			lastSeatedTickNs = 0L
			return
		}
		val hipLive = liveTracker(skeleton.hipTracker)
		val waistLive = liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = if (hipLive != null) waistLive else null
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker
		val head = skeleton.headTracker

		val hasSeparateWaist = (hipLive != null && waistLive != null)
		val hasL = (lUa != null && !lUa.needReset && lUa.status.sendData)
		val hasR = (rUa != null && !rUa.needReset && rUa.status.sendData)

		var optMask = 0
		if (IkDefaults.isExternal6DofOptical(pelvis)) optMask = optMask or (1 shl IkDefaults.IMU_HIP)
		if (hasSeparateWaist && waist != null) {
			if (IkDefaults.isExternal6DofOptical(waist)) optMask = optMask or (1 shl IkDefaults.IMU_WAIST)
		} else if ((optMask and (1 shl IkDefaults.IMU_HIP)) != 0) {
			optMask = optMask or (1 shl IkDefaults.IMU_WAIST)
		}
		if (IkDefaults.isExternal6DofOptical(chest)) optMask = optMask or (1 shl IkDefaults.IMU_CHEST)
		if (IkDefaults.isExternal6DofOptical(lTh)) optMask = optMask or (1 shl IkDefaults.IMU_L_THIGH)
		if (IkDefaults.isExternal6DofOptical(rTh)) optMask = optMask or (1 shl IkDefaults.IMU_R_THIGH)
		if (IkDefaults.isExternal6DofOptical(lSh)) optMask = optMask or (1 shl IkDefaults.IMU_L_SHIN)
		if (IkDefaults.isExternal6DofOptical(rSh)) optMask = optMask or (1 shl IkDefaults.IMU_R_SHIN)
		if (hasL && IkDefaults.isExternal6DofOptical(lUa)) optMask = optMask or (1 shl IkDefaults.IMU_L_UA)
		if (hasR && IkDefaults.isExternal6DofOptical(rUa)) optMask = optMask or (1 shl IkDefaults.IMU_R_UA)
		val optMaskChanged = (optical6DofMask != optMask)
		if (optMaskChanged) {
			optical6DofMask = optMask
			seatedLyingDrift.setOpticalSlotMask(optMask)
		}

		// Read HMD position and rotation once into primitives to avoid repeated value-class getter boxing on 200 Hz ticks.
		var phX = 0f
		var phY = 0f
		var phZ = 0f
		var qhX = 0f
		var qhY = 0f
		var qhZ = 0f
		var qhW = 1f
		var hmdOkAndFresh = false
		if (head != null &&
			head.hasPosition &&
			head.hasRotation &&
			head.status.sendData &&
			isFreshPacket(head, nowNs)
		) {
			val ph = head.position
			val qh = head.getRotation()
			if (isFiniteVec3(ph) && isFiniteNonZeroQuat(qh)) {
				phX = ph.x
				phY = ph.y
				phZ = ph.z
				qhX = qh.x
				qhY = qh.y
				qhZ = qh.z
				qhW = qh.w
				hmdOkAndFresh = true
			}
		}
		val hmdLive = hmdOkAndFresh && !hmdStabilizing
		val rAdjLatest = trackerPositionEstimator.rAdjLatest
		val useRAdjLatest = hmdLive &&
			rAdjLatest[2].isFinite() &&
			rAdjLatest[5].isFinite() &&
			rAdjLatest[8].isFinite() &&
			(rAdjLatest[2] != 0.0 || rAdjLatest[5] != 0.0 || rAdjLatest[8] != 0.0)

		packSeatedBodySlotFromTracker(0, pelvis, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(1, if (hasSeparateWaist && waist != null) waist else pelvis, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(2, chest, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(3, lTh, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(4, rTh, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(5, lSh, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(6, rSh, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(7, if (hasL) lUa else null, nowNs, useRAdjLatest)
		packSeatedBodySlotFromTracker(8, if (hasR) rUa else null, nowNs, useRAdjLatest)

		val rHipY = sdAdjUpY[0]
		val rChY = sdAdjUpY[2]
		val rLthY = sdAdjUpY[3]
		val rRthY = sdAdjUpY[4]
		val rLshY = sdAdjUpY[5]
		val rRshY = sdAdjUpY[6]
		val bodyUprightNow = isBodyUprightByImus(rChY, rHipY, rLthY, rRthY, rLshY, rRshY)
		val holdPp = !bodyUprightNow && (liveCoupling.pausedPosture || recentPostureHold || wasInSeatedMode)
		val effHasWaist = if (!hasSeparateWaist && hasWaist && holdPp && hasWaistHipYawDiff()) {
			true
		} else {
			hasSeparateWaist
		}
		updateTopologyIfNeeded(effHasWaist, hasL, hasR, optMaskChanged)

		val lHand = skeleton.leftHandTracker
		val rHand = skeleton.rightHandTracker

		// Never ingest or slew AutoHeading before a clean Mounting/Full reset or while live physical core IMUs await reset.
		// Optional upper-arm trackers are isolated per arm (hasL/hasR) so an unreset/disconnected arm never stalls torso/legs.
		if (!trackerPositionEstimator.hasCleanReset ||
			(pelvis.status.sendData && !IkDefaults.isExternal6DofOptical(pelvis) && pelvis.needReset) ||
			(effHasWaist && waist != null && waist.status.sendData && !IkDefaults.isExternal6DofOptical(waist) && waist.needReset) ||
			(chest.status.sendData && !IkDefaults.isExternal6DofOptical(chest) && chest.needReset) ||
			(lTh.status.sendData && !IkDefaults.isExternal6DofOptical(lTh) && lTh.needReset) ||
			(rTh.status.sendData && !IkDefaults.isExternal6DofOptical(rTh) && rTh.needReset) ||
			(lSh.status.sendData && !IkDefaults.isExternal6DofOptical(lSh) && lSh.needReset) ||
			(rSh.status.sendData && !IkDefaults.isExternal6DofOptical(rSh) && rSh.needReset)
		) {
			liveUprightNow = false
			bgFusionActive = false
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			lastMheNs = 0L
			lastSeatedTickNs = 0L
			return
		}

		val dtSeated = if (lastSeatedTickNs == 0L) {
			lastSeatedTickNs = nowNs
			0.0
		} else {
			val d = (nowNs - lastSeatedTickNs) * 1e-9
			lastSeatedTickNs = nowNs
			d.coerceIn(0.0, 0.25)
		}

		val anyBodyFresh = sdFresh[0] ||
			(effHasWaist && sdFresh[1]) ||
			sdFresh[2] ||
			sdFresh[3] ||
			sdFresh[4] ||
			sdFresh[5] ||
			sdFresh[6] ||
			(hasL && sdFresh[7]) ||
			(hasR && sdFresh[8])
		if (hmdLive && sdFresh[IkDefaults.IMU_CHEST]) {
			val hx = qhX.toDouble()
			val hy = qhY.toDouble()
			val hz = qhZ.toDouble()
			val hw = qhW.toDouble()
			val hfx = -2.0 * (hx * hz + hw * hy)
			val hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
			val chOff = IkDefaults.IMU_CHEST * 9
			val cfx: Double
			val cfz: Double
			if (useRAdjLatest &&
				rAdjLatest[chOff + 2].isFinite() &&
				rAdjLatest[chOff + 5].isFinite() &&
				rAdjLatest[chOff + 8].isFinite() &&
				(rAdjLatest[chOff + 2] != 0.0 || rAdjLatest[chOff + 5] != 0.0 || rAdjLatest[chOff + 8] != 0.0)
			) {
				// Column 2 of rAdjLatest (from IkMath.quatToMat3) equals (2*(xz+wy), 2*(yz-wx), 1-2*(xx+yy)),
				// so chest forward -Z in world space is (-r[2], -r[8]) without boxing chest.getRotation().
				cfx = -rAdjLatest[chOff + 2]
				cfz = -rAdjLatest[chOff + 8]
			} else {
				val cq = chest.getPhysicsRotation()
				val cx = cq.x.toDouble()
				val cy = cq.y.toDouble()
				val cz = cq.z.toDouble()
				val cw = cq.w.toDouble()
				cfx = -2.0 * (cx * cz + cw * cy)
				cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
			}
			val gazeNow = if (hfx * hfx + hfz * hfz >= 0.03 && cfx * cfx + cfz * cfz >= 0.03) {
				val hmdYaw = atan2(-hfx, -hfz) * RAD_TO_DEG
				val chRawYaw = atan2(-cfx, -cfz) * RAD_TO_DEG
				lastHmdYawDeg = hmdYaw
				lastChRawYawDeg = chRawYaw
				val appChest = appliedYawRad[IkDefaults.IMU_CHEST].toDouble() * RAD_TO_DEG
				val onChestRaw = onlineAppliedYawDeg[IkDefaults.IMU_CHEST]
				val onChest = if (onChestRaw.isFinite()) onChestRaw else appChest
				abs(wrapDeg(hmdYaw - (chRawYaw + appChest))) > BG_GAZE_THRESH_DEG ||
					abs(wrapDeg(hmdYaw - (chRawYaw + onChest))) > BG_GAZE_THRESH_DEG
			} else {
				lastHmdYawDeg = Double.NaN
				lastChRawYawDeg = Double.NaN
				true
			}
			if (gazeNow) {
				liveSidewaysGazeHoldS = BG_GAZE_HOLD_S
				liveSidewaysGazeActive = true
			} else {
				liveSidewaysGazeHoldS = max(0.0, liveSidewaysGazeHoldS - dtSeated)
				liveSidewaysGazeActive = (liveSidewaysGazeHoldS > 0.0)
			}
		} else if (!hmdLive) {
			lastHmdYawDeg = Double.NaN
			lastChRawYawDeg = Double.NaN
			liveSidewaysGazeHoldS = 0.0
			liveSidewaysGazeActive = false
			bgSidewaysGazeHoldS = 0.0
			bgSidewaysGazeActive = false
		}
		// Core torso+leg freshness only: optional arm RF dropouts degrade only that arm slot.
		val allBodyFresh = sdFresh[0] &&
			(!effHasWaist || sdFresh[1]) &&
			sdFresh[2] &&
			sdFresh[3] &&
			sdFresh[4] &&
			sdFresh[5] &&
			sdFresh[6]

		if (anyBodyFresh && dtSeated > 0.0) {
			if (!bodyUprightNow) {
				bodyNonUprightAccumS = min(10.0, bodyNonUprightAccumS + dtSeated)
			} else {
				bodyNonUprightAccumS = 0.0
			}
		}

		val seatedByRing25 = (ring25ReadyForHold && recentPostureHold) ||
			(hasEvaluatedSinceReset && lastUprightFrac < UPRIGHT_FRAC_MIN)
		val inSeatedMode = !pausedForCalibration &&
			if (hmdLive) {
				seatedByRing25
			} else {
				bodyNonUprightAccumS >= 2.0 || (seatedByRing25 && !bodyUprightNow)
			}

		stepSeatedDriftAndApply(
			dtS = dtSeated,
			inSeatedMode = inSeatedMode,
			hasSeparateWaist = hasWaist,
			hasLeft = hasL,
			hasRight = hasR,
			anyFresh = anyBodyFresh,
		)

		// Skip AutoHeading SVF4/TinyOri/MHE slew whenever HMD is missing/stabilizing/stale or any body tracker dropped
		if (head == null || !hmdLive || !allBodyFresh) {
			liveUprightNow = false
			bgFusionActive = false
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			lastMheNs = 0L
			return
		}

		// Advance smooth <= 0.5 deg/s MHE state when upright (seated mode is handled by seatedLyingDrift)
		stepMhe(nowNs)

		// Update standing height estimate on upright active-HMD standing frames
		val dtStand = if (lastStandTickNs == 0L) {
			lastStandTickNs = nowNs
			0.005
		} else {
			val d = (nowNs - lastStandTickNs) * 1e-9
			lastStandTickNs = nowNs
			d.coerceIn(0.0, 0.25)
		}
		if (!pausedForCalibration) elapsedSinceResetS += dtStand
		val useSharedPosture = sharedPosture != null && sharedPosture.stepSeq > 0L
		if (useSharedPosture) {
			yStandM = sharedPosture.yStandM
			yStandSamples = sharedPosture.yStandSamples
			hmdMoveClockS = sharedPosture.hmdMoveClockS
			lastHmdMoveClockS = sharedPosture.lastHmdMoveClockS
			liveUprightNow = sharedPosture.uprightAhr
		} else {
			updateStandingHmdY(phX, phY, phZ, qhX, qhY, qhZ, qhW, rHipY, rChY, rLthY, rRthY, rLshY, rRshY, dtStand)
			liveUprightNow = isUprightPosture(phY.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY)
		}

		// 5 Hz orientation buffer capture (explicit non-null branches avoid nullable value-class boxing)
		if (last5HzNs == 0L || (nowNs - last5HzNs) >= 195_000_000L) {
			last5HzNs = nowNs
			val qPelvis = pelvis.getPhysicsRotation()
			val qWaist = if (hasSeparateWaist && waist != null) waist.getPhysicsRotation() else qPelvis
			val qLUa = if (hasL) {
				val q = lUa.getPhysicsRotation()
				if (isFiniteNonZeroQuat(q)) q else Quaternion.IDENTITY
			} else {
				Quaternion.IDENTITY
			}
			val qRUa = if (hasR) {
				val q = rUa.getPhysicsRotation()
				if (isFiniteNonZeroQuat(q)) q else Quaternion.IDENTITY
			} else {
				Quaternion.IDENTITY
			}
			val pH = Vector3(phX, phY, phZ)
			val qH = Quaternion(qhW, qhX, qhY, qhZ)
			val lHandLive = lHand != null && lHand.status.sendData && lHand.hasPosition && isFreshPacket(lHand, nowNs)
			val pL = if (lHandLive) {
				val p = lHand.position
				if (isFiniteVec3(p)) p else pH
			} else {
				pH
			}
			val qL = if (lHandLive && lHand.hasRotation) {
				val q = lHand.getRotation()
				if (isFiniteNonZeroQuat(q)) q else Quaternion.IDENTITY
			} else {
				Quaternion.IDENTITY
			}
			val rHandLive = rHand != null && rHand.status.sendData && rHand.hasPosition && isFreshPacket(rHand, nowNs)
			val pR = if (rHandLive) {
				val p = rHand.position
				if (isFiniteVec3(p)) p else pH
			} else {
				pH
			}
			val qR = if (rHandLive && rHand.hasRotation) {
				val q = rHand.getRotation()
				if (isFiniteNonZeroQuat(q)) q else Quaternion.IDENTITY
			} else {
				Quaternion.IDENTITY
			}
			push5HzFrame(
				qPelvis,
				qWaist,
				chest.getPhysicsRotation(),
				lTh.getPhysicsRotation(),
				rTh.getPhysicsRotation(),
				lSh.getPhysicsRotation(),
				rSh.getPhysicsRotation(),
				qLUa,
				qRUa,
				pH,
				qH,
				pL,
				qL,
				pR,
				qR,
			)
		}

		// 25 Hz SVF4 buffer capture (reusing OnlineTrackerPositionEstimator's filtered a_f, K_f, ah_f and < 1 Hz CoM signals)
		if (trackerPositionEstimator.svfValid && (last25HzNs == 0L || (nowNs - last25HzNs) >= 39_000_000L)) {
			last25HzNs = nowNs
			val acx = trackerPositionEstimator.aF[2 * 3 + 0]
			val acy = trackerPositionEstimator.aF[2 * 3 + 1]
			val acz = trackerPositionEstimator.aF[2 * 3 + 2]
			if (acx.isFinite() && acy.isFinite() && acz.isFinite()) {
				val acMag = sqrt(acx * acx + acy * acy + acz * acz)
				val uprightBase = if (useSharedPosture) {
					sharedPosture.uprightAhr
				} else {
					isUprightPosture(phY.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY)
				}
				val upright = uprightBase &&
					(acMag <= 3.2) &&
					(abs(acy) <= 2.8)
				var untrustedMask = 0
				if (!pelvis.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_HIP)
				if (hasSeparateWaist && waist != null) {
					if (!waist.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_WAIST)
				} else if (!pelvis.accelPolarityTrusted) {
					untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_WAIST)
				}
				if (!chest.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_CHEST)
				if (!lTh.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_L_THIGH)
				if (!rTh.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_R_THIGH)
				if (!lSh.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_L_SHIN)
				if (!rSh.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_R_SHIN)
				if (hasL && !lUa.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_L_UA)
				if (hasR && !rUa.accelPolarityTrusted) untrustedMask = untrustedMask or (1 shl IkDefaults.IMU_R_UA)
				val slotMask = trackerPositionEstimator.svfUsableSlotMask and optMask.inv() and untrustedMask.inv()
				push25HzSvfFrame(
					trackerPositionEstimator.aF,
					trackerPositionEstimator.kF,
					trackerPositionEstimator.ahF,
					upright,
					trackerPositionEstimator.hmdInstOmegaDegS,
					slotMask,
				)
			}
		}
	}

	/**
	 * Direct deterministic ingestion for offline replay / JUnit tests.
	 */
	@JvmOverloads
	fun ingestDirect5HzAnd25Hz(
		qImu9: Array<Quaternion>,
		pHmd: Vector3,
		qHmd: Quaternion,
		pLHand: Vector3,
		qLHand: Quaternion,
		pRHand: Vector3,
		qRHand: Quaternion,
		push5Hz: Boolean,
		push25Hz: Boolean,
		dtS: Double,
		qRaw9: Array<Quaternion>? = null,
		aWorld27: DoubleArray? = null,
		hmdFresh: Boolean = true,
		bodyFresh9: BooleanArray? = null,
	) {
		val rAdjLatest = trackerPositionEstimator.rAdjLatest
		val hasRAdj = rAdjLatest[2].isFinite() &&
			rAdjLatest[5].isFinite() &&
			rAdjLatest[8].isFinite() &&
			(rAdjLatest[2] != 0.0 || rAdjLatest[5] != 0.0 || rAdjLatest[8] != 0.0)
		val rawSource = qRaw9 ?: qImu9
		var anyBodyFresh = false
		for (k in 0 until NUM_IMUS) {
			val rawOk = k < rawSource.size && isFiniteNonZeroQuat(rawSource[k])
			val adjOk = k < qImu9.size && isFiniteNonZeroQuat(qImu9[k])
			val freshK = (bodyFresh9 == null || (k < bodyFresh9.size && bodyFresh9[k])) &&
				(k >= rawSource.size || rawOk) &&
				(k >= qImu9.size || adjOk)
			sdFresh[k] = freshK
			if (freshK) anyBodyFresh = true
			val qr = if (rawOk) rawSource[k] else Quaternion.IDENTITY
			sdRawQx[k] = qr.x.toDouble()
			sdRawQy[k] = qr.y.toDouble()
			sdRawQz[k] = qr.z.toDouble()
			sdRawQw[k] = qr.w.toDouble()
			val accRaw = if (aWorld27 != null && k * 3 + 2 < aWorld27.size) {
				val ax = aWorld27[k * 3 + 0]
				val ay = aWorld27[k * 3 + 1]
				val az = aWorld27[k * 3 + 2]
				if (ax.isFinite() && ay.isFinite() && az.isFinite()) sqrt(ax * ax + ay * ay + az * az) else 0.0
			} else if (trackerPositionEstimator.svfValid) {
				val af = trackerPositionEstimator.aF
				val ax = af[k * 3 + 0]
				val ay = af[k * 3 + 1]
				val az = af[k * 3 + 2]
				if (ax.isFinite() && ay.isFinite() && az.isFinite()) sqrt(ax * ax + ay * ay + az * az) else 0.0
			} else {
				0.0
			}
			sdAccNorm[k] = if (accRaw.isFinite()) accRaw else 0.0
			val rOff = k * 9
			val slotHasRAdj = hasRAdj &&
				rAdjLatest[rOff + 2].isFinite() &&
				rAdjLatest[rOff + 5].isFinite() &&
				rAdjLatest[rOff + 8].isFinite() &&
				(rAdjLatest[rOff + 2] != 0.0 || rAdjLatest[rOff + 5] != 0.0 || rAdjLatest[rOff + 8] != 0.0)
			if (slotHasRAdj) {
				val upY = rAdjLatest[rOff + 4]
				val yawDeg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(rAdjLatest, rOff)
				if (upY.isFinite() && yawDeg.isFinite()) {
					sdAdjUpY[k] = upY
					sdAdjYawDeg[k] = yawDeg
				} else {
					sdAdjUpY[k] = 1.0
					sdAdjYawDeg[k] = 0.0
					sdFresh[k] = false
				}
			} else if (adjOk) {
				IkMath.quatToMat3(qImu9[k], sdRAdjTmp, 0)
				val upY = sdRAdjTmp[4]
				val yawDeg = SeatedLyingDriftEstimator.verticalYawDegFromMat3(sdRAdjTmp, 0)
				if (upY.isFinite() && yawDeg.isFinite()) {
					sdAdjUpY[k] = upY
					sdAdjYawDeg[k] = yawDeg
				} else {
					sdAdjUpY[k] = 1.0
					sdAdjYawDeg[k] = 0.0
					sdFresh[k] = false
				}
			} else {
				sdAdjUpY[k] = 1.0
				sdAdjYawDeg[k] = 0.0
			}
		}

		val rHipY = sdAdjUpY[0]
		val rChY = sdAdjUpY[2]
		val rLthY = sdAdjUpY[3]
		val rRthY = sdAdjUpY[4]
		val rLshY = sdAdjUpY[5]
		val rRshY = sdAdjUpY[6]
		val hmdPoseFinite = isFiniteVec3(pHmd) && isFiniteNonZeroQuat(qHmd)
		val hmdLive = hmdFresh && !hmdStabilizing && hmdPoseFinite
		val safeDtS = if (dtS.isFinite()) dtS.coerceIn(0.0, 0.25) else 0.0
		if (hmdLive && sdFresh[IkDefaults.IMU_CHEST] && IkDefaults.IMU_CHEST < qImu9.size) {
			val hx = qHmd.x.toDouble()
			val hy = qHmd.y.toDouble()
			val hz = qHmd.z.toDouble()
			val hw = qHmd.w.toDouble()
			val hfx = -2.0 * (hx * hz + hw * hy)
			val hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
			val cq = qImu9[IkDefaults.IMU_CHEST]
			val cx = cq.x.toDouble()
			val cy = cq.y.toDouble()
			val cz = cq.z.toDouble()
			val cw = cq.w.toDouble()
			val cfx = -2.0 * (cx * cz + cw * cy)
			val cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
			val gazeNow = if (hfx * hfx + hfz * hfz >= 0.03 && cfx * cfx + cfz * cfz >= 0.03) {
				val hmdYaw = atan2(-hfx, -hfz) * RAD_TO_DEG
				val chRawYaw = atan2(-cfx, -cfz) * RAD_TO_DEG
				lastHmdYawDeg = hmdYaw
				lastChRawYawDeg = chRawYaw
				val appChest = appliedYawRad[IkDefaults.IMU_CHEST].toDouble() * RAD_TO_DEG
				val onChestRaw = onlineAppliedYawDeg[IkDefaults.IMU_CHEST]
				val onChest = if (onChestRaw.isFinite()) onChestRaw else appChest
				abs(wrapDeg(hmdYaw - (chRawYaw + appChest))) > BG_GAZE_THRESH_DEG ||
					abs(wrapDeg(hmdYaw - (chRawYaw + onChest))) > BG_GAZE_THRESH_DEG
			} else {
				lastHmdYawDeg = Double.NaN
				lastChRawYawDeg = Double.NaN
				true
			}
			if (gazeNow) {
				liveSidewaysGazeHoldS = BG_GAZE_HOLD_S
				liveSidewaysGazeActive = true
			} else {
				liveSidewaysGazeHoldS = max(0.0, liveSidewaysGazeHoldS - safeDtS)
				liveSidewaysGazeActive = (liveSidewaysGazeHoldS > 0.0)
			}
		} else if (!hmdLive) {
			lastHmdYawDeg = Double.NaN
			lastChRawYawDeg = Double.NaN
			liveSidewaysGazeHoldS = 0.0
			liveSidewaysGazeActive = false
			bgSidewaysGazeHoldS = 0.0
			bgSidewaysGazeActive = false
		}
		val allBodyFresh = sdFresh[0] &&
			(!hasWaist || sdFresh[1]) &&
			sdFresh[2] &&
			sdFresh[3] &&
			sdFresh[4] &&
			sdFresh[5] &&
			sdFresh[6]
		val bodyUprightNow = isBodyUprightByImus(rChY, rHipY, rLthY, rRthY, rLshY, rRshY)
		if (anyBodyFresh && safeDtS > 0.0) {
			if (!bodyUprightNow) {
				bodyNonUprightAccumS = min(10.0, bodyNonUprightAccumS + safeDtS)
			} else {
				bodyNonUprightAccumS = 0.0
			}
		}

		val seatedByRing25 = (ring25ReadyForHold && recentPostureHold) ||
			(hasEvaluatedSinceReset && lastUprightFrac < UPRIGHT_FRAC_MIN)
		val inSeatedMode = !pausedForCalibration &&
			if (hmdLive) {
				seatedByRing25
			} else {
				bodyNonUprightAccumS >= 2.0 || (seatedByRing25 && !bodyUprightNow)
			}

		stepSeatedDriftAndApply(
			dtS = safeDtS,
			inSeatedMode = inSeatedMode,
			hasSeparateWaist = hasWaist,
			hasLeft = hasLeftArm,
			hasRight = hasRightArm,
			anyFresh = anyBodyFresh,
		)

		if (!hmdLive || !dtS.isFinite()) {
			liveUprightNow = false
			bgFusionActive = false
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			return
		}
		if (!pausedForCalibration) elapsedSinceResetS += safeDtS
		updateStandingHmdY(
			pHmd.x,
			pHmd.y,
			pHmd.z,
			qHmd.x,
			qHmd.y,
			qHmd.z,
			qHmd.w,
			rHipY,
			rChY,
			rLthY,
			rRthY,
			rLshY,
			rRshY,
			dtS,
		)
		liveUprightNow = allBodyFresh && isUprightPosture(pHmd.y.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY)
		if (push5Hz) {
			val safeQ7 = if (isFiniteNonZeroQuat(qImu9[7])) qImu9[7] else Quaternion.IDENTITY
			val safeQ8 = if (isFiniteNonZeroQuat(qImu9[8])) qImu9[8] else Quaternion.IDENTITY
			val safePL = if (isFiniteVec3(pLHand)) pLHand else pHmd
			val safeQL = if (isFiniteNonZeroQuat(qLHand)) qLHand else Quaternion.IDENTITY
			val safePR = if (isFiniteVec3(pRHand)) pRHand else pHmd
			val safeQR = if (isFiniteNonZeroQuat(qRHand)) qRHand else Quaternion.IDENTITY
			push5HzFrame(
				qImu9[0], qImu9[1], qImu9[2], qImu9[3], qImu9[4], qImu9[5], qImu9[6], safeQ7, safeQ8,
				pHmd, qHmd, safePL, safeQL, safePR, safeQR,
			)
		}
		if (push25Hz && trackerPositionEstimator.svfValid) {
			val acx = trackerPositionEstimator.aF[2 * 3 + 0]
			val acy = trackerPositionEstimator.aF[2 * 3 + 1]
			val acz = trackerPositionEstimator.aF[2 * 3 + 2]
			if (acx.isFinite() && acy.isFinite() && acz.isFinite()) {
				val acMag = sqrt(acx * acx + acy * acy + acz * acz)
				val upright = isUprightPosture(pHmd.y.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY) &&
					(acMag <= 3.2) &&
					(abs(acy) <= 2.8)
				push25HzSvfFrame(
					trackerPositionEstimator.aF,
					trackerPositionEstimator.kF,
					trackerPositionEstimator.ahF,
					upright,
					trackerPositionEstimator.hmdInstOmegaDegS,
					trackerPositionEstimator.svfUsableSlotMask and optical6DofMask.inv(),
				)
			}
		}
		stepMheDt(dtS)
	}

	private fun isUprightPosture(
		phY: Double,
		rChY: Double,
		rHipY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
	): Boolean {
		if (!phY.isFinite() || !rChY.isFinite() || !rHipY.isFinite()) return false
		val expectedEyeH = trackerPositionEstimator.getExpectedEyeHeightM()
		if (phY < yStandM - 0.22 * expectedEyeH || rChY < 0.78 || rHipY < 0.78) return false
		val bothLegs = (min(rLthY, rRthY) >= 0.65) && (max(rLshY, rRshY) >= 0.45)
		val oneLegStance = (phY >= yStandM - 0.12 * expectedEyeH) &&
			((rLthY >= 0.80 && rLshY >= 0.65) || (rRthY >= 0.80 && rRshY >= 0.65))
		return bothLegs || oneLegStance
	}

	private fun isFreshPacket(tracker: Tracker, nowNs: Long): Boolean {
		val ldt = tracker.lastDataTickNs
		return ldt <= 0L || (nowNs - ldt) * 1e-6 <= IkDefaults.hardPacketAgeMs(tracker)
	}

	private fun updateStandingHmdY(
		phX: Float,
		phY: Float,
		phZ: Float,
		qhX: Float,
		qhY: Float,
		qhZ: Float,
		qhW: Float,
		rHipY: Double,
		rChY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
		dtS: Double,
	) {
		val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
		if (!phX.isFinite() ||
			!phY.isFinite() ||
			!phZ.isFinite() ||
			!qhX.isFinite() ||
			!qhY.isFinite() ||
			!qhZ.isFinite() ||
			!qhW.isFinite() ||
			!qn2.isFinite() ||
			qn2 <= 1e-12f ||
			!dtS.isFinite()
		) {
			return
		}
		val dt = dtS.coerceIn(0.0, 0.5)
		hmdMoveClockS += dt
		var anchorMovedThisTick = false
		if (!hasHmdStandAnchor) {
			hmdStandAnchorPos[0] = phX
			hmdStandAnchorPos[1] = phY
			hmdStandAnchorPos[2] = phZ
			hmdStandAnchorQ[0] = qhX
			hmdStandAnchorQ[1] = qhY
			hmdStandAnchorQ[2] = qhZ
			hmdStandAnchorQ[3] = qhW
			hasHmdStandAnchor = true
		} else {
			val dx = (phX - hmdStandAnchorPos[0]).toDouble()
			val dy = (phY - hmdStandAnchorPos[1]).toDouble()
			val dz = (phZ - hmdStandAnchorPos[2]).toDouble()
			val dist = sqrt(dx * dx + dy * dy + dz * dz)
			val n0 = sqrt(qn2.toDouble())
			val n1 = sqrt(
				(
					hmdStandAnchorQ[0] *
						hmdStandAnchorQ[0] +
						hmdStandAnchorQ[1] *
						hmdStandAnchorQ[1] +
						hmdStandAnchorQ[2] *
						hmdStandAnchorQ[2] +
						hmdStandAnchorQ[3] *
						hmdStandAnchorQ[3]
					).toDouble(),
			)
			val inv = if (n0 > 1e-8 && n1 > 1e-8) 1.0 / (n0 * n1) else 1.0
			val dot = abs(
				(
					qhX *
						hmdStandAnchorQ[0] +
						qhY *
						hmdStandAnchorQ[1] +
						qhZ *
						hmdStandAnchorQ[2] +
						qhW *
						hmdStandAnchorQ[3]
					).toDouble() *
					inv,
			).coerceIn(0.0, 1.0)
			val angDeg = 2.0 * acos(dot) * RAD_TO_DEG
			if (dist > 0.002 || angDeg > 0.5) {
				hmdStandAnchorPos[0] = phX
				hmdStandAnchorPos[1] = phY
				hmdStandAnchorPos[2] = phZ
				hmdStandAnchorQ[0] = qhX
				hmdStandAnchorQ[1] = qhY
				hmdStandAnchorQ[2] = qhZ
				hmdStandAnchorQ[3] = qhW
				lastHmdMoveClockS = hmdMoveClockS
				anchorMovedThisTick = true
			}
		}
		val hmdMovedRecently = (hmdMoveClockS - lastHmdMoveClockS) <= 2.0
		val hmdMovingNow = (hmdMoveClockS - lastHmdMoveClockS) <= 0.60
		val expectedEyeH = trackerPositionEstimator.getExpectedEyeHeightM()
		val phYD = phY.toDouble()
		val hmdPosValid = phY.isFinite() &&
			(phX * phX + phY * phY + phZ * phZ > 1e-6f) &&
			(phY > 0.8f || hmdMovedRecently)
		val strictUpright = (rChY > 0.90 && rHipY > 0.90 && rLthY > 0.88 && rRthY > 0.88 && rLshY > 0.80 && rRshY > 0.80)
		val veryUpright = (rChY > 0.94 && rHipY > 0.94 && rLthY > 0.94 && rRthY > 0.94 && rLshY > 0.85 && rRshY > 0.85)

		if (hmdPosValid && !lastHmdOffHead && veryUpright) {
			if (yStandSamples < 50) {
				if ((yStandSamples < 5 && phY > 0.8f) || hmdMovedRecently) {
					yStandM = if (yStandSamples == 0) phYD else 0.9 * yStandM + 0.1 * phYD
					yStandSamples++
				}
			} else if (hmdMovedRecently && phYD >= yStandM - 0.12 * expectedEyeH) {
				val alpha = (1.0 - exp(-dt / 15.0)).coerceIn(0.0, 0.05)
				yStandM += alpha * (phYD - yStandM)
			}
		}

		// Sustained step-shift re-anchor (e.g. mid-session +-50 cm floor jump while worn & upright)
		if (yStandSamples >= 5) {
			if (!hmdPosValid || !strictUpright || lastHmdOffHead || abs(phYD - yStandM) <= 0.12 * expectedEyeH) {
				resetYStepCandidate()
			} else if (!hmdMovingNow) {
				if (hmdMoveClockS - lastHmdMoveClockS > 1.0) {
					resetYStepCandidate()
				}
			} else if (veryUpright) {
				if (yStepCount > 0 && abs(phYD - yStepSumY / yStepCount) > 0.12) {
					yStepDwellS = dt
					yStepSumY = phYD
					yStepCount = 1
					yStepDistinctMoves = if (anchorMovedThisTick) 1 else 0
				} else {
					yStepDwellS += dt
					yStepSumY += phYD
					yStepCount++
					if (anchorMovedThisTick) {
						yStepDistinctMoves++
					}
				}
				if (yStepDwellS >= 2.5 && yStepDistinctMoves >= 2 && yStepCount > 0) {
					yStandM = yStepSumY / yStepCount
					yStandSamples = max(yStandSamples, 50)
					resetYStepCandidate()
				}
			}
		} else {
			resetYStepCandidate()
		}
	}

	private fun push5HzFrame(
		q0: Quaternion,
		q1: Quaternion,
		q2: Quaternion,
		q3: Quaternion,
		q4: Quaternion,
		q5: Quaternion,
		q6: Quaternion,
		q7: Quaternion,
		q8: Quaternion,
		pH: Vector3,
		qH: Quaternion,
		pL: Vector3,
		qL: Quaternion,
		pR: Vector3,
		qR: Quaternion,
	) {
		if (!isFiniteVec3(pH) ||
			!isFiniteNonZeroQuat(qH) ||
			!isFiniteNonZeroQuat(q0) ||
			!isFiniteNonZeroQuat(q1) ||
			!isFiniteNonZeroQuat(q2) ||
			!isFiniteNonZeroQuat(q3) ||
			!isFiniteNonZeroQuat(q4) ||
			!isFiniteNonZeroQuat(q5) ||
			!isFiniteNonZeroQuat(q6) ||
			!isFiniteNonZeroQuat(q7) ||
			!isFiniteNonZeroQuat(q8)
		) {
			return
		}
		val safePL = if (isFiniteVec3(pL)) pL else pH
		val safeQL = if (isFiniteNonZeroQuat(qL)) qL else Quaternion.IDENTITY
		val safePR = if (isFiniteVec3(pR)) pR else pH
		val safeQR = if (isFiniteNonZeroQuat(qR)) qR else Quaternion.IDENTITY
		synchronized(ringLock) {
			val slot = ring5Write % RING_5HZ_CAP
			val qOff = slot * NUM_IMUS * 4
			putQuat(ringQ5, qOff + 0, q0)
			putQuat(ringQ5, qOff + 4, q1)
			putQuat(ringQ5, qOff + 8, q2)
			putQuat(ringQ5, qOff + 12, q3)
			putQuat(ringQ5, qOff + 16, q4)
			putQuat(ringQ5, qOff + 20, q5)
			putQuat(ringQ5, qOff + 24, q6)
			putQuat(ringQ5, qOff + 28, q7)
			putQuat(ringQ5, qOff + 32, q8)

			val vOff = slot * 21
			putPose(ringV5, vOff + 0, pH, qH)
			putPose(ringV5, vOff + 7, safePL, safeQL)
			putPose(ringV5, vOff + 14, safePR, safeQR)

			if (!hasPrev5HzMotionSample) {
				System.arraycopy(ringQ5, qOff, prev5HzQ, 0, NUM_IMUS * 4)
				prev5HzHmdPos[0] = pH.x
				prev5HzHmdPos[1] = pH.y
				prev5HzHmdPos[2] = pH.z
				hasPrev5HzMotionSample = true
				motionSinceLastInfer = true
			} else if (!motionSinceLastInfer) {
				var moved = abs(pH.x - prev5HzHmdPos[0]) > 0.005f ||
					abs(pH.y - prev5HzHmdPos[1]) > 0.005f ||
					abs(pH.z - prev5HzHmdPos[2]) > 0.005f
				if (!moved) {
					for (i in 0 until NUM_IMUS) {
						val o = i * 4
						val dot = abs(
							ringQ5[qOff + o] *
								prev5HzQ[o] +
								ringQ5[qOff + o + 1] *
								prev5HzQ[o + 1] +
								ringQ5[qOff + o + 2] *
								prev5HzQ[o + 2] +
								ringQ5[qOff + o + 3] *
								prev5HzQ[o + 3],
						)
						// cos(0.5 * 0.6 deg) ~ 0.999986 -> 1 - |dot| > 1.4e-5 catches > 0.6 deg rotation
						if (1f - dot > 1.4e-5f) {
							moved = true
							break
						}
					}
				}
				if (moved) {
					motionSinceLastInfer = true
				}
				System.arraycopy(ringQ5, qOff, prev5HzQ, 0, NUM_IMUS * 4)
				prev5HzHmdPos[0] = pH.x
				prev5HzHmdPos[1] = pH.y
				prev5HzHmdPos[2] = pH.z
			} else {
				System.arraycopy(ringQ5, qOff, prev5HzQ, 0, NUM_IMUS * 4)
				prev5HzHmdPos[0] = pH.x
				prev5HzHmdPos[1] = pH.y
				prev5HzHmdPos[2] = pH.z
			}

			ring5Write++
			monotonic5HzTicks++
			if (ring5Count < RING_5HZ_CAP) ring5Count++
			if (ring5Count >= 25 && (ring5Write % 5) == 0) {
				val firstSlot5 = ((ring5Write - ring5Count) % RING_5HZ_CAP + RING_5HZ_CAP) % RING_5HZ_CAP
				val start25 = ((ring25Write - ring25Count) % RING_25HZ_CAP + RING_25HZ_CAP) % RING_25HZ_CAP
				lastHmdOffHead = isHmdOffHeadRing(firstSlot5, ring5Count, start25, ring25Count)
			}
		}
	}

	private fun push25HzSvfFrame(
		af: DoubleArray,
		kf: DoubleArray,
		ahf: DoubleArray,
		upright: Boolean,
		hmdOmegaDegS: Double = 0.0,
		slotMask: Int = 0x3FF,
	) {
		for (i in 0 until 27) if (!af[i].isFinite()) return
		for (i in 0 until 81) if (!kf[i].isFinite()) return
		for (i in 0 until 3) if (!ahf[i].isFinite()) return
		val safeOmega = if (hmdOmegaDegS.isFinite()) hmdOmegaDegS else 0.0
		val enteredRecentHold = synchronized(ringLock) {
			var entered = false
			val slot = ring25Write % RING_25HZ_CAP
			System.arraycopy(af, 0, ringAf, slot * 27, 27)
			System.arraycopy(kf, 0, ringKf, slot * 81, 81)
			val rLatest = trackerPositionEstimator.rAdjLatest
			val fwdBase = slot * 4
			for (tIdx in 0 until 2) {
				val j = IkDefaults.IMU_L_THIGH + tIdx
				val fx = -rLatest[j * 9 + 2]
				val fz = -rLatest[j * 9 + 8]
				val fn = sqrt(fx * fx + fz * fz)
				if (fn.isFinite() && fn > 1e-4) {
					ringFwd25[fwdBase + tIdx * 2 + 0] = fx / fn
					ringFwd25[fwdBase + tIdx * 2 + 1] = fz / fn
				} else {
					ringFwd25[fwdBase + tIdx * 2 + 0] = 0.0
					ringFwd25[fwdBase + tIdx * 2 + 1] = -1.0
				}
			}
			System.arraycopy(ahf, 0, ringAhf, slot * 3, 3)
			System.arraycopy(trackerPositionEstimator.aComCh, 0, ringAComCh, slot * 3, 3)
			System.arraycopy(trackerPositionEstimator.kComCh, 0, ringKComCh, slot * 9, 9)
			System.arraycopy(trackerPositionEstimator.ahCom, 0, ringAhCom, slot * 3, 3)
			ringUp[slot] = upright
			ringWh[slot] = safeOmega
			ringComOk[slot] = trackerPositionEstimator.comValid
			ring25SlotMask[slot] = slotMask
			ring25Write++
			if (ring25Count < RING_25HZ_CAP) ring25Count++
			if (!ring25ReadyForHold && ring25Count >= RECENT_POSTURE_25HZ_FRAMES) {
				ring25ReadyForHold = true
			}

			// Symmetric tau = 1.5 s uprightness EMA (~2 Hz): immediately freeze/release posture HOLD
			// without waiting for the 30 s boxcar or next 3.5 s worker cycle.
			if (ring25Count >= RECENT_POSTURE_25HZ_FRAMES && (ring25Write % 12 == 0)) {
				val uEma = uprightEmaRing25(ringUp, ring25Write, ring25Count)
				lastUprightFrac = uEma
				if (uEma < UPRIGHT_FRAC_MIN) {
					if (!recentPostureHold && !pausedForCalibration) {
						lastWorkerInferMs = 0.0
						entered = true
					}
					recentPostureHold = true
					lastSvfBandOk = false
					if (!pausedForCalibration) {
						synchronized(applyStateLock) {
							System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
						}
						publishControlLocked()
					}
				} else {
					recentPostureHold = false
				}
				publishCouplingLocked(
					svfInfo = null,
					svfTestInfo = null,
					svfBandOk = lastSvfBandOk,
					calLockedVal = calLocked,
					pausedPostureVal = pausedForCalibration || recentPostureHold || (uEma < UPRIGHT_FRAC_MIN),
					sidewaysGazeVal = liveCoupling.sidewaysGaze,
					preserveInfo = true,
				)
			}

			// Track sustained non-upright (>= 15 s crouch/sit/lie) -> upright transitions (~2 Hz, < 0.2 us/s)
			if (ring25Count >= 75 && (ring25Write % 12 == 0)) {
				var nUp75 = 0
				val base25 = ring25Write - 75 + RING_25HZ_CAP * 16
				for (i in 0 until 75) {
					if (ringUp[(base25 + i) % RING_25HZ_CAP]) nUp75++
				}
				val frac3s = nUp75 / 75.0
				if (frac3s < 0.20) {
					nonUprightAccumS += 12.0 * SAMPLE_DT_25
					if (nonUprightAccumS >= SUSTAINED_NON_UPRIGHT_MIN_S) {
						hadNonUprightStretch = true
						lastNonUpDurS = nonUprightAccumS
						standSeenClockS = Double.NaN
						publishControlLocked()
					}
				} else if (frac3s >= 0.80) {
					nonUprightAccumS = 0.0
					if (hadNonUprightStretch && standSeenClockS.isNaN()) {
						standSeenClockS = monotonic5HzTicks * SAMPLE_DT_5
					}
				}
			}
			entered
		}
		if (enteredRecentHold) {
			lastSnapshot = buildSnapshot()
		}
	}

	private fun putQuat(arr: FloatArray, off: Int, q: Quaternion) {
		arr[off + 0] = q.x
		arr[off + 1] = q.y
		arr[off + 2] = q.z
		arr[off + 3] = q.w
	}

	private fun putPose(arr: FloatArray, off: Int, p: Vector3, q: Quaternion) {
		arr[off + 0] = p.x
		arr[off + 1] = p.y
		arr[off + 2] = p.z
		arr[off + 3] = q.x
		arr[off + 4] = q.y
		arr[off + 5] = q.z
		arr[off + 6] = q.w
	}

	/**
	 * Executes one background inference + SVF4 fusion pass (called by `AutoHeading-Worker` or directly in tests).
	 * Returns in `0.0 ms` without touching the neural net whenever the user is non-upright
	 * (`uprightFrac < 0.45`) or stationary since the last evaluated pose.
	 */
	fun runInferenceCycleOnce(
		paceSliceNs: Long = 0L,
		allowStationarySkip: Boolean = false,
	): HeadingSnapshot {
		val model = net ?: return lastSnapshot
		synchronized(inferScratchLock) {
			val tLen: Int
			val genStart: Int
			val n25: Int
			val fullN25Snap: Int
			val upEmaSnap: Double
			val hadMotion: Boolean
			val evalDoneSnap: Boolean
			val nowRingSnapS: Double
			val standSeenSnapS: Double
			val lastNonUpSnapS: Double
			val dropWaistSnap: Boolean
			val dropLeftArmSnap: Boolean
			val dropRightArmSnap: Boolean
			val optMaskSnap: Int
			val snapHasOmYc: Boolean

			synchronized(ringLock) {
				if (!enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
					val snap = buildSnapshotLocked()
					lastSnapshot = snap
					return snap
				}
				tLen = ring5Count
				genStart = ring5Gen
				if (tLen < MIN_5HZ_FRAMES) {
					val snap = buildSnapshotLocked()
					lastSnapshot = snap
					return snap
				}
				val start5 = (ring5Write - tLen + RING_5HZ_CAP * 16) % RING_5HZ_CAP
				for (i in 0 until tLen) {
					val s = (start5 + i) % RING_5HZ_CAP
					System.arraycopy(ringQ5, s * 36, wsQ, i * 36, 36)
					System.arraycopy(ringV5, s * 21, wsV, i * 21, 21)
				}

				nowRingSnapS = monotonic5HzTicks * SAMPLE_DT_5
				standSeenSnapS = standSeenClockS
				val timeSinceUpSnapS = if (!standSeenSnapS.isNaN()) max(0.0, nowRingSnapS - standSeenSnapS) else 999.0
				// Post-sit fast SVF4 tail mode: right after standing up (<= 30 s while sitting frames remain in ring),
				// once >= 6 s of upright frames exist, slice only the post-sit suffix directly out of the 25 Hz ring
				// without overwriting the symmetric tau = 1.5 s uprightness EMA.
				val fullN25 = ring25Count
				fullN25Snap = fullN25
				upEmaSnap = if (fullN25 >= 25) uprightEmaRing25(ringUp, ring25Write, fullN25) else Double.NaN
				var copyN25 = fullN25
				if (!standSeenSnapS.isNaN() && timeSinceUpSnapS <= 30.0 && fullN25 >= POST_SIT_MIN_25HZ_FRAMES) {
					val postLen25 = min(fullN25, ((timeSinceUpSnapS + 2.0) * SAMPLE_HZ_25).toInt())
					if (postLen25 in POST_SIT_MIN_25HZ_FRAMES until fullN25) {
						val tailStart25 = (ring25Write - postLen25 + RING_25HZ_CAP * 16) % RING_25HZ_CAP
						var nUpTail = 0
						for (i in 0 until postLen25) {
							if (ringUp[(tailStart25 + i) % RING_25HZ_CAP]) nUpTail++
						}
						val tailUpFrac = nUpTail.toDouble() / postLen25
						if (tailUpFrac >= 0.70) {
							copyN25 = postLen25
						}
					}
				}
				n25 = copyN25
				val start25 = (ring25Write - copyN25 + RING_25HZ_CAP * 16) % RING_25HZ_CAP
				for (i in 0 until copyN25) {
					val s = (start25 + i) % RING_25HZ_CAP
					System.arraycopy(ringAf, s * 27, wsAf, i * 27, 27)
					System.arraycopy(ringKf, s * 81, wsKf, i * 81, 81)
					System.arraycopy(ringFwd25, s * 4, wsFwd25, i * 4, 4)
					System.arraycopy(ringAhf, s * 3, wsAhf, i * 3, 3)
					System.arraycopy(ringAComCh, s * 3, wsAComCh, i * 3, 3)
					System.arraycopy(ringKComCh, s * 9, wsKComCh, i * 9, 9)
					System.arraycopy(ringAhCom, s * 3, wsAhCom, i * 3, 3)
					wsUp[i] = ringUp[s]
					wsWh[i] = ringWh[s]
					wsComOk[i] = ringComOk[s]
					wsSlotMask[i] = ring25SlotMask[s]
				}
				hadMotion = motionSinceLastInfer
				evalDoneSnap = hasEvaluatedSinceReset
				lastNonUpSnapS = lastNonUpDurS
				dropWaistSnap = !hasWaist
				dropLeftArmSnap = !hasLeftArm
				dropRightArmSnap = !hasRightArm
				optMaskSnap = optical6DofMask
				snapHasOmYc = hasOmYc
				if (snapHasOmYc) {
					System.arraycopy(omYcRad7, 0, wsOmYcRad7, 0, 7)
				}
			}

			val timeSinceUprightS = if (!standSeenSnapS.isNaN()) max(0.0, nowRingSnapS - standSeenSnapS) else 999.0

			// Pre-inference fast upright gate (< 0.02 ms): non-upright postures HOLD appliedYawDeg (zero slew)!
			val effN25 = n25
			val upFrac = if (fullN25Snap >= 25) {
				upEmaSnap
			} else {
				estimateUprightFrom5Hz(wsQ, wsV, tLen)
			}

			// Evaluate HMD-off-head before upright return so lastHmdOffHead cannot stay latched on height shifts
			val hmdOffHead = isHmdOffHead(wsQ, wsV, tLen, wsAf, wsAhf, effN25)

			if (upFrac < UPRIGHT_FRAC_MIN || hmdOffHead) {
				synchronized(ringLock) {
					if (genStart != ring5Gen || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
						return lastSnapshot
					}
					lastHmdOffHead = hmdOffHead
					synchronized(applyStateLock) {
						System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
					}
					lastUprightFrac = if (hmdOffHead) 0.0 else upFrac
					lastSvfBandOk = false
					lastWorkerInferMs = 0.0
					publishControlLocked()
					publishCouplingLocked(null, null, false, calLocked, true, false)
					val snap = buildSnapshotLocked()
					lastSnapshot = snap
					return snap
				}
			}

			if (allowStationarySkip && evalDoneSnap && !hadMotion) {
				synchronized(ringLock) {
					if (genStart != ring5Gen || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
						return lastSnapshot
					}
					lastHmdOffHead = false
					// Freeze target at current online applied yaw when stationary so motionless periods have zero drift creep.
					synchronized(applyStateLock) {
						System.arraycopy(onlineAppliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
					}
					publishControlLocked()
					lastUprightFrac = upFrac
					lastWorkerInferMs = 0.0
					publishCouplingLocked(null, null, lastSvfBandOk, calLocked, recentPostureHold || upFrac < UPRIGHT_FRAC_MIN, liveCoupling.sidewaysGaze, preserveInfo = true)
					val snap = buildSnapshotLocked()
					lastSnapshot = snap
					return snap
				}
			}

			// Post-sit clean TinyOri tail crop: only after longer non-upright stretches (>= 75 s) so brief VR crouches
			// retain full 120 s context and sideways post-crouch head turns cannot spike TinyOri on a short tail.
			var effTLen = tLen
			if (!standSeenSnapS.isNaN() && lastNonUpSnapS >= SUSTAINED_5HZ_SIT_MIN_S && timeSinceUprightS < (RING_5HZ_CAP * SAMPLE_DT_5)) {
				val postLen5 = min(tLen, ((timeSinceUprightS + 2.0) * SAMPLE_HZ_5).toInt())
				if (postLen5 >= POST_SIT_MIN_5HZ_FRAMES && postLen5 < tLen) {
					val off5 = tLen - postLen5
					System.arraycopy(wsQ, off5 * 36, wsQ, 0, postLen5 * 36)
					System.arraycopy(wsV, off5 * 21, wsV, 0, postLen5 * 21)
					effTLen = postLen5
				}
			}

			val imuDropMask = if (dropLeftArmSnap || dropRightArmSnap) {
				wsImuDropMask.fill(false)
				wsImuDropMask[IkDefaults.IMU_L_UA] = dropLeftArmSnap
				wsImuDropMask[IkDefaults.IMU_R_UA] = dropRightArmSnap
				wsImuDropMask
			} else {
				null
			}

			if (ring5Gen != genStart || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
				return lastSnapshot
			}

			wsGenStart = genStart
			val t0 = System.nanoTime()
			val ori = model.infer(
				wsQ,
				wsV,
				effTLen,
				maskHmd = false,
				paceSliceNs = paceSliceNs,
				shouldAbort = wsAbortCheck,
				imuDropMask = imuDropMask,
				dropWaist = dropWaistSnap,
			)
			if (ring5Gen != genStart || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
				return lastSnapshot
			}

			// Fast early exit before 3x 750-frame SVF4/CoM ring passes when posture hold is already active,
			// strictly preserving the exact lastHmdOffHead = false side effect under ringLock.
			if (recentPostureHold) {
				synchronized(ringLock) {
					if (genStart != ring5Gen || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
						return lastSnapshot
					}
					lastHmdOffHead = false
					if (recentPostureHold) {
						return lastSnapshot
					}
				}
			}

			val tstAcRms: Double
			val rawEdge: RawEdgeYaws?
			val rawCom: ComAlignResult?
			var dChShifted = 0.0
			var dComShifted = 0.0
			if (effN25 >= 25) {
				trackerPositionEstimator.copyHeadingSnapshot(wsEdgesU6, wsUCh3)
				tstAcRms = burstTrimmedMaskAndAcRms(effN25, wsAf, wsUp)
				val effMask = if (wsBurstUseMb) wsMb else wsUp
				rawEdge = computeRawEdgeYaws(
					n25 = effN25,
					af = wsAf,
					kf = wsKf,
					ahf = wsAhf,
					up = effMask,
					edgesU6 = wsEdgesU6,
					uch = wsUCh3,
					dropWaist = dropWaistSnap,
					dropLeftArm = dropLeftArmSnap,
					dropRightArm = dropRightArmSnap,
					wh = wsWh,
					fwd25 = wsFwd25,
					slotMask25 = wsSlotMask,
				)
				rawCom = computeRawChestCoMYaw(effN25, effMask, wsUCh3)
				dChShifted = rawEdge.dCh
				dComShifted = rawCom.dRad
				if (snapHasOmYc) {
					val yc2 = wsOmYcRad7[IkDefaults.IMU_CHEST]
					if (yc2.isFinite() && yc2 != 0.0) {
						dChShifted = IkMath.wrapRad(dChShifted - yc2)
						if (rawCom.ok) {
							dComShifted = IkMath.wrapRad(dComShifted - yc2)
						}
					}
					for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
						val e = ed.index
						val p = ed.parent
						val c = ed.child
						val yp = if (p < 7 && wsOmYcRad7[p].isFinite()) wsOmYcRad7[p] else 0.0
						val yc = if (c < 7 && wsOmYcRad7[c].isFinite()) wsOmYcRad7[c] else 0.0
						val dyc = yc - yp
						if (dyc != 0.0) {
							rawEdge.dE[e] = IkMath.wrapRad(rawEdge.dE[e] - dyc)
						}
					}
				}
			} else {
				tstAcRms = 0.0
				rawEdge = null
				rawCom = null
			}
			val inferMs = (System.nanoTime() - t0) * 1e-6

			// Brief ringLock #2: lock/refine cal* baseline in [0..CAL_WINDOW_MAX_S] and snapshot scalars for off-lock solve.
			val nowRingS: Double
			val snapCalLocked: Boolean
			val snapInCalWindow: Boolean
			val snapCalChLocked: Boolean
			val snapCalChYaw: Double
			val snapCalChInfo: Double
			val snapCalAcRms: Double
			synchronized(ringLock) {
				if (genStart != ring5Gen || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) {
					return lastSnapshot
				}
				lastHmdOffHead = false
				if (recentPostureHold) {
					return lastSnapshot
				}

				nowRingS = monotonic5HzTicks * SAMPLE_DT_5
				val inCalWindow = !calLockedByMountOnly && !calibratedMountingMode && (elapsedSinceResetS <= CAL_WINDOW_MAX_S)
				if (inCalWindow && rawEdge != null && tstAcRms in 0.20..1.25) {
					if (!calLocked) {
						if (effN25 >= 250 && upFrac >= UPRIGHT_FRAC_MIN) {
							for (e in 0 until totalEdges) {
								if (!isEdgeActiveForTopology(e, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap)) continue
								if (rawEdge.infE[e] >= MIN_EDGE_INFO) {
									calEdgeYaw[e] = rawEdge.dE[e]
									calEdgeInfo[e] = rawEdge.infE[e]
									calEdgeLocked[e] = true
								}
							}
							if (rawEdge.infCh >= MIN_EDGE_INFO * 0.5) {
								calChYaw = 0.0
								calChInfo = rawEdge.infCh
								calChLocked = true
							}
							calAcRms = tstAcRms
							calLocked = true
							calN25Locked = effN25
						}
					} else {
						val canRefineEarly = (inCalWindow && calN25Locked < 650 && effN25 >= calN25Locked + 100)
						var anyUnlocked = !calChLocked
						if (!anyUnlocked) {
							for (e in 0 until totalEdges) {
								if (isEdgeActiveForTopology(e, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap) && !calEdgeLocked[e]) {
									anyUnlocked = true
									break
								}
							}
						}
						if (canRefineEarly || anyUnlocked) {
							for (e in 0 until totalEdges) {
								if (!isEdgeActiveForTopology(e, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap)) continue
								if ((!calEdgeLocked[e] || canRefineEarly) && rawEdge.infE[e] >= MIN_EDGE_INFO) {
									calEdgeYaw[e] = rawEdge.dE[e]
									calEdgeInfo[e] = rawEdge.infE[e]
									calEdgeLocked[e] = true
								}
							}
							if ((!calChLocked || canRefineEarly) && rawEdge.infCh >= MIN_EDGE_INFO * 0.5) {
								calChYaw = 0.0
								calChInfo = rawEdge.infCh
								calChLocked = true
							}
							if (canRefineEarly) {
								calAcRms = tstAcRms
								calN25Locked = effN25
							}
						}
					}
				} else if (!inCalWindow) {
					for (e in 0 until totalEdges) {
						// Never force-lock unexcited arm edges E6/E7 to 0.0 after CAL_WINDOW_MAX_S:
						// doing so exposes raw uncalibrated scapula/protraction bias (~13-22 deg).
						if (e == 6 || e == 7) continue
						if (!calEdgeLocked[e]) {
							calEdgeYaw[e] = 0.0
							calEdgeInfo[e] = 1000.0
							calEdgeLocked[e] = true
						}
					}
					if (!calChLocked) {
						calChYaw = 0.0
						calChInfo = 1000.0
						calChLocked = true
					}
					if (!calLocked) {
						calAcRms = 0.50
						calLocked = true
					}
				}

				snapCalLocked = calLocked
				snapInCalWindow = inCalWindow
				snapCalChLocked = calChLocked
				snapCalChYaw = calChYaw
				snapCalChInfo = calChInfo
				snapCalAcRms = calAcRms
				System.arraycopy(calEdgeLocked, 0, wsCalEdgeLocked, 0, totalEdges)
				System.arraycopy(calEdgeYaw, 0, wsCalEdgeYaw, 0, totalEdges)
				System.arraycopy(calEdgeInfo, 0, wsCalEdgeInfo, 0, totalEdges)
				System.arraycopy(lastSvfVetoClockS, 0, wsLastSvfVetoClockS, 0, NUM_IMUS)
				synchronized(applyStateLock) {
					System.arraycopy(onlineAppliedYawDeg, 0, wsCurApplied, 0, NUM_IMUS)
				}
			}

			// Heavy SVF4 factor graph + sideways gaze check + TinyOri fusion run COMPLETELY outside ringLock!
			val svf = if (rawEdge != null) {
				buildFactorGraphSvf4Result(
					dTst = rawEdge.dE,
					infTst = rawEdge.infE,
					rTst = rawEdge.rE,
					dChTst = dChShifted,
					infChTst = rawEdge.infCh,
					calLocked = snapCalLocked,
					calEdgeLocked = wsCalEdgeLocked,
					calEdgeYaw = wsCalEdgeYaw,
					calEdgeInfo = wsCalEdgeInfo,
					calChLocked = snapCalChLocked,
					calChYaw = snapCalChYaw,
					calChInfo = snapCalChInfo,
					upFrac = upFrac,
					tstAcRms = tstAcRms,
					dropWaist = dropWaistSnap,
					dropLeftArm = dropLeftArmSnap,
					dropRightArm = dropRightArmSnap,
					dChComRad = dComShifted,
					infChCom = rawCom?.inf ?: 0.0,
					rChCom = rawCom?.r ?: 0.0,
					chComOk = rawCom?.ok ?: false,
					inCalWindow = snapInCalWindow,
				)
			} else {
				Svf4HeadingResult(DoubleArray(NUM_IMUS), BooleanArray(NUM_IMUS), DoubleArray(NUM_IMUS), 0.0, 0.0, 0.0, 0.0)
			}

			val sidewaysGazeActive = hasSidewaysGazeInWindow(wsQ, wsV, effTLen, wsCurApplied[IkDefaults.IMU_CHEST])
			val effCalAc = if (snapCalLocked) snapCalAcRms else svf.tstAcRms
			val svfBandActive = (effCalAc in 0.20..1.25) && (svf.tstAcRms in 0.20..1.25) && (svf.meanEdgeR >= 0.85)
			edgeLocalOpposeBuf.fill(false)
			if (svfBandActive) {
				for (k in 0 until NUM_IMUS) {
					val infK = if (k == IkDefaults.IMU_CHEST) max(svf.nodeInfo[k], svf.chInfo) else svf.nodeInfo[k]
					val accValidK = svf.maskObs[k] && (infK >= MIN_EDGE_INFO)
					if (accValidK) {
						val gapDeg = abs(wrapDeg(ori.corObsDeg[k] - svf.corObsDeg[k]))
						if (gapDeg > 8.0) {
							val isExtremeOpp = gapDeg > 25.0 || ((ori.corObsDeg[k] * svf.corObsDeg[k] < 0.0) && gapDeg > 16.0)
							if (!sidewaysGazeActive || isExtremeOpp) {
								wsLastSvfVetoClockS[k] = nowRingS
							}
						} else {
							wsLastSvfVetoClockS[k] = -1e9
						}
					}
				}
				// Preserve local edge-relative SVF4 veto even behind a weakly-excited or masked node without blaming CHEST on torso chords.
				// Shield moderate/same-sign 90 s veto latch during sustained sideways gaze (> 25 deg |HMD - CHEST|),
				// while keeping the instantaneous single-cycle edgeLocalOppose guard active on the current step.
				for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
					if (!isEdgeActiveForTopology(ed.index, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap)) continue
					if (ed.index == IkDefaults.EDGE_HIP_CHEST_DIRECT && !dropWaistSnap && svf.edgeOk[0]) continue
					if (ed.index < svf.edgeOk.size && svf.edgeOk[ed.index]) {
						val oppNode = when (ed.index) {
							IkDefaults.EDGE_HIP_CHEST_DIRECT -> IkDefaults.IMU_HIP
							1 -> IkDefaults.IMU_WAIST
							else -> ed.child
						}
						val relOri = wrapDeg(ori.corObsDeg[ed.child] - ori.corObsDeg[ed.parent])
						val relSvf = wrapDeg(svf.dNetRad[ed.index] * RAD_TO_DEG)
						val relGap = abs(wrapDeg(relOri - relSvf))
						if (relGap > 8.0) {
							edgeLocalOpposeBuf[oppNode] = true
							val isExtremeRel = relGap > 25.0 || ((relOri * relSvf < 0.0) && relGap > 16.0)
							if (!sidewaysGazeActive || isExtremeRel) {
								wsLastSvfVetoClockS[oppNode] = nowRingS
							}
						} else if (!svf.maskObs[oppNode] && abs(ori.corObsDeg[oppNode]) <= 8.0) {
							wsLastSvfVetoClockS[oppNode] = -1e9
						}
					}
				}
			}
			for (k in 0 until NUM_IMUS) {
				recentSvfVetoBuf[k] = (nowRingS - wsLastSvfVetoClockS[k]) <= 90.0
			}

			synchronized(applyStateLock) {
				System.arraycopy(onlineAppliedYawDeg, 0, wsCurApplied, 0, NUM_IMUS)
			}
			val fused = fuseSvf4AndTinyOri(
				svf = svf,
				ori = ori,
				upFrac = upFrac,
				calAcRms = effCalAc,
				tstAcRms = svf.tstAcRms,
				calLocked = snapCalLocked,
				recentSvfVeto = recentSvfVetoBuf,
				timeSinceUprightS = timeSinceUprightS,
				edgeLocalOppose = edgeLocalOpposeBuf,
				dropWaist = dropWaistSnap,
				dropLeftArm = dropLeftArmSnap,
				dropRightArm = dropRightArmSnap,
				appliedYawDeg = wsCurApplied,
				sidewaysGazeActive = sidewaysGazeActive,
				strapAllGreen = trackerPositionEstimator.isTorsoLegAllGreen(),
			)
			if (dropLeftArmSnap) fused.fusSafeDeg[IkDefaults.IMU_L_UA] = 0.0
			if (dropRightArmSnap) fused.fusSafeDeg[IkDefaults.IMU_R_UA] = 0.0
			if (dropWaistSnap) fused.fusSafeDeg[IkDefaults.IMU_WAIST] = fused.fusSafeDeg[IkDefaults.IMU_HIP]
			if (optMaskSnap != 0) {
				for (k in 0 until NUM_IMUS) {
					if ((optMaskSnap and (1 shl k)) != 0) fused.fusSafeDeg[k] = 0.0
				}
			}

			// Continuous C1 confidence-and-innovation-scaled slew gate (retires binary POST_SIT_BURST timer):
			// per-tracker flag enables smooth 0.50..1.50 deg/s MHE slew proportional to SVF4 confidence and error.
			val burstFlags = BooleanArray(NUM_IMUS)
			if (snapCalLocked && fused.svfBandOk) {
				for (k in 0 until NUM_IMUS) {
					if ((optMaskSnap and (1 shl k)) != 0) continue
					val infK = if (k == IkDefaults.IMU_CHEST) max(svf.nodeInfo[k], svf.chInfo) else svf.nodeInfo[k]
					val tstInfK = if (k == IkDefaults.IMU_CHEST) max(svf.testNodeInfo[k], svf.chInfo) else svf.testNodeInfo[k]
					val confSvf = smoothstep(300.0, 440.0, infK) * smoothstep(280.0, 420.0, tstInfK)
					if (svf.maskObs[k] && confSvf > 0.0) {
						burstFlags[k] = true
					}
				}
				if (dropWaistSnap) burstFlags[IkDefaults.IMU_WAIST] = burstFlags[IkDefaults.IMU_HIP]
				if (dropLeftArmSnap) burstFlags[IkDefaults.IMU_L_UA] = false
				if (dropRightArmSnap) burstFlags[IkDefaults.IMU_R_UA] = false
				if (optMaskSnap != 0) {
					for (k in 0 until NUM_IMUS) {
						if ((optMaskSnap and (1 shl k)) != 0) burstFlags[k] = false
					}
				}
			}

			// Brief ringLock #3: commit converged targets, telemetry & coupling only if no reset/pause occurred mid-cycle
			val committed = synchronized(ringLock) {
				if (genStart == ring5Gen &&
					enabled &&
					!pausedForCalibration &&
					!pausedForTracking &&
					!hmdStabilizing &&
					!recentPostureHold
				) {
					System.arraycopy(wsLastSvfVetoClockS, 0, lastSvfVetoClockS, 0, NUM_IMUS)
					System.arraycopy(ori.corObsDeg, 0, lastOriObsDeg, 0, NUM_IMUS)
					System.arraycopy(svf.corObsDeg, 0, lastSvfObsDeg, 0, NUM_IMUS)
					System.arraycopy(fused.fusSafeDeg, 0, targetSafeDeg, 0, NUM_IMUS)
					publishControlLocked(burstFlags)
					lastUprightFrac = upFrac
					lastSvfBandOk = fused.svfBandOk
					lastWorkerInferMs = inferMs
					hasEvaluatedSinceReset = true
					motionSinceLastInfer = false
					publishCouplingLocked(
						svfInfo = svf.nodeInfo,
						svfTestInfo = svf.testNodeInfo,
						svfBandOk = fused.svfBandOk,
						calLockedVal = snapCalLocked,
						pausedPostureVal = recentPostureHold || upFrac < UPRIGHT_FRAC_MIN,
						sidewaysGazeVal = sidewaysGazeActive,
						svfChInfo = svf.chInfo,
					)
					true
				} else {
					false
				}
			}
			if (!committed) return lastSnapshot

			// Feed SVF4 anchors OUTSIDE ringLock so pose-thread 5 Hz/25 Hz pushes never block on seatedLyingDrift.stateLock
			if (seatedDriftEnabled &&
				!hmdStabilizing &&
				snapCalLocked &&
				fused.svfBandOk &&
				svf.graphSolved &&
				upFrac >= UPRIGHT_FRAC_MIN
			) {
				seatedLyingDrift.feedSvfAnchors(
					svfCorObsDeg = svf.corObsDeg,
					svfMaskObs = svf.maskObs,
					svfNodeInfo = svf.nodeInfo,
					svfChInfo = svf.chInfo,
					minEdgeInfo = MIN_EDGE_INFO,
					dropWaist = dropWaistSnap,
					dropLeftArm = dropLeftArmSnap,
					dropRightArm = dropRightArmSnap,
					opticalSlotMask = optMaskSnap,
				)
			}

			val snap = buildSnapshot()
			lastSnapshot = snap
			return snap
		}
	}

	internal fun hasSidewaysGazeInWindow(
		qCopy: FloatArray,
		vCopy: FloatArray,
		tLen: Int,
		chestAppliedDeg: Double,
	): Boolean {
		if (tLen <= 0) return false
		val start = max(0, tLen - SIDEWAYS_GAZE_WINDOW_FRAMES)
		var validCnt = 0
		var sideCnt = 0
		var latestAbsGaze = 0.0
		for (i in start until tLen) {
			val hOff = i * 21 + 3
			val hx = vCopy[hOff].toDouble()
			val hy = vCopy[hOff + 1].toDouble()
			val hz = vCopy[hOff + 2].toDouble()
			val hw = vCopy[hOff + 3].toDouble()
			val hfx = -2.0 * (hx * hz + hw * hy)
			val hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
			if (hfx * hfx + hfz * hfz < 0.03) continue

			val cOff = (i * NUM_IMUS + IkDefaults.IMU_CHEST) * 4
			val cx = qCopy[cOff].toDouble()
			val cy = qCopy[cOff + 1].toDouble()
			val cz = qCopy[cOff + 2].toDouble()
			val cw = qCopy[cOff + 3].toDouble()
			val cfx = -2.0 * (cx * cz + cw * cy)
			val cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
			if (cfx * cfx + cfz * cfz < 0.03) continue

			val hmdYaw = atan2(-hfx, -hfz) * RAD_TO_DEG
			val chYaw = atan2(-cfx, -cfz) * RAD_TO_DEG + chestAppliedDeg
			val absGaze = abs(wrapDeg(hmdYaw - chYaw))
			latestAbsGaze = absGaze
			validCnt++
			if (absGaze > SIDEWAYS_GAZE_THRESH_DEG) sideCnt++
		}
		if (validCnt == 0) return false
		return latestAbsGaze > SIDEWAYS_GAZE_THRESH_DEG || (sideCnt.toDouble() / validCnt) >= SIDEWAYS_GAZE_FRAC_MIN
	}

	private fun isHmdOffHead(
		qCopy: FloatArray,
		vCopy: FloatArray,
		tLen: Int,
		afCopy: DoubleArray,
		ahfCopy: DoubleArray,
		n25: Int,
	): Boolean {
		val w5 = min(tLen, 75) // last 15 s @ 5 Hz
		if (w5 < 25) return false
		val i5Start = tLen - w5
		val p0Off = i5Start * 21
		val px0 = vCopy[p0Off].toDouble()
		val py0 = vCopy[p0Off + 1].toDouble()
		val pz0 = vCopy[p0Off + 2].toDouble()
		var hmdDisp = 0.0
		var hmdRotDeg = 0.0
		var bodyRotDeg = 0.0
		val bodyIdx = intArrayOf(0, 2, 3, 4) // HIP, CHEST, L_THIGH, R_THIGH
		for (i in (i5Start + 1) until tLen) {
			val vOff = i * 21
			val dx = vCopy[vOff].toDouble() - px0
			val dy = vCopy[vOff + 1].toDouble() - py0
			val dz = vCopy[vOff + 2].toDouble() - pz0
			val d = sqrt(dx * dx + dy * dy + dz * dz)
			if (d > hmdDisp) hmdDisp = d
			val hr = quatAngleDegBetween(vCopy, p0Off + 3, vOff + 3)
			if (hr > hmdRotDeg) hmdRotDeg = hr
			for (b in bodyIdx) {
				val br = quatAngleDegBetween(qCopy, (i5Start * 9 + b) * 4, (i * 9 + b) * 4)
				if (br > bodyRotDeg) bodyRotDeg = br
			}
		}

		val w25 = min(n25, 375) // last 15 s @ 25 Hz
		var chestAcRms = 0.0
		var ahRms = 0.0
		if (w25 >= 25) {
			val i25Start = n25 - w25
			var chSum = 0.0
			var ahSum = 0.0
			for (i in i25Start until n25) {
				val cOff = i * 27 + 2 * 3
				val cx = afCopy[cOff]
				val cy = afCopy[cOff + 1]
				val cz = afCopy[cOff + 2]
				chSum += cx * cx + cy * cy + cz * cz
				val hOff = i * 3
				val hx = ahfCopy[hOff]
				val hy = ahfCopy[hOff + 1]
				val hz = ahfCopy[hOff + 2]
				ahSum += hx * hx + hy * hy + hz * hz
			}
			chestAcRms = sqrt(chSum / w25)
			ahRms = sqrt(ahSum / w25)
		}

		if (hmdDisp < 0.03 && hmdRotDeg < 2.0 && (chestAcRms >= 0.18 || bodyRotDeg > 12.0)) {
			return true
		}
		if (w25 >= 25 && chestAcRms >= 0.25 && ahRms < 0.04) {
			return true
		}
		return false
	}

	private fun isHmdOffHeadRing(
		start5: Int,
		tLen: Int,
		start25: Int,
		n25: Int,
	): Boolean {
		val w5 = min(tLen, 75) // last 15 s @ 5 Hz
		if (w5 < 25) return false
		val i0 = tLen - w5
		val r0 = (start5 + i0) % RING_5HZ_CAP
		val p0Off = r0 * 21
		val px0 = ringV5[p0Off].toDouble()
		val py0 = ringV5[p0Off + 1].toDouble()
		val pz0 = ringV5[p0Off + 2].toDouble()
		var hmdDisp = 0.0
		var hmdRotDeg = 0.0
		var bodyRotDeg = 0.0
		for (i in (i0 + 1) until tLen) {
			val r = (start5 + i) % RING_5HZ_CAP
			val vOff = r * 21
			val dx = ringV5[vOff].toDouble() - px0
			val dy = ringV5[vOff + 1].toDouble() - py0
			val dz = ringV5[vOff + 2].toDouble() - pz0
			val d = sqrt(dx * dx + dy * dy + dz * dz)
			if (d > hmdDisp) hmdDisp = d
			val hr = quatAngleDegBetween(ringV5, p0Off + 3, vOff + 3)
			if (hr > hmdRotDeg) hmdRotDeg = hr
			for (idx in 0 until OFF_HEAD_BODY_SLOTS.size) {
				val b = OFF_HEAD_BODY_SLOTS[idx]
				val br = quatAngleDegBetween(ringQ5, (r0 * 9 + b) * 4, (r * 9 + b) * 4)
				if (br > bodyRotDeg) bodyRotDeg = br
			}
		}

		val w25 = min(n25, 375) // last 15 s @ 25 Hz
		var chestAcRms = 0.0
		var ahRms = 0.0
		if (w25 >= 25) {
			val off0 = n25 - w25
			var chSum = 0.0
			var ahSum = 0.0
			for (j in 0 until w25) {
				val r = (start25 + off0 + j) % RING_25HZ_CAP
				val cOff = r * 27 + 6
				val cx = ringAf[cOff]
				val cy = ringAf[cOff + 1]
				val cz = ringAf[cOff + 2]
				chSum += cx * cx + cy * cy + cz * cz
				val hOff = r * 3
				val hx = ringAhf[hOff]
				val hy = ringAhf[hOff + 1]
				val hz = ringAhf[hOff + 2]
				ahSum += hx * hx + hy * hy + hz * hz
			}
			chestAcRms = sqrt(chSum / w25.toDouble())
			ahRms = sqrt(ahSum / w25.toDouble())
		}

		if (hmdDisp < 0.03 && hmdRotDeg < 2.0 && (chestAcRms >= 0.18 || bodyRotDeg > 12.0)) {
			return true
		}
		if (w25 >= 25 && chestAcRms >= 0.25 && ahRms < 0.04) {
			return true
		}
		return false
	}

	private fun quatAngleDegBetween(arr: FloatArray, offA: Int, offB: Int): Double {
		val ax = arr[offA].toDouble()
		val ay = arr[offA + 1].toDouble()
		val az = arr[offA + 2].toDouble()
		val aw = arr[offA + 3].toDouble()
		val bx = arr[offB].toDouble()
		val by = arr[offB + 1].toDouble()
		val bz = arr[offB + 2].toDouble()
		val bw = arr[offB + 3].toDouble()
		val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
		val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
		if (!na.isFinite() || !nb.isFinite() || na <= 1e-8 || nb <= 1e-8) return 0.0
		val dot = abs((ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
		val ang = 2.0 * acos(dot) * RAD_TO_DEG
		return if (ang.isFinite()) ang else 0.0
	}

	private fun estimateUprightFrom5Hz(qCopy: FloatArray, vCopy: FloatArray, tLen: Int): Double {
		var upCount = 0
		for (t in 0 until tLen) {
			val yh = vCopy[t * 21 + 1].toDouble()
			val rChY = quatR11(qCopy, (t * 9 + 2) * 4)
			val rHipY = quatR11(qCopy, (t * 9 + 0) * 4)
			val rLthY = quatR11(qCopy, (t * 9 + 3) * 4)
			val rRthY = quatR11(qCopy, (t * 9 + 4) * 4)
			val rLshY = quatR11(qCopy, (t * 9 + 5) * 4)
			val rRshY = quatR11(qCopy, (t * 9 + 6) * 4)
			if (isUprightPosture(yh, rChY, rHipY, rLthY, rRthY, rLshY, rRshY)) {
				upCount++
			}
		}
		return if (tLen > 0) upCount.toDouble() / tLen else 0.0
	}

	private fun quatR11(q: FloatArray, off: Int): Double {
		val x = q[off].toDouble()
		val y = q[off + 1].toDouble()
		val z = q[off + 2].toDouble()
		val w = q[off + 3].toDouble()
		val n2 = x * x + y * y + z * z + w * w
		val inv = if (n2 > 1e-12) 1.0 / n2 else 1.0
		return 1.0 - 2.0 * (x * x + z * z) * inv
	}

	/**
	 * Conditional `v2` impact-burst trim: only strips `ac_1s > 1.35 m/s^2` jump spikes when raw
	 * window mean exceeds normal walking (`> 0.95 m/s^2`) and keeps >= 6.0 s (150 frames) upright.
	 * Sets [wsBurstUseMb] to indicate whether the caller should read [wsMb] or [up] without allocating a Pair.
	 */
	private fun burstTrimmedMaskAndAcRms(
		n25: Int,
		af: DoubleArray,
		up: BooleanArray,
	): Double {
		var nUp = 0
		var acXzSum = 0.0
		for (i in 0 until n25) {
			val ax = af[i * 27 + 2 * 3 + 0]
			val az = af[i * 27 + 2 * 3 + 2]
			val a2 = ax * ax + az * az
			wsAcXz2[i] = a2
			if (up[i]) {
				nUp++
				acXzSum += sqrt(a2)
			}
		}
		val rawAcRms = if (nUp > 0) acXzSum / nUp else 0.0
		if (rawAcRms <= 0.95 || n25 < 25) {
			wsBurstUseMb = false
			return rawAcRms
		}
		val win = 25 // 1.0 s @ 25 Hz
		val half = win ushr 1
		var mbCount = 0
		var mbAcSum = 0.0
		for (i in 0 until n25) {
			val lo = max(0, i - half)
			val hi = min(n25 - 1, i + (win - 1 - half))
			var s = 0.0
			for (k in lo..hi) s += wsAcXz2[k]
			val ac1s = sqrt(max(0.0, s / win))
			val ok = up[i] && ac1s <= 1.35
			wsMb[i] = ok
			if (ok) {
				mbCount++
				mbAcSum += sqrt(wsAcXz2[i])
			}
		}
		if (mbCount >= 150) {
			wsBurstUseMb = true
			return mbAcSum / mbCount
		}
		wsBurstUseMb = false
		return rawAcRms
	}

	private data class RawEdgeYaws(
		val dE: DoubleArray,
		val infE: DoubleArray,
		val rE: DoubleArray,
		val dCh: Double,
		val infCh: Double,
	)

	private data class ComAlignResult(
		val ok: Boolean,
		val dRad: Double,
		val inf: Double,
		val r: Double,
	)

	private fun computeRawChestCoMYaw(
		n25: Int,
		up: BooleanArray,
		uch: DoubleArray,
	): ComAlignResult {
		if (n25 < COM_MIN_FRAMES) return ComAlignResult(false, 0.0, 0.0, 0.0)
		val chHmdBits = (1 shl IkDefaults.IMU_CHEST) or (1 shl 9)
		var k = 0
		for (i in 0 until n25) {
			if (!up[i] || !wsComOk[i] || wsWh[i] > 180.0 || (wsSlotMask[i] and chHmdBits) != chHmdBits) continue
			val aOff = i * 3
			val kOff = i * 9
			wsApX[k] = wsAhCom[aOff + 0]
			wsApZ[k] = wsAhCom[aOff + 2]
			wsAcX[k] = wsAComCh[aOff + 0] + wsKComCh[kOff + 0] * uch[0] + wsKComCh[kOff + 1] * uch[1] + wsKComCh[kOff + 2] * uch[2]
			wsAcZ[k] = wsAComCh[aOff + 2] + wsKComCh[kOff + 6] * uch[0] + wsKComCh[kOff + 7] * uch[1] + wsKComCh[kOff + 8] * uch[2]
			k++
		}
		if (k < COM_MIN_FRAMES) return ComAlignResult(false, 0.0, 0.0, 0.0)
		var ahSum = 0.0
		var bodySum = 0.0
		for (i in 0 until k) {
			ahSum += wsApX[i] * wsApX[i] + wsApZ[i] * wsApZ[i]
			bodySum += wsAcX[i] * wsAcX[i] + wsAcZ[i] * wsAcZ[i]
		}
		if (sqrt(ahSum / k) < COM_MIN_AH_RMS || sqrt(bodySum / k) < COM_MIN_BODY_RMS) {
			return ComAlignResult(false, 0.0, 0.0, 0.0)
		}
		IkMath.huber2dYawAlignInto(
			wsApX,
			wsApZ,
			wsAcX,
			wsAcZ,
			k,
			wsActIdx,
			wsHubW,
			deltaHub = COM_DELTA_HUB,
			nIter = 6,
			magThresh = COM_MAG_THRESH,
			outInfo2 = wsHubOut2,
		)
		val th = wsHubOut2[0]
		val inf = wsHubOut2[1]
		val ct = cos(th)
		val st = sin(th)
		for (m in 0 until k) {
			val bx = wsAcX[m]
			val bz = wsAcZ[m]
			wsAcX[m] = ct * bx + st * bz
			wsAcZ[m] = -st * bx + ct * bz
		}
		val r = vec2dPearsonR(wsApX, wsApZ, wsAcX, wsAcZ, k)
		return ComAlignResult(inf >= COM_CH_MIN_INFO && r >= COM_CH_MIN_R, th, inf, r)
	}

	private fun computeRawEdgeYaws(
		n25: Int,
		af: DoubleArray,
		kf: DoubleArray,
		ahf: DoubleArray,
		up: BooleanArray,
		edgesU6: Array<DoubleArray>,
		uch: DoubleArray,
		dropWaist: Boolean,
		dropLeftArm: Boolean,
		dropRightArm: Boolean,
		wh: DoubleArray?,
		fwd25: DoubleArray?,
	): RawEdgeYaws = computeRawEdgeYaws(
		n25 = n25,
		af = af,
		kf = kf,
		ahf = ahf,
		up = up,
		edgesU6 = edgesU6,
		uch = uch,
		dropWaist = dropWaist,
		dropLeftArm = dropLeftArm,
		dropRightArm = dropRightArm,
		wh = wh,
		fwd25 = fwd25,
		slotMask25 = null,
	)

	private fun computeRawEdgeYaws(
		n25: Int,
		af: DoubleArray,
		kf: DoubleArray,
		ahf: DoubleArray,
		up: BooleanArray,
		edgesU6: Array<DoubleArray>,
		uch: DoubleArray,
		dropWaist: Boolean = false,
		dropLeftArm: Boolean = false,
		dropRightArm: Boolean = false,
		wh: DoubleArray? = null,
		fwd25: DoubleArray? = null,
		slotMask25: IntArray?,
	): RawEdgeYaws {
		var nUp = 0
		for (i in 0 until n25) if (up[i]) nUp++
		// Reuse inferScratchLock-owned arrays so 25 Hz worker solves allocate zero per-edge arrays
		val dE = wsRawDE
		val infE = wsRawInfE
		val rE = wsRawRE
		dE.fill(0.0)
		infE.fill(0.0)
		rE.fill(0.0)
		if (nUp < 25) return RawEdgeYaws(dE, infE, rE, 0.0, 0.0)

		val apX = wsApX
		val apY = wsApY
		val apZ = wsApZ
		val acX = wsAcX
		val acY = wsAcY
		val acZ = wsAcZ

		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			if (!isEdgeActiveForTopology(ed.index, dropWaist, dropLeftArm, dropRightArm)) continue
			val u6 = edgesU6[ed.index]
			val upx = u6[0]
			val upy = u6[1]
			val upz = u6[2]
			val ucx = u6[3]
			val ucy = u6[4]
			val ucz = u6[5]
			val thighSubIdx = ed.parent - IkDefaults.IMU_L_THIGH
			val checkShinFwd = fwd25 != null && ed.index in 4..5 && thighSubIdx in 0..1
			val reqBits = (1 shl ed.parent) or (1 shl ed.child)
			var k = 0
			for (i in 0 until n25) {
				if (!up[i]) continue
				if (slotMask25 != null && (slotMask25[i] and reqBits) != reqBits) continue
				val pA = i * 27 + ed.parent * 3
				val pK = i * 81 + ed.parent * 9
				apX[k] = af[pA + 0] + kf[pK + 0] * upx + kf[pK + 1] * upy + kf[pK + 2] * upz
				apY[k] = af[pA + 1] + kf[pK + 3] * upx + kf[pK + 4] * upy + kf[pK + 5] * upz
				apZ[k] = af[pA + 2] + kf[pK + 6] * upx + kf[pK + 7] * upy + kf[pK + 8] * upz

				val cA = i * 27 + ed.child * 3
				val cK = i * 81 + ed.child * 9
				acX[k] = af[cA + 0] + kf[cK + 0] * ucx + kf[cK + 1] * ucy + kf[cK + 2] * ucz
				acY[k] = af[cA + 1] + kf[cK + 3] * ucx + kf[cK + 4] * ucy + kf[cK + 5] * ucz
				acZ[k] = af[cA + 2] + kf[cK + 6] * ucx + kf[cK + 7] * ucy + kf[cK + 8] * ucz
				if (checkShinFwd) {
					val fOff = i * 4 + thighSubIdx * 2
					wsPFwdX[k] = fwd25[fOff + 0]
					wsPFwdZ[k] = fwd25[fOff + 1]
				}
				k++
			}
			if (k < 25) {
				dE[ed.index] = 0.0
				infE[ed.index] = 0.0
				rE[ed.index] = 0.0
				continue
			}
			IkMath.huber2dYawAlignInto(
				apX,
				apZ,
				acX,
				acZ,
				k,
				wsActIdx,
				wsHubW,
				deltaHub = 0.5,
				nIter = 6,
				magThresh = 0.25,
				outInfo2 = wsHubOut2,
			)
			val th = wsHubOut2[0]
			val inf = wsHubOut2[1]
			dE[ed.index] = th
			val ct = cos(th)
			val st = sin(th)
			var num = 0.0
			var np2 = 0.0
			var nc2 = 0.0
			var sFwd = 0.0
			var sLat = 0.0
			val magThreshSq = 0.25 * 0.25
			for (m in 0 until k) {
				val px = apX[m]
				val py = apY[m]
				val pz = apZ[m]
				val cx = acX[m]
				val cy = acY[m]
				val cz = acZ[m]
				val rx = ct * cx + st * cz
				val ry = cy
				val rz = -st * cx + ct * cz
				num += px * rx + py * ry + pz * rz
				np2 += px * px + py * py + pz * pz
				nc2 += rx * rx + ry * ry + rz * rz
				if (checkShinFwd && (px * px + pz * pz + cx * cx + cz * cz) > magThreshSq) {
					val errX = rx - px
					val errZ = rz - pz
					val wH = 1.0 / max(0.5, sqrt(errX * errX + errZ * errZ))
					val mx = 0.5 * (px + rx)
					val mz = 0.5 * (pz + rz)
					// Project knee acceleration into parent thigh sagittal (fwd) vs coronal (lat) axes:
					// straight walking & stepping have high sagittal eFwd, while pure lateral planted-foot sway has tiny eFwd.
					val fx = wsPFwdX[m]
					val fz = wsPFwdZ[m]
					val bFwd = mx * fx + mz * fz
					val bLat = -mx * fz + mz * fx
					sFwd += wH * bFwd * bFwd
					sLat += wH * bLat * bLat
				}
			}
			var effInf = inf // already 25 Hz equivalent units!
			if (checkShinFwd && effInf > 0.0) {
				val tr = sFwd + sLat
				val condFwd = if (tr > 1e-12) {
					val eFwd = sFwd / tr
					val tFwd = ((eFwd - 0.10) / 0.16).coerceIn(0.0, 1.0)
					tFwd * tFwd * (3.0 - 2.0 * tFwd)
				} else {
					0.0
				}
				effInf *= condFwd
			}
			infE[ed.index] = effInf
			val rEdgeVal = num / (sqrt(np2) * sqrt(nc2) + 1e-12)
			rE[ed.index] = if (rEdgeVal.isFinite()) rEdgeVal else 0.0
		}

		// CHEST(2) -> HEAD: strictly require >= 25 calm upright usable frames (wHmd <= 180 deg/s) when wh is supplied;
		// never silently fall back to violent > 180 deg/s head spins!
		val chHmdBits = (1 shl IkDefaults.IMU_CHEST) or (1 shl 9)
		val dCh: Double
		val infCh: Double
		var kCh = 0
		for (i in 0 until n25) {
			if (!up[i]) continue
			if (wh != null && wh[i] > 180.0) continue
			if (slotMask25 != null && (slotMask25[i] and chHmdBits) != chHmdBits) continue
			val pA = i * 27 + 2 * 3
			val pK = i * 81 + 2 * 9
			acX[kCh] = af[pA + 0] + kf[pK + 0] * uch[0] + kf[pK + 1] * uch[1] + kf[pK + 2] * uch[2]
			acZ[kCh] = af[pA + 2] + kf[pK + 6] * uch[0] + kf[pK + 7] * uch[1] + kf[pK + 8] * uch[2]
			apX[kCh] = ahf[i * 3 + 0]
			apZ[kCh] = ahf[i * 3 + 2]
			kCh++
		}
		if (kCh < 25) {
			dCh = 0.0
			infCh = 0.0
		} else {
			IkMath.huber2dYawAlignInto(
				apX,
				apZ,
				acX,
				acZ,
				kCh,
				wsActIdx,
				wsHubW,
				deltaHub = 0.5,
				nIter = 6,
				magThresh = 0.25,
				outInfo2 = wsHubOut2,
			)
			dCh = wsHubOut2[0]
			infCh = wsHubOut2[1]
		}
		return RawEdgeYaws(dE, infE, rE, dCh, infCh)
	}

	private fun stepMhe(nowNs: Long) {
		val dt = if (lastMheNs == 0L) {
			lastMheNs = nowNs
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			return
		} else {
			val d = (nowNs - lastMheNs) * 1e-9
			lastMheNs = nowNs
			d.coerceIn(0.0, 0.25)
		}
		stepMheDt(dt)
	}

	internal fun setAppliedYawDegForTest(deg9: DoubleArray) {
		synchronized(applyStateLock) {
			for (i in 0 until min(NUM_IMUS, deg9.size)) {
				val v = deg9[i]
				if (v.isFinite()) {
					onlineAppliedYawDeg[i] = v
					bgDeltaDeg[i] = 0.0
					appliedYawDeg[i] = v
					appliedYawRad[i] = (v * DEG_TO_RAD).toFloat()
					combinedTargetYawDeg[i] = v
				}
			}
		}
	}

	private fun computeCombinedTargetLocked(i: Int, tgtOnI: Double): Double {
		val onI = if (onlineAppliedYawDeg[i].isFinite()) onlineAppliedYawDeg[i] else 0.0
		val bgI = if (bgDeltaDeg[i].isFinite()) bgDeltaDeg[i] else 0.0
		val bgActiveForSlot = bgFusionActive &&
			hasBgTarget &&
			bgAnchored[i] &&
			bgDeltaTargetDeg[i].isFinite()
		var comb = if (bgActiveForSlot) {
			wrapDeg(onI + bgDeltaTargetDeg[i])
		} else if (i >= 7 && armCtrlAnchored[i - 7]) {
			// Controller-anchored arm in temporary HOLD: keep held bgDeltaDeg intact, never pull toward online target
			bgI
		} else {
			val deltaOn = wrapDeg(tgtOnI - onI)
			val bgRem = if (bgI != 0.0 && deltaOn * bgI > 0.0) {
				val handoff = if (deltaOn > 0.0) min(deltaOn, bgI) else max(deltaOn, bgI)
				wrapDeg(bgI - handoff)
			} else {
				bgI
			}
			wrapDeg(tgtOnI + bgRem)
		}
		if (!comb.isFinite()) return if (i >= 7 && armCtrlAnchored[i - 7]) bgI else tgtOnI
		if (i < 7 && (bgActiveForSlot || hasBgTarget || abs(bgI) > 1e-6)) {
			val curApp = if (appliedYawDeg[i].isFinite()) appliedYawDeg[i] else 0.0
			if (abs(curApp) > 1.5 && abs(comb) < 0.15) {
				comb = if (curApp >= 0.0) 0.15 else -0.15
			}
		}
		return comb
	}

	/** Returns a thread-safe copy of the combined live target yaw (`onlineApplied + bgDeltaTarget` when bg active, else `onlineTarget + held bgDelta`, deg). */
	fun getCombinedTargetYawDegCopy(): DoubleArray = synchronized(applyStateLock) {
		val tgtOnArr = liveControl.targetSafeDeg
		DoubleArray(NUM_IMUS) { i ->
			val onT = if (tgtOnArr[i].isFinite()) tgtOnArr[i] else 0.0
			computeCombinedTargetLocked(i, onT)
		}
	}

	internal fun getBgDeltaDegCopyForTest(): DoubleArray = synchronized(applyStateLock) { bgDeltaDeg.copyOf() }

	internal fun getBgDeltaTargetDegCopyForTest(): DoubleArray = synchronized(applyStateLock) { bgDeltaTargetDeg.copyOf() }

	internal fun getBgAnchoredCopyForTest(): BooleanArray = bgAnchored.copyOf()

	internal fun getBgLsMaskedCopyForTest(): DoubleArray = bgLsMasked.copyOf()

	internal fun getOnlineAppliedYawDegCopyForTest(): DoubleArray = synchronized(applyStateLock) { onlineAppliedYawDeg.copyOf() }

	internal fun isArmCtrlAnchoredForTest(side: Int): Boolean = synchronized(applyStateLock) { armCtrlAnchored[side] }

	internal fun setCouplingForBgTest(
		svfBandOk: Boolean,
		pausedPosture: Boolean,
		svfNodeInfo9: DoubleArray? = null,
		uprightFrac: Double = if (pausedPosture) 0.0 else 1.0,
		seated: Boolean = false,
		hmdOffHead: Boolean = false,
		sidewaysGaze: Boolean = false,
		liveSidewaysGaze: Boolean = sidewaysGaze,
	) {
		synchronized(ringLock) {
			lastSvfBandOk = svfBandOk
			lastUprightFrac = uprightFrac
			recentPostureHold = pausedPosture
			liveUprightNow = !pausedPosture
			bgFusionActive = false
			liveSidewaysGazeActive = liveSidewaysGaze
			liveSidewaysGazeHoldS = if (liveSidewaysGaze) BG_GAZE_HOLD_S else 0.0
			bgSidewaysGazeActive = liveSidewaysGaze
			bgSidewaysGazeHoldS = if (liveSidewaysGaze) BG_GAZE_HOLD_S else 0.0
			lastHmdYawDeg = Double.NaN
			lastChRawYawDeg = Double.NaN
			wasInSeatedMode = seated
			lastHmdOffHead = hmdOffHead
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			val sni = DoubleArray(NUM_IMUS) { idx ->
				if (svfNodeInfo9 != null && idx < svfNodeInfo9.size) svfNodeInfo9[idx] else 0.0
			}
			val slot = couplingSlots[couplingWriteIdx]
			couplingWriteIdx = 1 - couplingWriteIdx
			slot.svfObsDeg.fill(0.0)
			System.arraycopy(sni, 0, slot.svfNodeInfo, 0, NUM_IMUS)
			System.arraycopy(sni, 0, slot.svfTestNodeInfo, 0, NUM_IMUS)
			slot.svfChInfo = sni[IkDefaults.IMU_CHEST]
			slot.svfBandOk = svfBandOk
			slot.calLocked = true
			slot.pausedPosture = pausedPosture
			slot.sidewaysGaze = sidewaysGaze
			liveCoupling = slot
		}
	}

	internal fun setTargetSafeDegForTest(deg9: DoubleArray) {
		synchronized(ringLock) {
			for (i in 0 until min(NUM_IMUS, deg9.size)) {
				targetSafeDeg[i] = deg9[i]
			}
			publishControlLocked(liveControl.postSitBurst)
		}
	}

	internal fun setPostSitBurstForTest(burst9: BooleanArray) {
		synchronized(ringLock) {
			val copy = BooleanArray(NUM_IMUS) { idx -> idx < burst9.size && burst9[idx] }
			publishControlLocked(copy)
		}
	}

	internal fun stepMheDtForTest(dtS: Double) {
		stepMheDt(dtS)
	}

	internal fun getCalEdgeInfoForTest(): DoubleArray = synchronized(ringLock) { calEdgeInfo.copyOf() }
	internal fun getCalEdgeLockedForTest(): BooleanArray = synchronized(ringLock) { calEdgeLocked.copyOf() }
	internal fun isCalChLockedForTest(): Boolean = synchronized(ringLock) { calChLocked }
	internal fun getCalChYawForTest(): Double = synchronized(ringLock) { calChYaw }
	internal fun getRing5CountForTest(): Int = synchronized(ringLock) { ring5Count }
	internal fun getTargetSafeDegForTest(): DoubleArray = liveControl.targetSafeDeg.copyOf()
	internal fun getMonotonicClockSForTest(): Double = synchronized(ringLock) { monotonic5HzTicks * SAMPLE_DT_5 }
	internal fun getLastSvfVetoClockSForTest(): DoubleArray = synchronized(ringLock) { lastSvfVetoClockS.copyOf() }
	internal fun setLastSvfVetoClockSForTest(idx: Int, clockS: Double) {
		synchronized(ringLock) {
			lastSvfVetoClockS[idx] = clockS
		}
	}

	private fun recomputeCombinedAppliedLocked() {
		val tgtOnArr = liveControl.targetSafeDeg
		val optMask = optical6DofMask
		val leftArmOk = hasLeftArm
		val rightArmOk = hasRightArm
		for (i in 0 until NUM_IMUS) {
			val slotDisabled = ((optMask and (1 shl i)) != 0) ||
				(i == IkDefaults.IMU_L_UA && !leftArmOk) ||
				(i == IkDefaults.IMU_R_UA && !rightArmOk)
			if (slotDisabled) {
				onlineAppliedYawDeg[i] = 0.0
				lastOnlineStepDeg[i] = 0.0
				bgDeltaDeg[i] = 0.0
				bgDeltaTargetDeg[i] = 0.0
				bgAnchored[i] = false
				if (i >= 7) armCtrlAnchored[i - 7] = false
				appliedYawDeg[i] = 0.0
				appliedYawRad[i] = 0f
				combinedTargetYawDeg[i] = 0.0
				continue
			}
			val onI = if (onlineAppliedYawDeg[i].isFinite()) onlineAppliedYawDeg[i] else 0.0
			val bgI = if (bgDeltaDeg[i].isFinite()) bgDeltaDeg[i] else 0.0
			val comb = wrapDeg(onI + bgI)
			val safe = if (comb.isFinite()) comb else 0.0
			appliedYawDeg[i] = safe
			appliedYawRad[i] = (safe * DEG_TO_RAD).toFloat()
			val tgtOnI = if (tgtOnArr[i].isFinite()) tgtOnArr[i] else 0.0
			combinedTargetYawDeg[i] = computeCombinedTargetLocked(i, tgtOnI)
		}
	}

	/** Clears background heading fusion delta cleanly (e.g. when BackgroundReferenceEstimator is toggled OFF). */
	fun clearBackgroundDelta() {
		synchronized(applyStateLock) {
			bgDeltaDeg.fill(0.0)
			bgDeltaTargetDeg.fill(0.0)
			bgAnchored.fill(false)
			armCtrlAnchored.fill(false)
			hasBgTarget = false
			bgFusionActive = false
			lastBgBodyAllowed = false
			lastBgArmCtrlMask = 0
			bgSidewaysGazeActive = false
			bgSidewaysGazeHoldS = 0.0
			lastOnlineStepDeg.fill(0.0)
			lastBgSolvedSeq = -1L
			bgFuseAccumDtS = 0.0
			clearArmPersistLocked(clearL = true, clearR = true)
			recomputeCombinedAppliedLocked()
		}
	}

	private fun deactivateBgFusionOnHold() {
		lastBgBodyAllowed = false
		lastBgArmCtrlMask = 0
		if (bgFusionActive) {
			bgFusionActive = false
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
				recomputeCombinedAppliedLocked()
			}
		} else {
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
		}
	}

	private fun isPrewarmLiveMotionOk(): Boolean = synchronized(ringLock) {
		ring5Count < MIN_5HZ_FRAMES && liveMotionOkRing25(ringAf, ringUp, ring25Write, ring25Count)
	}

	private fun populateOtpeGreenMinEig(otpeGreenMinEig: DoubleArray?) {
		if (otpeGreenMinEig != null) {
			for (e in 0 until totalEdges) {
				val v = if (e < otpeGreenMinEig.size) otpeGreenMinEig[e] else 0.0
				wsOtMe9[e] = if (v.isFinite()) v else 0.0
			}
			return
		}
		for (e in 0 until totalEdges) {
			wsOtMe9[e] = if (trackerPositionEstimator.isEdgeGreen(e) && !trackerPositionEstimator.isEdgeSuspectedSlip(e)) {
				val eigReq = if (e == 0 || e == 1 || e == IkDefaults.EDGE_HIP_CHEST_DIRECT) {
					OnlineTrackerPositionEstimator.TORSO_SIGMA_MIN_THRESH
				} else {
					OnlineTrackerPositionEstimator.SIGMA_MIN_THRESH
				}
				val meOn = trackerPositionEstimator.getEdgeOnlineMinEigForTest(e)
				val safeOn = if (meOn.isFinite() && meOn > 0.0) meOn else 0.0
				max(safeOn, eigReq)
			} else {
				0.0
			}
		}
	}

	private fun resolveBgOmYc(omYcRad7Arg: DoubleArray?): Boolean {
		if (omYcRad7Arg != null) {
			var anyNz = false
			for (k in 0 until 7) {
				val v = if (k < omYcRad7Arg.size) omYcRad7Arg[k] else 0.0
				if (v.isFinite() && abs(v) > 1e-9) {
					bgYcSnap7[k] = v
					anyNz = true
				} else {
					bgYcSnap7[k] = 0.0
				}
			}
			return anyNz
		}
		if (!hasOmYc) return false
		return synchronized(ringLock) {
			if (!hasOmYc) {
				false
			} else {
				System.arraycopy(omYcRad7, 0, bgYcSnap7, 0, 7)
				true
			}
		}
	}

	private fun computeArmPersistMaskLocked(
		armCtrlLNow: Boolean,
		armCtrlRNow: Boolean,
		lPersElig: Boolean,
		rPersElig: Boolean,
		nowSec: Double,
	): Int = synchronized(applyStateLock) {
		val pl = !armCtrlLNow &&
			lPersElig &&
			armCtrlAnchored[0] &&
			(bgDeltaTargetDeg[IkDefaults.IMU_L_UA] + armTgtTpubL + armTgtVar0L).isFinite() &&
			(armTgtTpubL - nowSec) <= 5.0
		val pr = !armCtrlRNow &&
			rPersElig &&
			armCtrlAnchored[1] &&
			(bgDeltaTargetDeg[IkDefaults.IMU_R_UA] + armTgtTpubR + armTgtVar0R).isFinite() &&
			(armTgtTpubR - nowSec) <= 5.0
		(if (pl) 1 else 0) or (if (pr) 2 else 0)
	}

	/**
	 * Executes the 9x9 Woodbury + Cholesky live BgRef fusion solve (`_step_bg_solve_njit` parity).
	 * Returns `1` on success, `0` if no slots anchored, `-1` on SPD Cholesky failure.
	 */
	private fun solveBgFusionStep(
		bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult,
		coup: CouplingState,
		nowSec: Double,
		bodyAllowed: Boolean,
		armCtrlLNow: Boolean,
		armCtrlRNow: Boolean,
		leftYaw: Double,
		rightYaw: Double,
		optMask: Int,
		useYc: Boolean,
	): Int {
		var anyStrapEig = false
		for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
			val bm = if (bgRes.minEigBg[e].isFinite()) bgRes.minEigBg[e] else 0.0
			val om = if (wsOtMe9[e].isFinite()) wsOtMe9[e] else 0.0
			val ev = if (bm >= om) bm else om
			bgEffMe9[e] = ev
			if (bodyAllowed && ev > 1e-6) {
				anyStrapEig = true
			}
		}
		val torsoEigMax = max(bgEffMe9[0], max(bgEffMe9[1], bgEffMe9[IkDefaults.EDGE_HIP_CHEST_DIRECT]))
		bgWStrap9.fill(1.0)
		var anyAnchored = false
		for (k in 0 until NUM_IMUS) {
			val ok = if ((optMask and (1 shl k)) != 0) {
				false
			} else if (k < 7) {
				if (!bodyAllowed) {
					false
				} else {
					val activeSlot = if (k == IkDefaults.IMU_WAIST) hasWaist else true
					if (anyStrapEig) {
						val nodeMe = when (k) {
							IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST, IkDefaults.IMU_CHEST -> torsoEigMax
							IkDefaults.IMU_L_THIGH -> bgEffMe9[2]
							IkDefaults.IMU_R_THIGH -> bgEffMe9[3]
							IkDefaults.IMU_L_SHIN -> min(bgEffMe9[2], bgEffMe9[4])
							IkDefaults.IMU_R_SHIN -> min(bgEffMe9[3], bgEffMe9[5])
							else -> 0.0
						}
						bgWStrap9[k] = smoothstep(BG_STRAP_ME_LO, BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, nodeMe)
					}
					val wk = bgWStrap9[k]
					val sig = bgRes.sigmaBgDeg[k]
					val psi = bgRes.psiBgDeg[k]
					val obsOk = (bgRes.obsState[k] == BackgroundReferenceEstimator.OBS_OBSERVED) ||
						(wk >= 1.0 && bgRes.obsState[k] == BackgroundReferenceEstimator.OBS_BRIDGED && sig.isFinite() && sig <= 12.0)
					activeSlot && (wk > 1e-6) && psi.isFinite() && obsOk
				}
			} else if (k == IkDefaults.IMU_L_UA) {
				armCtrlLNow
			} else {
				armCtrlRNow
			}
			bgAnchored[k] = ok
			if (ok) anyAnchored = true
		}
		if (!anyAnchored) return 0

		for (k in 0 until NUM_IMUS) {
			if (k >= 7) {
				bgLiveDiag[k] = if (bgAnchored[k]) 0.0 else BG_L_FLOOR
			} else {
				val sni = if (coup.svfNodeInfo[k].isFinite()) max(0.0, coup.svfNodeInfo[k]) else 0.0
				val lRaw = BG_L_FLOOR + BG_C_SNI * sni
				bgLiveDiag[k] = (BG_L_CAP * lRaw) / (BG_L_CAP + lRaw)
			}
		}

		for (i in 0 until NUM_IMUS) {
			val iOff = i * NUM_IMUS
			if (!bgAnchored[i]) {
				for (j in 0 until NUM_IMUS) bgLsMasked[iOff + j] = 0.0
			} else {
				val si = sqrt(bgWStrap9[i])
				for (j in 0 until NUM_IMUS) {
					if (!bgAnchored[j] || ((i >= 7 || j >= 7) && i != j)) {
						bgLsMasked[iOff + j] = 0.0
					} else {
						val v1 = bgRes.lsPub9x9[iOff + j]
						val v2 = bgRes.lsPub9x9[j * NUM_IMUS + i]
						bgLsMasked[iOff + j] = if (v1.isFinite() && v2.isFinite()) si * sqrt(bgWStrap9[j]) * 0.5 * (v1 + v2) else 0.0
					}
				}
			}
		}

		val dtStale = if (bgRes.tPubSec.isFinite()) max(0.0, nowSec - bgRes.tPubSec) else 0.0
		if (dtStale <= 1e-9) {
			System.arraycopy(bgLsMasked, 0, bgLbgProp, 0, NUM_IMUS * NUM_IMUS)
		} else {
			val qdt = BG_Q_PROP_VAR_PER_S * dtStale
			for (k in 0 until NUM_IMUS) bgVecQDiag[k] = qdt
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(
				lPost81 = bgLsMasked,
				qDiag9 = bgVecQDiag,
				outLPred81 = bgLbgProp,
				workM81 = bgMatA,
				workLm81 = bgMatB,
				workY81 = bgMatC,
			)
		}
		for (i in 0 until NUM_IMUS) {
			val iOff = i * NUM_IMUS
			if (!bgAnchored[i]) {
				for (j in 0 until NUM_IMUS) bgLbgProp[iOff + j] = 0.0
			} else {
				for (j in 0 until NUM_IMUS) {
					if (!bgAnchored[j] || ((i >= 7 || j >= 7) && i != j)) bgLbgProp[iOff + j] = 0.0
				}
			}
		}
		// Guard SPD Cholesky when bgLiveDiag[7..8] = 0.0 against degenerate propagated arm precision
		for (k in 7 until NUM_IMUS) {
			if (bgAnchored[k]) {
				val dProp = bgLbgProp[k * NUM_IMUS + k]
				if (!dProp.isFinite() || dProp <= 1e-9) {
					bgAnchored[k] = false
					bgLiveDiag[k] = BG_L_FLOOR
					bgLbgProp[k * NUM_IMUS + k] = 0.0
				}
			}
		}

		// Bumpless conservation handoff for newly/actively controller-anchored arms BEFORE reading bgOnlineSnap
		synchronized(applyStateLock) {
			for (side in 0 until 2) {
				val k = 7 + side
				if (bgAnchored[k]) {
					armCtrlAnchored[side] = true
					val onK = if (onlineAppliedYawDeg[k].isFinite()) onlineAppliedYawDeg[k] else 0.0
					if (onK != 0.0) {
						val curBg = if (bgDeltaDeg[k].isFinite()) bgDeltaDeg[k] else 0.0
						bgDeltaDeg[k] = wrapDeg(curBg + onK)
						if (bgDeltaTargetDeg[k].isFinite()) {
							bgDeltaTargetDeg[k] = wrapDeg(bgDeltaTargetDeg[k] + onK)
						}
						onlineAppliedYawDeg[k] = 0.0
						lastOnlineStepDeg[k] = 0.0
					}
				}
			}
			System.arraycopy(onlineAppliedYawDeg, 0, bgOnlineSnap, 0, NUM_IMUS)
		}
		for (k in 0 until NUM_IMUS) {
			bgVecRes[k] = if (bgAnchored[k]) {
				val onK = if (bgOnlineSnap[k].isFinite()) bgOnlineSnap[k] else 0.0
				var psi = when (k) {
					IkDefaults.IMU_L_UA -> leftYaw
					IkDefaults.IMU_R_UA -> rightYaw
					else -> bgRes.psiBgDeg[k]
				}
				if (useYc && k < 7 && bgYcSnap7[k].isFinite() && bgYcSnap7[k] != 0.0) {
					psi = wrapDeg(psi - bgYcSnap7[k] * RAD_TO_DEG)
				}
				IkMath.wrapRad((psi - onK) * DEG_TO_RAD)
			} else {
				0.0
			}
		}
		for (i in 0 until NUM_IMUS) {
			val iOff = i * NUM_IMUS
			var rhsSum = 0.0
			for (j in 0 until NUM_IMUS) {
				val lij = 0.5 * (bgLbgProp[iOff + j] + bgLbgProp[j * NUM_IMUS + i])
				bgFuseMat[iOff + j] = lij + if (i == j) bgLiveDiag[i] else 0.0
				rhsSum += lij * bgVecRes[j]
			}
			bgVecRhs[i] = rhsSum
		}
		if (!IkMath.solveSpdCholeskyInPlace(NUM_IMUS, bgFuseMat, bgVecRhs, bgVecSol, bgMatA)) {
			return -1
		}
		synchronized(applyStateLock) {
			for (k in 0 until NUM_IMUS) {
				if (bgAnchored[k] && bgVecSol[k].isFinite()) {
					val rawBgDeltaTgt = wrapDeg(bgVecSol[k] * RAD_TO_DEG)
					val onK = if (bgOnlineSnap[k].isFinite()) bgOnlineSnap[k] else 0.0
					val curApp = if (appliedYawDeg[k].isFinite()) appliedYawDeg[k] else 0.0
					val fusedTgt = wrapDeg(onK + rawBgDeltaTgt)
					if (k < 7 && abs(curApp) > 1.5 && abs(fusedTgt) < 0.15) {
						val sigK = bgRes.sigmaBgDeg[k]
						if (bgWStrap9[k] < 1.0 ||
							bgRes.obsState[k] != BackgroundReferenceEstimator.OBS_OBSERVED ||
							!sigK.isFinite() ||
							sigK > 4.0
						) {
							val curBg = if (bgDeltaDeg[k].isFinite()) bgDeltaDeg[k] else 0.0
							bgDeltaTargetDeg[k] = curBg
						} else {
							val clampedFused = if (curApp >= 0.0) 0.15 else -0.15
							bgDeltaTargetDeg[k] = wrapDeg(clampedFused - onK)
						}
					} else {
						bgDeltaTargetDeg[k] = rawBgDeltaTgt
					}
				}
			}
		}
		return 1
	}

	private fun stepBgSlewLocked(
		bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult,
		dtClamped: Double,
		nowSec: Double,
		armCtrlLNow: Boolean,
		armCtrlRNow: Boolean,
		pl: Boolean,
		pr: Boolean,
		gazeAct: Boolean,
	) {
		val alpha = 1.0 - exp(-dtClamped / BG_TAU_BLEND_S)
		val invSigSpan = 1.0 / (ARM_SLEW_SIG_HI_DEG - ARM_SLEW_SIG_LO_DEG)
		val invZSpan = 1.0 / (ARM_SLEW_Z_HI - ARM_SLEW_Z_LO)
		val sh2 = ARM_PERSIST_SIG_HALF_DEG * ARM_PERSIST_SIG_HALF_DEG
		val q2Pers = ARM_PERSIST_Q_DEG_SQRT_S * ARM_PERSIST_Q_DEG_SQRT_S
		synchronized(applyStateLock) {
			var sigArmL = Double.NaN
			var wPersL = 1.0
			if ((armCtrlLNow || pl) && (armTgtTpubL + armTgtVar0L).isFinite()) {
				val dtCoast = if (armCtrlLNow) 0.0 else max(0.0, nowSec - armTgtTpubL)
				val varDiff = q2Pers * dtCoast
				sigArmL = sqrt(max(0.0, armTgtVar0L + varDiff))
				wPersL = sh2 / (sh2 + varDiff)
			}
			var sigArmR = Double.NaN
			var wPersR = 1.0
			if ((armCtrlRNow || pr) && (armTgtTpubR + armTgtVar0R).isFinite()) {
				val dtCoast = if (armCtrlRNow) 0.0 else max(0.0, nowSec - armTgtTpubR)
				val varDiff = q2Pers * dtCoast
				sigArmR = sqrt(max(0.0, armTgtVar0R + varDiff))
				wPersR = sh2 / (sh2 + varDiff)
			}

			for (k in 0 until NUM_IMUS) {
				val onStep = lastOnlineStepDeg[k]
				lastOnlineStepDeg[k] = 0.0
				if (!bgAnchored[k]) continue
				val cur = if (bgDeltaDeg[k].isFinite()) bgDeltaDeg[k] else 0.0
				val tgt = bgDeltaTargetDeg[k]
				if (!tgt.isFinite()) continue
				val safeOnStep = if (onStep.isFinite()) onStep else 0.0
				if (k >= 7) {
					val sigNow = if (k == IkDefaults.IMU_L_UA) sigArmL else sigArmR
					val wPers = if (k == IkDefaults.IMU_L_UA) wPersL else wPersR
					if ((sigNow + wPers).isFinite()) {
						val err = wrapDeg(tgt - cur)
						val aerr = abs(err)
						val ts = ((ARM_SLEW_SIG_HI_DEG - sigNow) * invSigSpan).coerceIn(0.0, 1.0)
						val cSig = ts * ts * (3.0 - 2.0 * ts)
						val z = aerr / max(sigNow, 3.5)
						val tz = ((z - ARM_SLEW_Z_LO) * invZSpan).coerceIn(0.0, 1.0)
						val cZ = tz * tz * (3.0 - 2.0 * tz)
						val gain = wPers + ARM_SLEW_BOOST_MAX * cSig * cZ
						val slewRate = 0.5 * gain
						val tauSlew = 2.0 / max(1.0, gain)
						val alphaArm = 1.0 - exp(-dtClamped / tauSlew)
						val armLim = slewRate * dtClamped
						val rawArmStep = (alphaArm * err).coerceIn(-armLim, armLim)
						val loArm = min(0.0, -armLim - safeOnStep)
						val hiArm = max(0.0, armLim - safeOnStep)
						val nextArm = wrapDeg(cur + rawArmStep.coerceIn(loArm, hiArm))
						if (nextArm.isFinite()) {
							bgDeltaDeg[k] = nextArm
						}
						continue
					}
				}
				val err = wrapDeg(tgt - cur)
				val errK = abs(err)
				val sigBgK = bgRes.sigmaBgDeg[k]
				val rateK = if (!gazeAct && bgRes.obsState[k] == BackgroundReferenceEstimator.OBS_OBSERVED && sigBgK.isFinite()) {
					val confK = smoothstep(5.0, 2.5, sigBgK)
					val magK = smoothstep(4.0, 10.0, errK)
					val zK = smoothstep(2.0, 4.0, errK / max(sigBgK, 1.0))
					MAX_SLEW_DEG_PER_S + 1.25 * confK * magK * zK
				} else {
					MAX_SLEW_DEG_PER_S
				}
				val lim = rateK * dtClamped
				val rawBgStep = (err * alpha).coerceIn(-lim, lim)
				val lo = min(0.0, -lim - safeOnStep)
				val hi = max(0.0, lim - safeOnStep)
				val bgStep = rawBgStep.coerceIn(lo, hi)
				val next = wrapDeg(cur + bgStep)
				if (next.isFinite()) {
					bgDeltaDeg[k] = next
				}
			}
			if (!hasWaist) {
				bgDeltaDeg[IkDefaults.IMU_WAIST] = bgDeltaDeg[IkDefaults.IMU_HIP]
			}
			if (!hasLeftArm) {
				bgDeltaDeg[IkDefaults.IMU_L_UA] = 0.0
				bgDeltaTargetDeg[IkDefaults.IMU_L_UA] = 0.0
				bgAnchored[IkDefaults.IMU_L_UA] = false
				armCtrlAnchored[0] = false
				clearArmPersistLocked(clearL = true, clearR = false)
			}
			if (!hasRightArm) {
				bgDeltaDeg[IkDefaults.IMU_R_UA] = 0.0
				bgDeltaTargetDeg[IkDefaults.IMU_R_UA] = 0.0
				bgAnchored[IkDefaults.IMU_R_UA] = false
				armCtrlAnchored[1] = false
				clearArmPersistLocked(clearL = false, clearR = true)
			}
			bgFusionActive = true
			recomputeCombinedAppliedLocked()
		}
	}

	/**
	 * Precision-weighted 9x9 live fusion of [BackgroundReferenceEstimator] heading output into
	 * `bgDeltaDeg`:
	 * - Core body + leg slots `0..6` stay strictly gated under the instantaneous frame-0 HOLD &
	 *   18 deg + 0.40 s gaze envelope + `effMe = max(bgMe, otMe) >= 12.0` + `bgLiveDiag[0..6]`,
	 *   decoupled from TinyOri's 20 s warmup strictly via `liveMotionOkRing25` when `ring5Count < MIN_5HZ_FRAMES`.
	 * - Upper-arm controller slots `7..8` (`L_UA`, `R_UA`) run an independent per-arm controller gate
	 *   with Subsystem 1 continuous state-space target persistence across transient quiet-torso gaps
	 *   (`bgSig[2] <= 15.0 deg`) and confidence-and-innovation-scaled slew (`0.50..1.75 deg/s`).
	 * - Event C `omYawComp` shifts `psi[0..6]` and `psiChEff = wrapDeg(psiCh - yc2Deg)` across all 3
	 *   chest checks (`bgGaze`, `aok`, `chestLost`), keeping arms `7..8` unshifted. Strictly `0 B/tick`.
	 */
	@JvmOverloads
	fun stepBackgroundHeadingFusion(
		bgRes: BackgroundReferenceEstimator.BackgroundReferenceResult?,
		nowSec: Double,
		dtS: Double,
		expectedRc: Int = currentRc,
		otpeGreenMinEig: DoubleArray? = null,
		omYcRad7: DoubleArray? = null,
	): Boolean {
		if (bgRes == null || !bgRes.valid || bgRes.rc != currentRc || bgRes.rc != expectedRc) {
			synchronized(applyStateLock) {
				clearArmPersistLocked(clearL = true, clearR = true)
			}
			deactivateBgFusionOnHold()
			return false
		}
		if (!nowSec.isFinite() || !dtS.isFinite() || dtS <= 0.0) {
			deactivateBgFusionOnHold()
			return false
		}

		val dtClamped = dtS.coerceIn(0.0, 0.25)
		val useYc = resolveBgOmYc(omYcRad7)
		val psiCh = bgRes.psiBgDeg[IkDefaults.IMU_CHEST]
		val yc2Deg = if (useYc && bgYcSnap7[IkDefaults.IMU_CHEST].isFinite()) bgYcSnap7[IkDefaults.IMU_CHEST] * RAD_TO_DEG else 0.0
		val psiChEff = if (yc2Deg != 0.0) wrapDeg(psiCh - yc2Deg) else psiCh
		val hasBgChestObs = bgRes.obsState[IkDefaults.IMU_CHEST] > BackgroundReferenceEstimator.OBS_UNOBSERVABLE &&
			psiChEff.isFinite() &&
			lastHmdYawDeg.isFinite() &&
			lastChRawYawDeg.isFinite()
		val bgGazeNow = if (hasBgChestObs) {
			abs(wrapDeg(lastHmdYawDeg - (lastChRawYawDeg + psiChEff))) > BG_GAZE_THRESH_DEG
		} else {
			liveSidewaysGazeActive
		}
		if (bgGazeNow) {
			bgSidewaysGazeHoldS = BG_GAZE_HOLD_S
			bgSidewaysGazeActive = true
		} else {
			bgSidewaysGazeHoldS = max(0.0, bgSidewaysGazeHoldS - dtClamped)
			bgSidewaysGazeActive = (bgSidewaysGazeHoldS > 0.0)
		}

		val coup = liveCoupling
		val baseOk = isApplyingLive() &&
			!pausedForTracking &&
			!pausedForCalibration &&
			!wasInSeatedMode &&
			!hmdStabilizing &&
			!lastHmdOffHead &&
			liveUprightNow &&
			(bodyNonUprightAccumS == 0.0) &&
			!recentPostureHold &&
			!coup.pausedPosture
		val svfOrPrewarmMot = lastSvfBandOk || isPrewarmLiveMotionOk()
		val bodyAllowed = baseOk &&
			!bgSidewaysGazeActive &&
			(lastUprightFrac >= UPRIGHT_FRAC_MIN) &&
			svfOrPrewarmMot

		val curChApp = appliedYawDeg[IkDefaults.IMU_CHEST]
		val armEpoch = backgroundRefEstimator?.armEpoch() ?: bgRes.armSolveEpoch
		val held = if (bgRes.armSolveEpoch == armEpoch) bgRes.armGuardHeldMask else 0
		val leftYaw = if ((held and 1) != 0) bgRes.armGuardHeldYawDeg else bgRes.psiBgDeg[IkDefaults.IMU_L_UA]
		val rightYaw = if ((held and 2) != 0) bgRes.armGuardHeldYawDeg else bgRes.psiBgDeg[IkDefaults.IMU_R_UA]
		val chSig = bgRes.sigmaBgDeg[IkDefaults.IMU_CHEST]
		val chObs = bgRes.obsState[IkDefaults.IMU_CHEST]
		val chestReady = chObs != BackgroundReferenceEstimator.OBS_UNOBSERVABLE &&
			psiCh.isFinite() &&
			chSig.isFinite() &&
			chSig <= 15.0 &&
			abs(wrapDeg(psiChEff - curChApp)) <= 35.0
		val chestLost = !chSig.isFinite() ||
			chSig > 15.0 ||
			(chObs != BackgroundReferenceEstimator.OBS_UNOBSERVABLE && psiChEff.isFinite() && abs(wrapDeg(psiChEff - curChApp)) > 35.0)
		val armCtrlGlobalOk = baseOk && chestReady
		val persistOk = baseOk && !chestLost

		val optMask = optical6DofMask
		val lElig = armCtrlGlobalOk && hasLeftArm && ((optMask and (1 shl IkDefaults.IMU_L_UA)) == 0)
		val rElig = armCtrlGlobalOk && hasRightArm && ((optMask and (1 shl IkDefaults.IMU_R_UA)) == 0)
		val lPersElig = persistOk && hasLeftArm && ((optMask and (1 shl IkDefaults.IMU_L_UA)) == 0)
		val rPersElig = persistOk && hasRightArm && ((optMask and (1 shl IkDefaults.IMU_R_UA)) == 0)
		if (!lPersElig || !rPersElig) {
			synchronized(applyStateLock) {
				clearArmPersistLocked(clearL = !lPersElig, clearR = !rPersElig)
			}
		}

		val lArmDiag = bgRes.lsPub9x9[IkDefaults.IMU_L_UA * NUM_IMUS + IkDefaults.IMU_L_UA]
		val rArmDiag = bgRes.lsPub9x9[IkDefaults.IMU_R_UA * NUM_IMUS + IkDefaults.IMU_R_UA]
		val armCtrlLNow = lElig &&
			((bgRes.armCtrlActiveMask and 1) != 0) &&
			leftYaw.isFinite() &&
			lArmDiag.isFinite() &&
			lArmDiag > 1e-6
		val armCtrlRNow = rElig &&
			((bgRes.armCtrlActiveMask and 2) != 0) &&
			rightYaw.isFinite() &&
			rArmDiag.isFinite() &&
			rArmDiag > 1e-6
		val armCtrlMaskNow = (if (armCtrlLNow) 1 else 0) or (if (armCtrlRNow) 2 else 0)
		val pmask = computeArmPersistMaskLocked(armCtrlLNow, armCtrlRNow, lPersElig, rPersElig, nowSec)
		val pl = (pmask and 1) != 0
		val pr = (pmask and 2) != 0

		if (!bodyAllowed && armCtrlMaskNow == 0 && pmask == 0) {
			deactivateBgFusionOnHold()
			return false
		}

		if (bodyAllowed || armCtrlMaskNow != 0) {
			bgFuseAccumDtS += dtClamped
			val needResolve = !hasBgTarget ||
				(bgRes.solveSeq != lastBgSolvedSeq) ||
				(bgFuseAccumDtS >= BG_SOLVE_INTERVAL_S) ||
				(bodyAllowed != lastBgBodyAllowed) ||
				(armCtrlMaskNow != lastBgArmCtrlMask)
			if (needResolve) {
				bgFuseAccumDtS = 0.0
				populateOtpeGreenMinEig(otpeGreenMinEig)
				val rcS = solveBgFusionStep(
					bgRes = bgRes,
					coup = coup,
					nowSec = nowSec,
					bodyAllowed = bodyAllowed,
					armCtrlLNow = armCtrlLNow,
					armCtrlRNow = armCtrlRNow,
					leftYaw = leftYaw,
					rightYaw = rightYaw,
					optMask = optMask,
					useYc = useYc,
				)
				if (rcS <= 0) {
					if (pmask == 0) {
						if (rcS == 0) {
							hasBgTarget = false
							lastBgSolvedSeq = bgRes.solveSeq
						}
						synchronized(applyStateLock) {
							clearArmPersistLocked(clearL = true, clearR = true)
						}
						deactivateBgFusionOnHold()
						return false
					}
					bgAnchored.fill(false)
					lastBgBodyAllowed = false
					lastBgArmCtrlMask = 0
				} else {
					synchronized(applyStateLock) {
						hasBgTarget = true
						lastBgSolvedSeq = bgRes.solveSeq
						lastBgBodyAllowed = bodyAllowed
						lastBgArmCtrlMask = armCtrlMaskNow
						if (armCtrlLNow && bgAnchored[IkDefaults.IMU_L_UA] && armCtrlAnchored[0] && bgDeltaTargetDeg[IkDefaults.IMU_L_UA].isFinite()) {
							val sig7 = bgRes.sigmaBgDeg[IkDefaults.IMU_L_UA]
							val s0L = if (sig7.isFinite() && sig7 > 3.5) sig7 else 3.5
							armTgtTpubL = nowSec
							armTgtVar0L = s0L * s0L
						}
						if (armCtrlRNow && bgAnchored[IkDefaults.IMU_R_UA] && armCtrlAnchored[1] && bgDeltaTargetDeg[IkDefaults.IMU_R_UA].isFinite()) {
							val sig8 = bgRes.sigmaBgDeg[IkDefaults.IMU_R_UA]
							val s0R = if (sig8.isFinite() && sig8 > 3.5) sig8 else 3.5
							armTgtTpubR = nowSec
							armTgtVar0R = s0R * s0R
						}
					}
				}
			} else {
				synchronized(applyStateLock) {
					if (armCtrlLNow && bgAnchored[IkDefaults.IMU_L_UA] && armCtrlAnchored[0] && bgDeltaTargetDeg[IkDefaults.IMU_L_UA].isFinite()) {
						armTgtTpubL = nowSec
					}
					if (armCtrlRNow && bgAnchored[IkDefaults.IMU_R_UA] && armCtrlAnchored[1] && bgDeltaTargetDeg[IkDefaults.IMU_R_UA].isFinite()) {
						armTgtTpubR = nowSec
					}
				}
			}
		} else {
			for (k in 0 until 7) bgAnchored[k] = false
			lastBgBodyAllowed = false
			lastBgArmCtrlMask = 0
			bgFuseAccumDtS = 0.0
		}

		if (pl) {
			bgAnchored[IkDefaults.IMU_L_UA] = true
		} else if (!armCtrlLNow) {
			bgAnchored[IkDefaults.IMU_L_UA] = false
		}
		if (pr) {
			bgAnchored[IkDefaults.IMU_R_UA] = true
		} else if (!armCtrlRNow) {
			bgAnchored[IkDefaults.IMU_R_UA] = false
		}

		if (!hasBgTarget && pmask == 0) {
			deactivateBgFusionOnHold()
			return false
		}

		val gazeAct = bgSidewaysGazeActive || liveSidewaysGazeActive
		stepBgSlewLocked(
			bgRes = bgRes,
			dtClamped = dtClamped,
			nowSec = nowSec,
			armCtrlLNow = armCtrlLNow,
			armCtrlRNow = armCtrlRNow,
			pl = pl,
			pr = pr,
			gazeAct = gazeAct,
		)
		return true
	}

	private fun stepMheDt(dtS: Double) {
		if (pausedForTracking || (wasInSeatedMode && seatedDriftEnabled) || bodyNonUprightAccumS >= NON_UPRIGHT_MHE_FREEZE_S) {
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			return
		}
		if (!isApplyingLive()) {
			synchronized(applyStateLock) {
				onlineAppliedYawDeg.fill(0.0)
				bgDeltaDeg.fill(0.0)
				bgDeltaTargetDeg.fill(0.0)
				bgAnchored.fill(false)
				armCtrlAnchored.fill(false)
				hasBgTarget = false
				bgFusionActive = false
				lastBgBodyAllowed = false
				lastBgArmCtrlMask = 0
				lastOnlineStepDeg.fill(0.0)
				clearArmPersistLocked(clearL = true, clearR = true)
				appliedYawDeg.fill(0.0)
				appliedYawRad.fill(0f)
				combinedTargetYawDeg.fill(0.0)
			}
			return
		}
		if (!dtS.isFinite() || dtS <= 0.0) {
			synchronized(applyStateLock) {
				lastOnlineStepDeg.fill(0.0)
			}
			return
		}
		// Single atomic volatile reads of immutable worker output & coupling info (zero torn reads)
		val ctrl = liveControl
		val tgt = ctrl.targetSafeDeg
		val burst = ctrl.postSitBurst
		val coup = liveCoupling
		val svfNi = coup.svfNodeInfo
		val svfTni = coup.svfTestNodeInfo
		val svfChInfo = if (coup.svfChInfo.isFinite()) coup.svfChInfo else 0.0
		val hw = hasWaist
		val gaze = liveSidewaysGazeActive
		synchronized(applyStateLock) {
			for (i in 0 until NUM_IMUS) {
				// Bypass online SVF4/TinyOri actuation on controller-anchored arms so online never fights BgRef;
				// bumplessly fold any seated-drift onlineApplied delta into bgDeltaDeg on stand-up (0.000 deg step).
				if (i >= 7 && armCtrlAnchored[i - 7]) {
					val onI = if (onlineAppliedYawDeg[i].isFinite()) onlineAppliedYawDeg[i] else 0.0
					if (onI != 0.0) {
						val curBg = if (bgDeltaDeg[i].isFinite()) bgDeltaDeg[i] else 0.0
						bgDeltaDeg[i] = wrapDeg(curBg + onI)
						if (bgDeltaTargetDeg[i].isFinite()) {
							bgDeltaTargetDeg[i] = wrapDeg(bgDeltaTargetDeg[i] + onI)
						}
						onlineAppliedYawDeg[i] = 0.0
					}
					lastOnlineStepDeg[i] = 0.0
					continue
				}
				val cur = onlineAppliedYawDeg[i]
				val curSafe = if (cur.isFinite()) cur else 0.0
				val tgtI = tgt[i]
				if (!tgtI.isFinite()) {
					onlineAppliedYawDeg[i] = curSafe
					lastOnlineStepDeg[i] = 0.0
					continue
				}
				val diff = wrapDeg(tgtI - curSafe)
				val rateLim = if (!gaze && burst[i]) {
					val ks = if (i == IkDefaults.IMU_WAIST && !hw) IkDefaults.IMU_HIP else i
					val niRaw = if (svfNi[ks].isFinite()) svfNi[ks] else 0.0
					val tniRaw = if (svfTni[ks].isFinite()) svfTni[ks] else 0.0
					val niI = if (ks == IkDefaults.IMU_CHEST) max(niRaw, svfChInfo) else niRaw
					val tniI = if (ks == IkDefaults.IMU_CHEST) max(tniRaw, svfChInfo) else tniRaw
					val confI = smoothstep(300.0, 440.0, niI) * smoothstep(280.0, 420.0, tniI)
					val magI = smoothstep(8.0, 15.0, abs(diff)) * smoothstep(10.0, 15.0, abs(tgtI))
					MAX_SLEW_DEG_PER_S + 1.00 * confI * magI
				} else {
					MAX_SLEW_DEG_PER_S
				}
				val maxStep = rateLim * dtS
				val rawStep = MHE_GAIN * diff * dtS
				val step = rawStep.coerceIn(-maxStep, maxStep)
				val next = wrapDeg(curSafe + step)
				if (!next.isFinite()) {
					onlineAppliedYawDeg[i] = curSafe
					lastOnlineStepDeg[i] = 0.0
				} else {
					val snapZero = abs(tgtI) <= 1e-6 && abs(next) < 0.05
					val newOn = if (snapZero) 0.0 else next
					val actualStep = if (snapZero) wrapDeg(-curSafe) else step
					onlineAppliedYawDeg[i] = newOn
					val curBg = if (bgDeltaDeg[i].isFinite()) bgDeltaDeg[i] else 0.0
					if (curBg != 0.0 && actualStep * curBg > 0.0) {
						val handoff = if (actualStep > 0.0) min(actualStep, curBg) else max(actualStep, curBg)
						bgDeltaDeg[i] = wrapDeg(curBg - handoff)
						if (bgDeltaTargetDeg[i].isFinite()) {
							bgDeltaTargetDeg[i] = wrapDeg(bgDeltaTargetDeg[i] - handoff)
						}
						lastOnlineStepDeg[i] = actualStep - handoff
					} else {
						lastOnlineStepDeg[i] = actualStep
					}
				}
			}
			recomputeCombinedAppliedLocked()
		}
	}

	/**
	 * Strictly DOWNSTREAM application of rate-limited yaw correction onto skeleton bones
	 * (called right after `updateTransforms()`, BEFORE `updateBones()` and `rigidPip.update()`).
	 * Pure unit-quaternion rotations only -> 0.000 mm bone stretch!
	 */
	fun applyDownstreamToSkeleton(skeleton: HumanSkeleton) {
		if (!applyDownstreamBonesOnly(skeleton)) return
		val hasSeparateWaistAssigned = liveTracker(skeleton.hipTracker) != null && liveTracker(skeleton.waistTracker) != null
		copyYawSinCos7(hasSeparateWaistAssigned, downstreamYawW7, downstreamYawY7)
		skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(
			useAhYaw = true,
			yawW7 = downstreamYawW7,
			yawY7 = downstreamYawY7,
		)
	}

	/**
	 * Shared strictly-downstream coordinator: applies AutoHeading yaw and online mounting
	 * adjustment to direct tracker bones, optionally runs causal [HighDisturbanceTrackerFilter],
	 * and recomputes extended spine/pelvis/knee models so downstream IK sees consistent cleaned bones.
	 */
	@JvmOverloads
	fun applyDownstreamWithDisturbanceFilter(
		skeleton: HumanSkeleton,
		disturbanceFilter: HighDisturbanceTrackerFilter,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		nowNs: Long = System.nanoTime(),
		runDisturbanceFilter: Boolean = true,
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		if (skeleton.getPauseTracking()) return
		val ahApplied = applyDownstreamBonesOnly(skeleton)
		val omApplied = onlineMounting?.applyDownstreamToBones(skeleton) ?: false
		if (runDisturbanceFilter) {
			disturbanceFilter.update(skeleton, trackerPositionEstimator, this, nowNs, onlineMounting)
		} else if (disturbanceFilter.latestDampedCount > 0 || disturbanceFilter.isActive) {
			disturbanceFilter.clearDampedState()
		}
		if (ahApplied || omApplied || disturbanceFilter.latestDampedCount > 0) {
			val useAh = ahApplied && isApplyingLive()
			val hasSeparateWaistAssigned = liveTracker(skeleton.hipTracker) != null && liveTracker(skeleton.waistTracker) != null
			var omYcNz = false
			if (useAh || onlineMounting != null) {
				for (i in 0 until 7) {
					val s = if (i == 1 && !hasSeparateWaistAssigned) 0 else i
					var rad = if (useAh) getAppliedYawRad(s).toDouble() else 0.0
					if (onlineMounting != null) {
						val yc = onlineMounting.getYawCompRad(s).toDouble()
						if (abs(yc) > 1e-5) {
							rad += yc
							omYcNz = true
						}
					}
					if (rad != 0.0) {
						val h = 0.5 * rad
						downstreamYawW7[i] = cos(h).toFloat()
						downstreamYawY7[i] = sin(h).toFloat()
					} else {
						downstreamYawW7[i] = 1f
						downstreamYawY7[i] = 0f
					}
				}
			}
			skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(
				useAhYaw = useAh || omYcNz,
				yawW7 = downstreamYawW7,
				yawY7 = downstreamYawY7,
				disturbanceFilter = if (disturbanceFilter.latestDampedCount > 0) disturbanceFilter else null,
				onlineMounting = if (omApplied) onlineMounting else null,
			)
		}
	}

	/**
	 * Applies AutoHeading yaw strictly to direct tracker-driven bones and returns `true`
	 * if any yaw delta was non-zero, letting the caller run extended model recomputation
	 * AFTER downstream [HighDisturbanceTrackerFilter].
	 */
	internal fun applyDownstreamBonesOnly(skeleton: HumanSkeleton): Boolean {
		if (!isApplyingLive() || skeleton.getPauseTracking()) return false
		synchronized(applyStateLock) {
			var anyNonZero = false
			for (i in 0 until NUM_IMUS) {
				if ((optical6DofMask and (1 shl i)) == 0 && abs(appliedYawRad[i]) > 1e-5f) {
					anyNonZero = true
					break
				}
			}
			if (!anyNonZero) return false

			val hip = skeleton.hipTracker
			val waist = skeleton.waistTracker
			val chest = skeleton.chestTracker
			val upperChest = skeleton.upperChestTracker
			val lTh = skeleton.leftUpperLegTracker
			val rTh = skeleton.rightUpperLegTracker
			val lSh = skeleton.leftLowerLegTracker
			val rSh = skeleton.rightLowerLegTracker
			val lFoot = skeleton.leftFootTracker
			val rFoot = skeleton.rightFootTracker
			val lUa = skeleton.leftUpperArmTracker
			val rUa = skeleton.rightUpperArmTracker
			val lLa = skeleton.leftLowerArmTracker
			val rLa = skeleton.rightLowerArmTracker
			val lHand = skeleton.leftHandTracker
			val rHand = skeleton.rightHandTracker

			// 0: HIP (matches HumanSkeleton.updateSpineTransforms priority: hip -> waist -> chest -> upperChest)
			val hipOutSlot = when {
				hip != null -> 0
				waist != null -> 0
				chest != null -> 2
				upperChest != null -> 2
				else -> 0
			}
			rotateBoneYaw(skeleton.hipBone, hipOutSlot)
			rotateBoneYaw(skeleton.hipTrackerBone, hipOutSlot)
			rotateBoneYaw(skeleton.leftHipBone, hipOutSlot)
			rotateBoneYaw(skeleton.rightHipBone, hipOutSlot)

			// 1: WAIST (matches HumanSkeleton.updateSpineTransforms priority: waist -> chest -> hip -> upperChest)
			val hasSeparateWaist = (liveTracker(hip) != null && liveTracker(waist) != null)
			val waistSlot = when {
				waist != null -> if (hasSeparateWaist) 1 else 0
				chest != null -> 2
				hip != null -> 0
				upperChest != null -> 2
				else -> 0
			}
			rotateBoneYaw(skeleton.waistBone, waistSlot)

			// 2: CHEST / UPPER CHEST
			if ((chest != null || upperChest != null) && (optical6DofMask and (1 shl 2)) == 0 && abs(appliedYawRad[2]) > 1e-5f) {
				rotateBoneYaw(skeleton.chestBone, 2)
				val slot2DrivesUpperChest = (upperChest == null || chest == null)
				if (slot2DrivesUpperChest) {
					rotateBoneYaw(skeleton.upperChestBone, 2)
					rotateBoneYaw(skeleton.chestTrackerBone, 2)
					skeleton.syncUpperChestDerivedArmBonesFromUpperChest()
				}
			}

			// 3, 4: L_THIGH, R_THIGH (recompute extendedKneeTrackerBone post-AutoHeading from yaw-corrected thigh + shin)
			val lThSlot = if (lTh != null) 3 else hipOutSlot
			rotateBoneYaw(skeleton.leftUpperLegBone, lThSlot)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = true)) {
				rotateBoneYaw(skeleton.leftKneeTrackerBone, lThSlot)
			}
			val rThSlot = if (rTh != null) 4 else hipOutSlot
			rotateBoneYaw(skeleton.rightUpperLegBone, rThSlot)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = false)) {
				rotateBoneYaw(skeleton.rightKneeTrackerBone, rThSlot)
			}

			// 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
			val lShSlot = if (lSh != null) 5 else lThSlot
			rotateBoneYaw(skeleton.leftLowerLegBone, lShSlot)
			if (lFoot == null) {
				rotateBoneYaw(skeleton.leftFootBone, lShSlot)
				rotateBoneYaw(skeleton.leftFootTrackerBone, lShSlot)
			}
			val rShSlot = if (rSh != null) 6 else rThSlot
			rotateBoneYaw(skeleton.rightLowerLegBone, rShSlot)
			if (rFoot == null) {
				rotateBoneYaw(skeleton.rightFootBone, rShSlot)
				rotateBoneYaw(skeleton.rightFootTrackerBone, rShSlot)
			}

			// 7, 8: L_UA, R_UA
			// In HMD mode, upperArmTracker drives upperArmBone, elbowTrackerBone, and lowerArmBone (when no lower-arm tracker).
			// In controller mode (HumanSkeleton.updateArmTransforms L1675-1691), upperArmTracker still drives
			// elbowTrackerBone (and lowerArmBone when no lower-arm tracker exists), while handBone/handTrackerBone
			// are 6-DoF controller-owned and upperArmBone is not rewritten (so never rotate upperArmBone in controller mode).
			if (lUa != null && hasLeftArm && !lUa.needReset) {
				if (!skeleton.isTrackingLeftArmFromController) {
					rotateBoneYaw(skeleton.leftUpperArmBone, 7)
					rotateBoneYaw(skeleton.leftElbowTrackerBone, 7)
					if (lLa == null) {
						rotateBoneYaw(skeleton.leftLowerArmBone, 7)
						if (lHand == null) {
							rotateBoneYaw(skeleton.leftHandBone, 7)
							rotateBoneYaw(skeleton.leftHandTrackerBone, 7)
						}
					}
				} else {
					rotateBoneYaw(skeleton.leftElbowTrackerBone, 7)
					if (lLa == null) {
						rotateBoneYaw(skeleton.leftLowerArmBone, 7)
					}
				}
			}
			if (rUa != null && hasRightArm && !rUa.needReset) {
				if (!skeleton.isTrackingRightArmFromController) {
					rotateBoneYaw(skeleton.rightUpperArmBone, 8)
					rotateBoneYaw(skeleton.rightElbowTrackerBone, 8)
					if (rLa == null) {
						rotateBoneYaw(skeleton.rightLowerArmBone, 8)
						if (rHand == null) {
							rotateBoneYaw(skeleton.rightHandBone, 8)
							rotateBoneYaw(skeleton.rightHandTrackerBone, 8)
						}
					}
				} else {
					rotateBoneYaw(skeleton.rightElbowTrackerBone, 8)
					if (rLa == null) {
						rotateBoneYaw(skeleton.rightLowerArmBone, 8)
					}
				}
			}

			return true
		}
	}

	private fun ensureYawSinCosLocked(imuIdx: Int) {
		val rad = appliedYawRad[imuIdx]
		if (rad != cachedYawRad[imuIdx]) {
			cachedYawRad[imuIdx] = rad
			val h = 0.5f * rad
			cachedYawQuatW[imuIdx] = cos(h.toDouble()).toFloat()
			cachedYawQuatY[imuIdx] = sin(h.toDouble()).toFloat()
		}
	}

	/**
	 * Zero-allocation snapshot of the 7 lower/torso pure-Y yaw quaternion `(w, y)` pairs
	 * (mirroring HIP into slot 1 when no separate waist tracker is connected).
	 */
	internal fun copyYawSinCos7(hasSeparateWaist: Boolean, outW7: FloatArray, outY7: FloatArray) {
		synchronized(applyStateLock) {
			ensureYawSinCosLocked(0)
			outW7[0] = cachedYawQuatW[0]
			outY7[0] = cachedYawQuatY[0]
			val waistIdx = if (hasSeparateWaist) 1 else 0
			if (hasSeparateWaist) ensureYawSinCosLocked(1)
			outW7[1] = cachedYawQuatW[waistIdx]
			outY7[1] = cachedYawQuatY[waistIdx]
			for (i in 2..6) {
				ensureYawSinCosLocked(i)
				outW7[i] = cachedYawQuatW[i]
				outY7[i] = cachedYawQuatY[i]
			}
		}
	}

	internal fun getYawQuat(imuIdx: Int): Quaternion = synchronized(applyStateLock) {
		ensureYawSinCosLocked(imuIdx)
		Quaternion(cachedYawQuatW[imuIdx], 0f, cachedYawQuatY[imuIdx], 0f)
	}

	private fun rotateBoneYaw(bone: Bone, imuIdx: Int) {
		if ((optical6DofMask and (1 shl imuIdx)) != 0) return
		val yawRad = appliedYawRad[imuIdx]
		if (abs(yawRad) <= 1e-5f) return
		ensureYawSinCosLocked(imuIdx)
		val yw = cachedYawQuatW[imuIdx]
		val yy = cachedYawQuatY[imuIdx]
		// getLocalRotation() already includes * bone.rotationOffset -> MUST use setRotationRaw()!
		// Multiply pure-Y yaw (yw, 0, yy, 0) * cur in primitives to avoid getYawQuat() value-class boxing.
		val cur = bone.getLocalRotation()
		val tw = yw * cur.w - yy * cur.y
		val tx = yw * cur.x + yy * cur.z
		val ty = yw * cur.y + yy * cur.w
		val tz = yw * cur.z - yy * cur.x
		val n2 = tw * tw + tx * tx + ty * ty + tz * tz
		val inv = if (n2 > 1e-24f) (1.0 / sqrt(n2.toDouble())).toFloat() else 1f
		bone.setRotationRaw(Quaternion(tw * inv, tx * inv, ty * inv, tz * inv))
	}

	fun refreshSnapshot(): HeadingSnapshot {
		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
	}

	private fun buildSnapshot(): HeadingSnapshot = synchronized(ringLock) {
		buildSnapshotLocked()
	}

	private fun buildSnapshotLocked(): HeadingSnapshot {
		val fillSec = ring5Count * SAMPLE_DT_5
		val appCopy: DoubleArray
		val tgtCopy: DoubleArray
		synchronized(applyStateLock) {
			appCopy = appliedYawDeg.copyOf()
			tgtCopy = DoubleArray(NUM_IMUS) { i ->
				val onT = if (targetSafeDeg[i].isFinite()) targetSafeDeg[i] else 0.0
				computeCombinedTargetLocked(i, onT)
			}
		}
		val oriCopy = lastOriObsDeg.copyOf()
		val svfCopy = lastSvfObsDeg.copyOf()
		val upFrac = lastUprightFrac
		val svfBand = lastSvfBandOk
		val inferMs = lastWorkerInferMs
		var maxApp = 0.0
		var maxTgt = 0.0
		for (i in 0 until NUM_IMUS) {
			maxApp = max(maxApp, abs(appCopy[i]))
			maxTgt = max(maxTgt, abs(tgtCopy[i]))
		}
		val stateStr = when {
			!enabled -> "OFF"
			pausedForCalibration -> "PAUSED_CALIB"
			pausedForTracking -> "PAUSED_TRACKING"
			net == null -> "UNAVAILABLE"
			fillSec < MIN_5HZ_FRAMES * SAMPLE_DT_5 -> "WARMING"
			upFrac < UPRIGHT_FRAC_MIN -> "PAUSED_POSTURE"
			maxApp > 0.5 || maxTgt > 0.5 -> "CORRECTING"
			else -> "MONITORING"
		}
		return HeadingSnapshot(
			enabled = enabled,
			active = isApplyingLive(),
			state = stateStr,
			uprightFrac = upFrac,
			svfBandOk = svfBand,
			bufferFillSec = fillSec,
			lastInferMs = inferMs,
			maxAppliedDeg = maxApp,
			appliedYawDeg = appCopy,
			targetSafeDeg = tgtCopy,
			oriObsDeg = oriCopy,
			svfObsDeg = svfCopy,
			standingHmdY = yStandM,
		)
	}
}

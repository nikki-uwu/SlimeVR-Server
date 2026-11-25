package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.Bone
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
 *  - Kinematic causal SVF4 (`OnlineStrapSelfID`: filtered bone accelerations, strap moments, and head-relative closure)
 *  - Stateless 5 Hz orientation-only neural estimator (`AutoHeadingOriKotlinNet`) on a single `Thread.MIN_PRIORITY`
 *    background daemon worker (`AutoHeading-Worker`) at 0.5 Hz (every 2 seconds)
 *  - Pure physical Upright + Non-Impact Gate (`0.00 deg` on kneeling, sitting, bends, cat-cow, crouch)
 *  - Walking-band + yaw-invariant closure `r >= 0.85` + excitation-gated baseline debiasing
 *  - Rate-limited `<= 0.5 deg/s` non-feedback yaw state applied only downstream of raw/adjusted inputs
 */
class AutoHeadingRecovery(
	private val strapId: OnlineStrapSelfID,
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
		const val POST_SIT_MIN_INFO = 450.0
		const val POST_SIT_MIN_DRIFT_DEG = 15.0
		const val SUSTAINED_NON_UPRIGHT_MIN_S = 15.0
		const val SUSTAINED_5HZ_SIT_MIN_S = 75.0
		const val RECENT_POSTURE_25HZ_FRAMES = 50 // 2.0 s @ 25 Hz
		const val RECENT_POSTURE_UPRIGHT_MIN = 0.30
		const val MHE_GAIN = 0.12
		const val MIN_EDGE_INFO = 180.0
		const val UPRIGHT_FRAC_MIN = 0.45
		const val MAX_PACKET_AGE_MS = OnlineStrapSelfID.MAX_AGE_MS
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private fun loadNetSafely(): AutoHeadingOriKotlinNet? = try {
			AutoHeadingOriKotlinNet.loadFromClasspath()
		} catch (e: Exception) {
			LogManager.severe("[AutoHeading] Failed to load bundled orientation weights: ${e.message}", e)
			null
		}

		fun wrapDeg(deg: Double): Double = IkMath.wrapDeg(deg)

		fun huber2dYawAlign(
			tx: DoubleArray,
			tz: DoubleArray,
			sx: DoubleArray,
			sz: DoubleArray,
			count: Int,
			deltaHub: Double = 0.5,
			nIter: Int = 6,
		): Pair<Double, Double> {
			val actIdx = IntArray(count)
			val w = DoubleArray(count)
			return huber2dYawAlignInto(tx, tz, sx, sz, count, actIdx, w, deltaHub, nIter)
		}

		private fun huber2dYawAlignInto(
			tx: DoubleArray,
			tz: DoubleArray,
			sx: DoubleArray,
			sz: DoubleArray,
			count: Int,
			actIdx: IntArray,
			w: DoubleArray,
			deltaHub: Double = 0.5,
			nIter: Int = 6,
		): Pair<Double, Double> {
			var nAct = 0
			for (i in 0 until count) {
				val m2 = tx[i] * tx[i] + tz[i] * tz[i] + sx[i] * sx[i] + sz[i] * sz[i]
				if (m2 > 0.25 * 0.25) {
					actIdx[nAct++] = i
				}
			}
			if (nAct < 8) return 0.0 to 0.0
			for (k in 0 until nAct) w[k] = 1.0
			var theta = 0.0
			for (it in 0 until nIter) {
				var dot = 0.0
				var crs = 0.0
				for (k in 0 until nAct) {
					val i = actIdx[k]
					val wk = w[k]
					dot += wk * (tx[i] * sx[i] + tz[i] * sz[i])
					crs += wk * (sz[i] * tx[i] - sx[i] * tz[i])
				}
				theta = atan2(crs, dot)
				val c = cos(theta)
				val s = sin(theta)
				for (k in 0 until nAct) {
					val i = actIdx[k]
					val rx = (c * sx[i] + s * sz[i]) - tx[i]
					val rz = (-s * sx[i] + c * sz[i]) - tz[i]
					w[k] = 1.0 / max(deltaHub, sqrt(rx * rx + rz * rz))
				}
			}
			val c = cos(theta)
			val s = sin(theta)
			var info = 0.0
			for (k in 0 until nAct) {
				val i = actIdx[k]
				info += w[k] * (tx[i] * (c * sx[i] + s * sz[i]) + tz[i] * (-s * sx[i] + c * sz[i]))
			}
			return theta to max(0.0, info)
		}

		internal fun isEdgeActiveForTopology(e: Int, dropWaist: Boolean, dropLeftArm: Boolean, dropRightArm: Boolean): Boolean = when (e) {
			0, 1 -> !dropWaist
			2, 3, 4, 5 -> true
			6 -> !dropLeftArm
			7 -> !dropRightArm
			IkDefaults.EDGE_HIP_CHEST_DIRECT -> dropWaist
			else -> false
		}

		/**
		 * Kinematic tree-path yaw propagation rooted strictly at `HMD -> CHEST(2)`.
		 * Supports 9-tracker, 7-tracker (no arms), and 6-tracker (direct `HIP->CHEST` edge 8, no arms).
		 */
		internal fun buildPathPropSvf4Result(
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
		): Svf4HeadingResult {
			val nEdgeSlots = dTst.size
			val dNet = DoubleArray(nEdgeSlots)
			val edgeOk = BooleanArray(nEdgeSlots)
			for (e in 0 until nEdgeSlots) {
				if (!isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm)) continue
				if (calLocked) {
					if (calEdgeLocked[e] && infTst[e] >= MIN_EDGE_INFO && calEdgeInfo[e] >= MIN_EDGE_INFO) {
						dNet[e] = wrapDeg((dTst[e] - calEdgeYaw[e]) * RAD_TO_DEG) * DEG_TO_RAD
						edgeOk[e] = true
					}
				} else if (infTst[e] >= MIN_EDGE_INFO) {
					dNet[e] = dTst[e]
					edgeOk[e] = true
				}
			}

			val chOk = if (calLocked) {
				calChLocked && (infChTst >= MIN_EDGE_INFO * 0.5) && (calChInfo >= MIN_EDGE_INFO * 0.5)
			} else {
				infChTst >= MIN_EDGE_INFO * 0.5
			}
			val dChNet = if (chOk) {
				if (calLocked) wrapDeg((dChTst - calChYaw) * RAD_TO_DEG) * DEG_TO_RAD else dChTst
			} else {
				0.0
			}

			val roomRad = DoubleArray(NUM_IMUS)
			val roomOk = BooleanArray(NUM_IMUS)
			val nodeInfo = DoubleArray(NUM_IMUS)
			val testNodeInfo = DoubleArray(NUM_IMUS)

			if (chOk) {
				// CHEST(2) anchored directly to HMD
				roomOk[2] = true
				roomRad[2] = dChNet
				nodeInfo[2] = infChTst
				testNodeInfo[2] = infChTst

				if (dropWaist) {
					// 6-tracker direct HIP(0) -> CHEST(2) edge 8
					val eDir = IkDefaults.EDGE_HIP_CHEST_DIRECT
					if (eDir < nEdgeSlots && edgeOk[eDir]) {
						roomOk[0] = true
						roomRad[0] = roomRad[2] - dNet[eDir]
						nodeInfo[0] = infTst[eDir]
						testNodeInfo[0] = infTst[eDir]
						roomOk[1] = true
						roomRad[1] = roomRad[0]
						nodeInfo[1] = nodeInfo[0]
						testNodeInfo[1] = testNodeInfo[0]
					}
				} else if (edgeOk[1]) {
					// Reverse spine: CHEST(2) -> WAIST(1) via edge 1 -> HIP(0) via edge 0
					roomOk[1] = true
					roomRad[1] = roomRad[2] - dNet[1]
					nodeInfo[1] = infTst[1]
					testNodeInfo[1] = infTst[1]
					if (edgeOk[0]) {
						roomOk[0] = true
						roomRad[0] = roomRad[1] - dNet[0]
						nodeInfo[0] = infTst[0]
						testNodeInfo[0] = infTst[0]
					}
				}

				// Arms from CHEST(2): edge 6 (CHEST->L_UA=7), edge 7 (CHEST->R_UA=8)
				if (!dropLeftArm && edgeOk[6]) {
					roomOk[7] = true
					roomRad[7] = roomRad[2] + dNet[6]
					nodeInfo[7] = infTst[6]
					testNodeInfo[7] = infTst[6]
				}
				if (!dropRightArm && edgeOk[7]) {
					roomOk[8] = true
					roomRad[8] = roomRad[2] + dNet[7]
					nodeInfo[8] = infTst[7]
					testNodeInfo[8] = infTst[7]
				}

				// Legs ONLY if unbroken path reaches HIP(0)!
				if (roomOk[0]) {
					if (edgeOk[2]) {
						roomOk[3] = true
						roomRad[3] = roomRad[0] + dNet[2]
						nodeInfo[3] = infTst[2]
						testNodeInfo[3] = infTst[2]
						if (edgeOk[4]) {
							roomOk[5] = true
							roomRad[5] = roomRad[3] + dNet[4]
							nodeInfo[5] = infTst[4]
							testNodeInfo[5] = infTst[4]
						}
					}
					if (edgeOk[3]) {
						roomOk[4] = true
						roomRad[4] = roomRad[0] + dNet[3]
						nodeInfo[4] = infTst[3]
						testNodeInfo[4] = infTst[3]
						if (edgeOk[5]) {
							roomOk[6] = true
							roomRad[6] = roomRad[4] + dNet[5]
							nodeInfo[6] = infTst[5]
							testNodeInfo[6] = infTst[5]
						}
					}
				}
			}

			val corObsDeg = DoubleArray(NUM_IMUS) { k ->
				if (roomOk[k]) wrapDeg(roomRad[k] * RAD_TO_DEG) else 0.0
			}
			var meanR = 0.0
			var activeCount = 0
			for (e in 0 until nEdgeSlots) {
				if (isEdgeActiveForTopology(e, dropWaist, dropLeftArm, dropRightArm)) {
					meanR += rTst[e]
					activeCount++
				}
			}
			if (activeCount > 0) meanR /= activeCount
			val chInfoOut = if (roomOk[0]) infChTst else 0.0

			return Svf4HeadingResult(
				corObsDeg = corObsDeg,
				maskObs = roomOk,
				nodeInfo = nodeInfo,
				chInfo = chInfoOut,
				uprightFrac = upFrac,
				meanEdgeR = meanR,
				tstAcRms = tstAcRms,
				testNodeInfo = testNodeInfo,
				edgeOk = edgeOk,
				dNetRad = dNet,
			)
		}

		/**
		 * Fuses physical SVF4 yaw estimates with the 5 Hz orientation model (`AutoHeadingOriKotlinNet`).
		 * Enforces sideways-head protection, SVF4 disagreement vetoes during quiet standing or duck-foot stance,
		 * local edge-relative vetoes behind broken ancestor edges, and high-confidence post-sit SVF4 rescue.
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
		): FusedHeadingResult {
			if (upFrac < UPRIGHT_FRAC_MIN) {
				return FusedHeadingResult(
					fusObsDeg = DoubleArray(NUM_IMUS),
					fusSafeDeg = DoubleArray(NUM_IMUS),
					maskSafe = BooleanArray(NUM_IMUS),
					svfBandOk = false,
				)
			}
			val svfYawDeg = svf.corObsDeg
			val svfValid = svf.maskObs
			val svfNodeInfo = svf.nodeInfo
			val svfTestNodeInfo = svf.testNodeInfo
			val oriYawDeg = ori.corObsDeg
			val oriZeroFirmDeg = ori.corZfirmDeg
			val oriZeroFirmMask = ori.maskZfirm
			val oriActive = ori.activeMask
			val oriSigmaDeg = DoubleArray(NUM_IMUS) { idx -> if (idx == 0) ori.roomSigDeg else ori.relSigDeg[idx - 1] }

			val svfBandOk = (calAcRms in 0.20..1.25) && (tstAcRms in 0.20..1.25) && (svf.meanEdgeR >= 0.85)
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
				val nodeInfo = if (j == 0) svf.chInfo else svfNodeInfo[j]
				val nodeWeight = if (svfValid[j] && svfBandOk && nodeInfo >= MIN_EDGE_INFO) {
					0.50 * min(1.0, max(0.0, (nodeInfo - MIN_EDGE_INFO) / 500.0))
				} else {
					0.0
				}
				if (nodeWeight >= 0.18) {
					activeSvfVals[activeCount++] = svfYawDeg[j]
				}
			}
			val hasSvfRoom = (activeCount >= 2) || (svfValid[0] && svfBandOk && svf.chInfo >= 90.0)
			val svfRoomMed = if (activeCount > 0) IkMath.medianInPlace(activeSvfVals, activeCount) else svfYawDeg[0]
			val oriMedianZeroFirmDeg = if (activeOriCount > 0) IkMath.medianInPlace(activeOriZeroFirmVals, activeOriCount) else 0.0

			val fusObs = DoubleArray(NUM_IMUS)
			val fusSafe = DoubleArray(NUM_IMUS)
			val maskSafe = BooleanArray(NUM_IMUS)

			for (k in 0 until NUM_IMUS) {
				val edgeInfo = if (k == 0) svf.chInfo else svfNodeInfo[k]
				val testEdgeInfo = if (k == 0) svf.chInfo else svfTestNodeInfo[k]
				val svfEdgeValid = svfValid[k] && svfBandOk && (edgeInfo >= MIN_EDGE_INFO)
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

				if (svfEdgeValid && svfWeight >= 0.18) {
					// Require either shrunk-model confirmation or >= 3.2 deg physical SVF4 drift before pulling.
					if ((agreeDeg <= 8.0 && (oriZeroFirmMask[k] || abs(svfYawDeg[k]) >= 3.2)) || (sameSign && min(abs(svfYawDeg[k]), abs(oriYawDeg[k])) >= 4.0)) {
						val mag = abs(fusedYawDeg)
						if (mag > 3.2) {
							val ramp = min(1.0, (mag - 3.2) / 4.5)
							fusSafe[k] = sign(fusedYawDeg) * (mag - 2.4 * (1.0 - 0.5 * ramp)) * ramp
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
						val mag = abs(cappedYawDeg)
						if (mag > 3.2) {
							val ramp = min(1.0, (mag - 3.2) / 4.5)
							fusSafe[k] = sign(cappedYawDeg) * (mag - 2.4 * (1.0 - 0.5 * ramp)) * ramp
						}
					}
				} else {
					// Block uncorroborated room/relative yaw pulls during sideways looks, quiet standing, or SVF4 disagreement.
					val quietStanding = !svfBandOk && tstAcRms < 0.20
					val vetoedK = (recentSvfVeto != null && k < recentSvfVeto.size && recentSvfVeto[k])
					val edgeOppK = (edgeLocalOppose != null && k < edgeLocalOppose.size && edgeLocalOppose[k])
					val directSvfOppose = (svfEdgeValid && abs(wrapDeg(oriYawDeg[k] - svfYawDeg[k])) > 8.0) || edgeOppK
					if (!svfBandOk || !hasSvfRoom || abs(wrapDeg(oriRoomZeroFirmDeg - svfRoomMed)) > 8.0) {
						if (quietStanding || vetoedK || directSvfOppose) {
							fusSafe[k] = 0.0
						} else {
							val svfStrongCorroborated = svfBandOk &&
								activeCount >= 2 &&
								abs(svfRoomMed) >= 12.0 &&
								(svfRoomMed * oriRoomZeroFirmDeg > 0.0)
							val baseRoom = if (svfStrongCorroborated) svfRoomMed else 0.0
							val relOnly = wrapDeg(oriZeroFirmDeg[k] - oriMedianZeroFirmDeg)
							var cand = if (abs(relOnly) > 0.25) wrapDeg(baseRoom + relOnly) else baseRoom
							if (abs(cand) > 0.25 && (abs(relOnly) > 0.25 || abs(baseRoom) >= 3.2)) {
								if (baseRoom == 0.0 && abs(relOnly) <= 2.5) {
									cand = 0.0
								}
								fusSafe[k] = cand
							}
						}
					} else if (oriZeroFirmMask[k] && !vetoedK && !directSvfOppose) {
						fusSafe[k] = oriZeroFirmDeg[k]
					}
				}
				maskSafe[k] = abs(fusSafe[k]) > 0.25
			}
			return FusedHeadingResult(fusObs, fusSafe, maskSafe, svfBandOk)
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var pausedForCalibration: Boolean = false

	// Non-feedback applied yaw state (degrees & radians) updated at <= 0.5 deg/s
	private val appliedYawDeg = DoubleArray(NUM_IMUS)
	private val appliedYawRad = FloatArray(NUM_IMUS)
	private val targetSafeDeg = DoubleArray(NUM_IMUS)
	private val lastOriObsDeg = DoubleArray(NUM_IMUS)
	private val lastSvfObsDeg = DoubleArray(NUM_IMUS)

	// Standing HMD height tracker (auto-calibrated from upright active-HMD frames)
	@Volatile
	private var yStandM: Double = 1.60
	private var yStandSamples: Int = 0
	private var lastStandTickNs: Long = 0L
	private var hasHmdStandAnchor: Boolean = false
	private val hmdStandAnchorPos = FloatArray(3)
	private val hmdStandAnchorQ = FloatArray(4) { if (it == 3) 1f else 0f }
	private var hmdMoveClockS: Double = 0.0
	private var lastHmdMoveClockS: Double = 0.0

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

	private val zeroBurstFlags = BooleanArray(NUM_IMUS)

	@Volatile
	private var liveControl: ControlTarget = ControlTarget(DoubleArray(NUM_IMUS), zeroBurstFlags)

	// 5 Hz rolling ring buffer (synchronized by ringLock, touched only at 5 Hz!)
	private val ringLock = Any()
	private val ringQ5 = FloatArray(RING_5HZ_CAP * NUM_IMUS * 4)
	private val ringV5 = FloatArray(RING_5HZ_CAP * 3 * 7)
	private var ring5Write = 0
	private var ring5Count = 0
	private var ring5Gen = 0
	private var monotonic5HzTicks: Long = 0L

	// 25 Hz SVF4 rolling ring buffer (30 s) for online SVF4 yaw alignment & baseline lock
	private val ringAf = DoubleArray(RING_25HZ_CAP * NUM_IMUS * 3)
	private val ringKf = DoubleArray(RING_25HZ_CAP * NUM_IMUS * 9)
	private val ringAhf = DoubleArray(RING_25HZ_CAP * 3)
	private val ringUp = BooleanArray(RING_25HZ_CAP)
	private val ringWh = DoubleArray(RING_25HZ_CAP)
	private var ring25Write = 0
	private var ring25Count = 0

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

	// Timing & worker lifecycle
	private var last5HzNs: Long = 0L
	private var last25HzNs: Long = 0L
	private var lastMheNs: Long = 0L
	private var lastWorkerInferMs: Double = 0.0
	private var lastUprightFrac: Double = 0.0
	private var lastSvfBandOk: Boolean = false
	private var recentPostureHold: Boolean = false
	private val workerRunning = AtomicBoolean(false)
	private var workerThread: Thread? = null

	// Stationary & 0.0ms skip state + pre-allocated worker scratch (zero 660KB cycle allocs!)
	private var motionSinceLastInfer: Boolean = true
	private var hasEvaluatedSinceReset: Boolean = false
	private var hasPrev5HzMotionSample: Boolean = false
	private val prev5HzQ = FloatArray(NUM_IMUS * 4)
	private val prev5HzHmdPos = FloatArray(3)
	private val wsQ = FloatArray(RING_5HZ_CAP * NUM_IMUS * 4)
	private val wsV = FloatArray(RING_5HZ_CAP * 21)
	private val wsAf = DoubleArray(RING_25HZ_CAP * 27)
	private val wsKf = DoubleArray(RING_25HZ_CAP * 81)
	private val wsAhf = DoubleArray(RING_25HZ_CAP * 3)
	private val wsUp = BooleanArray(RING_25HZ_CAP)
	private val wsWh = DoubleArray(RING_25HZ_CAP)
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
	private val wsU6 = DoubleArray(6)

	// Cached Y-axis yaw quaternions to avoid 18x sin/cos per 200Hz tick
	private val cachedYawRad = FloatArray(NUM_IMUS)
	private val cachedYawQuatW = FloatArray(NUM_IMUS) { 1f }
	private val cachedYawQuatY = FloatArray(NUM_IMUS)

	@Volatile
	var lastSnapshot: HeadingSnapshot = buildSnapshot()
		private set

	fun isApplyingLive(): Boolean = enabled && !pausedForCalibration && net != null

	/**
	 * True when minimum 6 core IMU trackers (`CHEST`, `HIP`/`WAIST`, `L/R_THIGH`, `L/R_SHIN`)
	 * plus 6-DoF `HEAD` tracker are connected. Optional `WAIST` & `L/R_UPPER_ARM` are supported seamlessly.
	 */
	fun hasRequiredTrackers(skeleton: HumanSkeleton): Boolean {
		val head = skeleton.headTracker ?: return false
		if (!head.hasPosition || !head.hasRotation) return false
		val pelvis = skeleton.hipTracker ?: skeleton.waistTracker ?: return false
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return false
		val lTh = skeleton.leftUpperLegTracker ?: return false
		val rTh = skeleton.rightUpperLegTracker ?: return false
		val lSh = skeleton.leftLowerLegTracker ?: return false
		val rSh = skeleton.rightLowerLegTracker ?: return false
		return pelvis.hasRotation &&
			chest.hasRotation &&
			lTh.hasRotation &&
			rTh.hasRotation &&
			lSh.hasRotation &&
			rSh.hasRotation
	}

	fun isOperational(skeleton: HumanSkeleton): Boolean = isApplyingLive() && hasRequiredTrackers(skeleton)

	internal fun setActiveTopologyForTest(waist: Boolean, leftArm: Boolean, rightArm: Boolean) {
		synchronized(ringLock) {
			hasWaist = waist
			hasLeftArm = leftArm
			hasRightArm = rightArm
		}
		strapId.setActiveTopology(waist, leftArm, rightArm)
	}

	fun getAppliedYawRad(imuIdx: Int): Float = if (isApplyingLive()) appliedYawRad[imuIdx] else 0f

	fun getAppliedYawDegCopy(): DoubleArray = appliedYawDeg.copyOf()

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
			if (!enabled || pausedForCalibration) continue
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

	/**
	 * Called on any user reset (Full / Yaw / Mounting):
	 * Immediately zeroes applied yaw offset and clears rolling windows + SVF4 baseline lock.
	 */
	fun onUserReset() {
		synchronized(ringLock) {
			ring5Write = 0
			ring5Count = 0
			ring5Gen++
			monotonic5HzTicks = 0L
			ring25Write = 0
			ring25Count = 0
			calLocked = false
			calEdgeLocked.fill(false)
			calChLocked = false
			calN25Locked = 0
			calEdgeYaw.fill(0.0)
			calEdgeInfo.fill(0.0)
			calChYaw = 0.0
			calChInfo = 0.0
			calAcRms = 0.0
			elapsedSinceResetS = 0.0
			targetSafeDeg.fill(0.0)
			appliedYawDeg.fill(0.0)
			appliedYawRad.fill(0f)
			lastOriObsDeg.fill(0.0)
			lastSvfObsDeg.fill(0.0)
			lastUprightFrac = 0.0
			lastSvfBandOk = false
			motionSinceLastInfer = true
			hasEvaluatedSinceReset = false
			hasPrev5HzMotionSample = false
			lastSvfVetoClockS.fill(-1e9)
			hasHmdStandAnchor = false
			nonUprightAccumS = 0.0
			lastNonUpDurS = 0.0
			hadNonUprightStretch = false
			recentPostureHold = false
			standSeenClockS = Double.NaN
			publishControlLocked()
		}
		last5HzNs = 0L
		last25HzNs = 0L
		lastMheNs = 0L
		lastStandTickNs = 0L
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Called when [HmdRecenterGuard] applies a playspace world-Y yaw shift to all IMUs:
	 * flushes the rolling 5 Hz / 25 Hz step discontinuity cleanly so neither SVF4 nor TinyOri
	 * sees a fake teleport impulse, holds [targetSafeDeg] at current [appliedYawDeg] during refill,
	 * and keeps [monotonic5HzTicks] monotonic so veto / stand-up timers never rewind.
	 */
	fun onPlayspaceYawShift() {
		synchronized(ringLock) {
			ring5Write = 0
			ring5Count = 0
			ring5Gen++
			ring25Write = 0
			ring25Count = 0
			hasPrev5HzMotionSample = false
			hasHmdStandAnchor = false
			recentPostureHold = false
			motionSinceLastInfer = true
			System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
			publishControlLocked()
		}
		last5HzNs = 0L
		last25HzNs = 0L
	}

	/**
	 * Called when user toggles AutoHeading OFF/ON.
	 * Disabling bumps `ring5Gen` and resets rolling windows, baseline lock, veto memory, and targets
	 * so any in-flight background inference cannot publish and re-enabling starts 100% fresh.
	 */
	fun setEnabledState(enable: Boolean) {
		val changed = (enabled != enable)
		enabled = enable
		if (!enable) {
			synchronized(ringLock) {
				ring5Write = 0
				ring5Count = 0
				ring5Gen++
				monotonic5HzTicks = 0L
				ring25Write = 0
				ring25Count = 0
				calLocked = false
				calEdgeLocked.fill(false)
				calChLocked = false
				calN25Locked = 0
				calEdgeYaw.fill(0.0)
				calEdgeInfo.fill(0.0)
				calChYaw = 0.0
				calChInfo = 0.0
				calAcRms = 0.0
				elapsedSinceResetS = 0.0
				targetSafeDeg.fill(0.0)
				appliedYawDeg.fill(0.0)
				appliedYawRad.fill(0f)
				lastOriObsDeg.fill(0.0)
				lastSvfObsDeg.fill(0.0)
				lastUprightFrac = 0.0
				lastSvfBandOk = false
				lastWorkerInferMs = 0.0
				motionSinceLastInfer = true
				hasEvaluatedSinceReset = false
				hasPrev5HzMotionSample = false
				lastSvfVetoClockS.fill(-1e9)
				nonUprightAccumS = 0.0
				lastNonUpDurS = 0.0
				hadNonUprightStretch = false
				recentPostureHold = false
				standSeenClockS = Double.NaN
				publishControlLocked()
			}
			last5HzNs = 0L
			last25HzNs = 0L
			lastMheNs = 0L
		} else if (changed) {
			synchronized(ringLock) {
				motionSinceLastInfer = true
				hasEvaluatedSinceReset = false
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
		pausedForCalibration = paused
		if (paused) {
			synchronized(ringLock) {
				ring5Gen++
				recentPostureHold = false
				targetSafeDeg.fill(0.0)
				appliedYawDeg.fill(0.0)
				appliedYawRad.fill(0f)
				publishControlLocked()
			}
		}
		lastSnapshot = buildSnapshot()
	}

	/**
	 * Called from 200 Hz `HumanSkeleton.updatePose()` BEFORE any AutoHeading yaw is applied
	 * (strictly non-feedback!). Subsamples to 5 Hz & 25 Hz and advances smooth <= 0.5 deg/s MHE.
	 */
	fun ingestPreHeadingFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (!enabled) return
		val pelvis = skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker
		val head = skeleton.headTracker ?: return

		val hasSeparateWaist = (skeleton.hipTracker != null && waist != null)
		val hasL = (lUa != null)
		val hasR = (rUa != null)
		if (hasWaist != hasSeparateWaist || hasLeftArm != hasL || hasRightArm != hasR) {
			synchronized(ringLock) {
				hasWaist = hasSeparateWaist
				hasLeftArm = hasL
				hasRightArm = hasR
			}
		}

		val lHand = skeleton.leftHandTracker
		val rHand = skeleton.rightHandTracker

		// Never ingest or slew AutoHeading before a clean Mounting/Full reset or while active IMUs await reset
		if (!strapId.hasCleanReset ||
			pelvis.needReset ||
			(hasSeparateWaist && waist.needReset) ||
			chest.needReset ||
			lTh.needReset ||
			rTh.needReset ||
			lSh.needReset ||
			rSh.needReset ||
			(lUa != null && lUa.needReset) ||
			(rUa != null && rUa.needReset)
		) {
			lastMheNs = 0L
			return
		}

		// Skip stale/frozen Wi-Fi dropout frames (> 50 ms packet age on connected trackers) BEFORE slewing MHE
		if (!isFreshPacket(head, nowNs) ||
			!isFreshPacket(pelvis, nowNs) ||
			(hasSeparateWaist && !isFreshPacket(waist, nowNs)) ||
			!isFreshPacket(chest, nowNs) ||
			!isFreshPacket(lTh, nowNs) ||
			!isFreshPacket(rTh, nowNs) ||
			!isFreshPacket(lSh, nowNs) ||
			!isFreshPacket(rSh, nowNs) ||
			(lUa != null && !isFreshPacket(lUa, nowNs)) ||
			(rUa != null && !isFreshPacket(rUa, nowNs))
		) {
			lastMheNs = 0L
			return
		}

		// Advance smooth <= 0.5 deg/s MHE state even between background solves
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
		val ph = head.position
		val qh = head.getRotation()
		val rChY = strapId.rAdjLatest[2 * 9 + 4]
		val rHipY = strapId.rAdjLatest[0 * 9 + 4]
		val rLthY = strapId.rAdjLatest[3 * 9 + 4]
		val rRthY = strapId.rAdjLatest[4 * 9 + 4]
		val rLshY = strapId.rAdjLatest[5 * 9 + 4]
		val rRshY = strapId.rAdjLatest[6 * 9 + 4]
		updateStandingHmdY(ph, qh, rHipY, rChY, rLthY, rRthY, rLshY, rRshY, dtStand)

		// 5 Hz orientation buffer capture
		if (last5HzNs == 0L || (nowNs - last5HzNs) >= 195_000_000L) {
			last5HzNs = nowNs
			val qPelvis = pelvis.getRotation()
			push5HzFrame(
				qPelvis,
				if (hasSeparateWaist) waist.getRotation() else qPelvis,
				chest.getRotation(),
				lTh.getRotation(),
				rTh.getRotation(),
				lSh.getRotation(),
				rSh.getRotation(),
				lUa?.getRotation() ?: Quaternion.IDENTITY,
				rUa?.getRotation() ?: Quaternion.IDENTITY,
				ph,
				qh,
				lHand?.position ?: ph,
				lHand?.getRotation() ?: Quaternion.IDENTITY,
				rHand?.position ?: ph,
				rHand?.getRotation() ?: Quaternion.IDENTITY,
			)
		}

		// 25 Hz SVF4 buffer capture (reusing OnlineStrapSelfID's filtered a_f, K_f, ah_f)
		if (strapId.svfValid && (last25HzNs == 0L || (nowNs - last25HzNs) >= 39_000_000L)) {
			last25HzNs = nowNs
			val acx = strapId.aF[2 * 3 + 0]
			val acy = strapId.aF[2 * 3 + 1]
			val acz = strapId.aF[2 * 3 + 2]
			val acMag = sqrt(acx * acx + acy * acy + acz * acz)
			val upright = isUprightPosture(ph.y.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY) &&
				(acMag <= 3.2) &&
				(abs(acy) <= 2.8)
			push25HzSvfFrame(strapId.aF, strapId.kF, strapId.ahF, upright, strapId.hmdInstOmegaDegS)
		}
	}

	/**
	 * Direct deterministic ingestion for offline replay / JUnit tests.
	 */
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
	) {
		val rChY = strapId.rAdjLatest[2 * 9 + 4]
		val rHipY = strapId.rAdjLatest[0 * 9 + 4]
		val rLthY = strapId.rAdjLatest[3 * 9 + 4]
		val rRthY = strapId.rAdjLatest[4 * 9 + 4]
		val rLshY = strapId.rAdjLatest[5 * 9 + 4]
		val rRshY = strapId.rAdjLatest[6 * 9 + 4]
		if (!pausedForCalibration) elapsedSinceResetS += dtS.coerceIn(0.0, 0.25)
		updateStandingHmdY(pHmd, qHmd, rHipY, rChY, rLthY, rRthY, rLshY, rRshY, dtS)
		if (push5Hz) {
			push5HzFrame(
				qImu9[0], qImu9[1], qImu9[2], qImu9[3], qImu9[4], qImu9[5], qImu9[6], qImu9[7], qImu9[8],
				pHmd, qHmd, pLHand, qLHand, pRHand, qRHand,
			)
		}
		if (push25Hz && strapId.svfValid) {
			val acx = strapId.aF[2 * 3 + 0]
			val acy = strapId.aF[2 * 3 + 1]
			val acz = strapId.aF[2 * 3 + 2]
			val acMag = sqrt(acx * acx + acy * acy + acz * acz)
			val upright = isUprightPosture(pHmd.y.toDouble(), rChY, rHipY, rLthY, rRthY, rLshY, rRshY) &&
				(acMag <= 3.2) &&
				(abs(acy) <= 2.8)
			push25HzSvfFrame(strapId.aF, strapId.kF, strapId.ahF, upright, strapId.hmdInstOmegaDegS)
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
		if (phY < 0.78 * yStandM || rChY < 0.78 || rHipY < 0.78) return false
		val bothLegs = (min(rLthY, rRthY) >= 0.65) && (max(rLshY, rRshY) >= 0.45)
		val oneLegStance = (phY >= 0.88 * yStandM) &&
			((rLthY >= 0.80 && rLshY >= 0.65) || (rRthY >= 0.80 && rRshY >= 0.65))
		return bothLegs || oneLegStance
	}

	private fun isFreshPacket(tracker: Tracker, nowNs: Long): Boolean {
		val ldt = tracker.lastDataTickNs
		return ldt <= 0L || (nowNs - ldt) * 1e-6 <= MAX_PACKET_AGE_MS
	}

	private fun updateStandingHmdY(
		ph: Vector3,
		qH: Quaternion,
		rHipY: Double,
		rChY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
		dtS: Double,
	) {
		val dt = dtS.coerceIn(0.0, 0.5)
		hmdMoveClockS += dt
		if (!hasHmdStandAnchor) {
			hmdStandAnchorPos[0] = ph.x
			hmdStandAnchorPos[1] = ph.y
			hmdStandAnchorPos[2] = ph.z
			hmdStandAnchorQ[0] = qH.x
			hmdStandAnchorQ[1] = qH.y
			hmdStandAnchorQ[2] = qH.z
			hmdStandAnchorQ[3] = qH.w
			lastHmdMoveClockS = hmdMoveClockS
			hasHmdStandAnchor = true
		} else {
			val dx = (ph.x - hmdStandAnchorPos[0]).toDouble()
			val dy = (ph.y - hmdStandAnchorPos[1]).toDouble()
			val dz = (ph.z - hmdStandAnchorPos[2]).toDouble()
			val dist = sqrt(dx * dx + dy * dy + dz * dz)
			val n0 = sqrt(
				(qH.x * qH.x + qH.y * qH.y + qH.z * qH.z + qH.w * qH.w).toDouble(),
			)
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
					qH.x *
						hmdStandAnchorQ[0] +
						qH.y *
						hmdStandAnchorQ[1] +
						qH.z *
						hmdStandAnchorQ[2] +
						qH.w *
						hmdStandAnchorQ[3]
					).toDouble() *
					inv,
			).coerceIn(0.0, 1.0)
			val angDeg = 2.0 * acos(dot) * RAD_TO_DEG
			if (dist > 0.002 || angDeg > 0.5) {
				hmdStandAnchorPos[0] = ph.x
				hmdStandAnchorPos[1] = ph.y
				hmdStandAnchorPos[2] = ph.z
				hmdStandAnchorQ[0] = qH.x
				hmdStandAnchorQ[1] = qH.y
				hmdStandAnchorQ[2] = qH.z
				hmdStandAnchorQ[3] = qH.w
				lastHmdMoveClockS = hmdMoveClockS
			}
		}
		val hmdMovedRecently = (hmdMoveClockS - lastHmdMoveClockS) <= 2.0

		if (ph.y > 0.8f &&
			rChY > 0.94 &&
			rHipY > 0.94 &&
			rLthY > 0.94 &&
			rRthY > 0.94 &&
			rLshY > 0.85 &&
			rRshY > 0.85
		) {
			if (yStandSamples < 50) {
				if (yStandSamples < 5 || hmdMovedRecently) {
					yStandM = if (yStandSamples == 0) ph.y.toDouble() else 0.9 * yStandM + 0.1 * ph.y.toDouble()
					yStandSamples++
				}
			} else if (hmdMovedRecently && ph.y.toDouble() >= 0.88 * yStandM) {
				val alpha = (1.0 - exp(-dt / 15.0)).coerceIn(0.0, 0.05)
				yStandM += alpha * (ph.y.toDouble() - yStandM)
			}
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
			putPose(ringV5, vOff + 7, pL, qL)
			putPose(ringV5, vOff + 14, pR, qR)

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
		}
	}

	private fun push25HzSvfFrame(
		af: DoubleArray,
		kf: DoubleArray,
		ahf: DoubleArray,
		upright: Boolean,
		hmdOmegaDegS: Double = 0.0,
	) {
		var enteredRecentHold = false
		synchronized(ringLock) {
			val slot = ring25Write % RING_25HZ_CAP
			System.arraycopy(af, 0, ringAf, slot * 27, 27)
			System.arraycopy(kf, 0, ringKf, slot * 81, 81)
			System.arraycopy(ahf, 0, ringAhf, slot * 3, 3)
			ringUp[slot] = upright
			ringWh[slot] = hmdOmegaDegS
			ring25Write++
			if (ring25Count < RING_25HZ_CAP) ring25Count++

			// Fast 2 s posture-entry HOLD (~2 Hz): immediately freeze targetSafeDeg == appliedYawDeg
			// when sitting/kneeling/lying/crouching instead of waiting for the 30 s ring or next 3.5 s worker tick.
			if (ring25Count >= RECENT_POSTURE_25HZ_FRAMES && (ring25Write % 12 == 0)) {
				var nUp50 = 0
				val base50 = ring25Write - RECENT_POSTURE_25HZ_FRAMES + RING_25HZ_CAP * 16
				for (i in 0 until RECENT_POSTURE_25HZ_FRAMES) {
					if (ringUp[(base50 + i) % RING_25HZ_CAP]) nUp50++
				}
				val recent2sFrac = nUp50.toDouble() / RECENT_POSTURE_25HZ_FRAMES
				if (recent2sFrac < RECENT_POSTURE_UPRIGHT_MIN) {
					if (!recentPostureHold && !pausedForCalibration) {
						recentPostureHold = true
						System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
						lastUprightFrac = min(lastUprightFrac, recent2sFrac)
						lastSvfBandOk = false
						lastWorkerInferMs = 0.0
						publishControlLocked()
						enteredRecentHold = true
					}
				} else {
					recentPostureHold = false
				}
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
		val tLen: Int
		val genStart: Int
		val n25: Int
		val hadMotion: Boolean
		val nowRingSnapS: Double
		val standSeenSnapS: Double
		val lastNonUpSnapS: Double
		val dropWaistSnap: Boolean
		val dropLeftArmSnap: Boolean
		val dropRightArmSnap: Boolean

		synchronized(ringLock) {
			if (!enabled || pausedForCalibration) {
				lastSnapshot = buildSnapshot()
				return lastSnapshot
			}
			tLen = ring5Count
			genStart = ring5Gen
			if (tLen < MIN_5HZ_FRAMES) {
				lastSnapshot = buildSnapshot()
				return lastSnapshot
			}
			val start5 = (ring5Write - tLen + RING_5HZ_CAP * 16) % RING_5HZ_CAP
			for (i in 0 until tLen) {
				val s = (start5 + i) % RING_5HZ_CAP
				System.arraycopy(ringQ5, s * 36, wsQ, i * 36, 36)
				System.arraycopy(ringV5, s * 21, wsV, i * 21, 21)
			}

			n25 = ring25Count
			val start25 = (ring25Write - n25 + RING_25HZ_CAP * 16) % RING_25HZ_CAP
			for (i in 0 until n25) {
				val s = (start25 + i) % RING_25HZ_CAP
				System.arraycopy(ringAf, s * 27, wsAf, i * 27, 27)
				System.arraycopy(ringKf, s * 81, wsKf, i * 81, 81)
				System.arraycopy(ringAhf, s * 3, wsAhf, i * 3, 3)
				wsUp[i] = ringUp[s]
				wsWh[i] = ringWh[s]
			}
			hadMotion = motionSinceLastInfer
			nowRingSnapS = monotonic5HzTicks * SAMPLE_DT_5
			standSeenSnapS = standSeenClockS
			lastNonUpSnapS = lastNonUpDurS
			dropWaistSnap = !hasWaist
			dropLeftArmSnap = !hasLeftArm
			dropRightArmSnap = !hasRightArm
		}

		val timeSinceUprightS = if (!standSeenSnapS.isNaN()) max(0.0, nowRingSnapS - standSeenSnapS) else 999.0

		// Pre-inference fast upright gate (< 0.02 ms): non-upright postures HOLD appliedYawDeg (zero slew)!
		var effN25 = n25
		var upFrac = if (n25 >= 25) {
			var nUp25 = 0
			for (i in 0 until n25) if (wsUp[i]) nUp25++
			nUp25.toDouble() / n25
		} else {
			estimateUprightFrom5Hz(wsQ, wsV, tLen)
		}

		// Post-sit fast SVF4 tail mode: right after standing up (<= 30 s while sitting frames remain in ring),
		// once >= 6 s of upright frames exist, crop sitting frames out of the 25 Hz ring unconditionally so
		// sitting dilution never suppresses SVF4!
		if (!standSeenSnapS.isNaN() && timeSinceUprightS <= 30.0 && n25 >= POST_SIT_MIN_25HZ_FRAMES) {
			val postLen25 = min(n25, ((timeSinceUprightS + 2.0) * SAMPLE_HZ_25).toInt())
			if (postLen25 in POST_SIT_MIN_25HZ_FRAMES until n25) {
				val off25 = n25 - postLen25
				var nUpTail = 0
				for (i in off25 until n25) if (wsUp[i]) nUpTail++
				val tailUpFrac = nUpTail.toDouble() / postLen25
				if (tailUpFrac >= 0.70) {
					System.arraycopy(wsAf, off25 * 27, wsAf, 0, postLen25 * 27)
					System.arraycopy(wsKf, off25 * 81, wsKf, 0, postLen25 * 81)
					System.arraycopy(wsAhf, off25 * 3, wsAhf, 0, postLen25 * 3)
					System.arraycopy(wsUp, off25, wsUp, 0, postLen25)
					System.arraycopy(wsWh, off25, wsWh, 0, postLen25)
					effN25 = postLen25
					upFrac = tailUpFrac
				}
			}
		}

		val recent2sUpFrac = if (effN25 >= RECENT_POSTURE_25HZ_FRAMES) {
			var nUpRecent = 0
			val offRecent = effN25 - RECENT_POSTURE_25HZ_FRAMES
			for (i in offRecent until effN25) if (wsUp[i]) nUpRecent++
			nUpRecent.toDouble() / RECENT_POSTURE_25HZ_FRAMES
		} else {
			upFrac
		}

		if (upFrac < UPRIGHT_FRAC_MIN || recent2sUpFrac < RECENT_POSTURE_UPRIGHT_MIN) {
			val effUpFrac = min(upFrac, recent2sUpFrac)
			synchronized(ringLock) {
				if (genStart != ring5Gen || !enabled || pausedForCalibration) return lastSnapshot
				System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
				lastUprightFrac = effUpFrac
				lastSvfBandOk = false
				lastWorkerInferMs = 0.0
				publishControlLocked()
			}
			lastSnapshot = buildSnapshot()
			return lastSnapshot
		}

		// Explicit HMD-off-head / HMD-on-table pause gate (catches table-rest even on tall >= 1.7m tables!):
		// Check recent 15 s of 5 Hz poses + 25 Hz SVF4 accel: frozen HMD while body moves -> PAUSED_POSTURE (HOLD, 0.0 ms).
		if (isHmdOffHead(wsQ, wsV, tLen, wsAf, wsAhf, effN25)) {
			synchronized(ringLock) {
				if (genStart != ring5Gen || !enabled || pausedForCalibration) return lastSnapshot
				System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
				lastUprightFrac = 0.0
				lastSvfBandOk = false
				lastWorkerInferMs = 0.0
				publishControlLocked()
			}
			lastSnapshot = buildSnapshot()
			return lastSnapshot
		}

		if (allowStationarySkip && hasEvaluatedSinceReset && !hadMotion) {
			synchronized(ringLock) {
				if (genStart != ring5Gen || !enabled || pausedForCalibration) return lastSnapshot
				// Freeze target at current applied yaw when stationary so motionless periods have zero drift creep.
				System.arraycopy(appliedYawDeg, 0, targetSafeDeg, 0, NUM_IMUS)
				publishControlLocked()
				lastUprightFrac = upFrac
				lastWorkerInferMs = 0.0
			}
			lastSnapshot = buildSnapshot()
			return lastSnapshot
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
			BooleanArray(NUM_IMUS).apply {
				this[IkDefaults.IMU_L_UA] = dropLeftArmSnap
				this[IkDefaults.IMU_R_UA] = dropRightArmSnap
			}
		} else {
			null
		}

		val t0 = System.nanoTime()
		val ori = model.infer(
			wsQ,
			wsV,
			effTLen,
			maskHmd = false,
			paceSliceNs = paceSliceNs,
			shouldAbort = { ring5Gen != genStart || !enabled || pausedForCalibration },
			imuDropMask = imuDropMask,
			dropWaist = dropWaistSnap,
		)
		if (ring5Gen != genStart || !enabled || pausedForCalibration) return lastSnapshot

		val tstAcRms: Double
		val rawEdge: RawEdgeYaws?
		if (effN25 >= 25) {
			val (effMask, acRms) = burstTrimmedMaskAndAcRms(effN25, wsAf, wsUp)
			tstAcRms = acRms
			rawEdge = computeRawEdgeYaws(effN25, wsAf, wsKf, wsAhf, effMask, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap, wsWh)
		} else {
			tstAcRms = 0.0
			rawEdge = null
		}
		val inferMs = (System.nanoTime() - t0) * 1e-6

		// Lock/refine per-edge SVF4 baseline ONLY in initial [0..CAL_WINDOW_MAX_S] post-reset window,
		// defaulting uncalibrated slots to 0.0 deg thereafter (never baking late gyro drift!).
		synchronized(ringLock) {
			if (genStart != ring5Gen || !enabled || pausedForCalibration || recentPostureHold) return lastSnapshot

			val nowRingS = monotonic5HzTicks * SAMPLE_DT_5
			val inCalWindow = (elapsedSinceResetS <= CAL_WINDOW_MAX_S)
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

			val svf = if (rawEdge != null) {
				buildPathPropSvf4Result(
					dTst = rawEdge.dE,
					infTst = rawEdge.infE,
					rTst = rawEdge.rE,
					dChTst = rawEdge.dCh,
					infChTst = rawEdge.infCh,
					calLocked = calLocked,
					calEdgeLocked = calEdgeLocked,
					calEdgeYaw = calEdgeYaw,
					calEdgeInfo = calEdgeInfo,
					calChLocked = calChLocked,
					calChYaw = calChYaw,
					calChInfo = calChInfo,
					upFrac = upFrac,
					tstAcRms = tstAcRms,
					dropWaist = dropWaistSnap,
					dropLeftArm = dropLeftArmSnap,
					dropRightArm = dropRightArmSnap,
				)
			} else {
				Svf4HeadingResult(DoubleArray(NUM_IMUS), BooleanArray(NUM_IMUS), DoubleArray(NUM_IMUS), 0.0, 0.0, 0.0, 0.0)
			}

			val effCalAc = if (calLocked) calAcRms else svf.tstAcRms
			val svfBandActive = (effCalAc in 0.20..1.25) && (svf.tstAcRms in 0.20..1.25) && (svf.meanEdgeR >= 0.85)
			edgeLocalOpposeBuf.fill(false)
			if (svfBandActive) {
				for (k in 0 until NUM_IMUS) {
					val infK = if (k == 0) svf.chInfo else svf.nodeInfo[k]
					val accValidK = svf.maskObs[k] && (infK >= MIN_EDGE_INFO)
					if (accValidK) {
						if (abs(wrapDeg(ori.corObsDeg[k] - svf.corObsDeg[k])) > 8.0) {
							lastSvfVetoClockS[k] = nowRingS
						} else {
							lastSvfVetoClockS[k] = -1e9
						}
					}
				}
				// Preserve local edge-relative SVF4 veto even behind a weakly-excited ancestor edge.
				for (ed in OnlineStrapSelfID.ALL_EDGES) {
					if (!isEdgeActiveForTopology(ed.index, dropWaistSnap, dropLeftArmSnap, dropRightArmSnap)) continue
					if (ed.index < svf.edgeOk.size && svf.edgeOk[ed.index]) {
						val relOri = wrapDeg(ori.corObsDeg[ed.child] - ori.corObsDeg[ed.parent])
						val relSvf = wrapDeg(svf.dNetRad[ed.index] * RAD_TO_DEG)
						if (abs(wrapDeg(relOri - relSvf)) > 8.0) {
							edgeLocalOpposeBuf[ed.child] = true
							lastSvfVetoClockS[ed.child] = nowRingS
						} else if (!svf.maskObs[ed.child]) {
							lastSvfVetoClockS[ed.child] = -1e9
						}
					}
				}
			}
			for (k in 0 until NUM_IMUS) {
				recentSvfVetoBuf[k] = (nowRingS - lastSvfVetoClockS[k]) <= 90.0
			}

			val fused = fuseSvf4AndTinyOri(
				svf = svf,
				ori = ori,
				upFrac = upFrac,
				calAcRms = effCalAc,
				tstAcRms = svf.tstAcRms,
				calLocked = calLocked,
				recentSvfVeto = recentSvfVetoBuf,
				timeSinceUprightS = timeSinceUprightS,
				edgeLocalOppose = edgeLocalOpposeBuf,
				dropWaist = dropWaistSnap,
				dropLeftArm = dropLeftArmSnap,
				dropRightArm = dropRightArmSnap,
			)
			if (dropLeftArmSnap) fused.fusSafeDeg[IkDefaults.IMU_L_UA] = 0.0
			if (dropRightArmSnap) fused.fusSafeDeg[IkDefaults.IMU_R_UA] = 0.0
			if (dropWaistSnap) fused.fusSafeDeg[IkDefaults.IMU_WAIST] = fused.fusSafeDeg[IkDefaults.IMU_HIP]

			// Bounded 1.5 deg/s per-tracker post-sit burst slew gate: ONLY trackers with their OWN
			// high-confidence SVF4 (calInf >= 360, tstInf >= 450, |ka| >= 15 deg) within 45 s of stand-up
			// may burst-slew; low-confidence trackers (e.g. arms) remain strictly capped at 0.5 deg/s!
			val burstFlags = BooleanArray(NUM_IMUS)
			if (calLocked && fused.svfBandOk && timeSinceUprightS <= POST_SIT_BURST_WINDOW_S) {
				for (k in 0 until NUM_IMUS) {
					val infK = if (k == 0) svf.chInfo else svf.nodeInfo[k]
					val tstInfK = if (k == 0) svf.chInfo else svf.testNodeInfo[k]
					if (svf.maskObs[k] && infK >= 360.0 && tstInfK >= POST_SIT_MIN_INFO && abs(svf.corObsDeg[k]) >= POST_SIT_MIN_DRIFT_DEG) {
						burstFlags[k] = true
					}
				}
				if (dropWaistSnap) burstFlags[IkDefaults.IMU_WAIST] = burstFlags[IkDefaults.IMU_HIP]
				if (dropLeftArmSnap) burstFlags[IkDefaults.IMU_L_UA] = false
				if (dropRightArmSnap) burstFlags[IkDefaults.IMU_R_UA] = false
			}

			System.arraycopy(ori.corObsDeg, 0, lastOriObsDeg, 0, NUM_IMUS)
			System.arraycopy(svf.corObsDeg, 0, lastSvfObsDeg, 0, NUM_IMUS)
			System.arraycopy(fused.fusSafeDeg, 0, targetSafeDeg, 0, NUM_IMUS)
			publishControlLocked(burstFlags)
			lastUprightFrac = upFrac
			lastSvfBandOk = fused.svfBandOk
			lastWorkerInferMs = inferMs
			hasEvaluatedSinceReset = true
			motionSinceLastInfer = false
		}
		lastSnapshot = buildSnapshot()
		return lastSnapshot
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
		val inv = if (na > 1e-8 && nb > 1e-8) 1.0 / (na * nb) else 1.0
		val dot = abs((ax * bx + ay * by + az * bz + aw * bw) * inv).coerceIn(0.0, 1.0)
		return 2.0 * acos(dot) * RAD_TO_DEG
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
	 */
	private fun burstTrimmedMaskAndAcRms(
		n25: Int,
		af: DoubleArray,
		up: BooleanArray,
	): Pair<BooleanArray, Double> {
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
			return up to rawAcRms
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
			return wsMb to (mbAcSum / mbCount)
		}
		return up to rawAcRms
	}

	private data class RawEdgeYaws(
		val dE: DoubleArray,
		val infE: DoubleArray,
		val rE: DoubleArray,
		val dCh: Double,
		val infCh: Double,
	)

	private fun computeRawEdgeYaws(
		n25: Int,
		af: DoubleArray,
		kf: DoubleArray,
		ahf: DoubleArray,
		up: BooleanArray,
		dropWaist: Boolean = false,
		dropLeftArm: Boolean = false,
		dropRightArm: Boolean = false,
		wh: DoubleArray? = null,
	): RawEdgeYaws {
		var nUp = 0
		for (i in 0 until n25) if (up[i]) nUp++
		val dE = DoubleArray(totalEdges)
		val infE = DoubleArray(totalEdges)
		val rE = DoubleArray(totalEdges)
		if (nUp < 25) return RawEdgeYaws(dE, infE, rE, 0.0, 0.0)

		val apX = wsApX
		val apY = wsApY
		val apZ = wsApZ
		val acX = wsAcX
		val acY = wsAcY
		val acZ = wsAcZ
		val u6 = wsU6

		for (ed in OnlineStrapSelfID.ALL_EDGES) {
			if (!isEdgeActiveForTopology(ed.index, dropWaist, dropLeftArm, dropRightArm)) continue
			strapId.copyEdgeU(ed.index, u6)
			val upx = u6[0]
			val upy = u6[1]
			val upz = u6[2]
			val ucx = u6[3]
			val ucy = u6[4]
			val ucz = u6[5]
			var k = 0
			for (i in 0 until n25) {
				if (!up[i]) continue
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
				k++
			}
			val (th, inf) = huber2dYawAlignInto(apX, apZ, acX, acZ, nUp, wsActIdx, wsHubW, deltaHub = 0.5)
			dE[ed.index] = th
			infE[ed.index] = inf // already 25 Hz equivalent units!
			val ct = cos(th)
			val st = sin(th)
			var num = 0.0
			var np2 = 0.0
			var nc2 = 0.0
			for (m in 0 until nUp) {
				val rx = ct * acX[m] + st * acZ[m]
				val ry = acY[m]
				val rz = -st * acX[m] + ct * acZ[m]
				num += apX[m] * rx + apY[m] * ry + apZ[m] * rz
				np2 += apX[m] * apX[m] + apY[m] * apY[m] + apZ[m] * apZ[m]
				nc2 += rx * rx + ry * ry + rz * rz
			}
			rE[ed.index] = num / (sqrt(np2) * sqrt(nc2) + 1e-12)
		}

		// CHEST(2) -> HEAD: strictly require >= 25 calm upright frames (wHmd <= 180 deg/s) when wh is supplied;
		// never silently fall back to violent > 180 deg/s head spins!
		val uch = strapId.uChHat
		val dCh: Double
		val infCh: Double
		if (wh != null) {
			var nCalm = 0
			for (i in 0 until n25) {
				if (up[i] && wh[i] <= 180.0) nCalm++
			}
			if (nCalm < 25) {
				dCh = 0.0
				infCh = 0.0
			} else {
				var k = 0
				for (i in 0 until n25) {
					if (!up[i] || wh[i] > 180.0) continue
					val pA = i * 27 + 2 * 3
					val pK = i * 81 + 2 * 9
					acX[k] = af[pA + 0] + kf[pK + 0] * uch[0] + kf[pK + 1] * uch[1] + kf[pK + 2] * uch[2]
					acZ[k] = af[pA + 2] + kf[pK + 6] * uch[0] + kf[pK + 7] * uch[1] + kf[pK + 8] * uch[2]
					apX[k] = ahf[i * 3 + 0]
					apZ[k] = ahf[i * 3 + 2]
					k++
				}
				val res = huber2dYawAlignInto(apX, apZ, acX, acZ, k, wsActIdx, wsHubW, deltaHub = 0.5)
				dCh = res.first
				infCh = res.second
			}
		} else {
			var k = 0
			for (i in 0 until n25) {
				if (!up[i]) continue
				val pA = i * 27 + 2 * 3
				val pK = i * 81 + 2 * 9
				acX[k] = af[pA + 0] + kf[pK + 0] * uch[0] + kf[pK + 1] * uch[1] + kf[pK + 2] * uch[2]
				acZ[k] = af[pA + 2] + kf[pK + 6] * uch[0] + kf[pK + 7] * uch[1] + kf[pK + 8] * uch[2]
				apX[k] = ahf[i * 3 + 0]
				apZ[k] = ahf[i * 3 + 2]
				k++
			}
			val res = huber2dYawAlignInto(apX, apZ, acX, acZ, k, wsActIdx, wsHubW, deltaHub = 0.5)
			dCh = res.first
			infCh = res.second
		}
		return RawEdgeYaws(dE, infE, rE, dCh, infCh)
	}

	private fun stepMhe(nowNs: Long) {
		val dt = if (lastMheNs == 0L) {
			lastMheNs = nowNs
			return
		} else {
			val d = (nowNs - lastMheNs) * 1e-9
			lastMheNs = nowNs
			d.coerceIn(0.0, 0.25)
		}
		stepMheDt(dt)
	}

	internal fun setAppliedYawDegForTest(deg9: DoubleArray) {
		for (i in 0 until min(NUM_IMUS, deg9.size)) {
			appliedYawDeg[i] = deg9[i]
			appliedYawRad[i] = (deg9[i] * DEG_TO_RAD).toFloat()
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

	internal fun getCalEdgeInfoForTest(): DoubleArray = calEdgeInfo.copyOf()
	internal fun getCalEdgeLockedForTest(): BooleanArray = calEdgeLocked.copyOf()
	internal fun isCalChLockedForTest(): Boolean = calChLocked
	internal fun getCalChYawForTest(): Double = calChYaw
	internal fun getRing5CountForTest(): Int = synchronized(ringLock) { ring5Count }
	internal fun getTargetSafeDegForTest(): DoubleArray = liveControl.targetSafeDeg.copyOf()
	internal fun getMonotonicClockSForTest(): Double = synchronized(ringLock) { monotonic5HzTicks * SAMPLE_DT_5 }
	internal fun getLastSvfVetoClockSForTest(): DoubleArray = synchronized(ringLock) { lastSvfVetoClockS.copyOf() }
	internal fun setLastSvfVetoClockSForTest(idx: Int, clockS: Double) {
		synchronized(ringLock) {
			lastSvfVetoClockS[idx] = clockS
		}
	}
	internal fun getTimeSinceUprightForTest(): Double {
		synchronized(ringLock) {
			val nowS = monotonic5HzTicks * SAMPLE_DT_5
			return if (!standSeenClockS.isNaN()) max(0.0, nowS - standSeenClockS) else 999.0
		}
	}

	private fun stepMheDt(dtS: Double) {
		if (!isApplyingLive() || dtS <= 0.0) {
			for (i in 0 until NUM_IMUS) {
				appliedYawDeg[i] = 0.0
				appliedYawRad[i] = 0f
			}
			return
		}
		// Single atomic volatile read of immutable worker output (zero torn reads between target & per-tracker burst!)
		val ctrl = liveControl
		val tgt = ctrl.targetSafeDeg
		val burst = ctrl.postSitBurst
		for (i in 0 until NUM_IMUS) {
			val diff = wrapDeg(tgt[i] - appliedYawDeg[i])
			val rateLim = if (burst[i] && abs(diff) >= 6.0 && abs(tgt[i]) >= 12.0) {
				POST_SIT_BURST_SLEW_DEG_PER_S
			} else {
				MAX_SLEW_DEG_PER_S
			}
			val maxStep = rateLim * dtS
			val rawStep = MHE_GAIN * diff * dtS
			val step = rawStep.coerceIn(-maxStep, maxStep)
			val next = wrapDeg(appliedYawDeg[i] + step)
			if (abs(tgt[i]) <= 1e-6 && abs(next) < 0.05) {
				appliedYawDeg[i] = 0.0
				appliedYawRad[i] = 0f
			} else {
				appliedYawDeg[i] = next
				appliedYawRad[i] = (next * DEG_TO_RAD).toFloat()
			}
		}
	}

	/**
	 * Strictly DOWNSTREAM application of rate-limited yaw correction onto skeleton bones
	 * (called right after `updateTransforms()`, BEFORE `updateBones()` and `rigidPip.update()`).
	 * Pure unit-quaternion rotations only -> 0.000 mm bone stretch!
	 */
	fun applyDownstreamToSkeleton(skeleton: HumanSkeleton) {
		if (!isApplyingLive() || skeleton.getPauseTracking()) return
		var anyNonZero = false
		for (i in 0 until NUM_IMUS) {
			if (abs(appliedYawRad[i]) > 1e-5f) {
				anyNonZero = true
				break
			}
		}
		if (!anyNonZero) return

		// 0: HIP
		rotateBoneYaw(skeleton.hipBone, 0)
		rotateBoneYaw(skeleton.hipTrackerBone, 0)
		rotateBoneYaw(skeleton.leftHipBone, 0)
		rotateBoneYaw(skeleton.rightHipBone, 0)

		// 1: WAIST (mirrors HIP yaw when no separate waist tracker is connected)
		rotateBoneYaw(skeleton.waistBone, if (skeleton.waistTracker != null) 1 else 0)

		// 2: CHEST / UPPER CHEST
		rotateBoneYaw(skeleton.chestBone, 2)
		rotateBoneYaw(skeleton.upperChestBone, 2)
		rotateBoneYaw(skeleton.chestTrackerBone, 2)

		// 3, 4: L_THIGH, R_THIGH
		rotateBoneYaw(skeleton.leftUpperLegBone, 3)
		rotateBoneYaw(skeleton.leftKneeTrackerBone, 3)
		rotateBoneYaw(skeleton.rightUpperLegBone, 4)
		rotateBoneYaw(skeleton.rightKneeTrackerBone, 4)

		// 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
		rotateBoneYaw(skeleton.leftLowerLegBone, 5)
		if (skeleton.leftFootTracker == null) {
			rotateBoneYaw(skeleton.leftFootBone, 5)
			rotateBoneYaw(skeleton.leftFootTrackerBone, 5)
		}
		rotateBoneYaw(skeleton.rightLowerLegBone, 6)
		if (skeleton.rightFootTracker == null) {
			rotateBoneYaw(skeleton.rightFootBone, 6)
			rotateBoneYaw(skeleton.rightFootTrackerBone, 6)
		}

		// 7, 8: L_UA, R_UA (only when arms are driven from HMD/IMUs)
		if (!skeleton.isTrackingLeftArmFromController && skeleton.leftUpperArmTracker != null) {
			rotateBoneYaw(skeleton.leftUpperArmBone, 7)
			rotateBoneYaw(skeleton.leftElbowTrackerBone, 7)
			if (skeleton.leftLowerArmTracker == null) {
				rotateBoneYaw(skeleton.leftLowerArmBone, 7)
			}
		}
		if (!skeleton.isTrackingRightArmFromController && skeleton.rightUpperArmTracker != null) {
			rotateBoneYaw(skeleton.rightUpperArmBone, 8)
			rotateBoneYaw(skeleton.rightElbowTrackerBone, 8)
			if (skeleton.rightLowerArmTracker == null) {
				rotateBoneYaw(skeleton.rightLowerArmBone, 8)
			}
		}
	}

	private fun getYawQuat(imuIdx: Int): Quaternion {
		val rad = appliedYawRad[imuIdx]
		if (rad != cachedYawRad[imuIdx]) {
			cachedYawRad[imuIdx] = rad
			val h = 0.5f * rad
			cachedYawQuatW[imuIdx] = cos(h.toDouble()).toFloat()
			cachedYawQuatY[imuIdx] = sin(h.toDouble()).toFloat()
		}
		return Quaternion(cachedYawQuatW[imuIdx], 0f, cachedYawQuatY[imuIdx], 0f)
	}

	private fun rotateBoneYaw(bone: Bone, imuIdx: Int) {
		val yawRad = appliedYawRad[imuIdx]
		if (abs(yawRad) <= 1e-5f) return
		val qYaw = getYawQuat(imuIdx)
		// getLocalRotation() already includes * bone.rotationOffset -> MUST use setRotationRaw()!
		bone.setRotationRaw((qYaw * bone.getLocalRotation()).unit())
	}

	fun refreshSnapshot(): HeadingSnapshot {
		val snap = buildSnapshot()
		lastSnapshot = snap
		return snap
	}

	private fun buildSnapshot(): HeadingSnapshot {
		val fillSec: Double
		val appCopy: DoubleArray
		val tgtCopy: DoubleArray
		val oriCopy: DoubleArray
		val svfCopy: DoubleArray
		synchronized(ringLock) {
			fillSec = ring5Count * SAMPLE_DT_5
			appCopy = appliedYawDeg.copyOf()
			tgtCopy = targetSafeDeg.copyOf()
			oriCopy = lastOriObsDeg.copyOf()
			svfCopy = lastSvfObsDeg.copyOf()
		}
		var maxApp = 0.0
		var maxTgt = 0.0
		for (i in 0 until NUM_IMUS) {
			maxApp = max(maxApp, abs(appCopy[i]))
			maxTgt = max(maxTgt, abs(tgtCopy[i]))
		}
		val stateStr = when {
			!enabled -> "OFF"
			pausedForCalibration -> "PAUSED_CALIB"
			net == null -> "UNAVAILABLE"
			fillSec < MIN_5HZ_FRAMES * SAMPLE_DT_5 -> "WARMING"
			lastUprightFrac < UPRIGHT_FRAC_MIN -> "PAUSED_POSTURE"
			maxApp > 0.5 || maxTgt > 0.5 -> "CORRECTING"
			else -> "MONITORING"
		}
		return HeadingSnapshot(
			enabled = enabled,
			active = isApplyingLive(),
			state = stateStr,
			uprightFrac = lastUprightFrac,
			svfBandOk = lastSvfBandOk,
			bufferFillSec = fillSec,
			lastInferMs = lastWorkerInferMs,
			maxAppliedDeg = maxApp,
			appliedYawDeg = appCopy,
			targetSafeDeg = tgtCopy,
			oriObsDeg = oriCopy,
			svfObsDeg = svfCopy,
			standingHmdY = yStandM,
		)
	}
}

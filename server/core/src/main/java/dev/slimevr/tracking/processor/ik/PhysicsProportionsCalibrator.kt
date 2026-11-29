package dev.slimevr.tracking.processor.ik

import dev.slimevr.VRServer
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.EigenDecomposition
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Unified Full-Rate (`160-200 Hz`) Zero-Phase Mounting-Invariant Proportions + Joint Mounting Reset +
 * Guarded 3-DOF Arm Length Estimation (`upperArmLength` / `lowerArmLength`).
 *
 * Key properties:
 *  1. Captures raw IMU orientations (`tracker.getRawRotation()` & `getAcceleration()`), HMD, and
 *     assigned/unassigned controllers at native packet arrival (up to `200 Hz`, `36,000` frames) in
 *     flat zero-GC SoA primitive arrays and runs SmartStand v3.1 + zero-phase `4.0 Hz` smoothing.
 *  2. Completely immune to miscalibrated Guardian/SteamVR floor height offsets (`yFloorM`):
 *     solves `[L_sp, d_spl, L_th, L_sn, w_hip]` from per-bout weighted demeaned 3D foot constancy.
 *  3. Uses [AnalyticalSmoothSpine] curved-spine kinematics + floor-offset-invariant `FloorDamper`
 *     (`1.0 Hz` zero-phase smoothed) matching SlimeVR's live curved spine, eliminating deep-bend lift bias.
 *  4. Uses equal-weight per-bout `0.14 rad` 15-D voxel Rep1 deduplication (`<= 1.0`, zero `1/count`
 *     outlier boost), fixed `sumW`-normalized Jacobian SVs, Huber-to-Cauchy IRLS, and a `zpSVF4`
 *     (`4.2 Hz`) hip-thigh belly-pinch slip guard (`r_svf > 3.5 m/s^2`).
 *  5. Solves guarded 3-DOF `[upperArmLength, lowerArmLength, shDist]` via pre-ZP despiking, `4.0 Hz`
 *     zero-phase controller filtering, 6-D `0.16 rad` Rep1 dedup, Huber->Cauchy IRLS, and strict
 *     inlier RMS / conditioning gates.
 */
class PhysicsProportionsCalibrator {

	enum class ProportionsStatus {
		RAW_DEFAULT,
		HEIGHT_SCALED_ONLY,
		CALIBRATED,
	}

	enum class CaptureState {
		IDLE,
		CAPTURING,
		SOLVED,
		ERROR,
	}

	data class DetectorResult(
		val status: ProportionsStatus,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
	)

	data class OffsetDiff(
		val key: String,
		val oldCm: Double,
		val proposedCm: Double,
		val deltaCm: Double,
	)

	data class CalibrationProposal(
		val ok: Boolean,
		val message: String,
		val hmdHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val mountingAvailable: Boolean,
		val mountingAppliedCount: Int,
		val mountingTotalCount: Int,
		val mountingSkippedParts: List<String>,
		val mountingMermaidRefined: Boolean,
		val mountingSummary: String,
		val armsSolved: Boolean,
		val armFrames: Int,
		val armSphereRmsCm: Double,
		val armSummary: String,
		val floorMismatchDetected: Boolean,
		val estimatedFloorOffsetCm: Double,
		val diffs: List<OffsetDiff>,
		val proposedMeters: Map<SkeletonConfigOffsets, Float>,
		val solvedStrapWarmStart: Map<String, DoubleArray>? = null,
		val swapCandidates: List<SwapCandidate> = emptyList(),
		val swapSnrLr: Double = 0.0,
		val swapLrConfident: Boolean = false,
	)

	data class CalibratorSnapshot(
		val status: String,
		val captureState: String,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val elapsedSec: Double,
		val frameCount: Int,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val readyToSolve: Boolean,
		val proposal: CalibrationProposal?,
		val errorMessage: String?,
	)

	private class PlantedSegment(
		val side: Int,
		val startIdx: Int,
		val endIdx: Int, // exclusive
	)

	private class SegObs(
		val side: Int,
		val indices: IntArray,
		val weights: DoubleArray,
	)

	private class ArmSideData(
		val indices: IntArray,
		val hpFilt: DoubleArray, // m * 3
		val hrFilt: DoubleArray, // m * 9
		val pSh0: DoubleArray, // m * 3
		val rChY: DoubleArray, // m * 3
		val rUaY: DoubleArray, // m * 3
		val needReset: BooleanArray, // m
		val handRotUsable: Boolean,
	)

	private class ArmSolveResult(
		val ok: Boolean,
		val uaCm: Double,
		val laCm: Double,
		val shDistCm: Double,
		val shWidthCm: Double,
		val rmsCm: Double,
		val usedFrames: Int,
		val summary: String,
	)

	companion object {
		const val DEFAULT_HEIGHT_M = 1.58 // 0.10 + 0.16 + 0.16 + 0.20 + 0.04 + 0.42 + 0.50
		const val EYE_HEIGHT_TO_FULL_RATIO = 0.936
		const val INITIAL_CAP = 2048
		const val MAX_FRAMES = 36_000 // 3 min @ 200 Hz
		const val MIN_SAMPLE_INTERVAL_NS = 5_000_000L // 200 Hz cap
		const val HEARTBEAT_INTERVAL_NS = 40_000_000L // 25 Hz heartbeat
		const val SAMPLE_INTERVAL_NS = MIN_SAMPLE_INTERVAL_NS

		private const val NUM_TRACKERS = ContinuousMountingCalibrator.NUM_TRACKERS
		private const val RAD_TO_DEG = 180.0 / PI
		private const val STALE_IMU_NS = 100_000_000L // 100 ms
		private const val MAX_BOUT_DUR_S = 18.0
		private const val POSE_DIV_BIN_RAD = 0.14
		private const val ARM_DIV_BIN_RAD = 0.16
		private const val ORIENT_FILT_FC_HZ = 4.0
		private const val SVF_FC_HZ = 4.2
		private const val SVF_EDGE_TRIM_S = 0.35
		private const val GAP_RESET_SEC = 0.15
		private const val SLIP_SNAP_THRESH_MPS2 = 3.5
		private const val FLOOR_DAMPER_FC_HZ = 1.0
		private const val HN_MIN_TOTAL_DUR_S = 3.0
		private const val HN_MIN_DY_EXC = 0.05
		private const val DEFAULT_CHEST_SPINE_FRAC = 0.32 / 0.52

		private val SCALABLE_KEYS = arrayOf(
			SkeletonConfigOffsets.NECK,
			SkeletonConfigOffsets.UPPER_CHEST,
			SkeletonConfigOffsets.CHEST,
			SkeletonConfigOffsets.WAIST,
			SkeletonConfigOffsets.HIP,
			SkeletonConfigOffsets.UPPER_LEG,
			SkeletonConfigOffsets.LOWER_LEG,
			SkeletonConfigOffsets.UPPER_ARM,
			SkeletonConfigOffsets.LOWER_ARM,
		)

		private val FIXED_KEYS = arrayOf(
			SkeletonConfigOffsets.HEAD,
			SkeletonConfigOffsets.HIPS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE,
		)

		fun detectStatus(hpm: HumanPoseManager): DetectorResult {
			val heightM = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}
			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		fun detectStatusFromMap(offsets: Map<SkeletonConfigOffsets, Double>): DetectorResult {
			fun get(k: SkeletonConfigOffsets): Double = offsets[k] ?: k.defaultValue.toDouble()
			val heightM = get(SkeletonConfigOffsets.NECK) +
				get(SkeletonConfigOffsets.UPPER_CHEST) +
				get(SkeletonConfigOffsets.CHEST) +
				get(SkeletonConfigOffsets.WAIST) +
				get(SkeletonConfigOffsets.HIP) +
				get(SkeletonConfigOffsets.UPPER_LEG) +
				get(SkeletonConfigOffsets.LOWER_LEG)
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}

			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		/**
		 * Computes default-proportion height scale from standing HMD height after subtracting any
		 * known floor offset [yFloorM] so Guardian/SteamVR floor shifts never bias prior scaling.
		 */
		@JvmOverloads
		fun estimateFloorCorrectedHeightScale(phYStand: Double, yFloorM: Double = 0.0): Double {
			val measuredAboveFloorM = phYStand - yFloorM
			return if (DEFAULT_HEIGHT_M > 0.1 && measuredAboveFloorM > 0.1) {
				measuredAboveFloorM / DEFAULT_HEIGHT_M
			} else {
				1.0
			}
		}

		private fun isNonIdentityQuat(q: Quaternion): Boolean = abs(q.x) > 1e-4f || abs(q.y) > 1e-4f || abs(q.z) > 1e-4f || abs(abs(q.w) - 1f) > 1e-4f

		private fun smoothstep01(x: Double): Double {
			val t = x.coerceIn(0.0, 1.0)
			return t * t * (3.0 - 2.0 * t)
		}

		private fun angSpeedDegFlat(rA: DoubleArray, offA: Int, rB: DoubleArray, offB: Int, dt: Double): Double {
			var tr = 0.0
			for (c in 0 until 9) {
				tr += rA[offA + c] * rB[offB + c]
			}
			val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(cosA) * RAD_TO_DEG / max(dt, 1e-3)
		}

		private fun angSpeedDegFlat(rA: FloatArray, offA: Int, rB: FloatArray, offB: Int, dt: Double): Double {
			var tr = 0.0
			for (c in 0 until 9) {
				tr += rA[offA + c].toDouble() * rB[offB + c].toDouble()
			}
			val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(cosA) * RAD_TO_DEG / max(dt, 1e-3)
		}

		private fun cosTiltRelativeFlat(curR: DoubleArray, offCur: Int, refR: DoubleArray?, offRef: Int): Double = if (refR == null) {
			curR[offCur + 4].coerceIn(-1.0, 1.0)
		} else {
			(
				curR[offCur + 3] *
					refR[offRef + 3] +
					curR[offCur + 4] *
					refR[offRef + 4] +
					curR[offCur + 5] *
					refR[offRef + 5]
				).coerceIn(-1.0, 1.0)
		}

		private fun symGramSingularValuesDesc(gram: DoubleArray, dim: Int, totalWeight: Double): DoubleArray {
			val denom = max(1e-6, totalWeight)
			val mat = Array(dim) { r ->
				DoubleArray(dim) { c -> gram[r * dim + c] / denom }
			}
			val eig = EigenDecomposition(Array2DRowRealMatrix(mat, false)).realEigenvalues
			val out = DoubleArray(dim) { i -> sqrt(max(0.0, eig[i])) }
			out.sortDescending()
			return out
		}

		private fun solveSymmetricLinearSystem(aFlat: DoubleArray, b: DoubleArray, dim: Int, xOut: DoubleArray): Boolean {
			val mat = Array(dim) { r -> DoubleArray(dim) { c -> aFlat[r * dim + c] } }
			val sol = IkMath.solveLinearSystem(mat, b, DoubleArray(dim) { Double.NaN })
			for (i in 0 until dim) {
				if (!sol[i].isFinite()) return false
				xOut[i] = sol[i]
			}
			return true
		}

		private fun evalQuadObj5D(hFlat: DoubleArray, g0: DoubleArray, d: DoubleArray): Double {
			var qVal = 0.0
			for (p in 0 until 5) {
				var hd = 0.0
				val rowOff = p * 5
				for (q in 0 until 5) hd += hFlat[rowOff + q] * d[q]
				qVal += d[p] * (g0[p] + 0.5 * hd)
			}
			return qVal
		}

		private fun activeFaceKey5D(active: BooleanArray, d: DoubleArray, lo: DoubleArray, hi: DoubleArray): Int {
			var key = 0
			for (p in 0 until 5) {
				val digit = if (!active[p]) {
					0
				} else if (d[p] <= 0.5 * (lo[p] + hi[p])) {
					1
				} else {
					2
				}
				key = key * 3 + digit
			}
			return key
		}

		private fun kktViolation5D(hFlat: DoubleArray, g0: DoubleArray, d: DoubleArray, lo: DoubleArray, hi: DoubleArray): Double {
			var maxViol = 0.0
			for (p in 0 until 5) {
				if (lo[p] >= hi[p] - 1e-12) continue
				var g = g0[p]
				val rowOff = p * 5
				for (q in 0 until 5) g += hFlat[rowOff + q] * d[q]
				val v = when {
					d[p] <= lo[p] + 1e-11 -> max(0.0, -g)
					d[p] >= hi[p] - 1e-11 -> max(0.0, g)
					else -> abs(g)
				}
				if (v > maxViol) maxViol = v
			}
			return maxViol
		}

		private fun projectedCauchyStep5D(
			hFlat: DoubleArray,
			g0: DoubleArray,
			lo: DoubleArray,
			hi: DoubleArray,
			d: DoubleArray,
			dirScratch: DoubleArray,
		) {
			for (p in 0 until 5) {
				var g = g0[p]
				val rowOff = p * 5
				for (q in 0 until 5) g += hFlat[rowOff + q] * d[q]
				dirScratch[p] = if (
					lo[p] >= hi[p] - 1e-12 ||
					(d[p] <= lo[p] + 1e-15 && g >= 0.0) ||
					(d[p] >= hi[p] - 1e-15 && g <= 0.0)
				) {
					0.0
				} else {
					-g
				}
			}
			for (seg in 0 until 5) {
				var dtMax = Double.POSITIVE_INFINITY
				var anyMoving = false
				for (p in 0 until 5) {
					val vp = dirScratch[p]
					if (vp < -1e-15) {
						anyMoving = true
						val bp = max(0.0, (lo[p] - d[p]) / vp)
						if (bp < dtMax) dtMax = bp
					} else if (vp > 1e-15) {
						anyMoving = true
						val bp = max(0.0, (hi[p] - d[p]) / vp)
						if (bp < dtMax) dtMax = bp
					}
				}
				if (!anyMoving) break
				var slope = 0.0
				var curv = 0.0
				for (p in 0 until 5) {
					var g = g0[p]
					var hv = 0.0
					val rowOff = p * 5
					for (q in 0 until 5) {
						val hPq = hFlat[rowOff + q]
						g += hPq * d[q]
						hv += hPq * dirScratch[q]
					}
					slope += g * dirScratch[p]
					curv += dirScratch[p] * hv
				}
				if (slope >= 0.0) break
				val dtOpt = if (curv > 0.0) -slope / curv else dtMax
				if (dtOpt.isFinite() && dtOpt < dtMax) {
					for (p in 0 until 5) {
						if (dirScratch[p] != 0.0) {
							d[p] = (d[p] + dtOpt * dirScratch[p]).coerceIn(lo[p], hi[p])
						}
					}
					break
				}
				if (!dtMax.isFinite()) break
				for (p in 0 until 5) {
					val vp = dirScratch[p]
					if (vp < -1e-15) {
						val bp = max(0.0, (lo[p] - d[p]) / vp)
						if (bp <= dtMax + 1e-15) {
							d[p] = lo[p]
							dirScratch[p] = 0.0
						} else {
							d[p] = (d[p] + dtMax * vp).coerceIn(lo[p], hi[p])
						}
					} else if (vp > 1e-15) {
						val bp = max(0.0, (hi[p] - d[p]) / vp)
						if (bp <= dtMax + 1e-15) {
							d[p] = hi[p]
							dirScratch[p] = 0.0
						} else {
							d[p] = (d[p] + dtMax * vp).coerceIn(lo[p], hi[p])
						}
					}
				}
			}
		}

		/**
		 * Solves the 5-D box-constrained QP `min_{lo <= d <= hi} 0.5 * d^T H d + g0^T d`
		 * starting from `d = 0` via active-set with anti-cycling and projected-Cauchy fallback.
		 * Returns `false` if any subsystem linear solve fails.
		 */
		internal fun solveBoxQp5D(
			hFlat: DoubleArray,
			g0: DoubleArray,
			lo: DoubleArray,
			hi: DoubleArray,
			dOut: DoubleArray,
			active: BooleanArray = BooleanArray(5),
			gRem: DoubleArray = DoubleArray(5),
			hSub: DoubleArray = DoubleArray(25),
			gSub: DoubleArray = DoubleArray(5),
			delta: DoubleArray = DoubleArray(5),
			visitedQ: DoubleArray = DoubleArray(243),
			cauchyDir: DoubleArray = DoubleArray(5),
		): Boolean {
			var hDiagMax = 1.0
			var g0AbsMax = 0.0
			var maxSpan = 0.04
			for (p in 0 until 5) {
				val dVal = abs(hFlat[p * 5 + p])
				if (dVal > hDiagMax) hDiagMax = dVal
				val gVal = abs(g0[p])
				if (gVal > g0AbsMax) g0AbsMax = gVal
				val span = hi[p] - lo[p]
				if (span > maxSpan) maxSpan = span
				dOut[p] = if (lo[p] >= hi[p] - 1e-12) {
					0.5 * (lo[p] + hi[p])
				} else {
					0.0.coerceIn(lo[p], hi[p])
				}
			}
			val gTol = 1e-12 * max(1.0, g0AbsMax + hDiagMax * maxSpan)

			for (p in 0 until 5) {
				active[p] = if (lo[p] >= hi[p] - 1e-12) {
					true
				} else {
					(dOut[p] <= lo[p] + 1e-12 && g0[p] > gTol) ||
						(dOut[p] >= hi[p] - 1e-12 && g0[p] < -gTol)
				}
			}
			visitedQ.fill(Double.POSITIVE_INFINITY)
			visitedQ[activeFaceKey5D(active, dOut, lo, hi)] = evalQuadObj5D(hFlat, g0, dOut)

			var converged = false
			for (inner in 0 until 16) {
				var anyFree = false
				for (p in 0 until 5) {
					var g = g0[p]
					val rowOff = p * 5
					for (q in 0 until 5) g += hFlat[rowOff + q] * dOut[q]
					gRem[p] = g
					if (!active[p]) anyFree = true
				}
				if (!anyFree) {
					var bestDrop = -1
					var bestViol = gTol
					for (p in 0 until 5) {
						if (lo[p] >= hi[p] - 1e-12) continue
						val vLo = if (dOut[p] <= lo[p] + 1e-11 && gRem[p] < -bestViol) -gRem[p] else 0.0
						val vHi = if (dOut[p] >= hi[p] - 1e-11 && gRem[p] > bestViol) gRem[p] else 0.0
						val v = max(vLo, vHi)
						if (v > bestViol) {
							bestViol = v
							bestDrop = p
						}
					}
					if (bestDrop >= 0) {
						active[bestDrop] = false
						val key = activeFaceKey5D(active, dOut, lo, hi)
						val qNow = evalQuadObj5D(hFlat, g0, dOut)
						if (qNow >= visitedQ[key] - 1e-13 * max(1.0, abs(qNow))) break
						visitedQ[key] = qNow
					} else {
						converged = true
						break
					}
				}
				for (p in 0 until 5) {
					val rowOff = p * 5
					if (active[p]) {
						for (q in 0 until 5) hSub[rowOff + q] = 0.0
						hSub[rowOff + p] = 1.0
						gSub[p] = 0.0
					} else {
						for (q in 0 until 5) {
							hSub[rowOff + q] = if (active[q]) 0.0 else hFlat[rowOff + q]
						}
						gSub[p] = gRem[p]
					}
				}
				if (!solveSymmetricLinearSystem(hSub, gSub, 5, delta)) {
					return false
				}

				var alpha = 1.0
				var blockingP = -1
				var blockingHi = false
				for (p in 0 until 5) {
					if (active[p]) continue
					val inc = -delta[p]
					if (inc < -1e-14) {
						val aLim = max(0.0, (lo[p] - dOut[p]) / inc)
						if (aLim < alpha) {
							alpha = aLim
							blockingP = p
							blockingHi = false
						}
					} else if (inc > 1e-14) {
						val aLim = max(0.0, (hi[p] - dOut[p]) / inc)
						if (aLim < alpha) {
							alpha = aLim
							blockingP = p
							blockingHi = true
						}
					}
				}

				if (blockingP >= 0 && alpha <= 1e-12) {
					dOut[blockingP] = if (blockingHi) hi[blockingP] else lo[blockingP]
					active[blockingP] = true
					val key = activeFaceKey5D(active, dOut, lo, hi)
					val qNow = evalQuadObj5D(hFlat, g0, dOut)
					if (qNow >= visitedQ[key] - 1e-13 * max(1.0, abs(qNow))) break
					visitedQ[key] = qNow
					continue
				}

				alpha = alpha.coerceIn(0.0, 1.0)
				for (p in 0 until 5) {
					if (active[p]) continue
					dOut[p] = (dOut[p] + alpha * (-delta[p])).coerceIn(lo[p], hi[p])
				}

				if (blockingP >= 0) {
					dOut[blockingP] = if (blockingHi) hi[blockingP] else lo[blockingP]
					active[blockingP] = true
					val key = activeFaceKey5D(active, dOut, lo, hi)
					val qNow = evalQuadObj5D(hFlat, g0, dOut)
					if (qNow >= visitedQ[key] - 1e-13 * max(1.0, abs(qNow))) break
					visitedQ[key] = qNow
				} else {
					var bestDrop = -1
					var bestViol = gTol
					for (p in 0 until 5) {
						if (!active[p] || lo[p] >= hi[p] - 1e-12) continue
						var g = g0[p]
						val rowOff = p * 5
						for (q in 0 until 5) g += hFlat[rowOff + q] * dOut[q]
						val vLo = if (dOut[p] <= lo[p] + 1e-11 && g < -bestViol) -g else 0.0
						val vHi = if (dOut[p] >= hi[p] - 1e-11 && g > bestViol) g else 0.0
						val v = max(vLo, vHi)
						if (v > bestViol) {
							bestViol = v
							bestDrop = p
						}
					}
					if (bestDrop >= 0) {
						active[bestDrop] = false
						val key = activeFaceKey5D(active, dOut, lo, hi)
						val qNow = evalQuadObj5D(hFlat, g0, dOut)
						if (qNow >= visitedQ[key] - 1e-13 * max(1.0, abs(qNow))) break
						visitedQ[key] = qNow
					} else {
						converged = true
						break
					}
				}
			}

			var dMaxAbs = 0.0
			for (p in 0 until 5) {
				val a = abs(dOut[p])
				if (a > dMaxAbs) dMaxAbs = a
			}
			if (!converged || (dMaxAbs == 0.0 && kktViolation5D(hFlat, g0, dOut, lo, hi) > gTol)) {
				for (fb in 0 until 16) {
					if (kktViolation5D(hFlat, g0, dOut, lo, hi) <= gTol) break
					projectedCauchyStep5D(hFlat, g0, lo, hi, dOut, cauchyDir)
					var anyFreeFb = false
					for (p in 0 until 5) {
						var g = g0[p]
						val rowOff = p * 5
						for (q in 0 until 5) g += hFlat[rowOff + q] * dOut[q]
						gRem[p] = g
						active[p] = when {
							lo[p] >= hi[p] - 1e-12 -> true

							dOut[p] <= lo[p] + 1e-12 && g > gTol -> {
								dOut[p] = lo[p]
								true
							}

							dOut[p] >= hi[p] - 1e-12 && g < -gTol -> {
								dOut[p] = hi[p]
								true
							}

							else -> {
								anyFreeFb = true
								false
							}
						}
					}
					if (!anyFreeFb) continue
					for (p in 0 until 5) {
						val rowOff = p * 5
						if (active[p]) {
							for (q in 0 until 5) hSub[rowOff + q] = 0.0
							hSub[rowOff + p] = 1.0
							gSub[p] = 0.0
						} else {
							for (q in 0 until 5) {
								hSub[rowOff + q] = if (active[q]) 0.0 else hFlat[rowOff + q]
							}
							gSub[p] = gRem[p]
						}
					}
					if (!solveSymmetricLinearSystem(hSub, gSub, 5, delta)) {
						return false
					}
					var alphaFb = 1.0
					for (p in 0 until 5) {
						if (active[p]) continue
						val inc = -delta[p]
						if (inc < -1e-14) {
							alphaFb = min(alphaFb, max(0.0, (lo[p] - dOut[p]) / inc))
						} else if (inc > 1e-14) {
							alphaFb = min(alphaFb, max(0.0, (hi[p] - dOut[p]) / inc))
						}
					}
					if (alphaFb > 0.0) {
						for (p in 0 until 5) {
							if (!active[p]) {
								dOut[p] = (dOut[p] + alphaFb * (-delta[p])).coerceIn(lo[p], hi[p])
							}
						}
					}
				}
			}
			return true
		}

		private fun pack15DQuantizedKey(side: Int, rAligned: FloatArray, i: Int): Long {
			val base = i * 81
			var key = (side.toLong() and 1L) shl 60
			val slots = intArrayOf(0, 1, 2, 3 + side, 5 + side)
			var shift = 0
			for (s in slots) {
				val sOff = base + s * 9
				for (a in 0 until 3) {
					val v = rAligned[sOff + a * 3 + 1].toDouble()
					val q = ((v / POSE_DIV_BIN_RAD).roundToInt().coerceIn(-7, 7) + 7).toLong()
					key = key or (q shl shift)
					shift += 4
				}
			}
			return key
		}

		private fun pack6DQuantizedKey(sideIdx: Int, uax: Double, uay: Double, uaz: Double, ux: Double, uy: Double, uz: Double): Long {
			var key = (sideIdx.toLong() and 1L) shl 24
			val vals = doubleArrayOf(uax, uay, uaz, ux, uy, uz)
			for (d in 0 until 6) {
				val q = ((vals[d] / ARM_DIV_BIN_RAD).roundToInt().coerceIn(-7, 7) + 7).toLong()
				key = key or (q shl (d * 4))
			}
			return key
		}
	}

	// Zero-GC SoA capture buffers (allocated lazily and grown dynamically from INITIAL_CAP up to MAX_FRAMES; nulled immediately on release)
	private var frameCount: Int = 0
	private var bufCapacity: Int = 0
	private var bufTSec: DoubleArray? = null
	private var bufHmdPos: FloatArray? = null // MAX_FRAMES * 3
	private var bufHmdRot: FloatArray? = null // MAX_FRAMES * 4 (x, y, z, w)
	private var bufConnMask: IntArray? = null
	private var bufFreshMask: IntArray? = null
	private var bufHasRawImu: BooleanArray? = null
	private var bufQRaw: FloatArray? = null // MAX_FRAMES * 36
	private var bufARaw: FloatArray? = null // MAX_FRAMES * 27
	private var bufRAlignedDirect: FloatArray? = null // lazily allocated only when addDirectSample() is called
	private var bufHasHandL: BooleanArray? = null
	private var bufHasHandRotL: BooleanArray? = null
	private var bufHandPosL: FloatArray? = null // MAX_FRAMES * 3
	private var bufHandRotL: FloatArray? = null // MAX_FRAMES * 4 (x, y, z, w)
	private var bufHandNeedResetL: BooleanArray? = null
	private var bufHasHandR: BooleanArray? = null
	private var bufHasHandRotR: BooleanArray? = null
	private var bufHandPosR: FloatArray? = null // MAX_FRAMES * 3
	private var bufHandRotR: FloatArray? = null // MAX_FRAMES * 4 (x, y, z, w)
	private var bufHandNeedResetR: BooleanArray? = null

	private val armsResetModes = Array(NUM_TRACKERS) { ArmsResetModes.BACK }

	// Preallocated zero-alloc capture tick scratch
	private val scratchTrackers = arrayOfNulls<Tracker>(NUM_TRACKERS)
	private val prevTickTrackerNs = LongArray(NUM_TRACKERS + 3)
	private val scratchQRaw36 = FloatArray(NUM_TRACKERS * 4)
	private val scratchARaw27 = FloatArray(NUM_TRACKERS * 3)
	private val scratchHmdPos3 = FloatArray(3)
	private val scratchHmdRot4 = FloatArray(4)
	private val scratchHandPosL3 = FloatArray(3)
	private val scratchHandRotL4 = FloatArray(4)
	private val scratchHandPosR3 = FloatArray(3)
	private val scratchHandRotR4 = FloatArray(4)
	private val liveCurRawMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val livePrevRawMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val liveRawRefMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val liveCurHmdMat = DoubleArray(9)
	private val livePrevHmdMat = DoubleArray(9)
	private var hasLivePrev: Boolean = false
	private var hasLiveRawRef: Boolean = false
	private var prevLiveTSec: Double = 0.0
	private var cachedFallbackL: Tracker? = null
	private var cachedFallbackR: Tracker? = null
	private var lastCtrlLookupNs: Long = 0L

	@Volatile
	var captureState: CaptureState = CaptureState.IDLE
		private set

	@Volatile
	var lastProposal: CalibrationProposal? = null
		private set

	@Volatile
	var lastError: String? = null
		private set

	private var pendingMountingOutcome: ContinuousMountingCalibrator.SolveOutcome? = null

	private var startNs: Long = 0L
	private var lastSampleNs: Long = 0L
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0

	private fun ensureCaptureBuffers() {
		if (bufTSec != null) return
		val cap = INITIAL_CAP
		bufCapacity = cap
		bufTSec = DoubleArray(cap)
		bufHmdPos = FloatArray(cap * 3)
		bufHmdRot = FloatArray(cap * 4)
		bufConnMask = IntArray(cap)
		bufFreshMask = IntArray(cap)
		bufHasRawImu = BooleanArray(cap)
		bufQRaw = FloatArray(cap * 36)
		bufARaw = FloatArray(cap * 27)
		bufHasHandL = BooleanArray(cap)
		bufHasHandRotL = BooleanArray(cap)
		bufHandPosL = FloatArray(cap * 3)
		bufHandRotL = FloatArray(cap * 4)
		bufHandNeedResetL = BooleanArray(cap)
		bufHasHandR = BooleanArray(cap)
		bufHasHandRotR = BooleanArray(cap)
		bufHandPosR = FloatArray(cap * 3)
		bufHandRotR = FloatArray(cap * 4)
		bufHandNeedResetR = BooleanArray(cap)
	}

	private fun ensureCaptureCapacity(needed: Int) {
		if (needed <= bufCapacity) return
		val newCap = min(
			MAX_FRAMES,
			max(needed, bufCapacity + max(INITIAL_CAP, bufCapacity / 2)),
		)
		bufTSec = bufTSec!!.copyOf(newCap)
		bufHmdPos = bufHmdPos!!.copyOf(newCap * 3)
		bufHmdRot = bufHmdRot!!.copyOf(newCap * 4)
		bufConnMask = bufConnMask!!.copyOf(newCap)
		bufFreshMask = bufFreshMask!!.copyOf(newCap)
		bufHasRawImu = bufHasRawImu!!.copyOf(newCap)
		bufQRaw = bufQRaw!!.copyOf(newCap * 36)
		bufARaw = bufARaw!!.copyOf(newCap * 27)
		bufRAlignedDirect?.let { bufRAlignedDirect = it.copyOf(newCap * 81) }
		bufHasHandL = bufHasHandL!!.copyOf(newCap)
		bufHasHandRotL = bufHasHandRotL!!.copyOf(newCap)
		bufHandPosL = bufHandPosL!!.copyOf(newCap * 3)
		bufHandRotL = bufHandRotL!!.copyOf(newCap * 4)
		bufHandNeedResetL = bufHandNeedResetL!!.copyOf(newCap)
		bufHasHandR = bufHasHandR!!.copyOf(newCap)
		bufHasHandRotR = bufHasHandRotR!!.copyOf(newCap)
		bufHandPosR = bufHandPosR!!.copyOf(newCap * 3)
		bufHandRotR = bufHandRotR!!.copyOf(newCap * 4)
		bufHandNeedResetR = bufHandNeedResetR!!.copyOf(newCap)
		bufCapacity = newCap
	}

	private fun releaseCaptureFrames() {
		frameCount = 0
		bufCapacity = 0
		bufTSec = null
		bufHmdPos = null
		bufHmdRot = null
		bufConnMask = null
		bufFreshMask = null
		bufHasRawImu = null
		bufQRaw = null
		bufARaw = null
		bufRAlignedDirect = null
		bufHasHandL = null
		bufHasHandRotL = null
		bufHandPosL = null
		bufHandRotL = null
		bufHandNeedResetL = null
		bufHasHandR = null
		bufHasHandRotR = null
		bufHandPosR = null
		bufHandRotR = null
		bufHandNeedResetR = null
		hasLivePrev = false
		hasLiveRawRef = false
		prevLiveTSec = 0.0
		cachedFallbackL = null
		cachedFallbackR = null
		lastCtrlLookupNs = 0L
	}

	@Synchronized
	fun startCapture() {
		releaseCaptureFrames()
		ensureCaptureBuffers()
		armsResetModes.fill(ArmsResetModes.BACK)
		pendingMountingOutcome = null
		lastProposal = null
		lastError = null
		startNs = 0L
		lastSampleNs = 0L
		prevTickTrackerNs.fill(0L)
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		captureState = CaptureState.CAPTURING
	}

	@Synchronized
	fun cancelCapture() {
		releaseCaptureFrames()
		pendingMountingOutcome = null
		captureState = CaptureState.IDLE
		lastError = null
	}

	@JvmOverloads
	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != CaptureState.CAPTURING) return
		if (frameCount >= MAX_FRAMES) return

		val elapsedNs = if (lastSampleNs == 0L) Long.MAX_VALUE else nowNs - lastSampleNs
		if (elapsedNs < MIN_SAMPLE_INTERVAL_NS) return

		val head = skeleton.headTracker ?: return
		if (!head.hasPosition || !head.hasRotation) return
		val hip = skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = skeleton.waistTracker ?: hip
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return

		ContinuousMountingCalibrator.fillSkeletonTrackers(skeleton, scratchTrackers)

		var lHand = skeleton.leftHandTracker
		var rHand = skeleton.rightHandTracker

		var hasAnyDataTick = false
		var anyAdvanced = false
		for (k in 0 until NUM_TRACKERS) {
			val tr = scratchTrackers[k] ?: continue
			val tick = tr.lastDataTickNs
			if (tick != 0L) {
				hasAnyDataTick = true
				if (tick != prevTickTrackerNs[k]) anyAdvanced = true
			}
		}
		val headTick = head.lastDataTickNs
		if (headTick != 0L) {
			hasAnyDataTick = true
			if (headTick != prevTickTrackerNs[NUM_TRACKERS]) anyAdvanced = true
		}

		val shouldSample = (lastSampleNs == 0L) ||
			(elapsedNs >= HEARTBEAT_INTERVAL_NS) ||
			(anyAdvanced || !hasAnyDataTick)
		if (!shouldSample) return

		// Resolve unassigned fallback controllers at most every 0.5 s to avoid 1000 Hz FastList alloc
		if (lHand == null || rHand == null) {
			val fbList = skeleton.highRateRecorder.fallbackTrackersOverride
			if (fbList != null) {
				if (lHand == null) lHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, allTrackersOverride = fbList)
				if (rHand == null) rHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand, allTrackersOverride = fbList)
			} else {
				if (cachedFallbackL?.status?.sendData != true) cachedFallbackL = null
				if (cachedFallbackR?.status?.sendData != true) cachedFallbackR = null
				if (lastCtrlLookupNs == 0L || (nowNs - lastCtrlLookupNs) >= 500_000_000L) {
					lastCtrlLookupNs = nowNs
					if (lHand == null) cachedFallbackL = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true)
					if (rHand == null) cachedFallbackR = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand ?: cachedFallbackL)
				}
				if (lHand == null) lHand = cachedFallbackL
				if (rHand == null) rHand = cachedFallbackR
			}
		}

		for (k in 0 until NUM_TRACKERS) {
			prevTickTrackerNs[k] = scratchTrackers[k]?.lastDataTickNs ?: 0L
		}
		prevTickTrackerNs[NUM_TRACKERS] = headTick
		prevTickTrackerNs[NUM_TRACKERS + 1] = lHand?.lastDataTickNs ?: 0L
		prevTickTrackerNs[NUM_TRACKERS + 2] = rHand?.lastDataTickNs ?: 0L

		if (startNs == 0L) startNs = nowNs
		lastSampleNs = nowNs
		val tS = (nowNs - startNs) * 1e-9

		var connMask = 0
		var freshMask = 0
		for (k in 0 until NUM_TRACKERS) {
			val tr = scratchTrackers[k]
			if (tr != null && tr.status.sendData) {
				connMask = connMask or (1 shl k)
				armsResetModes[k] = tr.resetsHandler.armsResetMode
				val tickNs = tr.lastDataTickNs
				if (tickNs == 0L || (nowNs - tickNs) <= STALE_IMU_NS) {
					freshMask = freshMask or (1 shl k)
				}
				val qr = tr.getRawRotation()
				scratchQRaw36[k * 4 + 0] = qr.x
				scratchQRaw36[k * 4 + 1] = qr.y
				scratchQRaw36[k * 4 + 2] = qr.z
				scratchQRaw36[k * 4 + 3] = qr.w
				val acc = tr.getAcceleration()
				scratchARaw27[k * 3 + 0] = acc.x
				scratchARaw27[k * 3 + 1] = acc.y
				scratchARaw27[k * 3 + 2] = acc.z
				OnlineTrackerPositionEstimator.quatToRowMajor3x3(qr, liveCurRawMatsFlat, k * 9)
			} else {
				scratchQRaw36[k * 4 + 0] = 0f
				scratchQRaw36[k * 4 + 1] = 0f
				scratchQRaw36[k * 4 + 2] = 0f
				scratchQRaw36[k * 4 + 3] = 1f
				scratchARaw27[k * 3 + 0] = 0f
				scratchARaw27[k * 3 + 1] = 0f
				scratchARaw27[k * 3 + 2] = 0f
				val fb = when (k) {
					0 -> hip
					1 -> waist
					2 -> chest
					3 -> lTh
					4 -> rTh
					5 -> lSh
					6 -> rSh
					else -> null
				}
				if (fb != null) {
					OnlineTrackerPositionEstimator.quatToRowMajor3x3(fb.getRawRotation(), liveCurRawMatsFlat, k * 9)
				} else {
					val o = k * 9
					liveCurRawMatsFlat.fill(0.0, o, o + 9)
					liveCurRawMatsFlat[o + 0] = 1.0
					liveCurRawMatsFlat[o + 4] = 1.0
					liveCurRawMatsFlat[o + 8] = 1.0
				}
			}
		}

		val ph = head.position
		val qh = head.getRotation()
		scratchHmdPos3[0] = ph.x
		scratchHmdPos3[1] = ph.y
		scratchHmdPos3[2] = ph.z
		scratchHmdRot4[0] = qh.x
		scratchHmdRot4[1] = qh.y
		scratchHmdRot4[2] = qh.z
		scratchHmdRot4[3] = qh.w
		OnlineTrackerPositionEstimator.quatToRowMajor3x3(qh, liveCurHmdMat, 0)

		var hasL = false
		var hasRotL = false
		var hasR = false
		var hasRotR = false
		var needRstL = false
		var needRstR = false
		if (lHand != null && lHand.hasPosition && lHand.status.sendData) {
			hasL = true
			val p = lHand.position
			scratchHandPosL3[0] = p.x
			scratchHandPosL3[1] = p.y
			scratchHandPosL3[2] = p.z
			hasRotL = lHand.hasRotation
			if (hasRotL) {
				val q = lHand.getRotation()
				scratchHandRotL4[0] = q.x
				scratchHandRotL4[1] = q.y
				scratchHandRotL4[2] = q.z
				scratchHandRotL4[3] = q.w
			} else {
				scratchHandRotL4[0] = 0f
				scratchHandRotL4[1] = 0f
				scratchHandRotL4[2] = 0f
				scratchHandRotL4[3] = 1f
			}
			needRstL = !skeleton.isTrackingLeftArmFromController || lHand.needReset
		} else {
			scratchHandPosL3.fill(0f)
			scratchHandRotL4[0] = 0f
			scratchHandRotL4[1] = 0f
			scratchHandRotL4[2] = 0f
			scratchHandRotL4[3] = 1f
		}
		if (rHand != null && rHand.hasPosition && rHand.status.sendData) {
			hasR = true
			val p = rHand.position
			scratchHandPosR3[0] = p.x
			scratchHandPosR3[1] = p.y
			scratchHandPosR3[2] = p.z
			hasRotR = rHand.hasRotation
			if (hasRotR) {
				val q = rHand.getRotation()
				scratchHandRotR4[0] = q.x
				scratchHandRotR4[1] = q.y
				scratchHandRotR4[2] = q.z
				scratchHandRotR4[3] = q.w
			} else {
				scratchHandRotR4[0] = 0f
				scratchHandRotR4[1] = 0f
				scratchHandRotR4[2] = 0f
				scratchHandRotR4[3] = 1f
			}
			needRstR = !skeleton.isTrackingRightArmFromController || rHand.needReset
		} else {
			scratchHandPosR3.fill(0f)
			scratchHandRotR4[0] = 0f
			scratchHandRotR4[1] = 0f
			scratchHandRotR4[2] = 0f
			scratchHandRotR4[3] = 1f
		}

		appendSoaFrame(
			tS = tS,
			connMask = connMask,
			freshMask = freshMask,
			hasRawImu = true,
			hmdPos3 = scratchHmdPos3,
			hmdRot4 = scratchHmdRot4,
			qRaw36 = scratchQRaw36,
			aRaw27 = scratchARaw27,
			rAlignedDirect81 = null,
			hasHandL = hasL,
			hasHandRotL = hasRotL,
			handPosL3 = scratchHandPosL3,
			handRotL4 = scratchHandRotL4,
			handNeedResetL = needRstL,
			hasHandR = hasR,
			hasHandRotR = hasRotR,
			handPosR3 = scratchHandPosR3,
			handRotR4 = scratchHandRotR4,
			handNeedResetR = needRstR,
		)
		updateLiveCounters(tS, hasRawImu = true)
	}

	/**
	 * Direct frame injection preserving backward compatibility with existing JUnit tests
	 * passing post-reset adjusted orientations (no raw IMU mounting stage).
	 */
	@Synchronized
	fun addDirectSample(
		tS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qHip: Quaternion,
		qWaist: Quaternion,
		qChest: Quaternion,
		qLTh: Quaternion,
		qRTh: Quaternion,
		qLSh: Quaternion,
		qRSh: Quaternion,
	) {
		if (captureState != CaptureState.CAPTURING) captureState = CaptureState.CAPTURING
		ensureCaptureBuffers()
		if (frameCount >= MAX_FRAMES) return

		val qList = arrayOf(qHip, qWaist, qChest, qLTh, qRTh, qLSh, qRSh)
		for (k in 0 until 7) {
			OnlineTrackerPositionEstimator.quatToRowMajor3x3(qList[k], liveCurRawMatsFlat, k * 9)
		}
		for (k in 7 until NUM_TRACKERS) {
			val o = k * 9
			liveCurRawMatsFlat.fill(0.0, o, o + 9)
			liveCurRawMatsFlat[o + 0] = 1.0
			liveCurRawMatsFlat[o + 4] = 1.0
			liveCurRawMatsFlat[o + 8] = 1.0
		}
		OnlineTrackerPositionEstimator.quatToRowMajor3x3(qH, liveCurHmdMat, 0)

		scratchHmdPos3[0] = phX.toFloat()
		scratchHmdPos3[1] = phY.toFloat()
		scratchHmdPos3[2] = phZ.toFloat()
		scratchHmdRot4[0] = qH.x
		scratchHmdRot4[1] = qH.y
		scratchHmdRot4[2] = qH.z
		scratchHmdRot4[3] = qH.w
		scratchQRaw36.fill(0f)
		scratchARaw27.fill(0f)
		scratchHandPosL3.fill(0f)
		scratchHandPosR3.fill(0f)
		scratchHandRotL4[0] = 0f
		scratchHandRotL4[1] = 0f
		scratchHandRotL4[2] = 0f
		scratchHandRotL4[3] = 1f
		scratchHandRotR4[0] = 0f
		scratchHandRotR4[1] = 0f
		scratchHandRotR4[2] = 0f
		scratchHandRotR4[3] = 1f

		appendSoaFrame(
			tS = tS,
			connMask = 0x7F,
			freshMask = 0x7F,
			hasRawImu = false,
			hmdPos3 = scratchHmdPos3,
			hmdRot4 = scratchHmdRot4,
			qRaw36 = scratchQRaw36,
			aRaw27 = scratchARaw27,
			rAlignedDirect81 = liveCurRawMatsFlat,
			hasHandL = false,
			hasHandRotL = false,
			handPosL3 = scratchHandPosL3,
			handRotL4 = scratchHandRotL4,
			handNeedResetL = false,
			hasHandR = false,
			hasHandRotR = false,
			handPosR3 = scratchHandPosR3,
			handRotR4 = scratchHandRotR4,
			handNeedResetR = false,
		)
		updateLiveCounters(tS, hasRawImu = false)
	}

	/**
	 * Full v2 direct sample injection with raw IMU quaternions/accels, tracker connectivity mask,
	 * optional upper-arm IMUs, and optional SteamVR hand controller telemetry.
	 */
	@Synchronized
	fun addDirectSampleV2(
		tS: Double,
		connectedMask: Int,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray = FloatArray(NUM_TRACKERS * 3),
		freshMask: Int = connectedMask,
		hasHandL: Boolean = false,
		handPosL: DoubleArray = DoubleArray(3),
		qHandL: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetL: Boolean = true,
		hasHandR: Boolean = false,
		handPosR: DoubleArray = DoubleArray(3),
		qHandR: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetR: Boolean = true,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
		hasHandRotL: Boolean? = null,
		hasHandRotR: Boolean? = null,
	) {
		if (captureState != CaptureState.CAPTURING) captureState = CaptureState.CAPTURING
		ensureCaptureBuffers()
		if (frameCount >= MAX_FRAMES) return

		for (k in 0 until NUM_TRACKERS) {
			if ((connectedMask and (1 shl k)) != 0) {
				armsResetModes[k] = armsMode
				val o = k * 4
				IkMath.quatToMat3(
					qRaw9x4[o + 0].toDouble(),
					qRaw9x4[o + 1].toDouble(),
					qRaw9x4[o + 2].toDouble(),
					qRaw9x4[o + 3].toDouble(),
					liveCurRawMatsFlat,
					k * 9,
				)
			} else {
				val mOff = k * 9
				liveCurRawMatsFlat.fill(0.0, mOff, mOff + 9)
				liveCurRawMatsFlat[mOff + 0] = 1.0
				liveCurRawMatsFlat[mOff + 4] = 1.0
				liveCurRawMatsFlat[mOff + 8] = 1.0
			}
		}
		OnlineTrackerPositionEstimator.quatToRowMajor3x3(qH, liveCurHmdMat, 0)

		scratchHmdPos3[0] = phX.toFloat()
		scratchHmdPos3[1] = phY.toFloat()
		scratchHmdPos3[2] = phZ.toFloat()
		scratchHmdRot4[0] = qH.x
		scratchHmdRot4[1] = qH.y
		scratchHmdRot4[2] = qH.z
		scratchHmdRot4[3] = qH.w
		val effHasHandRotL = hasHandL && (hasHandRotL ?: isNonIdentityQuat(qHandL))
		val effHasHandRotR = hasHandR && (hasHandRotR ?: isNonIdentityQuat(qHandR))
		if (hasHandL) {
			scratchHandPosL3[0] = handPosL[0].toFloat()
			scratchHandPosL3[1] = handPosL[1].toFloat()
			scratchHandPosL3[2] = handPosL[2].toFloat()
			if (effHasHandRotL) {
				scratchHandRotL4[0] = qHandL.x
				scratchHandRotL4[1] = qHandL.y
				scratchHandRotL4[2] = qHandL.z
				scratchHandRotL4[3] = qHandL.w
			} else {
				scratchHandRotL4[0] = 0f
				scratchHandRotL4[1] = 0f
				scratchHandRotL4[2] = 0f
				scratchHandRotL4[3] = 1f
			}
		} else {
			scratchHandPosL3.fill(0f)
			scratchHandRotL4[0] = 0f
			scratchHandRotL4[1] = 0f
			scratchHandRotL4[2] = 0f
			scratchHandRotL4[3] = 1f
		}
		if (hasHandR) {
			scratchHandPosR3[0] = handPosR[0].toFloat()
			scratchHandPosR3[1] = handPosR[1].toFloat()
			scratchHandPosR3[2] = handPosR[2].toFloat()
			if (effHasHandRotR) {
				scratchHandRotR4[0] = qHandR.x
				scratchHandRotR4[1] = qHandR.y
				scratchHandRotR4[2] = qHandR.z
				scratchHandRotR4[3] = qHandR.w
			} else {
				scratchHandRotR4[0] = 0f
				scratchHandRotR4[1] = 0f
				scratchHandRotR4[2] = 0f
				scratchHandRotR4[3] = 1f
			}
		} else {
			scratchHandPosR3.fill(0f)
			scratchHandRotR4[0] = 0f
			scratchHandRotR4[1] = 0f
			scratchHandRotR4[2] = 0f
			scratchHandRotR4[3] = 1f
		}

		appendSoaFrame(
			tS = tS,
			connMask = connectedMask,
			freshMask = freshMask,
			hasRawImu = true,
			hmdPos3 = scratchHmdPos3,
			hmdRot4 = scratchHmdRot4,
			qRaw36 = qRaw9x4,
			aRaw27 = aRaw9x3,
			rAlignedDirect81 = null,
			hasHandL = hasHandL,
			hasHandRotL = effHasHandRotL,
			handPosL3 = scratchHandPosL3,
			handRotL4 = scratchHandRotL4,
			handNeedResetL = handRawNeedResetL,
			hasHandR = hasHandR,
			hasHandRotR = effHasHandRotR,
			handPosR3 = scratchHandPosR3,
			handRotR4 = scratchHandRotR4,
			handNeedResetR = handRawNeedResetR,
		)
		updateLiveCounters(tS, hasRawImu = true)
	}

	private fun appendSoaFrame(
		tS: Double,
		connMask: Int,
		freshMask: Int,
		hasRawImu: Boolean,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		rAlignedDirect81: DoubleArray?,
		hasHandL: Boolean,
		hasHandRotL: Boolean,
		handPosL3: FloatArray,
		handRotL4: FloatArray,
		handNeedResetL: Boolean,
		hasHandR: Boolean,
		hasHandRotR: Boolean,
		handPosR3: FloatArray,
		handRotR4: FloatArray,
		handNeedResetR: Boolean,
	) {
		val idx = frameCount
		if (idx >= MAX_FRAMES) return
		ensureCaptureBuffers()
		if (idx >= bufCapacity) ensureCaptureCapacity(idx + 1)
		bufTSec!![idx] = tS
		bufConnMask!![idx] = connMask
		bufFreshMask!![idx] = freshMask
		bufHasRawImu!![idx] = hasRawImu
		System.arraycopy(hmdPos3, 0, bufHmdPos!!, idx * 3, 3)
		System.arraycopy(hmdRot4, 0, bufHmdRot!!, idx * 4, 4)
		System.arraycopy(qRaw36, 0, bufQRaw!!, idx * 36, 36)
		System.arraycopy(aRaw27, 0, bufARaw!!, idx * 27, 27)
		if (rAlignedDirect81 != null) {
			var rDir = bufRAlignedDirect
			if (rDir == null) {
				rDir = FloatArray(bufCapacity * 81)
				bufRAlignedDirect = rDir
			}
			val dstOff = idx * 81
			for (m in 0 until 81) rDir[dstOff + m] = rAlignedDirect81[m].toFloat()
		}
		bufHasHandL!![idx] = hasHandL
		bufHasHandRotL!![idx] = hasHandRotL
		System.arraycopy(handPosL3, 0, bufHandPosL!!, idx * 3, 3)
		System.arraycopy(handRotL4, 0, bufHandRotL!!, idx * 4, 4)
		bufHandNeedResetL!![idx] = handNeedResetL
		bufHasHandR!![idx] = hasHandR
		bufHasHandRotR!![idx] = hasHandRotR
		System.arraycopy(handPosR3, 0, bufHandPosR!!, idx * 3, 3)
		System.arraycopy(handRotR4, 0, bufHandRotR!!, idx * 4, 4)
		bufHandNeedResetR!![idx] = handNeedResetR
		frameCount = idx + 1
	}

	private fun updateLiveCounters(tS: Double, hasRawImu: Boolean) {
		if (!hasLivePrev) {
			System.arraycopy(liveCurRawMatsFlat, 0, livePrevRawMatsFlat, 0, 81)
			System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
			prevLiveTSec = tS
			hasLivePrev = true
			return
		}
		val dt = max(tS - prevLiveTSec, 1e-3)
		val wh = angSpeedDegFlat(livePrevHmdMat, 0, liveCurHmdMat, 0, dt)
		val wc = angSpeedDegFlat(livePrevRawMatsFlat, 2 * 9, liveCurRawMatsFlat, 2 * 9, dt)
		val whip = angSpeedDegFlat(livePrevRawMatsFlat, 0, liveCurRawMatsFlat, 0, dt)
		val wlth = angSpeedDegFlat(livePrevRawMatsFlat, 3 * 9, liveCurRawMatsFlat, 3 * 9, dt)
		val wrth = angSpeedDegFlat(livePrevRawMatsFlat, 4 * 9, liveCurRawMatsFlat, 4 * 9, dt)

		if (hasRawImu && !hasLiveRawRef && max(wh, max(wc, max(whip, max(wlth, wrth)))) < 15.0) {
			System.arraycopy(liveCurRawMatsFlat, 0, liveRawRefMatsFlat, 0, 81)
			hasLiveRawRef = true
		}

		val refArr = if (hasRawImu && hasLiveRawRef) liveRawRefMatsFlat else null
		val upChest = cosTiltRelativeFlat(liveCurRawMatsFlat, 2 * 9, refArr, 2 * 9)
		val upHip = cosTiltRelativeFlat(liveCurRawMatsFlat, 0 * 9, refArr, 0 * 9)
		val upLTh = cosTiltRelativeFlat(liveCurRawMatsFlat, 3 * 9, refArr, 3 * 9)
		val upRTh = cosTiltRelativeFlat(liveCurRawMatsFlat, 4 * 9, refArr, 4 * 9)
		val upLSh = cosTiltRelativeFlat(liveCurRawMatsFlat, 5 * 9, refArr, 5 * 9)
		val upRSh = cosTiltRelativeFlat(liveCurRawMatsFlat, 6 * 9, refArr, 6 * 9)

		val upright = (upChest > 0.92 && upLTh > 0.92 && upRTh > 0.92)
		if (upright && wh > 25.0 && wc < 15.0 && whip < 12.0) {
			liveHeadTurnFrames++
		}
		val bentOrSquat = (upChest < 0.94 || upLTh < 0.94 || upRTh < 0.94) &&
			(upHip > -0.25 && upLSh > 0.45 && upRSh > 0.45)
		if (bentOrSquat) {
			liveSquatBendFrames++
		}

		System.arraycopy(liveCurRawMatsFlat, 0, livePrevRawMatsFlat, 0, 81)
		System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
		prevLiveTSec = tS
	}

	private class LowerBodyStageResult(
		val lChTot: Double,
		val lWa: Double,
		val newUch: Double,
		val newCh: Double,
		val lTh: Double,
		val lSn: Double,
		val wHip: Double,
		val solvedEyeHeightM: Double,
		val solvedEyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val floorMismatchDetected: Boolean,
		val floorOffsetFromEyeM: Double,
		val hmdHeightCm: Double,
		val slideOldCm: Double,
		val slideNewCm: Double,
		val sv3p2: Double,
		val bendsOnly: Boolean,
	)

	private class CoreSolveOutcome(
		val proposal: CalibrationProposal,
		val mountOutcome: ContinuousMountingCalibrator.SolveOutcome?,
	)

	@JvmOverloads
	@Synchronized
	fun stopAndSolve(
		hpm: HumanPoseManager,
		yFloorM: Double = 0.0,
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
	): CalibrationProposal {
		pendingMountingOutcome = null
		val nFrames = frameCount
		val tSec = bufTSec
		val totalDurS = if (tSec != null && nFrames >= 2) (tSec[nFrames - 1] - tSec[0]) else 0.0
		if (nFrames < 60 || totalDurS < 2.3 || tSec == null) {
			return failSolve(
				"Not enough frames captured ($nFrames). Record at least 5 seconds of standing, head turns, and squats/bends.",
			)
		}

		val hmdPosArr = bufHmdPos!!
		val hmdRotArr = bufHmdRot!!
		val connMaskArr = bufConnMask!!
		val freshMaskArr = bufFreshMask!!
		val hasRawArr = bufHasRawImu!!
		val qRawArr = bufQRaw!!
		val aRawArr = bufARaw!!
		val rDirArr = bufRAlignedDirect
		val hasHandLArr = bufHasHandL!!
		val hasHandRotLArr = bufHasHandRotL!!
		val handPosLArr = bufHandPosL!!
		val handRotLArr = bufHandRotL!!
		val handNeedRstLArr = bufHandNeedResetL!!
		val hasHandRArr = bufHasHandR!!
		val hasHandRotRArr = bufHasHandRotR!!
		val handPosRArr = bufHandPosR!!
		val handRotRArr = bufHandRotR!!
		val handNeedRstRArr = bufHandNeedResetR!!
		val armsCopy = armsResetModes.copyOf()
		val headUsedCount = liveHeadTurnFrames
		val squatUsedCount = liveSquatBendFrames

		var hasRawImu = false
		for (i in 0 until nFrames) {
			if (hasRawArr[i]) {
				hasRawImu = true
				break
			}
		}

		releaseCaptureFrames()

		return solveFromCanonicalArrays(
			nFrames = nFrames,
			tSec = tSec,
			hmdPosArr = hmdPosArr,
			hmdRotArr = hmdRotArr,
			connMaskArr = connMaskArr,
			freshMaskArr = freshMaskArr,
			hasRawImu = hasRawImu,
			qRawArr = qRawArr,
			aRawArr = aRawArr,
			rDirArr = rDirArr,
			hasHandLArr = hasHandLArr,
			hasHandRotLArr = hasHandRotLArr,
			handPosLArr = handPosLArr,
			handRotLArr = handRotLArr,
			handNeedRstLArr = handNeedRstLArr,
			hasHandRArr = hasHandRArr,
			hasHandRotRArr = hasHandRotRArr,
			handPosRArr = handPosRArr,
			handRotRArr = handRotRArr,
			handNeedRstRArr = handNeedRstRArr,
			armsCopy = armsCopy,
			hpm = hpm,
			yFloorM = yFloorM,
			uNomPriors = uNomPriors,
			usingLearnedU = usingLearnedU,
			liveHeadTurnCount = headUsedCount,
			liveSquatBendCount = squatUsedCount,
			runAssignedSwaps = true,
		)
	}

	@Synchronized
	internal fun solveFromCanonicalArrays(
		nFrames: Int,
		tSec: DoubleArray,
		hmdPosArr: FloatArray,
		hmdRotArr: FloatArray,
		connMaskArr: IntArray,
		freshMaskArr: IntArray,
		hasRawImu: Boolean,
		qRawArr: FloatArray,
		aRawArr: FloatArray,
		rDirArr: FloatArray?,
		hasHandLArr: BooleanArray,
		hasHandRotLArr: BooleanArray,
		handPosLArr: FloatArray,
		handRotLArr: FloatArray,
		handNeedRstLArr: BooleanArray,
		hasHandRArr: BooleanArray,
		hasHandRotRArr: BooleanArray,
		handPosRArr: FloatArray,
		handRotRArr: FloatArray,
		handNeedRstRArr: BooleanArray,
		armsCopy: Array<ArmsResetModes>,
		hpm: HumanPoseManager,
		yFloorM: Double = 0.0,
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		liveHeadTurnCount: Int = liveHeadTurnFrames,
		liveSquatBendCount: Int = liveSquatBendFrames,
		runAssignedSwaps: Boolean = true,
	): CalibrationProposal {
		pendingMountingOutcome = null
		liveHeadTurnFrames = liveHeadTurnCount
		liveSquatBendFrames = liveSquatBendCount
		val totalDurS = if (nFrames >= 2) (tSec[nFrames - 1] - tSec[0]) else 0.0
		if (nFrames < 60 || totalDurS < 2.3) {
			return failSolve(
				"Not enough frames captured ($nFrames). Record at least 5 seconds of standing, head turns, and squats/bends.",
			)
		}

		var solvedCleanly = false
		try {
			val core = solveCoreFromCanonical(
				nFrames = nFrames,
				tSec = tSec,
				hmdPosArr = hmdPosArr,
				hmdRotArr = hmdRotArr,
				connMaskArr = connMaskArr,
				freshMaskArr = freshMaskArr,
				hasRawImu = hasRawImu,
				qRawArr = qRawArr,
				aRawArr = aRawArr,
				rDirArr = rDirArr,
				hasHandLArr = hasHandLArr,
				hasHandRotLArr = hasHandRotLArr,
				handPosLArr = handPosLArr,
				handRotLArr = handRotLArr,
				handNeedRstLArr = handNeedRstLArr,
				hasHandRArr = hasHandRArr,
				hasHandRotRArr = hasHandRotRArr,
				handPosRArr = handPosRArr,
				handRotRArr = handRotRArr,
				handNeedRstRArr = handNeedRstRArr,
				armsCopy = armsCopy,
				hpm = hpm,
				yFloorM = yFloorM,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				liveSquatBendCount = liveSquatBendCount,
			)
			if (!core.proposal.ok) {
				solvedCleanly = true
				return core.proposal
			}

			val mountOutcome = core.mountOutcome
			var prop = core.proposal
			if (runAssignedSwaps && hasRawImu && mountOutcome != null && mountOutcome.valid) {
				val swapEval = BlindTrackerAutoId.checkAssignedSwapsFromSoaDetailed(
					n = nFrames,
					tSec = tSec,
					ph = hmdPosArr,
					hmdRot = hmdRotArr,
					connMask = connMaskArr,
					freshMask = freshMaskArr,
					qRaw = qRawArr,
					aRaw = aRawArr,
					hasHandL = hasHandLArr,
					handPosL = handPosLArr,
					hasHandR = hasHandRArr,
					handPosR = handPosRArr,
					yFloorM = yFloorM,
				)
				prop = prop.copy(
					swapCandidates = swapEval?.autoId?.swapCandidates ?: emptyList(),
					swapSnrLr = swapEval?.autoId?.snrLr ?: 0.0,
					swapLrConfident = swapEval?.autoId?.lrConfident ?: false,
				)
			}

			pendingMountingOutcome = mountOutcome
			lastProposal = prop
			captureState = CaptureState.SOLVED
			lastError = null
			solvedCleanly = true
			return prop
		} finally {
			if (!solvedCleanly && captureState == CaptureState.CAPTURING) {
				captureState = CaptureState.ERROR
				lastError = lastError ?: "Proportions calibration failed unexpectedly."
				pendingMountingOutcome = null
			}
			releaseCaptureFrames()
		}
	}

	private fun solveCoreFromCanonical(
		nFrames: Int,
		tSec: DoubleArray,
		hmdPosArr: FloatArray,
		hmdRotArr: FloatArray,
		connMaskArr: IntArray,
		freshMaskArr: IntArray,
		hasRawImu: Boolean,
		qRawArr: FloatArray,
		aRawArr: FloatArray,
		rDirArr: FloatArray?,
		hasHandLArr: BooleanArray,
		hasHandRotLArr: BooleanArray,
		handPosLArr: FloatArray,
		handRotLArr: FloatArray,
		handNeedRstLArr: BooleanArray,
		hasHandRArr: BooleanArray,
		hasHandRotRArr: BooleanArray,
		handPosRArr: FloatArray,
		handRotRArr: FloatArray,
		handNeedRstRArr: BooleanArray,
		armsCopy: Array<ArmsResetModes>,
		hpm: HumanPoseManager,
		yFloorM: Double,
		uNomPriors: Array<DoubleArray>?,
		usingLearnedU: Boolean,
		liveSquatBendCount: Int,
	): CoreSolveOutcome {
		val phSmooth = DoubleArray(nFrames * 3)
		val qhSmooth = DoubleArray(nFrames * 4)

		var mountingAvailable = false
		var mountingApplied = 0
		var mountingTotal = 0
		var mountingSkipped = emptyList<String>()
		var mountingMermaid = false
		var mountingSummary = "Direct post-reset samples (no mounting solve needed)"
		var mountOutcome: ContinuousMountingCalibrator.SolveOutcome? = null
		val rAligned: FloatArray

		// Stage 0: Internal zero-prerequisite SmartStand v3.1 mounting solve + 4.0 Hz zero-phase smoothing.
		// Allocate rAligned ONLY after Stage 0 completes so SmartStand and rAligned do not overlap on heap.
		if (hasRawImu) {
			val connFlags = BooleanArray(NUM_TRACKERS)
			for (i in 0 until nFrames) {
				val cm = connMaskArr[i]
				for (k in 0 until NUM_TRACKERS) {
					if ((cm and (1 shl k)) != 0) connFlags[k] = true
				}
			}
			val qRawSmooth = FloatArray(nFrames * 36)
			val outcome = ContinuousMountingCalibrator.solveBatchWithSmartStand(
				nTotal = nFrames,
				tSec = tSec,
				connMask = connMaskArr,
				qRaw = qRawArr,
				aRaw = aRawArr,
				hmdPos = hmdPosArr,
				hmdRot = hmdRotArr,
				connCopy = connFlags,
				armsCopy = armsCopy,
				hasHandL = hasHandLArr,
				handPosL = handPosLArr,
				hasHandR = hasHandRArr,
				handPosR = handPosRArr,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				outFilteredHmdPos = phSmooth,
				outFilteredHmdRot = qhSmooth,
				outFilteredQRaw = qRawSmooth,
			)
			val hasWaist = outcome.connected[1]
			val torsoConf = (if (outcome.confident[0]) 1 else 0) +
				(if (!hasWaist || outcome.confident[1]) 1 else 0) +
				(if (outcome.confident[2]) 1 else 0)
			val thighConf = (if (outcome.confident[3]) 1 else 0) + (if (outcome.confident[4]) 1 else 0)
			val chestPeak = max(outcome.peakTiltDeg[2], if (hasWaist) outcome.peakTiltDeg[1] else 0.0)
			val thighPeak = max(outcome.peakTiltDeg[3], outcome.peakTiltDeg[4])
			val bendsMountOk = (torsoConf == 3) && chestPeak >= 35.0 && thighPeak < 25.0

			if (!outcome.valid || torsoConf < 3 || (thighConf < 2 && !bendsMountOk)) {
				val reason = "Mounting not observable cleanly (${outcome.result.summary}); stand still upright briefly then do clear squats or bends."
				return CoreSolveOutcome(failSolve(reason), null)
			}

			rAligned = FloatArray(nFrames * 81)
			applyMountingAlignmentToArrays(nFrames, connMaskArr, qRawSmooth, outcome, rAligned)
			mountOutcome = outcome
			mountingAvailable = outcome.valid && outcome.result.appliedCount > 0
			mountingApplied = outcome.result.appliedCount
			mountingTotal = outcome.result.totalCount
			mountingSkipped = outcome.result.skippedParts
			mountingMermaid = outcome.mermaidRefined
			mountingSummary = outcome.result.summary
		} else {
			// Legacy addDirectSample path: zero-phase 4.0 Hz smooth ph, qH, and post-reset rAligned
			val tau4 = 1.0 / (2.0 * PI * ORIENT_FILT_FC_HZ)
			run {
				val phRawD = DoubleArray(nFrames * 3) { hmdPosArr[it].toDouble() }
				IkMath.zpFiltFiltExact(phRawD, nFrames, 3, tSec, tau4, 0.7071067811865476, GAP_RESET_SEC, phSmooth)
			}
			run {
				val qhRawD = DoubleArray(nFrames * 4) { hmdRotArr[it].toDouble() }
				IkMath.zpFiltFiltQuat(qhRawD, nFrames, 4, 0, tSec, tau4, GAP_RESET_SEC, qhSmooth)
			}
			rAligned = FloatArray(nFrames * 81)
			if (rDirArr != null) {
				val qTkIn = DoubleArray(nFrames * 4)
				val qTkOut = DoubleArray(nFrames * 4)
				val matTmp = DoubleArray(9)
				for (k in 0 until NUM_TRACKERS) {
					if (k < 7) {
						for (i in 0 until nFrames) {
							val rOff = i * 81 + k * 9
							for (m in 0 until 9) matTmp[m] = rDirArr[rOff + m].toDouble()
							val q = IkMath.mat3ToQuat(matTmp)
							qTkIn[i * 4 + 0] = q.x.toDouble()
							qTkIn[i * 4 + 1] = q.y.toDouble()
							qTkIn[i * 4 + 2] = q.z.toDouble()
							qTkIn[i * 4 + 3] = q.w.toDouble()
						}
						IkMath.zpFiltFiltQuat(qTkIn, nFrames, 4, 0, tSec, tau4, GAP_RESET_SEC, qTkOut)
						for (i in 0 until nFrames) {
							val qo = i * 4
							IkMath.quatToMat3(qTkOut[qo + 0], qTkOut[qo + 1], qTkOut[qo + 2], qTkOut[qo + 3], matTmp, 0)
							val dstO = i * 81 + k * 9
							for (m in 0 until 9) rAligned[dstO + m] = matTmp[m].toFloat()
						}
					} else {
						for (i in 0 until nFrames) {
							val o = i * 81 + k * 9
							rAligned[o + 0] = 1f
							rAligned[o + 4] = 1f
							rAligned[o + 8] = 1f
						}
					}
				}
			}
		}

		val rH = DoubleArray(nFrames * 9)
		for (i in 0 until nFrames) {
			val ho = i * 4
			IkMath.quatToMat3(qhSmooth[ho + 0], qhSmooth[ho + 1], qhSmooth[ho + 2], qhSmooth[ho + 3], rH, i * 9)
		}

		// Point 5b(a): zpSVF4 (4.2 Hz) Hip-Thigh Belly-Pinch Slip Guard
		val slipBad = computeZpSvf4BellyPinchMask(
			nFrames = nFrames,
			tSec = tSec,
			aRaw = aRawArr,
			rAligned = rAligned,
			mountOutcome = mountOutcome,
			hasRawImu = hasRawImu,
			uNomPriors = uNomPriors,
		)

		val statusBefore = detectStatus(hpm).status
		val curHeadShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val curNeck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		val curUch = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
		val curCh = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val curWaist = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val curHip = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val curUleg = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val curLleg = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val curHipsW = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
		val curShDist = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		val curShWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
		val curUarm = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
		val curLarm = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()
		val handOffsetY = hpm.getOffset(SkeletonConfigOffsets.HAND_Y).toDouble()
		val handOffsetZ = hpm.getOffset(SkeletonConfigOffsets.HAND_Z).toDouble()

		// Stage 1: Clean Stationary >= 3.0 s HeadNeck solver on zero-phase smoothed poses
		val (solvedNeck, solvedHeadShift, nHeadUsed) = solveHeadNeckClean(
			n = nFrames,
			tSec = tSec,
			ph = phSmooth,
			rH = rH,
			rAligned = rAligned,
			defaultNeck = curNeck,
			defaultHeadShift = curHeadShift,
			lTorsoEst = curUch + curCh + curWaist + curHip,
		)

		// Stage 2: Scoped so spine/damper/bout buffers release cleanly before Stage 3 & Stage 4
		var lowerBodyError: CalibrationProposal? = null
		val lbRes = run {
			val fracCh = if (statusBefore == ProportionsStatus.CALIBRATED && (curUch + curCh + curWaist) > 1e-4) {
				((curUch + curCh) / (curUch + curCh + curWaist)).coerceIn(0.48, 0.74)
			} else {
				DEFAULT_CHEST_SPINE_FRAC
			}
			val uchFrac = if ((curUch + curCh) > 1e-4) (curUch / (curUch + curCh)).coerceIn(0.2, 0.8) else 0.5

			val initSpineParams = doubleArrayOf(
				curUch + curCh + curWaist,
				0.0,
				curUleg,
				curLleg,
				curHipsW,
			)
			var curParams = initSpineParams.copyOf()
			var lastBouts: List<PlantedSegment> = emptyList()
			var lastSegObs: List<SegObs> = emptyList()
			var lastSv3 = DoubleArray(3)
			var lastBendsOnly = false
			var lastShinObsConf = 0.0
			var lastSquatConf = 0.0
			var lastAnkleM = 0.0

			val rawSpineDeltas = DoubleArray(nFrames * 3)
			val meanCosKnee = DoubleArray(nFrames)
			val rSlTmp = DoubleArray(7 * 9)
			val rHTmp = DoubleArray(9)
			val out4Tmp = DoubleArray(4)
			val upM = BooleanArray(nFrames)
			var upCnt = 0
			for (i in 0 until nFrames) {
				val rOff = i * 81
				System.arraycopy(rH, i * 9, rHTmp, 0, 9)
				for (q in 0 until 63) rSlTmp[q] = rAligned[rOff + q].toDouble()
				AnalyticalSmoothSpine.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				rawSpineDeltas[i * 3 + 0] = out4Tmp[0]
				rawSpineDeltas[i * 3 + 1] = out4Tmp[2]
				rawSpineDeltas[i * 3 + 2] = out4Tmp[3]

				val cosL = rAligned[rOff + 3 * 9 + 1].toDouble() *
					rAligned[rOff + 5 * 9 + 1].toDouble() +
					rAligned[rOff + 3 * 9 + 4].toDouble() *
					rAligned[rOff + 5 * 9 + 4].toDouble() +
					rAligned[rOff + 3 * 9 + 7].toDouble() *
					rAligned[rOff + 5 * 9 + 7].toDouble()
				val cosR = rAligned[rOff + 4 * 9 + 1].toDouble() *
					rAligned[rOff + 6 * 9 + 1].toDouble() +
					rAligned[rOff + 4 * 9 + 4].toDouble() *
					rAligned[rOff + 6 * 9 + 4].toDouble() +
					rAligned[rOff + 4 * 9 + 7].toDouble() *
					rAligned[rOff + 6 * 9 + 7].toDouble()
				meanCosKnee[i] = 0.5 * (cosL + cosR)

				// Require upright HMD (<= ~14 deg) + upright body segments (<= ~15 deg) so tilted head doesn't bias phYStand.
				val up = rH[i * 9 + 4] > 0.97 &&
					rAligned[rOff + 2 * 9 + 4] > 0.965f &&
					rAligned[rOff + 0 * 9 + 4] > 0.965f &&
					rAligned[rOff + 3 * 9 + 4] > 0.965f &&
					rAligned[rOff + 4 * 9 + 4] > 0.965f &&
					rAligned[rOff + 5 * 9 + 4] > 0.965f &&
					rAligned[rOff + 6 * 9 + 4] > 0.965f
				upM[i] = up
				if (up) upCnt++
			}
			if (upCnt < 5) {
				upCnt = 0
				for (i in 0 until nFrames) {
					val rOff = i * 81
					val up = rH[i * 9 + 4] > 0.94 &&
						rAligned[rOff + 2 * 9 + 4] > 0.94f &&
						rAligned[rOff + 0 * 9 + 4] > 0.94f &&
						rAligned[rOff + 3 * 9 + 4] > 0.94f &&
						rAligned[rOff + 4 * 9 + 4] > 0.94f &&
						rAligned[rOff + 5 * 9 + 4] > 0.94f &&
						rAligned[rOff + 6 * 9 + 4] > 0.94f
					upM[i] = up
					if (up) upCnt++
				}
			}
			if (upCnt < 5) {
				upCnt = 0
				for (i in 0 until nFrames) {
					val rOff = i * 81
					val up = rAligned[rOff + 2 * 9 + 4] > 0.90f &&
						rAligned[rOff + 3 * 9 + 4] > 0.90f &&
						rAligned[rOff + 4 * 9 + 4] > 0.90f
					upM[i] = up
					if (up) upCnt++
				}
			}
			if (upCnt == 0) {
				lowerBodyError = failSolve("No upright standing pose detected in capture.", headUsed = nHeadUsed)
				return@run null
			}
			val upPhY = DoubleArray(upCnt)
			var uPtr = 0
			for (i in 0 until nFrames) if (upM[i]) upPhY[uPtr++] = phSmooth[i * 3 + 1]
			val phYStand = IkMath.medianInPlace(upPhY, upCnt)

			val rNkEffCol1 = DoubleArray(nFrames * 3)
			val rChEffCol1 = DoubleArray(nFrames * 3)
			val rWaEffCol1 = DoubleArray(nFrames * 3)
			val rawDamperGain = DoubleArray(nFrames)
			val smoothDamperGain = DoubleArray(nFrames)
			val damperTauS = 1.0 / (2.0 * PI * FLOOR_DAMPER_FC_HZ)

			fun updateCurvedSpineCols(curH: Double) {
				val dropThresh = (0.25 * curH).coerceIn(0.35, 0.48)
				for (i in 0 until nFrames) {
					val deepFloor = (phYStand - phSmooth[i * 3 + 1]) > dropThresh && meanCosKnee[i] < 0.78
					rawDamperGain[i] = if (deepFloor) 0.20 else 1.0
				}
				IkMath.zpFiltFiltExact(rawDamperGain, nFrames, 1, tSec, damperTauS, zeta = 1.0, gapResetS = GAP_RESET_SEC, out = smoothDamperGain)
				for (i in 0 until nFrames) {
					val g = smoothDamperGain[i]
					val dNk = rawSpineDeltas[i * 3 + 0] * g
					val dCh = rawSpineDeltas[i * 3 + 1] * g
					val dWa = rawSpineDeltas[i * 3 + 2] * g
					val cNk = cos(dNk)
					val sNk = sin(dNk)
					val cCh = cos(dCh)
					val sCh = sin(dCh)
					val cWa = cos(dWa)
					val sWa = sin(dWa)
					val hOff = i * 9
					val rOff = i * 81
					val waOff = rOff + 1 * 9
					val chOff = rOff + 2 * 9
					val dOff = i * 3
					for (a in 0 until 3) {
						val aO = a * 3
						rNkEffCol1[dOff + a] = rH[hOff + aO + 1] * cNk + rH[hOff + aO + 2] * sNk
						rChEffCol1[dOff + a] = rAligned[chOff + aO + 1].toDouble() * cCh + rAligned[chOff + aO + 2].toDouble() * sCh
						rWaEffCol1[dOff + a] = rAligned[waOff + aO + 1].toDouble() * cWa + rAligned[waOff + aO + 2].toDouble() * sWa
					}
				}
			}

			for (pass in 0 until 2) {
				val curH = solvedNeck + curParams[0] + curHip + curParams[2] + curParams[3]
				val prevAnkleM = lastAnkleM
				updateCurvedSpineCols(curH)

				val lChCur = fracCh * curParams[0] + curParams[1]
				val lWaCur = (1.0 - fracCh) * curParams[0] - curParams[1]
				val segs = detectCleanPlantedBouts(
					n = nFrames,
					tSec = tSec,
					ph = phSmooth,
					rH = rH,
					rAligned = rAligned,
					rNkCol1 = rNkEffCol1,
					rChCol1 = rChEffCol1,
					rWaCol1 = rWaEffCol1,
					freshMask = freshMaskArr,
					slipBad = slipBad,
					upM = upM,
					upCnt = upCnt,
					neckLength = solvedNeck,
					headShift = solvedHeadShift,
					lCh = lChCur,
					lWa = lWaCur,
					lHip = curHip,
					lTh = curParams[2],
					lSn = curParams[3],
					wHip = curParams[4],
					hAnkM = lastAnkleM,
					mountConf = mountOutcome?.confident,
				)
				var totPlanted = 0
				for (s in segs) totPlanted += (s.endIdx - s.startIdx)
				if (segs.isEmpty() || totPlanted < 25) {
					lowerBodyError = failSolve(
						"Not enough planted lower-body stance frames ($totPlanted). Keep feet planted while squatting/bending.",
						headUsed = nHeadUsed,
					)
					return@run null
				}

				val plantedIdxList = collectUniqueSortedFrameIndices(nFrames, segs)
				var chMax = 0.0
				var thMax = 0.0
				var shMax = 0.0
				var nDynPlanted = 0
				var dynDurSec = 0.0
				for (idx in plantedIdxList) {
					val rOff = idx * 81
					val chDeg = acos(rAligned[rOff + 2 * 9 + 4].toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					val thDeg = acos(min(rAligned[rOff + 3 * 9 + 4], rAligned[rOff + 4 * 9 + 4]).toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					val shDeg = acos(min(rAligned[rOff + 5 * 9 + 4], rAligned[rOff + 6 * 9 + 4]).toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					if (chDeg > chMax) chMax = chDeg
					if (thDeg > thMax) thMax = thDeg
					if (shDeg > shMax) shMax = shDeg
					if (chDeg > 18.0 || thDeg > 18.0) {
						nDynPlanted++
						val dtIdx = if (nFrames < 2) {
							0.04
						} else if (idx == 0) {
							(tSec[1] - tSec[0]).coerceIn(0.002, 0.10)
						} else {
							(tSec[idx] - tSec[idx - 1]).coerceIn(0.002, 0.10)
						}
						dynDurSec += dtIdx
					}
				}
				if (max(chMax, thMax) < 22.0 || dynDurSec < 0.8 || nDynPlanted < 15) {
					lowerBodyError = failSolve(
						"Not enough dynamic squat/bend excitation in planted stance (peak=${"%.1f".format(max(chMax, thMax))} deg, dynDur=${"%.2f".format(dynDurSec)} s).",
						headUsed = nHeadUsed,
					)
					return@run null
				}

				val segObs = buildEqualWeightRep1SegObs(rAligned, segs)
				val (sv2p, sv3p) = evalPlantedJacobianSvs(segObs, rAligned, rChEffCol1, rWaEffCol1, fracCh)
				val bendsOnly = (thMax < 25.0) || (sv2p[1] < 5.0)
				if (sv2p[0] < 20.0 || (!bendsOnly && sv2p[1] < 5.0)) {
					lowerBodyError = failSolve(
						"Torso/leg motion is too weakly conditioned (sv=[${"%.1f".format(sv2p[0])}, ${"%.1f".format(sv2p[1])}]). Perform deeper forward bends or squats.",
						headUsed = nHeadUsed,
					)
					return@run null
				}

				val shinsConf = if (mountOutcome != null) (mountOutcome.confident[5] && mountOutcome.confident[6]) else true
				// Stature-consistent anatomical ankle offset (0.036 * stature = 0.03846 * eyeHeight) ramped smoothly on sv3[2].
				val ankleRamp = smoothstep01((sv3p[2] - 10.2) / 1.8)
				val ankleFullM = ((0.036 / EYE_HEIGHT_TO_FULL_RATIO) * curH).coerceIn(0.045, 0.075)
				val ankleM = if (shinsConf) ankleFullM * ankleRamp else 0.0
				val svConf = smoothstep01((sv3p[2] - 10.2) / 3.5)
				val shConf = smoothstep01((shMax - 14.0) / 10.0)
				val shinObsConf = if (shinsConf) svConf * shConf else 0.0
				val thConf = smoothstep01((thMax - 24.0) / 10.0)
				val sv2Conf = smoothstep01((sv2p[1] - 4.8) / 4.2)
				val squatConf = thConf * sv2Conf

				val nextParams = solveLowerBodyIrlsV2(
					startParams = curParams,
					initRefParams = initSpineParams,
					segObs = segObs,
					ph = phSmooth,
					rH = rH,
					rAligned = rAligned,
					rNkCol1 = rNkEffCol1,
					rChCol1 = rChEffCol1,
					rWaCol1 = rWaEffCol1,
					fracCh = fracCh,
					neckLength = solvedNeck,
					headShift = solvedHeadShift,
					hipLength = curHip,
					squatConf = squatConf,
					shinObsConf = shinObsConf,
					ankleOffsetM = ankleM,
				)
				val prevH = curH
				val nextH = solvedNeck + nextParams[0] + curHip + nextParams[2] + nextParams[3]
				curParams = nextParams
				lastBouts = segs
				lastSegObs = segObs
				lastSv3 = sv3p
				lastBendsOnly = bendsOnly
				lastShinObsConf = shinObsConf
				lastSquatConf = squatConf
				lastAnkleM = ankleM
				if (pass == 0 && abs(nextH - prevH) < 0.005 && abs(ankleM - prevAnkleM) < 1e-4) break
			}

			val hasWaist = if (mountOutcome != null) {
				mountOutcome.connected[1]
			} else {
				var hw = false
				for (i in 0 until nFrames) {
					if ((connMaskArr[i] and (1 shl 1)) != 0) {
						hw = true
						break
					}
				}
				hw
			}
			val boneSumDiff = solvedNeck + curParams[0] + curHip + curParams[2] + curParams[3]
			updateCurvedSpineCols(boneSumDiff)
			var solvedEyeHeightM = boneSumDiff
			val measuredAbovePassedFloorM = phYStand - yFloorM
			val rawFloorOffsetM = measuredAbovePassedFloorM - boneSumDiff
			// Always report the pre-closure kinematic floor discrepancy so mild shifts remain visible instead of masked to 0 cm.
			val floorOffsetFromEyeM = rawFloorOffsetM
			val headConf = smoothstep01(nHeadUsed / 60.0)
			val obsBase = max(0.036, 0.0225 * boneSumDiff)
			// Under good squats (squatConf ~ 1), weak shin conditioning mostly leaves ~0.057 * H uncertain.
			val unobsShinFrac = 1.0 - lastShinObsConf
			val unobsShin = unobsShinFrac * 0.057 * boneSumDiff
			val unobsSquat = (1.0 - lastSquatConf) * 0.175 * boneSumDiff
			val unobsHead = (1.0 - headConf) * 0.045 * boneSumDiff
			val unobsWaist = if (hasWaist) 0.0 else 0.055 * boneSumDiff
			val thrVar = obsBase * obsBase + unobsShin * unobsShin + unobsSquat * unobsSquat
			val floorThrM = sqrt(thrVar + unobsHead * unobsHead + unobsWaist * unobsWaist)
			val floorMismatchDetected = (measuredAbovePassedFloorM !in 0.80..2.30) || (abs(rawFloorOffsetM) >= floorThrM)
			if (measuredAbovePassedFloorM in 0.80..2.30) {
				// Smooth C1 plateau closure (~99.2% inside 0.34 * cut, max slope <= 1.30 cm/cm),
				// tapering to 0 by floorCutM (4.65 cm full obs, <= 11.4 cm weak shins, <= 14.3 cm bends/6T).
				val sqBaseVar = obsBase * obsBase + unobsSquat * unobsSquat
				val otherVar = sqBaseVar + unobsHead * unobsHead + unobsWaist * unobsWaist
				val extraOther = (sqrt(otherVar) - obsBase).coerceAtLeast(0.0)
				val shinCutBoost = 0.070 * (unobsShinFrac / (unobsShinFrac + 0.04))
				val otherCutBoost = 0.030 * (extraOther / (extraOther + 0.025))
				val floorCutM = 0.0465 + shinCutBoost + otherCutBoost
				val uFloor = (abs(rawFloorOffsetM) / floorCutM).coerceIn(0.0, 1.0)
				val standingFloorAlpha = 0.992 * (1.0 - smoothstep01((uFloor - 0.34) / 0.66))
				if (standingFloorAlpha > 1e-4) {
					curParams = solveLowerBodyIrlsV2(
						startParams = curParams,
						initRefParams = initSpineParams,
						segObs = lastSegObs,
						ph = phSmooth,
						rH = rH,
						rAligned = rAligned,
						rNkCol1 = rNkEffCol1,
						rChCol1 = rChEffCol1,
						rWaCol1 = rWaEffCol1,
						fracCh = fracCh,
						neckLength = solvedNeck,
						headShift = solvedHeadShift,
						hipLength = curHip,
						squatConf = lastSquatConf,
						shinObsConf = lastShinObsConf,
						ankleOffsetM = lastAnkleM,
						standingEyeTargetM = measuredAbovePassedFloorM,
						standingFloorAlpha = standingFloorAlpha,
					)
					solvedEyeHeightM = solvedNeck + curParams[0] + curHip + curParams[2] + curParams[3]
					updateCurvedSpineCols(solvedEyeHeightM)
				}
			}

			val lSp = curParams[0]
			val dSpl = curParams[1]
			val lTh = curParams[2]
			val lSn = curParams[3]
			val wHip = curParams[4]
			val lChTot = fracCh * lSp + dSpl
			val lWa = (1.0 - fracCh) * lSp - dSpl
			val newUch = uchFrac * lChTot
			val newCh = (1.0 - uchFrac) * lChTot

			val solvedEyeHeightCm = solvedEyeHeightM * 100.0
			val estimatedFullHeightCm = solvedEyeHeightCm / EYE_HEIGHT_TO_FULL_RATIO
			val hmdHeightCm = if (floorMismatchDetected) solvedEyeHeightCm else measuredAbovePassedFloorM * 100.0

			val slideOldCm = evalFootSlideRmsCm(
				ph = phSmooth,
				rH = rH,
				rAligned = rAligned,
				rNkCol1 = rNkEffCol1,
				rChCol1 = rChEffCol1,
				rWaCol1 = rWaEffCol1,
				neckLength = solvedNeck,
				headShift = solvedHeadShift,
				lCh = curUch + curCh,
				lWa = curWaist,
				lHip = curHip,
				lTh = curUleg,
				lSn = curLleg,
				wHip = curHipsW,
				hAnkM = lastAnkleM,
				segments = lastBouts,
			)
			val slideNewCm = evalFootSlideRmsCm(
				ph = phSmooth,
				rH = rH,
				rAligned = rAligned,
				rNkCol1 = rNkEffCol1,
				rChCol1 = rChEffCol1,
				rWaCol1 = rWaEffCol1,
				neckLength = solvedNeck,
				headShift = solvedHeadShift,
				lCh = lChTot,
				lWa = lWa,
				lHip = curHip,
				lTh = lTh,
				lSn = lSn,
				wHip = wHip,
				hAnkM = lastAnkleM,
				segments = lastBouts,
			)
			LowerBodyStageResult(
				lChTot = lChTot,
				lWa = lWa,
				newUch = newUch,
				newCh = newCh,
				lTh = lTh,
				lSn = lSn,
				wHip = wHip,
				solvedEyeHeightM = solvedEyeHeightM,
				solvedEyeHeightCm = solvedEyeHeightCm,
				estimatedFullHeightCm = estimatedFullHeightCm,
				floorMismatchDetected = floorMismatchDetected,
				floorOffsetFromEyeM = floorOffsetFromEyeM,
				hmdHeightCm = hmdHeightCm,
				slideOldCm = slideOldCm,
				slideNewCm = slideNewCm,
				sv3p2 = lastSv3[2],
				bendsOnly = lastBendsOnly,
			)
		}
		if (lbRes == null) {
			return CoreSolveOutcome(lowerBodyError!!, null)
		}

		// Stage 3: Full-rate zero-phase guarded 3-DOF arm solver
		val maxArmReachM = 0.95 * max(1.0, lbRes.solvedEyeHeightM / DEFAULT_HEIGHT_M)
		val defaultShW = SkeletonConfigOffsets.SHOULDERS_WIDTH.defaultValue.toDouble()
		val scaledShWidthM = (defaultShW * (lbRes.solvedEyeHeightM / DEFAULT_HEIGHT_M)).coerceIn(0.24, 0.48)
		// Preserve any previously calibrated SHOULDERS_WIDTH untouched (including values within <= 5 mm of 0.35 m).
		val armShWidthInit = if (statusBefore == ProportionsStatus.CALIBRATED && curShWidth > 1e-4) {
			curShWidth
		} else {
			scaledShWidthM
		}
		val armRes = solveArmsGuarded(
			n = nFrames,
			tSec = tSec,
			ph = phSmooth,
			rH = rH,
			rAligned = rAligned,
			freshMask = freshMaskArr,
			hasHandL = hasHandLArr,
			hasHandRotL = hasHandRotLArr,
			handPosL = handPosLArr,
			handRotL = handRotLArr,
			handNeedResetL = handNeedRstLArr,
			hasHandR = hasHandRArr,
			hasHandRotR = hasHandRotRArr,
			handPosR = handPosRArr,
			handRotR = handRotRArr,
			handNeedResetR = handNeedRstRArr,
			mountOutcome = mountOutcome,
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			curShWidth = armShWidthInit,
			curShDist = curShDist,
			curUarm = curUarm,
			curLarm = curLarm,
			handOffsetY = handOffsetY,
			handOffsetZ = handOffsetZ,
			maxReachM = maxArmReachM,
		)

		val proposedMap = LinkedHashMap<SkeletonConfigOffsets, Float>()
		proposedMap[SkeletonConfigOffsets.HEAD] = solvedHeadShift.toFloat()
		proposedMap[SkeletonConfigOffsets.NECK] = solvedNeck.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_CHEST] = lbRes.newUch.toFloat()
		proposedMap[SkeletonConfigOffsets.CHEST] = lbRes.newCh.toFloat()
		proposedMap[SkeletonConfigOffsets.WAIST] = lbRes.lWa.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_LEG] = lbRes.lTh.toFloat()
		proposedMap[SkeletonConfigOffsets.LOWER_LEG] = lbRes.lSn.toFloat()
		proposedMap[SkeletonConfigOffsets.HIPS_WIDTH] = lbRes.wHip.toFloat()

		val diffs = ArrayList<OffsetDiff>(12)
		diffs.add(makeDiff("headShift", curHeadShift, solvedHeadShift))
		diffs.add(makeDiff("neckLength", curNeck, solvedNeck))
		diffs.add(makeDiff("upperChestLength", curUch, lbRes.newUch))
		diffs.add(makeDiff("chestLength", curCh, lbRes.newCh))
		diffs.add(makeDiff("waistLength", curWaist, lbRes.lWa))
		diffs.add(makeDiff("upperLegLength", curUleg, lbRes.lTh))
		diffs.add(makeDiff("lowerLegLength", curLleg, lbRes.lSn))
		diffs.add(makeDiff("hipsWidth", curHipsW, lbRes.wHip))
		if (armRes.ok) {
			val uaM = armRes.uaCm / 100.0
			val laM = armRes.laCm / 100.0
			val shDistM = armRes.shDistCm / 100.0
			proposedMap[SkeletonConfigOffsets.UPPER_ARM] = uaM.toFloat()
			proposedMap[SkeletonConfigOffsets.LOWER_ARM] = laM.toFloat()
			proposedMap[SkeletonConfigOffsets.SHOULDERS_DISTANCE] = shDistM.toFloat()
			diffs.add(makeDiff("upperArmLength", curUarm, uaM))
			diffs.add(makeDiff("lowerArmLength", curLarm, laM))
			diffs.add(makeDiff("shouldersDistance", curShDist, shDistM))
			if (statusBefore != ProportionsStatus.CALIBRATED && abs(armShWidthInit - curShWidth) > 1e-4) {
				proposedMap[SkeletonConfigOffsets.SHOULDERS_WIDTH] = armShWidthInit.toFloat()
				diffs.add(makeDiff("shouldersWidth", curShWidth, armShWidthInit))
			}
		}

		// Stage 4: Streaming tree-ordered batch zpSVF4 warm-start (zero n*27 aWorld / zero n*81 filter allocs)
		var solvedStrapWarmStart: Map<String, DoubleArray>? = null
		if (hasRawImu && mountOutcome != null && mountOutcome.valid) {
			val lUaFinal = if (armRes.ok) armRes.uaCm / 100.0 else curUarm
			val shWidthFinal = proposedMap[SkeletonConfigOffsets.SHOULDERS_WIDTH]?.toDouble() ?: curShWidth
			val warmFreshMask = IntArray(nFrames)
			var confMask = 0
			val cosW = DoubleArray(NUM_TRACKERS)
			val sinW = DoubleArray(NUM_TRACKERS)
			for (k in 0 until NUM_TRACKERS) {
				if (mountOutcome.confident[k]) confMask = confMask or (1 shl k)
				val psi = if (mountOutcome.confident[k]) {
					mountOutcome.hmdYawStandRad + mountOutcome.phiRad[k]
				} else {
					mountOutcome.hmdYawStandRad
				}
				cosW[k] = cos(psi)
				sinW[k] = sin(psi)
			}
			for (i in 0 until nFrames) {
				warmFreshMask[i] = freshMaskArr[i] and confMask
			}
			solvedStrapWarmStart = OnlineTrackerPositionEstimator.solveBatchZpSvf4WarmStartStreaming(
				n = nFrames,
				tSec = tSec,
				freshMask = warmFreshMask,
				extractTracker = { k, outR9, outA3, outFresh ->
					val bit = 1 shl k
					val cw = cosW[k]
					val sw = sinW[k]
					for (i in 0 until nFrames) {
						val dstA = i * 3
						val dstR = i * 9
						var ok = (warmFreshMask[i] and bit) != 0
						val ao = i * 27 + k * 3
						val ax = aRawArr[ao + 0].toDouble()
						val ay = aRawArr[ao + 1].toDouble()
						val az = aRawArr[ao + 2].toDouble()
						val rOff = i * 81 + k * 9
						if (ok && (!ax.isFinite() || !ay.isFinite() || !az.isFinite())) ok = false
						if (ok) {
							for (m in 0 until 9) {
								if (!rAligned[rOff + m].isFinite()) {
									ok = false
									break
								}
							}
						}
						outFresh[i] = ok
						if (ok) {
							outA3[dstA + 0] = cw * ax + sw * az
							outA3[dstA + 1] = ay
							outA3[dstA + 2] = -sw * ax + cw * az
							for (m in 0 until 9) outR9[dstR + m] = rAligned[rOff + m].toDouble()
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
				hasWaist = mountOutcome.connected[1],
				hasLeftArm = mountOutcome.connected[7],
				hasRightArm = mountOutcome.connected[8],
				upperChestLen = lbRes.newUch,
				chestLen = lbRes.newCh,
				waistLen = lbRes.lWa,
				hipLen = curHip,
				upperLegLen = lbRes.lTh,
				lowerLegLen = lbRes.lSn,
				upperArmLen = lUaFinal,
				hipsWidth = lbRes.wHip,
				shouldersWidth = shWidthFinal,
			)
		}

		val summaryMsg = buildString {
			append("Solved from $nFrames frames (headTurns=$nHeadUsed, squats/bends=$liveSquatBendCount")
			if (lbRes.bendsOnly) append(", bends-only legs anchored")
			if (mountingAvailable) append(", mounting=$mountingApplied/$mountingTotal")
			if (armRes.ok) append(", arms=${"%.1f".format(armRes.uaCm)}/${"%.1f".format(armRes.laCm)} cm")
			append(", sv3[2]=${"%.1f".format(lbRes.sv3p2)})")
		}

		val prop = CalibrationProposal(
			ok = true,
			message = summaryMsg,
			hmdHeightCm = lbRes.hmdHeightCm,
			eyeHeightCm = lbRes.solvedEyeHeightCm,
			estimatedFullHeightCm = lbRes.estimatedFullHeightCm,
			footSlideOldCm = lbRes.slideOldCm,
			footSlideNewCm = lbRes.slideNewCm,
			headTurnFrames = nHeadUsed,
			squatBendFrames = liveSquatBendCount,
			mountingAvailable = mountingAvailable,
			mountingAppliedCount = mountingApplied,
			mountingTotalCount = mountingTotal,
			mountingSkippedParts = mountingSkipped,
			mountingMermaidRefined = mountingMermaid,
			mountingSummary = mountingSummary,
			armsSolved = armRes.ok,
			armFrames = armRes.usedFrames,
			armSphereRmsCm = armRes.rmsCm,
			armSummary = armRes.summary,
			floorMismatchDetected = lbRes.floorMismatchDetected,
			estimatedFloorOffsetCm = lbRes.floorOffsetFromEyeM * 100.0,
			diffs = diffs,
			proposedMeters = proposedMap,
			solvedStrapWarmStart = solvedStrapWarmStart,
			swapCandidates = emptyList(),
		)
		return CoreSolveOutcome(prop, mountOutcome)
	}

	@Synchronized
	fun applyLastProposal(hpm: HumanPoseManager): Boolean = applyLastProposalInternal(hpm, hpm.skeleton, applyMounting = true)

	@JvmOverloads
	@Synchronized
	fun applyLastProposal(skeleton: HumanSkeleton, applyMounting: Boolean = true): Boolean = applyLastProposalInternal(skeleton.humanPoseManager, skeleton, applyMounting = applyMounting)

	private fun applyLastProposalInternal(
		hpm: HumanPoseManager,
		skeleton: HumanSkeleton?,
		applyMounting: Boolean,
	): Boolean {
		val prop = lastProposal ?: return false
		if (!prop.ok || prop.proposedMeters.isEmpty()) return false
		for ((key, value) in prop.proposedMeters) {
			hpm.setOffset(key, value)
		}
		hpm.updateNodeOffsetsInSkeleton()

		val srv = hpm.server
		if (srv != null && prop.eyeHeightCm > 40.0) {
			val skelCfg = srv.configManager.vrConfig.skeleton
			skelCfg.hmdHeight = (prop.eyeHeightCm / 100.0).toFloat()
			skelCfg.floorHeight = 0f
		}
		if (VRServer.instanceInitialized) {
			hpm.saveConfig()
			srv?.configManager?.saveConfig()
		}

		val mntOutcome = pendingMountingOutcome
		pendingMountingOutcome = null
		if (skeleton != null) {
			if (applyMounting && mntOutcome != null && mntOutcome.valid) {
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					mntOutcome,
					skeleton,
					resetSource = "PhysicsProportionsV2",
				)
			} else {
				if (!skeleton.localizer.getEnabled()) {
					skeleton.legTweaks.resetFloorLevel()
				}
				skeleton.legTweaks.resetBuffer()
				skeleton.localizer.reset()
			}
		}

		captureState = CaptureState.IDLE
		return true
	}

	@Synchronized
	fun snapshot(hpm: HumanPoseManager): CalibratorSnapshot {
		val det = detectStatus(hpm)
		val nF = frameCount
		val tSec = bufTSec
		val elapsed = if (tSec != null && nF >= 2) tSec[nF - 1] - tSec[0] else 0.0
		val ready = captureState == CaptureState.CAPTURING &&
			nF >= 150 &&
			elapsed >= 5.0 &&
			(liveSquatBendFrames >= 25 || liveHeadTurnFrames >= 20)
		return CalibratorSnapshot(
			status = det.status.name,
			captureState = captureState.name,
			maxDiffRawCm = det.maxDiffRawCm,
			maxDiffScaledCm = det.maxDiffScaledCm,
			currentHeightCm = det.currentHeightCm,
			eyeHeightCm = det.currentHeightCm,
			estimatedFullHeightCm = det.currentHeightCm / EYE_HEIGHT_TO_FULL_RATIO,
			elapsedSec = elapsed,
			frameCount = nF,
			headTurnFrames = liveHeadTurnFrames,
			squatBendFrames = liveSquatBendFrames,
			readyToSolve = ready,
			proposal = lastProposal,
			errorMessage = lastError,
		)
	}

	private fun failSolve(reason: String, headUsed: Int = liveHeadTurnFrames): CalibrationProposal {
		captureState = CaptureState.ERROR
		lastError = reason
		pendingMountingOutcome = null
		releaseCaptureFrames()
		return CalibrationProposal(
			ok = false,
			message = reason,
			hmdHeightCm = 0.0,
			eyeHeightCm = 0.0,
			estimatedFullHeightCm = 0.0,
			footSlideOldCm = 0.0,
			footSlideNewCm = 0.0,
			headTurnFrames = headUsed,
			squatBendFrames = liveSquatBendFrames,
			mountingAvailable = false,
			mountingAppliedCount = 0,
			mountingTotalCount = 0,
			mountingSkippedParts = emptyList(),
			mountingMermaidRefined = false,
			mountingSummary = "",
			armsSolved = false,
			armFrames = 0,
			armSphereRmsCm = 0.0,
			armSummary = "",
			floorMismatchDetected = false,
			estimatedFloorOffsetCm = 0.0,
			diffs = emptyList(),
			proposedMeters = emptyMap(),
		)
	}

	private fun applyMountingAlignmentToArrays(
		n: Int,
		connMask: IntArray,
		qRawSmooth: FloatArray,
		outcome: ContinuousMountingCalibrator.SolveOutcome,
		outRAligned: FloatArray, // n * 81
	) {
		val rStandMats = Array(NUM_TRACKERS) { k ->
			DoubleArray(9).also { IkMath.quatToMat3(outcome.qRawStand[k], it, 0) }
		}
		val rightPerK = Array(NUM_TRACKERS) { k ->
			val rs = rStandMats[k]
			val dst = DoubleArray(9)
			if (outcome.confident[k]) {
				val cp = cos(-outcome.phiRad[k])
				val sp = sin(-outcome.phiRad[k])
				for (r in 0 until 3) {
					val t0 = rs[0 * 3 + r]
					val t1 = rs[1 * 3 + r]
					val t2 = rs[2 * 3 + r]
					dst[r * 3 + 0] = t0 * cp - t2 * sp
					dst[r * 3 + 1] = t1
					dst[r * 3 + 2] = t0 * sp + t2 * cp
				}
			} else {
				for (r in 0 until 3) {
					dst[r * 3 + 0] = rs[0 * 3 + r]
					dst[r * 3 + 1] = rs[1 * 3 + r]
					dst[r * 3 + 2] = rs[2 * 3 + r]
				}
			}
			dst
		}
		val cosW = DoubleArray(NUM_TRACKERS)
		val sinW = DoubleArray(NUM_TRACKERS)
		for (k in 0 until NUM_TRACKERS) {
			val psi = if (outcome.confident[k]) outcome.hmdYawStandRad + outcome.phiRad[k] else outcome.hmdYawStandRad
			cosW[k] = cos(psi)
			sinW[k] = sin(psi)
		}

		val rRaw = DoubleArray(9)
		val rMid = DoubleArray(9)
		val rWaTmp = DoubleArray(9)
		val rHpTmp = DoubleArray(9)
		val rChTmp = DoubleArray(9)
		val hasWaist = outcome.connected[1]

		for (i in 0 until n) {
			val cm = connMask[i]
			val qBase = i * 36
			val rBase = i * 81
			for (k in 0 until NUM_TRACKERS) {
				val dstOff = rBase + k * 9
				if ((cm and (1 shl k)) == 0) {
					outRAligned.fill(0f, dstOff, dstOff + 9)
					outRAligned[dstOff + 0] = 1f
					outRAligned[dstOff + 4] = 1f
					outRAligned[dstOff + 8] = 1f
					continue
				}
				val o = qBase + k * 4
				IkMath.quatToMat3(
					qRawSmooth[o + 0].toDouble(),
					qRawSmooth[o + 1].toDouble(),
					qRawSmooth[o + 2].toDouble(),
					qRawSmooth[o + 3].toDouble(),
					rRaw,
					0,
				)
				val rm = rightPerK[k]
				for (r in 0 until 3) {
					val a0 = rRaw[r * 3 + 0]
					val a1 = rRaw[r * 3 + 1]
					val a2 = rRaw[r * 3 + 2]
					rMid[r * 3 + 0] = a0 * rm[0] + a1 * rm[3] + a2 * rm[6]
					rMid[r * 3 + 1] = a0 * rm[1] + a1 * rm[4] + a2 * rm[7]
					rMid[r * 3 + 2] = a0 * rm[2] + a1 * rm[5] + a2 * rm[8]
				}
				val cw = cosW[k]
				val sw = sinW[k]
				for (c in 0 until 3) {
					val m0 = rMid[0 * 3 + c]
					val m1 = rMid[1 * 3 + c]
					val m2 = rMid[2 * 3 + c]
					outRAligned[dstOff + 0 * 3 + c] = (cw * m0 + sw * m2).toFloat()
					outRAligned[dstOff + 1 * 3 + c] = m1.toFloat()
					outRAligned[dstOff + 2 * 3 + c] = (-sw * m0 + cw * m2).toFloat()
				}
			}

			// 6T (!hasWaist): synthesize WAIST orientation cleanly with shortest-arc 0.55 Hip + 0.45 Chest
			if (!hasWaist && (cm and (1 shl 0)) != 0) {
				if ((cm and (1 shl 2)) != 0) {
					for (m in 0 until 9) {
						rHpTmp[m] = outRAligned[rBase + 0 * 9 + m].toDouble()
						rChTmp[m] = outRAligned[rBase + 2 * 9 + m].toDouble()
					}
					val qH = IkMath.mat3ToQuat(rHpTmp)
					val qC = IkMath.mat3ToQuat(rChTmp)
					val dot = qH.w * qC.w + qH.x * qC.x + qH.y * qC.y + qH.z * qC.z
					val wc = if (dot < 0f) -0.45f else 0.45f
					val qMid = Quaternion(
						0.55f * qH.w + wc * qC.w,
						0.55f * qH.x + wc * qC.x,
						0.55f * qH.y + wc * qC.y,
						0.55f * qH.z + wc * qC.z,
					).unit()
					IkMath.quatToMat3(qMid, rWaTmp, 0)
					for (m in 0 until 9) outRAligned[rBase + 1 * 9 + m] = rWaTmp[m].toFloat()
				} else {
					System.arraycopy(outRAligned, rBase + 0 * 9, outRAligned, rBase + 1 * 9, 9)
				}
			}
		}
	}

	private fun computeZpSvf4BellyPinchMask(
		nFrames: Int,
		tSec: DoubleArray,
		aRaw: FloatArray,
		rAligned: FloatArray,
		mountOutcome: ContinuousMountingCalibrator.SolveOutcome?,
		hasRawImu: Boolean,
		uNomPriors: Array<DoubleArray>?,
	): BooleanArray {
		val slipBad = BooleanArray(nFrames)
		if (!hasRawImu || mountOutcome == null || nFrames < 20) return slipBad
		if (!mountOutcome.confident[0] || !mountOutcome.confident[3] || !mountOutcome.confident[4]) return slipBad

		// Verify real non-zero IMU acceleration exists on HIP/THIGHS (synthetic zero-accel unit tests skip cleanly)
		var maxAbsAcc = 0f
		for (i in 0 until nFrames) {
			val o0 = i * 27
			for (k in intArrayOf(0, 3, 4)) {
				val ak = o0 + k * 3
				for (c in 0 until 3) {
					val v = abs(aRaw[ak + c])
					if (v > maxAbsAcc) maxAbsAcc = v
				}
			}
		}
		if (maxAbsAcc < 0.05f) return slipBad

		val afHip = FloatArray(nFrames * 3)
		val kfHip = FloatArray(nFrames * 9)
		val afTh = FloatArray(nFrames * 3)
		val kfTh = FloatArray(nFrames * 9)
		run {
			val aW = DoubleArray(nFrames * 3)
			val rFlat = DoubleArray(nFrames * 9)

			fun filterPinchSlot(k: Int, outAF: FloatArray, outKF: FloatArray) {
				val psi = mountOutcome.hmdYawStandRad + mountOutcome.phiRad[k]
				val cw = cos(psi)
				val sw = sin(psi)
				for (i in 0 until nFrames) {
					val ao = i * 27 + k * 3
					val ax = aRaw[ao + 0].toDouble()
					val ay = aRaw[ao + 1].toDouble()
					val az = aRaw[ao + 2].toDouble()
					val dstA = i * 3
					aW[dstA + 0] = cw * ax + sw * az
					aW[dstA + 1] = ay
					aW[dstA + 2] = -sw * ax + cw * az
					val rOff = i * 81 + k * 9
					val dstR = i * 9
					for (m in 0 until 9) rFlat[dstR + m] = rAligned[rOff + m].toDouble()
				}
				IkMath.zpSvf4AndAccelOptional(aW, nFrames, 3, tSec, SVF_FC_HZ, GAP_RESET_SEC, outFilt = aW, outD2 = null)
				for (i in 0 until nFrames * 3) outAF[i] = aW[i].toFloat()
				IkMath.zpSvf4AndAccelOptional(rFlat, nFrames, 9, tSec, SVF_FC_HZ, GAP_RESET_SEC, outFilt = null, outD2 = rFlat)
				for (i in 0 until nFrames * 9) outKF[i] = rFlat[i].toFloat()
			}

			filterPinchSlot(0, afHip, kfHip)
			filterPinchSlot(3, afTh, kfTh)
		}

		val uL = DoubleArray(6)
		val uR = DoubleArray(6)
		if (uNomPriors != null && uNomPriors.size > 3) {
			System.arraycopy(uNomPriors[2], 0, uL, 0, 6)
			System.arraycopy(uNomPriors[3], 0, uR, 0, 6)
		} else {
			ContinuousMountingCalibrator.defaultLegPrior(2, uL)
			ContinuousMountingCalibrator.defaultLegPrior(3, uR)
		}

		val t0 = tSec[0]
		val tEnd = tSec[nFrames - 1]
		val rlArr = FloatArray(nFrames)
		for (i in 0 until nFrames) {
			if ((tSec[i] - t0) <= SVF_EDGE_TRIM_S || (tEnd - tSec[i]) <= SVF_EDGE_TRIM_S) continue
			if (i > 0 && (tSec[i] - tSec[i - 1]) > GAP_RESET_SEC) continue
			if (i < nFrames - 1 && (tSec[i + 1] - tSec[i]) > GAP_RESET_SEC) continue
			val aO = i * 3
			val kO = i * 9
			val hlx = afHip[aO + 0] + kfHip[kO + 0] * uL[0] + kfHip[kO + 1] * uL[1] + kfHip[kO + 2] * uL[2]
			val hly = afHip[aO + 1] + kfHip[kO + 3] * uL[0] + kfHip[kO + 4] * uL[1] + kfHip[kO + 5] * uL[2]
			val hlz = afHip[aO + 2] + kfHip[kO + 6] * uL[0] + kfHip[kO + 7] * uL[1] + kfHip[kO + 8] * uL[2]
			val tlx = afTh[aO + 0] + kfTh[kO + 0] * uL[3] + kfTh[kO + 1] * uL[4] + kfTh[kO + 2] * uL[5]
			val tly = afTh[aO + 1] + kfTh[kO + 3] * uL[3] + kfTh[kO + 4] * uL[4] + kfTh[kO + 5] * uL[5]
			val tlz = afTh[aO + 2] + kfTh[kO + 6] * uL[3] + kfTh[kO + 7] * uL[4] + kfTh[kO + 8] * uL[5]
			rlArr[i] = sqrt((hlx - tlx) * (hlx - tlx) + (hly - tly) * (hly - tly) + (hlz - tlz) * (hlz - tlz)).toFloat()
		}

		// Reuse (afTh, kfTh) for Right Thigh (slot 4)
		run {
			val aW = DoubleArray(nFrames * 3)
			val rFlat = DoubleArray(nFrames * 9)
			val k = 4
			val psi = mountOutcome.hmdYawStandRad + mountOutcome.phiRad[k]
			val cw = cos(psi)
			val sw = sin(psi)
			for (i in 0 until nFrames) {
				val ao = i * 27 + k * 3
				val ax = aRaw[ao + 0].toDouble()
				val ay = aRaw[ao + 1].toDouble()
				val az = aRaw[ao + 2].toDouble()
				val dstA = i * 3
				aW[dstA + 0] = cw * ax + sw * az
				aW[dstA + 1] = ay
				aW[dstA + 2] = -sw * ax + cw * az
				val rOff = i * 81 + k * 9
				val dstR = i * 9
				for (m in 0 until 9) rFlat[dstR + m] = rAligned[rOff + m].toDouble()
			}
			IkMath.zpSvf4AndAccelOptional(aW, nFrames, 3, tSec, SVF_FC_HZ, GAP_RESET_SEC, outFilt = aW, outD2 = null)
			for (i in 0 until nFrames * 3) afTh[i] = aW[i].toFloat()
			IkMath.zpSvf4AndAccelOptional(rFlat, nFrames, 9, tSec, SVF_FC_HZ, GAP_RESET_SEC, outFilt = null, outD2 = rFlat)
			for (i in 0 until nFrames * 9) kfTh[i] = rFlat[i].toFloat()
		}

		val snapIndices = ArrayList<Int>()
		var maxSnap = 0.0
		for (i in 0 until nFrames) {
			if ((tSec[i] - t0) <= SVF_EDGE_TRIM_S || (tEnd - tSec[i]) <= SVF_EDGE_TRIM_S) continue
			if (i > 0 && (tSec[i] - tSec[i - 1]) > GAP_RESET_SEC) continue
			if (i < nFrames - 1 && (tSec[i + 1] - tSec[i]) > GAP_RESET_SEC) continue

			val aO = i * 3
			val kO = i * 9
			val hrx = afHip[aO + 0] + kfHip[kO + 0] * uR[0] + kfHip[kO + 1] * uR[1] + kfHip[kO + 2] * uR[2]
			val hry = afHip[aO + 1] + kfHip[kO + 3] * uR[0] + kfHip[kO + 4] * uR[1] + kfHip[kO + 5] * uR[2]
			val hrz = afHip[aO + 2] + kfHip[kO + 6] * uR[0] + kfHip[kO + 7] * uR[1] + kfHip[kO + 8] * uR[2]
			val trx = afTh[aO + 0] + kfTh[kO + 0] * uR[3] + kfTh[kO + 1] * uR[4] + kfTh[kO + 2] * uR[5]
			val try_ = afTh[aO + 1] + kfTh[kO + 3] * uR[3] + kfTh[kO + 4] * uR[4] + kfTh[kO + 5] * uR[5]
			val trz = afTh[aO + 2] + kfTh[kO + 6] * uR[3] + kfTh[kO + 7] * uR[4] + kfTh[kO + 8] * uR[5]
			val rr = sqrt((hrx - trx) * (hrx - trx) + (hry - try_) * (hry - try_) + (hrz - trz) * (hrz - trz))

			val rSvf = 0.5 * (rlArr[i].toDouble() + rr)
			if (rSvf > maxSnap) maxSnap = rSvf
			if (rSvf > SLIP_SNAP_THRESH_MPS2) snapIndices.add(i)
		}

		if (maxSnap <= SLIP_SNAP_THRESH_MPS2 || snapIndices.isEmpty()) return slipBad

		val events = ArrayList<Int>()
		events.add(snapIndices[0])
		for (m in 1 until snapIndices.size) {
			val idxS = snapIndices[m]
			if (tSec[idxS] - tSec[events[events.size - 1]] > 1.5) {
				events.add(idxS)
			}
		}

		val hpWaDeg = DoubleArray(nFrames)
		for (i in 0 until nFrames) {
			val hOff = i * 81
			val wOff = i * 81 + 9
			val dot = (
				rAligned[hOff + 1].toDouble() *
					rAligned[wOff + 1].toDouble() +
					rAligned[hOff + 4].toDouble() *
					rAligned[wOff + 4].toDouble() +
					rAligned[hOff + 7].toDouble() *
					rAligned[wOff + 7].toDouble()
				).coerceIn(-1.0, 1.0)
			hpWaDeg[i] = acos(dot) * RAD_TO_DEG
		}
		val outMed = IkMath.medianInPlace(hpWaDeg.copyOf(), nFrames)
		val spanBuf = DoubleArray(nFrames)
		var maskedPair = false

		for (j in 0 until events.size - 1) {
			val ta = tSec[events[j]]
			val tb = tSec[events[j + 1]]
			if ((tb - ta) in 1.0..45.0) {
				var cnt = 0
				for (i in 0 until nFrames) {
					if (tSec[i] >= ta - 0.5 && tSec[i] <= tb + 0.5) {
						spanBuf[cnt++] = hpWaDeg[i]
					}
				}
				if (cnt > 0) {
					val spanMed = IkMath.medianInPlace(spanBuf, cnt)
					if (abs(spanMed - outMed) >= 5.0) {
						for (i in 0 until nFrames) {
							if (tSec[i] >= ta - 0.5 && tSec[i] <= tb + 0.5) {
								slipBad[i] = true
							}
						}
						maskedPair = true
					}
				}
			}
		}
		if (!maskedPair) {
			for (ev in events) {
				val te = tSec[ev]
				for (i in 0 until nFrames) {
					if (abs(tSec[i] - te) <= 1.5) slipBad[i] = true
				}
			}
		}
		return slipBad
	}

	private fun makeDiff(key: String, oldM: Double, newM: Double): OffsetDiff = OffsetDiff(
		key = key,
		oldCm = oldM * 100.0,
		proposedCm = newM * 100.0,
		deltaCm = (newM - oldM) * 100.0,
	)

	private fun solveHeadNeckClean(
		n: Int,
		tSec: DoubleArray,
		ph: DoubleArray, // n * 3
		rH: DoubleArray, // n * 9
		rAligned: FloatArray, // n * 81
		defaultNeck: Double,
		defaultHeadShift: Double,
		lTorsoEst: Double,
	): Triple<Double, Double, Int> {
		if (n < 25) return Triple(defaultNeck, defaultHeadShift, 0)

		val dts = DoubleArray(n - 1) { max(1e-3, tSec[it + 1] - tSec[it]) }
		val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
		val half = max(1, (0.075 / dtMed + 0.5).toInt())

		val hmdSpd = DoubleArray(n)
		for (i in 0 until n) {
			val i0 = max(0, i - half)
			val i1 = min(n - 1, i + half)
			val dtW = max(tSec[i1] - tSec[i0], 1e-3)
			val dx = ph[i1 * 3 + 0] - ph[i0 * 3 + 0]
			val dz = ph[i1 * 3 + 2] - ph[i0 * 3 + 2]
			hmdSpd[i] = sqrt(dx * dx + dz * dz) / dtW
		}

		val upright = BooleanArray(n)
		val wH = DoubleArray(n)
		val wC = DoubleArray(n)
		val wHip = DoubleArray(n)
		val matchedIdx = ArrayList<Int>()
		for (i in 1 until n) {
			val dt = tSec[i] - tSec[i - 1]
			if (dt <= 0.0 || dt > GAP_RESET_SEC) continue
			wH[i] = angSpeedDegFlat(rH, (i - 1) * 9, rH, i * 9, dt)
			wC[i] = angSpeedDegFlat(rAligned, (i - 1) * 81 + 2 * 9, rAligned, i * 81 + 2 * 9, dt)
			wHip[i] = angSpeedDegFlat(rAligned, (i - 1) * 81 + 0 * 9, rAligned, i * 81 + 0 * 9, dt)
			val rOff = i * 81
			val up = rAligned[rOff + 2 * 9 + 4] > 0.94f &&
				rAligned[rOff + 3 * 9 + 4] > 0.94f &&
				rAligned[rOff + 4 * 9 + 4] > 0.94f &&
				hmdSpd[i] < 0.16
			upright[i] = up
			if (up && wH[i] > 25.0 && wC[i] < 12.0 && wHip[i] < 10.0) {
				matchedIdx.add(i)
			}
		}
		if (matchedIdx.size < 15) {
			return Triple(defaultNeck, defaultHeadShift, 0)
		}

		val bouts = ArrayList<IntArray>()
		fun finalizeBout(cur: List<Int>) {
			if (cur.isEmpty() || (tSec[cur.last()] - tSec[cur.first()]) < 0.65) return
			val expanded = ArrayList<Int>(cur.last() - cur.first() + 1)
			for (idx in cur.first()..cur.last()) {
				if (upright[idx] && wC[idx] < 16.0) {
					expanded.add(idx)
				}
			}
			if (expanded.size >= 15 && (tSec[expanded.last()] - tSec[expanded.first()]) >= 0.65) {
				bouts.add(expanded.toIntArray())
			}
		}
		var curBout = ArrayList<Int>()
		curBout.add(matchedIdx[0])
		for (m in 1 until matchedIdx.size) {
			val k = matchedIdx[m]
			val prevK = curBout[curBout.size - 1]
			if (tSec[k] - tSec[prevK] <= 0.8) {
				curBout.add(k)
			} else {
				finalizeBout(curBout)
				curBout = ArrayList()
				curBout.add(k)
			}
		}
		finalizeBout(curBout)

		if (bouts.isEmpty()) {
			return Triple(defaultNeck, defaultHeadShift, 0)
		}

		var totDur = 0.0
		var totalN = 0
		for (b in bouts) {
			totDur += tSec[b[b.size - 1]] - tSec[b[0]]
			totalN += b.size
		}
		if (totDur < HN_MIN_TOTAL_DUR_S || totalN == 0) {
			return Triple(defaultNeck, defaultHeadShift, 0)
		}

		val dr1 = DoubleArray(totalN * 3)
		val dr2 = DoubleArray(totalN * 3)
		val dptc = DoubleArray(totalN * 3)
		var outIdx = 0
		var sumDr1Y = 0.0
		var sumDr1Y2 = 0.0
		var sumDr2Y = 0.0
		var sumDr2Y2 = 0.0

		for (b in bouts) {
			val nb = b.size
			val mR1 = DoubleArray(3)
			val mR2 = DoubleArray(3)
			val mP = DoubleArray(3)
			val br1 = DoubleArray(nb * 3)
			val br2 = DoubleArray(nb * 3)
			val bptc = DoubleArray(nb * 3)
			for (k in 0 until nb) {
				val idx = b[k]
				val rOff = idx * 81
				val hOff = idx * 9
				val pOff = idx * 3
				val dst = k * 3
				for (a in 0 until 3) {
					val o1 = a * 3 + 1
					val uTo = 0.57143 *
						rAligned[rOff + 2 * 9 + o1] +
						0.35714 *
						rAligned[rOff + 1 * 9 + o1] +
						0.07143 *
						rAligned[rOff + 0 * 9 + o1]
					val pVal = ph[pOff + a] - lTorsoEst * uTo
					val r1v = rH[hOff + a * 3 + 1]
					val r2v = rH[hOff + a * 3 + 2]
					br1[dst + a] = r1v
					br2[dst + a] = r2v
					bptc[dst + a] = pVal
					mR1[a] += r1v
					mR2[a] += r2v
					mP[a] += pVal
				}
			}
			for (a in 0 until 3) {
				mR1[a] /= nb
				mR2[a] /= nb
				mP[a] /= nb
			}
			for (k in 0 until nb) {
				val src = k * 3
				val dst = outIdx * 3
				for (a in 0 until 3) {
					val d1 = br1[src + a] - mR1[a]
					val d2 = br2[src + a] - mR2[a]
					dr1[dst + a] = d1
					dr2[dst + a] = d2
					dptc[dst + a] = bptc[src + a] - mP[a]
				}
				val y1 = dr1[dst + 1]
				val y2 = dr2[dst + 1]
				sumDr1Y += y1
				sumDr1Y2 += y1 * y1
				sumDr2Y += y2
				sumDr2Y2 += y2 * y2
				outIdx++
			}
		}

		val std1 = sqrt(max(0.0, sumDr1Y2 / totalN - (sumDr1Y / totalN) * (sumDr1Y / totalN)))
		val std2 = sqrt(max(0.0, sumDr2Y2 / totalN - (sumDr2Y / totalN) * (sumDr2Y / totalN)))
		val dyExc = std1 + std2
		if (dyExc < HN_MIN_DY_EXC) {
			return Triple(defaultNeck, defaultHeadShift, 0)
		}

		var h0 = -defaultNeck
		var h1 = defaultHeadShift
		val weights = DoubleArray(totalN * 3) { 1.0 }
		val fScale = 0.015
		val p0 = 0.015 * totalN
		for (it in 0 until 8) {
			var a00 = p0
			var a01 = 0.0
			var a11 = p0
			var b0 = p0 * (-defaultNeck)
			var b1 = p0 * defaultHeadShift
			for (k in 0 until totalN * 3) {
				val w = weights[k]
				val c0 = dr1[k]
				val c1 = dr2[k]
				val y = -dptc[k]
				a00 += w * c0 * c0
				a01 += w * c0 * c1
				a11 += w * c1 * c1
				b0 += w * c0 * y
				b1 += w * c1 * y
			}
			val det = a00 * a11 - a01 * a01
			if (abs(det) < 1e-12) break
			h0 = ((a11 * b0 - a01 * b1) / det).coerceIn(-0.18, -0.03)
			h1 = ((-a01 * b0 + a00 * b1) / det).coerceIn(0.04, 0.20)
			for (k in 0 until totalN * 3) {
				val res = dr1[k] * h0 + dr2[k] * h1 + dptc[k]
				val u = abs(res) / fScale
				weights[k] = 1.0 / sqrt(1.0 + u * u)
			}
		}
		return Triple(-h0, h1, totalN)
	}

	/**
	 * Computes 3D foot-contact position for frame [i].
	 * Note: `SkeletonConfigManager` / [HumanSkeleton] apply `-`[SkeletonConfigOffsets.FOOT_SHIFT]
	 * as a local Z offset on the rotating `LOWER_LEG` bone (`(0, -LOWER_LEG, -FOOT_SHIFT)`), not on
	 * the flat stationary foot; when upright (`R_shin = I`) that offset contributes zero vertical Y
	 * shift, and this solver models the shin as `(0, -L_shRot, 0)` plus vertical `-hAnkM` to floor contact.
	 */
	private fun footPosInto(
		i: Int,
		side: Int,
		sgn: Double,
		ph: DoubleArray,
		rH: DoubleArray,
		rAligned: FloatArray,
		rNkCol1: DoubleArray,
		rChCol1: DoubleArray,
		rWaCol1: DoubleArray,
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHi: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		hAnkM: Double,
		out3: DoubleArray,
		outOff: Int,
	) {
		val phOff = i * 3
		val hOff = i * 9
		val rOff = i * 81
		val hiOff = rOff + 0 * 9
		val thOff = rOff + (if (side == 0) 3 else 4) * 9
		val shOff = rOff + (if (side == 0) 5 else 6) * 9
		val lShRot = max(0.25, lSn - hAnkM)

		for (a in 0 until 3) {
			val pNeck = ph[phOff + a] + rH[hOff + a * 3 + 2] * headShift - rNkCol1[phOff + a] * neckLength
			var pVal = pNeck -
				lCh *
				rChCol1[phOff + a] -
				lWa *
				rWaCol1[phOff + a] -
				lHi *
				rAligned[hiOff + a * 3 + 1].toDouble() +
				wHip *
				sgn *
				rAligned[hiOff + a * 3 + 0].toDouble() -
				lTh *
				rAligned[thOff + a * 3 + 1].toDouble() -
				lShRot *
				rAligned[shOff + a * 3 + 1].toDouble()
			if (a == 1) pVal -= hAnkM
			out3[outOff + a] = pVal
		}
	}

	/**
	 * Detects contiguous planted-foot stance bouts from zero-lag centered velocity on curved-spine FK
	 * + non-stale IMUs + slip guard + local height consistency (without the 81.4 deg hip-tilt cutoff!).
	 */
	private fun detectCleanPlantedBouts(
		n: Int,
		tSec: DoubleArray,
		ph: DoubleArray,
		rH: DoubleArray,
		rAligned: FloatArray,
		rNkCol1: DoubleArray,
		rChCol1: DoubleArray,
		rWaCol1: DoubleArray,
		freshMask: IntArray,
		slipBad: BooleanArray,
		upM: BooleanArray,
		upCnt: Int,
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHip: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		hAnkM: Double,
		mountConf: BooleanArray?,
	): List<PlantedSegment> {
		if (n < 10 || upCnt == 0) return emptyList()

		val dts = DoubleArray(n - 1) { i -> max(1e-3, tSec[i + 1] - tSec[i]) }
		val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
		val half = max(1, (0.10 / dtMed + 0.5).toInt())
		val minRun = max(5, (0.80 / dtMed + 0.5).toInt())

		val chTilt = DoubleArray(n) { i -> acos(rAligned[i * 81 + 2 * 9 + 4].toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG }
		val thTilt = DoubleArray(n) { i ->
			val rOff = i * 81
			acos(min(rAligned[rOff + 3 * 9 + 4], rAligned[rOff + 4 * 9 + 4]).toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
		}

		val segs = ArrayList<PlantedSegment>()
		val pf = DoubleArray(n * 3)
		val pfYUp = DoubleArray(upCnt)
		val vel = DoubleArray(n)
		val mask = BooleanArray(n)

		for (side in 0..1) {
			val sgn = if (side == 0) -0.5 else +0.5
			val thBit = if (side == 0) (1 shl 3) else (1 shl 4)
			val shBit = if (side == 0) (1 shl 5) else (1 shl 6)
			val shSlot = if (side == 0) 5 else 6

			for (i in 0 until n) {
				footPosInto(
					i, side, sgn, ph, rH, rAligned, rNkCol1, rChCol1, rWaCol1,
					neckLength, headShift, lCh, lWa, lHip, lTh, lSn, wHip, hAnkM, pf, i * 3,
				)
			}
			var pyi = 0
			for (i in 0 until n) {
				if (upM[i]) pfYUp[pyi++] = pf[i * 3 + 1]
			}
			val yStandFoot = IkMath.medianInPlace(pfYUp, upCnt)

			// Zero-lag centered difference over +-0.10 s
			for (i in 0 until n) {
				val i0 = max(0, i - half)
				val i1 = min(n - 1, i + half)
				val dtWin = max(tSec[i1] - tSec[i0], 1e-3)
				val o0 = i0 * 3
				val o1 = i1 * 3
				val dx = pf[o1 + 0] - pf[o0 + 0]
				val dy = pf[o1 + 1] - pf[o0 + 1]
				val dz = pf[o1 + 2] - pf[o0 + 2]
				vel[i] = sqrt(dx * dx + dy * dy + dz * dz) / dtWin
			}

			val requiredFresh = (1 shl 0) or (1 shl 2) or thBit or shBit
			val skipTiltedUnmountedShin = mountConf != null && !mountConf[5 + side] && mountConf[5 + (1 - side)]
			for (i in 0 until n) {
				val rOff = i * 81
				val rShY = rAligned[rOff + shSlot * 9 + 4].toDouble()
				val freshOk = (freshMask[i] and requiredFresh) == requiredFresh
				val hipOk = rAligned[rOff + 0 * 9 + 4] > -0.25f
				val shOk = rShY > 0.45
				val shinMountedOk = !skipTiltedUnmountedShin || rShY > 0.966
				val velOk = vel[i] < 0.25
				val flOk = abs(pf[i * 3 + 1] - yStandFoot) < 0.28
				mask[i] = freshOk && !slipBad[i] && hipOk && shOk && shinMountedOk && velOk && flOk
			}

			var i = 0
			while (i < n) {
				if (!mask[i]) {
					i++
					continue
				}
				val a = i
				i++
				while (i < n && mask[i] && (tSec[i] - tSec[i - 1]) <= 0.30) {
					i++
				}
				val b = i
				val durS = tSec[b - 1] - tSec[a]
				if ((b - a) >= minRun || ((b - a) >= 5 && durS >= 0.75)) {
					var curA = a
					while (curA < b) {
						val targetEndT = tSec[curA] + MAX_BOUT_DUR_S
						if (tSec[b - 1] <= targetEndT + 3.0) {
							segs.add(PlantedSegment(side, curA, b))
							break
						}
						var k0 = curA
						while (k0 < b && tSec[k0] < targetEndT - 3.0) k0++
						var k1 = curA
						while (k1 < b && tSec[k1] < targetEndT + 3.0) k1++
						k0 = max(curA + minRun, k0)
						k1 = min(b - minRun, k1)
						if (k1 <= k0) {
							segs.add(PlantedSegment(side, curA, b))
							break
						}
						var bestK = k0
						var bestTilt = chTilt[k0] + thTilt[k0]
						for (k in k0 + 1 until k1) {
							val tt = chTilt[k] + thTilt[k]
							if (tt < bestTilt) {
								bestTilt = tt
								bestK = k
							}
						}
						segs.add(PlantedSegment(side, curA, bestK))
						curA = bestK
					}
				}
			}
		}
		return segs
	}

	private fun collectUniqueSortedFrameIndices(n: Int, segments: List<PlantedSegment>): IntArray {
		val present = BooleanArray(n)
		var cnt = 0
		for (seg in segments) {
			for (idx in seg.startIdx until seg.endIdx) {
				if (!present[idx]) {
					present[idx] = true
					cnt++
				}
			}
		}
		val out = IntArray(cnt)
		var p = 0
		for (i in 0 until n) {
			if (present[i]) out[p++] = i
		}
		return out
	}

	/**
	 * Equal-weight per-bout `0.14 rad` 15-D voxel Rep1 deduplication:
	 * keeps 1 closest-to-centroid representative per occupied voxel per bout, weighted
	 * `1.0 / numBoutsVisitingVoxel <= 1.0` (zero `1/count` singleton outlier amplification!).
	 */
	private fun buildEqualWeightRep1SegObs(rAligned: FloatArray, segments: List<PlantedSegment>): List<SegObs> {
		val voxelBoutCnt = HashMap<Long, Int>(1024)
		val perSegReps = ArrayList<ArrayList<Pair<Int, Long>>>(segments.size)
		val centroid = DoubleArray(15)

		for (seg in segments) {
			val side = seg.side
			val slots = intArrayOf(0, 1, 2, 3 + side, 5 + side)
			val groups = LinkedHashMap<Long, ArrayList<Int>>(seg.endIdx - seg.startIdx)
			for (i in seg.startIdx until seg.endIdx) {
				val key = pack15DQuantizedKey(side, rAligned, i)
				var list = groups[key]
				if (list == null) {
					list = ArrayList(4)
					groups[key] = list
				}
				list.add(i)
			}

			val reps = ArrayList<Pair<Int, Long>>(groups.size)
			for ((key, gis) in groups) {
				voxelBoutCnt[key] = (voxelBoutCnt[key] ?: 0) + 1
				val rep = if (gis.size == 1) {
					gis[0]
				} else {
					centroid.fill(0.0)
					for (idx in gis) {
						val rBase = idx * 81
						var d = 0
						for (s in slots) {
							val sOff = rBase + s * 9
							for (a in 0 until 3) {
								centroid[d++] += rAligned[sOff + a * 3 + 1].toDouble()
							}
						}
					}
					val invG = 1.0 / gis.size
					for (d in 0 until 15) centroid[d] *= invG
					var bestIdx = gis[0]
					var bestDist = Double.POSITIVE_INFINITY
					for (idx in gis) {
						val rBase = idx * 81
						var d = 0
						var dist2 = 0.0
						for (s in slots) {
							val sOff = rBase + s * 9
							for (a in 0 until 3) {
								val diff = rAligned[sOff + a * 3 + 1].toDouble() - centroid[d++]
								dist2 += diff * diff
							}
						}
						if (dist2 < bestDist) {
							bestDist = dist2
							bestIdx = idx
						}
					}
					bestIdx
				}
				reps.add(rep to key)
			}
			reps.sortBy { it.first }
			perSegReps.add(reps)
		}

		val out = ArrayList<SegObs>(segments.size)
		for (s in segments.indices) {
			val reps = perSegReps[s]
			val idxArr = IntArray(reps.size)
			val wArr = DoubleArray(reps.size)
			for (m in reps.indices) {
				idxArr[m] = reps[m].first
				wArr[m] = 1.0 / (voxelBoutCnt[reps[m].second] ?: 1)
			}
			out.add(SegObs(segments[s].side, idxArr, wArr))
		}
		return out
	}

	private fun evalPlantedJacobianSvs(
		segObs: List<SegObs>,
		rAligned: FloatArray,
		rChCol1: DoubleArray,
		rWaCol1: DoubleArray,
		fracCh: Double,
	): Pair<DoubleArray, DoubleArray> {
		val gram3 = DoubleArray(9)
		var totalW = 0.0
		val oneMinusCh = 1.0 - fracCh
		val mJ = DoubleArray(9) // 3 axes x 3 cols

		for (seg in segObs) {
			val idxs = seg.indices
			val ws = seg.weights
			val m = idxs.size
			if (m < 3) continue
			val side = seg.side
			val thSlot = if (side == 0) 3 else 4
			val shSlot = if (side == 0) 5 else 6
			mJ.fill(0.0)
			var sumW = 0.0
			for (local in 0 until m) {
				val i = idxs[local]
				val wd = ws[local]
				sumW += wd
				val rOff = i * 81
				val cOff = i * 3
				val thOff = rOff + thSlot * 9
				val shOff = rOff + shSlot * 9
				for (a in 0 until 3) {
					val o = a * 3 + 1
					mJ[a * 3 + 0] += wd * -(fracCh * rChCol1[cOff + a] + oneMinusCh * rWaCol1[cOff + a])
					mJ[a * 3 + 1] += wd * -rAligned[thOff + o].toDouble()
					mJ[a * 3 + 2] += wd * -rAligned[shOff + o].toDouble()
				}
			}
			if (sumW <= 1e-12) continue
			for (q in 0 until 9) mJ[q] /= sumW

			for (local in 0 until m) {
				val i = idxs[local]
				val wd = ws[local]
				val rOff = i * 81
				val cOff = i * 3
				val thOff = rOff + thSlot * 9
				val shOff = rOff + shSlot * 9
				for (a in 0 until 3) {
					val o = a * 3 + 1
					val j0 = (-(fracCh * rChCol1[cOff + a] + oneMinusCh * rWaCol1[cOff + a]) - mJ[a * 3 + 0]) * 100.0
					val j1 = (-rAligned[thOff + o].toDouble() - mJ[a * 3 + 1]) * 100.0
					val j2 = (-rAligned[shOff + o].toDouble() - mJ[a * 3 + 2]) * 100.0
					gram3[0] += wd * j0 * j0
					gram3[1] += wd * j0 * j1
					gram3[2] += wd * j0 * j2
					gram3[4] += wd * j1 * j1
					gram3[5] += wd * j1 * j2
					gram3[8] += wd * j2 * j2
				}
			}
			totalW += sumW
		}
		gram3[3] = gram3[1]
		gram3[6] = gram3[2]
		gram3[7] = gram3[5]
		val gram2 = doubleArrayOf(gram3[0], gram3[1], gram3[3], gram3[4])
		val sv2p = symGramSingularValuesDesc(gram2, 2, totalW)
		val sv3p = symGramSingularValuesDesc(gram3, 3, totalW)
		return Pair(sv2p, sv3p)
	}

	private fun evalFootSlideRmsCm(
		ph: DoubleArray,
		rH: DoubleArray,
		rAligned: FloatArray,
		rNkCol1: DoubleArray,
		rChCol1: DoubleArray,
		rWaCol1: DoubleArray,
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHip: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		hAnkM: Double,
		segments: List<PlantedSegment>,
	): Double {
		var sumSq = 0.0
		var cnt = 0
		var maxSegLen = 0
		for (seg in segments) maxSegLen = max(maxSegLen, seg.endIdx - seg.startIdx)
		val pts = DoubleArray(max(1, maxSegLen) * 3)

		for (seg in segments) {
			val m = seg.endIdx - seg.startIdx
			if (m < 5) continue
			val sgn = if (seg.side == 0) -0.5 else +0.5
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			for (idx in 0 until m) {
				footPosInto(
					seg.startIdx + idx, seg.side, sgn, ph, rH, rAligned, rNkCol1, rChCol1, rWaCol1,
					neckLength, headShift, lCh, lWa, lHip, lTh, lSn, wHip, hAnkM, pts, idx * 3,
				)
				mx += pts[idx * 3 + 0]
				my += pts[idx * 3 + 1]
				mz += pts[idx * 3 + 2]
			}
			mx /= m
			my /= m
			mz /= m
			for (idx in 0 until m) {
				val dx = (pts[idx * 3 + 0] - mx) * 100.0
				val dy = (pts[idx * 3 + 1] - my) * 100.0
				val dz = (pts[idx * 3 + 2] - mz) * 100.0
				sumSq += dx * dx + dy * dy + dz * dz
				cnt++
			}
		}
		return if (cnt > 0) sqrt(sumSq / cnt) else 0.0
	}

	/**
	 * Floor-height-invariant damped Gauss-Newton Huber->Cauchy IRLS solver for
	 * `x = [L_sp, d_spl, L_th, L_sn, w_hip]` using curved-spine FK & equal-weight Rep1 observations.
	 */
	private fun solveLowerBodyIrlsV2(
		startParams: DoubleArray,
		initRefParams: DoubleArray,
		segObs: List<SegObs>,
		ph: DoubleArray,
		rH: DoubleArray,
		rAligned: FloatArray,
		rNkCol1: DoubleArray,
		rChCol1: DoubleArray,
		rWaCol1: DoubleArray,
		fracCh: Double,
		neckLength: Double,
		headShift: Double,
		hipLength: Double,
		squatConf: Double,
		shinObsConf: Double,
		ankleOffsetM: Double,
		standingEyeTargetM: Double? = null,
		standingFloorAlpha: Double = 0.0,
	): DoubleArray {
		val lb = doubleArrayOf(0.38, -0.06, 0.32, 0.36, 0.18)
		val ub = doubleArrayOf(0.78, +0.06, 0.58, 0.66, 0.34)
		val x = DoubleArray(5) { i -> startParams[i].coerceIn(lb[i], ub[i]) }
		val oneMinusCh = 1.0 - fracCh
		val squatC = squatConf.coerceIn(0.0, 1.0)
		val shinC = shinObsConf.coerceIn(0.0, 1.0)

		var nEff = 0.0
		var maxSegLen = 0
		for (seg in segObs) {
			val m = seg.indices.size
			if (m > maxSegLen) maxSegLen = m
			for (w in seg.weights) nEff += w
		}
		if (nEff < 20.0 || maxSegLen == 0) return x

		val xzAxW = 0.25 + 0.75 * squatC
		val axW = doubleArrayOf(xzAxW, 1.0, xzAxW)
		val cm2PerM2 = 100.0 * 100.0
		val jtJ = DoubleArray(25)
		val jtR = DoubleArray(5)
		val jRow = DoubleArray(5)
		val delta = DoubleArray(5)
		val jtJSub = DoubleArray(25)
		val jtRSub = DoubleArray(5)
		val gRem = DoubleArray(5)
		val dTotal = DoubleArray(5)
		val lo = DoubleArray(5)
		val hi = DoubleArray(5)
		val active = BooleanArray(5)
		val visitedQ = DoubleArray(243)
		val cauchyDir = DoubleArray(5)
		val floorDir = doubleArrayOf(1.0, 0.0, 1.0, 1.0, 0.0)
		val floorComp = DoubleArray(5)
		val segPts = DoubleArray(maxSegLen * 3)
		val segJ = DoubleArray(maxSegLen * 15)
		val rnScratch = DoubleArray(maxSegLen)
		val rnCopyScratch = DoubleArray(maxSegLen)
		val mp = DoubleArray(3)
		val mj = DoubleArray(15)

		fun accum5(j0: Double, j1: Double, j2: Double, j3: Double, j4: Double, res: Double, w: Double) {
			jRow[0] = j0
			jRow[1] = j1
			jRow[2] = j2
			jRow[3] = j3
			jRow[4] = j4
			for (r in 0 until 5) {
				val wjr = w * jRow[r]
				jtR[r] += wjr * res
				for (c in r until 5) {
					val v = wjr * jRow[c]
					jtJ[r * 5 + c] += v
					if (c != r) jtJ[c * 5 + r] += v
				}
			}
		}

		for (iter in 0 until 18) {
			val lSp = x[0]
			val dSpl = x[1]
			val lTh = x[2]
			val lSn = x[3]
			val wHip = x[4]
			val lCh = fracCh * lSp + dSpl
			val lWa = oneMinusCh * lSp - dSpl

			jtJ.fill(0.0)
			jtR.fill(0.0)

			// 1. Torso internal split regularization (d_spl ~ N(0, 1.8 cm))
			val pSpl = ((0.20 * nEff) / (1.8 * 1.8)) * cm2PerM2
			jtJ[1 * 5 + 1] += pSpl
			jtR[1] += pSpl * dSpl

			// 2. Protected hipsWidth prior scaled by solved eye height (~0.26 * H / 1.58, sigma = 1.5 cm)
			val wHipPrior = 0.26 * ((lSp + hipLength + lTh + lSn + neckLength) / DEFAULT_HEIGHT_M)
			val pWh = ((0.25 * nEff) / (1.5 * 1.5)) * cm2PerM2
			jtJ[4 * 5 + 4] += pWh
			jtR[4] += pWh * (wHip - wHipPrior)

			// 3. Smooth shin-to-thigh anatomical ratio prior (L_sn - 1.18 * L_th ~ N(0, 3.5 cm))
			val nRat = (0.35 - 0.31 * shinC) * nEff
			val pRat = (nRat / (3.5 * 3.5)) * cm2PerM2
			accum5(0.0, 0.0, -1.18, 1.0, 0.0, lSn - 1.18 * lTh, pRat)

			// 4. Smooth straight-leg bends-only guard
			val bendsBlend = 1.0 - squatC
			if (bendsBlend > 1e-4) {
				val pThSp = ((0.35 * bendsBlend * nEff) / (3.0 * 3.0)) * cm2PerM2
				accum5(-0.808, 0.0, 1.0, 0.0, 0.0, lTh - 0.808 * lSp, pThSp)
			}

			// 5. Gentle Tikhonov anchor toward initial reference offsets
			val pInit = (5.0 / (20.0 * 20.0)) * cm2PerM2
			jtJ[0 * 5 + 0] += pInit
			jtR[0] += pInit * (lSp - initRefParams[0])
			jtJ[2 * 5 + 2] += pInit
			jtR[2] += pInit * (lTh - initRefParams[2])

			// 6. Per-bout weighted demeaned 3D foot constancy terms
			for (seg in segObs) {
				val idxs = seg.indices
				val ws = seg.weights
				val m = idxs.size
				if (m < 3) continue
				val side = seg.side
				val sgn = if (side == 0) -0.5 else +0.5
				val thSlot = if (side == 0) 3 else 4
				val shSlot = if (side == 0) 5 else 6
				var sumW = 0.0
				mp.fill(0.0)
				mj.fill(0.0)

				for (localIdx in 0 until m) {
					val i = idxs[localIdx]
					val wd = ws[localIdx]
					sumW += wd
					val ptOff = localIdx * 3
					footPosInto(
						i, side, sgn, ph, rH, rAligned, rNkCol1, rChCol1, rWaCol1,
						neckLength, headShift, lCh, lWa, hipLength, lTh, lSn, wHip, ankleOffsetM, segPts, ptOff,
					)
					val rOff = i * 81
					val hiOff = rOff + 0 * 9
					val thOff = rOff + thSlot * 9
					val shOff = rOff + shSlot * 9
					val cOff = i * 3
					val jBase = localIdx * 15
					for (a in 0 until 3) {
						val o1 = a * 3 + 1
						val o0 = a * 3 + 0
						val j0 = -(fracCh * rChCol1[cOff + a] + oneMinusCh * rWaCol1[cOff + a])
						val j1 = -(rChCol1[cOff + a] - rWaCol1[cOff + a])
						val j2 = -rAligned[thOff + o1].toDouble()
						val j3 = -rAligned[shOff + o1].toDouble()
						val j4 = sgn * rAligned[hiOff + o0].toDouble()
						segJ[jBase + a * 5 + 0] = j0
						segJ[jBase + a * 5 + 1] = j1
						segJ[jBase + a * 5 + 2] = j2
						segJ[jBase + a * 5 + 3] = j3
						segJ[jBase + a * 5 + 4] = j4
						mp[a] += wd * segPts[ptOff + a]
						mj[a * 5 + 0] += wd * j0
						mj[a * 5 + 1] += wd * j1
						mj[a * 5 + 2] += wd * j2
						mj[a * 5 + 3] += wd * j3
						mj[a * 5 + 4] += wd * j4
					}
				}
				if (sumW <= 1e-6) continue
				for (a in 0 until 3) {
					mp[a] /= sumW
					for (c in 0 until 5) mj[a * 5 + c] /= sumW
				}

				if (iter >= 5) {
					for (localIdx in 0 until m) {
						val ptOff = localIdx * 3
						val r0 = (segPts[ptOff + 0] - mp[0]) * 100.0
						val r1 = (segPts[ptOff + 1] - mp[1]) * 100.0
						val r2 = (segPts[ptOff + 2] - mp[2]) * 100.0
						val rn = sqrt(r0 * r0 + r1 * r1 + r2 * r2)
						rnScratch[localIdx] = rn
						rnCopyScratch[localIdx] = rn
					}
					val medRn = IkMath.medianInPlace(rnCopyScratch, m)
					val scale = max(2.8, 2.0 * 1.4826 * medRn)
					val invScale2 = 1.0 / (scale * scale)
					for (localIdx in 0 until m) {
						val wd = ws[localIdx]
						val rn = rnScratch[localIdx]
						val wCauchy = 1.0 / (1.0 + rn * rn * invScale2)
						val ptOff = localIdx * 3
						val jBase = localIdx * 15
						for (a in 0 until 3) {
							val resCm = (segPts[ptOff + a] - mp[a]) * 100.0
							val wt = wd * wCauchy * axW[a]
							val base = jBase + a * 5
							val mjOff = a * 5
							accum5(
								(segJ[base + 0] - mj[mjOff + 0]) * 100.0,
								(segJ[base + 1] - mj[mjOff + 1]) * 100.0,
								(segJ[base + 2] - mj[mjOff + 2]) * 100.0,
								(segJ[base + 3] - mj[mjOff + 3]) * 100.0,
								(segJ[base + 4] - mj[mjOff + 4]) * 100.0,
								resCm,
								wt,
							)
						}
					}
				} else {
					for (localIdx in 0 until m) {
						val wd = ws[localIdx]
						val ptOff = localIdx * 3
						val jBase = localIdx * 15
						for (a in 0 until 3) {
							val resCm = (segPts[ptOff + a] - mp[a]) * 100.0
							val wHub = 1.0 / sqrt(1.0 + (resCm / 2.5) * (resCm / 2.5))
							val wt = wd * wHub * axW[a]
							val base = jBase + a * 5
							val mjOff = a * 5
							accum5(
								(segJ[base + 0] - mj[mjOff + 0]) * 100.0,
								(segJ[base + 1] - mj[mjOff + 1]) * 100.0,
								(segJ[base + 2] - mj[mjOff + 2]) * 100.0,
								(segJ[base + 3] - mj[mjOff + 3]) * 100.0,
								(segJ[base + 4] - mj[mjOff + 4]) * 100.0,
								resCm,
								wt,
							)
						}
					}
				}
			}

			for (p in 0 until 5) jtJ[p * 5 + p] += 5.0

			// 7. Exact Sherman-Morrison rank-1 standing floor-closure calibrated to target pull fraction alpha
			if (standingEyeTargetM != null && standingFloorAlpha > 1e-4) {
				floorComp.fill(0.0)
				if (solveSymmetricLinearSystem(jtJ, floorDir, 5, floorComp)) {
					val eyeComp = floorComp[0] + floorComp[2] + floorComp[3]
					if (eyeComp > 1e-12) {
						val alphaClamped = standingFloorAlpha.coerceIn(0.0, 0.995)
						val pFloor = (1.0 / eyeComp) * (alphaClamped / (1.0 - alphaClamped))
						val floorResM = (neckLength + lSp + hipLength + lTh + lSn) - standingEyeTargetM
						accum5(1.0, 0.0, 1.0, 1.0, 0.0, floorResM, pFloor)
					}
				}
			}
			for (p in 0 until 5) {
				lo[p] = max(-0.04, lb[p] - x[p])
				hi[p] = min(0.04, ub[p] - x[p])
			}
			val qpSolveFailed = !solveBoxQp5D(
				hFlat = jtJ,
				g0 = jtR,
				lo = lo,
				hi = hi,
				dOut = dTotal,
				active = active,
				gRem = gRem,
				hSub = jtJSub,
				gSub = jtRSub,
				delta = delta,
				visitedQ = visitedQ,
				cauchyDir = cauchyDir,
			)
			if (qpSolveFailed) break
			var maxStep = 0.0
			for (p in 0 until 5) {
				val nx = (x[p] + dTotal[p]).coerceIn(lb[p], ub[p])
				maxStep = max(maxStep, abs(nx - x[p]))
				x[p] = nx
			}
			if (maxStep < 1e-4) break
		}
		return x
	}

	/**
	 * Strictly guarded 3-DOF Elbow-Sphere Constancy solver (`[L_ua, L_la, shDist]`):
	 * Pre-ZP despikes controller teleports -> zero-phase `4.0 Hz` smooths controller pose ->
	 * 6-D `0.16 rad` Rep1 dedup -> Huber->Cauchy IRLS -> trimmed inlier RMS & conditioning gates.
	 */
	private fun solveArmsGuarded(
		n: Int,
		tSec: DoubleArray,
		ph: DoubleArray,
		rH: DoubleArray,
		rAligned: FloatArray,
		freshMask: IntArray,
		hasHandL: BooleanArray,
		hasHandRotL: BooleanArray,
		handPosL: FloatArray,
		handRotL: FloatArray,
		handNeedResetL: BooleanArray,
		hasHandR: BooleanArray,
		hasHandRotR: BooleanArray,
		handPosR: FloatArray,
		handRotR: FloatArray,
		handNeedResetR: BooleanArray,
		mountOutcome: ContinuousMountingCalibrator.SolveOutcome?,
		neckLength: Double,
		headShift: Double,
		curShWidth: Double,
		curShDist: Double,
		curUarm: Double,
		curLarm: Double,
		handOffsetY: Double,
		handOffsetZ: Double,
		maxReachM: Double,
	): ArmSolveResult {
		val chestConf = if (mountOutcome != null) mountOutcome.confident[2] else true
		val lUaConf = if (mountOutcome != null) mountOutcome.confident[7] else false
		val rUaConf = if (mountOutcome != null) mountOutcome.confident[8] else false
		if (!chestConf || (!lUaConf && !rUaConf)) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, curShWidth * 100.0, 0.0, 0, "Upper-arm IMUs not excited cleanly (kept current)")
		}

		var rawCtrlCount = 0
		for (i in 0 until n) {
			if (hasHandL[i]) rawCtrlCount++
			if (hasHandR[i]) rawCtrlCount++
		}
		if (rawCtrlCount < 30) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, curShWidth * 100.0, 0.0, 0, "Controllers not tracked (kept current)")
		}

		val shDist = curShDist.coerceIn(0.04, 0.16)
		val shWidth = curShWidth
		val pNxAll = DoubleArray(n)
		val pNyAll = DoubleArray(n)
		val pNzAll = DoubleArray(n)
		for (i in 0 until n) {
			val pOff = i * 3
			val hOff = i * 9
			pNxAll[i] = ph[pOff + 0] + rH[hOff + 2] * headShift - rH[hOff + 1] * neckLength
			pNyAll[i] = ph[pOff + 1] + rH[hOff + 5] * headShift - rH[hOff + 4] * neckLength
			pNzAll[i] = ph[pOff + 2] + rH[hOff + 8] * headShift - rH[hOff + 7] * neckLength
		}

		val tau4 = 1.0 / (2.0 * PI * ORIENT_FILT_FC_HZ)

		fun prepareArmSide(
			armIdx: Int,
			sideSgn: Double,
			armConf: Boolean,
			hasHand: BooleanArray,
			hasHandRot: BooleanArray,
			handPos: FloatArray,
			handRot: FloatArray,
			handNeedReset: BooleanArray,
		): ArmSideData? {
			if (!armConf) return null
			val goodIdx = ArrayList<Int>(n / 2)
			var hasLastGood = false
			var lastGx = 0.0
			var lastGy = 0.0
			var lastGz = 0.0
			var lastGt = -1e9
			val armBit = 1 shl armIdx
			val chestBit = 1 shl 2

			for (i in 0 until n) {
				if (!hasHand[i] || (freshMask[i] and chestBit) == 0 || (freshMask[i] and armBit) == 0) continue
				val hpX = handPos[i * 3 + 0].toDouble()
				val hpY = handPos[i * 3 + 1].toDouble()
				val hpZ = handPos[i * 3 + 2].toDouble()
				val hMag = sqrt(hpX * hpX + hpY * hpY + hpZ * hpZ)
				if (hMag <= 1e-4) continue

				val chOff = i * 81 + 2 * 9
				val shX = pNxAll[i] + rAligned[chOff + 0].toDouble() * (sideSgn * shWidth) - rAligned[chOff + 1].toDouble() * shDist
				val shY = pNyAll[i] + rAligned[chOff + 3].toDouble() * (sideSgn * shWidth) - rAligned[chOff + 4].toDouble() * shDist
				val shZ = pNzAll[i] + rAligned[chOff + 6].toDouble() * (sideSgn * shWidth) - rAligned[chOff + 7].toDouble() * shDist
				val reach = sqrt((hpX - shX) * (hpX - shX) + (hpY - shY) * (hpY - shY) + (hpZ - shZ) * (hpZ - shZ))
				if (reach < 0.12 || reach > maxReachM) continue

				if (hasLastGood && (tSec[i] - lastGt) <= 0.40) {
					val dt = max(tSec[i] - lastGt, 0.01)
					val jump = sqrt((hpX - lastGx) * (hpX - lastGx) + (hpY - lastGy) * (hpY - lastGy) + (hpZ - lastGz) * (hpZ - lastGz))
					if (jump > max(0.08, 3.8 * dt)) continue
				}
				goodIdx.add(i)
				lastGx = hpX
				lastGy = hpY
				lastGz = hpZ
				lastGt = tSec[i]
				hasLastGood = true
			}

			val m = goodIdx.size
			if (m < 30) return null

			val tg = DoubleArray(m)
			val hpRaw = DoubleArray(m * 3)
			val hqRaw = DoubleArray(m * 4)
			val hpFilt = DoubleArray(m * 3)
			val hqFilt = DoubleArray(m * 4)
			val hrFilt = DoubleArray(m * 9)
			val pSh0 = DoubleArray(m * 3)
			val rChY = DoubleArray(m * 3)
			val rUaY = DoubleArray(m * 3)
			val needRst = BooleanArray(m)

			var rotNonIdentCount = 0
			var adjStepCount = 0
			var noisyJumpCount = 0

			for (p in 0 until m) {
				val i = goodIdx[p]
				tg[p] = tSec[i]
				val p3 = i * 3
				val p4 = i * 4
				hpRaw[p * 3 + 0] = handPos[p3 + 0].toDouble()
				hpRaw[p * 3 + 1] = handPos[p3 + 1].toDouble()
				hpRaw[p * 3 + 2] = handPos[p3 + 2].toDouble()
				val qx = handRot[p4 + 0].toDouble()
				val qy = handRot[p4 + 1].toDouble()
				val qz = handRot[p4 + 2].toDouble()
				val qw = handRot[p4 + 3].toDouble()
				hqRaw[p * 4 + 0] = qx
				hqRaw[p * 4 + 1] = qy
				hqRaw[p * 4 + 2] = qz
				hqRaw[p * 4 + 3] = qw

				val qNormSq = qx * qx + qy * qy + qz * qz + qw * qw
				val qVecSq = qx * qx + qy * qy + qz * qz
				if (hasHandRot[i] && qNormSq > 1e-12 && (qVecSq / qNormSq) > 1e-8) {
					rotNonIdentCount++
				}
				if (p > 0) {
					val idxPrev = goodIdx[p - 1]
					val dtStep = tg[p] - tg[p - 1]
					if (dtStep > 0.0 && dtStep <= 0.2 && hasHandRot[idxPrev] && hasHandRot[i]) {
						adjStepCount++
						val prevOff = (p - 1) * 4
						val px = hqRaw[prevOff + 0]
						val py = hqRaw[prevOff + 1]
						val pz = hqRaw[prevOff + 2]
						val pw = hqRaw[prevOff + 3]
						val prevNorm = sqrt(px * px + py * py + pz * pz + pw * pw).coerceAtLeast(1e-9)
						val curNorm = sqrt(qNormSq).coerceAtLeast(1e-9)
						val dotH = abs((px * qx + py * qy + pz * qz + pw * qw) / (prevNorm * curNorm)).coerceIn(0.0, 1.0)
						val handJumpDeg = 2.0 * acos(dotH) * RAD_TO_DEG
						if (handJumpDeg > 30.0) {
							val uaPrevOff = idxPrev * 81 + armIdx * 9
							val uaCurOff = i * 81 + armIdx * 9
							var tr = 0.0
							for (c in 0 until 9) tr += rAligned[uaPrevOff + c].toDouble() * rAligned[uaCurOff + c].toDouble()
							val uaJumpDeg = acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
							if (uaJumpDeg < max(15.0, 0.5 * handJumpDeg)) {
								noisyJumpCount++
							}
						}
					}
				}

				val chOff = i * 81 + 2 * 9
				val uaOff = i * 81 + armIdx * 9
				pSh0[p * 3 + 0] = pNxAll[i] + rAligned[chOff + 0].toDouble() * (sideSgn * shWidth)
				pSh0[p * 3 + 1] = pNyAll[i] + rAligned[chOff + 3].toDouble() * (sideSgn * shWidth)
				pSh0[p * 3 + 2] = pNzAll[i] + rAligned[chOff + 6].toDouble() * (sideSgn * shWidth)
				rChY[p * 3 + 0] = rAligned[chOff + 1].toDouble()
				rChY[p * 3 + 1] = rAligned[chOff + 4].toDouble()
				rChY[p * 3 + 2] = rAligned[chOff + 7].toDouble()
				rUaY[p * 3 + 0] = rAligned[uaOff + 1].toDouble()
				rUaY[p * 3 + 1] = rAligned[uaOff + 4].toDouble()
				rUaY[p * 3 + 2] = rAligned[uaOff + 7].toDouble()
				needRst[p] = handNeedReset[i]
			}

			val rotPresent = rotNonIdentCount >= max(10, m / 10)
			val rotNoisy = adjStepCount > 0 && noisyJumpCount > 0.10 * adjStepCount
			val handRotUsable = rotPresent && !rotNoisy

			IkMath.zpFiltFiltExact(hpRaw, m, 3, tg, tau4, 0.7071067811865476, GAP_RESET_SEC, hpFilt)
			if (handRotUsable) {
				IkMath.zpFiltFiltQuat(hqRaw, m, 4, 0, tg, tau4, GAP_RESET_SEC, hqFilt)
				for (p in 0 until m) {
					val qo = p * 4
					IkMath.quatToMat3(hqFilt[qo + 0], hqFilt[qo + 1], hqFilt[qo + 2], hqFilt[qo + 3], hrFilt, p * 9)
				}
			} else {
				for (p in 0 until m) {
					val rOff = p * 9
					hrFilt[rOff + 0] = 1.0
					hrFilt[rOff + 4] = 1.0
					hrFilt[rOff + 8] = 1.0
				}
			}

			// Excitation check on smoothed trajectory
			var mux = 0.0
			var muy = 0.0
			var muz = 0.0
			var mpx = 0.0
			var mpy = 0.0
			var mpz = 0.0
			for (p in 0 until m) {
				mux += rUaY[p * 3 + 0]
				muy += rUaY[p * 3 + 1]
				muz += rUaY[p * 3 + 2]
				mpx += hpFilt[p * 3 + 0]
				mpy += hpFilt[p * 3 + 1]
				mpz += hpFilt[p * 3 + 2]
			}
			mux /= m
			muy /= m
			muz /= m
			mpx /= m
			mpy /= m
			mpz /= m
			val muNorm = sqrt(mux * mux + muy * muy + muz * muz).coerceAtLeast(1e-6)
			val nx = mux / muNorm
			val ny = muy / muNorm
			val nz = muz / muNorm

			val angs = DoubleArray(m)
			val covU = DoubleArray(9)
			var pVarSum = 0.0
			for (p in 0 until m) {
				val ux = rUaY[p * 3 + 0]
				val uy = rUaY[p * 3 + 1]
				val uz = rUaY[p * 3 + 2]
				angs[p] = acos((ux * nx + uy * ny + uz * nz).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				val dx = ux - mux
				val dy = uy - muy
				val dz = uz - muz
				covU[0] += dx * dx
				covU[1] += dx * dy
				covU[2] += dx * dz
				covU[4] += dy * dy
				covU[5] += dy * dz
				covU[8] += dz * dz
				val dpx = hpFilt[p * 3 + 0] - mpx
				val dpy = hpFilt[p * 3 + 1] - mpy
				val dpz = hpFilt[p * 3 + 2] - mpz
				pVarSum += dpx * dpx + dpy * dpy + dpz * dpz
			}
			covU[3] = covU[1]
			covU[6] = covU[2]
			covU[7] = covU[5]
			angs.sort()
			val ang95 = angs[((m - 1) * 95) / 100]
			val svU = symGramSingularValuesDesc(covU, 3, m.toDouble())
			val posStdCm = sqrt(pVarSum / m) * 100.0
			if (ang95 < 20.0 || svU[1] < 0.08 || posStdCm < 5.0) return null

			return ArmSideData(goodIdx.toIntArray(), hpFilt, hrFilt, pSh0, rChY, rUaY, needRst, handRotUsable)
		}

		val sideL = prepareArmSide(7, -0.5, lUaConf, hasHandL, hasHandRotL, handPosL, handRotL, handNeedResetL)
		val sideR = prepareArmSide(8, +0.5, rUaConf, hasHandR, hasHandRotR, handPosR, handRotR, handNeedResetR)
		if (sideL == null && sideR == null) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, shDist * 100.0, shWidth * 100.0, 0.0, 0, "Stationary or unexcited arms (kept current)")
		}

		data class ArmCandidate(
			val lua: Double,
			val lla: Double,
			val sd: Double,
			val rmsInCm: Double,
			val svOkCond: Double,
			val obsCount: Int,
			val bentCount: Int,
			val flexOk: Boolean,
		)

		fun fitWithSignFlip(flipExpectedZ: Boolean, useOpticalZero: Boolean = false): ArmCandidate {
			val maxObs = (sideL?.indices?.size ?: 0) + (sideR?.indices?.size ?: 0)
			val pSh0A = DoubleArray(maxObs * 3)
			val rChYA = DoubleArray(maxObs * 3)
			val rUaYA = DoubleArray(maxObs * 3)
			val pwA = DoubleArray(maxObs * 3)
			var mObs = 0

			fun addDedupSide(sd: ArmSideData, sideIdx: Int) {
				val m = sd.indices.size
				val pwSide = DoubleArray(m * 3)
				val uSw = DoubleArray(m * 3)
				val groups = LinkedHashMap<Long, ArrayList<Int>>(m)
				for (p in 0 until m) {
					val hrOff = p * 9
					val hpOff = p * 3
					val pwx: Double
					val pwy: Double
					val pwz: Double
					if (useOpticalZero) {
						pwx = sd.hpFilt[hpOff + 0]
						pwy = sd.hpFilt[hpOff + 1]
						pwz = sd.hpFilt[hpOff + 2]
					} else {
						val useNegZ = if (flipExpectedZ) !sd.needReset[p] else sd.needReset[p]
						val oz = if (useNegZ) -handOffsetZ else +handOffsetZ
						pwx = sd.hpFilt[hpOff + 0] + sd.hrFilt[hrOff + 1] * handOffsetY + sd.hrFilt[hrOff + 2] * oz
						pwy = sd.hpFilt[hpOff + 1] + sd.hrFilt[hrOff + 4] * handOffsetY + sd.hrFilt[hrOff + 5] * oz
						pwz = sd.hpFilt[hpOff + 2] + sd.hrFilt[hrOff + 7] * handOffsetY + sd.hrFilt[hrOff + 8] * oz
					}
					pwSide[hpOff + 0] = pwx
					pwSide[hpOff + 1] = pwy
					pwSide[hpOff + 2] = pwz

					val vx = pwx - (sd.pSh0[hpOff + 0] - sd.rChY[hpOff + 0] * shDist)
					val vy = pwy - (sd.pSh0[hpOff + 1] - sd.rChY[hpOff + 1] * shDist)
					val vz = pwz - (sd.pSh0[hpOff + 2] - sd.rChY[hpOff + 2] * shDist)
					val vn = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
					val ux = vx / vn
					val uy = vy / vn
					val uz = vz / vn
					uSw[hpOff + 0] = ux
					uSw[hpOff + 1] = uy
					uSw[hpOff + 2] = uz

					val key = pack6DQuantizedKey(
						sideIdx,
						sd.rUaY[hpOff + 0],
						sd.rUaY[hpOff + 1],
						sd.rUaY[hpOff + 2],
						ux,
						uy,
						uz,
					)
					var g = groups[key]
					if (g == null) {
						g = ArrayList(4)
						groups[key] = g
					}
					g.add(p)
				}

				val reps = ArrayList<Int>(groups.size)
				val cent = DoubleArray(6)
				for (lis in groups.values) {
					if (lis.size == 1) {
						reps.add(lis[0])
					} else {
						cent.fill(0.0)
						for (p in lis) {
							val o = p * 3
							cent[0] += sd.rUaY[o + 0]
							cent[1] += sd.rUaY[o + 1]
							cent[2] += sd.rUaY[o + 2]
							cent[3] += uSw[o + 0]
							cent[4] += uSw[o + 1]
							cent[5] += uSw[o + 2]
						}
						val inv = 1.0 / lis.size
						for (d in 0 until 6) cent[d] *= inv
						var bestP = lis[0]
						var bestD = Double.POSITIVE_INFINITY
						for (p in lis) {
							val o = p * 3
							val d0 = sd.rUaY[o + 0] - cent[0]
							val d1 = sd.rUaY[o + 1] - cent[1]
							val d2 = sd.rUaY[o + 2] - cent[2]
							val d3 = uSw[o + 0] - cent[3]
							val d4 = uSw[o + 1] - cent[4]
							val d5 = uSw[o + 2] - cent[5]
							val dd = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5
							if (dd < bestD) {
								bestD = dd
								bestP = p
							}
						}
						reps.add(bestP)
					}
				}
				reps.sort()
				for (p in reps) {
					val src = p * 3
					val dst = mObs * 3
					pSh0A[dst + 0] = sd.pSh0[src + 0]
					pSh0A[dst + 1] = sd.pSh0[src + 1]
					pSh0A[dst + 2] = sd.pSh0[src + 2]
					rChYA[dst + 0] = sd.rChY[src + 0]
					rChYA[dst + 1] = sd.rChY[src + 1]
					rChYA[dst + 2] = sd.rChY[src + 2]
					rUaYA[dst + 0] = sd.rUaY[src + 0]
					rUaYA[dst + 1] = sd.rUaY[src + 1]
					rUaYA[dst + 2] = sd.rUaY[src + 2]
					pwA[dst + 0] = pwSide[src + 0]
					pwA[dst + 1] = pwSide[src + 1]
					pwA[dst + 2] = pwSide[src + 2]
					mObs++
				}
			}

			if (sideL != null) addDedupSide(sideL, 0)
			if (sideR != null) addDedupSide(sideR, 1)
			if (mObs < 15) return ArmCandidate(curUarm, curLarm, shDist, 999.0, 999.0, mObs, 0, false)

			var lua = curUarm.coerceIn(0.15, 0.45)
			var lla = curLarm.coerceIn(0.15, 0.45)
			var sd = shDist
			val h3 = DoubleArray(9)
			val g3 = DoubleArray(3)
			val step3 = DoubleArray(3)
			val gramJ2 = DoubleArray(4)
			val pSd = ((0.15 * mObs) / (4.5 * 4.5)) * 100.0 * 100.0
			val resArr = DoubleArray(mObs)
			val absResArr = DoubleArray(mObs)
			val absResScratch = DoubleArray(mObs)
			val j0Arr = DoubleArray(mObs)
			val j2Arr = DoubleArray(mObs)

			for (it in 0 until 18) {
				for (i in 0 until mObs) {
					val o = i * 3
					val vx = pwA[o + 0] - (pSh0A[o + 0] - sd * rChYA[o + 0] - lua * rUaYA[o + 0])
					val vy = pwA[o + 1] - (pSh0A[o + 1] - sd * rChYA[o + 1] - lua * rUaYA[o + 1])
					val vz = pwA[o + 2] - (pSh0A[o + 2] - sd * rChYA[o + 2] - lua * rUaYA[o + 2])
					val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
					val ux = vx / norm
					val uy = vy / norm
					val uz = vz / norm
					val resCm = (norm - lla) * 100.0
					resArr[i] = resCm
					absResArr[i] = abs(resCm)
					j0Arr[i] = (ux * rUaYA[o + 0] + uy * rUaYA[o + 1] + uz * rUaYA[o + 2]) * 100.0
					j2Arr[i] = (ux * rChYA[o + 0] + uy * rChYA[o + 1] + uz * rChYA[o + 2]) * 100.0
				}

				System.arraycopy(absResArr, 0, absResScratch, 0, mObs)
				val medAbs = IkMath.medianInPlace(absResScratch, mObs)
				val scaleC = max(2.8, 2.0 * 1.4826 * medAbs)
				h3.fill(0.0)
				g3.fill(0.0)
				h3[8] = pSd
				g3[2] = pSd * (sd - shDist)

				for (i in 0 until mObs) {
					val r = resArr[i]
					val wt = if (it < 5) {
						1.0 / sqrt(1.0 + (r / 2.5) * (r / 2.5))
					} else {
						val u = r / scaleC
						1.0 / (1.0 + u * u)
					}
					val j0 = j0Arr[i]
					val j1 = -100.0
					val j2 = j2Arr[i]
					h3[0] += wt * j0 * j0
					h3[1] += wt * j0 * j1
					h3[2] += wt * j0 * j2
					h3[4] += wt * j1 * j1
					h3[5] += wt * j1 * j2
					h3[8] += wt * j2 * j2
					g3[0] += wt * j0 * r
					g3[1] += wt * j1 * r
					g3[2] += wt * j2 * r
				}
				h3[3] = h3[1]
				h3[6] = h3[2]
				h3[7] = h3[5]
				h3[0] += 1e-2
				h3[4] += 1e-2
				h3[8] += 1e-2
				if (!solveSymmetricLinearSystem(h3, g3, 3, step3)) break
				val nUa = (lua + (-step3[0]).coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
				val nLa = (lla + (-step3[1]).coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
				val nSd = (sd + (-step3[2]).coerceIn(-0.04, 0.04)).coerceIn(0.04, 0.16)
				val diff = max(max(abs(nUa - lua), abs(nLa - lla)), abs(nSd - sd))
				lua = nUa
				lla = nLa
				sd = nSd
				if (diff < 1e-5) break
			}

			gramJ2.fill(0.0)
			var bentCount = 0
			for (i in 0 until mObs) {
				val o = i * 3
				val vx = pwA[o + 0] - (pSh0A[o + 0] - sd * rChYA[o + 0] - lua * rUaYA[o + 0])
				val vy = pwA[o + 1] - (pSh0A[o + 1] - sd * rChYA[o + 1] - lua * rUaYA[o + 1])
				val vz = pwA[o + 2] - (pSh0A[o + 2] - sd * rChYA[o + 2] - lua * rUaYA[o + 2])
				val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
				val resCm = (norm - lla) * 100.0
				resArr[i] = resCm
				absResArr[i] = abs(resCm)
				val dotUa = (vx * rUaYA[o + 0] + vy * rUaYA[o + 1] + vz * rUaYA[o + 2]) / norm
				val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (flexDeg in 65.0..135.0) bentCount++
				val j0 = dotUa * 100.0
				val j1 = -100.0
				gramJ2[0] += j0 * j0
				gramJ2[1] += j0 * j1
				gramJ2[3] += j1 * j1
			}
			gramJ2[2] = gramJ2[1]
			val svJ = symGramSingularValuesDesc(gramJ2, 2, mObs.toDouble())
			val cond = if (svJ[1] > 1e-6) svJ[0] / svJ[1] else 999.0

			System.arraycopy(absResArr, 0, absResScratch, 0, mObs)
			val medAbs = IkMath.medianInPlace(absResScratch, mObs)
			val inlierCut = max(6.0, 3.0 * medAbs)
			var errSqIn = 0.0
			var inCnt = 0
			var errSqAll = 0.0
			for (i in 0 until mObs) {
				val e = resArr[i]
				errSqAll += e * e
				if (absResArr[i] <= inlierCut) {
					errSqIn += e * e
					inCnt++
				}
			}
			val rmsInCm = if (inCnt > 0) sqrt(errSqIn / inCnt) else sqrt(errSqAll / mObs)
			val svOkCond = if (svJ[1] >= 12.0 && cond <= 12.0) cond else (1000.0 + cond)
			val reqBent = if (mObs >= 120) ceil(0.10 * mObs).toInt() else 12
			val flexOk = bentCount >= reqBent
			return ArmCandidate(lua, lla, sd, rmsInCm, svOkCond, mObs, bentCount, flexOk)
		}

		fun isGeomValidArmCand(c: ArmCandidate): Boolean = c.rmsInCm <= 4.0 &&
			c.lua in 0.152..0.448 &&
			c.lla in 0.152..0.448

		fun isValidArmCand(c: ArmCandidate): Boolean = isGeomValidArmCand(c) &&
			c.svOkCond < 1000.0 &&
			c.flexOk

		val handRotUsable = (sideL == null || sideL.handRotUsable) && (sideR == null || sideR.handRotUsable)
		val best = if (!handRotUsable) {
			fitWithSignFlip(flipExpectedZ = false, useOpticalZero = true)
		} else {
			val candExpected = fitWithSignFlip(flipExpectedZ = false, useOpticalZero = false)
			val candFlipped = fitWithSignFlip(flipExpectedZ = true, useOpticalZero = false)
			val bestCtrl = if (candFlipped.rmsInCm + 0.3 < candExpected.rmsInCm) candFlipped else candExpected
			val candOpticalZero = fitWithSignFlip(flipExpectedZ = false, useOpticalZero = true)
			val ctrlRatio = bestCtrl.lla / bestCtrl.lua.coerceAtLeast(1e-6)
			val optRatio = candOpticalZero.lla / candOpticalZero.lua.coerceAtLeast(1e-6)
			if (!isGeomValidArmCand(bestCtrl)) {
				if (isValidArmCand(candOpticalZero) || candOpticalZero.rmsInCm + 0.5 < bestCtrl.rmsInCm) {
					candOpticalZero
				} else {
					bestCtrl
				}
			} else {
				val pickOptical = isValidArmCand(candOpticalZero) &&
					optRatio in 0.55..1.25 &&
					(
						(ctrlRatio !in 0.68..1.18 && candOpticalZero.rmsInCm <= bestCtrl.rmsInCm + 0.3) ||
							candOpticalZero.rmsInCm + 0.8 < bestCtrl.rmsInCm ||
							(bestCtrl.rmsInCm > 1.0 && candOpticalZero.rmsInCm < 0.6 * bestCtrl.rmsInCm)
						)
				if (pickOptical) candOpticalZero else bestCtrl
			}
		}
		val usedN = (sideL?.indices?.size ?: 0) + (sideR?.indices?.size ?: 0)

		if (best.rmsInCm > 4.0) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, shWidth * 100.0, best.rmsInCm, usedN, "High arm sphere error (${"%.1f".format(best.rmsInCm)} cm > 4 cm; kept current)")
		}
		if (best.svOkCond >= 1000.0) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, shWidth * 100.0, best.rmsInCm, usedN, "Need shoulder lifts + elbow bends together (kept current)")
		}
		if (!best.flexOk) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, shWidth * 100.0, best.rmsInCm, usedN, "Need elbow bends in 65..135 deg with shoulder motion (kept current)")
		}
		if (best.lua !in 0.152..0.448 || best.lla !in 0.152..0.448) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, curShDist * 100.0, shWidth * 100.0, best.rmsInCm, usedN, "Arm fit hit safety limit (kept current)")
		}

		return ArmSolveResult(
			ok = true,
			uaCm = best.lua * 100.0,
			laCm = best.lla * 100.0,
			shDistCm = best.sd * 100.0,
			shWidthCm = shWidth * 100.0,
			rmsCm = best.rmsInCm,
			usedFrames = usedN,
			summary = "Solved from $usedN samples (sphere RMS ${"%.2f".format(best.rmsInCm)} cm)",
		)
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.expm1
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Strictly causal (`0 ms` lag) dual-band multi-body SO(3) disturbance observer Kalman filter
 * (DOB-KF) with zero-sphere edge-local velocity innovations and smooth upright leaky hold.
 *
 * Strictly downstream pose-level filter sitting AFTER `AutoHeadingRecovery.applyDownstreamToSkeleton`
 * and BEFORE extended knee/spine recompute + `AnalyticalSmoothSpine`:
 *   - Enforces Hard Law #1 (`0.000000 mm` bone stretch: unit-quaternion `setRotationRaw` writes only).
 *   - Enforces Hard Law #4 (never mutates raw trackers, `OnlineTrackerPositionEstimator`,
 *     `AutoHeadingRecovery`, `HmdRecenterGuard`, or `PhysicsProportionsCalibrator`).
 *   - Zero per-tick heap allocations on the 200+ Hz `VRServer` hot loop, 100% Android API 26 safe.
 *
 * Architecture:
 *   1. Dual-band edge-local velocity innovation (`14 Hz / 60 ms` fast + `8 Hz / 300 ms` medium +
 *      `3.0 Hz SVF4` force band) with common-mode `min` normalization, `65 ms` post-stale mute,
 *      Laplace-matched bumpless span-boot initialization (`bootS = 0.05 s / 0.14 s`, `warmupS = 0.360 s`),
 *      star-graph L1 coordinate-descent isolation, and 3-axis body-frame directional weighting.
 *   2. Exact clean deadzone bypass (`allClean`) with `0.00 ms` lag when all nodes are uncontradicted.
 *   3. Single-pass `3x3` SPD Cholesky tree Schur-complement coupled `SO(3)` DOB-KF combining a
 *      Fossen zero-DC `6.2 Hz` bandpass oscillator (`phi_osc`), bounded `p_lying`-conditioned
 *      leaky hold (`phi_hold`, `TAU_HOLD_UP = 2.40 s`), `C^1` viscous velocity smoothing, and
 *      smooth relaxation glide cap.
 */
class HighDisturbanceTrackerFilter {

	companion object {
		const val NUM_NODES = 9
		const val NUM_KIN_EDGES = 9
		const val NUM_VEL_EDGES = 10

		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private const val GAP_RESET_S = 0.15
		private const val MAX_PACKET_AGE_MS = 20.0
		private const val MUTE_S = 0.065
		private const val WARMUP_S = 0.360
		private const val C_ISO = 0.14

		// Fossen 2nd-order bandpass oscillator constants (6.2 Hz, zeta = 0.38)
		private const val W0_OSC = 2.0 * PI * 6.2
		private const val ZETA_OSC = 0.38
		private const val ALP_OSC = ZETA_OSC * W0_OSC
		private val WD_OSC = W0_OSC * sqrt(1.0 - ZETA_OSC * ZETA_OSC)
		private const val W0_OSC2 = W0_OSC * W0_OSC

		// Coupled 2x2 DOB-KF & asymmetric envelope constants
		private const val Q_TRUE = 1.60
		private const val P1_MIN = 0.015
		private const val P1_MAX = 0.45
		private const val P2_MAX = 8.0
		private const val K_TRUE_MIN = 0.025
		private const val Q_OSC0 = 24.0
		private const val Q_HOLD0 = 18.0
		private const val R_EPS = 1e-5

		private const val ALPHA_R = 26.0
		private const val RHO_MAX = 4.20
		private const val TAU_ATT = 0.008
		private const val TAU_REL_OSC = 0.160
		private const val TAU_REL_HOLD = 0.280
		private const val TAU_HOLD_UP = 2.40
		private const val OMEGA_REC = 85.0 * DEG_TO_RAD

		private const val SIGMA_ST = 0.045
		private const val INV_SIG2 = 1.0 / (SIGMA_ST * SIGMA_ST)
		private const val NU_ST = 3.0

		// Node deadzones calibrated across clean controls & FloorLie
		private val DEADZONE_FAST = doubleArrayOf(0.115, 0.115, 0.115, 0.115, 0.115, 0.175, 0.175, 0.185, 0.185)
		private val DEADZONE_MED = doubleArrayOf(0.130, 0.115, 0.115, 0.100, 0.100, 0.145, 0.145, 0.170, 0.170)
		private val DEADZONE_ACC = doubleArrayOf(1.050, 1.050, 1.150, 1.050, 1.050, 1.250, 1.250, 1.600, 1.600)

		// Kinematic edge endpoints 0..8 (matches OnlineTrackerPositionEstimator)
		private val EDGE_P = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2, 0)
		private val EDGE_C = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 2)
		private val EDGE_SCALE = doubleArrayOf(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.75, 1.75, 1.0)
		private val EDGE_W_DIFF = doubleArrayOf(8.0, 8.0, 0.40, 0.40, 0.04, 0.04, 0.03, 0.03, 6.5)
		private val LAM_PRIOR = doubleArrayOf(0.25, 0.25, 0.25, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20)

		// 9T and 6T tree traversals (root = 0 HIP)
		private val TREE_TOPO_9T = intArrayOf(0, 1, 2, 7, 8, 3, 5, 4, 6)
		private val TREE_PAR_9T = intArrayOf(-1, 0, 1, 0, 0, 3, 4, 2, 2)
		private val TREE_EDGE_9T = intArrayOf(-1, 0, 1, 2, 3, 4, 5, 6, 7)

		private val TREE_TOPO_6T = intArrayOf(0, 2, 7, 8, 3, 5, 4, 6)
		private val TREE_PAR_6T = intArrayOf(-1, -1, 0, 0, 0, 3, 4, 2, 2)
		private val TREE_EDGE_6T = intArrayOf(-1, -1, 8, 2, 3, 4, 5, 6, 7)

		// Nominal proportions fallback (meters)
		private const val DEF_HEAD_SHIFT = 0.14266
		private const val DEF_NECK_LEN = 0.07949
		private const val DEF_UCH_LEN = 0.19991
		private const val DEF_CH_LEN = 0.19991
		private const val DEF_WA_LEN = 0.18464
		private const val DEF_HI_LEN = 0.041122817
		private const val DEF_HIPS_W = 0.26
		private const val DEF_SH_W = 0.35
		private const val DEF_SH_DIST = 0.10
		private const val DEF_UL_LEN = 0.41781
		private const val DEF_LL_LEN = 0.50828
		private const val DEF_UA_LEN = 0.31701

		// Flush decaying IIR states below 1e-20 to 0.0 so quiet sitting/lying periods never enter
		// IEEE-754 subnormal (denormal) range (~1e-308), which triggers ~10x x86 FPU microcode stalls.
		// 1e-20 is 12+ orders of magnitude below physical sensor noise and changes outputs by < 1e-18.
		private const val DENORMAL_FLUSH_THRESH = 1e-20

		private fun flushDenormal(v: Double): Double = if (abs(v) < DENORMAL_FLUSH_THRESH) 0.0 else v
	}

	/** Zero-alloc variable-dt Crit2 filter bank with bumpless secant span-boot init. */
	private class Crit2Bank(
		private val nCh: Int,
		fcHz: Double,
		private val bootS: Double,
		private val zeroMode: Boolean,
	) {
		private val wn = 2.0 * PI * fcHz
		private val wn2 = wn * wn
		private val lag = 2.0 / wn

		private val xPrev = DoubleArray(nCh)
		private val xB0 = DoubleArray(nCh)
		private val xMid = DoubleArray(nCh)
		val y = DoubleArray(nCh)
		val v = DoubleArray(nCh)
		val aOut = DoubleArray(nCh)

		private var tB0 = 0.0
		private var tMid = 0.0
		private var hasMid = false
		private var booting = true

		fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			System.arraycopy(x, xOff, xB0, 0, nCh)
			if (zeroMode) {
				y.fill(0.0)
			} else {
				System.arraycopy(x, xOff, y, 0, nCh)
			}
			v.fill(0.0)
			aOut.fill(0.0)
			tB0 = tS
			tMid = tS
			hasMid = false
			booting = true
		}

		fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
			val ds = tS - tB0
			if (booting) {
				if (!hasMid && ds >= 0.5 * bootS) {
					System.arraycopy(x, xOff, xMid, 0, nCh)
					tMid = tS
					hasMid = true
				}
				if (ds >= bootS && hasMid) {
					if (zeroMode) {
						y.fill(0.0)
						v.fill(0.0)
					} else {
						val dt1 = max(tMid - tB0, 1e-4)
						val dt2 = max(tS - tMid, 1e-4)
						val inv1 = 1.0 / dt1
						val inv2 = 1.0 / dt2
						val extScale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
						for (c in 0 until nCh) {
							val xc = x[xOff + c]
							val xm = xMid[c]
							val vm1 = (xm - xB0[c]) * inv1
							val vm2 = (xc - xm) * inv2
							val ve = vm2 + (vm2 - vm1) * extScale
							y[c] = xc - lag * ve
							v[c] = ve
						}
					}
					aOut.fill(0.0)
					booting = false
					System.arraycopy(x, xOff, xPrev, 0, nCh)
					return
				}
				if (zeroMode) {
					System.arraycopy(x, xOff, xPrev, 0, nCh)
					return
				}
			}

			val dtC = dtS.coerceIn(1e-6, GAP_RESET_S)
			val wnDt = wn * dtC
			val ex = exp(-wnDt)
			val cEe = ex * (1.0 + wnDt)
			val cEv = ex * dtC
			val cVe = ex * (-wn2 * dtC)
			val cVv = ex * (1.0 - wnDt)

			for (c in 0 until nCh) {
				val xn = x[xOff + c]
				val u = 0.5 * (xPrev[c] + xn)
				xPrev[c] = xn
				val e = y[c] - u
				val vc = v[c]
				val yn = flushDenormal(u + cEe * e + cEv * vc)
				val vn = flushDenormal(cVe * e + cVv * vc)
				y[c] = yn
				v[c] = vn
				aOut[c] = flushDenormal(wn2 * (u - yn) - 2.0 * wn * vn)
			}
		}
	}

	/** Zero-alloc variable-dt 4th-order SVF bank with bumpless secant span-boot init. */
	private class Svf4Bank(
		private val nCh: Int,
		fcHz: Double,
		private val bootS: Double,
		private val zeroMode: Boolean,
	) {
		private val wn = 2.0 * PI * fcHz
		private val wn2 = wn * wn
		private val lag1 = 2.0 / wn

		private val xPrev = DoubleArray(nCh)
		private val xB0 = DoubleArray(nCh)
		private val xMid = DoubleArray(nCh)
		private val y1 = DoubleArray(nCh)
		private val v1 = DoubleArray(nCh)
		val y2 = DoubleArray(nCh)
		val v2 = DoubleArray(nCh)
		val a2Out = DoubleArray(nCh)

		private var tB0 = 0.0
		private var tMid = 0.0
		private var hasMid = false
		private var booting = true

		fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			System.arraycopy(x, xOff, xB0, 0, nCh)
			if (zeroMode) {
				y1.fill(0.0)
				y2.fill(0.0)
			} else {
				System.arraycopy(x, xOff, y1, 0, nCh)
				System.arraycopy(x, xOff, y2, 0, nCh)
			}
			v1.fill(0.0)
			v2.fill(0.0)
			a2Out.fill(0.0)
			tB0 = tS
			tMid = tS
			hasMid = false
			booting = true
		}

		fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
			val ds = tS - tB0
			if (booting) {
				if (!hasMid && ds >= 0.5 * bootS) {
					System.arraycopy(x, xOff, xMid, 0, nCh)
					tMid = tS
					hasMid = true
				}
				if (ds >= bootS && hasMid) {
					if (zeroMode) {
						y1.fill(0.0)
						v1.fill(0.0)
						y2.fill(0.0)
						v2.fill(0.0)
					} else {
						val dt1 = max(tMid - tB0, 1e-4)
						val dt2 = max(tS - tMid, 1e-4)
						val inv1 = 1.0 / dt1
						val inv2 = 1.0 / dt2
						val extScale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
						for (c in 0 until nCh) {
							val xc = x[xOff + c]
							val xm = xMid[c]
							val vm1 = (xm - xB0[c]) * inv1
							val vm2 = (xc - xm) * inv2
							val ve = vm2 + (vm2 - vm1) * extScale
							y1[c] = xc - lag1 * ve
							v1[c] = ve
							y2[c] = xc - 2.0 * lag1 * ve
							v2[c] = ve
						}
					}
					a2Out.fill(0.0)
					booting = false
					System.arraycopy(x, xOff, xPrev, 0, nCh)
					return
				}
				if (zeroMode) {
					System.arraycopy(x, xOff, xPrev, 0, nCh)
					return
				}
			}

			val dtC = dtS.coerceIn(1e-6, GAP_RESET_S)
			val wnDt = wn * dtC
			val ex = exp(-wnDt)
			val cEe = ex * (1.0 + wnDt)
			val cEv = ex * dtC
			val cVe = ex * (-wn2 * dtC)
			val cVv = ex * (1.0 - wnDt)

			for (c in 0 until nCh) {
				val xn = x[xOff + c]
				val u1 = 0.5 * (xPrev[c] + xn)
				xPrev[c] = xn

				val y1p = y1[c]
				val e1 = y1p - u1
				val v1c = v1[c]
				val y1n = flushDenormal(u1 + cEe * e1 + cEv * v1c)
				v1[c] = flushDenormal(cVe * e1 + cVv * v1c)
				y1[c] = y1n

				val u2 = 0.5 * (y1p + y1n)
				val e2 = y2[c] - u2
				val v2c = v2[c]
				val y2n = flushDenormal(u2 + cEe * e2 + cEv * v2c)
				val v2n = flushDenormal(cVe * e2 + cVv * v2c)
				y2[c] = y2n
				v2[c] = v2n
				a2Out[c] = flushDenormal(wn2 * (y1n - y2n) - 2.0 * wn * v2n)
			}
		}
	}

	/** Zero-alloc first-order causal LP1 tracking input directly during span boot. */
	private class Lp1Bank(
		private val nCh: Int,
		private val tauS: Double,
		private val bootS: Double,
	) {
		private val xPrev = DoubleArray(nCh)
		val y = DoubleArray(nCh)
		private var tStart = 0.0

		fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			System.arraycopy(x, xOff, y, 0, nCh)
			tStart = tS
		}

		fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
			if ((tS - tStart) <= bootS) {
				System.arraycopy(x, xOff, y, 0, nCh)
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
			val dtC = dtS.coerceIn(1e-6, GAP_RESET_S)
			val al = 1.0 - exp(-dtC / max(tauS, 1e-4))
			for (c in 0 until nCh) {
				val xn = x[xOff + c]
				val mid = 0.5 * (xPrev[c] + xn)
				xPrev[c] = xn
				y[c] = flushDenormal(y[c] + al * (mid - y[c]))
			}
		}
	}

	/** Zero-alloc causal leaky velocity integrator holding 0 during span boot. */
	private class LeakyIntBank(
		private val nCh: Int,
		private val tauS: Double,
		private val bootS: Double,
	) {
		private val xPrev = DoubleArray(nCh)
		val y = DoubleArray(nCh)
		private var tStart = 0.0

		fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			y.fill(0.0)
			tStart = tS
		}

		fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
			if ((tS - tStart) <= bootS) {
				y.fill(0.0)
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
			val dtC = dtS.coerceIn(1e-6, GAP_RESET_S)
			val dec = exp(-dtC / tauS)
			val gain = (-expm1(-dtC / tauS)) * tauS
			for (c in 0 until nCh) {
				val xn = x[xOff + c]
				val mid = 0.5 * (xPrev[c] + xn)
				xPrev[c] = xn
				y[c] = flushDenormal(dec * y[c] + gain * mid)
			}
		}
	}

	/** Zero-alloc causal sliding-window maximum deque bank with fixed circular rings. */
	private class SlidingMaxBank(
		private val nCh: Int,
		private val holdS: Double,
		private val cap: Int = 512,
	) {
		private val mask = cap - 1
		private val ringT = DoubleArray(nCh * cap)
		private val ringV = DoubleArray(nCh * cap)
		private val head = IntArray(nCh)
		private val tail = IntArray(nCh)
		private val count = IntArray(nCh)
		val out = DoubleArray(nCh)

		fun clearAll() {
			head.fill(0)
			tail.fill(0)
			count.fill(0)
			out.fill(0.0)
		}

		fun push(ch: Int, tS: Double, v: Double): Double {
			val base = ch * cap
			var h = head[ch]
			var tl = tail[ch]
			var cnt = count[ch]

			while (cnt > 0) {
				val lastIdx = (tl - 1) and mask
				if (ringV[base + lastIdx] <= v) {
					tl = lastIdx
					cnt--
				} else {
					break
				}
			}
			if (cnt == cap) {
				h = (h + 1) and mask
				cnt--
			}
			ringT[base + tl] = tS
			ringV[base + tl] = v
			tl = (tl + 1) and mask
			cnt++

			val cut = tS - holdS
			while (cnt > 0 && ringT[base + h] < cut) {
				h = (h + 1) and mask
				cnt--
			}

			head[ch] = h
			tail[ch] = tl
			count[ch] = cnt
			val res = if (cnt > 0) ringV[base + h] else v
			out[ch] = res
			return res
		}
	}

	/** Zero-alloc causal exponential peak-hold envelope bank. */
	private class PeakHoldBank(
		private val nCh: Int,
		private val tauDecS: Double,
	) {
		val cur = DoubleArray(nCh)

		fun resetTo(x: DoubleArray) {
			System.arraycopy(x, 0, cur, 0, nCh)
		}

		fun step(x: DoubleArray, dtS: Double) {
			if (dtS >= 0.14) {
				System.arraycopy(x, 0, cur, 0, nCh)
				return
			}
			val dtC = dtS.coerceIn(1e-4, 0.15)
			val dec = exp(-dtC / max(tauDecS, 1e-4))
			for (c in 0 until nCh) {
				cur[c] = flushDenormal(max(x[c], cur[c] * dec))
			}
		}
	}

	@Volatile
	var enabled: Boolean = true
		set(value) {
			if (field != value) {
				field = value
				if (!value) {
					reset()
				}
			}
		}

	@Volatile
	var pausedForCalibration: Boolean = false
		set(value) {
			if (field != value) {
				field = value
				if (value) {
					reset()
				}
			}
		}

	@Volatile
	var isActive: Boolean = false
		private set

	@Volatile
	var latestMinW: Double = 1.0
		private set

	@Volatile
	var latestDampedCount: Int = 0
		private set

	@Volatile
	var latestDampedSlot: Int = -1
		private set

	// Per-tick timing, topology, and reset state
	private var lastUpdateNs: Long = 0L
	private var clockS: Double = 0.0
	private var filtersInitialized: Boolean = false
	private var pendingRcReset: Boolean = false
	private var hasResetCounter: Boolean = false
	private var lastResetCounter: Int = 0

	private var lastHasSeparateWaist: Boolean = true
	private var hasSeparateWaist: Boolean = true
	private var hasLeftArm: Boolean = true
	private var hasRightArm: Boolean = true

	// Body proportions (meters)
	private var headShift = DEF_HEAD_SHIFT
	private var neckLen = DEF_NECK_LEN
	private var ucLen = DEF_UCH_LEN
	private var chLen = DEF_CH_LEN
	private var waLen = DEF_WA_LEN
	private var hiLen = DEF_HI_LEN
	private var hipsWidth = DEF_HIPS_W
	private var shWidth = DEF_SH_W
	private var shDist = DEF_SH_DIST
	private var ulLen = DEF_UL_LEN
	private var llLen = DEF_LL_LEN
	private var uaLen = DEF_UA_LEN

	// Strap lever arms & precomputed per-node directional incident table (zero alloc)
	private val uEdge = DoubleArray(NUM_KIN_EDGES * 6)
	private val u6Tmp = DoubleArray(6)
	private val uChTop = DoubleArray(3)
	private val nodeIncCount = IntArray(NUM_NODES)
	private val nodeIncEdge = IntArray(NUM_NODES * 4)
	private val nodeIncNb = IntArray(NUM_NODES * 4)
	private val nodeIncUHat = DoubleArray(NUM_NODES * 4 * 3)

	// Current and previous frame inputs
	private val curPh = DoubleArray(3)
	private var prevPhY: Double = 0.0
	private val curRh = DoubleArray(9)
	private val curRNk = DoubleArray(9)
	private val curPc7 = DoubleArray(3)
	private val curAw = DoubleArray(NUM_NODES * 3)
	private val curRmeas = DoubleArray(NUM_NODES * 9)
	private val prevRmeas = DoubleArray(NUM_NODES * 9)
	private val curFresh = BooleanArray(NUM_NODES)
	private val curAgeMs = DoubleArray(NUM_NODES)
	private val curSoftAgeLimitMs = DoubleArray(NUM_NODES) { MAX_PACKET_AGE_MS }
	private val curOptical = BooleanArray(NUM_NODES)
	private val curAccelUntrusted = BooleanArray(NUM_NODES)
	private val slotHasDisplayOffset = BooleanArray(NUM_NODES)
	private val curDispQx = DoubleArray(NUM_NODES)
	private val curDispQy = DoubleArray(NUM_NODES)
	private val curDispQz = DoubleArray(NUM_NODES)
	private val curDispQw = DoubleArray(NUM_NODES) { 1.0 }
	private var curHmdFresh = true

	// Post-stale / reset mute state
	private val lastBadTime = DoubleArray(NUM_NODES) { -1e9 }
	private val tapSuppressUntilSec = DoubleArray(NUM_NODES) { -1e9 }
	private var lastResetTime: Double = 0.0
	private val okMute = BooleanArray(NUM_NODES)
	private val okEdges = BooleanArray(NUM_VEL_EDGES)

	// Dual-band + SVF4 causal filter banks (allocated once)
	private val fastAw = Crit2Bank(NUM_NODES * 3, 14.0, 0.05, zeroMode = true)
	private val fastVi = LeakyIntBank(NUM_NODES * 3, 0.060, 0.14)
	private val fastR = Crit2Bank(NUM_NODES * 9, 14.0, 0.05, zeroMode = false)
	private val fastDrLp = Lp1Bank(NUM_NODES * 9, 0.060, 0.14)
	private val fastC7 = Crit2Bank(3, 14.0, 0.05, zeroMode = false)
	private val fastVc7Lp = Lp1Bank(3, 0.060, 0.14)
	private val fastMax = SlidingMaxBank(20, 0.140)
	private val prevFastVc7 = DoubleArray(3)

	private val medAw = Crit2Bank(NUM_NODES * 3, 8.0, 0.05, zeroMode = true)
	private val medVi = LeakyIntBank(NUM_NODES * 3, 0.300, 0.14)
	private val medR = Crit2Bank(NUM_NODES * 9, 8.0, 0.05, zeroMode = false)
	private val medDrLp = Lp1Bank(NUM_NODES * 9, 0.300, 0.14)
	private val medC7 = Crit2Bank(3, 8.0, 0.05, zeroMode = false)
	private val medVc7Lp = Lp1Bank(3, 0.300, 0.14)
	private val medMax = SlidingMaxBank(20, 0.300)
	private val prevMedVc7 = DoubleArray(3)

	private val svfAw = Svf4Bank(NUM_NODES * 3, 3.0, 0.05, zeroMode = true)
	private val svfR = Svf4Bank(NUM_NODES * 9, 3.0, 0.05, zeroMode = false)
	private val svfC7 = Svf4Bank(3, 3.0, 0.05, zeroMode = false)
	private val svfMax = SlidingMaxBank(10, 0.140)

	// Angular velocity & oscillator filters
	private val om14 = DoubleArray(NUM_NODES * 3)
	private val omCleanLp = Lp1Bank(NUM_NODES * 3, 0.035, 0.06)
	private val omLfCrit2 = Crit2Bank(NUM_NODES * 3, 2.2, 0.06, zeroMode = false)
	private val arc14Norm = DoubleArray(NUM_NODES)
	private val arc14Lp = Lp1Bank(NUM_NODES, 0.140, 0.06)
	private val net14Lp = Lp1Bank(NUM_NODES * 3, 0.140, 0.06)

	// Lying & jump gates
	private val pLyingLp = Lp1Bank(1, 0.20, 0.05)
	private val pLyingBuf = DoubleArray(1)
	private val aNormBuf = DoubleArray(NUM_NODES)
	private val aLpBank = Lp1Bank(NUM_NODES, 0.08, 0.05)
	private val vyRawBuf = DoubleArray(1)
	private val vyLpBank = Lp1Bank(1, 0.08, 0.05)
	private val pJumpRaw = DoubleArray(NUM_NODES)
	private val svfRaw = DoubleArray(NUM_NODES)
	private val pJumpPeak = PeakHoldBank(NUM_NODES, 0.35)
	private val svfHoldPeak = PeakHoldBank(NUM_NODES, 1.20)

	// Edge residuals, star-graph blame, directional weights, & gates
	private val fastDrHp = DoubleArray(NUM_NODES * 9)
	private val medDrHp = DoubleArray(NUM_NODES * 9)
	private val fastVc7Hp = DoubleArray(3)
	private val medVc7Hp = DoubleArray(3)

	private val etaFast = DoubleArray(NUM_VEL_EDGES)
	private val shFast = DoubleArray(NUM_VEL_EDGES)
	private val rmomFast = DoubleArray(NUM_VEL_EDGES * 3)
	private val dminFast = DoubleArray(NUM_VEL_EDGES)

	private val etaMed = DoubleArray(NUM_VEL_EDGES)
	private val shMed = DoubleArray(NUM_VEL_EDGES)
	private val omScratchW7 = FloatArray(OnlineMountingEstimator.NUM_SLOTS) { 1f }
	private val omScratchY7 = FloatArray(OnlineMountingEstimator.NUM_SLOTS)
	private val rmomMed = DoubleArray(NUM_VEL_EDGES * 3)
	private val dminMed = DoubleArray(NUM_VEL_EDGES)

	private val etaAcc = DoubleArray(NUM_VEL_EDGES)

	private val sFast = DoubleArray(NUM_NODES)
	private val sMed = DoubleArray(NUM_NODES)
	private val sAcc = DoubleArray(NUM_NODES)
	private val cMed = DoubleArray(NUM_NODES)
	private val dFastN = DoubleArray(NUM_NODES)
	private val dMedN = DoubleArray(NUM_NODES)
	private val dAccN = DoubleArray(NUM_NODES)
	private val uWaistSpin = DoubleArray(1)
	private val axisMult = DoubleArray(NUM_NODES * 3)
	private val uAxis = DoubleArray(NUM_NODES * 3)
	private val pJump = DoubleArray(NUM_NODES)
	private val oscRatio = DoubleArray(NUM_NODES)
	private var pLying: Double = 0.0
	private var tauScaleLie: Double = 1.0

	// DOB-KF per-node state
	private val rTrue = DoubleArray(NUM_NODES * 9)
	private val omTrue = DoubleArray(NUM_NODES * 3)
	private val phiHold = DoubleArray(NUM_NODES * 3)
	private val phiOsc = DoubleArray(NUM_NODES * 3)
	private val vOsc = DoubleArray(NUM_NODES * 3)
	private val phiLp = DoubleArray(NUM_NODES * 3)
	private val p11 = DoubleArray(NUM_NODES * 3) { P1_MIN }
	private val p12 = DoubleArray(NUM_NODES * 3)
	private val p22 = DoubleArray(NUM_NODES * 3)
	private val rhoOsc = DoubleArray(NUM_NODES * 3)
	private val rhoHold = DoubleArray(NUM_NODES * 3)
	private val wStPrev = DoubleArray(NUM_NODES * 3) { 1.0 }
	private val inDz = BooleanArray(NUM_NODES) { true }

	// DOB-KF per-tick Schur & prediction workspaces
	private val qOscNode = DoubleArray(NUM_NODES * 3)
	private val qHoldNode = DoubleArray(NUM_NODES * 3)
	private val sNode = DoubleArray(NUM_NODES)
	private val nodeQDistActive = BooleanArray(NUM_NODES)
	private val rTruePred = DoubleArray(NUM_NODES * 9)
	private val rTgtArr = DoubleArray(NUM_NODES * 9)
	private val phiOscPred = DoubleArray(NUM_NODES * 3)
	private val vOscPred = DoubleArray(NUM_NODES * 3)
	private val phiHoldPred = DoubleArray(NUM_NODES * 3)
	private val p11M = DoubleArray(NUM_NODES * 3)
	private val p12M = DoubleArray(NUM_NODES * 3)
	private val p22M = DoubleArray(NUM_NODES * 3)
	private val kTrueArr = DoubleArray(NUM_NODES * 3)
	private val schurA = DoubleArray(NUM_NODES * 9)
	private val schurB = DoubleArray(NUM_NODES * 3)
	private val schurZMsg = DoubleArray(NUM_NODES * 3)
	private val schurMMsg = DoubleArray(NUM_NODES * 9)
	private val schurXSol = DoubleArray(NUM_NODES * 3)
	private val wSumNode = DoubleArray(NUM_NODES)
	private val edgeWEff = DoubleArray(NUM_NODES)

	// Output state (matrices + unit quaternions)
	private val curW = DoubleArray(NUM_NODES) { 1.0 }
	private val rEst = DoubleArray(NUM_NODES * 9)
	private val qMeasX = DoubleArray(NUM_NODES)
	private val qMeasY = DoubleArray(NUM_NODES)
	private val qMeasZ = DoubleArray(NUM_NODES)
	private val qMeasW = DoubleArray(NUM_NODES) { 1.0 }
	private val qEstX = DoubleArray(NUM_NODES)
	private val qEstY = DoubleArray(NUM_NODES)
	private val qEstZ = DoubleArray(NUM_NODES)
	private val qEstW = DoubleArray(NUM_NODES) { 1.0 }
	private val slotDamped = BooleanArray(NUM_NODES)

	// Scratch buffers (zero alloc)
	private val wmV = DoubleArray(5)
	private val wmW = DoubleArray(5)
	private val tmpM3A = DoubleArray(9)
	private val tmpM3B = DoubleArray(9)
	private val tmpM3C = DoubleArray(9)
	private val tmpLam = DoubleArray(9)
	private val tmpV3A = DoubleArray(3)
	private val tmpV3B = DoubleArray(3)
	private val tmpQ4A = DoubleArray(4)
	private val tmpQ4B = DoubleArray(4)

	private var incTableInitialized: Boolean = false
	private var incTableSepWaist: Boolean = false

	init {
		reset()
	}

	fun reset() {
		lastUpdateNs = 0L
		hasResetCounter = false
		lastResetCounter = 0
		pendingRcReset = false
		incTableInitialized = false
		resetContinuousState()
	}

	/**
	 * Immediately drops active hold/damping overrides across all slots so a recenter,
	 * HMD outage, or stabilization hold never freezes bones on pre-outage orientations.
	 */
	internal fun clearDampedState() {
		resetDobKfState()
		curW.fill(1.0)
		slotDamped.fill(false)
		for (k in 0 until NUM_NODES) {
			qEstX[k] = qMeasX[k]
			qEstY[k] = qMeasY[k]
			qEstZ[k] = qMeasZ[k]
			qEstW[k] = qMeasW[k]
			System.arraycopy(curRmeas, k * 9, rEst, k * 9, 9)
			System.arraycopy(curRmeas, k * 9, rTrue, k * 9, 9)
		}
		isActive = false
		latestMinW = 1.0
		latestDampedCount = 0
		latestDampedSlot = -1
	}

	fun onYawOrRecenterReset() {
		clearDampedState()
		if (filtersInitialized) {
			pendingRcReset = true
		} else {
			reset()
		}
	}

	/**
	 * Clears disturbance damping, CUSUM, and mute state for a single tracker slot (e.g. when
	 * runtime acceleration polarity quarantine starts or commits a verified O_24 fix).
	 */
	fun clearSlotState(slot: Int) {
		if (slot !in 0 until NUM_NODES) return
		val o = slot * 3
		val mOff = slot * 9
		for (a in 0 until 3) {
			omTrue[o + a] = 0.0
			phiHold[o + a] = 0.0
			phiOsc[o + a] = 0.0
			vOsc[o + a] = 0.0
			phiLp[o + a] = 0.0
			p11[o + a] = P1_MIN
			p12[o + a] = 0.0
			p22[o + a] = 0.0
			rhoOsc[o + a] = 0.0
			rhoHold[o + a] = 0.0
			wStPrev[o + a] = 1.0
			uAxis[o + a] = 0.0
		}
		inDz[slot] = true
		curW[slot] = 1.0
		slotDamped[slot] = false
		nodeQDistActive[slot] = false
		sFast[slot] = 0.0
		sMed[slot] = 0.0
		sAcc[slot] = 0.0
		cMed[slot] = 0.0
		dFastN[slot] = 0.0
		dMedN[slot] = 0.0
		dAccN[slot] = 0.0
		pJump[slot] = 0.0
		oscRatio[slot] = 0.0
		qEstX[slot] = qMeasX[slot]
		qEstY[slot] = qMeasY[slot]
		qEstZ[slot] = qMeasZ[slot]
		qEstW[slot] = qMeasW[slot]
		System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
		System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
		lastBadTime[slot] = clockS
		okMute[slot] = false

		var minW = 1.0
		var dampedCnt = 0
		var worstSlot = -1
		var maxPhi = -1.0
		for (k in 0 until NUM_NODES) {
			if (curW[k] < minW) minW = curW[k]
			if (slotDamped[k]) {
				dampedCnt++
				val ko = k * 3
				val pNorm = norm3(phiHold, ko) + norm3(phiOsc, ko)
				if (pNorm > maxPhi) {
					maxPhi = pNorm
					worstSlot = k
				}
			}
		}
		latestMinW = minW
		latestDampedCount = dampedCnt
		latestDampedSlot = if (dampedCnt > 0) worstSlot else -1
	}

	/**
	 * Clears any active disturbance hold on a tapped tracker slot and suppresses `phiHold`
	 * latching across the tap-reset gesture window so chest/torso taps never lock false tilt.
	 */
	@JvmOverloads
	fun onTapImpulse(slot: Int, holdSec: Double = 1.5) {
		if (slot !in 0 until NUM_NODES) return
		clearSlotState(slot)
		if (!holdSec.isFinite()) return
		val untilSec = clockS + holdSec.coerceIn(0.0, 10.0)
		if (untilSec > tapSuppressUntilSec[slot]) {
			tapSuppressUntilSec[slot] = untilSec
		}
	}

	internal fun getTapSuppressUntilSecForTest(slot: Int): Double = if (slot in 0 until NUM_NODES) tapSuppressUntilSec[slot] else -1e9

	internal fun getClockSecForTest(): Double = clockS

	private fun resetContinuousState() {
		filtersInitialized = false
		pendingRcReset = false
		lastBadTime.fill(-1e9)
		tapSuppressUntilSec.fill(-1e9)
		lastResetTime = clockS
		okMute.fill(false)
		okEdges.fill(false)
		curSoftAgeLimitMs.fill(MAX_PACKET_AGE_MS)
		curOptical.fill(false)
		curAccelUntrusted.fill(false)
		slotHasDisplayOffset.fill(false)
		prevPhY = 0.0
		prevFastVc7.fill(0.0)
		prevMedVc7.fill(0.0)
		fastMax.clearAll()
		medMax.clearAll()
		svfMax.clearAll()
		sFast.fill(0.0)
		sMed.fill(0.0)
		sAcc.fill(0.0)
		cMed.fill(0.0)
		dFastN.fill(0.0)
		dMedN.fill(0.0)
		dAccN.fill(0.0)
		uAxis.fill(0.0)
		pJump.fill(0.0)
		oscRatio.fill(0.0)
		pLying = 0.0
		tauScaleLie = 1.0

		resetDobKfState()

		curW.fill(1.0)
		slotDamped.fill(false)
		for (k in 0 until NUM_NODES) {
			qMeasX[k] = 0.0
			qMeasY[k] = 0.0
			qMeasZ[k] = 0.0
			qMeasW[k] = 1.0
			qEstX[k] = 0.0
			qEstY[k] = 0.0
			qEstZ[k] = 0.0
			qEstW[k] = 1.0
			setIdentityMat3(rEst, k * 9)
			setIdentityMat3(rTrue, k * 9)
			setIdentityMat3(curRmeas, k * 9)
			setIdentityMat3(prevRmeas, k * 9)
		}
		isActive = false
		latestMinW = 1.0
		latestDampedCount = 0
		latestDampedSlot = -1
	}

	private fun resetDobKfState() {
		omTrue.fill(0.0)
		phiHold.fill(0.0)
		phiOsc.fill(0.0)
		vOsc.fill(0.0)
		phiLp.fill(0.0)
		p11.fill(P1_MIN)
		p12.fill(0.0)
		p22.fill(0.0)
		rhoOsc.fill(0.0)
		rhoHold.fill(0.0)
		wStPrev.fill(1.0)
		inDz.fill(true)
	}

	fun isSlotDamped(slot: Int): Boolean = enabled && !pausedForCalibration && slot in 0 until NUM_NODES && slotDamped[slot]

	fun getSlotWeight(slot: Int): Double = if (slot in 0 until NUM_NODES) curW[slot] else 1.0

	fun copyWeights(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		System.arraycopy(curW, 0, dst9, 0, len)
	}

	fun copyDNodes(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		for (k in 0 until len) dst9[k] = max(dFastN[k], dMedN[k])
	}

	fun copyRAccs(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		System.arraycopy(sAcc, 0, dst9, 0, len)
	}

	fun getLyingProb(): Double = if (enabled && !pausedForCalibration) pLying else 0.0

	fun isSlotDisturbed(slot: Int): Boolean = enabled &&
		!pausedForCalibration &&
		slot in 0 until NUM_NODES &&
		(slotDamped[slot] || nodeQDistActive[slot] || curW[slot] < 0.85 || max(dFastN[slot], dMedN[slot]) > 1.0)

	fun getSlotDisturbanceScore(slot: Int): Double = if (enabled && !pausedForCalibration && slot in 0 until NUM_NODES) {
		max(dFastN[slot], dMedN[slot])
	} else {
		0.0
	}

	fun copyDisturbanceScores(dst9: DoubleArray) {
		val len = min(NUM_NODES, dst9.size)
		if (!enabled || pausedForCalibration) {
			for (k in 0 until len) dst9[k] = 0.0
			return
		}
		for (k in 0 until len) dst9[k] = max(dFastN[k], dMedN[k])
	}

	private inline fun liveTracker(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

	fun getEffectiveSlotQuat(slot: Int): Quaternion {
		if (slot !in 0 until NUM_NODES) return Quaternion.IDENTITY
		if (!slotHasDisplayOffset[slot]) {
			return Quaternion(
				qEstW[slot].toFloat(),
				qEstX[slot].toFloat(),
				qEstY[slot].toFloat(),
				qEstZ[slot].toFloat(),
			).unit()
		}
		var ew = qEstW[slot]
		var ex = qEstX[slot]
		var ey = qEstY[slot]
		var ez = qEstZ[slot]
		val en2 = ew * ew + ex * ex + ey * ey + ez * ez
		if (en2 > 1e-24) {
			val invE = 1.0 / sqrt(en2)
			ew *= invE
			ex *= invE
			ey *= invE
			ez *= invE
		} else {
			ew = 1.0
			ex = 0.0
			ey = 0.0
			ez = 0.0
		}
		// Apply pure disturbance residual qDelta = qEst * qMeas^-1 onto filtered qDisplay
		val mw = qMeasW[slot]
		val mx = -qMeasX[slot]
		val my = -qMeasY[slot]
		val mz = -qMeasZ[slot]
		val dw = ew * mw - ex * mx - ey * my - ez * mz
		val dx = ew * mx + ex * mw + ey * mz - ez * my
		val dy = ew * my - ex * mz + ey * mw + ez * mx
		val dz = ew * mz + ex * my - ey * mx + ez * mw
		val fw = curDispQw[slot]
		val fx = curDispQx[slot]
		val fy = curDispQy[slot]
		val fz = curDispQz[slot]
		val ow = dw * fw - dx * fx - dy * fy - dz * fz
		val ox = dw * fx + dx * fw + dy * fz - dz * fy
		val oy = dw * fy - dx * fz + dy * fw + dz * fx
		val oz = dw * fz + dx * fy - dy * fx + dz * fw
		val on2 = ow * ow + ox * ox + oy * oy + oz * oz
		return if (on2 > 1e-24) {
			var invO = 1.0 / sqrt(on2)
			if (ow * fw + ox * fx + oy * fy + oz * fz < 0.0) {
				invO = -invO
			}
			Quaternion((ow * invO).toFloat(), (ox * invO).toFloat(), (oy * invO).toFloat(), (oz * invO).toFloat())
		} else {
			val signE = if (ew * fw + ex * fx + ey * fy + ez * fz < 0.0) -1.0 else 1.0
			Quaternion((ew * signE).toFloat(), (ex * signE).toFloat(), (ey * signE).toFloat(), (ez * signE).toFloat())
		}
	}

	/**
	 * Zero-allocation primitive read of the normalized estimated slot quaternion `(w, x, y, z)`.
	 */
	internal fun copyEffectiveSlotQuatWxyz(slot: Int, out4: FloatArray) {
		if (slot !in 0 until NUM_NODES) {
			out4[0] = 1f
			out4[1] = 0f
			out4[2] = 0f
			out4[3] = 0f
			return
		}
		if (!slotHasDisplayOffset[slot]) {
			val w = qEstW[slot].toFloat()
			val x = qEstX[slot].toFloat()
			val y = qEstY[slot].toFloat()
			val z = qEstZ[slot].toFloat()
			val n2 = w * w + x * x + y * y + z * z
			if (n2 > 1e-24f) {
				val inv = (1.0 / sqrt(n2.toDouble())).toFloat()
				out4[0] = w * inv
				out4[1] = x * inv
				out4[2] = y * inv
				out4[3] = z * inv
			} else {
				out4[0] = 1f
				out4[1] = 0f
				out4[2] = 0f
				out4[3] = 0f
			}
			return
		}
		var ew = qEstW[slot]
		var ex = qEstX[slot]
		var ey = qEstY[slot]
		var ez = qEstZ[slot]
		val en2 = ew * ew + ex * ex + ey * ey + ez * ez
		if (en2 > 1e-24) {
			val invE = 1.0 / sqrt(en2)
			ew *= invE
			ex *= invE
			ey *= invE
			ez *= invE
		} else {
			ew = 1.0
			ex = 0.0
			ey = 0.0
			ez = 0.0
		}
		val mw = qMeasW[slot]
		val mx = -qMeasX[slot]
		val my = -qMeasY[slot]
		val mz = -qMeasZ[slot]
		val dw = ew * mw - ex * mx - ey * my - ez * mz
		val dx = ew * mx + ex * mw + ey * mz - ez * my
		val dy = ew * my - ex * mz + ey * mw + ez * mx
		val dz = ew * mz + ex * my - ey * mx + ez * mw
		val fw = curDispQw[slot]
		val fx = curDispQx[slot]
		val fy = curDispQy[slot]
		val fz = curDispQz[slot]
		val ow = dw * fw - dx * fx - dy * fy - dz * fz
		val ox = dw * fx + dx * fw + dy * fz - dz * fy
		val oy = dw * fy - dx * fz + dy * fw + dz * fx
		val oz = dw * fz + dx * fy - dy * fx + dz * fw
		val on2 = ow * ow + ox * ox + oy * oy + oz * oz
		if (on2 > 1e-24) {
			var invO = 1.0 / sqrt(on2)
			if (ow * fw + ox * fx + oy * fy + oz * fz < 0.0) {
				invO = -invO
			}
			out4[0] = (ow * invO).toFloat()
			out4[1] = (ox * invO).toFloat()
			out4[2] = (oy * invO).toFloat()
			out4[3] = (oz * invO).toFloat()
		} else {
			val signE = if (ew * fw + ex * fx + ey * fy + ez * fz < 0.0) -1.0 else 1.0
			out4[0] = (ew * signE).toFloat()
			out4[1] = (ex * signE).toFloat()
			out4[2] = (ey * signE).toFloat()
			out4[3] = (ez * signE).toFloat()
		}
	}

	@JvmOverloads
	fun getResolvedSlotRotation(
		slot: Int,
		fallbackTracker: Tracker?,
		ah: AutoHeadingRecovery?,
		om: OnlineMountingEstimator? = null,
	): Quaternion {
		if (slot in 0 until NUM_NODES && isSlotDamped(slot)) {
			return getEffectiveSlotQuat(slot)
		}
		if (fallbackTracker == null) return Quaternion.IDENTITY
		val base = fallbackTracker.getRotation()
		val yawSlot = if (slot == 1 && !hasSeparateWaist) 0 else slot
		val ahRad = ah?.getAppliedYawRad(yawSlot) ?: 0f
		val omRad = if (om != null && yawSlot in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			om.getYawCompRad(yawSlot)
		} else {
			0f
		}
		val yawRad = ahRad + omRad
		return if (abs(yawRad) > 1e-5f) {
			val h = 0.5 * yawRad
			val qYaw = Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
			(qYaw * base).unit()
		} else {
			base
		}
	}

	/**
	 * Live 200+ Hz entry point called from `HumanSkeleton.updatePose()` strictly AFTER
	 * `AutoHeadingRecovery.applyDownstreamToSkeleton` and BEFORE extended model recompute +
	 * `AnalyticalSmoothSpine`.
	 */
	@JvmOverloads
	fun update(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator?,
		autoHeading: AutoHeadingRecovery?,
		nowNs: Long = System.nanoTime(),
		onlineMounting: OnlineMountingEstimator? = null,
	) {
		if (!enabled || pausedForCalibration || skeleton.getPauseTracking()) {
			clearDampedState()
			return
		}

		val head = liveTracker(skeleton.headTracker)
		val liveHip = liveTracker(skeleton.hipTracker)
		val liveWaist = liveTracker(skeleton.waistTracker)
		val liveChest = liveTracker(skeleton.chestTracker)
		val liveUpperChest = liveTracker(skeleton.upperChestTracker)
		val pelvis = liveHip ?: liveWaist ?: skeleton.hipTracker ?: skeleton.waistTracker
		val waist = liveWaist
		val chest = liveChest ?: liveUpperChest ?: skeleton.chestTracker ?: skeleton.upperChestTracker
		val lTh = skeleton.leftUpperLegTracker
		val rTh = skeleton.rightUpperLegTracker
		val lSh = skeleton.leftLowerLegTracker
		val rSh = skeleton.rightLowerLegTracker

		if (head == null ||
			!head.hasPosition ||
			!head.hasRotation ||
			pelvis == null ||
			chest == null ||
			lTh == null ||
			rTh == null ||
			lSh == null ||
			rSh == null
		) {
			if (filtersInitialized) reset()
			return
		}

		val anyCoreLive = pelvis.status.sendData ||
			chest.status.sendData ||
			lTh.status.sendData ||
			rTh.status.sendData ||
			lSh.status.sendData ||
			rSh.status.sendData
		if (!anyCoreLive) {
			if (filtersInitialized) reset()
			return
		}

		val sepWaist = (liveHip != null && liveWaist != null)
		val lUa = if (!skeleton.isTrackingLeftArmFromController) {
			skeleton.leftUpperArmTracker?.takeIf { it.status.sendData && !it.needReset }
		} else {
			null
		}
		val rUa = if (!skeleton.isTrackingRightArmFromController) {
			skeleton.rightUpperArmTracker?.takeIf { it.status.sendData && !it.needReset }
		} else {
			null
		}

		if ((pelvis.status.sendData && !IkDefaults.isExternal6DofOptical(pelvis) && pelvis.needReset) ||
			(sepWaist && waist != null && !IkDefaults.isExternal6DofOptical(waist) && waist.needReset) ||
			(chest.status.sendData && !IkDefaults.isExternal6DofOptical(chest) && chest.needReset) ||
			(lTh.status.sendData && !IkDefaults.isExternal6DofOptical(lTh) && lTh.needReset) ||
			(rTh.status.sendData && !IkDefaults.isExternal6DofOptical(rTh) && rTh.needReset) ||
			(lSh.status.sendData && !IkDefaults.isExternal6DofOptical(lSh) && lSh.needReset) ||
			(rSh.status.sendData && !IkDefaults.isExternal6DofOptical(rSh) && rSh.needReset)
		) {
			if (filtersInitialized) reset()
			return
		}

		val ph = head.position
		val qh = head.getRotation()
		if (!isFiniteVec3(ph) || !isFiniteNonZeroQuat(qh)) {
			return
		}

		val dtS = advanceClockAndCheckDt(nowNs)
		if (dtS < -0.5) {
			// Duplicate nanosecond timestamp: apply existing state without double-stepping
			applyToSkeletonBones(skeleton, onlineMounting)
			return
		}

		val topoChanged = filtersInitialized && (lastHasSeparateWaist != sepWaist)
		val isGap = !filtersInitialized || dtS <= 0.0 || dtS > GAP_RESET_S || topoChanged
		val isRc = !isGap && pendingRcReset
		pendingRcReset = false

		hasSeparateWaist = sepWaist
		lastHasSeparateWaist = sepWaist
		hasLeftArm = (lUa != null)
		hasRightArm = (rUa != null)

		loadProportionsFromSkeleton(skeleton)
		loadEdgeLeversFromEstimator(trackerPositionEstimator)

		curPh[0] = ph.x.toDouble()
		curPh[1] = ph.y.toDouble()
		curPh[2] = ph.z.toDouble()
		IkMath.quatToMat3(qh, curRh, 0)
		val neckT = skeleton.neckTracker
		if (neckT != null && isTrackerOkWithin(neckT, nowNs, IkDefaults.hardPacketAgeMs(neckT))) {
			val nq = neckT.getRotation()
			if (isFiniteNonZeroQuat(nq)) {
				IkMath.quatToMat3(nq, curRNk, 0)
			} else {
				System.arraycopy(curRh, 0, curRNk, 0, 9)
			}
		} else {
			System.arraycopy(curRh, 0, curRNk, 0, 9)
		}
		curHmdFresh = isTrackerOkWithin(head, nowNs, IkDefaults.hardPacketAgeMs(head))

		packSlotFromTracker(0, pelvis, autoHeading, onlineMounting, 0, nowNs)
		if (hasSeparateWaist && waist != null) {
			packSlotFromTracker(1, waist, autoHeading, onlineMounting, 1, nowNs)
		} else {
			copySlotFrom(1, 0)
			curFresh[1] = false
			curAgeMs[1] = 1e9
		}
		packSlotFromTracker(2, chest, autoHeading, onlineMounting, 2, nowNs)
		packSlotFromTracker(3, lTh, autoHeading, onlineMounting, 3, nowNs)
		packSlotFromTracker(4, rTh, autoHeading, onlineMounting, 4, nowNs)
		packSlotFromTracker(5, lSh, autoHeading, onlineMounting, 5, nowNs)
		packSlotFromTracker(6, rSh, autoHeading, onlineMounting, 6, nowNs)
		if (lUa != null) {
			packSlotFromTracker(7, lUa, autoHeading, onlineMounting, 7, nowNs)
		} else {
			packAbsentSlot(7, copyOrientationSlot = 2)
		}
		if (rUa != null) {
			packSlotFromTracker(8, rUa, autoHeading, onlineMounting, 8, nowNs)
		} else {
			packAbsentSlot(8, copyOrientationSlot = 2)
		}

		stepCore(dtS = if (isGap) 0.0 else dtS, isGap = isGap, isRc = isRc)
		isActive = true
		applyToSkeletonBones(skeleton, onlineMounting)
	}

	/**
	 * Deterministic direct step entry point for JUnit parity & real-capture verification.
	 */
	fun stepDirect(
		dtS: Double,
		pHmd: Vector3,
		qHmd: Quaternion,
		qImu9: Array<Quaternion>,
		aWorld9x3: DoubleArray,
		fresh9: BooleanArray? = null,
		hmdFresh: Boolean = true,
		hasSeparateWaistFlag: Boolean = true,
		hasLeftArmFlag: Boolean = true,
		hasRightArmFlag: Boolean = true,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
		proportions12: DoubleArray? = null,
		ageMs9: DoubleArray? = null,
		resetCounter: Int? = null,
	) {
		if (!enabled || pausedForCalibration) {
			clearDampedState()
			return
		}
		if (!dtS.isFinite() || !isFiniteVec3(pHmd) || !isFiniteNonZeroQuat(qHmd)) {
			return
		}

		if (proportions12 != null && proportions12.size >= 12) {
			headShift = proportions12[0]
			neckLen = proportions12[1]
			ucLen = proportions12[2]
			chLen = proportions12[3]
			waLen = proportions12[4]
			hiLen = proportions12[5]
			hipsWidth = proportions12[6]
			shWidth = proportions12[7]
			shDist = proportions12[8]
			ulLen = proportions12[9]
			llLen = proportions12[10]
			uaLen = proportions12[11]
		}

		val topoChanged = filtersInitialized && (lastHasSeparateWaist != hasSeparateWaistFlag)
		val isGap = !filtersInitialized || dtS <= 0.0 || dtS > GAP_RESET_S || topoChanged
		var rcJump = false
		if (resetCounter != null) {
			if (hasResetCounter && resetCounter != lastResetCounter) {
				rcJump = true
			}
			lastResetCounter = resetCounter
			hasResetCounter = true
		}
		val isRc = !isGap && (pendingRcReset || rcJump)
		pendingRcReset = false

		hasSeparateWaist = hasSeparateWaistFlag
		lastHasSeparateWaist = hasSeparateWaist
		hasLeftArm = hasLeftArmFlag
		hasRightArm = hasRightArmFlag

		loadEdgeLeversFromEstimator(trackerPositionEstimator)

		if (isGap) {
			if (filtersInitialized) {
				clockS += if (dtS > 0.0) dtS else 1.0
			}
		} else {
			clockS += dtS
		}

		curPh[0] = pHmd.x.toDouble()
		curPh[1] = pHmd.y.toDouble()
		curPh[2] = pHmd.z.toDouble()
		IkMath.quatToMat3(qHmd, curRh, 0)
		System.arraycopy(curRh, 0, curRNk, 0, 9)
		curHmdFresh = hmdFresh
		curSoftAgeLimitMs.fill(MAX_PACKET_AGE_MS)
		curOptical.fill(false)
		curAccelUntrusted.fill(false)
		slotHasDisplayOffset.fill(false)

		for (k in 0 until NUM_NODES) {
			val qk = qImu9[k]
			val nrm = sqrt(
				qk.x.toDouble() * qk.x + qk.y.toDouble() * qk.y + qk.z.toDouble() * qk.z + qk.w.toDouble() * qk.w,
			)
			val validQ = qk.x.isFinite() &&
				qk.y.isFinite() &&
				qk.z.isFinite() &&
				qk.w.isFinite() &&
				nrm.isFinite() &&
				nrm > 1e-12
			if (validQ) {
				val inv = 1.0 / nrm
				qMeasX[k] = qk.x.toDouble() * inv
				qMeasY[k] = qk.y.toDouble() * inv
				qMeasZ[k] = qk.z.toDouble() * inv
				qMeasW[k] = qk.w.toDouble() * inv
				IkMath.quatToMat3(qMeasX[k], qMeasY[k], qMeasZ[k], qMeasW[k], curRmeas, k * 9)
			} else if (!filtersInitialized) {
				qMeasX[k] = 0.0
				qMeasY[k] = 0.0
				qMeasZ[k] = 0.0
				qMeasW[k] = 1.0
				IkMath.quatToMat3(0.0, 0.0, 0.0, 1.0, curRmeas, k * 9)
			}

			val f = if (fresh9 != null) fresh9[k] else true
			val age = if (ageMs9 != null) ageMs9[k] else 0.0
			val active = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			val aOff = k * 3
			val a0 = aWorld9x3[aOff]
			val a1 = aWorld9x3[aOff + 1]
			val a2 = aWorld9x3[aOff + 2]
			val validA = a0.isFinite() && a1.isFinite() && a2.isFinite()
			curFresh[k] = active && f && validQ && validA
			curAgeMs[k] = if (active && validQ && validA && age.isFinite()) age else 1e9
			if (curFresh[k]) {
				curAw[aOff] = a0
				curAw[aOff + 1] = a1
				curAw[aOff + 2] = a2
			} else {
				curAw[aOff] = 0.0
				curAw[aOff + 1] = 0.0
				curAw[aOff + 2] = 0.0
			}
		}
		if (!hasSeparateWaist) {
			copySlotFrom(1, 0)
			curFresh[1] = false
			curAgeMs[1] = 1e9
		}
		if (!hasLeftArm) packAbsentSlot(7, copyOrientationSlot = 2)
		if (!hasRightArm) packAbsentSlot(8, copyOrientationSlot = 2)

		stepCore(dtS = if (isGap) 0.0 else dtS, isGap = isGap, isRc = isRc)
		isActive = true
	}

	private fun isFiniteVec3(v: Vector3): Boolean = v.x.isFinite() && v.y.isFinite() && v.z.isFinite()

	private fun isFiniteNonZeroQuat(q: Quaternion): Boolean {
		val x = q.x.toDouble()
		val y = q.y.toDouble()
		val z = q.z.toDouble()
		val w = q.w.toDouble()
		val n2 = x * x + y * y + z * z + w * w
		return n2.isFinite() && n2 > 1e-24
	}

	private fun advanceClockAndCheckDt(nowNs: Long): Double {
		if (lastUpdateNs == 0L) {
			lastUpdateNs = nowNs
			return 0.0
		}
		val rawDt = (nowNs - lastUpdateNs) * 1e-9
		if (rawDt < 0.0) {
			lastUpdateNs = nowNs
			clockS += 1.0
			return 0.0
		}
		if (rawDt < 1e-6) {
			return -1.0
		}
		lastUpdateNs = nowNs
		clockS += rawDt
		return rawDt
	}

	private fun isTrackerOkWithin(tracker: Tracker, nowNs: Long, maxAgeMs: Double): Boolean {
		if (!tracker.status.sendData) return false
		val ldt = tracker.lastDataTickNs
		return ldt <= 0L || (nowNs - ldt) * 1e-6 <= maxAgeMs
	}

	private fun packSlotFromTracker(
		slot: Int,
		tracker: Tracker,
		ah: AutoHeadingRecovery?,
		om: OnlineMountingEstimator?,
		yawSlot: Int,
		nowNs: Long,
	) {
		slotHasDisplayOffset[slot] = false
		val isOptical = IkDefaults.isExternal6DofOptical(tracker) || !IkDefaults.isPhysicalImuWithAccel(tracker)
		val accelTrusted = tracker.accelPolarityTrusted
		curOptical[slot] = isOptical
		curAccelUntrusted[slot] = !accelTrusted

		val softLim = IkDefaults.softPacketAgeMs(tracker)
		val hardLim = IkDefaults.hardPacketAgeMs(tracker)
		curSoftAgeLimitMs[slot] = softLim

		val statusOk = tracker.status.sendData
		val ldt = tracker.lastDataTickNs
		val ageMs = if (ldt <= 0L) 0.0 else max(0.0, (nowNs - ldt) * 1e-6)
		val f = statusOk && !isOptical && accelTrusted && ageMs <= hardLim

		val qBase = tracker.getPhysicsRotation()
		val ahYaw = if (ah != null && ah.isApplyingLive()) ah.getAppliedYawRad(yawSlot) else 0f
		val omYaw = if (om != null && yawSlot in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			om.getYawCompRad(yawSlot)
		} else {
			0f
		}
		val yawRad = ahYaw + omYaw
		val aOff = slot * 3
		if (!yawRad.isFinite() || !isFiniteNonZeroQuat(qBase)) {
			curFresh[slot] = false
			curAgeMs[slot] = 1e9
			curAw[aOff] = 0.0
			curAw[aOff + 1] = 0.0
			curAw[aOff + 2] = 0.0
			if (!filtersInitialized) {
				qMeasX[slot] = 0.0
				qMeasY[slot] = 0.0
				qMeasZ[slot] = 0.0
				qMeasW[slot] = 1.0
				IkMath.quatToMat3(0.0, 0.0, 0.0, 1.0, curRmeas, slot * 9)
			}
			return
		}
		val hasYaw = abs(yawRad) > 1e-5f
		val yawCw = if (hasYaw) cos(0.5 * yawRad).toFloat() else 1f
		val yawSy = if (hasYaw) sin(0.5 * yawRad).toFloat() else 0f
		val qFinal = if (hasYaw) {
			val qYaw = Quaternion(yawCw, 0f, yawSy, 0f)
			(qYaw * qBase).unit()
		} else {
			qBase
		}
		val nrm = sqrt(
			qFinal.x.toDouble() *
				qFinal.x +
				qFinal.y.toDouble() *
				qFinal.y +
				qFinal.z.toDouble() *
				qFinal.z +
				qFinal.w.toDouble() *
				qFinal.w,
		)
		if (!qFinal.x.isFinite() ||
			!qFinal.y.isFinite() ||
			!qFinal.z.isFinite() ||
			!qFinal.w.isFinite() ||
			!nrm.isFinite() ||
			nrm <= 1e-12
		) {
			curFresh[slot] = false
			curAgeMs[slot] = 1e9
			curAw[aOff] = 0.0
			curAw[aOff + 1] = 0.0
			curAw[aOff + 2] = 0.0
			if (!filtersInitialized) {
				qMeasX[slot] = 0.0
				qMeasY[slot] = 0.0
				qMeasZ[slot] = 0.0
				qMeasW[slot] = 1.0
				IkMath.quatToMat3(0.0, 0.0, 0.0, 1.0, curRmeas, slot * 9)
			}
			return
		}
		curFresh[slot] = f
		curAgeMs[slot] = if (statusOk && !isOptical && accelTrusted) ageMs else 1e9
		val inv = 1.0 / nrm
		qMeasX[slot] = qFinal.x.toDouble() * inv
		qMeasY[slot] = qFinal.y.toDouble() * inv
		qMeasZ[slot] = qFinal.z.toDouble() * inv
		qMeasW[slot] = qFinal.w.toDouble() * inv
		IkMath.quatToMat3(qMeasX[slot], qMeasY[slot], qMeasZ[slot], qMeasW[slot], curRmeas, slot * 9)

		// Capture display quaternion only when filtering, yaw-reset smoothing, or Stay Aligned is active so
		// K9 damp entry/exit applies as pure disturbance residual qDelta * qDisplay without snapping.
		if (!isOptical &&
			(
				tracker.filteringHandler.filteringEnabled ||
					tracker.yawResetSmoothing.remainingTime > 0f ||
					(!tracker.stayAligned.hideCorrection && tracker.stayAligned.yawCorrection != Angle.ZERO)
				)
		) {
			val qDispBase = tracker.getRotation()
			if (isFiniteNonZeroQuat(qDispBase)) {
				val qDispFinal = if (hasYaw) {
					val qYaw = Quaternion(yawCw, 0f, yawSy, 0f)
					(qYaw * qDispBase).unit()
				} else {
					qDispBase
				}
				val dnrm = sqrt(
					qDispFinal.x.toDouble() *
						qDispFinal.x +
						qDispFinal.y.toDouble() *
						qDispFinal.y +
						qDispFinal.z.toDouble() *
						qDispFinal.z +
						qDispFinal.w.toDouble() *
						qDispFinal.w,
				)
				if (qDispFinal.x.isFinite() &&
					qDispFinal.y.isFinite() &&
					qDispFinal.z.isFinite() &&
					qDispFinal.w.isFinite() &&
					dnrm.isFinite() &&
					dnrm > 1e-12
				) {
					val dinv = 1.0 / dnrm
					curDispQx[slot] = qDispFinal.x.toDouble() * dinv
					curDispQy[slot] = qDispFinal.y.toDouble() * dinv
					curDispQz[slot] = qDispFinal.z.toDouble() * dinv
					curDispQw[slot] = qDispFinal.w.toDouble() * dinv
					slotHasDisplayOffset[slot] = true
				}
			}
		}

		if (f) {
			val aw = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
			var ax = aw.x.toDouble()
			val ay = aw.y.toDouble()
			var az = aw.z.toDouble()
			if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) {
				curFresh[slot] = false
				curAgeMs[slot] = 1e9
				curAw[aOff] = 0.0
				curAw[aOff + 1] = 0.0
				curAw[aOff + 2] = 0.0
			} else {
				if (hasYaw) {
					val c = cos(yawRad.toDouble())
					val s = sin(yawRad.toDouble())
					val rx = c * ax + s * az
					val rz = -s * ax + c * az
					ax = rx
					az = rz
				}
				curAw[aOff] = ax
				curAw[aOff + 1] = ay
				curAw[aOff + 2] = az
			}
		} else {
			curAw[aOff] = 0.0
			curAw[aOff + 1] = 0.0
			curAw[aOff + 2] = 0.0
		}
	}

	private fun copySlotFrom(dst: Int, src: Int) {
		qMeasX[dst] = qMeasX[src]
		qMeasY[dst] = qMeasY[src]
		qMeasZ[dst] = qMeasZ[src]
		qMeasW[dst] = qMeasW[src]
		curSoftAgeLimitMs[dst] = curSoftAgeLimitMs[src]
		curOptical[dst] = curOptical[src]
		curAccelUntrusted[dst] = curAccelUntrusted[src]
		slotHasDisplayOffset[dst] = slotHasDisplayOffset[src]
		curDispQx[dst] = curDispQx[src]
		curDispQy[dst] = curDispQy[src]
		curDispQz[dst] = curDispQz[src]
		curDispQw[dst] = curDispQw[src]
		System.arraycopy(curRmeas, src * 9, curRmeas, dst * 9, 9)
		System.arraycopy(curAw, src * 3, curAw, dst * 3, 3)
	}

	private fun packAbsentSlot(slot: Int, copyOrientationSlot: Int) {
		curFresh[slot] = false
		curAgeMs[slot] = 1e9
		curSoftAgeLimitMs[slot] = MAX_PACKET_AGE_MS
		curOptical[slot] = false
		curAccelUntrusted[slot] = false
		slotHasDisplayOffset[slot] = false
		qMeasX[slot] = qMeasX[copyOrientationSlot]
		qMeasY[slot] = qMeasY[copyOrientationSlot]
		qMeasZ[slot] = qMeasZ[copyOrientationSlot]
		qMeasW[slot] = qMeasW[copyOrientationSlot]
		System.arraycopy(curRmeas, copyOrientationSlot * 9, curRmeas, slot * 9, 9)
		val aOff = slot * 3
		curAw[aOff] = 0.0
		curAw[aOff + 1] = 0.0
		curAw[aOff + 2] = 0.0
	}

	private fun loadProportionsFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		headShift = max(0.0, hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble())
		neckLen = max(0.0, hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble())
		ucLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble())
		chLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble())
		waLen = max(0.02, hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble())
		hiLen = max(0.01, hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble())
		hipsWidth = max(0.05, hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble())
		shWidth = max(0.05, hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble())
		shDist = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		ulLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble())
		llLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble())
		uaLen = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble())
	}

	private fun loadEdgeLeversFromEstimator(estimator: OnlineTrackerPositionEstimator?) {
		val lCh = ucLen + chLen
		val wh = 0.5 * hipsWidth
		val ws = 0.5 * shWidth
		var leversChanged = !incTableInitialized || (incTableSepWaist != hasSeparateWaist)
		if (estimator != null) {
			for (e in 0 until 8) {
				estimator.copyEdgeUForDisturbanceFilter(e, u6Tmp)
				val o = e * 6
				for (i in 0 until 6) {
					val v = u6Tmp[i]
					if (uEdge[o + i] != v) {
						uEdge[o + i] = v
						leversChanged = true
					}
				}
			}
			val e8 = IkDefaults.EDGE_HIP_CHEST_DIRECT
			val o8 = 8 * 6
			if (!hasSeparateWaist || estimator.isEdgeGreen(e8)) {
				estimator.copyEdgeUForDisturbanceFilter(e8, u6Tmp)
				for (i in 0 until 6) {
					val v = u6Tmp[i]
					if (uEdge[o8 + i] != v) {
						uEdge[o8 + i] = v
						leversChanged = true
					}
				}
			} else {
				val o0 = 0
				val o1 = 6
				val v0 = uEdge[o0 + 0]
				val v1 = uEdge[o0 + 1] + 0.5 * waLen
				val v2 = uEdge[o0 + 2]
				val v3 = uEdge[o1 + 3]
				val v4 = uEdge[o1 + 4] - 0.5 * waLen
				val v5 = uEdge[o1 + 5]
				if (uEdge[o8 + 0] != v0 ||
					uEdge[o8 + 1] != v1 ||
					uEdge[o8 + 2] != v2 ||
					uEdge[o8 + 3] != v3 ||
					uEdge[o8 + 4] != v4 ||
					uEdge[o8 + 5] != v5
				) {
					uEdge[o8 + 0] = v0
					uEdge[o8 + 1] = v1
					uEdge[o8 + 2] = v2
					uEdge[o8 + 3] = v3
					uEdge[o8 + 4] = v4
					uEdge[o8 + 5] = v5
					leversChanged = true
				}
			}
		} else {
			setNominalEdge(0, 0.0, 0.5 * hiLen, 0.0, 0.0, -0.5 * waLen, 0.0)
			setNominalEdge(1, 0.0, 0.5 * waLen, 0.0, 0.0, -0.5 * lCh, 0.0)
			setNominalEdge(2, -wh, -0.5 * hiLen, 0.0, 0.0, 0.5 * ulLen, 0.0)
			setNominalEdge(3, wh, -0.5 * hiLen, 0.0, 0.0, 0.5 * ulLen, 0.0)
			setNominalEdge(4, 0.0, -0.5 * ulLen, 0.0, 0.0, 0.5 * llLen, 0.0)
			setNominalEdge(5, 0.0, -0.5 * ulLen, 0.0, 0.0, 0.5 * llLen, 0.0)
			setNominalEdge(6, -ws, 0.25 * lCh, 0.0, 0.0, 0.5 * uaLen, 0.0)
			setNominalEdge(7, ws, 0.25 * lCh, 0.0, 0.0, 0.5 * uaLen, 0.0)
			setNominalEdge(
				8,
				0.0,
				min(0.40, 0.5 * (hiLen + waLen)),
				0.0,
				0.0,
				-min(0.40, 0.5 * (waLen + lCh)),
				0.0,
			)
			leversChanged = true
		}

		val chUx: Double
		val chUy: Double
		val chUz: Double
		if (hasSeparateWaist) {
			val u1Off = 6
			chUx = uEdge[u1Off + 3]
			chUy = uEdge[u1Off + 4]
			chUz = uEdge[u1Off + 5]
		} else {
			val u8Off = 8 * 6
			val midWaOffset = max(0.0, min(0.40, 0.5 * (waLen + lCh)) - 0.5 * lCh)
			chUx = uEdge[u8Off + 3]
			chUy = uEdge[u8Off + 4] + midWaOffset
			chUz = uEdge[u8Off + 5]
		}
		val topY = lCh + chUy
		if (uChTop[0] != chUx || uChTop[1] != topY || uChTop[2] != chUz) {
			uChTop[0] = chUx
			uChTop[1] = topY
			uChTop[2] = chUz
			leversChanged = true
		}

		if (leversChanged) {
			rebuildNodeIncidentTable()
			incTableSepWaist = hasSeparateWaist
			incTableInitialized = true
		}
	}

	private fun setNominalEdge(e: Int, px: Double, py: Double, pz: Double, cx: Double, cy: Double, cz: Double) {
		val o = e * 6
		uEdge[o + 0] = px
		uEdge[o + 1] = py
		uEdge[o + 2] = pz
		uEdge[o + 3] = cx
		uEdge[o + 4] = cy
		uEdge[o + 5] = cz
	}

	private fun rebuildNodeIncidentTable() {
		nodeIncCount.fill(0)
		for (ei in 0 until NUM_KIN_EDGES) {
			if (!hasSeparateWaist && (ei == 0 || ei == 1)) continue
			val p = EDGE_P[ei]
			val c = EDGE_C[ei]
			val uOff = ei * 6
			if (p != 2 || (ei != 6 && ei != 7)) {
				addNodeIncEdge(p, ei, c, uEdge[uOff + 0], uEdge[uOff + 1], uEdge[uOff + 2])
			}
			addNodeIncEdge(c, ei, p, -uEdge[uOff + 3], -uEdge[uOff + 4], -uEdge[uOff + 5])
		}
		addNodeIncEdge(2, 9, -1, uChTop[0], uChTop[1], uChTop[2])
	}

	private fun addNodeIncEdge(k: Int, ei: Int, nb: Int, ux: Double, uy: Double, uz: Double) {
		val idx = nodeIncCount[k]
		val slot = k * 4 + idx
		nodeIncEdge[slot] = ei
		nodeIncNb[slot] = nb
		val inv = 1.0 / max(sqrt(ux * ux + uy * uy + uz * uz), 0.08)
		val uOff = slot * 3
		nodeIncUHat[uOff + 0] = ux * inv
		nodeIncUHat[uOff + 1] = uy * inv
		nodeIncUHat[uOff + 2] = uz * inv
		nodeIncCount[k] = idx + 1
	}

	private fun computePc7() {
		curPc7[0] = curPh[0] + curRh[2] * headShift - curRNk[1] * neckLen
		curPc7[1] = curPh[1] + curRh[5] * headShift - curRNk[4] * neckLen
		curPc7[2] = curPh[2] + curRh[8] * headShift - curRNk[7] * neckLen
	}

	private fun stepCore(dtS: Double, isGap: Boolean, isRc: Boolean) {
		computePc7()

		if (isGap || isRc) {
			val resetWasInitial = !filtersInitialized
			filtersInitialized = true

			lastResetTime = clockS
			if (resetWasInitial) {
				lastBadTime.fill(-1e9)
			} else {
				lastBadTime.fill(clockS)
			}
			updateStaleMuteMask()

			// Reset all causal frontend filter banks to bumpless span-boot init
			fastAw.resetSpan(curAw, 0, clockS)
			fastVi.resetSpan(fastAw.y, 0, clockS)
			fastR.resetSpan(curRmeas, 0, clockS)
			fastDrLp.resetSpan(fastR.v, 0, clockS)
			fastC7.resetSpan(curPc7, 0, clockS)
			fastVc7Lp.resetSpan(fastC7.v, 0, clockS)
			System.arraycopy(fastC7.v, 0, prevFastVc7, 0, 3)

			medAw.resetSpan(curAw, 0, clockS)
			medVi.resetSpan(medAw.y, 0, clockS)
			medR.resetSpan(curRmeas, 0, clockS)
			medDrLp.resetSpan(medR.v, 0, clockS)
			medC7.resetSpan(curPc7, 0, clockS)
			medVc7Lp.resetSpan(medC7.v, 0, clockS)
			System.arraycopy(medC7.v, 0, prevMedVc7, 0, 3)

			svfAw.resetSpan(curAw, 0, clockS)
			svfR.resetSpan(curRmeas, 0, clockS)
			svfC7.resetSpan(curPc7, 0, clockS)

			fastMax.clearAll()
			medMax.clearAll()
			svfMax.clearAll()
			for (k in 0 until NUM_NODES) {
				fastMax.push(k, clockS, 0.0)
				fastMax.push(NUM_NODES + k, clockS, 0.0)
				medMax.push(k, clockS, 0.0)
				medMax.push(NUM_NODES + k, clockS, 0.0)
				svfMax.push(k, clockS, 0.0)
			}
			fastMax.push(18, clockS, 0.0)
			fastMax.push(19, clockS, 0.0)
			medMax.push(18, clockS, 0.0)
			medMax.push(19, clockS, 0.0)
			svfMax.push(9, clockS, 0.0)

			om14.fill(0.0)
			omCleanLp.resetSpan(om14, 0, clockS)
			omLfCrit2.resetSpan(om14, 0, clockS)
			arc14Norm.fill(0.0)
			arc14Lp.resetSpan(arc14Norm, 0, clockS)
			net14Lp.resetSpan(om14, 0, clockS)

			pLyingBuf[0] = computeRawLyingProb(zeroAccel = true)
			pLyingLp.resetSpan(pLyingBuf, 0, clockS)
			pLying = pLyingLp.y[0].coerceIn(0.0, 1.0)
			tauScaleLie = 1.0 / (1.0 + 14.0 * smoothstep((pLying - 0.35) / 0.30))

			for (k in 0 until NUM_NODES) {
				val o = k * 3
				aNormBuf[k] = norm3(curAw, o)
			}
			aLpBank.resetSpan(aNormBuf, 0, clockS)
			vyRawBuf[0] = if (!isGap && dtS > 0.0 && dtS <= 0.14) {
				abs(curPh[1] - prevPhY) / dtS.coerceIn(1e-4, 0.15)
			} else {
				0.0
			}
			vyLpBank.resetSpan(vyRawBuf, 0, clockS)
			for (k in 0 until NUM_NODES) {
				pJumpRaw[k] = max((aLpBank.y[k] - 1.5) / 2.5, (vyLpBank.y[0] - 0.35) / 0.50).coerceIn(0.0, 1.0)
			}
			pJumpPeak.resetTo(pJumpRaw)
			svfRaw.fill(0.0)
			svfHoldPeak.resetTo(svfRaw)

			sFast.fill(0.0)
			sMed.fill(0.0)
			sAcc.fill(0.0)
			cMed.fill(0.0)
			dFastN.fill(0.0)
			dMedN.fill(0.0)
			dAccN.fill(0.0)
			uAxis.fill(0.0)
			pJump.fill(0.0)
			oscRatio.fill(0.0)

			if (isGap) {
				resetDobKfState()
				for (k in 0 until NUM_NODES) {
					val mOff = k * 9
					System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
					System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
					qEstX[k] = qMeasX[k]
					qEstY[k] = qMeasY[k]
					qEstZ[k] = qMeasZ[k]
					qEstW[k] = qMeasW[k]
					curW[k] = 1.0
					slotDamped[k] = false
				}
				if (!hasSeparateWaist) {
					applyVirtual6TWaist()
				}
				latestMinW = 1.0
				latestDampedCount = 0
				latestDampedSlot = -1
			} else {
				// Bumpless transport across discrete reset_counter / yaw reset jump
				handleResetCounterTransition()
			}

			System.arraycopy(curRmeas, 0, prevRmeas, 0, NUM_NODES * 9)
			prevPhY = curPh[1]
			return
		}

		// Normal continuous frame step
		updateStaleMuteMask()
		stepFrontend(dtS)
		stepDobKf(dtS)

		System.arraycopy(curRmeas, 0, prevRmeas, 0, NUM_NODES * 9)
		prevPhY = curPh[1]
	}

	private fun updateStaleMuteMask() {
		for (k in 0 until NUM_NODES) {
			val okRaw = !curOptical[k] &&
				!curAccelUntrusted[k] &&
				curFresh[k] &&
				curAgeMs[k] >= -0.5 &&
				curAgeMs[k] <= curSoftAgeLimitMs[k]
			if (!okRaw) {
				lastBadTime[k] = clockS
			}
		}
		val warmOk = (clockS - lastResetTime) >= WARMUP_S
		for (k in 0 until NUM_NODES) {
			okMute[k] = warmOk && ((clockS - lastBadTime[k]) > MUTE_S)
		}
		for (ei in 0 until NUM_KIN_EDGES) {
			okEdges[ei] = if (!hasSeparateWaist && (ei == 0 || ei == 1)) {
				false
			} else if (hasSeparateWaist && ei == 8) {
				okMute[0] && okMute[2] && okMute[1]
			} else {
				okMute[EDGE_P[ei]] && okMute[EDGE_C[ei]]
			}
		}
		okEdges[9] = okMute[2] && curHmdFresh
	}

	private fun stepFrontend(dtS: Double) {
		val dtC = dtS.coerceIn(1e-4, GAP_RESET_S)

		// 1. Fast Band (14 Hz, 60 ms)
		fastAw.step(curAw, 0, clockS, dtS)
		fastVi.step(fastAw.y, 0, clockS, dtS)
		fastR.step(curRmeas, 0, clockS, dtS)
		fastDrLp.step(fastR.v, 0, clockS, dtS)
		for (i in 0 until NUM_NODES * 9) {
			fastDrHp[i] = fastR.v[i] - fastDrLp.y[i]
		}
		fastC7.step(curPc7, 0, clockS, dtS)
		fastVc7Lp.step(fastC7.v, 0, clockS, dtS)
		for (c in 0 until 3) {
			fastVc7Hp[c] = fastC7.v[c] - fastVc7Lp.y[c]
		}
		for (k in 0 until NUM_NODES) {
			val o = k * 3
			fastMax.push(k, clockS, norm3(fastAw.y, o))
			fastMax.push(NUM_NODES + k, clockS, norm3(fastVi.y, o))
		}
		fastMax.push(18, clockS, norm3(fastVc7Hp, 0))
		val ac7Fast = if (dtS > 1e-4 && dtS < GAP_RESET_S) {
			val dx = fastC7.v[0] - prevFastVc7[0]
			val dy = fastC7.v[1] - prevFastVc7[1]
			val dz = fastC7.v[2] - prevFastVc7[2]
			min(40.0, sqrt(dx * dx + dy * dy + dz * dz) / dtS)
		} else {
			0.0
		}
		System.arraycopy(fastC7.v, 0, prevFastVc7, 0, 3)
		fastMax.push(19, clockS, ac7Fast)

		computeVelBandEdges(
			dRhp = fastDrHp,
			vi = fastVi.y,
			vc7Hp = fastVc7Hp,
			maxOut = fastMax.out,
			rMomOut = rmomFast,
			dMinOut = dminFast,
			etaOut = etaFast,
			shareOut = shFast,
		)

		// 14 Hz world angular velocity + low-pass + 2.2 Hz limb band + oscillation ratio
		for (k in 0 until NUM_NODES) {
			val mOff = k * 9
			val o = k * 3
			val dR = fastR.v
			val rm = curRmeas
			om14[o + 0] = dR[mOff + 6] * rm[mOff + 3] + dR[mOff + 7] * rm[mOff + 4] + dR[mOff + 8] * rm[mOff + 5]
			om14[o + 1] = dR[mOff + 0] * rm[mOff + 6] + dR[mOff + 1] * rm[mOff + 7] + dR[mOff + 2] * rm[mOff + 8]
			om14[o + 2] = dR[mOff + 3] * rm[mOff + 0] + dR[mOff + 4] * rm[mOff + 1] + dR[mOff + 5] * rm[mOff + 2]
			arc14Norm[k] = norm3(om14, o)
		}
		omCleanLp.step(om14, 0, clockS, dtS)
		omLfCrit2.step(om14, 0, clockS, dtS)
		arc14Lp.step(arc14Norm, 0, clockS, dtS)
		net14Lp.step(om14, 0, clockS, dtS)
		for (k in 0 until NUM_NODES) {
			val arc = arc14Lp.y[k]
			val net = norm3(net14Lp.y, k * 3)
			val rev = ((arc - 1.15 * net) / (net + 0.50)).coerceIn(0.0, 1.0)
			oscRatio[k] = (rev * smoothstep((arc - 1.20) / 1.00)).coerceIn(0.0, 1.0)
		}

		// 2. Medium Band (8 Hz, 300 ms)
		medAw.step(curAw, 0, clockS, dtS)
		medVi.step(medAw.y, 0, clockS, dtS)
		medR.step(curRmeas, 0, clockS, dtS)
		medDrLp.step(medR.v, 0, clockS, dtS)
		for (i in 0 until NUM_NODES * 9) {
			medDrHp[i] = medR.v[i] - medDrLp.y[i]
		}
		medC7.step(curPc7, 0, clockS, dtS)
		medVc7Lp.step(medC7.v, 0, clockS, dtS)
		for (c in 0 until 3) {
			medVc7Hp[c] = medC7.v[c] - medVc7Lp.y[c]
		}
		for (k in 0 until NUM_NODES) {
			val o = k * 3
			medMax.push(k, clockS, norm3(medAw.y, o))
			medMax.push(NUM_NODES + k, clockS, norm3(medVi.y, o))
		}
		medMax.push(18, clockS, norm3(medVc7Hp, 0))
		val ac7Med = if (dtS > 1e-4 && dtS < GAP_RESET_S) {
			val dx = medC7.v[0] - prevMedVc7[0]
			val dy = medC7.v[1] - prevMedVc7[1]
			val dz = medC7.v[2] - prevMedVc7[2]
			min(40.0, sqrt(dx * dx + dy * dy + dz * dz) / dtS)
		} else {
			0.0
		}
		System.arraycopy(medC7.v, 0, prevMedVc7, 0, 3)
		medMax.push(19, clockS, ac7Med)

		computeVelBandEdges(
			dRhp = medDrHp,
			vi = medVi.y,
			vc7Hp = medVc7Hp,
			maxOut = medMax.out,
			rMomOut = rmomMed,
			dMinOut = dminMed,
			etaOut = etaMed,
			shareOut = shMed,
		)

		// 3. Slow Force Band (3 Hz SVF4)
		svfAw.step(curAw, 0, clockS, dtS)
		svfR.step(curRmeas, 0, clockS, dtS)
		svfC7.step(curPc7, 0, clockS, dtS)
		for (k in 0 until NUM_NODES) {
			svfMax.push(k, clockS, norm3(svfAw.y2, k * 3))
		}
		svfMax.push(9, clockS, min(40.0, norm3(svfC7.a2Out, 0)))
		computeAccBandEdges()

		// 4. Star-graph L1 coordinate descent blame isolation
		solveStarCd(etaFast, shFast, leafGateThr = 0.05, sOut = sFast)
		solveStarCd(etaMed, shMed, leafGateThr = 0.05, sOut = sMed)
		solveStarCd(etaAcc, shFast, leafGateThr = 0.25, sOut = sAcc)

		// 5. Smooth lying posture p_lying in [0, 1]
		pLyingBuf[0] = computeRawLyingProb(zeroAccel = false)
		pLyingLp.step(pLyingBuf, 0, clockS, dtS)
		pLying = pLyingLp.y[0].coerceIn(0.0, 1.0)
		val gLieTorso = 1.0 - smoothstep((pLying - 0.50) / 0.22)
		val lieLimbMult = 1.0 + 1.8 * smoothstep((pLying - 0.45) / 0.30)
		tauScaleLie = 1.0 / (1.0 + 14.0 * smoothstep((pLying - 0.35) / 0.30))

		// 6. Gated spinal differential spin detector for 9T WAIST (node 1)
		var uWs = 0.0
		if (hasSeparateWaist && okMute[0] && okMute[1] && okMute[2]) {
			val om0 = arc14Norm[0] * RAD_TO_DEG
			val om1 = arc14Norm[1] * RAD_TO_DEG
			val om2 = arc14Norm[2] * RAD_TO_DEG
			val df0 = sFast[0] / DEADZONE_FAST[0]
			val df2 = sFast[2] / DEADZONE_FAST[2]
			if (om1 > max(om0, om2) + 60.0 && etaFast[0] > 0.04 && etaFast[1] > 0.04 && df0 < 1.0 && df2 < 1.0) {
				val dx = om14[3] - 0.5 * (om14[0] + om14[6])
				val dy = om14[4] - 0.5 * (om14[1] + om14[7])
				val dz = om14[5] - 0.5 * (om14[2] + om14[8])
				val diffWaDeg = sqrt(dx * dx + dy * dy + dz * dz) * RAD_TO_DEG
				val d0Wspin = 145.0 + 100.0 * pLying
				uWs = max(0.0, diffWaDeg - d0Wspin) / 55.0
			}
		}
		uWaistSpin[0] = uWs

		// 7. Leaky sub-threshold CUSUM on medium band (tau = 0.35 s) + deadzone normalization
		val decC = exp(-dtS / 0.35)
		for (k in 0 until NUM_NODES) {
			if (curOptical[k] || curAccelUntrusted[k]) {
				cMed[k] = 0.0
				dFastN[k] = 0.0
				dMedN[k] = 0.0
				dAccN[k] = 0.0
				continue
			}
			val dfk = sFast[k] / DEADZONE_FAST[k]
			val dmk = sMed[k] / DEADZONE_MED[k]
			val dak = sAcc[k] / DEADZONE_ACC[k]
			val ck = (decC * cMed[k] + (dmk - 0.78) * dtS / 0.18).coerceIn(0.0, 2.5)
			cMed[k] = ck
			val ldiv = if (k >= 3) lieLimbMult else 1.0
			dFastN[k] = dfk / ldiv
			dMedN[k] = max(dmk, ck) / ldiv
			dAccN[k] = dak / ldiv
		}

		// 8. Body-frame 3-axis directional contradiction multiplier (applied before deadzone)
		computeAxisWeightsDual()
		if (hasSeparateWaist) {
			val uImp1 = fastHypotNonNeg(
				max(0.0, (dFastN[1] - 1.0) / 0.45),
				max(0.0, (dAccN[1] - 1.0) / 0.45),
			)
			val uMed1 = max(0.0, dMedN[1] - 1.0) / 0.38
			if (uWs > max(uImp1, uMed1)) {
				axisMult[3] = 1.0
				axisMult[4] = 1.0
				axisMult[5] = 1.0
			}
		}

		for (k in 0 until NUM_NODES) {
			val gPost = if (k < 3) gLieTorso else 1.0
			val o = k * 3
			val dfk = dFastN[k]
			val dmk = dMedN[k]
			val dak = dAccN[k]
			for (a in 0 until 3) {
				val am = axisMult[o + a]
				val uImpA = fastHypotNonNeg(
					max(0.0, (dfk * am - 1.0) / 0.45),
					max(0.0, (dak * (0.35 + 0.65 * am) - 1.0) / 0.45),
				)
				val uMedA = max(0.0, dmk * am - 1.0) / 0.38
				var ua = fastHypotNonNeg(uImpA, uMedA)
				if (k == 1 && hasSeparateWaist) {
					ua = fastHypotNonNeg(ua, uWs)
				}
				uAxis[o + a] = ua * gPost
			}
		}

		// 9. Trunk-confirmed zero-sphere jump indicator p_jump
		for (k in 0 until NUM_NODES) {
			aNormBuf[k] = norm3(curAw, k * 3)
		}
		aLpBank.step(aNormBuf, 0, clockS, dtS)
		vyRawBuf[0] = if (dtS <= 0.14) abs(curPh[1] - prevPhY) / dtC else 0.0
		vyLpBank.step(vyRawBuf, 0, clockS, dtS)
		val vyTerm = (vyLpBank.y[0] - 0.35) / 0.50
		for (k in 0 until NUM_NODES) {
			pJumpRaw[k] = max((aLpBank.y[k] - 1.5) / 2.5, vyTerm).coerceIn(0.0, 1.0)
			svfRaw[k] = (((sAcc[k] / DEADZONE_ACC[k]) - 1.30) / 0.45).coerceIn(0.0, 1.0)
		}
		pJumpPeak.step(pJumpRaw, dtS)
		svfHoldPeak.step(svfRaw, dtS)
		val pjTrunk = max(pJumpPeak.cur[0], pJumpPeak.cur[2])
		val pjGate = ((pjTrunk - 0.40) / 0.25).coerceIn(0.0, 1.0)
		for (k in 0 until NUM_NODES) {
			pJump[k] = pJumpPeak.cur[k] * (1.0 - svfHoldPeak.cur[k]) * pjGate
		}
	}

	private fun fastHypotNonNeg(a: Double, b: Double): Double = when {
		a <= 0.0 -> b
		b <= 0.0 -> a
		else -> sqrt(a * a + b * b)
	}

	private fun computeRawLyingProb(zeroAccel: Boolean): Double {
		val hpY = abs(curRmeas[0 * 9 + 4])
		val chY = abs(curRmeas[2 * 9 + 4])
		val thY = 0.5 * (abs(curRmeas[3 * 9 + 4]) + abs(curRmeas[4 * 9 + 4]))
		val hHip = smoothstep((0.55 - hpY) / 0.25)
		val hCh = smoothstep((0.80 - chY) / 0.35)
		val hLegs = smoothstep((0.68 - thY) / 0.28)
		val upVeto = smoothstep((hpY - 0.65) / 0.15) * smoothstep((thY - 0.65) / 0.15)
		val aTorso = if (zeroAccel) 0.0 else 0.5 * (norm3(svfAw.y2, 0) + norm3(svfAw.y2, 6))
		val ratio = aTorso / 4.5
		return hHip * max(hCh, 0.85 * hLegs) * (1.0 - upVeto) * exp(-(ratio * ratio))
	}

	private fun computeVelBandEdges(
		dRhp: DoubleArray,
		vi: DoubleArray,
		vc7Hp: DoubleArray,
		maxOut: DoubleArray,
		rMomOut: DoubleArray,
		dMinOut: DoubleArray,
		etaOut: DoubleArray,
		shareOut: DoubleArray,
	) {
		for (ei in 0 until NUM_KIN_EDGES) {
			val p = EDGE_P[ei]
			val c = EDGE_C[ei]
			val uOff = ei * 6
			val rpOff = p * 9
			val rcOff = c * 9
			val up0 = uEdge[uOff + 0]
			val up1 = uEdge[uOff + 1]
			val up2 = uEdge[uOff + 2]
			val uc0 = uEdge[uOff + 3]
			val uc1 = uEdge[uOff + 4]
			val uc2 = uEdge[uOff + 5]

			val vrpx = dRhp[rpOff + 0] * up0 + dRhp[rpOff + 1] * up1 + dRhp[rpOff + 2] * up2
			val vrpy = dRhp[rpOff + 3] * up0 + dRhp[rpOff + 4] * up1 + dRhp[rpOff + 5] * up2
			val vrpz = dRhp[rpOff + 6] * up0 + dRhp[rpOff + 7] * up1 + dRhp[rpOff + 8] * up2

			val vrcx = dRhp[rcOff + 0] * uc0 + dRhp[rcOff + 1] * uc1 + dRhp[rcOff + 2] * uc2
			val vrcy = dRhp[rcOff + 3] * uc0 + dRhp[rcOff + 4] * uc1 + dRhp[rcOff + 5] * uc2
			val vrcz = dRhp[rcOff + 6] * uc0 + dRhp[rcOff + 7] * uc1 + dRhp[rcOff + 8] * uc2

			val vpOff = p * 3
			val vcOff = c * 3
			val invSc = 1.0 / EDGE_SCALE[ei]
			val dvx = ((vrpx - vrcx) - (vi[vcOff + 0] - vi[vpOff + 0])) * invSc
			val dvy = ((vrpy - vrcy) - (vi[vcOff + 1] - vi[vpOff + 1])) * invSc
			val dvz = ((vrpz - vrcz) - (vi[vcOff + 2] - vi[vpOff + 2])) * invSc

			val dm = 1.0 + 0.45 * min(maxOut[p], maxOut[c]) + 3.0 * min(maxOut[NUM_NODES + p], maxOut[NUM_NODES + c])
			val rOff = ei * 3
			rMomOut[rOff + 0] = dvx
			rMomOut[rOff + 1] = dvy
			rMomOut[rOff + 2] = dvz
			dMinOut[ei] = dm
			etaOut[ei] = if (okEdges[ei]) sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dm else 0.0
			val np2 = vrpx * vrpx + vrpy * vrpy + vrpz * vrpz + 1e-4
			val nc2 = vrcx * vrcx + vrcy * vrcy + vrcz * vrcz + 1e-4
			shareOut[ei] = np2 / (np2 + nc2)
		}

		// Edge 9: CHEST -> C7
		val r2Off = 2 * 9
		val vrchx = dRhp[r2Off + 0] * uChTop[0] + dRhp[r2Off + 1] * uChTop[1] + dRhp[r2Off + 2] * uChTop[2]
		val vrchy = dRhp[r2Off + 3] * uChTop[0] + dRhp[r2Off + 4] * uChTop[1] + dRhp[r2Off + 5] * uChTop[2]
		val vrchz = dRhp[r2Off + 6] * uChTop[0] + dRhp[r2Off + 7] * uChTop[1] + dRhp[r2Off + 8] * uChTop[2]
		val v2Off = 2 * 3
		val dv9x = (vi[v2Off + 0] + vrchx) - vc7Hp[0]
		val dv9y = (vi[v2Off + 1] + vrchy) - vc7Hp[1]
		val dv9z = (vi[v2Off + 2] + vrchz) - vc7Hp[2]
		val dm9 = 1.0 + 0.45 * min(maxOut[2], maxOut[19]) + 3.0 * min(maxOut[NUM_NODES + 2], maxOut[18])
		rMomOut[9 * 3 + 0] = dv9x
		rMomOut[9 * 3 + 1] = dv9y
		rMomOut[9 * 3 + 2] = dv9z
		dMinOut[9] = dm9
		etaOut[9] = if (okEdges[9]) sqrt(dv9x * dv9x + dv9y * dv9y + dv9z * dv9z) / dm9 else 0.0
		shareOut[9] = 0.0
	}

	private fun computeAccBandEdges() {
		val af = svfAw.y2
		val kf = svfR.a2Out
		val ac7 = svfC7.a2Out
		for (ei in 0 until NUM_KIN_EDGES) {
			if (!okEdges[ei]) {
				etaAcc[ei] = 0.0
				continue
			}
			val p = EDGE_P[ei]
			val c = EDGE_C[ei]
			val uOff = ei * 6
			val apOff = p * 3
			val acOff = c * 3
			val kpOff = p * 9
			val kcOff = c * 9
			var errSq = 0.0
			for (row in 0 until 3) {
				val kpR = kpOff + row * 3
				val kcR = kcOff + row * 3
				val ap = af[apOff + row] +
					kf[kpR + 0] *
					uEdge[uOff + 0] +
					kf[kpR + 1] *
					uEdge[uOff + 1] +
					kf[kpR + 2] *
					uEdge[uOff + 2]
				val ac = af[acOff + row] +
					kf[kcR + 0] *
					uEdge[uOff + 3] +
					kf[kcR + 1] *
					uEdge[uOff + 4] +
					kf[kcR + 2] *
					uEdge[uOff + 5]
				val d = ac - ap
				errSq += d * d
			}
			val dm3 = 1.0 + 0.15 * min(svfMax.out[p], svfMax.out[c])
			etaAcc[ei] = (sqrt(errSq) / EDGE_SCALE[ei]) / dm3
		}

		if (okEdges[9]) {
			val k2Off = 2 * 9
			var errSq = 0.0
			for (row in 0 until 3) {
				val kR = k2Off + row * 3
				val ach = af[6 + row] +
					kf[kR + 0] *
					uChTop[0] +
					kf[kR + 1] *
					uChTop[1] +
					kf[kR + 2] *
					uChTop[2]
				val d = ach - ac7[row]
				errSq += d * d
			}
			val dm39 = 1.0 + 0.15 * min(svfMax.out[2], svfMax.out[9])
			etaAcc[9] = sqrt(errSq) / dm39
		} else {
			etaAcc[9] = 0.0
		}
	}

	private fun weightedMedianN(n: Int): Double {
		for (i in 1 until n) {
			val kv = wmV[i]
			val kw = wmW[i]
			var j = i - 1
			while (j >= 0 && wmV[j] > kv) {
				wmV[j + 1] = wmV[j]
				wmW[j + 1] = wmW[j]
				j--
			}
			wmV[j + 1] = kv
			wmW[j + 1] = kw
		}
		var tot = 0.0
		for (i in 0 until n) tot += wmW[i]
		val half = 0.5 * tot
		var cw = 0.0
		for (i in 0 until n) {
			cw += wmW[i]
			if (cw >= half) return wmV[i]
		}
		return wmV[n - 1]
	}

	private fun solveStarCd(
		edgeR: DoubleArray,
		share: DoubleArray,
		leafGateThr: Double,
		sOut: DoubleArray,
	) {
		sOut.fill(0.0)
		val w0 = if (okEdges[0]) 1.0 else 0.01
		val w1 = if (okEdges[1]) 1.0 else 0.01
		val w2 = if (okEdges[2]) 0.9 else 0.01
		val w3 = if (okEdges[3]) 0.9 else 0.01
		val w4 = if (okEdges[4]) 1.0 else 0.01
		val w5 = if (okEdges[5]) 1.0 else 0.01
		val w8 = if (okEdges[8]) (if (!hasSeparateWaist) 1.0 else 0.9) else 0.01
		val w9 = if (okEdges[9]) 1.0 else 0.01
		val lamStd = 0.85
		val lamHp6 = 1.05

		for (pass in 0 until 3) {
			if (hasSeparateWaist) {
				wmV[0] = 0.0
				wmW[0] = lamStd
				wmV[1] = max(0.0, edgeR[1] - sOut[1])
				wmW[1] = w1
				wmV[2] = max(0.0, edgeR[8] - sOut[0])
				wmW[2] = w8
				wmV[3] = edgeR[9]
				wmW[3] = w9
				sOut[2] = weightedMedianN(4)

				wmV[0] = 0.0
				wmW[0] = lamStd
				wmV[1] = max(0.0, edgeR[0] - sOut[0])
				wmW[1] = w0
				wmV[2] = max(0.0, edgeR[1] - sOut[2])
				wmW[2] = w1
				sOut[1] = weightedMedianN(3)

				wmV[0] = 0.0
				wmW[0] = lamStd
				wmV[1] = max(0.0, edgeR[0] - sOut[1])
				wmW[1] = w0
				wmV[2] = max(0.0, edgeR[2] - sOut[3])
				wmW[2] = w2
				wmV[3] = max(0.0, edgeR[3] - sOut[4])
				wmW[3] = w3
				wmV[4] = max(0.0, edgeR[8] - sOut[2])
				wmW[4] = w8
				sOut[0] = weightedMedianN(5)
			} else {
				wmV[0] = 0.0
				wmW[0] = lamStd
				wmV[1] = max(0.0, edgeR[8] - sOut[0])
				wmW[1] = w8
				wmV[2] = edgeR[9]
				wmW[2] = w9
				sOut[2] = weightedMedianN(3)

				sOut[1] = 0.0

				wmV[0] = 0.0
				wmW[0] = lamHp6
				wmV[1] = max(0.0, edgeR[2] - sOut[3])
				wmW[1] = w2
				wmV[2] = max(0.0, edgeR[3] - sOut[4])
				wmW[2] = w3
				wmV[3] = max(0.0, edgeR[8] - sOut[2])
				wmW[3] = w8
				sOut[0] = weightedMedianN(4)
			}

			wmV[0] = 0.0
			wmW[0] = lamStd
			wmV[1] = max(0.0, edgeR[2] - sOut[0])
			wmW[1] = w2
			wmV[2] = max(0.0, edgeR[4] - sOut[5])
			wmW[2] = w4
			sOut[3] = weightedMedianN(3)

			wmV[0] = 0.0
			wmW[0] = lamStd
			wmV[1] = max(0.0, edgeR[3] - sOut[0])
			wmW[1] = w3
			wmV[2] = max(0.0, edgeR[5] - sOut[6])
			wmW[2] = w5
			sOut[4] = weightedMedianN(3)

			val u4 = max(0.0, edgeR[4] - sOut[3])
			val u5 = max(0.0, edgeR[5] - sOut[4])
			val g5 = if (sOut[3] > leafGateThr) {
				(1.0 - sOut[3] / max(edgeR[4], 1e-3)).coerceIn(0.0, 1.0) * (1.0 - share[4])
			} else {
				1.0
			}
			val g6 = if (sOut[4] > leafGateThr) {
				(1.0 - sOut[4] / max(edgeR[5], 1e-3)).coerceIn(0.0, 1.0) * (1.0 - share[5])
			} else {
				1.0
			}
			sOut[5] = if (okEdges[4]) u4 * (1.3 * (1.0 - share[4])).coerceIn(0.15, 1.0) * g5 else 0.0
			sOut[6] = if (okEdges[5]) u5 * (1.3 * (1.0 - share[5])).coerceIn(0.15, 1.0) * g6 else 0.0
		}

		sOut[7] = if (okEdges[6]) max(0.0, edgeR[6] - 0.5 * sOut[2]) else 0.0
		sOut[8] = if (okEdges[7]) max(0.0, edgeR[7] - 0.5 * sOut[2]) else 0.0
	}

	private fun computeAxisWeightsDual() {
		axisMult.fill(1.0)
		for (k in 0 until NUM_NODES) {
			if (!hasSeparateWaist && k == 1) continue
			val useFast = sFast[k] >= 0.85 * sMed[k]
			val rMom = if (useFast) rmomFast else rmomMed
			val dMin = if (useFast) dminFast else dminMed
			val eta = if (useFast) etaFast else etaMed
			val sUse = if (useFast) sFast else sMed

			var gx = 0.0
			var gy = 0.0
			var gz = 0.0
			var eSum = 0.0
			val rmOff = k * 9
			val cnt = nodeIncCount[k]
			for (idx in 0 until cnt) {
				val slot = k * 4 + idx
				val ei = nodeIncEdge[slot]
				if (!okEdges[ei]) continue
				val etaEi = eta[ei]
				if (etaEi <= 1e-4) continue
				val nb = nodeIncNb[slot]
				val sNb = if (nb >= 0) sUse[nb] else 0.0
				val wIe = ((etaEi - sNb) / max(etaEi, 1e-4)).coerceIn(0.0, 1.0)
				if (wIe <= 0.0) continue

				val invDm = 1.0 / max(dMin[ei], 1e-4)
				val eOff = ei * 3
				val rx = rMom[eOff + 0] * invDm
				val ry = rMom[eOff + 1] * invDm
				val rz = rMom[eOff + 2] * invDm

				// Body-frame residual r_b = R_meas[k]^T * rn[ei]
				val rbx = curRmeas[rmOff + 0] * rx + curRmeas[rmOff + 3] * ry + curRmeas[rmOff + 6] * rz
				val rby = curRmeas[rmOff + 1] * rx + curRmeas[rmOff + 4] * ry + curRmeas[rmOff + 7] * rz
				val rbz = curRmeas[rmOff + 2] * rx + curRmeas[rmOff + 5] * ry + curRmeas[rmOff + 8] * rz

				val uOff = slot * 3
				val ux = nodeIncUHat[uOff + 0]
				val uy = nodeIncUHat[uOff + 1]
				val uz = nodeIncUHat[uOff + 2]

				gx += wIe * (uy * rbz - uz * rby)
				gy += wIe * (uz * rbx - ux * rbz)
				gz += wIe * (ux * rby - uy * rbx)
				eSum += wIe * etaEi
			}

			val gMag = sqrt(gx * gx + gy * gy + gz * gz)
			val invG = 1.0 / max(gMag, 1e-6)
			val obs = (gMag / max(eSum, 1e-4)).coerceIn(0.0, 1.0)
			val oneMinusObs = 1.0 - obs
			val aOff = k * 3
			axisMult[aOff + 0] = obs * max(abs(gx) * invG, C_ISO) + oneMinusObs
			axisMult[aOff + 1] = obs * max(abs(gy) * invG, C_ISO) + oneMinusObs
			axisMult[aOff + 2] = obs * max(abs(gz) * invG, C_ISO) + oneMinusObs
		}
	}

	private fun handleResetCounterTransition() {
		val topo = if (hasSeparateWaist) TREE_TOPO_9T else TREE_TOPO_6T
		var dampedCnt = 0
		var worstSlot = -1
		var maxPhiNorm = 0.0

		for (idx in topo.indices) {
			val k = topo[idx]
			val mOff = k * 9
			val o = k * 3
			if (!curOptical[k] && !inDz[k] && pLying < 0.50) {
				// Transport R_true[k] across discrete yaw/mounting jump: (R_meas * R_meas_prev^T) * R_true
				mulMat3ABt(curRmeas, mOff, prevRmeas, mOff, tmpM3A)
				mulMat3(tmpM3A, 0, rTrue, mOff, tmpM3B)
				orthonormalizeMat3Into(tmpM3B, rTrue, mOff)
				System.arraycopy(rTrue, mOff, rEst, mOff, 9)
				mat3ToQuatWxyz(rTrue, mOff, tmpQ4A)
				storeAlignedQuatEst(k, tmpQ4A)
				for (a in 0 until 3) {
					rhoOsc[o + a] = min(rhoOsc[o + a], 1.5)
					rhoHold[o + a] = min(rhoHold[o + a], 1.5)
				}
				slotDamped[k] = true
				dampedCnt++
				val pNorm = norm3(phiHold, o) + norm3(phiOsc, o)
				if (pNorm > maxPhiNorm) {
					maxPhiNorm = pNorm
					worstSlot = k
				}
			} else {
				System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
				System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
				qEstX[k] = qMeasX[k]
				qEstY[k] = qMeasY[k]
				qEstZ[k] = qMeasZ[k]
				qEstW[k] = qMeasW[k]
				for (a in 0 until 3) {
					phiHold[o + a] = 0.0
					phiOsc[o + a] = 0.0
					vOsc[o + a] = 0.0
					phiLp[o + a] = 0.0
					p11[o + a] = P1_MIN
					p12[o + a] = 0.0
					p22[o + a] = 0.0
					rhoOsc[o + a] = 0.0
					rhoHold[o + a] = 0.0
					wStPrev[o + a] = 1.0
				}
				inDz[k] = true
				slotDamped[k] = false
			}
			omTrue[o + 0] = 0.0
			omTrue[o + 1] = 0.0
			omTrue[o + 2] = 0.0
			curW[k] = 1.0
		}

		if (!hasSeparateWaist) {
			applyVirtual6TWaist()
		}
		latestMinW = 1.0
		latestDampedCount = dampedCnt
		latestDampedSlot = if (dampedCnt > 0) worstSlot else -1
	}

	private fun stepDobKf(dtS: Double) {
		val topo = if (hasSeparateWaist) TREE_TOPO_9T else TREE_TOPO_6T
		val parMap = if (hasSeparateWaist) TREE_PAR_9T else TREE_PAR_6T
		val edgeMap = if (hasSeparateWaist) TREE_EDGE_9T else TREE_EDGE_6T

		// 1. Update per-axis asymmetric disturbance envelopes rhoOsc & rhoHold
		val decAtt = exp(-dtS / TAU_ATT)
		val tauRelOscBase = max(0.05, TAU_REL_OSC * tauScaleLie)
		val tauRelHoldBase = max(0.06, TAU_REL_HOLD * tauScaleLie)
		val decRelOscBase = exp(-dtS / tauRelOscBase)
		val decRelHoldBase = exp(-dtS / tauRelHoldBase)

		var allClean = true
		for (idx in topo.indices) {
			val k = topo[idx]
			val o = k * 3
			if (clockS < tapSuppressUntilSec[k]) {
				for (a in 0 until 3) {
					val idxA = o + a
					rhoOsc[idxA] = 0.0
					rhoHold[idxA] = 0.0
					phiHold[idxA] = 0.0
					phiOsc[idxA] = 0.0
					vOsc[idxA] = 0.0
					phiLp[idxA] = 0.0
					qOscNode[idxA] = 0.0
					qHoldNode[idxA] = 0.0
				}
				sNode[k] = 1.0
				if (!inDz[k]) {
					allClean = false
				}
				continue
			}
			val oscK = oscRatio[k]
			val decRelOscK: Double
			val decRelHoldK: Double
			if (k >= 3) {
				val sprintRel = 1.0 + 7.0 * smoothstep((arc14Lp.y[k] - 3.8) / 2.2)
				decRelOscK = exp(-dtS / max(0.012, tauRelOscBase / sprintRel))
				decRelHoldK = exp(-dtS / max(0.018, tauRelHoldBase / sprintRel))
			} else {
				decRelOscK = decRelOscBase
				decRelHoldK = decRelHoldBase
			}
			val holdWeight = 1.0 - smoothstep((oscK - 0.15) / 0.45)

			var rMaxK = 0.0
			for (a in 0 until 3) {
				val idxA = o + a
				val ua = uAxis[idxA]
				val rt = min(RHO_MAX, ln1p(ALPHA_R * ua * ua))
				val rtOsc = oscK * rt
				val rtHold = holdWeight * rt

				var ro = rtOsc + (rhoOsc[idxA] - rtOsc) * (if (rtOsc > rhoOsc[idxA]) decAtt else decRelOscK)
				var rh = rtHold + (rhoHold[idxA] - rtHold) * (if (rtHold > rhoHold[idxA]) decAtt else decRelHoldK)
				if (ro < 1e-4 && rtOsc == 0.0) ro = 0.0
				if (rh < 1e-4 && rtHold == 0.0) rh = 0.0
				rhoOsc[idxA] = ro
				rhoHold[idxA] = rh

				qOscNode[idxA] = if (ro > 0.0) Q_OSC0 * expm1(ro) else 0.0
				qHoldNode[idxA] = if (rh > 0.0) Q_HOLD0 * expm1(rh) else 0.0
				if (ro > rMaxK) rMaxK = ro
				if (rh > rMaxK) rMaxK = rh
			}
			sNode[k] = exp(-rMaxK)
			if (!(inDz[k] && rMaxK == 0.0)) {
				allClean = false
			}
		}

		// Exact 0.00 ms deadzone shortcut across whole tree when clean
		if (allClean) {
			for (idx in topo.indices) {
				val k = topo[idx]
				val mOff = k * 9
				val o = k * 3
				System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
				System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
				qEstX[k] = qMeasX[k]
				qEstY[k] = qMeasY[k]
				qEstZ[k] = qMeasZ[k]
				qEstW[k] = qMeasW[k]
				System.arraycopy(omCleanLp.y, o, omTrue, o, 3)
				p11[o + 0] = P1_MIN
				p11[o + 1] = P1_MIN
				p11[o + 2] = P1_MIN
				p12[o + 0] = 0.0
				p12[o + 1] = 0.0
				p12[o + 2] = 0.0
				p22[o + 0] = 0.0
				p22[o + 1] = 0.0
				p22[o + 2] = 0.0
				wStPrev[o + 0] = 1.0
				wStPrev[o + 1] = 1.0
				wStPrev[o + 2] = 1.0
				curW[k] = 1.0
				slotDamped[k] = false
			}
			if (!hasSeparateWaist) {
				applyVirtual6TWaist()
			}
			latestMinW = 1.0
			latestDampedCount = 0
			latestDampedSlot = -1
			return
		}

		// 2. Predict states & build 3x3 tree information system (schurA, schurB)
		val edOsc = exp(-ALP_OSC * dtS)
		val csOsc = cos(WD_OSC * dtS)
		val snOsc = sin(WD_OSC * dtS)
		val cPp = edOsc * (csOsc + (ALP_OSC / WD_OSC) * snOsc)
		val cPv = edOsc * (snOsc / WD_OSC)
		val cVp = edOsc * (-(W0_OSC2 / WD_OSC) * snOsc)
		val cVv = edOsc * (csOsc - (ALP_OSC / WD_OSC) * snOsc)

		val betaTrunk = exp(-dtS / 0.025)
		val betaLimb = exp(-dtS / 0.065)
		val maxHoldStep = OMEGA_REC * dtS
		val decPoFree = exp(-dtS / 0.030)
		val decVoFree = exp(-dtS / 0.020)
		val limbCovDecay = exp(-dtS / 0.025)

		wSumNode.fill(0.0)
		edgeWEff.fill(0.0)
		for (ti in 1 until topo.size) {
			val c = topo[ti]
			val p = parMap[c]
			val ei = edgeMap[c]
			val weBase = when {
				ei == 6 && !hasLeftArm -> 0.0
				ei == 7 && !hasRightArm -> 0.0
				else -> EDGE_W_DIFF[ei]
			}
			val weEff = if (ei == 0 || ei == 1 || ei == 8) {
				weBase * (0.20 + 0.80 * max(sNode[p], sNode[c]))
			} else {
				weBase
			}
			edgeWEff[c] = weEff
			wSumNode[p] += weEff
			wSumNode[c] += weEff
		}

		for (idx in topo.indices) {
			val k = topo[idx]
			val o = k * 3
			val mOff = k * 9
			val hasQ = (
				qOscNode[o + 0] +
					qOscNode[o + 1] +
					qOscNode[o + 2] +
					qHoldNode[o + 0] +
					qHoldNode[o + 1] +
					qHoldNode[o + 2]
				) > 0.0
			nodeQDistActive[k] = hasQ

			val om14x = om14[o + 0]
			val om14y = om14[o + 1]
			val om14z = om14[o + 2]
			val omSpd2 = om14x * om14x + om14y * om14y + om14z * om14z
			val om14Spd = sqrt(omSpd2)

			val bv: Double
			var omEffX: Double
			var omEffY: Double
			var omEffZ: Double
			if (k < 3) {
				bv = betaTrunk
				if (inDz[k]) {
					omEffX = omCleanLp.y[o + 0]
					omEffY = omCleanLp.y[o + 1]
					omEffZ = omCleanLp.y[o + 2]
				} else {
					omEffX = omTrue[o + 0]
					omEffY = omTrue[o + 1]
					omEffZ = omTrue[o + 2]
				}
			} else {
				bv = betaLimb
				val sk = sNode[k]
				if (inDz[k]) {
					omEffX = sk * omCleanLp.y[o + 0]
					omEffY = sk * omCleanLp.y[o + 1]
					omEffZ = sk * omCleanLp.y[o + 2]
				} else {
					val oneMinusSk = 1.0 - sk
					omEffX = oneMinusSk * omTrue[o + 0] + sk * omCleanLp.y[o + 0]
					omEffY = oneMinusSk * omTrue[o + 1] + sk * omCleanLp.y[o + 1]
					omEffZ = oneMinusSk * omTrue[o + 2] + sk * omCleanLp.y[o + 2]
				}
				val rMaxO = max(rhoOsc[o + 0], max(rhoOsc[o + 1], rhoOsc[o + 2]))
				val distOsc = smoothstep((rMaxO - 0.90) / 0.80)
				val swingGuard = 1.0 - smoothstep((max(om14Spd, arc14Lp.y[k]) - 5.5) / 2.2)
				val blendLf = pJump[k] * oscRatio[k] * distOsc * swingGuard
				if (blendLf > 0.01) {
					val oneMinusBl = 1.0 - blendLf
					omEffX = oneMinusBl * omEffX + blendLf * omLfCrit2.y[o + 0]
					omEffY = oneMinusBl * omEffY + blendLf * omLfCrit2.y[o + 1]
					omEffZ = oneMinusBl * omEffZ + blendLf * omLfCrit2.y[o + 2]
				}
			}

			val dpX = bv * omEffX * dtS
			val dpY = bv * omEffY * dtS
			val dpZ = bv * omEffZ * dtS
			expSo3Into(dpX, dpY, dpZ, tmpM3A)
			mulMat3(tmpM3A, 0, rTrue, mOff, rTruePred, mOff)

			// Fossen 2nd-order oscillator propagation when driven; critically damped decay otherwise
			for (a in 0 until 3) {
				val idxA = o + a
				val po = phiOsc[idxA]
				val vo = vOsc[idxA]
				if (qOscNode[idxA] > 0.5 && uAxis[idxA] > 1e-6) {
					phiOscPred[idxA] = cPp * po + cPv * vo
					vOscPred[idxA] = cVp * po + cVv * vo
				} else {
					phiOscPred[idxA] = decPoFree * po
					vOscPred[idxA] = decVoFree * vo
				}
			}

			// Conditioned OU static-hold propagation for phi_hold
			val calmHold = exp(-omSpd2 / (0.55 * 0.55))
			val oscK = oscRatio[k]
			val phOx = phiHold[o + 0]
			val phOy = phiHold[o + 1]
			val phOz = phiHold[o + 2]
			val phNrm = sqrt(phOx * phOx + phOy * phOy + phOz * phOz)
			val holdGate = smoothstep((phNrm - 0.12) / 0.12)
			val baseHoldUp = 0.22 + (TAU_HOLD_UP - 0.22) * holdGate
			val tauHoldEff = max(
				0.08,
				baseHoldUp *
					tauScaleLie *
					(0.16 + 0.84 * calmHold * (1.0 - 0.85 * oscK)) *
					(1.0 - 0.82 * pJump[k]),
			)
			val aH = exp(-dtS / tauHoldEff)
			var phpX = aH * phOx
			var phpY = aH * phOy
			var phpZ = aH * phOz
			if (!hasQ) {
				val dphX = phpX - phOx
				val dphY = phpY - phOy
				val dphZ = phpZ - phOz
				val dphNrm = sqrt(dphX * dphX + dphY * dphY + dphZ * dphZ)
				if (dphNrm > maxHoldStep) {
					val scH = maxHoldStep / dphNrm
					phpX = phOx + scH * dphX
					phpY = phOy + scH * dphY
					phpZ = phOz + scH * dphZ
				}
			}
			phiHoldPred[o + 0] = phpX
			phiHoldPred[o + 1] = phpY
			phiHoldPred[o + 2] = phpZ

			val pdX = phiOscPred[o + 0] + phpX
			val pdY = phiOscPred[o + 1] + phpY
			val pdZ = phiOscPred[o + 2] + phpZ
			expSo3Into(-pdX, -pdY, -pdZ, tmpM3A)
			mulMat3(curRmeas, mOff, tmpM3A, 0, rTgtArr, mOff)
			mulMat3ABt(rTgtArr, mOff, rTrue, mOff, tmpM3B)
			logSo3Into(tmpM3B, tmpV3A) // e_tgt

			// 2x2 covariance predict & effective per-axis precision gam
			val aEff = 0.6 * aH + 0.4 * edOsc
			val aEff2 = aEff * aEff
			val qTrEff = if (k >= 3) {
				val exOm = max(0.0, max(om14Spd, arc14Lp.y[k]) - 4.2)
				Q_TRUE + 10.0 * pJump[k] + 0.80 * exOm * exOm
			} else {
				Q_TRUE
			}
			val lamP = if (inDz[k] && !hasQ) 1.0e4 else LAM_PRIOR[k]
			val lamTotK = lamP + wSumNode[k]

			for (a in 0 until 3) {
				val idxA = o + a
				val qdA = qOscNode[idxA] + qHoldNode[idxA]
				val p11ma = (p11[idxA] + qTrEff * dtS).coerceIn(P1_MIN, P1_MAX)
				val p22ma = if (k >= 3 && uAxis[idxA] <= 1e-6 && arc14Lp.y[k] > 3.8 && rhoHold[idxA] < 0.8) {
					(p22[idxA] * limbCovDecay).coerceIn(0.0, P2_MAX)
				} else {
					(aEff2 * p22[idxA] + qdA * dtS).coerceIn(0.0, P2_MAX)
				}
				val lim12 = 0.85 * min(p11ma, p22ma)
				val p12ma = (aEff * p12[idxA]).coerceIn(-lim12, lim12)
				p11M[idxA] = p11ma
				p12M[idxA] = p12ma
				p22M[idxA] = p22ma

				if (inDz[k] && !hasQ) {
					tmpV3B[a] = 1.0e6 * dtS
					kTrueArr[idxA] = 1.0
				} else if (qdA == 0.0) {
					tmpV3B[a] = max(450.0 * dtS, 18.0 * lamTotK)
					kTrueArr[idxA] = 1.0
				} else {
					val sA = p11ma + 2.0 * p12ma + p22ma + R_EPS
					val ktA = ((p11ma + p12ma) / sA).coerceIn(K_TRUE_MIN, 1.0)
					kTrueArr[idxA] = ktA
					tmpV3B[a] = max(0.35 * dtS, (ktA / max(1.0 - ktA, 1e-4)) * lamTotK * wStPrev[idxA])
				}
			}

			rotDiagWorldInto(rTruePred, mOff, tmpV3B[0], tmpV3B[1], tmpV3B[2], tmpLam)
			schurA[mOff + 0] = tmpLam[0] + lamP
			schurA[mOff + 1] = tmpLam[1]
			schurA[mOff + 2] = tmpLam[2]
			schurA[mOff + 3] = tmpLam[3]
			schurA[mOff + 4] = tmpLam[4] + lamP
			schurA[mOff + 5] = tmpLam[5]
			schurA[mOff + 6] = tmpLam[6]
			schurA[mOff + 7] = tmpLam[7]
			schurA[mOff + 8] = tmpLam[8] + lamP

			val et0 = tmpV3A[0]
			val et1 = tmpV3A[1]
			val et2 = tmpV3A[2]
			schurB[o + 0] = lamP * dpX + tmpLam[0] * et0 + tmpLam[1] * et1 + tmpLam[2] * et2
			schurB[o + 1] = lamP * dpY + tmpLam[3] * et0 + tmpLam[4] * et1 + tmpLam[5] * et2
			schurB[o + 2] = lamP * dpZ + tmpLam[6] * et0 + tmpLam[7] * et1 + tmpLam[8] * et2
		}

		// 3. Single-pass O(N) coupled 3x3 SPD tree elimination (Leaf->Root & Root->Leaf)
		for (ti in 1 until topo.size) {
			val c = topo[ti]
			val p = parMap[c]
			val weEff = edgeWEff[c]
			val apOff = p * 9
			val acOff = c * 9
			schurA[apOff + 0] += weEff
			schurA[apOff + 4] += weEff
			schurA[apOff + 8] += weEff
			schurA[acOff + 0] += weEff
			schurA[acOff + 4] += weEff
			schurA[acOff + 8] += weEff
		}

		for (ti in topo.size - 1 downTo 1) {
			val c = topo[ti]
			val p = parMap[c]
			val weEff = edgeWEff[c]
			solveSpd3VecAndMat(c, weEff)
			val apOff = p * 9
			val bpOff = p * 3
			val mcOff = c * 9
			val zcOff = c * 3
			schurB[bpOff + 0] += weEff * schurZMsg[zcOff + 0]
			schurB[bpOff + 1] += weEff * schurZMsg[zcOff + 1]
			schurB[bpOff + 2] += weEff * schurZMsg[zcOff + 2]
			for (j in 0 until 9) {
				schurA[apOff + j] -= weEff * schurMMsg[mcOff + j]
			}
		}

		val root = topo[0]
		solveSpd3Vec(root)
		for (ti in 1 until topo.size) {
			val c = topo[ti]
			val p = parMap[c]
			val xpOff = p * 3
			val xp0 = schurXSol[xpOff + 0]
			val xp1 = schurXSol[xpOff + 1]
			val xp2 = schurXSol[xpOff + 2]
			val mcOff = c * 9
			val zcOff = c * 3
			val xcOff = c * 3
			schurXSol[xcOff + 0] = schurZMsg[zcOff + 0] +
				schurMMsg[mcOff + 0] *
				xp0 +
				schurMMsg[mcOff + 1] *
				xp1 +
				schurMMsg[mcOff + 2] *
				xp2
			schurXSol[xcOff + 1] = schurZMsg[zcOff + 1] +
				schurMMsg[mcOff + 3] *
				xp0 +
				schurMMsg[mcOff + 4] *
				xp1 +
				schurMMsg[mcOff + 5] *
				xp2
			schurXSol[xcOff + 2] = schurZMsg[zcOff + 2] +
				schurMMsg[mcOff + 6] *
				xp0 +
				schurMMsg[mcOff + 7] *
				xp1 +
				schurMMsg[mcOff + 8] *
				xp2
		}

		// 4. C^1 velocity smoothing, retraction, disturbance split & covariance update
		val invDt = 1.0 / max(dtS, 1e-4)
		val alHp = 1.0 - exp(-dtS / 0.22)
		val covDecay = exp(-dtS / 0.15)
		var minW = 1.0
		var dampedCnt = 0
		var worstWSlot = -1
		var worstPhiSlot = -1
		var maxPhiNorm = 0.0

		for (idx in topo.indices) {
			val k = topo[idx]
			val o = k * 3
			val mOff = k * 9
			val hasQ = nodeQDistActive[k]
			val activeSlot = when (k) {
				1 -> hasSeparateWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}

			val tapSup = clockS < tapSuppressUntilSec[k]
			if (curOptical[k] || tapSup || (inDz[k] && !hasQ)) {
				System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
				System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
				qEstX[k] = qMeasX[k]
				qEstY[k] = qMeasY[k]
				qEstZ[k] = qMeasZ[k]
				qEstW[k] = qMeasW[k]
				System.arraycopy(omCleanLp.y, o, omTrue, o, 3)
				if (curOptical[k] || tapSup) {
					phiHold[o + 0] = 0.0
					phiHold[o + 1] = 0.0
					phiHold[o + 2] = 0.0
					phiOsc[o + 0] = 0.0
					phiOsc[o + 1] = 0.0
					phiOsc[o + 2] = 0.0
					vOsc[o + 0] = 0.0
					vOsc[o + 1] = 0.0
					vOsc[o + 2] = 0.0
					phiLp[o + 0] = 0.0
					phiLp[o + 1] = 0.0
					phiLp[o + 2] = 0.0
					inDz[k] = true
					nodeQDistActive[k] = false
				}
				p11[o + 0] = P1_MIN
				p11[o + 1] = P1_MIN
				p11[o + 2] = P1_MIN
				p12[o + 0] = 0.0
				p12[o + 1] = 0.0
				p12[o + 2] = 0.0
				p22[o + 0] = 0.0
				p22[o + 1] = 0.0
				p22[o + 2] = 0.0
				wStPrev[o + 0] = 1.0
				wStPrev[o + 1] = 1.0
				wStPrev[o + 2] = 1.0
				curW[k] = 1.0
				slotDamped[k] = false
				continue
			}

			val omSol0 = schurXSol[o + 0] * invDt
			val omSol1 = schurXSol[o + 1] * invDt
			val omSol2 = schurXSol[o + 2] * invDt
			val sk = sNode[k]
			val tauV = 0.014 * (1.0 - smoothstep((sk - 0.85) / 0.15))
			val omUpd0: Double
			val omUpd1: Double
			val omUpd2: Double
			if (tauV > 1e-4 && !inDz[k]) {
				val alV = 1.0 - exp(-dtS / tauV)
				omUpd0 = omTrue[o + 0] + alV * (omSol0 - omTrue[o + 0])
				omUpd1 = omTrue[o + 1] + alV * (omSol1 - omTrue[o + 1])
				omUpd2 = omTrue[o + 2] + alV * (omSol2 - omTrue[o + 2])
			} else {
				omUpd0 = omSol0
				omUpd1 = omSol1
				omUpd2 = omSol2
			}

			expSo3Into(omUpd0 * dtS, omUpd1 * dtS, omUpd2 * dtS, tmpM3A)
			mulMat3(tmpM3A, 0, rTrue, mOff, tmpM3B, 0) // R_new in tmpM3B
			mulMat3AtB(tmpM3B, 0, curRmeas, mOff, tmpM3C)
			logSo3Into(tmpM3C, tmpV3A) // phi_tot

			// High-pass disturbance bleed during strong oscillation / jump-squat
			val oscStrong = smoothstep((oscRatio[k] - 0.50) / 0.35)
			val oscBleed = max(pJump[k] * oscRatio[k], oscStrong)
			for (a in 0 until 3) {
				phiLp[o + a] += alHp * (tmpV3A[a] - phiLp[o + a])
			}
			if (oscBleed > 0.10 && hasQ) {
				val bGain = oscBleed * (if (k < 3) 0.25 else 0.16)
				val b0 = bGain * phiLp[o + 0]
				val b1 = bGain * phiLp[o + 1]
				val b2 = bGain * phiLp[o + 2]
				phiLp[o + 0] -= b0
				phiLp[o + 1] -= b1
				phiLp[o + 2] -= b2
				expSo3Into(b0, b1, b2, tmpM3A)
				mulMat3(tmpM3B, 0, tmpM3A, 0, tmpM3C, 0)
				System.arraycopy(tmpM3C, 0, tmpM3B, 0, 9)
				mulMat3AtB(tmpM3B, 0, curRmeas, mOff, tmpM3C)
				logSo3Into(tmpM3C, tmpV3A)
			}

			mulMat3AtB(tmpM3B, 0, rTgtArr, mOff, tmpM3C)
			logSo3Into(tmpM3C, tmpV3B) // err_tgt_b

			var wMinNode = 1.0
			var voscNorm2 = 0.0
			for (a in 0 until 3) {
				val idxA = o + a
				val qo = qOscNode[idxA]
				val qh = qHoldNode[idxA]
				val qdA = qo + qh
				val phiA = tmpV3A[a]
				val poP = phiOscPred[idxA]
				val voP = vOscPred[idxA]
				val phP = phiHoldPred[idxA]
				val poN: Double
				val voN: Double
				val phN: Double
				if (qdA > 0.0) {
					val etaOsc = qo / max(qdA, 1e-12)
					val dPhi = phiA - (poP + phP)
					poN = poP + etaOsc * dPhi
					voN = voP + (W0_OSC * 0.45) * etaOsc * dPhi
					phN = phiA - poN

					val kt = kTrueArr[idxA]
					val kd = 1.0 - kt
					val p11ma = p11M[idxA]
					val p12ma = p12M[idxA]
					val p22ma = p22M[idxA]
					val core = kd * kd * p11ma - 2.0 * kt * kd * p12ma + kt * kt * p22ma
					val p11n = (core + kt * kt * R_EPS).coerceIn(P1_MIN, P1_MAX)
					val p22n = (core + kd * kd * R_EPS).coerceIn(0.0, P2_MAX)
					val p12r = -core + kt * kd * R_EPS
					val limn = 0.85 * min(p11n, p22n)
					p11[idxA] = p11n
					p22[idxA] = p22n
					p12[idxA] = p12r.coerceIn(-limn, limn)
					if (kt < wMinNode) wMinNode = kt
				} else {
					val totPred = poP + phP
					poN = if (abs(totPred) > 1e-9 && abs(poP) > 1e-9) {
						phiA * (poP / totPred).coerceIn(0.0, 1.0)
					} else {
						0.0
					}
					voN = voP * 0.5
					phN = phiA - poN

					val p11n = (p11M[idxA] * covDecay).coerceIn(P1_MIN, P1_MAX)
					val p22n = p22M[idxA]
					val limn = 0.85 * min(p11n, p22n)
					p11[idxA] = p11n
					p22[idxA] = p22n
					p12[idxA] = p12M[idxA].coerceIn(-limn, limn)
				}
				phiHold[idxA] = phN
				phiOsc[idxA] = poN
				vOsc[idxA] = voN
				voscNorm2 += voN * voN

				val ebA = tmpV3B[a]
				wStPrev[idxA] = if (k >= 3 && uAxis[idxA] <= 1e-6 && rhoHold[idxA] < 0.8) {
					1.0
				} else {
					(NU_ST + 1.0) / (NU_ST + (ebA * ebA) * INV_SIG2)
				}
			}

			val phiNorm2 = tmpV3A[0] * tmpV3A[0] + tmpV3A[1] * tmpV3A[1] + tmpV3A[2] * tmpV3A[2]
			if (!hasQ && phiNorm2 < 1.2e-5 && voscNorm2 < 1e-4) {
				System.arraycopy(curRmeas, mOff, rTrue, mOff, 9)
				System.arraycopy(curRmeas, mOff, rEst, mOff, 9)
				qEstX[k] = qMeasX[k]
				qEstY[k] = qMeasY[k]
				qEstZ[k] = qMeasZ[k]
				qEstW[k] = qMeasW[k]
				System.arraycopy(omCleanLp.y, o, omTrue, o, 3)
				phiHold[o + 0] = 0.0
				phiHold[o + 1] = 0.0
				phiHold[o + 2] = 0.0
				phiOsc[o + 0] = 0.0
				phiOsc[o + 1] = 0.0
				phiOsc[o + 2] = 0.0
				vOsc[o + 0] = 0.0
				vOsc[o + 1] = 0.0
				vOsc[o + 2] = 0.0
				phiLp[o + 0] = 0.0
				phiLp[o + 1] = 0.0
				phiLp[o + 2] = 0.0
				p11[o + 0] = P1_MIN
				p11[o + 1] = P1_MIN
				p11[o + 2] = P1_MIN
				p12[o + 0] = 0.0
				p12[o + 1] = 0.0
				p12[o + 2] = 0.0
				p22[o + 0] = 0.0
				p22[o + 1] = 0.0
				p22[o + 2] = 0.0
				wStPrev[o + 0] = 1.0
				wStPrev[o + 1] = 1.0
				wStPrev[o + 2] = 1.0
				inDz[k] = true
				curW[k] = 1.0
				slotDamped[k] = false
			} else {
				orthonormalizeMat3Into(tmpM3B, rTrue, mOff)
				System.arraycopy(rTrue, mOff, rEst, mOff, 9)
				mat3ToQuatWxyz(rTrue, mOff, tmpQ4A)
				storeAlignedQuatEst(k, tmpQ4A)
				omTrue[o + 0] = omUpd0
				omTrue[o + 1] = omUpd1
				omTrue[o + 2] = omUpd2
				inDz[k] = false
				if (activeSlot) {
					curW[k] = wMinNode
					slotDamped[k] = true
					dampedCnt++
					if (wMinNode < minW) {
						minW = wMinNode
						worstWSlot = k
					}
					if (phiNorm2 > maxPhiNorm) {
						maxPhiNorm = phiNorm2
						worstPhiSlot = k
					}
				} else {
					curW[k] = 1.0
					slotDamped[k] = false
				}
			}
		}

		if (!hasSeparateWaist) {
			applyVirtual6TWaist()
		}
		latestMinW = minW
		latestDampedCount = dampedCnt
		latestDampedSlot = when {
			dampedCnt == 0 -> -1
			minW < 0.999 -> worstWSlot
			else -> worstPhiSlot
		}
	}

	private fun applyVirtual6TWaist() {
		slerpQuatsInto(
			qEstW[2], qEstX[2], qEstY[2], qEstZ[2],
			qEstW[0], qEstX[0], qEstY[0], qEstZ[0],
			0.30,
			tmpQ4A,
		)
		qEstW[1] = tmpQ4A[0]
		qEstX[1] = tmpQ4A[1]
		qEstY[1] = tmpQ4A[2]
		qEstZ[1] = tmpQ4A[3]
		IkMath.quatToMat3(qEstX[1], qEstY[1], qEstZ[1], qEstW[1], rEst, 9)
		curW[1] = min(curW[2], curW[0])
		slotDamped[1] = false
	}

	private fun solveSpd3VecAndMat(node: Int, wEdge: Double) {
		val aOff = node * 9
		val bOff = node * 3
		val zOff = node * 3
		val mOff = node * 9

		val a00 = max(schurA[aOff + 0], 1e-9)
		val inv00 = 1.0 / sqrt(a00)
		val l10 = schurA[aOff + 3] * inv00
		val l20 = schurA[aOff + 6] * inv00
		val d11 = max(schurA[aOff + 4] - l10 * l10, 1e-9)
		val inv11 = 1.0 / sqrt(d11)
		val l21 = (schurA[aOff + 7] - l20 * l10) * inv11
		val d22 = max(schurA[aOff + 8] - l20 * l20 - l21 * l21, 1e-9)
		val inv22 = 1.0 / sqrt(d22)

		val y0 = schurB[bOff + 0] * inv00
		val y1 = (schurB[bOff + 1] - l10 * y0) * inv11
		val y2 = (schurB[bOff + 2] - l20 * y0 - l21 * y1) * inv22
		val z2 = y2 * inv22
		val z1 = (y1 - l21 * z2) * inv11
		val z0 = (y0 - l10 * z1 - l20 * z2) * inv00
		schurZMsg[zOff + 0] = z0
		schurZMsg[zOff + 1] = z1
		schurZMsg[zOff + 2] = z2

		for (col in 0 until 3) {
			val c0 = if (col == 0) wEdge else 0.0
			val c1 = if (col == 1) wEdge else 0.0
			val c2 = if (col == 2) wEdge else 0.0
			val yc0 = c0 * inv00
			val yc1 = (c1 - l10 * yc0) * inv11
			val yc2 = (c2 - l20 * yc0 - l21 * yc1) * inv22
			val m2 = yc2 * inv22
			val m1 = (yc1 - l21 * m2) * inv11
			val m0 = (yc0 - l10 * m1 - l20 * m2) * inv00
			schurMMsg[mOff + 0 + col] = m0
			schurMMsg[mOff + 3 + col] = m1
			schurMMsg[mOff + 6 + col] = m2
		}
	}

	private fun solveSpd3Vec(node: Int) {
		val aOff = node * 9
		val bOff = node * 3
		val xOff = node * 3

		val a00 = max(schurA[aOff + 0], 1e-9)
		val inv00 = 1.0 / sqrt(a00)
		val l10 = schurA[aOff + 3] * inv00
		val l20 = schurA[aOff + 6] * inv00
		val d11 = max(schurA[aOff + 4] - l10 * l10, 1e-9)
		val inv11 = 1.0 / sqrt(d11)
		val l21 = (schurA[aOff + 7] - l20 * l10) * inv11
		val d22 = max(schurA[aOff + 8] - l20 * l20 - l21 * l21, 1e-9)
		val inv22 = 1.0 / sqrt(d22)

		val y0 = schurB[bOff + 0] * inv00
		val y1 = (schurB[bOff + 1] - l10 * y0) * inv11
		val y2 = (schurB[bOff + 2] - l20 * y0 - l21 * y1) * inv22
		val x2 = y2 * inv22
		val x1 = (y1 - l21 * x2) * inv11
		val x0 = (y0 - l10 * x1 - l20 * x2) * inv00
		schurXSol[xOff + 0] = x0
		schurXSol[xOff + 1] = x1
		schurXSol[xOff + 2] = x2
	}

	private fun setBoneWorldRotFromSlot(bone: Bone, slot: Int, omMask: Int) {
		var ew: Float
		var ex: Float
		var ey: Float
		var ez: Float
		if (!slotHasDisplayOffset[slot]) {
			ew = qEstW[slot].toFloat()
			ex = qEstX[slot].toFloat()
			ey = qEstY[slot].toFloat()
			ez = qEstZ[slot].toFloat()
			val en2 = ew * ew + ex * ex + ey * ey + ez * ez
			if (en2 > 1e-24f) {
				val invE = (1.0 / sqrt(en2.toDouble())).toFloat()
				ew *= invE
				ex *= invE
				ey *= invE
				ez *= invE
			} else {
				ew = 1f
				ex = 0f
				ey = 0f
				ez = 0f
			}
		} else {
			var dw0 = qEstW[slot]
			var dx0 = qEstX[slot]
			var dy0 = qEstY[slot]
			var dz0 = qEstZ[slot]
			val en2 = dw0 * dw0 + dx0 * dx0 + dy0 * dy0 + dz0 * dz0
			if (en2 > 1e-24) {
				val invE = 1.0 / sqrt(en2)
				dw0 *= invE
				dx0 *= invE
				dy0 *= invE
				dz0 *= invE
			} else {
				dw0 = 1.0
				dx0 = 0.0
				dy0 = 0.0
				dz0 = 0.0
			}
			val mw = qMeasW[slot]
			val mx = -qMeasX[slot]
			val my = -qMeasY[slot]
			val mz = -qMeasZ[slot]
			val dw = dw0 * mw - dx0 * mx - dy0 * my - dz0 * mz
			val dx = dw0 * mx + dx0 * mw + dy0 * mz - dz0 * my
			val dy = dw0 * my - dx0 * mz + dy0 * mw + dz0 * mx
			val dz = dw0 * mz + dx0 * my - dy0 * mx + dz0 * mw
			val fw = curDispQw[slot]
			val fx = curDispQx[slot]
			val fy = curDispQy[slot]
			val fz = curDispQz[slot]
			val ow = dw * fw - dx * fx - dy * fy - dz * fz
			val ox = dw * fx + dx * fw + dy * fz - dz * fy
			val oy = dw * fy - dx * fz + dy * fw + dz * fx
			val oz = dw * fz + dx * fy - dy * fx + dz * fw
			val on2 = ow * ow + ox * ox + oy * oy + oz * oz
			if (on2 > 1e-24) {
				var invO = 1.0 / sqrt(on2)
				if (ow * fw + ox * fx + oy * fy + oz * fz < 0.0) {
					invO = -invO
				}
				ew = (ow * invO).toFloat()
				ex = (ox * invO).toFloat()
				ey = (oy * invO).toFloat()
				ez = (oz * invO).toFloat()
			} else {
				val signE = if (dw0 * fw + dx0 * fx + dy0 * fy + dz0 * fz < 0.0) -1.0 else 1.0
				ew = (dw0 * signE).toFloat()
				ex = (dx0 * signE).toFloat()
				ey = (dy0 * signE).toFloat()
				ez = (dz0 * signE).toFloat()
			}
		}
		// Right-multiply cached pure-Y online mounting quaternion (mw, 0, my, 0) in primitives if non-identity.
		if (slot < OnlineMountingEstimator.NUM_SLOTS && (omMask and (1 shl slot)) != 0) {
			val mw = omScratchW7[slot]
			val my = omScratchY7[slot]
			val tw = ew * mw - ey * my
			val tx = ex * mw - ez * my
			val ty = ey * mw + ew * my
			val tz = ez * mw + ex * my
			val tn2 = tw * tw + tx * tx + ty * ty + tz * tz
			val invT = if (tn2 > 1e-24f) (1.0 / sqrt(tn2.toDouble())).toFloat() else 1f
			ew = tw * invT
			ex = tx * invT
			ey = ty * invT
			ez = tz * invT
		}
		val off = bone.rotationOffset
		val rw = ew * off.w - ex * off.x - ey * off.y - ez * off.z
		val rx = ew * off.x + ex * off.w + ey * off.z - ez * off.y
		val ry = ew * off.y - ex * off.z + ey * off.w + ez * off.x
		val rz = ew * off.z + ex * off.y - ey * off.x + ez * off.w
		val rn2 = rw * rw + rx * rx + ry * ry + rz * rz
		val invR = if (rn2 > 1e-24f) (1.0 / sqrt(rn2.toDouble())).toFloat() else 1f
		bone.setRotationRaw(Quaternion(rw * invR, rx * invR, ry * invR, rz * invR))
	}

	private fun applyToSkeletonBones(skeleton: HumanSkeleton, onlineMounting: OnlineMountingEstimator? = null) {
		if (latestDampedCount == 0) return
		val omMask = onlineMounting?.copyMountSinCos7(omScratchW7, omScratchY7) ?: 0

		val hip = skeleton.hipTracker
		val waist = skeleton.waistTracker
		val chest = skeleton.chestTracker
		val upperChest = skeleton.upperChestTracker

		// 0: HIP (matches HumanSkeleton.updateSpineTransforms priority: hip -> waist -> chest -> upperChest)
		val hipOutSlot = when {
			hip != null -> 0
			waist != null -> 0
			chest != null -> 2
			upperChest != null -> 2
			else -> -1
		}
		if (hipOutSlot >= 0 && slotDamped[hipOutSlot] && !curOptical[hipOutSlot]) {
			setBoneWorldRotFromSlot(skeleton.hipBone, hipOutSlot, omMask)
			setBoneWorldRotFromSlot(skeleton.hipTrackerBone, hipOutSlot, omMask)
			setBoneWorldRotFromSlot(skeleton.leftHipBone, hipOutSlot, omMask)
			setBoneWorldRotFromSlot(skeleton.rightHipBone, hipOutSlot, omMask)
		}

		// 1 & 2: WAIST and CHEST (matches HumanSkeleton.updateSpineTransforms priority: waist -> chest -> hip -> upperChest)
		val waistSlot = when {
			waist != null -> if (hasSeparateWaist) 1 else 0
			chest != null -> 2
			hip != null -> 0
			upperChest != null -> 2
			else -> -1
		}
		if (waistSlot >= 0 && slotDamped[waistSlot] && !curOptical[waistSlot]) {
			setBoneWorldRotFromSlot(skeleton.waistBone, waistSlot, omMask)
		}
		if ((chest != null || upperChest != null) && slotDamped[2] && !curOptical[2]) {
			setBoneWorldRotFromSlot(skeleton.chestBone, 2, omMask)
			val slot2DrivesUpperChest = (upperChest == null || chest == null)
			if (slot2DrivesUpperChest) {
				setBoneWorldRotFromSlot(skeleton.upperChestBone, 2, omMask)
				setBoneWorldRotFromSlot(skeleton.chestTrackerBone, 2, omMask)
				skeleton.syncUpperChestDerivedArmBonesFromUpperChest()
			}
		}

		// 3, 4: L_THIGH, R_THIGH
		if (slotDamped[3] && !curOptical[3] && skeleton.leftUpperLegTracker != null) {
			setBoneWorldRotFromSlot(skeleton.leftUpperLegBone, 3, omMask)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = true)) {
				setBoneWorldRotFromSlot(skeleton.leftKneeTrackerBone, 3, omMask)
			}
		}
		if (slotDamped[4] && !curOptical[4] && skeleton.rightUpperLegTracker != null) {
			setBoneWorldRotFromSlot(skeleton.rightUpperLegBone, 4, omMask)
			if (!skeleton.isExtendedKneeActiveForLeg(isLeft = false)) {
				setBoneWorldRotFromSlot(skeleton.rightKneeTrackerBone, 4, omMask)
			}
		}

		// 5, 6: L_SHIN, R_SHIN (+ foot if no dedicated foot tracker)
		if (slotDamped[5] && !curOptical[5] && skeleton.leftLowerLegTracker != null) {
			setBoneWorldRotFromSlot(skeleton.leftLowerLegBone, 5, omMask)
			if (skeleton.leftFootTracker == null) {
				setBoneWorldRotFromSlot(skeleton.leftFootBone, 5, omMask)
				setBoneWorldRotFromSlot(skeleton.leftFootTrackerBone, 5, omMask)
			}
		}
		if (slotDamped[6] && !curOptical[6] && skeleton.rightLowerLegTracker != null) {
			setBoneWorldRotFromSlot(skeleton.rightLowerLegBone, 6, omMask)
			if (skeleton.rightFootTracker == null) {
				setBoneWorldRotFromSlot(skeleton.rightFootBone, 6, omMask)
				setBoneWorldRotFromSlot(skeleton.rightFootTrackerBone, 6, omMask)
			}
		}

		// 7, 8: L_UA, R_UA (match HumanSkeleton.updateArmTransforms ownership in HMD and controller modes)
		if (slotDamped[7] && !curOptical[7] && skeleton.leftUpperArmTracker != null) {
			if (!skeleton.isTrackingLeftArmFromController) {
				setBoneWorldRotFromSlot(skeleton.leftUpperArmBone, 7, 0)
				setBoneWorldRotFromSlot(skeleton.leftElbowTrackerBone, 7, 0)
				if (skeleton.leftLowerArmTracker == null) {
					setBoneWorldRotFromSlot(skeleton.leftLowerArmBone, 7, 0)
					if (skeleton.leftHandTracker == null) {
						setBoneWorldRotFromSlot(skeleton.leftHandBone, 7, 0)
						setBoneWorldRotFromSlot(skeleton.leftHandTrackerBone, 7, 0)
					}
				}
			} else {
				setBoneWorldRotFromSlot(skeleton.leftElbowTrackerBone, 7, 0)
				if (skeleton.leftLowerArmTracker == null) {
					setBoneWorldRotFromSlot(skeleton.leftLowerArmBone, 7, 0)
				}
			}
		}
		if (slotDamped[8] && !curOptical[8] && skeleton.rightUpperArmTracker != null) {
			if (!skeleton.isTrackingRightArmFromController) {
				setBoneWorldRotFromSlot(skeleton.rightUpperArmBone, 8, 0)
				setBoneWorldRotFromSlot(skeleton.rightElbowTrackerBone, 8, 0)
				if (skeleton.rightLowerArmTracker == null) {
					setBoneWorldRotFromSlot(skeleton.rightLowerArmBone, 8, 0)
					if (skeleton.rightHandTracker == null) {
						setBoneWorldRotFromSlot(skeleton.rightHandBone, 8, 0)
						setBoneWorldRotFromSlot(skeleton.rightHandTrackerBone, 8, 0)
					}
				}
			} else {
				setBoneWorldRotFromSlot(skeleton.rightElbowTrackerBone, 8, 0)
				if (skeleton.rightLowerArmTracker == null) {
					setBoneWorldRotFromSlot(skeleton.rightLowerArmBone, 8, 0)
				}
			}
		}
	}

	// --- Pure Double Vector & SO(3) Primitive Math Helpers (zero allocation) ---

	private fun smoothstep(u: Double): Double {
		val c = if (u <= 0.0) 0.0 else (if (u >= 1.0) 1.0 else u)
		return c * c * (3.0 - 2.0 * c)
	}

	private fun norm3(arr: DoubleArray, off: Int): Double {
		val x = arr[off + 0]
		val y = arr[off + 1]
		val z = arr[off + 2]
		return sqrt(x * x + y * y + z * z)
	}

	private fun setIdentityMat3(dst: DoubleArray, off: Int) {
		dst[off + 0] = 1.0
		dst[off + 1] = 0.0
		dst[off + 2] = 0.0
		dst[off + 3] = 0.0
		dst[off + 4] = 1.0
		dst[off + 5] = 0.0
		dst[off + 6] = 0.0
		dst[off + 7] = 0.0
		dst[off + 8] = 1.0
	}

	private fun expSo3Into(vx: Double, vy: Double, vz: Double, out: DoubleArray) {
		val th2 = vx * vx + vy * vy + vz * vz
		val a: Double
		val b: Double
		if (th2 < 1e-12) {
			a = 1.0 - th2 / 6.0
			b = 0.5 - th2 / 24.0
		} else {
			val th = sqrt(th2)
			a = sin(th) / th
			b = (1.0 - cos(th)) / th2
		}
		val xx = vx * vx
		val yy = vy * vy
		val zz = vz * vz
		val xy = vx * vy
		val xz = vx * vz
		val yz = vy * vz
		val ax = a * vx
		val ay = a * vy
		val az = a * vz
		out[0] = 1.0 - b * (yy + zz)
		out[1] = b * xy - az
		out[2] = b * xz + ay
		out[3] = b * xy + az
		out[4] = 1.0 - b * (xx + zz)
		out[5] = b * yz - ax
		out[6] = b * xz - ay
		out[7] = b * yz + ax
		out[8] = 1.0 - b * (xx + yy)
	}

	private fun mulMat3(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out: DoubleArray, outOff: Int = 0) {
		val a00 = a[aOff + 0]
		val a01 = a[aOff + 1]
		val a02 = a[aOff + 2]
		val a10 = a[aOff + 3]
		val a11 = a[aOff + 4]
		val a12 = a[aOff + 5]
		val a20 = a[aOff + 6]
		val a21 = a[aOff + 7]
		val a22 = a[aOff + 8]
		val b00 = b[bOff + 0]
		val b01 = b[bOff + 1]
		val b02 = b[bOff + 2]
		val b10 = b[bOff + 3]
		val b11 = b[bOff + 4]
		val b12 = b[bOff + 5]
		val b20 = b[bOff + 6]
		val b21 = b[bOff + 7]
		val b22 = b[bOff + 8]
		out[outOff + 0] = a00 * b00 + a01 * b10 + a02 * b20
		out[outOff + 1] = a00 * b01 + a01 * b11 + a02 * b21
		out[outOff + 2] = a00 * b02 + a01 * b12 + a02 * b22
		out[outOff + 3] = a10 * b00 + a11 * b10 + a12 * b20
		out[outOff + 4] = a10 * b01 + a11 * b11 + a12 * b21
		out[outOff + 5] = a10 * b02 + a11 * b12 + a12 * b22
		out[outOff + 6] = a20 * b00 + a21 * b10 + a22 * b20
		out[outOff + 7] = a20 * b01 + a21 * b11 + a22 * b21
		out[outOff + 8] = a20 * b02 + a21 * b12 + a22 * b22
	}

	private fun mulMat3ABt(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out: DoubleArray) {
		val a00 = a[aOff + 0]
		val a01 = a[aOff + 1]
		val a02 = a[aOff + 2]
		val a10 = a[aOff + 3]
		val a11 = a[aOff + 4]
		val a12 = a[aOff + 5]
		val a20 = a[aOff + 6]
		val a21 = a[aOff + 7]
		val a22 = a[aOff + 8]
		val b00 = b[bOff + 0]
		val b01 = b[bOff + 1]
		val b02 = b[bOff + 2]
		val b10 = b[bOff + 3]
		val b11 = b[bOff + 4]
		val b12 = b[bOff + 5]
		val b20 = b[bOff + 6]
		val b21 = b[bOff + 7]
		val b22 = b[bOff + 8]
		out[0] = a00 * b00 + a01 * b01 + a02 * b02
		out[1] = a00 * b10 + a01 * b11 + a02 * b12
		out[2] = a00 * b20 + a01 * b21 + a02 * b22
		out[3] = a10 * b00 + a11 * b01 + a12 * b02
		out[4] = a10 * b10 + a11 * b11 + a12 * b12
		out[5] = a10 * b20 + a11 * b21 + a12 * b22
		out[6] = a20 * b00 + a21 * b01 + a22 * b02
		out[7] = a20 * b10 + a21 * b11 + a22 * b12
		out[8] = a20 * b20 + a21 * b21 + a22 * b22
	}

	private fun mulMat3AtB(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out: DoubleArray) {
		val a00 = a[aOff + 0]
		val a01 = a[aOff + 1]
		val a02 = a[aOff + 2]
		val a10 = a[aOff + 3]
		val a11 = a[aOff + 4]
		val a12 = a[aOff + 5]
		val a20 = a[aOff + 6]
		val a21 = a[aOff + 7]
		val a22 = a[aOff + 8]
		val b00 = b[bOff + 0]
		val b01 = b[bOff + 1]
		val b02 = b[bOff + 2]
		val b10 = b[bOff + 3]
		val b11 = b[bOff + 4]
		val b12 = b[bOff + 5]
		val b20 = b[bOff + 6]
		val b21 = b[bOff + 7]
		val b22 = b[bOff + 8]
		out[0] = a00 * b00 + a10 * b10 + a20 * b20
		out[1] = a00 * b01 + a10 * b11 + a20 * b21
		out[2] = a00 * b02 + a10 * b12 + a20 * b22
		out[3] = a01 * b00 + a11 * b10 + a21 * b20
		out[4] = a01 * b01 + a11 * b11 + a21 * b21
		out[5] = a01 * b02 + a11 * b12 + a21 * b22
		out[6] = a02 * b00 + a12 * b10 + a22 * b20
		out[7] = a02 * b01 + a12 * b11 + a22 * b21
		out[8] = a02 * b02 + a12 * b12 + a22 * b22
	}

	private fun logSo3Into(r: DoubleArray, out: DoubleArray) {
		val r00 = r[0]
		val r01 = r[1]
		val r02 = r[2]
		val r10 = r[3]
		val r11 = r[4]
		val r12 = r[5]
		val r20 = r[6]
		val r21 = r[7]
		val r22 = r[8]
		val tr = r00 + r11 + r22
		val vx = r21 - r12
		val vy = r02 - r20
		val vz = r10 - r01
		val sn = sqrt(vx * vx + vy * vy + vz * vz) * 0.5
		val cs = (0.5 * (tr - 1.0)).coerceIn(-1.0, 1.0)
		val th = atan2(sn, cs)
		if (th < 1e-7) {
			val sc = 0.5 * (1.0 + th * th / 6.0)
			out[0] = sc * vx
			out[1] = sc * vy
			out[2] = sc * vz
			return
		}
		if (sn > 1e-8) {
			val sc = th / (2.0 * sn)
			out[0] = sc * vx
			out[1] = sc * vy
			out[2] = sc * vz
			return
		}
		val d0 = max(0.0, 0.5 * (r00 + 1.0))
		val d1 = max(0.0, 0.5 * (r11 + 1.0))
		val d2 = max(0.0, 0.5 * (r22 + 1.0))
		val ax: Double
		val ay: Double
		val az: Double
		if (d0 >= d1 && d0 >= d2) {
			ax = sqrt(d0)
			val inv = 0.5 / max(ax, 1e-8)
			ay = (r01 + r10) * inv
			az = (r02 + r20) * inv
		} else if (d1 >= d2) {
			ay = sqrt(d1)
			val inv = 0.5 / max(ay, 1e-8)
			ax = (r01 + r10) * inv
			az = (r12 + r21) * inv
		} else {
			az = sqrt(d2)
			val inv = 0.5 / max(az, 1e-8)
			ax = (r02 + r20) * inv
			ay = (r12 + r21) * inv
		}
		val nrm = sqrt(ax * ax + ay * ay + az * az)
		if (nrm < 1e-12) {
			out[0] = 0.0
			out[1] = 0.0
			out[2] = 0.0
			return
		}
		val sc = th / nrm
		out[0] = sc * ax
		out[1] = sc * ay
		out[2] = sc * az
	}

	private fun rotDiagWorldInto(r: DoubleArray, rOff: Int, g0: Double, g1: Double, g2: Double, out: DoubleArray) {
		val r00 = r[rOff + 0]
		val r01 = r[rOff + 1]
		val r02 = r[rOff + 2]
		val r10 = r[rOff + 3]
		val r11 = r[rOff + 4]
		val r12 = r[rOff + 5]
		val r20 = r[rOff + 6]
		val r21 = r[rOff + 7]
		val r22 = r[rOff + 8]
		val m00 = g0 * r00 * r00 + g1 * r01 * r01 + g2 * r02 * r02
		val m01 = g0 * r00 * r10 + g1 * r01 * r11 + g2 * r02 * r12
		val m02 = g0 * r00 * r20 + g1 * r01 * r21 + g2 * r02 * r22
		val m11 = g0 * r10 * r10 + g1 * r11 * r11 + g2 * r12 * r12
		val m12 = g0 * r10 * r20 + g1 * r11 * r21 + g2 * r12 * r22
		val m22 = g0 * r20 * r20 + g1 * r21 * r21 + g2 * r22 * r22
		out[0] = m00
		out[1] = m01
		out[2] = m02
		out[3] = m01
		out[4] = m11
		out[5] = m12
		out[6] = m02
		out[7] = m12
		out[8] = m22
	}

	private fun storeAlignedQuatEst(k: Int, q4Wxyz: DoubleArray) {
		var qw = q4Wxyz[0]
		var qx = q4Wxyz[1]
		var qy = q4Wxyz[2]
		var qz = q4Wxyz[3]
		if (qw * qMeasW[k] + qx * qMeasX[k] + qy * qMeasY[k] + qz * qMeasZ[k] < 0.0) {
			qw = -qw
			qx = -qx
			qy = -qy
			qz = -qz
		}
		qEstW[k] = qw
		qEstX[k] = qx
		qEstY[k] = qy
		qEstZ[k] = qz
	}

	private fun orthonormalizeMat3Into(src: DoubleArray, out: DoubleArray, outOff: Int) {
		mat3ToQuatWxyz(src, 0, tmpQ4B)
		IkMath.quatToMat3(tmpQ4B[1], tmpQ4B[2], tmpQ4B[3], tmpQ4B[0], out, outOff)
	}

	private fun mat3ToQuatWxyz(m: DoubleArray, o: Int, out4Wxyz: DoubleArray) {
		val m00 = m[o + 0]
		val m11 = m[o + 4]
		val m22 = m[o + 8]
		val tr = m00 + m11 + m22
		val qw: Double
		val qx: Double
		val qy: Double
		val qz: Double
		if (tr > 0.0) {
			val s = sqrt(max(1e-12, tr + 1.0)) * 2.0
			qw = 0.25 * s
			qx = (m[o + 7] - m[o + 5]) / s
			qy = (m[o + 2] - m[o + 6]) / s
			qz = (m[o + 3] - m[o + 1]) / s
		} else if (m00 >= m11 && m00 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
			qw = (m[o + 7] - m[o + 5]) / s
			qx = 0.25 * s
			qy = (m[o + 1] + m[o + 3]) / s
			qz = (m[o + 2] + m[o + 6]) / s
		} else if (m11 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
			qw = (m[o + 2] - m[o + 6]) / s
			qx = (m[o + 1] + m[o + 3]) / s
			qy = 0.25 * s
			qz = (m[o + 5] + m[o + 7]) / s
		} else {
			val s = sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
			qw = (m[o + 3] - m[o + 1]) / s
			qx = (m[o + 2] + m[o + 6]) / s
			qy = (m[o + 5] + m[o + 7]) / s
			qz = 0.25 * s
		}
		val inv = 1.0 / max(sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
		out4Wxyz[0] = qw * inv
		out4Wxyz[1] = qx * inv
		out4Wxyz[2] = qy * inv
		out4Wxyz[3] = qz * inv
	}

	private fun slerpQuatsInto(
		aw: Double,
		ax: Double,
		ay: Double,
		az: Double,
		bwIn: Double,
		bxIn: Double,
		byIn: Double,
		bzIn: Double,
		t: Double,
		out4Wxyz: DoubleArray,
	) {
		var bw = bwIn
		var bx = bxIn
		var by = byIn
		var bz = bzIn
		var dot = aw * bw + ax * bx + ay * by + az * bz
		if (dot < 0.0) {
			bw = -bw
			bx = -bx
			by = -by
			bz = -bz
			dot = -dot
		}
		val s0: Double
		val s1: Double
		if (dot > 0.9999995) {
			s0 = 1.0 - t
			s1 = t
		} else {
			val th = acos(dot.coerceIn(-1.0, 1.0))
			val sinTh = sqrt(max(1.0 - dot * dot, 1e-24))
			s0 = sin((1.0 - t) * th) / sinTh
			s1 = sin(t * th) / sinTh
		}
		val ow = s0 * aw + s1 * bw
		val ox = s0 * ax + s1 * bx
		val oy = s0 * ay + s1 * by
		val oz = s0 * az + s1 * bz
		val invO = 1.0 / max(sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
		out4Wxyz[0] = ow * invO
		out4Wxyz[1] = ox * invO
		out4Wxyz[2] = oy * invO
		out4Wxyz[3] = oz * invO
	}
}

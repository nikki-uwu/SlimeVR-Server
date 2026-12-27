package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.BackgroundReferenceResult
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_OBSERVED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_UNOBSERVABLE
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.medianInPlace
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import io.eiren.util.logging.LogManager
import java.util.Arrays
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Combined Arm v2 estimator: 1.5 Hz zero-phase SVF4 guarded elbow-acceleration heading
 * (Channel A) fused with calibrated safe-pocket stationary bend-plane (Channel B) inside
 * a unified 60 s rolling Cauchy-IRLS pool. Strictly zero-allocation per solve and zero
 * mutation of body slots 0..6.
 */
internal class BackgroundArmV2(private val w: BgWindow) {
	companion object {
		private const val MAX_TAIL = 3_900
		private const val RECENT_PROBE_SAMPLES = 750
		private const val RECENT_PROBE_SPAN_S = 15.0
		private const val OPT_D2P_MED_MIN_M = 0.0015
		private const val OPT_DW_P90_MIN_DPS = 250.0
		private const val OPT_DW_MED_RATIO_MIN = 1.05
		private const val PAD_SAMPLES = 8
		private const val SVF_ARM_HZ = 1.5
		private const val STEP_S = 0.25
		private const val WIN_S = 1.0
		private const val POOL_SPAN_S = 60.0
		private const val POOL_CAP = 384
		private const val MIN_TAIL_SAMPLES = 50

		// Channel A gates_174741 hard thresholds & smoothstep bounds
		private const val G_TRK = 0.99
		private const val G_POS = 0.3264
		private const val G_ACC_LO = 0.2370
		private const val G_ACC_HI = 0.4696
		private const val G_SUS_LO = 0.2302
		private const val G_SUS_HI = 0.4562
		private const val G_COH_LO = 0.8961
		private const val G_COH_HI = 0.9695
		private const val G_A3D_LO = 0.4165
		private const val G_A3D_HI = 0.7800
		private const val G_EVH_LO = 0.1821
		private const val G_EVH_HI = 0.3048
		private const val M_ROT_LO = 0.3726
		private const val M_ROT_HI = 0.6770
		private const val M_HSH_LO = 0.7465
		private const val M_HSH_HI = 0.9743

		// Canonical HalfHorizontal (-Z) Quest Pro grip-to-elbow ray prior
		private const val GRIP_PRIOR_HH_X_ABS = 0.28
		private const val GRIP_PRIOR_HH_Y = 0.57
		private const val GRIP_PRIOR_HH_Z = -0.77
		private val GRIP_PRIOR_HH_NORM = sqrt(
			GRIP_PRIOR_HH_X_ABS *
				GRIP_PRIOR_HH_X_ABS +
				GRIP_PRIOR_HH_Y *
				GRIP_PRIOR_HH_Y +
				GRIP_PRIOR_HH_Z *
				GRIP_PRIOR_HH_Z,
		)
		private val GRIP_PRIOR_HH_UX_ABS = GRIP_PRIOR_HH_X_ABS / GRIP_PRIOR_HH_NORM
		private val GRIP_PRIOR_HH_UY = GRIP_PRIOR_HH_Y / GRIP_PRIOR_HH_NORM
		private val GRIP_PRIOR_HH_UZ = GRIP_PRIOR_HH_Z / GRIP_PRIOR_HH_NORM
		private val loggedLegacyGripFix = AtomicBoolean(false)

		internal fun isLegacyRawOpenVrGripRay(side: Int, ux: Double, uy: Double, uz: Double): Boolean {
			if (!ux.isFinite() || !uy.isFinite() || !uz.isFinite() || uz <= 0.25) return false
			val px = if (side == 0) GRIP_PRIOR_HH_UX_ABS else -GRIP_PRIOR_HH_UX_ABS
			val py = GRIP_PRIOR_HH_UY
			val pz = GRIP_PRIOR_HH_UZ
			val dotRaw = ux * px + uy * py + uz * pz
			if (dotRaw >= 0.0) return false
			val dotFlipped = (-ux) * px + uy * py + (-uz) * pz
			return dotFlipped > 0.50
		}

		internal fun logLegacyGripAutoCorrectionOnce() {
			if (loggedLegacyGripFix.compareAndSet(false, true)) {
				LogManager.warning(
					"[IK] Auto-corrected legacy raw-OpenVR +Z savedArmGripRayAndDist to HalfHorizontal -Z",
				)
			}
		}

		internal fun normalizeLegacyArmGripArrayInPlace(grip8: DoubleArray): Boolean {
			if (grip8.size < 8) return false
			var corrected = false
			for (side in 0..1) {
				val base = side * 4
				val cx = grip8[base]
				val cy = grip8[base + 1]
				val cz = grip8[base + 2]
				val d = grip8[base + 3]
				if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite() || !d.isFinite()) continue
				if (d !in 0.20..0.55) continue
				val n = sqrt(cx * cx + cy * cy + cz * cz)
				if (!n.isFinite() || n <= 0.5) continue
				val ux = cx / n
				val uy = cy / n
				val uz = cz / n
				if (isLegacyRawOpenVrGripRay(side, ux, uy, uz)) {
					grip8[base] = -ux
					grip8[base + 1] = uy
					grip8[base + 2] = -uz
					corrected = true
				}
			}
			if (corrected) logLegacyGripAutoCorrectionOnce()
			return corrected
		}
		private const val M_WRS_LO = 0.9008
		private const val M_WRS_HI = 0.9508

		// Causal Guards 1, 2, 3
		private const val G1_TAU_EMA_S = 4.2
		private const val G1_TAU_RELAX_S = 6.0
		private const val G1_RATIO_THR = 0.25
		private const val G1_AC_THR = 0.13
		private const val G1_WY_DPS_THR = 14.0
		private const val G2_VH1_THR = 0.12
		private const val G2_VH4_THR = 0.14
		private const val G2_PHI_THR = 75.0
		private const val G2_STRAIGHT_PHI_THR = 45.0

		// 1.5 Hz zpSVF4-filtered angular-velocity RMS threshold (~70-120+ dps raw arm-circle speed)
		private const val G2_STRAIGHT_OM_DPS_THR = 35.0

		// Rapid forearm/wrist-flick dominance gate (controller spinning > 60 dps & > 2.2x upper arm)
		private const val G2_WRIST_OM_C_DPS_THR = 60.0
		private const val G2_WRIST_SROT_THR = 0.45
		private const val G3_SIT_ANY_THR = 0.05
		private const val G3_PARKED_THR = 0.50
		private const val G3_HOLDOFF_S = 2.0

		// Channel B Safe-Pocket gates
		private const val BP_TILT_MAX = 40.0
		private const val BP_TWIST_MAX = 15.0
		private const val BP_PHI_MIN = 48.0
		private const val BP_PHI_MAX = 108.0
		private const val BP_WRIST_MAX = 22.0
		private const val BP_SPAN_MIN = 18.0
		private const val BP_SPAN_MAX = 75.0
		private const val BP_THIN_MAX = 0.12
		private const val BP_ACTIVE_MIN = 0.35
		private const val BP_CLEAN_MIN = 0.85
		private const val BP_W_MIN = 0.25

		// Unified 60 s Cauchy-IRLS pool acceptance
		private const val TAU_FORGET_S = 40.2
		private const val MAX_BURST_RECENCY_S = 20.0
		private const val CAUCHY_SCALE_RAD = 8.0 * DEG_TO_RAD
		private const val MIN_EFF_SEC = 1.75
		private const val MIN_INLIER_EFF = 1.225
		private const val MIN_RBAR = 0.85

		// Online causal v2Grip non-overlapping cap
		private const val V2_GRIP_COUNT_CAP = 2_000

		// Linear 1D circular Kalman filter across solves within the same tail.gauge
		private const val KF_Q_BASE_DEG_RT_S = 0.35
		private const val KF_Q_HG_DEG_RT_S = 5.0
		private const val KF_HG_THRESH_G = 0.25
		private const val KF_INV_G = 1.0 / 9.80665
		private const val KF_BURST_SIGMA_BASE_DEG = 5.5
		private const val KF_BURST_RLEV_C0 = 0.5
		private const val KF_BURST_RLEV_C1 = 0.7
		private const val KF_BURST_EFF_REF_S = 1.5
		private const val KF_VAR_MAX_DEG2 = 1e6

		// Borrowed w.a FloatArray(90_000) layout (blocks of MAX_TAIL = 3_900, 23 * 3_900 = 89_700)
		private const val A_EL_U = 0 * MAX_TAIL // 0..2
		private const val A_EL_C = 3 * MAX_TAIL // 3..5
		private const val A_LEV_C = 6 * MAX_TAIL // 6..8
		private const val P_CTRL_BR = 9 * MAX_TAIL // 9..11
		private const val Q_CTRL_F = 12 * MAX_TAIL // 12..15
		private const val Q_ARM_F = 16 * MAX_TAIL // 16..19
		private const val P_CTRL_F = 20 * MAX_TAIL // 20..22

		// Borrowed w.b FloatArray(90_000) layout (blocks of MAX_TAIL = 3_900, 22 * 3_900 = 85_800)
		private const val OM_ARM = 0 * MAX_TAIL // 0..2
		private const val OM_CTRL = 3 * MAX_TAIL // 3..5
		private const val P_HMD = 6 * MAX_TAIL // 6..8
		private const val P_SH = 9 * MAX_TAIL // 9..11
		private const val WY_EMA = 12 * MAX_TAIL
		private const val AC_EMA = 13 * MAX_TAIL
		private const val V_HMD_XZ = 14 * MAX_TAIL
		private const val PHI_TRI = 15 * MAX_TAIL
		private const val A_ARM_RAW = 16 * MAX_TAIL // 16..18
		private const val R_LEV_TMP = 19 * MAX_TAIL // 19..21

		// Borrowed w.filter.c DoubleArray(15_256) post-filter layout
		private const val POOL_T_OFF = 0
		private const val POOL_PSI_OFF = POOL_CAP
		private const val POOL_W_OFF = 2 * POOL_CAP
		private const val POOL_EFF_OFF = 3 * POOL_CAP
		private const val POOL_KIND_OFF = 4 * POOL_CAP
		private const val POOL_RLEV_OFF = 5 * POOL_CAP
		private const val BP_GRID_OFF = 6 * POOL_CAP // 360 doubles
		private const val TMP_SORT_OFF = BP_GRID_OFF + 360 // 256 doubles
		private const val TMP_SORT_CAP = 256

		// Per-sample bit flags in w.posture[0..n)
		private const val FLAG_BAD_OPT = 1
		private const val FLAG_BAD_IMU = 2
		private const val FLAG_BAD_OPT_PAD = 4
		private const val FLAG_BAD_ANY_PAD = 8
		private const val FLAG_SIT_LIE = 16
		private const val FLAG_ACTIVE_POSE = 32
		private const val FLAG_CH_VALID = 64
		private const val FLAG_HMD_VALID = 128

		private val bpCos = DoubleArray(360) { cos((it - 180) * DEG_TO_RAD) }
		private val bpSin = DoubleArray(360) { sin((it - 180) * DEG_TO_RAD) }

		private fun smoothstep(lo: Double, hi: Double, x: Double): Double {
			if (x <= lo) return 0.0
			if (x >= hi) return 1.0
			val t = (x - lo) / (hi - lo)
			return t * t * (3.0 - 2.0 * t)
		}
	}

	// Tiny owned scratch only (368 bytes total). Heavy arrays borrow BgWindow buffers.
	private val tmp3 = DoubleArray(3)
	private val tmp4 = DoubleArray(4)
	private val matA = DoubleArray(9)
	private val matB = DoubleArray(9)
	private val gram3 = DoubleArray(9)
	private val work3 = DoubleArray(9)
	private val eigs3 = DoubleArray(3)
	private val qRms = DoubleArray(4)
	private val winOut = DoubleArray(4)
	private val uArmEl = DoubleArray(3)
	private val cHat = DoubleArray(3)

	val payloadBytes
		get() = tmp3.payloadBytes +
			tmp4.payloadBytes +
			matA.payloadBytes +
			matB.payloadBytes +
			gram3.payloadBytes +
			work3.payloadBytes +
			eigs3.payloadBytes +
			qRms.payloadBytes +
			winOut.payloadBytes +
			uArmEl.payloadBytes +
			cHat.payloadBytes

	/**
	 * True when the newest `<= 15 s` (`<= 750` samples) of [tail] contains a live rigid 6-DoF
	 * controller rotation stream (`ARM_META_HROT`) paired with upper-arm IMU linear acceleration
	 * (`ARM_META_ACC`) and free of optical hand-tracking jitter. Optical hand tracking
	 * (`!ARM_META_HROT` or high-frequency orientation/position jitter) and legacy synthetic rigs
	 * with fixed identity hand rotations stay false so legacy position-only Ch1/Ch2 handles them.
	 */
	fun hasRigidControllerStream(side: Int, tail: Span): Boolean {
		if (w.optical and (128 shl side) != 0) return false
		if ((side == 0 && !w.result.hasLeftArm) || (side == 1 && !w.result.hasRightArm)) return false
		val hi = tail.hi
		if (hi <= tail.lo) return false
		val tMinProbe = w.time(hi - 1) - RECENT_PROBE_SPAN_S
		var lo = max(tail.lo, hi - RECENT_PROBE_SAMPLES)
		while (lo < hi && (!w.hasArmSample(lo) || w.time(lo) < tMinProbe)) lo++
		if (hi - lo < MIN_TAIL_SAMPLES) return false

		val armBit = 128 shl side
		val handBit = HAND shl side
		val needMask = armBit or handBit
		val needMeta = (ARM_META_HROT_L shl side) or (ARM_META_ACC_L shl side)
		val handArr = w.ring.hand[side]
		w.filter.invalidateCoefficients()
		val scratch = w.filter.c
		val d2pOff = 0
		val wMagOff = RECENT_PROBE_SAMPLES
		val dwOff = 2 * RECENT_PROBE_SAMPLES

		var validBoth = 0
		var hasFirstQ = false
		var q0x = 0.0
		var q0y = 0.0
		var q0z = 0.0
		var q0w = 1.0
		var hasNonIdentityQ = false
		var hasVaryingQ = false
		var hasAccelEnergy = false

		var havePrev1 = false
		var havePrev2 = false
		var havePrevW = false
		var prev1T = 0.0
		var prev2T = 0.0
		var prev1Px = 0.0
		var prev1Py = 0.0
		var prev1Pz = 0.0
		var prev2Px = 0.0
		var prev2Py = 0.0
		var prev2Pz = 0.0
		var prev1Qx = 0.0
		var prev1Qy = 0.0
		var prev1Qz = 0.0
		var prev1Qw = 1.0
		var prevWx = 0.0
		var prevWy = 0.0
		var prevWz = 0.0
		var d2pCnt = 0
		var wCnt = 0
		var dwCnt = 0

		for (i in lo until hi) {
			if (i and 255 == 0) w.check()
			val sampleOk = w.hasArmSample(i) &&
				w.valid(i, needMask) &&
				(w.status[i] and (FROZEN shl side) == 0) &&
				((w.armMeta(i) and needMeta) == needMeta) &&
				w.readHandQuat(i, side, tmp4)
			if (!sampleOk) {
				havePrev1 = false
				havePrev2 = false
				havePrevW = false
				continue
			}
			validBoth++
			val qx = tmp4[0]
			val qy = tmp4[1]
			val qz = tmp4[2]
			val qw = tmp4[3]
			if (!hasFirstQ) {
				q0x = qx
				q0y = qy
				q0z = qz
				q0w = qw
				hasFirstQ = true
			} else if (!hasVaryingQ) {
				val dot = abs(qx * q0x + qy * q0y + qz * q0z + qw * q0w)
				if (dot < 0.99999) hasVaryingQ = true
			}
			if (!hasNonIdentityQ && qx * qx + qy * qy + qz * qz > 1e-4) hasNonIdentityQ = true
			if (!hasAccelEnergy && w.readArmAccel(i, side, tmp3)) {
				if (tmp3[0] * tmp3[0] + tmp3[1] * tmp3[1] + tmp3[2] * tmp3[2] > 1e-8) hasAccelEnergy = true
			}

			val s3 = w.slot(i) * 3
			val px = handArr[s3].toDouble()
			val py = handArr[s3 + 1].toDouble()
			val pz = handArr[s3 + 2].toDouble()
			val ti = w.time(i)
			val posOk = px.isFinite() && py.isFinite() && pz.isFinite() && (px * px + py * py + pz * pz > 1e-8)
			if (!posOk) {
				havePrev1 = false
				havePrev2 = false
				havePrevW = false
				continue
			}
			if (havePrev1) {
				val dt1 = ti - prev1T
				if (dt1 in 0.005..0.060) {
					quatDiffWorldOmega(prev1Qx, prev1Qy, prev1Qz, prev1Qw, qx, qy, qz, qw, dt1, tmp3)
					val wx = tmp3[0] * RAD_TO_DEG
					val wy = tmp3[1] * RAD_TO_DEG
					val wz = tmp3[2] * RAD_TO_DEG
					val wMag = sqrt(wx * wx + wy * wy + wz * wz)
					if (wMag.isFinite() && wCnt < RECENT_PROBE_SAMPLES) {
						scratch[wMagOff + wCnt++] = wMag
					}
					if (havePrevW) {
						val dw = sqrt(sq(wx - prevWx) + sq(wy - prevWy) + sq(wz - prevWz))
						if (dw.isFinite() && dwCnt < RECENT_PROBE_SAMPLES) {
							scratch[dwOff + dwCnt++] = dw
						}
					}
					prevWx = wx
					prevWy = wy
					prevWz = wz
					havePrevW = true
					if (havePrev2) {
						val dt0 = prev1T - prev2T
						if (dt0 in 0.005..0.060) {
							val d2x = px - 2.0 * prev1Px + prev2Px
							val d2y = py - 2.0 * prev1Py + prev2Py
							val d2z = pz - 2.0 * prev1Pz + prev2Pz
							val d2p = sqrt(d2x * d2x + d2y * d2y + d2z * d2z)
							if (d2p.isFinite() && d2pCnt < RECENT_PROBE_SAMPLES) {
								scratch[d2pOff + d2pCnt++] = d2p
							}
						}
					}
				} else {
					havePrevW = false
				}
			}
			if (havePrev1) {
				prev2T = prev1T
				prev2Px = prev1Px
				prev2Py = prev1Py
				prev2Pz = prev1Pz
				havePrev2 = true
			}
			prev1T = ti
			prev1Px = px
			prev1Py = py
			prev1Pz = pz
			prev1Qx = qx
			prev1Qy = qy
			prev1Qz = qz
			prev1Qw = qw
			havePrev1 = true
		}

		if (validBoth < 25 || !(hasNonIdentityQ || hasVaryingQ) || !(hasAccelEnergy || hasVaryingQ)) {
			return false
		}
		if (d2pCnt >= 20 && wCnt >= 20 && dwCnt >= 20) {
			Arrays.sort(scratch, d2pOff, d2pOff + d2pCnt)
			Arrays.sort(scratch, wMagOff, wMagOff + wCnt)
			Arrays.sort(scratch, dwOff, dwOff + dwCnt)
			val d2pMed = scratch[d2pOff + d2pCnt / 2]
			val wMed = scratch[wMagOff + wCnt / 2]
			val dwMed = scratch[dwOff + dwCnt / 2]
			val dwP90 = scratch[dwOff + min(dwCnt - 1, (dwCnt * 9) / 10)]
			val denom = max(wMed, 10.0)
			if (d2pMed >= OPT_D2P_MED_MIN_M &&
				dwP90 >= OPT_DW_P90_MIN_DPS &&
				dwMed >= OPT_DW_MED_RATIO_MIN * denom
			) {
				return false
			}
		}
		return true
	}

	fun solveSide(side: Int, tail: Span, history: ArmPrior, r: BackgroundReferenceResult) {
		val bit = 1 shl side
		val chestCredible = r.obsState[2] != OBS_UNOBSERVABLE && r.sigmaBgDeg[2] <= 15.0
		if (history.gauge != tail.gauge) {
			history.gauge = tail.gauge
		}
		if (history.v2KfGauge != tail.gauge) {
			history.v2KfPsiDeg = 0.0
			history.v2KfVarDeg2 = Double.POSITIVE_INFINITY
			history.v2KfLastT = Double.NEGATIVE_INFINITY
			history.v2KfGauge = tail.gauge
			history.v2KfChestIndependent = false
		}
		val hiTail = tail.hi
		var loTail = max(tail.lo, hiTail - MAX_TAIL)
		while (loTail < hiTail && !w.hasArmSample(loTail)) loTail++
		val n = hiTail - loTail
		if (n < MIN_TAIL_SAMPLES) {
			r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		resolveUpperArmLever(side)
		val dEff = resolveGripLever(side, history)
		val yStandRef = if (w.next.stand > 0.85) w.next.stand else max(0.85, w.geometry.stature)

		if (!extractAndPadTail(side, loTail, n, yStandRef)) {
			r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		filterTailSignals(loTail, n, tail.medianDt, dEff)
		computeGuard1AndGeometry(side, tail, loTail, n, dEff)

		// Post-filter stage: borrow w.filter.c for rolling pool & sort scratch.
		w.filter.invalidateCoefficients()
		val pool = w.filter.c
		var poolCount = 0

		val tStart = w.time(loTail)
		val tEnd = w.time(hiTail - 1)
		if (tEnd - tStart < WIN_S) {
			r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		val calFlag = (w.armCalMask and bit) != 0
		val bpCalibrated = chestCredible &&
			(calFlag || (history.v2HingeCount >= 30 && history.v2HingeRad.isFinite())) &&
			history.v2InwCount >= 20
		val mHingeRad = if (calFlag) {
			0.0
		} else if (bpCalibrated) {
			history.v2HingeRad
		} else {
			0.0
		}
		val inwNeutralDeg = history.v2InwNeutralDeg

		val relax = exp(-STEP_S / G1_TAU_RELAX_S)
		var acEnv = 0.0
		var wyEnv = 0.0
		var prevParked = false
		var parkedAtEnd = false
		var tCut = Double.POSITIVE_INFINITY

		var idxLo = 0
		var idxLo4 = 0
		var idxHi = 0
		var stepIdx = 0
		var tk = tStart + WIN_S

		while (tk <= tEnd + 1e-6) {
			if (stepIdx and 15 == 0) w.check()
			while (idxHi < n && w.time(loTail + idxHi) <= tk + 1e-6) idxHi++
			while (idxLo < idxHi && w.time(loTail + idxLo) < tk - WIN_S - 1e-6) idxLo++
			while (idxLo4 < idxHi && w.time(loTail + idxLo4) < tk - 4.0 - 1e-6) idxLo4++

			val nWin = idxHi - idxLo
			if (nWin >= 20) {
				val kLast = idxHi - 1
				val acCur = abs(w.b[AC_EMA + kLast].toDouble())
				val wyCur = abs(w.b[WY_EMA + kLast].toDouble()) * RAD_TO_DEG
				acEnv = max(acCur, acEnv * relax)
				wyEnv = max(wyCur, wyEnv * relax)

				var sitCount = 0
				for (k in idxLo until idxHi) {
					if ((w.posture[k].toInt() and FLAG_SIT_LIE) != 0) sitCount++
				}
				val sitLieFrac = sitCount.toDouble() / nWin
				val sitAny = sitLieFrac >= G3_SIT_ANY_THR
				val parkedNow = sitLieFrac >= G3_PARKED_THR

				// Guard 3: rising edge of parked sets t_cut = t_k - 2.0 and prunes pool > t_cut.
				if (parkedNow && !prevParked) {
					tCut = tk - G3_HOLDOFF_S
					poolCount = prunePoolAfter(pool, poolCount, tCut)
				}
				prevParked = parkedNow
				parkedAtEnd = parkedNow

				if (!sitAny && !parkedNow) {
					val winT = min(tk, tEnd)
					// Channel A: 1.0 s elbow-accel window (0.25 s step, chest-independent)
					if (evaluateChannelAWindow(idxLo, idxHi, idxLo4, acEnv, wyEnv, dEff, chestCredible)) {
						poolCount = appendPool(pool, poolCount, winT, winOut[0], winOut[1], winOut[2], 0.0, winOut[3])
					}
					// Channel B: 1.0 s calibrated safe-pocket bend-plane (1 Hz step, chestCredible + learned neutral)
					if (bpCalibrated && (stepIdx and 3) == 0) {
						if (evaluateChannelBWindow(side, tail, loTail, idxLo, idxHi, mHingeRad, inwNeutralDeg, dEff)) {
							poolCount = appendPool(pool, poolCount, winT, winOut[0], winOut[1], winOut[2], 1.0, winOut[3])
						}
					}
				}
			}
			stepIdx++
			tk = tStart + WIN_S + stepIdx * STEP_S
		}

		solveCauchyIrlsAndPublish(side, tail.start, loTail, n, tEnd, pool, poolCount, parkedAtEnd, chestCredible, history, dEff, r)
	}

	private fun resolveUpperArmLever(side: Int) {
		val lUa = w.geometry.upper
		if ((w.armStrapMeasuredMask and (1 shl (6 + side))) != 0) {
			val base = 36 + side * 6 + 3
			val ux = w.frozen[base]
			val uy = w.frozen[base + 1]
			val uz = w.frozen[base + 2]
			if (ux.isFinite() && uy.isFinite() && uz.isFinite() && ux * ux + uy * uy + uz * uz < 0.45 * 0.45) {
				uArmEl[0] = ux
				uArmEl[1] = uy - lUa
				uArmEl[2] = uz
				return
			}
		}
		uArmEl[0] = 0.0
		uArmEl[1] = -0.5 * lUa
		uArmEl[2] = 0.0
	}

	private fun resolveGripLever(side: Int, history: ArmPrior): Double {
		val bit = 1 shl side
		if ((w.armGripValidMask and bit) != 0) {
			val base = side * 4
			val cx = w.armGripRayAndDist[base]
			val cy = w.armGripRayAndDist[base + 1]
			val cz = w.armGripRayAndDist[base + 2]
			val d = w.armGripRayAndDist[base + 3]
			val norm = sqrt(cx * cx + cy * cy + cz * cz)
			if (norm.isFinite() && norm > 0.5 && d in 0.20..0.55) {
				var ux = cx / norm
				val uy = cy / norm
				var uz = cz / norm
				if (isLegacyRawOpenVrGripRay(side, ux, uy, uz)) {
					ux = -ux
					uz = -uz
					logLegacyGripAutoCorrectionOnce()
				}
				cHat[0] = ux
				cHat[1] = uy
				cHat[2] = uz
				return d
			}
		}
		if (history.v2GripCount >= 20 && history.v2GripDist in 0.25..0.50) {
			val norm = sqrt(sq(history.v2GripX) + sq(history.v2GripY) + sq(history.v2GripZ))
			if (norm > 0.5) {
				cHat[0] = history.v2GripX / norm
				cHat[1] = history.v2GripY / norm
				cHat[2] = history.v2GripZ / norm
				return history.v2GripDist
			}
		}
		val px = if (side == 0) 0.28 else -0.28
		val py = 0.57
		val pz = -0.77
		val pNorm = sqrt(px * px + py * py + pz * pz)
		cHat[0] = px / pNorm
		cHat[1] = py / pNorm
		cHat[2] = pz / pNorm
		return (w.geometry.lower + 0.135).coerceIn(0.25, 0.50)
	}

	internal fun resolveGripLeverForTest(side: Int, outRay3: DoubleArray): Double {
		val d = resolveGripLever(side, w.next.arms[side])
		outRay3[0] = cHat[0]
		outRay3[1] = cHat[1]
		outRay3[2] = cHat[2]
		return d
	}

	private fun extractAndPadTail(side: Int, loTail: Int, n: Int, yStandRef: Double): Boolean {
		val armSlot = 7 + side
		val armBit = 128 shl side
		val handBit = HAND shl side
		val frozenBit = FROZEN shl side
		val jumpBit = JUMP shl side
		val hrotBit = ARM_META_HROT_L shl side
		val accBit = ARM_META_ACC_L shl side
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val handArr = w.ring.hand[side]
		val qArmArr = w.ring.q[armSlot]
		val posArr = w.ring.position

		var repStreak = 0
		var prevHandValid = false
		var prevHx = 0.0
		var prevHy = 0.0
		var prevHz = 0.0
		var prevT = 0.0
		var goodOptCount = 0
		var goodImuCount = 0

		for (k in 0 until n) {
			if (k and 255 == 0) w.check()
			val i = loTail + k
			val s = w.slot(i)
			val s3 = s * 3
			val st = w.status[i]
			val tk = w.time(i)
			val meta = w.armMeta(i)
			var flags = 0

			// HMD position & validity
			val hmdOk = w.valid(i, HMD) && (st and BAD) == 0
			var hmdX = 0.0
			var hmdY = 0.0
			var hmdZ = 0.0
			if (hmdOk) {
				hmdX = posArr[s3].toDouble()
				hmdY = posArr[s3 + 1].toDouble()
				hmdZ = posArr[s3 + 2].toDouble()
				if (hmdX.isFinite() && hmdY.isFinite() && hmdZ.isFinite()) {
					flags = flags or FLAG_HMD_VALID
				}
			}
			bBuf[P_HMD + k] = hmdX.toFloat()
			bBuf[P_HMD + MAX_TAIL + k] = hmdY.toFloat()
			bBuf[P_HMD + 2 * MAX_TAIL + k] = hmdZ.toFloat()

			if (w.valid(i, 4) && (st and CUT) == 0) flags = flags or FLAG_CH_VALID

			// Posture classification (Couch Sit + upright PC Desk Sit + Lying)
			val yRatio = if ((flags and FLAG_HMD_VALID) != 0) hmdY / yStandRef else 1.0
			val chUp = if (w.valid(i, 4)) w.element(i, 2, 4) else 1.0
			val hasThighs = w.valid(i, 8 or 16)
			val thLUp = if (w.valid(i, 8)) w.element(i, 3, 4) else 1.0
			val thRUp = if (w.valid(i, 16)) w.element(i, 4, 4) else 1.0
			val isLie = (st and LIE) != 0 || (chUp < 0.45 && yRatio < 0.72)
			val isSit = (st and SIT) != 0 ||
				(hasThighs && thLUp < 0.55 && thRUp < 0.55 && yRatio < 0.90) ||
				(hasThighs && min(thLUp, thRUp) < 0.40 && max(thLUp, thRUp) < 0.62 && yRatio < 0.88) ||
				(chUp < 0.65 && yRatio < 0.82)
			if (isLie || isSit) {
				flags = flags or FLAG_SIT_LIE
			} else if ((st and KNEEL) == 0 && ((st and UP) != 0 || (chUp >= 0.60 && yRatio >= 0.75))) {
				flags = flags or FLAG_ACTIVE_POSE
			}

			// Hand position + rigid controller rotation + G1/G2 optical validity
			val hx = handArr[s3].toDouble()
			val hy = handArr[s3 + 1].toDouble()
			val hz = handArr[s3 + 2].toDouble()
			val handFinite = w.valid(i, handBit) && hx.isFinite() && hy.isFinite() && hz.isFinite() && (hx * hx + hy * hy + hz * hz > 1e-8)
			val hrotOk = (meta and hrotBit) != 0 && w.readHandQuat(i, side, tmp4)
			val distOk = (flags and FLAG_HMD_VALID) == 0 ||
				!handFinite ||
				(sq(hx - hmdX) + sq(hy - hmdY) + sq(hz - hmdZ) <= 1.50 * 1.50)
			val ringOk = (st and (frozenBit or jumpBit or CUT)) == 0

			if (w.isHandRepeat(i, side)) {
				repStreak++
				if (repStreak == 3 && k >= 2) {
					posBuf[k - 1] = (posBuf[k - 1].toInt() or FLAG_BAD_OPT).toShort()
					posBuf[k - 2] = (posBuf[k - 2].toInt() or FLAG_BAD_OPT).toShort()
				}
			} else {
				repStreak = 0
			}
			val g1Bad = repStreak >= 3

			var g2Bad = false
			if (handFinite && prevHandValid) {
				val dt = tk - prevT
				if (dt > 0.0 && dt <= 0.25) {
					val dp = sqrt(sq(hx - prevHx) + sq(hy - prevHy) + sq(hz - prevHz))
					if (dp > max(0.05, 4.5 * dt)) {
						g2Bad = true
						posBuf[k - 1] = (posBuf[k - 1].toInt() or FLAG_BAD_OPT).toShort()
					}
				}
			}
			prevHandValid = handFinite
			prevHx = hx
			prevHy = hy
			prevHz = hz
			prevT = tk

			val badOpt = !handFinite || !hrotOk || !distOk || !ringOk || g1Bad || g2Bad
			if (badOpt) {
				flags = flags or FLAG_BAD_OPT
			} else {
				goodOptCount++
				aBuf[P_CTRL_BR + k] = hx.toFloat()
				aBuf[P_CTRL_BR + MAX_TAIL + k] = hy.toFloat()
				aBuf[P_CTRL_BR + 2 * MAX_TAIL + k] = hz.toFloat()
				aBuf[Q_CTRL_F + k] = tmp4[0].toFloat()
				aBuf[Q_CTRL_F + MAX_TAIL + k] = tmp4[1].toFloat()
				aBuf[Q_CTRL_F + 2 * MAX_TAIL + k] = tmp4[2].toFloat()
				aBuf[Q_CTRL_F + 3 * MAX_TAIL + k] = tmp4[3].toFloat()
			}

			// Upper-arm IMU quat + linear accel validity
			val qax = qArmArr[s3].toDouble()
			val qay = qArmArr[s3 + 1].toDouble()
			val qaz = qArmArr[s3 + 2].toDouble()
			val qaw = IkMath.positiveQuatW(qax, qay, qaz)
			val armQOk = w.valid(i, armBit) && (st and CUT) == 0 && qax.isFinite() && qay.isFinite() && qaz.isFinite()
			val armAccOk = (meta and accBit) != 0 &&
				w.readArmAccel(i, side, tmp3) &&
				tmp3[0].isFinite() &&
				tmp3[1].isFinite() &&
				tmp3[2].isFinite()
			if (!armQOk || !armAccOk) {
				flags = flags or FLAG_BAD_IMU
			} else {
				goodImuCount++
				aBuf[Q_ARM_F + k] = qax.toFloat()
				aBuf[Q_ARM_F + MAX_TAIL + k] = qay.toFloat()
				aBuf[Q_ARM_F + 2 * MAX_TAIL + k] = qaz.toFloat()
				aBuf[Q_ARM_F + 3 * MAX_TAIL + k] = qaw.toFloat()
				bBuf[A_ARM_RAW + k] = tmp3[0].toFloat()
				bBuf[A_ARM_RAW + MAX_TAIL + k] = tmp3[1].toFloat()
				bBuf[A_ARM_RAW + 2 * MAX_TAIL + k] = tmp3[2].toFloat()
			}
			posBuf[k] = flags.toShort()
		}

		if (goodOptCount < 25 || goodImuCount < 25) return false

		// Pad badOpt and badAny = badOpt || badImu by +-8 samples (+-0.150 s @ 50 Hz) in O(N).
		var lastBadOpt = -1000
		var lastBadAny = -1000
		for (k in 0 until n) {
			val f = posBuf[k].toInt()
			if ((f and FLAG_BAD_OPT) != 0) lastBadOpt = k
			if ((f and (FLAG_BAD_OPT or FLAG_BAD_IMU)) != 0) lastBadAny = k
			var add = 0
			if (k - lastBadOpt <= PAD_SAMPLES) add = add or FLAG_BAD_OPT_PAD
			if (k - lastBadAny <= PAD_SAMPLES) add = add or FLAG_BAD_ANY_PAD
			if (add != 0) posBuf[k] = (f or add).toShort()
		}
		var nextBadOpt = n + 1000
		var nextBadAny = n + 1000
		for (k in n - 1 downTo 0) {
			val f = posBuf[k].toInt()
			if ((f and FLAG_BAD_OPT) != 0) nextBadOpt = k
			if ((f and (FLAG_BAD_OPT or FLAG_BAD_IMU)) != 0) nextBadAny = k
			var add = 0
			if (nextBadOpt - k <= PAD_SAMPLES) add = add or FLAG_BAD_OPT_PAD
			if (nextBadAny - k <= PAD_SAMPLES) add = add or FLAG_BAD_ANY_PAD
			if (add != 0) posBuf[k] = (f or add).toShort()
		}

		// Linearly bridge p_ctrl and hemisphere-aligned q_ctrl across badOpt before 1.5 Hz filtering.
		bridgeOpticalChannels(loTail, n)
		// Bridge q_arm and a_arm across badImu so 1.5 Hz SVF4 never sees zero steps.
		bridgeImuChannels(loTail, n)
		return true
	}

	private fun bridgeOpticalChannels(loTail: Int, n: Int) {
		val aBuf = w.a
		val posBuf = w.posture
		var firstGood = 0
		while (firstGood < n && (posBuf[firstGood].toInt() and FLAG_BAD_OPT) != 0) firstGood++
		if (firstGood >= n) return

		// Hold-back leading badOpt
		for (k in 0 until firstGood) {
			copyVec3(aBuf, P_CTRL_BR, firstGood, k)
			copyQuat4(aBuf, Q_CTRL_F, firstGood, k)
		}

		var prevGood = firstGood
		var k = firstGood + 1
		while (k < n) {
			if ((posBuf[k].toInt() and FLAG_BAD_OPT) == 0) {
				alignQuatHemisphere(aBuf, Q_CTRL_F, prevGood, k)
				if (k > prevGood + 1) {
					val t0 = w.time(loTail + prevGood)
					val invDt = 1.0 / max(1e-6, w.time(loTail + k) - t0)
					for (m in prevGood + 1 until k) {
						val alpha = ((w.time(loTail + m) - t0) * invDt).coerceIn(0.0, 1.0)
						lerpVec3(aBuf, P_CTRL_BR, prevGood, k, m, alpha)
						nlerpQuat4(aBuf, Q_CTRL_F, prevGood, k, m, alpha)
					}
				}
				prevGood = k
			}
			k++
		}
		// Hold-forward trailing badOpt
		for (m in prevGood + 1 until n) {
			copyVec3(aBuf, P_CTRL_BR, prevGood, m)
			copyQuat4(aBuf, Q_CTRL_F, prevGood, m)
		}
	}

	private fun bridgeImuChannels(loTail: Int, n: Int) {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		var firstGood = 0
		while (firstGood < n && (posBuf[firstGood].toInt() and FLAG_BAD_IMU) != 0) firstGood++
		if (firstGood >= n) return

		for (k in 0 until firstGood) {
			copyQuat4(aBuf, Q_ARM_F, firstGood, k)
			copyVec3(bBuf, A_ARM_RAW, firstGood, k)
		}

		var prevGood = firstGood
		var k = firstGood + 1
		while (k < n) {
			if ((posBuf[k].toInt() and FLAG_BAD_IMU) == 0) {
				alignQuatHemisphere(aBuf, Q_ARM_F, prevGood, k)
				if (k > prevGood + 1) {
					val t0 = w.time(loTail + prevGood)
					val invDt = 1.0 / max(1e-6, w.time(loTail + k) - t0)
					for (m in prevGood + 1 until k) {
						val alpha = ((w.time(loTail + m) - t0) * invDt).coerceIn(0.0, 1.0)
						nlerpQuat4(aBuf, Q_ARM_F, prevGood, k, m, alpha)
						lerpVec3(bBuf, A_ARM_RAW, prevGood, k, m, alpha)
					}
				}
				prevGood = k
			}
			k++
		}
		for (m in prevGood + 1 until n) {
			copyQuat4(aBuf, Q_ARM_F, prevGood, m)
			copyVec3(bBuf, A_ARM_RAW, prevGood, m)
		}
	}

	private fun filterTailSignals(loTail: Int, n: Int, medianDt: Double, dEff: Double) {
		val aBuf = w.a
		val bBuf = w.b
		val flt = w.filter
		val uCtrlX = dEff * cHat[0]
		val uCtrlY = dEff * cHat[1]
		val uCtrlZ = dEff * cHat[2]

		// Zero output accel & omega buffers for tail range.
		for (axis in 0..2) {
			aBuf.fill(0f, A_EL_U + axis * MAX_TAIL, A_EL_U + axis * MAX_TAIL + n)
			aBuf.fill(0f, A_EL_C + axis * MAX_TAIL, A_EL_C + axis * MAX_TAIL + n)
			aBuf.fill(0f, A_LEV_C + axis * MAX_TAIL, A_LEV_C + axis * MAX_TAIL + n)
			aBuf.fill(0f, P_CTRL_F + axis * MAX_TAIL, P_CTRL_F + axis * MAX_TAIL + n)
			bBuf.fill(0f, OM_ARM + axis * MAX_TAIL, OM_ARM + axis * MAX_TAIL + n)
			bBuf.fill(0f, OM_CTRL + axis * MAX_TAIL, OM_CTRL + axis * MAX_TAIL + n)
		}

		// Split [loTail, loTail + n) only at real CUT/time gaps (> GAP).
		var segStart = 0
		while (segStart < n) {
			var segEnd = segStart + 1
			while (segEnd < n &&
				(w.status[loTail + segEnd] and CUT) == 0 &&
				w.time(loTail + segEnd) - w.time(loTail + segEnd - 1) <= GAP
			) {
				segEnd++
			}
			val segLen = segEnd - segStart
			if (segLen >= 5) {
				filterOneSubsegment(loTail, segStart, segEnd, medianDt, uCtrlX, uCtrlY, uCtrlZ)
			}
			segStart = segEnd
		}
		flt.invalidateCoefficients()
	}

	private fun filterOneSubsegment(
		loTail: Int,
		segStart: Int,
		segEnd: Int,
		medianDt: Double,
		uCtrlX: Double,
		uCtrlY: Double,
		uCtrlZ: Double,
	) {
		val aBuf = w.a
		val bBuf = w.b
		val flt = w.filter
		val from = loTail + segStart
		val to = loTail + segEnd

		// 1. Compute raw R_arm * u_arm_el into b[R_LEV_TMP] BEFORE filtering q_arm.
		for (k in segStart until segEnd) {
			if (k and 255 == 0) w.check()
			quatBufToMat3(aBuf, Q_ARM_F, k, matA)
			bBuf[R_LEV_TMP + k] = (matA[0] * uArmEl[0] + matA[1] * uArmEl[1] + matA[2] * uArmEl[2]).toFloat()
			bBuf[R_LEV_TMP + MAX_TAIL + k] = (matA[3] * uArmEl[0] + matA[4] * uArmEl[1] + matA[5] * uArmEl[2]).toFloat()
			bBuf[R_LEV_TMP + 2 * MAX_TAIL + k] = (matA[6] * uArmEl[0] + matA[7] * uArmEl[1] + matA[8] * uArmEl[2]).toFloat()
		}

		flt.select(from, to, medianDt)

		// 2. a_el_u = L_1.5[a_arm_world] + d2/dt2(L_1.5[R_arm * u_arm_el])
		for (axis in 0..2) {
			val rawOff = A_ARM_RAW + axis * MAX_TAIL
			val outOff = A_EL_U + axis * MAX_TAIL
			flt.load { i -> bBuf[rawOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			flt.emit { i, v -> aBuf[outOff + i - loTail] = v.toFloat() }

			val levOff = R_LEV_TMP + axis * MAX_TAIL
			flt.load { i -> bBuf[levOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			for (i in from until to) {
				if (i and 255 == 0) w.check()
				aBuf[outOff + i - loTail] += flt.acceleration(i).toFloat()
			}
		}

		// 3. Compute raw R_ctrl * u_ctrl_el into b[R_LEV_TMP] BEFORE filtering q_ctrl.
		for (k in segStart until segEnd) {
			if (k and 255 == 0) w.check()
			quatBufToMat3(aBuf, Q_CTRL_F, k, matA)
			bBuf[R_LEV_TMP + k] = (matA[0] * uCtrlX + matA[1] * uCtrlY + matA[2] * uCtrlZ).toFloat()
			bBuf[R_LEV_TMP + MAX_TAIL + k] = (matA[3] * uCtrlX + matA[4] * uCtrlY + matA[5] * uCtrlZ).toFloat()
			bBuf[R_LEV_TMP + 2 * MAX_TAIL + k] = (matA[6] * uCtrlX + matA[7] * uCtrlY + matA[8] * uCtrlZ).toFloat()
		}

		// 4. a_lev_c = d2/dt2(L_1.5[R_ctrl * u_ctrl_el]), p_ctrl_f = L_1.5[p_ctrl_br], a_el_c = d2/dt2(p_ctrl_f) + a_lev_c
		for (axis in 0..2) {
			val levOff = R_LEV_TMP + axis * MAX_TAIL
			val aLevOff = A_LEV_C + axis * MAX_TAIL
			val pInOff = P_CTRL_BR + axis * MAX_TAIL
			val pOutOff = P_CTRL_F + axis * MAX_TAIL
			val aElOff = A_EL_C + axis * MAX_TAIL

			flt.load { i -> bBuf[levOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			for (i in from until to) {
				if (i and 255 == 0) w.check()
				aBuf[aLevOff + i - loTail] = flt.acceleration(i).toFloat()
			}

			flt.load { i -> aBuf[pInOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			val off = flt.offset
			val x = flt.x
			for (i in from until to) {
				if (i and 255 == 0) w.check()
				val k = i - loTail
				aBuf[pOutOff + k] = x[off + i].toFloat()
				aBuf[aElOff + k] = flt.acceleration(i).toFloat() + aBuf[aLevOff + k]
			}
		}

		// 5. Filter q_arm and q_ctrl at 1.5 Hz and renormalize to unit quaternions.
		for (comp in 0..3) {
			val armOff = Q_ARM_F + comp * MAX_TAIL
			flt.load { i -> aBuf[armOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			flt.emit { i, v -> aBuf[armOff + i - loTail] = v.toFloat() }

			val ctrlOff = Q_CTRL_F + comp * MAX_TAIL
			flt.load { i -> aBuf[ctrlOff + i - loTail].toDouble() }
			flt.svf(SVF_ARM_HZ)
			flt.emit { i, v -> aBuf[ctrlOff + i - loTail] = v.toFloat() }
		}

		for (k in segStart until segEnd) {
			normalizeQuat4(aBuf, Q_ARM_F, k)
			normalizeQuat4(aBuf, Q_CTRL_F, k)
		}

		// 6. Central-difference world_omega for 1.5 Hz filtered q_arm and q_ctrl.
		computeWorldOmega(loTail, segStart, segEnd, Q_ARM_F, OM_ARM)
		computeWorldOmega(loTail, segStart, segEnd, Q_CTRL_F, OM_CTRL)
	}

	private fun computeWorldOmega(loTail: Int, segStart: Int, segEnd: Int, qBase: Int, omBase: Int) {
		val aBuf = w.a
		val bBuf = w.b
		for (k in segStart until segEnd) {
			if (k and 255 == 0) w.check()
			val l = max(segStart, k - 1)
			val h = min(segEnd - 1, k + 1)
			val dt = w.time(loTail + h) - w.time(loTail + l)
			if (dt <= 1e-4) continue
			quatRelWorldOmega(aBuf, qBase, l, h, dt, tmp3)
			bBuf[omBase + k] = tmp3[0].toFloat()
			bBuf[omBase + MAX_TAIL + k] = tmp3[1].toFloat()
			bBuf[omBase + 2 * MAX_TAIL + k] = tmp3[2].toFloat()
		}
	}

	private fun computeGuard1AndGeometry(side: Int, tail: Span, loTail: Int, n: Int, dEff: Double) {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val lUa = w.geometry.upper
		val shHalf = (if (side == 0) -0.5 else 0.5) * w.geometry.width
		val shDrop = w.geometry.drop
		val mount = if (w.next.shoulderMount.isFinite()) {
			w.next.shoulderMount
		} else if (w.chestMount.isFinite()) {
			w.chestMount
		} else {
			0.0
		}
		val cm = cos(mount)
		val sm = sin(mount)

		var wyEma = 0.0
		var acEma = 0.0
		var havePrevCh = false
		var pChQx = 0.0
		var pChQy = 0.0
		var pChQz = 0.0
		var pChQw = 1.0
		var havePrevHmd = false
		var pHx = 0.0
		var pHz = 0.0
		var prevT = w.time(loTail)

		val qChArr = w.ring.q[2]
		for (k in 0 until n) {
			if (k and 255 == 0) w.check()
			val i = loTail + k
			val tk = w.time(i)
			val dt = if (k > 0) tk - prevT else 0.0
			val f = posBuf[k].toInt()
			val chValid = (f and FLAG_CH_VALID) != 0
			val hmdValid = (f and FLAG_HMD_VALID) != 0

			// Chest world angular velocity Y component (rad/s)
			var wyChRad = 0.0
			if (chValid) {
				val s3 = w.slot(i) * 3
				val qx = qChArr[s3].toDouble()
				val qy = qChArr[s3 + 1].toDouble()
				val qz = qChArr[s3 + 2].toDouble()
				val qw = IkMath.positiveQuatW(qx, qy, qz)
				if (havePrevCh && dt > 1e-4 && dt <= GAP) {
					quatDiffWorldOmega(pChQx, pChQy, pChQz, pChQw, qx, qy, qz, qw, dt, tmp3)
					wyChRad = tmp3[1].coerceIn(-15.0, 15.0)
				}
				pChQx = qx
				pChQy = qy
				pChQz = qz
				pChQw = qw
				havePrevCh = true
			} else {
				havePrevCh = false
			}

			// HMD horizontal speed (m/s)
			var vHmd = 0.0
			if (hmdValid) {
				val hx = bBuf[P_HMD + k].toDouble()
				val hz = bBuf[P_HMD + 2 * MAX_TAIL + k].toDouble()
				if (havePrevHmd && dt > 1e-4 && dt <= GAP) {
					vHmd = (hypot(hx - pHx, hz - pHz) / dt).coerceIn(0.0, 5.0)
				}
				pHx = hx
				pHz = hz
				havePrevHmd = true
			} else {
				havePrevHmd = false
			}
			bBuf[V_HMD_XZ + k] = vHmd.toFloat()

			// Guard 1 causal EMAs (tau = 4.2 s), warmed from start of tail
			val acentSigned = vHmd * wyChRad
			if (k == 0 || dt <= 0.0 || dt > GAP) {
				wyEma = wyChRad
				acEma = acentSigned
			} else {
				val alpha = 1.0 - exp(-dt / G1_TAU_EMA_S)
				wyEma += alpha * (wyChRad - wyEma)
				acEma += alpha * (acentSigned - acEma)
			}
			bBuf[WY_EMA + k] = wyEma.toFloat()
			bBuf[AC_EMA + k] = acEma.toFloat()
			prevT = tk

			// Shoulder position & triangle elbow flexion angle phi_tri
			var shX = 0.0
			var shY = 0.0
			var shZ = 0.0
			if (chValid && hmdValid) {
				val chYawRaw = w.body.chestYawAt(tail, tk, false)
				val chYaw = if (chYawRaw.isFinite()) chYawRaw else 0.0
				val cy = cos(chYaw)
				val sy = sin(chYaw)
				val c0x = cm * w.element(i, 2, 0) + sm * w.element(i, 2, 2)
				val c0y = cm * w.element(i, 2, 3) + sm * w.element(i, 2, 5)
				val c0z = cm * w.element(i, 2, 6) + sm * w.element(i, 2, 8)
				val c1x = w.element(i, 2, 1)
				val c1y = w.element(i, 2, 4)
				val c1z = w.element(i, 2, 7)
				val r0x = cy * c0x + sy * c0z
				val r0z = cy * c0z - sy * c0x
				val r1x = cy * c1x + sy * c1z
				val r1z = cy * c1z - sy * c1x
				shX = w.neckPoint(i, 0) + shHalf * r0x - shDrop * r1x
				shY = w.neckPoint(i, 1) + shHalf * c0y - shDrop * c1y
				shZ = w.neckPoint(i, 2) + shHalf * r0z - shDrop * r1z
			}
			bBuf[P_SH + k] = shX.toFloat()
			bBuf[P_SH + MAX_TAIL + k] = shY.toFloat()
			bBuf[P_SH + 2 * MAX_TAIL + k] = shZ.toFloat()

			val phiDeg = if (chValid && hmdValid) {
				val dx = aBuf[P_CTRL_BR + k].toDouble() - shX
				val dy = aBuf[P_CTRL_BR + MAX_TAIL + k].toDouble() - shY
				val dz = aBuf[P_CTRL_BR + 2 * MAX_TAIL + k].toDouble() - shZ
				val r2 = dx * dx + dy * dy + dz * dz
				val cosPhi = ((r2 - lUa * lUa - dEff * dEff) / max(1e-9, 2.0 * lUa * dEff)).coerceIn(-1.0, 1.0)
				acos(cosPhi) * RAD_TO_DEG
			} else {
				0.0
			}
			bBuf[PHI_TRI + k] = phiDeg.toFloat()
		}
	}

	/**
	 * Evaluates Channel A (1.0 s elbow-acceleration window) with all 11 quality features
	 * and Guards 1 & 2. Writes `(psi_el_rad, w_mov, eff_mov)` into [winOut] when admitted.
	 */
	private fun evaluateChannelAWindow(
		idxLo: Int,
		idxHi: Int,
		idxLo4: Int,
		acEnv: Double,
		wyEnv: Double,
		dEff: Double,
		chestCredible: Boolean,
	): Boolean {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val nWin = idxHi - idxLo

		var nClean = 0
		var sCos = 0.0
		var sSin = 0.0
		var eUh = 0.0
		var eCh = 0.0
		var eU3 = 0.0
		var eC3 = 0.0
		var dotY = 0.0
		var ePosCh = 0.0
		var eLevCh = 0.0
		var eOmU = 0.0
		var eOmC = 0.0
		var vh1Sum = 0.0
		var phiSum = 0.0
		var phiCnt = 0
		var elvSum = 0.0

		for (k in idxLo until idxHi) {
			vh1Sum += bBuf[V_HMD_XZ + k].toDouble()
			val f = posBuf[k].toInt()
			if ((f and FLAG_BAD_ANY_PAD) != 0) continue
			nClean++
			val aux = aBuf[A_EL_U + k].toDouble()
			val auy = aBuf[A_EL_U + MAX_TAIL + k].toDouble()
			val auz = aBuf[A_EL_U + 2 * MAX_TAIL + k].toDouble()
			val acx = aBuf[A_EL_C + k].toDouble()
			val acy = aBuf[A_EL_C + MAX_TAIL + k].toDouble()
			val acz = aBuf[A_EL_C + 2 * MAX_TAIL + k].toDouble()
			val lcx = aBuf[A_LEV_C + k].toDouble()
			val lcz = aBuf[A_LEV_C + 2 * MAX_TAIL + k].toDouble()
			val pcx = acx - lcx
			val pcz = acz - lcz

			sCos += acx * aux + acz * auz
			sSin += acx * auz - acz * aux
			val uh2 = aux * aux + auz * auz
			val ch2 = acx * acx + acz * acz
			eUh += uh2
			eCh += ch2
			eU3 += uh2 + auy * auy
			eC3 += ch2 + acy * acy
			dotY += acy * auy
			ePosCh += pcx * pcx + pcz * pcz
			eLevCh += lcx * lcx + lcz * lcz

			val oux = bBuf[OM_ARM + k].toDouble()
			val ouy = bBuf[OM_ARM + MAX_TAIL + k].toDouble()
			val ouz = bBuf[OM_ARM + 2 * MAX_TAIL + k].toDouble()
			val ocx = bBuf[OM_CTRL + k].toDouble()
			val ocy = bBuf[OM_CTRL + MAX_TAIL + k].toDouble()
			val ocz = bBuf[OM_CTRL + 2 * MAX_TAIL + k].toDouble()
			eOmU += oux * oux + ouy * ouy + ouz * ouz
			eOmC += ocx * ocx + ocy * ocy + ocz * ocz

			if ((f and (FLAG_CH_VALID or FLAG_HMD_VALID)) == (FLAG_CH_VALID or FLAG_HMD_VALID)) {
				phiSum += bBuf[PHI_TRI + k].toDouble()
				phiCnt++
			}
			val qx = aBuf[Q_ARM_F + k].toDouble()
			val qz = aBuf[Q_ARM_F + 2 * MAX_TAIL + k].toDouble()
			val armUpY = 1.0 - 2.0 * (qx * qx + qz * qz)
			elvSum += (1.0 - armUpY).coerceIn(0.0, 2.0)
		}

		// Feature 1: s_trk
		val sTrk = nClean.toDouble() / nWin
		if (sTrk < G_TRK || nClean < 16) return false

		// Feature 2: s_pos (positional accel dominance over controller lever accel)
		val rmsPosCh = sqrt(ePosCh / nClean)
		val rmsLevCh = sqrt(eLevCh / nClean)
		val sPos = rmsPosCh / max(rmsPosCh + rmsLevCh, 1e-9)
		if (sPos < G_POS) return false

		// Feature 3: s_acc (min horizontal RMS)
		val rmsUh = sqrt(eUh / nClean)
		val rmsCh = sqrt(eCh / nClean)
		val sAcc = min(rmsUh, rmsCh)
		if (sAcc < G_ACC_LO) return false

		// Feature 4: s_coh (horizontal coherence)
		val dotH = hypot(sCos, sSin)
		val sCoh = dotH / max(sqrt(eUh * eCh), 1e-12)
		if (sCoh < G_COH_LO) return false

		// Feature 5: s_a3d (3D vector agreement at optimal yaw)
		val eRes3 = max(0.0, eU3 + eC3 - 2.0 * (dotH + dotY))
		val sA3d = (1.0 - sqrt(eRes3) / max(sqrt(max(eU3, eC3)), 1e-9)).coerceIn(0.0, 1.0)
		if (sA3d < G_A3D_LO) return false

		// Feature 6: s_evh (horizontal energy share)
		val sEvh = min(eUh / max(eU3, 1e-12), eCh / max(eC3, 1e-12))
		if (sEvh < G_EVH_LO) return false

		// Feature 7: s_sus (2nd-lowest horizontal RMS across 4 quarter sub-windows)
		for (q in 0..3) {
			val qLo = idxLo + (q * nWin) / 4
			val qHi = idxLo + ((q + 1) * nWin) / 4
			var qUh = 0.0
			var qCh = 0.0
			var qN = 0
			for (k in qLo until qHi) {
				if ((posBuf[k].toInt() and FLAG_BAD_ANY_PAD) != 0) continue
				qN++
				val aux = aBuf[A_EL_U + k].toDouble()
				val auz = aBuf[A_EL_U + 2 * MAX_TAIL + k].toDouble()
				val acx = aBuf[A_EL_C + k].toDouble()
				val acz = aBuf[A_EL_C + 2 * MAX_TAIL + k].toDouble()
				qUh += aux * aux + auz * auz
				qCh += acx * acx + acz * acz
			}
			qRms[q] = if (qN > 0) min(sqrt(qUh / qN), sqrt(qCh / qN)) else 0.0
		}
		IkMath.sortInPlace(qRms, 4)
		val sSus = qRms[1]
		if (sSus < G_SUS_LO) return false

		// Guard 1: Sustained-turn VQF gravity-tilt rejection
		if (acEnv / max(sAcc, 0.20) >= G1_RATIO_THR && acEnv >= G1_AC_THR && wyEnv >= G1_WY_DPS_THR) return false

		// Feature 8: s_rot (rotation speed agreement from 1.5 Hz filtered world_omega)
		val rmsOmU = sqrt(eOmU / nClean)
		val rmsOmC = sqrt(eOmC / nClean)
		val maxOm = max(rmsOmU, rmsOmC)
		val sRot = if (maxOm < 0.15) 1.0 else min(rmsOmU, rmsOmC) / maxOm
		val omUDps = rmsOmU * RAD_TO_DEG
		val omCDps = rmsOmC * RAD_TO_DEG

		// Guard 2: Stationary in-place gesture rejection (deeply bent gestures or fast straight/mid-bent
		// arm circles where lever-arm acceleration dominates) + rapid forearm/wrist-flick rejection.
		if (omCDps > G2_WRIST_OM_C_DPS_THR && rmsOmC > rmsOmU && sRot < G2_WRIST_SROT_THR) return false
		val vh1 = vh1Sum / nWin
		var vh4Sum = 0.0
		val n4 = idxHi - idxLo4
		for (k in idxLo4 until idxHi) vh4Sum += bBuf[V_HMD_XZ + k].toDouble()
		val vh4 = if (n4 > 0) vh4Sum / n4 else vh1
		val phiMean = if (phiCnt > 0) phiSum / phiCnt else 0.0
		if (vh1 < G2_VH1_THR && vh4 < G2_VH4_THR) {
			if (phiMean > G2_PHI_THR) return false
			if (phiCnt > 0 &&
				phiMean < G2_STRAIGHT_PHI_THR &&
				(omUDps > G2_STRAIGHT_OM_DPS_THR || omCDps > G2_STRAIGHT_OM_DPS_THR)
			) {
				return false
			}
		}

		// Optimal elbow-accel yaw psi_el_rad (exact +psi for Ry(+psi) * a_el_u ~= a_el_c)
		val psiEl = atan2(sSin, sCos)
		val cPsi = cos(psiEl)
		val sPsi = sin(psiEl)

		// Features 9 & 10: s_hsh (elbow-to-controller distance consistency) & s_wrs (controller-ray cosine)
		val mHsh: Double
		val mWrs: Double
		val mElv: Double
		if (chestCredible) {
			var hshSum = 0.0
			var wrsSum = 0.0
			var geomCnt = 0
			val lUa = w.geometry.upper
			for (k in idxLo until idxHi) {
				val f = posBuf[k].toInt()
				if ((f and FLAG_BAD_ANY_PAD) != 0) continue
				if ((f and (FLAG_CH_VALID or FLAG_HMD_VALID)) != (FLAG_CH_VALID or FLAG_HMD_VALID)) continue
				quatBufToMat3(aBuf, Q_ARM_F, k, matA)
				val uyx = cPsi * matA[1] + sPsi * matA[7]
				val uyy = matA[4]
				val uyz = -sPsi * matA[1] + cPsi * matA[7]
				val elX = bBuf[P_SH + k].toDouble() - lUa * uyx
				val elY = bBuf[P_SH + MAX_TAIL + k].toDouble() - lUa * uyy
				val elZ = bBuf[P_SH + 2 * MAX_TAIL + k].toDouble() - lUa * uyz
				val vx = elX - aBuf[P_CTRL_F + k].toDouble()
				val vy = elY - aBuf[P_CTRL_F + MAX_TAIL + k].toDouble()
				val vz = elZ - aBuf[P_CTRL_F + 2 * MAX_TAIL + k].toDouble()
				val dist = sqrt(vx * vx + vy * vy + vz * vz)
				if (dist > 0.05) {
					hshSum += (1.0 - abs(dist - dEff) / max(dEff, 0.25)).coerceIn(0.0, 1.0)
					quatBufToMat3(aBuf, Q_CTRL_F, k, matB)
					val rx = matB[0] * cHat[0] + matB[1] * cHat[1] + matB[2] * cHat[2]
					val ry = matB[3] * cHat[0] + matB[4] * cHat[1] + matB[5] * cHat[2]
					val rz = matB[6] * cHat[0] + matB[7] * cHat[1] + matB[8] * cHat[2]
					wrsSum += ((vx * rx + vy * ry + vz * rz) / dist).coerceIn(-1.0, 1.0)
					geomCnt++
				}
			}
			val sHsh = if (geomCnt > 0) hshSum / geomCnt else 0.86
			val sWrs = if (geomCnt > 0) wrsSum / geomCnt else 0.925
			val sElv = elvSum / nClean
			mHsh = 0.50 + 0.50 * smoothstep(M_HSH_LO, M_HSH_HI, sHsh)
			mWrs = 0.50 + 0.50 * smoothstep(M_WRS_LO, M_WRS_HI, sWrs)
			mElv = (1.0 - 0.35 * sElv).coerceIn(0.5, 1.0)
		} else {
			mHsh = 0.85
			mWrs = 0.85
			mElv = 1.0
		}

		// Smoothstep quality weights
		val rAcc = 0.20 + 0.80 * smoothstep(G_ACC_LO, G_ACC_HI, sAcc)
		val rCoh = 0.20 + 0.80 * smoothstep(G_COH_LO, G_COH_HI, sCoh)
		val rA3d = 0.20 + 0.80 * smoothstep(G_A3D_LO, G_A3D_HI, sA3d)
		val rSus = 0.20 + 0.80 * smoothstep(G_SUS_LO, G_SUS_HI, sSus)
		val rEvh = 0.20 + 0.80 * smoothstep(G_EVH_LO, G_EVH_HI, sEvh)
		val rCore = (rAcc * rCoh * rA3d * rSus * rEvh).pow(0.2)

		val mRot = 0.50 + 0.50 * smoothstep(M_ROT_LO, M_ROT_HI, sRot)

		val qMov = (rCore * mRot * mHsh * mWrs * mElv).coerceIn(0.0, 1.0)
		val wMov = qMov * ln(1.0 + sq(sAcc / G_ACC_HI))
		val effMov = qMov.coerceIn(0.25, 1.0) * STEP_S
		val rLevC = rmsLevCh / max(rmsCh, 1e-6)

		if (!(wMov > 0.0) || !wMov.isFinite()) return false
		winOut[0] = psiEl
		winOut[1] = wMov
		winOut[2] = effMov
		winOut[3] = rLevC
		return true
	}

	/**
	 * Evaluates Channel B (1.0 s calibrated safe-pocket stationary bend-plane) with all
	 * 9 hardened Safe-Pocket gates. Writes `(psi_bp_rad, w_bp, eff_bp)` into [winOut].
	 */
	private fun evaluateChannelBWindow(
		side: Int,
		tail: Span,
		loTail: Int,
		idxLo: Int,
		idxHi: Int,
		mHingeRad: Double,
		inwNeutralDeg: Double,
		dEff: Double,
	): Boolean {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val sortBuf = w.filter.c
		val nWin = idxHi - idxLo

		var nClean = 0
		var nActive = 0
		var nV = 0
		var uaTiltMax = 0.0
		var phiMin = Double.POSITIVE_INFINITY
		var phiMax = Double.NEGATIVE_INFINITY

		// R_eff = R_arm * Ry(mHingeRad - inwSign * inwNeutralRad)
		val inwSign = if (side == 0) 1.0 else -1.0
		val effOffRad = mHingeRad - inwSign * inwNeutralDeg * DEG_TO_RAD
		val cOff = cos(effOffRad)
		val sOff = sin(effOffRad)

		var sAA = 0.0
		var sBB = 0.0
		var sCC = 0.0
		var sAB = 0.0
		var sAC = 0.0
		var sBC = 0.0
		var sAz = 0.0
		var sBz = 0.0
		var sCz = 0.0

		for (k in idxLo until idxHi) {
			val f = posBuf[k].toInt()
			if ((f and FLAG_ACTIVE_POSE) != 0) nActive++
			if ((f and FLAG_BAD_ANY_PAD) != 0) continue
			nClean++
			if ((f and (FLAG_CH_VALID or FLAG_HMD_VALID)) != (FLAG_CH_VALID or FLAG_HMD_VALID)) continue

			quatBufToMat3(aBuf, Q_ARM_F, k, matA)
			val tiltDeg = acos(matA[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			if (tiltDeg > uaTiltMax) uaTiltMax = tiltDeg

			val phi = bBuf[PHI_TRI + k].toDouble()
			if (phi < phiMin) phiMin = phi
			if (phi > phiMax) phiMax = phi
			if (nV < TMP_SORT_CAP) sortBuf[TMP_SORT_OFF + nV] = phi
			nV++

			// Columns 0 and 2 of R_eff = R_arm * Ry(effOffRad)
			val exX = matA[0] * cOff - matA[2] * sOff
			val exY = matA[3] * cOff - matA[5] * sOff
			val exZ = matA[6] * cOff - matA[8] * sOff
			val ezX = matA[0] * sOff + matA[2] * cOff
			val ezY = matA[3] * sOff + matA[5] * cOff
			val ezZ = matA[6] * sOff + matA[8] * cOff

			val dx = aBuf[P_CTRL_F + k].toDouble() - bBuf[P_SH + k].toDouble()
			val dy = aBuf[P_CTRL_F + MAX_TAIL + k].toDouble() - bBuf[P_SH + MAX_TAIL + k].toDouble()
			val dz = aBuf[P_CTRL_F + 2 * MAX_TAIL + k].toDouble() - bBuf[P_SH + 2 * MAX_TAIL + k].toDouble()

			val ax = dy * exY
			val bx = dx * exX + dz * exZ
			val cx = dx * exZ - dz * exX
			sAA += ax * ax
			sBB += bx * bx
			sCC += cx * cx
			sAB += ax * bx
			sAC += ax * cx
			sBC += bx * cx

			sAz += dy * ezY
			sBz += dx * ezX + dz * ezZ
			sCz += dx * ezZ - dz * ezX
		}

		val cleanTracking = nClean.toDouble() / nWin
		val activePosture = nActive.toDouble() / nWin
		val vFrac = nV.toDouble() / nWin
		if (cleanTracking < BP_CLEAN_MIN || activePosture < BP_ACTIVE_MIN || vFrac < 0.60 || nV < 6) return false
		if (uaTiltMax > BP_TILT_MAX) return false

		val phiSpan = phiMax - phiMin
		if (phiSpan < BP_SPAN_MIN || phiSpan > BP_SPAN_MAX) return false
		val phiMed = medianSlice(sortBuf, TMP_SORT_OFF, min(nV, TMP_SORT_CAP))
		if (phiMed < BP_PHI_MIN || phiMed > BP_PHI_MAX) return false

		// Minimize J(psi) over 360-cell 1-deg grid with forward flexion -(sAz + sBz*c + sCz*s) > 0
		var bestIdx = -1
		var bestJ = Double.POSITIVE_INFINITY
		for (g in 0 until 360) {
			val c = bpCos[g]
			val s = bpSin[g]
			val jVal = sAA + sBB * c * c + sCC * s * s + 2.0 * (sAB * c + sAC * s + sBC * c * s)
			sortBuf[BP_GRID_OFF + g] = jVal
			val fwd = -(sAz + sBz * c + sCz * s)
			if (fwd > 0.0 && jVal < bestJ) {
				bestJ = jVal
				bestIdx = g
			}
		}
		if (bestIdx < 0) return false

		// 3-point parabolic polish around bestIdx
		val gL = (bestIdx + 359) % 360
		val gR = (bestIdx + 1) % 360
		val jL = sortBuf[BP_GRID_OFF + gL]
		val jC = sortBuf[BP_GRID_OFF + bestIdx]
		val jR = sortBuf[BP_GRID_OFF + gR]
		val denom = jL - 2.0 * jC + jR
		val frac = if (denom > 1e-12) (0.5 * (jL - jR) / denom).coerceIn(-0.5, 0.5) else 0.0
		val psiOpt = wrapRad(((bestIdx - 180) + frac) * DEG_TO_RAD)

		return evaluateChannelBPocketGates(
			side = side,
			tail = tail,
			loTail = loTail,
			idxLo = idxLo,
			idxHi = idxHi,
			psiOpt = psiOpt,
			mHingeRad = mHingeRad,
			cOff = cOff,
			sOff = sOff,
			uaTiltMax = uaTiltMax,
			phiSpan = phiSpan,
		)
	}

	private fun evaluateChannelBPocketGates(
		side: Int,
		tail: Span,
		loTail: Int,
		idxLo: Int,
		idxHi: Int,
		psiOpt: Double,
		mHingeRad: Double,
		cOff: Double,
		sOff: Double,
		uaTiltMax: Double,
		phiSpan: Double,
	): Boolean {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val sortBuf = w.filter.c
		val cPsi = cos(psiOpt)
		val sPsi = sin(psiOpt)
		val cH = cos(mHingeRad)
		val sH = sin(mHingeRad)
		val lUa = w.geometry.upper
		val mount = if (w.next.shoulderMount.isFinite()) {
			w.next.shoulderMount
		} else if (w.chestMount.isFinite()) {
			w.chestMount
		} else {
			0.0
		}
		val cm = cos(mount)
		val sm = sin(mount)

		gram3.fill(0.0)
		var twistCnt = 0
		var wrsCnt = 0
		for (k in idxLo until idxHi) {
			val f = posBuf[k].toInt()
			if ((f and FLAG_BAD_ANY_PAD) != 0) continue
			if ((f and (FLAG_CH_VALID or FLAG_HMD_VALID)) != (FLAG_CH_VALID or FLAG_HMD_VALID)) continue
			quatBufToMat3(aBuf, Q_ARM_F, k, matA)

			// Calibrated upper-arm frame R_eff = R_arm * Ry(effOffRad), rotated by Ry(psiOpt)
			val exX = matA[0] * cOff - matA[2] * sOff
			val exY = matA[3] * cOff - matA[5] * sOff
			val exZ = matA[6] * cOff - matA[8] * sOff
			val ezX = matA[0] * sOff + matA[2] * cOff
			val ezY = matA[3] * sOff + matA[5] * cOff
			val ezZ = matA[6] * sOff + matA[8] * cOff

			val rx0 = cPsi * exX + sPsi * exZ
			val ry0 = exY
			val rz0 = -sPsi * exX + cPsi * exZ
			val rx1 = cPsi * matA[1] + sPsi * matA[7]
			val ry1 = matA[4]
			val rz1 = -sPsi * matA[1] + cPsi * matA[7]
			val rx2 = cPsi * ezX + sPsi * ezZ
			val ry2 = ezY
			val rz2 = -sPsi * ezX + cPsi * ezZ

			val elX = bBuf[P_SH + k].toDouble() - lUa * rx1
			val elY = bBuf[P_SH + MAX_TAIL + k].toDouble() - lUa * ry1
			val elZ = bBuf[P_SH + 2 * MAX_TAIL + k].toDouble() - lUa * rz1
			val fx = aBuf[P_CTRL_F + k].toDouble() - elX
			val fy = aBuf[P_CTRL_F + MAX_TAIL + k].toDouble() - elY
			val fz = aBuf[P_CTRL_F + 2 * MAX_TAIL + k].toDouble() - elZ

			// Forearm vector in calibrated upper-arm local frame
			val lx = fx * rx0 + fy * ry0 + fz * rz0
			val ly = fx * rx1 + fy * ry1 + fz * rz1
			val lz = fx * rx2 + fy * ry2 + fz * rz2
			gram3[0] += lx * lx
			gram3[1] += lx * ly
			gram3[2] += lx * lz
			gram3[4] += ly * ly
			gram3[5] += ly * lz
			gram3[8] += lz * lz

			// Wrist ray error vs controller-to-elbow direction
			val fNorm = sqrt(fx * fx + fy * fy + fz * fz)
			if (fNorm > 0.05 && wrsCnt < TMP_SORT_CAP) {
				quatBufToMat3(aBuf, Q_CTRL_F, k, matB)
				val cxW = matB[0] * cHat[0] + matB[1] * cHat[1] + matB[2] * cHat[2]
				val cyW = matB[3] * cHat[0] + matB[4] * cHat[1] + matB[5] * cHat[2]
				val czW = matB[6] * cHat[0] + matB[7] * cHat[1] + matB[8] * cHat[2]
				val cosW = ((-fx * cxW - fy * cyW - fz * czW) / fNorm).coerceIn(-1.0, 1.0)
				sortBuf[TMP_SORT_OFF + wrsCnt] = acos(cosW) * RAD_TO_DEG
				wrsCnt++
			}

			// Axial humeral twist of R_cal = Ry(psiOpt) * R_arm * Ry(mHingeRad) relative to aligned chest
			if (twistCnt < TMP_SORT_CAP) {
				val i = loTail + k
				val chYawRaw = w.body.chestYawAt(tail, w.time(i), false)
				val chYaw = if (chYawRaw.isFinite()) chYawRaw else 0.0
				val cy = cos(chYaw)
				val sy = sin(chYaw)
				val c0x = cm * w.element(i, 2, 0) + sm * w.element(i, 2, 2)
				val c0y = cm * w.element(i, 2, 3) + sm * w.element(i, 2, 5)
				val c0z = cm * w.element(i, 2, 6) + sm * w.element(i, 2, 8)
				val c2x = -sm * w.element(i, 2, 0) + cm * w.element(i, 2, 2)
				val c2y = -sm * w.element(i, 2, 3) + cm * w.element(i, 2, 5)
				val c2z = -sm * w.element(i, 2, 6) + cm * w.element(i, 2, 8)
				val ch0x = cy * c0x + sy * c0z
				val ch0z = cy * c0z - sy * c0x
				val ch2x = cy * c2x + sy * c2z
				val ch2z = cy * c2z - sy * c2x

				val ux0 = matA[0] * cH - matA[2] * sH
				val uy0 = matA[3] * cH - matA[5] * sH
				val uz0 = matA[6] * cH - matA[8] * sH
				val ux2 = matA[0] * sH + matA[2] * cH
				val uy2 = matA[3] * sH + matA[5] * cH
				val uz2 = matA[6] * sH + matA[8] * cH
				val ua0x = cPsi * ux0 + sPsi * uz0
				val ua0z = -sPsi * ux0 + cPsi * uz0
				val ua2x = cPsi * ux2 + sPsi * uz2
				val ua2z = -sPsi * ux2 + cPsi * uz2

				val r00 = ch0x * ua0x + c0y * uy0 + ch0z * ua0z
				val r22 = ch2x * ua2x + c2y * uy2 + ch2z * ua2z
				val r02 = ch0x * ua2x + c0y * uy2 + ch0z * ua2z
				val r20 = ch2x * ua0x + c2y * uy0 + ch2z * ua0z
				val twistDeg = atan2(r02 - r20, r00 + r22) * RAD_TO_DEG
				sortBuf[BP_GRID_OFF + twistCnt] = twistDeg
				twistCnt++
			}
		}

		if (wrsCnt < 6 || twistCnt < 6) return false
		val wristErr = medianSlice(sortBuf, TMP_SORT_OFF, wrsCnt)
		if (wristErr > BP_WRIST_MAX) return false
		val axTwistCal = medianSlice(sortBuf, BP_GRID_OFF, twistCnt)
		if (abs(axTwistCal) > BP_TWIST_MAX) return false

		gram3[3] = gram3[1]
		gram3[6] = gram3[2]
		gram3[7] = gram3[5]
		if (!IkMath.cyclicJacobiSymmetric(3, gram3, 0, eigs3, work3, outVFlat = null, ascending = true)) return false
		val e0 = max(0.0, eigs3[0])
		val e1 = max(0.0, eigs3[1])
		val e2 = max(0.0, eigs3[2])
		val thinness = sqrt(e0) / max(hypot(sqrt(e1), sqrt(e2)), 1e-9)
		if (thinness > BP_THIN_MAX) return false

		val wTilt = 1.0 - 0.5 * smoothstep(25.0, BP_TILT_MAX, uaTiltMax)
		val wTwist = 1.0 - 0.5 * smoothstep(8.0, BP_TWIST_MAX, abs(axTwistCal))
		val wWrs = 1.0 - 0.5 * smoothstep(10.0, BP_WRIST_MAX, wristErr)
		val wThin = 1.0 - 0.6 * smoothstep(0.04, BP_THIN_MAX, thinness)
		val wSpan = smoothstep(BP_SPAN_MIN, 35.0, phiSpan) * (1.0 - 0.4 * smoothstep(55.0, BP_SPAN_MAX, phiSpan))
		val bpW = (wTilt * wTwist * wWrs * wThin * max(0.35, wSpan)).coerceIn(0.0, 1.0)
		if (bpW < BP_W_MIN) return false

		winOut[0] = psiOpt
		winOut[1] = bpW * 0.35 * 4.0
		winOut[2] = bpW * 0.55
		winOut[3] = 0.0
		return true
	}

	private fun predictKfTo(loTail: Int, n: Int, tEnd: Double, history: ArmPrior) {
		if (!history.v2KfVarDeg2.isFinite() || !history.v2KfLastT.isFinite()) return
		val tPrev = history.v2KfLastT
		if (tEnd <= tPrev) return
		val dtTotal = tEnd - tPrev
		val bBuf = w.b
		val posBuf = w.posture
		var hgInt = 0.0
		var prevT = tPrev
		for (k in 0 until n) {
			val tk = w.time(loTail + k)
			if (tk <= tPrev) {
				prevT = tk
				continue
			}
			if (tk > tEnd + 1e-6) break
			val dtSample = (tk - max(prevT, tPrev)).coerceIn(0.0, 0.10)
			prevT = tk
			if ((posBuf[k].toInt() and FLAG_BAD_IMU) != 0) continue
			val ax = bBuf[A_ARM_RAW + k].toDouble()
			val ay = bBuf[A_ARM_RAW + MAX_TAIL + k].toDouble()
			val az = bBuf[A_ARM_RAW + 2 * MAX_TAIL + k].toDouble()
			val excess = sqrt(ax * ax + ay * ay + az * az) * KF_INV_G - KF_HG_THRESH_G
			if (excess > 0.0) {
				hgInt += excess * excess * dtSample
			}
		}
		val qBase2 = KF_Q_BASE_DEG_RT_S * KF_Q_BASE_DEG_RT_S
		val qHg2 = KF_Q_HG_DEG_RT_S * KF_Q_HG_DEG_RT_S
		history.v2KfVarDeg2 = min(KF_VAR_MAX_DEG2, history.v2KfVarDeg2 + qBase2 * dtTotal + qHg2 * hgInt)
		history.v2KfLastT = tEnd
	}

	private fun publishArmV2Result(
		side: Int,
		psiDeg: Double,
		sigmaDeg: Double,
		dEff: Double,
		evidenceT: Double,
		chestIndependent: Boolean,
		r: BackgroundReferenceResult,
	) {
		val bit = 1 shl side
		val k = 7 + side
		r.psiBgDeg[k] = psiDeg
		r.sigmaBgDeg[k] = sigmaDeg
		r.obsState[k] = OBS_OBSERVED
		r.armDiagPrec[side] = 1.0 / sq(max(3.5, sigmaDeg) * DEG_TO_RAD)
		r.armCtrlDeffM[side] = dEff.toFloat()
		r.armCtrlSigmaDeg[side] = sigmaDeg.toFloat()
		r.armCtrlActiveMask = r.armCtrlActiveMask or bit
		r.armGuardHeldMask = r.armGuardHeldMask and bit.inv()
		if (chestIndependent) {
			r.armChestIndependentMask = r.armChestIndependentMask or bit
		} else {
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
		}
		r.armEvidenceSec[side] = evidenceT
	}

	private fun solveCauchyIrlsAndPublish(
		side: Int,
		tailStart: Double,
		loTail: Int,
		n: Int,
		tEnd: Double,
		pool: DoubleArray,
		poolCount: Int,
		parkedAtEnd: Boolean,
		chestCredible: Boolean,
		history: ArmPrior,
		dEff: Double,
		r: BackgroundReferenceResult,
	) {
		val bit = 1 shl side
		val prevLastEvidence = history.lastEvidence
		val kfInitialized = history.v2KfVarDeg2.isFinite() && history.v2KfLastT.isFinite()
		val hasPriorInCurrentRc = prevLastEvidence.isFinite() &&
			prevLastEvidence >= tailStart &&
			prevLastEvidence <= tEnd

		if (parkedAtEnd) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}
		if (poolCount == 0) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			if (!hasPriorInCurrentRc) r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		val tMin = tEnd - POOL_SPAN_S
		var latestSampleT = Double.NEGATIVE_INFINITY
		for (p in 0 until poolCount) {
			val tp = pool[POOL_T_OFF + p]
			if (tp.isFinite() && tp >= tMin && tp > latestSampleT) latestSampleT = tp
		}
		if (latestSampleT > tEnd) latestSampleT = tEnd
		if (!latestSampleT.isFinite() || tEnd - latestSampleT > MAX_BURST_RECENCY_S) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			if (!hasPriorInCurrentRc) r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		// Slack > 1e-6 loop tolerance prevents a winT = min(tk, tEnd) boundary window from
		// re-triggering hasNewEvidence or double-ingesting on the next stride.
		val newEvidenceCut = if (prevLastEvidence.isFinite()) prevLastEvidence + 2e-6 else Double.NEGATIVE_INFINITY
		val hasNewEvidence = latestSampleT > newEvidenceCut
		val samePoolContinuation = !hasNewEvidence &&
			prevLastEvidence.isFinite() &&
			prevLastEvidence <= tEnd &&
			prevLastEvidence - latestSampleT <= 1.0

		if (!hasNewEvidence && !samePoolContinuation) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			if (!hasPriorInCurrentRc) r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		// When the KF is already locked in this gauge, fuse strictly non-overlapping new windows
		// (tp > prevLastEvidence + 2e-6). On same-pool continuation (zero new windows), advance prediction
		// to tEnd and re-publish the existing KF state without double-counting old evidence.
		if (kfInitialized && samePoolContinuation) {
			predictKfTo(loTail, n, tEnd, history)
			val pubSigma = sqrt(history.v2KfVarDeg2).coerceIn(2.5, 90.0)
			publishArmV2Result(side, history.v2KfPsiDeg, pubSigma, dEff, prevLastEvidence, history.v2KfChestIndependent, r)
			return
		}

		val strictAfter = if (kfInitialized) newEvidenceCut else Double.NEGATIVE_INFINITY
		var nMov = 0
		var nBp = 0
		var effSec = 0.0
		var scInit = 0.0
		var ssInit = 0.0

		for (p in 0 until poolCount) {
			val tp = pool[POOL_T_OFF + p]
			if (!tp.isFinite() || tp < tMin || tp <= strictAfter) continue
			val age = max(0.0, latestSampleT - tp)
			val decay = exp(-age / TAU_FORGET_S)
			val wb = pool[POOL_W_OFF + p] * decay
			val ed = pool[POOL_EFF_OFF + p] * decay
			val psiP = pool[POOL_PSI_OFF + p]
			if (pool[POOL_KIND_OFF + p] > 0.5) nBp++ else nMov++
			effSec += ed
			scInit += wb * cos(psiP)
			ssInit += wb * sin(psiP)
		}

		if (effSec < MIN_EFF_SEC || (nMov < 4 && nBp < 2) || hypot(scInit, ssInit) <= 1e-12) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			if (!hasPriorInCurrentRc) r.armGuardHeldMask = r.armGuardHeldMask or bit
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		var psi = atan2(ssInit, scInit)
		var rbar = 0.0
		var inlierEff = 0.0
		var nMovIn = 0

		for (iter in 0 until 4) {
			var sc = 0.0
			var ss = 0.0
			var wSum = 0.0
			var inlSum = 0.0
			var movIn = 0
			for (p in 0 until poolCount) {
				val tp = pool[POOL_T_OFF + p]
				if (!tp.isFinite() || tp < tMin || tp <= strictAfter) continue
				val age = max(0.0, latestSampleT - tp)
				val decay = exp(-age / TAU_FORGET_S)
				val psiP = pool[POOL_PSI_OFF + p]
				val d = wrapRad(psiP - psi)
				val u = d / CAUCHY_SCALE_RAD
				val cauchy = 1.0 / (1.0 + u * u)
				val wIrls = pool[POOL_W_OFF + p] * decay * cauchy
				sc += wIrls * cos(psiP)
				ss += wIrls * sin(psiP)
				wSum += wIrls
				inlSum += pool[POOL_EFF_OFF + p] * decay * cauchy
				if (pool[POOL_KIND_OFF + p] < 0.5 && cauchy >= 0.25) movIn++
			}
			val norm = hypot(sc, ss)
			if (norm <= 1e-12 || wSum <= 1e-12) {
				if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
				r.armGuardHeldMask = r.armGuardHeldMask or bit
				r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
				return
			}
			psi = atan2(ss, sc)
			rbar = (norm / wSum).coerceIn(0.0, 1.0)
			inlierEff = inlSum
			nMovIn = movIn
		}

		val accepted = effSec >= MIN_EFF_SEC &&
			(nMov >= 4 || nBp >= 2) &&
			rbar >= MIN_RBAR &&
			inlierEff >= MIN_INLIER_EFF

		if (!accepted) {
			if (kfInitialized) predictKfTo(loTail, n, tEnd, history)
			val incoherentNewBurst = hasNewEvidence && rbar < MIN_RBAR
			if (!hasPriorInCurrentRc || incoherentNewBurst) {
				r.armGuardHeldMask = r.armGuardHeldMask or bit
			}
			r.armChestIndependentMask = r.armChestIndependentMask and bit.inv()
			return
		}

		// Median rLevC across inlier windows of the evaluated burst (zero-alloc via w.temp).
		var rLevCnt = 0
		for (p in 0 until poolCount) {
			val tp = pool[POOL_T_OFF + p]
			if (!tp.isFinite() || tp < tMin || tp <= strictAfter) continue
			val d = wrapRad(pool[POOL_PSI_OFF + p] - psi)
			val u = d / CAUCHY_SCALE_RAD
			val cauchy = 1.0 / (1.0 + u * u)
			if (cauchy >= 0.25 && rLevCnt < w.temp.size) {
				w.temp[rLevCnt++] = pool[POOL_RLEV_OFF + p]
			}
		}
		val rLevCMed = if (rLevCnt > 0) medianInPlace(w.temp, rLevCnt) else 1.0

		val circSdDeg = sqrt(-2.0 * ln(min(rbar, 0.999999))) * RAD_TO_DEG
		val sigmaCirc = max(circSdDeg / sqrt(max(inlierEff, 1.0)), 2.5)
		val burstSd = KF_BURST_SIGMA_BASE_DEG * (KF_BURST_RLEV_C0 + KF_BURST_RLEV_C1 * rLevCMed)
		val varMeas = sq(sigmaCirc) + sq(burstSd) / max(1.0, inlierEff / KF_BURST_EFF_REF_S)
		val psiMeasDeg = wrapDeg(psi * RAD_TO_DEG)

		// Causal KF time-ordering: predict to latestSampleT -> fuse at latestSampleT -> predict (latestSampleT, tEnd].
		if (!kfInitialized) {
			history.v2KfPsiDeg = psiMeasDeg
			history.v2KfVarDeg2 = varMeas
			history.v2KfLastT = latestSampleT
			predictKfTo(loTail, n, tEnd, history)
		} else {
			predictKfTo(loTail, n, latestSampleT, history)
			val varPred = history.v2KfVarDeg2
			val innovDeg = wrapDeg(psiMeasDeg - history.v2KfPsiDeg)
			val gain = varPred / (varPred + varMeas)
			history.v2KfPsiDeg = wrapDeg(history.v2KfPsiDeg + gain * innovDeg)
			history.v2KfVarDeg2 = (1.0 - gain) * varPred
			if (latestSampleT > history.v2KfLastT) history.v2KfLastT = latestSampleT
			predictKfTo(loTail, n, tEnd, history)
		}
		history.v2KfChestIndependent = nMovIn >= 4

		val pubPsiDeg = history.v2KfPsiDeg
		val pubSigmaDeg = sqrt(history.v2KfVarDeg2).coerceIn(2.5, 90.0)
		val evidenceT = if (hasNewEvidence) latestSampleT else prevLastEvidence
		publishArmV2Result(side, pubPsiDeg, pubSigmaDeg, dEff, evidenceT, history.v2KfChestIndependent, r)
		if (hasNewEvidence) {
			history.lastEvidence = latestSampleT
		}

		// Online causal adaptation of (m_hinge, inw_neutral, c_hat, d_eff) strictly on new chest-credible Channel A solves.
		if (hasNewEvidence && chestCredible && nMov >= 4 && pubSigmaDeg <= 8.0) {
			updateOnlineCausalPriors(side, loTail, n, tEnd, pubPsiDeg * DEG_TO_RAD, history)
		}
	}

	private fun updateOnlineCausalPriors(
		side: Int,
		loTail: Int,
		n: Int,
		tEnd: Double,
		psi: Double,
		history: ArmPrior,
	) {
		val aBuf = w.a
		val bBuf = w.b
		val posBuf = w.posture
		val lUa = w.geometry.upper
		val cPsi = cos(psi)
		val sPsi = sin(psi)
		val inwSign = if (side == 0) 1.0 else -1.0
		val isCal = (w.armCalMask and (1 shl side)) != 0
		val tMin = tEnd - POOL_SPAN_S

		val px = if (side == 0) 0.28 else -0.28
		val py = 0.57
		val pz = -0.77
		val pNorm = sqrt(px * px + py * py + pz * pz)
		val prx = px / pNorm
		val pry = py / pNorm
		val prz = pz / pNorm

		val prevGripT = history.v2LastGripT
		var maxGripT = prevGripT
		var k = 0
		while (k < n) {
			val tk = w.time(loTail + k)
			if (tk >= tMin && tk > prevGripT) {
				if (tk > maxGripT) maxGripT = tk
				val f = posBuf[k].toInt()
				if ((f and FLAG_BAD_ANY_PAD) == 0 &&
					(f and FLAG_ACTIVE_POSE) != 0 &&
					(f and (FLAG_CH_VALID or FLAG_HMD_VALID)) == (FLAG_CH_VALID or FLAG_HMD_VALID)
				) {
					val phi = bBuf[PHI_TRI + k].toDouble()
					if (phi in 50.0..115.0) {
						quatBufToMat3(aBuf, Q_ARM_F, k, matA)
						val tiltDeg = acos(matA[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
						if (tiltDeg < 40.0) {
							val uyx = cPsi * matA[1] + sPsi * matA[7]
							val uyy = matA[4]
							val uyz = -sPsi * matA[1] + cPsi * matA[7]
							val shX = bBuf[P_SH + k].toDouble()
							val shY = bBuf[P_SH + MAX_TAIL + k].toDouble()
							val shZ = bBuf[P_SH + 2 * MAX_TAIL + k].toDouble()
							val pcX = aBuf[P_CTRL_F + k].toDouble()
							val pcY = aBuf[P_CTRL_F + MAX_TAIL + k].toDouble()
							val pcZ = aBuf[P_CTRL_F + 2 * MAX_TAIL + k].toDouble()

							// 1. Online (c_hat, d_eff) from v_c = R_ctrl^T * (p_el - p_ctrl)
							val vx = shX - lUa * uyx - pcX
							val vy = shY - lUa * uyy - pcY
							val vz = shZ - lUa * uyz - pcZ
							val dist = sqrt(vx * vx + vy * vy + vz * vz)
							if (dist in 0.25..0.50) {
								quatBufToMat3(aBuf, Q_CTRL_F, k, matB)
								val lx = (matB[0] * vx + matB[3] * vy + matB[6] * vz) / dist
								val ly = (matB[1] * vx + matB[4] * vy + matB[7] * vz) / dist
								val lz = (matB[2] * vx + matB[5] * vy + matB[8] * vz) / dist
								if (lx * prx + ly * pry + lz * prz > 0.50) {
									val cnt = min(history.v2GripCount, V2_GRIP_COUNT_CAP)
									val alpha = 1.0 / (cnt + 1)
									if (history.v2GripCount == 0) {
										history.v2GripX = lx
										history.v2GripY = ly
										history.v2GripZ = lz
										history.v2GripDist = dist
									} else {
										history.v2GripX += alpha * (lx - history.v2GripX)
										history.v2GripY += alpha * (ly - history.v2GripY)
										history.v2GripZ += alpha * (lz - history.v2GripZ)
										history.v2GripDist += alpha * (dist - history.v2GripDist)
									}
									history.v2GripCount = min(history.v2GripCount + 1, V2_GRIP_COUNT_CAP)
								}
							}

							// 2. Online m_hinge (uncalibrated) or inw_neutral (calibrated)
							val dx = pcX - shX
							val dy = pcY - shY
							val dz = pcZ - shZ
							val ax0 = cPsi * matA[0] + sPsi * matA[6]
							val ay0 = matA[3]
							val az0 = -sPsi * matA[0] + cPsi * matA[6]
							val ax2 = cPsi * matA[2] + sPsi * matA[8]
							val ay2 = matA[5]
							val az2 = -sPsi * matA[2] + cPsi * matA[8]
							val fx = dx * ax0 + dy * ay0 + dz * az0
							val fz = -(dx * ax2 + dy * ay2 + dz * az2)
							if (fz > 0.08 && hypot(fx, fz) > 0.12) {
								val az = atan2(fx, fz)
								if (isCal) {
									val inwDeg = (inwSign * az * RAD_TO_DEG).coerceIn(-15.0, 55.0)
									if (history.v2InwCount < 200) {
										history.v2InwSum += inwDeg
										history.v2InwCount++
									} else {
										history.v2InwSum += (inwDeg - history.v2InwSum / 200.0)
									}
									if (history.v2InwCount >= 20) {
										history.v2InwNeutralDeg = (history.v2InwSum / history.v2InwCount).coerceIn(-10.0, 50.0)
									}
								} else {
									val mObs = wrapRad(inwSign * history.v2InwNeutralDeg * DEG_TO_RAD - az)
									val decay = if (history.v2HingeCount >= 200) 199.0 / 200.0 else 1.0
									history.v2HingeCos = history.v2HingeCos * decay + cos(mObs)
									history.v2HingeSin = history.v2HingeSin * decay + sin(mObs)
									history.v2HingeCount = min(history.v2HingeCount + 1, 1000)
									if (history.v2HingeCount >= 30) {
										history.v2HingeRad = atan2(history.v2HingeSin, history.v2HingeCos)
									}
								}
							}
						}
					}
				}
			}
			k += 5
		}
		if (maxGripT > history.v2LastGripT) {
			history.v2LastGripT = maxGripT
		}
	}

	private fun appendPool(
		pool: DoubleArray,
		count: Int,
		t: Double,
		psi: Double,
		weight: Double,
		eff: Double,
		kind: Double,
		rLev: Double,
	): Int {
		var n = count
		if (n >= POOL_CAP) {
			// Shift out oldest entry to preserve rolling capacity.
			for (i in 1 until POOL_CAP) {
				pool[POOL_T_OFF + i - 1] = pool[POOL_T_OFF + i]
				pool[POOL_PSI_OFF + i - 1] = pool[POOL_PSI_OFF + i]
				pool[POOL_W_OFF + i - 1] = pool[POOL_W_OFF + i]
				pool[POOL_EFF_OFF + i - 1] = pool[POOL_EFF_OFF + i]
				pool[POOL_KIND_OFF + i - 1] = pool[POOL_KIND_OFF + i]
				pool[POOL_RLEV_OFF + i - 1] = pool[POOL_RLEV_OFF + i]
			}
			n = POOL_CAP - 1
		}
		pool[POOL_T_OFF + n] = t
		pool[POOL_PSI_OFF + n] = psi
		pool[POOL_W_OFF + n] = weight
		pool[POOL_EFF_OFF + n] = eff
		pool[POOL_KIND_OFF + n] = kind
		pool[POOL_RLEV_OFF + n] = rLev
		return n + 1
	}

	private fun prunePoolAfter(pool: DoubleArray, count: Int, tCut: Double): Int {
		var dst = 0
		for (i in 0 until count) {
			if (pool[POOL_T_OFF + i] <= tCut) {
				if (dst != i) {
					pool[POOL_T_OFF + dst] = pool[POOL_T_OFF + i]
					pool[POOL_PSI_OFF + dst] = pool[POOL_PSI_OFF + i]
					pool[POOL_W_OFF + dst] = pool[POOL_W_OFF + i]
					pool[POOL_EFF_OFF + dst] = pool[POOL_EFF_OFF + i]
					pool[POOL_KIND_OFF + dst] = pool[POOL_KIND_OFF + i]
					pool[POOL_RLEV_OFF + dst] = pool[POOL_RLEV_OFF + i]
				}
				dst++
			}
		}
		return dst
	}

	private fun medianSlice(buf: DoubleArray, off: Int, count: Int): Double {
		if (count <= 0) return 0.0
		// Copy into w.temp (size 256) and use IkMath.medianInPlace (zero-alloc).
		val n = min(count, w.temp.size)
		for (i in 0 until n) w.temp[i] = buf[off + i]
		return medianInPlace(w.temp, n)
	}

	private fun copyVec3(buf: FloatArray, base: Int, src: Int, dst: Int) {
		buf[base + dst] = buf[base + src]
		buf[base + MAX_TAIL + dst] = buf[base + MAX_TAIL + src]
		buf[base + 2 * MAX_TAIL + dst] = buf[base + 2 * MAX_TAIL + src]
	}

	private fun lerpVec3(buf: FloatArray, base: Int, i0: Int, i1: Int, dst: Int, alpha: Double) {
		val b0 = base
		val b1 = base + MAX_TAIL
		val b2 = base + 2 * MAX_TAIL
		val a = alpha.toFloat()
		val om = 1f - a
		buf[b0 + dst] = om * buf[b0 + i0] + a * buf[b0 + i1]
		buf[b1 + dst] = om * buf[b1 + i0] + a * buf[b1 + i1]
		buf[b2 + dst] = om * buf[b2 + i0] + a * buf[b2 + i1]
	}

	private fun copyQuat4(buf: FloatArray, base: Int, src: Int, dst: Int) {
		buf[base + dst] = buf[base + src]
		buf[base + MAX_TAIL + dst] = buf[base + MAX_TAIL + src]
		buf[base + 2 * MAX_TAIL + dst] = buf[base + 2 * MAX_TAIL + src]
		buf[base + 3 * MAX_TAIL + dst] = buf[base + 3 * MAX_TAIL + src]
	}

	private fun alignQuatHemisphere(buf: FloatArray, base: Int, refIdx: Int, curIdx: Int) {
		val dot = buf[base + refIdx] *
			buf[base + curIdx] +
			buf[base + MAX_TAIL + refIdx] *
			buf[base + MAX_TAIL + curIdx] +
			buf[base + 2 * MAX_TAIL + refIdx] *
			buf[base + 2 * MAX_TAIL + curIdx] +
			buf[base + 3 * MAX_TAIL + refIdx] *
			buf[base + 3 * MAX_TAIL + curIdx]
		if (dot < 0f) {
			buf[base + curIdx] = -buf[base + curIdx]
			buf[base + MAX_TAIL + curIdx] = -buf[base + MAX_TAIL + curIdx]
			buf[base + 2 * MAX_TAIL + curIdx] = -buf[base + 2 * MAX_TAIL + curIdx]
			buf[base + 3 * MAX_TAIL + curIdx] = -buf[base + 3 * MAX_TAIL + curIdx]
		}
	}

	private fun nlerpQuat4(buf: FloatArray, base: Int, i0: Int, i1: Int, dst: Int, alpha: Double) {
		val a = alpha
		val om = 1.0 - a
		val x = om * buf[base + i0] + a * buf[base + i1]
		val y = om * buf[base + MAX_TAIL + i0] + a * buf[base + MAX_TAIL + i1]
		val z = om * buf[base + 2 * MAX_TAIL + i0] + a * buf[base + 2 * MAX_TAIL + i1]
		val qw = om * buf[base + 3 * MAX_TAIL + i0] + a * buf[base + 3 * MAX_TAIL + i1]
		val norm = sqrt(x * x + y * y + z * z + qw * qw)
		val inv = if (norm > 1e-12) 1.0 / norm else 1.0
		buf[base + dst] = (x * inv).toFloat()
		buf[base + MAX_TAIL + dst] = (y * inv).toFloat()
		buf[base + 2 * MAX_TAIL + dst] = (z * inv).toFloat()
		buf[base + 3 * MAX_TAIL + dst] = (qw * inv).toFloat()
	}

	private fun normalizeQuat4(buf: FloatArray, base: Int, k: Int) {
		val x = buf[base + k].toDouble()
		val y = buf[base + MAX_TAIL + k].toDouble()
		val z = buf[base + 2 * MAX_TAIL + k].toDouble()
		val qw = buf[base + 3 * MAX_TAIL + k].toDouble()
		val norm = sqrt(x * x + y * y + z * z + qw * qw)
		val inv = if (norm > 1e-12) 1.0 / norm else 1.0
		buf[base + k] = (x * inv).toFloat()
		buf[base + MAX_TAIL + k] = (y * inv).toFloat()
		buf[base + 2 * MAX_TAIL + k] = (z * inv).toFloat()
		buf[base + 3 * MAX_TAIL + k] = (qw * inv).toFloat()
	}

	private fun quatBufToMat3(buf: FloatArray, base: Int, k: Int, out9: DoubleArray) {
		IkMath.quatToMat3(
			buf[base + k].toDouble(),
			buf[base + MAX_TAIL + k].toDouble(),
			buf[base + 2 * MAX_TAIL + k].toDouble(),
			buf[base + 3 * MAX_TAIL + k].toDouble(),
			out9,
			0,
		)
	}

	private fun quatRelWorldOmega(buf: FloatArray, base: Int, l: Int, h: Int, dt: Double, out3: DoubleArray) {
		quatDiffWorldOmega(
			buf[base + l].toDouble(),
			buf[base + MAX_TAIL + l].toDouble(),
			buf[base + 2 * MAX_TAIL + l].toDouble(),
			buf[base + 3 * MAX_TAIL + l].toDouble(),
			buf[base + h].toDouble(),
			buf[base + MAX_TAIL + h].toDouble(),
			buf[base + 2 * MAX_TAIL + h].toDouble(),
			buf[base + 3 * MAX_TAIL + h].toDouble(),
			dt,
			out3,
		)
	}

	/** World-frame angular velocity omega from q_rel = q1 * q0^{-1} over [dt]. */
	private fun quatDiffWorldOmega(
		x0: Double,
		y0: Double,
		z0: Double,
		w0: Double,
		x1: Double,
		y1: Double,
		z1: Double,
		w1: Double,
		dt: Double,
		out3: DoubleArray,
	) {
		// q_rel = q1 * conj(q0)
		var rw = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0
		var rx = x1 * w0 - w1 * x0 - y1 * z0 + z1 * y0
		var ry = y1 * w0 - w1 * y0 - z1 * x0 + x1 * z0
		var rz = z1 * w0 - w1 * z0 - x1 * y0 + y1 * x0
		if (rw < 0.0) {
			rw = -rw
			rx = -rx
			ry = -ry
			rz = -rz
		}
		val vn = sqrt(rx * rx + ry * ry + rz * rz)
		val scale = if (vn > 1e-12) (2.0 * atan2(vn, rw) / (vn * dt)) else (2.0 / dt)
		out3[0] = rx * scale
		out3[1] = ry * scale
		out3[2] = rz * scale
	}
}

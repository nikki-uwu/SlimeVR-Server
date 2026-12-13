package dev.slimevr.tracking.processor.ik

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.tanh

/**
 * 1D sagittal curved-spine pitch model (`Sig28`) used by batch calibration FK
 * (`UnifiedCalibrationInit` / `UnifiedCalibrationMap`) together with the zero-phase
 * `1.0 Hz` `FloorDamper`. Outputs 4 pitch deltas in radians: `[neck, upperChest, chest, waist]`.
 */
object CalibrationSig28 {

	private const val DEG_TO_RAD = IkDefaults.DEG_TO_RAD
	private const val RAD_TO_DEG = IkDefaults.RAD_TO_DEG

	private fun sigmoid(x: Double): Double {
		val c = x.coerceIn(-40.0, 40.0)
		return 1.0 / (1.0 + exp(-c))
	}

	private fun softplus(x: Double): Double = ln(1.0 + exp(-abs(x))) + max(x, 0.0)

	@JvmStatic
	fun computeRawDeltasRad(
		rHmd: DoubleArray,
		rSl: DoubleArray,
		out4Rad: DoubleArray,
	) {
		val hpOff = 0
		val waOff = 9
		val chOff = 18

		val waCh11 = rSl[waOff + 1] * rSl[chOff + 1] + rSl[waOff + 4] * rSl[chOff + 4] + rSl[waOff + 7] * rSl[chOff + 7]
		val waCh21 = rSl[waOff + 2] * rSl[chOff + 1] + rSl[waOff + 5] * rSl[chOff + 4] + rSl[waOff + 8] * rSl[chOff + 7]
		val flexThorDeg = atan2(-waCh21, waCh11) * RAD_TO_DEG

		val hpWa11 = rSl[hpOff + 1] * rSl[waOff + 1] + rSl[hpOff + 4] * rSl[waOff + 4] + rSl[hpOff + 7] * rSl[waOff + 7]
		val hpWa21 = rSl[hpOff + 2] * rSl[waOff + 1] + rSl[hpOff + 5] * rSl[waOff + 4] + rSl[hpOff + 8] * rSl[waOff + 7]
		val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG

		val chHmd11 = rSl[chOff + 1] * rHmd[1] + rSl[chOff + 4] * rHmd[4] + rSl[chOff + 7] * rHmd[7]
		val chHmd21 = rSl[chOff + 2] * rHmd[1] + rSl[chOff + 5] * rHmd[4] + rSl[chOff + 8] * rHmd[7]
		val extCervDeg = atan2(chHmd21, chHmd11) * RAD_TO_DEG

		val totSpineDeg = flexThorDeg + flexLumbDeg

		val thChDeg = atan2(rSl[chOff + 5], rSl[chOff + 4]) * RAD_TO_DEG
		val thWaDeg = atan2(rSl[waOff + 5], rSl[waOff + 4]) * RAD_TO_DEG
		val thHmdDeg = atan2(rHmd[5], rHmd[4]) * RAD_TO_DEG

		val gFwd = PostureAndStandingState.smoothstep((thChDeg - 24.0) / 36.0)
		val gWa = PostureAndStandingState.smoothstep((thWaDeg - 22.0) / 36.0)
		val wRound = sigmoid((totSpineDeg - 28.0) / 7.5)
		val effCurve = softplus((totSpineDeg - 8.0) / 3.0) * 3.0

		val rawCh = gFwd * (0.09 * effCurve * (1.0 - wRound) + wRound * 0.27 * effCurve)
		val dChDeg = 14.5 * tanh(rawCh / 14.5)

		val rawWa = gWa *
			(
				0.04 *
					softplus((flexLumbDeg - 10.0) / 3.0) *
					3.0 +
					0.05 *
					wRound *
					softplus((flexLumbDeg - 15.0) / 3.0) *
					3.0
				)
		val dWaDeg = 5.0 * tanh(rawWa / 5.0)

		val gDeep = PostureAndStandingState.smoothstep((thChDeg - 55.0) / 45.0)
		val rawNk = gDeep *
			wRound *
			(
				0.10 *
					softplus(extCervDeg / 4.0) *
					4.0 +
					0.14 *
					softplus((thHmdDeg - 30.0) / 4.0) *
					4.0
				)
		val dNkDeg = 14.0 * tanh(rawNk / 14.0)

		out4Rad[0] = dNkDeg * DEG_TO_RAD
		out4Rad[1] = dChDeg * DEG_TO_RAD
		out4Rad[2] = dChDeg * DEG_TO_RAD
		out4Rad[3] = dWaDeg * DEG_TO_RAD
	}
}

package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.ik.CalibBatch
import dev.slimevr.tracking.processor.ik.CalibGeometry
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import io.github.axisangles.ktmath.Quaternion

/** Headless runner acting as the server. No solver waits in the production pose loop. */
internal fun IkHeadingManager.awaitCalibration(): IkHeadingManager.IkStatusSnapshot {
	val deadline = System.nanoTime() + 30_000_000_000L
	while (calibration.paused) {
		check(System.nanoTime() < deadline) { "Calibration did not publish" }
		Thread.sleep(2)
		calibration.poll()
	}
	return forceRefreshSnapshot()
}

internal fun batchMount(
	nTotal: Int,
	tSec: DoubleArray,
	connMask: IntArray,
	qRaw: FloatArray,
	aRaw: FloatArray,
	hmdPos: FloatArray,
	hmdRot: FloatArray,
	armsCopy: Array<ArmsResetModes>,
): ContinuousMountingCalibrator.SolveOutcome {
	val b = IkCaptureBuffer(9)
	for (i in 0 until nTotal) {
		b.direct(tSec[i], connMask[i], qRaw.copyOfRange(i * 36, i * 36 + 36), aRaw.copyOfRange(i * 27, i * 27 + 27), armsCopy[0])
	}
	hmdPos.copyInto(b.hPos, endIndex = nTotal * 3)
	hmdRot.copyInto(b.hRot, endIndex = nTotal * 4)
	return CalibBatch(b, CalibGeometry(), ContinuousMountingCalibrator.Companion.OtpePriorContext(), true).solve().mount
}

internal fun PhysicsProportionsCalibrator.addDirectSampleV2(
	tS: Double,
	connectedMask: Int,
	phX: Double,
	phY: Double,
	phZ: Double,
	qH: Quaternion,
	qRaw9x4: FloatArray,
	aRaw9x3: FloatArray = FloatArray(9 * 3),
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
	if (frames == null) startCapture()
	val b = frames!!
	val i = b.direct(tS, connectedMask and freshMask, qRaw9x4, aRaw9x3, armsMode)
	if (i < 0) return
	b.hPos[i * 3] = phX.toFloat()
	b.hPos[i * 3 + 1] = phY.toFloat()
	b.hPos[i * 3 + 2] = phZ.toFloat()
	fun write(q: Quaternion, dst: FloatArray) {
		dst[i * 4] = q.x
		dst[i * 4 + 1] = q.y
		dst[i * 4 + 2] = q.z
		dst[i * 4 + 3] = q.w
	}
	fun hand(h: IkCaptureBuffer.Hand, pos: DoubleArray, present: Boolean, rot: Boolean?, q: Quaternion, reset: Boolean) {
		h.present[i] = present
		h.needReset[i] = reset
		h.rotated[i] = present && (rot ?: (q != Quaternion.IDENTITY))
		if (present) for (j in 0..2) h.position[i * 3 + j] = pos[j].toFloat()
		write(q, h.rotation)
	}
	write(qH, b.hRot)
	hand(b.left, handPosL, hasHandL, hasHandRotL, qHandL, handRawNeedResetL)
	hand(b.right, handPosR, hasHandR, hasHandRotR, qHandR, handRawNeedResetR)
	b.progress(i)
}

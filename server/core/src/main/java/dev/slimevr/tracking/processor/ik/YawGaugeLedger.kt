package dev.slimevr.tracking.processor.ik

import kotlin.math.abs
import kotlin.math.min

/**
 * Single-authority `Event C` yaw-gauge ledger (`om_yaw_comp` and `m_hat`) with lock-free,
 * tear-free seqlock reads and zero-allocation hot paths.
 */
class YawGaugeLedger {

	companion object {
		const val SLOTS = 9
		const val MOUNT_SLOTS = 7
		const val EPS_RAD = 1e-5
	}

	private val writeLock = Any()

	@Volatile
	private var seq: Long = 0L

	private val mHatRad = DoubleArray(SLOTS)
	private val omYawCompRad = DoubleArray(SLOTS)

	@Volatile
	var calibratedMode: Boolean = false
		private set

	@Volatile
	var hasNonZeroComp: Boolean = false
		private set

	fun setCalibratedMode(calibrated: Boolean) {
		synchronized(writeLock) {
			if (calibratedMode == calibrated) return
			seq++
			calibratedMode = calibrated
			seq++
		}
	}

	fun setMHatRad(slot: Int, rad: Double) {
		if (slot !in 0 until SLOTS) return
		val v = if (rad.isFinite()) IkMath.wrapRad(rad) else 0.0
		synchronized(writeLock) {
			seq++
			mHatRad[slot] = v
			seq++
		}
	}

	fun onYawReset() {
		synchronized(writeLock) {
			seq++
			var anyNonZero = false
			val latch = !calibratedMode
			for (s in 0 until SLOTS) {
				val mh = mHatRad[s]
				val comp = if (latch && abs(mh) > EPS_RAD) mh else 0.0
				omYawCompRad[s] = comp
				if (comp != 0.0) anyNonZero = true
			}
			hasNonZeroComp = anyNonZero
			seq++
		}
	}

	@JvmOverloads
	fun onFullOrMountingReset(newCalibratedMode: Boolean = false, clearMHat: Boolean = true) {
		synchronized(writeLock) {
			seq++
			calibratedMode = newCalibratedMode
			for (s in 0 until SLOTS) {
				omYawCompRad[s] = 0.0
				if (clearMHat) mHatRad[s] = 0.0
			}
			hasNonZeroComp = false
			seq++
		}
	}

	fun resetSlot(slot: Int) {
		if (slot !in 0 until MOUNT_SLOTS) return
		synchronized(writeLock) {
			seq++
			mHatRad[slot] = 0.0
			omYawCompRad[slot] = 0.0
			hasNonZeroComp = omYawCompRad.any { abs(it) > EPS_RAD }
			seq++
		}
	}

	fun reset() {
		onFullOrMountingReset(newCalibratedMode = false, clearMHat = true)
	}

	fun getMHatRad(slot: Int): Double {
		if (slot !in 0 until SLOTS) return 0.0
		while (true) {
			val s1 = seq
			if ((s1 and 1L) != 0L) continue
			val v = mHatRad[slot]
			if (seq == s1) return v
		}
	}

	fun getOmYawCompRad(slot: Int): Double {
		if (slot !in 0 until SLOTS || !hasNonZeroComp) return 0.0
		while (true) {
			val s1 = seq
			if ((s1 and 1L) != 0L) continue
			val v = omYawCompRad[slot]
			if (seq == s1) return if (abs(v) > EPS_RAD) v else 0.0
		}
	}

	fun effectiveAppliedYawRad(slot: Int, ahYawRad: Double): Double = if (ahYawRad.isFinite()) IkMath.wrapRad(ahYawRad + getOmYawCompRad(slot)) else 0.0

	fun effectiveEstimatorYawRad(slot: Int, rawYawRad: Double): Double = if (rawYawRad.isFinite()) IkMath.wrapRad(rawYawRad - getOmYawCompRad(slot)) else 0.0

	@JvmOverloads
	fun copyOmYawCompRad(out: DoubleArray, count: Int = min(SLOTS, out.size)): Int {
		val n = count.coerceIn(0, min(SLOTS, out.size))
		while (true) {
			val s1 = seq
			if ((s1 and 1L) != 0L) continue
			var mask = 0
			for (s in 0 until n) {
				val v = omYawCompRad[s]
				if (abs(v) > EPS_RAD) {
					out[s] = v
					mask = mask or (1 shl s)
				} else {
					out[s] = 0.0
				}
			}
			if (seq == s1) return mask
		}
	}
}

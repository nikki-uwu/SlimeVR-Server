package dev.slimevr.tracking.processor.ik

fun FloatArray.captured(): CaptureFloats {
	val dst = CaptureFloats(size)
	for (i in indices) dst[i] = this[i]
	return dst
}

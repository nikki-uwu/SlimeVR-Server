package dev.slimevr.math

import io.github.axisangles.ktmath.Quaternion

// Keep ktmath's Hamilton-product operation order and float precision while avoiding
// the boxed quaternion at every return across the optical capture boundary.
private fun writeHamiltonProduct(
	out: FloatArray,
	i: Int,
	aw: Float,
	ax: Float,
	ay: Float,
	az: Float,
	bw: Float,
	bx: Float,
	by: Float,
	bz: Float,
) {
	out[i] = ax * bw + aw * bx - az * by + ay * bz
	out[i + 1] = ay * bw + az * bx + aw * by - ax * bz
	out[i + 2] = az * bw - ay * bx + ax * by + aw * bz
	out[i + 3] = aw * bw - ax * bx - ay * by - az * bz
}

internal fun leftMultiplyXyzw(out: FloatArray, i: Int, w: Float, x: Float, y: Float, z: Float) {
	writeHamiltonProduct(out, i, w, x, y, z, out[i + 3], out[i], out[i + 1], out[i + 2])
}

internal fun rightMultiplyXyzw(out: FloatArray, i: Int, q: Quaternion) {
	writeHamiltonProduct(out, i, out[i + 3], out[i], out[i + 1], out[i + 2], q.w, q.x, q.y, q.z)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Shared slot indices, Rz polarity group helpers, tracker predicates, and tuning constants for the Pure-Kotlin IK & Auto-Heading stack. */
object IkDefaults {
	/** Assignment is stable during RF loss. Only a genuinely single pelvis tracker occupies slot zero alone. */
	internal fun sensor(s: HumanSkeleton, slot: Int): Tracker? = when (slot) {
		0 -> s.hipTracker ?: s.waistTracker
		1 -> if (s.hipTracker == null) null else s.waistTracker
		2 -> s.chestTracker ?: s.upperChestTracker
		3 -> s.leftUpperLegTracker
		4 -> s.rightUpperLegTracker
		5 -> s.leftLowerLegTracker
		6 -> s.rightLowerLegTracker
		7 -> s.leftUpperArmTracker
		8 -> s.rightUpperArmTracker
		else -> null
	}

	const val IMU_HIP = 0
	const val IMU_WAIST = 1
	const val IMU_CHEST = 2
	const val IMU_L_THIGH = 3
	const val IMU_R_THIGH = 4
	const val IMU_L_SHIN = 5
	const val IMU_R_SHIN = 6
	const val IMU_L_UA = 7
	const val IMU_R_UA = 8
	const val NUM_IMUS = 9

	const val NUM_EDGES = 8
	const val EDGE_HIP_CHEST_DIRECT = 8 // 9th shortcut edge active when WAIST tracker is absent
	const val TOTAL_EDGE_SLOTS = 9
	const val SPINE_OUT_DIM = 12

	const val DEG_TO_RAD = PI / 180.0
	const val RAD_TO_DEG = 180.0 / PI

	const val MAX_PACKET_AGE_MS = 50.0
	const val MIN_EDGE_INFO = 180.0
	const val UPRIGHT_FRAC_MIN = 0.45
	const val MAX_SLEW_DEG_PER_S = 0.5
	const val POST_SIT_BURST_SLEW_DEG_PER_S = 1.5
	const val POST_SIT_RESCUE_WINDOW_S = 60.0
	const val POST_SIT_BURST_WINDOW_S = 45.0
	const val POST_SIT_MIN_INFO = 450.0
	const val POST_SIT_MIN_DRIFT_DEG = 15.0
	const val SUSTAINED_NON_UPRIGHT_MIN_S = 30.0
	const val MHE_GAIN = 0.12

	const val SPINE_MODE_ANALYTICAL = "ANALYTICAL"

	/**
	 * Proper octahedral rotation group O_24 (24 signed 3x3 axis permutations, det = +1).
	 * Indices 0..3 are R_z(0), R_z(+90), R_z(180), R_z(270) so op = 0 is identity I
	 * and op = 2 is R_z(180) = diag(-1, -1, +1).
	 * For op in 0..23 and output row p in 0..2:
	 *   (M_op * v)[p] = O24_SIGN[op * 3 + p] * v[O24_PERM[op * 3 + p]]
	 */
	const val O24_COUNT = 24
	const val O24_IDENTITY = 0
	const val O24_RZ_90 = 1
	const val O24_RZ_180 = 2
	const val O24_RZ_270 = 3

	/** Quarter turns around PCB Z (aliases for indices 0..3 of O_24). */
	const val RZ_IDENTITY = O24_IDENTITY
	const val RZ_90 = O24_RZ_90
	const val RZ_180 = O24_RZ_180
	const val RZ_270 = O24_RZ_270
	const val RZ_OP_COUNT = 4

	@JvmField
	val O24_PERM: IntArray = intArrayOf(
		// 0..3: R_z(0, +90, 180, 270)
		0, 1, 2,
		1, 0, 2,
		0, 1, 2,
		1, 0, 2,
		// 4..5: remaining even (0,1,2)
		0, 1, 2,
		0, 1, 2,
		// 6..9: even (1,2,0)
		1, 2, 0,
		1, 2, 0,
		1, 2, 0,
		1, 2, 0,
		// 10..13: even (2,0,1)
		2, 0, 1,
		2, 0, 1,
		2, 0, 1,
		2, 0, 1,
		// 14..15: remaining odd (1,0,2)
		1, 0, 2,
		1, 0, 2,
		// 16..19: odd (0,2,1)
		0, 2, 1,
		0, 2, 1,
		0, 2, 1,
		0, 2, 1,
		// 20..23: odd (2,1,0)
		2, 1, 0,
		2, 1, 0,
		2, 1, 0,
		2, 1, 0,
	)

	@JvmField
	val O24_SIGN: IntArray = intArrayOf(
		// 0..3: R_z(0, +90, 180, 270)
		1, 1, 1,
		-1, 1, 1,
		-1, -1, 1,
		1, -1, 1,
		// 4..5: Rx(180), Ry(180)
		1, -1, -1,
		-1, 1, -1,
		// 6..9: even (1,2,0), product of signs = +1
		1, 1, 1,
		1, -1, -1,
		-1, 1, -1,
		-1, -1, 1,
		// 10..13: even (2,0,1), product of signs = +1
		1, 1, 1,
		1, -1, -1,
		-1, 1, -1,
		-1, -1, 1,
		// 14..15: odd (1,0,2), product of signs = -1
		1, 1, -1,
		-1, -1, -1,
		// 16..19: odd (0,2,1), product of signs = -1
		1, -1, 1,
		1, 1, -1,
		-1, 1, 1,
		-1, -1, -1,
		// 20..23: odd (2,1,0), product of signs = -1
		1, 1, -1,
		-1, 1, 1,
		1, -1, 1,
		-1, -1, -1,
	)

	@JvmField
	val O24_LABELS: Array<String> = arrayOf(
		"I",
		"Rz(+90)",
		"Rz(180)",
		"Rz(270)",
		"Rx(180)",
		"Ry(180)",
		"O24(+y,+z,+x)",
		"O24(+y,-z,-x)",
		"O24(-y,+z,-x)",
		"O24(-y,-z,+x)",
		"O24(+z,+x,+y)",
		"O24(+z,-x,-y)",
		"O24(-z,+x,-y)",
		"O24(-z,-x,+y)",
		"O24(+y,+x,-z)",
		"O24(-y,-x,-z)",
		"Rx(+90)",
		"Rx(270)",
		"O24(-x,+z,+y)",
		"O24(-x,-z,-y)",
		"Ry(+90)",
		"Ry(270)",
		"O24(+z,-y,+x)",
		"O24(-z,-y,-x)",
	)

	@JvmField
	val IKMATH_O24_TO_IKDEFAULTS_O24: IntArray = intArrayOf(
		0, 4, 5, 2, 19, 18, 16, 17, 15, 1, 3, 14, 9, 8, 7, 6, 13, 12, 11, 10, 23, 21, 22, 20,
	)

	@JvmStatic
	fun ikMathO24ToIkDefaultsO24(idx: Int): Int = if (idx in 0 until O24_COUNT) IKMATH_O24_TO_IKDEFAULTS_O24[idx] else O24_IDENTITY

	@JvmField
	val IKDEFAULTS_O24_TO_IKMATH_O24: IntArray = intArrayOf(
		0, 9, 3, 10, 1, 2, 15, 14, 13, 12, 19, 18, 17, 16, 11, 8, 6, 7, 5, 4, 23, 21, 22, 20,
	)

	@JvmStatic
	fun ikDefaultsO24ToIkMathO24(idx: Int): Int = if (idx in 0 until O24_COUNT) IKDEFAULTS_O24_TO_IKMATH_O24[idx] else O24_IDENTITY

	@JvmStatic
	fun o24Label(op: Int): String = if (op in 0 until O24_COUNT) O24_LABELS[op] else "I"

	@JvmStatic
	fun applyO24ToVec3(op: Int, v: Vector3): Vector3 {
		if (op <= 0 || op >= O24_COUNT) return v
		val base = op * 3
		val vx = v.x
		val vy = v.y
		val vz = v.z
		val c0 = when (O24_PERM[base]) {
			0 -> vx
			1 -> vy
			else -> vz
		} *
			O24_SIGN[base]
		val c1 = when (O24_PERM[base + 1]) {
			0 -> vx
			1 -> vy
			else -> vz
		} *
			O24_SIGN[base + 1]
		val c2 = when (O24_PERM[base + 2]) {
			0 -> vx
			1 -> vy
			else -> vz
		} *
			O24_SIGN[base + 2]
		return Vector3(c0, c1, c2)
	}

	@JvmStatic
	fun applyO24(op: Int, v: Vector3): Vector3 = applyO24ToVec3(op, v)

	@JvmStatic
	@JvmOverloads
	fun applyO24Into(
		op: Int,
		ax: Double,
		ay: Double,
		az: Double,
		out: DoubleArray,
		off: Int = 0,
	) {
		if (op <= 0 || op >= O24_COUNT) {
			out[off] = ax
			out[off + 1] = ay
			out[off + 2] = az
			return
		}
		val base = op * 3
		out[off] = when (O24_PERM[base]) {
			0 -> ax
			1 -> ay
			else -> az
		} *
			O24_SIGN[base]
		out[off + 1] = when (O24_PERM[base + 1]) {
			0 -> ax
			1 -> ay
			else -> az
		} *
			O24_SIGN[base + 1]
		out[off + 2] = when (O24_PERM[base + 2]) {
			0 -> ax
			1 -> ay
			else -> az
		} *
			O24_SIGN[base + 2]
	}

	@JvmStatic
	fun rzLabel(op: Int) = when (op) {
		RZ_90 -> "Rz90"
		RZ_180 -> "Rz180"
		RZ_270 -> "Rz270"
		else -> "I"
	}

	fun applyRz(op: Int, v: Vector3): Vector3 = when (op) {
		RZ_90 -> Vector3(-v.y, v.x, v.z)
		RZ_180 -> Vector3(-v.x, -v.y, v.z)
		RZ_270 -> Vector3(v.y, -v.x, v.z)
		else -> v
	}

	@JvmStatic
	fun applyRzInto(op: Int, x: Double, y: Double, z: Double, out: DoubleArray, off: Int) {
		out[off] = when (op) {
			RZ_90 -> -y
			RZ_180 -> -x
			RZ_270 -> y
			else -> x
		}
		out[off + 1] = when (op) {
			RZ_90 -> x
			RZ_180 -> -y
			RZ_270 -> -x
			else -> y
		}
		out[off + 2] = z
	}

	/** True iff [t] is non-null and actively sending live tracking data (`OK` or `BUSY`). */
	@JvmStatic
	fun isTrackerLive(t: Tracker?): Boolean = t != null && t.status.sendData

	/** Returns [t] when actively sending live tracking data (`OK` or `BUSY`), else `null`. */
	inline fun liveTracker(t: Tracker?): Tracker? = if (t != null && t.status.sendData) t else null

	/**
	 * True when edge [e] (`0..8`) is active for the given tracker topology.
	 * When [includeLoopChord] is `true`, `EDGE_HIP_CHEST_DIRECT` (`E8`) stays active alongside `E0/E1`
	 * in `7T`/`9T` topologies; when `false`, `E8` is active only when `!hasWaist` (`6T`).
	 */
	@JvmStatic
	@JvmOverloads
	fun isEdgeActiveForTopology(
		e: Int,
		hasWaist: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		includeLoopChord: Boolean = true,
	): Boolean = when (e) {
		0, 1 -> hasWaist
		2, 3, 4, 5 -> true
		6 -> hasLeftArm
		7 -> hasRightArm
		EDGE_HIP_CHEST_DIRECT -> includeLoopChord || !hasWaist
		else -> false
	}

	/** Zero-allocation in-place 3-vector norm clamp `||v[off..+2]|| <= maxNorm`. */
	@JvmStatic
	fun clampVec3Norm(v: DoubleArray, off: Int, maxNorm: Double) {
		val n = sqrt(v[off] * v[off] + v[off + 1] * v[off + 1] + v[off + 2] * v[off + 2])
		if (n > maxNorm && n > 1e-12) {
			val s = maxNorm / n
			v[off] *= s
			v[off + 1] *= s
			v[off + 2] *= s
		}
	}

	/**
	 * Enforces anatomical axial bounds and spherical norm ceiling [maxLeverM] on a 6-element
	 * `[u_p(0..2), u_c(3..5)]` edge lever-arm vector in place.
	 */
	@JvmStatic
	@JvmOverloads
	fun clampEdgeAnatomical(
		e: Int,
		u6: DoubleArray,
		boneHipLen: Double,
		boneLCh: Double,
		boneUpperLegLen: Double,
		boneLowerLegLen: Double,
		boneUpperArmLen: Double,
		maxLeverM: Double = 0.35,
		anatAxialFrac: Double = 0.15,
	) {
		when (e) {
			0 -> {
				u6[1] = u6[1].coerceIn(-0.02, boneHipLen)
				u6[4] = min(u6[4], 0.02)
			}

			1, EDGE_HIP_CHEST_DIRECT -> {
				u6[1] = max(u6[1], -0.02)
				u6[4] = min(u6[4], -anatAxialFrac * boneLCh)
			}

			2, 3 -> {
				u6[4] = max(u6[4], anatAxialFrac * boneUpperLegLen)
			}

			4, 5 -> {
				u6[1] = min(u6[1], -anatAxialFrac * boneUpperLegLen)
				u6[4] = max(u6[4], anatAxialFrac * boneLowerLegLen)
			}

			6, 7 -> {
				u6[4] = max(u6[4], anatAxialFrac * boneUpperArmLen)
			}
		}
		clampVec3Norm(u6, 0, maxLeverM)
		clampVec3Norm(u6, 3, maxLeverM)
	}

	/**
	 * True for external 6-DoF optical/computed body trackers (SteamVR Vive/Tundra, VRC/OSC 6-DoF,
	 * VMC 6-DoF). False for physical SlimeVR IMUs and headless JUnit/replay mock IMUs.
	 */
	@JvmStatic
	fun isExternal6DofOptical(t: Tracker?): Boolean = t != null && t.isExternal6DofOpticalFlag

	/**
	 * True for physical body rotation IMUs (excluding internal, HMD, computed, positional,
	 * flex gloves, and non-IMU external devices). Permits `device == null` so headless JUnit
	 * and replay mock body IMUs (which omit `imuType`) remain cleanly admitted.
	 */
	@JvmStatic
	fun isPhysicalBodyImuBase(t: Tracker?): Boolean = t != null && t.isPhysicalBodyImuBaseFlag

	/** Physical body rotation IMU that also provides linear acceleration. */
	@JvmStatic
	fun isPhysicalImuWithAccel(t: Tracker?): Boolean = t != null && t.isPhysicalImuWithAccelFlag

	/** Rate-adaptive soft packet-age threshold (ms): 20 ms at >= 150 Hz/mock, 44 ms at 50 Hz, cap 55 ms. */
	@JvmStatic
	fun softPacketAgeMs(tracker: Tracker?): Double = tracker?.softPacketAgeMs() ?: 20.0

	/** Rate-adaptive hard packet-age threshold (ms): 50 ms at >= 100 Hz/mock, 80 ms at 50 Hz, cap 120 ms. */
	@JvmStatic
	fun hardPacketAgeMs(tracker: Tracker?): Double = tracker?.hardPacketAgeMs() ?: 50.0
}

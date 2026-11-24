package dev.slimevr.tracking.processor.ik

import kotlin.math.PI

/** Shared slot indices and tuning constants for the Pure-Kotlin IK & Auto-Heading stack. */
object IkDefaults {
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
}

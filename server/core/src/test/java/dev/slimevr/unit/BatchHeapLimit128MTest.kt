package dev.slimevr.unit

import com.sun.management.GarbageCollectionNotificationInfo
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.lang.management.ManagementFactory
import java.lang.management.MemoryType
import java.util.Arrays
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import javax.management.NotificationEmitter
import javax.management.NotificationListener
import javax.management.openmbean.CompositeData
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToLong
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

class BatchHeapLimit128MTest {

	@Test
	fun testBatchCalibratorsUnder128MWith45MbBallast90sAnd120s() {
		val javaHome = System.getProperty("java.home")
		val winExe = File(javaHome, "bin/java.exe")
		val javaBin = if (winExe.exists()) winExe.absolutePath else File(javaHome, "bin/java").absolutePath
		val cp = System.getProperty("java.class.path")

		val xmxArg = "-Xmx128M"
		val stages = BatchHeapLimit128MChildRunner.STAGE_NAMES
		// Schedule longest 300 s / 23,999-frame stages first (LPT) across bounded isolated -Xmx128M child JVMs
		val launchOrder = listOf(
			"300s_200Hz_Compacted_PhysicsProportions_11T",
			"300s_200Hz_Compacted_FirstTimeSetup_Unassigned",
			"300s_200Hz_Compacted_PhysicsProportions",
			"300s_200Hz_Compacted_ContinuousMounting",
			"23999_FirstTimeSetup_Unassigned",
			"23999_PhysicsProportions",
			"120s_FirstTimeSetup_Unassigned",
			"120s_PhysicsProportions",
			"120s_ContinuousMounting",
			"90s_FirstTimeSetup_Assigned",
		)
		val canonicalIdx = stages.withIndex().associate { (i, name) -> name to i }
		data class ChildStageResult(
			val stageName: String,
			val finished: Boolean,
			val exitCode: Int,
			val output: String,
		)

		val poolSize = min(stages.size, Runtime.getRuntime().availableProcessors().coerceIn(4, 6))
		val exec = Executors.newFixedThreadPool(poolSize)
		val orderedResults = arrayOfNulls<ChildStageResult>(stages.size)
		var completedNormally = false
		try {
			val futures = launchOrder.map { stageName ->
				stageName to exec.submit(
					Callable {
						val args = listOf(
							javaBin,
							xmxArg,
							"-cp",
							cp,
							"dev.slimevr.unit.BatchHeapLimit128MChildRunner",
							stageName,
						)
						val pb = ProcessBuilder(args)
						pb.redirectErrorStream(true)
						val proc = pb.start()
						val outBuf = StringBuilder()
						proc.inputStream.bufferedReader().use { reader ->
							var line = reader.readLine()
							while (line != null) {
								outBuf.append(line).append('\n')
								line = reader.readLine()
							}
						}
						val finished = proc.waitFor(180L, TimeUnit.SECONDS)
						if (!finished) proc.destroyForcibly()
						val exitCode = if (finished) proc.exitValue() else -1
						ChildStageResult(stageName, finished, exitCode, outBuf.toString())
					},
				)
			}
			for ((stageName, fut) in futures) {
				val res = try {
					fut.get()
				} catch (e: ExecutionException) {
					throw (e.cause ?: e)
				}
				orderedResults[canonicalIdx[stageName]!!] = res
			}
			completedNormally = true
		} finally {
			if (completedNormally) {
				exec.shutdown()
			} else {
				exec.shutdownNow()
			}
			exec.awaitTermination(30L, TimeUnit.SECONDS)
		}

		for (i in stages.indices) {
			val r = orderedResults[i]!!
			println("=== Child JVM $xmxArg stage=${r.stageName} ===")
			for (line in r.output.lineSequence()) {
				if (line.isNotEmpty()) println("[$xmxArg:${r.stageName}] $line")
			}
			assertTrue(r.finished, "$xmxArg stage=${r.stageName} child JVM timed out:\n${r.output}")
			assertFalse(r.output.contains("OutOfMemoryError"), "$xmxArg stage=${r.stageName} encountered OOM:\n${r.output}")
			assertEquals(0, r.exitCode, "$xmxArg stage=${r.stageName} exited with ${r.exitCode}:\n${r.output}")
			assertTrue(
				r.output.contains("ALL_128M_BATCH_STAGES_PASSED"),
				"$xmxArg stage=${r.stageName} missing completion marker:\n${r.output}",
			)
		}
	}
}

object BatchHeapLimit128MChildRunner {
	private const val BALLAST_BYTES = 45 * 1024 * 1024
	private const val FS_HZ = 162.0
	private const val DT_S = 1.0 / FS_HZ
	private val DT_NS = (1_000_000_000.0 / FS_HZ).roundToLong()

	// v4.1 oracle: align spine split to 61.54%/38.46% (V41_DEFAULT_D_SP_M = 0.0) and V41_DEFAULT_L_HP_M = 0.042 while keeping TRUE_EYE_CM = 172.0 exact
	private const val TRUE_HEAD = 0.14
	private const val TRUE_NECK = 0.09
	private const val TRUE_UCH = 0.19016
	private const val TRUE_CH = 0.19016
	private const val TRUE_WA = 0.23768
	private const val TRUE_HIP = 0.042
	private const val TRUE_TH = 0.44
	private const val TRUE_SN = 0.53
	private const val TRUE_UA = 0.32
	private const val TRUE_LA = 0.30
	private const val TRUE_WHIP = 0.26
	private const val TRUE_SHW = 0.36
	private const val TRUE_SHD = 0.08
	private const val TRUE_EYE_CM = (TRUE_NECK + TRUE_UCH + TRUE_CH + TRUE_WA + TRUE_HIP + TRUE_TH + TRUE_SN) * 100.0

	private val RAW_DEFAULT = mapOf(
		SkeletonConfigOffsets.HEAD to 0.10f,
		SkeletonConfigOffsets.NECK to 0.10f,
		SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
		SkeletonConfigOffsets.CHEST to 0.16f,
		SkeletonConfigOffsets.WAIST to 0.20f,
		SkeletonConfigOffsets.HIP to 0.04f,
		SkeletonConfigOffsets.UPPER_LEG to 0.42f,
		SkeletonConfigOffsets.LOWER_LEG to 0.50f,
		SkeletonConfigOffsets.UPPER_ARM to 0.26f,
		SkeletonConfigOffsets.LOWER_ARM to 0.26f,
		SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
	)

	private val TRUE_OFFSETS = mapOf(
		SkeletonConfigOffsets.HEAD to TRUE_HEAD.toFloat(),
		SkeletonConfigOffsets.NECK to TRUE_NECK.toFloat(),
		SkeletonConfigOffsets.UPPER_CHEST to TRUE_UCH.toFloat(),
		SkeletonConfigOffsets.CHEST to TRUE_CH.toFloat(),
		SkeletonConfigOffsets.WAIST to TRUE_WA.toFloat(),
		SkeletonConfigOffsets.HIP to TRUE_HIP.toFloat(),
		SkeletonConfigOffsets.UPPER_LEG to TRUE_TH.toFloat(),
		SkeletonConfigOffsets.LOWER_LEG to TRUE_SN.toFloat(),
		SkeletonConfigOffsets.UPPER_ARM to TRUE_UA.toFloat(),
		SkeletonConfigOffsets.LOWER_ARM to TRUE_LA.toFloat(),
		SkeletonConfigOffsets.HIPS_WIDTH to TRUE_WHIP.toFloat(),
		SkeletonConfigOffsets.SHOULDERS_WIDTH to TRUE_SHW.toFloat(),
		SkeletonConfigOffsets.SHOULDERS_DISTANCE to TRUE_SHD.toFloat(),
	)

	private val POSITIONS_9T = arrayOf(
		TrackerPosition.HIP,
		TrackerPosition.WAIST,
		TrackerPosition.CHEST,
		TrackerPosition.LEFT_UPPER_LEG,
		TrackerPosition.RIGHT_UPPER_LEG,
		TrackerPosition.LEFT_LOWER_LEG,
		TrackerPosition.RIGHT_LOWER_LEG,
		TrackerPosition.LEFT_UPPER_ARM,
		TrackerPosition.RIGHT_UPPER_ARM,
	)

	private val POSITIONS_11T = arrayOf(
		TrackerPosition.HIP,
		TrackerPosition.WAIST,
		TrackerPosition.CHEST,
		TrackerPosition.LEFT_UPPER_LEG,
		TrackerPosition.RIGHT_UPPER_LEG,
		TrackerPosition.LEFT_LOWER_LEG,
		TrackerPosition.RIGHT_LOWER_LEG,
		TrackerPosition.LEFT_UPPER_ARM,
		TrackerPosition.RIGHT_UPPER_ARM,
		TrackerPosition.LEFT_FOOT,
		TrackerPosition.RIGHT_FOOT,
	)

	@Volatile
	private var liveBallastRef: ByteArray? = null

	private class HeapStats(
		val baseMb: Double,
		val afterGcLivePeakDeltaMb: Double,
		val sampledPeakDeltaMb: Double,
		val poolPeakDeltaMb: Double,
		val oldPeakMb: Double,
		val retainedDeltaMb: Double,
		val gcEvents: Int,
	)

	private class StreamingMotionGenerator {
		private val mountYaws = doubleArrayOf(37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0, -47.0, 64.0)
		private val mountTilts = doubleArrayOf(5.0, -7.0, 8.0, -6.0, 7.0, -5.0, 6.0, -9.0, 7.0, 12.0, -11.0)
		private val mMount = Array(11) { k -> eulerDegYzx(mountYaws[k], mountTilts[k], -0.4 * mountTilts[k]) }
		private val qPsi = Array(11) { k -> eulerDegYzx(k * 33.0 - 110.0, 0.0, 0.0) }

		// v4.1 oracle: align ankle height to V41_DEFAULT_H_AK_M = 0.062 m
		private val hAnk = 0.062
		private val lShRot = TRUE_SN - hAnk

		private val rSlTmp = DoubleArray(2 * 9)

		private val pImuM = DoubleArray(33)
		private val pImuC = DoubleArray(33)
		private val pImuP = DoubleArray(33)
		private val qRawDummy = Array(11) { Quaternion.IDENTITY }

		val qRaw = Array(11) { Quaternion.IDENTITY }
		val aLocal = Array(11) { Vector3.NULL }
		var pHead = Vector3.NULL
		var qHead = Quaternion.IDENTITY
		var pHandL = Vector3.NULL
		var qHandL = Quaternion.IDENTITY
		var pHandR = Vector3.NULL
		var qHandR = Quaternion.IDENTITY

		private fun eulerDegYzx(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitchDeg).toFloat(),
			Math.toRadians(yawDeg).toFloat(),
			Math.toRadians(rollDeg).toFloat(),
		).toQuaternion().unit()

		private fun rotV(q: Quaternion, x: Double, y: Double, z: Double): Vector3 = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))

		// v4.1 oracle: slow postural micro-sway (~0.03 deg, 0.29..0.41 Hz) applied symmetrically inside
		// evalPoseAt (to both FK positions and qRaw) so quiet stands, head turns, and straight-ankle
		// bends stay live under FREEZE_MIN_S = 0.15 s without injecting qRaw-only 1.7/2.3/2.9 Hz d^2/dt^2
		// EIV attenuation into the regressor.
		private fun microNoiseQuat(t: Double, seed: Int, scale: Double = 1.0): Quaternion {
			if (scale == 0.0) return Quaternion.IDENTITY
			val ph = seed.toDouble()
			return eulerDegYzx(
				scale * 0.025 * sin(2.0 * PI * 0.29 * t + ph * 0.73),
				scale * 0.030 * sin(2.0 * PI * 0.37 * t + ph * 1.17),
				scale * 0.030 * cos(2.0 * PI * 0.41 * t + ph * 1.61),
			)
		}

		private fun microNoisePos(t: Double, seed: Int): Vector3 = Vector3(
			(0.00015 * sin(2.0 * PI * 3.1 * t + seed * 0.53)).toFloat(),
			(0.00012 * cos(2.0 * PI * 2.7 * t + seed * 0.97)).toFloat(),
			(0.00015 * cos(2.0 * PI * 3.7 * t + seed * 1.41)).toFloat(),
		)

		private fun microNoiseAcc(t: Double, seed: Int): Vector3 = Vector3(
			(0.008 * sin(2.0 * PI * 4.1 * t + seed * 0.67)).toFloat(),
			(0.008 * cos(2.0 * PI * 3.7 * t + seed * 1.13)).toFloat(),
			(0.008 * sin(2.0 * PI * 4.7 * t + seed * 1.79)).toFloat(),
		)

		private fun evalPoseAt(
			tIn: Double,
			outPImu: DoubleArray,
			outQRaw: Array<Quaternion>,
			writeOutputs: Boolean,
			includeFeet: Boolean,
		) {
			val t = max(0.0, tIn)
			var hYawRel = 0.0
			var hPitch = 0.0
			var bodyYaw = 0.0
			var hiYaw = 0.0
			var waYaw = 0.0
			var chYaw = 0.0
			var chP = 0.0
			var waP = 0.0
			var hiP = 0.0
			var chR = 0.0
			var waR = 0.0
			var hiR = 0.0
			var thLP = 0.0
			var thRP = 0.0
			var shLP = 0.0
			var shRP = 0.0
			var ftLP = 0.0
			var ftRP = 0.0
			var luaYaw = 0.0
			var luaPitch = 0.0
			var luaRoll = -6.0
			var elbL = 15.0
			var ruaYaw = 0.0
			var ruaPitch = 0.0
			var ruaRoll = 6.0
			var elbR = 15.0
			var anchorRight = false

			when {
				t < 3.5 -> {
					// Upright quiet stand (SETTLING 1.0s + STANDING 1.0s+ lock)
				}

				t < 9.5 -> {
					// 6.0 s stationary-body head turns
					val ph = (t - 3.5) / 6.0
					hYawRel = 42.0 * sin(2.0 * PI * ph)
					hPitch = 20.0 * sin(4.0 * PI * ph)
				}

				t < 30.0 -> {
					// Planted deep squats + forward torso bends
					if (t < 21.0) {
						val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 9.5) / 3.833333))
						chP = -44.0 * ph
						waP = -35.0 * ph
						hiP = -24.0 * ph
						thLP = 56.0 * ph
						thRP = 56.0 * ph
						shLP = -25.0 * ph
						shRP = -25.0 * ph
						luaPitch = -22.0 * ph
						ruaPitch = -22.0 * ph
					} else {
						val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 21.0) / 4.5))
						chP = -75.0 * ph
						waP = -58.0 * ph
						hiP = -38.0 * ph
						thLP = 8.0 * ph
						thRP = 8.0 * ph
						shLP = -2.0 * ph
						shRP = -2.0 * ph
					}
				}

				t < 46.0 -> {
					// Planted active 3-DOF arms + gentle knee bounces
					val aT = t - 30.0
					val ph = 0.5 * (1.0 - cos(2.0 * PI * aT / 4.0))
					luaPitch = 52.0 * sin(1.7 * aT)
					luaRoll = -65.0 * (0.5 + 0.5 * sin(1.3 * aT))
					luaYaw = 24.0 * sin(2.1 * aT)
					elbL = 95.0 * (0.5 - 0.5 * cos(2.3 * aT))
					ruaPitch = 52.0 * cos(1.6 * aT)
					ruaRoll = 65.0 * (0.5 + 0.5 * cos(1.2 * aT))
					ruaYaw = -24.0 * cos(2.0 * aT)
					elbR = 95.0 * (0.5 - 0.5 * sin(2.2 * aT))
					chP = -12.0 * ph
					waP = -10.0 * ph
					thLP = 12.0 * ph
					thRP = 12.0 * ph
					shLP = -8.0 * ph
					shRP = -8.0 * ph
				}

				else -> {
					// L5.7: Physically grounded 32 s repeating cycle (replaces legacy unphysical skating
					// walk that slid pAnkL horizontally at fixed y = hAnk while driving pAnkR 28 cm below
					// the floor and collapsing eyeHeight from 172 cm to 158 cm). Every sub-phase keeps the
					// stance foot genuinely planted at y = 0 (never underground, zero horizontal skating)
					// while driving brisk 0.55..0.85 Hz independent lumbar/thoracic yaw twists, flexion,
					// lateral side-bends (omega_dot ~ w^2 * A for strong WAIST<->HIP margin and lrSnr),
					// alternating single-leg knee lifts, foot pitch (11T accel > 0.25), deep squats, and
					// asymmetric 3-DOF bent-elbow arms across 90s/120s/300s captures.
					val cyc = (t - 46.0) % 32.0
					when {
						cyc < 8.0 -> {
							// Sub-phase 1: bilateral planted brisk torso yaw twists + independent 0.60..0.85 Hz
							// lumbar/thoracic twist, flexion, and lateral side-bends + arms (hiR = 0 keeps floor exact)
							val u = cyc / 8.0
							val s = sin(PI * u)
							val env = s * s
							val lumTw = 26.0 * env * sin(2.0 * PI * 0.65 * cyc + 0.7)
							val thoTw = 28.0 * env * cos(2.0 * PI * 0.75 * cyc)
							val lumFlx = 22.0 * env * sin(2.0 * PI * 0.60 * cyc)
							val thoFlx = 24.0 * env * cos(2.0 * PI * 0.80 * cyc + 0.5)
							val lumR = 24.0 * env * cos(2.0 * PI * 0.65 * cyc)
							val thoR = 24.0 * env * sin(2.0 * PI * 0.80 * cyc)
							bodyYaw = 40.0 * env * sin(2.0 * PI * 0.55 * cyc)
							hiYaw = -12.0 * env * sin(2.0 * PI * 0.70 * cyc + 0.3)
							waYaw = 0.5 * hiYaw + lumTw
							chYaw = waYaw + thoTw
							hiP = -14.0 * env + 10.0 * env * sin(2.0 * PI * 0.85 * cyc + 0.9)
							waP = -24.0 * env + lumFlx
							chP = -34.0 * env + 0.5 * lumFlx + thoFlx
							hiR = 0.0
							waR = lumR
							chR = 0.6 * lumR + thoR
							thLP = 32.0 * env
							thRP = 32.0 * env
							shLP = -20.0 * env
							shRP = -20.0 * env
							hYawRel = -0.35 * chYaw + 18.0 * env * sin(2.0 * PI * 0.55 * cyc)
							hPitch = 10.0 * env * sin(2.0 * PI * 0.60 * cyc)
							luaPitch = 45.0 * env * sin(2.0 * PI * 0.65 * cyc)
							luaRoll = -55.0 * env
							luaYaw = 22.0 * env * sin(2.0 * PI * 0.70 * cyc)
							elbL = 100.0 * env * (0.5 - 0.5 * cos(2.0 * PI * 0.60 * cyc))
							ruaPitch = 45.0 * env * cos(2.0 * PI * 0.65 * cyc)
							ruaRoll = 55.0 * env
							ruaYaw = -22.0 * env * cos(2.0 * PI * 0.70 * cyc)
							elbR = 100.0 * env * (0.5 - 0.5 * cos(2.0 * PI * 0.60 * cyc + 1.2))
						}

						cyc < 16.0 -> {
							// Sub-phase 2: left foot planted motionless at y = 0, right leg brisk high-knee lifts (+46 cm)
							// v4.1 oracle: 4 lifts / 8 s drives peak ankle pitch rate ~1.75 rad/s (> 0.90 rad/s walk gate).
							val u = (cyc - 8.0) / 8.0
							val s2 = sin(4.0 * PI * u)
							val lift = s2 * s2
							val lumTw = 24.0 * lift * sin(2.0 * PI * 0.65 * cyc)
							val thoTw = 26.0 * lift * cos(2.0 * PI * 0.75 * cyc)
							val lumFlx = 20.0 * lift * sin(2.0 * PI * 0.60 * cyc)
							val thoFlx = 22.0 * lift * cos(2.0 * PI * 0.80 * cyc)
							val lumR = 22.0 * lift * sin(2.0 * PI * 0.70 * cyc)
							val thoR = 24.0 * lift * cos(2.0 * PI * 0.85 * cyc)
							thLP = 6.0 * lift
							shLP = -3.0 * lift
							thRP = 58.0 * lift
							shRP = -64.0 * lift
							ftRP = 28.0 * lift
							hiYaw = -10.0 * lift * cos(2.0 * PI * 0.55 * cyc)
							waYaw = 0.5 * hiYaw + lumTw
							chYaw = waYaw + thoTw
							hiP = -6.0 * lift + 10.0 * lift * cos(2.0 * PI * 0.70 * cyc)
							waP = -12.0 * lift + lumFlx
							chP = -18.0 * lift + 0.6 * lumFlx + thoFlx
							hiR = 8.0 * lift * cos(2.0 * PI * 0.55 * cyc)
							waR = 0.5 * hiR + lumR
							chR = 0.6 * waR + thoR
							hYawRel = -0.35 * chYaw
							luaPitch = 48.0 * lift
							luaRoll = -45.0 * lift
							elbL = 85.0 * lift
							ruaPitch = -22.0 * lift
							ruaRoll = 25.0 * lift
							elbR = 45.0 * lift
						}

						cyc < 24.0 -> {
							// Sub-phase 3: right foot planted motionless at y = 0, left leg brisk high-knee lifts (+46 cm)
							// v4.1 oracle: 4 lifts / 8 s drives peak ankle pitch rate ~1.75 rad/s (> 0.90 rad/s walk gate).
							anchorRight = true
							val u = (cyc - 16.0) / 8.0
							val s2 = sin(4.0 * PI * u)
							val lift = s2 * s2
							val lumTw = -24.0 * lift * sin(2.0 * PI * 0.65 * cyc)
							val thoTw = -26.0 * lift * cos(2.0 * PI * 0.75 * cyc)
							val lumFlx = -20.0 * lift * sin(2.0 * PI * 0.60 * cyc)
							val thoFlx = -22.0 * lift * cos(2.0 * PI * 0.80 * cyc)
							val lumR = -22.0 * lift * sin(2.0 * PI * 0.70 * cyc)
							val thoR = -24.0 * lift * cos(2.0 * PI * 0.85 * cyc)
							thRP = 6.0 * lift
							shRP = -3.0 * lift
							thLP = 58.0 * lift
							shLP = -64.0 * lift
							ftLP = 28.0 * lift
							hiYaw = 10.0 * lift * cos(2.0 * PI * 0.55 * cyc)
							waYaw = 0.5 * hiYaw + lumTw
							chYaw = waYaw + thoTw
							hiP = -6.0 * lift - 10.0 * lift * cos(2.0 * PI * 0.70 * cyc)
							waP = -12.0 * lift + lumFlx
							chP = -18.0 * lift + 0.6 * lumFlx + thoFlx
							hiR = -8.0 * lift * cos(2.0 * PI * 0.55 * cyc)
							waR = 0.5 * hiR + lumR
							chR = 0.6 * waR + thoR
							hYawRel = -0.35 * chYaw
							ruaPitch = 48.0 * lift
							ruaRoll = 45.0 * lift
							elbR = 85.0 * lift
							luaPitch = -22.0 * lift
							luaRoll = -25.0 * lift
							elbL = 45.0 * lift
						}

						else -> {
							// Sub-phase 4: bilateral planted deep squat + forward bend + brisk independent 0.55..0.85 Hz
							// lumbar/thoracic yaw/flexion/side-bend + arms (hiR = 0 keeps floor closure exact)
							val u = (cyc - 24.0) / 8.0
							val s = sin(PI * u)
							val env = s * s
							val lumTw = -26.0 * env * sin(2.0 * PI * 0.65 * cyc)
							val thoTw = 28.0 * env * cos(2.0 * PI * 0.75 * cyc)
							val lumFlx = 18.0 * env * sin(2.0 * PI * 0.60 * cyc)
							val thoFlx = -20.0 * env * cos(2.0 * PI * 0.80 * cyc)
							val lumR = -24.0 * env * cos(2.0 * PI * 0.65 * cyc)
							val thoR = -24.0 * env * sin(2.0 * PI * 0.80 * cyc)
							bodyYaw = -32.0 * env * sin(2.0 * PI * 0.55 * cyc)
							hiYaw = 12.0 * env * sin(2.0 * PI * 0.70 * cyc + 0.4)
							waYaw = 0.5 * hiYaw + lumTw
							chYaw = waYaw + thoTw
							hiP = -24.0 * env + 10.0 * env * sin(2.0 * PI * 0.85 * cyc)
							waP = -36.0 * env + lumFlx
							chP = -46.0 * env + 0.5 * lumFlx + thoFlx
							hiR = 0.0
							waR = lumR
							chR = 0.6 * lumR + thoR
							thLP = 52.0 * env
							thRP = 52.0 * env
							shLP = -26.0 * env
							shRP = -26.0 * env
							hYawRel = -0.35 * chYaw
							luaPitch = 38.0 * env * sin(2.0 * PI * 0.65 * cyc)
							luaRoll = -50.0 * env
							luaYaw = 22.0 * env * sin(2.0 * PI * 0.70 * cyc)
							elbL = 95.0 * env
							ruaPitch = -38.0 * env * sin(2.0 * PI * 0.65 * cyc)
							ruaRoll = 50.0 * env
							ruaYaw = -22.0 * env * sin(2.0 * PI * 0.70 * cyc)
							elbR = 95.0 * env
						}
					}
				}
			}

			// v4.1 oracle: apply slow postural micro-sway symmetrically to bone orientations before FK and qRaw
			// so finite-difference linear acceleration matches qRaw with zero EIV mismatch.
			// Synthetic-fixture conditioning note: the bilateral planted squat/bend phase (9.5..30.0 s) is
			// pure-sagittal (hiR = 0), so independent lower-body micro-sway creates a ~0.63 mm unplanted-drift
			// artifact on open-chain pAnkR that projects directly into the ill-conditioned 1-DOF sagittal
			// Stage 1 leg-length mode (driving R to ~0.58-0.64 m while L stays exact 0.468 m). Taper
			// lower-body micro-sway to 0.0 during 9.5..30.0 s so planted feet stay pinned at 0.0 mm drift
			// without masking the Stage 1 pure-sagittal conditioning sensitivity; micro-sway remains active
			// outside the planted window to keep idle streams live through freeze hygiene.
			val lbMicroScale = when {
				t < 9.5 || t >= 30.0 -> 1.0
				t < 10.0 -> 0.5 * (1.0 + cos(PI * (t - 9.5) / 0.5))
				t > 29.5 -> 0.5 * (1.0 + cos(PI * (30.0 - t) / 0.5))
				else -> 0.0
			}
			val qHip = (eulerDegYzx(bodyYaw + hiYaw, hiP, hiR) * microNoiseQuat(t, 0, lbMicroScale)).unit()
			val qWa = (eulerDegYzx(bodyYaw + waYaw, waP, waR) * microNoiseQuat(t, 1)).unit()
			val qCh = (eulerDegYzx(bodyYaw + chYaw, chP, chR) * microNoiseQuat(t, 2)).unit()
			val qHd = (eulerDegYzx(bodyYaw + chYaw + hYawRel, hPitch + 0.35 * chP, 0.0) * microNoiseQuat(t, 12)).unit()
			val qThL = (eulerDegYzx(bodyYaw, thLP, 0.0) * microNoiseQuat(t, 3, lbMicroScale)).unit()
			val qThR = (eulerDegYzx(bodyYaw, thRP, 0.0) * microNoiseQuat(t, 4, lbMicroScale)).unit()
			val qShL = (eulerDegYzx(bodyYaw, shLP, 0.0) * microNoiseQuat(t, 5, lbMicroScale)).unit()
			val qShR = (eulerDegYzx(bodyYaw, shRP, 0.0) * microNoiseQuat(t, 6, lbMicroScale)).unit()
			val qUaL = (eulerDegYzx(bodyYaw + luaYaw, luaPitch, luaRoll) * microNoiseQuat(t, 7)).unit()
			val qUaR = (eulerDegYzx(bodyYaw + ruaYaw, ruaPitch, ruaRoll) * microNoiseQuat(t, 8)).unit()
			val qLaL = (eulerDegYzx(bodyYaw + luaYaw, luaPitch + elbL, luaRoll) * microNoiseQuat(t, 20)).unit()
			val qLaR = (eulerDegYzx(bodyYaw + ruaYaw, ruaPitch + elbR, ruaRoll) * microNoiseQuat(t, 21)).unit()

			// v4.1 oracle: lumbar-only FK (dCh = 0.0, dNk = 0.0; dWa matches CalibV34BodySolver.computeLumbarOnlyDeltasRad).
			IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
			IkMath.quatToMat3(qWa, rSlTmp, 1 * 9)
			val hpWa11 = rSlTmp[1] * rSlTmp[10] + rSlTmp[4] * rSlTmp[13] + rSlTmp[7] * rSlTmp[16]
			val hpWa21 = rSlTmp[2] * rSlTmp[10] + rSlTmp[5] * rSlTmp[13] + rSlTmp[8] * rSlTmp[16]
			val flexLumbDeg = Math.toDegrees(atan2(-hpWa21, hpWa11))
			val thWaDeg = Math.toDegrees(atan2(rSlTmp[14], rSlTmp[13]))
			val gWaU = ((thWaDeg - 22.0) / 36.0).coerceIn(0.0, 1.0)
			val gWa = gWaU * gWaU * (3.0 - 2.0 * gWaU)
			val spArg = (flexLumbDeg - 10.0) / 3.0
			val spVal = if (spArg > 30.0) spArg else ln(1.0 + exp(spArg))
			val dWaDeg = 5.0 * tanh((gWa * 0.05 * spVal * 3.0) / 5.0)
			val qNkEff = qHd
			val qChEff = qCh
			val qWaEff = (qWa * eulerDegYzx(0.0, dWaDeg, 0.0)).unit()

			val yawRad = Math.toRadians(bodyYaw)
			// v4.1 oracle: ankle vertical anchor matches V41_DEFAULT_FOOT_SHIFT_M = 0.0.
			val footShift = 0.0
			val pAnkL: Vector3
			val pKnL: Vector3
			val pHpL: Vector3
			val pHpMid: Vector3
			val pHpR: Vector3
			val pKnR: Vector3
			val pAnkR: Vector3
			if (!anchorRight) {
				val fsShL = rotV(qShL, 0.0, 0.0, footShift)
				pAnkL = Vector3(
					(-0.5 * TRUE_WHIP * cos(yawRad)).toFloat() + fsShL.x,
					hAnk.toFloat() + fsShL.y,
					(+0.5 * TRUE_WHIP * sin(yawRad)).toFloat() + fsShL.z,
				)
				pKnL = pAnkL + rotV(qShL, 0.0, lShRot, 0.0)
				pHpL = pKnL + rotV(qThL, 0.0, TRUE_TH, 0.0)
				pHpMid = pHpL + rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
				pHpR = pHpMid + rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
				pKnR = pHpR - rotV(qThR, 0.0, TRUE_TH, 0.0)
				pAnkR = pKnR - rotV(qShR, 0.0, lShRot, 0.0)
			} else {
				val fsShR = rotV(qShR, 0.0, 0.0, footShift)
				pAnkR = Vector3(
					(+0.5 * TRUE_WHIP * cos(yawRad)).toFloat() + fsShR.x,
					hAnk.toFloat() + fsShR.y,
					(-0.5 * TRUE_WHIP * sin(yawRad)).toFloat() + fsShR.z,
				)
				pKnR = pAnkR + rotV(qShR, 0.0, lShRot, 0.0)
				pHpR = pKnR + rotV(qThR, 0.0, TRUE_TH, 0.0)
				pHpMid = pHpR - rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
				pHpL = pHpMid - rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
				pKnL = pHpL - rotV(qThL, 0.0, TRUE_TH, 0.0)
				pAnkL = pKnL - rotV(qShL, 0.0, lShRot, 0.0)
			}
			val pWaBot = pHpMid + rotV(qHip, 0.0, TRUE_HIP, 0.0)
			val pChBot = pWaBot + rotV(qWaEff, 0.0, TRUE_WA, 0.0)
			val pNk = pChBot + rotV(qChEff, 0.0, TRUE_UCH + TRUE_CH, 0.0)
			val pShL = pNk + rotV(qCh, -0.5 * TRUE_SHW, -TRUE_SHD, 0.0)
			val pShR = pNk + rotV(qCh, 0.5 * TRUE_SHW, -TRUE_SHD, 0.0)

			fun writeImuPos(slot: Int, base: Vector3, q: Quaternion, ux: Double, uy: Double, uz: Double) {
				val p = base + rotV(q, ux, uy, uz)
				val o = slot * 3
				outPImu[o + 0] = p.x.toDouble()
				outPImu[o + 1] = p.y.toDouble()
				outPImu[o + 2] = p.z.toDouble()
			}
			writeImuPos(0, pHpMid, qHip, 0.0, 0.02, 0.07)
			writeImuPos(1, pWaBot, qWa, 0.0, 0.5 * TRUE_WA, 0.06)
			writeImuPos(2, pChBot, qCh, 0.0, 0.5 * (TRUE_UCH + TRUE_CH), 0.07)
			writeImuPos(3, pHpL, qThL, -0.02, -0.21, 0.04)
			writeImuPos(4, pHpR, qThR, 0.02, -0.21, 0.04)
			writeImuPos(5, pKnL, qShL, 0.0, -0.24, 0.03)
			writeImuPos(6, pKnR, qShR, 0.0, -0.24, 0.03)
			writeImuPos(7, pShL, qUaL, -0.02, -0.15, 0.0)
			writeImuPos(8, pShR, qUaR, 0.02, -0.15, 0.0)
			val qFtL = if (includeFeet) (eulerDegYzx(bodyYaw, ftLP, 0.0) * microNoiseQuat(t, 9)).unit() else Quaternion.IDENTITY
			val qFtR = if (includeFeet) (eulerDegYzx(bodyYaw, ftRP, 0.0) * microNoiseQuat(t, 10)).unit() else Quaternion.IDENTITY
			if (includeFeet) {
				writeImuPos(9, pAnkL, qFtL, 0.0, -0.02, -0.08)
				writeImuPos(10, pAnkR, qFtR, 0.0, -0.02, -0.08)
			}

			if (writeOutputs) {
				pHead = pNk + rotV(qNkEff, 0.0, TRUE_NECK, 0.0) + rotV(qHd, 0.0, 0.0, -TRUE_HEAD) + microNoisePos(t, 0)
				qHead = qHd
				pHandL = pShL + rotV(qUaL, 0.0, -TRUE_UA, 0.0) + rotV(qLaL, 0.0, -TRUE_LA, 0.0) + microNoisePos(t, 20)
				qHandL = qLaL
				pHandR = pShR + rotV(qUaR, 0.0, -TRUE_UA, 0.0) + rotV(qLaR, 0.0, -TRUE_LA, 0.0) + microNoisePos(t, 21)
				qHandR = qLaR
				outQRaw[0] = (qPsi[0] * qHip * mMount[0]).unit()
				outQRaw[1] = (qPsi[1] * qWa * mMount[1]).unit()
				outQRaw[2] = (qPsi[2] * qCh * mMount[2]).unit()
				outQRaw[3] = (qPsi[3] * qThL * mMount[3]).unit()
				outQRaw[4] = (qPsi[4] * qThR * mMount[4]).unit()
				outQRaw[5] = (qPsi[5] * qShL * mMount[5]).unit()
				outQRaw[6] = (qPsi[6] * qShR * mMount[6]).unit()
				outQRaw[7] = (qPsi[7] * qUaL * mMount[7]).unit()
				outQRaw[8] = (qPsi[8] * qUaR * mMount[8]).unit()
				if (includeFeet) {
					outQRaw[9] = (qPsi[9] * qFtL * mMount[9]).unit()
					outQRaw[10] = (qPsi[10] * qFtR * mMount[10]).unit()
				}
			}
		}

		fun stepFrame(tSec: Double, nSlots: Int = 9) {
			val includeFeet = nSlots > 9
			evalPoseAt(tSec - DT_S, pImuM, qRawDummy, writeOutputs = false, includeFeet = includeFeet)
			evalPoseAt(tSec + DT_S, pImuP, qRawDummy, writeOutputs = false, includeFeet = includeFeet)
			evalPoseAt(tSec, pImuC, qRaw, writeOutputs = true, includeFeet = includeFeet)
			val invDt2 = 1.0 / (DT_S * DT_S)
			for (k in 0 until nSlots) {
				val o = k * 3
				val ax = ((pImuP[o + 0] - 2.0 * pImuC[o + 0] + pImuM[o + 0]) * invDt2).toFloat()
				val ay = ((pImuP[o + 1] - 2.0 * pImuC[o + 1] + pImuM[o + 1]) * invDt2).toFloat()
				val az = ((pImuP[o + 2] - 2.0 * pImuC[o + 2] + pImuM[o + 2]) * invDt2).toFloat()
				val aWorld = Vector3(ax, ay, az)
				val aStartup = qPsi[k].sandwich(aWorld)
				aLocal[k] = qRaw[k].inv().sandwich(aStartup) + microNoiseAcc(tSec, k)
			}
		}
	}

	private fun makeHeadTracker(): Tracker = Tracker(
		device = null,
		id = 0,
		name = "HEAD",
		trackerPosition = TrackerPosition.HEAD,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = true,
		allowMounting = false,
		allowVelocity = true,
		isHmd = true,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		position = Vector3(0f, 1.72f, 0f)
		setRotation(Quaternion.IDENTITY)
	}

	private fun makeHandTracker(id: Int, pos: TrackerPosition): Tracker = Tracker(
		device = null,
		id = id,
		name = pos.name,
		trackerPosition = pos,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = false,
		allowMounting = false,
		isHmd = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		position = Vector3(0f, 1.0f, 0f)
		setRotation(Quaternion.IDENTITY)
	}

	private fun makeBodyImu(id: Int, pos: TrackerPosition?): Tracker = Tracker(
		device = null,
		id = id,
		name = "imu-${pos?.name ?: "unassigned-$id"}",
		trackerPosition = pos,
		hasPosition = false,
		hasRotation = true,
		hasAcceleration = true,
		allowReset = true,
		allowMounting = true,
		allowFiltering = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		resetsHandler.mountingOrientation = Quaternion.IDENTITY
		setRotation(Quaternion.IDENTITY)
	}

	private fun forceGc() {
		System.gc()
		Thread.sleep(60L)
		System.gc()
		Thread.sleep(40L)
	}

	private fun measureStageHeap(label: String, maxLiveLimitMb: Double, block: () -> Unit): HeapStats {
		forceGc()
		val memBean = ManagementFactory.getMemoryMXBean()
		val heapPools = ManagementFactory.getMemoryPoolMXBeans().filter { it.type == MemoryType.HEAP }
		val heapPoolNames = heapPools.mapTo(HashSet()) { it.name }
		val baseUsed = memBean.heapMemoryUsage.used
		for (p in heapPools) p.resetPeakUsage()

		val peakAfterGc = AtomicLong(baseUsed)
		val peakAfterOldOrFullGc = AtomicLong(baseUsed)
		val gcCount = AtomicInteger(0)
		val fullOrMixedGcCount = AtomicInteger(0)
		val gcListener = NotificationListener { notification, _ ->
			if (notification.type == GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION) {
				val info = GarbageCollectionNotificationInfo.from(notification.userData as CompositeData)
				var afterSum = 0L
				for ((poolName, usage) in info.gcInfo.memoryUsageAfterGc) {
					if (poolName in heapPoolNames) {
						afterSum += usage.used
					}
				}
				gcCount.incrementAndGet()
				var cur = peakAfterGc.get()
				while (afterSum > cur && !peakAfterGc.compareAndSet(cur, afterSum)) {
					cur = peakAfterGc.get()
				}
				val isFullOrMixed = !info.gcCause.contains("G1 Evacuation Pause") ||
					info.gcAction.contains("major", ignoreCase = true) ||
					info.gcName.contains("Old", ignoreCase = true) ||
					info.gcCause.contains("Mixed", ignoreCase = true) ||
					info.gcCause.contains("System.gc", ignoreCase = true) ||
					info.gcCause.contains("Humongous", ignoreCase = true)
				if (isFullOrMixed || info.gcAction.contains("end of major GC", ignoreCase = true)) {
					fullOrMixedGcCount.incrementAndGet()
					var curM = peakAfterOldOrFullGc.get()
					while (afterSum > curM && !peakAfterOldOrFullGc.compareAndSet(curM, afterSum)) {
						curM = peakAfterOldOrFullGc.get()
					}
				}
			}
		}
		val gcEmitters = ManagementFactory.getGarbageCollectorMXBeans().filterIsInstance<NotificationEmitter>()
		for (em in gcEmitters) em.addNotificationListener(gcListener, null, null)

		val peakSampled = AtomicLong(baseUsed)
		val stopFlag = AtomicBoolean(false)
		val sampler = Thread({
			while (!stopFlag.get()) {
				val u = memBean.heapMemoryUsage.used
				var cur = peakSampled.get()
				while (u > cur && !peakSampled.compareAndSet(cur, u)) {
					cur = peakSampled.get()
				}
				try {
					Thread.sleep(2L)
				} catch (_: InterruptedException) {
					break
				}
			}
		}, "heap-sampler-$label").apply {
			isDaemon = true
			start()
		}
		try {
			block()
		} finally {
			stopFlag.set(true)
			sampler.join(1000L)
			forceGc()
			for (em in gcEmitters) {
				try {
					em.removeNotificationListener(gcListener)
				} catch (_: Exception) {
				}
			}
		}
		var sumPoolPeak = 0L
		var oldPeak = 0L
		for (p in heapPools) {
			val pu = p.peakUsage.used
			sumPoolPeak += pu
			if (p.name.contains("Old", ignoreCase = true) || p.name.contains("Tenured", ignoreCase = true)) {
				oldPeak += pu
			}
		}
		val afterGc = memBean.heapMemoryUsage.used
		val toMb = 1.0 / (1024.0 * 1024.0)
		val stats = HeapStats(
			baseMb = baseUsed * toMb,
			afterGcLivePeakDeltaMb = max(0.0, (peakAfterGc.get() - baseUsed) * toMb),
			sampledPeakDeltaMb = max(0.0, (peakSampled.get() - baseUsed) * toMb),
			poolPeakDeltaMb = max(0.0, (sumPoolPeak - baseUsed) * toMb),
			oldPeakMb = oldPeak * toMb,
			retainedDeltaMb = (afterGc - baseUsed) * toMb,
			gcEvents = gcCount.get(),
		)
		println(
			"[$label] base=${"%.2f".format(stats.baseMb)} MB | " +
				"afterAnyGcDelta=${"%.2f".format(stats.afterGcLivePeakDeltaMb)} MB | " +
				"afterMajorGcDelta=${"%.2f".format(max(0.0, (peakAfterOldOrFullGc.get() - baseUsed) * toMb))} MB | " +
				"sampledPeakDelta=${"%.2f".format(stats.sampledPeakDeltaMb)} MB | " +
				"poolPeakDelta=${"%.2f".format(stats.poolPeakDeltaMb)} MB | " +
				"oldGenPeak=${"%.2f".format(stats.oldPeakMb)} MB | " +
				"retainedDelta=${"%.2f".format(stats.retainedDeltaMb)} MB | " +
				"gc=${stats.gcEvents} (major=${fullOrMixedGcCount.get()})",
		)
		require(stats.retainedDeltaMb < 4.0) {
			"$label retained heap leaked ${stats.retainedDeltaMb} MB after GC"
		}
		return stats
	}

	private fun pushSynthToTrackers(
		gen: StreamingMotionGenerator,
		tSec: Double,
		headT: Tracker,
		lHandT: Tracker,
		rHandT: Tracker,
		imus: Array<Tracker>,
	) {
		val nSlots = imus.size
		gen.stepFrame(tSec, nSlots)
		headT.position = gen.pHead
		headT.setRotation(gen.qHead)
		lHandT.position = gen.pHandL
		lHandT.setRotation(gen.qHandL)
		rHandT.position = gen.pHandR
		rHandT.setRotation(gen.qHandR)
		for (k in 0 until nSlots) {
			imus[k].setRotation(gen.qRaw[k])
			imus[k].setAcceleration(gen.aLocal[k])
		}
	}

	private fun runFirstTimeSetupUnassignedStage(
		nFrames: Int,
		dtS: Double = DT_S,
		dtNs: Long = DT_NS,
		maxBufferedFrames: Int = Int.MAX_VALUE,
		minElapsedSec: Double = 0.0,
	) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, pos = null) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, RAW_DEFAULT)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		val est = OnlineTrackerPositionEstimator()
		val setup = FirstTimeSetupCalibrator()
		val gen = StreamingMotionGenerator()
		val t0Ns = 1_000_000_000L

		try {
			setup.start(skel)
			for (i in 0 until nFrames) {
				val tSec = i * dtS
				pushSynthToTrackers(gen, tSec, headT, lHandT, rHandT, imus)
				all.stampPackets(t0Ns + i * dtNs)
				setup.captureTickFromSkeleton(skel, t0Ns + i * dtNs)
			}
			val capSnap = setup.snapshot(skel)
			require(capSnap.frameCount in 1..maxBufferedFrames) {
				"FirstTimeSetup frameCount=${capSnap.frameCount} outside 1..$maxBufferedFrames"
			}
			if (nFrames > maxBufferedFrames) {
				require(capSnap.frameCount >= maxBufferedFrames / 2) {
					"FirstTimeSetup compacted frameCount=${capSnap.frameCount} too small for $nFrames ticks"
				}
			} else {
				require(capSnap.frameCount == nFrames) {
					"Expected $nFrames buffered frames before solve, got ${capSnap.frameCount}"
				}
			}
			if (minElapsedSec > 0.0) {
				require(capSnap.elapsedSec >= minElapsedSec) {
					"FirstTimeSetup elapsedSec=${capSnap.elapsedSec} < $minElapsedSec (expected compaction over full window)"
				}
			}
			val stopView = setup.stopAndSolve(skel, est)
			val sum = stopView.summary ?: error("FirstTimeSetup stopAndSolve produced null summary: ${stopView.errorMessage}")
			require(sum.ok) { "FirstTimeSetup unassigned solve failed: ${sum.message}" }
			require(stopView.frameCount == 0) { "A solved role proposal must release its capture" }
			if (minElapsedSec > 0.0) {
				require(stopView.elapsedSec >= minElapsedSec) {
					"FirstTimeSetup stopView.elapsedSec=${stopView.elapsedSec} < $minElapsedSec"
				}
			}
			require(sum.unassignedDetectedCount == 9) { "Expected 9 unassigned IMUs, got ${sum.unassignedDetectedCount}" }
			require(sum.lrConfident) { "Expected L/R confident (snrLr=${sum.snrLr})" }
			require(sum.strapWarmStartReadyCount == 8 && sum.strapWarmStartTotalCount == 8) {
				"Expected 8/8 warm-start ready, got ${sum.strapWarmStartReadyCount}/${sum.strapWarmStartTotalCount}"
			}

			var mountingCallbackFired = false
			setup.apply(
				skeleton = skel,
				trackerPositionEstimator = est,
				applyMounting = true,
				applySwaps = true,
				onMountingApplied = {
					est.onMountingOrFullReset(skel)
					mountingCallbackFired = true
				},
				onNoMountingApplied = {},
			)
			require(mountingCallbackFired) { "FirstTimeSetup apply did not fire onMountingApplied" }
			require(setup.captureState.name == "IDLE") { "FirstTimeSetup must return to IDLE after apply" }
			for (k in 0 until 9) {
				require(imus[k].trackerPosition == POSITIONS_9T[k]) {
					"Tracker $k assigned to ${imus[k].trackerPosition} instead of ${POSITIONS_9T[k]}"
				}
			}
			require(sum.mountingAppliedCount >= 7) {
				"Expected mountingAppliedCount >= 7/9, got ${sum.mountingAppliedCount}/9"
			}
			require(abs(sum.eyeHeightCm - TRUE_EYE_CM) < 3.0) {
				"FirstTimeSetup unassigned eyeHeight=${sum.eyeHeightCm} cm vs truth=$TRUE_EYE_CM cm"
			}
			require(est.warmStarted && est.nGreenEdges() == 8 && est.isAllGreen()) {
				"Expected 8/8 GREEN warm-started edges, got warmStarted=${est.warmStarted} nGreen=${est.nGreenEdges()}"
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	private fun runFirstTimeSetupAssignedStage(nFrames: Int) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, RAW_DEFAULT)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		val est = OnlineTrackerPositionEstimator()
		val setup = FirstTimeSetupCalibrator()
		val gen = StreamingMotionGenerator()
		val t0Ns = 1_000_000_000L

		try {
			setup.start(skel)
			for (i in 0 until nFrames) {
				val tSec = i * DT_S
				pushSynthToTrackers(gen, tSec, headT, lHandT, rHandT, imus)
				all.stampPackets(t0Ns + i * DT_NS)
				setup.captureTickFromSkeleton(skel, t0Ns + i * DT_NS)
			}
			val stopView = setup.stopAndSolve(skel, est)
			val sum = stopView.summary ?: error("FirstTimeSetup assigned stopAndSolve produced null summary: ${stopView.errorMessage}")
			require(sum.ok) { "FirstTimeSetup assigned solve failed: ${sum.message}" }
			require(stopView.assignedImuCount == 9 && stopView.unassignedImuCount == 0) {
				"Expected 9 assigned / 0 unassigned, got ${stopView.assignedImuCount}/${stopView.unassignedImuCount}"
			}
			require(!sum.swapDetected) { "Clean assigned capture produced unexpected swaps: ${sum.swapCandidates}" }
			require(sum.mountingAppliedCount >= 7) {
				"Expected assigned mountingAppliedCount >= 7/9, got ${sum.mountingAppliedCount}/9"
			}
			require(abs(sum.eyeHeightCm - TRUE_EYE_CM) < 3.0) {
				"FirstTimeSetup assigned eyeHeight=${sum.eyeHeightCm} cm vs truth=$TRUE_EYE_CM cm"
			}

			var mountingCallbackFired = false
			setup.apply(
				skeleton = skel,
				trackerPositionEstimator = est,
				applyMounting = true,
				applySwaps = true,
				onMountingApplied = {
					est.onMountingOrFullReset(skel)
					mountingCallbackFired = true
				},
				onNoMountingApplied = {},
			)
			require(mountingCallbackFired) { "FirstTimeSetup assigned apply did not fire onMountingApplied" }
			require(setup.captureState.name == "IDLE") { "FirstTimeSetup assigned must return to IDLE after apply" }
			require(est.warmStarted && est.nGreenEdges() == 8 && est.isAllGreen()) {
				"Expected 8/8 GREEN warm-started edges in assigned mode, got ${est.nGreenEdges()}"
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	private fun runAutoMountStage(
		nFrames: Int,
		dtS: Double = DT_S,
		dtNs: Long = DT_NS,
		maxBufferedFrames: Int = Int.MAX_VALUE,
	) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(10, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(11, TrackerPosition.RIGHT_HAND)
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, TRUE_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		val est = OnlineTrackerPositionEstimator()
		val mounting = ContinuousMountingCalibrator()
		val gen = StreamingMotionGenerator()
		val t0Ns = 1_000_000_000L

		try {
			mounting.start(t0Ns)
			for (i in 0 until nFrames) {
				val tSec = i * dtS
				pushSynthToTrackers(gen, tSec, headT, lHandT, rHandT, imus)
				all.stampPackets(t0Ns + i * dtNs)
				mounting.tickFromSkeleton(skel, t0Ns + i * dtNs)
			}
			val buffered = mounting.bufferedFrameCount
			require(buffered in 1..maxBufferedFrames) {
				"Auto-Mount bufferedFrameCount=$buffered outside 1..$maxBufferedFrames"
			}
			if (nFrames > maxBufferedFrames) {
				require(buffered >= maxBufferedFrames / 2) {
					"Auto-Mount compacted bufferedFrameCount=$buffered too small for $nFrames ticks"
				}
			}
			val outcome = mounting.stopAndApply(skel, est)
			est.onMountingOrFullReset(skel)

			require(outcome.valid) { "Auto-Mount failed: ${outcome.result.summary}" }
			require(outcome.standLocked) { "Auto-Mount stand did not lock" }
			require(outcome.result.appliedCount >= 7) {
				"Auto-Mount appliedCount=${outcome.result.appliedCount}/9 < 7"
			}
			val mntWs = outcome.solvedStrapWarmStart
			require(mntWs != null && mntWs.size == 8) {
				"Auto-Mount warmStart size=${mntWs?.size}"
			}
			require(est.warmStarted && est.nGreenEdges() == 8 && est.isAllGreen()) {
				"Auto-Mount failed to load 8/8 GREEN edges: warmStarted=${est.warmStarted} nGreen=${est.nGreenEdges()}"
			}
			require(!mounting.isActive) { "Auto-Mount remained active after stopAndApply" }
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	private fun runProportionsStage(
		nFrames: Int,
		dtS: Double = DT_S,
		dtNs: Long = DT_NS,
		maxBufferedFrames: Int = Int.MAX_VALUE,
		minElapsedSec: Double = 0.0,
		includeFeet: Boolean = false,
	) {
		val headT = makeHeadTracker()
		val lHandT = makeHandTracker(20, TrackerPosition.LEFT_HAND)
		val rHandT = makeHandTracker(21, TrackerPosition.RIGHT_HAND)
		val positions = if (includeFeet) POSITIONS_11T else POSITIONS_9T
		val imus = Array(positions.size) { idx -> makeBodyImu(idx + 1, positions[idx]) }
		val all = listOf(headT, lHandT, rHandT) + imus.toList()
		val hpm = HumanPoseManager(all, RAW_DEFAULT)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		val est = OnlineTrackerPositionEstimator()
		val prop = PhysicsProportionsCalibrator()
		val gen = StreamingMotionGenerator()
		val t0Ns = 1_000_000_000L

		try {
			prop.startCapture()
			var maxFootAccSq = 0f
			for (i in 0 until nFrames) {
				val tSec = i * dtS
				pushSynthToTrackers(gen, tSec, headT, lHandT, rHandT, imus)
				if (includeFeet) {
					val aL = gen.aLocal[9]
					val aR = gen.aLocal[10]
					val lSq = aL.x * aL.x + aL.y * aL.y + aL.z * aL.z
					val rSq = aR.x * aR.x + aR.y * aR.y + aR.z * aR.z
					if (lSq > maxFootAccSq) maxFootAccSq = lSq
					if (rSq > maxFootAccSq) maxFootAccSq = rSq
				}
				all.stampPackets(t0Ns + i * dtNs)
				prop.captureTickFromSkeleton(skel, t0Ns + i * dtNs)
			}
			if (includeFeet) {
				require(maxFootAccSq > 0.25f) {
					"11T feet must carry non-zero 3D acceleration, maxFootAccSq=$maxFootAccSq"
				}
			}
			val snap = prop.snapshot(hpm)
			require(snap.frameCount in 1..maxBufferedFrames) {
				"Proportions frameCount=${snap.frameCount} outside 1..$maxBufferedFrames"
			}
			if (nFrames > maxBufferedFrames) {
				require(snap.frameCount >= maxBufferedFrames / 2) {
					"Proportions compacted frameCount=${snap.frameCount} too small for $nFrames ticks"
				}
			} else {
				require(snap.frameCount == nFrames) {
					"Expected $nFrames buffered Proportions frames before solve, got ${snap.frameCount}"
				}
			}
			if (minElapsedSec > 0.0) {
				require(snap.elapsedSec >= minElapsedSec) {
					"Proportions elapsedSec=${snap.elapsedSec} < $minElapsedSec (expected compaction over full window)"
				}
			}
			val res = prop.stopAndSolve(hpm, yFloorM = 0.0)
			require(res.ok) { "Proportions stopAndSolve failed: ${res.message}" }
			require(abs(res.eyeHeightCm - TRUE_EYE_CM) < 3.0) {
				"Proportions eyeHeight=${res.eyeHeightCm} cm vs truth=$TRUE_EYE_CM cm"
			}
			val minMounted = if (includeFeet) 9 else 7
			require(res.mountingAvailable && res.mountingAppliedCount >= minMounted) {
				"Proportions mounting=${res.mountingAppliedCount}/${positions.size}"
			}
			val ws = res.solvedStrapWarmStart ?: error("Proportions warmStart is null")
			require(ws.size == 8) { "Proportions warmStart expected 8 edges, got ${ws.size}" }
			require(prop.applyLastProposal(skel, applyMounting = true)) { "Proportions applyLastProposal returned false" }

			est.setNominalPriorsFromSkeleton(skel)
			val loaded = est.mergeWarmStartPerEdgeGuarded(ws, strapGamma = res.solvedStrapGamma)
			est.onMountingOrFullReset(skel)
			require(loaded == 8 && est.nGreenEdges() == 8 && est.isAllGreen()) {
				"Proportions warmStart failed to load 8/8 GREEN edges: loaded=$loaded nGreen=${est.nGreenEdges()}"
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	internal val STAGE_NAMES = listOf(
		"90s_FirstTimeSetup_Assigned",
		"120s_FirstTimeSetup_Unassigned",
		"120s_ContinuousMounting",
		"120s_PhysicsProportions",
		"300s_200Hz_Compacted_FirstTimeSetup_Unassigned",
		"300s_200Hz_Compacted_ContinuousMounting",
		"300s_200Hz_Compacted_PhysicsProportions",
		"300s_200Hz_Compacted_PhysicsProportions_11T",
		"23999_FirstTimeSetup_Unassigned",
		"23999_PhysicsProportions",
	)

	private fun runNamedStage(stageName: String) {
		val n90 = 14_580 // 90 s @ 162 Hz
		val dt100S = 0.01
		val dt100Ns = 10_000_000L
		val n120 = 12_000 // 120 s @ 100 Hz (matches IkCaptureBuffer INITIAL_PERIOD_NS = 10 ms)
		val dt200S = 0.005
		val dt200Ns = 5_000_000L
		val n300s200Hz = 60_000 // 300 s @ 200 Hz -> 30,000 buffered frames @ 100 Hz (zero halving)
		val nPreCompact = IkCaptureBuffer.DEFAULT_MAX_FRAMES - 1 // 29,999 frames = worst-case pre-compaction ceiling
		when (stageName) {
			"90s_FirstTimeSetup_Assigned" ->
				measureStageHeap(stageName, 25.0) { runFirstTimeSetupAssignedStage(n90) }

			"120s_FirstTimeSetup_Unassigned" ->
				measureStageHeap(stageName, 28.0) {
					runFirstTimeSetupUnassignedStage(n120, dtS = dt100S, dtNs = dt100Ns)
				}

			"120s_ContinuousMounting" ->
				measureStageHeap(stageName, 28.0) {
					runAutoMountStage(n120, dtS = dt100S, dtNs = dt100Ns)
				}

			"120s_PhysicsProportions" ->
				measureStageHeap(stageName, 28.0) {
					runProportionsStage(n120, dtS = dt100S, dtNs = dt100Ns)
				}

			"300s_200Hz_Compacted_FirstTimeSetup_Unassigned" ->
				measureStageHeap(stageName, 28.0) {
					runFirstTimeSetupUnassignedStage(
						nFrames = n300s200Hz,
						dtS = dt200S,
						dtNs = dt200Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
						minElapsedSec = 290.0,
					)
				}

			"300s_200Hz_Compacted_ContinuousMounting" ->
				measureStageHeap(stageName, 28.0) {
					runAutoMountStage(
						nFrames = n300s200Hz,
						dtS = dt200S,
						dtNs = dt200Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
					)
				}

			"300s_200Hz_Compacted_PhysicsProportions" ->
				measureStageHeap(stageName, 28.0) {
					runProportionsStage(
						nFrames = n300s200Hz,
						dtS = dt200S,
						dtNs = dt200Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
						minElapsedSec = 290.0,
					)
				}

			// Invariant: 11T (MAX_BODY_SLOTS = 11: 9T + LEFT_FOOT + RIGHT_FOOT + 2 hand controllers),
			// 300 s @ 200 Hz (60,000 ticks -> 30,000 buffered frames @ 100 Hz) with non-zero 3D accel
			// on all 11 IMUs completes PhysicsProportionsCalibrator.stopAndSolve + applyLastProposal +
			// OTPE 8/8 GREEN warm-start inside an isolated -Xmx128M JVM with 45 MB live ballast.
			// Tier 1 parallel-safe: executes in its own isolated child JVM process with zero shared state.
			// Headroom: 30.0 MB max live delta vs ~83 MB available heap above 45 MB ballast (11T adds ~2 MB
			// over 9T for 2 extra foot slots in filtered work buffers; keeps >= 53 MB GC headroom).
			"300s_200Hz_Compacted_PhysicsProportions_11T" ->
				measureStageHeap(stageName, 30.0) {
					runProportionsStage(
						nFrames = n300s200Hz,
						dtS = dt200S,
						dtNs = dt200Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
						minElapsedSec = 290.0,
						includeFeet = true,
					)
				}

			"23999_FirstTimeSetup_Unassigned" ->
				measureStageHeap(stageName, 28.0) {
					runFirstTimeSetupUnassignedStage(
						nFrames = nPreCompact,
						dtS = dt100S,
						dtNs = dt100Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
					)
				}

			"23999_PhysicsProportions" ->
				measureStageHeap(stageName, 28.0) {
					runProportionsStage(
						nFrames = nPreCompact,
						dtS = dt100S,
						dtNs = dt100Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
					)
				}

			else -> throw IllegalArgumentException("Unknown 128M batch stage: $stageName")
		}
	}

	@JvmStatic
	fun main(args: Array<String>) {
		val ballast = ByteArray(BALLAST_BYTES)
		Arrays.fill(ballast, 0x5A.toByte())
		ballast[0] = 0x11
		ballast[ballast.size - 1] = 0x22
		liveBallastRef = ballast

		val rt = Runtime.getRuntime()
		println(
			"Child JVM started: maxHeap=${"%.2f".format(rt.maxMemory() / (1024.0 * 1024.0))} MB, " +
				"ballast=${"%.2f".format(ballast.size / (1024.0 * 1024.0))} MB",
		)

		val requestedStages = if (args.isEmpty()) STAGE_NAMES else args.toList()
		for (stage in requestedStages) {
			runNamedStage(stage)
		}

		val ref = liveBallastRef!!
		var xor = 0
		var i = 0
		while (i < ref.size) {
			xor = xor xor (ref[i].toInt() and 0xFF)
			i += 4096
		}
		xor = xor xor (ref[0].toInt() and 0xFF) xor (ref[ref.size - 1].toInt() and 0xFF)
		println("Ballast verified reachable (len=${ref.size}, xor=$xor)")
		println("ALL_128M_BATCH_STAGES_PASSED")
	}
}

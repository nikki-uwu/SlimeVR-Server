package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.IMUType
import dev.slimevr.tracking.trackers.udp.TrackerDataType
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assertions.assertTrue
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Shared test fixture base for the Wave 2 Drop-In and Protocol P0 regression suites.
 */
abstract class Wave2ProtocolTestBase {

	companion object {
		internal const val DEG_TO_RAD = PI / 180.0
		internal const val RAD_TO_DEG = 180.0 / PI
		internal const val CORE_6T_MASK =
			(1 shl IkDefaults.IMU_HIP) or
				(1 shl IkDefaults.IMU_CHEST) or
				(1 shl IkDefaults.IMU_L_THIGH) or
				(1 shl IkDefaults.IMU_R_THIGH) or
				(1 shl IkDefaults.IMU_L_SHIN) or
				(1 shl IkDefaults.IMU_R_SHIN)
		internal const val RFLAG_BAD_BASE = 1 shl 12

		internal val STD_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.12f,
			SkeletonConfigOffsets.NECK to 0.09f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.18f,
			SkeletonConfigOffsets.CHEST to 0.18f,
			SkeletonConfigOffsets.WAIST to 0.16f,
			SkeletonConfigOffsets.HIP to 0.05f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.45f,
			SkeletonConfigOffsets.UPPER_ARM to 0.30f,
			SkeletonConfigOffsets.LOWER_ARM to 0.28f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.36f,
		)

		internal val CORE_6T_POSITIONS = listOf(
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		internal fun eulerYzxDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG_TO_RAD).toFloat(),
			(yawDeg * DEG_TO_RAD).toFloat(),
			(rollDeg * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()

		internal fun yawQuatDeg(yawDeg: Double): Quaternion = Quaternion.rotationAroundYAxis((yawDeg * DEG_TO_RAD).toFloat()).unit()

		internal fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
			val dot = a.w.toDouble() *
				b.w.toDouble() +
				a.x.toDouble() *
				b.x.toDouble() +
				a.y.toDouble() *
				b.y.toDouble() +
				a.z.toDouble() *
				b.z.toDouble()
			val s = if (dot < 0.0) -1.0 else 1.0
			val dw = a.w.toDouble() - s * b.w.toDouble()
			val dx = a.x.toDouble() - s * b.x.toDouble()
			val dy = a.y.toDouble() - s * b.y.toDouble()
			val dz = a.z.toDouble() - s * b.z.toDouble()
			val sw = a.w.toDouble() + s * b.w.toDouble()
			val sx = a.x.toDouble() + s * b.x.toDouble()
			val sy = a.y.toDouble() + s * b.y.toDouble()
			val sz = a.z.toDouble() + s * b.z.toDouble()
			val nDiff = sqrt(dw * dw + dx * dx + dy * dy + dz * dz)
			val nSum = sqrt(sw * sw + sx * sx + sy * sy + sz * sz)
			return 4.0 * atan2(nDiff, nSum) * RAD_TO_DEG
		}

		internal fun sleepPreciseMs(ms: Double) {
			val targetNs = System.nanoTime() + (ms * 1_000_000.0).toLong()
			while (true) {
				val rem = targetNs - System.nanoTime()
				if (rem <= 0L) break
				if (rem > 35_000_000L) {
					Thread.sleep(1L)
				} else {
					Thread.yield()
				}
			}
		}

		internal fun yawOfDeg(q: Quaternion): Double {
			val fwd = q.sandwich(Vector3(0f, 0f, -1f))
			return atan2(-fwd.x.toDouble(), -fwd.z.toDouble()) * RAD_TO_DEG
		}

		internal fun wrapDeg(deg: Double): Double {
			var x = (deg + 180.0) % 360.0
			if (x < 0.0) x += 360.0
			return x - 180.0
		}

		internal fun makeHmd(
			id: Int = 0,
			allowVelocity: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "sim_hmd_$id",
			displayName = "Sim HMD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = true,
			allowVelocity = allowVelocity,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		internal fun makePhysicalImu(
			id: Int,
			pos: TrackerPosition?,
			name: String = "imu_${pos?.name ?: "unassigned"}_$id",
			imuType: IMUType = IMUType.BNO085,
			allowFiltering: Boolean = false,
			trackRotDirection: Boolean = false,
			needResetInit: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = name,
			displayName = name,
			trackerPosition = pos,
			hasPosition = false,
			hasRotation = true,
			hasAcceleration = true,
			isComputed = false,
			allowFiltering = allowFiltering,
			allowReset = true,
			allowMounting = true,
			imuType = imuType,
			needReset = needResetInit,
			trackRotDirection = trackRotDirection,
			trackerDataType = TrackerDataType.ROTATION,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			setAcceleration(Vector3.NULL)
			if (!needResetInit) {
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}

		internal fun makeOptical6Dof(
			id: Int,
			pos: TrackerPosition?,
			name: String,
			displayName: String = name,
			allowReset: Boolean = true,
			allowMounting: Boolean = true,
			needResetInit: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = name,
			displayName = displayName,
			trackerPosition = pos,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = false,
			allowReset = allowReset,
			allowMounting = allowMounting,
			imuType = null,
			needReset = needResetInit,
			trackRotDirection = false,
			trackerDataType = TrackerDataType.ROTATION,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.0f, 0f)
			setRotation(Quaternion.IDENTITY)
			setAcceleration(Vector3.NULL)
		}

		internal fun setLastDataTickNs(tracker: Tracker, nowNs: Long) {
			val f = Tracker::class.java.getDeclaredField("lastDataTickNs")
			f.isAccessible = true
			f.setLong(tracker, nowNs)
		}

		internal fun setNominalDataIntervalMs(tracker: Tracker, intervalMs: Float) {
			val f = Tracker::class.java.getDeclaredField("nominalDataIntervalMs")
			f.isAccessible = true
			f.setFloat(tracker, intervalMs)
		}

		internal fun readBgRefRingFlags(bgRef: BackgroundReferenceEstimator): IntArray {
			val arenaF = BackgroundReferenceEstimator::class.java.getDeclaredField("arena")
			arenaF.isAccessible = true
			val arena = arenaF.get(bgRef) ?: return IntArray(0)
			val commitF = BackgroundReferenceEstimator::class.java.getDeclaredField("writeCommitSeq")
			commitF.isAccessible = true
			val seq = (commitF.get(bgRef) as java.util.concurrent.atomic.AtomicLong).get().toInt()
			val flagsF = arena.javaClass.getDeclaredField("ringFlags")
			flagsF.isAccessible = true
			val arr = flagsF.get(arena) as IntArray
			val count = min(seq, arr.size)
			return IntArray(count) { i -> arr[i] }
		}

		internal fun readBgRefLastFreshQuat(bgRef: BackgroundReferenceEstimator, slot: Int): Quaternion {
			val q4F = BackgroundReferenceEstimator::class.java.getDeclaredField("lastFreshQ4")
			q4F.isAccessible = true
			val q4 = q4F.get(bgRef) as DoubleArray
			val base = slot * 4
			return Quaternion(
				q4[base + 3].toFloat(),
				q4[base + 0].toFloat(),
				q4[base + 1].toFloat(),
				q4[base + 2].toFloat(),
			).unit()
		}

		internal fun readBgRefLatestRingQuat(bgRef: BackgroundReferenceEstimator, slot: Int): Quaternion {
			val arenaF = BackgroundReferenceEstimator::class.java.getDeclaredField("arena")
			arenaF.isAccessible = true
			val arena = arenaF.get(bgRef) ?: error("BgRef arena not allocated")
			val commitF = BackgroundReferenceEstimator::class.java.getDeclaredField("writeCommitSeq")
			commitF.isAccessible = true
			val seq = (commitF.get(bgRef) as java.util.concurrent.atomic.AtomicLong).get()
			assertTrue(seq > 0L, "BgRef ring must contain at least one committed frame")
			val q3F = arena.javaClass.getDeclaredField("ringImuQ3")
			q3F.isAccessible = true
			val q3 = q3F.get(arena) as FloatArray
			val ringCap = q3.size / 27
			val idx = ((seq - 1L) and (ringCap - 1).toLong()).toInt()
			val base = idx * 27 + slot * 3
			val qx = q3[base + 0]
			val qy = q3[base + 1]
			val qz = q3[base + 2]
			val qw = sqrt(max(0.0, 1.0 - (qx.toDouble() * qx + qy.toDouble() * qy + qz.toDouble() * qz))).toFloat()
			return Quaternion(qw, qx, qy, qz).unit()
		}

		internal fun readOmeAcChXzEma(ome: OnlineMountingEstimator): Double {
			val f = OnlineMountingEstimator::class.java.getDeclaredField("acChXzEma")
			f.isAccessible = true
			return f.getDouble(ome)
		}

		internal fun readOmeMHat(ome: OnlineMountingEstimator, slot: Int): Double {
			val f = OnlineMountingEstimator::class.java.getDeclaredField("mHat")
			f.isAccessible = true
			return (f.get(ome) as DoubleArray)[slot]
		}

		internal fun readK9OkMute(k9: HighDisturbanceTrackerFilter, slot: Int): Boolean {
			val f = HighDisturbanceTrackerFilter::class.java.getDeclaredField("okMute")
			f.isAccessible = true
			return (f.get(k9) as BooleanArray)[slot]
		}

		internal fun setAhrAppliedYawForTest(ahr: AutoHeadingRecovery, slot: Int, deg: Double) {
			val lockF = AutoHeadingRecovery::class.java.getDeclaredField("applyStateLock")
			lockF.isAccessible = true
			val lock = lockF.get(ahr)
			val onF = AutoHeadingRecovery::class.java.getDeclaredField("onlineAppliedYawDeg")
			onF.isAccessible = true
			val appDegF = AutoHeadingRecovery::class.java.getDeclaredField("appliedYawDeg")
			appDegF.isAccessible = true
			val appRadF = AutoHeadingRecovery::class.java.getDeclaredField("appliedYawRad")
			appRadF.isAccessible = true
			synchronized(lock) {
				(onF.get(ahr) as DoubleArray)[slot] = deg
				(appDegF.get(ahr) as DoubleArray)[slot] = deg
				(appRadF.get(ahr) as FloatArray)[slot] = (deg * DEG_TO_RAD).toFloat()
			}
		}
	}

	private val createdSkeletons = ArrayList<HumanSkeleton>()

	protected fun makeSkeleton(trackers: List<Tracker>, offsets: Map<SkeletonConfigOffsets, Float> = STD_OFFSETS): HumanSkeleton {
		val hpm = HumanPoseManager(trackers, offsets)
		val skel = hpm.skeleton
		createdSkeletons.add(skel)
		return skel
	}

	@AfterEach
	fun tearDown() {
		for (s in createdSkeletons) {
			s.ikHeadingManager.shutdown()
		}
		createdSkeletons.clear()
	}
}

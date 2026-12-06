package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.VRServer
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.ConfigManager
import dev.slimevr.config.FiltersConfig
import dev.slimevr.config.MountingMethods
import dev.slimevr.config.StayAlignedConfig
import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator
import dev.slimevr.tracking.processor.ik.SessionShiftDetector
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.processor.stayaligned.StayAligned
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw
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
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.lang.management.ManagementFactory
import java.nio.file.Path
import java.util.Timer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive Wave 2 regression suite covering all 7 drop-in and protocol P0 pillars:
 *  1. Runtime O_24 accelerometer polarity verifier, quarantine, and LiveSwapMonitor gating.
 *  2. Unfiltered Tracker.getPhysicsRotation() under SMOOTHING/PREDICTION/yawResetSmoothing + warning.
 *  3. 8T (6T + 2 feet) mounting alignment, per-slot StayAligned, and Auto-ID / LiveSwap / FirstTimeSetup.
 *  4. Fast server rate (500 Hz) BgRef hmdFrozenAccumS and HmdRecenterGuard anchor preservation.
 *  5. 50 Hz trackers, heartbeat no-spoof contract, and single powered-off/disconnected slot isolation.
 *  6. External 6-DoF optical tracker isolation across AHR, OME, K9, SeatedDrift, BgRef, Mounting,
 *     SessionShift, and HighRateRecorder controller fallback filtering.
 *  7. Drop-In #5 calibration cliff cleanups (cervical head/neck speed gate and squat-to-sit corridor).
 */
class Wave2DropInsAndProtocolP0Test {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI
		private const val CORE_6T_MASK =
			(1 shl IkDefaults.IMU_HIP) or
				(1 shl IkDefaults.IMU_CHEST) or
				(1 shl IkDefaults.IMU_L_THIGH) or
				(1 shl IkDefaults.IMU_R_THIGH) or
				(1 shl IkDefaults.IMU_L_SHIN) or
				(1 shl IkDefaults.IMU_R_SHIN)
		private const val RFLAG_BAD_BASE = 1 shl 12

		private val STD_OFFSETS = mapOf(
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

		private val CORE_6T_POSITIONS = listOf(
			TrackerPosition.HIP,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)

		private fun eulerYzxDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG_TO_RAD).toFloat(),
			(yawDeg * DEG_TO_RAD).toFloat(),
			(rollDeg * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()

		private fun yawQuatDeg(yawDeg: Double): Quaternion = Quaternion.rotationAroundYAxis((yawDeg * DEG_TO_RAD).toFloat()).unit()

		private fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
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

		private fun sleepPreciseMs(ms: Double) {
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

		private fun yawOfDeg(q: Quaternion): Double {
			val fwd = q.sandwich(Vector3(0f, 0f, -1f))
			return atan2(-fwd.x.toDouble(), -fwd.z.toDouble()) * RAD_TO_DEG
		}

		private fun wrapDeg(deg: Double): Double {
			var x = (deg + 180.0) % 360.0
			if (x < 0.0) x += 360.0
			return x - 180.0
		}

		private fun makeHmd(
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

		private fun makePhysicalImu(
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

		private fun makeOptical6Dof(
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

		private fun setLastDataTickNs(tracker: Tracker, nowNs: Long) {
			val f = Tracker::class.java.getDeclaredField("lastDataTickNs")
			f.isAccessible = true
			f.setLong(tracker, nowNs)
		}

		private fun setNominalDataIntervalMs(tracker: Tracker, intervalMs: Float) {
			val f = Tracker::class.java.getDeclaredField("nominalDataIntervalMs")
			f.isAccessible = true
			f.setFloat(tracker, intervalMs)
		}

		private fun readBgRefRingFlags(bgRef: BackgroundReferenceEstimator): IntArray {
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

		private fun readBgRefLastFreshQuat(bgRef: BackgroundReferenceEstimator, slot: Int): Quaternion {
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

		private fun readBgRefLatestRingQuat(bgRef: BackgroundReferenceEstimator, slot: Int): Quaternion {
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

		private fun readOmeAcChXzEma(ome: OnlineMountingEstimator): Double {
			val f = OnlineMountingEstimator::class.java.getDeclaredField("acChXzEma")
			f.isAccessible = true
			return f.getDouble(ome)
		}

		private fun readOmeMHat(ome: OnlineMountingEstimator, slot: Int): Double {
			val f = OnlineMountingEstimator::class.java.getDeclaredField("mHat")
			f.isAccessible = true
			return (f.get(ome) as DoubleArray)[slot]
		}

		private fun readK9OkMute(k9: HighDisturbanceTrackerFilter, slot: Int): Boolean {
			val f = HighDisturbanceTrackerFilter::class.java.getDeclaredField("okMute")
			f.isAccessible = true
			return (f.get(k9) as BooleanArray)[slot]
		}

		private fun setAhrAppliedYawForTest(ahr: AutoHeadingRecovery, slot: Int, deg: Double) {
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

	private fun makeSkeleton(trackers: List<Tracker>, offsets: Map<SkeletonConfigOffsets, Float> = STD_OFFSETS): HumanSkeleton {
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

	// =========================================================================
	// Pillar 1: O_24 Accel Polarity Verifier & Quarantine
	// =========================================================================

	@Test
	fun pillar1_o24PolarityVerifier_chestRz180QuarantineBlocksLiveSwapThenConfirmsAndRestoresCanonicalAccel() {
		val head = makeHmd(0)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = idx + 1, pos = pos).apply {
				// Distinct physical PCB tilt & heading per tracker while keeping meanGxy >= 0.75
				val qMount = eulerYzxDeg(
					pitchDeg = 10.0 - idx * 2.5,
					yawDeg = -90.0 + idx * 43.0,
					rollDeg = -8.0 + idx * 3.0,
				)
				setRotation(qMount)
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val hip = imus[0]
		val chest = imus[1]
		val lThigh = imus[2]
		val rThigh = imus[3]
		val lShin = imus[4]
		val rShin = imus[5]

		val skel = makeSkeleton(listOf(head) + imus)
		val monitor = TrackerAccelPolarityMonitor()
		val swapMon = LiveSwapMonitor()

		// Initial per-tracker base raw rotations (standing upright in world after resetFull)
		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 1_000_000_000L

		var quarantinedTick = -1
		var confirmedTick = -1
		var checkedLiveSwapDuringQuarantine = false

		// 24 seconds @ 50 Hz = 1200 frames:
		//  0.0..1.0 s: quiet warmup
		//  1.0..4.5 s: Bout 1 vertical bounce + 3D lateral/fore-aft sway
		//  4.5..8.0 s: quiet separation (> 3.0 s BOUT_SEP_S)
		//  8.0..12.5 s: Bout 2 vertical bounce + 3D sway -> triggers Stage-1 quarantine on CHEST
		// 12.5..24.0 s: sustained 3D + vertical motion -> Stage-2 3D peer confirmation commits R_z(180)
		for (step in 0 until 1200) {
			val t = step * dtS
			val inBout1 = t in 1.0..4.5
			val inBout2 = t in 8.0..12.5
			val inStage2 = t >= 12.5

			val ampY = if (inBout1 || inBout2 || inStage2) 0.12 else 0.0
			val ampX = if (inBout1 || inBout2 || inStage2) 0.09 else 0.0
			val ampZ = if (inBout1 || inBout2 || inStage2) 0.08 else 0.0
			val wY = 2.0 * PI * 1.25
			val wX = 2.0 * PI * 0.95
			val wZ = 2.0 * PI * 1.10

			val px = ampX * sin(wX * t)
			val py = 1.65 + ampY * sin(wY * t)
			val pz = ampZ * sin(wZ * t)

			// True world linear acceleration of body/HMD: d2p/dt2
			val axW = -ampX * wX * wX * sin(wX * t)
			val ayW = -ampY * wY * wY * sin(wY * t)
			val azW = -ampZ * wZ * wZ * sin(wZ * t)
			val aWorld = Vector3(axW.toFloat(), ayW.toFloat(), azW.toFloat())

			head.position = Vector3(px.toFloat(), py.toFloat(), pz.toFloat())
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)

			for (i in imus.indices) {
				val tr = imus[i]
				// Mild gentle body pitch/roll swing (< 10 deg) so qRaw stays realistic and non-static
				val qBodyDelta = eulerYzxDeg(
					pitchDeg = if (ampY > 0.0) 5.0 * sin(wY * t) else 0.0,
					yawDeg = 0.0,
					rollDeg = if (ampX > 0.0) 4.0 * sin(wX * t) else 0.0,
				)
				// Keep world orientation qWorld = qBodyDelta, so qRaw = qWorldFix.inv() * qBodyDelta * (base fix)
				val qRaw = (baseWorldFixes[i].inv() * qBodyDelta * baseWorldFixes[i] * baseRaw[i]).unit()
				tr.setRotation(qRaw)

				// True sensor-local acceleration corresponding to aWorld:
				// TrackerResetsHandler rotates aSens by qWorldFix * qRaw -> so aSensTrue = (qWorldFix * qRaw).inv() * aWorld
				val qFull = (baseWorldFixes[i] * qRaw).unit()
				val aSensTrue = qFull.inv().sandwich(aWorld)
				// user1 hash_A signature: CHEST has R_z(180) = diag(-1, -1, +1) inverted sensor-local accel
				val aSensWire = if (tr === chest) {
					IkDefaults.applyO24ToVec3(IkDefaults.O24_RZ_180, aSensTrue)
				} else {
					aSensTrue
				}
				tr.setAcceleration(aSensWire)
				setLastDataTickNs(tr, nowNs)
			}

			monitor.updateFromSkeleton(skel, nowNs)

			if (quarantinedTick < 0 && monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				quarantinedTick = step
				assertFalse(chest.accelPolarityTrusted, "CHEST must be untrusted during quarantine")
				assertEquals(0, chest.accelPolarityOp, "CHEST op must remain 0 until Stage-2 confirms")
				assertEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))
			}

			// Feed LiveSwapMonitor continuously; while CHEST is quarantined, verify LiveSwapMonitor blocks alerts
			swapMon.ingestFromSkeleton(skel, nowNs)
			if (quarantinedTick >= 0 && confirmedTick < 0 && !chest.accelPolarityTrusted) {
				val alert = swapMon.evaluateIfDue(nowS = nowNs * 1e-9, minEvalIntervalS = 0.0, minMotionFrames = 100)
				assertNull(alert, "LiveSwapMonitor must not emit swap alert while core slot CHEST is quarantined")
				checkedLiveSwapDuringQuarantine = true
			}

			if (confirmedTick < 0 && monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				confirmedTick = step
				break
			}

			nowNs += dtNs
		}

		assertTrue(quarantinedTick >= 0, "CHEST with R_z(180) accel must enter Stage-1 quarantine first")
		assertTrue(checkedLiveSwapDuringQuarantine, "Must observe quarantined state before Stage-2 confirmation")
		assertTrue(confirmedTick > quarantinedTick, "CHEST must advance from Stage-1 quarantine to Stage-2 confirmed")
		assertEquals(IkDefaults.O24_RZ_180, chest.accelPolarityOp, "CHEST must resolve exact R_z(180) op")
		assertEquals(IkDefaults.O24_RZ_180, monitor.getResolvedOp(IkDefaults.IMU_CHEST))
		assertTrue(chest.accelPolarityTrusted, "CHEST trust must be restored after Stage-2 confirmation")
		assertNotEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))

		// Verify canonical Tracker.getAcceleration() is restored while Tracker.getRawAcceleration() remains lossless
		val probeWorldAcc = Vector3(2.4f, -3.1f, 1.7f)
		val qChestRaw = chest.getRawRotation()
		val qChestFull = (chest.resetsHandler.getWorldHeadingFix() * qChestRaw).unit()
		val probeSensTrue = qChestFull.inv().sandwich(probeWorldAcc)
		val probeSensInv = IkDefaults.applyO24ToVec3(IkDefaults.O24_RZ_180, probeSensTrue)
		chest.setAcceleration(probeSensInv)

		val worldCorrected = chest.resetsHandler.getWorldAdjustedAccel(chest.getAcceleration())
		val worldRaw = chest.resetsHandler.getWorldAdjustedAccel(chest.getRawAcceleration())
		val expectedRawWorld = qChestFull.sandwich(probeSensInv)
		assertTrue((worldCorrected - probeWorldAcc).len() < 1e-3f, "Canonical accel must match true world accel, got $worldCorrected vs $probeWorldAcc")
		assertTrue((worldRaw - expectedRawWorld).len() < 1e-3f, "getRawAcceleration must stay lossless (uncorrected)")
		assertTrue((worldRaw - probeWorldAcc).len() > 2.0f, "Raw accel must still differ from canonical accel")
		assertEquals(probeSensInv, chest.getRawSensorAcceleration(), "getRawSensorAcceleration must return exact wire vector")

		// Verify all healthy trackers had ZERO false positives
		val healthyPairs = listOf(
			IkDefaults.IMU_HIP to hip,
			IkDefaults.IMU_L_THIGH to lThigh,
			IkDefaults.IMU_R_THIGH to rThigh,
			IkDefaults.IMU_L_SHIN to lShin,
			IkDefaults.IMU_R_SHIN to rShin,
		)
		for ((slot, tr) in healthyPairs) {
			assertEquals(0, tr.accelPolarityOp, "Healthy slot $slot must remain identity op=0")
			assertTrue(tr.accelPolarityTrusted, "Healthy slot $slot must remain trusted")
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, monitor.getStage(slot))
		}
	}

	@Test
	fun pillar1_o24PolarityVerifier_hipRz180ConfirmsAndHealthyRigHasZeroFalsePositives() {
		val head = makeHmd(10)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 11 + idx, pos = pos).apply {
				setRotation(eulerYzxDeg(pitchDeg = -8.0 + idx * 3.0, yawDeg = 35.0 * idx, rollDeg = 7.0 - idx * 2.0))
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val hip = imus[0]
		val skel = makeSkeleton(listOf(head) + imus)

		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L

		// Part A: HIP inverted with R_z(180) resolves cleanly via healthy CHEST/THIGH peers
		val monitorHip = TrackerAccelPolarityMonitor()
		var nowNs = 2_000_000_000L
		for (step in 0 until 1200) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..24.0)
			val ampY = if (active) 0.11 else 0.0
			val ampX = if (active) 0.08 else 0.0
			val wY = 2.0 * PI * 1.3
			val wX = 2.0 * PI * 0.9
			head.position = Vector3((ampX * sin(wX * t)).toFloat(), (1.65 + ampY * sin(wY * t)).toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3((-ampX * wX * wX * sin(wX * t)).toFloat(), (-ampY * wY * wY * sin(wY * t)).toFloat(), 0f)
			for (i in imus.indices) {
				val tr = imus[i]
				tr.setRotation(baseRaw[i])
				val aSensTrue = (baseWorldFixes[i] * baseRaw[i]).unit().inv().sandwich(aWorld)
				tr.setAcceleration(if (tr === hip) IkDefaults.applyO24ToVec3(IkDefaults.O24_RZ_180, aSensTrue) else aSensTrue)
				setLastDataTickNs(tr, nowNs)
			}
			monitorHip.updateFromSkeleton(skel, nowNs)
			if (monitorHip.getStage(IkDefaults.IMU_HIP) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) break
			nowNs += dtNs
		}
		assertEquals(TrackerAccelPolarityMonitor.STAGE_CONFIRMED, monitorHip.getStage(IkDefaults.IMU_HIP))
		assertEquals(IkDefaults.O24_RZ_180, hip.accelPolarityOp)
		assertTrue(hip.accelPolarityTrusted)

		// Part B: Reset polarity and feed completely healthy 6T rig -> strictly 0 false positives
		imus.forEach { it.resetAccelPolarity() }
		val monitorClean = TrackerAccelPolarityMonitor()
		nowNs = 50_000_000_000L
		for (step in 0 until 1000) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..18.0)
			val ampY = if (active) 0.13 else 0.0
			val ampX = if (active) 0.10 else 0.0
			val wY = 2.0 * PI * 1.2
			val wX = 2.0 * PI * 0.85
			head.position = Vector3((ampX * sin(wX * t)).toFloat(), (1.65 + ampY * sin(wY * t)).toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3((-ampX * wX * wX * sin(wX * t)).toFloat(), (-ampY * wY * wY * sin(wY * t)).toFloat(), 0f)
			for (i in imus.indices) {
				val tr = imus[i]
				tr.setRotation(baseRaw[i])
				val aSensTrue = (baseWorldFixes[i] * baseRaw[i]).unit().inv().sandwich(aWorld)
				tr.setAcceleration(aSensTrue)
				setLastDataTickNs(tr, nowNs)
			}
			monitorClean.updateFromSkeleton(skel, nowNs)
			nowNs += dtNs
		}
		for (slot in intArrayOf(0, 2, 3, 4, 5, 6)) {
			assertEquals(0, monitorClean.getResolvedOp(slot), "Healthy rig slot $slot must keep op=0")
			assertTrue(monitorClean.isSlotTrusted(slot), "Healthy rig slot $slot must remain trusted")
			assertEquals(TrackerAccelPolarityMonitor.STAGE_MONITORING, monitorClean.getStage(slot))
		}
	}

	@Test
	fun pillar1_o24PolarityVerifier_briefTimeoutRebindDoesNotStrandQuarantinedTracker() {
		val head = makeHmd(15)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 16 + idx, pos = pos).apply {
				val qMount = eulerYzxDeg(
					pitchDeg = 9.0 - idx * 2.0,
					yawDeg = -70.0 + idx * 41.0,
					rollDeg = -6.0 + idx * 2.5,
				)
				setRotation(qMount)
				resetsHandler.resetFull(Quaternion.IDENTITY)
			}
		}
		val chest = imus[1]
		val skel = makeSkeleton(listOf(head) + imus)
		val monitor = TrackerAccelPolarityMonitor()

		val baseRaw = imus.map { it.getRawRotation() }
		val baseWorldFixes = imus.map { it.resetsHandler.getWorldHeadingFix() }
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 3_000_000_000L

		fun driveStep(tRel: Double, active: Boolean) {
			val ampY = if (active) 0.12 else 0.0
			val ampX = if (active) 0.09 else 0.0
			val ampZ = if (active) 0.08 else 0.0
			val wY = 2.0 * PI * 1.25
			val wX = 2.0 * PI * 0.95
			val wZ = 2.0 * PI * 1.10
			head.position = Vector3(
				(ampX * sin(wX * tRel)).toFloat(),
				(1.65 + ampY * sin(wY * tRel)).toFloat(),
				(ampZ * sin(wZ * tRel)).toFloat(),
			)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			val aWorld = Vector3(
				(-ampX * wX * wX * sin(wX * tRel)).toFloat(),
				(-ampY * wY * wY * sin(wY * tRel)).toFloat(),
				(-ampZ * wZ * wZ * sin(wZ * tRel)).toFloat(),
			)
			for (i in imus.indices) {
				val tr = imus[i]
				val qBodyDelta = eulerYzxDeg(
					pitchDeg = if (ampY > 0.0) 5.0 * sin(wY * tRel) else 0.0,
					yawDeg = 0.0,
					rollDeg = if (ampX > 0.0) 4.0 * sin(wX * tRel) else 0.0,
				)
				val qRaw = (baseWorldFixes[i].inv() * qBodyDelta * baseWorldFixes[i] * baseRaw[i]).unit()
				tr.setRotation(qRaw)
				val qFull = (baseWorldFixes[i] * qRaw).unit()
				val aSensTrue = qFull.inv().sandwich(aWorld)
				val aSensWire = if (tr === chest) {
					IkDefaults.applyO24ToVec3(IkDefaults.O24_RZ_180, aSensTrue)
				} else {
					aSensTrue
				}
				tr.setAcceleration(aSensWire)
				if (tr.status.sendData) {
					setLastDataTickNs(tr, nowNs)
				}
			}
			monitor.updateFromSkeleton(skel, nowNs)
			nowNs += dtNs
		}

		// Phase 1: Drive CHEST into Stage-1 quarantine
		var quarantined = false
		for (step in 0 until 800) {
			val t = step * dtS
			driveStep(t, active = (t in 1.0..4.5) || (t in 8.0..16.0))
			if (monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_QUARANTINED) {
				quarantined = true
				break
			}
		}
		assertTrue(quarantined, "CHEST with R_z(180) accel must enter Stage-1 quarantine before timeout")
		assertFalse(chest.accelPolarityTrusted, "CHEST must be untrusted during quarantine")

		// Phase 2: Inject brief TIMED_OUT dropout (5 ticks = 100 ms) to trigger unbind + rebind
		chest.status = TrackerStatus.TIMED_OUT
		for (dropStep in 0 until 5) {
			driveStep(dropStep * dtS, active = false)
		}
		chest.status = TrackerStatus.OK

		// Phase 3: Resume motion with 2 clean bouts + sustained Stage-2 excitation; CHEST must NOT stay stranded
		var confirmed = false
		for (step in 0 until 1300) {
			val t = step * dtS
			val active = (t in 1.0..4.5) || (t in 8.0..12.5) || (t >= 12.5)
			driveStep(t, active = active)
			if (monitor.getStage(IkDefaults.IMU_CHEST) == TrackerAccelPolarityMonitor.STAGE_CONFIRMED) {
				confirmed = true
				break
			}
		}
		assertTrue(confirmed, "Quarantined CHEST must recover and reach STAGE_CONFIRMED after brief timeout rebind")
		assertEquals(IkDefaults.O24_RZ_180, chest.accelPolarityOp, "CHEST must confirm exact R_z(180) op after rebind")
		assertTrue(chest.accelPolarityTrusted, "CHEST accelPolarityTrusted must be restored after confirmation")
		assertNotEquals(0, monitor.accelTrustedMask and (1 shl IkDefaults.IMU_CHEST))
		for (slot in intArrayOf(0, 3, 4, 5, 6)) {
			assertEquals(0, monitor.getResolvedOp(slot), "Healthy slot $slot must remain identity op=0")
			assertTrue(monitor.isSlotTrusted(slot), "Healthy slot $slot must remain trusted")
		}
	}

	// =========================================================================
	// Pillar 2: Unfiltered getPhysicsRotation() + Filtering Warning
	// =========================================================================

	@Test
	fun pillar2_physicsRotationUnfilteredUnderSmoothingPredictionAndYawResetSmoothing() {
		fun runMode(filterType: TrackerFilters) {
			val tr = makePhysicalImu(
				id = 20,
				pos = TrackerPosition.CHEST,
				allowFiltering = true,
				trackRotDirection = true,
			)
			val qInit = eulerYzxDeg(pitchDeg = 8.0, yawDeg = 30.0, rollDeg = -6.0)
			tr.setRotation(qInit)
			tr.resetsHandler.resetFull(Quaternion.IDENTITY)

			val cfg = FiltersConfig().apply {
				type = filterType.configKey
				amount = 0.2f
			}
			tr.filteringHandler.readFilteringConfig(cfg, tr.getPhysicsRotation())
			tr.stayAligned.hideCorrection = false
			tr.stayAligned.yawCorrection = Angle.ofDeg(14f)

			// Feed steady baseline so filter settles, then apply a sharp ramp + step
			for (i in 0 until 20) {
				tr.setRotation(qInit)
				tr.dataTick()
				tr.tick(0.005f)
			}

			val qStep = (qInit * eulerYzxDeg(pitchDeg = 0.0, yawDeg = 42.0, rollDeg = 12.0)).unit()
			tr.setRotation(qStep)
			tr.dataTick()
			tr.tick(0.005f)

			val expectedExact = tr.resetsHandler.getReferenceAdjustedDriftRotationFrom(qStep)
			val phys = tr.getPhysicsRotation()
			val disp = tr.getRotation()

			assertTrue(
				quatAngleDeg(phys, expectedExact) < 1e-4,
				"getPhysicsRotation must equal exact unfiltered reference-adjusted rot under $filterType",
			)
			assertTrue(
				quatAngleDeg(disp, phys) > 5.0,
				"Display getRotation must visibly differ/lag from getPhysicsRotation under $filterType (got ${quatAngleDeg(disp, phys)} deg)",
			)

			// Now also engage yawResetSmoothing (> 0.01 s remaining)
			tr.yawResetSmoothing.interpolate(
				start = yawQuatDeg(28.0),
				end = Quaternion.IDENTITY,
				interval = 0.35f,
			)
			tr.tick(0.01f)
			assertTrue(tr.yawResetSmoothing.remainingTime > 0.01f)

			val physWithSmooth = tr.getPhysicsRotation()
			val dispWithSmooth = tr.getRotation()
			assertTrue(
				quatAngleDeg(physWithSmooth, expectedExact) < 1e-4,
				"getPhysicsRotation must ignore active yawResetSmoothing",
			)
			assertTrue(
				quatAngleDeg(dispWithSmooth, physWithSmooth) > 10.0,
				"Display rotation must include yawResetSmoothing while physics rotation does not",
			)
		}

		runMode(TrackerFilters.SMOOTHING)
		runMode(TrackerFilters.PREDICTION)
	}

	@Test
	fun pillar2_k9OtpeBgRefConsumePhysicsRotationAndK9DampEntryZeroSnap() {
		val head = makeHmd(30)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(
				id = 31 + idx,
				pos = pos,
				allowFiltering = true,
				trackRotDirection = true,
			).apply {
				setRotation(Quaternion.IDENTITY)
				resetsHandler.resetFull(Quaternion.IDENTITY)
				filteringHandler.readFilteringConfig(
					FiltersConfig().apply {
						type = TrackerFilters.SMOOTHING.configKey
						amount = 0.85f
					},
					Quaternion.IDENTITY,
				)
			}
		}
		val skel = makeSkeleton(listOf(head) + imus)
		val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset(skel) }
		val bgRef = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val k9 = HighDisturbanceTrackerFilter()

		val dtNs = 5_000_000L // 200 Hz
		var nowNs = 10_000_000_000L

		// 1. Warm up OTPE (> 1.5 s RESET_WARMUP_S), BgRef, K9 under smooth whole-body yaw turn
		var lastEffectiveChestBeforeDamp = Quaternion.IDENTITY
		var maxLagSeenDeg = 0.0
		for (step in 0 until 360) {
			val t = step * 0.005
			val yawDeg = 35.0 * sin(2.0 * PI * 0.75 * t)
			val qBody = yawQuatDeg(yawDeg)
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(qBody)
			setLastDataTickNs(head, nowNs)
			for (tr in imus) {
				tr.setRotation(qBody)
				tr.setAcceleration(Vector3.NULL)
				tr.dataTick()
				tr.tick(0.005f)
				setLastDataTickNs(tr, nowNs)
			}
			val chestTr = imus[1]
			val lagDeg = quatAngleDeg(chestTr.getRotation(), chestTr.getPhysicsRotation())
			if (lagDeg > maxLagSeenDeg) maxLagSeenDeg = lagDeg

			otpe.updateFromSkeleton(skel, nowNs)
			bgRef.ingestFromSkeleton(skel, nowNs)
			k9.update(skel, otpe, null, nowNs)
			lastEffectiveChestBeforeDamp = k9.getEffectiveSlotQuat(IkDefaults.IMU_CHEST)
			nowNs += dtNs
		}

		assertTrue(maxLagSeenDeg > 2.0, "SMOOTHING must create measurable display-vs-physics lag (got $maxLagSeenDeg deg)")
		assertTrue(
			(otpe.svfUsableSlotMask and CORE_6T_MASK) == CORE_6T_MASK,
			"OTPE must remain usable under SMOOTHING using unfiltered physics rotation",
		)
		assertFalse(
			k9.isSlotDamped(IkDefaults.IMU_CHEST),
			"Calm smoothed motion must not false-damp K9",
		)

		// Verify BgRef recorded unfiltered physics rotation (not lagged display rotation) in live state and ring
		val chestTr = imus[1]
		val qChestPhysNow = chestTr.getPhysicsRotation()
		val qChestDispNow = chestTr.getRotation()
		val qBgLastFreshChest = readBgRefLastFreshQuat(bgRef, IkDefaults.IMU_CHEST)
		val qBgRingChest = readBgRefLatestRingQuat(bgRef, IkDefaults.IMU_CHEST)
		val bgLiveErrDeg = quatAngleDeg(qBgLastFreshChest, qChestPhysNow)
		val bgRingVsPhysDeg = quatAngleDeg(qBgRingChest, qChestPhysNow)
		val bgRingVsDispDeg = quatAngleDeg(qBgRingChest, qChestDispNow)
		assertTrue(
			bgLiveErrDeg < 0.05,
			"BgRef live physics state must match unfiltered qChestPhysNow (err=$bgLiveErrDeg deg)",
		)
		assertTrue(
			bgRingVsPhysDeg < 5.0,
			"BgRef recorded ring sample must match unfiltered qChestPhysNow within 12 Hz AA delay (err=$bgRingVsPhysDeg deg)",
		)
		assertTrue(
			bgRingVsDispDeg > 10.0 && bgRingVsPhysDeg < bgRingVsDispDeg,
			"BgRef recorded ring sample must diverge from lagged qChestDispNow (ringVsPhys=$bgRingVsPhysDeg deg, ringVsDisp=$bgRingVsDispDeg deg)",
		)
		assertTrue(
			quatAngleDeg(lastEffectiveChestBeforeDamp, qChestDispNow) < 0.25,
			"Undamped K9 effective slot quat must track display rotation without snapping to physics rotation",
		)

		// 2. Inject a sharp disturbance oscillation on CHEST while SMOOTHING keeps a > 3 deg display yaw offset
		var dampEntered = false
		var entrySnapDeg = Double.NaN
		var entryDispYawDiffDeg = Double.NaN
		var entryPhysVsDispYawDeg = Double.NaN
		var prevOutQ = lastEffectiveChestBeforeDamp
		for (step in 0 until 80) {
			val t = (360 + step) * 0.005
			val baseYaw = 35.0 * sin(2.0 * PI * 0.75 * t)
			val qBody = yawQuatDeg(baseYaw)
			head.setRotation(qBody)
			setLastDataTickNs(head, nowNs)
			for (tr in imus) {
				if (tr === chestTr) {
					val distPitch = 10.0 * sin(2.0 * PI * 9.0 * (step * 0.005))
					tr.setRotation((qBody * eulerYzxDeg(distPitch, 0.0, 0.0)).unit())
					tr.setAcceleration(Vector3(0f, (18.0 * sin(2.0 * PI * 9.0 * (step * 0.005))).toFloat(), 0f))
				} else {
					tr.setRotation(qBody)
					tr.setAcceleration(Vector3.NULL)
				}
				tr.dataTick()
				tr.tick(0.005f)
				setLastDataTickNs(tr, nowNs)
			}
			k9.update(skel, otpe, null, nowNs)
			val curOutQ = k9.getEffectiveSlotQuat(IkDefaults.IMU_CHEST)
			if (!dampEntered && k9.isSlotDamped(IkDefaults.IMU_CHEST)) {
				dampEntered = true
				// On exact damp-entry tick, residual qDelta is applied onto display quat -> no jump to physics quat
				entrySnapDeg = quatAngleDeg(prevOutQ, curOutQ)
				val qDispEntry = chestTr.getRotation()
				val qPhysEntry = chestTr.getPhysicsRotation()
				entryDispYawDiffDeg = abs(wrapDeg(yawOfDeg(curOutQ) - yawOfDeg(qDispEntry)))
				entryPhysVsDispYawDeg = abs(wrapDeg(yawOfDeg(qPhysEntry) - yawOfDeg(qDispEntry)))
				break
			}
			prevOutQ = curOutQ
			nowNs += dtNs
		}

		assertTrue(dampEntered, "Injected CHEST oscillation must trigger K9 damping")
		assertTrue(
			entrySnapDeg < 5.0,
			"K9 damp entry must transition smoothly against display rotation without snapping (step=$entrySnapDeg deg)",
		)
		assertTrue(
			entryPhysVsDispYawDeg > 3.0,
			"SMOOTHING must maintain measurable display-vs-physics yaw offset at damp entry (got $entryPhysVsDispYawDeg deg)",
		)
		assertTrue(
			entryDispYawDiffDeg < 2.0,
			"K9 damp entry must preserve display yaw instead of snapping to physics yaw (diff=$entryDispYawDiffDeg deg)",
		)
		// Double-check qChestPhysNow was distinct from qChestDispNow before disturbance
		assertTrue(quatAngleDeg(qChestPhysNow, qChestDispNow) > 0.5)
	}

	@Test
	fun pillar2_trackerGetPhysicsRotation_concurrentSetRotationStressZeroTornQuats() {
		val tr = makePhysicalImu(
			id = 39,
			pos = TrackerPosition.CHEST,
			allowFiltering = true,
			trackRotDirection = true,
		)
		tr.setRotation(eulerYzxDeg(pitchDeg = 14.0, yawDeg = 37.0, rollDeg = -9.0))
		tr.resetsHandler.resetFull(yawQuatDeg(25.0))

		val pool = Array(16) { i ->
			eulerYzxDeg(
				pitchDeg = -35.0 + (i % 4) * 23.0,
				yawDeg = -150.0 + i * 21.0,
				rollDeg = -25.0 + (i / 4) * 18.0,
			)
		}
		val expectedPool = Array(pool.size) { i ->
			tr.setRotation(pool[i])
			tr.getPhysicsRotation()
		}
		tr.setRotation(pool[0])

		val startLatch = CountDownLatch(1)
		val done = AtomicBoolean(false)
		val totalReads = AtomicInteger(0)
		val failure = AtomicReference<String?>(null)

		val writer = Thread(
			{
				try {
					startLatch.await()
					for (iter in 0 until 150_000) {
						tr.setRotation(pool[iter and 15])
					}
				} catch (t: Throwable) {
					failure.compareAndSet(null, "Writer threw ${t.javaClass.simpleName}: ${t.message}")
				} finally {
					done.set(true)
				}
			},
			"phys-rot-writer",
		)

		val readers = Array(2) { rIdx ->
			Thread(
				{
					try {
						startLatch.await()
						var localReads = 0
						while (!done.get() || localReads < 10_000) {
							val q = tr.getPhysicsRotation()
							val finite = q.w.isFinite() && q.x.isFinite() && q.y.isFinite() && q.z.isFinite()
							if (!finite) {
								failure.compareAndSet(null, "Reader $rIdx observed non-finite quat: $q")
								break
							}
							val norm = sqrt(
								q.w.toDouble() *
									q.w +
									q.x.toDouble() *
									q.x +
									q.y.toDouble() *
									q.y +
									q.z.toDouble() *
									q.z,
							)
							if (abs(norm - 1.0) > 1e-4) {
								failure.compareAndSet(null, "Reader $rIdx observed non-unit quat (norm=$norm): $q")
								break
							}
							var bestErr = Double.POSITIVE_INFINITY
							for (j in expectedPool.indices) {
								val err = quatAngleDeg(q, expectedPool[j])
								if (err < bestErr) bestErr = err
							}
							if (bestErr > 1e-2) {
								failure.compareAndSet(null, "Reader $rIdx observed torn/mismatched quat (minErr=$bestErr deg): $q")
								break
							}
							localReads++
						}
						totalReads.addAndGet(localReads)
					} catch (t: Throwable) {
						failure.compareAndSet(null, "Reader $rIdx threw ${t.javaClass.simpleName}: ${t.message}")
					}
				},
				"phys-rot-reader-$rIdx",
			)
		}

		writer.start()
		readers.forEach { it.start() }
		startLatch.countDown()
		writer.join(5_000L)
		readers.forEach { it.join(5_000L) }

		assertFalse(writer.isAlive, "Writer thread must terminate cleanly")
		readers.forEach { assertFalse(it.isAlive, "Reader thread ${it.name} must terminate cleanly") }
		assertNull(failure.get(), failure.get() ?: "Concurrent getPhysicsRotation stress must have 0 failures")
		assertTrue(totalReads.get() >= 20_000, "Stress test must verify >= 20000 concurrent reads (got ${totalReads.get()})")
	}

	@Test
	fun pillar2_filteringWarningFlagsYawResetSmoothTimeAndFilterTypes(@TempDir tmpDir: Path) {
		val cfgPath = tmpDir.resolve("vrconfig_wave2_test.yml").toString()
		val cm = ConfigManager(cfgPath)
		cm.loadConfig()
		cm.vrConfig.filters.type = TrackerFilters.NONE.configKey
		cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.0f
		cm.vrConfig.vrcOSC.enabled = false
		cm.vrConfig.vmc.enabled = false
		cm.vrConfig.oscRouter.enabled = false

		val server = VRServer(configManager = cm)
		try {
			val mgr = server.humanPoseManager.skeleton.ikHeadingManager
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must be false when filters=none and yawResetSmoothTime=0",
			)

			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.25f
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag yawResetSmoothTime > 0.01f even when filters=none",
			)

			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.01f
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must be false at boundary yawResetSmoothTime == 0.01f with filters=none",
			)

			cm.vrConfig.filters.type = TrackerFilters.SMOOTHING.configKey
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag SMOOTHING filter",
			)

			cm.vrConfig.filters.type = TrackerFilters.PREDICTION.configKey
			assertTrue(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must flag PREDICTION filter",
			)

			cm.vrConfig.filters.type = TrackerFilters.NONE.configKey
			cm.vrConfig.resetsConfig.yawResetSmoothTime = 0.0f
			assertFalse(
				mgr.forceRefreshSnapshot().filteringWarning,
				"Warning must clear once both filters and yawResetSmoothTime are off",
			)
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	// =========================================================================
	// Pillar 3: 8T (6T + 2 Feet) Alignment, Per-Slot StayAligned, Auto-ID / FTS
	// =========================================================================

	@Test
	fun pillar3_continuousMountingApplyOutcome_8TFeetAlignmentPreservesMountAndSkipsOptical(@TempDir tmpDir: Path) {
		val head = makeHmd(40).apply { setRotation(yawQuatDeg(35.0)) }
		val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 41 + idx, pos = pos, imuType = IMUType.BNO085).apply {
				setRotation(yawQuatDeg(35.0))
				resetsHandler.resetFull(yawQuatDeg(35.0))
			}
		}
		// Unmounted physical LEFT_FOOT (needReset = true, hasResetApplied = false)
		val leftFoot = makePhysicalImu(
			id = 47,
			pos = TrackerPosition.LEFT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = true,
		).apply {
			setRotation(eulerYzxDeg(pitchDeg = 22.0, yawDeg = -75.0, rollDeg = 14.0))
		}
		// Already-reset physical RIGHT_FOOT with custom mountRotFix (90 deg) and drifted yaw (+70 deg)
		val rightFoot = makePhysicalImu(
			id = 48,
			pos = TrackerPosition.RIGHT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = false,
		).apply {
			val customMount = yawQuatDeg(90.0)
			resetsHandler.trySetMountingReset(customMount)
			setRotation(yawQuatDeg(70.0))
			resetsHandler.resetFull(yawQuatDeg(70.0))
			// Restore custom mountRotFix after full reset to simulate previously calibrated foot mounting
			resetsHandler.trySetMountingReset(customMount)
		}
		val rightMountBefore = rightFoot.resetsHandler.mountRotFix

		val cm = ConfigManager(tmpDir.resolve("vrconfig_pillar3_mount_test.yml").toString()).apply {
			loadConfig()
			vrConfig.vrcOSC.enabled = false
			vrConfig.vmc.enabled = false
			vrConfig.oscRouter.enabled = false
		}
		val server = VRServer(configManager = cm)
		try {
			val skel = server.humanPoseManager.skeleton
			skel.setTrackersFromList(listOf(head) + coreImus + listOf(leftFoot, rightFoot))
			assertNotNull(skel.humanPoseManager.server, "Test skeleton must be backed by VRServer")
			server.trackingChecklistManager.resetMountingCompleted = false
			server.trackingChecklistManager.feetResetMountingCompleted = false

			// Build confident 6T SolveOutcome with refStand at a DIFFERENT yaw (-40 deg)
			// to verify feet align to CURRENT upright shin yaw (+35 deg), NOT stale refStand!
			val qStand9 = Array(ContinuousMountingCalibrator.NUM_TRACKERS) { Quaternion.IDENTITY }
			val phi9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS)
			val peak9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 50.0 }
			val plan9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 30.0 }
			val conf9 = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS) { idx ->
				idx in intArrayOf(0, 2, 3, 4, 5, 6)
			}
			val conn9 = conf9.copyOf()
			// Set standing raw quats so shins after apply remain upright at +35 deg yaw
			val currentShinRaw = yawQuatDeg(35.0)
			for (k in intArrayOf(0, 2, 3, 4, 5, 6)) {
				qStand9[k] = yawQuatDeg(-40.0)
			}
			// Keep shins facing +35 deg yaw relative to refStand (-40 deg): raw rotation = +35 deg
			coreImus.forEach { it.setRotation(currentShinRaw) }
			val outcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = qStand9,
				hmdYawStandRad = -40.0 * DEG_TO_RAD,
				phiRad = phi9,
				peakTiltDeg = peak9,
				planarity = plan9,
				confident = conf9,
				connected = conn9,
				mermaidRefined = false,
				mermaidDeltaDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS),
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(6, 6, emptyList(), false, "ok"),
			)

			val applied = ContinuousMountingCalibrator.applyOutcomeToSkeleton(
				outcome = outcome,
				skeleton = skel,
			)
			assertEquals(6, applied, "All 6 core IMUs must be applied")
			assertTrue(
				server.trackingChecklistManager.resetMountingCompleted,
				"Applying continuous mounting must mark resetMountingCompleted = true on VRServer",
			)
			assertFalse(
				server.trackingChecklistManager.feetResetMountingCompleted,
				"Applying continuous mounting must NEVER set feetResetMountingCompleted = true on VRServer",
			)
			assertEquals(
				MountingMethods.AUTOMATIC,
				server.configManager.vrConfig.resetsConfig.lastMountingMethod,
				"Applying continuous mounting must persist MountingMethods.AUTOMATIC",
			)

			// Unmounted LEFT_FOOT received resetFull aligned to upright shin yaw (+35 deg)
			val expectedLShinYaw = yawOfDeg(coreImus[4].getPhysicsRotation())
			val expectedRShinYaw = yawOfDeg(coreImus[5].getPhysicsRotation())
			assertFalse(leftFoot.needReset, "Unmounted physical LEFT_FOOT must clear needReset via resetFull")
			assertTrue(leftFoot.resetsHandler.hasResetApplied, "Unmounted physical LEFT_FOOT must mark hasResetApplied")
			val lFootRot = leftFoot.getPhysicsRotation()
			assertTrue(
				lFootRot.sandwich(Vector3.POS_Y).y > 0.98f,
				"Unmounted physical LEFT_FOOT must be leveled upright by resetFull",
			)
			assertTrue(
				abs(wrapDeg(yawOfDeg(lFootRot) - expectedLShinYaw)) < 2.0,
				"LEFT_FOOT yaw (${yawOfDeg(lFootRot)}) must align to upright left shin yaw ($expectedLShinYaw)",
			)

			// Already-reset RIGHT_FOOT received resetYaw preserving existing mountRotFix
			assertTrue(
				quatAngleDeg(rightFoot.resetsHandler.mountRotFix, rightMountBefore) < 1e-4,
				"Already-reset RIGHT_FOOT must preserve existing mountRotFix bit-for-bit",
			)
			val rFootRot = rightFoot.getPhysicsRotation()
			assertTrue(
				abs(wrapDeg(yawOfDeg(rFootRot) - expectedRShinYaw)) < 2.0,
				"RIGHT_FOOT yaw (${yawOfDeg(rFootRot)}) must align to upright right shin yaw ($expectedRShinYaw)",
			)

			// Optical 6-DoF foot must be skipped cleanly without any reset or mount mutation
			val opticalFoot = makeOptical6Dof(
				id = 49,
				pos = TrackerPosition.LEFT_FOOT,
				name = "vive_left_foot",
				allowReset = true,
				allowMounting = true,
				needResetInit = true,
			).apply {
				setRotation(eulerYzxDeg(pitchDeg = 15.0, yawDeg = -110.0, rollDeg = 10.0))
			}
			val optHeadingBefore = opticalFoot.resetsHandler.getWorldHeadingFix()
			val optMountBefore = opticalFoot.resetsHandler.mountRotFix
			val skelOpt = makeSkeleton(listOf(head) + coreImus + listOf(opticalFoot))
			ContinuousMountingCalibrator.applyOutcomeToSkeleton(
				outcome = outcome,
				skeleton = skelOpt,
			)
			assertTrue(opticalFoot.needReset, "Optical 6-DoF foot needReset must remain untouched")
			assertFalse(opticalFoot.resetsHandler.hasResetApplied, "Optical 6-DoF foot must not be reset")
			assertTrue(quatAngleDeg(opticalFoot.resetsHandler.getWorldHeadingFix(), optHeadingBefore) < 1e-5)
			assertTrue(quatAngleDeg(opticalFoot.resetsHandler.mountRotFix, optMountBefore) < 1e-5)
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	@Test
	fun pillar3_perSlotStayAligned_8TFeetAdjustedWithSharkExtraYawAndZeroAllocOnCoreSlots(@TempDir tmpDir: Path) {
		val cm = ConfigManager(tmpDir.resolve("vrconfig_stayaligned_test.yml").toString()).apply {
			loadConfig()
			vrConfig.vrcOSC.enabled = false
			vrConfig.vmc.enabled = false
			vrConfig.oscRouter.enabled = false
		}
		val server = VRServer(configManager = cm)
		try {
			// Advance fpsTimer slightly so StayAligned sees a realistic non-zero dt (~5 ms)
			server.fpsTimer.update()
			sleepPreciseMs(5.0)
			server.fpsTimer.update()

			val head = makeHmd(50).apply { setRotation(Quaternion.IDENTITY) }
			val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
				makePhysicalImu(id = 51 + idx, pos = pos, imuType = IMUType.BNO085).apply {
					setRotation(Quaternion.IDENTITY)
					resetsHandler.resetFull(Quaternion.IDENTITY)
				}
			}
			val leftFoot = makePhysicalImu(id = 57, pos = TrackerPosition.LEFT_FOOT, imuType = IMUType.BNO085).apply {
				setRotation(yawQuatDeg(-25.0))
				resetsHandler.resetFull(Quaternion.IDENTITY)
				// Drift foot -25 deg from upright shin after reset so StayAligned has clear neighbor error
				setRotation(yawQuatDeg(-50.0))
			}
			val rightFoot = makePhysicalImu(id = 58, pos = TrackerPosition.RIGHT_FOOT, imuType = IMUType.BNO085).apply {
				setRotation(Quaternion.IDENTITY)
				resetsHandler.resetFull(Quaternion.IDENTITY)
				setRotation(yawQuatDeg(25.0))
			}

			val skel = makeSkeleton(listOf(head) + coreImus + listOf(leftFoot, rightFoot))
			val mgr = skel.ikHeadingManager
			assertTrue(mgr.shouldPauseStockStayAligned(), "SHARK AutoHeading must be operational on 6T+2T rig")

			// Seed non-zero StayAligned corrections on SHARK-managed core slots to verify they get cleared
			for (tr in coreImus) {
				assertTrue(mgr.isTrackerControlledByShark(tr), "${tr.trackerPosition} must be controlled by SHARK")
				tr.stayAligned.hideCorrection = false
				tr.stayAligned.yawCorrection = Angle.ofDeg(11f)
			}
			assertFalse(mgr.isTrackerControlledByShark(leftFoot), "LEFT_FOOT must NOT be owned by SHARK")
			assertFalse(mgr.isTrackerControlledByShark(rightFoot), "RIGHT_FOOT must NOT be owned by SHARK")

			// Inject a +20 deg SHARK downstream yaw on L_SHIN and verify extraYawRad threading
			val shinExtraDeg = 20.0
			setAhrAppliedYawForTest(mgr.autoHeading, IkDefaults.IMU_L_SHIN, shinExtraDeg)
			val lShin = coreImus[4]
			val extraRad = mgr.getDownstreamYawRadForTracker(lShin)
			assertEquals(shinExtraDeg * DEG_TO_RAD, extraRad.toDouble(), 1e-4, "SHARK downstream yaw must be exposed for L_SHIN")
			val yawWithExtra = TrackerYaw.trackerYaw(lShin) { t -> mgr.getDownstreamYawRadForTracker(t) }
			val yawWithoutExtra = TrackerYaw.trackerYaw(lShin)
			assertEquals(
				shinExtraDeg,
				(yawWithExtra - yawWithoutExtra).toDeg().toDouble(),
				0.1,
				"TrackerYaw must thread SHARK extraYawRad into neighbor yaw",
			)

			// Enable StayAligned and tick skeleton pose so SHARK clears core slots and StayAligned adjusts feet
			skel.stayAlignedConfig.enabled = true
			skel.stayAlignedConfig.hideYawCorrection = false
			skel.stayAlignedConfig.standingRelaxedPose.enabled = true
			skel.stayAlignedConfig.setupComplete = true

			for (i in 0 until 120) {
				skel.updatePose()
			}

			for (tr in coreImus) {
				assertEquals(
					Angle.ZERO,
					tr.stayAligned.yawCorrection,
					"SHARK-managed core slot ${tr.trackerPosition} must have yawCorrection == Angle.ZERO",
				)
				assertTrue(
					tr.stayAligned.hideCorrection,
					"SHARK-managed core slot ${tr.trackerPosition} must have hideCorrection == true",
				)
			}
			assertFalse(leftFoot.stayAligned.hideCorrection, "Non-SHARK LEFT_FOOT must keep StayAligned visible")
			assertFalse(rightFoot.stayAligned.hideCorrection, "Non-SHARK RIGHT_FOOT must keep StayAligned visible")
			assertTrue(
				abs(leftFoot.stayAligned.yawCorrection.toDeg()) > 0.05f,
				"StayAligned must actively adjust non-SHARK LEFT_FOOT (got ${leftFoot.stayAligned.yawCorrection.toDeg()} deg)",
			)
			assertTrue(
				abs(rightFoot.stayAligned.yawCorrection.toDeg()) > 0.05f,
				"StayAligned must actively adjust non-SHARK RIGHT_FOOT (got ${rightFoot.stayAligned.yawCorrection.toDeg()} deg)",
			)

			// Verify 0 B/tick allocations on SHARK-managed core slots through StayAligned.adjustNextTracker
			val coreOnlySkel = makeSkeleton(listOf(head) + coreImus)
			coreOnlySkel.stayAlignedConfig.enabled = true
			val coreMgr = coreOnlySkel.ikHeadingManager
			val skipFn: (Tracker) -> Boolean = { t -> coreMgr.isTrackerControlledByShark(t) }
			val extraFn: (Tracker) -> Float = { t -> coreMgr.getDownstreamYawRadForTracker(t) }
			val tSkelF = HumanSkeleton::class.java.getDeclaredField("trackerSkeleton")
			tSkelF.isAccessible = true
			val trackerSkel = tSkelF.get(coreOnlySkel) as dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton

			// Warmup JIT
			for (i in 0 until 2000) {
				StayAligned.adjustNextTracker(trackerSkel, coreOnlySkel.stayAlignedConfig, skipFn, extraFn)
			}
			val bean = ManagementFactory.getThreadMXBean() as? ThreadMXBean
			if (bean != null && bean.isThreadAllocatedMemorySupported && bean.isThreadAllocatedMemoryEnabled) {
				val b0 = bean.currentThreadAllocatedBytes
				for (i in 0 until 1000) {
					StayAligned.adjustNextTracker(trackerSkel, coreOnlySkel.stayAlignedConfig, skipFn, extraFn)
				}
				val b1 = bean.currentThreadAllocatedBytes
				assertEquals(
					0L,
					b1 - b0,
					"Per-slot StayAligned skip on SHARK core slots must allocate 0 B/tick (allocated ${b1 - b0} B over 1000 ticks)",
				)
			}
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	@Test
	fun pillar3_8TAssignedPassesFirstTimeSetupAndLiveSwapWhileUnassigned8TPromptsActionably() {
		// Part A: Assigned 8T (6T + 2 physical feet) passes FirstTimeSetupCalibrator & LiveSwapMonitor cleanly
		val head = makeHmd(60)
		val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 61 + idx, pos = pos, imuType = IMUType.BNO085)
		}
		val lFoot = makePhysicalImu(id = 67, pos = TrackerPosition.LEFT_FOOT, imuType = IMUType.BNO085)
		val rFoot = makePhysicalImu(id = 68, pos = TrackerPosition.RIGHT_FOOT, imuType = IMUType.BNO085)
		val all8Assigned = coreImus + listOf(lFoot, rFoot)
		val skel8Assigned = makeSkeleton(listOf(head) + all8Assigned)

		val ftsAssigned = FirstTimeSetupCalibrator()
		val otpeAssigned = OnlineTrackerPositionEstimator()
		ftsAssigned.start(skel8Assigned)

		val swapMon = LiveSwapMonitor()
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 5_000_000_000L

		// 18 s capture: 2.5 s stand, 4.5 s deep squats (x2), 2.5 s stand, 4.5 s deep torso bows (x2), 4.0 s head turns
		for (step in 0 until 900) {
			val t = step * dtS
			val sqPhase = when {
				t in 2.5..4.75 -> sin(PI * (t - 2.5) / 2.25)
				t in 4.75..7.0 -> sin(PI * (t - 4.75) / 2.25)
				else -> 0.0
			}
			val bowPhase = when {
				t in 9.5..11.75 -> sin(PI * (t - 9.5) / 2.25)
				t in 11.75..14.0 -> sin(PI * (t - 11.75) / 2.25)
				else -> 0.0
			}
			val headYaw = if (t >= 14.0) 45.0 * sin(2.0 * PI * 0.6 * (t - 14.0)) else 0.0

			val thPitch = 72.0 * sqPhase
			val shPitch = -32.0 * sqPhase
			val torsoPitch = -55.0 * bowPhase - 20.0 * sqPhase
			val thRad = thPitch * DEG_TO_RAD
			val shRad = shPitch * DEG_TO_RAD
			val torRad = torsoPitch * DEG_TO_RAD
			val hmdY = 0.45 * cos(shRad) + 0.42 * cos(thRad) + 0.66 * cos(torRad) + 0.12
			val hmdZ = -0.45 * sin(shRad) - 0.42 * sin(thRad) - 0.66 * sin(torRad)
			head.position = Vector3(0f, hmdY.toFloat(), hmdZ.toFloat())
			head.setRotation(eulerYzxDeg(pitchDeg = torsoPitch * 0.6, yawDeg = headYaw, rollDeg = 0.0))
			setLastDataTickNs(head, nowNs)

			val qByIdx = arrayOf(
				eulerYzxDeg(torsoPitch * 0.85, 0.0, 0.0), // HIP
				eulerYzxDeg(torsoPitch, 0.0, 0.0), // CHEST
				eulerYzxDeg(thPitch, 0.0, 0.0), // L_THIGH
				eulerYzxDeg(thPitch, 0.0, 0.0), // R_THIGH
				eulerYzxDeg(shPitch, 0.0, 0.0), // L_SHIN
				eulerYzxDeg(shPitch, 0.0, 0.0), // R_SHIN
				Quaternion.IDENTITY, // LEFT_FOOT
				Quaternion.IDENTITY, // RIGHT_FOOT
			)
			for (i in all8Assigned.indices) {
				val tr = all8Assigned[i]
				tr.setRotation(qByIdx[i])
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, nowNs)
			}

			ftsAssigned.captureTickFromSkeleton(skel8Assigned, nowNs)
			swapMon.ingestFromSkeleton(skel8Assigned, nowNs)
			nowNs += dtNs
		}

		val snapAssigned = ftsAssigned.stopAndSolve(skel8Assigned, otpeAssigned)
		assertNotEquals(
			FirstTimeSetupCalibrator.SetupState.ERROR.name,
			snapAssigned.state,
			"Assigned 8T (6T + 2 feet) must pass FirstTimeSetupCalibrator without blocking, got error='${snapAssigned.errorMessage}'",
		)
		assertEquals(TrackerPosition.LEFT_FOOT, lFoot.trackerPosition, "LEFT_FOOT assignment must stay intact")
		assertEquals(TrackerPosition.RIGHT_FOOT, rFoot.trackerPosition, "RIGHT_FOOT assignment must stay intact")
		assertNull(
			swapMon.evaluateIfDue(nowS = nowNs * 1e-9, minEvalIntervalS = 0.0, minMotionFrames = 150),
			"Assigned 8T normal motion must produce 0 false LiveSwap alerts",
		)

		// Part B: Unassigned kTotal == 8 returns a clear actionable pure-ASCII prompt
		val unassigned8 = (0 until 8).map { idx ->
			makePhysicalImu(id = 71 + idx, pos = null, name = "unassigned_imu_$idx", imuType = IMUType.BNO085)
		}
		val skelUnassigned = makeSkeleton(listOf(head) + unassigned8)
		skelUnassigned.highRateRecorder.fallbackTrackersOverride = listOf(head) + unassigned8
		val ftsUnassigned = FirstTimeSetupCalibrator()
		ftsUnassigned.start(skelUnassigned)
		var tNs = 1_000_000_000L
		for (i in 0 until 150) {
			setLastDataTickNs(head, tNs)
			unassigned8.forEach { setLastDataTickNs(it, tNs) }
			ftsUnassigned.captureTickFromSkeleton(skelUnassigned, tNs)
			tNs += dtNs
		}
		val snapFail = ftsUnassigned.stopAndSolve(skelUnassigned, OnlineTrackerPositionEstimator())
		assertEquals(FirstTimeSetupCalibrator.SetupState.ERROR.name, snapFail.state)
		val errMsg = snapFail.errorMessage
		assertNotNull(errMsg)
		assertTrue(errMsg!!.contains("8"), "Prompt must mention found count 8: '$errMsg'")
		assertTrue(
			errMsg.contains("Foot", ignoreCase = true) || errMsg.contains("extra", ignoreCase = true),
			"Prompt must clearly guide user to assign Foot/extra trackers: '$errMsg'",
		)
		assertTrue(errMsg.all { it.code <= 127 }, "Prompt must be pure ASCII: '$errMsg'")
	}

	// =========================================================================
	// Pillar 4: Fast Server Rate (500 Hz) BgRef hmdFrozenAccumS & HmdRecenterGuard
	// =========================================================================

	@Test
	fun pillar4_bgRef500HzWith90HzHmd_neverFalseLatchesAndLatchesAfter65msFreeze() {
		val bgRef = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val qImu36 = DoubleArray(36).also { arr ->
			for (k in 0 until 9) arr[k * 4 + 3] = 1.0
		}
		val aWorld27 = DoubleArray(27)
		val pHmd3 = doubleArrayOf(0.0, 1.65, 0.0)
		val qHmd4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val fresh9 = BooleanArray(9) { true }

		val dtNs500Hz = 2_000_000L // 500 Hz (2 ms)
		var nowNs = 1_000_000_000L

		// Phase 1: 3.0 s @ 500 Hz (1500 ticks) with 90 Hz HMD updates (5-6 identical ticks between updates)
		var lastHmdStep = -1
		for (tick in 0 until 1500) {
			val tS = tick * 0.002
			val hmdFrame = (tS * 90.0).toInt()
			if (hmdFrame != lastHmdStep) {
				lastHmdStep = hmdFrame
				val th = hmdFrame / 90.0
				pHmd3[0] = 0.06 * sin(2.0 * PI * 0.7 * th)
				pHmd3[1] = 1.65 + 0.03 * sin(2.0 * PI * 1.1 * th)
				pHmd3[2] = 0.04 * cos(2.0 * PI * 0.5 * th)
				val qh = eulerYzxDeg(4.0 * sin(th), 18.0 * sin(0.8 * th), 0.0)
				qHmd4[0] = qh.x.toDouble()
				qHmd4[1] = qh.y.toDouble()
				qHmd4[2] = qh.z.toDouble()
				qHmd4[3] = qh.w.toDouble()
			}
			bgRef.ingestDirect(
				nowNs = nowNs,
				qImuXyzw9x4 = qImu36,
				aWorld9x3 = aWorld27,
				pHmd3 = pHmd3,
				qHmdXyzw4 = qHmd4,
				fresh9 = fresh9,
				natOk = true,
			)
			nowNs += dtNs500Hz
		}

		val flagsPhase1 = readBgRefRingFlags(bgRef)
		assertTrue(flagsPhase1.size >= 100, "50 Hz ring must receive >= 100 decimated frames over 3 s (got ${flagsPhase1.size})")
		var badBaseCountPhase1 = 0
		for (fl in flagsPhase1) {
			if ((fl and RFLAG_BAD_BASE) != 0) badBaseCountPhase1++
		}
		assertEquals(
			0,
			badBaseCountPhase1,
			"RFLAG_BAD_BASE must NEVER false-latch at 500 Hz with 90 Hz HMD (5-6 identical ticks)",
		)

		// Phase 2: Hold HMD bit-identical for 0.12 s (60 ticks @ 500 Hz, well past 0.065 s freeze threshold)
		val countBeforeFreeze = flagsPhase1.size
		for (tick in 0 until 60) {
			bgRef.ingestDirect(
				nowNs = nowNs,
				qImuXyzw9x4 = qImu36,
				aWorld9x3 = aWorld27,
				pHmd3 = pHmd3,
				qHmdXyzw4 = qHmd4,
				fresh9 = fresh9,
				natOk = true,
			)
			nowNs += dtNs500Hz
		}

		val flagsPhase2 = readBgRefRingFlags(bgRef)
		var latchedFreezeFrames = 0
		for (i in countBeforeFreeze until flagsPhase2.size) {
			if ((flagsPhase2[i] and RFLAG_BAD_BASE) != 0) latchedFreezeFrames++
		}
		assertTrue(
			latchedFreezeFrames >= 1,
			"Holding HMD bit-identical for >= 0.065 s must cleanly latch RFLAG_BAD_BASE",
		)
	}

	@Test
	fun pillar4_hmdRecenterGuard500HzWith90HzHmd_preservesAnchorAndNeverStabilizes() {
		val head = makeHmd(id = 80, allowVelocity = true)
		val bodyImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 81 + idx, pos = pos, imuType = IMUType.BNO085)
		}
		val guard = HmdRecenterGuard()
		val dtNs500Hz = 2_000_000L // 500 Hz
		var nowNs = 10_000_000_000L

		var lastHmdFrame = -1
		for (tick in 0 until 1000) {
			val tS = tick * 0.002
			val hmdFrame = (tS * 90.0).toInt()
			if (hmdFrame != lastHmdFrame) {
				lastHmdFrame = hmdFrame
				val th = hmdFrame / 90.0
				val vx = 0.08 * 2.0 * PI * 0.6 * cos(2.0 * PI * 0.6 * th)
				head.position = Vector3((0.08 * sin(2.0 * PI * 0.6 * th)).toFloat(), 1.65f, 0f)
				head.setRotation(yawQuatDeg(12.0 * sin(2.0 * PI * 0.4 * th)))
				head.setVelocity(Vector3(vx.toFloat(), 0f, 0f))
			}
			setLastDataTickNs(head, nowNs)
			for (tr in bodyImus) {
				tr.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(tr, nowNs)
			}

			val ev = guard.update(head, bodyImus, nowNs)
			assertEquals(HmdRecenterGuard.Event.NONE, ev, "500 Hz with 90 Hz HMD must not emit false guard event at tick $tick")
			assertFalse(guard.isStabilizing, "isStabilizing must stay false across 5-tick bit-identical 90 Hz plateaus")
			nowNs += dtNs500Hz
		}

		// Verify anchor was preserved across the bit-identical plateau by triggering a genuine
		// body-still playspace yaw jump immediately after 5 identical ticks (hasVel=true, !poseChanged)
		for (i in 0 until 5) {
			setLastDataTickNs(head, nowNs)
			bodyImus.forEach { setLastDataTickNs(it, nowNs) }
			val ev = guard.update(head, bodyImus, nowNs)
			assertEquals(HmdRecenterGuard.Event.NONE, ev)
			assertFalse(guard.isStabilizing)
			nowNs += dtNs500Hz
		}
		// Now execute a 90 deg instant playspace recenter while body IMUs remain still
		head.setRotation((head.getRotation() * yawQuatDeg(90.0)).unit())
		setLastDataTickNs(head, nowNs)
		bodyImus.forEach { setLastDataTickNs(it, nowNs) }
		val jumpEv = guard.update(head, bodyImus, nowNs)
		assertEquals(
			HmdRecenterGuard.Event.RECENTER_SHIFT,
			jumpEv,
			"Preserved IMU anchor must cleanly classify a body-still recenter after 500 Hz plateau",
		)
	}

	// =========================================================================
	// Pillar 5: 50 Hz Trackers, Heartbeat No-Spoof & Single Powered-Off Isolation
	// =========================================================================

	@Test
	fun pillar5_heartbeatNoSpoofAnd50HzNominalDataIntervalRateAdaptiveThresholds() {
		val tr = makePhysicalImu(id = 90, pos = TrackerPosition.HIP, imuType = IMUType.BNO085)
		tr.dataTick()
		val initialDataTickNs = tr.lastDataTickNs
		val initialTps = tr.tps
		assertTrue(initialDataTickNs > 0L)

		// Simulate UDPPacket10PingPong calling heartbeat() repeatedly without rotation packets (50 ms > 40 ms gap)
		for (i in 0 until 5) {
			sleepPreciseMs(10.0)
			tr.heartbeat()
		}
		assertEquals(
			initialDataTickNs,
			tr.lastDataTickNs,
			"Tracker.heartbeat() must NEVER advance lastDataTickNs (UDPPacket10PingPong no-spoof contract)",
		)
		assertEquals(
			initialTps,
			tr.tps,
			1e-5f,
			"Tracker.heartbeat() must NEVER advance BufferedTimer / tps",
		)
		assertEquals(0f, tr.nominalDataIntervalMs, 1e-5f, "heartbeat() must not populate nominalDataIntervalMs")

		// Now stream 50 Hz rotation dataTick() (~20 ms spacing) with an injected 55 ms freeze gap (> 40 ms)
		tr.dataTick()
		for (i in 0 until 8) {
			sleepPreciseMs(20.0)
			tr.dataTick()
		}
		val beforeFreezeMs = tr.nominalDataIntervalMs
		// Inject a 55 ms freeze gap (> 40 ms upper bound must be ignored by nominalDataIntervalMs)
		sleepPreciseMs(55.0)
		tr.dataTick()
		val afterFreezeMs = tr.nominalDataIntervalMs
		assertEquals(
			beforeFreezeMs,
			afterFreezeMs,
			1e-4f,
			"Freeze gaps > 40 ms must NOT dilute nominalDataIntervalMs",
		)
		assertTrue(
			afterFreezeMs in 16.0f..32.0f,
			"50 Hz nominalDataIntervalMs must accurately track ~20 ms (got $afterFreezeMs ms)",
		)
		assertTrue(
			tr.softPacketAgeMs() >= 40.0,
			"50 Hz softPacketAgeMs must be >= 40 ms (got ${tr.softPacketAgeMs()} ms)",
		)
		assertTrue(
			tr.hardPacketAgeMs() >= 75.0,
			"50 Hz hardPacketAgeMs must be >= 75 ms (got ${tr.hardPacketAgeMs()} ms)",
		)
		assertEquals(tr.softPacketAgeMs(), IkDefaults.softPacketAgeMs(tr), 1e-6)
		assertEquals(tr.hardPacketAgeMs(), IkDefaults.hardPacketAgeMs(tr), 1e-6)
	}

	@Test
	fun pillar5_50HzTrackersStayFreshAndSinglePoweredOffTrackerIsolatedAcrossSkeletonK9Otpe() {
		val head = makeHmd(95)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 96 + idx, pos = pos, imuType = IMUType.BNO085).apply {
				setNominalDataIntervalMs(this, 20.0f) // exact 50 Hz nominal spacing
			}
		}
		val lThigh = imus[2]
		val lShin = imus[4]
		val rShin = imus[5]
		val skel = makeSkeleton(listOf(head) + imus)
		val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset(skel) }
		val k9 = HighDisturbanceTrackerFilter()

		val dtNs = 5_000_000L // 200 Hz server loop
		var nowNs = 20_000_000_000L
		var lastImuTickNs = nowNs

		// Phase 1: All 6 IMUs streaming at 50 Hz (packet age 0..35 ms between packets) for 1.8 s (> OTPE 1.5 s warmup)
		for (step in 0 until 360) {
			val t = step * 0.005
			val isImuPacket = (step % 6 == 0) // 30 ms packet spacing (well inside 50 Hz soft/hard bounds)
			if (isImuPacket) {
				lastImuTickNs = nowNs
			}
			val sway = 0.05 * sin(2.0 * PI * 0.8 * t)
			head.position = Vector3(sway.toFloat(), 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			for (tr in imus) {
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, lastImuTickNs)
			}
			otpe.updateFromSkeleton(skel, nowNs)
			k9.update(skel, otpe, null, nowNs)
			nowNs += dtNs
		}

		// All 6 core 50 Hz trackers must stay unmuted in K9 and usable in OTPE
		for (slot in intArrayOf(0, 2, 3, 4, 5, 6)) {
			assertTrue(readK9OkMute(k9, slot), "50 Hz tracker slot $slot must remain unmuted in K9")
			assertFalse(k9.isSlotDamped(slot), "Healthy 50 Hz tracker slot $slot must not be damped")
		}
		assertEquals(
			CORE_6T_MASK,
			otpe.svfUsableSlotMask and CORE_6T_MASK,
			"All 6 core 50 Hz slots must be usable in OTPE svfUsableSlotMask",
		)

		// Phase 2: Power off / disconnect ONLY LEFT_LOWER_LEG (slot 5) at a held pose.
		// Note: makePhysicalImu uses stock FRONT mountingOrientation (Ry(180 deg)), which flips raw pitch/roll
		// signs in tracker.getRotation(); raw +25 deg pitch on rShin yields anatomical -25 deg backward knee bend.
		val qHeldLastValid = eulerYzxDeg(pitchDeg = 0.0, yawDeg = 0.0, rollDeg = 12.0)
		val qLiveThigh = eulerYzxDeg(pitchDeg = 10.0, yawDeg = 0.0, rollDeg = 0.0)
		val qLiveRShin = eulerYzxDeg(pitchDeg = 25.0, yawDeg = 0.0, rollDeg = 0.0)

		for (deadStatus in listOf(TrackerStatus.DISCONNECTED, TrackerStatus.TIMED_OUT)) {
			// Establish last valid pose while L_SHIN is still OK, then drop status to deadStatus
			lShin.status = TrackerStatus.OK
			lShin.setRotation(qHeldLastValid)
			lThigh.setRotation(qLiveThigh)
			rShin.setRotation(qLiveRShin)
			setLastDataTickNs(lShin, nowNs)
			skel.updatePose()
			val preDropoutLLower = (skel.leftLowerLegBone.getGlobalRotation() * skel.leftLowerLegBone.rotationOffset.inv()).unit()

			lShin.status = deadStatus
			lShin.needReset = true

			for (step in 0 until 40) {
				val isImuPacket = (step % 4 == 0) // 20 ms = 50 Hz
				if (isImuPacket) lastImuTickNs = nowNs
				setLastDataTickNs(head, nowNs)
				for (tr in imus) {
					if (tr !== lShin) {
						setLastDataTickNs(tr, lastImuTickNs)
					}
				}
				skel.updatePose()
				otpe.updateFromSkeleton(skel, nowNs)
				k9.update(skel, otpe, null, nowNs)
				nowNs += dtNs
			}

			// 1. HumanSkeleton holds L_SHIN's last valid rotation on transient RF dropout (no 78 deg single-frame yank!),
			//    while live R_SHIN continues tracking normally.
			val lLowerBoneRot = (skel.leftLowerLegBone.getGlobalRotation() * skel.leftLowerLegBone.rotationOffset.inv()).unit()
			val rLowerBoneRot = (skel.rightLowerLegBone.getGlobalRotation() * skel.rightLowerLegBone.rotationOffset.inv()).unit()
			val qLiveRShinAdj = rShin.getRotation()
			val holdStepDeg = quatAngleDeg(lLowerBoneRot, preDropoutLLower)
			val angleRShin = quatAngleDeg(rLowerBoneRot, qLiveRShinAdj)
			assertTrue(
				holdStepDeg < 1.0,
				"HumanSkeleton must hold last valid L_SHIN rotation under $deadStatus without snapping (holdStepDeg=$holdStepDeg)",
			)
			assertTrue(
				angleRShin < 1.0 && quatAngleDeg(rLowerBoneRot, Quaternion.IDENTITY) > 20.0,
				"Live R_SHIN must continue tracking anatomical -25 deg bend normally when L_SHIN is $deadStatus (angleRShin=$angleRShin)",
			)

			// 2. K9 mutes ONLY slot 5 (L_SHIN); all other 5 core slots stay unmuted
			assertFalse(readK9OkMute(k9, IkDefaults.IMU_L_SHIN), "K9 must mute $deadStatus L_SHIN")
			for (slot in intArrayOf(0, 2, 3, 4, 6)) {
				assertTrue(readK9OkMute(k9, slot), "K9 must keep healthy slot $slot unmuted when L_SHIN is $deadStatus")
			}

			// 3. OTPE drops ONLY bit 5 (L_SHIN) while keeping all 5 healthy core slots in svfUsableSlotMask
			val expectedHealthyMask = CORE_6T_MASK and (1 shl IkDefaults.IMU_L_SHIN).inv()
			assertEquals(
				0,
				otpe.svfUsableSlotMask and (1 shl IkDefaults.IMU_L_SHIN),
				"OTPE must clear L_SHIN bit in svfUsableSlotMask under $deadStatus",
			)
			assertEquals(
				expectedHealthyMask,
				otpe.svfUsableSlotMask and CORE_6T_MASK,
				"OTPE must preserve all 5 healthy core slots in svfUsableSlotMask under $deadStatus",
			)

			// 4. resetTrackersMounting must NOT be deadlocked by offline L_SHIN having needReset=true
			//    and must skip offline L_SHIN while still mounting live R_SHIN
			val qMountProbe = eulerYzxDeg(pitchDeg = 25.0, yawDeg = 0.0, rollDeg = 25.0)
			rShin.resetsHandler.clearMounting()
			lShin.resetsHandler.clearMounting()
			rShin.setRotation(qMountProbe)
			lShin.setRotation(qMountProbe)
			val rShinMountBefore = rShin.resetsHandler.mountRotFix
			val lShinMountBefore = lShin.resetsHandler.mountRotFix
			rShin.needReset = false
			skel.resetTrackersMounting("junit_offline_lshin", emptyList())
			assertEquals(lShinMountBefore, lShin.resetsHandler.mountRotFix, "Offline $deadStatus L_SHIN must be skipped by resetTrackersMounting")
			assertNotEquals(rShinMountBefore, rShin.resetsHandler.mountRotFix, "Live R_SHIN must be mounted and not deadlocked by offline L_SHIN")
			rShin.resetsHandler.clearMounting()
			lShin.needReset = false
		}
	}

	// =========================================================================
	// Pillar 6: Optical 6-DoF Tracker Isolation (Vive / Tundra Mixed with Slimes)
	// =========================================================================

	@Test
	fun pillar6_mixedOptical6DofIsolation_ahrOmeK9SeatedDriftBgRefMountAndSessionShift() {
		// Rig M1: Optical 6-DoF Vive HIP + SlimeVR physical IMUs on CHEST & 4 legs
		val head = makeHmd(110)
		val viveHip = makeOptical6Dof(111, TrackerPosition.HIP, "vive_tracker_hip", "Vive Hip")
		val slimeChest = makePhysicalImu(112, TrackerPosition.CHEST, imuType = IMUType.BNO085)
		val slimeLTh = makePhysicalImu(113, TrackerPosition.LEFT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeRTh = makePhysicalImu(114, TrackerPosition.RIGHT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeLSh = makePhysicalImu(115, TrackerPosition.LEFT_LOWER_LEG, imuType = IMUType.BNO085)
		val slimeRSh = makePhysicalImu(116, TrackerPosition.RIGHT_LOWER_LEG, imuType = IMUType.BNO085)
		val m1Trackers = listOf(head, viveHip, slimeChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh)

		assertTrue(IkDefaults.isExternal6DofOptical(viveHip))
		assertFalse(IkDefaults.isPhysicalImuWithAccel(viveHip))
		assertFalse(IkDefaults.isExternal6DofOptical(slimeChest))
		assertTrue(IkDefaults.isPhysicalImuWithAccel(slimeChest))

		val skelM1 = makeSkeleton(m1Trackers)
		val mgrM1 = skelM1.ikHeadingManager
		val ahrM1 = mgrM1.autoHeading

		// 1. AHR: mixed rig is supported, all-optical rig is rejected, optical HIP downstream yaw pinned to 0.0 deg
		assertTrue(ahrM1.hasRequiredTrackers(skelM1), "Mixed optical+IMU rig must be supported by AHR")
		val allOpticalTrackers = listOf(head) +
			CORE_6T_POSITIONS.mapIndexed { i, p ->
				makeOptical6Dof(120 + i, p, "vive_opt_$i")
			}
		val skelAllOpt = makeSkeleton(allOpticalTrackers)
		assertFalse(
			skelAllOpt.ikHeadingManager.autoHeading.hasRequiredTrackers(skelAllOpt),
			"All-optical 6T rig (0 physical IMUs) must not activate AHR",
		)

		// Run live preUpdatePose ticks so AHR learns optical6DofMask (bit 0 = HIP)
		var nowNs = 30_000_000_000L
		val dtNs = 5_000_000L
		for (step in 0 until 80) {
			setLastDataTickNs(head, nowNs)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, nowNs) }
			skelM1.updatePose()
			nowNs += dtNs
		}
		assertNotEquals(0, ahrM1.optical6DofMask and (1 shl IkDefaults.IMU_HIP), "AHR must detect optical HIP bit")
		// Even if an upstream write attempts a yaw offset, recompute / apply pins optical HIP strictly to 0.0 deg
		setAhrAppliedYawForTest(ahrM1, IkDefaults.IMU_HIP, 25.0)
		setAhrAppliedYawForTest(ahrM1, IkDefaults.IMU_CHEST, 15.0)
		// Trigger recomputeCombinedAppliedLocked via applyBackgroundDelta / reset check and verify applyDownstream ignores optical HIP
		val hipYawBefore = yawOfDeg(skelM1.hipBone.getGlobalRotation())
		ahrM1.applyDownstreamToSkeleton(skelM1)
		val hipYawAfter = yawOfDeg(skelM1.hipBone.getGlobalRotation())
		assertEquals(
			hipYawBefore,
			hipYawAfter,
			1e-4,
			"AHR applyDownstreamToSkeleton must pin optical HIP yaw delta to 0.0 deg",
		)
		assertEquals(
			0f,
			mgrM1.getDownstreamYawRadForTracker(viveHip),
			1e-6f,
			"IkHeadingManager must report 0.0 rad downstream yaw for optical HIP",
		)

		// 2. K9: violent impulse on optical HIP must NEVER damp or reduce weight of optical HIP
		val k9 = HighDisturbanceTrackerFilter()
		for (step in 0 until 120) {
			val t = step * 0.005
			val qOpt = if (step >= 60) eulerYzxDeg(30.0 * sin(2.0 * PI * 9.0 * t), 0.0, 0.0) else Quaternion.IDENTITY
			viveHip.setRotation(qOpt)
			viveHip.setAcceleration(Vector3.NULL)
			setLastDataTickNs(head, nowNs)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, nowNs) }
			k9.update(skelM1, null, null, nowNs)
			nowNs += dtNs
		}
		assertFalse(k9.isSlotDamped(IkDefaults.IMU_HIP), "K9 must NEVER damp optical 6-DoF HIP")
		assertEquals(1.0, k9.getSlotWeight(IkDefaults.IMU_HIP), 1e-6, "K9 weight for optical HIP must remain 1.0")

		// 3. SeatedLyingDriftEstimator: optical HIP stays 0.0 AND M1 (Vive HIP) walking veto falls back to CHEST
		val optHipMask = 1 shl IkDefaults.IMU_HIP
		val fresh9 = BooleanArray(9) { true }
		val adjUpY9 = DoubleArray(9) { 1.0 }
		val curApp9 = DoubleArray(9)
		val outDeltaQuiet = DoubleArray(9)
		val outDeltaWalk = DoubleArray(9)

		fun runSeatedScenario(chestAccNorm: Double, outDelta: DoubleArray): SeatedLyingDriftEstimator {
			val sd = SeatedLyingDriftEstimator()
			val rawQx = DoubleArray(9)
			val rawQy = DoubleArray(9)
			val rawQz = DoubleArray(9)
			val rawQw = DoubleArray(9) { 1.0 }
			val adjYaw9 = DoubleArray(9)
			// Seed strong prior drift on HIP (slot 0) and L_THIGH (slot 3) to verify optical HIP ignores it
			val obs = DoubleArray(9) { k -> if (k == 0 || k == IkDefaults.IMU_L_THIGH) -15.0 else 0.0 }
			val maskObs = BooleanArray(9) { k -> k in intArrayOf(0, 2, 3, 4, 5, 6) }
			val nodeInfo = DoubleArray(9) { 100.0 }
			sd.feedSvfAnchors(
				svfCorObsDeg = obs,
				svfMaskObs = maskObs,
				svfNodeInfo = nodeInfo,
				svfChInfo = 100.0,
				minEdgeInfo = 10.0,
				dropWaist = true,
				dropLeftArm = true,
				dropRightArm = true,
				opticalSlotMask = optHipMask,
			)
			// Keep optical HIP accel at 0.0, L_THIGH quiet at 0.05 m/s^2, and vary physical CHEST (M1 fallback source)
			val acc9 = DoubleArray(9) { k ->
				when (k) {
					IkDefaults.IMU_HIP -> 0.0
					IkDefaults.IMU_CHEST -> chestAccNorm
					IkDefaults.IMU_L_THIGH -> 0.05
					else -> 0.05
				}
			}
			for (step in 0 until 450) {
				// Realistic physical yaw drift on quiet L_THIGH (0.0667 deg/s = 4.0 deg/min < BLK_MAX_WY_ABS_DPM)
				val yawDeg = (4.0 / 60.0) * (step * 0.04)
				val q = yawQuatDeg(yawDeg)
				val thSlot = IkDefaults.IMU_L_THIGH
				rawQx[thSlot] = q.x.toDouble()
				rawQy[thSlot] = q.y.toDouble()
				rawQz[thSlot] = q.z.toDouble()
				rawQw[thSlot] = q.w.toDouble()
				adjYaw9[thSlot] = yawDeg
				sd.stepTick(
					dtS = 0.04,
					seatedPosture = true,
					hasWaist = false,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = rawQx,
					rawQy = rawQy,
					rawQz = rawQz,
					rawQw = rawQw,
					accNormMps2 = acc9,
					freshMask = fresh9,
					adjYawDeg = adjYaw9,
					adjUpY = adjUpY9,
					curAppliedYawDeg = curApp9,
					outDeltaAppliedDeg = outDelta,
					opticalSlotMask = optHipMask,
				)
			}
			return sd
		}

		val sdQuiet = runSeatedScenario(chestAccNorm = 0.05, outDelta = outDeltaQuiet)
		val sdWalk = runSeatedScenario(chestAccNorm = 4.5, outDelta = outDeltaWalk)
		assertEquals(0.0, outDeltaQuiet[IkDefaults.IMU_HIP], 1e-9, "SeatedDrift must never output delta on optical HIP")
		assertEquals(0.0, sdQuiet.latestTelemetry.estDriftDpm[IkDefaults.IMU_HIP], 1e-9, "SeatedDrift must keep optical HIP drift at 0")
		// M1 fallback: quiet CHEST allows seated blk5 admission on quiet physical L_THIGH, while walking CHEST accel (4.5 m/s^2)
		// vetoes L_THIGH seated updates even though optical HIP accel is 0.0 and L_THIGH itself is quiet (0.05 m/s^2)!
		assertTrue(
			sdQuiet.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH] > 0L,
			"Quiet M1 rig must admit blk5 seated updates on quiet physical L_THIGH (got ${sdQuiet.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH]})",
		)
		assertEquals(
			0L,
			sdWalk.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH],
			"M1 walking veto via physical CHEST fallback must block quiet L_THIGH blk5 seated updates during walking",
		)

		// 4. OME M2 fallback (Vive CHEST): optical CHEST keeps mHat == 0.0 while svfBand accel falls back to physical HIP
		val viveChest = makeOptical6Dof(130, TrackerPosition.CHEST, "vive_tracker_chest", "Vive Chest")
		val slimeHip = makePhysicalImu(131, TrackerPosition.HIP, imuType = IMUType.BNO085)
		val skelM2 = makeSkeleton(listOf(head, slimeHip, viveChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh))
		val ome = OnlineMountingEstimator()
		var tOmeNs = 40_000_000_000L
		for (step in 0 until 200) {
			val t = step * 0.01
			head.position = Vector3((0.15 * sin(2.0 * PI * 0.8 * t)).toFloat(), 1.65f, (0.3 * t).toFloat())
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tOmeNs)
			viveChest.setRotation(Quaternion.IDENTITY)
			viveChest.setAcceleration(Vector3.NULL) // Optical tracker has 0 accel!
			setLastDataTickNs(viveChest, tOmeNs)
			// Physical HIP supplies lively horizontal walking acceleration (M2 fallback source)
			slimeHip.setRotation(Quaternion.IDENTITY)
			slimeHip.setAcceleration(Vector3((2.2 * sin(2.0 * PI * 1.4 * t)).toFloat(), 0f, (2.5 * cos(2.0 * PI * 1.4 * t)).toFloat()))
			setLastDataTickNs(slimeHip, tOmeNs)
			for (leg in listOf(slimeLTh, slimeRTh, slimeLSh, slimeRSh)) {
				leg.setRotation(Quaternion.IDENTITY)
				leg.setAcceleration(Vector3.NULL)
				setLastDataTickNs(leg, tOmeNs)
			}
			ome.ingestFromSkeleton(skelM2, tOmeNs)
			tOmeNs += 10_000_000L
		}
		assertEquals(0.0, readOmeMHat(ome, IkDefaults.IMU_CHEST), 1e-9, "OME must keep optical CHEST mount delta at 0.0")
		assertTrue(
			readOmeAcChXzEma(ome) > 0.3,
			"OME M2 fallback must pull svfBand accel from physical HIP when CHEST is optical (got acChXzEma=${readOmeAcChXzEma(ome)})",
		)

		// 5. BgRef: ingest from M1 mixed rig zeros optical HIP result slot
		val bgRef = BackgroundReferenceEstimator(startBackgroundWorker = false)
		var tBgNs = 50_000_000_000L
		viveHip.setRotation(Quaternion.IDENTITY)
		for (step in 0 until 400) {
			val t = step * 0.01
			head.position = Vector3((0.1 * sin(t)).toFloat(), 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tBgNs)
			m1Trackers.drop(1).forEach {
				it.setRotation(Quaternion.IDENTITY)
				it.setAcceleration(Vector3.NULL)
				setLastDataTickNs(it, tBgNs)
			}
			bgRef.ingestFromSkeleton(skelM1, tBgNs)
			tBgNs += 10_000_000L
		}
		bgRef.solveOnceForTest()
		val bgSnap = bgRef.getLatestResult()
		assertEquals(0.0, bgSnap.psiBgDeg[IkDefaults.IMU_HIP], 1e-9, "BgRef must zero psiBgDeg on optical HIP")
		assertEquals(0.0, bgSnap.mBgDeg[IkDefaults.IMU_HIP], 1e-9, "BgRef must zero mBgDeg on optical HIP")
		assertEquals(0.0, bgSnap.mountFisher[IkDefaults.IMU_HIP], 1e-9, "BgRef must zero mountFisher on optical HIP")

		// 6. ContinuousMountingCalibrator: never writes mount/reset mutations to optical HIP
		val optHipHeadingBefore = viveHip.resetsHandler.getWorldHeadingFix()
		val optHipMountBefore = viveHip.resetsHandler.mountRotFix
		val confAll = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS) { true }
		val dummyOutcome = ContinuousMountingCalibrator.SolveOutcome(
			valid = true,
			standLocked = true,
			qRawStand = Array(ContinuousMountingCalibrator.NUM_TRACKERS) { Quaternion.IDENTITY },
			hmdYawStandRad = 0.0,
			phiRad = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 0.8 },
			peakTiltDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 55.0 },
			planarity = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 25.0 },
			confident = confAll,
			connected = confAll,
			mermaidRefined = false,
			mermaidDeltaDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS),
			walkFwdSamples = 0,
			result = ContinuousMountingCalibrator.MountingResult(6, 6, emptyList(), false, "ok"),
		)
		ContinuousMountingCalibrator.applyOutcomeToSkeleton(dummyOutcome, skelM1)
		assertTrue(quatAngleDeg(viveHip.resetsHandler.getWorldHeadingFix(), optHipHeadingBefore) < 1e-5, "ContinuousMounting must not mutate optical HIP heading")
		assertTrue(quatAngleDeg(viveHip.resetsHandler.mountRotFix, optHipMountBefore) < 1e-5, "ContinuousMounting must not mutate optical HIP mountRotFix")

		// 7. SessionShiftDetector: optical HIP slot ignored even under 50 deg rotation shift
		val shiftDet = SessionShiftDetector()
		var tShNs = 60_000_000_000L
		val guardClean = HmdRecenterGuard()
		// Baseline still window
		for (step in 0 until 80) {
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tShNs)
			viveHip.setRotation(Quaternion.IDENTITY)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, tShNs) }
			shiftDet.ingestFromSkeleton(skelM1, tShNs, guardClean)
			tShNs += 20_000_000L
		}
		// Rotate ONLY optical HIP by 50 deg -> must never trigger shift detection on optical slot
		viveHip.setRotation(eulerYzxDeg(pitchDeg = 0.0, yawDeg = 50.0, rollDeg = 40.0))
		for (step in 0 until 120) {
			setLastDataTickNs(head, tShNs)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, tShNs) }
			shiftDet.ingestFromSkeleton(skelM1, tShNs, guardClean)
			tShNs += 20_000_000L
		}
		val shiftSnap = shiftDet.evaluateWindowNow()
		assertFalse(
			shiftSnap.shiftDetected,
			"SessionShiftDetector must NEVER alert on optical 6-DoF HIP rotation (cue=${shiftSnap.dominantCue})",
		)
	}

	@Test
	fun pillar6_mixedOpticalViveHip_physicsProportionsCaptureAndSolveCleanWithoutStrapCorruption() {
		// Rig M1: Optical 6-DoF Vive HIP (zero IMU accel) + 5 physical SlimeVR IMUs with live accel
		val head = makeHmd(132)
		val viveHip = makeOptical6Dof(133, TrackerPosition.HIP, "vive_tracker_hip_prop", "Vive Hip")
		val slimeChest = makePhysicalImu(134, TrackerPosition.CHEST, imuType = IMUType.BNO085)
		val slimeLTh = makePhysicalImu(135, TrackerPosition.LEFT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeRTh = makePhysicalImu(136, TrackerPosition.RIGHT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeLSh = makePhysicalImu(137, TrackerPosition.LEFT_LOWER_LEG, imuType = IMUType.BNO085)
		val slimeRSh = makePhysicalImu(138, TrackerPosition.RIGHT_LOWER_LEG, imuType = IMUType.BNO085)
		val bodyTrackers = listOf(viveHip, slimeChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh)
		val skelM1 = makeSkeleton(listOf(head) + bodyTrackers)

		val headShift = STD_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val neckLen = STD_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lCh = STD_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble() +
			STD_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
		val lWa = STD_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lHi = STD_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lTh = STD_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lSn = STD_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()

		val n = 600 // 12.0 s @ 50 Hz
		val dt = 0.02
		val dtNs = 20_000_000L

		fun boneStateAt(t: Double): Pair<Array<Quaternion>, Array<Vector3>> {
			val torsoPitch: Double
			val thPitch: Double
			val shPitch: Double
			when {
				t < 2.0 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 5.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 2.0) / 3.0))
					torsoPitch = -35.0 * s
					thPitch = 60.0 * s
					shPitch = -25.0 * s
				}

				t < 5.5 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 8.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 5.5) / 2.5))
					torsoPitch = -55.0 * s
					thPitch = 8.0 * s
					shPitch = -5.0 * s
				}

				t < 8.5 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 11.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 2.5))
					torsoPitch = -35.0 * s
					thPitch = 60.0 * s
					shPitch = -25.0 * s
				}

				else -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}
			}
			val qTorso = eulerYzxDeg(pitchDeg = torsoPitch, yawDeg = 0.0, rollDeg = 0.0)
			val qTh = eulerYzxDeg(pitchDeg = thPitch, yawDeg = 0.0, rollDeg = 0.0)
			val qSh = eulerYzxDeg(pitchDeg = shPitch, yawDeg = 0.0, rollDeg = 0.0)

			val uSh = qSh.sandwich(Vector3.POS_Y)
			val uTh = qTh.sandwich(Vector3.POS_Y)
			val uTo = qTorso.sandwich(Vector3.POS_Y)

			val pKnee = uSh * lSn.toFloat()
			val pHip = pKnee + uTh * lTh.toFloat()
			val pChestBase = pHip + uTo * (lHi + lWa).toFloat()
			val pNeck = pChestBase + uTo * lCh.toFloat()
			val pHmd = pNeck + Vector3(0f, neckLen.toFloat(), (-headShift).toFloat())

			val pMidSh = uSh * (0.5 * lSn).toFloat()
			val pMidTh = pKnee + uTh * (0.5 * lTh).toFloat()
			val pMidCh = pChestBase + uTo * (0.5 * lCh).toFloat()

			val quats = arrayOf(qTorso, qTorso, qTh, qTh, qSh, qSh)
			val positions = arrayOf(pHmd, pMidCh, pMidTh, pMidTh, pMidSh, pMidSh)
			return Pair(quats, positions)
		}

		val states = Array(n) { i -> boneStateAt(i * dt) }
		val cal = PhysicsProportionsCalibrator()
		cal.startCapture()
		var nowNs = 70_000_000_000L
		for (i in 0 until n) {
			val (quats, posCur) = states[i]
			val posPrev = states[max(0, i - 1)].second
			val posNext = states[min(n - 1, i + 1)].second
			val invDt2 = (1.0 / (dt * dt)).toFloat()

			head.position = posCur[0]
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)

			for (b in bodyTrackers.indices) {
				val tr = bodyTrackers[b]
				val qRaw = quats[b]
				tr.setRotation(qRaw)
				if (tr === viveHip) {
					tr.setAcceleration(Vector3.NULL)
				} else {
					val aWorld = (posNext[b] - posCur[b] * 2f + posPrev[b]) * invDt2
					val aSens = qRaw.inv().sandwich(aWorld)
					tr.setAcceleration(aSens)
				}
				setLastDataTickNs(tr, nowNs)
			}
			cal.captureTickFromSkeleton(skelM1, nowNs)
			nowNs += dtNs
		}

		val prop = cal.stopAndSolve(skelM1.humanPoseManager, yFloorM = 0.0)
		assertTrue(
			prop.ok,
			"Mixed-optical Vive HIP + 5 SlimeVR IMUs must solve cleanly without failing planted bouts: ${prop.message}",
		)
		assertTrue(prop.mountingAvailable, "Mixed-optical rig must solve SmartStand mounting cleanly")
		assertTrue(
			prop.swapCandidates.isEmpty(),
			"Zeroed optical HIP accel must not pollute assigned swap detection (got ${prop.swapCandidates})",
		)

		val warm = prop.solvedStrapWarmStart
		assertNotNull(warm, "Physical IMU edges must still emit strap warm-start map")
		val warmMap = warm!!
		assertTrue(warmMap.containsKey("L_TH->L_SH"), "Physical L_TH->L_SH edge must be present in warm-start")
		assertTrue(warmMap.containsKey("R_TH->R_SH"), "Physical R_TH->R_SH edge must be present in warm-start")

		val offs = prop.proposedMeters
		val expectedCold = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = offs[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = offs[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = offs[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = STD_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			upperLegLen = offs[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = offs[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = STD_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = offs[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = STD_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val hipEdges = listOf(
			"HIP->L_TH" to 2,
			"HIP->R_TH" to 3,
			"HIP->CHEST" to IkDefaults.EDGE_HIP_CHEST_DIRECT,
		)
		for ((edgeName, edgeIdx) in hipEdges) {
			val solvedU = warmMap[edgeName]
			if (solvedU != null) {
				val coldU = expectedCold[edgeIdx]
				var maxDiff = 0.0
				for (c in 0 until 6) {
					val d = abs(solvedU[c] - coldU[c])
					if (d > maxDiff) maxDiff = d
				}
				assertTrue(
					maxDiff < 1e-3,
					"Optical-adjacent edge $edgeName must stay on cold prior without fitting fake zero accel (maxDiff=$maxDiff m)",
				)
			}
		}
	}

	@Test
	fun pillar6_highRateRecorderResolveFallbackController_blocksVivePucksAllowsControllers() {
		val head = makeHmd(140)
		val skel = makeSkeleton(listOf(head))

		val viveFoot = makeOptical6Dof(141, null, "HTC Vive Tracker Left Foot", "Vive Tracker Left Foot")
		val tundraWaist = makeOptical6Dof(142, null, "Tundra Tracker LHR-12345678", "Tundra Waist")
		val vivePuckLeft = makeOptical6Dof(143, null, "vive_tracker_left", "LHR-AABBCCDD")
		val steamCtrlLeft = makeOptical6Dof(144, null, "steam_ctrl_left", "SteamVR Left Controller")
		val steamCtrlRight = makeOptical6Dof(145, null, "steam_ctrl_right", "SteamVR Right Controller")

		val onlyPucks = listOf(head, viveFoot, tundraWaist, vivePuckLeft)
		assertNull(
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = true, allTrackersOverride = onlyPucks),
			"resolveControllerTracker must strictly block Vive/Tundra foot and puck names",
		)
		assertNull(
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = false, allTrackersOverride = onlyPucks),
			"resolveControllerTracker must strictly block Vive/Tundra foot and puck names for right hand",
		)

		val withControllers = listOf(head, viveFoot, tundraWaist, vivePuckLeft, steamCtrlLeft, steamCtrlRight)
		assertSame(
			steamCtrlLeft,
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = true, allTrackersOverride = withControllers),
			"resolveControllerTracker must resolve steam_ctrl_left while ignoring Vive/Tundra pucks",
		)
		assertSame(
			steamCtrlRight,
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = false, allTrackersOverride = withControllers),
			"resolveControllerTracker must resolve steam_ctrl_right while ignoring Vive/Tundra pucks",
		)
	}

	// =========================================================================
	// Pillar 7: Drop-In #5 Calibration Cliff Cleanups
	// =========================================================================

	@Test
	fun pillar7_physicsProportionsSolveHeadNeckClean_retainsCalmHeadTurnRejectsWalking() {
		val n = 250 // 5.0 s @ 50 Hz (1.0 s upright stand + 4.0 s head turns)
		val dt = 0.02
		val trueNeck = 0.095
		val trueHeadShift = 0.135
		val defaultNeck = STD_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val defaultHeadShift = STD_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val pNeckY = 1.55
		val hpm = HumanPoseManager(emptyList(), STD_OFFSETS)
		val rTmp = DoubleArray(9)

		fun runCase(walkVelX: Double, walkingTorsoMotion: Boolean): Pair<PhysicsProportionsCalibrator.CalibrationProposal, Double> {
			val cal = PhysicsProportionsCalibrator()
			cal.startCapture()
			val tSec = DoubleArray(n) { it * dt }
			val ph = DoubleArray(n * 3)
			val qRaw = FloatArray(9 * 4)
			val aRaw = FloatArray(9 * 3)
			for (i in 0 until n) {
				val t = tSec[i]
				val active = t >= 1.0
				val tAct = if (active) (t - 1.0) else 0.0
				// ~126 deg/s peak yaw turn (amp=42 deg at 0.48 Hz) + gentle pitch nod
				val yawDeg = if (active) 42.0 * sin(2.0 * PI * 0.48 * tAct) else 0.0
				val pitchDeg = if (active) 18.0 * sin(2.0 * PI * 0.35 * tAct + 0.5) else 0.0
				val qh = eulerYzxDeg(pitchDeg = pitchDeg, yawDeg = yawDeg, rollDeg = 0.0)
				IkMath.quatToMat3(qh, rTmp, 0)
				val pNeckX = if (active) walkVelX * tAct else 0.0
				val px = pNeckX + trueNeck * rTmp[1] - trueHeadShift * rTmp[2]
				val py = pNeckY + trueNeck * rTmp[4] - trueHeadShift * rTmp[5]
				val pz = trueNeck * rTmp[7] - trueHeadShift * rTmp[8]
				ph[i * 3 + 0] = px
				ph[i * 3 + 1] = py
				ph[i * 3 + 2] = pz

				val torsoYawDeg = if (active && walkingTorsoMotion) 7.0 * sin(2.0 * PI * 0.9 * tAct) else 0.0
				val torsoRollDeg = if (active && walkingTorsoMotion) 5.0 * cos(2.0 * PI * 0.9 * tAct) else 0.0
				val qTorso = eulerYzxDeg(pitchDeg = 0.0, yawDeg = torsoYawDeg, rollDeg = torsoRollDeg)
				val walkAccY = if (active && walkingTorsoMotion) (1.6 * sin(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				val walkAccX = if (active && walkingTorsoMotion) (0.9 * cos(2.0 * PI * 1.8 * tAct)).toFloat() else 0f
				for (k in 0 until 9) {
					val qk = if (k == 0 || k == 2) qTorso else Quaternion.IDENTITY
					qRaw[k * 4 + 0] = qk.x
					qRaw[k * 4 + 1] = qk.y
					qRaw[k * 4 + 2] = qk.z
					qRaw[k * 4 + 3] = qk.w
					if (k == 0 || k == 2) {
						aRaw[k * 3 + 0] = walkAccX
						aRaw[k * 3 + 1] = walkAccY
						aRaw[k * 3 + 2] = 0f
					} else {
						aRaw[k * 3 + 0] = 0f
						aRaw[k * 3 + 1] = 0f
						aRaw[k * 3 + 2] = 0f
					}
				}
				cal.addDirectSampleV2(
					tS = t,
					connectedMask = CORE_6T_MASK,
					phX = px,
					phY = py,
					phZ = pz,
					qH = qh,
					qRaw9x4 = qRaw,
					aRaw9x3 = aRaw,
				)
			}
			var peakRawHmdSpeed = 0.0
			for (i in 4 until n - 4) {
				val dx = ph[(i + 4) * 3 + 0] - ph[(i - 4) * 3 + 0]
				val dz = ph[(i + 4) * 3 + 2] - ph[(i - 4) * 3 + 2]
				val spd = hypot(dx, dz) / (tSec[i + 4] - tSec[i - 4])
				if (spd > peakRawHmdSpeed) peakRawHmdSpeed = spd
			}
			val prop = cal.stopAndSolve(hpm, yFloorM = 0.0)
			return Pair(prop, peakRawHmdSpeed)
		}

		// Case 1: Calm head turn (p_neck stationary, raw HMD speed peaks > 0.20 m/s!)
		val (propCalm, peakRawHmdSpeed) = runCase(walkVelX = 0.0, walkingTorsoMotion = false)
		assertTrue(
			peakRawHmdSpeed > 0.20,
			"Synthetic calm head turn must exceed 0.20 m/s raw HMD speed (got $peakRawHmdSpeed m/s)",
		)
		assertTrue(propCalm.ok, "Calm head turn solve must succeed: ${propCalm.message}")
		assertTrue(propCalm.headTurnFrames >= 80, "Calm ~126 deg/s head turn must retain frames (nUsed=${propCalm.headTurnFrames})")
		val solvedNeck = propCalm.proposedMeters[SkeletonConfigOffsets.NECK]!!.toDouble()
		val solvedHeadShift = propCalm.proposedMeters[SkeletonConfigOffsets.HEAD]!!.toDouble()
		assertTrue(
			abs(solvedNeck - trueNeck) < 0.015,
			"Solved neck length ($solvedNeck m) must match truth ($trueNeck m) within 1.5 cm",
		)
		assertTrue(
			abs(solvedHeadShift - trueHeadShift) < 0.015,
			"Solved head shift ($solvedHeadShift m) must match truth ($trueHeadShift m) within 1.5 cm",
		)

		// Case 2: Walking translation (0.55 m/s + torso stride sway/bounce) -> body stillness gate rejects walking
		val (propWalk, _) = runCase(walkVelX = 0.55, walkingTorsoMotion = true)
		assertTrue(propWalk.ok, "Walking capture must still return valid Bayesian MAP proposal: ${propWalk.message}")
		assertTrue(
			propWalk.headTurnFrames <= 10,
			"Walking translation must be rejected by body-stillness R1 gate (got headTurnFrames=${propWalk.headTurnFrames})",
		)
		val walkNeck = propWalk.proposedMeters[SkeletonConfigOffsets.NECK]!!.toDouble()
		val walkHeadShift = propWalk.proposedMeters[SkeletonConfigOffsets.HEAD]!!.toDouble()
		assertTrue(
			abs(walkNeck - defaultNeck) < 0.015,
			"Walking capture must keep neck near prior ($defaultNeck m), got $walkNeck m",
		)
		assertTrue(
			abs(walkHeadShift - defaultHeadShift) < 0.015,
			"Walking capture must keep headShift near prior ($defaultHeadShift m), got $walkHeadShift m",
		)
	}

	@Test
	fun pillar7_continuousMountingSquatToSitTransitCorridorRecoversAndPureChairSitRejects() {
		// Known non-zero mounting phi angles on 6T slots (HIP, CHEST, L_THIGH, R_THIGH, L_SHIN, R_SHIN)
		// Convention from TrackerResetsHandler.applyContinuousMountingFromStand:
		//   qAdj(t) = Ry(hmdYawStand + phi) * qRaw(t) * qRawStand.inv() * Ry(-phi)
		// Therefore synthetic IMU raw quaternion is qRaw(t) = Ry(-phi) * qBone(t) * qPcbMount.
		val trueMountDeg = doubleArrayOf(
			35.0, // 0 HIP
			0.0, // 1 WAIST (absent in 6T)
			-30.0, // 2 CHEST
			85.0, // 3 L_THIGH
			-65.0, // 4 R_THIGH
			45.0, // 5 L_SHIN
			-80.0, // 6 R_SHIN
			0.0, // 7 L_UA
			0.0, // 8 R_UA
		)
		val qImuWorld = Array(9) { k -> yawQuatDeg(-trueMountDeg[k]) }
		val qPcbMount = Array(9) { k -> eulerYzxDeg(pitchDeg = 4.0, yawDeg = (k * 37.0) - 90.0, rollDeg = -3.0) }
		val connCopy = BooleanArray(9) { k -> (CORE_6T_MASK and (1 shl k)) != 0 }
		val armsCopy = Array(9) { ArmsResetModes.BACK }

		fun runBatch(
			n: Int,
			dt: Double,
			// (hmdPos3, pitchDeg9, thighSplayYawDeg, headYawDeg)
			poseAt: (t: Double) -> Pair<Pair<DoubleArray, DoubleArray>, Pair<Double, Double>>,
		): ContinuousMountingCalibrator.SolveOutcome {
			val tSec = DoubleArray(n) { it * dt }
			val connMask = IntArray(n) { CORE_6T_MASK }
			val qRaw = FloatArray(n * 36)
			val aRaw = FloatArray(n * 27)
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			for (i in 0 until n) {
				val (hp, yh) = poseAt(tSec[i])
				val (hmdP, pitch9) = hp
				val (thighSplayYaw, hYaw) = yh
				hmdPos[i * 3 + 0] = hmdP[0].toFloat()
				hmdPos[i * 3 + 1] = hmdP[1].toFloat()
				hmdPos[i * 3 + 2] = hmdP[2].toFloat()
				val qh = yawQuatDeg(hYaw)
				hmdRot[i * 4 + 0] = qh.x
				hmdRot[i * 4 + 1] = qh.y
				hmdRot[i * 4 + 2] = qh.z
				hmdRot[i * 4 + 3] = qh.w
				for (k in 0 until 9) {
					if (!connCopy[k]) continue
					// World bone pitches around +X; optional seated knee-splay yaw rotates thighs off-plane when > 85 deg
					val boneYaw = if (k == 3 || k == 4) hYaw + thighSplayYaw else hYaw
					val qBone = (yawQuatDeg(boneYaw) * eulerYzxDeg(pitchDeg = pitch9[k], yawDeg = 0.0, rollDeg = 0.0)).unit()
					val qr = (qImuWorld[k] * qBone * qPcbMount[k]).unit()
					val qo = (i * 9 + k) * 4
					qRaw[qo + 0] = qr.x
					qRaw[qo + 1] = qr.y
					qRaw[qo + 2] = qr.z
					qRaw[qo + 3] = qr.w
				}
			}
			return ContinuousMountingCalibrator.solveBatchWithSmartStand(
				nTotal = n,
				tSec = tSec,
				connMask = connMask,
				qRaw = qRaw,
				aRaw = aRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connCopy = connCopy,
				armsCopy = armsCopy,
			)
		}

		// Case 1: Squat -> Sit bout (epPk = 105 deg > 92 deg) with lateral knee splay ONLY during the seated
		// hold (> 85 deg) so global Stage-1 planarity fails (< 3.0) and Drop-In #5's [12..70 deg] upright-shin
		// sagittal transit corridor must isolate the clean descent/ascent and recover phiRad accurately.
		val lHead = ContinuousMountingCalibrator.DEFAULT_HEAD_SHIFT_M
		val lNeck = ContinuousMountingCalibrator.DEFAULT_NECK_LENGTH_M
		val lSpine =
			ContinuousMountingCalibrator.DEFAULT_HIP_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_WAIST_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_CHEST_LEN_M +
				ContinuousMountingCalibrator.DEFAULT_UPPER_CHEST_LEN_M
		val lTh = ContinuousMountingCalibrator.DEFAULT_UPPER_LEG_LEN_M
		val lLleg = ContinuousMountingCalibrator.DEFAULT_LOWER_LEG_LEN_M
		val hAnk = 0.125 * lLleg
		val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
		val yFloor = 1.65 - (hAnk + lTi + lTh + lSpine + lNeck)

		val dt = 0.02
		val nSquatSit = 750 // 15.0 s @ 50 Hz
		val outcomeSquatSit = runBatch(nSquatSit, dt) { t ->
			// 0.0..3.0 s: upright stand (y = 1.65 m)
			// 3.0..5.5 s: smooth sagittal descent 0 -> 60 -> 105 deg (transit 12..70 deg clean & upright shins)
			// 5.5..9.5 s: seated hold at 105 deg with +/-65 deg lateral knee splay (breaks global planarity)
			// 9.5..12.0 s: stand back up 105 -> 60 -> 0 deg (clean sagittal transit)
			// 12.0..15.0 s: upright stand
			val thPitch: Double
			val shPitch: Double
			val torsoPitch: Double
			var splayYaw = 0.0
			when {
				t < 3.0 -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}

				t < 5.5 -> {
					val u = (t - 3.0) / 2.5
					thPitch = 105.0 * u
					shPitch = -28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -22.0 * sin(PI * min(1.0, u))
				}

				t < 9.5 -> {
					thPitch = 105.0
					shPitch = -5.0
					torsoPitch = -8.0
					splayYaw = 65.0 * sin(2.0 * PI * 0.75 * (t - 5.5))
				}

				t < 12.0 -> {
					val u = 1.0 - (t - 9.5) / 2.5
					thPitch = 105.0 * u
					shPitch = -28.0 * sin(PI * min(1.0, u * 1.2))
					torsoPitch = -22.0 * sin(PI * min(1.0, u))
				}

				else -> {
					thPitch = 0.0
					shPitch = 0.0
					torsoPitch = 0.0
				}
			}
			val torRad = torsoPitch * DEG_TO_RAD
			val thRad = thPitch * DEG_TO_RAD
			val shRad = shPitch * DEG_TO_RAD
			val hmdY = yFloor + hAnk + lTi * cos(shRad) + lTh * cos(thRad) + lSpine * cos(torRad) + lNeck
			val hmdZ = lTi * sin(shRad) + lTh * sin(thRad) + lSpine * sin(torRad) - lHead
			val p9 = doubleArrayOf(torsoPitch, 0.0, torsoPitch, thPitch, thPitch, shPitch, shPitch, 0.0, 0.0)
			Pair(Pair(doubleArrayOf(0.0, hmdY, hmdZ), p9), Pair(splayYaw, 0.0))
		}

		assertTrue(outcomeSquatSit.valid, "Squat-to-sit bout with [12..70 deg] transit corridor must solve validly")
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_L_THIGH],
			"L_THIGH must recover via [12..70 deg] sagittal transit corridor when epPk = 105 deg > 92 deg",
		)
		assertTrue(
			outcomeSquatSit.confident[IkDefaults.IMU_R_THIGH],
			"R_THIGH must recover via [12..70 deg] sagittal transit corridor when epPk = 105 deg > 92 deg",
		)
		val lThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_L_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_L_THIGH]))
		val rThErr = abs(wrapDeg(outcomeSquatSit.phiRad[IkDefaults.IMU_R_THIGH] * RAD_TO_DEG - trueMountDeg[IkDefaults.IMU_R_THIGH]))
		assertTrue(lThErr < 8.0, "L_THIGH solved mounting error must be < 8 deg (got $lThErr deg)")
		assertTrue(rThErr < 8.0, "R_THIGH solved mounting error must be < 8 deg (got $rThErr deg)")

		// Case 2: Pure chair-sit bout (fast 0.20 s < 0.45 s reclined chair flop with shins kicked out at 78 deg > 65 deg
		// and seated lateral knee splay -> fails Stage-1 planarity and must be rejected by Stage-2 transit gate)
		val nChairSit = 500 // 10.0 s @ 50 Hz
		val outcomePureChair = runBatch(nChairSit, dt) { t ->
			val thPitch: Double
			val shPitch: Double
			val hmdDrop: Double
			var splayYaw = 0.0
			when {
				t < 2.5 -> {
					thPitch = 0.0
					shPitch = 0.0
					hmdDrop = 0.0
				}

				t < 2.7 -> {
					val u = (t - 2.5) / 0.20
					thPitch = 104.0 * u
					shPitch = 78.0 * u
					hmdDrop = 0.40 * u
				}

				else -> {
					thPitch = 104.0 + 3.0 * sin(2.0 * PI * 0.3 * t)
					shPitch = 78.0
					hmdDrop = 0.40
					splayYaw = 65.0 * sin(2.0 * PI * 0.6 * (t - 2.7))
				}
			}
			val p9 = doubleArrayOf(0.0, 0.0, 0.0, thPitch, thPitch, shPitch, shPitch, 0.0, 0.0)
			Pair(Pair(doubleArrayOf(0.0, 1.65 - hmdDrop, 0.0), p9), Pair(splayYaw, 0.0))
		}
		assertFalse(
			outcomePureChair.confident[IkDefaults.IMU_L_THIGH],
			"Pure chair-sit bout without upright-shin squat transit must be rejected on L_THIGH (0 FA)",
		)
		assertFalse(
			outcomePureChair.confident[IkDefaults.IMU_R_THIGH],
			"Pure chair-sit bout without upright-shin squat transit must be rejected on R_THIGH (0 FA)",
		)
	}
}

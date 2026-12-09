package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.lang.management.ManagementFactory
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Focused Tier-1 unit and real-capture verification suite for Wave 4A (live heading & soft-hint
 * yaw reset) and Wave 4B (M3 finite-horizon strap prior decay + M4a 2-window 3D re-anchor):
 *  - Item 1 (`G5_FINAL`): universal `computeOriFallbackSafe` across opposite-sign drift,
 *    `|k| > |CH|`, `!hasSvfRoom`, `baseRoom == 0` median-contagion cap, `!roomUncorr` zfirm
 *    shrinkage guard, legacy scalar parity, `0.25 deg` floor, runaway-hold recovery, and
 *    real `023041` late `1985..2673 s` replay.
 *  - Item 2 (`F4_G45_acc24_halfLR`): exact Bayes `2.0 / 2.5 cm` prior, per-segment `min_phi`
 *    across pure `YAW` reset, `G45`-clean `d_eff` desk rejection, cross-window exiting-slice
 *    accumulation (`accW <= 24`, `> 5.5 cm` divergence guard, mount/G6 clear), `0.5x` gated
 *    L+R pooling (`>= 4` clean bins & `|L - R| <= 3.5 cm`, `0/1/2 x 0/1/2` mixed-mode safety),
 *    `totalAllocatedBytes() <= 6.50 MiB`, `0 B/slice`, and real `234953` + `065729` captures.
 *  - Item 3 Stage 1 (P0 blackout fix): unlocked body edges (`0..5, 8`) fall back to `0.0` in
 *    both `BgRef` and `AHR` (`E6/E7` stay gated), arm-only lock does not set `anyLocked` or
 *    poison `calPriorRc`, and `MOUNTING_ONLY` clears stale `calEdgeYaw` to `0.0`.
 *  - Item 3 Stage 2 (Soft-Hint Manual `YAW` Reset): `sharkMountingCalibrated` provenance flag,
 *    persistence, `HighRateRecorder` metadata logging, `onYawReset()` preservation, `AHR`/`BgRef`
 *    lockstep `setCalibratedMountingMode`, Corroborated Causal Continuity (`alpha = I_post /
 *    (I_post + I_conf)`), and exact `0.00 deg` uncalibrated parity on `105837`.
 *  - Wave 4B (`M3` + `M4a`): `tau = 30 min` exponential `gPrior` decay + EIV/bounce exit gate,
 *    2-window disjoint (`>= 300 s`) `>= 5.0 cm` `cos >= 0.70` 3D re-anchor on `E0..E5` vs frozen
 *    `uOnlineHat` (`E6/E7` & `E8` excluded, 33% leg cap preserved, anatomical clamp,
 *    `edgeOnlineMinEig >= 40`, `BgRef.requestStrapPriorReanchor` reset), `0` FP on real controls
 *    (`105837`, `023041`, `234658`), and synthetic `5 cm` radial & `10 cm` axial shift catch.
 *
 * Tier classification: Tier 1 data/logic (parallel-safe, zero shared mutable state; independent
 * multi-case and multi-clip loops execute in bounded fixed thread pools sized well within
 * `availableProcessors - 2` and `< 256 MB` heap headroom).
 */
class Wave4HeadingAndStrapReanchorTest {

	companion object {
		private const val DEG = PI / 180.0
		private const val RAD = 180.0 / PI

		private const val SESSIONS_DIR = "E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate"
		private const val REC_023041 = "$SESSIONS_DIR/rec_2026-11-30_023041.slimebin"
		private const val REC_234953 = "$SESSIONS_DIR/rec_2026-11-28_234953.slimebin"
		private const val REC_065729 = "$SESSIONS_DIR/rec_2026-11-27_065729.slimebin"
		private const val REC_105837 = "$SESSIONS_DIR/rec_2026-11-23_105837.slimebin"
		private const val REC_234658 = "$SESSIONS_DIR/rec_2026-11-26_234658.slimebin"

		private const val ARM_NONE = 0
		private const val ARM_ACTIVE = 1
		private const val ARM_DESK_REST = 2

		private val TRUE_U = arrayOf(
			doubleArrayOf(0.015, 0.025, 0.020, -0.010, -0.095, 0.018), // E0 HIP->WAIST
			doubleArrayOf(-0.010, 0.095, 0.018, 0.012, -0.195, -0.025), // E1 WAIST->CHEST
			doubleArrayOf(-0.125, -0.020, 0.015, 0.018, 0.210, -0.022), // E2 HIP->L_TH
			doubleArrayOf(0.125, -0.020, 0.015, -0.018, 0.210, -0.022), // E3 HIP->R_TH
			doubleArrayOf(0.018, -0.210, -0.022, -0.012, 0.255, 0.016), // E4 L_TH->L_SH
			doubleArrayOf(-0.018, -0.210, -0.022, 0.012, 0.255, 0.016), // E5 R_TH->R_SH
			doubleArrayOf(-0.175, 0.105, -0.015, 0.010, 0.160, 0.020), // E6 CH->L_UA
			doubleArrayOf(0.175, 0.105, -0.015, -0.010, 0.160, 0.020), // E7 CH->R_UA
			doubleArrayOf(0.015, 0.115, 0.020, 0.012, -0.290, -0.025), // E8 HIP->CHEST
		)
		private val TRUE_U_CH_HMD = doubleArrayOf(0.008, 0.295, -0.012)

		private val cachedOriNet: AutoHeadingOriKotlinNet by lazy {
			AutoHeadingOriKotlinNet.loadFromClasspath()
		}

		private fun boundedWorkers(requested: Int): Int {
			val cpus = Runtime.getRuntime().availableProcessors()
			val maxSafe = max(1, cpus - 2)
			return min(requested, min(8, maxSafe))
		}

		private fun <T> runParallelOrdered(tasks: List<Callable<T>>): List<T> {
			if (tasks.size <= 1) return tasks.map { it.call() }
			val pool = Executors.newFixedThreadPool(boundedWorkers(tasks.size))
			return try {
				val futures = tasks.map { pool.submit(it) }
				futures.map { it.get() }
			} finally {
				pool.shutdownNow()
			}
		}

		private fun getStaticConst(cls: Class<*>, name: String): Any? {
			val f = cls.getDeclaredField(name)
			f.isAccessible = true
			return f.get(null)
		}

		private fun getPrivateField(obj: Any, name: String): Any? {
			var cls: Class<*>? = obj.javaClass
			while (cls != null) {
				try {
					val f = cls.getDeclaredField(name)
					f.isAccessible = true
					return f.get(obj)
				} catch (_: NoSuchFieldException) {
					cls = cls.superclass
				}
			}
			throw NoSuchFieldException(name)
		}

		private fun setPrivateField(obj: Any, name: String, value: Any?) {
			var cls: Class<*>? = obj.javaClass
			while (cls != null) {
				try {
					val f = cls.getDeclaredField(name)
					f.isAccessible = true
					f.set(obj, value)
					return
				} catch (_: NoSuchFieldException) {
					cls = cls.superclass
				}
			}
			throw NoSuchFieldException(name)
		}

		private fun wrapDeg(d: Double): Double = ((d + 180.0) % 360.0 + 360.0) % 360.0 - 180.0

		private fun rotXMat(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(
				1.0, 0.0, 0.0,
				0.0, c, -s,
				0.0, s, c,
			)
		}

		private fun rotYMat(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(
				c, 0.0, s,
				0.0, 1.0, 0.0,
				-s, 0.0, c,
			)
		}

		private fun transpose3(m: DoubleArray): DoubleArray = doubleArrayOf(
			m[0], m[3], m[6],
			m[1], m[4], m[7],
			m[2], m[5], m[8],
		)

		private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
			val o = DoubleArray(9)
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					o[r * 3 + c] = a[r * 3 + 0] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
				}
			}
			return o
		}

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			isHmd: Boolean = false,
			hasPos: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "w4_${pos.name}",
			displayName = pos.name,
			trackerPosition = pos,
			hasPosition = isHmd || hasPos,
			hasRotation = true,
			hasAcceleration = !isHmd && !hasPos,
			isComputed = isHmd || hasPos,
			allowReset = !isHmd && !hasPos,
			allowMounting = !isHmd && !hasPos,
			allowVelocity = isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			setRotation(Quaternion.IDENTITY)
			if (isHmd) {
				position = Vector3(0f, 1.65f, 0f)
			} else if (hasPos) {
				position = Vector3(if (pos == TrackerPosition.LEFT_HAND) -0.30f else 0.30f, 1.15f, -0.25f)
			}
		}

		private fun makeNineImuSkeleton(): Pair<HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
			val head = makeTracker(0, TrackerPosition.HEAD, isHmd = true)
			val positions = arrayOf(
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
			val imus = Array(9) { k -> makeTracker(k + 1, positions[k]) }
			val all = mutableListOf<Tracker>(head)
			all.addAll(imus)
			val hpm = HumanPoseManager(all)
			val skel = hpm.skeleton
			skel.setTrackersFromList(all)
			return skel to (head to imus)
		}

		private fun newBgRef(
			armFixB: Boolean = false,
			mountingPass: Boolean = false,
		): BackgroundReferenceEstimator = BackgroundReferenceEstimator(startBackgroundWorker = false).apply {
			runArmFixB = armFixB
			runMountingPass = mountingPass
			setEnabledState(true)
			setBoneOffsets(
				upperChestLen = 0.19991,
				chestLen = 0.19991,
				waistLen = 0.18464,
				hipLen = 0.041122817,
				hipsWidth = 0.26,
				upperLegLen = 0.41781,
				lowerLegLen = 0.50828,
				shouldersWidth = 0.35,
				shouldersDistance = 0.08,
				upperArmLen = 0.26,
				lowerArmLen = 0.25,
			)
		}

		private fun readArenaArmDeffAccW(est: BackgroundReferenceEstimator): DoubleArray {
			val arena = getPrivateField(est, "arena") ?: error("BgRef arena is null")
			return (getPrivateField(arena, "armDeffAccW") as DoubleArray).copyOf()
		}

		private fun readArenaArmDeffAccLoss(est: BackgroundReferenceEstimator): FloatArray {
			val arena = getPrivateField(est, "arena") ?: error("BgRef arena is null")
			return (getPrivateField(arena, "armDeffAccLoss") as FloatArray).copyOf()
		}

		private fun readBinG45OkCount(est: BackgroundReferenceEstimator, nBins: Int): Int {
			val arena = getPrivateField(est, "arena") ?: return 0
			val locW = getPrivateField(arena, "gridLocW") as DoubleArray
			val off = getStaticConst(BackgroundReferenceEstimator::class.java, "LOCW_BIN_G45_OK") as Int
			var cnt = 0
			for (m in 0 until nBins) {
				if (locW[off + m] > 0.5) cnt++
			}
			return cnt
		}

		private fun gramTrace6(g36: DoubleArray): Double {
			var tr = 0.0
			for (i in 0 until 6) tr += g36[i * 6 + i]
			return tr
		}

		private fun parseMetaDouble(metaText: String, key: String, fallback: Double): Double {
			val m = Regex("\"$key\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+(?:[eE][-+]?[0-9]+)?)").find(metaText)
			return m?.groupValues?.get(1)?.toDoubleOrNull() ?: fallback
		}

		private fun applyMetaBoneOffsets(est: BackgroundReferenceEstimator, slimebinFile: File): Double {
			val metaFile = File(slimebinFile.parentFile, slimebinFile.nameWithoutExtension + ".meta.json")
			if (!metaFile.isFile) return 0.25
			val txt = metaFile.readText(Charsets.UTF_8)
			val lowerArm = parseMetaDouble(txt, "lowerArmLength", 0.25)
			est.setBoneOffsets(
				headShift = parseMetaDouble(txt, "headShift", BackgroundReferenceEstimator.DEFAULT_HEAD_SHIFT),
				neckLength = parseMetaDouble(txt, "neckLength", BackgroundReferenceEstimator.DEFAULT_NECK_LENGTH),
				upperChestLen = parseMetaDouble(txt, "upperChestLength", 0.19991),
				chestLen = parseMetaDouble(txt, "chestLength", 0.19991),
				waistLen = parseMetaDouble(txt, "waistLength", 0.18464),
				hipLen = parseMetaDouble(txt, "hipLength", 0.041122817),
				hipsWidth = parseMetaDouble(txt, "hipsWidth", 0.26),
				upperLegLen = parseMetaDouble(txt, "upperLegLength", 0.41781),
				lowerLegLen = parseMetaDouble(txt, "lowerLegLength", 0.50828),
				shouldersWidth = parseMetaDouble(txt, "shouldersWidth", 0.35),
				shouldersDistance = parseMetaDouble(txt, "shouldersDistance", 0.08),
				upperArmLen = parseMetaDouble(txt, "upperArmLength", 0.26),
				lowerArmLen = lowerArm,
			)
			return lowerArm
		}

		private fun replaySlimebinIntoBgRef(
			file: File,
			tStartS: Double = 0.0,
			tEndS: Double = Double.POSITIVE_INFINITY,
			strideS: Double = 60.0,
			armFixB: Boolean = false,
			calibratedMode: Boolean = false,
			otpe: OnlineTrackerPositionEstimator? = null,
			onBeforeRelease: ((BackgroundReferenceEstimator) -> Unit)? = null,
		): List<BackgroundReferenceEstimator.BackgroundReferenceResult> {
			val sl = SlimebinTestCache.loadSlice(file, tStartS, tEndS, minStepS = 0.02)
			val est = newBgRef(armFixB = armFixB, mountingPass = false)
			applyMetaBoneOffsets(est, file)
			est.setCalibratedMountingMode(calibratedMode)
			val results = ArrayList<BackgroundReferenceEstimator.BackgroundReferenceResult>()
			val qImu = DoubleArray(36)
			val pHmd = DoubleArray(3)
			val qHmd = DoubleArray(4)
			val pLh = DoubleArray(3)
			val pRh = DoubleArray(3)
			val fresh = BooleanArray(9) { true }
			val onlineBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
			var lastOnlineVer = -1L
			val t0 = if (sl.t.isNotEmpty()) sl.t[0] else 0.0
			var nextSolveT = t0 + 60.0
			var prevRc = if (sl.rc.isNotEmpty()) sl.rc[0] else 0
			var topoInit = false
			var prevHasWaist = false
			var prevHasLArm = false
			var prevHasRArm = false

			try {
				for (k in sl.t.indices) {
					val tk = sl.t[k]
					val fl = sl.flags[k]
					val rcNow = sl.rc[k]
					if (k > 0 && rcNow != prevRc) {
						est.onYawReset()
						otpe?.onYawReset()
						prevRc = rcNow
					}
					val qa = sl.qAdjFlat[k]
					for (i in 0 until 36) qImu[i] = qa[i].toDouble()
					val ph = sl.pHmd[k]
					pHmd[0] = ph.x.toDouble()
					pHmd[1] = ph.y.toDouble()
					pHmd[2] = ph.z.toDouble()
					val qh = sl.qHmd[k]
					qHmd[0] = qh.x.toDouble()
					qHmd[1] = qh.y.toDouble()
					qHmd[2] = qh.z.toDouble()
					qHmd[3] = qh.w.toDouble()
					val lh = sl.pLHand[k]
					pLh[0] = lh.x.toDouble()
					pLh[1] = lh.y.toDouble()
					pLh[2] = lh.z.toDouble()
					val rh = sl.pRHand[k]
					pRh[0] = rh.x.toDouble()
					pRh[1] = rh.y.toDouble()
					pRh[2] = rh.z.toDouble()
					val lHandOk = (fl and (1 shl 13)) != 0
					val rHandOk = (fl and (1 shl 14)) != 0
					val hasWaist = (fl and (1 shl 16)) != 0
					val hasLeftArm = (fl and (1 shl 22)) != 0
					val hasRightArm = (fl and (1 shl 23)) != 0
					val paused = (fl and (1 shl 25)) != 0
					for (j in 0 until 9) {
						fresh[j] = ((fl and (1 shl (15 + j))) != 0) && sl.ageMsFlat[k][j] <= 50f
					}
					val nowNs = 1_000_000_000L + ((tk - t0) * 1e9).toLong()
					if (otpe != null) {
						if (!topoInit || hasWaist != prevHasWaist || hasLeftArm != prevHasLArm || hasRightArm != prevHasRArm) {
							otpe.setActiveTopology(hasWaist, hasLeftArm, hasRightArm)
							topoInit = true
							prevHasWaist = hasWaist
							prevHasLArm = hasLeftArm
							prevHasRArm = hasRightArm
						}
						if (k > 0 && !paused) {
							val dt = (tk - sl.t[k - 1]).coerceIn(0.002, 0.10)
							// stepDirectGuarded invokes solveAndCheckGreen(elapsedS) internally at 1 Hz (matching HIST_CAP=16 / STAB_WINDOW_S=10 s)
							otpe.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], pHmd, qh)
							val curVer = otpe.getOnlineStrapVersion()
							if (curVer != lastOnlineVer) {
								val lockedMask = otpe.copyOnlineStrapSnapshot(onlineBuf)
								est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
								lastOnlineVer = curVer
							}
						}
					}
					est.ingestDirect(
						nowNs = nowNs,
						qImuXyzw9x4 = qImu,
						aWorld9x3 = sl.aWorldAll[k],
						pHmd3 = pHmd,
						qHmdXyzw4 = qHmd,
						fresh9 = fresh,
						natOk = true,
						pLeftHand3 = pLh,
						lHandOk = lHandOk,
						pRightHand3 = pRh,
						rHandOk = rHandOk,
						mode6T = !hasWaist,
						hasLeftArm = hasLeftArm,
						hasRightArm = hasRightArm,
						pauseFlag = paused,
					)
					if (tk >= nextSolveT) {
						if (est.solveOnceForTest(paced = false)) {
							val copy = BackgroundReferenceEstimator.BackgroundReferenceResult()
							copy.copyFrom(est.getLatestResult())
							results.add(copy)
							if (otpe != null) {
								otpe.applyBackgroundStrapEstimate(copy)
								val reMask = otpe.consumePendingBgPriorReanchorMask()
								if (reMask != 0) {
									est.requestStrapPriorReanchor(reMask)
									val lockedMask = otpe.copyOnlineStrapSnapshot(onlineBuf)
									est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
									lastOnlineVer = otpe.getOnlineStrapVersion()
								}
							}
						}
						nextSolveT += strideS
					}
				}
				onBeforeRelease?.invoke(est)
			} finally {
				est.releaseBuffers()
			}
			return results
		}
	}

	/**
	 * Flexible analytical 9-IMU + HMD + VR controller rigid-body kinematics generator supporting:
	 *  - per-slot yaw drift (`psiDriftDeg`),
	 *  - per-edge 3D strap shifts (`uEdge[e]` in m),
	 *  - quiet standing (`staticTorso = true` or `motionScale = 0.08`),
	 *  - `[5, 14] Hz` elastic bounce injection (`bounceAmpMps2` at `bounceFreqHz = 8.0 Hz`),
	 *  - per-arm `d_eff` and active vs desk-rest controller modes.
	 */
	private class Wave4SyntheticRig {
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val pLeftHand = DoubleArray(3)
		val pRightHand = DoubleArray(3)
		val psiDriftDeg = DoubleArray(9)
		val uEdge = Array(9) { e -> TRUE_U[e].copyOf() }
		val armDeffM = doubleArrayOf(0.36, 0.36)

		var staticTorso: Boolean = false
		var motionScale: Double = 1.0
		var bounceAmpMps2: Double = 0.0
		var bounceFreqHz: Double = 8.0
		var standHeightM: Double = 1.62
		var headShiftM: Double = BackgroundReferenceEstimator.DEFAULT_HEAD_SHIFT
		var neckLengthM: Double = BackgroundReferenceEstimator.DEFAULT_NECK_LENGTH
		var shouldersWidthM: Double = 0.35
		var shouldersDistM: Double = 0.08
		var upperArmLenM: Double = 0.26

		private val rTmp = DoubleArray(9)
		private val rM1 = DoubleArray(9)
		private val rP1 = DoubleArray(9)
		private val rM2 = DoubleArray(9)
		private val rP2 = DoubleArray(9)
		private val rTrue = Array(9) { DoubleArray(9) }
		private val kTrue = Array(9) { DoubleArray(9) }

		private fun eulerYxzToMat3(yaw: Double, pitch: Double, roll: Double, out: DoubleArray) {
			val cy = cos(yaw)
			val sy = sin(yaw)
			val cx = cos(pitch)
			val sx = sin(pitch)
			val cz = cos(roll)
			val sz = sin(roll)
			out[0] = cy * cz + sy * sx * sz
			out[1] = -cy * sz + sy * sx * cz
			out[2] = sy * cx
			out[3] = cx * sz
			out[4] = cx * cz
			out[5] = -sx
			out[6] = -sy * cz + cy * sx * sz
			out[7] = sy * sz + cy * sx * cz
			out[8] = cy * cx
		}

		private fun mat3ToQuatXyzw(r: DoubleArray, dst: DoubleArray, off: Int) {
			val tr = r[0] + r[4] + r[8]
			val qw: Double
			val qx: Double
			val qy: Double
			val qz: Double
			if (tr > 0.0) {
				val s = sqrt(tr + 1.0) * 2.0
				qw = 0.25 * s
				qx = (r[7] - r[5]) / s
				qy = (r[2] - r[6]) / s
				qz = (r[3] - r[1]) / s
			} else if (r[0] > r[4] && r[0] > r[8]) {
				val s = sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0
				qw = (r[7] - r[5]) / s
				qx = 0.25 * s
				qy = (r[1] + r[3]) / s
				qz = (r[2] + r[6]) / s
			} else if (r[4] > r[8]) {
				val s = sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0
				qw = (r[2] - r[6]) / s
				qx = (r[1] + r[3]) / s
				qy = 0.25 * s
				qz = (r[5] + r[7]) / s
			} else {
				val s = sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0
				qw = (r[3] - r[1]) / s
				qx = (r[2] + r[6]) / s
				qy = (r[5] + r[7]) / s
				qz = 0.25 * s
			}
			val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			dst[off + 0] = qx * inv
			dst[off + 1] = qy * inv
			dst[off + 2] = qz * inv
			dst[off + 3] = qw * inv
		}

		private fun bodyAngles(k: Int, t: Double, out3: DoubleArray) {
			if (staticTorso) {
				out3[0] = 0.0
				out3[1] = 0.0
				out3[2] = 0.0
				return
			}
			val s = motionScale
			val baseYaw = s * (0.35 * sin(2.0 * PI * 0.22 * t) + 0.18 * cos(2.0 * PI * 0.37 * t))
			val w1 = 2.0 * PI * (0.95 + 0.08 * k)
			val w2 = 2.0 * PI * (1.45 + 0.07 * k)
			val yaw = baseYaw + s * (0.22 * sin(w1 * t + 0.4 * k) + 0.14 * cos(w2 * t - 0.3 * k))
			val pitchAmp = s * (if (k in 3..6) 0.34 else 0.20)
			val rollAmp = s * (if (k in 3..6) 0.26 else 0.17)
			out3[0] = yaw
			out3[1] = pitchAmp * sin(w1 * t + 0.7 * k) + s * 0.11 * cos(w2 * t + 0.2 * k)
			out3[2] = rollAmp * cos(w1 * t - 0.5 * k) + s * 0.10 * sin(w2 * t + 0.9 * k)
		}

		private fun rootPos(t: Double, out3: DoubleArray) {
			if (staticTorso) {
				out3[0] = 0.0
				out3[1] = 0.95
				out3[2] = 0.0
				return
			}
			val s = motionScale
			val wx = 2.0 * PI * 0.65
			val wz = 2.0 * PI * 0.85
			val wy = 2.0 * PI * 1.15
			out3[0] = s * (0.055 * sin(wx * t) + 0.018 * cos(2.0 * PI * 1.35 * t + 0.4))
			out3[1] = 0.95 + s * 0.012 * sin(wy * t)
			out3[2] = s * (0.045 * cos(wz * t + 0.2) + 0.015 * sin(2.0 * PI * 1.55 * t - 0.5))
		}

		private fun evalBodyR(k: Int, t: Double, out9: DoubleArray) {
			val ang = DoubleArray(3)
			bodyAngles(k, t, ang)
			eulerYxzToMat3(ang[0], ang[1], ang[2], out9)
		}

		private fun evalBodyRAndK(k: Int, t: Double, outR: DoubleArray, outK: DoubleArray) {
			val h = 1e-3
			evalBodyR(k, t, outR)
			evalBodyR(k, t - h, rM1)
			evalBodyR(k, t + h, rP1)
			evalBodyR(k, t - 2.0 * h, rM2)
			evalBodyR(k, t + 2.0 * h, rP2)
			val inv12h2 = 1.0 / (12.0 * h * h)
			for (i in 0 until 9) {
				outK[i] = (-rP2[i] + 16.0 * rP1[i] - 30.0 * outR[i] + 16.0 * rM1[i] - rM2[i]) * inv12h2
			}
		}

		private fun evalRootPosAndAcc(t: Double, outP: DoubleArray, outA: DoubleArray) {
			val h = 1e-3
			val pm1 = DoubleArray(3)
			val pp1 = DoubleArray(3)
			val pm2 = DoubleArray(3)
			val pp2 = DoubleArray(3)
			rootPos(t, outP)
			rootPos(t - h, pm1)
			rootPos(t + h, pp1)
			rootPos(t - 2.0 * h, pm2)
			rootPos(t + 2.0 * h, pp2)
			val inv12h2 = 1.0 / (12.0 * h * h)
			for (i in 0 until 3) {
				outA[i] = (-pp2[i] + 16.0 * pp1[i] - 30.0 * outP[i] + 16.0 * pm1[i] - pm2[i]) * inv12h2
			}
		}

		private fun mulMat3Vec3(m: DoubleArray, v: DoubleArray, vOff: Int, out: DoubleArray) {
			val x = v[vOff]
			val y = v[vOff + 1]
			val z = v[vOff + 2]
			out[0] = m[0] * x + m[1] * y + m[2] * z
			out[1] = m[3] * x + m[4] * y + m[5] * z
			out[2] = m[6] * x + m[7] * y + m[8] * z
		}

		fun sample(t: Double, leftArmMode: Int = ARM_NONE, rightArmMode: Int = ARM_NONE) {
			for (k in 0 until 9) evalBodyRAndK(k, t, rTrue[k], kTrue[k])
			val pHip = DoubleArray(3)
			val aHip = DoubleArray(3)
			evalRootPosAndAcc(t, pHip, aHip)
			val pTrk = Array(9) { DoubleArray(3) }
			val aTrk = Array(9) { DoubleArray(3) }
			System.arraycopy(pHip, 0, pTrk[0], 0, 3)
			System.arraycopy(aHip, 0, aTrk[0], 0, 3)

			val parentOrder = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2)
			val childOrder = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8)
			val edgeOrder = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7)
			val tmp1 = DoubleArray(3)
			val tmp2 = DoubleArray(3)
			for (idx in edgeOrder.indices) {
				val e = edgeOrder[idx]
				val p = parentOrder[idx]
				val c = childOrder[idx]
				val u = uEdge[e]
				mulMat3Vec3(rTrue[p], u, 0, tmp1)
				mulMat3Vec3(rTrue[c], u, 3, tmp2)
				for (j in 0 until 3) pTrk[c][j] = pTrk[p][j] + tmp1[j] - tmp2[j]
				mulMat3Vec3(kTrue[p], u, 0, tmp1)
				mulMat3Vec3(kTrue[c], u, 3, tmp2)
				for (j in 0 until 3) aTrk[c][j] = aTrk[p][j] + tmp1[j] - tmp2[j]
			}

			mulMat3Vec3(rTrue[2], TRUE_U_CH_HMD, 0, tmp1)
			val pNk = DoubleArray(3)
			for (j in 0 until 3) pNk[j] = pTrk[2][j] + tmp1[j]

			val hmdYaw = if (staticTorso) 0.0 else motionScale * 0.35 * sin(2.0 * PI * 0.22 * t)
			val rHmd = DoubleArray(9)
			eulerYxzToMat3(hmdYaw, 0.0, 0.0, rHmd)
			mat3ToQuatXyzw(rHmd, qHmd, 0)
			val yShift = standHeightM - 1.54
			for (r in 0 until 3) {
				pHmd[r] = pNk[r] - headShiftM * rHmd[r * 3 + 2] + neckLengthM * rHmd[r * 3 + 1]
			}
			pHmd[1] += yShift
			if (staticTorso) {
				pHmd[0] += 0.002 * sin(2.0 * PI * 0.31 * t)
				pHmd[2] += 0.002 * cos(2.0 * PI * 0.27 * t)
			}

			val armModes = intArrayOf(leftArmMode, rightArmMode)
			for (armIdx in 0 until 2) {
				val am = armModes[armIdx]
				if (am == ARM_NONE) continue
				val slot = 7 + armIdx
				val sgn = if (armIdx == 0) -1.0 else 1.0
				val w1 = 2.0 * PI * (0.45 + 0.07 * armIdx)
				val w2 = 2.0 * PI * (0.71 + 0.05 * armIdx)
				val pSh = DoubleArray(3)
				val shLoc = doubleArrayOf(sgn * 0.5 * shouldersWidthM, -shouldersDistM, 0.0)
				mulMat3Vec3(rTrue[2], shLoc, 0, tmp1)
				pSh[0] = pNk[0] + tmp1[0]
				pSh[1] = pNk[1] + yShift + tmp1[1]
				pSh[2] = pNk[2] + tmp1[2]
				val dCtrl = armDeffM[armIdx]
				val dst = if (armIdx == 0) pLeftHand else pRightHand
				if (am == ARM_ACTIVE) {
					val uaYaw = 0.40 * sin(w1 * t + 0.5 * armIdx)
					val uaPitch = -0.65 - 0.55 * sin(w2 * t)
					val uaRoll = sgn * (0.35 + 0.50 * cos(w1 * t))
					eulerYxzToMat3(uaYaw, uaPitch, uaRoll, rTrue[slot])
					val pElX = pSh[0] - rTrue[slot][1] * upperArmLenM
					val pElY = pSh[1] - rTrue[slot][4] * upperArmLenM
					val pElZ = pSh[2] - rTrue[slot][7] * upperArmLenM
					val faLoc = doubleArrayOf(
						sgn * 0.65 * sin(0.55 * w2 * t),
						0.35 * cos(0.70 * w1 * t),
						-0.75,
					)
					val fn = sqrt(faLoc[0] * faLoc[0] + faLoc[1] * faLoc[1] + faLoc[2] * faLoc[2])
					faLoc[0] /= fn
					faLoc[1] /= fn
					faLoc[2] /= fn
					mulMat3Vec3(rTrue[slot], faLoc, 0, tmp2)
					dst[0] = pElX + dCtrl * tmp2[0]
					dst[1] = pElY + dCtrl * tmp2[1]
					dst[2] = pElZ + dCtrl * tmp2[2]
				} else if (am == ARM_DESK_REST) {
					eulerYxzToMat3(0.15 * sin(w1 * t), -0.55, sgn * 0.25, rTrue[slot])
					dst[0] = sgn * 0.22 + 0.003 * sin(w1 * t)
					dst[1] = 1.05 + 0.002 * cos(w2 * t)
					dst[2] = -0.28 + 0.003 * sin(w2 * t)
				}
			}

			val bounce = if (bounceAmpMps2 > 0.0) bounceAmpMps2 * sin(2.0 * PI * bounceFreqHz * t) else 0.0
			for (k in 0 until 9) {
				val psi = psiDriftDeg[k] * DEG
				val c = cos(-psi)
				val s = sin(-psi)
				val rt = rTrue[k]
				for (col in 0 until 3) {
					val r0 = rt[col]
					val r1 = rt[3 + col]
					val r2 = rt[6 + col]
					rTmp[col] = c * r0 + s * r2
					rTmp[3 + col] = r1
					rTmp[6 + col] = -s * r0 + c * r2
				}
				mat3ToQuatXyzw(rTmp, qImu, k * 4)
				val ax = aTrk[k][0]
				val ay = aTrk[k][1] + bounce
				val az = aTrk[k][2]
				aWorld[k * 3 + 0] = c * ax + s * az
				aWorld[k * 3 + 1] = ay
				aWorld[k * 3 + 2] = -s * ax + c * az
			}
		}
	}

	private fun feedRig(
		est: BackgroundReferenceEstimator,
		rig: Wave4SyntheticRig,
		tStartS: Double,
		durationS: Double,
		dtS: Double = 0.02,
		leftArmMode: Int = ARM_NONE,
		rightArmMode: Int = ARM_NONE,
		lHandOk: Boolean = false,
		rHandOk: Boolean = false,
		hasLeftArm: Boolean = true,
		hasRightArm: Boolean = true,
		otpe: OnlineTrackerPositionEstimator? = null,
		syncOnlineToBg: Boolean = false,
		solveOtpeEveryS: Double = 0.0,
	) {
		val n = (durationS / dtS).toInt()
		val fresh = BooleanArray(9) { true }
		val rAdj81 = DoubleArray(81)
		val onlineBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
		var lastOnlineVer = -1L
		var nextOtpeSolveT = if (solveOtpeEveryS > 0.0) tStartS + solveOtpeEveryS else Double.POSITIVE_INFINITY
		for (i in 0 until n) {
			val t = tStartS + i * dtS
			val nowNs = 1_000_000_000L + (t * 1e9).toLong()
			rig.sample(t, leftArmMode = leftArmMode, rightArmMode = rightArmMode)
			if (otpe != null) {
				for (k in 0 until 9) {
					val o = k * 4
					IkMath.quatToMat3(
						Quaternion(rig.qImu[o + 3].toFloat(), rig.qImu[o + 0].toFloat(), rig.qImu[o + 1].toFloat(), rig.qImu[o + 2].toFloat()).unit(),
						rAdj81,
						k * 9,
					)
				}
				val qh = Quaternion(rig.qHmd[3].toFloat(), rig.qHmd[0].toFloat(), rig.qHmd[1].toFloat(), rig.qHmd[2].toFloat()).unit()
				// stepDirectGuarded invokes solveAndCheckGreen(elapsedS) internally at 1 Hz; avoid extra >1 Hz calls that overflow HIST_CAP=16
				otpe.stepDirectGuarded(dtS, rig.aWorld, rAdj81, rig.pHmd, qh)
				if (solveOtpeEveryS > 0.0 && t >= nextOtpeSolveT) {
					otpe.solveAndCheckGreen(t)
					nextOtpeSolveT = t + solveOtpeEveryS
				}
				if (syncOnlineToBg) {
					val curVer = otpe.getOnlineStrapVersion()
					if (curVer != lastOnlineVer) {
						val lockedMask = otpe.copyOnlineStrapSnapshot(onlineBuf)
						est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
						lastOnlineVer = curVer
					}
				}
			}
			est.ingestDirect(
				nowNs = nowNs,
				qImuXyzw9x4 = rig.qImu,
				aWorld9x3 = rig.aWorld,
				pHmd3 = rig.pHmd,
				qHmdXyzw4 = rig.qHmd,
				fresh9 = fresh,
				natOk = true,
				pLeftHand3 = if (lHandOk) rig.pLeftHand else null,
				lHandOk = lHandOk,
				pRightHand3 = if (rHandOk) rig.pRightHand else null,
				rHandOk = rHandOk,
				mode6T = false,
				hasLeftArm = hasLeftArm,
				hasRightArm = hasRightArm,
				pauseFlag = false,
			)
		}
	}

	// =========================================================================
	// ITEM 1: AutoHeadingRecovery G5_FINAL oriFallbackSafe + scalar parity + 023041
	// =========================================================================

	/**
	 * Invariant: Item 1 (`G5_FINAL`) universal per-slot `computeOriFallbackSafe` + `0.25 deg` floor
	 * protects opposite-sign drift, `|k| > |CH|`, `!hasSvfRoom`, `baseRoom == 0` median-contagion
	 * cap, `!roomUncorr` zfirm-shrinkage guard, and legacy scalar (`graphSolved == false`) sibling
	 * parity, while cleanly allowing walk & corroborated-stand runaway-hold recovery.
	 * Tier: Tier 1 (parallel-safe, 10 independent cases in bounded thread pool).
	 */
	@Test
	fun testItem1G5FinalOriFallbackSafeAllRegimesAndScalarParity() {
		data class CaseResult(val name: String, val ok: Boolean, val detail: String)

		fun makeSvf(
			corObs: DoubleArray,
			nodeInfo: DoubleArray,
			chInfo: Double,
			graphSolved: Boolean = true,
			tstAcRms: Double = 0.25,
		): AutoHeadingRecovery.Svf4HeadingResult = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = corObs,
			maskObs = BooleanArray(9) { nodeInfo[it] >= 60.0 },
			nodeInfo = nodeInfo,
			chInfo = chInfo,
			uprightFrac = 1.0,
			meanEdgeR = 0.95,
			tstAcRms = tstAcRms,
			graphSolved = graphSolved,
		)

		fun makeOri(
			corObs: DoubleArray,
			corZfirm: DoubleArray,
			maskZfirm: BooleanArray,
		): AutoHeadingOriKotlinNet.InferenceResult = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = corObs,
			corZfirmDeg = corZfirm,
			maskZfirm = maskZfirm,
			relSigDeg = DoubleArray(8) { 3.5 },
			roomSigDeg = 3.5,
		)

		val tasks = listOf(
			// 1. Opposite-sign drift: CHEST +15 (SVF4 active), HIP -30 (unobserved) under roomUncorr
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-28.0, -25.0, 14.0, -5.0, -5.0, -5.0, -5.0, 0.0, 0.0),
					corZfirm = doubleArrayOf(-12.0, -10.0, 0.0, -2.0, -2.0, -2.0, -2.0, 0.0, 0.0),
					maskZfirm = booleanArrayOf(true, true, false, false, false, false, false, false, false),
				)
				val hold = doubleArrayOf(-30.0, -25.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"opposite_sign_hold",
					abs(res.fusSafeDeg[0] - (-30.0)) < 1e-6,
					"HIP=${res.fusSafeDeg[0]} (expected -30.0)",
				)
			},
			// 2. Same-sign larger magnitude: |WAIST| = 15.4 > |svfRoomMed| = 5.5 under roomUncorr
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(0.0, 0.0, -5.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 140.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 140.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-14.0, -15.0, -6.0, -4.0, -4.0, -4.0, -4.0, 0.0, 0.0),
					corZfirm = doubleArrayOf(-6.0, -6.0, 5.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0),
					maskZfirm = booleanArrayOf(true, true, true, false, false, false, false, false, false),
				)
				val hold = doubleArrayOf(-14.0, -15.4, -5.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"larger_mag_same_sign",
					abs(res.fusSafeDeg[1] - (-15.4)) < 1e-6,
					"WAIST=${res.fusSafeDeg[1]} (expected -15.4)",
				)
			},
			// 3. !hasSvfRoom (chInfo = 0): HIP hold -17.6 must NOT unwind to -6.3
			Callable {
				val svf = makeSvf(
					corObs = DoubleArray(9),
					nodeInfo = DoubleArray(9),
					chInfo = 0.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-17.0, -15.0, -2.0, -2.0, -2.0, -2.0, -2.0, 0.0, 0.0),
					corZfirm = doubleArrayOf(-8.0, -6.0, 0.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0),
					maskZfirm = booleanArrayOf(true, true, false, false, false, false, false, false, false),
				)
				val hold = doubleArrayOf(-17.6, -15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"no_svf_room_hold",
					abs(res.fusSafeDeg[0] - (-17.6)) < 1e-6,
					"HIP=${res.fusSafeDeg[0]} (expected -17.6)",
				)
			},
			// 4. baseRoom == 0 median-contagion cap: negative median (-18 deg) must NOT blow clean L_SH up to +19 deg
			Callable {
				val svf = makeSvf(
					corObs = DoubleArray(9),
					nodeInfo = DoubleArray(9),
					chInfo = 0.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-20.0, -19.0, -18.0, -18.0, -18.0, +1.5, -22.5, -18.0, -18.0),
					corZfirm = doubleArrayOf(-19.0, -18.5, -18.0, -18.0, -18.0, +1.0, -20.0, -18.0, -18.0),
					maskZfirm = BooleanArray(9) { true },
				)
				val hold = doubleArrayOf(-20.0, -19.0, -18.0, -18.0, -18.0, +4.5, -20.0, -18.0, -18.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"median_contagion_cap",
					abs(res.fusSafeDeg[5] - 4.5) < 1e-6 && res.fusSafeDeg[5] < 6.0,
					"L_SH=${res.fusSafeDeg[5]} (expected 4.5, zero fake +19 deg contagion)",
				)
			},
			// 5. !roomUncorr zfirm-shrinkage guard: raw ori corroborates hold (-14.4) despite shrunken zfirm (-1.3)
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(-14.0, -14.0, -14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-14.0, -14.0, -14.0, -14.0, -14.0, -14.0, -13.5, -14.0, -14.0),
					corZfirm = doubleArrayOf(-14.0, -14.0, -14.0, -14.0, -14.0, -14.0, -1.3, -14.0, -14.0),
					maskZfirm = BooleanArray(9) { true },
				)
				val hold = doubleArrayOf(-14.0, -14.0, -14.0, -14.0, -14.0, -14.0, -14.4, -14.0, -14.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"zfirm_shrinkage_hold",
					abs(res.fusSafeDeg[6] - (-14.4)) < 1e-6,
					"R_SH=${res.fusSafeDeg[6]} (expected -14.4, not -1.3)",
				)
			},
			// 6. !roomUncorr partial zfirm floor on torso WAIST(1): raw ori (-8.0) > shrunken zfirm (-1.3) floors unwind at -8.0,
			//    while unobservable leg R_SH(6) (nodeInfo == 0) holds at -14.4 deg!
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(-14.0, -14.0, -14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-14.0, -8.0, -14.0, -14.0, -14.0, -14.0, -8.0, -14.0, -14.0),
					corZfirm = doubleArrayOf(-14.0, -1.3, -14.0, -14.0, -14.0, -14.0, -1.3, -14.0, -14.0),
					maskZfirm = BooleanArray(9) { true },
				)
				val hold = doubleArrayOf(-14.0, -14.4, -14.0, -14.0, -14.0, -14.0, -14.4, -14.0, -14.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"zfirm_partial_floor",
					abs(res.fusSafeDeg[1] - (-8.0)) < 1e-6 && abs(res.fusSafeDeg[6] - (-14.4)) < 1e-6,
					"WAIST=${res.fusSafeDeg[1]} (expected -8.0 floor), R_SH=${res.fusSafeDeg[6]} (expected -14.4 leg hold)",
				)
			},
			// 7. Legacy scalar sibling (graphSolved = false) parity on opposite-sign drift & median contagion
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
					graphSolved = false,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-28.0, -25.0, 14.0, -18.0, -18.0, +1.5, -18.0, -18.0, -18.0),
					corZfirm = doubleArrayOf(-10.0, -10.0, 0.0, -18.0, -18.0, +1.0, -18.0, -18.0, -18.0),
					maskZfirm = BooleanArray(9) { it != 2 },
				)
				val hold = doubleArrayOf(-30.0, -25.0, 15.0, -18.0, -18.0, +4.5, -18.0, -18.0, -18.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"legacy_scalar_parity",
					abs(res.fusSafeDeg[0] - (-30.0)) < 1e-6 && abs(res.fusSafeDeg[5] - 4.5) < 1e-6,
					"scalar HIP=${res.fusSafeDeg[0]}, L_SH=${res.fusSafeDeg[5]} (expected -30.0, 4.5)",
				)
			},
			// 8. +0.25 deg floor: sub-8 deg hold (-4.0 deg) protected against roomUncorr unwind AND L1504 ramp unwind
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(0.0, 0.0, 10.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 220.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
				)
				val ori = makeOri(
					corObs = doubleArrayOf(-3.5, 0.0, 10.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					corZfirm = doubleArrayOf(-1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					maskZfirm = booleanArrayOf(true, false, false, true, false, false, false, false, false),
				)
				val hold = doubleArrayOf(-4.0, 0.0, 10.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0)
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"sub_8deg_025_floor",
					abs(res.fusSafeDeg[0] - (-4.0)) < 1e-6 && abs(res.fusSafeDeg[3] - (-4.0)) < 1e-6,
					"HIP=${res.fusSafeDeg[0]} (exp -4.0), L_TH=${res.fusSafeDeg[3]} (exp -4.0)",
				)
			},
			// 9. Runaway-hold recovery (walk): hold +25 deg clears cleanly when SVF4 + TinyOri corroborate 0 deg
			Callable {
				val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
					dTst = DoubleArray(9),
					infTst = DoubleArray(9) { 600.0 },
					rTst = DoubleArray(9) { 0.96 },
					dChTst = 0.0,
					infChTst = 600.0,
					calLocked = true,
					calEdgeLocked = BooleanArray(9) { true },
					calEdgeYaw = DoubleArray(9),
					calEdgeInfo = DoubleArray(9) { 600.0 },
					calChLocked = true,
					calChYaw = 0.0,
					calChInfo = 600.0,
					upFrac = 1.0,
					tstAcRms = 0.55,
				)
				val ori = makeOri(
					corObs = DoubleArray(9),
					corZfirm = DoubleArray(9),
					maskZfirm = BooleanArray(9),
				)
				val hold = DoubleArray(9) { 25.0 }
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.55, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"runaway_walk_recovery",
					abs(res.fusSafeDeg[0]) < 1.0 && abs(res.fusSafeDeg[2]) < 1.0 && abs(res.fusSafeDeg[5]) < 1.0,
					"walk runaway HIP=${res.fusSafeDeg[0]}, CH=${res.fusSafeDeg[2]}, L_SH=${res.fusSafeDeg[5]}",
				)
			},
			// 10. Runaway-hold recovery (corroborated stand): !roomUncorr with oriYaw = oriZfirm = +5.8 unwinds +25 -> +5.8
			Callable {
				val svf = makeSvf(
					corObs = doubleArrayOf(0.0, 0.0, 5.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					nodeInfo = doubleArrayOf(0.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
					chInfo = 150.0,
				)
				val ori = makeOri(
					corObs = DoubleArray(9) { 5.8 },
					corZfirm = DoubleArray(9) { 5.8 },
					maskZfirm = BooleanArray(9) { true },
				)
				val hold = DoubleArray(9) { 25.0 }
				val res = AutoHeadingRecovery.fuseSvf4AndTinyOri(svf, ori, 1.0, 0.40, 0.25, calLocked = true, appliedYawDeg = hold)
				CaseResult(
					"runaway_corroborated_stand_recovery",
					abs(res.fusSafeDeg[0] - 5.8) < 1e-6 && abs(res.fusSafeDeg[1] - 5.8) < 1e-6,
					"stand runaway HIP=${res.fusSafeDeg[0]}, WAIST=${res.fusSafeDeg[1]} (expected 5.8)",
				)
			},
		)

		val results = runParallelOrdered(tasks)
		for (r in results) {
			assertTrue(r.ok, "Item 1 G5_FINAL case [${r.name}] failed: ${r.detail}")
		}
	}

	/**
	 * Invariant: Real capture `023041` late `1985..2673 s` opposite-sign drift window holds
	 * `HIP` and `WAIST` cleanly without opposite-sign positive unwind collapse and protects
	 * `L_SH` against median-contagion blowup.
	 * Tier: Tier 1 (single-capture replay, `assumeTrue` gated on local `.slimebin`).
	 */
	@Test
	fun testItem1RealCapture023041LateWindowNoOppositeSignUnwind() {
		val f023041 = File(REC_023041)
		assumeTrue(f023041.exists(), "Local recording not present: ${f023041.path}")

		val sl = SlimebinTestCache.loadSlice(f023041, 1985.0, 2673.0, minStepS = 0.02)
		assertTrue(sl.t.size > 1000, "Expected populated 023041 late slice, got ${sl.t.size}")

		val strap = OnlineTrackerPositionEstimator()
		strap.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		strap.onMountingOrFullReset()
		val ah = AutoHeadingRecovery(strap, cachedOriNet)
		try {
			ah.setCalibratedMountingMode(true)
			setPrivateField(ah, "elapsedSinceResetS", 1200.0)
			// Seed realistic late-rc1 opposite-sign drift state (CHEST positive, HIP/WAIST negative)
			ah.setAppliedYawDegForTest(doubleArrayOf(-18.0, -24.0, +12.0, -10.0, -10.0, +4.5, -14.0, 0.0, 0.0))

			val stepMheMethod = AutoHeadingRecovery::class.java.getDeclaredMethod("stepMheDt", Double::class.javaPrimitiveType).apply {
				isAccessible = true
			}
			val p3 = DoubleArray(3)
			var last5 = -1e9
			var last25 = -1e9
			var nextInfer = sl.t[0] + 30.0
			var maxHipPosDeg = -1e9
			var maxWaistPosDeg = -1e9
			var minHipEarlyDeg = 1e9
			var minWaistEarlyDeg = 1e9
			var maxLshDeg = -1e9
			var inferCount = 0

			for (k in 1 until sl.t.size) {
				val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
				val ph = sl.pHmd[k]
				p3[0] = ph.x.toDouble()
				p3[1] = ph.y.toDouble()
				p3[2] = ph.z.toDouble()
				val qArr = Array(9) { j ->
					val o = j * 4
					Quaternion(sl.qAdjFlat[k][o + 3], sl.qAdjFlat[k][o], sl.qAdjFlat[k][o + 1], sl.qAdjFlat[k][o + 2]).unit()
				}
				strap.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], p3, sl.qHmd[k])
				val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
				if (push5) last5 = sl.t[k]
				val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
				if (push25) last25 = sl.t[k]
				ah.ingestDirect5HzAnd25Hz(qArr, ph, sl.qHmd[k], sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)
				stepMheMethod.invoke(ah, dt)

				if (sl.t[k] >= nextInfer) {
					nextInfer += 5.0
					ah.runInferenceCycleOnce(0L, true)
					inferCount++
					val hip = ah.getAppliedYawDeg(IkDefaults.IMU_HIP)
					val waist = ah.getAppliedYawDeg(IkDefaults.IMU_WAIST)
					val lsh = ah.getAppliedYawDeg(IkDefaults.IMU_L_SHIN)
					assertTrue(hip.isFinite() && waist.isFinite() && lsh.isFinite(), "Non-finite yaw on 023041 at t=${sl.t[k]}")
					if (hip > maxHipPosDeg) maxHipPosDeg = hip
					if (waist > maxWaistPosDeg) maxWaistPosDeg = waist
					if (inferCount <= 10) {
						if (hip < minHipEarlyDeg) minHipEarlyDeg = hip
						if (waist < minWaistEarlyDeg) minWaistEarlyDeg = waist
					}
					if (lsh > maxLshDeg) maxLshDeg = lsh
				}
			}

			val finalHip = ah.getAppliedYawDeg(IkDefaults.IMU_HIP)
			val finalWaist = ah.getAppliedYawDeg(IkDefaults.IMU_WAIST)
			assertTrue(inferCount >= 80, "Expected >= 80 inference cycles across 023041 late span, got $inferCount")
			assertTrue(
				minHipEarlyDeg < -5.0 && minWaistEarlyDeg < -8.0,
				"023041 early quiet/unobserved span must retain negative HIP/WAIST hold (minEarlyHip=$minHipEarlyDeg, minEarlyWaist=$minWaistEarlyDeg)",
			)
			assertTrue(
				maxHipPosDeg < 10.0 && finalHip < 5.0,
				"023041 late HIP must NOT suffer opposite-sign positive blowup (max=$maxHipPosDeg, final=$finalHip)",
			)
			assertTrue(
				maxWaistPosDeg < 10.0 && finalWaist < 5.0,
				"023041 late WAIST must NOT suffer opposite-sign positive blowup (max=$maxWaistPosDeg, final=$finalWaist)",
			)
			assertTrue(
				maxLshDeg < 18.0,
				"023041 late L_SH must NOT suffer +21 deg median-contagion blowup (max=$maxLshDeg)",
			)
		} finally {
			ah.stopWorker()
		}
	}

	// =========================================================================
	// ITEM 2: BgRef F4_G45_acc24_halfLR synthetic matrix, budget, 0 B/slice & real captures
	// =========================================================================

	/**
	 * Invariant: Item 2 (`F4_G45_acc24_halfLR`) preserves exact Bayes `2.0 / 2.5 cm` grip prior,
	 * solves per-segment `min_phi` across pure `YAW` resets, rejects desk-rest bins via `G45`,
	 * accumulates exiting slices up to `accW <= 24.0` (clearing on `> 5.5 cm` divergence, mount
	 * reset, and `G6` switch), gates `0.5x` L+R pooling on `>= 4` clean bins and `|L - R| <= 3.5 cm`
	 * safely across `0/1/2 x 0/1/2` topologies, keeps `totalAllocatedBytes() <= 6.50 MiB`, and
	 * executes paced solves at strictly `0 B/slice`.
	 * Tier: Tier 1 (6 independent synthetic cases parallelized in bounded pool; `ThreadMXBean`
	 * budget/alloc check runs cleanly on caller thread).
	 */
	@Test
	fun testItem2F4G45Acc24HalfLrSyntheticMatrixBudgetAndZeroAlloc() {
		// 1. Verify exact Bayes 2.0 / 2.5 cm prior constants are preserved (never relaxed!)
		assertEquals(
			0.025,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_HMM_GRIP_CTRL_SIG_M") as Double,
			1e-12,
			"Exact Bayes sigma_ctrl = 0.025 m must be preserved",
		)
		assertEquals(
			0.095,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_HMM_GRIP_CTRL_M") as Double,
			1e-12,
			"Controller grip offset = 0.095 m must be preserved",
		)
		assertEquals(
			24.0,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_DEFF_ACC_W_MAX") as Double,
			1e-12,
			"Exiting-slice accumulator cap must be 24.0",
		)
		assertEquals(
			0.055,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_DEFF_DIV_GUARD_M") as Double,
			1e-12,
			"Divergence guard threshold must be 0.055 m (5.5 cm)",
		)
		assertEquals(
			0.035,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_DEFF_LR_GATE_M") as Double,
			1e-12,
			"L+R pooling consistency gate must be 0.035 m (3.5 cm)",
		)
		assertEquals(
			0.5,
			getStaticConst(BackgroundReferenceEstimator::class.java, "ARM_DEFF_LR_WEIGHT") as Double,
			1e-12,
			"L+R pooling weight must be 0.5x",
		)

		data class CaseCheck(val name: String, val ok: Boolean, val detail: String)

		val tasks = listOf(
			// A. Per-segment min_phi across pure YAW reset (no cross-reset smearing)
			Callable {
				val est = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.335
					rig.armDeffM[1] = 0.335
					rig.psiDriftDeg[7] = 18.0
					rig.psiDriftDeg[8] = -20.0
					feedRig(est, rig, 0.0, 52.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					est.onYawReset()
					rig.psiDriftDeg[7] = -4.0
					rig.psiDriftDeg[8] = 8.0
					feedRig(est, rig, 52.0, 52.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					val ok = est.solveOnceForTest(paced = false)
					val res = est.getLatestResult()
					val dL = res.armCtrlDeffM[0].toDouble()
					val dR = res.armCtrlDeffM[1].toDouble()
					val good = ok &&
						res.armCtrlActiveMask == 3 &&
						abs(dL - 0.335) < 0.015 &&
						abs(dR - 0.335) < 0.015 &&
						abs(wrapDeg(res.psiBgDeg[8] - 8.0)) < 5.0
					CaseCheck("per_seg_min_phi_across_yaw_reset", good, "mask=${res.armCtrlActiveMask}, dL=$dL, dR=$dR, psiR=${res.psiBgDeg[8]}")
				} finally {
					est.releaseBuffers()
				}
			},
			// B. G45-clean d_eff desk rejection (desk-rested bins excluded from d_eff)
			Callable {
				val est = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.335
					rig.armDeffM[1] = 0.335
					feedRig(est, rig, 0.0, 56.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					// 40 s of desk-rested hands on both arms must be rejected by G45 precheck
					feedRig(est, rig, 56.0, 40.0, leftArmMode = ARM_DESK_REST, rightArmMode = ARM_DESK_REST, lHandOk = true, rHandOk = true)
					val ok = est.solveOnceForTest(paced = false)
					val res = est.getLatestResult()
					val dL = res.armCtrlDeffM[0].toDouble()
					val dR = res.armCtrlDeffM[1].toDouble()
					val g45OkBins = readBinG45OkCount(est, 12)
					val good = ok &&
						g45OkBins in 4..8 &&
						abs(dL - 0.335) < 0.016 &&
						abs(dR - 0.335) < 0.016
					CaseCheck(
						"g45_desk_rejection_deff",
						good,
						"ok=$ok, g45OkBins=$g45OkBins (expected 4..8 of 12), dL=$dL, dR=$dR (expected ~0.335)",
					)
				} finally {
					est.releaseBuffers()
				}
			},
			// C. Cross-window exiting-slice accumulation (accW <= 24) + > 5.5 cm divergence guard + mount reset clear
			Callable {
				val est = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.335
					rig.armDeffM[1] = 0.335
					var tCur = 0.0
					// Fill initial 300 s + 5 sliding 60 s strides so exiting slices accumulate
					feedRig(est, rig, tCur, 300.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					tCur += 300.0
					assertTrue(est.solveOnceForTest(paced = false))
					var maxAccW = 0.0
					repeat(5) {
						feedRig(est, rig, tCur, 60.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
						tCur += 60.0
						assertTrue(est.solveOnceForTest(paced = false))
						val w = readArenaArmDeffAccW(est)
						maxAccW = max(maxAccW, max(w[0], w[1]))
					}
					val accBeforeSwitch = readArenaArmDeffAccW(est)
					val dBefore = est.getLatestResult().armCtrlDeffM[1].toDouble()

					// Now jump d_eff by -7.0 cm (0.335 -> 0.265 m, > 5.5 cm divergence guard) for a full 300 s window
					rig.armDeffM[0] = 0.265
					rig.armDeffM[1] = 0.265
					feedRig(est, rig, tCur, 300.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					tCur += 300.0
					assertTrue(est.solveOnceForTest(paced = false))
					val dAfterSwitch = est.getLatestResult().armCtrlDeffM[1].toDouble()

					// Mounting reset clears armDeffAccW & armDeffAccLoss to 0.0
					est.onMountingReset(yawResetIncluded = true)
					val accAfterMount = readArenaArmDeffAccW(est)
					val lossAfterMount = readArenaArmDeffAccLoss(est)
					val lossZero = lossAfterMount.all { it == 0f }

					val good = accBeforeSwitch[1] > 2.0 &&
						maxAccW <= 24.0 + 1e-9 &&
						abs(dBefore - 0.335) < 0.015 &&
						abs(dAfterSwitch - 0.265) < 0.025 &&
						accAfterMount[0] == 0.0 &&
						accAfterMount[1] == 0.0 &&
						lossZero
					CaseCheck(
						"acc24_divergence_and_mount_clear",
						good,
						"accBefore=${accBeforeSwitch[1]}, maxAccW=$maxAccW, dBefore=$dBefore, dAfter=$dAfterSwitch, accMount=${accAfterMount.contentToString()}",
					)
				} finally {
					est.releaseBuffers()
				}
			},
			// D. G6 mid-window optical <-> controller switch (> 5 cm) clears accumulator cleanly
			Callable {
				val est = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.36
					rig.armDeffM[1] = 0.36
					feedRig(est, rig, 0.0, 200.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					assertTrue(est.solveOnceForTest(paced = false))
					// Mid-window drop of 9 cm (controller -> optical hand)
					rig.armDeffM[1] = 0.27
					feedRig(est, rig, 200.0, 120.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					val ok = est.solveOnceForTest(paced = false)
					val res = est.getLatestResult()
					val accW = readArenaArmDeffAccW(est)
					val good = ok &&
						res.armCtrlDeffM[1].isFinite() &&
						res.armCtrlDeffM[1] < 0.32f &&
						accW[1] <= 1e-6
					CaseCheck("g6_switch_clears_acc", good, "dR=${res.armCtrlDeffM[1]}, accWR=${accW[1]}")
				} finally {
					est.releaseBuffers()
				}
			},
			// E. 0.5x gated L+R pooling rejects asymmetric |L - R| > 3.5 cm (controller vs optical hand)
			Callable {
				val est = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.365 // controller on left
					rig.armDeffM[1] = 0.270 // optical hand on right (9.5 cm apart > 3.5 cm gate!)
					feedRig(est, rig, 0.0, 80.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
					val ok = est.solveOnceForTest(paced = false)
					val res = est.getLatestResult()
					val dL = res.armCtrlDeffM[0].toDouble()
					val dR = res.armCtrlDeffM[1].toDouble()
					val good = ok && res.armCtrlActiveMask == 3 && dL > 0.340 && dR < 0.300 && (dL - dR) > 0.055
					CaseCheck("lr_asymmetric_gate_blocks_pooling", good, "dL=$dL, dR=$dR, diff=${dL - dR}")
				} finally {
					est.releaseBuffers()
				}
			},
			// F. 0/1/2 x 0/1/2 mixed-mode safety (1 arm + 1 ctrl, 2 arms + 1 ctrl, 0 arms + 2 ctrl)
			Callable {
				val est1 = newBgRef(armFixB = true)
				val est2 = newBgRef(armFixB = true)
				val est0 = newBgRef(armFixB = true)
				try {
					val rig = Wave4SyntheticRig()
					rig.armDeffM[0] = 0.335
					rig.armDeffM[1] = 0.335
					// 1 arm (L only) + 1 ctrl (L only)
					feedRig(est1, rig, 0.0, 64.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE, lHandOk = true, rHandOk = false, hasLeftArm = true, hasRightArm = false)
					val ok1 = est1.solveOnceForTest(paced = false)
					val r1 = est1.getLatestResult()
					// 2 arms + 1 ctrl (R only)
					feedRig(est2, rig, 0.0, 64.0, leftArmMode = ARM_NONE, rightArmMode = ARM_ACTIVE, lHandOk = false, rHandOk = true, hasLeftArm = true, hasRightArm = true)
					val ok2 = est2.solveOnceForTest(paced = false)
					val r2 = est2.getLatestResult()
					// 0 arms + 2 ctrl
					feedRig(est0, rig, 0.0, 64.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true, hasLeftArm = false, hasRightArm = false)
					val ok0 = est0.solveOnceForTest(paced = false)
					val r0 = est0.getLatestResult()
					val good = ok1 &&
						r1.armCtrlActiveMask == 1 &&
						abs(r1.armCtrlDeffM[0] - 0.335f) < 0.018f &&
						ok2 &&
						r2.armCtrlActiveMask == 2 &&
						abs(r2.armCtrlDeffM[1] - 0.335f) < 0.018f &&
						ok0 &&
						r0.armCtrlActiveMask == 0
					CaseCheck("mixed_mode_0_1_2_topology_safety", good, "m1=${r1.armCtrlActiveMask}, m2=${r2.armCtrlActiveMask}, m0=${r0.armCtrlActiveMask}")
				} finally {
					est1.releaseBuffers()
					est2.releaseBuffers()
					est0.releaseBuffers()
				}
			},
		)

		val results = runParallelOrdered(tasks)
		for (r in results) {
			assertTrue(r.ok, "Item 2 case [${r.name}] failed: ${r.detail}")
		}

		// 2. Arena + publish buffers totalAllocatedBytes() <= 6.50 MiB AND 0 B/slice steady-state alloc
		val estBudget = newBgRef(armFixB = true)
		try {
			val rig = Wave4SyntheticRig()
			rig.armDeffM[0] = 0.34
			rig.armDeffM[1] = 0.34
			feedRig(estBudget, rig, 0.0, 64.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
			val totalBytes = estBudget.totalAllocatedBytes()
			assertTrue(
				totalBytes <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
				"totalAllocatedBytes() must stay <= 6.50 MiB (${BackgroundReferenceEstimator.MAX_ARENA_BYTES} B), got $totalBytes B",
			)
			repeat(3) { assertTrue(estBudget.solveOnceForTest(paced = false)) }
			assertTrue(estBudget.solveOnceForTest(paced = true))
			val tmx = ManagementFactory.getThreadMXBean() as ThreadMXBean
			val tid = Thread.currentThread().id
			val bPre0 = tmx.getThreadAllocatedBytes(tid)
			val bPre1 = tmx.getThreadAllocatedBytes(tid)
			val callCost = bPre1 - bPre0
			val before = tmx.getThreadAllocatedBytes(tid)
			assertTrue(estBudget.solveOnceForTest(paced = true))
			val after = tmx.getThreadAllocatedBytes(tid)
			val netBytes = (after - before) - callCost
			assertEquals(0L, netBytes, "Steady-state paced F4_G45_acc24_halfLR solve must allocate 0 B/slice (got $netBytes B)")
		} finally {
			estBudget.releaseBuffers()
		}
	}

	/**
	 * Invariant: Real captures `234953` (`R_UA`) and `065729` execute cleanly under
	 * `F4_G45_acc24_halfLR` with zero flips, zero `d_eff` bound hits on both active arms, and
	 * `234953 R_UA` shifting below default `0.397 m` toward its true grip length.
	 * Tier: Tier 1 (2 real captures executed in parallel via bounded thread pool, `assumeTrue` gated).
	 */
	@Test
	fun testItem2RealCaptures234953And065729Parallel() {
		val f234953 = File(REC_234953)
		val f065729 = File(REC_065729)
		assumeTrue(f234953.exists() && f065729.exists(), "Local recordings 234953 / 065729 not present")

		data class ClipSummary(
			val name: String,
			val nSolves: Int,
			val activeLeftCount: Int,
			val activeRightCount: Int,
			val minDeffL: Double,
			val maxDeffL: Double,
			val medDeffL: Double,
			val minDeffR: Double,
			val maxDeffR: Double,
			val medDeffR: Double,
			val boundHitsL: Int,
			val boundHitsR: Int,
			val maxStepJumpLDeg: Double,
			val maxStepJumpRDeg: Double,
		)

		fun runClip(name: String, file: File, tStartS: Double, tEndS: Double, strideS: Double = 60.0): ClipSummary {
			val metaFile = File(file.parentFile, file.nameWithoutExtension + ".meta.json")
			val lLa = if (metaFile.isFile) parseMetaDouble(metaFile.readText(Charsets.UTF_8), "lowerArmLength", 0.25) else 0.25
			val solves = replaySlimebinIntoBgRef(file, tStartS, tEndS, strideS = strideS, armFixB = true)
			val dLo = max(0.05, lLa - 0.06)
			val dHi = lLa + 0.145
			val lDeffs = ArrayList<Double>()
			val rDeffs = ArrayList<Double>()
			var actL = 0
			var actR = 0
			var boundHitsL = 0
			var boundHitsR = 0
			var maxJumpL = 0.0
			var maxJumpR = 0.0
			var prevPsiL = Double.NaN
			var prevRcL = -1
			var prevPsiR = Double.NaN
			var prevRcR = -1
			for (res in solves) {
				if ((res.armCtrlActiveMask and 1) != 0) {
					actL++
					val dL = res.armCtrlDeffM[0].toDouble()
					assertTrue(dL.isFinite(), "$name non-finite armCtrlDeffM[0]")
					lDeffs.add(dL)
					if (dL <= dLo + 0.002 || dL >= dHi - 0.002) boundHitsL++
					val psiL = res.psiBgDeg[IkDefaults.IMU_L_UA]
					assertTrue(psiL.isFinite(), "$name non-finite psiBgDeg[L_UA]")
					if (prevPsiL.isFinite() && res.rc == prevRcL) {
						maxJumpL = max(maxJumpL, abs(wrapDeg(psiL - prevPsiL)))
					}
					prevPsiL = psiL
					prevRcL = res.rc
				}
				if ((res.armCtrlActiveMask and 2) != 0) {
					actR++
					val dR = res.armCtrlDeffM[1].toDouble()
					assertTrue(dR.isFinite(), "$name non-finite armCtrlDeffM[1]")
					rDeffs.add(dR)
					if (dR <= dLo + 0.002 || dR >= dHi - 0.002) boundHitsR++
					val psiR = res.psiBgDeg[IkDefaults.IMU_R_UA]
					assertTrue(psiR.isFinite(), "$name non-finite psiBgDeg[R_UA]")
					if (prevPsiR.isFinite() && res.rc == prevRcR) {
						maxJumpR = max(maxJumpR, abs(wrapDeg(psiR - prevPsiR)))
					}
					prevPsiR = psiR
					prevRcR = res.rc
				}
			}
			lDeffs.sort()
			rDeffs.sort()
			val medL = if (lDeffs.isEmpty()) Double.NaN else lDeffs[lDeffs.size / 2]
			val minL = lDeffs.firstOrNull() ?: Double.NaN
			val maxL = lDeffs.lastOrNull() ?: Double.NaN
			val medR = if (rDeffs.isEmpty()) Double.NaN else rDeffs[rDeffs.size / 2]
			val minR = rDeffs.firstOrNull() ?: Double.NaN
			val maxR = rDeffs.lastOrNull() ?: Double.NaN
			return ClipSummary(
				name, solves.size, actL, actR,
				minL, maxL, medL, minR, maxR, medR,
				boundHitsL, boundHitsR, maxJumpL, maxJumpR,
			)
		}

		val summaries = runParallelOrdered(
			listOf(
				Callable { runClip("234953", f234953, 0.0, 1300.0, strideS = 60.0) },
				// 065729 is predominantly lying; strideS=30 s (2x coarser than production 15 s) avoids straddling its brief [855..885 s] upright window
				Callable { runClip("065729", f065729, 0.0, 2230.0, strideS = 30.0) },
			),
		)

		val s234953 = summaries[0]
		assertTrue(s234953.nSolves >= 8, "Expected >= 8 solves on 234953, got ${s234953.nSolves}")
		assertTrue(s234953.activeLeftCount >= 3, "Expected active L_UA arm controller on 234953, got ${s234953.activeLeftCount}")
		assertTrue(s234953.activeRightCount >= 3, "Expected active R_UA arm controller on 234953, got ${s234953.activeRightCount}")
		assertEquals(0, s234953.boundHitsL, "234953 L_UA must have 0 d_eff bound hits (min=${s234953.minDeffL}, max=${s234953.maxDeffL})")
		assertEquals(0, s234953.boundHitsR, "234953 R_UA must have 0 d_eff bound hits (min=${s234953.minDeffR}, max=${s234953.maxDeffR})")
		assertTrue(s234953.medDeffR < 0.388, "234953 R_UA median d_eff should adapt below default prior, got ${s234953.medDeffR}")
		assertTrue(s234953.maxStepJumpLDeg < 60.0, "234953 L_UA must have 0 yaw flips, maxJumpL=${s234953.maxStepJumpLDeg}")
		assertTrue(s234953.maxStepJumpRDeg < 60.0, "234953 R_UA must have 0 yaw flips, maxJumpR=${s234953.maxStepJumpRDeg}")

		val s065729 = summaries[1]
		assertTrue(s065729.nSolves >= 8, "Expected >= 8 solves on 065729, got ${s065729.nSolves}")
		assertTrue(
			s065729.activeRightCount >= 2,
			"Expected active R_UA arm controller solves on 065729 (got L=${s065729.activeLeftCount}, R=${s065729.activeRightCount})",
		)
		assertEquals(0, s065729.boundHitsR, "065729 R_UA must have 0 d_eff bound hits (min=${s065729.minDeffR}, max=${s065729.maxDeffR})")
		assertTrue(s065729.maxStepJumpRDeg < 60.0, "065729 R_UA must have 0 yaw flips, maxJumpR=${s065729.maxStepJumpRDeg}")
		if (s065729.activeLeftCount > 0) {
			assertEquals(0, s065729.boundHitsL, "065729 L_UA must have 0 d_eff bound hits (min=${s065729.minDeffL}, max=${s065729.maxDeffL})")
			assertTrue(s065729.maxStepJumpLDeg < 60.0, "065729 L_UA must have 0 yaw flips, maxJumpL=${s065729.maxStepJumpLDeg}")
		}
	}

	// =========================================================================
	// ITEM 3 STAGE 1: P0 Edge-Blackout Fix, Arm-Only Trap & MOUNTING_ONLY Clear
	// =========================================================================

	/**
	 * Invariant: Item 3 Stage 1 (P0 blackout fix):
	 *  - In `AHR.buildFactorGraphSvf4Result`, unlocked body edges (`0..5, 8`) fall back cleanly
	 *    to `calYaw = 0.0` (`infC = infTstE`), while arm edges `E6/E7` stay gated.
	 *  - In `BgRef`, unlocked body edges fall back to `0.0` (no post-reset blackout), and locking
	 *    ONLY arm edges `E6/E7` while `0/7` body edges are locked does NOT set `anyLocked` or
	 *    poison `calPriorRc`.
	 *  - In `AHR`, `MOUNTING_ONLY` (`onMountingReset(yawResetIncluded = false)`) clears stale
	 *    `calEdgeYaw` to `0.0`, locks body edges `0..5, 8` at `0.0`, keeps `E6/E7` unlocked, and
	 *    sets `calLockedByMountOnly = true`.
	 * Tier: Tier 1 (parallel-safe, < 1 s).
	 */
	@Test
	fun testItem3Stage1EdgeBlackoutFixArmOnlyTrapAndMountOnlyClear() {
		// Part A: AHR buildFactorGraphSvf4Result unlocked body fallback vs E6/E7 arm gating
		val dTst = DoubleArray(9)
		val infTst = DoubleArray(9) { 500.0 }
		val rTst = DoubleArray(9) { 0.96 }
		// Inject true +12 deg drift on WAIST..R_SH relative to HMD, and bogus +30 deg on E6/E7 arms
		val trueDriftRad = 12.0 * DEG
		dTst[0] = 0.0 // HIP->WAIST aligned
		dTst[1] = 0.0 // WAIST->CHEST aligned
		dTst[2] = 0.0
		dTst[3] = 0.0
		dTst[4] = 0.0
		dTst[5] = 0.0
		dTst[6] = 30.0 * DEG // uncalibrated scapula bias on L_UA
		dTst[7] = -30.0 * DEG // uncalibrated scapula bias on R_UA
		dTst[8] = 0.0
		val svfUnlocked = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dTst,
			infTst = infTst,
			rTst = rTst,
			dChTst = trueDriftRad,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { false }, // ALL edges unlocked!
			calEdgeYaw = DoubleArray(9) { 0.5 }, // stale non-zero values must be ignored when unlocked
			calEdgeInfo = DoubleArray(9) { 0.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		// Body edges 0..5, 8 must NOT be blacked out: HIP..R_SH must all receive ~+12 deg from CHEST anchor
		for (k in 0..6) {
			assertTrue(svfUnlocked.nodeInfo[k] >= 180.0, "Body slot $k must NOT be blacked out when calEdgeLocked=false (info=${svfUnlocked.nodeInfo[k]})")
			assertTrue(abs(svfUnlocked.corObsDeg[k] - 12.0) < 1.0, "Body slot $k must solve to ~+12 deg, got ${svfUnlocked.corObsDeg[k]}")
		}
		// Arm edges E6/E7 MUST stay gated (not solved / not pulled by bogus +-30 deg scapula bias)
		assertEquals(0.0, svfUnlocked.nodeInfo[IkDefaults.IMU_L_UA], 1e-6, "Unlocked arm E6 must stay gated (nodeInfo[7] == 0)")
		assertEquals(0.0, svfUnlocked.nodeInfo[IkDefaults.IMU_R_UA], 1e-6, "Unlocked arm E7 must stay gated (nodeInfo[8] == 0)")

		// Part A2: While inside active [0, 60 s] cal window (inCalWindow = true), unlocked body edge E3 MUST
		// stay skipped instead of mixing calYaw=0.0 with already-locked child edge E5 (calYaw=-12.7 deg).
		val partialLocked = booleanArrayOf(true, true, true, false, true, true, false, false, true)
		val partialCalYaw = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, -12.7 * DEG, 0.0, 0.0, 0.0)
		val partialCalInfo = DoubleArray(9) { e -> if (partialLocked[e]) 500.0 else 0.0 }
		val svfInCal = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dTst,
			infTst = infTst,
			rTst = rTst,
			dChTst = trueDriftRad,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = partialLocked,
			calEdgeYaw = partialCalYaw,
			calEdgeInfo = partialCalInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
			inCalWindow = true,
		)
		assertEquals(0.0, svfInCal.nodeInfo[IkDefaults.IMU_R_THIGH], 1e-6, "In-cal unlocked E3 must stay skipped (no mixed debias on R_THIGH)")
		assertEquals(0.0, svfInCal.nodeInfo[IkDefaults.IMU_R_SHIN], 1e-6, "In-cal unlocked E3 must not bridge locked E5 with mixed debias")
		assertTrue(svfInCal.nodeInfo[IkDefaults.IMU_L_THIGH] >= 180.0, "Locked body edges must still solve during inCalWindow")

		// Part B: BgRef skips unlocked body edges inside [0, 60 s] active cal_debias, falls back to 0.0 after > 60 s,
		// and arm-only lock does NOT set anyLocked or poison calPriorRc.
		val estInCal = newBgRef(armFixB = false)
		try {
			estInCal.useCalDebias = true
			estInCal.setCalibratedMountingMode(false)
			val rigInCal = Wave4SyntheticRig()
			feedRig(estInCal, rigInCal, 0.0, 20.0)
			estInCal.onYawReset()
			rigInCal.psiDriftDeg.fill(14.0)
			// 22 s static torso covers calEndS=20 s (0/7 body edges lock) followed by 18 s walk (durS=40 s <= 60 s)
			rigInCal.staticTorso = true
			feedRig(estInCal, rigInCal, 20.0, 22.0)
			rigInCal.staticTorso = false
			feedRig(estInCal, rigInCal, 42.0, 18.0)
			assertTrue(estInCal.solveOnceForTest(paced = false), "In-cal-window BgRef solve must complete")
			val resInCal = estInCal.getLatestResult()
			assertEquals(
				BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
				resInCal.obsState[IkDefaults.IMU_HIP],
				"Inside [0, 60 s] active cal_debias, unlocked body edges must stay skipped instead of falling back to 0.0",
			)
		} finally {
			estInCal.releaseBuffers()
		}

		val est = newBgRef(armFixB = false)
		try {
			est.useCalDebias = true
			est.setCalibratedMountingMode(false)
			val rig = Wave4SyntheticRig()
			// Segment 0: short pre-reset active motion
			feedRig(est, rig, 0.0, 20.0)
			// Pure YAW reset -> Segment 1 starts with 65 s of static torso (0/7 body edges lock calEdgeLocked!),
			// followed by 45 s of vigorous walking with +14 deg drift on HIP..R_SH.
			est.onYawReset()
			rig.psiDriftDeg.fill(14.0)
			rig.staticTorso = true
			// Move arms only during first 65 s while body stands completely still
			feedRig(est, rig, 20.0, 65.0, leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE)
			// Now walk strongly after the 60 s cal window has passed
			rig.staticTorso = false
			feedRig(est, rig, 85.0, 50.0)
			assertTrue(est.solveOnceForTest(paced = false), "Post-quiet-start BgRef solve must succeed")
			val res = est.getLatestResult()
			// Body slots MUST NOT be blacked out: HIP/CHEST/shins must be observable/bridged (not UNOBSERVABLE) and track +14 deg
			assertTrue(
				res.obsState[IkDefaults.IMU_HIP] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
				"Unlocked body edges must fall back to calYaw=0.0 instead of blacking out HIP (obsState=${res.obsState[IkDefaults.IMU_HIP]})",
			)
			assertTrue(
				res.sigmaBgDeg[IkDefaults.IMU_HIP] < 10.0,
				"Unlocked body edges must keep tight HIP uncertainty (< 10 deg), got ${res.sigmaBgDeg[IkDefaults.IMU_HIP]}",
			)
			assertTrue(
				abs(res.psiBgDeg[IkDefaults.IMU_HIP] - 14.0) < 3.5,
				"Unlocked body fallback in BgRef must recover HIP ~+14 deg, got ${res.psiBgDeg[IkDefaults.IMU_HIP]}",
			)
			// Verify arm-only lock cannot poison calPriorRc: no calPrior entry with all body edges false
			val calYawOut = DoubleArray(9)
			val calLockedOut = BooleanArray(9)
			val hasRow = est.copyCalEdgePriorForRcForTest(res.rc, calYawOut, calLockedOut)
			if (hasRow) {
				val anyBodyLocked = (0 until 9).any { e -> e != 6 && e != 7 && calLockedOut[e] }
				assertTrue(anyBodyLocked, "Arm-only lock must NEVER commit an all-unlocked body row into calPriorRc")
			}
		} finally {
			est.releaseBuffers()
		}

		// Part C: AHR MOUNTING_ONLY clears stale calEdgeYaw to 0.0, locks body 0..5, 8, leaves E6/E7 unlocked
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		try {
			setPrivateField(ah, "calLocked", true)
			val calLockedArr = getPrivateField(ah, "calEdgeLocked") as BooleanArray
			val calYawArr = getPrivateField(ah, "calEdgeYaw") as DoubleArray
			calLockedArr.fill(true)
			for (e in 0 until 9) calYawArr[e] = 0.25 * (e + 1)
			ah.onMountingReset(yawResetIncluded = false)
			assertTrue(getPrivateField(ah, "calLocked") as Boolean, "MOUNTING_ONLY must keep calLocked = true")
			assertTrue(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "MOUNTING_ONLY must set calLockedByMountOnly = true")
			for (e in 0 until 9) {
				assertEquals(0.0, calYawArr[e], 1e-12, "MOUNTING_ONLY must clear stale calEdgeYaw[$e] to 0.0")
				if (e == 6 || e == 7) {
					assertFalse(calLockedArr[e], "MOUNTING_ONLY must leave arm edge E$e unlocked")
				} else {
					assertTrue(calLockedArr[e], "MOUNTING_ONLY must lock body edge E$e at 0.0")
				}
			}
		} finally {
			ah.stopWorker()
		}
	}

	/**
	 * Invariant: Fix #1 (`hasBgTarget` floor preservation): when `stepMheDt` drains `bgDeltaDeg`
	 * to `0.0` during transient `bgSidewaysGazeActive` (so `bgFusionActive == false` while
	 * `hasBgTarget == true`), `computeCombinedTargetLocked` keeps the `+/-0.15 deg` floor on body
	 * slots with `|appliedYawDeg| > 1.5 deg` instead of exposing `target_zero_bleed = 0.000 deg`.
	 * Tier: Tier 1 (parallel-safe, < 0.2 s).
	 */
	@Test
	fun testHasBgTargetPreservesFloorDuringSidewaysGazeDrain() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap, cachedOriNet)
		try {
			ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, sidewaysGaze = false)
			val initYaw = DoubleArray(9)
			initYaw[IkDefaults.IMU_R_SHIN] = 5.0
			ah.setAppliedYawDegForTest(initYaw)
			ah.setTargetSafeDegForTest(DoubleArray(9))

			val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult()
			bgRes.valid = true
			bgRes.rc = 0
			bgRes.solveSeq = 1L
			bgRes.tPubSec = 100.0
			for (k in 0 until 7) {
				bgRes.obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				bgRes.sigmaBgDeg[k] = 2.0
				bgRes.lsPub9x9[k * 9 + k] = 400.0
			}
			bgRes.psiBgDeg[IkDefaults.IMU_R_SHIN] = 2.0
			for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) bgRes.minEigBg[e] = 30.0

			// Engage BgRef fusion so hasBgTarget=true and bgDeltaDeg[R_SH] steps negative (~ -0.05 deg)
			assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.0, dtS = 0.05), "Initial BgRef fusion step must activate")
			val bgDeltaBefore = ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_R_SHIN]
			assertTrue(bgDeltaBefore < -1e-4, "Expected negative bgDeltaDeg[R_SH] before gaze hold, got $bgDeltaBefore")

			// Transient sideways gaze drops bgFusionActive -> false while keeping hasBgTarget = true
			ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, sidewaysGaze = true, liveSidewaysGaze = true)
			assertFalse(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.05, dtS = 0.02), "Sideways gaze must deactivate BgRef fusion")

			// Step MHE toward tgtOn=0.0 until handoff drains bgDeltaDeg[R_SH] completely to 0.000
			var drained = false
			for (step in 0 until 100) {
				ah.stepMheDtForTest(0.02)
				val curApp = ah.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)
				val curBg = ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_R_SHIN]
				val curComb = ah.getCombinedTargetYawDegCopy()[IkDefaults.IMU_R_SHIN]
				assertTrue(
					curApp <= 1.5 || curComb >= 0.15 - 1e-9,
					"target_zero_bleed at step=$step: applied=$curApp, bgDelta=$curBg, combTarget=$curComb (must stay >= +0.15 deg)",
				)
				if (abs(curBg) <= 1e-9 && curApp > 1.5) {
					drained = true
					assertEquals(0.15, curComb, 1e-9, "Combined target must clamp to +0.15 deg on exact bgDelta==0 drain tick")
					break
				}
			}
			assertTrue(drained, "Expected MHE handoff to drain bgDeltaDeg[R_SH] to 0.0 while appliedYawDeg > 1.5")

			// Clearing BgRef delta drops hasBgTarget -> false, cleanly releasing the +/-0.15 floor
			ah.clearBackgroundDelta()
			assertEquals(0.0, ah.getCombinedTargetYawDegCopy()[IkDefaults.IMU_R_SHIN], 1e-9, "Cleared BgRef must expose online target 0.0")
		} finally {
			ah.stopWorker()
		}
	}

	// =========================================================================
	// ITEM 3 STAGE 2: Provenance, Lockstep, Corroborated Causal Continuity & 105837 Parity
	// =========================================================================

	/**
	 * Invariant: Item 3 Stage 2 (Soft-Hint Manual `YAW` Reset):
	 *  - `sharkMountingCalibrated` is set ONLY by SHARK calibration apply, persisted in
	 *    `IkHeadingConfig`, logged in `HighRateRecorder.writeMetadataJson()`, preserved across
	 *    `onYawReset()`, and cleared on manual `resetTrackersMounting` / `clearTrackersMounting` /
	 *    `resetTrackersFull` / `resetAllLearnedState`.
	 *  - `AHR` and `BgRef` stay in strict lockstep via `setCalibratedMountingMode`.
	 *  - Corroborated Causal Continuity (`alpha = I_post / (I_post + I_conf)`) holds `0.00 deg`
	 *    at stand, smoothly recovers `-15 deg` duck-foot shin error on walk, holds `0.00 deg`
	 *    (no `-38.9 deg` yank) on `40 deg` pre-tap strap slip at stand, and breaks cleanly on walk.
	 *  - Uncalibrated mode (`calibrated == false`) keeps exact `0.00 deg` parity on real `105837`.
	 * Tier: Tier 1 (3 continuity regimes executed in parallel; temp-dir config & recorder isolated).
	 */
	@Test
	fun testItem3Stage2ProvenanceLockstepCorroboratedContinuityAndUncalParity(@TempDir tempDir: File) {
		// Part A: Provenance flag lifecycle, IkHeadingConfig persistence, lockstep & HighRateRecorder metadata JSON
		val cfgPath = tempDir.toPath().resolve("ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgPath)
		val cfgTrue = IkHeadingConfig(sharkMountingCalibrated = true)
		assertTrue(cfgTrue.copy().sharkMountingCalibrated, "IkHeadingConfig.copy() must preserve sharkMountingCalibrated")
		cfgMgr.save(cfgTrue)
		val cfgReloaded = IkHeadingConfigManager(cfgPath).load()
		assertTrue(cfgReloaded.sharkMountingCalibrated, "IkHeadingConfigManager must persist and reload sharkMountingCalibrated=true")

		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val mgr = skel.ikHeadingManager
		try {
			// Fresh uncalibrated default is false
			assertFalse(mgr.isSharkMountingCalibrated(), "Default sharkMountingCalibrated must be false")
			assertFalse(mgr.autoHeading.isCalibratedMountingMode(), "AHR calibratedMountingMode must start false")
			assertFalse(mgr.backgroundReferenceEstimator.isCalibratedMountingMode(), "BgRef calibratedMountingMode must start false")

			// Real SHARK ContinuousMountingCalibrator capture -> stop & apply sets sharkMountingCalibrated = true
			mgr.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					strapAdaptationEnabled = true,
					backgroundReferenceEstimatorEnabled = true,
					onlineMountingEnabled = false,
					seatedDriftEnabled = false,
					sharkMountingCalibrated = false,
				),
			)
			mgr.handleMountingAction("start")
			val truePhiDeg = doubleArrayOf(20.0, -35.0, 45.0, -30.0, 40.0, -50.0, 25.0, 60.0, -65.0)
			val rmTrueT = Array(9) { k -> transpose3(rotYMat(-truePhiDeg[k] * DEG)) }
			var nowNs = System.nanoTime() + 1_000_000L
			val dtNs = 20_000_000L
			for (step in 0 until 750) { // 15.0 s: settle + standLock + squat
				val tl = step * 0.02
				val squatS = if (tl in 5.0..12.0) sin(PI * (tl - 5.0) / 7.0) else 0.0
				head.position = Vector3(0f, (1.65 - 0.50 * squatS).toFloat(), 0f)
				head.setRotation(Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-45.0 * squatS * DEG)
						k == 3 || k == 4 -> (60.0 * squatS * DEG)
						k == 5 || k == 6 -> (-30.0 * squatS * DEG)
						else -> (-32.0 * squatS * DEG)
					}
					imus[k].setRotation(IkMath.mat3ToQuat(mul3(rotXMat(segP), rmTrueT[k])))
					imus[k].setAcceleration(Vector3.NULL)
				}
				mgr.preUpdatePose(nowNs)
				nowNs += dtNs
			}
			mgr.handleMountingAction("stop")

			assertTrue(mgr.isSharkMountingCalibrated(), "SHARK mounting apply must set sharkMountingCalibrated = true")
			assertTrue(mgr.autoHeading.isCalibratedMountingMode(), "AHR must lockstep calibratedMountingMode = true")
			assertTrue(mgr.backgroundReferenceEstimator.isCalibratedMountingMode(), "BgRef must lockstep calibratedMountingMode = true")
			assertTrue(mgr.configManager.config.sharkMountingCalibrated, "Config must persist sharkMountingCalibrated = true")
			val ahrLocked = mgr.autoHeading.getCalEdgeLockedForTest()
			for (e in 0 until 9) {
				if (e == 6 || e == 7) {
					assertFalse(ahrLocked[e], "Calibrated lockstep must keep arm edge E$e unlocked")
				} else {
					assertTrue(ahrLocked[e], "Calibrated lockstep must immediately lock body edge E$e at 0.0")
				}
			}

			// HighRateRecorder.writeMetadataJson() logs sharkMountingCalibrated: true
			val recDir1 = File(tempDir, "rec_cal_true")
			val rec1 = HighRateRecorder(skel, outputDir = recDir1, autoWatchTrigger = false)
			val bin1 = rec1.startRecording()
			rec1.stopRecording()
			val meta1 = File(recDir1, bin1.nameWithoutExtension + ".meta.json").readText(Charsets.UTF_8)
			assertTrue(
				meta1.contains("\"sharkMountingCalibrated\": true"),
				"HighRateRecorder .meta.json must log sharkMountingCalibrated=true",
			)

			// Pure YAW reset MUST preserve sharkMountingCalibrated == true and lockstep
			mgr.onYawReset()
			assertTrue(mgr.isSharkMountingCalibrated(), "onYawReset must preserve sharkMountingCalibrated = true")
			assertTrue(mgr.autoHeading.isCalibratedMountingMode(), "onYawReset must preserve AHR calibratedMountingMode")
			assertTrue(mgr.backgroundReferenceEstimator.isCalibratedMountingMode(), "onYawReset must preserve BgRef calibratedMountingMode")

			// Manual resetTrackersMounting clears sharkMountingCalibrated to false
			skel.resetTrackersMounting("manual_ski_pose", emptyList())
			assertFalse(mgr.isSharkMountingCalibrated(), "Manual resetTrackersMounting must clear sharkMountingCalibrated")
			assertFalse(mgr.autoHeading.isCalibratedMountingMode(), "Manual resetTrackersMounting must clear AHR calibratedMountingMode")
			assertFalse(mgr.backgroundReferenceEstimator.isCalibratedMountingMode(), "Manual resetTrackersMounting must clear BgRef calibratedMountingMode")

			// Verify clearTrackersMounting, resetTrackersFull, and resetAllLearnedState all clear provenance too
			val calCfg = mgr.configManager.config.copy().apply { sharkMountingCalibrated = true }
			mgr.applyConfigToModules(calCfg)
			assertTrue(mgr.isSharkMountingCalibrated())
			skel.clearTrackersMounting("manual_clear")
			assertFalse(mgr.isSharkMountingCalibrated(), "clearTrackersMounting must clear sharkMountingCalibrated")

			mgr.applyConfigToModules(calCfg)
			assertTrue(mgr.isSharkMountingCalibrated())
			skel.resetTrackersFull("manual_full")
			assertFalse(mgr.isSharkMountingCalibrated(), "resetTrackersFull must clear sharkMountingCalibrated")

			mgr.applyConfigToModules(calCfg)
			assertTrue(mgr.isSharkMountingCalibrated())
			mgr.resetAllLearnedState()
			assertFalse(mgr.isSharkMountingCalibrated(), "resetAllLearnedState must clear sharkMountingCalibrated")
			assertFalse(mgr.configManager.config.sharkMountingCalibrated, "resetAllLearnedState must persist sharkMountingCalibrated = false")

			// HighRateRecorder logs sharkMountingCalibrated: false after manual clear
			val recDir2 = File(tempDir, "rec_cal_false")
			val rec2 = HighRateRecorder(skel, outputDir = recDir2, autoWatchTrigger = false)
			val bin2 = rec2.startRecording()
			rec2.stopRecording()
			val meta2 = File(recDir2, bin2.nameWithoutExtension + ".meta.json").readText(Charsets.UTF_8)
			assertTrue(
				meta2.contains("\"sharkMountingCalibrated\": false"),
				"HighRateRecorder .meta.json must log sharkMountingCalibrated=false after reset",
			)
		} finally {
			mgr.shutdown()
		}

		// Part B: Corroborated Causal Continuity regimes (parallelized across 3 independent solvers)
		data class ContCheck(val name: String, val ok: Boolean, val detail: String)
		val contChecks = runParallelOrdered(
			listOf(
				// Regime 1: Warm calibrated SHARK + -15 deg duck-footed R_SH at pure YAW reset unwinds cleanly in walk
				Callable {
					val est = newBgRef(armFixB = false)
					try {
						est.setCalibratedMountingMode(true)
						val rig = Wave4SyntheticRig()
						rig.psiDriftDeg.fill(0.0)
						feedRig(est, rig, 0.0, 60.0)
						assertTrue(est.solveOnceForTest(paced = false))
						// Pure YAW reset with R_SH (slot 6) duck-footed by -15 deg (Delta_hw = +15 -> residual = -15 deg)
						est.onYawReset()
						rig.psiDriftDeg[IkDefaults.IMU_R_SHIN] = -15.0
						feedRig(est, rig, 60.0, 45.0)
						val ok = est.solveOnceForTest(paced = false)
						val res = est.getLatestResult()
						val psiRsh = res.psiBgDeg[IkDefaults.IMU_R_SHIN]
						ContCheck(
							"warm_duckfoot_unwind",
							ok && abs(psiRsh - (-15.0)) < 3.0,
							"R_SH psiBgDeg=$psiRsh (expected -15.0 +/- 3.0 deg)",
						)
					} finally {
						est.releaseBuffers()
					}
				},
				// Regime 2: Instant 0 deg stand hold right after pure YAW reset (AHR bodyAllowed HOLD at stand)
				Callable {
					val strap = OnlineTrackerPositionEstimator()
					val ah = AutoHeadingRecovery(strap)
					val est = newBgRef(armFixB = false)
					try {
						ah.setCalibratedMountingMode(true)
						est.setCalibratedMountingMode(true)
						val rig = Wave4SyntheticRig()
						rig.psiDriftDeg[IkDefaults.IMU_R_SHIN] = -15.0
						feedRig(est, rig, 0.0, 50.0)
						est.onYawReset()
						ah.onYawReset()
						// Stand quietly after tap
						rig.staticTorso = true
						feedRig(est, rig, 50.0, 20.0)
						est.solveOnceForTest(paced = false)
						val res = est.getLatestResult()
						// Feed standing BgRef result to AHR while bodyAllowed == false (quiet stand)
						for (step in 0 until 200) {
							ah.stepBackgroundHeadingFusion(res, nowSec = 70.0 + step * 0.02, dtS = 0.02)
						}
						val maxApp = (0 until 7).maxOf { abs(ah.getAppliedYawDeg(it)) }
						ContCheck("instant_0deg_stand_hold", maxApp < 1e-9, "max |appliedYawDeg| at stand = $maxApp deg")
					} finally {
						ah.stopWorker()
						est.releaseBuffers()
					}
				},
				// Regime 3: 40 deg pre-tap strap slip hazard: holds at stand (NO -38.9 deg yank!) and breaks cleanly on walk
				Callable {
					val est = newBgRef(armFixB = false)
					try {
						est.setCalibratedMountingMode(true)
						val rig = Wave4SyntheticRig()
						rig.psiDriftDeg.fill(0.0)
						feedRig(est, rig, 0.0, 50.0)
						// Strap slips +40 deg right before tap -> user taps pure YAW reset -> post-reset true error is 0.0 deg
						// while Delta_hw = +40 deg (predPost = -40 deg!). Stand quietly first (iPost == 0):
						rig.psiDriftDeg[IkDefaults.IMU_R_SHIN] = -40.0 // pre-tap instant before reset
						feedRig(est, rig, 50.0, 0.5)
						est.onYawReset()
						rig.psiDriftDeg[IkDefaults.IMU_R_SHIN] = 0.0 // post-tap true heading is aligned (0 deg)
						rig.staticTorso = true
						feedRig(est, rig, 50.5, 25.0)
						val okStand = est.solveOnceForTest(paced = false)
						val resStand = est.getLatestResult()
						val standPsi = resStand.psiBgDeg[IkDefaults.IMU_R_SHIN]
						val standSig = resStand.sigmaBgDeg[IkDefaults.IMU_R_SHIN]
						// Either unpublished (sigma > 12 deg) or small (< 5 deg): NEVER yanked to -38.9 deg!
						val standSafe = okStand && (standSig > 12.0 || abs(standPsi) < 5.0)

						// Now walk -> post-reset SVF4 corroborates 0.0 deg and breaks the 40 deg slip cleanly
						rig.staticTorso = false
						feedRig(est, rig, 75.5, 45.0)
						val okWalk = est.solveOnceForTest(paced = false)
						val resWalk = est.getLatestResult()
						val walkPsi = resWalk.psiBgDeg[IkDefaults.IMU_R_SHIN]
						ContCheck(
							"strap_slip_40deg_causal_continuity",
							standSafe && okWalk && abs(walkPsi) < 3.5,
							"standPsi=$standPsi (sig=$standSig), walkPsi=$walkPsi (expected ~0.0 deg)",
						)
					} finally {
						est.releaseBuffers()
					}
				},
			),
		)
		for (c in contChecks) {
			assertTrue(c.ok, "Item 3 Stage 2 regime [${c.name}] failed: ${c.detail}")
		}

		// Part C: Uncalibrated vs calibrated cal_debias mode gating (synthetic + real 023041) & 105837 determinism
		run {
			// C1. Post-reset gait: calibratedMode=false MUST populate calPriorRc & lock body calEdgeLocked;
			//     calibratedMode=true MUST skip cal_debias cleanly (calPriorRc == -1, all calLocked == false).
			val synthRuns = runParallelOrdered(
				listOf(false, true).map { calMode ->
					Callable {
						val est = newBgRef(armFixB = false)
						try {
							est.setCalibratedMountingMode(calMode)
							val rig = Wave4SyntheticRig()
							feedRig(est, rig, 0.0, 20.0)
							est.onYawReset()
							feedRig(est, rig, 20.0, 90.0)
							assertTrue(est.solveOnceForTest(paced = false), "Synthetic cal_debias solve failed (calMode=$calMode)")
							val yaw9 = DoubleArray(9)
							val locked9 = BooleanArray(9)
							val rc = est.copyCalEdgePriorForTest(yaw9, locked9)
							rc to locked9
						} finally {
							est.releaseBuffers()
						}
					}
				},
			)
			val (uncalRc, uncalLocked) = synthRuns[0]
			val (calRc, calLocked) = synthRuns[1]
			val uncalBodyLocked = (0 until 6).count { uncalLocked[it] } + (if (uncalLocked[8]) 1 else 0)
			assertTrue(
				uncalRc >= 0 && uncalBodyLocked >= 1,
				"calibratedMode=false must populate calPriorRc and lock body calEdgeLocked (rc=$uncalRc, bodyLocked=$uncalBodyLocked)",
			)
			assertEquals(-1, calRc, "calibratedMode=true must skip cal_debias (got calPriorRc=$calRc)")
			assertTrue(calLocked.none { it }, "calibratedMode=true must leave all calPriorEdgeLocked false")
		}

		// C2. Real capture 105837: calibratedMode=true skips cal_debias + uncalibrated mode determinism check
		val f105837 = File(REC_105837)
		if (f105837.exists()) {
			data class ModeReplay(
				val solves: List<BackgroundReferenceEstimator.BackgroundReferenceResult>,
				val calRc: Int,
				val calLocked: BooleanArray,
			)
			fun run105837(calibrated: Boolean): ModeReplay {
				var capturedRc = -1
				val yaw9 = DoubleArray(9)
				val locked9 = BooleanArray(9)
				val solves = replaySlimebinIntoBgRef(
					f105837,
					0.0,
					360.0,
					strideS = 90.0,
					calibratedMode = calibrated,
					onBeforeRelease = { est ->
						capturedRc = est.copyCalEdgePriorForTest(yaw9, locked9)
					},
				)
				return ModeReplay(solves, capturedRc, locked9)
			}
			val modeRuns = runParallelOrdered(
				listOf(
					Callable { run105837(calibrated = false) },
					Callable { run105837(calibrated = false) },
					Callable { run105837(calibrated = true) },
				),
			)
			val uncalA = modeRuns[0]
			val uncalB = modeRuns[1]
			val cal = modeRuns[2]
			assertTrue(uncalA.solves.isNotEmpty(), "Expected >= 1 solve on 105837 (uncalibrated)")
			assertTrue(cal.solves.isNotEmpty(), "Expected >= 1 solve on 105837 (calibrated)")
			assertEquals(
				-1,
				cal.calRc,
				"Calibrated mode (calibratedMode=true) on 105837 must skip cal_debias (got calPriorRc=${cal.calRc})",
			)
			assertTrue(
				cal.calLocked.none { it },
				"Calibrated mode (calibratedMode=true) on 105837 must leave all calPriorEdgeLocked false",
			)
			// Separate determinism check across identical uncalibrated replays
			assertEquals(uncalA.solves.size, uncalB.solves.size, "105837 uncalibrated solve count mismatch")
			var maxDiff = 0.0
			for (i in uncalA.solves.indices) {
				for (k in 0 until 9) {
					maxDiff = max(maxDiff, abs(uncalA.solves[i].psiBgDeg[k] - uncalB.solves[i].psiBgDeg[k]))
				}
			}
			assertEquals(0.0, maxDiff, 1e-12, "Uncalibrated mode on 105837 must be bit-for-bit deterministic")
		}
	}

	// =========================================================================
	// WAVE 4B: M3 Finite-Horizon gPrior Decay + M4a 2-Window 3D Strap Re-Anchor
	// =========================================================================

	/**
	 * Invariant: Wave 4B (`M3` + `M4a`):
	 *  - `M3` rejects quiet-standing EIV dips (`mean_kfrob < 1.2`) and `[5, 14] Hz` bounce from
	 *    entering `gPrior`, and decays active-gait `gPrior` exponentially (`tau = 1800 s`) on
	 *    body/leg edges (`E0..E5, E8`) while keeping `E6/E7` untouched.
	 *  - `M4a` enforces 2 disjoint (`>= 300 s`) clean windows with `>= 5.0 cm` shift and
	 *    `cos >= 0.70` on `E0..E5` vs frozen `uOnlineHat`, excludes `E6/E7` & `E8`, preserves
	 *    the 33% leg cap (`maxDiag <= 0.5 * eigLv`), anatomically clamps re-anchor, enforces
	 *    `edgeOnlineMinEig >= 40.0`, resets `BgRef` `gPrior[e]` via `requestStrapPriorReanchor`,
	 *    and clears pending state on `< 5.0 cm` or reset.
	 *  - End-to-end `BgRef` + `OTPE` catches synthetic `+5.5 cm` radial & `+10.0 cm` axial shifts.
	 * Tier: Tier 1 (end-to-end synthetic shifts run in parallel in bounded pool).
	 */
	@Test
	fun testWave4bM3DecayGateAndM4aReanchorSyntheticUnit() {
		// Part A: M3 EIV/bounce exit gate + tau = 30 min (1800 s) exponential decay on E0..E5, E8
		val estQuiet = newBgRef(armFixB = false)
		val estBounce = newBgRef(armFixB = false)
		val estDecay = newBgRef(armFixB = false)
		try {
			// A1. Quiet standing (mean_kfrob < 1.2): exiting slice MUST be rejected from gPrior
			val rigQ = Wave4SyntheticRig().apply { motionScale = 0.05 }
			feedRig(estQuiet, rigQ, 0.0, 360.0)
			assertTrue(estQuiet.solveOnceForTest(paced = false))
			val gQ = DoubleArray(36)
			val rQ = DoubleArray(6)
			val hasQ = estQuiet.copyStrapPriorForTest(3, gQ, rQ)
			assertTrue(!hasQ || gramTrace6(gQ) < 1e-9, "M3 EIV exit gate must reject quiet-standing EIV dips from gPrior (trace=${gramTrace6(gQ)})")

			// A2. 8 Hz elastic bounce (bp_rms >> 1.35 m/s^2): exiting slice MUST be rejected from gPrior & M4a clean gate
			val rigB = Wave4SyntheticRig().apply {
				motionScale = 1.0
				bounceAmpMps2 = 4.5
				bounceFreqHz = 8.0
			}
			feedRig(estBounce, rigB, 0.0, 360.0)
			assertTrue(estBounce.solveOnceForTest(paced = false))
			val resB = estBounce.getLatestResult()
			assertEquals(0, resB.windowStrapCleanMask, "8 Hz elastic bounce must fail M4a windowStrapClean on all E0..E5")
			val gB = DoubleArray(36)
			val rB = DoubleArray(6)
			val hasB = estBounce.copyStrapPriorForTest(3, gB, rB)
			assertTrue(!hasB || gramTrace6(gB) < 1e-9, "M3 bounce exit gate must reject 8 Hz bounce from gPrior (trace=${gramTrace6(gB)})")

			// A3. Active gait -> gPrior accumulates on E0..E5, then decays exponentially over 30 min (1800 s)
			val rigD = Wave4SyntheticRig().apply { motionScale = 1.0 }
			feedRig(estDecay, rigD, 0.0, 360.0)
			assertTrue(estDecay.solveOnceForTest(paced = false))
			val g0 = DoubleArray(36)
			val r0 = DoubleArray(6)
			assertTrue(estDecay.copyStrapPriorForTest(3, g0, r0), "Active gait must populate gPrior[3]")
			val tr0 = gramTrace6(g0)
			assertTrue(tr0 > 50.0, "Expected strong initial gPrior[3] trace (> 50), got $tr0")
			val gArm0 = DoubleArray(36)
			val rArm0 = DoubleArray(6)
			estDecay.copyStrapPriorForTest(6, gArm0, rArm0)
			val trArm0 = gramTrace6(gArm0)

			// Advance 30 min (1800 s) with quiet standing (no new exiting Gram added, pure decay by exp(-1800/1800) = e^-1)
			rigD.motionScale = 0.05
			var tD = 360.0
			repeat(6) {
				feedRig(estDecay, rigD, tD, 300.0)
				tD += 300.0
				assertTrue(estDecay.solveOnceForTest(paced = false))
			}
			val gAfter = DoubleArray(36)
			val rAfter = DoubleArray(6)
			estDecay.copyStrapPriorForTest(3, gAfter, rAfter)
			val trAfter = gramTrace6(gAfter)
			val ratio = trAfter / tr0
			assertTrue(
				ratio in 0.25..0.52,
				"M3 tau=1800 s decay over 30 min must shrink gPrior[3] trace to ~exp(-1)=0.368 (got ratio=$ratio, tr0=$tr0, trAfter=$trAfter)",
			)
			// Verify E6/E7 arms are untouched by decayStrapGramBodyLegs
			val gArmAfter = DoubleArray(36)
			val rArmAfter = DoubleArray(6)
			estDecay.copyStrapPriorForTest(6, gArmAfter, rArmAfter)
			assertTrue(
				gramTrace6(gArmAfter) >= trArm0 - 1e-6,
				"M3 decay must leave E6/E7 arm Gram untouched (before=$trArm0, after=${gramTrace6(gArmAfter)})",
			)

			// Verify requestStrapPriorReanchor(1 shl 3) clears gPrior[3] on next commit while leaving E2 intact
			val gE2Before = DoubleArray(36)
			val rE2Before = DoubleArray(6)
			estDecay.copyStrapPriorForTest(2, gE2Before, rE2Before)
			estDecay.requestStrapPriorReanchor(1 shl 3)
			feedRig(estDecay, rigD, tD, 60.0)
			assertTrue(estDecay.solveOnceForTest(paced = false))
			val g3Reset = DoubleArray(36)
			val r3Reset = DoubleArray(6)
			estDecay.copyStrapPriorForTest(3, g3Reset, r3Reset)
			val g2After = DoubleArray(36)
			val r2After = DoubleArray(6)
			estDecay.copyStrapPriorForTest(2, g2After, r2After)
			assertTrue(gramTrace6(g3Reset) < 1e-9, "requestStrapPriorReanchor(1<<3) must zero gPrior[3]")
			assertTrue(gramTrace6(g2After) > 0.5 * gramTrace6(gE2Before), "Re-anchoring E3 must preserve untouched E2 gPrior")
		} finally {
			estQuiet.releaseBuffers()
			estBounce.releaseBuffers()
			estDecay.releaseBuffers()
		}

		// Part B: M4a OTPE state-machine contract, exclusions (E6/E7/E8), 33% leg cap & anatomical clamp
		val otpe = OnlineTrackerPositionEstimator()
		otpe.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		// Lock all active edges GREEN with known baseline uOnlineHat = TRUE_U
		@Suppress("UNCHECKED_CAST")
		val uOnlineArr = getPrivateField(otpe, "uOnlineHat") as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val uHatArr = getPrivateField(otpe, "uHat") as Array<DoubleArray>
		val edgeGreen = getPrivateField(otpe, "edgeGreen") as BooleanArray
		val edgeVerified = getPrivateField(otpe, "edgeVerifiedLock") as BooleanArray
		val edgeOnlineMinEig = getPrivateField(otpe, "edgeOnlineMinEig") as DoubleArray
		val edgeMinEig = getPrivateField(otpe, "edgeMinEig") as DoubleArray
		for (e in 0 until 9) {
			System.arraycopy(TRUE_U[e], 0, uOnlineArr[e], 0, 6)
			System.arraycopy(TRUE_U[e], 0, uHatArr[e], 0, 6)
			edgeGreen[e] = true
			edgeVerified[e] = true
			edgeOnlineMinEig[e] = 80.0
			edgeMinEig[e] = 80.0
		}
		setPrivateField(otpe, "sessionLockedGreen", true)

		fun makeBgRes(
			seq: Long,
			tEnd: Double,
			edgeIdx: Int,
			dv: DoubleArray,
			clean: Boolean = true,
			hugeBgGram: Boolean = false,
		): BackgroundReferenceEstimator.BackgroundReferenceResult {
			val r = BackgroundReferenceEstimator.BackgroundReferenceResult()
			r.valid = true
			r.solveSeq = seq
			r.mountEpoch = 0
			r.tSolveSec = tEnd
			r.windowEndTSec = tEnd
			r.windowDurSec = 300.0
			for (e in 0 until 9) {
				System.arraycopy(TRUE_U[e], 0, r.uBg[e], 0, 6)
				System.arraycopy(TRUE_U[e], 0, r.uWinBg, e * 6, 6)
				r.windowStrapClean[e] = false
				r.slipCleanBg[e] = true
				r.minEigBg[e] = 50.0
			}
			for (i in 0 until 6) {
				r.uWinBg[edgeIdx * 6 + i] = TRUE_U[edgeIdx][i] + dv[i]
				r.uBg[edgeIdx][i] = TRUE_U[edgeIdx][i] + dv[i]
			}
			r.windowStrapClean[edgeIdx] = clean
			if (clean && edgeIdx in 0 until 6) r.windowStrapCleanMask = 1 shl edgeIdx
			if (hugeBgGram) {
				val diag = 10_000.0
				for (i in 0 until 6) {
					r.gBg[edgeIdx][i * 6 + i] = diag
					r.rhsBg[edgeIdx][i] = diag * r.uBg[edgeIdx][i]
				}
				r.hasRhsBg[edgeIdx] = true
				r.minEigBg[edgeIdx] = diag
			}
			return r
		}

		// B1. Verify 33% leg cap strictly preserved in fuseEdgeWithCachedBg on E3 with huge gBg (10,000*I)
		val capRes = makeBgRes(1L, 250.0, edgeIdx = 3, dv = doubleArrayOf(0.0, 0.0, 0.0, 0.042, 0.0, 0.0), clean = true, hugeBgGram = true)
		otpe.applyBackgroundStrapEstimate(capRes)
		assertFalse(otpe.isM4aPendingForTest(3), "4.2 cm (< 5.0 cm) must NOT set M4a pending")
		assertEquals(0, otpe.m4aReanchorCount)
		val uHatE3AfterCap = uHatArr[3][3] - TRUE_U[3][3]
		assertTrue(
			uHatE3AfterCap >= 0.008 && uHatE3AfterCap <= 0.042 * 0.34 + 1e-4,
			"33% leg cap must fuse shift into [0.8 cm, 33.3% of 4.2 cm] (got ${uHatE3AfterCap * 100.0} cm)",
		)

		// B2. First clean >= 5.0 cm window (t = 300 s, +6.0 cm radial X on E3 child) sets pending only
		otpe.applyBackgroundStrapEstimate(makeBgRes(2L, 300.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.060, 0.0, 0.0)))
		assertTrue(otpe.isM4aPendingForTest(3), "First >= 5.0 cm clean window must arm pending")
		assertEquals(0, otpe.m4aReanchorCount)

		// B3. Non-disjoint window (t = 500 s, dt = 200 s < 300 s) must NOT trigger
		otpe.applyBackgroundStrapEstimate(makeBgRes(3L, 500.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.060, 0.0, 0.0)))
		assertTrue(otpe.isM4aPendingForTest(3))
		assertEquals(0, otpe.m4aReanchorCount, "Non-disjoint (< 300 s) window must NOT trigger M4a")

		// B4. Opposite-direction disjoint window (cos = -1.0 < 0.70) must NOT trigger (resets pending)
		otpe.applyBackgroundStrapEstimate(makeBgRes(4L, 650.0, 3, doubleArrayOf(0.0, 0.0, 0.0, -0.060, 0.0, 0.0)))
		assertTrue(otpe.isM4aPendingForTest(3))
		assertEquals(0, otpe.m4aReanchorCount, "Opposite-direction (cos < 0.70) must NOT trigger M4a")

		// B5. Clean < 5.0 cm window clears pending
		otpe.applyBackgroundStrapEstimate(makeBgRes(5L, 700.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.015, 0.0, 0.0)))
		assertFalse(otpe.isM4aPendingForTest(3), "Clean < 5.0 cm window must clear pending")

		// B6. Two disjoint clean windows (t = 800 s & t = 1105 s, dt = 305 s >= 300 s, cos = 1.0) trigger re-anchor!
		//     Also test anatomical clamping (pass extreme +0.60 m radial & negative axial on E3 child so clamp enforces bounds),
		//     clearing of stale pre-shift online Gram, and edgeVerifiedLock retention when sessionLockedGreen later flips false.
		@Suppress("UNCHECKED_CAST")
		val gramArr = getPrivateField(otpe, "gram") as Array<DoubleArray>

		@Suppress("UNCHECKED_CAST")
		val rhsArr = getPrivateField(otpe, "rhs") as Array<DoubleArray>
		edgeVerified[3] = false
		for (i in 0 until 6) {
			gramArr[3][i * 6 + i] = 500.0
			rhsArr[3][i] = 500.0 * TRUE_U[3][i]
		}
		edgeOnlineMinEig[3] = 20.0
		otpe.applyBackgroundStrapEstimate(makeBgRes(6L, 800.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.60, -0.35, 0.0)))
		assertTrue(otpe.isM4aPendingForTest(3))
		otpe.applyBackgroundStrapEstimate(makeBgRes(7L, 1105.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.60, -0.35, 0.0)))
		assertEquals(1, otpe.m4aReanchorCount, "Disjoint 2-window >= 5 cm cos>=0.70 must trigger M4a re-anchor")
		assertFalse(otpe.isM4aPendingForTest(3), "Pending must clear after re-anchor")
		assertTrue(edgeVerified[3], "M4a re-anchor must lock edgeVerifiedLock[3] = true")
		assertEquals(0.0, gramTrace6(gramArr[3]), 1e-12, "M4a re-anchor must clear stale pre-shift online gram[3]")
		val snap54 = DoubleArray(54)
		otpe.copyOnlineStrapSnapshot(snap54)
		val cNorm = sqrt(
			snap54[3 * 6 + 3] *
				snap54[3 * 6 + 3] +
				snap54[3 * 6 + 4] *
				snap54[3 * 6 + 4] +
				snap54[3 * 6 + 5] *
				snap54[3 * 6 + 5],
		)
		assertTrue(snap54[3 * 6 + 3] > TRUE_U[3][3] + 0.04, "uOnlineHat[3] must move toward shifted radial offset")
		assertTrue(snap54[3 * 6 + 4] > 0.0, "Re-anchored uOnlineHat[3] axial Y must stay anatomically positive (got ${snap54[3 * 6 + 4]})")
		assertTrue(
			cNorm <= OnlineTrackerPositionEstimator.MAX_LEVER_M + 1e-6,
			"Re-anchored uOnlineHat[3] child norm must be clamped <= MAX_LEVER_M (got $cNorm)",
		)
		assertTrue(edgeOnlineMinEig[3] >= 40.0, "Re-anchored edgeOnlineMinEig[3] must be >= 40.0, got ${edgeOnlineMinEig[3]}")
		// Verify uOnlineHat[3] and edgeOnlineMinEig[3] >= 40.0 survive even if sessionLockedGreen flips false and solveAndCheckGreen runs
		val reanchoredU3 = DoubleArray(6) { snap54[3 * 6 + it] }
		setPrivateField(otpe, "sessionLockedGreen", false)
		otpe.solveAndCheckGreen(1120.0)
		val snap54PostUnlock = DoubleArray(54)
		otpe.copyOnlineStrapSnapshot(snap54PostUnlock)
		for (i in 0 until 6) {
			assertEquals(
				reanchoredU3[i],
				snap54PostUnlock[3 * 6 + i],
				1e-9,
				"Re-anchored uOnlineHat[3][$i] must hold after sessionLockedGreen flips false and solveAndCheckGreen runs",
			)
		}
		assertTrue(
			otpe.getEdgeOnlineMinEigForTest(3) >= 40.0,
			"Re-anchored edgeOnlineMinEig[3] must stay >= 40.0 after solveAndCheckGreen (got ${otpe.getEdgeOnlineMinEigForTest(3)})",
		)
		setPrivateField(otpe, "sessionLockedGreen", true)
		assertEquals(1 shl 3, otpe.consumePendingBgPriorReanchorMask(), "Re-anchor must emit bitmask (1<<3)")
		assertEquals(0, otpe.consumePendingBgPriorReanchorMask(), "consumePendingBgPriorReanchorMask must clear after read")

		// B7. E6/E7 arms and E8 (HIP->CHEST) MUST be excluded even with +10 cm across disjoint clean windows
		for (exclEdge in intArrayOf(6, 7, 8)) {
			otpe.applyBackgroundStrapEstimate(makeBgRes(10L + exclEdge * 2L, 1500.0, exclEdge, doubleArrayOf(0.0, 0.0, 0.0, 0.10, 0.0, 0.0)))
			otpe.applyBackgroundStrapEstimate(makeBgRes(11L + exclEdge * 2L, 1850.0, exclEdge, doubleArrayOf(0.0, 0.0, 0.0, 0.10, 0.0, 0.0)))
		}
		assertEquals(1, otpe.m4aReanchorCount, "E6/E7 arms and E8 must be strictly excluded from M4a re-anchor")

		// B8. Reset clears pending M4a state
		otpe.applyBackgroundStrapEstimate(makeBgRes(30L, 2000.0, 4, doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.08, 0.0)))
		assertTrue(otpe.isM4aPendingForTest(4))
		otpe.clearBackgroundState()
		assertFalse(otpe.isM4aPendingForTest(4), "clearBackgroundState must clear pending M4a state")

		// Part C: End-to-end synthetic 5 cm radial & 10 cm axial shift detection via real BgRef + OTPE (parallel)
		data class ShiftRun(val name: String, val ok: Boolean, val detail: String)
		val shiftTasks = listOf(
			// C1. +5.5 cm radial X shift on R_TH (E3 child)
			Callable {
				val est = newBgRef(armFixB = false)
				val o = OnlineTrackerPositionEstimator()
				try {
					o.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
					o.setActiveTopology(waist = true, leftArm = false, rightArm = false)
					val rig = Wave4SyntheticRig()
					// Pre-shift 300 s: learn & lock GREEN naturally via stepDirectGuarded's built-in 1 Hz solveAndCheckGreen (zero reflection)
					feedRig(
						est,
						rig,
						0.0,
						300.0,
						hasLeftArm = false,
						hasRightArm = false,
						otpe = o,
						syncOnlineToBg = true,
					)
					assertTrue(
						o.isLockedGreen(),
						"C1 OTPE must lock GREEN naturally over 300 s without reflection (nGreen=${o.nGreenEdges()}/${o.activeEdgeCount()}, eigs=${(0 until 6).map { o.getEdgeOnlineMinEigForTest(it) }})",
					)
					val onlineBuf = DoubleArray(54)
					val lockedMask = o.copyOnlineStrapSnapshot(onlineBuf)
					est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
					val preRthX = onlineBuf[3 * 6 + 3]

					// Apply +5.5 cm radial X shift on R_TH (E3 child & E5 parent) and step sliding 300 s windows
					rig.uEdge[3][3] += 0.055
					rig.uEdge[5][0] += 0.055
					var tCur = 300.0
					repeat(12) {
						feedRig(
							est,
							rig,
							tCur,
							60.0,
							hasLeftArm = false,
							hasRightArm = false,
							otpe = o,
							syncOnlineToBg = true,
						)
						tCur += 60.0
						if (est.solveOnceForTest(paced = false)) {
							val bgRes = est.getLatestResult()
							o.applyBackgroundStrapEstimate(bgRes)
							val reMask = o.consumePendingBgPriorReanchorMask()
							if (reMask != 0) {
								est.requestStrapPriorReanchor(reMask)
								val lm = o.copyOnlineStrapSnapshot(onlineBuf)
								est.setFrozenOnlineStrapEstimates(onlineBuf, lm)
							}
						}
					}
					o.copyOnlineStrapSnapshot(onlineBuf)
					val postRthX = onlineBuf[3 * 6 + 3]
					val shiftCaught = postRthX - preRthX
					ShiftRun(
						"synth_5cm_radial_R_TH",
						o.m4aReanchorCount >= 1 && abs(shiftCaught - 0.055) < 0.025,
						"reanchors=${o.m4aReanchorCount}, deltaX=${shiftCaught * 100.0} cm (expected +5.5 cm)",
					)
				} finally {
					est.releaseBuffers()
				}
			},
			// C2. +10.0 cm axial Y shift on L_SH (E4 child)
			Callable {
				val est = newBgRef(armFixB = false)
				val o = OnlineTrackerPositionEstimator()
				try {
					o.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
					o.setActiveTopology(waist = true, leftArm = false, rightArm = false)
					val rig = Wave4SyntheticRig()
					feedRig(
						est,
						rig,
						0.0,
						300.0,
						hasLeftArm = false,
						hasRightArm = false,
						otpe = o,
						syncOnlineToBg = true,
					)
					assertTrue(
						o.isLockedGreen(),
						"C2 OTPE must lock GREEN naturally over 300 s without reflection (nGreen=${o.nGreenEdges()}/${o.activeEdgeCount()}, eigs=${(0 until 6).map { o.getEdgeOnlineMinEigForTest(it) }})",
					)
					val onlineBuf = DoubleArray(54)
					val lockedMask = o.copyOnlineStrapSnapshot(onlineBuf)
					est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
					val preLshY = onlineBuf[4 * 6 + 4]

					// Apply +10.0 cm axial Y shift on L_SH (E4 child, within anatomical bounds)
					rig.uEdge[4][4] += 0.100
					var tCur = 300.0
					repeat(12) {
						feedRig(
							est,
							rig,
							tCur,
							60.0,
							hasLeftArm = false,
							hasRightArm = false,
							otpe = o,
							syncOnlineToBg = true,
						)
						tCur += 60.0
						if (est.solveOnceForTest(paced = false)) {
							val bgRes = est.getLatestResult()
							o.applyBackgroundStrapEstimate(bgRes)
							val reMask = o.consumePendingBgPriorReanchorMask()
							if (reMask != 0) {
								est.requestStrapPriorReanchor(reMask)
								val lm = o.copyOnlineStrapSnapshot(onlineBuf)
								est.setFrozenOnlineStrapEstimates(onlineBuf, lm)
							}
						}
					}
					o.copyOnlineStrapSnapshot(onlineBuf)
					val postLshY = onlineBuf[4 * 6 + 4]
					val shiftCaught = postLshY - preLshY
					ShiftRun(
						"synth_10cm_axial_L_SH",
						o.m4aReanchorCount >= 1 && abs(shiftCaught - 0.100) < 0.030,
						"reanchors=${o.m4aReanchorCount}, deltaY=${shiftCaught * 100.0} cm (expected +10.0 cm)",
					)
				} finally {
					est.releaseBuffers()
				}
			},
		)

		val shiftRuns = runParallelOrdered(shiftTasks)
		for (r in shiftRuns) {
			assertTrue(r.ok, "Wave 4B synthetic shift [${r.name}] failed: ${r.detail}")
		}
	}

	/**
	 * Invariant: Wave 4B `M3 + M4a` produces strictly `0` false-positive strap re-anchors across
	 * real zero-shift controls: `105837` (8 Hz elastic bounce), `023041` (long clean walk), and
	 * `234658` (`+46 deg` yaw drift), while clean controls genuinely arm (`lockedMask != 0` and
	 * `cleanWins > 0`) so the zero-FP assertion is non-vacuous.
	 * Tier: Tier 1 (3 real captures executed in parallel via bounded thread pool, `assumeTrue` gated).
	 */
	@Test
	fun testWave4bRealCapturesZeroFalsePositivesParallel() {
		val f105837 = File(REC_105837)
		val f023041 = File(REC_023041)
		val f234953 = File(REC_234953)
		val f234658 = File(REC_234658)
		assumeTrue(
			f105837.exists() && f023041.exists() && f234953.exists() && f234658.exists(),
			"Local recordings 105837 / 023041 / 234953 / 234658 not present",
		)

		data class ControlRes(
			val name: String,
			val requireLockedMask: Boolean,
			val requireCleanWins: Boolean,
			val nSolves: Int,
			val reanchors: Int,
			val cleanWins: Int,
			val lockedMask: Int,
			val nGreen: Int,
			val activeEdges: Int,
			val torsoLegGreen: Boolean,
		)

		fun runControl(
			name: String,
			file: File,
			tEndS: Double,
			requireLockedMask: Boolean,
			requireCleanWins: Boolean,
		): ControlRes {
			val otpe = OnlineTrackerPositionEstimator()
			otpe.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
			otpe.onMountingOrFullReset()
			val solves = replaySlimebinIntoBgRef(file, 0.0, tEndS, strideS = 60.0, armFixB = false, otpe = otpe)
			val cleanWins = solves.count { it.windowStrapCleanMask != 0 }
			val lockedMask = otpe.copyOnlineStrapSnapshot(DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6))
			return ControlRes(
				name,
				requireLockedMask,
				requireCleanWins,
				solves.size,
				otpe.m4aReanchorCount,
				cleanWins,
				lockedMask,
				otpe.nGreenEdges(),
				otpe.activeEdgeCount(),
				otpe.isTorsoLegAllGreen(),
			)
		}

		val controls = runParallelOrdered(
			listOf(
				Callable { runControl("105837_bounce", f105837, 480.0, requireLockedMask = false, requireCleanWins = false) },
				Callable { runControl("023041_clean", f023041, 1500.0, requireLockedMask = true, requireCleanWins = true) },
				Callable { runControl("234953_clean", f234953, 1300.0, requireLockedMask = true, requireCleanWins = true) },
				Callable { runControl("234658_yaw46", f234658, 360.0, requireLockedMask = false, requireCleanWins = true) },
			),
		)

		for (c in controls) {
			assertTrue(c.nSolves >= 3, "${c.name}: expected >= 3 BgRef solves, got ${c.nSolves}")
			if (c.requireLockedMask) {
				assertTrue(
					c.lockedMask != 0,
					"${c.name}: OTPE must lock at least one edge so M4a zero-FP check is non-vacuous (lockedMask=${c.lockedMask}, nGreen=${c.nGreen}/${c.activeEdges}, torsoLegGreen=${c.torsoLegGreen}, cleanWins=${c.cleanWins})",
				)
			}
			if (c.requireCleanWins) {
				assertTrue(
					c.cleanWins > 0,
					"${c.name}: expected >= 1 M4a-clean BgRef window so zero-FP check is non-vacuous (cleanWins=${c.cleanWins})",
				)
				assertTrue(
					c.nGreen >= 6,
					"${c.name}: expected >= 6 GREEN OTPE edges during replay (got ${c.nGreen}/${c.activeEdges})",
				)
			}
			assertEquals(
				0,
				c.reanchors,
				"Wave 4B M4a MUST produce 0 false-positive re-anchors on ${c.name} (got ${c.reanchors}, solves=${c.nSolves}, cleanWins=${c.cleanWins}, lockedMask=${c.lockedMask})",
			)
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuatorTest.ActuatorRig
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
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
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Tier 1. Independent source clocks. Real capture checks use the same headless sensor path. */
class Wave4HeadingAndStrapReanchorTest {

	companion object {
		private const val DEG = PI / 180.0
		private const val RAD = 180.0 / PI

		private val REC_023041 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-30_023041.slimebin").path
		private val REC_234953 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-28_234953.slimebin").path
		private val REC_065729 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-27_065729.slimebin").path
		private val REC_105837 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-23_105837.slimebin").path
		private val REC_234658 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-26_234658.slimebin").path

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

		private fun newBgRef() = BackgroundReferenceEstimator(startBackgroundWorker = false)
		private fun parseMetaDouble(metaText: String, key: String, fallback: Double): Double {
			val m = Regex("\"$key\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+(?:[eE][-+]?[0-9]+)?)").find(metaText)
			return m?.groupValues?.get(1)?.toDoubleOrNull() ?: fallback
		}

		private fun replayOffsets(file: File): Map<SkeletonConfigOffsets, Float> {
			val meta = File(file.parentFile, file.nameWithoutExtension + ".meta.json")
			if (!meta.isFile) return emptyMap()
			val txt = meta.readText()
			fun length(key: String, fallback: Double) = parseMetaDouble(txt, key, fallback).toFloat()
			return mapOf(
				SkeletonConfigOffsets.HEAD to length("headShift", 0.08),
				SkeletonConfigOffsets.NECK to length("neckLength", 0.145),
				SkeletonConfigOffsets.UPPER_CHEST to length("upperChestLength", 0.19991),
				SkeletonConfigOffsets.CHEST to length("chestLength", 0.19991),
				SkeletonConfigOffsets.WAIST to length("waistLength", 0.18464),
				SkeletonConfigOffsets.HIP to length("hipLength", 0.041122817),
				SkeletonConfigOffsets.HIPS_WIDTH to length("hipsWidth", 0.26),
				SkeletonConfigOffsets.UPPER_LEG to length("upperLegLength", 0.41781),
				SkeletonConfigOffsets.LOWER_LEG to length("lowerLegLength", 0.50828),
				SkeletonConfigOffsets.SHOULDERS_WIDTH to length("shouldersWidth", 0.35),
				SkeletonConfigOffsets.SHOULDERS_DISTANCE to length("shouldersDistance", 0.08),
				SkeletonConfigOffsets.UPPER_ARM to length("upperArmLength", 0.26),
				SkeletonConfigOffsets.LOWER_ARM to length("lowerArmLength", 0.25),
			)
		}

		private class Observation(r: BackgroundReferenceEstimator.BackgroundReferenceResult) {
			val rc = r.rc
			val armCtrlActiveMask = r.armCtrlActiveMask
			val armCtrlDeffM = r.armCtrlDeffM.copyOf()
			val psiBgDeg = r.psiBgDeg.copyOf()
			val windowStrapCleanMask = r.windowStrapCleanMask
		}

		private fun replaySlimebinIntoBgRef(
			file: File,
			tStartS: Double = 0.0,
			tEndS: Double = Double.POSITIVE_INFINITY,
			strideS: Double = 60.0,
			calibratedMode: Boolean = false,
			otpe: OnlineTrackerPositionEstimator? = null,
		): List<Observation> {
			// Keep the full-duration stress exercise bounded on the CI heap.
			val sl = SlimebinTestCache.loadSlice(file, tStartS, tEndS, minStepS = 0.02)
			val est = newBgRef()
			val input = BackgroundInput(offsets = replayOffsets(file))
			est.setBoneOffsetsFromSkeleton(input.skeleton)
			est.setCalibratedMountingMode(calibratedMode)
			val results = ArrayList<Observation>()
			val qImu = DoubleArray(36)
			val pHmd = DoubleArray(3)
			val qHmd = DoubleArray(4)
			val pLh = DoubleArray(3)
			val pRh = DoubleArray(3)
			val fresh = BooleanArray(9) { true }
			val onlineBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
			val otpeBus = if (otpe != null) FrontEndSignalBus() else null
			val otpePosture = if (otpe != null) PostureAndStandingState() else null
			var lastOnlineVer = -1L
			val t0 = if (sl.t.isNotEmpty()) sl.t[0] else 0.0
			var nextSolveT = t0 + strideS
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
						otpeBus?.resetContinuity()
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
					if (otpe != null && otpeBus != null && otpePosture != null) {
						if (!topoInit || hasWaist != prevHasWaist || hasLeftArm != prevHasLArm || hasRightArm != prevHasRArm) {
							otpe.setActiveTopology(hasWaist, hasLeftArm, hasRightArm)
							topoInit = true
							prevHasWaist = hasWaist
							prevHasLArm = hasLeftArm
							prevHasRArm = hasRightArm
						}
						if (k > 0 && !paused) {
							val dt = (tk - sl.t[k - 1]).coerceIn(0.002, 0.10)
							otpeBus.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], pHmd, qHmd, true, null, 0.0, hasWaist, hasLeftArm, hasRightArm)
							otpePosture.updateDirect(
								dt,
								pHmd[0],
								pHmd[1],
								pHmd[2],
								true,
								qHmd[0],
								qHmd[1],
								qHmd[2],
								qHmd[3],
								true,
								sl.rAdjAll[k],
								hasWaist,
								otpeBus,
							)
							otpe.stepFromBus(otpeBus, otpePosture, dt, enforceLiveGuard = true)
							val curVer = otpe.getOnlineStrapVersion()
							if (curVer != lastOnlineVer) {
								val lockedMask = otpe.copyOnlineStrapSnapshot(onlineBuf)
								est.setFrozenOnlineStrapEstimates(onlineBuf, lockedMask)
								lastOnlineVer = curVer
							}
						}
					}
					est.setPausedForTrackingState(paused)
					if (!paused) input.send(est, nowNs, qImu, sl.aWorldAll[k], pHmd, qHmd, if (lHandOk) pLh else null, if (rHandOk) pRh else null, fresh)
					if (tk >= nextSolveT) {
						if (est.solveWindowSyncForReplay(nowNs, 0.0)) {
							val copy = est.getLatestResult()
							results.add(Observation(copy))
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
			} finally {
				input.close()
				est.releaseBuffers()
			}
			return results
		}
	}
	private val inputs = java.util.concurrent.ConcurrentHashMap<BackgroundReferenceEstimator, BackgroundInput>()

	@org.junit.jupiter.api.AfterEach
	fun closeInputs() {
		for ((bg, input) in inputs) {
			bg.shutdown()
			input.close()
		}
	}

	private fun solve(bg: BackgroundReferenceEstimator) = bg.solveWindowSyncForReplay(inputs.getValue(bg).now, 0.0)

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
		var headShiftM: Double = 0.08
		var neckLengthM: Double = 0.145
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
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		val qH4 = DoubleArray(4)
		val fresh = BooleanArray(9) { true }
		val rAdj81 = DoubleArray(81)
		val onlineBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
		val input = inputs.computeIfAbsent(est) { BackgroundInput(left = hasLeftArm, right = hasRightArm) }
		var lastOnlineVer = -1L
		var nextOtpeSolveT = if (solveOtpeEveryS > 0.0) tStartS + solveOtpeEveryS else Double.POSITIVE_INFINITY
		for (i in 0 until n) {
			val t = tStartS + i * dtS
			val nowNs = 1_000_000_000L + kotlin.math.round(t * 1e9).toLong()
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
				qH4[0] = rig.qHmd[0]
				qH4[1] = rig.qHmd[1]
				qH4[2] = rig.qHmd[2]
				qH4[3] = rig.qHmd[3]
				bus.stepDirect(dtS, rig.aWorld, rAdj81, rig.pHmd, qH4, true, null, 0.0, true, hasLeftArm, hasRightArm)
				posture.updateDirect(dtS, rig.pHmd[0], rig.pHmd[1], rig.pHmd[2], true, qH4[0], qH4[1], qH4[2], qH4[3], true, rAdj81, true, bus)
				otpe.stepFromBus(bus, posture, dtS, enforceLiveGuard = true)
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
			check(input.send(est, nowNs, rig.qImu, rig.aWorld, rig.pHmd, rig.qHmd, if (lHandOk) rig.pLeftHand else null, if (rHandOk) rig.pRightHand else null, fresh))
		}
	}

	@Test
	fun gripLengthIsIndependentAcrossSidesAndRecoverableAfterYawReset() {
		BackgroundSequence().use { run ->
			run.rig.armDeffM[0] = 0.36
			run.rig.armDeffM[1] = 0.265
			run.rig.psiDriftDeg[7] = 18.0
			run.rig.psiDriftDeg[8] = -22.0
			run.feed(2600, 3)
			run.bg.onYawReset()
			run.rig.psiDriftDeg[8] = 8.0
			run.feed(2600, 3)
			val r = run.solve()
			assertEquals(3, r.armCtrlActiveMask)
			assertTrue(r.armCtrlDeffM[0] > 0.34f)
			assertTrue(r.armCtrlDeffM[1] in 0.24f..0.30f)
			assertTrue(r.armCtrlDeffM[0] - r.armCtrlDeffM[1] > 0.055f)
			assertTrue(abs(wrapDeg(r.psiBgDeg[8] - 8.0)) < 5.0)
		}
	}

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

		fun runClip(name: String, file: File, tStartS: Double, tEndS: Double): ClipSummary {
			val metaFile = File(file.parentFile, file.nameWithoutExtension + ".meta.json")
			val lLa = if (metaFile.isFile) parseMetaDouble(metaFile.readText(Charsets.UTF_8), "lowerArmLength", 0.25) else 0.25
			val solves = replaySlimebinIntoBgRef(file, tStartS, tEndS, strideS = BackgroundReferenceEstimator.STRIDE_S)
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

		// The previous solve transfers the 15 s leaving the five-minute history.
		// Skipping three solves drops 45 s of optical support on every window shift.
		val summaries = runParallelOrdered(
			listOf(
				Callable { runClip("234953", f234953, 0.0, 1300.0) },
				Callable { runClip("065729", f065729, 0.0, 2230.0) },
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
			assertFalse(mgr.autoHeading.calibratedMountingMode, "AHR calibratedMountingMode must start false")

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
			// Physically consistent rigid-body 9-IMU synthetic squat sequence (L5.7 [B1]/[B2]):
			// bottom-up FK matching skeleton offsets, central 2nd-difference IMU accel, and stand micro-sway.
			val truePhiDeg = doubleArrayOf(20.0, -35.0, 45.0, -30.0, 40.0, -50.0, 25.0, 60.0, -65.0)
			val rmTrueT = Array(9) { k -> transpose3(rotYMat(-truePhiDeg[k] * DEG)) }
			val hpmCal = skel.humanPoseManager
			val lHead = hpmCal.getOffset(SkeletonConfigOffsets.HEAD).toDouble().coerceAtLeast(0.05)
			val lNeck = hpmCal.getOffset(SkeletonConfigOffsets.NECK).toDouble().coerceAtLeast(0.05)
			val lHip = hpmCal.getOffset(SkeletonConfigOffsets.HIP).toDouble().coerceAtLeast(0.02)
			val lWa = hpmCal.getOffset(SkeletonConfigOffsets.WAIST).toDouble().coerceAtLeast(0.08)
			val lChTot = (
				hpmCal.getOffset(SkeletonConfigOffsets.CHEST).toDouble() +
					hpmCal.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
				).coerceAtLeast(0.15)
			val wHip = hpmCal.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble().coerceAtLeast(0.18)
			val wSh = hpmCal.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble().coerceAtLeast(0.25)
			val dSh = hpmCal.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble().coerceAtLeast(0.04)
			val lTh = hpmCal.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble().coerceAtLeast(0.25)
			val lLleg = hpmCal.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble().coerceAtLeast(0.25)
			val hAnk = 0.125 * lLleg
			val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
			val footShift = -0.05
			val strapRel = arrayOf(
				doubleArrayOf(0.00, 0.02, -0.09),
				doubleArrayOf(0.00, 0.10, -0.09),
				doubleArrayOf(0.00, 0.18, -0.11),
				doubleArrayOf(-0.05, -0.20, -0.06),
				doubleArrayOf(+0.05, -0.20, -0.06),
				doubleArrayOf(-0.04, -0.21, -0.05),
				doubleArrayOf(+0.04, -0.21, -0.05),
				doubleArrayOf(-0.04, -0.15, 0.02),
				doubleArrayOf(+0.04, -0.15, 0.02),
			)
			val nCal = 750 // 15.0 s @ 50 Hz: 3.5 s standLock + 4 smooth C^2 squats (8.0 s) + 3.5 s stand
			val dtCal = 0.02
			val hmdPosCal = Array(nCal) { Vector3.NULL }
			val pTrkCal = Array(9) { DoubleArray(nCal * 3) }
			val rTorArr = Array(nCal) { DoubleArray(9) }
			val rThArr = Array(nCal) { DoubleArray(9) }
			val rShArr = Array(nCal) { DoubleArray(9) }
			val rUaArr = Array(nCal) { DoubleArray(9) }
			for (step in 0 until nCal) {
				val tl = step * dtCal
				val squatS = if (tl in 3.5..11.5) 0.5 * (1.0 - cos(2.0 * PI * (tl - 3.5) / 2.0)) else 0.0
				val rTor = rotXMat(-45.0 * squatS * DEG)
				val rTh = rotXMat(60.0 * squatS * DEG)
				val rSh = rotXMat(-30.0 * squatS * DEG)
				val rUa = rotXMat(-32.0 * squatS * DEG)
				rTorArr[step] = rTor
				rThArr[step] = rTh
				rShArr[step] = rSh
				rUaArr[step] = rUa
				val pAnkX = footShift * rSh[2]
				val pAnkY = hAnk + footShift * rSh[5]
				val pAnkZ = footShift * rSh[8]
				val pKnCx = pAnkX + lTi * rSh[1]
				val pKnCy = pAnkY + lTi * rSh[4]
				val pKnCz = pAnkZ + lTi * rSh[7]
				val pHipX = pKnCx + lTh * rTh[1]
				val pHipY = pKnCy + lTh * rTh[4]
				val pHipZ = pKnCz + lTh * rTh[7]
				val pHsLx = pHipX - 0.5 * wHip * rTor[0]
				val pHsLy = pHipY - 0.5 * wHip * rTor[3]
				val pHsLz = pHipZ - 0.5 * wHip * rTor[6]
				val pHsRx = pHipX + 0.5 * wHip * rTor[0]
				val pHsRy = pHipY + 0.5 * wHip * rTor[3]
				val pHsRz = pHipZ + 0.5 * wHip * rTor[6]
				val pKnLx = pHsLx - lTh * rTh[1]
				val pKnLy = pHsLy - lTh * rTh[4]
				val pKnLz = pHsLz - lTh * rTh[7]
				val pKnRx = pHsRx - lTh * rTh[1]
				val pKnRy = pHsRy - lTh * rTh[4]
				val pKnRz = pHsRz - lTh * rTh[7]
				val pWaX = pHipX + lHip * rTor[1]
				val pWaY = pHipY + lHip * rTor[4]
				val pWaZ = pHipZ + lHip * rTor[7]
				val pChX = pWaX + lWa * rTor[1]
				val pChY = pWaY + lWa * rTor[4]
				val pChZ = pWaZ + lWa * rTor[7]
				val pNkX = pChX + lChTot * rTor[1]
				val pNkY = pChY + lChTot * rTor[4]
				val pNkZ = pChZ + lChTot * rTor[7]
				val pShLx = pNkX - 0.5 * wSh * rTor[0] - dSh * rTor[1]
				val pShLy = pNkY - 0.5 * wSh * rTor[3] - dSh * rTor[4]
				val pShLz = pNkZ - 0.5 * wSh * rTor[6] - dSh * rTor[7]
				val pShRx = pNkX + 0.5 * wSh * rTor[0] - dSh * rTor[1]
				val pShRy = pNkY + 0.5 * wSh * rTor[3] - dSh * rTor[4]
				val pShRz = pNkZ + 0.5 * wSh * rTor[6] - dSh * rTor[7]
				val phH = 2.0 * PI * 0.17 * tl + 11.0 * 1.71
				hmdPosCal[step] = Vector3(
					(pNkX + 1.5e-4 * cos(phH)).toFloat(),
					(pNkY + lNeck).toFloat(),
					(pNkZ - lHead + 1.5e-4 * sin(phH)).toFloat(),
				)
				fun writeCalP(k: Int, rSeg: DoubleArray, ox: Double, oy: Double, oz: Double) {
					val sr = strapRel[k]
					pTrkCal[k][step * 3 + 0] = ox + rSeg[0] * sr[0] + rSeg[1] * sr[1] + rSeg[2] * sr[2]
					pTrkCal[k][step * 3 + 1] = oy + rSeg[3] * sr[0] + rSeg[4] * sr[1] + rSeg[5] * sr[2]
					pTrkCal[k][step * 3 + 2] = oz + rSeg[6] * sr[0] + rSeg[7] * sr[1] + rSeg[8] * sr[2]
				}
				writeCalP(0, rTor, pHipX, pHipY, pHipZ)
				writeCalP(1, rTor, pWaX, pWaY, pWaZ)
				writeCalP(2, rTor, pChX, pChY, pChZ)
				writeCalP(3, rTh, pHsLx, pHsLy, pHsLz)
				writeCalP(4, rTh, pHsRx, pHsRy, pHsRz)
				writeCalP(5, rSh, pKnLx, pKnLy, pKnLz)
				writeCalP(6, rSh, pKnRx, pKnRy, pKnRz)
				writeCalP(7, rUa, pShLx, pShLy, pShLz)
				writeCalP(8, rUa, pShRx, pShRy, pShRz)
			}
			val invDt2Cal = 1.0 / (dtCal * dtCal)
			var nowNs = System.nanoTime() + 1_000_000L
			val dtNs = 20_000_000L
			for (step in 0 until nCal) {
				val tl = step * dtCal
				val ii = step.coerceIn(1, nCal - 2)
				head.position = hmdPosCal[step]
				val phHq = 2.0 * PI * 0.19 * tl + 11.0 * 1.13
				head.setRotation(Quaternion(1.0f, (2.5e-4 * cos(phHq)).toFloat(), 0f, (2.5e-4 * sin(phHq)).toFloat()).unit())
				for (k in 0 until 9) {
					val rSeg = when {
						k in 0..2 -> rTorArr[step]
						k == 3 || k == 4 -> rThArr[step]
						k == 5 || k == 6 -> rShArr[step]
						else -> rUaArr[step]
					}
					val phK = 2.0 * PI * 0.19 * tl + k * 1.13
					val qMicro = Quaternion(1.0f, (2.5e-4 * cos(phK)).toFloat(), 0f, (2.5e-4 * sin(phK)).toFloat()).unit()
					val qRawK = (IkMath.mat3ToQuat(mul3(rSeg, rmTrueT[k])) * qMicro).unit()
					imus[k].setRotation(qRawK)
					val pk = pTrkCal[k]
					val axW = (pk[(ii + 1) * 3 + 0] - 2.0 * pk[ii * 3 + 0] + pk[(ii - 1) * 3 + 0]) * invDt2Cal
					val ayW = (pk[(ii + 1) * 3 + 1] - 2.0 * pk[ii * 3 + 1] + pk[(ii - 1) * 3 + 1]) * invDt2Cal
					val azW = (pk[(ii + 1) * 3 + 2] - 2.0 * pk[ii * 3 + 2] + pk[(ii - 1) * 3 + 2]) * invDt2Cal
					val phA = 2.0 * PI * 1.3 * tl + k * 1.47
					val aWorldRaw = Vector3(
						(axW + 2.0e-3 * cos(phA)).toFloat(),
						(ayW + 2.0e-3 * sin(phA * 1.13)).toFloat(),
						(azW + 2.0e-3 * sin(phA)).toFloat(),
					)
					imus[k].setAcceleration(qRawK.inv().sandwich(aWorldRaw))
				}
				skel.stampSyntheticPackets(nowNs)
				mgr.preUpdatePose(nowNs)
				nowNs += dtNs
			}
			mgr.handleMountingAction("stop")
			mgr.awaitCalibration()

			assertTrue(mgr.isSharkMountingCalibrated(), "SHARK mounting apply must set sharkMountingCalibrated = true")
			assertTrue(mgr.autoHeading.calibratedMountingMode, "AHR must lockstep calibratedMountingMode = true")
			assertTrue(mgr.configManager.config.sharkMountingCalibrated, "Config must persist sharkMountingCalibrated = true")
			assertTrue(mgr.autoHeading.isCalLocked(), "Calibrated lockstep must immediately lock body calibration")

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
			assertTrue(mgr.autoHeading.calibratedMountingMode, "onYawReset must preserve AHR calibratedMountingMode")

			// Manual resetTrackersMounting clears sharkMountingCalibrated to false
			skel.resetTrackersMounting("manual_ski_pose", emptyList())
			assertFalse(mgr.isSharkMountingCalibrated(), "Manual resetTrackersMounting must clear sharkMountingCalibrated")
			assertFalse(mgr.autoHeading.calibratedMountingMode, "Manual resetTrackersMounting must clear AHR calibratedMountingMode")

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
					val est = newBgRef()
					try {
						est.setCalibratedMountingMode(true)
						val rig = Wave4SyntheticRig()
						rig.psiDriftDeg.fill(0.0)
						feedRig(est, rig, 0.0, 60.0)
						assertTrue(solve(est))
						// Pure YAW reset with R_SH (slot 6) duck-footed by -15 deg (Delta_hw = +15 -> residual = -15 deg)
						est.onYawReset()
						rig.psiDriftDeg[IkDefaults.IMU_R_SHIN] = -15.0
						feedRig(est, rig, 60.0, 45.0)
						val ok = solve(est)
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
					val drive = ActuatorRig()
					drive.seedConvergedStraps()
					drive.ampScale = 0.0
					val ah = drive.actuator
					val est = newBgRef()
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
						solve(est)
						val res = est.getLatestResult()
						// Feed standing BgRef result to AHR while bodyAllowed == false (quiet stand)
						drive.publication = res
						drive.sessionStartS = 70.0
						drive.stepTicks(200, dtS = 0.02)
						val maxApp = (0 until 7).maxOf { abs(ah.getAppliedYawDeg(it)) }
						ContCheck("instant_0deg_stand_hold", maxApp < 1e-9, "max |appliedYawDeg| at stand = $maxApp deg")
					} finally {
						ah.shutdown()
						est.releaseBuffers()
					}
				},
				// Regime 3: 40 deg pre-tap strap slip hazard: holds at stand (NO -38.9 deg yank!) and breaks cleanly on walk
				Callable {
					val est = newBgRef()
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
						val okStand = solve(est)
						val resStand = est.getLatestResult()
						val standPsi = resStand.psiBgDeg[IkDefaults.IMU_R_SHIN]
						val standSig = resStand.sigmaBgDeg[IkDefaults.IMU_R_SHIN]
						// Either unpublished (sigma > 12 deg) or small (< 5 deg): NEVER yanked to -38.9 deg!
						val standSafe = okStand && (standSig > 12.0 || abs(standPsi) < 5.0)

						// Now walk -> post-reset SVF4 corroborates 0.0 deg and breaks the 40 deg slip cleanly
						rig.staticTorso = false
						feedRig(est, rig, 75.5, 45.0)
						val okWalk = solve(est)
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
		val recording = File(REC_105837)
		if (recording.exists()) {
			val modes = runParallelOrdered(
				listOf(false, false, true).map { mode ->
					Callable { replaySlimebinIntoBgRef(recording, 0.0, 360.0, strideS = 90.0, calibratedMode = mode) }
				},
			)
			assertTrue(modes.all { it.isNotEmpty() })
			assertEquals(modes[0].size, modes[1].size)
			for (i in modes[0].indices) {
				assertTrue(modes[0][i].psiBgDeg.contentEquals(modes[1][i].psiBgDeg))
			}
		}
	}

	@Test
	fun discardedPriorCannotReappearInQuietFrames() {
		BackgroundSequence().use { run ->
			run.feed(18000)
			val initial = run.solve()
			assertTrue(initial.minEigBg[3] > 12.0)
			run.bg.requestStrapPriorReanchor(1 shl 3)
			run.rig.staticTorso = true
			run.feed(15100)
			val after = run.solve()
			assertTrue(after.minEigBg[3] < 1e-6)
			assertTrue(after.minEigBg[2] > 0.0)
		}
	}

	@Test
	fun testWave4bM4aReanchorSyntheticUnit() {
		// Part B: M4a OTPE state-machine contract, exclusions (E6/E7/E8), 33% leg cap & anatomical clamp
		val otpe = OnlineTrackerPositionEstimator()
		otpe.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		// Lock all active edges GREEN with known baseline uOnlineHat = TRUE_U (zero reflection)
		otpe.seedConvergedStrapsForReplay(TRUE_U, DoubleArray(9) { 80.0 }, doubleArrayOf(0.0, 0.20, 0.0))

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
		assertEquals(0, otpe.m4aReanchorCount, "4.2 cm (< 5.0 cm) must NOT trigger M4a")
		val u3AfterCap = DoubleArray(6).also { otpe.copyEdgeU(3, it) }
		val uHatE3AfterCap = u3AfterCap[3] - TRUE_U[3][3]
		assertTrue(
			uHatE3AfterCap >= 0.008 && uHatE3AfterCap <= 0.042 * 0.34 + 1e-4,
			"33% leg cap must fuse shift into [0.8 cm, 33.3% of 4.2 cm] (got ${uHatE3AfterCap * 100.0} cm)",
		)

		// B2. First clean >= 5.0 cm window (t = 300 s, +6.0 cm radial X on E3 child) sets pending only
		otpe.applyBackgroundStrapEstimate(makeBgRes(2L, 300.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.060, 0.0, 0.0)))
		assertEquals(0, otpe.m4aReanchorCount)

		// B3. Non-disjoint window (t = 500 s, dt = 200 s < 300 s) must NOT trigger
		otpe.applyBackgroundStrapEstimate(makeBgRes(3L, 500.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.060, 0.0, 0.0)))
		assertEquals(0, otpe.m4aReanchorCount, "Non-disjoint (< 300 s) window must NOT trigger M4a")

		// B4. Opposite-direction disjoint window (cos = -1.0 < 0.70) must NOT trigger (resets pending)
		otpe.applyBackgroundStrapEstimate(makeBgRes(4L, 650.0, 3, doubleArrayOf(0.0, 0.0, 0.0, -0.060, 0.0, 0.0)))
		assertEquals(0, otpe.m4aReanchorCount, "Opposite-direction (cos < 0.70) must NOT trigger M4a")

		// B5. Clean < 5.0 cm window clears pending (verified when next window at t=1000 s does not trigger)
		otpe.applyBackgroundStrapEstimate(makeBgRes(5L, 700.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.015, 0.0, 0.0)))
		assertEquals(0, otpe.m4aReanchorCount)

		// B6. Two disjoint clean windows (t = 1000 s & t = 1305 s, dt = 305 s >= 300 s, cos = 1.0) trigger re-anchor!
		//     Also test anatomical clamping (pass extreme +0.60 m radial & negative axial on E3 child so clamp enforces bounds)
		//     and post-reanchor stability across solveAndCheckGreen.
		otpe.applyBackgroundStrapEstimate(makeBgRes(6L, 1000.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.60, -0.35, 0.0)))
		assertEquals(0, otpe.m4aReanchorCount, "Single window after B5 clear must arm pending without triggering")
		otpe.applyBackgroundStrapEstimate(makeBgRes(7L, 1305.0, 3, doubleArrayOf(0.0, 0.0, 0.0, 0.60, -0.35, 0.0)))
		assertEquals(1, otpe.m4aReanchorCount, "Disjoint 2-window >= 5 cm cos>=0.70 must trigger M4a re-anchor")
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
		assertTrue(otpe.getEdgeOnlineMinEig(3) >= 40.0, "Re-anchored edgeOnlineMinEig[3] must be >= 40.0, got ${otpe.getEdgeOnlineMinEig(3)}")
		val reanchoredU3 = DoubleArray(6) { snap54[3 * 6 + it] }
		otpe.solveAndCheckGreen(1320.0)
		val snap54PostSolve = DoubleArray(54)
		otpe.copyOnlineStrapSnapshot(snap54PostSolve)
		for (i in 0 until 6) {
			assertEquals(
				reanchoredU3[i],
				snap54PostSolve[3 * 6 + i],
				1e-9,
				"Re-anchored uOnlineHat[3][$i] must hold after solveAndCheckGreen runs",
			)
		}
		assertTrue(
			otpe.getEdgeOnlineMinEig(3) >= 40.0,
			"Re-anchored edgeOnlineMinEig[3] must stay >= 40.0 after solveAndCheckGreen (got ${otpe.getEdgeOnlineMinEig(3)})",
		)
		assertEquals(1 shl 3, otpe.consumePendingBgPriorReanchorMask(), "Re-anchor must emit bitmask (1<<3)")
		assertEquals(0, otpe.consumePendingBgPriorReanchorMask(), "consumePendingBgPriorReanchorMask must clear after read")

		// B7. E6/E7 arms and E8 (HIP->CHEST) MUST be excluded even with +10 cm across disjoint clean windows
		for (exclEdge in intArrayOf(6, 7, 8)) {
			otpe.applyBackgroundStrapEstimate(makeBgRes(10L + exclEdge * 2L, 1500.0, exclEdge, doubleArrayOf(0.0, 0.0, 0.0, 0.10, 0.0, 0.0)))
			otpe.applyBackgroundStrapEstimate(makeBgRes(11L + exclEdge * 2L, 1850.0, exclEdge, doubleArrayOf(0.0, 0.0, 0.0, 0.10, 0.0, 0.0)))
		}
		assertEquals(1, otpe.m4aReanchorCount, "E6/E7 arms and E8 must be strictly excluded from M4a re-anchor")

		// B8. clearBackgroundState clears pending M4a state (verified black-box: single disjoint post-clear window cannot trigger)
		otpe.applyBackgroundStrapEstimate(makeBgRes(30L, 2000.0, 4, doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.08, 0.0)))
		otpe.clearBackgroundState()
		otpe.applyBackgroundStrapEstimate(makeBgRes(31L, 2350.0, 4, doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.08, 0.0)))
		assertEquals(1, otpe.m4aReanchorCount, "clearBackgroundState must clear pending M4a state")

		// Part C: End-to-end synthetic 5 cm radial & 10 cm axial shift detection via real BgRef + OTPE (parallel)
		data class ShiftRun(val name: String, val ok: Boolean, val detail: String)
		val shiftTasks = listOf(
			// C1. +5.5 cm radial X shift on R_TH (E3 child)
			Callable {
				val est = newBgRef()
				val o = OnlineTrackerPositionEstimator()
				try {
					o.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
					o.setActiveTopology(waist = true, leftArm = false, rightArm = false)
					val rig = Wave4SyntheticRig()
					// Pre-shift 300 s: learn & lock GREEN naturally via stepFromBus built-in 1 Hz solveAndCheckGreen (zero reflection)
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
						"C1 OTPE must lock GREEN naturally over 300 s without reflection (nGreen=${o.nGreenEdges()}/${o.activeEdgeCount()}, eigs=${(0 until 6).map { o.getEdgeOnlineMinEig(it) }})",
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
						if (solve(est)) {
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
				val est = newBgRef()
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
						"C2 OTPE must lock GREEN naturally over 300 s without reflection (nGreen=${o.nGreenEdges()}/${o.activeEdgeCount()}, eigs=${(0 until 6).map { o.getEdgeOnlineMinEig(it) }})",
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
						if (solve(est)) {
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
			val edgeDiag: String,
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
			val solves = replaySlimebinIntoBgRef(file, 0.0, tEndS, strideS = 60.0, otpe = otpe)
			val cleanWins = solves.count { it.windowStrapCleanMask != 0 }
			val lockedMask = otpe.copyOnlineStrapSnapshot(DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6))
			val snap = otpe.lastSnapshot
			val diag = (0 until 9).joinToString(" | ") { e ->
				"E$e(act=${otpe.isEdgeActive(e)},sol=${otpe.isEdgeSolved(e)},G=${otpe.isEdgeGreen(e)},onEig=${"%.1f".format(otpe.getEdgeOnlineMinEig(e))},eig=${"%.1f".format(otpe.getEdgeMinEig(e))},ver=${otpe.isEdgeVerifying(e)},slip=${otpe.isEdgeSuspectedSlip(e)})"
			} +
				" snapStab=" +
				snap.edges.joinToString(",") { "${it.name}:${"%.2f".format(it.stabCm)}cm" }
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
				diag,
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
				// In Brick 4, OTPE solves torso+leg edges E0..E5 (+ aux E8) while E6/E7 use static priors.
				// Full-lock clean controls (023041, 234953) must lock all 6/6 solved active edges; short 360 s
				// 234658_yaw46 (requireLockedMask=false, E1 below torso eig1/3 gate identically to v1) locks >= 5/6.
				val minExpectedGreen = if (c.requireLockedMask) 6 else 5
				assertTrue(
					c.nGreen >= minExpectedGreen,
					"${c.name}: expected >= $minExpectedGreen GREEN OTPE edges during replay (got ${c.nGreen}/${c.activeEdges}) [${c.edgeDiag}]",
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

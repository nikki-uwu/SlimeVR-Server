package dev.slimevr.unit

import com.sun.management.GarbageCollectionNotificationInfo
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.IkCaptureBuffer
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.OtpeLegacyBatchWarmStart
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.EigenDecomposition
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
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
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToLong
import kotlin.math.sin
import kotlin.math.sqrt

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

	@Test
	fun testRealSlimebinBatchWarmStartDoubleParityBelowOneMillimeter() {
		val uc = 0.19991
		val ch = 0.19991
		val wa = 0.18464
		val hp = 0.041122817
		val th = 0.41781
		val sn = 0.50828
		val ua = 0.31701
		val hw = 0.26
		val sw = 0.35

		val realWindows = listOf(
			Triple(OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_105837, 144.0 to 260.0, "105837"),
			Triple(OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_060149, 0.0 to 30.0, "060149"),
			Triple(OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_075537, 0.0 to 30.0, "075537"),
			Triple(OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_231106, 617.0 to 652.8, "231106"),
			Triple(OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_120851, 24.7 to 48.9, "120851"),
		)
		assumeTrue(realWindows.all { it.first.exists() }, "Required real .slimebin captures not present")

		data class WindowParityResult(
			val label: String,
			val nW: Int,
			val streamedSize: Int,
			val refSize: Int,
			val sessionMaxDiffCm: Double,
			val worstEdge: String,
		)
		val exec = Executors.newFixedThreadPool(min(realWindows.size, Runtime.getRuntime().availableProcessors().coerceIn(4, 8)))
		var completedNormally = false
		val parityResults = try {
			val futures = realWindows.map { (file, win, label) ->
				exec.submit(
					Callable {
						val sl = Session10HardeningTest.loadSlimebinSlice(file, win.first, win.second, stride = 3)
						val rc0 = sl.rc[0]
						val nW = sl.t.indices.takeWhile { sl.rc[it] == rc0 }.size
						if (nW < 100) {
							return@Callable WindowParityResult(label, nW, 0, 0, 0.0, "")
						}
						val tW = DoubleArray(nW) { sl.t[it] - sl.t[0] }
						val rW = DoubleArray(nW * 81)
						val aW = DoubleArray(nW * 27)
						val fmW = IntArray(nW) { 0x1FF }
						for (i in 0 until nW) {
							System.arraycopy(sl.rAdjAll[i], 0, rW, i * 81, 81)
							System.arraycopy(sl.aWorldAll[i], 0, aW, i * 27, 27)
						}

						val streamed = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
							n = nW,
							tSec = tW,
							rAligned = rW,
							aWorld = aW,
							freshMask = fmW,
							hasWaist = true,
							hasLeftArm = true,
							hasRightArm = true,
							upperChestLen = uc,
							chestLen = ch,
							waistLen = wa,
							hipLen = hp,
							upperLegLen = th,
							lowerLegLen = sn,
							upperArmLen = ua,
							hipsWidth = hw,
							shouldersWidth = sw,
						)
						val refDouble = referenceDoublePrecisionSolveBatchZpSvf4(
							n = nW,
							tSec = tW,
							rAligned = rW,
							aWorld = aW,
							freshMask = fmW,
							upperChestLen = uc,
							chestLen = ch,
							waistLen = wa,
							hipLen = hp,
							upperLegLen = th,
							lowerLegLen = sn,
							upperArmLen = ua,
							hipsWidth = hw,
							shouldersWidth = sw,
						)

						var sessionMaxDiffCm = 0.0
						var worstEdge = ""
						if (streamed.size == 8 && refDouble.size == 8) {
							for (ed in OnlineTrackerPositionEstimator.EDGES) {
								val uNew = streamed[ed.name]!!
								val uRef = refDouble[ed.name]!!
								val dpCm = sqrt(
									(uNew[0] - uRef[0]) *
										(uNew[0] - uRef[0]) +
										(uNew[1] - uRef[1]) *
										(uNew[1] - uRef[1]) +
										(uNew[2] - uRef[2]) *
										(uNew[2] - uRef[2]),
								) *
									100.0
								val dcCm = sqrt(
									(uNew[3] - uRef[3]) *
										(uNew[3] - uRef[3]) +
										(uNew[4] - uRef[4]) *
										(uNew[4] - uRef[4]) +
										(uNew[5] - uRef[5]) *
										(uNew[5] - uRef[5]),
								) *
									100.0
								val edgeMax = max(dpCm, dcCm)
								if (edgeMax > sessionMaxDiffCm) {
									sessionMaxDiffCm = edgeMax
									worstEdge = ed.name
								}
							}
						}
						WindowParityResult(label, nW, streamed.size, refDouble.size, sessionMaxDiffCm, worstEdge)
					},
				)
			}
			val out = futures.map { f ->
				try {
					f.get()
				} catch (e: ExecutionException) {
					throw (e.cause ?: e)
				}
			}
			completedNormally = true
			out
		} finally {
			if (completedNormally) {
				exec.shutdown()
			} else {
				exec.shutdownNow()
			}
			exec.awaitTermination(30L, TimeUnit.SECONDS)
		}

		var overallMaxDiffCm = 0.0
		for (r in parityResults) {
			assumeTrue(r.nW >= 100, "${r.label} contiguous frames too few: ${r.nW}")
			assertEquals(8, r.streamedSize)
			assertEquals(8, r.refSize)
			if (r.sessionMaxDiffCm > overallMaxDiffCm) overallMaxDiffCm = r.sessionMaxDiffCm
			println(
				"[SlimebinParity ${r.label}] n=${r.nW} maxDiff=${"%.6f".format(r.sessionMaxDiffCm)} cm (worstEdge=${r.worstEdge})",
			)
			assertTrue(
				r.sessionMaxDiffCm < 0.1,
				"${r.label} streaming vs d=81 Double parity exceeded 0.1 cm: ${r.sessionMaxDiffCm} cm on ${r.worstEdge}",
			)
		}
		println("[SlimebinParity SUMMARY] overallMaxDiff=${"%.6f".format(overallMaxDiffCm)} cm (< 0.1 cm gate)")
	}

	companion object {
		private fun clampVec3Ref(u: DoubleArray, off: Int, maxM: Double) {
			val n2 = u[off] * u[off] + u[off + 1] * u[off + 1] + u[off + 2] * u[off + 2]
			if (!n2.isFinite()) {
				u[off] = 0.0
				u[off + 1] = 0.0
				u[off + 2] = 0.0
				return
			}
			if (n2 > maxM * maxM) {
				val s = maxM / sqrt(n2)
				u[off] *= s
				u[off + 1] *= s
				u[off + 2] *= s
			}
		}

		private fun clampRadialAndNormRef(u: DoubleArray, off: Int, maxRad: Double, maxNorm: Double) {
			clampVec3Ref(u, off, maxNorm)
			val rx = u[off]
			val rz = u[off + 2]
			val r2 = rx * rx + rz * rz
			if (r2 > maxRad * maxRad && r2 > 1e-18) {
				val s = maxRad / sqrt(r2)
				u[off] = rx * s
				u[off + 2] = rz * s
			}
			clampVec3Ref(u, off, maxNorm)
		}

		private fun clampEndpointDeviationRef(u: DoubleArray, off: Int, nom: DoubleArray, maxDev: Double) {
			val dx = u[off] - nom[off]
			val dy = u[off + 1] - nom[off + 1]
			val dz = u[off + 2] - nom[off + 2]
			val d2 = dx * dx + dy * dy + dz * dz
			if (!d2.isFinite()) {
				u[off] = nom[off]
				u[off + 1] = nom[off + 1]
				u[off + 2] = nom[off + 2]
				return
			}
			if (d2 > maxDev * maxDev) {
				val s = maxDev / sqrt(d2)
				u[off] = nom[off] + dx * s
				u[off + 1] = nom[off + 1] + dy * s
				u[off + 2] = nom[off + 2] + dz * s
			}
		}

		private fun maxRadialRef(e: Int, isChild: Boolean): Double = when (e) {
			0 -> 0.13
			1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> if (isChild) 0.22 else 0.14
			2, 3 -> if (isChild) 0.13 else 0.295
			4, 5 -> if (isChild) 0.11 else 0.13
			6, 7 -> if (isChild) 0.13 else 0.295
			else -> 0.295
		}

		private fun isValidSingleEdgeGeometryRef(
			e: Int,
			v0: Double,
			v1: Double,
			v2: Double,
			v3: Double,
			v4: Double,
			v5: Double,
		): Boolean {
			if (!v0.isFinite() || !v1.isFinite() || !v2.isFinite() || !v3.isFinite() || !v4.isFinite() || !v5.isFinite()) {
				return false
			}
			val normP = sqrt(v0 * v0 + v1 * v1 + v2 * v2)
			val normC = sqrt(v3 * v3 + v4 * v4 + v5 * v5)
			val radP = hypot(v0, v2)
			val radC = hypot(v3, v5)
			if (normP > IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M ||
				normC > IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M ||
				radP > IkHeadingConfigManager.MAX_SAVED_RADIAL_M ||
				radC > IkHeadingConfigManager.MAX_SAVED_RADIAL_M
			) {
				return false
			}
			when (e) {
				1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> if (v4 >= 0.0) return false
				2, 3 -> if (v4 <= 0.0) return false
				4, 5 -> if (v1 >= 0.0 || v4 <= 0.0) return false
				6, 7 -> if (v4 <= 0.0) return false
			}
			return true
		}

		/**
		 * Exact full-width d=81 / d=27 Double-precision baseline reference matching HEAD before
		 * memory-bounded Float32 tree streaming.
		 */
		private fun referenceDoublePrecisionSolveBatchZpSvf4(
			n: Int,
			tSec: DoubleArray,
			rAligned: DoubleArray,
			aWorld: DoubleArray,
			freshMask: IntArray,
			upperChestLen: Double,
			chestLen: Double,
			waistLen: Double,
			hipLen: Double,
			upperLegLen: Double,
			lowerLegLen: Double,
			upperArmLen: Double,
			hipsWidth: Double,
			shouldersWidth: Double,
		): Map<String, DoubleArray> {
			val anatCold = OnlineTrackerPositionEstimator.buildAnatColdPriors(
				upperChestLen,
				chestLen,
				waistLen,
				hipLen,
				upperLegLen,
				lowerLegLen,
				upperArmLen,
				hipsWidth,
				shouldersWidth,
			)
			val lHp = max(0.02, hipLen)
			val lCh = max(0.10, upperChestLen + chestLen)
			val lTh = max(0.10, upperLegLen)
			val lSn = max(0.10, lowerLegLen)
			val lUa = max(0.10, upperArmLen)

			val rIn = DoubleArray(n * 81)
			val aIn = DoubleArray(n * 27)
			val cleanFresh = IntArray(n)
			for (i in 0 until n) {
				val mask = freshMask[i]
				var cm = 0
				val aBase = i * 27
				val rBase = i * 81
				for (k in 0 until 9) {
					val aOff = aBase + k * 3
					val rOff = rBase + k * 9
					var ok = (mask and (1 shl k)) != 0
					if (ok) {
						for (m in 0 until 3) if (!aWorld[aOff + m].isFinite()) ok = false
						for (m in 0 until 9) if (!rAligned[rOff + m].isFinite()) ok = false
					}
					if (ok) {
						aIn[aOff + 0] = aWorld[aOff + 0]
						aIn[aOff + 1] = aWorld[aOff + 1]
						aIn[aOff + 2] = aWorld[aOff + 2]
						System.arraycopy(rAligned, rOff, rIn, rOff, 9)
						cm = cm or (1 shl k)
					} else {
						rIn[rOff + 0] = 1.0
						rIn[rOff + 4] = 1.0
						rIn[rOff + 8] = 1.0
					}
				}
				cleanFresh[i] = cm
			}

			val aF = DoubleArray(n * 27)
			val aD2 = DoubleArray(n * 27)
			val rF = DoubleArray(n * 81)
			val kF = DoubleArray(n * 81)
			IkMath.zpSvf4AndAccel(aIn, n, 27, tSec, 4.5, OnlineTrackerPositionEstimator.MAX_DT_S, aF, aD2)
			IkMath.zpSvf4AndAccel(rIn, n, 81, tSec, 4.5, OnlineTrackerPositionEstimator.MAX_DT_S, rF, kF)

			val dtV = DoubleArray(n)
			val dt0 = if (n >= 2) tSec[1] - tSec[0] else 0.006
			dtV[0] = if (dt0.isFinite()) dt0.coerceIn(0.0, OnlineTrackerPositionEstimator.MAX_DT_S) else 0.0
			for (i in 1 until n) {
				val d = tSec[i] - tSec[i - 1]
				dtV[i] = if (d.isFinite()) d.coerceIn(0.0, OnlineTrackerPositionEstimator.MAX_DT_S) else 0.0
			}
			val tStart = tSec[0]
			val tEnd = tSec[n - 1]
			val interior = BooleanArray(n)
			var interiorCount = 0
			for (i in 0 until n) {
				val inWin = (tSec[i] - tStart >= 0.35) && (tEnd - tSec[i] >= 0.35)
				interior[i] = inWin
				if (inWin) interiorCount++
			}
			if (interiorCount < 30) interior.fill(true)

			val sigK = Array(9) { DoubleArray(9) }
			val quietSq = OnlineTrackerPositionEstimator.BCLS_QUIET_K_FROB_MAX * OnlineTrackerPositionEstimator.BCLS_QUIET_K_FROB_MAX
			for (k in 0 until 9) {
				var qDtSum = 0.0
				val sig = sigK[k]
				val bit = 1 shl k
				for (i in 0 until n) {
					if (!interior[i] || (cleanFresh[i] and bit) == 0) continue
					val kOff = i * 81 + k * 9
					var kSq = 0.0
					for (m in 0 until 9) {
						val kv = kF[kOff + m]
						kSq += kv * kv
					}
					if (!kSq.isFinite() || kSq >= quietSq) continue
					val dt = dtV[i]
					if (dt <= 0.0) continue
					qDtSum += dt
					for (r in 0 until 3) {
						val k0r = kF[kOff + r]
						val k1r = kF[kOff + 3 + r]
						val k2r = kF[kOff + 6 + r]
						for (c in r until 3) {
							val v = dt * (k0r * kF[kOff + c] + k1r * kF[kOff + 3 + c] + k2r * kF[kOff + 6 + c])
							sig[r * 3 + c] += v
							if (c != r) sig[c * 3 + r] += v
						}
					}
				}
				if (qDtSum >= OnlineTrackerPositionEstimator.BCLS_MIN_QUIET_DT_S) {
					val inv = 1.0 / qDtSum
					for (m in 0 until 9) sig[m] *= inv
				} else {
					sig.fill(0.0)
					sig[0] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
					sig[4] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
					sig[8] = OnlineTrackerPositionEstimator.BCLS_DEFAULT_SIGMA_K
				}
			}

			val charLens = doubleArrayOf(0.24, 0.32, 0.42, 0.42, 0.46, 0.46, 0.30, 0.30, 0.56)
			val lam = OnlineTrackerPositionEstimator.COLD_LAMBDA
			val out = LinkedHashMap<String, DoubleArray>(8)
			for (ed in OnlineTrackerPositionEstimator.EDGES) {
				val e = ed.index
				val p = ed.parent
				val c = ed.child
				val nom = anatCold[e]
				val reqMask = (1 shl p) or (1 shl c)
				var vc = 0
				for (i in 0 until n) if (interior[i] && (cleanFresh[i] and reqMask) == reqMask) vc++
				if (vc < 25) {
					out[ed.name] = nom.copyOf()
					continue
				}
				val uPr = nom.copyOf()
				val uCur = nom.copyOf()
				val gRaw = DoubleArray(36)
				val rhsE = DoubleArray(6)
				val bias6 = DoubleArray(36)
				val matRaw = Array(6) { DoubleArray(6) }
				val matBias = Array(6) { DoubleArray(6) }
				val matDiff = Array(6) { DoubleArray(6) }
				val matDeb = Array(6) { DoubleArray(6) }
				val rhsDeb = DoubleArray(6)
				val aMat = DoubleArray(18)
				val yVec = DoubleArray(3)
				val ebFl = DoubleArray(6)
				val lamMode = DoubleArray(6)
				val dBase = max(
					OnlineTrackerPositionEstimator.CAUCHY_FLOOR_MPS2,
					OnlineTrackerPositionEstimator.CAUCHY_EDGE_LEN_COEFF * charLens[e],
				)
				for (iter in 0 until 4) {
					gRaw.fill(0.0)
					rhsE.fill(0.0)
					var wDtSum = 0.0
					for (i in 0 until n) {
						if (!interior[i] || (cleanFresh[i] and reqMask) != reqMask) continue
						val dt = dtV[i]
						if (dt <= 0.0) continue
						val pKOff = i * 81 + p * 9
						val cKOff = i * 81 + c * 9
						val pAOff = i * 27 + p * 3
						val cAOff = i * 27 + c * 3
						var apSq = 0.0
						var acSq = 0.0
						for (m in 0 until 3) {
							val ap = aF[pAOff + m]
							val ac = aF[cAOff + m]
							apSq += ap * ap
							acSq += ac * ac
						}
						if (!apSq.isFinite() || !acSq.isFinite() || apSq > 35.0 * 35.0 || acSq > 35.0 * 35.0) continue
						var kpSq = 0.0
						var kcSq = 0.0
						for (m in 0 until 9) {
							val kpVal = kF[pKOff + m]
							val kcVal = kF[cKOff + m]
							kpSq += kpVal * kpVal
							kcSq += kcVal * kcVal
						}
						if (!kpSq.isFinite() || !kcSq.isFinite() || kpSq > 250.0 * 250.0 || kcSq > 250.0 * 250.0) continue
						val kp = sqrt(kpSq)
						val kc = sqrt(kcSq)
						if (max(kp, kc) < 2.0) continue
						if (e in 2..5 && kc < 2.0) continue
						var rSq = 0.0
						var ySq = 0.0
						for (row in 0 until 3) {
							val pRow = pKOff + row * 3
							val cRow = cKOff + row * 3
							val aRow = row * 6
							aMat[aRow + 0] = kF[pRow + 0]
							aMat[aRow + 1] = kF[pRow + 1]
							aMat[aRow + 2] = kF[pRow + 2]
							aMat[aRow + 3] = -kF[cRow + 0]
							aMat[aRow + 4] = -kF[cRow + 1]
							aMat[aRow + 5] = -kF[cRow + 2]
							val yVal = aF[cAOff + row] - aF[pAOff + row]
							yVec[row] = yVal
							ySq += yVal * yVal
							val pred = aMat[aRow + 0] *
								uCur[0] +
								aMat[aRow + 1] *
								uCur[1] +
								aMat[aRow + 2] *
								uCur[2] +
								aMat[aRow + 3] *
								uCur[3] +
								aMat[aRow + 4] *
								uCur[4] +
								aMat[aRow + 5] *
								uCur[5]
							val res = yVal - pred
							rSq += res * res
						}
						if (!rSq.isFinite() || !ySq.isFinite()) continue
						val dSc = dBase + OnlineTrackerPositionEstimator.CAUCHY_Y_ALPHA * sqrt(ySq)
						val ratioSq = rSq / (dSc * dSc)
						val dtC = dt / (1.0 + ratioSq * ratioSq)
						wDtSum += dtC
						for (a in 0 until 6) {
							val a0 = aMat[a]
							val a1 = aMat[6 + a]
							val a2 = aMat[12 + a]
							rhsE[a] += dtC * (a0 * yVec[0] + a1 * yVec[1] + a2 * yVec[2])
							for (b in a until 6) {
								val v = dtC * (a0 * aMat[b] + a1 * aMat[6 + b] + a2 * aMat[12 + b])
								gRaw[a * 6 + b] += v
								if (b != a) gRaw[b * 6 + a] += v
							}
						}
					}
					bias6.fill(0.0)
					for (r in 0 until 3) {
						for (col in 0 until 3) {
							bias6[r * 6 + col] = wDtSum * sigK[p][r * 3 + col]
							bias6[(3 + r) * 6 + (3 + col)] = wDtSum * sigK[c][r * 3 + col]
						}
					}
					for (r in 0 until 6) for (col in 0 until 6) matRaw[r][col] = gRaw[r * 6 + col]
					val decRaw = EigenDecomposition(Array2DRowRealMatrix(matRaw, false))
					val eigsRaw = decRaw.realEigenvalues
					val vRaw = decRaw.v
					for (k in 0 until 6) {
						val rawD = max(0.0, eigsRaw[k])
						var bD = 0.0
						for (r in 0 until 6) {
							val vr = vRaw.getEntry(r, k)
							var bvc = 0.0
							for (col in 0 until 6) bvc += bias6[r * 6 + col] * vRaw.getEntry(col, k)
							bD += vr * bvc
						}
						val bPos = max(0.0, bD)
						val debD = if (wDtSum > 1e-6 && rawD > 2.5 * bPos && rawD >= 12.0) {
							max(rawD - bPos, 0.35 * rawD)
						} else {
							rawD
						}
						ebFl[k] = debD
						lamMode[k] = if (debD < 25.0) {
							min(lam * 100.0, lam * (25.0 / max(debD, 0.5)).pow(1.5))
						} else {
							lam
						}
					}
					for (r in 0 until 6) {
						for (col in r until 6) {
							var sumA = 0.0
							var sumL = 0.0
							for (k in 0 until 6) {
								val vr = vRaw.getEntry(r, k)
								val vc = vRaw.getEntry(col, k)
								val lK = lamMode[k]
								sumA += (ebFl[k] + lK) * vr * vc
								sumL += lK * vr * vc
							}
							matDeb[r][col] = sumA
							matDeb[col][r] = sumA
							matBias[r][col] = sumL
							matBias[col][r] = sumL
						}
					}
					for (r in 0 until 6) {
						var lp = 0.0
						for (col in 0 until 6) lp += matBias[r][col] * uPr[col]
						rhsDeb[r] = rhsE[r] + lp
					}
					val sol = IkMath.solveLinearSystem(matDeb, rhsDeb, uPr)
					System.arraycopy(sol, 0, uCur, 0, 6)
					when (e) {
						0 -> {
							uCur[1] = uCur[1].coerceIn(-0.02, lHp)
							uCur[4] = min(uCur[4], 0.02)
						}

						1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
							uCur[1] = max(uCur[1], -0.02)
							uCur[4] = min(uCur[4], -OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lCh)
						}

						2, 3 -> {
							uCur[4] = max(uCur[4], OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lTh)
						}

						4, 5 -> {
							uCur[1] = min(uCur[1], -OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lTh)
							uCur[4] = max(uCur[4], OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lSn)
						}

						6, 7 -> {
							uCur[4] = max(uCur[4], OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lUa)
						}
					}
					clampVec3Ref(uCur, 0, OnlineTrackerPositionEstimator.MAX_LEVER_M)
					clampVec3Ref(uCur, 3, OnlineTrackerPositionEstimator.MAX_LEVER_M)
				}
				for (r in 0 until 6) for (col in 0 until 6) matDiff[r][col] = gRaw[r * 6 + col] - bias6[r * 6 + col]
				val decFinal = EigenDecomposition(Array2DRowRealMatrix(matDiff, false))
				val eigsFinal = decFinal.realEigenvalues
				val vFinal = decFinal.v
				var minEig = Double.POSITIVE_INFINITY
				for (k in 0 until 6) {
					var rawD = 0.0
					for (r in 0 until 6) {
						val vr = vFinal.getEntry(r, k)
						var gvc = 0.0
						for (col in 0 until 6) gvc += gRaw[r * 6 + col] * vFinal.getEntry(col, k)
						rawD += vr * gvc
					}
					val chk = eigsFinal[k].coerceIn(0.0, max(0.0, rawD))
					if (chk < minEig) minEig = chk
				}
				if (!minEig.isFinite() || minEig < 2.0 || uCur.any { !it.isFinite() }) {
					System.arraycopy(nom, 0, uCur, 0, 6)
				}
				val maxP = if (e == 6 || e == 7) 0.28 else 0.15
				val maxC = if (e == 1) 0.23 else 0.15
				val maxRadP = maxRadialRef(e, false)
				val maxRadC = maxRadialRef(e, true)
				clampRadialAndNormRef(uCur, 0, maxRadP, 0.445)
				clampRadialAndNormRef(uCur, 3, maxRadC, 0.445)
				clampEndpointDeviationRef(uCur, 0, nom, maxP)
				clampEndpointDeviationRef(uCur, 3, nom, maxC)
				clampRadialAndNormRef(uCur, 0, maxRadP, 0.445)
				clampRadialAndNormRef(uCur, 3, maxRadC, 0.445)
				if (!isValidSingleEdgeGeometryRef(e, uCur[0], uCur[1], uCur[2], uCur[3], uCur[4], uCur[5])) {
					System.arraycopy(nom, 0, uCur, 0, 6)
				}
				out[ed.name] = uCur.copyOf()
			}
			return out
		}
	}
}

object BatchHeapLimit128MChildRunner {
	private const val BALLAST_BYTES = 45 * 1024 * 1024
	private const val FS_HZ = 162.0
	private const val DT_S = 1.0 / FS_HZ
	private val DT_NS = (1_000_000_000.0 / FS_HZ).roundToLong()

	private const val TRUE_HEAD = 0.14
	private const val TRUE_NECK = 0.09
	private const val TRUE_UCH = 0.21
	private const val TRUE_CH = 0.21
	private const val TRUE_WA = 0.20
	private const val TRUE_HIP = 0.04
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
		private val hAnk = (0.025 * (TRUE_EYE_CM / 100.0)).coerceIn(0.032, 0.048)
		private val lShRot = TRUE_SN - hAnk

		private val rHTmp = DoubleArray(9)
		private val rSlTmp = DoubleArray(7 * 9)
		private val out4Tmp = DoubleArray(4)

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
			var walkX = 0.0
			var walkZ = 0.0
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
			var thRollL = 0.0
			var thRollR = 0.0
			var luaYaw = 0.0
			var luaPitch = 0.0
			var luaRoll = -6.0
			var elbL = 15.0
			var ruaYaw = 0.0
			var ruaPitch = 0.0
			var ruaRoll = 6.0
			var elbR = 15.0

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
					// Turning figure-8 walk + active upper-body / arm excitation (for Mermaid + L/R Auto-ID + zpSVF4)
					val wT = t - 46.0
					bodyYaw = 110.0 * sin(0.85 * wT) + 45.0 * sin(1.65 * wT + 0.3)
					walkX = 0.35 * sin(1.6 * wT)
					walkZ = 0.30 * cos(1.3 * wT) - 0.30
					val stepPh = 4.2 * wT
					val bendW = max(0.0, sin(1.4 * wT - 0.2))
					chP = -24.0 * bendW - 6.0 * (0.5 - 0.5 * cos(stepPh))
					waP = -16.0 * bendW
					hiP = -10.0 * bendW + 4.0 * sin(stepPh)
					chR = 6.0 * sin(2.0 * wT)
					waR = 4.0 * sin(2.0 * wT)
					hiR = -3.0 * sin(2.0 * wT)
					thLP = 34.0 * bendW + 28.0 * max(-0.3, sin(stepPh))
					thRP = 34.0 * bendW + 28.0 * max(-0.3, -sin(stepPh))
					thRollL = -5.0
					thRollR = 5.0
					shLP = -22.0 * bendW - 32.0 * max(0.0, sin(stepPh + 0.5))
					shRP = -22.0 * bendW - 32.0 * max(0.0, -sin(stepPh + 0.5))
					ftLP = 20.0 * sin(stepPh - 0.5)
					ftRP = -20.0 * sin(stepPh - 0.5)
					hYawRel = 22.0 * sin(2.1 * wT)
					hPitch = 12.0 * sin(2.6 * wT)
					luaPitch = 42.0 * sin(2.1 * wT)
					luaRoll = -42.0 * (0.5 + 0.5 * sin(1.5 * wT))
					luaYaw = 18.0 * sin(1.8 * wT)
					elbL = 75.0 * (0.5 - 0.5 * cos(2.4 * wT))
					ruaPitch = 42.0 * cos(2.0 * wT)
					ruaRoll = 42.0 * (0.5 + 0.5 * cos(1.4 * wT))
					ruaYaw = -18.0 * cos(1.7 * wT)
					elbR = 75.0 * (0.5 - 0.5 * sin(2.3 * wT))
				}
			}

			val qHip = eulerDegYzx(bodyYaw, hiP, hiR)
			val qWa = eulerDegYzx(bodyYaw, waP, waR)
			val qCh = eulerDegYzx(bodyYaw, chP, chR)
			val qHd = eulerDegYzx(bodyYaw + hYawRel, hPitch + 0.35 * chP, 0.0)
			val qThL = eulerDegYzx(bodyYaw, thLP, thRollL)
			val qThR = eulerDegYzx(bodyYaw, thRP, thRollR)
			val qShL = eulerDegYzx(bodyYaw, shLP, thRollL * 0.5)
			val qShR = eulerDegYzx(bodyYaw, shRP, thRollR * 0.5)
			val qUaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch, luaRoll)
			val qUaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch, ruaRoll)
			val qLaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch + elbL, luaRoll)
			val qLaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch + elbR, ruaRoll)

			IkMath.quatToMat3(qHd, rHTmp, 0)
			IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
			IkMath.quatToMat3(qWa, rSlTmp, 1 * 9)
			IkMath.quatToMat3(qCh, rSlTmp, 2 * 9)
			IkMath.quatToMat3(qThL, rSlTmp, 3 * 9)
			IkMath.quatToMat3(qThR, rSlTmp, 4 * 9)
			IkMath.quatToMat3(qShL, rSlTmp, 5 * 9)
			IkMath.quatToMat3(qShR, rSlTmp, 6 * 9)
			AnalyticalSmoothSpine.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
			val qNkEff = (qHd * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
			val qChEff = (qCh * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
			val qWaEff = (qWa * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

			val yawRad = Math.toRadians(bodyYaw)
			val pAnkL = Vector3(
				(walkX - 0.5 * TRUE_WHIP * cos(yawRad)).toFloat(),
				hAnk.toFloat(),
				(walkZ + 0.5 * TRUE_WHIP * sin(yawRad)).toFloat(),
			)
			val sShL = rotV(qShL, 0.0, lShRot, 0.0)
			val sThL = rotV(qThL, 0.0, TRUE_TH, 0.0)
			val pKnL = pAnkL + sShL
			val pHpL = pKnL + sThL
			val pHpMid = pHpL + rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
			val pHpR = pHpMid + rotV(qHip, 0.5 * TRUE_WHIP, 0.0, 0.0)
			val pKnR = pHpR - rotV(qThR, 0.0, TRUE_TH, 0.0)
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
			val qFtL = if (includeFeet) eulerDegYzx(bodyYaw, ftLP, 0.0) else Quaternion.IDENTITY
			val qFtR = if (includeFeet) eulerDegYzx(bodyYaw, ftRP, 0.0) else Quaternion.IDENTITY
			if (includeFeet) {
				val pAnkR = pKnR - rotV(qShR, 0.0, lShRot, 0.0)
				writeImuPos(9, pAnkL, qFtL, 0.0, -0.02, -0.08)
				writeImuPos(10, pAnkR, qFtR, 0.0, -0.02, -0.08)
			}

			if (writeOutputs) {
				pHead = pNk + rotV(qNkEff, 0.0, TRUE_NECK, 0.0) + rotV(qHd, 0.0, 0.0, -TRUE_HEAD)
				qHead = qHd
				pHandL = pShL + rotV(qUaL, 0.0, -TRUE_UA, 0.0) + rotV(qLaL, 0.0, -TRUE_LA, 0.0)
				qHandL = qLaL
				pHandR = pShR + rotV(qUaR, 0.0, -TRUE_UA, 0.0) + rotV(qLaR, 0.0, -TRUE_LA, 0.0)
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
				aLocal[k] = qRaw[k].inv().sandwich(aStartup)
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
			val expectedStopFrames = if (capSnap.frameCount > 16_000) (capSnap.frameCount + 1) / 2 else capSnap.frameCount
			require(stopView.frameCount == expectedStopFrames) {
				"Expected $expectedStopFrames post-solve frames, got ${stopView.frameCount}"
			}
			if (nFrames > maxBufferedFrames) {
				require(stopView.frameCount in (maxBufferedFrames / 2)..maxBufferedFrames) {
					"Compacted stopView.frameCount=${stopView.frameCount} outside ${maxBufferedFrames / 2}..$maxBufferedFrames"
				}
			}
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
			require(setup.isIdle) { "FirstTimeSetup must return to IDLE after apply" }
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
			require(setup.isIdle) { "FirstTimeSetup assigned must return to IDLE after apply" }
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
			val loaded = est.loadWarmStartDoubleArrays(ws)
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
		val n120 = 20_000 // ~123.5 s @ 162 Hz
		val dt200S = 0.005
		val dt200Ns = 5_000_000L
		val n300s200Hz = 60_000 // 300 s @ 200 Hz -> compacts cleanly to <= 24,000 buffered frames
		val nPreCompact = IkCaptureBuffer.DEFAULT_MAX_FRAMES - 1 // 23,999 frames = worst-case pre-compaction ceiling
		when (stageName) {
			"90s_FirstTimeSetup_Assigned" ->
				measureStageHeap(stageName, 25.0) { runFirstTimeSetupAssignedStage(n90) }

			"120s_FirstTimeSetup_Unassigned" ->
				measureStageHeap(stageName, 28.0) { runFirstTimeSetupUnassignedStage(n120) }

			"120s_ContinuousMounting" ->
				measureStageHeap(stageName, 28.0) { runAutoMountStage(n120) }

			"120s_PhysicsProportions" ->
				measureStageHeap(stageName, 28.0) { runProportionsStage(n120) }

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
			// 300 s @ 200 Hz (60,000 ticks compacted to <= 24,000 buffered frames) with non-zero 3D accel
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
						dtS = dt200S,
						dtNs = dt200Ns,
						maxBufferedFrames = IkCaptureBuffer.DEFAULT_MAX_FRAMES,
					)
				}

			"23999_PhysicsProportions" ->
				measureStageHeap(stageName, 28.0) {
					runProportionsStage(
						nFrames = nPreCompact,
						dtS = dt200S,
						dtNs = dt200Ns,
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

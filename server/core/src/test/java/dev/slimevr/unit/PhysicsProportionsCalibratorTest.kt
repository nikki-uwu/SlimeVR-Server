package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class PhysicsProportionsCalibratorTest {

	companion object {
		private val SESSIONS_DIR = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate")
		private const val HEADER_BYTES = 32L
		private const val REC_BYTES = 776
		private const val RAD_TO_DEG = 180.0 / PI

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

		private val NIKKI_CAL = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.1041f,
		)

		private fun scaleOffsets(base: Map<SkeletonConfigOffsets, Float>, targetEyeM: Double): Map<SkeletonConfigOffsets, Float> {
			val s = (targetEyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M).toFloat()
			val out = LinkedHashMap<SkeletonConfigOffsets, Float>(base.size)
			for ((k, v) in base) {
				out[k] = when (k) {
					SkeletonConfigOffsets.HEAD,
					SkeletonConfigOffsets.HIPS_WIDTH,
					SkeletonConfigOffsets.SHOULDERS_DISTANCE,
					-> v

					else -> v * s
				}
			}
			return out
		}

		private class CaptureSlice25Hz(
			val t: DoubleArray,
			val rc: IntArray,
			val phX: DoubleArray,
			val phY: DoubleArray,
			val phZ: DoubleArray,
			val qH: Array<Quaternion>,
			val hasL: BooleanArray,
			val plh: Array<DoubleArray>,
			val qlh: Array<Quaternion>,
			val hasR: BooleanArray,
			val prh: Array<DoubleArray>,
			val qrh: Array<Quaternion>,
			val connMask: IntArray,
			val freshMask: IntArray,
			val qRaw: Array<FloatArray>,
			val aRaw: Array<FloatArray>,
		)

		private fun loadSlice25Hz(file: File, tStartS: Double, tEndS: Double): CaptureSlice25Hz {
			RandomAccessFile(file, "r").use { raf ->
				val nTotal = ((raf.length() - HEADER_BYTES) / REC_BYTES).toInt()
				val tsBuf = ByteArray(8)
				val tsBb = ByteBuffer.wrap(tsBuf).order(ByteOrder.LITTLE_ENDIAN)
				fun readTs(idx: Int): Long {
					raf.seek(HEADER_BYTES + idx.toLong() * REC_BYTES)
					raf.readFully(tsBuf)
					return tsBb.getLong(0)
				}
				val t0Ns = readTs(0)
				fun lb(targetNs: Long): Int {
					var lo = 0
					var hi = nTotal
					while (lo < hi) {
						val mid = (lo + hi) ushr 1
						if (readTs(mid) < targetNs) lo = mid + 1 else hi = mid
					}
					return lo
				}
				val i0 = lb(t0Ns + (tStartS * 1e9).toLong()).coerceIn(0, nTotal - 1)
				val i1 = lb(t0Ns + (tEndS * 1e9).toLong()).coerceIn(i0 + 1, nTotal)

				val tList = ArrayList<Double>()
				val rcList = ArrayList<Int>()
				val phx = ArrayList<Double>()
				val phy = ArrayList<Double>()
				val phz = ArrayList<Double>()
				val qhList = ArrayList<Quaternion>()
				val hasLList = ArrayList<Boolean>()
				val plhList = ArrayList<DoubleArray>()
				val qlhList = ArrayList<Quaternion>()
				val hasRList = ArrayList<Boolean>()
				val prhList = ArrayList<DoubleArray>()
				val qrhList = ArrayList<Quaternion>()
				val connList = ArrayList<Int>()
				val freshList = ArrayList<Int>()
				val qRawList = ArrayList<FloatArray>()
				val aRawList = ArrayList<FloatArray>()

				val recBuf = ByteArray(REC_BYTES)
				val bb = ByteBuffer.wrap(recBuf).order(ByteOrder.LITTLE_ENDIAN)
				var nextTarget = -1e9
				for (idx in i0 until i1) {
					raf.seek(HEADER_BYTES + idx.toLong() * REC_BYTES)
					raf.readFully(recBuf)
					val tsSec = (bb.getLong(0) - t0Ns) * 1e-9
					if (tsSec < nextTarget) continue
					nextTarget = tsSec + 0.040 - 1e-6

					val flags = bb.getInt(16)
					tList.add(tsSec - tStartS)
					rcList.add(bb.getInt(20))
					phx.add(bb.getFloat(24).toDouble())
					phy.add(bb.getFloat(28).toDouble())
					phz.add(bb.getFloat(32).toDouble())
					qhList.add(Quaternion(bb.getFloat(48), bb.getFloat(36), bb.getFloat(40), bb.getFloat(44)).unit())

					val lConn = (flags and (1 shl 13)) != 0
					hasLList.add(lConn)
					plhList.add(doubleArrayOf(bb.getFloat(56).toDouble(), bb.getFloat(60).toDouble(), bb.getFloat(64).toDouble()))
					qlhList.add(Quaternion(bb.getFloat(80), bb.getFloat(68), bb.getFloat(72), bb.getFloat(76)).unit())

					val rConn = (flags and (1 shl 14)) != 0
					hasRList.add(rConn)
					prhList.add(doubleArrayOf(bb.getFloat(88).toDouble(), bb.getFloat(92).toDouble(), bb.getFloat(96).toDouble()))
					qrhList.add(Quaternion(bb.getFloat(112), bb.getFloat(100), bb.getFloat(104), bb.getFloat(108)).unit())

					var cMask = 0
					var fMask = 0
					val qr = FloatArray(36)
					val ar = FloatArray(27)
					for (j in 0 until 9) {
						val o = 120 + j * 48
						val imuConn = (flags and (1 shl (15 + j))) != 0
						if (imuConn) cMask = cMask or (1 shl j)
						val ageMs = bb.getFloat(o + 44)
						if (imuConn && ageMs > -0.5f && ageMs <= 100f) {
							fMask = fMask or (1 shl j)
						}
						qr[j * 4 + 0] = bb.getFloat(o + 0)
						qr[j * 4 + 1] = bb.getFloat(o + 4)
						qr[j * 4 + 2] = bb.getFloat(o + 8)
						qr[j * 4 + 3] = bb.getFloat(o + 12)
						ar[j * 3 + 0] = bb.getFloat(o + 32)
						ar[j * 3 + 1] = bb.getFloat(o + 36)
						ar[j * 3 + 2] = bb.getFloat(o + 40)
					}
					connList.add(cMask)
					freshList.add(fMask)
					qRawList.add(qr)
					aRawList.add(ar)
				}
				return CaptureSlice25Hz(
					t = tList.toDoubleArray(),
					rc = rcList.toIntArray(),
					phX = phx.toDoubleArray(),
					phY = phy.toDoubleArray(),
					phZ = phz.toDoubleArray(),
					qH = qhList.toTypedArray(),
					hasL = hasLList.toBooleanArray(),
					plh = plhList.toTypedArray(),
					qlh = qlhList.toTypedArray(),
					hasR = hasRList.toBooleanArray(),
					prh = prhList.toTypedArray(),
					qrh = qrhList.toTypedArray(),
					connMask = connList.toIntArray(),
					freshMask = freshList.toIntArray(),
					qRaw = qRawList.toTypedArray(),
					aRaw = aRawList.toTypedArray(),
				)
			}
		}

		private fun loadSliceFullRate(
			file: File,
			tStartS: Double,
			tEndS: Double,
			stride: Int = 1,
		): CaptureSlice25Hz {
			RandomAccessFile(file, "r").use { raf ->
				val nTotal = ((raf.length() - HEADER_BYTES) / REC_BYTES).toInt()
				val tsBuf = ByteArray(8)
				val tsBb = ByteBuffer.wrap(tsBuf).order(ByteOrder.LITTLE_ENDIAN)
				fun readTs(idx: Int): Long {
					raf.seek(HEADER_BYTES + idx.toLong() * REC_BYTES)
					raf.readFully(tsBuf)
					return tsBb.getLong(0)
				}
				val t0Ns = readTs(0)
				fun lb(targetNs: Long): Int {
					var lo = 0
					var hi = nTotal
					while (lo < hi) {
						val mid = (lo + hi) ushr 1
						if (readTs(mid) < targetNs) lo = mid + 1 else hi = mid
					}
					return lo
				}
				val i0 = lb(t0Ns + (tStartS * 1e9).toLong()).coerceIn(0, nTotal - 1)
				val i1 = lb(t0Ns + (tEndS * 1e9).toLong()).coerceIn(i0 + 1, nTotal)
				val cap = ((i1 - i0) / max(1, stride)) + 4

				val tList = ArrayList<Double>(cap)
				val rcList = ArrayList<Int>(cap)
				val phx = ArrayList<Double>(cap)
				val phy = ArrayList<Double>(cap)
				val phz = ArrayList<Double>(cap)
				val qhList = ArrayList<Quaternion>(cap)
				val hasLList = ArrayList<Boolean>(cap)
				val plhList = ArrayList<DoubleArray>(cap)
				val qlhList = ArrayList<Quaternion>(cap)
				val hasRList = ArrayList<Boolean>(cap)
				val prhList = ArrayList<DoubleArray>(cap)
				val qrhList = ArrayList<Quaternion>(cap)
				val connList = ArrayList<Int>(cap)
				val freshList = ArrayList<Int>(cap)
				val qRawList = ArrayList<FloatArray>(cap)
				val aRawList = ArrayList<FloatArray>(cap)

				val recBuf = ByteArray(REC_BYTES)
				val bb = ByteBuffer.wrap(recBuf).order(ByteOrder.LITTLE_ENDIAN)
				var idx = i0
				while (idx < i1) {
					raf.seek(HEADER_BYTES + idx.toLong() * REC_BYTES)
					raf.readFully(recBuf)
					val tsSec = (bb.getLong(0) - t0Ns) * 1e-9
					val flags = bb.getInt(16)
					tList.add(tsSec - tStartS)
					rcList.add(bb.getInt(20))
					phx.add(bb.getFloat(24).toDouble())
					phy.add(bb.getFloat(28).toDouble())
					phz.add(bb.getFloat(32).toDouble())
					qhList.add(Quaternion(bb.getFloat(48), bb.getFloat(36), bb.getFloat(40), bb.getFloat(44)).unit())

					val lConn = (flags and (1 shl 13)) != 0
					hasLList.add(lConn)
					plhList.add(doubleArrayOf(bb.getFloat(56).toDouble(), bb.getFloat(60).toDouble(), bb.getFloat(64).toDouble()))
					qlhList.add(Quaternion(bb.getFloat(80), bb.getFloat(68), bb.getFloat(72), bb.getFloat(76)).unit())

					val rConn = (flags and (1 shl 14)) != 0
					hasRList.add(rConn)
					prhList.add(doubleArrayOf(bb.getFloat(88).toDouble(), bb.getFloat(92).toDouble(), bb.getFloat(96).toDouble()))
					qrhList.add(Quaternion(bb.getFloat(112), bb.getFloat(100), bb.getFloat(104), bb.getFloat(108)).unit())

					var cMask = 0
					var fMask = 0
					val qr = FloatArray(36)
					val ar = FloatArray(27)
					for (j in 0 until 9) {
						val o = 120 + j * 48
						val imuConn = (flags and (1 shl (15 + j))) != 0
						if (imuConn) cMask = cMask or (1 shl j)
						val ageMs = bb.getFloat(o + 44)
						if (imuConn && ageMs > -0.5f && ageMs <= 100f) {
							fMask = fMask or (1 shl j)
						}
						qr[j * 4 + 0] = bb.getFloat(o + 0)
						qr[j * 4 + 1] = bb.getFloat(o + 4)
						qr[j * 4 + 2] = bb.getFloat(o + 8)
						qr[j * 4 + 3] = bb.getFloat(o + 12)
						ar[j * 3 + 0] = bb.getFloat(o + 32)
						ar[j * 3 + 1] = bb.getFloat(o + 36)
						ar[j * 3 + 2] = bb.getFloat(o + 40)
					}
					connList.add(cMask)
					freshList.add(fMask)
					qRawList.add(qr)
					aRawList.add(ar)
					idx += max(1, stride)
				}
				return CaptureSlice25Hz(
					t = tList.toDoubleArray(),
					rc = rcList.toIntArray(),
					phX = phx.toDoubleArray(),
					phY = phy.toDoubleArray(),
					phZ = phz.toDoubleArray(),
					qH = qhList.toTypedArray(),
					hasL = hasLList.toBooleanArray(),
					plh = plhList.toTypedArray(),
					qlh = qlhList.toTypedArray(),
					hasR = hasRList.toBooleanArray(),
					prh = prhList.toTypedArray(),
					qrh = qrhList.toTypedArray(),
					connMask = connList.toIntArray(),
					freshMask = freshList.toIntArray(),
					qRaw = qRawList.toTypedArray(),
					aRaw = aRawList.toTypedArray(),
				)
			}
		}

		private fun feedSliceV2(cal: PhysicsProportionsCalibrator, s: CaptureSlice25Hz, yShiftM: Double = 0.0) {
			cal.startCapture()
			for (i in s.t.indices) {
				cal.addDirectSampleV2(
					tS = s.t[i],
					connectedMask = s.connMask[i],
					phX = s.phX[i],
					phY = s.phY[i] + yShiftM,
					phZ = s.phZ[i],
					qH = s.qH[i],
					qRaw9x4 = s.qRaw[i],
					aRaw9x3 = s.aRaw[i],
					freshMask = s.freshMask[i],
					hasHandL = s.hasL[i],
					handPosL = if (s.hasL[i]) doubleArrayOf(s.plh[i][0], s.plh[i][1] + yShiftM, s.plh[i][2]) else DoubleArray(3),
					qHandL = s.qlh[i],
					handRawNeedResetL = true,
					hasHandR = s.hasR[i],
					handPosR = if (s.hasR[i]) doubleArrayOf(s.prh[i][0], s.prh[i][1] + yShiftM, s.prh[i][2]) else DoubleArray(3),
					qHandR = s.qrh[i],
					handRawNeedResetR = true,
				)
			}
		}

		private fun assertNotRailed(p: PhysicsProportionsCalibrator.CalibrationProposal, label: String) {
			val m = p.proposedMeters
			val sp = ((m[SkeletonConfigOffsets.UPPER_CHEST]!! + m[SkeletonConfigOffsets.CHEST]!! + m[SkeletonConfigOffsets.WAIST]!!) * 100.0)
			val th = m[SkeletonConfigOffsets.UPPER_LEG]!! * 100.0
			val sn = m[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0
			val wh = m[SkeletonConfigOffsets.HIPS_WIDTH]!! * 100.0
			assertTrue(sp in 38.2..73.8, "$label torso spine railed: $sp cm")
			assertTrue(th in 32.2..53.8, "$label upperLeg railed: $th cm")
			assertTrue(sn in 36.2..61.8, "$label lowerLeg railed: $sn cm")
			assertTrue(wh in 18.2..33.8, "$label hipsWidth railed: $wh cm")
		}

		private fun eulerDegYzx(yaw: Double, pitch: Double, roll: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitch).toFloat(),
			Math.toRadians(yaw).toFloat(),
			Math.toRadians(roll).toFloat(),
		).toQuaternion().unit()

		private fun rotateVec(q: Quaternion, x: Double, y: Double, z: Double): DoubleArray {
			val v = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))
			return doubleArrayOf(v.x.toDouble(), v.y.toDouble(), v.z.toDouble())
		}

		private fun generateSyntheticV2Sequence(
			offsets: Map<SkeletonConfigOffsets, Float>,
			mountYawDeg: DoubleArray,
			mountTiltDeg: DoubleArray,
			connectedMask: Int,
			yFloorShiftM: Double,
			includeArmMoves: Boolean = true,
			armStraightOnly: Boolean = false,
			deskControllers: Boolean = false,
			stationaryArms: Boolean = false,
			teleport10Pct: Boolean = false,
		): CaptureSlice25Hz {
			val lHead = offsets[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = offsets[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = offsets[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = offsets[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = offsets[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = offsets[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = offsets[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = offsets[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = offsets[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = offsets[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = offsets[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = offsets[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = offsets[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			val hAnk = (0.025 * eyeH).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk

			// Random un-reset strap rotation Rm = Ry(yaw) * Rx(tilt)
			val rm = Array(9) { k -> eulerDegYzx(mountYawDeg[k], mountTiltDeg[k], -0.4 * mountTiltDeg[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val n = 750 // 30 s @ 25 Hz
			val tArr = DoubleArray(n) { it * 0.04 }
			val rcArr = IntArray(n) { 0 }
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }

			for (i in 0 until n) {
				val t = tArr[i]
				// Phase breakdown:
				// 0.0..2.5s: quiet upright stand
				// 2.5..6.5s: head yaw & pitch turns
				// 6.5..15.0s: deep forward squats + forward leans (multi-planar excitation)
				// 15.0..20.5s: side leans + lateral weight shift
				// 20.5..30.0s: combined arm lifts / circles + elbow flexion
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..6.5) {
					val ph = (t - 2.5) / 4.0
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 20.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 6.5..15.0) {
					val sq = max(0.0, sin(PI * ((t - 6.5) / 4.25))) * (if (t < 10.75) 1.0 else 1.0)
					val s2 = abs(sin(PI * (t - 6.5) / 4.25))
					val ph = s2
					chP = -42.0 * ph
					waP = -34.0 * ph
					hiP = -24.0 * ph
					thP = 55.0 * ph
					shP = -26.0 * ph
					val sideW = if (t < 10.75) 1.0 else -1.0
					chR = 6.0 * sideW * sq
					waR = 5.0 * sideW * sq
				} else if (t in 15.0..20.5) {
					val lr = sin(2.0 * PI * (t - 15.0) / 5.5)
					chR = 26.0 * lr
					waR = 18.0 * lr
					hiR = 10.0 * lr
					chP = -22.0 * abs(lr)
				}

				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, 0.0)
				val qShin = eulerDegYzx(0.0, shP, 0.0)
				val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)

				// Exact FK upward from right foot ankle at (+0.5*wHip, yFloorShiftM + hAnk, 0)
				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaist, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChest, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qHead, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)
				val pNeck = doubleArrayOf(
					0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0],
					yFloorShiftM + hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1],
					s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2],
				)
				phx[i] = pNeck[0] + s5[0] + s6[0]
				phy[i] = pNeck[1] + s5[1] + s6[1]
				phz[i] = pNeck[2] + s5[2] + s6[2]
				qHArr[i] = qHead

				// Arms: 20.5..30.0 s (or stationary / straight-circles if testing rejection!)
				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (includeArmMoves && !stationaryArms && t in 20.5..29.5) {
					val aPh = (t - 20.5) / 9.0
					if (t < 24.5) {
						// Wide shoulder raises & circles
						val u = (t - 20.5) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						if (!armStraightOnly) {
							elbL = 20.0 * sin(PI * u)
							elbR = 20.0 * sin(PI * u)
						}
					} else {
						// Deep 90-130 deg elbow curls at different shoulder elevations!
						val u = (t - 24.5) / 5.0
						luaPitch = 40.0 + 35.0 * sin(2.0 * PI * u)
						luaRoll = -35.0
						ruaPitch = 40.0 + 35.0 * cos(2.0 * PI * u)
						ruaRoll = 35.0
						if (!armStraightOnly) {
							elbL = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * aPh))
							elbR = 115.0 * (0.5 - 0.5 * sin(4.0 * PI * aPh))
						}
					}
				} else if (t in 6.5..15.0 && !stationaryArms && !armStraightOnly && includeArmMoves) {
					// Ski-pose backward arm sweep matching ArmsResetModes.BACK (-X pitch -> -Y tilts +Z back)
					luaPitch = -25.0 * abs(sin(PI * (t - 6.5) / 4.25))
					ruaPitch = -25.0 * abs(sin(PI * (t - 6.5) / 4.25))
				}

				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				val boneQ = arrayOf(qHip, qWaist, qChest, qThigh, qThigh, qShin, qShin, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (boneQ[k] * rm[k]).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				// Controllers carry HalfHorizontal when un-reset: qCtrl = qLa * HalfHorizontal
				// and pCtrl = pWrist - qLa * (0, +0.035, +0.13) = pWrist - qCtrl * (0, +0.035, -0.13)
				fun computeHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray, idx: Int): Quaternion {
					if (deskControllers) {
						posOut[0] = 1.4
						posOut[1] = yFloorShiftM + 0.78
						posOut[2] = 1.2
						return eulerDegYzx(20.0, 0.0, 0.0)
					}
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val pWrist = doubleArrayOf(
						pNeck[0] + shOff[0] + uaVec[0] + laVec[0],
						pNeck[1] + shOff[1] + uaVec[1] + laVec[1],
						pNeck[2] + shOff[2] + uaVec[2] + laVec[2],
					)
					val qCtrl = (qLa * halfHoriz).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					posOut[0] = pWrist[0] - offW[0]
					posOut[1] = pWrist[1] - offW[1]
					posOut[2] = pWrist[2] - offW[2]
					if (teleport10Pct && idx % 10 == 3) {
						posOut[0] += 3.0
						posOut[1] += 2.5
					}
					return qCtrl
				}
				if (hasL[i]) qlh[i] = computeHand(-0.5, qUaL, qLaL, plh[i], i)
				if (hasR[i]) qrh[i] = computeHand(+0.5, qUaR, qLaR, prh[i], i)
			}
			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		private fun buildProportional9TSeq(
			eyeM: Double,
			yFloorM: Double = 0.0,
			hz: Double = 50.0,
			shWidthOverrideM: Double? = null,
			shDistOverrideM: Double? = null,
			uaLenOverrideM: Double? = null,
			laLenOverrideM: Double? = null,
			includeHands: Boolean = true,
		): Pair<CaptureSlice25Hz, Map<SkeletonConfigOffsets, Float>> {
			val scale = (eyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M).toFloat()
			val truth = scaleOffsets(RAW_DEFAULT, eyeM).toMutableMap().apply {
				this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = (shWidthOverrideM ?: (0.35 * scale)).toFloat()
				this[SkeletonConfigOffsets.SHOULDERS_DISTANCE] = (shDistOverrideM ?: (0.08 * scale)).toFloat()
				this[SkeletonConfigOffsets.HIPS_WIDTH] = 0.26f * scale
				if (uaLenOverrideM != null) this[SkeletonConfigOffsets.UPPER_ARM] = uaLenOverrideM.toFloat()
				if (laLenOverrideM != null) this[SkeletonConfigOffsets.LOWER_ARM] = laLenOverrideM.toFloat()
			}
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			val statureM = eyeM / PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			// Independent anatomical ankle height (~5.4..7.2 cm) distinct from the solver's prior coefficient
			val hAnk = (0.0355 * statureM + 0.0015).coerceIn(0.045, 0.076)
			val lShRot = lSn - hAnk
			val yaws = doubleArrayOf(35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
			val tilts = doubleArrayOf(5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], tilts[k], -0.4 * tilts[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val dt = 1.0 / hz
			val durS = 38.0
			val n = (durS / dt).toInt() + 1
			val tArr = DoubleArray(n) { it * dt }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { includeHands }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { includeHands }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { 0x1FF }
			val fMaskArr = IntArray(n) { 0x1FF }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)

			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..8.0) {
					val ph = (t - 2.5) / 5.5
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 22.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				var thR = 0.0
				var shR = 0.0
				if (t in 8.0..15.0) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.0) / 3.5))
					chP = -62.0 * ph
					waP = -46.0 * ph
					hiP = -32.0 * ph
					thP = 12.0 * ph
				} else if (t in 15.0..24.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 15.0) / 4.75))
					chP = -18.0 * ph
					waP = -14.0 * ph
					hiP = -10.0 * ph
					thP = 78.0 * ph
					shP = -48.0 * ph
					val sway = sin(2.0 * PI * (t - 15.0) / 4.75)
					chR = 8.0 * sway
					waR = 6.0 * sway
				} else if (t in 24.5..29.5) {
					val lr = sin(2.0 * PI * (t - 24.5) / 5.0)
					val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 24.5) / 2.5))
					chR = 24.0 * lr
					waR = 18.0 * lr
					hiR = 12.0 * lr
					thR = 7.0 * lr
					shR = 12.0 * lr
					chP = -12.0 * ph3
					thP = 30.0 * ph3
					shP = -18.0 * ph3
				}

				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, thR)
				val qShin = eulerDegYzx(0.0, shP, shR)
				val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 6 * 9)
				AnalyticalSmoothSpine.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pAnkL = doubleArrayOf(-0.5 * xH[0], yFloorM + hAnk, -0.5 * xH[2])
				val pKnL = doubleArrayOf(pAnkL[0] + s0[0], pAnkL[1] + s0[1], pAnkL[2] + s0[2])
				val pHpL = doubleArrayOf(pKnL[0] + s1[0], pKnL[1] + s1[1], pKnL[2] + s1[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
				val pKnR = doubleArrayOf(pHpR[0] - s1[0], pHpR[1] - s1[1], pHpR[2] - s1[2])
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0]
				phy[i] = pNeck[1] + s5[1] + s6[1]
				phz[i] = pNeck[2] + s5[2] + s6[2]
				qHArr[i] = qHead

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 15.0..24.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 15.0) / 4.75))
					luaPitch = -22.0 * ph
					ruaPitch = -22.0 * ph
				} else if (t in 29.5..33.5) {
					val u = (t - 29.5) / 4.0
					luaPitch = 55.0 * sin(PI * u) + 20.0 * sin(2.0 * PI * u)
					luaRoll = -75.0 * sin(PI * u)
					luaYaw = 35.0 * sin(2.0 * PI * u)
					elbL = 25.0 * sin(PI * u)
					ruaPitch = 55.0 * sin(PI * u) - 20.0 * sin(2.0 * PI * u)
					ruaRoll = 75.0 * sin(PI * u)
					ruaYaw = -35.0 * sin(2.0 * PI * u)
					elbR = 25.0 * sin(PI * u)
				} else if (t in 33.5..38.0) {
					val u = (t - 33.5) / 4.5
					luaPitch = 40.0 * sin(PI * u) + 35.0 * sin(2.0 * PI * u)
					luaRoll = -45.0 * sin(PI * u)
					luaYaw = 25.0 * sin(2.0 * PI * u)
					elbL = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * u))
					ruaPitch = 40.0 * sin(PI * u) + 35.0 * cos(2.0 * PI * u) * sin(PI * u)
					ruaRoll = 45.0 * sin(PI * u)
					ruaYaw = -25.0 * sin(2.0 * PI * u)
					elbR = 115.0 * sin(PI * u) * (0.5 - 0.5 * cos(4.0 * PI * u))
				}

				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				val boneQ = arrayOf(qHip, qWaist, qChest, qThigh, qThigh, qShin, qShin, qUaL, qUaR)
				for (k in 0 until 9) {
					val qr = (boneQ[k] * rm[k]).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				// Shoulders parented at neckBone and oriented by effective upperChest rotation (HumanSkeleton.kt:314, 1253)
				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, outPos: DoubleArray): Quaternion {
					val shOff = rotateVec(qChEff, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					outPos[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0]
					outPos[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1]
					outPos[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2]
					return qCtrl
				}
				qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val pShL = rotateVec(qChEff, -0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				val pShR = rotateVec(qChEff, +0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThigh, -0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(4, pHpR, qThigh, +0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(5, pKnL, qShin, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(6, pKnR, qShin, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15 * scale.toDouble(), 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15 * scale.toDouble(), 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			IkMath.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val ao = i * 27
				for (k in 0 until 27) aRawArr[i][k] = aWorld[ao + k].toFloat()
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			) to truth
		}
	}

	@Test
	fun testReal034031ZeroPrereqRc0FullAnatomyArmsAndMounting() {
		val f = File(SESSIONS_DIR, "rec_2026-11-26_034031.slimebin")
		assumeTrue(f.exists(), "Local recording not present: ${f.path}")

		val slice = loadSlice25Hz(f, 18.6, 183.2)
		assertTrue(slice.rc.all { it == 0 }, "034031 is expected to be rc == 0 un-reset!")

		val cal = PhysicsProportionsCalibrator()
		feedSliceV2(cal, slice)
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val res = cal.stopAndSolve(hpm, yFloorM = 0.0)

		val m = res.proposedMeters
		val hsCm = (m[SkeletonConfigOffsets.HEAD] ?: 0f) * 100.0
		val nkCm = (m[SkeletonConfigOffsets.NECK] ?: 0f) * 100.0
		val uchCm = (m[SkeletonConfigOffsets.UPPER_CHEST] ?: 0f) * 100.0
		val chCm = (m[SkeletonConfigOffsets.CHEST] ?: 0f) * 100.0
		val waCm = (m[SkeletonConfigOffsets.WAIST] ?: 0f) * 100.0
		val thCm = (m[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
		val snCm = (m[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
		val whCm = (m[SkeletonConfigOffsets.HIPS_WIDTH] ?: 0f) * 100.0
		val uaCm = (m[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100.0
		val laCm = (m[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100.0

		println(
			"[034031 E2E rc=0] ok=${res.ok} mnt=${res.mountingAppliedCount}/${res.mountingTotalCount} " +
				"hs=${"%.1f".format(hsCm)} nk=${"%.1f".format(nkCm)} uch=${"%.1f".format(uchCm)} " +
				"ch=${"%.1f".format(chCm)} wa=${"%.1f".format(waCm)} wh=${"%.1f".format(whCm)} " +
				"th=${"%.1f".format(thCm)} sn=${"%.1f".format(snCm)} | " +
				"arms(${res.armsSolved}): ua=${"%.1f".format(uaCm)} la=${"%.1f".format(laCm)} rms=${"%.2f".format(res.armSphereRmsCm)}cm | " +
				"eye=${"%.1f".format(res.eyeHeightCm)} full=${"%.1f".format(res.estimatedFullHeightCm)}",
		)

		assertTrue(res.ok, "Expected 034031 rc=0 solve ok, got: ${res.message}")
		assertNotRailed(res, "034031_rc0")
		assertTrue(res.mountingAvailable)
		assertEquals(9, res.mountingAppliedCount)
		assertEquals(9, res.mountingTotalCount)
		assertTrue(hsCm in 10.0..15.0, "headShift=$hsCm")
		assertTrue(nkCm in 6.0..9.5, "neck=$nkCm")
		assertTrue(uchCm in 16.0..21.5, "upperChest=$uchCm")
		assertTrue(chCm in 16.0..21.5, "chest=$chCm")
		assertTrue(waCm in 17.0..23.5, "waist=$waCm")
		assertTrue(whCm in 24.0..28.5, "hipsWidth=$whCm")
		assertTrue(thCm in 39.0..43.5, "upperLeg=$thCm")
		assertTrue(snCm in 48.0..53.5, "lowerLeg=$snCm")
		assertTrue(res.armsSolved, "Expected arms solved cleanly on 034031: ${res.armSummary}")
		assertTrue(uaCm in 28.0..38.0, "upperArm=$uaCm")
		assertTrue(laCm in 27.0..33.0, "lowerArm=$laCm")
		assertTrue(res.armSphereRmsCm <= 2.8, "armRms=${res.armSphereRmsCm}")
		assertFalse(res.floorMismatchDetected, "034031 is ~0m floor")
		assertTrue(res.eyeHeightCm in 160.5..163.5, "034031 standing HMD eyeHeight=${res.eyeHeightCm}")
		assertEquals(res.hmdHeightCm, res.eyeHeightCm, 1.5)

		// Check floor-offset invariance on 034031 with synthetic +0.65m and -0.30m HMD shift
		val calPos65 = PhysicsProportionsCalibrator()
		feedSliceV2(calPos65, slice, yShiftM = +0.65)
		val res65 = calPos65.stopAndSolve(hpm, yFloorM = 0.0)
		val calNeg30 = PhysicsProportionsCalibrator()
		feedSliceV2(calNeg30, slice, yShiftM = -0.30)
		val resNeg30 = calNeg30.stopAndSolve(hpm, yFloorM = 0.0)
		assertTrue(res65.ok && res65.floorMismatchDetected)
		assertTrue(resNeg30.ok && resNeg30.floorMismatchDetected)
		assertEquals(res65.eyeHeightCm, resNeg30.eyeHeightCm, 0.05)
		assertEquals(95.0, res65.estimatedFloorOffsetCm - resNeg30.estimatedFloorOffsetCm, 0.1)
		// Stature-consistent 0.036*stature ankle prior places 034031 floor-invariant DiffOnly eye height (~167.2 cm) ~5-6 cm above relaxed standing HMD (~161.4 cm).
		assertTrue(abs(res65.eyeHeightCm - res.eyeHeightCm) <= 6.5, "res65=${res65.eyeHeightCm} vs res=${res.eyeHeightCm}")
	}

	@Test
	fun testAll13RealCapturesValidConvergeWithZeroRailingsAndBadReject() {
		assumeTrue(SESSIONS_DIR.exists(), "sessions_highrate not present")

		data class Win(val file: String, val label: String, val t0: Double, val t1: Double, val expectOk: Boolean)
		val matrix = listOf(
			Win("rec_2026-11-26_034031.slimebin", "034031_calib", 18.6, 183.2, true),
			Win("rec_2026-11-23_095645.slimebin", "095645_walk", 0.0, 61.7, false),
			Win("rec_2026-11-23_095834.slimebin", "095834_ski", 105.0, 210.0, true),
			Win("rec_2026-11-23_095834.slimebin", "095834_bends", 570.0, 605.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_ski", 10.0, 115.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_bends_missing_thigh", 175.0, 205.0, false),
			Win("rec_2026-11-23_105837.slimebin", "105837_ski", 125.0, 210.0, true),
			Win("rec_2026-11-23_105837.slimebin", "105837_bends", 310.0, 340.0, true),
			Win("rec_2026-11-23_214714.slimebin", "214714_bends", 265.0, 345.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_ski", 595.0, 740.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_rises", 345.0, 420.0, false),
			Win("rec_2026-11-24_032604.slimebin", "032604_walk", 0.0, 240.0, false),
			Win("rec_2026-11-25_020547.slimebin", "020547_squat", 8.7, 67.8, true),
			Win("rec_2026-11-25_025130.slimebin", "025130_mount1", 190.0, 260.0, true),
			Win("rec_2026-11-25_031027.slimebin", "031027_standup_knees", 120.0, 300.0, false),
			Win("rec_2026-11-25_043013.slimebin", "043013_mount", 140.6, 197.5, true),
			Win("rec_2026-11-25_043013.slimebin", "043013_sit", 0.0, 75.0, false),
			Win("rec_2026-11-25_072652.slimebin", "072652_crouch_walk", 1430.0, 1650.0, false),
		)

		val hpmRaw = HumanPoseManager(emptyList(), RAW_DEFAULT)
		for (w in matrix) {
			val file = File(SESSIONS_DIR, w.file)
			assumeTrue(file.exists(), "Missing ${file.path}")
			val slice = loadSlice25Hz(file, w.t0, w.t1)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, slice)
			val res = cal.stopAndSolve(hpmRaw, yFloorM = 0.0)
			println("  [${w.label}] expect=${w.expectOk} -> ok=${res.ok} eye=${"%.1f".format(res.eyeHeightCm)}cm msg=${res.message}")
			if (w.expectOk) {
				assertTrue(res.ok, "${w.label} expected OK from RAW_DEFAULT, failed: ${res.message}")
				assertNotRailed(res, w.label)
				// 214714_bends has sv3[2] = 9.5..9.9 < 11.5 so shinExcited stays false (ankleM = 0.0)
				val minEye = if (w.label == "214714_bends") 147.0 else 150.0
				assertTrue(res.eyeHeightCm in minEye..176.0, "${w.label} eye=${res.eyeHeightCm}")
				if (w.label != "034031_calib") {
					assertTrue(res.floorMismatchDetected, "${w.label} should detect non-zero Guardian floor when yFloor=0")
				}
			} else {
				assertFalse(res.ok, "${w.label} MUST reject cleanly instead of corrupting offsets!")
				assertTrue(res.proposedMeters.isEmpty())
			}
		}
	}

	@Test
	fun testSyntheticMultiHeightTopologyUnresetMountingAndFloorImmunity() {
		// Base yaw/tilt mounting errors across all 9 IMUs (arbitrary +-175 deg!)
		val mountYaws = doubleArrayOf(37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0)
		val mountTilts = doubleArrayOf(6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0)

		data class Case(val eyeM: Double, val mask: Int, val name: String, val yFloor: Double, val expectMounted: Int, val expectArms: Boolean)
		val cases = listOf(
			Case(1.50, 0x7D, "Short_150_6T", +0.65, 6, false), // 6T (no waist=bit1, no arms=bits7,8)
			Case(1.76, 0x7F, "Med_176_7T", -0.30, 7, false), // 7T (with waist, no arms)
			Case(2.00, 0x1FF, "Tall_200_9T", +0.65, 9, true), // 9T + controllers
		)

		for (c in cases) {
			val truth = scaleOffsets(RAW_DEFAULT, c.eyeM).toMutableMap().apply {
				// Personalize arm ratios slightly on 9T to verify genuine fit beyond scaling
				this[SkeletonConfigOffsets.UPPER_ARM] = (0.31 * (c.eyeM / 1.60)).toFloat()
				this[SkeletonConfigOffsets.LOWER_ARM] = (0.28 * (c.eyeM / 1.60)).toFloat()
			}
			val seq = generateSyntheticV2Sequence(
				offsets = truth,
				mountYawDeg = mountYaws,
				mountTiltDeg = mountTilts,
				connectedMask = c.mask,
				yFloorShiftM = c.yFloor,
				includeArmMoves = c.expectArms,
			)
			// Start solver from completely wrong RAW_DEFAULT (1.58m)!
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seq)
			val hpmWrongInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
			val res = cal.stopAndSolve(hpmWrongInit, yFloorM = 0.0)

			assertTrue(res.ok, "${c.name} failed: ${res.message}")
			assertEquals(c.expectMounted, res.mountingAppliedCount, "${c.name} mounting count")
			assertTrue(res.floorMismatchDetected, "${c.name} floor shift ${c.yFloor} must be detected cleanly")
			assertEquals(c.yFloor * 100.0, res.estimatedFloorOffsetCm, 4.5, "${c.name} floor offset")

			val m = res.proposedMeters
			fun errCm(k: SkeletonConfigOffsets) = abs((m[k]!! - truth[k]!!) * 100.0)
			assertTrue(errCm(SkeletonConfigOffsets.HEAD) < 1.5, "${c.name} head err=${errCm(SkeletonConfigOffsets.HEAD)}")
			assertTrue(errCm(SkeletonConfigOffsets.NECK) < 1.2, "${c.name} neck err=${errCm(SkeletonConfigOffsets.NECK)}")
			val trueTorso = (truth[SkeletonConfigOffsets.UPPER_CHEST]!! + truth[SkeletonConfigOffsets.CHEST]!! + truth[SkeletonConfigOffsets.WAIST]!!) * 100.0
			val estTorso = (m[SkeletonConfigOffsets.UPPER_CHEST]!! + m[SkeletonConfigOffsets.CHEST]!! + m[SkeletonConfigOffsets.WAIST]!!) * 100.0
			assertTrue(abs(estTorso - trueTorso) < 2.0, "${c.name} torso est=$estTorso vs $trueTorso")
			assertTrue(errCm(SkeletonConfigOffsets.UPPER_LEG) < 1.8, "${c.name} uLeg err=${errCm(SkeletonConfigOffsets.UPPER_LEG)}")
			assertTrue(errCm(SkeletonConfigOffsets.LOWER_LEG) < 2.2, "${c.name} lLeg err=${errCm(SkeletonConfigOffsets.LOWER_LEG)}")
			assertTrue(abs(res.eyeHeightCm - c.eyeM * 100.0) < 3.5, "${c.name} eye=${res.eyeHeightCm} vs ${c.eyeM * 100}")

			if (c.expectArms) {
				assertTrue(res.armsSolved, "${c.name} arms expected solved: ${res.armSummary}")
				assertTrue(errCm(SkeletonConfigOffsets.UPPER_ARM) < 1.0, "${c.name} UA err=${errCm(SkeletonConfigOffsets.UPPER_ARM)}")
				assertTrue(errCm(SkeletonConfigOffsets.LOWER_ARM) < 1.0, "${c.name} LA err=${errCm(SkeletonConfigOffsets.LOWER_ARM)}")
				assertTrue(res.armSphereRmsCm < 0.8)
			} else {
				assertFalse(res.armsSolved)
				assertFalse(m.containsKey(SkeletonConfigOffsets.UPPER_ARM))
			}

			// Verify identical lengths when same sequence is shifted by -0.30 m vs +0.65 m
			val seqNeg = generateSyntheticV2Sequence(truth, mountYaws, mountTilts, c.mask, -0.30, includeArmMoves = c.expectArms)
			val calNeg = PhysicsProportionsCalibrator()
			feedSliceV2(calNeg, seqNeg)
			val resNeg = calNeg.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
			assertEquals(res.eyeHeightCm, resNeg.eyeHeightCm, 0.05, "${c.name} floor-shift invariance violated!")
		}
	}

	@Test
	fun testArmGuardsRejectDeskStationaryStraightCirclesAndSurviveTeleports() {
		val yaws = doubleArrayOf(25.0, -50.0, 90.0, -110.0, 40.0, -15.0, 75.0, -135.0, 60.0)
		val tilts = DoubleArray(9)
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Set-down desk controllers -> body solves, arms REJECTED cleanly
		val seqDesk = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, deskControllers = true)
		val calDesk = PhysicsProportionsCalibrator()
		feedSliceV2(calDesk, seqDesk)
		val rDesk = calDesk.stopAndSolve(hpm, 0.0)
		assertTrue(rDesk.ok)
		assertFalse(rDesk.armsSolved, "Set-down desk controllers MUST NOT update arms!")
		assertFalse(rDesk.proposedMeters.containsKey(SkeletonConfigOffsets.UPPER_ARM))

		// 2. Stationary arms -> body solves, arms REJECTED cleanly
		val seqStat = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, stationaryArms = true)
		val calStat = PhysicsProportionsCalibrator()
		feedSliceV2(calStat, seqStat)
		val rStat = calStat.stopAndSolve(hpm, 0.0)
		assertTrue(rStat.ok)
		assertFalse(rStat.armsSolved, "Stationary arms MUST NOT update arms!")

		// 3. Straight-elbow arm circles only -> body solves, arms REJECTED (collinear Jacobian)
		val seqStr = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, armStraightOnly = true)
		val calStr = PhysicsProportionsCalibrator()
		feedSliceV2(calStr, seqStr)
		val rStr = calStr.stopAndSolve(hpm, 0.0)
		assertTrue(rStr.ok)
		assertFalse(rStr.armsSolved, "Straight-arm circles without elbow flexion MUST NOT guess UA/LA split!")

		// 4. 10% +3m teleport glitches -> glitch filter strips teleports and recovers < 1 cm!
		val seqTele = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, teleport10Pct = true)
		val calTele = PhysicsProportionsCalibrator()
		feedSliceV2(calTele, seqTele)
		val rTele = calTele.stopAndSolve(hpm, 0.0)
		assertTrue(rTele.ok)
		assertTrue(rTele.armsSolved, "10% isolated controller teleports should be filtered cleanly: ${rTele.armSummary}")
		val uaErr = abs((rTele.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - NIKKI_CAL[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0)
		val laErr = abs((rTele.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - NIKKI_CAL[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0)
		assertTrue(uaErr < 1.0 && laErr < 1.0, "Teleport-filtered arms error too high: UA=$uaErr cm LA=$laErr cm")
	}

	@Test
	fun testJointApplyProportionsAndMountingResetLiveSkeleton(@TempDir tmpDir: Path) {
		val devL = Device(DeviceOrigin.STEAMVR)
		val devR = Device(DeviceOrigin.STEAMVR)
		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "imu_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val tHead = Tracker(
			device = null,
			id = 0,
			name = "hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tLh = Tracker(
			device = devL,
			id = 10,
			name = "steam_ctrl_left",
			trackerPosition = null,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tRh = Tracker(
			device = devR,
			id = 11,
			name = "steam_ctrl_right",
			trackerPosition = null,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val imus = arrayOf(
			makeImu(1, TrackerPosition.HIP),
			makeImu(2, TrackerPosition.WAIST),
			makeImu(3, TrackerPosition.CHEST),
			makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
			makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
			makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
			makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val allTrackers = listOf(tHead, tLh, tRh) + imus.toList()
		val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
		val skel = HumanSkeleton(hpm, allTrackers)
		skel.highRateRecorder.fallbackTrackersOverride = allTrackers
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_cfg.yml"), startBackgroundWorker = false)

		try {
			val seq = generateSyntheticV2Sequence(
				offsets = NIKKI_CAL,
				mountYawDeg = doubleArrayOf(50.0, -90.0, 120.0, -45.0, 80.0, -135.0, 35.0, -70.0, 145.0),
				mountTiltDeg = DoubleArray(9),
				connectedMask = 0x1FF,
				yFloorShiftM = +0.50,
			)
			// Feed live through captureTickFromSkeleton at 25 Hz
			mgr.handleProportionsAction("start")
			val tBaseNs = 1_000_000_000_000L
			for (i in seq.t.indices) {
				val nowNs = tBaseNs + i * 40_000_000L
				tHead.position = Vector3(seq.phX[i].toFloat(), seq.phY[i].toFloat(), seq.phZ[i].toFloat())
				tHead.setRotation(seq.qH[i])
				tLh.position = Vector3(seq.plh[i][0].toFloat(), seq.plh[i][1].toFloat(), seq.plh[i][2].toFloat())
				tLh.setRotation(seq.qlh[i])
				tRh.position = Vector3(seq.prh[i][0].toFloat(), seq.prh[i][1].toFloat(), seq.prh[i][2].toFloat())
				tRh.setRotation(seq.qrh[i])
				for (k in 0 until 9) {
					val o = k * 4
					imus[k].setRotation(
						Quaternion(seq.qRaw[i][o + 3], seq.qRaw[i][o], seq.qRaw[i][o + 1], seq.qRaw[i][o + 2]).unit(),
					)
				}
				mgr.proportions.captureTickFromSkeleton(skel, nowNs)
			}

			val snapSolved = mgr.handleProportionsAction("stop")
			val prop = snapSolved.proportions.proposal
			assertNotNull(prop)
			assertTrue(prop!!.ok)
			assertTrue(prop.mountingAvailable)
			assertEquals(9, prop.mountingAppliedCount)
			assertTrue(prop.armsSolved)

			// Apply WITH mounting = true
			val snapApplied = mgr.handleProportionsAction("apply", applyMounting = true)
			assertEquals("IDLE", snapApplied.proportions.captureState)
			assertEquals("CALIBRATED", snapApplied.proportions.status)

			// Verify both proportions AND mounting reset were applied cleanly
			assertEquals(prop.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG), 1e-4f)
			assertEquals(prop.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!!, hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM), 1e-4f)
			for (imu in imus) {
				assertFalse(imu.needReset, "${imu.name} must have needReset cleared by joint mounting reset")
			}

			// Verify upright frame after joint apply aligns adjusted IMU UP within < 3 deg of world +Y!
			for (k in 0 until 9) {
				val o = k * 4
				imus[k].setRotation(
					Quaternion(seq.qRaw[0][o + 3], seq.qRaw[0][o], seq.qRaw[0][o + 1], seq.qRaw[0][o + 2]).unit(),
				)
				val adj = imus[k].getRotation()
				val upWorld = adj.sandwich(Vector3(0f, 1f, 0f))
				val tiltDeg = acos(upWorld.y.toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				assertTrue(tiltDeg < 3.0, "${imus[k].name} adjusted upright tilt too high: $tiltDeg deg")
			}

			// Verify applyMounting = false leaves mounting untouched!
			for (imu in imus) {
				imu.resetsHandler.clearMounting()
				imu.needReset = true
			}
			feedSliceV2(mgr.proportions, seq)
			mgr.handleProportionsAction("stop")
			mgr.handleProportionsAction("apply", applyMounting = false)
			for (imu in imus) {
				assertTrue(imu.needReset, "${imu.name} must remain untouched when applyMounting=false")
			}
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testFullRate074153And034031RealCapturesSmartStandArmsFloorInvariance() {
		val f07 = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		val f03 = File(SESSIONS_DIR, "rec_2026-11-26_034031.slimebin")
		assumeTrue(f07.exists() && f03.exists(), "Local recordings not present")

		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. 074153 full native rate (~162 Hz): both 0..211.2 (UI hand at start) and 70..211.2 must match cleanly!
		val s07Full = loadSliceFullRate(f07, 0.0, 211.2, stride = 1)
		val s07Trim = loadSliceFullRate(f07, 70.0, 211.2, stride = 1)
		assertTrue(s07Full.t.size > 28_000, "Expected full-rate 162 Hz frame count > 28k, got ${s07Full.t.size}")

		val cal07Full = PhysicsProportionsCalibrator()
		feedSliceV2(cal07Full, s07Full)
		assertEquals(s07Full.t.size, cal07Full.snapshot(hpm).frameCount)
		val res07Full = cal07Full.stopAndSolve(hpm, yFloorM = 0.0)
		assertEquals(0, cal07Full.snapshot(hpm).frameCount, "Buffers must be freed immediately after stopAndSolve")

		val cal07Trim = PhysicsProportionsCalibrator()
		feedSliceV2(cal07Trim, s07Trim)
		val res07Trim = cal07Trim.stopAndSolve(hpm, yFloorM = 0.0)

		println(
			"[074153 162Hz] 0..211 eye=${"%.2f".format(res07Full.eyeHeightCm)} fl=${"%.2f".format(res07Full.estimatedFloorOffsetCm)} " +
				"arms(${res07Full.armsSolved})=${"%.1f".format((res07Full.proposedMeters[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100f)}/" +
				"${"%.1f".format((res07Full.proposedMeters[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100f)} rms=${"%.2f".format(res07Full.armSphereRmsCm)} | " +
				"70..211 eye=${"%.2f".format(res07Trim.eyeHeightCm)} fl=${"%.2f".format(res07Trim.estimatedFloorOffsetCm)} " +
				"arms(${res07Trim.armsSolved})=${"%.1f".format((res07Trim.proposedMeters[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100f)}/" +
				"${"%.1f".format((res07Trim.proposedMeters[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100f)} rms=${"%.2f".format(res07Trim.armSphereRmsCm)}",
		)

		assertTrue(res07Full.ok && res07Trim.ok)
		assertNotRailed(res07Full, "074153_full_162Hz")
		assertNotRailed(res07Trim, "074153_trim_162Hz")
		assertEquals(9, res07Full.mountingAppliedCount)
		assertEquals(9, res07Trim.mountingAppliedCount)
		assertFalse(res07Full.floorMismatchDetected, "074153 0..211 should have zero false floor mismatch")
		assertFalse(res07Trim.floorMismatchDetected, "074153 70..211 should have zero false floor mismatch")
		assertTrue(abs(res07Full.eyeHeightCm - res07Trim.eyeHeightCm) < 1.5, "Split drift too large: ${res07Full.eyeHeightCm} vs ${res07Trim.eyeHeightCm}")
		assertTrue(res07Full.armsSolved && res07Trim.armsSolved, "SmartStand v3.1 must solve arms cleanly on both 0..211 and 70..211")
		assertTrue(res07Full.armSphereRmsCm <= 3.2 && res07Trim.armSphereRmsCm <= 3.2)

		// 2. 034031 full native rate (~162 Hz) + floor shift invariance (+65 cm / -30 cm) + rate invariance vs 25 Hz
		val s03Full = loadSliceFullRate(f03, 18.6, 183.2, stride = 1)
		val s03_25 = loadSlice25Hz(f03, 18.6, 183.2)
		val cal03Full = PhysicsProportionsCalibrator()
		feedSliceV2(cal03Full, s03Full)
		val res03Full = cal03Full.stopAndSolve(hpm, yFloorM = 0.0)
		val cal03_25 = PhysicsProportionsCalibrator()
		feedSliceV2(cal03_25, s03_25)
		val res03_25 = cal03_25.stopAndSolve(hpm, yFloorM = 0.0)

		val cal03Pos = PhysicsProportionsCalibrator()
		feedSliceV2(cal03Pos, s03Full, yShiftM = +0.65)
		val res03Pos = cal03Pos.stopAndSolve(hpm, yFloorM = 0.0)
		val cal03Neg = PhysicsProportionsCalibrator()
		feedSliceV2(cal03Neg, s03Full, yShiftM = -0.30)
		val res03Neg = cal03Neg.stopAndSolve(hpm, yFloorM = 0.0)

		println(
			"[034031 162Hz] eye=${"%.2f".format(res03Full.eyeHeightCm)} (25Hz=${"%.2f".format(res03_25.eyeHeightCm)}) " +
				"arms(${res03Full.armsSolved})=${"%.1f".format(res03Full.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100f)}/" +
				"${"%.1f".format(res03Full.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100f)} rms=${"%.2f".format(res03Full.armSphereRmsCm)}",
		)

		assertTrue(res03Full.ok && res03_25.ok && res03Pos.ok && res03Neg.ok)
		assertNotRailed(res03Full, "034031_162Hz")
		assertEquals(9, res03Full.mountingAppliedCount)
		assertFalse(res03Full.floorMismatchDetected)
		assertTrue(res03Full.armsSolved)
		assertTrue(abs(res03Full.eyeHeightCm - res03_25.eyeHeightCm) < 1.5, "162 Hz vs 25 Hz eyeHeight diverged")
		assertEquals(res03Full.hmdHeightCm, res03Full.eyeHeightCm, 1.5)
		assertTrue(res03Pos.floorMismatchDetected && res03Neg.floorMismatchDetected)
		assertEquals(res03Pos.eyeHeightCm, res03Neg.eyeHeightCm, 0.05)
		assertEquals(95.0, res03Pos.estimatedFloorOffsetCm - res03Neg.estimatedFloorOffsetCm, 0.1)
		// Stature-consistent 0.036*stature ankle prior places 034031 floor-invariant DiffOnly eye height (~167.2 cm) ~5-6 cm above relaxed standing HMD (~161.4 cm).
		assertTrue(abs(res03Pos.eyeHeightCm - res03Full.eyeHeightCm) <= 6.5, "res03Pos=${res03Pos.eyeHeightCm} vs res03Full=${res03Full.eyeHeightCm}")
	}

	@Test
	fun testFullRateAll14CapturesRepeatabilityAndNegativeGuards() {
		assumeTrue(SESSIONS_DIR.exists(), "sessions_highrate not present")

		data class Win(val file: String, val label: String, val t0: Double, val t1: Double, val expectOk: Boolean, val maxFramesLimit: Double = 180.0)
		// Covers all 14 recordings in sessions_highrate!
		val matrix = listOf(
			Win("rec_2026-11-26_034031.slimebin", "034031_calib", 18.6, 183.2, true),
			Win("rec_2026-11-26_074153.slimebin", "074153_0..211", 0.0, 211.2, true),
			Win("rec_2026-11-26_074153.slimebin", "074153_70..211", 70.0, 211.2, true),
			Win("rec_2026-11-23_095645.slimebin", "095645_walk", 0.0, 61.7, false),
			Win("rec_2026-11-23_095834.slimebin", "095834_ski", 105.0, 210.0, true),
			Win("rec_2026-11-23_095834.slimebin", "095834_bends", 570.0, 605.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_ski", 10.0, 115.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_bends_no_th", 175.0, 205.0, false),
			Win("rec_2026-11-23_105837.slimebin", "105837_ski", 125.0, 210.0, true),
			Win("rec_2026-11-23_105837.slimebin", "105837_bends", 310.0, 340.0, true),
			Win("rec_2026-11-23_214714.slimebin", "214714_bends", 265.0, 345.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_ski", 595.0, 740.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_rises", 345.0, 420.0, false),
			Win("rec_2026-11-24_032604.slimebin", "032604_walk", 0.0, 220.0, false),
			Win("rec_2026-11-25_020547.slimebin", "020547_squat", 8.7, 67.8, true),
			Win("rec_2026-11-25_025130.slimebin", "025130_mount1", 190.0, 260.0, true),
			Win("rec_2026-11-25_031027.slimebin", "031027_rc1_sq", 2959.5, 2977.5, true),
			Win("rec_2026-11-25_031027.slimebin", "031027_standup_kn", 120.0, 280.0, false),
			Win("rec_2026-11-25_043013.slimebin", "043013_mount", 140.6, 197.5, true),
			Win("rec_2026-11-25_043013.slimebin", "043013_sit", 0.0, 75.0, false),
			Win("rec_2026-11-25_072652.slimebin", "072652_early_cal", 0.0, 55.0, true),
			Win("rec_2026-11-25_072652.slimebin", "072652_crouch_walk", 1430.0, 1620.0, false),
		)

		val hpmRaw = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val squatEyes = ArrayList<Double>()
		for (w in matrix) {
			val file = File(SESSIONS_DIR, w.file)
			assumeTrue(file.exists(), "Missing ${file.path}")
			val slice = loadSliceFullRate(file, w.t0, w.t1, stride = 1)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, slice)
			val tSolve0 = System.nanoTime()
			val res = cal.stopAndSolve(hpmRaw, yFloorM = 0.0)
			val solveMs = (System.nanoTime() - tSolve0) * 1e-6

			val m = res.proposedMeters
			val sp = ((m[SkeletonConfigOffsets.UPPER_CHEST] ?: 0f) + (m[SkeletonConfigOffsets.CHEST] ?: 0f) + (m[SkeletonConfigOffsets.WAIST] ?: 0f)) * 100.0
			val th = (m[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
			val sn = (m[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
			println(
				"  [162Hz ${w.label}] N=${slice.t.size} tSolve=${"%.1f".format(solveMs)}ms expect=${w.expectOk} -> " +
					"ok=${res.ok} eye=${"%.1f".format(res.eyeHeightCm)} sp/th/sn=${"%.1f".format(sp)}/${"%.1f".format(th)}/${"%.1f".format(sn)} " +
					"arms=${res.armsSolved} msg=${res.message}",
			)
			if (w.expectOk) {
				assertTrue(res.ok, "${w.label} full-rate expected OK, failed: ${res.message}")
				assertNotRailed(res, w.label)
				// 214714_bends has sv3[2] = 9.5..9.9 < 11.5 so shinExcited stays false (ankleM = 0.0)
				val minEye = if (w.label == "214714_bends") 147.0 else 150.0
				assertTrue(res.eyeHeightCm in minEye..179.0, "${w.label} eye=${res.eyeHeightCm}")
				if (!w.label.endsWith("_bends") && !w.label.startsWith("031027") && !w.label.startsWith("072652")) {
					squatEyes.add(res.eyeHeightCm)
				}
			} else {
				assertFalse(res.ok, "${w.label} full-rate MUST reject cleanly!")
				assertTrue(res.proposedMeters.isEmpty())
			}
		}
		val mean = squatEyes.average()
		val sd = sqrt(squatEyes.sumOf { (it - mean) * (it - mean) } / squatEyes.size)
		println("[162Hz Squat Repeatability] N=${squatEyes.size} mean=${"%.2f".format(mean)} cm SD=${"%.2f".format(sd)} cm (COV=${"%.2f".format(100.0 * sd / mean)}%)")
		assertTrue(sd < 5.0, "Full-rate squat eyeHeight SD too large: $sd cm")
	}

	@Test
	fun testFullRate162HzSyntheticMultiHeightBellyPinchAndFootSlip() {
		fun buildSynth162(
			eyeM: Double,
			connectedMask: Int,
			yFloorM: Double,
			injectBellyPinch: Boolean = false,
			injectIntraBoutSlip: Boolean = false,
		): Pair<CaptureSlice25Hz, Map<SkeletonConfigOffsets, Float>> {
			val truth = scaleOffsets(RAW_DEFAULT, eyeM)
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			val hAnk = (0.025 * eyeM).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk
			val yaws = doubleArrayOf(37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0)
			val tilts = doubleArrayOf(5.0, -7.0, 8.0, -6.0, 7.0, -5.0, 6.0, -9.0, 7.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], tilts[k], -0.4 * tilts[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val rng = Random(42L + (eyeM * 100).toLong())
			val durS = 40.0
			val tList = ArrayList<Double>(7000)
			var curT = 0.0
			while (curT <= durS) {
				tList.add(curT)
				curT += (1.0 / 162.0) + (rng.nextDouble() - 0.5) * 0.0012
			}
			val n = tList.size
			val tArr = tList.toDoubleArray()
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)

			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..8.0) {
					val ph = (t - 2.5) / 5.5
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 24.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				if (t in 8.5..22.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.6667))
					chP = -45.0 * ph
					waP = -36.0 * ph
					hiP = -26.0 * ph
					thP = 58.0 * ph
					shP = -26.0 * ph
				} else if (t in 22.5..31.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 22.5) / 4.5))
					chP = -82.0 * ph
					waP = -64.0 * ph
					hiP = -42.0 * ph
					thP = 8.0 * ph
				}

				val qHip = eulerDegYzx(0.0, hiP, 0.0)
				val qWaist = eulerDegYzx(0.0, waP, 0.0)
				val qChest = eulerDegYzx(0.0, chP, 0.0)
				val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, 0.0)

				// Slow un-gated intra-bout foot slip (+24 deg on both thighs+shins smoothly inside [14.5..17.0])
				val slipBump = if (injectIntraBoutSlip && t in 14.5..17.0) {
					val u1 = ((t - 14.5) / 0.8).coerceIn(0.0, 1.0)
					val u2 = ((17.0 - t) / 0.8).coerceIn(0.0, 1.0)
					24.0 * u1 * u2
				} else {
					0.0
				}
				val qThigh = eulerDegYzx(0.0, thP - slipBump, 0.0)
				val qShin = eulerDegYzx(0.0, shP - slipBump, 0.0)

				// Exact AnalyticalSmoothSpine curved FK so truth matches live IK spine curve!
				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 6 * 9)
				AnalyticalSmoothSpine.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pAnkL = doubleArrayOf(-0.5 * wHip, yFloorM + hAnk, 0.0)
				val pKnL = doubleArrayOf(pAnkL[0] + s0[0], pAnkL[1] + s0[1], pAnkL[2] + s0[2])
				val pHpL = doubleArrayOf(pKnL[0] + s1[0], pKnL[1] + s1[1], pKnL[2] + s1[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0]
				phy[i] = pNeck[1] + s5[1] + s6[1]
				phz[i] = pNeck[2] + s5[2] + s6[2]
				qHArr[i] = qHead

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 8.5..22.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.6667))
					luaPitch = -25.0 * ph
					ruaPitch = -25.0 * ph
				} else if (t in 31.5..39.5) {
					val aPh = (t - 31.5) / 8.0
					if (t < 35.5) {
						val u = (t - 31.5) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = 20.0 * sin(PI * u)
						elbR = 20.0 * sin(PI * u)
					} else {
						val u = (t - 35.5) / 4.0
						luaPitch = 45.0 * sin(PI * u) + 30.0 * sin(2.0 * PI * u)
						luaRoll = -35.0 * sin(PI * u)
						ruaPitch = 45.0 * sin(PI * u) + 30.0 * cos(2.0 * PI * u) * sin(PI * u)
						ruaRoll = 35.0 * sin(PI * u)
						elbL = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * aPh))
						elbR = 115.0 * sin(PI * u) * (0.5 - 0.5 * cos(4.0 * PI * u))
					}
				}
				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				// Optional hip belly-pinch shift (+25 deg during [12..19 s])
				val pinchRamp = if (injectBellyPinch) {
					((t - 12.0) / 0.30).coerceIn(0.0, 1.0) * ((19.0 - t) / 0.30).coerceIn(0.0, 1.0)
				} else {
					0.0
				}
				val qHipSensed = (eulerDegYzx(0.0, 25.0 * pinchRamp, 0.0) * qHip).unit()

				val boneQ = arrayOf(qHipSensed, qWaist, qChest, qThigh, qThigh, qShin, qShin, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (boneQ[k] * rm[k]).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, outPos: DoubleArray): Quaternion {
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					outPos[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0]
					outPos[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1]
					outPos[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2]
					return qCtrl
				}
				if (hasL[i]) qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				if (hasR[i]) qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				// Compute physical IMU strap world positions matching OnlineTrackerPositionEstimator / PhysicsProportionsCalibrator priors
				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThigh, -0.02, -0.21, 0.0)
				setImu(4, pHpR, qThigh, +0.02, -0.21, 0.0)
				setImu(5, pKnL, qShin, 0.0, -0.25, 0.0)
				setImu(6, pHpR, qShin, 0.0, -lTh - 0.25, 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			IkMath.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (c in 0 until 27) aRawArr[i][c] = aWorld[ao + c].toFloat()
				if (injectBellyPinch && (t in 12.0..12.35 || t in 18.65..19.0)) {
					aRawArr[i][0 * 3 + 1] += 6.5f
				}
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			) to truth
		}

		val hpmWrongInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Multi-height + topology + floor shifts with full curved+FloorDamper+162Hz accel
		val topoCases = listOf(
			Triple(1.50, 0x7D, 0.0),
			Triple(1.76, 0x7F, -0.30),
			Triple(2.00, 0x1FF, +0.65),
		)
		for ((eyeM, mask, yFloor) in topoCases) {
			val (seq, truth) = buildSynth162(eyeM, mask, yFloor)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seq)
			val res = cal.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
			assertTrue(res.ok, "162Hz Synth eye=$eyeM failed: ${res.message}")
			assertTrue(abs(res.eyeHeightCm - eyeM * 100.0) < 3.5, "162Hz eye=$eyeM -> ${res.eyeHeightCm}")
			assertEquals(yFloor * 100.0, res.estimatedFloorOffsetCm, 4.5)
			if (mask == 0x1FF) {
				assertTrue(res.armsSolved, "162Hz 2.00m arms failed: ${res.armSummary}")
				val uaErr = abs((res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - truth[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0)
				val laErr = abs((res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - truth[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0)
				assertTrue(uaErr < 1.0 && laErr < 1.0, "162Hz arm err ua=$uaErr la=$laErr")
			}
		}

		// 2. 6T (no Waist) Hip Belly-Pinch + 6.5 m/s^2 snap -> zpSVF4 slip guard protects convergence
		val (pinchSeq, _) = buildSynth162(1.76, 0x7D, 0.0, injectBellyPinch = true)
		val calPinch = PhysicsProportionsCalibrator()
		feedSliceV2(calPinch, pinchSeq)
		val resPinch = calPinch.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
		println("[162Hz BellyPinch 6T] ok=${resPinch.ok} eye=${"%.2f".format(resPinch.eyeHeightCm)} (truth=176.0)")
		assertTrue(resPinch.ok, "6T belly-pinch should recover cleanly: ${resPinch.message}")
		assertTrue(abs(resPinch.eyeHeightCm - 176.0) < 5.0, "Belly-pinch eye=${resPinch.eyeHeightCm} vs 176.0")

		// 3. Slow intra-bout foot slip (< 0.25 m/s) -> adaptive Cauchy IRLS limits bias < 3.0 cm
		val (slipSeq, _) = buildSynth162(1.76, 0x7F, 0.0, injectIntraBoutSlip = true)
		val calSlip = PhysicsProportionsCalibrator()
		feedSliceV2(calSlip, slipSeq)
		val resSlip = calSlip.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
		println("[162Hz IntraBoutSlip] ok=${resSlip.ok} eye=${"%.2f".format(resSlip.eyeHeightCm)} (truth=176.0)")
		assertTrue(resSlip.ok, "Intra-bout slip should solve cleanly: ${resSlip.message}")
		assertTrue(abs(resSlip.eyeHeightCm - 176.0) < 3.5, "Intra-bout slip eye=${resSlip.eyeHeightCm} vs 176.0")
	}

	@Test
	fun testIkMathZpFiltFiltExactAndZpSvf4RateInvariance() {
		// Verify 0.000 ms phase lag and rate invariance across 50 Hz, 162 Hz, and jittery variable-dt!
		val freqSignal = 1.1 // Hz
		val fc = 4.2
		val tau = 1.0 / (2.0 * PI * 4.0)
		val rates = doubleArrayOf(50.0, 162.0)
		val peaks = DoubleArray(rates.size)
		for ((ri, fs) in rates.withIndex()) {
			val rng = Random(123L + ri)
			val tList = ArrayList<Double>()
			var t = 0.0
			while (t <= 8.0) {
				tList.add(t)
				t += (1.0 / fs) * (1.0 + (rng.nextDouble() - 0.5) * 0.25)
			}
			val n = tList.size
			val tArr = tList.toDoubleArray()
			val x = DoubleArray(n) { i -> sin(2.0 * PI * freqSignal * tArr[i]) }
			val xFilt = DoubleArray(n)
			IkMath.zpFiltFiltExact(x, n, 1, tArr, tau, 0.7071067811865476, 0.15, xFilt)

			// Check exact zero phase lag via zero-crossing / correlation peak in interior [2.0..6.0 s]
			var dot = 0.0
			var nRef2 = 0.0
			var nF2 = 0.0
			for (i in 0 until n) {
				if (tArr[i] in 2.0..6.0) {
					dot += x[i] * xFilt[i]
					nRef2 += x[i] * x[i]
					nF2 += xFilt[i] * xFilt[i]
				}
			}
			val corr = dot / sqrt(nRef2 * nF2)
			assertTrue(corr > 0.999, "Zero-phase correlation @ $fs Hz was $corr")

			val svfY = DoubleArray(n)
			val svfD2 = DoubleArray(n)
			IkMath.zpSvf4AndAccel(x, n, 1, tArr, fc, 0.15, svfY, svfD2)
			val w2 = (2.0 * PI * freqSignal) * (2.0 * PI * freqSignal)
			var err2 = 0.0
			var cnt = 0
			for (i in 0 until n) {
				if (tArr[i] in 2.0..6.0) {
					val expected = -w2 * svfY[i]
					val d = svfD2[i] - expected
					err2 += d * d
					cnt++
				}
			}
			peaks[ri] = sqrt(err2 / cnt)
			assertTrue(peaks[ri] < 0.8, "zpSvf4 d2 mismatch @ $fs Hz: ${peaks[ri]}")
		}
	}

	@Test
	fun testReal231106Calib1PerBoutPlanarThighSolve9Of9AndNegativeGuards() {
		val f2311 = File(SESSIONS_DIR, "rec_2026-11-26_231106.slimebin")
		assumeTrue(f2311.exists(), "Local recording not present: ${f2311.path}")

		val hpmRaw = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// Bug #4: 231106 Calib #1 (10.459..71.1 s) has Squat #1 cleanly planar (31.9) and Squat #2 twisted > 120 deg,
		// which collapsed pooled thigh planarity to 2.3..2.9 and skipped L/R_UPPER_LEG (7/9). Per-bout planar
		// fallback must solve full 9/9 cleanly without railing while keeping negative guards rejected.
		val sCal1 = loadSliceFullRate(f2311, 10.459, 71.1, stride = 1)
		val cal1 = PhysicsProportionsCalibrator()
		feedSliceV2(cal1, sCal1)
		val res1 = cal1.stopAndSolve(hpmRaw, yFloorM = 0.0)
		println(
			"[231106 Calib #1] ok=${res1.ok} mnt=${res1.mountingAppliedCount}/9 " +
				"eye=${"%.2f".format(res1.eyeHeightCm)} arms=${res1.armsSolved} msg=${res1.message}",
		)
		assertTrue(res1.ok, "231106 Calib #1 must solve cleanly: ${res1.message}")
		assertEquals(9, res1.mountingAppliedCount, "231106 Calib #1 must solve full 9/9 trackers, summary=${res1.mountingSummary}")
		assertNotRailed(res1, "231106_cal1")
		assertTrue(res1.eyeHeightCm in 150.0..179.0, "231106 Calib #1 eye=${res1.eyeHeightCm}")

		val sCal2 = loadSliceFullRate(f2311, 87.767, 167.653, stride = 1)
		val cal2 = PhysicsProportionsCalibrator()
		feedSliceV2(cal2, sCal2)
		val res2 = cal2.stopAndSolve(hpmRaw, yFloorM = 0.0)
		assertTrue(res2.ok, "231106 Calib #2 must solve cleanly: ${res2.message}")
		assertEquals(9, res2.mountingAppliedCount, "231106 Calib #2 must solve full 9/9 trackers")
		assertNotRailed(res2, "231106_cal2")

		// Verify all multi-heading / knee-lift / seated negative guards remain strictly REJECTED
		val negCases = listOf(
			Triple("rec_2026-11-23_095645.slimebin", 0.0, 61.7),
			Triple("rec_2026-11-23_102938.slimebin", 175.0, 205.0),
			Triple("rec_2026-11-23_230708.slimebin", 345.0, 420.0),
			Triple("rec_2026-11-24_032604.slimebin", 0.0, 220.0),
			Triple("rec_2026-11-25_031027.slimebin", 120.0, 280.0),
			Triple("rec_2026-11-25_043013.slimebin", 0.0, 75.0),
			Triple("rec_2026-11-25_072652.slimebin", 1430.0, 1620.0),
		)
		for ((fn, t0, t1) in negCases) {
			val file = File(SESSIONS_DIR, fn)
			if (!file.exists()) continue
			val sl = loadSliceFullRate(file, t0, t1, stride = 1)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, sl)
			val res = cal.stopAndSolve(hpmRaw, yFloorM = 0.0)
			assertFalse(res.ok, "Negative guard $fn [$t0..$t1] MUST stay rejected!")
			assertTrue(res.proposedMeters.isEmpty())
		}
	}

	@Test
	fun testShinExcitedThreshold115GuardsShallowBendWalkAndUnlocksDeepSquat() {
		fun buildShinThresholdSeq(
			offsets: Map<SkeletonConfigOffsets, Float>,
			thPeakDeg: Double,
			shPeakDeg: Double,
			shRollPeakDeg: Double,
		): CaptureSlice25Hz {
			val lHead = offsets[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = offsets[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = offsets[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = offsets[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = offsets[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = offsets[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = offsets[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = offsets[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = offsets[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			val hAnk = (0.025 * eyeH).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk

			val yaws = doubleArrayOf(25.0, -70.0, 55.0, -40.0, 95.0, -110.0, 35.0, 0.0, 0.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], 0.0, 0.0) }
			val n = 750
			val tArr = DoubleArray(n) { it * 0.04 }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n)
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n)
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val mask = 0x7F
			val cMaskArr = IntArray(n) { mask }
			val fMaskArr = IntArray(n) { mask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..6.5) {
					val ph = (t - 2.5) / 4.0
					hYaw = 40.0 * sin(2.0 * PI * ph)
					hPitch = 18.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				var thR = 0.0
				var shR = 0.0
				if (t in 6.5..13.5) {
					// Bout 1: torso-dominant forward bends (straight shins)
					val ph1 = abs(sin(PI * (t - 6.5) / 3.5))
					chP = -55.0 * ph1
					waP = -44.0 * ph1
					hiP = -30.0 * ph1
					thP = 14.0 * ph1
					shP = 0.0
				} else if (t in 13.5..20.5) {
					// Bout 2: knee/thigh flex out of phase with Bout 1
					val ph2 = abs(sin(PI * (t - 13.5) / 3.5))
					chP = -12.0 * ph2
					waP = -10.0 * ph2
					hiP = -8.0 * ph2
					thP = thPeakDeg * ph2
					shP = -shPeakDeg * ph2
				} else if (t in 20.5..27.5) {
					// Bout 3: lateral stance roll + slight knee shift
					val lr = sin(2.0 * PI * (t - 20.5) / 3.5)
					chR = 26.0 * lr
					waR = 20.0 * lr
					hiR = 12.0 * lr
					thR = 0.4 * shRollPeakDeg * lr
					shR = shRollPeakDeg * lr
					chP = -14.0 * abs(lr)
					thP = 28.0 * abs(lr)
					shP = -18.0 * abs(lr)
				}

				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, thR)
				val qShin = eulerDegYzx(0.0, shP, shR)
				val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)

				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaist, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChest, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qHead, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)
				val pNeck = doubleArrayOf(
					0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0],
					hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1],
					s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2],
				)
				phx[i] = pNeck[0] + s5[0] + s6[0]
				phy[i] = pNeck[1] + s5[1] + s6[1]
				phz[i] = pNeck[2] + s5[2] + s6[2]
				qHArr[i] = qHead

				val boneQ = arrayOf(qHip, qWaist, qChest, qThigh, qThigh, qShin, qShin, Quaternion.IDENTITY, Quaternion.IDENTITY)
				for (k in 0 until 7) {
					val qr = (boneQ[k] * rm[k]).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}
			}
			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		// Non-default shin-to-thigh ratio (59 cm vs 43 cm, ratio = 1.372 vs prior 1.18) so unlocking shinExcited is cleanly measurable.
		val tallShinTruth = scaleOffsets(RAW_DEFAULT, 1.76).toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_LEG] = 0.43f
			this[SkeletonConfigOffsets.LOWER_LEG] = 0.59f
		}
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val sv3Regex = Regex("""sv3\[2]=([0-9.]+)""")

		// 1. Shallow bend + stance roll (shMax ~ 24 deg >= 18, sv3[2] ~ 8.5..10.8 < 11.5) -> shinExcited stays LOCKED
		val shallowSeq = buildShinThresholdSeq(tallShinTruth, thPeakDeg = 42.0, shPeakDeg = 24.0, shRollPeakDeg = 14.0)
		val calShallow = PhysicsProportionsCalibrator()
		feedSliceV2(calShallow, shallowSeq)
		val resShallow = calShallow.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resShallow.ok, "Shallow bend+roll failed: ${resShallow.message}")
		val sv3Shallow = sv3Regex.find(resShallow.message)?.groupValues?.get(1)?.toDouble() ?: -1.0
		assertTrue(sv3Shallow in 8.0..11.4, "Expected shallow bend sv3[2] in [8.0, 11.4], got $sv3Shallow (${resShallow.message})")
		val lThSh = resShallow.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!
		val lSnSh = resShallow.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!!
		assertTrue(
			abs(lSnSh - 1.18f * lThSh) < 0.02f,
			"sv3[2]=$sv3Shallow < 11.5 must keep shin anchored near 1.18*L_th, got L_sn=$lSnSh (L_th=$lThSh)",
		)

		// 2. Deep squat (sv3[2] >= 11.5) -> shinExcited UNLOCKS and recovers true 59 cm lower leg cleanly
		val deepSeq = buildShinThresholdSeq(tallShinTruth, thPeakDeg = 75.0, shPeakDeg = 42.0, shRollPeakDeg = 6.0)
		val calDeep = PhysicsProportionsCalibrator()
		feedSliceV2(calDeep, deepSeq)
		val resDeep = calDeep.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resDeep.ok, "Deep squat failed: ${resDeep.message}")
		val sv3Deep = sv3Regex.find(resDeep.message)?.groupValues?.get(1)?.toDouble() ?: -1.0
		assertTrue(sv3Deep >= 11.5, "Expected deep squat sv3[2] >= 11.5, got $sv3Deep (${resDeep.message})")
		val lSnDeepCm = resDeep.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0
		assertTrue(abs(lSnDeepCm - 59.0) < 2.5, "Deep squat sv3[2]=$sv3Deep should unlock shin and recover 59.0 cm, got $lSnDeepCm cm")

		// Also verify Guardian yFloorM subtraction helper before DEFAULT_HEIGHT_M prior division.
		assertEquals(
			1.76 / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M,
			PhysicsProportionsCalibrator.estimateFloorCorrectedHeightScale(1.76 + 0.65, yFloorM = 0.65),
			1e-6,
		)
		assertEquals(
			1.76 / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M,
			PhysicsProportionsCalibrator.estimateFloorCorrectedHeightScale(1.76 - 0.30, yFloorM = -0.30),
			1e-6,
		)
	}

	@Test
	fun testControllerVsOpticalWristArmsAndShallowElbowRejection() {
		fun buildCustomArmSeq(
			armTruth: Map<SkeletonConfigOffsets, Float>,
			opticalZeroOffset: Boolean,
			hasRot: Boolean,
			noisyRot: Boolean,
			maxElbowDeg: Double,
			customOptRot: ((Quaternion, Double) -> Quaternion)? = null,
		): CaptureSlice25Hz {
			val base = generateSyntheticV2Sequence(
				offsets = armTruth,
				mountYawDeg = doubleArrayOf(30.0, -85.0, 110.0, -50.0, 140.0, -100.0, 20.0, -65.0, 125.0),
				mountTiltDeg = DoubleArray(9),
				connectedMask = 0x1FF,
				yFloorShiftM = 0.0,
				includeArmMoves = true,
			)
			val lNeck = armTruth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = armTruth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = armTruth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = armTruth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = armTruth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = armTruth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = armTruth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = armTruth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = armTruth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = armTruth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = armTruth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = armTruth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()
			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			val hAnk = (0.025 * eyeH).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk

			val mountYaws = doubleArrayOf(30.0, -85.0, 110.0, -50.0, 140.0, -100.0, 20.0, -65.0, 125.0)
			val rm = Array(9) { k -> eulerDegYzx(mountYaws[k], 0.0, 0.0) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)
			val rng = Random(777L)
			val n = base.t.size

			for (i in 0 until n) {
				val t = base.t[i]
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 6.5..15.0) {
					val sq = max(0.0, sin(PI * ((t - 6.5) / 4.25)))
					val ph = abs(sin(PI * (t - 6.5) / 4.25))
					chP = -42.0 * ph
					waP = -34.0 * ph
					hiP = -24.0 * ph
					thP = 55.0 * ph
					shP = -26.0 * ph
					val sideW = if (t < 10.75) 1.0 else -1.0
					chR = 6.0 * sideW * sq
					waR = 5.0 * sideW * sq
				} else if (t in 15.0..20.5) {
					val lr = sin(2.0 * PI * (t - 15.0) / 5.5)
					chR = 26.0 * lr
					waR = 18.0 * lr
					hiR = 10.0 * lr
					chP = -22.0 * abs(lr)
				}
				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, 0.0)
				val qShin = eulerDegYzx(0.0, shP, 0.0)
				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaist, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChest, 0.0, lUch + lCh, 0.0)
				val pNeck = doubleArrayOf(
					0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0],
					hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1],
					s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2],
				)

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 20.5..29.5) {
					val aPh = (t - 20.5) / 9.0
					if (t < 24.5) {
						val u = (t - 20.5) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = min(20.0, maxElbowDeg * 0.3) * sin(PI * u)
						elbR = min(20.0, maxElbowDeg * 0.3) * sin(PI * u)
					} else {
						val u = (t - 24.5) / 5.0
						luaPitch = 40.0 + 35.0 * sin(2.0 * PI * u)
						luaRoll = -35.0
						ruaPitch = 40.0 + 35.0 * cos(2.0 * PI * u)
						ruaRoll = 35.0
						elbL = maxElbowDeg * (0.5 - 0.5 * cos(4.0 * PI * aPh))
						elbR = maxElbowDeg * (0.5 - 0.5 * sin(4.0 * PI * aPh))
					}
				} else if (t in 6.5..15.0) {
					luaPitch = -25.0 * abs(sin(PI * (t - 6.5) / 4.25))
					ruaPitch = -25.0 * abs(sin(PI * (t - 6.5) / 4.25))
				}

				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				for ((slot, bq) in listOf(7 to qUaL, 8 to qUaR)) {
					val qr = (bq * rm[slot]).unit()
					base.qRaw[i][slot * 4 + 0] = qr.x
					base.qRaw[i][slot * 4 + 1] = qr.y
					base.qRaw[i][slot * 4 + 2] = qr.z
					base.qRaw[i][slot * 4 + 3] = qr.w
				}

				fun fillSide(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray): Quaternion {
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val wx = pNeck[0] + shOff[0] + uaVec[0] + laVec[0]
					val wy = pNeck[1] + shOff[1] + uaVec[1] + laVec[1]
					val wz = pNeck[2] + shOff[2] + uaVec[2] + laVec[2]
					return if (opticalZeroOffset) {
						posOut[0] = wx
						posOut[1] = wy
						posOut[2] = wz
						when {
							!hasRot -> Quaternion.IDENTITY

							customOptRot != null -> customOptRot(qLa, t)

							noisyRot && (i % 3 == 1) -> eulerDegYzx(
								(rng.nextDouble() - 0.5) * 240.0,
								(rng.nextDouble() - 0.5) * 160.0,
								(rng.nextDouble() - 0.5) * 160.0,
							)

							noisyRot -> eulerDegYzx(25.0 * sin(0.7 * t), 15.0 * cos(0.9 * t), 0.0)

							else -> eulerDegYzx(35.0 * sin(2.0 * PI * 0.4 * t), 20.0 * cos(2.0 * PI * 0.3 * t), 25.0 * sin(t))
						}
					} else {
						val qCtrl = (qLa * halfHoriz).unit()
						val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
						posOut[0] = wx - offW[0]
						posOut[1] = wy - offW[1]
						posOut[2] = wz - offW[2]
						qCtrl
					}
				}
				base.qlh[i] = fillSide(-0.5, qUaL, qLaL, base.plh[i])
				base.qrh[i] = fillSide(+0.5, qUaR, qLaR, base.prh[i])
			}
			return base
		}

		val armTruth = RAW_DEFAULT.toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_ARM] = 0.32f
			this[SkeletonConfigOffsets.LOWER_ARM] = 0.27f
		}
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Controller grip (HAND_Z = 0.13 m, HAND_Y = 0.035 m)
		val seqCtrl = buildCustomArmSeq(armTruth, opticalZeroOffset = false, hasRot = true, noisyRot = false, maxElbowDeg = 115.0)
		val calCtrl = PhysicsProportionsCalibrator()
		feedSliceV2(calCtrl, seqCtrl)
		val resCtrl = calCtrl.stopAndSolve(hpmInit, 0.0)
		assertTrue(resCtrl.ok && resCtrl.armsSolved, "Controller arms failed: ${resCtrl.armSummary}")
		assertEquals(32.0, resCtrl.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.0)
		assertEquals(27.0, resCtrl.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)

		// 2. Optical wrist with !hasRotation (wrist center only, 0.00 m offset) -> no +10 cm bias
		val seqOptNoRot = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = false, noisyRot = false, maxElbowDeg = 115.0)
		val calOptNoRot = PhysicsProportionsCalibrator()
		feedSliceV2(calOptNoRot, seqOptNoRot)
		val resOptNoRot = calOptNoRot.stopAndSolve(hpmInit, 0.0)
		assertTrue(resOptNoRot.ok && resOptNoRot.armsSolved, "Optical !hasRotation arms failed: ${resOptNoRot.armSummary}")
		assertEquals(32.0, resOptNoRot.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.0)
		assertEquals(27.0, resOptNoRot.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)

		// 3. Optical wrist with noisy/discontinuous rotations (>30 deg jumps) -> recovers 32 / 27 cm cleanly
		val seqOptNoisy = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = true, noisyRot = true, maxElbowDeg = 115.0)
		val calOptNoisy = PhysicsProportionsCalibrator()
		feedSliceV2(calOptNoisy, seqOptNoisy)
		val resOptNoisy = calOptNoisy.stopAndSolve(hpmInit, 0.0)
		assertTrue(resOptNoisy.ok && resOptNoisy.armsSolved, "Optical noisy-rot arms failed: ${resOptNoisy.armSummary}")
		assertEquals(32.0, resOptNoisy.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.0)
		assertEquals(27.0, resOptNoisy.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)

		// 4. Optical wrist with smooth world rotation -> optical candidate beats HAND_Z=0.13 cleanly
		val seqOptSmooth = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = true, noisyRot = false, maxElbowDeg = 115.0)
		val calOptSmooth = PhysicsProportionsCalibrator()
		feedSliceV2(calOptSmooth, seqOptSmooth)
		val resOptSmooth = calOptSmooth.stopAndSolve(hpmInit, 0.0)
		assertTrue(resOptSmooth.ok && resOptSmooth.armsSolved, "Optical smooth-rot arms failed: ${resOptSmooth.armSummary}")
		assertEquals(32.0, resOptSmooth.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.5)
		assertEquals(27.0, resOptSmooth.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.5)

		// 4b. OpenXR smooth distal optical wrist (qHand = qLa * eulerDegYzx(0, -90, 0), -Z points distally along forearm)
		val seqOptOpenXr = buildCustomArmSeq(
			armTruth,
			opticalZeroOffset = true,
			hasRot = true,
			noisyRot = false,
			maxElbowDeg = 115.0,
			customOptRot = { qLa, _ -> (qLa * eulerDegYzx(0.0, -90.0, 0.0)).unit() },
		)
		val calOptOpenXr = PhysicsProportionsCalibrator()
		feedSliceV2(calOptOpenXr, seqOptOpenXr)
		val resOptOpenXr = calOptOpenXr.stopAndSolve(hpmInit, 0.0)
		assertTrue(resOptOpenXr.ok && resOptOpenXr.armsSolved, "OpenXR smooth distal wrist arms failed: ${resOptOpenXr.armSummary}")
		assertEquals(32.0, resOptOpenXr.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.5)
		assertEquals(27.0, resOptOpenXr.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.5)

		// 4c. Smooth optical wrist with realistic +-22 deg wrist flexion/pronation around forearm rotation
		val seqOptWristFlex = buildCustomArmSeq(
			armTruth,
			opticalZeroOffset = true,
			hasRot = true,
			noisyRot = false,
			maxElbowDeg = 115.0,
			customOptRot = { qLa, t ->
				(qLa * eulerDegYzx(12.0 * sin(2.0 * PI * 0.6 * t), 22.0 * cos(2.0 * PI * 0.5 * t), 15.0 * sin(2.0 * PI * 0.4 * t))).unit()
			},
		)
		val calOptWristFlex = PhysicsProportionsCalibrator()
		feedSliceV2(calOptWristFlex, seqOptWristFlex)
		val resOptWristFlex = calOptWristFlex.stopAndSolve(hpmInit, 0.0)
		assertTrue(resOptWristFlex.ok && resOptWristFlex.armsSolved, "Smooth optical wrist flexion arms failed: ${resOptWristFlex.armSummary}")
		assertEquals(32.0, resOptWristFlex.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.5)
		assertEquals(27.0, resOptWristFlex.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.5)

		// 4d. Short-forearm optical hand tracking (ua = 33 cm, la = 21 cm, optRatio = 0.636 < 0.72) must not be blocked
		val shortLaTruth = armTruth.toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_ARM] = 0.33f
			this[SkeletonConfigOffsets.LOWER_ARM] = 0.21f
		}
		val seqShortOpt = buildCustomArmSeq(shortLaTruth, opticalZeroOffset = true, hasRot = true, noisyRot = false, maxElbowDeg = 115.0)
		val calShortOpt = PhysicsProportionsCalibrator()
		feedSliceV2(calShortOpt, seqShortOpt)
		val resShortOpt = calShortOpt.stopAndSolve(hpmInit, 0.0)
		assertTrue(resShortOpt.ok && resShortOpt.armsSolved, "Short-forearm optical arms failed: ${resShortOpt.armSummary}")
		assertEquals(33.0, resShortOpt.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.5)
		assertEquals(21.0, resShortOpt.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.5)

		// 5. Shallow < 65 deg elbow bends only -> body solves, arms strictly REJECTED
		val seqShallowArm = buildCustomArmSeq(armTruth, opticalZeroOffset = false, hasRot = true, noisyRot = false, maxElbowDeg = 50.0)
		val calShallowArm = PhysicsProportionsCalibrator()
		feedSliceV2(calShallowArm, seqShallowArm)
		val resShallowArm = calShallowArm.stopAndSolve(hpmInit, 0.0)
		assertTrue(resShallowArm.ok, "Body solve should still succeed on shallow arm capture: ${resShallowArm.message}")
		assertFalse(resShallowArm.armsSolved, "Shallow <65 deg arm poses MUST be rejected: ${resShallowArm.armSummary}")
		assertFalse(resShallowArm.proposedMeters.containsKey(SkeletonConfigOffsets.UPPER_ARM))

		// 6. Live captureTickFromSkeleton accepts position-only optical hand trackers (hasRotation = false)
		val tHead = Tracker(
			device = null,
			id = 0,
			name = "hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
		).apply { status = TrackerStatus.OK }
		val tLhOpt = Tracker(
			device = null,
			id = 10,
			name = "opt_hand_l",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = false,
		).apply { status = TrackerStatus.OK }
		val tRhOpt = Tracker(
			device = null,
			id = 11,
			name = "opt_hand_r",
			trackerPosition = TrackerPosition.RIGHT_HAND,
			hasPosition = true,
			hasRotation = false,
		).apply { status = TrackerStatus.OK }
		val posRoles = arrayOf(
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
		val imus = Array(9) { idx ->
			Tracker(
				device = null,
				id = idx + 1,
				name = "imu_$idx",
				trackerPosition = posRoles[idx],
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
				needReset = true,
			).apply {
				status = TrackerStatus.OK
			}
		}
		val allTk = listOf(tHead, tLhOpt, tRhOpt) + imus.toList()
		val skelOpt = HumanSkeleton(HumanPoseManager(allTk, RAW_DEFAULT), allTk)
		val calLive = PhysicsProportionsCalibrator()
		calLive.startCapture()
		val baseNs = 2_000_000_000_000L
		for (i in seqOptNoRot.t.indices) {
			tHead.position = Vector3(seqOptNoRot.phX[i].toFloat(), seqOptNoRot.phY[i].toFloat(), seqOptNoRot.phZ[i].toFloat())
			tHead.setRotation(seqOptNoRot.qH[i])
			tLhOpt.position = Vector3(seqOptNoRot.plh[i][0].toFloat(), seqOptNoRot.plh[i][1].toFloat(), seqOptNoRot.plh[i][2].toFloat())
			tRhOpt.position = Vector3(seqOptNoRot.prh[i][0].toFloat(), seqOptNoRot.prh[i][1].toFloat(), seqOptNoRot.prh[i][2].toFloat())
			for (k in 0 until 9) {
				val o = k * 4
				imus[k].setRotation(
					Quaternion(seqOptNoRot.qRaw[i][o + 3], seqOptNoRot.qRaw[i][o], seqOptNoRot.qRaw[i][o + 1], seqOptNoRot.qRaw[i][o + 2]).unit(),
				)
			}
			calLive.captureTickFromSkeleton(skelOpt, baseNs + i * 40_000_000L)
		}
		val resLiveOpt = calLive.stopAndSolve(hpmInit, 0.0)
		assertTrue(resLiveOpt.ok && resLiveOpt.armsSolved, "Live !hasRotation optical hand capture failed: ${resLiveOpt.armSummary}")
		assertEquals(32.0, resLiveOpt.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 1.0)
		assertEquals(27.0, resLiveOpt.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)
	}

	@Test
	fun testWarmStartExport8Of8And6Of6GreenAndSwapDetection() {
		fun buildPhysical162(connectedMask: Int, swapThighs: Boolean = false): CaptureSlice25Hz {
			val truth = scaleOffsets(RAW_DEFAULT, 1.76)
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()
			val hAnk = (0.025 * 1.76).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk

			val imuYawDeg = doubleArrayOf(35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
			val imuTiltDeg = doubleArrayOf(5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
			val qWorldYawInv = Array(9) { k -> eulerDegYzx(-imuYawDeg[k], 0.0, 0.0) }
			val qTilt = Array(9) { k -> eulerDegYzx(0.0, imuTiltDeg[k], -0.4 * imuTiltDeg[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val dt = 1.0 / 160.0
			val durS = 38.0
			val n = (durS / dt).toInt() + 1
			val tArr = DoubleArray(n) { it * dt }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)
			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var bodyYaw = 0.0
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.0..7.0) {
					val ph = (t - 2.0) / 5.0
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 20.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thPL = 0.0
				var shPL = 0.0
				var thPR = 0.0
				var shPR = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 7.5..17.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 7.5) / 5.0))
					chP = -44.0 * ph
					waP = -35.0 * ph
					hiP = -24.0 * ph
					thPL = 58.0 * ph
					shPL = -28.0 * ph
					thPR = 58.0 * ph
					shPR = -28.0 * ph
					chR = 10.0 * sin(2.0 * PI * (t - 7.5) / 5.0)
					waR = 7.0 * sin(2.0 * PI * (t - 7.5) / 5.0)
				} else if (t in 17.5..22.5) {
					// Asymmetric single-leg knee dips distinguish L vs R leg chains unambiguously
					val phL = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.5) / 2.5))
					val phR = if (t >= 20.0) 0.5 * (1.0 - cos(2.0 * PI * (t - 20.0) / 2.5)) else 0.0
					if (t < 20.0) {
						thPL = 48.0 * phL
						shPL = -36.0 * phL
					} else {
						thPR = 48.0 * phR
						shPR = -36.0 * phR
					}
					chP = -18.0 * (if (t < 20.0) phL else phR)
				} else if (t in 22.5..28.5) {
					// 0.8 Hz body yaw twists provide strong L/R rotational torque for BlindTrackerAutoId swap check
					val u = t - 22.5
					bodyYaw = 55.0 * sin(2.0 * PI * 0.8 * u)
					chR = 14.0 * sin(2.0 * PI * 0.4 * u)
					hiR = 8.0 * sin(2.0 * PI * 0.4 * u)
					val ph = 0.5 * (1.0 - cos(2.0 * PI * 0.4 * u))
					chP = -24.0 * ph
					waP = -18.0 * ph
					hiP = -10.0 * ph
					thPL = 20.0 * ph
					shPL = -10.0 * ph
					thPR = 20.0 * ph
					shPR = -10.0 * ph
				}

				val qYaw = eulerDegYzx(bodyYaw, 0.0, 0.0)
				val qHip = (qYaw * eulerDegYzx(0.0, hiP, hiR)).unit()
				val qWaist = (qYaw * eulerDegYzx(0.0, waP, waR)).unit()
				val qChest = (qYaw * eulerDegYzx(0.0, chP, chR)).unit()
				val qThighL = (qYaw * eulerDegYzx(0.0, thPL, 0.0)).unit()
				val qThighR = (qYaw * eulerDegYzx(0.0, thPR, 0.0)).unit()
				val qShinL = (qYaw * eulerDegYzx(0.0, shPL, 0.0)).unit()
				val qShinR = (qYaw * eulerDegYzx(0.0, shPR, 0.0)).unit()
				val qHead = (qYaw * eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)).unit()

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				AnalyticalSmoothSpine.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val turnX = if (t in 22.5..28.5) 0.10 * sin(2.0 * PI * 0.8 * (t - 22.5)) else 0.0
				val s0L = rotateVec(qShinL, 0.0, lShRot, 0.0)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s0R = rotateVec(qShinR, 0.0, lShRot, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pAnkL = doubleArrayOf(turnX - 0.5 * xH[0], hAnk, -0.5 * xH[2])
				val pKnL = doubleArrayOf(pAnkL[0] + s0L[0], pAnkL[1] + s0L[1], pAnkL[2] + s0L[2])
				val pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
				val pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0]
				phy[i] = pNeck[1] + s5[1] + s6[1]
				phz[i] = pNeck[2] + s5[2] + s6[2]
				qHArr[i] = qHead

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 29.0..37.5) {
					val aPh = (t - 29.0) / 8.5
					if (t < 33.0) {
						val u = (t - 29.0) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = 20.0 * sin(PI * u)
						elbR = 20.0 * sin(PI * u)
					} else {
						val u = (t - 33.0) / 4.5
						luaPitch = 40.0 + 35.0 * sin(2.0 * PI * u)
						luaRoll = -35.0
						ruaPitch = 40.0 + 35.0 * cos(2.0 * PI * u)
						ruaRoll = 35.0
						elbL = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * aPh))
						elbR = 115.0 * (0.5 - 0.5 * sin(4.0 * PI * aPh))
					}
				} else if (t in 7.5..17.5) {
					luaPitch = -25.0 * sin(PI * (t - 7.5) / 10.0)
					ruaPitch = -25.0 * sin(PI * (t - 7.5) / 10.0)
				}
				val qUaL = (qYaw * eulerDegYzx(luaYaw, luaPitch, luaRoll)).unit()
				val qUaR = (qYaw * eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)).unit()
				val qLaL = (qYaw * eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)).unit()
				val qLaR = (qYaw * eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)).unit()

				val boneQ = arrayOf(qHip, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (qWorldYawInv[k] * boneQ[k] * qTilt[k]).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray): Quaternion {
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					posOut[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0]
					posOut[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1]
					posOut[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2]
					return qCtrl
				}
				if (hasL[i]) qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				if (hasR[i]) qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val pShL = rotateVec(qChest, -0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				val pShR = rotateVec(qChest, +0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThighL, -0.02, -0.21, 0.0)
				setImu(4, pHpR, qThighR, +0.02, -0.21, 0.0)
				setImu(5, pKnL, qShinL, 0.0, -0.25, 0.0)
				setImu(6, pKnR, qShinR, 0.0, -0.25, 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15, 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15, 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			IkMath.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val ao = i * 27
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) continue
					val psi = Math.toRadians(imuYawDeg[k])
					val cw = cos(-psi)
					val sw = sin(-psi)
					val ax = aWorld[ao + k * 3 + 0]
					val ay = aWorld[ao + k * 3 + 1]
					val az = aWorld[ao + k * 3 + 2]
					aRawArr[i][k * 3 + 0] = (cw * ax + sw * az).toFloat()
					aRawArr[i][k * 3 + 1] = ay.toFloat()
					aRawArr[i][k * 3 + 2] = (-sw * ax + cw * az).toFloat()
				}
				if (swapThighs) {
					for (c in 0 until 4) {
						val tmpQ = qRawArr[i][3 * 4 + c]
						qRawArr[i][3 * 4 + c] = qRawArr[i][4 * 4 + c]
						qRawArr[i][4 * 4 + c] = tmpQ
					}
					for (c in 0 until 3) {
						val tmpA = aRawArr[i][3 * 3 + c]
						aRawArr[i][3 * 3 + c] = aRawArr[i][4 * 3 + c]
						aRawArr[i][4 * 3 + c] = tmpA
					}
				}
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. 9T warm-start export -> 8/8 GREEN on load + zero false swaps
		val seq9 = buildPhysical162(0x1FF, swapThighs = false)
		val cal9 = PhysicsProportionsCalibrator()
		feedSliceV2(cal9, seq9)
		val res9 = cal9.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(res9.ok, "9T physical solve failed: ${res9.message}")
		val warmMap9 = res9.solvedStrapWarmStart
		assertNotNull(warmMap9, "solvedStrapWarmStart must be populated for 9T")
		assertEquals(8, warmMap9!!.size, "Expected 8 edges for 9T warm-start")
		assertTrue(res9.swapCandidates.isEmpty(), "Clean 9T should have zero swap candidates, got ${res9.swapCandidates}")

		val est9 = OnlineTrackerPositionEstimator()
		est9.setActiveTopology(waist = true, leftArm = true, rightArm = true)
		est9.setNominalPriors(
			upperChestLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = res9.proposedMeters[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = res9.proposedMeters[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = 0.04,
			upperLegLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = res9.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = res9.proposedMeters[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = 0.35,
		)
		val loaded9 = est9.loadWarmStartDoubleArrays(warmMap9)
		assertEquals(8, loaded9, "All 8/8 edges must pass OnlineTrackerPositionEstimator warm-start guard")
		est9.onMountingOrFullReset()
		assertEquals(8, est9.lastSnapshot.nGreen, "All 8/8 edges must start GREEN after warm-start + mounting reset")
		assertTrue(est9.lastSnapshot.allGreen)

		// 2. 7T warm-start export -> 6/6 GREEN on load
		val seq7 = buildPhysical162(0x7F, swapThighs = false)
		val cal7 = PhysicsProportionsCalibrator()
		feedSliceV2(cal7, seq7)
		val res7 = cal7.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(res7.ok, "7T physical solve failed: ${res7.message}")
		val warmMap7 = res7.solvedStrapWarmStart
		assertNotNull(warmMap7, "solvedStrapWarmStart must be populated for 7T")
		assertEquals(6, warmMap7!!.size, "Expected 6 edges for 7T warm-start")
		val est7 = OnlineTrackerPositionEstimator()
		est7.setActiveTopology(waist = true, leftArm = false, rightArm = false)
		val loaded7 = est7.loadWarmStartDoubleArrays(warmMap7)
		assertEquals(6, loaded7, "All 6/6 edges must pass OnlineTrackerPositionEstimator warm-start guard")
		est7.onMountingOrFullReset()
		assertEquals(6, est7.lastSnapshot.nGreen, "All 6/6 edges must start GREEN after warm-start + mounting reset")
		assertTrue(est7.lastSnapshot.allGreen)

		// 3. Swapped L_TH <-> R_TH -> swapCandidates detects L_TH<->R_TH!
		val seqSwap = buildPhysical162(0x1FF, swapThighs = true)
		val calSwap = PhysicsProportionsCalibrator()
		feedSliceV2(calSwap, seqSwap)
		val resSwap = calSwap.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resSwap.ok, "Swapped L_TH<->R_TH solve failed: ${resSwap.message}")
		val hasLthRthSwap = resSwap.swapCandidates.any {
			(it.roleA == IkDefaults.IMU_L_THIGH && it.roleB == IkDefaults.IMU_R_THIGH) ||
				(it.roleA == IkDefaults.IMU_R_THIGH && it.roleB == IkDefaults.IMU_L_THIGH)
		}
		assertTrue(hasLthRthSwap, "swapCandidates must detect L_TH<->R_TH swap! got=${resSwap.swapCandidates}")
	}

	@Test
	fun testReal044516FloorOffsetEyeHeightMatchesStandingHmd9Of9And8Of8() {
		val f = File(SESSIONS_DIR, "rec_2026-11-29_044516.slimebin")
		assumeTrue(f.exists(), "Local recording not present: ${f.path}")

		val slice = loadSliceFullRate(f, 10.9, 87.8, stride = 1)
		assertTrue(slice.rc.all { it == 0 }, "044516 capture window expected rc == 0")

		val cal = PhysicsProportionsCalibrator()
		feedSliceV2(cal, slice)
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val res = cal.stopAndSolve(hpm, yFloorM = 0.0)

		println(
			"[044516] ok=${res.ok} mnt=${res.mountingAppliedCount}/${res.mountingTotalCount} " +
				"eye=${"%.2f".format(res.eyeHeightCm)}cm full=${"%.2f".format(res.estimatedFullHeightCm)}cm " +
				"floorOff=${"%.2f".format(res.estimatedFloorOffsetCm)}cm mismatch=${res.floorMismatchDetected} msg=${res.message}",
		)

		assertTrue(res.ok, "044516 solve failed: ${res.message}")
		assertNotRailed(res, "044516")
		assertEquals(9, res.mountingAppliedCount)
		assertEquals(9, res.mountingTotalCount)
		assertFalse(res.floorMismatchDetected, "044516 should not detect floor mismatch (offset=${res.estimatedFloorOffsetCm}cm)")
		assertTrue(abs(res.eyeHeightCm - 159.7) <= 1.5, "044516 eyeHeightCm=${res.eyeHeightCm} vs standing phYStand 159.7 cm")
		assertTrue(res.estimatedFullHeightCm in 167.0..173.0, "044516 estimatedFullHeightCm=${res.estimatedFullHeightCm}")

		val warmMap = res.solvedStrapWarmStart
		assertNotNull(warmMap, "044516 solvedStrapWarmStart must be populated")
		assertEquals(8, warmMap!!.size, "Expected 8 edges for 9T warm-start")
		val est = OnlineTrackerPositionEstimator()
		est.setActiveTopology(waist = true, leftArm = true, rightArm = true)
		val m = res.proposedMeters
		fun off(k: SkeletonConfigOffsets): Double = (m[k] ?: hpm.getOffset(k)).toDouble()
		est.setNominalPriors(
			upperChestLen = off(SkeletonConfigOffsets.UPPER_CHEST),
			chestLen = off(SkeletonConfigOffsets.CHEST),
			waistLen = off(SkeletonConfigOffsets.WAIST),
			hipLen = off(SkeletonConfigOffsets.HIP),
			upperLegLen = off(SkeletonConfigOffsets.UPPER_LEG),
			lowerLegLen = off(SkeletonConfigOffsets.LOWER_LEG),
			upperArmLen = off(SkeletonConfigOffsets.UPPER_ARM),
			hipsWidth = off(SkeletonConfigOffsets.HIPS_WIDTH),
			shouldersWidth = off(SkeletonConfigOffsets.SHOULDERS_WIDTH),
		)
		assertEquals(8, est.loadWarmStartDoubleArrays(warmMap), "Expected 8/8 warm-start edges loaded")
		est.onMountingOrFullReset()
		assertEquals(8, est.lastSnapshot.nGreen, "Expected 8/8 GREEN warm-start edges")

		assertTrue(cal.applyLastProposal(hpm))
		val postSnap = cal.snapshot(hpm)
		assertEquals(res.eyeHeightCm, postSnap.eyeHeightCm, 0.05)
		assertEquals(res.estimatedFullHeightCm, postSnap.estimatedFullHeightCm, 0.05)
		assertEquals(res.eyeHeightCm, hpm.userHeightFromConfig * 100.0, 0.1)
	}

	@Test
	fun testContinuousMultiCaptureRealSkeletonProportionsGate() {
		data class CaptureWin(val label: String, val file: String, val t0: Double, val t1: Double)
		val captures = listOf(
			CaptureWin("034031", "rec_2026-11-26_034031.slimebin", 18.6, 183.2),
			CaptureWin("074153", "rec_2026-11-26_074153.slimebin", 0.0, 211.2),
			CaptureWin("231106", "rec_2026-11-26_231106.slimebin", 10.459, 71.1),
			CaptureWin("044516", "rec_2026-11-29_044516.slimebin", 10.9, 87.8),
		)
		for (c in captures) {
			assumeTrue(File(SESSIONS_DIR, c.file).exists(), "Local recording not present: ${c.file}")
		}

		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "gate_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = false,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		data class Row(
			val label: String,
			val neck: Double,
			val upperChest: Double,
			val chest: Double,
			val waist: Double,
			val upperLeg: Double,
			val lowerLeg: Double,
			val hipsWidth: Double,
			val upperArm: Double,
			val lowerArm: Double,
			val eyeHeight: Double,
			val footY: Double,
		)

		val rows = ArrayList<Row>(captures.size)
		for (c in captures) {
			val slice = loadSliceFullRate(File(SESSIONS_DIR, c.file), c.t0, c.t1, stride = 1)
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "gate_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = arrayOf(
				makeImu(1, TrackerPosition.HIP),
				makeImu(2, TrackerPosition.WAIST),
				makeImu(3, TrackerPosition.CHEST),
				makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
				makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
				makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
				makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
				makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
				makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
			)
			val allTrackers = listOf(tHead) + imus.toList()
			val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
			val skel = hpm.skeleton
			try {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, slice)
				val res = cal.stopAndSolve(hpm, yFloorM = 0.0)
				assertTrue(res.ok, "${c.label} failed: ${res.message}")
				assertNotRailed(res, c.label)
				assertFalse(res.floorMismatchDetected, "${c.label} floorMismatchDetected=${res.floorMismatchDetected} off=${res.estimatedFloorOffsetCm}")
				assertTrue(res.armsSolved, "${c.label} arms not solved: ${res.armSummary}")

				val phYStandCm = if (!res.floorMismatchDetected) res.hmdHeightCm else (res.eyeHeightCm + res.estimatedFloorOffsetCm)
				assertTrue(abs(res.eyeHeightCm - phYStandCm) <= 1.5, "${c.label} eye=${res.eyeHeightCm} vs phYStand=$phYStandCm")

				assertTrue(cal.applyLastProposal(skel, applyMounting = false), "${c.label} applyLastProposal failed")
				tHead.position = Vector3(0f, (phYStandCm / 100.0).toFloat(), 0f)
				tHead.setRotation(Quaternion.IDENTITY)
				for (imu in imus) {
					imu.resetsHandler.mountingOrientation = Quaternion.IDENTITY
					imu.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose()

				val userHeightCm = skel.humanPoseManager.userHeightFromConfig * 100.0
				assertTrue(abs(userHeightCm - res.eyeHeightCm) <= 0.1, "${c.label} userHeight=$userHeightCm vs eye=${res.eyeHeightCm}")

				val lFootY = skel.leftFootBone.getPosition().y
				val rFootY = skel.rightFootBone.getPosition().y
				assertTrue(abs(lFootY) <= 0.015f, "${c.label} leftFootY=$lFootY m")
				assertTrue(abs(rFootY) <= 0.015f, "${c.label} rightFootY=$rFootY m")

				val m = res.proposedMeters
				val row = Row(
					label = c.label,
					neck = m[SkeletonConfigOffsets.NECK]!! * 100.0,
					upperChest = m[SkeletonConfigOffsets.UPPER_CHEST]!! * 100.0,
					chest = m[SkeletonConfigOffsets.CHEST]!! * 100.0,
					waist = m[SkeletonConfigOffsets.WAIST]!! * 100.0,
					upperLeg = m[SkeletonConfigOffsets.UPPER_LEG]!! * 100.0,
					lowerLeg = m[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0,
					hipsWidth = m[SkeletonConfigOffsets.HIPS_WIDTH]!! * 100.0,
					upperArm = m[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0,
					lowerArm = m[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0,
					eyeHeight = res.eyeHeightCm,
					footY = 0.5 * (lFootY + rFootY) * 100.0,
				)
				rows.add(row)
				println(
					"[Gate ${row.label}] nk=${"%.2f".format(row.neck)} uch=${"%.2f".format(row.upperChest)} " +
						"ch=${"%.2f".format(row.chest)} wa=${"%.2f".format(row.waist)} ul=${"%.2f".format(row.upperLeg)} " +
						"ll=${"%.2f".format(row.lowerLeg)} wh=${"%.2f".format(row.hipsWidth)} " +
						"ua=${"%.2f".format(row.upperArm)} la=${"%.2f".format(row.lowerArm)} " +
						"eye=${"%.2f".format(row.eyeHeight)} phY=${"%.2f".format(phYStandCm)} footY=${"%.2f".format(row.footY)}cm",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		fun stats(name: String, vals: List<Double>): Triple<Double, Double, Pair<Double, Double>> {
			val mean = vals.average()
			val sd = sqrt(vals.sumOf { (it - mean) * (it - mean) } / vals.size)
			val mn = vals.min()
			val mx = vals.max()
			println(
				"[Gate Stats] $name mean=${"%.2f".format(mean)} sigma=${"%.2f".format(sd)} " +
					"range=${"%.2f".format(mn)}..${"%.2f".format(mx)} cm",
			)
			return Triple(mean, sd, mn to mx)
		}

		stats("neck", rows.map { it.neck })
		stats("upperChest", rows.map { it.upperChest })
		stats("chest", rows.map { it.chest })
		stats("waist", rows.map { it.waist })
		val (_, ulSd, _) = stats("upperLeg", rows.map { it.upperLeg })
		val (_, llSd, _) = stats("lowerLeg", rows.map { it.lowerLeg })
		stats("hipsWidth", rows.map { it.hipsWidth })
		val (_, uaSd, _) = stats("upperArm", rows.map { it.upperArm })
		val (_, laSd, _) = stats("lowerArm", rows.map { it.lowerArm })
		stats("eyeHeight", rows.map { it.eyeHeight })
		stats("footY", rows.map { it.footY })

		assertTrue(llSd <= 2.5, "lowerLeg sigma=$llSd > 2.5 cm")
		for (r in rows) {
			assertTrue(r.lowerLeg >= 47.0, "${r.label} lowerLeg=${r.lowerLeg} < 47.0 cm")
			assertTrue(r.upperArm in 29.5..35.0, "${r.label} upperArm=${r.upperArm} out of 29.5..35.0 cm")
			assertTrue(r.lowerArm in 27.5..32.5, "${r.label} lowerArm=${r.lowerArm} out of 27.5..32.5 cm")
		}
		assertTrue(ulSd <= 2.5, "upperLeg sigma=$ulSd > 2.5 cm")
		assertTrue(uaSd <= 2.0, "upperArm sigma=$uaSd > 2.0 cm")
		assertTrue(laSd <= 1.8, "lowerArm sigma=$laSd > 1.8 cm")
	}

	@Test
	fun testSmoothFloorPerturbationSweepZeroCliffAndSusFloorRoc() {
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val sv3Regex = Regex("""sv3\[2]=([0-9.]+)""")
		val denseShiftsCm = doubleArrayOf(
			-50.0, -15.0, -10.0, -7.0, -5.0, -4.0, -3.0, -2.0, -1.0,
			0.0,
			+1.0, +2.0, +3.0, +4.0, +5.0, +7.0, +10.0, +15.0, +50.0,
		)
		val logShifts = setOf(0.0, 2.0, 4.0, 5.0, 10.0, 50.0)

		// (a) Dense +-50 cm continuous floor-shift sweep across 148 / 176 / 198 cm synthetic 9T captures
		for (statureCm in doubleArrayOf(148.0, 176.0, 198.0)) {
			val trueEyeM = (statureCm / 100.0) * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			val trueEyeCm = trueEyeM * 100.0
			val (synthSeq, _) = buildProportional9TSeq(eyeM = trueEyeM)
			val synthResults = LinkedHashMap<Double, PhysicsProportionsCalibrator.CalibrationProposal>(denseShiftsCm.size)
			for (shiftCm in denseShiftsCm) {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, synthSeq)
				val res = cal.stopAndSolve(hpmInit, yFloorM = -shiftCm / 100.0)
				assertTrue(res.ok, "Synth${statureCm.toInt()} shift=$shiftCm failed: ${res.message}")
				synthResults[shiftCm] = res
				if (abs(shiftCm) in logShifts) {
					println(
						"[FloorSweep Synth${statureCm.toInt()}] shift=${"%+6.1f".format(shiftCm)} eye=${"%.2f".format(res.eyeHeightCm)} " +
							"floorOff=${"%+6.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected}",
					)
				}
			}

			val synth0 = synthResults[0.0]!!
			val synthSv3 = sv3Regex.find(synth0.message)?.groupValues?.get(1)?.toDouble() ?: -1.0
			assertTrue(synthSv3 >= 14.0, "Synth${statureCm.toInt()} sv3[2]=$synthSv3 < 14.0 (${synth0.message})")
			assertFalse(synth0.message.contains("bends-only"), "Expected !bendsOnly: ${synth0.message}")
			assertTrue(synth0.headTurnFrames > 0, "Expected headTurns > 0, got ${synth0.headTurnFrames}")
			assertFalse(synth0.floorMismatchDetected, "Synth${statureCm.toInt()} 0.0 cm must have 0 FP (off=${synth0.estimatedFloorOffsetCm})")
			assertTrue(abs(synth0.eyeHeightCm - trueEyeCm) <= 1.0, "Synth${statureCm.toInt()} 0.0 cm eye=${synth0.eyeHeightCm} vs $trueEyeCm")
			assertTrue(abs(synth0.estimatedFloorOffsetCm) <= 1.0, "Synth${statureCm.toInt()} 0.0 cm pre-closure off=${synth0.estimatedFloorOffsetCm}")

			val diffRef50 = synthResults[50.0]!!
			for (shiftCm in denseShiftsCm) {
				val r = synthResults[shiftCm]!!
				// Truthful pre-closure floor offset tracks shiftCm directly across 0..+-50 cm (never masked to 0 cm)
				assertTrue(
					abs(r.estimatedFloorOffsetCm - shiftCm) <= 1.0,
					"Synth${statureCm.toInt()} pre-closure offset at shift=$shiftCm: got ${r.estimatedFloorOffsetCm}",
				)
				if (abs(shiftCm) >= 5.0) {
					assertTrue(
						r.floorMismatchDetected,
						"Synth${statureCm.toInt()} shift=$shiftCm cm must trigger floorMismatchDetected (off=${r.estimatedFloorOffsetCm})",
					)
					assertTrue(
						abs(r.eyeHeightCm - diffRef50.eyeHeightCm) <= 0.25,
						"Synth${statureCm.toInt()} sus-floor shift=$shiftCm warped bones: eye=${r.eyeHeightCm} vs diffRef=${diffRef50.eyeHeightCm}",
					)
				}
			}
			for (k in 0 until denseShiftsCm.size - 1) {
				val s0 = denseShiftsCm[k]
				val s1 = denseShiftsCm[k + 1]
				val dShift = s1 - s0
				val r0 = synthResults[s0]!!
				val r1 = synthResults[s1]!!
				val stepEye = abs(r1.eyeHeightCm - r0.eyeHeightCm)
				if (dShift <= 1.1) {
					assertTrue(
						stepEye <= 1.5,
						"Synth${statureCm.toInt()} 1 cm cliff $s0->$s1: ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye > 1.5 cm)",
					)
				} else {
					assertTrue(
						stepEye <= 1.5 * dShift,
						"Synth${statureCm.toInt()} step $s0->$s1 exceeded slope 1.5: |d|=$stepEye",
					)
				}
			}
		}

		// (b) Real excited 074153 (70..211, sv3[2] ~ 14.3) dense sweep across +-50 cm floor shifts
		val f07 = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		if (f07.exists()) {
			val s07 = loadSliceFullRate(f07, 70.0, 211.2, stride = 1)
			val realResults = LinkedHashMap<Double, PhysicsProportionsCalibrator.CalibrationProposal>(denseShiftsCm.size)
			for (shiftCm in denseShiftsCm) {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, s07)
				val res = cal.stopAndSolve(hpmInit, yFloorM = -shiftCm / 100.0)
				assertTrue(res.ok, "074153 shift=$shiftCm failed: ${res.message}")
				realResults[shiftCm] = res
				if (abs(shiftCm) in logShifts) {
					println(
						"[FloorSweep 074153] shift=${"%+6.1f".format(shiftCm)} eye=${"%.2f".format(res.eyeHeightCm)} " +
							"floorOff=${"%+6.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected}",
					)
				}
			}
			val real0 = realResults[0.0]!!
			val real50 = realResults[50.0]!!
			assertFalse(real0.floorMismatchDetected, "074153 0.0 cm must have 0 FP (off=${real0.estimatedFloorOffsetCm})")
			for (shiftCm in denseShiftsCm) {
				val r = realResults[shiftCm]!!
				assertTrue(
					abs((r.estimatedFloorOffsetCm - real0.estimatedFloorOffsetCm) - shiftCm) <= 0.25,
					"074153 pre-closure offset failed at shift=$shiftCm: off=${r.estimatedFloorOffsetCm} vs off0=${real0.estimatedFloorOffsetCm}",
				)
				if (abs(shiftCm) >= 5.0) {
					assertTrue(
						r.floorMismatchDetected,
						"074153 shift=$shiftCm cm must trigger floorMismatchDetected (off=${r.estimatedFloorOffsetCm})",
					)
				}
				if (abs(shiftCm) >= 7.0) {
					assertTrue(
						abs(r.eyeHeightCm - real50.eyeHeightCm) <= 0.25,
						"074153 shift=$shiftCm cm warped bones: ${r.eyeHeightCm} vs ${real50.eyeHeightCm}",
					)
				}
			}
			for (k in 0 until denseShiftsCm.size - 1) {
				val s0 = denseShiftsCm[k]
				val s1 = denseShiftsCm[k + 1]
				val dShift = s1 - s0
				val r0 = realResults[s0]!!
				val r1 = realResults[s1]!!
				val stepEye = abs(r1.eyeHeightCm - r0.eyeHeightCm)
				assertTrue(
					stepEye <= 1.5 * max(1.0, dShift),
					"074153 step cliff $s0->$s1: ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye)",
				)
			}
		}
	}

	@Test
	fun testMultiHeight148_176_198ProportionalArmsAndShortUserNoStall() {
		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "mh_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		data class CaseSpec(
			val label: String,
			val statureCm: Double,
			val yFloorM: Double,
			val expectFloorMismatch: Boolean,
			val shDistM: Double,
			val uaM: Double,
			val laM: Double,
		)
		val cases = listOf(
			CaseSpec("148cm_fs0", 148.0, 0.0, false, 0.120, 0.255, 0.215),
			CaseSpec("148cm_fs_neg105", 148.0, +0.105, true, 0.120, 0.255, 0.215),
			CaseSpec("176cm_fs0", 176.0, 0.0, false, 0.130, 0.335, 0.255),
			CaseSpec("198cm_fs0", 198.0, 0.0, false, 0.135, 0.365, 0.295),
		)

		for (c in cases) {
			val eyeM = (c.statureCm / 100.0) * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			val (seq, truth) = buildProportional9TSeq(
				eyeM = eyeM,
				shDistOverrideM = c.shDistM,
				uaLenOverrideM = c.uaM,
				laLenOverrideM = c.laM,
			)
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "mh_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = arrayOf(
				makeImu(1, TrackerPosition.HIP),
				makeImu(2, TrackerPosition.WAIST),
				makeImu(3, TrackerPosition.CHEST),
				makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
				makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
				makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
				makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
				makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
				makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
			)
			val allTrackers = listOf(tHead) + imus.toList()
			val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
			val skel = hpm.skeleton
			try {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, seq)
				val res = cal.stopAndSolve(hpm, yFloorM = c.yFloorM)

				assertTrue(res.ok, "${c.label} solve failed: ${res.message}")
				assertTrue(res.armsSolved, "${c.label} arms not solved: ${res.armSummary}")
				assertNotRailed(res, c.label)
				assertEquals(c.expectFloorMismatch, res.floorMismatchDetected, "${c.label} floorMismatchDetected=${res.floorMismatchDetected}")

				val trueEyeCm = eyeM * 100.0
				val trueUaCm = truth[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
				val trueLaCm = truth[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
				val trueSdCm = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!! * 100.0

				val uaCm = res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
				val laCm = res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
				val sdM = res.proposedMeters[SkeletonConfigOffsets.SHOULDERS_DISTANCE]
				assertNotNull(sdM, "${c.label} SHOULDERS_DISTANCE must be proposed")
				val sdCm = sdM!! * 100.0

				// Verify post-apply HumanSkeleton standing pose grounds feet cleanly at true floor 0
				assertTrue(cal.applyLastProposal(skel, applyMounting = false), "${c.label} applyLastProposal failed")
				tHead.position = Vector3(0f, eyeM.toFloat(), 0f)
				tHead.setRotation(Quaternion.IDENTITY)
				for (imu in imus) {
					imu.resetsHandler.mountingOrientation = Quaternion.IDENTITY
					imu.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose()
				val userHeightCm = hpm.userHeightFromConfig * 100.0
				val lFootY = skel.leftFootBone.getPosition().y
				val rFootY = skel.rightFootBone.getPosition().y

				println(
					"[MultiHeight ${c.label}] eye=${"%.2f".format(res.eyeHeightCm)}/${"%.2f".format(trueEyeCm)} " +
						"ua=${"%.2f".format(uaCm)}/${"%.2f".format(trueUaCm)} la=${"%.2f".format(laCm)}/${"%.2f".format(trueLaCm)} " +
						"sd=${"%.2f".format(sdCm)}/${"%.2f".format(trueSdCm)} " +
						"fl=${"%+.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected} footY=${"%.3f".format(lFootY * 100f)}cm",
				)

				assertEquals(res.eyeHeightCm, userHeightCm, 0.1, "${c.label} userHeight=$userHeightCm vs eye=${res.eyeHeightCm}")
				assertTrue(abs(lFootY) <= 0.012f, "${c.label} leftFootY=$lFootY m")
				assertTrue(abs(rFootY) <= 0.012f, "${c.label} rightFootY=$rFootY m")
				assertTrue(abs(res.eyeHeightCm - trueEyeCm) <= 1.5, "${c.label} eye=${res.eyeHeightCm} vs truth=$trueEyeCm")
				assertTrue(abs(uaCm - trueUaCm) <= 1.0, "${c.label} ua=$uaCm vs truth=$trueUaCm")
				assertTrue(abs(laCm - trueLaCm) <= 1.0, "${c.label} la=$laCm vs truth=$trueLaCm")
				assertTrue(abs(sdCm - trueSdCm) <= 1.0, "${c.label} sd=$sdCm vs truth=$trueSdCm")
				assertTrue(abs(sdCm - 8.0) >= 2.5, "${c.label} sd=$sdCm stayed near default 8.0 cm prior")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testShouldersWidthPreservedWhenCalibratedOrArmsUnsolved() {
		val eyeM = 1.853 // 198 cm stature
		val calNearDefault = scaleOffsets(RAW_DEFAULT, eyeM).toMutableMap().apply {
			this[SkeletonConfigOffsets.HEAD] = 0.12f
			this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = 0.353f // within <= 5 mm of default 0.35 m
		}
		val (seqCal, _) = buildProportional9TSeq(
			eyeM = eyeM,
			shWidthOverrideM = 0.353,
			shDistOverrideM = 0.128,
			uaLenOverrideM = 0.350,
			laLenOverrideM = 0.245,
		)
		val hpmNear = HumanPoseManager(emptyList(), calNearDefault)
		try {
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seqCal)
			val res = cal.stopAndSolve(hpmNear, yFloorM = 0.0)
			assertTrue(res.ok, "CALIBRATED 0.353 m solve failed: ${res.message}")
			assertTrue(res.armsSolved, "CALIBRATED 0.353 m arms should solve: ${res.armSummary}")
			assertFalse(
				res.proposedMeters.containsKey(SkeletonConfigOffsets.SHOULDERS_WIDTH),
				"CALIBRATED SHOULDERS_WIDTH near 0.35 m must not be overwritten",
			)
			val uaCm = res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
			val laCm = res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
			val sdCm = res.proposedMeters[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!! * 100.0
			assertTrue(abs(uaCm - 35.0) <= 1.0, "CALIBRATED ua=$uaCm vs 35.0")
			assertTrue(abs(laCm - 24.5) <= 1.0, "CALIBRATED la=$laCm vs 24.5")
			assertTrue(abs(sdCm - 12.8) <= 1.0 && abs(sdCm - 8.0) >= 2.5, "CALIBRATED sd=$sdCm vs 12.8")
			assertTrue(cal.applyLastProposal(hpmNear))
			assertEquals(0.353f, hpmNear.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH), 1e-6f)
		} finally {
			hpmNear.skeleton.ikHeadingManager.shutdown()
		}

		// No hands (!armRes.ok): neither RAW_DEFAULT nor CALIBRATED may overwrite SHOULDERS_WIDTH.
		val (seqNoArms, _) = buildProportional9TSeq(eyeM = eyeM, includeHands = false)
		val calCustomSw = calNearDefault.toMutableMap().apply {
			this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = 0.425f
		}
		for ((label, initMap, expectSw) in listOf(
			Triple("RAW_DEFAULT", RAW_DEFAULT, 0.35f),
			Triple("CALIBRATED_CUSTOM", calCustomSw, 0.425f),
		)) {
			val hpmNoArms = HumanPoseManager(emptyList(), initMap)
			try {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, seqNoArms)
				val res = cal.stopAndSolve(hpmNoArms, yFloorM = 0.0)
				assertTrue(res.ok, "$label no-arms solve failed: ${res.message}")
				assertFalse(res.armsSolved, "$label should keep arms unsolved when no hands tracked")
				assertFalse(
					res.proposedMeters.containsKey(SkeletonConfigOffsets.SHOULDERS_WIDTH),
					"$label !armRes.ok must never propose SHOULDERS_WIDTH",
				)
				assertTrue(cal.applyLastProposal(hpmNoArms))
				assertEquals(expectSw, hpmNoArms.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH), 1e-6f)
			} finally {
				hpmNoArms.skeleton.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testBoxQp5d10kRandomSpdTrialsAndFailurePropagation() {
		fun solveDense5x5(a: Array<DoubleArray>, b: DoubleArray, dim: Int): DoubleArray? {
			val m = Array(dim) { r -> a[r].copyOf() }
			val rhs = b.copyOf()
			for (k in 0 until dim) {
				var piv = k
				var maxA = abs(m[k][k])
				for (r in k + 1 until dim) {
					if (abs(m[r][k]) > maxA) {
						maxA = abs(m[r][k])
						piv = r
					}
				}
				if (maxA < 1e-14) return null
				if (piv != k) {
					val tmp = m[k]
					m[k] = m[piv]
					m[piv] = tmp
					val tR = rhs[k]
					rhs[k] = rhs[piv]
					rhs[piv] = tR
				}
				val invPiv = 1.0 / m[k][k]
				for (r in k + 1 until dim) {
					val f = m[r][k] * invPiv
					for (c in k until dim) m[r][c] -= f * m[k][c]
					rhs[r] -= f * rhs[k]
				}
			}
			val x = DoubleArray(dim)
			for (r in dim - 1 downTo 0) {
				var s = rhs[r]
				for (c in r + 1 until dim) s -= m[r][c] * x[c]
				x[r] = s / m[r][r]
			}
			return x
		}

		fun exactBoxQp5d(hFlat: DoubleArray, g0: DoubleArray, lo: DoubleArray, hi: DoubleArray): DoubleArray {
			var bestQ = Double.POSITIVE_INFINITY
			val bestD = DoubleArray(5)
			val cand = DoubleArray(5)
			val state = IntArray(5)
			val freeIdx = IntArray(5)
			for (mask in 0 until 243) {
				var m = mask
				var nFree = 0
				for (p in 0 until 5) {
					val s = m % 3
					m /= 3
					state[p] = s
					if (s == 0) {
						freeIdx[nFree++] = p
					} else {
						cand[p] = if (s == 1) lo[p] else hi[p]
					}
				}
				if (nFree > 0) {
					val hff = Array(nFree) { r -> DoubleArray(nFree) { c -> hFlat[freeIdx[r] * 5 + freeIdx[c]] } }
					val rhs = DoubleArray(nFree) { r ->
						val rp = freeIdx[r]
						var v = -g0[rp]
						for (q in 0 until 5) {
							if (state[q] != 0) v -= hFlat[rp * 5 + q] * cand[q]
						}
						v
					}
					val df = solveDense5x5(hff, rhs, nFree) ?: continue
					for (r in 0 until nFree) cand[freeIdx[r]] = df[r]
				}
				var feas = true
				for (p in 0 until 5) {
					if (cand[p] < lo[p] - 1e-10 || cand[p] > hi[p] + 1e-10) {
						feas = false
						break
					}
					cand[p] = cand[p].coerceIn(lo[p], hi[p])
				}
				if (!feas) continue
				var qVal = 0.0
				for (p in 0 until 5) {
					var hd = 0.0
					for (q in 0 until 5) hd += hFlat[p * 5 + q] * cand[q]
					qVal += cand[p] * (g0[p] + 0.5 * hd)
				}
				if (qVal < bestQ) {
					bestQ = qVal
					System.arraycopy(cand, 0, bestD, 0, 5)
				}
			}
			return bestD
		}

		val rng = Random(20261129L)
		val hFlat = DoubleArray(25)
		val aMat = DoubleArray(25)
		val g0 = DoubleArray(5)
		val lo = DoubleArray(5)
		val hi = DoubleArray(5)
		val dOut = DoubleArray(5)
		val active = BooleanArray(5)
		val gRem = DoubleArray(5)
		val hSub = DoubleArray(25)
		val gSub = DoubleArray(5)
		val delta = DoubleArray(5)
		val visitedQ = DoubleArray(243)
		val cauchyDir = DoubleArray(5)

		var maxErr = 0.0
		var stalls = 0
		for (trial in 0 until 10_000) {
			val scale = Math.pow(10.0, -1.0 + 7.0 * rng.nextDouble())
			for (k in 0 until 25) aMat[k] = rng.nextGaussian()
			for (r in 0 until 5) {
				for (c in r until 5) {
					var s = if (r == c) 1e-2 else 0.0
					for (k in 0 until 5) s += aMat[k * 5 + r] * aMat[k * 5 + c]
					val v = s * scale
					hFlat[r * 5 + c] = v
					hFlat[c * 5 + r] = v
				}
			}
			val gScale = scale * (0.05 + 0.35 * rng.nextDouble())
			for (p in 0 until 5) {
				g0[p] = rng.nextGaussian() * gScale
				lo[p] = -0.04 * rng.nextDouble()
				hi[p] = 0.04 * rng.nextDouble()
			}
			if (trial % 4 == 0) {
				for (k in 0 until 2) {
					val idx = rng.nextInt(5)
					if (rng.nextBoolean()) lo[idx] = 0.0 else hi[idx] = 0.0
				}
			}
			val dExact = exactBoxQp5d(hFlat, g0, lo, hi)
			val ok = PhysicsProportionsCalibrator.solveBoxQp5D(
				hFlat = hFlat,
				g0 = g0,
				lo = lo,
				hi = hi,
				dOut = dOut,
				active = active,
				gRem = gRem,
				hSub = hSub,
				gSub = gSub,
				delta = delta,
				visitedQ = visitedQ,
				cauchyDir = cauchyDir,
			)
			assertTrue(ok, "Trial $trial SPD box QP returned failure")
			var trialErr = 0.0
			var outMax = 0.0
			var exMax = 0.0
			for (p in 0 until 5) {
				trialErr = max(trialErr, abs(dOut[p] - dExact[p]))
				outMax = max(outMax, abs(dOut[p]))
				exMax = max(exMax, abs(dExact[p]))
			}
			if (outMax == 0.0 && exMax > 1e-6) stalls++
			maxErr = max(maxErr, trialErr)
		}
		assertTrue(maxErr < 1e-6, "5-D box QP max_err=$maxErr >= 1e-6")
		assertEquals(0, stalls, "5-D box QP stalls=$stalls")

		// Verify failure propagation on inner > 0 when a dropped variable exposes a singular subsystem
		val hFail = doubleArrayOf(
			1.0, 1.0, 0.0, 0.0, 0.0,
			1.0, 1.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 1.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0, 0.0,
			0.0, 0.0, 0.0, 0.0, 1.0,
		)
		val gFail = doubleArrayOf(1.0, 0.5, 0.0, 0.0, 0.0)
		val loFail = doubleArrayOf(-1.0, 0.0, -1.0, -1.0, -1.0)
		val hiFail = doubleArrayOf(1.0, 1.0, 1.0, 1.0, 1.0)
		val okFail = PhysicsProportionsCalibrator.solveBoxQp5D(hFail, gFail, loFail, hiFail, dOut)
		assertFalse(okFail, "solveBoxQp5D must propagate linear-solve failure even when inner > 0")
	}

	@Test
	fun testDropoutsStuttersAndMidCalibrationFloorStepsSurviveCleanly() {
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val trueEyeM = 1.76 * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
		val trueEyeCm = trueEyeM * 100.0
		val (baseSeq, truth) = buildProportional9TSeq(eyeM = trueEyeM)

		// (a) 1-2 s HMD/tracker dropouts, stale freshMask bursts, and packet stutters
		val keepIdx = ArrayList<Int>(baseSeq.t.size)
		for (i in baseSeq.t.indices) {
			val t = baseSeq.t[i]
			// 1.2 s HMD/full packet dropout in bends
			if (t in 11.0..12.2) continue
			// Packet stutter dropping every 5th packet in transition windows
			if ((t in 14.0..18.0 || t in 22.0..26.0) && (i % 5 == 2)) continue
			keepIdx.add(i)
		}
		val nf = keepIdx.size
		val fMaskFault = IntArray(nf)
		val hasLFault = BooleanArray(nf)
		val hasRFault = BooleanArray(nf)
		for (j in 0 until nf) {
			val src = keepIdx[j]
			val t = baseSeq.t[src]
			// 1.5 s hip+leg stale dropout during squat
			fMaskFault[j] = if (t in 18.2..19.7) 0 else baseSeq.freshMask[src]
			// 1.1 s controller hand loss during arm motions
			val dropHands = t in 31.5..32.6
			hasLFault[j] = baseSeq.hasL[src] && !dropHands
			hasRFault[j] = baseSeq.hasR[src] && !dropHands
		}
		val faultSlice = CaptureSlice25Hz(
			t = DoubleArray(nf) { baseSeq.t[keepIdx[it]] },
			rc = IntArray(nf) { baseSeq.rc[keepIdx[it]] },
			phX = DoubleArray(nf) { baseSeq.phX[keepIdx[it]] },
			phY = DoubleArray(nf) { baseSeq.phY[keepIdx[it]] },
			phZ = DoubleArray(nf) { baseSeq.phZ[keepIdx[it]] },
			qH = Array(nf) { baseSeq.qH[keepIdx[it]] },
			hasL = hasLFault,
			plh = Array(nf) { baseSeq.plh[keepIdx[it]] },
			qlh = Array(nf) { baseSeq.qlh[keepIdx[it]] },
			hasR = hasRFault,
			prh = Array(nf) { baseSeq.prh[keepIdx[it]] },
			qrh = Array(nf) { baseSeq.qrh[keepIdx[it]] },
			connMask = IntArray(nf) { baseSeq.connMask[keepIdx[it]] },
			freshMask = fMaskFault,
			qRaw = Array(nf) { baseSeq.qRaw[keepIdx[it]] },
			aRaw = Array(nf) { baseSeq.aRaw[keepIdx[it]] },
		)
		val calDrop = PhysicsProportionsCalibrator()
		feedSliceV2(calDrop, faultSlice)
		val resDrop = calDrop.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resDrop.ok, "Dropouts/stutters solve failed: ${resDrop.message}")
		assertNotRailed(resDrop, "dropouts_stutters")
		assertFalse(resDrop.floorMismatchDetected, "Clean floor under dropouts must not trip mismatch (${resDrop.estimatedFloorOffsetCm})")
		assertTrue(abs(resDrop.eyeHeightCm - trueEyeCm) <= 1.8, "Dropouts eye=${resDrop.eyeHeightCm} vs $trueEyeCm")
		assertTrue(resDrop.armsSolved, "Dropouts must still solve arms cleanly: ${resDrop.armSummary}")
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!! - truth[SkeletonConfigOffsets.UPPER_LEG]!!) * 100.0 <= 2.0)
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! - truth[SkeletonConfigOffsets.LOWER_LEG]!!) * 100.0 <= 2.5)
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - truth[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0 <= 1.2)
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - truth[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0 <= 1.2)

		// (b) Mid-calibration -50 cm / +50 cm Guardian floor step at t = 19.0 s
		for (stepM in doubleArrayOf(-0.50, +0.50)) {
			val n = baseSeq.t.size
			val stepSlice = CaptureSlice25Hz(
				t = baseSeq.t.copyOf(),
				rc = baseSeq.rc.copyOf(),
				phX = baseSeq.phX.copyOf(),
				phY = DoubleArray(n) { i -> baseSeq.phY[i] + (if (baseSeq.t[i] >= 19.0) stepM else 0.0) },
				phZ = baseSeq.phZ.copyOf(),
				qH = baseSeq.qH.copyOf(),
				hasL = baseSeq.hasL.copyOf(),
				plh = Array(n) { i ->
					val dy = if (baseSeq.t[i] >= 19.0) stepM else 0.0
					doubleArrayOf(baseSeq.plh[i][0], baseSeq.plh[i][1] + dy, baseSeq.plh[i][2])
				},
				qlh = baseSeq.qlh.copyOf(),
				hasR = baseSeq.hasR.copyOf(),
				prh = Array(n) { i ->
					val dy = if (baseSeq.t[i] >= 19.0) stepM else 0.0
					doubleArrayOf(baseSeq.prh[i][0], baseSeq.prh[i][1] + dy, baseSeq.prh[i][2])
				},
				qrh = baseSeq.qrh.copyOf(),
				connMask = baseSeq.connMask.copyOf(),
				freshMask = baseSeq.freshMask.copyOf(),
				qRaw = Array(n) { i -> baseSeq.qRaw[i].copyOf() },
				aRaw = Array(n) { i -> baseSeq.aRaw[i].copyOf() },
			)
			val calStep = PhysicsProportionsCalibrator()
			feedSliceV2(calStep, stepSlice)
			val resStep = calStep.stopAndSolve(hpmInit, yFloorM = 0.0)
			assertTrue(resStep.ok, "Mid-cal step=$stepM solve failed: ${resStep.message}")
			assertNotRailed(resStep, "mid_step_$stepM")
			assertTrue(abs(resStep.eyeHeightCm - trueEyeCm) <= 1.8, "Mid-cal step=$stepM eye=${resStep.eyeHeightCm} vs $trueEyeCm")
			assertTrue(resStep.armsSolved, "Mid-cal step=$stepM arms failed: ${resStep.armSummary}")
			assertTrue(abs(resStep.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!! - truth[SkeletonConfigOffsets.UPPER_LEG]!!) * 100.0 <= 2.0)
			assertTrue(abs(resStep.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! - truth[SkeletonConfigOffsets.LOWER_LEG]!!) * 100.0 <= 2.5)
		}
	}

	@Test
	fun testFirstTimeSetupCalibratorFloorShiftAndStandingPose() {
		val trueEyeM = 1.76 * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
		val trueEyeCm = trueEyeM * 100.0
		val posRoles = arrayOf(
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

		fun runFtsCase(yShiftM: Double, verifySkeletonApply: Boolean): IkHeadingManager.SetupSummaryView {
			val (seq, _) = buildProportional9TSeq(eyeM = trueEyeM, yFloorM = yShiftM, hz = 50.0)
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "fts_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val tLh = Tracker(
				device = null,
				id = 10,
				name = "fts_lh",
				trackerPosition = TrackerPosition.LEFT_HAND,
				hasPosition = true,
				hasRotation = true,
				isComputed = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val tRh = Tracker(
				device = null,
				id = 11,
				name = "fts_rh",
				trackerPosition = TrackerPosition.RIGHT_HAND,
				hasPosition = true,
				hasRotation = true,
				isComputed = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = Array(9) { idx ->
				Tracker(
					device = null,
					id = idx + 1,
					name = "fts_imu_$idx",
					trackerPosition = posRoles[idx],
					hasRotation = true,
					hasAcceleration = true,
					allowReset = true,
					allowMounting = true,
					needReset = true,
					trackRotDirection = false,
				).apply { status = TrackerStatus.OK }
			}
			val all = listOf(tHead, tLh, tRh) + imus.toList()
			val hpm = HumanPoseManager(all, RAW_DEFAULT)
			val skel = hpm.skeleton
			skel.highRateRecorder.fallbackTrackersOverride = all
			val est = OnlineTrackerPositionEstimator()
			val fts = FirstTimeSetupCalibrator()
			try {
				fts.start(skel)
				val baseNs = 3_000_000_000_000L
				for (i in seq.t.indices) {
					tHead.position = Vector3(seq.phX[i].toFloat(), seq.phY[i].toFloat(), seq.phZ[i].toFloat())
					tHead.setRotation(seq.qH[i])
					tLh.position = Vector3(seq.plh[i][0].toFloat(), seq.plh[i][1].toFloat(), seq.plh[i][2].toFloat())
					tLh.setRotation(seq.qlh[i])
					tRh.position = Vector3(seq.prh[i][0].toFloat(), seq.prh[i][1].toFloat(), seq.prh[i][2].toFloat())
					tRh.setRotation(seq.qrh[i])
					for (k in 0 until 9) {
						val qo = k * 4
						val ao = k * 3
						val qRawK = Quaternion(seq.qRaw[i][qo + 3], seq.qRaw[i][qo], seq.qRaw[i][qo + 1], seq.qRaw[i][qo + 2]).unit()
						imus[k].setRotation(qRawK)
						imus[k].setAcceleration(qRawK.inv().sandwich(Vector3(seq.aRaw[i][ao], seq.aRaw[i][ao + 1], seq.aRaw[i][ao + 2])))
					}
					val tNs = baseNs + (seq.t[i] * 1e9).toLong()
					fts.captureTickFromSkeleton(skel, tNs)
				}
				val stopView = fts.stopAndSolve(skel, est)
				val sum = stopView.summary ?: error("FTS stopAndSolve returned null summary: ${stopView.errorMessage}")
				assertTrue(sum.ok, "FTS solve failed at shift=$yShiftM: ${sum.message}")
				if (verifySkeletonApply) {
					var mountCb = false
					fts.apply(
						skeleton = skel,
						trackerPositionEstimator = est,
						applyMounting = true,
						applySwaps = false,
						onMountingApplied = {
							est.onMountingOrFullReset(skel)
							mountCb = true
						},
						onNoMountingApplied = {},
					)
					assertTrue(mountCb, "FTS apply did not invoke onMountingApplied")
					assertTrue(est.warmStarted, "FTS apply must load warm-start into OnlineTrackerPositionEstimator")
					tHead.position = Vector3(seq.phX[0].toFloat(), seq.phY[0].toFloat(), seq.phZ[0].toFloat())
					tHead.setRotation(seq.qH[0])
					for (k in 0 until 9) {
						val qo = k * 4
						imus[k].setRotation(
							Quaternion(seq.qRaw[0][qo + 3], seq.qRaw[0][qo], seq.qRaw[0][qo + 1], seq.qRaw[0][qo + 2]).unit(),
						)
					}
					skel.updatePose()
					assertTrue(abs(skel.leftFootBone.getPosition().y) <= 0.012f, "FTS leftFootY=${skel.leftFootBone.getPosition().y}")
					assertTrue(abs(skel.rightFootBone.getPosition().y) <= 0.012f, "FTS rightFootY=${skel.rightFootBone.getPosition().y}")
				}
				return sum
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		val sum0 = runFtsCase(0.0, verifySkeletonApply = true)
		assertFalse(sum0.floorMismatchDetected, "FTS 0 cm should not trip mismatch (${sum0.estimatedFloorOffsetCm})")
		assertTrue(abs(sum0.eyeHeightCm - trueEyeCm) <= 1.2, "FTS 0 cm eye=${sum0.eyeHeightCm} vs $trueEyeCm")
		assertTrue(abs(sum0.estimatedFloorOffsetCm) <= 1.0, "FTS 0 cm off=${sum0.estimatedFloorOffsetCm}")

		val sumPos65 = runFtsCase(+0.65, verifySkeletonApply = false)
		val sumNeg30 = runFtsCase(-0.30, verifySkeletonApply = false)
		assertTrue(sumPos65.floorMismatchDetected, "FTS +65 cm must detect floor mismatch")
		assertTrue(sumNeg30.floorMismatchDetected, "FTS -30 cm must detect floor mismatch")
		assertEquals(65.0, sumPos65.estimatedFloorOffsetCm, 1.8)
		assertEquals(-30.0, sumNeg30.estimatedFloorOffsetCm, 1.8)
		assertEquals(sumPos65.eyeHeightCm, sumNeg30.eyeHeightCm, 0.1)
		assertTrue(abs(sumPos65.eyeHeightCm - trueEyeCm) <= 1.5, "FTS +65 cm eye=${sumPos65.eyeHeightCm} vs $trueEyeCm")
	}
}

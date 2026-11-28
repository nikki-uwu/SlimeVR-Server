package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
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
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class Session10HardeningTest {

	companion object {
		val REAL_SLIMEBIN_230708 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_230708.slimebin",
		)
		val REAL_SLIMEBIN_032604 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-24_032604.slimebin",
		)
		private const val HEADER_BYTES = 32L
		private const val REC_BYTES = 776
		private const val RAD_TO_DEG = 180.0 / PI

		private val NIKKI_OFFSETS = mapOf(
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
		)

		class SlimebinSlice(
			val t: DoubleArray,
			val rc: IntArray,
			val pHmd: Array<Vector3>,
			val qHmd: Array<Quaternion>,
			val pLHand: Array<Vector3>,
			val qLHand: Array<Quaternion>,
			val pRHand: Array<Vector3>,
			val qRHand: Array<Quaternion>,
			val qRawFlat: Array<FloatArray>, // 36 floats (x,y,z,w) x 9
			val qAdjFlat: Array<FloatArray>, // 36 floats (x,y,z,w) x 9
			val aRawFlat: Array<FloatArray>, // 27 floats x 9
			val rAdjAll: Array<DoubleArray>, // 81 doubles x 9
			val aWorldAll: Array<DoubleArray>, // 27 doubles x 9
		)

		/**
		 * Streams ONLY the requested `[tStartS, tEndS]` time window from a huge `.slimebin`
		 * via binary search on `RandomAccessFile` (< 20 MB RAM, never loads full 853 MB file!).
		 */
		fun loadSlimebinSlice(
			file: File,
			tStartS: Double,
			tEndS: Double,
			stride: Int = 3,
		): SlimebinSlice {
			RandomAccessFile(file, "r").use { raf ->
				val fileLen = raf.length()
				val nTotal = ((fileLen - HEADER_BYTES) / REC_BYTES).toInt()
				val tsBuf = ByteArray(8)
				val tsBb = ByteBuffer.wrap(tsBuf).order(ByteOrder.LITTLE_ENDIAN)

				fun readTsNs(recIdx: Int): Long {
					raf.seek(HEADER_BYTES + recIdx.toLong() * REC_BYTES)
					raf.readFully(tsBuf)
					return tsBb.getLong(0)
				}

				val t0Ns = readTsNs(0)
				val targetStartNs = t0Ns + (tStartS * 1e9).toLong()
				val targetEndNs = t0Ns + (tEndS * 1e9).toLong()

				fun lowerBound(targetNs: Long): Int {
					var lo = 0
					var hi = nTotal
					while (lo < hi) {
						val mid = (lo + hi) ushr 1
						if (readTsNs(mid) < targetNs) lo = mid + 1 else hi = mid
					}
					return lo
				}

				val idx0 = lowerBound(targetStartNs).coerceIn(0, nTotal - 1)
				val idx1 = lowerBound(targetEndNs).coerceIn(idx0 + 1, nTotal)
				val estCount = ((idx1 - idx0) + stride - 1) / stride

				val tList = ArrayList<Double>(estCount)
				val rcList = ArrayList<Int>(estCount)
				val phList = ArrayList<Vector3>(estCount)
				val qhList = ArrayList<Quaternion>(estCount)
				val plhList = ArrayList<Vector3>(estCount)
				val qlhList = ArrayList<Quaternion>(estCount)
				val prhList = ArrayList<Vector3>(estCount)
				val qrhList = ArrayList<Quaternion>(estCount)
				val qRawList = ArrayList<FloatArray>(estCount)
				val qAdjList = ArrayList<FloatArray>(estCount)
				val aRawList = ArrayList<FloatArray>(estCount)
				val rRawList = ArrayList<DoubleArray>(estCount)
				val rAdjList = ArrayList<DoubleArray>(estCount)

				val recBuf = ByteArray(REC_BYTES)
				val bb = ByteBuffer.wrap(recBuf).order(ByteOrder.LITTLE_ENDIAN)

				var idx = idx0
				while (idx < idx1) {
					raf.seek(HEADER_BYTES + idx.toLong() * REC_BYTES)
					raf.readFully(recBuf)
					val tsSec = (bb.getLong(0) - t0Ns) * 1e-9
					tList.add(tsSec)
					rcList.add(bb.getInt(20))
					phList.add(Vector3(bb.getFloat(24), bb.getFloat(28), bb.getFloat(32)))
					qhList.add(Quaternion(bb.getFloat(48), bb.getFloat(36), bb.getFloat(40), bb.getFloat(44)).unit())
					plhList.add(Vector3(bb.getFloat(56), bb.getFloat(60), bb.getFloat(64)))
					qlhList.add(Quaternion(bb.getFloat(80), bb.getFloat(68), bb.getFloat(72), bb.getFloat(76)).unit())
					prhList.add(Vector3(bb.getFloat(88), bb.getFloat(92), bb.getFloat(96)))
					qrhList.add(Quaternion(bb.getFloat(112), bb.getFloat(100), bb.getFloat(104), bb.getFloat(108)).unit())

					val qr = FloatArray(36)
					val qa = FloatArray(36)
					val ar = FloatArray(27)
					val rr = DoubleArray(81)
					val ra = DoubleArray(81)
					for (j in 0 until 9) {
						val o = 120 + j * 48
						val qrx = bb.getFloat(o + 0)
						val qry = bb.getFloat(o + 4)
						val qrz = bb.getFloat(o + 8)
						val qrw = bb.getFloat(o + 12)
						val qax = bb.getFloat(o + 16)
						val qay = bb.getFloat(o + 20)
						val qaz = bb.getFloat(o + 24)
						val qaw = bb.getFloat(o + 28)
						qr[j * 4 + 0] = qrx
						qr[j * 4 + 1] = qry
						qr[j * 4 + 2] = qrz
						qr[j * 4 + 3] = qrw
						qa[j * 4 + 0] = qax
						qa[j * 4 + 1] = qay
						qa[j * 4 + 2] = qaz
						qa[j * 4 + 3] = qaw
						ar[j * 3 + 0] = bb.getFloat(o + 32)
						ar[j * 3 + 1] = bb.getFloat(o + 36)
						ar[j * 3 + 2] = bb.getFloat(o + 40)
						OnlineTrackerPositionEstimator.quatToRowMajor3x3(Quaternion(qrw, qrx, qry, qrz).unit(), rr, j * 9)
						OnlineTrackerPositionEstimator.quatToRowMajor3x3(Quaternion(qaw, qax, qay, qaz).unit(), ra, j * 9)
					}
					qRawList.add(qr)
					qAdjList.add(qa)
					aRawList.add(ar)
					rRawList.add(rr)
					rAdjList.add(ra)
					idx += stride
				}

				val n = tList.size
				val aWorldAll = Array(n) { DoubleArray(27) }
				val uniqueRcs = rcList.distinct()
				for (segRc in uniqueRcs) {
					val ix = rcList.indices.filter { rcList[it] == segRc }
					if (ix.size < 10) continue
					for (j in 0 until 9) {
						var cNum = 0.0
						var sNum = 0.0
						for (m in 1 until ix.size) {
							val rr0 = rRawList[ix[m - 1]]
							val rr1 = rRawList[ix[m]]
							val ra0 = rAdjList[ix[m - 1]]
							val ra1 = rAdjList[ix[m]]
							val o = j * 9
							val wrx = 0.5 * ((rr1[o + 6] * rr0[o + 3] + rr1[o + 7] * rr0[o + 4] + rr1[o + 8] * rr0[o + 5]) - (rr1[o + 3] * rr0[o + 6] + rr1[o + 4] * rr0[o + 7] + rr1[o + 5] * rr0[o + 8]))
							val wrz = 0.5 * ((rr1[o + 3] * rr0[o + 0] + rr1[o + 4] * rr0[o + 1] + rr1[o + 5] * rr0[o + 2]) - (rr1[o + 0] * rr0[o + 3] + rr1[o + 1] * rr0[o + 4] + rr1[o + 2] * rr0[o + 5]))
							val wax = 0.5 * ((ra1[o + 6] * ra0[o + 3] + ra1[o + 7] * ra0[o + 4] + ra1[o + 8] * ra0[o + 5]) - (ra1[o + 3] * ra0[o + 6] + ra1[o + 4] * ra0[o + 7] + ra1[o + 5] * ra0[o + 8]))
							val waz = 0.5 * ((ra1[o + 3] * ra0[o + 0] + ra1[o + 4] * ra0[o + 1] + ra1[o + 5] * ra0[o + 2]) - (ra1[o + 0] * ra0[o + 3] + ra1[o + 1] * ra0[o + 4] + ra1[o + 2] * ra0[o + 5]))
							cNum += wrx * wax + wrz * waz
							sNum += wrz * wax - wrx * waz
						}
						val psi = atan2(sNum, cNum)
						val cp = cos(psi)
						val sp = sin(psi)
						for (k in ix) {
							val ar = aRawList[k]
							val ax = ar[j * 3 + 0].toDouble()
							val ay = ar[j * 3 + 1].toDouble()
							val az = ar[j * 3 + 2].toDouble()
							aWorldAll[k][j * 3 + 0] = cp * ax + sp * az
							aWorldAll[k][j * 3 + 1] = ay
							aWorldAll[k][j * 3 + 2] = -sp * ax + cp * az
						}
					}
				}

				return SlimebinSlice(
					t = tList.toDoubleArray(),
					rc = rcList.toIntArray(),
					pHmd = phList.toTypedArray(),
					qHmd = qhList.toTypedArray(),
					pLHand = plhList.toTypedArray(),
					qLHand = qlhList.toTypedArray(),
					pRHand = prhList.toTypedArray(),
					qRHand = qrhList.toTypedArray(),
					qRawFlat = qRawList.toTypedArray(),
					qAdjFlat = qAdjList.toTypedArray(),
					aRawFlat = aRawList.toTypedArray(),
					rAdjAll = rAdjList.toTypedArray(),
					aWorldAll = aWorldAll,
				)
			}
		}

		private fun makeSkeleton(offsets: Map<SkeletonConfigOffsets, Float> = NIKKI_OFFSETS): Triple<HumanPoseManager, HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
			fun makeT(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
				device = null,
				id = id,
				name = pos.name,
				trackerPosition = pos,
				hasPosition = isHmd,
				hasRotation = true,
				hasAcceleration = !isHmd,
				isHmd = isHmd,
				allowReset = !isHmd,
				allowMounting = !isHmd,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
			val head = makeT(0, TrackerPosition.HEAD, isHmd = true)
			val imus = arrayOf(
				makeT(1, TrackerPosition.HIP),
				makeT(2, TrackerPosition.WAIST),
				makeT(3, TrackerPosition.CHEST),
				makeT(4, TrackerPosition.LEFT_UPPER_LEG),
				makeT(5, TrackerPosition.RIGHT_UPPER_LEG),
				makeT(6, TrackerPosition.LEFT_LOWER_LEG),
				makeT(7, TrackerPosition.RIGHT_LOWER_LEG),
				makeT(8, TrackerPosition.LEFT_UPPER_ARM),
				makeT(9, TrackerPosition.RIGHT_UPPER_ARM),
			)
			val all = listOf(head) + imus.toList()
			val hpm = HumanPoseManager(all, offsets)
			return Triple(hpm, hpm.skeleton, head to imus)
		}

		private fun flatToQuatArray(flat36: FloatArray): Array<Quaternion> = Array(9) { j ->
			val o = j * 4
			Quaternion(flat36[o + 3], flat36[o + 0], flat36[o + 1], flat36[o + 2]).unit()
		}

		private fun applyYawToFlatQuat(flat36: FloatArray, k: Int, deg: Double): FloatArray {
			val out = flat36.copyOf()
			val half = Math.toRadians(deg) * 0.5
			val rw = cos(half).toFloat()
			val ry = sin(half).toFloat()
			val o = k * 4
			val qx = out[o + 0]
			val qy = out[o + 1]
			val qz = out[o + 2]
			val qw = out[o + 3]
			out[o + 0] = rw * qx + ry * qz
			out[o + 1] = rw * qy + ry * qw
			out[o + 2] = rw * qz - ry * qx
			out[o + 3] = rw * qw - ry * qy
			return out
		}
	}

	@Test
	fun testP0_1_HmdOnTableGuardsAcrossAutoHeadingRigidPipAndTrackerPositionEstimator() {
		// 1. Synthetic tall-table test (HMD frozen at 1.85 m >= 0.78 * 2.15 m while body rotates & moves!)
		val strapSyn = OnlineTrackerPositionEstimator()
		val ahSyn = AutoHeadingRecovery(strapSyn)
		val qId = Array(9) { Quaternion.IDENTITY }
		val rId = DoubleArray(81)
		for (j in 0 until 9) OnlineTrackerPositionEstimator.quatToRowMajor3x3(Quaternion.IDENTITY, rId, j * 9)
		val aZero = DoubleArray(27)
		val phStand = doubleArrayOf(0.0, 2.15, 0.0)
		// Warm up upright standing with slight head sway so yStandM locks ~2.15 m
		for (step in 0 until 150) {
			val t = step * 0.04
			val p = Vector3((0.02 * sin(t * 2.0)).toFloat(), 2.15f, 0f)
			val qh = EulerAngles(EulerOrder.YZX, 0f, (0.08 * sin(t * 1.5)).toFloat(), 0f).toQuaternion()
			phStand[0] = p.x.toDouble()
			phStand[1] = p.y.toDouble()
			phStand[2] = p.z.toDouble()
			strapSyn.stepDirect(0.04, aZero, rId, phStand)
			ahSyn.ingestDirect5HzAnd25Hz(qId, p, qh, p, Quaternion.IDENTITY, p, Quaternion.IDENTITY, step % 5 == 0, true, 0.04)
		}
		assertTrue(ahSyn.refreshSnapshot().standingHmdY > 2.10)

		// Now put HMD motionless on a TALL 1.85 m table while body rotates +-25 deg!
		val pTallTable = Vector3(0.4f, 1.85f, -1.2f)
		val qTallTable = Quaternion.IDENTITY
		val phTbl = doubleArrayOf(0.4, 1.85, -1.2)
		for (step in 0 until 550) { // 22 s @ 25 Hz
			val t = step * 0.04
			val bodyYaw = (0.45 * sin(t * 1.8)).toFloat()
			val qBody = EulerAngles(EulerOrder.YZX, 0f, bodyYaw, 0f).toQuaternion()
			val qArr = Array(9) { qBody }
			val rArr = DoubleArray(81)
			for (j in 0 until 9) OnlineTrackerPositionEstimator.quatToRowMajor3x3(qBody, rArr, j * 9)
			val aBody = DoubleArray(27)
			aBody[2 * 3 + 0] = 0.6 * sin(t * 5.0)
			strapSyn.stepDirect(0.04, aBody, rArr, phTbl)
			ahSyn.ingestDirect5HzAnd25Hz(qArr, pTallTable, qTallTable, pTallTable, Quaternion.IDENTITY, pTallTable, Quaternion.IDENTITY, step % 5 == 0, true, 0.04)
		}
		val snapTall = ahSyn.runInferenceCycleOnce()
		assertEquals("PAUSED_POSTURE", snapTall.state, "Frozen HMD on tall 1.85m table while body moves MUST pause AutoHeading!")
		assertEquals(0.0, snapTall.lastInferMs, 0.0, "HMD-off-head pause must skip TinyOri (0.0 ms)")
		assertTrue(snapTall.standingHmdY >= 2.10, "Tall table must NOT poison standingHmdY (got ${snapTall.standingHmdY})")
		for (v in snapTall.targetSafeDeg) assertEquals(0.0, v, 0.0)

		// 2. Real Session 10 (rec_2026-11-23_230708.slimebin): standing (595..632 s) -> HMD-on-table (6780..6825 s)!
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		val standSlice = loadSlimebinSlice(REAL_SLIMEBIN_230708, 595.0, 632.0, stride = 3)
		val tableSlice = loadSlimebinSlice(REAL_SLIMEBIN_230708, 6780.0, 6825.0, stride = 3)

		val (_, skel, pair) = makeSkeleton()
		val (head, imus) = pair
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		// Isolate cold MHE/SVF4 HMD-on-table hold behavior with seated PCB drift disabled.
		val ah = AutoHeadingRecovery(strap).apply { setSeatedDriftEnabledState(false) }
		val pip = AnalyticalSmoothSpine(skel, autoHeadingProvider = { ah })

		var simNs = 1_000_000_000L
		var last5 = -1e9
		var last25 = -1e9
		fun feedSlice(sl: SlimebinSlice, resetSvfFirst: Boolean) {
			if (resetSvfFirst) strap.onYawReset()
			val phD = DoubleArray(3)
			for (k in 1 until sl.t.size) {
				val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
				simNs += (dt * 1e9).toLong()
				val ph = sl.pHmd[k]
				val qh = sl.qHmd[k]
				phD[0] = ph.x.toDouble()
				phD[1] = ph.y.toDouble()
				phD[2] = ph.z.toDouble()
				val qArr = flatToQuatArray(sl.qAdjFlat[k])

				strap.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], phD, qh, hmdAgeMs = 0.0)
				val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
				if (push5) last5 = sl.t[k]
				val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
				if (push25) last25 = sl.t[k]
				ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)

				head.position = ph
				head.setRotation(qh)
				for (j in 0 until 9) {
					imus[j].setRotation(qArr[j])
					imus[j].setAcceleration(
						Vector3(
							sl.aWorldAll[k][j * 3 + 0].toFloat(),
							sl.aWorldAll[k][j * 3 + 1].toFloat(),
							sl.aWorldAll[k][j * 3 + 2].toFloat(),
						),
					)
				}
				skel.updateBones()
				pip.update(simNs)
			}
		}

		// Warm up upright standing (also feeds active movement before table)
		feedSlice(standSlice, resetSvfFirst = false)
		val yStandBefore = ah.refreshSnapshot().standingHmdY
		val pipYBefore = pip.getStandingHmdYForTest()
		val uChYBefore = strap.uChHat[1]

		// Feed real HMD-on-table segment (6780..6825 s, HMD at 1.37 m from 6789..6825 s)
		last5 = -1e9
		last25 = -1e9
		val updatesBeforeTable = strap.nUpdates
		var updatesAt6795 = 0L
		val phD = DoubleArray(3)
		strap.onYawReset()
		for (k in 1 until tableSlice.t.size) {
			val dt = (tableSlice.t[k] - tableSlice.t[k - 1]).coerceIn(0.002, 0.10)
			simNs += (dt * 1e9).toLong()
			val ph = tableSlice.pHmd[k]
			val qh = tableSlice.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(tableSlice.qAdjFlat[k])

			strap.stepDirectGuarded(dt, tableSlice.aWorldAll[k], tableSlice.rAdjAll[k], phD, qh, hmdAgeMs = 0.0)
			if (tableSlice.t[k] >= 6795.0 && updatesAt6795 == 0L) {
				updatesAt6795 = strap.nUpdates
			}
			val push5 = (tableSlice.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = tableSlice.t[k]
			val push25 = (tableSlice.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = tableSlice.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, tableSlice.pLHand[k], tableSlice.qLHand[k], tableSlice.pRHand[k], tableSlice.qRHand[k], push5, push25, dt)

			head.position = ph
			head.setRotation(qh)
			for (j in 0 until 9) {
				imus[j].setRotation(qArr[j])
				imus[j].setAcceleration(
					Vector3(
						tableSlice.aWorldAll[k][j * 3 + 0].toFloat(),
						tableSlice.aWorldAll[k][j * 3 + 1].toFloat(),
						tableSlice.aWorldAll[k][j * 3 + 2].toFloat(),
					),
				)
			}
			skel.updateBones()
			pip.update(simNs)
		}
		val ahSnapAfter = ah.runInferenceCycleOnce()
		val pipYAfter = pip.getStandingHmdYForTest()
		val uChYAfter = strap.uChHat[1]
		val tableGramAdds = strap.nUpdates - updatesAt6795

		println(
			"[Session10 P0#1 HMD-Table] AH yStand=${"%.3f".format(yStandBefore)}->${"%.3f".format(ahSnapAfter.standingHmdY)} m, " +
				"state=${ahSnapAfter.state}, inferMs=${"%.2f".format(ahSnapAfter.lastInferMs)} | " +
				"PIP yStand=${"%.3f".format(pipYBefore)}->${"%.3f".format(pipYAfter)} m | " +
				"Strap uChHat.y=${"%.3f".format(uChYBefore)}->${"%.3f".format(uChYAfter)} m, tableAdds=$tableGramAdds (pre=$updatesBeforeTable)",
		)

		assertTrue(ahSnapAfter.standingHmdY >= 2.05, "AutoHeading yStandM collapsed on table: ${ahSnapAfter.standingHmdY}")
		assertEquals("PAUSED_POSTURE", ahSnapAfter.state, "AutoHeading MUST pause on table rest!")
		assertEquals(0.0, ahSnapAfter.lastInferMs, 0.0)
		for (v in ahSnapAfter.targetSafeDeg) assertEquals(0.0, v, 0.0)
		assertTrue(pipYAfter >= 2.05f, "RigidPip standingHmdY collapsed on table: $pipYAfter")
		assertTrue(uChYAfter >= 0.10, "OnlineTrackerPositionEstimator uChHat.y inverted on table: $uChYAfter")
		assertEquals(0L, tableGramAdds, "OnlineTrackerPositionEstimator MUST NOT accumulate Gram during table rest (6795..6825 s)!")
	}

	@Test
	fun testP0_2_QuietStandDuckFootRShinOscillationSuppressed() {
		// 1. Direct fusion unit test: duck-foot R_SHIN (+15 deg) during quiet stand (!svfBandOk, tstAcRms < 0.20)
		val oriDuck = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 6) 15.5 else 0.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 6) 15.0 else 0.0 },
			maskZfirm = BooleanArray(9) { it == 6 },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val svfQuiet = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 0.0 },
			maskObs = BooleanArray(9) { false },
			nodeInfo = DoubleArray(9) { 50.0 },
			chInfo = 40.0,
			uprightFrac = 0.98,
			meanEdgeR = 0.65,
			tstAcRms = 0.08,
		)

		// Once calLocked is true, quiet stand blocks uncorroborated relative pull -> exact 0.00 deg!
		val resLocked = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfQuiet, oriDuck, 0.98, 0.55, 0.08, calLocked = true)
		assertEquals(0.0, resLocked.fusSafeDeg[6], 0.0, "Quiet stand with calLocked must suppress duck-foot R_SHIN pull")

		// Even if !calLocked, recent SVF4 veto on R_SHIN blocks quiet-stand pull -> exact 0.00 deg!
		val veto = BooleanArray(9) { it == 6 }
		val resVeto = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfQuiet, oriDuck, 0.98, 0.55, 0.08, calLocked = false, recentSvfVeto = veto)
		assertEquals(0.0, resVeto.fusSafeDeg[6], 0.0, "Recent SVF4 veto must suppress quiet-stand duck-foot pull")

		// High-impact active motion (tstAcRms > 1.25, no recent veto) MUST still recover real relative drift!
		val svfHighImpact = svfQuiet.copy(tstAcRms = 1.45)
		val resImpact = AutoHeadingRecovery.fuseSvf4AndTinyOri(svfHighImpact, oriDuck, 0.98, 0.55, 1.45, calLocked = true)
		assertTrue(abs(resImpact.fusSafeDeg[6]) > 10.0, "High-impact active drift recovery must stay intact (got ${resImpact.fusSafeDeg[6]})")

		// 2. Real Session 10 replay (6470..6622 s: walking locks SVF4 baseline -> quiet duck-foot stands at 6505..6558 & 6599..6621 s!)
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 6465.0, 6622.0, stride = 3)
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val phD = DoubleArray(3)
		var last5 = -1e9
		var last25 = -1e9
		var nextInferT = 6495.0
		var maxQuietRShinDeg = 0.0
		var quietChecks = 0
		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sl.pHmd[k]
			val qh = sl.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			strap.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], phD)
			val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sl.t[k]
			val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sl.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)
			if (sl.t[k] >= nextInferT) {
				nextInferT += 8.0
				val snap = ah.runInferenceCycleOnce()
				if (sl.t[k] in 6525.0..6558.0 || sl.t[k] in 6608.0..6621.0) {
					maxQuietRShinDeg = max(maxQuietRShinDeg, abs(snap.targetSafeDeg[6]))
					quietChecks++
				}
			}
		}
		println("[Session10 P0#2 DuckFoot] quietChecks=$quietChecks, maxQuietRShinTarget=${"%.2f".format(maxQuietRShinDeg)} deg")
		assertTrue(quietChecks >= 4)
		assertTrue(maxQuietRShinDeg < 1.0, "Quiet-stand duck-foot R_SHIN leaked $maxQuietRShinDeg deg (expected ~0.00 deg)")
	}

	@Test
	fun testP0_3_WarmStartPersistenceAcceptsChestUaRadialUpTo30Cm(@TempDir tmpDir: Path) {
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgPath)

		// Realistic Nikki front-chest CH->L_UA / CH->R_UA with parent radial = 0.265 m (between old 0.22 and new 0.30 m!)
		val nikkiStrap = linkedMapOf(
			"HIP->WAIST" to listOf(0.0, 0.02, 0.04, 0.0, -0.10, 0.02),
			"WAIST->CHEST" to listOf(0.0, 0.10, 0.02, 0.0, -0.16, -0.14),
			"HIP->L_TH" to listOf(-0.13, -0.02, 0.02, 0.0, 0.21, 0.04),
			"HIP->R_TH" to listOf(0.13, -0.02, 0.02, 0.0, 0.21, 0.04),
			"L_TH->L_SH" to listOf(0.0, -0.21, 0.04, 0.0, 0.25, -0.03),
			"R_TH->R_SH" to listOf(0.0, -0.21, 0.04, 0.0, 0.25, -0.03),
			"CH->L_UA" to listOf(-0.175, 0.08, -0.199, 0.0, 0.13, 0.02), // radial = 0.265 m, norm = 0.277 m
			"CH->R_UA" to listOf(0.175, 0.08, -0.199, 0.0, 0.13, 0.02), // radial = 0.265 m, norm = 0.277 m
		)
		assertTrue(
			IkHeadingConfigManager.isValidSavedStrapOffsets(nikkiStrap),
			"Valid front-chest CH->UA radial 0.265 m MUST pass MAX_SAVED_RADIAL_M=0.30 m!",
		)
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = nikkiStrap, savedStrapTimestampMs = 424242L))
		val reloaded = cfgMgr.load()
		assertEquals(8, reloaded.savedStrapOffsets.size)
		assertEquals(424242L, reloaded.savedStrapTimestampMs)

		// Out-of-bounds radial 0.35 m MUST still be rejected!
		val badRadial = LinkedHashMap(nikkiStrap)
		badRadial["CH->L_UA"] = listOf(-0.25, 0.08, -0.25, 0.0, 0.13, 0.02) // radial = 0.354 m > 0.30 m
		assertFalse(IkHeadingConfigManager.isValidSavedStrapOffsets(badRadial))
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = badRadial, savedStrapTimestampMs = 999L))
		val reloadedBad = cfgMgr.load()
		assertTrue(reloadedBad.savedStrapOffsets.isEmpty())
		assertEquals(0L, reloadedBad.savedStrapTimestampMs)
	}

	@Test
	fun testP0_4_PhysicsProportionsCalibratorBoutSegmentationOnReal230708WalkAndSquats() {
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		// 595..740 s includes standing, 2 Ski squats, AND walking across the room!
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 595.0, 740.0, stride = 6) // ~27 Hz
		val (hpm, _, _) = makeSkeleton(NIKKI_OFFSETS)
		val propCal = PhysicsProportionsCalibrator()
		propCal.startCapture()

		for (k in sl.t.indices) {
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			propCal.addDirectSample(
				tS = sl.t[k] - sl.t[0],
				phX = sl.pHmd[k].x.toDouble(),
				phY = sl.pHmd[k].y.toDouble(),
				phZ = sl.pHmd[k].z.toDouble(),
				qH = sl.qHmd[k],
				qHip = qArr[0],
				qWaist = qArr[1],
				qChest = qArr[2],
				qLTh = qArr[3],
				qRTh = qArr[4],
				qLSh = qArr[5],
				qRSh = qArr[6],
			)
		}

		val res = propCal.stopAndSolve(hpm, yFloorM = 0.5518)
		val uLegCm = (res.proposedMeters[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
		val lLegCm = (res.proposedMeters[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
		println(
			"[Session10 P0#4 Proportions] ok=${res.ok}, hmdH=${"%.2f".format(res.hmdHeightCm)} cm, " +
				"uLeg=${"%.2f".format(uLegCm)} cm, lLeg=${"%.2f".format(lLegCm)} cm, " +
				"slide=${"%.2f".format(res.footSlideOldCm)} -> ${"%.2f".format(res.footSlideNewCm)} cm",
		)

		assertTrue(res.ok, "Proportions solve failed: ${res.message}")
		assertTrue(res.hmdHeightCm in 161.0..167.0, "Expected hmdHeight ~164.7 cm, got ${res.hmdHeightCm} cm")
		// v2 drops v1's yFloorM pin and heavy 250.0 prior so floor errors never corrupt legs; on 230708 un-remounted imu_adj_rot this gives ~38.6 cm (vs ~39.7 cm with raw smart mounting)
		assertTrue(uLegCm in 38.0..45.0, "Expected upperLegLength ~38.5-42.5 cm (not railed!), got $uLegCm cm")
		assertTrue(res.footSlideOldCm < 4.0, "Per-bout footSlideOldCm should be < 4 cm (was 65 cm!), got ${res.footSlideOldCm} cm")
		assertTrue(res.footSlideNewCm < 3.0, "Per-bout footSlideNewCm should be < 3 cm (was 65 cm!), got ${res.footSlideNewCm} cm")
	}

	@Test
	fun testP1_5_KneelingUprightGateRejects230708KneelingWhilePreservingWalking() {
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		// 160..225 s = walking & side-steps (upright), 228..304 s = upright kneeling (horizontal shins!)
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 160.0, 304.0, stride = 3)
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val phD = DoubleArray(3)
		var last5 = -1e9
		var last25 = -1e9
		var walkUpFrac = -1.0
		var kneelUpFrac = -1.0
		var kneelState = ""
		var maxAbsDeltaDuringKneel = 0.0

		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sl.pHmd[k]
			val qh = sl.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			strap.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], phD)
			val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sl.t[k]
			val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sl.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)

			if (walkUpFrac < 0.0 && sl.t[k] >= 222.0) {
				walkUpFrac = ah.runInferenceCycleOnce().uprightFrac
			}
			if (kneelUpFrac < 0.0 && sl.t[k] >= 295.0) {
				val snap = ah.runInferenceCycleOnce()
				kneelUpFrac = snap.uprightFrac
				kneelState = snap.state
				for (i in 0 until 9) {
					maxAbsDeltaDuringKneel = max(maxAbsDeltaDuringKneel, abs(snap.targetSafeDeg[i] - snap.appliedYawDeg[i]))
				}
			}
		}

		println(
			"[Session10 P1#5 KneelingGate] walkUpFrac=${"%.3f".format(walkUpFrac)}, " +
				"kneelUpFrac=${"%.3f".format(kneelUpFrac)} (state=$kneelState, maxHoldDelta=${"%.3f".format(maxAbsDeltaDuringKneel)} deg)",
		)
		assertTrue(walkUpFrac >= 0.85, "Walking upright recall dropped: $walkUpFrac")
		assertTrue(kneelUpFrac < 0.05, "Kneeling false-pass must be ~0.0% (got $kneelUpFrac)")
		assertEquals("PAUSED_POSTURE", kneelState)
		assertTrue(
			maxAbsDeltaDuringKneel <= 0.05,
			"PAUSED_POSTURE HOLD must freeze applied yaw with zero pull/slew during kneeling (got $maxAbsDeltaDuringKneel deg)",
		)
	}

	@Test
	fun testP1_6_ContinuousMountGentleWalkMermaidOnReal230708CleanAndBow25() {
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		// 603..735 s: standing (603..630) + 2 Ski squats (633..655) + gentle walk with sideways looks (655..735)!
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 603.0, 735.0, stride = 3)

		// Also train OnlineTrackerPositionEstimator on early walking (0..225 s) to get real learned uHat!
		val earlySl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 0.0, 225.0, stride = 3)
		val (_, skel, _) = makeSkeleton(NIKKI_OFFSETS)
		val learnedStrap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val phD = DoubleArray(3)
		for (k in 1 until earlySl.t.size) {
			val dt = (earlySl.t[k] - earlySl.t[k - 1]).coerceIn(0.002, 0.10)
			phD[0] = earlySl.pHmd[k].x.toDouble()
			phD[1] = earlySl.pHmd[k].y.toDouble()
			phD[2] = earlySl.pHmd[k].z.toDouble()
			learnedStrap.stepDirect(dt, earlySl.aWorldAll[k], earlySl.rAdjAll[k], phD)
		}
		learnedStrap.solveAndCheckGreen(earlySl.t.last() - earlySl.t.first())
		val uLearned = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { learnedStrap.copyEdgeU(e, it) } }
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { learnedStrap.copyEdgePrior(e, it) } }

		fun runTrial(injectBowDeg: Double, uPriors: Array<DoubleArray>, usingLearnedU: Boolean): ContinuousMountingCalibrator.SolveOutcome {
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			val t0 = sl.t[0]
			for (i in sl.t.indices) {
				var qRawUse = sl.qRawFlat[i]
				// Inject synthetic +-bow-legged thigh/shin twist ONLY during squat (631..656 s), keeping walk clean!
				if (injectBowDeg != 0.0 && sl.t[i] in 631.0..656.0) {
					qRawUse = applyYawToFlatQuat(qRawUse, 3, +injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 5, +injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 4, -injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 6, -injectBowDeg)
				}
				cal.ingestDirectSample(
					tSec = sl.t[i] - t0,
					connectedMask = 511,
					qRaw9x4 = qRawUse,
					aRaw9x3 = sl.aRawFlat[i],
					hmdPos3 = floatArrayOf(sl.pHmd[i].x, sl.pHmd[i].y, sl.pHmd[i].z),
					hmdRot4 = floatArrayOf(sl.qHmd[i].x, sl.qHmd[i].y, sl.qHmd[i].z, sl.qHmd[i].w),
				)
			}
			return cal.stopAndSolve(uPriors, usingLearnedU = usingLearnedU)
		}

		// A. Unlearned uNom fallback (relaxed meanLegR >= 0.75 when wswValid corroborates)
		val cleanNom = runTrial(0.0, uNom, usingLearnedU = false)
		val bowNom = runTrial(25.0, uNom, usingLearnedU = false)

		// B. Learned uHat (strict meanLegR >= 0.85)
		val cleanLearn = runTrial(0.0, uLearned, usingLearnedU = true)
		val bowLearn = runTrial(25.0, uLearned, usingLearnedU = true)

		fun legsMaeVsCleanDeg(clean: ContinuousMountingCalibrator.SolveOutcome, test: ContinuousMountingCalibrator.SolveOutcome): Double {
			var sum = 0.0
			for (k in intArrayOf(3, 4, 5, 6)) {
				sum += abs(AutoHeadingRecovery.wrapDeg((test.phiRad[k] - clean.phiRad[k]) * RAD_TO_DEG))
			}
			return sum / 4.0
		}

		val cleanNomMaxDelta = intArrayOf(3, 4, 5, 6).maxOf { abs(cleanNom.mermaidDeltaDeg[it]) }
		val cleanLearnMaxDelta = intArrayOf(3, 4, 5, 6).maxOf { abs(cleanLearn.mermaidDeltaDeg[it]) }
		val bowNomFixed = intArrayOf(3, 4, 5, 6).count { abs(bowNom.mermaidDeltaDeg[it]) > 10.0 }
		val bowLearnFixed = intArrayOf(3, 4, 5, 6).count { abs(bowLearn.mermaidDeltaDeg[it]) > 10.0 }
		val bowNomMae = legsMaeVsCleanDeg(cleanNom, bowNom)
		val bowLearnMae = legsMaeVsCleanDeg(cleanLearn, bowLearn)

		println(
			"[Session10 P1#6 Mermaid] uNom: cleanMaxDelta=${"%.2f".format(cleanNomMaxDelta)} deg, " +
				"bow25 fixed=$bowNomFixed/4 (post-Mermaid legs MAE vs clean=${"%.2f".format(bowNomMae)} deg, deltas=${intArrayOf(3, 4, 5, 6).joinToString { "%.1f".format(bowNom.mermaidDeltaDeg[it]) }}) | " +
				"uLearned: cleanMaxDelta=${"%.2f".format(cleanLearnMaxDelta)} deg, " +
				"bow25 fixed=$bowLearnFixed/4 (post-Mermaid legs MAE vs clean=${"%.2f".format(bowLearnMae)} deg, deltas=${intArrayOf(3, 4, 5, 6).joinToString { "%.1f".format(bowLearn.mermaidDeltaDeg[it]) }})",
		)

		assertEquals(0.0, cleanNomMaxDelta, 0.01, "Clean gentle walk (uNom) must have 0.00 deg false Mermaid!")
		assertEquals(0.0, cleanLearnMaxDelta, 0.01, "Clean gentle walk (uLearned) must have 0.00 deg false Mermaid!")
		assertEquals(4, bowNomFixed, "uNom fallback must recover all 4/4 bow-legged legs on gentle walk!")
		assertEquals(4, bowLearnFixed, "uLearned must recover all 4/4 bow-legged legs on gentle walk!")
		assertTrue(bowNomMae < 5.0, "uNom bow-25 post-Mermaid legs MAE should be < 5 deg, got $bowNomMae deg")
		assertTrue(bowLearnMae < 5.0, "uLearned bow-25 post-Mermaid legs MAE should be < 5 deg, got $bowLearnMae deg")
	}

	@Test
	fun testSession11_BugA2b_WeakInfoSvf4VetoBlocksDuckFootRShinOn032604() {
		// 1. Direct unit test matching exact 032604 [4063.7..4081.2 s] signature:
		//    svfBandOk=true, inf[R_SHIN]=205 (valid >= 180, wAcc=0.025 < 0.18), svf6=-25.0 deg vs oriZf6=+16.4 deg!
		val oriDuck = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 6) 16.8 else 0.0 },
			corZfirmDeg = DoubleArray(9) { if (it == 6) 16.4 else 0.0 },
			maskZfirm = BooleanArray(9) { it == 6 },
			relSigDeg = DoubleArray(8) { 2.5 },
			roomSigDeg = 2.5,
		)
		val svfWeakOppose = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 6) -25.0 else 0.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 6) 205.0 else 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.72,
			meanEdgeR = 0.91,
			tstAcRms = 0.24,
		)
		val resDirect = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfWeakOppose,
			ori = oriDuck,
			upFrac = 0.72,
			calAcRms = 0.45,
			tstAcRms = 0.24,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
		)
		assertEquals(
			0.0,
			resDirect.fusSafeDeg[6],
			0.0,
			"BUG-A2b: weak-info accValidK (inf=205) opposing oriZf (+16.4 vs -25.0) MUST output exact 0.00 deg!",
		)

		// Even on a later cycle with svfBandOk=true and inf6=100 (<180), recentSvfVeto[6]=true MUST still hold 0.00 deg!
		val svfLowInf = svfWeakOppose.copy(
			nodeInfo = DoubleArray(9) { if (it == 6) 100.0 else 500.0 },
		)
		val resVetoed = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfLowInf,
			ori = oriDuck,
			upFrac = 0.72,
			calAcRms = 0.45,
			tstAcRms = 0.24,
			calLocked = true,
			recentSvfVeto = BooleanArray(9) { it == 6 },
		)
		assertEquals(
			0.0,
			resVetoed.fusSafeDeg[6],
			0.0,
			"BUG-A2b: recentSvfVeto[6] MUST block uncorroborated TinyOri pull even when svfBandOk=true!",
		)

		// 2. Real Session 11 (rec_2026-11-24_032604.slimebin) post-rc=3 replay (3778..4086 s):
		//    [3780..3810 s] locks active upright cal baseline -> stand/perch -> stand->sit [4063..4082 s]!
		assumeTrue(REAL_SLIMEBIN_032604.exists(), "Local recording not present: ${REAL_SLIMEBIN_032604.path}")
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_032604, 3778.0, 4086.0, stride = 3)
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val phD = DoubleArray(3)
		var last5 = -1e9
		var last25 = -1e9
		var nextInferT = 3781.5
		var maxRShinTgt4067 = 0.0
		var maxRShinApp4063 = 0.0
		var checks4067 = 0

		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sl.pHmd[k]
			val qh = sl.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			strap.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], phD)
			val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sl.t[k]
			val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sl.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)

			if (sl.t[k] >= nextInferT) {
				nextInferT += 3.5
				val snap = ah.runInferenceCycleOnce()
				if (sl.t[k] in 4063.0..4085.0) {
					maxRShinApp4063 = max(maxRShinApp4063, abs(snap.appliedYawDeg[6]))
				}
				if (sl.t[k] in 4067.0..4085.0) {
					maxRShinTgt4067 = max(maxRShinTgt4067, abs(snap.targetSafeDeg[6]))
					checks4067++
				}
			}
		}

		println(
			"[Session11 BUG-A2b 032604] 4067..4085s checks=$checks4067, " +
				"maxRShinTgt4067=${"%.2f".format(maxRShinTgt4067)} deg (was +16.4..+15.3), " +
				"maxRShinApp4063=${"%.2f".format(maxRShinApp4063)} deg (was +10.5)",
		)
		assertTrue(checks4067 >= 5)
		assertEquals(
			0.0,
			maxRShinTgt4067,
			0.01,
			"BUG-A2b regression on 032604 4067..4085s: R_SHIN target leaked $maxRShinTgt4067 deg!",
		)
		assertTrue(
			maxRShinApp4063 < 2.5,
			"BUG-A2b applied R_SHIN during 4063..4085s should be < 2.5 deg (was +10.5 deg), got $maxRShinApp4063 deg",
		)
	}

	@Test
	fun testSession11_BugA6_PostSitFastRecoveryAndBurstSlewOn230708Rc9() {
		// 1. Direct fusion unit test: high-info SVF4 (inf=540 >= 450, ka=+19.5 >= 15) vs sitting-polluted TinyOri
		val oriStaleSit = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = DoubleArray(9) { if (it == 3) -4.8 else 0.0 },
			corZfirmDeg = DoubleArray(9) { 0.0 },
			maskZfirm = BooleanArray(9) { false },
			relSigDeg = DoubleArray(8) { 5.0 },
			roomSigDeg = 5.0,
		)
		val svfStrongPostSit = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 3) 19.5 else 0.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 3) 540.0 else 300.0 },
			chInfo = 300.0,
			uprightFrac = 0.65,
			meanEdgeR = 0.92,
			tstAcRms = 0.48,
		)
		// Right after standing up (timeSinceUprightS=25s <= 60s): BUG-A6 rescue emits +19.5 deg!
		val resPostSit = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfStrongPostSit,
			ori = oriStaleSit,
			upFrac = 0.65,
			calAcRms = 0.45,
			tstAcRms = 0.48,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			timeSinceUprightS = 25.0,
		)
		assertEquals(19.5, resPostSit.fusSafeDeg[3], 1e-6, "BUG-A6 post-sit rescue MUST emit high-info SVF4 (+19.5 deg)!")

		// During steady-state upright play (timeSinceUprightS=999s > 60s): stays 0.00 deg (zero regression!)
		val resSteady = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svfStrongPostSit,
			ori = oriStaleSit,
			upFrac = 0.65,
			calAcRms = 0.45,
			tstAcRms = 0.48,
			calLocked = true,
			recentSvfVeto = BooleanArray(9),
			timeSinceUprightS = 999.0,
		)
		assertEquals(0.0, resSteady.fusSafeDeg[3], 0.0, "Steady-state upright (>60s) must NOT bypass TinyOri!")

		// Steady-state MHE slew check: NEVER exceeds 0.5 deg/s when not in post-sit burst!
		val ahSlew = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ahSlew.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		ahSlew.stepMheDtForTest(1.0)
		assertTrue(
			ahSlew.getAppliedYawDegCopy()[0] <= 0.5001,
			"Normal steady-state MHE slew MUST stay <= 0.5 deg/s, got ${ahSlew.getAppliedYawDegCopy()[0]}",
		)

		// 2. Real Session 10 (rec_2026-11-23_230708.slimebin) post-1hr-sit rc=9 (stand 6128..6168 s):
		//    Train OnlineTrackerPositionEstimator on upright early walking (530..640 s, matching live GREEN state),
		//    lock active upright cal baseline on [5605..5652 s] (running 3.5 s worker cycles just like live),
		//    then stream late chair sit (5990..6128 s) -> stand-up & walk (6128..6168.5 s)!
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		val trainSlice = loadSlimebinSlice(REAL_SLIMEBIN_230708, 530.0, 640.0, stride = 3)
		val sitStandSlice = loadSlimebinSlice(REAL_SLIMEBIN_230708, 5990.0, 6168.5, stride = 3)
		val trueRc9Deg = doubleArrayOf(+0.28, -2.73, +0.29, +13.49, -1.02, +4.59, -0.15, +6.51, -1.72)
		val zeroRoomMae = trueRc9Deg.map { abs(it) }.average() // 3.42 deg

		val (_, skel, _) = makeSkeleton(NIKKI_OFFSETS)
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val phD = DoubleArray(3)
		for (k in 1 until trainSlice.t.size) {
			val dt = (trainSlice.t[k] - trainSlice.t[k - 1]).coerceIn(0.002, 0.10)
			phD[0] = trainSlice.pHmd[k].x.toDouble()
			phD[1] = trainSlice.pHmd[k].y.toDouble()
			phD[2] = trainSlice.pHmd[k].z.toDouble()
			strap.stepDirect(dt, trainSlice.aWorldAll[k], trainSlice.rAdjAll[k], phD)
		}
		strap.solveAndCheckGreen(trainSlice.t.last() - trainSlice.t.first())
		strap.onYawReset()

		val ah = AutoHeadingRecovery(strap)
		var last5 = -1e9
		var last25 = -1e9
		var nextCalInfer = 5625.0

		// Feed active cal window [5609.5..5652 s] (strictly post-rc=8!) at 3.5 s worker cadence so baseline b0 locks cleanly
		val calSlicePostRc8 = loadSlimebinSlice(REAL_SLIMEBIN_230708, 5609.5, 5652.0, stride = 3)
		for (k in 1 until calSlicePostRc8.t.size) {
			val dt = (calSlicePostRc8.t[k] - calSlicePostRc8.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = calSlicePostRc8.pHmd[k]
			val qh = calSlicePostRc8.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(calSlicePostRc8.qAdjFlat[k])
			strap.stepDirect(dt, calSlicePostRc8.aWorldAll[k], calSlicePostRc8.rAdjAll[k], phD)
			val push5 = (calSlicePostRc8.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = calSlicePostRc8.t[k]
			val push25 = (calSlicePostRc8.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = calSlicePostRc8.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, calSlicePostRc8.pLHand[k], calSlicePostRc8.qLHand[k], calSlicePostRc8.pRHand[k], calSlicePostRc8.qRHand[k], push5, push25, dt)
			if (calSlicePostRc8.t[k] >= nextCalInfer) {
				nextCalInfer += 3.5
				ah.runInferenceCycleOnce()
			}
		}
		val calSnap = ah.runInferenceCycleOnce()
		println("[Session11 BUG-A6 cal] state=${calSnap.state}, up=${"%.2f".format(calSnap.uprightFrac)}, svfOk=${calSnap.svfBandOk}, yStand=${"%.2f".format(calSnap.standingHmdY)}, calInf2=${"%.1f".format(ah.getCalEdgeInfoForTest()[2])}")

		// Now stream late chair sitting (5990..6128 s) -> stand-up & walk (6128..6168.5 s) at 3.5 s worker cadence
		strap.onYawReset() // clear SVF filter jump across time gap (keeps learned uHat & calLocked intact!)
		last5 = -1e9
		last25 = -1e9
		var nextInferT = 6020.0
		var minRoomMae = zeroRoomMae
		var finalRoomMae = zeroRoomMae
		var peakLThApp = 0.0
		var peakLThTgt = 0.0

		for (k in 1 until sitStandSlice.t.size) {
			val dt = (sitStandSlice.t[k] - sitStandSlice.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sitStandSlice.pHmd[k]
			val qh = sitStandSlice.qHmd[k]
			phD[0] = ph.x.toDouble()
			phD[1] = ph.y.toDouble()
			phD[2] = ph.z.toDouble()
			val qArr = flatToQuatArray(sitStandSlice.qAdjFlat[k])
			strap.stepDirect(dt, sitStandSlice.aWorldAll[k], sitStandSlice.rAdjAll[k], phD)
			val push5 = (sitStandSlice.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sitStandSlice.t[k]
			val push25 = (sitStandSlice.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sitStandSlice.t[k]
			ah.ingestDirect5HzAnd25Hz(qArr, ph, qh, sitStandSlice.pLHand[k], sitStandSlice.qLHand[k], sitStandSlice.pRHand[k], sitStandSlice.qRHand[k], push5, push25, dt)

			if (sitStandSlice.t[k] >= nextInferT) {
				nextInferT += 3.5
				val snap = ah.runInferenceCycleOnce()
				if (sitStandSlice.t[k] >= 6128.0) {
					var mae = 0.0
					for (j in 0 until 9) {
						mae += abs(AutoHeadingRecovery.wrapDeg(trueRc9Deg[j] - snap.appliedYawDeg[j]))
					}
					mae /= 9.0
					if (mae < minRoomMae) minRoomMae = mae
					finalRoomMae = mae
					peakLThApp = max(peakLThApp, snap.appliedYawDeg[3])
					peakLThTgt = max(peakLThTgt, snap.targetSafeDeg[3])
				}
			}
		}

		val pctDrop = 100.0 * (zeroRoomMae - minRoomMae) / zeroRoomMae
		println(
			"[Session11 BUG-A6 230708 rc=9] zeroMAE=${"%.2f".format(zeroRoomMae)} -> minMAE=${"%.2f".format(minRoomMae)} " +
				"(final=${"%.2f".format(finalRoomMae)} deg, drop=${"%.1f".format(pctDrop)}%), " +
				"L_TH peakTgt=${"%.1f".format(peakLThTgt)} deg, peakApp=${"%.1f".format(peakLThApp)} deg",
		)

		assertTrue(peakLThTgt >= 14.0, "BUG-A6 must rescue L_TH drift target (got $peakLThTgt deg; 0e3c3c68 was 0.0 deg!)")
		assertTrue(peakLThApp >= 8.0, "Post-sit burst slew must rapidly apply L_TH recovery (got $peakLThApp deg)")
		assertTrue(
			minRoomMae < 2.55,
			"Expected Room MAE to drop sharply below 2.55 deg vs 3.42 deg baseline (got $minRoomMae deg)",
		)
	}
}

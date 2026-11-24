package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.OnlineStrapSelfID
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
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class OnlineStrapSelfIdTest {

	companion object {
		val REAL_SLIMEBIN_105837 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_105837.slimebin",
		)
	}

	@Test
	fun testWorldHeadingFixExactAfterResets() {
		val tracker = Tracker(
			device = null,
			id = 1,
			name = "test-chest",
			trackerPosition = TrackerPosition.CHEST,
			hasRotation = true,
			hasAcceleration = true,
			allowReset = true,
			allowMounting = true,
		)
		tracker.status = TrackerStatus.OK

		// Arbitrary raw sensor orientation + local linear acceleration
		val qRaw0 = EulerAngles(EulerOrder.YZX, 0.25f, 1.35f, -0.18f).toQuaternion().unit()
		tracker.setRotation(qRaw0)
		val qRef = EulerAngles(EulerOrder.YZX, 0f, -0.7f, 0f).toQuaternion().unit()
		tracker.resetsHandler.resetFull(qRef)
		// Apply mounting reset at a bent pose + subsequent yaw reset
		val qMountPose = EulerAngles(EulerOrder.YZX, 0.55f, 1.35f, -0.12f).toQuaternion().unit()
		tracker.setRotation(qMountPose)
		tracker.resetsHandler.resetMounting(qRef)
		val qYawRef = EulerAngles(EulerOrder.YZX, 0f, 0.42f, 0f).toQuaternion().unit()
		tracker.resetsHandler.resetYaw(qYawRef)

		// Now rotate sensor by world-frame angular velocity omega_raw = [0.6, 0.3, -0.8] rad/s
		val dt = 0.01f
		val wRaw = Vector3(0.6f, 0.3f, -0.8f)
		val dqWorld = Quaternion.fromRotationVector(wRaw * dt)
		val qRaw1 = (dqWorld * qMountPose).unit()
		val qAdj0 = tracker.resetsHandler.getReferenceAdjustedDriftRotationFrom(qMountPose)
		val qAdj1 = tracker.resetsHandler.getReferenceAdjustedDriftRotationFrom(qRaw1)

		// Algebraically: R_adj = L * R_raw * B => dR_adj_world = qAdj1 * qAdj0.inv() == L * dqWorld * L.inv()
		val L = tracker.resetsHandler.getWorldHeadingFix()
		val dAdjExpected = (L * dqWorld * L.inv()).unit()
		val dAdjActual = (qAdj1 * qAdj0.inv()).unit()
		val dot = abs(
			dAdjExpected.x *
				dAdjActual.x +
				dAdjExpected.y *
				dAdjActual.y +
				dAdjExpected.z *
				dAdjActual.z +
				dAdjExpected.w *
				dAdjActual.w,
		)
		assertTrue(dot > 0.999999f, "getWorldHeadingFix() mismatch after full+mounting+yaw resets: dot=$dot")

		// Verify getWorldAdjustedAccel rotates raw IMU world accel into SteamVR world frame
		val aLocal = Vector3(1.5f, -0.4f, 2.2f)
		val aRawWorld = qRaw1.sandwich(aLocal)
		val aWorld = tracker.resetsHandler.getWorldAdjustedAccel(aRawWorld)
		val aExpected = (L * qRaw1).sandwich(aLocal)
		assertEquals(aExpected.x, aWorld.x, 1e-5f)
		assertEquals(aExpected.y, aWorld.y, 1e-5f)
		assertEquals(aExpected.z, aWorld.z, 1e-5f)
	}

	@Test
	fun testStationaryZeroFalseGreenAndSyntheticRecovery(@TempDir tmpDir: Path) {
		val id = OnlineStrapSelfID()
		val aZero = DoubleArray(27)
		val rIdent = DoubleArray(81)
		for (i in 0 until 9) {
			rIdent[i * 9 + 0] = 1.0
			rIdent[i * 9 + 4] = 1.0
			rIdent[i * 9 + 8] = 1.0
		}
		// 120 seconds of stationary frames with tiny sensor noise -> MUST yield 0/8 GREEN!
		val dt = 0.02
		var rng = 123456789L
		fun nextNoise(scale: Double): Double {
			rng = (rng * 6364136223846793005L + 1442695040888963407L)
			val u = ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) * 2.0 - 1.0
			return u * scale
		}
		for (step in 0 until 6000) {
			for (k in 0 until 27) aZero[k] = nextNoise(0.03)
			id.stepDirect(dt, aZero, rIdent)
		}
		val snap = id.solveAndCheckGreen(120.0)
		assertEquals(0, snap.nGreen, "Stationary stream MUST produce 0/8 false-green edges")
		assertFalse(snap.allGreen)
		for (e in snap.edges) {
			assertTrue(e.minEig < 1.0, "Stationary minEig should be ~0, got ${e.minEig}")
		}

		// Config persistence roundtrip
		val cfgMgr = IkHeadingConfigManager(tmpDir.resolve("ik_heading_config.yml"))
		val offsets = id.exportOffsetsMap()
		cfgMgr.update {
			it.savedStrapOffsets = LinkedHashMap(offsets)
			it.savedStrapTimestampMs = 42L
		}
		val cfgMgr2 = IkHeadingConfigManager(tmpDir.resolve("ik_heading_config.yml"))
		val loaded = cfgMgr2.load()
		assertEquals(8, loaded.savedStrapOffsets.size)
		assertEquals(42L, loaded.savedStrapTimestampMs)
		assertTrue(id.loadWarmStart(loaded.savedStrapOffsets))
		assertTrue(id.warmStarted)
		id.resetCold()
		assertFalse(id.warmStarted)
		assertEquals(0, id.nGreenEdges())
	}

	@Test
	fun testRealSession105837ClosureAndGreenConvergence() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")

		val bytes = REAL_SLIMEBIN_105837.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val recBytes = 776
		val nFrames = (bytes.size - 32) / recBytes
		assertTrue(nFrames > 20000)

		// Load post-mounting-reset frames (resetCounter >= 2)
		val tList = ArrayList<Double>(nFrames)
		val rcList = ArrayList<Int>(nFrames)
		val qRawList = ArrayList<FloatArray>(nFrames)
		val qAdjList = ArrayList<FloatArray>(nFrames)
		val aRawList = ArrayList<FloatArray>(nFrames)
		val phList = ArrayList<DoubleArray>(nFrames)

		for (f in 0 until nFrames) {
			val base = 32 + f * recBytes
			val monoNs = bb.getLong(base)
			val rc = bb.getInt(base + 20)
			if (rc < 2) continue
			tList.add(monoNs * 1e-9)
			rcList.add(rc)
			phList.add(
				doubleArrayOf(
					bb.getFloat(base + 24).toDouble(),
					bb.getFloat(base + 28).toDouble(),
					bb.getFloat(base + 32).toDouble(),
				),
			)
			val qr = FloatArray(36)
			val qa = FloatArray(36)
			val ar = FloatArray(27)
			for (j in 0 until 9) {
				val iOff = base + 120 + j * 48
				qr[j * 4 + 0] = bb.getFloat(iOff + 0)
				qr[j * 4 + 1] = bb.getFloat(iOff + 4)
				qr[j * 4 + 2] = bb.getFloat(iOff + 8)
				qr[j * 4 + 3] = bb.getFloat(iOff + 12)
				qa[j * 4 + 0] = bb.getFloat(iOff + 16)
				qa[j * 4 + 1] = bb.getFloat(iOff + 20)
				qa[j * 4 + 2] = bb.getFloat(iOff + 24)
				qa[j * 4 + 3] = bb.getFloat(iOff + 28)
				ar[j * 3 + 0] = bb.getFloat(iOff + 32)
				ar[j * 3 + 1] = bb.getFloat(iOff + 36)
				ar[j * 3 + 2] = bb.getFloat(iOff + 40)
			}
			qRawList.add(qr)
			qAdjList.add(qa)
			aRawList.add(ar)
		}

		// Recover per-rc pure-Y yaw alignment psi matching TrackerResetsHandler.getWorldHeadingFix()
		val n = tList.size
		val rAdjAll = Array(n) { i ->
			val r = DoubleArray(81)
			val qa = qAdjList[i]
			for (j in 0 until 9) {
				OnlineStrapSelfID.quatToRowMajor3x3(
					Quaternion(qa[j * 4 + 3], qa[j * 4 + 0], qa[j * 4 + 1], qa[j * 4 + 2]),
					r,
					j * 9,
				)
			}
			r
		}
		val rRawAll = Array(n) { i ->
			val r = DoubleArray(81)
			val qr = qRawList[i]
			for (j in 0 until 9) {
				OnlineStrapSelfID.quatToRowMajor3x3(
					Quaternion(qr[j * 4 + 3], qr[j * 4 + 0], qr[j * 4 + 1], qr[j * 4 + 2]),
					r,
					j * 9,
				)
			}
			r
		}
		val aWorldAll = Array(n) { DoubleArray(27) }
		val uniqueRcs = rcList.distinct()
		for (segRc in uniqueRcs) {
			val ix = rcList.indices.filter { rcList[it] == segRc }
			if (ix.size < 20) continue
			for (j in 0 until 9) {
				var cNum = 0.0
				var sNum = 0.0
				var k = 3
				while (k < ix.size) {
					val i0 = ix[k - 3]
					val i1 = ix[k]
					val rr0 = rRawAll[i0]
					val rr1 = rRawAll[i1]
					val ra0 = rAdjAll[i0]
					val ra1 = rAdjAll[i1]
					val o = j * 9
					val wrx = 0.5 * ((rr1[o + 6] * rr0[o + 3] + rr1[o + 7] * rr0[o + 4] + rr1[o + 8] * rr0[o + 5]) - (rr1[o + 3] * rr0[o + 6] + rr1[o + 4] * rr0[o + 7] + rr1[o + 5] * rr0[o + 8]))
					val wrz = 0.5 * ((rr1[o + 3] * rr0[o + 0] + rr1[o + 4] * rr0[o + 1] + rr1[o + 5] * rr0[o + 2]) - (rr1[o + 0] * rr0[o + 3] + rr1[o + 1] * rr0[o + 4] + rr1[o + 2] * rr0[o + 5]))
					val wax = 0.5 * ((ra1[o + 6] * ra0[o + 3] + ra1[o + 7] * ra0[o + 4] + ra1[o + 8] * ra0[o + 5]) - (ra1[o + 3] * ra0[o + 6] + ra1[o + 4] * ra0[o + 7] + ra1[o + 5] * ra0[o + 8]))
					val waz = 0.5 * ((ra1[o + 3] * ra0[o + 0] + ra1[o + 4] * ra0[o + 1] + ra1[o + 5] * ra0[o + 2]) - (ra1[o + 0] * ra0[o + 3] + ra1[o + 1] * ra0[o + 4] + ra1[o + 2] * ra0[o + 5]))
					cNum += wrx * wax + wrz * waz
					sNum += wrz * wax - wrx * waz
					k += 3
				}
				val psi = atan2(sNum, cNum)
				val cp = cos(psi)
				val sp = sin(psi)
				for (idx in ix) {
					val ar = aRawList[idx]
					val ax = ar[j * 3 + 0].toDouble()
					val ay = ar[j * 3 + 1].toDouble()
					val az = ar[j * 3 + 2].toDouble()
					aWorldAll[idx][j * 3 + 0] = cp * ax + sp * az
					aWorldAll[idx][j * 3 + 1] = ay
					aWorldAll[idx][j * 3 + 2] = -sp * ax + cp * az
				}
			}
		}

		// Train on first half, validate transport closure drop on disjoint second half!
		val mid = n / 2
		val strap = OnlineStrapSelfID()
		val tStartCpu = System.nanoTime()
		for (i in 1 until mid) {
			if (rcList[i] != rcList[i - 1]) strap.onYawReset()
			val dt = tList[i] - tList[i - 1]
			strap.stepDirect(dt, aWorldAll[i], rAdjAll[i], phList[i])
		}
		val stepUs = (System.nanoTime() - tStartCpu) / 1000.0 / (mid - 1)
		val midSnap = strap.solveAndCheckGreen(tList[mid - 1] - tList[0])

		// Continue through full session and measure validation closure on second half using first-half solved uHat!
		val uHalf = Array(8) { DoubleArray(6).also { midSnap.edges[it.size - 6] } }
		for (e in 0 until 8) strap.copyEdgeU(e, uHalf[e])

		val sumR0 = DoubleArray(8)
		val sumR1 = DoubleArray(8)
		var valCount = 0
		for (i in mid until n) {
			if (rcList[i] != rcList[i - 1]) strap.onYawReset()
			val dt = tList[i] - tList[i - 1]
			val ok = strap.stepDirect(dt, aWorldAll[i], rAdjAll[i], phList[i])
			if (ok) {
				for (ed in OnlineStrapSelfID.EDGES) {
					val u = uHalf[ed.index]
					for (row in 0 until 3) {
						val y = strap.aF[ed.child * 3 + row] - strap.aF[ed.parent * 3 + row]
						val pRow = ed.parent * 9 + row * 3
						val cRow = ed.child * 9 + row * 3
						val pred = (strap.kF[pRow] * u[0] + strap.kF[pRow + 1] * u[1] + strap.kF[pRow + 2] * u[2]) -
							(strap.kF[cRow] * u[3] + strap.kF[cRow + 1] * u[4] + strap.kF[cRow + 2] * u[5])
						sumR0[ed.index] += y * y
						val err = y - pred
						sumR1[ed.index] += err * err
					}
				}
				valCount++
			}
		}
		val fullSnap = strap.solveAndCheckGreen(tList[n - 1] - tList[0])
		var meanDrop = 0.0
		for (e in 0 until 8) {
			val r0 = sqrt(sumR0[e] / valCount)
			val r1 = sqrt(sumR1[e] / valCount)
			meanDrop += 100.0 * (1.0 - r1 / r0)
		}
		meanDrop /= 8.0

		println(
			"[OnlineStrapSelfIdTest] 105837 real replay: mean_closure_drop=${"%.2f".format(meanDrop)}%, " +
				"nGreen=${fullSnap.nGreen}/8, cpu=${"%.3f".format(stepUs)} us/tick",
		)
		assertTrue(meanDrop > 60.0, "Expected >60% transport closure drop on 105837, got $meanDrop%")
		assertEquals(8, fullSnap.nGreen, "Expected all 8/8 edges GREEN by end of 105837, got ${fullSnap.nGreen}/8")
		assertTrue(stepUs < 100.0, "Expected < 100 us/tick CPU, got $stepUs us/tick")

		// Verify yaw reset preserves solved u_hat & GREEN flags!
		val uBefore = strap.exportOffsetsMap()
		strap.onYawReset()
		assertEquals(8, strap.nGreenEdges(), "Yaw reset MUST preserve GREEN edges")
		assertEquals(uBefore["HIP->L_TH"], strap.exportOffsetsMap()["HIP->L_TH"])
	}
}

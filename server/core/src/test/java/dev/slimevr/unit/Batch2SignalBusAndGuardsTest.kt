package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.K9Crit2Bank
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tier 1 (parallel-safe, 1 core / < 128 MB) unit tests for Kotlin Batch 2:
 *  - B2.2 + B2.4 partial: [FrontEndSignalBus]
 *  - B2.3: [PostureAndStandingState]
 *  - B2.7: Sibling `hasSeparateWaist` `status.sendData` disconnect/reconnect guards
 *  - B2.9: Rate-adaptive `K9Crit2Bank` (`< 63.6 Hz`) & `OTPE.stepDirect` `MAX_AGE_MS`
 *  - Standalone fallback safety when `sharedBus == null` / `sharedPosture == null`
 */
class Batch2SignalBusAndGuardsTest : Wave2ProtocolTestBase() {

	private fun make9TrackerRig(): Map<TrackerPosition, Tracker> {
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		map[TrackerPosition.HEAD] = makeHmd(0)
		map[TrackerPosition.HIP] = makePhysicalImu(1, TrackerPosition.HIP)
		map[TrackerPosition.WAIST] = makePhysicalImu(2, TrackerPosition.WAIST)
		map[TrackerPosition.CHEST] = makePhysicalImu(3, TrackerPosition.CHEST)
		map[TrackerPosition.LEFT_UPPER_LEG] = makePhysicalImu(4, TrackerPosition.LEFT_UPPER_LEG)
		map[TrackerPosition.RIGHT_UPPER_LEG] = makePhysicalImu(5, TrackerPosition.RIGHT_UPPER_LEG)
		map[TrackerPosition.LEFT_LOWER_LEG] = makePhysicalImu(6, TrackerPosition.LEFT_LOWER_LEG)
		map[TrackerPosition.RIGHT_LOWER_LEG] = makePhysicalImu(7, TrackerPosition.RIGHT_LOWER_LEG)
		map[TrackerPosition.LEFT_UPPER_ARM] = makePhysicalImu(8, TrackerPosition.LEFT_UPPER_ARM)
		map[TrackerPosition.RIGHT_UPPER_ARM] = makePhysicalImu(9, TrackerPosition.RIGHT_UPPER_ARM)
		return map
	}

	private fun setOmeMountDegForTest(ome: OnlineMountingEstimator, slot: Int, deg: Double) {
		val mHatF = OnlineMountingEstimator::class.java.getDeclaredField("mHat")
		mHatF.isAccessible = true
		(mHatF.get(ome) as DoubleArray)[slot] = deg * DEG_TO_RAD
		val cachedF = OnlineMountingEstimator::class.java.getDeclaredField("cachedMountRad")
		cachedF.isAccessible = true
		(cachedF.get(ome) as FloatArray)[slot] = Float.NaN
	}

	private fun readAhrOnlineAppliedYawDeg(ahr: AutoHeadingRecovery, slot: Int): Double {
		val f = AutoHeadingRecovery::class.java.getDeclaredField("onlineAppliedYawDeg")
		f.isAccessible = true
		return (f.get(ahr) as DoubleArray)[slot]
	}

	/**
	 * Invariant (B2.2+B2.4): FrontEndSignalBus matches exact 4-pole Crit4 closed-form within 1e-12
	 * over 10 s of 200 Hz synthetic 6-DOF + IMU sine/chirp motion, and hmdTurnOk gates 180 deg/s.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun frontEndSignalBusMatchesCrit4ReferenceAndOmegaGate() {
		val bus = FrontEndSignalBus()
		val headShift = 0.11
		val neckLen = 0.09
		bus.setHeadNeckOffsets(headShift, neckLen)

		val dt = 0.005
		val wc = 2.0 * PI * 3.0
		val wc2 = wc * wc
		val a = wc * dt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0

		// Independent reference 4-pole Crit4 state for HMD p_neck (3 ch) and slot 2 chest (12 ch)
		val refPhPrev = DoubleArray(3)
		val refPy1 = DoubleArray(3)
		val refPy2 = DoubleArray(3)
		val refPy3 = DoubleArray(3)
		val refPy4 = DoubleArray(3)
		val refChPrev = DoubleArray(12)
		val refCy1 = DoubleArray(12)
		val refCy2 = DoubleArray(12)
		val refCy3 = DoubleArray(12)
		val refCy4 = DoubleArray(12)
		val rHmdRef = DoubleArray(9)
		val pNeckRef = DoubleArray(3)

		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)

		var maxErrAh = 0.0
		var maxErrA = 0.0
		var maxErrK = 0.0
		var maxErrNeck = 0.0
		var seeded = false

		for (step in 0 until 2000) {
			val t = step * dt
			val yawRad = 0.4 * sin(2.0 * PI * 0.6 * t)
			val pitchRad = 0.25 * sin(2.0 * PI * 0.9 * t)
			val qh = eulerYzxDeg(pitchRad * RAD_TO_DEG, yawRad * RAD_TO_DEG, 0.0)
			qHmd[0] = qh.x.toDouble()
			qHmd[1] = qh.y.toDouble()
			qHmd[2] = qh.z.toDouble()
			qHmd[3] = qh.w.toDouble()
			pHmd[0] = 0.15 * sin(2.0 * PI * 0.8 * t)
			pHmd[1] = 1.65 + 0.08 * sin(2.0 * PI * 1.1 * t)
			pHmd[2] = 0.12 * cos(2.0 * PI * 0.7 * t)

			for (s in 0 until 9) {
				val qs = eulerYzxDeg(
					15.0 * sin(2.0 * PI * (0.7 + 0.05 * s) * t),
					10.0 * cos(2.0 * PI * 0.5 * t),
					5.0 * sin(2.0 * PI * 0.4 * t),
				)
				IkMath.quatToMat3(qs, rAdj, s * 9)
				aW[s * 3 + 0] = 1.4 * sin(2.0 * PI * (0.9 + 0.1 * s) * t)
				aW[s * 3 + 1] = 0.9 * cos(2.0 * PI * 1.2 * t)
				aW[s * 3 + 2] = 1.1 * sin(2.0 * PI * 1.5 * t)
			}

			bus.stepDirect(dt = dt, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, qHmd4 = qHmd)

			IkMath.quatToMat3(qHmd[0], qHmd[1], qHmd[2], qHmd[3], rHmdRef, 0)
			pNeckRef[0] = pHmd[0] + headShift * rHmdRef[2] - neckLen * rHmdRef[1]
			pNeckRef[1] = pHmd[1] + headShift * rHmdRef[5] - neckLen * rHmdRef[4]
			pNeckRef[2] = pHmd[2] + headShift * rHmdRef[8] - neckLen * rHmdRef[7]
			for (i in 0 until 3) {
				maxErrNeck = maxOf(maxErrNeck, abs(bus.pNeck[i] - pNeckRef[i]))
			}

			if (!seeded) {
				System.arraycopy(pNeckRef, 0, refPhPrev, 0, 3)
				System.arraycopy(pNeckRef, 0, refPy1, 0, 3)
				System.arraycopy(pNeckRef, 0, refPy2, 0, 3)
				System.arraycopy(pNeckRef, 0, refPy3, 0, 3)
				System.arraycopy(pNeckRef, 0, refPy4, 0, 3)
				for (i in 0 until 3) {
					val v = aW[2 * 3 + i]
					refChPrev[i] = v
					refCy1[i] = v
					refCy2[i] = v
					refCy3[i] = v
					refCy4[i] = v
				}
				for (m in 0 until 9) {
					val v = rAdj[2 * 9 + m]
					refChPrev[3 + m] = v
					refCy1[3 + m] = v
					refCy2[3 + m] = v
					refCy3[3 + m] = v
					refCy4[3 + m] = v
				}
				seeded = true
			} else {
				for (i in 0 until 3) {
					val u = 0.5 * (refPhPrev[i] + pNeckRef[i])
					refPhPrev[i] = pNeckRef[i]
					val e1 = refPy1[i] - u
					val e2 = refPy2[i] - u
					val e3 = refPy3[i] - u
					val e4 = refPy4[i] - u
					refPy1[i] = u + e * e1
					refPy2[i] = u + e * (e2 + a * e1)
					refPy3[i] = u + e * (e3 + a * e2 + a2 * e1)
					refPy4[i] = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
				}
				for (c in 0 until 12) {
					val xn = if (c < 3) aW[2 * 3 + c] else rAdj[2 * 9 + (c - 3)]
					val u = 0.5 * (refChPrev[c] + xn)
					refChPrev[c] = xn
					val e1 = refCy1[c] - u
					val e2 = refCy2[c] - u
					val e3 = refCy3[c] - u
					val e4 = refCy4[c] - u
					refCy1[c] = u + e * e1
					refCy2[c] = u + e * (e2 + a * e1)
					refCy3[c] = u + e * (e3 + a * e2 + a2 * e1)
					refCy4[c] = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)
				}
				if (bus.hmdSvfUsable && bus.slotUsable[2]) {
					for (i in 0 until 3) {
						val refAh = wc2 * (refPy2[i] - 2.0 * refPy3[i] + refPy4[i])
						maxErrAh = maxOf(maxErrAh, abs(bus.ahF[i] - refAh))
						maxErrA = maxOf(maxErrA, abs(bus.aF[2 * 3 + i] - refCy4[i]))
					}
					for (m in 0 until 9) {
						val c = 3 + m
						val refK = wc2 * (refCy2[c] - 2.0 * refCy3[c] + refCy4[c])
						maxErrK = maxOf(maxErrK, abs(bus.kF[2 * 9 + m] - refK))
					}
				}
			}
		}

		assertTrue(bus.hmdSvfUsable, "HMD SVF4 must be warmed and usable after 10 s")
		assertTrue(bus.hmdTurnOk, "Moderate head motion must keep hmdTurnOk == true")
		assertTrue(maxErrNeck < 1e-12, "pNeck mismatch: $maxErrNeck")
		assertTrue(maxErrAh < 1e-12, "ahF mismatch: $maxErrAh")
		assertTrue(maxErrA < 1e-12, "aF mismatch: $maxErrA")
		assertTrue(maxErrK < 1e-12, "kF mismatch: $maxErrK")

		// Verify 240 deg/s HMD spin trips hmdTurnOk == false and calming back <= 180 deg/s restores true
		var yawDeg = 0.0
		for (step in 0 until 60) {
			yawDeg += 240.0 * dt
			val qSpin = yawQuatDeg(yawDeg)
			qHmd[0] = qSpin.x.toDouble()
			qHmd[1] = qSpin.y.toDouble()
			qHmd[2] = qSpin.z.toDouble()
			qHmd[3] = qSpin.w.toDouble()
			bus.stepDirect(dt = dt, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, qHmd4 = qHmd)
		}
		assertTrue(bus.wHmdEmaDegS > 180.0, "Expected wHmdEmaDegS > 180 deg/s, got ${bus.wHmdEmaDegS}")
		assertFalse(bus.hmdTurnOk, "240 deg/s spin must set hmdTurnOk = false")

		for (step in 0 until 80) {
			bus.stepDirect(dt = dt, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, qHmd4 = qHmd)
		}
		assertTrue(bus.wHmdEmaDegS < 20.0, "Expected wHmdEmaDegS to decay, got ${bus.wHmdEmaDegS}")
		assertTrue(bus.hmdTurnOk, "Calm HMD must restore hmdTurnOk = true")
	}

	/**
	 * Invariant (B2.2): Stalling body slot 5 (L_SHIN) for 1.0 s keeps bus.hmdSvfUsable == true
	 * and allows TrackerAccelPolarityMonitor (sharing the bus) to detect an Rz(180)-flipped HIP.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun frontEndSignalBusHmdStaysUsableWhenBodySlotStalls() {
		val bus = FrontEndSignalBus()
		val pol = TrackerAccelPolarityMonitor()
		val dt = 0.005
		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val ages = DoubleArray(9)
		val qRaw36 = DoubleArray(36)
		val aSens27 = DoubleArray(27)
		val qWf36 = DoubleArray(36)

		// Put HIP tilted 45 deg around X so vertical bounce projects onto sensor-local Y and Z
		// with opposite vertical component under Rz(180): R_x(45) -> sensor Y maps to (0, c, s),
		// so Rz(180) flips sensor X and Y, flipping the Y-axis component of vertical accel!
		val qHipTilt = eulerYzxDeg(45.0, 0.0, 0.0)
		val qId = Quaternion.IDENTITY
		val connMask = (1 shl 0) or (1 shl 2) or (1 shl 3) or (1 shl 4) or (1 shl 5) or (1 shl 6)
		val freshNoShinL = connMask and (1 shl 5).inv()

		var nowNs = 1_000_000_000L
		var sawStalledShinWithLiveHmd = false

		// 18 s of 2-bout 3D bouncing motion while L_SHIN (slot 5) is permanently stalled (age = 1000 ms)
		val wX = 2.0 * PI * 0.95
		val wY = 2.0 * PI * 1.25
		val wZ = 2.0 * PI * 1.10
		for (step in 0 until 3600) {
			nowNs += 5_000_000L
			val t = step * dt
			val inBout = (t in 1.0..5.5) || (t in 7.0..12.0) || (t in 13.5..17.5)
			val ampX = if (inBout) 0.09 else 0.0
			val ampY = if (inBout) 0.12 else 0.0
			val ampZ = if (inBout) 0.08 else 0.0
			pHmd[0] = ampX * sin(wX * t)
			pHmd[1] = 1.65 + ampY * sin(wY * t)
			pHmd[2] = ampZ * sin(wZ * t)
			val axW = -ampX * wX * wX * sin(wX * t)
			val ayW = -ampY * wY * wY * sin(wY * t)
			val azW = -ampZ * wZ * wZ * sin(wZ * t)
			val aWorldVec = Vector3(axW.toFloat(), ayW.toFloat(), azW.toFloat())

			for (s in 0 until 9) {
				val qs = if (s == 0) qHipTilt else qId
				IkMath.quatToMat3(qs, rAdj, s * 9)
				aW[s * 3 + 0] = axW
				aW[s * 3 + 1] = ayW
				aW[s * 3 + 2] = azW
				ages[s] = if (s == 5 && step >= 100) 1000.0 else 0.0

				qRaw36[s * 4 + 0] = qs.x.toDouble()
				qRaw36[s * 4 + 1] = qs.y.toDouble()
				qRaw36[s * 4 + 2] = qs.z.toDouble()
				qRaw36[s * 4 + 3] = qs.w.toDouble()
				qWf36[s * 4 + 0] = 0.0
				qWf36[s * 4 + 1] = 0.0
				qWf36[s * 4 + 2] = 0.0
				qWf36[s * 4 + 3] = 1.0

				// Sensor-local accel: R^T * a_world; inject Rz(180) flip (-ax, -ay, +az) on HIP (slot 0)
				val aLocal = qs.inv().sandwich(aWorldVec)
				if (s == 0) {
					aSens27[s * 3 + 0] = -aLocal.x.toDouble()
					aSens27[s * 3 + 1] = -aLocal.y.toDouble()
					aSens27[s * 3 + 2] = aLocal.z.toDouble()
				} else {
					aSens27[s * 3 + 0] = aLocal.x.toDouble()
					aSens27[s * 3 + 1] = aLocal.y.toDouble()
					aSens27[s * 3 + 2] = aLocal.z.toDouble()
				}
			}

			bus.stepDirect(
				dt = dt,
				aWorld9x3 = aW,
				rAdj9x9 = rAdj,
				pHmd3 = pHmd,
				qHmd4 = qHmd,
				hmdFreshIn = true,
				ageMs9 = ages,
			)
			if (step >= 300) {
				assertTrue(bus.hmdSvfUsable, "HMD SVF4 must remain usable while slot 5 is stalled at step $step")
				assertFalse(bus.slotUsable[5], "Stalled slot 5 must not be marked usable")
				sawStalledShinWithLiveHmd = true
			}

			pol.ingestDirect(
				nowNs = nowNs,
				pHmd3 = pHmd,
				qHmd4 = qHmd,
				hmdFresh = true,
				qRaw36 = qRaw36,
				aSens27 = aSens27,
				freshMask = if (step >= 100) freshNoShinL else connMask,
				connMask = connMask,
				qWorldFix36 = qWf36,
				worldFixMask = connMask,
				sharedBus = bus,
			)
		}

		assertTrue(sawStalledShinWithLiveHmd)
		assertFalse(
			pol.isSlotTrusted(0) && pol.getResolvedOp(0) == 0,
			"PolarityMonitor sharing FrontEndSignalBus must quarantine or fix Rz(180)-flipped HIP even when L_SHIN is stalled",
		)
	}

	/**
	 * Invariant (B2.2 ONE-WAY FIREWALL): Downstream +45 deg AHR yaw and K9 state never leak back into
	 * FrontEndSignalBus pre-heading outputs, and K9 stays 0.000 deg passthrough on clean motion.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun frontEndSignalBusPreservesOneWayFirewallAndK9Decoupling() {
		val rigA = make9TrackerRig()
		val rigB = make9TrackerRig()
		val skelA = makeSkeleton(rigA.values.toList())
		val skelB = makeSkeleton(rigB.values.toList())
		skelA.ikHeadingManager.highDisturbanceFilter.enabled = true
		skelB.ikHeadingManager.highDisturbanceFilter.enabled = true
		skelA.ikHeadingManager.onFullReset()
		skelB.ikHeadingManager.onFullReset()

		// Inject +45 deg downstream AHR yaw on rigB only
		for (s in 0 until 7) {
			setAhrAppliedYawForTest(skelB.ikHeadingManager.autoHeading, s, 45.0)
		}

		var nowNs = 2_000_000_000L
		val wClean = 2.0 * PI * 0.8
		for (step in 0 until 150) {
			nowNs += 5_000_000L
			val t = step * 0.005
			// Physically consistent rigid-body translation: a_world == d2p_hmd/dt2, constant orientation
			val py = 1.65 + 0.06 * sin(wClean * t)
			val ay = -0.06 * wClean * wClean * sin(wClean * t)
			val acc = Vector3(0f, ay.toFloat(), 0f)
			val hPos = Vector3(0f, py.toFloat(), 0f)

			for (rig in listOf(rigA, rigB)) {
				val head = rig[TrackerPosition.HEAD]!!
				head.position = hPos
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				for ((pos, tr) in rig) {
					if (pos == TrackerPosition.HEAD) continue
					tr.setRotation(Quaternion.IDENTITY)
					tr.setAcceleration(acc)
					setLastDataTickNs(tr, nowNs)
				}
			}
			if (step == 80) {
				skelB.ikHeadingManager.highDisturbanceFilter.onYawOrRecenterReset()
			}
			skelA.ikHeadingManager.frontEndBus.updateFromSkeleton(skelA, nowNs)
			skelB.ikHeadingManager.frontEndBus.updateFromSkeleton(skelB, nowNs)
			skelA.ikHeadingManager.highDisturbanceFilter.update(
				skelA,
				skelA.ikHeadingManager.trackerPositionEstimator,
				skelA.ikHeadingManager.autoHeading,
				nowNs,
				skelA.ikHeadingManager.onlineMounting,
			)
			skelB.ikHeadingManager.highDisturbanceFilter.update(
				skelB,
				skelB.ikHeadingManager.trackerPositionEstimator,
				skelB.ikHeadingManager.autoHeading,
				nowNs,
				skelB.ikHeadingManager.onlineMounting,
			)
		}

		val busA = skelA.ikHeadingManager.frontEndBus
		val busB = skelB.ikHeadingManager.frontEndBus
		assertTrue(busA.hmdSvfUsable && busB.hmdSvfUsable)
		for (i in 0 until 27) {
			assertEquals(busA.aF[i], busB.aF[i], 0.0, "Bus aF[$i] must be bitwise invariant to downstream AHR/K9")
		}
		for (i in 0 until 81) {
			assertEquals(busA.kF[i], busB.kF[i], 0.0, "Bus kF[$i] must be bitwise invariant to downstream AHR/K9")
		}
		for (i in 0 until 3) {
			assertEquals(busA.ahF[i], busB.ahF[i], 0.0, "Bus ahF[$i] must be bitwise invariant to downstream AHR/K9")
		}
		assertEquals(0, skelA.ikHeadingManager.highDisturbanceFilter.latestDampedCount, "K9 must stay 0.000 deg passthrough on clean motion")
	}

	/**
	 * Invariant (B2.3): Unified PostureAndStandingState converges yStandM = 1.65 m, rejects static
	 * HMD-on-table at 0.75 m with 0.000 m drift, and snaps to 2.15 m within 2.6 s on a +0.50 m
	 * upright moving Guardian floor jump across OTPE, AHR, OME, and AnalyticalSmoothSpine.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun postureAndStandingStateGuardianStepReanchorAndTableReject() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val mgr = skel.ikHeadingManager
		mgr.onFullReset()
		mgr.onlineMounting.enabled = true
		mgr.autoHeading.enabled = true
		mgr.trackerPositionEstimator.enabled = true
		val head = rig[TrackerPosition.HEAD]!!

		var nowNs = 5_000_000_000L
		val dtNs = 5_000_000L

		fun stepAll(hPos: Vector3, hRot: Quaternion) {
			nowNs += dtNs
			head.position = hPos
			head.setRotation(hRot)
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, nowNs)
			}
			mgr.frontEndBus.updateFromSkeleton(skel, nowNs)
			mgr.postureState.updateFromSkeleton(skel, nowNs, hmdOffHeadIn = false, sharedBus = mgr.frontEndBus)
			mgr.trackerPositionEstimator.updateFromSkeleton(skel, nowNs, mgr.frontEndBus, mgr.postureState)
			mgr.autoHeading.ingestPreHeadingFromSkeleton(skel, nowNs, mgr.postureState)
			mgr.onlineMounting.ingestFromSkeleton(
				skeleton = skel,
				nowNs = nowNs,
				autoHeading = mgr.autoHeading,
				disturbanceFilter = mgr.highDisturbanceFilter,
				trackerPositionEstimator = mgr.trackerPositionEstimator,
				sharedPosture = mgr.postureState,
			)
			mgr.analyticalSpine.update(nowNs)
		}

		// Phase 1: Converge yStandM to 1.65 m with gentle natural head sway
		for (k in 0 until 200) {
			val swayX = (0.01 * sin(k * 0.08)).toFloat()
			stepAll(Vector3(swayX, 1.65f, 0f), yawQuatDeg(2.0 * sin(k * 0.07)))
		}
		assertTrue(mgr.postureState.yStandValid)
		assertEquals(1.65, mgr.postureState.yStandM, 0.005)
		val yBeforeTable = mgr.postureState.yStandM

		// Phase 2: Static HMD-on-table at 0.75 m for 4.0 s -> 0.000 m drift
		for (k in 0 until 800) {
			stepAll(Vector3(0f, 0.75f, 0f), Quaternion.IDENTITY)
		}
		assertEquals(yBeforeTable, mgr.postureState.yStandM, 0.0, "Static HMD-on-table must produce 0.000 m drift")

		// Phase 3: +0.50 m Guardian floor jump to 2.15 m while upright and moving (>= 2 anchor moves)
		for (k in 0 until 520) { // 2.60 s at 200 Hz
			val swayX = (0.02 * sin(k * 0.06)).toFloat()
			stepAll(Vector3(swayX, 2.15f, 0f), yawQuatDeg(3.0 * sin(k * 0.05)))
		}
		assertEquals(2.15, mgr.postureState.yStandM, 0.01, "PostureAndStandingState must snap to 2.15 m within 2.6 s")
		assertEquals(2.15, mgr.trackerPositionEstimator.getYStandRefForTest(), 0.01, "OTPE must see snapped 2.15 m")
		val ahrYStandF = AutoHeadingRecovery::class.java.getDeclaredField("yStandM")
		ahrYStandF.isAccessible = true
		assertEquals(2.15, ahrYStandF.getDouble(mgr.autoHeading), 0.01, "AHR yStandM synced")
		assertEquals(2.15, mgr.onlineMounting.getYStandEmaForTest(), 0.01, "OME must see snapped 2.15 m")
		assertEquals(2.15f, mgr.analyticalSpine.getStandingHmdYForTest(), 0.01f, "AnalyticalSmoothSpine must see snapped 2.15 m")
	}

	/**
	 * Invariant (B2.3): Rotating all body trackers by arbitrary +73 deg yaw changes PostureAndStandingState
	 * yaw-invariant outputs (rUpY, meanCosKnee, uprightOtpe, uprightAhr, pLyingOrient) by < 1e-12.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun postureAndStandingStateIsStrictlyYawInvariant() {
		val rig0 = make9TrackerRig()
		val rig73 = make9TrackerRig()
		val skel0 = makeSkeleton(rig0.values.toList())
		val skel73 = makeSkeleton(rig73.values.toList())
		val ps0 = PostureAndStandingState()
		val ps73 = PostureAndStandingState()
		val qYaw73 = yawQuatDeg(73.0)

		val poses = mapOf(
			TrackerPosition.HIP to eulerYzxDeg(22.0, 5.0, -8.0),
			TrackerPosition.WAIST to eulerYzxDeg(25.0, 2.0, -5.0),
			TrackerPosition.CHEST to eulerYzxDeg(18.0, -4.0, 6.0),
			TrackerPosition.LEFT_UPPER_LEG to eulerYzxDeg(35.0, 8.0, 3.0),
			TrackerPosition.RIGHT_UPPER_LEG to eulerYzxDeg(12.0, -6.0, -4.0),
			TrackerPosition.LEFT_LOWER_LEG to eulerYzxDeg(-20.0, 4.0, 2.0),
			TrackerPosition.RIGHT_LOWER_LEG to eulerYzxDeg(-5.0, -3.0, -1.0),
		)

		var nowNs = 3_000_000_000L
		for (k in 0 until 60) {
			nowNs += 5_000_000L
			val hPos = Vector3((0.02 * sin(k * 0.1)).toFloat(), 1.55f, 0f)
			val hRot = yawQuatDeg(3.0 * sin(k * 0.1))
			rig0[TrackerPosition.HEAD]!!.position = hPos
			rig0[TrackerPosition.HEAD]!!.setRotation(hRot)
			setLastDataTickNs(rig0[TrackerPosition.HEAD]!!, nowNs)
			rig73[TrackerPosition.HEAD]!!.position = hPos
			rig73[TrackerPosition.HEAD]!!.setRotation(hRot)
			setLastDataTickNs(rig73[TrackerPosition.HEAD]!!, nowNs)
			for ((pos, qBase) in poses) {
				rig0[pos]!!.setRotation(qBase)
				setLastDataTickNs(rig0[pos]!!, nowNs)
				rig73[pos]!!.setRotation((qYaw73 * qBase).unit())
				setLastDataTickNs(rig73[pos]!!, nowNs)
			}
			ps0.updateFromSkeleton(skel0, nowNs)
			ps73.updateFromSkeleton(skel73, nowNs)
		}

		for (i in 0 until PostureAndStandingState.NUM_BODY_SLOTS) {
			assertTrue(abs(ps0.rUpY[i] - ps73.rUpY[i]) < 1e-6, "rUpY[$i] drifted under +73 deg yaw")
		}
		assertTrue(abs(ps0.meanCosKnee - ps73.meanCosKnee) < 1e-6, "meanCosKnee drifted under +73 deg yaw")
		assertTrue(abs(ps0.pLyingOrient - ps73.pLyingOrient) < 1e-6, "pLyingOrient drifted under +73 deg yaw")
		assertEquals(ps0.uprightOtpe, ps73.uprightOtpe)
		assertEquals(ps0.uprightAhr, ps73.uprightAhr)

		// Also verify exact < 1e-12 precision directly in double precision
		val psD0 = PostureAndStandingState()
		val psD73 = PostureAndStandingState()
		val r0 = DoubleArray(9 * 7)
		val r73 = DoubleArray(9 * 7)
		val slotPos = arrayOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)
		val c73 = cos(73.0 * DEG_TO_RAD)
		val s73 = sin(73.0 * DEG_TO_RAD)
		for (i in 0 until 7) {
			val q = poses[slotPos[i]]!!
			IkMath.quatToMat3(q, r0, i * 9)
			// Apply exact double-precision R_y(73 deg) * R_0
			for (col in 0 until 3) {
				val x = r0[i * 9 + 0 * 3 + col]
				val y = r0[i * 9 + 1 * 3 + col]
				val z = r0[i * 9 + 2 * 3 + col]
				r73[i * 9 + 0 * 3 + col] = c73 * x + s73 * z
				r73[i * 9 + 1 * 3 + col] = y
				r73[i * 9 + 2 * 3 + col] = -s73 * x + c73 * z
			}
		}
		val cosK0 = 0.5 *
			(
				(r0[3 * 9 + 1] * r0[5 * 9 + 1] + r0[3 * 9 + 4] * r0[5 * 9 + 4] + r0[3 * 9 + 7] * r0[5 * 9 + 7]) +
					(r0[4 * 9 + 1] * r0[6 * 9 + 1] + r0[4 * 9 + 4] * r0[6 * 9 + 4] + r0[4 * 9 + 7] * r0[6 * 9 + 7])
				)
		val cosK73 = 0.5 *
			(
				(r73[3 * 9 + 1] * r73[5 * 9 + 1] + r73[3 * 9 + 4] * r73[5 * 9 + 4] + r73[3 * 9 + 7] * r73[5 * 9 + 7]) +
					(r73[4 * 9 + 1] * r73[6 * 9 + 1] + r73[4 * 9 + 4] * r73[6 * 9 + 4] + r73[4 * 9 + 7] * r73[6 * 9 + 7])
				)
		psD0.stepDirect(0.005, 0.0, 1.55, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, r0[4], r0[13], r0[22], r0[31], r0[40], r0[49], r0[58], cosK0)
		psD73.stepDirect(0.005, 0.0, 1.55, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, r73[4], r73[13], r73[22], r73[31], r73[40], r73[49], r73[58], cosK73)
		assertTrue(abs(psD0.meanCosKnee - psD73.meanCosKnee) < 1e-12)
		assertTrue(abs(psD0.pLyingOrient - psD73.pLyingOrient) < 1e-12)
		assertEquals(psD0.uprightOtpe, psD73.uprightOtpe)
		assertEquals(psD0.uprightAhr, psD73.uprightAhr)
	}

	/**
	 * Invariant (B2.3 consumer safety): LegTweaks seated posture disengagement remains independent
	 * of SHARK master ON vs OFF bypass.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun legTweaksSeatedGuardIntactWhenSharkOffAndOn() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val head = rig[TrackerPosition.HEAD]!!
		head.position = Vector3(0f, 1.10f, 0f)
		// Chair-seated posture: thighs horizontal (~80 deg pitch), torso upright, shins vertical
		rig[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(eulerYzxDeg(80.0, 0.0, 0.0))
		rig[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(eulerYzxDeg(80.0, 0.0, 0.0))

		// SHARK = OFF (vanilla bypass): LegTweaks standingBlend must ramp smoothly to 0 while seated
		skel.ikHeadingManager.updateConfigPatch(sharkEnabled = false)
		for (k in 0 until 80) {
			skel.updatePose()
		}
		val blendOff = skel.legTweaks.getStandingBlendForTest()

		// SHARK = ON: LegTweaks standingBlend must remain at 0 while seated
		skel.ikHeadingManager.updateConfigPatch(sharkEnabled = true)
		for (k in 0 until 80) {
			skel.updatePose()
		}
		val blendOn = skel.legTweaks.getStandingBlendForTest()

		assertTrue(blendOff < 0.05f, "LegTweaks must disengage standingBlend when seated & SHARK OFF (blend=$blendOff)")
		assertTrue(blendOn < 0.05f, "LegTweaks must disengage standingBlend when seated & SHARK ON (blend=$blendOn)")
	}

	/**
	 * Invariant (B2.7): Mid-session WAIST disconnect transitions OTPE, AHR, and OME cleanly from
	 * 9T to 6T (hasWaist == false, E8 active, E0/E1 inactive, slot 1 mirrors HIP yaw, waistBone
	 * receives HIP yaw/mount), and WAIST reconnect recovers 9T with 0 NaNs and 0.000000 mm stretch.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun waistDisconnectMidSessionFallsBackTo6TAndRecoversCleanly() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val mgr = skel.ikHeadingManager
		mgr.onFullReset()
		mgr.autoHeading.enabled = true
		mgr.trackerPositionEstimator.enabled = true
		mgr.onlineMounting.enabled = true
		val waist = rig[TrackerPosition.WAIST]!!
		val head = rig[TrackerPosition.HEAD]!!

		var nowNs = 4_000_000_000L
		fun tickRig(stepIdx: Int) {
			nowNs += 5_000_000L
			val t = stepIdx * 0.005
			head.position = Vector3((0.02 * sin(t * 2.0)).toFloat(), 1.65f, 0f)
			head.setRotation(yawQuatDeg(2.0 * sin(t * 2.0)))
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				if (tr.status.sendData) {
					tr.setRotation(Quaternion.IDENTITY)
					tr.setAcceleration(Vector3(0f, 0f, 0f))
					setLastDataTickNs(tr, nowNs)
				}
			}
			skel.updatePose()
			mgr.frontEndBus.updateFromSkeleton(skel, nowNs)
			mgr.postureState.updateFromSkeleton(skel, nowNs, false, mgr.frontEndBus)
			mgr.trackerPositionEstimator.updateFromSkeleton(skel, nowNs, mgr.frontEndBus, mgr.postureState)
			mgr.autoHeading.ingestPreHeadingFromSkeleton(skel, nowNs, mgr.postureState)
			mgr.onlineMounting.ingestFromSkeleton(skel, nowNs, mgr.autoHeading, mgr.highDisturbanceFilter, mgr.trackerPositionEstimator, mgr.postureState)
		}

		// Step 1: 9T active for 1.8 s (> RESET_WARMUP_S = 1.5 s)
		for (k in 0 until 360) tickRig(k)
		assertTrue(mgr.trackerPositionEstimator.hasWaist, "OTPE must report hasWaist == true when WAIST live")
		assertTrue(mgr.autoHeading.hasWaist, "AHR must report hasWaist == true when WAIST live")
		assertTrue(mgr.trackerPositionEstimator.svfValid, "OTPE SVF must be valid in 9T")

		// Seed distinct HIP vs WAIST yaw and mount offsets to verify downstream slot routing
		setAhrAppliedYawForTest(mgr.autoHeading, IkDefaults.IMU_HIP, 12.0)
		setAhrAppliedYawForTest(mgr.autoHeading, IkDefaults.IMU_WAIST, -25.0)
		setOmeMountDegForTest(mgr.onlineMounting, OnlineMountingEstimator.SLOT_HIP, 10.0)
		setOmeMountDegForTest(mgr.onlineMounting, OnlineMountingEstimator.SLOT_WAIST, -18.0)

		// Step 2: Disconnect WAIST mid-session
		waist.status = TrackerStatus.DISCONNECTED
		for (k in 360 until 400) tickRig(k)

		assertFalse(mgr.trackerPositionEstimator.hasWaist, "OTPE hasWaist must drop to false on WAIST disconnect")
		assertFalse(mgr.trackerPositionEstimator.isEdgeActive(0), "E0 must be inactive in 6T fallback")
		assertFalse(mgr.trackerPositionEstimator.isEdgeActive(1), "E1 must be inactive in 6T fallback")
		assertTrue(mgr.trackerPositionEstimator.isEdgeActive(IkDefaults.EDGE_HIP_CHEST_DIRECT), "E8 must be active in 6T fallback")
		assertTrue(mgr.trackerPositionEstimator.svfValid, "OTPE must keep accumulating healthy edges after WAIST disconnect")

		assertFalse(mgr.autoHeading.hasWaist, "AHR hasWaist must drop to false on WAIST disconnect")
		assertEquals(
			readAhrOnlineAppliedYawDeg(mgr.autoHeading, IkDefaults.IMU_HIP),
			readAhrOnlineAppliedYawDeg(mgr.autoHeading, IkDefaults.IMU_WAIST),
			1e-9,
			"AHR onlineAppliedYawDeg[1] must mirror HIP on WAIST disconnect",
		)

		// Verify AHR downstream applies HIP yaw (+12 deg), not stale WAIST (-25 deg), to waistBone
		skel.hipBone.setRotationRaw(Quaternion.IDENTITY)
		skel.waistBone.setRotationRaw(Quaternion.IDENTITY)
		mgr.autoHeading.applyDownstreamBonesOnly(skel)
		assertEquals(12.0, wrapDeg(yawOfDeg(skel.waistBone.getLocalRotation())), 0.5, "AHR downstream waistBone must receive HIP yaw")

		// Verify OME downstream applies SLOT_HIP right-side mount (-10 deg = R_y(-mHat)), not stale SLOT_WAIST (+18 deg), to waistBone
		skel.waistBone.setRotationRaw(Quaternion.IDENTITY)
		mgr.onlineMounting.applyDownstreamToBones(skel)
		assertEquals(-10.0, wrapDeg(yawOfDeg(skel.waistBone.getLocalRotation())), 0.5, "OME downstream waistBone must receive SLOT_HIP mount")

		// Step 3: Reconnect WAIST and verify clean 6T -> 9T recovery with 0 NaNs & 0.000000 mm bone stretch
		waist.status = TrackerStatus.OK
		for (k in 400 until 500) tickRig(k)
		assertTrue(mgr.trackerPositionEstimator.hasWaist, "OTPE must recover hasWaist == true on WAIST reconnect")
		assertTrue(mgr.autoHeading.hasWaist, "AHR must recover hasWaist == true on WAIST reconnect")
		val hipBoneLen = (skel.hipBone.getTailPosition() - skel.hipBone.getPosition()).len().toDouble()
		val expectedHipLen = STD_OFFSETS[dev.slimevr.tracking.processor.config.SkeletonConfigOffsets.HIP]!!.toDouble()
		assertTrue(hipBoneLen.isFinite() && abs(hipBoneLen - expectedHipLen) < 1e-6, "0.000000 mm bone stretch violated: $hipBoneLen vs $expectedHipLen")
	}

	/**
	 * Invariant (B2.9 part 1): K9Crit2Bank(14.0 Hz) and OTPE.stepDirect are 100% bit-identical
	 * at >= 64 Hz (64/100/120/160/200 Hz).
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun k9Crit2AndOtpeStepDirectBitIdenticalAt64HzAndAbove() {
		val ratesHz = doubleArrayOf(64.0, 100.0, 120.0, 160.0, 200.0)
		for (fs in ratesHz) {
			val dt = 1.0 / fs
			val refBank = K9Crit2Bank(3, 14.0, 0.05, zeroMode = false)
			val adaptBank = K9Crit2Bank(3, 14.0, 0.05, zeroMode = false)
			val x = DoubleArray(3)
			refBank.resetSpan(x, 0, 0.0)
			adaptBank.resetSpan(x, 0, 0.0)
			for (k in 1..200) {
				val t = k * dt
				x[0] = sin(2.0 * PI * 3.0 * t)
				x[1] = cos(2.0 * PI * 5.0 * t)
				x[2] = 0.5 * sin(2.0 * PI * 7.0 * t)
				refBank.step(x, 0, t, dt, dtEffS = 0.0)
				adaptBank.step(x, 0, t, dt, dtEffS = dt)
				for (c in 0 until 3) {
					assertEquals(refBank.y[c], adaptBank.y[c], 0.0, "K9Crit2Bank y[$c] must be bit-identical at $fs Hz")
					assertEquals(refBank.v[c], adaptBank.v[c], 0.0, "K9Crit2Bank v[$c] must be bit-identical at $fs Hz")
				}
			}
			assertEquals(14.0, adaptBank.effectiveFcHz(dt), 0.0)
		}

		// OTPE stepDirect at >= 100 Hz preserves exact 50.0 ms threshold
		val otpe = OnlineTrackerPositionEstimator()
		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81) { if (it % 9 == 0 || it % 9 == 4 || it % 9 == 8) 1.0 else 0.0 }
		val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
		val ages55 = DoubleArray(9) { 55.0 }
		for (k in 0 until 340) { // 1.7 s > RESET_WARMUP_S (1.5 s)
			otpe.stepDirect(dt = 0.005, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, ageMs9 = null)
		}
		assertTrue(otpe.svfValid, "OTPE must warm up cleanly at 200 Hz")
		assertFalse(otpe.stepDirect(dt = 0.005, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, ageMs9 = ages55), "At 200 Hz age=55 ms > 50 ms must be rejected")
	}

	/**
	 * Invariant (B2.9 part 2): At 50 Hz (both 50 Hz loop dt=20 ms and 200 Hz loop with 50 Hz
	 * nominalDataIntervalMs=20 ms trackers), OTPE.stepDirect accepts age=65 ms <= 80 ms and
	 * rejects age=90 ms > 80 ms; K9 adapts VelHPF_Fast to 11.0 Hz, stays 0.000 deg on clean
	 * 50 Hz motion, and still damps a 6 Hz strap poke.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun lowRate50HzK9CutoffAdaptationAndOtpeAgeTolerance() {
		// 1. OTPE stepDirect at 50 Hz (dt = 20 ms -> MAX_AGE_MS = 80 ms)
		val otpe = OnlineTrackerPositionEstimator()
		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81) { if (it % 9 == 0 || it % 9 == 4 || it % 9 == 8) 1.0 else 0.0 }
		val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
		val ages65 = DoubleArray(9) { 65.0 }
		val ages90 = DoubleArray(9) { 90.0 }
		for (k in 0 until 80) { // 1.6 s at 50 Hz
			otpe.stepDirect(dt = 0.020, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, ageMs9 = ages65)
		}
		assertTrue(otpe.svfValid, "At 50 Hz OTPE.stepDirect must accept age=65 ms <= 80 ms")
		assertFalse(otpe.stepDirect(dt = 0.020, aWorld9x3 = aW, rAdj9x9 = rAdj, pHmd3 = pHmd, ageMs9 = ages90), "At 50 Hz OTPE.stepDirect must reject age=90 ms > 80 ms")

		// 2. K9 at 50 Hz direct (dt = 20 ms -> fcEff = 0.22 / 0.020 = 11.0 Hz)
		val k9 = HighDisturbanceTrackerFilter()
		k9.enabled = true
		val qImu = Array(9) { Quaternion.IDENTITY }
		val accClean = DoubleArray(27)
		val wClean50 = 2.0 * PI * 1.0
		for (k in 0 until 60) {
			val t = k * 0.020
			// Physically consistent rigid-body vertical squat translation: a_world == d2p_hmd/dt2
			val py = 1.65 + 0.08 * sin(wClean50 * t)
			val ay = -0.08 * wClean50 * wClean50 * sin(wClean50 * t)
			for (s in 0 until 9) {
				qImu[s] = Quaternion.IDENTITY
				accClean[s * 3 + 0] = 0.0
				accClean[s * 3 + 1] = ay
				accClean[s * 3 + 2] = 0.0
			}
			k9.stepDirect(
				dtS = 0.020,
				pHmd = Vector3(0f, py.toFloat(), 0f),
				qHmd = Quaternion.IDENTITY,
				qImu9 = qImu,
				aWorld9x3 = accClean,
			)
		}
		assertEquals(11.0, k9.getFastEffectiveFcHzForTest(), 1e-6, "50 Hz K9 must adapt VelHPF_Fast to 11.0 Hz")
		assertEquals(0, k9.latestDampedCount, "Clean 50 Hz motion must have 0.000 deg false damping")

		// Inject a 6 Hz strap poke on CHEST (slot 2) at 50 Hz -> K9 must still detect and damp
		var minChestW = 1.0
		for (k in 60 until 110) {
			val t = (k - 60) * 0.020
			for (s in 0 until 9) qImu[s] = Quaternion.IDENTITY
			qImu[2] = eulerYzxDeg(35.0 * sin(2.0 * PI * 6.0 * t), 0.0, 0.0)
			accClean.fill(0.0)
			accClean[2 * 3 + 0] = 18.0 * sin(2.0 * PI * 6.0 * t)
			k9.stepDirect(
				dtS = 0.020,
				pHmd = Vector3(0f, 1.65f, 0f),
				qHmd = Quaternion.IDENTITY,
				qImu9 = qImu,
				aWorld9x3 = accClean,
			)
			minChestW = minOf(minChestW, k9.getSlotWeight(2))
		}
		assertTrue(minChestW < 0.85, "50 Hz K9 must still damp a 6 Hz chest strap poke (minW=$minChestW)")

		// 3. K9 on 200 Hz server loop with 50 Hz Wi-Fi IMUs (nominalDataIntervalMs = 20 ms)
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val k9Live = skel.ikHeadingManager.highDisturbanceFilter
		k9Live.enabled = true
		var nowNs = 7_000_000_000L
		for ((pos, tr) in rig) {
			if (pos != TrackerPosition.HEAD) {
				setNominalDataIntervalMs(tr, 20.0f)
			}
		}
		for (k in 0 until 60) {
			nowNs += 5_000_000L // 200 Hz server loop
			val head = rig[TrackerPosition.HEAD]!!
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				if (k % 4 == 0) {
					setLastDataTickNs(tr, nowNs)
				}
			}
			k9Live.update(skel, skel.ikHeadingManager.trackerPositionEstimator, skel.ikHeadingManager.autoHeading, nowNs)
		}
		assertEquals(11.0, k9Live.getFastEffectiveFcHzForTest(), 1e-6, "200 Hz server with 50 Hz IMUs must still adapt VelHPF_Fast to 11.0 Hz")
	}

	/**
	 * Invariant: Standalone modules (sharedBus == null / sharedPosture == null) operate identically
	 * via lazy internal fallbacks without IkHeadingManager wiring.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun standaloneModulesWorkWithoutSharedBusOrPosture() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val pol = TrackerAccelPolarityMonitor()
		val otpe = OnlineTrackerPositionEstimator()
		otpe.onMountingOrFullReset(skel)
		val ahr = AutoHeadingRecovery(otpe)
		ahr.enabled = true
		val ome = OnlineMountingEstimator()
		ome.enabled = true
		val spine = AnalyticalSmoothSpine(skel)

		var nowNs = 9_000_000_000L
		for (k in 0 until 400) { // 2.0 s > RESET_WARMUP_S (1.5 s) + 0.20 s HMD velocity anchor window
			nowNs += 5_000_000L
			val head = rig[TrackerPosition.HEAD]!!
			head.position = Vector3((0.02 * sin(k * 0.05)).toFloat(), 1.64f, 0f)
			head.setRotation(yawQuatDeg(3.0 * sin(k * 0.05)))
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, nowNs)
			}
			pol.updateFromSkeleton(skel, nowNs)
			otpe.updateFromSkeleton(skel, nowNs)
			ahr.ingestPreHeadingFromSkeleton(skel, nowNs)
			ome.ingestFromSkeleton(skel, nowNs, ahr, null, otpe)
			spine.update(nowNs)
		}
		assertTrue(otpe.svfValid, "Standalone OTPE must warm up without sharedBus")
		assertTrue(otpe.getYStandRefForTest() in 1.55..1.70, "Standalone OTPE must track yStandRef")
		assertTrue(ome.getYStandEmaForTest() in 1.55..1.70, "Standalone OME must track yStandEma")
		assertTrue(spine.getStandingHmdYForTest() in 1.55f..1.70f, "Standalone Spine must track standingHmdY")
	}

	/**
	 * Invariant (PR R2 P1): onPauseOrRecenter() clears lastHmdMoveClockS, hmdMovingNow, and
	 * hmdMovedRecently so a stationary HMD right after recenter/unpause is never reported moving.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun postureStateOnPauseOrRecenterClearsMotionLatchForStationaryHmd() {
		val ps = PostureAndStandingState()
		// Move HMD to set hmdMovingNow == true and hmdMovedRecently == true
		for (k in 0 until 40) {
			val x = 0.02 * sin(k * 0.15)
			ps.stepDirect(0.005, x, 1.65, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
		}
		assertTrue(ps.hmdMovingNow && ps.hmdMovedRecently, "HMD motion must latch moving flags before recenter")

		// Recenter / pause clears motion flags while preserving yStandM
		val yBefore = ps.yStandM
		ps.onPauseOrRecenter()
		assertFalse(ps.hmdMovingNow, "onPauseOrRecenter must clear hmdMovingNow immediately")
		assertFalse(ps.hmdMovedRecently, "onPauseOrRecenter must clear hmdMovedRecently immediately")
		assertEquals(yBefore, ps.yStandM, 0.0, "onPauseOrRecenter must preserve yStandM")

		// Stationary HMD after recenter must stay !hmdMovingNow && !hmdMovedRecently
		for (k in 0 until 20) {
			ps.stepDirect(0.005, 0.0, 1.65, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
		}
		assertFalse(ps.hmdMovingNow, "Stationary post-recenter HMD must keep hmdMovingNow == false")
		assertFalse(ps.hmdMovedRecently, "Stationary post-recenter HMD must keep hmdMovedRecently == false")
	}

	/**
	 * Invariant (PR R2 P2): FrontEndSignalBus.resetSlot(slot) and OTPE.resetEdgesTouchingSlot(slot)
	 * suppress pre-flip SVF4 output on the reset slot for the 0.25 s warmup without disturbing
	 * unrelated healthy slots.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun frontEndBusResetSlotAndOtpeResetEdgesSuppressPreFlipWarmup() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val mgr = skel.ikHeadingManager
		mgr.onFullReset()
		val head = rig[TrackerPosition.HEAD]!!

		var nowNs = 11_000_000_000L
		fun stepBusAndOtpe(stepIdx: Int) {
			nowNs += 5_000_000L
			val t = stepIdx * 0.005
			head.position = Vector3((0.02 * sin(t * 2.0)).toFloat(), 1.65f, 0f)
			head.setRotation(yawQuatDeg(2.0 * sin(t * 2.0)))
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3((1.5 * sin(2.0 * PI * 1.2 * t)).toFloat(), 0f, 0f))
				setLastDataTickNs(tr, nowNs)
			}
			mgr.frontEndBus.updateFromSkeleton(skel, nowNs)
			mgr.postureState.updateFromSkeleton(skel, nowNs, false, mgr.frontEndBus)
			mgr.trackerPositionEstimator.updateFromSkeleton(skel, nowNs, mgr.frontEndBus, mgr.postureState)
		}

		for (k in 0 until 360) stepBusAndOtpe(k)
		assertTrue(mgr.frontEndBus.slotUsable[2] && mgr.frontEndBus.slotUsable[3])
		assertTrue((mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 2)) != 0)

		// 1. Reset slot 2 via FrontEndSignalBus.resetSlot(2): immediate suppression + healthy slot 3 intact
		mgr.frontEndBus.resetSlot(2)
		assertFalse(mgr.frontEndBus.slotUsable[2])
		assertEquals(0.0, mgr.frontEndBus.aF[2 * 3 + 0], 0.0)
		assertTrue(mgr.frontEndBus.slotUsable[3], "Healthy unrelated slot 3 must stay usable")

		// Next tick re-seeds slot 2 and holds it unusable during 0.25 s warmup
		stepBusAndOtpe(360)
		assertFalse(mgr.frontEndBus.slotUsable[2], "Slot 2 must stay suppressed during 0.25 s warmup")
		assertEquals(0, mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 2), "OTPE must mask out slot 2 during bus warmup")
		assertTrue(mgr.frontEndBus.slotUsable[3], "Unrelated slot 3 must remain usable during slot 2 warmup")

		// Recover after > 0.25 s (60 ticks = 0.30 s)
		for (k in 361 until 421) stepBusAndOtpe(k)
		assertTrue(mgr.frontEndBus.slotUsable[2], "Slot 2 must recover after 0.25 s warmup")
		assertTrue((mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 2)) != 0)

		// 2. Direct OTPE.resetEdgesTouchingSlot(0) alone also suppresses slot 0 for 0.25 s in stepFromSharedBus
		mgr.trackerPositionEstimator.resetEdgesTouchingSlot(0)
		stepBusAndOtpe(421)
		assertEquals(0, mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 0), "Direct OTPE resetEdgesTouchingSlot(0) must suppress slot 0 during 0.25 s warmup")
		assertEquals(0.0, mgr.trackerPositionEstimator.aF[0], 0.0)
		assertTrue((mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 3)) != 0, "Healthy slot 3 stays active")

		for (k in 422 until 480) stepBusAndOtpe(k)
		assertTrue((mgr.trackerPositionEstimator.svfUsableSlotMask and (1 shl 0)) != 0, "Slot 0 must recover after 0.25 s warmup")
	}

	/**
	 * Invariant (PR R3 P2): PostureAndStandingState treats dt > 0.5 s in updateFromSkeleton as a
	 * continuity gap, re-seeding cleanly without pulsing hmdMovingNow/hmdMovedRecently on return.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun postureStateTreatsLargeDtGapAsContinuityReset() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val ps = PostureAndStandingState()
		val head = rig[TrackerPosition.HEAD]!!

		var nowNs = 12_000_000_000L
		for (k in 0 until 80) {
			nowNs += 5_000_000L
			head.position = Vector3((0.02 * sin(k * 0.1)).toFloat(), 1.65f, 0f)
			head.setRotation(yawQuatDeg(2.0 * sin(k * 0.1)))
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				tr.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(tr, nowNs)
			}
			ps.updateFromSkeleton(skel, nowNs)
		}
		assertTrue(ps.yStandValid && ps.hmdMovedRecently)
		val yBeforeGap = ps.yStandM

		// Simulate a 2.0 s pause/bypass gap while headset moved onto a table at 0.75 m (stationary)
		nowNs += 2_000_000_000L
		head.position = Vector3(0.5f, 0.75f, 0.5f)
		head.setRotation(Quaternion.IDENTITY)
		setLastDataTickNs(head, nowNs)
		for ((pos, tr) in rig) {
			if (pos == TrackerPosition.HEAD) continue
			setLastDataTickNs(tr, nowNs)
		}
		val steppedOnGap = ps.updateFromSkeleton(skel, nowNs)
		assertFalse(steppedOnGap, "dt > 0.5 s gap must trigger continuity reset and return false")
		assertFalse(ps.hmdMovingNow, "Gap reset must clear hmdMovingNow")
		assertFalse(ps.hmdMovedRecently, "Gap reset must clear hmdMovedRecently")
		assertEquals(yBeforeGap, ps.yStandM, 0.0, "Gap reset must preserve yStandM")

		// Subsequent stationary ticks at 0.75 m must NOT pulse hmdMovedRecently or drift yStandM
		for (k in 0 until 20) {
			nowNs += 5_000_000L
			setLastDataTickNs(head, nowNs)
			for ((pos, tr) in rig) {
				if (pos == TrackerPosition.HEAD) continue
				setLastDataTickNs(tr, nowNs)
			}
			ps.updateFromSkeleton(skel, nowNs)
		}
		assertFalse(ps.hmdMovedRecently, "Stationary post-gap ticks must not pulse hmdMovedRecently")
		assertEquals(yBeforeGap, ps.yStandM, 0.0, "Stationary post-gap HMD-on-table must not drift yStandM")
	}

	/**
	 * Invariant (Tier A acyclic off-head): PostureAndStandingState detects HMD-on-desk natively via
	 * FrontEndSignalBus with zero AutoHeadingRecovery dependency, preserves hysteresis across 24 fresh
	 * on-head 5 Hz ticks, clears once the on-head window matures, and flushes all off-head state and
	 * accumulators immediately when dtS > 0.5 s.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun postureStateDetectsHmdOffHeadNativelyViaBusAndFlushesOnLargeDtGap() {
		val bus = FrontEndSignalBus()
		val ps = PostureAndStandingState()
		val dt = 0.005
		val aW = DoubleArray(27)
		val rAdj = DoubleArray(81) { if (it % 9 == 0 || it % 9 == 4 || it % 9 == 8) 1.0 else 0.0 }
		val ages = DoubleArray(9)
		val pTable = doubleArrayOf(0.0, 0.85, 0.0)
		val qId = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val w = 2.0 * PI * 1.2

		for (k in 0 until 1400) {
			val t = k * dt
			aW[2 * 3 + 0] = 1.5 * sin(w * t)
			aW[2 * 3 + 1] = 1.2 * cos(w * t)
			val qCh = eulerYzxDeg(0.0, 25.0 * sin(w * t), 0.0)
			IkMath.quatToMat3(qCh, rAdj, 2 * 9)
			bus.stepDirect(
				dt = if (k > 0) dt else 0.0,
				aWorld9x3 = aW,
				rAdj9x9 = rAdj,
				pHmd3 = pTable,
				qHmd4 = qId,
				hmdFreshIn = true,
				ageMs9 = ages,
				hmdAgeMsIn = 0.0,
			)
			ps.stepFromRAdjAndBus(
				dtS = dt,
				phX = 0.0,
				phY = 0.85,
				phZ = 0.0,
				hasQHmd = true,
				qhX = 0.0,
				qhY = 0.0,
				qhZ = 0.0,
				qhW = 1.0,
				hmdAgeOk = true,
				rAdj81 = rAdj,
				hasWaist = true,
				sharedBus = bus,
			)
		}
		assertTrue(ps.hmdOffHead, "PostureAndStandingState must detect HMD-on-desk natively via FrontEndSignalBus")
		assertTrue(ps.getOh5HzWForTest() > 0, "5 Hz off-head write cursor must advance")
		assertTrue(ps.getOh25HzWForTest() > 0, "25 Hz off-head write cursor must advance")

		// Gap dtS > 0.5 s must flush off-head accumulators, cursors, and latched flag
		val flushed = ps.stepOffHead(
			dtS = 0.60,
			phX = 0.0,
			phY = 0.85,
			phZ = 0.0,
			hasQHmd = true,
			qhX = 0.0,
			qhY = 0.0,
			qhZ = 0.0,
			qhW = 1.0,
			hmdAgeOk = true,
			rAdj81 = rAdj,
			aF27 = bus.aF,
			ahF3 = bus.ahF,
			chUsable = bus.slotUsable[2],
			hmdUsable = bus.hmdSvfUsable,
		)
		assertFalse(flushed, "dtS > 0.5 s must return false")
		assertFalse(ps.hmdOffHead, "dtS > 0.5 s must clear hmdOffHead")
		assertEquals(0, ps.getOh5HzWForTest(), "dtS > 0.5 s must reset oh5HzW")
		assertEquals(0, ps.getOh25HzWForTest(), "dtS > 0.5 s must reset oh25HzW")
		assertEquals(0.0, ps.getOh5HzAccSForTest(), 0.0, "dtS > 0.5 s must reset oh5HzAccS")
		assertEquals(0.0, ps.getOh25HzAccSForTest(), 0.0, "dtS > 0.5 s must reset oh25HzAccS")
	}

	/**
	 * Invariant (Tier A acyclic consumers): With AutoHeadingRecovery disabled, PostureAndStandingState
	 * detects HMD-on-desk natively and propagates hmdOffHead acyclically to OTPE, AnalyticalSmoothSpine,
	 * OnlineMountingEstimator (including syncCouplingFromModules with autoHeading == null), and LegTweaks.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun acyclicOffHeadPropagatesToAllConsumersWithAutoHeadingDisabled() {
		// 1. Direct OnlineMountingEstimator.syncCouplingFromModules with autoHeading == null
		val psDirect = PostureAndStandingState()
		psDirect.stepDirect(0.005, 0.0, 1.60, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, true)
		assertTrue(psDirect.stepSeq > 0L && psDirect.hmdOffHead)
		val omDirect = OnlineMountingEstimator()
		omDirect.syncCouplingFromModules(null, null, null, sharedPosture = psDirect)
		assertTrue(omDirect.getAhOffHeadForTest(), "OME must propagate ps.hmdOffHead when autoHeading == null")
		psDirect.setHmdOffHead(false)
		omDirect.syncCouplingFromModules(null, null, null, sharedPosture = psDirect)
		assertFalse(omDirect.getAhOffHeadForTest(), "OME must clear ahOffHead when ps.hmdOffHead clears")

		// 2. Live coupled IkHeadingManager with autoHeading.enabled == false
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val mgr = skel.ikHeadingManager
		try {
			mgr.onFullReset()
			mgr.autoHeading.setEnabledState(false)
			mgr.trackerPositionEstimator.enabled = true
			mgr.onlineMounting.enabled = true
			mgr.analyticalSpine.enabled = true
			assertFalse(mgr.autoHeading.enabled, "AutoHeadingRecovery must be disabled for acyclic test")

			val head = rig[TrackerPosition.HEAD]!!
			var nowNs = 15_000_000_000L
			val dt = 0.02
			val dtNs = 20_000_000L

			// Establish standing baseline (3.0 s)
			for (k in 0 until 150) {
				nowNs += dtNs
				val t = k * dt
				head.position = Vector3((0.02 * sin(2.0 * t)).toFloat(), 1.65f, 0f)
				head.setRotation(yawQuatDeg(3.0 * sin(2.0 * t)))
				setLastDataTickNs(head, nowNs)
				for ((pos, tr) in rig) {
					if (pos == TrackerPosition.HEAD) continue
					tr.setRotation(Quaternion.IDENTITY)
					tr.setAcceleration(Vector3.NULL)
					setLastDataTickNs(tr, nowNs)
				}
				mgr.preUpdatePose(nowNs)
				mgr.applySpineIk(nowNs)
			}
			assertFalse(mgr.postureState.hmdOffHead, "On-head baseline must keep hmdOffHead == false")

			// Place HMD statically on desk at 0.85 m while body rotates and accelerates (16.5 s)
			val pTable = Vector3(0.3f, 0.85f, -0.5f)
			for (k in 0 until 825) {
				nowNs += dtNs
				val t = k * dt
				head.position = pTable
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				val qBody = yawQuatDeg(25.0 * sin(1.8 * t))
				for ((pos, tr) in rig) {
					if (pos == TrackerPosition.HEAD) continue
					tr.setRotation(qBody)
					if (pos == TrackerPosition.CHEST) {
						tr.setAcceleration(Vector3((1.2 * sin(4.5 * t)).toFloat(), 0f, 0f))
					} else {
						tr.setAcceleration(Vector3.NULL)
					}
					setLastDataTickNs(tr, nowNs)
				}
				mgr.preUpdatePose(nowNs)
				mgr.applySpineIk(nowNs)
			}

			assertTrue(mgr.postureState.hmdOffHead, "PostureAndStandingState must latch hmdOffHead with AHR disabled")
			assertTrue(mgr.trackerPositionEstimator.getExternalHmdOffHeadForTest(), "OTPE must see hmdOffHead with AHR disabled")
			assertTrue(mgr.onlineMounting.getAhOffHeadForTest(), "OME must see hmdOffHead with AHR disabled")
			assertTrue(mgr.analyticalSpine.getCachedAhOffHeadForTest(), "AnalyticalSmoothSpine must see hmdOffHead with AHR disabled")
			assertTrue(mgr.postureState.yStandM >= 1.55, "yStandM must not drift to desk height when AHR disabled")
		} finally {
			mgr.shutdown()
		}
	}

	/**
	 * Invariant (Live Bug #1): OTPE stepDirectGuarded preserves real extHmdOffHead and extE0Disturbed
	 * flags and latches e0DisturbCooldownS > 0.0 when disturbed.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun liveBug1OtpeStepDirectGuardedPreservesExtFlagsAndLatchesE0Cooldown() {
		val otpe = OnlineTrackerPositionEstimator()
		otpe.enabled = true
		val a27 = DoubleArray(27)
		val r81 = DoubleArray(81) { if (it % 9 == 0 || it % 9 == 4 || it % 9 == 8) 1.0 else 0.0 }
		val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
		val ages = DoubleArray(9)
		for (k in 0 until 350) {
			otpe.stepDirectGuarded(
				dt = 0.005,
				aWorld9x3 = a27,
				rAdj9x9 = r81,
				pHmd3 = pHmd,
				qHmd = Quaternion.IDENTITY,
				hmdAgeMs = 0.0,
				ageMs9 = ages,
				extHmdOffHead = true,
				extE0Disturbed = true,
			)
		}
		assertTrue(otpe.getExternalHmdOffHeadForTest(), "stepDirectGuarded must preserve extHmdOffHead = true")
		assertTrue(otpe.getExternalE0DisturbedForTest(), "stepDirectGuarded must preserve extE0Disturbed = true")
		assertTrue(otpe.getE0DisturbCooldownSForTest() > 0.0, "stepDirectGuarded must latch e0DisturbCooldownS > 0.0")
	}

	/**
	 * Invariant (Live Bug #2): On a 6T skeleton (no separate WAIST tracker), a HIP (slot 0) accel-polarity
	 * state change in IkHeadingManager resets BOTH slot 0 AND mirrored slot 1 on FrontEndSignalBus.
	 * Tier 1 parallel-safe; budget: 1 core / < 128 MB.
	 */
	@Test
	fun liveBug2SixTPolarityChangeResetsBothSlot0AndMirroredSlot1OnBus() {
		val trackers6T = listOf(
			makeHmd(0),
			makePhysicalImu(1, TrackerPosition.HIP),
			makePhysicalImu(2, TrackerPosition.CHEST),
			makePhysicalImu(3, TrackerPosition.LEFT_UPPER_LEG),
			makePhysicalImu(4, TrackerPosition.RIGHT_UPPER_LEG),
			makePhysicalImu(5, TrackerPosition.LEFT_LOWER_LEG),
			makePhysicalImu(6, TrackerPosition.RIGHT_LOWER_LEG),
		)
		val skel = makeSkeleton(trackers6T)
		val mgr = skel.ikHeadingManager
		try {
			mgr.frontEndBus.slotUsable[0] = true
			mgr.frontEndBus.slotUsable[1] = true
			mgr.frontEndBus.slotUsable[2] = true
			mgr.onAccelPolarityStateChanged(1 shl 0)
			assertFalse(mgr.frontEndBus.slotUsable[0], "Slot 0 must be reset on HIP polarity change")
			assertFalse(mgr.frontEndBus.slotUsable[1], "Mirrored slot 1 must also be reset on 6T HIP polarity change")
			assertTrue(mgr.frontEndBus.slotUsable[2], "Unrelated CHEST slot 2 must remain intact")
		} finally {
			mgr.shutdown()
		}
	}

	/**
	 * Invariant (PR Review P2): Calling IkHeadingManager.applyConfigToModules with sharkEnabled=true
	 * and all 4 pre-pose modules disabled resets frontEndBus continuity and postureState
	 * (stepSeq == 0L, hmdOffHead == false) so LegTweaks and AnalyticalSmoothSpine never consume
	 * stale frozen posture state.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU core, < 128 MB RAM.
	 */
	@Test
	fun applyConfigDisablingAllFourPrePoseModulesWithSharkOnResetsPostureState() {
		val rig = make9TrackerRig()
		val skel = makeSkeleton(rig.values.toList())
		val mgr = skel.ikHeadingManager
		try {
			mgr.onFullReset()
			var nowNs = 20_000_000_000L
			val head = rig[TrackerPosition.HEAD]!!
			for (k in 0 until 10) {
				nowNs += 5_000_000L
				head.position = Vector3((0.01 * sin(k * 0.2)).toFloat(), 1.65f, 0f)
				head.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(head, nowNs)
				for ((pos, tr) in rig) {
					if (pos == TrackerPosition.HEAD) continue
					tr.setRotation(Quaternion.IDENTITY)
					tr.setAcceleration(Vector3.NULL)
					setLastDataTickNs(tr, nowNs)
				}
				mgr.preUpdatePose(nowNs)
			}
			mgr.postureState.setHmdOffHead(true)
			assertTrue(mgr.postureState.stepSeq > 0L, "Expected non-zero postureState.stepSeq before disable")
			assertTrue(mgr.postureState.hmdOffHead, "Expected hmdOffHead == true before disable")
			assertTrue(mgr.frontEndBus.stepSeq > 0L, "Expected non-zero frontEndBus.stepSeq before disable")

			mgr.applyConfigToModules(
				IkHeadingConfig(
					sharkEnabled = true,
					autoHeadingEnabled = false,
					strapAdaptationEnabled = false,
					onlineMountingEnabled = false,
					poseDisagreementGuardEnabled = false,
				),
			)

			assertEquals(0L, mgr.postureState.stepSeq, "postureState.stepSeq must reset to 0L when all 4 pre-pose modules are disabled")
			assertFalse(mgr.postureState.hmdOffHead, "postureState.hmdOffHead must reset to false")
			assertEquals(0L, mgr.frontEndBus.stepSeq, "frontEndBus.stepSeq must reset to 0L")
		} finally {
			mgr.shutdown()
		}
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.child
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.edges
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.parent
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.ramp
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.MIN_EDGE_INFO
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkDefaults.UPRIGHT_FRAC_MIN
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The pose thread writes settled physical samples. The worker fits a 30 s
 * window, including its proposed reference angles, without changing any
 * live estimate. Only the pose thread accepts that proposal.
 */
internal class Svf4FastObserver {
	companion object {
		private const val PERIOD_NS = 40_000_000L
		private const val WINDOW_NS = 30_000_000_000L
		private const val WINDOW = 750

		// Leave room for concurrent writes during the worker's unlocked copy.
		private const val CAP = WINDOW + 16
		private const val NECK_BITS = 0x204
		private const val CHEST = 2
		private const val MIN_ROOM_INFO = MIN_EDGE_INFO * 0.5
		private const val MIN_TORSO_INFO = MIN_EDGE_INFO * 0.75
		private const val FULL_EDGE_INFO = MIN_EDGE_INFO + 101.25
		private const val TORSO_INFO_SCALE = 1.45
		private const val TORSO_KNEE_GAIN = (MIN_EDGE_INFO * TORSO_INFO_SCALE - MIN_EDGE_INFO) / (FULL_EDGE_INFO - MIN_EDGE_INFO)
		private const val SETTLE_NS = (OnlineTrackerPositionEstimator.RESET_WARMUP_S * 1e9).toLong()
		internal const val MAX_CAL_PAUSE_S = 10.0

		internal fun torsoLoopSupport(
			roomInfo: Double,
			direct: Double,
			viaWaist: Double,
			closureRad: Double,
			consistency: Double,
			scaleRad: Double,
		): Double {
			if (!(min(direct, viaWaist) > 0.0) || !closureRad.isFinite() || !(scaleRad > 0.0) || !scaleRad.isFinite()) return 0.0
			val closure = closureRad / scaleRad
			val agreementSupport = ramp(0.85, 0.95, consistency) / (1.0 + closure * closure)
			val yawInfo = min(roomInfo, min(direct, viaWaist))
			return agreementSupport * ramp(MIN_EDGE_INFO, FULL_EDGE_INFO, yawInfo)
		}

		// A resolved joint can use partial neck translation. Keep torso slots
		// continuous across MIN_EDGE_INFO by ramping 0 -> C5(180) over [135, 180]
		// while matching the full-strength curve above 180 and capping by the
		// weakest absolute link.
		internal fun nodeGain(slot: Int, local: Double, roomInfo: Double, strap: Double): Double {
			if (!local.isFinite() || !(strap > 0.0) || !strap.isFinite()) return 0.0
			val torso = slot in 0..2
			val minLocal = if (torso) MIN_TORSO_INFO else MIN_EDGE_INFO
			if (!(local > minLocal)) return 0.0
			val info = min(roomInfo, local)
			val infoScale = if (torso) TORSO_INFO_SCALE else 1.0
			val localGain = if (torso && local < MIN_EDGE_INFO) {
				TORSO_KNEE_GAIN * ramp(MIN_TORSO_INFO, MIN_EDGE_INFO, local)
			} else {
				((local * infoScale - MIN_EDGE_INFO) / (FULL_EDGE_INFO - MIN_EDGE_INFO)).coerceIn(0.0, 1.0)
			}
			val absoluteCap = ramp(MIN_ROOM_INFO, FULL_EDGE_INFO / infoScale, info)
			return strap * min(localGain, absoluteCap)
		}
	}

	class Reference {
		val relative = DoubleArray(9)
		val support = DoubleArray(9)
		var locked = false
		var fixed = false

		fun useCalibratedMounts() {
			fixed = true
			locked = true
			relative.fill(0.0)
			support.fill(1000.0)
		}

		fun copyFrom(other: Reference) {
			locked = other.locked
			fixed = other.fixed
			other.relative.copyInto(relative)
			other.support.copyInto(support)
		}
	}

	class Result(val generation: Long, val sampleNs: Long, val hasWaist: Boolean) {
		val reference = Reference()
		val angle = DoubleArray(9)
		val info = DoubleArray(9)
		val accepted = BooleanArray(9)
		var partialTorsoMask = 0
		val gain = DoubleArray(7)
		val unwind = DoubleArray(7)
		val boost = DoubleArray(7)
		var meanR = 0.0
		var motion = false
		var stable = false
		var weakMotion = false
		var torsoSupport = 0.0
		var computeMs = 0.0
		var revision = 0L
	}

	// No dynamic allocation on the producer. Keep large primitive arrays below 512 KiB.
	private class Frames(n: Int) {
		val time = LongArray(n)
		val mask = IntArray(n)
		val upright = BooleanArray(n)
		val acc = DoubleArray(n * 21)
		val rot = DoubleArray(n * 63)
		val forward = DoubleArray(n * 4)
		val neck = DoubleArray(n * 3)
		val slow = DoubleArray(n * 15)

		fun copy(src: Frames, start: Int, dest: Int, n: Int) {
			src.time.copyInto(time, dest, start, start + n)
			src.mask.copyInto(mask, dest, start, start + n)
			src.upright.copyInto(upright, dest, start, start + n)
			src.acc.copyInto(acc, dest * 21, start * 21, (start + n) * 21)
			src.rot.copyInto(rot, dest * 63, start * 63, (start + n) * 63)
			src.forward.copyInto(forward, dest * 4, start * 4, (start + n) * 4)
			src.neck.copyInto(neck, dest * 3, start * 3, (start + n) * 3)
			src.slow.copyInto(slow, dest * 15, start * 15, (start + n) * 15)
		}
	}

	private val ring = Frames(CAP)
	private val recent = Frames(WINDOW)
	private val seen = LongArray(10)
	private var write = 0L
	private var hasWaist = false
	private var count = 0
	private var generation = 0L
	private var nextNs = 0L
	private var firstNs = 0L
	private var resetNs = 0L
	private var alignWallNs = 0L
	private var pausedDuringCalNs = 0L
	private var lastActiveNs = 0L
	private var pauseShiftPending = false
	private var lastMotionNs = 0L
	private var lastCheckNs = 0L
	private var standNs = 0L
	private var sitNs = 0L
	private var lastSolvedNs = 0L
	private var prevSlipMask = 0
	private var prevGreenMask = 0
	private var prevVerifyMask = 0
	private var invalidStrapRevision = -1L
	private var strapStateInit = false
	private val previousRotation = DoubleArray(63)
	private var previousMask = 0
	private val reference = Reference()
	private val workerLock = Any()

	@Volatile
	private var pending: Result? = null

	var uprightFraction = 0.0
		private set
	var seated = false
		private set
	var moving = false
		private set
	var fillSec = 0.0
		private set
	var updates = 0L
		private set
	val locked get() = reference.locked
	val evaluated get() = lastSolvedNs > 0L

	/** Invalidate even a completed batch on any interruption, preserving physical calibration. */
	@Synchronized
	fun flush(reset: Boolean = false, fixed: Boolean = false, initialUpright: Boolean = true) {
		generation++
		pending = null
		nextNs = 0L
		count = 0
		lastMotionNs = 0L
		lastCheckNs = 0L
		lastSolvedNs = 0L
		standNs = 0L
		sitNs = 0L
		seated = false
		moving = false
		fillSec = 0.0
		previousMask = 0
		uprightFraction = if (initialUpright) 1.0 else 0.0
		seen.fill(0L)
		if (reset) {
			resetNs = 0L
			alignWallNs = 0L
			pausedDuringCalNs = 0L
			lastActiveNs = 0L
			pauseShiftPending = false
			prevSlipMask = 0
			prevGreenMask = 0
			prevVerifyMask = 0
			invalidStrapRevision = -1L
			strapStateInit = false
			reference.locked = false
			reference.fixed = false
			reference.relative.fill(0.0)
			reference.support.fill(0.0)
			if (fixed) reference.useCalibratedMounts()
		} else if (resetNs != 0L && lastActiveNs > 0L) {
			pauseShiftPending = true
		}
	}

	private fun observeStrapState(otpe: OnlineTrackerPositionEstimator) {
		var slipMask = 0
		var greenMask = 0
		var verifyMask = 0
		for (e in edges) {
			val bit = 1 shl e
			if (otpe.isEdgeSuspectedSlip(e)) slipMask = slipMask or bit
			if (otpe.isEdgeGreen(e)) greenMask = greenMask or bit
			if (otpe.isEdgeVerifying(e)) verifyMask = verifyMask or bit
		}
		if (strapStateInit) {
			val newlySlipped = (slipMask and prevSlipMask.inv()) != 0
			val lostGreen = (prevGreenMask and greenMask.inv()) != 0
			val enteredVerify = (verifyMask and prevVerifyMask.inv()) != 0
			if (newlySlipped || lostGreen || enteredVerify) {
				invalidStrapRevision = max(invalidStrapRevision, otpe.headingRevision)
			}
		}
		prevSlipMask = slipMask
		prevGreenMask = greenMask
		prevVerifyMask = verifyMask
		strapStateInit = true
	}

	fun isRevisionInvalidated(revision: Long): Boolean = revision < invalidStrapRevision

	@Synchronized
	fun sample(now: Long, bus: FrontEndSignalBus, posture: PostureAndStandingState, otpe: OnlineTrackerPositionEstimator, valid: Int) {
		observeStrapState(otpe)
		if (resetNs == 0L) {
			resetNs = now
			alignWallNs = now
			pausedDuringCalNs = 0L
			lastActiveNs = now
			pauseShiftPending = false
		} else if (pauseShiftPending) {
			val gapNs = if (now > lastActiveNs) now - lastActiveNs else 0L
			resetNs += gapNs
			pausedDuringCalNs += gapNs
			lastActiveNs = now
			pauseShiftPending = false
		} else if (now > lastActiveNs) {
			lastActiveNs = now
		}
		if (now < nextNs || now - resetNs < SETTLE_NS) return
		hasWaist = bus.hasWaist
		if (nextNs == 0L) {
			nextNs = now
			firstNs = now
		}
		nextNs += (1L + (now - nextNs) / PERIOD_NS) * PERIOD_NS

		// One contribution per physical sample. Retaining a rotation for the
		// display between packets is independent of admitting it as evidence.
		var mask = valid and 0x27f
		for (k in 0..6) {
			val stamp = bus.slotSampleNs[k]
			if (stamp <= seen[k]) mask = mask and (1 shl k).inv()
			if (stamp > seen[k]) seen[k] = stamp
		}
		if (bus.hmdSampleNs <= seen[9] || !bus.hmdTurnOk) mask = mask and (1 shl 9).inv()
		seen[9] = max(seen[9], bus.hmdSampleNs)
		val i = (write % CAP).toInt()
		ring.time[i] = now
		bus.aF.copyInto(ring.acc, i * 21, 0, 21)
		bus.kF.copyInto(ring.rot, i * 63, 0, 63)
		bus.ahF.copyInto(ring.neck, i * 3)
		if (otpe.comValid && mask and NECK_BITS == NECK_BITS) {
			mask = mask or (1 shl 10)
			otpe.aComCh.copyInto(ring.slow, i * 15, 0, 3)
			otpe.kComCh.copyInto(ring.slow, i * 15 + 3, 0, 9)
			otpe.ahCom.copyInto(ring.slow, i * 15 + 12, 0, 3)
		}
		for (side in 0..1) {
			val k = 3 + side
			val x = -bus.rAdjLatest[k * 9 + 2]
			val z = -bus.rAdjLatest[k * 9 + 8]
			val len = sqrt(x * x + z * z)
			val f = i * 4 + side * 2
			val inv = if (len.isFinite() && len > 1e-4) 1.0 / len else 0.0
			ring.forward[f] = x * inv
			ring.forward[f + 1] = z * inv
		}
		ring.mask[i] = mask
		val vertical = bus.aF[7]
		val norm2 = bus.aF[6] * bus.aF[6] + vertical * vertical + bus.aF[8] * bus.aF[8]
		ring.upright[i] = posture.uprightAhr
		if (norm2 > 3.2 * 3.2 || abs(vertical) > 2.8) ring.mask[i] = 0
		write++
		count = min(WINDOW, count + 1)
		fillSec = min(30.0, (now - firstNs + PERIOD_NS) * 1e-9)
		if (now - lastCheckNs >= 200_000_000L) {
			updateMotion(now, bus, posture)
			lastCheckNs = now
		}
	}

	// Use timestamps for both the 1.5 s posture EMA and the transition out of a long sit.
	private fun updateMotion(now: Long, bus: FrontEndSignalBus, posture: PostureAndStandingState) {
		var moved = posture.hmdMovingNow
		val valid = bus.orientationFreshMask and 0x7f
		for (k in 0..6) {
			if (valid and previousMask and (1 shl k) == 0) continue
			var sum = 0.0
			for (j in k * 9 until k * 9 + 9) {
				val d = bus.rAdjLatest[j] - previousRotation[j]
				sum += d * d
			}
			if (sum > 2.2e-4) moved = true
		}
		if (moved) lastMotionNs = now
		bus.rAdjLatest.copyInto(previousRotation, 0, 0, 63)
		previousMask = valid
		var weight = 0.0
		var up = 0.0
		var shortUp = 0
		var shortN = 0
		var power = 0.0
		var support = 0
		for (j in 1..min(count, 151)) {
			val i = ((write - j) % CAP).toInt()
			val age = (now - ring.time[i]) * 1e-9
			if (age > 6.0) break
			val w = exp(-age / 1.5)
			weight += w
			if (ring.upright[i]) up += w
			if (age <= 3.0) {
				shortN++
				if (ring.upright[i]) shortUp++
			}
			if (age < 2.0 && ring.upright[i] && ring.mask[i] and 4 != 0) {
				val off = i * 21 + 6
				power += ring.acc[off] * ring.acc[off] + ring.acc[off + 2] * ring.acc[off + 2]
				support++
			}
		}
		uprightFraction = if (weight > 0) up / weight else 0.0
		moving = support >= 12 && sqrt(power / support) in 0.20..1.50
		val hold = fillSec >= 2.0 && uprightFraction < UPRIGHT_FRAC_MIN
		if (hold && !seated) {
			generation++
			pending = null
		}
		seated = hold
		if (shortN > 0 && shortUp < 0.20 * shortN) {
			if (sitNs == 0L) sitNs = now
			if (now - sitNs >= 15_000_000_000L) standNs = 0L
		} else if (shortN > 0 && shortUp >= 0.80 * shortN) {
			if (sitNs != 0L && now - sitNs >= 15_000_000_000L) standNs = now
			sitNs = 0L
		}
	}

	/** Consume once, on the pose thread. A frame change or strap invalidation rejects stale results. */
	@Synchronized
	fun take(now: Long, otpe: OnlineTrackerPositionEstimator): Result? {
		observeStrapState(otpe)
		val result = pending ?: return null
		pending = null
		if (result.generation != generation ||
			seated ||
			result.sampleNs <= lastSolvedNs ||
			result.revision < invalidStrapRevision ||
			now - result.sampleNs !in 0L..HeadingActuator.SVF_DISPATCH_INTERVAL_NS
		) {
			return null
		}
		reference.copyFrom(result.reference)
		lastSolvedNs = result.sampleNs
		updates++
		return result
	}

	private var end = 0L
	private var n = 0
	private var startOfWalk = 0L
	private var elapsed = 0.0
	private var wallElapsed = 0.0
	private var pausedDuringCalS = 0.0
	private var stationary = false

	@Synchronized
	private fun snapshot(): Result? {
		if (pending != null || count < 25 || seated) return null
		end = write
		n = count
		val now = ring.time[((end - 1) % CAP).toInt()]
		if (now <= lastSolvedNs) return null
		stationary = lastSolvedNs > 0L && lastMotionNs <= lastSolvedNs
		startOfWalk = standNs
		elapsed = (now - resetNs) * 1e-9
		wallElapsed = (now - alignWallNs) * 1e-9
		pausedDuringCalS = pausedDuringCalNs * 1e-9
		val result = Result(generation, now, hasWaist)
		result.reference.copyFrom(reference)
		return result
	}

	fun solve(otpe: OnlineTrackerPositionEstimator, ledger: YawGaugeLedger?, skipStationary: Boolean): Boolean = synchronized(workerLock) {
		val result = snapshot() ?: return false
		if (!stationary || !skipStationary) {
			val start = ((end - n) % CAP).toInt()
			val first = min(CAP - start, n)
			recent.copy(ring, start, 0, first)
			if (first < n) recent.copy(ring, 0, first, n - first)
			// Fail closed if a newer frame could have overwritten the oldest row during copy.
			if (!copiedIntact(result)) return false
			val t0 = System.nanoTime()
			result.revision = otpe.copyHeadingSnapshot(lever, neckLever, strength)
			if (ledger == null) compensation.fill(0.0) else ledger.copyOmYawCompRad(compensation)
			estimate(result)
			result.computeMs = (System.nanoTime() - t0) * 1e-6
		} else {
			result.revision = otpe.headingRevision
		}
		stage(result)
	}

	@Synchronized
	private fun copiedIntact(result: Result) = generation == result.generation && write - end <= CAP - n

	@Synchronized
	private fun stage(result: Result): Boolean {
		if (generation != result.generation || seated) return false
		pending = result
		return true
	}

	private val lever = Array(9) { DoubleArray(6) }
	private val neckLever = DoubleArray(3)
	private val strength = DoubleArray(9)
	private val straps = DoubleArray(7)
	private val compensation = DoubleArray(7)
	private val fit = BodyHeading()
	private val rawInfo = DoubleArray(9)
	private val effInfo = DoubleArray(9)
	private val pathInfo = DoubleArray(7)
	private val correlation = DoubleArray(9)
	private val active = IntArray(WINDOW)
	private val weights = DoubleArray(WINDOW)
	private val solution = DoubleArray(2)
	private val xz2 = DoubleArray(WINDOW)
	private val keep = BooleanArray(WINDOW)
	private val forwardX = DoubleArray(WINDOW)
	private val forwardZ = DoubleArray(WINDOW)
	private var first = 0

	private class Joint {
		val x = DoubleArray(WINDOW)
		val y = DoubleArray(WINDOW)
		val z = DoubleArray(WINDOW)

		// Transfer filtered acceleration from the tracker to the anatomical joint.
		fun project(i: Int, acc: DoubleArray, a: Int, rot: DoubleArray, r: Int, lever: DoubleArray, off: Int) {
			val dx = lever[off]
			val dy = lever[off + 1]
			val dz = lever[off + 2]
			x[i] = acc[a] + rot[r] * dx + rot[r + 1] * dy + rot[r + 2] * dz
			y[i] = acc[a + 1] + rot[r + 3] * dx + rot[r + 4] * dy + rot[r + 5] * dz
			z[i] = acc[a + 2] + rot[r + 6] * dx + rot[r + 7] * dy + rot[r + 8] * dz
		}
	}

	private val a = Joint()
	private val b = Joint()

	/** Reject isolated impact bursts only if six seconds of usable movement remain. */
	private fun selectWindow(now: Long): Double {
		first = 0
		while (first < n && now - recent.time[first] >= WINDOW_NS) first++
		if (startOfWalk > 0L && now - startOfWalk <= WINDOW_NS) {
			var start = first
			while (start < n && recent.time[start] < startOfWalk - 2_000_000_000L) start++
			var up = 0
			for (i in start until n) if (recent.upright[i]) up++
			if (n - start >= 150 && up >= 0.70 * (n - start)) first = start
		}
		var sum = 0.0
		var m = 0
		for (i in first until n) {
			val o = i * 21 + 6
			val x = recent.acc[o]
			val z = recent.acc[o + 2]
			val measured = recent.mask[i] and 4 != 0
			xz2[i] = if (measured) x * x + z * z else Double.NaN
			if (recent.upright[i] && measured) {
				m++
				sum += sqrt(xz2[i])
			}
		}
		if (m < 25) return 0.0
		val raw = sum / m
		if (raw <= 0.95) return raw
		var clean = 0
		sum = 0.0
		for (i in first until n) {
			var power = 0.0
			var votes = 0
			for (j in max(first, i - 12)..min(n - 1, i + 12)) {
				if (!xz2[j].isFinite() || abs(recent.time[j] - recent.time[i]) > 500_000_000L) continue
				power += xz2[j]
				votes++
			}
			keep[i] = recent.upright[i] && votes > 0 && power <= 1.35 * 1.35 * votes
			if (keep[i] && xz2[i].isFinite()) {
				clean++
				sum += sqrt(xz2[i])
			}
		}
		if (clean < 150) return raw
		keep.copyInto(recent.upright, first, first, n)
		return sum / clean
	}

	private fun measureEdge(e: Int) {
		val p = parent[e]
		val c = child[e]
		val required = (1 shl p) or (1 shl c)
		val shin = e == 4 || e == 5
		var m = 0
		for (i in first until n) {
			if (!recent.upright[i] || recent.mask[i] and required != required) continue
			a.project(m, recent.acc, i * 21 + p * 3, recent.rot, i * 63 + p * 9, lever[e], 0)
			b.project(m, recent.acc, i * 21 + c * 3, recent.rot, i * 63 + c * 9, lever[e], 3)
			if (shin) {
				val f = i * 4 + (p - 3) * 2
				forwardX[m] = recent.forward[f]
				forwardZ[m] = recent.forward[f + 1]
			}
			m++
		}
		if (m < 25) return
		val angle = IkMath.huber2dYawAlignInto(a.x, a.z, b.x, b.z, m, active, weights, outInfo2 = solution)
		fit.delta[e] = wrapRad(angle - (compensation[c] - compensation[p]))
		val cos = cos(angle)
		val sin = sin(angle)
		var dot = 0.0
		var normA = 0.0
		var normB = 0.0
		var forward = 0.0
		var lateral = 0.0
		for (i in 0 until m) {
			val x = cos * b.x[i] + sin * b.z[i]
			val z = cos * b.z[i] - sin * b.x[i]
			val px = a.x[i]
			val pz = a.z[i]
			dot += px * x + a.y[i] * b.y[i] + pz * z
			normA += px * px + a.y[i] * a.y[i] + pz * pz
			normB += x * x + b.y[i] * b.y[i] + z * z
			if (shin && px * px + pz * pz + x * x + z * z > 0.25 * 0.25) {
				val w = 1.0 / max(0.5, sqrt((x - px) * (x - px) + (z - pz) * (z - pz)))
				val f = (px + x) * forwardX[i] + (pz + z) * forwardZ[i]
				val l = (pz + z) * forwardX[i] - (px + x) * forwardZ[i]
				forward += w * f * f
				lateral += w * l * l
			}
		}
		// Knee acceleration from planted-foot lateral sway cannot anchor a shin.
		val sagittal = if (shin) ramp(0.10, 0.26, forward / (forward + lateral)) else 1.0
		rawInfo[e] = solution[1] * sagittal
		correlation[e] = dot / (sqrt(normA * normB) + 1e-12)
	}

	private var roomYaw = 0.0
	private var roomInfo = 0.0
	private var slowR = 0.0

	private fun measureNeck(slow: Boolean) {
		val required = if (slow) NECK_BITS or (1 shl 10) else NECK_BITS
		var m = 0
		var powerA = 0.0
		var powerB = 0.0
		for (i in first until n) {
			if (!recent.upright[i] || recent.mask[i] and required != required) continue
			if (slow) {
				b.project(m, recent.slow, i * 15, recent.slow, i * 15 + 3, neckLever, 0)
				a.x[m] = recent.slow[i * 15 + 12]
				a.z[m] = recent.slow[i * 15 + 14]
			} else {
				b.project(m, recent.acc, i * 21 + 6, recent.rot, i * 63 + 18, neckLever, 0)
				a.x[m] = recent.neck[i * 3]
				a.z[m] = recent.neck[i * 3 + 2]
			}
			powerA += a.x[m] * a.x[m] + a.z[m] * a.z[m]
			powerB += b.x[m] * b.x[m] + b.z[m] * b.z[m]
			m++
		}
		if (!slow) {
			if (m < 25) return
			val angle = IkMath.huber2dYawAlignInto(a.x, a.z, b.x, b.z, m, active, weights, outInfo2 = solution)
			roomYaw = wrapRad(angle - compensation[CHEST])
			roomInfo = solution[1]
			return
		}
		if (m < 75 || powerA < m * 0.15 * 0.15 || powerB < m * 0.12 * 0.12) return
		val angle = IkMath.huber2dYawAlignInto(a.x, a.z, b.x, b.z, m, active, weights, 0.15, 6, 0.10, solution)
		val cs = cos(angle)
		val sn = sin(angle)
		var dot = 0.0
		for (i in 0 until m) {
			dot += a.x[i] * (cs * b.x[i] + sn * b.z[i]) + a.z[i] * (cs * b.z[i] - sn * b.x[i])
		}
		val r = dot / (sqrt(powerA * powerB) + 1e-12)
		val info = solution[1]
		if (info < 80.0 || r < 0.92) return
		val d = wrapRad(angle - compensation[CHEST] - roomYaw)
		// The two bands share the same sensors. Use the low band as corroboration,
		// not an independent extra observation of the room.
		if (roomInfo >= MIN_ROOM_INFO && abs(d) <= 10.0 * DEG_TO_RAD) {
			roomYaw = wrapRad(roomYaw + (2.0 * info / (roomInfo + 2.0 * info)) * d)
			roomInfo = max(roomInfo, 2.0 * info)
			slowR = r
		} else if (roomInfo < MIN_ROOM_INFO && r >= 0.95 && info >= 120.0) {
			roomYaw = wrapRad(angle - compensation[CHEST])
			roomInfo = 2.0 * info
			slowR = r
		}
	}

	private fun canCalibrate(ref: Reference): Boolean = !ref.fixed &&
		elapsed <= HeadingActuator.CAL_WINDOW_MAX_S &&
		wallElapsed <= HeadingActuator.CAL_WINDOW_MAX_S &&
		pausedDuringCalS <= MAX_CAL_PAUSE_S

	/**
	 * While the window grows from reset, the robust circular fit already
	 * includes earlier samples. Replace the reference rather than summing
	 * overlapping windows. Taper refinement as the window starts sliding.
	 * A late first observation may lock during the original reset interval.
	 */
	private fun updateReference(ref: Reference) {
		if (!canCalibrate(ref) || elapsed < 10.0) return
		val refine = ramp(35.0, 25.0, wallElapsed)
		for (e in edges) {
			if (rawInfo[e] < MIN_EDGE_INFO || !rawInfo[e].isFinite() || !fit.delta[e].isFinite()) continue
			val old = ref.support[e]
			val gain = if (old == 0.0) 1.0 else refine * min(1.0, rawInfo[e] / old)
			ref.relative[e] = wrapRad(ref.relative[e] + gain * wrapRad(fit.delta[e] - ref.relative[e]))
			ref.support[e] = old + gain * (rawInfo[e] - old)
			ref.locked = true
		}
	}

	private fun estimate(out: Result) {
		val energy = selectWindow(out.sampleNs)
		// Insufficient motion in a long window is different from a
		// measured inconsistency or a rejected impact.
		out.weakMotion = energy > 0.0 && energy < 0.20
		if (energy !in 0.20..1.25) return
		roomYaw = 0.0
		roomInfo = 0.0
		slowR = 0.0
		measureNeck(false)
		measureNeck(true)
		rawInfo.fill(0.0)
		effInfo.fill(0.0)
		correlation.fill(Double.NaN)
		fit.weight.fill(0.0)
		fit.info.fill(0.0)
		var total = 0.0
		var measured = 0
		for (e in edges) {
			measureEdge(e)
			if (!correlation[e].isFinite()) continue
			// A missing comparison has no vote. A measured disagreement does.
			if (e != 8 || (!correlation[0].isFinite() && !correlation[1].isFinite())) {
				total += correlation[e]
				measured++
			}
		}
		if (measured == 0) return
		out.meanR = total / measured
		if (out.meanR < 0.85) return
		out.motion = true
		val ref = out.reference
		updateReference(ref)
		out.stable = ref.locked && !canCalibrate(ref)
		if (roomInfo < MIN_ROOM_INFO) return
		for (e in edges) {
			val info = rawInfo[e]
			val r = correlation[e]
			if (!r.isFinite() || !info.isFinite() || r < 0.70) continue
			val eff = if (info < MIN_EDGE_INFO) {
				if ((e != 0 && e != 1 && e != 8) || info <= MIN_TORSO_INFO) continue
				// Use correlation to reduce the amount of partial support above the
				// existing torso knee. Calibration has already read the raw score.
				val coherence = ramp(0.88, 0.94, r)
				if (coherence <= 0.0) continue
				MIN_TORSO_INFO + (info - MIN_TORSO_INFO) * coherence
			} else {
				info
			}
			val calibrated = ref.support[e] >= MIN_EDGE_INFO
			if (ref.locked && !calibrated && canCalibrate(ref)) continue
			effInfo[e] = eff
			val baseline = if (calibrated) ref.support[e] else eff
			fit.delta[e] = wrapRad(fit.delta[e] - ref.relative[e])
			fit.info[e] = 2.0 * eff * baseline / (eff + baseline)
			val agreement = (min(r, 0.999) - 0.5) * 2.0
			fit.weight[e] = (fit.info[e] / 500.0).coerceIn(0.10, 3.0) * agreement * agreement
		}

		// A partial edge may connect a missing node. Never let it close a
		// loop against a stronger route or give a parallel support bonus.
		if (fit.weight[0] > 0.0 && fit.weight[1] > 0.0 && fit.weight[8] > 0.0) {
			val weaker = if (effInfo[0] <= effInfo[1]) 0 else 1
			val weakest = if (effInfo[weaker] <= effInfo[8]) weaker else 8
			if (effInfo[weakest] < MIN_EDGE_INFO) fit.weight[weakest] = 0.0
		}
		val scale = 6.0 * DEG_TO_RAD
		val connected = fit.solve(roomYaw, roomInfo, scale)
		val direct = edgeInfo(8)
		val viaWaist = min(edgeInfo(0), edgeInfo(1))
		// Near-rigid torso translation can constrain relative yaw while
		// some components of the six-dimensional lever are still unknown.
		// Require both routes, penalize disagreement on the fit's Cauchy
		// scale and retain only the better of these correlated supports.
		if (min(direct, viaWaist) > 0.0) {
			out.torsoSupport = torsoLoopSupport(
				roomInfo = roomInfo,
				direct = direct,
				viaWaist = viaWaist,
				closureRad = wrapRad(fit.delta[0] + fit.delta[1] - fit.delta[8]),
				consistency = min(agreement(8), min(agreement(0), agreement(1))),
				scaleRad = scale,
			)
		}
		BodyHeading.strapWeights(strength, out.hasWaist, straps, out.torsoSupport)
		val hip = max(direct, viaWaist) + 0.5 * min(direct, viaWaist)
		val waist = if (edgeInfo(1) > 0) edgeInfo(1) else min(edgeInfo(0), direct)
		val hipR = max(agreement(8), min(agreement(0), agreement(1)))
		for (k in 0..6) {
			pathInfo[k] = 0.0
			if (connected and (1 shl k) == 0) continue
			// Propagate support down the path. Excited knees cannot replace a missing hip or neck.
			val local = when (k) {
				0 -> hip
				1 -> waist
				2 -> roomInfo
				else -> min(pathInfo[parent[k - 1]], edgeInfo(k - 1))
			}
			if (k >= 3 && local < MIN_EDGE_INFO) continue
			pathInfo[k] = local
			val info = min(roomInfo, local)
			out.info[k] = info
			out.angle[k] = wrapRad(fit.yaw[k]) * RAD_TO_DEG
			val gain = nodeGain(k, local, roomInfo, straps[k])
			if (gain <= 0.0) continue
			out.gain[k] = gain
			out.accepted[k] = true
			if (k < 2 && local < MIN_EDGE_INFO) out.partialTorsoMask = out.partialTorsoMask or (1 shl k)
			val quality = when (k) {
				0 -> hipR
				1 -> max(agreement(1), min(agreement(0), agreement(8)))
				2 -> max(slowR, if (direct > 0.0) agreement(8) else out.meanR)
				else -> agreement(k - 1)
			}
			if (ref.locked && straps[k] >= 1.0) {
				// Crossing zero to acquire a well-resolved angle on the
				// opposite side should not require near-zero precision.
				// Keep the full movement, agreement and attachment checks.
				val acquisition = out.gain[k] * ramp(10.0, 15.0, abs(out.angle[k]))
				if (k != 2 || straps[0] >= 1.0) {
					out.unwind[k] = max(acquisition, ramp(240.0, 480.0, info)) * ramp(0.23, 0.37, energy) * ramp(0.85, 0.90, quality)
				}
				out.boost[k] = max(acquisition, ramp(300.0, 440.0, info) * ramp(280.0, 420.0, info))
			}
		}
	}

	private fun edgeInfo(e: Int) = if (fit.weight[e] > 0.0) effInfo[e] else 0.0

	private fun agreement(e: Int) = if (fit.weight[e] > 0.0) correlation[e] else 0.0
}

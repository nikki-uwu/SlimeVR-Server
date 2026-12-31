package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.ALL_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_OPT
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import kotlin.math.PI
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Brick 1 (Stage R4): Vectorized 48-op `O_24` / `-O_24` accelerometer polarity
 * verification using unprojected `d2(R_lin)/dt2`, cohort-matched common support,
 * private pre-filter trial confirmation, witness/persistence/conflict checks,
 * and single-sensor R2B + R3 re-filtering on confirmed proper flips.
 */
internal object CalibV34Polarity {

	private const val N_YAW = 12
	private const val N_FINE = 15
	private const val N_YAW_GRID = N_YAW * (N_FINE - 1)
	private const val RIDGE = 0.05
	private const val U_CAP = 0.45
	private const val EXC_THRESH = 0.35
	private const val MIN_EXC = 30
	private const val MAX_EXC = 220
	private const val N_OPS_PROPER = 24
	private const val N_OPS_ALL = 48

	// The original 15-point refinement has 14 intervals per coarse bin (168 yaws).
	private val YAW_GRID: DoubleArray = DoubleArray(N_YAW_GRID) { j ->
		-PI + j.toDouble() * (2.0 * PI / N_YAW_GRID.toDouble())
	}
	private val RY_GRID: DoubleArray = DoubleArray(N_YAW_GRID * 9).also { arr ->
		for (j in 0 until N_YAW_GRID) {
			IkMath.rotYMat3(YAW_GRID[j], arr, j * 9)
		}
	}

	private class PairPrecomp(
		val m: Int,
		val nOps: Int,
		val kk: DoubleArray, // m * 9
		val ar: DoubleArray, // m * 3
		val kr: DoubleArray, // m * 9
		val ktkK: DoubleArray, // 9
		val ktkR: DoubleArray, // 9
		val sKr99: DoubleArray, // 81: (i*3+j)*9 + (p*3+q)
		val sKAr93: DoubleArray, // 27: (i*3+j)*3 + p
		val vrR: DoubleArray, // 3
		val sumAr2: Double,
		val vkOp: DoubleArray, // nBaseOps * 3
		val sOpKr: DoubleArray, // nBaseOps * 27: op*27 + (a*3+b)*3 + c
		val sOpAr: DoubleArray, // nBaseOps * 9: op*9 + (a*3+b)
		val sumAk2: DoubleArray, // nBaseOps
	)

	private class EvalWork {
		val h6: DoubleArray = DoubleArray(36)
		val l6: DoubleArray = DoubleArray(36)
		val g6: DoubleArray = DoubleArray(6)
		val u6: DoubleArray = DoubleArray(6)
		val ktkr9: DoubleArray = DoubleArray(9)
		val vkR: DoubleArray = DoubleArray(3)
	}

	private class TrialResult(
		val ps: CalibV34PrecondSensor,
		val bs: CalibV34BandSensor,
	)

	private class AcceptedProposal(
		val op: Int,
		val ref: Int,
		val loss: Double,
		val base: Double,
		val power: Double,
		val trialPs: CalibV34PrecondSensor,
		val trialBs: CalibV34BandSensor,
		val sel: IntArray,
		val witnessMask: Int, // -1 = None; otherwise 12-bit sensor mask
	)

	private class CohortEntry(
		val sensorMask: Int,
		val targets: IntArray,
		val nTargets: Int,
	)

	fun verifyAndFixPolarity(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarityMode: String = "auto",
		priorPolarityO24Idx: IntArray? = null,
		priorPolarityQuarantinedMask: Int = 0,
	): CalibV34PolarityResult {
		val out = CalibV34PolarityResult()
		if (polarityMode == "off") return out

		val sensorMap = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		val connectedImus = IntArray(NUM_IMU)
		var nConn = 0

		// Check HEAD first, then IMUs in canonical ALL_IMU_ORDER.
		val headBs = resolveBandSensorWithK(precond, bodyBand, S_HEAD)
		if (headBs != null && countDerivObs(headBs.flags) >= MIN_EXC) {
			sensorMap[S_HEAD] = headBs
		}
		for (imu in ALL_IMU_ORDER) {
			val s = imuToSensor(imu)
			val ps = precond.sensors[s] ?: continue
			if (!ps.hasAcceleration) continue
			val bs = resolveBandSensorWithK(precond, bodyBand, s) ?: continue
			if (countDerivObs(bs.flags) >= MIN_EXC) {
				sensorMap[s] = bs
				connectedImus[nConn++] = imu
			}
		}
		if (nConn > 0) {
			scoreAndDecidePolarity(
				source,
				precond,
				bodyBand,
				sensorMap,
				connectedImus,
				nConn,
				polarityMode,
				out,
			)
		}

		// WP1 repeat-cal survival for present, unevaluated slots when prior polarity state exists.
		if (priorPolarityO24Idx != null || priorPolarityQuarantinedMask != 0) {
			applySurvivingPriors(
				source,
				precond,
				bodyBand,
				polarityMode,
				priorPolarityO24Idx,
				priorPolarityQuarantinedMask,
				out,
			)
		}
		return out
	}

	private fun applySurvivingPriors(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarityMode: String,
		priorPolarityO24Idx: IntArray?,
		priorPolarityQuarantinedMask: Int,
		out: CalibV34PolarityResult,
	) {
		for (imu in ALL_IMU_ORDER) {
			val s = imuToSensor(imu)
			val ps = precond.sensors[s] ?: continue
			if (!ps.present || !ps.hasAcceleration) continue
			if (out.evaluated[imu]) continue
			if ((priorPolarityQuarantinedMask and (1 shl imu)) != 0) {
				out.quarantined[imu] = true
				out.flipped[imu] = false
				out.opDet[imu] = -1
				out.opIdx[imu] = N_OPS_PROPER
				out.decision[imu] = "quarantine"
			} else if (priorPolarityO24Idx != null &&
				imu < priorPolarityO24Idx.size &&
				priorPolarityO24Idx[imu] in 1 until N_OPS_PROPER
			) {
				val pOp = priorPolarityO24Idx[imu]
				out.opIdx[imu] = pOp
				out.opDet[imu] = 1
				if (polarityMode == "quarantine") {
					out.quarantined[imu] = true
					out.flipped[imu] = false
					out.decision[imu] = "quarantine"
				} else {
					val trial = trialRawTransform(source, ps, bodyBand.sensors[s], imu, pOp)
					if (trial != null) {
						precond.sensors[s] = trial.ps
						bodyBand.sensors[s] = trial.bs
					}
					out.flipped[imu] = true
					out.quarantined[imu] = false
					out.decision[imu] = "correct"
				}
			}
		}
	}

	private fun resolveBandSensorWithK(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		sensorIdx: Int,
	): CalibV34BandSensor? {
		val existing = bodyBand.sensors[sensorIdx]
		if (existing != null && existing.k != null) return existing
		val ps = precond.sensors[sensorIdx] ?: return null
		if (!ps.present) return null
		return CalibV34Precond.filterSingleSensorBand(ps, BAND_BODY_3_5HZ, includeQuat = true, includeK = true)
	}

	private fun countDerivObs(flags: ByteArray): Int {
		var c = 0
		for (i in flags.indices) {
			if ((flags[i].toInt() and FLAG_DERIV_OBS) != 0) c++
		}
		return c
	}

	private fun buildComparisonCohorts(
		sensorMap: Array<CalibV34BandSensor?>,
		connectedImus: IntArray,
		nConn: Int,
		okBySensor: Array<BooleanArray?>,
		activeBySensor: Array<BooleanArray?>,
	): Array<CohortEntry> {
		val groupKeys = IntArray(nConn)
		val groupTargets = Array(nConn) { IntArray(nConn) }
		val groupCounts = IntArray(nConn)
		var nGroups = 0

		for (ci in 0 until nConn) {
			val imu = connectedImus[ci]
			val sImu = imuToSensor(imu)
			val okI = okBySensor[sImu]!!
			val actI = activeBySensor[sImu]!!
			var mask = 1 shl sImu
			for (s in 0 until NUM_SENSORS) {
				if (s == sImu || sensorMap[s] == null) continue
				val okS = okBySensor[s]!!
				val actS = activeBySensor[s]!!
				var cnt = 0
				for (i in okI.indices) {
					if (okI[i] && okS[i] && (actI[i] || actS[i])) {
						cnt++
						if (cnt >= MIN_EXC) break
					}
				}
				if (cnt >= MIN_EXC) mask = mask or (1 shl s)
			}
			if (Integer.bitCount(mask) <= 1) continue
			var gIdx = -1
			for (g in 0 until nGroups) {
				if (groupKeys[g] == mask) {
					gIdx = g
					break
				}
			}
			if (gIdx < 0) {
				gIdx = nGroups++
				groupKeys[gIdx] = mask
			}
			val pos = groupCounts[gIdx]++
			groupTargets[gIdx][pos] = imu
		}

		return Array(nGroups) { g ->
			CohortEntry(groupKeys[g], groupTargets[g], groupCounts[g])
		}
	}

	private fun collectSensorsFromMask(sensorMask: Int): IntArray {
		val cnt = Integer.bitCount(sensorMask)
		val arr = IntArray(cnt)
		var w = 0
		if ((sensorMask and (1 shl S_HEAD)) != 0) arr[w++] = S_HEAD
		for (imu in ALL_IMU_ORDER) {
			val s = imuToSensor(imu)
			if ((sensorMask and (1 shl s)) != 0) arr[w++] = s
		}
		return arr
	}

	private fun scoreAndDecidePolarity(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		sensorMap: Array<CalibV34BandSensor?>,
		connectedImus: IntArray,
		nConn: Int,
		polarityMode: String,
		out: CalibV34PolarityResult,
	) {
		val n = precond.nGrid
		val okBySensor = arrayOfNulls<BooleanArray>(NUM_SENSORS)
		val activeBySensor = arrayOfNulls<BooleanArray>(NUM_SENSORS)
		val excSqThresh = EXC_THRESH * EXC_THRESH
		for (s in 0 until NUM_SENSORS) {
			val bs = sensorMap[s] ?: continue
			val fl = bs.flags
			val ok = BooleanArray(n)
			val act = BooleanArray(n)
			for (i in 0 until n) {
				ok[i] = (fl[i].toInt() and FLAG_DERIV_OBS) != 0
				val ax = bs.ax[i].toDouble()
				val ay = bs.ay[i].toDouble()
				val az = bs.az[i].toDouble()
				act[i] = (ax * ax + ay * ay + az * az) > excSqThresh
			}
			okBySensor[s] = ok
			activeBySensor[s] = act
		}

		// R4 runs before tracker assignment. Infer the closest moving joint from
		// the data instead of treating opposite limbs as independent witnesses.
		// All alternatives for one sensor use the same times and signal energy.
		val cohorts = buildComparisonCohorts(sensorMap, connectedImus, nConn, okBySensor, activeBySensor)
		val accepted = arrayOfNulls<AcceptedProposal>(NUM_IMU)
		var acceptedSensorMask = 0
		var refutedIdentityMask = 0
		val refutedContext = arrayOfNulls<RefutedContext>(NUM_IMU)
		val work = EvalWork()

		for (cohort in cohorts) {
			val sensors = collectSensorsFromMask(cohort.sensorMask)
			val valid = BooleanArray(n) { true }
			for (s in sensors) {
				val okS = okBySensor[s]!!
				for (i in 0 until n) {
					if (valid[i] && !okS[i]) valid[i] = false
				}
			}

			val comparable = IntArray(cohort.nTargets)
			var nComp = 0
			for (ti in 0 until cohort.nTargets) {
				val imu = cohort.targets[ti]
				val sImu = imuToSensor(imu)
				val actI = activeBySensor[sImu]!!
				var okAllPartners = true
				for (t in sensors) {
					if (t == sImu) continue
					val actT = activeBySensor[t]!!
					var cnt = 0
					for (i in 0 until n) {
						if (valid[i] && (actI[i] || actT[i])) {
							cnt++
							if (cnt >= MIN_EXC) break
						}
					}
					if (cnt < MIN_EXC) {
						okAllPartners = false
						break
					}
				}
				if (okAllPartners) comparable[nComp++] = imu
			}
			if (nComp == 0) continue

			val sel = selectCohortSamples(valid, sensors, activeBySensor, n)
			val pairs = arrayOfNulls<DoubleArray>(NUM_SENSORS * NUM_SENSORS)
			for (s in sensors) {
				if (s == S_HEAD) continue
				val bsS = sensorMap[s]!!
				val psS = precond.sensors[s]!!
				for (t in sensors) {
					if (t == s) continue
					val bsT = sensorMap[t]!!
					pairs[s * NUM_SENSORS + t] = pairErrors(bsS, bsS.k!!, bsT, bsT.k!!, psS, sel, false, work)
				}
			}

			val energy = DoubleArray(NUM_SENSORS)
			for (s in sensors) {
				val bsS = sensorMap[s]!!
				var eSum = 0.0
				for (idx in sel) {
					val ax = bsS.ax[idx].toDouble()
					val ay = bsS.ay[idx].toDouble()
					val az = bsS.az[idx].toDouble()
					eSum += ax * ax + ay * ay + az * az
				}
				energy[s] = eSum
			}

			for (ci in 0 until nComp) {
				val imu = comparable[ci]
				val res = evaluateCohortTarget(
					source, precond, bodyBand, sensorMap,
					imu, sensors, sel, pairs, energy, work, out,
				)
				if (res.refuted) {
					refutedIdentityMask = refutedIdentityMask or (1 shl imu)
					refutedContext[imu] = res.refutedContext
				}
				if (res.proposal != null) {
					accepted[imu] = res.proposal
					acceptedSensorMask = acceptedSensorMask or (1 shl imuToSensor(imu))
				}
			}
		}

		// If changing A restores its link to B, but changing B fits another
		// partner, these are rival explanations for B. Compare the native
		// trials on identical ticks. No support or no separation rules out both.
		var conflictMask = 0
		val pairErr2 = DoubleArray(2)
		for (imu in 0 until NUM_IMU) {
			val prop = accepted[imu] ?: continue
			if (prop.ref < NUM_OPT) continue
			val refImu = prop.ref - NUM_OPT
			val rival = accepted[refImu] ?: continue
			val matched = prop.sel.contentEquals(rival.sel)
			if (!matched || prop.power <= 0.0 || rival.power <= 0.0) {
				conflictMask = conflictMask or (1 shl imu)
				conflictMask = conflictMask or (1 shl refImu)
				continue
			}
			// Compare each trial residual normalized by its own sensor energy.
			pairErr2[0] = prop.loss / prop.power
			pairErr2[1] = rival.loss / rival.power
			if (!separated(pairErr2, 0, 1.0)) {
				conflictMask = conflictMask or (1 shl imu)
			}
			if (!separated(pairErr2, 1, 1.0)) {
				conflictMask = conflictMask or (1 shl refImu)
			}
		}

		var appliedMask = 0
		var appliedSensorMask = 0
		for (imu in 0 until NUM_IMU) {
			val prop = accepted[imu] ?: continue
			if ((conflictMask and (1 shl imu)) != 0) continue
			if (prop.witnessMask >= 0 && (prop.witnessMask and acceptedSensorMask.inv()) == 0) continue
			appliedMask = appliedMask or (1 shl imu)
			val s = imuToSensor(imu)
			appliedSensorMask = appliedSensorMask or (1 shl s)
			val op = prop.op
			val det = if (op < N_OPS_PROPER) 1 else -1
			out.opIdx[imu] = op
			out.opDet[imu] = det
			out.r2Best[imu] = 1.0 - prop.loss / prop.power
			out.margin[imu] = (prop.base - prop.loss) / prop.power
			out.evaluated[imu] = true
			out.votes[imu] = 1
			if (det > 0 && polarityMode != "quarantine") {
				out.flipped[imu] = true
				out.quarantined[imu] = false
				out.decision[imu] = "correct"
				precond.sensors[s] = prop.trialPs
				bodyBand.sensors[s] = prop.trialBs
			} else {
				out.flipped[imu] = false
				out.quarantined[imu] = true
				out.decision[imu] = "quarantine"
			}
		}

		// Identity is decisively refuted relative to best[op], yet no single
		// non-identity map could be safely applied (tie, missing witness,
		// non-persistence, or conflict); quarantine instead of flowing on.
		// Do not let an applied (flipped or quarantined) partner contaminate
		// healthy peers with stale pre-flip pair errors.
		val refutedNotApplied = refutedIdentityMask and appliedMask.inv()
		for (imu in 0 until NUM_IMU) {
			if ((refutedNotApplied and (1 shl imu)) == 0) continue
			val ctx = refutedContext[imu]
			if (ctx != null && (appliedSensorMask and (1 shl ctx.ref)) != 0) {
				val sImu = imuToSensor(imu)
				val remBest = DoubleArray(N_OPS_ALL) { Double.POSITIVE_INFINITY }
				val remRefByOp = IntArray(N_OPS_ALL) { -1 }
				var hasRemaining = false
				for (t in ctx.sensors) {
					if (t == sImu || (appliedSensorMask and (1 shl t)) != 0) continue
					val errs = ctx.pairs[sImu * NUM_SENSORS + t] ?: continue
					hasRemaining = true
					for (k in 0 until N_OPS_ALL) {
						if (errs[k] < remBest[k]) {
							remBest[k] = errs[k]
							remRefByOp[k] = t
						}
					}
				}
				if (!hasRemaining) continue
				var remOp = 0
				for (k in 1 until N_OPS_ALL) {
					if (remBest[k] < remBest[remOp]) remOp = k
				}
				val remRef = remRefByOp[remOp]
				if (remRef < 0) continue
				val remBase = ctx.pairs[sImu * NUM_SENSORS + remRef]!![0]
				val r2Rem = 1.0 - remBase / ctx.power
				out.r2Identity[imu] = r2Rem
				out.r2Best[imu] = r2Rem
				val remJp = min(ctx.power, ctx.energy[remRef])
				if (remOp == 0) {
					if (separated(remBest, 0, remJp)) {
						out.decision[imu] = "identity"
						out.evaluated[imu] = true
					}
					continue
				}
				if (!isIdentityRefutedArray(remBest, remOp, remJp)) {
					continue
				}
				out.r2Best[imu] = 1.0 - remBest[remOp] / ctx.power
			}
			out.quarantined[imu] = true
			out.decision[imu] = "quarantine"
			out.evaluated[imu] = true
		}
	}

	private class RefutedContext(
		val ref: Int,
		val sensors: IntArray,
		val pairs: Array<DoubleArray?>,
		val energy: DoubleArray,
		val power: Double,
	)

	private class TargetEvalResult(
		val proposal: AcceptedProposal?,
		val refuted: Boolean,
		val refutedContext: RefutedContext? = null,
	)

	private fun evaluateCohortTarget(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		sensorMap: Array<CalibV34BandSensor?>,
		imu: Int,
		sensors: IntArray,
		sel: IntArray,
		pairs: Array<DoubleArray?>,
		energy: DoubleArray,
		work: EvalWork,
		out: CalibV34PolarityResult,
	): TargetEvalResult {
		val sImu = imuToSensor(imu)
		out.decision[imu] = "ambiguous"

		val best = DoubleArray(N_OPS_ALL) { Double.POSITIVE_INFINITY }
		val bestRefByOp = IntArray(N_OPS_ALL) { -1 }
		for (t in sensors) {
			if (t == sImu) continue
			val errs = pairs[sImu * NUM_SENSORS + t]!!
			for (k in 0 until N_OPS_ALL) {
				if (errs[k] < best[k]) {
					best[k] = errs[k]
					bestRefByOp[k] = t
				}
			}
		}

		var op = 0
		for (k in 1 until N_OPS_ALL) {
			if (best[k] < best[op]) op = k
		}
		val ref = bestRefByOp[op]
		val power = energy[sImu]
		if (power == 0.0 || ref < 0) {
			return TargetEvalResult(null, false)
		}

		val base = pairs[sImu * NUM_SENSORS + ref]!![0]
		val r2Id = 1.0 - base / power
		out.r2Identity[imu] = r2Id
		out.r2Best[imu] = r2Id
		val jointPower = min(power, energy[ref])
		if (op == 0) {
			if (separated(best, 0, jointPower)) {
				out.decision[imu] = "identity"
				out.evaluated[imu] = true
			}
			return TargetEvalResult(null, false)
		}

		// The filter and a rotating PCB-frame map do not commute. Confirm
		// the proposal on a private pre-filter trial, including reflections.
		val origPs = precond.sensors[sImu]!!
		val origBs = sensorMap[sImu]!!
		val ctx = RefutedContext(ref, sensors, pairs, energy, power)
		val trial = trialRawTransform(source, origPs, bodyBand.sensors[sImu], imu, op)
			?: return TargetEvalResult(
				null,
				isIdentityRefuted(best[0], best[op], jointPower, N_OPS_ALL),
				ctx,
			)

		val trialBs = trial.bs
		for (idx in sel) {
			if ((trialBs.flags[idx].toInt() and FLAG_DERIV_OBS) == 0) {
				return TargetEvalResult(
					null,
					isIdentityRefuted(best[0], best[op], jointPower, N_OPS_ALL),
					ctx,
				)
			}
		}

		val refBs = sensorMap[ref]!!
		val origK = origBs.k!!
		val refK = refBs.k!!
		val trialErrors = pairErrors(trialBs, origK, refBs, refK, trial.ps, sel, false, work)
		val loss = trialErrors[0]
		best[op] = loss
		if (!separated(best, op, jointPower) || !separated(trialErrors, 0, jointPower)) {
			return TargetEvalResult(
				null,
				isIdentityRefuted(best[0], loss, jointPower, N_OPS_ALL),
				ctx,
			)
		}

		// The other endpoint may explain the very same mismatch. For -I
		// the two fits are exactly equivalent. Resolve it only with a third
		// independently moving link that anchors the reference at identity.
		var witnessMask = -1
		if (ref != S_HEAD) {
			val revErrors = pairs[ref * NUM_SENSORS + sImu]!!
			var revMinNonId = Double.POSITIVE_INFINITY
			for (k in 1 until N_OPS_ALL) {
				if (revErrors[k] < revMinNonId) revMinNonId = revErrors[k]
			}
			if (revMinNonId - loss <= loss) {
				witnessMask = computeIdentityWitnessMask(pairs, sImu, ref, sensors, energy)
				if (witnessMask == 0) {
					return TargetEvalResult(
						null,
						isIdentityRefuted(best[0], loss, jointPower, N_OPS_ALL),
						ctx,
					)
				}
			}
		}

		if (!isPersistent(origBs, trialBs, origK, refBs, refK, origPs, trial.ps, sel, work)) {
			return TargetEvalResult(
				null,
				isIdentityRefuted(best[0], loss, jointPower, N_OPS_ALL),
				ctx,
			)
		}

		val refuted = isIdentityRefuted(best[0], loss, jointPower, N_OPS_ALL)
		return TargetEvalResult(
			AcceptedProposal(
				op = op,
				ref = ref,
				loss = loss,
				base = base,
				power = power,
				trialPs = trial.ps,
				trialBs = trialBs,
				sel = sel,
				witnessMask = witnessMask,
			),
			refuted,
			if (refuted) ctx else null,
		)
	}

	private fun selectCohortSamples(
		valid: BooleanArray,
		sensors: IntArray,
		activeBySensor: Array<BooleanArray?>,
		n: Int,
	): IntArray {
		var nHigh = 0
		for (i in 0 until n) {
			if (!valid[i]) continue
			var anyAct = false
			for (s in sensors) {
				if (activeBySensor[s]!![i]) {
					anyAct = true
					break
				}
			}
			if (anyAct) nHigh++
		}
		val high = IntArray(nHigh)
		var w = 0
		for (i in 0 until n) {
			if (!valid[i]) continue
			var anyAct = false
			for (s in sensors) {
				if (activeBySensor[s]!![i]) {
					anyAct = true
					break
				}
			}
			if (anyAct) high[w++] = i
		}
		if (nHigh <= MAX_EXC) return high
		return IntArray(MAX_EXC) { k ->
			val pos = floor(k.toDouble() * (nHigh - 1).toDouble() / (MAX_EXC - 1).toDouble()).toInt()
			high[pos.coerceIn(0, nHigh - 1)]
		}
	}

	private fun separated(errors: DoubleArray, index: Int, power: Double): Boolean {
		if (!power.isFinite() || power <= 0.0) return false
		val loss = errors[index]
		if (!loss.isFinite()) return false
		var rival = Double.POSITIVE_INFINITY
		for (i in errors.indices) {
			val v = errors[i]
			if (!v.isFinite()) return false
			if (i != index && v < rival) rival = v
		}
		return loss < power && (rival - loss) > loss + Math.ulp(power) * errors.size.toDouble()
	}

	private fun isIdentityRefuted(best0: Double, lossOp: Double, jointPower: Double, nOps: Int): Boolean {
		if (!best0.isFinite() || !lossOp.isFinite() || !jointPower.isFinite() || jointPower <= 0.0) return false
		return lossOp < jointPower && (best0 - lossOp) > lossOp + Math.ulp(jointPower) * nOps.toDouble()
	}

	private fun isIdentityRefutedArray(errors: DoubleArray, op: Int, jointPower: Double): Boolean {
		if (!jointPower.isFinite() || jointPower <= 0.0) return false
		for (v in errors) {
			if (!v.isFinite()) return false
		}
		val lossOp = errors[op]
		return lossOp < jointPower && (errors[0] - lossOp) > lossOp + Math.ulp(jointPower) * errors.size.toDouble()
	}

	private fun computeIdentityWitnessMask(
		pairs: Array<DoubleArray?>,
		sourceSensor: Int,
		refSensor: Int,
		sensors: IntArray,
		energy: DoubleArray,
	): Int {
		var mask = 0
		for (u in sensors) {
			if (u == refSensor || u == sourceSensor) continue
			val errs = pairs[refSensor * NUM_SENSORS + u] ?: continue
			if (separated(errs, 0, min(energy[refSensor], energy[u]))) {
				mask = mask or (1 shl u)
			}
		}
		return mask
	}

	private fun isPersistent(
		origBs: CalibV34BandSensor,
		trialBs: CalibV34BandSensor,
		kk: Array<FloatArray>,
		refBs: CalibV34BandSensor,
		kr: Array<FloatArray>,
		origPs: CalibV34PrecondSensor,
		trialPs: CalibV34PrecondSensor,
		sel: IntArray,
		work: EvalWork,
	): Boolean {
		val m = sel.size
		if (m < 4) return false
		val cum = DoubleArray(m)
		var sum = 0.0
		for (t in 0 until m) {
			val idx = sel[t]
			val dx = trialBs.ax[idx].toDouble() - origBs.ax[idx].toDouble()
			val dy = trialBs.ay[idx].toDouble() - origBs.ay[idx].toDouble()
			val dz = trialBs.az[idx].toDouble() - origBs.az[idx].toDouble()
			if (!dx.isFinite() || !dy.isFinite() || !dz.isFinite()) return false
			sum += dx * dx + dy * dy + dz * dz
			cum[t] = sum
		}
		if (!sum.isFinite() || sum <= 0.0) return false
		val half = sum * 0.5
		var k = 0
		while (k < m && cum[k] < half) k++
		val split = k + 1
		if (split < 2 || m - split < 2) return false
		val part1 = sel.copyOfRange(0, split)
		val part2 = sel.copyOfRange(split, m)
		val old1 = pairErrors(origBs, kk, refBs, kr, origPs, part1, true, work)[0]
		val new1 = pairErrors(trialBs, kk, refBs, kr, trialPs, part1, true, work)[0]
		if (!(old1.isFinite() && new1.isFinite() && new1 < old1)) return false
		val old2 = pairErrors(origBs, kk, refBs, kr, origPs, part2, true, work)[0]
		val new2 = pairErrors(trialBs, kk, refBs, kr, trialPs, part2, true, work)[0]
		return old2.isFinite() && new2.isFinite() && new2 < old2
	}

	private fun copyPrecondSensorForTrial(ps: CalibV34PrecondSensor): CalibV34PrecondSensor = CalibV34PrecondSensor(
		sensorIdx = ps.sensorIdx,
		isOptical = ps.isOptical,
		hasAcceleration = ps.hasAcceleration,
		present = ps.present,
		nGrid = ps.nGrid,
		qx = ps.qx,
		qy = ps.qy,
		qz = ps.qz,
		qw = ps.qw,
		vx = ps.vx.copyOf(),
		vy = ps.vy.copyOf(),
		vz = ps.vz.copyOf(),
		omegaMagDps = ps.omegaMagDps.copyOf(),
		flags = ps.flags.copyOf(),
		bqFlags = ps.bqFlags?.copyOf(),
		droppedBaseBad = ps.droppedBaseBad,
		droppedArtifactFault = ps.droppedArtifactFault,
		validRawCount = ps.validRawCount,
	)

	private fun trialRawTransform(
		source: CalibV34RawSensorSource,
		ps: CalibV34PrecondSensor,
		prevBs: CalibV34BandSensor?,
		imu: Int,
		opIdx: Int,
	): TrialResult? {
		val s = imuToSensor(imu)
		val raw = source.loadSensor(s) ?: return null
		val hyg = CalibV34Precond.detectRawValidMask(raw, isHead = false)

		val n = raw.nRaw
		val axCorr = raw.vx.copyOf()
		val ayCorr = raw.vy.copyOf()
		val azCorr = raw.vz.copyOf()
		val r9 = DoubleArray(9)
		val aLoc = DoubleArray(3)
		val aRot = DoubleArray(3)
		val aOut = DoubleArray(3)
		val baseOp = if (opIdx < N_OPS_PROPER) opIdx else opIdx - N_OPS_PROPER
		val sign = if (opIdx < N_OPS_PROPER) 1.0 else -1.0
		val oOff = baseOp * 9
		for (r in 0 until n) {
			val qx = raw.qx[r].toDouble()
			val qy = raw.qy[r].toDouble()
			val qz = raw.qz[r].toDouble()
			val qw = raw.qw[r].toDouble()
			val ax = raw.vx[r].toDouble()
			val ay = raw.vy[r].toDouble()
			val az = raw.vz[r].toDouble()
			if (!qx.isFinite() ||
				!qy.isFinite() ||
				!qz.isFinite() ||
				!qw.isFinite() ||
				!ax.isFinite() ||
				!ay.isFinite() ||
				!az.isFinite()
			) {
				continue
			}
			val qn = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (qn <= 1e-12) continue
			IkMath.quatToMat3(qx, qy, qz, qw, r9, 0)
			IkMath.mat3MulTransVec(r9, 0, ax, ay, az, aLoc, 0)
			IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, aLoc[0], aLoc[1], aLoc[2], aRot, 0)
			IkMath.mat3MulVec(r9, 0, sign * aRot[0], sign * aRot[1], sign * aRot[2], aOut, 0)
			axCorr[r] = aOut[0].toFloat()
			ayCorr[r] = aOut[1].toFloat()
			azCorr[r] = aOut[2].toFloat()
		}

		val trialPs = copyPrecondSensorForTrial(ps)
		val clockLoss = CalibV34Precond.computeClockLoss(raw)
		CalibV34Precond.updateImuLinAcc100Hz(
			trialPs,
			raw.tSampleAccS,
			axCorr,
			ayCorr,
			azCorr,
			hyg.valid,
			hyg.artifactBad,
			clockLoss,
		)
		val wantQuat = prevBs?.qx != null
		val wantK = prevBs?.k != null
		val trialBs = CalibV34Precond.filterSingleSensorBand(
			trialPs,
			BAND_BODY_3_5HZ,
			includeQuat = wantQuat,
			includeK = wantK,
		)
		return TrialResult(trialPs, trialBs)
	}

	private fun pairErrors(
		candBs: CalibV34BandSensor,
		candK: Array<FloatArray>,
		refBs: CalibV34BandSensor,
		refK: Array<FloatArray>,
		candPs: CalibV34PrecondSensor,
		sel: IntArray,
		identityOnly: Boolean,
		work: EvalWork,
	): DoubleArray {
		val nOps = if (identityOnly) 1 else N_OPS_ALL
		val pc = buildPairPrecomp(sel, candBs, candK, candPs, refBs, refK, identityOnly)
		val bestEByOp = DoubleArray(nOps) { Double.POSITIVE_INFINITY }
		val rDiag = RIDGE * pc.m.toDouble()
		for (yi in 0 until N_YAW_GRID) {
			val ryOff = yi * 9
			if (!factorYawSystem(pc, RY_GRID, ryOff, rDiag, work)) continue
			for (op in 0 until nOps) {
				val eVal = solveSingleOpAtFactoredYaw(pc, RY_GRID, ryOff, op, rDiag, work)
				if (eVal < bestEByOp[op]) bestEByOp[op] = eVal
			}
		}
		return bestEByOp
	}

	private fun buildPairPrecomp(
		sel: IntArray,
		candBs: CalibV34BandSensor,
		candK: Array<FloatArray>,
		candPs: CalibV34PrecondSensor,
		refBs: CalibV34BandSensor,
		refK: Array<FloatArray>,
		identityOnly: Boolean,
	): PairPrecomp {
		val m = sel.size
		val nOps = if (identityOnly) 1 else N_OPS_ALL
		val nBaseOps = if (identityOnly) 1 else N_OPS_PROPER
		val ar = DoubleArray(m * 3)
		var sumAr2 = 0.0
		val kk = DoubleArray(m * 9)
		val kr = DoubleArray(m * 9)
		for (t in 0 until m) {
			val idx = sel[t]
			val x = refBs.ax[idx].toDouble()
			val y = refBs.ay[idx].toDouble()
			val z = refBs.az[idx].toDouble()
			ar[t * 3 + 0] = x
			ar[t * 3 + 1] = y
			ar[t * 3 + 2] = z
			sumAr2 += x * x + y * y + z * z
			val base = t * 9
			for (c in 0 until 9) {
				kk[base + c] = candK[c][idx].toDouble()
				kr[base + c] = refK[c][idx].toDouble()
			}
		}

		val opStride = m * 3
		val akBase = DoubleArray(nBaseOps * opStride)
		if (identityOnly) {
			for (t in 0 until m) {
				val idx = sel[t]
				val t3 = t * 3
				akBase[t3 + 0] = candBs.ax[idx].toDouble()
				akBase[t3 + 1] = candBs.ay[idx].toDouble()
				akBase[t3 + 2] = candBs.az[idx].toDouble()
			}
		} else {
			val qxArr = candBs.qx ?: candPs.qx
			val qyArr = candBs.qy ?: candPs.qy
			val qzArr = candBs.qz ?: candPs.qz
			val qwArr = candBs.qw ?: candPs.qw
			val rc = DoubleArray(9)
			val acLoc = DoubleArray(3)
			val vLoc = DoubleArray(3)
			val vWorld = DoubleArray(3)
			for (t in 0 until m) {
				val idx = sel[t]
				val ax = candBs.ax[idx].toDouble()
				val ay = candBs.ay[idx].toDouble()
				val az = candBs.az[idx].toDouble()
				val t3 = t * 3
				akBase[t3 + 0] = ax
				akBase[t3 + 1] = ay
				akBase[t3 + 2] = az
				IkMath.quatToMat3(
					qxArr[idx].toDouble(),
					qyArr[idx].toDouble(),
					qzArr[idx].toDouble(),
					qwArr[idx].toDouble(),
					rc,
					0,
				)
				IkMath.mat3MulTransVec(rc, 0, ax, ay, az, acLoc, 0)
				for (op in 1 until N_OPS_PROPER) {
					IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, op * 9, acLoc[0], acLoc[1], acLoc[2], vLoc, 0)
					IkMath.mat3MulVec(rc, 0, vLoc[0], vLoc[1], vLoc[2], vWorld, 0)
					val pOff = op * opStride + t3
					akBase[pOff + 0] = vWorld[0]
					akBase[pOff + 1] = vWorld[1]
					akBase[pOff + 2] = vWorld[2]
				}
			}
		}

		val ktkK = DoubleArray(9)
		val ktkR = DoubleArray(9)
		val sKr99 = DoubleArray(81)
		val sKAr93 = DoubleArray(27)
		val vrR = DoubleArray(3)
		accumulateSharedMoments(m, kk, kr, ar, ktkK, ktkR, sKr99, sKAr93, vrR)

		val vkOp = DoubleArray(nBaseOps * 3)
		val sOpKr = DoubleArray(nBaseOps * 27)
		val sOpAr = DoubleArray(nBaseOps * 9)
		val sumAk2 = DoubleArray(nBaseOps)
		accumulateOpMoments(m, nBaseOps, opStride, akBase, kk, kr, ar, vkOp, sOpKr, sOpAr, sumAk2)

		return PairPrecomp(
			m = m,
			nOps = nOps,
			kk = kk,
			ar = ar,
			kr = kr,
			ktkK = ktkK,
			ktkR = ktkR,
			sKr99 = sKr99,
			sKAr93 = sKAr93,
			vrR = vrR,
			sumAr2 = sumAr2,
			vkOp = vkOp,
			sOpKr = sOpKr,
			sOpAr = sOpAr,
			sumAk2 = sumAk2,
		)
	}

	private fun accumulateSharedMoments(
		m: Int,
		kk: DoubleArray,
		kr: DoubleArray,
		ar: DoubleArray,
		ktkK: DoubleArray,
		ktkR: DoubleArray,
		sKr99: DoubleArray,
		sKAr93: DoubleArray,
		vrR: DoubleArray,
	) {
		for (t in 0 until m) {
			val kBase = t * 9
			val aBase = t * 3
			for (i in 0 until 3) {
				val ki0 = kk[kBase + i * 3 + 0]
				val ki1 = kk[kBase + i * 3 + 1]
				val ki2 = kk[kBase + i * 3 + 2]
				val ri0 = kr[kBase + i * 3 + 0]
				val ri1 = kr[kBase + i * 3 + 1]
				val ri2 = kr[kBase + i * 3 + 2]
				val ari = ar[aBase + i]
				ktkK[0] += ki0 * ki0
				ktkK[1] += ki0 * ki1
				ktkK[2] += ki0 * ki2
				ktkK[4] += ki1 * ki1
				ktkK[5] += ki1 * ki2
				ktkK[8] += ki2 * ki2
				ktkR[0] += ri0 * ri0
				ktkR[1] += ri0 * ri1
				ktkR[2] += ri0 * ri2
				ktkR[4] += ri1 * ri1
				ktkR[5] += ri1 * ri2
				ktkR[8] += ri2 * ri2
				vrR[0] += ri0 * ari
				vrR[1] += ri1 * ari
				vrR[2] += ri2 * ari
				for (j in 0 until 3) {
					val rj0 = kr[kBase + j * 3 + 0]
					val rj1 = kr[kBase + j * 3 + 1]
					val rj2 = kr[kBase + j * 3 + 2]
					val ij9 = (i * 3 + j) * 9
					sKr99[ij9 + 0] += ki0 * rj0
					sKr99[ij9 + 1] += ki0 * rj1
					sKr99[ij9 + 2] += ki0 * rj2
					sKr99[ij9 + 3] += ki1 * rj0
					sKr99[ij9 + 4] += ki1 * rj1
					sKr99[ij9 + 5] += ki1 * rj2
					sKr99[ij9 + 6] += ki2 * rj0
					sKr99[ij9 + 7] += ki2 * rj1
					sKr99[ij9 + 8] += ki2 * rj2
					val arj = ar[aBase + j]
					val ij3 = (i * 3 + j) * 3
					sKAr93[ij3 + 0] += ki0 * arj
					sKAr93[ij3 + 1] += ki1 * arj
					sKAr93[ij3 + 2] += ki2 * arj
				}
			}
		}
		ktkK[3] = ktkK[1]
		ktkK[6] = ktkK[2]
		ktkK[7] = ktkK[5]
		ktkR[3] = ktkR[1]
		ktkR[6] = ktkR[2]
		ktkR[7] = ktkR[5]
	}

	private fun accumulateOpMoments(
		m: Int,
		nBaseOps: Int,
		opStride: Int,
		akBase: DoubleArray,
		kk: DoubleArray,
		kr: DoubleArray,
		ar: DoubleArray,
		vkOp: DoubleArray,
		sOpKr: DoubleArray,
		sOpAr: DoubleArray,
		sumAk2: DoubleArray,
	) {
		for (op in 0 until nBaseOps) {
			val pBase = op * opStride
			val vkOff = op * 3
			val skrOff = op * 27
			val sarOff = op * 9
			var sAk2 = 0.0
			for (t in 0 until m) {
				val t3 = pBase + t * 3
				val kBase = t * 9
				val aBase = t * 3
				val ak0 = akBase[t3 + 0]
				val ak1 = akBase[t3 + 1]
				val ak2 = akBase[t3 + 2]
				sAk2 += ak0 * ak0 + ak1 * ak1 + ak2 * ak2
				vkOp[vkOff + 0] += ak0 * kk[kBase + 0] + ak1 * kk[kBase + 3] + ak2 * kk[kBase + 6]
				vkOp[vkOff + 1] += ak0 * kk[kBase + 1] + ak1 * kk[kBase + 4] + ak2 * kk[kBase + 7]
				vkOp[vkOff + 2] += ak0 * kk[kBase + 2] + ak1 * kk[kBase + 5] + ak2 * kk[kBase + 8]
				val ar0 = ar[aBase + 0]
				val ar1 = ar[aBase + 1]
				val ar2 = ar[aBase + 2]
				sOpAr[sarOff + 0] += ak0 * ar0
				sOpAr[sarOff + 1] += ak0 * ar1
				sOpAr[sarOff + 2] += ak0 * ar2
				sOpAr[sarOff + 3] += ak1 * ar0
				sOpAr[sarOff + 4] += ak1 * ar1
				sOpAr[sarOff + 5] += ak1 * ar2
				sOpAr[sarOff + 6] += ak2 * ar0
				sOpAr[sarOff + 7] += ak2 * ar1
				sOpAr[sarOff + 8] += ak2 * ar2
				for (a in 0 until 3) {
					val aka = akBase[t3 + a]
					for (b in 0 until 3) {
						val dst = skrOff + (a * 3 + b) * 3
						val kb = kBase + b * 3
						sOpKr[dst + 0] += aka * kr[kb + 0]
						sOpKr[dst + 1] += aka * kr[kb + 1]
						sOpKr[dst + 2] += aka * kr[kb + 2]
					}
				}
			}
			sumAk2[op] = sAk2
		}
	}

	private fun factorYawSystem(
		pc: PairPrecomp,
		ryArr: DoubleArray,
		ryOff: Int,
		rDiag: Double,
		w: EvalWork,
	): Boolean {
		val ktkr = w.ktkr9
		for (c in 0 until 9) ktkr[c] = 0.0
		for (k in 0 until 9) {
			val rv = ryArr[ryOff + k]
			if (rv == 0.0) continue
			val sOff = k * 9
			for (c in 0 until 9) ktkr[c] += rv * pc.sKr99[sOff + c]
		}
		val h = w.h6
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				val diagAdd = if (r == c) rDiag else 0.0
				h[r * 6 + c] = pc.ktkK[r * 3 + c] + diagAdd
				h[(r + 3) * 6 + (c + 3)] = pc.ktkR[r * 3 + c] + diagAdd
				val cross = -ktkr[r * 3 + c]
				h[r * 6 + (c + 3)] = cross
				h[(c + 3) * 6 + r] = cross
			}
		}
		w.vkR[0] = 0.0
		w.vkR[1] = 0.0
		w.vkR[2] = 0.0
		for (k in 0 until 9) {
			val rv = ryArr[ryOff + k]
			if (rv == 0.0) continue
			val sOff = k * 3
			w.vkR[0] += rv * pc.sKAr93[sOff + 0]
			w.vkR[1] += rv * pc.sKAr93[sOff + 1]
			w.vkR[2] += rv * pc.sKAr93[sOff + 2]
		}
		for (idx in 0 until 36) {
			if (!h[idx].isFinite()) return false
		}
		for (idx in 0 until 3) {
			if (!w.vkR[idx].isFinite()) return false
		}
		return IkMath.choleskyFactorSpdInPlace(6, h, w.l6, 1e-12, false)
	}

	private fun solveSingleOpAtFactoredYaw(
		pc: PairPrecomp,
		ryArr: DoubleArray,
		ryOff: Int,
		opIdx: Int,
		rDiag: Double,
		w: EvalWork,
	): Double {
		val baseOp = if (opIdx < N_OPS_PROPER) opIdx else opIdx - N_OPS_PROPER
		val sign = if (opIdx < N_OPS_PROPER) 1.0 else -1.0
		val vkOff = baseOp * 3
		val skrOff = baseOp * 27
		val sarOff = baseOp * 9

		var vr0 = 0.0
		var vr1 = 0.0
		var vr2 = 0.0
		var dotArAk = 0.0
		for (k in 0 until 9) {
			val rv = ryArr[ryOff + k]
			if (rv == 0.0) continue
			val sOff = skrOff + k * 3
			vr0 += rv * pc.sOpKr[sOff + 0]
			vr1 += rv * pc.sOpKr[sOff + 1]
			vr2 += rv * pc.sOpKr[sOff + 2]
			dotArAk += rv * pc.sOpAr[sarOff + k]
		}
		vr0 *= sign
		vr1 *= sign
		vr2 *= sign
		dotArAk *= sign

		val g = w.g6
		g[0] = w.vkR[0] - sign * pc.vkOp[vkOff + 0]
		g[1] = w.vkR[1] - sign * pc.vkOp[vkOff + 1]
		g[2] = w.vkR[2] - sign * pc.vkOp[vkOff + 2]
		g[3] = vr0 - pc.vrR[0]
		g[4] = vr1 - pc.vrR[1]
		g[5] = vr2 - pc.vrR[2]

		if (!IkMath.solveFromCholeskyInPlace(6, w.l6, g, w.u6)) {
			return Double.POSITIVE_INFINITY
		}
		val u = w.u6
		// Score the actual bounded levers at every yaw, including both parities.
		val n0 = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
		if (n0 > U_CAP) {
			val s0 = U_CAP / n0
			u[0] *= s0
			u[1] *= s0
			u[2] *= s0
		}
		val n1 = sqrt(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
		if (n1 > U_CAP) {
			val s1 = U_CAP / n1
			u[3] *= s1
			u[4] *= s1
			u[5] *= s1
		}
		val h = w.h6
		var ug = 0.0
		var u2 = 0.0
		var uHu = 0.0
		for (r in 0 until 6) {
			val ur = u[r]
			ug += ur * g[r]
			u2 += ur * ur
			var rowSum = 0.0
			val rOff = r * 6
			for (c in 0 until 6) {
				rowSum += h[rOff + c] * u[c]
			}
			uHu += ur * rowSum
		}
		val b2 = pc.sumAr2 + pc.sumAk2[baseOp] - 2.0 * dotArAk
		return max(0.0, b2 - 2.0 * ug + uHu - u2 * rDiag)
	}
}

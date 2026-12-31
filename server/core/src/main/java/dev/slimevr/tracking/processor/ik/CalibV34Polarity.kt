package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.ALL_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import kotlin.math.PI
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Brick 1 (Stage R4): Vectorized 48-op `O_24` / `-O_24` accelerometer polarity
 * verification using unprojected `d2(R_lin)/dt2`, with pre-filter raw correction
 * and single-sensor R2B + R3 re-filtering on confirmed proper flips.
 */
internal object CalibV34Polarity {

	private const val N_YAW = 12
	private const val N_FINE = 15
	private const val RIDGE = 0.05
	private const val U_CAP = 0.45
	private const val EXC_THRESH = 0.35
	private const val MIN_EXC = 30
	private const val MAX_EXC = 220
	private const val FALLBACK_TOP = 120
	private const val N_OPS_PROPER = 24
	private const val N_OPS_ALL = 48

	private val COARSE_YAWS: DoubleArray = DoubleArray(N_YAW) { j ->
		-PI + j.toDouble() * (2.0 * PI / N_YAW.toDouble())
	}
	private val COARSE_RY: DoubleArray = DoubleArray(N_YAW * 9).also { arr ->
		for (j in 0 until N_YAW) {
			IkMath.rotYMat3(COARSE_YAWS[j], arr, j * 9)
		}
	}

	private class PairScore(
		val eId: Double,
		val r2Id: Double,
		val bpIdx: Int,
		val eProp: Double,
		val r2Prop: Double,
		val biIdx: Int,
		val eImp: Double,
		val r2Imp: Double,
		val candAccRms: Double,
		val ePriorProp: Double,
	)

	private class PairPrecomp(
		val m: Int,
		val ssTot: Double,
		val ak48: DoubleArray, // 48 * m * 3
		val kk: DoubleArray, // m * 9
		val ar: DoubleArray, // m * 3
		val kr: DoubleArray, // m * 9
		val ktkK: DoubleArray, // 9
		val ktkR: DoubleArray, // 9
		val sKr99: DoubleArray, // 81: (i*3+j)*9 + (p*3+q)
		val sKAr93: DoubleArray, // 27: (i*3+j)*3 + p
		val vrR: DoubleArray, // 3
		val sumAr2: Double,
		val vkOp24: DoubleArray, // 24 * 3
		val sOpKr24: DoubleArray, // 24 * 27: op*27 + (a*3+b)*3 + c
		val sOpAr24: DoubleArray, // 24 * 9: op*9 + (a*3+b)
		val sumAk2_24: DoubleArray, // 24
	)

	private class EvalWork {
		val h6: DoubleArray = DoubleArray(36)
		val l6: DoubleArray = DoubleArray(36)
		val g6: DoubleArray = DoubleArray(6)
		val u6: DoubleArray = DoubleArray(6)
		val ry9: DoubleArray = DoubleArray(9)
		val ktkr9: DoubleArray = DoubleArray(9)
		val vkR: DoubleArray = DoubleArray(3)
		val vrOp: DoubleArray = DoubleArray(3)
	}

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

		// Check HEAD first, then IMUs in canonical ALL_IMU_ORDER matching r4_polarity.py
		val headBs = resolveBandSensorWithK(precond, bodyBand, S_HEAD)
		if (headBs != null && countDerivObs(headBs.flags) >= MIN_EXC) {
			sensorMap[S_HEAD] = headBs
		}
		for (imu in ALL_IMU_ORDER) {
			val s = CalibV34Contracts.imuToSensor(imu)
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
				priorPolarityO24Idx,
				priorPolarityQuarantinedMask,
				out,
			)
		}

		// WP1 repeat-cal survival for present, unevaluated slots when prior polarity state exists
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
			val s = CalibV34Contracts.imuToSensor(imu)
			val ps = precond.sensors[s] ?: continue
			if (!ps.present || !ps.hasAcceleration) continue
			if (out.evaluated[imu]) continue
			if ((priorPolarityQuarantinedMask and (1 shl imu)) != 0) {
				out.quarantined[imu] = true
				out.flipped[imu] = false
				out.opDet[imu] = -1
				out.opIdx[imu] = N_OPS_PROPER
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
				} else {
					applyProperFlipToRawAndRefilter(source, precond, bodyBand, imu, pOp)
					out.flipped[imu] = true
					out.quarantined[imu] = false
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

	private fun scoreAndDecidePolarity(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		sensorMap: Array<CalibV34BandSensor?>,
		connectedImus: IntArray,
		nConn: Int,
		polarityMode: String,
		priorPolarityO24Idx: IntArray?,
		priorPolarityQuarantinedMask: Int,
		out: CalibV34PolarityResult,
	) {
		val refList = IntArray(1 + nConn)
		var nRef = 0
		if (sensorMap[S_HEAD] != null) refList[nRef++] = S_HEAD
		for (k in 0 until nConn) {
			refList[nRef++] = CalibV34Contracts.imuToSensor(connectedImus[k])
		}

		// Pair scoring across all connected (imu, ref) pairs matching r4_polarity.py
		val pairScores = arrayOfNulls<PairScore>(NUM_IMU * NUM_SENSORS)
		val work = EvalWork()
		for (ci in 0 until nConn) {
			val imu = connectedImus[ci]
			val sCand = CalibV34Contracts.imuToSensor(imu)
			val candBs = sensorMap[sCand]!!
			val candPs = precond.sensors[sCand]!!
			val hasPriorQuar = (priorPolarityQuarantinedMask and (1 shl imu)) != 0
			val priorOp = if (!hasPriorQuar &&
				priorPolarityO24Idx != null &&
				imu < priorPolarityO24Idx.size &&
				priorPolarityO24Idx[imu] in 1 until N_OPS_PROPER
			) {
				priorPolarityO24Idx[imu]
			} else {
				0
			}
			for (ri in 0 until nRef) {
				val sRef = refList[ri]
				if (sRef == sCand) continue
				val refBs = sensorMap[sRef] ?: continue
				val sc = scorePair(candBs, candPs, refBs, priorOp, work)
				if (sc != null) {
					pairScores[imu * NUM_SENSORS + sRef] = sc
				}
			}
		}

		val propCnt = IntArray(N_OPS_PROPER)
		val propMaxR2 = DoubleArray(N_OPS_PROPER)
		val propMinRatio = DoubleArray(N_OPS_PROPER)
		val impCnt = IntArray(N_OPS_PROPER)
		val impMaxR2 = DoubleArray(N_OPS_PROPER)
		val impMinRatio = DoubleArray(N_OPS_PROPER)

		for (ci in 0 until nConn) {
			val imu = connectedImus[ci]
			for (k in 0 until N_OPS_PROPER) {
				propCnt[k] = 0
				propMaxR2[k] = Double.NEGATIVE_INFINITY
				propMinRatio[k] = Double.POSITIVE_INFINITY
				impCnt[k] = 0
				impMaxR2[k] = Double.NEGATIVE_INFINITY
				impMinRatio[k] = Double.POSITIVE_INFINITY
			}

			var strongId = 0
			var strongIdAffirm = 0
			var totalFaultVotes = 0
			var refAffirmCount = 0
			var bestR2Id = -1e9
			var bestR2Any = -1e9
			val hasPriorQuar = (priorPolarityQuarantinedMask and (1 shl imu)) != 0
			val priorOp = if (!hasPriorQuar &&
				priorPolarityO24Idx != null &&
				imu < priorPolarityO24Idx.size &&
				priorPolarityO24Idx[imu] in 1 until N_OPS_PROPER
			) {
				priorPolarityO24Idx[imu]
			} else {
				0
			}

			for (ri in 0 until nRef) {
				val sRef = refList[ri]
				val sc = pairScores[imu * NUM_SENSORS + sRef] ?: continue
				val r2Id = sc.r2Id
				if (r2Id > bestR2Id) bestR2Id = r2Id
				val ratioP = sc.eProp / max(sc.eId, 1e-9)
				val ratioI = sc.eImp / max(sc.eId, 1e-9)
				if (sc.r2Prop > bestR2Any) bestR2Any = sc.r2Prop
				if (sc.r2Imp > bestR2Any && sc.r2Imp > sc.r2Prop + 0.10) bestR2Any = sc.r2Imp

				if (r2Id > 0.65 && ratioP >= 0.80 && ratioI >= 0.80) {
					strongId++
				}
				if (sc.candAccRms >= 0.16) {
					refAffirmCount++
					val beatsPrior = when {
						hasPriorQuar -> sc.eId < 0.70 * sc.eImp
						priorOp in 1 until N_OPS_PROPER -> sc.ePriorProp.isFinite() && sc.eId < 0.55 * sc.ePriorProp
						else -> true
					}
					if (r2Id > 0.65 && ratioP >= 0.80 && ratioI >= 0.80 && beatsPrior) {
						strongIdAffirm++
					}
				}
				if (sc.r2Imp >= 0.35 &&
					ratioI < 0.55 &&
					sc.eImp < sc.eProp &&
					sc.r2Imp > sc.r2Prop + 0.10
				) {
					val k = sc.biIdx - N_OPS_PROPER
					impCnt[k]++
					totalFaultVotes++
					if (sc.r2Imp > impMaxR2[k]) impMaxR2[k] = sc.r2Imp
					if (ratioI < impMinRatio[k]) impMinRatio[k] = ratioI
				} else if (sc.bpIdx != 0 && ratioP < 0.55 && sc.r2Prop > 0.25) {
					val k = sc.bpIdx
					propCnt[k]++
					totalFaultVotes++
					if (sc.r2Prop > propMaxR2[k]) propMaxR2[k] = sc.r2Prop
					if (ratioP < propMinRatio[k]) propMinRatio[k] = ratioP
				}
			}

			if (bestR2Id < -1e8) continue

			// Check improper (-O_24, det = -1) winner first
			var topI = -1
			for (k in 0 until N_OPS_PROPER) {
				if (impCnt[k] == 0) continue
				if (topI < 0 || impCnt[k] > impCnt[topI] || (impCnt[k] == impCnt[topI] && impMaxR2[k] > impMaxR2[topI])) {
					topI = k
				}
			}
			if (topI >= 0) {
				val cnt = impCnt[topI]
				val maxR2 = impMaxR2[topI]
				val minRat = impMinRatio[topI]
				if ((cnt >= 2 && cnt > strongId) ||
					(cnt == 1 && strongId == 0 && minRat < 0.32 && maxR2 > 0.55)
				) {
					out.opIdx[imu] = topI + N_OPS_PROPER
					out.opDet[imu] = -1
					out.flipped[imu] = false
					out.quarantined[imu] = true
					out.r2Best[imu] = maxR2
					out.r2Identity[imu] = bestR2Id
					out.margin[imu] = maxR2 - bestR2Id
					out.evaluated[imu] = true
					out.votes[imu] = cnt
					continue
				}
			}

			// Check proper (O_24, det = +1) winner
			var topP = -1
			for (k in 1 until N_OPS_PROPER) {
				if (propCnt[k] == 0) continue
				if (topP < 0 || propCnt[k] > propCnt[topP] || (propCnt[k] == propCnt[topP] && propMaxR2[k] > propMaxR2[topP])) {
					topP = k
				}
			}
			if (topP >= 0) {
				val cnt = propCnt[topP]
				val maxR2 = propMaxR2[topP]
				val minRat = propMinRatio[topP]
				val confirmed = (cnt >= 2 && cnt > strongId) ||
					(cnt == 1 && strongId == 0 && minRat < 0.32 && maxR2 > 0.55)
				if (confirmed && maxR2 >= 0.42) {
					out.opIdx[imu] = topP
					out.opDet[imu] = 1
					out.r2Best[imu] = maxR2
					out.r2Identity[imu] = bestR2Id
					out.margin[imu] = maxR2 - bestR2Id
					out.evaluated[imu] = true
					out.votes[imu] = cnt
					if (polarityMode == "quarantine") {
						out.flipped[imu] = false
						out.quarantined[imu] = true
					} else {
						applyProperFlipToRawAndRefilter(source, precond, bodyBand, imu, topP)
						out.flipped[imu] = true
						out.quarantined[imu] = false
					}
					continue
				} else if (cnt >= 2 && strongId == 0) {
					out.opIdx[imu] = topP
					out.opDet[imu] = 1
					out.flipped[imu] = false
					out.quarantined[imu] = true
					out.r2Best[imu] = maxR2
					out.r2Identity[imu] = bestR2Id
					out.margin[imu] = maxR2 - bestR2Id
					out.evaluated[imu] = true
					out.votes[imu] = cnt
					continue
				}
			}

			out.opIdx[imu] = 0
			out.opDet[imu] = 1
			out.flipped[imu] = false
			out.quarantined[imu] = false
			out.r2Best[imu] = bestR2Id
			out.r2Identity[imu] = bestR2Id
			out.margin[imu] = max(0.0, bestR2Any - bestR2Id)
			out.evaluated[imu] = (strongIdAffirm >= 2 && strongIdAffirm > totalFaultVotes) ||
				(refAffirmCount == 1 && strongIdAffirm == 1 && totalFaultVotes == 0 && bestR2Id >= 0.75)
			out.votes[imu] = strongId
		}
	}

	private fun applyProperFlipToRawAndRefilter(
		source: CalibV34RawSensorSource,
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		imu: Int,
		opIdx: Int,
	) {
		val s = CalibV34Contracts.imuToSensor(imu)
		val raw = source.loadSensor(s) ?: return
		val ps = precond.sensors[s] ?: return
		val hyg = CalibV34Precond.detectRawValidMask(raw, isHead = false)

		val n = raw.nRaw
		val axCorr = raw.vx.copyOf()
		val ayCorr = raw.vy.copyOf()
		val azCorr = raw.vz.copyOf()
		val r9 = DoubleArray(9)
		val aLoc = DoubleArray(3)
		val aRot = DoubleArray(3)
		val aOut = DoubleArray(3)
		val oOff = opIdx * 9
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
			IkMath.mat3MulVec(r9, 0, aRot[0], aRot[1], aRot[2], aOut, 0)
			axCorr[r] = aOut[0].toFloat()
			ayCorr[r] = aOut[1].toFloat()
			azCorr[r] = aOut[2].toFloat()
		}

		val clockLoss = CalibV34Precond.computeClockLoss(raw)
		CalibV34Precond.updateImuLinAcc100Hz(
			ps,
			raw.tSampleAccS,
			axCorr,
			ayCorr,
			azCorr,
			hyg.valid,
			hyg.artifactBad,
			clockLoss,
		)
		val prevBs = bodyBand.sensors[s]
		val wantQuat = prevBs?.qx != null
		val wantK = prevBs?.k != null
		bodyBand.sensors[s] = CalibV34Precond.filterSingleSensorBand(
			ps,
			BAND_BODY_3_5HZ,
			includeQuat = wantQuat,
			includeK = wantK,
		)
	}

	private fun scorePair(
		candBs: CalibV34BandSensor,
		candPs: CalibV34PrecondSensor,
		refBs: CalibV34BandSensor,
		priorOp: Int,
		work: EvalWork,
	): PairScore? {
		val sel = selectPairSamples(candBs, refBs) ?: return null
		val pc = buildPairPrecomp(sel, candBs, candPs, refBs) ?: return null

		// Coarse scan across all 48 ops x 12 yaws
		val bestEByOp = DoubleArray(N_OPS_ALL) { Double.POSITIVE_INFINITY }
		val bestYawIdxByOp = IntArray(N_OPS_ALL)
		evalAllOpsOnCoarseYaws(pc, work, bestEByOp, bestYawIdxByOp)

		val idY = COARSE_YAWS[bestYawIdxByOp[0]]
		var bpIdx = 0
		for (op in 1 until N_OPS_PROPER) {
			if (bestEByOp[op] < bestEByOp[bpIdx]) bpIdx = op
		}
		val bpY = COARSE_YAWS[bestYawIdxByOp[bpIdx]]
		var biIdx = N_OPS_PROPER
		for (op in N_OPS_PROPER + 1 until N_OPS_ALL) {
			if (bestEByOp[op] < bestEByOp[biIdx]) biIdx = op
		}
		val biY = COARSE_YAWS[bestYawIdxByOp[biIdx]]

		val eId = refineOpYaw(pc, 0, idY, work)
		val eProp = refineOpYaw(pc, bpIdx, bpY, work)
		val eImp = refineOpYaw(pc, biIdx, biY, work)
		val candAccRms = sqrt(pc.sumAk2_24[0] / max(1, pc.m).toDouble())
		val ePriorProp = if (priorOp in 1 until N_OPS_PROPER) {
			refineOpYaw(pc, priorOp, COARSE_YAWS[bestYawIdxByOp[priorOp]], work)
		} else {
			Double.NaN
		}
		return PairScore(
			eId = eId,
			r2Id = 1.0 - eId / pc.ssTot,
			bpIdx = bpIdx,
			eProp = eProp,
			r2Prop = 1.0 - eProp / pc.ssTot,
			biIdx = biIdx,
			eImp = eImp,
			r2Imp = 1.0 - eImp / pc.ssTot,
			candAccRms = candAccRms,
			ePriorProp = ePriorProp,
		)
	}

	private fun selectPairSamples(candBs: CalibV34BandSensor, refBs: CalibV34BandSensor): IntArray? {
		val n = candBs.nGrid
		val cFlags = candBs.flags
		val rFlags = refBs.flags
		var nOk = 0
		for (i in 0 until n) {
			if ((cFlags[i].toInt() and FLAG_DERIV_OBS) != 0 && (rFlags[i].toInt() and FLAG_DERIV_OBS) != 0) {
				nOk++
			}
		}
		if (nOk < MIN_EXC) return null

		val idxAll = IntArray(nOk)
		val exc = DoubleArray(nOk)
		var w = 0
		var nHigh = 0
		for (i in 0 until n) {
			if ((cFlags[i].toInt() and FLAG_DERIV_OBS) != 0 && (rFlags[i].toInt() and FLAG_DERIV_OBS) != 0) {
				idxAll[w] = i
				val crx = candBs.ax[i].toDouble()
				val cry = candBs.ay[i].toDouble()
				val crz = candBs.az[i].toDouble()
				val rrx = refBs.ax[i].toDouble()
				val rry = refBs.ay[i].toDouble()
				val rrz = refBs.az[i].toDouble()
				val eVal = max(
					sqrt(rrx * rrx + rry * rry + rrz * rrz),
					sqrt(crx * crx + cry * cry + crz * crz),
				)
				exc[w] = eVal
				if (eVal > EXC_THRESH) nHigh++
				w++
			}
		}

		if (nHigh < MIN_EXC) {
			val kTake = min(FALLBACK_TOP, nOk)
			val ord = IntArray(nOk) { it }
			sortIdxAscByKey(ord, exc, nOk)
			return IntArray(kTake) { idxAll[ord[nOk - kTake + it]] }
		}

		val high = IntArray(nHigh)
		var hw = 0
		for (k in 0 until nOk) {
			if (exc[k] > EXC_THRESH) high[hw++] = idxAll[k]
		}
		if (nHigh <= MAX_EXC) return high
		return IntArray(MAX_EXC) { k ->
			val pos = floor(k.toDouble() * (nHigh - 1).toDouble() / (MAX_EXC - 1).toDouble()).toInt()
			high[pos.coerceIn(0, nHigh - 1)]
		}
	}

	private fun buildPairPrecomp(
		sel: IntArray,
		candBs: CalibV34BandSensor,
		candPs: CalibV34PrecondSensor,
		refBs: CalibV34BandSensor,
	): PairPrecomp? {
		val m = sel.size
		val ar = DoubleArray(m * 3)
		var ssTot = 0.0
		for (t in 0 until m) {
			val idx = sel[t]
			val x = refBs.ax[idx].toDouble()
			val y = refBs.ay[idx].toDouble()
			val z = refBs.az[idx].toDouble()
			ar[t * 3 + 0] = x
			ar[t * 3 + 1] = y
			ar[t * 3 + 2] = z
			ssTot += x * x + y * y + z * z
		}
		if (ssTot < 1e-6) return null

		val candK = candBs.k!!
		val refK = refBs.k!!
		val kk = DoubleArray(m * 9)
		val kr = DoubleArray(m * 9)
		for (t in 0 until m) {
			val idx = sel[t]
			val base = t * 9
			for (c in 0 until 9) {
				kk[base + c] = candK[c][idx].toDouble()
				kr[base + c] = refK[c][idx].toDouble()
			}
		}

		val qxArr = candBs.qx ?: candPs.qx
		val qyArr = candBs.qy ?: candPs.qy
		val qzArr = candBs.qz ?: candPs.qz
		val qwArr = candBs.qw ?: candPs.qw

		val ak48 = DoubleArray(N_OPS_ALL * m * 3)
		val rc = DoubleArray(9)
		val acLoc = DoubleArray(3)
		val vLoc = DoubleArray(3)
		val vWorld = DoubleArray(3)
		val opStride = m * 3
		for (t in 0 until m) {
			val idx = sel[t]
			IkMath.quatToMat3(
				qxArr[idx].toDouble(),
				qyArr[idx].toDouble(),
				qzArr[idx].toDouble(),
				qwArr[idx].toDouble(),
				rc,
				0,
			)
			IkMath.mat3MulTransVec(
				rc,
				0,
				candBs.ax[idx].toDouble(),
				candBs.ay[idx].toDouble(),
				candBs.az[idx].toDouble(),
				acLoc,
				0,
			)
			val t3 = t * 3
			for (op in 0 until N_OPS_PROPER) {
				IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, op * 9, acLoc[0], acLoc[1], acLoc[2], vLoc, 0)
				IkMath.mat3MulVec(rc, 0, vLoc[0], vLoc[1], vLoc[2], vWorld, 0)
				val pOff = op * opStride + t3
				val nOff = (op + N_OPS_PROPER) * opStride + t3
				ak48[pOff + 0] = vWorld[0]
				ak48[pOff + 1] = vWorld[1]
				ak48[pOff + 2] = vWorld[2]
				ak48[nOff + 0] = -vWorld[0]
				ak48[nOff + 1] = -vWorld[1]
				ak48[nOff + 2] = -vWorld[2]
			}
		}

		val ktkK = DoubleArray(9)
		val ktkR = DoubleArray(9)
		val sKr99 = DoubleArray(81)
		val sKAr93 = DoubleArray(27)
		val vrR = DoubleArray(3)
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

		val vkOp24 = DoubleArray(N_OPS_PROPER * 3)
		val sOpKr24 = DoubleArray(N_OPS_PROPER * 27)
		val sOpAr24 = DoubleArray(N_OPS_PROPER * 9)
		val sumAk2_24 = DoubleArray(N_OPS_PROPER)
		for (op in 0 until N_OPS_PROPER) {
			val pBase = op * opStride
			val vkOff = op * 3
			val skrOff = op * 27
			val sarOff = op * 9
			var sAk2 = 0.0
			for (t in 0 until m) {
				val t3 = pBase + t * 3
				val kBase = t * 9
				val aBase = t * 3
				val ak0 = ak48[t3 + 0]
				val ak1 = ak48[t3 + 1]
				val ak2 = ak48[t3 + 2]
				sAk2 += ak0 * ak0 + ak1 * ak1 + ak2 * ak2
				vkOp24[vkOff + 0] += ak0 * kk[kBase + 0] + ak1 * kk[kBase + 3] + ak2 * kk[kBase + 6]
				vkOp24[vkOff + 1] += ak0 * kk[kBase + 1] + ak1 * kk[kBase + 4] + ak2 * kk[kBase + 7]
				vkOp24[vkOff + 2] += ak0 * kk[kBase + 2] + ak1 * kk[kBase + 5] + ak2 * kk[kBase + 8]
				val ar0 = ar[aBase + 0]
				val ar1 = ar[aBase + 1]
				val ar2 = ar[aBase + 2]
				sOpAr24[sarOff + 0] += ak0 * ar0
				sOpAr24[sarOff + 1] += ak0 * ar1
				sOpAr24[sarOff + 2] += ak0 * ar2
				sOpAr24[sarOff + 3] += ak1 * ar0
				sOpAr24[sarOff + 4] += ak1 * ar1
				sOpAr24[sarOff + 5] += ak1 * ar2
				sOpAr24[sarOff + 6] += ak2 * ar0
				sOpAr24[sarOff + 7] += ak2 * ar1
				sOpAr24[sarOff + 8] += ak2 * ar2
				for (a in 0 until 3) {
					val aka = ak48[t3 + a]
					for (b in 0 until 3) {
						val dst = skrOff + (a * 3 + b) * 3
						val kb = kBase + b * 3
						sOpKr24[dst + 0] += aka * kr[kb + 0]
						sOpKr24[dst + 1] += aka * kr[kb + 1]
						sOpKr24[dst + 2] += aka * kr[kb + 2]
					}
				}
			}
			sumAk2_24[op] = sAk2
		}

		return PairPrecomp(
			m = m,
			ssTot = ssTot,
			ak48 = ak48,
			kk = kk,
			ar = ar,
			kr = kr,
			ktkK = ktkK,
			ktkR = ktkR,
			sKr99 = sKr99,
			sKAr93 = sKAr93,
			vrR = vrR,
			sumAr2 = ssTot,
			vkOp24 = vkOp24,
			sOpKr24 = sOpKr24,
			sOpAr24 = sOpAr24,
			sumAk2_24 = sumAk2_24,
		)
	}

	private fun evalAllOpsOnCoarseYaws(
		pc: PairPrecomp,
		w: EvalWork,
		bestEByOp: DoubleArray,
		bestYawIdxByOp: IntArray,
	) {
		val rDiag = RIDGE * pc.m.toDouble()
		for (yi in 0 until N_YAW) {
			val ryOff = yi * 9
			if (!factorYawSystem(pc, COARSE_RY, ryOff, rDiag, w)) continue
			for (op in 0 until N_OPS_ALL) {
				val eVal = solveSingleOpAtFactoredYaw(pc, COARSE_RY, ryOff, op, rDiag, w)
				if (eVal < bestEByOp[op]) {
					bestEByOp[op] = eVal
					bestYawIdxByOp[op] = yi
				}
			}
		}
	}

	private fun refineOpYaw(pc: PairPrecomp, opIdx: Int, y0: Double, w: EvalWork): Double {
		val rDiag = RIDGE * pc.m.toDouble()
		var bestE = Double.POSITIVE_INFINITY
		var bestYaw = y0
		val bestU = DoubleArray(6)
		val spanRad = 30.0 * IkDefaults.DEG_TO_RAD
		val startRad = y0 - 15.0 * IkDefaults.DEG_TO_RAD
		val stepRad = spanRad / (N_FINE - 1).toDouble()
		for (j in 0 until N_FINE) {
			val yaw = startRad + j.toDouble() * stepRad
			IkMath.rotYMat3(yaw, w.ry9, 0)
			if (!factorYawSystem(pc, w.ry9, 0, rDiag, w)) continue
			val eVal = solveSingleOpAtFactoredYaw(pc, w.ry9, 0, opIdx, rDiag, w)
			if (eVal < bestE) {
				bestE = eVal
				bestYaw = yaw
				System.arraycopy(w.u6, 0, bestU, 0, 6)
			}
		}
		val nc = sqrt(bestU[0] * bestU[0] + bestU[1] * bestU[1] + bestU[2] * bestU[2])
		val nr = sqrt(bestU[3] * bestU[3] + bestU[4] * bestU[4] + bestU[5] * bestU[5])
		if (nc > U_CAP || nr > U_CAP) {
			val sc = min(1.0, U_CAP / max(nc, 1e-12))
			val sr = min(1.0, U_CAP / max(nr, 1e-12))
			val uc0 = bestU[0] * sc
			val uc1 = bestU[1] * sc
			val uc2 = bestU[2] * sc
			val ur0 = bestU[3] * sr
			val ur1 = bestU[4] * sr
			val ur2 = bestU[5] * sr
			IkMath.rotYMat3(bestYaw, w.ry9, 0)
			val ry = w.ry9
			val opBase = opIdx * pc.m * 3
			var eCap = 0.0
			for (t in 0 until pc.m) {
				val t3 = t * 3
				val kBase = t * 9
				val pc0 = pc.ak48[opBase + t3 + 0] + pc.kk[kBase + 0] * uc0 + pc.kk[kBase + 1] * uc1 + pc.kk[kBase + 2] * uc2
				val pc1 = pc.ak48[opBase + t3 + 1] + pc.kk[kBase + 3] * uc0 + pc.kk[kBase + 4] * uc1 + pc.kk[kBase + 5] * uc2
				val pc2 = pc.ak48[opBase + t3 + 2] + pc.kk[kBase + 6] * uc0 + pc.kk[kBase + 7] * uc1 + pc.kk[kBase + 8] * uc2
				val rr0 = pc.ar[t3 + 0] + pc.kr[kBase + 0] * ur0 + pc.kr[kBase + 1] * ur1 + pc.kr[kBase + 2] * ur2
				val rr1 = pc.ar[t3 + 1] + pc.kr[kBase + 3] * ur0 + pc.kr[kBase + 4] * ur1 + pc.kr[kBase + 5] * ur2
				val rr2 = pc.ar[t3 + 2] + pc.kr[kBase + 6] * ur0 + pc.kr[kBase + 7] * ur1 + pc.kr[kBase + 8] * ur2
				val pr0 = ry[0] * rr0 + ry[1] * rr1 + ry[2] * rr2
				val pr1 = ry[3] * rr0 + ry[4] * rr1 + ry[5] * rr2
				val pr2 = ry[6] * rr0 + ry[7] * rr1 + ry[8] * rr2
				val d0 = pc0 - pr0
				val d1 = pc1 - pr1
				val d2 = pc2 - pr2
				eCap += d0 * d0 + d1 * d1 + d2 * d2
			}
			return eCap
		}
		return bestE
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
			vr0 += rv * pc.sOpKr24[sOff + 0]
			vr1 += rv * pc.sOpKr24[sOff + 1]
			vr2 += rv * pc.sOpKr24[sOff + 2]
			dotArAk += rv * pc.sOpAr24[sarOff + k]
		}
		vr0 *= sign
		vr1 *= sign
		vr2 *= sign
		dotArAk *= sign

		val g = w.g6
		g[0] = w.vkR[0] - sign * pc.vkOp24[vkOff + 0]
		g[1] = w.vkR[1] - sign * pc.vkOp24[vkOff + 1]
		g[2] = w.vkR[2] - sign * pc.vkOp24[vkOff + 2]
		g[3] = vr0 - pc.vrR[0]
		g[4] = vr1 - pc.vrR[1]
		g[5] = vr2 - pc.vrR[2]

		if (!IkMath.solveFromCholeskyInPlace(6, w.l6, g, w.u6)) {
			return Double.POSITIVE_INFINITY
		}
		val u = w.u6
		val ug = u[0] * g[0] + u[1] * g[1] + u[2] * g[2] + u[3] * g[3] + u[4] * g[4] + u[5] * g[5]
		val u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3] + u[4] * u[4] + u[5] * u[5]
		val b2 = pc.sumAr2 + pc.sumAk2_24[baseOp] - 2.0 * dotArAk
		return max(0.0, b2 - ug - u2 * rDiag)
	}

	private fun sortIdxAscByKey(ord: IntArray, key: DoubleArray, n: Int) {
		val tmp = IntArray(n)
		mergeSortAsc(ord, tmp, key, 0, n)
	}

	private fun mergeSortAsc(ord: IntArray, tmp: IntArray, key: DoubleArray, lo: Int, hi: Int) {
		val len = hi - lo
		if (len <= 16) {
			for (i in lo + 1 until hi) {
				val v = ord[i]
				val kv = key[v]
				var j = i - 1
				while (j >= lo && key[ord[j]] > kv) {
					ord[j + 1] = ord[j]
					j--
				}
				ord[j + 1] = v
			}
			return
		}
		val mid = (lo + hi) ushr 1
		mergeSortAsc(ord, tmp, key, lo, mid)
		mergeSortAsc(ord, tmp, key, mid, hi)
		var i = lo
		var j = mid
		var k = lo
		while (i < mid && j < hi) {
			if (key[ord[i]] <= key[ord[j]]) tmp[k++] = ord[i++] else tmp[k++] = ord[j++]
		}
		while (i < mid) tmp[k++] = ord[i++]
		while (j < hi) tmp[k++] = ord[j++]
		System.arraycopy(tmp, lo, ord, lo, len)
	}
}

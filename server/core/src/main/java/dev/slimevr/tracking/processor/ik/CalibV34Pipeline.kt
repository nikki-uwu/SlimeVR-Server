package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import kotlin.math.PI
import kotlin.math.abs

/**
 * End-to-end outcome wrapper returned by [CalibV34Pipeline.runWithOutcome], supporting
 * early abort (e.g. blind unassigned FTS with insufficient Auto-ID motion) plus
 * post-permutation diagnostics collected before SoA buffer release.
 */
internal class CalibV34PipelineOutcome(
	val result: CalibV34PipelineResult?,
	val aborted: Boolean,
	val abortReason: String?,
	val permToCanonical: IntArray,
	val torsoYawTravelDeg: Double,
	val hasSpliceBreaks: Boolean,
	val connectedMask9: Int,
	val polarity: CalibV34PolarityResult? = null,
	val regimes: CalibV34RegimesResult? = null,
)

/**
 * Brick 5: End-to-end `-Xmx128M`-safe `R1..R12` pipeline orchestrator enforcing
 * single-active-band streaming and deterministic `try/finally` SoA buffer release.
 */
internal object CalibV34Pipeline {

	private const val RAD_TO_DEG = 180.0 / PI
	private const val SPLICE_GAP_S = 0.15
	private const val SPLICE_HMD_JUMP_M = 0.25

	fun run(
		source: CalibV34RawSensorSource,
		config: CalibV34Config = CalibV34Config(),
	): CalibV34PipelineResult {
		val outcome = runWithOutcome(source, config)
		return outcome.result ?: error("CalibV34Pipeline aborted: ${outcome.abortReason ?: "unknown"}")
	}

	fun runWithOutcome(
		source: CalibV34RawSensorSource,
		config: CalibV34Config = CalibV34Config(),
	): CalibV34PipelineOutcome {
		val t0Ns = System.nanoTime()
		checkCalculation()
		val precond = CalibV34Precond.preconditionStreams(source)
		var bodyBand: CalibV34BandCopy? = null
		var armBand: CalibV34BandCopy? = null

		try {
			checkCalculation()
			if (config.useOpenVrPoseLeadTau) {
				CalibV34Precond.applyOpenVrPoseLeadTau(source, precond)
			}

			// R1..R4: build body_3_5hz for HEAD + active IMUs (includeQuat=true for R4/R5, includeK=true)
			val bodyMaskFull = buildBodySensorMask(precond, includeArms = true)
			bodyBand = CalibV34Precond.buildBandCopy(
				precond = precond,
				band = BAND_BODY_3_5HZ,
				sensorMask = bodyMaskFull,
				includeQuat = true,
				includeK = true,
				includeOmega = false,
			)

			// Stage R4: O_24 / -O_24 polarity verification + single-sensor re-filter on flip
			checkCalculation()
			var polarity = CalibV34Polarity.verifyAndFixPolarity(
				source = source,
				precond = precond,
				bodyBand = bodyBand,
				polarityMode = config.polarityMode,
				priorPolarityO24Idx = config.priorPolarityO24Idx,
				priorPolarityQuarantinedMask = config.priorPolarityQuarantinedMask,
			)
			precond.releaseBqFlags()

			// Stage R5: Motion regimes, glance-safe StandAnchor, blind Auto-ID
			checkCalculation()
			var regimes = CalibV34Regimes.runRegimesAndAutoId(
				precond = precond,
				bodyBand = bodyBand,
				polarity = polarity,
				runAutoid = config.runAutoid,
				standAnchorOverride = config.standAnchorOverride,
			)
			var permToCanonical = IntArray(NUM_IMU) { it }

			// Early abort for blind unassigned mode when Auto-ID could not identify every tracker
			// or an active IMU lacks acceleration
			if (config.blindUnassignedMode &&
				(!regimes.autoidIdentified || hasAnyMissingImuAccel(precond, bodyBand))
			) {
				val connectedMask9 = computeConnectedMask9(precond)
				val torsoYawTravelDeg = computeTorsoYawTravelDeg(precond)
				val hasSpliceBreaks = detectSpliceBreaks(precond)
				return CalibV34PipelineOutcome(
					result = null,
					aborted = true,
					abortReason = "Not enough shared motion to identify every tracker",
					permToCanonical = permToCanonical,
					torsoYawTravelDeg = torsoYawTravelDeg,
					hasSpliceBreaks = hasSpliceBreaks,
					connectedMask9 = connectedMask9,
					polarity = polarity,
					regimes = regimes,
				)
			}

			// Apply Auto-ID permutation & re-run R5 regimes on canonical slots when trackers were swapped
			val candPerm = regimes.autoidPermToCanonical
			if (regimes.autoidIdentified && regimes.autoidSwapped && isValidPermutation9(candPerm)) {
				val permuted = applyAutoidPermutation(
					precond = precond,
					bodyBand = bodyBand,
					polarity = polarity,
					regimes = regimes,
					standAnchorOverride = config.standAnchorOverride,
				)
				polarity = permuted.first
				regimes = permuted.second
				permToCanonical = candPerm.copyOf()
			}

			// Drop bodyBand quaternions + arm/controller slots right after R5 (-~9 MB off R6/R7 peak)
			trimBodyBandBeforeR8(bodyBand)
			val hasArms = hasActiveArms(precond)
			if (!hasArms) {
				// On 6T/7T (no arm IMUs), controllers are only read in R5 handDropFrac; release now.
				precond.sensors[S_L_CTRL]?.release()
				precond.sensors[S_L_CTRL] = null
				precond.sensors[S_R_CTRL]?.release()
				precond.sensors[S_R_CTRL] = null
			}

			// Lightweight post-permutation diagnostics collected before precond.release()
			val connectedMask9 = computeConnectedMask9(precond)
			val torsoYawTravelDeg = computeTorsoYawTravelDeg(precond)
			val hasSpliceBreaks = detectSpliceBreaks(precond)

			// Stage R6 + R7: build 6-slot arm_1_5hz ONLY when arms are present (0 B on 6T)
			checkCalculation()
			val armMask = if (hasArms) buildArmSensorMask(precond) else 0
			if (hasArms && armMask != 0) {
				armBand = CalibV34Precond.buildBandCopy(
					precond = precond,
					band = BAND_ARM_1_5HZ,
					sensorMask = armMask,
					includeQuat = false,
					includeK = true,
				)
			}

			val balance = CalibV34Regimes.runPoseBalance(
				precond = precond,
				regimes = regimes,
				bodyBand = bodyBand,
				armBand = armBand,
				strapBand = null,
			)

			checkCalculation()
			val coarse = CalibV34Coarse.runCoarseSearch(
				precond = precond,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				bodyBand = bodyBand,
				armBand = armBand,
				calibratedBonesM = config.calibratedBonesM,
				scaleSource = config.scaleSource,
			)

			// Release armBand BEFORE R8 (-25%+ RAM)
			armBand?.release()
			armBand = null

			// Stage R8: Decoupled body + legs NLLS solve (P8 3D leg mounts)
			checkCalculation()
			val r8Initial = CalibV34BodySolver.runBodyLegsSolve(
				precond = precond,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				coarse = coarse,
				bodyBand = bodyBand,
				config = config,
				segmentMask = CalibV34SegmentMask(),
				initState = null,
				exportChannelResiduals = config.runR10,
			)

			// Stage R9: Decoupled L/R arms solve (6-slot arm_1_5hz, skipped with 0 B on 6T).
			// Release bodyBand BEFORE R9 (-~12 MB peak heap on 300 s 9T under -Xmx128M + 45 MB ballast),
			// compute R10 arm channel residuals while bodyBand is null, release armBand (-~8.6 MB),
			// then rebuild 8-slot body_3_5hz (0-ULP identical; R4 updated precond in-place) when R10/R11/R12 run.
			checkCalculation()
			var precomputedArmResiduals: Map<String, CalibV34ChannelResidual>? = null
			val r9Initial = if (hasArms && armMask != 0) {
				bodyBand?.release()
				bodyBand = null
				armBand = CalibV34Precond.buildBandCopy(
					precond = precond,
					band = BAND_ARM_1_5HZ,
					sensorMask = armMask,
					includeQuat = false,
					includeK = true,
				)
				val armsRes = CalibV34ArmSolver.runArmsSolve(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					r8 = r8Initial,
					armBand = armBand,
					config = config,
					segmentMask = CalibV34SegmentMask(),
					initState = null,
				)
				if (config.runR10) {
					val armCh = LinkedHashMap<String, CalibV34ChannelResidual>(8)
					if (armsRes.left.solved) {
						armCh.putAll(
							CalibV34ArmSolver.evalArmChannelResidualsForR10(
								precond,
								polarity,
								regimes,
								balance,
								r8Initial,
								armBand!!,
								config,
								armsRes.left,
							),
						)
					}
					if (armsRes.right.solved) {
						armCh.putAll(
							CalibV34ArmSolver.evalArmChannelResidualsForR10(
								precond,
								polarity,
								regimes,
								balance,
								r8Initial,
								armBand!!,
								config,
								armsRes.right,
							),
						)
					}
					precomputedArmResiduals = armCh
				}
				armBand?.release()
				armBand = null
				if (config.runR10 || config.runR11 || config.runR12) {
					bodyBand = CalibV34Precond.buildBandCopy(
						precond = precond,
						band = BAND_BODY_3_5HZ,
						sensorMask = buildBodySensorMask(precond, includeArms = false),
						includeQuat = false,
						includeK = true,
						includeOmega = false,
					)
				}
				armsRes
			} else {
				emptyArmsResult(r8Initial.mode)
			}

			var r8Cur = r8Initial
			var r9Cur = r9Initial
			var segMask = CalibV34SegmentMask()

			// Stage R10: Bad-segment & physical slip rejection (release R8/R9 channel residuals before re-solve)
			checkCalculation()
			val r10 = if (config.runR10) {
				val rej = CalibV34SlipReject.runBadSegmentReject(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand!!,
					armBand = armBand,
					r8 = r8Cur,
					r9 = r9Cur,
					config = config,
					doResolve = false,
					precomputedArmResiduals = precomputedArmResiduals,
				)
				precomputedArmResiduals = null
				r8Initial.channelResiduals = emptyMap()
				r8Cur.channelResiduals = emptyMap()
				segMask = rej.segmentMask
				var r8MaskTriggered = false
				var r9MaskTriggered = false
				for (k in segMask.masks.keys) {
					if (k.startsWith("ARM_")) r9MaskTriggered = true else r8MaskTriggered = true
				}
				var resolvedR8 = false
				var resolvedR9 = false
				if (r8MaskTriggered) {
					armBand?.release()
					armBand = null
					r8Cur = CalibV34BodySolver.runBodyLegsSolve(
						precond = precond,
						polarity = polarity,
						regimes = regimes,
						balance = balance,
						coarse = coarse,
						bodyBand = bodyBand!!,
						config = config,
						segmentMask = segMask,
					)
					resolvedR8 = true
				}
				if (hasArms && armMask != 0 && (r9MaskTriggered || resolvedR8) && (r9Cur.left.solved || r9Cur.right.solved)) {
					bodyBand?.release()
					bodyBand = null
					if (armBand == null) {
						armBand = CalibV34Precond.buildBandCopy(
							precond = precond,
							band = BAND_ARM_1_5HZ,
							sensorMask = armMask,
							includeQuat = false,
							includeK = true,
						)
					}
					r9Cur = CalibV34ArmSolver.runArmsSolve(
						precond = precond,
						polarity = polarity,
						regimes = regimes,
						balance = balance,
						r8 = r8Cur,
						armBand = armBand,
						config = config,
						segmentMask = segMask,
					)
					resolvedR9 = true
					if (config.runR11 || config.runR12) {
						bodyBand = CalibV34Precond.buildBandCopy(
							precond = precond,
							band = BAND_BODY_3_5HZ,
							sensorMask = buildBodySensorMask(precond, includeArms = false),
							includeQuat = false,
							includeK = true,
							includeOmega = false,
						)
					}
				}
				CalibV34RejectResult(
					rejectedBouts = rej.rejectedBouts,
					cusumSlips = rej.cusumSlips,
					gpcbSlips = rej.gpcbSlips,
					segmentMask = segMask,
					resolvedR8 = resolvedR8,
					resolvedR9 = resolvedR9,
					r8Out = r8Cur,
					r9Out = r9Cur,
				)
			} else {
				null
			}

			// Release R8/R9 per-sample channel residuals once R10 has consumed them (-~11 MB on 792 s)
			precomputedArmResiduals = null
			r8Initial.channelResiduals = emptyMap()
			r8Cur.channelResiduals = emptyMap()

			// Stage R11: 180-deg flip basin check & iterative escape (P8 + w_S_unif parity)
			checkCalculation()
			val r11 = if (config.runR11) {
				if (armBand == null && hasArms && armMask != 0 && (r9Cur.left.solved || r9Cur.right.solved)) {
					armBand = CalibV34Precond.buildBandCopy(
						precond = precond,
						band = BAND_ARM_1_5HZ,
						sensorMask = armMask,
						includeQuat = false,
						includeK = true,
					)
				}
				val flip = CalibV34FlipObs.runFlipCheck(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand!!,
					armBand = armBand,
					r8 = r8Cur,
					r9 = r9Cur,
					config = config,
					segmentMask = segMask,
				)
				r8Cur = flip.r8Out
				r9Cur = flip.r9Out
				flip
			} else {
				null
			}

			// Release armBand BEFORE R12 so Band-2 4.2 Hz 1-edge streaming stays well below -Xmx128M
			armBand?.release()
			armBand = null

			// Stage R12: Band-2 4.2 Hz strap polish & decoupled Fisher observability / PROVISIONAL_HOLD
			checkCalculation()
			val r12 = if (config.runR12) {
				CalibV34FlipObs.runStrapOffsetsAndObs(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand!!,
					r8 = r8Cur,
					r9 = r9Cur,
					r11 = r11,
					config = config,
					segmentMask = segMask,
				)
			} else {
				null
			}
			checkCalculation()

			val totalWallS = (System.nanoTime() - t0Ns) * 1e-9
			val pipeRes = CalibV34PipelineResult(
				recordingId = source.recordingId,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				coarse = coarse,
				r8Initial = r8Initial,
				r9Initial = r9Initial,
				r10 = r10,
				r11 = r11,
				r12 = r12,
				r8Final = r8Cur,
				r9Final = r9Cur,
				totalWallS = totalWallS,
			)
			return CalibV34PipelineOutcome(
				result = pipeRes,
				aborted = false,
				abortReason = null,
				permToCanonical = permToCanonical,
				torsoYawTravelDeg = torsoYawTravelDeg,
				hasSpliceBreaks = hasSpliceBreaks,
				connectedMask9 = connectedMask9,
				polarity = polarity,
				regimes = regimes,
			)
		} finally {
			armBand?.release()
			bodyBand?.release()
			precond.release()
		}
	}

	private fun hasAnyMissingImuAccel(precond: CalibV34PrecondResult, bodyBand: CalibV34BandCopy): Boolean {
		for (imu in 0 until NUM_IMU) {
			val sIdx = imuToSensor(imu)
			val ps = precond.sensors[sIdx] ?: continue
			if (!ps.present) continue
			if (!ps.hasAcceleration) return true
			val bs = bodyBand.sensors[sIdx] ?: return true
			var cnt = 0
			val flags = bs.flags
			for (t in flags.indices) {
				if (hasFlag(flags, t, FLAG_DERIV_OBS)) {
					cnt++
					if (cnt >= 25) break
				}
			}
			if (cnt < 25) return true
		}
		return false
	}

	private fun isValidPermutation9(perm: IntArray): Boolean {
		if (perm.size != NUM_IMU) return false
		var seen = 0
		for (c in 0 until NUM_IMU) {
			val r = perm[c]
			if (r !in 0 until NUM_IMU) return false
			val bit = 1 shl r
			if ((seen and bit) != 0) return false
			seen = seen or bit
		}
		return true
	}

	private fun applyAutoidPermutation(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		standAnchorOverride: UnifiedCalibrationSolver.StandAnchorInput?,
	): Pair<CalibV34PolarityResult, CalibV34RegimesResult> {
		val perm = regimes.autoidPermToCanonical

		// 1. Permute precond IMU slots (3..11) in-place using shallow sensorIdx wrappers
		val oldPre = arrayOfNulls<CalibV34PrecondSensor>(NUM_IMU)
		for (i in 0 until NUM_IMU) oldPre[i] = precond.sensors[imuToSensor(i)]
		for (c in 0 until NUM_IMU) {
			val s = oldPre[perm[c]]
			val newIdx = imuToSensor(c)
			precond.sensors[newIdx] = if (s != null) withPrecondSensorIdx(s, newIdx) else null
		}

		// 2. Permute bodyBand IMU slots (3..11) in-place using shallow sensorIdx wrappers
		val oldBand = arrayOfNulls<CalibV34BandSensor>(NUM_IMU)
		for (i in 0 until NUM_IMU) oldBand[i] = bodyBand.sensors[imuToSensor(i)]
		for (c in 0 until NUM_IMU) {
			val s = oldBand[perm[c]]
			val newIdx = imuToSensor(c)
			bodyBand.sensors[newIdx] = if (s != null) withBandSensorIdx(s, newIdx) else null
		}

		// 3. Permute polarity arrays by perm[c]
		val newPol = CalibV34PolarityResult(
			opIdx = IntArray(NUM_IMU) { c -> polarity.opIdx[perm[c]] },
			opDet = IntArray(NUM_IMU) { c -> polarity.opDet[perm[c]] },
			flipped = BooleanArray(NUM_IMU) { c -> polarity.flipped[perm[c]] },
			quarantined = BooleanArray(NUM_IMU) { c -> polarity.quarantined[perm[c]] },
			r2Best = DoubleArray(NUM_IMU) { c -> polarity.r2Best[perm[c]] },
			r2Identity = DoubleArray(NUM_IMU) { c -> polarity.r2Identity[perm[c]] },
			margin = DoubleArray(NUM_IMU) { c -> polarity.margin[perm[c]] },
			evaluated = BooleanArray(NUM_IMU) { c -> polarity.evaluated[perm[c]] },
			votes = IntArray(NUM_IMU) { c -> polarity.votes[perm[c]] },
			vertCorr = DoubleArray(NUM_IMU) { c -> polarity.vertCorr[perm[c]] },
		)

		// 4. Re-run R5 regimes on canonical permuted sensors (runAutoid=false) so
		//    thighLCos, thighRCos, plantedLW/RW, nonSeatedW, walkSwingW, and rStand are exact.
		val permutedAnchor = if (standAnchorOverride != null) {
			val qOld = standAnchorOverride.qRawStand
			val qNew = qOld.copyOf()
			for (c in 0 until NUM_IMU) {
				val src = perm[c]
				if (c < qNew.size && src in qOld.indices) {
					qNew[c] = qOld[src]
				}
			}
			UnifiedCalibrationSolver.StandAnchorInput(
				hasExplicitStandWindow = standAnchorOverride.hasExplicitStandWindow,
				qRawStand = qNew,
				hmdYawStandRad = standAnchorOverride.hmdYawStandRad,
				yStandM = standAnchorOverride.yStandM,
			)
		} else {
			null
		}
		val reReg = CalibV34Regimes.runRegimesAndAutoId(
			precond = precond,
			bodyBand = bodyBand,
			polarity = newPol,
			runAutoid = false,
			standAnchorOverride = permutedAnchor,
		)
		val rStandOut = if (standAnchorOverride != null) {
			Array(NUM_IMU) { c -> regimes.rStand[perm[c]].copyOf() }
		} else {
			reReg.rStand
		}
		val mergedReg = CalibV34RegimesResult(
			nGrid = reReg.nGrid,
			standAnchorIdx = reReg.standAnchorIdx,
			hmdYawStandRad = reReg.hmdYawStandRad,
			yStandM = reReg.yStandM,
			heightScaleM = reReg.heightScaleM,
			standMask = reReg.standMask,
			rStand = rStandOut,
			bodyStillW = reReg.bodyStillW,
			nonSeatedW = reReg.nonSeatedW,
			plantedLW = reReg.plantedLW,
			plantedRW = reReg.plantedRW,
			walkSwingW = reReg.walkSwingW,
			bendExcW = reReg.bendExcW,
			dropFrac = reReg.dropFrac,
			vXzMps = reReg.vXzMps,
			thighLCos = reReg.thighLCos,
			thighRCos = reReg.thighRCos,
			autoidPermToCanonical = perm.copyOf(),
			autoidIdentified = true,
			autoidSwapped = true,
			autoidLrConfident = regimes.autoidLrConfident,
			autoidLrSnr = regimes.autoidLrSnr,
			autoidMargin = regimes.autoidMargin,
			autoidArmSidesKnown = regimes.autoidArmSidesKnown,
			squatBendFrames = reReg.squatBendFrames,
			headTurnFrames = reReg.headTurnFrames,
			walkFwdSamples = reReg.walkFwdSamples,
			peakTiltDeg = reReg.peakTiltDeg,
		)
		return Pair(newPol, mergedReg)
	}

	private fun withPrecondSensorIdx(s: CalibV34PrecondSensor, newIdx: Int): CalibV34PrecondSensor = if (s.sensorIdx == newIdx) {
		s
	} else {
		CalibV34PrecondSensor(
			sensorIdx = newIdx,
			isOptical = s.isOptical,
			hasAcceleration = s.hasAcceleration,
			present = s.present,
			nGrid = s.nGrid,
			qx = s.qx,
			qy = s.qy,
			qz = s.qz,
			qw = s.qw,
			vx = s.vx,
			vy = s.vy,
			vz = s.vz,
			omegaMagDps = s.omegaMagDps,
			flags = s.flags,
			bqFlags = s.bqFlags,
			droppedBaseBad = s.droppedBaseBad,
			droppedArtifactFault = s.droppedArtifactFault,
			validRawCount = s.validRawCount,
		)
	}

	private fun withBandSensorIdx(s: CalibV34BandSensor, newIdx: Int): CalibV34BandSensor = if (s.sensorIdx == newIdx) {
		s
	} else {
		CalibV34BandSensor(
			sensorIdx = newIdx,
			band = s.band,
			nGrid = s.nGrid,
			ax = s.ax,
			ay = s.ay,
			az = s.az,
			flags = s.flags,
			qx = s.qx,
			qy = s.qy,
			qz = s.qz,
			qw = s.qw,
			px = s.px,
			py = s.py,
			pz = s.pz,
			omegaMagDps = s.omegaMagDps,
			k = s.k,
		)
	}

	private fun computeConnectedMask9(precond: CalibV34PrecondResult): Int {
		var mask = 0
		for (imu in 0 until NUM_IMU) {
			if (precond.sensors[imuToSensor(imu)]?.present == true) {
				mask = mask or (1 shl imu)
			}
		}
		return mask
	}

	private fun computeTorsoYawTravelDeg(precond: CalibV34PrecondResult): Double {
		val s = when {
			precond.sensors[S_CHEST]?.present == true -> precond.sensors[S_CHEST]
			precond.sensors[S_HIP]?.present == true -> precond.sensors[S_HIP]
			precond.sensors[S_WAIST]?.present == true -> precond.sensors[S_WAIST]
			else -> null
		} ?: return 0.0
		val n = s.nGrid
		val r9 = DoubleArray(9)
		var prevT = -1
		var prevYaw = 0.0
		var totalRad = 0.0
		for (t in 0 until n) {
			if (!hasFlag(s.flags, t, FLAG_OBSERVED)) continue
			val qx = s.qx[t].toDouble()
			val qy = s.qy[t].toDouble()
			val qz = s.qz[t].toDouble()
			val qw = s.qw[t].toDouble()
			if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) continue
			IkMath.quatToMat3(qx, qy, qz, qw, r9, 0)
			val yaw = IkMath.verticalYawRadFromMat3(r9, 0)
			if (prevT >= 0 && (t - prevT) <= 25) {
				totalRad += abs(IkMath.wrapRad(yaw - prevYaw))
			}
			prevT = t
			prevYaw = yaw
		}
		return totalRad * RAD_TO_DEG
	}

	private fun detectSpliceBreaks(precond: CalibV34PrecondResult): Boolean {
		val gapFrames = (SPLICE_GAP_S / DT_GRID).toInt()
		val jumpSqThresh = SPLICE_HMD_JUMP_M * SPLICE_HMD_JUMP_M
		val head = precond.sensors[S_HEAD]
		if (head != null && head.present) {
			var prevT = -1
			var px = 0.0
			var py = 0.0
			var pz = 0.0
			for (t in 0 until head.nGrid) {
				if (!hasFlag(head.flags, t, FLAG_OBSERVED)) continue
				val vx = head.vx[t].toDouble()
				val vy = head.vy[t].toDouble()
				val vz = head.vz[t].toDouble()
				if (!vx.isFinite() || !vy.isFinite() || !vz.isFinite()) continue
				if (prevT >= 0) {
					if ((t - prevT) > gapFrames) return true
					val dx = vx - px
					val dy = vy - py
					val dz = vz - pz
					if (dx * dx + dy * dy + dz * dz > jumpSqThresh) return true
				}
				prevT = t
				px = vx
				py = vy
				pz = vz
			}
		}
		val bodyCheck = intArrayOf(S_CHEST, S_HIP)
		for (sIdx in bodyCheck) {
			val s = precond.sensors[sIdx] ?: continue
			if (!s.present) continue
			var prevT = -1
			for (t in 0 until s.nGrid) {
				if (!hasFlag(s.flags, t, FLAG_OBSERVED)) continue
				if (prevT >= 0 && (t - prevT) > gapFrames) return true
				prevT = t
			}
		}
		return false
	}

	private fun buildBodySensorMask(precond: CalibV34PrecondResult, includeArms: Boolean): Int {
		var mask = 0
		if (precond.sensors[S_HEAD]?.present == true) {
			mask = mask or (1 shl S_HEAD)
		}
		if (includeArms &&
			(precond.sensors[S_L_UA]?.present == true || precond.sensors[S_R_UA]?.present == true)
		) {
			if (precond.sensors[S_L_CTRL]?.present == true) {
				mask = mask or (1 shl S_L_CTRL)
			}
			if (precond.sensors[S_R_CTRL]?.present == true) {
				mask = mask or (1 shl S_R_CTRL)
			}
		}
		for (imu in 0 until NUM_IMU) {
			if (!includeArms && (imu == IMU_L_UA || imu == IMU_R_UA)) continue
			val sIdx = imuToSensor(imu)
			if (precond.sensors[sIdx]?.present == true) {
				mask = mask or (1 shl sIdx)
			}
		}
		return mask
	}

	private fun hasActiveArms(precond: CalibV34PrecondResult): Boolean {
		val lOk = precond.sensors[S_L_UA]?.present == true
		val rOk = precond.sensors[S_R_UA]?.present == true
		return lOk || rOk
	}

	private fun buildArmSensorMask(precond: CalibV34PrecondResult): Int {
		var mask = 0
		val armSlots = intArrayOf(S_HEAD, S_CHEST, S_L_UA, S_R_UA, S_L_CTRL, S_R_CTRL)
		for (sIdx in armSlots) {
			if (precond.sensors[sIdx]?.present == true) {
				mask = mask or (1 shl sIdx)
			}
		}
		return mask
	}

	private fun trimBodyBandBeforeR8(bodyBand: CalibV34BandCopy) {
		for (s in bodyBand.sensors) {
			if (s != null) {
				s.qx = null
				s.qy = null
				s.qz = null
				s.qw = null
				s.omegaMagDps = null
			}
		}
		bodyBand.sensors[S_L_UA]?.release()
		bodyBand.sensors[S_L_UA] = null
		bodyBand.sensors[S_R_UA]?.release()
		bodyBand.sensors[S_R_UA] = null
		bodyBand.sensors[S_L_CTRL]?.release()
		bodyBand.sensors[S_L_CTRL] = null
		bodyBand.sensors[S_R_CTRL]?.release()
		bodyBand.sensors[S_R_CTRL] = null
	}

	private fun emptyArmsResult(mode: String): CalibV34ArmsResult = CalibV34ArmsResult(
		left = emptySingleArm(0, IMU_L_UA, mode),
		right = emptySingleArm(1, IMU_R_UA, mode),
	)

	private fun emptySingleArm(side: Int, imuSlot: Int, mode: String): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
		side = side,
		imuSlot = imuSlot,
		solved = false,
		mode = mode,
		reason = "unavailable",
		phiRad = 0.0,
		dyRad = 0.0,
		dxRad = 0.0,
		dzRad = 0.0,
		uB = DoubleArray(3),
		uRt = DoubleArray(3),
		lUaM = 0.0,
		kSta = 1.0,
		dCtrlElbow = DoubleArray(3),
		driftMode = "zero",
		knotT = DoubleArray(0),
		driftCoeffs = DoubleArray(0),
		driftActive = false,
		driftMaxSpanDeg = 0.0,
		chaFisherRatio = 0.0,
		chaDc = 0.0,
		el3dRmsM = 0.0,
		condNumber = Double.POSITIVE_INFINITY,
		svMin = 0.0,
		ridgeGated = false,
		localSigmaDeg = 999.0,
		localGamma = 0.0,
		hPoseFlat = null,
	)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_OPT
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.OPT_HEAD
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
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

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

	// Velocity-free HEAD-CHEST pose lead constants (pipeline_r1_r12.py v4.1)
	private const val HC_TAU_MAX_LAG_MS = 80
	private const val HC_TAU_STEP_MS = 2
	private const val HC_TAU_MIN_SAMPLES = 200
	private const val HC_TAU_MIN_DURATION_S = 2.0
	private const val HC_TAU_MIN_CH_ACC_STD = 0.15
	private const val HC_TAU_MIN_CORR = 0.45
	private const val HC_TAU_MIN_DROP_FRAC = 0.03
	private const val HC_TAU_MAX_LEVER_M = 0.45
	private const val HC_TAU_RIDGE = 1e-6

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

			// Validate headOpticalLeadMode per pipeline_r1_r12.py
			require(
				config.headOpticalLeadMode == "off" ||
					config.headOpticalLeadMode == "head_svf" ||
					config.headOpticalLeadMode == "head_r8",
			) { "Unknown headOpticalLeadMode: ${config.headOpticalLeadMode}" }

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

			// v4.1 post-R4 vertical (+Y only) accel DC bias compensation before final R3 bands
			if (config.enableVerticalAccelBias) {
				CalibV34Precond.estimateAndApplyVerticalAccelBias(precond, polarity)
				var biasApplied = false
				for (imu in 0 until NUM_IMU) {
					if (precond.accelBiasAppliedYMps2[imu] != 0.0) {
						biasApplied = true
						break
					}
				}
				if (biasApplied) {
					bodyBand.release()
					bodyBand = CalibV34Precond.buildBandCopy(
						precond = precond,
						band = BAND_BODY_3_5HZ,
						sensorMask = bodyMaskFull,
						includeQuat = true,
						includeK = true,
						includeOmega = false,
					)
				}
			}

			// v4.1 C1b controller glide hygiene mask while raw SLIMEHR2 lin_vel_mps is accessible
			if (config.c1bExcludeCtrlGlides && source.isSlimeHr2 && precond.ctrlFaultKeepL == null) {
				CalibV34Precond.populateCtrlGlideMasksR4(precond, source)
			}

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

			var balance = CalibV34Regimes.runPoseBalance(
				precond = precond,
				regimes = regimes,
				bodyBand = bodyBand,
				armBand = armBand,
				strapBand = null,
				polarity = polarity,
			)

			checkCalculation()
			val opticalFrameStatus = CalibV34Coarse.computeOpticalFrameStatus(source, balance.dtS)
			var coarse = CalibV34Coarse.runCoarseSearch(
				precond = precond,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				bodyBand = bodyBand,
				armBand = armBand,
				calibratedBonesM = config.calibratedBonesM,
				scaleSource = config.scaleSource,
				opticalFrameStatus = opticalFrameStatus,
			)

			// v4.1 velocity-free HEAD-CHEST pose lead estimator (shifts HEAD only; controllers untouched)
			if (config.headOpticalLeadMode != "off" || config.useOpenVrPoseLeadTau) {
				val tauHeadS = estimateHeadChestPoseLeadTau(precond, balance, coarse, bodyBand)
				precond.opticalTauBySlotS[OPT_HEAD] = tauHeadS
				if (config.useOpenVrPoseLeadTau && abs(tauHeadS) >= 1e-12) {
					precond.openvrPipeShifted = true
					armBand?.release()
					armBand = null
					shiftHeadOpticalInPrecond(precond, tauHeadS)
					bodyBand.release()
					bodyBand = CalibV34Precond.buildBandCopy(
						precond = precond,
						band = BAND_BODY_3_5HZ,
						sensorMask = buildBodySensorMask(precond, includeArms = true),
						includeQuat = true,
						includeK = true,
						includeOmega = false,
					)
					regimes = CalibV34Regimes.runRegimesAndAutoId(
						precond = precond,
						bodyBand = bodyBand,
						polarity = polarity,
						runAutoid = false,
						standAnchorOverride = config.standAnchorOverride,
					)
					trimBodyBandBeforeR8(bodyBand)
					if (hasArms && armMask != 0) {
						armBand = CalibV34Precond.buildBandCopy(
							precond = precond,
							band = BAND_ARM_1_5HZ,
							sensorMask = armMask,
							includeQuat = false,
							includeK = true,
						)
					}
					balance = CalibV34Regimes.runPoseBalance(
						precond = precond,
						regimes = regimes,
						bodyBand = bodyBand,
						armBand = armBand,
						strapBand = null,
						polarity = polarity,
					)
					coarse = CalibV34Coarse.runCoarseSearch(
						precond = precond,
						polarity = polarity,
						regimes = regimes,
						balance = balance,
						bodyBand = bodyBand,
						armBand = armBand,
						calibratedBonesM = config.calibratedBonesM,
						scaleSource = config.scaleSource,
						opticalFrameStatus = opticalFrameStatus,
					)
				}
			}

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
					gpcbBursts = rej.gpcbBursts,
					magSteps = rej.magSteps,
					verticalHmdWarps = rej.verticalHmdWarps,
					attachmentStaleAtEnd = rej.attachmentStaleAtEnd,
					slipWarnings = rej.slipWarnings,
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

			// v4.1 post-R11 3-part physical floor-uncertainty guard (FTS only)
			if (config.enableFloorSensitivity && bodyBand != null && r8Cur.mode == "fts") {
				checkCalculation()
				r8Cur = applyFloorSensitivityPostR11(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand!!,
					config = config,
					r8Cur = r8Cur,
					r10 = r10,
					segMask = segMask,
				)
			}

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
					r10 = r10,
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

		// 3. Permute polarity arrays and v4.1 accel-bias arrays by perm[c]
		val oldBiasY = precond.accelBiasAppliedYMps2.copyOf()
		val oldBiasReason = precond.accelBiasReason.copyOf()
		val oldBiasNQ = precond.accelBiasNQuiet.copyOf()
		val oldBiasNI = precond.accelBiasNInliersY.copyOf()
		for (c in 0 until NUM_IMU) {
			val src = perm[c]
			precond.accelBiasAppliedYMps2[c] = oldBiasY[src]
			precond.accelBiasReason[c] = oldBiasReason[src]
			precond.accelBiasNQuiet[c] = oldBiasNQ[src]
			precond.accelBiasNInliersY[c] = oldBiasNI[src]
		}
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
			decision = Array(NUM_IMU) { c -> polarity.decision[perm[c]] },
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
			standAnchorCleanIdx = reReg.standAnchorCleanIdx,
			hmdYawStandCleanRad = reReg.hmdYawStandCleanRad,
			yStandCleanM = reReg.yStandCleanM,
			standMaskClean = reReg.standMaskClean,
			footContactLW = reReg.footContactLW,
			footContactRW = reReg.footContactRW,
			ankleStillLW = reReg.ankleStillLW,
			ankleStillRW = reReg.ankleStillRW,
			supportWithMotionLW = reReg.supportWithMotionLW,
			supportWithMotionRW = reReg.supportWithMotionRW,
			stancePostureW = reReg.stancePostureW,
			supportLW = reReg.supportLW,
			supportRW = reReg.supportRW,
			pivotFixedLW = reReg.pivotFixedLW,
			pivotFixedRW = reReg.pivotFixedRW,
			rollingLW = reReg.rollingLW,
			rollingRW = reReg.rollingRW,
			shankStillLW = reReg.shankStillLW,
			shankStillRW = reReg.shankStillRW,
			swingLW = reReg.swingLW,
			swingRW = reReg.swingRW,
			walkMotionW = reReg.walkMotionW,
			nonSeatedCleanW = reReg.nonSeatedCleanW,
			nonSeatedCleanLW = reReg.nonSeatedCleanLW,
			nonSeatedCleanRW = reReg.nonSeatedCleanRW,
			bodyStillCleanW = reReg.bodyStillCleanW,
			quietStandCleanW = reReg.quietStandCleanW,
			bendExcCleanW = reReg.bendExcCleanW,
			chestSagGuardCleanW = reReg.chestSagGuardCleanW,
			walkMotionValid = reReg.walkMotionValid,
			pivotValidL = reReg.pivotValidL,
			pivotValidR = reReg.pivotValidR,
			nonSeatedLW = reReg.nonSeatedLW,
			nonSeatedRW = reReg.nonSeatedRW,
			chestSagGuardW = reReg.chestSagGuardW,
			lyingOnlyClip = reReg.lyingOnlyClip,
			anchorScoreTs = reReg.anchorScoreTs,
			standAnchorCleanUsedFallback = reReg.standAnchorCleanUsedFallback,
			autoidReason = regimes.autoidReason,
			autoidWithheldSamples = regimes.autoidWithheldSamples,
			autoidConfirmationMargin = regimes.autoidConfirmationMargin,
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

	/**
	 * Exact v4.1 velocity-free HEAD-CHEST pose lead estimator (`pipeline_r1_r12.py`).
	 * Fits free (u_hd, u_ch) by streaming 6x6 LS at each lag in [-80, +80] ms step 2 ms.
	 * Returns tau_s (< 0 means HMD leads IMU; sample HMD at t + tau_s), or 0.0 on reject.
	 */
	private fun estimateHeadChestPoseLeadTau(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
	): Double {
		val nGrid = precond.nGrid
		if (nGrid < HC_TAU_MIN_SAMPLES) return 0.0
		if ((nGrid - 1) * DT_GRID < HC_TAU_MIN_DURATION_S) return 0.0
		val hd = bodyBand.sensors[S_HEAD] ?: return 0.0
		val ch = bodyBand.sensors[S_CHEST] ?: return 0.0
		val kHd = hd.k ?: return 0.0
		val kCh = ch.k ?: return 0.0
		val mHd = balance.bandMasks[BAND_BODY_3_5HZ][S_HEAD] ?: return 0.0
		val mCh = balance.bandMasks[BAND_BODY_3_5HZ][S_CHEST] ?: return 0.0

		val headDok = BooleanArray(nGrid)
		val chDok = BooleanArray(nGrid)
		for (t in 0 until nGrid) {
			headDok[t] = hasFlag(mHd, t, FLAG_DERIV_OBS) &&
				hd.ax[t].isFinite() &&
				hd.ay[t].isFinite() &&
				hd.az[t].isFinite() &&
				isAllFiniteK(kHd, t)
			chDok[t] = hasFlag(mCh, t, FLAG_DERIV_OBS) &&
				ch.ax[t].isFinite() &&
				ch.ay[t].isFinite() &&
				ch.az[t].isFinite() &&
				isAllFiniteK(kCh, t)
		}

		// Exclude controller-near-HMD frames (< 0.25 m)
		val handNear = BooleanArray(nGrid)
		val gHd = precond.sensors[S_HEAD]
		if (gHd != null && gHd.present) {
			for (hSlot in intArrayOf(S_L_CTRL, S_R_CTRL)) {
				val gh = precond.sensors[hSlot] ?: continue
				if (!gh.present) continue
				for (t in 0 until nGrid) {
					if (!hasFlag(gh.flags, t, FLAG_OBSERVED)) continue
					val hx = gHd.vx[t].toDouble()
					val hy = gHd.vy[t].toDouble()
					val hz = gHd.vz[t].toDouble()
					val cx = gh.vx[t].toDouble()
					val cy = gh.vy[t].toDouble()
					val cz = gh.vz[t].toDouble()
					if (!hx.isFinite() ||
						!hy.isFinite() ||
						!hz.isFinite() ||
						!cx.isFinite() ||
						!cy.isFinite() ||
						!cz.isFinite()
					) {
						continue
					}
					val dx = cx - hx
					val dy = cy - hy
					val dz = cz - hz
					if (dx * dx + dy * dy + dz * dz < 0.0625) handNear[t] = true
				}
			}
		}

		// Eroded headDok by margin = ceil((maxLag + 5) * 1e-3 / DT_GRID) + 2
		val margin = ceil((HC_TAU_MAX_LAG_MS + 5.0) * 1e-3 / DT_GRID).toInt() + 2
		val idxBuf = IntArray(nGrid)
		var nValid = 0
		var badRun = margin
		val goodAfter = IntArray(nGrid)
		var run = 0
		for (t in nGrid - 1 downTo 0) {
			run = if (headDok[t]) run + 1 else 0
			goodAfter[t] = run
		}
		for (t in 0 until nGrid) {
			if (!headDok[t]) {
				badRun = 0
				continue
			}
			if (badRun >= margin && goodAfter[t] > margin && chDok[t] && !handNear[t]) {
				idxBuf[nValid++] = t
			}
			badRun++
		}
		if (nValid < HC_TAU_MIN_SAMPLES) return 0.0

		val step = if (nValid > 15000) max(1, nValid / 15000) else 1
		val nE = (nValid + step - 1) / step
		val idxEval = IntArray(nE) { i -> idxBuf[i * step] }

		val phiCh = if (coarse.phiInitRad[IMU_CHEST].isFinite()) coarse.phiInitRad[IMU_CHEST] else 0.0
		val cPhi = cos(phiCh)
		val sPhi = sin(phiCh)

		// Compute chest accel world mean & std
		var mx = 0.0
		var my = 0.0
		var mz = 0.0
		val aChW = FloatArray(nE * 3)
		for (i in 0 until nE) {
			val t = idxEval[i]
			val ax = ch.ax[t].toDouble()
			val ay = ch.ay[t].toDouble()
			val az = ch.az[t].toDouble()
			val wx = cPhi * ax + sPhi * az
			val wy = ay
			val wz = -sPhi * ax + cPhi * az
			aChW[i * 3 + 0] = wx.toFloat()
			aChW[i * 3 + 1] = wy.toFloat()
			aChW[i * 3 + 2] = wz.toFloat()
			mx += wx
			my += wy
			mz += wz
		}
		mx /= nE
		my /= nE
		mz /= nE
		var varSum = 0.0
		for (i in 0 until nE) {
			val dx = aChW[i * 3 + 0] - mx
			val dy = aChW[i * 3 + 1] - my
			val dz = aChW[i * 3 + 2] - mz
			varSum += dx * dx + dy * dy + dz * dz
		}
		val chAccStd = sqrt(varSum / nE)
		if (!chAccStd.isFinite() || chAccStd < HC_TAU_MIN_CH_ACC_STD) return 0.0

		// Build run-wise natural cubic spline second derivatives M for HEAD (a + K = 12 channels)
		val hdCh = Array(12) { c ->
			when (c) {
				0 -> hd.ax
				1 -> hd.ay
				2 -> hd.az
				else -> kHd[c - 3]
			}
		}
		val hdM = Array(12) { FloatArray(nGrid) }
		solveNaturalCubicSplineRuns(hdCh, hdM, headDok, nGrid)

		val nLags = (2 * HC_TAU_MAX_LAG_MS) / HC_TAU_STEP_MS + 1
		var bestMs = 0
		var bestRms = Double.POSITIVE_INFINITY
		var rms0 = Double.POSITIVE_INFINITY
		var bestUHdNorm = 0.0
		var bestUChNorm = 0.0
		var bestRY = 0.0
		var bestRXz = 0.0

		val hMat = DoubleArray(36)
		val lMat = DoubleArray(36)
		val gVec = DoubleArray(6)
		val sol = DoubleArray(6)
		val kcW = DoubleArray(9)
		val kh = DoubleArray(9)
		val bRow = DoubleArray(3)
		val aRow = DoubleArray(6)
		val lagOut = DoubleArray(5) // rms, uHdN, uChN, rY, rXz

		for (li in 0 until nLags) {
			val lagMs = -HC_TAU_MAX_LAG_MS + li * HC_TAU_STEP_MS
			val ok = evalHeadChestLag(
				lagMs = lagMs,
				nGrid = nGrid,
				nE = nE,
				idxEval = idxEval,
				headDok = headDok,
				hdCh = hdCh,
				hdM = hdM,
				kCh = kCh,
				aChW = aChW,
				cPhi = cPhi,
				sPhi = sPhi,
				hMat = hMat,
				lMat = lMat,
				gVec = gVec,
				sol = sol,
				kcW = kcW,
				kh = kh,
				bRow = bRow,
				aRow = aRow,
				out = lagOut,
			)
			if (!ok) continue
			val rms = lagOut[0]
			if (lagMs == 0) rms0 = rms
			if (rms < bestRms) {
				bestRms = rms
				bestMs = lagMs
				bestUHdNorm = lagOut[1]
				bestUChNorm = lagOut[2]
				bestRY = lagOut[3]
				bestRXz = lagOut[4]
			}
		}

		if (!rms0.isFinite() || !bestRms.isFinite()) return 0.0
		if (bestMs <= -HC_TAU_MAX_LAG_MS || bestMs >= HC_TAU_MAX_LAG_MS) return 0.0
		if (bestUHdNorm > HC_TAU_MAX_LEVER_M || bestUChNorm > HC_TAU_MAX_LEVER_M) return 0.0
		if (bestRY < HC_TAU_MIN_CORR || bestRXz < HC_TAU_MIN_CORR) return 0.0
		val dropFrac = (rms0 - bestRms) / max(rms0, 1e-9)
		if (dropFrac < HC_TAU_MIN_DROP_FRAC) return 0.0
		return bestMs * 1e-3
	}

	private fun evalHeadChestLag(
		lagMs: Int,
		nGrid: Int,
		nE: Int,
		idxEval: IntArray,
		headDok: BooleanArray,
		hdCh: Array<FloatArray>,
		hdM: Array<FloatArray>,
		kCh: Array<FloatArray>,
		aChW: FloatArray,
		cPhi: Double,
		sPhi: Double,
		hMat: DoubleArray,
		lMat: DoubleArray,
		gVec: DoubleArray,
		sol: DoubleArray,
		kcW: DoubleArray,
		kh: DoubleArray,
		bRow: DoubleArray,
		aRow: DoubleArray,
		out: DoubleArray,
	): Boolean {
		val shiftF = lagMs * 1e-3 / DT_GRID
		hMat.fill(0.0)
		gVec.fill(0.0)
		var nSeen = 0
		for (i in 0 until nE) {
			val t = idxEval[i]
			val u = t + shiftF
			val i0 = floor(u).toInt()
			val f = u - i0
			val i1 = i0 + 1
			if (i0 < 0 || i1 >= nGrid || !headDok[i0] || !headDok[i1]) return false
			nSeen++
			val ahx = evalNatSpline(hdCh[0], hdM[0], i0, i1, f)
			val ahy = evalNatSpline(hdCh[1], hdM[1], i0, i1, f)
			val ahz = evalNatSpline(hdCh[2], hdM[2], i0, i1, f)
			for (c in 0 until 9) kh[c] = evalNatSpline(hdCh[3 + c], hdM[3 + c], i0, i1, f)
			rotateKByY(kCh, t, cPhi, sPhi, kcW)
			bRow[0] = aChW[i * 3 + 0] - ahx
			bRow[1] = aChW[i * 3 + 1] - ahy
			bRow[2] = aChW[i * 3 + 2] - ahz
			for (r in 0 until 3) {
				val row = r * 3
				aRow[0] = kh[row + 0]
				aRow[1] = kh[row + 1]
				aRow[2] = kh[row + 2]
				aRow[3] = -kcW[row + 0]
				aRow[4] = -kcW[row + 1]
				aRow[5] = -kcW[row + 2]
				val bv = bRow[r]
				for (p in 0 until 6) {
					gVec[p] += aRow[p] * bv
					for (q in p until 6) {
						hMat[p * 6 + q] += aRow[p] * aRow[q]
					}
				}
			}
		}
		if (nSeen == 0) return false
		for (p in 0 until 6) {
			hMat[p * 6 + p] += HC_TAU_RIDGE
			for (q in 0 until p) hMat[p * 6 + q] = hMat[q * 6 + p]
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, hMat, gVec, sol, lMat)) return false
		val uHdN = sqrt(sol[0] * sol[0] + sol[1] * sol[1] + sol[2] * sol[2])
		val uChN = sqrt(sol[3] * sol[3] + sol[4] * sol[4] + sol[5] * sol[5])

		var resSq = 0.0
		var sumHy = 0.0
		var sumCy = 0.0
		var sumHxz = 0.0
		var sumCxz = 0.0
		for (i in 0 until nE) {
			val t = idxEval[i]
			val u = t + shiftF
			val i0 = floor(u).toInt()
			val f = u - i0
			val i1 = i0 + 1
			if (i0 < 0 || i1 >= nGrid || !headDok[i0] || !headDok[i1]) continue
			val ahx = evalNatSpline(hdCh[0], hdM[0], i0, i1, f)
			val ahy = evalNatSpline(hdCh[1], hdM[1], i0, i1, f)
			val ahz = evalNatSpline(hdCh[2], hdM[2], i0, i1, f)
			for (c in 0 until 9) kh[c] = evalNatSpline(hdCh[3 + c], hdM[3 + c], i0, i1, f)
			rotateKByY(kCh, t, cPhi, sPhi, kcW)
			val hx = ahx + kh[0] * sol[0] + kh[1] * sol[1] + kh[2] * sol[2]
			val hy = ahy + kh[3] * sol[0] + kh[4] * sol[1] + kh[5] * sol[2]
			val hz = ahz + kh[6] * sol[0] + kh[7] * sol[1] + kh[8] * sol[2]
			val cx = aChW[i * 3 + 0] + kcW[0] * sol[3] + kcW[1] * sol[4] + kcW[2] * sol[5]
			val cy = aChW[i * 3 + 1] + kcW[3] * sol[3] + kcW[4] * sol[4] + kcW[5] * sol[5]
			val cz = aChW[i * 3 + 2] + kcW[6] * sol[3] + kcW[7] * sol[4] + kcW[8] * sol[5]
			val ex = hx - cx
			val ey = hy - cy
			val ez = hz - cz
			resSq += ex * ex + ey * ey + ez * ez
			sumHy += hy
			sumCy += cy
			sumHxz += hx + hz
			sumCxz += cx + cz
		}
		val rms = sqrt(resSq / nE)
		val mHy = sumHy / nE
		val mCy = sumCy / nE
		val mHxz = sumHxz / (2.0 * nE)
		val mCxz = sumCxz / (2.0 * nE)
		var numY = 0.0
		var dHy = 0.0
		var dCy = 0.0
		var numXz = 0.0
		var dHxz = 0.0
		var dCxz = 0.0
		for (i in 0 until nE) {
			val t = idxEval[i]
			val u = t + shiftF
			val i0 = floor(u).toInt()
			val f = u - i0
			val i1 = i0 + 1
			if (i0 < 0 || i1 >= nGrid || !headDok[i0] || !headDok[i1]) continue
			val ahx = evalNatSpline(hdCh[0], hdM[0], i0, i1, f)
			val ahy = evalNatSpline(hdCh[1], hdM[1], i0, i1, f)
			val ahz = evalNatSpline(hdCh[2], hdM[2], i0, i1, f)
			for (c in 0 until 9) kh[c] = evalNatSpline(hdCh[3 + c], hdM[3 + c], i0, i1, f)
			rotateKByY(kCh, t, cPhi, sPhi, kcW)
			val hx = ahx + kh[0] * sol[0] + kh[1] * sol[1] + kh[2] * sol[2] - mHxz
			val hy = ahy + kh[3] * sol[0] + kh[4] * sol[1] + kh[5] * sol[2] - mHy
			val hz = ahz + kh[6] * sol[0] + kh[7] * sol[1] + kh[8] * sol[2] - mHxz
			val cx = aChW[i * 3 + 0] + kcW[0] * sol[3] + kcW[1] * sol[4] + kcW[2] * sol[5] - mCxz
			val cy = aChW[i * 3 + 1] + kcW[3] * sol[3] + kcW[4] * sol[4] + kcW[5] * sol[5] - mCy
			val cz = aChW[i * 3 + 2] + kcW[6] * sol[3] + kcW[7] * sol[4] + kcW[8] * sol[5] - mCxz
			numY += hy * cy
			dHy += hy * hy
			dCy += cy * cy
			numXz += hx * cx + hz * cz
			dHxz += hx * hx + hz * hz
			dCxz += cx * cx + cz * cz
		}
		out[0] = rms
		out[1] = uHdN
		out[2] = uChN
		out[3] = if (dHy > 1e-24 && dCy > 1e-24) numY / sqrt(dHy * dCy) else 0.0
		out[4] = if (dHxz > 1e-24 && dCxz > 1e-24) numXz / sqrt(dHxz * dCxz) else 0.0
		return true
	}

	private fun rotateKByY(kCh: Array<FloatArray>, t: Int, cPhi: Double, sPhi: Double, out: DoubleArray) {
		for (col in 0 until 3) {
			val r0 = kCh[col][t].toDouble()
			val r1 = kCh[3 + col][t].toDouble()
			val r2 = kCh[6 + col][t].toDouble()
			out[col] = cPhi * r0 + sPhi * r2
			out[3 + col] = r1
			out[6 + col] = -sPhi * r0 + cPhi * r2
		}
	}

	private fun isAllFiniteK(k: Array<FloatArray>, t: Int): Boolean {
		for (c in 0 until 9) {
			if (!k[c][t].isFinite()) return false
		}
		return true
	}

	private fun solveNaturalCubicSplineRuns(
		channels: Array<FloatArray>,
		outM: Array<FloatArray>,
		valid: BooleanArray,
		n: Int,
	) {
		val cp = FloatArray(n)
		val dp = FloatArray(n)
		var rStart = 0
		while (rStart < n) {
			if (!valid[rStart]) {
				rStart++
				continue
			}
			var rEnd = rStart + 1
			while (rEnd < n && valid[rEnd]) rEnd++
			val len = rEnd - rStart
			if (len >= 4) {
				for (c in channels.indices) {
					val y = channels[c]
					val m = outM[c]
					val intN = len - 2
					// Forward Thomas sweep for 1-4-1 tridiagonal with h = 1
					for (k in 0 until intN) {
						val idx = rStart + 1 + k
						val rhs = 6.0 * (y[idx + 1].toDouble() - 2.0 * y[idx].toDouble() + y[idx - 1].toDouble())
						if (k == 0) {
							cp[0] = 0.25f
							dp[0] = (rhs * 0.25).toFloat()
						} else {
							val invDen = 1.0 / (4.0 - cp[k - 1].toDouble())
							cp[k] = invDen.toFloat()
							dp[k] = ((rhs - dp[k - 1].toDouble()) * invDen).toFloat()
						}
					}
					m[rStart] = 0f
					m[rEnd - 1] = 0f
					m[rEnd - 2] = dp[intN - 1]
					for (k in intN - 2 downTo 0) {
						m[rStart + 1 + k] = dp[k] - cp[k] * m[rStart + 2 + k]
					}
				}
			}
			rStart = rEnd
		}
	}

	private fun evalNatSpline(y: FloatArray, m: FloatArray, i0: Int, i1: Int, f: Double): Double {
		val om = 1.0 - f
		val y0 = y[i0].toDouble()
		val y1 = y[i1].toDouble()
		val m0 = m[i0].toDouble()
		val m1 = m[i1].toDouble()
		return om * y0 + f * y1 + ((om * om * om - om) * m0 + (f * f * f - f) * m1) / 6.0
	}

	/**
	 * Shifts HEAD optical stream in-place on the 100 Hz grid by `tauS` (sample at `t + tauS`),
	 * leaving controllers untouched (`controllers_tau_shifted = false`).
	 * Marks out-of-bounds flags invalid (`FLAG_CHUNK_OK | FLAG_OBSERVED | FLAG_DERIV_OBS` cleared).
	 */
	private fun shiftHeadOpticalInPrecond(precond: CalibV34PrecondResult, tauS: Double) {
		val hd = precond.sensors[S_HEAD] ?: return
		val n = hd.nGrid
		if (n < 2) return
		val shiftF = tauS / DT_GRID
		val oldPx = hd.vx.copyOf()
		val oldPy = hd.vy.copyOf()
		val oldPz = hd.vz.copyOf()
		val oldQx = hd.qx.copyOf()
		val oldQy = hd.qy.copyOf()
		val oldQz = hd.qz.copyOf()
		val oldQw = hd.qw.copyOf()
		val oldFlags = hd.flags.copyOf()
		val clearMask = (FLAG_CHUNK_OK or FLAG_OBSERVED or FLAG_DERIV_OBS).inv()
		for (t in 0 until n) {
			val u = t + shiftF
			if (u < -1e-9 || u > (n - 1) + 1e-9) {
				hd.flags[t] = (oldFlags[t].toInt() and clearMask).toByte()
				hd.vx[t] = Float.NaN
				hd.vy[t] = Float.NaN
				hd.vz[t] = Float.NaN
				hd.qx[t] = Float.NaN
				hd.qy[t] = Float.NaN
				hd.qz[t] = Float.NaN
				hd.qw[t] = Float.NaN
				continue
			}
			val uc = u.coerceIn(0.0, (n - 1).toDouble())
			val i0 = floor(uc).toInt().coerceIn(0, n - 1)
			val i1 = min(n - 1, i0 + 1)
			val frac = uc - i0
			val near = uc.roundToInt().coerceIn(0, n - 1)
			val ok0 = hasFlag(oldFlags, i0, FLAG_CHUNK_OK) &&
				oldPx[i0].isFinite() &&
				oldPy[i0].isFinite() &&
				oldPz[i0].isFinite() &&
				oldQx[i0].isFinite() &&
				oldQy[i0].isFinite() &&
				oldQz[i0].isFinite() &&
				oldQw[i0].isFinite()
			val ok1 = hasFlag(oldFlags, i1, FLAG_CHUNK_OK) &&
				oldPx[i1].isFinite() &&
				oldPy[i1].isFinite() &&
				oldPz[i1].isFinite() &&
				oldQx[i1].isFinite() &&
				oldQy[i1].isFinite() &&
				oldQz[i1].isFinite() &&
				oldQw[i1].isFinite()
			if (!ok0 || !ok1) {
				hd.flags[t] = (oldFlags[near].toInt() and clearMask).toByte()
				hd.vx[t] = Float.NaN
				hd.vy[t] = Float.NaN
				hd.vz[t] = Float.NaN
				hd.qx[t] = Float.NaN
				hd.qy[t] = Float.NaN
				hd.qz[t] = Float.NaN
				hd.qw[t] = Float.NaN
				continue
			}
			hd.flags[t] = oldFlags[near]
			hd.vx[t] = (oldPx[i0] + frac * (oldPx[i1] - oldPx[i0])).toFloat()
			hd.vy[t] = (oldPy[i0] + frac * (oldPy[i1] - oldPy[i0])).toFloat()
			hd.vz[t] = (oldPz[i0] + frac * (oldPz[i1] - oldPz[i0])).toFloat()
			// Shortest-arc nlerp for unit quaternions
			var qx1 = oldQx[i1].toDouble()
			var qy1 = oldQy[i1].toDouble()
			var qz1 = oldQz[i1].toDouble()
			var qw1 = oldQw[i1].toDouble()
			val qx0 = oldQx[i0].toDouble()
			val qy0 = oldQy[i0].toDouble()
			val qz0 = oldQz[i0].toDouble()
			val qw0 = oldQw[i0].toDouble()
			val dot = qx0 * qx1 + qy0 * qy1 + qz0 * qz1 + qw0 * qw1
			if (dot < 0.0) {
				qx1 = -qx1
				qy1 = -qy1
				qz1 = -qz1
				qw1 = -qw1
			}
			val rx = qx0 + frac * (qx1 - qx0)
			val ry = qy0 + frac * (qy1 - qy0)
			val rz = qz0 + frac * (qz1 - qz0)
			val rw = qw0 + frac * (qw1 - qw0)
			val rn = sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
			if (rn > 1e-12) {
				val inv = 1.0 / rn
				hd.qx[t] = (rx * inv).toFloat()
				hd.qy[t] = (ry * inv).toFloat()
				hd.qz[t] = (rz * inv).toFloat()
				hd.qw[t] = (rw * inv).toFloat()
			} else {
				hd.qx[t] = oldQx[near]
				hd.qy[t] = oldQy[near]
				hd.qz[t] = oldQz[near]
				hd.qw[t] = oldQw[near]
			}
		}
	}

	private fun applyFloorSensitivityPostR11(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		r8Cur: CalibV34BodyResult,
		r10: CalibV34RejectResult?,
		segMask: CalibV34SegmentMask,
	): CalibV34BodyResult {
		val canProbeFloor = r8Cur.mode == "fts" && r8Cur.floorStatus == "FLOOR_OK" && !r8Cur.lyingOnlyClip
		val bodyHessian = if (canProbeFloor) {
			CalibV34BodySolver.computeFloorSensHessianP2b(
				precond = precond,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				coarse = coarse,
				bodyBand = bodyBand,
				config = config,
				segmentMask = segMask,
				r8 = r8Cur,
			)
		} else {
			null
		}
		val resolveFloor: ((CalibV34SegmentMask) -> Double)? = if (canProbeFloor) {
			{ probeMask ->
				CalibV34BodySolver.solveFloorProbeP2b(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand,
					config = config,
					segmentMask = probeMask,
					r8 = r8Cur,
				)
			}
		} else {
			null
		}
		val fs = CalibV34FloorSensitivityCheck.checkFloorMovements(
			precond = precond,
			r8Out = r8Cur,
			r10Out = r10,
			regimes = regimes,
			balance = balance,
			polarity = polarity,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			resolveFloorAtSegmentMask = resolveFloor,
			bodyHessian = bodyHessian,
		)
		r8Cur.floorSensitivity = fs
		if (!fs.floorHeightWarning && (!fs.checked || fs.floorStatus.isEmpty())) {
			return r8Cur
		}
		if (
			fs.floorStatus == r8Cur.floorStatus &&
			fs.floorHeightWarning == r8Cur.floorHeightWarning &&
			fs.suggestedFloorOffsetM == r8Cur.suggestedFloorOffsetM
		) {
			return r8Cur
		}
		val updated = CalibV34BodyResult(
			mode = r8Cur.mode,
			activeImus = r8Cur.activeImus,
			psiBody0Rad = r8Cur.psiBody0Rad,
			phiRad = r8Cur.phiRad,
			dyRad = r8Cur.dyRad,
			dxRad = r8Cur.dxRad,
			dzRad = r8Cur.dzRad,
			uRt = r8Cur.uRt,
			uB = r8Cur.uB,
			bonesM = r8Cur.bonesM,
			footShiftM = r8Cur.footShiftM,
			hAnkM = r8Cur.hAnkM,
			eyeHeightM = r8Cur.eyeHeightM,
			yFloorM = r8Cur.yFloorM,
			rawYFloorM = r8Cur.rawYFloorM,
			floorStatus = if (fs.floorStatus.isNotEmpty()) fs.floorStatus else r8Cur.floorStatus,
			hcYawObs = r8Cur.hcYawObs,
			hcYawInfo = r8Cur.hcYawInfo,
			driftMode = r8Cur.driftMode,
			knotT = r8Cur.knotT,
			driftCoeffs = r8Cur.driftCoeffs,
			driftActive = r8Cur.driftActive,
			driftMaxSpanDeg = r8Cur.driftMaxSpanDeg,
			driftGateHRatio = r8Cur.driftGateHRatio,
			driftGateDc = r8Cur.driftGateDc,
			driftGateEstSpanDeg = r8Cur.driftGateEstSpanDeg,
			rStand = r8Cur.rStand,
			p8Result = r8Cur.p8Result,
			channelResiduals = r8Cur.channelResiduals,
			nfev = r8Cur.nfev,
			wallS = r8Cur.wallS,
			endDriftRad = r8Cur.endDriftRad,
			w6t = r8Cur.w6t,
			footSlideOldCm = r8Cur.footSlideOldCm,
			footSlideNewCm = r8Cur.footSlideNewCm,
			chi2PerDof = r8Cur.chi2PerDof,
			r8HeadTauMode = r8Cur.r8HeadTauMode,
			r8HcTauS = r8Cur.r8HcTauS,
			r8R1TauS = r8Cur.r8R1TauS,
			kneeResult = r8Cur.kneeResult,
			lowerBodyLocks = r8Cur.lowerBodyLocks,
			deep25pSoleYCm = r8Cur.deep25pSoleYCm,
			floorSensitivity = fs,
			suggestedFloorOffsetM = fs.suggestedFloorOffsetM,
			floorHeightWarning = fs.floorHeightWarning,
			lyingOnlyClip = r8Cur.lyingOnlyClip,
			imuYBiasMps2 = r8Cur.imuYBiasMps2,
			rStandI0 = r8Cur.rStandI0,
			rStandAnchorSource = r8Cur.rStandAnchorSource,
			rStandChestYawIdx = r8Cur.rStandChestYawIdx,
		)
		CalibV34BodySolver.aliasSolvedSnapshot(r8Cur, updated)
		return updated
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

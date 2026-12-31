package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.GRID_HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.AccelPolarityFault
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.EYE_TO_FULL_RATIO
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveResult
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveWithStrapFitOutcome
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorInput
import io.github.axisangles.ktmath.Quaternion
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Production bridge translating live [CaptureInput] + [SolveConfig] into the
 * `-Xmx128M`-safe v3.4 calibration pipeline ([CalibV34Pipeline]) and projecting
 * results back into [SolveResult] + 5-way [StrapPriorFitReport].
 */
internal object CalibV34Bridge {

	// Exact OTPE edge index (0..8) <-> v3.4 edge key translation.
	// Torso edges (0, 1, 8) reverse (parent, child) between OTPE and v3.4.
	private val V34_KEY_BY_OTPE_EDGE: Array<String> = arrayOf(
		"WAIST_HIP",
		"CHEST_WAIST",
		"HIP_L_TH",
		"HIP_R_TH",
		"L_TH_L_SH",
		"R_TH_R_SH",
		"CHEST_L_UA",
		"CHEST_R_UA",
		"CHEST_HIP",
	)

	private val OTPE_SWAP_PC: BooleanArray = booleanArrayOf(
		true,
		true,
		false,
		false,
		false,
		false,
		false,
		false,
		true,
	)

	private val RAO_PERM_SWAP: IntArray = intArrayOf(3, 4, 5, 0, 1, 2)

	private val RAO_LAMBDA_PRIOR_DIAG: DoubleArray = doubleArrayOf(
		1.0 / (0.07 * 0.07),
		1.0 / (0.20 * 0.20),
		1.0 / (0.09 * 0.09),
		1.0 / (0.07 * 0.07),
		1.0 / (0.20 * 0.20),
		1.0 / (0.09 * 0.09),
	)

	private class PriorPolarityInput(
		val o24Idx: IntArray?,
		val quarMask: Int,
	)

	private class V34ConfigBundle(
		val v34Config: CalibV34Config,
		val useCalibratedFixedRatios: Boolean,
		val passedPriorMask: Int,
	)

	private class PolarityExport(
		val o24Idx: IntArray,
		val quarantinedMask: Int,
		val faultMask: Int,
		val evaluatedMask: Int,
		val faults: List<AccelPolarityFault>,
	)

	private class SlotMappingExport(
		val connected: BooleanArray,
		val rawSlotForCanonical: IntArray,
		val predictedSlots: IntArray,
	)

	private class MountExport(
		val qRawStandEff: Array<Quaternion>,
		val rSensorToBone: Array<DoubleArray>,
		val alphaRad: DoubleArray,
		val phiWorldRad: DoubleArray,
		val stanceDyRad: DoubleArray,
		val slouchXZRad: DoubleArray,
		val endDriftRad: DoubleArray,
		val mountSigmaDeg: DoubleArray,
		val mountGamma: DoubleArray,
		val mountConfident: BooleanArray,
	)

	private class BonesArmsExport(
		val bonesM: DoubleArray,
		val boneSigmaM: DoubleArray,
		val boneGamma: DoubleArray,
		val eyeHeightM: Double,
		val eyeHeightSigmaM: Double,
		val eyeHeightGamma: Double,
		val armsSolved: Boolean,
		val armFrames: Int,
		val armRmsCm: Double,
		val armSummary: String,
		val armCalMask: Int,
		val armGripRayAndDist: DoubleArray?,
	)

	private class StrapConversionExport(
		val eqs: Array<RaoEdgeNormalEq?>,
		val strapGamma: DoubleArray,
		val minCompGamma: DoubleArray,
		val strapWarmStart: LinkedHashMap<String, DoubleArray>,
		val lockedLowerBodyMask: Int,
	)

	private class RaoStatsOut(
		val dEff: Double,
		val fitOk: Boolean,
		val gPlusLam: DoubleArray,
		val lMap: DoubleArray,
	)

	private class StrapFitWork(
		val bonesOut: DoubleArray,
		val uAnatAll: Array<DoubleArray>,
		val strapWarmStart: Map<String, DoubleArray>?,
		val lockedLowerBodyMask: Int,
		val priorRoles: IntArray,
		val quarantinedMask: Int,
		val mountConfident: BooleanArray,
		val priorArr: Array<DoubleArray>?,
		val effPriorMask: Int,
		val usingLearnedU: Boolean,
		val hasUNomPriors: Boolean,
		val useTransport: Boolean,
		val dmSlot9: DoubleArray,
		val dmDeg: DoubleArray,
		val sgOut: DoubleArray,
		val mcgOut: DoubleArray,
		val statusCode: IntArray,
		val dEffArr: DoubleArray,
		val relRmsPriorArr: DoubleArray,
		val relRmsMapArr: DoubleArray,
		val duMaxArr: DoubleArray,
		val t2ScoreArr: DoubleArray,
		val t2CritArr: DoubleArray,
		val uResolved: LinkedHashMap<String, DoubleArray>,
	)

	fun solveWithV34(
		input: CaptureInput,
		config: SolveConfig,
		computeFitReport: Boolean = true,
		priorUInBnew: Array<DoubleArray>? = null,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
	): SolveWithStrapFitOutcome {
		checkCalculation()
		if (input.nFrames < 20 || input.tSec.size < 20) {
			return fallbackOutcome(config, input.kSlots, "Capture too short or no connected body trackers")
		}
		val source = CalibV34CaptureInputSource(input)
		if (source.durationS < 0.35 || !hasUsableHeadAndBody(input, source)) {
			return fallbackOutcome(config, input.kSlots, "Capture too short or no connected body trackers")
		}

		val cfgBundle = buildV34Config(input, config, source, priorValidMask, priorRRightOldQ4)
		val outcome = CalibV34Pipeline.runWithOutcome(source, cfgBundle.v34Config)
		checkCalculation()
		val pipeRes = outcome.result
		val r12 = pipeRes?.r12
		if (outcome.aborted || pipeRes == null || r12 == null || outcome.connectedMask9 == 0) {
			return buildAbortedOutcome(input, config, source, outcome)
		}

		return assembleSuccessOutcome(
			input = input,
			config = config,
			source = source,
			outcome = outcome,
			pipeRes = pipeRes,
			r12 = r12,
			cfgBundle = cfgBundle,
			computeFitReport = computeFitReport,
			priorUInBnew = priorUInBnew,
			priorValidMask = priorValidMask,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
		)
	}

	private fun fallbackOutcome(config: SolveConfig, kSlots: Int, msg: String): SolveWithStrapFitOutcome = SolveWithStrapFitOutcome(
		result = UnifiedCalibrationSolver.buildFallbackResult(config, kSlots, msg),
		fitReport = UnifiedCalibrationSolver.buildEmptyStrapFitReport(),
		hasSpliceBreaks = false,
	)

	private fun hasUsableHeadAndBody(input: CaptureInput, source: CalibV34CaptureInputSource): Boolean {
		var hasMapped = false
		for (c in 0 until NUM_IMU) {
			if (source.seedRawIdxForCanon[c] >= 0) {
				hasMapped = true
				break
			}
		}
		if (!hasMapped) return false

		val nT = min(input.nFrames, input.tSec.size)
		val hp = input.hmdPos
		val hr = input.hmdRot
		var hasHead = false
		for (r in 0 until nT) {
			if (!input.tSec[r].isFinite()) continue
			val pb = r * 3
			val rb = r * 4
			if (pb + 2 >= hp.size || rb + 3 >= hr.size) break
			if (hp[pb].isFinite() && hp[pb + 1].isFinite() && hp[pb + 2].isFinite()) {
				val qx = hr[rb].toDouble()
				val qy = hr[rb + 1].toDouble()
				val qz = hr[rb + 2].toDouble()
				val qw = hr[rb + 3].toDouble()
				if (qx.isFinite() &&
					qy.isFinite() &&
					qz.isFinite() &&
					qw.isFinite() &&
					qx * qx + qy * qy + qz * qz + qw * qw > 1e-12
				) {
					hasHead = true
					break
				}
			}
		}
		if (!hasHead) return false

		val cm = input.connMask
		val fm = input.freshMask
		val qRaw = input.qRaw
		val kSlots = input.kSlots
		var anyImuValid = false
		var everPresentCoreBits = 0
		val coreRawSlots = IntArray(7)
		var nCoreRaw = 0
		for (c in 0 until NUM_IMU) {
			val bi = source.seedRawIdxForCanon[c]
			if (bi < 0 || bi >= kSlots || bi >= 31) continue
			val bit = 1 shl bi
			var slotValid = false
			for (r in 0 until nT) {
				if (!input.tSec[r].isFinite()) continue
				val cBits = if (cm != null && r < cm.size) cm[r] else -1
				val fBits = if (fm != null && r < fm.size) fm[r] else -1
				if (((cBits and fBits) and bit) == 0) continue
				val qb = (r * kSlots + bi) * 4
				if (qb + 3 >= qRaw.size) continue
				val qx = qRaw[qb].toDouble()
				val qy = qRaw[qb + 1].toDouble()
				val qz = qRaw[qb + 2].toDouble()
				val qw = qRaw[qb + 3].toDouble()
				if (qx.isFinite() &&
					qy.isFinite() &&
					qz.isFinite() &&
					qw.isFinite() &&
					qx * qx + qy * qy + qz * qz + qw * qw > 1e-12
				) {
					slotValid = true
					break
				}
			}
			if (slotValid) {
				anyImuValid = true
				if (c in SLOT_HIP..SLOT_R_SH) {
					everPresentCoreBits = everPresentCoreBits or bit
					coreRawSlots[nCoreRaw++] = bi
				}
			}
		}
		if (!anyImuValid) return false
		if (everPresentCoreBits == 0) return true

		// Input-boundary guard: a shared standing anchor requires at least one frame where HMD
		// and every connected core body tracker are simultaneously connected, fresh, and valid.
		for (r in 0 until nT) {
			if (!input.tSec[r].isFinite()) continue
			val pb = r * 3
			val rb = r * 4
			if (pb + 2 >= hp.size || rb + 3 >= hr.size) break
			if (!hp[pb].isFinite() || !hp[pb + 1].isFinite() || !hp[pb + 2].isFinite()) continue
			val hqx = hr[rb].toDouble()
			val hqy = hr[rb + 1].toDouble()
			val hqz = hr[rb + 2].toDouble()
			val hqw = hr[rb + 3].toDouble()
			if (!hqx.isFinite() ||
				!hqy.isFinite() ||
				!hqz.isFinite() ||
				!hqw.isFinite() ||
				hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw <= 1e-12
			) {
				continue
			}
			val cBits = if (cm != null && r < cm.size) cm[r] else -1
			val fBits = if (fm != null && r < fm.size) fm[r] else -1
			if (((cBits and fBits) and everPresentCoreBits) != everPresentCoreBits) continue
			var allQuatOk = true
			for (i in 0 until nCoreRaw) {
				val qb = (r * kSlots + coreRawSlots[i]) * 4
				if (qb + 3 >= qRaw.size) {
					allQuatOk = false
					break
				}
				val qx = qRaw[qb].toDouble()
				val qy = qRaw[qb + 1].toDouble()
				val qz = qRaw[qb + 2].toDouble()
				val qw = qRaw[qb + 3].toDouble()
				if (!qx.isFinite() ||
					!qy.isFinite() ||
					!qz.isFinite() ||
					!qw.isFinite() ||
					qx * qx + qy * qy + qz * qz + qw * qw <= 1e-12
				) {
					allQuatOk = false
					break
				}
			}
			if (allQuatOk) return true
		}
		return false
	}

	private fun buildPriorPolarity(input: CaptureInput, source: CalibV34CaptureInputSource): PriorPolarityInput {
		val rawO24 = input.priorPolarityO24Idx
		val rawQuar = input.priorPolarityQuarantined
		if (rawO24 == null && rawQuar == null) return PriorPolarityInput(null, 0)

		val o24Canon = IntArray(NUM_IMU)
		var anyOp = false
		var quarMask = 0
		for (canon in 0 until NUM_IMU) {
			val bi = source.seedRawIdxForCanon[canon]
			if (bi < 0) continue
			val isImu = input.isImu?.getOrNull(bi) ?: true
			val hasAcc = isImu && (input.hasAcceleration?.getOrNull(bi) ?: true)
			if (!hasAcc) continue
			val qFlag = rawQuar != null && bi < rawQuar.size && rawQuar[bi]
			if (qFlag) {
				quarMask = quarMask or (1 shl canon)
			} else if (rawO24 != null && bi < rawO24.size) {
				val op = rawO24[bi]
				if (op in 1 until IkMath.O24_COUNT) {
					o24Canon[canon] = op
					anyOp = true
				}
			}
		}
		return PriorPolarityInput(if (anyOp) o24Canon else null, quarMask)
	}

	private fun buildPriorStrapsMap(
		config: SolveConfig,
		priorValidMask: Int,
		priorRRightOldQ4: DoubleArray?,
		priorPolQuarMask: Int,
	): Pair<Map<String, DoubleArray>?, Int> {
		val uNom = config.uNomPriors
		if (!config.usingLearnedU || uNom == null || config.blindUnassignedMode) {
			return Pair(null, 0)
		}
		val useMaskFilter = priorValidMask != 0 || priorRRightOldQ4 != null
		val map = LinkedHashMap<String, DoubleArray>()
		var passedMask = 0
		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			val eIdx = ed.index
			if (eIdx >= uNom.size) continue
			if (useMaskFilter && (priorValidMask and (1 shl eIdx)) == 0) continue
			if ((priorPolQuarMask and ((1 shl ed.parent) or (1 shl ed.child))) != 0) continue
			val row = uNom[eIdx]
			if (!isAllFinite6(row) || dot6(row, row) <= 1e-8) continue
			val v34Row = DoubleArray(6)
			if (OTPE_SWAP_PC[eIdx]) {
				v34Row[0] = row[3]
				v34Row[1] = row[4]
				v34Row[2] = row[5]
				v34Row[3] = row[0]
				v34Row[4] = row[1]
				v34Row[5] = row[2]
			} else {
				System.arraycopy(row, 0, v34Row, 0, 6)
			}
			map[V34_KEY_BY_OTPE_EDGE[eIdx]] = v34Row
			passedMask = passedMask or (1 shl eIdx)
		}
		return Pair(if (map.isNotEmpty()) map else null, passedMask)
	}

	private fun buildV34Config(
		input: CaptureInput,
		config: SolveConfig,
		source: CalibV34CaptureInputSource,
		priorValidMask: Int,
		priorRRightOldQ4: DoubleArray?,
	): V34ConfigBundle {
		val effectivePriorStatus = if (config.fixedBoneLengths &&
			config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT &&
			config.initialBoneLengthsM.size >= NUM_BONES
		) {
			PhysicsProportionsCalibrator.classify(config.initialBoneLengthsM).status
		} else {
			config.priorStatus
		}
		val useCalibratedFixedRatios = config.fixedBoneLengths &&
			effectivePriorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED &&
			config.initialBoneLengthsM.size >= NUM_BONES
		val calibratedBonesM = if (useCalibratedFixedRatios) {
			config.initialBoneLengthsM.copyOf(NUM_BONES)
		} else {
			null
		}
		val scaleSource = if (useCalibratedFixedRatios) "calibrated" else "none"
		val priorPol = buildPriorPolarity(input, source)
		val priorStrapsPair = buildPriorStrapsMap(config, priorValidMask, priorRRightOldQ4, priorPol.quarMask)

		val v34Config = CalibV34Config(
			calibratedBonesM = calibratedBonesM,
			priorStrapsM = priorStrapsPair.first,
			scaleSource = scaleSource,
			runAutoid = config.enableRoleVerification || config.blindUnassignedMode,
			runR10 = true,
			runR11 = true,
			runR12 = true,
			useOpenVrPoseLeadTau = false,
			standAnchorOverride = config.standAnchor,
			yFloorHintM = config.yFloorHintM,
			blindUnassignedMode = config.blindUnassignedMode,
			polarityMode = config.polarityMode,
			priorPolarityO24Idx = priorPol.o24Idx,
			priorPolarityQuarantinedMask = priorPol.quarMask,
			handOffsetY = config.handOffsetY,
			handOffsetZ = config.handOffsetZ,
			headOpticalLeadMode = "head_r8",
			useShoulderInertia = true,
			c1bExcludeCtrlGlides = true,
			c1cCalmHangRStandUa = true,
			c1cSharedYaw = true,
			enableLowerBodySolver = true,
			enableVerticalAccelBias = true,
			enableFloorSensitivity = true,
		)
		return V34ConfigBundle(v34Config, useCalibratedFixedRatios, priorStrapsPair.second)
	}

	private fun buildAbortedOutcome(
		input: CaptureInput,
		config: SolveConfig,
		source: CalibV34CaptureInputSource,
		outcome: CalibV34PipelineOutcome,
	): SolveWithStrapFitOutcome {
		val reason = outcome.abortReason ?: if (outcome.connectedMask9 == 0) {
			"Capture too short or no connected body trackers"
		} else {
			"Calibration aborted"
		}
		val base = UnifiedCalibrationSolver.buildFallbackResult(config, input.kSlots, reason)
		val pol = outcome.polarity
		val polOut = if (pol != null) {
			extractPolarityExport(pol, outcome.connectedMask9)
		} else {
			null
		}
		val idPerm = IntArray(NUM_IMU) { it }
		val slots = resolveSlotMappingsAndFeet(input, source, idPerm, outcome.connectedMask9)
		val abortedResult = if (polOut != null) {
			base.copy(
				connected = slots.connected,
				predictedSlots = slots.predictedSlots,
				rawSlotForCanonical = slots.rawSlotForCanonical,
				accelPolarityO24Idx = polOut.o24Idx,
				accelPolarityQuarantinedMask = polOut.quarantinedMask,
				accelPolarityFaults = polOut.faults,
				accelPolarityFaultMask = polOut.faultMask,
				accelPolarityEvaluatedMask = polOut.evaluatedMask,
				torsoYawTravelDeg = outcome.torsoYawTravelDeg,
			)
		} else {
			base.copy(
				connected = slots.connected,
				predictedSlots = slots.predictedSlots,
				rawSlotForCanonical = slots.rawSlotForCanonical,
				torsoYawTravelDeg = outcome.torsoYawTravelDeg,
			)
		}
		return SolveWithStrapFitOutcome(
			result = abortedResult,
			fitReport = UnifiedCalibrationSolver.buildEmptyStrapFitReport(),
			hasSpliceBreaks = outcome.hasSpliceBreaks,
			torsoYawTravelDeg = outcome.torsoYawTravelDeg,
		)
	}

	private fun extractPolarityExport(
		pol: CalibV34PolarityResult,
		connectedMask9: Int,
	): PolarityExport {
		val o24Idx = IntArray(MAX_BODY_SLOTS)
		var quarantinedMask = 0
		var faultMask = 0
		var evaluatedMask = 0
		val faults = ArrayList<AccelPolarityFault>()

		for (s in 0 until NUM_IMU) {
			if ((connectedMask9 and (1 shl s)) == 0 && !pol.evaluated[s] && !pol.quarantined[s] && pol.opIdx[s] == 0) {
				continue
			}
			val bit = 1 shl s
			val isQuar = pol.quarantined[s]
			val rawOp = pol.opIdx[s]
			val det = pol.opDet[s]
			val cleanOp = if (!isQuar && rawOp in 0 until IkMath.O24_COUNT) rawOp else IkMath.O24_IDX_IDENTITY
			o24Idx[s] = cleanOp
			if (isQuar) {
				quarantinedMask = quarantinedMask or bit
				faultMask = faultMask or bit
			} else if (cleanOp != IkMath.O24_IDX_IDENTITY) {
				faultMask = faultMask or bit
			}
			if (pol.evaluated[s]) {
				evaluatedMask = evaluatedMask or bit
				if (isQuar || rawOp != IkMath.O24_IDX_IDENTITY) {
					val baseIdx = if (det == -1) rawOp - IkMath.O24_COUNT else rawOp
					val baseLabel = if (baseIdx in IkMath.OCTAHEDRAL_O24_LABELS.indices) {
						IkMath.OCTAHEDRAL_O24_LABELS[baseIdx]
					} else {
						"IMPROPER_REFLECTION"
					}
					val label = if (det == -1) "-$baseLabel" else baseLabel
					val faultOp = if (det == -1) {
						IkMath.O24_IDX_IDENTITY
					} else if (rawOp in 0 until IkMath.O24_COUNT) {
						rawOp
					} else {
						IkMath.O24_IDX_IDENTITY
					}
					faults.add(
						AccelPolarityFault(
							slot = s,
							o24Index = faultOp,
							label = label,
							votes = pol.votes[s],
							r2 = pol.r2Best[s],
							vertCorr = pol.vertCorr[s],
						),
					)
				}
			}
		}
		return PolarityExport(o24Idx, quarantinedMask, faultMask, evaluatedMask, faults)
	}

	private fun resolveSlotMappingsAndFeet(
		input: CaptureInput,
		source: CalibV34CaptureInputSource,
		perm: IntArray,
		connectedMask9: Int,
	): SlotMappingExport {
		val connected = BooleanArray(MAX_BODY_SLOTS)
		val rawSlotForCanonical = IntArray(MAX_BODY_SLOTS) { -1 }
		val predictedSlots = IntArray(input.kSlots) { -1 }

		for (canon in 0 until NUM_IMU) {
			if ((connectedMask9 and (1 shl canon)) == 0) continue
			connected[canon] = true
			val preCanon = if (canon < perm.size && perm[canon] in 0 until NUM_IMU) perm[canon] else canon
			val origRaw = source.seedRawIdxForCanon[preCanon]
			if (origRaw in 0 until input.kSlots) {
				rawSlotForCanonical[canon] = origRaw
				predictedSlots[origRaw] = canon
			}
		}

		// Preserve foot slots (9..10) connected mask & slot mapping matching legacy behavior
		val slotMap = input.slotMapping
		val kIn = if (slotMap != null) min(input.kSlots, slotMap.size) else min(input.kSlots, MAX_BODY_SLOTS)
		for (bi in 0 until kIn) {
			val canSlot = if (slotMap != null) slotMap[bi] else bi
			if (canSlot != SLOT_L_FOOT && canSlot != SLOT_R_FOOT) continue
			if (connected[canSlot]) continue
			if (hasConnectedSlotFrame(input, bi)) {
				connected[canSlot] = true
				rawSlotForCanonical[canSlot] = bi
				predictedSlots[bi] = canSlot
			}
		}

		return SlotMappingExport(connected, rawSlotForCanonical, predictedSlots)
	}

	private fun hasConnectedSlotFrame(input: CaptureInput, bi: Int): Boolean {
		if (bi !in 0 until input.kSlots || bi >= 31) return false
		val nT = min(input.nFrames, input.tSec.size)
		val cm = input.connMask
		val fm = input.freshMask
		val qRaw = input.qRaw
		val kSlots = input.kSlots
		val bit = 1 shl bi
		for (r in 0 until nT) {
			if (!input.tSec[r].isFinite()) continue
			val cBits = if (cm != null && r < cm.size) cm[r] else -1
			val fBits = if (fm != null && r < fm.size) fm[r] else -1
			if (((cBits and fBits) and bit) == 0) continue
			val qb = (r * kSlots + bi) * 4
			if (qb + 3 >= qRaw.size) continue
			val qx = qRaw[qb].toDouble()
			val qy = qRaw[qb + 1].toDouble()
			val qz = qRaw[qb + 2].toDouble()
			val qw = qRaw[qb + 3].toDouble()
			if (qx.isFinite() &&
				qy.isFinite() &&
				qz.isFinite() &&
				qw.isFinite() &&
				qx * qx + qy * qy + qz * qz + qw * qw > 1e-12
			) {
				return true
			}
		}
		return false
	}

	private fun buildSwapCandidates(
		perm: IntArray,
		connectedMask9: Int,
		autoidSwapped: Boolean,
		margin: Double,
	): List<SwapCandidate> {
		if (!autoidSwapped) return emptyList()
		val swaps = ArrayList<SwapCandidate>()
		val visited = BooleanArray(NUM_IMU)
		for (start in 0 until NUM_IMU) {
			if (visited[start] || (connectedMask9 and (1 shl start)) == 0) continue
			val next0 = if (start < perm.size) perm[start] else start
			if (next0 == start || next0 !in 0 until NUM_IMU) continue
			val cycle = ArrayList<Int>()
			var cur = start
			while (!visited[cur] && cur in 0 until NUM_IMU) {
				visited[cur] = true
				cycle.add(cur)
				val nxt = if (cur < perm.size) perm[cur] else cur
				if (nxt !in 0 until NUM_IMU) break
				cur = nxt
			}
			if (cycle.size >= 2) {
				for (i in 0 until cycle.size - 1) {
					val a = cycle[i]
					val b = cycle[i + 1]
					swaps.add(
						SwapCandidate(
							a,
							b,
							UnifiedCalibrationSolver.SLOT_NAMES[a] + "<->" + UnifiedCalibrationSolver.SLOT_NAMES[b],
							margin,
							"Measured joint motion",
						),
					)
				}
			}
		}
		return swaps
	}

	private fun buildMountExport(
		input: CaptureInput,
		standAnchor: StandAnchorInput?,
		connected: BooleanArray,
		rawSlotForCanonical: IntArray,
		pol: PolarityExport,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		r11: CalibV34FlipResult?,
		regimes: CalibV34RegimesResult,
		r12: CalibV34ObsResult,
	): MountExport {
		val qRawStandEff = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY }
		val rSensorToBone = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
		val alphaRad = DoubleArray(MAX_BODY_SLOTS)
		val phiWorldRad = DoubleArray(MAX_BODY_SLOTS)
		val stanceDyRad = DoubleArray(MAX_BODY_SLOTS)
		val slouchXZRad = DoubleArray(MAX_BODY_SLOTS * 2)
		val endDriftRad = DoubleArray(MAX_BODY_SLOTS)
		val mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 }
		val mountGamma = DoubleArray(MAX_BODY_SLOTS)
		val mountConfident = BooleanArray(MAX_BODY_SLOTS)

		val z2Ambig = BooleanArray(NUM_IMU)
		if (r11 != null) {
			for (s in r11.z2AmbiguousSlots) {
				if (s in 0 until NUM_IMU) z2Ambig[s] = true
			}
		}
		val isActiveInR8 = BooleanArray(NUM_IMU)
		for (s in r8.activeImus) {
			if (s in 0 until NUM_IMU) isActiveInR8[s] = true
		}
		var legsObs = 0
		for (k in SLOT_L_TH..SLOT_R_SH) {
			if (connected[k] && r12.localObs[k]) legsObs++
		}
		val globalObserved = r12.globalHeadingStatus == "OBSERVED"

		val rStandEff9 = DoubleArray(9)
		val psiExport = r12.psiBody0ExportRad

		for (k in 0 until NUM_IMU) {
			if (!connected[k]) continue
			val rStandK: DoubleArray
			val dyK: Double
			val dxK: Double
			val dzK: Double
			val driftK: Double
			if (k < SLOT_L_UA) {
				rStandK = r8.rStand[k]
				dyK = r8.dyRad[k]
				dxK = r8.dxRad[k]
				dzK = r8.dzRad[k]
				driftK = r8.endDriftRad[k]
			} else {
				val arm = r9.bySide(k - SLOT_L_UA)
				val armRs = arm.rStandUa
				rStandK = if (
					arm.solved &&
					(pol.quarantinedMask and (1 shl k)) == 0 &&
					armRs != null &&
					armRs.size >= 9 &&
					isValidRotMat3(armRs)
				) {
					armRs
				} else {
					regimes.rStand[k]
				}
				dyK = if (arm.solved) arm.dyRad else 0.0
				dxK = if (arm.solved) arm.dxRad else 0.0
				dzK = if (arm.solved) arm.dzRad else 0.0
				driftK = if (arm.solved) arm.endDriftRad else 0.0
			}
			val phiK = r12.phiExportRad[k]
			phiWorldRad[k] = phiK
			stanceDyRad[k] = dyK
			slouchXZRad[k * 2 + 0] = dxK
			slouchXZRad[k * 2 + 1] = dzK
			endDriftRad[k] = if (driftK.isFinite()) driftK else 0.0

			alphaRad[k] = UnifiedCalibrationSolver.computeStandCanonicalMount(
				rStandK,
				psiExport,
				phiK,
				dyK,
				dxK,
				dzK,
				rSensorToBone[k],
				rStandEff9,
			)
			qRawStandEff[k] = IkMath.mat3ToQuat(rStandEff9, 0)

			val locSig = if (k < r12.localSigmaDeg.size) r12.localSigmaDeg[k] else Double.NaN
			val locGam = if (k < r12.localGamma.size) r12.localGamma[k] else Double.NaN
			// Bridge torso acceptance policy: r12.localObs stays strict data-only (v3.4 parity),
			// while live 9T/6T torso mounting accepts MAP-supported torso slots when legs are
			// observed and the slot is active, excited, clean, and unambiguous (allowing real
			// in-place squat/ski Auto-Mounts under PROVISIONAL_HOLD while keeping dead-still
			// captures with legsObs == 0 at 0 mounted).
			val torsoBridgeConf = k in SLOT_HIP..SLOT_CHEST &&
				legsObs >= 2 &&
				!z2Ambig[k] &&
				(pol.quarantinedMask and (1 shl k)) == 0 &&
				isActiveInR8[k] &&
				k < regimes.peakTiltDeg.size &&
				regimes.peakTiltDeg[k].isFinite() &&
				regimes.peakTiltDeg[k] >= 12.0
			mountConfident[k] = r12.localObs[k] || torsoBridgeConf
			mountSigmaDeg[k] = if (locSig.isFinite()) locSig else 180.0
			mountGamma[k] = if (locGam.isFinite()) locGam.coerceIn(0.0, 1.0) else 0.0
		}

		populateFootMounts(
			input = input,
			standAnchor = standAnchor,
			connected = connected,
			rawSlotForCanonical = rawSlotForCanonical,
			pol = pol,
			standAnchorIdx = regimes.standAnchorIdx,
			psiExport = psiExport,
			rSensorToBone = rSensorToBone,
			qRawStandEff = qRawStandEff,
			alphaRad = alphaRad,
			phiWorldRad = phiWorldRad,
			stanceDyRad = stanceDyRad,
			mountSigmaDeg = mountSigmaDeg,
			mountGamma = mountGamma,
			mountConfident = mountConfident,
			rStandEff9 = rStandEff9,
		)

		return MountExport(
			qRawStandEff = qRawStandEff,
			rSensorToBone = rSensorToBone,
			alphaRad = alphaRad,
			phiWorldRad = phiWorldRad,
			stanceDyRad = stanceDyRad,
			slouchXZRad = slouchXZRad,
			endDriftRad = endDriftRad,
			mountSigmaDeg = mountSigmaDeg,
			mountGamma = mountGamma,
			mountConfident = mountConfident,
		)
	}

	private fun populateFootMounts(
		input: CaptureInput,
		standAnchor: StandAnchorInput?,
		connected: BooleanArray,
		rawSlotForCanonical: IntArray,
		pol: PolarityExport,
		standAnchorIdx: Int,
		psiExport: Double,
		rSensorToBone: Array<DoubleArray>,
		qRawStandEff: Array<Quaternion>,
		alphaRad: DoubleArray,
		phiWorldRad: DoubleArray,
		stanceDyRad: DoubleArray,
		mountSigmaDeg: DoubleArray,
		mountGamma: DoubleArray,
		mountConfident: BooleanArray,
		rStandEff9: DoubleArray,
	) {
		val rStandFoot = DoubleArray(9)
		for (k in SLOT_L_FOOT..SLOT_R_FOOT) {
			val shinK = if (k == SLOT_L_FOOT) SLOT_L_SH else SLOT_R_SH
			val biFoot = rawSlotForCanonical[k]
			if (!connected[k] || !mountConfident[shinK] || biFoot < 0) continue
			if (!extractFootStandMat(input, standAnchor, k, biFoot, standAnchorIdx, rStandFoot)) continue

			val shinAccClean = (pol.quarantinedMask and (1 shl shinK)) == 0 &&
				pol.o24Idx[shinK] == IkMath.O24_IDX_IDENTITY
			val phiFoot = solveFootWorldPhiRad(
				input = input,
				biFoot = biFoot,
				biShin = rawSlotForCanonical[shinK],
				phiShin = phiWorldRad[shinK],
				shinAccClean = shinAccClean,
			)
			val dyFoot = stanceDyRad[shinK]
			phiWorldRad[k] = phiFoot
			stanceDyRad[k] = dyFoot
			alphaRad[k] = UnifiedCalibrationSolver.computeStandCanonicalMount(
				rStandFoot,
				psiExport,
				phiFoot,
				dyFoot,
				0.0,
				0.0,
				rSensorToBone[k],
				rStandEff9,
			)
			qRawStandEff[k] = IkMath.mat3ToQuat(rStandEff9, 0)
			mountConfident[k] = true
			mountSigmaDeg[k] = mountSigmaDeg[shinK]
			mountGamma[k] = mountGamma[shinK]
		}
	}

	private fun extractFootStandMat(
		input: CaptureInput,
		standAnchor: StandAnchorInput?,
		canonSlot: Int,
		biFoot: Int,
		standAnchorIdx: Int,
		outMat9: DoubleArray,
	): Boolean {
		if (standAnchor != null && canonSlot in standAnchor.qRawStand.indices) {
			val qAnc = standAnchor.qRawStand[canonSlot]
			if (IkMath.isFiniteNonZeroQuat(qAnc)) {
				IkMath.quatToMat3(qAnc, outMat9, 0)
				if (isValidRotMat3(outMat9)) return true
			}
		}
		if (biFoot !in 0 until input.kSlots || biFoot >= 31) return false
		val nT = min(input.nFrames, input.tSec.size)
		if (nT <= 0) return false
		var t0 = Double.NaN
		for (r in 0 until nT) {
			val t = input.tSec[r]
			if (t.isFinite()) {
				t0 = t
				break
			}
		}
		if (!t0.isFinite()) return false

		val tStandAbs = t0 + max(0, standAnchorIdx) / GRID_HZ
		val cm = input.connMask
		val fm = input.freshMask
		val qRaw = input.qRaw
		val kSlots = input.kSlots
		val bit = 1 shl biFoot
		var bestDt = 1.0 + 1e-9
		var bestQx = 0.0
		var bestQy = 0.0
		var bestQz = 0.0
		var bestQw = 0.0
		var found = false
		for (r in 0 until nT) {
			val t = input.tSec[r]
			if (!t.isFinite()) continue
			val dt = abs(t - tStandAbs)
			if (dt >= bestDt) continue
			val cBits = if (cm != null && r < cm.size) cm[r] else -1
			val fBits = if (fm != null && r < fm.size) fm[r] else -1
			if (((cBits and fBits) and bit) == 0) continue
			val qb = (r * kSlots + biFoot) * 4
			if (qb + 3 >= qRaw.size) continue
			val qx = qRaw[qb].toDouble()
			val qy = qRaw[qb + 1].toDouble()
			val qz = qRaw[qb + 2].toDouble()
			val qw = qRaw[qb + 3].toDouble()
			val n2 = qx * qx + qy * qy + qz * qz + qw * qw
			if (!n2.isFinite() || n2 <= 1e-12) continue
			bestDt = dt
			bestQx = qx
			bestQy = qy
			bestQz = qz
			bestQw = qw
			found = true
		}
		if (!found) return false
		IkMath.quatToMat3(bestQx, bestQy, bestQz, bestQw, outMat9, 0)
		return isValidRotMat3(outMat9)
	}

	private fun isValidRotMat3(m: DoubleArray): Boolean {
		if (m.size < 9) return false
		for (i in 0 until 9) {
			if (!m[i].isFinite()) return false
		}
		val det = m[0] *
			(m[4] * m[8] - m[5] * m[7]) -
			m[1] *
			(m[3] * m[8] - m[5] * m[6]) +
			m[2] *
			(m[3] * m[7] - m[4] * m[6])
		return det.isFinite() && det > 0.5
	}

	private fun solveFootWorldPhiRad(
		input: CaptureInput,
		biFoot: Int,
		biShin: Int,
		phiShin: Double,
		shinAccClean: Boolean,
	): Double {
		if (!phiShin.isFinite() || biFoot !in 0 until input.kSlots || biFoot >= 31) return phiShin
		if (biShin !in 0 until input.kSlots || biShin >= 31) return phiShin
		val nT = min(input.nFrames, input.tSec.size)
		if (nT < 5) return phiShin

		val cm = input.connMask
		val fm = input.freshMask
		val qRaw = input.qRaw
		val aRaw = input.aRaw
		val kSlots = input.kSlots
		val bitBoth = (1 shl biFoot) or (1 shl biShin)
		val useAcc = shinAccClean &&
			(input.isImu?.getOrNull(biFoot) ?: true) &&
			(input.isImu?.getOrNull(biShin) ?: true) &&
			(input.hasAcceleration?.getOrNull(biFoot) ?: true) &&
			(input.hasAcceleration?.getOrNull(biShin) ?: true) &&
			aRaw.size >= kSlots * 3

		val cpSh = cos(phiShin)
		val spSh = sin(phiShin)
		val rShCur = DoubleArray(9)
		val rFtCur = DoubleArray(9)
		val rShPrev = DoubleArray(9)
		val rFtPrev = DoubleArray(9)

		var hasPrev = false
		var prevT = Double.NaN
		var hasAccEma = false
		var aShFx = 0.0
		var aShFz = 0.0
		var aFtFx = 0.0
		var aFtFz = 0.0
		var hasWEma = false
		var wShFx = 0.0
		var wShFz = 0.0
		var wFtFx = 0.0
		var wFtFz = 0.0

		var cA = 0.0
		var sA = 0.0
		var eASh = 0.0
		var eAFt = 0.0
		var cW = 0.0
		var sW = 0.0
		var eWSh = 0.0
		var eWFt = 0.0

		for (r in 0 until nT) {
			val t = input.tSec[r]
			val cBits = if (cm != null && r < cm.size) cm[r] else -1
			val fBits = if (fm != null && r < fm.size) fm[r] else -1
			val qbSh = (r * kSlots + biShin) * 4
			val qbFt = (r * kSlots + biFoot) * 4
			if (!t.isFinite() ||
				((cBits and fBits) and bitBoth) != bitBoth ||
				qbSh + 3 >= qRaw.size ||
				qbFt + 3 >= qRaw.size
			) {
				hasPrev = false
				hasAccEma = false
				hasWEma = false
				continue
			}
			val sqx = qRaw[qbSh].toDouble()
			val sqy = qRaw[qbSh + 1].toDouble()
			val sqz = qRaw[qbSh + 2].toDouble()
			val sqw = qRaw[qbSh + 3].toDouble()
			val fqx = qRaw[qbFt].toDouble()
			val fqy = qRaw[qbFt + 1].toDouble()
			val fqz = qRaw[qbFt + 2].toDouble()
			val fqw = qRaw[qbFt + 3].toDouble()
			val sNorm2 = sqx * sqx + sqy * sqy + sqz * sqz + sqw * sqw
			val fNorm2 = fqx * fqx + fqy * fqy + fqz * fqz + fqw * fqw
			if (!sNorm2.isFinite() || sNorm2 <= 1e-12 || !fNorm2.isFinite() || fNorm2 <= 1e-12) {
				hasPrev = false
				hasAccEma = false
				hasWEma = false
				continue
			}
			IkMath.quatToMat3(sqx, sqy, sqz, sqw, rShCur, 0)
			IkMath.quatToMat3(fqx, fqy, fqz, fqw, rFtCur, 0)

			if (!hasPrev) {
				System.arraycopy(rShCur, 0, rShPrev, 0, 9)
				System.arraycopy(rFtCur, 0, rFtPrev, 0, 9)
				prevT = t
				hasPrev = true
				continue
			}
			val dt = t - prevT
			if (dt < 0.0) {
				System.arraycopy(rShCur, 0, rShPrev, 0, 9)
				System.arraycopy(rFtCur, 0, rFtPrev, 0, 9)
				prevT = t
				hasAccEma = false
				hasWEma = false
				continue
			}
			if (dt <= 0.002) continue
			if (dt <= 0.12) {
				val invDt = 1.0 / dt
				val dSh21 = rShCur[6] * rShPrev[3] + rShCur[7] * rShPrev[4] + rShCur[8] * rShPrev[5]
				val dSh12 = rShCur[3] * rShPrev[6] + rShCur[4] * rShPrev[7] + rShCur[5] * rShPrev[8]
				val dSh10 = rShCur[3] * rShPrev[0] + rShCur[4] * rShPrev[1] + rShCur[5] * rShPrev[2]
				val dSh01 = rShCur[0] * rShPrev[3] + rShCur[1] * rShPrev[4] + rShCur[2] * rShPrev[5]
				val wShRawX = 0.5 * (dSh21 - dSh12) * invDt
				val wShRawZ = 0.5 * (dSh10 - dSh01) * invDt

				val dFt21 = rFtCur[6] * rFtPrev[3] + rFtCur[7] * rFtPrev[4] + rFtCur[8] * rFtPrev[5]
				val dFt12 = rFtCur[3] * rFtPrev[6] + rFtCur[4] * rFtPrev[7] + rFtCur[5] * rFtPrev[8]
				val dFt10 = rFtCur[3] * rFtPrev[0] + rFtCur[4] * rFtPrev[1] + rFtCur[5] * rFtPrev[2]
				val dFt01 = rFtCur[0] * rFtPrev[3] + rFtCur[1] * rFtPrev[4] + rFtCur[2] * rFtPrev[5]
				val wFtRawX = 0.5 * (dFt21 - dFt12) * invDt
				val wFtRawZ = 0.5 * (dFt10 - dFt01) * invDt

				if (abs(wShRawX) <= 30.0 && abs(wShRawZ) <= 30.0 && abs(wFtRawX) <= 30.0 && abs(wFtRawZ) <= 30.0) {
					val wShWx = cpSh * wShRawX + spSh * wShRawZ
					val wShWz = -spSh * wShRawX + cpSh * wShRawZ
					val alphaW = dt / (dt + 0.03)
					if (!hasWEma) {
						wShFx = wShWx
						wShFz = wShWz
						wFtFx = wFtRawX
						wFtFz = wFtRawZ
						hasWEma = true
					} else {
						wShFx += alphaW * (wShWx - wShFx)
						wShFz += alphaW * (wShWz - wShFz)
						wFtFx += alphaW * (wFtRawX - wFtFx)
						wFtFz += alphaW * (wFtRawZ - wFtFz)
					}
					cW += (wShFx * wFtFx + wShFz * wFtFz) * dt
					sW += (wShFx * wFtFz - wShFz * wFtFx) * dt
					eWSh += (wShFx * wShFx + wShFz * wShFz) * dt
					eWFt += (wFtFx * wFtFx + wFtFz * wFtFz) * dt
				}

				if (useAcc) {
					val abSh = (r * kSlots + biShin) * 3
					val abFt = (r * kSlots + biFoot) * 3
					if (abSh + 2 < aRaw.size && abFt + 2 < aRaw.size) {
						val aShRx = aRaw[abSh].toDouble()
						val aShRz = aRaw[abSh + 2].toDouble()
						val aFtRx = aRaw[abFt].toDouble()
						val aFtRz = aRaw[abFt + 2].toDouble()
						if (aShRx.isFinite() &&
							aShRz.isFinite() &&
							aFtRx.isFinite() &&
							aFtRz.isFinite() &&
							abs(aShRx) <= 80.0 &&
							abs(aShRz) <= 80.0 &&
							abs(aFtRx) <= 80.0 &&
							abs(aFtRz) <= 80.0
						) {
							val aShWx = cpSh * aShRx + spSh * aShRz
							val aShWz = -spSh * aShRx + cpSh * aShRz
							val alphaA = dt / (dt + 0.04)
							if (!hasAccEma) {
								aShFx = aShWx
								aShFz = aShWz
								aFtFx = aFtRx
								aFtFz = aFtRz
								hasAccEma = true
							} else {
								aShFx += alphaA * (aShWx - aShFx)
								aShFz += alphaA * (aShWz - aShFz)
								aFtFx += alphaA * (aFtRx - aFtFx)
								aFtFz += alphaA * (aFtRz - aFtFz)
							}
							cA += (aShFx * aFtFx + aShFz * aFtFz) * dt
							sA += (aShFx * aFtFz - aShFz * aFtFx) * dt
							eASh += (aShFx * aShFx + aShFz * aShFz) * dt
							eAFt += (aFtFx * aFtFx + aFtFz * aFtFz) * dt
						}
					}
				}
			} else {
				hasAccEma = false
				hasWEma = false
			}

			System.arraycopy(rShCur, 0, rShPrev, 0, 9)
			System.arraycopy(rFtCur, 0, rFtPrev, 0, 9)
			prevT = t
		}

		val denA = sqrt(eASh * eAFt)
		val rA = if (denA > 1e-6 && eASh > 0.05 && eAFt > 0.05) hypot(cA, sA) / denA else 0.0
		val denW = sqrt(eWSh * eWFt)
		val rW = if (denW > 1e-6 && eWSh > 0.02 && eWFt > 0.02) hypot(cW, sW) / denW else 0.0

		val ax = if (rA > 0.15) cA / denA else 0.0
		val ay = if (rA > 0.15) sA / denA else 0.0
		var wx = if (rW > 0.15) cW / denW else 0.0
		var wy = if (rW > 0.15) sW / denW else 0.0
		if (rA > 0.35 && rW > 0.15 && (ax * wx + ay * wy) < 0.0) {
			wx = -wx
			wy = -wy
		}
		val combC = 2.5 * rA * ax + rW * wx
		val combS = 2.5 * rA * ay + rW * wy
		return if (hypot(combC, combS) > 0.10) {
			IkMath.wrapRad(atan2(combS, combC))
		} else {
			phiShin
		}
	}

	private fun buildBonesAndArmSummary(
		config: SolveConfig,
		useCalibratedFixedRatios: Boolean,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		r12: CalibV34ObsResult,
		mountConfident: BooleanArray,
		quarantinedMask: Int,
		handRotRawOpenVrMask: Int = 0,
	): BonesArmsExport {
		val left = r9.left
		val right = r9.right
		val leftValid = (quarantinedMask and (1 shl SLOT_L_UA)) == 0 &&
			left.solved &&
			left.bentElbowOk &&
			left.armRmsM.isFinite() &&
			left.armRmsM * 100.0 <= 5.0
		val rightValid = (quarantinedMask and (1 shl SLOT_R_UA)) == 0 &&
			right.solved &&
			right.bentElbowOk &&
			right.armRmsM.isFinite() &&
			right.armRmsM * 100.0 <= 5.0

		var rmsSqSum = 0.0
		var rmsWtSum = 0.0
		val useValidOnly = leftValid || rightValid
		for (side in 0..1) {
			val arm = r9.bySide(side)
			val include = if (useValidOnly) {
				if (side == 0) leftValid else rightValid
			} else {
				arm.solved && (quarantinedMask and (1 shl (SLOT_L_UA + side))) == 0
			}
			if (!include) continue
			val rmsM = if (arm.armRmsM.isFinite()) arm.armRmsM else arm.el3dRmsM
			if (rmsM.isFinite()) {
				val w = max(1, arm.nCleanGeom).toDouble()
				rmsSqSum += w * rmsM * rmsM
				rmsWtSum += w
			}
		}
		val armRmsCm = if (rmsWtSum > 0.0) sqrt(rmsSqSum / rmsWtSum) * 100.0 else 0.0
		val armFrames = left.nCleanGeom + right.nCleanGeom
		val armsSolved = (leftValid || rightValid) && armRmsCm <= 5.0
		val validSideCount = (if (leftValid) 1 else 0) + (if (rightValid) 1 else 0)
		val armSummary = when {
			armsSolved -> "Arms solved ($validSideCount side(s), RMS ${String.format(Locale.ROOT, "%.2f", armRmsCm)} cm)"
			armFrames == 0 -> "No active arm controllers"
			else -> "Arm motion insufficient for confident length solve (RMS ${String.format(Locale.ROOT, "%.2f", armRmsCm)} cm)"
		}

		val armCalMask = (if (armsSolved && leftValid && mountConfident[SLOT_L_UA]) 1 else 0) or
			(if (armsSolved && rightValid && mountConfident[SLOT_R_UA]) 2 else 0)
		val armGripRayAndDist = buildArmGripRayAndDist(r9, mountConfident, armCalMask, handRotRawOpenVrMask)

		val bonesM: DoubleArray
		val boneSigmaM: DoubleArray
		val boneGamma: DoubleArray
		val eyeHeightM: Double
		val eyeHeightSigmaM: Double
		val eyeHeightGamma: Double

		if (config.fixedBoneLengths || useCalibratedFixedRatios) {
			bonesM = DoubleArray(NUM_BONES) { UnifiedCalibrationSolver.finiteBone(config.initialBoneLengthsM, it, 0.1) }
			boneSigmaM = DoubleArray(NUM_BONES)
			boneGamma = DoubleArray(NUM_BONES) { 1.0 }
			eyeHeightM = bonesM[BONE_NECK] +
				bonesM[BONE_UPPER_CHEST] +
				bonesM[BONE_CHEST] +
				bonesM[BONE_WAIST] +
				bonesM[BONE_HIP] +
				bonesM[BONE_UPPER_LEG] +
				bonesM[BONE_LOWER_LEG]
			eyeHeightSigmaM = 0.0
			eyeHeightGamma = 1.0
		} else {
			bonesM = r8.bonesM.copyOf(NUM_BONES)
			val initBones = config.initialBoneLengthsM
			if (initBones.size > BONE_CHEST) {
				val initUch = initBones[BONE_UPPER_CHEST]
				val initCh = initBones[BONE_CHEST]
				val initTot = initUch + initCh
				if (initUch.isFinite() &&
					initCh.isFinite() &&
					initUch > 1e-6 &&
					initCh > 1e-6 &&
					initTot > 1e-6
				) {
					val lChTot = bonesM[BONE_UPPER_CHEST] + bonesM[BONE_CHEST]
					if (lChTot.isFinite() && lChTot > 1e-6) {
						val uchRatio = (initUch / initTot).coerceIn(0.15, 0.85)
						bonesM[BONE_UPPER_CHEST] = uchRatio * lChTot
						bonesM[BONE_CHEST] = (1.0 - uchRatio) * lChTot
					}
				}
			}
			eyeHeightM = r8.eyeHeightM
			mergeArmBones(bonesM, config, left, right, leftValid, rightValid, eyeHeightM, quarantinedMask)
			boneSigmaM = r12.boneSigmaM.copyOf(NUM_BONES)
			boneGamma = r12.boneGamma.copyOf(NUM_BONES)
			eyeHeightSigmaM = r12.eyeHeightSigmaM
			eyeHeightGamma = r12.eyeHeightGamma
		}

		return BonesArmsExport(
			bonesM = bonesM,
			boneSigmaM = boneSigmaM,
			boneGamma = boneGamma,
			eyeHeightM = eyeHeightM,
			eyeHeightSigmaM = eyeHeightSigmaM,
			eyeHeightGamma = eyeHeightGamma,
			armsSolved = armsSolved,
			armFrames = armFrames,
			armRmsCm = armRmsCm,
			armSummary = armSummary,
			armCalMask = armCalMask,
			armGripRayAndDist = armGripRayAndDist,
		)
	}

	private fun mergeArmBones(
		bonesM: DoubleArray,
		config: SolveConfig,
		left: CalibV34ArmSingleResult,
		right: CalibV34ArmSingleResult,
		leftValid: Boolean,
		rightValid: Boolean,
		eyeHeightM: Double,
		quarantinedMask: Int,
	) {
		var useL = if (leftValid || rightValid) leftValid else left.solved
		var useR = if (leftValid || rightValid) rightValid else right.solved
		val leftQuar = (quarantinedMask and (1 shl SLOT_L_UA)) != 0
		val rightQuar = (quarantinedMask and (1 shl SLOT_R_UA)) != 0
		if (useL && useR && leftQuar != rightQuar) {
			if (leftQuar) useL = false else useR = false
		}
		if (useL && useR) {
			if (left.lUaM.isFinite() && left.lUaM > 0.0 && right.lUaM.isFinite() && right.lUaM > 0.0) {
				bonesM[BONE_UPPER_ARM] = 0.5 * (left.lUaM + right.lUaM)
			}
			if (left.shouldersWidthM.isFinite() &&
				left.shouldersWidthM > 0.0 &&
				right.shouldersWidthM.isFinite() &&
				right.shouldersWidthM > 0.0
			) {
				bonesM[BONE_SHOULDERS_WIDTH] = 0.5 * (left.shouldersWidthM + right.shouldersWidthM)
			}
			if (left.shouldersDistanceM.isFinite() &&
				left.shouldersDistanceM > 0.0 &&
				right.shouldersDistanceM.isFinite() &&
				right.shouldersDistanceM > 0.0
			) {
				bonesM[BONE_SHOULDERS_DISTANCE] = 0.5 * (left.shouldersDistanceM + right.shouldersDistanceM)
			}
		} else if (useL) {
			if (left.lUaM.isFinite() && left.lUaM > 0.0) bonesM[BONE_UPPER_ARM] = left.lUaM
			if (left.shouldersWidthM.isFinite() && left.shouldersWidthM > 0.0) {
				bonesM[BONE_SHOULDERS_WIDTH] = left.shouldersWidthM
			}
			if (left.shouldersDistanceM.isFinite() && left.shouldersDistanceM > 0.0) {
				bonesM[BONE_SHOULDERS_DISTANCE] = left.shouldersDistanceM
			}
		} else if (useR) {
			if (right.lUaM.isFinite() && right.lUaM > 0.0) bonesM[BONE_UPPER_ARM] = right.lUaM
			if (right.shouldersWidthM.isFinite() && right.shouldersWidthM > 0.0) {
				bonesM[BONE_SHOULDERS_WIDTH] = right.shouldersWidthM
			}
			if (right.shouldersDistanceM.isFinite() && right.shouldersDistanceM > 0.0) {
				bonesM[BONE_SHOULDERS_DISTANCE] = right.shouldersDistanceM
			}
		}
		val lLaL = if (useL) extractLowerArmFromGripM(left, config) else Double.NaN
		val lLaR = if (useR) extractLowerArmFromGripM(right, config) else Double.NaN
		bonesM[BONE_LOWER_ARM] = when {
			lLaL.isFinite() && lLaR.isFinite() -> 0.5 * (lLaL + lLaR)
			lLaL.isFinite() -> lLaL
			lLaR.isFinite() -> lLaR
			else -> 0.158 * eyeHeightM
		}
	}

	internal fun extractLowerArmFromGripM(arm: CalibV34ArmSingleResult, config: SolveConfig): Double {
		if (!arm.solved || !arm.usedVarproGrip) return Double.NaN
		val g = arm.dCtrlElbow
		if (g.size < 3 || !g[0].isFinite() || !g[1].isFinite() || !g[2].isFinite()) return Double.NaN
		val d = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
		if (!d.isFinite() || d < 0.18 || d > 0.55) return Double.NaN
		val hY = if (config.handOffsetY.isFinite()) config.handOffsetY else 0.0
		val hZ = if (config.handOffsetZ.isFinite()) config.handOffsetZ else 0.0
		// Subtract the 3D controller-frame grip-to-wrist offset (0, +hY, +-hZ) where Z sign
		// follows the controller frame convention (HalfHorizontal Ry(180) -> -hZ, raw -> +hZ),
		// removing angled-grip shortening on Quest Pro while matching SkeletonConfigManager.
		val zOff = when {
			g[2] < -1e-6 -> -hZ
			g[2] > 1e-6 -> hZ
			else -> 0.0
		}
		val dy = g[1] - hY
		val dz = g[2] - zOff
		val lLa = sqrt(g[0] * g[0] + dy * dy + dz * dz)
		return if (lLa.isFinite()) lLa.coerceIn(0.18, 0.40) else Double.NaN
	}

	internal fun buildArmGripRayAndDist(
		r9: CalibV34ArmsResult,
		mountConfident: BooleanArray,
		armCalMask: Int,
		handRotRawOpenVrMask: Int = 0,
	): DoubleArray? {
		if (armCalMask == 0) return null
		val out8 = DoubleArray(8)
		var anyValid = false
		for (side in 0..1) {
			if ((armCalMask and (1 shl side)) == 0) continue
			val arm = r9.bySide(side)
			if (!arm.solved || !arm.usedVarproGrip || !mountConfident[SLOT_L_UA + side]) continue
			val g = arm.dCtrlElbow
			if (g.size < 3) continue
			val rawOpenVr = (handRotRawOpenVrMask and (1 shl side)) != 0
			// Export in canonical HalfHorizontal (-Z) controller frame matching BackgroundSamples.
			// Live IkCaptureBuffer already normalizes hands to HalfHorizontal (mask=0); offline
			// SLIMEHR2 raw OpenVR (+Z) inputs set mask bit side and transform via Ry(180): (-gx, +gy, -gz).
			val gx = if (rawOpenVr) -g[0] else g[0]
			val gy = g[1]
			val gz = if (rawOpenVr) -g[2] else g[2]
			if (!gx.isFinite() || !gy.isFinite() || !gz.isFinite()) continue
			val d = sqrt(gx * gx + gy * gy + gz * gz)
			if (d.isFinite() && d > 0.20 && d < 0.55) {
				val invD = 1.0 / d
				val base = side * 4
				out8[base + 0] = gx * invD
				out8[base + 1] = gy * invD
				out8[base + 2] = gz * invD
				out8[base + 3] = d
				anyValid = true
			}
		}
		return if (anyValid) out8 else null
	}

	private fun computeSlotPlanarity(
		input: CaptureInput,
		connected: BooleanArray,
		rawSlotForCanonical: IntArray,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		regimes: CalibV34RegimesResult,
		quarantinedMask: Int = 0,
	): DoubleArray {
		val planarity = DoubleArray(MAX_BODY_SLOTS)
		val nT = min(input.nFrames, input.tSec.size)
		if (nT < 5) return planarity

		var t0 = 0.0
		for (r in 0 until nT) {
			if (input.tSec[r].isFinite()) {
				t0 = input.tSec[r]
				break
			}
		}

		val cm = input.connMask
		val fm = input.freshMask
		val qRaw = input.qRaw
		val kSlots = input.kSlots
		val vXz = regimes.vXzMps
		val dropFrac = regimes.dropFrac
		val nGrid = regimes.nGrid
		val scOut4 = DoubleArray(4)
		val rMat = DoubleArray(9)

		for (k in 0 until NUM_IMU) {
			if (!connected[k]) continue
			val bi = rawSlotForCanonical[k]
			if (bi < 0 || bi >= kSlots || bi >= 31) continue
			val bit = 1 shl bi
			val r0 = if (k < SLOT_L_UA) {
				r8.rStand[k]
			} else {
				val arm = r9.bySide(k - SLOT_L_UA)
				val armRs = arm.rStandUa
				if (
					arm.solved &&
					(quarantinedMask and (1 shl k)) == 0 &&
					armRs != null &&
					armRs.size >= 9 &&
					isValidRotMat3(armRs)
				) {
					armRs
				} else {
					regimes.rStand[k]
				}
			}

			var sxxAct = 0.0
			var sxzAct = 0.0
			var szzAct = 0.0
			var nAct = 0
			var sxxAll = 0.0
			var sxzAll = 0.0
			var szzAll = 0.0
			var bestBoutPlan = 0.0
			var bSxx = 0.0
			var bSxz = 0.0
			var bSzz = 0.0
			var bPeak = 0.0
			var bCnt = 0

			for (r in 0 until nT) {
				val t = input.tSec[r]
				val cBits = if (cm != null && r < cm.size) cm[r] else -1
				val fBits = if (fm != null && r < fm.size) fm[r] else -1
				val qb = (r * kSlots + bi) * 4
				val ok = t.isFinite() && ((cBits and fBits) and bit) != 0 && qb + 3 < qRaw.size
				if (!ok) {
					bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
					continue
				}
				val qx = qRaw[qb].toDouble()
				val qy = qRaw[qb + 1].toDouble()
				val qz = qRaw[qb + 2].toDouble()
				val qw = qRaw[qb + 3].toDouble()
				if (!qx.isFinite() ||
					!qy.isFinite() ||
					!qz.isFinite() ||
					!qw.isFinite() ||
					qx * qx + qy * qy + qz * qz + qw * qw <= 1e-12
				) {
					bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
					continue
				}
				IkMath.quatToMat3(qx, qy, qz, qw, rMat, 0)
				// Row 1 of (rMat * r0^T) gives (gx, uy, gz)
				val r10 = rMat[3]
				val r11 = rMat[4]
				val r12 = rMat[5]
				val gx = r10 * r0[0] + r11 * r0[1] + r12 * r0[2]
				val uy = (r10 * r0[3] + r11 * r0[4] + r12 * r0[5]).coerceIn(-1.0, 1.0)
				val gz = r10 * r0[6] + r11 * r0[7] + r12 * r0[8]
				val tilt = acos(uy) * IkDefaults.RAD_TO_DEG

				sxxAll += gx * gx
				sxzAll += gx * gz
				szzAll += gz * gz
				if (tilt >= 3.0) {
					sxxAct += gx * gx
					sxzAct += gx * gz
					szzAct += gz * gz
					nAct++
				}

				val gIdx = ((t - t0) * GRID_HZ).toInt().coerceIn(0, max(0, nGrid - 1))
				val isUprightWalk = gIdx < vXz.size &&
					gIdx < dropFrac.size &&
					vXz[gIdx] > 0.35f &&
					dropFrac[gIdx] < 0.14f
				if (!isUprightWalk && tilt >= 5.0) {
					if (tilt > bPeak) bPeak = tilt
					bSxx += gx * gx
					bSxz += gx * gz
					bSzz += gz * gz
					bCnt++
				} else {
					bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
				}
			}
			bestBoutPlan = flushBoutPlanarity(bPeak, bCnt, bSxx, bSxz, bSzz, bestBoutPlan, scOut4)
			planarity[k] = if (bestBoutPlan > 0.0) {
				bestBoutPlan
			} else if (nAct >= 5) {
				evalScatterPlanarity(sxxAct, sxzAct, szzAct, scOut4)
			} else {
				evalScatterPlanarity(sxxAll, sxzAll, szzAll, scOut4)
			}
		}
		return planarity
	}

	private fun evalScatterPlanarity(sxx: Double, sxz: Double, szz: Double, scOut4: DoubleArray): Double {
		IkMath.svd2x2ScatterInto(sxx, sxz, szz, scOut4)
		return if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
	}

	private fun flushBoutPlanarity(
		bPeak: Double,
		bCnt: Int,
		bSxx: Double,
		bSxz: Double,
		bSzz: Double,
		bestBoutPlan: Double,
		scOut4: DoubleArray,
	): Double {
		if (bPeak < 15.0 || bCnt < 5) return bestBoutPlan
		val bp = evalScatterPlanarity(bSxx, bSxz, bSzz, scOut4)
		return if (bp > bestBoutPlan) bp else bestBoutPlan
	}

	private fun convertV34EdgeEqsToOtpe(
		r12: CalibV34ObsResult,
		bonesM: DoubleArray,
		uAnatAll: Array<DoubleArray>,
		perm: IntArray,
		passedPriorMask: Int,
		quarantinedMask: Int,
		rSensorToBone: Array<DoubleArray>,
		lowerBodyBoardEdges: Map<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>>?,
	): StrapConversionExport {
		val eqs = arrayOfNulls<RaoEdgeNormalEq>(IkDefaults.TOTAL_EDGE_SLOTS)
		val strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
		val minCompGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
		val warmStart = LinkedHashMap<String, DoubleArray>()

		val gPlusLam = DoubleArray(36)
		val lMap = DoubleArray(36)
		val rhs = DoubleArray(6)
		val uCold = DoubleArray(6)

		var lockedLowerBodyMask = 0

		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			val eIdx = ed.index
			if ((quarantinedMask and ((1 shl ed.parent) or (1 shl ed.child))) != 0) continue
			val v34Key = V34_KEY_BY_OTPE_EDGE[eIdx]
			val eq = r12.edgeEqs[v34Key]
			val swapPc = OTPE_SWAP_PC[eIdx]
			if (eq == null) {
				if (v34Key in r12.lockedLowerBodyEdges) {
					val rawLocked = r12.strapWarmStart[v34Key]
					if (rawLocked != null && rawLocked.size >= 6) {
						val pV34 = if (swapPc) ed.child else ed.parent
						val cV34 = if (swapPc) ed.parent else ed.child
						val boardPair = lowerBodyBoardEdges?.get(pV34 to cV34)
						val hasBoardP = boardPair != null && boardPair.first.size >= 3
						val hasBoardC = boardPair != null && boardPair.second.size >= 3
						val uLocked = DoubleArray(6)
						var ok = true
						for (a in 0 until 6) {
							val pa = if (swapPc) RAO_PERM_SWAP[a] else a
							uLocked[a] = rawLocked[pa]
						}
						// FlipObs keeps locked lower-body uEdgesBoard vectors in raw board frame for
						// parity. Rotate each board-frame side into bone/anatomical frame via
						// rSensorToBone[s]^T (= M_s); absent pairs already fell back to anatomical r8.uB.
						if (hasBoardP) {
							val dstOff = if (swapPc) 3 else 0
							if (pV34 in rSensorToBone.indices && isValidRotMat3(rSensorToBone[pV34])) {
								IkMath.mat3MulTransVec(
									rSensorToBone[pV34],
									0,
									rawLocked[0],
									rawLocked[1],
									rawLocked[2],
									uLocked,
									dstOff,
								)
							} else {
								ok = false
							}
						}
						if (ok && hasBoardC) {
							val dstOff = if (swapPc) 0 else 3
							if (cV34 in rSensorToBone.indices && isValidRotMat3(rSensorToBone[cV34])) {
								IkMath.mat3MulTransVec(
									rSensorToBone[cV34],
									0,
									rawLocked[3],
									rawLocked[4],
									rawLocked[5],
									uLocked,
									dstOff,
								)
							} else {
								ok = false
							}
						}
						if (ok && isAllFinite6(uLocked)) {
							strapGamma[eIdx] = 1.0
							minCompGamma[eIdx] = 1.0
							warmStart[ed.name] = uLocked
							lockedLowerBodyMask = lockedLowerBodyMask or (1 shl eIdx)
						}
					}
				}
				continue
			}

			val gMat = DoubleArray(36)
			val bVec = DoubleArray(6)
			val uOptOtpe = DoubleArray(6)
			for (a in 0 until 6) {
				val pa = if (swapPc) RAO_PERM_SWAP[a] else a
				bVec[a] = eq.bRaw[pa]
				uOptOtpe[a] = eq.uSolved[pa]
				for (b in 0 until 6) {
					val pb = if (swapPc) RAO_PERM_SWAP[b] else b
					gMat[a * 6 + b] = 0.5 * (eq.gEff[pa * 6 + pb] + eq.gEff[pb * 6 + pa])
				}
			}

			// If pre-R5 prior was passed for an edge whose endpoints turned out to be swapped,
			// cold-refit against anatomical prior so stale prior never contaminates strapWarmStart.
			val endpointSwapped = perm.getOrNull(ed.parent) != ed.parent || perm.getOrNull(ed.child) != ed.child
			if (endpointSwapped && (passedPriorMask and (1 shl eIdx)) != 0) {
				val uRef = uAnatAll[eIdx]
				for (r in 0 until 6) {
					val rOff = r * 6
					for (c in 0 until 6) {
						gPlusLam[rOff + c] = if (r == c) gMat[rOff + c] + RAO_LAMBDA_PRIOR_DIAG[r] else gMat[rOff + c]
					}
					rhs[r] = bVec[r] + RAO_LAMBDA_PRIOR_DIAG[r] * uRef[r]
				}
				if (IkMath.solveSpdCholeskyInPlace(6, gPlusLam, rhs, uCold, lMap, 1e-12, strictSpd = false) &&
					isAllFinite6(uCold)
				) {
					System.arraycopy(uCold, 0, uOptOtpe, 0, 6)
				}
			}

			val y2 = if (eq.y2.isFinite() && eq.y2 > 0.0) eq.y2 else 0.0
			val inflRao = if (eq.inflEdge.isFinite() && eq.inflEdge > 1.0) eq.inflEdge else 1.0
			val gam = if (eq.gamma.isFinite()) eq.gamma.coerceIn(0.0, 1.0) else 0.0
			val mcg = if (eq.minCompGamma.isFinite()) eq.minCompGamma.coerceIn(0.0, 1.0) else 0.0
			strapGamma[eIdx] = gam
			minCompGamma[eIdx] = mcg
			eqs[eIdx] = RaoEdgeNormalEq(gMat, bVec, y2, inflRao, uOptOtpe)
			warmStart[ed.name] = UnifiedCalibrationSolver.projectStrapEdgeWarmStart(eIdx, uOptOtpe, bonesM)
		}

		return StrapConversionExport(eqs, strapGamma, minCompGamma, warmStart, lockedLowerBodyMask)
	}

	private fun buildAnatColdPriorsFromBones(bonesM: DoubleArray): Array<DoubleArray> = OnlineTrackerPositionEstimator.buildAnatColdPriors(
		upperChestLen = bonesM[BONE_UPPER_CHEST],
		chestLen = bonesM[BONE_CHEST],
		waistLen = bonesM[BONE_WAIST],
		hipLen = bonesM[BONE_HIP],
		upperLegLen = bonesM[BONE_UPPER_LEG],
		lowerLegLen = bonesM[BONE_LOWER_LEG],
		upperArmLen = bonesM[BONE_UPPER_ARM],
		hipsWidth = bonesM[BONE_HIPS_WIDTH],
		shouldersWidth = bonesM[BONE_SHOULDERS_WIDTH],
	)

	private fun evaluateStrapPriorFitReport(
		config: SolveConfig,
		bonesM: DoubleArray,
		uAnatAll: Array<DoubleArray>,
		straps: StrapConversionExport,
		rSensorToBone: Array<DoubleArray>,
		priorRoles: IntArray,
		quarantinedMask: Int,
		mountConfident: BooleanArray,
		priorUInBnew: Array<DoubleArray>?,
		priorValidMask: Int,
		priorRRightOldQ4: DoubleArray?,
		priorHasMnt: BooleanArray?,
	): StrapPriorFitReport {
		var priorArr: Array<DoubleArray>? = null
		if (priorUInBnew != null && priorUInBnew.isNotEmpty()) {
			val arr = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
			val nCopy = min(IkDefaults.TOTAL_EDGE_SLOTS, priorUInBnew.size)
			for (e in 0 until nCopy) {
				val row = priorUInBnew[e]
				if (row.size >= 6) System.arraycopy(row, 0, arr[e], 0, 6)
			}
			priorArr = arr
		}

		val dmSlot9 = DoubleArray(9 * 9)
		val dmDeg = DoubleArray(9)
		val useTransport = buildPriorTransportRotations(
			rSensorToBone = rSensorToBone,
			mountConfident = mountConfident,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
			dmSlot9 = dmSlot9,
			dmDeg = dmDeg,
		)

		var effPriorMask = priorValidMask
		if (quarantinedMask != 0 && effPriorMask != 0) {
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				if ((quarantinedMask and ((1 shl ed.parent) or (1 shl ed.child))) != 0) {
					effPriorMask = effPriorMask and (1 shl ed.index).inv()
				}
			}
		}

		val sf = StrapFitWork(
			bonesOut = bonesM,
			uAnatAll = uAnatAll,
			strapWarmStart = if (straps.strapWarmStart.isNotEmpty()) straps.strapWarmStart else null,
			lockedLowerBodyMask = straps.lockedLowerBodyMask,
			priorRoles = priorRoles,
			quarantinedMask = quarantinedMask,
			mountConfident = mountConfident,
			priorArr = priorArr,
			effPriorMask = effPriorMask,
			usingLearnedU = config.usingLearnedU,
			hasUNomPriors = config.uNomPriors != null,
			useTransport = useTransport,
			dmSlot9 = dmSlot9,
			dmDeg = dmDeg,
			sgOut = straps.strapGamma.copyOf(),
			mcgOut = straps.minCompGamma.copyOf(),
			statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code },
			dEffArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			relRmsPriorArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			relRmsMapArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			duMaxArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			t2ScoreArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			t2CritArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			uResolved = LinkedHashMap(),
		)

		var verifiedMask = 0
		var shiftedMask = 0
		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			val flag = classifySingleEdgeStrapFit(sf, ed, straps.eqs[ed.index])
			if (flag == 1) {
				verifiedMask = verifiedMask or (1 shl ed.index)
			} else if (flag == 2) {
				shiftedMask = shiftedMask or (1 shl ed.index)
			}
		}

		return StrapPriorFitReport(
			statusCode = sf.statusCode,
			strapGamma = sf.sgOut,
			minCompGamma = sf.mcgOut,
			dEff = sf.dEffArr,
			relRmsPrior = sf.relRmsPriorArr,
			relRmsMap = sf.relRmsMapArr,
			duMaxM = sf.duMaxArr,
			t2Score = sf.t2ScoreArr,
			t2Crit = sf.t2CritArr,
			verifiedMask = verifiedMask,
			shiftedMask = shiftedMask,
			uResolved = sf.uResolved,
		)
	}

	private fun buildPriorTransportRotations(
		rSensorToBone: Array<DoubleArray>,
		mountConfident: BooleanArray,
		priorRRightOldQ4: DoubleArray?,
		priorHasMnt: BooleanArray?,
		dmSlot9: DoubleArray,
		dmDeg: DoubleArray,
	): Boolean {
		for (k in 0 until NUM_IMU) {
			dmSlot9[k * 9 + 0] = 1.0
			dmSlot9[k * 9 + 4] = 1.0
			dmSlot9[k * 9 + 8] = 1.0
		}
		if (priorHasMnt == null || priorRRightOldQ4 == null) return false
		val rOld9 = DoubleArray(9)
		val log3 = DoubleArray(3)
		val nSlots = min(NUM_IMU, priorHasMnt.size)
		for (k in 0 until nSlots) {
			if (k < mountConfident.size && !mountConfident[k]) continue
			if (!priorHasMnt[k]) continue
			unpackPriorRRightOldMat3(priorRRightOldQ4, k, rOld9)
			val off = k * 9
			IkMath.mat3MulTransA(rSensorToBone[k], 0, rOld9, 0, dmSlot9, off)
			IkMath.so3Log(dmSlot9, off, log3, 0)
			dmDeg[k] = sqrt(log3[0] * log3[0] + log3[1] * log3[1] + log3[2] * log3[2]) * IkDefaults.RAD_TO_DEG
		}
		return true
	}

	private fun unpackPriorRRightOldMat3(priorRRightOld: DoubleArray, slot: Int, outMat9: DoubleArray) {
		if (priorRRightOld.size == 81 && slot in 0 until NUM_IMU) {
			System.arraycopy(priorRRightOld, slot * 9, outMat9, 0, 9)
			return
		}
		val off = slot * 4
		if (off + 3 < priorRRightOld.size) {
			val x = priorRRightOld[off + 0]
			val y = priorRRightOld[off + 1]
			val z = priorRRightOld[off + 2]
			val w = priorRRightOld[off + 3]
			val n2 = x * x + y * y + z * z + w * w
			if (n2.isFinite() && n2 >= 1e-12) {
				val inv = 1.0 / sqrt(n2)
				IkMath.quatToMat3(x * inv, y * inv, z * inv, w * inv, outMat9, 0)
				return
			}
		}
		outMat9.fill(0.0)
		outMat9[0] = 1.0
		outMat9[4] = 1.0
		outMat9[8] = 1.0
	}

	private fun transportAndValidatePriorEdge(
		sf: StrapFitWork,
		ed: OnlineTrackerPositionEstimator.EdgeDef,
	): DoubleArray? {
		val eIdx = ed.index
		val ps = ed.parent
		val cs = ed.child
		val priorArr = sf.priorArr ?: return null
		if ((sf.effPriorMask and (1 shl eIdx)) == 0) return null
		if ((sf.quarantinedMask and ((1 shl ps) or (1 shl cs))) != 0) return null
		if (sf.priorRoles.getOrNull(ps) != ps || sf.priorRoles.getOrNull(cs) != cs) return null
		if (sf.useTransport && max(sf.dmDeg[ps], sf.dmDeg[cs]) > OnlineTrackerPositionEstimator.MOUNT_ROT_INVALIDATE_DEG) {
			return null
		}
		val upRaw = priorArr[eIdx]
		val uCand = DoubleArray(6)
		if (sf.useTransport) {
			IkMath.mat3MulVec(sf.dmSlot9, ps * 9, upRaw[0], upRaw[1], upRaw[2], uCand, 0)
			IkMath.mat3MulVec(sf.dmSlot9, cs * 9, upRaw[3], upRaw[4], upRaw[5], uCand, 3)
		} else {
			System.arraycopy(upRaw, 0, uCand, 0, 6)
		}
		val valid = isAllFinite6(uCand) &&
			dot6(uCand, uCand) > 1e-8 &&
			OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(
				eIdx,
				uCand[0],
				uCand[1],
				uCand[2],
				uCand[3],
				uCand[4],
				uCand[5],
			)
		return if (valid) uCand else null
	}

	private fun evalEdgeRaoStatistics(
		sf: StrapFitWork,
		eIdx: Int,
		rec: RaoEdgeNormalEq,
		uPriorE: DoubleArray?,
	): RaoStatsOut {
		val gMat = rec.gMat
		val bVec = rec.bVec
		val y2E = rec.y2
		val inflRao = rec.inflRao
		val uOptOtpe = rec.uOptOtpe

		val hEff = DoubleArray(36)
		val aSys = DoubleArray(36)
		val gPlusLam = DoubleArray(36)
		for (r in 0 until 6) {
			val rOff = r * 6
			for (c in 0 until 6) {
				val gRc = gMat[rOff + c]
				val hRc = gRc / inflRao
				hEff[rOff + c] = hRc
				val diagAdd = if (r == c) RAO_LAMBDA_PRIOR_DIAG[r] else 0.0
				aSys[rOff + c] = hRc + diagAdd
				gPlusLam[rOff + c] = gRc + diagAdd
			}
		}

		val lSys = DoubleArray(36)
		val colB = DoubleArray(6)
		val xCol = DoubleArray(6)
		var dEffE = 0.0
		var sysFactorOk = false
		for (r in 0 until 6) colB[r] = hEff[r * 6]
		if (IkMath.solveSpdCholeskyInPlace(6, aSys, colB, xCol, lSys, 1e-12, strictSpd = true)) {
			sysFactorOk = true
			var trM = xCol[0]
			for (j in 1 until 6) {
				for (r in 0 until 6) colB[r] = hEff[r * 6 + j]
				if (!IkMath.solveFromCholeskyInPlace(6, lSys, colB, xCol)) {
					sysFactorOk = false
					break
				}
				trM += xCol[j]
			}
			dEffE = if (sysFactorOk && trM.isFinite()) max(0.0, trM) else 0.0
		}
		sf.dEffArr[eIdx] = dEffE

		val rssMap = max(0.0, quadForm6(uOptOtpe, gMat) - 2.0 * dot6(bVec, uOptOtpe) + y2E)
		val relRmsMapE = if (y2E > 1e-12) sqrt(rssMap / max(1e-12, y2E)) else 0.0
		sf.relRmsMapArr[eIdx] = relRmsMapE

		val t2CritE = dEffE + 3.5 * sqrt(2.0 * max(dEffE, 1e-6))
		sf.t2CritArr[eIdx] = t2CritE

		var fitOk = true
		val lMap = DoubleArray(36)
		if (uPriorE != null) {
			val gradRaw = DoubleArray(6)
			val gEffE = DoubleArray(6)
			for (r in 0 until 6) {
				val rOff = r * 6
				var gu = 0.0
				for (c in 0 until 6) gu += gMat[rOff + c] * uPriorE[c]
				val gr = bVec[r] - gu
				gradRaw[r] = gr
				gEffE[r] = gr / inflRao
			}
			val duRaoE = DoubleArray(6)
			if (!sysFactorOk || !IkMath.solveFromCholeskyInPlace(6, lSys, gEffE, duRaoE)) duRaoE.fill(0.0)
			val duMapE = DoubleArray(6)
			if (!IkMath.solveSpdCholeskyInPlace(6, gPlusLam, gradRaw, duMapE, lMap, 1e-12, strictSpd = true)) {
				duMapE.fill(0.0)
			}
			val duP = sqrt(duMapE[0] * duMapE[0] + duMapE[1] * duMapE[1] + duMapE[2] * duMapE[2])
			val duC = sqrt(duMapE[3] * duMapE[3] + duMapE[4] * duMapE[4] + duMapE[5] * duMapE[5])
			val duMaxE = max(duP, duC)
			val t2ScoreE = max(0.0, dot6(gEffE, duRaoE))
			val rssPrior = max(0.0, quadForm6(uPriorE, gMat) - 2.0 * dot6(bVec, uPriorE) + y2E)
			val relRmsPriorE = if (y2E > 1e-12) sqrt(rssPrior / max(1e-12, y2E)) else 0.0

			sf.duMaxArr[eIdx] = duMaxE
			sf.t2ScoreArr[eIdx] = t2ScoreE
			sf.relRmsPriorArr[eIdx] = relRmsPriorE
			val statFail = t2ScoreE > t2CritE
			val physFail = (duMaxE > 0.055) || (relRmsPriorE > max(0.65, relRmsMapE + 0.12))
			fitOk = !(statFail && physFail)
		}
		return RaoStatsOut(dEffE, fitOk, gPlusLam, lMap)
	}

	private fun classifySingleEdgeStrapFit(
		sf: StrapFitWork,
		ed: OnlineTrackerPositionEstimator.EdgeDef,
		rec: RaoEdgeNormalEq?,
	): Int {
		val eIdx = ed.index
		val ps = ed.parent
		val cs = ed.child
		val edgeName = ed.name

		if ((sf.quarantinedMask and ((1 shl ps) or (1 shl cs))) != 0) {
			sf.sgOut[eIdx] = 0.0
			sf.mcgOut[eIdx] = 0.0
			sf.statusCode[eIdx] = StrapFitCode.COLD_UNOBSERVED.code
			return 0
		}

		val uPriorE = transportAndValidatePriorEdge(sf, ed)
		val hasValidPrior = uPriorE != null

		if (rec == null) {
			if ((sf.lockedLowerBodyMask and (1 shl eIdx)) != 0) {
				val uLocked = sf.strapWarmStart?.get(edgeName)
				val validULocked = uLocked != null &&
					isAllFinite6(uLocked) &&
					OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(
						eIdx,
						uLocked[0],
						uLocked[1],
						uLocked[2],
						uLocked[3],
						uLocked[4],
						uLocked[5],
					)
				if (validULocked) {
					val mountOkLocked = (ps >= sf.mountConfident.size || sf.mountConfident[ps]) &&
						(cs >= sf.mountConfident.size || sf.mountConfident[cs])
					sf.uResolved[edgeName] = uLocked!!.copyOf()
					if (mountOkLocked) {
						sf.statusCode[eIdx] = StrapFitCode.CONVERGED_SOLVE.code
						return 1
					}
					sf.statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
					return 0
				}
			}
			if (uPriorE != null) {
				sf.statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
				sf.uResolved[edgeName] = uPriorE
			}
			return 0
		}

		val stats = evalEdgeRaoStatistics(sf, eIdx, rec, uPriorE)
		val dEffE = stats.dEff
		val fitOk = stats.fitOk

		val y2Ok = rec.y2 >= 3.0
		val allAxesVerified = sf.mcgOut[eIdx] >= 0.50 && dEffE >= 3.0 && y2Ok
		val partialAxesTestable = dEffE >= 1.5 && y2Ok

		val uMapProj = sf.strapWarmStart?.get(edgeName)
			?: UnifiedCalibrationSolver.projectStrapEdgeWarmStart(eIdx, rec.uOptOtpe, sf.bonesOut)
		val validUMap = isAllFinite6(uMapProj) &&
			OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(
				eIdx,
				uMapProj[0],
				uMapProj[1],
				uMapProj[2],
				uMapProj[3],
				uMapProj[4],
				uMapProj[5],
			)

		val mountOk = (ps >= sf.mountConfident.size || sf.mountConfident[ps]) &&
			(cs >= sf.mountConfident.size || sf.mountConfident[cs])

		return when {
			mountOk &&
				sf.sgOut[eIdx] >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH &&
				sf.mcgOut[eIdx] >= 0.35 &&
				y2Ok &&
				validUMap -> {
				sf.statusCode[eIdx] = StrapFitCode.CONVERGED_SOLVE.code
				val needColdRefit = (hasValidPrior && !fitOk) ||
					(!hasValidPrior && sf.usingLearnedU && sf.hasUNomPriors)
				val needTransportRefit = hasValidPrior &&
					fitOk &&
					sf.useTransport &&
					max(sf.dmDeg[ps], sf.dmDeg[cs]) > 1.0
				if (needColdRefit || needTransportRefit) {
					val uRefPrior = if (needColdRefit) sf.uAnatAll[eIdx] else uPriorE!!
					val rRefit = DoubleArray(6) { a -> rec.bVec[a] + RAO_LAMBDA_PRIOR_DIAG[a] * uRefPrior[a] }
					val uClean = DoubleArray(6)
					if (IkMath.solveSpdCholeskyInPlace(6, stats.gPlusLam, rRefit, uClean, stats.lMap, 1e-12, strictSpd = false) &&
						isAllFinite6(uClean)
					) {
						sf.uResolved[edgeName] = UnifiedCalibrationSolver.projectStrapEdgeWarmStart(eIdx, uClean, sf.bonesOut)
					} else {
						sf.uResolved[edgeName] = uMapProj.copyOf()
					}
				} else {
					sf.uResolved[edgeName] = uMapProj.copyOf()
				}
				1
			}

			mountOk && uPriorE != null && allAxesVerified && fitOk -> {
				sf.statusCode[eIdx] = StrapFitCode.VERIFIED_PRIOR.code
				sf.uResolved[edgeName] = uPriorE.copyOf()
				1
			}

			mountOk && uPriorE != null && partialAxesTestable && !fitOk -> {
				sf.statusCode[eIdx] = StrapFitCode.PRIOR_MISMATCH_SHIFTED.code
				2
			}

			uPriorE != null && (!mountOk || (!allAxesVerified && (!partialAxesTestable || fitOk))) -> {
				sf.statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
				sf.uResolved[edgeName] = uPriorE.copyOf()
				0
			}

			else -> {
				sf.statusCode[eIdx] = StrapFitCode.COLD_UNOBSERVED.code
				0
			}
		}
	}

	private fun assembleSuccessOutcome(
		input: CaptureInput,
		config: SolveConfig,
		source: CalibV34CaptureInputSource,
		outcome: CalibV34PipelineOutcome,
		pipeRes: CalibV34PipelineResult,
		r12: CalibV34ObsResult,
		cfgBundle: V34ConfigBundle,
		computeFitReport: Boolean,
		priorUInBnew: Array<DoubleArray>?,
		priorValidMask: Int,
		priorRRightOldQ4: DoubleArray?,
		priorHasMnt: BooleanArray?,
	): SolveWithStrapFitOutcome {
		val r8 = pipeRes.r8Final
		val r9 = pipeRes.r9Final
		val regimes = pipeRes.regimes
		val perm = outcome.permToCanonical

		val slots = resolveSlotMappingsAndFeet(input, source, perm, outcome.connectedMask9)
		val pol = extractPolarityExport(pipeRes.polarity, outcome.connectedMask9)
		val swaps = buildSwapCandidates(perm, outcome.connectedMask9, regimes.autoidSwapped, regimes.autoidMargin)
		val planarity = computeSlotPlanarity(
			input,
			slots.connected,
			slots.rawSlotForCanonical,
			r8,
			r9,
			regimes,
			pol.quarantinedMask,
		)
		val mount = buildMountExport(
			input = input,
			standAnchor = config.standAnchor,
			connected = slots.connected,
			rawSlotForCanonical = slots.rawSlotForCanonical,
			pol = pol,
			r8 = r8,
			r9 = r9,
			r11 = pipeRes.r11,
			regimes = regimes,
			r12 = r12,
		)
		val ba = buildBonesAndArmSummary(
			config,
			cfgBundle.useCalibratedFixedRatios,
			r8,
			r9,
			r12,
			mount.mountConfident,
			pol.quarantinedMask,
			input.handRotRawOpenVrMask,
		)

		val peakTiltDeg = DoubleArray(MAX_BODY_SLOTS)
		for (k in 0 until min(NUM_IMU, regimes.peakTiltDeg.size)) {
			val pk = regimes.peakTiltDeg[k]
			peakTiltDeg[k] = if (pk.isFinite()) pk else 0.0
		}

		val uAnatAll = buildAnatColdPriorsFromBones(ba.bonesM)
		val straps = convertV34EdgeEqsToOtpe(
			r12 = r12,
			bonesM = ba.bonesM,
			uAnatAll = uAnatAll,
			perm = perm,
			passedPriorMask = cfgBundle.passedPriorMask,
			quarantinedMask = pol.quarantinedMask,
			rSensorToBone = mount.rSensorToBone,
			lowerBodyBoardEdges = r8.lowerBodyLocks?.uEdgesBoard,
		)
		val fitReport = if (computeFitReport) {
			evaluateStrapPriorFitReport(
				config = config,
				bonesM = ba.bonesM,
				uAnatAll = uAnatAll,
				straps = straps,
				rSensorToBone = mount.rSensorToBone,
				priorRoles = perm,
				quarantinedMask = pol.quarantinedMask,
				mountConfident = mount.mountConfident,
				priorUInBnew = priorUInBnew,
				priorValidMask = priorValidMask,
				priorRRightOldQ4 = priorRRightOldQ4,
				priorHasMnt = priorHasMnt,
			)
		} else {
			UnifiedCalibrationSolver.buildEmptyStrapFitReport(straps.strapGamma, straps.minCompGamma)
		}

		val rawFloorOffsetM = r8.rawYFloorM - config.yFloorHintM
		val floorMismatch = r8.floorHeightWarning ||
			r8.floorStatus == "FLOOR_HEIGHT_SUSPECT" ||
			r8.floorStatus == "FLOOR_UNCERTAIN" ||
			r8.floorStatus == "FLOOR_MOVEMENT_DISAGREEMENT"
		val lmIters = r8.nfev + r9.left.nfev + r9.right.nfev
		val warmStartMap: Map<String, DoubleArray>? = if (straps.strapWarmStart.isNotEmpty()) straps.strapWarmStart else null

		val solveRes = SolveResult(
			solved = true,
			message = "Unified v3.4 converged (mode=${r8.mode}, floor=${r8.floorStatus}, global=${r12.globalHeadingStatus})",
			boneLengthsM = ba.bonesM,
			boneSigmaM = ba.boneSigmaM,
			boneGamma = ba.boneGamma,
			eyeHeightM = ba.eyeHeightM,
			eyeHeightSigmaM = ba.eyeHeightSigmaM,
			eyeHeightGamma = ba.eyeHeightGamma,
			estimatedFullHeightM = ba.eyeHeightM / EYE_TO_FULL_RATIO,
			hmdStandYM = regimes.yStandM,
			yFloorM = r8.yFloorM,
			yFloorSigmaM = r12.yFloorSigmaM,
			zFloor = r12.zFloor,
			floorMismatchDetected = floorMismatch,
			footSlideOldCm = r8.footSlideOldCm,
			footSlideNewCm = r8.footSlideNewCm,
			floorBranch = if (config.fixedBoneLengths) "fixed_bones_automount" else r8.floorStatus,
			w6t = r8.w6t,
			standLocked = true,
			standRefIdx = regimes.standAnchorIdx,
			worldYawStandRad = r12.psiBody0ExportRad,
			qRawStandEff = mount.qRawStandEff,
			rSensorToBone = mount.rSensorToBone,
			alphaRad = mount.alphaRad,
			phiWorldRad = mount.phiWorldRad,
			stanceDyRad = mount.stanceDyRad,
			slouchXZRad = mount.slouchXZRad,
			endDriftRad = mount.endDriftRad,
			mountSigmaDeg = mount.mountSigmaDeg,
			mountGamma = mount.mountGamma,
			mountConfident = mount.mountConfident,
			connected = slots.connected,
			peakTiltDeg = peakTiltDeg,
			planarity = planarity,
			walkFwdSamples = regimes.walkFwdSamples,
			armsSolved = ba.armsSolved,
			armFrames = ba.armFrames,
			armRmsCm = ba.armRmsCm,
			armSummary = ba.armSummary,
			headTurnFrames = regimes.headTurnFrames,
			squatBendFrames = regimes.squatBendFrames,
			strapWarmStart = warmStartMap,
			strapGamma = straps.strapGamma,
			accelPolarityO24Idx = pol.o24Idx,
			accelPolarityQuarantinedMask = pol.quarantinedMask,
			accelPolarityFaults = pol.faults,
			predictedSlots = slots.predictedSlots,
			swapCandidates = swaps,
			swapSnrLr = regimes.autoidLrSnr,
			swapLrConfident = regimes.autoidLrConfident,
			armSidesKnown = regimes.autoidArmSidesKnown,
			swapBayesLogFactor = regimes.autoidMargin,
			chi2PerDof = r8.chi2PerDof,
			lmIterations = lmIters,
			rawFloorOffsetM = rawFloorOffsetM,
			rawSlotForCanonical = slots.rawSlotForCanonical,
			accelPolarityFaultMask = pol.faultMask,
			accelPolarityEvaluatedMask = pol.evaluatedMask,
			torsoYawTravelDeg = outcome.torsoYawTravelDeg,
			armCalMask = ba.armCalMask,
			armGripRayAndDist = ba.armGripRayAndDist,
			globalHeadingStatus = r12.globalHeadingStatus,
			sigmaGlobalDeg = r12.sigmaGlobalDeg,
		)
		return SolveWithStrapFitOutcome(
			result = solveRes,
			fitReport = fitReport,
			hasSpliceBreaks = outcome.hasSpliceBreaks,
			torsoYawTravelDeg = outcome.torsoYawTravelDeg,
		)
	}

	private fun isAllFinite6(v: DoubleArray): Boolean = v.size >= 6 &&
		v[0].isFinite() &&
		v[1].isFinite() &&
		v[2].isFinite() &&
		v[3].isFinite() &&
		v[4].isFinite() &&
		v[5].isFinite()

	private fun dot6(a: DoubleArray, b: DoubleArray): Double = a[0] *
		b[0] +
		a[1] *
		b[1] +
		a[2] *
		b[2] +
		a[3] *
		b[3] +
		a[4] *
		b[4] +
		a[5] *
		b[5]

	private fun quadForm6(u: DoubleArray, gMat: DoubleArray): Double {
		var total = 0.0
		for (r in 0 until 6) {
			val rOff = r * 6
			var s = 0.0
			for (c in 0 until 6) s += gMat[rOff + c] * u[c]
			total += u[r] * s
		}
		return total
	}
}

internal class RaoEdgeNormalEq(
	val gMat: DoubleArray,
	val bVec: DoubleArray,
	val y2: Double,
	val inflRao: Double,
	val uOptOtpe: DoubleArray,
)

internal fun UnifiedCalibrationSolver.clampStrapRadial(
	v: DoubleArray,
	off: Int,
	maxRad: Double,
) {
	val rad = hypot(v[off], v[off + 2])
	if (rad > maxRad && rad > 1e-12) {
		val sr = maxRad / rad
		v[off] *= sr
		v[off + 2] *= sr
	}
}

internal fun UnifiedCalibrationSolver.projectStrapEdgeWarmStart(
	eIdx: Int,
	raw6: DoubleArray,
	bonesOut: DoubleArray,
): DoubleArray {
	// MAP already applies Bayesian shrinkage toward uEdgePrior (uNomPriors or anatCold),
	// so no second g6 blend or 15 cm midpoint deviation clamp is applied here.
	val lHpB = max(0.02, bonesOut[BONE_HIP])
	val lWaB = max(0.05, bonesOut[BONE_WAIST])
	val lChB = max(0.10, bonesOut[BONE_UPPER_CHEST] + bonesOut[BONE_CHEST])
	val lThB = max(0.10, bonesOut[BONE_UPPER_LEG])
	val lSnB = max(0.10, bonesOut[BONE_LOWER_LEG])
	val lUaB = max(0.10, bonesOut[BONE_UPPER_ARM])
	val arr6 = raw6.copyOf(6)

	val isChestEdge = (eIdx == 1) || (eIdx == IkDefaults.EDGE_HIP_CHEST_DIRECT)
	val maxRadP = when {
		isChestEdge -> 0.14
		eIdx == 2 || eIdx == 3 || eIdx == 6 || eIdx == 7 -> 0.295
		else -> 0.13
	}
	val maxRadC = when {
		isChestEdge -> 0.22
		eIdx == 4 || eIdx == 5 -> 0.11
		else -> 0.13
	}

	clampStrapRadial(arr6, 0, maxRadP)
	clampStrapRadial(arr6, 3, maxRadC)

	when (eIdx) {
		0 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, lHpB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lWaB, 0.02)
		}

		1 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, 0.95 * lWaB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lChB, -0.10 * lChB)
		}

		IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
			val lHpWa = max(0.05, lHpB + lWaB)
			val lWaCh = max(0.10, lWaB + lChB)
			arr6[1] = arr6[1].coerceIn(-0.02, min(0.42, 0.95 * lHpWa))
			arr6[4] = arr6[4].coerceIn(-min(0.42, 0.95 * lWaCh), -0.10 * lChB)
		}

		2, 3 -> {
			arr6[1] = arr6[1].coerceIn(-0.18, 0.10)
			arr6[4] = arr6[4].coerceIn(0.10 * lThB, 0.95 * lThB)
		}

		4, 5 -> {
			arr6[1] = arr6[1].coerceIn(-0.95 * lThB, -0.10 * lThB)
			arr6[4] = arr6[4].coerceIn(0.10 * lSnB, 0.95 * lSnB)
		}

		6, 7 -> {
			arr6[1] = arr6[1].coerceIn(-0.05, 0.95 * lChB)
			arr6[4] = arr6[4].coerceIn(0.10 * lUaB, 0.95 * lUaB)
		}
	}

	IkDefaults.clampVec3Norm(arr6, 0, 0.44)
	IkDefaults.clampVec3Norm(arr6, 3, 0.44)

	when {
		isChestEdge -> if (arr6[4] >= -1e-3) arr6[4] = -max(1e-2, 0.10 * lChB)

		eIdx == 2 || eIdx == 3 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lThB)

		eIdx == 4 || eIdx == 5 -> {
			if (arr6[1] >= -1e-3) arr6[1] = -max(1e-2, 0.10 * lThB)
			if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lSnB)
		}

		eIdx == 6 || eIdx == 7 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lUaB)
	}
	return arr6
}

internal fun UnifiedCalibrationSolver.buildEmptyStrapFitReport(
	strapGamma: DoubleArray? = null,
	minCompGamma: DoubleArray? = null,
): StrapPriorFitReport {
	val sg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (strapGamma != null) {
		System.arraycopy(strapGamma, 0, sg, 0, min(IkDefaults.TOTAL_EDGE_SLOTS, strapGamma.size))
	}
	val mcg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (minCompGamma != null) {
		System.arraycopy(minCompGamma, 0, mcg, 0, min(IkDefaults.TOTAL_EDGE_SLOTS, minCompGamma.size))
	}
	return StrapPriorFitReport(
		statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code },
		strapGamma = sg,
		minCompGamma = mcg,
		dEff = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsPrior = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsMap = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		duMaxM = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Score = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Crit = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		verifiedMask = 0,
		shiftedMask = 0,
		uResolved = emptyMap(),
	)
}

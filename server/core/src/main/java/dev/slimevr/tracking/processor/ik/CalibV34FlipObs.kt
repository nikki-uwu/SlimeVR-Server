package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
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
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_LOWER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_STRAP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.TORSO_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import java.util.Arrays
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 5 (Stage R11 + R12): 180-deg basin flip check & escape with P8 + w_S_unif
 * parity (R11), Band-2 4.2 Hz quiet-BCLS + Rao strap polish, and decoupled Fisher
 * observability / `PROVISIONAL_HOLD` export (R12).
 *
 * Strictly `-Xmx128M`-safe: R12 streams `strap_4_2hz` ONE anatomical edge (2 sensors)
 * at a time and releases both immediately; never allocates `DoubleArray(nGrid)` or
 * `FloatArray(nGrid * 9)`.
 */
internal object CalibV34FlipObs {

	private const val RAD2DEG = 180.0 / PI
	private const val DEG2RAD = PI / 180.0

	// R11 constants
	private const val DEFAULT_MAX_ESCAPES = 2
	private const val DEFAULT_DELTA_DEV_THRESH = 4.0
	private const val DEFAULT_CONFIRM_DEV_THRESH = 0.5
	private const val DY_OUTLIER_DEG = 45.0
	private const val TOP2_MIN_SEP_DEG = 15.0
	private const val R11_EXTRA_HEAP_BUDGET_BYTES = 6L * 1024L * 1024L
	private const val R11_PAR_MAX_NGRID = 25_000

	// R12 constants
	private const val EFF_CORR_TIME_S = 0.30
	private const val P8_TAU_EFF_S = 0.20
	private const val MIN_W_BAL_REL = 1e-3
	private const val DEFAULT_STRAP_SIGMA_MPS2 = 0.70

	private const val BCLS_QUIET_W_MIN = 0.50
	private const val BCLS_QUIET_K_FROB_MAX = 0.80
	private const val BCLS_MIN_QUIET_DT_S = 2.0
	private const val BCLS_RAW_FLOOR_FRAC = 0.35

	private const val SIGMA_LOCAL_THRESH_DEG = 18.0
	private const val SIGMA_GLOBAL_THRESH_DEG = 9.0
	private const val GAMMA_LOCAL_MIN = 0.35
	private const val RAO_Z_THRESH = 3.5
	private const val REF_MOUNT_SIGMA_RAD = 35.0 * DEG2RAD
	private const val REF_DROP_HEIGHT_M = 1.60
	private const val HIP_SOCKET_SYM_SIGMA_M = 0.015
	private const val HIP_SOCKET_MAX_Z_SIGMA_M = 0.080
	private const val HIP_SOCKET_MIN_DIAG_INFO = 100.0

	// Rao prior diagonal precision: (0.07 m, 0.20 m, 0.09 m) per node
	private val RAO_LAMBDA_PRIOR_DIAG = doubleArrayOf(
		1.0 / (0.07 * 0.07),
		1.0 / (0.20 * 0.20),
		1.0 / (0.09 * 0.09),
		1.0 / (0.07 * 0.07),
		1.0 / (0.20 * 0.20),
		1.0 / (0.09 * 0.09),
	)

	// Canonical connected subtree templates matching r11_flip_check.py _SUBTREE_SPECS
	private val SUBTREE_TEMPLATES: Array<Pair<String, IntArray>> = arrayOf(
		"hip+wa" to intArrayOf(IMU_HIP, IMU_WAIST),
		"wa+ch" to intArrayOf(IMU_WAIST, IMU_CHEST),
		"hip+wa+ch" to intArrayOf(IMU_HIP, IMU_WAIST, IMU_CHEST),
		"legL" to intArrayOf(IMU_L_TH, IMU_L_SH),
		"legR" to intArrayOf(IMU_R_TH, IMU_R_SH),
		"legs" to intArrayOf(IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH),
		"hip+legs" to intArrayOf(IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH),
		"wa+hip+legs" to intArrayOf(IMU_WAIST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH),
	)

	private val BODY_STRAP_EDGES: Array<IntArray> = arrayOf(
		intArrayOf(IMU_CHEST, IMU_WAIST),
		intArrayOf(IMU_WAIST, IMU_HIP),
		intArrayOf(IMU_CHEST, IMU_HIP),
		intArrayOf(IMU_HIP, IMU_L_TH),
		intArrayOf(IMU_HIP, IMU_R_TH),
		intArrayOf(IMU_L_TH, IMU_L_SH),
		intArrayOf(IMU_R_TH, IMU_R_SH),
	)

	private val ARM_STRAP_EDGES: Array<IntArray> = arrayOf(
		intArrayOf(IMU_CHEST, IMU_L_UA),
		intArrayOf(IMU_CHEST, IMU_R_UA),
	)

	// Perturbation variant codes
	private const val VAR_A = 0
	private const val VAR_B = 1
	private const val VAR_DY_KEEP = 2
	private const val VAR_DY_FLIP_A = 3
	private const val VAR_DY_FLIP_B = 4

	private const val KIND_Z2_FLIP = 0
	private const val KIND_TOP2_S1 = 1
	private const val KIND_DY_TRAP = 2

	internal class BodyCut(val name: String, val slots: IntArray)

	internal class PerturbedBodyState(
		val phiRad: DoubleArray,
		val dyRad: DoubleArray,
		val dxRad: DoubleArray,
		val dzRad: DoubleArray,
		val uRt: Array<DoubleArray>,
		val uB: Array<DoubleArray>,
	)

	private class BodyCandSpec(
		val kind: Int,
		val slots: IntArray,
		val variant: Int,
		val phiOverrideSlot: Int,
		val phiOverrideRad: Double,
		val resetDy: Boolean,
	)

	private class BodyCandRow(
		val kind: Int,
		val slots: IntArray,
		val deltaDevNorm: Double,
		val perturbed: PerturbedBodyState,
	)

	private class BodyScanResult(
		val baseDev: Double,
		val s2Eff: Double,
		val rows: List<BodyCandRow>,
	)

	private class ArmCandRow(
		val side: Int,
		val imuSlot: Int,
		val kind: Int,
		val deltaDevNorm: Double,
		val phiRad: Double,
		val dyRad: Double,
		val dxRad: Double,
		val dzRad: Double,
	)

	private class ArmScanResult(
		val baseDevs: DoubleArray,
		val s2Effs: DoubleArray,
		val rows: List<ArmCandRow>,
	)

	private class SlotTransform(
		val imuSlot: Int,
		val phiRad: Double,
		val rRight: DoubleArray,
		val rStand: DoubleArray,
		val mMat: DoubleArray, // R_stand^T * r_right (3x3)
		val driftMode: String,
		val knotT: DoubleArray,
		val driftCoeffs: DoubleArray,
		val driftActive: Boolean,
	)

	internal class SchurResult(val value: Double, val singular: Boolean)

	internal class BclsResult(val gEff: DoubleArray, val applied: Boolean)

	internal class ProvisionalHoldExport(
		val status: String,
		val psiBody0ExportRad: Double,
		val phiExportRad: DoubleArray,
		val rRightExport: Array<DoubleArray>,
	)

	// =========================================================================
	// Public Stage R11: 180-deg Basin Flip Check & Iterative Escape
	// =========================================================================

	fun runFlipCheck(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		armBand: CalibV34BandCopy?,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
	): CalibV34FlipResult {
		var curR8 = r8
		var curR9 = r9
		val escapedSlotSet = BooleanArray(NUM_IMU)
		var nEscapes = 0
		var nIter = 0

		var lastBodyScan: BodyScanResult? = null
		var lastArmScan: ArmScanResult? = null

		while (nIter < DEFAULT_MAX_ESCAPES) {
			val bodyScan = scanBodyCandidates(
				precond, polarity, regimes, balance, coarse, bodyBand, curR8, config, segmentMask,
			)
			lastBodyScan = bodyScan
			lastArmScan = null

			var bestBody: BodyCandRow? = null
			for (row in bodyScan.rows) {
				if (bestBody == null || row.deltaDevNorm < bestBody.deltaDevNorm) {
					bestBody = row
				}
			}
			val bestBodyGain = if (bestBody != null) -bestBody.deltaDevNorm else Double.NEGATIVE_INFINITY

			if (bestBody != null && bestBodyGain > DEFAULT_DELTA_DEV_THRESH) {
				val initBody = buildPerturbedBodyResult(curR8, bestBody.perturbed)
				val candR8 = CalibV34BodySolver.runBodyLegsSolve(
					precond = precond,
					polarity = polarity,
					regimes = regimes,
					balance = balance,
					coarse = coarse,
					bodyBand = bodyBand,
					config = config,
					segmentMask = segmentMask,
					initState = initBody,
					exportChannelResiduals = false,
				)
				val candStats = evalBodyDevWithP8(
					precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
					candR8, candR8.phiRad, candR8.dyRad, candR8.dxRad, candR8.dzRad, candR8.uRt,
				)
				val finalGain = (bodyScan.baseDev - candStats[0]) / bodyScan.s2Eff
				if (finalGain > DEFAULT_CONFIRM_DEV_THRESH) {
					curR8 = candR8
					if (armBand != null && (curR9.left.solved || curR9.right.solved)) {
						curR9 = CalibV34ArmSolver.runArmsSolve(
							precond = precond,
							polarity = polarity,
							regimes = regimes,
							balance = balance,
							r8 = curR8,
							armBand = armBand,
							config = config,
							segmentMask = segmentMask,
							initState = null,
						)
					}
					for (s in bestBody.slots) {
						if (s in 0 until NUM_IMU) escapedSlotSet[s] = true
					}
					nEscapes++
					lastBodyScan = null
					lastArmScan = null
					nIter++
					continue
				} else {
					break
				}
			}

			var armAccepted = false
			if (armBand != null && (curR9.left.solved || curR9.right.solved)) {
				val armScan = scanArmCandidates(
					precond, polarity, regimes, balance, coarse, armBand, curR8, curR9, config, segmentMask,
				)
				lastArmScan = armScan
				var bestArm: ArmCandRow? = null
				for (row in armScan.rows) {
					if (bestArm == null || row.deltaDevNorm < bestArm.deltaDevNorm) {
						bestArm = row
					}
				}
				val bestArmGain = if (bestArm != null) -bestArm.deltaDevNorm else Double.NEGATIVE_INFINITY
				if (bestArm != null && bestArmGain > DEFAULT_DELTA_DEV_THRESH) {
					val side = bestArm.side
					val baseArm = curR9.bySide(side)
					val seedArm = buildPerturbedArmResult(
						baseArm,
						bestArm.phiRad,
						bestArm.dyRad,
						bestArm.dxRad,
						bestArm.dzRad,
					)
					val initArms = if (side == 0) {
						CalibV34ArmsResult(seedArm, curR9.right)
					} else {
						CalibV34ArmsResult(curR9.left, seedArm)
					}
					val candR9 = CalibV34ArmSolver.runArmsSolve(
						precond = precond,
						polarity = polarity,
						regimes = regimes,
						balance = balance,
						r8 = curR8,
						armBand = armBand,
						config = config,
						segmentMask = segmentMask,
						initState = initArms,
					)
					val ca = candR9.bySide(side)
					if (ca.solved) {
						val cStats = CalibV34ArmSolver.evalArmStatsForR11(
							precond, polarity, regimes, balance, curR8, armBand, config, segmentMask,
							side, ca, ca.phiRad, ca.dyRad, ca.dxRad, ca.dzRad,
						)
						val fGain = (armScan.baseDevs[side] - cStats[0]) / armScan.s2Effs[side]
						if (fGain > DEFAULT_CONFIRM_DEV_THRESH) {
							curR9 = if (side == 0) {
								CalibV34ArmsResult(ca, curR9.right)
							} else {
								CalibV34ArmsResult(curR9.left, ca)
							}
							if (bestArm.imuSlot in 0 until NUM_IMU) escapedSlotSet[bestArm.imuSlot] = true
							nEscapes++
							lastBodyScan = null
							lastArmScan = null
							nIter++
							armAccepted = true
							continue
						}
					}
				}
			}
			if (!armAccepted) break
		}

		// Step 2: Final post-escape ambiguity audit (skip re-scan when nEscapes == 0!)
		val finalBodyScan = lastBodyScan ?: scanBodyCandidates(
			precond, polarity, regimes, balance, coarse, bodyBand, curR8, config, segmentMask,
		)
		val finalArmScan = lastArmScan ?: if (armBand != null && (curR9.left.solved || curR9.right.solved)) {
			scanArmCandidates(
				precond, polarity, regimes, balance, coarse, armBand, curR8, curR9, config, segmentMask,
			)
		} else {
			ArmScanResult(DoubleArray(2), DoubleArray(2) { 1.0 }, emptyList())
		}

		val minFlipDelta = DoubleArray(NUM_IMU) { Double.POSITIVE_INFINITY }
		for (row in finalBodyScan.rows) {
			if (row.kind != KIND_Z2_FLIP && row.kind != KIND_TOP2_S1) continue
			for (s in row.slots) {
				if (s in 0 until NUM_IMU && row.deltaDevNorm < minFlipDelta[s]) {
					minFlipDelta[s] = row.deltaDevNorm
				}
			}
		}
		for (row in finalArmScan.rows) {
			if (row.kind != KIND_Z2_FLIP && row.kind != KIND_TOP2_S1) continue
			val s = row.imuSlot
			if (s in 0 until NUM_IMU && row.deltaDevNorm < minFlipDelta[s]) {
				minFlipDelta[s] = row.deltaDevNorm
			}
		}

		val flexOk = computeFlexionPolarityOk(precond, regimes, balance, curR8, curR9, segmentMask)

		val ambList = ArrayList<Int>(NUM_IMU)
		for (s in curR8.activeImus) {
			val md = minFlipDelta[s]
			if (!md.isFinite() || md < DEFAULT_DELTA_DEV_THRESH || !flexOk[s]) {
				ambList.add(s)
			}
		}
		for (side in 0..1) {
			val a = curR9.bySide(side)
			if (a.solved) {
				val s = a.imuSlot
				val md = minFlipDelta[s]
				if (!md.isFinite() || md < DEFAULT_DELTA_DEV_THRESH || !flexOk[s]) {
					if (!ambList.contains(s)) ambList.add(s)
				}
			}
		}

		val escList = ArrayList<Int>(NUM_IMU)
		for (s in 0 until NUM_IMU) {
			if (escapedSlotSet[s]) escList.add(s)
		}

		return CalibV34FlipResult(
			nEscapes = nEscapes,
			escapedSlots = escList.toIntArray(),
			z2AmbiguousSlots = ambList.toIntArray(),
			r8Out = curR8,
			r9Out = curR9,
		)
	}

	// =========================================================================
	// Public Stage R12: Band-2 4.2 Hz Strap Polish & Decoupled Fisher Export
	// =========================================================================

	fun runStrapOffsetsAndObs(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy?,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		r11: CalibV34FlipResult?,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
		r10: CalibV34RejectResult? = null,
	): CalibV34ObsResult {
		// 1. Compute body Hessian first (using passed bodyBand, or a temporary one released before 4.2 Hz streaming)
		val bh = computeBodyHessianSafe(
			precond, polarity, regimes, balance, coarse, bodyBand, r8, config, segmentMask,
		)

		// 2. Inject exact P8 6x6 dynamic Fisher matrix embedded via right-tangent Jacobian
		// Scale by obsDyn^2 so under-excited captures smoothly attenuate toward zero.
		val nP = bh.nParams
		val hDataWork = bh.hData.copyOf()
		val hDynWork = bh.hDynOnly.copyOf()
		val scaleTau = P8_TAU_EFF_S / EFF_CORR_TIME_S
		for (side in 0..1) {
			val pr = CalibV34LegP8.evalDynamicPair(
				precond,
				regimes,
				balance,
				segmentMask,
				r8,
				side,
				computeHessian = true,
			)
			val hDyn = pr.hDyn6x6
			val obsDyn = pr.obsDyn.coerceIn(0.0, 1.0)
			if (pr.available && obsDyn > 1e-6 && hDyn != null && hDyn.size == 36) {
				val obsScale = computeP8ObsScale(obsDyn)
				val th = if (side == 0) IMU_L_TH else IMU_R_TH
				val sh = if (side == 0) IMU_L_SH else IMU_R_SH
				embedP8HessianInPlace(
					nParams = nP,
					hTargetA = hDataWork,
					hTargetB = hDynWork,
					hDyn6x6 = hDyn,
					scale = scaleTau * obsScale,
					psi0Idx = bh.psi0Idx,
					thPhiCol = bh.phiColByImu[th],
					thDyCol = bh.dyColByImu[th],
					thDxzCol = bh.dxzColByImu[th],
					thDxRad = r8.dxRad[th],
					thDzRad = r8.dzRad[th],
					shPhiCol = bh.phiColByImu[sh],
					shDyCol = bh.dyColByImu[sh],
					shDxzCol = bh.dxzColByImu[sh],
					shDxRad = r8.dxRad[sh],
					shDzRad = r8.dzRad[sh],
				)
			}
		}

		// 3. Build Z2 ambiguity and end-of-capture staleness lookups from R11/R10
		val z2Ambig = BooleanArray(NUM_IMU)
		if (r11 != null) {
			for (s in r11.z2AmbiguousSlots) {
				if (s in 0 until NUM_IMU) z2Ambig[s] = true
			}
		}
		val staleMap = BooleanArray(NUM_IMU)
		if (r10 != null) {
			val src = r10.attachmentStaleAtEnd
			val lim = min(NUM_IMU, src.size)
			for (s in 0 until lim) staleMap[s] = src[s]
		}
		val slipWarnings = r10?.slipWarnings?.toList() ?: emptyList()

		// 4. Local S2S observability per body IMU + symmetric arms
		// Consume per-side CHEST yaw Fisher from R9 (when populated by ArmSolver) and
		// conditional bilateral hip-socket yaw Fisher from R8 (when uHipLThCol/uHipRThCol
		// are populated by BodySolver).
		val r9ChestYawInfoTotal =
			(if (!polarity.quarantined[IMU_L_UA] && r9.left.solved && r9.left.r9ChestYawInfo.isFinite() && r9.left.r9ChestYawInfo > 0.0) r9.left.r9ChestYawInfo else 0.0) +
				(if (!polarity.quarantined[IMU_R_UA] && r9.right.solved && r9.right.r9ChestYawInfo.isFinite() && r9.right.r9ChestYawInfo > 0.0) r9.right.r9ChestYawInfo else 0.0)
		val hipSocketYawInfo = computeHipSocketLocalYawInfo(bh, r8, bh.uHipLThCol, bh.uHipRThCol)

		val localSigmaDeg = DoubleArray(NUM_IMU) { 999.0 }
		val localGamma = DoubleArray(NUM_IMU) { 0.0 }
		val localObs = BooleanArray(NUM_IMU) { false }
		val varRef = REF_MOUNT_SIGMA_RAD * REF_MOUNT_SIGMA_RAD
		val subLower = balance.subsystems[SUBSYS_LOWER]
		val hasLowerObs = subLower.available && subLower.sumWS > 0.0
		val qL = DoubleArray(nP)

		for (s in bh.activeImus) {
			val phiCol = bh.phiColByImu[s]
			val dyCol = bh.dyColByImu[s]
			if (phiCol < 0 || dyCol < 0 || bh.psi0Idx < 0) continue
			qL.fill(0.0)
			qL[phiCol] = 1.0
			qL[bh.psi0Idx] = -1.0
			qL[dyCol] = -1.0
			val res = schurQueryVariance(nP, hDataWork, qL, bh.pinnedMask, ridge = 1e-7)
			var varL = res.value
			if (s == IMU_CHEST && r9ChestYawInfoTotal > 1e-12) {
				val infoR8 = if (varL.isFinite() && varL > 1e-18) 1.0 / varL else 0.0
				varL = 1.0 / (infoR8 + r9ChestYawInfoTotal)
			} else if (s == IMU_HIP && hipSocketYawInfo > 1e-12) {
				val infoR8 = if (varL.isFinite() && varL > 1e-18) 1.0 / varL else 0.0
				varL = 1.0 / (infoR8 + hipSocketYawInfo)
			}
			val sigDeg = if (varL.isFinite()) sqrt(max(0.0, varL)) * RAD2DEG else 999.0
			val gamma = if (varL.isFinite()) (1.0 - min(varL, varRef) / varRef).coerceIn(0.0, 1.0) else 0.0
			localSigmaDeg[s] = sigDeg
			localGamma[s] = gamma
			localObs[s] = (sigDeg <= SIGMA_LOCAL_THRESH_DEG) &&
				(gamma >= GAMMA_LOCAL_MIN) &&
				!z2Ambig[s] &&
				!staleMap[s] &&
				hasLowerObs
		}

		for (side in 0..1) {
			val arm = r9.bySide(side)
			if (!arm.solved) continue
			val s = arm.imuSlot
			if (polarity.quarantined[s]) continue
			var sigDeg = 999.0
			var gamma = 0.0
			val hPose = arm.hPoseFlat
			if (hPose != null && hPose.isNotEmpty()) {
				val p = sqrt(hPose.size.toDouble()).roundToInt()
				if (p * p == hPose.size && p >= 1) {
					val infoRes = schurScalarInfo(p, hPose, 0, pinnedMask = null, ridge = 1e-7)
					if (infoRes.value > 1e-12 && infoRes.value.isFinite()) {
						val varPhi = 1.0 / infoRes.value
						sigDeg = sqrt(varPhi) * RAD2DEG
						gamma = (1.0 - min(varPhi, varRef) / varRef).coerceIn(0.0, 1.0)
					}
				}
			} else if (arm.localSigmaDeg.isFinite() && arm.localSigmaDeg > 0.0) {
				sigDeg = arm.localSigmaDeg
				gamma = arm.localGamma.coerceIn(0.0, 1.0)
			}
			localSigmaDeg[s] = sigDeg
			localGamma[s] = gamma
			localObs[s] = (sigDeg <= SIGMA_LOCAL_THRESH_DEG) &&
				(gamma >= GAMMA_LOCAL_MIN) &&
				!z2Ambig[s] &&
				!staleMap[s]
		}

		var localObsCount = 0
		for (s in 0 until NUM_IMU) {
			if (localObs[s]) localObsCount++
		}

		// 5. Global body-to-room yaw observability freezing BOTH static mount blocks (dy | dxz)
		val pinGlobal = bh.pinnedMask.copyOf()
		for (s in bh.activeImus) {
			val dyCol = bh.dyColByImu[s]
			if (dyCol in 0 until nP) pinGlobal[dyCol] = true
			val dxzCol = bh.dxzColByImu[s]
			if (dxzCol in 0 until nP) pinGlobal[dxzCol] = true
			if (dxzCol + 1 in 0 until nP) pinGlobal[dxzCol + 1] = true
		}
		val gRes = schurScalarInfo(nP, hDynWork, bh.psi0Idx, pinGlobal, ridge = 1e-8)
		val sigmaGlobalDeg = if (gRes.value > 1e-12 && gRes.value.isFinite()) {
			sqrt(1.0 / gRes.value) * RAD2DEG
		} else {
			999.0
		}

		val globalRoomYawObs = coarse.globalExcited &&
			coarse.globalRoomYawObs &&
			r8.hcYawObs &&
			sigmaGlobalDeg.isFinite() &&
			sigmaGlobalDeg <= SIGMA_GLOBAL_THRESH_DEG &&
			!gRes.singular

		val anchorSource = r8.rStandAnchorSource
		val hmdYawStandRad = if (anchorSource == "stand_anchor_clean") {
			regimes.hmdYawStandCleanRad
		} else {
			regimes.hmdYawStandRad
		}
		val holdExport = applyProvisionalHoldExport(
			globalRoomYawObs = globalRoomYawObs,
			hmdYawStandRad = hmdYawStandRad,
			r8 = r8,
			r9 = r9,
		)

		// 6. Band-2 4.2 Hz strap polish (STRICTLY 1 edge = 2 sensors at a time!)
		val uBPolished = Array(NUM_IMU) { s -> r8.uB[s].copyOf() }
		if (r9.left.solved && !polarity.quarantined[IMU_L_UA]) {
			uBPolished[IMU_L_UA] = r9.left.uB.copyOf()
		}
		if (r9.right.solved && !polarity.quarantined[IMU_R_UA]) {
			uBPolished[IMU_R_UA] = r9.right.uB.copyOf()
		}
		val raoZ = DoubleArray(NUM_IMU) { Double.NaN }
		val strapWarmStart = LinkedHashMap<String, DoubleArray>()
		val edgeEqs = LinkedHashMap<String, CalibV34StrapEdgeEq>()
		val lockedLowerBodyEdges = LinkedHashSet<String>()
		val strapStatusByEdge = LinkedHashMap<String, String>()

		runBand2StrapPolishStreaming(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			r8 = r8,
			r9 = r9,
			config = config,
			segmentMask = segmentMask,
			outUBPolished = uBPolished,
			outRaoZ = raoZ,
			outWarmStart = strapWarmStart,
			outEdgeEqs = edgeEqs,
			outLockedLowerBodyEdges = lockedLowerBodyEdges,
			outStrapStatusByEdge = strapStatusByEdge,
		)

		// 7. Per-bone, eye-height, and floor read-only marginal Laplace uncertainty + gamma
		val bfStats = computeBoneAndFloorLaplaceStats(bh, hDataWork, r8, r9, config)

		return CalibV34ObsResult(
			uBPolished = uBPolished,
			raoZ = raoZ,
			localSigmaDeg = localSigmaDeg,
			localGamma = localGamma,
			localObs = localObs,
			localObsCount = localObsCount,
			sigmaGlobalDeg = sigmaGlobalDeg,
			globalHeadingStatus = holdExport.status,
			psiBody0ExportRad = holdExport.psiBody0ExportRad,
			phiExportRad = holdExport.phiExportRad,
			rRightExport = holdExport.rRightExport,
			tauLockedZero = precond.maxAbsOpticalTauS() < 1e-12,
			strapWarmStart = strapWarmStart,
			edgeEqs = edgeEqs,
			boneSigmaM = bfStats.boneSigmaM,
			boneGamma = bfStats.boneGamma,
			eyeHeightSigmaM = bfStats.eyeHeightSigmaM,
			eyeHeightGamma = bfStats.eyeHeightGamma,
			yFloorSigmaM = bfStats.yFloorSigmaM,
			zFloor = bfStats.zFloor,
			lockedLowerBodyEdges = lockedLowerBodyEdges,
			hipSocketYawInfo = hipSocketYawInfo,
			r9ChestYawInfoTotal = r9ChestYawInfoTotal,
			attachmentStaleAtEnd = staleMap,
			slipWarnings = slipWarnings,
			floorSensitivity = r8.floorSensitivity,
			deep25pSoleYCm = r8.deep25pSoleYCm,
			strapStatusByEdge = strapStatusByEdge,
		)
	}

	private class BoneFloorLaplaceStats(
		val boneSigmaM: DoubleArray,
		val boneGamma: DoubleArray,
		val eyeHeightSigmaM: Double,
		val eyeHeightGamma: Double,
		val yFloorSigmaM: Double,
		val zFloor: Double,
	)

	private fun computeBoneAndFloorLaplaceStats(
		bh: CalibV34BodyHessian,
		hDataWork: DoubleArray,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
	): BoneFloorLaplaceStats {
		val nP = bh.nParams
		val s2 = max(1.0, bh.s2Eff)
		val invS2 = 1.0 / s2
		val hPost = DoubleArray(nP * nP) { k -> hDataWork[k] * invS2 + bh.hPrior[k] }
		val q = DoubleArray(nP)
		val out2 = DoubleArray(2)

		val boneSigmaM: DoubleArray
		val boneGamma: DoubleArray
		val eyeHeightSigmaM: Double
		val eyeHeightGamma: Double

		val bs = bh.bonesStart
		val yFlIdx = bh.yFloorIdx
		if (bh.lockCalBones || bs < 0 || bs + 8 >= nP) {
			boneSigmaM = DoubleArray(NUM_BONES)
			boneGamma = DoubleArray(NUM_BONES) { 1.0 }
			eyeHeightSigmaM = 0.0
			eyeHeightGamma = 1.0
		} else {
			boneSigmaM = DoubleArray(NUM_BONES)
			boneGamma = DoubleArray(NUM_BONES)
			val pinFloorFree = bh.pinnedMask.copyOf()
			if (yFlIdx in 0 until nP) pinFloorFree[yFlIdx] = false

			// Block-decoupled independent-bone posterior Hessian for individual bone gamma:
			// preserves all hDataWork curvature and all non-bone priors (PT_COPL, dy, dxz,
			// drift, u), while replacing the coupled 10x10 bone ratio-prior subblock with
			// independent anatomical diagonal priors so observing thigh/spine never fabricates
			// high gamma on unexcited bones (e.g. vertical shins) via ratio-prior transfer.
			val hPostIndep = hPost.copyOf()
			val boneEnd = min(nP, bs + 10)
			for (a in bs until boneEnd) {
				val rowOff = a * nP
				for (b in 0 until nP) {
					val pv = bh.hPrior[rowOff + b]
					if (pv != 0.0) {
						hPostIndep[rowOff + b] -= pv
						if (b < bs || b >= boneEnd) {
							hPostIndep[b * nP + a] -= bh.hPrior[b * nP + a]
						}
					}
				}
			}
			val hRef = if (r8.eyeHeightM.isFinite()) r8.eyeHeightM.coerceIn(1.10, 2.10) else 1.65
			val sigBoneIndep = doubleArrayOf(
				0.08, // bs+0: HEAD
				0.015 * hRef, // bs+1: NECK
				0.042 * hRef, // bs+2: lSp
				0.018, // bs+3: dSp
				0.006 * hRef, // bs+4: HIP
				0.0095 * hRef, // bs+5: HIPS_WIDTH
				0.028 * hRef, // bs+6: UPPER_LEG
				0.028 * hRef * 0.875, // bs+7: lTi (tilting tibia segment)
				0.025 * (0.304 * hRef), // bs+8: hAk
				0.030, // bs+9: footShift
			)
			for (j in 0 until (boneEnd - bs)) {
				val sPrior = sigBoneIndep[j]
				val idx = bs + j
				hPostIndep[idx * nP + idx] += 1.0 / (sPrior * sPrior)
			}

			// 9 body bone linear functionals matching CalibV34BodySolver.unpackBones / extractBonesArray
			// (read-only marginals with yFloor unpinned so standing floor contact never fakes motion obs)
			q.fill(0.0)
			q[bs + 0] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, sigBoneIndep[0] * sigBoneIndep[0], out2)
			boneSigmaM[BONE_HEAD] = out2[0]
			boneGamma[BONE_HEAD] = out2[1]

			q.fill(0.0)
			q[bs + 1] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, sigBoneIndep[1] * sigBoneIndep[1], out2)
			boneSigmaM[BONE_NECK] = out2[0]
			boneGamma[BONE_NECK] = out2[1]

			q.fill(0.0)
			q[bs + 2] = 0.5 * 0.6154
			q[bs + 3] = 0.5
			val vPrCh = (0.5 * 0.6154 * sigBoneIndep[2]).let { it * it } + (0.5 * sigBoneIndep[3]).let { it * it }
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, vPrCh, out2)
			boneSigmaM[BONE_UPPER_CHEST] = out2[0]
			boneGamma[BONE_UPPER_CHEST] = out2[1]
			boneSigmaM[BONE_CHEST] = out2[0]
			boneGamma[BONE_CHEST] = out2[1]

			q.fill(0.0)
			q[bs + 2] = 0.3846
			q[bs + 3] = -1.0
			val vPrWa = (0.3846 * sigBoneIndep[2]).let { it * it } + sigBoneIndep[3] * sigBoneIndep[3]
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, vPrWa, out2)
			boneSigmaM[BONE_WAIST] = out2[0]
			boneGamma[BONE_WAIST] = out2[1]

			q.fill(0.0)
			q[bs + 4] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, sigBoneIndep[4] * sigBoneIndep[4], out2)
			boneSigmaM[BONE_HIP] = out2[0]
			boneGamma[BONE_HIP] = out2[1]

			q.fill(0.0)
			q[bs + 5] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, sigBoneIndep[5] * sigBoneIndep[5], out2)
			boneSigmaM[BONE_HIPS_WIDTH] = out2[0]
			boneGamma[BONE_HIPS_WIDTH] = out2[1]

			q.fill(0.0)
			q[bs + 6] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, q, sigBoneIndep[6] * sigBoneIndep[6], out2)
			boneSigmaM[BONE_UPPER_LEG] = out2[0]
			boneGamma[BONE_UPPER_LEG] = out2[1]

			// For LOWER_LEG gamma, query tilting tibia lTi (bs+7) directly since ankle height hAk (bs+8)
			// is collinear with unpinned yFloor in pure data; keep lTi + hAk for marginal boneSigmaM.
			val qTi = DoubleArray(nP)
			qTi[bs + 7] = 1.0
			q.fill(0.0)
			q[bs + 7] = 1.0
			q[bs + 8] = 1.0
			queryBoneObsIndep(nP, hPost, hPostIndep, pinFloorFree, q, qTi, sigBoneIndep[7] * sigBoneIndep[7], out2)
			boneSigmaM[BONE_LOWER_LEG] = out2[0]
			boneGamma[BONE_LOWER_LEG] = out2[1]

			// Eye height = NECK + lSp + HIP + UPPER_LEG + lTi + hAnk
			q.fill(0.0)
			q[bs + 1] = 1.0
			q[bs + 2] = 1.0
			q[bs + 4] = 1.0
			q[bs + 6] = 1.0
			q[bs + 7] = 1.0
			q[bs + 8] = 1.0
			queryBoneObs(nP, hPost, bh.hPrior, bh.pinnedMask, pinFloorFree, q, out2)
			eyeHeightSigmaM = out2[0]
			eyeHeightGamma = out2[1]

			if (r9.left.solved || r9.right.solved) {
				boneSigmaM[BONE_SHOULDERS_WIDTH] = 0.220 * eyeHeightSigmaM
				boneGamma[BONE_SHOULDERS_WIDTH] = eyeHeightGamma
				boneSigmaM[BONE_SHOULDERS_DISTANCE] = 0.052 * eyeHeightSigmaM
				boneGamma[BONE_SHOULDERS_DISTANCE] = eyeHeightGamma
				boneSigmaM[BONE_UPPER_ARM] = 0.168 * eyeHeightSigmaM
				boneGamma[BONE_UPPER_ARM] = eyeHeightGamma
				boneSigmaM[BONE_LOWER_ARM] = 0.158 * eyeHeightSigmaM
				boneGamma[BONE_LOWER_ARM] = eyeHeightGamma
			} else {
				boneSigmaM[BONE_SHOULDERS_WIDTH] = 0.035
				boneGamma[BONE_SHOULDERS_WIDTH] = 0.0
				boneSigmaM[BONE_SHOULDERS_DISTANCE] = 0.025
				boneGamma[BONE_SHOULDERS_DISTANCE] = 0.0
				boneSigmaM[BONE_UPPER_ARM] = 0.045
				boneGamma[BONE_UPPER_ARM] = 0.0
				boneSigmaM[BONE_LOWER_ARM] = 0.040
				boneGamma[BONE_LOWER_ARM] = 0.0
			}
		}

		var yFloorSigmaM = 0.70
		var zFloor = 0.0
		if (yFlIdx in 0 until nP) {
			val pinForFloor = bh.pinnedMask.copyOf()
			pinForFloor[yFlIdx] = false
			q.fill(0.0)
			q[yFlIdx] = 1.0
			val flRes = schurQueryVariance(nP, hPost, q, pinForFloor, ridge = 1e-8)
			if (flRes.value.isFinite() && flRes.value >= 0.0) {
				yFloorSigmaM = sqrt(flRes.value)
			}
			if (r8.rawYFloorM.isFinite()) {
				zFloor = abs(r8.rawYFloorM - config.yFloorHintM) / max(yFloorSigmaM, 1e-4)
			}
		}

		return BoneFloorLaplaceStats(
			boneSigmaM = boneSigmaM,
			boneGamma = boneGamma,
			eyeHeightSigmaM = eyeHeightSigmaM,
			eyeHeightGamma = eyeHeightGamma,
			yFloorSigmaM = yFloorSigmaM,
			zFloor = zFloor,
		)
	}

	private fun queryBoneObsIndep(
		nP: Int,
		hPost: DoubleArray,
		hPostIndep: DoubleArray,
		pinnedMask: BooleanArray,
		qSig: DoubleArray,
		qGam: DoubleArray,
		vPriorIndep: Double,
		outSigGamma2: DoubleArray,
	) {
		val vPost = schurQueryVariance(nP, hPost, qSig, pinnedMask, ridge = 1e-8).value
		val sig = when {
			vPost.isFinite() && vPost >= 0.0 -> sqrt(vPost)
			vPriorIndep.isFinite() && vPriorIndep >= 0.0 -> sqrt(vPriorIndep)
			else -> 0.10
		}
		val vInd = schurQueryVariance(nP, hPostIndep, qGam, pinnedMask, ridge = 1e-8).value
		val gam = if (vInd.isFinite() && vPriorIndep > 1e-12) {
			(1.0 - min(max(vInd, 0.0), vPriorIndep) / vPriorIndep).coerceIn(0.0, 1.0)
		} else {
			0.0
		}
		outSigGamma2[0] = sig
		outSigGamma2[1] = gam
	}

	private fun queryBoneObs(
		nP: Int,
		hPost: DoubleArray,
		hPrior: DoubleArray,
		pinnedPost: BooleanArray,
		pinPrior: BooleanArray,
		qBuf: DoubleArray,
		outSigGamma2: DoubleArray,
	) {
		val vPost = schurQueryVariance(nP, hPost, qBuf, pinnedPost, ridge = 1e-8).value
		val vPrior = schurQueryVariance(nP, hPrior, qBuf, pinPrior, ridge = 1e-8).value
		val sig = when {
			vPost.isFinite() && vPost >= 0.0 -> sqrt(vPost)
			vPrior.isFinite() && vPrior >= 0.0 -> sqrt(vPrior)
			else -> 0.10
		}
		val gam = if (vPost.isFinite() && vPrior.isFinite() && vPrior > 1e-12) {
			(1.0 - min(max(vPost, 0.0), vPrior) / vPrior).coerceIn(0.0, 1.0)
		} else {
			0.0
		}
		outSigGamma2[0] = sig
		outSigGamma2[1] = gam
	}

	// =========================================================================
	// R11 Helpers: Body/Arm Scans, Perturbations, and Flexion Polarity
	// =========================================================================

	internal fun buildBodyCuts(activeImus: IntArray): List<BodyCut> {
		val activeMask = BooleanArray(NUM_IMU)
		for (s in activeImus) {
			if (s in 0 until NUM_IMU) activeMask[s] = true
		}
		val cuts = ArrayList<BodyCut>()
		val seenBitmasks = ArrayList<Int>()

		// (a) Single active body slots
		for (s in activeImus) {
			val bit = 1 shl s
			if (!seenBitmasks.contains(bit)) {
				seenBitmasks.add(bit)
				cuts.add(BodyCut("single:${IMU_NAMES[s]}", intArrayOf(s)))
			}
		}

		// (b) Connected subtrees present on capture (deduplicated)
		for ((name, members) in SUBTREE_TEMPLATES) {
			var count = 0
			var bit = 0
			for (s in members) {
				if (activeMask[s]) {
					count++
					bit = bit or (1 shl s)
				}
			}
			if (count < 2 || seenBitmasks.contains(bit)) continue
			val present = IntArray(count)
			var k = 0
			for (s in members) {
				if (activeMask[s]) present[k++] = s
			}
			seenBitmasks.add(bit)
			cuts.add(BodyCut("sub:$name", present))
		}

		// (c) Full-body cut (bodyMask = all active body slots together)
		if (activeImus.size >= 2) {
			var allBit = 0
			for (s in activeImus) allBit = allBit or (1 shl s)
			val existingIdx = seenBitmasks.indexOf(allBit)
			if (existingIdx < 0) {
				seenBitmasks.add(allBit)
				cuts.add(BodyCut("bodyMask", activeImus.copyOf()))
			} else {
				cuts[existingIdx] = BodyCut("bodyMask", cuts[existingIdx].slots)
			}
		}
		return cuts
	}

	internal fun perturbBodyState(
		r8: CalibV34BodyResult,
		slots: IntArray,
		variant: Int,
		phiOverrideSlot: Int = -1,
		phiOverrideRad: Double = 0.0,
		resetDy: Boolean = false,
	): PerturbedBodyState {
		val phi = r8.phiRad.copyOf()
		val dy = r8.dyRad.copyOf()
		val dx = r8.dxRad.copyOf()
		val dz = r8.dzRad.copyOf()
		val uRt = Array(NUM_IMU) { s -> r8.uRt[s].copyOf() }
		val uB = Array(NUM_IMU) { s -> r8.uB[s].copyOf() }

		val rY = DoubleArray(9)
		val rTilt = DoubleArray(9)
		val rRight = DoubleArray(9)

		for (s in slots) {
			if (s !in 0 until NUM_IMU) continue
			val phiOld = r8.phiRad[s]
			val phiNew = when {
				phiOverrideSlot == s -> IkMath.wrapRad(phiOverrideRad)
				variant == VAR_DY_KEEP -> phiOld
				else -> IkMath.wrapRad(phiOld + PI)
			}
			val dphi = IkMath.wrapRad(phiNew - phiOld)
			phi[s] = phiNew
			if (resetDy) dy[s] = 0.0

			if (variant == VAR_A || variant == VAR_DY_FLIP_A) {
				val c = cos(dphi)
				val sn = sin(dphi)
				val ox = r8.dxRad[s]
				val oz = r8.dzRad[s]
				dx[s] = (c * ox + sn * oz).coerceIn(-0.45, 0.45)
				dz[s] = (-sn * ox + c * oz).coerceIn(-0.45, 0.45)
			}

			if (variant != VAR_DY_KEEP && abs(dphi) > 1e-9) {
				val c = cos(dphi)
				val sn = sin(dphi)
				val ux = r8.uB[s][0]
				val uz = r8.uB[s][2]
				uB[s][0] = c * ux + sn * uz
				uB[s][2] = -sn * ux + c * uz
			}

			// Recompute sensor-frame u_rt = r_right_new @ u_b_new
			IkMath.rotYMat3(r8.psiBody0Rad + dy[s] - phi[s], rY, 0)
			IkMath.so3Exp(dx[s], 0.0, dz[s], rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rRight, 0)
			IkMath.mat3MulVec(rRight, 0, uB[s][0], uB[s][1], uB[s][2], uRt[s], 0)
		}
		return PerturbedBodyState(phi, dy, dx, dz, uRt, uB)
	}

	private fun estimateR8NumParams(r8: CalibV34BodyResult): Int {
		val kImu = r8.activeImus.size
		if (kImu == 0) return 1
		val activeMask = BooleanArray(NUM_IMU)
		for (s in r8.activeImus) activeMask[s] = true
		val hasWaist = activeMask[IMU_WAIST]
		val nFreeK = r8.driftCoeffs[r8.activeImus[0]].size
		val nBones = if (r8.mode == "fts") 10 else 0
		val nScalar = 2 + if (!hasWaist) 1 else 0
		val nAngle = 4 * kImu
		var nU = if (activeMask[IMU_CHEST]) 3 else 0
		for (e in BODY_STRAP_EDGES) {
			if (e[0] == IMU_CHEST && e[1] == IMU_HIP && hasWaist) continue
			if (activeMask[e[0]] && activeMask[e[1]]) nU += 6
		}
		return nBones + nScalar + nAngle + nU + kImu * nFreeK
	}

	private fun evalBodyDevWithP8(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8Base: CalibV34BodyResult,
		phiRad: DoubleArray,
		dyRad: DoubleArray,
		dxRad: DoubleArray,
		dzRad: DoubleArray,
		uRt: Array<DoubleArray>,
		bodyCache: CalibV34BodySolver.R11BodyEvalCache? = null,
		p8FastCache: CalibV34LegP8.FastScanCache? = null,
		frozenScratch: CalibV34BodySolver.R11FrozenScratch? = null,
	): DoubleArray {
		val stats = if (bodyCache != null) {
			CalibV34BodySolver.evalBodyStatsForR11Cached(
				bodyCache,
				r8Base,
				phiRad,
				dyRad,
				dxRad,
				dzRad,
				uRt,
				frozenScratch = frozenScratch,
			)
		} else {
			CalibV34BodySolver.evalBodyStatsForR11(
				precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
				r8Base, phiRad, dyRad, dxRad, dzRad, uRt,
			)
		}
		var dev = stats[0]
		var effN = stats[1]
		var rss = stats[2]

		if (p8FastCache != null) {
			val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
			val t0S = regimes.standAnchorIdx * dtS
			val driftEval: (Int, Double) -> Double = { imuSlot, tS ->
				CalibV34LegP8.evalDriftOnR8(r8Base, imuSlot, tS, t0S)
			}
			for (side in 0..1) {
				val pr = CalibV34LegP8.evalDynamicPairFast(
					p8FastCache,
					r8Base.psiBody0Rad,
					phiRad,
					dyRad,
					dxRad,
					dzRad,
					driftEval,
					side,
					computeHessian = false,
				)
				if (pr.available) {
					dev += pr.devR11C25
					rss += pr.rssR11
					effN += pr.effN
				}
			}
		} else {
			val r8Eval = if (phiRad === r8Base.phiRad &&
				dyRad === r8Base.dyRad &&
				dxRad === r8Base.dxRad &&
				dzRad === r8Base.dzRad
			) {
				r8Base
			} else {
				buildPerturbedBodyResult(r8Base, PerturbedBodyState(phiRad, dyRad, dxRad, dzRad, uRt, r8Base.uB))
			}

			for (side in 0..1) {
				val pr = CalibV34LegP8.evalDynamicPair(
					precond,
					regimes,
					balance,
					segmentMask,
					r8Eval,
					side,
					computeHessian = false,
				)
				if (pr.available) {
					dev += pr.devR11C25
					rss += pr.rssR11
					effN += pr.effN
				}
			}
		}

		val nP = estimateR8NumParams(r8Base)
		val dof = max(1.0, effN - nP.toDouble())
		val s2Eff = max(1.0, rss / dof)
		return doubleArrayOf(dev, s2Eff)
	}

	private fun buildBodyCandSpecs(
		coarse: CalibV34CoarseResult,
		r8: CalibV34BodyResult,
	): ArrayList<BodyCandSpec> {
		val specs = ArrayList<BodyCandSpec>(48)

		// 1. Z_2 flips over single slots, connected subtrees, and full bodyMask
		val cuts = buildBodyCuts(r8.activeImus)
		for (cut in cuts) {
			specs.add(BodyCandSpec(KIND_Z2_FLIP, cut.slots, VAR_A, -1, 0.0, false))
			specs.add(BodyCandSpec(KIND_Z2_FLIP, cut.slots, VAR_B, -1, 0.0, false))
		}

		// 2. Distinct secondary S^1 basins from R7 top2_basins
		for (s in r8.activeImus) {
			val altRad = extractTop2AltRad(coarse, s, r8.phiRad[s]) ?: continue
			val single = intArrayOf(s)
			specs.add(BodyCandSpec(KIND_TOP2_S1, single, VAR_A, s, altRad, false))
			specs.add(BodyCandSpec(KIND_TOP2_S1, single, VAR_B, s, altRad, false))
		}

		// 3. dy 180-deg trap rescue candidates for |dy_i| > 45 deg
		val dyVars = intArrayOf(VAR_DY_KEEP, VAR_DY_FLIP_A, VAR_DY_FLIP_B)
		for (s in r8.activeImus) {
			val dyDeg = abs(IkMath.wrapDeg(r8.dyRad[s] * RAD2DEG))
			if (dyDeg <= DY_OUTLIER_DEG) continue
			val single = intArrayOf(s)
			for (variant in dyVars) {
				specs.add(BodyCandSpec(KIND_DY_TRAP, single, variant, -1, 0.0, true))
			}
		}
		return specs
	}

	private fun evalOneBodyCand(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
		baseDev: Double,
		s2Eff: Double,
		bodyCache: CalibV34BodySolver.R11BodyEvalCache,
		p8FastCache: CalibV34LegP8.FastScanCache?,
		spec: BodyCandSpec,
		frozenScratch: CalibV34BodySolver.R11FrozenScratch?,
	): BodyCandRow {
		val pert = perturbBodyState(
			r8,
			spec.slots,
			spec.variant,
			phiOverrideSlot = spec.phiOverrideSlot,
			phiOverrideRad = spec.phiOverrideRad,
			resetDy = spec.resetDy,
		)
		val cStats = evalBodyDevWithP8(
			precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
			r8, pert.phiRad, pert.dyRad, pert.dxRad, pert.dzRad, pert.uRt,
			bodyCache = bodyCache,
			p8FastCache = p8FastCache,
			frozenScratch = frozenScratch,
		)
		return BodyCandRow(spec.kind, spec.slots, (cStats[0] - baseDev) / s2Eff, pert)
	}

	private fun scanBodyCandidates(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
	): BodyScanResult {
		val bodyCache = CalibV34BodySolver.buildR11BodyEvalCache(
			precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask, r8,
		)
		try {
			val p8FastCache = CalibV34LegP8.buildFastScanCache(
				precond,
				regimes,
				balance,
				segmentMask,
				r8.rStand,
			)
			val baseStats = evalBodyDevWithP8(
				precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
				r8, r8.phiRad, r8.dyRad, r8.dxRad, r8.dzRad, r8.uRt,
				bodyCache = bodyCache,
				p8FastCache = p8FastCache,
			)
			val baseDev = baseStats[0]
			val s2Eff = baseStats[1]
			val specs = buildBodyCandSpecs(coarse, r8)
			val nCands = specs.size
			val outRows = arrayOfNulls<BodyCandRow>(nCands)

			val perWorkerBytes = (bodyCache.ctx.mH.toLong() * 3L + bodyCache.ctx.mL.toLong()) *
				8L +
				14L *
				(precond.nGrid / 2L) *
				8L
			val extraWorkers = if (precond.nGrid > R11_PAR_MAX_NGRID || nCands <= 1) {
				0
			} else {
				min(3, (R11_EXTRA_HEAP_BUDGET_BYTES / max(perWorkerBytes, 1L)).toInt()).coerceAtLeast(0)
			}
			val nWorkers = min(1 + extraWorkers, min(CalibV34Parallel.maxConcurrency, nCands)).coerceAtLeast(1)

			if (nWorkers <= 1 || !CalibV34Parallel.parallelEnabled) {
				for (c in 0 until nCands) {
					checkCalculation()
					outRows[c] = evalOneBodyCand(
						precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
						r8, baseDev, s2Eff, bodyCache, p8FastCache, specs[c], null,
					)
				}
			} else {
				val nextIdx = AtomicInteger(0)
				CalibV34Parallel.runWorkers(nWorkers) { w, _ ->
					val scratch = if (w == 0) null else CalibV34BodySolver.createR11FrozenScratch(bodyCache)
					while (true) {
						checkCalculation()
						val c = nextIdx.getAndIncrement()
						if (c >= nCands) break
						outRows[c] = evalOneBodyCand(
							precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask,
							r8, baseDev, s2Eff, bodyCache, p8FastCache, specs[c], scratch,
						)
					}
				}
			}

			val rows = ArrayList<BodyCandRow>(nCands)
			for (c in 0 until nCands) {
				val row = outRows[c]
				if (row != null) rows.add(row)
			}
			return BodyScanResult(baseDev, s2Eff, rows)
		} finally {
			bodyCache.ctx.releaseSvfScratch()
		}
	}

	internal fun scanBodyCandidateDeltasForTest(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
	): DoubleArray {
		val res = scanBodyCandidates(precond, polarity, regimes, balance, coarse, bodyBand, r8, config, segmentMask)
		val out = DoubleArray(2 + res.rows.size)
		out[0] = res.baseDev
		out[1] = res.s2Eff
		for (i in res.rows.indices) out[2 + i] = res.rows[i].deltaDevNorm
		return out
	}

	private fun scanArmCandidates(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		armBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
	): ArmScanResult {
		val baseDevs = DoubleArray(2)
		val s2Effs = DoubleArray(2) { 1.0 }
		val rows = ArrayList<ArmCandRow>(16)

		for (side in 0..1) {
			val arm = r9.bySide(side)
			if (!arm.solved) continue
			val bStats = CalibV34ArmSolver.evalArmStatsForR11(
				precond, polarity, regimes, balance, r8, armBand, config, segmentMask,
				side, arm, arm.phiRad, arm.dyRad, arm.dxRad, arm.dzRad,
			)
			val nP = 7 + (if (arm.mode == "fts") 4 else 0) + arm.driftCoeffs.size
			val dof = max(1.0, bStats[1] - nP.toDouble())
			val bDev = bStats[0]
			val s2E = max(1.0, bStats[2] / dof)
			baseDevs[side] = bDev
			s2Effs[side] = s2E

			// Z_2 flip A/B
			for (v in 0..1) {
				val variant = if (v == 0) VAR_A else VAR_B
				evalAndAddArmCand(
					precond, polarity, regimes, balance, armBand, r8, arm, config, segmentMask,
					side, KIND_Z2_FLIP, variant, Double.NaN, false, bDev, s2E, rows,
				)
			}

			// Top-2 S^1 basin from R7
			val altRad = extractTop2AltRad(coarse, arm.imuSlot, arm.phiRad)
			if (altRad != null) {
				for (v in 0..1) {
					val variant = if (v == 0) VAR_A else VAR_B
					evalAndAddArmCand(
						precond, polarity, regimes, balance, armBand, r8, arm, config, segmentMask,
						side, KIND_TOP2_S1, variant, altRad, false, bDev, s2E, rows,
					)
				}
			}

			// dy outlier trap rescue
			if (abs(IkMath.wrapDeg(arm.dyRad * RAD2DEG)) > DY_OUTLIER_DEG) {
				val dyVars = intArrayOf(VAR_DY_KEEP, VAR_DY_FLIP_A, VAR_DY_FLIP_B)
				for (variant in dyVars) {
					evalAndAddArmCand(
						precond, polarity, regimes, balance, armBand, r8, arm, config, segmentMask,
						side, KIND_DY_TRAP, variant, Double.NaN, true, bDev, s2E, rows,
					)
				}
			}
		}
		return ArmScanResult(baseDevs, s2Effs, rows)
	}

	private fun evalAndAddArmCand(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		armBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		arm: CalibV34ArmSingleResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		side: Int,
		kind: Int,
		variant: Int,
		phiOverrideRad: Double,
		resetDy: Boolean,
		baseDev: Double,
		s2Eff: Double,
		outRows: MutableList<ArmCandRow>,
	) {
		val phiOld = arm.phiRad
		val phiNew = when {
			phiOverrideRad.isFinite() -> IkMath.wrapRad(phiOverrideRad)
			variant == VAR_DY_KEEP -> phiOld
			else -> IkMath.wrapRad(phiOld + PI)
		}
		val dphi = IkMath.wrapRad(phiNew - phiOld)
		val dyNew = if (resetDy) 0.0 else arm.dyRad
		var dxNew = arm.dxRad
		var dzNew = arm.dzRad
		if (variant == VAR_A || variant == VAR_DY_FLIP_A) {
			val c = cos(dphi)
			val sn = sin(dphi)
			dxNew = (c * arm.dxRad + sn * arm.dzRad).coerceIn(-0.20, 0.20)
			dzNew = (-sn * arm.dxRad + c * arm.dzRad).coerceIn(-0.20, 0.20)
		}
		val cStats = CalibV34ArmSolver.evalArmStatsForR11(
			precond, polarity, regimes, balance, r8, armBand, config, segmentMask,
			side, arm, phiNew, dyNew, dxNew, dzNew,
		)
		outRows.add(
			ArmCandRow(
				side = side,
				imuSlot = arm.imuSlot,
				kind = kind,
				deltaDevNorm = (cStats[0] - baseDev) / s2Eff,
				phiRad = phiNew,
				dyRad = dyNew,
				dxRad = dxNew,
				dzRad = dzNew,
			),
		)
	}

	private fun extractTop2AltRad(coarse: CalibV34CoarseResult, slot: Int, curPhiRad: Double): Double? {
		if (slot !in 0 until NUM_IMU || !coarse.hasTop2Alt[slot]) return null
		val altRaw = coarse.top2AltPhiRad[slot]
		if (!altRaw.isFinite()) return null
		val bestInit = coarse.phiInitRad[slot]
		if (abs(IkMath.wrapRad(altRaw - bestInit) * RAD2DEG) < TOP2_MIN_SEP_DEG) return null
		val alt = IkMath.wrapRad(altRaw)
		if (abs(IkMath.wrapRad(alt - curPhiRad) * RAD2DEG) < TOP2_MIN_SEP_DEG) return null
		return alt
	}

	private fun buildPerturbedBodyResult(
		base: CalibV34BodyResult,
		pert: PerturbedBodyState,
	): CalibV34BodyResult = CalibV34BodyResult(
		mode = base.mode,
		activeImus = base.activeImus,
		psiBody0Rad = base.psiBody0Rad,
		phiRad = pert.phiRad,
		dyRad = pert.dyRad,
		dxRad = pert.dxRad,
		dzRad = pert.dzRad,
		uRt = pert.uRt,
		uB = pert.uB,
		bonesM = base.bonesM,
		footShiftM = base.footShiftM,
		hAnkM = base.hAnkM,
		eyeHeightM = base.eyeHeightM,
		yFloorM = base.yFloorM,
		rawYFloorM = base.rawYFloorM,
		floorStatus = base.floorStatus,
		hcYawObs = base.hcYawObs,
		hcYawInfo = base.hcYawInfo,
		driftMode = base.driftMode,
		knotT = base.knotT,
		driftCoeffs = base.driftCoeffs,
		driftActive = base.driftActive,
		driftMaxSpanDeg = base.driftMaxSpanDeg,
		driftGateHRatio = base.driftGateHRatio,
		driftGateDc = base.driftGateDc,
		driftGateEstSpanDeg = base.driftGateEstSpanDeg,
		rStand = base.rStand,
		p8Result = base.p8Result,
		channelResiduals = base.channelResiduals,
		nfev = base.nfev,
		wallS = base.wallS,
		rStandI0 = base.rStandI0,
		rStandAnchorSource = base.rStandAnchorSource,
		rStandChestYawIdx = base.rStandChestYawIdx,
	)

	private fun buildPerturbedArmResult(
		base: CalibV34ArmSingleResult,
		phiRad: Double,
		dyRad: Double,
		dxRad: Double,
		dzRad: Double,
	): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
		side = base.side,
		imuSlot = base.imuSlot,
		solved = base.solved,
		mode = base.mode,
		reason = base.reason,
		phiRad = phiRad,
		dyRad = dyRad,
		dxRad = dxRad,
		dzRad = dzRad,
		uB = base.uB,
		uRt = base.uRt,
		lUaM = base.lUaM,
		kSta = base.kSta,
		dCtrlElbow = base.dCtrlElbow,
		driftMode = base.driftMode,
		knotT = base.knotT,
		driftCoeffs = base.driftCoeffs,
		driftActive = base.driftActive,
		driftMaxSpanDeg = base.driftMaxSpanDeg,
		chaFisherRatio = base.chaFisherRatio,
		chaDc = base.chaDc,
		el3dRmsM = base.el3dRmsM,
		condNumber = base.condNumber,
		svMin = base.svMin,
		ridgeGated = base.ridgeGated,
		localSigmaDeg = base.localSigmaDeg,
		localGamma = base.localGamma,
		hPoseFlat = base.hPoseFlat,
		nfev = base.nfev,
		wallS = base.wallS,
		shouldersWidthM = base.shouldersWidthM,
		shouldersDistanceM = base.shouldersDistanceM,
		endDriftRad = base.endDriftRad,
		usedVarproGrip = base.usedVarproGrip,
		bentElbowOk = base.bentElbowOk,
		nCleanGeom = base.nCleanGeom,
		armRmsM = base.armRmsM,
		available = base.available,
		forearmEvidence = base.forearmEvidence,
		rStandUaYawReferenceIdx = base.rStandUaYawReferenceIdx,
	)

	/**
	 * Anatomical flexion-polarity invariant across torso, thighs, ankles, and arms.
	 * Uses streaming mat3 evaluation and scalar `FloatArray` median buffers (zero `DoubleArray(nGrid)`).
	 */
	private fun computeFlexionPolarityOk(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
	): BooleanArray {
		val okOut = BooleanArray(NUM_IMU) { true }
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD] ?: return okOut
		if (!head.present || n < 15) return okOut

		val headMask = balance.bandMasks[BAND_GEOM][S_HEAD]
		val yStandRef = if (regimes.yStandM.isFinite()) regimes.yStandM else 1.6
		val nonSeated = regimes.nonSeatedCleanW ?: regimes.nonSeatedW
		val tauHLoc = r8.r8R1TauS
		val applyTauShift = abs(tauHLoc) >= 1e-12 && !precond.openvrPipeShifted && n >= 4
		val t0S = regimes.standAnchorIdx * DT_GRID

		val activeBody = BooleanArray(NUM_IMU)
		for (s in r8.activeImus) activeBody[s] = true

		val transforms = Array<SlotTransform?>(NUM_IMU) { s ->
			buildSlotTransform(r8, r9, regimes, s)
		}

		// Reusable scratch for medians (FloatArray <= 317 KiB even at 79,200 frames)
		val bufA = FloatArray(n)
		val bufB = FloatArray(n)
		val headWork = HeadPoseShiftScratch()
		if (applyTauShift) initHeadPoseShiftBounds(head, n, headWork)

		evalTorsoFlexionPolarity(
			precond, balance, head, headMask, nonSeated, activeBody, transforms,
			yStandRef, t0S, applyTauShift, tauHLoc, headWork, bufA, bufB, okOut,
		)
		evalThighFlexionPolarity(
			precond, balance, head, headMask, nonSeated, activeBody, transforms,
			yStandRef, t0S, applyTauShift, tauHLoc, headWork, bufA, bufB, okOut,
		)
		evalAnkleFlexionPolarity(
			precond, balance, head, headMask, nonSeated, activeBody, transforms,
			yStandRef, t0S, applyTauShift, tauHLoc, headWork, bufA, bufB, okOut,
		)
		evalArmFlexionPolarity(
			precond, balance, head, headMask, r8, r9, segmentMask, transforms,
			t0S, applyTauShift, tauHLoc, headWork, bufA, okOut,
		)
		return okOut
	}

	private class HeadPoseShiftScratch {
		var firstFinX: Int = -1
		var lastFinX: Int = -1
		var firstFinY: Int = -1
		var lastFinY: Int = -1
		var firstFinZ: Int = -1
		var lastFinZ: Int = -1
		var firstFinR: Int = -1
		var lastFinR: Int = -1
		var xOut: Double = Double.NaN
		var yOut: Double = Double.NaN
		var zOut: Double = Double.NaN
		val r0 = DoubleArray(9)
		val r1 = DoubleArray(9)
		val work9 = DoubleArray(9)
		val work3 = DoubleArray(3)
	}

	private fun initHeadPoseShiftBounds(head: CalibV34PrecondSensor, n: Int, ws: HeadPoseShiftScratch) {
		for (t in 0 until n) {
			if (head.vx[t].isFinite()) {
				if (ws.firstFinX < 0) ws.firstFinX = t
				ws.lastFinX = t
			}
			if (head.vy[t].isFinite()) {
				if (ws.firstFinY < 0) ws.firstFinY = t
				ws.lastFinY = t
			}
			if (head.vz[t].isFinite()) {
				if (ws.firstFinZ < 0) ws.firstFinZ = t
				ws.lastFinZ = t
			}
			val rqFin = head.qx[t].isFinite() &&
				head.qy[t].isFinite() &&
				head.qz[t].isFinite() &&
				head.qw[t].isFinite()
			if (rqFin) {
				if (ws.firstFinR < 0) ws.firstFinR = t
				ws.lastFinR = t
			}
		}
	}

	private fun interpFiniteScalarAt(
		arr: FloatArray,
		firstFin: Int,
		lastFin: Int,
		fQ: Double,
		tQ: Double,
	): Double {
		if (firstFin < 0 || lastFin <= firstFin) return Double.NaN
		val iLo = (fQ.toInt()).coerceIn(firstFin, lastFin)
		var lIdx = iLo
		while (lIdx > firstFin && !arr[lIdx].isFinite()) lIdx--
		var rIdx = if (iLo < lastFin) iLo + 1 else lastFin
		while (rIdx < lastFin && !arr[rIdx].isFinite()) rIdx++
		return if (rIdx <= lIdx) {
			arr[lIdx].toDouble()
		} else {
			val a = ((tQ - lIdx * DT_GRID) / ((rIdx - lIdx) * DT_GRID)).coerceIn(0.0, 1.0)
			arr[lIdx].toDouble() * (1.0 - a) + arr[rIdx].toDouble() * a
		}
	}

	private fun sampleShiftedHeadPoseAt(
		head: CalibV34PrecondSensor,
		headMask: ByteArray?,
		t: Int,
		n: Int,
		applyTauShift: Boolean,
		tauHLoc: Double,
		ws: HeadPoseShiftScratch,
		outR: DoubleArray,
	): Boolean {
		if (!isObsOk(headMask, head.flags, t)) return false
		if (!applyTauShift) {
			val y = head.vy[t].toDouble()
			if (!y.isFinite()) return false
			IkMath.quatToMat3(
				head.qx[t].toDouble(),
				head.qy[t].toDouble(),
				head.qz[t].toDouble(),
				head.qw[t].toDouble(),
				outR,
				0,
			)
			if (!outR[0].isFinite() || !outR[2].isFinite() || !outR[8].isFinite()) return false
			ws.xOut = head.vx[t].toDouble()
			ws.yOut = y
			ws.zOut = head.vz[t].toDouble()
			return true
		}
		val tQRaw = t * DT_GRID + tauHLoc
		val tMax = (n - 1) * DT_GRID
		if (tQRaw < -1e-9 || tQRaw > tMax + 1e-9) return false
		if (ws.firstFinY < 0 || ws.lastFinY <= ws.firstFinY) return false
		if (ws.firstFinR < 0 || ws.lastFinR <= ws.firstFinR) return false

		val tQ = tQRaw.coerceIn(0.0, tMax)
		val fQ = (tQ / DT_GRID).coerceIn(0.0, (n - 1).toDouble())

		// Linear interp head position (vx, vy, vz) across finite samples
		val yVal = interpFiniteScalarAt(head.vy, ws.firstFinY, ws.lastFinY, fQ, tQ)
		if (!yVal.isFinite()) return false
		val xVal = interpFiniteScalarAt(head.vx, ws.firstFinX, ws.lastFinX, fQ, tQ)
		val zVal = interpFiniteScalarAt(head.vz, ws.firstFinZ, ws.lastFinZ, fQ, tQ)

		// SO(3) slerp R_hmd across finite samples
		val iRLo = (fQ.toInt()).coerceIn(ws.firstFinR, ws.lastFinR)
		var lR = iRLo
		while (lR > ws.firstFinR &&
			!(head.qx[lR].isFinite() && head.qy[lR].isFinite() && head.qz[lR].isFinite() && head.qw[lR].isFinite())
		) {
			lR--
		}
		var rR = if (iRLo < ws.lastFinR) iRLo + 1 else ws.lastFinR
		while (rR < ws.lastFinR &&
			!(head.qx[rR].isFinite() && head.qy[rR].isFinite() && head.qz[rR].isFinite() && head.qw[rR].isFinite())
		) {
			rR++
		}
		IkMath.quatToMat3(
			head.qx[lR].toDouble(),
			head.qy[lR].toDouble(),
			head.qz[lR].toDouble(),
			head.qw[lR].toDouble(),
			ws.r0,
			0,
		)
		if (rR <= lR) {
			System.arraycopy(ws.r0, 0, outR, 0, 9)
		} else {
			IkMath.quatToMat3(
				head.qx[rR].toDouble(),
				head.qy[rR].toDouble(),
				head.qz[rR].toDouble(),
				head.qw[rR].toDouble(),
				ws.r1,
				0,
			)
			val a = ((tQ - lR * DT_GRID) / ((rR - lR) * DT_GRID)).coerceIn(0.0, 1.0)
			IkMath.slerpMat3(ws.r0, 0, ws.r1, 0, a, outR, 0, ws.work9, ws.work3)
		}
		if (!outR[0].isFinite() || !outR[2].isFinite() || !outR[8].isFinite()) return false
		ws.xOut = xVal
		ws.yOut = yVal
		ws.zOut = zVal
		return true
	}

	private fun evalTorsoFlexionPolarity(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		head: CalibV34PrecondSensor,
		headMask: ByteArray?,
		nonSeated: FloatArray,
		activeBody: BooleanArray,
		transforms: Array<SlotTransform?>,
		yStandRef: Double,
		t0S: Double,
		applyTauShift: Boolean,
		tauHLoc: Double,
		headWork: HeadPoseShiftScratch,
		bufA: FloatArray,
		bufB: FloatArray,
		okOut: BooleanArray,
	) {
		val n = precond.nGrid
		val sin12 = sin(12.0 * DEG2RAD)
		val rHmd = DoubleArray(9)
		val rA = DoubleArray(9)
		val rCh = DoubleArray(9)
		val rLTh = DoubleArray(9)
		val rRTh = DoubleArray(9)

		val chTr = transforms[IMU_CHEST]
		val chSens = precond.sensors[imuToSensor(IMU_CHEST)]
		val chMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_CHEST)]
		val lThTr = transforms[IMU_L_TH]
		val lThSens = precond.sensors[imuToSensor(IMU_L_TH)]
		val lThMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_L_TH)]
		val rThTr = transforms[IMU_R_TH]
		val rThSens = precond.sensors[imuToSensor(IMU_R_TH)]
		val rThMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_R_TH)]
		val hasHipCorrob = activeBody[IMU_CHEST] &&
			activeBody[IMU_L_TH] &&
			activeBody[IMU_R_TH] &&
			chTr != null &&
			chSens != null &&
			chSens.present &&
			lThTr != null &&
			lThSens != null &&
			lThSens.present &&
			rThTr != null &&
			rThSens != null &&
			rThSens.present

		for (s in TORSO_IMU_ORDER) {
			if (!activeBody[s]) continue
			val tr = transforms[s] ?: continue
			val sens = precond.sensors[imuToSensor(s)] ?: continue
			if (!sens.present) continue
			val sMask = balance.bandMasks[BAND_GEOM][imuToSensor(s)]
			var nExc = 0
			var nAl = 0
			for (t in 0 until n) {
				if (!isObsOk(sMask, sens.flags, t)) continue
				if (nonSeated[t] <= 0.3f) continue
				if (!sampleShiftedHeadPoseAt(head, headMask, t, n, applyTauShift, tauHLoc, headWork, rHmd)) continue
				val hfx = -rHmd[2]
				val hfz = -rHmd[8]
				val hfn = hypot(hfx, hfz)
				if (hfn <= 0.25) continue
				val uhx = hfx / hfn
				val uhz = hfz / hfn

				evalWorldRotAt(sens, tr, t, t0S, rA)
				val dropF = (yStandRef - headWork.yOut) / REF_DROP_HEIGHT_M
				if (dropF > 0.12) {
					if (s == IMU_HIP) {
						if (hasHipCorrob &&
							isObsOk(chMask, chSens!!.flags, t) &&
							isObsOk(lThMask, lThSens!!.flags, t) &&
							isObsOk(rThMask, rThSens!!.flags, t)
						) {
							evalWorldRotAt(chSens, chTr!!, t, t0S, rCh)
							// Alternative front from world vertical x chest-local right so HIP pitch stays invariant to HMD gaze
							val ax = rCh[6]
							val az = -rCh[0]
							val fn = hypot(ax, az)
							if (fn.isFinite() && fn > 0.25) {
								val fx = ax / fn
								val fz = az / fn
								val fwdProj = rA[1] * fx + rA[7] * fz
								if (fwdProj.isFinite() && abs(fwdProj) > sin12) {
									evalWorldRotAt(lThSens, lThTr!!, t, t0S, rLTh)
									evalWorldRotAt(rThSens, rThTr!!, t, t0S, rRTh)
									val pCh = rCh[1] * fx + rCh[7] * fz
									val pL = rLTh[1] * fx + rLTh[7] * fz
									val pR = rRTh[1] * fx + rRTh[7] * fz
									if (pCh.isFinite() &&
										pL.isFinite() &&
										pR.isFinite() &&
										pCh > sin12 &&
										(-pL) > sin12 &&
										(-pR) > sin12
									) {
										bufA[nExc++] = fwdProj.toFloat()
									}
								}
							}
						}
					} else {
						val fwdProj = rA[1] * uhx + rA[7] * uhz
						if (fwdProj.isFinite() && abs(fwdProj) > sin12) {
							bufA[nExc++] = fwdProj.toFloat()
						}
					}
				}
				val sfx = -rA[2]
				val sfz = -rA[8]
				val sfn = hypot(sfx, sfz)
				if (sfn > 0.25) {
					bufB[nAl++] = ((sfx / sfn) * uhx + (sfz / sfn) * uhz).toFloat()
				}
			}
			val pitchBad = nExc >= 15 && medianFloatInPlace(bufA, nExc) < -0.15
			val alignBad = nAl >= 30 && medianFloatInPlace(bufB, nAl) < -0.45
			okOut[s] = !(pitchBad || alignBad)
		}
	}

	private fun evalThighFlexionPolarity(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		head: CalibV34PrecondSensor,
		headMask: ByteArray?,
		nonSeated: FloatArray,
		activeBody: BooleanArray,
		transforms: Array<SlotTransform?>,
		yStandRef: Double,
		t0S: Double,
		applyTauShift: Boolean,
		tauHLoc: Double,
		headWork: HeadPoseShiftScratch,
		bufA: FloatArray,
		bufB: FloatArray,
		okOut: BooleanArray,
	) {
		val n = precond.nGrid
		val sin12 = sin(12.0 * DEG2RAD)
		val rHmd = DoubleArray(9)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val hipTr = transforms[IMU_HIP]
		val hipSens = precond.sensors[imuToSensor(IMU_HIP)]
		val hipMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_HIP)]
		val thighSlots = intArrayOf(IMU_L_TH, IMU_R_TH)
		for (s in thighSlots) {
			if (!activeBody[s]) continue
			val tr = transforms[s] ?: continue
			val sens = precond.sensors[imuToSensor(s)] ?: continue
			if (!sens.present) continue
			val sMask = balance.bandMasks[BAND_GEOM][imuToSensor(s)]
			var nHpBend = 0
			var nHmd = 0
			for (t in 0 until n) {
				if (!isObsOk(sMask, sens.flags, t)) continue
				if (nonSeated[t] <= 0.3f) continue
				if (!sampleShiftedHeadPoseAt(head, headMask, t, n, applyTauShift, tauHLoc, headWork, rHmd)) continue
				val hfx = -rHmd[2]
				val hfz = -rHmd[8]
				val hfn = hypot(hfx, hfz)
				if (hfn <= 0.25) continue
				val dropF = (yStandRef - headWork.yOut) / REF_DROP_HEIGHT_M
				evalWorldRotAt(sens, tr, t, t0S, rA)

				if (hipTr != null && hipSens != null && hipSens.present && isObsOk(hipMask, hipSens.flags, t)) {
					evalWorldRotAt(hipSens, hipTr, t, t0S, rB)
					val thHp = rA[1] * rB[2] + rA[4] * rB[5] + rA[7] * rB[8]
					if (dropF > 0.08 && abs(thHp) > sin12) {
						bufA[nHpBend++] = thHp.toFloat()
					}
				}
				val thHmd = rA[1] * (-hfx / hfn) + rA[7] * (-hfz / hfn)
				if (dropF > 0.12 && abs(thHmd) > sin12) {
					bufB[nHmd++] = thHmd.toFloat()
				}
			}
			val scHp = if (nHpBend >= 15) medianFloatInPlace(bufA, nHpBend) else Double.NaN
			val scHmd = if (nHmd >= 15) medianFloatInPlace(bufB, nHmd) else Double.NaN
			val badHp = nHpBend >= 15 && scHp < -0.15
			val badHmd = nHmd >= 15 && scHmd < -0.15
			okOut[s] = when {
				nHpBend >= 15 && nHmd >= 15 -> !(badHp || (badHmd && scHp < 0.15))
				nHpBend >= 15 -> !badHp
				nHmd >= 15 -> !badHmd
				else -> true
			}
		}
	}

	private fun evalAnkleFlexionPolarity(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		head: CalibV34PrecondSensor,
		headMask: ByteArray?,
		nonSeated: FloatArray,
		activeBody: BooleanArray,
		transforms: Array<SlotTransform?>,
		yStandRef: Double,
		t0S: Double,
		applyTauShift: Boolean,
		tauHLoc: Double,
		headWork: HeadPoseShiftScratch,
		bufA: FloatArray,
		bufB: FloatArray,
		okOut: BooleanArray,
	) {
		val n = precond.nGrid
		val sin12 = sin(12.0 * DEG2RAD)
		val cos18 = cos(18.0 * DEG2RAD)
		val cos35 = cos(35.0 * DEG2RAD)
		val rHmd = DoubleArray(9)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val anklePairs = arrayOf(intArrayOf(IMU_L_SH, IMU_L_TH), intArrayOf(IMU_R_SH, IMU_R_TH))
		for (pair in anklePairs) {
			val sh = pair[0]
			val th = pair[1]
			if (!activeBody[sh] || !activeBody[th]) continue
			val shTr = transforms[sh] ?: continue
			val thTr = transforms[th] ?: continue
			val shSens = precond.sensors[imuToSensor(sh)] ?: continue
			val thSens = precond.sensors[imuToSensor(th)] ?: continue
			if (!shSens.present || !thSens.present) continue
			val shMask = balance.bandMasks[BAND_GEOM][imuToSensor(sh)]
			val thMask = balance.bandMasks[BAND_GEOM][imuToSensor(th)]

			var nFlex = 0
			var nAny = 0
			for (t in 0 until n) {
				if (!isObsOk(shMask, shSens.flags, t) || !isObsOk(thMask, thSens.flags, t)) continue
				if (nonSeated[t] <= 0.3f) continue
				evalWorldRotAt(shSens, shTr, t, t0S, rA)
				evalWorldRotAt(thSens, thTr, t, t0S, rB)
				val knPost = -(rA[1] * rB[2] + rA[4] * rB[5] + rA[7] * rB[8])
				val cosKn = (rB[1] * rA[1] + rB[4] * rA[4] + rB[7] * rA[7]).coerceIn(-1.0, 1.0)
				val inSquat = sampleShiftedHeadPoseAt(head, headMask, t, n, applyTauShift, tauHLoc, headWork, rHmd) &&
					((yStandRef - headWork.yOut) / REF_DROP_HEIGHT_M) > 0.08
				val flexThresh = if (inSquat) cos18 else cos35
				if (cosKn < flexThresh) bufA[nFlex++] = knPost.toFloat()
				if (inSquat && abs(knPost) > sin12) bufB[nAny++] = knPost.toFloat()
			}
			val med = when {
				nFlex >= 15 -> medianFloatInPlace(bufA, nFlex)
				nAny >= 15 -> medianFloatInPlace(bufB, nAny)
				else -> Double.NaN
			}
			if (med.isFinite() && med < -0.15) okOut[sh] = false
		}
	}

	private fun evalArmFlexionPolarity(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		head: CalibV34PrecondSensor,
		headMask: ByteArray?,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		segmentMask: CalibV34SegmentMask,
		transforms: Array<SlotTransform?>,
		t0S: Double,
		applyTauShift: Boolean,
		tauHLoc: Double,
		headWork: HeadPoseShiftScratch,
		bufA: FloatArray,
		okOut: BooleanArray,
	) {
		val n = precond.nGrid
		val chTr = transforms[IMU_CHEST] ?: return
		val chSens = precond.sensors[imuToSensor(IMU_CHEST)] ?: return
		if (!chSens.present) return
		val chMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_CHEST)]
		val rHmd = DoubleArray(9)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)

		val lHead = r8.bonesM[BONE_HEAD]
		val lNeck = r8.bonesM[BONE_NECK]
		val wSh = r8.bonesM[BONE_SHOULDERS_WIDTH]
		val dSh = r8.bonesM[BONE_SHOULDERS_DISTANCE]
		for (side in 0..1) {
			val arm = r9.bySide(side)
			if (!arm.solved) continue
			val uaSlot = arm.imuSlot
			val uaTr = transforms[uaSlot] ?: continue
			val uaSens = precond.sensors[imuToSensor(uaSlot)] ?: continue
			val ctrlIdx = if (side == 0) S_L_CTRL else S_R_CTRL
			val ctrlSens = precond.sensors[ctrlIdx] ?: continue
			if (!uaSens.present || !ctrlSens.present) continue
			val uaMask = balance.bandMasks[BAND_GEOM][imuToSensor(uaSlot)]
			val ctrlMask = balance.bandMasks[BAND_GEOM][ctrlIdx]
			val segArm = segmentMask.get(if (side == 0) "ARM_L" else "ARM_R")
			val ctrlKeep = if (side == 0) precond.ctrlFaultKeepL else precond.ctrlFaultKeepR
			val sign = if (side == 0) -1.0 else 1.0
			val lUa = arm.lUaM
			var nBent = 0
			for (t in 0 until n) {
				if (!isObsOk(chMask, chSens.flags, t) ||
					!isObsOk(uaMask, uaSens.flags, t) ||
					!isObsOk(ctrlMask, ctrlSens.flags, t)
				) {
					continue
				}
				if (segArm != null && segArm.size == n && !segArm[t]) continue
				if (ctrlKeep != null && ctrlKeep.size == n && !ctrlKeep[t]) continue
				if (!sampleShiftedHeadPoseAt(head, headMask, t, n, applyTauShift, tauHLoc, headWork, rHmd)) continue
				evalWorldRotAt(chSens, chTr, t, t0S, rB)
				evalWorldRotAt(uaSens, uaTr, t, t0S, rA)
				if (!rA[1].isFinite() ||
					!rA[2].isFinite() ||
					!rA[4].isFinite() ||
					!rA[5].isFinite() ||
					!rA[7].isFinite() ||
					!rA[8].isFinite()
				) {
					continue
				}
				if (!headWork.xOut.isFinite() || !headWork.zOut.isFinite()) continue
				val pNeckX = headWork.xOut + lHead * rHmd[2] - lNeck * rHmd[1]
				val pNeckY = headWork.yOut + lHead * rHmd[5] - lNeck * rHmd[4]
				val pNeckZ = headWork.zOut + lHead * rHmd[8] - lNeck * rHmd[7]
				val pElX = pNeckX + 0.5 * sign * wSh * rB[0] - dSh * rB[1] - lUa * rA[1]
				val pElY = pNeckY + 0.5 * sign * wSh * rB[3] - dSh * rB[4] - lUa * rA[4]
				val pElZ = pNeckZ + 0.5 * sign * wSh * rB[6] - dSh * rB[7] - lUa * rA[7]
				val fx = ctrlSens.vx[t] - pElX
				val fy = ctrlSens.vy[t] - pElY
				val fz = ctrlSens.vz[t] - pElZ
				if (!fx.isFinite() || !fy.isFinite() || !fz.isFinite()) continue
				val fn = sqrt(fx * fx + fy * fy + fz * fz)
				if (!fn.isFinite() || fn <= 1e-6) continue
				val fhx = fx / fn
				val fhy = fy / fn
				val fhz = fz / fn
				val cosEl = (-(rA[1] * fhx + rA[4] * fhy + rA[7] * fhz)).coerceIn(-1.0, 1.0)
				val flexDeg = acos(cosEl) * RAD2DEG
				val fwdDot = -(rA[2] * fhx + rA[5] * fhy + rA[8] * fhz)
				if (flexDeg.isFinite() && fwdDot.isFinite() && flexDeg in 40.0..140.0) {
					bufA[nBent++] = fwdDot.toFloat()
				}
			}
			if (nBent >= 15 && medianFloatInPlace(bufA, nBent) < -0.15) {
				okOut[uaSlot] = false
			}
		}
	}

	// =========================================================================
	// R12 Part 1: Streaming 1-Edge-at-a-Time Band-2 4.2 Hz Strap Polish
	// =========================================================================

	/**
	 * Match Python `leg_mount_p8_adapter` / `r12_strap_offsets_obs.py`:
	 * `obs_dyn` is a 1-sigma observability amplitude in `[0, 1]`, so effective Fisher info
	 * scales as `obs_dyn^2`.
	 */
	internal fun computeP8ObsScale(obsDyn: Double): Double {
		val clipped = obsDyn.coerceIn(0.0, 1.0)
		return clipped * clipped
	}

	/**
	 * Mirror `calibration_bones.py:merged_bones` for Band-2 strap polish: keep calibrated
	 * Auto-Mount dimensions locked; in FTS aggregate solved arm bones (preferring good fits).
	 */
	internal fun mergeBonesForStrapPolish(
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
		polarity: CalibV34PolarityResult? = null,
	): DoubleArray {
		val bones = r8.bonesM.copyOf()
		val cal = config.calibratedBonesM
		if (cal != null && cal.size == bones.size) {
			for (i in bones.indices) {
				if (cal[i].isFinite()) bones[i] = cal[i]
			}
			return bones
		}
		val solved = ArrayList<CalibV34ArmSingleResult>(2)
		val leftQuar = polarity != null && polarity.quarantined[IMU_L_UA]
		val rightQuar = polarity != null && polarity.quarantined[IMU_R_UA]
		if (r9.left.solved && !leftQuar) solved.add(r9.left)
		if (r9.right.solved && !rightQuar) solved.add(r9.right)
		val good = ArrayList<CalibV34ArmSingleResult>(2)
		for (a in solved) {
			if (a.bentElbowOk && a.armRmsM.isFinite() && (a.armRmsM * 100.0) <= 5.0) {
				good.add(a)
			}
		}
		val use = if (good.isNotEmpty()) good else solved
		if (use.isEmpty()) return bones

		var sumUa = 0.0
		var okUa = true
		var sumSw = 0.0
		var okSw = true
		var sumSd = 0.0
		var okSd = true
		for (a in use) {
			if (a.lUaM.isFinite() && a.lUaM > 0.0) sumUa += a.lUaM else okUa = false
			if (a.shouldersWidthM.isFinite() && a.shouldersWidthM > 0.0) sumSw += a.shouldersWidthM else okSw = false
			if (a.shouldersDistanceM.isFinite() && a.shouldersDistanceM > 0.0) sumSd += a.shouldersDistanceM else okSd = false
		}
		val cnt = use.size.toDouble()
		if (okUa) bones[BONE_UPPER_ARM] = sumUa / cnt
		if (okSw) bones[BONE_SHOULDERS_WIDTH] = sumSw / cnt
		if (okSd) bones[BONE_SHOULDERS_DISTANCE] = sumSd / cnt

		val hy = config.handOffsetY
		val hz = config.handOffsetZ
		var sumLa = 0.0
		var nLa = 0
		for (a in use) {
			if (!a.usedVarproGrip || a.dCtrlElbow.size < 3) continue
			val gx = a.dCtrlElbow[0]
			val gy = a.dCtrlElbow[1]
			val gz = a.dCtrlElbow[2]
			val gn = sqrt(gx * gx + gy * gy + gz * gz)
			if (!gn.isFinite() || gn < 0.18 || gn > 0.55) continue
			val zOff = if (abs(gz) > 1e-6) (if (gz >= 0.0) hz else -hz) else 0.0
			val dy = gy - hy
			val dz = gz - zOff
			val len = sqrt(gx * gx + dy * dy + dz * dz).coerceIn(0.18, 0.40)
			sumLa += len
			nLa++
		}
		if (nLa > 0) bones[BONE_LOWER_ARM] = sumLa / nLa
		return bones
	}

	/**
	 * Conditional pinned bilateral hip-socket yaw Fisher info for HIP `local_s2s_obs` ONLY.
	 * Zero bleed into `hDynOnly` or `sigmaGlobalDeg`.
	 * Returns `0.0` when `(HIP, L_TH)` / `(HIP, R_TH)` u-column indices are not yet exposed
	 * on [CalibV34BodyHessian] (Track B dependency).
	 */
	internal fun computeHipSocketLocalYawInfo(
		bh: CalibV34BodyHessian,
		r8: CalibV34BodyResult,
		uHipLThCol: Int = -1,
		uHipRThCol: Int = -1,
		sigmaHipSymM: Double = HIP_SOCKET_SYM_SIGMA_M,
	): Double {
		if (uHipLThCol < 0 || uHipRThCol < 0) return 0.0
		val nP = bh.nParams
		val zL = uHipLThCol + 2
		val zR = uHipRThCol + 2
		if (zL >= nP || zR >= nP) return 0.0
		if (bh.activeImus.none { it == IMU_HIP }) return 0.0
		val hwM = r8.bonesM[BONE_HIPS_WIDTH]
		if (!hwM.isFinite() || hwM <= 0.05) return 0.0

		val pPhi = bh.pinnedMask.copyOf()
		for (s in bh.activeImus) {
			val phiCol = bh.phiColByImu[s]
			val dyCol = bh.dyColByImu[s]
			val dxzCol = bh.dxzColByImu[s]
			if (phiCol in 0 until nP) pPhi[phiCol] = true
			if (dyCol in 0 until nP) pPhi[dyCol] = true
			if (dxzCol in 0 until nP) pPhi[dxzCol] = true
			if (dxzCol + 1 in 0 until nP) pPhi[dxzCol + 1] = true
		}
		if (bh.psi0Idx in 0 until nP) pPhi[bh.psi0Idx] = true
		if (pPhi[zL] || pPhi[zR]) return 0.0

		val diagZL = bh.hDynOnly[zL * nP + zL]
		val diagZR = bh.hDynOnly[zR * nP + zR]
		if (diagZL < HIP_SOCKET_MIN_DIAG_INFO || diagZR < HIP_SOCKET_MIN_DIAG_INFO) return 0.0

		val q = DoubleArray(nP)
		q[zL] = 1.0
		val vZL = schurQueryVariance(nP, bh.hDynOnly, q, pPhi, ridge = 1e-7)
		if (vZL.singular || !vZL.value.isFinite()) return 0.0
		val sigZL = sqrt(max(0.0, vZL.value))
		if (sigZL > HIP_SOCKET_MAX_Z_SIGMA_M) return 0.0

		q[zL] = 0.0
		q[zR] = 1.0
		val vZR = schurQueryVariance(nP, bh.hDynOnly, q, pPhi, ridge = 1e-7)
		if (vZR.singular || !vZR.value.isFinite()) return 0.0
		val sigZR = sqrt(max(0.0, vZR.value))
		if (sigZR > HIP_SOCKET_MAX_Z_SIGMA_M) return 0.0

		q[zL] = -1.0
		q[zR] = 1.0
		val vDz = schurQueryVariance(nP, bh.hDynOnly, q, pPhi, ridge = 1e-7)
		if (vDz.singular || !vDz.value.isFinite() || vDz.value < 0.0) return 0.0

		val denom = vDz.value + sigmaHipSymM * sigmaHipSymM
		return (hwM * hwM) / max(denom, 1e-12)
	}

	/**
	 * Verbatim `0.000 mm` passthrough for a single locked lower-body edge (`LOCKED_LOWER_BODY`).
	 * Never runs BCLS, Rao, or radial/axial clamping on locked lower-body offsets.
	 */
	internal fun applyLockedLowerBodyEdge(
		pSlot: Int,
		cSlot: Int,
		r8: CalibV34BodyResult,
		outUBPolished: Array<DoubleArray>,
		outRaoZ: DoubleArray,
		outWarmStart: MutableMap<String, DoubleArray>,
		outLockedLowerBodyEdges: MutableSet<String>,
		outStrapStatusByEdge: MutableMap<String, String>,
	) {
		val eName = "${IMU_NAMES[pSlot]}_${IMU_NAMES[cSlot]}"
		val pair = r8.lowerBodyLocks?.uEdgesBoard?.get(pSlot to cSlot)
		val uP = if (pair != null && pair.first.size >= 3) pair.first else r8.uB[pSlot]
		val uC = if (pair != null && pair.second.size >= 3) pair.second else r8.uB[cSlot]
		outUBPolished[cSlot] = doubleArrayOf(uC[0], uC[1], uC[2])
		outRaoZ[cSlot] = Double.NaN
		outWarmStart[eName] = doubleArrayOf(uP[0], uP[1], uP[2], uC[0], uC[1], uC[2])
		outLockedLowerBodyEdges.add(eName)
		outStrapStatusByEdge[eName] = "LOCKED_LOWER_BODY"
	}

	private fun runBand2StrapPolishStreaming(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		outUBPolished: Array<DoubleArray>,
		outRaoZ: DoubleArray,
		outWarmStart: MutableMap<String, DoubleArray>,
		outEdgeEqs: MutableMap<String, CalibV34StrapEdgeEq>,
		outLockedLowerBodyEdges: MutableSet<String>,
		outStrapStatusByEdge: MutableMap<String, String>,
	) {
		val n = precond.nGrid
		val dtS = balance.dtS
		val subStrap = balance.subsystems[SUBSYS_STRAP]

		val lockedEdges = r8.lowerBodyLocks?.lockedEdges
		val lockedEdgeKeys = HashSet<Int>()
		if (lockedEdges != null) {
			for (e in lockedEdges) {
				lockedEdgeKeys.add((e.first shl 8) or e.second)
			}
		}

		val hasWaist = r8.activeImus.any { it == IMU_WAIST } &&
			!polarity.quarantined[IMU_WAIST] &&
			precond.sensors[imuToSensor(IMU_WAIST)]?.hasAcceleration == true

		val candEdges = ArrayList<IntArray>(8)
		for (e in BODY_STRAP_EDGES) {
			if (e[0] == IMU_CHEST && e[1] == IMU_HIP && hasWaist) continue
			candEdges.add(e)
		}
		val preCh = precond.sensors[imuToSensor(IMU_CHEST)]
		val hasChestAccel = !polarity.quarantined[IMU_CHEST] &&
			preCh != null &&
			preCh.present &&
			preCh.hasAcceleration
		val preLUa = precond.sensors[imuToSensor(IMU_L_UA)]
		val hasLUa = r9.left.solved ||
			(hasChestAccel && !polarity.quarantined[IMU_L_UA] && preLUa != null && preLUa.present && preLUa.hasAcceleration)
		val preRUa = precond.sensors[imuToSensor(IMU_R_UA)]
		val hasRUa = r9.right.solved ||
			(hasChestAccel && !polarity.quarantined[IMU_R_UA] && preRUa != null && preRUa.present && preRUa.hasAcceleration)
		if (hasLUa) candEdges.add(ARM_STRAP_EDGES[0])
		if (hasRUa) candEdges.add(ARM_STRAP_EDGES[1])

		if (!subStrap.available || n < 20) {
			for (edge in candEdges) {
				val pSlot = edge[0]
				val cSlot = edge[1]
				if (lockedEdgeKeys.contains((pSlot shl 8) or cSlot)) {
					applyLockedLowerBodyEdge(
						pSlot,
						cSlot,
						r8,
						outUBPolished,
						outRaoZ,
						outWarmStart,
						outLockedLowerBodyEdges,
						outStrapStatusByEdge,
					)
				}
			}
			return
		}

		val bones = mergeBonesForStrapPolish(r8, r9, config, polarity)
		val quietBase = buildQuietStandBaseMask(precond, regimes, dtS)
		val wFull = FloatArray(n)
		val t0S = regimes.standAnchorIdx * DT_GRID

		for (edge in candEdges) {
			val pSlot = edge[0]
			val cSlot = edge[1]
			// Verbatim 0.000 mm passthrough for locked lower-body edges from lower_body_solver
			if (lockedEdgeKeys.contains((pSlot shl 8) or cSlot)) {
				applyLockedLowerBodyEdge(
					pSlot,
					cSlot,
					r8,
					outUBPolished,
					outRaoZ,
					outWarmStart,
					outLockedLowerBodyEdges,
					outStrapStatusByEdge,
				)
				continue
			}
			if (polarity.quarantined[pSlot] || polarity.quarantined[cSlot]) continue
			val preP = precond.sensors[imuToSensor(pSlot)] ?: continue
			val preC = precond.sensors[imuToSensor(cSlot)] ?: continue
			if (!preP.present || !preC.present || !preP.hasAcceleration || !preC.hasAcceleration) continue
			val trP = buildSlotTransform(r8, r9, regimes, pSlot) ?: continue
			val trC = buildSlotTransform(r8, r9, regimes, cSlot) ?: continue

			// STRICT -Xmx128M: filter ONLY this edge's 2 sensors at 4.2 Hz and release immediately!
			val sP = CalibV34Precond.filterSingleSensorBand(
				preP,
				BAND_STRAP_4_2HZ,
				includeQuat = false,
				includeK = true,
			)
			val sC = CalibV34Precond.filterSingleSensorBand(
				preC,
				BAND_STRAP_4_2HZ,
				includeQuat = false,
				includeK = true,
			)
			try {
				solveSingleStrapEdge(
					pSlot = pSlot,
					cSlot = cSlot,
					sP = sP,
					sC = sC,
					trP = trP,
					trC = trC,
					balance = balance,
					r8 = r8,
					config = config,
					segmentMask = segmentMask,
					bones = bones,
					quietBase = quietBase,
					wFullBuf = wFull,
					dtS = dtS,
					t0S = t0S,
					outUBPolished = outUBPolished,
					outRaoZ = outRaoZ,
					outWarmStart = outWarmStart,
					outEdgeEqs = outEdgeEqs,
					outStrapStatusByEdge = outStrapStatusByEdge,
				)
			} finally {
				sP.release()
				sC.release()
			}
		}
	}

	private class StrapEdgePassOut(
		var wDtSum: Double = 0.0,
		var y2Final: Double = 0.0,
		var wSumFinal: Double = 0.0,
		var w2SqSumFinal: Double = 0.0,
		var crossE: Double = 0.0,
		var selfP: Double = 0.0,
		var selfC: Double = 0.0,
		var rw2Sum: Double = 0.0,
		var acDenom: Double = 0.0,
		var acNum1: Double = 0.0,
		var acNum2: Double = 0.0,
		var acSamples: Int = 0,
	)

	private fun normalizeStrapEdgeWeights(
		n: Int,
		sP: CalibV34BandSensor,
		sC: CalibV34BandSensor,
		kP: Array<FloatArray>,
		kC: Array<FloatArray>,
		maskP: ByteArray?,
		maskC: ByteArray?,
		segP: BooleanArray?,
		segC: BooleanArray?,
		segE: BooleanArray?,
		wRaw: FloatArray,
		corrN: Double,
		wFullBuf: FloatArray,
	): Int {
		var nzSum = 0.0
		var nzCnt = 0
		for (t in 0 until n) {
			val ok = isDerivOk(maskP, sP.flags, t) &&
				isDerivOk(maskC, sC.flags, t) &&
				(segP == null || segP[t]) &&
				(segC == null || segC[t]) &&
				(segE == null || segE[t]) &&
				isSampleFinite(sP, kP, t) &&
				isSampleFinite(sC, kC, t)
			val wv = if (ok) wRaw[t].toDouble() else 0.0
			if (wv.isFinite() && wv > 0.0) {
				wFullBuf[t] = wv.toFloat()
				nzSum += wv
				nzCnt++
			} else {
				wFullBuf[t] = 0f
			}
		}
		if (nzCnt < 20 || nzSum <= 1e-18) return 0
		val meanNz = nzSum / nzCnt
		var keptSum = 0.0
		var mCount = 0
		for (t in 0 until n) {
			val rel = wFullBuf[t].toDouble() / meanNz
			if (rel > MIN_W_BAL_REL) {
				wFullBuf[t] = rel.toFloat()
				keptSum += rel
				mCount++
			} else {
				wFullBuf[t] = 0f
			}
		}
		if (mCount < 20 || keptSum <= 1e-18) return 0
		val keptMean = keptSum / mCount
		val invScale = ((1.0 / keptMean) / corrN).toFloat()
		for (t in 0 until n) {
			if (wFullBuf[t] > 0f) wFullBuf[t] = wFullBuf[t] * invScale
		}
		return mCount
	}

	private fun accumStrapEdgeIrlsPass(
		passIdx: Int,
		n: Int,
		mCount: Int,
		acStride: Int,
		nbS: Int,
		t0S: Double,
		sP: CalibV34BandSensor,
		sC: CalibV34BandSensor,
		kP: Array<FloatArray>,
		kC: Array<FloatArray>,
		trP: SlotTransform,
		trC: SlotTransform,
		wFullBuf: FloatArray,
		u: DoubleArray,
		gRaw: DoubleArray,
		bRaw: DoubleArray,
		gCluster: Array<DoubleArray>,
		outStats: StrapEdgePassOut,
	) {
		val kpB = DoubleArray(9)
		val kcB = DoubleArray(9)
		val kpW = DoubleArray(9)
		val kcW = DoubleArray(9)
		val rYp = DoubleArray(9)
		val rYc = DoubleArray(9)
		val apW = DoubleArray(3)
		val acW = DoubleArray(3)
		val aRow = DoubleArray(6)
		val acPrev1 = DoubleArray(3)
		val acPrev2 = DoubleArray(3)
		val acCur = DoubleArray(3)

		gRaw.fill(0.0)
		bRaw.fill(0.0)
		var wDtSum = 0.0
		var y2Final = 0.0
		var wSumFinal = 0.0
		var w2SqSumFinal = 0.0
		var crossE = 0.0
		var selfP = 0.0
		var selfC = 0.0
		var rw2Sum = 0.0
		var acDenom = 0.0
		var acNum1 = 0.0
		var acNum2 = 0.0
		var acSamples = 0
		val isFinal = (passIdx == 2)
		if (isFinal) {
			for (cid in 0 until nbS) gCluster[cid].fill(0.0)
		}
		var activeIdx = 0

		for (t in 0 until n) {
			val wf = wFullBuf[t].toDouble()
			if (wf <= 0.0) continue
			val tS = t * DT_GRID
			val angP = trP.phiRad - evalSlotDrift(trP, tS, t0S)
			val angC = trC.phiRad - evalSlotDrift(trC, tS, t0S)
			IkMath.rotYMat3(angP, rYp, 0)
			IkMath.rotYMat3(angC, rYc, 0)

			IkMath.mat3MulVec(rYp, 0, sP.ax[t].toDouble(), sP.ay[t].toDouble(), sP.az[t].toDouble(), apW, 0)
			IkMath.mat3MulVec(rYc, 0, sC.ax[t].toDouble(), sC.ay[t].toDouble(), sC.az[t].toDouble(), acW, 0)

			mulKRawByMat3(kP, t, trP.mMat, kpB)
			mulKRawByMat3(kC, t, trC.mMat, kcB)
			IkMath.mat3Mul(rYp, 0, kpB, 0, kpW, 0)
			IkMath.mat3Mul(rYc, 0, kcB, 0, kcW, 0)

			val wBase = sqrt(wf) / DEFAULT_STRAP_SIGMA_MPS2
			val storeAc = isFinal && (activeIdx % acStride == 0)
			val gc = if (isFinal) gCluster[(activeIdx * nbS) / mCount] else null
			var frameWe2Sum = 0.0

			for (r in 0..2) {
				val rOff = r * 3
				aRow[0] = kpW[rOff]
				aRow[1] = kpW[rOff + 1]
				aRow[2] = kpW[rOff + 2]
				aRow[3] = -kcW[rOff]
				aRow[4] = -kcW[rOff + 1]
				aRow[5] = -kcW[rOff + 2]
				val yr = acW[r] - apW[r]
				val pred = aRow[0] *
					u[0] +
					aRow[1] *
					u[1] +
					aRow[2] *
					u[2] +
					aRow[3] *
					u[3] +
					aRow[4] *
					u[4] +
					aRow[5] *
					u[5]
				val res0 = wBase * (pred - yr)
				val wE = if (passIdx == 0) {
					val ar = abs(res0)
					if (ar <= 2.0) 1.0 else sqrt(2.0 / max(ar, 1e-12))
				} else {
					val ur = res0 / 2.5
					1.0 / sqrt(1.0 + ur * ur)
				}
				val wTot = wBase * wE
				val w2 = wTot * wTot
				wDtSum += w2
				if (isFinal) {
					y2Final += w2 * yr * yr
					frameWe2Sum += wE * wE
					val rw = res0 * wE
					rw2Sum += rw * rw
					if (storeAc) {
						acCur[r] = rw
						acDenom += rw * rw
						if (acSamples >= 1) acNum1 += rw * acPrev1[r]
						if (acSamples >= 2) acNum2 += rw * acPrev2[r]
					}
					if (r != 1) {
						val ajp = apW[r] + aRow[0] * u[0] + aRow[1] * u[1] + aRow[2] * u[2]
						val ajc = acW[r] - (aRow[3] * u[3] + aRow[4] * u[4] + aRow[5] * u[5])
						crossE += w2 * (ajp * ajc)
						selfP += w2 * (ajp * ajp)
						selfC += w2 * (ajc * ajc)
					}
					if (gc != null) {
						val wTotRw = wTot * rw
						for (i in 0 until 6) gc[i] += aRow[i] * wTotRw
					}
				}
				val wy = w2 * yr
				for (i in 0 until 6) {
					val ai = aRow[i]
					bRaw[i] += wy * ai
					val w2ai = w2 * ai
					val rowOff = i * 6
					for (j in i until 6) {
						gRaw[rowOff + j] += w2ai * aRow[j]
					}
				}
			}
			if (isFinal) {
				if (storeAc) {
					for (r in 0..2) {
						acPrev2[r] = acPrev1[r]
						acPrev1[r] = acCur[r]
					}
					acSamples++
				}
				val wfEff = wf * (frameWe2Sum / 3.0)
				wSumFinal += wfEff
				w2SqSumFinal += wfEff * wfEff
			}
			activeIdx++
		}

		symmetrizeInPlace(6, gRaw)
		outStats.wDtSum = wDtSum
		outStats.y2Final = y2Final
		outStats.wSumFinal = wSumFinal
		outStats.w2SqSumFinal = w2SqSumFinal
		outStats.crossE = crossE
		outStats.selfP = selfP
		outStats.selfC = selfC
		outStats.rw2Sum = rw2Sum
		outStats.acDenom = acDenom
		outStats.acNum1 = acNum1
		outStats.acNum2 = acNum2
		outStats.acSamples = acSamples
	}

	private fun solveSingleStrapEdge(
		pSlot: Int,
		cSlot: Int,
		sP: CalibV34BandSensor,
		sC: CalibV34BandSensor,
		trP: SlotTransform,
		trC: SlotTransform,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		bones: DoubleArray,
		quietBase: BooleanArray,
		wFullBuf: FloatArray,
		dtS: Double,
		t0S: Double,
		outUBPolished: Array<DoubleArray>,
		outRaoZ: DoubleArray,
		outWarmStart: MutableMap<String, DoubleArray>,
		outEdgeEqs: MutableMap<String, CalibV34StrapEdgeEq>,
		outStrapStatusByEdge: MutableMap<String, String>,
	) {
		val kP = sP.k ?: return
		val kC = sC.k ?: return
		val n = sP.nGrid
		val pName = IMU_NAMES[pSlot]
		val cName = IMU_NAMES[cSlot]
		val eName = "${pName}_$cName"

		val maskP = balance.bandMasks[BAND_STRAP_4_2HZ][imuToSensor(pSlot)]
		val maskC = balance.bandMasks[BAND_STRAP_4_2HZ][imuToSensor(cSlot)]
		val segP = segmentMask.get(pName)
		val segC = segmentMask.get(cName)
		val segE = segmentMask.get("SVF_$eName")

		// Quiet-window BCLS 3x3 noise covariance for p and c (streaming, zero extra alloc)
		val sigKP = DoubleArray(9)
		val sigKC = DoubleArray(9)
		val quietOkP = computeBclsNoiseCovStreaming(sP, kP, maskP, segP, quietBase, trP.mMat, dtS, sigKP)
		val quietOkC = computeBclsNoiseCovStreaming(sC, kC, maskC, segC, quietBase, trC.mMat, dtS, sigKC)
		val bclsBothQuiet = quietOkP && quietOkC

		// Normalize R6 strap weights over clean finite frames
		val corrN = max(1.0, EFF_CORR_TIME_S / max(dtS, 1e-6))
		val mCount = normalizeStrapEdgeWeights(
			n, sP, sC, kP, kC, maskP, maskC, segP, segC, segE,
			balance.subsystems[SUBSYS_STRAP].wBal, corrN, wFullBuf,
		)
		if (mCount < 20) return

		// Prior vector & initial u6
		val uAnat6 = buildAnatUPrior(pSlot, cSlot, bones)
		val userPrior = config.priorStrapsM?.get(eName)
		val hasUserPrior = userPrior != null && userPrior.size >= 6
		val uPr6 = if (userPrior != null && userPrior.size >= 6) DoubleArray(6) { userPrior[it] } else uAnat6.copyOf()
		val u = uPr6.copyOf()
		if (cSlot != IMU_L_UA && cSlot != IMU_R_UA) {
			val uc = r8.uB[cSlot]
			if (uc[0] * uc[0] + uc[1] * uc[1] + uc[2] * uc[2] > 1e-12) {
				u[3] = uc[0]
				u[4] = uc[1]
				u[5] = uc[2]
			}
		}

		// 3-pass streaming 6x6 IRLS with quiet-window BCLS debiasing
		val acStride = max(1, corrN.roundToInt())
		val nbS = min(6, mCount).coerceAtLeast(1)
		val gCluster = Array(nbS) { DoubleArray(6) }
		val passOut = StrapEdgePassOut()

		val gRaw = DoubleArray(36)
		val bRaw = DoubleArray(6)
		var gEff = DoubleArray(36)
		val bMat = DoubleArray(36)
		val hSys = DoubleArray(36)
		val rhs = DoubleArray(6)
		val uNext = DoubleArray(6)
		val lBuf = DoubleArray(36)

		for (it in 0 until 3) {
			accumStrapEdgeIrlsPass(
				it, n, mCount, acStride, nbS, t0S, sP, sC, kP, kC, trP, trC,
				wFullBuf, u, gRaw, bRaw, gCluster, passOut,
			)
			if (bclsBothQuiet) {
				val wDt = passOut.wDtSum / 3.0
				bMat.fill(0.0)
				for (i in 0..2) {
					for (j in 0..2) {
						bMat[i * 6 + j] = wDt * sigKP[i * 3 + j]
						bMat[(i + 3) * 6 + (j + 3)] = wDt * sigKC[i * 3 + j]
					}
				}
				gEff = computeBclsRegularizedGram(gRaw, bMat).gEff
			} else {
				gEff = gRaw.copyOf()
			}

			for (i in 0 until 36) hSys[i] = gEff[i]
			for (i in 0 until 6) {
				hSys[i * 6 + i] += RAO_LAMBDA_PRIOR_DIAG[i]
				rhs[i] = bRaw[i] + RAO_LAMBDA_PRIOR_DIAG[i] * uPr6[i]
			}
			if (IkMath.solveSpdCholeskyInPlace(6, hSys, rhs, uNext, lBuf, regEps = 1e-12, strictSpd = true)) {
				val proj = projectStrapEdge(pSlot, cSlot, uNext, bones)
				for (i in 0 until 6) u[i] = proj[i]
			} else {
				break
			}
		}

		// Dispersion-calibrated Bartlett lag-2 inflation, horizontal coherence kappa, & 6-block sandwich gamma
		val selfMean = 0.5 * (passOut.selfP + passOut.selfC)
		val kappaEdge = if (selfMean > 1e-9) (max(0.0, passOut.crossE) / selfMean).coerceIn(0.0, 1.0) else 0.0
		val inflEdge = finalizeStrapDispersionInflation(
			passOut.rw2Sum,
			passOut.wSumFinal,
			passOut.acDenom,
			passOut.acNum1,
			passOut.acNum2,
			passOut.acSamples,
		)
		var edgeRaoZ = Double.NaN
		if (hasUserPrior) {
			var qRao = 0.0
			for (i in 0 until 6) {
				val dui = u[i] - uPr6[i]
				var rowDot = 0.0
				for (j in 0 until 6) {
					rowDot += gEff[i * 6 + j] * (u[j] - uPr6[j])
				}
				qRao += dui * rowDot
			}
			edgeRaoZ = sqrt(max(0.0, qRao / max(inflEdge, 1.0)) / 6.0)
		}

		val gamma2 = DoubleArray(2)
		val sandwichInfl = computeStrapEdgeGamma(gEff, inflEdge, kappaEdge, gCluster, nbS, gamma2)
		val nEffFinal = if (passOut.w2SqSumFinal > 1e-18) {
			((passOut.wSumFinal * passOut.wSumFinal) / passOut.w2SqSumFinal) / corrN
		} else {
			0.0
		}
		outEdgeEqs[eName] = CalibV34StrapEdgeEq(
			v34Key = eName,
			pSlot = pSlot,
			cSlot = cSlot,
			gEff = gEff.copyOf(),
			bRaw = bRaw.copyOf(),
			y2 = passOut.y2Final,
			wSum = passOut.wSumFinal,
			nEff = nEffFinal,
			inflEdge = inflEdge,
			uSolved = u.copyOf(),
			gamma = gamma2[0],
			minCompGamma = gamma2[1],
			raoZ = edgeRaoZ,
			kappaEdge = kappaEdge,
			sandwichInfl = sandwichInfl,
		)

		outWarmStart[eName] = u.copyOf()
		outUBPolished[cSlot] = doubleArrayOf(u[3], u[4], u[5])
		outRaoZ[cSlot] = edgeRaoZ
		val strapGamma = gamma2[0]
		val minCompGamma = gamma2[1]
		outStrapStatusByEdge[eName] = when {
			strapGamma >= 0.45 && minCompGamma >= 0.25 -> "CONVERGED_SOLVE"
			hasUserPrior && edgeRaoZ.isFinite() && edgeRaoZ <= RAO_Z_THRESH && strapGamma >= 0.15 -> "VERIFIED_PRIOR"
			hasUserPrior && edgeRaoZ.isFinite() && edgeRaoZ > RAO_Z_THRESH -> "PRIOR_MISMATCH_SHIFTED"
			hasUserPrior -> "REUSED_UNVERIFIED"
			else -> "COLD_UNOBSERVED"
		}
		if (pSlot == IMU_CHEST && (cSlot == IMU_WAIST || cSlot == IMU_HIP)) {
			outUBPolished[IMU_CHEST] = doubleArrayOf(u[0], u[1], u[2])
			outRaoZ[IMU_CHEST] = edgeRaoZ
		}
	}

	private fun finalizeStrapDispersionInflation(
		rw2Sum: Double,
		wSumFinal: Double,
		acDenom: Double,
		acNum1: Double,
		acNum2: Double,
		acSamples: Int,
	): Double {
		val nEffRows = 3.0 * wSumFinal
		if (nEffRows <= 1e-9) return 1.0
		val msB = rw2Sum / nEffRows
		val dofRatio = if (nEffRows > 6.5) (nEffRows / (nEffRows - 6.0)).coerceIn(1.0, 3.0) else 1.5
		val bartlett = if (acSamples >= 4 && acDenom > 1e-12) {
			val rho1 = acNum1 / (acDenom + 1e-12)
			val rho2 = acNum2 / (acDenom + 1e-12)
			(1.0 + 2.0 * ((2.0 / 3.0) * max(0.0, rho1) + (1.0 / 3.0) * max(0.0, rho2))).coerceIn(1.0, 4.0)
		} else {
			1.0
		}
		return max(1.0, msB * dofRatio * bartlett).coerceIn(1.0, 12.0)
	}

	private fun computeStrapEdgeGamma(
		gEff: DoubleArray,
		inflEdge: Double,
		kappaEdge: Double,
		gCluster: Array<DoubleArray>,
		nbS: Int,
		outGamma2: DoubleArray,
	): Double {
		val activeIds = IntArray(nbS)
		var activeClusters = 0
		for (cid in 0 until nbS) {
			val gc = gCluster[cid]
			var n2 = 0.0
			for (a in 0 until 6) n2 += gc[a] * gc[a]
			if (n2 > 1e-18) activeIds[activeClusters++] = cid
		}
		val clusterScale = if (activeClusters > 1) {
			activeClusters.toDouble() / (activeClusters - 1).toDouble()
		} else {
			1.0
		}

		val gSym = DoubleArray(36)
		val hPost = DoubleArray(36)
		for (i in 0 until 6) {
			val row = i * 6
			for (j in 0 until 6) {
				val gs = 0.5 * (gEff[row + j] + gEff[j * 6 + i])
				gSym[row + j] = gs
				val v = kappaEdge * gs
				hPost[row + j] = if (i == j) v + RAO_LAMBDA_PRIOR_DIAG[i] else v
			}
		}
		val lMat = DoubleArray(36)
		val eCol = DoubleArray(6)
		val zCol = DoubleArray(6)
		eCol[0] = 1.0
		if (!IkMath.solveSpdCholeskyInPlace(6, hPost, eCol, zCol, lMat, regEps = 1e-12, strictSpd = false)) {
			outGamma2[0] = 0.0
			outGamma2[1] = 0.0
			return 1.0
		}
		var gSum = 0.0
		var gMin = 1.0
		var sandwichInfl = 1.0
		for (c in 0 until 6) {
			val var0 = 1.0 / RAO_LAMBDA_PRIOR_DIAG[c]
			val solved = if (c == 0) {
				true
			} else {
				eCol.fill(0.0)
				eCol[c] = 1.0
				IkMath.solveFromCholeskyInPlace(6, lMat, eCol, zCol)
			}
			var allFin = solved
			if (allFin) {
				for (a in 0 until 6) {
					if (!zCol[a].isFinite()) {
						allFin = false
						break
					}
				}
			}
			val gVal = if (allFin) {
				val varNaive = max(1e-12, zCol[c])
				var zPriorQuad = 0.0
				var zGQuad = 0.0
				for (a in 0 until 6) {
					val za = zCol[a]
					zPriorQuad += RAO_LAMBDA_PRIOR_DIAG[a] * za * za
					val aOff = a * 6
					var rowDot = 0.0
					for (b in 0 until 6) rowDot += gSym[aOff + b] * zCol[b]
					zGQuad += za * rowDot
				}
				val varDisp = max(0.0, inflEdge * zGQuad) + zPriorQuad
				var meatQuad = 0.0
				for (ai in 0 until activeClusters) {
					val gc = gCluster[activeIds[ai]]
					var d = 0.0
					for (a in 0 until 6) d += gc[a] * zCol[a]
					meatQuad += clusterScale * d * d
				}
				if (zGQuad > 1e-12) {
					val ratio = meatQuad / zGQuad
					if (ratio.isFinite() && ratio > sandwichInfl) sandwichInfl = ratio
				}
				val varMeat = meatQuad + zPriorQuad
				val varPost = max(varNaive, max(varDisp, varMeat))
				(1.0 - min(varPost, var0) / var0).coerceIn(0.0, 1.0)
			} else {
				0.0
			}
			gSum += gVal
			if (gVal < gMin) gMin = gVal
		}
		outGamma2[0] = gSum / 6.0
		outGamma2[1] = gMin
		return sandwichInfl
	}

	private fun computeBclsNoiseCovStreaming(
		s: CalibV34BandSensor,
		kArr: Array<FloatArray>,
		bandMask: ByteArray?,
		segMask: BooleanArray?,
		quietBase: BooleanArray,
		mMat: DoubleArray,
		dtS: Double,
		outSigK9: DoubleArray,
	): Boolean {
		outSigK9.fill(0.0)
		val n = s.nGrid
		val kBody = DoubleArray(9)
		var nGood = 0
		val frobMax2 = BCLS_QUIET_K_FROB_MAX * BCLS_QUIET_K_FROB_MAX
		for (t in 0 until n) {
			if (!quietBase[t]) continue
			if (!isDerivOk(bandMask, s.flags, t)) continue
			if (segMask != null && !segMask[t]) continue
			if (!isSampleFinite(s, kArr, t)) continue
			var frob2 = 0.0
			for (idx in 0 until 9) {
				val v = kArr[idx][t].toDouble()
				frob2 += v * v
			}
			if (!frob2.isFinite() || frob2 >= frobMax2) continue
			mulKRawByMat3(kArr, t, mMat, kBody)
			// K_body^T * K_body
			for (j in 0..2) {
				for (l in j..2) {
					val v = kBody[j] * kBody[l] + kBody[3 + j] * kBody[3 + l] + kBody[6 + j] * kBody[6 + l]
					outSigK9[j * 3 + l] += v
				}
			}
			nGood++
		}
		val quietDt = nGood * dtS
		if (quietDt < BCLS_MIN_QUIET_DT_S || nGood < 10) {
			outSigK9.fill(0.0)
			return false
		}
		val invN = 1.0 / nGood
		for (j in 0..2) {
			for (l in j..2) {
				val v = outSigK9[j * 3 + l] * invN
				outSigK9[j * 3 + l] = v
				outSigK9[l * 3 + j] = v
			}
		}
		return true
	}

	private fun buildQuietStandBaseMask(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		dtS: Double,
	): BooleanArray {
		val n = precond.nGrid
		val out = BooleanArray(n)
		val head = precond.sensors[S_HEAD] ?: return out
		if (!head.present || n == 0) return out

		// Raw HMD yaw rate |omega_y| in deg/s on observed frames, then 0.25 s masked box mean
		val omYaw = FloatArray(n)
		val omOk = BooleanArray(n)
		val rPrev = DoubleArray(9)
		val rNext = DoubleArray(9)
		val inv2Dt = 1.0 / (2.0 * max(dtS, 1e-6))
		for (t in 1 until n - 1) {
			val ok = hasFlag(head.flags, t, FLAG_CHUNK_OK) &&
				hasFlag(head.flags, t, FLAG_DERIV_OBS) &&
				hasFlag(head.flags, t - 1, FLAG_CHUNK_OK) &&
				hasFlag(head.flags, t + 1, FLAG_CHUNK_OK)
			if (!ok) continue
			IkMath.quatToMat3(
				head.qx[t - 1].toDouble(),
				head.qy[t - 1].toDouble(),
				head.qz[t - 1].toDouble(),
				head.qw[t - 1].toDouble(),
				rPrev,
				0,
			)
			IkMath.quatToMat3(
				head.qx[t + 1].toDouble(),
				head.qy[t + 1].toDouble(),
				head.qz[t + 1].toDouble(),
				head.qw[t + 1].toDouble(),
				rNext,
				0,
			)
			// W = dR * R^T, wy = W[0, 2] = sum_k dR[0, k] * R[2, k]
			val rCur = DoubleArray(9)
			IkMath.quatToMat3(
				head.qx[t].toDouble(),
				head.qy[t].toDouble(),
				head.qz[t].toDouble(),
				head.qw[t].toDouble(),
				rCur,
				0,
			)
			val wy = (
				(rNext[0] - rPrev[0]) *
					rCur[6] +
					(rNext[1] - rPrev[1]) *
					rCur[7] +
					(rNext[2] - rPrev[2]) *
					rCur[8]
				) *
				inv2Dt
			if (wy.isFinite()) {
				omYaw[t] = (abs(wy) * RAD2DEG).toFloat()
				omOk[t] = true
			}
		}

		// Sliding 0.25 s (half-window = 12 frames) masked mean for hmd_yaw_rate_dps
		val halfW = max(1, (0.125 / max(dtS, 1e-6)).roundToInt())
		var winSum = 0.0
		var winCnt = 0
		for (j in 0..min(halfW, n - 1)) {
			if (omOk[j]) {
				winSum += omYaw[j]
				winCnt++
			}
		}
		for (t in 0 until n) {
			val addIdx = t + halfW
			if (t > 0 && addIdx < n && omOk[addIdx]) {
				winSum += omYaw[addIdx]
				winCnt++
			}
			val remIdx = t - halfW - 1
			if (remIdx >= 0 && omOk[remIdx]) {
				winSum -= omYaw[remIdx]
				winCnt--
			}
			val yawRateDps = if (winCnt > 0) winSum / winCnt else 0.0
			val qx = head.qx[t].toDouble()
			val qz = head.qz[t].toDouble()
			val r11 = (1.0 - 2.0 * (qx * qx + qz * qz)).coerceIn(-1.0, 1.0)
			val headTiltDeg = acos(r11) * RAD2DEG
			val qw = regimes.bodyStillW[t].toDouble() *
				sigmoid((0.075 - regimes.dropFrac[t].toDouble()) / 0.025) *
				sigmoid((16.0 - headTiltDeg) / 6.0) *
				sigmoid((8.0 - yawRateDps) / 3.0) *
				regimes.nonSeatedW[t].toDouble()
			out[t] = qw > BCLS_QUIET_W_MIN
		}
		return out
	}

	// =========================================================================
	// Pure-Math Kernels (internal for isolated unit tests in ParityTest)
	// =========================================================================

	internal fun computeBclsRegularizedGram(gRaw6x6: DoubleArray, b6x6: DoubleArray): BclsResult {
		val eRaw = DoubleArray(6)
		val eBias = DoubleArray(6)
		val work = DoubleArray(36)
		val okRaw = IkMath.cyclicJacobiSymmetric(6, gRaw6x6, 0, eRaw, work, null, ascending = true, maxSweeps = 30)
		val okBias = IkMath.cyclicJacobiSymmetric(6, b6x6, 0, eBias, work, null, ascending = true, maxSweeps = 30)
		if (!okRaw || !okBias) {
			return BclsResult(gRaw6x6.copyOf(), false)
		}
		val lamMinRaw = eRaw[0]
		val lamMaxBias = eBias[5]
		if (lamMinRaw <= 2.0 * max(lamMaxBias, 0.0)) {
			return BclsResult(gRaw6x6.copyOf(), false)
		}
		val gDiff = DoubleArray(36) { gRaw6x6[it] - b6x6[it] }
		val eDiff = DoubleArray(6)
		val vFlat = DoubleArray(36)
		if (!IkMath.cyclicJacobiSymmetric(6, gDiff, 0, eDiff, work, vFlat, ascending = true, maxSweeps = 30)) {
			return BclsResult(gRaw6x6.copyOf(), false)
		}
		val eEff = DoubleArray(6)
		for (col in 0 until 6) {
			// rawDiag = v_col^T * G_raw * v_col
			var rawDiag = 0.0
			for (i in 0 until 6) {
				val vi = vFlat[i * 6 + col]
				var gv = 0.0
				for (j in 0 until 6) {
					gv += gRaw6x6[i * 6 + j] * vFlat[j * 6 + col]
				}
				rawDiag += vi * gv
			}
			eEff[col] = max(eDiff[col], BCLS_RAW_FLOOR_FRAC * max(0.0, rawDiag))
		}
		val gEff = DoubleArray(36)
		for (i in 0 until 6) {
			for (j in i until 6) {
				var sum = 0.0
				for (col in 0 until 6) {
					sum += vFlat[i * 6 + col] * eEff[col] * vFlat[j * 6 + col]
				}
				gEff[i * 6 + j] = sum
				gEff[j * 6 + i] = sum
			}
		}
		return BclsResult(gEff, true)
	}

	internal fun projectStrapEdge(
		pSlot: Int,
		cSlot: Int,
		u6: DoubleArray,
		bones: DoubleArray,
	): DoubleArray {
		val out = u6.copyOf(6)
		val lHp = max(0.02, bones[BONE_HIP])
		val lWa = max(0.05, bones[BONE_WAIST])
		val lCh = max(0.10, bones[BONE_UPPER_CHEST] + bones[BONE_CHEST])
		val lTh = max(0.10, bones[BONE_UPPER_LEG])
		val lSn = max(0.10, bones[BONE_LOWER_LEG])
		val lUa = max(0.10, bones[BONE_UPPER_ARM])

		val maxRp: Double
		val maxRc: Double
		when {
			pSlot == IMU_HIP && (cSlot == IMU_L_TH || cSlot == IMU_R_TH) -> {
				maxRp = 0.295
				maxRc = 0.13
			}

			(pSlot == IMU_L_TH && cSlot == IMU_L_SH) || (pSlot == IMU_R_TH && cSlot == IMU_R_SH) -> {
				maxRp = 0.13
				maxRc = 0.11
			}

			pSlot == IMU_CHEST && (cSlot == IMU_WAIST || cSlot == IMU_HIP) -> {
				maxRp = 0.22
				maxRc = 0.14
			}

			pSlot == IMU_CHEST && (cSlot == IMU_L_UA || cSlot == IMU_R_UA) -> {
				maxRp = 0.30
				maxRc = 0.16
			}

			else -> {
				maxRp = 0.13
				maxRc = 0.13
			}
		}
		clampRadialXZ(out, 0, maxRp)
		clampRadialXZ(out, 3, maxRc)

		when {
			pSlot == IMU_WAIST && cSlot == IMU_HIP -> {
				out[1] = out[1].coerceIn(-0.95 * lWa, 0.02)
				out[4] = out[4].coerceIn(-0.02, lHp)
			}

			pSlot == IMU_CHEST && cSlot == IMU_WAIST -> {
				out[1] = out[1].coerceIn(-0.95 * lCh, -0.10 * lCh)
				out[4] = out[4].coerceIn(-0.02, 0.95 * lWa)
			}

			pSlot == IMU_CHEST && cSlot == IMU_HIP -> {
				out[1] = out[1].coerceIn(-min(0.42, 0.95 * (lWa + lCh)), -0.10 * lCh)
				out[4] = out[4].coerceIn(-0.02, min(0.42, 0.95 * (lHp + lWa)))
			}

			pSlot == IMU_HIP && (cSlot == IMU_L_TH || cSlot == IMU_R_TH) -> {
				out[1] = out[1].coerceIn(-0.18, 0.10)
				out[4] = out[4].coerceIn(0.10 * lTh, 0.95 * lTh)
			}

			(pSlot == IMU_L_TH && cSlot == IMU_L_SH) || (pSlot == IMU_R_TH && cSlot == IMU_R_SH) -> {
				out[1] = out[1].coerceIn(-0.95 * lTh, -0.10 * lTh)
				out[4] = out[4].coerceIn(0.10 * lSn, 0.95 * lSn)
			}

			pSlot == IMU_CHEST && (cSlot == IMU_L_UA || cSlot == IMU_R_UA) -> {
				out[1] = out[1].coerceIn(-0.05, 0.95 * lCh)
				out[4] = out[4].coerceIn(0.10 * lUa, 0.95 * lUa)
			}
		}

		clampNorm3(out, 0, 0.44)
		clampNorm3(out, 3, 0.44)
		return out
	}

	/** Continuous C^0 Option B shin visual preview (display-only, 0.000000 m cliff). */
	internal fun shinOptionBVisualPreview(uSh: DoubleArray): DoubleArray {
		val ux = uSh[0]
		val uy = uSh[1]
		val uz = uSh[2]
		val rad = hypot(ux, uz)
		if (rad < 1e-9) return doubleArrayOf(ux, uy, uz)
		val wLat = smoothstep((abs(ux) - 0.015) / 0.055)
		val uxV = ux * wLat
		val uzMag = sqrt(max(0.0, rad * rad - uxV * uxV))
		val uzV = if (abs(uz) > 1e-6) {
			if (uz >= 0.0) uzMag else -uzMag
		} else {
			-uzMag
		}
		return doubleArrayOf(uxV, uy, uzV)
	}

	/**
	 * Exact 3x3 right-tangent Jacobian `d(delta_M) / d(alpha, dx, dz)` for
	 * `M = Ry(alpha) * exp([dx, 0, dz])`, matching `leg_mount_p8_adapter.py`.
	 */
	internal fun rightTangentJacForRRight(dx: Double, dz: Double): DoubleArray {
		val rTilt = DoubleArray(9)
		IkMath.so3Exp(dx, 0.0, dz, rTilt, 0)
		// col_alpha = R_tilt^T * [0, 1, 0]^T = row 1 of R_tilt
		val ca0 = rTilt[3]
		val ca1 = rTilt[4]
		val ca2 = rTilt[5]

		val th = hypot(dx, dz)
		// V = skew([dx, 0, dz]) = [[0, -dz, 0], [dz, 0, -dx], [0, dx, 0]]
		// V^2 = [[-dz^2, 0, dx*dz], [0, -(dx^2+dz^2), 0], [dx*dz, 0, -dx^2]]
		val jr00: Double
		val jr10: Double
		val jr20: Double
		val jr02: Double
		val jr12: Double
		val jr22: Double
		if (th < 1e-8) {
			jr00 = 1.0
			jr10 = -0.5 * dz
			jr20 = 0.0
			jr02 = 0.0
			jr12 = 0.5 * dx
			jr22 = 1.0
		} else {
			val th2 = th * th
			val c1 = (1.0 - cos(th)) / th2
			val c2 = (th - sin(th)) / (th2 * th)
			jr00 = 1.0 - c2 * dz * dz
			jr10 = -c1 * dz
			jr20 = c2 * dx * dz
			jr02 = c2 * dx * dz
			jr12 = c1 * dx
			jr22 = 1.0 - c2 * dx * dx
		}
		// Row-major 3x3: columns are [col_alpha, Jr[:, 0], Jr[:, 2]]
		return doubleArrayOf(
			ca0, jr00, jr02,
			ca1, jr10, jr12,
			ca2, jr20, jr22,
		)
	}

	/**
	 * Sparse-column embedding of `scale * J6^T * H_dyn * J6` directly into `hTargetA`
	 * (and optional `hTargetB`), updating at most 9 columns with zero `nParams^2` scratch.
	 */
	internal fun embedP8HessianInPlace(
		nParams: Int,
		hTargetA: DoubleArray,
		hTargetB: DoubleArray?,
		hDyn6x6: DoubleArray,
		scale: Double,
		psi0Idx: Int,
		thPhiCol: Int,
		thDyCol: Int,
		thDxzCol: Int,
		thDxRad: Double,
		thDzRad: Double,
		shPhiCol: Int,
		shDyCol: Int,
		shDxzCol: Int,
		shDxRad: Double,
		shDzRad: Double,
	) {
		if (psi0Idx !in 0 until nParams) return
		if (thPhiCol < 0 || thDyCol < 0 || thDxzCol < 0 || shPhiCol < 0 || shDyCol < 0 || shDxzCol < 0) return

		val j3Th = rightTangentJacForRRight(thDxRad, thDzRad)
		val j3Sh = rightTangentJacForRRight(shDxRad, shDzRad)

		// 9 active columns: [psi0, thDy, thPhi, thDx, thDz, shDy, shPhi, shDx, shDz]
		val cols = intArrayOf(
			psi0Idx, thDyCol, thPhiCol, thDxzCol, thDxzCol + 1,
			shDyCol, shPhiCol, shDxzCol, shDxzCol + 1,
		)
		val jSub = DoubleArray(6 * 9) // row r in 0..5, local col c in 0..8
		for (r in 0..2) {
			val r3 = r * 3
			// Thigh rows (0..2)
			jSub[r * 9 + 0] = j3Th[r3]
			jSub[r * 9 + 1] = j3Th[r3]
			jSub[r * 9 + 2] = -j3Th[r3]
			jSub[r * 9 + 3] = j3Th[r3 + 1]
			jSub[r * 9 + 4] = j3Th[r3 + 2]
			// Shin rows (3..5)
			val rs = (r + 3) * 9
			jSub[rs + 0] = j3Sh[r3]
			jSub[rs + 5] = j3Sh[r3]
			jSub[rs + 6] = -j3Sh[r3]
			jSub[rs + 7] = j3Sh[r3 + 1]
			jSub[rs + 8] = j3Sh[r3 + 2]
		}

		// tmp = H_dyn (6x6) * jSub (6x9)
		val tmp = DoubleArray(6 * 9)
		for (i in 0 until 6) {
			val i6 = i * 6
			val i9 = i * 9
			for (c in 0 until 9) {
				var s = 0.0
				for (k in 0 until 6) {
					s += 0.5 * (hDyn6x6[i6 + k] + hDyn6x6[k * 6 + i]) * jSub[k * 9 + c]
				}
				tmp[i9 + c] = s
			}
		}

		// Add scale * jSub^T * tmp into hTargetA and hTargetB
		for (a in 0 until 9) {
			val ca = cols[a]
			for (b in a until 9) {
				val cb = cols[b]
				var s = 0.0
				for (k in 0 until 6) {
					s += jSub[k * 9 + a] * tmp[k * 9 + b]
				}
				val v = scale * s
				hTargetA[ca * nParams + cb] += v
				if (ca != cb) hTargetA[cb * nParams + ca] += v
				if (hTargetB != null) {
					hTargetB[ca * nParams + cb] += v
					if (ca != cb) hTargetB[cb * nParams + ca] += v
				}
			}
		}
	}

	/**
	 * Exact `q^T H^+ q` via Jacobi-preconditioned Cholesky with `IkMath.cyclicJacobiSymmetric`
	 * TSVD/pinv fallback, matching `r12_strap_offsets_obs.py::_schur_query_variance`.
	 */
	internal fun schurQueryVariance(
		n: Int,
		hFlat: DoubleArray,
		q: DoubleArray,
		pinnedMask: BooleanArray? = null,
		ridge: Double = 1e-8,
		diagTol: Double = 1e-10,
	): SchurResult {
		if (n <= 0 || hFlat.size < n * n || q.size < n) {
			return SchurResult(Double.POSITIVE_INFINITY, true)
		}
		val isAct = BooleanArray(n)
		var m = 0
		for (j in 0 until n) {
			val pin = pinnedMask != null && j < pinnedMask.size && pinnedMask[j]
			val dj = hFlat[j * n + j]
			if (!pin && dj.isFinite() && dj > diagTol) {
				isAct[j] = true
				m++
			}
		}
		if (m == 0) return SchurResult(Double.POSITIVE_INFINITY, true)

		// Any non-zero free unexcited query component is unobservable
		for (j in 0 until n) {
			val pin = pinnedMask != null && j < pinnedMask.size && pinnedMask[j]
			if (!isAct[j] && !pin && abs(q[j]) > 1e-12) {
				return SchurResult(Double.POSITIVE_INFINITY, true)
			}
		}

		val act = IntArray(m)
		var k = 0
		for (j in 0 until n) {
			if (isAct[j]) act[k++] = j
		}

		val d = DoubleArray(m)
		val qn = DoubleArray(m)
		for (i in 0 until m) {
			val ai = act[i]
			val qi = q[ai]
			val diag = hFlat[ai * n + ai]
			if (!qi.isFinite() || !diag.isFinite()) return SchurResult(Double.POSITIVE_INFINITY, true)
			d[i] = 1.0 / sqrt(max(diag, 1e-30))
			qn[i] = qi * d[i]
		}

		val hn = DoubleArray(m * m)
		val hnReg = DoubleArray(m * m)
		for (i in 0 until m) {
			val ai = act[i]
			val di = d[i]
			val iOff = i * m
			for (j in i until m) {
				val aj = act[j]
				val hij = 0.5 * (hFlat[ai * n + aj] + hFlat[aj * n + ai])
				if (!hij.isFinite()) return SchurResult(Double.POSITIVE_INFINITY, true)
				val v = hij * di * d[j]
				hn[iOff + j] = v
				hn[j * m + i] = v
				val vr = if (i == j) v + ridge else v
				hnReg[iOff + j] = vr
				hnReg[j * m + i] = vr
			}
		}

		val solN = DoubleArray(m)
		val lBuf = DoubleArray(m * m)
		if (IkMath.solveSpdCholeskyInPlace(m, hnReg, qn, solN, lBuf, regEps = 1e-15, strictSpd = true)) {
			var v = 0.0
			for (i in 0 until m) v += qn[i] * solN[i]
			if (v.isFinite() && v >= 0.0) return SchurResult(v, false)
		}

		val eigs = DoubleArray(m)
		val vecs = DoubleArray(m * m)
		if (!IkMath.cyclicJacobiSymmetric(m, hn, 0, eigs, lBuf, vecs, ascending = true, maxSweeps = 45)) {
			return SchurResult(Double.POSITIVE_INFINITY, true)
		}
		var maxAbs = 0.0
		for (i in 0 until m) {
			val av = abs(eigs[i])
			if (av > maxAbs) maxAbs = av
		}
		val tol = max(1e-8, 1e-10 * maxAbs)
		var v = 0.0
		for (col in 0 until m) {
			val ev = eigs[col]
			if (ev <= tol) continue
			var proj = 0.0
			for (r in 0 until m) proj += vecs[r * m + col] * qn[r]
			v += (proj * proj) / max(ev, tol)
		}
		return SchurResult(v, !v.isFinite() || v <= 0.0)
	}

	/**
	 * Exact scalar Schur complement `H_aa - H_ab H_bb^{-1} H_ba` on active free nuisances,
	 * matching `r12_strap_offsets_obs.py::_schur_scalar_info`.
	 */
	internal fun schurScalarInfo(
		n: Int,
		hFlat: DoubleArray,
		aIdx: Int,
		pinnedMask: BooleanArray? = null,
		ridge: Double = 1e-8,
		diagTol: Double = 1e-10,
	): SchurResult {
		if (n <= 0 || aIdx !in 0 until n || hFlat.size < n * n) {
			return SchurResult(0.0, true)
		}
		if (pinnedMask != null && aIdx < pinnedMask.size && pinnedMask[aIdx]) {
			return SchurResult(Double.POSITIVE_INFINITY, false)
		}
		val hAA = hFlat[aIdx * n + aIdx]
		if (!hAA.isFinite() || hAA <= diagTol) return SchurResult(0.0, true)
		if (n <= 1) return SchurResult(hAA, false)

		var m = 0
		for (j in 0 until n) {
			if (j == aIdx) continue
			val pin = pinnedMask != null && j < pinnedMask.size && pinnedMask[j]
			val dj = hFlat[j * n + j]
			if (!pin && dj.isFinite() && dj > diagTol) m++
		}
		if (m == 0) return SchurResult(hAA, false)

		val bIdx = IntArray(m)
		var k = 0
		for (j in 0 until n) {
			if (j == aIdx) continue
			val pin = pinnedMask != null && j < pinnedMask.size && pinnedMask[j]
			val dj = hFlat[j * n + j]
			if (!pin && dj.isFinite() && dj > diagTol) bIdx[k++] = j
		}

		val d = DoubleArray(m)
		val gn = DoubleArray(m)
		for (i in 0 until m) {
			val bi = bIdx[i]
			val hab = 0.5 * (hFlat[aIdx * n + bi] + hFlat[bi * n + aIdx])
			val diag = hFlat[bi * n + bi]
			if (!hab.isFinite() || !diag.isFinite()) return SchurResult(0.0, true)
			d[i] = 1.0 / sqrt(max(diag, 1e-30))
			gn[i] = hab * d[i]
		}

		val hn = DoubleArray(m * m)
		val hnReg = DoubleArray(m * m)
		for (i in 0 until m) {
			val bi = bIdx[i]
			val di = d[i]
			val iOff = i * m
			for (j in i until m) {
				val bj = bIdx[j]
				val hij = 0.5 * (hFlat[bi * n + bj] + hFlat[bj * n + bi])
				if (!hij.isFinite()) return SchurResult(0.0, true)
				val v = hij * di * d[j]
				hn[iOff + j] = v
				hn[j * m + i] = v
				val vr = if (i == j) v + ridge else v
				hnReg[iOff + j] = vr
				hnReg[j * m + i] = vr
			}
		}

		val zn = DoubleArray(m)
		val lBuf = DoubleArray(m * m)
		var info: Double
		var singular = false
		if (IkMath.solveSpdCholeskyInPlace(m, hnReg, gn, zn, lBuf, regEps = 1e-15, strictSpd = true)) {
			var quad = 0.0
			for (i in 0 until m) quad += gn[i] * zn[i]
			info = hAA - quad
		} else {
			singular = true
			val eigs = DoubleArray(m)
			val vecs = DoubleArray(m * m)
			if (!IkMath.cyclicJacobiSymmetric(m, hn, 0, eigs, lBuf, vecs, ascending = true, maxSweeps = 45)) {
				return SchurResult(0.0, true)
			}
			var maxAbs = 0.0
			for (i in 0 until m) {
				val av = abs(eigs[i])
				if (av > maxAbs) maxAbs = av
			}
			val tol = max(1e-8, 1e-10 * maxAbs)
			var quad = 0.0
			for (col in 0 until m) {
				val ev = eigs[col]
				if (ev <= tol) continue
				var proj = 0.0
				for (r in 0 until m) proj += vecs[r * m + col] * gn[r]
				quad += (proj * proj) / max(ev, tol)
			}
			info = hAA - quad
		}

		if (!info.isFinite() || info < 0.0) {
			info = 0.0
			singular = true
		}
		return SchurResult(info, singular)
	}

	/**
	 * TSVD action rule: when `globalRoomYawObs` is false, hold `psiBody0ExportRad` at
	 * `hmdYawStandRad` and shift exported `phiExportRad` by `dPsiHold` so `r_right`
	 * and local mount contrasts remain exact.
	 */
	internal fun applyProvisionalHoldExport(
		globalRoomYawObs: Boolean,
		hmdYawStandRad: Double,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
	): ProvisionalHoldExport {
		val status = if (globalRoomYawObs) "OBSERVED" else "PROVISIONAL_HOLD"
		val psiExport = if (globalRoomYawObs) r8.psiBody0Rad else hmdYawStandRad
		val dPsiHold = IkMath.wrapRad(psiExport - r8.psiBody0Rad)

		val phiExport = DoubleArray(NUM_IMU)
		val rRightExport = Array(NUM_IMU) { IkMath.identityMat3() }
		val rY = DoubleArray(9)
		val rTilt = DoubleArray(9)

		for (s in r8.activeImus) {
			phiExport[s] = IkMath.wrapRad(r8.phiRad[s] + dPsiHold)
			IkMath.rotYMat3(psiExport + r8.dyRad[s] - phiExport[s], rY, 0)
			IkMath.so3Exp(r8.dxRad[s], 0.0, r8.dzRad[s], rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rRightExport[s], 0)
		}
		for (side in 0..1) {
			val arm = r9.bySide(side)
			if (!arm.solved) continue
			val s = arm.imuSlot
			phiExport[s] = IkMath.wrapRad(arm.phiRad + dPsiHold)
			IkMath.rotYMat3(psiExport + arm.dyRad - phiExport[s], rY, 0)
			IkMath.so3Exp(arm.dxRad, 0.0, arm.dzRad, rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rRightExport[s], 0)
		}

		return ProvisionalHoldExport(
			status = status,
			psiBody0ExportRad = psiExport,
			phiExportRad = phiExport,
			rRightExport = rRightExport,
		)
	}

	// =========================================================================
	// Internal Math & Utility Helpers
	// =========================================================================

	private fun computeBodyHessianSafe(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy?,
		r8: CalibV34BodyResult,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
	): CalibV34BodyHessian {
		if (bodyBand != null) {
			return CalibV34BodySolver.computeBodyHessianForR12(
				precond, polarity, regimes, balance, coarse, bodyBand, config, segmentMask, r8,
			)
		}
		var mask = 1 shl S_HEAD
		for (s in r8.activeImus) mask = mask or (1 shl imuToSensor(s))
		val tempBand = CalibV34Precond.buildBandCopy(
			precond,
			BAND_BODY_3_5HZ,
			sensorMask = mask,
			includeQuat = false,
			includeK = true,
		)
		return try {
			CalibV34BodySolver.computeBodyHessianForR12(
				precond, polarity, regimes, balance, coarse, tempBand, config, segmentMask, r8,
			)
		} finally {
			tempBand.release()
		}
	}

	private fun buildAnatUPrior(pSlot: Int, cSlot: Int, bones: DoubleArray): DoubleArray {
		val lCh = max(0.10, bones[BONE_UPPER_CHEST] + bones[BONE_CHEST])
		val lWa = max(0.05, bones[BONE_WAIST])
		val lHp = max(0.02, bones[BONE_HIP])
		val lTh = max(0.10, bones[BONE_UPPER_LEG])
		val lLl = max(0.10, bones[BONE_LOWER_LEG])
		val lUa = max(0.10, bones[BONE_UPPER_ARM])
		val wh = 0.5 * bones[BONE_HIPS_WIDTH]
		val ws = 0.5 * max(0.20, bones[BONE_SHOULDERS_WIDTH])
		return when {
			pSlot == IMU_CHEST && cSlot == IMU_WAIST ->
				doubleArrayOf(0.0, -0.5 * lCh, 0.115, 0.0, 0.5 * lWa, -0.055)

			pSlot == IMU_WAIST && cSlot == IMU_HIP ->
				doubleArrayOf(0.0, -0.062, -0.025, 0.0, 0.032, -0.032)

			pSlot == IMU_CHEST && cSlot == IMU_HIP ->
				doubleArrayOf(0.0, -min(0.40, 0.5 * (lWa + lCh)), 0.0, 0.0, min(0.40, 0.5 * (lHp + lWa)), 0.0)

			pSlot == IMU_HIP && cSlot == IMU_L_TH ->
				doubleArrayOf(-0.9 * wh, -0.065, -0.105, 0.0, 0.65 * lTh, 0.040)

			pSlot == IMU_HIP && cSlot == IMU_R_TH ->
				doubleArrayOf(0.9 * wh, -0.065, -0.105, 0.0, 0.65 * lTh, 0.040)

			(pSlot == IMU_L_TH && cSlot == IMU_L_SH) || (pSlot == IMU_R_TH && cSlot == IMU_R_SH) ->
				doubleArrayOf(0.0, -0.26 * lTh, 0.055, 0.0, 0.70 * lLl, -0.045)

			pSlot == IMU_CHEST && cSlot == IMU_L_UA ->
				doubleArrayOf(-0.9 * ws, 0.22 * lCh, 0.130, 0.055, 0.48 * lUa, -0.025)

			pSlot == IMU_CHEST && cSlot == IMU_R_UA ->
				doubleArrayOf(0.9 * ws, 0.22 * lCh, 0.130, -0.055, 0.48 * lUa, -0.025)

			else -> DoubleArray(6)
		}
	}

	private fun buildSlotTransform(
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		regimes: CalibV34RegimesResult,
		slot: Int,
	): SlotTransform? {
		val isBody = r8.activeImus.any { it == slot }
		val rY = DoubleArray(9)
		val rTilt = DoubleArray(9)
		val rRight = DoubleArray(9)
		val mMat = DoubleArray(9)
		if (isBody) {
			val phi = r8.phiRad[slot]
			val dy = r8.dyRad[slot]
			val dx = r8.dxRad[slot]
			val dz = r8.dzRad[slot]
			IkMath.rotYMat3(r8.psiBody0Rad + dy - phi, rY, 0)
			IkMath.so3Exp(dx, 0.0, dz, rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rRight, 0)
			val rStand = r8.rStand[slot]
			IkMath.mat3MulTransA(rStand, 0, rRight, 0, mMat, 0)
			return SlotTransform(
				imuSlot = slot,
				phiRad = phi,
				rRight = rRight,
				rStand = rStand,
				mMat = mMat,
				driftMode = r8.driftMode,
				knotT = r8.knotT,
				driftCoeffs = r8.driftCoeffs[slot],
				driftActive = r8.driftActive[slot],
			)
		}
		val side = when (slot) {
			IMU_L_UA -> 0
			IMU_R_UA -> 1
			else -> return null
		}
		val arm = r9.bySide(side)
		val armRs = arm.rStandUa
		val rStandCand = if (
			arm.solved &&
			armRs != null &&
			armRs.size >= 9 &&
			armRs[0].isFinite() &&
			armRs[3].isFinite() &&
			armRs[6].isFinite() &&
			armRs[0] * armRs[0] + armRs[3] * armRs[3] + armRs[6] * armRs[6] > 0.5
		) {
			armRs
		} else {
			regimes.rStand[slot]
		}
		val rStand = if (
			rStandCand[0] * rStandCand[0] + rStandCand[3] * rStandCand[3] + rStandCand[6] * rStandCand[6] > 0.5
		) {
			rStandCand
		} else {
			r8.rStand[slot]
		}
		if (!arm.solved) {
			val phi = if (r8.phiRad[slot].isFinite()) r8.phiRad[slot] else 0.0
			IkMath.rotYMat3(r8.psiBody0Rad - phi, rRight, 0)
			IkMath.mat3MulTransA(rStand, 0, rRight, 0, mMat, 0)
			return SlotTransform(
				imuSlot = slot,
				phiRad = phi,
				rRight = rRight,
				rStand = rStand,
				mMat = mMat,
				driftMode = "zero",
				knotT = DoubleArray(0),
				driftCoeffs = DoubleArray(0),
				driftActive = false,
			)
		}
		IkMath.rotYMat3(r8.psiBody0Rad + arm.dyRad - arm.phiRad, rY, 0)
		IkMath.so3Exp(arm.dxRad, 0.0, arm.dzRad, rTilt, 0)
		IkMath.mat3Mul(rY, 0, rTilt, 0, rRight, 0)
		IkMath.mat3MulTransA(rStand, 0, rRight, 0, mMat, 0)
		return SlotTransform(
			imuSlot = slot,
			phiRad = arm.phiRad,
			rRight = rRight,
			rStand = rStand,
			mMat = mMat,
			driftMode = arm.driftMode,
			knotT = arm.knotT,
			driftCoeffs = arm.driftCoeffs,
			driftActive = arm.driftActive,
		)
	}

	private fun evalSlotDrift(tr: SlotTransform, tS: Double, t0S: Double): Double {
		if (!tr.driftActive || tr.driftMode == "zero" || tr.driftCoeffs.isEmpty()) return 0.0
		val coeffs = tr.driftCoeffs
		if (tr.driftMode == "linear" && coeffs.size == 1) {
			return coeffs[0] * (tS - t0S)
		}
		val kt = tr.knotT
		val nk = kt.size
		if (nk == 0) return 0.0
		if (coeffs.size == nk) {
			return interpLinear(tS, kt, coeffs)
		}
		if (coeffs.size == nk - 1) {
			var fixedK = 0
			var bestDist = abs(kt[0] - t0S)
			for (i in 1 until nk) {
				val d = abs(kt[i] - t0S)
				if (d < bestDist) {
					bestDist = d
					fixedK = i
				}
			}
			val full = DoubleArray(nk)
			var c = 0
			for (i in 0 until nk) {
				full[i] = if (i == fixedK) 0.0 else coeffs[c++]
			}
			return interpLinear(tS, kt, full)
		}
		return 0.0
	}

	private fun evalWorldRotAt(
		sens: CalibV34PrecondSensor,
		tr: SlotTransform,
		t: Int,
		t0S: Double,
		out9: DoubleArray,
	) {
		val rG = DoubleArray(9)
		val rBody = DoubleArray(9)
		val rY = DoubleArray(9)
		IkMath.quatToMat3(
			sens.qx[t].toDouble(),
			sens.qy[t].toDouble(),
			sens.qz[t].toDouble(),
			sens.qw[t].toDouble(),
			rG,
			0,
		)
		// R_g * (R_stand^T * r_right) = R_g * tr.mMat
		IkMath.mat3Mul(rG, 0, tr.mMat, 0, rBody, 0)
		val ang = tr.phiRad - evalSlotDrift(tr, t * DT_GRID, t0S)
		IkMath.rotYMat3(ang, rY, 0)
		IkMath.mat3Mul(rY, 0, rBody, 0, out9, 0)
	}

	private fun mulKRawByMat3(kArr: Array<FloatArray>, t: Int, m: DoubleArray, out9: DoubleArray) {
		val k00 = kArr[0][t].toDouble()
		val k01 = kArr[1][t].toDouble()
		val k02 = kArr[2][t].toDouble()
		val k10 = kArr[3][t].toDouble()
		val k11 = kArr[4][t].toDouble()
		val k12 = kArr[5][t].toDouble()
		val k20 = kArr[6][t].toDouble()
		val k21 = kArr[7][t].toDouble()
		val k22 = kArr[8][t].toDouble()
		out9[0] = k00 * m[0] + k01 * m[3] + k02 * m[6]
		out9[1] = k00 * m[1] + k01 * m[4] + k02 * m[7]
		out9[2] = k00 * m[2] + k01 * m[5] + k02 * m[8]
		out9[3] = k10 * m[0] + k11 * m[3] + k12 * m[6]
		out9[4] = k10 * m[1] + k11 * m[4] + k12 * m[7]
		out9[5] = k10 * m[2] + k11 * m[5] + k12 * m[8]
		out9[6] = k20 * m[0] + k21 * m[3] + k22 * m[6]
		out9[7] = k20 * m[1] + k21 * m[4] + k22 * m[7]
		out9[8] = k20 * m[2] + k21 * m[5] + k22 * m[8]
	}

	private fun isSampleFinite(s: CalibV34BandSensor, kArr: Array<FloatArray>, t: Int): Boolean {
		if (!s.ax[t].isFinite() || !s.ay[t].isFinite() || !s.az[t].isFinite()) return false
		for (i in 0 until 9) {
			if (!kArr[i][t].isFinite()) return false
		}
		return true
	}

	private fun isObsOk(bandMask: ByteArray?, fallbackFlags: ByteArray, t: Int): Boolean {
		val f = bandMask ?: fallbackFlags
		return hasFlag(f, t, FLAG_OBSERVED)
	}

	private fun isDerivOk(bandMask: ByteArray?, fallbackFlags: ByteArray, t: Int): Boolean {
		val f = bandMask ?: fallbackFlags
		return hasFlag(f, t, FLAG_DERIV_OBS)
	}

	private fun interpLinear(x: Double, xs: DoubleArray, ys: DoubleArray): Double {
		val n = xs.size
		if (n == 0) return 0.0
		if (n == 1 || x <= xs[0]) return ys[0]
		if (x >= xs[n - 1]) return ys[n - 1]
		var lo = 0
		var hi = n - 1
		while (hi - lo > 1) {
			val mid = (lo + hi) ushr 1
			if (xs[mid] <= x) lo = mid else hi = mid
		}
		val denom = xs[hi] - xs[lo]
		if (denom <= 1e-12) return ys[lo]
		val f = (x - xs[lo]) / denom
		return ys[lo] + f * (ys[hi] - ys[lo])
	}

	private fun medianFloatInPlace(buf: FloatArray, count: Int): Double {
		if (count <= 0) return Double.NaN
		Arrays.sort(buf, 0, count)
		val mid = count ushr 1
		return if ((count and 1) == 1) {
			buf[mid].toDouble()
		} else {
			0.5 * (buf[mid - 1].toDouble() + buf[mid].toDouble())
		}
	}

	private fun sigmoid(x: Double): Double {
		val xc = x.coerceIn(-40.0, 40.0)
		return 1.0 / (1.0 + exp(-xc))
	}

	private fun smoothstep(x: Double): Double {
		val t = x.coerceIn(0.0, 1.0)
		return t * t * (3.0 - 2.0 * t)
	}

	private fun clampRadialXZ(v: DoubleArray, off: Int, maxRad: Double) {
		val rad = hypot(v[off], v[off + 2])
		if (rad > maxRad && rad > 1e-12) {
			val sc = maxRad / rad
			v[off] *= sc
			v[off + 2] *= sc
		}
	}

	private fun clampNorm3(v: DoubleArray, off: Int, maxNorm: Double) {
		val n = sqrt(v[off] * v[off] + v[off + 1] * v[off + 1] + v[off + 2] * v[off + 2])
		if (n > maxNorm && n > 1e-12) {
			val sc = maxNorm / n
			v[off] *= sc
			v[off + 1] *= sc
			v[off + 2] *= sc
		}
	}

	private fun symmetrizeInPlace(n: Int, a: DoubleArray) {
		for (i in 0 until n) {
			val iOff = i * n
			for (j in i + 1 until n) {
				val v = a[iOff + j]
				a[j * n + i] = v
			}
		}
	}
}

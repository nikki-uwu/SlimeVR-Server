package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.ALL_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_BRIDGED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DISCARDED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_FILT_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.GRID_HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BANDS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_OPT
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SUBSYS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_L
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_R
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_LOWER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_STRAP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_SVF_BODY
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Brick 2 (Stage R5 + R6): Scale-free continuous motion regimes, glance-safe
 * StandAnchor, blind Auto-ID (R5), and rate-invariant DenseWeight pose-space
 * balancing + band/paired tail masks (R6).
 */
internal object CalibV34Regimes {

	private const val EPS = 1e-9
	private const val EPS12 = 1e-12
	private const val RAD_TO_DEG = 180.0 / PI
	private const val DEG_TO_RAD = PI / 180.0
	private const val MIN_HEIGHT_SCALE_M = 0.80
	private const val REF_DROP_HEIGHT_M = 1.60
	private const val MAX_POSTURE_GAP_S = 0.35
	private const val R2_HALF_WIN_S = 0.25

	// Clean monotonic Gaussian shank-pendulum likelihood scales (4.2 Hz strap data)
	private const val FC_SIGMA_A = 0.85
	private const val FC_SIGMA_W = 0.90
	private const val FC_GYRO_ONLY_W = 0.85 * 0.90
	private const val AS_SIGMA_A = 0.35
	private const val AS_SIGMA_W = 0.30
	private const val AS_GYRO_ONLY_W = 0.85 * 0.30

	// Clean local velocity-canceling support scales (4.2 Hz strap data)
	private const val LM_ACC_SCALE = 0.45
	private const val LM_QUIET_RATE = 0.22
	private const val LM_FLEX_RATE = 0.55
	private const val LM_STEP_S = 0.50
	private const val LM_SHORT_S = 0.20

	// Legacy R5 Fix B in-place bend relaxation (True in v4.1)
	private const val LEGACY_IN_PLACE_BEND_RELAXATION = true

	// Auto-ID VarPro parameters (exact match to r5_regimes_autoid.py)
	private const val AUTOID_N_YAW = 12
	private const val AUTOID_RIDGE = 0.05
	private const val AUTOID_U_CAP_M = 0.55
	private const val AUTOID_EXC_MPS2 = 0.35
	private const val AUTOID_MIN_EXC = 30
	private const val AUTOID_MAX_EXC = 220
	private const val AUTOID_FALLBACK_TOP = 120
	private const val AUTOID_LR_MIN_M = 0.06
	private const val AUTOID_LR_SNR_THRESH = 15.0

	// R6 DenseWeight constants (exact match to r6_pose_balance.py)
	private const val DEFAULT_MIN_RUN_S = 0.30
	private const val VOXEL_PHASE = 0.371293847
	private const val CUTOFF_SIGMA = 3.5
	private const val BIN_SCALE = 0.08
	private const val MAX_EXACT_N = 3600
	private const val MAX_VOXELS = 5000
	private const val KD_LEAF_SIZE = 16
	private const val KD_PERM_MAX_BYTES = 1_048_576L
	private const val KD_PAR_MIN_VOX = 256
	private const val KD_PAR_CHUNK = 64

	@Volatile
	internal var kdPermEnabled: Boolean = true

	private val SUBSYS_H = doubleArrayOf(0.14, 0.14, 0.14, 0.14, 0.16, 0.18)

	// Canonical Auto-ID slot placement order (optical anchors first)
	private val AUTOID_SLOT_ORDER = intArrayOf(
		IMU_CHEST, IMU_L_UA, IMU_R_UA, IMU_WAIST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH,
	)

	// R5 body IMU subset (order matches r5_regimes_autoid.py)
	private val REGIME_BODY_IMUS = intArrayOf(
		IMU_CHEST,
		IMU_WAIST,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
		IMU_L_SH,
		IMU_R_SH,
	)

	// R6 strap cloud IMU subset
	private val STRAP_CLOUD_SENSORS = intArrayOf(
		S_CHEST,
		S_HIP,
		S_L_TH,
		S_R_TH,
		S_L_SH,
		S_R_SH,
	)

	// =========================================================================
	// Public Entry Points
	// =========================================================================

	fun runRegimesAndAutoId(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarity: CalibV34PolarityResult,
		runAutoid: Boolean = false,
		standAnchorOverride: UnifiedCalibrationSolver.StandAnchorInput? = null,
		strapBand: CalibV34BandCopy? = null,
	): CalibV34RegimesResult {
		val n = precond.nGrid
		val yStandOverrideM = if (standAnchorOverride != null &&
			standAnchorOverride.yStandM.isFinite() &&
			standAnchorOverride.yStandM > 0.3
		) {
			standAnchorOverride.yStandM
		} else {
			Double.NaN
		}
		val hmd = computeHmdKinematics(precond, yStandOverrideM)

		// 1. Per-IMU world omega RMS (deg/s) on strap_4_2hz (streamed 1 sensor at a time if null)
		val omSq = FloatArray(n)
		val omCnt = IntArray(n)
		val omSqClean = FloatArray(n)
		val omCntClean = IntArray(n)
		val bodyImuOmMag = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuAMag = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuOmMagClean = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuAMagClean = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuOmOkClean = arrayOfNulls<BooleanArray>(NUM_IMU)
		val bodyImuAOkClean = arrayOfNulls<BooleanArray>(NUM_IMU)
		val bodyImuConn = BooleanArray(NUM_IMU)
		val bodyImuHasAcc = BooleanArray(NUM_IMU)
		val bodyImuFlags = arrayOfNulls<ByteArray>(NUM_IMU)
		// Only hold strapBand qx..qw when caller already passed strapBand; otherwise stream
		// one IMU at a time inside computeMotionRegimes (-7.6 MB live on 792 s captures).
		val bodyImuQx = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuQy = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuQz = arrayOfNulls<FloatArray>(NUM_IMU)
		val bodyImuQw = arrayOfNulls<FloatArray>(NUM_IMU)
		var lShStrapAcc: Array<FloatArray>? = null
		var rShStrapAcc: Array<FloatArray>? = null
		var nConnTotal = 0
		val sosScratch = SosFilterScratch()

		for (imu in ALL_IMU_ORDER) {
			val sIdx = imuToSensor(imu)
			val ps = precond.sensors[sIdx] ?: continue
			if (!ps.present) continue
			val provided = strapBand?.sensors?.get(sIdx)
			val bs = getOrStreamStrapSensor(ps, provided, computeAcc = (imu != IMU_L_UA && imu != IMU_R_UA), scratch = sosScratch)
			val obsCount = countFlag(bs.flags, FLAG_OBSERVED)
			if (obsCount < 30) continue
			nConnTotal++

			val qx = bs.qx ?: ps.qx
			val qy = bs.qy ?: ps.qy
			val qz = bs.qz ?: ps.qz
			val qw = bs.qw ?: ps.qw

			val isBodyRegime = imu != IMU_L_UA && imu != IMU_R_UA
			val omMagOut = if (isBodyRegime) FloatArray(n) else null
			val omMagCleanOut = if (isBodyRegime) FloatArray(n) else null
			val omOkCleanOut = if (isBodyRegime) BooleanArray(n) else null

			accumulateWorldOmegaStats(qx, qy, qz, qw, bs.flags, n, omSq, omCnt, null, omMagOut)
			accumulateWorldOmegaStatsClean(qx, qy, qz, qw, bs.flags, n, omSqClean, omCntClean, omMagCleanOut, omOkCleanOut)

			if (isBodyRegime) {
				bodyImuConn[imu] = true
				bodyImuHasAcc[imu] = ps.hasAcceleration
				bodyImuFlags[imu] = bs.flags
				bodyImuOmMag[imu] = omMagOut
				bodyImuOmMagClean[imu] = omMagCleanOut
				bodyImuOmOkClean[imu] = omOkCleanOut
				if (provided != null && provided.qx != null) {
					bodyImuQx[imu] = qx
					bodyImuQy[imu] = qy
					bodyImuQz[imu] = qz
					bodyImuQw[imu] = qw
				}
				val aMag = FloatArray(n)
				val aMagClean = FloatArray(n)
				val aOkClean = BooleanArray(n)
				if (ps.hasAcceleration) {
					val ax = bs.ax
					val ay = bs.ay
					val az = bs.az
					for (i in 0 until n) {
						val vx = ax[i].toDouble()
						val vy = ay[i].toDouble()
						val vz = az[i].toDouble()
						val fin = vx.isFinite() && vy.isFinite() && vz.isFinite()
						val mag = if (fin) sqrt(vx * vx + vy * vy + vz * vz).toFloat() else 0f
						aMag[i] = mag
						aMagClean[i] = mag
						aOkClean[i] = fin && hasFlag(bs.flags, i, FLAG_OBSERVED) && hasFlag(bs.flags, i, FLAG_CHUNK_OK)
					}
					if (imu == IMU_L_SH) lShStrapAcc = arrayOf(ax, ay, az)
					if (imu == IMU_R_SH) rShStrapAcc = arrayOf(ax, ay, az)
				}
				bodyImuAMag[imu] = aMag
				bodyImuAMagClean[imu] = aMagClean
				bodyImuAOkClean[imu] = aOkClean
			}
		}

		val imuOmOk = BooleanArray(n)
		val imuOmRmsDps = FloatArray(n)
		val imuOmOkClean = BooleanArray(n)
		val imuOmRmsCleanDps = FloatArray(n)
		val invConn = 1.0 / max(nConnTotal, 1).toDouble()
		val imuCoverageClean = FloatArray(n)
		for (i in 0 until n) {
			if (omCnt[i] > 0) {
				imuOmOk[i] = true
				imuOmRmsDps[i] = (sqrt(omSq[i].toDouble() / omCnt[i].toDouble()) * RAD_TO_DEG).toFloat()
			}
			if (omCntClean[i] > 0) {
				imuOmOkClean[i] = true
				imuOmRmsCleanDps[i] = (sqrt(omSqClean[i].toDouble() / omCntClean[i].toDouble()) * RAD_TO_DEG).toFloat()
			}
			imuCoverageClean[i] = (omCntClean[i].toDouble() * invConn).toFloat()
		}

		// 2. Glance-safe StandAnchor (legacy) & clean sustained-upright anchor
		val anchor = selectStandAnchor(hmd, imuOmRmsDps, imuOmOk, n)
		val anchorClean = selectStandAnchorClean(
			precond, hmd, bodyImuConn, bodyImuFlags, bodyImuQx, bodyImuQy, bodyImuQz, bodyImuQw,
			imuOmRmsCleanDps, imuOmOkClean, imuCoverageClean, sosScratch, n,
		)
		val i0 = if (standAnchorOverride != null && !standAnchorOverride.hasExplicitStandWindow) 0 else anchor.i0
		var hmdYawStandRad = anchor.hmdYawStandRad
		var yStandM = anchor.yStandM
		if (standAnchorOverride != null) {
			if (standAnchorOverride.hmdYawStandRad.isFinite()) {
				hmdYawStandRad = IkMath.wrapRad(standAnchorOverride.hmdYawStandRad)
			}
			if (standAnchorOverride.yStandM.isFinite() && standAnchorOverride.yStandM > 0.3) {
				yStandM = standAnchorOverride.yStandM
			}
		}

		// 3. R_stand per IMU (from geom at i0 or nearest valid, or StandAnchorInput override)
		val rStand = computeRStandPerImu(precond, i0, standAnchorOverride)
		if (standAnchorOverride != null && !standAnchorOverride.hasExplicitStandWindow) {
			hmdYawStandRad = refineLiveStandLockHmdYaw(precond, hmd, rStand, i0, hmdYawStandRad, yStandM)
		}

		val effAnchor = if (standAnchorOverride != null) {
			StandAnchorResult(
				i0 = i0,
				t0S = i0 * DT_GRID,
				hmdYawStandRad = hmdYawStandRad,
				yStandM = yStandM,
				bodyOmega035Dps = anchor.bodyOmega035Dps,
				anchorScoreTs = anchor.anchorScoreTs,
			)
		} else {
			anchor
		}

		// 4. Continuous [0, 1] motion regimes (legacy + isolated clean v4.1 curves)
		val reg = computeMotionRegimes(
			precond = precond,
			hmd = hmd,
			anchor = effAnchor,
			n = n,
			conn = bodyImuConn,
			hasAcc = bodyImuHasAcc,
			flagsArr = bodyImuFlags,
			qxArr = bodyImuQx,
			qyArr = bodyImuQy,
			qzArr = bodyImuQz,
			qwArr = bodyImuQw,
			omMagArr = bodyImuOmMag,
			aMagArr = bodyImuAMag,
			sosScratch = sosScratch,
		)
		// Release legacy per-IMU magnitude buffers before clean regimes to lower peak heap
		for (imu in 0 until NUM_IMU) {
			bodyImuOmMag[imu] = null
			bodyImuAMag[imu] = null
		}
		val cleanReg = computeCleanRegimes(
			precond = precond,
			polarity = polarity,
			hmd = hmd,
			anchorClean = anchorClean,
			n = n,
			conn = bodyImuConn,
			hasAcc = bodyImuHasAcc,
			flagsArr = bodyImuFlags,
			qxArr = bodyImuQx,
			qyArr = bodyImuQy,
			qzArr = bodyImuQz,
			qwArr = bodyImuQw,
			omMagCleanArr = bodyImuOmMagClean,
			omOkCleanArr = bodyImuOmOkClean,
			aMagCleanArr = bodyImuAMagClean,
			aOkCleanArr = bodyImuAOkClean,
			lShStrapAcc = lShStrapAcc,
			rShStrapAcc = rShStrapAcc,
			imuOmRmsCleanDps = imuOmRmsCleanDps,
			imuOmOkClean = imuOmOkClean,
			sosScratch = sosScratch,
		)
		// Release per-IMU regime scratch buffers before runBlindAutoId
		sosScratch.release()
		lShStrapAcc = null
		rShStrapAcc = null
		for (imu in 0 until NUM_IMU) {
			bodyImuFlags[imu] = null
			bodyImuQx[imu] = null
			bodyImuQy[imu] = null
			bodyImuQz[imu] = null
			bodyImuQw[imu] = null
			bodyImuOmMag[imu] = null
			bodyImuAMag[imu] = null
			bodyImuOmMagClean[imu] = null
			bodyImuAMagClean[imu] = null
			bodyImuOmOkClean[imu] = null
			bodyImuAOkClean[imu] = null
		}

		// 5. standMask = quietStandW > 0.5
		val standMask = BooleanArray(n) { reg.quietStandW[it] > 0.5f }
		val standMaskClean = BooleanArray(n) { cleanReg.quietStandCleanW[it] > 0.5f }

		// 6. Single-filtered, R4-aware Blind Auto-ID on body_3_5hz
		val autoid = if (runAutoid) {
			runBlindAutoId(precond, bodyBand, polarity, effAnchor.i0)
		} else {
			AutoIdOutcome(
				permToCanonical = IntArray(NUM_IMU) { it },
				identified = true,
				swapped = false,
				lrConfident = true,
				lrSnr = 0.0,
				margin = 0.0,
				armSidesKnown = true,
			)
		}

		// 7. Activity counters & per-IMU peak tilt diagnostics
		val diag = computeRegimeDiagnostics(precond, hmd, reg, rStand, hmdYawStandRad, n)

		return CalibV34RegimesResult(
			nGrid = n,
			standAnchorIdx = i0,
			hmdYawStandRad = hmdYawStandRad,
			yStandM = yStandM,
			heightScaleM = hmd.heightScaleM,
			standMask = standMask,
			rStand = rStand,
			bodyStillW = reg.bodyStillW,
			nonSeatedW = reg.nonSeatedW,
			plantedLW = reg.plantedLW,
			plantedRW = reg.plantedRW,
			walkSwingW = reg.walkSwingW,
			bendExcW = reg.bendExcW,
			dropFrac = hmd.dropFrac,
			vXzMps = hmd.vXzMps,
			thighLCos = reg.thighLCos,
			thighRCos = reg.thighRCos,
			autoidPermToCanonical = autoid.permToCanonical,
			autoidIdentified = autoid.identified,
			autoidSwapped = autoid.swapped,
			autoidLrConfident = autoid.lrConfident,
			autoidLrSnr = autoid.lrSnr,
			autoidMargin = autoid.margin,
			autoidArmSidesKnown = autoid.armSidesKnown,
			squatBendFrames = diag.squatBendFrames,
			headTurnFrames = diag.headTurnFrames,
			walkFwdSamples = diag.walkFwdSamples,
			peakTiltDeg = diag.peakTiltDeg,
			standAnchorCleanIdx = anchorClean.i0,
			hmdYawStandCleanRad = anchorClean.hmdYawStandRad,
			yStandCleanM = anchorClean.yStandM,
			standMaskClean = standMaskClean,
			footContactLW = cleanReg.footContactLW,
			footContactRW = cleanReg.footContactRW,
			ankleStillLW = cleanReg.ankleStillLW,
			ankleStillRW = cleanReg.ankleStillRW,
			supportWithMotionLW = cleanReg.supportWithMotionLW,
			supportWithMotionRW = cleanReg.supportWithMotionRW,
			stancePostureW = cleanReg.stancePostureW,
			supportLW = cleanReg.supportLW,
			supportRW = cleanReg.supportRW,
			pivotFixedLW = cleanReg.pivotFixedLW,
			pivotFixedRW = cleanReg.pivotFixedRW,
			rollingLW = cleanReg.rollingLW,
			rollingRW = cleanReg.rollingRW,
			shankStillLW = cleanReg.shankStillLW,
			shankStillRW = cleanReg.shankStillRW,
			swingLW = cleanReg.swingLW,
			swingRW = cleanReg.swingRW,
			walkMotionW = cleanReg.walkMotionW,
			nonSeatedCleanW = cleanReg.nonSeatedCleanW,
			nonSeatedCleanLW = cleanReg.nonSeatedCleanLW,
			nonSeatedCleanRW = cleanReg.nonSeatedCleanRW,
			bodyStillCleanW = cleanReg.bodyStillCleanW,
			quietStandCleanW = cleanReg.quietStandCleanW,
			bendExcCleanW = cleanReg.bendExcCleanW,
			chestSagGuardCleanW = cleanReg.chestSagGuardCleanW,
			walkMotionValid = cleanReg.walkMotionValid,
			pivotValidL = cleanReg.pivotValidL,
			pivotValidR = cleanReg.pivotValidR,
			nonSeatedLW = reg.nonSeatedLW,
			nonSeatedRW = reg.nonSeatedRW,
			chestSagGuardW = reg.chestSagGuardW,
			lyingOnlyClip = cleanReg.lyingOnlyClip,
			anchorScoreTs = effAnchor.anchorScoreTs,
			standAnchorCleanUsedFallback = anchorClean.usedFallback,
			autoidReason = autoid.reason,
			autoidWithheldSamples = autoid.withheldSamples,
			autoidConfirmationMargin = autoid.confirmationMargin,
		)
	}

	fun runPoseBalance(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bodyBand: CalibV34BandCopy,
		armBand: CalibV34BandCopy?,
		strapBand: CalibV34BandCopy?,
		alpha: Double = 1.0,
		rhoFloorS: Double = 0.0375,
		polarity: CalibV34PolarityResult? = null,
	): CalibV34BalanceResult {
		val n = precond.nGrid
		val dtS = DT_GRID
		val fsHz = GRID_HZ

		val bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) }
		val bands: Array<CalibV34BandCopy?> = arrayOf(null, bodyBand, armBand, strapBand)
		for (b in 0 until NUM_BANDS) {
			buildSingleBandMasks(precond, bands[b], b, fsHz, bandMasks[b])
		}

		val pairedMasks = buildPairedMasks(bandMasks, n)

		val subsystems = arrayOfNulls<CalibV34SubsysBalance>(NUM_SUBSYS)
		subsystems[SUBSYS_LOWER] = applyPreserveOtherPairs(
			"lower",
			buildAndBalanceLower(precond, regimes, bandMasks, n, dtS, alpha, rhoFloorS),
			bandMasks,
			precond,
			polarity,
			dtS,
			rhoFloorS,
		)
		subsystems[SUBSYS_HEAD] = buildAndBalanceHead(precond, regimes, bandMasks, n, dtS, alpha, rhoFloorS)
		subsystems[SUBSYS_ARM_L] = buildAndBalanceArm(
			precond, regimes, bandMasks, pairedMasks, n, dtS, alpha, rhoFloorS,
			S_L_UA, S_L_CTRL, "arm_L_ch_a_ok", SUBSYS_ARM_L,
		)
		subsystems[SUBSYS_ARM_R] = buildAndBalanceArm(
			precond, regimes, bandMasks, pairedMasks, n, dtS, alpha, rhoFloorS,
			S_R_UA, S_R_CTRL, "arm_R_ch_a_ok", SUBSYS_ARM_R,
		)
		subsystems[SUBSYS_SVF_BODY] = applyPreserveOtherPairs(
			"svf_body",
			buildAndBalanceSvfBody(precond, regimes, bandMasks, n, dtS, alpha, rhoFloorS),
			bandMasks,
			precond,
			polarity,
			dtS,
			rhoFloorS,
		)
		subsystems[SUBSYS_STRAP] = applyPreserveOtherPairs(
			"strap",
			buildAndBalanceStrap(precond, regimes, strapBand, bandMasks, n, dtS, alpha, rhoFloorS),
			bandMasks,
			precond,
			polarity,
			dtS,
			rhoFloorS,
		)

		return CalibV34BalanceResult(
			nGrid = n,
			dtS = dtS,
			bandMasks = bandMasks,
			pairedMasks = pairedMasks,
			subsystems = Array(NUM_SUBSYS) { subsystems[it]!! },
		)
	}

	// =========================================================================
	// Shared Internal Helpers (also reused by CalibV34Coarse)
	// =========================================================================

	internal fun computeHmdYawRateDps(precond: CalibV34PrecondResult): FloatArray {
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD] ?: return FloatArray(n)
		val rawRate = FloatArray(n)
		val omOk = BooleanArray(n)
		computeSingleSensorOmegaMagAndYaw(head.qx, head.qy, head.qz, head.qw, head.flags, n, null, rawRate, omOk)
		val out = FloatArray(n)
		maskedBoxMean(rawRate, omOk, 0.25, GRID_HZ, 0.0, out, null)
		return out
	}

	private class SosFilterScratch {
		var tmpA: DoubleArray = DoubleArray(0)
		var extBuf: DoubleArray = DoubleArray(0)
		var rLinChunk: Array<FloatArray>? = null

		fun ensureTmpA(len: Int): DoubleArray {
			if (tmpA.size < len) tmpA = DoubleArray(len)
			return tmpA
		}

		fun ensureExt(len: Int): DoubleArray {
			if (extBuf.size < len) extBuf = DoubleArray(len)
			return extBuf
		}

		fun ensureRLin(len: Int): Array<FloatArray> {
			val cur = rLinChunk
			if (cur != null && cur[0].size >= len) return cur
			val next = Array(9) { FloatArray(len) }
			rLinChunk = next
			return next
		}

		fun release() {
			tmpA = DoubleArray(0)
			extBuf = DoubleArray(0)
			rLinChunk = null
		}
	}

	internal fun filterSingleSensorSos(
		ps: CalibV34PrecondSensor,
		band: Int,
		kindSvf4: Boolean,
		fcHz: Double,
		tailS: Double,
		computeK: Boolean,
	): CalibV34BandSensor = filterSingleSensorSosImpl(
		ps = ps,
		band = band,
		kindSvf4 = kindSvf4,
		fcHz = fcHz,
		tailS = tailS,
		computeK = computeK,
		computeAcc = true,
		computeOmega = true,
		scratch = null,
	)

	private fun filterSingleSensorSosImpl(
		ps: CalibV34PrecondSensor,
		band: Int,
		kindSvf4: Boolean,
		fcHz: Double,
		tailS: Double,
		computeK: Boolean,
		computeAcc: Boolean,
		computeOmega: Boolean,
		scratch: SosFilterScratch?,
	): CalibV34BandSensor {
		val n = ps.nGrid
		val sos = buildBandSosCoeffs(kindSvf4, fcHz, GRID_HZ)
		val wantPad = max(12, (3.0 / (2.0 * PI * fcHz) * GRID_HZ).roundToInt())
		val tailN = (tailS * GRID_HZ).roundToInt()
		val minLen = max(12, 2 * tailN + 4)

		val ax = if (computeAcc) FloatArray(n) else FloatArray(0)
		val ay = if (computeAcc) FloatArray(n) else FloatArray(0)
		val az = if (computeAcc) FloatArray(n) else FloatArray(0)
		val qxOut = FloatArray(n)
		val qyOut = FloatArray(n)
		val qzOut = FloatArray(n)
		val qwOut = FloatArray(n)
		val omMagOut = if (computeOmega) FloatArray(n) { Float.NaN } else null
		val kOut = if (computeK) Array(9) { FloatArray(n) } else null

		// Convert geom quats to 9 scalar R_lin channels one chunk at a time
		val flagsIn = ps.flags
		val flagsOut = ByteArray(n)
		val runs = findContiguousRuns(flagsIn, FLAG_CHUNK_OK)
		val maxRun = maxRunLength(runs)
		val tmpA = scratch?.ensureTmpA(maxRun) ?: DoubleArray(maxRun)
		val extBuf = scratch?.ensureExt(maxRun + 2 * wantPad + 4) ?: DoubleArray(maxRun + 2 * wantPad + 4)
		val r9 = DoubleArray(9)
		val workMtM = DoubleArray(9)
		val workA9 = DoubleArray(9)
		val workV9 = DoubleArray(9)
		val workEigs3 = DoubleArray(3)
		val rOut9 = DoubleArray(9)
		val q4 = DoubleArray(4)

		// Copy initial flags
		for (i in 0 until n) {
			flagsOut[i] = flagsIn[i]
		}

		// Filter each contiguous chunk_ok run
		for (rIdx in runs.indices step 2) {
			val s = runs[rIdx]
			val e = runs[rIdx + 1]
			val m = e - s
			if (m <= 0) continue
			val padLen = min(m - 1, wantPad)

			// Filter 9 R_lin channels into a per-chunk 9*m buffer (reused via scratch when provided)
			val rLinChunk = scratch?.ensureRLin(m) ?: Array(9) { FloatArray(m) }
			for (k in 0 until m) {
				val i = s + k
				IkMath.quatToMat3(
					ps.qx[i].toDouble(),
					ps.qy[i].toDouble(),
					ps.qz[i].toDouble(),
					ps.qw[i].toDouble(),
					r9,
					0,
				)
				for (c in 0 until 9) rLinChunk[c][k] = r9[c].toFloat()
			}
			if (m >= 12) {
				for (c in 0 until 9) {
					val arr = rLinChunk[c]
					for (k in 0 until m) tmpA[k] = arr[k].toDouble()
					sosFiltFilt2Pass(sos, tmpA, tmpA, extBuf, m, padLen)
					for (k in 0 until m) arr[k] = tmpA[k].toFloat()
				}
			}

			// Compute K = d2(R_lin)/dt2 on unprojected R_lin if requested
			if (kOut != null && m >= 3) {
				val invDt2 = 1.0 / (DT_GRID * DT_GRID)
				for (c in 0 until 9) {
					val src = rLinChunk[c]
					val dst = kOut[c]
					for (k in 1 until m - 1) {
						dst[s + k] = ((src[k + 1].toDouble() - 2.0 * src[k].toDouble() + src[k - 1].toDouble()) * invDt2).toFloat()
					}
					dst[s] = dst[s + 1]
					dst[e - 1] = dst[e - 2]
				}
			}

			// Project R_lin -> SO(3) and extract quats
			for (k in 0 until m) {
				val i = s + k
				for (c in 0 until 9) r9[c] = rLinChunk[c][k].toDouble()
				IkMath.projectToSo3InPlace(r9, 0, rOut9, 0, workMtM, workA9, workV9, workEigs3)
				IkMath.mat3ToQuatInto(rOut9, 0, q4, 0)
				qxOut[i] = q4[0].toFloat()
				qyOut[i] = q4[1].toFloat()
				qzOut[i] = q4[2].toFloat()
				qwOut[i] = q4[3].toFloat()
			}

			// Filter pos (optical) or lin_acc (IMU)
			if (computeAcc && ps.isOptical) {
				val pChunk = Array(3) { FloatArray(m) }
				for (c in 0 until 3) {
					val src = when (c) {
						0 -> ps.vx
						1 -> ps.vy
						else -> ps.vz
					}
					for (k in 0 until m) tmpA[k] = src[s + k].toDouble()
					if (m >= 12) {
						sosFiltFilt2Pass(sos, tmpA, tmpA, extBuf, m, padLen)
					}
					for (k in 0 until m) pChunk[c][k] = tmpA[k].toFloat()
				}
				if (m >= 3) {
					val invDt2 = 1.0 / (DT_GRID * DT_GRID)
					for (k in 1 until m - 1) {
						ax[s + k] = ((pChunk[0][k + 1].toDouble() - 2.0 * pChunk[0][k].toDouble() + pChunk[0][k - 1].toDouble()) * invDt2).toFloat()
						ay[s + k] = ((pChunk[1][k + 1].toDouble() - 2.0 * pChunk[1][k].toDouble() + pChunk[1][k - 1].toDouble()) * invDt2).toFloat()
						az[s + k] = ((pChunk[2][k + 1].toDouble() - 2.0 * pChunk[2][k].toDouble() + pChunk[2][k - 1].toDouble()) * invDt2).toFloat()
					}
					ax[s] = ax[s + 1]
					ay[s] = ay[s + 1]
					az[s] = az[s + 1]
					ax[e - 1] = ax[e - 2]
					ay[e - 1] = ay[e - 2]
					az[e - 1] = az[e - 2]
				}
			} else if (computeAcc && ps.hasAcceleration) {
				for (c in 0 until 3) {
					val src = when (c) {
						0 -> ps.vx
						1 -> ps.vy
						else -> ps.vz
					}
					val dst = when (c) {
						0 -> ax
						1 -> ay
						else -> az
					}
					for (k in 0 until m) tmpA[k] = src[s + k].toDouble()
					if (m >= 12) {
						sosFiltFilt2Pass(sos, tmpA, tmpA, extBuf, m, padLen)
					}
					for (k in 0 until m) dst[s + k] = tmpA[k].toFloat()
				}
			}
		}

		// Apply R3 tail trim and recompute observed / deriv_obs flags
		applyR3TailFlags(flagsOut, runs, minLen, tailN)

		// Compute omega_mag_dps on valid deriv_obs samples when requested
		if (omMagOut != null) {
			val omOk = BooleanArray(n)
			computeSingleSensorOmegaMagAndYaw(qxOut, qyOut, qzOut, qwOut, flagsOut, n, omMagOut, null, omOk)
			for (i in 0 until n) {
				if (!omOk[i]) omMagOut[i] = Float.NaN
			}
		}
		if (computeAcc && ps.isOptical) {
			for (i in 0 until n) {
				if (!hasFlag(flagsOut, i, FLAG_DERIV_OBS)) {
					ax[i] = 0f
					ay[i] = 0f
					az[i] = 0f
				}
			}
		}

		return CalibV34BandSensor(
			sensorIdx = ps.sensorIdx,
			band = band,
			nGrid = n,
			ax = ax,
			ay = ay,
			az = az,
			flags = flagsOut,
			qx = qxOut,
			qy = qyOut,
			qz = qzOut,
			qw = qwOut,
			omegaMagDps = omMagOut,
			k = kOut,
		)
	}

	internal fun d2UniformChunkedFromQuats(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		dt: Double = DT_GRID,
	): Array<FloatArray> {
		val n = qx.size
		val out = Array(9) { FloatArray(n) }
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val invDt2 = 1.0 / (dt * dt)
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val rNext = DoubleArray(9)
		for (rIdx in runs.indices step 2) {
			val s = runs[rIdx]
			val e = runs[rIdx + 1]
			if (e - s < 3) continue
			IkMath.quatToMat3(qx[s].toDouble(), qy[s].toDouble(), qz[s].toDouble(), qw[s].toDouble(), rPrev, 0)
			IkMath.quatToMat3(qx[s + 1].toDouble(), qy[s + 1].toDouble(), qz[s + 1].toDouble(), qw[s + 1].toDouble(), rCur, 0)
			for (i in s + 1 until e - 1) {
				IkMath.quatToMat3(qx[i + 1].toDouble(), qy[i + 1].toDouble(), qz[i + 1].toDouble(), qw[i + 1].toDouble(), rNext, 0)
				for (c in 0 until 9) {
					out[c][i] = ((rNext[c] - 2.0 * rCur[c] + rPrev[c]) * invDt2).toFloat()
				}
				System.arraycopy(rCur, 0, rPrev, 0, 9)
				System.arraycopy(rNext, 0, rCur, 0, 9)
			}
			for (c in 0 until 9) {
				out[c][s] = out[c][s + 1]
				out[c][e - 1] = out[c][e - 2]
			}
		}
		return out
	}

	// =========================================================================
	// R5 Section 1: HMD Kinematics
	// =========================================================================

	private class HmdKinematics(
		val obs: BooleanArray,
		val headYM: FloatArray,
		val yHighM: Double,
		val heightScaleM: Double,
		val dropFrac: FloatArray,
		val headTiltDeg: FloatArray,
		val vXzMps: FloatArray,
		val vYMps: FloatArray,
		val hmdOmegaDps: FloatArray,
		val hmdYawRateDps: FloatArray,
		val hmdYawRad: FloatArray,
		val handDropFrac: FloatArray,
		val headOmegaOk: BooleanArray,
		val headOmegaCleanOk: BooleanArray,
		val hmdOmegaCleanDps: FloatArray,
		val hmdYawRateCleanDps: FloatArray,
		val vXzCleanMps: FloatArray,
		val vYCleanMps: FloatArray,
		val handMinRatio: FloatArray,
		val fwdYMed: Double,
	)

	private fun computeHmdKinematics(
		precond: CalibV34PrecondResult,
		yStandOverrideM: Double = Double.NaN,
	): HmdKinematics {
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD]
		val finPos = BooleanArray(n)
		val headY = FloatArray(n) { Float.NaN }
		val headTiltDeg = FloatArray(n)
		val hmdYawRad = FloatArray(n)

		if (head == null || n == 0) {
			return HmdKinematics(
				obs = finPos,
				headYM = headY,
				yHighM = 0.0,
				heightScaleM = REF_DROP_HEIGHT_M,
				dropFrac = FloatArray(n),
				headTiltDeg = headTiltDeg,
				vXzMps = FloatArray(n),
				vYMps = FloatArray(n),
				hmdOmegaDps = FloatArray(n),
				hmdYawRateDps = FloatArray(n),
				hmdYawRad = hmdYawRad,
				handDropFrac = FloatArray(n) { Float.NaN },
				headOmegaOk = BooleanArray(n),
				headOmegaCleanOk = BooleanArray(n),
				hmdOmegaCleanDps = FloatArray(n),
				hmdYawRateCleanDps = FloatArray(n),
				vXzCleanMps = FloatArray(n),
				vYCleanMps = FloatArray(n),
				handMinRatio = FloatArray(n) { Float.NaN },
				fwdYMed = 0.0,
			)
		}

		val r9 = DoubleArray(9)
		var levelCnt = 0
		var finCnt = 0
		for (i in 0 until n) {
			val px = head.vx[i]
			val py = head.vy[i]
			val pz = head.vz[i]
			val ok = hasFlag(head.flags, i, FLAG_OBSERVED) && px.isFinite() && py.isFinite() && pz.isFinite()
			finPos[i] = ok
			IkMath.quatToMat3(head.qx[i].toDouble(), head.qy[i].toDouble(), head.qz[i].toDouble(), head.qw[i].toDouble(), r9, 0)
			val tilt = acos(r9[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			headTiltDeg[i] = tilt.toFloat()
			val fx = -r9[2]
			val fz = -r9[8]
			hmdYawRad[i] = if (hypot(fx, fz) > 1e-4) atan2(-fx, -fz).toFloat() else 0f
			if (ok) {
				headY[i] = py
				finCnt++
				if (tilt <= 18.0) levelCnt++
			}
		}

		val minLevel = max(20, (0.2 * GRID_HZ).toInt())
		val yHighM = if (yStandOverrideM.isFinite() && yStandOverrideM > 0.3) {
			yStandOverrideM
		} else if (levelCnt >= minLevel) {
			val buf = DoubleArray(levelCnt)
			var k = 0
			for (i in 0 until n) {
				if (finPos[i] && headTiltDeg[i] <= 18.0f) buf[k++] = head.vy[i].toDouble()
			}
			IkMath.sortInPlace(buf, k)
			IkMath.percentileSorted(buf, k, 95.0)
		} else if (finCnt > 0) {
			val buf = DoubleArray(finCnt)
			var k = 0
			for (i in 0 until n) {
				if (finPos[i]) buf[k++] = head.vy[i].toDouble()
			}
			IkMath.sortInPlace(buf, k)
			IkMath.percentileSorted(buf, k, 95.0)
		} else {
			0.0
		}
		val fwdYMed = if (finCnt > 0) {
			val buf = DoubleArray(finCnt)
			var k = 0
			for (i in 0 until n) {
				if (finPos[i]) {
					IkMath.quatToMat3(head.qx[i].toDouble(), head.qy[i].toDouble(), head.qz[i].toDouble(), head.qw[i].toDouble(), r9, 0)
					buf[k++] = -r9[5]
				}
			}
			IkMath.sortInPlace(buf, k)
			IkMath.percentileSorted(buf, k, 50.0)
		} else {
			0.0
		}
		// Constant shift-invariant scale matching r5_regimes_autoid._REF_DROP_HEIGHT_M
		val heightScaleM = REF_DROP_HEIGHT_M

		val dropFrac = FloatArray(n)
		for (i in 0 until n) {
			if (finPos[i]) {
				dropFrac[i] = ((yHighM - head.vy[i].toDouble()) / heightScaleM).toFloat()
			}
		}

		// Smooth position slightly (0.15 s), then centered 1st derivative on ck & finPos
		val pSmX = FloatArray(n)
		val pSmY = FloatArray(n)
		val pSmZ = FloatArray(n)
		maskedBoxMean(head.vx, finPos, 0.15, GRID_HZ, 0.0, pSmX, null)
		maskedBoxMean(head.vy, finPos, 0.15, GRID_HZ, 0.0, pSmY, null)
		maskedBoxMean(head.vz, finPos, 0.15, GRID_HZ, 0.0, pSmZ, null)

		val ckFin = BooleanArray(n) { hasFlag(head.flags, it, FLAG_CHUNK_OK) && finPos[it] }
		val velX = FloatArray(n)
		val velY = FloatArray(n)
		val velZ = FloatArray(n)
		computeD1UniformChunked(pSmX, ckFin, DT_GRID, velX)
		computeD1UniformChunked(pSmY, ckFin, DT_GRID, velY)
		computeD1UniformChunked(pSmZ, ckFin, DT_GRID, velZ)

		val vXzRaw = FloatArray(n) { hypot(velX[it].toDouble(), velZ[it].toDouble()).toFloat() }
		val dokFin = BooleanArray(n) { hasFlag(head.flags, it, FLAG_DERIV_OBS) && finPos[it] }
		val vXzMps = FloatArray(n)
		val vYMps = FloatArray(n)
		maskedBoxMean(vXzRaw, dokFin, 0.25, GRID_HZ, 0.0, vXzMps, null)
		maskedBoxMean(velY, dokFin, 0.25, GRID_HZ, 0.0, vYMps, null)

		// Clean velocity uses ck & dok & finPos (identical smoothing mask when finPos implies ck)
		val vXzCleanMps = vXzMps.copyOf()
		val vYCleanMps = vYMps.copyOf()
		val ckDokFin = BooleanArray(n) { hasFlag(head.flags, it, FLAG_CHUNK_OK) && dokFin[it] }
		var sameMask = true
		for (i in 0 until n) {
			if (ckDokFin[i] != dokFin[i]) {
				sameMask = false
				break
			}
		}
		if (!sameMask) {
			maskedBoxMean(vXzRaw, ckDokFin, 0.25, GRID_HZ, 0.0, vXzCleanMps, null)
			maskedBoxMean(velY, ckDokFin, 0.25, GRID_HZ, 0.0, vYCleanMps, null)
		}

		val omMagRaw = FloatArray(n)
		val omYawRaw = FloatArray(n)
		val omOk = BooleanArray(n)
		computeSingleSensorOmegaMagAndYaw(head.qx, head.qy, head.qz, head.qw, head.flags, n, omMagRaw, omYawRaw, omOk)
		val hmdOmegaDps = FloatArray(n)
		val hmdYawRateDps = FloatArray(n)
		maskedBoxMean(omMagRaw, omOk, 0.25, GRID_HZ, 0.0, hmdOmegaDps, null)
		maskedBoxMean(omYawRaw, omOk, 0.25, GRID_HZ, 0.0, hmdYawRateDps, null)

		val omOkClean = BooleanArray(n) { i ->
			omOk[i] && hasFlag(head.flags, i, FLAG_CHUNK_OK) && omMagRaw[i].isFinite() && omYawRaw[i].isFinite()
		}
		val hmdOmegaCleanDps = FloatArray(n)
		val hmdYawRateCleanDps = FloatArray(n)
		maskedBoxMean(omMagRaw, omOkClean, 0.25, GRID_HZ, 0.0, hmdOmegaCleanDps, null)
		maskedBoxMean(omYawRaw, omOkClean, 0.25, GRID_HZ, 0.0, hmdYawRateCleanDps, null)

		// Dimensionless hand drop fraction + floor-shift-invariant min-hand ratio relative to HEAD
		val handDropFrac = FloatArray(n) { Float.NaN }
		val dMin = FloatArray(n) { Float.NaN }
		val dL = FloatArray(n) { Float.NaN }
		val dR = FloatArray(n) { Float.NaN }
		val okL = BooleanArray(n)
		val okR = BooleanArray(n)
		val lc = precond.sensors[S_L_CTRL]
		val rc = precond.sensors[S_R_CTRL]
		var nRefUpright = 0
		var nRefAll = 0
		for (i in 0 until n) {
			if (!finPos[i]) continue
			val hy = head.vy[i].toDouble()
			var sum = 0.0
			var cnt = 0
			var dl = Double.NaN
			var dr = Double.NaN
			if (lc != null &&
				hasFlag(lc.flags, i, FLAG_OBSERVED) &&
				lc.vx[i].isFinite() &&
				lc.vy[i].isFinite() &&
				lc.vz[i].isFinite()
			) {
				dl = hy - lc.vy[i].toDouble()
				dL[i] = dl.toFloat()
				okL[i] = true
				sum += dl / heightScaleM
				cnt++
				nRefAll++
				if (dropFrac[i] <= 0.12f && headTiltDeg[i] <= 25.0f) nRefUpright++
			}
			if (rc != null &&
				hasFlag(rc.flags, i, FLAG_OBSERVED) &&
				rc.vx[i].isFinite() &&
				rc.vy[i].isFinite() &&
				rc.vz[i].isFinite()
			) {
				dr = hy - rc.vy[i].toDouble()
				dR[i] = dr.toFloat()
				okR[i] = true
				sum += dr / heightScaleM
				cnt++
				nRefAll++
				if (dropFrac[i] <= 0.12f && headTiltDeg[i] <= 25.0f) nRefUpright++
			}
			if (cnt > 0) {
				handDropFrac[i] = (sum / cnt.toDouble()).toFloat()
				dMin[i] = (
					if (cnt == 2) {
						min(dl, dr)
					} else if (okL[i]) {
						dl
					} else {
						dr
					}
					).toFloat()
			}
		}
		val p95DHand = if (nRefAll >= 10) {
			val useUp = nRefUpright >= 20
			val buf = DoubleArray(if (useUp) nRefUpright else nRefAll)
			var w = 0
			for (i in 0 until n) {
				val up = !useUp || (dropFrac[i] <= 0.12f && headTiltDeg[i] <= 25.0f)
				if (!up) continue
				if (okL[i]) buf[w++] = dL[i].toDouble()
				if (okR[i]) buf[w++] = dR[i].toDouble()
			}
			IkMath.sortInPlace(buf, w)
			max(IkMath.percentileSorted(buf, w, 95.0), 0.10)
		} else {
			0.50
		}
		val handMinRatio = FloatArray(n) { i ->
			val v = dMin[i]
			if (v.isFinite()) (v.toDouble() / p95DHand).toFloat() else Float.NaN
		}

		return HmdKinematics(
			obs = finPos,
			headYM = headY,
			yHighM = yHighM,
			heightScaleM = heightScaleM,
			dropFrac = dropFrac,
			headTiltDeg = headTiltDeg,
			vXzMps = vXzMps,
			vYMps = vYMps,
			hmdOmegaDps = hmdOmegaDps,
			hmdYawRateDps = hmdYawRateDps,
			hmdYawRad = hmdYawRad,
			handDropFrac = handDropFrac,
			headOmegaOk = omOk,
			headOmegaCleanOk = omOkClean,
			hmdOmegaCleanDps = hmdOmegaCleanDps,
			hmdYawRateCleanDps = hmdYawRateCleanDps,
			vXzCleanMps = vXzCleanMps,
			vYCleanMps = vYCleanMps,
			handMinRatio = handMinRatio,
			fwdYMed = fwdYMed,
		)
	}

	// =========================================================================
	// R5 Section 2: Glance-Safe StandAnchor
	// =========================================================================

	private class StandAnchorResult(
		val i0: Int,
		val t0S: Double,
		val hmdYawStandRad: Double,
		val yStandM: Double,
		val bodyOmega035Dps: FloatArray,
		val anchorScoreTs: FloatArray? = null,
	)

	private fun selectStandAnchor(
		hmd: HmdKinematics,
		imuOmRmsDps: FloatArray,
		imuOmOk: BooleanArray,
		n: Int,
	): StandAnchorResult {
		if (n == 0) {
			return StandAnchorResult(0, 0.0, 0.0, hmd.yHighM, FloatArray(0), FloatArray(0))
		}
		val headOk = BooleanArray(n) { hmd.obs[it] && hmd.headOmegaOk[it] }
		val bothOk = BooleanArray(n) { headOk[it] && imuOmOk[it] }

		val bodyOm035 = FloatArray(n)
		val bHas = BooleanArray(n)
		maskedBoxMean(imuOmRmsDps, imuOmOk, 0.35, GRID_HZ, 99.0, bodyOm035, bHas)
		val bodyOm100 = FloatArray(n)
		maskedBoxMean(imuOmRmsDps, imuOmOk, 1.00, GRID_HZ, 99.0, bodyOm100, null)

		val hmdOm035 = FloatArray(n)
		val hHas = BooleanArray(n)
		maskedBoxMean(hmd.hmdOmegaDps, headOk, 0.35, GRID_HZ, 99.0, hmdOm035, hHas)

		val yawR035 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateDps, headOk, 0.35, GRID_HZ, 99.0, yawR035, null)
		val yawR100 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateDps, headOk, 1.00, GRID_HZ, 99.0, yawR100, null)
		val yawR3p0 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateDps, headOk, 4.00, GRID_HZ, 99.0, yawR3p0, null)

		val absVy = FloatArray(n) { abs(hmd.vYMps[it]) }
		val vy035 = FloatArray(n)
		maskedBoxMean(absVy, headOk, 0.35, GRID_HZ, 9.0, vy035, null)
		val vxz035 = FloatArray(n)
		maskedBoxMean(hmd.vXzMps, headOk, 0.35, GRID_HZ, 9.0, vxz035, null)
		val drop035 = FloatArray(n)
		maskedBoxMean(hmd.dropFrac, headOk, 0.35, GRID_HZ, 1.0, drop035, null)
		val tilt035 = FloatArray(n)
		maskedBoxMean(hmd.headTiltDeg, headOk, 0.35, GRID_HZ, 90.0, tilt035, null)

		val hdfOk = BooleanArray(n) { headOk[it] && hmd.handDropFrac[it].isFinite() }
		val hdfClean = FloatArray(n) { if (hdfOk[it]) hmd.handDropFrac[it] else 0f }
		val hdf035 = FloatArray(n)
		val hdfHas = BooleanArray(n)
		maskedBoxMean(hdfClean, hdfOk, 0.35, GRID_HZ, 0.33, hdf035, hdfHas)

		val yrForWin = FloatArray(n) { if (headOk[it]) hmd.hmdYawRateDps[it] else 0f }
		val yawRMax6s = FloatArray(n)
		maximumFilter1dNearest(yrForWin, winN(6.0, GRID_HZ), yawRMax6s)

		val marginN = winN(0.25, GRID_HZ)
		val useInterior = n > 2 * marginN + 10

		var bestPrimIdx = -1
		var bestPrimCost = Double.POSITIVE_INFINITY
		var bestFbIntIdx = -1
		var bestFbIntCost = Double.POSITIVE_INFINITY
		var bestFbAnyIdx = -1
		var bestFbAnyCost = Double.POSITIVE_INFINITY
		val anchorScoreTs = FloatArray(n)

		for (i in 0 until n) {
			val d035 = drop035[i].toDouble()
			val t035 = tilt035[i].toDouble()
			val b035 = bodyOm035[i].toDouble()
			val b100 = bodyOm100[i].toDouble()
			val h035 = hmdOm035[i].toDouble()
			val y035 = yawR035[i].toDouble()
			val y100 = yawR100[i].toDouble()
			val y400 = yawR3p0[i].toDouble()
			val yMax6 = yawRMax6s[i].toDouble()
			val vy = vy035[i].toDouble()
			val vx = vxz035[i].toDouble()

			val hDef = max(0.0, 0.33 - hdf035[i].toDouble())
			val handPen = if (hdfHas[i]) sq(hDef / 0.11) else 0.0
			val dropPen = sq(max(0.0, d035 - 0.045) / 0.05) + 0.5 * sq(max(0.0, -d035 - 0.04) / 0.06)
			val tiltPen = sq(max(0.0, t035 - 12.0) / 10.0)
			val bodyPen = sq(b035 / 4.5) + 0.35 * sq(b100 / 6.0)
			val headPen = sq(h035 / 8.0)
			val yawPen = sq(y035 / 4.5) +
				1.5 *
				sq(y100 / 6.0) +
				0.8 *
				sq(y400 / 6.0) +
				6.0 *
				sigmoid((y035 - 8.0) / 2.0) +
				4.5 *
				sigmoid((yMax6 - 22.0) / 5.0)
			val velPen = sq(vy / 0.08) + sq(vx / 0.12)
			val cost = dropPen + tiltPen + bodyPen + headPen + yawPen + velPen + 0.75 * handPen
			anchorScoreTs[i] = if (bothOk[i] && cost.isFinite()) exp(-0.20 * cost.coerceIn(0.0, 50.0)).toFloat() else 0.0f

			val interior = !useInterior || (i >= marginN && i < n - marginN)
			if (bothOk[i] &&
				bHas[i] &&
				hHas[i] &&
				interior &&
				d035 <= 0.10 &&
				t035 <= 22.0 &&
				y035 <= 10.0 &&
				b035 <= 12.0
			) {
				if (cost < bestPrimCost) {
					bestPrimCost = cost
					bestPrimIdx = i
				}
			}
			if (headOk[i] && hHas[i] && interior && cost < bestFbIntCost) {
				bestFbIntCost = cost
				bestFbIntIdx = i
			}
			if (headOk[i] && cost < bestFbAnyCost) {
				bestFbAnyCost = cost
				bestFbAnyIdx = i
			}
		}

		val i0 = when {
			bestPrimIdx >= 0 -> bestPrimIdx
			bestFbIntIdx >= 0 -> bestFbIntIdx
			bestFbAnyIdx >= 0 -> bestFbAnyIdx
			else -> 0
		}

		// Circular mean of HEAD yaw over 0.35 s centered at i0
		val hw = max(1, winN(0.175, GRID_HZ))
		val lo = max(0, i0 - hw)
		val hi = min(n, i0 + hw + 1)
		var sumS = 0.0
		var sumC = 0.0
		var cnt = 0
		for (k in lo until hi) {
			if (headOk[k]) {
				val ang = hmd.hmdYawRad[k].toDouble()
				sumS += sin(ang)
				sumC += cos(ang)
				cnt++
			}
		}
		val hmdYawStand = if (cnt > 0) atan2(sumS / cnt, sumC / cnt) else hmd.hmdYawRad[i0].toDouble()
		val yStand = if (hmd.headYM[i0].isFinite()) hmd.headYM[i0].toDouble() else hmd.yHighM

		return StandAnchorResult(
			i0 = i0,
			t0S = i0 * DT_GRID,
			hmdYawStandRad = hmdYawStand,
			yStandM = yStand,
			bodyOmega035Dps = bodyOm035,
			anchorScoreTs = anchorScoreTs,
		)
	}

	// =========================================================================
	// R5 Section 3: SHOE/ARED 1D 2-Component EM Posterior & Motion Regimes
	// =========================================================================

	private fun fitShoePosterior1d(
		tStat: FloatArray,
		validMask: BooleanArray,
		fallbackT0: Double,
		fallbackScale: Double,
		outPosterior: FloatArray,
	) {
		val n = tStat.size
		val logT0 = ln(fallbackT0 + 1e-3)
		var validCnt = 0
		for (i in 0 until n) {
			val lt = ln(max(tStat[i].toDouble(), 0.0) + 1e-3)
			outPosterior[i] = sigmoid((logT0 - lt) / fallbackScale).coerceIn(0.0, 1.0).toFloat()
			if (validMask[i] && lt.isFinite()) validCnt++
		}
		if (validCnt < 100) return

		val fitN = min(validCnt, 4000)
		val fitX = DoubleArray(fitN)
		if (validCnt <= 4000) {
			var k = 0
			for (i in 0 until n) {
				if (validMask[i]) {
					val lt = ln(max(tStat[i].toDouble(), 0.0) + 1e-3)
					if (lt.isFinite()) fitX[k++] = lt
				}
			}
		} else {
			// Deterministic linspace subsample matching np.linspace(0, validCnt - 1, 4000, dtype=int64)
			var nextTargetPos = 0
			var nextK = 0
			var seen = 0
			for (i in 0 until n) {
				if (!validMask[i]) continue
				val lt = ln(max(tStat[i].toDouble(), 0.0) + 1e-3)
				if (!lt.isFinite()) continue
				while (nextK < fitN && seen == nextTargetPos) {
					fitX[nextK] = lt
					nextK++
					if (nextK < fitN) {
						nextTargetPos = ((nextK.toLong() * (validCnt - 1)) / (fitN - 1)).toInt()
					}
				}
				seen++
				if (nextK >= fitN) break
			}
		}

		val sorted = fitX.copyOf()
		IkMath.sortInPlace(sorted, fitN)
		val q20 = IkMath.percentileSorted(sorted, fitN, 20.0)
		val q80 = IkMath.percentileSorted(sorted, fitN, 80.0)
		if (q80 - q20 < 0.8) return

		var meanAll = 0.0
		for (i in 0 until fitN) meanAll += fitX[i]
		meanAll /= fitN.toDouble()
		var varAll = 0.0
		for (i in 0 until fitN) {
			val d = fitX[i] - meanAll
			varAll += d * d
		}
		varAll = max(varAll / fitN.toDouble(), 0.25)

		var mu0 = q20
		var mu1 = q80
		var v0 = 0.5 * varAll
		var v1 = 0.5 * varAll
		var pi0 = 0.5
		val r0Arr = DoubleArray(fitN)

		for (it in 0 until 25) {
			val s0 = sqrt(max(v0, 0.08))
			val s1 = sqrt(max(v1, 0.08))
			val c0 = ln(max(pi0, 1e-6)) - ln(s0)
			val c1 = ln(max(1.0 - pi0, 1e-6)) - ln(s1)
			val invS0 = 1.0 / s0
			val invS1 = 1.0 / s1
			var n0 = 0.0
			for (i in 0 until fitN) {
				val x = fitX[i]
				val d0 = (x - mu0) * invS0
				val d1 = (x - mu1) * invS1
				val lp0 = c0 - 0.5 * d0 * d0
				val lp1 = c1 - 0.5 * d1 * d1
				val mx = max(lp0, lp1)
				val e0 = exp(lp0 - mx)
				val e1 = exp(lp1 - mx)
				val r0 = e0 / (e0 + e1 + EPS)
				r0Arr[i] = r0
				n0 += r0
			}
			val n1 = fitN.toDouble() - n0
			if (n0 < 5.0 || n1 < 5.0) return

			var sm0 = 0.0
			var sm1 = 0.0
			for (i in 0 until fitN) {
				val r0 = r0Arr[i]
				val x = fitX[i]
				sm0 += r0 * x
				sm1 += (1.0 - r0) * x
			}
			mu0 = sm0 / n0
			mu1 = sm1 / n1

			var sv0 = 0.0
			var sv1 = 0.0
			for (i in 0 until fitN) {
				val r0 = r0Arr[i]
				val x = fitX[i]
				val d0 = x - mu0
				val d1 = x - mu1
				sv0 += r0 * d0 * d0
				sv1 += (1.0 - r0) * d1 * d1
			}
			v0 = max(sv0 / n0, 0.12)
			v1 = max(sv1 / n1, 0.12)
			pi0 = n0 / fitN.toDouble()
		}

		if (mu0 > mu1) {
			val tm = mu0
			mu0 = mu1
			mu1 = tm
			val tv = v0
			v0 = v1
			v1 = tv
			pi0 = 1.0 - pi0
		}

		val dPrime = (mu1 - mu0) / sqrt(0.5 * (v0 + v1) + EPS)
		if (dPrime < 2.0 || pi0 < 0.03 || (1.0 - pi0) < 0.03 || mu0 > ln(8.0)) return

		val s0 = sqrt(v0)
		val s1 = sqrt(v1)
		val c0 = ln(max(pi0, 1e-6)) - ln(s0)
		val c1 = ln(max(1.0 - pi0, 1e-6)) - ln(s1)
		val invS0 = 1.0 / s0
		val invS1 = 1.0 / s1
		val ln3 = ln(3.0)
		val ln16 = ln(16.0)

		for (i in 0 until n) {
			val lt = ln(max(tStat[i].toDouble(), 0.0) + 1e-3)
			val d0 = (lt - mu0) * invS0
			val d1 = (lt - mu1) * invS1
			val lp0 = c0 - 0.5 * d0 * d0
			val lp1 = c1 - 0.5 * d1 * d1
			val mx = max(lp0, lp1)
			val e0 = exp(lp0 - mx)
			val e1 = exp(lp1 - mx)
			val gmmP = e0 / (e0 + e1 + EPS)
			val physFloor = sigmoid((ln3 - lt) / 0.80)
			val physCap = sigmoid((ln16 - lt) / 0.65)
			outPosterior[i] = (max(gmmP, physFloor) * physCap).coerceIn(0.0, 1.0).toFloat()
		}
	}

	private class MotionRegimesData(
		val plantedLW: FloatArray,
		val plantedRW: FloatArray,
		val walkSwingW: FloatArray,
		val quietStandW: FloatArray,
		val bodyStillW: FloatArray,
		val bendExcW: FloatArray,
		val chestSagGuardW: FloatArray,
		val nonSeatedW: FloatArray,
		val nonSeatedLW: FloatArray,
		val nonSeatedRW: FloatArray,
		val thighLCos: FloatArray,
		val thighRCos: FloatArray,
	)

	private fun computeMotionRegimes(
		precond: CalibV34PrecondResult,
		hmd: HmdKinematics,
		anchor: StandAnchorResult,
		n: Int,
		conn: BooleanArray,
		hasAcc: BooleanArray,
		flagsArr: Array<ByteArray?>,
		qxArr: Array<FloatArray?>,
		qyArr: Array<FloatArray?>,
		qzArr: Array<FloatArray?>,
		qwArr: Array<FloatArray?>,
		omMagArr: Array<FloatArray?>,
		aMagArr: Array<FloatArray?>,
		sosScratch: SosFilterScratch,
	): MotionRegimesData {
		// Standing hint mask
		var cntWin = 0
		var cntAll = 0
		for (i in 0 until n) {
			val sh = hmd.obs[i] &&
				hmd.dropFrac[i] <= 0.06f &&
				hmd.headTiltDeg[i] <= 20.0f &&
				anchor.bodyOmega035Dps[i] <= 15.0f
			if (sh) {
				cntAll++
				if (abs(i * DT_GRID - anchor.t0S) <= 1.0) cntWin++
			}
		}
		val standHint = BooleanArray(n) { i ->
			when {
				cntWin >= 25 -> hmd.obs[i] &&
					hmd.dropFrac[i] <= 0.06f &&
					hmd.headTiltDeg[i] <= 20.0f &&
					anchor.bodyOmega035Dps[i] <= 15.0f &&
					abs(i * DT_GRID - anchor.t0S) <= 1.0

				cntAll >= 25 -> hmd.obs[i] &&
					hmd.dropFrac[i] <= 0.06f &&
					hmd.headTiltDeg[i] <= 20.0f &&
					anchor.bodyOmega035Dps[i] <= 15.0f

				else -> hmd.obs[i] && hmd.dropFrac[i] <= 0.08f
			}
		}

		// Compute stand-relative cos_tilt & tilt_deg for connected body IMUs
		val cosTiltArr = arrayOfNulls<FloatArray>(NUM_IMU)
		val tiltDegArr = arrayOfNulls<FloatArray>(NUM_IMU)
		val obsMasks = arrayOfNulls<BooleanArray>(NUM_IMU)
		val uStand = DoubleArray(3)
		var omYTmp: FloatArray? = null
		var sqTmp: FloatArray? = null
		var chOmySm: FloatArray? = null
		var chOmmSm: FloatArray? = null
		var hpOmySm: FloatArray? = null
		var hpOmmSm: FloatArray? = null
		for (imu in REGIME_BODY_IMUS) {
			if (!conn[imu]) continue
			val flags = flagsArr[imu]!!
			val obs = BooleanArray(n) { hasFlag(flags, it, FLAG_OBSERVED) }
			obsMasks[imu] = obs
			val qx: FloatArray
			val qy: FloatArray
			val qz: FloatArray
			val qw: FloatArray
			if (qxArr[imu] != null) {
				qx = qxArr[imu]!!
				qy = qyArr[imu]!!
				qz = qzArr[imu]!!
				qw = qwArr[imu]!!
			} else {
				val ps = precond.sensors[imuToSensor(imu)]!!
				val bs = filterSingleSensorSosImpl(
					ps = ps,
					band = BAND_STRAP_4_2HZ,
					kindSvf4 = false,
					fcHz = 4.2,
					tailS = 0.50,
					computeK = false,
					computeAcc = false,
					computeOmega = false,
					scratch = sosScratch,
				)
				qx = bs.qx ?: ps.qx
				qy = bs.qy ?: ps.qy
				qz = bs.qz ?: ps.qz
				qw = bs.qw ?: ps.qw
			}
			estimateStandLocalUp(qx, qy, qz, qw, obs, standHint, n, uStand)
			val ct = FloatArray(n)
			val td = FloatArray(n)
			computeCosTiltFromStand(qx, qy, qz, qw, uStand, n, ct, td)
			cosTiltArr[imu] = ct
			tiltDegArr[imu] = td
			if (imu == IMU_CHEST || imu == IMU_HIP) {
				val okM = BooleanArray(n) { hasFlag(flags, it, FLAG_OBSERVED) && hasFlag(flags, it, FLAG_DERIV_OBS) }
				if (omYTmp == null) omYTmp = FloatArray(n)
				if (sqTmp == null) sqTmp = FloatArray(n)
				val omySm = FloatArray(n)
				val ommSm = FloatArray(n)
				computeTorsoOmRmsStats(qx, qy, qz, qw, flags, omMagArr[imu]!!, okM, n, omYTmp!!, sqTmp!!, omySm, ommSm)
				if (imu == IMU_CHEST) {
					chOmySm = omySm
					chOmmSm = ommSm
				} else {
					hpOmySm = omySm
					hpOmmSm = ommSm
				}
			}
		}
		omYTmp = null
		sqTmp = null
		sosScratch.release()

		// 1. Non-seated gate
		val dropSm = FloatArray(n)
		val dropLong = FloatArray(n)
		maskedBoxMean(hmd.dropFrac, hmd.obs, 0.40, GRID_HZ, 0.0, dropSm, null)
		maskedBoxMean(hmd.dropFrac, hmd.obs, 2.00, GRID_HZ, 0.0, dropLong, null)

		val hpGate = FloatArray(n) { 1.0f }
		if (conn[IMU_HIP]) {
			val hpCosSm = FloatArray(n)
			maskedBoxMean(cosTiltArr[IMU_HIP]!!, obsMasks[IMU_HIP]!!, 0.30, GRID_HZ, 1.0, hpCosSm, null)
			for (i in 0 until n) {
				hpGate[i] = sigmoid((hpCosSm[i].toDouble() - 0.22) / 0.10).toFloat()
			}
		}

		val nsL = FloatArray(n)
		val nsR = FloatArray(n)
		computeNonSeatedLeg(IMU_L_TH, conn, cosTiltArr, obsMasks, dropSm, dropLong, hpGate, n, nsL)
		computeNonSeatedLeg(IMU_R_TH, conn, cosTiltArr, obsMasks, dropSm, dropLong, hpGate, n, nsR)
		val nonSeatedW = FloatArray(n) { 0.5f * (nsL[it] + nsR[it]) }

		val thighLCos = if (conn[IMU_L_TH]) {
			val ct = cosTiltArr[IMU_L_TH]!!
			val om = obsMasks[IMU_L_TH]!!
			FloatArray(n) { if (om[it]) ct[it] else Float.NaN }
		} else {
			FloatArray(n) { 1f }
		}
		val thighRCos = if (conn[IMU_R_TH]) {
			val ct = cosTiltArr[IMU_R_TH]!!
			val om = obsMasks[IMU_R_TH]!!
			FloatArray(n) { if (om[it]) ct[it] else Float.NaN }
		} else {
			FloatArray(n) { 1f }
		}

		// 2. Planted foot SHOE GLRT / ARED fallback (v4.1 Fix B in-place bend relaxation)
		val inPlaceBendBase = if (LEGACY_IN_PLACE_BEND_RELAXATION) {
			FloatArray(n) { i ->
				val vxz = if (hmd.vXzMps[i].isFinite()) abs(hmd.vXzMps[i].toDouble()) else 0.0
				val drp = if (hmd.dropFrac[i].isFinite()) hmd.dropFrac[i].toDouble() else 0.0
				(sigmoid((0.18 - vxz) / 0.05) * sigmoid((drp - 0.10) / 0.04)).toFloat()
			}
		} else {
			null
		}
		val plantedLW = FloatArray(n)
		val plantedRW = FloatArray(n)
		computePlantedFoot(IMU_L_SH, conn, hasAcc, flagsArr, aMagArr, omMagArr, cosTiltArr, obsMasks, nsL, inPlaceBendBase, n, plantedLW)
		computePlantedFoot(IMU_R_SH, conn, hasAcc, flagsArr, aMagArr, omMagArr, cosTiltArr, obsMasks, nsR, inPlaceBendBase, n, plantedRW)
		for (imu in 0 until NUM_IMU) cosTiltArr[imu] = null

		// 3. Body stillness & quiet standing
		val bodyOmFin = BooleanArray(n) { anchor.bodyOmega035Dps[it].isFinite() }
		val bodyOmSm = FloatArray(n)
		val bOk = BooleanArray(n)
		maskedBoxMean(anchor.bodyOmega035Dps, bodyOmFin, 0.25, GRID_HZ, 99.0, bodyOmSm, bOk)

		val accSq = FloatArray(n)
		val accCnt = IntArray(n)
		for (imu in REGIME_BODY_IMUS) {
			if (!conn[imu] || !hasAcc[imu]) continue
			val om = obsMasks[imu]!!
			val am = aMagArr[imu]!!
			for (i in 0 until n) {
				if (om[i]) {
					val a = am[i]
					accSq[i] += a * a
					accCnt[i]++
				}
			}
		}
		val hasAnyAcc = BooleanArray(n) { accCnt[it] > 0 }
		val bodyAccRms = FloatArray(n) {
			if (accCnt[it] > 0) sqrt(accSq[it].toDouble() / accCnt[it].toDouble()).toFloat() else 0f
		}
		val bodyAccSm = FloatArray(n)
		maskedBoxMean(bodyAccRms, hasAnyAcc, 0.25, GRID_HZ, 0.0, bodyAccSm, null)

		val bodyStillW = FloatArray(n)
		val quietStandW = FloatArray(n)
		for (i in 0 until n) {
			val bs = if (bOk[i]) {
				val omRad = bodyOmSm[i].toDouble() * DEG_TO_RAD
				val acc = bodyAccSm[i].toDouble()
				(exp(-0.5 * sq(omRad / 0.16)) * exp(-0.5 * sq(acc / 0.45))).coerceIn(0.0, 1.0)
			} else {
				0.0
			}
			bodyStillW[i] = bs.toFloat()
			val qs = bs *
				sigmoid((0.075 - hmd.dropFrac[i].toDouble()) / 0.025) *
				sigmoid((16.0 - hmd.headTiltDeg[i].toDouble()) / 6.0) *
				sigmoid((8.0 - hmd.hmdYawRateDps[i].toDouble()) / 3.0) *
				nonSeatedW[i].toDouble()
			quietStandW[i] = qs.coerceIn(0.0, 1.0).toFloat()
		}

		// 4. Walk / swing mobility weight
		val allTrue = BooleanArray(n) { true }
		val altRaw = FloatArray(n) { abs(plantedLW[it] - plantedRW[it]) }
		val altSm = FloatArray(n)
		maskedBoxMean(altRaw, allTrue, 0.45, GRID_HZ, 0.0, altSm, null)

		val omL = omMagArr[IMU_L_SH]
		val omR = omMagArr[IMU_R_SH]
		val shinOmMax = FloatArray(n) { i ->
			val l = omL?.get(i) ?: 0f
			val r = omR?.get(i) ?: 0f
			max(l, r)
		}
		val shinOmSm = FloatArray(n)
		maskedBoxMean(shinOmMax, allTrue, 0.30, GRID_HZ, 0.0, shinOmSm, null)

		val walkSwingW = FloatArray(n)
		for (i in 0 until n) {
			val vXzGate = sigmoid((hmd.vXzMps[i].toDouble() - 0.16) / 0.08)
			val shinRateGate = sigmoid((shinOmSm[i].toDouble() - 0.90) / 0.35)
			val uprightWalk = sigmoid((0.18 - hmd.dropFrac[i].toDouble()) / 0.05) * nonSeatedW[i].toDouble()
			val walkAlt = (altSm[i].toDouble() * 1.6).coerceIn(0.0, 1.0) * shinRateGate
			val w = uprightWalk * (max(vXzGate, 0.85 * walkAlt) * (0.35 + 0.65 * shinRateGate)).coerceIn(0.0, 1.0)
			walkSwingW[i] = w.coerceIn(0.0, 1.0).toFloat()
		}

		// 5. Forward-bend / squat depth excitation weight
		val chTilt = tiltDegArr[IMU_CHEST]
		val hpTilt = tiltDegArr[IMU_HIP]
		val bendExcW = FloatArray(n)
		for (i in 0 until n) {
			val ct = chTilt?.get(i)?.toDouble() ?: 0.0
			val ht = hpTilt?.get(i)?.toDouble() ?: 0.0
			val torsoMax = max(ct, ht)
			val dropExc = sigmoid((hmd.dropFrac[i].toDouble() - 0.08) / 0.035)
			val tiltExc = sigmoid((torsoMax - 22.0) / 8.0)
			bendExcW[i] = (max(dropExc, tiltExc) * nonSeatedW[i].toDouble()).coerceIn(0.0, 1.0).toFloat()
		}

		val chestSagGuardW = finalizeLegacyChestSagGuard(
			chTilt = chTilt,
			chObs = obsMasks[IMU_CHEST],
			chOmySm = chOmySm,
			chOmmSm = chOmmSm,
			hpOmySm = hpOmySm,
			hpOmmSm = hpOmmSm,
			n = n,
		)

		return MotionRegimesData(
			plantedLW = plantedLW,
			plantedRW = plantedRW,
			walkSwingW = walkSwingW,
			quietStandW = quietStandW,
			bodyStillW = bodyStillW,
			bendExcW = bendExcW,
			chestSagGuardW = chestSagGuardW,
			nonSeatedW = nonSeatedW,
			nonSeatedLW = nsL,
			nonSeatedRW = nsR,
			thighLCos = thighLCos,
			thighRCos = thighRCos,
		)
	}

	private fun computeTorsoOmRmsStats(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		omMag: FloatArray,
		okMask: BooleanArray,
		n: Int,
		omYTmp: FloatArray,
		sqTmp: FloatArray,
		outOmySm: FloatArray,
		outOmmSm: FloatArray,
	) {
		java.util.Arrays.fill(omYTmp, 0f)
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rCur = DoubleArray(9)
		val dR = DoubleArray(9)
		val omB = DoubleArray(3)
		val omW = DoubleArray(3)
		val invDt = 1.0 / DT_GRID
		val inv2Dt = 0.5 / DT_GRID
		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			val m = e - s
			if (m < 3) continue
			for (k in 0 until m) {
				val i = s + k
				if (!hasFlag(flags, i, FLAG_DERIV_OBS)) continue
				val scale: Double
				if (k == 0) {
					quatAt(qx, qy, qz, qw, s, rA)
					quatAt(qx, qy, qz, qw, s + 1, rB)
					System.arraycopy(rA, 0, rCur, 0, 9)
					scale = invDt
				} else if (k == m - 1) {
					quatAt(qx, qy, qz, qw, e - 2, rA)
					quatAt(qx, qy, qz, qw, e - 1, rB)
					System.arraycopy(rB, 0, rCur, 0, 9)
					scale = invDt
				} else {
					quatAt(qx, qy, qz, qw, i - 1, rA)
					quatAt(qx, qy, qz, qw, i + 1, rB)
					quatAt(qx, qy, qz, qw, i, rCur)
					scale = inv2Dt
				}
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, omB, 0)
				omB[0] *= scale
				omB[1] *= scale
				omB[2] *= scale
				IkMath.mat3MulVec(rCur, 0, omB[0], omB[1], omB[2], omW, 0)
				omYTmp[i] = omW[1].toFloat()
			}
		}
		for (i in 0 until n) {
			val v = omYTmp[i]
			sqTmp[i] = v * v
		}
		maskedBoxMean(sqTmp, okMask, 1.00, GRID_HZ, 0.0, outOmySm, null)
		for (i in 0 until n) {
			outOmySm[i] = sqrt(max(outOmySm[i].toDouble(), 0.0)).toFloat()
		}
		for (i in 0 until n) {
			val v = omMag[i]
			sqTmp[i] = v * v
		}
		maskedBoxMean(sqTmp, okMask, 1.00, GRID_HZ, 0.0, outOmmSm, null)
		for (i in 0 until n) {
			outOmmSm[i] = sqrt(max(outOmmSm[i].toDouble(), 0.0)).toFloat()
		}
	}

	private fun finalizeLegacyChestSagGuard(
		chTilt: FloatArray?,
		chObs: BooleanArray?,
		chOmySm: FloatArray?,
		chOmmSm: FloatArray?,
		hpOmySm: FloatArray?,
		hpOmmSm: FloatArray?,
		n: Int,
	): FloatArray {
		val out = FloatArray(n)
		if (n == 0) return out
		val chTiltSm = FloatArray(n)
		if (chTilt != null && chObs != null) {
			maskedBoxMean(chTilt, chObs, 1.00, GRID_HZ, 0.0, chTiltSm, null)
		}
		val torsoOmySm = FloatArray(n)
		val torsoOmmSm = FloatArray(n)
		val yawFracRaw = FloatArray(n)
		for (i in 0 until n) {
			val cy = if (chOmySm != null) chOmySm[i] else 0f
			val hy = if (hpOmySm != null) hpOmySm[i] else 0f
			val cm = if (chOmmSm != null) chOmmSm[i] else 0f
			val hm = if (hpOmmSm != null) hpOmmSm[i] else 0f
			val ty = max(cy, hy)
			val tm = max(cm, hm)
			torsoOmySm[i] = ty
			torsoOmmSm[i] = tm
			yawFracRaw[i] = (ty.toDouble() / (tm.toDouble() + 0.05)).toFloat()
		}
		val envN = winN(1.40, GRID_HZ)
		val torsoOmyEnv = FloatArray(n)
		val torsoYawFrac = FloatArray(n)
		maximumFilter1dNearest(torsoOmySm, envN, torsoOmyEnv)
		maximumFilter1dNearest(yawFracRaw, envN, torsoYawFrac)
		for (i in 0 until n) {
			val deepBendW = sigmoid((chTiltSm[i].toDouble() - 30.0) / 8.0)
			val torsoYawDps = torsoOmyEnv[i].toDouble() * RAD_TO_DEG
			val turnRisk = sigmoid((torsoYawDps - 10.0) / 3.5) *
				sigmoid((torsoYawFrac[i].toDouble() - 0.12) / 0.05)
			out[i] = (1.0 - deepBendW * turnRisk).coerceIn(0.0, 1.0).toFloat()
		}
		return out
	}

	private fun computeNonSeatedLeg(
		thImu: Int,
		conn: BooleanArray,
		cosTiltArr: Array<FloatArray?>,
		obsMasks: Array<BooleanArray?>,
		dropSm: FloatArray,
		dropLong: FloatArray,
		hpGate: FloatArray,
		n: Int,
		out: FloatArray,
	) {
		if (conn[thImu]) {
			val thCos = cosTiltArr[thImu]!!
			val thObs = obsMasks[thImu]!!
			val thCosSm = FloatArray(n)
			val thCosLong = FloatArray(n)
			maskedBoxMean(thCos, thObs, 0.30, GRID_HZ, 1.0, thCosSm, null)
			maskedBoxMean(thCos, thObs, 1.50, GRID_HZ, 1.0, thCosLong, null)
			for (i in 0 until n) {
				val thGate = sigmoid((thCosSm[i].toDouble() - 0.22) / 0.08)
				val seatedSust = sigmoid((dropLong[i].toDouble() - 0.18) / 0.05) *
					sigmoid((0.28 - thCosLong[i].toDouble()) / 0.08)
				val ns = thGate * (1.0 - 0.92 * seatedSust) * hpGate[i].toDouble()
				out[i] = ns.coerceIn(0.0, 1.0).toFloat()
			}
		} else {
			for (i in 0 until n) {
				val ns = sigmoid((0.28 - dropSm[i].toDouble()) / 0.08) * hpGate[i].toDouble()
				out[i] = ns.coerceIn(0.0, 1.0).toFloat()
			}
		}
	}

	private fun computePlantedFoot(
		shImu: Int,
		conn: BooleanArray,
		hasAcc: BooleanArray,
		flagsArr: Array<ByteArray?>,
		aMagArr: Array<FloatArray?>,
		omMagArr: Array<FloatArray?>,
		cosTiltArr: Array<FloatArray?>,
		obsMasks: Array<BooleanArray?>,
		nsGate: FloatArray,
		inPlaceBendBase: FloatArray?,
		n: Int,
		out: FloatArray,
	) {
		if (!conn[shImu]) return
		val sigmaA = 0.45
		val sigmaW = 0.22
		val flags = flagsArr[shImu]!!
		val okM = BooleanArray(n) { hasFlag(flags, it, FLAG_OBSERVED) && hasFlag(flags, it, FLAG_DERIV_OBS) }
		val energy = FloatArray(n)
		val am = aMagArr[shImu]!!
		val om = omMagArr[shImu]!!
		val fbT0: Double
		if (hasAcc[shImu]) {
			fbT0 = 2.6
			for (i in 0 until n) {
				val swEff = if (inPlaceBendBase != null) {
					sigmaW + (0.55 - sigmaW) * (inPlaceBendBase[i].toDouble() * nsGate[i].toDouble())
				} else {
					sigmaW
				}
				energy[i] = (sq(am[i].toDouble() / sigmaA) + sq(om[i].toDouble() / swEff)).toFloat()
			}
		} else {
			fbT0 = 3.2
			for (i in 0 until n) {
				val swEff = if (inPlaceBendBase != null) {
					sigmaW + (0.55 - sigmaW) * (inPlaceBendBase[i].toDouble() * nsGate[i].toDouble())
				} else {
					sigmaW
				}
				energy[i] = sq(om[i].toDouble() / swEff).toFloat()
			}
		}

		val shoeStat = FloatArray(n)
		val shoeHas = BooleanArray(n)
		maskedBoxMean(energy, okM, 0.20, GRID_HZ, 99.0, shoeStat, shoeHas)

		val shCos = cosTiltArr[shImu]!!
		var fitCnt = 0
		for (i in 0 until n) {
			if (shoeHas[i] && okM[i] && shCos[i] > 0.50f && nsGate[i] > 0.30f) fitCnt++
		}
		val fitMask = BooleanArray(n) { i ->
			if (fitCnt >= 100) {
				shoeHas[i] && okM[i] && shCos[i] > 0.50f && nsGate[i] > 0.30f
			} else {
				shoeHas[i] && okM[i]
			}
		}

		val pStill = FloatArray(n)
		fitShoePosterior1d(shoeStat, fitMask, fbT0, 1.15, pStill)

		val shCosSm = FloatArray(n)
		maskedBoxMean(shCos, obsMasks[shImu]!!, 0.20, GRID_HZ, 1.0, shCosSm, null)
		for (i in 0 until n) {
			if (shoeHas[i]) {
				val up = sigmoid((shCosSm[i].toDouble() - 0.55) / 0.08)
				out[i] = (pStill[i].toDouble() * up * nsGate[i].toDouble()).coerceIn(0.0, 1.0).toFloat()
			}
		}
	}

	private class RegimeDiagnostics(
		val squatBendFrames: Int,
		val headTurnFrames: Int,
		val walkFwdSamples: Int,
		val peakTiltDeg: DoubleArray,
	)

	private class StandAnchorCleanResult(
		val i0: Int,
		val t0S: Double,
		val hmdYawStandRad: Double,
		val yStandM: Double,
		val bodyOmega035Dps: FloatArray,
		val usedFallback: Boolean = false,
	)

	private fun selectStandAnchorClean(
		precond: CalibV34PrecondResult,
		hmd: HmdKinematics,
		conn: BooleanArray,
		flagsArr: Array<ByteArray?>,
		qxArr: Array<FloatArray?>,
		qyArr: Array<FloatArray?>,
		qzArr: Array<FloatArray?>,
		qwArr: Array<FloatArray?>,
		imuOmRmsCleanDps: FloatArray,
		imuOmOkClean: BooleanArray,
		imuCoverageClean: FloatArray,
		sosScratch: SosFilterScratch,
		n: Int,
	): StandAnchorCleanResult {
		if (n == 0) return StandAnchorCleanResult(0, 0.0, 0.0, hmd.yHighM, FloatArray(0), usedFallback = true)
		val headOk = BooleanArray(n) { hmd.obs[it] && hmd.headOmegaCleanOk[it] }
		val bothOk = BooleanArray(n) { headOk[it] && imuOmOkClean[it] }

		val bodyOm035 = FloatArray(n)
		val bHas = BooleanArray(n)
		maskedBoxMean(imuOmRmsCleanDps, imuOmOkClean, 0.35, GRID_HZ, 0.0, bodyOm035, bHas)
		val bodyOm100 = FloatArray(n)
		maskedBoxMean(imuOmRmsCleanDps, imuOmOkClean, 1.00, GRID_HZ, 0.0, bodyOm100, null)
		val bodyOm250 = FloatArray(n)
		maskedBoxMean(imuOmRmsCleanDps, imuOmOkClean, 2.50, GRID_HZ, 0.0, bodyOm250, null)

		val hmdOm035 = FloatArray(n)
		val hHas = BooleanArray(n)
		maskedBoxMean(hmd.hmdOmegaCleanDps, headOk, 0.35, GRID_HZ, 0.0, hmdOm035, hHas)
		val yawR035 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateCleanDps, headOk, 0.35, GRID_HZ, 0.0, yawR035, null)
		val yawR100 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateCleanDps, headOk, 1.00, GRID_HZ, 0.0, yawR100, null)
		val yawR250 = FloatArray(n)
		maskedBoxMean(hmd.hmdYawRateCleanDps, headOk, 2.50, GRID_HZ, 0.0, yawR250, null)

		val absVy = FloatArray(n) { abs(hmd.vYCleanMps[it]) }
		val vy035 = FloatArray(n)
		maskedBoxMean(absVy, headOk, 0.35, GRID_HZ, 0.0, vy035, null)
		val vxz035 = FloatArray(n)
		maskedBoxMean(hmd.vXzCleanMps, headOk, 0.35, GRID_HZ, 0.0, vxz035, null)
		val drop035 = FloatArray(n)
		maskedBoxMean(hmd.dropFrac, headOk, 0.35, GRID_HZ, 0.0, drop035, null)
		val drop250 = FloatArray(n)
		maskedBoxMean(hmd.dropFrac, headOk, 2.50, GRID_HZ, 0.0, drop250, null)
		val tilt035 = FloatArray(n)
		maskedBoxMean(hmd.headTiltDeg, headOk, 0.35, GRID_HZ, 0.0, tilt035, null)
		val allTrue = BooleanArray(n) { true }
		val cov035 = FloatArray(n)
		maskedBoxMean(imuCoverageClean, allTrue, 0.35, GRID_HZ, 0.0, cov035, null)

		val dropForMax = FloatArray(n) { if (headOk[it]) hmd.dropFrac[it] else 0f }
		val dropMax250 = FloatArray(n)
		maximumFilter1dNearest(dropForMax, winN(2.5, GRID_HZ), dropMax250)

		val calmUpright = BooleanArray(n) {
			hmd.obs[it] && hmd.dropFrac[it] <= 0.06f && hmd.headTiltDeg[it] <= 20.0f && bodyOm035[it] <= 15.0f
		}
		val calmLowDrop = BooleanArray(n) { hmd.obs[it] && hmd.dropFrac[it] <= 0.08f }
		val torsoTiltMax = FloatArray(n)
		val uRef = DoubleArray(3)
		val ctTmp = FloatArray(n)
		val tdTmp = FloatArray(n)
		val td035 = FloatArray(n)
		val tdHas = BooleanArray(n)
		for (imu in intArrayOf(IMU_CHEST, IMU_WAIST, IMU_HIP)) {
			if (!conn[imu]) continue
			val flags = flagsArr[imu]!!
			val obs = BooleanArray(n) { hasFlag(flags, it, FLAG_OBSERVED) }
			val q = getStrapQuats(precond, imu, qxArr, qyArr, qzArr, qwArr, sosScratch)
			estimateStandLocalUpClean(q[0], q[1], q[2], q[3], obs, arrayOf(calmUpright, calmLowDrop), n, uRef)
			computeCosTiltFromStand(q[0], q[1], q[2], q[3], uRef, n, ctTmp, tdTmp)
			maskedBoxMean(tdTmp, obs, 0.35, GRID_HZ, 0.0, td035, tdHas)
			for (i in 0 until n) {
				if (tdHas[i] && td035[i] > torsoTiltMax[i]) torsoTiltMax[i] = td035[i]
			}
		}

		val hmrOk = BooleanArray(n) { headOk[it] && hmd.handMinRatio[it].isFinite() }
		val hmrClean = FloatArray(n) { if (hmrOk[it]) hmd.handMinRatio[it] else 0f }
		val hmr035 = FloatArray(n)
		val hmrHas = BooleanArray(n)
		maskedBoxMean(hmrClean, hmrOk, 0.35, GRID_HZ, 1.0, hmr035, hmrHas)

		val yrForWin = FloatArray(n) { if (headOk[it]) hmd.hmdYawRateCleanDps[it] else 0f }
		val yawRMax35s = FloatArray(n)
		maximumFilter1dNearest(yrForWin, winN(3.5, GRID_HZ), yawRMax35s)

		val marginN = winN(0.25, GRID_HZ)
		val useInterior = n > 2 * marginN + 10
		var bestPrimIdx = -1
		var bestPrimCost = Double.POSITIVE_INFINITY
		var bestFbIntIdx = -1
		var bestFbIntCost = Double.POSITIVE_INFINITY
		var bestFbAnyIdx = -1
		var bestFbAnyCost = Double.POSITIVE_INFINITY

		for (i in 0 until n) {
			val d035 = drop035[i].toDouble()
			val d250 = drop250[i].toDouble()
			val dMax = dropMax250[i].toDouble()
			val t035 = tilt035[i].toDouble()
			val b035 = bodyOm035[i].toDouble()
			val b100 = bodyOm100[i].toDouble()
			val b250 = bodyOm250[i].toDouble()
			val h035 = hmdOm035[i].toDouble()
			val y035 = yawR035[i].toDouble()
			val y100 = yawR100[i].toDouble()
			val y250 = yawR250[i].toDouble()
			val yMax35 = yawRMax35s[i].toDouble()
			val vy = vy035[i].toDouble()
			val vx = vxz035[i].toDouble()
			val cov = cov035[i].toDouble().coerceIn(0.0, 1.0)
			val torsoPen = 1.2 * sq(max(0.0, torsoTiltMax[i].toDouble() - 1.0) / 1.5)
			val handPen = if (hmrHas[i]) sq(max(0.0, 0.80 - hmr035[i].toDouble()) / 0.18) else 0.0
			val dropPen = sq(max(0.0, d035 - 0.045) / 0.05) + 0.5 * sq(max(0.0, -d035 - 0.04) / 0.06)
			val dropSustPen = sq(max(0.0, d250 - 0.05) / 0.06) + 1.5 * sq(max(0.0, dMax - 0.08) / 0.08)
			val tiltPen = sq(max(0.0, t035 - 12.0) / 10.0)
			val bodyPen = sq(b035 / 4.5) + 0.35 * sq(b100 / 6.0) + 0.8 * sq(b250 / 8.0)
			val headPen = sq(h035 / 8.0)
			val yawPen = sq(y035 / 4.5) +
				0.75 *
				sq(y100 / 6.0) +
				2.0 *
				sigmoid((y250 - 12.0) / 4.0) +
				6.0 *
				sigmoid((y035 - 8.0) / 2.0) +
				2.5 *
				sigmoid((yMax35 - 22.0) / 5.0)
			val velPen = sq(vy / 0.08) + sq(vx / 0.12)
			val covPen = 2.0 * sq(1.0 - cov)
			val cost = dropPen + dropSustPen + tiltPen + bodyPen + headPen + yawPen + velPen + 2.5 * handPen + torsoPen + covPen

			val interior = !useInterior || (i >= marginN && i < n - marginN)
			if (bothOk[i] && bHas[i] && hHas[i] && interior && d035 <= 0.10 && t035 <= 22.0 && y035 <= 10.0 && b035 <= 12.0) {
				if (cost < bestPrimCost) {
					bestPrimCost = cost
					bestPrimIdx = i
				}
			}
			if (headOk[i] && hHas[i] && interior && cost < bestFbIntCost) {
				bestFbIntCost = cost
				bestFbIntIdx = i
			}
			if (headOk[i] && cost < bestFbAnyCost) {
				bestFbAnyCost = cost
				bestFbAnyIdx = i
			}
		}

		val usedFallback = bestPrimIdx < 0
		val i0 = when {
			bestPrimIdx >= 0 -> bestPrimIdx
			bestFbIntIdx >= 0 -> bestFbIntIdx
			bestFbAnyIdx >= 0 -> bestFbAnyIdx
			else -> 0
		}
		val hw = max(1, winN(0.175, GRID_HZ))
		val lo = max(0, i0 - hw)
		val hi = min(n, i0 + hw + 1)
		var sinS = 0.0
		var cosS = 0.0
		var cnt = 0
		for (k in lo until hi) {
			if (headOk[k]) {
				val a = hmd.hmdYawRad[k].toDouble()
				sinS += sin(a)
				cosS += cos(a)
				cnt++
			}
		}
		val hmdYawStand = if (cnt > 0) atan2(sinS / cnt, cosS / cnt) else hmd.hmdYawRad[i0].toDouble()
		val yStand = if (hmd.headYM[i0].isFinite()) hmd.headYM[i0].toDouble() else hmd.yHighM
		return StandAnchorCleanResult(i0, i0 * DT_GRID, hmdYawStand, yStand, bodyOm035, usedFallback = usedFallback)
	}

	private fun getStrapQuats(
		precond: CalibV34PrecondResult,
		imu: Int,
		qxArr: Array<FloatArray?>,
		qyArr: Array<FloatArray?>,
		qzArr: Array<FloatArray?>,
		qwArr: Array<FloatArray?>,
		sosScratch: SosFilterScratch,
	): Array<FloatArray> {
		if (qxArr[imu] != null) return arrayOf(qxArr[imu]!!, qyArr[imu]!!, qzArr[imu]!!, qwArr[imu]!!)
		val ps = precond.sensors[imuToSensor(imu)]!!
		val bs = filterSingleSensorSosImpl(
			ps = ps, band = BAND_STRAP_4_2HZ, kindSvf4 = false, fcHz = 4.2, tailS = 0.50,
			computeK = false, computeAcc = false, computeOmega = false, scratch = sosScratch,
		)
		return arrayOf(bs.qx ?: ps.qx, bs.qy ?: ps.qy, bs.qz ?: ps.qz, bs.qw ?: ps.qw)
	}

	private fun estimateStandLocalUpClean(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		obs: BooleanArray,
		hintMasks: Array<BooleanArray>,
		n: Int,
		out: DoubleArray,
	) {
		var chosen: BooleanArray? = null
		for (hm in hintMasks) {
			var cnt = 0
			for (i in 0 until n) {
				if (obs[i] && hm[i]) cnt++
			}
			if (cnt >= 15) {
				chosen = BooleanArray(n) { obs[it] && hm[it] }
				break
			}
		}
		if (chosen == null) {
			var cnt = 0
			for (i in 0 until n) if (obs[i]) cnt++
			if (cnt == 0) {
				out[0] = 0.0
				out[1] = 1.0
				out[2] = 0.0
				return
			}
			chosen = obs
		}
		estimateStandLocalUp(qx, qy, qz, qw, chosen, chosen, n, out)
	}

	private fun interpAcrossGapsBounded(
		values: FloatArray,
		validMask: BooleanArray,
		gridHz: Double,
		maxGapS: Double = MAX_POSTURE_GAP_S,
		out: FloatArray,
	) {
		val n = values.size
		var cnt = 0
		for (i in 0 until n) if (validMask[i] && values[i].isFinite()) cnt++
		if (cnt == 0) {
			for (i in 0 until n) out[i] = 0f
			return
		}
		if (cnt == n) {
			System.arraycopy(values, 0, out, 0, n)
			return
		}
		val idx = IntArray(cnt)
		var w = 0
		for (i in 0 until n) {
			if (validMask[i] && values[i].isFinite()) {
				idx[w++] = i
				out[i] = values[i]
			}
		}
		val first = idx[0]
		val last = idx[w - 1]
		for (i in 0 until first) out[i] = values[first]
		for (i in last + 1 until n) out[i] = values[last]
		val maxGapN = max(0, (maxGapS * gridHz).roundToInt())
		for (k in 0 until w - 1) {
			val a = idx[k]
			val b = idx[k + 1]
			val gapN = b - a - 1
			if (gapN <= 0) continue
			val va = values[a].toDouble()
			val vb = values[b].toDouble()
			if (gapN <= maxGapN) {
				val invSpan = 1.0 / max((b - a).toDouble(), EPS)
				for (g in a + 1 until b) {
					out[g] = (va + (g - a).toDouble() * invSpan * (vb - va)).toFloat()
				}
			} else {
				val span = b - a
				for (g in a + 1 until b) {
					out[g] = if (2 * (g - a) <= span) va.toFloat() else vb.toFloat()
				}
			}
		}
	}

	private class LocalSupportResult(
		val valid: BooleanArray,
		val quiet: FloatArray,
		val pivot: FloatArray,
		val support: FloatArray,
		val roll: FloatArray,
		val swing: FloatArray,
	)

	private class CleanRegimesData(
		val footContactLW: FloatArray,
		val footContactRW: FloatArray,
		val ankleStillLW: FloatArray,
		val ankleStillRW: FloatArray,
		val supportWithMotionLW: FloatArray,
		val supportWithMotionRW: FloatArray,
		val stancePostureW: FloatArray,
		val supportLW: FloatArray,
		val supportRW: FloatArray,
		val pivotFixedLW: FloatArray,
		val pivotFixedRW: FloatArray,
		val rollingLW: FloatArray,
		val rollingRW: FloatArray,
		val shankStillLW: FloatArray,
		val shankStillRW: FloatArray,
		val swingLW: FloatArray,
		val swingRW: FloatArray,
		val walkMotionW: FloatArray,
		val walkMotionValid: BooleanArray,
		val pivotValidL: BooleanArray,
		val pivotValidR: BooleanArray,
		val nonSeatedCleanW: FloatArray,
		val nonSeatedCleanLW: FloatArray,
		val nonSeatedCleanRW: FloatArray,
		val bodyStillCleanW: FloatArray,
		val quietStandCleanW: FloatArray,
		val bendExcCleanW: FloatArray,
		val chestSagGuardCleanW: FloatArray,
		val lyingOnlyClip: Boolean,
	)

	private fun computeCleanRegimes(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		hmd: HmdKinematics,
		anchorClean: StandAnchorCleanResult,
		n: Int,
		conn: BooleanArray,
		hasAcc: BooleanArray,
		flagsArr: Array<ByteArray?>,
		qxArr: Array<FloatArray?>,
		qyArr: Array<FloatArray?>,
		qzArr: Array<FloatArray?>,
		qwArr: Array<FloatArray?>,
		omMagCleanArr: Array<FloatArray?>,
		omOkCleanArr: Array<BooleanArray?>,
		aMagCleanArr: Array<FloatArray?>,
		aOkCleanArr: Array<BooleanArray?>,
		lShStrapAcc: Array<FloatArray>?,
		rShStrapAcc: Array<FloatArray>?,
		imuOmRmsCleanDps: FloatArray,
		imuOmOkClean: BooleanArray,
		sosScratch: SosFilterScratch,
	): CleanRegimesData {
		val allTrue = BooleanArray(n) { true }
		val bom = anchorClean.bodyOmega035Dps
		val hint0 = BooleanArray(n) {
			hmd.obs[it] && abs(it * DT_GRID - anchorClean.t0S) <= 1.0 && hmd.dropFrac[it] <= 0.06f && hmd.headTiltDeg[it] <= 20.0f && bom[it] <= 15.0f
		}
		val hint1 = BooleanArray(n) {
			hmd.obs[it] && hmd.dropFrac[it] <= 0.06f && hmd.headTiltDeg[it] <= 20.0f && bom[it] <= 15.0f
		}
		val hint2 = BooleanArray(n) { hmd.obs[it] && hmd.dropFrac[it] <= 0.08f && bom[it] <= 20.0f }
		val hint3 = BooleanArray(n) { hmd.obs[it] && hmd.dropFrac[it] <= 0.08f }
		val hintMasks = arrayOf(hint0, hint1, hint2, hint3)

		val cosRawArr = arrayOfNulls<FloatArray>(NUM_IMU)
		val cosInterpArr = arrayOfNulls<FloatArray>(NUM_IMU)
		val tiltDegArr = arrayOfNulls<FloatArray>(NUM_IMU)
		val obsArr = arrayOfNulls<BooleanArray>(NUM_IMU)
		val uStandByImu = Array(NUM_IMU) { doubleArrayOf(0.0, 1.0, 0.0) }
		val ctTmp = FloatArray(n)
		val tdTmp = FloatArray(n)
		for (imu in REGIME_BODY_IMUS) {
			if (!conn[imu]) continue
			val flags = flagsArr[imu]!!
			val obs = BooleanArray(n) { hasFlag(flags, it, FLAG_OBSERVED) }
			obsArr[imu] = obs
			val q = getStrapQuats(precond, imu, qxArr, qyArr, qzArr, qwArr, sosScratch)
			estimateStandLocalUpClean(q[0], q[1], q[2], q[3], obs, hintMasks, n, uStandByImu[imu])
			computeCosTiltFromStand(q[0], q[1], q[2], q[3], uStandByImu[imu], n, ctTmp, tdTmp)
			val ci = FloatArray(n)
			interpAcrossGapsBounded(ctTmp, obs, GRID_HZ, MAX_POSTURE_GAP_S, ci)
			cosRawArr[imu] = ctTmp.copyOf()
			cosInterpArr[imu] = ci
			tiltDegArr[imu] = FloatArray(n) { (acos(ci[it].toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG).toFloat() }
		}

		// 1. Clean non_seated
		val dropInterp = FloatArray(n)
		interpAcrossGapsBounded(hmd.dropFrac, hmd.obs, GRID_HZ, MAX_POSTURE_GAP_S, dropInterp)
		val dropSm = FloatArray(n)
		val dropLong = FloatArray(n)
		maskedBoxMean(dropInterp, allTrue, 0.40, GRID_HZ, 0.0, dropSm, null)
		maskedBoxMean(dropInterp, allTrue, 1.50, GRID_HZ, 0.0, dropLong, null)
		val lyingOnlyClip = (hmd.yHighM < 0.85) || (hmd.yHighM < 0.98 && hmd.fwdYMed > 0.45)

		val chTiltSm = FloatArray(n)
		if (conn[IMU_CHEST]) maskedBoxMean(tiltDegArr[IMU_CHEST]!!, allTrue, 0.40, GRID_HZ, 0.0, chTiltSm, null)
		val hpGate = FloatArray(n) { 1f }
		if (conn[IMU_HIP]) {
			val hpCosSm = FloatArray(n)
			maskedBoxMean(cosInterpArr[IMU_HIP]!!, allTrue, 0.30, GRID_HZ, 1.0, hpCosSm, null)
			for (i in 0 until n) hpGate[i] = sigmoid((hpCosSm[i].toDouble() - 0.22) / 0.10).toFloat()
		}
		val shLCosSm = FloatArray(n) { 1f }
		if (conn[IMU_L_SH]) maskedBoxMean(cosInterpArr[IMU_L_SH]!!, allTrue, 0.25, GRID_HZ, 1.0, shLCosSm, null)
		val shRCosSm = FloatArray(n) { 1f }
		if (conn[IMU_R_SH]) maskedBoxMean(cosInterpArr[IMU_R_SH]!!, allTrue, 0.25, GRID_HZ, 1.0, shRCosSm, null)

		val nsCleanL = computeNonSeatedCleanLeg(IMU_L_TH, conn, cosInterpArr, dropSm, dropLong, chTiltSm, shLCosSm, conn[IMU_L_SH], conn[IMU_CHEST], hpGate, lyingOnlyClip, n)
		val nsCleanR = computeNonSeatedCleanLeg(IMU_R_TH, conn, cosInterpArr, dropSm, dropLong, chTiltSm, shRCosSm, conn[IMU_R_SH], conn[IMU_CHEST], hpGate, lyingOnlyClip, n)
		val nsCleanW = FloatArray(n) { 0.5f * (nsCleanL[it] + nsCleanR[it]) }

		// 2. Monotonic Gaussian foot_contact vs ankle_still
		val fcL = FloatArray(n)
		val asL = FloatArray(n)
		val swmL = FloatArray(n)
		computeFootAndAnkleClean(IMU_L_SH, conn, hasAcc, omMagCleanArr, omOkCleanArr, aMagCleanArr, aOkCleanArr, shLCosSm, nsCleanL, n, fcL, asL, swmL)
		val fcR = FloatArray(n)
		val asR = FloatArray(n)
		val swmR = FloatArray(n)
		computeFootAndAnkleClean(IMU_R_SH, conn, hasAcc, omMagCleanArr, omOkCleanArr, aMagCleanArr, aOkCleanArr, shRCosSm, nsCleanR, n, fcR, asR, swmR)

		// 3. Stance posture + local velocity-canceling support curves
		val chTiltClean = FloatArray(n)
		if (conn[IMU_CHEST]) {
			val fl = flagsArr[IMU_CHEST]!!
			val td = tiltDegArr[IMU_CHEST]!!
			for (i in 0 until n) if (hasFlag(fl, i, FLAG_CHUNK_OK)) chTiltClean[i] = td[i]
		}
		val hpTiltClean = FloatArray(n)
		if (conn[IMU_HIP]) {
			val fl = flagsArr[IMU_HIP]!!
			val td = tiltDegArr[IMU_HIP]!!
			for (i in 0 until n) if (hasFlag(fl, i, FLAG_CHUNK_OK)) hpTiltClean[i] = td[i]
		}
		val thLCosClean = if (conn[IMU_L_TH]) {
			val ob = obsArr[IMU_L_TH]!!
			val cr = cosRawArr[IMU_L_TH]!!
			FloatArray(n) { if (ob[it]) cr[it] else Float.NaN }
		} else {
			FloatArray(n) { 1f }
		}
		val thRCosClean = if (conn[IMU_R_TH]) {
			val ob = obsArr[IMU_R_TH]!!
			val cr = cosRawArr[IMU_R_TH]!!
			FloatArray(n) { if (ob[it]) cr[it] else Float.NaN }
		} else {
			FloatArray(n) { 1f }
		}
		val stancePostureW = computeStancePosture(precond, polarity, nsCleanW, hmd.dropFrac, chTiltClean, thLCosClean, thRCosClean, flagsArr, n)
		val locL = computeLocalSupportSide(precond, polarity, IMU_L_SH, flagsArr[IMU_L_SH], lShStrapAcc, omMagCleanArr[IMU_L_SH], stancePostureW, n)
		val locR = computeLocalSupportSide(precond, polarity, IMU_R_SH, flagsArr[IMU_R_SH], rShStrapAcc, omMagCleanArr[IMU_R_SH], stancePostureW, n)

		// 4. Clean body stillness & quiet standing
		val bodyOmSm = FloatArray(n)
		val bOk = BooleanArray(n)
		maskedBoxMean(imuOmRmsCleanDps, imuOmOkClean, 0.30, GRID_HZ, 0.0, bodyOmSm, bOk)
		val accSq = FloatArray(n)
		val accCnt = IntArray(n)
		for (imu in REGIME_BODY_IMUS) {
			if (!conn[imu] || !hasAcc[imu]) continue
			val ok = aOkCleanArr[imu]!!
			val am = aMagCleanArr[imu]!!
			for (i in 0 until n) {
				if (ok[i]) {
					accSq[i] += am[i] * am[i]
					accCnt[i]++
				}
			}
		}
		val hasAnyAcc = BooleanArray(n) { accCnt[it] > 0 }
		val bodyAccRms = FloatArray(n) { if (accCnt[it] > 0) sqrt(accSq[it].toDouble() / accCnt[it].toDouble()).toFloat() else 0f }
		val bodyAccSm = FloatArray(n)
		maskedBoxMean(bodyAccRms, hasAnyAcc, 0.30, GRID_HZ, 0.0, bodyAccSm, null)
		val bodyStillCleanW = FloatArray(n)
		val quietStandCleanW = FloatArray(n)
		for (i in 0 until n) {
			val bs = if (bOk[i]) {
				(exp(-0.5 * sq(bodyOmSm[i].toDouble() * DEG_TO_RAD / 0.16)) * exp(-0.5 * sq(bodyAccSm[i].toDouble() / 0.45))).coerceIn(0.0, 1.0)
			} else {
				0.0
			}
			bodyStillCleanW[i] = bs.toFloat()
			if (hmd.obs[i]) {
				val qs = bs *
					sigmoid((0.09 - hmd.dropFrac[i].toDouble()) / 0.015) *
					sigmoid((20.0 - hmd.headTiltDeg[i].toDouble()) / 3.5) *
					sigmoid((10.0 - hmd.hmdYawRateCleanDps[i].toDouble()) / 1.8) *
					nsCleanW[i].toDouble()
				quietStandCleanW[i] = qs.coerceIn(0.0, 1.0).toFloat()
			}
		}

		// 5. Clean walk_motion_w
		val altRaw = FloatArray(n) { abs(fcL[it] - fcR[it]) }
		val altSm = FloatArray(n)
		maskedBoxMean(altRaw, allTrue, 0.45, GRID_HZ, 0.0, altSm, null)
		val omL = omMagCleanArr[IMU_L_SH]
		val omR = omMagCleanArr[IMU_R_SH]
		val shinOmMax = FloatArray(n) { i -> max(omL?.get(i) ?: 0f, omR?.get(i) ?: 0f) }
		val shinOmSm = FloatArray(n)
		maskedBoxMean(shinOmMax, allTrue, 0.30, GRID_HZ, 0.0, shinOmSm, null)
		val walkMotionValid = BooleanArray(n) { hmd.obs[it] && (locL.valid[it] || locR.valid[it]) }
		val walkMotionW = FloatArray(n)
		for (i in 0 until n) {
			if (!walkMotionValid[i]) continue
			val vXzGate = sigmoid((hmd.vXzCleanMps[i].toDouble() - 0.16) / 0.08)
			val shinRateGate = sigmoid((shinOmSm[i].toDouble() - 0.90) / 0.35)
			val uprightWalk = sigmoid((0.18 - hmd.dropFrac[i].toDouble()) / 0.05) * nsCleanW[i].toDouble()
			val walkAlt = (altSm[i].toDouble() * 1.6).coerceIn(0.0, 1.0) * shinRateGate
			walkMotionW[i] = (uprightWalk * max(vXzGate, 0.85 * walkAlt) * shinRateGate).coerceIn(0.0, 1.0).toFloat()
		}

		// 6. Clean bend_exc_clean_w
		val bendExcCleanW = FloatArray(n)
		for (i in 0 until n) {
			if (!hmd.obs[i]) continue
			val dropExc = sigmoid((hmd.dropFrac[i].toDouble() - 0.10) / 0.025)
			val tiltExc = sigmoid((max(chTiltClean[i].toDouble(), hpTiltClean[i].toDouble()) - 24.0) / 5.0)
			bendExcCleanW[i] = (max(dropExc, tiltExc) * nsCleanW[i].toDouble()).coerceIn(0.0, 1.0).toFloat()
		}

		// 7. Clean body-axial + world-Y chest spin guard
		val guardImu = when {
			conn[IMU_CHEST] -> IMU_CHEST
			conn[IMU_HIP] -> IMU_HIP
			else -> -1
		}
		val chestSagGuardCleanW = FloatArray(n) { 1f }
		if (guardImu >= 0) {
			val gFlags = flagsArr[guardImu]!!
			val gOk = omOkCleanArr[guardImu]!!
			val q = getStrapQuats(precond, guardImu, qxArr, qyArr, qzArr, qwArr, sosScratch)
			val axialSpin = FloatArray(n)
			computeAxialSpinMag(q[0], q[1], q[2], q[3], gFlags, uStandByImu[guardImu], n, axialSpin)
			val axSq = FloatArray(n) { axialSpin[it] * axialSpin[it] }
			val axMean = FloatArray(n)
			maskedBoxMean(axSq, gOk, 1.00, GRID_HZ, 0.0, axMean, null)
			val axRms = FloatArray(n) { sqrt(max(axMean[it].toDouble(), 0.0)).toFloat() }
			val omCleanG = omMagCleanArr[guardImu]!!
			val omSqG = FloatArray(n) { omCleanG[it] * omCleanG[it] }
			val omMeanG = FloatArray(n)
			maskedBoxMean(omSqG, gOk, 1.00, GRID_HZ, 0.0, omMeanG, null)
			val omRms = FloatArray(n) { sqrt(max(omMeanG[it].toDouble(), 0.0)).toFloat() }
			val gCk = BooleanArray(n) { hasFlag(gFlags, it, FLAG_CHUNK_OK) }
			val gTiltSm = FloatArray(n)
			maskedBoxMean(tiltDegArr[guardImu]!!, gCk, 1.00, GRID_HZ, 0.0, gTiltSm, null)
			val envN = winN(1.20, GRID_HZ)
			val axEnv = FloatArray(n)
			maximumFilter1dNearest(axRms, envN, axEnv)
			val axFracRaw = FloatArray(n) { (axRms[it].toDouble() / (omRms[it].toDouble() + 0.05)).toFloat() }
			val axFrac = FloatArray(n)
			maximumFilter1dNearest(axFracRaw, envN, axFrac)
			for (i in 0 until n) {
				val deepBend = sigmoid((gTiltSm[i].toDouble() - 30.0) / 8.0)
				val turnRisk = sigmoid((axEnv[i].toDouble() * RAD_TO_DEG - 10.0) / 3.5) *
					sigmoid((axFrac[i].toDouble() - 0.14) / 0.05)
				chestSagGuardCleanW[i] = (1.0 - deepBend * turnRisk).coerceIn(0.0, 1.0).toFloat()
			}
		}

		return CleanRegimesData(
			footContactLW = fcL,
			footContactRW = fcR,
			ankleStillLW = asL,
			ankleStillRW = asR,
			supportWithMotionLW = swmL,
			supportWithMotionRW = swmR,
			stancePostureW = stancePostureW,
			supportLW = locL.support,
			supportRW = locR.support,
			pivotFixedLW = locL.pivot,
			pivotFixedRW = locR.pivot,
			rollingLW = locL.roll,
			rollingRW = locR.roll,
			shankStillLW = locL.quiet,
			shankStillRW = locR.quiet,
			swingLW = locL.swing,
			swingRW = locR.swing,
			walkMotionW = walkMotionW,
			walkMotionValid = walkMotionValid,
			pivotValidL = locL.valid,
			pivotValidR = locR.valid,
			nonSeatedCleanW = nsCleanW,
			nonSeatedCleanLW = nsCleanL,
			nonSeatedCleanRW = nsCleanR,
			bodyStillCleanW = bodyStillCleanW,
			quietStandCleanW = quietStandCleanW,
			bendExcCleanW = bendExcCleanW,
			chestSagGuardCleanW = chestSagGuardCleanW,
			lyingOnlyClip = lyingOnlyClip,
		)
	}

	private fun computeNonSeatedCleanLeg(
		thImu: Int,
		conn: BooleanArray,
		cosInterpArr: Array<FloatArray?>,
		dropSm: FloatArray,
		dropLong: FloatArray,
		chTiltSm: FloatArray,
		shCosSm: FloatArray,
		shConn: Boolean,
		chConn: Boolean,
		hpGate: FloatArray,
		lyingOnlyClip: Boolean,
		n: Int,
	): FloatArray {
		val out = FloatArray(n)
		if (lyingOnlyClip) return out
		val allTrue = BooleanArray(n) { true }
		if (conn[thImu]) {
			val ci = cosInterpArr[thImu]!!
			val thCosSm = FloatArray(n)
			val thCosLong = FloatArray(n)
			maskedBoxMean(ci, allTrue, 0.30, GRID_HZ, 1.0, thCosSm, null)
			maskedBoxMean(ci, allTrue, 1.50, GRID_HZ, 1.0, thCosLong, null)
			for (i in 0 until n) {
				val thGate = sigmoid((thCosSm[i].toDouble() - 0.22) / 0.08)
				val couch = sigmoid((dropLong[i].toDouble() - 0.14) / 0.04) * sigmoid((0.30 - thCosLong[i].toDouble()) / 0.07)
				val chair = if (chConn) {
					sigmoid((dropSm[i].toDouble() - 0.14) / 0.03) *
						sigmoid((0.60 - thCosSm[i].toDouble()) / 0.08) *
						sigmoid((34.0 - chTiltSm[i].toDouble()) / 5.0)
				} else {
					sigmoid((dropSm[i].toDouble() - 0.16) / 0.03) * sigmoid((0.45 - thCosSm[i].toDouble()) / 0.08)
				}
				var ns = thGate * (1.0 - 0.95 * couch) * (1.0 - 0.95 * chair)
				if (shConn) {
					val kneel = sigmoid((dropSm[i].toDouble() - 0.18) / 0.04) * sigmoid((0.45 - shCosSm[i].toDouble()) / 0.08)
					ns *= (1.0 - 0.95 * kneel)
				}
				out[i] = (ns * hpGate[i].toDouble()).coerceIn(0.0, 1.0).toFloat()
			}
		} else {
			for (i in 0 until n) {
				var ns = sigmoid((0.28 - dropSm[i].toDouble()) / 0.08)
				if (shConn) {
					val kneel = sigmoid((dropSm[i].toDouble() - 0.18) / 0.04) * sigmoid((0.45 - shCosSm[i].toDouble()) / 0.08)
					ns *= (1.0 - 0.95 * kneel)
				}
				out[i] = (ns * hpGate[i].toDouble()).coerceIn(0.0, 1.0).toFloat()
			}
		}
		return out
	}

	private fun computeFootAndAnkleClean(
		shImu: Int,
		conn: BooleanArray,
		hasAcc: BooleanArray,
		omMagCleanArr: Array<FloatArray?>,
		omOkCleanArr: Array<BooleanArray?>,
		aMagCleanArr: Array<FloatArray?>,
		aOkCleanArr: Array<BooleanArray?>,
		shCosSm: FloatArray,
		nsSide: FloatArray,
		n: Int,
		fcOut: FloatArray,
		asOut: FloatArray,
		swmOut: FloatArray,
	) {
		if (!conn[shImu]) return
		val om = omMagCleanArr[shImu]!!
		val omOk = omOkCleanArr[shImu]!!
		val am = aMagCleanArr[shImu]!!
		val aOk = aOkCleanArr[shImu]!!
		val okM = BooleanArray(n) { omOk[it] && (!hasAcc[shImu] || aOk[it]) }
		val eFc = FloatArray(n)
		val eAs = FloatArray(n)
		if (hasAcc[shImu]) {
			for (i in 0 until n) {
				eFc[i] = (sq(am[i].toDouble() / FC_SIGMA_A) + sq(om[i].toDouble() / FC_SIGMA_W)).toFloat()
				eAs[i] = (sq(am[i].toDouble() / AS_SIGMA_A) + sq(om[i].toDouble() / AS_SIGMA_W)).toFloat()
			}
		} else {
			for (i in 0 until n) {
				eFc[i] = sq(om[i].toDouble() / FC_GYRO_ONLY_W).toFloat()
				eAs[i] = sq(om[i].toDouble() / AS_GYRO_ONLY_W).toFloat()
			}
		}
		val fcStat = FloatArray(n)
		val asStat = FloatArray(n)
		val fcHas = BooleanArray(n)
		val asHas = BooleanArray(n)
		maskedBoxMean(eFc, okM, 0.20, GRID_HZ, 0.0, fcStat, fcHas)
		maskedBoxMean(eAs, okM, 0.20, GRID_HZ, 0.0, asStat, asHas)
		for (i in 0 until n) {
			val gate = sigmoid((shCosSm[i].toDouble() - 0.55) / 0.08) * nsSide[i].toDouble()
			val pFc = if (fcHas[i]) exp(-0.5 * fcStat[i].toDouble().coerceIn(0.0, 200.0)) else 0.0
			val pAs = if (asHas[i]) exp(-0.5 * asStat[i].toDouble().coerceIn(0.0, 200.0)) else 0.0
			val fc = (pFc * gate).coerceIn(0.0, 1.0)
			val aS = (pAs * gate).coerceIn(0.0, 1.0)
			fcOut[i] = fc.toFloat()
			asOut[i] = aS.toFloat()
			swmOut[i] = (fc - aS).coerceIn(0.0, 1.0).toFloat()
		}
	}

	private fun computeStancePosture(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		priorNonSeated: FloatArray,
		dropFrac: FloatArray,
		chestTiltDeg: FloatArray,
		thighLCos: FloatArray,
		thighRCos: FloatArray,
		flagsArr: Array<ByteArray?>,
		n: Int,
	): FloatArray {
		val head = precond.sensors[S_HEAD] ?: return priorNonSeated.copyOf()
		val req = intArrayOf(IMU_L_TH, IMU_R_TH, IMU_CHEST)
		for (imu in req) {
			if (flagsArr[imu] == null || polarity.quarantined[imu]) return priorNonSeated.copyOf()
		}
		val valid = BooleanArray(n) { i ->
			hasFlag(head.flags, i, FLAG_OBSERVED) &&
				hasFlag(flagsArr[IMU_L_TH]!!, i, FLAG_OBSERVED) &&
				hasFlag(flagsArr[IMU_R_TH]!!, i, FLAG_OBSERVED) &&
				hasFlag(flagsArr[IMU_CHEST]!!, i, FLAG_OBSERVED) &&
				dropFrac[i].isFinite() &&
				chestTiltDeg[i].isFinite() &&
				thighLCos[i].isFinite() &&
				thighRCos[i].isFinite()
		}
		val vf = FloatArray(n) { if (valid[it]) 1f else 0f }
		fun sm(x: FloatArray, sec: Double): FloatArray {
			val w = max(1, (sec * GRID_HZ).roundToInt())
			val num = FloatArray(n)
			val den = FloatArray(n)
			val clean = FloatArray(n) { if (valid[it]) x[it] else 0f }
			boxMeanNearest(clean, w, num)
			boxMeanNearest(vf, w, den)
			return FloatArray(n) { (num[it].toDouble() / max(den[it].toDouble(), 1e-12)).toFloat() }
		}
		val thLSm = sm(thighLCos, 0.30)
		val thRSm = sm(thighRCos, 0.30)
		val dropSm = sm(dropFrac, 0.40)
		val chSm = sm(chestTiltDeg, 0.40)
		return FloatArray(n) { i ->
			if (!valid[i]) {
				priorNonSeated[i]
			} else {
				val tilted = sigmoid((0.60 - max(thLSm[i].toDouble(), thRSm[i].toDouble())) / 0.08)
				val chair = sigmoid((dropSm[i].toDouble() - 0.14) / 0.03) * tilted * sigmoid((34.0 - chSm[i].toDouble()) / 5.0)
				min(priorNonSeated[i].toDouble(), 1.0 - 0.95 * chair).toFloat()
			}
		}
	}

	private fun computeLocalSupportSide(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		shImu: Int,
		flags: ByteArray?,
		acc: Array<FloatArray>?,
		omegaRad: FloatArray?,
		stancePostureW: FloatArray,
		n: Int,
	): LocalSupportResult {
		val valid = BooleanArray(n)
		val quiet = FloatArray(n)
		val pivot = FloatArray(n)
		val support = FloatArray(n)
		val roll = FloatArray(n)
		val swing = FloatArray(n)
		val ps = precond.sensors[imuToSensor(shImu)]
		if (flags == null || acc == null || omegaRad == null || ps == null || polarity.quarantined[shImu] || !ps.hasAcceleration) {
			return LocalSupportResult(valid, quiet, pivot, support, roll, swing)
		}
		val ax = acc[0]
		val ay = acc[1]
		val az = acc[2]
		for (i in 0 until n) {
			valid[i] = hasFlag(flags, i, FLAG_OBSERVED) &&
				hasFlag(flags, i, FLAG_DERIV_OBS) &&
				ax[i].isFinite() &&
				ay[i].isFinite() &&
				az[i].isFinite() &&
				omegaRad[i].isFinite()
		}
		val velScale2 = sq(LM_ACC_SCALE * LM_STEP_S)
		val neighborhood = 2 * (LM_STEP_S * GRID_HZ).roundToInt() + 1
		val shortW = max(1, (LM_SHORT_S * GRID_HZ).roundToInt())
		val shortL = shortW / 2
		val shortR = shortW - 1 - shortL
		val nbL = neighborhood / 2
		val nbR = neighborhood - 1 - nbL
		val invQ2 = 1.0 / sq(LM_QUIET_RATE)
		val invF2 = 1.0 / sq(LM_FLEX_RATE)
		val invA2 = 1.0 / sq(LM_ACC_SCALE)
		val halfDt = 0.5 * DT_GRID

		// Streaming O(1)-memory ring buffers (zero full-length DoubleArray(m) allocations for -Xmx128M)
		var ringCap = 16
		while (ringCap < neighborhood + 2) ringCap = ringCap shl 1
		val mask = ringCap - 1
		val qRing = DoubleArray(ringCap)
		val fRing = DoubleArray(ringCap)
		val wtRing = DoubleArray(ringCap)
		val vxRing = DoubleArray(ringCap)
		val vyRing = DoubleArray(ringCap)
		val vzRing = DoubleArray(ringCap)
		val wvxRing = DoubleArray(ringCap)
		val wvyRing = DoubleArray(ringCap)
		val wvzRing = DoubleArray(ringCap)

		var i = 0
		while (i < n) {
			if (!valid[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && valid[i]) i++
			val m = i - s
			if (m < shortW) {
				for (k in s until i) valid[k] = false
				continue
			}

			var pushed = -1
			var vxCur = 0.0
			var vyCur = 0.0
			var vzCur = 0.0
			for (k in 0 until m) {
				val need = min(m - 1, k + nbR)
				while (pushed < need) {
					val j = pushed + 1
					if (j > 0) {
						val g0 = s + j - 1
						val g1 = s + j
						vxCur += (ax[g0].toDouble() + ax[g1].toDouble()) * halfDt
						vyCur += (ay[g0].toDouble() + ay[g1].toDouble()) * halfDt
						vzCur += (az[g0].toDouble() + az[g1].toDouble()) * halfDt
					}
					val sLo = max(0, j - shortL)
					val sHi = min(m - 1, j + shortR)
					val cnt = (sHi - sLo + 1).toDouble()
					var a2Sum = 0.0
					var w2Sum = 0.0
					for (p in sLo..sHi) {
						val gp = s + p
						val axp = ax[gp].toDouble()
						val ayp = ay[gp].toDouble()
						val azp = az[gp].toDouble()
						a2Sum += axp * axp + ayp * ayp + azp * azp
						val wp = omegaRad[gp].toDouble()
						w2Sum += wp * wp
					}
					val acc2 = (a2Sum / cnt) * invA2
					val rate2 = w2Sum / cnt
					val qVal = 1.0 / (1.0 + max(acc2 + rate2 * invQ2, 0.0))
					val flVal = max(acc2 + rate2 * invF2, 0.0) / 3.0
					val wVal = 1.0 / sq(1.0 + flVal)
					val slot = j and mask
					qRing[slot] = qVal
					fRing[slot] = flVal
					wtRing[slot] = wVal
					vxRing[slot] = vxCur
					vyRing[slot] = vyCur
					vzRing[slot] = vzCur
					wvxRing[slot] = vxCur * wVal
					wvyRing[slot] = vyCur * wVal
					wvzRing[slot] = vzCur * wVal
					pushed = j
				}

				val lo = max(0, k - nbL)
				val hi = min(m - 1, k + nbR)
				var denSum = 0.0
				var mxSum = 0.0
				var mySum = 0.0
				var mzSum = 0.0
				for (p in lo..hi) {
					val sp = p and mask
					denSum += wtRing[sp]
					mxSum += wvxRing[sp]
					mySum += wvyRing[sp]
					mzSum += wvzRing[sp]
				}
				val dSafe = max(denSum, 1e-12)
				val sk = k and mask
				val ex = vxRing[sk] - mxSum / dSafe
				val ey = vyRing[sk] - mySum / dSafe
				val ez = vzRing[sk] - mzSum / dSafe
				val spd2 = ex * ex + ey * ey + ez * ez
				val lowSpd = 1.0 / (1.0 + sq(spd2 / velScale2))
				val g = s + k
				val pos = stancePostureW[g].toDouble().coerceIn(0.0, 1.0)
				val sup = pos * lowSpd
				val piv = sup / (1.0 + fRing[sk])
				val qk = qRing[sk]
				quiet[g] = qk.toFloat()
				support[g] = sup.toFloat()
				swing[g] = (pos * (1.0 - lowSpd)).toFloat()
				pivot[g] = piv.toFloat()
				roll[g] = ((sup - piv) * (1.0 - qk)).toFloat()
			}
		}
		return LocalSupportResult(valid, quiet, pivot, support, roll, swing)
	}

	private fun boxMeanNearest(x: FloatArray, win: Int, out: FloatArray) {
		val n = x.size
		if (n == 0) return
		if (win <= 1 || n == 1) {
			System.arraycopy(x, 0, out, 0, n)
			return
		}
		val origin = -(win / 2)
		val invW = 1.0 / win.toDouble()
		for (i in 0 until n) {
			var s = 0.0
			for (off in 0 until win) {
				s += x[(i + origin + off).coerceIn(0, n - 1)].toDouble()
			}
			out[i] = (s * invW).toFloat()
		}
	}

	private fun computeAxialSpinMag(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		uStand: DoubleArray,
		n: Int,
		out: FloatArray,
	) {
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rCur = DoubleArray(9)
		val dR = DoubleArray(9)
		val omB = DoubleArray(3)
		val omW = DoubleArray(3)
		val axW = DoubleArray(3)
		val invDt = 1.0 / DT_GRID
		val inv2Dt = 0.5 / DT_GRID
		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			val m = e - s
			if (m < 3) continue
			for (k in 0 until m) {
				val i = s + k
				if (!hasFlag(flags, i, FLAG_DERIV_OBS)) continue
				val scale: Double
				if (k == 0) {
					quatAt(qx, qy, qz, qw, s, rA)
					quatAt(qx, qy, qz, qw, s + 1, rB)
					System.arraycopy(rA, 0, rCur, 0, 9)
					scale = invDt
				} else if (k == m - 1) {
					quatAt(qx, qy, qz, qw, e - 2, rA)
					quatAt(qx, qy, qz, qw, e - 1, rB)
					System.arraycopy(rB, 0, rCur, 0, 9)
					scale = invDt
				} else {
					quatAt(qx, qy, qz, qw, i - 1, rA)
					quatAt(qx, qy, qz, qw, i + 1, rB)
					quatAt(qx, qy, qz, qw, i, rCur)
					scale = inv2Dt
				}
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, omB, 0)
				omB[0] *= scale
				omB[1] *= scale
				omB[2] *= scale
				IkMath.mat3MulVec(rCur, 0, omB[0], omB[1], omB[2], omW, 0)
				IkMath.mat3MulVec(rCur, 0, uStand[0], uStand[1], uStand[2], axW, 0)
				val axDot = abs(omW[0] * axW[0] + omW[1] * axW[1] + omW[2] * axW[2])
				out[i] = max(axDot, abs(omW[1])).toFloat()
			}
		}
	}

	private fun accumulateWorldOmegaStatsClean(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		n: Int,
		omSqAcc: FloatArray,
		omCntAcc: IntArray,
		omMagOut: FloatArray?,
		omOkOut: BooleanArray?,
	) {
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rCur = DoubleArray(9)
		val dR = DoubleArray(9)
		val omB = DoubleArray(3)
		val omW = DoubleArray(3)
		val invDt = 1.0 / DT_GRID
		val inv2Dt = 0.5 / DT_GRID
		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			val m = e - s
			if (m < 3) continue
			for (k in 0 until m) {
				val i = s + k
				if (!hasFlag(flags, i, FLAG_DERIV_OBS)) continue
				val scale: Double
				if (k == 0) {
					quatAt(qx, qy, qz, qw, s, rA)
					quatAt(qx, qy, qz, qw, s + 1, rB)
					System.arraycopy(rA, 0, rCur, 0, 9)
					scale = invDt
				} else if (k == m - 1) {
					quatAt(qx, qy, qz, qw, e - 2, rA)
					quatAt(qx, qy, qz, qw, e - 1, rB)
					System.arraycopy(rB, 0, rCur, 0, 9)
					scale = invDt
				} else {
					quatAt(qx, qy, qz, qw, i - 1, rA)
					quatAt(qx, qy, qz, qw, i + 1, rB)
					quatAt(qx, qy, qz, qw, i, rCur)
					scale = inv2Dt
				}
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, omB, 0)
				omB[0] *= scale
				omB[1] *= scale
				omB[2] *= scale
				IkMath.mat3MulVec(rCur, 0, omB[0], omB[1], omB[2], omW, 0)
				val sqMag = omW[0] * omW[0] + omW[1] * omW[1] + omW[2] * omW[2]
				if (!sqMag.isFinite()) continue
				omSqAcc[i] += sqMag.toFloat()
				omCntAcc[i]++
				if (omMagOut != null) omMagOut[i] = sqrt(sqMag).toFloat()
				if (omOkOut != null) omOkOut[i] = true
			}
		}
	}

	private fun applyPreserveOtherPairs(
		name: String,
		res: CalibV34SubsysBalance,
		bandMasks: Array<Array<ByteArray?>>,
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult?,
		dtS: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val n = res.wBal.size
		val band = if (name == "strap") BAND_STRAP_4_2HZ else BAND_BODY_3_5HZ
		val masks = bandMasks[band]
		val edges = ArrayList<Pair<Int, Int>>(8)
		edges.add(Pair(S_HIP, S_L_TH))
		edges.add(Pair(S_HIP, S_R_TH))
		edges.add(Pair(S_L_TH, S_L_SH))
		edges.add(Pair(S_R_TH, S_R_SH))
		if (name != "lower") {
			val mw = masks[S_WAIST]
			if (mw != null && countFlag(mw, FLAG_DERIV_OBS) > 0) {
				edges.add(Pair(S_CHEST, S_WAIST))
				edges.add(Pair(S_WAIST, S_HIP))
			} else {
				edges.add(Pair(S_CHEST, S_HIP))
			}
			if (name == "svf_body") {
				edges.add(Pair(S_HEAD, S_CHEST))
			} else {
				edges.add(Pair(S_CHEST, S_L_UA))
				edges.add(Pair(S_CHEST, S_R_UA))
			}
		}
		fun usable(s: Int): Boolean {
			if (CalibV34Contracts.isOptical(s)) return true
			val imu = CalibV34Contracts.sensorToImu(s)
			if (polarity != null && polarity.quarantined[imu]) return false
			return precond.sensors[s]?.hasAcceleration ?: true
		}
		val valid = BooleanArray(n) { res.wBal[it] > 0f && res.wBal[it].isFinite() }
		val extra = BooleanArray(n)
		for ((la, rb) in edges) {
			if (!usable(la) || !usable(rb)) continue
			val ma = masks[la] ?: continue
			val mb = masks[rb] ?: continue
			for (i in 0 until n) {
				if (!valid[i] && hasFlag(ma, i, FLAG_DERIV_OBS) && hasFlag(mb, i, FLAG_DERIV_OBS)) {
					extra[i] = true
				}
			}
		}
		if (name == "lower") {
			val mg = bandMasks[BAND_GEOM]
			val mh = mg[S_HEAD]
			val mhp = mg[S_HIP]
			if (mh != null && mhp != null) {
				for (i in 0 until n) {
					if (extra[i] && hasFlag(mh, i, FLAG_OBSERVED) && hasFlag(mhp, i, FLAG_OBSERVED)) {
						extra[i] = false
					}
				}
			}
		}
		var nExtra = 0
		var nValidOrig = 0
		for (i in 0 until n) {
			if (valid[i]) nValidOrig++
			if (extra[i]) nExtra++
		}
		if (nExtra == 0) return res
		val mass = nExtra.toDouble() * dtS
		var unit = dtS / (mass + rhoFloorS)
		if (nValidOrig > 0) {
			val vw = DoubleArray(nValidOrig)
			var w = 0
			for (i in 0 until n) if (valid[i]) vw[w++] = res.wBal[i].toDouble()
			IkMath.sortInPlace(vw, w)
			val med = IkMath.percentileSorted(vw, w, 50.0)
			if (med < unit) unit = med
		}
		val wOut = res.wBal.copyOf()
		val unitF = unit.toFloat()
		var sumW = 0.0
		var sumW2 = 0.0
		var nValid = 0
		for (i in 0 until n) {
			if (extra[i]) wOut[i] = unitF
			if (valid[i] || extra[i]) {
				val v = wOut[i].toDouble()
				sumW += v
				sumW2 += v * v
				nValid++
			}
		}
		val nEff = if (sumW2 > EPS12) (sumW * sumW) / sumW2 else 0.0
		return CalibV34SubsysBalance(
			available = true,
			nValid = nValid,
			sumWS = sumW,
			nEff = nEff,
			wBal = wOut,
		)
	}

	private fun computeRegimeDiagnostics(
		precond: CalibV34PrecondResult,
		hmd: HmdKinematics,
		reg: MotionRegimesData,
		rStand: Array<DoubleArray>,
		hmdYawStandRad: Double,
		n: Int,
	): RegimeDiagnostics {
		var squatBendFrames = 0
		var headTurnFrames = 0
		var walkFwdSamples = 0
		for (i in 0 until n) {
			if (reg.bendExcW[i] >= 0.35f || hmd.dropFrac[i] >= 0.08f) squatBendFrames++
			if (reg.walkSwingW[i] >= 0.35f) walkFwdSamples++
			if (hmd.obs[i] && reg.bodyStillW[i] >= 0.5f && hmd.vXzMps[i] <= 0.15f) {
				val yawDeltaDeg = abs(IkMath.wrapRad(hmd.hmdYawRad[i].toDouble() - hmdYawStandRad)) * RAD_TO_DEG
				if (hmd.hmdOmegaDps[i] > 20.0f || yawDeltaDeg > 15.0) headTurnFrames++
			}
		}

		val peakTiltDeg = DoubleArray(NUM_IMU)
		val rCur = DoubleArray(9)
		for (imu in 0 until NUM_IMU) {
			val ps = precond.sensors[imuToSensor(imu)] ?: continue
			if (!ps.present) continue
			val rS = rStand[imu]
			var pk = 0.0
			for (i in 0 until n) {
				if (!hasFlag(ps.flags, i, FLAG_OBSERVED)) continue
				IkMath.quatToMat3(
					ps.qx[i].toDouble(),
					ps.qy[i].toDouble(),
					ps.qz[i].toDouble(),
					ps.qw[i].toDouble(),
					rCur,
					0,
				)
				val uy = (rCur[3] * rS[3] + rCur[4] * rS[4] + rCur[5] * rS[5]).coerceIn(-1.0, 1.0)
				val tilt = acos(uy) * RAD_TO_DEG
				if (tilt > pk) pk = tilt
			}
			peakTiltDeg[imu] = pk
		}
		return RegimeDiagnostics(squatBendFrames, headTurnFrames, walkFwdSamples, peakTiltDeg)
	}

	private fun refineLiveStandLockHmdYaw(
		precond: CalibV34PrecondResult,
		hmd: HmdKinematics,
		rStand: Array<DoubleArray>,
		i0: Int,
		standYawRad: Double,
		yStandM: Double,
	): Double {
		val n = precond.nGrid
		if (n < 3) return standYawRad
		val torsoImus = IntArray(3)
		var nTorso = 0
		val candTorso = intArrayOf(IMU_HIP, IMU_WAIST, IMU_CHEST)
		for (imu in candTorso) {
			val ps = precond.sensors[imuToSensor(imu)]
			if (ps != null && ps.present) torsoImus[nTorso++] = imu
		}
		if (nTorso == 0) return standYawRad

		val torsoYaw = Array(nTorso) { DoubleArray(n) }
		val maxTorsoTilt = DoubleArray(n)
		val torsoOkAll = BooleanArray(n) { true }
		val rawYawArr = DoubleArray(n)
		val rawYawOk = BooleanArray(n)
		val rCur = DoubleArray(9)
		val rt = DoubleArray(9)

		for (ti in 0 until nTorso) {
			val imu = torsoImus[ti]
			val ps = precond.sensors[imuToSensor(imu)]!!
			val r0 = rStand[imu]
			var iAnchor = -1
			for (i in 0 until n) {
				if (!hasFlag(ps.flags, i, FLAG_OBSERVED)) {
					torsoOkAll[i] = false
					rawYawOk[i] = false
					continue
				}
				IkMath.quatToMat3(
					ps.qx[i].toDouble(),
					ps.qy[i].toDouble(),
					ps.qz[i].toDouble(),
					ps.qw[i].toDouble(),
					rCur,
					0,
				)
				IkMath.mat3MulTransB(rCur, 0, r0, 0, rt, 0)
				val tiltDeg = acos(rt[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (tiltDeg.isFinite() && tiltDeg > maxTorsoTilt[i]) maxTorsoTilt[i] = tiltDeg
				val sinTerm = rt[2] - rt[6]
				val cosTerm = rt[0] + rt[8]
				if (sinTerm.isFinite() && cosTerm.isFinite() && sinTerm * sinTerm + cosTerm * cosTerm >= 1e-12) {
					rawYawArr[i] = IkMath.wrapRad(atan2(sinTerm, cosTerm))
					rawYawOk[i] = true
					if (iAnchor < 0 || i == i0) iAnchor = i
				} else {
					torsoOkAll[i] = false
					rawYawOk[i] = false
				}
			}
			if (iAnchor < 0) return standYawRad
			val anchorYaw = rawYawArr[iAnchor]
			torsoYaw[ti][iAnchor] = anchorYaw
			var prevFwd = anchorYaw
			for (i in (iAnchor + 1) until n) {
				if (rawYawOk[i]) prevFwd += IkMath.wrapRad(rawYawArr[i] - prevFwd)
				torsoYaw[ti][i] = prevFwd
			}
			var prevBwd = anchorYaw
			for (i in (iAnchor - 1) downTo 0) {
				if (rawYawOk[i]) prevBwd += IkMath.wrapRad(rawYawArr[i] - prevBwd)
				torsoYaw[ti][i] = prevBwd
			}
		}

		val psLt = precond.sensors[S_L_TH]
		val psRt = precond.sensors[S_R_TH]
		var firstSquatIdx = -1
		var lastSquatIdx = -1
		var nSquatF = 0
		for (i in 0 until n) {
			var thSum = 0.0
			var thCnt = 0
			if (psLt != null && psLt.present && hasFlag(psLt.flags, i, FLAG_OBSERVED)) {
				IkMath.quatToMat3(
					psLt.qx[i].toDouble(),
					psLt.qy[i].toDouble(),
					psLt.qz[i].toDouble(),
					psLt.qw[i].toDouble(),
					rCur,
					0,
				)
				val r0 = rStand[IMU_L_TH]
				val rt11 = (rCur[3] * r0[3] + rCur[4] * r0[4] + rCur[5] * r0[5]).coerceIn(-1.0, 1.0)
				thSum += acos(rt11) * RAD_TO_DEG
				thCnt++
			}
			if (psRt != null && psRt.present && hasFlag(psRt.flags, i, FLAG_OBSERVED)) {
				IkMath.quatToMat3(
					psRt.qx[i].toDouble(),
					psRt.qy[i].toDouble(),
					psRt.qz[i].toDouble(),
					psRt.qw[i].toDouble(),
					rCur,
					0,
				)
				val r0 = rStand[IMU_R_TH]
				val rt11 = (rCur[3] * r0[3] + rCur[4] * r0[4] + rCur[5] * r0[5]).coerceIn(-1.0, 1.0)
				thSum += acos(rt11) * RAD_TO_DEG
				thCnt++
			}
			val thTiltDeg = if (thCnt > 0) thSum / thCnt.toDouble() else 0.0
			if (thTiltDeg >= 12.0 || maxTorsoTilt[i] >= 12.0) {
				nSquatF++
				if (firstSquatIdx < 0) firstSquatIdx = i
				lastSquatIdx = i
			}
		}
		if (nSquatF < 15) {
			firstSquatIdx = -1
			lastSquatIdx = -1
		}

		val expBodyH = hmd.heightScaleM.coerceIn(1.10, 2.20)
		val validUp = BooleanArray(n)
		val bodyYaw = DoubleArray(n)
		for (i in 0 until n) {
			val hy = hmd.headYM[i].toDouble()
			if (!hmd.obs[i] || !torsoOkAll[i] || !hy.isFinite() || maxTorsoTilt[i] > 8.0 || hy < yStandM - 0.10 * expBodyH) {
				continue
			}
			bodyYaw[i] = when (nTorso) {
				1 -> torsoYaw[0][i]

				2 -> torsoYaw[0][i] + 0.5 * IkMath.wrapRad(torsoYaw[1][i] - torsoYaw[0][i])

				else -> {
					val a = torsoYaw[0][i]
					val b = a + IkMath.wrapRad(torsoYaw[1][i] - a)
					val c = a + IkMath.wrapRad(torsoYaw[2][i] - a)
					max(min(a, b), min(max(a, b), c))
				}
			}
			validUp[i] = true
		}

		return evalStandLockTwoEvidence(hmd, n, standYawRad, firstSquatIdx, lastSquatIdx, validUp, bodyYaw)
	}

	private fun evalStandLockTwoEvidence(
		hmd: HmdKinematics,
		n: Int,
		standYawRad: Double,
		firstSquatIdx: Int,
		lastSquatIdx: Int,
		validUp: BooleanArray,
		bodyYaw: DoubleArray,
	): Double {
		var psiBody0 = standYawRad
		val totalDur = (n - 1) * DT_GRID
		val trimCut = totalDur - if (totalDur >= 4.0) 2.2 else min(1.5, 0.35 * totalDur)
		val diffYaw = DoubleArray(n)
		val allIdx = IntArray(n)
		var allCnt = 0
		val preEnd = if (firstSquatIdx > 0) firstSquatIdx else 0
		val preIdx = IntArray(n)
		var preCnt = 0
		val postStart = if (lastSquatIdx >= 0) lastSquatIdx + 1 else n
		val postIdx = IntArray(n)
		var postCnt = 0
		val walkIdx = IntArray(n)
		var walkCnt = 0

		val inv2Dt = 1.0 / (2.0 * DT_GRID)
		for (i in 0 until n) {
			if (!validUp[i] || i * DT_GRID >= trimCut) continue
			if (i in 1 until n - 1) {
				if (!hmd.obs[i - 1] || !hmd.obs[i + 1]) continue
				val hRateDps = abs(IkMath.wrapDeg((hmd.hmdYawRad[i + 1] - hmd.hmdYawRad[i - 1]).toDouble() * RAD_TO_DEG)) * inv2Dt
				if (hRateDps > 12.0) continue
				if (validUp[i - 1] && validUp[i + 1]) {
					val bRateDps = abs(IkMath.wrapDeg((bodyYaw[i + 1] - bodyYaw[i - 1]) * RAD_TO_DEG)) * inv2Dt
					if (bRateDps > 15.0) continue
				}
			}
			diffYaw[i] = IkMath.wrapRad(hmd.hmdYawRad[i].toDouble() - bodyYaw[i])
			allIdx[allCnt++] = i
			if (i < preEnd) preIdx[preCnt++] = i
			if (i >= postStart) {
				postIdx[postCnt++] = i
				if (hmd.vXzMps[i] > 0.18f) walkIdx[walkCnt++] = i
			}
		}

		val preDur = preCnt * DT_GRID
		val postDur = postCnt * DT_GRID
		val walkDur = walkCnt * DT_GRID
		var overrode = false

		// Evidence (A): pre-squat and post-squat coherent plateaus agree (<= 4.0 deg) and both disagree (> 3.5 deg) with StandLock
		if (preDur >= 1.5 && preCnt >= 5 && postDur >= 2.0 && postCnt >= 5) {
			val medPre = weightedCircMedianDiffYaw(preIdx, preCnt, diffYaw, standYawRad)
			val preInl = inlierDurationDiffYaw(preIdx, preCnt, diffYaw, medPre, 5.0)
			val medPost = weightedCircMedianDiffYaw(postIdx, postCnt, diffYaw, standYawRad)
			val postInl = inlierDurationDiffYaw(postIdx, postCnt, diffYaw, medPost, 5.0)
			if (preInl >= 0.65 * preDur &&
				postInl >= 0.65 * postDur &&
				abs(IkMath.wrapDeg((medPre - medPost) * RAD_TO_DEG)) <= 4.0 &&
				abs(IkMath.wrapDeg((medPre - standYawRad) * RAD_TO_DEG)) > 3.5 &&
				abs(IkMath.wrapDeg((medPost - standYawRad) * RAD_TO_DEG)) > 3.5
			) {
				psiBody0 = if (postDur >= 3.0) medPost else weightedCircMedianDiffYaw(allIdx, allCnt, diffYaw, standYawRad)
				overrode = true
			}
		}

		// Evidence (B): sustained post-squat active walking (>= 3.0 s > 0.18 m/s, >= 65% inliers within 6 deg) disagreeing > 4.0 deg
		if (!overrode && walkDur >= 3.0 && walkCnt >= 5) {
			val medWalk = weightedCircMedianDiffYaw(walkIdx, walkCnt, diffYaw, standYawRad)
			val walkInl = inlierDurationDiffYaw(walkIdx, walkCnt, diffYaw, medWalk, 6.0)
			if (walkInl >= 3.0 &&
				walkInl >= 0.65 * walkDur &&
				abs(IkMath.wrapDeg((medWalk - standYawRad) * RAD_TO_DEG)) > 4.0
			) {
				psiBody0 = medWalk
			}
		}
		return psiBody0
	}

	private fun weightedCircMedianDiffYaw(
		indices: IntArray,
		rawCnt: Int,
		diffYaw: DoubleArray,
		fallbackRad: Double,
	): Double {
		if (rawCnt <= 0) return fallbackRad
		val maxBins = 240
		val step = max(1, (rawCnt + maxBins - 1) / maxBins)
		val angs = DoubleArray(min(rawCnt, maxBins + 1))
		val wts = DoubleArray(angs.size)
		var m = 0
		var s = 0
		while (s < rawCnt && m < angs.size) {
			val e = min(rawCnt, s + step)
			angs[m] = diffYaw[indices[(s + e) ushr 1]]
			wts[m] = (e - s).toDouble()
			m++
			s = e
		}
		var bestA = angs[0]
		var bestC = Double.POSITIVE_INFINITY
		for (a in 0 until m) {
			var c = 0.0
			for (b in 0 until m) c += wts[b] * abs(IkMath.wrapRad(angs[b] - angs[a]))
			if (c < bestC) {
				bestC = c
				bestA = angs[a]
			}
		}
		return IkMath.wrapRad(bestA)
	}

	private fun inlierDurationDiffYaw(
		indices: IntArray,
		rawCnt: Int,
		diffYaw: DoubleArray,
		med: Double,
		tolDeg: Double,
	): Double {
		var cnt = 0
		for (p in 0 until rawCnt) {
			val idx = indices[p]
			if (abs(IkMath.wrapDeg((diffYaw[idx] - med) * RAD_TO_DEG)) <= tolDeg) cnt++
		}
		return cnt * DT_GRID
	}

	private fun computeRStandPerImu(
		precond: CalibV34PrecondResult,
		i0: Int,
		override: UnifiedCalibrationSolver.StandAnchorInput?,
	): Array<DoubleArray> {
		val n = precond.nGrid
		val out = Array(NUM_IMU) { IkMath.identityMat3() }
		for (imu in 0 until NUM_IMU) {
			if (override != null && imu < override.qRawStand.size) {
				val q = override.qRawStand[imu]
				if (IkMath.isFiniteNonZeroQuat(q)) {
					IkMath.quatToMat3(q, out[imu], 0)
					continue
				}
			}
			val ps = precond.sensors[imuToSensor(imu)] ?: continue
			if (n <= 0 || !ps.present) continue
			var pick = -1
			if (i0 in 0 until n && hasFlag(ps.flags, i0, FLAG_OBSERVED)) {
				pick = i0
			} else {
				var bestDist = Int.MAX_VALUE
				for (i in 0 until n) {
					if (hasFlag(ps.flags, i, FLAG_OBSERVED)) {
						val d = abs(i - i0)
						if (d < bestDist) {
							bestDist = d
							pick = i
						}
					}
				}
			}
			if (pick >= 0) {
				IkMath.quatToMat3(
					ps.qx[pick].toDouble(),
					ps.qy[pick].toDouble(),
					ps.qz[pick].toDouble(),
					ps.qw[pick].toDouble(),
					out[imu],
					0,
				)
			}
		}
		return out
	}

	// =========================================================================
	// R5 Section 4: Blind Auto-ID (Single-Filtered body_3_5hz, R4-Aware)
	// =========================================================================

	private class AutoIdOutcome(
		val permToCanonical: IntArray,
		val identified: Boolean,
		val swapped: Boolean,
		val lrConfident: Boolean,
		val lrSnr: Double,
		val margin: Double = 0.0,
		val armSidesKnown: Boolean = false,
		val reason: String = "",
		val withheldSamples: Int = 0,
		val confirmationMargin: Double = Double.NaN,
		val activeMask: Int = 0,
		val movableMask: Int = 0,
		val optMask: Int = 0,
	)

	private class AutoIdInternalResult(
		val outcome: AutoIdOutcome,
		val isolated: BooleanArray?,
	)

	private class JointPairFit(
		val errNorm: Double,
		val psiRToC: Double,
		val uC: DoubleArray,
		val uR: DoubleArray,
	)

	private class LrWidthResult(
		val observable: Boolean,
		val widthM: Double,
		val snr: Double,
	)

	private fun countDerivObsWithMask(flags: ByteArray, winMask: BooleanArray?): Int {
		var c = 0
		if (winMask == null) {
			for (i in flags.indices) {
				if ((flags[i].toInt() and FLAG_DERIV_OBS) != 0) c++
			}
		} else {
			for (i in flags.indices) {
				if ((flags[i].toInt() and FLAG_DERIV_OBS) != 0 && winMask[i]) c++
			}
		}
		return c
	}

	private fun permMatchesOnMask(a: IntArray, b: IntArray, mask: Int): Boolean {
		for (imu in 0 until NUM_IMU) {
			if ((mask and (1 shl imu)) != 0 && a[imu] != b[imu]) return false
		}
		return true
	}

	/** Find unsupported motion before choosing which joints form the tree. */
	private fun isolatedAcceleration(
		allNodes: IntArray,
		nNodes: Int,
		movableMask: Int,
		pairFit: Array<Array<JointPairFit?>>,
		bsMap: Array<CalibV34BandSensor?>,
		kMap: Array<Array<FloatArray>?>,
		n: Int,
	): BooleanArray {
		val isolated = BooleanArray(n)
		if (nNodes == 0 || n == 0) return isolated
		val isMovableNode = BooleanArray(nNodes)
		for (i in 0 until nNodes) {
			val sIdx = allNodes[i]
			if (sIdx >= NUM_OPT) {
				val imu = sIdx - NUM_OPT
				if ((movableMask and (1 shl imu)) != 0) isMovableNode[i] = true
			}
		}
		val chunkSize = 4096
		val closest = Array(nNodes) { DoubleArray(chunkSize) }
		var t0 = 0
		while (t0 < n) {
			val len = min(chunkSize, n - t0)
			for (k in 0 until nNodes) {
				val arr = closest[k]
				for (t in 0 until len) arr[t] = Double.POSITIVE_INFINITY
			}
			for (i in 0 until nNodes) {
				val na = allNodes[i]
				val bsA = bsMap[na] ?: continue
				val kA = kMap[na] ?: continue
				val flA = bsA.flags
				for (j in i + 1 until nNodes) {
					val nb = allNodes[j]
					val pf = pairFit[na][nb] ?: continue
					val bsB = bsMap[nb] ?: continue
					val kB = kMap[nb] ?: continue
					val flB = bsB.flags
					val cp = cos(pf.psiRToC)
					val sp = sin(pf.psiRToC)
					val ur0 = pf.uR[0]
					val ur1 = pf.uR[1]
					val ur2 = pf.uR[2]
					val uc0 = pf.uC[0]
					val uc1 = pf.uC[1]
					val uc2 = pf.uC[2]
					val ci = closest[i]
					val cj = closest[j]
					for (t in 0 until len) {
						val idx = t0 + t
						if (!hasFlag(flA, idx, FLAG_DERIV_OBS) || !hasFlag(flB, idx, FLAG_DERIV_OBS)) {
							continue
						}
						val pa0 = bsA.ax[idx].toDouble() + kA[0][idx].toDouble() * ur0 + kA[1][idx].toDouble() * ur1 + kA[2][idx].toDouble() * ur2
						val pa1 = bsA.ay[idx].toDouble() + kA[3][idx].toDouble() * ur0 + kA[4][idx].toDouble() * ur1 + kA[5][idx].toDouble() * ur2
						val pa2 = bsA.az[idx].toDouble() + kA[6][idx].toDouble() * ur0 + kA[7][idx].toDouble() * ur1 + kA[8][idx].toDouble() * ur2
						val pb0 = bsB.ax[idx].toDouble() + kB[0][idx].toDouble() * uc0 + kB[1][idx].toDouble() * uc1 + kB[2][idx].toDouble() * uc2
						val pb1 = bsB.ay[idx].toDouble() + kB[3][idx].toDouble() * uc0 + kB[4][idx].toDouble() * uc1 + kB[5][idx].toDouble() * uc2
						val pb2 = bsB.az[idx].toDouble() + kB[6][idx].toDouble() * uc0 + kB[7][idx].toDouble() * uc1 + kB[8][idx].toDouble() * uc2
						val d0 = (cp * pa0 + sp * pa2) - pb0
						val d1 = pa1 - pb1
						val d2 = (-sp * pa0 + cp * pa2) - pb2
						val err = d0 * d0 + d1 * d1 + d2 * d2
						if (err < ci[t]) ci[t] = err
						if (err < cj[t]) cj[t] = err
					}
				}
			}
			for (t in 0 until len) {
				var totalError = 0.0
				for (k in 0 until nNodes) {
					val v = closest[k][t]
					// A missing partner is no evidence for or against any assignment.
					val clean = if (v == Double.POSITIVE_INFINITY) 0.0 else v
					closest[k][t] = clean
					totalError += clean
				}
				// Challenge times when one IMU disagrees at even its best joint more
				// than all peers combined. Coherent motion elsewhere can be arbitrarily
				// energetic without providing evidence for that IMU's assignment.
				var anySuspect = false
				for (k in 0 until nNodes) {
					if (!isMovableNode[k]) continue
					val ck = closest[k][t]
					if (ck > totalError - ck) {
						anySuspect = true
						break
					}
				}
				if (anySuspect) isolated[t0 + t] = true
			}
			t0 += len
		}
		return isolated
	}

	private fun runBlindAutoId(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarity: CalibV34PolarityResult,
		anchorI0: Int,
	): AutoIdOutcome {
		val n = precond.nGrid
		val first = identifyAutoId(precond, bodyBand, polarity, anchorI0, winMask = null, confirm = false)
		val isolated = first.isolated ?: return first.outcome
		var withheld = 0
		for (b in isolated) {
			if (b) withheld++
		}
		if (withheld == 0) return first.outcome

		// Repeat the complete search with identical withheld times for every
		// competitor. Never promote a runner-up or break a tie by deleting data.
		val confirmMask = BooleanArray(n) { !isolated[it] }
		val check = identifyAutoId(precond, bodyBand, polarity, anchorI0, winMask = confirmMask, confirm = true).outcome
		val sameMovable = first.outcome.movableMask == check.movableMask
		val sameOpt = first.outcome.optMask == check.optMask
		val samePerm = sameMovable && permMatchesOnMask(first.outcome.permToCanonical, check.permToCanonical, first.outcome.activeMask)
		val confirmed = check.identified && sameMovable && sameOpt && samePerm
		return AutoIdOutcome(
			permToCanonical = first.outcome.permToCanonical,
			identified = if (confirmed) first.outcome.identified else false,
			swapped = first.outcome.swapped,
			lrConfident = first.outcome.lrConfident,
			lrSnr = first.outcome.lrSnr,
			margin = first.outcome.margin,
			armSidesKnown = first.outcome.armSidesKnown,
			reason = if (confirmed) "" else "assignment_depends_on_isolated_motion",
			withheldSamples = withheld,
			confirmationMargin = check.margin,
			activeMask = first.outcome.activeMask,
			movableMask = first.outcome.movableMask,
			optMask = first.outcome.optMask,
		)
	}

	private fun identifyAutoId(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		polarity: CalibV34PolarityResult,
		anchorI0: Int,
		winMask: BooleanArray?,
		confirm: Boolean,
	): AutoIdInternalResult {
		val n = precond.nGrid
		val identity = IntArray(NUM_IMU) { it }
		if (n < AUTOID_MIN_EXC) {
			return AutoIdInternalResult(AutoIdOutcome(identity, false, false, false, 0.0), null)
		}

		// Classify IMU slots in canonical Python ALL_IMU_ORDER
		val activeImus = IntArray(NUM_IMU)
		var nActive = 0
		val isActive = BooleanArray(NUM_IMU)
		val isPinned = BooleanArray(NUM_IMU)
		val movableSlots = IntArray(NUM_IMU)
		var nMovable = 0
		var activeMask = 0
		var movableMask = 0

		for (imu in ALL_IMU_ORDER) {
			val sIdx = imuToSensor(imu)
			val ps = precond.sensors[sIdx]
			val bs = bodyBand.sensors[sIdx]
			if (ps == null || bs == null || countDerivObsWithMask(bs.flags, winMask) < AUTOID_MIN_EXC) {
				continue
			}
			activeImus[nActive++] = imu
			isActive[imu] = true
			activeMask = activeMask or (1 shl imu)
			if (!ps.hasAcceleration || polarity.quarantined[imu]) {
				isPinned[imu] = true
			} else {
				movableSlots[nMovable++] = imu
				movableMask = movableMask or (1 shl imu)
			}
		}

		val optPresent = IntArray(NUM_OPT)
		var nOpt = 0
		var optMask = 0
		for (o in 0 until NUM_OPT) {
			val bs = bodyBand.sensors[o]
			if (bs != null && countDerivObsWithMask(bs.flags, winMask) >= AUTOID_MIN_EXC) {
				optPresent[nOpt++] = o
				optMask = optMask or (1 shl o)
			}
		}

		if (nMovable < 2) {
			val noArms = !isActive[IMU_L_UA] && !isActive[IMU_R_UA]
			return AutoIdInternalResult(
				AutoIdOutcome(
					identity, false, false, false, 0.0, 0.0, noArms,
					activeMask = activeMask, movableMask = movableMask, optMask = optMask,
				),
				null,
			)
		}

		// Gather per-sensor K (using precomputed bodyBand.k or fallback)
		val kMap = arrayOfNulls<Array<FloatArray>>(NUM_SENSORS)
		val bsMap = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		for (k in 0 until nOpt) {
			val sIdx = optPresent[k]
			val bs = bodyBand.sensors[sIdx]!!
			bsMap[sIdx] = bs
			kMap[sIdx] = ensureBandK(bs, precond.sensors[sIdx])
		}
		for (k in 0 until nActive) {
			val sIdx = imuToSensor(activeImus[k])
			val bs = bodyBand.sensors[sIdx]!!
			bsMap[sIdx] = bs
			kMap[sIdx] = ensureBandK(bs, precond.sensors[sIdx])
		}

		// Pairwise VarPro fits for all pairs among optical + movable IMUs (12 x 12 table)
		val pairFit = Array(NUM_SENSORS) { arrayOfNulls<JointPairFit>(NUM_SENSORS) }
		val allNodes = IntArray(nOpt + nMovable)
		for (k in 0 until nOpt) allNodes[k] = optPresent[k]
		for (k in 0 until nMovable) allNodes[nOpt + k] = imuToSensor(movableSlots[k])
		val nNodes = nOpt + nMovable

		for (i in 0 until nNodes) {
			val na = allNodes[i]
			for (j in i + 1 until nNodes) {
				val nb = allNodes[j]
				if (na < NUM_OPT && nb < NUM_OPT) continue
				val fit = scoreJointPair(bsMap[nb]!!, kMap[nb]!!, bsMap[na]!!, kMap[na]!!, winMask, n)
				if (fit != null) {
					pairFit[na][nb] = fit
					pairFit[nb][na] = JointPairFit(
						errNorm = fit.errNorm,
						psiRToC = -fit.psiRToC,
						uC = fit.uR,
						uR = fit.uC,
					)
				}
			}
		}

		// Active tree edges (bridging CHEST-HIP when WAIST absent)
		val edges = buildAutoIdTreeEdges(isActive, isPinned, optPresent, nOpt)

		// Initial Hungarian matrix + exact O(m^3) Kuhn-Munkres solve
		val hungAssign = solveAutoIdHungarian(movableSlots, nMovable, edges, pairFit)

		// Beam search over canonical slot placement order
		val candPair = searchAutoIdBeam(movableSlots, nMovable, isActive, isPinned, edges, pairFit, hungAssign)
		val candList = candPair.first
		val candCost = candPair.second
		val bestTreeAssign = candList[0].copyOf()

		val scored = scoreAutoIdWithLr(
			precond = precond,
			bodyBand = bodyBand,
			isActive = isActive,
			isPinned = isPinned,
			optPresent = optPresent,
			nOpt = nOpt,
			nMovable = nMovable,
			bestTreeAssign = bestTreeAssign,
			candList = candList,
			candCost = candCost,
			pairFit = pairFit,
			bsMap = bsMap,
			kMap = kMap,
			anchorI0 = anchorI0,
			winMask = winMask,
			activeMask = activeMask,
			movableMask = movableMask,
			optMask = optMask,
			n = n,
		)
		val isolated = if (scored.identified && !confirm) {
			isolatedAcceleration(allNodes, nNodes, movableMask, pairFit, bsMap, kMap, n)
		} else {
			null
		}
		return AutoIdInternalResult(scored, isolated)
	}

	private class AutoIdTreeEdges(
		val imuA: IntArray,
		val imuB: IntArray,
		val nImu: Int,
		val optO: IntArray,
		val optIm: IntArray,
		val nOpt: Int,
	)

	private fun buildAutoIdTreeEdges(
		isActive: BooleanArray,
		isPinned: BooleanArray,
		optPresent: IntArray,
		nOptPres: Int,
	): AutoIdTreeEdges {
		val imuA = IntArray(12)
		val imuB = IntArray(12)
		var nImu = 0
		val optFlag = BooleanArray(NUM_OPT)
		for (k in 0 until nOptPres) optFlag[optPresent[k]] = true
		val optO = IntArray(3)
		val optIm = IntArray(3)
		var nOpt = 0

		val usable = BooleanArray(NUM_IMU) { u -> isActive[u] && !isPinned[u] }

		// Spine chain bridged across any absent or accel-quarantined intermediate slot
		val spine = intArrayOf(IMU_CHEST, IMU_WAIST, IMU_HIP)
		var prevSpine = -1
		var firstSpine = -1
		for (u in spine) {
			if (!usable[u]) continue
			if (firstSpine < 0) firstSpine = u
			if (prevSpine >= 0) {
				imuA[nImu] = prevSpine
				imuB[nImu] = u
				nImu++
			}
			prevSpine = u
		}

		// Legs bridged to lowest usable spine slot (HIP -> WAIST -> CHEST) and thigh -> shin
		if (prevSpine >= 0) {
			if (usable[IMU_L_TH]) {
				imuA[nImu] = prevSpine
				imuB[nImu] = IMU_L_TH
				nImu++
			} else if (usable[IMU_L_SH]) {
				imuA[nImu] = prevSpine
				imuB[nImu] = IMU_L_SH
				nImu++
			}
			if (usable[IMU_R_TH]) {
				imuA[nImu] = prevSpine
				imuB[nImu] = IMU_R_TH
				nImu++
			} else if (usable[IMU_R_SH]) {
				imuA[nImu] = prevSpine
				imuB[nImu] = IMU_R_SH
				nImu++
			}
		}
		if (usable[IMU_L_TH] && usable[IMU_L_SH]) {
			imuA[nImu] = IMU_L_TH
			imuB[nImu] = IMU_L_SH
			nImu++
		}
		if (usable[IMU_R_TH] && usable[IMU_R_SH]) {
			imuA[nImu] = IMU_R_TH
			imuB[nImu] = IMU_R_SH
			nImu++
		}

		// Upper arms bridged to highest usable spine slot (CHEST -> WAIST -> HIP)
		if (firstSpine >= 0) {
			if (usable[IMU_L_UA]) {
				imuA[nImu] = firstSpine
				imuB[nImu] = IMU_L_UA
				nImu++
			}
			if (usable[IMU_R_UA]) {
				imuA[nImu] = firstSpine
				imuB[nImu] = IMU_R_UA
				nImu++
			}
		}

		// Optical anchors: HEAD -> highest usable spine slot, controllers -> arms
		if (optFlag[S_HEAD] && firstSpine >= 0) {
			optO[nOpt] = S_HEAD
			optIm[nOpt] = firstSpine
			nOpt++
		}
		if (optFlag[S_L_CTRL] && usable[IMU_L_UA]) {
			optO[nOpt] = S_L_CTRL
			optIm[nOpt] = IMU_L_UA
			nOpt++
		}
		if (optFlag[S_R_CTRL] && usable[IMU_R_UA]) {
			optO[nOpt] = S_R_CTRL
			optIm[nOpt] = IMU_R_UA
			nOpt++
		}
		return AutoIdTreeEdges(imuA, imuB, nImu, optO, optIm, nOpt)
	}

	private fun autoIdEdgeErr(pairFit: Array<Array<JointPairFit?>>, sa: Int, sb: Int): Double {
		val pf = pairFit[sa][sb]
		return if (pf == null) 1.25 else min(1.5, pf.errNorm)
	}

	private fun autoIdTreeCost(
		edges: AutoIdTreeEdges,
		pairFit: Array<Array<JointPairFit?>>,
		assign: IntArray,
	): Double {
		var c = 0.0
		for (k in 0 until edges.nOpt) {
			c += autoIdEdgeErr(pairFit, edges.optO[k], imuToSensor(assign[edges.optIm[k]]))
		}
		for (k in 0 until edges.nImu) {
			c += autoIdEdgeErr(pairFit, imuToSensor(assign[edges.imuA[k]]), imuToSensor(assign[edges.imuB[k]]))
		}
		return c
	}

	private fun solveAutoIdHungarian(
		movableSlots: IntArray,
		nMovable: Int,
		edges: AutoIdTreeEdges,
		pairFit: Array<Array<JointPairFit?>>,
	): IntArray {
		val hungCost = DoubleArray(nMovable * nMovable)
		val tmpErrs = DoubleArray(nMovable)
		for (i in 0 until nMovable) {
			val slot = movableSlots[i]
			var deg = 0
			for (k in 0 until edges.nImu) {
				if (edges.imuA[k] == slot || edges.imuB[k] == slot) deg++
			}
			for (j in 0 until nMovable) {
				val tid = movableSlots[j]
				var c = 0.0
				for (k in 0 until edges.nOpt) {
					if (edges.optIm[k] == slot) {
						c += autoIdEdgeErr(pairFit, edges.optO[k], imuToSensor(tid))
					}
				}
				if (deg > 0) {
					var ec = 0
					for (l in 0 until nMovable) {
						if (l != j) tmpErrs[ec++] = autoIdEdgeErr(pairFit, imuToSensor(tid), imuToSensor(movableSlots[l]))
					}
					IkMath.sortInPlace(tmpErrs, ec)
					val take = min(deg, ec)
					var s = 0.0
					for (t in 0 until take) s += tmpErrs[t]
					c += 0.35 * s
				}
				hungCost[i * nMovable + j] = c
			}
		}
		val hungCols = solveHungarianMinCost(nMovable, hungCost)
		val hungAssign = IntArray(NUM_IMU) { it }
		for (i in 0 until nMovable) {
			hungAssign[movableSlots[i]] = movableSlots[hungCols[i]]
		}
		return hungAssign
	}

	private fun searchAutoIdBeam(
		movableSlots: IntArray,
		nMovable: Int,
		isActive: BooleanArray,
		isPinned: BooleanArray,
		edges: AutoIdTreeEdges,
		pairFit: Array<Array<JointPairFit?>>,
		hungAssign: IntArray,
	): Pair<ArrayList<IntArray>, ArrayList<Double>> {
		val slotOrder = IntArray(nMovable)
		var soLen = 0
		for (s in AUTOID_SLOT_ORDER) {
			if (isActive[s] && !isPinned[s]) slotOrder[soLen++] = s
		}

		val beamWidth = if (nMovable >= 7) 64 else 120
		var beamCost = doubleArrayOf(0.0)
		var beamAssign = arrayOf(IntArray(NUM_IMU) { it })
		var beamUsed = intArrayOf(0)
		var beamLen = 1

		val placed = BooleanArray(NUM_IMU)
		for (step in 0 until soLen) {
			val slot = slotOrder[step]
			val cap = beamLen * nMovable
			val nextCost = DoubleArray(cap)
			val nextAssign = arrayOfNulls<IntArray>(cap)
			val nextUsed = IntArray(cap)
			var nextLen = 0

			for (b in 0 until beamLen) {
				val curC = beamCost[b]
				val curA = beamAssign[b]
				val curU = beamUsed[b]
				for (j in 0 until nMovable) {
					val tid = movableSlots[j]
					val bit = 1 shl tid
					if ((curU and bit) != 0) continue
					var inc = 0.0
					for (k in 0 until edges.nOpt) {
						if (edges.optIm[k] == slot) {
							inc += autoIdEdgeErr(pairFit, edges.optO[k], imuToSensor(tid))
						}
					}
					for (k in 0 until edges.nImu) {
						val a = edges.imuA[k]
						val bSlot = edges.imuB[k]
						if (a == slot && placed[bSlot]) {
							inc += autoIdEdgeErr(pairFit, imuToSensor(curA[bSlot]), imuToSensor(tid))
						} else if (bSlot == slot && placed[a]) {
							inc += autoIdEdgeErr(pairFit, imuToSensor(curA[a]), imuToSensor(tid))
						}
					}
					val na = curA.copyOf()
					na[slot] = tid
					nextCost[nextLen] = curC + inc
					nextAssign[nextLen] = na
					nextUsed[nextLen] = curU or bit
					nextLen++
				}
			}
			placed[slot] = true

			val orderIdx = IntArray(nextLen) { it }
			sortIndicesByDouble(orderIdx, nextCost, nextLen)
			val keep = min(beamWidth, nextLen)
			beamCost = DoubleArray(keep)
			beamAssign = Array(keep) { IntArray(0) }
			beamUsed = IntArray(keep)
			for (k in 0 until keep) {
				val idx = orderIdx[k]
				beamCost[k] = nextCost[idx]
				beamAssign[k] = nextAssign[idx]!!
				beamUsed[k] = nextUsed[idx]
			}
			beamLen = keep
		}

		val candList = ArrayList<IntArray>(beamLen + 8)
		val candCost = ArrayList<Double>(beamLen + 8)
		for (k in 0 until beamLen) addUniqueCandidate(candList, candCost, beamAssign[k], beamCost[k])
		addUniqueCandidate(candList, candCost, hungAssign, autoIdTreeCost(edges, pairFit, hungAssign))
		sortCandidatesByCost(candList, candCost)

		val bestTreeAssign = candList[0].copyOf()
		val swapDefs = arrayOf(
			intArrayOf(IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH),
			intArrayOf(IMU_L_TH, IMU_R_TH),
			intArrayOf(IMU_L_SH, IMU_R_SH),
			intArrayOf(IMU_L_TH, IMU_R_SH),
			intArrayOf(IMU_R_TH, IMU_L_SH),
			intArrayOf(IMU_L_TH, IMU_R_SH, IMU_R_TH, IMU_L_SH),
		)
		for (swDef in swapDefs) {
			var allMov = true
			for (s in swDef) {
				if (!isActive[s] || isPinned[s]) {
					allMov = false
					break
				}
			}
			if (!allMov) continue
			val sw = bestTreeAssign.copyOf()
			for (p in swDef.indices step 2) {
				val a = swDef[p]
				val b = swDef[p + 1]
				val tmp = sw[a]
				sw[a] = sw[b]
				sw[b] = tmp
			}
			addUniqueCandidate(candList, candCost, sw, autoIdTreeCost(edges, pairFit, sw))
		}
		return Pair(candList, candCost)
	}

	private fun addUniqueCandidate(
		candList: ArrayList<IntArray>,
		candCost: ArrayList<Double>,
		assign: IntArray,
		cost: Double,
	) {
		for (existing in candList) {
			if (existing.contentEquals(assign)) return
		}
		candList.add(assign)
		candCost.add(cost)
	}

	private fun sortCandidatesByCost(
		candList: ArrayList<IntArray>,
		candCost: ArrayList<Double>,
	) {
		for (i in 1 until candList.size) {
			val c = candCost[i]
			val a = candList[i]
			var j = i - 1
			while (j >= 0 && candCost[j] > c) {
				candCost[j + 1] = candCost[j]
				candList[j + 1] = candList[j]
				j--
			}
			candCost[j + 1] = c
			candList[j + 1] = a
		}
	}

	private fun scoreAutoIdWithLr(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		isActive: BooleanArray,
		isPinned: BooleanArray,
		optPresent: IntArray,
		nOpt: Int,
		nMovable: Int,
		bestTreeAssign: IntArray,
		candList: ArrayList<IntArray>,
		candCost: ArrayList<Double>,
		pairFit: Array<Array<JointPairFit?>>,
		bsMap: Array<CalibV34BandSensor?>,
		kMap: Array<Array<FloatArray>?>,
		anchorI0: Int,
		winMask: BooleanArray?,
		activeMask: Int,
		movableMask: Int,
		optMask: Int,
		n: Int,
	): AutoIdOutcome {
		var hasHead = false
		for (k in 0 until nOpt) {
			if (optPresent[k] == S_HEAD) hasHead = true
		}
		var lrTh = LrWidthResult(false, 0.0, 0.0)
		// Only direct hip joints measure hip width. Knee edges pair the ankles.
		val refSlot = if (isActive[IMU_HIP] && !isPinned[IMU_HIP]) IMU_HIP else -1
		if (refSlot >= 0 && hasHead) {
			val refTid = bestTreeAssign[refSlot]
			val psiHToRef = estimateHeadToRefPsi(refSlot, bestTreeAssign, isActive, isPinned, pairFit)
			val eRightLoc = computeRefRightLocal(precond, bodyBand, imuToSensor(refTid), psiHToRef, anchorI0, winMask, n)
			if (eRightLoc != null && isActive[IMU_L_TH] && isActive[IMU_R_TH] && !isPinned[IMU_L_TH] && !isPinned[IMU_R_TH]) {
				lrTh = estimateLrWidthIrls(
					imuToSensor(refTid),
					imuToSensor(bestTreeAssign[IMU_L_TH]),
					imuToSensor(bestTreeAssign[IMU_R_TH]),
					pairFit,
					bsMap,
					kMap,
					eRightLoc,
					winMask,
					n,
				)
			}
		}

		val lrObservable = lrTh.observable
		val lrSnr = lrTh.snr

		val nCand = candList.size
		val totCosts = DoubleArray(nCand)
		for (k in 0 until nCand) {
			val a = candList[k]
			var pen = 0.0
			if (lrObservable && isActive[IMU_L_TH] && isActive[IMU_R_TH]) {
				val okTh = if (lrTh.widthM > 0.0) {
					a[IMU_L_TH] == bestTreeAssign[IMU_L_TH] && a[IMU_R_TH] == bestTreeAssign[IMU_R_TH]
				} else {
					a[IMU_L_TH] == bestTreeAssign[IMU_R_TH] && a[IMU_R_TH] == bestTreeAssign[IMU_L_TH]
				}
				if (!okTh) {
					pen += 0.35
				}
			}
			totCosts[k] = candCost[k] + pen
		}

		val order = IntArray(nCand) { it }
		sortIndicesByDouble(order, totCosts, nCand)
		val bestAssign = candList[order[0]]
		val bestTotal = totCosts[order[0]]
		val secondTotal = if (nCand > 1) totCosts[order[1]] else bestTotal
		val margin = secondTotal - bestTotal
		val armSidesKnown = computeArmSidesKnown(isActive, optPresent, nOpt, bestAssign, pairFit)
		val identified = if (nMovable == 2) {
			nCand > 1 && margin > 0.0
		} else {
			margin >= 0.01
		}
		var swapped = false
		if (identified) {
			for (s in 0 until NUM_IMU) {
				if (bestAssign[s] != s) {
					swapped = true
					break
				}
			}
		}

		return AutoIdOutcome(
			permToCanonical = bestAssign,
			identified = identified,
			swapped = swapped,
			lrConfident = lrObservable,
			lrSnr = lrSnr,
			margin = margin,
			armSidesKnown = armSidesKnown,
			activeMask = activeMask,
			movableMask = movableMask,
			optMask = optMask,
		)
	}

	private fun computeArmSidesKnown(
		isActive: BooleanArray,
		optPresent: IntArray,
		nOpt: Int,
		bestAssign: IntArray,
		pairFit: Array<Array<JointPairFit?>>,
	): Boolean {
		val hasLUa = isActive[IMU_L_UA]
		val hasRUa = isActive[IMU_R_UA]
		if (!hasLUa && !hasRUa) return true
		var hasLCtrl = false
		var hasRCtrl = false
		for (k in 0 until nOpt) {
			if (optPresent[k] == S_L_CTRL) hasLCtrl = true
			if (optPresent[k] == S_R_CTRL) hasRCtrl = true
		}
		if (!hasLCtrl && !hasRCtrl) return false
		val lUaSens = imuToSensor(bestAssign[IMU_L_UA])
		val rUaSens = imuToSensor(bestAssign[IMU_R_UA])
		if (hasLUa && hasRUa) {
			var ctrlDiff = 0.0
			if (hasLCtrl && (pairFit[S_L_CTRL][lUaSens] != null || pairFit[S_L_CTRL][rUaSens] != null)) {
				ctrlDiff += autoIdEdgeErr(pairFit, S_L_CTRL, rUaSens) - autoIdEdgeErr(pairFit, S_L_CTRL, lUaSens)
			}
			if (hasRCtrl && (pairFit[S_R_CTRL][lUaSens] != null || pairFit[S_R_CTRL][rUaSens] != null)) {
				ctrlDiff += autoIdEdgeErr(pairFit, S_R_CTRL, lUaSens) - autoIdEdgeErr(pairFit, S_R_CTRL, rUaSens)
			}
			return abs(ctrlDiff) >= 0.05
		}
		return if (hasLUa) {
			hasLCtrl && pairFit[S_L_CTRL][lUaSens] != null
		} else {
			hasRCtrl && pairFit[S_R_CTRL][rUaSens] != null
		}
	}

	private fun scoreJointPair(
		bsC: CalibV34BandSensor,
		kC: Array<FloatArray>,
		bsR: CalibV34BandSensor,
		kR: Array<FloatArray>,
		winMask: BooleanArray?,
		n: Int,
	): JointPairFit? {
		// Find indices where both deriv_obs are true
		var okCnt = 0
		for (i in 0 until n) {
			if (hasFlag(bsC.flags, i, FLAG_DERIV_OBS) &&
				hasFlag(bsR.flags, i, FLAG_DERIV_OBS) &&
				(winMask == null || winMask[i])
			) {
				okCnt++
			}
		}
		if (okCnt < AUTOID_MIN_EXC) return null

		val okIdx = IntArray(okCnt)
		val excArr = DoubleArray(okCnt)
		var p = 0
		var highCnt = 0
		for (i in 0 until n) {
			if (!hasFlag(bsC.flags, i, FLAG_DERIV_OBS) ||
				!hasFlag(bsR.flags, i, FLAG_DERIV_OBS) ||
				(winMask != null && !winMask[i])
			) {
				continue
			}
			val nc = sqrt(sq(bsC.ax[i].toDouble()) + sq(bsC.ay[i].toDouble()) + sq(bsC.az[i].toDouble()))
			val nr = sqrt(sq(bsR.ax[i].toDouble()) + sq(bsR.ay[i].toDouble()) + sq(bsR.az[i].toDouble()))
			val e = max(nc, nr)
			okIdx[p] = i
			excArr[p] = e
			if (e > AUTOID_EXC_MPS2) highCnt++
			p++
		}

		val sel: IntArray
		if (highCnt < AUTOID_MIN_EXC) {
			val take = min(AUTOID_FALLBACK_TOP, okCnt)
			val ord = IntArray(okCnt) { it }
			sortIndicesByDouble(ord, excArr, okCnt)
			sel = IntArray(take) { okIdx[ord[okCnt - take + it]] }
		} else if (highCnt > AUTOID_MAX_EXC) {
			val highIdx = IntArray(highCnt)
			var q = 0
			for (k in 0 until okCnt) {
				if (excArr[k] > AUTOID_EXC_MPS2) highIdx[q++] = okIdx[k]
			}
			sel = IntArray(AUTOID_MAX_EXC) { k ->
				highIdx[((k.toLong() * (highCnt - 1)) / (AUTOID_MAX_EXC - 1)).toInt()]
			}
		} else {
			sel = IntArray(highCnt)
			var q = 0
			for (k in 0 until okCnt) {
				if (excArr[k] > AUTOID_EXC_MPS2) sel[q++] = okIdx[k]
			}
		}

		val m = sel.size
		val mom = buildAutoIdMoments(bsC, kC, bsR, kR, sel)
		val ssTot = 0.5 * (mom.sumAc2 + mom.sumAr2)
		if (ssTot < 1e-6) return null

		val rDiag = AUTOID_RIDGE * m.toDouble()
		val h6 = DoubleArray(36)
		val l6 = DoubleArray(36)
		val g6 = DoubleArray(6)
		val u6 = DoubleArray(6)

		var bestCoarseE = Double.POSITIVE_INFINITY
		var bestCoarseYaw = 0.0
		for (k in 0 until AUTOID_N_YAW) {
			val yaw = -PI + k.toDouble() * (2.0 * PI / AUTOID_N_YAW)
			val eVal = evalAutoIdYaw(mom, yaw, rDiag, h6, l6, g6, u6)
			if (eVal < bestCoarseE) {
				bestCoarseE = eVal
				bestCoarseYaw = yaw
			}
		}

		var bestFineE = Double.POSITIVE_INFINITY
		var bestFineYaw = bestCoarseYaw
		val bestUC = DoubleArray(3)
		val bestUR = DoubleArray(3)
		for (k in 0 until 19) {
			val deg = -18.0 + k.toDouble() * 2.0
			val yaw = bestCoarseYaw + deg * DEG_TO_RAD
			val eVal = evalAutoIdYaw(mom, yaw, rDiag, h6, l6, g6, u6)
			if (eVal < bestFineE) {
				bestFineE = eVal
				bestFineYaw = yaw
				bestUC[0] = u6[0]
				bestUC[1] = u6[1]
				bestUC[2] = u6[2]
				bestUR[0] = u6[3]
				bestUR[1] = u6[4]
				bestUR[2] = u6[5]
			}
		}

		val psi = IkMath.wrapRad(bestFineYaw)
		val nc = sqrt(bestUC[0] * bestUC[0] + bestUC[1] * bestUC[1] + bestUC[2] * bestUC[2])
		val nr = sqrt(bestUR[0] * bestUR[0] + bestUR[1] * bestUR[1] + bestUR[2] * bestUR[2])
		val eBest = if (nc > AUTOID_U_CAP_M || nr > AUTOID_U_CAP_M) {
			val sc = min(1.0, AUTOID_U_CAP_M / max(nc, EPS))
			val sr = min(1.0, AUTOID_U_CAP_M / max(nr, EPS))
			for (c in 0 until 3) {
				bestUC[c] *= sc
				bestUR[c] *= sr
			}
			val cp = cos(psi)
			val sp = sin(psi)
			var sumE = 0.0
			for (idx in sel) {
				val pc0 = bsC.ax[idx] + kC[0][idx] * bestUC[0] + kC[1][idx] * bestUC[1] + kC[2][idx] * bestUC[2]
				val pc1 = bsC.ay[idx] + kC[3][idx] * bestUC[0] + kC[4][idx] * bestUC[1] + kC[5][idx] * bestUC[2]
				val pc2 = bsC.az[idx] + kC[6][idx] * bestUC[0] + kC[7][idx] * bestUC[1] + kC[8][idx] * bestUC[2]
				val pr0 = bsR.ax[idx] + kR[0][idx] * bestUR[0] + kR[1][idx] * bestUR[1] + kR[2][idx] * bestUR[2]
				val pr1 = bsR.ay[idx] + kR[3][idx] * bestUR[0] + kR[4][idx] * bestUR[1] + kR[5][idx] * bestUR[2]
				val pr2 = bsR.az[idx] + kR[6][idx] * bestUR[0] + kR[7][idx] * bestUR[1] + kR[8][idx] * bestUR[2]
				val d0 = pc0 - (cp * pr0 + sp * pr2)
				val d1 = pc1 - pr1
				val d2 = pc2 - (-sp * pr0 + cp * pr2)
				sumE += d0 * d0 + d1 * d1 + d2 * d2
			}
			sumE
		} else {
			bestFineE
		}

		return JointPairFit(
			errNorm = eBest / max(2.0 * ssTot, EPS),
			psiRToC = psi,
			uC = bestUC,
			uR = bestUR,
		)
	}

	private class AutoIdMoments(
		val ktkC: DoubleArray, // 9
		val ktkR: DoubleArray, // 9
		val vcC: DoubleArray, // 3
		val vrR: DoubleArray, // 3
		val m0BB: DoubleArray, // 9
		val mcBB: DoubleArray, // 9
		val msBB: DoubleArray, // 9
		val m0BA: DoubleArray, // 3
		val mcBA: DoubleArray, // 3
		val msBA: DoubleArray, // 3
		val m0AB: DoubleArray, // 3
		val mcAB: DoubleArray, // 3
		val msAB: DoubleArray, // 3
		val sumAc2: Double,
		val sumAr2: Double,
		val c0AA: Double,
		val ccAA: Double,
		val csAA: Double,
	)

	private fun buildAutoIdMoments(
		bsC: CalibV34BandSensor,
		kC: Array<FloatArray>,
		bsR: CalibV34BandSensor,
		kR: Array<FloatArray>,
		sel: IntArray,
	): AutoIdMoments {
		val ktkC = DoubleArray(9)
		val ktkR = DoubleArray(9)
		val vcC = DoubleArray(3)
		val vrR = DoubleArray(3)
		val m0BB = DoubleArray(9)
		val mcBB = DoubleArray(9)
		val msBB = DoubleArray(9)
		val m0BA = DoubleArray(3)
		val mcBA = DoubleArray(3)
		val msBA = DoubleArray(3)
		val m0AB = DoubleArray(3)
		val mcAB = DoubleArray(3)
		val msAB = DoubleArray(3)
		var sumAc2 = 0.0
		var sumAr2 = 0.0
		var c0AA = 0.0
		var ccAA = 0.0
		var csAA = 0.0

		for (idx in sel) {
			val ac0 = bsC.ax[idx].toDouble()
			val ac1 = bsC.ay[idx].toDouble()
			val ac2 = bsC.az[idx].toDouble()
			val ar0 = bsR.ax[idx].toDouble()
			val ar1 = bsR.ay[idx].toDouble()
			val ar2 = bsR.az[idx].toDouble()

			sumAc2 += ac0 * ac0 + ac1 * ac1 + ac2 * ac2
			sumAr2 += ar0 * ar0 + ar1 * ar1 + ar2 * ar2
			c0AA += ac1 * ar1
			ccAA += ac0 * ar0 + ac2 * ar2
			csAA += ac0 * ar2 - ac2 * ar0

			val c00 = kC[0][idx].toDouble()
			val c01 = kC[1][idx].toDouble()
			val c02 = kC[2][idx].toDouble()
			val c10 = kC[3][idx].toDouble()
			val c11 = kC[4][idx].toDouble()
			val c12 = kC[5][idx].toDouble()
			val c20 = kC[6][idx].toDouble()
			val c21 = kC[7][idx].toDouble()
			val c22 = kC[8][idx].toDouble()

			val r00 = kR[0][idx].toDouble()
			val r01 = kR[1][idx].toDouble()
			val r02 = kR[2][idx].toDouble()
			val r10 = kR[3][idx].toDouble()
			val r11 = kR[4][idx].toDouble()
			val r12 = kR[5][idx].toDouble()
			val r20 = kR[6][idx].toDouble()
			val r21 = kR[7][idx].toDouble()
			val r22 = kR[8][idx].toDouble()

			// K_c^T a_c, K_r^T a_r
			vcC[0] += c00 * ac0 + c10 * ac1 + c20 * ac2
			vcC[1] += c01 * ac0 + c11 * ac1 + c21 * ac2
			vcC[2] += c02 * ac0 + c12 * ac1 + c22 * ac2
			vrR[0] += r00 * ar0 + r10 * ar1 + r20 * ar2
			vrR[1] += r01 * ar0 + r11 * ar1 + r21 * ar2
			vrR[2] += r02 * ar0 + r12 * ar1 + r22 * ar2

			// K_c^T M a_r
			m0BA[0] += c10 * ar1
			m0BA[1] += c11 * ar1
			m0BA[2] += c12 * ar1
			mcBA[0] += c00 * ar0 + c20 * ar2
			mcBA[1] += c01 * ar0 + c21 * ar2
			mcBA[2] += c02 * ar0 + c22 * ar2
			msBA[0] += c00 * ar2 - c20 * ar0
			msBA[1] += c01 * ar2 - c21 * ar0
			msBA[2] += c02 * ar2 - c22 * ar0

			// K_r^T M^T a_c (note Q_xz^T = -Q_xz, so ac^T Q_xz K_r = ac0 * r2b - ac2 * r0b)
			m0AB[0] += ac1 * r10
			m0AB[1] += ac1 * r11
			m0AB[2] += ac1 * r12
			mcAB[0] += ac0 * r00 + ac2 * r20
			mcAB[1] += ac0 * r01 + ac2 * r21
			mcAB[2] += ac0 * r02 + ac2 * r22
			msAB[0] += ac0 * r20 - ac2 * r00
			msAB[1] += ac0 * r21 - ac2 * r01
			msAB[2] += ac0 * r22 - ac2 * r02

			// 3x3 Gram blocks
			for (b in 0 until 3) {
				val cb0 = when (b) {
					0 -> c00
					1 -> c01
					else -> c02
				}
				val cb1 = when (b) {
					0 -> c10
					1 -> c11
					else -> c12
				}
				val cb2 = when (b) {
					0 -> c20
					1 -> c21
					else -> c22
				}
				val rb0 = when (b) {
					0 -> r00
					1 -> r01
					else -> r02
				}
				val rb1 = when (b) {
					0 -> r10
					1 -> r11
					else -> r12
				}
				val rb2 = when (b) {
					0 -> r20
					1 -> r21
					else -> r22
				}
				val row = b * 3
				for (d in 0 until 3) {
					val cd0 = when (d) {
						0 -> c00
						1 -> c01
						else -> c02
					}
					val cd1 = when (d) {
						0 -> c10
						1 -> c11
						else -> c12
					}
					val cd2 = when (d) {
						0 -> c20
						1 -> c21
						else -> c22
					}
					val rd0 = when (d) {
						0 -> r00
						1 -> r01
						else -> r02
					}
					val rd1 = when (d) {
						0 -> r10
						1 -> r11
						else -> r12
					}
					val rd2 = when (d) {
						0 -> r20
						1 -> r21
						else -> r22
					}
					ktkC[row + d] += cb0 * cd0 + cb1 * cd1 + cb2 * cd2
					ktkR[row + d] += rb0 * rd0 + rb1 * rd1 + rb2 * rd2
					m0BB[row + d] += cb1 * rd1
					mcBB[row + d] += cb0 * rd0 + cb2 * rd2
					msBB[row + d] += cb0 * rd2 - cb2 * rd0
				}
			}
		}

		return AutoIdMoments(
			ktkC, ktkR, vcC, vrR,
			m0BB, mcBB, msBB,
			m0BA, mcBA, msBA,
			m0AB, mcAB, msAB,
			sumAc2, sumAr2, c0AA, ccAA, csAA,
		)
	}

	private fun evalAutoIdYaw(
		mom: AutoIdMoments,
		yaw: Double,
		rDiag: Double,
		h6: DoubleArray,
		l6: DoubleArray,
		g6: DoubleArray,
		u6: DoubleArray,
	): Double {
		val cp = cos(yaw)
		val sp = sin(yaw)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				val idx3 = r * 3 + c
				h6[r * 6 + c] = mom.ktkC[idx3] + if (r == c) rDiag else 0.0
				h6[(r + 3) * 6 + (c + 3)] = mom.ktkR[idx3] + if (r == c) rDiag else 0.0
				val cross = -(mom.m0BB[idx3] + cp * mom.mcBB[idx3] + sp * mom.msBB[idx3])
				h6[r * 6 + (c + 3)] = cross
				h6[(c + 3) * 6 + r] = cross
			}
			g6[r] = (mom.m0BA[r] + cp * mom.mcBA[r] + sp * mom.msBA[r]) - mom.vcC[r]
			g6[r + 3] = (mom.m0AB[r] + cp * mom.mcAB[r] + sp * mom.msAB[r]) - mom.vrR[r]
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, h6, g6, u6, l6, 1e-12, false)) {
			return Double.POSITIVE_INFINITY
		}
		val dotAA = mom.c0AA + cp * mom.ccAA + sp * mom.csAA
		val b2 = mom.sumAr2 + mom.sumAc2 - 2.0 * dotAA
		var ug = 0.0
		var u2 = 0.0
		for (k in 0 until 6) {
			ug += u6[k] * g6[k]
			u2 += u6[k] * u6[k]
		}
		return max(0.0, b2 - ug - u2 * rDiag)
	}

	private fun estimateHeadToRefPsi(
		refSlot: Int,
		assign: IntArray,
		isActive: BooleanArray,
		isPinned: BooleanArray,
		pairFit: Array<Array<JointPairFit?>>,
	): Double? {
		// A missing path cannot establish which way is right in the HIP frame.
		val usableCh = isActive[IMU_CHEST] && !isPinned[IMU_CHEST]
		if (!usableCh) return null
		val tCh = imuToSensor(assign[IMU_CHEST])
		val pfHc = pairFit[S_HEAD][tCh] ?: return null
		val psiHC = pfHc.psiRToC
		if (refSlot == IMU_CHEST) return psiHC
		if (refSlot == IMU_HIP) {
			if (isActive[IMU_WAIST] && !isPinned[IMU_WAIST]) {
				val tWa = imuToSensor(assign[IMU_WAIST])
				val tHp = imuToSensor(assign[IMU_HIP])
				val pfCw = pairFit[tCh][tWa]
				val pfWh = pairFit[tWa][tHp]
				if (pfCw != null && pfWh != null) return psiHC + pfCw.psiRToC + pfWh.psiRToC
			}
			val pfCh = pairFit[tCh][imuToSensor(assign[IMU_HIP])]
			if (pfCh != null) return psiHC + pfCh.psiRToC
		}
		return null
	}

	private fun computeRefRightLocal(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		refSensorIdx: Int,
		psiHeadToRef: Double?,
		anchorI0: Int,
		winMask: BooleanArray?,
		n: Int,
	): DoubleArray? {
		if (psiHeadToRef == null) return null
		val headBs = bodyBand.sensors[S_HEAD] ?: return null
		val refBs = bodyBand.sensors[refSensorIdx] ?: return null
		val headPs = precond.sensors[S_HEAD] ?: return null
		val refPs = precond.sensors[refSensorIdx] ?: return null

		val hw = max(5, winN(0.35, GRID_HZ))
		val lo = max(0, anchorI0 - hw)
		val hi = min(n, anchorI0 + hw + 1)

		var winCnt = 0
		var allCnt = 0
		for (i in 0 until n) {
			if (hasFlag(headBs.flags, i, FLAG_OBSERVED) &&
				hasFlag(refBs.flags, i, FLAG_OBSERVED) &&
				(winMask == null || winMask[i])
			) {
				allCnt++
				if (i in lo until hi) winCnt++
			}
		}
		if (allCnt == 0) return null
		val useWin = winCnt >= 10
		val iStart = if (useWin) lo else 0
		val iEnd = if (useWin) hi else n
		val cap = if (useWin) winCnt else allCnt

		val hQx = headBs.qx ?: headPs.qx
		val hQy = headBs.qy ?: headPs.qy
		val hQz = headBs.qz ?: headPs.qz
		val hQw = headBs.qw ?: headPs.qw
		val rQx = refBs.qx ?: refPs.qx
		val rQy = refBs.qy ?: refPs.qy
		val rQz = refBs.qz ?: refPs.qz
		val rQw = refBs.qw ?: refPs.qw

		val cp = cos(psiHeadToRef)
		val sp = sin(psiHeadToRef)
		val lx = DoubleArray(cap)
		val ly = DoubleArray(cap)
		val lz = DoubleArray(cap)
		var fCnt = 0
		val rH = DoubleArray(9)
		val rR = DoubleArray(9)
		for (i in iStart until iEnd) {
			if (!hasFlag(headBs.flags, i, FLAG_OBSERVED) ||
				!hasFlag(refBs.flags, i, FLAG_OBSERVED) ||
				(winMask != null && !winMask[i])
			) {
				continue
			}
			IkMath.quatToMat3(hQx[i].toDouble(), hQy[i].toDouble(), hQz[i].toDouble(), hQw[i].toDouble(), rH, 0)
			val fx = -rH[2]
			val fz = -rH[8]
			val fn = hypot(fx, fz)
			if (fn <= 1e-4) continue
			// Room-right vector at frame i: fwd_i x (0, 1, 0) = (-fz, 0, fx) / fn
			val erx = -fz / fn
			val erz = fx / fn
			val ewX = cp * erx + sp * erz
			val ewZ = -sp * erx + cp * erz
			IkMath.quatToMat3(rQx[i].toDouble(), rQy[i].toDouble(), rQz[i].toDouble(), rQw[i].toDouble(), rR, 0)
			lx[fCnt] = rR[0] * ewX + rR[6] * ewZ
			ly[fCnt] = rR[1] * ewX + rR[7] * ewZ
			lz[fCnt] = rR[2] * ewX + rR[8] * ewZ
			fCnt++
		}
		if (fCnt == 0) return null
		val vx = IkMath.medianInPlace(lx, fCnt)
		val vy = IkMath.medianInPlace(ly, fCnt)
		val vz = IkMath.medianInPlace(lz, fCnt)
		val vn = sqrt(vx * vx + vy * vy + vz * vz)
		return if (vn < 1e-6) null else doubleArrayOf(vx / vn, vy / vn, vz / vn)
	}

	private fun estimateLrWidthIrls(
		refS: Int,
		leftS: Int,
		rightS: Int,
		pairFit: Array<Array<JointPairFit?>>,
		bsMap: Array<CalibV34BandSensor?>,
		kMap: Array<Array<FloatArray>?>,
		eRightLoc: DoubleArray,
		winMask: BooleanArray?,
		n: Int,
	): LrWidthResult {
		val pfL = pairFit[refS][leftS] ?: return LrWidthResult(false, 0.0, 0.0)
		val pfR = pairFit[refS][rightS] ?: return LrWidthResult(false, 0.0, 0.0)
		val bsRef = bsMap[refS] ?: return LrWidthResult(false, 0.0, 0.0)
		val bsL = bsMap[leftS] ?: return LrWidthResult(false, 0.0, 0.0)
		val bsR = bsMap[rightS] ?: return LrWidthResult(false, 0.0, 0.0)
		val kRef = kMap[refS] ?: return LrWidthResult(false, 0.0, 0.0)
		val kL = kMap[leftS] ?: return LrWidthResult(false, 0.0, 0.0)
		val kR = kMap[rightS] ?: return LrWidthResult(false, 0.0, 0.0)

		var m = 0
		for (i in 0 until n) {
			if (!hasFlag(bsRef.flags, i, FLAG_DERIV_OBS) ||
				!hasFlag(bsL.flags, i, FLAG_DERIV_OBS) ||
				!hasFlag(bsR.flags, i, FLAG_DERIV_OBS) ||
				(winMask != null && !winMask[i])
			) {
				continue
			}
			var p = 0.0
			for (c in 0 until 9) {
				val v = kRef[c][i].toDouble()
				p += v * v
			}
			if (p > 0.25) m++
		}
		if (m < 10) return LrWidthResult(false, 0.0, 0.0)

		val gx = FloatArray(m)
		val gy = FloatArray(m)
		val gz = FloatArray(m)
		val yx = FloatArray(m)
		val yy = FloatArray(m)
		val yz = FloatArray(m)
		val uL = pfL.uC
		val uR = pfR.uC
		val cpL = cos(pfL.psiRToC)
		val spL = sin(pfL.psiRToC)
		val cpR = cos(pfR.psiRToC)
		val spR = sin(pfR.psiRToC)
		val er0 = eRightLoc[0]
		val er1 = eRightLoc[1]
		val er2 = eRightLoc[2]

		var q = 0
		var powerTot = 0.0
		for (i in 0 until n) {
			if (!hasFlag(bsRef.flags, i, FLAG_DERIV_OBS) ||
				!hasFlag(bsL.flags, i, FLAG_DERIV_OBS) ||
				!hasFlag(bsR.flags, i, FLAG_DERIV_OBS) ||
				(winMask != null && !winMask[i])
			) {
				continue
			}
			var p = 0.0
			for (c in 0 until 9) {
				val v = kRef[c][i].toDouble()
				p += v * v
			}
			if (p <= 0.25) continue

			val g0 = kRef[0][i] * er0 + kRef[1][i] * er1 + kRef[2][i] * er2
			val g1 = kRef[3][i] * er0 + kRef[4][i] * er1 + kRef[5][i] * er2
			val g2 = kRef[6][i] * er0 + kRef[7][i] * er1 + kRef[8][i] * er2
			gx[q] = g0.toFloat()
			gy[q] = g1.toFloat()
			gz[q] = g2.toFloat()
			powerTot += g0 * g0 + g1 * g1 + g2 * g2

			val vl0 = bsL.ax[i] + kL[0][i] * uL[0] + kL[1][i] * uL[1] + kL[2][i] * uL[2]
			val vl1 = bsL.ay[i] + kL[3][i] * uL[0] + kL[4][i] * uL[1] + kL[5][i] * uL[2]
			val vl2 = bsL.az[i] + kL[6][i] * uL[0] + kL[7][i] * uL[1] + kL[8][i] * uL[2]
			val jL0 = cpL * vl0 - spL * vl2
			val jL2 = spL * vl0 + cpL * vl2

			val vr0 = bsR.ax[i] + kR[0][i] * uR[0] + kR[1][i] * uR[1] + kR[2][i] * uR[2]
			val vr1 = bsR.ay[i] + kR[3][i] * uR[0] + kR[4][i] * uR[1] + kR[5][i] * uR[2]
			val vr2 = bsR.az[i] + kR[6][i] * uR[0] + kR[7][i] * uR[1] + kR[8][i] * uR[2]
			val jR0 = cpR * vr0 - spR * vr2
			val jR2 = spR * vr0 + cpR * vr2

			yx[q] = (jR0 - jL0).toFloat()
			yy[q] = (vr1 - vl1).toFloat()
			yz[q] = (jR2 - jL2).toFloat()
			q++
		}

		val wObs = FloatArray(m) { 1f }
		var wEst = 0.0
		val res1d = DoubleArray(m)
		for (it in 0 until 5) {
			var num = 0.0
			var den = 1e-6
			for (k in 0 until m) {
				val wk = wObs[k].toDouble()
				val g0 = gx[k].toDouble()
				val g1 = gy[k].toDouble()
				val g2 = gz[k].toDouble()
				num += wk * (g0 * yx[k] + g1 * yy[k] + g2 * yz[k])
				den += wk * (g0 * g0 + g1 * g1 + g2 * g2)
			}
			wEst = num / den
			for (k in 0 until m) {
				val g0 = gx[k].toDouble()
				val g1 = gy[k].toDouble()
				val g2 = gz[k].toDouble()
				val d0 = yx[k] - wEst * g0
				val d1 = yy[k] - wEst * g1
				val d2 = yz[k] - wEst * g2
				val dist = sqrt(d0 * d0 + d1 * d1 + d2 * d2)
				if (it < 4) {
					wObs[k] = (1.0 / max(0.5, dist)).toFloat()
				} else {
					val gn = g0 * g0 + g1 * g1 + g2 * g2
					val proj = g0 * d0 + g1 * d1 + g2 * d2
					res1d[k] = if (gn > EPS12) abs(proj) / sqrt(gn) else dist
				}
			}
		}

		val medRes = IkMath.medianInPlace(res1d, m)
		val scale = max(0.30, 1.4826 * medRes)
		val snr = abs(wEst) * sqrt(max(powerTot, 0.0)) / scale
		val obs = abs(wEst) >= AUTOID_LR_MIN_M && snr >= AUTOID_LR_SNR_THRESH
		return LrWidthResult(obs, wEst, snr)
	}

	/** Exact O(n^3) Kuhn-Munkres / Jonker-Volgenant Hungarian solver for minimum assignment (n <= 9). */
	private fun solveHungarianMinCost(n: Int, costFlat: DoubleArray): IntArray {
		val u = DoubleArray(n + 1)
		val v = DoubleArray(n + 1)
		val p = IntArray(n + 1)
		val way = IntArray(n + 1)
		val minv = DoubleArray(n + 1)
		val used = BooleanArray(n + 1)

		for (i in 1..n) {
			p[0] = i
			var j0 = 0
			for (j in 0..n) {
				minv[j] = Double.POSITIVE_INFINITY
				used[j] = false
			}
			do {
				used[j0] = true
				val i0 = p[j0]
				var delta = Double.POSITIVE_INFINITY
				var j1 = 0
				for (j in 1..n) {
					if (used[j]) continue
					val cur = costFlat[(i0 - 1) * n + (j - 1)] - u[i0] - v[j]
					if (cur < minv[j]) {
						minv[j] = cur
						way[j] = j0
					}
					if (minv[j] < delta) {
						delta = minv[j]
						j1 = j
					}
				}
				for (j in 0..n) {
					if (used[j]) {
						u[p[j]] += delta
						v[j] -= delta
					} else {
						minv[j] -= delta
					}
				}
				j0 = j1
			} while (p[j0] != 0)
			do {
				val j1 = way[j0]
				p[j0] = p[j1]
				j0 = j1
			} while (j0 != 0)
		}

		val rowToCol = IntArray(n)
		for (j in 1..n) {
			if (p[j] in 1..n) rowToCol[p[j] - 1] = j - 1
		}
		return rowToCol
	}

	// =========================================================================
	// R6 Section 1: Programmatic SOS Tail Radii & Band / Paired Masks
	// =========================================================================

	private fun computeSosTail1PctS(band: Int, fsHz: Double): Pair<Double, Double> {
		val specTailS: Double
		val kindSvf4: Boolean
		val fcHz: Double
		when (band) {
			BAND_GEOM -> return Pair(0.0, 0.0)

			BAND_BODY_3_5HZ -> {
				kindSvf4 = true
				fcHz = 3.5
				specTailS = 0.50
			}

			BAND_ARM_1_5HZ -> {
				kindSvf4 = true
				fcHz = 1.5
				specTailS = 1.10
			}

			else -> {
				kindSvf4 = false
				fcHz = 4.2
				specTailS = 0.50
			}
		}
		val sos = buildBandSosCoeffs(kindSvf4, fcHz, fsHz)
		val half = max(64, (4.0 * fsHz).roundToInt())
		val len = 2 * half + 1
		val delta = DoubleArray(len)
		delta[half] = 1.0
		val out = DoubleArray(len)
		val padLen = min(len - 1, 9)
		val ext = DoubleArray(len + 2 * padLen + 4)
		sosFiltFilt2Pass(sos, delta, out, ext, len, padLen)
		var peak = 0.0
		for (v in out) {
			val av = abs(v)
			if (av > peak) peak = av
		}
		if (peak <= EPS12) return Pair(specTailS, specTailS)
		var lastHit = 0
		for (k in 0..half) {
			if (abs(out[half + k]) / peak >= 0.01) lastHit = k
		}
		val tail1 = lastHit.toDouble() / fsHz
		return Pair(specTailS, max(specTailS, tail1))
	}

	private fun buildSingleBandMasks(
		precond: CalibV34PrecondResult,
		bandCopy: CalibV34BandCopy?,
		band: Int,
		fsHz: Double,
		outBySensor: Array<ByteArray?>,
	) {
		val n = precond.nGrid
		val (specT, tailS) = computeSosTail1PctS(band, fsHz)
		val tailN = if (tailS > 0.0) (tailS * fsHz).roundToInt() else 0
		val specTailN = if (specT > 0.0) (specT * fsHz).roundToInt() else 0
		val minLenN = if (tailN > 0) {
			max((DEFAULT_MIN_RUN_S * fsHz).roundToInt(), 2 * tailN + max(2, (0.04 * fsHz).roundToInt()))
		} else {
			max(3, (0.03 * fsHz).roundToInt())
		}

		for (s in 0 until NUM_SENSORS) {
			val ps = precond.sensors[s]
			val bs = bandCopy?.sensors?.get(s)
			if (ps == null && bs == null) continue
			val srcFlags = bs?.flags ?: ps!!.flags
			val runs = findContiguousRuns(srcFlags, FLAG_CHUNK_OK)
			val filtOk = BooleanArray(n)
			for (r in runs.indices step 2) {
				val a = runs[r]
				val b = runs[r + 1]
				if (b - a <= minLenN) continue
				val lo = a + tailN
				val hi = b - tailN
				for (i in lo until hi) filtOk[i] = true
			}

			val r3Tail = BooleanArray(n)
			if (specTailN > 0) {
				for (r in runs.indices step 2) {
					val a = runs[r]
					val b = runs[r + 1]
					val hi1 = min(b, a + specTailN)
					for (i in a until hi1) r3Tail[i] = true
					val lo2 = max(a, b - specTailN)
					for (i in lo2 until b) r3Tail[i] = true
				}
			}

			val obsOk = BooleanArray(n)
			val nonObs = BooleanArray(n)
			for (i in 0 until n) {
				val ck = hasFlag(srcFlags, i, FLAG_CHUNK_OK)
				val br = hasFlag(srcFlags, i, FLAG_BRIDGED)
				val origObs = hasFlag(srcFlags, i, FLAG_OBSERVED)
				val fin = isEntryFiniteAt(ps, bs, i)
				val extraDrop = ck && !origObs && !br && !r3Tail[i]
				val ok = filtOk[i] && !br && fin && !extraDrop
				obsOk[i] = ok
				nonObs[i] = !filtOk[i] || br || !fin || extraDrop
			}

			// deriv_ok: exclude nonObs, +/-1 neighbors, and isolated 1-sample islands
			val derivOk = BooleanArray(n)
			for (i in 0 until n) {
				if (!filtOk[i] || nonObs[i]) continue
				if (i > 0 && nonObs[i - 1]) continue
				if (i + 1 < n && nonObs[i + 1]) continue
				derivOk[i] = true
			}
			stripIsolatedIslandsInPlace(derivOk)

			val packed = ByteArray(n)
			for (i in 0 until n) {
				var bits = 0
				if (filtOk[i]) bits = bits or FLAG_FILT_OK
				if (obsOk[i]) bits = bits or FLAG_OBSERVED
				if (derivOk[i]) bits = bits or FLAG_DERIV_OBS
				packed[i] = bits.toByte()
			}
			outBySensor[s] = packed
		}
	}

	private fun isEntryFiniteAt(ps: CalibV34PrecondSensor?, bs: CalibV34BandSensor?, i: Int): Boolean {
		if (bs != null) {
			if (!bs.ax[i].isFinite() || !bs.ay[i].isFinite() || !bs.az[i].isFinite()) return false
			if (bs.qx != null && (!bs.qx!![i].isFinite() || !bs.qy!![i].isFinite() || !bs.qz!![i].isFinite() || !bs.qw!![i].isFinite())) return false
			if (bs.px != null && (!bs.px!![i].isFinite() || !bs.py!![i].isFinite() || !bs.pz!![i].isFinite())) return false
			return true
		}
		if (ps != null) {
			return ps.qx[i].isFinite() &&
				ps.qy[i].isFinite() &&
				ps.qz[i].isFinite() &&
				ps.qw[i].isFinite() &&
				ps.vx[i].isFinite() &&
				ps.vy[i].isFinite() &&
				ps.vz[i].isFinite()
		}
		return false
	}

	private fun stripIsolatedIslandsInPlace(mask: BooleanArray) {
		val n = mask.size
		if (n == 0) return
		if (n == 1) {
			mask[0] = false
			return
		}
		var prev = false
		for (i in 0 until n) {
			val cur = mask[i]
			val next = if (i + 1 < n) mask[i + 1] else false
			if (cur && !prev && !next) mask[i] = false
			prev = cur
		}
	}

	private fun buildPairedMasks(
		bandMasks: Array<Array<ByteArray?>>,
		n: Int,
	): Map<String, ByteArray> {
		val out = LinkedHashMap<String, ByteArray>(12)
		fun addPair(key: String, band: Int, sa: Int, sb: Int, reqAObs: Boolean, reqBObs: Boolean) {
			val ma = bandMasks[band][sa]
			val mb = bandMasks[band][sb]
			val res = ByteArray(n)
			if (ma != null && mb != null && countFlag(ma, FLAG_OBSERVED) > 0 && countFlag(mb, FLAG_OBSERVED) > 0) {
				for (i in 0 until n) {
					val fa = ma[i].toInt()
					val fb = mb[i].toInt()
					if ((fa and FLAG_FILT_OK) == 0 || (fb and FLAG_FILT_OK) == 0) continue
					var ok = true
					if (reqAObs && (fa and FLAG_OBSERVED) == 0) ok = false
					if (reqBObs && (fb and FLAG_OBSERVED) == 0) ok = false
					var dok = true
					if (reqAObs && (fa and FLAG_DERIV_OBS) == 0) dok = false
					if (reqBObs && (fb and FLAG_DERIV_OBS) == 0) dok = false
					var bits = 0
					if (ok) bits = bits or FLAG_OBSERVED
					if (dok) bits = bits or FLAG_DERIV_OBS
					res[i] = bits.toByte()
				}
			}
			out[key] = res
		}
		addPair("head_chest_body", BAND_BODY_3_5HZ, S_HEAD, S_CHEST, true, true)
		addPair("chest_waist_body", BAND_BODY_3_5HZ, S_CHEST, S_WAIST, true, true)
		addPair("waist_hip_body", BAND_BODY_3_5HZ, S_WAIST, S_HIP, true, true)
		addPair("chest_hip_body", BAND_BODY_3_5HZ, S_CHEST, S_HIP, true, true)
		addPair("hip_th_L_body", BAND_BODY_3_5HZ, S_HIP, S_L_TH, true, true)
		addPair("hip_th_R_body", BAND_BODY_3_5HZ, S_HIP, S_R_TH, true, true)
		addPair("th_sh_L_body", BAND_BODY_3_5HZ, S_L_TH, S_L_SH, true, true)
		addPair("th_sh_R_body", BAND_BODY_3_5HZ, S_R_TH, S_R_SH, true, true)
		addPair("chest_ua_L_arm", BAND_ARM_1_5HZ, S_CHEST, S_L_UA, true, true)
		addPair("chest_ua_R_arm", BAND_ARM_1_5HZ, S_CHEST, S_R_UA, true, true)
		addPair("arm_L_ch_a", BAND_ARM_1_5HZ, S_L_UA, S_L_CTRL, true, true)
		addPair("arm_R_ch_a", BAND_ARM_1_5HZ, S_R_UA, S_R_CTRL, true, true)
		return out
	}

	// =========================================================================
	// R6 Section 2: Pose Clouds & Rate-Invariant DenseWeight Inverse-KDE
	// =========================================================================

	private fun hasMaskObs(precond: CalibV34PrecondResult, mask: ByteArray?, s: Int): Boolean = precond.sensors[s] != null && mask != null && countFlag(mask, FLAG_OBSERVED) >= 10

	private fun buildAndBalanceLower(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bandMasks: Array<Array<ByteArray?>>,
		n: Int,
		dtS: Double,
		alpha: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val mg = bandMasks[BAND_GEOM]
		val torso = when {
			hasMaskObs(precond, mg[S_HIP], S_HIP) -> S_HIP
			hasMaskObs(precond, mg[S_CHEST], S_CHEST) -> S_CHEST
			else -> return emptySubsys(n)
		}
		val ok = BooleanArray(n) { hasFlag(mg[torso]!!, it, FLAG_OBSERVED) }
		if (hasMaskObs(precond, mg[S_HEAD], S_HEAD)) {
			val mh = mg[S_HEAD]!!
			for (i in 0 until n) ok[i] = ok[i] && hasFlag(mh, i, FLAG_OBSERVED)
		}
		val hasLegL = hasMaskObs(precond, mg[S_L_TH], S_L_TH) && hasMaskObs(precond, mg[S_L_SH], S_L_SH)
		val hasLegR = hasMaskObs(precond, mg[S_R_TH], S_R_TH) && hasMaskObs(precond, mg[S_R_SH], S_R_SH)
		val okLegL: BooleanArray
		val okLegR: BooleanArray
		if (hasLegL || hasLegR) {
			val mLTh = mg[S_L_TH]
			val mLSh = mg[S_L_SH]
			val mRTh = mg[S_R_TH]
			val mRSh = mg[S_R_SH]
			okLegL = if (hasLegL) {
				BooleanArray(n) { hasFlag(mLTh!!, it, FLAG_OBSERVED) && hasFlag(mLSh!!, it, FLAG_OBSERVED) }
			} else {
				BooleanArray(n)
			}
			okLegR = if (hasLegR) {
				BooleanArray(n) { hasFlag(mRTh!!, it, FLAG_OBSERVED) && hasFlag(mRSh!!, it, FLAG_OBSERVED) }
			} else {
				BooleanArray(n)
			}
			for (i in 0 until n) ok[i] = ok[i] && (okLegL[i] || okLegR[i])
		} else {
			okLegL = BooleanArray(n) { true }
			okLegR = BooleanArray(n) { true }
			for (leg in intArrayOf(S_L_TH, S_R_TH, S_L_SH, S_R_SH)) {
				if (hasMaskObs(precond, mg[leg], leg)) {
					val ml = mg[leg]!!
					for (i in 0 until n) ok[i] = ok[i] && hasFlag(ml, i, FLAG_OBSERVED)
				}
			}
		}

		val sW = FloatArray(n)
		for (i in 0 until n) {
			if (!ok[i]) continue
			val pL = if (okLegL[i]) regimes.plantedLW[i].toDouble() else 0.0
			val pR = if (okLegR[i]) regimes.plantedRW[i].toDouble() else 0.0
			val plMax = max(pL, pR)
			val sr = max(plMax, max(0.35 * regimes.walkSwingW[i].toDouble(), 0.25 * regimes.bendExcW[i].toDouble()))
			sW[i] = sr.coerceIn(0.0, 1.0).toFloat()
		}

		val psTorso = precond.sensors[torso]!!
		val feats = Array(6) { FloatArray(n) }
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			if (sW[i] <= 1e-6f) continue
			feats[0][i] = (regimes.dropFrac[i].toDouble() / 0.25).toFloat()
			IkMath.computeGpcbFromQuat(
				psTorso.qx[i].toDouble(),
				psTorso.qy[i].toDouble(),
				psTorso.qz[i].toDouble(),
				psTorso.qw[i].toDouble(),
				g3,
			)
			feats[1][i] = g3[0].toFloat()
			feats[2][i] = g3[1].toFloat()
			feats[3][i] = g3[2].toFloat()
			val cl = regimes.thighLCos[i].toDouble()
			val cr = regimes.thighRCos[i].toDouble()
			feats[4][i] = acos((if (cl.isFinite()) cl else 1.0).coerceIn(-1.0, 1.0)).toFloat()
			feats[5][i] = acos((if (cr.isFinite()) cr else 1.0).coerceIn(-1.0, 1.0)).toFloat()
		}
		return denseWeightBalance(feats, sW, dtS, SUBSYS_H[SUBSYS_LOWER], alpha, rhoFloorS)
	}

	private fun buildAndBalanceHead(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bandMasks: Array<Array<ByteArray?>>,
		n: Int,
		dtS: Double,
		alpha: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val mg = bandMasks[BAND_GEOM]
		if (!hasMaskObs(precond, mg[S_HEAD], S_HEAD)) return emptySubsys(n)
		val hasChest = hasMaskObs(precond, mg[S_CHEST], S_CHEST)
		val mh = mg[S_HEAD]!!
		val mc = mg[S_CHEST]
		val psH = precond.sensors[S_HEAD]!!
		val sW = FloatArray(n)
		for (i in 0 until n) {
			val ok = hasFlag(mh, i, FLAG_OBSERVED) && (!hasChest || hasFlag(mc!!, i, FLAG_OBSERVED))
			if (ok) sW[i] = regimes.bodyStillW[i].toDouble().coerceIn(0.0, 1.0).toFloat()
		}

		val dim = if (hasChest) 7 else 4
		val feats = Array(dim) { FloatArray(n) }
		val psC = if (hasChest) precond.sensors[S_CHEST]!! else null
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			if (sW[i] <= 1e-6f) continue
			IkMath.computeGpcbFromQuat(psH.qx[i].toDouble(), psH.qy[i].toDouble(), psH.qz[i].toDouble(), psH.qw[i].toDouble(), g3)
			feats[0][i] = g3[0].toFloat()
			feats[1][i] = g3[1].toFloat()
			feats[2][i] = g3[2].toFloat()
			if (psC != null) {
				IkMath.computeGpcbFromQuat(psC.qx[i].toDouble(), psC.qy[i].toDouble(), psC.qz[i].toDouble(), psC.qw[i].toDouble(), g3)
				feats[3][i] = g3[0].toFloat()
				feats[4][i] = g3[1].toFloat()
				feats[5][i] = g3[2].toFloat()
				feats[6][i] = (regimes.dropFrac[i].toDouble() * 1.5).toFloat()
			} else {
				feats[3][i] = (regimes.dropFrac[i].toDouble() * 1.5).toFloat()
			}
		}
		return denseWeightBalance(feats, sW, dtS, SUBSYS_H[SUBSYS_HEAD], alpha, rhoFloorS)
	}

	private fun buildAndBalanceArm(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bandMasks: Array<Array<ByteArray?>>,
		pairedMasks: Map<String, ByteArray>,
		n: Int,
		dtS: Double,
		alpha: Double,
		rhoFloorS: Double,
		uaS: Int,
		ctrlS: Int,
		pairedKeyOk: String,
		subsysIdx: Int,
	): CalibV34SubsysBalance {
		val mg = bandMasks[BAND_GEOM]
		if (!hasMaskObs(precond, mg[S_HEAD], S_HEAD) ||
			!hasMaskObs(precond, mg[uaS], uaS) ||
			!hasMaskObs(precond, mg[ctrlS], ctrlS)
		) {
			return emptySubsys(n)
		}
		val mh = mg[S_HEAD]!!
		val mu = mg[uaS]!!
		val mc = mg[ctrlS]!!
		val ok = BooleanArray(n) { i ->
			hasFlag(mh, i, FLAG_OBSERVED) &&
				hasFlag(mu, i, FLAG_OBSERVED) &&
				hasFlag(mc, i, FLAG_OBSERVED)
		}
		// Reacquisition guard: drop R2 FIR horizon after reconnects on this arm (r6_pose_balance.py)
		val radius = ceil(R2_HALF_WIN_S / dtS).toInt() + 2
		val minShort = (2.0 * R2_HALF_WIN_S * (1.0 / dtS)).roundToInt()
		for (slot in intArrayOf(uaS, ctrlS)) {
			val ps = precond.sensors[slot] ?: continue
			val runs = findContiguousRuns(ps.flags, FLAG_CHUNK_OK)
			for (r in runs.indices step 2) {
				val first = runs[r]
				val last = runs[r + 1]
				if (first <= 1) continue
				if (last < n - 1 && last - first < minShort) {
					for (i in first until last) ok[i] = false
				} else {
					val hi = min(first + radius, last)
					for (i in first until hi) ok[i] = false
				}
			}
		}
		val sW = FloatArray(n)
		var cnt = 0
		for (i in 0 until n) {
			if (ok[i]) {
				sW[i] = 1f
				cnt++
			}
		}
		if (cnt < 10) return emptySubsys(n)

		val yh = max(regimes.heightScaleM, MIN_HEIGHT_SCALE_M)
		val psH = precond.sensors[S_HEAD]!!
		val psC = precond.sensors[ctrlS]!!
		val psU = precond.sensors[uaS]!!
		val feats = Array(5) { FloatArray(n) }
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			if (sW[i] <= 1e-6f) continue
			val dx = psC.vx[i].toDouble() - psH.vx[i].toDouble()
			val dy = psC.vy[i].toDouble() - psH.vy[i].toDouble()
			val dz = psC.vz[i].toDouble() - psH.vz[i].toDouble()
			val dNorm = sqrt(dx * dx + dy * dy + dz * dz) / yh
			val dyNorm = dy / yh
			IkMath.computeGpcbFromQuat(psU.qx[i].toDouble(), psU.qy[i].toDouble(), psU.qz[i].toDouble(), psU.qw[i].toDouble(), g3)
			feats[0][i] = (dNorm * 2.5).toFloat()
			feats[1][i] = (dyNorm * 2.0).toFloat()
			feats[2][i] = g3[0].toFloat()
			feats[3][i] = g3[1].toFloat()
			feats[4][i] = g3[2].toFloat()
		}
		return denseWeightBalance(feats, sW, dtS, SUBSYS_H[subsysIdx], alpha, rhoFloorS)
	}

	private fun buildAndBalanceSvfBody(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bandMasks: Array<Array<ByteArray?>>,
		n: Int,
		dtS: Double,
		alpha: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val mb = bandMasks[BAND_BODY_3_5HZ]
		val mg = bandMasks[BAND_GEOM]
		val torso = when {
			hasMaskObs(precond, mb[S_HIP], S_HIP) -> S_HIP
			hasMaskObs(precond, mb[S_CHEST], S_CHEST) -> S_CHEST
			else -> return emptySubsys(n)
		}
		val ok = BooleanArray(n) { hasFlag(mb[torso]!!, it, FLAG_OBSERVED) }
		if (hasMaskObs(precond, mb[S_CHEST], S_CHEST)) {
			val mc = mb[S_CHEST]!!
			for (i in 0 until n) ok[i] = ok[i] && hasFlag(mc, i, FLAG_OBSERVED)
		}
		if (hasMaskObs(precond, mg[S_HEAD], S_HEAD)) {
			val mh = mg[S_HEAD]!!
			for (i in 0 until n) ok[i] = ok[i] && hasFlag(mh, i, FLAG_OBSERVED)
		}

		val sW = FloatArray(n)
		for (i in 0 until n) {
			if (!ok[i]) continue
			val dyn = max(
				regimes.bendExcW[i].toDouble(),
				max(regimes.walkSwingW[i].toDouble(), 0.5 * (1.0 - regimes.bodyStillW[i].toDouble())),
			)
			val ns = regimes.nonSeatedW[i].toDouble().coerceIn(0.05, 1.0)
			sW[i] = ((0.35 + 0.65 * dyn).coerceIn(0.0, 1.0) * ns).toFloat()
		}

		val psTorso = precond.sensors[torso]!!
		val feats = Array(6) { FloatArray(n) }
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			if (sW[i] <= 1e-6f) continue
			feats[0][i] = (regimes.dropFrac[i].toDouble() / 0.25).toFloat()
			IkMath.computeGpcbFromQuat(
				psTorso.qx[i].toDouble(),
				psTorso.qy[i].toDouble(),
				psTorso.qz[i].toDouble(),
				psTorso.qw[i].toDouble(),
				g3,
			)
			feats[1][i] = g3[0].toFloat()
			feats[2][i] = g3[1].toFloat()
			feats[3][i] = g3[2].toFloat()
			feats[4][i] = (regimes.vXzMps[i].toDouble() / 0.60).toFloat()
			feats[5][i] = (regimes.walkSwingW[i].toDouble() * 0.60).toFloat()
		}
		return denseWeightBalance(feats, sW, dtS, SUBSYS_H[SUBSYS_SVF_BODY], alpha, rhoFloorS)
	}

	private fun buildAndBalanceStrap(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		strapBand: CalibV34BandCopy?,
		bandMasks: Array<Array<ByteArray?>>,
		n: Int,
		dtS: Double,
		alpha: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val ms = bandMasks[BAND_STRAP_4_2HZ]
		val torso = when {
			hasMaskObs(precond, ms[S_HIP], S_HIP) -> S_HIP
			hasMaskObs(precond, ms[S_CHEST], S_CHEST) -> S_CHEST
			else -> return emptySubsys(n)
		}
		val mTorso = ms[torso]!!
		val accSq = FloatArray(n)
		val accCnt = IntArray(n)
		val omSq = FloatArray(n)
		val omCnt = IntArray(n)

		for (s in STRAP_CLOUD_SENSORS) {
			val maskS = ms[s] ?: continue
			if (!hasMaskObs(precond, maskS, s)) continue
			val ps = precond.sensors[s]!!
			val bs = getOrStreamStrapSensor(ps, strapBand?.sensors?.get(s))
			if (ps.hasAcceleration) {
				val ax = bs.ax
				val ay = bs.ay
				val az = bs.az
				for (i in 0 until n) {
					if (!hasFlag(maskS, i, FLAG_OBSERVED)) continue
					val a2 = ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]
					if (a2.isFinite()) {
						accSq[i] += a2
						accCnt[i]++
					}
				}
			}
			val omDps = bs.omegaMagDps ?: computeOmegaMagDpsFallback(bs, ps, n)
			for (i in 0 until n) {
				if (!hasFlag(maskS, i, FLAG_DERIV_OBS)) continue
				val od = omDps[i]
				if (od.isFinite()) {
					val or = od.toDouble() * DEG_TO_RAD
					omSq[i] += (or * or).toFloat()
					omCnt[i]++
				}
			}
		}

		val sW = FloatArray(n)
		for (i in 0 until n) {
			if (!hasFlag(mTorso, i, FLAG_OBSERVED)) continue
			val still = regimes.bodyStillW[i].toDouble().coerceIn(0.0, 1.0)
			sW[i] = (1.0 - 0.90 * still).coerceIn(0.05, 1.0).toFloat()
		}

		val psTorso = precond.sensors[torso]!!
		val feats = Array(5) { FloatArray(n) }
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			if (sW[i] <= 1e-6f) continue
			val aRms = if (accCnt[i] > 0) sqrt(accSq[i].toDouble() / accCnt[i].toDouble()) else 0.0
			val oRms = if (omCnt[i] > 0) sqrt(omSq[i].toDouble() / omCnt[i].toDouble()) else 0.0
			feats[0][i] = ln1p(aRms).toFloat()
			feats[1][i] = ln1p(oRms).toFloat()
			IkMath.computeGpcbFromQuat(
				psTorso.qx[i].toDouble(),
				psTorso.qy[i].toDouble(),
				psTorso.qz[i].toDouble(),
				psTorso.qw[i].toDouble(),
				g3,
			)
			feats[2][i] = g3[0].toFloat()
			feats[3][i] = g3[1].toFloat()
			feats[4][i] = g3[2].toFloat()
		}
		return denseWeightBalance(feats, sW, dtS, SUBSYS_H[SUBSYS_STRAP], alpha, rhoFloorS)
	}

	private fun emptySubsys(n: Int): CalibV34SubsysBalance = CalibV34SubsysBalance(
		available = false,
		nValid = 0,
		sumWS = 0.0,
		nEff = 0.0,
		wBal = FloatArray(n),
	)

	private fun denseWeightBalance(
		feats: Array<FloatArray>,
		sW: FloatArray,
		dtS: Double,
		h: Double,
		alpha: Double,
		rhoFloorS: Double,
	): CalibV34SubsysBalance {
		val n = sW.size
		val d = feats.size
		var nValid = 0
		for (i in 0 until n) {
			val sw = sW[i]
			if (!sw.isFinite() || sw <= 1e-6f) continue
			var fin = true
			for (j in 0 until d) {
				if (!feats[j][i].isFinite()) {
					fin = false
					break
				}
			}
			if (fin) nValid++
		}
		if (nValid == 0) return emptySubsys(n)

		val hSafe = max(h, 1e-6)
		val invH = 1.0 / hSafe
		val alphaC = alpha.coerceIn(1e-3, 1.0)
		val rf = max(rhoFloorS, 1e-6)

		val idxArr = IntArray(nValid)
		val z = Array(d) { FloatArray(nValid) }
		val massS = FloatArray(nValid)
		var p = 0
		for (i in 0 until n) {
			val sw = sW[i]
			if (!sw.isFinite() || sw <= 1e-6f) continue
			var fin = true
			for (j in 0 until d) {
				if (!feats[j][i].isFinite()) {
					fin = false
					break
				}
			}
			if (!fin) continue
			idxArr[p] = i
			massS[p] = (sw.toDouble() * dtS).toFloat()
			for (j in 0 until d) z[j][p] = (feats[j][i].toDouble() * invH).toFloat()
			p++
		}

		val rhoAct = FloatArray(nValid)
		if (nValid <= MAX_EXACT_N) {
			exactGaussianRho(z, massS, nValid, d, CUTOFF_SIGMA * CUTOFF_SIGMA, rhoAct)
		} else {
			voxelKdTreeGaussianRho(z, massS, nValid, d, CUTOFF_SIGMA, BIN_SCALE, MAX_VOXELS, rhoAct)
		}

		val wBal = FloatArray(n)
		var sumW = 0.0
		var sumW2 = 0.0
		for (k in 0 until nValid) {
			val denom = (rhoAct[k].toDouble() + rf).pow(alphaC)
			val w = massS[k].toDouble() / denom
			wBal[idxArr[k]] = w.toFloat()
			sumW += w
			sumW2 += w * w
		}
		val nEff = if (sumW2 > EPS12) (sumW * sumW) / sumW2 else 0.0

		return CalibV34SubsysBalance(
			available = true,
			nValid = nValid,
			sumWS = sumW,
			nEff = nEff,
			wBal = wBal,
		)
	}

	private fun exactGaussianRho(
		z: Array<FloatArray>,
		massS: FloatArray,
		nValid: Int,
		d: Int,
		cutoffSq: Double,
		outRho: FloatArray,
	) {
		val acc = DoubleArray(nValid)
		for (i in 0 until nValid) {
			acc[i] += massS[i].toDouble()
		}
		for (i in 0 until nValid) {
			val mi = massS[i].toDouble()
			var ri = acc[i]
			for (j in i + 1 until nValid) {
				var d2 = 0.0
				for (c in 0 until d) {
					val diff = z[c][i].toDouble() - z[c][j].toDouble()
					d2 += diff * diff
					if (d2 > cutoffSq) break
				}
				if (d2 <= cutoffSq) {
					val kVal = exp(-0.5 * d2)
					ri += massS[j].toDouble() * kVal
					acc[j] += mi * kVal
				}
			}
			acc[i] = ri
		}
		for (i in 0 until nValid) outRho[i] = acc[i].toFloat()
	}

	/**
	 * Voxel-aggregated primitive flat-array KD-tree Gaussian density (zero boxed nodes).
	 * Exact match to Python `_voxel_ckdtree_gaussian_rho`.
	 */
	private fun voxelKdTreeGaussianRho(
		z: Array<FloatArray>,
		massS: FloatArray,
		nValid: Int,
		d: Int,
		cutoff: Double,
		binScaleInit: Double,
		maxVoxels: Int,
		outRho: FloatArray,
	) {
		val inv = IntArray(nValid)
		var bs = binScaleInit
		var nVox = quantizeVoxels(z, nValid, d, bs, maxVoxels, inv)
		while (nVox < 0 && bs < 0.45) {
			bs *= 1.35
			nVox = quantizeVoxels(z, nValid, d, bs, maxVoxels, inv)
		}
		if (nVox < 0) {
			// Final unbounded pass at bs >= 0.45
			nVox = quantizeVoxels(z, nValid, d, bs, nValid, inv)
		}

		val mVox = DoubleArray(nVox)
		val cVox = DoubleArray(nVox * d)
		for (i in 0 until nValid) {
			val v = inv[i]
			val mi = massS[i].toDouble()
			mVox[v] += mi
			val base = v * d
			for (j in 0 until d) cVox[base + j] += mi * z[j][i].toDouble()
		}
		for (v in 0 until nVox) {
			val invM = 1.0 / max(mVox[v], EPS12)
			val base = v * d
			for (j in 0 until d) cVox[base + j] *= invM
		}

		if (nVox == 1) {
			val m0 = mVox[0].toFloat()
			for (i in 0 until nValid) outRho[i] = m0
			return
		}

		val rhoVox = queryFlatKdTreeGaussian(cVox, mVox, nVox, d, cutoff)
		for (i in 0 until nValid) {
			outRho[i] = rhoVox[inv[i]].toFloat()
		}
	}

	private fun quantizeVoxels(
		z: Array<FloatArray>,
		nValid: Int,
		d: Int,
		bs: Double,
		maxVoxCap: Int,
		outInv: IntArray,
	): Int {
		var tableSize = 64
		val want = min(nValid, maxVoxCap) * 2 + 16
		while (tableSize < want) tableSize = tableSize shl 1
		val mask = tableSize - 1
		val table = IntArray(tableSize) { -1 }
		val keys = IntArray(maxVoxCap * d)
		val curKey = IntArray(d)
		val invBs = 1.0 / bs
		var nVox = 0

		for (i in 0 until nValid) {
			var h = 2166136261.toInt()
			for (j in 0 until d) {
				val q = floor(z[j][i].toDouble() * invBs + VOXEL_PHASE).toInt()
				curKey[j] = q
				h = (h xor q) * 16777619
			}
			var slot = h and mask
			var found = -1
			while (true) {
				val v = table[slot]
				if (v < 0) break
				var eq = true
				val base = v * d
				for (j in 0 until d) {
					if (keys[base + j] != curKey[j]) {
						eq = false
						break
					}
				}
				if (eq) {
					found = v
					break
				}
				slot = (slot + 1) and mask
			}
			if (found >= 0) {
				outInv[i] = found
			} else {
				if (nVox >= maxVoxCap) return -1
				val base = nVox * d
				for (j in 0 until d) keys[base + j] = curKey[j]
				table[slot] = nVox
				outInv[i] = nVox
				nVox++
			}
		}
		return nVox
	}

	private fun queryFlatKdTreeGaussian(
		cVox: DoubleArray,
		mVox: DoubleArray,
		nVox: Int,
		d: Int,
		cutoff: Double,
	): DoubleArray {
		val maxNodes = 2 * nVox + 4
		val perm = IntArray(nVox) { it }
		val splitDim = IntArray(maxNodes) { -1 }
		val splitVal = DoubleArray(maxNodes)
		val leftIdx = IntArray(maxNodes)
		val rightIdx = IntArray(maxNodes)

		var nextNode = 0
		val buildLo = IntArray(64)
		val buildHi = IntArray(64)
		val buildNode = IntArray(64)
		buildLo[0] = 0
		buildHi[0] = nVox
		buildNode[0] = nextNode++
		var bTop = 1

		while (bTop > 0) {
			bTop--
			val lo = buildLo[bTop]
			val hi = buildHi[bTop]
			val nid = buildNode[bTop]
			val count = hi - lo
			if (count <= KD_LEAF_SIZE) {
				splitDim[nid] = -1
				leftIdx[nid] = lo
				rightIdx[nid] = hi
				continue
			}
			var bestDim = 0
			var bestSpread = -1.0
			for (j in 0 until d) {
				var mn = Double.POSITIVE_INFINITY
				var mx = Double.NEGATIVE_INFINITY
				for (k in lo until hi) {
					val v = cVox[perm[k] * d + j]
					if (v < mn) mn = v
					if (v > mx) mx = v
				}
				val sp = mx - mn
				if (sp > bestSpread) {
					bestSpread = sp
					bestDim = j
				}
			}
			if (bestSpread <= 0.0) {
				splitDim[nid] = -1
				leftIdx[nid] = lo
				rightIdx[nid] = hi
				continue
			}
			val mid = (lo + hi) ushr 1
			nthElementKd(perm, cVox, d, bestDim, lo, hi, mid)
			splitDim[nid] = bestDim
			splitVal[nid] = cVox[perm[mid] * d + bestDim]
			val lChild = nextNode++
			val rChild = nextNode++
			leftIdx[nid] = lChild
			rightIdx[nid] = rChild

			buildLo[bTop] = mid
			buildHi[bTop] = hi
			buildNode[bTop] = rChild
			bTop++
			buildLo[bTop] = lo
			buildHi[bTop] = mid
			buildNode[bTop] = lChild
			bTop++
		}

		val cutoffSq = cutoff * cutoff
		val rhoVox = DoubleArray(nVox)
		val usePerm = kdPermEnabled && nVox.toLong() * (d.toLong() + 1L) * 8L <= KD_PERM_MAX_BYTES
		val cVoxPerm: DoubleArray?
		val mVoxPerm: DoubleArray?
		if (usePerm) {
			val cp = DoubleArray(nVox * d)
			val mp = DoubleArray(nVox)
			for (k in 0 until nVox) {
				val u = perm[k]
				mp[k] = mVox[u]
				System.arraycopy(cVox, u * d, cp, k * d, d)
			}
			cVoxPerm = cp
			mVoxPerm = mp
		} else {
			cVoxPerm = null
			mVoxPerm = null
		}

		val canParallel = nVox >= KD_PAR_MIN_VOX &&
			CalibV34Parallel.parallelEnabled &&
			CalibV34Parallel.maxConcurrency > 1
		if (canParallel) {
			val nChunks = (nVox + KD_PAR_CHUNK - 1) / KD_PAR_CHUNK
			val nW = min(CalibV34Parallel.maxConcurrency, nChunks)
			val nextP = AtomicInteger(0)
			CalibV34Parallel.runWorkers(nW) { _, _ ->
				val qStack = IntArray(64)
				val qPt = DoubleArray(d)
				while (true) {
					checkCalculation()
					val loP = nextP.getAndAdd(KD_PAR_CHUNK)
					if (loP >= nVox) break
					val hiP = min(loP + KD_PAR_CHUNK, nVox)
					if (cVoxPerm != null && mVoxPerm != null) {
						queryFlatKdTreeChunkPerm(
							cVoxPerm, mVoxPerm, perm, splitDim, splitVal, leftIdx, rightIdx,
							d, cutoffSq, loP, hiP, qStack, qPt, rhoVox,
						)
					} else {
						queryFlatKdTreeChunkDirect(
							cVox, mVox, perm, splitDim, splitVal, leftIdx, rightIdx,
							d, cutoffSq, loP, hiP, qStack, qPt, rhoVox,
						)
					}
				}
			}
		} else {
			val qStack = IntArray(64)
			val qPt = DoubleArray(d)
			if (cVoxPerm != null && mVoxPerm != null) {
				queryFlatKdTreeChunkPerm(
					cVoxPerm, mVoxPerm, perm, splitDim, splitVal, leftIdx, rightIdx,
					d, cutoffSq, 0, nVox, qStack, qPt, rhoVox,
				)
			} else {
				queryFlatKdTreeChunkDirect(
					cVox, mVox, perm, splitDim, splitVal, leftIdx, rightIdx,
					d, cutoffSq, 0, nVox, qStack, qPt, rhoVox,
				)
			}
		}
		return rhoVox
	}

	private fun queryFlatKdTreeChunkPerm(
		cVoxPerm: DoubleArray,
		mVoxPerm: DoubleArray,
		perm: IntArray,
		splitDim: IntArray,
		splitVal: DoubleArray,
		leftIdx: IntArray,
		rightIdx: IntArray,
		d: Int,
		cutoffSq: Double,
		loP: Int,
		hiP: Int,
		qStack: IntArray,
		qPt: DoubleArray,
		rhoVox: DoubleArray,
	) {
		for (p in loP until hiP) {
			val baseP = p * d
			for (j in 0 until d) qPt[j] = cVoxPerm[baseP + j]
			var acc = 0.0
			var sp = 1
			qStack[0] = 0
			while (sp > 0) {
				val nid = qStack[--sp]
				val dim = splitDim[nid]
				if (dim < 0) {
					val lo = leftIdx[nid]
					val hi = rightIdx[nid]
					for (k in lo until hi) {
						val baseK = k * d
						var d2 = 0.0
						for (j in 0 until d) {
							val diff = qPt[j] - cVoxPerm[baseK + j]
							d2 += diff * diff
							if (d2 > cutoffSq) break
						}
						if (d2 <= cutoffSq) {
							acc += mVoxPerm[k] * exp(-0.5 * d2)
						}
					}
				} else {
					val diff = qPt[dim] - splitVal[nid]
					val near = if (diff <= 0.0) leftIdx[nid] else rightIdx[nid]
					val far = if (diff <= 0.0) rightIdx[nid] else leftIdx[nid]
					if (diff * diff <= cutoffSq) qStack[sp++] = far
					qStack[sp++] = near
				}
			}
			rhoVox[perm[p]] = max(acc, mVoxPerm[p])
		}
	}

	private fun queryFlatKdTreeChunkDirect(
		cVox: DoubleArray,
		mVox: DoubleArray,
		perm: IntArray,
		splitDim: IntArray,
		splitVal: DoubleArray,
		leftIdx: IntArray,
		rightIdx: IntArray,
		d: Int,
		cutoffSq: Double,
		loV: Int,
		hiV: Int,
		qStack: IntArray,
		qPt: DoubleArray,
		rhoVox: DoubleArray,
	) {
		for (v in loV until hiV) {
			val baseV = v * d
			for (j in 0 until d) qPt[j] = cVox[baseV + j]
			var acc = 0.0
			var sp = 1
			qStack[0] = 0
			while (sp > 0) {
				val nid = qStack[--sp]
				val dim = splitDim[nid]
				if (dim < 0) {
					val lo = leftIdx[nid]
					val hi = rightIdx[nid]
					for (k in lo until hi) {
						val u = perm[k]
						val baseU = u * d
						var d2 = 0.0
						for (j in 0 until d) {
							val diff = qPt[j] - cVox[baseU + j]
							d2 += diff * diff
							if (d2 > cutoffSq) break
						}
						if (d2 <= cutoffSq) {
							acc += mVox[u] * exp(-0.5 * d2)
						}
					}
				} else {
					val diff = qPt[dim] - splitVal[nid]
					val near = if (diff <= 0.0) leftIdx[nid] else rightIdx[nid]
					val far = if (diff <= 0.0) rightIdx[nid] else leftIdx[nid]
					if (diff * diff <= cutoffSq) qStack[sp++] = far
					qStack[sp++] = near
				}
			}
			rhoVox[v] = max(acc, mVox[v])
		}
	}

	private fun nthElementKd(
		perm: IntArray,
		cVox: DoubleArray,
		d: Int,
		dim: Int,
		loIn: Int,
		hiIn: Int,
		target: Int,
	) {
		var lo = loIn
		var hi = hiIn - 1
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			val pivot = cVox[perm[mid] * d + dim]
			var i = lo
			var j = hi
			while (i <= j) {
				while (cVox[perm[i] * d + dim] < pivot) i++
				while (cVox[perm[j] * d + dim] > pivot) j--
				if (i <= j) {
					val tmp = perm[i]
					perm[i] = perm[j]
					perm[j] = tmp
					i++
					j--
				}
			}
			if (target <= j) {
				hi = j
			} else if (target >= i) {
				lo = i
			} else {
				break
			}
		}
	}

	// =========================================================================
	// Low-Level Primitive DSP, Windowing & Math Helpers
	// =========================================================================

	private fun getOrStreamStrapSensor(
		ps: CalibV34PrecondSensor,
		provided: CalibV34BandSensor?,
		computeAcc: Boolean = true,
		scratch: SosFilterScratch? = null,
	): CalibV34BandSensor {
		if (provided != null && provided.qx != null) return provided
		return filterSingleSensorSosImpl(
			ps = ps,
			band = BAND_STRAP_4_2HZ,
			kindSvf4 = false,
			fcHz = 4.2,
			tailS = 0.50,
			computeK = false,
			computeAcc = computeAcc,
			computeOmega = false,
			scratch = scratch,
		)
	}

	private fun ensureBandK(
		bs: CalibV34BandSensor,
		ps: CalibV34PrecondSensor?,
	): Array<FloatArray> {
		val existing = bs.k
		if (existing != null) return existing
		val qx = bs.qx ?: ps!!.qx
		val qy = bs.qy ?: ps!!.qy
		val qz = bs.qz ?: ps!!.qz
		val qw = bs.qw ?: ps!!.qw
		return d2UniformChunkedFromQuats(qx, qy, qz, qw, bs.flags, DT_GRID)
	}

	private fun computeOmegaMagDpsFallback(
		bs: CalibV34BandSensor,
		ps: CalibV34PrecondSensor,
		n: Int,
	): FloatArray {
		val out = FloatArray(n) { Float.NaN }
		val ok = BooleanArray(n)
		val qx = bs.qx ?: ps.qx
		val qy = bs.qy ?: ps.qy
		val qz = bs.qz ?: ps.qz
		val qw = bs.qw ?: ps.qw
		computeSingleSensorOmegaMagAndYaw(qx, qy, qz, qw, bs.flags, n, out, null, ok)
		for (i in 0 until n) {
			if (!ok[i]) out[i] = Float.NaN
		}
		return out
	}

	private fun buildBandSosCoeffs(kindSvf4: Boolean, fcHz: Double, fsHz: Double): DoubleArray {
		val t = tan(PI * fcHz / fsHz)
		return if (kindSvf4) {
			val g = t / (1.0 + t)
			val b0 = g * g
			val r = (t - 1.0) / (t + 1.0)
			doubleArrayOf(b0, 2.0 * b0, b0, 1.0, 2.0 * r, r * r)
		} else {
			val sqrt2 = sqrt(2.0)
			val t2 = t * t
			val d0 = 1.0 + sqrt2 * t + t2
			val b0 = t2 / d0
			val a1 = 2.0 * (t2 - 1.0) / d0
			val a2 = (1.0 - sqrt2 * t + t2) / d0
			doubleArrayOf(b0, 2.0 * b0, b0, 1.0, a1, a2)
		}
	}

	private fun sosFiltFilt2Pass(
		sos: DoubleArray,
		xIn: DoubleArray,
		yOut: DoubleArray,
		extBuf: DoubleArray,
		m: Int,
		padLen: Int,
	) {
		sosFiltFilt1Pass(sos, xIn, yOut, extBuf, m, padLen)
		// Second pass reads yOut into xIn-compatible copy via extBuf
		sosFiltFilt1Pass(sos, yOut, yOut, extBuf, m, padLen)
	}

	private fun sosFiltFilt1Pass(
		sos: DoubleArray,
		xIn: DoubleArray,
		yOut: DoubleArray,
		extBuf: DoubleArray,
		m: Int,
		padLen: Int,
	) {
		val b0 = sos[0]
		val b1 = sos[1]
		val b2 = sos[2]
		val a1 = sos[4]
		val a2 = sos[5]
		val zi0 = 1.0 - b0
		val zi1 = b2 - a2
		val extLen = m + 2 * padLen

		val x0 = xIn[0]
		val xm = xIn[m - 1]
		for (k in 0 until padLen) {
			extBuf[k] = 2.0 * x0 - xIn[padLen - k]
		}
		for (k in 0 until m) {
			extBuf[padLen + k] = xIn[k]
		}
		for (k in 0 until padLen) {
			extBuf[padLen + m + k] = 2.0 * xm - xIn[m - 2 - k]
		}

		// Forward TDF-II pass
		var z0 = zi0 * extBuf[0]
		var z1 = zi1 * extBuf[0]
		for (k in 0 until extLen) {
			val x = extBuf[k]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			extBuf[k] = y
		}

		// Reverse TDF-II pass
		val last = extBuf[extLen - 1]
		z0 = zi0 * last
		z1 = zi1 * last
		for (k in extLen - 1 downTo 0) {
			val x = extBuf[k]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			extBuf[k] = y
		}

		for (k in 0 until m) {
			yOut[k] = extBuf[padLen + k]
		}
	}

	private fun applyR3TailFlags(flags: ByteArray, runs: IntArray, minLen: Int, tailN: Int) {
		val n = flags.size
		val disc = BooleanArray(n) { hasFlag(flags, it, FLAG_DISCARDED) }
		val br = BooleanArray(n) { hasFlag(flags, it, FLAG_BRIDGED) }
		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			if (e - s <= minLen) {
				for (i in s until e) {
					disc[i] = true
					br[i] = false
				}
			} else if (tailN > 0) {
				val hi1 = min(e, s + tailN)
				for (i in s until hi1) {
					disc[i] = true
					br[i] = false
				}
				val lo2 = max(s, e - tailN)
				for (i in lo2 until e) {
					disc[i] = true
					br[i] = false
				}
			}
		}
		val obs = BooleanArray(n)
		val nonObs = BooleanArray(n)
		for (i in 0 until n) {
			if (disc[i]) br[i] = false
			obs[i] = !disc[i] && !br[i]
			nonObs[i] = disc[i] || br[i]
		}
		val dok = BooleanArray(n)
		for (i in 0 until n) {
			if (!obs[i]) continue
			if (i > 0 && nonObs[i - 1]) continue
			if (i + 1 < n && nonObs[i + 1]) continue
			dok[i] = true
		}
		stripIsolatedIslandsInPlace(dok)

		for (i in 0 until n) {
			var bits = if (hasFlag(flags, i, FLAG_CHUNK_OK)) FLAG_CHUNK_OK else 0
			if (obs[i]) bits = bits or FLAG_OBSERVED
			if (br[i]) bits = bits or FLAG_BRIDGED
			if (disc[i]) bits = bits or FLAG_DISCARDED
			if (dok[i]) bits = bits or FLAG_DERIV_OBS
			flags[i] = bits.toByte()
		}
	}

	private fun accumulateWorldOmegaStats(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		n: Int,
		omSqAcc: FloatArray,
		omCntAcc: IntArray,
		omYOut: FloatArray?,
		omMagOut: FloatArray?,
	) {
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rCur = DoubleArray(9)
		val dR = DoubleArray(9)
		val omB = DoubleArray(3)
		val omW = DoubleArray(3)
		val invDt = 1.0 / DT_GRID
		val inv2Dt = 0.5 / DT_GRID

		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			val m = e - s
			if (m < 3) continue
			for (k in 0 until m) {
				val i = s + k
				if (!hasFlag(flags, i, FLAG_DERIV_OBS)) continue
				val scale: Double
				if (k == 0) {
					quatAt(qx, qy, qz, qw, s, rA)
					quatAt(qx, qy, qz, qw, s + 1, rB)
					System.arraycopy(rA, 0, rCur, 0, 9)
					scale = invDt
				} else if (k == m - 1) {
					quatAt(qx, qy, qz, qw, e - 2, rA)
					quatAt(qx, qy, qz, qw, e - 1, rB)
					System.arraycopy(rB, 0, rCur, 0, 9)
					scale = invDt
				} else {
					quatAt(qx, qy, qz, qw, i - 1, rA)
					quatAt(qx, qy, qz, qw, i + 1, rB)
					quatAt(qx, qy, qz, qw, i, rCur)
					scale = inv2Dt
				}
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, omB, 0)
				omB[0] *= scale
				omB[1] *= scale
				omB[2] *= scale
				IkMath.mat3MulVec(rCur, 0, omB[0], omB[1], omB[2], omW, 0)
				val sqMag = omW[0] * omW[0] + omW[1] * omW[1] + omW[2] * omW[2]
				omSqAcc[i] += sqMag.toFloat()
				omCntAcc[i]++
				if (omYOut != null) omYOut[i] = omW[1].toFloat()
				if (omMagOut != null) omMagOut[i] = sqrt(sqMag).toFloat()
			}
		}
	}

	private fun computeSingleSensorOmegaMagAndYaw(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		flags: ByteArray,
		n: Int,
		outMagDps: FloatArray?,
		outAbsYawDps: FloatArray?,
		outOk: BooleanArray,
	) {
		val runs = findContiguousRuns(flags, FLAG_CHUNK_OK)
		val rA = DoubleArray(9)
		val rB = DoubleArray(9)
		val rCur = DoubleArray(9)
		val dR = DoubleArray(9)
		val omB = DoubleArray(3)
		val omW = DoubleArray(3)
		val invDt = 1.0 / DT_GRID
		val inv2Dt = 0.5 / DT_GRID

		for (i in 0 until n) outOk[i] = hasFlag(flags, i, FLAG_DERIV_OBS)
		for (r in runs.indices step 2) {
			val s = runs[r]
			val e = runs[r + 1]
			val m = e - s
			if (m < 3) continue
			for (k in 0 until m) {
				val i = s + k
				if (!outOk[i]) continue
				val scale: Double
				if (k == 0) {
					quatAt(qx, qy, qz, qw, s, rA)
					quatAt(qx, qy, qz, qw, s + 1, rB)
					System.arraycopy(rA, 0, rCur, 0, 9)
					scale = invDt
				} else if (k == m - 1) {
					quatAt(qx, qy, qz, qw, e - 2, rA)
					quatAt(qx, qy, qz, qw, e - 1, rB)
					System.arraycopy(rB, 0, rCur, 0, 9)
					scale = invDt
				} else {
					quatAt(qx, qy, qz, qw, i - 1, rA)
					quatAt(qx, qy, qz, qw, i + 1, rB)
					quatAt(qx, qy, qz, qw, i, rCur)
					scale = inv2Dt
				}
				IkMath.mat3MulTransA(rA, 0, rB, 0, dR, 0)
				IkMath.so3Log(dR, 0, omB, 0)
				omB[0] *= scale
				omB[1] *= scale
				omB[2] *= scale
				IkMath.mat3MulVec(rCur, 0, omB[0], omB[1], omB[2], omW, 0)
				if (outMagDps != null) {
					outMagDps[i] = (sqrt(omW[0] * omW[0] + omW[1] * omW[1] + omW[2] * omW[2]) * RAD_TO_DEG).toFloat()
				}
				if (outAbsYawDps != null) {
					outAbsYawDps[i] = (abs(omW[1]) * RAD_TO_DEG).toFloat()
				}
			}
		}
	}

	private fun estimateStandLocalUp(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		obs: BooleanArray,
		standHint: BooleanArray,
		n: Int,
		out3: DoubleArray,
	) {
		var cntBoth = 0
		var cntObs = 0
		for (i in 0 until n) {
			if (obs[i]) {
				cntObs++
				if (standHint[i]) cntBoth++
			}
		}
		if (cntObs == 0) {
			out3[0] = 0.0
			out3[1] = 1.0
			out3[2] = 0.0
			return
		}
		val useBoth = cntBoth >= 15
		val m = if (useBoth) cntBoth else cntObs
		val ux = DoubleArray(m)
		val uy = DoubleArray(m)
		val uz = DoubleArray(m)
		val g3 = DoubleArray(3)
		var k = 0
		var sumX = 0.0
		var sumY = 0.0
		var sumZ = 0.0
		for (i in 0 until n) {
			if (!obs[i] || (useBoth && !standHint[i])) continue
			IkMath.computeGpcbFromQuat(qx[i].toDouble(), qy[i].toDouble(), qz[i].toDouble(), qw[i].toDouble(), g3)
			ux[k] = g3[0]
			uy[k] = g3[1]
			uz[k] = g3[2]
			sumX += g3[0]
			sumY += g3[1]
			sumZ += g3[2]
			k++
		}
		var vx = IkMath.medianInPlace(ux, k)
		var vy = IkMath.medianInPlace(uy, k)
		var vz = IkMath.medianInPlace(uz, k)
		var nrm = sqrt(vx * vx + vy * vy + vz * vz)
		if (nrm < 1e-6) {
			vx = sumX / k
			vy = sumY / k
			vz = sumZ / k
			nrm = sqrt(vx * vx + vy * vy + vz * vz)
		}
		if (nrm < 1e-6) {
			out3[0] = 0.0
			out3[1] = 1.0
			out3[2] = 0.0
		} else {
			out3[0] = vx / nrm
			out3[1] = vy / nrm
			out3[2] = vz / nrm
		}
	}

	private fun computeCosTiltFromStand(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		uStand: DoubleArray,
		n: Int,
		outCos: FloatArray,
		outTiltDeg: FloatArray,
	) {
		val u0 = uStand[0]
		val u1 = uStand[1]
		val u2 = uStand[2]
		val g3 = DoubleArray(3)
		for (i in 0 until n) {
			// (R_so3 @ u_stand)[1] == dot(R_so3[1, :], u_stand) == dot(g_pcb, u_stand)
			IkMath.computeGpcbFromQuat(qx[i].toDouble(), qy[i].toDouble(), qz[i].toDouble(), qw[i].toDouble(), g3)
			val c = (g3[0] * u0 + g3[1] * u1 + g3[2] * u2).coerceIn(-1.0, 1.0)
			outCos[i] = c.toFloat()
			outTiltDeg[i] = (acos(c) * RAD_TO_DEG).toFloat()
		}
	}

	private fun computeD1UniformChunked(
		x: FloatArray,
		chunkOk: BooleanArray,
		dt: Double,
		out: FloatArray,
	) {
		val n = x.size
		val invDt = 1.0 / max(dt, EPS)
		val inv2Dt = 0.5 / max(dt, EPS)
		var i = 0
		while (i < n) {
			while (i < n && !chunkOk[i]) i++
			val s = i
			while (i < n && chunkOk[i]) i++
			val e = i
			val m = e - s
			if (m < 2) continue
			if (m == 2) {
				val v = ((x[s + 1] - x[s]) * invDt).toFloat()
				out[s] = v
				out[s + 1] = v
			} else {
				out[s] = ((x[s + 1] - x[s]) * invDt).toFloat()
				for (k in s + 1 until e - 1) {
					out[k] = ((x[k + 1] - x[k - 1]) * inv2Dt).toFloat()
				}
				out[e - 1] = ((x[e - 1] - x[e - 2]) * invDt).toFloat()
			}
		}
	}

	/**
	 * Exact match to `_masked_box_mean` using `scipy.ndimage.uniform_filter1d(..., mode="nearest")`.
	 * O(N) time and O(1) extra memory (sliding sum with periodic exact refresh every 512 samples).
	 */
	private fun maskedBoxMean(
		x: FloatArray,
		mask: BooleanArray,
		winS: Double,
		gridHz: Double,
		fillValue: Double,
		out: FloatArray,
		outHas: BooleanArray?,
	) {
		val n = x.size
		if (n == 0) return
		val w = winN(winS, gridHz)
		if (w <= 1 || n <= 1) {
			for (i in 0 until n) {
				val ok = mask[i] && x[i].isFinite()
				out[i] = if (ok) x[i] else fillValue.toFloat()
				if (outHas != null) outHas[i] = mask[i]
			}
			return
		}
		val halfLeft = w / 2
		val halfRight = w - 1 - halfLeft
		val minDen = 0.20 / w.toDouble()
		val invW = 1.0 / w.toDouble()

		var numSum = 0.0
		var denSum = 0.0
		fun cleanVal(idx: Int): Double {
			val ci = idx.coerceIn(0, n - 1)
			return if (mask[ci] && x[ci].isFinite()) x[ci].toDouble() else 0.0
		}
		fun maskVal(idx: Int): Double = if (mask[idx.coerceIn(0, n - 1)]) 1.0 else 0.0

		for (k in -halfLeft..halfRight) {
			numSum += cleanVal(k)
			denSum += maskVal(k)
		}

		for (i in 0 until n) {
			if (i > 0) {
				if ((i and 511) == 0) {
					numSum = 0.0
					denSum = 0.0
					for (k in (i - halfLeft)..(i + halfRight)) {
						numSum += cleanVal(k)
						denSum += maskVal(k)
					}
				} else {
					numSum += cleanVal(i + halfRight) - cleanVal(i - 1 - halfLeft)
					denSum += maskVal(i + halfRight) - maskVal(i - 1 - halfLeft)
				}
			}
			val den = denSum * invW
			val has = den > minDen
			if (outHas != null) outHas[i] = has
			out[i] = if (has) (numSum * invW / max(den, EPS)).toFloat() else fillValue.toFloat()
		}
	}

	/**
	 * Exact O(N) monotonic-deque match to `scipy.ndimage.maximum_filter1d(..., mode="nearest")`.
	 */
	private fun maximumFilter1dNearest(x: FloatArray, w: Int, out: FloatArray) {
		val n = x.size
		if (n == 0) return
		if (w <= 1 || n == 1) {
			System.arraycopy(x, 0, out, 0, n)
			return
		}
		val halfLeft = w / 2
		val halfRight = w - 1 - halfLeft
		val cap = min(n, w) + 2
		val dq = IntArray(cap)
		var head = 0
		var tail = 0
		var pushed = -1

		for (i in 0 until n) {
			val hi = min(n - 1, i + halfRight)
			val lo = max(0, i - halfLeft)
			while (pushed < hi) {
				pushed++
				val v = x[pushed]
				while (head != tail) {
					val prev = (tail - 1 + cap) % cap
					if (x[dq[prev]] <= v) {
						tail = prev
					} else {
						break
					}
				}
				dq[tail] = pushed
				tail = (tail + 1) % cap
			}
			while (head != tail && dq[head] < lo) {
				head = (head + 1) % cap
			}
			out[i] = x[dq[head]]
		}
	}

	private fun findContiguousRuns(flags: ByteArray, bit: Int): IntArray {
		val n = flags.size
		var count = 0
		var i = 0
		while (i < n) {
			while (i < n && !hasFlag(flags, i, bit)) i++
			if (i < n) {
				count++
				while (i < n && hasFlag(flags, i, bit)) i++
			}
		}
		val runs = IntArray(count * 2)
		var k = 0
		i = 0
		while (i < n) {
			while (i < n && !hasFlag(flags, i, bit)) i++
			if (i < n) {
				runs[k++] = i
				while (i < n && hasFlag(flags, i, bit)) i++
				runs[k++] = i
			}
		}
		return runs
	}

	private fun maxRunLength(runs: IntArray): Int {
		var mx = 0
		for (r in runs.indices step 2) {
			val len = runs[r + 1] - runs[r]
			if (len > mx) mx = len
		}
		return mx
	}

	private fun countFlag(flags: ByteArray, bit: Int): Int {
		var c = 0
		for (i in flags.indices) {
			if ((flags[i].toInt() and bit) != 0) c++
		}
		return c
	}

	private fun quatAt(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		i: Int,
		out9: DoubleArray,
	) {
		IkMath.quatToMat3(qx[i].toDouble(), qy[i].toDouble(), qz[i].toDouble(), qw[i].toDouble(), out9, 0)
	}

	private fun sortIndicesByDouble(idx: IntArray, vals: DoubleArray, n: Int) {
		// Heapsort by vals[idx[k]] (O(n log n), zero allocations)
		for (start in (n ushr 1) - 1 downTo 0) {
			var root = start
			while (true) {
				var child = (root shl 1) + 1
				if (child >= n) break
				if (child + 1 < n && vals[idx[child]] < vals[idx[child + 1]]) child++
				if (vals[idx[root]] < vals[idx[child]]) {
					val t = idx[root]
					idx[root] = idx[child]
					idx[child] = t
					root = child
				} else {
					break
				}
			}
		}
		for (end in n - 1 downTo 1) {
			val t = idx[end]
			idx[end] = idx[0]
			idx[0] = t
			var root = 0
			while (true) {
				var child = (root shl 1) + 1
				if (child >= end) break
				if (child + 1 < end && vals[idx[child]] < vals[idx[child + 1]]) child++
				if (vals[idx[root]] < vals[idx[child]]) {
					val t2 = idx[root]
					idx[root] = idx[child]
					idx[child] = t2
					root = child
				} else {
					break
				}
			}
		}
	}

	private fun winN(winS: Double, gridHz: Double): Int = max(1, (winS * gridHz).roundToInt())

	private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x.coerceIn(-40.0, 40.0)))

	private fun sq(x: Double): Double = x * x
}

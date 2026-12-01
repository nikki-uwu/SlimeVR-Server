package dev.slimevr.tracking.processor.ik

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.locks.LockSupport
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-DLL implementation of Phase 4 Track 2b `AutoHeadingOriKotlinNet`.
 *
 * Architecture:
 *   - 12 sensors (9 IMUs + 3 native: HMD, L_CTRL, R_CTRL), 24-dim aligned orientation features
 *   - `d_model = 96`, stride-8 temporal conv stem (`k=7 s=4`, `k=5 s=2`)
 *   - 3 coarse + 1 refine `KotlinSpatioTemporalBlock` (DW-Sep dilated 1D conv + 4-head spatial attention + FFN)
 *   - K = 2 iterative counter-rotation passes inside the 5 Hz rolling window (T = 100..600)
 *   - Exact calibrated `zfirm` shrinkage matching `phase4_t2b_train_and_eval_kotlin_fused.py` bit-for-bit.
 */
class AutoHeadingOriKotlinNet private constructor(private val w: FloatArray) {

	// Pre-transposed 2D row arrays [in][out] so inner loops use 0-based `wRow[oc]`
	// -> zero offset arithmetic, zero aliasing -> HotSpot C2 emits pure 8-wide AVX2 FMA!
	private val projFcWT = Array(IN_DIM) { FloatArray(D_MODEL) }
	private val tconv1WT = Array(7) { Array(D_MODEL) { FloatArray(D_MODEL) } }
	private val tconv2WT = Array(5) { Array(D_MODEL) { FloatArray(D_MODEL) } }
	private val refFuseWT0 = Array(D_MODEL) { FloatArray(D_MODEL) }
	private val refFuseWT1 = Array(D_MODEL) { FloatArray(D_MODEL) }

	private class TransposedBlock(
		val tPwWT: Array<FloatArray>, // [96][96]
		val sQkvWT: Array<FloatArray>, // [96][288]
		val sOutWT: Array<FloatArray>, // [96][96]
		val fFc1WT: Array<FloatArray>, // [96][192]
		val fFc2WT: Array<FloatArray>, // [192][96]
	)

	private val coarseWT: Array<TransposedBlock>
	private val refineWT: TransposedBlock

	// Reusable inference workspace (zero per-call GC/page-zeroing overhead)
	private var wsCapT = 0
	private var mImuScrWs = FloatArray(0)
	private var mNatWs = FloatArray(0)
	private var pNatWs = FloatArray(0)
	private var wwNatWs = FloatArray(0)
	private var velNatWs = FloatArray(0)
	private var relPosNatWs = FloatArray(0)
	private var mImuKWs = FloatArray(0)
	private var tokWs = FloatArray(0)
	private var projBufWs = FloatArray(0)
	private var c1RowsWs = emptyArray<FloatArray>()
	private var xBufWs = FloatArray(0)
	private var ctxBufWs = FloatArray(0)
	private var blkScratch1Ws = FloatArray(0)
	private var blkScratch2Ws = FloatArray(0)
	private var qkvBufWs = FloatArray(0)
	private var attOutBufWs = FloatArray(0)
	private var ffnMidWs = FloatArray(0)
	private var poolWeightsWs = FloatArray(0)
	private val attScoresWs = FloatArray(N_SENSORS)
	private val pooledWs = FloatArray(N_SENSORS * D_MODEL)
	private val relOutWs = FloatArray(8 * 3)
	private val roomOutWs = FloatArray(3)
	private val deltaCurWs = DoubleArray(9)
	private val relShrWs = DoubleArray(8)
	private val wwTmpWs = FloatArray(3)
	private val attMeanWs = FloatArray(D_MODEL * 2)
	private val hRelWs = FloatArray(D_MODEL)
	private val roomHWs = FloatArray(D_MODEL * 2)

	init {
		transposeToRows(w, OFF_PROJ_FC_W, D_MODEL, IN_DIM, projFcWT)
		for (r in 0 until D_MODEL) {
			val rOff = OFF_REF_FUSE_FC_W + r * (D_MODEL * 2)
			for (c in 0 until D_MODEL) {
				refFuseWT0[c][r] = w[rOff + c]
				refFuseWT1[c][r] = w[rOff + D_MODEL + c]
			}
		}
		for (oc in 0 until D_MODEL) {
			for (ic in 0 until D_MODEL) {
				val srcBase1 = OFF_TCONV1_W + (oc * D_MODEL + ic) * 7
				for (m in 0 until 7) {
					tconv1WT[m][ic][oc] = w[srcBase1 + m]
				}
				val srcBase2 = OFF_TCONV2_W + (oc * D_MODEL + ic) * 5
				for (m in 0 until 5) {
					tconv2WT[m][ic][oc] = w[srcBase2 + m]
				}
			}
		}
		coarseWT = Array(3) { b -> transposeBlock(COARSE_BLOCKS[b]) }
		refineWT = transposeBlock(REFINE_BLOCK)
	}

	private fun ensureWorkspace(tLen: Int) {
		if (tLen <= wsCapT) return
		// Pre-size up to full 120 s (600-frame) window once instead of reallocating ~8 MB every 3.5 s during warmup.
		val capT = max(600, tLen)
		val capL1 = (capT - 1) / 4 + 1
		val capL2 = (capL1 - 1) / 2 + 1
		wsCapT = capT
		mImuScrWs = FloatArray(capT * 9 * 9)
		mNatWs = FloatArray(capT * 3 * 9)
		pNatWs = FloatArray(capT * 3 * 3)
		wwNatWs = FloatArray(capT * 3 * 3)
		velNatWs = FloatArray(capT * 3 * 3)
		relPosNatWs = FloatArray(capT * 3 * 3)
		mImuKWs = FloatArray(capT * 9 * 9)
		tokWs = FloatArray(capT * N_SENSORS * IN_DIM)
		projBufWs = FloatArray(N_SENSORS * capT * D_MODEL)
		c1RowsWs = Array(N_SENSORS * capL1) { FloatArray(D_MODEL) }
		xBufWs = FloatArray(capL2 * N_SENSORS * D_MODEL)
		ctxBufWs = FloatArray(capL2 * N_SENSORS * D_MODEL)
		blkScratch1Ws = FloatArray(capL2 * N_SENSORS * D_MODEL)
		blkScratch2Ws = FloatArray(capL2 * N_SENSORS * D_MODEL)
		qkvBufWs = FloatArray(capL2 * N_SENSORS * D_MODEL * 3)
		attOutBufWs = FloatArray(capL2 * N_SENSORS * D_MODEL)
		ffnMidWs = FloatArray(capL2 * N_SENSORS * D_MODEL * 2)
		poolWeightsWs = FloatArray(capL2)
	}

	private fun transposeBlock(blk: BlockOffsets): TransposedBlock {
		val tPw = Array(D_MODEL) { FloatArray(D_MODEL) }
		val sQkv = Array(D_MODEL) { FloatArray(D_MODEL * 3) }
		val sOut = Array(D_MODEL) { FloatArray(D_MODEL) }
		val fFc1 = Array(D_MODEL) { FloatArray(D_MODEL * 2) }
		val fFc2 = Array(D_MODEL * 2) { FloatArray(D_MODEL) }
		transposeToRows(w, blk.tPwW, D_MODEL, D_MODEL, tPw)
		transposeToRows(w, blk.sQkvW, D_MODEL * 3, D_MODEL, sQkv)
		transposeToRows(w, blk.sOutW, D_MODEL, D_MODEL, sOut)
		transposeToRows(w, blk.fFc1W, D_MODEL * 2, D_MODEL, fFc1)
		transposeToRows(w, blk.fFc2W, D_MODEL, D_MODEL * 2, fFc2)
		return TransposedBlock(tPw, sQkv, sOut, fFc1, fFc2)
	}

	private fun transposeToRows(src: FloatArray, srcOff: Int, rows: Int, cols: Int, dst: Array<FloatArray>) {
		for (r in 0 until rows) {
			val rOff = srcOff + r * cols
			for (c in 0 until cols) {
				dst[c][r] = src[rOff + c]
			}
		}
	}

	data class InferenceResult(
		val corObsDeg: DoubleArray,
		val corZfirmDeg: DoubleArray,
		val maskZfirm: BooleanArray,
		val relSigDeg: DoubleArray,
		val roomSigDeg: Double,
		val activeMask: BooleanArray = BooleanArray(9) { true },
	)

	private class BlockOffsets(
		val tNormW: Int,
		val tNormB: Int,
		val tDwW: Int,
		val tDwB: Int,
		val tPwW: Int,
		val tPwB: Int,
		val sNormW: Int,
		val sNormB: Int,
		val sQkvW: Int,
		val sQkvB: Int,
		val sOutW: Int,
		val sOutB: Int,
		val fNormW: Int,
		val fNormB: Int,
		val fFc1W: Int,
		val fFc1B: Int,
		val fFc2W: Int,
		val fFc2B: Int,
	)

	companion object {
		const val RESOURCE_PATH = "/ik/auto_heading_ori_weights.bin"
		const val EXPECTED_FLOATS = 658_759
		const val IN_DIM = 24
		const val D_MODEL = 96
		const val N_HEADS = 4
		const val HEAD_DIM = D_MODEL / N_HEADS // 24
		const val N_SENSORS = 12
		const val N_ITERS = 2
		const val LN_EPS = 1e-5f
		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0
		private val LOG_SIG_MIN = ln(0.5 * DEG_TO_RAD)
		private val LOG_SIG_MAX = ln(120.0 * DEG_TO_RAD)
		private val ROOM_IDX = intArrayOf(0, 1, 2, 7, 8, 9, 10, 11)

		// Exact offsets matching auto_heading_kotlin_spec.json manifest
		private const val OFF_SENSOR_EMB = 0
		private const val OFF_PROJ_FC_W = 1152
		private const val OFF_PROJ_FC_B = 3456
		private const val OFF_PROJ_LN_W = 3552
		private const val OFF_PROJ_LN_B = 3648
		private const val OFF_TCONV1_W = 3744
		private const val OFF_TCONV1_B = 68256
		private const val OFF_TCONV2_W = 68352
		private const val OFF_TCONV2_B = 114432

		private val COARSE_BLOCKS = arrayOf(
			blockOffsetsAt(114528),
			blockOffsetsAt(199392),
			blockOffsetsAt(284256),
		)
		private val COARSE_DILATIONS = intArrayOf(1, 2, 4)

		private const val OFF_COARSE_NORM_W = 369120
		private const val OFF_COARSE_NORM_B = 369216
		private const val OFF_REF_FUSE_FC_W = 369312
		private const val OFF_REF_FUSE_FC_B = 387744
		private const val OFF_REF_FUSE_LN_W = 387840
		private const val OFF_REF_FUSE_LN_B = 387936
		private val REFINE_BLOCK = blockOffsetsAt(388032)
		private const val OFF_REFINE_NORM_W = 472896
		private const val OFF_REFINE_NORM_B = 472992
		private const val OFF_POOL_SCORE_W = 473088
		private const val OFF_POOL_SCORE_B = 473184
		private const val OFF_POOL_PROJ_W = 473185
		private const val OFF_POOL_PROJ_B = 491617
		private const val OFF_REL_FC1_W = 491713
		private const val OFF_REL_FC1_B = 510145
		private const val OFF_REL_FC2_W = 510241
		private const val OFF_REL_FC2_B = 510529
		private const val OFF_ROOM_FC1_W = 510532
		private const val OFF_ROOM_FC1_B = 657988
		private const val OFF_ROOM_FC2_W = 658180
		private const val OFF_ROOM_FC2_B = 658756

		private fun blockOffsetsAt(base: Int): BlockOffsets {
			var o = base
			val tNormW = o
			o += 96
			val tNormB = o
			o += 96
			val tDwW = o
			o += 480
			val tDwB = o
			o += 96
			val tPwW = o
			o += 9216
			val tPwB = o
			o += 96
			val sNormW = o
			o += 96
			val sNormB = o
			o += 96
			val sQkvW = o
			o += 27648
			val sQkvB = o
			o += 288
			val sOutW = o
			o += 9216
			val sOutB = o
			o += 96
			val fNormW = o
			o += 96
			val fNormB = o
			o += 96
			val fFc1W = o
			o += 18432
			val fFc1B = o
			o += 192
			val fFc2W = o
			o += 18432
			val fFc2B = o
			return BlockOffsets(
				tNormW, tNormB, tDwW, tDwB, tPwW, tPwB,
				sNormW, sNormB, sQkvW, sQkvB, sOutW, sOutB,
				fNormW, fNormB, fFc1W, fFc1B, fFc2W, fFc2B,
			)
		}

		fun loadFromClasspath(path: String = RESOURCE_PATH): AutoHeadingOriKotlinNet {
			val stream = AutoHeadingOriKotlinNet::class.java.getResourceAsStream(path)
				?: throw IllegalStateException("Missing AutoHeadingOriKotlinNet weights resource: $path")
			return stream.use { loadFromStream(it) }
		}

		fun loadFromStream(input: InputStream): AutoHeadingOriKotlinNet {
			val bytes = input.readBytes()
			require(bytes.size == EXPECTED_FLOATS * 4) {
				"Invalid AutoHeadingOriKotlinNet weights size: ${bytes.size} bytes (expected ${EXPECTED_FLOATS * 4})"
			}
			val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
			val arr = FloatArray(EXPECTED_FLOATS)
			buf.asFloatBuffer().get(arr)
			return AutoHeadingOriKotlinNet(arr)
		}

		fun wrapDeg(deg: Double): Double = IkMath.wrapDeg(deg)

		fun wrapRad(rad: Double): Double = IkMath.wrapRad(rad)
	}

	private fun paceSlice(paceSliceNs: Long, shouldAbort: (() -> Boolean)?) {
		if (paceSliceNs <= 0L) return
		if (shouldAbort?.invoke() == true || Thread.currentThread().isInterrupted) return
		Thread.yield()
		LockSupport.parkNanos(paceSliceNs)
	}

	/**
	 * Run stateless pure-CPU inference on a 5 Hz window:
	 * - `qImu`: flat float array `[T * 9 * 4]` (xyzw)
	 * - `vNat`: flat float array `[T * 3 * 7]` (px, py, pz, qx, qy, qz, qw) for HMD, L_CTRL, R_CTRL
	 * - `tLen`: number of 5 Hz frames `T` (recommended `100..600`)
	 * - `paceSliceNs`: optional cooperative pause between neural stages to avoid single-burst CPU spikes
	 */
	@Synchronized
	fun infer(
		qImu: FloatArray,
		vNat: FloatArray,
		tLen: Int,
		maskHmd: Boolean = false,
		paceSliceNs: Long = 0L,
		shouldAbort: (() -> Boolean)? = null,
		imuDropMask: BooleanArray? = null,
		dropWaist: Boolean = false,
	): InferenceResult {
		require(tLen >= 16) { "Window too short for AutoHeadingOriKotlinNet: T=$tLen" }
		val l1 = (tLen - 1) / 4 + 1
		val l2 = (l1 - 1) / 2 + 1
		ensureWorkspace(tLen)

		val mImuScr = mImuScrWs
		val mNat = mNatWs
		val pNat = pNatWs
		val wwNat = wwNatWs
		val velNat = velNatWs
		val relPosNat = relPosNatWs

		val hasDrops = imuDropMask != null && imuDropMask.any { it }

		val p0x = vNat[0]
		val p0y = vNat[1]
		val p0z = vNat[2]
		if (!p0x.isFinite() || !p0y.isFinite() || !p0z.isFinite()) {
			return invalidZeroResult()
		}
		for (t in 0 until tLen) {
			for (i in 0 until 9) {
				val mOff = (t * 9 + i) * 9
				if (hasDrops && imuDropMask[i]) {
					for (k in 0 until 9) mImuScr[mOff + k] = 0f
				} else {
					val srcIdx = if (dropWaist && i == 1) 0 else i
					val qOff = (t * 9 + srcIdx) * 4
					val qx = qImu[qOff]
					val qy = qImu[qOff + 1]
					val qz = qImu[qOff + 2]
					val qw = qImu[qOff + 3]
					if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) {
						return invalidZeroResult()
					}
					quatToMat3(qx, qy, qz, qw, mImuScr, mOff)
				}
			}
			for (n in 0 until 3) {
				val vOff = (t * 3 + n) * 7
				val px = vNat[vOff + 0]
				val py = vNat[vOff + 1]
				val pz = vNat[vOff + 2]
				if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) {
					return invalidZeroResult()
				}
				val pOff = (t * 3 + n) * 3
				pNat[pOff + 0] = px - p0x
				pNat[pOff + 1] = py - p0y
				pNat[pOff + 2] = pz - p0z
				if (maskHmd && n == 0) {
					val mOff = (t * 3 + n) * 9
					for (k in 0 until 9) mNat[mOff + k] = 0f
				} else {
					val qx = vNat[vOff + 3]
					val qy = vNat[vOff + 4]
					val qz = vNat[vOff + 5]
					val qw = vNat[vOff + 6]
					if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) {
						return invalidZeroResult()
					}
					quatToMat3(qx, qy, qz, qw, mNat, (t * 3 + n) * 9)
				}
			}
		}

		// Precompute native angular velocities & linear velocities (invariant across K=2 iterations)
		for (t in 0 until tLen) {
			val pHOff = (t * 3) * 3
			val hx = pNat[pHOff]
			val hy = pNat[pHOff + 1]
			val hz = pNat[pHOff + 2]
			for (n in 0 until 3) {
				val pOff = (t * 3 + n) * 3
				val rx = pNat[pOff] - hx
				val ry = pNat[pOff + 1] - hy
				val rz = pNat[pOff + 2] - hz
				val d2 = rx * rx + ry * ry + rz * rz
				if (d2 <= 1.15f * 1.15f) {
					relPosNat[pOff] = rx
					relPosNat[pOff + 1] = ry
					relPosNat[pOff + 2] = rz
				} else {
					relPosNat[pOff] = 0f
					relPosNat[pOff + 1] = 0f
					relPosNat[pOff + 2] = 0f
				}
				if (t > 0) {
					val prevP = ((t - 1) * 3 + n) * 3
					velNat[pOff + 0] = ((pNat[pOff + 0] - pNat[prevP + 0]) * 5f).coerceIn(-4f, 4f)
					velNat[pOff + 1] = ((pNat[pOff + 1] - pNat[prevP + 1]) * 5f).coerceIn(-4f, 4f)
					velNat[pOff + 2] = ((pNat[pOff + 2] - pNat[prevP + 2]) * 5f).coerceIn(-4f, 4f)
					if (!(maskHmd && n == 0)) {
						val curM = (t * 3 + n) * 9
						val prevM = ((t - 1) * 3 + n) * 9
						computeHalfSkewDeltaR(mNat, curM, mNat, prevM, wwNat, pOff)
					} else {
						wwNat[pOff + 0] = 0f
						wwNat[pOff + 1] = 0f
						wwNat[pOff + 2] = 0f
					}
				}
			}
		}
		if (tLen > 1) {
			for (n in 0 until 3) {
				val dst = n * 3
				val src = (3 + n) * 3
				for (a in 0 until 3) {
					velNat[dst + a] = velNat[src + a]
					wwNat[dst + a] = wwNat[src + a]
				}
			}
		}

		val mImuK = mImuKWs
		val tok = tokWs
		val projBuf = projBufWs
		val c1Rows = c1RowsWs
		val xBuf = xBufWs
		val ctxBuf = ctxBufWs
		val blkScratch1 = blkScratch1Ws
		val blkScratch2 = blkScratch2Ws
		val qkvBuf = qkvBufWs
		val attOutBuf = attOutBufWs
		val attScores = attScoresWs
		val ffnMid = ffnMidWs
		val pooled = pooledWs
		val poolWeights = poolWeightsWs
		val relOut = relOutWs
		val roomOut = roomOutWs
		val deltaCur = deltaCurWs
		deltaCur.fill(0.0)

		for (iter in 0 until N_ITERS) {
			val mImuUse: FloatArray
			if (iter == 0) {
				mImuUse = mImuScr
			} else {
				// Apply Ry(deltaCur) on left of mImuScr
				for (i in 0 until 9) {
					val c = cos(deltaCur[i]).toFloat()
					val s = sin(deltaCur[i]).toFloat()
					for (t in 0 until tLen) {
						val off = (t * 9 + i) * 9
						val r00 = mImuScr[off + 0]
						val r01 = mImuScr[off + 1]
						val r02 = mImuScr[off + 2]
						val r10 = mImuScr[off + 3]
						val r11 = mImuScr[off + 4]
						val r12 = mImuScr[off + 5]
						val r20 = mImuScr[off + 6]
						val r21 = mImuScr[off + 7]
						val r22 = mImuScr[off + 8]
						mImuK[off + 0] = c * r00 + s * r20
						mImuK[off + 1] = c * r01 + s * r21
						mImuK[off + 2] = c * r02 + s * r22
						mImuK[off + 3] = r10
						mImuK[off + 4] = r11
						mImuK[off + 5] = r12
						mImuK[off + 6] = -s * r00 + c * r20
						mImuK[off + 7] = -s * r01 + c * r21
						mImuK[off + 8] = -s * r02 + c * r22
					}
				}
				mImuUse = mImuK
			}

			buildFeatures(tLen, mImuUse, mNat, wwNat, velNat, relPosNat, iter, maskHmd, tok)
			if (hasDrops) {
				for (i in 0 until 9) {
					if (!imuDropMask[i]) continue
					for (t in 0 until tLen) {
						val fOff = (t * N_SENSORS + i) * IN_DIM
						for (c in 0 until IN_DIM) tok[fOff + c] = 0f
					}
				}
			}
			encodeStem(tLen, l1, l2, tok, projBuf, c1Rows, xBuf)
			paceSlice(paceSliceNs, shouldAbort)
			if (shouldAbort?.invoke() == true) break

			if (iter == 0) {
				for (b in 0 until 3) {
					runSpatioTemporalBlock(
						xBuf, l2, COARSE_BLOCKS[b], coarseWT[b], COARSE_DILATIONS[b],
						blkScratch1, blkScratch2, qkvBuf, attOutBuf, attScores, ffnMid,
					)
					paceSlice(paceSliceNs, shouldAbort)
					if (shouldAbort?.invoke() == true) break
				}
				if (shouldAbort?.invoke() == true) break
				layerNormLastDim(xBuf, l2 * N_SENSORS, D_MODEL, OFF_COARSE_NORM_W, OFF_COARSE_NORM_B, ctxBuf)
				poolAndDecode(ctxBuf, l2, poolWeights, pooled, relOut, roomOut)
				paceSlice(paceSliceNs, shouldAbort)
			} else {
				// Fuse [xBuf, ctxBuf] -> Linear(192->96) -> LN -> SiLU using 4-token AVX2 GEMM
				val nTok = l2 * N_SENSORS
				gemmBias4Tokens(xBuf, refFuseWT0, w, OFF_REF_FUSE_FC_B, blkScratch1, nTok, D_MODEL, D_MODEL, addToOut = false)
				gemmBias4Tokens(ctxBuf, refFuseWT1, w, -1, blkScratch1, nTok, D_MODEL, D_MODEL, addToOut = true)
				layerNormSiluLastDim(blkScratch1, nTok, D_MODEL, OFF_REF_FUSE_LN_W, OFF_REF_FUSE_LN_B, xBuf)
				paceSlice(paceSliceNs, shouldAbort)
				if (shouldAbort?.invoke() == true) break
				runSpatioTemporalBlock(
					xBuf, l2, REFINE_BLOCK, refineWT, 2,
					blkScratch1, blkScratch2, qkvBuf, attOutBuf, attScores, ffnMid,
				)
				paceSlice(paceSliceNs, shouldAbort)
				if (shouldAbort?.invoke() == true) break
				layerNormLastDim(xBuf, nTok, D_MODEL, OFF_REFINE_NORM_W, OFF_REFINE_NORM_B, blkScratch1)
				poolAndDecode(blkScratch1, l2, poolWeights, pooled, relOut, roomOut)
			}

			val roomRadK = atan2(roomOut[1].toDouble(), roomOut[0].toDouble())
			deltaCur[0] = wrapRad(deltaCur[0] + roomRadK)
			for (j in 0 until 8) {
				val relRadK = atan2(relOut[j * 3 + 1].toDouble(), relOut[j * 3 + 0].toDouble())
				val stepK = wrapRad(relRadK + roomRadK)
				deltaCur[j + 1] = wrapRad(deltaCur[j + 1] + stepK)
			}
		}

		val corObsDeg = DoubleArray(9) { deltaCur[it] * RAD_TO_DEG }
		val relSigDeg = DoubleArray(8) { j ->
			val rawLs = relOut[j * 3 + 2].toDouble()
			if (!rawLs.isFinite()) return invalidZeroResult()
			val ls = rawLs.coerceIn(LOG_SIG_MIN, LOG_SIG_MAX)
			exp(ls) * RAD_TO_DEG
		}
		val rawRoomLs = roomOut[2].toDouble()
		if (!rawRoomLs.isFinite()) return invalidZeroResult()
		val roomSigDeg = exp(rawRoomLs.coerceIn(LOG_SIG_MIN, LOG_SIG_MAX)) * RAD_TO_DEG
		for (i in 0 until 9) {
			if (!corObsDeg[i].isFinite()) return invalidZeroResult()
		}

		// Exact zfirm shrinkage matching phase4_t2b_train_and_eval_kotlin_fused.py
		val roomObs = wrapDeg(corObsDeg[0])
		val relShr = relShrWs
		relShr.fill(0.0)
		for (j in 0 until 8) {
			val relObs = wrapDeg(corObsDeg[j + 1] - corObsDeg[0])
			val sigJ = max(relSigDeg[j], 2.0)
			val zJ = abs(relObs) / sigJ
			if (abs(relObs) > 5.0 && zJ > 1.8) {
				val g = min(1.0, (abs(relObs) - 5.0) / 5.0) * min(1.0, (zJ - 1.8) / 1.5)
				relShr[j] = relObs * g
			}
		}
		val rsigEff = max(roomSigDeg, 2.5)
		val zr = abs(roomObs) / rsigEff
		var roomShr = 0.0
		if (abs(roomObs) > 6.5 && zr > 1.9) {
			val gr = min(1.0, (abs(roomObs) - 6.5) / 6.0) * min(1.0, (zr - 1.9) / 1.5)
			roomShr = roomObs * gr
		}
		val corZfirmDeg = DoubleArray(9)
		val maskZfirm = BooleanArray(9)
		corZfirmDeg[0] = wrapDeg(roomShr)
		maskZfirm[0] = abs(corZfirmDeg[0]) > 0.25
		for (j in 0 until 8) {
			corZfirmDeg[j + 1] = wrapDeg(relShr[j] + roomShr)
		}
		val activeMask = BooleanArray(9) { true }
		if (hasDrops) {
			for (i in 0 until 9) {
				if (imuDropMask[i]) {
					corZfirmDeg[i] = 0.0
					activeMask[i] = false
				}
			}
		}
		if (dropWaist) {
			corZfirmDeg[1] = corZfirmDeg[0]
			corObsDeg[1] = corObsDeg[0]
			activeMask[1] = false
		}
		for (i in 0 until 9) {
			maskZfirm[i] = activeMask[i] && abs(corZfirmDeg[i]) > 0.25
		}

		return InferenceResult(
			corObsDeg = corObsDeg,
			corZfirmDeg = corZfirmDeg,
			maskZfirm = maskZfirm,
			relSigDeg = relSigDeg,
			roomSigDeg = roomSigDeg,
			activeMask = activeMask,
		)
	}

	private fun invalidZeroResult(): InferenceResult = InferenceResult(
		corObsDeg = DoubleArray(9),
		corZfirmDeg = DoubleArray(9),
		maskZfirm = BooleanArray(9),
		relSigDeg = DoubleArray(8) { 120.0 },
		roomSigDeg = 120.0,
		activeMask = BooleanArray(9),
	)

	private fun buildFeatures(
		tLen: Int,
		mImuK: FloatArray,
		mNat: FloatArray,
		wwNat: FloatArray,
		velNat: FloatArray,
		relPosNat: FloatArray,
		iterIdx: Int,
		maskHmd: Boolean,
		tok: FloatArray,
	) {
		val itF = iterIdx.toFloat() / 2.0f
		val hmdOk = if (maskHmd) 0.0f else 1.0f
		val wwTmp = wwTmpWs
		for (t in 0 until tLen) {
			val hipOff = (t * 9) * 9
			val hipFwdX = -mImuK[hipOff + 2]
			val hipFwdZ = -mImuK[hipOff + 8]
			val hipUpY = mImuK[hipOff + 4]

			val chOff = (t * 9 + 2) * 9
			val chFwdX = -mImuK[chOff + 2]
			val chFwdZ = -mImuK[chOff + 8]

			val hmdMOff = (t * 3) * 9
			val hmdFwdX = -mNat[hmdMOff + 2]
			val hmdFwdZ = -mNat[hmdMOff + 8]
			val hmdVOff = (t * 3) * 3
			val vHmdX = velNat[hmdVOff + 0]
			val vHmdZ = velNat[hmdVOff + 2]

			val tSrc = if (t == 0 && tLen > 1) 1 else t
			val tPrev = if (t == 0 && tLen > 1) 0 else max(0, t - 1)

			// 9 IMUs
			for (i in 0 until 9) {
				val mOff = (t * 9 + i) * 9
				val out = (t * N_SENSORS + i) * IN_DIM
				// rot6: cols 0,1 across rows 0,1,2
				tok[out + 0] = mImuK[mOff + 0]
				tok[out + 1] = mImuK[mOff + 1]
				tok[out + 2] = mImuK[mOff + 3]
				tok[out + 3] = mImuK[mOff + 4]
				tok[out + 4] = mImuK[mOff + 6]
				tok[out + 5] = mImuK[mOff + 7]

				// ww_i
				computeHalfSkewDeltaR(mImuK, (tSrc * 9 + i) * 9, mImuK, (tPrev * 9 + i) * 9, wwTmp, 0)
				val wwx = wwTmp[0]
				val wwy = wwTmp[1]
				val wwz = wwTmp[2]
				tok[out + 6] = wwx
				tok[out + 7] = wwy
				tok[out + 8] = wwz

				// wb_i = mImuK[t]^T * ww_i
				tok[out + 9] = mImuK[mOff + 0] * wwx + mImuK[mOff + 3] * wwy + mImuK[mOff + 6] * wwz
				tok[out + 10] = mImuK[mOff + 1] * wwx + mImuK[mOff + 4] * wwy + mImuK[mOff + 7] * wwz
				tok[out + 11] = mImuK[mOff + 2] * wwx + mImuK[mOff + 5] * wwy + mImuK[mOff + 8] * wwz

				// grav_i = row 1
				tok[out + 12] = mImuK[mOff + 3]
				tok[out + 13] = mImuK[mOff + 4]
				tok[out + 14] = mImuK[mOff + 5]

				// align_i
				val fx = -mImuK[mOff + 2]
				val fz = -mImuK[mOff + 8]
				tok[out + 15] = fx * hipFwdX + fz * hipFwdZ
				tok[out + 16] = hipFwdZ * fx - hipFwdX * fz
				tok[out + 17] = fx * hmdFwdX + fz * hmdFwdZ
				tok[out + 18] = hmdFwdZ * fx - hmdFwdX * fz
				tok[out + 19] = fx * vHmdX + fz * vHmdZ
				tok[out + 20] = vHmdZ * fx - vHmdX * fz

				// up_diff, iter, hmd_ok
				tok[out + 21] = mImuK[mOff + 4] - hipUpY
				tok[out + 22] = itF
				tok[out + 23] = hmdOk
			}

			// 3 native devices
			for (n in 0 until 3) {
				val mOff = (t * 3 + n) * 9
				val vOff = (t * 3 + n) * 3
				val out = (t * N_SENSORS + 9 + n) * IN_DIM
				tok[out + 0] = mNat[mOff + 0]
				tok[out + 1] = mNat[mOff + 1]
				tok[out + 2] = mNat[mOff + 3]
				tok[out + 3] = mNat[mOff + 4]
				tok[out + 4] = mNat[mOff + 6]
				tok[out + 5] = mNat[mOff + 7]

				tok[out + 6] = wwNat[vOff + 0]
				tok[out + 7] = wwNat[vOff + 1]
				tok[out + 8] = wwNat[vOff + 2]

				val vx = velNat[vOff + 0]
				val vy = velNat[vOff + 1]
				val vz = velNat[vOff + 2]
				tok[out + 9] = vx
				tok[out + 10] = vy
				tok[out + 11] = vz

				tok[out + 12] = mNat[mOff + 3]
				tok[out + 13] = mNat[mOff + 4]
				tok[out + 14] = mNat[mOff + 5]

				val rpx = relPosNat[vOff + 0]
				val rpy = relPosNat[vOff + 1]
				val rpz = relPosNat[vOff + 2]
				tok[out + 15] = rpx
				tok[out + 16] = rpy
				tok[out + 17] = rpz

				tok[out + 18] = rpx * chFwdX + rpz * chFwdZ
				tok[out + 19] = chFwdZ * rpx - chFwdX * rpz
				tok[out + 20] = vx * chFwdX + vz * chFwdZ
				tok[out + 21] = chFwdZ * vx - chFwdX * vz

				tok[out + 22] = itF
				tok[out + 23] = hmdOk
			}
		}
	}

	// Disjoint 0-based 4-token tile buffers (fits cleanly inside 16 x86-64 AVX2 YMM registers with zero spills!)
	private val tileY0 = FloatArray(D_MODEL * 3)
	private val tileY1 = FloatArray(D_MODEL * 3)
	private val tileY2 = FloatArray(D_MODEL * 3)
	private val tileY3 = FloatArray(D_MODEL * 3)

	private fun encodeStem(
		tLen: Int,
		l1: Int,
		l2: Int,
		tok: FloatArray,
		projBuf: FloatArray, // [S, T, D]
		c1Rows: Array<FloatArray>, // [S * L1][D] (0-based disjoint rows -> zero arraycopy!)
		xOut: FloatArray, // [L2, S, D]
	) {
		val y0 = tileY0
		val y1 = tileY1
		val y2 = tileY2
		val y3 = tileY3
		// 1. proj_fc + proj_ln + SiLU in 4-token batches, transposed directly to [S, T, D]
		val totalTs = tLen * N_SENSORS
		var p = 0
		while (p + 3 < totalTs) {
			for (o in 0 until D_MODEL) {
				val b = w[OFF_PROJ_FC_B + o]
				y0[o] = b
				y1[o] = b
				y2[o] = b
				y3[o] = b
			}
			val x0 = p * IN_DIM
			for (ic in 0 until IN_DIM) {
				val v0 = tok[x0 + ic]
				val v1 = tok[x0 + IN_DIM + ic]
				val v2 = tok[x0 + 2 * IN_DIM + ic]
				val v3 = tok[x0 + 3 * IN_DIM + ic]
				val wRow = projFcWT[ic]
				for (oc in 0 until D_MODEL) {
					val wv = wRow[oc]
					y0[oc] += v0 * wv
					y1[oc] += v1 * wv
					y2[oc] += v2 * wv
					y3[oc] += v3 * wv
				}
			}
			writeProjLnSilu(y0, p, tLen, projBuf)
			writeProjLnSilu(y1, p + 1, tLen, projBuf)
			writeProjLnSilu(y2, p + 2, tLen, projBuf)
			writeProjLnSilu(y3, p + 3, tLen, projBuf)
			p += 4
		}
		while (p < totalTs) {
			for (o in 0 until D_MODEL) y0[o] = w[OFF_PROJ_FC_B + o]
			val x0 = p * IN_DIM
			for (ic in 0 until IN_DIM) {
				val v0 = tok[x0 + ic]
				val wRow = projFcWT[ic]
				for (oc in 0 until D_MODEL) y0[oc] += v0 * wRow[oc]
			}
			writeProjLnSilu(y0, p, tLen, projBuf)
			p++
		}

		// 2. tconv1: Conv1d(96, 96, k=7, s=4, p=3) + SiLU
		// Outer m=0..6 pins each 36 KB weight matrix in L1 cache while accumulating directly into disjoint c1Rows!
		val totalC1 = N_SENSORS * l1
		for (idx in 0 until totalC1) {
			System.arraycopy(w, OFF_TCONV1_B, c1Rows[idx], 0, D_MODEL)
		}
		val step4 = 4 * D_MODEL
		for (m in 0 until 7) {
			val wm = tconv1WT[m]
			for (s in 0 until N_SENSORS) {
				val sInBase = s * tLen * D_MODEL
				val sRowBase = s * l1
				var l = 0
				while (l < l1) {
					val ti0 = l * 4 - 3 + m
					val ti3 = (l + 3) * 4 - 3 + m
					if (l + 3 < l1 && ti0 >= 0 && ti3 < tLen) {
						val r0 = c1Rows[sRowBase + l]
						val r1 = c1Rows[sRowBase + l + 1]
						val r2 = c1Rows[sRowBase + l + 2]
						val r3 = c1Rows[sRowBase + l + 3]
						val i0 = sInBase + ti0 * D_MODEL
						val i1 = i0 + step4
						val i2 = i1 + step4
						val i3 = i2 + step4
						for (ic in 0 until D_MODEL) {
							val v0 = projBuf[i0 + ic]
							val v1 = projBuf[i1 + ic]
							val v2 = projBuf[i2 + ic]
							val v3 = projBuf[i3 + ic]
							val wRow = wm[ic]
							for (oc in 0 until D_MODEL) {
								val wv = wRow[oc]
								r0[oc] += v0 * wv
								r1[oc] += v1 * wv
								r2[oc] += v2 * wv
								r3[oc] += v3 * wv
							}
						}
						l += 4
					} else {
						if (ti0 in 0 until tLen) {
							val r0 = c1Rows[sRowBase + l]
							val i0 = sInBase + ti0 * D_MODEL
							for (ic in 0 until D_MODEL) {
								val v0 = projBuf[i0 + ic]
								val wRow = wm[ic]
								for (oc in 0 until D_MODEL) r0[oc] += v0 * wRow[oc]
							}
						}
						l++
					}
				}
			}
		}
		for (idx in 0 until totalC1) {
			val row = c1Rows[idx]
			for (oc in 0 until D_MODEL) row[oc] = silu(row[oc])
		}

		// 3. tconv2: Conv1d(96, 96, k=5, s=2, p=2) + SiLU + sensor_emb -> [L2, S, D]
		for (s in 0 until N_SENSORS) {
			val sRowBase = s * l1
			val embBase = OFF_SENSOR_EMB + s * D_MODEL
			val outStride = N_SENSORS * D_MODEL
			var l = 0
			while (l < l2) {
				val tiFirst = l * 2 - 2
				val tiLast = (l + 3) * 2 - 2 + 4
				if (l + 3 < l2 && tiFirst >= 0 && tiLast < l1) {
					for (oc in 0 until D_MODEL) {
						val b = w[OFF_TCONV2_B + oc]
						y0[oc] = b
						y1[oc] = b
						y2[oc] = b
						y3[oc] = b
					}
					for (m in 0 until 5) {
						val wm = tconv2WT[m]
						val in0 = c1Rows[sRowBase + tiFirst + m]
						val in1 = c1Rows[sRowBase + tiFirst + m + 2]
						val in2 = c1Rows[sRowBase + tiFirst + m + 4]
						val in3 = c1Rows[sRowBase + tiFirst + m + 6]
						for (ic in 0 until D_MODEL) {
							val v0 = in0[ic]
							val v1 = in1[ic]
							val v2 = in2[ic]
							val v3 = in3[ic]
							val wRow = wm[ic]
							for (oc in 0 until D_MODEL) {
								val wv = wRow[oc]
								y0[oc] += v0 * wv
								y1[oc] += v1 * wv
								y2[oc] += v2 * wv
								y3[oc] += v3 * wv
							}
						}
					}
					val o0 = (l * N_SENSORS + s) * D_MODEL
					for (oc in 0 until D_MODEL) {
						val e = w[embBase + oc]
						xOut[o0 + oc] = silu(y0[oc]) + e
						xOut[o0 + outStride + oc] = silu(y1[oc]) + e
						xOut[o0 + 2 * outStride + oc] = silu(y2[oc]) + e
						xOut[o0 + 3 * outStride + oc] = silu(y3[oc]) + e
					}
					l += 4
				} else {
					for (oc in 0 until D_MODEL) y0[oc] = w[OFF_TCONV2_B + oc]
					for (m in 0 until 5) {
						val ti = l * 2 - 2 + m
						if (ti in 0 until l1) {
							val wm = tconv2WT[m]
							val in0 = c1Rows[sRowBase + ti]
							for (ic in 0 until D_MODEL) {
								val v0 = in0[ic]
								val wRow = wm[ic]
								for (oc in 0 until D_MODEL) y0[oc] += v0 * wRow[oc]
							}
						}
					}
					val o0 = (l * N_SENSORS + s) * D_MODEL
					for (oc in 0 until D_MODEL) xOut[o0 + oc] = silu(y0[oc]) + w[embBase + oc]
					l++
				}
			}
		}
	}

	private fun writeProjLnSilu(y: FloatArray, tsIdx: Int, tLen: Int, projBuf: FloatArray) {
		val t = tsIdx / N_SENSORS
		val s = tsIdx - t * N_SENSORS
		var mean = 0f
		for (o in 0 until D_MODEL) mean += y[o]
		mean /= D_MODEL
		var v = 0f
		for (o in 0 until D_MODEL) {
			val d = y[o] - mean
			v += d * d
		}
		val invStd = 1f / sqrt(v / D_MODEL + LN_EPS)
		val dst = (s * tLen + t) * D_MODEL
		for (o in 0 until D_MODEL) {
			projBuf[dst + o] = silu((y[o] - mean) * invStd * w[OFF_PROJ_LN_W + o] + w[OFF_PROJ_LN_B + o])
		}
	}

	/**
	 * 4-token disjoint-accumulator AVX2 GEMM with 0-based row slices `wRow[oc]`.
	 */
	private fun gemmBias4Tokens(
		x: FloatArray,
		matT: Array<FloatArray>,
		biasArr: FloatArray,
		biasOff: Int,
		out: FloatArray,
		nTokens: Int,
		inCols: Int,
		outCols: Int,
		addToOut: Boolean,
	) {
		val y0 = tileY0
		val y1 = tileY1
		val y2 = tileY2
		val y3 = tileY3
		var p = 0
		while (p + 3 < nTokens) {
			val o0 = p * outCols
			val o1 = o0 + outCols
			val o2 = o1 + outCols
			val o3 = o2 + outCols
			if (addToOut) {
				if (biasOff >= 0) {
					for (oc in 0 until outCols) {
						val b = biasArr[biasOff + oc]
						y0[oc] = out[o0 + oc] + b
						y1[oc] = out[o1 + oc] + b
						y2[oc] = out[o2 + oc] + b
						y3[oc] = out[o3 + oc] + b
					}
				} else {
					System.arraycopy(out, o0, y0, 0, outCols)
					System.arraycopy(out, o1, y1, 0, outCols)
					System.arraycopy(out, o2, y2, 0, outCols)
					System.arraycopy(out, o3, y3, 0, outCols)
				}
			} else {
				for (oc in 0 until outCols) {
					val b = biasArr[biasOff + oc]
					y0[oc] = b
					y1[oc] = b
					y2[oc] = b
					y3[oc] = b
				}
			}
			val x0 = p * inCols
			val x1 = x0 + inCols
			val x2 = x1 + inCols
			val x3 = x2 + inCols
			for (ic in 0 until inCols) {
				val v0 = x[x0 + ic]
				val v1 = x[x1 + ic]
				val v2 = x[x2 + ic]
				val v3 = x[x3 + ic]
				val wRow = matT[ic]
				for (oc in 0 until outCols) {
					val wv = wRow[oc]
					y0[oc] += v0 * wv
					y1[oc] += v1 * wv
					y2[oc] += v2 * wv
					y3[oc] += v3 * wv
				}
			}
			System.arraycopy(y0, 0, out, o0, outCols)
			System.arraycopy(y1, 0, out, o1, outCols)
			System.arraycopy(y2, 0, out, o2, outCols)
			System.arraycopy(y3, 0, out, o3, outCols)
			p += 4
		}
		while (p < nTokens) {
			val o0 = p * outCols
			if (addToOut) {
				if (biasOff >= 0) {
					for (oc in 0 until outCols) y0[oc] = out[o0 + oc] + biasArr[biasOff + oc]
				} else {
					System.arraycopy(out, o0, y0, 0, outCols)
				}
			} else {
				for (oc in 0 until outCols) y0[oc] = biasArr[biasOff + oc]
			}
			val x0 = p * inCols
			for (ic in 0 until inCols) {
				val v0 = x[x0 + ic]
				val wRow = matT[ic]
				for (oc in 0 until outCols) y0[oc] += v0 * wRow[oc]
			}
			System.arraycopy(y0, 0, out, o0, outCols)
			p++
		}
	}

	private fun runSpatioTemporalBlock(
		x: FloatArray, // [L, S, D], updated in-place
		lLen: Int,
		blk: BlockOffsets,
		blkT: TransposedBlock,
		dilation: Int,
		normBuf: FloatArray,
		dwBuf: FloatArray,
		qkv: FloatArray,
		attOut: FloatArray,
		attScores: FloatArray,
		ffnMid: FloatArray,
	) {
		val nTok = lLen * N_SENSORS

		// 1. Temporal DW-Sep dilated conv + PW linear + residual
		layerNormLastDim(x, nTok, D_MODEL, blk.tNormW, blk.tNormB, normBuf)
		for (l in 0 until lLen) {
			for (s in 0 until N_SENSORS) {
				val outOff = (l * N_SENSORS + s) * D_MODEL
				for (c in 0 until D_MODEL) {
					var acc = w[blk.tDwB + c]
					val wBase = blk.tDwW + c * 5
					for (m in 0 until 5) {
						val li = l + (m - 2) * dilation
						if (li < 0 || li >= lLen) continue
						acc += w[wBase + m] * normBuf[(li * N_SENSORS + s) * D_MODEL + c]
					}
					dwBuf[outOff + c] = silu(acc)
				}
			}
		}
		gemmBias4Tokens(dwBuf, blkT.tPwWT, w, blk.tPwB, x, nTok, D_MODEL, D_MODEL, addToOut = true)

		// 2. Spatial 4-head self-attention across S=12 sensors at each time step l
		layerNormLastDim(x, nTok, D_MODEL, blk.sNormW, blk.sNormB, normBuf)
		val qkvDim = D_MODEL * 3
		gemmBias4Tokens(normBuf, blkT.sQkvWT, w, blk.sQkvB, qkv, nTok, D_MODEL, qkvDim, addToOut = false)
		val scale = (1.0 / sqrt(HEAD_DIM.toDouble())).toFloat()
		attOut.fill(0f, 0, nTok * D_MODEL)
		for (l in 0 until lLen) {
			val lQkvBase = l * N_SENSORS * qkvDim
			val lAttBase = l * N_SENSORS * D_MODEL
			for (h in 0 until N_HEADS) {
				val hOff = h * HEAD_DIM
				for (si in 0 until N_SENSORS) {
					val qOff = lQkvBase + si * qkvDim + hOff
					var maxSc = Float.NEGATIVE_INFINITY
					for (sj in 0 until N_SENSORS) {
						val kOff = lQkvBase + sj * qkvDim + D_MODEL + hOff
						var dot = 0f
						for (d in 0 until HEAD_DIM) {
							dot += qkv[qOff + d] * qkv[kOff + d]
						}
						val sc = dot * scale
						attScores[sj] = sc
						if (sc > maxSc) maxSc = sc
					}
					var sumExp = 0f
					for (sj in 0 until N_SENSORS) {
						val e = fastExp(attScores[sj] - maxSc)
						attScores[sj] = e
						sumExp += e
					}
					val invSum = 1f / sumExp
					val outBase = lAttBase + si * D_MODEL + hOff
					for (sj in 0 until N_SENSORS) {
						val aw = attScores[sj] * invSum
						val vOff = lQkvBase + sj * qkvDim + D_MODEL * 2 + hOff
						for (d in 0 until HEAD_DIM) {
							attOut[outBase + d] += aw * qkv[vOff + d]
						}
					}
				}
			}
		}
		gemmBias4Tokens(attOut, blkT.sOutWT, w, blk.sOutB, x, nTok, D_MODEL, D_MODEL, addToOut = true)

		// 3. FFN: LN -> Linear(96->192) -> SiLU -> Linear(192->96) + residual
		layerNormLastDim(x, nTok, D_MODEL, blk.fNormW, blk.fNormB, normBuf)
		val ffnDim = D_MODEL * 2
		gemmBias4Tokens(normBuf, blkT.fFc1WT, w, blk.fFc1B, ffnMid, nTok, D_MODEL, ffnDim, addToOut = false)
		for (i in 0 until nTok * ffnDim) ffnMid[i] = silu(ffnMid[i])
		gemmBias4Tokens(ffnMid, blkT.fFc2WT, w, blk.fFc2B, x, nTok, ffnDim, D_MODEL, addToOut = true)
	}

	private fun poolAndDecode(
		x: FloatArray, // [L, S, D]
		lLen: Int,
		poolW: FloatArray,
		pooled: FloatArray, // [S, D]
		relOut: FloatArray, // [8, 3]
		roomOut: FloatArray, // [3]
	) {
		val attMean = attMeanWs
		val invL = 1f / lLen
		for (s in 0 until N_SENSORS) {
			var maxScore = Float.NEGATIVE_INFINITY
			for (l in 0 until lLen) {
				val off = (l * N_SENSORS + s) * D_MODEL
				var sc = w[OFF_POOL_SCORE_B]
				for (d in 0 until D_MODEL) {
					sc += w[OFF_POOL_SCORE_W + d] * x[off + d]
				}
				poolW[l] = sc
				if (sc > maxScore) maxScore = sc
			}
			var sumExp = 0f
			for (l in 0 until lLen) {
				val e = exp((poolW[l] - maxScore).toDouble()).toFloat()
				poolW[l] = e
				sumExp += e
			}
			val invSum = 1f / sumExp
			attMean.fill(0f)
			for (l in 0 until lLen) {
				val aw = poolW[l] * invSum
				val off = (l * N_SENSORS + s) * D_MODEL
				for (d in 0 until D_MODEL) {
					val v = x[off + d]
					attMean[d] += aw * v
					attMean[D_MODEL + d] += invL * v
				}
			}
			val pOff = s * D_MODEL
			for (o in 0 until D_MODEL) {
				var acc = w[OFF_POOL_PROJ_B + o]
				val wRow = OFF_POOL_PROJ_W + o * (D_MODEL * 2)
				for (k in 0 until D_MODEL * 2) {
					acc += w[wRow + k] * attMean[k]
				}
				pooled[pOff + o] = silu(acc)
			}
		}

		// rel_fc1 + SiLU + rel_fc2 for sensors 1..8 concatenated with hip(0)
		val hRel = hRelWs
		for (j in 0 until 8) {
			val sOff = (j + 1) * D_MODEL
			for (o in 0 until D_MODEL) {
				var acc = w[OFF_REL_FC1_B + o]
				val wRow = OFF_REL_FC1_W + o * (D_MODEL * 2)
				for (k in 0 until D_MODEL) {
					acc += w[wRow + k] * pooled[sOff + k]
				}
				val wRow2 = wRow + D_MODEL
				for (k in 0 until D_MODEL) {
					acc += w[wRow2 + k] * pooled[k]
				}
				hRel[o] = silu(acc)
			}
			for (o in 0 until 3) {
				var acc = w[OFF_REL_FC2_B + o]
				val wRow = OFF_REL_FC2_W + o * D_MODEL
				for (k in 0 until D_MODEL) {
					acc += w[wRow + k] * hRel[k]
				}
				relOut[j * 3 + o] = acc
			}
		}

		// room_fc1 (768 -> 192) + SiLU + room_fc2 (192 -> 3)
		val roomInDim = ROOM_IDX.size * D_MODEL
		val roomH = roomHWs
		for (o in 0 until D_MODEL * 2) {
			var acc = w[OFF_ROOM_FC1_B + o]
			val wRow = OFF_ROOM_FC1_W + o * roomInDim
			for (ri in ROOM_IDX.indices) {
				val pOff = ROOM_IDX[ri] * D_MODEL
				val wChunk = wRow + ri * D_MODEL
				for (k in 0 until D_MODEL) {
					acc += w[wChunk + k] * pooled[pOff + k]
				}
			}
			roomH[o] = silu(acc)
		}
		for (o in 0 until 3) {
			var acc = w[OFF_ROOM_FC2_B + o]
			val wRow = OFF_ROOM_FC2_W + o * (D_MODEL * 2)
			for (k in 0 until D_MODEL * 2) {
				acc += w[wRow + k] * roomH[k]
			}
			roomOut[o] = acc
		}
	}

	private fun layerNormLastDim(src: FloatArray, nRows: Int, dim: Int, wOff: Int, bOff: Int, dst: FloatArray) {
		for (r in 0 until nRows) {
			val base = r * dim
			var mean = 0f
			for (i in 0 until dim) mean += src[base + i]
			mean /= dim
			var v = 0f
			for (i in 0 until dim) {
				val d = src[base + i] - mean
				v += d * d
			}
			val invStd = 1f / sqrt(v / dim + LN_EPS)
			for (i in 0 until dim) {
				dst[base + i] = (src[base + i] - mean) * invStd * w[wOff + i] + w[bOff + i]
			}
		}
	}

	private fun layerNormSiluLastDim(src: FloatArray, nRows: Int, dim: Int, wOff: Int, bOff: Int, dst: FloatArray) {
		for (r in 0 until nRows) {
			val base = r * dim
			var mean = 0f
			for (i in 0 until dim) mean += src[base + i]
			mean /= dim
			var v = 0f
			for (i in 0 until dim) {
				val d = src[base + i] - mean
				v += d * d
			}
			val invStd = 1f / sqrt(v / dim + LN_EPS)
			for (i in 0 until dim) {
				dst[base + i] = silu((src[base + i] - mean) * invStd * w[wOff + i] + w[bOff + i])
			}
		}
	}

	/**
	 * Pure float32 Cody-Waite range-reduced exp (max relative error < 2e-7 on [-80, 80],
	 * zero Double conversions, zero Math.floor calls, fully JIT-inlinable).
	 */
	private fun fastExp(xIn: Float): Float {
		val x = xIn.coerceIn(-80f, 80f)
		val k = (x * 1.4426950408889634f + 126.5f).toInt() - 126
		val r = x - k.toFloat() * 0.6931471805599453f
		val p = 1f + r * (1f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))))
		val scale = Float.fromBits((k + 127) shl 23)
		return scale * p
	}

	private fun silu(x: Float): Float = x / (1f + fastExp(-x))

	private fun quatToMat3(x: Float, y: Float, z: Float, wq: Float, out: FloatArray, off: Int) {
		val n = sqrt((x * x + y * y + z * z + wq * wq).toDouble()).toFloat()
		val inv = if (n > 1e-8f) 1f / n else 1f
		val qx = x * inv
		val qy = y * inv
		val qz = z * inv
		val qw = wq * inv
		val xx = qx * qx
		val yy = qy * qy
		val zz = qz * qz
		val xy = qx * qy
		val xz = qx * qz
		val yz = qy * qz
		val xw = qx * qw
		val yw = qy * qw
		val zw = qz * qw
		out[off + 0] = 1f - 2f * (yy + zz)
		out[off + 1] = 2f * (xy - zw)
		out[off + 2] = 2f * (xz + yw)
		out[off + 3] = 2f * (xy + zw)
		out[off + 4] = 1f - 2f * (xx + zz)
		out[off + 5] = 2f * (yz - xw)
		out[off + 6] = 2f * (xz - yw)
		out[off + 7] = 2f * (yz + xw)
		out[off + 8] = 1f - 2f * (xx + yy)
	}

	private fun computeHalfSkewDeltaR(
		mCur: FloatArray,
		curOff: Int,
		mPrev: FloatArray,
		prevOff: Int,
		out: FloatArray,
		outOff: Int,
	) {
		// dR = mCur * mPrev^T
		val c00 = mCur[curOff + 0]
		val c01 = mCur[curOff + 1]
		val c02 = mCur[curOff + 2]
		val c10 = mCur[curOff + 3]
		val c11 = mCur[curOff + 4]
		val c12 = mCur[curOff + 5]
		val c20 = mCur[curOff + 6]
		val c21 = mCur[curOff + 7]
		val c22 = mCur[curOff + 8]

		val p00 = mPrev[prevOff + 0]
		val p01 = mPrev[prevOff + 1]
		val p02 = mPrev[prevOff + 2]
		val p10 = mPrev[prevOff + 3]
		val p11 = mPrev[prevOff + 4]
		val p12 = mPrev[prevOff + 5]
		val p20 = mPrev[prevOff + 6]
		val p21 = mPrev[prevOff + 7]
		val p22 = mPrev[prevOff + 8]

		val d01 = c00 * p10 + c01 * p11 + c02 * p12
		val d02 = c00 * p20 + c01 * p21 + c02 * p22
		val d10 = c10 * p00 + c11 * p01 + c12 * p02
		val d12 = c10 * p20 + c11 * p21 + c12 * p22
		val d20 = c20 * p00 + c21 * p01 + c22 * p02
		val d21 = c20 * p10 + c21 * p11 + c22 * p12

		out[outOff + 0] = 0.5f * (d21 - d12)
		out[outOff + 1] = 0.5f * (d02 - d20)
		out[outOff + 2] = 0.5f * (d10 - d01)
	}
}

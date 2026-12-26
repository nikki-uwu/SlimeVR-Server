package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.IkMath
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.io.File
import java.lang.ref.SoftReference
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Shared buffered `.slimebin` reader and SoftReference in-memory cache for JUnit tests.
 * Eliminates redundant per-record `RandomAccessFile.seek` syscalls and multi-hundred-MB
 * `File.readBytes()` allocations while keeping per-slice physics bit-exact.
 */
object SlimebinTestCache {
	const val HEADER_BYTES = 32L
	const val REC_BYTES = 776
	private const val CHUNK_RECORDS = 256
	private const val WIN_HIGHRATE_FALLBACK = "E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate"
	private const val LINUX_HIGHRATE_FALLBACK = "/home/nikki/Inverse Kinematic Heading Recovery/sessions_highrate"
	private const val WIN_USERS_FALLBACK = "E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_users"
	private const val LINUX_USERS_FALLBACK = "/home/nikki/Inverse Kinematic Heading Recovery/sessions_users"
	private const val LINUX_SHARK_VIEW_USERS_FALLBACK = "/home/nikki/Inverse Kinematic Heading Recovery/to_delete/kotlin_v34_port/shark_view/sessions_users"

	fun resolveHighrateDir(): File {
		System.getProperty("shark.sessionsDir")?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
			val d = File(raw)
			if (d.isDirectory) return d
		}
		val candidates = ArrayList<File>()
		var cur: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
		for (depth in 0 until 8) {
			if (cur == null) break
			candidates.add(File(cur, "sessions_highrate"))
			candidates.add(File(cur, "Inverse Kinematic Heading Recovery/sessions_highrate"))
			cur = cur.parentFile
		}
		candidates.add(File(WIN_HIGHRATE_FALLBACK))
		candidates.add(File(LINUX_HIGHRATE_FALLBACK))
		return candidates.firstOrNull { it.isDirectory } ?: File(WIN_HIGHRATE_FALLBACK)
	}

	fun resolveHighrateFile(fileName: String): File = File(resolveHighrateDir(), fileName)

	fun resolveUserFile(relPath: String): File {
		System.getProperty("shark.userSessionsDir")?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
			val f = File(File(raw), relPath)
			if (f.isFile) return f
		}
		val dirs = ArrayList<File>()
		var cur: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
		for (depth in 0 until 8) {
			if (cur == null) break
			dirs.add(File(cur, "sessions_users"))
			dirs.add(File(cur, "Inverse Kinematic Heading Recovery/sessions_users"))
			dirs.add(File(cur, "shark_view/sessions_users"))
			dirs.add(File(cur, "to_delete/kotlin_v34_port/shark_view/sessions_users"))
			cur = cur.parentFile
		}
		dirs.add(File(WIN_USERS_FALLBACK))
		dirs.add(File(LINUX_USERS_FALLBACK))
		dirs.add(File(LINUX_SHARK_VIEW_USERS_FALLBACK))
		for (dir in dirs) {
			val f = File(dir, relPath)
			if (f.isFile) return f
		}
		return File(File(WIN_USERS_FALLBACK), relPath)
	}

	class SlimebinSlice(
		val windowStartS: Double,
		val windowEndS: Double,
		val t: DoubleArray,
		val flags: IntArray,
		val rc: IntArray,
		val pHmd: Array<Vector3>,
		val qHmd: Array<Quaternion>,
		val hmdAgeMs: FloatArray,
		val leftAgeMs: FloatArray,
		val rightAgeMs: FloatArray,
		val pLHand: Array<Vector3>,
		val qLHand: Array<Quaternion>,
		val pRHand: Array<Vector3>,
		val qRHand: Array<Quaternion>,
		val qRawFlat: Array<FloatArray>,
		val qAdjFlat: Array<FloatArray>,
		val aRawFlat: Array<FloatArray>,
		val ageMsFlat: Array<FloatArray>,
	) {
		val rAdjAll: Array<DoubleArray> by lazy(LazyThreadSafetyMode.PUBLICATION) {
			Array(t.size) { k ->
				val ra = DoubleArray(81)
				val qa = qAdjFlat[k]
				for (j in 0 until 9) {
					val o = j * 4
					IkMath.quatToMat3(
						Quaternion(qa[o + 3], qa[o + 0], qa[o + 1], qa[o + 2]).unit(),
						ra,
						j * 9,
					)
				}
				ra
			}
		}

		val aWorldAll: Array<DoubleArray> by lazy(LazyThreadSafetyMode.PUBLICATION) {
			computeWorldAccel(rc, qRawFlat, rAdjAll, aRawFlat)
		}
	}

	private data class SliceKey(
		val path: String,
		val fileLength: Long,
		val lastModified: Long,
		val tStartBits: Long,
		val tEndBits: Long,
		val stride: Int,
		val minStepBits: Long,
	)

	private const val MAX_CACHED_RECORDS = 180_000

	private val cacheLock = Any()
	private val cache = LinkedHashMap<SliceKey, SoftReference<SlimebinSlice>>(32, 0.75f, true)

	fun clear() {
		synchronized(cacheLock) {
			cache.clear()
		}
	}

	private fun putCached(key: SliceKey, slice: SlimebinSlice) {
		synchronized(cacheLock) {
			cache[key] = SoftReference(slice)
			var total = 0L
			val cleanIt = cache.entries.iterator()
			while (cleanIt.hasNext()) {
				val s = cleanIt.next().value.get()
				if (s == null) {
					cleanIt.remove()
				} else {
					total += s.t.size.toLong()
				}
			}
			val evictIt = cache.entries.iterator()
			while (total > MAX_CACHED_RECORDS && cache.size > 1 && evictIt.hasNext()) {
				val entry = evictIt.next()
				if (entry.key == key) continue
				total -= entry.value.get()?.t?.size?.toLong() ?: 0L
				evictIt.remove()
			}
		}
	}

	fun loadSlice(
		file: File,
		tStartS: Double = 0.0,
		tEndS: Double = Double.POSITIVE_INFINITY,
		stride: Int = 1,
		minStepS: Double = 0.0,
	): SlimebinSlice {
		val effStride = max(1, stride)
		val effMinStep = if (minStepS > 0.0) minStepS else 0.0
		val canon = runCatching { file.canonicalPath }.getOrElse { file.absolutePath }
		val fileLen = file.length()
		val lastMod = file.lastModified()
		val key = SliceKey(
			path = canon,
			fileLength = fileLen,
			lastModified = lastMod,
			tStartBits = java.lang.Double.doubleToRawLongBits(tStartS),
			tEndBits = java.lang.Double.doubleToRawLongBits(tEndS),
			stride = effStride,
			minStepBits = java.lang.Double.doubleToRawLongBits(effMinStep),
		)

		val zeroBits = java.lang.Double.doubleToRawLongBits(0.0)
		var coveringSrc: SlimebinSlice? = null
		synchronized(cacheLock) {
			cache[key]?.get()?.let { return it }
			// Reuse any covering stride-1 full-rate slice already cached in RAM instead of hitting disk.
			for ((k, ref) in cache) {
				if (k.path == canon &&
					k.fileLength == fileLen &&
					k.lastModified == lastMod &&
					k.stride == 1 &&
					k.minStepBits == zeroBits
				) {
					val src = ref.get() ?: continue
					val sameStart = src.windowStartS == tStartS || (src.windowStartS <= 0.0 && tStartS <= 0.0)
					val covers = (src.windowStartS <= tStartS && src.windowEndS >= tEndS) ||
						(src.windowStartS <= tStartS && src.t.isNotEmpty() && src.t.last() >= tEndS)
					if (covers && (effStride == 1 || effMinStep > 0.0 || sameStart)) {
						coveringSrc = src
						break
					}
				}
			}
		}
		coveringSrc?.let { src ->
			val sub = sliceFromCached(src, tStartS, tEndS, effStride, effMinStep)
			putCached(key, sub)
			return sub
		}

		val loaded = readSliceBuffered(file, tStartS, tEndS, effStride, effMinStep)
		putCached(key, loaded)
		return loaded
	}

	private fun sliceFromCached(
		src: SlimebinSlice,
		tStartS: Double,
		tEndS: Double,
		stride: Int,
		minStepS: Double,
	): SlimebinSlice {
		val nSrc = src.t.size
		if (nSrc == 0) return src
		val i0 = if (tStartS <= src.windowStartS) {
			0
		} else {
			var lo = 0
			var hi = nSrc
			while (lo < hi) {
				val mid = (lo + hi) ushr 1
				if (src.t[mid] < tStartS) lo = mid + 1 else hi = mid
			}
			lo.coerceIn(0, nSrc - 1)
		}
		val i1 = if (!tEndS.isFinite() || tEndS >= src.windowEndS) {
			nSrc
		} else {
			var lo = i0
			var hi = nSrc
			while (lo < hi) {
				val mid = (lo + hi) ushr 1
				if (src.t[mid] < tEndS) lo = mid + 1 else hi = mid
			}
			lo.coerceIn(i0 + 1, nSrc)
		}

		val keep = ArrayList<Int>(max(16, (i1 - i0 + stride - 1) / stride))
		var nextTarget = -1e9
		var idx = i0
		while (idx < i1) {
			val ts = src.t[idx]
			if (minStepS <= 0.0 || ts >= nextTarget) {
				keep.add(idx)
				if (minStepS > 0.0) nextTarget = ts + minStepS
			}
			idx += stride
		}
		val n = keep.size
		return SlimebinSlice(
			windowStartS = tStartS,
			windowEndS = tEndS,
			t = DoubleArray(n) { src.t[keep[it]] },
			flags = IntArray(n) { src.flags[keep[it]] },
			rc = IntArray(n) { src.rc[keep[it]] },
			pHmd = Array(n) { src.pHmd[keep[it]] },
			qHmd = Array(n) { src.qHmd[keep[it]] },
			hmdAgeMs = FloatArray(n) { src.hmdAgeMs[keep[it]] },
			leftAgeMs = FloatArray(n) { src.leftAgeMs[keep[it]] },
			rightAgeMs = FloatArray(n) { src.rightAgeMs[keep[it]] },
			pLHand = Array(n) { src.pLHand[keep[it]] },
			qLHand = Array(n) { src.qLHand[keep[it]] },
			pRHand = Array(n) { src.pRHand[keep[it]] },
			qRHand = Array(n) { src.qRHand[keep[it]] },
			qRawFlat = Array(n) { src.qRawFlat[keep[it]] },
			qAdjFlat = Array(n) { src.qAdjFlat[keep[it]] },
			aRawFlat = Array(n) { src.aRawFlat[keep[it]] },
			ageMsFlat = Array(n) { src.ageMsFlat[keep[it]] },
		)
	}

	private fun readSliceBuffered(
		file: File,
		tStartS: Double,
		tEndS: Double,
		stride: Int,
		minStepS: Double,
	): SlimebinSlice {
		FileChannel.open(file.toPath(), StandardOpenOption.READ).use { ch ->
			val fileLen = ch.size()
			val nTotal = ((fileLen - HEADER_BYTES) / REC_BYTES).toInt()
			if (nTotal <= 0) {
				return SlimebinSlice(
					windowStartS = tStartS,
					windowEndS = tEndS,
					t = DoubleArray(0),
					flags = IntArray(0),
					rc = IntArray(0),
					pHmd = emptyArray(),
					qHmd = emptyArray(),
					hmdAgeMs = FloatArray(0),
					leftAgeMs = FloatArray(0),
					rightAgeMs = FloatArray(0),
					pLHand = emptyArray(),
					qLHand = emptyArray(),
					pRHand = emptyArray(),
					qRHand = emptyArray(),
					qRawFlat = emptyArray(),
					qAdjFlat = emptyArray(),
					aRawFlat = emptyArray(),
					ageMsFlat = emptyArray(),
				)
			}

			val tsBb = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)

			fun readTsNs(recIdx: Int): Long {
				tsBb.clear()
				var off = HEADER_BYTES + recIdx.toLong() * REC_BYTES
				while (tsBb.hasRemaining()) {
					val r = ch.read(tsBb, off)
					if (r <= 0) break
					off += r
				}
				return tsBb.getLong(0)
			}

			val t0Ns = readTsNs(0)

			fun lowerBound(targetNs: Long): Int {
				var lo = 0
				var hi = nTotal
				while (lo < hi) {
					val mid = (lo + hi) ushr 1
					if (readTsNs(mid) < targetNs) lo = mid + 1 else hi = mid
				}
				return lo
			}

			val i0 = if (tStartS <= 0.0) {
				0
			} else {
				lowerBound(t0Ns + (tStartS * 1e9).toLong()).coerceIn(0, nTotal - 1)
			}
			val i1 = if (!tEndS.isFinite()) {
				nTotal
			} else {
				lowerBound(t0Ns + (tEndS * 1e9).toLong()).coerceIn(i0 + 1, nTotal)
			}

			val estCount = max(16, ((i1 - i0) + stride - 1) / stride)
			val tList = ArrayList<Double>(estCount)
			val flagsList = ArrayList<Int>(estCount)
			val rcList = ArrayList<Int>(estCount)
			val phList = ArrayList<Vector3>(estCount)
			val qhList = ArrayList<Quaternion>(estCount)
			val hmdAgeList = ArrayList<Float>(estCount)
			val leftAges = ArrayList<Float>(estCount)
			val rightAges = ArrayList<Float>(estCount)
			val plhList = ArrayList<Vector3>(estCount)
			val qlhList = ArrayList<Quaternion>(estCount)
			val prhList = ArrayList<Vector3>(estCount)
			val qrhList = ArrayList<Quaternion>(estCount)
			val qRawList = ArrayList<FloatArray>(estCount)
			val qAdjList = ArrayList<FloatArray>(estCount)
			val aRawList = ArrayList<FloatArray>(estCount)
			val ageMsList = ArrayList<FloatArray>(estCount)

			val chunkBytes = CHUNK_RECORDS * REC_BYTES
			val chunkBb = ByteBuffer.allocate(chunkBytes).order(ByteOrder.LITTLE_ENDIAN)

			var nextTarget = -1e9
			var idx = i0
			var chunkStartIdx = -1
			var chunkEndIdx = -1

			while (idx < i1) {
				if (idx >= chunkEndIdx) {
					val recCount = minOf(CHUNK_RECORDS, i1 - idx)
					val bytesToRead = recCount * REC_BYTES
					chunkBb.clear()
					chunkBb.limit(bytesToRead)
					var fileOff = HEADER_BYTES + idx.toLong() * REC_BYTES
					while (chunkBb.hasRemaining()) {
						val r = ch.read(chunkBb, fileOff)
						if (r <= 0) break
						fileOff += r
					}
					chunkStartIdx = idx
					chunkEndIdx = idx + (chunkBb.position() / REC_BYTES)
					if (chunkEndIdx <= idx) break
				}

				val base = (idx - chunkStartIdx) * REC_BYTES
				val tsSec = (chunkBb.getLong(base) - t0Ns) * 1e-9
				if (minStepS > 0.0 && tsSec < nextTarget) {
					idx += stride
					continue
				}
				if (minStepS > 0.0) {
					nextTarget = tsSec + minStepS
				}

				tList.add(tsSec)
				flagsList.add(chunkBb.getInt(base + 16))
				rcList.add(chunkBb.getInt(base + 20))
				phList.add(Vector3(chunkBb.getFloat(base + 24), chunkBb.getFloat(base + 28), chunkBb.getFloat(base + 32)))
				qhList.add(Quaternion(chunkBb.getFloat(base + 48), chunkBb.getFloat(base + 36), chunkBb.getFloat(base + 40), chunkBb.getFloat(base + 44)).unit())
				hmdAgeList.add(chunkBb.getFloat(base + 52))
				leftAges.add(chunkBb.getFloat(base + 84))
				rightAges.add(chunkBb.getFloat(base + 116))
				plhList.add(Vector3(chunkBb.getFloat(base + 56), chunkBb.getFloat(base + 60), chunkBb.getFloat(base + 64)))
				qlhList.add(Quaternion(chunkBb.getFloat(base + 80), chunkBb.getFloat(base + 68), chunkBb.getFloat(base + 72), chunkBb.getFloat(base + 76)).unit())
				prhList.add(Vector3(chunkBb.getFloat(base + 88), chunkBb.getFloat(base + 92), chunkBb.getFloat(base + 96)))
				qrhList.add(Quaternion(chunkBb.getFloat(base + 112), chunkBb.getFloat(base + 100), chunkBb.getFloat(base + 104), chunkBb.getFloat(base + 108)).unit())

				val qr = FloatArray(36)
				val qa = FloatArray(36)
				val ar = FloatArray(27)
				val ages = FloatArray(9)
				for (j in 0 until 9) {
					val o = base + 120 + j * 48
					qr[j * 4 + 0] = chunkBb.getFloat(o + 0)
					qr[j * 4 + 1] = chunkBb.getFloat(o + 4)
					qr[j * 4 + 2] = chunkBb.getFloat(o + 8)
					qr[j * 4 + 3] = chunkBb.getFloat(o + 12)
					qa[j * 4 + 0] = chunkBb.getFloat(o + 16)
					qa[j * 4 + 1] = chunkBb.getFloat(o + 20)
					qa[j * 4 + 2] = chunkBb.getFloat(o + 24)
					qa[j * 4 + 3] = chunkBb.getFloat(o + 28)
					ar[j * 3 + 0] = chunkBb.getFloat(o + 32)
					ar[j * 3 + 1] = chunkBb.getFloat(o + 36)
					ar[j * 3 + 2] = chunkBb.getFloat(o + 40)
					ages[j] = chunkBb.getFloat(o + 44)
				}
				qRawList.add(qr)
				qAdjList.add(qa)
				aRawList.add(ar)
				ageMsList.add(ages)
				idx += stride
			}

			return SlimebinSlice(
				windowStartS = tStartS,
				windowEndS = tEndS,
				t = tList.toDoubleArray(),
				flags = flagsList.toIntArray(),
				rc = rcList.toIntArray(),
				pHmd = phList.toTypedArray(),
				qHmd = qhList.toTypedArray(),
				hmdAgeMs = hmdAgeList.toFloatArray(),
				leftAgeMs = leftAges.toFloatArray(),
				rightAgeMs = rightAges.toFloatArray(),
				pLHand = plhList.toTypedArray(),
				qLHand = qlhList.toTypedArray(),
				pRHand = prhList.toTypedArray(),
				qRHand = qrhList.toTypedArray(),
				qRawFlat = qRawList.toTypedArray(),
				qAdjFlat = qAdjList.toTypedArray(),
				aRawFlat = aRawList.toTypedArray(),
				ageMsFlat = ageMsList.toTypedArray(),
			)
		}
	}

	private fun computeWorldAccel(
		rc: IntArray,
		qRawFlat: Array<FloatArray>,
		rAdjAll: Array<DoubleArray>,
		aRawFlat: Array<FloatArray>,
	): Array<DoubleArray> {
		val n = rc.size
		val aWorldAll = Array(n) { DoubleArray(27) }
		val rRawAll = Array(n) { k ->
			val rr = DoubleArray(81)
			val qr = qRawFlat[k]
			for (j in 0 until 9) {
				val o = j * 4
				IkMath.quatToMat3(
					Quaternion(qr[o + 3], qr[o + 0], qr[o + 1], qr[o + 2]).unit(),
					rr,
					j * 9,
				)
			}
			rr
		}
		for (segRc in rc.distinct()) {
			val ix = rc.indices.filter { rc[it] == segRc }
			if (ix.size < 10) continue
			for (j in 0 until 9) {
				var cNum = 0.0
				var sNum = 0.0
				for (m in 1 until ix.size) {
					val rr0 = rRawAll[ix[m - 1]]
					val rr1 = rRawAll[ix[m]]
					val ra0 = rAdjAll[ix[m - 1]]
					val ra1 = rAdjAll[ix[m]]
					val o = j * 9
					val wrx = 0.5 * ((rr1[o + 6] * rr0[o + 3] + rr1[o + 7] * rr0[o + 4] + rr1[o + 8] * rr0[o + 5]) - (rr1[o + 3] * rr0[o + 6] + rr1[o + 4] * rr0[o + 7] + rr1[o + 5] * rr0[o + 8]))
					val wrz = 0.5 * ((rr1[o + 3] * rr0[o + 0] + rr1[o + 4] * rr0[o + 1] + rr1[o + 5] * rr0[o + 2]) - (rr1[o + 0] * rr0[o + 3] + rr1[o + 1] * rr0[o + 4] + rr1[o + 2] * rr0[o + 5]))
					val wax = 0.5 * ((ra1[o + 6] * ra0[o + 3] + ra1[o + 7] * ra0[o + 4] + ra1[o + 8] * ra0[o + 5]) - (ra1[o + 3] * ra0[o + 6] + ra1[o + 4] * ra0[o + 7] + ra1[o + 5] * ra0[o + 8]))
					val waz = 0.5 * ((ra1[o + 3] * ra0[o + 0] + ra1[o + 4] * ra0[o + 1] + ra1[o + 5] * ra0[o + 2]) - (ra1[o + 0] * ra0[o + 3] + ra1[o + 1] * ra0[o + 4] + ra1[o + 2] * ra0[o + 5]))
					cNum += wrx * wax + wrz * waz
					sNum += wrz * wax - wrx * waz
				}
				val psi = atan2(sNum, cNum)
				val cp = cos(psi)
				val sp = sin(psi)
				for (k in ix) {
					val ar = aRawFlat[k]
					val ax = ar[j * 3 + 0].toDouble()
					val ay = ar[j * 3 + 1].toDouble()
					val az = ar[j * 3 + 2].toDouble()
					aWorldAll[k][j * 3 + 0] = cp * ax + sp * az
					aWorldAll[k][j * 3 + 1] = ay
					aWorldAll[k][j * 3 + 2] = -sp * ax + cp * az
				}
			}
		}
		return aWorldAll
	}
}

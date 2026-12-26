package dev.slimevr.tracking.processor.ik

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Zero-dependency reader for frozen Python v3.4 golden fixtures dumped under
 * `to_delete/kotlin_v34_port/golden/<case_id>/` (`manifest.txt`, `arrays.idx`, `arrays.bin`).
 */
internal class CalibV34GoldenCase(val caseDir: File) {

	data class ArrayMeta(
		val name: String,
		val dtype: String,
		val byteOffset: Long,
		val shape: IntArray,
	) {
		val count: Int
			get() {
				var c = 1
				for (d in shape) c *= d
				return c
			}
	}

	val manifest: Map<String, String>
	val arrays: Map<String, ArrayMeta>
	private val binFile: File = File(caseDir, "arrays.bin")

	init {
		require(caseDir.isDirectory) { "Missing golden case dir: ${caseDir.absolutePath}" }
		val m = LinkedHashMap<String, String>()
		val mf = File(caseDir, "manifest.txt")
		if (mf.isFile) {
			for (line in mf.readLines(Charsets.UTF_8)) {
				val t = line.trim()
				if (t.isEmpty() || t.startsWith("#")) continue
				val eq = t.indexOf('=')
				if (eq > 0) {
					m[t.substring(0, eq).trim()] = t.substring(eq + 1).trim()
				}
			}
		}
		manifest = m

		val a = LinkedHashMap<String, ArrayMeta>()
		val idxFile = File(caseDir, "arrays.idx")
		if (idxFile.isFile) {
			for (line in idxFile.readLines(Charsets.UTF_8)) {
				val t = line.trim()
				if (t.isEmpty() || t.startsWith("#")) continue
				val parts = t.split(Regex("\\s+"))
				if (parts.size >= 4) {
					val shape = parts[3].split(",").filter { it.isNotEmpty() }.map { it.toInt() }.toIntArray()
					a[parts[0]] = ArrayMeta(parts[0], parts[1], parts[2].toLong(), shape)
				}
			}
		}
		arrays = a
	}

	fun str(key: String): String = manifest[key] ?: error("Missing manifest key '$key' in ${caseDir.name}")
	fun strOrNull(key: String): String? = manifest[key]
	fun dbl(key: String): Double = str(key).toDouble()
	fun int(key: String): Int = str(key).toInt()
	fun bool(key: String): Boolean = str(key).equals("true", ignoreCase = true) || str(key) == "1"

	fun dblList(key: String): DoubleArray {
		val s = str(key).trim()
		if (s.isEmpty() || s == "[]") return DoubleArray(0)
		return s.removePrefix("[").removeSuffix("]")
			.split(",")
			.map { it.trim() }
			.filter { it.isNotEmpty() }
			.map { it.toDouble() }
			.toDoubleArray()
	}

	fun hasArray(name: String): Boolean = arrays.containsKey(name)

	fun readF64(name: String): DoubleArray {
		val meta = arrays[name] ?: error("Missing array '$name' in ${caseDir.name}")
		require(meta.dtype == "f64") { "Expected f64 for $name, got ${meta.dtype}" }
		val n = meta.count
		val bytes = ByteArray(n * 8)
		RandomAccessFile(binFile, "r").use { raf ->
			raf.seek(meta.byteOffset)
			raf.readFully(bytes)
		}
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		return DoubleArray(n) { bb.getDouble(it * 8) }
	}

	fun readI32(name: String): IntArray {
		val meta = arrays[name] ?: error("Missing array '$name' in ${caseDir.name}")
		require(meta.dtype == "i32") { "Expected i32 for $name, got ${meta.dtype}" }
		val n = meta.count
		val bytes = ByteArray(n * 4)
		RandomAccessFile(binFile, "r").use { raf ->
			raf.seek(meta.byteOffset)
			raf.readFully(bytes)
		}
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		return IntArray(n) { bb.getInt(it * 4) }
	}

	fun readBool(name: String): BooleanArray {
		val meta = arrays[name] ?: error("Missing array '$name' in ${caseDir.name}")
		require(meta.dtype == "u8") { "Expected u8 for $name, got ${meta.dtype}" }
		val n = meta.count
		val bytes = ByteArray(n)
		RandomAccessFile(binFile, "r").use { raf ->
			raf.seek(meta.byteOffset)
			raf.readFully(bytes)
		}
		return BooleanArray(n) { bytes[it].toInt() != 0 }
	}

	fun resolveSlimebinFile(key: String = "input.slimebin_path"): File {
		val raw = str(key)
		val direct = File(raw)
		if (direct.isFile) return direct
		val norm = raw.replace('\\', '/')
		val marker = "Inverse Kinematic Heading Recovery/"
		val idx = norm.indexOf(marker)
		val rel = if (idx >= 0) norm.substring(idx + marker.length) else File(norm).name
		val portDir = GOLDEN_ROOT.canonicalFile.parentFile
		val sharkRoot = portDir?.parentFile?.parentFile
		val candidates = listOfNotNull(
			sharkRoot?.let { File(it, rel) },
			portDir?.let { File(it, "shark_view/$rel") },
			portDir?.let { File(it, rel.removePrefix("to_delete/kotlin_v34_port/")) },
		)
		for (c in candidates) {
			if (c.isFile) return c
		}
		return direct
	}

	companion object {
		val GOLDEN_ROOT: File = resolveGoldenRoot()

		private fun resolveGoldenRoot(): File {
			val prop = System.getProperty("calib.v34.golden.root")
			if (!prop.isNullOrBlank()) {
				val f = File(prop.trim())
				if (f.isDirectory) return f
			}
			var cur: File? = File(System.getProperty("user.dir", ".")).canonicalFile
			while (cur != null) {
				val g1 = File(cur, "golden")
				if (g1.isDirectory) return g1
				val g2 = File(cur, "to_delete/kotlin_v34_port/golden")
				if (g2.isDirectory) return g2
				cur = cur.parentFile
			}
			val linuxFallback = File("/home/nikki/Inverse Kinematic Heading Recovery/to_delete/kotlin_v34_port/golden")
			if (linuxFallback.isDirectory) return linuxFallback
			return File("e:/Development/SlimeVR/Inverse Kinematic Heading Recovery/to_delete/kotlin_v34_port/golden")
		}

		fun open(caseId: String): CalibV34GoldenCase = CalibV34GoldenCase(File(GOLDEN_ROOT, caseId))
	}
}

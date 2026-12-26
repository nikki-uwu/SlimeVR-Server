package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonIgnoreProperties
import com.fasterxml.jackson.databind.DeserializationFeature
import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory
import com.fasterxml.jackson.dataformat.yaml.YAMLGenerator
import dev.slimevr.config.ConfigManager
import io.eiren.util.logging.LogManager
import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.Paths
import java.security.MessageDigest
import java.security.SecureRandom
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.sqrt

@JsonIgnoreProperties(ignoreUnknown = true)
data class IkHeadingConfig(
	var version: Int = 1,
	var autoHeadingEnabled: Boolean = true,
	var strapAdaptationEnabled: Boolean = true,
	var rigidSpineIkEnabled: Boolean = true,
	var spineIkMode: String = IkDefaults.SPINE_MODE_ANALYTICAL,
	var warmStartStraps: Boolean = true,
	var proportionsPromptDismissed: Boolean = false,
	var customDriverPromptShown: Boolean = false,
	var lowImpactScheduling: Boolean = true,
	var onlineMountingEnabled: Boolean = true,
	var seatedDriftEnabled: Boolean = true,
	var seatedTorsoFenceEnabled: Boolean = true,
	var backgroundReferenceEstimatorEnabled: Boolean = true,
	var savedStrapTimestampMs: Long = 0L,
	var savedStrapOffsets: MutableMap<String, List<Double>> = LinkedHashMap(),
	// Bits 6 and 7 identify measured upper-arm lever arms. Older files have no provenance.
	var savedArmMeasurementMask: Int = 0,
	var savedMountingTimestampMs: Long = 0L,
	var savedMountingOffsetsDeg: MutableList<Double> = ArrayList(),
	var sharkEnabled: Boolean = true,
	var trackerIdSalt: String = "",
	var trackerIdMap: MutableMap<String, String> = LinkedHashMap(),
	var sharkMountingCalibrated: Boolean = false,
	var savedArmCalibratedMask: Int = 0,
	var savedArmGripRayAndDist: MutableList<Double> = ArrayList(),
) {
	companion object {
		const val SPINE_MODE_ANALYTICAL = IkDefaults.SPINE_MODE_ANALYTICAL

		fun sanitizeSpineMode(raw: String?): String = SPINE_MODE_ANALYTICAL
	}

	fun deepCopy(): IkHeadingConfig {
		val offsetsCopy = LinkedHashMap<String, List<Double>>(savedStrapOffsets.size)
		for ((k, v) in savedStrapOffsets) {
			offsetsCopy[k] = v.toList()
		}
		val mountingCopy = ArrayList<Double>(savedMountingOffsetsDeg)
		val trackerIdMapCopy = LinkedHashMap<String, String>(trackerIdMap)
		val armGripCopy = ArrayList<Double>(savedArmGripRayAndDist)
		return IkHeadingConfig(
			version = version,
			autoHeadingEnabled = autoHeadingEnabled,
			strapAdaptationEnabled = strapAdaptationEnabled,
			rigidSpineIkEnabled = rigidSpineIkEnabled,
			spineIkMode = sanitizeSpineMode(spineIkMode),
			warmStartStraps = warmStartStraps,
			proportionsPromptDismissed = proportionsPromptDismissed,
			customDriverPromptShown = customDriverPromptShown,
			lowImpactScheduling = lowImpactScheduling,
			onlineMountingEnabled = onlineMountingEnabled,
			seatedDriftEnabled = seatedDriftEnabled,
			seatedTorsoFenceEnabled = seatedTorsoFenceEnabled,
			backgroundReferenceEstimatorEnabled = backgroundReferenceEstimatorEnabled,
			savedStrapTimestampMs = savedStrapTimestampMs,
			savedStrapOffsets = offsetsCopy,
			savedArmMeasurementMask = savedArmMeasurementMask,
			savedMountingTimestampMs = savedMountingTimestampMs,
			savedMountingOffsetsDeg = mountingCopy,
			sharkEnabled = sharkEnabled,
			trackerIdSalt = trackerIdSalt,
			trackerIdMap = trackerIdMapCopy,
			sharkMountingCalibrated = sharkMountingCalibrated,
			savedArmCalibratedMask = savedArmCalibratedMask,
			savedArmGripRayAndDist = armGripCopy,
		)
	}
}

/**
 * Atomic YAML persistence for Unified IK & Heading Recovery settings.
 * Stored strictly in sibling file `ik_heading_config.yml` alongside `vrconfig.yml`,
 * never adding custom keys to `vrconfig.yml`.
 */
class IkHeadingConfigManager(private val configFile: Path) {

	private val mapper: ObjectMapper = ObjectMapper(
		YAMLFactory().disable(YAMLGenerator.Feature.SPLIT_LINES),
	).apply {
		configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
	}

	data class TrackerIdAssignResult(val id: String, val salt: String, val mutated: Boolean)

	@Volatile
	var config: IkHeadingConfig = IkHeadingConfig()
		private set

	companion object {
		const val FILE_NAME = "ik_heading_config.yml"
		const val MAX_SAVED_LEVER_NORM_M = 0.45
		const val MAX_SAVED_RADIAL_M = 0.30
		private val HEX_CHARS = charArrayOf('0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f')
		private val SECURE_RANDOM = SecureRandom()

		private fun toHexLower(bytes: ByteArray): String {
			val out = CharArray(bytes.size * 2)
			for (i in bytes.indices) {
				val v = bytes[i].toInt() and 0xFF
				out[i * 2] = HEX_CHARS[v ushr 4]
				out[i * 2 + 1] = HEX_CHARS[v and 0x0F]
			}
			return String(out)
		}

		fun generateTrackerIdSalt(): String = ByteArray(16).also { SECURE_RANDOM.nextBytes(it) }.let { toHexLower(it) }

		/** Resolves or assigns a stable anonymized `T1..Tn` ID keyed by SHA-256 hex of `"$salt:$rawKey"`. */
		fun resolveOrAssignTrackerId(salt: String, map: MutableMap<String, String>, rawKey: String): TrackerIdAssignResult {
			val saltWasBlank = salt.isBlank()
			val effectiveSalt = if (saltWasBlank) generateTrackerIdSalt() else salt
			val hashKey = toHexLower(MessageDigest.getInstance("SHA-256").digest("$effectiveSalt:$rawKey".toByteArray(Charsets.UTF_8)))
			val existing = map[hashKey]
			if (!existing.isNullOrBlank()) return TrackerIdAssignResult(existing, effectiveSalt, saltWasBlank)
			var maxIdx = 0
			for (v in map.values) {
				if (v.length >= 2 && v[0] == 'T') {
					val n = v.substring(1).toIntOrNull()
					if (n != null && n > maxIdx) maxIdx = n
				}
			}
			val assigned = "T${maxIdx + 1}"
			map[hashKey] = assigned
			return TrackerIdAssignResult(assigned, effectiveSalt, true)
		}

		/**
		 * Validates persisted active-topology strap lever-arm offsets (5-edge 6-tracker,
		 * 6-edge 7-tracker, 7-edge 8-tracker, or 8-edge 9-tracker): rejects NaN/Inf, wrong length,
		 * unknown keys, missing required leg/spine edges, `||u|| > 0.45 m`, or radial `sqrt(x^2 + z^2) > 0.30 m`.
		 */
		fun isValidSavedStrapOffsets(offsets: Map<String, List<Double>>?): Boolean {
			if (offsets == null || offsets.isEmpty()) return false
			val knownByName = HashMap<String, OnlineTrackerPositionEstimator.EdgeDef>(
				OnlineTrackerPositionEstimator.ALL_EDGES.size,
			)
			for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
				knownByName[ed.name] = ed
			}
			for (k in offsets.keys) {
				if (!knownByName.containsKey(k)) return false
			}
			// Require the 4 leg edges (2..5) plus either waist spine (0 & 1) or direct HIP->CHEST (8)
			val hasLegs = offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[2].name) &&
				offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[3].name) &&
				offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[4].name) &&
				offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[5].name)
			if (!hasLegs) return false
			val hasWaistSpine = offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[0].name) &&
				offsets.containsKey(OnlineTrackerPositionEstimator.EDGES[1].name)
			val hasDirectSpine = offsets.containsKey(OnlineTrackerPositionEstimator.EDGE_HIP_CHEST.name)
			if (!hasWaistSpine && !hasDirectSpine) return false

			for ((name, vals) in offsets) {
				val ed = knownByName[name] ?: return false
				if (vals.size != 6) return false
				for (v in vals) {
					if (!v.isFinite()) return false
				}
				val normP = sqrt(vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])
				val normC = sqrt(vals[3] * vals[3] + vals[4] * vals[4] + vals[5] * vals[5])
				val radP = hypot(vals[0], vals[2])
				val radC = hypot(vals[3], vals[5])
				if (normP > MAX_SAVED_LEVER_NORM_M || normC > MAX_SAVED_LEVER_NORM_M) return false
				if (radP > MAX_SAVED_RADIAL_M || radC > MAX_SAVED_RADIAL_M) return false
				// Enforce anatomical axial sign invariants (sensor never inverted inside parent joint)
				when (ed.index) {
					1, IkDefaults.EDGE_HIP_CHEST_DIRECT -> if (vals[4] >= 0.0) return false

					// WAIST->CHEST or HIP->CHEST: chest sits above waist/hip joint
					2, 3 -> if (vals[4] <= 0.0) return false

					// HIP->L/R_TH: thigh sits below hip joint
					4, 5 -> if (vals[1] >= 0.0 || vals[4] <= 0.0) return false

					// L/R_TH->L/R_SH: thigh above knee, shin below knee
					6, 7 -> if (vals[4] <= 0.0) return false // CH->L/R_UA: upper arm sits below shoulder joint
				}
			}
			return true
		}

		fun isValidSavedMountingOffsets(offsets: List<Double>?): Boolean {
			if (offsets == null || offsets.size != OnlineMountingEstimator.NUM_SLOTS) return false
			for (v in offsets) {
				if (!v.isFinite() || abs(v) > OnlineMountingEstimator.MAX_OFFSET_DEG + 1e-6) {
					return false
				}
			}
			return true
		}

		fun isValidSavedArmGripRayAndDist(values: List<Double>?): Boolean {
			if (values == null || values.size != 8) return false
			var anyNonZero = false
			for (side in 0..1) {
				val off = side * 4
				val cx = values[off + 0]
				val cy = values[off + 1]
				val cz = values[off + 2]
				val dEff = values[off + 3]
				if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite() || !dEff.isFinite()) return false
				val n2 = cx * cx + cy * cy + cz * cz
				if (n2 == 0.0 && dEff == 0.0) continue
				if (n2 <= 0.0) return false
				val norm = sqrt(n2)
				if (abs(norm - 1.0) > 0.05) return false
				if (dEff < 0.20 || dEff > 0.55) return false
				anyNonZero = true
			}
			return anyNonZero
		}

		fun toValidatedArmGripArray(values: List<Double>?): DoubleArray? {
			if (!isValidSavedArmGripRayAndDist(values)) return null
			val list = values!!
			return DoubleArray(8) { list[it] }
		}

		fun resolveSiblingPath(vrConfigPath: String?): Path {
			if (!vrConfigPath.isNullOrBlank()) {
				val parent = Paths.get(vrConfigPath).toAbsolutePath().parent
				if (parent != null) {
					return parent.resolve(FILE_NAME)
				}
			}
			val appData = System.getenv("APPDATA")
			if (!appData.isNullOrBlank()) {
				return Paths.get(appData, "dev.slimevr.SlimeVR", FILE_NAME)
			}
			return Paths.get(FILE_NAME).toAbsolutePath()
		}
	}

	constructor(vrConfigPath: String?) : this(resolveSiblingPath(vrConfigPath))

	constructor(file: File) : this(file.toPath())

	fun getConfigPath(): Path = configFile

	@Synchronized
	fun load(): IkHeadingConfig {
		val f = configFile.toFile()
		if (!f.exists() || !f.isFile) {
			config = IkHeadingConfig()
			return config
		}
		return try {
			val loaded = mapper.readValue(f, IkHeadingConfig::class.java) ?: IkHeadingConfig()
			loaded.spineIkMode = IkHeadingConfig.sanitizeSpineMode(loaded.spineIkMode)
			if (loaded.savedStrapOffsets.isNotEmpty() && !isValidSavedStrapOffsets(loaded.savedStrapOffsets)) {
				LogManager.warning("[IkHeadingConfig] Discarding corrupted/out-of-bounds savedStrapOffsets on load")
				loaded.savedStrapOffsets.clear()
				loaded.savedArmMeasurementMask = 0
				loaded.savedStrapTimestampMs = 0L
			}
			if (loaded.savedMountingOffsetsDeg.isNotEmpty() && !isValidSavedMountingOffsets(loaded.savedMountingOffsetsDeg)) {
				LogManager.warning("[IkHeadingConfig] Discarding corrupted/out-of-bounds savedMountingOffsetsDeg on load")
				loaded.savedMountingOffsetsDeg.clear()
				loaded.savedMountingTimestampMs = 0L
			}
			loaded.savedArmCalibratedMask = loaded.savedArmCalibratedMask and 3
			if (loaded.savedArmGripRayAndDist.isNotEmpty() && !isValidSavedArmGripRayAndDist(loaded.savedArmGripRayAndDist)) {
				LogManager.warning("[IkHeadingConfig] Discarding corrupted/out-of-bounds savedArmGripRayAndDist on load")
				loaded.savedArmGripRayAndDist.clear()
			}
			config = loaded
			LogManager.info("[IkHeadingConfig] Loaded $configFile")
			config
		} catch (e: Exception) {
			LogManager.warning("[IkHeadingConfig] Failed to load $configFile (${e.message}), using defaults")
			config = IkHeadingConfig()
			config
		}
	}

	@Synchronized
	fun save(newConfig: IkHeadingConfig = config): Boolean {
		config = newConfig
		val tmpPath = Paths.get("${configFile.toAbsolutePath()}.tmp")
		return try {
			val parent = configFile.toAbsolutePath().parent
			if (parent != null && !Files.exists(parent)) {
				Files.createDirectories(parent)
			}
			mapper.writeValue(tmpPath.toFile(), newConfig)
			ConfigManager.atomicMove(tmpPath, configFile)
			true
		} catch (e: Exception) {
			LogManager.severe("[IkHeadingConfig] Failed to save $configFile", e)
			try {
				Files.deleteIfExists(tmpPath)
			} catch (_: Exception) {
			}
			false
		}
	}

	@Synchronized
	fun update(mutator: (IkHeadingConfig) -> Unit): IkHeadingConfig {
		val next = config.deepCopy()
		mutator(next)
		save(next)
		return next
	}
}

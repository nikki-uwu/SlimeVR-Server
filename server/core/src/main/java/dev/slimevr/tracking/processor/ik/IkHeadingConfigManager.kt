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
	var lowImpactScheduling: Boolean = true,
	var savedStrapTimestampMs: Long = 0L,
	var savedStrapOffsets: MutableMap<String, List<Double>> = LinkedHashMap(),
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
		return IkHeadingConfig(
			version = version,
			autoHeadingEnabled = autoHeadingEnabled,
			strapAdaptationEnabled = strapAdaptationEnabled,
			rigidSpineIkEnabled = rigidSpineIkEnabled,
			spineIkMode = sanitizeSpineMode(spineIkMode),
			warmStartStraps = warmStartStraps,
			proportionsPromptDismissed = proportionsPromptDismissed,
			lowImpactScheduling = lowImpactScheduling,
			savedStrapTimestampMs = savedStrapTimestampMs,
			savedStrapOffsets = offsetsCopy,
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

	@Volatile
	var config: IkHeadingConfig = IkHeadingConfig()
		private set

	companion object {
		const val FILE_NAME = "ik_heading_config.yml"
		const val MAX_SAVED_LEVER_NORM_M = 0.45
		const val MAX_SAVED_RADIAL_M = 0.30

		/**
		 * Validates persisted 8-edge strap lever-arm offsets: rejects NaN/Inf, wrong length,
		 * `||u|| > 0.45 m`, or radial `sqrt(x^2 + z^2) > 0.30 m`.
		 */
		fun isValidSavedStrapOffsets(offsets: Map<String, List<Double>>?): Boolean {
			if (offsets == null || offsets.isEmpty()) return false
			for (ed in OnlineStrapSelfID.EDGES) {
				val vals = offsets[ed.name] ?: return false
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
					1 -> if (vals[4] >= 0.0) return false

					// WAIST->CHEST: chest sits above waist-chest joint
					2, 3 -> if (vals[4] <= 0.0) return false

					// HIP->L/R_TH: thigh sits below hip joint
					4, 5 -> if (vals[1] >= 0.0 || vals[4] <= 0.0) return false

					// L/R_TH->L/R_SH: thigh above knee, shin below knee
					6, 7 -> if (vals[4] <= 0.0) return false // CH->L/R_UA: upper arm sits below shoulder joint
				}
			}
			return true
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
				loaded.savedStrapTimestampMs = 0L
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

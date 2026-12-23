package dev.slimevr.desktop.platform

import com.sun.jna.Function
import com.sun.jna.Memory
import com.sun.jna.Native
import com.sun.jna.NativeLibrary
import com.sun.jna.Pointer
import com.sun.jna.ptr.IntByReference
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.eiren.util.logging.LogManager
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.LockSupport
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Direct OpenVR (`IVRSystem_023`) pose & velocity reader for SteamVR desktop sessions.
 *
 * Uses lazy JNA function-table binding to poll `GetDeviceToAbsoluteTrackingPose`
 * at 500 Hz (2 ms cadence) on a dedicated daemon thread with zero steady-state allocations.
 * Never auto-launches SteamVR (`VR_IsRuntimeInstalled && VR_IsHmdPresent` gate +
 * `VRApplication_Background = 3`), and falls back seamlessly to `driver_slimevr.dll`
 * (`ProtobufBridge`) whenever OpenVR is absent or disconnected.
 */
class OpenVrPoseReader(
	private val nativeFactory: () -> OpenVrNative? = { JnaOpenVrNative.tryLoad() },
	private val enabled: Boolean = true,
) {
	data class DeviceDescriptor(
		val index: Int,
		val deviceClass: Int,
		val role: Int,
		val serial: String,
		val model: String,
	)

	data class ParitySnapshot(
		val samples: Long,
		val maxPosDiffMm: Float,
		val maxRotDiffDeg: Float,
	)

	/** Abstraction over native OpenVR calls for clean unit testing. */
	interface OpenVrNative {
		fun isRuntimeInstalled(): Boolean
		fun isHmdPresent(): Boolean
		fun initBackground(): Boolean
		fun shutdown()
		fun getPoses(origin: Int, predictedSeconds: Float, count: Int): Boolean
		fun readPoseMatrix(index: Int, out12: FloatArray)
		fun readPoseLinVel(index: Int, out3: FloatArray)
		fun readPoseAngVel(index: Int, out3: FloatArray)
		fun readTrackingResult(index: Int): Int
		fun readPoseIsValid(index: Int): Boolean
		fun readDeviceIsConnected(index: Int): Boolean
		fun isDeviceConnected(index: Int): Boolean
		fun getDeviceClass(index: Int): Int
		fun getControllerRole(index: Int): Int
		fun getStringProperty(index: Int, prop: Int): String
	}

	/**
	 * Tracks real pose updates using the exact 3-branch rule on `(vx, vy, vz, wx, wy, wz)`:
	 * 1. All 6 equal to `0.0f` (stationary; `-0.0f == 0.0f` in IEEE-754) -> UPDATE.
	 * 2. All 6 equal to previous accepted velocities -> SKIP (constant-velocity interpolated tick).
	 * 3. Any of the 6 changed -> UPDATE.
	 * Always returns true on the first valid sample (`!initialized[index]`). Zero heap allocation.
	 */
	class VelocityChangeTracker(private val maxDevices: Int = MAX_TRACKED_DEVICES) {
		private val prevVel = FloatArray(maxDevices * 6)
		private val initialized = BooleanArray(maxDevices)

		fun isRealUpdate(
			index: Int,
			vx: Float,
			vy: Float,
			vz: Float,
			wx: Float,
			wy: Float,
			wz: Float,
		): Boolean {
			if (index < 0 || index >= maxDevices) return false
			val base = index * 6
			val allZero = vx == 0.0f &&
				vy == 0.0f &&
				vz == 0.0f &&
				wx == 0.0f &&
				wy == 0.0f &&
				wz == 0.0f
			if (allZero || !initialized[index]) {
				prevVel[base] = vx
				prevVel[base + 1] = vy
				prevVel[base + 2] = vz
				prevVel[base + 3] = wx
				prevVel[base + 4] = wy
				prevVel[base + 5] = wz
				initialized[index] = true
				return true
			}
			if (prevVel[base] == vx &&
				prevVel[base + 1] == vy &&
				prevVel[base + 2] == vz &&
				prevVel[base + 3] == wx &&
				prevVel[base + 4] == wy &&
				prevVel[base + 5] == wz
			) {
				return false
			}
			prevVel[base] = vx
			prevVel[base + 1] = vy
			prevVel[base + 2] = vz
			prevVel[base + 3] = wx
			prevVel[base + 4] = wy
			prevVel[base + 5] = wz
			return true
		}

		fun resetDevice(index: Int) {
			if (index in 0 until maxDevices) initialized[index] = false
		}

		fun reset() {
			initialized.fill(false)
		}
	}

	/** Default JNA binding against `FnTable:IVRSystem_023`. */
	private class JnaOpenVrNative(
		private val fnIsRuntimeInstalled: Function,
		private val fnIsHmdPresent: Function,
		private val fnInitInternal: Function,
		private val fnGetGenericInterface: Function,
		private val fnShutdownInternal: Function,
	) : OpenVrNative {
		private val nativeLock = Any()
		private var initialized = false
		private var fnGetPoses: Function? = null
		private var fnGetControllerRole: Function? = null
		private var fnGetDeviceClass: Function? = null
		private var fnIsConnected: Function? = null
		private var fnGetStringProp: Function? = null

		private val poseMem = Memory((MAX_TRACKED_DEVICES * POSE_STRUCT_BYTES).toLong())
		private val strMem = Memory(256L)
		private val strBuf = ByteArray(256)
		private val errRef = IntByReference()
		private val poseArgs = arrayOfNulls<Any>(4)
		private val propArgs = arrayOfNulls<Any>(5)
		private val singleIntArg = arrayOfNulls<Any>(1)

		override fun isRuntimeInstalled(): Boolean = try {
			(fnIsRuntimeInstalled.invoke(java.lang.Byte.TYPE, EMPTY_ARGS) as Byte).toInt() != 0
		} catch (_: Throwable) {
			false
		}

		override fun isHmdPresent(): Boolean = try {
			(fnIsHmdPresent.invoke(java.lang.Byte.TYPE, EMPTY_ARGS) as Byte).toInt() != 0
		} catch (_: Throwable) {
			false
		}

		override fun initBackground(): Boolean = synchronized(nativeLock) {
			if (initialized) return true
			return try {
				errRef.value = 0
				val initPtr = fnInitInternal.invokePointer(arrayOf(errRef, VR_APPLICATION_BACKGROUND))
				if (errRef.value != 0 || initPtr == null) {
					if (initPtr != null) {
						runCatching { fnShutdownInternal.invokeVoid(EMPTY_ARGS) }
					}
					return false
				}
				errRef.value = 0
				val fnTable = fnGetGenericInterface.invokePointer(arrayOf(IVR_SYSTEM_FN_TABLE, errRef))
				if (errRef.value != 0 || fnTable == null) {
					runCatching { fnShutdownInternal.invokeVoid(EMPTY_ARGS) }
					return false
				}
				val ptrSize = Native.POINTER_SIZE.toLong()
				val pGetPoses = fnTable.getPointer(FN_IDX_GET_POSES * ptrSize)
				val pGetRole = fnTable.getPointer(FN_IDX_GET_CONTROLLER_ROLE * ptrSize)
				val pGetClass = fnTable.getPointer(FN_IDX_GET_DEVICE_CLASS * ptrSize)
				val pIsConn = fnTable.getPointer(FN_IDX_IS_CONNECTED * ptrSize)
				val pGetStr = fnTable.getPointer(FN_IDX_GET_STRING_PROP * ptrSize)
				if (pGetPoses == null || pGetRole == null || pGetClass == null || pIsConn == null || pGetStr == null) {
					runCatching { fnShutdownInternal.invokeVoid(EMPTY_ARGS) }
					return false
				}
				fnGetPoses = Function.getFunction(pGetPoses)
				fnGetControllerRole = Function.getFunction(pGetRole)
				fnGetDeviceClass = Function.getFunction(pGetClass)
				fnIsConnected = Function.getFunction(pIsConn)
				fnGetStringProp = Function.getFunction(pGetStr)
				initialized = true
				true
			} catch (t: Throwable) {
				LogManager.warning("[OpenVrPoseReader] VR_InitInternal failed: ${t.message}")
				runCatching { fnShutdownInternal.invokeVoid(EMPTY_ARGS) }
				false
			}
		}

		override fun shutdown() {
			synchronized(nativeLock) {
				if (!initialized) return
				initialized = false
				fnGetPoses = null
				fnGetControllerRole = null
				fnGetDeviceClass = null
				fnIsConnected = null
				fnGetStringProp = null
				try {
					fnShutdownInternal.invokeVoid(EMPTY_ARGS)
				} catch (_: Throwable) {
				}
			}
		}

		override fun getPoses(origin: Int, predictedSeconds: Float, count: Int): Boolean = synchronized(nativeLock) {
			val fn = fnGetPoses ?: return false
			return try {
				poseArgs[0] = origin
				poseArgs[1] = predictedSeconds
				poseArgs[2] = poseMem
				poseArgs[3] = count
				fn.invokeVoid(poseArgs)
				true
			} catch (_: Throwable) {
				false
			}
		}

		override fun readPoseMatrix(index: Int, out12: FloatArray) {
			val base = (index * POSE_STRUCT_BYTES).toLong()
			poseMem.read(base, out12, 0, 12)
		}

		override fun readPoseLinVel(index: Int, out3: FloatArray) {
			val base = (index * POSE_STRUCT_BYTES + POSE_OFF_VELOCITY).toLong()
			poseMem.read(base, out3, 0, 3)
		}

		override fun readPoseAngVel(index: Int, out3: FloatArray) {
			val base = (index * POSE_STRUCT_BYTES + POSE_OFF_ANG_VELOCITY).toLong()
			poseMem.read(base, out3, 0, 3)
		}

		override fun readTrackingResult(index: Int): Int = poseMem.getInt((index * POSE_STRUCT_BYTES + POSE_OFF_TRACKING_RESULT).toLong())

		override fun readPoseIsValid(index: Int): Boolean = poseMem.getByte((index * POSE_STRUCT_BYTES + POSE_OFF_POSE_VALID).toLong()).toInt() != 0

		override fun readDeviceIsConnected(index: Int): Boolean = poseMem.getByte((index * POSE_STRUCT_BYTES + POSE_OFF_CONNECTED).toLong()).toInt() != 0

		override fun isDeviceConnected(index: Int): Boolean = synchronized(nativeLock) {
			val fn = fnIsConnected ?: return false
			return try {
				singleIntArg[0] = index
				(fn.invoke(java.lang.Byte.TYPE, singleIntArg) as Byte).toInt() != 0
			} catch (_: Throwable) {
				false
			}
		}

		override fun getDeviceClass(index: Int): Int = synchronized(nativeLock) {
			val fn = fnGetDeviceClass ?: return DEVICE_CLASS_INVALID
			return try {
				singleIntArg[0] = index
				fn.invokeInt(singleIntArg)
			} catch (_: Throwable) {
				DEVICE_CLASS_INVALID
			}
		}

		override fun getControllerRole(index: Int): Int = synchronized(nativeLock) {
			val fn = fnGetControllerRole ?: return CONTROLLER_ROLE_INVALID
			return try {
				singleIntArg[0] = index
				fn.invokeInt(singleIntArg)
			} catch (_: Throwable) {
				CONTROLLER_ROLE_INVALID
			}
		}

		override fun getStringProperty(index: Int, prop: Int): String = synchronized(nativeLock) {
			val fn = fnGetStringProp ?: return ""
			return try {
				strMem.clear()
				propArgs[0] = index
				propArgs[1] = prop
				propArgs[2] = strMem
				propArgs[3] = 256
				propArgs[4] = Pointer.NULL
				val len = fn.invokeInt(propArgs)
				if (len <= 1) return ""
				val n = (len - 1).coerceAtMost(255)
				strMem.read(0L, strBuf, 0, n)
				String(strBuf, 0, n, Charsets.UTF_8)
			} catch (_: Throwable) {
				""
			}
		}

		companion object {
			private val EMPTY_ARGS = arrayOfNulls<Any>(0)

			fun tryLoad(): JnaOpenVrNative? {
				val lib = loadOpenVrLibrary() ?: return null
				return try {
					val fnInstalled = lib.getFunction("VR_IsRuntimeInstalled")
					val fnHmd = lib.getFunction("VR_IsHmdPresent")
					val fnInit = lib.getFunction("VR_InitInternal")
					val fnGetIf = lib.getFunction("VR_GetGenericInterface")
					val fnShut = lib.getFunction("VR_ShutdownInternal")
					JnaOpenVrNative(fnInstalled, fnHmd, fnInit, fnGetIf, fnShut)
				} catch (t: Throwable) {
					LogManager.warning("[OpenVrPoseReader] openvr_api missing required exports: ${t.message}")
					null
				}
			}

			private fun loadOpenVrLibrary(): NativeLibrary? {
				val overridePath = System.getProperty("slimevr.openvr.dll")?.trim()
				val candidates = ArrayList<String>(6)
				if (!overridePath.isNullOrEmpty()) {
					candidates.add(overridePath)
				}
				val userDir = System.getProperty("user.dir")
				if (!userDir.isNullOrEmpty()) {
					val base = File(userDir)
					candidates.add(File(base, "openvr_api.dll").absolutePath)
					candidates.add(File(base, "bindings-provider/openvr/bin/win64/openvr_api.dll").absolutePath)
					candidates.add(File(base, "bindings-provider/build/win-x64/openvr_api.dll").absolutePath)
				}
				val codeSource = runCatching {
					OpenVrPoseReader::class.java.protectionDomain?.codeSource?.location?.toURI()?.let { File(it) }
				}.getOrNull()
				val appDir = if (codeSource != null && codeSource.isFile) codeSource.parentFile else codeSource
				if (appDir != null) {
					candidates.add(File(appDir, "openvr_api.dll").absolutePath)
				}
				for (path in candidates) {
					if (File(path).isFile) {
						try {
							return NativeLibrary.getInstance(path)
						} catch (_: Throwable) {
						}
					}
				}
				return try {
					NativeLibrary.getInstance("openvr_api")
				} catch (_: Throwable) {
					null
				}
			}
		}
	}

	companion object {
		const val MAX_TRACKED_DEVICES = 64
		const val IVR_SYSTEM_FN_TABLE = "FnTable:IVRSystem_023"
		const val VR_APPLICATION_BACKGROUND = 3

		const val ORIGIN_SEATED = 0
		const val ORIGIN_STANDING = 1
		const val ORIGIN_RAW = 2

		const val DEVICE_CLASS_INVALID = 0
		const val DEVICE_CLASS_HMD = 1
		const val DEVICE_CLASS_CONTROLLER = 2
		const val DEVICE_CLASS_GENERIC_TRACKER = 3

		const val CONTROLLER_ROLE_INVALID = 0
		const val CONTROLLER_ROLE_LEFT_HAND = 1
		const val CONTROLLER_ROLE_RIGHT_HAND = 2

		const val TRACKING_RESULT_RUNNING_OK = 200

		const val PROP_MODEL_NUMBER_STRING = 1001
		const val PROP_SERIAL_NUMBER_STRING = 1002

		const val POSE_STRUCT_BYTES = 80
		const val POSE_OFF_VELOCITY = 48
		const val POSE_OFF_ANG_VELOCITY = 60
		const val POSE_OFF_TRACKING_RESULT = 72
		const val POSE_OFF_POSE_VALID = 76
		const val POSE_OFF_CONNECTED = 77

		const val FN_IDX_GET_POSES = 11
		const val FN_IDX_GET_CONTROLLER_ROLE = 18
		const val FN_IDX_GET_DEVICE_CLASS = 19
		const val FN_IDX_IS_CONNECTED = 20
		const val FN_IDX_GET_STRING_PROP = 27

		private const val POLL_INTERVAL_NS = 2_000_000L
		private const val RESCAN_INTERVAL_NS = 1_000_000_000L
		private const val RECONNECT_RETRY_NS = 2_000_000_000L
		private const val PARITY_LOG_INTERVAL_NS = 10_000_000_000L
		private const val PARITY_POS_WARN_MM = 5.0f
		private const val PARITY_ROT_WARN_DEG = 1.0f

		/**
		 * Converts a 3x4 row-major rotation matrix (upper-left 3x3) to a unit quaternion
		 * `(qx, qy, qz, qw)` using Shepperd's method in double precision.
		 * Returns false if entries are non-finite or the rotation block is degenerate.
		 */
		fun matrix34ToQuat(
			m00: Float,
			m01: Float,
			m02: Float,
			m10: Float,
			m11: Float,
			m12: Float,
			m20: Float,
			m21: Float,
			m22: Float,
			out: FloatArray,
			outOffset: Int = 0,
		): Boolean {
			if (!m00.isFinite() ||
				!m01.isFinite() ||
				!m02.isFinite() ||
				!m10.isFinite() ||
				!m11.isFinite() ||
				!m12.isFinite() ||
				!m20.isFinite() ||
				!m21.isFinite() ||
				!m22.isFinite()
			) {
				return false
			}
			val r00 = m00.toDouble()
			val r01 = m01.toDouble()
			val r02 = m02.toDouble()
			val r10 = m10.toDouble()
			val r11 = m11.toDouble()
			val r12 = m12.toDouble()
			val r20 = m20.toDouble()
			val r21 = m21.toDouble()
			val r22 = m22.toDouble()

			val n0 = r00 * r00 + r01 * r01 + r02 * r02
			val n1 = r10 * r10 + r11 * r11 + r12 * r12
			val n2 = r20 * r20 + r21 * r21 + r22 * r22
			if (n0 < 0.7 || n0 > 1.35 || n1 < 0.7 || n1 > 1.35 || n2 < 0.7 || n2 > 1.35) {
				return false
			}
			val det = r00 *
				(r11 * r22 - r12 * r21) -
				r01 *
				(r10 * r22 - r12 * r20) +
				r02 *
				(r10 * r21 - r11 * r20)
			if (det < 0.7 || det > 1.35) {
				return false
			}

			val trace = r00 + r11 + r22
			val qx: Double
			val qy: Double
			val qz: Double
			val qw: Double
			if (trace > 0.0) {
				val s = sqrt(trace + 1.0) * 2.0
				qw = 0.25 * s
				qx = (r21 - r12) / s
				qy = (r02 - r20) / s
				qz = (r10 - r01) / s
			} else if (r00 > r11 && r00 > r22) {
				val s = sqrt(1.0 + r00 - r11 - r22) * 2.0
				qw = (r21 - r12) / s
				qx = 0.25 * s
				qy = (r01 + r10) / s
				qz = (r02 + r20) / s
			} else if (r11 > r22) {
				val s = sqrt(1.0 + r11 - r00 - r22) * 2.0
				qw = (r02 - r20) / s
				qx = (r01 + r10) / s
				qy = 0.25 * s
				qz = (r12 + r21) / s
			} else {
				val s = sqrt(1.0 + r22 - r00 - r11) * 2.0
				qw = (r10 - r01) / s
				qx = (r02 + r20) / s
				qy = (r12 + r21) / s
				qz = 0.25 * s
			}
			val norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (!norm.isFinite() || norm < 1e-6) return false
			val inv = 1.0 / norm
			out[outOffset] = (qx * inv).toFloat()
			out[outOffset + 1] = (qy * inv).toFloat()
			out[outOffset + 2] = (qz * inv).toFloat()
			out[outOffset + 3] = (qw * inv).toFloat()
			return true
		}

		/**
		 * Matches a tracked SlimeVR optical device against scanned OpenVR descriptors.
		 * Priority:
		 *   1. Exact non-empty serial match (`serial`, then `fallbackName`).
		 *   2. HMD class match (preferring index 0) when [isHmd] is true.
		 *   3. Controller model number (`"Left"` / `"Right"`), then controller role fallback
		 *      (handles Virtual Desktop returning `Invalid` role under `VRApplication_Background`).
		 */
		fun matchDevice(
			serial: String,
			fallbackName: String,
			isHmd: Boolean,
			wantLeftHand: Boolean,
			wantRightHand: Boolean,
			devices: List<DeviceDescriptor>,
			usedIndices: BooleanArray? = null,
		): Int {
			fun available(idx: Int): Boolean = idx in 0 until MAX_TRACKED_DEVICES && (usedIndices == null || !usedIndices[idx])

			// 1. Serial match
			if (serial.isNotEmpty()) {
				for (i in 0 until devices.size) {
					val d = devices[i]
					if (available(d.index) && d.serial.isNotEmpty() && d.serial.equals(serial, ignoreCase = true)) {
						return d.index
					}
				}
			}
			if (fallbackName.isNotEmpty() && !fallbackName.equals(serial, ignoreCase = true)) {
				for (i in 0 until devices.size) {
					val d = devices[i]
					if (available(d.index) && d.serial.isNotEmpty() && d.serial.equals(fallbackName, ignoreCase = true)) {
						return d.index
					}
				}
			}

			// 2. HMD fallback
			if (isHmd) {
				var firstHmd = -1
				for (i in 0 until devices.size) {
					val d = devices[i]
					if (available(d.index) && d.deviceClass == DEVICE_CLASS_HMD) {
						if (d.index == 0) return 0
						if (firstHmd < 0) firstHmd = d.index
					}
				}
				if (firstHmd >= 0) return firstHmd
			}

			// 3. Controller model / role fallback
			if (wantLeftHand xor wantRightHand) {
				val sideToken = if (wantLeftHand) "left" else "right"
				val otherToken = if (wantLeftHand) "right" else "left"
				val targetRole = if (wantLeftHand) CONTROLLER_ROLE_LEFT_HAND else CONTROLLER_ROLE_RIGHT_HAND

				for (i in 0 until devices.size) {
					val d = devices[i]
					if (available(d.index) && d.deviceClass == DEVICE_CLASS_CONTROLLER) {
						val hasSide = containsIgnoreCase(d.model, sideToken)
						val hasOther = containsIgnoreCase(d.model, otherToken)
						if (hasSide && !hasOther) return d.index
					}
				}
				for (i in 0 until devices.size) {
					val d = devices[i]
					if (available(d.index) && d.deviceClass == DEVICE_CLASS_CONTROLLER && d.role == targetRole) {
						return d.index
					}
				}
			}

			return -1
		}

		private fun containsIgnoreCase(text: String, token: String): Boolean {
			val last = text.length - token.length
			var i = 0
			while (i <= last) {
				if (text.regionMatches(i, token, 0, token.length, ignoreCase = true)) return true
				i++
			}
			return false
		}
	}

	@Volatile
	var isActive: Boolean = false
		private set

	private val running = AtomicBoolean(false)
	private val rescanRequested = AtomicBoolean(true)
	private val rematchNeeded = AtomicBoolean(true)

	private val lifecycleLock = Any()

	@Volatile
	private var pollThread: Thread? = null
	private val nativeRefLock = Any()

	@Volatile
	private var native: OpenVrNative? = null

	@Volatile
	private var devicesSnapshot: List<DeviceDescriptor> = emptyList()
	private var lastDeviceScanVersion = 0
	private val deviceScanVersion = java.util.concurrent.atomic.AtomicInteger(0)

	private val serialByTrackerId = ConcurrentHashMap<Int, String>()
	private val matchedIndexByTrackerId = ConcurrentHashMap<Int, Int>()
	private val matchedTrackerIdByIndex = IntArray(MAX_TRACKED_DEVICES) { -1 }
	private val matchedTrackerByIndex = arrayOfNulls<Tracker>(MAX_TRACKED_DEVICES)
	private val usedMatchFlags = BooleanArray(MAX_TRACKED_DEVICES)
	private val lastAppliedSampleNs = LongArray(MAX_TRACKED_DEVICES)
	private val lastAppliedRealNs = LongArray(MAX_TRACKED_DEVICES)

	// Poll-thread scratch buffers (zero steady-state allocation)
	private val velTracker = VelocityChangeTracker(MAX_TRACKED_DEVICES)
	private val tmpMat = FloatArray(12)
	private val tmpLinVel = FloatArray(3)
	private val tmpAngVel = FloatArray(3)
	private val tmpQuat = FloatArray(4)

	// Shared slot snapshot guarded by snapshotLock (copied under 1 us)
	private val snapshotLock = Any()
	private val slotPosX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotPosY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotPosZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotQuatX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotQuatY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotQuatZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotQuatW = FloatArray(MAX_TRACKED_DEVICES)
	private val slotVelX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotVelY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotVelZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotAngX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotAngY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotAngZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotValid = BooleanArray(MAX_TRACKED_DEVICES)
	private val slotConnected = BooleanArray(MAX_TRACKED_DEVICES)
	private val slotSampleNs = LongArray(MAX_TRACKED_DEVICES)
	private val slotRealPosX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealPosY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealPosZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealQuatX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealQuatY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealQuatZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealQuatW = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealVelX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealVelY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealVelZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealAngX = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealAngY = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealAngZ = FloatArray(MAX_TRACKED_DEVICES)
	private val slotRealUpdateNs = LongArray(MAX_TRACKED_DEVICES)
	private var prevQuatInit = BooleanArray(MAX_TRACKED_DEVICES)

	// Parity diagnostics against suppressed driver_slimevr.dll poses
	private val parityLock = Any()
	private var paritySamples = 0L
	private var parityMaxPosMm = 0f
	private var parityMaxRotDeg = 0f
	private var parityWinSamples = 0L
	private var parityWinMinPosMm = Float.MAX_VALUE
	private var parityWinMinRotDeg = Float.MAX_VALUE
	private var parityWinMaxPosMm = 0f
	private var parityWinMaxRotDeg = 0f
	private var parityLastLogNs = 0L

	fun start() {
		if (!enabled) return
		synchronized(lifecycleLock) {
			if (pollThread?.isAlive == true) return
			if (!running.compareAndSet(false, true)) return
			val t = Thread({ pollLoop() }, "OpenVrPoseReader")
			t.isDaemon = true
			pollThread = t
			t.start()
		}
	}

	fun stop() {
		val t = synchronized(lifecycleLock) {
			running.set(false)
			val cur = pollThread
			cur?.interrupt()
			cur
		}
		if (t != null) {
			LockSupport.unpark(t)
			try {
				t.join(1000L)
			} catch (_: InterruptedException) {
				Thread.currentThread().interrupt()
			}
		}
		var timedOut = false
		synchronized(lifecycleLock) {
			if (pollThread !== t) return
			isActive = false
			clearActiveTrackers()
			if (t == null || !t.isAlive) {
				pollThread = null
				shutdownNative()
				clearSnapshots()
			} else {
				timedOut = true
			}
		}
		if (timedOut) {
			LogManager.warning("[OpenVrPoseReader] Poll thread still alive after stop timeout; deferring native shutdown to poll thread unwind")
		}
	}

	fun registerTrackerSerial(trackerId: Int, serial: String) {
		if (serial.isNotEmpty()) {
			serialByTrackerId[trackerId] = serial
		}
		rescanRequested.set(true)
		rematchNeeded.set(true)
	}

	fun clearTrackers() {
		serialByTrackerId.clear()
		matchedIndexByTrackerId.clear()
		synchronized(snapshotLock) {
			matchedTrackerIdByIndex.fill(-1)
			matchedTrackerByIndex.fill(null)
			lastAppliedSampleNs.fill(0L)
			lastAppliedRealNs.fill(0L)
		}
		synchronized(parityLock) {
			parityWinSamples = 0L
			parityWinMinPosMm = Float.MAX_VALUE
			parityWinMinRotDeg = Float.MAX_VALUE
			parityWinMaxPosMm = 0f
			parityWinMaxRotDeg = 0f
			parityLastLogNs = 0L
		}
	}

	fun isTrackerDrivenByOpenVr(trackerId: Int): Boolean {
		if (!isActive) return false
		val idx = matchedIndexByTrackerId[trackerId] ?: return false
		if (idx !in 0 until MAX_TRACKED_DEVICES) return false
		return synchronized(snapshotLock) {
			slotConnected[idx] && slotValid[idx] && slotSampleNs[idx] > 0L
		}
	}

	fun getParitySnapshot(): ParitySnapshot = synchronized(parityLock) {
		ParitySnapshot(paritySamples, parityMaxPosMm, parityMaxRotDeg)
	}

	/**
	 * Compares a suppressed `driver_slimevr.dll` pose against the latest OpenVR pose
	 * for parity diagnostics. Returns true when OpenVR is actively driving [tracker]
	 * and the driver pose should be suppressed.
	 */
	fun checkSuppressDriverPose(
		tracker: Tracker,
		hasPos: Boolean,
		dx: Float,
		dy: Float,
		dz: Float,
		dqx: Float,
		dqy: Float,
		dqz: Float,
		dqw: Float,
		nowNs: Long = System.nanoTime(),
	): Boolean {
		if (!isActive) return false
		val idx = matchedIndexByTrackerId[tracker.id] ?: return false
		if (idx !in 0 until MAX_TRACKED_DEVICES) return false
		val valid: Boolean
		val ox: Float
		val oy: Float
		val oz: Float
		val oqx: Float
		val oqy: Float
		val oqz: Float
		val oqw: Float
		synchronized(snapshotLock) {
			valid = slotConnected[idx] && slotValid[idx] && slotSampleNs[idx] > 0L
			ox = slotPosX[idx]
			oy = slotPosY[idx]
			oz = slotPosZ[idx]
			oqx = slotQuatX[idx]
			oqy = slotQuatY[idx]
			oqz = slotQuatZ[idx]
			oqw = slotQuatW[idx]
		}
		if (!valid) return false

		var posMm = 0f
		if (hasPos) {
			val ex = dx - ox
			val ey = dy - oy
			val ez = dz - oz
			posMm = sqrt(ex * ex + ey * ey + ez * ez) * 1000f
		}
		val dot = abs(dqx * oqx + dqy * oqy + dqz * oqz + dqw * oqw).coerceIn(0f, 1f)
		val rotDeg = Math.toDegrees(2.0 * acos(dot.toDouble())).toFloat()

		var shouldLog = false
		var snapMinPos = 0f
		var snapMaxPos = 0f
		var snapMinRot = 0f
		var snapMaxRot = 0f
		var snapSamples = 0L
		synchronized(parityLock) {
			paritySamples++
			if (posMm > parityMaxPosMm) parityMaxPosMm = posMm
			if (rotDeg > parityMaxRotDeg) parityMaxRotDeg = rotDeg
			parityWinSamples++
			if (posMm < parityWinMinPosMm) parityWinMinPosMm = posMm
			if (rotDeg < parityWinMinRotDeg) parityWinMinRotDeg = rotDeg
			if (posMm > parityWinMaxPosMm) parityWinMaxPosMm = posMm
			if (rotDeg > parityWinMaxRotDeg) parityWinMaxRotDeg = rotDeg
			if (parityLastLogNs == 0L) {
				parityLastLogNs = nowNs
			} else if (nowNs - parityLastLogNs >= PARITY_LOG_INTERVAL_NS) {
				if (parityWinSamples >= 10L &&
					(parityWinMinPosMm > PARITY_POS_WARN_MM || parityWinMinRotDeg > PARITY_ROT_WARN_DEG)
				) {
					shouldLog = true
					snapMinPos = parityWinMinPosMm
					snapMaxPos = parityWinMaxPosMm
					snapMinRot = parityWinMinRotDeg
					snapMaxRot = parityWinMaxRotDeg
					snapSamples = parityWinSamples
				}
				parityLastLogNs = nowNs
				parityWinSamples = 0L
				parityWinMinPosMm = Float.MAX_VALUE
				parityWinMinRotDeg = Float.MAX_VALUE
				parityWinMaxPosMm = 0f
				parityWinMaxRotDeg = 0f
			}
		}
		if (shouldLog) {
			LogManager.info(
				"[OpenVrPoseReader] Sustained parity delta vs driver (n=$snapSamples): pos=%.2f..%.2f mm, rot=%.3f..%.3f deg"
					.format(snapMinPos, snapMaxPos, snapMinRot, snapMaxRot),
			)
		}
		return true
	}

	/**
	 * Applies the latest OpenVR poses to matched trackers on the VRServer thread.
	 * Clears `opticalOpenVrActive` cleanly whenever OpenVR stops or loses a device.
	 */
	fun applyToTrackers(trackers: List<Tracker>) {
		if (!isActive) {
			for (i in 0 until trackers.size) {
				val t = trackers[i]
				if (t.opticalOpenVrActive) {
					t.setOpticalOpenVrActive(false)
				}
			}
			return
		}

		val scanVer = deviceScanVersion.get()
		if (scanVer != lastDeviceScanVersion || rematchNeeded.compareAndSet(true, false)) {
			lastDeviceScanVersion = scanVer
			rematchTrackers(trackers, devicesSnapshot)
		}

		synchronized(snapshotLock) {
			if (!isActive) {
				for (i in 0 until trackers.size) {
					val t = trackers[i]
					if (t.opticalOpenVrActive) {
						t.setOpticalOpenVrActive(false)
					}
				}
				return
			}
			for (i in 0 until trackers.size) {
				val t = trackers[i]
				val idx = matchedIndexByTrackerId[t.id]
				if (idx == null || idx !in 0 until MAX_TRACKED_DEVICES || !slotConnected[idx] || !slotValid[idx] || slotSampleNs[idx] == 0L) {
					if (t.opticalOpenVrActive) {
						t.setOpticalOpenVrActive(false)
					}
					continue
				}
				val sampleNs = slotSampleNs[idx]
				if (sampleNs == lastAppliedSampleNs[idx]) {
					continue
				}
				lastAppliedSampleNs[idx] = sampleNs
				val realNs = slotRealUpdateNs[idx]
				if (realNs != 0L && realNs != lastAppliedRealNs[idx]) {
					lastAppliedRealNs[idx] = realNs
					if (t.lastOpticalRealTickNs != realNs) {
						t.updateRealOpticalSnapshot(
							slotRealPosX[idx],
							slotRealPosY[idx],
							slotRealPosZ[idx],
							slotRealQuatX[idx],
							slotRealQuatY[idx],
							slotRealQuatZ[idx],
							slotRealQuatW[idx],
							slotRealVelX[idx],
							slotRealVelY[idx],
							slotRealVelZ[idx],
							slotRealAngX[idx],
							slotRealAngY[idx],
							slotRealAngZ[idx],
							realNs,
						)
					}
				}
				t.updateOpticalFromOpenVr(
					slotPosX[idx],
					slotPosY[idx],
					slotPosZ[idx],
					slotQuatX[idx],
					slotQuatY[idx],
					slotQuatZ[idx],
					slotQuatW[idx],
					slotVelX[idx],
					slotVelY[idx],
					slotVelZ[idx],
					slotAngX[idx],
					slotAngY[idx],
					slotAngZ[idx],
					false,
					sampleNs,
				)
			}
		}
	}

	private fun rematchTrackers(trackers: List<Tracker>, devices: List<DeviceDescriptor>) {
		usedMatchFlags.fill(false)
		matchedIndexByTrackerId.clear()
		synchronized(snapshotLock) {
			matchedTrackerIdByIndex.fill(-1)
			matchedTrackerByIndex.fill(null)
			for (i in 0 until trackers.size) {
				val t = trackers[i]
				val serial = serialByTrackerId[t.id] ?: t.name
				val pos = t.trackerPosition
				val isHandHint = containsIgnoreCase(t.name, "controller") || containsIgnoreCase(t.name, "hand")
				val wantLeft = pos == TrackerPosition.LEFT_HAND || (pos == null && isHandHint && containsIgnoreCase(t.name, "left") && !containsIgnoreCase(t.name, "right"))
				val wantRight = pos == TrackerPosition.RIGHT_HAND || (pos == null && isHandHint && containsIgnoreCase(t.name, "right") && !containsIgnoreCase(t.name, "left"))
				val idx = matchDevice(serial, t.name, t.isHmd, wantLeft, wantRight, devices, usedMatchFlags)
				if (idx >= 0) {
					usedMatchFlags[idx] = true
					matchedIndexByTrackerId[t.id] = idx
					matchedTrackerIdByIndex[idx] = t.id
					matchedTrackerByIndex[idx] = t
				}
			}
		}
	}

	private fun pollLoop() {
		var nextPollNs = System.nanoTime()
		var lastScanNs = 0L
		var nextReconnectNs = 0L
		try {
			while (running.get()) {
				try {
					val nowNs = System.nanoTime()
					var vr = native
					if (vr == null) {
						if (nowNs < nextReconnectNs) {
							LockSupport.parkNanos(50_000_000L)
							continue
						}
						nextReconnectNs = nowNs + RECONNECT_RETRY_NS
						vr = nativeFactory()
						if (vr == null) {
							LogManager.info("[OpenVrPoseReader] openvr_api unavailable; using driver_slimevr.dll fallback")
							running.set(false)
							return
						}
						synchronized(nativeRefLock) {
							native = vr
						}
						if (!running.get()) break
					}

					if (!isActive) {
						if (nowNs < nextReconnectNs && lastScanNs != 0L) {
							LockSupport.parkNanos(50_000_000L)
							continue
						}
						nextReconnectNs = nowNs + RECONNECT_RETRY_NS
						lastScanNs = nowNs
						if (!vr.isRuntimeInstalled() || !vr.isHmdPresent()) {
							LockSupport.parkNanos(100_000_000L)
							continue
						}
						if (!vr.initBackground()) {
							LockSupport.parkNanos(100_000_000L)
							continue
						}
						velTracker.reset()
						clearSnapshots()
						scanDevices(vr)
						lastScanNs = nowNs
						if (!running.get()) break
						isActive = true
						nextPollNs = System.nanoTime()
						LogManager.info("[OpenVrPoseReader] Connected to OpenVR ($IVR_SYSTEM_FN_TABLE) in background mode")
					}

					if (rescanRequested.compareAndSet(true, false) || nowNs - lastScanNs >= RESCAN_INTERVAL_NS) {
						scanDevices(vr)
						lastScanNs = nowNs
					}

					if (!pollOnce(vr, null)) {
						LogManager.info("[OpenVrPoseReader] OpenVR poll failed; disconnecting and falling back to driver_slimevr.dll")
						isActive = false
						clearActiveTrackers()
						shutdownNative()
						clearSnapshots()
						nextReconnectNs = System.nanoTime() + RECONNECT_RETRY_NS
						continue
					}

					nextPollNs += POLL_INTERVAL_NS
					val sleepNs = nextPollNs - System.nanoTime()
					if (sleepNs > 0L) {
						LockSupport.parkNanos(sleepNs)
					} else if (sleepNs < -10_000_000L) {
						nextPollNs = System.nanoTime()
					}
				} catch (t: Throwable) {
					LogManager.warning("[OpenVrPoseReader] Poll error: ${t.message}")
					isActive = false
					clearActiveTrackers()
					shutdownNative()
					clearSnapshots()
					nextReconnectNs = System.nanoTime() + RECONNECT_RETRY_NS
					LockSupport.parkNanos(100_000_000L)
				}
			}
		} finally {
			isActive = false
			clearActiveTrackers()
			shutdownNative()
			clearSnapshots()
			synchronized(lifecycleLock) {
				if (pollThread === Thread.currentThread()) {
					pollThread = null
				}
			}
		}
	}

	/** Executes one poll cycle. Public internal hook for deterministic unit tests. */
	internal fun pollOnceForTest(vr: OpenVrNative, nowNs: Long, trackers: List<Tracker>) {
		native = vr
		if (!isActive) {
			velTracker.reset()
			scanDevices(vr)
			isActive = true
		}
		pollOnce(vr, nowNs)
		applyToTrackers(trackers)
	}

	private fun scanDevices(vr: OpenVrNative) {
		val list = ArrayList<DeviceDescriptor>(8)
		for (i in 0 until MAX_TRACKED_DEVICES) {
			if (!vr.isDeviceConnected(i)) continue
			val cls = vr.getDeviceClass(i)
			if (cls == DEVICE_CLASS_INVALID) continue
			val role = if (cls == DEVICE_CLASS_CONTROLLER) vr.getControllerRole(i) else CONTROLLER_ROLE_INVALID
			val serial = vr.getStringProperty(i, PROP_SERIAL_NUMBER_STRING)
			val model = vr.getStringProperty(i, PROP_MODEL_NUMBER_STRING)
			list.add(DeviceDescriptor(i, cls, role, serial, model))
		}
		devicesSnapshot = list
		deviceScanVersion.incrementAndGet()
	}

	private fun pollOnce(vr: OpenVrNative, nowNsOverride: Long?): Boolean {
		if (!vr.getPoses(ORIGIN_STANDING, 0.0f, MAX_TRACKED_DEVICES)) {
			return false
		}
		val nowNs = nowNsOverride ?: System.nanoTime()
		synchronized(snapshotLock) {
			for (i in 0 until MAX_TRACKED_DEVICES) {
				val conn = vr.readDeviceIsConnected(i)
				val valid = conn && vr.readPoseIsValid(i) && vr.readTrackingResult(i) == TRACKING_RESULT_RUNNING_OK
				slotConnected[i] = conn
				if (!valid) {
					slotValid[i] = false
					if (!conn) {
						velTracker.resetDevice(i)
						prevQuatInit[i] = false
					}
					continue
				}
				vr.readPoseMatrix(i, tmpMat)
				if (!matrix34ToQuat(
						tmpMat[0], tmpMat[1], tmpMat[2],
						tmpMat[4], tmpMat[5], tmpMat[6],
						tmpMat[8], tmpMat[9], tmpMat[10],
						tmpQuat, 0,
					)
				) {
					slotValid[i] = false
					continue
				}
				val px = tmpMat[3]
				val py = tmpMat[7]
				val pz = tmpMat[11]
				if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) {
					slotValid[i] = false
					continue
				}
				var qx = tmpQuat[0]
				var qy = tmpQuat[1]
				var qz = tmpQuat[2]
				var qw = tmpQuat[3]
				if (prevQuatInit[i]) {
					val dot = slotQuatX[i] * qx + slotQuatY[i] * qy + slotQuatZ[i] * qz + slotQuatW[i] * qw
					if (dot < 0f) {
						qx = -qx
						qy = -qy
						qz = -qz
						qw = -qw
					}
				} else {
					prevQuatInit[i] = true
				}
				vr.readPoseLinVel(i, tmpLinVel)
				vr.readPoseAngVel(i, tmpAngVel)
				val vx = tmpLinVel[0]
				val vy = tmpLinVel[1]
				val vz = tmpLinVel[2]
				val wx = tmpAngVel[0]
				val wy = tmpAngVel[1]
				val wz = tmpAngVel[2]
				if (!vx.isFinite() ||
					!vy.isFinite() ||
					!vz.isFinite() ||
					!wx.isFinite() ||
					!wy.isFinite() ||
					!wz.isFinite()
				) {
					slotValid[i] = false
					continue
				}
				val realUpdate = velTracker.isRealUpdate(i, vx, vy, vz, wx, wy, wz)
				slotPosX[i] = px
				slotPosY[i] = py
				slotPosZ[i] = pz
				slotQuatX[i] = qx
				slotQuatY[i] = qy
				slotQuatZ[i] = qz
				slotQuatW[i] = qw
				slotVelX[i] = vx
				slotVelY[i] = vy
				slotVelZ[i] = vz
				slotAngX[i] = wx
				slotAngY[i] = wy
				slotAngZ[i] = wz
				slotValid[i] = true
				slotSampleNs[i] = nowNs
				if (realUpdate) {
					slotRealPosX[i] = px
					slotRealPosY[i] = py
					slotRealPosZ[i] = pz
					slotRealQuatX[i] = qx
					slotRealQuatY[i] = qy
					slotRealQuatZ[i] = qz
					slotRealQuatW[i] = qw
					slotRealVelX[i] = vx
					slotRealVelY[i] = vy
					slotRealVelZ[i] = vz
					slotRealAngX[i] = wx
					slotRealAngY[i] = wy
					slotRealAngZ[i] = wz
					slotRealUpdateNs[i] = nowNs
					matchedTrackerByIndex[i]?.updateRealOpticalSnapshot(
						px,
						py,
						pz,
						qx,
						qy,
						qz,
						qw,
						vx,
						vy,
						vz,
						wx,
						wy,
						wz,
						nowNs,
					)
				}
			}
		}
		return true
	}

	private fun clearActiveTrackers() {
		synchronized(snapshotLock) {
			for (i in 0 until MAX_TRACKED_DEVICES) {
				val t = matchedTrackerByIndex[i] ?: continue
				if (t.opticalOpenVrActive) {
					t.setOpticalOpenVrActive(false)
				}
			}
		}
	}

	private fun shutdownNative() {
		val vr = synchronized(nativeRefLock) {
			val cur = native
			native = null
			cur
		} ?: return
		try {
			vr.shutdown()
		} catch (_: Throwable) {
		}
	}

	private fun clearSnapshots() {
		synchronized(snapshotLock) {
			slotValid.fill(false)
			slotConnected.fill(false)
			slotSampleNs.fill(0L)
			slotRealUpdateNs.fill(0L)
			prevQuatInit.fill(false)
			lastAppliedSampleNs.fill(0L)
			lastAppliedRealNs.fill(0L)
			velTracker.reset()
		}
	}
}

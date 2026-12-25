package dev.slimevr.desktop.platform

import dev.slimevr.VRServer.Companion.instance
import dev.slimevr.bridge.BridgeThread
import dev.slimevr.bridge.ISteamVRBridge
import dev.slimevr.desktop.platform.ProtobufMessages.*
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.TrackerStatus.Companion.getById
import dev.slimevr.tracking.trackers.TrackerUtils
import dev.slimevr.util.ann.VRServerThread
import io.eiren.util.ann.Synchronize
import io.eiren.util.ann.ThreadSafe
import io.eiren.util.collections.FastList
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.Queue
import java.util.concurrent.LinkedBlockingQueue
import kotlin.collections.HashMap

abstract class ProtobufBridge(@JvmField protected val bridgeName: String) : ISteamVRBridge {
	@JvmField
	@VRServerThread
	protected val sharedTrackers: MutableList<Tracker> = FastList()

	@ThreadSafe
	private class TimedMessage(val message: ProtobufMessage, val receivedNs: Long)

	private class DriverVelocityChangeTracker {
		private val lock = Any()
		private val hasPrev = BooleanArray(FAST_CAPACITY)
		private val prevVx = FloatArray(FAST_CAPACITY)
		private val prevVy = FloatArray(FAST_CAPACITY)
		private val prevVz = FloatArray(FAST_CAPACITY)
		private val prevWx = FloatArray(FAST_CAPACITY)
		private val prevWy = FloatArray(FAST_CAPACITY)
		private val prevWz = FloatArray(FAST_CAPACITY)
		private val overflowPrev = HashMap<Int, FloatArray>()

		fun isRealUpdate(
			trackerId: Int,
			vx: Float,
			vy: Float,
			vz: Float,
			wx: Float,
			wy: Float,
			wz: Float,
		): Boolean {
			val allZero = vx == 0f && vy == 0f && vz == 0f && wx == 0f && wy == 0f && wz == 0f
			synchronized(lock) {
				if (trackerId in 0 until FAST_CAPACITY) {
					if (allZero || !hasPrev[trackerId]) {
						hasPrev[trackerId] = true
						prevVx[trackerId] = vx
						prevVy[trackerId] = vy
						prevVz[trackerId] = vz
						prevWx[trackerId] = wx
						prevWy[trackerId] = wy
						prevWz[trackerId] = wz
						return true
					}
					if (
						vx == prevVx[trackerId] &&
						vy == prevVy[trackerId] &&
						vz == prevVz[trackerId] &&
						wx == prevWx[trackerId] &&
						wy == prevWy[trackerId] &&
						wz == prevWz[trackerId]
					) {
						return false
					}
					prevVx[trackerId] = vx
					prevVy[trackerId] = vy
					prevVz[trackerId] = vz
					prevWx[trackerId] = wx
					prevWy[trackerId] = wy
					prevWz[trackerId] = wz
					return true
				} else {
					val prev = overflowPrev[trackerId]
					if (prev == null) {
						overflowPrev[trackerId] = floatArrayOf(vx, vy, vz, wx, wy, wz)
						return true
					}
					if (allZero) {
						prev[0] = vx
						prev[1] = vy
						prev[2] = vz
						prev[3] = wx
						prev[4] = wy
						prev[5] = wz
						return true
					}
					if (
						vx == prev[0] &&
						vy == prev[1] &&
						vz == prev[2] &&
						wx == prev[3] &&
						wy == prev[4] &&
						wz == prev[5]
					) {
						return false
					}
					prev[0] = vx
					prev[1] = vy
					prev[2] = vz
					prev[3] = wx
					prev[4] = wy
					prev[5] = wz
					return true
				}
			}
		}

		fun resetTracker(trackerId: Int) {
			synchronized(lock) {
				if (trackerId in 0 until FAST_CAPACITY) {
					hasPrev[trackerId] = false
					prevVx[trackerId] = 0f
					prevVy[trackerId] = 0f
					prevVz[trackerId] = 0f
					prevWx[trackerId] = 0f
					prevWy[trackerId] = 0f
					prevWz[trackerId] = 0f
				} else {
					overflowPrev.remove(trackerId)
				}
			}
		}

		fun reset() {
			synchronized(lock) {
				hasPrev.fill(false)
				prevVx.fill(0f)
				prevVy.fill(0f)
				prevVz.fill(0f)
				prevWx.fill(0f)
				prevWy.fill(0f)
				prevWz.fill(0f)
				overflowPrev.clear()
			}
		}

		companion object {
			private const val FAST_CAPACITY = 64
		}
	}

	@ThreadSafe
	private val inputQueue: Queue<TimedMessage> = LinkedBlockingQueue()

	@ThreadSafe
	private val velocityChangeTracker = DriverVelocityChangeTracker()

	@ThreadSafe
	private val outputQueue: Queue<ProtobufMessage> = LinkedBlockingQueue()

	@Synchronize("self")
	private val remoteTrackersBySerial: MutableMap<String, Tracker> = HashMap()

	@Synchronize("self")
	private val remoteTrackersByTrackerId: MutableMap<Int, Tracker> = HashMap()

	@VRServerThread
	protected val remoteTrackerList: MutableList<Tracker> = FastList()
	private var hadNewData = false

	/**
	 * Wakes the bridge thread, implementation is platform-specific.
	 */
	@ThreadSafe
	protected abstract fun signalSend()

	@BridgeThread
	protected abstract fun sendMessageReal(message: ProtobufMessage?): Boolean

	protected var remoteProtocolVersion: Int = 0

	@BridgeThread
	protected fun messageReceived(message: ProtobufMessage) {
		val receivedNs = if (message.hasPosition()) System.nanoTime() else 0L
		inputQueue.add(TimedMessage(message, receivedNs))
	}

	@ThreadSafe
	protected fun sendMessage(message: ProtobufMessage) {
		outputQueue.add(message)
		signalSend()
	}

	@BridgeThread
	protected fun updateMessageQueue() {
		var message: ProtobufMessage?
		while ((outputQueue.poll().also { message = it }) != null) {
			if (!sendMessageReal(message)) return
		}
	}

	@VRServerThread
	override fun dataRead() {
		hadNewData = false
		var timed: TimedMessage?
		while ((inputQueue.poll().also { timed = it }) != null) {
			processMessageReceived(timed!!.message, timed!!.receivedNs)
			hadNewData = true
		}
	}

	@VRServerThread
	protected fun trackerOverrideUpdate(source: Tracker, target: Tracker) {
		target.position = source.position
		target.setRotation(source.getRotation())
		target.status = source.status
		target.setVelocity(source.getVelocity())
		target.batteryLevel = source.batteryLevel
		target.batteryVoltage = source.batteryVoltage
		target.dataTick()
	}

	@VRServerThread
	override fun dataWrite() {
		if (!hadNewData) {
			// Don't write anything if no message were received, we
			// always process at the
			// speed of the other side
			return
		}
		for (tracker in sharedTrackers) {
			writeTrackerUpdate(tracker)
			writeBatteryUpdate(tracker)
		}
	}

	@VRServerThread
	protected fun writeTrackerUpdate(localTracker: Tracker) {
		val builder = ProtobufMessages.Position.newBuilder()
			.setTrackerId(localTracker.id)

		if (localTracker.hasPosition) {
			val pos = localTracker.position
			builder.setX(pos.x)
			builder.setY(pos.y)
			builder.setZ(pos.z)
		}

		if (localTracker.hasRotation) {
			val rot = localTracker.getRotation()
			builder.setQx(rot.x)
			builder.setQy(rot.y)
			builder.setQz(rot.z)
			builder.setQw(rot.w)
		}

		if (localTracker.hasVelocity) {
			val vel = localTracker.getVelocity()
			builder.setVx(vel.x)
			builder.setVy(vel.y)
			builder.setVz(vel.z)
		}

		sendMessage(
			ProtobufMessage.newBuilder()
				.setPosition(builder)
				.build(),
		)
	}

	@VRServerThread
	protected open fun writeBatteryUpdate(localTracker: Tracker) {
		return
	}

	@VRServerThread
	protected fun processMessageReceived(message: ProtobufMessage?) = processMessageReceived(message, System.nanoTime())

	@VRServerThread
	protected fun processMessageReceived(message: ProtobufMessage?, arrivalNs: Long) {
		// if(!message.hasPosition())
		// LogManager.log.info("[" + bridgeName + "] MSG: " + message);
		if (message!!.hasPosition()) {
			positionReceived(message.position, arrivalNs)
		} else if (message.hasUserAction()) {
			userActionReceived(message.userAction)
		} else if (message.hasTrackerStatus()) {
			trackerStatusReceived(message.trackerStatus)
		} else if (message.hasTrackerAdded()) {
			trackerAddedReceived(message.trackerAdded)
		} else if (message.hasBattery()) {
			batteryReceived(message.battery)
		} else if (message.hasVersion()) {
			versionReceived(message.version)
		}
	}

	@VRServerThread
	protected open fun shouldSuppressDriverPose(tracker: Tracker, positionMessage: ProtobufMessages.Position): Boolean = false

	@VRServerThread
	protected open fun onRemoteTrackerAdded(tracker: Tracker, serial: String) {
		return
	}

	@VRServerThread
	protected open fun onRemoteTrackersCleared() {
		return
	}

	@VRServerThread
	protected fun positionReceived(positionMessage: ProtobufMessages.Position) = positionReceived(positionMessage, System.nanoTime())

	@VRServerThread
	protected fun positionReceived(positionMessage: ProtobufMessages.Position, arrivalNs: Long) {
		val tracker = getInternalRemoteTrackerById(positionMessage.trackerId) ?: return
		if (shouldSuppressDriverPose(tracker, positionMessage)) {
			return
		}
		if (positionMessage.hasX()) {
			tracker
				.position = Vector3(
				positionMessage.x,
				positionMessage.y,
				positionMessage.z,
			)
		}
		tracker
			.setRotation(
				Quaternion(
					positionMessage.qw,
					positionMessage.qx,
					positionMessage.qy,
					positionMessage.qz,
				),
			)
		val pos = tracker.position
		val px = pos.x
		val py = pos.y
		val pz = pos.z
		val hasLinVel = positionMessage.hasVx() && positionMessage.hasVy() && positionMessage.hasVz()
		val hasAngVel = positionMessage.hasWx() && positionMessage.hasWy() && positionMessage.hasWz()
		if (hasLinVel && hasAngVel) {
			val vx = positionMessage.vx
			val vy = positionMessage.vy
			val vz = positionMessage.vz
			val wx = positionMessage.wx
			val wy = positionMessage.wy
			val wz = positionMessage.wz
			if (vx.isFinite() && vy.isFinite() && vz.isFinite() && wx.isFinite() && wy.isFinite() && wz.isFinite()) {
				tracker.setRawOpticalLinearVelocity(vx, vy, vz)
				tracker.setRawOpticalAngularVelocity(wx, wy, wz)
				tracker.setVelocity(Vector3(vx, vy, vz))
				if (velocityChangeTracker.isRealUpdate(positionMessage.trackerId, vx, vy, vz, wx, wy, wz)) {
					val tickNs = if (arrivalNs != 0L) arrivalNs else System.nanoTime()
					tracker.updateRealOpticalSnapshot(
						px,
						py,
						pz,
						positionMessage.qx,
						positionMessage.qy,
						positionMessage.qz,
						positionMessage.qw,
						vx,
						vy,
						vz,
						wx,
						wy,
						wz,
						tickNs,
					)
				}
				tracker.setOpticalOpenVrActive(true)
				tracker.dataTick()
				return
			}
		}
		velocityChangeTracker.resetTracker(positionMessage.trackerId)
		if (tracker.opticalOpenVrActive) {
			tracker.setOpticalOpenVrActive(false)
		} else if (tracker.rawOptAngVelX != 0f || tracker.rawOptAngVelY != 0f || tracker.rawOptAngVelZ != 0f) {
			tracker.setRawOpticalAngularVelocity(0f, 0f, 0f)
		}
		if (hasLinVel) {
			val vx = positionMessage.vx
			val vy = positionMessage.vy
			val vz = positionMessage.vz
			if (vx.isFinite() && vy.isFinite() && vz.isFinite()) {
				tracker.setRawOpticalLinearVelocity(vx, vy, vz)
				tracker.setVelocity(Vector3(vx, vy, vz))
			} else {
				tracker.setRawOpticalLinearVelocity(0f, 0f, 0f)
				tracker.setVelocity(Vector3.NULL)
			}
		} else {
			tracker.setRawOpticalLinearVelocity(0f, 0f, 0f)
			tracker.setVelocity(Vector3.NULL)
		}
		tracker.dataTick()
	}

	@VRServerThread
	protected open fun versionReceived(versionMessage: Version) {
		remoteProtocolVersion = versionMessage.protocolVersion
		if (remoteProtocolVersion == PROTOCOL_VERSION) {
			LogManager.info("[ProtobufBridge] Driver protocol version matches the server protocol version: $remoteProtocolVersion")
		} else {
			LogManager.warning("[ProtobufBridge] Driver protocol version ($remoteProtocolVersion) doesn't match the server protocol version ($PROTOCOL_VERSION)")
		}
	}

	@VRServerThread
	protected open fun batteryReceived(batteryMessage: Battery) {
		return
	}

	@VRServerThread
	protected abstract fun createNewTracker(trackerAdded: TrackerAdded): Tracker

	@VRServerThread
	protected fun trackerAddedReceived(trackerAdded: TrackerAdded) {
		var tracker = getInternalRemoteTrackerById(trackerAdded.trackerId)
		if (tracker != null) {
			// TODO reinit?
			return
		}
		tracker = createNewTracker(trackerAdded)
		synchronized(remoteTrackersBySerial) {
			remoteTrackersBySerial.put(tracker!!.name, tracker)
		}
		synchronized(remoteTrackersByTrackerId) {
			remoteTrackersByTrackerId.put(tracker!!.trackerNum, tracker)
		}
		remoteTrackerList.add(tracker!!)
		onRemoteTrackerAdded(tracker!!, trackerAdded.trackerSerial)
		instance.registerTracker(tracker!!)
	}

	@VRServerThread
	protected fun userActionReceived(userAction: ProtobufMessages.UserAction) {
		val resetSourceName = String.format("%s: %s", resetSourceNamePrefix, bridgeName)
		when (userAction.name) {
			"reset" -> // TODO : Check pose field
				instance.resetTrackersFull(resetSourceName)

			"fast_reset" -> instance.resetTrackersYaw(resetSourceName)

			"mounting_reset" -> instance.resetTrackersMounting(resetSourceName)

			"feet_mounting_reset" -> instance.resetTrackersMounting(
				resetSourceName,
				TrackerUtils.feetsBodyParts,
			)

			"pause_tracking" ->
				instance
					.togglePauseTracking(resetSourceName)
		}
	}

	@VRServerThread
	protected fun trackerStatusReceived(trackerStatus: ProtobufMessages.TrackerStatus) {
		val tracker = getInternalRemoteTrackerById(trackerStatus.trackerId)
		if (tracker != null) {
			tracker.status = getById(trackerStatus.statusValue)!!
		}
	}

	@ThreadSafe
	protected fun getInternalRemoteTrackerById(trackerId: Int): Tracker? {
		synchronized(remoteTrackersByTrackerId) {
			return remoteTrackersByTrackerId[trackerId]
		}
	}

	@VRServerThread
	protected fun reconnected() {
		for (tracker in sharedTrackers) {
			val builder = TrackerAdded
				.newBuilder()
				.setTrackerId(tracker.id)
				.setTrackerName(tracker.name)
				.setTrackerSerial(tracker.name)
				.setTrackerRole(tracker.trackerPosition!!.trackerRole!!.id)
			sendMessage(ProtobufMessage.newBuilder().setTrackerAdded(builder).build())
		}
	}

	@VRServerThread
	protected fun disconnected() {
		velocityChangeTracker.reset()
		synchronized(remoteTrackersByTrackerId) {
			for ((_, value) in remoteTrackersByTrackerId) {
				value.status = TrackerStatus.DISCONNECTED
				value.setOpticalOpenVrActive(false)
			}
		}
		onRemoteTrackersCleared()
	}

	@VRServerThread
	override fun addSharedTracker(tracker: Tracker?) {
		if (sharedTrackers.contains(tracker) || tracker == null) return
		sharedTrackers.add(tracker)
		val builder = TrackerAdded
			.newBuilder()
			.setTrackerId(tracker.id)
			.setTrackerName(tracker.name)
			.setTrackerSerial(tracker.name)
			.setTrackerRole(tracker.trackerPosition!!.trackerRole!!.id)
		sendMessage(ProtobufMessage.newBuilder().setTrackerAdded(builder).build())
	}

	@VRServerThread
	override fun removeSharedTracker(tracker: Tracker?) {
		// Remove shared tracker
		sharedTrackers.remove(tracker)

		// Set the tracker's status as disconnected
		val statusBuilder = ProtobufMessages.TrackerStatus
			.newBuilder()
			.setTrackerId(tracker!!.id)
		statusBuilder.setStatus(ProtobufMessages.TrackerStatus.Status.DISCONNECTED)
		sendMessage(ProtobufMessage.newBuilder().setTrackerStatus(statusBuilder).build())
	}

	companion object {
		private const val resetSourceNamePrefix = "ProtobufBridge"
		private const val PROTOCOL_VERSION = 2
	}
}

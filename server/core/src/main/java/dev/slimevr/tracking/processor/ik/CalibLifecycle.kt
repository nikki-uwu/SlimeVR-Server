package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkHeadingManager.CalibRecMeta
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit

/**
 * One transaction across Setup, Proportions and Auto-Mount. All methods except Job.run
 * execute on the server thread. No callback from the solver touches a live tracker.
 */
internal class CalibLifecycle(private val manager: IkHeadingManager) {
	enum class Mode { SETUP, PROPORTIONS, MOUNTING }

	private class Job(val epoch: Long, val swaps: Boolean, private var input: CalibBatch?) : Runnable {
		@Volatile
		var result: CalibResult? = null
			private set

		override fun run() {
			val completed = try {
				IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.CALIB_SOLVER)
				checkNotNull(input).solve()
			} catch (e: Exception) {
				failure("Calibration failed (${e.javaClass.simpleName})")
			} finally {
				input = null
			}
			result = completed
		}
	}

	companion object {
		private fun failure(reason: String) = CalibResult(
			ContinuousMountingCalibrator.invalid(reason),
			PhysicsProportionsCalibrator.failure(reason),
		)
	}

	private val s = manager.skeleton
	private val solver = Executors.newSingleThreadExecutor { task ->
		Thread(task, "CALIB_SOLVER").apply {
			isDaemon = true
			priority = Thread.MIN_PRIORITY
		}
	}
	private var epoch = 0L
	private var owner: Mode? = null
	private var binding: CalibBindings? = null
	private var job: Job? = null
	private var task: Future<*>? = null
	private var recording = false
	private var started = Long.MIN_VALUE
	private var closed = false
	var paused = false
		private set

	private fun pause(value: Boolean) {
		if (paused == value) return
		paused = value
		manager.syncCalibrationPause()
	}

	private fun start(mode: Mode) {
		invalidate()
		owner = mode
		binding = CalibBindings(s)
		started = Long.MIN_VALUE
		pause(true)
		manager.liveSwapMonitor.reset()
		recording = true
		when (mode) {
			Mode.SETUP -> manager.firstTimeSetup.start(s)
			Mode.PROPORTIONS -> manager.proportions.startCapture()
			Mode.MOUNTING -> manager.mounting.start()
		}
		meta(mode, CalibRecMeta())
		if (s.humanPoseManager.server != null) {
			s.highRateRecorder.startCalibRecording(mode.name.lowercase())
		}
	}

	private fun meta(mode: Mode, value: CalibRecMeta) {
		when (mode) {
			Mode.SETUP -> manager.setupRecMeta = value
			Mode.PROPORTIONS -> manager.propRecMeta = value
			Mode.MOUNTING -> manager.mountRecMeta = value
		}
	}

	private fun finishRecording(mode: Mode, automatic: Boolean) {
		if (!recording) return
		recording = false
		meta(mode, CalibRecMeta(s.highRateRecorder.stopCalibRecording(), automatic))
	}

	private fun stop(mode: Mode, automatic: Boolean, swaps: Boolean) {
		if (!paused || job != null) return
		finishRecording(mode, automatic)
		val current = binding
		if (current == null || !current.matches()) {
			reject(mode)
			return
		}
		val est = manager.trackerPositionEstimator
		val batch = when (mode) {
			Mode.SETUP -> manager.firstTimeSetup.freeze(current.geometry, est)
			Mode.PROPORTIONS -> manager.proportions.freeze(current.geometry, ContinuousMountingCalibrator.extractOtpePriorContext(est))
			Mode.MOUNTING -> manager.mounting.freeze(current.geometry, ContinuousMountingCalibrator.extractOtpePriorContext(est))
		}
		val request = Job(epoch, swaps, batch)
		job = request
		task = solver.submit(request)
	}

	fun gap() {
		if (!paused || job != null) return
		when (owner) {
			Mode.MOUNTING -> manager.mounting.onTrackingPausedOrHmdOutage()
			Mode.PROPORTIONS -> manager.proportions.frames?.gap()
			Mode.SETUP -> manager.firstTimeSetup.onTrackingPausedOrHmdOutage()
			null -> Unit
		}
	}

	fun tick(now: Long, tracking: Boolean) {
		val mode = owner ?: return
		if (!paused) return
		if (binding?.matches() != true) {
			if (job == null) finishRecording(mode, false)
			reject(mode)
			return
		}
		if (job == null) {
			if (started == Long.MIN_VALUE) started = now
			if (now - started >= IkHeadingManager.MAX_CALIB_DURATION_NS) {
				stop(mode, true, false)
			} else if (!tracking) {
				gap()
			} else {
				when (mode) {
					Mode.SETUP -> manager.firstTimeSetup.captureTickFromSkeleton(s, now)
					Mode.PROPORTIONS -> manager.proportions.captureTickFromSkeleton(s, now)
					Mode.MOUNTING -> manager.mounting.tickFromSkeleton(s, now)
				}
			}
		} else {
			poll()
		}
	}

	internal fun awaitActiveSolveJobReadyForTest(timeoutMs: Long = 5_000L): Boolean {
		val pending = task ?: return job?.result != null
		try {
			pending.get(timeoutMs, TimeUnit.MILLISECONDS)
		} catch (_: Exception) {
			return false
		}
		return job?.result != null
	}

	/** Consume a completed transfer at most once. Never wait, even if a task is being cancelled. */
	fun poll() {
		val request = job ?: return
		val value = request.result ?: return
		val mode = owner ?: return
		if (s.getPauseTracking() || (manager.hmdRecenterGuard.isStabilizing && mode == Mode.MOUNTING && value.mount.valid)) return
		job = null
		task = null
		if (request.epoch != epoch || binding?.matches(committing = true) != true) {
			reject(mode)
			return
		}
		try {
			when (mode) {
				Mode.SETUP -> manager.firstTimeSetup.finish(value)

				Mode.PROPORTIONS -> manager.proportions.finish(value)

				Mode.MOUNTING -> {
					val out = manager.mounting.apply(value.mount, s, manager.trackerPositionEstimator, request.swaps)
					if (out.valid) {
						val changed = binding!!.changedSlots()
						manager.completeCalibration(
							applied = CalibCommit(true, out.rolesSwappedToCanonical, out.solvedStrapGamma),
							changed = changed,
							polarityO24Idx = out.accelPolarityO24Idx,
							polarityQuarantinedMask = out.accelPolarityQuarantinedMask,
							polarityEvaluatedMask = out.accelPolarityEvaluatedMask,
							polarityRawSlotForCanonical = out.rawSlotForCanonical,
							polarityRolesSwappedToCanonical = out.rolesSwappedToCanonical,
						)
						binding = if (out.swapCandidates.isEmpty()) null else CalibBindings(s)
					} else {
						binding = null
					}
				}
			}
		} finally {
			pause(false)
		}
	}

	fun action(mode: Mode, action: String, mounts: Boolean = true, swaps: Boolean? = null) {
		if (closed) return
		if (action == "start") {
			start(mode)
			return
		}
		if (owner != mode) return
		when (action) {
			"stop" -> stop(mode, false, swaps == true)

			"cancel" -> {
				invalidate()
				meta(mode, CalibRecMeta())
			}

			"apply" -> {
				if (paused || binding == null || s.getPauseTracking() || manager.hmdRecenterGuard.isStabilizing) return
				if (binding?.matches(committing = true) != true) {
					reject(mode)
					return
				}
				val needPause = if (mode == Mode.MOUNTING) swaps == true else (mounts || swaps != false)
				if (needPause) pause(true)
				try {
					val est = manager.trackerPositionEstimator
					var applied: CalibCommit? = null
					var polO24: IntArray? = null
					var polQuarMask = 0
					var polEvalMask = 0
					var polRawSlot: IntArray? = null
					var polSwapped = false
					when (mode) {
						Mode.SETUP -> {
							applied = manager.firstTimeSetup.commit(s, est, mounts, swaps)
							if (applied != null) {
								polO24 = manager.firstTimeSetup.lastAppliedPolarityO24Idx
								polQuarMask = manager.firstTimeSetup.lastAppliedPolarityQuarantinedMask
								polEvalMask = manager.firstTimeSetup.lastAppliedPolarityEvaluatedMask
								polRawSlot = manager.firstTimeSetup.lastAppliedPolarityRawSlotForCanonical
								polSwapped = manager.firstTimeSetup.lastAppliedPolarityRolesSwapped
							}
						}

						Mode.PROPORTIONS -> {
							applied = manager.proportions.commit(s, est, mounts, swaps == true)
							if (applied != null) {
								polO24 = manager.proportions.lastAppliedPolarityO24Idx
								polQuarMask = manager.proportions.lastAppliedPolarityQuarantinedMask
								polEvalMask = manager.proportions.lastAppliedPolarityEvaluatedMask
								polRawSlot = manager.proportions.lastAppliedPolarityRawSlotForCanonical
								polSwapped = manager.proportions.lastAppliedRolesSwapped
							}
						}

						Mode.MOUNTING -> {
							val out = manager.mounting.applyLastOutcomeSwaps(s, est, swaps == true)
							if (swaps == true && out != null && out.valid) {
								polO24 = out.accelPolarityO24Idx
								polQuarMask = out.accelPolarityQuarantinedMask
								polEvalMask = out.accelPolarityEvaluatedMask
								polRawSlot = out.rawSlotForCanonical
								polSwapped = out.rolesSwappedToCanonical
								applied = CalibCommit(true, out.rolesSwappedToCanonical, out.solvedStrapGamma)
							} else if (swaps != true && out != null) {
								binding = null
							}
						}
					}
					if (applied != null) {
						val changed = binding!!.changedSlots()
						manager.completeCalibration(
							applied = applied,
							changed = changed,
							polarityO24Idx = polO24,
							polarityQuarantinedMask = polQuarMask,
							polarityEvaluatedMask = polEvalMask,
							polarityRawSlotForCanonical = polRawSlot,
							polarityRolesSwappedToCanonical = polSwapped,
						)
						binding = null
					}
				} finally {
					if (needPause) pause(false)
				}
			}
		}
	}

	private fun reject(mode: Mode) {
		val result = failure("Tracker assignments or calibration changed. Start a new capture.")
		invalidate()
		when (mode) {
			Mode.MOUNTING -> manager.mounting.finish(result.mount)
			Mode.PROPORTIONS -> manager.proportions.finish(result)
			Mode.SETUP -> manager.firstTimeSetup.finish(result)
		}
	}

	fun invalidate() {
		epoch++
		val mode = owner
		owner = null
		binding = null
		if (mode != null && recording) finishRecording(mode, false)
		task?.cancel(true)
		task = null
		job = null
		manager.mounting.cancel()
		manager.proportions.cancelCapture()
		manager.firstTimeSetup.cancel()
		pause(false)
	}

	fun shutdown() {
		closed = true
		invalidate()
		solver.shutdownNow()
	}
}

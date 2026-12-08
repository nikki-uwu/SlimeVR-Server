import { useEffect, useRef, useState } from 'react';
import classNames from 'classnames';
import { useLocalization } from '@fluent/react';
import { Typography } from '@/components/commons/Typography';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { ProgressBar } from '@/components/commons/ProgressBar';
import { Tooltip } from '@/components/commons/Tooltip';
import { Button } from '@/components/commons/Button';
import { GearIcon } from '@/components/commons/icon/GearIcon';
import { FullResetIcon } from '@/components/commons/icon/ResetIcon';
import { RecordIcon } from '@/components/commons/icon/RecordIcon';
import { SkiIcon } from '@/components/commons/icon/SkiIcon';
import { CloseIcon } from '@/components/commons/icon/CloseIcon';
import { CheckIcon } from '@/components/commons/icon/CheckIcon';
import {
  useSmartTracking,
  TrackerPositionSnapshot,
} from '@/hooks/smart-tracking';
import { useConfig } from '@/hooks/config';
import { restartAndPlay, scaledProportionsClick } from '@/sounds/sounds';
import { SmartTrackingSettingsModal } from './SmartTrackingSettingsModal';
import { PhysicsProportionsModal } from './PhysicsProportionsModal';
import { CalibRecordingSavedBanner } from './CalibRecordingSavedBanner';

function computeStrapProgress(strap: TrackerPositionSnapshot): number {
  if (strap.allGreen) return 1;
  if (!strap.edges || strap.edges.length === 0) return 0;
  let sum = 0;
  for (const e of strap.edges) {
    if (e.green) {
      sum += 1;
    } else {
      const eigFrac = Math.min(1, Math.max(0, e.minEig / 40.0));
      sum += eigFrac * 0.9;
    }
  }
  return Math.min(0.99, sum / strap.edges.length);
}

function formatDuration(sec: number): string {
  const s = Number.isFinite(sec) ? Math.max(0, Math.floor(sec)) : 0;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export function SmartTrackingBar() {
  const { l10n } = useLocalization();
  const { config: guiConfig } = useConfig();
  const {
    available,
    status,
    updateConfig,
    resetStraps,
    proportionsAction,
    recorderAction,
    startAutoMount,
    stopAutoMount,
    applyAutoMountSwaps,
    cancelAutoMount,
  } = useSmartTracking();

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [proportionsOpen, setProportionsOpen] = useState(false);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [dismissedMountSummary, setDismissedMountSummary] = useState<
    string | null
  >(null);
  const prevAllGreenRef = useRef<boolean | null>(null);
  const prevStandLockedRef = useRef<boolean | null>(null);

  // Soft audio chime once when online tracker position estimation transitions from Learning -> Ready
  useEffect(() => {
    if (!status) return;
    const nowGreen = status.strapSelfId.allGreen;
    if (
      prevAllGreenRef.current === false &&
      nowGreen === true &&
      !status.strapSelfId.warmStarted &&
      guiConfig?.feedbackSound
    ) {
      restartAndPlay(scaledProportionsClick, guiConfig.feedbackSoundVolume);
    }
    prevAllGreenRef.current = nowGreen;
  }, [
    status?.strapSelfId.allGreen,
    status?.strapSelfId.warmStarted,
    guiConfig?.feedbackSound,
    guiConfig?.feedbackSoundVolume,
  ]);

  // Soft audio cue when Auto Mount locks upright standing pose -> ready to squat!
  useEffect(() => {
    const m = status?.mounting;
    if (!m) {
      prevStandLockedRef.current = null;
      return;
    }
    const active = m.state !== 'IDLE';
    if (
      active &&
      prevStandLockedRef.current === false &&
      m.standLocked === true &&
      guiConfig?.feedbackSound
    ) {
      restartAndPlay(scaledProportionsClick, guiConfig.feedbackSoundVolume);
    }
    prevStandLockedRef.current = active ? m.standLocked : false;
  }, [
    status?.mounting?.state,
    status?.mounting?.standLocked,
    guiConfig?.feedbackSound,
    guiConfig?.feedbackSoundVolume,
  ]);

  if (!available || !status) return null;

  const {
    config,
    autoHeading,
    strapSelfId,
    rigidSpineIk,
    proportions,
    recorder,
    mounting,
  } = status;

  const sharkBypassed = config.sharkEnabled === false;
  const cardToggleDisabled = sharkBypassed;

  const mountingActive = !!mounting && mounting.state !== 'IDLE';
  const mountResultKey = mounting?.lastResult
    ? `${mounting.lastResult.summary}|${mounting.savedRecordingName ?? ''}`
    : null;
  const showMountResult =
    !!mounting &&
    mounting.state === 'IDLE' &&
    mountResultKey !== null &&
    mountResultKey !== dismissedMountSummary;

  const strapProgress = computeStrapProgress(strapSelfId);
  const strapPct = Math.round(strapProgress * 100);
  const strapWaitingReset =
    !sharkBypassed &&
    strapSelfId.enabled &&
    !strapSelfId.allGreen &&
    !strapSelfId.warmStarted &&
    (strapSelfId.waitingForReset ??
      (strapSelfId.tAccumS < 0.5 && strapSelfId.warmupRemainingS > 0));
  const strapLearning =
    !sharkBypassed &&
    strapSelfId.enabled &&
    !strapSelfId.allGreen &&
    !strapSelfId.warmStarted &&
    !strapWaitingReset;

  const headingStatusLabel = (() => {
    if (sharkBypassed) {
      return {
        dot: 'bg-background-30',
        text: l10n.getString('home-smart_tracking-status-bypassed'),
      };
    }
    if (!config.autoHeadingEnabled || autoHeading.state === 'OFF') {
      return {
        dot: 'bg-background-30',
        text: l10n.getString('home-smart_tracking-status-off'),
      };
    }
    if (autoHeading.state === 'PAUSED_CALIB') {
      return {
        dot: 'bg-status-warning',
        text: l10n.getString('home-smart_tracking-status-paused_calib'),
      };
    }
    if (autoHeading.state === 'UNAVAILABLE') {
      return {
        dot: 'bg-background-30',
        text: l10n.getString('home-smart_tracking-status-unavailable'),
      };
    }
    if (autoHeading.state === 'PAUSED_POSTURE') {
      return {
        dot: 'bg-status-warning',
        text: l10n.getString('home-smart_tracking-status-paused_posture'),
      };
    }
    if (autoHeading.state === 'WARMING') {
      return {
        dot: 'bg-status-warning',
        text: l10n.getString('home-smart_tracking-status-warming'),
      };
    }
    if (
      autoHeading.state === 'CORRECTING' ||
      autoHeading.state === 'MONITORING' ||
      autoHeading.state === 'ACTIVE' ||
      autoHeading.state === 'SHADOW'
    ) {
      return {
        dot: 'bg-status-success',
        text: l10n.getString('home-smart_tracking-status-active'),
      };
    }
    return {
      dot: 'bg-background-30',
      text: l10n.getString('home-smart_tracking-status-standby'),
    };
  })();

  const rigidSpineStatus = (() => {
    if (sharkBypassed) {
      return {
        dot: 'bg-background-30',
        text: l10n.getString('home-smart_tracking-status-bypassed'),
      };
    }
    if (!config.rigidSpineIkEnabled) {
      return {
        dot: 'bg-background-30',
        text: l10n.getString('home-smart_tracking-status-stock_fk'),
      };
    }
    if (rigidSpineIk.pausedForAutoBone) {
      return {
        dot: 'bg-status-warning',
        text: l10n.getString('home-smart_tracking-status-paused'),
      };
    }
    if (rigidSpineIk.active) {
      return {
        dot: 'bg-status-success',
        text: l10n.getString('home-smart_tracking-status-active'),
      };
    }
    return {
      dot: 'bg-status-warning',
      text: l10n.getString('home-smart_tracking-status-standby'),
    };
  })();

  const handleToggle = async (
    key:
      | 'autoHeadingEnabled'
      | 'strapAdaptationEnabled'
      | 'rigidSpineIkEnabled',
    next: boolean
  ) => {
    if (sharkBypassed) return;
    setBusyKey(key);
    try {
      await updateConfig({ [key]: next });
    } finally {
      setBusyKey(null);
    }
  };

  const handleStrapReset = async () => {
    if (sharkBypassed) return;
    setBusyKey('strapReset');
    try {
      await resetStraps();
    } finally {
      setBusyKey(null);
    }
  };

  const handleRecorderToggle = async () => {
    setBusyKey('recorder');
    try {
      await recorderAction(recorder.recording ? 'stop' : 'start');
    } finally {
      setBusyKey(null);
    }
  };

  const handleAutoMountPrimary = async () => {
    setBusyKey('mounting');
    try {
      if (mountingActive) {
        await stopAutoMount();
      } else {
        setDismissedMountSummary(null);
        await startAutoMount();
      }
    } finally {
      setBusyKey(null);
    }
  };

  const handleAutoMountCancel = async () => {
    setBusyKey('mounting');
    try {
      await cancelAutoMount();
    } finally {
      setBusyKey(null);
    }
  };

  const handleAutoMountSwaps = async (applySwaps: boolean) => {
    setBusyKey('mounting');
    try {
      await applyAutoMountSwaps(applySwaps);
    } finally {
      setBusyKey(null);
    }
  };

  const mountPerTrackerTooltip =
    mounting && mounting.perTracker && mounting.perTracker.length > 0
      ? mounting.perTracker
          .map(
            (t) =>
              `${t.bodyPart}: ${Math.round(t.peakTiltDeg)} deg${t.confident ? ' OK' : ''}`
          )
          .join(' | ')
      : '';

  const bypassedTooltipText = l10n.getString(
    'home-smart_tracking-settings-master_shark_off_note'
  );

  const headingTooltipText = sharkBypassed
    ? bypassedTooltipText
    : config.autoHeadingEnabled
      ? `${autoHeading.state} | max ${autoHeading.maxAppliedDeg.toFixed(1)} deg | upright ${Math.round(
          autoHeading.uprightFrac * 100
        )}% (Stock Stay Aligned auto-paused)`
      : l10n.getString('home-smart_tracking-auto_heading-tooltip');

  const strapTooltipText = sharkBypassed
    ? bypassedTooltipText
    : strapSelfId.edges && strapSelfId.edges.length > 0
      ? strapSelfId.edges
          .map(
            (e) =>
              `${e.name}: ${e.green ? 'OK' : `${Math.min(99, Math.round((e.minEig / 40) * 100))}%`}`
          )
          .join(' | ')
      : l10n.getString('home-smart_tracking-strap-tooltip');

  const rigidSpineTooltipText = sharkBypassed
    ? bypassedTooltipText
    : `AnalyticalSmoothSpine curved-beam IK (0-weight, ${Math.round(rigidSpineIk.fsHz || 200)} Hz - ${rigidSpineIk.lastStepMs.toFixed(2)} ms)`;

  const bypassedBadge = (
    <div className="inline-flex items-center gap-1.5 text-standard-bold text-background-20 bg-background-50 rounded-md px-2 py-0.5">
      <span className="w-2 h-2 rounded-full bg-background-30 flex-shrink-0" />
      <span>{l10n.getString('home-smart_tracking-status-bypassed')}</span>
    </div>
  );

  return (
    <div className="flex flex-col gap-2 pt-2">
      {settingsOpen && (
        <SmartTrackingSettingsModal
          isOpen={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          onOpenProportions={() => {
            setSettingsOpen(false);
            setProportionsOpen(true);
          }}
        />
      )}
      {proportionsOpen && (
        <PhysicsProportionsModal
          isOpen={proportionsOpen}
          onClose={() => setProportionsOpen(false)}
        />
      )}

      {/* Section divider header matching Home.tsx "Assigned trackers" */}
      <div className="flex w-full gap-2 items-center px-4 h-6">
        <Typography color="secondary" id="home-smart_tracking" />
        <div className="bg-background-50 h-[2px] rounded-lg flex-grow" />

        {/* Native Auto Mount Start / Stop & Apply pill + Cancel button */}
        {mounting && (
          <div className="flex items-center gap-1">
            <Tooltip
              preferedDirection="bottom"
              content={
                <Typography
                  id={
                    mountingActive
                      ? 'home-smart_tracking-auto_mount-stop_tooltip'
                      : 'home-smart_tracking-auto_mount-start_tooltip'
                  }
                />
              }
            >
              <button
                type="button"
                disabled={busyKey === 'mounting'}
                onClick={handleAutoMountPrimary}
                className={classNames(
                  'flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg text-standard-bold transition-colors cursor-pointer',
                  mountingActive
                    ? 'bg-accent-background-30 text-background-10 hover:bg-accent-background-20'
                    : 'bg-background-60 text-background-20 hover:bg-background-50 hover:text-background-10'
                )}
              >
                {mountingActive ? (
                  <span className="w-2 h-2 rounded-full bg-status-success animate-pulse" />
                ) : (
                  <span className="fill-current flex items-center">
                    <SkiIcon size={13} />
                  </span>
                )}
                <span>
                  {mountingActive
                    ? l10n.getString(
                        'home-smart_tracking-auto_mount-stop_apply'
                      )
                    : l10n.getString('home-smart_tracking-auto_mount')}
                </span>
              </button>
            </Tooltip>
            {mountingActive && (
              <Tooltip
                preferedDirection="bottom"
                content={
                  <Typography id="home-smart_tracking-auto_mount-cancel" />
                }
              >
                <button
                  type="button"
                  disabled={busyKey === 'mounting'}
                  onClick={handleAutoMountCancel}
                  aria-label={l10n.getString(
                    'home-smart_tracking-auto_mount-cancel'
                  )}
                  className="w-5 h-5 rounded-full bg-background-60 hover:bg-background-50 flex items-center justify-center cursor-pointer transition-colors"
                >
                  <CloseIcon size={16} className="stroke-background-20" />
                </button>
              </Tooltip>
            )}
          </div>
        )}

        {/* Compact 200Hz recorder toggle pill */}
        <Tooltip
          preferedDirection="bottom"
          content={
            <Typography
              id={
                recorder.recording
                  ? 'home-smart_tracking-record_200hz-stop'
                  : 'home-smart_tracking-record_200hz-start'
              }
            />
          }
        >
          <button
            type="button"
            disabled={busyKey === 'recorder'}
            onClick={handleRecorderToggle}
            className={classNames(
              'flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg text-standard-bold transition-colors cursor-pointer',
              recorder.recording
                ? 'bg-status-critical bg-opacity-20 text-status-critical hover:bg-opacity-30'
                : 'bg-background-60 text-background-20 hover:bg-background-50 hover:text-background-10'
            )}
          >
            {recorder.recording ? (
              <span className="w-2 h-2 rounded-full bg-status-critical animate-pulse" />
            ) : (
              <span className="fill-current flex items-center">
                <RecordIcon width={12} />
              </span>
            )}
            <span>
              {recorder.recording
                ? formatDuration(recorder.elapsedSec)
                : l10n.getString('home-smart_tracking-record_200hz')}
            </span>
          </button>
        </Tooltip>

        {/* Settings modal trigger matching LayoutIcon in Home.tsx */}
        <Tooltip
          preferedDirection="bottom"
          content={<Typography id="home-smart_tracking-settings-title" />}
        >
          <div
            className="fill-background-30 hover:fill-background-20 cursor-pointer flex items-center"
            onClick={() => setSettingsOpen(true)}
          >
            <GearIcon size={16} />
          </div>
        </Tooltip>
      </div>

      {/* Slim 1-line Auto Mount live status banner (only while active) */}
      {mountingActive && mounting && (
        <Tooltip
          preferedDirection="bottom"
          disabled={!mountPerTrackerTooltip}
          content={<Typography>{mountPerTrackerTooltip}</Typography>}
        >
          <div className="mx-5 bg-background-60 rounded-lg px-3.5 py-1.5 flex flex-wrap items-center justify-between gap-2 border border-accent-background-20 border-opacity-50">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className={classNames(
                  'w-2 h-2 rounded-full flex-shrink-0',
                  mounting.state === 'CAPTURING' || mounting.state === 'MOVING'
                    ? 'bg-status-success animate-pulse'
                    : 'bg-status-warning animate-pulse'
                )}
              />
              <Typography truncate>
                {mounting.state === 'SETTLING'
                  ? l10n.getString('home-smart_tracking-auto_mount-settling')
                  : mounting.state === 'STANDING' ||
                      mounting.state === 'STAND_LOCK'
                    ? l10n.getString('home-smart_tracking-auto_mount-standing')
                    : l10n.getString(
                        'home-smart_tracking-auto_mount-capturing'
                      )}
              </Typography>
            </div>
            <div className="flex items-center gap-2 flex-wrap flex-shrink-0">
              <Typography color="secondary">
                {`${formatDuration(mounting.elapsedSec)} / 05:00`}
              </Typography>
              {(mounting.state === 'CAPTURING' ||
                mounting.state === 'MOVING') && (
                <>
                  <Typography color="secondary">|</Typography>
                  <Typography color="secondary" bold>
                    {l10n.getString('home-smart_tracking-auto_mount-peak', {
                      deg: Math.round(
                        Number.isFinite(mounting.squatPeakDeg)
                          ? mounting.squatPeakDeg
                          : 0
                      ),
                    })}
                  </Typography>
                  <Typography color="secondary">|</Typography>
                  <Typography color="secondary" bold>
                    {l10n.getString(
                      'home-smart_tracking-auto_mount-ready_count',
                      {
                        ready: mounting.confidentCount,
                        total: mounting.totalConnected,
                      }
                    )}
                  </Typography>
                  {mounting.walkFwdSamples >= 150 && (
                    <span className="inline-flex items-center gap-1 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5">
                      <span className="fill-status-success flex items-center">
                        <CheckIcon size={10} />
                      </span>
                      <span>
                        {l10n.getString(
                          'home-smart_tracking-auto_mount-walk_polish_ready'
                        )}
                      </span>
                    </span>
                  )}
                </>
              )}
            </div>
          </div>
        </Tooltip>
      )}

      {/* Slim dismissible Auto Mount result chip after Stop & Apply */}
      {showMountResult && mounting?.lastResult && (
        <div
          className={classNames(
            'mx-5 bg-background-60 rounded-lg px-3.5 py-1.5 flex flex-col gap-1 border border-opacity-40',
            mounting.lastResult.skippedParts.length === 0 &&
              mounting.lastResult.appliedCount > 0
              ? 'border-status-success'
              : 'border-status-warning'
          )}
        >
          <Tooltip
            preferedDirection="bottom"
            disabled={!mounting.lastResult.summary}
            content={<Typography>{mounting.lastResult.summary}</Typography>}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className={classNames(
                    'w-2 h-2 rounded-full flex-shrink-0',
                    mounting.lastResult.skippedParts.length === 0 &&
                      mounting.lastResult.appliedCount > 0
                      ? 'bg-status-success'
                      : 'bg-status-warning'
                  )}
                />
                <Typography truncate>
                  {mounting.lastResult.skippedParts.length === 0 &&
                  mounting.lastResult.appliedCount > 0
                    ? `${l10n.getString(
                        'home-smart_tracking-auto_mount-applied',
                        {
                          applied: mounting.lastResult.appliedCount,
                          total: mounting.lastResult.totalCount,
                        }
                      )}${
                        mounting.lastResult.mermaidRefined
                          ? ` ${l10n.getString('home-smart_tracking-auto_mount-mermaid_polish')}`
                          : ''
                      }`
                    : mounting.lastResult.skippedParts.length > 0
                      ? l10n.getString(
                          'home-smart_tracking-auto_mount-applied_partial',
                          {
                            applied: mounting.lastResult.appliedCount,
                            total: mounting.lastResult.totalCount,
                            skipped:
                              mounting.lastResult.skippedParts.join(', '),
                          }
                        )
                      : mounting.lastResult.summary}
                </Typography>
              </div>
              <button
                type="button"
                onClick={() => setDismissedMountSummary(mountResultKey ?? '')}
                aria-label={l10n.getString('home-settings-close')}
                className="w-5 h-5 rounded-full hover:bg-background-50 flex items-center justify-center cursor-pointer flex-shrink-0"
              >
                <CloseIcon size={15} className="stroke-background-20" />
              </button>
            </div>
          </Tooltip>
          <CalibRecordingSavedBanner
            compact
            name={mounting.savedRecordingName}
            path={mounting.savedRecordingPath}
            bytes={mounting.savedRecordingBytes}
            autoStoppedAtLimit={mounting.autoStoppedAtLimit}
          />
          {(mounting.lastResult.swapDetected ||
            (mounting.lastResult.swapCandidates?.length ?? 0) > 0) && (
            <div className="mt-1 bg-status-warning bg-opacity-15 border border-status-warning border-opacity-60 rounded-md px-2.5 py-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-col min-w-0">
                <Typography bold>
                  {`Swap Detected: ${(mounting.lastResult.swapCandidates ?? []).map((c) => c.label).join(', ')}`}
                </Typography>
                <Typography color="secondary">
                  {mounting.lastResult.defaultApplySwaps
                    ? 'Apply to fix tracker role assignments and remount.'
                    : 'Low turn confidence - verify before applying or ignore.'}
                </Typography>
              </div>
              <div className="flex items-center gap-1.5 flex-shrink-0">
                <Button
                  variant={
                    mounting.lastResult.defaultApplySwaps
                      ? 'primary'
                      : 'secondary'
                  }
                  className="py-1 px-2.5"
                  disabled={busyKey === 'mounting'}
                  onClick={() => handleAutoMountSwaps(true)}
                >
                  Apply Swap
                </Button>
                <Button
                  variant="tertiary"
                  className="py-1 px-2.5"
                  disabled={busyKey === 'mounting'}
                  onClick={() => handleAutoMountSwaps(false)}
                >
                  Ignore
                </Button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 3-card native control strip */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 px-5">
        {/* Card 1: Auto Heading */}
        <Tooltip
          preferedDirection="bottom"
          content={<Typography>{headingTooltipText}</Typography>}
        >
          <div className="bg-background-60 rounded-lg px-3.5 py-2 flex flex-col justify-between min-h-[66px]">
            <div className="flex items-center justify-between gap-2">
              <Typography variant="standard" bold truncate>
                {l10n.getString('home-smart_tracking-auto_heading')}
              </Typography>
              <div className="flex-shrink-0 w-10">
                <CheckboxInternal
                  name="smartTracking.autoHeading"
                  variant="toggle"
                  checked={config.autoHeadingEnabled}
                  disabled={cardToggleDisabled}
                  loading={busyKey === 'autoHeadingEnabled'}
                  onChange={(e) =>
                    handleToggle('autoHeadingEnabled', e.currentTarget.checked)
                  }
                />
              </div>
            </div>
            <div className="flex items-center gap-2 -mt-1 pb-0.5">
              {sharkBypassed ? (
                bypassedBadge
              ) : (
                <>
                  <div
                    className={classNames(
                      'w-2 h-2 rounded-full flex-shrink-0',
                      headingStatusLabel.dot
                    )}
                  />
                  <Typography color="secondary" truncate>
                    {headingStatusLabel.text}
                  </Typography>
                </>
              )}
            </div>
          </div>
        </Tooltip>

        {/* Card 2: Strap Placement Adaptation (r_i) */}
        <Tooltip
          preferedDirection="bottom"
          content={<Typography>{strapTooltipText}</Typography>}
        >
          <div className="bg-background-60 rounded-lg px-3.5 py-2 flex flex-col justify-between min-h-[66px] relative overflow-hidden">
            <div className="flex items-center justify-between gap-2">
              <Typography variant="standard" bold truncate>
                {l10n.getString('home-smart_tracking-strap_adaptation')}
              </Typography>
              <div className="flex-shrink-0 w-10">
                <CheckboxInternal
                  name="smartTracking.strapAdaptation"
                  variant="toggle"
                  checked={config.strapAdaptationEnabled}
                  disabled={cardToggleDisabled}
                  loading={busyKey === 'strapAdaptationEnabled'}
                  onChange={(e) =>
                    handleToggle(
                      'strapAdaptationEnabled',
                      e.currentTarget.checked
                    )
                  }
                />
              </div>
            </div>
            <div className="flex items-center justify-between gap-2 -mt-1 pb-0.5">
              {sharkBypassed ? (
                bypassedBadge
              ) : !config.strapAdaptationEnabled ? (
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 rounded-full bg-background-30 flex-shrink-0" />
                  <Typography color="secondary">
                    {l10n.getString('home-smart_tracking-status-off')}
                  </Typography>
                </div>
              ) : strapSelfId.allGreen ? (
                <div className="inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5">
                  <span className="w-2 h-2 rounded-full bg-status-success flex-shrink-0" />
                  <span>
                    {strapSelfId.warmStarted
                      ? l10n.getString('home-smart_tracking-status-ready_saved')
                      : l10n.getString('home-smart_tracking-status-ready')}
                  </span>
                </div>
              ) : strapSelfId.warmStarted ? (
                <div className="inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5">
                  <span className="w-2 h-2 rounded-full bg-status-success flex-shrink-0" />
                  <span>
                    {l10n.getString('home-smart_tracking-status-ready_saved')}
                  </span>
                </div>
              ) : strapWaitingReset ? (
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 rounded-full bg-background-30 flex-shrink-0" />
                  <Typography color="secondary" truncate>
                    {l10n.getString('home-smart_tracking-status-waiting_reset')}
                  </Typography>
                </div>
              ) : (
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 rounded-full bg-status-warning flex-shrink-0" />
                  <Typography color="secondary" truncate>
                    {l10n.getString('home-smart_tracking-status-learning', {
                      pct: strapPct,
                    })}
                  </Typography>
                </div>
              )}

              {!sharkBypassed && config.strapAdaptationEnabled && (
                <Tooltip
                  preferedDirection="top"
                  content={
                    <Typography id="home-smart_tracking-strap-relearn_tooltip" />
                  }
                >
                  <button
                    type="button"
                    disabled={busyKey === 'strapReset'}
                    onClick={handleStrapReset}
                    aria-label={l10n.getString(
                      'home-smart_tracking-strap-relearn_tooltip'
                    )}
                    className="w-6 h-6 rounded-full hover:bg-background-50 flex items-center justify-center cursor-pointer transition-colors flex-shrink-0"
                  >
                    <FullResetIcon width={13} />
                  </button>
                </Tooltip>
              )}
            </div>

            {/* Slim 2px bottom progress bar while learning */}
            {strapLearning && (
              <div className="absolute bottom-0 left-0 right-0">
                <ProgressBar
                  progress={strapProgress}
                  height={2}
                  colorClass="bg-accent-background-20"
                />
              </div>
            )}
          </div>
        </Tooltip>

        {/* Card 3: Rigid Spine IK */}
        <Tooltip
          preferedDirection="bottom"
          content={<Typography>{rigidSpineTooltipText}</Typography>}
        >
          <div className="bg-background-60 rounded-lg px-3.5 py-2 flex flex-col justify-between min-h-[66px]">
            <div className="flex items-center justify-between gap-2">
              <Typography variant="standard" bold truncate>
                {l10n.getString('home-smart_tracking-rigid_spine')}
              </Typography>
              <div className="flex-shrink-0 w-10">
                <CheckboxInternal
                  name="smartTracking.rigidSpineIk"
                  variant="toggle"
                  checked={config.rigidSpineIkEnabled}
                  disabled={cardToggleDisabled}
                  loading={busyKey === 'rigidSpineIkEnabled'}
                  onChange={(e) =>
                    handleToggle('rigidSpineIkEnabled', e.currentTarget.checked)
                  }
                />
              </div>
            </div>
            <div className="flex items-center gap-2 -mt-1 pb-0.5">
              {sharkBypassed ? (
                bypassedBadge
              ) : (
                <>
                  <div
                    className={classNames(
                      'w-2 h-2 rounded-full flex-shrink-0',
                      rigidSpineStatus.dot
                    )}
                  />
                  <Typography color="secondary" truncate>
                    {rigidSpineStatus.text}
                  </Typography>
                </>
              )}
            </div>
          </div>
        </Tooltip>
      </div>

      {/* Conditional 1-line proportions prompt - hidden completely when CALIBRATED */}
      {proportions.shouldPrompt && (
        <div className="mx-5 bg-background-60 rounded-lg px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 border border-status-warning border-opacity-40">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-status-warning flex-shrink-0" />
            <Typography id="home-smart_tracking-proportions-default_prompt" />
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="primary"
              className="py-1 px-3"
              onClick={() => setProportionsOpen(true)}
              id="home-smart_tracking-proportions-calibrate"
            />
            <Button
              variant="tertiary"
              className="py-1 px-3"
              onClick={() => proportionsAction('dismiss')}
              id="home-smart_tracking-proportions-skip"
            />
          </div>
        </div>
      )}
    </div>
  );
}

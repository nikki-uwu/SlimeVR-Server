import { useEffect, useRef, useState } from 'react';
import classNames from 'classnames';
import { useLocalization } from '@fluent/react';
import { useAtomValue } from 'jotai';
import { useNavigate } from 'react-router-dom';
import {
  RpcMessage,
  SkeletonConfigRequestT,
  TrackerStatus,
} from 'solarxr-protocol';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { ProgressBar } from '@/components/commons/ProgressBar';
import { CheckIcon } from '@/components/commons/icon/CheckIcon';
import { WarningIcon } from '@/components/commons/icon/WarningIcon';
import { SparkleIcon } from '@/components/commons/icon/SparkleIcon';
import { CalibRecordingSavedBanner } from '@/components/home/CalibRecordingSavedBanner';
import {
  fmtNum,
  fmtSignedNum,
  getLastSidebandError,
  useSmartTracking,
} from '@/hooks/smart-tracking';
import { useWebsocketAPI } from '@/hooks/websocket-api';
import {
  assignedTrackersAtom,
  connectedIMUTrackersAtom,
  unassignedTrackersAtom,
} from '@/store/app-store';

type WizardStep = 1 | 2 | 3 | 4;

/**
 * Centered equal-width Yes / No choice pair shared across prerequisite check steps.
 */
function YesNoChoiceGroup({
  value,
  onChange,
}: {
  value: 'yes' | 'no' | null;
  onChange: (next: 'yes' | 'no') => void;
}) {
  const choices: Array<{ key: 'yes' | 'no'; id: string }> = [
    { key: 'yes', id: 'first_time_setup-yes' },
    { key: 'no', id: 'first_time_setup-no' },
  ];

  return (
    <div className="grid grid-cols-1 smol:grid-cols-2 gap-4 w-fit mx-auto">
      {choices.map(({ key, id }) => {
        const selected = value === key;
        return (
          <Button
            key={key}
            variant={selected ? 'primary' : 'tertiary'}
            aria-pressed={selected}
            onClick={() => onChange(key)}
            id={id}
            className={classNames(
              'w-full min-w-[160px] !py-3.5 !px-6 !rounded-lg border-2 !text-base !font-semibold transition-all cursor-pointer',
              selected
                ? 'border-accent-background-10 ring-2 ring-accent-background-20 ring-opacity-60 shadow-md'
                : 'border-background-40 hover:border-background-20 shadow-sm'
            )}
          />
        );
      })}
    </div>
  );
}

export function FirstTimeSetupPage() {
  const { l10n } = useLocalization();
  const navigate = useNavigate();
  const { sendRPCPacket } = useWebsocketAPI();
  const { available, status, setupAction } = useSmartTracking();

  const assignedTrackers = useAtomValue(assignedTrackersAtom);
  const unassignedTrackers = useAtomValue(unassignedTrackersAtom);
  const connectedImus = useAtomValue(connectedIMUTrackersAtom);

  const [step, setStep] = useState<WizardStep>(1);
  const [trackersReady, setTrackersReady] = useState<'yes' | 'no' | null>(null);
  const [headsetFloorReady, setHeadsetFloorReady] = useState<
    'yes' | 'no' | null
  >(null);
  const [busy, setBusy] = useState(false);
  const [applySwaps, setApplySwaps] = useState(false);
  const [showBoneDiffs, setShowBoneDiffs] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const lastStateRef = useRef<string | null>(null);
  const wasCapturingRef = useRef(false);
  const hasSyncedInitialSolvedRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const fts = status?.firstTimeSetup;
  const ftsState = fts?.state ?? 'IDLE';
  const summary = fts?.summary ?? null;

  // Keep wizard step in sync if user enters while capturing, already solved, or just finished solving
  useEffect(() => {
    if (!fts) return;
    if (fts.state === 'CAPTURING' || fts.state === 'SOLVING') {
      hasSyncedInitialSolvedRef.current = true;
      wasCapturingRef.current = true;
      if (step !== 3) {
        setStep(3);
      }
    } else if (fts.state === 'SOLVED' && fts.summary) {
      if (!hasSyncedInitialSolvedRef.current) {
        hasSyncedInitialSolvedRef.current = true;
        wasCapturingRef.current = false;
        if (step !== 4) {
          setStep(4);
        }
      } else if (step === 3 && wasCapturingRef.current) {
        wasCapturingRef.current = false;
        setStep(4);
      }
    } else if (fts.state === 'IDLE' || fts.state === 'ERROR') {
      hasSyncedInitialSolvedRef.current = true;
      wasCapturingRef.current = false;
    }
  }, [fts?.state, fts?.summary, step]);

  // Initialize swap checkbox from backend confidence default whenever a new summary arrives
  useEffect(() => {
    if (summary && ftsState === 'SOLVED' && lastStateRef.current !== ftsState) {
      setApplySwaps(Boolean(summary.defaultApplySwaps));
      setShowBoneDiffs(false);
    }
    lastStateRef.current = ftsState;
  }, [ftsState, summary]);

  const connectedAssignedFallback = assignedTrackers.filter(
    ({ tracker }) =>
      tracker.info?.isImu && tracker.status !== TrackerStatus.DISCONNECTED
  ).length;
  const connectedUnassignedFallback = unassignedTrackers.filter(
    ({ tracker }) =>
      tracker.info?.isImu && tracker.status !== TrackerStatus.DISCONNECTED
  ).length;

  const connectedCount = fts?.connectedImuCount ?? connectedImus.length;
  const assignedCount = fts?.assignedImuCount ?? connectedAssignedFallback;
  const unassignedCount =
    fts?.unassignedImuCount ?? connectedUnassignedFallback;

  const isCapturing = ftsState === 'CAPTURING';
  const isSolving = ftsState === 'SOLVING';
  const isSolved = ftsState === 'SOLVED' && summary !== null;
  const isError = ftsState === 'ERROR';

  const handleStartCapture = async () => {
    setBusy(true);
    setActionError(null);
    try {
      const next = await setupAction('start');
      if (!mountedRef.current) return;
      if (!next) {
        setActionError(
          getLastSidebandError() ||
            'Unable to reach Smart Tracking setup endpoint.'
        );
        return;
      }
      if (next.firstTimeSetup?.state === 'ERROR') {
        setActionError(
          next.firstTimeSetup.errorMessage ||
            l10n.getString('first_time_setup-step_3-error_default')
        );
      }
      setStep(3);
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  };

  const handleStopAndSolve = async () => {
    setBusy(true);
    setActionError(null);
    try {
      const next = await setupAction('stop');
      if (!mountedRef.current) return;
      if (!next) {
        setActionError(
          getLastSidebandError() ||
            'Unable to reach Smart Tracking setup endpoint.'
        );
        return;
      }
      if (
        next.firstTimeSetup?.state === 'SOLVED' &&
        next.firstTimeSetup.summary
      ) {
        setApplySwaps(Boolean(next.firstTimeSetup.summary.defaultApplySwaps));
        setStep(4);
      } else if (next.firstTimeSetup?.state === 'ERROR') {
        setActionError(
          next.firstTimeSetup.errorMessage ||
            l10n.getString('first_time_setup-step_3-error_default')
        );
      }
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  };

  const handleCancelCapture = async (goHome = false) => {
    if (!available) {
      if (goHome) {
        navigate('/');
      } else {
        setActionError(null);
        setStep(3);
      }
      return;
    }
    setBusy(true);
    setActionError(null);
    try {
      const next = await setupAction('cancel');
      if (!mountedRef.current) return;
      if (!next) {
        setActionError(
          getLastSidebandError() ||
            'Failed to cancel setup - Smart Tracking sideband did not respond.'
        );
        return;
      }
      if (next.firstTimeSetup?.state === 'ERROR') {
        setActionError(
          next.firstTimeSetup.errorMessage ||
            l10n.getString('first_time_setup-step_3-error_default')
        );
        return;
      }
      if (goHome) {
        navigate('/');
      } else {
        setStep(3);
      }
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  };

  const handleApplySetup = async () => {
    setBusy(true);
    setActionError(null);
    try {
      const next = await setupAction('apply', {
        applyMounting: true,
        applySwaps,
      });
      if (!mountedRef.current) return;
      if (!next) {
        setActionError(
          getLastSidebandError() ||
            'Failed to apply setup - server did not respond.'
        );
        return;
      }
      if (next.firstTimeSetup?.state === 'ERROR') {
        setActionError(
          next.firstTimeSetup.errorMessage ||
            l10n.getString('first_time_setup-step_3-error_default')
        );
        return;
      }
      sendRPCPacket(
        RpcMessage.SkeletonConfigRequest,
        new SkeletonConfigRequestT()
      );
      navigate('/');
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  };

  const stepLabels: Array<{ num: WizardStep; id: string }> = [
    { num: 1, id: 'first_time_setup-step_1-label' },
    { num: 2, id: 'first_time_setup-step_2-label' },
    { num: 3, id: 'first_time_setup-step_3-label' },
    { num: 4, id: 'first_time_setup-step_4-label' },
  ];

  const elapsedSecSafe = Number.isFinite(fts?.elapsedSec)
    ? (fts?.elapsedSec ?? 0)
    : 0;
  const captureProgress = Math.min(1, Math.max(0, elapsedSecSafe / 25.0));

  return (
    <div className="flex flex-col gap-5 w-full max-w-4xl mx-auto p-6">
      {/* Header & Overview */}
      <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-3">
        <div className="flex items-center gap-2.5">
          <div className="fill-accent-background-20 flex items-center">
            <SparkleIcon width={22} />
          </div>
          <Typography variant="main-title" id="first_time_setup-title" />
        </div>
        <Typography color="secondary" id="first_time_setup-overview" />

        {/* 4-Step indicator */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2">
          {stepLabels.map((item) => {
            const isCurrent = step === item.num;
            const isComplete = step > item.num;
            return (
              <div
                key={item.num}
                aria-current={isCurrent ? 'step' : undefined}
                className={classNames(
                  'rounded-md px-3 py-2 flex items-center gap-2 border transition-colors',
                  isCurrent
                    ? 'bg-accent-background-50 border-accent-background-20'
                    : isComplete
                      ? 'bg-background-70 border-status-success border-opacity-50'
                      : 'bg-background-70 border-background-50'
                )}
              >
                {isComplete && (
                  <span className="fill-status-success flex items-center flex-shrink-0">
                    <CheckIcon size={12} />
                  </span>
                )}
                <Typography
                  bold={isCurrent}
                  color={isCurrent ? 'primary' : 'secondary'}
                  id={item.id}
                  truncate
                />
              </div>
            );
          })}
        </div>
      </div>

      {!available && (
        <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-4 border border-status-warning border-opacity-40">
          <div className="flex items-center gap-2 text-status-warning">
            <WarningIcon width={20} />
            <Typography id="first_time_setup-unavailable" />
          </div>
          <div className="flex justify-end">
            <Button
              variant="secondary"
              onClick={() => navigate('/')}
              id="first_time_setup-back_home"
            />
          </div>
        </div>
      )}

      {available && step === 1 && (
        <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-5">
          {/* Live tracker summary */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="bg-background-70 rounded-md px-4 py-3 flex flex-col gap-1">
              <Typography color="secondary">Connected IMU trackers</Typography>
              <Typography variant="section-title">{connectedCount}</Typography>
            </div>
            <div className="bg-background-70 rounded-md px-4 py-3 flex flex-col gap-1">
              <Typography color="secondary">Assigned trackers</Typography>
              <Typography variant="section-title">{assignedCount}</Typography>
            </div>
            <div className="bg-background-70 rounded-md px-4 py-3 flex flex-col gap-1">
              <Typography color="secondary">Unassigned trackers</Typography>
              <Typography variant="section-title">{unassignedCount}</Typography>
            </div>
          </div>

          {unassignedCount > 0 && (
            <div className="bg-background-70 rounded-md px-4 py-2.5 border border-accent-background-30 border-opacity-40">
              <Typography color="secondary">
                {`${unassignedCount} unassigned tracker(s) detected - this setup will automatically identify their body slots during capture.`}
              </Typography>
            </div>
          )}

          {/* Centered question and Yes / No choice */}
          <div className="flex flex-col items-center gap-4 py-2">
            <Typography
              variant="section-title"
              textAlign="text-center"
              id="first_time_setup-step_1-question"
            />
            <YesNoChoiceGroup
              value={trackersReady}
              onChange={setTrackersReady}
            />
          </div>

          {trackersReady === 'no' && (
            <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-50 rounded-md px-4 py-3 flex items-start gap-2.5">
              <span className="text-status-warning flex-shrink-0 mt-0.5">
                <WarningIcon width={18} />
              </span>
              <Typography id="first_time_setup-step_1-no_reminder" />
            </div>
          )}

          <div className="flex justify-between pt-2">
            <Button
              variant="tertiary"
              onClick={() => navigate('/')}
              id="first_time_setup-back_home"
            />
            <Button
              variant="primary"
              disabled={trackersReady !== 'yes'}
              onClick={() => setStep(2)}
              id="first_time_setup-continue"
            />
          </div>
        </div>
      )}

      {available && step === 2 && (
        <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-5">
          {/* Centered question and Yes / No choice */}
          <div className="flex flex-col items-center gap-4 py-3">
            <Typography
              variant="section-title"
              textAlign="text-center"
              id="first_time_setup-step_2-question"
            />
            <YesNoChoiceGroup
              value={headsetFloorReady}
              onChange={setHeadsetFloorReady}
            />
          </div>

          {headsetFloorReady === 'no' && (
            <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-50 rounded-md px-4 py-3 flex items-start gap-2.5">
              <span className="text-status-warning flex-shrink-0 mt-0.5">
                <WarningIcon width={18} />
              </span>
              <Typography id="first_time_setup-step_2-no_reminder" />
            </div>
          )}

          <div className="flex justify-between pt-2">
            <Button
              variant="tertiary"
              onClick={() => setStep(1)}
              id="first_time_setup-back"
            />
            <Button
              variant="primary"
              disabled={headsetFloorReady !== 'yes'}
              onClick={() => setStep(3)}
              id="first_time_setup-continue"
            />
          </div>
        </div>
      )}

      {available && step === 3 && (
        <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-5">
          <div className="flex flex-col xs:flex-row items-start gap-6">
            <div className="w-fit mx-auto xs:mx-0 rounded-xl overflow-hidden flex-shrink-0">
              <img
                src="./images/first_time_setup_robot.gif"
                alt="Guided calibration movement demonstration"
                className="block max-h-[360px] w-auto object-contain"
              />
            </div>

            <div className="w-full xs:w-auto xs:flex-1 min-w-0 flex flex-col gap-4">
              <div className="flex flex-col gap-2 leading-relaxed">
                <Typography
                  variant="section-title"
                  id="first_time_setup-step_3-label"
                />
                <Typography
                  variant="vr-accessible"
                  id="first_time_setup-step_3-instructions"
                />
              </div>

              {/* Live capture status panel */}
              <div className="bg-background-70 rounded-md p-4 flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className={classNames(
                        'w-2.5 h-2.5 rounded-full flex-shrink-0',
                        isCapturing
                          ? 'bg-status-critical animate-pulse'
                          : isError
                            ? 'bg-status-critical'
                            : 'bg-background-30'
                      )}
                    />
                    <Typography variant="vr-accessible" bold>
                      {isCapturing
                        ? l10n.getString('first_time_setup-step_3-capturing', {
                            sec: fmtNum(fts?.elapsedSec, 1, '0.0'),
                            frames: fts?.frameCount ?? 0,
                          })
                        : isError
                          ? 'Capture error'
                          : isSolving
                            ? 'Calculating tracker assignments and proportions...'
                            : 'Ready to start capture'}
                    </Typography>
                  </div>
                  {isCapturing && (
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-flex items-center gap-1.5 text-standard-bold text-status-critical bg-status-critical bg-opacity-15 rounded-md px-2 py-0.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-status-critical animate-pulse" />
                        {l10n.getString(
                          'home-smart_tracking-calib_rec-auto_badge'
                        )}
                      </span>
                      <span
                        className={classNames(
                          'text-standard-bold rounded-md px-2 py-0.5',
                          fts?.standLocked
                            ? 'bg-status-success bg-opacity-20 text-status-success'
                            : 'bg-status-warning bg-opacity-20 text-status-warning'
                        )}
                      >
                        {fts?.standLocked
                          ? l10n.getString(
                              'first_time_setup-step_3-stand_locked'
                            )
                          : l10n.getString(
                              'first_time_setup-step_3-stand_waiting'
                            )}
                      </span>
                    </div>
                  )}
                </div>

                {isCapturing && (
                  <>
                    <ProgressBar
                      progress={captureProgress}
                      height={4}
                      colorClass={
                        fts?.readyToSolve
                          ? 'bg-status-success'
                          : 'bg-accent-background-20'
                      }
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <Typography color="secondary">
                        {`Head turns: ${fts?.headTurnFrames ?? 0}`}
                      </Typography>
                      <Typography color="secondary">
                        {`Squats / bends: ${fts?.squatBendFrames ?? 0}`}
                      </Typography>
                    </div>
                    {fts?.readyToSolve && (
                      <Typography
                        color="text-status-success"
                        id="first_time_setup-step_3-ready_hint"
                      />
                    )}
                  </>
                )}
              </div>

              {(isError || actionError) && (
                <div className="bg-status-critical bg-opacity-15 border border-status-critical border-opacity-50 rounded-md px-3.5 py-2.5 flex items-start gap-2">
                  <span className="text-status-critical flex-shrink-0 mt-0.5">
                    <WarningIcon width={18} />
                  </span>
                  <Typography>
                    {actionError ||
                      fts?.errorMessage ||
                      l10n.getString('first_time_setup-step_3-error_default')}
                  </Typography>
                </div>
              )}

              {!isCapturing && (isError || Boolean(actionError)) && (
                <CalibRecordingSavedBanner
                  name={fts?.savedRecordingName}
                  path={fts?.savedRecordingPath}
                  bytes={fts?.savedRecordingBytes}
                  autoStoppedAtLimit={fts?.autoStoppedAtLimit}
                />
              )}
            </div>
          </div>

          <div className="flex flex-wrap justify-between gap-2 pt-2">
            {!isCapturing && !isSolving ? (
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => setStep(2)}
                id="first_time_setup-back"
              />
            ) : (
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => handleCancelCapture(false)}
                id="first_time_setup-step_3-cancel"
              />
            )}

            <div className="flex gap-2">
              {!isCapturing && !isSolving ? (
                <Button
                  variant="primary"
                  disabled={busy}
                  loading={busy}
                  onClick={handleStartCapture}
                  id="first_time_setup-step_3-start"
                />
              ) : (
                <Button
                  variant="primary"
                  disabled={busy || isSolving || !fts?.readyToSolve}
                  loading={busy || isSolving}
                  onClick={handleStopAndSolve}
                  id="first_time_setup-step_3-stop_solve"
                />
              )}
            </div>
          </div>
        </div>
      )}

      {available && step === 4 && (
        <div className="bg-background-60 rounded-lg p-5 flex flex-col gap-4">
          {!isSolved || !summary ? (
            <div className="flex flex-col gap-3">
              <Typography color="secondary">
                No solved setup proposal is currently loaded. Run a short
                capture first.
              </Typography>
              <div className="flex justify-end gap-2">
                <Button
                  variant="tertiary"
                  onClick={() => setStep(3)}
                  id="first_time_setup-back"
                />
              </div>
            </div>
          ) : (
            <>
              {(!summary.ok ||
                (!summary.lrConfident &&
                  summary.unassignedDetectedCount > 0)) && (
                <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-50 rounded-md px-4 py-3">
                  <Typography>{summary.message}</Typography>
                </div>
              )}

              <CalibRecordingSavedBanner
                name={fts?.savedRecordingName}
                path={fts?.savedRecordingPath}
                bytes={fts?.savedRecordingBytes}
                autoStoppedAtLimit={fts?.autoStoppedAtLimit}
              />

              {/* Summary grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {/* Card 1: Body Height & Proportions */}
                <div className="bg-background-70 rounded-md p-4 flex flex-col gap-2">
                  <Typography
                    variant="section-title"
                    id="first_time_setup-step_4-proportions_title"
                  />
                  <div className="flex flex-wrap gap-x-4 gap-y-1">
                    <Typography>
                      {`Eye Height: ${fmtNum(summary.eyeHeightCm, 1)} cm`}
                    </Typography>
                    <Typography>
                      {`Est. Full Height: ${fmtNum(summary.estimatedFullHeightCm, 1)} cm`}
                    </Typography>
                  </div>
                  <Typography color="secondary">
                    {`Foot slide: ${fmtNum(summary.footSlideOldCm, 2)} cm -> ${fmtNum(summary.footSlideNewCm, 2)} cm`}
                  </Typography>
                  {summary.floorMismatchDetected && (
                    <Typography color="text-status-warning">
                      {`Floor offset detected (${fmtSignedNum(summary.estimatedFloorOffsetCm, 1)} cm) - ignored cleanly during leg solve.`}
                    </Typography>
                  )}
                  {summary.diffs.length > 0 && (
                    <div className="pt-1">
                      <button
                        type="button"
                        aria-expanded={showBoneDiffs}
                        onClick={() => setShowBoneDiffs((prev) => !prev)}
                        className="text-standard-bold text-accent-background-10 hover:underline cursor-pointer"
                      >
                        {showBoneDiffs
                          ? l10n.getString(
                              'first_time_setup-step_4-bone_diffs_hide',
                              { count: summary.diffs.length }
                            )
                          : l10n.getString(
                              'first_time_setup-step_4-bone_diffs_show',
                              { count: summary.diffs.length }
                            )}
                      </button>
                      {showBoneDiffs && (
                        <div className="mt-2 bg-background-80 rounded-md p-2.5 flex flex-col gap-1 max-h-48 overflow-y-auto">
                          {summary.diffs.map((d) => (
                            <div
                              key={d.key}
                              className="flex items-center justify-between gap-2"
                            >
                              <Typography color="secondary">{d.key}</Typography>
                              <Typography bold>
                                {`${fmtNum(d.oldCm, 1)} -> ${fmtNum(d.proposedCm, 1)} cm (${fmtSignedNum(d.deltaCm, 1)})`}
                              </Typography>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Card 2: Mounting */}
                <div className="bg-background-70 rounded-md p-4 flex flex-col gap-2">
                  <Typography
                    variant="section-title"
                    id="first_time_setup-step_4-mounting_title"
                  />
                  <Typography bold>
                    {`${summary.mountingAppliedCount} / ${summary.mountingTotalCount} trackers solved`}
                  </Typography>
                  <Typography color="secondary">
                    {summary.mountingSummary}
                  </Typography>
                </div>

                {/* Card 3: Strap Offsets (Warm-Start) */}
                <div className="bg-background-70 rounded-md p-4 flex flex-col gap-2">
                  <Typography
                    variant="section-title"
                    id="first_time_setup-step_4-straps_title"
                  />
                  <Typography bold>
                    {`${summary.strapWarmStartReadyCount} / ${summary.strapWarmStartTotalCount} edges ready on Apply`}
                  </Typography>
                  <Typography color="secondary">
                    Strap placement offsets will warm-start immediately once
                    applied.
                  </Typography>
                </div>

                {/* Card 4: Arms (when available/present) */}
                {(summary.armsSolved || summary.armSummary) && (
                  <div className="bg-background-70 rounded-md p-4 flex flex-col gap-2">
                    <Typography
                      variant="section-title"
                      id="first_time_setup-step_4-arms_title"
                    />
                    <Typography color="secondary">
                      {summary.armSummary ||
                        (summary.armsSolved
                          ? 'Upper/lower arm lengths calibrated.'
                          : 'Skipped')}
                    </Typography>
                  </div>
                )}
              </div>

              {/* Card 5: Unassigned Auto-ID */}
              {(summary.unassignedDetectedCount > 0 ||
                summary.unassignedMappings.length > 0) && (
                <div className="bg-background-70 rounded-md p-4 flex flex-col gap-2 border border-accent-background-20 border-opacity-40">
                  <Typography
                    variant="section-title"
                    id="first_time_setup-step_4-unassigned_title"
                  />
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {summary.unassignedMappings.map((m, idx) => (
                      <div
                        key={`${m.trackerName}-${idx}`}
                        className="bg-background-80 rounded-md px-3 py-2 flex items-center justify-between gap-2"
                      >
                        <Typography bold truncate>
                          {m.trackerName}
                        </Typography>
                        <Typography
                          color={
                            m.confident === false
                              ? 'text-status-warning'
                              : 'secondary'
                          }
                        >
                          {m.confident === false
                            ? `${m.bodyPart} (${m.predictedRole}) - needs turn`
                            : `${m.bodyPart} (${m.predictedRole})`}
                        </Typography>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Card 6: Swap Warning Card */}
              {(summary.swapDetected || summary.swapCandidates.length > 0) && (
                <div className="bg-status-warning bg-opacity-10 border border-status-warning border-opacity-60 rounded-md p-4 flex flex-col gap-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-status-warning">
                      <WarningIcon width={20} />
                      <Typography
                        variant="section-title"
                        id="first_time_setup-step_4-swap_title"
                      />
                    </div>
                    <span
                      className={classNames(
                        'text-standard-bold rounded-md px-2 py-0.5',
                        summary.lrConfident
                          ? 'bg-status-success bg-opacity-20 text-status-success'
                          : 'bg-status-warning bg-opacity-20 text-status-warning'
                      )}
                    >
                      {`SNR_LR ${fmtNum(summary.snrLr, 1)} (${summary.lrConfident ? 'Confident' : 'Ambiguous - verify'})`}
                    </span>
                  </div>

                  {summary.swapCandidates.length > 0 && (
                    <div className="flex flex-col gap-1.5">
                      {summary.swapCandidates.map((cand, idx) => (
                        <div
                          key={`${cand.roleA}-${cand.roleB}-${idx}`}
                          className="bg-background-70 rounded-md px-3 py-2 flex flex-wrap items-center justify-between gap-2"
                        >
                          <Typography bold>{cand.label}</Typography>
                          <Typography color="secondary">
                            {`${cand.reason} (score ${fmtNum(cand.gapScore, 2)})`}
                          </Typography>
                        </div>
                      ))}
                    </div>
                  )}

                  <CheckboxInternal
                    name="firstTimeSetup.applySwaps"
                    variant="checkbox"
                    outlined
                    color="secondary"
                    checked={applySwaps}
                    disabled={busy}
                    label={l10n.getString('first_time_setup-step_4-fix_swaps')}
                    onChange={(e) => setApplySwaps(e.currentTarget.checked)}
                  />
                </div>
              )}

              {actionError && (
                <div className="bg-status-critical bg-opacity-15 border border-status-critical border-opacity-50 rounded-md px-3.5 py-2.5">
                  <Typography>{actionError}</Typography>
                </div>
              )}

              {/* Step 4 Action Buttons */}
              <div className="flex flex-wrap justify-between gap-2 pt-2">
                <div className="flex flex-wrap gap-2">
                  <Button
                    variant="tertiary"
                    disabled={busy}
                    onClick={() => handleCancelCapture(false)}
                    id="first_time_setup-back"
                  />
                  <Button
                    variant="tertiary"
                    disabled={busy}
                    onClick={handleStartCapture}
                    id="first_time_setup-step_4-redo"
                  />
                  <Button
                    variant="tertiary"
                    disabled={busy}
                    onClick={() => handleCancelCapture(true)}
                    id="first_time_setup-step_4-cancel"
                  />
                </div>
                <Button
                  variant="primary"
                  disabled={busy || !summary.ok}
                  loading={busy}
                  onClick={handleApplySetup}
                  id="first_time_setup-step_4-apply"
                />
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

import { useEffect, useRef, useState } from 'react';
import { useLocalization } from '@fluent/react';
import { RpcMessage, SkeletonConfigRequestT } from 'solarxr-protocol';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { ProgressBar } from '@/components/commons/ProgressBar';
import { fmtNum, useSmartTracking } from '@/hooks/smart-tracking';
import { useWebsocketAPI } from '@/hooks/websocket-api';
import { CalibRecordingSavedBanner } from './CalibRecordingSavedBanner';

export function PhysicsProportionsModal({
  isOpen,
  onClose,
}: {
  isOpen: boolean;
  onClose: () => void;
}) {
  const { l10n } = useLocalization();
  const { status, proportionsAction } = useSmartTracking();
  const { sendRPCPacket } = useWebsocketAPI();
  const [busy, setBusy] = useState(false);
  const [applyMounting, setApplyMounting] = useState(true);
  const [applySwaps, setApplySwaps] = useState(false);
  const prevCaptureStateRef = useRef<string | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const hasStatus = status !== null;
  const captureState = status?.proportions.captureState ?? 'IDLE';
  const proposal = status?.proportions.proposal ?? null;
  const mountAvail = Boolean(proposal?.mountingAvailable);
  const swapCandidates = proposal?.swapCandidates ?? [];
  const hasSwaps = Boolean(proposal?.swapDetected || swapCandidates.length > 0);
  const defaultApplySwaps = Boolean(proposal?.defaultApplySwaps);

  // Sync applyMounting & applySwaps on entry to SOLVED (including 5:00 SSE auto-stop)
  useEffect(() => {
    if (!hasStatus) return;
    if (captureState === 'SOLVED') {
      if (proposal && prevCaptureStateRef.current !== 'SOLVED') {
        setApplyMounting(mountAvail);
        setApplySwaps(hasSwaps && defaultApplySwaps);
        prevCaptureStateRef.current = 'SOLVED';
      }
    } else {
      prevCaptureStateRef.current = captureState;
    }
  }, [
    hasStatus,
    captureState,
    proposal,
    mountAvail,
    hasSwaps,
    defaultApplySwaps,
  ]);

  if (!status) return null;

  const { proportions } = status;

  const handleClose = async () => {
    if (captureState === 'CAPTURING') {
      await proportionsAction('cancel');
    }
    onClose();
  };

  const runAction = async (action: 'start' | 'stop' | 'cancel' | 'apply') => {
    setBusy(true);
    try {
      if (action === 'apply') {
        const mountOpt = mountAvail && applyMounting;
        const swapOpt = hasSwaps && applySwaps;
        await proportionsAction('apply', mountOpt, swapOpt);
        if (!mountedRef.current) return;
        sendRPCPacket(
          RpcMessage.SkeletonConfigRequest,
          new SkeletonConfigRequestT()
        );
        onClose();
      } else {
        const next = await proportionsAction(action);
        if (!mountedRef.current) return;
        if (action === 'stop') {
          const nextProp = next?.proportions?.proposal;
          setApplyMounting(Boolean(nextProp?.mountingAvailable ?? true));
          const nextHasSwaps = Boolean(
            nextProp?.swapDetected ||
            (nextProp?.swapCandidates?.length ?? 0) > 0
          );
          setApplySwaps(
            nextHasSwaps && Boolean(nextProp?.defaultApplySwaps ?? false)
          );
        }
      }
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  };

  const elapsedSafe = Number.isFinite(proportions.elapsedSec)
    ? proportions.elapsedSec
    : 0;
  const captureProgress = Math.min(1, Math.max(0, elapsedSafe / 25.0));
  const propEyeCm = proposal
    ? (proposal.eyeHeightCm ?? proposal.hmdHeightCm)
    : 0;
  const propFullCm = proposal
    ? (proposal.estimatedFullHeightCm ?? propEyeCm / 0.936)
    : 0;
  const mountCount = proposal?.mountingAppliedCount ?? 0;
  const mountTotal = proposal?.mountingTotalCount ?? 0;

  return (
    <BaseModal
      isOpen={isOpen}
      appendClasses="max-w-xl w-full"
      closeable
      onRequestClose={handleClose}
    >
      <div className="flex flex-col gap-4">
        <Typography
          variant="main-title"
          id="home-smart_tracking-proportions-modal-title"
        />

        {captureState === 'IDLE' && (
          <div className="flex flex-col gap-3">
            <Typography id="home-smart_tracking-proportions-modal-desc" />
            <div className="bg-background-70 rounded-md p-3 flex flex-col gap-1.5">
              <Typography bold>
                {l10n.getString(
                  'home-smart_tracking-proportions-modal-steps_title'
                )}
              </Typography>
              <Typography color="secondary">
                1. Stand upright briefly (~1-2s), then turn your head left/right
                and nod gently a few times.
              </Typography>
              <Typography color="secondary">
                2. Do 2-3 slow squats and forward/sideways bends with feet
                planted (no prior Mounting or Full Reset required).
              </Typography>
              <Typography color="secondary">
                3. Optional with controllers held: raise arms in wide circles
                and bend elbows ~90 deg to measure upper/lower arm lengths.
              </Typography>
            </div>
            <div className="flex justify-end gap-2">
              <Button
                variant="tertiary"
                onClick={handleClose}
                id="home-settings-close"
              />
              <Button
                variant="primary"
                disabled={busy}
                onClick={() => runAction('start')}
                id="home-smart_tracking-proportions-start_capture"
              />
            </div>
          </div>
        )}

        {captureState === 'CAPTURING' && (
          <div className="flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-status-critical">
                <span className="w-2.5 h-2.5 rounded-full bg-status-critical animate-pulse" />
                <Typography color="text-status-critical" bold>
                  {`Capturing | ${fmtNum(proportions.elapsedSec, 1, '0.0')}s / 5:00 (${proportions.frameCount} frames)`}
                </Typography>
              </div>
              <span className="inline-flex items-center gap-1.5 text-standard-bold text-status-critical bg-status-critical bg-opacity-15 rounded-md px-2 py-0.5">
                <span className="w-1.5 h-1.5 rounded-full bg-status-critical animate-pulse" />
                {l10n.getString('home-smart_tracking-calib_rec-auto_badge')}
              </span>
            </div>
            <ProgressBar
              progress={captureProgress}
              height={3}
              colorClass={
                proportions.readyToSolve
                  ? 'bg-status-success'
                  : 'bg-accent-background-20'
              }
            />
            <div className="grid grid-cols-2 gap-2 bg-background-70 rounded-md p-3">
              <Typography color="secondary">
                {`Head turns: ${proportions.headTurnFrames}`}
              </Typography>
              <Typography color="secondary">
                {`Squats / bends: ${proportions.squatBendFrames}`}
              </Typography>
            </div>
            <div className="flex justify-end gap-2">
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => runAction('cancel')}
                id="home-smart_tracking-proportions-cancel"
              />
              <Button
                variant="primary"
                disabled={busy || !proportions.readyToSolve}
                onClick={() => runAction('stop')}
                id="home-smart_tracking-proportions-stop_compute"
              />
            </div>
          </div>
        )}

        {captureState === 'SOLVED' && proposal && (
          <div className="flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2 bg-background-70 rounded-md px-3 py-2">
              <div className="flex flex-col">
                <Typography bold>
                  {proposal.ok ? 'Calibration ready' : proposal.message}
                </Typography>
                <Typography color="secondary">
                  {`Eye Height: ${fmtNum(propEyeCm, 1)} cm | Est. Full Height: ${fmtNum(propFullCm, 1)} cm`}
                </Typography>
              </div>
              <Typography color="secondary">
                {`Foot slide: ${fmtNum(proposal.footSlideOldCm, 2)} cm -> ${fmtNum(proposal.footSlideNewCm, 2)} cm`}
              </Typography>
            </div>

            <CalibRecordingSavedBanner
              name={proportions.savedRecordingName}
              path={proportions.savedRecordingPath}
              bytes={proportions.savedRecordingBytes}
              autoStoppedAtLimit={proportions.autoStoppedAtLimit}
            />

            {proposal.floorMismatchDetected && (
              <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-40 rounded-md px-3 py-2">
                <Typography color="secondary">
                  {`Floor-height offset detected (${(proposal.estimatedFloorOffsetCm ?? 0) >= 0 ? '+' : ''}${(proposal.estimatedFloorOffsetCm ?? 0).toFixed(1)} cm) - ignored cleanly so leg/torso lengths stayed immune.`}
                </Typography>
              </div>
            )}

            {hasSwaps && (
              <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-60 rounded-md p-3 flex flex-col gap-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Typography bold>
                    {`Swap Detected (${swapCandidates.length})`}
                  </Typography>
                  <Typography color="secondary">
                    {`SNR_LR ${fmtNum(proposal.swapSnrLr, 1)} (${proposal.swapLrConfident ? 'Confident' : 'Low turn'})`}
                  </Typography>
                </div>
                <div className="flex flex-col gap-1">
                  {swapCandidates.map((cand, idx) => (
                    <div
                      key={`${cand.roleA}-${cand.roleB}-${idx}`}
                      className="bg-background-70 rounded px-2.5 py-1 flex flex-wrap items-center justify-between gap-2"
                    >
                      <Typography bold>{cand.label}</Typography>
                      <Typography color="secondary">{cand.reason}</Typography>
                    </div>
                  ))}
                </div>
                <CheckboxInternal
                  name="smartTracking.proportionsApplySwaps"
                  variant="checkbox"
                  outlined
                  color="secondary"
                  checked={applySwaps}
                  disabled={busy}
                  label="Fix detected tracker swaps (uncheck to ignore)"
                  onChange={(e) => setApplySwaps(e.currentTarget.checked)}
                />
              </div>
            )}

            <div className="flex flex-col gap-1">
              <CheckboxInternal
                name="smartTracking.proportionsApplyMounting"
                variant="checkbox"
                outlined
                color="secondary"
                checked={mountAvail && applyMounting}
                disabled={!mountAvail || busy}
                label={
                  mountAvail
                    ? l10n.getString(
                        'home-smart_tracking-proportions-apply_mounting',
                        {
                          applied: mountCount,
                          total: mountTotal,
                        }
                      )
                    : `Mounting Reset not available (${proposal.mountingSummary || 'not observable'})`
                }
                onChange={(e) => setApplyMounting(e.currentTarget.checked)}
              />
              {mountAvail && proposal.mountingSummary && (
                <div className="px-1">
                  <Typography color="secondary">
                    {proposal.mountingSummary}
                  </Typography>
                </div>
              )}
              {proposal.armSummary && (
                <div className="px-1">
                  <Typography color="secondary">
                    {`Arms: ${proposal.armSummary}`}
                  </Typography>
                </div>
              )}
            </div>

            <div className="bg-background-70 rounded-md p-3 flex flex-col gap-1.5 max-h-60 overflow-y-auto">
              {proposal.diffs.map((d) => (
                <div
                  key={d.key}
                  className="flex items-center justify-between gap-2"
                >
                  <Typography>{d.key}</Typography>
                  <Typography bold>
                    {`${d.oldCm.toFixed(1)} -> ${d.proposedCm.toFixed(1)} cm (${
                      d.deltaCm >= 0 ? '+' : ''
                    }${d.deltaCm.toFixed(1)})`}
                  </Typography>
                </div>
              ))}
            </div>
            <div className="flex justify-end gap-2">
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => runAction('start')}
                id="home-smart_tracking-proportions-redo"
              />
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => runAction('cancel')}
                id="home-smart_tracking-proportions-cancel"
              />
              <Button
                variant="primary"
                disabled={busy || !proposal.ok}
                onClick={() => runAction('apply')}
                id="home-smart_tracking-proportions-apply"
              />
            </div>
          </div>
        )}

        {captureState === 'ERROR' && (
          <div className="flex flex-col gap-3">
            <Typography color="text-status-critical">
              {proportions.errorMessage ||
                'Calibration failed - please try again.'}
            </Typography>
            <CalibRecordingSavedBanner
              name={proportions.savedRecordingName}
              path={proportions.savedRecordingPath}
              bytes={proportions.savedRecordingBytes}
              autoStoppedAtLimit={proportions.autoStoppedAtLimit}
            />
            <div className="flex justify-end gap-2">
              <Button
                variant="tertiary"
                disabled={busy}
                onClick={() => runAction('cancel')}
                id="home-settings-close"
              />
              <Button
                variant="primary"
                disabled={busy}
                onClick={() => runAction('start')}
                id="home-smart_tracking-proportions-redo"
              />
            </div>
          </div>
        )}
      </div>
    </BaseModal>
  );
}

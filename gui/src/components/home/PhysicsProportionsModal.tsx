import { useState } from 'react';
import { useLocalization } from '@fluent/react';
import { RpcMessage, SkeletonConfigRequestT } from 'solarxr-protocol';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { ProgressBar } from '@/components/commons/ProgressBar';
import { useSmartTracking } from '@/hooks/smart-tracking';
import { useWebsocketAPI } from '@/hooks/websocket-api';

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

  if (!status) return null;

  const { proportions } = status;
  const captureState = proportions.captureState;
  const proposal = proportions.proposal;

  const handleClose = async () => {
    if (captureState === 'CAPTURING') {
      await proportionsAction('cancel');
    }
    onClose();
  };

  const runAction = async (action: 'start' | 'stop' | 'cancel' | 'apply') => {
    setBusy(true);
    try {
      await proportionsAction(action);
      if (action === 'apply') {
        sendRPCPacket(
          RpcMessage.SkeletonConfigRequest,
          new SkeletonConfigRequestT()
        );
        onClose();
      }
    } finally {
      setBusy(false);
    }
  };

  const captureProgress = Math.min(1, proportions.elapsedSec / 25.0);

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
                1. Turn your head left/right and nod gently a few times.
              </Typography>
              <Typography color="secondary">
                2. Do 2-3 slow squats and bend forward/sideways with feet
                planted.
              </Typography>
              <Typography color="secondary">
                3. Stop after ~20-30s to review the proposed bone lengths before
                applying.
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
            <div className="flex items-center gap-2 text-status-critical">
              <span className="w-2.5 h-2.5 rounded-full bg-status-critical animate-pulse" />
              <Typography color="text-status-critical" bold>
                {`Capturing · ${proportions.elapsedSec.toFixed(1)}s (${proportions.frameCount} frames)`}
              </Typography>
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
              <Typography bold>
                {proposal.ok ? 'Calibration ready' : proposal.message}
              </Typography>
              <Typography color="secondary">
                {`Foot slide: ${proposal.footSlideOldCm.toFixed(2)} cm -> ${proposal.footSlideNewCm.toFixed(2)} cm`}
              </Typography>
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

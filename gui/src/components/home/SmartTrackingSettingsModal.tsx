import { useState } from 'react';
import classNames from 'classnames';
import { useLocalization } from '@fluent/react';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { SpineIkMode, useSmartTracking } from '@/hooks/smart-tracking';

export function SmartTrackingSettingsModal({
  isOpen,
  onClose,
  onOpenProportions,
}: {
  isOpen: boolean;
  onClose: () => void;
  onOpenProportions: () => void;
}) {
  const { l10n } = useLocalization();
  const { status, updateConfig, resetStraps } = useSmartTracking();
  const [busy, setBusy] = useState(false);

  if (!status) return null;

  const { config, rigidSpineIk, strapSelfId, proportions } = status;
  const isCalibrated = proportions.status === 'CALIBRATED';
  const activeSpineMode: SpineIkMode =
    (config.spineIkMode ?? rigidSpineIk.mode ?? 'ANALYTICAL').toUpperCase() ===
    'NEURAL_V3'
      ? 'NEURAL_V3'
      : 'ANALYTICAL';

  const handleSelectSpineMode = async (mode: SpineIkMode) => {
    if (busy || activeSpineMode === mode) return;
    setBusy(true);
    try {
      await updateConfig({ spineIkMode: mode });
    } finally {
      setBusy(false);
    }
  };

  return (
    <BaseModal
      isOpen={isOpen}
      appendClasses="max-w-xl w-full"
      closeable
      onRequestClose={onClose}
    >
      <div className="flex flex-col gap-4">
        <Typography variant="main-title" id="home-smart_tracking-settings-title" />

        {/* Spine IK Solver selector */}
        <div className="flex flex-col gap-2">
          <Typography
            variant="section-title"
            id="home-smart_tracking-settings-spine_solver"
          />
          <div
            role="radiogroup"
            aria-label={l10n.getString(
              'home-smart_tracking-settings-spine_solver'
            )}
            className="grid grid-cols-2 gap-1 bg-background-70 rounded-md p-1"
          >
            {(
              [
                {
                  mode: 'ANALYTICAL' as SpineIkMode,
                  labelId:
                    'home-smart_tracking-settings-spine_solver-analytical',
                },
                {
                  mode: 'NEURAL_V3' as SpineIkMode,
                  labelId:
                    'home-smart_tracking-settings-spine_solver-neural_v3',
                },
              ] as const
            ).map(({ mode, labelId }) => {
              const selected = activeSpineMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  disabled={busy}
                  onClick={() => handleSelectSpineMode(mode)}
                  className={classNames(
                    'px-3 py-1.5 rounded text-standard-bold transition-colors cursor-pointer text-center',
                    selected
                      ? 'bg-accent-background-30 text-background-10'
                      : 'bg-background-60 hover:bg-background-50 text-background-20'
                  )}
                >
                  {l10n.getString(labelId)}
                </button>
              );
            })}
          </div>
          <Typography
            color="secondary"
            id="home-smart_tracking-settings-spine_solver-note"
          />
        </div>

        {/* Strap warm-start & reset */}
        <div className="flex flex-col gap-2">
          <Typography
            variant="section-title"
            id="home-smart_tracking-strap_adaptation"
          />
          <CheckboxInternal
            name="smartTracking.warmStartStraps"
            variant="toggle"
            outlined
            color="secondary"
            checked={config.warmStartStraps}
            disabled={busy}
            label={l10n.getString('home-smart_tracking-settings-warm_start')}
            onChange={async (e) => {
              setBusy(true);
              try {
                await updateConfig({ warmStartStraps: e.currentTarget.checked });
              } finally {
                setBusy(false);
              }
            }}
          />
          <div className="flex items-center justify-between gap-2 bg-background-70 rounded-md px-3 py-2">
            <Typography color="secondary">
              {`Converged edges: ${strapSelfId.nGreen} / ${strapSelfId.edges.length} · ${strapSelfId.tAccumS.toFixed(0)}s`}
            </Typography>
            <Button
              variant="tertiary"
              disabled={busy}
              className="py-1.5 px-3"
              onClick={async () => {
                setBusy(true);
                try {
                  await resetStraps();
                } finally {
                  setBusy(false);
                }
              }}
              id="home-smart_tracking-settings-clear_saved"
            />
          </div>
        </div>

        {/* Proportions status & Better AutoBone launcher */}
        <div className="flex flex-col gap-2">
          <Typography
            variant="section-title"
            id="home-smart_tracking-settings-proportions"
          />
          <div className="flex flex-wrap items-center justify-between gap-2 bg-background-70 rounded-md px-3 py-2.5">
            <div className="flex items-center gap-2">
              <span
                className={
                  isCalibrated
                    ? 'inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5'
                    : 'inline-flex items-center gap-1.5 text-standard-bold text-status-warning bg-status-warning bg-opacity-20 rounded-md px-2 py-0.5'
                }
              >
                <span
                  className={
                    isCalibrated
                      ? 'w-2 h-2 rounded-full bg-status-success'
                      : 'w-2 h-2 rounded-full bg-status-warning'
                  }
                />
                {isCalibrated
                  ? l10n.getString('home-smart_tracking-proportions-calibrated')
                  : l10n.getString('home-smart_tracking-proportions-default')}
              </span>
              <Typography color="secondary">
                {`${proportions.currentHeightCm.toFixed(1)} cm`}
              </Typography>
            </div>
            <Button
              variant="primary"
              className="py-1.5 px-3"
              onClick={onOpenProportions}
              id="home-smart_tracking-proportions-calibrate"
            />
          </div>
        </div>

        {/* Stay Aligned coexistence info */}
        <div className="bg-background-70 rounded-md px-3 py-2">
          <Typography
            color="secondary"
            id="home-smart_tracking-settings-stay_aligned_note"
          />
        </div>

        <div className="flex justify-end">
          <Button variant="tertiary" onClick={onClose} id="home-settings-close" />
        </div>
      </div>
    </BaseModal>
  );
}

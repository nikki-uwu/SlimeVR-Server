import { useState } from 'react';
import { useLocalization } from '@fluent/react';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { useSmartTracking } from '@/hooks/smart-tracking';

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

  const {
    config,
    strapSelfId,
    proportions,
    poseDisagreementGuard,
    onlineMounting,
  } = status;
  const poseGuardEnabled = config.poseDisagreementGuardEnabled ?? true;
  const poseGuardActive = poseGuardEnabled && !!poseDisagreementGuard?.active;
  const poseGuardStatusText = !poseGuardEnabled
    ? l10n.getString('home-smart_tracking-status-off')
    : poseGuardActive
      ? `${l10n.getString('home-smart_tracking-status-active')} · ${poseDisagreementGuard?.dampedNode ?? 'IMU'} (w=${poseDisagreementGuard!.minW.toFixed(2)})`
      : `${l10n.getString('home-smart_tracking-status-standby')} (w=${(poseDisagreementGuard?.minW ?? 1).toFixed(2)})`;
  const onlineMountingEnabled = config.onlineMountingEnabled ?? true;
  const onlineMountingActive =
    onlineMountingEnabled && !!onlineMounting?.active;
  const onlineMountingMax = onlineMounting?.maxOffsetDeg ?? 0;
  const onlineMountingAcc = onlineMounting?.acceptedSec ?? 0;
  const onlineMountingStatusText = !onlineMountingEnabled
    ? l10n.getString('home-smart_tracking-status-off')
    : onlineMountingActive
      ? `${l10n.getString('home-smart_tracking-status-active')} (${onlineMountingMax.toFixed(1)} deg max, ${onlineMountingAcc.toFixed(0)}s)`
      : `${l10n.getString('home-smart_tracking-status-standby')} (${onlineMountingAcc.toFixed(0)}s)`;
  const isCalibrated = proportions.status === 'CALIBRATED';
  const eyeHeightCm = proportions.eyeHeightCm ?? proportions.currentHeightCm;
  const fullHeightCm = proportions.estimatedFullHeightCm ?? eyeHeightCm / 0.936;

  return (
    <BaseModal
      isOpen={isOpen}
      appendClasses="max-w-xl w-full"
      closeable
      onRequestClose={onClose}
    >
      <div className="flex flex-col gap-4">
        <Typography
          variant="main-title"
          id="home-smart_tracking-settings-title"
        />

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
                await updateConfig({
                  warmStartStraps: e.currentTarget.checked,
                });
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
                {`Eye ${eyeHeightCm.toFixed(1)} cm · Est. Full ${fullHeightCm.toFixed(1)} cm`}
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

        {/* High-Disturbance Tracker Filter */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <Typography
              variant="section-title"
              id="home-smart_tracking-settings-pose_guard"
            />
            <span
              className={
                !poseGuardEnabled
                  ? 'inline-flex items-center gap-1.5 text-standard-bold text-background-10 bg-background-70 rounded-md px-2 py-0.5'
                  : poseGuardActive
                    ? 'inline-flex items-center gap-1.5 text-standard-bold text-status-warning bg-status-warning bg-opacity-20 rounded-md px-2 py-0.5'
                    : 'inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5'
              }
            >
              <span
                className={
                  !poseGuardEnabled
                    ? 'w-2 h-2 rounded-full bg-background-30'
                    : poseGuardActive
                      ? 'w-2 h-2 rounded-full bg-status-warning animate-pulse'
                      : 'w-2 h-2 rounded-full bg-status-success'
                }
              />
              {poseGuardStatusText}
            </span>
          </div>
          <CheckboxInternal
            name="smartTracking.poseDisagreementGuardEnabled"
            variant="toggle"
            outlined
            color="secondary"
            checked={poseGuardEnabled}
            disabled={busy}
            label={l10n.getString(
              'home-smart_tracking-settings-pose_guard_toggle'
            )}
            onChange={async (e) => {
              setBusy(true);
              try {
                await updateConfig({
                  poseDisagreementGuardEnabled: e.currentTarget.checked,
                });
              } finally {
                setBusy(false);
              }
            }}
          />
        </div>

        {/* Online Mounting Adaptation */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <Typography
              variant="section-title"
              id="home-smart_tracking-settings-online_mounting"
            />
            <span
              className={
                !onlineMountingEnabled
                  ? 'inline-flex items-center gap-1.5 text-standard-bold text-background-10 bg-background-70 rounded-md px-2 py-0.5'
                  : 'inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5'
              }
            >
              <span
                className={
                  !onlineMountingEnabled
                    ? 'w-2 h-2 rounded-full bg-background-30'
                    : onlineMountingActive
                      ? 'w-2 h-2 rounded-full bg-status-success animate-pulse'
                      : 'w-2 h-2 rounded-full bg-status-success'
                }
              />
              {onlineMountingStatusText}
            </span>
          </div>
          <CheckboxInternal
            name="smartTracking.onlineMountingEnabled"
            variant="toggle"
            outlined
            color="secondary"
            checked={onlineMountingEnabled}
            disabled={busy}
            label={l10n.getString(
              'home-smart_tracking-settings-online_mounting_toggle'
            )}
            onChange={async (e) => {
              setBusy(true);
              try {
                await updateConfig({
                  onlineMountingEnabled: e.currentTarget.checked,
                });
              } finally {
                setBusy(false);
              }
            }}
          />
        </div>

        {/* Low-impact background scheduling */}
        <div className="flex flex-col gap-2">
          <Typography
            variant="section-title"
            id="home-smart_tracking-settings-performance"
          />
          <CheckboxInternal
            name="smartTracking.lowImpactScheduling"
            variant="toggle"
            outlined
            color="secondary"
            checked={config.lowImpactScheduling ?? true}
            disabled={busy}
            label={l10n.getString('home-smart_tracking-settings-low_impact')}
            onChange={async (e) => {
              setBusy(true);
              try {
                await updateConfig({
                  lowImpactScheduling: e.currentTarget.checked,
                });
              } finally {
                setBusy(false);
              }
            }}
          />
        </div>

        {/* Stay Aligned coexistence info */}
        <div className="bg-background-70 rounded-md px-3 py-2">
          <Typography
            color="secondary"
            id="home-smart_tracking-settings-stay_aligned_note"
          />
        </div>

        <div className="flex justify-end">
          <Button
            variant="tertiary"
            onClick={onClose}
            id="home-settings-close"
          />
        </div>
      </div>
    </BaseModal>
  );
}

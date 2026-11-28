import { useState } from 'react';
import { useLocalization } from '@fluent/react';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { useSmartTracking } from '@/hooks/smart-tracking';

const SEATED_SLOT_LABELS = [
  'Hip',
  'Waist',
  'Chest',
  'L Thigh',
  'R Thigh',
  'L Shin',
  'R Shin',
  'L Arm',
  'R Arm',
];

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
    seatedDrift,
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
  const seatedDriftEnabled = config.seatedDriftEnabled ?? true;
  const seatedPostureActive =
    seatedDriftEnabled && !!seatedDrift?.seatedPostureActive;
  const seatedDriftStatusText = !seatedDriftEnabled
    ? l10n.getString('home-smart_tracking-status-off')
    : seatedPostureActive
      ? l10n.getString('home-smart_tracking-status-active_seated')
      : l10n.getString('home-smart_tracking-status-standby');
  const learnedAxisList = seatedDrift?.learnedAxisCount ?? [];
  const estDriftList = seatedDrift?.estDriftDpm ?? [];
  const appliedSeatedList = seatedDrift?.appliedSeatedDeg ?? [];
  const totalLearnedAxes = learnedAxisList.reduce((acc, v) => acc + v, 0);
  const totalPossibleAxes = learnedAxisList.length * 3;
  const activeSeatedSlots = learnedAxisList
    .map((axes, idx) => ({
      slot: idx,
      axes,
      dpm: estDriftList[idx] ?? 0,
      appliedDeg: appliedSeatedList[idx] ?? 0,
    }))
    .filter(
      (s) =>
        s.axes > 0 || Math.abs(s.dpm) >= 0.05 || Math.abs(s.appliedDeg) >= 0.05
    );
  const isCalibrated = proportions.status === 'CALIBRATED';
  const eyeHeightCm = proportions.eyeHeightCm ?? proportions.currentHeightCm;
  const fullHeightCm = proportions.estimatedFullHeightCm ?? eyeHeightCm / 0.936;

  return (
    <BaseModal
      isOpen={isOpen}
      appendClasses="max-w-xl w-full max-h-[90vh] overflow-y-auto"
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

        {/* Seated & Lying Drift Pre-Compensation */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <Typography
              variant="section-title"
              id="home-smart_tracking-settings-seated_drift"
            />
            <span
              className={
                !seatedDriftEnabled
                  ? 'inline-flex items-center gap-1.5 text-standard-bold text-background-10 bg-background-70 rounded-md px-2 py-0.5'
                  : 'inline-flex items-center gap-1.5 text-standard-bold text-status-success bg-status-success bg-opacity-20 rounded-md px-2 py-0.5'
              }
            >
              <span
                className={
                  !seatedDriftEnabled
                    ? 'w-2 h-2 rounded-full bg-background-30'
                    : seatedPostureActive
                      ? 'w-2 h-2 rounded-full bg-status-success animate-pulse'
                      : 'w-2 h-2 rounded-full bg-status-success'
                }
              />
              {seatedDriftStatusText}
            </span>
          </div>
          <CheckboxInternal
            name="smartTracking.seatedDriftEnabled"
            variant="toggle"
            outlined
            color="secondary"
            checked={seatedDriftEnabled}
            disabled={busy}
            label={l10n.getString(
              'home-smart_tracking-settings-seated_drift_toggle'
            )}
            onChange={async (e) => {
              setBusy(true);
              try {
                await updateConfig({
                  seatedDriftEnabled: e.currentTarget.checked,
                });
              } finally {
                setBusy(false);
              }
            }}
          />
          {seatedDrift && (
            <div className="flex flex-col gap-1.5 bg-background-70 rounded-md px-3 py-2">
              <Typography color="secondary">
                {`Active seated trackers: ${seatedDrift.activeSeatedCount} · 3D PCB axes learned: ${totalLearnedAxes}/${totalPossibleAxes}`}
              </Typography>
              {activeSeatedSlots.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {activeSeatedSlots.map((s) => (
                    <span
                      key={s.slot}
                      className="text-standard text-background-20 bg-background-80 rounded px-2 py-0.5"
                    >
                      {`${SEATED_SLOT_LABELS[s.slot] ?? `Slot ${s.slot + 1}`}: ${s.axes}/3 axes · ${s.dpm.toFixed(1)} dpm (${s.appliedDeg >= 0 ? '+' : ''}${s.appliedDeg.toFixed(1)} deg)`}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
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

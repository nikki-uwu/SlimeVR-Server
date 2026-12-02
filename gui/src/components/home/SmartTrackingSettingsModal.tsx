import { useEffect, useRef, useState } from 'react';
import { useLocalization } from '@fluent/react';
import { BaseModal } from '@/components/commons/BaseModal';
import { Typography } from '@/components/commons/Typography';
import { Button } from '@/components/commons/Button';
import { CheckboxInternal } from '@/components/commons/Checkbox';
import { WarningIcon } from '@/components/commons/icon/WarningIcon';
import {
  fmtNum,
  fmtSignedNum,
  getLastSidebandError,
  useSmartTracking,
} from '@/hooks/smart-tracking';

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
  const {
    available,
    status,
    lastError,
    updateConfig,
    resetStraps,
    resetLearnedState,
    fetchSupportSummary,
  } = useSmartTracking();
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const [supportNotice, setSupportNotice] = useState<
    'cleared' | 'copied' | null
  >(null);
  const mountedRef = useRef(true);
  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (noticeTimerRef.current !== null) clearTimeout(noticeTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!isOpen) {
      setConfirmReset(false);
      setSupportNotice(null);
      setActionError(null);
    }
  }, [isOpen]);

  if (!status) return null;

  const {
    config,
    strapSelfId,
    proportions,
    poseDisagreementGuard,
    onlineMounting,
    seatedDrift,
  } = status;
  const sharkEnabled = config.sharkEnabled !== false;
  const poseGuardEnabled = config.poseDisagreementGuardEnabled ?? false;
  const poseGuardActive = poseGuardEnabled && !!poseDisagreementGuard?.active;
  const poseGuardStatusText = !poseGuardEnabled
    ? l10n.getString('home-smart_tracking-status-off')
    : poseGuardActive
      ? `${l10n.getString('home-smart_tracking-status-active')} | ${poseDisagreementGuard?.dampedNode ?? 'IMU'} (w=${fmtNum(poseDisagreementGuard?.minW, 2, '1.00')})`
      : `${l10n.getString('home-smart_tracking-status-standby')} (w=${fmtNum(poseDisagreementGuard?.minW, 2, '1.00')})`;
  const onlineMountingEnabled = config.onlineMountingEnabled ?? true;
  const onlineMountingActive =
    onlineMountingEnabled && !!onlineMounting?.active;
  const onlineMountingMax = onlineMounting?.maxOffsetDeg ?? 0;
  const onlineMountingAcc = onlineMounting?.acceptedSec ?? 0;
  const onlineMountingStatusText = !onlineMountingEnabled
    ? l10n.getString('home-smart_tracking-status-off')
    : onlineMountingActive
      ? `${l10n.getString('home-smart_tracking-status-active')} (${fmtNum(onlineMountingMax, 1, '0.0')} deg max, ${fmtNum(onlineMountingAcc, 0, '0')}s)`
      : `${l10n.getString('home-smart_tracking-status-standby')} (${fmtNum(onlineMountingAcc, 0, '0')}s)`;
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
  const controlsDisabled = busy || !available;
  const modulesDisabled = controlsDisabled || !sharkEnabled;
  const displayedError = actionError || (available ? null : lastError);

  const flashNotice = (kind: 'cleared' | 'copied') => {
    if (noticeTimerRef.current !== null) clearTimeout(noticeTimerRef.current);
    setSupportNotice(kind);
    noticeTimerRef.current = setTimeout(() => {
      noticeTimerRef.current = null;
      if (mountedRef.current) setSupportNotice(null);
    }, 3500);
  };

  const runMutation = async (fn: () => Promise<unknown>): Promise<boolean> => {
    setBusy(true);
    setActionError(null);
    try {
      const res = await fn();
      if (!mountedRef.current) return false;
      if (!res) {
        setActionError(
          getLastSidebandError() || 'Unable to update Smart Tracking setting.'
        );
        return false;
      }
      return true;
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  const handleCopySupport = async () => {
    setBusy(true);
    setConfirmReset(false);
    setActionError(null);
    try {
      const summary = await fetchSupportSummary();
      if (!mountedRef.current) return;
      if (!navigator.clipboard?.writeText)
        throw new Error('Clipboard API is unavailable in this environment.');
      await navigator.clipboard.writeText(summary);
      if (mountedRef.current) flashNotice('copied');
    } catch (err) {
      if (mountedRef.current)
        setActionError(
          err instanceof Error && err.message
            ? err.message
            : 'Failed to copy support summary.'
        );
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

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

        {!available && (
          <div
            role="alert"
            className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-50 rounded-md px-3 py-2 flex items-center gap-2 text-status-warning"
          >
            <span className="flex-shrink-0">
              <WarningIcon width={18} />
            </span>
            <Typography>
              Smart Tracking sideband is offline. Settings are read-only until
              reconnected.
            </Typography>
          </div>
        )}

        {displayedError && (
          <div
            role="alert"
            className="bg-status-critical bg-opacity-15 border border-status-critical border-opacity-50 rounded-md px-3 py-2"
          >
            <Typography>{displayedError}</Typography>
          </div>
        )}

        {/* Master SHARK ON/OFF Bypass */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <Typography
              variant="section-title"
              id="home-smart_tracking-settings-master_shark"
            />
            <span
              className={`inline-flex items-center gap-1.5 text-standard-bold rounded-md px-2 py-0.5 bg-opacity-20 ${sharkEnabled ? 'text-status-success bg-status-success' : 'text-status-warning bg-status-warning'}`}
            >
              <span
                className={`w-2 h-2 rounded-full ${sharkEnabled ? 'bg-status-success' : 'bg-status-warning'}`}
              />
              {l10n.getString(
                sharkEnabled
                  ? 'home-smart_tracking-status-active'
                  : 'home-smart_tracking-status-bypassed'
              )}
            </span>
          </div>
          <CheckboxInternal
            name="smartTracking.sharkEnabled"
            variant="toggle"
            outlined
            color="secondary"
            checked={sharkEnabled}
            disabled={controlsDisabled}
            label={l10n.getString(
              'home-smart_tracking-settings-master_shark_toggle'
            )}
            onChange={(e) => {
              const v = e.currentTarget.checked;
              void runMutation(() => updateConfig({ sharkEnabled: v }));
            }}
          />
          {!sharkEnabled && (
            <div className="bg-status-warning bg-opacity-15 border border-status-warning border-opacity-40 rounded-md px-3 py-2">
              <Typography
                color="secondary"
                id="home-smart_tracking-settings-master_shark_off_note"
              />
            </div>
          )}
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
            disabled={modulesDisabled}
            label={l10n.getString('home-smart_tracking-settings-warm_start')}
            onChange={(e) => {
              const checked = e.currentTarget.checked;
              void runMutation(() =>
                updateConfig({
                  warmStartStraps: checked,
                })
              );
            }}
          />
          <div className="flex items-center justify-between gap-2 bg-background-70 rounded-md px-3 py-2">
            <Typography color="secondary">
              {`Converged edges: ${strapSelfId.nGreen} / ${strapSelfId.edges.length} | ${fmtNum(strapSelfId.tAccumS, 0, '0')}s`}
            </Typography>
            <Button
              variant="tertiary"
              disabled={modulesDisabled}
              className="py-1.5 px-3"
              onClick={() => {
                void runMutation(() => resetStraps());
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
                {`Eye ${fmtNum(eyeHeightCm, 1)} cm | Est. Full ${fmtNum(fullHeightCm, 1)} cm`}
              </Typography>
            </div>
            <Button
              variant="primary"
              className="py-1.5 px-3"
              disabled={controlsDisabled}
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
            disabled={modulesDisabled}
            label={l10n.getString(
              'home-smart_tracking-settings-pose_guard_toggle'
            )}
            onChange={(e) => {
              const checked = e.currentTarget.checked;
              void runMutation(() =>
                updateConfig({
                  poseDisagreementGuardEnabled: checked,
                })
              );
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
            disabled={modulesDisabled}
            label={l10n.getString(
              'home-smart_tracking-settings-online_mounting_toggle'
            )}
            onChange={(e) => {
              const checked = e.currentTarget.checked;
              void runMutation(() =>
                updateConfig({
                  onlineMountingEnabled: checked,
                })
              );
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
            disabled={modulesDisabled}
            label={l10n.getString(
              'home-smart_tracking-settings-seated_drift_toggle'
            )}
            onChange={(e) => {
              const checked = e.currentTarget.checked;
              void runMutation(() =>
                updateConfig({
                  seatedDriftEnabled: checked,
                })
              );
            }}
          />
          {seatedDrift && (
            <div className="flex flex-col gap-1.5 bg-background-70 rounded-md px-3 py-2">
              <Typography color="secondary">
                {`Active seated trackers: ${seatedDrift.activeSeatedCount} | 3D PCB axes learned: ${totalLearnedAxes}/${totalPossibleAxes}`}
              </Typography>
              {activeSeatedSlots.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {activeSeatedSlots.map((s) => (
                    <span
                      key={s.slot}
                      className="text-standard text-background-20 bg-background-80 rounded px-2 py-0.5"
                    >
                      {`${SEATED_SLOT_LABELS[s.slot] ?? `Slot ${s.slot + 1}`}: ${s.axes}/3 axes | ${fmtNum(s.dpm, 1, '0.0')} dpm (${fmtSignedNum(s.appliedDeg, 1, '0.0')} deg)`}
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
            disabled={modulesDisabled}
            label={l10n.getString('home-smart_tracking-settings-low_impact')}
            onChange={(e) => {
              const checked = e.currentTarget.checked;
              void runMutation(() =>
                updateConfig({
                  lowImpactScheduling: checked,
                })
              );
            }}
          />
        </div>

        {/* Support & Troubleshooting */}
        <div className="flex flex-col gap-2">
          <Typography
            variant="section-title"
            id="home-smart_tracking-settings-support"
          />
          <div className="flex flex-wrap items-center justify-between gap-2 bg-background-70 rounded-md px-3 py-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant={confirmReset ? 'primary' : 'tertiary'}
                className="py-1.5 px-3"
                disabled={controlsDisabled}
                onClick={() => {
                  if (!confirmReset) {
                    setSupportNotice(null);
                    setConfirmReset(true);
                    return;
                  }
                  setConfirmReset(false);
                  void runMutation(() => resetLearnedState()).then((ok) => {
                    if (ok && mountedRef.current) flashNotice('cleared');
                  });
                }}
                id={
                  confirmReset
                    ? 'home-smart_tracking-settings-reset_learned_confirm'
                    : 'home-smart_tracking-settings-reset_learned'
                }
              />
              {confirmReset && (
                <Button
                  variant="tertiary"
                  className="py-1.5 px-3"
                  disabled={busy}
                  onClick={() => setConfirmReset(false)}
                  id="home-smart_tracking-proportions-cancel"
                />
              )}
              <Button
                variant="tertiary"
                className="py-1.5 px-3"
                disabled={controlsDisabled}
                onClick={() => void handleCopySupport()}
                id={
                  supportNotice === 'copied'
                    ? 'home-smart_tracking-settings-support_copied'
                    : 'home-smart_tracking-settings-copy_support'
                }
              />
            </div>
            {supportNotice === 'cleared' && (
              <Typography
                color="text-status-success"
                bold
                id="home-smart_tracking-settings-reset_learned_done"
              />
            )}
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

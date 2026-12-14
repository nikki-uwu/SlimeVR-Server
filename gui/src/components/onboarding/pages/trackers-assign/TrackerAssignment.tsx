import { useLocalization } from '@fluent/react';
import classNames from 'classnames';
import { useCallback, useMemo, useState, useEffect } from 'react';
import { useForm } from 'react-hook-form';
import {
  AssignTrackerRequestT,
  BodyPart,
  QuatT,
  RpcMessage,
  TrackerIdT,
  SettingsRequestT,
  SettingsResponseT,
  TapDetectionSettingsT,
  ChangeSettingsRequestT,
  TapDetectionSetupNotificationT,
} from 'solarxr-protocol';
import { Quaternion } from 'three';
import { useChokerWarning } from '@/hooks/choker-warning';
import { useOnboarding } from '@/hooks/onboarding';
import { useWebsocketAPI } from '@/hooks/websocket-api';
import { Button } from '@/components/commons/Button';
import { CheckBox } from '@/components/commons/Checkbox';
import { TipBox } from '@/components/commons/TipBox';
import { Typography } from '@/components/commons/Typography';
import {
  ASSIGNMENT_RULES,
  BodyAssignment,
  LOWER_BODY,
} from '@/components/onboarding/BodyAssignment';
import { NeckWarningModal } from '@/components/onboarding/NeckWarningModal';
import { MountingSelectionMenu } from '@/components/onboarding/pages/mounting/MountingSelectionMenu';
import { TrackerSelectionMenu } from './TrackerSelectionMenu';
import { defaultConfig, useConfig } from '@/hooks/config';
import { playTapSetupSound } from '@/sounds/sounds';
import { useBreakpoint } from '@/hooks/breakpoint';
import { TrackerAssignOptions } from './TrackerAssignOptions';
import {
  MountingOrientationDegreesToQuatT,
  QuaternionFromQuatT,
} from '@/maths/quaternion';
import { useAtomValue } from 'jotai';
import {
  assignedTrackersAtom,
  FlatDeviceTracker,
  flatTrackersAtom,
} from '@/store/app-store';

export type BodyPartError = {
  label: string | undefined;
  affectedRoles: BodyPart[];
};

interface FlatDeviceTrackerDummy {
  tracker: {
    trackerId: TrackerIdT;
    info: undefined;
  };
}

interface MountingTargetId {
  trackerNum: number;
  deviceId: number | undefined;
}

export function TrackerAssignmentPanel({
  embedded = false,
  title,
  description,
}: {
  embedded?: boolean;
  title?: string;
  description?: string;
}) {
  const { isMd } = useBreakpoint('md');
  const { l10n } = useLocalization();
  const { config, setConfig } = useConfig();
  const { state, slimeSet } = useOnboarding();
  const { sendRPCPacket, useRPCPacket } = useWebsocketAPI();
  const defaultValues = {
    mirrorView: config?.mirrorView ?? defaultConfig.mirrorView,
  };
  const { control, watch } = useForm<{
    mirrorView: boolean;
  }>({ defaultValues });
  const { mirrorView } = watch();
  const [selectedRole, setSelectRole] = useState<BodyPart>(BodyPart.NONE);
  const [selectedMountingTarget, setSelectedMountingTarget] =
    useState<MountingTargetId | null>(null);

  const assignedTrackers = useAtomValue(assignedTrackersAtom);
  const trackers = useAtomValue(flatTrackersAtom);

  useEffect(() => {
    setConfig({ mirrorView });
  }, [mirrorView]);

  const [tapDetectionSettings, setTapDetectionSettings] = useState<Omit<
    TapDetectionSettingsT,
    'pack'
  > | null>(null);

  useEffect(() => {
    sendRPCPacket(RpcMessage.SettingsRequest, new SettingsRequestT());
  }, []);

  useRPCPacket(RpcMessage.SettingsResponse, (settings: SettingsResponseT) => {
    if (settings.tapDetectionSettings) {
      setTapDetectionSettings(settings.tapDetectionSettings);
    }
  });

  useEffect(() => {
    if (!tapDetectionSettings) return;
    const newTapSettings = new TapDetectionSettingsT(
      tapDetectionSettings.fullResetDelay,
      tapDetectionSettings.fullResetEnabled,
      tapDetectionSettings.fullResetTaps,
      tapDetectionSettings.yawResetDelay,
      tapDetectionSettings.yawResetEnabled,
      tapDetectionSettings.yawResetTaps,
      tapDetectionSettings.mountingResetDelay,
      tapDetectionSettings.mountingResetEnabled,
      tapDetectionSettings.mountingResetTaps,
      true,
      null,
      tapDetectionSettings.yawResetTracker,
      tapDetectionSettings.fullResetTracker,
      tapDetectionSettings.mountingResetTracker
    );

    sendRPCPacket(
      RpcMessage.ChangeSettingsRequest,
      new ChangeSettingsRequestT(
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        newTapSettings
      )
    );

    return () => {
      newTapSettings.setupMode = false;
      sendRPCPacket(
        RpcMessage.ChangeSettingsRequest,
        new ChangeSettingsRequestT(
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          newTapSettings
        )
      );
    };
  }, [tapDetectionSettings]);

  const trackerPartGrouped = useMemo(
    () =>
      assignedTrackers.reduce<{ [key: number]: FlatDeviceTracker[] }>(
        (curr, td) => {
          const key = td.tracker.info?.bodyPart || BodyPart.NONE;
          return {
            ...curr,
            [key]: [...(curr[key] || []), td],
          };
        },
        {}
      ),
    [assignedTrackers]
  );

  const selectedMountingTracker = useMemo(() => {
    if (!selectedMountingTarget) return null;
    return (
      assignedTrackers.find(
        (td) =>
          td.tracker.trackerId?.trackerNum ===
            selectedMountingTarget.trackerNum &&
          td.tracker.trackerId?.deviceId?.id === selectedMountingTarget.deviceId
      ) || null
    );
  }, [assignedTrackers, selectedMountingTarget]);

  const currMountingRotation = useMemo(() => {
    if (!selectedMountingTracker) return undefined;
    return QuaternionFromQuatT(
      selectedMountingTracker.tracker.info?.mountingOrientation
    );
  }, [selectedMountingTracker]);

  const handleOpenMounting = useCallback((td: FlatDeviceTracker) => {
    const trackerId = td.tracker.trackerId;
    if (!trackerId) return;
    setSelectedMountingTarget({
      trackerNum: trackerId.trackerNum,
      deviceId: trackerId.deviceId?.id,
    });
  }, []);

  const onMountingDirectionSelected = useCallback(
    (mountingOrientationDegrees: Quaternion) => {
      if (!selectedMountingTracker) {
        setSelectedMountingTarget(null);
        return;
      }

      const assignreq = new AssignTrackerRequestT();
      assignreq.mountingOrientation = MountingOrientationDegreesToQuatT(
        mountingOrientationDegrees
      );
      assignreq.bodyPosition =
        selectedMountingTracker.tracker.info?.bodyPart || BodyPart.NONE;
      assignreq.trackerId = selectedMountingTracker.tracker.trackerId;
      assignreq.allowDriftCompensation = false;

      sendRPCPacket(RpcMessage.AssignTrackerRequest, assignreq);
      setSelectedMountingTarget(null);
    },
    [selectedMountingTracker, sendRPCPacket]
  );

  const rolesWithErrors = useMemo(() => {
    const trackerRoles = trackers.map(
      ({ tracker }) => tracker.info?.bodyPart || BodyPart.NONE
    );

    const message = (assignedRole: BodyPart) => {
      const unassignedRoles: [BodyPart | BodyPart[], boolean][] = (
        ASSIGNMENT_RULES[assignedRole] || []
      ).map((part) => [
        part,
        Array.isArray(part)
          ? trackerRoles.some((tr) => part.includes(tr))
          : trackerRoles.includes(part),
      ]);

      // Special exception for waist/hip: https://github.com/SlimeVR/SlimeVR-Server/issues/612
      if (
        (assignedRole === BodyPart.HIP || assignedRole === BodyPart.WAIST) &&
        !trackerRoles.some((t) => LOWER_BODY.has(t))
      ) {
        return;
      }

      if (unassignedRoles.every(([, state]) => state)) return;

      return {
        affectedRoles: unassignedRoles
          .filter(([, state]) => !state)
          .flatMap(([part]) => part),
        label: l10n.getString(
          `onboarding-assign_trackers-warning-${BodyPart[assignedRole]}`,
          {
            unassigned: unassignedRoles
              .map(([, state]) => state)
              .reduce((acc, cur, i) => acc + (Number(cur) << i), 0),
          }
        ),
      };
    };

    return Object.keys(BodyPart)
      .map<BodyPart>((key) => +key)
      .filter((key) => typeof key === 'number' && !Number.isNaN(key))
      .reduce<Record<BodyPart, BodyPartError>>((curr, role) => {
        return {
          ...curr,
          [role]: trackerRoles.find((tr) => tr === role)
            ? message(role)
            : undefined,
        };
      }, {} as any);
  }, [trackers]);

  const onTrackerSelected = (
    tracker: FlatDeviceTracker | FlatDeviceTrackerDummy | null
  ) => {
    const assign = (
      role: BodyPart,
      rotation: QuatT | null,
      trackerId: TrackerIdT | null
    ) => {
      const assignreq = new AssignTrackerRequestT();

      assignreq.bodyPosition = role;
      assignreq.mountingOrientation = rotation;
      assignreq.trackerId = trackerId;
      assignreq.allowDriftCompensation = false;

      sendRPCPacket(RpcMessage.AssignTrackerRequest, assignreq);
    };

    (trackerPartGrouped[selectedRole] || []).forEach((td) =>
      assign(
        BodyPart.NONE,
        td.tracker.info?.mountingOrientation || null,
        td.tracker.trackerId
      )
    );

    if (!tracker) {
      setSelectRole(BodyPart.NONE);
      return;
    }
    assign(
      selectedRole,
      tracker.tracker.info?.mountingOrientation || null,
      tracker.tracker.trackerId
    );
    setSelectRole(BodyPart.NONE);
  };

  useRPCPacket(
    RpcMessage.TapDetectionSetupNotification,
    (tapSetup: TapDetectionSetupNotificationT) => {
      if (selectedRole === BodyPart.NONE || !tapSetup.trackerId) return;
      onTrackerSelected({
        tracker: { trackerId: tapSetup.trackerId, info: undefined },
      });
      playTapSetupSound(config?.feedbackSoundVolume);
    }
  );

  const unassignAll = () => {
    assignedTrackers.forEach((td) => {
      const assignreq = new AssignTrackerRequestT();
      assignreq.bodyPosition = BodyPart.NONE;
      assignreq.trackerId = td.tracker.trackerId;
      sendRPCPacket(RpcMessage.AssignTrackerRequest, assignreq);
    });
  };

  const { closeChokerWarning, tryOpenChokerWarning, shouldShowChokerWarn } =
    useChokerWarning({
      next: setSelectRole,
    });

  const firstError = Object.values(rolesWithErrors).find((r) => !!r);

  return (
    <>
      <TrackerSelectionMenu
        bodyPart={selectedRole}
        isOpen={selectedRole !== BodyPart.NONE}
        onClose={() => setSelectRole(BodyPart.NONE)}
        onTrackerSelected={onTrackerSelected}
      />
      <MountingSelectionMenu
        bodyPart={selectedMountingTracker?.tracker.info?.bodyPart}
        currRotation={currMountingRotation}
        isOpen={selectedMountingTracker !== null}
        onClose={() => setSelectedMountingTarget(null)}
        onDirectionSelected={onMountingDirectionSelected}
      />
      <NeckWarningModal
        isOpen={shouldShowChokerWarn}
        overlayClassName={classNames(
          'fixed top-0 right-0 left-0 bottom-0 flex flex-col items-center w-full h-full justify-center bg-background-90 bg-opacity-90 z-20'
        )}
        onClose={() => closeChokerWarning(true)}
        accept={() => closeChokerWarning(false)}
      />
      <div
        className={classNames(
          'w-full flex justify-center',
          embedded ? 'p-0' : 'h-full xs:p-4 p-2'
        )}
      >
        <div
          className={classNames(
            'flex xs:gap-4 gap-3 w-full flex-col md:flex-row',
            embedded ? 'max-w-none' : 'max-w-[1400px]'
          )}
        >
          <div
            className={classNames(
              'flex flex-col xs:gap-3 gap-2 w-full',
              embedded ? 'md:max-w-sm' : 'md:max-w-md'
            )}
          >
            {!embedded && (
              <Typography variant="main-title" color="accent">
                {title ?? l10n.getString('onboarding-assign_trackers-title')}
              </Typography>
            )}
            {embedded && title && (
              <Typography variant="section-title">{title}</Typography>
            )}
            <Typography color={embedded ? 'secondary' : 'primary'}>
              {description ??
                l10n.getString('onboarding-assign_trackers-description')}
            </Typography>
            <Typography>
              {l10n.getString('onboarding-assign_trackers-assigned', {
                assigned: assignedTrackers.length,
                trackers: trackers.length,
              })}
            </Typography>
            <TipBox className="xs:p-4 w-full">
              {l10n.getString('tips-find_tracker')}
            </TipBox>
            {!!firstError && (
              <div className="bg-status-warning text-background-60 px-3 py-2 text-justify rounded-md">
                <div className="flex flex-col gap-1 whitespace-normal">
                  <span>{firstError.label}</span>
                </div>
              </div>
            )}
            <div className="flex flex-col gap-2">
              <TrackerAssignOptions variant={!isMd ? 'dropdown' : 'radio'} />
              <CheckBox
                control={control}
                label={l10n.getString('onboarding-assign_trackers-mirror_view')}
                name="mirrorView"
                variant="toggle"
              />
              {(embedded || state.alonePage) && (
                <Button
                  variant={embedded ? 'tertiary' : 'secondary'}
                  onClick={unassignAll}
                  id="onboarding-assign_trackers-unassign_all"
                />
              )}
              {!embedded && (
                <div className="flex flex-row">
                  {!state.alonePage && (
                    <>
                      {state.alonePage && (
                        <Button variant="secondary" to="/onboarding/wifi-creds">
                          {l10n.getString('onboarding-previous_step')}
                        </Button>
                      )}
                      {!state.alonePage && (
                        <Button
                          variant="secondary"
                          to={
                            slimeSet &&
                            ['butterfly', 'dongle-slime'].includes(slimeSet)
                              ? '/onboarding/dongle'
                              : '/onboarding/wifi-creds'
                          }
                        >
                          {l10n.getString('onboarding-previous_step')}
                        </Button>
                      )}
                      <Button
                        variant="primary"
                        to="/onboarding/mounting/choose"
                        disabled={
                          assignedTrackers.length === 0 && trackers.length > 0
                        }
                        className="ml-auto"
                      >
                        {l10n.getString('onboarding-continue')}
                      </Button>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
          <div className="flex fill-background-50 items-center justify-center flex-grow min-w-0">
            <div
              className={classNames(
                'w-full max-w-[920px] flex flex-col overflow-y-clip',
                embedded
                  ? 'min-h-[540px] md:h-[620px] py-2'
                  : 'md:w-full md:h-full h-full tall:py-10'
              )}
            >
              <BodyAssignment
                dotSize={15}
                onlyAssigned={false}
                highlightedRoles={firstError?.affectedRoles || []}
                rolesWithErrors={rolesWithErrors}
                assignMode={config?.assignMode ?? null}
                mirror={mirrorView}
                onRoleSelected={tryOpenChokerWarning}
                onMountingClick={handleOpenMounting}
              />
            </div>
          </div>
        </div>
      </div>
    </>
  );
}

export function TrackersAssignPage() {
  const { applyProgress } = useOnboarding();
  applyProgress(0.5);

  return <TrackerAssignmentPanel />;
}

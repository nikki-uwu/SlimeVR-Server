import { useLocalization } from '@fluent/react';
import { useTrackingChecklist } from '@/hooks/tracking-checklist';
import { TrackingChecklist } from './tracking-checklist/TrackingChecklist';
import { SkeletonVisualizerWidget } from './widgets/SkeletonVisualizerWidget';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import classNames from 'classnames';
import { Typography } from './commons/Typography';
import { Button } from './commons/Button';
import { useLocaleConfig } from '@/i18n/config';
import { useWebsocketAPI } from '@/hooks/websocket-api';
import {
  RpcMessage,
  SkeletonConfigRequestT,
  SkeletonConfigResponseT,
} from 'solarxr-protocol';
import { Tooltip } from './commons/Tooltip';
import { Vector3 } from 'three';
import { RecordIcon } from './commons/icon/RecordIcon';
import { PauseIcon } from './commons/icon/PauseIcon';
import { HumanIcon } from './commons/icon/HumanIcon';
import { EyeIcon } from './commons/icon/EyeIcon';
import { CloseIcon } from './commons/icon/CloseIcon';
import { WarningIcon } from './commons/icon/WarningIcon';
import { useConfig } from '@/hooks/config';
import { useBHV } from '@/hooks/bvh';
import { usePauseTracking } from '@/hooks/pause-tracking';
import { PlayIcon } from './commons/icon/PlayIcon';
import { useAtom, useAtomValue } from 'jotai';
import {
  showLearnedTrackersAtom,
  smartTrackingAvailableAtom,
  useSmartTracking,
  useSmartTrackingSubscription,
} from '@/hooks/smart-tracking';
import { CHECKBOX_CLASSES } from './commons/Checkbox';

export function PreviewControls({ open }: { open: boolean }) {
  const [userHeight, setUserHeight] = useState('');
  const { currentLocales } = useLocaleConfig();
  const { useRPCPacket, sendRPCPacket } = useWebsocketAPI();

  const {
    state: bvhState,
    toggle: toggleBVH,
    available: bvhAvailable,
  } = useBHV();
  const { paused, toggle: toggleTracking } = usePauseTracking();

  const { cmFormat } = useMemo(() => {
    const cmFormat = Intl.NumberFormat(currentLocales, {
      style: 'unit',
      unit: 'centimeter',
      maximumFractionDigits: 1,
    });
    return { cmFormat };
  }, [currentLocales]);
  useRPCPacket(
    RpcMessage.SkeletonConfigResponse,
    (data: SkeletonConfigResponseT) => {
      if (data.userHeight)
        setUserHeight(cmFormat.format((data.userHeight * 100) / 0.936));
    }
  );

  useEffect(() => {
    sendRPCPacket(
      RpcMessage.SkeletonConfigRequest,
      new SkeletonConfigRequestT()
    );
  }, []);

  return (
    <>
      <Tooltip
        preferedDirection="bottom"
        content={
          <Typography id="onboarding-manual_proportions-estimated_height" />
        }
      >
        <div
          className={classNames(
            'h-10 bg-background-60 p-4 flex items-center rounded-lg justify-center cursor-help w-fit top-2 left-2 absolute',
            {
              'opacity-0': !open,
              'opacity-100': open,
            }
          )}
        >
          <Typography variant="section-title">{userHeight}</Typography>
        </div>
      </Tooltip>
      <div className="absolute bottom-0 pb-4 flex justify-center w-full">
        <div className="flex bg-background-80 bg-opacity-70 rounded-lg gap-2 px-4 py-2 items-center fill-background-10">
          {bvhAvailable && (
            <Tooltip
              content={
                <Typography
                  variant="section-title"
                  id={
                    bvhState === 'idle'
                      ? 'bvh-start_recording'
                      : 'bvh-stop_recording'
                  }
                />
              }
              preferedDirection="top"
            >
              <div
                className={classNames(
                  'flex justify-center items-center w-10 h-10 rounded-full hover:bg-background-60 cursor-pointer',
                  { 'bg-background-60': bvhState !== 'idle' }
                )}
                onClick={() => toggleBVH()}
              >
                {bvhState === 'idle' && <RecordIcon width={20} />}
                {bvhState !== 'idle' && (
                  <div className="w-5 h-5 rounded-full bg-status-critical" />
                )}
              </div>
            </Tooltip>
          )}
          <Tooltip
            content={
              <Typography
                variant="section-title"
                id={paused ? 'tracking-paused' : 'tracking-unpaused'}
              />
            }
            preferedDirection="top"
          >
            <div
              className="flex justify-center items-center w-14 h-14 rounded-full bg-background-60 hover:bg-background-50 cursor-pointer"
              onClick={() => toggleTracking()}
            >
              {!paused && <PauseIcon width={25} />}
              {paused && <PlayIcon width={25} />}
            </div>
          </Tooltip>
          <Tooltip
            content={
              <Typography
                variant="section-title"
                id="preview-mocap_mode_soon"
              />
            }
            preferedDirection="top"
          >
            <div className="flex justify-center items-center w-10 h-10 rounded-full cursor-not-allowed">
              <HumanIcon width={20} />
            </div>
          </Tooltip>
        </div>
      </div>
    </>
  );
}

let filteringAlertDismissed = false;

function PreviewAlerts({ open }: { open: boolean }) {
  const { l10n } = useLocalization();
  const { available, status, startAutoMount, dismissAlert, fixLiveSwap } =
    useSmartTracking();
  const [busyKey, setBusyKey] = useState<'mount' | 'swap' | 'dismiss' | null>(
    null
  );
  const [filteringDismissed, setFilteringDismissed] = useState(
    filteringAlertDismissed
  );
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (
      available &&
      status &&
      !status.filteringWarning &&
      filteringAlertDismissed
    ) {
      filteringAlertDismissed = false;
      setFilteringDismissed(false);
    }
  }, [available, status?.filteringWarning]);

  const sessionShift = status?.sessionShift;
  const liveSwap = status?.liveSwap;
  const showShift = Boolean(
    available &&
    status &&
    sessionShift?.shiftDetected &&
    !sessionShift?.dismissed
  );
  const showSwap = Boolean(
    available && status && liveSwap?.active && !liveSwap?.dismissed
  );
  const showFiltering = Boolean(
    available && status && status.filteringWarning && !filteringDismissed
  );

  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.inert = !open;
    }
  }, [open, showShift, showSwap, showFiltering]);

  if (!available || !status) return null;

  if (!showShift && !showSwap && !showFiltering) return null;

  const cardPointerClass = open ? 'pointer-events-auto' : 'pointer-events-none';
  const mountingIdle = !status.mounting || status.mounting.state === 'IDLE';

  return (
    <div
      ref={containerRef}
      aria-hidden={!open}
      className={classNames(
        'absolute right-2 left-2 top-24 bottom-20 z-20 flex flex-col justify-end pointer-events-none transition-opacity',
        open ? 'opacity-100 visible' : 'opacity-0 invisible'
      )}
    >
      <div
        className={classNames(
          'flex flex-col gap-2 max-h-full overflow-y-auto',
          cardPointerClass
        )}
      >
        {showShift && (
          <div
            className={classNames(
              cardPointerClass,
              'bg-background-80 bg-opacity-90 border border-status-warning border-opacity-50 rounded-lg p-2.5 shadow-md flex flex-col gap-2'
            )}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-start gap-2 min-w-0">
                <span className="w-2 h-2 rounded-full bg-status-warning mt-1.5 flex-shrink-0" />
                <Typography id="home-smart_tracking-alerts-session_shift" />
              </div>
              <button
                type="button"
                disabled={busyKey !== null}
                onClick={async () => {
                  setBusyKey('dismiss');
                  try {
                    await dismissAlert('shift');
                  } finally {
                    setBusyKey(null);
                  }
                }}
                aria-label={l10n.getString(
                  'home-smart_tracking-alerts-dismiss'
                )}
                className="w-5 h-5 rounded-full hover:bg-background-60 flex items-center justify-center cursor-pointer flex-shrink-0"
              >
                <CloseIcon size={14} className="stroke-background-20" />
              </button>
            </div>
            <div className="flex justify-end">
              <Button
                variant="primary"
                className="py-1 px-2.5"
                disabled={busyKey !== null || !mountingIdle}
                onClick={async () => {
                  setBusyKey('mount');
                  try {
                    await startAutoMount();
                  } finally {
                    setBusyKey(null);
                  }
                }}
                id="home-smart_tracking-alerts-run_auto_mount"
              />
            </div>
          </div>
        )}

        {showSwap && liveSwap && (
          <div
            className={classNames(
              cardPointerClass,
              'bg-background-80 bg-opacity-90 border border-status-warning border-opacity-60 rounded-lg p-2.5 shadow-md flex flex-col gap-2'
            )}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-start gap-2 min-w-0">
                <span className="text-status-warning mt-0.5 flex-shrink-0">
                  <WarningIcon width={15} />
                </span>
                <Typography
                  id="home-smart_tracking-alerts-live_swap"
                  vars={{ pair: liveSwap.primaryLabel ?? 'trackers' }}
                />
              </div>
              <button
                type="button"
                disabled={busyKey !== null}
                onClick={async () => {
                  setBusyKey('dismiss');
                  try {
                    await dismissAlert('swap');
                  } finally {
                    setBusyKey(null);
                  }
                }}
                aria-label={l10n.getString(
                  'home-smart_tracking-alerts-dismiss'
                )}
                className="w-5 h-5 rounded-full hover:bg-background-60 flex items-center justify-center cursor-pointer flex-shrink-0"
              >
                <CloseIcon size={14} className="stroke-background-20" />
              </button>
            </div>
            <div className="flex justify-end">
              <Button
                variant="primary"
                className="py-1 px-2.5"
                disabled={busyKey !== null}
                onClick={async () => {
                  setBusyKey('swap');
                  try {
                    await fixLiveSwap();
                  } finally {
                    setBusyKey(null);
                  }
                }}
                id="home-smart_tracking-alerts-fix_swap"
              />
            </div>
          </div>
        )}

        {showFiltering && (
          <div
            className={classNames(
              cardPointerClass,
              'bg-background-80 bg-opacity-90 border border-background-40 rounded-lg px-2.5 py-1.5 shadow-md flex items-center justify-between gap-2'
            )}
          >
            <Typography
              color="secondary"
              id="home-smart_tracking-alerts-filtering_warning"
            />
            <button
              type="button"
              onClick={() => {
                filteringAlertDismissed = true;
                setFilteringDismissed(true);
              }}
              aria-label={l10n.getString('home-smart_tracking-alerts-dismiss')}
              className="w-5 h-5 rounded-full hover:bg-background-60 flex items-center justify-center cursor-pointer flex-shrink-0"
            >
              <CloseIcon size={14} className="stroke-background-20" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function PreviewSection({ open }: { open: boolean }) {
  const { config, setConfig } = useConfig();
  const [disabledRender, setDisabledRender] = useState(config?.skeletonPreview);
  useSmartTrackingSubscription();
  const smartAvailable = useAtomValue(smartTrackingAvailableAtom);
  const [showLearnedTrackers, setShowLearnedTrackers] = useAtom(
    showLearnedTrackersAtom
  );

  const toggleRender = () => {
    setConfig({ skeletonPreview: disabledRender });
  };

  useLayoutEffect(() => {
    // need useLayoutEffect to make sure that the state is corect before the first render of the skeleton
    setDisabledRender(!config?.skeletonPreview);
  }, [config]);

  return (
    <div
      className={classNames(
        'transition-opacity duration-500 delay-500 h-full relative',
        {
          'opacity-0': !open,
          'opacity-100': open,
        }
      )}
    >
      <SkeletonVisualizerWidget
        disabled={disabledRender}
        paused={!open}
        toggleDisabled={() => toggleRender()}
        onInit={(context) => {
          context.addView({
            left: 0,
            bottom: 0,
            width: 1,
            height: 1,
            position: new Vector3(3, 2.5, -3),
            onHeightChange(v, newHeight) {
              v.controls.target.set(0, newHeight / 2.2, 0.1);
              const scale = Math.max(1, newHeight) / 1.3;
              v.camera.zoom = 1 / scale;
            },
          });
        }}
      />
      <Tooltip
        preferedDirection="bottom"
        content={<Typography id="preview-disable_render" />}
      >
        <div
          className="flex justify-center items-center w-10 h-10 cursor-pointer rounded-full fill-background-10 absolute right-2 top-2 bg-background-60 hover:bg-background-50"
          onClick={() => toggleRender()}
        >
          <EyeIcon width={18} closed={!disabledRender} />
        </div>
      </Tooltip>
      {smartAvailable && !disabledRender && (
        <label
          className={classNames(
            'absolute left-2 top-14 bg-background-60 bg-opacity-85 hover:bg-background-50 rounded-lg px-2.5 py-1.5 flex items-center gap-2 cursor-pointer select-none transition-opacity',
            {
              'opacity-0 pointer-events-none': !open,
              'opacity-100': open,
            }
          )}
        >
          <input
            type="checkbox"
            checked={showLearnedTrackers}
            onChange={(e) => setShowLearnedTrackers(e.currentTarget.checked)}
            className={classNames(CHECKBOX_CLASSES, 'w-4 h-4')}
          />
          <Typography
            variant="standard"
            id="preview-show_learned_trackers"
            whitespace="whitespace-nowrap"
          />
        </label>
      )}
      <PreviewAlerts open={open} />
      <PreviewControls open={open} />
    </div>
  );
}

export function Sidebar() {
  const { completion } = useTrackingChecklist();
  const [closed, setClosed] = useState(true);
  const [closing, setClosing] = useState(false);

  const closedHight = '90px';
  const checklistSize = closed ? closedHight : 'calc(100% - 16px)';
  const previewSize = closed ? `calc(100% - ${closedHight} - 24px)` : '0%';

  const toggleClosed = () => setClosed((closed) => !closed);

  useLayoutEffect(() => {
    setClosing(true);
    const ref = setTimeout(() => setClosing(false), 1000);
    return () => {
      clearTimeout(ref);
      setClosing(false);
    };
  }, [closed]);

  useEffect(() => {
    if (completion === 'complete') {
      setClosed(true);
    } else if (completion === 'incomplete') {
      setClosed(false);
    }
  }, [completion]);

  return (
    <>
      <div
        className="transition-[height] duration-500 rounded-lg my-2 bg-background-70 overflow-clip"
        style={{ height: checklistSize }}
      >
        <TrackingChecklist
          closed={closed}
          closing={closing}
          toggleClosed={toggleClosed}
        />
      </div>
      <div
        className="transition-[height] duration-500 rounded-lg my-2 bg-background-70 overflow-clip"
        style={{ height: previewSize }}
      >
        <PreviewSection open={closed} />
      </div>
    </>
  );
}

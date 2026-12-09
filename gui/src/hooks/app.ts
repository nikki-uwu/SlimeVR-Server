import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  DataFeedConfigT,
  DataFeedMessage,
  DataFeedUpdateT,
  ResetResponseT,
  RpcMessage,
  StartDataFeedT,
} from 'solarxr-protocol';
import { handleResetSounds } from '@/sounds/sounds';
import { useConfig } from './config';
import { useBonesDataFeedConfig, useDataFeedConfig } from './datafeed-config';
import { useWebsocketAPI } from './websocket-api';
import { useSetAtom } from 'jotai';
import { datafeedAtom, pushBonesFrame } from '@/store/app-store';
import { getSentryOrCompute, updateSentryContext } from '@/utils/sentry';
import { fetchCurrentFirmwareRelease, FirmwareRelease } from './firmware-update';
import { DEFAULT_LOCALE, LangContext } from '@/i18n/config';
import { isWindowHidden, subscribeWindowVisibility } from '@/utils/window-visibility';

const isSteam = window.electronAPI ? await window.electronAPI.isSteam() : false;

// SHARK: Decoupled UI commit cap (network ingest stays full-speed; React table/UI
// commits at most ~30 Hz when active, 4 Hz in visible-unfocused VR overlay/2nd-monitor
// mode with a light 15 Hz bones stream, and 0 Hz when minimized/hidden).
const UI_DATAFEED_MIN_INTERVAL_MS = 1000 / 32;
const BG_DATAFEED_HZ = 4;
const BG_BONES_HZ = 15;
const SENTRY_CONTEXT_MIN_INTERVAL_MS = 10_000;
const FIRMWARE_CACHE_POLL_MS = 60_000;

type WindowActivityMode = 'active' | 'background' | 'hidden';

export interface AppContext {
  currentFirmwareRelease: FirmwareRelease | null;
}

function getInitialActivityMode(): WindowActivityMode {
  if (typeof document === 'undefined') return 'active';
  if (isWindowHidden()) return 'hidden';
  return document.hasFocus() ? 'active' : 'background';
}

export function useProvideAppContext(): AppContext {
  const { useRPCPacket, sendDataFeedPacket, useDataFeedPacket, isConnected } =
    useWebsocketAPI();
  const { changeLocales } = useContext(LangContext);
  const { config } = useConfig();
  const { dataFeedConfig } = useDataFeedConfig();
  const bonesDataFeedConfig = useBonesDataFeedConfig();
  const setDatafeed = useSetAtom(datafeedAtom);

  const [currentFirmwareRelease, setCurrentFirmwareRelease] =
    useState<FirmwareRelease | null>(null);
  const [activityMode, setActivityMode] =
    useState<WindowActivityMode>(getInitialActivityMode);

  // Decoupled ingestion buffer: network packets write here in O(1); a paint-aligned
  // scheduler commits to React at <= 30 Hz so network cadence never stalls the UI.
  const pendingDatafeedRef = useRef<DataFeedUpdateT | null>(null);
  const lastUiCommitMsRef = useRef<number>(0);
  const rafFlushIdRef = useRef<number | null>(null);
  const lastSentryUpdateMsRef = useRef<number>(-SENTRY_CONTEXT_MIN_INTERVAL_MS);
  const activityModeRef = useRef<WindowActivityMode>(activityMode);
  activityModeRef.current = activityMode;

  useEffect(() => {
    let hovered = false;
    let focused = typeof document !== 'undefined' ? document.hasFocus() : true;

    const recompute = () => {
      if (isWindowHidden()) {
        hovered = false;
        pendingDatafeedRef.current = null;
        if (rafFlushIdRef.current !== null) {
          cancelAnimationFrame(rafFlushIdRef.current);
          rafFlushIdRef.current = null;
        }
        setActivityMode('hidden');
      } else if (focused || hovered) {
        setActivityMode('active');
      } else {
        setActivityMode('background');
      }
    };

    const unsubVisibility = subscribeWindowVisibility(() => recompute());
    const onFocus = () => {
      focused = true;
      recompute();
    };
    const onBlur = () => {
      focused = false;
      recompute();
    };
    const onPointerEnter = () => {
      if (!hovered) {
        hovered = true;
        recompute();
      }
    };
    const onPointerLeave = () => {
      if (hovered) {
        hovered = false;
        recompute();
      }
    };

    window.addEventListener('focus', onFocus);
    window.addEventListener('blur', onBlur);
    document.documentElement.addEventListener('pointerenter', onPointerEnter);
    document.documentElement.addEventListener('pointerleave', onPointerLeave);
    recompute();
    return () => {
      unsubVisibility();
      window.removeEventListener('focus', onFocus);
      window.removeEventListener('blur', onBlur);
      document.documentElement.removeEventListener('pointerenter', onPointerEnter);
      document.documentElement.removeEventListener('pointerleave', onPointerLeave);
    };
  }, []);

  useEffect(() => {
    if (!isConnected) return;
    const startDataFeed = new StartDataFeedT();
    if (activityMode === 'hidden') {
      // Minimized/hidden: stop streaming data feeds to renderer until restored.
      startDataFeed.dataFeeds = [];
    } else if (activityMode === 'background') {
      // Unminimized in background (e.g., VR overlay / 2nd monitor behind VRChat):
      // keep status & 3D skeleton alive at a light low-rate cap so overlays never freeze.
      const bgFeed = new DataFeedConfigT();
      bgFeed.dataMask = dataFeedConfig.dataMask;
      bgFeed.boneMask = false;
      bgFeed.minimumTimeSinceLast = 1000 / BG_DATAFEED_HZ;
      bgFeed.syntheticTrackersMask = dataFeedConfig.syntheticTrackersMask;
      bgFeed.stayAlignedPoseMask = true;
      bgFeed.serverGuardsMask = true;

      const bgBonesFeed = new DataFeedConfigT();
      bgBonesFeed.boneMask = true;
      bgBonesFeed.minimumTimeSinceLast = 1000 / BG_BONES_HZ;

      startDataFeed.dataFeeds = [bgFeed, bgBonesFeed];
    } else {
      startDataFeed.dataFeeds = [dataFeedConfig, bonesDataFeedConfig];
    }
    sendDataFeedPacket(DataFeedMessage.StartDataFeed, startDataFeed);
  }, [isConnected, activityMode, config?.debug, config?.devSettings?.fastDataFeed]);

  useEffect(() => {
    return () => {
      if (rafFlushIdRef.current !== null) {
        cancelAnimationFrame(rafFlushIdRef.current);
        rafFlushIdRef.current = null;
      }
    };
  }, []);

  useDataFeedPacket(DataFeedMessage.DataFeedUpdate, (packet: DataFeedUpdateT) => {
    if (packet.index === 0) {
      if (activityModeRef.current === 'hidden') return;
      pendingDatafeedRef.current = packet;

      const now = performance.now();
      if (
        config?.errorTracking &&
        now - lastSentryUpdateMsRef.current >= SENTRY_CONTEXT_MIN_INTERVAL_MS
      ) {
        lastSentryUpdateMsRef.current = now;
        updateSentryContext(packet.devices);
      }

      if (activityModeRef.current === 'background') {
        // Background feed is already <= 4 Hz; commit directly without rAF.
        lastUiCommitMsRef.current = now;
        pendingDatafeedRef.current = null;
        setDatafeed(packet);
        return;
      }

      if (rafFlushIdRef.current === null) {
        const flush = (ts: number) => {
          rafFlushIdRef.current = null;
          const pending = pendingDatafeedRef.current;
          if (!pending || activityModeRef.current === 'hidden') return;
          if (ts - lastUiCommitMsRef.current < UI_DATAFEED_MIN_INTERVAL_MS) {
            rafFlushIdRef.current = requestAnimationFrame(flush);
            return;
          }
          pendingDatafeedRef.current = null;
          lastUiCommitMsRef.current = ts;
          setDatafeed(pending);
        };
        rafFlushIdRef.current = requestAnimationFrame(flush);
      }
    } else if (packet.index === 1) {
      if (activityModeRef.current === 'hidden') return;
      pushBonesFrame(packet.bones);
    }
  });

  useRPCPacket(RpcMessage.ResetResponse, (resetResponse: ResetResponseT) => {
    if (!config?.feedbackSound) return;
    handleResetSounds(config?.feedbackSoundVolume ?? 1, resetResponse);
  });

  useEffect(() => {
    if (!config) return;
    let cancelled = false;
    const refresh = () => {
      fetchCurrentFirmwareRelease(config.uuid).then((next) => {
        if (cancelled) return;
        setCurrentFirmwareRelease((prev) => {
          if (prev === next) return prev;
          if (
            prev &&
            next &&
            prev.version === next.version &&
            prev.userCanUpdate === next.userCanUpdate
          ) {
            return prev;
          }
          return next;
        });
      });
    };
    refresh();
    const interval = setInterval(refresh, FIRMWARE_CACHE_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [config?.uuid]);

  useLayoutEffect(() => {
    changeLocales([config?.lang || DEFAULT_LOCALE]);
  }, []);

  useLayoutEffect(() => {
    if (!config) return;
    if (config.errorTracking !== undefined) {
      // Alows for sentry to refresh if user change the setting once the gui
      // is initialized
      getSentryOrCompute(config.errorTracking ?? false, config.uuid, isSteam);
    }
  }, [config]);

  return useMemo(
    () => ({
      currentFirmwareRelease,
    }),
    [currentFirmwareRelease]
  );
}

export const AppContextC = createContext<AppContext>(undefined as any);

export function useAppContext() {
  const context = useContext<AppContext>(AppContextC);
  if (!context) {
    throw new Error('useAppContext must be within a AppContext Provider');
  }
  return context;
}

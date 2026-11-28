import { atom, useAtom, useAtomValue, useSetAtom } from 'jotai';
import { useCallback, useEffect } from 'react';

export const IK_SIDEBAND_BASE_URL = 'http://127.0.0.1:21111';

export interface IkConfigView {
  autoHeadingEnabled: boolean;
  strapAdaptationEnabled: boolean;
  rigidSpineIkEnabled: boolean;
  spineIkMode?: string;
  warmStartStraps: boolean;
  proportionsPromptDismissed: boolean;
  lowImpactScheduling: boolean;
  poseDisagreementGuardEnabled?: boolean;
  onlineMountingEnabled?: boolean;
  seatedDriftEnabled?: boolean;
}

export interface OnlineMountingView {
  enabled: boolean;
  active: boolean;
  acceptedSec: number;
  maxOffsetDeg: number;
  offsetsDeg: number[];
}

export interface HighDisturbanceTrackerFilterView {
  enabled: boolean;
  active: boolean;
  minW: number;
  dampedCount: number;
  dampedNode?: string | null;
}

export interface AutoHeadingSnapshot {
  enabled: boolean;
  active: boolean;
  state:
    | 'OFF'
    | 'PAUSED_CALIB'
    | 'UNAVAILABLE'
    | 'WARMING'
    | 'MONITORING'
    | 'CORRECTING'
    | 'PAUSED_POSTURE'
    | string;
  uprightFrac: number;
  svfBandOk: boolean;
  bufferFillSec: number;
  lastInferMs: number;
  maxAppliedDeg: number;
  appliedYawDeg: number[];
  targetSafeDeg: number[];
  oriObsDeg: number[];
  svfObsDeg: number[];
  standingHmdY: number;
}

export interface StrapEdgeSnapshot {
  name: string;
  green: boolean;
  minEig: number;
  stabCm: number;
  up: number[];
  uc: number[];
}

export interface TrackerPositionSnapshot {
  enabled: boolean;
  warmStarted: boolean;
  waitingForReset?: boolean;
  allGreen: boolean;
  nGreen: number;
  tAccumS: number;
  warmupRemainingS: number;
  edges: StrapEdgeSnapshot[];
}

export interface RigidSpineView {
  enabled: boolean;
  active: boolean;
  mode?: string;
  pausedForAutoBone: boolean;
  lastStepMs: number;
  fsHz: number;
  latestDeltasDeg: number[];
}

export interface OffsetDiff {
  key: string;
  oldCm: number;
  proposedCm: number;
  deltaCm: number;
}

export interface CalibrationProposal {
  ok: boolean;
  message: string;
  hmdHeightCm: number;
  eyeHeightCm?: number;
  estimatedFullHeightCm?: number;
  footSlideOldCm: number;
  footSlideNewCm: number;
  headTurnFrames: number;
  squatBendFrames: number;
  mountingAvailable?: boolean;
  mountingAppliedCount?: number;
  mountingTotalCount?: number;
  mountingSkippedParts?: string[];
  mountingMermaidRefined?: boolean;
  mountingSummary?: string;
  armsSolved?: boolean;
  armFrames?: number;
  armSphereRmsCm?: number;
  armSummary?: string;
  floorMismatchDetected?: boolean;
  estimatedFloorOffsetCm?: number;
  diffs: OffsetDiff[];
  proposedMeters: Record<string, number>;
}

export interface ProportionsView {
  status: 'RAW_DEFAULT' | 'HEIGHT_SCALED_ONLY' | 'CALIBRATED' | string;
  shouldPrompt: boolean;
  captureState: 'IDLE' | 'CAPTURING' | 'SOLVED' | 'ERROR' | string;
  maxDiffRawCm: number;
  maxDiffScaledCm: number;
  currentHeightCm: number;
  eyeHeightCm?: number;
  estimatedFullHeightCm?: number;
  elapsedSec: number;
  frameCount: number;
  headTurnFrames: number;
  squatBendFrames: number;
  readyToSolve: boolean;
  proposal: CalibrationProposal | null;
  errorMessage: string | null;
}

export interface RecorderView {
  recording: boolean;
  elapsedSec: number;
  framesWritten: number;
  lastFileName: string | null;
}

export type MountingState = 'IDLE' | 'SETTLING' | 'STANDING' | 'CAPTURING';

export interface TrackerMountStatus {
  bodyPart: string;
  peakTiltDeg: number;
  planarity: number;
  confident: boolean;
}

export interface MountingResult {
  appliedCount: number;
  totalCount: number;
  skippedParts: string[];
  mermaidRefined: boolean;
  summary: string;
}

export interface MountingStatus {
  state: MountingState | string;
  elapsedSec: number;
  standLocked: boolean;
  squatPeakDeg: number;
  walkFwdSamples: number;
  confidentCount: number;
  totalConnected: number;
  perTracker: TrackerMountStatus[];
  lastResult: MountingResult | null;
}

export interface TrackerVisualView {
  bodyPart: string;
  boneType: string;
  connected: boolean;
  learned: boolean;
  localOffsetMeters: [number, number, number];
  worldPos: [number, number, number];
  worldRot: [number, number, number, number];
  pcbLocalRot?: [number, number, number, number];
  appliedYawDeg: number;
}

export interface SeatedDriftView {
  enabled: boolean;
  seatedPostureActive: boolean;
  activeSeatedCount: number;
  estDriftDpm: number[];
  appliedSeatedDeg: number[];
  learnedAxisCount: number[];
  bPcbNormDpm: number[];
  bWalkDpm: number[];
}

export interface SessionShiftView {
  shiftDetected: boolean;
  dismissed: boolean;
  evaluated: boolean;
  maxShiftDeg: number;
  dominantCue: string;
  activeElapsedS: number;
  thresholdDeg: number;
}

export interface SwapCandidateView {
  roleA: number;
  roleB: number;
  label: string;
  gapScore: number;
  reason: string;
}

export interface LiveSwapView {
  active: boolean;
  dismissed: boolean;
  message: string | null;
  primaryLabel: string | null;
  roleA: number;
  roleB: number;
  snrLr: number;
  wSignedCm: number;
  treeGapScore: number;
  candidates: SwapCandidateView[];
}

export interface UnassignedMappingView {
  trackerName: string;
  predictedRole: string;
  bodyPart: string;
  confident?: boolean;
  assigned?: boolean;
}

export interface FirstTimeSetupSummary {
  ok: boolean;
  message: string;
  eyeHeightCm: number;
  estimatedFullHeightCm: number;
  footSlideOldCm: number;
  footSlideNewCm: number;
  mountingAppliedCount: number;
  mountingTotalCount: number;
  mountingSummary: string;
  strapWarmStartReadyCount: number;
  strapWarmStartTotalCount: number;
  armsSolved: boolean;
  armSummary: string;
  floorMismatchDetected: boolean;
  estimatedFloorOffsetCm: number;
  unassignedDetectedCount: number;
  unassignedMappings: UnassignedMappingView[];
  swapDetected: boolean;
  snrLr: number;
  lrConfident: boolean;
  defaultApplySwaps: boolean;
  swapCandidates: SwapCandidateView[];
  diffs: OffsetDiff[];
}

export interface FirstTimeSetupView {
  state: 'IDLE' | 'CAPTURING' | 'SOLVED' | 'ERROR' | string;
  connectedImuCount: number;
  assignedImuCount: number;
  unassignedImuCount: number;
  elapsedSec: number;
  frameCount: number;
  headTurnFrames: number;
  squatBendFrames: number;
  standLocked: boolean;
  readyToSolve: boolean;
  errorMessage: string | null;
  summary: FirstTimeSetupSummary | null;
}

export interface IkStatusSnapshot {
  schemaVersion: number;
  serverVersion: string;
  timestampMs: number;
  config: IkConfigView;
  autoHeading: AutoHeadingSnapshot;
  strapSelfId: TrackerPositionSnapshot;
  rigidSpineIk: RigidSpineView;
  poseDisagreementGuard?: HighDisturbanceTrackerFilterView;
  proportions: ProportionsView;
  recorder: RecorderView;
  mounting?: MountingStatus;
  onlineMounting?: OnlineMountingView;
  seatedDrift?: SeatedDriftView;
  sessionShift?: SessionShiftView;
  liveSwap?: LiveSwapView;
  firstTimeSetup?: FirstTimeSetupView;
  filteringWarning?: boolean;
  trackerVisuals: TrackerVisualView[];
}

export type IkConfigPatch = Partial<IkConfigView>;
export type ProportionsAction = 'start' | 'stop' | 'cancel' | 'apply' | 'dismiss';
export type RecorderAction = 'start' | 'stop';
export type MountingAction = 'start' | 'stop' | 'cancel';
export type FirstTimeSetupAction = 'start' | 'stop' | 'cancel' | 'apply';
export type AlertDismissTarget = 'shift' | 'swap' | 'all';

export const smartTrackingStatusAtom = atom<IkStatusSnapshot | null>(null);
export const smartTrackingAvailableAtom = atom<boolean>(false);

const SHOW_TRACKERS_STORAGE_KEY = 'slimevr.showLearnedTrackers';

function readInitialShowTrackers(): boolean {
  try {
    const raw = localStorage.getItem(SHOW_TRACKERS_STORAGE_KEY);
    if (raw === 'false') return false;
  } catch {
    // Ignore storage failures
  }
  return true;
}

const showLearnedTrackersBaseAtom = atom<boolean>(readInitialShowTrackers());

export const showLearnedTrackersAtom = atom(
  (get) => get(showLearnedTrackersBaseAtom),
  (_get, set, next: boolean) => {
    set(showLearnedTrackersBaseAtom, next);
    try {
      localStorage.setItem(SHOW_TRACKERS_STORAGE_KEY, String(next));
    } catch {
      // Ignore storage failures
    }
  }
);

// Ref-counted singleton SSE listener so multiple components share one EventSource
type Listener = (snap: IkStatusSnapshot | null, available: boolean) => void;

const listeners = new Set<Listener>();
let currentSnap: IkStatusSnapshot | null = null;
let currentAvailable = false;
let eventSource: EventSource | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let probeAbort: AbortController | null = null;
let failureCount = 0;

function notifyAll() {
  listeners.forEach((fn) => fn(currentSnap, currentAvailable));
}

function stopStream() {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (probeAbort !== null) {
    probeAbort.abort();
    probeAbort = null;
  }
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
}

function scheduleReconnect() {
  if (listeners.size === 0 || reconnectTimer !== null) return;
  const delayMs = failureCount < 2 ? 1500 : 5000;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    startStream();
  }, delayMs);
}

function startStream() {
  if (listeners.size === 0 || eventSource !== null || probeAbort !== null) return;

  // Probe /api/ik/status first with a short fetch so stock slimevr.jar stays silent and clean
  const controller = new AbortController();
  probeAbort = controller;
  const timeout = setTimeout(() => controller.abort(), 1200);

  fetch(`${IK_SIDEBAND_BASE_URL}/api/ik/status`, {
    method: 'GET',
    signal: controller.signal,
    cache: 'no-store',
  })
    .then(async (res) => {
      clearTimeout(timeout);
      if (probeAbort === controller) probeAbort = null;
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const snap = (await res.json()) as IkStatusSnapshot;
      failureCount = 0;
      currentSnap = snap;
      currentAvailable = true;
      notifyAll();

      if (listeners.size === 0 || eventSource !== null) return;
      const es = new EventSource(`${IK_SIDEBAND_BASE_URL}/api/ik/events`);
      eventSource = es;

      es.onmessage = (ev) => {
        try {
          const next = JSON.parse(ev.data) as IkStatusSnapshot;
          failureCount = 0;
          currentSnap = next;
          currentAvailable = true;
          notifyAll();
        } catch {
          // Ignore malformed partial frame
        }
      };

      es.onerror = () => {
        if (eventSource === es) {
          es.close();
          eventSource = null;
        }
        failureCount++;
        if (failureCount >= 2 && currentAvailable) {
          currentAvailable = false;
          notifyAll();
        }
        scheduleReconnect();
      };
    })
    .catch(() => {
      clearTimeout(timeout);
      if (probeAbort === controller) probeAbort = null;
      if (listeners.size === 0) return;
      failureCount++;
      if (currentAvailable) {
        currentAvailable = false;
        notifyAll();
      }
      scheduleReconnect();
    });
}

async function postSideband(
  path: string,
  body: Record<string, unknown>
): Promise<IkStatusSnapshot | null> {
  try {
    const res = await fetch(`${IK_SIDEBAND_BASE_URL}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      cache: 'no-store',
    });
    if (!res.ok) return null;
    const snap = (await res.json()) as IkStatusSnapshot;
    currentSnap = snap;
    currentAvailable = true;
    notifyAll();
    return snap;
  } catch {
    return null;
  }
}

export function useSmartTrackingSubscription() {
  const setStatus = useSetAtom(smartTrackingStatusAtom);
  const setAvailable = useSetAtom(smartTrackingAvailableAtom);

  useEffect(() => {
    const listener: Listener = (snap, avail) => {
      setStatus(snap);
      setAvailable(avail);
    };
    listeners.add(listener);
    // Sync immediately with any cached snapshot
    if (currentSnap || currentAvailable) {
      listener(currentSnap, currentAvailable);
    }
    startStream();
    return () => {
      listeners.delete(listener);
      if (listeners.size === 0) {
        stopStream();
      }
    };
  }, [setStatus, setAvailable]);
}

export function useSmartTracking() {
  useSmartTrackingSubscription();
  const status = useAtomValue(smartTrackingStatusAtom);
  const available = useAtomValue(smartTrackingAvailableAtom);
  const [showLearnedTrackers, setShowLearnedTrackers] = useAtom(
    showLearnedTrackersAtom
  );

  const updateConfig = useCallback(async (patch: IkConfigPatch) => {
    return postSideband('/api/ik/config', patch as Record<string, unknown>);
  }, []);

  const resetStraps = useCallback(async () => {
    return postSideband('/api/ik/strap/reset', {});
  }, []);

  const proportionsAction = useCallback(
    async (action: ProportionsAction, applyMounting?: boolean) => {
      const payload: Record<string, unknown> = { action };
      if (applyMounting !== undefined) {
        payload.applyMounting = applyMounting;
      }
      return postSideband('/api/ik/proportions/calibrate', payload);
    },
    []
  );

  const recorderAction = useCallback(async (action: RecorderAction) => {
    return postSideband('/api/ik/recorder', { action });
  }, []);

  const mountingAction = useCallback(async (action: MountingAction) => {
    return postSideband('/api/ik/mounting', { action });
  }, []);

  const startAutoMount = useCallback(() => mountingAction('start'), [mountingAction]);
  const stopAutoMount = useCallback(() => mountingAction('stop'), [mountingAction]);
  const cancelAutoMount = useCallback(() => mountingAction('cancel'), [mountingAction]);

  const setupAction = useCallback(
    async (
      action: FirstTimeSetupAction,
      opts?: { applyMounting?: boolean; applySwaps?: boolean }
    ) => {
      const payload: Record<string, unknown> = { action };
      if (opts?.applyMounting !== undefined) {
        payload.applyMounting = opts.applyMounting;
      }
      if (opts?.applySwaps !== undefined) {
        payload.applySwaps = opts.applySwaps;
      }
      return postSideband('/api/ik/setup', payload);
    },
    []
  );

  const dismissAlert = useCallback(async (target: AlertDismissTarget) => {
    return postSideband('/api/ik/alerts/dismiss', { target });
  }, []);

  const fixLiveSwap = useCallback(async () => {
    return postSideband('/api/ik/alerts/fix-swap', {});
  }, []);

  return {
    available,
    status,
    showLearnedTrackers,
    setShowLearnedTrackers,
    updateConfig,
    resetStraps,
    proportionsAction,
    recorderAction,
    startAutoMount,
    stopAutoMount,
    cancelAutoMount,
    setupAction,
    dismissAlert,
    fixLiveSwap,
  };
}

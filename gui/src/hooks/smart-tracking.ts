import { atom, useAtom, useAtomValue, useSetAtom } from 'jotai';
import { useCallback, useEffect } from 'react';

export const IK_SIDEBAND_BASE_URL = 'http://127.0.0.1:21111';

export interface IkConfigView {
  sharkEnabled?: boolean;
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
  backgroundReferenceEstimatorEnabled?: boolean;
}

export interface SavedRecordingMeta {
  savedRecordingPath?: string | null;
  savedRecordingName?: string | null;
  savedRecordingBytes?: number;
  autoStoppedAtLimit?: boolean;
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
  swapDetected?: boolean;
  swapCount?: number;
  swapSnrLr?: number;
  swapLrConfident?: boolean;
  defaultApplySwaps?: boolean;
  swapCandidates?: SwapCandidateView[];
  diffs: OffsetDiff[];
  proposedMeters: Record<string, number>;
}

export interface ProportionsView extends SavedRecordingMeta {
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
  swapDetected?: boolean;
  swapCount?: number;
  swapSnrLr?: number;
  swapLrConfident?: boolean;
  defaultApplySwaps?: boolean;
  swapCandidates?: SwapCandidateView[];
}

export interface MountingStatus extends SavedRecordingMeta {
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

export interface FirstTimeSetupView extends SavedRecordingMeta {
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
export type MountingAction = 'start' | 'stop' | 'cancel' | 'apply';
export type FirstTimeSetupAction = 'start' | 'stop' | 'cancel' | 'apply';
export type AlertDismissTarget = 'shift' | 'swap' | 'all';

export const smartTrackingStatusAtom = atom<IkStatusSnapshot | null>(null);
export const smartTrackingAvailableAtom = atom<boolean>(false);
export const smartTrackingErrorAtom = atom<string | null>(null);

export function fmtNum(value: unknown, digits: number, fallback = '--'): string {
  if (value === null || value === undefined) return fallback;
  if (typeof value === 'string' && value.trim() === '') return fallback;
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return num.toFixed(digits);
}

export function fmtSignedNum(value: unknown, digits: number, fallback = '--'): string {
  if (value === null || value === undefined) return fallback;
  if (typeof value === 'string' && value.trim() === '') return fallback;
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return `${num >= 0 ? '+' : ''}${num.toFixed(digits)}`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) {
    return '0 B';
  }
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return mb < 1024 ? `${mb.toFixed(2)} MB` : `${(mb / 1024).toFixed(2)} GB`;
}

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
type Listener = (
  snap: IkStatusSnapshot | null,
  available: boolean,
  lastError: string | null
) => void;

const listeners = new Set<Listener>();
let currentSnap: IkStatusSnapshot | null = null;
let currentAvailable = false;
let currentError: string | null = null;
let eventSource: EventSource | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let probeAbort: AbortController | null = null;
let failureCount = 0;

export function getLastSidebandError(): string | null {
  return currentError;
}

function notifyAll() {
  listeners.forEach((fn) => fn(currentSnap, currentAvailable, currentError));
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
  if (
    listeners.size === 0 ||
    eventSource !== null ||
    probeAbort !== null ||
    (typeof document !== 'undefined' && document.hidden)
  ) {
    return;
  }

  // Probe /api/ik/status first with a short fetch so stock slimevr.jar stays silent and clean
  const myController = new AbortController();
  let timedOut = false;
  probeAbort = myController;
  const timeout = setTimeout(() => {
    timedOut = true;
    myController.abort();
  }, 1200);

  fetch(`${IK_SIDEBAND_BASE_URL}/api/ik/status`, {
    method: 'GET',
    signal: myController.signal,
    cache: 'no-store',
  })
    .then(async (res) => {
      clearTimeout(timeout);
      if (probeAbort !== myController || myController.signal.aborted) {
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const snap = (await res.json()) as IkStatusSnapshot;
      if (probeAbort !== myController || myController.signal.aborted) {
        return;
      }
      probeAbort = null;
      if (listeners.size === 0 || eventSource !== null) return;

      failureCount = 0;
      currentSnap = snap;
      currentAvailable = true;
      notifyAll();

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
      const isCurrentProbe = probeAbort === myController;
      if (isCurrentProbe) {
        probeAbort = null;
      }
      if (listeners.size === 0) return;
      if (!isCurrentProbe || (myController.signal.aborted && !timedOut)) {
        return;
      }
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
  const controller = new AbortController();
  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 60000);
  currentError = null;
  try {
    const res = await fetch(`${IK_SIDEBAND_BASE_URL}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      cache: 'no-store',
      signal: controller.signal,
    });
    if (!res.ok) {
      let errMsg = `Sideband error (HTTP ${res.status})`;
      try {
        const errJson = (await res.json()) as {
          error?: unknown;
          message?: unknown;
        };
        if (typeof errJson?.error === 'string' && errJson.error.trim()) {
          errMsg = errJson.error.trim();
        } else if (typeof errJson?.message === 'string' && errJson.message.trim()) {
          errMsg = errJson.message.trim();
        }
      } catch {
        // Ignore non-JSON error body
      }
      currentError = errMsg;
      notifyAll();
      return null;
    }
    const snap = (await res.json()) as IkStatusSnapshot;
    currentError = null;
    currentSnap = snap;
    currentAvailable = true;
    notifyAll();
    return snap;
  } catch {
    currentError = timedOut
      ? 'Smart Tracking sideband timed out after 60s.'
      : 'Unable to reach Smart Tracking sideband.';
    notifyAll();
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

export async function fetchSupportSummary(): Promise<string> {
  const controller = new AbortController();
  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 15000);
  try {
    const res = await fetch(`${IK_SIDEBAND_BASE_URL}/api/ik/support-summary`, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Support summary failed (HTTP ${res.status})`);
    }
    const data = (await res.json()) as { summary?: unknown };
    if (typeof data?.summary !== 'string' || !data.summary.trim()) {
      throw new Error('Server returned an empty or invalid support summary.');
    }
    return data.summary;
  } catch (err) {
    if (timedOut) {
      throw new Error('Support summary request timed out after 15s.');
    }
    throw err instanceof Error
      ? err
      : new Error('Unable to reach Smart Tracking sideband.');
  } finally {
    clearTimeout(timeout);
  }
}

let visibilityListenerBound = false;
function handleVisibilityChange() {
  if (typeof document === 'undefined') return;
  if (document.hidden) {
    stopStream();
  } else if (listeners.size > 0) {
    startStream();
  }
}

export function useSmartTrackingSubscription() {
  const setStatus = useSetAtom(smartTrackingStatusAtom);
  const setAvailable = useSetAtom(smartTrackingAvailableAtom);
  const setError = useSetAtom(smartTrackingErrorAtom);

  useEffect(() => {
    const listener: Listener = (snap, avail, err) => {
      setStatus(snap);
      setAvailable(avail);
      setError(err);
    };
    listeners.add(listener);
    if (!visibilityListenerBound && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibilityChange);
      visibilityListenerBound = true;
    }
    // Sync immediately with any cached snapshot
    if (currentSnap || currentAvailable || currentError) {
      listener(currentSnap, currentAvailable, currentError);
    }
    startStream();
    return () => {
      listeners.delete(listener);
      if (listeners.size === 0) {
        stopStream();
        if (visibilityListenerBound && typeof document !== 'undefined') {
          document.removeEventListener('visibilitychange', handleVisibilityChange);
          visibilityListenerBound = false;
        }
      }
    };
  }, [setStatus, setAvailable, setError]);
}

export function useSmartTracking() {
  useSmartTrackingSubscription();
  const status = useAtomValue(smartTrackingStatusAtom);
  const available = useAtomValue(smartTrackingAvailableAtom);
  const lastError = useAtomValue(smartTrackingErrorAtom);
  const [showLearnedTrackers, setShowLearnedTrackers] = useAtom(
    showLearnedTrackersAtom
  );

  const updateConfig = useCallback(async (patch: IkConfigPatch) => {
    return postSideband('/api/ik/config', patch as Record<string, unknown>);
  }, []);

  const resetStraps = useCallback(async () => {
    return postSideband('/api/ik/strap/reset', {});
  }, []);

  const resetLearnedState = useCallback(async () => {
    return postSideband('/api/ik/reset-learned', {});
  }, []);

  const proportionsAction = useCallback(
    async (
      action: ProportionsAction,
      applyMounting?: boolean,
      applySwaps?: boolean
    ) => {
      const payload: Record<string, unknown> = { action };
      if (applyMounting !== undefined) {
        payload.applyMounting = applyMounting;
      }
      if (applySwaps !== undefined) {
        payload.applySwaps = applySwaps;
      }
      return postSideband('/api/ik/proportions/calibrate', payload);
    },
    []
  );

  const recorderAction = useCallback(async (action: RecorderAction) => {
    return postSideband('/api/ik/recorder', { action });
  }, []);

  const mountingAction = useCallback(
    async (action: MountingAction, applySwaps?: boolean) => {
      const payload: Record<string, unknown> = { action };
      if (applySwaps !== undefined) {
        payload.applySwaps = applySwaps;
      }
      return postSideband('/api/ik/mounting', payload);
    },
    []
  );

  const startAutoMount = useCallback(() => mountingAction('start'), [mountingAction]);
  const stopAutoMount = useCallback(
    (applySwaps?: boolean) => mountingAction('stop', applySwaps),
    [mountingAction]
  );
  const applyAutoMountSwaps = useCallback(
    (applySwaps: boolean) => mountingAction('apply', applySwaps),
    [mountingAction]
  );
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
    lastError,
    showLearnedTrackers,
    setShowLearnedTrackers,
    updateConfig,
    resetStraps,
    resetLearnedState,
    fetchSupportSummary,
    proportionsAction,
    recorderAction,
    startAutoMount,
    stopAutoMount,
    applyAutoMountSwaps,
    cancelAutoMount,
    setupAction,
    dismissAlert,
    fixLiveSwap,
  };
}

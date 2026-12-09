// SHARK: Unified window visibility helper combining document.hidden with
// Electron main-process minimize/hide/restore/show IPC events so Linux Wayland
// and tiling X11 pause cleanly even when document.hidden never fires, while
// keeping visible-unfocused VR overlays active.
type VisibilityListener = (hidden: boolean) => void;

const listeners = new Set<VisibilityListener>();
let nativeHidden = false;
let bound = false;
let unlistenElectron: (() => void) | null = null;
let initReqSeq = 0;

export function isWindowHidden(): boolean {
  return (typeof document !== 'undefined' && document.hidden) || nativeHidden;
}

function notify() {
  const hidden = isWindowHidden();
  listeners.forEach((cb) => cb(hidden));
}

function onDocVisibilityChange() {
  notify();
}

function bindListeners() {
  if (bound) return;
  bound = true;
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onDocVisibilityChange);
  }
  const api = typeof window !== 'undefined' ? window.electronAPI : undefined;
  if (api?.onWindowVisibility) {
    unlistenElectron = api.onWindowVisibility((hidden) => {
      initReqSeq++;
      if (nativeHidden === hidden) return;
      nativeHidden = hidden;
      notify();
    });
  }
  if (api?.isWindowHidden) {
    const reqSeq = ++initReqSeq;
    api
      .isWindowHidden()
      .then((hidden) => {
        if (!bound || reqSeq !== initReqSeq) return;
        if (nativeHidden === hidden) return;
        nativeHidden = hidden;
        notify();
      })
      .catch(() => {
        // Ignore IPC errors on non-Electron or closing contexts
      });
  }
}

function unbindListeners() {
  if (!bound) return;
  bound = false;
  initReqSeq++;
  if (typeof document !== 'undefined') {
    document.removeEventListener('visibilitychange', onDocVisibilityChange);
  }
  if (unlistenElectron) {
    unlistenElectron();
    unlistenElectron = null;
  }
}

export function subscribeWindowVisibility(cb: VisibilityListener): () => void {
  listeners.add(cb);
  bindListeners();
  return () => {
    listeners.delete(cb);
    if (listeners.size === 0) {
      unbindListeners();
    }
  };
}

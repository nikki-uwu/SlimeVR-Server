import { useAtomValue } from 'jotai';
import { useCallback, useEffect, useRef, useState } from 'react';
import { BaseModal } from './commons/BaseModal';
import { Button } from './commons/Button';
import { CloseIcon } from './commons/icon/CloseIcon';
import { Typography } from './commons/Typography';
import { useBreakpoint } from '@/hooks/breakpoint';
import { useElectron } from '@/hooks/electron';
import {
  customDriverPromptShownAtom,
  customSteamVrDriverActiveAtom,
  dismissCustomDriverPrompt,
  useSmartTrackingSubscription,
} from '@/hooks/smart-tracking';

type PlatformKind = 'windows' | 'linux' | 'both';

const WIN_INSTALL_SCRIPT = 'custom_driver\\Install_Custom_Driver.cmd';
const WIN_RESTORE_SCRIPT = 'custom_driver\\Restore_Original_Driver.cmd';
const LINUX_INSTALL_SCRIPT = 'custom_driver/install_custom_driver.sh';
const LINUX_RESTORE_SCRIPT = 'custom_driver/restore_original_driver.sh';

function detectPlatform(
  electron: ReturnType<typeof useElectron>
): PlatformKind {
  if (electron.isElectron) {
    try {
      const osType = electron.data().os.type;
      if (osType === 'windows') return 'windows';
      if (osType === 'linux') return 'linux';
    } catch {
      // osStats may not have resolved yet; fall back to navigator detection
    }
  }
  const navInfo =
    typeof navigator !== 'undefined'
      ? `${navigator.platform || ''} ${navigator.userAgent || ''}`.toLowerCase()
      : '';
  if (navInfo.includes('win')) return 'windows';
  if (navInfo.includes('linux')) return 'linux';
  return 'both';
}

export function CustomDriverPromptModal() {
  useSmartTrackingSubscription();

  const electron = useElectron();
  const { isMobile } = useBreakpoint('mobile');
  const promptShown = useAtomValue(customDriverPromptShownAtom);
  const customDriverActive = useAtomValue(customSteamVrDriverActiveAtom);

  const [dismissedLocal, setDismissedLocal] = useState(false);
  const mountedRef = useRef(true);
  const dismissedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const handleDismiss = useCallback(() => {
    if (dismissedRef.current) return;
    dismissedRef.current = true;
    if (mountedRef.current) {
      setDismissedLocal(true);
    }
    dismissCustomDriverPrompt().catch(() => {
      // Non-blocking: never trap the user if the sideband is unreachable
    });
  }, []);

  const isAndroid = Boolean(
    typeof window !== 'undefined' && window.__ANDROID__?.isThere()
  );
  const isOpen =
    !isAndroid &&
    !isMobile &&
    !dismissedLocal &&
    promptShown === false &&
    customDriverActive === false;

  const platform = detectPlatform(electron);

  return (
    <BaseModal
      isOpen={isOpen}
      important
      closeable
      onRequestClose={handleDismiss}
      appendClasses="w-full max-w-md max-h-[85vh] overflow-y-auto"
    >
      <div className="flex flex-col gap-4">
        <div className="flex items-start justify-between gap-3">
          <Typography variant="main-title">
            Optional: SHARK SteamVR Driver
          </Typography>
          <button
            type="button"
            onClick={handleDismiss}
            aria-label="Close"
            className="flex-shrink-0 rounded-md p-1 hover:bg-background-50 focus:outline-none focus:ring-2 focus:ring-accent-background-20"
          >
            <CloseIcon size={24} />
          </button>
        </div>

        <Typography variant="standard">
          SHARK works out of the box with the stock SteamVR driver. Installing
          the optional bundled SHARK SteamVR driver improves optical timing and
          velocity accuracy for headset and controller tracking.
        </Typography>

        <div className="bg-background-70 rounded-md p-3 flex flex-col gap-2">
          <Typography variant="standard" bold>
            How to install
          </Typography>
          <Typography variant="standard">
            1. Close SteamVR completely first.
          </Typography>
          {platform === 'windows' && (
            <Typography variant="standard">
              2. Run{' '}
              <code className="bg-background-80 px-1.5 py-0.5 rounded font-mono break-all">
                {WIN_INSTALL_SCRIPT}
              </code>{' '}
              from the SHARK folder.
            </Typography>
          )}
          {platform === 'linux' && (
            <Typography variant="standard">
              2. Run{' '}
              <code className="bg-background-80 px-1.5 py-0.5 rounded font-mono break-all">
                {LINUX_INSTALL_SCRIPT}
              </code>{' '}
              from the SHARK folder.
            </Typography>
          )}
          {platform === 'both' && (
            <div className="flex flex-col gap-1">
              <Typography variant="standard">
                2. Run the bundled installer from the SHARK folder:
              </Typography>
              <Typography variant="standard">
                Windows:{' '}
                <code className="bg-background-80 px-1.5 py-0.5 rounded font-mono break-all">
                  {WIN_INSTALL_SCRIPT}
                </code>
              </Typography>
              <Typography variant="standard">
                Linux:{' '}
                <code className="bg-background-80 px-1.5 py-0.5 rounded font-mono break-all">
                  {LINUX_INSTALL_SCRIPT}
                </code>
              </Typography>
            </div>
          )}
        </div>

        {platform === 'windows' && (
          <Typography variant="standard" color="secondary">
            Completely reversible anytime by running{' '}
            <code className="bg-background-70 px-1.5 py-0.5 rounded font-mono break-all">
              {WIN_RESTORE_SCRIPT}
            </code>
            .
          </Typography>
        )}
        {platform === 'linux' && (
          <Typography variant="standard" color="secondary">
            Completely reversible anytime by running{' '}
            <code className="bg-background-70 px-1.5 py-0.5 rounded font-mono break-all">
              {LINUX_RESTORE_SCRIPT}
            </code>
            .
          </Typography>
        )}
        {platform === 'both' && (
          <Typography variant="standard" color="secondary">
            Completely reversible anytime by running{' '}
            <code className="bg-background-70 px-1.5 py-0.5 rounded font-mono break-all">
              {WIN_RESTORE_SCRIPT}
            </code>{' '}
            (Windows) or{' '}
            <code className="bg-background-70 px-1.5 py-0.5 rounded font-mono break-all">
              {LINUX_RESTORE_SCRIPT}
            </code>{' '}
            (Linux).
          </Typography>
        )}

        <div className="flex justify-end pt-1">
          <Button variant="primary" onClick={handleDismiss}>
            Got it
          </Button>
        </div>
      </div>
    </BaseModal>
  );
}

import { useEffect, useMemo, useRef, useState } from 'react';
import { BodyPart, TrackerDataT, TrackerInfoT } from 'solarxr-protocol';
import { QuaternionFromQuatT, QuaternionToEulerDegrees } from '@/maths/quaternion';
import { ReactLocalization, useLocalization } from '@fluent/react';
import { useDataFeedConfig } from './datafeed-config';
import { Quaternion, Vector3 } from 'three';
import { Vector3FromVec3fT } from '@/maths/vector3';
import { useAtomValue } from 'jotai';
import { trackerFromIdAtom } from '@/store/app-store';

export function getTrackerName(l10n: ReactLocalization, info: TrackerInfoT | null) {
  if (info?.customName) return info?.customName;
  if (info?.bodyPart) return l10n.getString('body_part-' + BodyPart[info?.bodyPart]);
  return info?.displayName || 'NONE';
}

export function useTracker(tracker: TrackerDataT) {
  const { l10n } = useLocalization();
  const { feedMaxTps } = useDataFeedConfig();

  return {
    useName: () =>
      useMemo(() => getTrackerName(l10n, tracker.info), [tracker.info, l10n]),
    useRawRotationEulerDegrees: () =>
      useMemo(() => QuaternionToEulerDegrees(tracker?.rotation), [tracker.rotation]),
    useRefAdjRotationEulerDegrees: () =>
      useMemo(
        () =>
          tracker?.rotationReferenceAdjusted &&
          QuaternionToEulerDegrees(tracker?.rotationReferenceAdjusted),
        [tracker.rotationReferenceAdjusted]
      ),
    useIdentAdjRotationEulerDegrees: () =>
      useMemo(
        () =>
          tracker?.rotationIdentityAdjusted &&
          QuaternionToEulerDegrees(tracker?.rotationIdentityAdjusted),
        [tracker.rotationIdentityAdjusted]
      ),
    useVelocity: (enabled = true) => {
      // SHARK: Lazy-init refs and reuse scratch objects to avoid per-render Quaternion/Vector3 churn
      const previousRot = useRef<Quaternion | null>(null);
      const previousAcc = useRef<Vector3 | null>(null);
      const scratchRot = useRef<Quaternion | null>(null);
      const scratchPrevInv = useRef<Quaternion | null>(null);
      const scratchAcc = useRef<Vector3 | null>(null);
      const [velocity, setVelocity] = useState<number>(0);
      const deltasRef = useRef<number[]>([]);

      useEffect(() => {
        if (!enabled) {
          previousRot.current = null;
          previousAcc.current = null;
          deltasRef.current.length = 0;
          setVelocity((prev) => (prev === 0 ? prev : 0));
          return;
        }
        if (tracker.rotation) {
          if (!previousRot.current) {
            previousRot.current = QuaternionFromQuatT(tracker.rotation);
            previousAcc.current = Vector3FromVec3fT(tracker.linearAcceleration);
            scratchRot.current = new Quaternion();
            scratchPrevInv.current = new Quaternion();
            scratchAcc.current = new Vector3();
            return;
          }
          const q = tracker.rotation;
          const rot = scratchRot.current!.set(q.x, q.y, q.z, q.w);
          const prevInv = scratchPrevInv.current!.copy(previousRot.current).invert();
          rot.multiply(prevInv);

          const a = tracker.linearAcceleration;
          const acc = scratchAcc
            .current!.set(a?.x ?? 0, a?.y ?? 0, a?.z ?? 0)
            .sub(previousAcc.current!);

          const dif = Math.min(
            1,
            (rot.x ** 2 + rot.y ** 2 + rot.z ** 2) * 50 +
              (acc.x ** 2 + acc.y ** 2 + acc.z ** 2) / 1000
          );
          // Cap window length using decoupled UI commit rate (<= 30 Hz) so glow stays consistent
          const effectiveTps = Math.min(feedMaxTps, 30);
          const deltas = deltasRef.current;
          while (deltas.length >= Math.max(1, Math.round(0.5 * effectiveTps))) {
            deltas.shift();
          }
          deltas.push(dif);
          let sum = 0;
          for (let i = 0; i < deltas.length; i++) sum += deltas[i];
          const nextVel = Math.min(1, Math.max(0, sum));
          // Quantize state updates so stationary/micro-jitter trackers skip redundant re-renders
          setVelocity((prev) =>
            Math.floor(prev * 8) === Math.floor(nextVel * 8) ? prev : nextVel
          );
          previousRot.current.set(q.x, q.y, q.z, q.w);
          previousAcc.current!.set(a?.x ?? 0, a?.y ?? 0, a?.z ?? 0);
        }
      }, [enabled, tracker.rotation, tracker.linearAcceleration, feedMaxTps]);

      return enabled ? velocity : 0;
    },
  };
}

export function useTrackerFromId(
  trackerNum: string | number | undefined,
  deviceId: string | number | undefined
) {
  const trackerAtom = useMemo(
    () => trackerFromIdAtom({ trackerNum, deviceId }),
    [trackerNum, deviceId]
  );
  return useAtomValue(trackerAtom);
}

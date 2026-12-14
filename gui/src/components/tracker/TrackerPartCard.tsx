import classNames from 'classnames';
import {
  MouseEventHandler,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { BodyPart, TrackerDataT } from 'solarxr-protocol';
import { useTracker } from '@/hooks/tracker';
import { Typography } from '@/components/commons/Typography';
import { useLocalization } from '@fluent/react';
import { WarningIcon } from '@/components/commons/icon/WarningIcon';
import { FlatDeviceTracker } from '@/store/app-store';
import { useBreakpoint } from '@/hooks/breakpoint';
import { getMountingRotationLabelKey } from '@/maths/quaternion';

function Tracker({
  tracker,
  index,
  updateVelocity,
}: {
  tracker: TrackerDataT;
  index: number;
  updateVelocity: (index: number, velocity: number) => void;
}) {
  const { l10n } = useLocalization();
  const { useVelocity } = useTracker(tracker);

  const velocity = useVelocity();

  useEffect(() => {
    updateVelocity(index, velocity);
  }, [index, velocity, updateVelocity]);

  return (
    <Typography>
      {`${tracker.info?.customName || tracker.info?.displayName}` ||
        l10n.getString('tracker-part_card-unassigned')}
    </Typography>
  );
}

export function TrackerPartCard({
  td,
  role,
  direction,
  roleError,
  onlyAssigned,
  onClick,
  onMountingClick,
}: {
  td: FlatDeviceTracker[];
  role: BodyPart;
  roleError: string | undefined;
  onlyAssigned: boolean;
  direction: 'left' | 'right';
  onClick?: MouseEventHandler<HTMLDivElement>;
  onMountingClick?: (tracker: FlatDeviceTracker) => void;
}) {
  const { isXs } = useBreakpoint('xs');
  const { l10n } = useLocalization();
  const velocitiesRef = useRef<number[]>([]);
  const [globalVelocity, setGlobalVelocity] = useState(0);

  const trackerCount = td?.length || 0;

  const updateVelocity = useCallback(
    (index: number, vel: number) => {
      const arr = velocitiesRef.current;
      arr[index] = vel;
      const count = trackerCount || 1;
      let sum = 0;
      for (let i = 0; i < count; i++) {
        sum += arr[i] || 0;
      }
      const next = Math.floor((sum / count) * 4);
      setGlobalVelocity((prev) => (prev === next ? prev : next));
    },
    [trackerCount]
  );

  useEffect(() => {
    if (!td || td.length === 0) {
      velocitiesRef.current = [];
      setGlobalVelocity(0);
    } else if (velocitiesRef.current.length > td.length) {
      velocitiesRef.current.length = td.length;
    }
  }, [td]);

  const showCard = useMemo(
    () => (onlyAssigned && td && td.length > 0) || !onlyAssigned,
    [onlyAssigned, td]
  );

  const imuTrackers = useMemo(
    () => (td || []).filter((item) => Boolean(item.tracker.info?.isImu)),
    [td]
  );

  if (!showCard) return <></>;

  const mountingButtons =
    onMountingClick && imuTrackers.length > 0 ? (
      <div className="flex flex-col gap-1 flex-shrink-0">
        {imuTrackers.map((item, idx) => {
          const label = l10n.getString(
            getMountingRotationLabelKey(item.tracker.info?.mountingOrientation)
          );
          const trackerKey = `${item.tracker.trackerId?.deviceId?.id ?? 'local'}-${item.tracker.trackerId?.trackerNum ?? idx}`;
          return (
            <button
              key={trackerKey}
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onMountingClick(item);
              }}
              title={`${l10n.getString('tracker-settings-mounting_section')}: ${label}`}
              aria-label={`${l10n.getString('body_part-' + BodyPart[role])} ${l10n.getString('tracker-settings-mounting_section')}: ${label}`}
              className="px-2 py-0.5 rounded bg-background-50 hover:bg-background-40 border border-background-40 text-background-10 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer"
            >
              {label}
            </button>
          );
        })}
      </div>
    ) : null;

  const card = (
    <div
      className={classNames(
        'flex flex-col gap-1 control xs:w-auto hover:bg-background-50 cursor-pointer px-2 py-1 rounded-md relative transition-[box-shadow] duration-200 ease-linear',
        direction === 'left' ? 'items-start' : 'items-end'
      )}
      id={BodyPart[role]}
      onClick={onClick}
      style={
        globalVelocity > 0
          ? {
              boxShadow: `0px 0px ${globalVelocity * 3}px ${
                globalVelocity * 3
              }px rgb(var(--accent-background-30))`,
            }
          : undefined
      }
    >
      {roleError && (
        <div
          className={classNames(
            'absolute text-status-warning scale-75 -top-1',
            direction === 'right' ? '-right-6' : '-left-6'
          )}
        >
          <WarningIcon />
        </div>
      )}
      <Typography
        variant={isXs ? 'section-title' : 'standard'}
        whitespace={isXs ? 'whitespace-nowrap' : undefined}
      >
        {l10n.getString('body_part-' + BodyPart[role])}
      </Typography>
      {td?.map(({ tracker }, index) => (
        <Tracker
          tracker={tracker}
          index={index}
          key={index}
          updateVelocity={updateVelocity}
        />
      ))}
      {!td && (
        <Typography color="text-background-30">
          {l10n.getString('tracker-part_card-unassigned')}
        </Typography>
      )}
    </div>
  );

  if (!onMountingClick) {
    return card;
  }

  return (
    <div
      className={classNames(
        'flex items-center gap-1.5 w-full',
        direction === 'right' ? 'justify-end' : 'justify-start'
      )}
    >
      {direction === 'right' && mountingButtons}
      {card}
      {direction === 'left' && mountingButtons}
    </div>
  );
}

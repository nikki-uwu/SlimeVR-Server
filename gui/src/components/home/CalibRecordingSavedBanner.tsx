import classNames from 'classnames';
import { useLocalization } from '@fluent/react';
import { CheckIcon } from '@/components/commons/icon/CheckIcon';
import { Typography } from '@/components/commons/Typography';
import { fmtBytes } from '@/hooks/smart-tracking';

export function CalibRecordingSavedBanner({
  name,
  path,
  bytes,
  autoStoppedAtLimit,
  compact = false,
}: {
  name?: string | null;
  path?: string | null;
  bytes?: number;
  autoStoppedAtLimit?: boolean;
  compact?: boolean;
}) {
  const { l10n } = useLocalization();
  if (
    !name ||
    typeof bytes !== 'number' ||
    !Number.isFinite(bytes) ||
    bytes <= 0
  )
    return null;

  return (
    <div
      className={classNames(
        'bg-status-success bg-opacity-15 border border-status-success border-opacity-40 rounded-md flex flex-wrap items-center gap-x-2 gap-y-0.5',
        compact ? 'px-2.5 py-1' : 'px-3 py-2'
      )}
    >
      <span className="fill-status-success flex items-center flex-shrink-0">
        <CheckIcon size={compact ? 10 : 12} />
      </span>
      <Typography color="text-status-success" bold>
        {l10n.getString('home-smart_tracking-calib_rec-saved')}
      </Typography>
      <span
        title={path ?? name}
        className="text-standard text-background-10 font-mono truncate max-w-full"
      >
        {name}
      </span>
      <Typography color="secondary">{`(${fmtBytes(bytes)})`}</Typography>
      {autoStoppedAtLimit && (
        <Typography color="text-status-warning" bold>
          {l10n.getString('home-smart_tracking-calib_rec-auto_stopped')}
        </Typography>
      )}
    </div>
  );
}

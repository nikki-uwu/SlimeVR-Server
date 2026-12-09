import { useMemo } from 'react';
import { Typography } from '@/components/commons/Typography';
import { useLocaleConfig } from '@/i18n/config';
import { TrackerDataT } from 'solarxr-protocol';

let cachedLocaleKey = '';
let cachedDegreeFormat: Intl.NumberFormat | null = null;

function getDegreeFormat(locales: string[]): Intl.NumberFormat {
  const key = locales.join(',');
  if (!cachedDegreeFormat || cachedLocaleKey !== key) {
    cachedLocaleKey = key;
    cachedDegreeFormat = new Intl.NumberFormat(locales, {
      style: 'unit',
      unit: 'degree',
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
  }
  return cachedDegreeFormat;
}

export function StayAlignedInfo({
  color,
  tracker,
}: {
  color: 'primary' | 'secondary';
  tracker: TrackerDataT;
}) {
  const { currentLocales } = useLocaleConfig();
  const degreeFormat = useMemo(
    () => getDegreeFormat(currentLocales),
    [currentLocales]
  );

  const stayAligned = tracker.stayAligned;
  if (!stayAligned) {
    return <></>;
  }

  const locked = stayAligned.locked ? '🔒' : '';
  const delta = degreeFormat.format(stayAligned.yawCorrectionInDeg);

  return (
    <Typography color={color} whitespace="whitespace-nowrap">
      {locked} {delta}
    </Typography>
  );
}

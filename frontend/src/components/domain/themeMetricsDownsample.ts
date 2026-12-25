import type { ThemeMetricsItem } from '@/api/hooks/useThemes';

export const DEFAULT_MAX_CHART_POINTS = 180;

function averageNullable(values: (number | null)[]): number | null {
  let sum = 0;
  let count = 0;
  for (const v of values) {
    if (v != null && Number.isFinite(v)) {
      sum += v;
      count++;
    }
  }
  return count > 0 ? Number((sum / count).toFixed(4)) : null;
}

/**
 * Downsamples dense daily theme metrics to at most `maxPoints` buckets using
 * bucket averaging while preserving exact first and last endpoints.
 */
export function downsampleThemeMetrics(
  metrics: readonly ThemeMetricsItem[],
  maxPoints = DEFAULT_MAX_CHART_POINTS,
): ThemeMetricsItem[] {
  const n = metrics.length;
  if (n <= maxPoints || maxPoints < 3) {
    return metrics as ThemeMetricsItem[];
  }

  const out: ThemeMetricsItem[] = [metrics[0]];
  const innerCount = maxPoints - 2;
  const bucketSpan = (n - 2) / innerCount;

  for (let b = 0; b < innerCount; b++) {
    const start = 1 + Math.floor(b * bucketSpan);
    const end = Math.min(n - 1, Math.max(start + 1, 1 + Math.floor((b + 1) * bucketSpan)));
    const slice = metrics.slice(start, end);
    const mid = slice[Math.floor(slice.length / 2)];

    let docSum = 0;
    for (const item of slice) docSum += item.document_count;

    out.push({
      date: mid.date,
      document_count: Math.round(docSum / slice.length),
      sentiment_score: averageNullable(slice.map((s) => s.sentiment_score)),
      volume_zscore: averageNullable(slice.map((s) => s.volume_zscore)),
      velocity: averageNullable(slice.map((s) => s.velocity)),
      acceleration: averageNullable(slice.map((s) => s.acceleration)),
      avg_authority: averageNullable(slice.map((s) => s.avg_authority)),
      bullish_ratio: averageNullable(slice.map((s) => s.bullish_ratio)),
    });
  }

  out.push(metrics[n - 1]);
  return out;
}

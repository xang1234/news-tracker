import { memo, useMemo } from 'react';
import {
  ComposedChart,
  Area,
  Line,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import type { ThemeMetricsItem } from '@/api/hooks/useThemes';
import {
  DEFAULT_MAX_CHART_POINTS,
  downsampleThemeMetrics,
} from './themeMetricsDownsample';

interface ThemeMetricsChartProps {
  metrics: ThemeMetricsItem[];
}

const CHART_MARGIN = { top: 10, right: 10, left: 0, bottom: 0 };
const AXIS_TICK = { fontSize: 11, fill: 'hsl(var(--muted-foreground))' };
const TOOLTIP_CONTENT_STYLE = {
  backgroundColor: 'hsl(var(--card))',
  border: '1px solid hsl(var(--border))',
  borderRadius: '0.5rem',
  fontSize: 12,
  color: 'hsl(var(--foreground))',
};
const LEGEND_WRAPPER_STYLE = { fontSize: 12 };
const ANIMATION_POINT_LIMIT = 60;

export const ThemeMetricsChart = memo(function ThemeMetricsChart({
  metrics,
}: ThemeMetricsChartProps) {
  const chartData = useMemo(
    () => downsampleThemeMetrics(metrics, DEFAULT_MAX_CHART_POINTS),
    [metrics],
  );

  if (chartData.length === 0) {
    return (
      <div className="flex items-center justify-center py-12 text-sm text-muted-foreground">
        No metrics data available
      </div>
    );
  }

  const animate = chartData.length <= ANIMATION_POINT_LIMIT;

  return (
    <ResponsiveContainer width="100%" height={350}>
      <ComposedChart data={chartData} margin={CHART_MARGIN}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
        <XAxis dataKey="date" tick={AXIS_TICK} tickLine={false} />
        <YAxis yAxisId="left" tick={AXIS_TICK} tickLine={false} />
        <YAxis yAxisId="right" orientation="right" tick={AXIS_TICK} tickLine={false} />
        <Tooltip contentStyle={TOOLTIP_CONTENT_STYLE} />
        <Legend wrapperStyle={LEGEND_WRAPPER_STYLE} />
        <Area
          yAxisId="left"
          type="monotone"
          dataKey="document_count"
          name="Documents"
          fill="hsl(210 100% 50% / 0.15)"
          stroke="hsl(210 100% 50%)"
          strokeWidth={1.5}
          isAnimationActive={animate}
        />
        <Line
          yAxisId="right"
          type="monotone"
          dataKey="sentiment_score"
          name="Sentiment"
          stroke="hsl(142 71% 45%)"
          strokeWidth={2}
          dot={false}
          isAnimationActive={animate}
        />
        <Bar
          yAxisId="left"
          dataKey="volume_zscore"
          name="Volume Z-Score"
          fill="hsl(280 67% 55% / 0.5)"
          barSize={12}
          isAnimationActive={animate}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
});

export default ThemeMetricsChart;

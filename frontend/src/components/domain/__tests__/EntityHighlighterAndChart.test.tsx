import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { api } from '@/api/http';
import NERPlayground from '@/pages/NERPlayground';
import { EntityHighlighter } from '../EntityHighlighter';
import { downsampleThemeMetrics } from '../themeMetricsDownsample';
import type { ThemeMetricsItem } from '@/api/hooks/useThemes';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('EntityHighlighter & NERPlayground', () => {
  it('memoizes EntityHighlighter and skips re-sorting when props are unchanged', () => {
    const sortSpy = vi.spyOn(Array.prototype, 'sort');
    const entities = [
      {
        text: 'TSMC',
        type: 'COMPANY',
        normalized: 'TSMC',
        start: 0,
        end: 4,
        confidence: 0.95,
        metadata: {},
      },
      {
        text: 'N2',
        type: 'TECHNOLOGY',
        normalized: 'N2',
        start: 11,
        end: 13,
        confidence: 0.9,
        metadata: {},
      },
    ];

    const { rerender } = render(
      <EntityHighlighter text="TSMC ramps N2" entities={entities} />,
    );
    expect(screen.getByText('TSMC')).toBeInTheDocument();
    const callsAfterMount = sortSpy.mock.calls.length;
    expect(callsAfterMount).toBeGreaterThanOrEqual(1);

    rerender(
      <EntityHighlighter text="TSMC ramps N2" entities={entities} />,
    );
    // React.memo + useMemo skip re-sorting when text & entities refs are unchanged
    expect(sortSpy.mock.calls.length).toBe(callsAfterMount);
  });

  it('freezes analyzedText in NERPlayground so subsequent typing does not corrupt highlighted offsets', async () => {
    vi.spyOn(api, 'post').mockResolvedValue({
      data: {
        results: [
          {
            entities: [
              {
                text: 'TSMC',
                type: 'COMPANY',
                normalized: 'TSMC',
                start: 0,
                end: 4,
                confidence: 0.95,
                metadata: {},
              },
            ],
            text_length: 13,
          },
        ],
        total: 1,
        latency_ms: 5,
      },
    });

    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <NERPlayground />
      </QueryClientProvider>,
    );

    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'TSMC ramps N2' } });
    fireEvent.click(screen.getByRole('button', { name: /Extract Entities/i }));

    await waitFor(() => {
      expect(screen.getByTitle('COMPANY: TSMC (95%)')).toHaveTextContent('TSMC');
    });

    // Editing the textarea afterwards must NOT alter the highlighted span offsets
    fireEvent.change(textarea, { target: { value: 'Completely different text typed here' } });
    expect(screen.getByTitle('COMPANY: TSMC (95%)')).toHaveTextContent('TSMC');
  });
});

describe('downsampleThemeMetrics', () => {
  function makeSeries(n: number): ThemeMetricsItem[] {
    const start = Date.UTC(2023, 0, 1);
    return Array.from({ length: n }, (_, i) => ({
      date: new Date(start + i * 86400_000).toISOString().slice(0, 10),
      document_count: 10 + (i % 50),
      sentiment_score: i % 10 === 0 ? null : Number((Math.sin(i / 10) * 0.5).toFixed(3)),
      volume_zscore: Number((Math.cos(i / 7) * 2).toFixed(2)),
      velocity: 0.1,
      acceleration: 0.02,
      avg_authority: 0.75,
      bullish_ratio: 0.6,
    }));
  }

  it('returns the original series untouched when length <= maxPoints', () => {
    const s = makeSeries(90);
    expect(downsampleThemeMetrics(s, 180)).toBe(s);
  });

  it('downsamples 1095-day series to 180 points preserving exact endpoints', () => {
    const s = makeSeries(1095);
    const out = downsampleThemeMetrics(s, 180);
    expect(out).toHaveLength(180);
    expect(out[0]).toEqual(s[0]);
    expect(out[out.length - 1]).toEqual(s[s.length - 1]);
  });
});

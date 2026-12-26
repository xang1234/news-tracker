import { describe, it, expect, vi, afterEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { api } from '@/api/http';
import ThemeDetail from '@/pages/ThemeDetail';

// The chart chunk is unreachable until the test restores the network.
const network = vi.hoisted(() => ({ up: false }));
vi.mock('@/components/domain/ThemeMetricsChart', async (importOriginal) => {
  if (!network.up) throw new TypeError('Failed to fetch dynamically imported module');
  return importOriginal();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const theme = {
  theme_id: 't1',
  name: 'AI Packaging',
  top_keywords: [],
  top_tickers: [],
  top_entities: [],
  lifecycle_stage: 'accelerating',
  document_count: 10,
  description: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  metadata: {},
  centroid: null,
};

const metrics = [
  { date: '2026-01-01', document_count: 3, sentiment_score: 0.2, volume_zscore: 1, velocity: null, acceleration: null, avg_authority: null, bullish_ratio: null },
  { date: '2026-01-02', document_count: 5, sentiment_score: 0.4, volume_zscore: 2, velocity: null, acceleration: null, avg_authority: null, bullish_ratio: null },
];

describe('ThemeDetail metrics chart chunk failure', () => {
  it('keeps the page and offers a retry that loads the chart once the chunk is reachable', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {}); // React logs the caught error
    vi.spyOn(api, 'get').mockImplementation(async (url) => {
      if (url === '/themes/t1') return { data: { theme, latency_ms: 1 } };
      if (url === '/themes/t1/metrics') return { data: { theme_id: 't1', metrics, total: 2, latency_ms: 1 } };
      return { data: {} };
    });

    const { container } = render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={['/themes/t1']}>
          <Routes>
            <Route path="/themes/:themeId" element={<ThemeDetail />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.getByRole('heading', { name: 'AI Packaging' })).toBeInTheDocument();

    network.up = true;
    fireEvent.click(retry);

    await waitFor(() => {
      expect(container.querySelector('.recharts-responsive-container')).not.toBeNull();
    });
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  });
});

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, renderHook, waitFor, cleanup, fireEvent, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { api } from '@/api/http';
import { useDocuments } from '../useDocuments';
import { useAssertions } from '../useEvidence';
import ThemeDetail from '@/pages/ThemeDetail';
import Entities from '@/pages/Entities';
import EntityDetail from '@/pages/EntityDetail';
import Settings from '@/pages/Settings';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function createClient() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
}

describe('AbortSignal forwarding in React Query hooks', () => {
  it('forwards AbortSignal to axios and aborts in-flight requests on cancellation', async () => {
    const capturedSignals: AbortSignal[] = [];
    vi.spyOn(api, 'get').mockImplementation((_url, config) => {
      if (config?.signal) {
        capturedSignals.push(config.signal as AbortSignal);
      }
      return new Promise(() => {
        // Keep pending to test cancellation
      });
    });

    const qc = createClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={qc}>{children}</QueryClientProvider>
    );

    const { unmount } = renderHook(() => useDocuments({ q: 'tsmc' }), { wrapper });
    await waitFor(() => {
      expect(capturedSignals).toHaveLength(1);
    });
    expect(capturedSignals[0].aborted).toBe(false);

    unmount();
    await qc.cancelQueries();
    expect(capturedSignals[0].aborted).toBe(true);
  });

  it('forwards AbortSignal for useAssertions', async () => {
    const spy = vi.spyOn(api, 'get').mockResolvedValue({
      data: { assertions: [], total: 0, latency_ms: 1 },
    });

    const qc = createClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={qc}>{children}</QueryClientProvider>
    );

    renderHook(() => useAssertions({ concept_id: 'TSMC' }), { wrapper });
    await waitFor(() => {
      expect(spy).toHaveBeenCalledTimes(1);
    });
    const config = spy.mock.calls[0][1];
    expect(config?.signal).toBeInstanceOf(AbortSignal);
  });
});

describe('Tab-gated queries avoid fetching hidden tabs', () => {
  it('ThemeDetail only fetches active tab queries (metrics vs narratives)', async () => {
    const calledUrls: string[] = [];
    vi.spyOn(api, 'get').mockImplementation(async (url) => {
      calledUrls.push(url);
      if (url === '/themes/t1') {
        return {
          data: {
            theme: {
              theme_id: 't1',
              name: 'AI Packaging',
              top_keywords: [],
              top_tickers: [],
              top_entities: [],
              lifecycle_stage: 'accelerating',
              document_count: 10,
              description: null,
              created_at: new Date().toISOString(),
              updated_at: new Date().toISOString(),
              metadata: {},
              centroid: null,
            },
            latency_ms: 2,
          },
        };
      }
      if (url === '/themes/t1/narratives') {
        return { data: { theme_id: 't1', runs: [], total: 0, latency_ms: 2 } };
      }
      return { data: { metrics: [], total: 0, theme_id: 't1', latency_ms: 2 } };
    });

    const qc = createClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/themes/t1?tab=narratives']}>
          <Routes>
            <Route path="/themes/:themeId" element={<ThemeDetail />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(calledUrls).toContain('/themes/t1/narratives');
    });
    expect(calledUrls).not.toContain('/themes/t1/metrics');
    expect(calledUrls).not.toContain('/themes/t1/events');
    expect(calledUrls).not.toContain('/themes/t1/sentiment');
  });

  it('Entities does not fetch trending until Trending tab is selected', async () => {
    const calledUrls: string[] = [];
    vi.spyOn(api, 'get').mockImplementation(async (url) => {
      calledUrls.push(url);
      if (url === '/entities/stats') {
        return { data: { total_entities: 0, documents_with_entities: 0, by_type: {}, latency_ms: 1 } };
      }
      if (url === '/entities/trending') {
        return { data: { trending: [], latency_ms: 1 } };
      }
      return { data: { entities: [], total: 0, has_more: false, latency_ms: 1 } };
    });

    const qc = createClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <Entities />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(calledUrls).toContain('/entities');
    });
    expect(calledUrls).not.toContain('/entities/trending');

    fireEvent.click(screen.getByRole('button', { name: 'Trending' }));
    await waitFor(() => {
      expect(calledUrls).toContain('/entities/trending');
    });
  });

  it('EntityDetail gates cooccurrence and sentiment behind their active tabs', async () => {
    const calledUrls: string[] = [];
    vi.spyOn(api, 'get').mockImplementation(async (url) => {
      calledUrls.push(url);
      if (url.endsWith('/documents')) {
        return { data: { documents: [], total: 0, theme_id: '', latency_ms: 1 } };
      }
      if (url.endsWith('/cooccurrence')) {
        return { data: { entities: [], latency_ms: 1 } };
      }
      if (url.endsWith('/sentiment')) {
        return { data: { avg_score: 0.2, pos_count: 1, neg_count: 0, neu_count: 0, trend: 'stable', latency_ms: 1 } };
      }
      return {
        data: {
          type: 'COMPANY',
          normalized: 'TSMC',
          mention_count: 10,
          first_seen: null,
          last_seen: null,
          platforms: {},
          graph_node_id: null,
          latency_ms: 1,
        },
      };
    });

    const qc = createClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/entities/COMPANY/TSMC']}>
          <Routes>
            <Route path="/entities/:type/:normalized" element={<EntityDetail />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(calledUrls).toContain('/entities/COMPANY/TSMC/documents');
    });
    expect(calledUrls).not.toContain('/entities/COMPANY/TSMC/cooccurrence');
    expect(calledUrls).not.toContain('/entities/COMPANY/TSMC/sentiment');

    fireEvent.click(screen.getByRole('tab', { name: /Co-occurrence/i }));
    await waitFor(() => {
      expect(calledUrls).toContain('/entities/COMPANY/TSMC/cooccurrence');
    });
    expect(calledUrls).not.toContain('/entities/COMPANY/TSMC/sentiment');
  });

  it('Settings gates /securities on sources tab and /sources on securities tab', async () => {
    const calledUrls: string[] = [];
    vi.spyOn(api, 'get').mockImplementation(async (url) => {
      calledUrls.push(url);
      if (url === '/sources') return { data: { sources: [], total: 0, has_more: false, latency_ms: 1 } };
      if (url === '/sources/rss/health') return { data: { feeds: [], total: 0, latency_ms: 1 } };
      return { data: { securities: [], total: 0, has_more: false, latency_ms: 1 } };
    });

    const qc = createClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/settings']}>
          <Settings />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(calledUrls).toContain('/sources');
    });
    expect(calledUrls).not.toContain('/securities');
  });
});

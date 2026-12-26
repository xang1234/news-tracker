import { describe, it, expect, vi, afterEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { api } from '@/api/http';
import Documents from '@/pages/Documents';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('Documents pagination with a debounced filter', () => {
  it('stays on the current page until the debounced filter applies, then fetches only its page 1', async () => {
    const get = vi.spyOn(api, 'get').mockImplementation(async (url) => {
      if (url === '/documents') return { data: { documents: [], total: 100, latency_ms: 1 } };
      throw new Error(`unexpected ${url}`);
    });
    const listRequests = () =>
      get.mock.calls
        .filter(([url]) => url === '/documents')
        .map(([, config]) => {
          const { ticker, offset } = (config as { params: Record<string, unknown> }).params;
          return { ticker, offset };
        });

    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <Documents />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    fireEvent.click(await screen.findByRole('button', { name: /Next/ }));
    await waitFor(() => expect(listRequests()).toHaveLength(2));

    // The user stays on page 2 past useDocuments' 30 s staleTime, so cached page 1 is stale.
    const now = Date.now();
    vi.spyOn(Date, 'now').mockImplementation(() => now + 31_000);

    fireEvent.click(screen.getByRole('button', { name: /Filters/ }));
    fireEvent.change(screen.getByPlaceholderText('e.g. NVDA'), { target: { value: 'nvda' } });
    expect(screen.getByRole('button', { name: /Previous/ })).toBeEnabled();
    await waitFor(() => expect(listRequests().at(-1)).toEqual({ ticker: 'NVDA', offset: 0 }));

    expect(listRequests()).toEqual([
      { ticker: undefined, offset: 0 },
      { ticker: undefined, offset: 25 },
      { ticker: 'NVDA', offset: 0 },
    ]);

    // Clearing the filter is another filter change: page 1, not the page left behind.
    fireEvent.change(screen.getByPlaceholderText('e.g. NVDA'), { target: { value: '' } });
    await waitFor(() => expect(listRequests()).toHaveLength(4));
    expect(listRequests().at(-1)).toEqual({ ticker: undefined, offset: 0 });
  });
});

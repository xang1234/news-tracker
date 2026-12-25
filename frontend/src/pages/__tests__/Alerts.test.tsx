import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { api } from '@/api/http';
import Alerts from '../Alerts';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function makeAlert(id: string) {
  return {
    alert_id: id,
    theme_id: 'theme_1',
    subject_type: 'theme',
    subject_id: 'theme_1',
    trigger_type: 'volume_surge',
    severity: 'warning',
    conviction_score: 75,
    title: `Alert ${id}`,
    message: `Details for ${id}`,
    trigger_data: {},
    acknowledged: false,
    created_at: new Date().toISOString(),
  };
}

describe('Alerts per-card acknowledge isolation', () => {
  it('only disables the clicked alert card while its acknowledge request is in flight', async () => {
    const resolvers: Array<(val: unknown) => void> = [];
    vi.spyOn(api, 'get').mockResolvedValue({
      data: {
        alerts: [makeAlert('a1'), makeAlert('a2'), makeAlert('a3')],
        total: 3,
        latency_ms: 4,
      },
    });
    vi.spyOn(api, 'patch').mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvers.push(resolve);
        }),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <Alerts />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const buttons = await screen.findAllByRole('button', { name: /Acknowledge/i });
    expect(buttons).toHaveLength(3);

    // Click acknowledge on card #1 (a1)
    fireEvent.click(buttons[0]);

    await waitFor(() => {
      expect(buttons[0]).toBeDisabled();
    });
    // Sibling cards remain enabled — no shared isPending storm
    expect(buttons[1]).not.toBeDisabled();
    expect(buttons[2]).not.toBeDisabled();

    // Settle request -> card #1 re-enables
    resolvers[0]?.({ data: { alert_id: 'a1', acknowledged: true, latency_ms: 2 } });
    await waitFor(() => {
      expect(buttons[0]).not.toBeDisabled();
    });
  });

  it('clears each card when its own request settles, even with overlapping requests', async () => {
    const pending: Array<{ resolve: (val: unknown) => void; reject: (err: unknown) => void }> = [];
    vi.spyOn(api, 'get').mockResolvedValue({
      data: { alerts: [makeAlert('a1'), makeAlert('a2')], total: 2, latency_ms: 4 },
    });
    vi.spyOn(api, 'patch').mockImplementation(
      () => new Promise((resolve, reject) => pending.push({ resolve, reject })),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <Alerts />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const buttons = await screen.findAllByRole('button', { name: /Acknowledge/i });
    fireEvent.click(buttons[0]);
    fireEvent.click(buttons[1]);
    await waitFor(() => {
      expect(buttons[0]).toBeDisabled();
      expect(buttons[1]).toBeDisabled();
    });

    // The older request fails after a newer one started: its card must not stay stuck.
    pending[0].reject(new Error('boom'));
    await waitFor(() => {
      expect(buttons[0]).not.toBeDisabled();
    });
    expect(buttons[1]).toBeDisabled();

    pending[1].resolve({ data: { alert_id: 'a2', acknowledged: true, latency_ms: 2 } });
    await waitFor(() => {
      expect(buttons[1]).not.toBeDisabled();
    });
  });
});

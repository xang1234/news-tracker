import { afterEach, expect, test, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

// Each page chunk resolves only when the test opens its gate, like a slow network fetch.
const gates: Record<string, () => void> = {};
const chunk = (name: string) =>
  new Promise<void>((resolve) => (gates[name] = resolve)).then(() => ({
    default: () => <h1>{name}</h1>,
  }));

const loader = () => document.querySelector('main .animate-spin');
const progress = () => screen.queryByRole('progressbar', { name: 'Loading page' });

async function renderAppAt(path: string) {
  vi.resetModules(); // App builds its router from the URL at import time
  vi.doMock('@/pages/Dashboard', () => chunk('Dashboard'));
  vi.doMock('@/pages/Documents', () => chunk('Documents'));
  window.history.replaceState(null, '', path);
  const { default: App } = await import('../App');
  render(<App />);
}

async function arrive(name: string) {
  await waitFor(() => expect(gates[name]).toBeDefined());
  await act(async () => gates[name]());
}

afterEach(() => {
  for (const k of Object.keys(gates)) delete gates[k];
});

test('first load shows the shell and a loader until the page chunk arrives', async () => {
  await renderAppAt('/');
  expect(screen.getByRole('link', { name: 'Documents' })).toBeInTheDocument();
  expect(loader()).not.toBeNull();
  expect(screen.queryByRole('heading')).toBeNull();

  await arrive('Dashboard');
  expect(await screen.findByRole('heading', { name: 'Dashboard' })).toBeInTheDocument();
  expect(loader()).toBeNull();
});

test('client navigation keeps the current page and shows progress while the next chunk loads', async () => {
  await renderAppAt('/');
  await arrive('Dashboard');
  await screen.findByRole('heading', { name: 'Dashboard' });

  fireEvent.click(screen.getByRole('link', { name: 'Documents' }));
  await waitFor(() => expect(progress()).not.toBeNull());
  expect(screen.getByRole('heading', { name: 'Dashboard' })).toBeInTheDocument();
  expect(loader()).toBeNull();

  await arrive('Documents');
  expect(await screen.findByRole('heading', { name: 'Documents' })).toBeInTheDocument();
  expect(progress()).toBeNull();
});

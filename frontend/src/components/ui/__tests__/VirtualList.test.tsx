import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, act, cleanup } from '@testing-library/react';
import { VirtualList, VirtualTable } from '../VirtualList';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('VirtualList', () => {
  it('renders all items directly when count is at or below threshold', () => {
    const items = Array.from({ length: 15 }, (_, i) => ({ id: `item-${i}`, label: `Item ${i}` }));
    render(
      <VirtualList
        items={items}
        estimateSize={50}
        threshold={40}
        getItemKey={(item) => item.id}
        renderItem={(item) => <div data-testid="row">{item.label}</div>}
      />,
    );

    expect(screen.getAllByTestId('row')).toHaveLength(15);
    expect(screen.getByText('Item 0')).toBeInTheDocument();
    expect(screen.getByText('Item 14')).toBeInTheDocument();
  });

  it('virtualizes large lists above threshold to a small visible window', () => {
    const items = Array.from({ length: 1000 }, (_, i) => ({ id: `doc-${i}`, label: `Doc #${i}` }));
    render(
      <VirtualList
        items={items}
        estimateSize={100}
        gap={10}
        overscan={3}
        threshold={40}
        maxHeight={500}
        getItemKey={(item) => item.id}
        renderItem={(item) => <div data-testid="vrow">{item.label}</div>}
      />,
    );

    const rendered = screen.getAllByTestId('vrow');
    expect(rendered.length).toBeGreaterThan(0);
    expect(rendered.length).toBeLessThan(30);
    expect(screen.getByText('Doc #0')).toBeInTheDocument();
    expect(screen.queryByText('Doc #999')).not.toBeInTheDocument();
  });

  it('updates the visible slice when scrolling an internal scroll container', async () => {
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
      cb(0);
      return 1;
    });

    const items = Array.from({ length: 500 }, (_, i) => ({ id: `n-${i}`, label: `Row #${i}` }));
    const { container } = render(
      <VirtualList
        items={items}
        estimateSize={100}
        gap={0}
        overscan={2}
        threshold={40}
        maxHeight={400}
        getItemKey={(item) => item.id}
        renderItem={(item) => <div data-testid="srow">{item.label}</div>}
      />,
    );

    const scroller = container.firstElementChild as HTMLElement;
    Object.defineProperty(scroller, 'clientHeight', { value: 400, configurable: true });
    Object.defineProperty(scroller, 'scrollTop', { value: 25000, writable: true, configurable: true });

    await act(async () => {
      fireEvent.scroll(scroller);
    });

    expect(screen.getByText('Row #250')).toBeInTheDocument();
    expect(screen.queryByText('Row #0')).not.toBeInTheDocument();
    expect(screen.getAllByTestId('srow').length).toBeLessThan(20);
  });
});

describe('VirtualTable', () => {
  const header = (
    <thead>
      <tr>
        <th>Name</th>
      </tr>
    </thead>
  );

  it('virtualizes large tables using top and bottom spacer rows', () => {
    const rows = Array.from({ length: 1000 }, (_, i) => ({ id: `c-${i}`, name: `Claim ${i}` }));
    const { container } = render(
      <VirtualTable
        items={rows}
        colSpan={1}
        estimateRowHeight={40}
        maxHeight={400}
        overscan={4}
        threshold={40}
        getItemKey={(r) => r.id}
        header={header}
        renderRow={(r) => (
          <tr key={r.id} data-testid="trow">
            <td>{r.name}</td>
          </tr>
        )}
      />,
    );

    const renderedRows = screen.getAllByTestId('trow');
    expect(renderedRows.length).toBeGreaterThan(5);
    expect(renderedRows.length).toBeLessThan(35);
    expect(container.querySelector('tr[aria-hidden="true"]')).toBeInTheDocument();
  });

  it('renders emptyRow when items is empty', () => {
    render(
      <VirtualTable
        items={[]}
        colSpan={1}
        header={header}
        emptyRow={
          <tr>
            <td>Nothing here</td>
          </tr>
        }
        renderRow={() => null}
      />,
    );

    expect(screen.getByText('Nothing here')).toBeInTheDocument();
  });
});

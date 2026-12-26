/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it, expect, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { OffscreenList } from '../OffscreenList';

afterEach(cleanup);

const items = Array.from({ length: 1000 }, (_, i) => ({ id: `item-${i}`, label: `Row ${i}` }));

function renderList() {
  return render(
    <OffscreenList
      items={items}
      estimateSize={132}
      gap={12}
      getItemKey={(item) => item.id}
      renderItem={(item) => <a href={`#${item.id}`}>{item.label}</a>}
    />,
  );
}

describe('OffscreenList', () => {
  it('keeps every row in the DOM so find-in-page, screen readers and tab order see all of them', () => {
    const { container } = renderList();
    expect(container.querySelectorAll('a[href]')).toHaveLength(1000);
    expect(screen.getByText('Row 999')).toBeInTheDocument();
  });

  it('makes each rendered row a direct child of the list, with no wrapper to clip focus rings', () => {
    const { container } = renderList();
    const list = container.querySelector('.offscreen-list') as HTMLElement;
    expect(list.children).toHaveLength(1000);
    expect(list.children[0].tagName).toBe('A');
    expect(list.style.getPropertyValue('--offscreen-item-size')).toBe('132px');
    expect(list.style.rowGap).toBe('12px');
  });

  it('is backed by a content-visibility rule in the global stylesheet', () => {
    const css = readFileSync(
      resolve(dirname(fileURLToPath(import.meta.url)), '../../../index.css'),
      'utf8',
    );
    const rule = css.slice(css.indexOf('.offscreen-list > *'));
    expect(rule).toMatch(/^\.offscreen-list > \*\s*\{[^}]*content-visibility:\s*auto;/);
    expect(rule).toMatch(/contain-intrinsic-block-size:\s*auto var\(--offscreen-item-size/);
  });
});

import { Fragment, memo, type CSSProperties, type Key, type ReactNode } from 'react';

export interface OffscreenListProps<T> {
  items: readonly T[];
  /** Expected item height in px, reserved for an item until it first renders. */
  estimateSize: number;
  gap: number;
  getItemKey: (item: T, index: number) => Key;
  renderItem: (item: T, index: number) => ReactNode;
}

/**
 * Vertical list that renders every item but lets the browser skip layout and
 * paint for items outside the viewport (`.offscreen-list` in index.css). The
 * whole DOM stays mounted, so find-in-page, screen readers, tab order and
 * expanding rows behave exactly like a plain `.map()`.
 *
 * Memoized: with stable `items`, `getItemKey` and `renderItem`, a parent
 * re-render does not re-create every row element.
 */
function OffscreenListImpl<T>({
  items,
  estimateSize,
  gap,
  getItemKey,
  renderItem,
}: OffscreenListProps<T>) {
  const style = { rowGap: gap, '--offscreen-item-size': `${estimateSize}px` } as CSSProperties;
  return (
    <div className="offscreen-list flex flex-col" style={style}>
      {items.map((item, i) => (
        <Fragment key={getItemKey(item, i)}>{renderItem(item, i)}</Fragment>
      ))}
    </div>
  );
}

export const OffscreenList = memo(OffscreenListImpl) as typeof OffscreenListImpl;

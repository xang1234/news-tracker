import type { Key, ReactNode } from 'react';
import {
  DEFAULT_OVERSCAN,
  DEFAULT_VIRTUALIZE_THRESHOLD,
  useVirtualWindow,
} from './useVirtualWindow';

export interface VirtualListProps<T> {
  items: readonly T[];
  estimateSize?: number;
  gap?: number;
  overscan?: number;
  threshold?: number;
  maxHeight?: number;
  getItemKey?: (item: T, index: number) => Key;
  renderItem: (item: T, index: number) => ReactNode;
  className?: string;
}

/**
 * Zero-dependency windowed vertical list.
 * - Renders all items directly when `items.length <= threshold` (default 40).
 * - Virtualizes via top/bottom padding spacers + dynamic ResizeObserver height
 *   measurement when `items.length > threshold`, attaching automatically to the
 *   nearest scrollable ancestor (e.g. DashboardShell `<main>`) or its own
 *   overflow container when `maxHeight` is set.
 */
export function VirtualList<T>({
  items,
  estimateSize = 120,
  gap = 12,
  overscan = DEFAULT_OVERSCAN,
  threshold = DEFAULT_VIRTUALIZE_THRESHOLD,
  maxHeight,
  getItemKey,
  renderItem,
  className,
}: VirtualListProps<T>) {
  const {
    isVirtualized,
    startIndex,
    endIndex,
    topSpacer,
    bottomSpacer,
    containerRef,
    scrollContainerRef,
    measureItem,
  } = useVirtualWindow({
    items,
    estimateSize,
    gap,
    overscan,
    threshold,
    maxHeight,
    getItemKey,
  });

  if (items.length === 0) {
    return null;
  }

  if (!isVirtualized) {
    const content = (
      <div className={className} style={{ display: 'flex', flexDirection: 'column', rowGap: gap }}>
        {items.map((item, i) => {
          const key = getItemKey ? getItemKey(item, i) : i;
          return <div key={key}>{renderItem(item, i)}</div>;
        })}
      </div>
    );
    if (maxHeight != null) {
      return (
        <div style={{ maxHeight }} className="overflow-y-auto">
          {content}
        </div>
      );
    }
    return content;
  }

  const visibleNodes: ReactNode[] = [];
  for (let i = startIndex; i <= endIndex; i++) {
    const item = items[i];
    const key = getItemKey ? getItemKey(item, i) : i;
    visibleNodes.push(
      <div
        key={key}
        ref={(el) => measureItem(key, el)}
        data-virtual-index={i}
      >
        {renderItem(item, i)}
      </div>,
    );
  }

  const inner = (
    <div
      ref={containerRef}
      className={className}
      style={{
        display: 'flex',
        flexDirection: 'column',
        rowGap: gap,
        paddingTop: topSpacer,
        paddingBottom: bottomSpacer,
      }}
    >
      {visibleNodes}
    </div>
  );

  if (maxHeight != null) {
    return (
      <div
        ref={scrollContainerRef}
        style={{ maxHeight }}
        className="overflow-y-auto"
      >
        {inner}
      </div>
    );
  }

  return inner;
}

export interface VirtualTableProps<T> {
  items: readonly T[];
  colSpan: number;
  estimateRowHeight?: number;
  overscan?: number;
  threshold?: number;
  maxHeight?: number;
  getItemKey?: (item: T, index: number) => Key;
  renderRow: (item: T, index: number) => ReactNode;
  header: ReactNode;
  emptyRow?: ReactNode;
  tableClassName?: string;
  wrapperClassName?: string;
}

/**
 * Windowed table component preserving native `<table>` semantics and column
 * alignment using spacer rows above and below the visible slice.
 */
export function VirtualTable<T>({
  items,
  colSpan,
  estimateRowHeight = 44,
  overscan = 8,
  threshold = DEFAULT_VIRTUALIZE_THRESHOLD,
  maxHeight,
  getItemKey,
  renderRow,
  header,
  emptyRow,
  tableClassName,
  wrapperClassName,
}: VirtualTableProps<T>) {
  const {
    isVirtualized,
    startIndex,
    endIndex,
    topSpacer,
    bottomSpacer,
    containerRef,
    scrollContainerRef,
  } = useVirtualWindow({
    items,
    estimateSize: estimateRowHeight,
    gap: 0,
    overscan,
    threshold,
    maxHeight,
    getItemKey,
  });

  const rows: ReactNode[] = [];
  if (items.length > 0 && !isVirtualized) {
    for (let i = 0; i < items.length; i++) {
      rows.push(renderRow(items[i], i));
    }
  } else if (items.length > 0) {
    if (topSpacer > 0) {
      rows.push(
        <tr key="__virtual_top__" aria-hidden="true">
          <td colSpan={colSpan} style={{ height: topSpacer, padding: 0, border: 0 }} />
        </tr>,
      );
    }
    for (let i = startIndex; i <= endIndex; i++) {
      rows.push(renderRow(items[i], i));
    }
    if (bottomSpacer > 0) {
      rows.push(
        <tr key="__virtual_bottom__" aria-hidden="true">
          <td colSpan={colSpan} style={{ height: bottomSpacer, padding: 0, border: 0 }} />
        </tr>,
      );
    }
  }

  return (
    <div
      ref={maxHeight != null ? scrollContainerRef : undefined}
      style={maxHeight != null ? { maxHeight } : undefined}
      className={wrapperClassName}
    >
      <div ref={containerRef}>
        <table className={tableClassName}>
          {header}
          <tbody>{items.length === 0 ? emptyRow : rows}</tbody>
        </table>
      </div>
    </div>
  );
}

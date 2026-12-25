import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type Key,
} from 'react';

export const DEFAULT_VIRTUALIZE_THRESHOLD = 40;
export const DEFAULT_OVERSCAN = 5;
const FALLBACK_VIEWPORT_HEIGHT = 800;

function findScrollParent(el: HTMLElement | null): HTMLElement | Window {
  if (typeof window === 'undefined') return null as unknown as Window;
  let node = el?.parentElement ?? null;
  while (node) {
    const { overflowY } = window.getComputedStyle(node);
    if (overflowY === 'auto' || overflowY === 'scroll' || overflowY === 'overlay') {
      return node;
    }
    node = node.parentElement;
  }
  return window;
}

function getInitialViewportHeight(maxHeight?: number): number {
  if (maxHeight != null && maxHeight > 0) return maxHeight;
  if (typeof window !== 'undefined' && window.innerHeight > 0) {
    return window.innerHeight;
  }
  return FALLBACK_VIEWPORT_HEIGHT;
}

/** Binary search the first index `i` in `0..count-1` where `offsets[i + 1] >= target`. */
function findStartIndex(offsets: Float64Array, count: number, target: number): number {
  if (target <= 0 || count <= 0) return 0;
  let lo = 0;
  let hi = count - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (offsets[mid + 1] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/** Binary search the last index `i` in `0..count-1` where `offsets[i] <= target`. */
function findEndIndex(offsets: Float64Array, count: number, target: number): number {
  if (count <= 0) return 0;
  let lo = 0;
  let hi = count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (offsets[mid] <= target) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

export interface UseVirtualWindowOptions<T> {
  items: readonly T[];
  estimateSize: number;
  gap?: number;
  overscan?: number;
  threshold?: number;
  maxHeight?: number;
  getItemKey?: (item: T, index: number) => Key;
}

export interface VirtualWindowResult {
  isVirtualized: boolean;
  startIndex: number;
  endIndex: number;
  topSpacer: number;
  bottomSpacer: number;
  totalHeight: number;
  containerRef: React.RefObject<HTMLDivElement | null>;
  scrollContainerRef: React.RefObject<HTMLDivElement | null>;
  measureItem: (key: Key, el: HTMLElement | null) => void;
}

export function useVirtualWindow<T>({
  items,
  estimateSize,
  gap = 0,
  overscan = DEFAULT_OVERSCAN,
  threshold = DEFAULT_VIRTUALIZE_THRESHOLD,
  maxHeight,
  getItemKey,
}: UseVirtualWindowOptions<T>): VirtualWindowResult {
  const count = items.length;
  const isVirtualized = count > threshold;

  const containerRef = useRef<HTMLDivElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const measuredHeightsRef = useRef<Map<Key, number>>(new Map());
  const observedElsRef = useRef<Map<HTMLElement, Key>>(new Map());
  const resizeObserverRef = useRef<ResizeObserver | null>(null);
  const rafMeasureRef = useRef<number | null>(null);

  const [measureVersion, setMeasureVersion] = useState(0);
  const [viewport, setViewport] = useState(() => ({
    scrollOffset: 0,
    viewportHeight: getInitialViewportHeight(maxHeight),
  }));

  const scheduleMeasureBump = useCallback(() => {
    if (rafMeasureRef.current != null) return;
    rafMeasureRef.current = requestAnimationFrame(() => {
      rafMeasureRef.current = null;
      setMeasureVersion((v) => v + 1);
    });
  }, []);

  useEffect(() => {
    if (!isVirtualized || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      let changed = false;
      for (const entry of entries) {
        const el = entry.target as HTMLElement;
        const key = observedElsRef.current.get(el);
        if (key == null) continue;
        const nextHeight = entry.borderBoxSize?.[0]?.blockSize ?? el.getBoundingClientRect().height;
        if (nextHeight > 0) {
          const prev = measuredHeightsRef.current.get(key);
          if (prev == null || Math.abs(prev - nextHeight) > 1) {
            measuredHeightsRef.current.set(key, nextHeight);
            changed = true;
          }
        }
      }
      if (changed) {
        scheduleMeasureBump();
      }
    });
    resizeObserverRef.current = ro;
    for (const el of observedElsRef.current.keys()) {
      ro.observe(el);
    }
    return () => {
      ro.disconnect();
      resizeObserverRef.current = null;
      if (rafMeasureRef.current != null) {
        cancelAnimationFrame(rafMeasureRef.current);
        rafMeasureRef.current = null;
      }
    };
  }, [isVirtualized, scheduleMeasureBump]);

  const measureItem = useCallback(
    (key: Key, el: HTMLElement | null) => {
      if (!isVirtualized) return;
      const ro = resizeObserverRef.current;
      if (el) {
        observedElsRef.current.set(el, key);
        const rectHeight = el.getBoundingClientRect().height;
        if (rectHeight > 0) {
          const prev = measuredHeightsRef.current.get(key);
          if (prev == null || Math.abs(prev - rectHeight) > 1) {
            measuredHeightsRef.current.set(key, rectHeight);
            scheduleMeasureBump();
          }
        }
        ro?.observe(el);
      } else {
        for (const [node, k] of observedElsRef.current.entries()) {
          if (k === key) {
            ro?.unobserve(node);
            observedElsRef.current.delete(node);
            break;
          }
        }
      }
    },
    [isVirtualized, scheduleMeasureBump],
  );

  useEffect(() => {
    if (measuredHeightsRef.current.size > Math.max(count * 2, 200)) {
      measuredHeightsRef.current.clear();
    }
  }, [count]);

  useLayoutEffect(() => {
    if (!isVirtualized) return;
    const containerEl = containerRef.current;
    if (!containerEl) return;

    const internalScroller = maxHeight != null ? scrollContainerRef.current : null;
    const scrollParent: HTMLElement | Window = internalScroller ?? findScrollParent(containerEl);

    let rafId: number | null = null;

    const updateViewport = () => {
      rafId = null;
      let nextOffset = 0;
      let nextHeight = getInitialViewportHeight(maxHeight);

      if (scrollParent === window) {
        const rect = containerEl.getBoundingClientRect();
        nextOffset = Math.max(0, -rect.top);
        nextHeight = window.innerHeight > 0 ? window.innerHeight : FALLBACK_VIEWPORT_HEIGHT;
      } else if (scrollParent instanceof HTMLElement) {
        const clientH = scrollParent.clientHeight;
        nextHeight = clientH > 0 ? clientH : getInitialViewportHeight(maxHeight);
        if (internalScroller && scrollParent === internalScroller) {
          nextOffset = scrollParent.scrollTop;
        } else {
          const listRect = containerEl.getBoundingClientRect();
          const parentRect = scrollParent.getBoundingClientRect();
          nextOffset = Math.max(0, parentRect.top - listRect.top);
        }
      }

      setViewport((prev) => {
        if (
          Math.abs(prev.scrollOffset - nextOffset) < 1 &&
          Math.abs(prev.viewportHeight - nextHeight) < 1
        ) {
          return prev;
        }
        return { scrollOffset: nextOffset, viewportHeight: nextHeight };
      });
    };

    const onScrollOrResize = () => {
      if (rafId != null) return;
      rafId = requestAnimationFrame(updateViewport);
    };

    updateViewport();

    scrollParent.addEventListener('scroll', onScrollOrResize, { passive: true });
    window.addEventListener('resize', onScrollOrResize, { passive: true });

    let parentRo: ResizeObserver | null = null;
    if (scrollParent instanceof HTMLElement && typeof ResizeObserver !== 'undefined') {
      parentRo = new ResizeObserver(onScrollOrResize);
      parentRo.observe(scrollParent);
    }

    return () => {
      scrollParent.removeEventListener('scroll', onScrollOrResize);
      window.removeEventListener('resize', onScrollOrResize);
      parentRo?.disconnect();
      if (rafId != null) cancelAnimationFrame(rafId);
    };
  }, [isVirtualized, maxHeight]);

  const { offsets, totalHeight } = useMemo(() => {
    if (!isVirtualized || count === 0) {
      return { offsets: new Float64Array(0), totalHeight: 0 };
    }
    const arr = new Float64Array(count + 1);
    const measured = measuredHeightsRef.current;
    let sum = 0;
    for (let i = 0; i < count; i++) {
      arr[i] = sum;
      const key = getItemKey ? getItemKey(items[i], i) : i;
      const h = measured.get(key) ?? estimateSize;
      sum += h + (i < count - 1 ? gap : 0);
    }
    arr[count] = sum;
    return { offsets: arr, totalHeight: sum };
    // measureVersion invalidates prefix sums after ResizeObserver measurements
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isVirtualized, items, count, estimateSize, gap, getItemKey, measureVersion]);

  if (!isVirtualized || count === 0) {
    return {
      isVirtualized: false,
      startIndex: 0,
      endIndex: Math.max(0, count - 1),
      topSpacer: 0,
      bottomSpacer: 0,
      totalHeight: 0,
      containerRef,
      scrollContainerRef,
      measureItem,
    };
  }

  const rawStart = findStartIndex(offsets, count, viewport.scrollOffset);
  const rawEnd = findEndIndex(offsets, count, viewport.scrollOffset + viewport.viewportHeight);
  const startIndex = Math.max(0, rawStart - overscan);
  const endIndex = Math.min(count - 1, rawEnd + overscan);

  const topSpacer = offsets[startIndex];
  const trailingGap = endIndex < count - 1 ? gap : 0;
  const renderedEnd = offsets[endIndex + 1] - trailingGap;
  const bottomSpacer = Math.max(0, totalHeight - renderedEnd);

  return {
    isVirtualized: true,
    startIndex,
    endIndex,
    topSpacer,
    bottomSpacer,
    totalHeight,
    containerRef,
    scrollContainerRef,
    measureItem,
  };
}

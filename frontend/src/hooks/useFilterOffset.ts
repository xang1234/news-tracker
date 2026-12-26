import { useState } from 'react';

/**
 * Pagination offset owned by the filters a query sends (debounced values
 * included). It reads 0 from the render in which those filters change, so the
 * page reset reaches the query together with the new filters: the old filters
 * are never fetched or shown at page 1 while a debounce is pending.
 */
export function useFilterOffset(filters: unknown): [number, (offset: number) => void] {
  const key = JSON.stringify(filters);
  const [page, setPage] = useState({ key, offset: 0 });
  if (page.key !== key) setPage({ key, offset: 0 });
  return [page.key === key ? page.offset : 0, (offset) => setPage({ key, offset })];
}

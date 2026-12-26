import { memo, useMemo, type ReactNode } from 'react';
import { cn } from '@/lib/utils';
import type { NEREntityItem } from '@/api/hooks/usePlayground';
import { ENTITY_COLORS } from './entityHighlighterLegend';

function entityColor(type: string): string {
  return ENTITY_COLORS[type] ?? 'bg-slate-500/20 text-slate-300 border-slate-500/30';
}

export const EntityHighlighter = memo(function EntityHighlighter({
  text,
  entities,
}: {
  text: string;
  entities: NEREntityItem[];
}) {
  const parts = useMemo(() => {
    if (!entities.length) return null;

    // Sort entities by start offset and remove overlaps (keep first)
    const sorted = [...entities].sort((a, b) => a.start - b.start);
    const deduped: NEREntityItem[] = [];
    let lastEnd = -1;
    for (const e of sorted) {
      if (e.start >= lastEnd) {
        deduped.push(e);
        lastEnd = e.end;
      }
    }

    const nodes: ReactNode[] = [];
    let cursor = 0;

    for (const entity of deduped) {
      if (entity.start > cursor) {
        nodes.push(
          <span key={`t-${cursor}`}>{text.slice(cursor, entity.start)}</span>,
        );
      }

      nodes.push(
        <span
          key={`e-${entity.start}`}
          className={cn(
            'inline rounded border px-0.5 font-medium',
            entityColor(entity.type),
          )}
          title={`${entity.type}: ${entity.normalized} (${(entity.confidence * 100).toFixed(0)}%)`}
        >
          {text.slice(entity.start, entity.end)}
        </span>,
      );

      cursor = entity.end;
    }

    if (cursor < text.length) {
      nodes.push(<span key={`t-${cursor}`}>{text.slice(cursor)}</span>);
    }

    return nodes;
  }, [text, entities]);

  if (!parts) {
    return <p className="text-sm text-muted-foreground">{text}</p>;
  }

  return (
    <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">
      {parts}
    </p>
  );
});

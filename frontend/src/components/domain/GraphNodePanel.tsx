import { memo, useCallback, useMemo } from 'react';
import { Network, Tag } from 'lucide-react';
import { NODE_TYPE_COLORS, RELATION_COLORS } from '@/lib/constants';
import type { GraphNodeItem, GraphEdgeItem } from '@/api/hooks/useGraph';
import { VirtualList } from '@/components/ui/VirtualList';

interface GraphNodePanelProps {
  node: GraphNodeItem;
  edges: GraphEdgeItem[];
  allNodes: GraphNodeItem[];
  onNavigateNode?: (nodeId: string) => void;
}

function getOutgoingEdgeKey(edge: GraphEdgeItem, index: number) {
  return `${edge.target}-${edge.relation}-${index}`;
}

function getIncomingEdgeKey(edge: GraphEdgeItem, index: number) {
  return `${edge.source}-${edge.relation}-${index}`;
}

export const GraphNodePanel = memo(function GraphNodePanel({
  node,
  edges,
  allNodes,
  onNavigateNode,
}: GraphNodePanelProps) {
  const nodeMap = useMemo(
    () => new Map(allNodes.map((n) => [n.node_id, n])),
    [allNodes],
  );

  const { outgoing, incoming } = useMemo(() => {
    const out: GraphEdgeItem[] = [];
    const inc: GraphEdgeItem[] = [];
    for (const e of edges) {
      if (e.source === node.node_id) out.push(e);
      if (e.target === node.node_id) inc.push(e);
    }
    return { outgoing: out, incoming: inc };
  }, [edges, node.node_id]);

  const renderOutgoingEdge = useCallback(
    (edge: GraphEdgeItem) => {
      const target = nodeMap.get(edge.target);
      return (
        <button
          type="button"
          onClick={() => onNavigateNode?.(edge.target)}
          className="flex w-full items-center gap-2 rounded border border-border bg-background px-3 py-2 text-xs hover:bg-secondary/50"
        >
          <span
            className="rounded px-1.5 py-0.5 text-[10px]"
            style={{
              backgroundColor: `${RELATION_COLORS[edge.relation] ?? '#6b7280'}20`,
              color: RELATION_COLORS[edge.relation] ?? '#6b7280',
            }}
          >
            {edge.relation}
          </span>
          <Tag className="h-3 w-3 text-muted-foreground" />
          <span className="text-foreground">{target?.name ?? edge.target}</span>
          <span className="ml-auto text-muted-foreground">
            {(edge.confidence * 100).toFixed(0)}%
          </span>
        </button>
      );
    },
    [nodeMap, onNavigateNode],
  );

  const renderIncomingEdge = useCallback(
    (edge: GraphEdgeItem) => {
      const source = nodeMap.get(edge.source);
      return (
        <button
          type="button"
          onClick={() => onNavigateNode?.(edge.source)}
          className="flex w-full items-center gap-2 rounded border border-border bg-background px-3 py-2 text-xs hover:bg-secondary/50"
        >
          <span className="text-foreground">{source?.name ?? edge.source}</span>
          <span
            className="rounded px-1.5 py-0.5 text-[10px]"
            style={{
              backgroundColor: `${RELATION_COLORS[edge.relation] ?? '#6b7280'}20`,
              color: RELATION_COLORS[edge.relation] ?? '#6b7280',
            }}
          >
            {edge.relation}
          </span>
          <span className="ml-auto text-muted-foreground">
            {(edge.confidence * 100).toFixed(0)}%
          </span>
        </button>
      );
    },
    [nodeMap, onNavigateNode],
  );

  return (
    <div className="space-y-4">
      {/* Node header */}
      <div className="rounded-lg border border-border bg-card p-4">
        <div className="flex items-center gap-2">
          <Network className="h-4 w-4 text-muted-foreground" />
          <span className="text-sm font-medium text-foreground">{node.name}</span>
        </div>
        <div className="mt-2 flex items-center gap-2 text-xs">
          <span
            className="rounded-full px-2 py-0.5"
            style={{
              backgroundColor: `${NODE_TYPE_COLORS[node.node_type] ?? '#6b7280'}20`,
              color: NODE_TYPE_COLORS[node.node_type] ?? '#6b7280',
            }}
          >
            {node.node_type}
          </span>
          <span className="font-mono text-muted-foreground">{node.node_id}</span>
        </div>
        {Object.keys(node.metadata).length > 0 && (
          <div className="mt-3 space-y-1">
            {Object.entries(node.metadata).map(([key, value]) => (
              <div key={key} className="flex items-center gap-2 text-xs">
                <span className="text-muted-foreground">{key}:</span>
                <span className="text-foreground">{String(value)}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Outgoing edges */}
      {outgoing.length > 0 && (
        <div>
          <div className="mb-2 text-xs font-medium text-muted-foreground">
            Outgoing ({outgoing.length})
          </div>
          <VirtualList
            items={outgoing}
            estimateSize={38}
            gap={4}
            maxHeight={320}
            getItemKey={getOutgoingEdgeKey}
            renderItem={renderOutgoingEdge}
          />
        </div>
      )}

      {/* Incoming edges */}
      {incoming.length > 0 && (
        <div>
          <div className="mb-2 text-xs font-medium text-muted-foreground">
            Incoming ({incoming.length})
          </div>
          <VirtualList
            items={incoming}
            estimateSize={38}
            gap={4}
            maxHeight={320}
            getItemKey={getIncomingEdgeKey}
            renderItem={renderIncomingEdge}
          />
        </div>
      )}

      {outgoing.length === 0 && incoming.length === 0 && (
        <p className="text-xs text-muted-foreground">No edges connected to this node.</p>
      )}
    </div>
  );
});

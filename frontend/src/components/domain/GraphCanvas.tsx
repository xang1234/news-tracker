import { memo, useCallback, useMemo } from 'react';
import ForceGraph2D, { type NodeObject } from 'react-force-graph-2d';
import { NODE_TYPE_COLORS, RELATION_COLORS } from '@/lib/constants';
import type { GraphNodeItem, GraphEdgeItem } from '@/api/hooks/useGraph';

const POSITIVE_PREDICATES = new Set(['supplies_to', 'depends_on', 'enables', 'derived_from', 'drives']);
const NEGATIVE_PREDICATES = new Set(['competes_with', 'blocks']);
const LABEL_MIN_SCALE = 0.8;
const LABEL_FONT = '10px sans-serif';

interface GraphCanvasProps {
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
  selectedNodeId?: string;
  onNodeClick?: (nodeId: string) => void;
  width?: number;
  height?: number;
}

interface GraphNode {
  id: string;
  name: string;
  node_type: string;
  metadata: Record<string, unknown>;
}

interface GraphLink {
  source: string;
  target: string;
  relation: string;
  confidence: number;
}

function getNodeLabel(node: GraphNode): string {
  return `${node.name} (${node.node_type})`;
}

function getLinkWidth(link: GraphLink): number {
  return Math.max(1, link.confidence * 3);
}

function getLinkLabel(link: GraphLink): string {
  return `${link.relation} (${Math.round(link.confidence * 100)}%)`;
}

function getNodeCanvasObjectMode(): 'after' {
  return 'after';
}

export const GraphCanvas = memo(function GraphCanvas({
  nodes,
  edges,
  selectedNodeId,
  onNodeClick,
  width,
  height = 500,
}: GraphCanvasProps) {
  const graphData = useMemo(() => {
    const graphNodes: GraphNode[] = nodes.map((n) => ({
      id: n.node_id,
      name: n.name,
      node_type: n.node_type,
      metadata: n.metadata,
    }));

    const nodeIds = new Set(nodes.map((n) => n.node_id));
    const graphLinks: GraphLink[] = edges
      .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      .map((e) => ({
        source: e.source,
        target: e.target,
        relation: e.relation,
        confidence: e.confidence,
      }));

    return { nodes: graphNodes, links: graphLinks };
  }, [nodes, edges]);

  const handleNodeClick = useCallback(
    (node: GraphNode) => {
      onNodeClick?.(node.id);
    },
    [onNodeClick],
  );

  const nodeColor = useCallback(
    (node: GraphNode) => {
      if (node.id === selectedNodeId) return '#f59e0b';
      return NODE_TYPE_COLORS[node.node_type] ?? '#6b7280';
    },
    [selectedNodeId],
  );

  const linkColor = useCallback((link: GraphLink) => {
    if (NEGATIVE_PREDICATES.has(link.relation)) return '#f87171';
    if (POSITIVE_PREDICATES.has(link.relation)) return '#34d399';
    return RELATION_COLORS[link.relation] ?? '#4b5563';
  }, []);

  const nodeVal = useCallback(
    (node: GraphNode) => (node.id === selectedNodeId ? 2 : 1),
    [selectedNodeId],
  );

  const nodeCanvasObject = useCallback(
    (node: NodeObject<GraphNode>, ctx: CanvasRenderingContext2D, globalScale: number) => {
      if (globalScale < LABEL_MIN_SCALE && node.id !== selectedNodeId) return;
      const label = node.name;
      ctx.font = LABEL_FONT;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = node.id === selectedNodeId ? '#fbbf24' : '#9ca3af';
      ctx.fillText(label, node.x ?? 0, (node.y ?? 0) + 8);
    },
    [selectedNodeId],
  );

  if (nodes.length === 0) {
    return (
      <div className="flex items-center justify-center rounded-lg border border-border bg-card" style={{ height }}>
        <p className="text-sm text-muted-foreground">No graph data available</p>
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-lg border border-border bg-[#0f1117]">
      <ForceGraph2D
        graphData={graphData}
        width={width}
        height={height}
        nodeLabel={getNodeLabel}
        nodeColor={nodeColor}
        nodeRelSize={6}
        nodeVal={nodeVal}
        linkColor={linkColor}
        linkWidth={getLinkWidth}
        linkDirectionalArrowLength={4}
        linkDirectionalArrowRelPos={0.9}
        linkLabel={getLinkLabel}
        onNodeClick={handleNodeClick}
        cooldownTicks={100}
        backgroundColor="#0f1117"
        nodeCanvasObjectMode={getNodeCanvasObjectMode}
        nodeCanvasObject={nodeCanvasObject}
      />
    </div>
  );
});

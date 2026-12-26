import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, cleanup } from '@testing-library/react';
import { GraphCanvas } from '../GraphCanvas';
import type { GraphNodeItem, GraphEdgeItem } from '@/api/hooks/useGraph';

const capturedProps: Array<Record<string, unknown>> = [];

vi.mock('react-force-graph-2d', () => ({
  default: (props: Record<string, unknown>) => {
    capturedProps.push(props);
    return <div data-testid="mock-force-graph" />;
  },
}));

afterEach(() => {
  capturedProps.length = 0;
  cleanup();
});

const NODES: GraphNodeItem[] = [
  { node_id: 'n1', node_type: 'ticker', name: 'NVDA', metadata: {} },
  { node_id: 'n2', node_type: 'theme', name: 'AI Packaging', metadata: {} },
];

const EDGES: GraphEdgeItem[] = [
  { source: 'n1', target: 'n2', relation: 'supplies_to', confidence: 0.9 },
];

describe('GraphCanvas prop stability & Canvas2D LOD', () => {
  it('memoizes GraphCanvas and preserves callback prop identities on re-render', () => {
    const onNodeClick = vi.fn();
    const { rerender } = render(
      <GraphCanvas
        nodes={NODES}
        edges={EDGES}
        selectedNodeId="n1"
        onNodeClick={onNodeClick}
        height={600}
      />,
    );

    expect(capturedProps).toHaveLength(1);

    // Identical props -> React.memo skips ForceGraph2D re-render completely
    rerender(
      <GraphCanvas
        nodes={NODES}
        edges={EDGES}
        selectedNodeId="n1"
        onNodeClick={onNodeClick}
        height={600}
      />,
    );
    expect(capturedProps).toHaveLength(1);

    // Changing only width re-renders ForceGraph2D, but all 6 callbacks stay referentially identical
    rerender(
      <GraphCanvas
        nodes={NODES}
        edges={EDGES}
        selectedNodeId="n1"
        onNodeClick={onNodeClick}
        width={900}
        height={600}
      />,
    );
    expect(capturedProps).toHaveLength(2);
    const [first, second] = capturedProps;
    for (const prop of [
      'graphData',
      'nodeLabel',
      'nodeVal',
      'linkWidth',
      'linkLabel',
      'nodeCanvasObjectMode',
      'nodeCanvasObject',
      'nodeColor',
      'linkColor',
      'onNodeClick',
    ]) {
      expect(second[prop]).toBe(first[prop]);
    }
  });

  it('applies zoom-level LOD in nodeCanvasObject when globalScale < 0.8', () => {
    render(
      <GraphCanvas
        nodes={NODES}
        edges={EDGES}
        selectedNodeId="n1"
        height={600}
      />,
    );

    const draw = capturedProps[0].nodeCanvasObject as (
      node: { id: string; name: string; x: number; y: number },
      ctx: CanvasRenderingContext2D,
      globalScale: number,
    ) => void;

    const fillText = vi.fn();
    const ctx = {
      font: '',
      textAlign: '',
      textBaseline: '',
      fillStyle: '',
      fillText,
    } as unknown as CanvasRenderingContext2D;

    // Zoomed out (< 0.8): unselected node skipped completely
    draw({ id: 'n2', name: 'AI Packaging', x: 10, y: 20 }, ctx, 0.5);
    expect(fillText).not.toHaveBeenCalled();

    // Zoomed out (< 0.8): selected node still draws its label
    draw({ id: 'n1', name: 'NVDA', x: 10, y: 20 }, ctx, 0.5);
    expect(fillText).toHaveBeenCalledTimes(1);
    expect(fillText).toHaveBeenCalledWith('NVDA', 10, 28);

    // Zoomed in (>= 0.8): unselected node draws its label
    draw({ id: 'n2', name: 'AI Packaging', x: 10, y: 20 }, ctx, 1.0);
    expect(fillText).toHaveBeenCalledTimes(2);
    expect(fillText).toHaveBeenLastCalledWith('AI Packaging', 10, 28);
  });
});

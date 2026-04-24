import React, { useMemo } from 'react';
import { motion } from 'framer-motion';

// ─── Constants ────────────────────────────────────────────────────────────────
const W   = 800;
const H   = 480;
const PAD = 70;
const R   = 22;

const COLOR = {
  inactive: '#1e293b',
  active_fwd: '#3498db',
  active_bwd: '#e74c3c',
  done_fwd:   'rgba(52,152,219,0.3)',
  done_bwd:   'rgba(231,76,60,0.3)',
  stroke: {
    inactive: 'rgba(255,255,255,0.06)',
    forward:  '#3498db',
    backward: '#e74c3c',
  },
};

// ─── Layout builders ──────────────────────────────────────────────────────────
function buildNodes(layers) {
  const nodes = [];
  layers.forEach((count, lIdx) => {
    const x     = PAD + lIdx * ((W - 2 * PAD) / (layers.length - 1));
    const slotH = (H - 2 * PAD) / (count + 1);
    for (let i = 0; i < count; i++) {
      nodes.push({ id: `l${lIdx}-n${i}`, layer: lIdx, index: i, x, y: PAD + (i + 1) * slotH });
    }
  });
  return nodes;
}

function buildEdges(nodes) {
  const edges = [];
  for (let a = 0; a < nodes.length; a++) {
    for (let b = a + 1; b < nodes.length; b++) {
      if (nodes[b].layer === nodes[a].layer + 1) {
        edges.push({ id: `e-${nodes[a].id}-${nodes[b].id}`, from: nodes[a], to: nodes[b] });
      }
    }
  }
  return edges;
}

function buildLayerNames(layers) {
  return layers.map((_, i) => {
    if (i === 0) return 'Input';
    if (i === layers.length - 1) return 'Output';
    return layers.length > 3 ? `Hidden ${i}` : 'Hidden';
  });
}

// ─── Component ────────────────────────────────────────────────────────────────
const NeuralNetwork = ({ layers, phase, activeLayer, activations }) => {
  // Default layers if none provided
  const effectiveLayers = (layers && layers.length >= 2) ? layers : [2, 4, 3, 1];

  const { nodes, edges, layerNames } = useMemo(() => {
    const nodes      = buildNodes(effectiveLayers);
    const edges      = buildEdges(nodes);
    const layerNames = buildLayerNames(effectiveLayers);
    return { nodes, edges, layerNames };
  }, [effectiveLayers.join(',')]);

  // ── Color helpers ──────────────────────────────────────────────────────────
  const nodeColor = (lIdx) => {
    if (phase === 'forward') {
      if (lIdx === activeLayer) return COLOR.active_fwd;
      if (lIdx  < activeLayer) return COLOR.done_fwd;
    }
    if (phase === 'backward') {
      if (lIdx === activeLayer) return COLOR.active_bwd;
      if (lIdx  > activeLayer) return COLOR.done_bwd;
    }
    return COLOR.inactive;
  };

  const edgeColor = (fromL, toL) => {
    if (phase === 'forward'  && fromL === activeLayer - 1 && toL === activeLayer)     return COLOR.stroke.forward;
    if (phase === 'backward' && fromL === activeLayer     && toL === activeLayer + 1) return COLOR.stroke.backward;
    return COLOR.stroke.inactive;
  };

  const edgeWidth = (fromL, toL) => {
    if (phase === 'forward'  && fromL === activeLayer - 1 && toL === activeLayer)     return 2;
    if (phase === 'backward' && fromL === activeLayer     && toL === activeLayer + 1) return 2;
    return 0.8;
  };

  // ── Get neuron display value ───────────────────────────────────────────────
  const neuronVal = (lIdx, nIdx) => {
    if (activations && activations[lIdx] != null) {
      const v = activations[lIdx][nIdx];
      if (v == null) return '—';
      if (isNaN(v)) return 'NaN';
      return v.toFixed(3);
    }
    return '—';
  };

  return (
    <div
      className="glass-card"
      style={{ flex: 1, position: 'relative', overflow: 'hidden', minHeight: 0 }}
    >
      <svg
        width="100%"
        height="100%"
        viewBox={`0 0 ${W} ${H}`}
        style={{ display: 'block' }}
      >
        {/* ── Edges ── */}
        <g>
          {edges.map((e) => {
            const col = edgeColor(e.from.layer, e.to.layer);
            const wid = edgeWidth(e.from.layer, e.to.layer);
            return (
              <motion.line
                key={e.id}
                x1={e.from.x} y1={e.from.y}
                x2={e.to.x}   y2={e.to.y}
                stroke={col}
                strokeWidth={wid}
                initial={false} // Don't animate on mount to avoid glitches
                animate={{ stroke: col, strokeWidth: wid, opacity: col === COLOR.stroke.inactive ? 0.3 : 1 }}
                transition={{ duration: 0.3 }}
              />
            );
          })}
        </g>

        {/* ── Neurons ── */}
        <g>
          {nodes.map((node) => {
            const isActive = node.layer === activeLayer;
            const fill     = nodeColor(node.layer);
            const val      = neuronVal(node.layer, node.index);
            const glowColor = phase === 'forward' ? COLOR.active_fwd : COLOR.active_bwd;

            return (
              <g key={node.id}>
                {/* Glow ring */}
                <motion.circle
                  cx={node.x} cy={node.y} r={R + 10}
                  fill="transparent"
                  stroke={glowColor}
                  strokeWidth={2}
                  initial={{ opacity: 0 }}
                  animate={{ 
                    opacity: isActive ? [0.6, 0.2, 0.6] : 0,
                    scale: isActive ? [1, 1.1, 1] : 1 
                  }}
                  transition={{ duration: 2, repeat: Infinity, ease: "easeInOut" }}
                />

                {/* Main circle */}
                <motion.circle
                  cx={node.x} cy={node.y} r={R}
                  initial={false}
                  animate={{
                    fill,
                    scale:  isActive ? 1.15 : 1,
                    stroke: isActive ? '#fff' : 'rgba(255,255,255,0.15)',
                    strokeWidth: isActive ? 2 : 1
                  }}
                  transition={{ type: 'spring', stiffness: 300, damping: 25 }}
                />

                {/* Value label */}
                <text
                  x={node.x} y={node.y}
                  dy=".35em"
                  textAnchor="middle"
                  fontSize={9}
                  fontWeight="700"
                  fill="#fff"
                  style={{ pointerEvents: 'none', userSelect: 'none', transition: 'all 0.2s' }}
                >
                  {val}
                </text>
              </g>
            );
          })}
        </g>

        {/* ── Layer labels ── */}
        {effectiveLayers.map((_, lIdx) => {
          const x = PAD + lIdx * ((W - 2 * PAD) / (effectiveLayers.length - 1));
          return (
            <text
              key={`label-${lIdx}`}
              x={x} y={H - 12}
              textAnchor="middle"
              fontSize={11}
              fill="rgba(255,255,255,0.4)"
              fontWeight="600"
            >
              {layerNames[lIdx]}
            </text>
          );
        })}

        {/* ── Neuron counts ── */}
        {effectiveLayers.map((count, lIdx) => {
          const x = PAD + lIdx * ((W - 2 * PAD) / (effectiveLayers.length - 1));
          return (
            <text
              key={`count-${lIdx}`}
              x={x} y={H - 28}
              textAnchor="middle"
              fontSize={9}
              fill="rgba(255,255,255,0.22)"
              fontWeight="400"
            >
              {count}n
            </text>
          );
        })}
      </svg>

      {/* ── Legend ── */}
      <div style={{
        position: 'absolute', bottom: '1rem', right: '1.5rem',
        display: 'flex', gap: '1rem', fontSize: '0.72rem',
        color: 'var(--text-secondary)',
      }}>
        {[['Forward Pass', COLOR.active_fwd], ['Backpropagation', COLOR.active_bwd]].map(([label, color]) => (
          <div key={label} style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
            <div style={{ width: 9, height: 9, borderRadius: '50%', background: color }} />
            {label}
          </div>
        ))}
      </div>
    </div>
  );
};

export default NeuralNetwork;

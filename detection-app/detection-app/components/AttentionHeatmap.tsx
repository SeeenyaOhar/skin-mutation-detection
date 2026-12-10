import React, { useMemo } from 'react';
import { View, StyleSheet } from 'react-native';
import { ATTN_GRID } from '@/constants/MedSiglip';

// Same idea as thesis §29 (s29_xai_attnpool): the SigLIP attention-pooling head's probe-query
// weights over the 1024 patch tokens are the "where did the model look" map (the SigLIP analog
// of Grad-CAM -- there's no CLS token or conv feature map to take gradients through, but the
// pooling attention weights answer the same question directly, no backward pass needed).
// We clip to the 5th/95th percentile before colorizing, matching the notebook's amap_for().

function percentile(sorted: Float32Array, p: number): number {
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))));
  return sorted[idx];
}

// Blue -> cyan -> yellow -> red, a simple "jet"-like ramp.
function colorForIntensity(t: number): string {
  const clamped = Math.min(1, Math.max(0, t));
  let r: number, g: number, b: number;
  if (clamped < 0.33) {
    const u = clamped / 0.33;
    r = 0; g = Math.round(255 * u); b = 255;
  } else if (clamped < 0.66) {
    const u = (clamped - 0.33) / 0.33;
    r = Math.round(255 * u); g = 255; b = Math.round(255 * (1 - u));
  } else {
    const u = (clamped - 0.66) / 0.34;
    r = 255; g = Math.round(255 * (1 - u)); b = 0;
  }
  return `rgb(${r}, ${g}, ${b})`;
}

interface Props {
  attnMap: Float32Array; // length ATTN_GRID*ATTN_GRID = 1024
  size: number;          // overlay width/height in px, overlays the square photo preview
  opacity?: number;
}

export default function AttentionHeatmap({ attnMap, size, opacity = 0.45 }: Props) {
  const cells = useMemo(() => {
    const sorted = Float32Array.from(attnMap).sort();
    const lo = percentile(sorted, 0.05);
    const hi = percentile(sorted, 0.95);
    const range = Math.max(hi - lo, 1e-8);
    const cellSize = size / ATTN_GRID;
    const out: { key: string; left: number; top: number; color: string }[] = [];
    for (let y = 0; y < ATTN_GRID; y++) {
      for (let x = 0; x < ATTN_GRID; x++) {
        const v = attnMap[y * ATTN_GRID + x];
        const t = (v - lo) / range;
        out.push({
          key: `${x}-${y}`,
          left: x * cellSize,
          top: y * cellSize,
          color: colorForIntensity(t),
        });
      }
    }
    return { out, cellSize };
  }, [attnMap, size]);

  return (
    <View style={[styles.container, { width: size, height: size }]} pointerEvents="none">
      {cells.out.map((c) => (
        <View
          key={c.key}
          style={{
            position: 'absolute',
            left: c.left,
            top: c.top,
            width: cells.cellSize + 0.5,
            height: cells.cellSize + 0.5,
            backgroundColor: c.color,
            opacity,
          }}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    position: 'absolute',
    top: 0,
    left: 0,
    overflow: 'hidden',
  },
});

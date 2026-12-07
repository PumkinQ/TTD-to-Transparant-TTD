export type InkMode = 'original' | 'black';
export type PaddingPreset = 'tight' | 'balanced' | 'wide';

export interface NormalizedCropBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ProcessOptions {
  sensitivity: number;       // -50 to +50 (positive captures fainter ink)
  inkMode: InkMode;          // 'original' | 'black'
  paddingPreset: PaddingPreset;
  manualRotate: number;      // 0 | 90 | 180 | 270 CCW applied after auto-orientation
  preRotate: number;         // 0 | 90 | 180 | 270 CCW applied to original before cropBox
  cropBox?: NormalizedCropBox | null;
  skipBorderFilter?: boolean;
}

export interface ProcessResult {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  autoRotated: boolean;
  autoCutoff: number;
}

const PADDING_MAP: Record<PaddingPreset, number> = {
  tight: 0.06,
  balanced: 0.12,
  wide: 0.2,
};

const MIN_PADDING_PX = 40;

// Precomputed sRGB -> Linear LUT for fast CIELAB conversion
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function labF(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

function rgbToOpenCvLab(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  outL: Float32Array,
  outA: Float32Array,
  outB: Float32Array
): void {
  const n = w * h;
  for (let i = 0; i < n; i++) {
    const idx = i * 4;
    const r = SRGB_TO_LINEAR[rgba[idx]];
    const g = SRGB_TO_LINEAR[rgba[idx + 1]];
    const b = SRGB_TO_LINEAR[rgba[idx + 2]];

    // D65 XYZ normalized by white point (0.95047, 1.00000, 1.08883)
    const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
    const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;

    const fx = labF(x);
    const fy = labF(y);
    const fz = labF(z);

    // Match OpenCV uint8-equivalent scale: L in [0,255], A/B centered at 128
    outL[i] = (116 * fy - 16) * 2.55;
    outA[i] = 500 * (fx - fy) + 128;
    outB[i] = 200 * (fy - fz) + 128;
  }
}

/** O(N) sliding-window 1D extrema (isMax=true for dilation, false for erosion). */
function filter1DExtrema(
  src: Float32Array,
  dst: Float32Array,
  len: number,
  stride: number,
  offset: number,
  radius: number,
  isMax: boolean
): void {
  const deque = new Int32Array(len);
  let head = 0;
  let tail = 0;

  // Prime first `radius` elements
  const firstEnd = Math.min(len - 1, radius);
  for (let i = 0; i <= firstEnd; i++) {
    const val = src[offset + i * stride];
    while (tail > head) {
      const backVal = src[offset + deque[tail - 1] * stride];
      if (isMax ? backVal <= val : backVal >= val) tail--;
      else break;
    }
    deque[tail++] = i;
  }

  for (let i = 0; i < len; i++) {
    if (i + radius < len && i + radius > firstEnd) {
      const enter = i + radius;
      const val = src[offset + enter * stride];
      while (tail > head) {
        const backVal = src[offset + deque[tail - 1] * stride];
        if (isMax ? backVal <= val : backVal >= val) tail--;
        else break;
      }
      deque[tail++] = enter;
    }
    if (deque[head] < i - radius) head++;
    dst[offset + i * stride] = src[offset + deque[head] * stride];
  }
}

function morphExtrema2D(src: Float32Array, w: number, h: number, radius: number, isMax: boolean): Float32Array {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    filter1DExtrema(src, tmp, w, 1, y * w, radius, isMax);
  }
  for (let x = 0; x < w; x++) {
    filter1DExtrema(tmp, dst, h, w, x, radius, isMax);
  }
  return dst;
}

function morphClose2D(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const dilated = morphExtrema2D(src, w, h, radius, true);
  return morphExtrema2D(dilated, w, h, radius, false);
}

function boxBlur1D(
  src: Float32Array,
  dst: Float32Array,
  len: number,
  stride: number,
  offset: number,
  radius: number
): void {
  let sum = 0;
  let count = 0;
  const rEnd = Math.min(len - 1, radius);
  for (let i = 0; i <= rEnd; i++) {
    sum += src[offset + i * stride];
    count++;
  }
  for (let i = 0; i < len; i++) {
    dst[offset + i * stride] = sum / count;
    const enter = i + radius + 1;
    const leave = i - radius;
    if (enter < len) {
      sum += src[offset + enter * stride];
      count++;
    }
    if (leave >= 0) {
      sum -= src[offset + leave * stride];
      count--;
    }
  }
}

function multiPassBoxBlur(src: Float32Array, w: number, h: number, radius: number, passes = 2): Float32Array {
  let cur = new Float32Array(src);
  const tmp = new Float32Array(w * h);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {
      boxBlur1D(cur, tmp, w, 1, y * w, radius);
    }
    for (let x = 0; x < w; x++) {
      boxBlur1D(tmp, cur, h, w, x, radius);
    }
  }
  return cur;
}

function resizeBilinearAreaRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  dw: number,
  dh: number
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const sx = w / dw;
  const sy = h / dh;
  for (let y = 0; y < dh; y++) {
    const srcY = Math.min(h - 1, (y + 0.5) * sy - 0.5);
    const y0 = Math.max(0, Math.floor(srcY));
    const y1 = Math.min(h - 1, y0 + 1);
    const fy = Math.max(0, srcY - y0);
    for (let x = 0; x < dw; x++) {
      const srcX = Math.min(w - 1, (x + 0.5) * sx - 0.5);
      const x0 = Math.max(0, Math.floor(srcX));
      const x1 = Math.min(w - 1, x0 + 1);
      const fx = Math.max(0, srcX - x0);

      const i00 = (y0 * w + x0) * 4;
      const i10 = (y0 * w + x1) * 4;
      const i01 = (y1 * w + x0) * 4;
      const i11 = (y1 * w + x1) * 4;
      const o = (y * dw + x) * 4;

      for (let c = 0; c < 4; c++) {
        const top = rgba[i00 + c] * (1 - fx) + rgba[i10 + c] * fx;
        const bot = rgba[i01 + c] * (1 - fx) + rgba[i11 + c] * fx;
        out[o + c] = Math.round(top * (1 - fy) + bot * fy);
      }
    }
  }
  return out;
}

function upsampleBilinearFloat(
  src: Float32Array,
  sw: number,
  sh: number,
  dw: number,
  dh: number
): Float32Array {
  if (sw === dw && sh === dh) return src;
  const out = new Float32Array(dw * dh);
  const rx = sw / dw;
  const ry = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * ry - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const outRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * rx - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const top = src[row0 + x0] * (1 - fx) + src[row0 + x1] * fx;
      const bot = src[row1 + x0] * (1 - fx) + src[row1 + x1] * fx;
      out[outRow + x] = top * (1 - fy) + bot * fy;
    }
  }
  return out;
}

function sampleMedianAndMad(
  score: Float32Array,
  w: number,
  h: number,
  insetRatio: number
): { med: number; sigma: number; p99: number } {
  const mx = Math.floor(w * insetRatio);
  const my = Math.floor(h * insetRatio);
  const xStart = mx;
  const xEnd = Math.max(mx + 1, w - mx);
  const yStart = my;
  const yEnd = Math.max(my + 1, h - my);

  const area = (xEnd - xStart) * (yEnd - yStart);
  const step = Math.max(1, Math.floor(Math.sqrt(area / 32000)));
  const samples: number[] = [];
  for (let y = yStart; y < yEnd; y += step) {
    const row = y * w;
    for (let x = xStart; x < xEnd; x += step) {
      samples.push(score[row + x]);
    }
  }
  if (samples.length === 0) {
    return { med: 2, sigma: 2.2, p99: 40 };
  }
  samples.sort((a, b) => a - b);
  const med = samples[Math.floor(samples.length * 0.5)];
  const p99 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.992))];

  const devs = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    devs[i] = Math.abs(samples[i] - med);
  }
  devs.sort();
  const mad = devs[Math.floor(devs.length * 0.5)];
  const sigma = Math.max(1.4826 * mad, 2.2);
  return { med, sigma, p99 };
}

function rotateRgbaExact(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  ccwDegrees: number
): { rgba: Uint8ClampedArray; width: number; height: number } {
  const deg = ((ccwDegrees % 360) + 360) % 360;
  if (deg === 0) return { rgba, width: w, height: h };

  if (deg === 180) {
    const out = new Uint8ClampedArray(rgba.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const si = (y * w + x) * 4;
        const di = ((h - 1 - y) * w + (w - 1 - x)) * 4;
        out[di] = rgba[si];
        out[di + 1] = rgba[si + 1];
        out[di + 2] = rgba[si + 2];
        out[di + 3] = rgba[si + 3];
      }
    }
    return { rgba: out, width: w, height: h };
  }

  const nw = h;
  const nh = w;
  const out = new Uint8ClampedArray(nw * nh * 4);
  if (deg === 90) {
    // 90 CCW: (x, y) -> (y, w - 1 - x)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const si = (y * w + x) * 4;
        const dx = y;
        const dy = w - 1 - x;
        const di = (dy * nw + dx) * 4;
        out[di] = rgba[si];
        out[di + 1] = rgba[si + 1];
        out[di + 2] = rgba[si + 2];
        out[di + 3] = rgba[si + 3];
      }
    }
  } else {
    // 270 CCW (90 CW): (x, y) -> (h - 1 - y, x)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const si = (y * w + x) * 4;
        const dx = h - 1 - y;
        const dy = x;
        const di = (dy * nw + dx) * 4;
        out[di] = rgba[si];
        out[di + 1] = rgba[si + 1];
        out[di + 2] = rgba[si + 2];
        out[di + 3] = rgba[si + 3];
      }
    }
  }
  return { rgba: out, width: nw, height: nh };
}

function sliceRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  box: NormalizedCropBox
): { rgba: Uint8ClampedArray; width: number; height: number } {
  const x1 = Math.max(0, Math.min(w - 1, Math.round(box.x * w)));
  const y1 = Math.max(0, Math.min(h - 1, Math.round(box.y * h)));
  const x2 = Math.max(x1 + 1, Math.min(w, Math.round((box.x + box.w) * w)));
  const y2 = Math.max(y1 + 1, Math.min(h, Math.round((box.y + box.h) * h)));
  const cw = x2 - x1;
  const ch = y2 - y1;
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcStart = ((y1 + y) * w + x1) * 4;
    const dstStart = y * cw * 4;
    out.set(rgba.subarray(srcStart, srcStart + cw * 4), dstStart);
  }
  return { rgba: out, width: cw, height: ch };
}

interface ComponentStats {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  area: number;
}

function connectedComponents8(
  binary: Uint8Array,
  w: number,
  h: number
): { labels: Int32Array; stats: ComponentStats[] } {
  const n = w * h;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  const stats: ComponentStats[] = [{ x1: 0, y1: 0, x2: 0, y2: 0, area: 0 }];
  let nextLabel = 1;

  for (let i = 0; i < n; i++) {
    if (binary[i] === 0 || labels[i] !== 0) continue;

    const lbl = nextLabel++;
    labels[i] = lbl;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;

    let x1 = w;
    let y1 = h;
    let x2 = 0;
    let y2 = 0;
    let area = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      const px = idx % w;
      const py = (idx - px) / w;
      area++;
      if (px < x1) x1 = px;
      if (px > x2) x2 = px;
      if (py < y1) y1 = py;
      if (py > y2) y2 = py;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= h) continue;
        const row = ny * w;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = px + dx;
          if (nx < 0 || nx >= w) continue;
          const nIdx = row + nx;
          if (binary[nIdx] !== 0 && labels[nIdx] === 0) {
            labels[nIdx] = lbl;
            queue[qTail++] = nIdx;
          }
        }
      }
    }

    stats.push({ x1, y1, x2: x2 + 1, y2: y2 + 1, area });
  }

  return { labels, stats };
}

function filterClutterAndBorders(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  skipBorderFilter: boolean
): void {
  const n = w * h;
  const binary = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (rgba[i * 4 + 3] > 18) binary[i] = 1;
  }

  const { labels, stats } = connectedComponents8(binary, w, h);
  if (stats.length <= 1) return;

  const imgArea = n;
  const minDim = Math.min(w, h);
  const minSpeckArea = Math.max(18, Math.floor(imgArea * 0.000035));
  const edgeTol = Math.max(3, Math.floor(minDim * 0.01));
  const narrowX = Math.floor(w * 0.08);
  const narrowY = Math.floor(h * 0.08);
  const wideX = Math.floor(w * 0.25);
  const wideY = Math.floor(h * 0.25);

  const keep = new Uint8Array(stats.length);
  const coreBoxes: ComponentStats[] = [];

  for (let lbl = 1; lbl < stats.length; lbl++) {
    const st = stats[lbl];
    const bw = st.x2 - st.x1;
    const bh = st.y2 - st.y1;
    const tLeft = st.x1 <= edgeTol;
    const tRight = st.x2 >= w - edgeTol;
    const tTop = st.y1 <= edgeTol;
    const tBottom = st.y2 >= h - edgeTol;

    if (!skipBorderFilter && (tLeft || tRight || tTop || tBottom)) {
      const isEdgeStrip =
        (tLeft && st.x2 <= narrowX) ||
        (tRight && st.x1 >= w - narrowX) ||
        (tTop && st.y2 <= narrowY) ||
        (tBottom && st.y1 >= h - narrowY);

      const isEdgeMat =
        (tTop && st.y2 <= wideY && bw > w * 0.35) ||
        (tBottom && st.y1 >= h - wideY && bw > w * 0.35) ||
        (tLeft && st.x2 <= wideX && bh > h * 0.35) ||
        (tRight && st.x1 >= w - wideX && bh > h * 0.35);

      const fillRatio = st.area / Math.max(bw * bh, 1);
      const isSolidEdgeBlock =
        (fillRatio > 0.42 && st.area > imgArea * 0.015) ||
        ((tTop || tBottom) && (tLeft || tRight) && st.area > imgArea * 0.005);

      if (isEdgeStrip || isEdgeMat || isSolidEdgeBlock) continue;
    }

    if (st.area >= minSpeckArea) {
      keep[lbl] = 1;
      coreBoxes.push(st);
    }
  }

  // Keep tiny genuine dots/accents near core strokes
  const prox = Math.max(16, Math.floor(minDim * 0.03));
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keep[lbl]) continue;
    const st = stats[lbl];
    if (st.area < 4) continue;
    if (
      !skipBorderFilter &&
      (st.x1 <= edgeTol || st.y1 <= edgeTol || st.x2 >= w - edgeTol || st.y2 >= h - edgeTol)
    ) {
      continue;
    }
    for (let j = 0; j < coreBoxes.length; j++) {
      const cb = coreBoxes[j];
      if (st.x2 >= cb.x1 - prox && st.x1 <= cb.x2 + prox && st.y2 >= cb.y1 - prox && st.y1 <= cb.y2 + prox) {
        keep[lbl] = 1;
        break;
      }
    }
  }

  // Fallback to largest component if all got dropped
  let anyKept = false;
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keep[lbl]) {
      anyKept = true;
      break;
    }
  }
  if (!anyKept) {
    let bestLbl = 1;
    for (let lbl = 2; lbl < stats.length; lbl++) {
      if (stats[lbl].area > stats[bestLbl].area) bestLbl = lbl;
    }
    keep[bestLbl] = 1;
  }

  // Stage 2: Cluster-based distant stray mark & printed form-header rejection
  const stage1 = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (labels[i] > 0 && keep[labels[i]]) stage1[i] = 1;
  }

  const rCluster = Math.max(10, Math.round(minDim * 0.035));
  const stage1Float = new Float32Array(n);
  for (let i = 0; i < n; i++) stage1Float[i] = stage1[i];
  const dilatedF = morphExtrema2D(stage1Float, w, h, rCluster, true);
  const dilated = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (dilatedF[i] > 0.5) dilated[i] = 1;
  }

  const { labels: cLabels, stats: cStats } = connectedComponents8(dilated, w, h);
  if (cStats.length > 2) {
    const inkMass = new Int32Array(cStats.length);
    const maxCcArea = new Int32Array(cStats.length);

    // Track largest individual stage1 component inside each cluster
    const compToCluster = new Int32Array(stats.length);
    for (let i = 0; i < n; i++) {
      if (stage1[i] && cLabels[i] > 0) {
        const cl = cLabels[i];
        inkMass[cl]++;
        compToCluster[labels[i]] = cl;
      }
    }
    for (let lbl = 1; lbl < stats.length; lbl++) {
      const cl = compToCluster[lbl];
      if (cl > 0 && stats[lbl].area > maxCcArea[cl]) {
        maxCcArea[cl] = stats[lbl].area;
      }
    }

    let primaryCl = 1;
    let bestScore = -1;
    let totalInk = 0;
    for (let cl = 1; cl < cStats.length; cl++) {
      totalInk += inkMass[cl];
      const sc = maxCcArea[cl] + 0.08 * inkMass[cl];
      if (sc > bestScore) {
        bestScore = sc;
        primaryCl = cl;
      }
    }

    const primaryMass = Math.max(inkMass[primaryCl], 1);
    const primaryMaxCc = maxCcArea[primaryCl];
    const pBox = cStats[primaryCl];

    const isStampLike = primaryMaxCc < 2500 && primaryMaxCc < 0.15 * Math.max(totalInk, 1);
    const maxGap = Math.max(30, Math.floor(minDim * (isStampLike ? 0.18 : 0.08)));
    const minRelMass = isStampLike ? 0.05 : 0.12;

    const clusterKeep = new Uint8Array(cStats.length);
    clusterKeep[primaryCl] = 1;

    for (let cl = 1; cl < cStats.length; cl++) {
      if (cl === primaryCl) continue;
      const cBox = cStats[cl];
      const dx = Math.max(0, Math.max(pBox.x1 - cBox.x2, cBox.x1 - pBox.x2));
      const dy = Math.max(0, Math.max(pBox.y1 - cBox.y2, cBox.y1 - pBox.y2));
      const dist = Math.hypot(dx, dy);
      if (dist > maxGap) continue;

      if (isStampLike) {
        if (inkMass[cl] >= primaryMass * minRelMass || maxCcArea[cl] >= primaryMaxCc * 0.25) {
          clusterKeep[cl] = 1;
        }
      } else {
        const continuity = maxCcArea[cl] / Math.max(inkMass[cl], 1);
        const isCursivePart = continuity >= 0.45 && inkMass[cl] >= primaryMass * minRelMass;
        const isNearbyDot = inkMass[cl] <= 800 && dist <= Math.max(18, Math.floor(minDim * 0.04));
        if (isCursivePart || isNearbyDot) {
          clusterKeep[cl] = 1;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      if (!stage1[i] || cLabels[i] <= 0 || !clusterKeep[cLabels[i]]) {
        rgba[i * 4 + 3] = 0;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      if (!stage1[i]) rgba[i * 4 + 3] = 0;
    }
  }
}

function findForegroundBbox(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): { x1: number; y1: number; x2: number; y2: number } | null {
  let x1 = w;
  let y1 = h;
  let x2 = -1;
  let y2 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (rgba[(row + x) * 4 + 3] > 12) {
        if (x < x1) x1 = x;
        if (x > x2) x2 = x;
        if (y < y1) y1 = y;
        if (y > y2) y2 = y;
      }
    }
  }
  if (x2 < x1 || y2 < y1) return null;
  return { x1, y1, x2: x2 + 1, y2: y2 + 1 };
}

export function processSignatureBuffer(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  options: ProcessOptions
): ProcessResult {
  let workRgba = srcRgba;
  let w = srcWidth;
  let h = srcHeight;

  if (options.preRotate && options.preRotate % 360 !== 0) {
    const rot = rotateRgbaExact(workRgba, w, h, options.preRotate);
    workRgba = rot.rgba;
    w = rot.width;
    h = rot.height;
  }

  if (options.cropBox) {
    const sliced = sliceRgba(workRgba, w, h, options.cropBox);
    workRgba = sliced.rgba;
    w = sliced.width;
    h = sliced.height;
  }

  const n = w * h;
  const minDim = Math.min(w, h);

  // Downscaled proxy for adaptive multi-pass background illumination estimation
  const proxyTarget = 480;
  const scale = Math.min(1, proxyTarget / Math.max(minDim, 1));
  const pw = scale < 1 ? Math.max(24, Math.round(w * scale)) : w;
  const ph = scale < 1 ? Math.max(24, Math.round(h * scale)) : h;
  const proxyRgba = scale < 1 ? resizeBilinearAreaRgba(workRgba, w, h, pw, ph) : workRgba;

  const pn = pw * ph;
  const pMin = Math.min(pw, ph);
  const closeRadius = Math.max(7, Math.round(pMin * 0.025));
  const blurRadius = Math.max(5, Math.round(pMin * 0.015));

  const pL = new Float32Array(pn);
  const pA = new Float32Array(pn);
  const pB = new Float32Array(pn);
  rgbToOpenCvLab(proxyRgba, pw, ph, pL, pA, pB);

  const pR = new Float32Array(pn);
  const pG = new Float32Array(pn);
  const pBl = new Float32Array(pn);
  for (let i = 0; i < pn; i++) {
    pR[i] = proxyRgba[i * 4];
    pG[i] = proxyRgba[i * 4 + 1];
    pBl[i] = proxyRgba[i * 4 + 2];
  }

  const bgLp = multiPassBoxBlur(morphClose2D(pL, pw, ph, closeRadius), pw, ph, blurRadius, 2);
  const bgAp = multiPassBoxBlur(pA, pw, ph, closeRadius, 2);
  const bgBp = multiPassBoxBlur(pB, pw, ph, closeRadius, 2);

  const bgRp = multiPassBoxBlur(morphClose2D(pR, pw, ph, closeRadius), pw, ph, blurRadius, 2);
  const bgGp = multiPassBoxBlur(morphClose2D(pG, pw, ph, closeRadius), pw, ph, blurRadius, 2);
  const bgBlp = multiPassBoxBlur(morphClose2D(pBl, pw, ph, closeRadius), pw, ph, blurRadius, 2);

  const bgL = upsampleBilinearFloat(bgLp, pw, ph, w, h);
  const bgA = upsampleBilinearFloat(bgAp, pw, ph, w, h);
  const bgB = upsampleBilinearFloat(bgBp, pw, ph, w, h);
  const bgR = upsampleBilinearFloat(bgRp, pw, ph, w, h);
  const bgG = upsampleBilinearFloat(bgGp, pw, ph, w, h);
  const bgBl = upsampleBilinearFloat(bgBlp, pw, ph, w, h);

  const fullL = new Float32Array(n);
  const fullA = new Float32Array(n);
  const fullB = new Float32Array(n);
  rgbToOpenCvLab(workRgba, w, h, fullL, fullA, fullB);

  const score = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const dL = Math.max(0, bgL[i] - fullL[i]);
    const dC = Math.hypot(fullA[i] - bgA[i], fullB[i] - bgB[i]);
    const cTerm = 0.9 * Math.max(0, dC - 2.0);
    score[i] = Math.hypot(dL, cTerm);
  }

  const { med, sigma, p99 } = sampleMedianAndMad(score, w, h, options.cropBox ? 0.02 : 0.05);
  const autoLow = Math.max(13.5, med + 4.5 * sigma);
  const lowThresh = Math.max(4.0, autoLow - options.sensitivity * 0.65);
  const rampWidth = Math.max(18.0, Math.min(38.0, (p99 - lowThresh) * 0.28));

  const outRgba = new Uint8ClampedArray(n * 4);
  const isBlack = options.inkMode === 'black';

  for (let i = 0; i < n; i++) {
    const alphaF = Math.max(0, Math.min(1, (score[i] - lowThresh) / rampWidth));
    const idx = i * 4;
    const alphaU8 = Math.round(alphaF * 255);
    outRgba[idx + 3] = alphaU8;

    if (alphaU8 === 0) continue;

    if (isBlack) {
      outRgba[idx] = 12;
      outRgba[idx + 1] = 12;
      outRgba[idx + 2] = 12;
    } else {
      const aSafe = Math.max(alphaF, 0.18);
      const nr = Math.min(255, (workRgba[idx] / Math.max(bgR[i], 1)) * 255);
      const ng = Math.min(255, (workRgba[idx + 1] / Math.max(bgG[i], 1)) * 255);
      const nb = Math.min(255, (workRgba[idx + 2] / Math.max(bgBl[i], 1)) * 255);

      outRgba[idx] = Math.max(0, Math.min(255, Math.round((nr - (1 - alphaF) * 255) / aSafe)));
      outRgba[idx + 1] = Math.max(0, Math.min(255, Math.round((ng - (1 - alphaF) * 255) / aSafe)));
      outRgba[idx + 2] = Math.max(0, Math.min(255, Math.round((nb - (1 - alphaF) * 255) / aSafe)));
    }
  }

  filterClutterAndBorders(outRgba, w, h, Boolean(options.skipBorderFilter || options.cropBox));

  let curRgba: Uint8ClampedArray = outRgba;
  let curW = w;
  let curH = h;
  let autoRotated = false;

  const bbox0 = findForegroundBbox(curRgba, curW, curH);
  if (bbox0) {
    const bw = bbox0.x2 - bbox0.x1;
    const bh = bbox0.y2 - bbox0.y1;
    if (bh > bw * 1.25) {
      const rot = rotateRgbaExact(curRgba, curW, curH, 90);
      curRgba = rot.rgba;
      curW = rot.width;
      curH = rot.height;
      autoRotated = true;
    }
  }

  if (options.manualRotate && options.manualRotate % 360 !== 0) {
    const rot = rotateRgbaExact(curRgba, curW, curH, options.manualRotate);
    curRgba = rot.rgba;
    curW = rot.width;
    curH = rot.height;
  }

  const finalBbox = findForegroundBbox(curRgba, curW, curH);
  if (!finalBbox) {
    return {
      rgba: curRgba,
      width: curW,
      height: curH,
      autoRotated,
      autoCutoff: Math.round(lowThresh * 10) / 10,
    };
  }

  const sigW = finalBbox.x2 - finalBbox.x1;
  const sigH = finalBbox.y2 - finalBbox.y1;
  const padRatio = PADDING_MAP[options.paddingPreset];
  const pad = Math.max(MIN_PADDING_PX, Math.round(Math.max(sigW, sigH) * padRatio));

  const finalW = sigW + pad * 2;
  const finalH = sigH + pad * 2;
  const padded = new Uint8ClampedArray(finalW * finalH * 4);

  for (let y = 0; y < sigH; y++) {
    const srcStart = ((finalBbox.y1 + y) * curW + finalBbox.x1) * 4;
    const dstStart = ((y + pad) * finalW + pad) * 4;
    padded.set(curRgba.subarray(srcStart, srcStart + sigW * 4), dstStart);
  }

  return {
    rgba: padded,
    width: finalW,
    height: finalH,
    autoRotated,
    autoCutoff: Math.round(lowThresh * 10) / 10,
  };
}

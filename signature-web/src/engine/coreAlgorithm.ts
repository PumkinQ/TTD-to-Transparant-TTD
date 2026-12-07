export type InkMode = 'original' | 'black';
export type PaddingPreset = 'tight' | 'balanced' | 'wide';

export interface NormalizedCropBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface OcrWordBox {
  text: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface OcrPrepResult {
  normGray: Uint8ClampedArray;
  width: number;
  height: number;
  rotate90CcwForOcr: boolean;
}

export interface ProcessOptions {
  sensitivity: number;       // -50 to +50 (positive captures fainter ink)
  inkMode: InkMode;          // 'original' | 'black'
  paddingPreset: PaddingPreset;
  manualRotate: number;      // 0 | 90 | 180 | 270 CCW applied after auto-orientation
  preRotate: number;         // 0 | 90 | 180 | 270 CCW applied to original before cropBox
  cropBox?: NormalizedCropBox | null;
  skipBorderFilter?: boolean;
  removeText?: boolean;      // true (default) = OCR + line + text removal
  ocrWords?: OcrWordBox[] | null;
  eraseMask?: Uint8Array | null; // Tri-state canonical mask: 128=auto, <128=manual erase, >128=manual restore
  eraseMaskWidth?: number;
  eraseMaskHeight?: number;
  autoRetrim?: boolean;
}

export interface ProcessResult {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  autoRotated: boolean;
  autoCutoff: number;
  baseWidth: number;
  baseHeight: number;
  totalRotate: number;
  cropOffsetX: number;
  cropOffsetY: number;
}

export interface EraseModalSeed {
  preErasedRgba: Uint8ClampedArray;
  maskAlpha: Uint8Array;
  initialModalAlpha: Uint8Array;
  autoModalAlpha: Uint8Array;
  modalWidth: number;
  modalHeight: number;
  baseWidth: number;
  baseHeight: number;
  rotatedBaseWidth: number;
  rotatedBaseHeight: number;
  totalRotate: number;
  cropOffsetX: number;
  cropOffsetY: number;
  baseMaskRotated: Uint8Array;
}

const PADDING_MAP: Record<PaddingPreset, number> = {
  tight: 0.06,
  balanced: 0.12,
  wide: 0.2,
};

const MIN_PADDING_PX = 32;
const HARD_ZERO_ALPHA = 28;
const CROP_STRONG_ALPHA = 70;
export const MASK_NEUTRAL = 128;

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

    const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
    const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;

    const fx = labF(x);
    const fy = labF(y);
    const fz = labF(z);

    outL[i] = (116 * fy - 16) * 2.55;
    outA[i] = 500 * (fx - fy) + 128;
    outB[i] = 200 * (fy - fz) + 128;
  }
}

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

/** 1D binary morphological opening along horizontal or vertical line kernel. */
function morphOpenLine1D(
  binary: Uint8Array,
  w: number,
  h: number,
  radius: number,
  horizontal: boolean
): Uint8Array {
  const n = w * h;
  const fSrc = new Float32Array(n);
  for (let i = 0; i < n; i++) fSrc[i] = binary[i];
  const eroded = new Float32Array(n);
  const opened = new Float32Array(n);

  if (horizontal) {
    for (let y = 0; y < h; y++) {
      filter1DExtrema(fSrc, eroded, w, 1, y * w, radius, false);
    }
    for (let y = 0; y < h; y++) {
      filter1DExtrema(eroded, opened, w, 1, y * w, radius, true);
    }
  } else {
    for (let x = 0; x < w; x++) {
      filter1DExtrema(fSrc, eroded, h, w, x, radius, false);
    }
    for (let x = 0; x < w; x++) {
      filter1DExtrema(eroded, opened, h, w, x, radius, true);
    }
  }

  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (opened[i] > 0.5) out[i] = 1;
  }
  return out;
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
  const cur = new Float32Array(src);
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

function sampleRobustStats(
  values: Float32Array,
  w: number,
  h: number,
  insetRatio: number,
  minSigma: number
): { med: number; sigma: number; p80: number; p99: number } {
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
      samples.push(values[row + x]);
    }
  }
  if (samples.length === 0) {
    return { med: 2, sigma: minSigma, p80: 4, p99: 40 };
  }
  samples.sort((a, b) => a - b);
  const med = samples[Math.floor(samples.length * 0.5)];
  const p80 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.8))];
  const p99 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.992))];

  const devs = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    devs[i] = Math.abs(samples[i] - med);
  }
  devs.sort();
  const mad = devs[Math.floor(devs.length * 0.5)];
  const sigma = Math.max(1.4826 * mad, minSigma);
  return { med, sigma, p80, p99 };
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
  bw: number;
  bh: number;
  cx: number;
  cy: number;
  area: number;
  density: number;
  majorStd: number;
  minorStd: number;
  elongation: number;
}

function connectedComponents8(
  binary: Uint8Array,
  w: number,
  h: number
): { labels: Int32Array; stats: ComponentStats[] } {
  const n = w * h;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  const stats: ComponentStats[] = [
    {
      x1: 0,
      y1: 0,
      x2: 0,
      y2: 0,
      bw: 0,
      bh: 0,
      cx: 0,
      cy: 0,
      area: 0,
      density: 0,
      majorStd: 0,
      minorStd: 0,
      elongation: 1,
    },
  ];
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
    let sumX = 0;
    let sumY = 0;
    let sumXX = 0;
    let sumYY = 0;
    let sumXY = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      const px = idx % w;
      const py = (idx - px) / w;
      area++;
      sumX += px;
      sumY += py;
      sumXX += px * px;
      sumYY += py * py;
      sumXY += px * py;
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

    const bw = x2 + 1 - x1;
    const bh = y2 + 1 - y1;
    const mx = sumX / area;
    const my = sumY / area;
    const cxx = Math.max(0, sumXX / area - mx * mx);
    const cyy = Math.max(0, sumYY / area - my * my);
    const cxy = sumXY / area - mx * my;
    const trace = cxx + cyy;
    const diff = cxx - cyy;
    const disc = Math.sqrt(diff * diff + 4 * cxy * cxy);
    const lam1 = Math.max(0.25, 0.5 * (trace + disc));
    const lam2 = Math.max(0.25, 0.5 * (trace - disc));
    const majorStd = Math.sqrt(lam1);
    const minorStd = Math.sqrt(lam2);

    stats.push({
      x1,
      y1,
      x2: x2 + 1,
      y2: y2 + 1,
      bw,
      bh,
      cx: (x1 + x2 + 1) * 0.5,
      cy: (y1 + y2 + 1) * 0.5,
      area,
      density: area / Math.max(bw * bh, 1),
      majorStd,
      minorStd,
      elongation: majorStd / minorStd,
    });
  }

  return { labels, stats };
}

/**
 * Strip 1D horizontal/vertical morphological straight table/form rules
 * cleanly without slicing curved handwritten loops.
 */
function stripMorphologicalStraightLines(binary: Uint8Array, w: number, h: number): void {
  const minDim = Math.min(w, h);
  const hRadius = Math.max(28, Math.round(w * 0.12));
  const vRadius = Math.max(28, Math.round(h * 0.12));

  const hLines = morphOpenLine1D(binary, w, h, hRadius, true);
  const vLines = morphOpenLine1D(binary, w, h, vRadius, false);

  const maxLineThick = Math.max(5, Math.round(minDim * 0.008));

  // Only remove morphological line pixels where local perpendicular stroke thickness is thin & uniform
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (hLines[idx]) {
        // Measure vertical thickness at (x, y)
        let up = 0;
        let down = 0;
        while (y - up - 1 >= 0 && up <= maxLineThick && binary[(y - up - 1) * w + x]) up++;
        while (y + down + 1 < h && down <= maxLineThick && binary[(y + down + 1) * w + x]) down++;
        if (up + down + 1 <= maxLineThick) {
          for (let dy = -up; dy <= down; dy++) {
            binary[(y + dy) * w + x] = 0;
          }
        }
      }
      if (vLines[idx]) {
        // Measure horizontal thickness at (x, y)
        let left = 0;
        let right = 0;
        while (x - left - 1 >= 0 && left <= maxLineThick && binary[row + (x - left - 1)]) left++;
        while (x + right + 1 < w && right <= maxLineThick && binary[row + (x + right + 1)]) right++;
        if (left + right + 1 <= maxLineThick) {
          for (let dx = -left; dx <= right; dx++) {
            binary[row + (x + dx)] = 0;
          }
        }
      }
    }
  }
}

function detectDominantTextAxis(
  stats: ComponentStats[],
  keep: Uint8Array,
  w: number,
  h: number
): 'horizontal' | 'vertical' {
  const minDim = Math.min(w, h);
  const smalls: ComponentStats[] = [];
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (!keep[lbl]) continue;
    const st = stats[lbl];
    if (st.bw <= minDim * 0.08 && st.bh <= minDim * 0.08 && st.area >= 8) {
      smalls.push(st);
    }
  }
  if (smalls.length < 4) {
    return h > w * 1.25 ? 'vertical' : 'horizontal';
  }

  let horizLinks = 0;
  let vertLinks = 0;
  for (let i = 0; i < smalls.length; i++) {
    const a = smalls[i];
    for (let j = i + 1; j < smalls.length; j++) {
      const b = smalls[j];
      const maxH = Math.max(a.bh, b.bh);
      const maxW = Math.max(a.bw, b.bw);
      if (Math.abs(a.cy - b.cy) <= maxH * 0.45 && Math.abs(a.cx - b.cx) <= maxH * 3.0) horizLinks++;
      if (Math.abs(a.cx - b.cx) <= maxW * 0.45 && Math.abs(a.cy - b.cy) <= maxW * 3.0) vertLinks++;
    }
  }

  if (vertLinks > horizLinks * 1.25) return 'vertical';
  if (horizLinks > vertLinks * 1.25) return 'horizontal';
  return h > w * 1.25 ? 'vertical' : 'horizontal';
}

function classifyFormLinesAndTextBands(
  stats: ComponentStats[],
  keepStage1: Uint8Array,
  w: number,
  h: number,
  axis: 'horizontal' | 'vertical'
): Uint8Array {
  const suppress = new Uint8Array(stats.length);
  const imgW = axis === 'horizontal' ? w : h;
  const imgH = axis === 'horizontal' ? h : w;
  const minDim = Math.min(w, h);
  const imgArea = w * h;

  const boxAlong = (st: ComponentStats) =>
    axis === 'horizontal'
      ? { a1: st.x1, a2: st.x2, b1: st.y1, b2: st.y2, len: st.bw, thick: st.bh, ca: st.cx, cb: st.cy }
      : { a1: st.y1, a2: st.y2, b1: st.x1, b2: st.x2, len: st.bh, thick: st.bw, ca: st.cy, cb: st.cx };

  let maxCompArea = 0;
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keepStage1[lbl] && stats[lbl].area > maxCompArea) {
      maxCompArea = stats[lbl].area;
    }
  }

  // 1. PCA straight-line stripping (horizontal, vertical, and +/-15 deg tilted lines)
  const maxLineMinorStd = Math.max(4.5, minDim * 0.006);
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (!keepStage1[lbl]) continue;
    const st = stats[lbl];
    if (st.elongation > 9.0 && st.majorStd * 4 > minDim * 0.06 && st.minorStd <= maxLineMinorStd) {
      suppress[lbl] = 1;
      continue;
    }
    const b = boxAlong(st);
    const ratio = b.len / Math.max(b.thick, 1);
    if (ratio > 12 && b.thick <= Math.max(12, Math.round(minDim * 0.025)) && b.len >= imgW * 0.06 && st.density >= 0.35) {
      suppress[lbl] = 1;
    }
  }

  // 2. Repetitive dotted/dashed form lines
  const dotCandidates: { lbl: number; ca: number; cb: number }[] = [];
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (!keepStage1[lbl] || suppress[lbl]) continue;
    const st = stats[lbl];
    const b = boxAlong(st);
    if (
      st.area <= imgArea * 0.002 &&
      b.len <= imgW * 0.045 &&
      b.thick <= Math.max(10, imgH * 0.02) &&
      b.len / Math.max(b.thick, 1) >= 0.4
    ) {
      dotCandidates.push({ lbl, ca: b.ca, cb: b.cb });
    }
  }

  dotCandidates.sort((u, v) => u.cb - v.cb);
  const rowTol = Math.max(6, imgH * 0.008);
  const visitedDot = new Uint8Array(dotCandidates.length);
  for (let i = 0; i < dotCandidates.length; i++) {
    if (visitedDot[i]) continue;
    const band = [dotCandidates[i]];
    visitedDot[i] = 1;
    let avgCb = dotCandidates[i].cb;
    for (let j = i + 1; j < dotCandidates.length; j++) {
      if (visitedDot[j]) continue;
      if (Math.abs(dotCandidates[j].cb - avgCb) <= rowTol) {
        band.push(dotCandidates[j]);
        visitedDot[j] = 1;
        avgCb = (avgCb * (band.length - 1) + dotCandidates[j].cb) / band.length;
      } else if (dotCandidates[j].cb - avgCb > rowTol * 2) {
        break;
      }
    }
    if (band.length >= 3) {
      band.sort((u, v) => u.ca - v.ca);
      const gaps: number[] = [];
      for (let k = 1; k < band.length; k++) gaps.push(band[k].ca - band[k - 1].ca);
      gaps.sort((u, v) => u - v);
      const medGap = gaps[Math.floor(gaps.length / 2)];
      if (medGap > 0 && medGap <= imgW * 0.06) {
        let alignedCount = 1;
        let runIndices = [0];
        for (let k = 1; k < band.length; k++) {
          const g = band[k].ca - band[k - 1].ca;
          if (g <= medGap * 2.2) {
            alignedCount++;
            runIndices.push(k);
          } else {
            if (alignedCount >= 3) for (const idx of runIndices) suppress[band[idx].lbl] = 1;
            alignedCount = 1;
            runIndices = [k];
          }
        }
        if (alignedCount >= 3) for (const idx of runIndices) suppress[band[idx].lbl] = 1;
      }
    }
  }

  // 3. Heuristic baseline-aligned glyph bands (complements OCR)
  interface GlyphItem {
    lbl: number;
    a1: number;
    a2: number;
    b1: number;
    b2: number;
    ca: number;
    cb: number;
    len: number;
    thick: number;
  }
  const glyphs: GlyphItem[] = [];
  const allNonSuppressed: GlyphItem[] = [];

  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (!keepStage1[lbl] || suppress[lbl]) continue;
    const st = stats[lbl];
    const b = boxAlong(st);
    const item: GlyphItem = { lbl, ...b };
    allNonSuppressed.push(item);

    const isSweepingSignature =
      (st.area > maxCompArea * 0.35 && Math.max(st.bw, st.bh) > minDim * 0.15) ||
      (b.thick > minDim * 0.095 && b.len > minDim * 0.095);

    if (
      !isSweepingSignature &&
      b.thick >= 4 &&
      b.thick <= minDim * 0.085 &&
      b.len <= minDim * 0.14 &&
      st.area <= Math.max(maxCompArea * 0.28, imgArea * 0.005)
    ) {
      glyphs.push(item);
    }
  }

  glyphs.sort((u, v) => u.cb - v.cb);
  const used = new Uint8Array(glyphs.length);

  for (let i = 0; i < glyphs.length; i++) {
    if (used[i]) continue;
    const band: GlyphItem[] = [glyphs[i]];
    used[i] = 1;
    let bandCb = glyphs[i].cb;
    let bandH = glyphs[i].thick;

    for (let j = i + 1; j < glyphs.length; j++) {
      if (used[j]) continue;
      const g = glyphs[j];
      const overlapB = Math.min(band[0].b2, g.b2) - Math.max(band[0].b1, g.b1);
      const minH = Math.min(bandH, g.thick);
      const hRatio = g.thick / Math.max(bandH, 1);
      const closeY = Math.abs(g.cb - bandCb) <= Math.max(6, minH * 0.55) || overlapB >= minH * 0.4;

      if (closeY && hRatio >= 0.42 && hRatio <= 2.35) {
        band.push(g);
        used[j] = 1;
        bandCb = (bandCb * (band.length - 1) + g.cb) / band.length;
        bandH = (bandH * (band.length - 1) + g.thick) / band.length;
      } else if (g.cb - bandCb > Math.max(24, bandH * 2.2)) {
        break;
      }
    }

    if (band.length < 3) continue;
    band.sort((u, v) => u.a1 - v.a1);
    const heights = band.map((g) => g.thick).sort((u, v) => u - v);
    const medH = heights[Math.floor(heights.length / 2)];
    const maxWordGap = Math.max(18, medH * 3.0);

    let seq: GlyphItem[] = [band[0]];
    const flushSeq = (s: GlyphItem[]) => {
      if (s.length < 3) return;
      let seqA1 = s[0].a1;
      let seqA2 = s[0].a2;
      let seqB1 = s[0].b1;
      let seqB2 = s[0].b2;
      for (const g of s) {
        if (g.a1 < seqA1) seqA1 = g.a1;
        if (g.a2 > seqA2) seqA2 = g.a2;
        if (g.b1 < seqB1) seqB1 = g.b1;
        if (g.b2 > seqB2) seqB2 = g.b2;
        suppress[g.lbl] = 1;
      }
      const padA = Math.max(10, medH * 1.4);
      const padB = Math.max(4, medH * 0.3);
      for (const comp of allNonSuppressed) {
        if (suppress[comp.lbl]) continue;
        const st = stats[comp.lbl];
        const isLargeSig = st.area > maxCompArea * 0.35 && Math.max(st.bw, st.bh) > minDim * 0.14;
        if (isLargeSig) continue;
        if (
          comp.a1 >= seqA1 - padA &&
          comp.a2 <= seqA2 + padA &&
          comp.b1 >= seqB1 - padB &&
          comp.b2 <= seqB2 + padB &&
          comp.thick <= medH * 1.35 &&
          comp.len <= minDim * 0.12
        ) {
          suppress[comp.lbl] = 1;
        }
      }
    };

    for (let k = 1; k < band.length; k++) {
      const gap = band[k].a1 - seq[seq.length - 1].a2;
      if (gap <= maxWordGap) seq.push(band[k]);
      else {
        flushSeq(seq);
        seq = [band[k]];
      }
    }
    flushSeq(seq);
  }

  return suppress;
}

/**
 * Apply confirmed OCR word boxes + baseline whole-line sweep + touching-stroke protection
 * directly onto full-res `targetRgba` (w x h).
 */
function applyOcrTextMasking(
  targetRgba: Uint8ClampedArray,
  fullLabA: Float32Array,
  fullLabB: Float32Array,
  bgLabA: Float32Array,
  bgLabB: Float32Array,
  w: number,
  h: number,
  ocrWords: OcrWordBox[],
  axis: 'horizontal' | 'vertical'
): number {
  if (!ocrWords || ocrWords.length === 0) return 0;

  const minDim = Math.min(w, h);
  const maxBoxH = minDim * 0.095;
  const alnumRegex = /[A-Za-z0-9/().:-]+/;
  const strongWordRegex = /[A-Za-z0-9]/;

  interface WordCandidate {
    word: OcrWordBox;
    a1: number;
    a2: number;
    b1: number;
    b2: number;
    thick: number;
    cb: number;
    confirmed: boolean;
  }

  const candidates: WordCandidate[] = [];
  for (const word of ocrWords) {
    const cleaned = word.text.trim();
    if (!alnumRegex.test(cleaned)) continue;
    const bw = word.x2 - word.x1;
    const bh = word.y2 - word.y1;
    const thick = axis === 'horizontal' ? bh : bw;
    if (thick < 6 || thick > maxBoxH) continue;
    // Skip giant multi-loop boxes mistaken as a single huge word
    if (bw > minDim * 0.45 && bh > minDim * 0.18) continue;

    const a1 = axis === 'horizontal' ? word.x1 : word.y1;
    const a2 = axis === 'horizontal' ? word.x2 : word.y2;
    const b1 = axis === 'horizontal' ? word.y1 : word.x1;
    const b2 = axis === 'horizontal' ? word.y2 : word.x2;
    candidates.push({
      word,
      a1,
      a2,
      b1,
      b2,
      thick,
      cb: (b1 + b2) * 0.5,
      confirmed: word.confidence >= 40 && strongWordRegex.test(cleaned),
    });
  }

  if (candidates.length === 0) return 0;

  // Group candidates by baseline so clipped words (conf >= 22) on the same baseline are also confirmed
  candidates.sort((u, v) => u.cb - v.cb);
  const used = new Uint8Array(candidates.length);
  const confirmedBoxes: OcrWordBox[] = [];
  const lineSweeps: { a1: number; a2: number; b1: number; b2: number }[] = [];

  for (let i = 0; i < candidates.length; i++) {
    if (used[i]) continue;
    const band: WordCandidate[] = [candidates[i]];
    used[i] = 1;
    let avgCb = candidates[i].cb;
    let avgH = candidates[i].thick;

    for (let j = i + 1; j < candidates.length; j++) {
      if (used[j]) continue;
      const c = candidates[j];
      const minH = Math.min(avgH, c.thick);
      const hRatio = c.thick / Math.max(avgH, 1);
      const overlap = Math.min(band[0].b2, c.b2) - Math.max(band[0].b1, c.b1);
      if (
        (Math.abs(c.cb - avgCb) <= Math.max(8, minH * 0.55) || overlap >= minH * 0.4) &&
        hRatio >= 0.45 &&
        hRatio <= 2.2
      ) {
        band.push(c);
        used[j] = 1;
        avgCb = (avgCb * (band.length - 1) + c.cb) / band.length;
        avgH = (avgH * (band.length - 1) + c.thick) / band.length;
      } else if (c.cb - avgCb > Math.max(28, avgH * 2.0)) {
        break;
      }
    }

    const hasStrongAnchor = band.some((c) => c.confirmed);
    if (!hasStrongAnchor) continue;

    const bandConfirmed: WordCandidate[] = [];
    for (const c of band) {
      if (c.confirmed || c.word.confidence >= 22) {
        bandConfirmed.push(c);
        confirmedBoxes.push(c.word);
      }
    }

    // Whole-line sweep when 2+ words confirmed on line OR single >= 60 conf word
    const hasHighConfSingle = bandConfirmed.length === 1 && bandConfirmed[0].word.confidence >= 60;
    if (bandConfirmed.length >= 2 || hasHighConfSingle) {
      let la1 = bandConfirmed[0].a1;
      let la2 = bandConfirmed[0].a2;
      let lb1 = bandConfirmed[0].b1;
      let lb2 = bandConfirmed[0].b2;
      for (const c of bandConfirmed) {
        if (c.a1 < la1) la1 = c.a1;
        if (c.a2 > la2) la2 = c.a2;
        if (c.b1 < lb1) lb1 = c.b1;
        if (c.b2 > lb2) lb2 = c.b2;
      }
      const sweepMarginA = Math.max(12, Math.round(avgH * 1.4));
      lineSweeps.push({
        a1: Math.max(0, la1 - sweepMarginA),
        a2: Math.min(axis === 'horizontal' ? w : h, la2 + sweepMarginA),
        b1: Math.max(0, lb1 - 3),
        b2: Math.min(axis === 'horizontal' ? h : w, lb2 + 3),
      });
    }
  }

  if (confirmedBoxes.length === 0) return 0;

  // Estimate main signature tint outside all confirmed word boxes for touching-stroke color separation
  const inWordMask = new Uint8Array(w * h);
  for (const wb of confirmedBoxes) {
    const x1 = Math.max(0, wb.x1 - 4);
    const y1 = Math.max(0, wb.y1 - 4);
    const x2 = Math.min(w, wb.x2 + 4);
    const y2 = Math.min(h, wb.y2 + 4);
    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) {
        inWordMask[y * w + x] = 1;
      }
    }
  }

  let sigDaSum = 0;
  let sigDbSum = 0;
  let sigCount = 0;
  for (let i = 0; i < w * h; i += 2) {
    if (inWordMask[i] === 0 && targetRgba[i * 4 + 3] >= CROP_STRONG_ALPHA) {
      sigDaSum += fullLabA[i] - bgLabA[i];
      sigDbSum += fullLabB[i] - bgLabB[i];
      sigCount++;
    }
  }
  const sigDa = sigCount > 20 ? sigDaSum / sigCount : 0;
  const sigDb = sigCount > 20 ? sigDbSum / sigCount : 0;
  const sigChroma = Math.sqrt(sigDa * sigDa + sigDb * sigDb);
  const hasDistinctPenTint = sigChroma >= 11.0;

  let removedCount = 0;

  // Process each confirmed word box (+4px halo padding)
  for (const wb of confirmedBoxes) {
    const x1 = Math.max(0, wb.x1 - 4);
    const y1 = Math.max(0, wb.y1 - 4);
    const x2 = Math.min(w, wb.x2 + 4);
    const y2 = Math.min(h, wb.y2 + 4);

    // Check if continuous ink enters from outside the padded box perimeter
    let borderInkTouches = 0;
    for (let x = Math.max(0, x1 - 1); x < Math.min(w, x2 + 1); x++) {
      if (y1 > 0 && targetRgba[((y1 - 1) * w + x) * 4 + 3] > 50) borderInkTouches++;
      if (y2 < h && targetRgba[(y2 * w + x) * 4 + 3] > 50) borderInkTouches++;
    }
    for (let y = Math.max(0, y1 - 1); y < Math.min(h, y2 + 1); y++) {
      if (x1 > 0 && targetRgba[(y * w + (x1 - 1)) * 4 + 3] > 50) borderInkTouches++;
      if (x2 < w && targetRgba[(y * w + x2) * 4 + 3] > 50) borderInkTouches++;
    }

    const strokeEnters = borderInkTouches >= 2;

    if (!strokeEnters) {
      for (let y = y1; y < y2; y++) {
        for (let x = x1; x < x2; x++) {
          const idx = (y * w + x) * 4;
          if (targetRgba[idx + 3] > 0) {
            targetRgba[idx + 3] = 0;
            removedCount++;
          }
        }
      }
      continue;
    }

    // Touching/crossing word box
    if (hasDistinctPenTint) {
      for (let y = y1; y < y2; y++) {
        for (let x = x1; x < x2; x++) {
          const pIdx = y * w + x;
          const idx = pIdx * 4;
          if (targetRgba[idx + 3] === 0) continue;
          const pda = fullLabA[pIdx] - bgLabA[pIdx];
          const pdb = fullLabB[pIdx] - bgLabB[pIdx];
          const pChroma = Math.sqrt(pda * pda + pdb * pdb);
          const dot = pda * sigDa + pdb * sigDb;
          const cosSim = pChroma > 1 && sigChroma > 1 ? dot / (pChroma * sigChroma) : 0;
          const isPenColored = pChroma >= sigChroma * 0.45 && cosSim >= 0.55;
          if (!isPenColored) {
            targetRgba[idx + 3] = 0;
            removedCount++;
          }
        }
      }
    } else {
      // Both neutral gray/black: erase dense core word box while preserving outer 3px grazed halo pixels connected to outside
      const innerX1 = Math.min(x2, wb.x1 + 1);
      const innerY1 = Math.min(y2, wb.y1 + 1);
      const innerX2 = Math.max(x1, wb.x2 - 1);
      const innerY2 = Math.max(y1, wb.y2 - 1);
      for (let y = y1; y < y2; y++) {
        for (let x = x1; x < x2; x++) {
          const inCore = x >= innerX1 && x < innerX2 && y >= innerY1 && y < innerY2;
          const idx = (y * w + x) * 4;
          if (inCore && targetRgba[idx + 3] > 0) {
            targetRgba[idx + 3] = 0;
            removedCount++;
          }
        }
      }
    }
  }

  // Whole-line sweep for stray small fragments aligned on confirmed printed baselines (+/-3px)
  for (const sw of lineSweeps) {
    const sx1 = axis === 'horizontal' ? sw.a1 : sw.b1;
    const sy1 = axis === 'horizontal' ? sw.b1 : sw.a1;
    const sx2 = axis === 'horizontal' ? sw.a2 : sw.b2;
    const sy2 = axis === 'horizontal' ? sw.b2 : sw.a2;

    // Only sweep isolated tiny fragments inside the band that don't cross out vertically
    const bandH = sy2 - sy1;
    const bandW = sx2 - sx1;
    if (bandH > minDim * 0.12 && bandW > minDim * 0.12) continue;

    for (let y = sy1; y < sy2; y++) {
      for (let x = sx1; x < sx2; x++) {
        // Check if ink touches far outside the perpendicular band edges (would indicate crossing signature)
        const touchesTopOut = axis === 'horizontal' ? y === sy1 && sy1 > 0 && targetRgba[((sy1 - 1) * w + x) * 4 + 3] > 50 : false;
        const touchesBotOut = axis === 'horizontal' ? y === sy2 - 1 && sy2 < h && targetRgba[(sy2 * w + x) * 4 + 3] > 50 : false;
        if (touchesTopOut || touchesBotOut) continue;

        const idx = (y * w + x) * 4;
        if (targetRgba[idx + 3] > 0) {
          // Sweep small leftover punctuation/dots inside baseline
          const isSmallFragment =
            (axis === 'horizontal' ? sy2 - sy1 : sx2 - sx1) <= minDim * 0.08;
          if (isSmallFragment) {
            // Protect pixels inside a large crossing stroke by checking perpendicular extent
            let hasVerticalSpan = false;
            if (axis === 'horizontal') {
              let span = 0;
              for (let yy = Math.max(0, sy1 - 6); yy < Math.min(h, sy2 + 6); yy++) {
                if (targetRgba[(yy * w + x) * 4 + 3] > 50) span++;
              }
              if (span > (sy2 - sy1) + 6) hasVerticalSpan = true;
            } else {
              let span = 0;
              for (let xx = Math.max(0, sx1 - 6); xx < Math.min(w, sx2 + 6); xx++) {
                if (targetRgba[(y * w + xx) * 4 + 3] > 50) span++;
              }
              if (span > (sx2 - sx1) + 6) hasVerticalSpan = true;
            }
            if (!hasVerticalSpan) {
              targetRgba[idx + 3] = 0;
              removedCount++;
            }
          }
        }
      }
    }
  }

  return removedCount;
}

/** Remove tiny full-res dust specks (`area < 12px`) from the final alpha channel. */
function cleanFullResDustSpecks(rgba: Uint8ClampedArray, w: number, h: number): void {
  const n = w * h;
  const bin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (rgba[i * 4 + 3] >= HARD_ZERO_ALPHA) bin[i] = 1;
    else rgba[i * 4 + 3] = 0;
  }

  const { labels, stats } = connectedComponents8(bin, w, h);
  if (stats.length <= 1) return;

  const keep = new Uint8Array(stats.length);
  const minDim = Math.min(w, h);
  const coreBoxes: ComponentStats[] = [];

  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (stats[lbl].area >= 12) {
      keep[lbl] = 1;
      coreBoxes.push(stats[lbl]);
    }
  }

  // Allow tiny genuine punctuation dots (4-11px) only if right next to a valid stroke
  const dotProx = Math.max(10, Math.round(minDim * 0.015));
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keep[lbl]) continue;
    const st = stats[lbl];
    if (st.area < 4) continue;
    for (const cb of coreBoxes) {
      if (st.x2 >= cb.x1 - dotProx && st.x1 <= cb.x2 + dotProx && st.y2 >= cb.y1 - dotProx && st.y1 <= cb.y2 + dotProx) {
        keep[lbl] = 1;
        break;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const lbl = labels[i];
    if (lbl === 0 || !keep[lbl]) {
      rgba[i * 4 + 3] = 0;
    }
  }
}

interface CleanInkResult {
  preTextRgba: Uint8ClampedArray;
  postTextRgba: Uint8ClampedArray;
}

function isolatePureSignature(
  rawRgba: Uint8ClampedArray,
  fullLabA: Float32Array,
  fullLabB: Float32Array,
  bgLabA: Float32Array,
  bgLabB: Float32Array,
  w: number,
  h: number,
  skipBorderFilter: boolean,
  removeText: boolean,
  ocrWords: OcrWordBox[] | null | undefined
): CleanInkResult {
  const preTextRgba = new Uint8ClampedArray(rawRgba);
  const postTextRgba = new Uint8ClampedArray(rawRgba);

  const n = w * h;
  const maxDim = Math.max(w, h);
  const workScale = maxDim > 1100 ? 1100 / maxDim : 1;
  const cw = workScale < 1 ? Math.max(16, Math.round(w * workScale)) : w;
  const ch = workScale < 1 ? Math.max(16, Math.round(h * workScale)) : h;
  const cn = cw * ch;

  const binary = new Uint8Array(cn);
  if (workScale < 1) {
    const rx = w / cw;
    const ry = h / ch;
    for (let y = 0; y < ch; y++) {
      const sy = Math.min(h - 1, Math.floor((y + 0.5) * ry));
      for (let x = 0; x < cw; x++) {
        const sx = Math.min(w - 1, Math.floor((x + 0.5) * rx));
        if (rawRgba[(sy * w + sx) * 4 + 3] >= HARD_ZERO_ALPHA) binary[y * cw + x] = 1;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      if (rawRgba[i * 4 + 3] >= HARD_ZERO_ALPHA) binary[i] = 1;
    }
  }

  // Stage 1: Border clutter, dust specks, and morphological straight table-line stripping
  const binaryBeforeLines = new Uint8Array(binary);
  if (removeText) {
    stripMorphologicalStraightLines(binary, cw, ch);
  }

  const { labels, stats } = connectedComponents8(binary, cw, ch);
  if (stats.length <= 1) {
    return { preTextRgba, postTextRgba };
  }

  const cMinDim = Math.min(cw, ch);
  const minSpeckArea = Math.max(12, Math.floor(cn * 0.000025));
  const edgeTol = Math.max(3, Math.floor(cMinDim * 0.01));
  const narrowX = Math.floor(cw * 0.08);
  const narrowY = Math.floor(ch * 0.08);
  const wideX = Math.floor(cw * 0.25);
  const wideY = Math.floor(ch * 0.25);

  const keepStage1 = new Uint8Array(stats.length);
  const coreBoxes: ComponentStats[] = [];

  for (let lbl = 1; lbl < stats.length; lbl++) {
    const st = stats[lbl];
    const tLeft = st.x1 <= edgeTol;
    const tRight = st.x2 >= cw - edgeTol;
    const tTop = st.y1 <= edgeTol;
    const tBottom = st.y2 >= ch - edgeTol;

    if (!skipBorderFilter && (tLeft || tRight || tTop || tBottom)) {
      const isEdgeStrip =
        (tLeft && st.x2 <= narrowX) ||
        (tRight && st.x1 >= cw - narrowX) ||
        (tTop && st.y2 <= narrowY) ||
        (tBottom && st.y1 >= ch - narrowY);

      const isEdgeMat =
        (tTop && st.y2 <= wideY && st.bw > cw * 0.35) ||
        (tBottom && st.y1 >= ch - wideY && st.bw > cw * 0.35) ||
        (tLeft && st.x2 <= wideX && st.bh > ch * 0.35) ||
        (tRight && st.x1 >= cw - wideX && st.bh > ch * 0.35);

      const isSolidEdgeBlock =
        (st.density > 0.42 && st.area > cn * 0.015) ||
        ((tTop || tBottom) && (tLeft || tRight) && st.area > cn * 0.005);

      if (isEdgeStrip || isEdgeMat || isSolidEdgeBlock) continue;
    }

    if (st.area >= minSpeckArea) {
      keepStage1[lbl] = 1;
      coreBoxes.push(st);
    }
  }

  const prox = Math.max(12, Math.floor(cMinDim * 0.025));
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keepStage1[lbl]) continue;
    const st = stats[lbl];
    if (st.area < 4) continue;
    if (
      !skipBorderFilter &&
      (st.x1 <= edgeTol || st.y1 <= edgeTol || st.x2 >= cw - edgeTol || st.y2 >= ch - edgeTol)
    ) {
      continue;
    }
    for (const cb of coreBoxes) {
      if (st.x2 >= cb.x1 - prox && st.x1 <= cb.x2 + prox && st.y2 >= cb.y1 - prox && st.y1 <= cb.y2 + prox) {
        keepStage1[lbl] = 1;
        break;
      }
    }
  }

  let anyKept = false;
  for (let lbl = 1; lbl < stats.length; lbl++) {
    if (keepStage1[lbl]) {
      anyKept = true;
      break;
    }
  }
  if (!anyKept) {
    let bestLbl = 1;
    for (let lbl = 2; lbl < stats.length; lbl++) {
      if (stats[lbl].area > stats[bestLbl].area) bestLbl = lbl;
    }
    keepStage1[bestLbl] = 1;
  }

  const applyKeepMask = (targetRgba: Uint8ClampedArray, keepLabels: Uint8Array, refBinary?: Uint8Array) => {
    if (workScale === 1) {
      for (let i = 0; i < n; i++) {
        if (refBinary && refBinary[i] === 0) {
          targetRgba[i * 4 + 3] = 0;
          continue;
        }
        const lbl = labels[i];
        if (lbl === 0 || !keepLabels[lbl]) targetRgba[i * 4 + 3] = 0;
      }
      return;
    }
    const rx = cw / w;
    const ry = ch / h;
    for (let y = 0; y < h; y++) {
      const wy = Math.min(ch - 1, Math.floor((y + 0.5) * ry));
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        if (targetRgba[idx + 3] === 0) continue;
        const wx = Math.min(cw - 1, Math.floor((x + 0.5) * rx));
        const wIdx = wy * cw + wx;
        if (refBinary && refBinary[wIdx] === 0) {
          targetRgba[idx + 3] = 0;
          continue;
        }
        let lbl = labels[wIdx];
        if (lbl === 0) {
          for (let dy = -1; dy <= 1 && lbl === 0; dy++) {
            const ny = wy + dy;
            if (ny < 0 || ny >= ch) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = wx + dx;
              if (nx < 0 || nx >= cw) continue;
              const nl = labels[ny * cw + nx];
              if (nl > 0) {
                lbl = nl;
                break;
              }
            }
          }
        }
        if (lbl > 0 && !keepLabels[lbl]) {
          targetRgba[idx + 3] = 0;
        }
      }
    }
  };

  // Pre-text Restore source keeps borders/dust cleaned, before line/OCR text removal
  applyKeepMask(preTextRgba, keepStage1);
  // Restore morphological line pixels in `preTextRgba` if any were present in rawRgba
  if (workScale === 1 && removeText) {
    for (let i = 0; i < n; i++) {
      if (binaryBeforeLines[i] && !binary[i]) preTextRgba[i * 4 + 3] = rawRgba[i * 4 + 3];
    }
  }

  // Stage 2: PCA straight-line stripping + heuristic text bands + OCR word masking
  const keepFinal = new Uint8Array(keepStage1);
  const axis = detectDominantTextAxis(stats, keepStage1, cw, ch);

  if (removeText) {
    const suppressPrimary = classifyFormLinesAndTextBands(stats, keepStage1, cw, ch, axis);
    const otherAxis = axis === 'horizontal' ? 'vertical' : 'horizontal';
    const suppressOther = classifyFormLinesAndTextBands(stats, keepStage1, cw, ch, otherAxis);

    let totalBefore = 0;
    let totalRemoved = 0;
    for (let lbl = 1; lbl < stats.length; lbl++) {
      if (!keepStage1[lbl]) continue;
      totalBefore += stats[lbl].area;
      if (suppressPrimary[lbl] || suppressOther[lbl]) totalRemoved += stats[lbl].area;
    }

    if (totalBefore > 0 && totalRemoved <= totalBefore * 0.78) {
      for (let lbl = 1; lbl < stats.length; lbl++) {
        if (suppressPrimary[lbl] || suppressOther[lbl]) keepFinal[lbl] = 0;
      }
    }
  }

  applyKeepMask(postTextRgba, keepFinal, binary);

  // Apply OCR word & whole-line masking directly on full-res `postTextRgba` with blank-protection check
  if (removeText && ocrWords && ocrWords.length > 0) {
    const backup = new Uint8ClampedArray(postTextRgba);
    let inkBeforeOcr = 0;
    for (let i = 3; i < postTextRgba.length; i += 4) {
      if (postTextRgba[i] >= HARD_ZERO_ALPHA) inkBeforeOcr++;
    }
    const removedByOcr = applyOcrTextMasking(
      postTextRgba,
      fullLabA,
      fullLabB,
      bgLabA,
      bgLabB,
      w,
      h,
      ocrWords,
      axis
    );
    if (inkBeforeOcr > 0 && removedByOcr > inkBeforeOcr * 0.80) {
      // Blank-protection fallback if OCR mistakenly masked a letter-like signature
      postTextRgba.set(backup);
    }
  }

  // Stage 3: 2D Complexity-Based Dominant Signature Cluster Selection on surviving pixels
  const postBin = new Uint8Array(cn);
  if (workScale < 1) {
    const rx = w / cw;
    const ry = h / ch;
    for (let y = 0; y < ch; y++) {
      const sy = Math.min(h - 1, Math.floor((y + 0.5) * ry));
      for (let x = 0; x < cw; x++) {
        const sx = Math.min(w - 1, Math.floor((x + 0.5) * rx));
        if (postTextRgba[(sy * w + sx) * 4 + 3] >= HARD_ZERO_ALPHA) postBin[y * cw + x] = 1;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      if (postTextRgba[i * 4 + 3] >= HARD_ZERO_ALPHA) postBin[i] = 1;
    }
  }

  // Re-label surviving components cleanly after OCR split any touching words
  const { labels: pLabels, stats: pStats } = connectedComponents8(postBin, cw, ch);
  if (pStats.length > 1) {
    const rCluster = Math.max(10, Math.round(cMinDim * 0.032));
    const stageFloat = new Float32Array(cn);
    for (let i = 0; i < cn; i++) stageFloat[i] = postBin[i];
    const dilatedF = morphExtrema2D(stageFloat, cw, ch, rCluster, true);
    const dilated = new Uint8Array(cn);
    for (let i = 0; i < cn; i++) {
      if (dilatedF[i] > 0.5) dilated[i] = 1;
    }

    const { labels: cLabels, stats: cStats } = connectedComponents8(dilated, cw, ch);
    if (cStats.length > 2) {
      const inkMass = new Int32Array(cStats.length);
      const maxCcArea = new Int32Array(cStats.length);
      const compToCluster = new Int32Array(pStats.length);

      for (let i = 0; i < cn; i++) {
        if (postBin[i] && cLabels[i] > 0) {
          const cl = cLabels[i];
          inkMass[cl]++;
          compToCluster[pLabels[i]] = cl;
        }
      }
      for (let lbl = 1; lbl < pStats.length; lbl++) {
        const cl = compToCluster[lbl];
        if (cl > 0 && pStats[lbl].area > maxCcArea[cl]) {
          maxCcArea[cl] = pStats[lbl].area;
        }
      }

      const halfDiag = Math.max(1, Math.hypot(cw * 0.5, ch * 0.5));
      let primaryCl = 1;
      let bestScore = -1;
      let totalInk = 0;

      for (let cl = 1; cl < cStats.length; cl++) {
        totalInk += inkMass[cl];
        const box = cStats[cl];
        const boxArea2D = box.bw * box.bh;
        const aspect2D = Math.min(box.bw, box.bh) / Math.max(box.bw, box.bh, 1);
        const pcaRatio = box.minorStd / Math.max(box.majorStd, 1);
        // 2D complexity factor strongly penalizes 1D lines & rewards multi-directional signature loops
        const complexity = 0.2 + 2.5 * Math.min(0.6, aspect2D) + 1.5 * Math.min(0.5, pcaRatio);
        const distCenter = Math.hypot(box.cx - cw * 0.5, box.cy - ch * 0.5);
        const centrality = 1.0 - 0.35 * (distCenter / halfDiag);

        const rawScore = (boxArea2D * complexity * 0.015 + inkMass[cl] * 0.8 + maxCcArea[cl] * 1.2) * centrality;
        if (rawScore > bestScore) {
          bestScore = rawScore;
          primaryCl = cl;
        }
      }

      const primaryMass = Math.max(inkMass[primaryCl], 1);
      const primaryMaxCc = maxCcArea[primaryCl];
      const pBox = cStats[primaryCl];
      const coreH = Math.max(pBox.bh, 1);

      const isStampLike = primaryMaxCc < 2000 && primaryMaxCc < 0.15 * Math.max(totalInk, 1);
      // Tight companion proximity <= 0.18 * coreHeight (or wider for stamps / when removeText=false)
      const companionProx = !removeText
        ? Math.max(24, Math.round(cMinDim * 0.22))
        : isStampLike
          ? Math.max(28, Math.round(cMinDim * 0.16))
          : Math.max(12, Math.min(Math.round(cMinDim * 0.12), Math.round(0.18 * Math.max(coreH, pBox.bw * 0.5))));

      const clusterKeep = new Uint8Array(cStats.length);
      clusterKeep[primaryCl] = 1;

      for (let cl = 1; cl < cStats.length; cl++) {
        if (cl === primaryCl) continue;
        const cBox = cStats[cl];
        const dx = Math.max(0, Math.max(pBox.x1 - cBox.x2, cBox.x1 - pBox.x2));
        const dy = Math.max(0, Math.max(pBox.y1 - cBox.y2, cBox.y1 - pBox.y2));
        const dist = Math.hypot(dx, dy);
        if (dist > companionProx) continue;

        if (!removeText || isStampLike) {
          if (inkMass[cl] >= primaryMass * 0.05 || maxCcArea[cl] >= primaryMaxCc * 0.25) {
            clusterKeep[cl] = 1;
          }
        } else {
          const continuity = maxCcArea[cl] / Math.max(inkMass[cl], 1);
          const isCompanionStroke = continuity >= 0.45 && inkMass[cl] >= primaryMass * 0.08;
          const isNearbyDot = inkMass[cl] <= 600 && dist <= Math.max(12, Math.round(coreH * 0.18));
          if (isCompanionStroke || isNearbyDot) {
            clusterKeep[cl] = 1;
          }
        }
      }

      const keepPost = new Uint8Array(pStats.length);
      for (let lbl = 1; lbl < pStats.length; lbl++) {
        const cl = compToCluster[lbl];
        if (cl > 0 && clusterKeep[cl]) keepPost[lbl] = 1;
      }

      // Apply cluster keep to `postTextRgba`
      if (workScale === 1) {
        for (let i = 0; i < n; i++) {
          const lbl = pLabels[i];
          if (lbl === 0 || !keepPost[lbl]) postTextRgba[i * 4 + 3] = 0;
        }
      } else {
        const rx = cw / w;
        const ry = ch / h;
        for (let y = 0; y < h; y++) {
          const wy = Math.min(ch - 1, Math.floor((y + 0.5) * ry));
          for (let x = 0; x < w; x++) {
            const idx = (y * w + x) * 4;
            if (postTextRgba[idx + 3] === 0) continue;
            const wx = Math.min(cw - 1, Math.floor((x + 0.5) * rx));
            let lbl = pLabels[wy * cw + wx];
            if (lbl === 0) {
              for (let dy = -1; dy <= 1 && lbl === 0; dy++) {
                const ny = wy + dy;
                if (ny < 0 || ny >= ch) continue;
                for (let dx = -1; dx <= 1; dx++) {
                  const nx = wx + dx;
                  if (nx < 0 || nx >= cw) continue;
                  const nl = pLabels[ny * cw + nx];
                  if (nl > 0) {
                    lbl = nl;
                    break;
                  }
                }
              }
            }
            if (lbl > 0 && !keepPost[lbl]) postTextRgba[idx + 3] = 0;
          }
        }
      }
    }
  }

  cleanFullResDustSpecks(postTextRgba, w, h);
  return { preTextRgba, postTextRgba };
}

function findForegroundBbox(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  minAlpha: number = CROP_STRONG_ALPHA
): { x1: number; y1: number; x2: number; y2: number } | null {
  let x1 = w;
  let y1 = h;
  let x2 = -1;
  let y2 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (rgba[(row + x) * 4 + 3] >= minAlpha) {
        if (x < x1) x1 = x;
        if (x > x2) x2 = x;
        if (y < y1) y1 = y;
        if (y > y2) y2 = y;
      }
    }
  }
  if (x2 < x1 || y2 < y1) {
    if (minAlpha > HARD_ZERO_ALPHA) {
      return findForegroundBbox(rgba, w, h, HARD_ZERO_ALPHA);
    }
    return null;
  }
  return { x1, y1, x2: x2 + 1, y2: y2 + 1 };
}

function computeBackgroundMaps(workRgba: Uint8ClampedArray, w: number, h: number) {
  const n = w * h;
  const minDim = Math.min(w, h);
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

  return { bgL, bgA, bgB, bgR, bgG, bgBl, fullL, fullA, fullB };
}

/**
 * Prepare an illumination-normalized grayscale image + upright reading orientation
 * so client-side OCR (tesseract.js) reads cleanly even on dim, warm, or sideways photos.
 */
export function prepareOcrInput(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  preRotate: number,
  cropBox?: NormalizedCropBox | null
): OcrPrepResult {
  let workRgba = srcRgba;
  let w = srcWidth;
  let h = srcHeight;

  if (preRotate && preRotate % 360 !== 0) {
    const rot = rotateRgbaExact(workRgba, w, h, preRotate);
    workRgba = rot.rgba;
    w = rot.width;
    h = rot.height;
  }
  if (cropBox) {
    const sliced = sliceRgba(workRgba, w, h, cropBox);
    workRgba = sliced.rgba;
    w = sliced.width;
    h = sliced.height;
  }

  const n = w * h;
  const { bgL, bgR, bgG, bgBl, fullL } = computeBackgroundMaps(workRgba, w, h);

  const normGray = new Uint8ClampedArray(n);
  const bin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const idx = i * 4;
    const nr = Math.min(255, (workRgba[idx] / Math.max(bgR[i], 1)) * 255);
    const ng = Math.min(255, (workRgba[idx + 1] / Math.max(bgG[i], 1)) * 255);
    const nb = Math.min(255, (workRgba[idx + 2] / Math.max(bgBl[i], 1)) * 255);
    const minCh = Math.min(nr, ng, nb);
    const nl = Math.min(255, (fullL[i] / Math.max(bgL[i], 1)) * 255);
    const val = Math.max(0, Math.min(255, Math.round(0.6 * nl + 0.4 * minCh)));
    normGray[i] = val;
    if (val < 210) bin[i] = 1;
  }

  // Quick downscaled text-axis orientation check
  const maxDim = Math.max(w, h);
  const scale = maxDim > 640 ? 640 / maxDim : 1;
  const cw = scale < 1 ? Math.max(16, Math.round(w * scale)) : w;
  const ch = scale < 1 ? Math.max(16, Math.round(h * scale)) : h;
  let cBin = bin;
  if (scale < 1) {
    cBin = new Uint8Array(cw * ch);
    const rx = w / cw;
    const ry = h / ch;
    for (let y = 0; y < ch; y++) {
      const sy = Math.min(h - 1, Math.floor((y + 0.5) * ry));
      for (let x = 0; x < cw; x++) {
        const sx = Math.min(w - 1, Math.floor((x + 0.5) * rx));
        cBin[y * cw + x] = bin[sy * w + sx];
      }
    }
  }
  const { stats } = connectedComponents8(cBin, cw, ch);
  const keep = new Uint8Array(stats.length).fill(1);
  const axis = detectDominantTextAxis(stats, keep, cw, ch);

  return {
    normGray,
    width: w,
    height: h,
    rotate90CcwForOcr: axis === 'vertical',
  };
}

function extractBackgroundAndCleanInk(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  options: ProcessOptions
): {
  preTextRgba: Uint8ClampedArray;
  postTextRgba: Uint8ClampedArray;
  w: number;
  h: number;
  lowThresh: number;
} {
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
  const { bgL, bgA, bgB, bgR, bgG, bgBl, fullL, fullA, fullB } = computeBackgroundMaps(workRgba, w, h);

  // Independent Luminance & Chromatic residual maps
  const dLMap = new Float32Array(n);
  const dCMap = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    dLMap[i] = bgL[i] > fullL[i] ? bgL[i] - fullL[i] : 0;
    const da = fullA[i] - bgA[i];
    const db = fullB[i] - bgB[i];
    dCMap[i] = Math.sqrt(da * da + db * db);
  }

  const inset = options.cropBox ? 0.02 : 0.05;
  const statsL = sampleRobustStats(dLMap, w, h, inset, 2.0);
  const statsC = sampleRobustStats(dCMap, w, h, inset, 1.8);

  const lowL = Math.max(3.5, Math.max(11.0, statsL.med + 4.2 * statsL.sigma, statsL.p80 + 6.0) - options.sensitivity * 0.6);
  const rampL = Math.max(16.0, Math.min(36.0, (statsL.p99 - lowL) * 0.28));

  const lowC = Math.max(4.0, Math.max(9.5, statsC.med + 4.5 * statsC.sigma, statsC.p80 + 5.5) - options.sensitivity * 0.45);
  const rampC = Math.max(12.0, Math.min(30.0, (statsC.p99 - lowC) * 0.30));

  const outRgba = new Uint8ClampedArray(n * 4);
  const isBlack = options.inkMode === 'black';

  for (let i = 0; i < n; i++) {
    const lumAlpha = Math.max(0, Math.min(1, (dLMap[i] - lowL) / rampL));
    const chromaAlpha = Math.max(0, Math.min(1, (dCMap[i] - lowC) / rampC));
    const alphaF = Math.max(lumAlpha, chromaAlpha);

    const idx = i * 4;
    let alphaU8 = Math.round(alphaF * 255);
    // Hard-zero faint background fog and JPEG haze
    if (alphaU8 < HARD_ZERO_ALPHA) {
      outRgba[idx + 3] = 0;
      continue;
    }
    outRgba[idx + 3] = alphaU8;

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

  const { preTextRgba, postTextRgba } = isolatePureSignature(
    outRgba,
    fullL ? fullA : new Float32Array(n),
    fullB,
    bgA,
    bgB,
    w,
    h,
    Boolean(options.skipBorderFilter || options.cropBox),
    options.removeText !== false,
    options.ocrWords
  );

  return { preTextRgba, postTextRgba, w, h, lowThresh: lowL };
}

export function processSignatureBuffer(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  options: ProcessOptions
): ProcessResult {
  const { preTextRgba, postTextRgba, w, h, lowThresh } = extractBackgroundAndCleanInk(
    srcRgba,
    srcWidth,
    srcHeight,
    options
  );
  const n = w * h;

  let autoRotated = false;
  const bbox0 = findForegroundBbox(postTextRgba, w, h, CROP_STRONG_ALPHA);
  if (bbox0) {
    const bw = bbox0.x2 - bbox0.x1;
    const bh = bbox0.y2 - bbox0.y1;
    if (bh > bw * 1.25) {
      autoRotated = true;
    }
  }

  const totalRotate = ((autoRotated ? 90 : 0) + (options.manualRotate || 0)) % 360;

  const useAutoRetrim = options.autoRetrim !== false;
  let preErasedBbox: { x1: number; y1: number; x2: number; y2: number } | null = null;
  if (!useAutoRetrim) {
    const preRot =
      totalRotate !== 0
        ? rotateRgbaExact(postTextRgba, w, h, totalRotate)
        : { rgba: postTextRgba, width: w, height: h };
    preErasedBbox = findForegroundBbox(preRot.rgba, preRot.width, preRot.height, CROP_STRONG_ALPHA);
  }

  const merged = new Uint8ClampedArray(postTextRgba);
  const hasValidMask =
    options.eraseMask &&
    options.eraseMaskWidth === w &&
    options.eraseMaskHeight === h &&
    options.eraseMask.length === n;

  if (hasValidMask && options.eraseMask) {
    const mask = options.eraseMask;
    for (let i = 0; i < n; i++) {
      const m = mask[i];
      if (m === MASK_NEUTRAL) continue;
      const idx = i * 4;
      if (m < MASK_NEUTRAL) {
        const factor = m / MASK_NEUTRAL;
        merged[idx + 3] = Math.round(merged[idx + 3] * factor);
      } else {
        const blend = (m - MASK_NEUTRAL) / (255 - MASK_NEUTRAL);
        if (blend >= 0.99 || merged[idx + 3] === 0) {
          merged[idx] = preTextRgba[idx];
          merged[idx + 1] = preTextRgba[idx + 1];
          merged[idx + 2] = preTextRgba[idx + 2];
          merged[idx + 3] = Math.max(merged[idx + 3], Math.round(preTextRgba[idx + 3] * blend));
        } else {
          merged[idx + 3] = Math.max(merged[idx + 3], Math.round(preTextRgba[idx + 3] * blend));
        }
      }
    }
  }

  let curRgba: Uint8ClampedArray = merged;
  let curW = w;
  let curH = h;
  if (totalRotate !== 0) {
    const rot = rotateRgbaExact(curRgba, curW, curH, totalRotate);
    curRgba = rot.rgba;
    curW = rot.width;
    curH = rot.height;
  }

  const finalBbox = useAutoRetrim
    ? findForegroundBbox(curRgba, curW, curH, CROP_STRONG_ALPHA)
    : (preErasedBbox ?? findForegroundBbox(curRgba, curW, curH, CROP_STRONG_ALPHA));

  if (!finalBbox) {
    const emptySize = MIN_PADDING_PX * 2;
    return {
      rgba: new Uint8ClampedArray(emptySize * emptySize * 4),
      width: emptySize,
      height: emptySize,
      autoRotated,
      autoCutoff: Math.round(lowThresh * 10) / 10,
      baseWidth: w,
      baseHeight: h,
      totalRotate,
      cropOffsetX: 0,
      cropOffsetY: 0,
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
    baseWidth: w,
    baseHeight: h,
    totalRotate,
    cropOffsetX: finalBbox.x1 - pad,
    cropOffsetY: finalBbox.y1 - pad,
  };
}

export function rotateMaskExact(
  mask: Uint8Array,
  w: number,
  h: number,
  ccwDegrees: number
): { mask: Uint8Array; width: number; height: number } {
  const deg = ((ccwDegrees % 360) + 360) % 360;
  if (deg === 0) return { mask, width: w, height: h };

  if (deg === 180) {
    const out = new Uint8Array(mask.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        out[(h - 1 - y) * w + (w - 1 - x)] = mask[y * w + x];
      }
    }
    return { mask: out, width: w, height: h };
  }

  const nw = h;
  const nh = w;
  const out = new Uint8Array(nw * nh);
  if (deg === 90) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        out[(w - 1 - x) * nw + y] = mask[y * w + x];
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        out[x * nw + (h - 1 - y)] = mask[y * w + x];
      }
    }
  }
  return { mask: out, width: nw, height: nh };
}

export function buildEraseModalSeed(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  options: ProcessOptions
): EraseModalSeed {
  const { preTextRgba, postTextRgba, w, h } = extractBackgroundAndCleanInk(
    srcRgba,
    srcWidth,
    srcHeight,
    options
  );
  const n = w * h;

  let autoRotated = false;
  const bbox0 = findForegroundBbox(postTextRgba, w, h, CROP_STRONG_ALPHA);
  if (bbox0 && bbox0.y2 - bbox0.y1 > (bbox0.x2 - bbox0.x1) * 1.25) {
    autoRotated = true;
  }
  const totalRotate = ((autoRotated ? 90 : 0) + (options.manualRotate || 0)) % 360;

  const rotPreText =
    totalRotate !== 0
      ? rotateRgbaExact(preTextRgba, w, h, totalRotate)
      : { rgba: preTextRgba, width: w, height: h };
  const rotPostText =
    totalRotate !== 0
      ? rotateRgbaExact(postTextRgba, w, h, totalRotate)
      : { rgba: postTextRgba, width: w, height: h };

  const sigBbox =
    findForegroundBbox(rotPostText.rgba, rotPostText.width, rotPostText.height, CROP_STRONG_ALPHA) ??
    findForegroundBbox(rotPreText.rgba, rotPreText.width, rotPreText.height, CROP_STRONG_ALPHA) ?? {
      x1: 0,
      y1: 0,
      x2: rotPreText.width,
      y2: rotPreText.height,
    };

  const sigW = sigBbox.x2 - sigBbox.x1;
  const sigH = sigBbox.y2 - sigBbox.y1;
  const padRatio = PADDING_MAP[options.paddingPreset];
  const basePad = Math.max(MIN_PADDING_PX, Math.round(Math.max(sigW, sigH) * padRatio));
  const extraContext = Math.max(basePad, Math.round(Math.max(sigW, sigH) * 0.25));

  const mx1 = Math.max(0, sigBbox.x1 - extraContext);
  const my1 = Math.max(0, sigBbox.y1 - extraContext);
  const mx2 = Math.min(rotPreText.width, sigBbox.x2 + extraContext);
  const my2 = Math.min(rotPreText.height, sigBbox.y2 + extraContext);

  const modalW = Math.max(1, mx2 - mx1);
  const modalH = Math.max(1, my2 - my1);
  const ox = mx1;
  const oy = my1;

  const preErasedRgba = new Uint8ClampedArray(modalW * modalH * 4);
  for (let my = 0; my < modalH; my++) {
    const srcStart = ((oy + my) * rotPreText.width + ox) * 4;
    preErasedRgba.set(rotPreText.rgba.subarray(srcStart, srcStart + modalW * 4), my * modalW * 4);
  }

  const baseMask =
    options.eraseMask &&
    options.eraseMaskWidth === w &&
    options.eraseMaskHeight === h &&
    options.eraseMask.length === n
      ? options.eraseMask
      : new Uint8Array(n).fill(MASK_NEUTRAL);

  const rotMask = rotateMaskExact(baseMask, w, h, totalRotate);

  const maskAlpha = new Uint8Array(modalW * modalH);
  const autoModalAlpha = new Uint8Array(modalW * modalH);

  for (let my = 0; my < modalH; my++) {
    const ry = my + oy;
    for (let mx = 0; mx < modalW; mx++) {
      const rx = mx + ox;
      const rIdx = ry * rotPreText.width + rx;
      const mIdx = my * modalW + mx;

      const preA = rotPreText.rgba[rIdx * 4 + 3];
      const postA = rotPostText.rgba[rIdx * 4 + 3];
      const isSuppressedByAuto = preA >= HARD_ZERO_ALPHA && postA === 0;
      const autoVal = isSuppressedByAuto ? 0 : 255;
      autoModalAlpha[mIdx] = autoVal;

      const m = rotMask.mask[rIdx];
      if (m === MASK_NEUTRAL) {
        maskAlpha[mIdx] = autoVal;
      } else if (m < MASK_NEUTRAL) {
        maskAlpha[mIdx] = Math.round((m / MASK_NEUTRAL) * 255);
      } else {
        maskAlpha[mIdx] = 255;
      }
    }
  }

  return {
    preErasedRgba,
    maskAlpha,
    initialModalAlpha: new Uint8Array(maskAlpha),
    autoModalAlpha,
    modalWidth: modalW,
    modalHeight: modalH,
    baseWidth: w,
    baseHeight: h,
    rotatedBaseWidth: rotMask.width,
    rotatedBaseHeight: rotMask.height,
    totalRotate,
    cropOffsetX: ox,
    cropOffsetY: oy,
    baseMaskRotated: rotMask.mask,
  };
}

export function commitModalMaskToCanonical(
  modalMaskAlpha: Uint8Array,
  seed: EraseModalSeed
): Uint8Array {
  const {
    modalWidth,
    modalHeight,
    rotatedBaseWidth,
    rotatedBaseHeight,
    cropOffsetX,
    cropOffsetY,
    totalRotate,
    initialModalAlpha,
    autoModalAlpha,
  } = seed;
  const mergedRot = new Uint8Array(seed.baseMaskRotated);

  for (let my = 0; my < modalHeight; my++) {
    const ry = my + cropOffsetY;
    if (ry < 0 || ry >= rotatedBaseHeight) continue;
    for (let mx = 0; mx < modalWidth; mx++) {
      const rx = mx + cropOffsetX;
      if (rx < 0 || rx >= rotatedBaseWidth) continue;
      const mIdx = my * modalWidth + mx;
      const cur = modalMaskAlpha[mIdx];
      const init = initialModalAlpha[mIdx];
      if (cur === init) continue;

      const rIdx = ry * rotatedBaseWidth + rx;
      if (cur === autoModalAlpha[mIdx]) {
        mergedRot[rIdx] = MASK_NEUTRAL;
      } else if (cur < autoModalAlpha[mIdx]) {
        mergedRot[rIdx] = Math.min(MASK_NEUTRAL - 1, Math.round((cur / 255) * MASK_NEUTRAL));
      } else {
        mergedRot[rIdx] = 255;
      }
    }
  }

  const invDeg = (360 - (totalRotate % 360)) % 360;
  return rotateMaskExact(mergedRot, rotatedBaseWidth, rotatedBaseHeight, invDeg).mask;
}

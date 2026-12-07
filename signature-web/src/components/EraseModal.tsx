import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Eraser,
  Paintbrush,
  Hand,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Undo2,
  Redo2,
  RefreshCw,
  X,
  Check,
  Loader2,
} from 'lucide-react';
import {
  commitModalMaskToCanonical,
  MASK_NEUTRAL,
  type EraseModalSeed,
  type InkMode,
  type PaddingPreset,
} from '../engine/coreAlgorithm';
import { signatureRunner } from '../engine/imageLoader';
import type { SignatureItem } from '../types';

interface EraseModalProps {
  item: SignatureItem;
  inkMode: InkMode;
  paddingPreset: PaddingPreset;
  removeText: boolean;
  onClose: () => void;
  onApply: (
    itemId: string,
    eraseMask: Uint8Array | null,
    baseWidth: number,
    baseHeight: number,
    autoRetrim: boolean
  ) => void;
}

type BrushTool = 'erase' | 'restore';

const MAX_HISTORY = 30;
const MIN_BRUSH = 4;
const MAX_BRUSH = 100;
const MIN_ZOOM = 0.2;
const MAX_ZOOM = 8;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function maskArrayToImageData(alpha: Uint8Array, w: number, h: number): ImageData {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < alpha.length; i++) {
    const idx = i * 4;
    buf[idx] = 255;
    buf[idx + 1] = 255;
    buf[idx + 2] = 255;
    buf[idx + 3] = alpha[i];
  }
  return new ImageData(buf, w, h);
}

function extractMaskAlpha(imgData: ImageData): Uint8Array {
  const { data, width, height } = imgData;
  const out = new Uint8Array(width * height);
  for (let i = 0; i < out.length; i++) {
    out[i] = data[i * 4 + 3];
  }
  return out;
}

export const EraseModal: React.FC<EraseModalProps> = ({
  item,
  inkMode,
  paddingPreset,
  removeText,
  onClose,
  onApply,
}) => {
  const [seed, setSeed] = useState<EraseModalSeed | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [tool, setTool] = useState<BrushTool>('erase');
  const [brushSize, setBrushSize] = useState<number>(24);
  const [panMode, setPanMode] = useState<boolean>(false);
  const [spaceHeld, setSpaceHeld] = useState<boolean>(false);
  const [autoRetrim, setAutoRetrim] = useState<boolean>(item.autoRetrim);

  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number; visible: boolean }>({
    x: 0,
    y: 0,
    visible: false,
  });

  const [historyState, setHistoryState] = useState<{ index: number; length: number }>({
    index: 0,
    length: 1,
  });

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const preCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const historyRef = useRef<Uint8Array[]>([]);
  const historyIdxRef = useRef<number>(0);

  const strokeRef = useRef<{
    active: boolean;
    mode: 'draw' | 'pan';
    lastCanvasX: number;
    lastCanvasY: number;
    panStartX: number;
    panStartY: number;
    panOriginX: number;
    panOriginY: number;
  }>({
    active: false,
    mode: 'draw',
    lastCanvasX: 0,
    lastCanvasY: 0,
    panStartX: 0,
    panStartY: 0,
    panOriginX: 0,
    panOriginY: 0,
  });

  const isPanningActive = panMode || spaceHeld;

  // Build pre-erased seed in worker so UI stays responsive
  useEffect(() => {
    let cancelled = false;
    setSeed(null);
    setLoadError(null);

    signatureRunner
      .buildEraseSeed(item.id, item.srcRgba, item.srcWidth, item.srcHeight, {
        sensitivity: item.sensitivity,
        inkMode,
        paddingPreset,
        manualRotate: item.manualRotate,
        preRotate: item.preRotate,
        cropBox: item.cropBox,
        removeText: item.removeTextOverride ?? removeText,
        ocrWords: item.ocrWords,
        eraseMask: item.eraseMask,
        eraseMaskWidth: item.eraseMaskWidth,
        eraseMaskHeight: item.eraseMaskHeight,
      })
      .then((res) => {
        if (!cancelled) setSeed(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Failed to prepare editor');
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    item.id,
    item.srcRgba,
    item.srcWidth,
    item.srcHeight,
    item.sensitivity,
    item.manualRotate,
    item.preRotate,
    item.cropBox,
    item.removeTextOverride,
    item.ocrWords,
    item.eraseMask,
    item.eraseMaskWidth,
    item.eraseMaskHeight,
    inkMode,
    paddingPreset,
    removeText,
  ]);

  const renderComposite = useCallback(() => {
    const disp = displayCanvasRef.current;
    const pre = preCanvasRef.current;
    const mask = maskCanvasRef.current;
    if (!disp || !pre || !mask) return;
    const ctx = disp.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, disp.width, disp.height);
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(pre, 0, 0);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(mask, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
  }, []);

  const fitToViewport = useCallback(
    (modalW: number, modalH: number) => {
      const vp = viewportRef.current;
      if (!vp || modalW <= 0 || modalH <= 0) return;
      const rect = vp.getBoundingClientRect();
      const pad = 40;
      const availW = Math.max(120, rect.width - pad);
      const availH = Math.max(120, rect.height - pad);
      const fitZoom = clamp(Math.min(availW / modalW, availH / modalH), MIN_ZOOM, 3);
      setZoom(fitZoom);
      setPan({ x: 0, y: 0 });
    },
    []
  );

  // Initialize canvases and initial history snapshot once seed is ready
  useEffect(() => {
    if (!seed) return;
    const { modalWidth, modalHeight, preErasedRgba, maskAlpha } = seed;

    const pre = document.createElement('canvas');
    pre.width = modalWidth;
    pre.height = modalHeight;
    const preCtx = pre.getContext('2d');
    if (preCtx) {
      preCtx.putImageData(
        new ImageData(new Uint8ClampedArray(preErasedRgba), modalWidth, modalHeight),
        0,
        0
      );
    }
    preCanvasRef.current = pre;

    const mask = document.createElement('canvas');
    mask.width = modalWidth;
    mask.height = modalHeight;
    const maskCtx = mask.getContext('2d', { willReadFrequently: true });
    if (maskCtx) {
      maskCtx.putImageData(maskArrayToImageData(maskAlpha, modalWidth, modalHeight), 0, 0);
    }
    maskCanvasRef.current = mask;

    const disp = displayCanvasRef.current;
    if (disp) {
      disp.width = modalWidth;
      disp.height = modalHeight;
    }

    const initialSnap = new Uint8Array(maskAlpha);
    historyRef.current = [initialSnap];
    historyIdxRef.current = 0;
    setHistoryState({ index: 0, length: 1 });

    renderComposite();
    requestAnimationFrame(() => fitToViewport(modalWidth, modalHeight));
  }, [seed, renderComposite, fitToViewport]);

  const pushSnapshot = useCallback(() => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const snap = extractMaskAlpha(ctx.getImageData(0, 0, mask.width, mask.height));
    const sliced = historyRef.current.slice(0, historyIdxRef.current + 1);
    sliced.push(snap);
    if (sliced.length > MAX_HISTORY) {
      sliced.shift();
    }
    historyRef.current = sliced;
    historyIdxRef.current = sliced.length - 1;
    setHistoryState({ index: historyIdxRef.current, length: sliced.length });
  }, []);

  const restoreSnapshotAt = useCallback(
    (idx: number) => {
      const mask = maskCanvasRef.current;
      if (!mask) return;
      const ctx = mask.getContext('2d', { willReadFrequently: true });
      const snap = historyRef.current[idx];
      if (!ctx || !snap) return;

      ctx.globalCompositeOperation = 'source-over';
      ctx.putImageData(maskArrayToImageData(snap, mask.width, mask.height), 0, 0);
      historyIdxRef.current = idx;
      setHistoryState({ index: idx, length: historyRef.current.length });
      renderComposite();
    },
    [renderComposite]
  );

  const handleUndo = useCallback(() => {
    if (historyIdxRef.current > 0) {
      restoreSnapshotAt(historyIdxRef.current - 1);
    }
  }, [restoreSnapshotAt]);

  const handleRedo = useCallback(() => {
    if (historyIdxRef.current < historyRef.current.length - 1) {
      restoreSnapshotAt(historyIdxRef.current + 1);
    }
  }, [restoreSnapshotAt]);

  const handleResetMask = useCallback(() => {
    const mask = maskCanvasRef.current;
    if (!mask || !seed) return;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.globalCompositeOperation = 'source-over';
    ctx.putImageData(maskArrayToImageData(seed.autoModalAlpha, mask.width, mask.height), 0, 0);
    renderComposite();
    pushSnapshot();
  }, [seed, renderComposite, pushSnapshot]);

  // Keyboard shortcuts: [, ], Space (pan), Ctrl+Z, Ctrl+Shift+Z / Ctrl+Y, Escape
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        setSpaceHeld(true);
        return;
      }
      if (e.key === '[') {
        e.preventDefault();
        setBrushSize((s) => clamp(s - 4, MIN_BRUSH, MAX_BRUSH));
        return;
      }
      if (e.key === ']') {
        e.preventDefault();
        setBrushSize((s) => clamp(s + 4, MIN_BRUSH, MAX_BRUSH));
        return;
      }
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if (mod && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        setSpaceHeld(false);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [onClose, handleUndo, handleRedo]);

  const mapPointerToCanvas = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const disp = displayCanvasRef.current;
    if (!disp) return null;
    const rect = disp.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: ((clientX - rect.left) / rect.width) * disp.width,
      y: ((clientY - rect.top) / rect.height) * disp.height,
    };
  };

  const paintDot = (x: number, y: number) => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.save();
    ctx.globalCompositeOperation = tool === 'erase' ? 'destination-out' : 'source-over';
    ctx.fillStyle = tool === 'erase' ? 'rgba(0,0,0,1)' : 'rgba(255,255,255,1)';
    ctx.beginPath();
    ctx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    renderComposite();
  };

  const paintSegment = (x1: number, y1: number, x2: number, y2: number) => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.save();
    ctx.globalCompositeOperation = tool === 'erase' ? 'destination-out' : 'source-over';
    ctx.strokeStyle = tool === 'erase' ? 'rgba(0,0,0,1)' : 'rgba(255,255,255,1)';
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
    renderComposite();
  };

  const updateCursorOverlay = (clientX: number, clientY: number, visible: boolean) => {
    const vp = viewportRef.current;
    if (!vp) return;
    const rect = vp.getBoundingClientRect();
    setCursorPos({
      x: clientX - rect.left,
      y: clientY - rect.top,
      visible,
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!seed) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    updateCursorOverlay(e.clientX, e.clientY, true);

    if (isPanningActive || e.button === 1) {
      strokeRef.current = {
        active: true,
        mode: 'pan',
        lastCanvasX: 0,
        lastCanvasY: 0,
        panStartX: e.clientX,
        panStartY: e.clientY,
        panOriginX: pan.x,
        panOriginY: pan.y,
      };
      return;
    }

    const pt = mapPointerToCanvas(e.clientX, e.clientY);
    if (!pt) return;

    strokeRef.current = {
      active: true,
      mode: 'draw',
      lastCanvasX: pt.x,
      lastCanvasY: pt.y,
      panStartX: 0,
      panStartY: 0,
      panOriginX: 0,
      panOriginY: 0,
    };
    paintDot(pt.x, pt.y);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    updateCursorOverlay(e.clientX, e.clientY, true);
    const st = strokeRef.current;
    if (!st.active) return;

    if (st.mode === 'pan') {
      setPan({
        x: st.panOriginX + (e.clientX - st.panStartX),
        y: st.panOriginY + (e.clientY - st.panStartY),
      });
      return;
    }

    const pt = mapPointerToCanvas(e.clientX, e.clientY);
    if (!pt) return;
    paintSegment(st.lastCanvasX, st.lastCanvasY, pt.x, pt.y);
    st.lastCanvasX = pt.x;
    st.lastCanvasY = pt.y;
  };

  const finishPointerStroke = () => {
    const st = strokeRef.current;
    if (!st.active) return;
    const wasDraw = st.mode === 'draw';
    st.active = false;
    if (wasDraw) {
      pushSnapshot();
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const vp = viewportRef.current;
    if (!vp) return;
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    const nextZoom = clamp(zoom * factor, MIN_ZOOM, MAX_ZOOM);
    if (nextZoom === zoom) return;

    const rect = vp.getBoundingClientRect();
    const cx = e.clientX - (rect.left + rect.width / 2);
    const cy = e.clientY - (rect.top + rect.height / 2);
    const scaleRatio = nextZoom / zoom;

    setPan((p) => ({
      x: cx - (cx - p.x) * scaleRatio,
      y: cy - (cy - p.y) * scaleRatio,
    }));
    setZoom(nextZoom);
  };

  const handleApply = () => {
    if (!seed) return;
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const modalAlpha = extractMaskAlpha(ctx.getImageData(0, 0, mask.width, mask.height));
    const canonical = commitModalMaskToCanonical(modalAlpha, seed);

    // Check if any pixel differs from neutral auto behavior
    let hasEdits = false;
    for (let i = 0; i < canonical.length; i++) {
      if (canonical[i] !== MASK_NEUTRAL) {
        hasEdits = true;
        break;
      }
    }

    onApply(
      item.id,
      hasEdits ? canonical : null,
      seed.baseWidth,
      seed.baseHeight,
      autoRetrim
    );
  };

  const canUndo = historyState.index > 0;
  const canRedo = historyState.index < historyState.length - 1;
  const visualDiameter = Math.max(4, brushSize * zoom);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-3 sm:p-4 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="glass-panel flex h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-[24px] p-4 sm:p-5"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Bar */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <h2 className="truncate text-sm sm:text-base font-semibold tracking-tight text-[#111111]">
              {item.filename}
            </h2>
            {seed && (
              <span className="shrink-0 text-[11px] font-medium text-[#111111]/45 tabular-nums">
                {Math.round(zoom * 100)}%
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="flex h-8 w-8 items-center justify-center rounded-full bg-white/80 text-[#111111] transition hover:bg-white"
          >
            <X className="h-4 w-4" strokeWidth={1.75} />
          </button>
        </div>

        {/* Toolbar */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-black/[0.06] bg-white/75 px-3 py-2">
          {/* Erase / Restore + Pan */}
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="flex rounded-xl border border-black/[0.06] bg-white/70 p-0.5">
              <button
                type="button"
                onClick={() => {
                  setTool('erase');
                  setPanMode(false);
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  tool === 'erase' && !panMode
                    ? 'orange-luminous'
                    : 'text-[#111111]/70 hover:text-[#111111]'
                }`}
              >
                <Eraser className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>Erase</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setTool('restore');
                  setPanMode(false);
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  tool === 'restore' && !panMode
                    ? 'orange-luminous'
                    : 'text-[#111111]/70 hover:text-[#111111]'
                }`}
              >
                <Paintbrush className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>Restore</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => setPanMode((v) => !v)}
              title="Pan (Hold Space)"
              className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                isPanningActive
                  ? 'orange-luminous border-transparent'
                  : 'border-black/10 bg-white/85 text-[#111111]/75 hover:bg-white'
              }`}
            >
              <Hand className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Pan</span>
            </button>
          </div>

          {/* Brush Size Slider */}
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-semibold text-[#111111]/55">Size</span>
            <input
              type="range"
              min={MIN_BRUSH}
              max={MAX_BRUSH}
              step={1}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              className="tune-slider w-24 sm:w-32"
              aria-label="Brush Size"
            />
            <span className="w-9 text-right text-[11px] font-semibold text-[#111111]/75 tabular-nums">
              {brushSize}px
            </span>
          </div>

          {/* Zoom + Undo / Redo */}
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="flex items-center rounded-xl border border-black/10 bg-white/85 p-0.5">
              <button
                type="button"
                onClick={() => setZoom((z) => clamp(z / 1.25, MIN_ZOOM, MAX_ZOOM))}
                title="Zoom Out"
                className="flex h-7 w-7 items-center justify-center rounded-lg text-[#111111]/75 transition hover:bg-black/[0.05]"
              >
                <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
              <button
                type="button"
                onClick={() => seed && fitToViewport(seed.modalWidth, seed.modalHeight)}
                title="Fit"
                className="inline-flex h-7 items-center gap-1 rounded-lg px-2 text-[11px] font-semibold text-[#111111]/75 transition hover:bg-black/[0.05]"
              >
                <Maximize2 className="h-3 w-3" strokeWidth={1.75} />
                <span>Fit</span>
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => clamp(z * 1.25, MIN_ZOOM, MAX_ZOOM))}
                title="Zoom In"
                className="flex h-7 w-7 items-center justify-center rounded-lg text-[#111111]/75 transition hover:bg-black/[0.05]"
              >
                <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>

            <div className="flex items-center rounded-xl border border-black/10 bg-white/85 p-0.5">
              <button
                type="button"
                disabled={!canUndo}
                onClick={handleUndo}
                title="Undo (Ctrl+Z)"
                className="flex h-7 w-7 items-center justify-center rounded-lg text-[#111111]/80 transition hover:bg-black/[0.05] disabled:opacity-35"
              >
                <Undo2 className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
              <button
                type="button"
                disabled={!canRedo}
                onClick={handleRedo}
                title="Redo (Ctrl+Shift+Z)"
                className="flex h-7 w-7 items-center justify-center rounded-lg text-[#111111]/80 transition hover:bg-black/[0.05] disabled:opacity-35"
              >
                <Redo2 className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>
          </div>
        </div>

        {/* Canvas Viewport */}
        <div
          ref={viewportRef}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishPointerStroke}
          onPointerCancel={finishPointerStroke}
          onPointerLeave={() => setCursorPos((c) => ({ ...c, visible: false }))}
          className={`relative flex-1 overflow-hidden rounded-2xl border border-black/[0.08] bg-[#e9e9ec] select-none touch-none ${
            isPanningActive ? 'cursor-grab active:cursor-grabbing' : 'cursor-none'
          }`}
        >
          {!seed && !loadError && (
            <div className="flex h-full items-center justify-center">
              <div className="flex items-center gap-2 rounded-full bg-white/90 px-4 py-2 text-xs font-medium text-[#FF5500] shadow-sm">
                <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
                <span>Preparing</span>
              </div>
            </div>
          )}

          {loadError && (
            <div className="flex h-full items-center justify-center px-4 text-xs font-medium text-red-600">
              {loadError}
            </div>
          )}

          {seed && (
            <div
              className="checkerboard-light absolute left-1/2 top-1/2 rounded-lg shadow-lg"
              style={{
                width: seed.modalWidth,
                height: seed.modalHeight,
                marginLeft: -seed.modalWidth / 2,
                marginTop: -seed.modalHeight / 2,
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                transformOrigin: 'center center',
              }}
            >
              <canvas
                ref={displayCanvasRef}
                width={seed.modalWidth}
                height={seed.modalHeight}
                className="block h-full w-full"
              />
            </div>
          )}

          {/* Live Zoom-Accurate Custom Brush Cursor */}
          {seed && cursorPos.visible && !isPanningActive && (
            <div
              className="pointer-events-none absolute rounded-full"
              style={{
                left: cursorPos.x,
                top: cursorPos.y,
                width: visualDiameter,
                height: visualDiameter,
                transform: 'translate(-50%, -50%)',
                border:
                  tool === 'erase'
                    ? '1.5px solid #FF5500'
                    : '1.5px solid #10B981',
                boxShadow: '0 0 0 1px rgba(255, 255, 255, 0.9), inset 0 0 0 1px rgba(17, 17, 17, 0.25)',
              }}
            />
          )}
        </div>

        {/* Footer Controls */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleResetMask}
              disabled={!seed}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/85 px-3 py-2 text-xs font-medium text-[#111111]/75 transition hover:bg-white hover:text-[#111111] disabled:opacity-45"
            >
              <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Reset</span>
            </button>

            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-black/[0.07] bg-white/75 px-3 py-2 text-xs font-medium text-[#111111]">
              <input
                type="checkbox"
                checked={autoRetrim}
                onChange={(e) => setAutoRetrim(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#FF5500]"
              />
              <span>Auto Re-trim</span>
            </label>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="inline-flex items-center rounded-xl border border-black/10 bg-white/85 px-4 py-2 text-xs font-semibold text-[#111111]/80 transition hover:bg-white"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={!seed}
              onClick={handleApply}
              className="orange-luminous inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition disabled:opacity-45"
            >
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Apply</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

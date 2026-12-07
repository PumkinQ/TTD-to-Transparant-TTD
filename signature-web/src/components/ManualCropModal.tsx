import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RotateCcw, RotateCw, RefreshCw, X, Check } from 'lucide-react';
import type { NormalizedCropBox } from '../engine/coreAlgorithm';
import type { SignatureItem } from '../types';

interface ManualCropModalProps {
  item: SignatureItem;
  hasNextInQueue?: boolean;
  onClose: () => void;
  onApply: (itemId: string, cropBox: NormalizedCropBox | null, preRotate: number, openNext: boolean) => void;
}

type DragHandle = 'move' | 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

const DEFAULT_BOX: NormalizedCropBox = { x: 0.05, y: 0.05, w: 0.9, h: 0.9 };
const MIN_BOX_SIZE = 0.05;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export const ManualCropModal: React.FC<ManualCropModalProps> = ({
  item,
  hasNextInQueue = false,
  onClose,
  onApply,
}) => {
  const [preRotate, setPreRotate] = useState<number>(item.preRotate || 0);
  const [box, setBox] = useState<NormalizedCropBox>(item.cropBox ?? DEFAULT_BOX);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{
    handle: DragHandle;
    startX: number;
    startY: number;
    startBox: NormalizedCropBox;
  } | null>(null);

  // Render EXIF-corrected source with current preRotate onto preview canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const img = new Image();
    img.onload = () => {
      const deg = ((preRotate % 360) + 360) % 360;
      const swap = deg === 90 || deg === 270;
      const cw = swap ? img.height : img.width;
      const ch = swap ? img.width : img.height;
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.translate(cw / 2, ch / 2);
      // preRotate is CCW degrees, canvas.rotate is CW radians -> -deg
      ctx.rotate((-deg * Math.PI) / 180);
      ctx.drawImage(img, -img.width / 2, -img.height / 2);
      ctx.restore();
    };
    img.src = item.srcPreviewUrl;
  }, [item.srcPreviewUrl, preRotate]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  const startDrag = useCallback(
    (handle: DragHandle, e: React.PointerEvent) => {
      e.preventDefault();
      e.stopPropagation();
      dragRef.current = {
        handle,
        startX: e.clientX,
        startY: e.clientY,
        startBox: { ...box },
      };
    },
    [box]
  );

  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      const drag = dragRef.current;
      const stage = stageRef.current;
      if (!drag || !stage) return;

      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const dx = (e.clientX - drag.startX) / rect.width;
      const dy = (e.clientY - drag.startY) / rect.height;
      const s = drag.startBox;

      if (drag.handle === 'move') {
        const nx = clamp(s.x + dx, 0, 1 - s.w);
        const ny = clamp(s.y + dy, 0, 1 - s.h);
        setBox({ x: nx, y: ny, w: s.w, h: s.h });
        return;
      }

      let x1 = s.x;
      let y1 = s.y;
      let x2 = s.x + s.w;
      let y2 = s.y + s.h;

      if (drag.handle.includes('w')) x1 = clamp(s.x + dx, 0, x2 - MIN_BOX_SIZE);
      if (drag.handle.includes('e')) x2 = clamp(s.x + s.w + dx, x1 + MIN_BOX_SIZE, 1);
      if (drag.handle.includes('n')) y1 = clamp(s.y + dy, 0, y2 - MIN_BOX_SIZE);
      if (drag.handle.includes('s')) y2 = clamp(s.y + s.h + dy, y1 + MIN_BOX_SIZE, 1);

      setBox({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
    };

    const onPointerUp = () => {
      dragRef.current = null;
    };

    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    return () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const rotateLeft = () => {
    setPreRotate((r) => (r + 90) % 360);
    // Rotate normalized crop box 90° CCW to follow image rotation
    setBox((b) => ({
      x: b.y,
      y: 1 - (b.x + b.w),
      w: b.h,
      h: b.w,
    }));
  };

  const rotateRight = () => {
    setPreRotate((r) => (r + 270) % 360);
    // Rotate normalized crop box 90° CW
    setBox((b) => ({
      x: 1 - (b.y + b.h),
      y: b.x,
      w: b.h,
      h: b.w,
    }));
  };

  const resetCrop = () => {
    setPreRotate(0);
    setBox(DEFAULT_BOX);
  };

  const handlePositions: { key: DragHandle; cls: string }[] = [
    { key: 'nw', cls: '-top-1.5 -left-1.5 cursor-nwse-resize' },
    { key: 'n', cls: '-top-1.5 left-1/2 -translate-x-1/2 cursor-ns-resize' },
    { key: 'ne', cls: '-top-1.5 -right-1.5 cursor-nesw-resize' },
    { key: 'e', cls: 'top-1/2 -right-1.5 -translate-y-1/2 cursor-ew-resize' },
    { key: 'se', cls: '-bottom-1.5 -right-1.5 cursor-nwse-resize' },
    { key: 's', cls: '-bottom-1.5 left-1/2 -translate-x-1/2 cursor-ns-resize' },
    { key: 'sw', cls: '-bottom-1.5 -left-1.5 cursor-nesw-resize' },
    { key: 'w', cls: 'top-1/2 -left-1.5 -translate-y-1/2 cursor-ew-resize' },
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-4 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="glass-panel flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-[24px] p-5"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="mb-4 flex items-center justify-between gap-4">
          <div className="min-w-0">
            <h2 className="truncate text-base font-semibold tracking-tight text-[#111111]">
              {item.filename}
            </h2>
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

        {/* Interactive Image Crop Stage */}
        <div className="relative flex min-h-[300px] flex-1 items-center justify-center overflow-hidden rounded-2xl bg-[#111111]/90 p-4">
          <div ref={stageRef} className="relative inline-block max-h-[60vh] select-none overflow-hidden touch-none">
            <canvas
              ref={canvasRef}
              className="block max-h-[60vh] max-w-full object-contain"
              style={{ width: 'auto', height: 'auto', maxWidth: '100%', maxHeight: '60vh' }}
            />

            {/* Draggable Crop Box */}
            <div
              onPointerDown={(e) => startDrag('move', e)}
              className="absolute cursor-move border-[1.5px] border-[#FF5500]"
              style={{
                left: `${box.x * 100}%`,
                top: `${box.y * 100}%`,
                width: `${box.w * 100}%`,
                height: `${box.h * 100}%`,
                boxShadow: '0 0 0 9999px rgba(17, 17, 17, 0.56)',
              }}
            >
              {/* Rule-of-thirds guides */}
              <div className="pointer-events-none absolute inset-0">
                <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/30" />
                <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/30" />
                <div className="absolute top-1/3 left-0 right-0 h-px bg-white/30" />
                <div className="absolute top-2/3 left-0 right-0 h-px bg-white/30" />
              </div>

              {/* 8 Corner/Edge Resize Handles */}
              {handlePositions.map(({ key, cls }) => (
                <div
                  key={key}
                  onPointerDown={(e) => startDrag(key, e)}
                  className={`absolute h-3.5 w-3.5 rounded-full border-2 border-white bg-[#FF5500] shadow-md ${cls}`}
                />
              ))}
            </div>
          </div>
        </div>

        {/* Bottom Controls */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={rotateLeft}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/85 px-3 py-2 text-xs font-medium text-[#111111] transition hover:bg-white"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Rotate 90° Left</span>
            </button>
            <button
              type="button"
              onClick={rotateRight}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/85 px-3 py-2 text-xs font-medium text-[#111111] transition hover:bg-white"
            >
              <RotateCw className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Rotate 90° Right</span>
            </button>
            <button
              type="button"
              onClick={resetCrop}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/85 px-3 py-2 text-xs font-medium text-[#111111]/75 transition hover:bg-white hover:text-[#111111]"
            >
              <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Reset Crop</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            {hasNextInQueue && (
              <button
                type="button"
                onClick={() => onApply(item.id, box, preRotate, true)}
                className="orange-luminous inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition"
              >
                <Check className="h-3.5 w-3.5" strokeWidth={2} />
                <span>Apply &amp; Next</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => onApply(item.id, box, preRotate, false)}
              className={
                hasNextInQueue
                  ? 'inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/90 px-4 py-2 text-xs font-semibold text-[#111111] transition hover:bg-white'
                  : 'orange-luminous inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition'
              }
            >
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Apply &amp; Process</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

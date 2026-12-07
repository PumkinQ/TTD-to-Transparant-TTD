import React, { useState } from 'react';
import {
  Crop,
  Eraser,
  RotateCw,
  Eye,
  SlidersHorizontal,
  Download,
  Trash2,
  Loader2,
  Sparkles,
} from 'lucide-react';
import type { SignatureItem } from '../types';

interface SignatureCardProps {
  item: SignatureItem;
  globalRemoveText: boolean;
  onOpenCrop: (id: string) => void;
  onOpenErase: (id: string) => void;
  onRotate90: (id: string) => void;
  onSensitivityChange: (id: string, sensitivity: number) => void;
  onToggleRemoveText: (id: string) => void;
  onDownload: (item: SignatureItem) => void;
  onRemove: (id: string) => void;
}

export const SignatureCard: React.FC<SignatureCardProps> = ({
  item,
  globalRemoveText,
  onOpenCrop,
  onOpenErase,
  onRotate90,
  onSensitivityChange,
  onToggleRemoveText,
  onDownload,
  onRemove,
}) => {
  const [isComparing, setIsComparing] = useState(false);
  const [showTune, setShowTune] = useState(false);

  const isPendingCrop = item.status === 'pending_crop';
  const isProcessing = item.status === 'processing';
  const hasOutput = Boolean(item.outputUrl);
  const effectiveRemoveText = item.removeTextOverride ?? globalRemoveText;

  const displaySrc = isPendingCrop || isComparing || !hasOutput ? item.srcPreviewUrl : item.outputUrl!;

  return (
    <div className="glass-card group flex flex-col p-3.5">
      {/* Top tiny file bar */}
      <div className="mb-2.5 flex items-center justify-between gap-2 px-1">
        <span className="truncate text-xs font-medium tracking-tight text-[#111111]" title={item.filename}>
          {item.filename}
        </span>
        <span className="shrink-0 text-[11px] font-medium text-[#111111]/45 tabular-nums">
          {item.outputWidth && item.outputHeight
            ? `${item.outputWidth}×${item.outputHeight}`
            : `${item.srcWidth}×${item.srcHeight}`}
        </span>
      </div>

      {/* Preview Stage */}
      <div
        className={`relative flex h-52 items-center justify-center overflow-hidden rounded-2xl border border-black/[0.06] ${
          isPendingCrop || isComparing || !hasOutput ? 'bg-[#f1f1f3]' : 'checkerboard-light'
        }`}
      >
        <img
          src={displaySrc}
          alt={item.filename}
          draggable={false}
          className={`max-h-full max-w-full object-contain p-3 transition-opacity duration-150 ${
            isProcessing && !hasOutput ? 'opacity-35' : 'opacity-100'
          }`}
        />

        {/* Processing Overlay */}
        {isProcessing && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-white/30 backdrop-blur-[2px]">
            <div className="flex items-center gap-1.5 rounded-full bg-white/90 px-3 py-1.5 text-xs font-medium text-[#FF5500] shadow-sm">
              <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
              <span>Cleaning...</span>
            </div>
          </div>
        )}

        {/* Compare Badge */}
        {isComparing && (
          <div className="pointer-events-none absolute left-2.5 top-2.5 rounded-full bg-[#111111]/80 px-2.5 py-0.5 text-[10px] font-semibold tracking-wide text-white">
            Original
          </div>
        )}

        {/* Pending Manual Crop CTA */}
        {isPendingCrop && (
          <div className="absolute inset-0 flex items-end justify-center bg-gradient-to-t from-black/25 via-transparent to-transparent p-3">
            <button
              type="button"
              onClick={() => onOpenCrop(item.id)}
              className="orange-luminous inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition"
            >
              <Crop className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Crop &amp; Apply</span>
            </button>
          </div>
        )}

        {/* Error Badge */}
        {item.status === 'error' && (
          <div className="absolute inset-x-3 bottom-3 rounded-xl bg-red-500/90 px-3 py-1.5 text-center text-[11px] font-medium text-white">
            {item.errorMsg || 'Failed'}
          </div>
        )}
      </div>

      {/* Inline Tune Bar (Sensitivity + Remove Text) */}
      {showTune && !isPendingCrop && (
        <div className="mt-2.5 flex items-center gap-2 rounded-xl border border-black/[0.06] bg-white/75 px-3 py-2">
          <Sparkles className="h-3.5 w-3.5 shrink-0 text-[#FF5500]" strokeWidth={1.75} />
          <input
            type="range"
            min={-50}
            max={50}
            step={1}
            value={item.sensitivity}
            onChange={(e) => onSensitivityChange(item.id, Number(e.target.value))}
            className="tune-slider w-full"
            aria-label="Sensitivity"
          />
          <span className="w-7 shrink-0 text-right text-[11px] font-semibold text-[#111111]/75 tabular-nums">
            {item.sensitivity > 0 ? `+${item.sensitivity}` : item.sensitivity}
          </span>
          <button
            type="button"
            onClick={() => onToggleRemoveText(item.id)}
            className={`shrink-0 rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
              effectiveRemoveText
                ? 'orange-luminous'
                : 'border border-black/10 bg-white text-[#111111]/65 hover:text-[#111111]'
            }`}
          >
            Pure Sign
          </button>
        </div>
      )}

      {/* Minimal Action Row */}
      <div className="mt-2.5 flex items-center justify-between gap-1">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onOpenCrop(item.id)}
            title="Crop"
            className="inline-flex h-8 items-center gap-1 rounded-xl px-2 text-xs font-medium text-[#111111]/75 transition hover:bg-black/[0.05] hover:text-[#111111]"
          >
            <Crop className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span className="hidden sm:inline">Crop</span>
          </button>

          {!isPendingCrop && (
            <>
              <button
                type="button"
                onClick={() => onOpenErase(item.id)}
                title="Erase"
                className={`inline-flex h-8 items-center gap-1 rounded-xl px-2 text-xs font-medium transition ${
                  item.eraseMask
                    ? 'bg-[#FF5500]/15 text-[#FF5500]'
                    : 'text-[#111111]/75 hover:bg-black/[0.05] hover:text-[#111111]'
                }`}
              >
                <Eraser className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span className="hidden sm:inline">Erase</span>
              </button>

              <button
                type="button"
                onClick={() => onRotate90(item.id)}
                title="Rotate 90°"
                className="inline-flex h-8 w-8 items-center justify-center rounded-xl text-[#111111]/75 transition hover:bg-black/[0.05] hover:text-[#111111]"
              >
                <RotateCw className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>

              <button
                type="button"
                onPointerDown={() => setIsComparing(true)}
                onPointerUp={() => setIsComparing(false)}
                onPointerLeave={() => setIsComparing(false)}
                onPointerCancel={() => setIsComparing(false)}
                title="Hold to Compare"
                className={`inline-flex h-8 w-8 items-center justify-center rounded-xl transition ${
                  isComparing
                    ? 'bg-[#FF5500]/15 text-[#FF5500]'
                    : 'text-[#111111]/75 hover:bg-black/[0.05] hover:text-[#111111]'
                }`}
              >
                <Eye className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>

              <button
                type="button"
                onClick={() => setShowTune((v) => !v)}
                title="Tune"
                className={`inline-flex h-8 w-8 items-center justify-center rounded-xl transition ${
                  showTune || item.sensitivity !== 0 || item.removeTextOverride !== null
                    ? 'bg-[#FF5500]/15 text-[#FF5500]'
                    : 'text-[#111111]/75 hover:bg-black/[0.05] hover:text-[#111111]'
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </>
          )}
        </div>

        <div className="flex items-center gap-1">
          {hasOutput && (
            <button
              type="button"
              onClick={() => onDownload(item)}
              title="Download PNG"
              className="inline-flex h-8 w-8 items-center justify-center rounded-xl text-[#111111]/80 transition hover:bg-[#FF5500]/12 hover:text-[#FF5500]"
            >
              <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          )}
          <button
            type="button"
            onClick={() => onRemove(item.id)}
            title="Remove"
            className="inline-flex h-8 w-8 items-center justify-center rounded-xl text-[#111111]/45 transition hover:bg-red-500/10 hover:text-red-600"
          >
            <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>
        </div>
      </div>
    </div>
  );
};

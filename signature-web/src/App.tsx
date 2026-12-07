import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import JSZip from 'jszip';
import {
  Plus,
  Trash2,
  Download,
  PenTool,
  Upload,
  Loader2,
} from 'lucide-react';
import type { InkMode, NormalizedCropBox, OcrWordBox, PaddingPreset } from './engine/coreAlgorithm';
import { decodeImageWithExif, signatureRunner } from './engine/imageLoader';
import { ocrService } from './engine/ocrService';
import { ManualCropModal } from './components/ManualCropModal';
import { EraseModal } from './components/EraseModal';
import { SignatureCard } from './components/SignatureCard';
import type { GlobalSettings, SignatureItem, WorkflowMode } from './types';

const ACCEPT_ATTR = '.jpg,.jpeg,.png,.webp,.heic,.heif,image/*';

function isSupportedImageFile(file: File): boolean {
  const name = file.name.toLowerCase();
  return (
    file.type.startsWith('image/') ||
    name.endsWith('.jpg') ||
    name.endsWith('.jpeg') ||
    name.endsWith('.png') ||
    name.endsWith('.webp') ||
    name.endsWith('.heic') ||
    name.endsWith('.heif')
  );
}

function getBaseName(filename: string): string {
  const dot = filename.lastIndexOf('.');
  return dot > 0 ? filename.slice(0, dot) : filename;
}

export function App() {
  const [mode, setMode] = useState<WorkflowMode>('auto');
  const [items, setItems] = useState<SignatureItem[]>([]);
  const [globalSettings, setGlobalSettings] = useState<GlobalSettings>({
    inkMode: 'original',
    paddingPreset: 'balanced',
    removeText: true,
  });
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [activeCropId, setActiveCropId] = useState<string | null>(null);
  const [activeEraseId, setActiveEraseId] = useState<string | null>(null);
  const [isZipping, setIsZipping] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const itemsRef = useRef<SignatureItem[]>([]);
  itemsRef.current = items;

  const globalRef = useRef<GlobalSettings>(globalSettings);
  globalRef.current = globalSettings;

  const tuneTimersRef = useRef<Map<string, number>>(new Map());
  const dragCounterRef = useRef(0);

  // Cleanup blob URLs on unmount
  useEffect(() => {
    return () => {
      for (const it of itemsRef.current) {
        URL.revokeObjectURL(it.srcPreviewUrl);
        if (it.outputUrl) URL.revokeObjectURL(it.outputUrl);
      }
    };
  }, []);

  const runProcessingForItem = useCallback(
    async (itemSnapshot: SignatureItem, overrides?: Partial<GlobalSettings>) => {
      const settings = { ...globalRef.current, ...overrides };
      const token = itemSnapshot.jobToken + 1;
      const effectivePureSign = itemSnapshot.removeTextOverride ?? settings.removeText;
      const ocrKey = JSON.stringify({
        preRotate: itemSnapshot.preRotate,
        cropBox: itemSnapshot.cropBox,
      });

      setItems((prev) =>
        prev.map((it) =>
          it.id === itemSnapshot.id
            ? { ...it, status: 'processing', errorMsg: undefined, jobToken: token }
            : it
        )
      );

      try {
        let ocrWords: OcrWordBox[] | null = itemSnapshot.ocrWords;
        if (effectivePureSign && itemSnapshot.ocrCacheKey !== ocrKey) {
          const prep = await signatureRunner.prepareOcr(
            itemSnapshot.id,
            itemSnapshot.srcRgba,
            itemSnapshot.srcWidth,
            itemSnapshot.srcHeight,
            itemSnapshot.preRotate,
            itemSnapshot.cropBox
          );
          ocrWords = await ocrService.detectWords(
            prep.normGray,
            prep.width,
            prep.height,
            prep.rotate90CcwForOcr
          );

          // Check if item was superseded or removed during async OCR
          const stillCurrent = itemsRef.current.find((it) => it.id === itemSnapshot.id);
          if (!stillCurrent || stillCurrent.jobToken !== token) return;

          setItems((prev) =>
            prev.map((it) =>
              it.id === itemSnapshot.id ? { ...it, ocrWords, ocrCacheKey: ocrKey } : it
            )
          );
        }

        const res = await signatureRunner.run(
          itemSnapshot.id,
          token,
          itemSnapshot.srcRgba,
          itemSnapshot.srcWidth,
          itemSnapshot.srcHeight,
          {
            sensitivity: itemSnapshot.sensitivity,
            inkMode: settings.inkMode,
            paddingPreset: settings.paddingPreset,
            manualRotate: itemSnapshot.manualRotate,
            preRotate: itemSnapshot.preRotate,
            cropBox: itemSnapshot.cropBox,
            removeText: effectivePureSign,
            ocrWords,
            eraseMask: itemSnapshot.eraseMask,
            eraseMaskWidth: itemSnapshot.eraseMaskWidth,
            eraseMaskHeight: itemSnapshot.eraseMaskHeight,
            autoRetrim: itemSnapshot.autoRetrim,
          }
        );

        setItems((prev) =>
          prev.map((it) => {
            if (it.id !== itemSnapshot.id || it.jobToken !== token) {
              if (it.id === itemSnapshot.id) URL.revokeObjectURL(res.url);
              return it;
            }
            if (it.outputUrl) URL.revokeObjectURL(it.outputUrl);
            return {
              ...it,
              status: 'done',
              outputUrl: res.url,
              outputBlob: res.blob,
              outputWidth: res.width,
              outputHeight: res.height,
              autoRotated: res.autoRotated,
            };
          })
        );
      } catch (err) {
        setItems((prev) =>
          prev.map((it) =>
            it.id === itemSnapshot.id && it.jobToken === token
              ? {
                  ...it,
                  status: 'error',
                  errorMsg: err instanceof Error ? err.message : 'Processing failed',
                }
              : it
          )
        );
      }
    },
    []
  );

  const handleFilesAdded = useCallback(
    async (rawFiles: FileList | File[]) => {
      const validFiles = Array.from(rawFiles).filter(isSupportedImageFile);
      if (validFiles.length === 0) return;

      const currentMode = mode;
      const decodedItems: SignatureItem[] = [];

      for (const file of validFiles) {
        try {
          const decoded = await decodeImageWithExif(file);
          const id = `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
          decodedItems.push({
            id,
            filename: file.name || `signature-${Date.now()}.png`,
            baseName: getBaseName(file.name || `signature-${Date.now()}`),
            srcRgba: decoded.rgba,
            srcWidth: decoded.width,
            srcHeight: decoded.height,
            srcPreviewUrl: decoded.previewUrl,
            status: currentMode === 'manual' ? 'pending_crop' : 'processing',
            jobToken: 0,
            sensitivity: 0,
            manualRotate: 0,
            preRotate: 0,
            cropBox: null,
            removeTextOverride: null,
            ocrWords: null,
            ocrCacheKey: '',
            eraseMask: null,
            eraseMaskWidth: 0,
            eraseMaskHeight: 0,
            autoRetrim: true,
          });
        } catch {
          // Skip unreadable files quietly
        }
      }

      if (decodedItems.length === 0) return;

      setItems((prev) => [...prev, ...decodedItems]);

      if (currentMode === 'auto') {
        for (const newItem of decodedItems) {
          void runProcessingForItem(newItem);
        }
      } else if (!activeCropId) {
        setActiveCropId(decodedItems[0].id);
      }
    },
    [mode, activeCropId, runProcessingForItem]
  );

  // Global clipboard paste support
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = e.clipboardData?.files;
      if (files && files.length > 0) {
        void handleFilesAdded(files);
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleFilesAdded]);

  // Global window drag-and-drop so user can drop anywhere even after cards are loaded
  useEffect(() => {
    const onDragEnter = (e: DragEvent) => {
      e.preventDefault();
      dragCounterRef.current++;
      if (e.dataTransfer?.types.includes('Files')) {
        setIsDraggingOver(true);
      }
    };
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      e.preventDefault();
      dragCounterRef.current = Math.max(0, dragCounterRef.current - 1);
      if (dragCounterRef.current === 0) setIsDraggingOver(false);
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      dragCounterRef.current = 0;
      setIsDraggingOver(false);
      if (e.dataTransfer?.files?.length) {
        void handleFilesAdded(e.dataTransfer.files);
      }
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [handleFilesAdded]);

  const handleModeSwitch = (nextMode: WorkflowMode) => {
    setMode(nextMode);
    if (nextMode === 'auto') {
      const pending = itemsRef.current.filter((it) => it.status === 'pending_crop');
      for (const it of pending) {
        void runProcessingForItem(it);
      }
    }
  };

  const handleRotate90 = (id: string) => {
    const target = itemsRef.current.find((it) => it.id === id);
    if (!target) return;
    // Rotate 90° CW visually (270° CCW) per click to match RotateCw icon
    const updated: SignatureItem = {
      ...target,
      manualRotate: (target.manualRotate + 270) % 360,
    };
    setItems((prev) => prev.map((it) => (it.id === id ? updated : it)));
    void runProcessingForItem(updated);
  };

  const handleSensitivityChange = (id: string, sensitivity: number) => {
    setItems((prev) => prev.map((it) => (it.id === id ? { ...it, sensitivity } : it)));

    const existingTimer = tuneTimersRef.current.get(id);
    if (existingTimer) window.clearTimeout(existingTimer);

    const timer = window.setTimeout(() => {
      tuneTimersRef.current.delete(id);
      const latest = itemsRef.current.find((it) => it.id === id);
      if (latest) void runProcessingForItem(latest);
    }, 150);
    tuneTimersRef.current.set(id, timer);
  };

  const handleApplyCrop = (
    itemId: string,
    cropBox: NormalizedCropBox | null,
    preRotate: number,
    openNext: boolean
  ) => {
    const target = itemsRef.current.find((it) => it.id === itemId);
    if (!target) {
      setActiveCropId(null);
      return;
    }

    const updated: SignatureItem = {
      ...target,
      cropBox,
      preRotate,
      ocrWords: null,
      ocrCacheKey: '',
      eraseMask: null,
      eraseMaskWidth: 0,
      eraseMaskHeight: 0,
      autoRetrim: true,
    };
    setItems((prev) => prev.map((it) => (it.id === itemId ? updated : it)));
    void runProcessingForItem(updated);

    if (openNext) {
      const nextPending = itemsRef.current.find(
        (it) => it.id !== itemId && it.status === 'pending_crop'
      );
      setActiveCropId(nextPending ? nextPending.id : null);
    } else {
      setActiveCropId(null);
    }
  };

  const handleApplyErase = (
    itemId: string,
    eraseMask: Uint8Array | null,
    baseWidth: number,
    baseHeight: number,
    autoRetrim: boolean
  ) => {
    const target = itemsRef.current.find((it) => it.id === itemId);
    setActiveEraseId(null);
    if (!target) return;

    const updated: SignatureItem = {
      ...target,
      eraseMask,
      eraseMaskWidth: eraseMask ? baseWidth : 0,
      eraseMaskHeight: eraseMask ? baseHeight : 0,
      autoRetrim,
    };
    setItems((prev) => prev.map((it) => (it.id === itemId ? updated : it)));
    void runProcessingForItem(updated);
  };

  const handleToggleCardRemoveText = (id: string) => {
    const target = itemsRef.current.find((it) => it.id === id);
    if (!target) return;
    const currentEffective = target.removeTextOverride ?? globalRef.current.removeText;
    const nextOverride = !currentEffective;
    const updated: SignatureItem = {
      ...target,
      removeTextOverride: nextOverride === globalRef.current.removeText ? null : nextOverride,
    };
    setItems((prev) => prev.map((it) => (it.id === id ? updated : it)));
    void runProcessingForItem(updated);
  };

  const handleGlobalChange = (patch: Partial<GlobalSettings>) => {
    const next = { ...globalSettings, ...patch };
    setGlobalSettings(next);
    for (const it of itemsRef.current) {
      if (it.status !== 'pending_crop') {
        void runProcessingForItem(it, next);
      }
    }
  };

  const handleDownloadSingle = (item: SignatureItem) => {
    if (!item.outputUrl) return;
    const a = document.createElement('a');
    a.href = item.outputUrl;
    a.download = `${item.baseName}.png`;
    a.click();
  };

  const handleDownloadAllZip = async () => {
    const readyItems = itemsRef.current.filter((it) => it.status === 'done' && it.outputBlob);
    if (readyItems.length === 0 || isZipping) return;

    setIsZipping(true);
    try {
      const zip = new JSZip();
      const usedNames = new Map<string, number>();

      for (const it of readyItems) {
        const count = usedNames.get(it.baseName) ?? 0;
        usedNames.set(it.baseName, count + 1);
        const filename = count === 0 ? `${it.baseName}.png` : `${it.baseName} (${count}).png`;
        zip.file(filename, it.outputBlob!);
      }

      const content = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(content);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'signatures-transparent.zip';
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 3000);
    } finally {
      setIsZipping(false);
    }
  };

  const handleRemove = (id: string) => {
    setItems((prev) => {
      const target = prev.find((it) => it.id === id);
      if (target) {
        URL.revokeObjectURL(target.srcPreviewUrl);
        if (target.outputUrl) URL.revokeObjectURL(target.outputUrl);
      }
      return prev.filter((it) => it.id !== id);
    });
    if (activeCropId === id) setActiveCropId(null);
    if (activeEraseId === id) setActiveEraseId(null);
  };

  const handleClearAll = () => {
    for (const it of itemsRef.current) {
      URL.revokeObjectURL(it.srcPreviewUrl);
      if (it.outputUrl) URL.revokeObjectURL(it.outputUrl);
    }
    setItems([]);
    setActiveCropId(null);
    setActiveEraseId(null);
  };

  const readyCount = useMemo(
    () => items.filter((it) => it.status === 'done' && it.outputBlob).length,
    [items]
  );

  const activeCropItem = useMemo(
    () => items.find((it) => it.id === activeCropId) ?? null,
    [items, activeCropId]
  );

  const activeEraseItem = useMemo(
    () => items.find((it) => it.id === activeEraseId) ?? null,
    [items, activeEraseId]
  );

  const hasNextInQueue = useMemo(() => {
    if (!activeCropId) return false;
    return items.some((it) => it.id !== activeCropId && it.status === 'pending_crop');
  }, [items, activeCropId]);

  const paddingOptions: { key: PaddingPreset; label: string }[] = [
    { key: 'tight', label: 'Tight' },
    { key: 'balanced', label: 'Balanced' },
    { key: 'wide', label: 'Wide' },
  ];

  const inkOptions: { key: InkMode; label: string }[] = [
    { key: 'original', label: 'Original' },
    { key: 'black', label: 'Black' },
  ];

  return (
    <div className="glass-grid-canvas flex min-h-screen flex-col">
      {/* Architectural Frosted Glass-Block Texture */}
      <div className="glass-block-bevels" />
      <div className="glass-block-overlay" />

      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={ACCEPT_ATTR}
        className="hidden"
        onChange={(e) => {
          if (e.target.files) void handleFilesAdded(e.target.files);
          e.target.value = '';
        }}
      />

      {/* Top Minimal Floating Glass Bar */}
      <header className="sticky top-0 z-30 mx-auto w-full max-w-6xl px-4 pt-4">
        <div className="glass-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-2.5">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <div className="orange-luminous flex h-8 w-8 items-center justify-center rounded-xl">
              <PenTool className="h-4 w-4" strokeWidth={2} />
            </div>
            <span className="text-sm font-bold tracking-tight text-[#111111]">SignCut</span>
          </div>

          {/* Center Workflow Segmented Toggle */}
          <div className="flex items-center rounded-xl border border-black/[0.06] bg-white/60 p-1">
            <button
              type="button"
              onClick={() => handleModeSwitch('auto')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold tracking-tight transition ${
                mode === 'auto'
                  ? 'orange-luminous'
                  : 'text-[#111111]/65 hover:text-[#111111]'
              }`}
            >
              Auto Process
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch('manual')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold tracking-tight transition ${
                mode === 'manual'
                  ? 'orange-luminous'
                  : 'text-[#111111]/65 hover:text-[#111111]'
              }`}
            >
              Manual Crop First
            </button>
          </div>

          {/* Right Quick Actions */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/85 px-3 py-1.5 text-xs font-semibold text-[#111111] transition hover:bg-white"
            >
              <Plus className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Add Photos</span>
            </button>

            {items.length > 0 && (
              <button
                type="button"
                onClick={handleClearAll}
                className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white/75 px-3 py-1.5 text-xs font-medium text-[#111111]/70 transition hover:bg-white hover:text-[#111111]"
              >
                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>Clear</span>
              </button>
            )}

            <button
              type="button"
              disabled={readyCount === 0 || isZipping}
              onClick={handleDownloadAllZip}
              className="orange-luminous inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isZipping ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
              ) : (
                <Download className="h-3.5 w-3.5" strokeWidth={2} />
              )}
              <span>Download All (.ZIP)</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="relative z-10 mx-auto flex w-full max-w-6xl flex-1 flex-col px-4 pb-28 pt-6">
        {items.length === 0 ? (
          /* Direct Dropzone Empty State */
          <div className="flex flex-1 items-center justify-center py-8">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className={`group flex w-full max-w-xl cursor-pointer flex-col items-center justify-center rounded-[24px] px-8 py-20 text-center transition-all duration-200 ${
                isDraggingOver ? 'orange-surface-active scale-[1.01]' : 'glass-card'
              }`}
            >
              <div
                className={`mb-5 flex h-14 w-14 items-center justify-center rounded-2xl transition ${
                  isDraggingOver
                    ? 'bg-white text-[#FF5500] shadow-lg'
                    : 'orange-luminous group-hover:scale-105'
                }`}
              >
                <Upload className="h-6 w-6" strokeWidth={1.75} />
              </div>

              <p
                className={`text-lg font-semibold tracking-tight ${
                  isDraggingOver ? 'text-white' : 'text-[#111111]'
                }`}
              >
                Drop Signature Photos
              </p>
              <p
                className={`mt-1.5 text-xs font-medium ${
                  isDraggingOver ? 'text-white/90' : 'text-[#111111]/45'
                }`}
              >
                JPG · PNG · WEBP · HEIC · Paste
              </p>
            </button>
          </div>
        ) : (
          /* Result Grid */
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {items.map((item) => (
              <SignatureCard
                key={item.id}
                item={item}
                globalRemoveText={globalSettings.removeText}
                onOpenCrop={(id) => setActiveCropId(id)}
                onOpenErase={(id) => setActiveEraseId(id)}
                onRotate90={handleRotate90}
                onSensitivityChange={handleSensitivityChange}
                onToggleRemoveText={handleToggleCardRemoveText}
                onDownload={handleDownloadSingle}
                onRemove={handleRemove}
              />
            ))}
          </div>
        )}
      </main>

      {/* Drag-over overlay when items are already loaded */}
      {isDraggingOver && items.length > 0 && (
        <div className="pointer-events-none fixed inset-0 z-40 flex items-center justify-center bg-white/35 backdrop-blur-sm">
          <div className="orange-surface-active flex flex-col items-center rounded-[24px] px-12 py-10 text-white">
            <Upload className="mb-3 h-7 w-7" strokeWidth={2} />
            <span className="text-base font-semibold tracking-tight">Drop to Add</span>
          </div>
        </div>
      )}

      {/* Compact Global Floating Pill Bar */}
      {items.length > 0 && (
        <div className="fixed bottom-5 left-1/2 z-30 -translate-x-1/2 px-4">
          <div className="glass-panel flex flex-wrap items-center gap-3 rounded-2xl px-3.5 py-2 shadow-xl">
            {/* Ink Toggle */}
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#111111]/45">
                Ink
              </span>
              <div className="flex rounded-xl border border-black/[0.06] bg-white/60 p-0.5">
                {inkOptions.map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => handleGlobalChange({ inkMode: opt.key })}
                    className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                      globalSettings.inkMode === opt.key
                        ? 'orange-luminous'
                        : 'text-[#111111]/65 hover:text-[#111111]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-5 w-px bg-black/10" />

            {/* Space / Padding Selector */}
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#111111]/45">
                Space
              </span>
              <div className="flex rounded-xl border border-black/[0.06] bg-white/60 p-0.5">
                {paddingOptions.map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => handleGlobalChange({ paddingPreset: opt.key })}
                    className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                      globalSettings.paddingPreset === opt.key
                        ? 'orange-luminous'
                        : 'text-[#111111]/65 hover:text-[#111111]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-5 w-px bg-black/10" />

            {/* Pure Sign Toggle */}
            <button
              type="button"
              onClick={() => handleGlobalChange({ removeText: !globalSettings.removeText })}
              className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                globalSettings.removeText
                  ? 'orange-luminous'
                  : 'border border-black/10 bg-white/75 text-[#111111]/70 hover:bg-white hover:text-[#111111]'
              }`}
            >
              Pure Sign
            </button>

            <div className="h-5 w-px bg-black/10" />

            <button
              type="button"
              disabled={readyCount === 0 || isZipping}
              onClick={handleDownloadAllZip}
              className="orange-luminous inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isZipping ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
              ) : (
                <Download className="h-3.5 w-3.5" strokeWidth={2} />
              )}
              <span>Download All (.ZIP)</span>
            </button>
          </div>
        </div>
      )}

      {/* Manual Pre-Crop Modal */}
      {activeCropItem && (
        <ManualCropModal
          item={activeCropItem}
          hasNextInQueue={hasNextInQueue}
          onClose={() => setActiveCropId(null)}
          onApply={handleApplyCrop}
        />
      )}

      {/* Precision Erase Modal */}
      {activeEraseItem && (
        <EraseModal
          item={activeEraseItem}
          inkMode={globalSettings.inkMode}
          paddingPreset={globalSettings.paddingPreset}
          removeText={globalSettings.removeText}
          onClose={() => setActiveEraseId(null)}
          onApply={handleApplyErase}
        />
      )}
    </div>
  );
}

export default App;

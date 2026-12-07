import type { InkMode, NormalizedCropBox, OcrWordBox, PaddingPreset } from './engine/coreAlgorithm';

export type WorkflowMode = 'auto' | 'manual';

export type ItemStatus = 'pending_crop' | 'processing' | 'done' | 'error';

export interface SignatureItem {
  id: string;
  filename: string;
  baseName: string;
  srcRgba: Uint8ClampedArray;
  srcWidth: number;
  srcHeight: number;
  srcPreviewUrl: string;

  status: ItemStatus;
  errorMsg?: string;
  jobToken: number;

  // Per-item processing parameters
  sensitivity: number;
  manualRotate: number;
  preRotate: number;
  cropBox: NormalizedCropBox | null;
  removeTextOverride: boolean | null;

  // Cached OCR word boxes per (preRotate, cropBox)
  ocrWords: OcrWordBox[] | null;
  ocrCacheKey: string;

  // Non-destructive manual erase mask in canonical (pre-rotation, pre-pad) frame
  eraseMask: Uint8Array | null;
  eraseMaskWidth: number;
  eraseMaskHeight: number;
  autoRetrim: boolean;

  // Output PNG result
  outputUrl?: string;
  outputBlob?: Blob;
  outputWidth?: number;
  outputHeight?: number;
  autoRotated?: boolean;
}

export interface GlobalSettings {
  inkMode: InkMode;
  paddingPreset: PaddingPreset;
  removeText: boolean;
}

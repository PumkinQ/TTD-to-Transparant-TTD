import type { InkMode, NormalizedCropBox, PaddingPreset } from './engine/coreAlgorithm';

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
}

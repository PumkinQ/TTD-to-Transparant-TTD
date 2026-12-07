import type { EraseModalSeed, NormalizedCropBox, OcrPrepResult, ProcessOptions } from './coreAlgorithm';
import type {
  WorkerErrorResponse,
  WorkerOcrPrepSuccessResponse,
  WorkerSeedSuccessResponse,
  WorkerSuccessResponse,
} from './processor.worker';

export interface DecodedSource {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  previewUrl: string;
}

export interface ProcessedImageResult {
  blob: Blob;
  url: string;
  width: number;
  height: number;
  autoRotated: boolean;
  autoCutoff: number;
}

const MAX_PROCESSING_DIM = 2200;

async function convertHeicIfNeeded(file: File): Promise<Blob> {
  const lower = file.name.toLowerCase();
  const isHeic =
    lower.endsWith('.heic') ||
    lower.endsWith('.heif') ||
    file.type === 'image/heic' ||
    file.type === 'image/heif';

  if (!isHeic) return file;

  const { default: heic2any } = await import('heic2any');
  const converted = await heic2any({ blob: file, toType: 'image/png' });
  return Array.isArray(converted) ? converted[0] : converted;
}

/** Decode any supported image with EXIF orientation applied and return RGBA buffer + preview URL. */
export async function decodeImageWithExif(file: File): Promise<DecodedSource> {
  const blob = await convertHeicIfNeeded(file);

  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    bitmap = await createImageBitmap(blob);
  }

  let targetW = bitmap.width;
  let targetH = bitmap.height;
  const maxDim = Math.max(targetW, targetH);
  if (maxDim > MAX_PROCESSING_DIM) {
    const scale = MAX_PROCESSING_DIM / maxDim;
    targetW = Math.round(targetW * scale);
    targetH = Math.round(targetH * scale);
  }

  const canvas = document.createElement('canvas');
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    bitmap.close();
    throw new Error('Could not initialize 2D canvas context');
  }
  ctx.drawImage(bitmap, 0, 0, targetW, targetH);
  bitmap.close();

  const imgData = ctx.getImageData(0, 0, targetW, targetH);
  const previewBlob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('Failed to encode original preview'))),
      'image/jpeg',
      0.92
    );
  });

  return {
    rgba: new Uint8ClampedArray(imgData.data),
    width: targetW,
    height: targetH,
    previewUrl: URL.createObjectURL(previewBlob),
  };
}

export async function encodeRgbaToPngBlob(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not initialize PNG export canvas');
  const clamped = new Uint8ClampedArray(rgba);
  ctx.putImageData(new ImageData(clamped, width, height), 0, 0);

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png');
  });
}

class SignatureWorkerRunner {
  private worker: Worker | null = null;
  private pendingProcess = new Map<
    string,
    {
      jobToken: number;
      resolve: (res: ProcessedImageResult) => void;
      reject: (err: Error) => void;
    }
  >();
  private pendingSeed = new Map<
    string,
    {
      resolve: (seed: EraseModalSeed) => void;
      reject: (err: Error) => void;
    }
  >();
  private pendingOcrPrep = new Map<
    string,
    {
      resolve: (prep: OcrPrepResult) => void;
      reject: (err: Error) => void;
    }
  >();

  private getWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./processor.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = async (
        event: MessageEvent<
          | WorkerSuccessResponse
          | WorkerSeedSuccessResponse
          | WorkerOcrPrepSuccessResponse
          | WorkerErrorResponse
        >
      ) => {
        const data = event.data;
        const key = `${data.id}::${data.jobToken}`;

        if (data.type === 'ocr_prep') {
          const entry = this.pendingOcrPrep.get(key);
          if (!entry) return;
          this.pendingOcrPrep.delete(key);
          if (!data.ok) {
            entry.reject(new Error(data.error));
            return;
          }
          entry.resolve(data.prep);
          return;
        }

        if (data.type === 'erase_seed') {
          const entry = this.pendingSeed.get(key);
          if (!entry) return;
          this.pendingSeed.delete(key);
          if (!data.ok) {
            entry.reject(new Error(data.error));
            return;
          }
          entry.resolve(data.seed);
          return;
        }

        const entry = this.pendingProcess.get(key);
        if (!entry) return;
        this.pendingProcess.delete(key);

        if (!data.ok) {
          entry.reject(new Error(data.error));
          return;
        }
        try {
          const rgba = new Uint8ClampedArray(data.buffer);
          const blob = await encodeRgbaToPngBlob(rgba, data.width, data.height);
          const url = URL.createObjectURL(blob);
          entry.resolve({
            blob,
            url,
            width: data.width,
            height: data.height,
            autoRotated: data.autoRotated,
            autoCutoff: data.autoCutoff,
          });
        } catch (err) {
          entry.reject(err instanceof Error ? err : new Error('PNG conversion failed'));
        }
      };
      this.worker.onerror = (err) => {
        for (const [, entry] of this.pendingProcess) {
          entry.reject(new Error(err.message || 'Worker error'));
        }
        for (const [, entry] of this.pendingSeed) {
          entry.reject(new Error(err.message || 'Worker error'));
        }
        for (const [, entry] of this.pendingOcrPrep) {
          entry.reject(new Error(err.message || 'Worker error'));
        }
        this.pendingProcess.clear();
        this.pendingSeed.clear();
        this.pendingOcrPrep.clear();
      };
    }
    return this.worker;
  }

  run(
    id: string,
    jobToken: number,
    srcRgba: Uint8ClampedArray,
    width: number,
    height: number,
    options: ProcessOptions
  ): Promise<ProcessedImageResult> {
    const worker = this.getWorker();
    const copy = new Uint8ClampedArray(srcRgba);
    const key = `${id}::${jobToken}`;

    // Clone eraseMask so caller's state buffer is never transferred/detached
    const safeOptions: ProcessOptions = options.eraseMask
      ? { ...options, eraseMask: new Uint8Array(options.eraseMask) }
      : options;

    return new Promise<ProcessedImageResult>((resolve, reject) => {
      this.pendingProcess.set(key, { jobToken, resolve, reject });
      worker.postMessage(
        {
          type: 'process',
          id,
          jobToken,
          buffer: copy.buffer,
          width,
          height,
          options: safeOptions,
        },
        [copy.buffer]
      );
    });
  }

  buildEraseSeed(
    id: string,
    srcRgba: Uint8ClampedArray,
    width: number,
    height: number,
    options: ProcessOptions
  ): Promise<EraseModalSeed> {
    const worker = this.getWorker();
    const copy = new Uint8ClampedArray(srcRgba);
    const seedToken = Date.now() + Math.floor(Math.random() * 1000);
    const key = `${id}::${seedToken}`;

    const safeOptions: ProcessOptions = options.eraseMask
      ? { ...options, eraseMask: new Uint8Array(options.eraseMask) }
      : options;

    return new Promise<EraseModalSeed>((resolve, reject) => {
      this.pendingSeed.set(key, { resolve, reject });
      worker.postMessage(
        {
          type: 'erase_seed',
          id,
          jobToken: seedToken,
          buffer: copy.buffer,
          width,
          height,
          options: safeOptions,
        },
        [copy.buffer]
      );
    });
  }

  prepareOcr(
    id: string,
    srcRgba: Uint8ClampedArray,
    width: number,
    height: number,
    preRotate: number,
    cropBox?: NormalizedCropBox | null
  ): Promise<OcrPrepResult> {
    const worker = this.getWorker();
    const copy = new Uint8ClampedArray(srcRgba);
    const prepToken = Date.now() + Math.floor(Math.random() * 10000);
    const key = `${id}::${prepToken}`;

    return new Promise<OcrPrepResult>((resolve, reject) => {
      this.pendingOcrPrep.set(key, { resolve, reject });
      worker.postMessage(
        {
          type: 'ocr_prep',
          id,
          jobToken: prepToken,
          buffer: copy.buffer,
          width,
          height,
          preRotate,
          cropBox,
        },
        [copy.buffer]
      );
    });
  }
}

export const signatureRunner = new SignatureWorkerRunner();

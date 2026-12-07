import {
  buildEraseModalSeed,
  prepareOcrInput,
  processSignatureBuffer,
  type EraseModalSeed,
  type NormalizedCropBox,
  type OcrPrepResult,
  type ProcessOptions,
} from './coreAlgorithm';

export interface ProcessWorkerRequest {
  type?: 'process';
  id: string;
  jobToken: number;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  options: ProcessOptions;
}

export interface EraseSeedWorkerRequest {
  type: 'erase_seed';
  id: string;
  jobToken: number;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  options: ProcessOptions;
}

export interface OcrPrepWorkerRequest {
  type: 'ocr_prep';
  id: string;
  jobToken: number;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  preRotate: number;
  cropBox?: NormalizedCropBox | null;
}

export type WorkerRequest = ProcessWorkerRequest | EraseSeedWorkerRequest | OcrPrepWorkerRequest;

export interface WorkerSuccessResponse {
  type: 'process';
  id: string;
  jobToken: number;
  ok: true;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  autoRotated: boolean;
  autoCutoff: number;
}

export interface WorkerSeedSuccessResponse {
  type: 'erase_seed';
  id: string;
  jobToken: number;
  ok: true;
  seed: EraseModalSeed;
}

export interface WorkerOcrPrepSuccessResponse {
  type: 'ocr_prep';
  id: string;
  jobToken: number;
  ok: true;
  prep: OcrPrepResult;
}

export interface WorkerErrorResponse {
  type: 'process' | 'erase_seed' | 'ocr_prep';
  id: string;
  jobToken: number;
  ok: false;
  error: string;
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  const reqType = req.type ?? 'process';
  try {
    const src = new Uint8ClampedArray(req.buffer);

    if (reqType === 'ocr_prep') {
      const r = req as OcrPrepWorkerRequest;
      const prep = prepareOcrInput(src, r.width, r.height, r.preRotate, r.cropBox);
      const msg: WorkerOcrPrepSuccessResponse = {
        type: 'ocr_prep',
        id: r.id,
        jobToken: r.jobToken,
        ok: true,
        prep,
      };
      (self as unknown as Worker).postMessage(msg, [prep.normGray.buffer]);
      return;
    }

    if (reqType === 'erase_seed') {
      const r = req as EraseSeedWorkerRequest;
      const seed = buildEraseModalSeed(src, r.width, r.height, r.options);
      const msg: WorkerSeedSuccessResponse = {
        type: 'erase_seed',
        id: r.id,
        jobToken: r.jobToken,
        ok: true,
        seed,
      };
      (self as unknown as Worker).postMessage(msg, [
        seed.preErasedRgba.buffer,
        seed.maskAlpha.buffer,
        seed.initialModalAlpha.buffer,
        seed.autoModalAlpha.buffer,
        seed.baseMaskRotated.buffer,
      ]);
      return;
    }

    const r = req as ProcessWorkerRequest;
    const result = processSignatureBuffer(src, r.width, r.height, r.options);
    const outCopy = new Uint8ClampedArray(result.rgba);
    const msg: WorkerSuccessResponse = {
      type: 'process',
      id: r.id,
      jobToken: r.jobToken,
      ok: true,
      buffer: outCopy.buffer,
      width: result.width,
      height: result.height,
      autoRotated: result.autoRotated,
      autoCutoff: result.autoCutoff,
    };
    (self as unknown as Worker).postMessage(msg, [outCopy.buffer]);
  } catch (err) {
    const msg: WorkerErrorResponse = {
      type: reqType,
      id: req.id,
      jobToken: req.jobToken,
      ok: false,
      error: err instanceof Error ? err.message : 'Processing failed',
    };
    (self as unknown as Worker).postMessage(msg);
  }
};

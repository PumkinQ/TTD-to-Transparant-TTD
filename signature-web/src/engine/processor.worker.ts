import { processSignatureBuffer, type ProcessOptions } from './coreAlgorithm';

export interface WorkerRequest {
  id: string;
  jobToken: number;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  options: ProcessOptions;
}

export interface WorkerSuccessResponse {
  id: string;
  jobToken: number;
  ok: true;
  buffer: ArrayBuffer;
  width: number;
  height: number;
  autoRotated: boolean;
  autoCutoff: number;
}

export interface WorkerErrorResponse {
  id: string;
  jobToken: number;
  ok: false;
  error: string;
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { id, jobToken, buffer, width, height, options } = event.data;
  try {
    const src = new Uint8ClampedArray(buffer);
    const result = processSignatureBuffer(src, width, height, options);
    const outCopy = new Uint8ClampedArray(result.rgba);
    const msg: WorkerSuccessResponse = {
      id,
      jobToken,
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
      id,
      jobToken,
      ok: false,
      error: err instanceof Error ? err.message : 'Processing failed',
    };
    (self as unknown as Worker).postMessage(msg);
  }
};

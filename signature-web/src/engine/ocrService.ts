import { createWorker, OEM, PSM, type Worker as TesseractWorker } from 'tesseract.js';
import type { OcrWordBox } from './coreAlgorithm';

class PersistentOcrService {
  private workerPromise: Promise<TesseractWorker> | null = null;
  private queue: Promise<void> = Promise.resolve();

  private getWorker(): Promise<TesseractWorker> {
    if (!this.workerPromise) {
      this.workerPromise = (async () => {
        const worker = await createWorker('eng', OEM.LSTM_ONLY, {
          logger: () => {},
        });
        await worker.setParameters({
          tessedit_pageseg_mode: PSM.SPARSE_TEXT,
          user_defined_dpi: '150',
        });
        return worker;
      })().catch((err) => {
        this.workerPromise = null;
        throw err;
      });
    }
    return this.workerPromise;
  }

  /**
   * Run OCR on an illumination-normalized grayscale canvas (rotated upright if vertical),
   * mapping detected word bounding boxes back to canonical (w x h) coordinates.
   */
  detectWords(
    normGray: Uint8ClampedArray,
    w: number,
    h: number,
    rotate90CcwForOcr: boolean
  ): Promise<OcrWordBox[]> {
    const task = this.queue.then(async () => {
      try {
        const worker = await this.getWorker();

        // Build grayscale Canvas in upright reading orientation
        const ocrW = rotate90CcwForOcr ? h : w;
        const ocrH = rotate90CcwForOcr ? w : h;

        const maxOcrDim = 1400;
        const scale = Math.max(ocrW, ocrH) > maxOcrDim ? maxOcrDim / Math.max(ocrW, ocrH) : 1;
        const cw = Math.max(16, Math.round(ocrW * scale));
        const ch = Math.max(16, Math.round(ocrH * scale));

        const srcCanvas = document.createElement('canvas');
        srcCanvas.width = ocrW;
        srcCanvas.height = ocrH;
        const sCtx = srcCanvas.getContext('2d');
        if (!sCtx) return [];

        const imgData = sCtx.createImageData(ocrW, ocrH);
        const dst = imgData.data;

        if (!rotate90CcwForOcr) {
          for (let i = 0; i < ocrW * ocrH; i++) {
            const v = normGray[i];
            const idx = i * 4;
            dst[idx] = v;
            dst[idx + 1] = v;
            dst[idx + 2] = v;
            dst[idx + 3] = 255;
          }
        } else {
          // 90 CCW: (ox, oy) -> (nx = oy, ny = w - 1 - ox)
          for (let oy = 0; oy < h; oy++) {
            for (let ox = 0; ox < w; ox++) {
              const v = normGray[oy * w + ox];
              const nx = oy;
              const ny = w - 1 - ox;
              const idx = (ny * ocrW + nx) * 4;
              dst[idx] = v;
              dst[idx + 1] = v;
              dst[idx + 2] = v;
              dst[idx + 3] = 255;
            }
          }
        }
        sCtx.putImageData(imgData, 0, 0);

        let ocrCanvas = srcCanvas;
        if (scale < 1) {
          ocrCanvas = document.createElement('canvas');
          ocrCanvas.width = cw;
          ocrCanvas.height = ch;
          const dCtx = ocrCanvas.getContext('2d');
          if (dCtx) {
            dCtx.drawImage(srcCanvas, 0, 0, cw, ch);
          }
        }

        const { data } = await worker.recognize(ocrCanvas, {}, { blocks: true });
        const invScale = 1 / scale;
        const words: OcrWordBox[] = [];

        if (data.blocks) {
          for (const block of data.blocks) {
            for (const para of block.paragraphs) {
              for (const line of para.lines) {
                for (const word of line.words) {
                  const bx0 = word.bbox.x0 * invScale;
                  const by0 = word.bbox.y0 * invScale;
                  const bx1 = word.bbox.x1 * invScale;
                  const by1 = word.bbox.y1 * invScale;

                  if (!rotate90CcwForOcr) {
                    words.push({
                      text: word.text,
                      confidence: word.confidence,
                      x1: Math.max(0, Math.floor(bx0)),
                      y1: Math.max(0, Math.floor(by0)),
                      x2: Math.min(w, Math.ceil(bx1)),
                      y2: Math.min(h, Math.ceil(by1)),
                    });
                  } else {
                    // Inverse of 90 CCW: nx = oy, ny = w - 1 - ox  =>  ox = w - 1 - ny, oy = nx
                    const ox1 = Math.max(0, Math.floor(w - by1));
                    const ox2 = Math.min(w, Math.ceil(w - by0));
                    const oy1 = Math.max(0, Math.floor(bx0));
                    const oy2 = Math.min(h, Math.ceil(bx1));
                    words.push({
                      text: word.text,
                      confidence: word.confidence,
                      x1: ox1,
                      y1: oy1,
                      x2: ox2,
                      y2: oy2,
                    });
                  }
                }
              }
            }
          }
        }

        return words;
      } catch {
        // Gracefully degrade to non-OCR heuristics if WASM/traineddata fails offline
        return [];
      }
    });

    this.queue = task.then(
      () => undefined,
      () => undefined
    );
    return task;
  }
}

export const ocrService = new PersistentOcrService();

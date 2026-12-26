/**
 * Promise-based RPC client for `src/worker/ocr-worker.js`.
 */

export class OcrWorkerClient {
  constructor(workerUrl = './src/worker/ocr-worker.js') {
    this.worker = new Worker(workerUrl);
    this.nextId = 1;
    this.pending = new Map();

    this.worker.onmessage = (event) => {
      const { id, type, payload, error } = event.data || {};
      const entry = this.pending.get(id);
      if (!entry) return;

      if (type === 'PROGRESS') {
        if (entry.onProgress) entry.onProgress(payload);
        return;
      }

      this.pending.delete(id);
      if (type === 'RESULT') {
        entry.resolve(payload);
      } else {
        const err = new Error(error?.message || 'Worker error');
        if (error?.stack) err.workerStack = error.stack;
        entry.reject(err);
      }
    };

    this.worker.onerror = (err) => {
      const message = err?.message || 'Unhandled Web Worker error';
      for (const [, entry] of this.pending) {
        entry.reject(new Error(message));
      }
      this.pending.clear();
    };
  }

  _call(type, payload, { transfer = [], onProgress = null } = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  init(config, onProgress) {
    const pageBaseUrl = new URL('./', window.location.href).href;
    return this._call('INIT', { config, pageBaseUrl }, { onProgress });
  }

  async processScan(blob, options, onProgress) {
    const imageBuffer = await blob.arrayBuffer();
    return this._call(
      'PROCESS_SCAN',
      {
        imageBuffer,
        options: { ...options, mimeType: blob.type || 'image/png' },
      },
      { transfer: [imageBuffer], onProgress }
    );
  }

  rescoreSpecies(options) {
    return this._call('RESCORE_SPECIES', options);
  }

  runEmptyFixturesTest() {
    return this._call('RUN_EMPTY_FIXTURES_TEST', {});
  }

  terminate() {
    this.worker.terminate();
    this.pending.clear();
  }
}

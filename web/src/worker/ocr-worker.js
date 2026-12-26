/**
 * Classic Web Worker bootstrap for PS-4 OCR.
 *
 * Uses a classic worker so `opencv.js` (UMD/WASM) loads cleanly via `importScripts`
 * with zero `eval`/`new Function`, while ES modules (`ort.wasm.min.mjs` and
 * `./pipeline.js`) load via standard dynamic `import()`.
 */

let pipeline = null;

function resolveUrl(relPath) {
  return new URL(relPath, self.location.href).href;
}

async function loadOpenCv(opencvUrl) {
  if (self.cv && typeof self.cv.Mat === 'function') {
    if (typeof self.cv.then === 'function') delete self.cv.then;
    return self.cv;
  }
  self.importScripts(opencvUrl);
  const cvObj = self.cv;
  if (!cvObj) {
    throw new Error('OpenCV.js failed to expose global `cv` in Web Worker.');
  }
  if (typeof cvObj.Mat === 'function') {
    if (typeof cvObj.then === 'function') delete cvObj.then;
    return cvObj;
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for OpenCV.js WASM init.')), 30000);
    const finish = (mod) => {
      clearTimeout(timer);
      // Emscripten's legacy Module.then returns Module without deleting .then,
      // which causes JS Promise resolution (`await`) to loop forever unless deleted.
      if (mod && typeof mod.then === 'function') {
        delete mod.then;
      }
      resolve(mod);
    };
    if (typeof cvObj.then === 'function') {
      cvObj.then(finish);
    } else {
      const prev = cvObj.onRuntimeInitialized;
      cvObj.onRuntimeInitialized = () => {
        if (prev) prev();
        finish(cvObj);
      };
    }
  });
}

function sendProgress(id, payload) {
  self.postMessage({ type: 'PROGRESS', id, payload });
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === 'INIT') {
      const config = payload.config;
      sendProgress(id, { stage: 'wasm', pct: 2, message: 'Initializing OpenCV.js & ONNXRuntime Web WASM...' });

      // Paths in config are relative to the page root (`web/`); worker is at `web/src/worker/ocr-worker.js`
      const pageBase = payload.pageBaseUrl || new URL('../../', self.location.href).href;
      const absConfig = {
        ...config,
        assetBaseUrl: new URL(config.assetBaseUrl.replace(/\/?$/, '/'), pageBase).href.replace(/\/$/, ''),
        modelBaseUrl: new URL(config.modelBaseUrl.replace(/\/?$/, '/'), pageBase).href.replace(/\/$/, ''),
        vendorBaseUrl: new URL(config.vendorBaseUrl.replace(/\/?$/, '/'), pageBase).href.replace(/\/$/, ''),
      };

      const opencvUrl = `${absConfig.vendorBaseUrl}/opencv/opencv.js`;
      const ortUrl = `${absConfig.vendorBaseUrl}/ort/ort.wasm.min.mjs`;

      const [cv, ort, { Ps4OcrPipeline }] = await Promise.all([
        loadOpenCv(opencvUrl),
        import(ortUrl),
        import(resolveUrl('./pipeline.js')),
      ]);

      pipeline = new Ps4OcrPipeline({ cv, ort });
      const info = await pipeline.init(absConfig, (p) => sendProgress(id, p));
      self.postMessage({ type: 'RESULT', id, payload: info });
      return;
    }

    if (!pipeline) {
      throw new Error('Worker not initialized. Send INIT first.');
    }

    if (type === 'PROCESS_SCAN') {
      const result = await pipeline.processScan(
        payload.imageBuffer || payload.blob,
        payload.options || {},
        (p) => sendProgress(id, p)
      );
      // Transfer alignedGray buffer zero-copy back to main thread
      const transfer = result.alignedGray?.buffer ? [result.alignedGray.buffer] : [];
      self.postMessage({ type: 'RESULT', id, payload: result }, transfer);
      return;
    }

    if (type === 'RESCORE_SPECIES') {
      const result = pipeline.rescoreSpecies(payload || {});
      self.postMessage({ type: 'RESULT', id, payload: result });
      return;
    }

    if (type === 'RUN_EMPTY_FIXTURES_TEST') {
      const result = await pipeline.runEmptyFixturesVerification();
      self.postMessage({ type: 'RESULT', id, payload: result });
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      type: 'ERROR',
      id,
      error: {
        message: err?.message || String(err),
        stack: err?.stack || '',
      },
    });
  }
};

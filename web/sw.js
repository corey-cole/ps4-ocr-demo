/**
 * Offline-capable Service Worker for the PS-4 Browser OCR Demo.
 *
 * Strategy:
 * - Heavy static assets (/assets/vendor, /assets/models, /assets/*.json,
 *   /assets/*.png): Cache-First (instant offline load; keyed by manifest.json).
 * - App shell (index.html, styles.css, src JS/worker modules): Network-First with
 *   Cache Fallback so UI/worker updates take effect immediately when online while
 *   still working 100% offline with zero external requests.
 */

const SHELL_FILES = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-maskable-512.png',
  './styles.css',
  './src/config.js',
  './src/app.js',
  './src/state.js',
  './src/checksums.js',
  './src/csv.js',
  './src/worker-client.js',
  './src/worker/ocr-worker.js',
  './src/worker/pipeline.js',
  './src/worker/align.js',
  './src/worker/preprocess.js',
  './src/worker/scoring.js',
  './src/worker/ppocr.js',
  './assets/manifest.json',
];

let activeCacheName = 'ps4-ocr-shell-v2';

async function resolveCachePlan() {
  try {
    const resp = await fetch('./assets/manifest.json', { cache: 'no-cache' });
    if (resp.ok) {
      const manifest = await resp.json();
      const cacheName = manifest.cacheVersion || activeCacheName;
      const assetFiles = Object.keys(manifest.files || {}).map((rel) => `./assets/${rel}`);
      return { cacheName, urls: [...SHELL_FILES, ...assetFiles] };
    }
  } catch {
    // Offline during SW update — keep fallback shell list
  }
  return { cacheName: activeCacheName, urls: SHELL_FILES };
}

function isImmutableAssetPath(pathname) {
  // Keep heavy WASM/ONNX/PNG/vendor assets Cache-First; treat small JSON config/bbox
  // files under /assets/ as Network-First (with Cache Fallback) so deploys never serve
  // stale schemas on a normal reload.
  return pathname.includes('/assets/') && !pathname.endsWith('.json');
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    (async () => {
      const { cacheName, urls } = await resolveCachePlan();
      activeCacheName = cacheName;
      const cache = await caches.open(cacheName);
      await Promise.all(
        urls.map(async (url) => {
          try {
            const resp = await fetch(url, { cache: 'reload' });
            if (resp.ok) {
              await cache.put(url, resp);
            }
          } catch {
            // Ignore transient fetch failure; runtime fetch handler will cache on demand
          }
        })
      );
      await self.skipWaiting();
    })()
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const { cacheName } = await resolveCachePlan();
      activeCacheName = cacheName;
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => k.startsWith('ps4-ocr-') && k !== activeCacheName)
          .map((k) => caches.delete(k))
      );
      await self.clients.claim();
    })()
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (isImmutableAssetPath(url.pathname)) {
    // Cache-First for large WASM / ONNX / precomputed feature assets
    event.respondWith(
      (async () => {
        const cached = await caches.match(req, { ignoreSearch: false });
        if (cached) return cached;
        const resp = await fetch(req);
        if (resp && resp.ok && resp.type === 'basic') {
          const cache = await caches.open(activeCacheName);
          cache.put(req, resp.clone()).catch(() => {});
        }
        return resp;
      })()
    );
    return;
  }

  // Network-First with Cache Fallback for app shell HTML/CSS/JS so deploys & edits
  // appear immediately while still functioning 100% offline.
  event.respondWith(
    (async () => {
      try {
        const resp = await fetch(req, { cache: 'no-cache' });
        if (resp && resp.ok && resp.type === 'basic') {
          const cache = await caches.open(activeCacheName);
          cache.put(req, resp.clone()).catch(() => {});
        }
        return resp;
      } catch {
        const cached = await caches.match(req, { ignoreSearch: false });
        if (cached) return cached;
        throw new Error(`Offline and uncached: ${url.pathname}`);
      }
    })()
  );
});

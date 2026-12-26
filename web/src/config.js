/**
 * Central configuration for the PS-4 browser OCR demo.
 *
 * Hosting note (Cloudflare Workers Static Assets / R2):
 * - By default all static assets (WASM runtimes, ONNX models, precomputed PS-4
 *   template features) are served same-origin under `./assets` so COOP/COEP works
 *   with zero CORS issues and the Service Worker caches everything for offline use.
 * - To host ONNX models on Cloudflare R2 while serving HTML/JS from Workers/Pages,
 *   override `modelBaseUrl` (with CORS + `Cross-Origin-Resource-Policy: cross-origin`
 *   enabled on the R2 bucket).
 */
export const APP_CONFIG = Object.freeze({
  assetBaseUrl: './assets',
  modelBaseUrl: './assets/models',
  vendorBaseUrl: './assets/vendor',
  defaultCaptureMode: 'auto', // 'auto' | 'scanner' | 'camera'
  defaultAlignAlgorithm: 'brisk', // 'brisk' (half-scale 2000 kps) | 'orb' (full-scale 1500 kps)
  defaultReviewThreshold: 0.85,
  defaultRowScope: 15, // 15 matches clc_test_scan.png & main.py; user can switch to 20 or 120
  defaultPriorAlpha: 0.35,
  defaultVisualFloor: 0.15,
  topKCandidates: 5,
});

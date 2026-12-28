# Regional Observer PS-4 OCR Demo

> **Live Browser Demo / Offline PWA (100% client-side, zero uploads):** [https://ps4-ocr-demo.corey-cole.workers.dev](https://ps4-ocr-demo.corey-cole.workers.dev)
> Try it directly in Chrome (or install it to your phone/desktop home screen as an offline Progressive Web App) with the built-in sample scan or your own PS-4 scan / phone photo—all OpenCV WASM registration and `PARSeq-tiny` ONNX inference run locally on your device.

This repository contains a proof-of-concept demonstrating local, offline CPU handwriting recognition of observer workbooks.
It integrates the following technologies:

* [OpenCV](https://github.com/opencv/opencv) (via `regional-observer-workbook`) for image alignment to an original document and bounding box extraction
* [ONNX Runtime](https://onnxruntime.ai/) for lightweight, PyTorch-free CPU inference
* [PARSeq-tiny](https://github.com/baudm/parseq) (Apache 2.0, ~6M parameters) exported to dynamic INT8 ONNX (~15.5 MB total across both models):
  * `models/parseq_tiny_fao_vocab_int8.onnx` (~6.5 MB): single-call closed-vocabulary scorer over the valid 3-letter FAO species codes in `fao_vocab.txt`, returning exact posterior probabilities
  * `models/parseq_tiny_ar_int8.onnx` (~9.1 MB): unconstrained autoregressive decoder for 1–3 digit handwritten lengths and column/page checksum verification
* [PP-OCRv6_tiny](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx) (Apache 2.0, 6.24 MB FP32 ONNX total, pure ONNXRuntime + OpenCV with zero `paddleocr` dependency):
  * `models/ppocrv6_tiny_det.onnx` (1.78 MB) + `models/ppocrv6_tiny_rec.onnx` (4.46 MB) + `models/ppocrv6_dict.json`: free-text form header fields (`observer-name`, `vessel-name`, `trip-id`) and multiline `sampling-protocol-comments`

> **Model Routing Note (`PARSeq-tiny` vs. `PP-OCRv6_tiny` on `Page ___ of ___`):**
> `PP-OCRv6_tiny_det` is a DBNet text-*line* detector trained to find multi-character horizontal lines; on isolated single-digit vertical strokes such as a handwritten `1` (e.g., `PAGE 1 OF 6` or `PAGE 1 OF 1`), DBNet frequently drops the lone stroke (`det_boxes = []`) and returns only the second number (`"6"`). Because `PARSeq-tiny` + our OpenCV connected-component filter is already loaded for length and checksum recognition, the `page` field's left/right halves are routed through `PARSeq-tiny` instead—recovering `"1 of 6"` and `"1 of 1"` cleanly while reserving `PP-OCRv6_tiny` for multi-character words and multiline comments.

When the sample script is executed against the test scan (`clc_test_scan.png`), full end-to-end execution (form alignment, model loading, and inference for all 15 rows) takes **~1.1 seconds on CPU** (~0.8s OCR including model load) with no GPU, PyTorch, or Hugging Face Transformers required at runtime.

```
INFO:regional_observer_workbook.operations:Inlier ratio: 40.00%
INFO:__main__:Loaded 15 rows from the first column
INFO:__main__:Loading PARSeq-tiny INT8 FAO species code model (ONNXRuntime CPU)...
INFO:__main__:Performing species code inference
INFO:__main__:Loading PARSeq-tiny INT8 numeric recognition model (ONNXRuntime CPU)...
INFO:__main__:Performing length inference
INFO:__main__:Completed OCR inference for 15 rows in 836 ms (total 1130 ms)
```

The file `output.csv` records the results of the run above. All 14 populated species codes (99.6%–100% confidence) and all 14 numeric lengths (96.5%–99.9% confidence) are recognized accurately. The 15th row is intentionally blank, reflected by its very low species confidence (`0.0815`) and `0.0000` numeric confidence:

```
SKJ,0.9998,43,0.9976
SKJ,1.0000,43,0.9861
SKJ,1.0000,44,0.9950
SKJ,0.9998,38,0.9683
YFT,0.9998,45,0.9816
YFT,1.0000,40,0.9982
YFT,0.9998,53,0.9649
YFT,0.9999,47,0.9994
SKJ,0.9957,40,0.9989
SKJ,0.9998,41,0.9836
BET,1.0000,102,0.9983
BET,1.0000,98,0.9903
FAW,0.9998,32,0.9972
MAK,1.0000,85,0.9915
BET,0.0815,0,0.0000 # Blank row: 8.2% species confidence (visual-floor gated), 0.0% numeric confidence
```

## Running the demo

### Prerequisites

* Python 3.12
* [uv](https://docs.astral.sh/uv/) for dependency management

### 1. One-time model export (generates `models/*.onnx`)

The exported `.onnx` weights are not tracked in git. Generate them once in a temporary export environment (or transfer the generated `models/` directory to an offline machine):

```bash
uv venv -p 3.12 .venv-export
uv pip install --python .venv-export/bin/python -r requirements-export.txt
.venv-export/bin/python export_models.py
```

This creates:
* `models/parseq_tiny_fao_vocab_int8.onnx` (~6.5 MB)
* `models/parseq_tiny_ar_int8.onnx` (~9.1 MB)
* `models/metadata.json`

To update the closed FAO species code vocabulary, edit `fao_vocab.txt` and re-run `export_models.py`.

### 2. Runtime setup (CPU-only, no PyTorch required)

```bash
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 3. Execution

The script reads `clc_test_scan.png` and writes `output.csv`:

```bash
.venv/bin/python main.py
.venv/bin/python main.py --align brisk
.venv/bin/python main.py --align brisk --input path/to/scan.png --output out.csv
```

Alignment uses the precomputed PS-4 Rev. 2018 template keypoints & descriptors packaged in `regional-observer-workbook>=1.0.0` (`page1.features.json`) and supports two selectable modes:
* `--align orb` *(default)*: full-scale (`1.0×`) ORB with 1,500 keypoints (`BFMatcher` top 20% + RANSAC)
* `--align brisk`: half-scale (`0.5×`) BRISK with top 2,000 keypoints (`BFMatcher` mutual cross-check + RANSAC, ~2.3× faster alignment in native OpenCV)

By default, species code decoding applies smoothed frequency priors from `fao_priors.json` (weighted toward common purse-seine target species `SKJ`, `YFT`, and `BET`, with a `default_weight` floor so clearly written uncommon species still win) and guards blank/smudged cells with a visual-likelihood floor (`visual_floor`). Replace the weights in `fao_priors.json` with your actual historical corpus counts when available, or tune/disable priors at runtime:

```bash
.venv/bin/python main.py --prior-alpha 0.25
.venv/bin/python main.py --no-priors
```

The example scan (`clc_test_scan.png`) is a 2018 revision PS-4 document scanner image. For **phone-captured photos** (e.g., Moto G Power XT2617V), use `--mode camera` (or `--mode auto`) with `--align brisk`:

```bash
# Phone photo pipeline (page-quad rectification + shadow flattening + BRISK + grid snapping)
.venv/bin/python main.py --mode camera --align brisk --input photo.jpg --output out.csv --debug-dir /tmp/ps4-debug

# Run with optional lens undistortion (profile built via regional_observer_workbook.camera_calibration)
.venv/bin/python main.py --mode camera --align brisk \
    --camera-cal models/moto_g_power_xt2617v.cal.json \
    --input photo.jpg --output out.csv
```

`--debug-dir` saves numbered intermediate PNGs (`01_detected_quad.png` through `05_snapped_grid_overlay.png`) to inspect each registration stage visually.

The output CSV uses the schema below:

```
species_code,species_confidence,length,length_confidence
```

* **`species_confidence`:** Prior-adjusted closed-vocabulary posterior probability (`softmax(seq_scores + alpha * log_prior)`), scaled down proportionally when the unweighted per-character visual likelihood (`exp(char_sums / 3)`) falls below `visual_floor` so blank or smudged cells cannot receive inflated confidence from the prior.
* **`length_confidence`:** Joint character probability across the recognized digits. Before numeric OCR runs, `preprocess_numeric_cell` applies a non-destructive connected-component stroke filter (rejecting paper texture, specks, dashes, diagonal strike-through lines, and short border smudges) and strict 1–3 digit integer validation so empty or noisy cells return `0, 0.0000`.

### Tests

Run the unit and regression tests (including alignment/precomputed-feature parity, checksum verification, PP-OCRv6_tiny free-text OCR, and 20 anonymized empty/noisy length cell fixtures under `fixtures/empty_lengths/`):

```bash
.venv/bin/python -m unittest -v test_priors.py test_numeric_filter.py test_alignment.py test_checksums.py test_free_text.py
```

---

## Browser-Only WASM Demo (`web/`)

A live deployment is hosted on Cloudflare at **[https://ps4-ocr-demo.corey-cole.workers.dev](https://ps4-ocr-demo.corey-cole.workers.dev)** (with the automated self-test harness at [/verify.html](https://ps4-ocr-demo.corey-cole.workers.dev/verify.html)).

All page alignment (`opencv.js` WASM) and `PARSeq-tiny` INT8 ONNX inference (`onnxruntime-web` WASM SIMD) run locally inside a Web Worker—scans and phone photos never leave the browser.

### 1. Build static browser assets (one-time, gitignored)

After running `export_models.py` and setting up `.venv`, extract the PS-4 Rev. 2018 reference template, bounding boxes, precomputed ORB + BRISK template features, and pinned WASM runtimes into `web/assets/`:

```bash
.venv/bin/python export_web_assets.py
# For a leaner production deploy without regression fixtures:
.venv/bin/python export_web_assets.py --no-fixtures
```

### 2. Run locally

```bash
# Multi-threaded WASM SIMD (sends COOP/COEP headers matching Cloudflare)
.venv/bin/python serve_web.py
# Open http://127.0.0.1:8080/

# Optional: test single-threaded WASM fallback without COOP/COEP headers
.venv/bin/python serve_web.py --no-coop
```

Features included:
* **Installable Offline PWA (`web/manifest.webmanifest` + `web/sw.js`):** tap **`+ Install App`** (or Chrome menu → *Install app*) on Android/desktop to launch standalone and process scans or phone photos completely offline (including Airplane Mode) after first load
* **Take Photo** 1-tap rear-camera capture on mobile, drag-and-drop PS-4 flatbed scan or phone photo upload, and one-click **Load Sample PS-4** (`clc_test_scan.png`)
* **Capture Mode** selector (`Auto`, `Phone Photo`, `Scanner`): camera mode runs multi-cue document quad rectification, shadow flattening, 4×4 spatially-bucketed 2-pass BRISK refinement, and local PS-4 table grid-line snapping
* Selectable alignment algorithm using build-time precomputed template keypoints & descriptors (`ps4_2018_template_features.json`): **BRISK** (half-scale `0.5×`, top 2,000 kps) or **ORB** (full-scale, 1,500 kps)
* Selectable scope: first 15 rows, Column 1 (20 rows), or full page (all 120 rows / 6 column pairs), with OpenCV blank-cell pre-filtering on both species and lengths
* Live FAO species prior tuning (`alpha`, `visual_floor`) without re-running ONNX
* Human-in-the-loop triage table with inline cell-crop thumbnails, top-3 species quick-pick chips, FAO vocab autocomplete, clickable aligned-form bounding-box overlay, and row-numbered CSV export (`output.csv` or audited reviewed CSV)

### 3. Hosting on Cloudflare (Workers Static Assets)

`web/` is a zero-build static site ready for Cloudflare via the `cf` CLI:
* `web/_headers` automatically sets `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` so Chrome enables `SharedArrayBuffer` (4-thread WASM SIMD, ~2.9× faster than 1-thread fallback).
* All generated assets under `web/assets/` are < 13 MB per file (well under Cloudflare's 25 MiB per-asset limit) and stay gitignored:
  * **Direct deploy:** build assets locally (`export_models.py` + `export_web_assets.py`) and run `cf deploy web` from the repository root.
  * **Optional R2 split:** to host the `.onnx` files in an R2 bucket with CORS + `Cross-Origin-Resource-Policy: cross-origin`, update `APP_CONFIG.modelBaseUrl` in `web/src/config.js`.

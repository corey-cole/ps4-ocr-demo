# Regional Observer PS-4 OCR Demo

This repository contains a proof-of-concept demonstrating local, offline CPU handwriting recognition of observer workbooks.
It integrates the following technologies:

* [OpenCV](https://github.com/opencv/opencv) (via `regional-observer-workbook`) for image alignment to an original document and bounding box extraction
* [ONNX Runtime](https://onnxruntime.ai/) for lightweight, PyTorch-free CPU inference
* [PARSeq-tiny](https://github.com/baudm/parseq) (Apache 2.0, ~6M parameters) exported to dynamic INT8 ONNX (~15.5 MB total across both models):
  * `models/parseq_tiny_fao_vocab_int8.onnx` (~6.5 MB): single-call closed-vocabulary scorer over the valid 3-letter FAO species codes in `fao_vocab.txt`, returning exact posterior probabilities
  * `models/parseq_tiny_ar_int8.onnx` (~9.1 MB): unconstrained autoregressive decoder for 1–3 digit handwritten lengths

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
```

By default, species code decoding applies smoothed frequency priors from `fao_priors.json` (weighted toward common purse-seine target species `SKJ`, `YFT`, and `BET`, with a `default_weight` floor so clearly written uncommon species still win) and guards blank/smudged cells with a visual-likelihood floor (`visual_floor`). Replace the weights in `fao_priors.json` with your actual historical corpus counts when available, or tune/disable priors at runtime:

```bash
.venv/bin/python main.py --prior-alpha 0.25
.venv/bin/python main.py --no-priors
```

The example scan is assumed to be a 2018 revision of the PS-4 form captured by a document scanner. Form images captured by a camera have been tested and do not register correctly with the alignment algorithm.

The output CSV uses the schema below:

```
species_code,species_confidence,length,length_confidence
```

* **`species_confidence`:** Prior-adjusted closed-vocabulary posterior probability (`softmax(seq_scores + alpha * log_prior)`), scaled down proportionally when the unweighted per-character visual likelihood (`exp(char_sums / 3)`) falls below `visual_floor` so blank or smudged cells cannot receive inflated confidence from the prior.
* **`length_confidence`:** Joint character probability across the recognized digits. Before numeric OCR runs, `preprocess_numeric_cell` applies a non-destructive connected-component stroke filter (rejecting paper texture, specks, dashes, diagonal strike-through lines, and short border smudges) and strict 1–3 digit integer validation so empty or noisy cells return `0, 0.0000`.

### Tests

Run the unit and regression tests (including 20 anonymized empty/noisy length cell fixtures under `fixtures/empty_lengths/`):

```bash
.venv/bin/python -m unittest -v test_priors.py test_numeric_filter.py
```

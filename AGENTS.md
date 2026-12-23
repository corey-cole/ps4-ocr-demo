# AGENTS.md

Guidance for coding agents working in `ps4-ocr-demo`.

## Project Overview & Hard Constraints

This repository is a **public**, local, offline, CPU-first proof-of-concept for handwriting OCR on SPC/FFA Regional Purse Seine Observer **Form PS-4 (Rev. 2018)** scans.

- **Data sovereignty & privacy (public repo):**
  - Never commit sensitive observer workbook scans, full pages containing observer/vessel/trip identifiers, provenance mappings (`sources.csv`), or models trained on restricted workbook data unless usage terms are explicitly cleared.
  - Small anonymized, metadata-stripped numeric/blank cell crops (such as `fixtures/empty_lengths/`) are acceptable for regression tests when they contain no identifying information.
- **Offline & open-weight only:** No cloud OCR APIs and no commercially licensed models. Current models derive from Apache 2.0 `baudm/parseq` (`parseq_tiny`).
- **Keep runtime PyTorch-free:** `requirements.txt` must stay minimal (`regional-observer-workbook` + `onnxruntime` only). PyTorch, `timm`, `pytorch-lightning`, and `onnx` belong strictly in `requirements-export.txt` for one-time export.
- **No model binaries in git:** `models/` is gitignored; ONNX weights are generated locally via `export_models.py`.

## Repository Layout

- `main.py` — End-to-end PS-4 form alignment, cell extraction, species & numeric INT8 ONNX inference, and CLI (`--priors`, `--prior-alpha`, `--visual-floor`, `--no-priors`).
- `export_models.py` — One-time exporter converting `baudm/parseq` `parseq_tiny` to `models/parseq_tiny_fao_vocab_int8.onnx` (~6.5 MB), `models/parseq_tiny_ar_int8.onnx` (~9.1 MB), and `models/metadata.json`.
- `fao_vocab.txt` — Closed vocabulary of valid 3-letter uppercase FAO species codes (sorted, one per line). Editing this file requires re-running `export_models.py`.
- `fao_priors.json` — Smoothed frequency weights (`alpha`, `default_weight`, `visual_floor`, `weights`) applied at inference time. Editing this file does **not** require re-exporting models.
- `clc_test_scan.png` & `output.csv` — Public sample PS-4 scan (14 populated rows + blank row 15) and verified reference output.
- `fixtures/empty_lengths/` — 20 anonymized, metadata-stripped empty/noisy length cell crops (smudges, neighbour ink, specks, paper texture, dashes, diagonal lines) + `metadata.csv`.
- `test_priors.py` & `test_numeric_filter.py` — Stdlib `unittest` suites (no extra test dependencies beyond `requirements.txt`).
- `requirements.txt` / `requirements-export.txt` — Runtime vs. export-only dependency lists.

## Environment & Commands

Requires Python 3.12 and `uv`.

```bash
# 1. One-time model export (separate venv so runtime stays torch-free)
uv venv -p 3.12 .venv-export
uv pip install --python .venv-export/bin/python -r requirements-export.txt
.venv-export/bin/python export_models.py

# 2. Runtime environment (CPU-only, no PyTorch)
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 3. Run demo and tests
.venv/bin/python main.py
.venv/bin/python main.py --no-priors
.venv/bin/python -m unittest -v test_priors.py test_numeric_filter.py
```

## Domain & Model Invariants (Do Not Break)

OCR predictions are designed for **human-in-the-loop review** (accept high-confidence OCR vs. hand-key uncertain cells). Accurate, honest confidence scores are as important as raw accuracy.

### Species Codes (`species_inference`)
- **Row-number masking:** PS-4 species cells contain a small pre-printed row number in the top-left corner; `_preprocess_species_cell` masks it before resizing to `32×128` (`PIL.Image.Resampling.BICUBIC`, normalized to `[-1, 1]`).
- **Smoothed closed-vocabulary log-prior:** `parseq_tiny_fao_vocab_int8.onnx` returns `(seq_scores, char_sums)` across all codes in `fao_vocab.txt`. Always keep `default_weight > 0` and a conservative damping weight (`alpha` ~ `0.2–0.5`) so common target species (`SKJ`, `YFT`, `BET`) win ambiguous ties while clearly written rare bycatch species (`FAW`, `MAK`, etc.) still win decisively.
- **Visual-likelihood floor:** Keep the `visual_floor` confidence gate (`exp(char_sums[best] / 3)`) so priors never inflate confidence on blank or smudged cells.

### Numeric Lengths (`length_inference` & `preprocess_numeric_cell`)
- **Never use Otsu / global binarization on empty-capable cells:** Global Otsu splits pure empty-cell paper texture into 50% black fake ink. Keep the background-relative ink mask (`gray < min(210, bg - 45)`) strictly for connected-component detection.
- **Non-destructive cropping with vertical floor:** Use connected components to filter out paper texture, specks, horizontal dashes, full-height diagonal strike-through lines, faint smudges, and short border-intrusion marks—but do **not** erase small unkept pixels inside the kept bounding box (doing so damages broken digit strokes such as `8`). Enforce `min_h >= 65%` of inner cell height so small marks are never vertically zoomed to `32×128`.
- **Keep numeric decoding unconstrained + strict `^\d{1,3}$` validation:** Allowing `PARSeq-tiny` to emit non-digit characters (`/`, `-`, `.`, letters) on noise/dashes acts as a natural rejector; forcing digit-only constrained decoding turns smudges and dashes into false-positive numbers.

## Verification Checklist Before Opening a PR

1. Confirm the runtime venv has **no PyTorch** (`importlib.util.find_spec("torch") is None`).
2. Run `.venv/bin/python -m unittest -v test_priors.py test_numeric_filter.py` — all tests must pass (including end-to-end ONNX checks when `models/` is populated).
3. Run `.venv/bin/python main.py` and verify `output.csv` preserves 14/14 species and numeric accuracy on `clc_test_scan.png` with low confidence on blank row 15.
4. If modifying `export_models.py`, verify FP32 ONNX numerical parity (`max|diff| < 1e-4` vs. PyTorch) and confirm INT8 quantization does not regress accuracy or calibration.
5. Check `git status` to ensure no `models/*.onnx`, virtualenvs, or restricted workbook files/metadata are staged.

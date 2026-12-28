"""One-time export script: downloads PARSeq-tiny (Apache 2.0) and builds INT8 ONNX models.

Generates under `models/`:
  - `parseq_tiny_fao_vocab_int8.onnx` (~6.2 MB): single-call closed-vocabulary FAO code scorer
  - `parseq_tiny_ar_int8.onnx`        (~8.6 MB): unconstrained AR decoder for 1-3 digit lengths
  - `metadata.json`: vocabulary list, charset mapping, and image input dimensions

Requires export-only dependencies (`uv pip install -r requirements-export.txt`).
At runtime (`main.py`), only `onnxruntime` and `regional-observer-workbook` are needed.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Sequence

warnings.filterwarnings("ignore")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

DEFAULT_VOCAB_PATH = Path("fao_vocab.txt")
DEFAULT_OUT_DIR = Path("models")


class ExportablePARSeqAR(nn.Module):
    """Static unrolled PARSeq-tiny AR + cloze refinement decoder (`[B, 3, 32, 128] -> [B, L+1, 95]`)."""

    def __init__(self, parseq_system, max_length: int = 6) -> None:
        super().__init__()
        self.inner = parseq_system.model
        self.max_length = int(max_length)
        self.num_steps = self.max_length + 1
        self.bos_id = int(parseq_system.tokenizer.bos_id)
        self.eos_id = int(parseq_system.tokenizer.eos_id)
        self.refine_iters = int(self.inner.refine_iters)

        causal = torch.triu(torch.ones((self.num_steps, self.num_steps), dtype=torch.bool), 1)
        cloze = causal.clone()
        cloze[torch.triu(torch.ones((self.num_steps, self.num_steps), dtype=torch.bool), 2)] = False
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("cloze_mask", cloze, persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        bs = images.shape[0]
        device = images.device
        memory = self.inner.encode(images)
        pos_queries = self.inner.pos_queries[:, : self.num_steps].expand(bs, -1, -1)

        tokens: list[torch.Tensor] = [
            torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
        ]
        step_logits: list[torch.Tensor] = []

        for i in range(self.num_steps):
            j = i + 1
            tgt_in = torch.cat(tokens, dim=1)
            tgt_out = self.inner.decode(
                tgt_in,
                memory,
                self.causal_mask[:j, :j],
                tgt_query=pos_queries[:, i:j],
                tgt_query_mask=self.causal_mask[i:j, :j],
            )
            p_i = self.inner.head(tgt_out)
            step_logits.append(p_i)
            if j < self.num_steps:
                tokens.append(p_i.argmax(dim=-1))

        logits = torch.cat(step_logits, dim=1)

        if self.refine_iters > 0:
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(dim=-1)], dim=1)
                tgt_padding_mask = (tgt_in == self.eos_id).to(torch.int32).cumsum(dim=-1) > 0
                tgt_out = self.inner.decode(
                    tgt_in,
                    memory,
                    self.causal_mask,
                    tgt_padding_mask,
                    pos_queries,
                    self.cloze_mask,
                )
                logits = self.inner.head(tgt_out)

        return logits


class ExportablePARSeqFAOScorer(nn.Module):
    """Single-call closed-vocabulary 3-letter FAO code scorer (`[1, 3, 32, 128] -> ([N], [N])`).

    Computes exact autoregressive log-likelihoods (case-folded for zero-shot handwriting
    robustness) across all N valid FAO species codes in one forward pass.
    """

    def __init__(self, parseq_system, fao_vocab: Sequence[str], case_fold: bool = True) -> None:
        super().__init__()
        self.inner = parseq_system.model
        self.vocab = [c.strip().upper() for c in fao_vocab if c.strip()]
        self.case_fold = case_fold

        stoi = {ch: i for i, ch in enumerate(parseq_system.tokenizer._itos)}
        bos = int(parseq_system.tokenizer.bos_id)
        eos = int(parseq_system.tokenizer.eos_id)

        tgt_in_rows, tgt_out_rows, alt_out_rows = [], [], []
        for code in self.vocab:
            if len(code) != 3:
                raise ValueError(f"Expected 3-letter FAO code, got {code!r}")
            ids = [stoi[ch] for ch in code]
            alt_ids = [stoi.get(ch.lower(), stoi[ch]) for ch in code]
            tgt_in_rows.append([bos] + ids)
            tgt_out_rows.append(ids + [eos])
            alt_out_rows.append(alt_ids + [eos])

        self.num_codes = len(self.vocab)
        self.register_buffer("tgt_in", torch.tensor(tgt_in_rows, dtype=torch.long))
        self.register_buffer("tgt_out", torch.tensor(tgt_out_rows, dtype=torch.long))
        self.register_buffer("alt_out", torch.tensor(alt_out_rows, dtype=torch.long))
        self.register_buffer("diff_mask", self.alt_out != self.tgt_out)
        self.register_buffer(
            "causal_mask", torch.triu(torch.ones((4, 4), dtype=torch.bool), 1)
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.inner.encode(image)
        mem_exp = memory.expand(self.num_codes, -1, -1)
        pos_q = self.inner.pos_queries[:, :4].expand(self.num_codes, -1, -1)

        out = self.inner.decode(
            self.tgt_in,
            mem_exp,
            tgt_mask=self.causal_mask,
            tgt_query=pos_q,
            tgt_query_mask=self.causal_mask,
        )
        logits = self.inner.head(out)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=self.tgt_out.unsqueeze(-1)).squeeze(-1)

        if self.case_fold:
            alt_lp = torch.gather(log_probs, dim=-1, index=self.alt_out.unsqueeze(-1)).squeeze(-1)
            m = torch.maximum(tok_lp, alt_lp)
            folded = m + torch.log(torch.exp(tok_lp - m) + torch.exp(alt_lp - m))
            tok_lp = torch.where(self.diff_mask, folded, tok_lp)

        return tok_lp.sum(dim=-1), tok_lp[:, :3].sum(dim=-1)


def load_fao_vocab(vocab_path: Path) -> list[str]:
    codes = [
        line.strip().upper()
        for line in vocab_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return sorted(set(codes))


def export_int8_onnx(
    module: nn.Module,
    sample_input: torch.Tensor,
    fp32_path: Path,
    int8_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict | None = None,
    keep_fp32: bool = False,
) -> None:
    module.eval()
    with torch.no_grad():
        ref = module(sample_input)
    ref_list = [ref] if isinstance(ref, torch.Tensor) else list(ref)

    torch.onnx.export(
        module,
        (sample_input,),
        str(fp32_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    # Verify FP32 parity against PyTorch
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    fp32_out = sess_fp32.run(None, {input_names[0]: sample_input.numpy()})
    fp32_diff = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(ref_list, fp32_out))
    print(f"Exported FP32 {fp32_path.name} ({fp32_path.stat().st_size / 1e6:.2f} MB, max|diff|={fp32_diff:.2e})")

    # Dynamic INT8 quantization
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    int8_out = sess_int8.run(None, {input_names[0]: sample_input.numpy()})
    int8_diff = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(ref_list, int8_out))
    print(f"Exported INT8 {int8_path.name} ({int8_path.stat().st_size / 1e6:.2f} MB, max|diff|={int8_diff:.2e})")

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PARSeq-tiny INT8 ONNX models for PS-4 OCR demo.")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB_PATH, help="Path to FAO species code list.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for ONNX models.")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep intermediate FP32 .onnx files.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fao_vocab = load_fao_vocab(args.vocab)
    print(f"Loaded {len(fao_vocab)} FAO species codes from {args.vocab}")

    print("Loading pretrained PARSeq-tiny (Apache 2.0) from baudm/parseq...")
    pt_sys = torch.hub.load("baudm/parseq", "parseq_tiny", pretrained=True, trust_repo=True, verbose=False).eval()

    torch.manual_seed(0)
    x_b1 = torch.randn(1, 3, 32, 128)
    x_b2 = torch.randn(2, 3, 32, 128)

    fao_scorer = ExportablePARSeqFAOScorer(pt_sys, fao_vocab=fao_vocab, case_fold=True).eval()
    export_int8_onnx(
        fao_scorer,
        x_b1,
        args.out_dir / "parseq_tiny_fao_vocab.onnx",
        args.out_dir / "parseq_tiny_fao_vocab_int8.onnx",
        input_names=["image"],
        output_names=["seq_scores", "char_sums"],
        dynamic_axes=None,
        keep_fp32=args.keep_fp32,
    )

    ar_decoder = ExportablePARSeqAR(pt_sys, max_length=6).eval()
    export_int8_onnx(
        ar_decoder,
        x_b2,
        args.out_dir / "parseq_tiny_ar.onnx",
        args.out_dir / "parseq_tiny_ar_int8.onnx",
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        keep_fp32=args.keep_fp32,
    )

    meta = {
        "model": "baudm/parseq:parseq_tiny",
        "license": "Apache-2.0",
        "img_size": list(pt_sys.hparams.img_size),
        "eos_id": int(pt_sys.tokenizer.eos_id),
        "itos": list(pt_sys.tokenizer._itos),
        "fao_vocab": fao_vocab,
    }
    meta_path = args.out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote runtime metadata to {meta_path}")

    from free_text import ensure_ppocrv6_models

    det_p, rec_p, dict_p = ensure_ppocrv6_models(args.out_dir)
    print(
        f"Prepared PP-OCRv6_tiny ONNX: {det_p.name} ({det_p.stat().st_size / 1e6:.2f} MB), "
        f"{rec_p.name} ({rec_p.stat().st_size / 1e6:.2f} MB), {dict_p.name}"
    )


if __name__ == "__main__":
    main()

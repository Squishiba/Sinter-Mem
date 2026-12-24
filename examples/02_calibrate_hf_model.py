#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Auto-calibrate the optimal Sinter injection layer & relative max norm for any HF model.

Supports standard causal LMs (Llama, Qwen, Mistral) as well as multimodal and
hybrid architectures (Gemma 4, Mistral 3, Nemotron-H Mamba-2+Attention).

Usage:
  python3 examples/02_calibrate_hf_model.py --model meta-llama/Llama-3.2-3B-Instruct --out calibration.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sinter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="One-time Sinter layer & norm calibration for HuggingFace models")
    p.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p.add_argument("--out", default="calibration.json", help="Output JSON path")
    p.add_argument("--device", default="auto", help="Device map ('auto', 'cpu', 'cuda', 'mps')")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--num-candidates", type=int, default=4)
    p.add_argument("--norm-multiplier", type=float, default=1.5)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--gain", type=float, default=3.5)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def _load_model_and_tokenizer(args: argparse.Namespace):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)

    # Support multimodal wrappers (e.g. Gemma 4, Mistral 3) seamlessly.
    archs = getattr(cfg, "architectures", None) or []
    is_conditional = any("ConditionalGeneration" in a for a in archs)
    if is_conditional:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            dtype=torch_dtype,
            device_map=args.device,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
            device_map=args.device,
            trust_remote_code=args.trust_remote_code,
        )
    return model, tokenizer


def main() -> int:
    args = parse_args()
    model, tokenizer = _load_model_and_tokenizer(args)
    result = sinter.calibrate_hf_model(
        model,
        tokenizer,
        num_candidates=args.num_candidates,
        norm_multiplier=args.norm_multiplier,
        steps=args.steps,
        lr=args.lr,
        gain=args.gain,
    )
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result.to_dict(), indent=2))
    print(
        f"\nBest layer: L{result.best_layer_id}/{result.num_layers} "
        f"({result.best_depth_pct * 100:.1f}%), recommended_max_norm={result.recommended_max_norm:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

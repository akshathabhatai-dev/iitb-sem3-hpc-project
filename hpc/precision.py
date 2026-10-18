"""Numeric-precision modes for the compute ladder.

PyTorch lets cuDNN convolutions use TF32 by default, so the "fp32_ieee"
baseline must disable it explicitly. Only the new ``fp32_precision`` API is
used; PyTorch does not support mixing it with the legacy ``allow_tf32`` flags.

    fp32_ieee  all float32 math in IEEE FP32 (CUDA cores)            -- baseline
    tf32       float32 storage, TF32 tensor-core math for matmul/conv
    bf16       autocast to bfloat16 (+ TF32 for ops autocast keeps in float32)
    fp16       autocast to float16 + GradScaler (+ TF32), to measure loss-scaling cost
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

MODES = ("fp32_ieee", "tf32", "bf16", "fp16")


def apply(mode: str) -> dict:
    """Set backend precision flags for ``mode``; return the effective settings."""
    if mode not in MODES:
        raise ValueError(f"unknown precision {mode!r}; expected one of {MODES}")
    fp32 = "ieee" if mode == "fp32_ieee" else "tf32"
    torch.backends.cuda.matmul.fp32_precision = fp32
    torch.backends.cudnn.conv.fp32_precision = fp32
    return {"matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            "conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
            "autocast_dtype": {"bf16": "bfloat16", "fp16": "float16"}.get(mode, "none")}


def autocast(mode: str):
    if mode == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if mode == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def grad_scaler(mode: str) -> torch.amp.GradScaler | None:
    return torch.amp.GradScaler("cuda") if mode == "fp16" else None

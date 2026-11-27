"""Model and optimizer construction for ResNet-50 on Food-101."""

from __future__ import annotations

import torch
from torch import nn

FOOD101_CLASSES = 101


def build_model(cfg: dict) -> nn.Module:
    run, compute = cfg["run"], cfg["compute"]
    if run["model"] == "resnet50":
        import timm
        model = timm.create_model("resnet50.a1_in1k", pretrained=run.get("pretrained", True),
                                  num_classes=FOOD101_CLASSES)
    else:
        raise ValueError(f"unknown model {run['model']!r}")
    model = model.cuda()
    if compute.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    return model


def build_optimizer(cfg: dict, model: nn.Module) -> torch.optim.Optimizer:
    run, compute = cfg["run"], cfg["compute"]
    # None lets PyTorch pick its default (foreach) implementation; True selects the fused kernels.
    fused = True if compute.get("fused_optimizer") else None
    return torch.optim.SGD(model.parameters(), lr=run.get("lr", 0.02), momentum=0.9,
                           nesterov=True, weight_decay=5e-5, fused=fused)


def forward_loss(model: nn.Module, batch: dict, loss_fn: nn.Module) -> torch.Tensor:
    """One forward pass returning the loss; batch is already on the GPU."""
    logits = model(batch["pixel_values"])
    return loss_fn(logits.float(), batch["labels"])

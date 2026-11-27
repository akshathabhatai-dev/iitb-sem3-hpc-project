"""Input pipelines. ``make_source`` returns (cpu_iterator, to_device) for the train loop."""

from __future__ import annotations


class Replay:
    """Replays one REAL batch forever from GPU memory: the GPU's demand with no loader (stall-ladder S0).

    On a power-capped GPU, random synthetic tensors are not a neutral compute ceiling:
    their values switch more bits, draw more power per FLOP, and so run at lower clocks
    than real data (measured on the since-removed BERT model: 1469 vs 1597 MHz at the same
    50 W cap; rows in results/raw/<machine>/step1_*.csv). Replaying
    a real batch removes the loader without changing the data statistics.
    """

    def __init__(self, batch: dict):
        self.batch = {k: v.cuda() for k, v in batch.items()}

    def __iter__(self):
        while True:
            yield self.batch


def make_source(cfg: dict, split: str = "train", **kw):
    if cfg["run"]["model"] != "resnet50":
        raise ValueError(f"unknown model {cfg['run']['model']!r}")
    from hpc.data.vision import make_source as f
    return f(cfg, split, **kw)

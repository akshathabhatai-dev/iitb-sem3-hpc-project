"""One training loop for every ladder rung.

    uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode bench --suite step1
    uv run python -m hpc.train --config configs/resnet50/baseline.toml --mode converge --epochs 5

bench    thermal protocol: warm up until SM clock and temperature plateau (>= warmup_min_s),
         then a timed window (>= window_s and >= min_steps). One row per run is appended
         to results/raw/<suite>.csv; per-step and telemetry traces go to results/raw/runs/<run_id>/.
converge epochs with a LR schedule, per-epoch eval on a fixed test subset, full test at the
         end; rows go to results/raw/converge.csv (accuracy vs epoch and vs wall-clock).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime

import numpy as np
import psutil
import torch
from torch import nn

from hpc import RESULTS, precision
from hpc.config import config_hash, flatten, load
from hpc.data import make_source
from hpc.env import fingerprint, preflight
from hpc.models import build_model, build_optimizer, forward_loss
from hpc.results import append_rows
from hpc.telemetry import Telemetry
from hpc.timing import StepTimer, nvtx

FINGERPRINT_KEYS = ("torch", "cuda_runtime", "cudnn", "triton", "driver", "gpu", "git_sha", "git_dirty")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        run, compute = cfg["run"], cfg["compute"]
        seed_all(run.get("seed", 0))
        if run.get("intra_op_threads"):
            torch.set_num_threads(run["intra_op_threads"])  # default: one per physical core (16)
        self.prec = compute.get("precision", "fp32_ieee")
        self.prec_flags = precision.apply(self.prec)
        torch.backends.cudnn.benchmark = bool(compute.get("cudnn_benchmark"))
        self.model = build_model(cfg)
        self.opt = build_optimizer(cfg, self.model)
        self.scaler = precision.grad_scaler(self.prec)
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=run.get("label_smoothing", 0.0))
        self.sync_every_step = bool(compute.get("sync_every_step", False))
        self.flops = {}  # padded sequence length (None for images) -> FLOPs of one fwd+bwd
        mode = compute.get("compile", "none")
        # CUDA-graph modes need a step boundary marker so graph outputs are not overwritten
        self.cudagraphs = mode in ("reduce-overhead", "max-autotune")
        if mode == "none":
            self.fmodel = self.model
        else:
            # one graph per bucket shape (BERT) + train/eval variants; default limit (8) is tight
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
            self.fmodel = torch.compile(self.model, mode=None if mode == "default" else mode)
        self.scheduler = None

    def count_flops(self, batch: dict) -> int:
        """FLOPs of one fwd+bwd at this batch shape (eager model, before compile kicks in)."""
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, precision.autocast(self.prec):
            loss = forward_loss(self.model, batch, self.loss_fn)
        with FlopCounterMode(display=False) as fc_bwd:
            loss.backward()
        self.opt.zero_grad(set_to_none=True)
        return fc.get_total_flops() + fc_bwd.get_total_flops()

    def prepare_flops(self, first_batch: dict) -> None:
        """Fill the FLOP cache: one entry for images; one per possible padded length for text."""
        if "pixel_values" in first_batch:
            self.flops[None] = self.count_flops(first_batch)
            return
        from hpc.data.text import possible_lengths
        bs = first_batch["input_ids"].shape[0]
        for length in possible_lengths(self.cfg["data"]):
            ones = torch.ones(bs, length, dtype=torch.long, device="cuda")
            self.flops[length] = self.count_flops(
                {"input_ids": ones * 1000, "attention_mask": ones, "labels": first_batch["labels"]})

    def flops_of(self, seq_len: int | None) -> int:
        return self.flops[seq_len] if seq_len in self.flops else self.flops[max(k for k in self.flops)]

    def step(self, batch: dict, timer: StepTimer | None = None):
        if self.cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        ph = timer.phase if timer else (lambda name: nvtx(name))
        with ph("fwd"), precision.autocast(self.prec):
            loss = forward_loss(self.fmodel, batch, self.loss_fn)
        with ph("bwd"):
            (self.scaler.scale(loss) if self.scaler else loss).backward()
        with ph("opt"):
            if self.scaler:
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            if self.scheduler:
                self.scheduler.step()
        if self.sync_every_step:
            loss.item()  # the naive per-step host<->device sync, removed as its own rung
        return loss


def batch_info(cpu_batch: dict) -> dict:
    """Shape facts read from the host batch (no GPU sync): padded length and real tokens for text."""
    if "input_ids" not in cpu_batch:
        return {}
    ids, mask = cpu_batch["input_ids"], cpu_batch["attention_mask"]
    info = {"seq_len": int(ids.shape[1]), "padded_tokens": int(ids.numel())}
    if not mask.is_cuda:  # replay_gpu batches live on the GPU; counting would force a sync
        info["real_tokens"] = int(mask.sum())
    return info


def next_batch(it, to_device, timer: StepTimer | None):
    t0 = time.perf_counter()
    with nvtx("load"):
        cpu_batch = next(it)
    wait = time.perf_counter() - t0
    if timer:
        timer.begin_step(wait, batch_info(cpu_batch))
    with (timer.phase("h2d") if timer else nvtx("h2d")):
        return to_device(cpu_batch), wait


def plateaued(tel: Telemetry, span_s: float, clock_tol: float = 0.03, temp_tol: float = 1.5) -> bool:
    """True when the last two half-windows agree on mean SM clock and mean temperature.

    Means, not medians: a data-starved run alternates between idle and boost clocks,
    and a stable duty cycle gives a stable mean while the median can flip between modes.
    """
    samples = list(tel.samples)
    if not samples:
        return False
    now = samples[-1]["t"]
    recent = [s for s in samples if s["t"] >= now - span_s / 2]
    prior = [s for s in samples if now - span_s <= s["t"] < now - span_s / 2]
    if len(prior) < 5 or len(recent) < 5:
        return False
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    clock_ok = abs(mean(recent, "sm_clock") - mean(prior, "sm_clock")) <= clock_tol * mean(prior, "sm_clock")
    return clock_ok and abs(mean(recent, "temp") - mean(prior, "temp")) <= temp_tol


def proc_tree_cpu() -> dict[int, float]:
    out = {}
    me = psutil.Process()
    for p in [me, *me.children(recursive=True)]:
        try:
            t = p.cpu_times()
            out[p.pid] = t.user + t.system
        except psutil.Error:
            pass
    return out


def stats(values: list[float], prefix: str) -> dict:
    v = np.array([x for x in values if not math.isnan(x)])
    if v.size == 0:
        return {}
    return {f"{prefix}_p5": float(np.percentile(v, 5)), f"{prefix}_p50": float(np.median(v)),
            f"{prefix}_p95": float(np.percentile(v, 95)), f"{prefix}_mean": float(v.mean()),
            f"{prefix}_cv": float(v.std() / v.mean()) if v.mean() else float("nan")}


def unique_graphs() -> int:
    """Graphs compiled so far by TorchDynamo in this process (0 for eager runs)."""
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def peak_tflops(mode: str) -> float | None:
    path = RESULTS / "machine" / "ceilings.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("roofline", {}).get("peak_tflops", {}).get(mode)


def run_bench(cfg: dict, suite: str, repeat: int, force: bool) -> dict:
    b = cfg["bench"]
    pre = preflight(strict=not force)
    fp = fingerprint()
    run_id = f"{cfg['meta']['name']}-r{repeat}-{datetime.now():%Y%m%d-%H%M%S}"
    tr = Trainer(cfg)
    it, to_device = make_source(cfg, "train")
    bs = cfg["run"]["batch_size"]

    with Telemetry(interval_s=0.2) as tel:
        # first step: compile / cuDNN autotune / worker spawn
        t_start = time.perf_counter()
        batch, _ = next_batch(it, to_device, None)
        t_flops = time.perf_counter()
        tr.prepare_flops(batch)  # eager passes, excluded from first_step_s
        torch.cuda.synchronize()
        flops_s = time.perf_counter() - t_flops
        tr.step(batch)
        torch.cuda.synchronize()
        first_step_s = time.perf_counter() - t_start - flops_s

        # warmup until plateau
        tel.mark("warmup_start")
        warm_t0, steps, plateau = time.perf_counter(), 0, False
        while True:
            batch, _ = next_batch(it, to_device, None)
            tr.step(batch)
            steps += 1
            if steps % 10 == 0:
                elapsed = time.perf_counter() - warm_t0
                if elapsed >= b["warmup_min_s"] and plateaued(tel, b.get("plateau_span_s", 30)):
                    plateau = True
                    break
                if elapsed >= b["warmup_max_s"]:
                    break
        torch.cuda.synchronize()
        warmup_s, warmup_steps = time.perf_counter() - warm_t0, steps

        # timed window
        graphs_before = unique_graphs()
        torch.cuda.reset_peak_memory_stats()
        timer = StepTimer()
        cpu0 = proc_tree_cpu()
        tel.mark("window_start")
        t0 = time.perf_counter()
        steps = 0
        while True:
            batch, _ = next_batch(it, to_device, timer)
            tr.step(batch, timer)
            timer.end_step()
            steps += 1
            if steps >= b["min_steps"] and time.perf_counter() - t0 >= b["window_s"]:
                break
        torch.cuda.synchronize()
        window_s = time.perf_counter() - t0
        tel.mark("window_end")
        cpu1 = proc_tree_cpu()
        rows = timer.finalize()

    images = steps * bs
    cpu_s = sum(v - cpu0.get(pid, 0.0) for pid, v in cpu1.items())
    peak = peak_tflops(tr.prec)
    total_flops = sum(tr.flops_of(r.get("seq_len")) for r in rows)
    achieved = total_flops / window_s / 1e12
    data_wait = [r["data_wait_ms"] for r in rows]
    text = {}
    if rows and "seq_len" in rows[0]:
        padded = sum(r["padded_tokens"] for r in rows)
        real = sum(r["real_tokens"] for r in rows) if "real_tokens" in rows[0] else None
        text = {"tokens_per_s": padded / window_s,
                "useful_tokens_per_s": real / window_s if real is not None else None,
                "padded_token_frac": 1 - real / padded if real is not None else None,
                "seq_len_mean": float(np.mean([r["seq_len"] for r in rows])),
                "distinct_seq_lens": len({r["seq_len"] for r in rows})}
    result = {
        "run_id": run_id, "suite": suite, "config": cfg["meta"]["name"], "config_file": cfg["meta"]["file"],
        "config_hash": config_hash(cfg), "repeat": repeat, "timestamp": fp["timestamp"],
        **{k: fp.get(k) for k in FINGERPRINT_KEYS}, **pre, **tr.prec_flags,
        **flatten(cfg),
        "first_step_s": first_step_s, "warmup_s": warmup_s, "warmup_steps": warmup_steps,
        "plateau_reached": plateau, "window_s": window_s, "steps": steps,
        "samples_per_s": images / window_s,
        "data_wait_frac": sum(data_wait) / 1e3 / window_s,
        "gpu_span_frac": sum(r["gpu_step_ms"] for r in rows) / 1e3 / window_s,
        **stats([r["host_step_ms"] for r in rows], "step_ms"),
        **stats([r["gpu_step_ms"] for r in rows], "gpu_step_ms"),
        **stats(data_wait, "data_wait_ms"),
        **{f"{p}_ms_mean": float(np.mean([r[f"{p}_ms"] for r in rows])) for p in ("h2d", "fwd", "bwd", "opt")},
        "cpu_core_s_per_sample": cpu_s / images,
        **text,
        "flops_per_step": total_flops / steps, "achieved_tflops": achieved,
        "pct_of_measured_peak": 100 * achieved / peak if peak else None,
        "dynamo_unique_graphs": unique_graphs(),
        "recompiles_in_window": unique_graphs() - graphs_before,  # >0: warmup missed a shape
        "peak_mem_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_mem_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        **tel.summary("window_start", "window_end"),
    }
    # smoke-test runs are not data: keep their traces out of results/raw/runs (and out of git)
    run_dir = RESULTS / "raw" / ("runs_smoke" if suite == "smoke" else "runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    append_rows(run_dir / "steps.csv", rows)
    tel.to_csv(run_dir / "telemetry.csv")
    append_rows(RESULTS / "raw" / f"{suite}.csv", [result])
    print(f"{run_id}: {result['samples_per_s']:.1f} samples/s  step p50 {result.get('step_ms_p50', 0):.0f} ms  "
          f"data-wait {result['data_wait_frac']:.0%}  SM {result.get('sm_clock_median')} MHz  "
          f"plateau={plateau} warmup {warmup_s:.0f}s", flush=True)
    return result


def run_converge(cfg: dict, epochs: int, eval_subset: int, force: bool, tag: str,
                 max_steps: int | None = None, eval_limit: int | None = None) -> None:
    """Train for real. ``max_steps``/``eval_limit`` exist only for smoke tests (results not valid)."""
    pre = preflight(strict=not force)
    fp = fingerprint()
    run, model = cfg["run"], cfg["run"]["model"]
    tr = Trainer(cfg)
    from hpc.data import vision, text
    loader = (vision.build_loader(cfg, "train") if model == "resnet50" else text.build_loader(cfg, "train"))
    to_device = (vision.ToDevice(cfg["data"], cfg["compute"], train=True) if model == "resnet50"
                 else text.ToDevice(cfg["data"]))
    try:
        steps_per_epoch = len(loader)
    except TypeError:  # streaming shards (IterableDataset) have no len()
        steps_per_epoch = vision.split_size(cfg, "train") // run["batch_size"]
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(run.get("warmup_frac", 0.06) * total_steps))

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p)) if model == "resnet50" else max(0.0, 1 - p)
    tr.scheduler = torch.optim.lr_scheduler.LambdaLR(tr.opt, lr_lambda)

    subset_items = None
    if model == "resnet50":
        all_test = vision.read_split(vision.data_root(cfg), "test")  # same names in both roots
        rng = random.Random(1234)
        subset_items = rng.sample(all_test, eval_subset) if eval_subset else all_test
        if eval_limit:
            subset_items = subset_items[:eval_limit]

    run_id = f"{cfg['meta']['name']}-{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    base = {"run_id": run_id, "model": model, "config": cfg["meta"]["name"], "config_hash": config_hash(cfg),
            "seed": run.get("seed", 0), **{k: fp.get(k) for k in FINGERPRINT_KEYS}, **pre}
    # smoke-limited runs never mix into the real convergence results
    out_csv = RESULTS / "raw" / ("converge_smoke.csv" if (max_steps or eval_limit) else "converge.csv")
    train_s = 0.0
    wall0 = time.perf_counter()
    done_steps = 0
    text_eval_batches = max(1, eval_limit // run["batch_size"]) if eval_limit and model != "resnet50" else None
    with Telemetry(interval_s=1.0) as tel:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            loss_sum = torch.zeros((), device="cuda")
            n = 0
            for cpu_batch in loader:
                batch = to_device(cpu_batch)
                loss_sum += tr.step(batch).detach().float()
                n += 1
                done_steps += 1
                if n >= steps_per_epoch or (max_steps and done_steps >= max_steps):
                    break  # streaming shards never end on their own
            torch.cuda.synchronize()
            train_s += time.perf_counter() - t0
            t_eval = time.perf_counter()
            acc = evaluate_items(tr, cfg, subset_items, text_eval_batches)
            row = {**base, "epoch": epoch, "train_s_cum": train_s, "wall_s_cum": time.perf_counter() - wall0,
                   "eval_s": time.perf_counter() - t_eval, "train_loss": (loss_sum / n).item(),
                   "val_acc": acc, "val_set": f"subset{eval_subset}" if subset_items else "full",
                   **tel.summary()}
            append_rows(out_csv, [row])
            print(f"epoch {epoch}: loss {row['train_loss']:.3f}  val_acc {acc:.4f}  "
                  f"train {train_s / 60:.1f} min", flush=True)
            if max_steps and done_steps >= max_steps:
                break
        if model == "resnet50" and eval_subset and not eval_limit:
            full = evaluate_items(tr, cfg, None)
            append_rows(out_csv,
                        [{**base, "epoch": epochs, "train_s_cum": train_s,
                          "wall_s_cum": time.perf_counter() - wall0, "val_acc": full, "val_set": "full"}])
            print(f"full test accuracy: {full:.4f}")
        runs = "runs_smoke" if (max_steps or eval_limit) else "runs"
        tel.to_csv(RESULTS / "raw" / runs / run_id / "telemetry.csv")


def evaluate_items(tr: Trainer, cfg: dict, items, max_batches: int | None = None) -> float:
    from hpc.data import vision, text
    if cfg["run"]["model"] == "resnet50":
        if items is None:
            items = vision.read_split(vision.data_root(cfg), "test")
        loader = vision.build_loader(cfg, "test", items)  # a file list: always per-file reads
        to_device = vision.ToDevice(cfg["data"], cfg["compute"], train=False)
    else:
        loader = text.build_loader(cfg, "test")
        to_device = text.ToDevice(cfg["data"])
    tr.fmodel.eval()
    correct = total = 0
    with torch.no_grad(), precision.autocast(tr.prec):
        for i, cpu_batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            if tr.cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            batch = to_device(cpu_batch)
            if "pixel_values" in batch:
                logits = tr.fmodel(batch["pixel_values"])
            else:
                logits = tr.fmodel(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            correct += (logits.argmax(-1) == batch["labels"]).sum()
            total += batch["labels"].numel()
    tr.fmodel.train()
    return (correct / total).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("bench", "converge"), default="bench")
    ap.add_argument("--suite", default="adhoc", help="bench: results/raw/<suite>.csv")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--eval-subset", type=int, default=5000, help="resnet50: per-epoch eval subset (0 = full)")
    ap.add_argument("--max-steps", type=int, default=None, help="converge smoke test only: stop after N steps")
    ap.add_argument("--eval-limit", type=int, default=None, help="converge smoke test only: eval on N samples")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. bench.window_s=20 data.num_workers=4")
    ap.add_argument("--force", action="store_true", help="run even if pre-flight fails (dev only)")
    args = ap.parse_args()

    cfg = load(args.config)
    for kv in args.set:
        key, val = kv.split("=", 1)
        section, name = key.split(".", 1)
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError:
            parsed = val
        cfg.setdefault(section, {})[name] = parsed
    if args.seed is not None:
        cfg["run"]["seed"] = args.seed
    if args.mode == "bench":
        run_bench(cfg, args.suite, args.repeat, args.force)
    else:
        run_converge(cfg, args.epochs, args.eval_subset, args.force, tag=f"s{cfg['run'].get('seed', 0)}",
                     max_steps=args.max_steps, eval_limit=args.eval_limit)


if __name__ == "__main__":
    main()

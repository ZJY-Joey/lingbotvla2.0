"""UR10e LoRA/full training on immutable episode splits, with resumable updates."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from transformers import AutoProcessor
import yaml

from tasks.ur10e.checkpoints import Checkpoints, write_json
from tasks.ur10e.data import UR10eDataset, data_receipt, compute_stats, sha256
from tasks.ur10e.smoke import make_config, load_policy
from tasks.ur10e.teachers import Teachers, configure_training


class WindowBatches(Sampler):
    """Partition one deterministic global stream; resume from completed updates."""
    def __init__(self, size, micro, rank, world, start, steps, batch, seed):
        self.size, self.micro, self.rank, self.world = size, micro, rank, world
        self.start, self.steps, self.batch, self.seed = start, steps, batch, seed
        assert batch % (micro * world) == 0
        self.accumulation = batch // (micro * world)

    @lru_cache(maxsize=2)
    def permutation(self, epoch):
        return np.random.default_rng(self.seed + epoch).permutation(self.size)

    def __iter__(self):
        for step in range(self.start, self.steps):
            for micro_step in range(self.accumulation):
                begin = step * self.batch + (micro_step * self.world + self.rank) * self.micro
                positions = range(begin, begin + self.micro)
                yield [(int(self.permutation(p // self.size)[p % self.size]), self.seed + p) for p in positions]

    def __len__(self):
        return (self.steps - self.start) * self.accumulation


def configure_parameters(model, mode, spec):
    if mode == "lora":
        from peft.tuners.lora.layer import Linear
        model.requires_grad_(False)
        pattern = r"model\.qwenvl_with_expert\.(qwenvl\.model\.language_model|qwen_expert\.model)\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
        # Explicit FP32 Linear adapters avoid PEFT's optional bitsandbytes/Triton
        # dispatcher on PPU. These are the standard PEFT LoRA layers, not QLoRA.
        for name, module in list(model.named_modules()):
            if re.fullmatch(pattern, name):
                parent, child = name.rsplit(".", 1)
                adapter = Linear(module, "default", r=spec["rank"], lora_alpha=spec["alpha"],
                                 lora_dropout=spec["dropout"], init_lora_weights=True)
                setattr(model.get_submodule(parent), child, adapter)
        for name, p in model.named_parameters():
            if name.startswith("model.") and not name.startswith("model.qwenvl_with_expert."):
                p.requires_grad_(True)
        adapters, interfaces = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (adapters if ".lora_" in name else interfaces).append(p)
        assert adapters and interfaces
        assert all(not p.requires_grad for n, p in model.named_parameters()
                   if ".mlp.experts." in n or ".visual." in n or ".mlp.gate." in n)
        groups = [{"params": adapters, "lr": spec["lr"], "peak_lr": spec["lr"]},
                  {"params": interfaces, "lr": spec["interface_lr"], "peak_lr": spec["interface_lr"]}]
    elif mode == "action":
        model.requires_grad_(False)
        for name, p in model.named_parameters():
            if name.startswith("model.qwenvl_with_expert.qwen_expert.") or (
                name.startswith("model.") and not name.startswith("model.qwenvl_with_expert.")
            ):
                p.requires_grad_(True)
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": spec["lr"], "peak_lr": spec["lr"]}]
    else:
        groups = None
    return model, groups


def shard_policy(model, retain_parameters=False):
    from torch.distributed._composable.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    core = model.model.qwenvl_with_expert
    for layer in [*core.qwenvl.model.visual.blocks, *core.qwenvl.model.language_model.layers,
                  *core.qwen_expert.model.layers]:
        fully_shard(layer, mesh=mesh, reshard_after_forward=not retain_parameters)
    fully_shard(model, mesh=mesh, reshard_after_forward=True)


def scalar(value):
    if hasattr(value, "full_tensor"):
        value = value.full_tensor()
    return float(value.detach()) if torch.is_tensor(value) else float(value)


def to_device(batch):
    return {k: v.cuda(non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def validate(model, dataset, rank, world, probe=False, heartbeat=None):
    """Full validation, fixed per-window FM noise/time, episode then stage means."""
    model.eval()
    model.config.compute_alignment_loss = False
    totals = torch.zeros(len(dataset.rows), 2, device="cuda", dtype=torch.float64)
    indices = ([end - row["valid_starts"] // 2 - 1 for end, row in zip(dataset.ends, dataset.rows)]
               if probe else range(len(dataset)))
    for block in range(math.ceil(len(indices) / world)):
        if heartbeat is not None and block % 64 == 0:
            heartbeat(block * world)
        position = block * world + rank
        valid = position < len(indices)
        index = indices[min(position, len(indices) - 1)]
        item = dataset[index]
        batch = {k: v.unsqueeze(0).cuda() for k, v in item.items()}
        generator = torch.Generator().manual_seed(100000 + index)
        batch["noise"] = torch.randn(batch["actions"].shape, generator=generator).cuda()
        batch["time"] = (.001 + .998 * torch.rand(1, generator=generator)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch)[1]
        if valid:
            ep = bisect_right(dataset.ends, index)
            totals[ep, 0] += loss.double()
            totals[ep, 1] += 1
    if world > 1:
        dist.all_reduce(totals)
    assert torch.all(totals[:, 1] > 0)
    episode_means = (totals[:, 0] / totals[:, 1]).cpu().tolist()
    stages = {str(stage): float(np.mean([loss for loss, row in zip(episode_means, dataset.rows)
                                         if row["stage"] == stage])) for stage in sorted({row["stage"] for row in dataset.rows})}
    model.config.compute_alignment_loss = True
    model.train()
    return {"stage_action_loss": stages, "macro_action_loss": float(np.mean(list(stages.values())))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lora", "full", "action"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/vla/ur10e/finetune.yaml"))
    parser.add_argument("--stop-after", type=int, default=6250)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--retain-parameters", action="store_true",
                        help="Keep gathered weights across accumulation to reduce communication")
    args = parser.parse_args()
    root, storage = Path(os.environ["LINGBOT_CODE"]), Path(os.environ["LINGBOT_STORAGE"])
    spec = yaml.safe_load((root / args.config).read_text())
    stop = min(args.stop_after, spec["steps"])
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if args.mode == "full":
        assert world >= 2, "Full AdamW requires at least two sharded PPU ranks"
        dist.init_process_group("nccl")
    else:
        assert world == 1
    torch.manual_seed(spec["seed"] + rank)
    np.random.seed(spec["seed"] + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    def status(state, **values):
        if rank == 0:
            write_json(args.output / "status.json", {"state": state, "pid": os.getpid(),
                       "updated_at": time.time(), **values})
    status("initializing")
    data_root = storage.parent / "pi05_ur10e_vegetable/data/pi_recording/lerobot/vegetable_v21_h10"
    norm = storage / "outputs/ur10e_smoke/norm_stats.json"
    stage = spec.get("stage")
    merge_splits = spec.get("merge_splits", False)
    assert not merge_splits or not spec.get("eval_every"), "Merged data cannot serve as validation"
    if stage is not None:
        norm = args.output / "norm_stats.json"
        if not norm.exists():
            compute_stats(data_root, norm, stage=stage, merge_splits=merge_splits)
    contract = {"mode": args.mode, "spec": spec, "data": data_receipt(data_root, stage, merge_splits), "norm_sha256": sha256(norm)}
    config = make_config(root)
    configure_training(root, config)
    if args.mode == "action":
        config.train_expert_only = True
    processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
    train = UR10eDataset(data_root, "train", processor, config, norm, auxiliary=True, stage=stage, merge_splits=merge_splits)
    val = None if merge_splits else UR10eDataset(data_root, "val", processor, config, norm, augment=False, stage=stage)
    print("LOAD_POLICY", args.mode, rank, flush=True)
    model = load_policy(root, config)
    model, groups = configure_parameters(model, args.mode, spec[args.mode])
    parameter_info = {n: {"shape": list(p.shape), "numel": p.numel()} for n, p in model.named_parameters() if p.requires_grad}
    if rank == 0:
        write_json(args.output / "run.json", {**contract, "world": world,
                   "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                   "execution": {"retain_parameters": args.retain_parameters, "workers": args.workers},
                   "trainable_parameters": sum(p["numel"] for p in parameter_info.values()),
                   "microbatch": spec[args.mode]["microbatch"], "auxiliary_losses": True})
        write_json(args.output / "trainable.json", parameter_info)
        (args.output / "norm_stats.json").write_bytes(norm.read_bytes())
        (args.output / "model_config.json").write_text(config.to_json_string())
    if args.mode == "full":
        shard_policy(model, retain_parameters=args.retain_parameters)
        groups = [{"params": list(model.parameters()), "lr": spec["full"]["lr"], "peak_lr": spec["full"]["lr"]}]
    optimizer = torch.optim.AdamW(groups, betas=tuple(spec["optimizer"]["betas"]),
                                  eps=spec["optimizer"]["eps"], weight_decay=spec["optimizer"]["weight_decay"], foreach=False)
    teachers = Teachers(config)
    checkpoints = Checkpoints(args.output, model, optimizer, args.mode, contract)
    start = checkpoints.load()
    print("RESUME", start, "TARGET", stop, flush=True)
    status("loading_data", step=start)
    if start >= stop:
        return
    sampler = WindowBatches(len(train), spec[args.mode]["microbatch"], rank, world,
                            start, stop, spec["global_batch"], spec["seed"])
    loader_args = dict(batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                       generator=torch.Generator().manual_seed(spec["seed"]))
    if args.workers:
        loader_args.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2, timeout=120)
    loader = iter(DataLoader(train, **loader_args))
    trainable = [p for p in model.parameters() if p.requires_grad]
    best = json.loads((args.output / "best_metric.json").read_text())["value"] if (args.output / "best_metric.json").exists() else float("inf")
    witness = model.model.action_out_proj.weight
    adapter_witness = next((p for n, p in model.named_parameters() if ".lora_B." in n), None)
    frozen = next(p for n, p in model.named_parameters() if ".visual." in n and not p.requires_grad) if args.mode in ("lora", "action") else None
    frozen_before = frozen.detach().clone() if frozen is not None else None
    expert = next(p for n, p in model.named_parameters() if "qwen_expert.model.layers.0.self_attn.q_proj.weight" in n) if args.mode == "action" else None
    language = next(p for n, p in model.named_parameters() if "qwenvl.model.language_model.layers.0.self_attn.q_proj.weight" in n) if args.mode == "action" else None
    expert_before = expert.detach().clone() if expert is not None else None
    language_before = language.detach().clone() if language is not None else None
    for step in range(start + 1, stop + 1):
        tick = time.monotonic()
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * min(step / spec["warmup_steps"], 1.)
        optimizer.zero_grad(set_to_none=True)
        losses = torch.zeros(5, device="cuda")
        before = witness.detach().clone() if step == start + 1 else None
        adapter_before = adapter_witness.detach().clone() if before is not None and adapter_witness is not None else None
        for micro_step in range(sampler.accumulation):
            if args.mode == "full" and args.retain_parameters:
                # Gradients still reduce every microbatch, as in the baseline.
                # Release gathered weights on the last backward before AdamW.
                model.set_reshard_after_backward(micro_step == sampler.accumulation - 1)
            batch = to_device(next(loader))
            targets = teachers.targets(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**batch, **targets)
                loss = outputs[0] / sampler.accumulation
            assert torch.isfinite(loss).item(), "Non-finite loss"
            loss.backward()
            losses += torch.stack([v.detach().float() for v in outputs[:5]]) / sampler.accumulation
            del batch, targets, outputs, loss
        grad = torch.nn.utils.clip_grad_norm_(trainable, spec["optimizer"]["clip_norm"], error_if_nonfinite=True, foreach=False)
        optimizer.step()
        if before is not None:
            assert scalar((witness.detach() - before).abs().max()) > 0, "Optimizer did not update action interface"
            if frozen is not None:
                assert torch.equal(frozen, frozen_before), "Frozen vision weight changed"
            if adapter_witness is not None:
                assert (adapter_witness.detach() - adapter_before).abs().max() > 0, "LoRA adapter did not update"
            if expert is not None:
                assert (expert.detach() - expert_before).abs().max() > 0, "Action expert did not update"
                assert torch.equal(language, language_before), "Frozen language weight changed"
            print("ADAMW_UPDATE_VERIFIED", step, flush=True)
        if world > 1:
            dist.all_reduce(losses)
            losses /= world
        grad_value = scalar(grad)
        torch.cuda.synchronize()
        record = {"step": step, "pid": os.getpid(), "loss": losses.tolist(), "grad_norm": grad_value,
                  "lr": [g["lr"] for g in optimizer.param_groups], "seconds": time.monotonic()-tick,
                  "peak_gib": torch.cuda.max_memory_allocated()/2**30, "state": "training"}
        if rank == 0:
            with (args.output / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            write_json(args.output / "status.json", record)
            if step <= start + 2 or step % 10 == 0:
                print("TRAIN", json.dumps(record), flush=True)
        improved = False
        heartbeat = lambda count: status("validating", step=step, windows=count)
        if val is not None and step >= 2 and not (args.output / "validation_probe.json").exists():
            with torch.random.fork_rng():
                probe_metrics = validate(model, val, rank, world, probe=True, heartbeat=heartbeat)
            if rank == 0:
                write_json(args.output / "validation_probe.json", {"step": step, **probe_metrics})
        if val is not None and (step % spec["eval_every"] == 0 or step == spec["steps"]):
            # Validation must not change training RNG.
            with torch.random.fork_rng():
                metrics = validate(model, val, rank, world, heartbeat=heartbeat)
            improved = metrics["macro_action_loss"] < best
            best = min(best, metrics["macro_action_loss"])
            if rank == 0:
                with (args.output / "val.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": step, **metrics}) + "\n")
                write_json(args.output / "best_metric.json", {"value": best})
        if step % spec["save_every"] == 0 or step in (spec["preflight_steps"], stop) or improved:
            status("saving", step=step)
            checkpoints.save(step, best=improved)
        if step == spec["preflight_steps"] and rank == 0:
            write_json(args.output / "preflight.json", {"state": "passed", "step": step,
                       "resumed_from": start, "auxiliary_losses": True})
    if rank == 0:
        write_json(args.output / "status.json", {**record, "state": "complete" if stop == spec["steps"] else "checkpointed"})
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

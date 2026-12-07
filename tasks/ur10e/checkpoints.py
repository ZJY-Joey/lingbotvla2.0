"""Resumable adapter or FSDP checkpoints; only completed writes are advertised."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import torch.distributed as dist


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


class Checkpoints:
    def __init__(self, output, model, optimizer, mode, contract):
        self.output, self.model, self.optimizer = Path(output), model, optimizer
        self.mode, self.contract = mode, contract
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def save(self, step, best=False):
        path = self.output / "checkpoints" / f"step_{step:06d}"
        path.mkdir(parents=True, exist_ok=True)
        self.barrier()
        if self.mode == "lora":
            trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
            state = {n: p.detach().cpu() for n, p in self.model.state_dict().items() if n in trainable}
            torch.save({"model": state, "optimizer": cpu_tree(self.optimizer.state_dict())}, path / "state.pt")
        else:
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import get_state_dict, StateDictOptions
            model_state, optim_state = get_state_dict(self.model, self.optimizer, options=StateDictOptions(cpu_offload=True))
            dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=path / "shards")
        torch.save({"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                    "numpy": np.random.get_state()}, path / f"rng_{self.rank}.pt")
        self.barrier()
        if self.rank == 0:
            write_json(path / "complete.json", {"step": step, "world": self.world, "contract": self.contract})
            write_json(self.output / "latest.json", {"step": step, "path": str(path)})
            if best:
                write_json(self.output / "best.json", {"step": step, "path": str(path)})
            completed = sorted(p.parent for p in (self.output / "checkpoints").glob("step_*/complete.json"))
            best_path = json.loads((self.output / "best.json").read_text())["path"] if (self.output / "best.json").exists() else ""
            for old in completed[:-2]:
                if str(old) != best_path:
                    shutil.rmtree(old)
        self.barrier()
        return path

    def load(self):
        if not (self.output / "latest.json").exists():
            return 0
        path = Path(json.loads((self.output / "latest.json").read_text())["path"])
        meta = json.loads((path / "complete.json").read_text())
        assert meta["contract"] == self.contract, "Resume configuration/data differs"
        assert meta["world"] == self.world, "Resume requires the same rank count"
        if self.mode == "lora":
            state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
            expected = {n for n, p in self.model.named_parameters() if p.requires_grad}
            assert set(state["model"]) == expected
            self.model.load_state_dict(state["model"], strict=False)
            self.optimizer.load_state_dict(state["optimizer"])
        else:
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, StateDictOptions
            options = StateDictOptions(cpu_offload=True)
            m, o = get_state_dict(self.model, self.optimizer, options=options)
            state = {"model": m, "optimizer": o}
            dcp.load(state, checkpoint_id=path / "shards")
            set_state_dict(self.model, self.optimizer, model_state_dict=state["model"],
                           optim_state_dict=state["optimizer"], options=options)
        rng = torch.load(path / f"rng_{self.rank}.pt", map_location="cpu", weights_only=False)
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
        np.random.set_state(rng["numpy"])
        self.barrier()
        return meta["step"]

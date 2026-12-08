"""Time packed MoE using real policy inputs/gradients on a spare card."""
import importlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoProcessor

from tasks.ur10e.data import UR10eDataset
from tasks.ur10e.smoke import make_config, load_policy
from tasks.ur10e.teachers import Teachers, configure_training


def event():
    value = torch.cuda.Event(enable_timing=True)
    value.record()
    return value


def main():
    root, storage = Path(os.environ["LINGBOT_CODE"]), Path(os.environ["LINGBOT_STORAGE"])
    config = make_config(root)
    configure_training(root, config)
    processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
    dataset = UR10eDataset(storage.parent / "pi05_ur10e_vegetable/data/pi_recording/lerobot/vegetable_v21_h10",
                           "train", processor, config, storage / "outputs/ur10e_smoke/norm_stats.json", auxiliary=True)
    model, teachers = load_policy(root, config), Teachers(config)
    batch = {k: v.unsqueeze(0).cuda() for k, v in dataset[(26809, 42)].items()}
    targets = teachers.targets(batch)
    module = importlib.import_module("lingbotvla.ops.torch_moe")
    original, captured = module.torch_moe, []

    def capture(hidden, routing, selected, *weights):
        out = original(hidden, routing, selected, *weights)
        row = {"inputs": [x.detach() for x in (hidden, routing, *weights)], "selected": selected.detach()}
        out.register_hook(lambda grad: row.update(gradient=grad.detach().clone()))
        captured.append(row)
        return out

    module.torch_moe = capture
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(**batch, **targets)
    result[0].backward()
    module.torch_moe = original
    model.zero_grad(set_to_none=True)
    del result, batch, targets
    records = []
    for repeat in range(3):
        for layer, row in enumerate(captured):
            values = [x.detach().requires_grad_() for x in row["inputs"]]
            start = event()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = original(values[0], values[1], row["selected"], *values[2:])
            forward = event()
            grads = torch.autograd.grad(out, values, grad_outputs=row["gradient"])
            end = event()
            end.synchronize()
            records.append(dict(repeat=repeat, layer=layer, tokens=values[0].shape[0],
                                experts=values[2].shape[0], top_k=row["selected"].shape[1],
                                active_experts=int(row["selected"].unique().numel()),
                                forward_ms=start.elapsed_time(forward), backward_ms=forward.elapsed_time(end)))
            del out, grads, values
    output = storage / "profile_output/ur10e_moe.json"
    output.write_text(json.dumps(records, indent=2) + "\n")
    for repeat in range(3):
        rows = [r for r in records if r["repeat"] == repeat]
        print("MOE_PROFILE", repeat, {k: sum(r[k] for r in rows) for k in ("forward_ms", "backward_ms")}, flush=True)


if __name__ == "__main__":
    main()

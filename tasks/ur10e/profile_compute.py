"""Measure policy compute and teacher costs on an idle card, without updates."""
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoProcessor

from tasks.ur10e.data import UR10eDataset
from tasks.ur10e.smoke import make_config, load_policy
from tasks.ur10e.teachers import Teachers, configure_training


def main():
    root, storage = Path(os.environ["LINGBOT_CODE"]), Path(os.environ["LINGBOT_STORAGE"])
    output = storage / "profile_output/ur10e_compute.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    config = make_config(root)
    configure_training(root, config)
    processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
    dataset = UR10eDataset(storage.parent / "pi05_ur10e_vegetable/data/pi_recording/lerobot/vegetable_v21_h10",
                           "train", processor, config, storage / "outputs/ur10e_smoke/norm_stats.json", auxiliary=True)
    model, teachers = load_policy(root, config), Teachers(config)
    records = []
    for microbatch in (1, 2):
        for repeat in range(4):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            items = [dataset[(26809 + j + repeat, 42 + j + repeat)] for j in range(microbatch)]
            batch = {key: torch.stack([x[key] for x in items]).cuda() for key in items[0]}
            torch.cuda.synchronize()
            data_end = time.perf_counter()
            targets = teachers.targets(batch)
            torch.cuda.synchronize()
            teacher_end = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(**batch, **targets)
            torch.cuda.synchronize()
            forward_end = time.perf_counter()
            result[0].backward()
            torch.cuda.synchronize()
            record = dict(microbatch=microbatch, repeat=repeat, data_s=data_end-tick,
                          teacher_s=teacher_end-data_end, forward_s=forward_end-teacher_end,
                          backward_s=time.perf_counter()-forward_end, loss=float(result[0].detach()),
                          peak_gib=torch.cuda.max_memory_allocated()/2**30)
            records.append(record)
            output.write_text(json.dumps(records, indent=2) + "\n")
            print("PROFILE", json.dumps(record), flush=True)
            del batch, targets, result


if __name__ == "__main__":
    main()

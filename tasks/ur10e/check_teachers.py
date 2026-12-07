"""Verify real current/future images through all frozen teacher networks."""
import json
import os
from pathlib import Path
import torch
from transformers import AutoProcessor
from tasks.ur10e.data import UR10eDataset
from tasks.ur10e.smoke import make_config
from tasks.ur10e.teachers import Teachers, configure_training

root, storage = Path(os.environ["LINGBOT_CODE"]), Path(os.environ["LINGBOT_STORAGE"])
config = make_config(root)
configure_training(root, config)
processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
dataset = UR10eDataset(storage.parent / "pi05_ur10e_vegetable/data/pi_recording/lerobot/vegetable_v21_h10",
                       "train", processor, config, storage / "outputs/ur10e_smoke/norm_stats.json", auxiliary=True)
batch = {k: v.unsqueeze(0).cuda() for k, v in dataset[26809].items()}
print("TEACHER_INPUTS", {k: list(v.shape) for k, v in batch.items()}, flush=True)
teachers = Teachers(config)
targets = teachers.targets(batch)
report = {"state": "passed", "targets": {k: list(v.shape) for k, v in targets.items()},
          "future_offset": 9, "fps": 30, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
(storage / "reports/teachers.json").write_text(json.dumps(report, indent=2) + "\n")
print("TEACHERS_PASSED", report, flush=True)

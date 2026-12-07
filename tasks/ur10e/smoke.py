"""One real UR10e batch, full policy backward and an FP32 SGD update.

SGD without momentum bounds memory for a diagnostic single step. This is not
the optimizer recipe for a full training run. No pretrained checkpoint is changed.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor

from tasks.ur10e.data import HORIZON, UR10eDataset, compute_stats, sha256
from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy
from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch


def make_config(root):
    spec = yaml.safe_load((root / "configs/vla/real_robot/real_robot.yaml").read_text())
    kwargs = {**spec["model"], **spec["train"]}
    # PyYAML reads upstream's bare 1e-3 / 1e-4 values as strings.
    for key in ("sequence_wise_loss_coeff", "router_z_loss_coeff"):
        kwargs[key] = float(kwargs[key])
    kwargs.update(tokenizer_path=str(root / "checkpoints/qwen3-vl"), chunk_size=HORIZON,
                  attention_implementation="eager", moe_implementation="torch",
                  use_compile=False, compute_alignment_loss=False)
    config = LingbotVLAV2Config(**kwargs)
    for key, value in kwargs.items():
        if not hasattr(config, key):
            setattr(config, key, value)
    qcfg = AutoConfig.from_pretrained(config.tokenizer_path, local_files_only=True)
    for key, value in qcfg.text_config.to_dict().items():
        if key in {"hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                   "num_key_value_heads", "rms_norm_eps", "rope_theta", "vocab_size",
                   "max_position_embeddings", "hidden_act", "tie_word_embeddings"}:
            setattr(config, key, value)
    config.vision_config = qcfg.vision_config
    return config


def load_policy(root, config, device="cuda"):
    apply_lingbot_qwen3_vl_patch()
    with init_empty_weights(include_buffers=False):
        model = LingbotVlaV2Policy(config, eval=True)
    base = root / "checkpoints/lingbot-base"
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    state = model.state_dict()
    assert set(index) == set(state), "Checkpoint tensor keys differ"
    for shard in sorted(set(index.values())):
        tensors = load_file(base / shard, device="cpu")
        for name, value in tensors.items():
            assert state[name].shape == value.shape, name
        model.load_state_dict(tensors, strict=False, assign=True)
        print("loaded", shard, flush=True)
    assert not any(p.is_meta for p in model.parameters())
    return model.to(device=device, dtype=torch.float32).train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.data_only:
        (args.output / "result.json").unlink(missing_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    start = time.monotonic()
    print("PREPARE_DATA", flush=True)
    norm_path = args.output / "norm_stats.json"
    stats = compute_stats(args.data_root, norm_path)
    config = make_config(root)
    processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
    datasets = {s: UR10eDataset(args.data_root, s, processor, config, norm_path) for s in ("train", "val", "test")}
    active = list(range(14, 21)) + [28]
    # Boundary samples must stay inside their split/episode with no padded targets.
    for dataset in datasets.values():
        for idx in (0, len(dataset)-1):
            item = dataset[idx]
            assert item["actions"].shape == (HORIZON, 55)
            assert item["joint_mask"][0].nonzero().flatten().tolist() == active
            assert item["joint_mask"].sum() == HORIZON * len(active)
            assert not item["action_is_pad"].any()
            assert item["img_masks"].tolist() == [True, True, False]
            assert all(torch.isfinite(v).all() for v in item.values() if isinstance(v, torch.Tensor))
    train = datasets["train"]
    ep = next(i for i, row in enumerate(train.rows) if row["stage"] == 3)
    t = train.rows[ep]["valid_starts"] // 2
    index = (train.ends[ep-1] if ep else 0) + t
    sample = train[index]
    restored = train.transform.unapply({k: v.clone() for k, v in sample.items()})["actions"]
    expected = train.episode(ep)[2][t:t+HORIZON]
    np.testing.assert_allclose(restored.numpy(), expected, atol=2e-6, rtol=2e-6)
    report = {"state": "data_passed", "seed": 42, "provenance": stats["provenance"],
              "normalization_sha256": sha256(norm_path), "fps": 30, "horizon": HORIZON,
              "sample": {**train.rows[ep], "frame_index": t, "sample_index": index},
              "batch_shapes": {k: [1, *v.shape] for k, v in sample.items() if isinstance(v, torch.Tensor)},
              "active_dimensions": active, "auxiliary_losses": False}
    (args.output / "data.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DATA_PASSED", json.dumps(report["batch_shapes"]), flush=True)
    if args.data_only:
        return
    from tasks.ur10e.check_moe import check_moe
    check_moe()
    model = load_policy(root, config)
    batch = {k: v.unsqueeze(0).to("cuda") for k, v in sample.items() if isinstance(v, torch.Tensor)}
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=1e-3, momentum=0, weight_decay=0, foreach=False)
    print("FORWARD", torch.cuda.get_device_name(0), flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(**batch)
        loss = outputs[0]
    assert torch.isfinite(loss).item(), "Non-finite forward loss"
    print("FORWARD_PASSED", float(loss.detach()), flush=True)
    loss.backward()
    torch.cuda.synchronize()
    groups = {"vision": 0., "language": 0., "action": 0.}
    grad_tensors = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all().item(), f"Non-finite gradient: {name}"
        group = "vision" if ".qwenvl.model.visual." in name else "language" if ".qwenvl." in name else "action"
        groups[group] += float(p.grad.float().square().sum())
        grad_tensors += 1
    assert all(v > 0 for v in groups.values()), groups
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
    witness = model.model.action_out_proj.weight
    before = witness.detach().clone()
    print("BACKWARD_PASSED", groups, flush=True)
    optimizer.step()
    torch.cuda.synchronize()
    changed = int((witness != before).sum().item())
    assert changed > 0
    assert all(torch.isfinite(p).all().item() for p in parameters)
    report.update(state="passed", device=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  optimizer="SGD(lr=0.001, momentum=0), diagnostic single step", parameter_dtype="float32",
                  compute_dtype="autocast bfloat16", moe_backend="torch", trainable_parameters=sum(p.numel() for p in parameters),
                  loss=float(loss.detach()), action_loss=float(outputs[1].detach()), gradient_norm=float(grad_norm),
                  gradient_squared_norms=groups, gradient_tensors=grad_tensors,
                  changed_action_output_weights=changed, max_update=float((witness-before).abs().max()),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start)
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("UPDATE_PASSED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

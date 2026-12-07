# UR10e vegetable fine-tuning integration

Develop on `feat/ur10e_ft` only. Keep `main` unchanged.

The adapter reads the existing pi0.5 `vegetable_v21_h10` export in place.
It preserves 109/24/24 train/validation/test episodes, scene groups, existing
trims, 30 Hz, and ten actions starting at the current frame. No tail padding.
Both 224×224 letterboxed RGB cameras are retained. Training uses only shared
brightness/contrast gains in [0.95, 1.05]; validation/test have no augmentation.

LingBot uses absolute base-frame TCP xyz plus quaternion xyzw in EEF slots
14:21, and open-positive gripper in slot 28. Other action dimensions are masked.
Quaternion signs use the fixed home orientation as reference. The third camera
is absent and masked. LingBot's official feature/image/language transforms are
used; the image processor may resize the stored images to its patch grid.

Statistics are recomputed exclusively from training full-window starts and
their ten targets, using mean/std for the quaternion representation. This
differs from pi0.5's rotation-vector quantile normalization. Source manifest and
split-list hashes are included in the receipt. Shared pi0.5 files are read-only.

## Single-batch acceptance on myk

Check that card 7 is free before running. Code uses the existing isolated PPU
environment described in `environment/README.md`; no environment rebuild.

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0/environment/activate-myk.sh
cd "$LINGBOT_CODE"
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -u -m tasks.ur10e.smoke \
  --data-root /mnt/data/oss/moqi-sh-oss/mayukai/jiayi/pi05_ur10e_vegetable/data/pi_recording/lerobot/vegetable_v21_h10 \
  --output "$LINGBOT_STORAGE/outputs/ur10e_smoke"
```

Add `--data-only` to check splits, boundary samples, padding masks and action
normalization round-trip without loading the policy or allocating PPU memory.

The full check strictly loads all checkpoint tensors, uses one stage-3 training
sample, runs action flow-matching plus router losses, checks finite nonzero
vision/language/action gradients, and executes one FP32 SGD update with BF16
autocast. SGD without momentum bounds memory for this diagnostic step; the
full-training optimizer remains to be configured and validated. Depth and future
video teacher losses are disabled explicitly; pretrained auxiliary modules and
task tokens remain present. No checkpoint is overwritten or saved by this test.

The PPU entry selects `moe_implementation: torch`, retaining the packed fused
checkpoint layout and using batched PyTorch GEMMs. Before loading the policy,
CPU/PPU outputs and all input gradients are checked against independent
per-token expert routing. The original Triton fused path failed to compile its
CUDA driver extension on this host; it remains the upstream default elsewhere.
The Torch backend also selects the upstream PyTorch sequence-balancing loss.

`data.json`, `norm_stats.json` and the successful `result.json` go to the given
OSS output directory. `UPDATE_PASSED` and `result.json` indicate all three stages
passed; `DATA_PASSED` alone only validates the adapter.

Validated on myk PPU-ZW810E card 7 on 2026-12-07 with batch size 1:

- Total loss 0.72300094; action flow-matching loss 0.72151804.
- 1,590 parameter tensors received finite gradients, including vision, language
  and action modules. Pre-clipping gradient norm was 14.16710.
- 6,100 entries in the action output weight changed; maximum change 2.04034e-5.
- Peak allocated memory was 49.684 GiB with FP32 parameters and BF16 autocast.
- Packed MoE reference checks passed on CPU and PPU. Independent documentation
  replay of `--data-only` also passed.

This is a single-step execution check, not a convergence, full-optimizer-memory
or robot deployment result. The pretrained weights and pi0.5 dataset are unchanged.

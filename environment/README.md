# LingBot-VLA 2.0 on myk

Code and configuration live at
`/mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0`.

The independent environment, caches, and validation reports live at
`/mnt/data/oss/moqi-sh-oss/mayukai/jiayi/lingbotvla2.0`.

The repository's ignored `checkpoints/` entries link to the existing, verified
OSS assets under `/mnt/data/oss/moqi-sh-oss/mayukai/jiayi/vla/weights/`:

- `lingbot-base` is `robbyant/lingbot-vla-v2-6b`, including the depth and video teachers.
- `qwen3-vl` is the accompanying Qwen3-VL-4B-Instruct checkpoint.
- `moge2` supplies MoGe-2 geometry weights.

`verify_weights.py` reads every file and checks the recorded SHA256. Its receipt
is stored in `$LINGBOT_STORAGE/reports/weights.json`.

The upstream baseline is commit
`be969b8fd117fb70550c5d4bf4bc328211b5b1b6`.
The original NVIDIA installation instructions remain in the root README.

For this PPU machine, the independent Python 3.12 overlay inherits vendor
PyTorch 2.7.0, torchvision, FlashAttention and Triton from the system.
`restore_packages.py` recovers the other pinned dependencies from the user's
previously verified environment archive and checks each recovered file.
The upstream NVIDIA recipe requires PyTorch 2.8.0. The PPU overlay therefore
requires its own acceptance results for each operation.

Activate from any shell:

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0/environment/activate-myk.sh
cd "$LINGBOT_CODE"
```

On an available card, run:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python environment/check_environment.py
```

The acceptance scope and actual versions are recorded in
`$LINGBOT_STORAGE/reports/environment.json`.
UR10e data mapping, training-only normalization and the single-batch entry are
documented in [tasks/ur10e/README.md](../tasks/ur10e/README.md).

The LeRobot constant import supports the 0.3.2 package layout recovered from the
archive. `versions.json` records the actual core package versions. The official
training entry has been checked by import without starting a training job.

Validated on 2026-12-07 with PPU-ZW810E:

- All 40 reused weight/asset files matched their recorded SHA256.
- The training entry imported successfully.
- The complete 6,375,906,359-parameter policy loaded to PPU in BF16.
- All 1,708 checkpoint tensor names and shapes matched, and all loaded parameters were finite.
- Processor tokenization and a basic PPU autograd operation passed.
- Model loading peaked at approximately 13.8 GiB of allocated PPU memory.

These environment checks cover preparation and checkpoint loading. A subsequent
UR10e test passed real-batch forward/backward and one FP32 SGD update using
eager attention and the packed Torch MoE backend. The original Triton MoE driver
extension failed to compile on PPU; use the task-specific entry above on myk.
Full-training optimizer/distributed configurations and robot deployment remain
outside this acceptance scope. The acceptance loader uses eager attention.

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

## LoRA and full training

`configs/vla/ur10e/finetune.yaml` defines both runs: 6,250 optimizer updates,
global batch 32, 200-update linear warmup then constant learning rate, AdamW
betas (0.9, 0.95), eps 1e-8, zero weight decay, gradient norm clip 1.0.
Parameters and optimizer states are FP32; forwards use BF16 autocast.

- LoRA: rank/alpha 32, dropout 0, attention q/v projections in the language and
  action streams, LR 5e-5. Task projections, time MLPs, query tokens and auxiliary
  heads train at 1e-5. Vision, routers and MoE expert weights remain frozen.
- Full: all policy parameters at 5e-5, without an expert LR multiplier; two PPU
  ranks use FSDP sharding. Microbatches are respectively 2 and 1 per rank, with
  accumulation to global batch 32. Full distributed acceptance is gated at runtime.

Training restores upstream depth, future-depth and video supervision from frozen
teachers. Actual frames at t and t+9 use identical photometric augmentation;
the video teacher receives effective FPS 30/9 and native block-causal SDPA.
Action loss is L1 flow matching, with upstream MoE regularizers retained.
Teacher target shape/finite checks passed separately on myk.

The queue waits for cards below 500 MiB used on two consecutive polls. LoRA uses
card 7; full waits for two cards from the existing pi0.5 pool 4/5/6. It never
stops other jobs. Each run first saves at update 2, resumes to update 100, checks
finite gradients and actual AdamW updates, then resumes to 6,250. These updates
are part of the total budget. A failed gate stops that run and keeps its log.
Only one queue may own an output directory. Do not separately launch training
against an output directory already managed by the queue.

All queue stages use `--workers 0`: OSS does not support the Unix sockets used
by multiprocessing tensor transfer under the configured `TMPDIR`. The previous
two-worker resume stalled after update 2 despite a live process; in-process
loading avoids this failure without moving assets outside the specified paths.
The queue stops its own process group after 30 minutes without a progress or
phase heartbeat and marks it failed, retaining the latest complete checkpoint.
Validation emits heartbeats while traversing windows. Status includes progress
age and process liveness; a live process alone is not evidence of training.

Optional execution-only optimization: `--full-retain-parameters` on the queue
(or `--retain-parameters` on the trainer) retains gathered FSDP layer weights
across gradient accumulation. Gradients still reduce every microbatch; weights
reshard on the final backward before AdamW. The recipe, microbatch 1, global
batch 32, precision, learning rate and optimizer remain unchanged. Runtime
settings are recorded separately in `run.json.execution`.
`execution.json` in the queue output may set `full.paused` and
`full.retain_parameters` for subsequent launches. Pausing scheduling does not
stop an existing training process.

A paired replay from the same update-2 checkpoint on myk showed identical
recorded losses and gradient norms at updates 3–5. Warm updates 4–5 averaged
29.13 seconds in the baseline and 21.34 seconds with retention; peak allocated
memory increased from 68.16 to 89.22 GiB per rank. This is a short paired test,
not a claim of bitwise equality of all weights or long-run throughput.
Standalone compute and real-input MoE probes are available as
`python -m tasks.ur10e.profile_compute` and `python -m tasks.ur10e.profile_moe`;
run only on an idle card. They do no optimizer updates and write ignored
receipts under `$LINGBOT_STORAGE/profile_output/`.

Launch once, after activating the environment as above:

```bash
mkdir -p "$LINGBOT_STORAGE/outputs/ur10e_ft_20261207"
nohup python -u -m tasks.ur10e.queue \
  --output "$LINGBOT_STORAGE/outputs/ur10e_ft_20261207" \
  > "$LINGBOT_STORAGE/outputs/ur10e_ft_20261207/queue.log" 2>&1 < /dev/null &
```

Read status without allocating a card or importing the model:

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0/environment/activate-myk.sh
cd "$LINGBOT_CODE"
python -m tasks.ur10e.queue --status --output "$LINGBOT_STORAGE/outputs/ur10e_ft_20261207"
```

`queue.json` records waiting/running/failed/complete, PID, assigned cards and log.
Each mode writes `run.json`, `train.jsonl`, `status.json`, `latest.json` and, after
100 updates, `preflight.json`. `running` alone does not mean the preflight passed.
Validation uses every validation window every 500 updates with fixed FM noise,
averaged first per episode then equally across the three stages. No test episodes
are used to select checkpoints. The offline loss is not robot success rate.

Checkpoints are saved every 1,000 updates, at 100 and 6,250, and on a validation
improvement. Keep best plus latest two. LoRA checkpoints contain adapters,
trainable interface/auxiliary parameters and AdamW state, requiring the same
unchanged pretrained base; full checkpoints use sharded distributed state.
Resume verifies dataset/config/norm hashes and rank count, restores RNG and the
deterministic global sample stream. `complete.json` is written last; incomplete
checkpoints are not advertised for resume. Outputs remain ignored by Git on OSS.

### Fixed-position action-expert run

`configs/vla/ur10e/action_stage1.yaml` starts from official LingBot base weights,
not the preceding LoRA checkpoint. It updates the complete action expert
(including routers/MoE), task projections, time/query parameters and auxiliary
heads; the vision/language backbone is frozen and kept in eval mode.

At the user's explicit request, all 51 stage-1 fixed-position episodes are used:
31 formerly train, 17 formerly validation, 3 formerly test, totaling 16300 windows.
Filtering uses original stage labels and retains source split plus parquet ID.
Normalization uses these 51 now-training episodes. Source files and the ongoing
all-stage LoRA/full experiments are unchanged. This run has NO held-out validation
or test: it must not report the old stage-1 holdouts as unseen performance, and
needs newly collected data or independent robot trials. It is not a controlled
comparison with the all-stage runs.

Budget: 2600 updates (about 5.1 training-window passes), global batch32, microbatch1,
accumulation32, AdamW LR5e-5, warmup100; save every400 and final. Existing losses,
weak augmentation, 30Hz, horizon10 retained. No best-validation checkpoint selection.
Saved trainable weights require the original frozen base weights for deployment.

Activate the existing verified environment and inspect the dependency queue:

```bash
source /mnt/data/nas/B_zone_nas/mayukai/jiayi/lingbotvla2.0/environment/activate-myk.sh
cd "$LINGBOT_CODE"
python -m tasks.ur10e.action_queue --after "$LINGBOT_STORAGE/outputs/ur10e_ft_20261207" --output "$LINGBOT_STORAGE/outputs/ur10e_action_stage1_20261208" --card 7 --status
```

Launch the queue with the same arguments, omitting `--status`, under nohup with
stdout/stderr in the output directory. It waits for LoRA's successful queue state
and complete step6250 checkpoint, then two idle-card checks. Failed LoRA blocks it.
It runs 2 -> 100 -> 2600 with optimizer/checkpoint resume gates, 30-minute heartbeat
timeout, no automatic failure retry, and singleton lock. Existing jobs stay active.

Independent diagnostic (only on an already confirmed idle card):

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -u -m tasks.ur10e.train --mode action --config configs/vla/ur10e/action_stage1.yaml --output "$LINGBOT_STORAGE/outputs/action_stage1_all_probe" --stop-after 2 --workers 0
```

This output is separate from the formal run. Resuming with `--stop-after 3` checks
optimizer/RNG restoration. Earlier `action_stage1_probe` used the original subset;
never resume that output with the new all-stage1 configuration.

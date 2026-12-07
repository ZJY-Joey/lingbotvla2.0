"""Frozen upstream depth/video teachers with real, aligned current/future frames."""
import torch
from lingbotvla.models.vla.vision_models.module_utils import (
    build_depth_model, build_video_model, get_depth_target, get_video_target,
)


def configure_training(root, config):
    config.compute_alignment_loss = True
    config.loss_type = "L1_fm"
    config.use_moe_expert_lr = False
    # Upstream caches image split sizes for the first batch. Validation uses a
    # different batch size, so recompute grid metadata instead of reusing it.
    config.precompute_grid_thw = False
    config.align_params["depth"].update(
        moge_path=str(root / "checkpoints/moge2/model.pt"),
        morgbd_path=str(root / "checkpoints/lingbot-base/depth/model.pt"),
    )
    config.align_params["video"].update(
        ckpt_path=str(root / "checkpoints/lingbot-base/dino_video/teacher_step_10000.pth"),
        config_path=str(root / "checkpoints/lingbot-base/dino_video/config.yaml"),
        attention_mode="sdpa_block_causal", effective_fps=30 / 9,
    )


class Teachers:
    def __init__(self, config):
        self.config = config
        print("LOAD_DEPTH_TEACHERS", flush=True)
        self.depth = build_depth_model(config.align_params)
        print("LOAD_VIDEO_TEACHER", flush=True)
        self.video = build_video_model(config.align_params["video"])
        assert all(not p.requires_grad for m in (*self.depth, self.video) for p in m.parameters())

    @torch.no_grad()
    def targets(self, batch):
        current = batch.pop("pil_images")
        future = batch.pop("future_pil_images")
        assert current.ndim == future.ndim == 5 and current.shape[2] == 3
        with torch.autocast("cuda", dtype=torch.bfloat16):
            depth, _ = get_depth_target("MoRGBD", self.depth, current)
            future_depth, _ = get_depth_target("MoRGBD", self.depth, future)
            video = get_video_target(self.video, current, future, self.config.align_params["video"],
                                     effective_fps=30 / 9)
        targets = dict(depth_targets=depth, future_depth_targets=future_depth,
                       future_video_targets=video["patch"], future_video_current_patch=video["current_patch"])
        assert all(torch.isfinite(v).all() for v in targets.values())
        return targets

"""Read pi0.5's immutable full-window export using LingBot's feature transform."""
from bisect import bisect_right
from functools import lru_cache
from io import BytesIO
from itertools import accumulate
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

HORIZON = 10
TASK = "Place the vegetable in the basket."
JOINTS = [{"arm.position": 14}, {"end.position": 14}, {"effector.position": 2},
          {"waist.position": 4}, {"head.position": 2}, {"base.position": 3}, {"hand.position": 12}]
CAMERAS = ["camera_top", "camera_wrist_left", "camera_wrist_right"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_pose(values):
    """TCP base-frame xyz, rotation-vector, open-positive grip -> xyz, xyzw, grip.

    Choose quaternion sign relative to the fixed home orientation, not w >= 0,
    to avoid a discontinuity near this task's pi-radian home pose.
    """
    values = np.asarray(values, dtype=np.float64)
    shape = values.shape[:-1]
    quat = Rotation.from_rotvec(values[..., 3:6].reshape(-1, 3)).as_quat()
    reference = np.array([2**-.5, 2**-.5, 0., 0.])
    quat *= np.where(quat @ reference < 0, -1., 1.)[:, None]
    return np.concatenate([values[..., :3], quat.reshape(*shape, 4), values[..., 6:7]], -1).astype(np.float32)


def audit_splits(root):
    root = Path(root)
    manifest = json.loads((root / "episode_manifest.json").read_text())
    assert (manifest["fps"], manifest["horizon"], manifest["task"]) == (30, HORIZON, TASK)
    receipts, seen_episodes, seen_groups = {}, set(), set()
    for split, expected in [("train", 109), ("val", 24), ("test", 24)]:
        path = root / split / "meta/full_windows.json"
        rows = json.loads(path.read_text())
        episodes = {r["raw_episode"] for r in rows}
        groups = {r["scene_group"] for r in rows}
        assert len(episodes) == len(rows) == expected
        assert not (episodes & seen_episodes or groups & seen_groups)
        assert all(r["raw_stop"] - r["raw_first"] - HORIZON + 1 == r["valid_starts"] for r in rows)
        seen_episodes |= episodes
        seen_groups |= groups
        receipts[split] = {"episodes": len(rows), "windows": sum(r["valid_starts"] for r in rows),
                           "full_windows_sha256": sha256(path)}
    return {"source": str(root), "manifest_sha256": sha256(root / "episode_manifest.json"), "splits": receipts}


def select_rows(root, split, stage=None, merge_splits=False):
    if merge_splits:
        assert split == "train", "Merged episodes are training data, never held-out evaluation"
    rows = []
    for source in (("train", "val", "test") if merge_splits else (split,)):
        selected = json.loads((Path(root) / source / "meta/full_windows.json").read_text())
        rows.extend([{**row, "source_split": source} for row in selected] if merge_splits else selected)
    rows = [row for row in rows if stage is None or row["stage"] == stage]
    assert rows, f"Empty {split} stage {stage}"
    return rows


def data_receipt(root, stage=None, merge_splits=False):
    receipt = audit_splits(root)
    if stage is not None or merge_splits:
        receipt["selection"] = {"stage": stage, "merge_splits": merge_splits, "splits": {
            split: select_rows(root, split, stage, merge_splits)
            for split in (("train",) if merge_splits else ("train", "val", "test"))}}
    return receipt


def compute_stats(root, output, stage=None, merge_splits=False):
    """Only training full-window starts and their ten target steps enter statistics."""
    root, output = Path(root), Path(output)
    receipt = data_receipt(root, stage, merge_splits)
    states, actions = [], []
    rows = select_rows(root, "train", stage, merge_splits)
    for row in rows:
        table = pq.read_table(root / row.get("source_split", "train") / f"data/chunk-000/episode_{row['episode_index']:06d}.parquet",
                              columns=["state", "actions"])
        n = row["valid_starts"]
        assert len(table) == n + HORIZON - 1
        s, a = (to_pose(table[k].to_pylist()) for k in ("state", "actions"))
        assert np.isfinite(s).all() and np.isfinite(a).all()
        states.append(s[:n])
        actions.extend(a[offset:offset+n] for offset in range(HORIZON))
    stats = {}
    for prefix, values in [("observation.state", states), ("action", actions)]:
        values = np.concatenate(values).astype(np.float64)
        for feature, part in [("end.position", values[:, :7]), ("effector.position", values[:, 7:8])]:
            stats[f"{prefix}.{feature}"] = {"mean": part.mean(0).tolist(),
                                             "std": np.maximum(part.std(0), 1e-6).tolist()}
    result = {"norm_stats": stats, "provenance": receipt,
              "state_count": sum(map(len, states)), "action_count": sum(map(len, actions)),
              "representation": "base xyz metres, quaternion xyzw home hemisphere, open-positive gripper"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


class UR10eDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, processor, config, stats_path, augment=True, auxiliary=False, stage=None, merge_splits=False):
        from lingbotvla.data.vla_data.utils import FeatureTransform

        if split not in ("train", "val", "test"):
            raise ValueError(split)
        self.root, self.split = Path(root), split
        self.rows = select_rows(self.root, split, stage, merge_splits)
        self.ends = list(accumulate(r["valid_starts"] for r in self.rows))
        self.augment = augment and split == "train"
        self.auxiliary = auxiliary
        receipt = json.loads(Path(stats_path).read_text())["provenance"]
        assert receipt == data_receipt(self.root, stage, merge_splits), "Statistics belong to a different export"
        data_config = SimpleNamespace(joints=[repr(j) for j in JOINTS], cameras=CAMERAS,
                                     norm_type=[repr({k: "meanstd"}) for j in JOINTS for k in j])
        self.transform = FeatureTransform(
            str(Path(__file__).resolve().parents[2] / "configs/robot_configs/ur10e.yaml"),
            data_config, config, processor, chunk_size=HORIZON, norm_stats_path=str(stats_path),
            image_augment=False, use_depth_align=auxiliary, use_future_image=auxiliary,
        )

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=16)
    def episode(self, idx):
        table = pq.ParquetFile(self.root / self.rows[idx].get("source_split", self.split) / f"data/chunk-000/episode_{self.rows[idx]['episode_index']:06d}.parquet")
        ends = list(accumulate(table.metadata.row_group(i).num_rows for i in range(table.num_row_groups)))
        return table, ends, to_pose(table.read(columns=["actions"])["actions"].to_pylist())

    @lru_cache(maxsize=8)
    def frames(self, ep, group):
        return self.episode(ep)[0].read_row_group(group, columns=["state", "image", "wrist_image"])

    def raw_frame(self, ep, t):
        _, ends, _ = self.episode(ep)
        group = bisect_right(ends, t)
        return self.frames(ep, group).slice(t - (ends[group - 1] if group else 0), 1).to_pylist()[0]

    def __getitem__(self, index):
        augment_seed = None
        if isinstance(index, tuple):
            index, augment_seed = index
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect_right(self.ends, index)
        t = index - (self.ends[ep - 1] if ep else 0)
        _, _, actions = self.episode(ep)
        row = self.raw_frame(ep, t)
        frame_rows = [row, self.raw_frame(ep, t + HORIZON - 1)] if self.auxiliary else [row]
        images = [np.array(Image.open(BytesIO(r[k]["bytes"])).convert("RGB"))
                  for r in frame_rows for k in ("image", "wrist_image")]
        assert all(im.shape == (224, 224, 3) for im in images)
        if self.augment:
            rng = np.random.default_rng(augment_seed) if augment_seed is not None else np.random
            brightness, contrast = rng.uniform(.95, 1.05, 2)
            for image in images:
                roi = image[28:196].astype(np.float32)
                center = roi.mean((0, 1), keepdims=True)
                image[28:196] = np.clip(np.rint((center + (roi-center)*contrast)*brightness), 0, 255).astype(np.uint8)
        chunk = actions[t:t+HORIZON]
        assert chunk.shape == (HORIZON, 8)
        if self.auxiliary:
            # Teacher helpers expect BCHW; same photometric gains for time and views.
            image, wrist = (torch.from_numpy(np.stack(images[j::2])).permute(0, 3, 1, 2) for j in (0, 1))
        else:
            image, wrist = map(torch.from_numpy, images)
        item = {"state": torch.from_numpy(to_pose(row["state"])), "actions": torch.from_numpy(chunk.copy()),
                "actions_is_pad": torch.zeros(HORIZON, dtype=torch.bool), "task": TASK,
                "image": image, "wrist_image": wrist}
        return self.transform.apply(item)

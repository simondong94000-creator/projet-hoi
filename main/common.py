"""Shared helpers: config, video listing, frame loading, mask storage."""
import glob
import json
import os
import random

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path="main/config.yaml"):
    with open(os.path.join(ROOT, path)) as f:
        cfg = yaml.safe_load(f)
    for k in ("data_dir", "work_dir", "results_dir", "prompts"):
        cfg[k] = os.path.join(ROOT, cfg[k])
    return cfg


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_videos(cfg, only=None):
    ids = sorted(os.path.basename(os.path.dirname(p))
                 for p in glob.glob(os.path.join(cfg["data_dir"], "*", "frames")))
    if only:
        ids = [v for v in ids if v in only]
    return ids


def frames_dir(cfg, video_id):
    return os.path.join(cfg["data_dir"], video_id, "frames")


def frame_paths(cfg, video_id):
    paths = sorted(glob.glob(os.path.join(frames_dir(cfg, video_id), "*.jpg")))
    # sanity check: file number = frame index t (README §3)
    for t, p in enumerate(paths):
        assert os.path.basename(p) == f"{t:06d}.jpg", f"unexpected frame name {p}"
    return paths


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def work_dir(cfg, video_id):
    d = os.path.join(cfg["work_dir"], video_id)
    os.makedirs(d, exist_ok=True)
    return d


def load_prompts(cfg):
    with open(cfg["prompts"]) as f:
        return json.load(f)


# ---- masks: stored bit-packed to keep files small ---------------------------------
def save_masks(path, masks_by_name, shape_hw):
    """masks_by_name: {name: (F, H, W) bool}."""
    packed = {k: np.packbits(v, axis=-1) for k, v in masks_by_name.items()}
    np.savez_compressed(path, height=shape_hw[0], width=shape_hw[1], **packed)


def load_masks(path):
    d = np.load(path)
    W = int(d["width"])
    return {k: np.unpackbits(d[k], axis=-1, count=W).astype(bool)
            for k in d.files if k not in ("height", "width")}

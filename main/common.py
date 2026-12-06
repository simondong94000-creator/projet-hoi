"""Shared helpers: config, command line, video listing, frame loading, work/<video_id>/ files,
mask storage."""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANO_DIR = os.path.join(ROOT, "mano_models")


# ---- config and command line ---------------------------------------------------------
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


def setup_step(doc=None, seed=True):
    """Common start of every step: --videos option (default: every video in data/), config, and
    fixed random seeds if seed. Returns (args, cfg)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = load_config()
    if seed:
        seed_everything(cfg["seed"])
    return args, cfg


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_prompts(cfg):
    return load_json(cfg["prompts"])


# ---- videos and frames ---------------------------------------------------------------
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


def spread_indices(n, k):
    """At most k indices spread evenly over range(n), first and last included."""
    return np.linspace(0, n - 1, min(k, n)).round().astype(int)


# ---- work folder work/<video_id>/ ----------------------------------------------------
def work_dir(cfg, video_id):
    d = os.path.join(cfg["work_dir"], video_id)
    os.makedirs(d, exist_ok=True)
    return d


def missing_files(wd, names):
    return [n for n in names if not os.path.exists(os.path.join(wd, n))]


def ready_videos(cfg, only, needs, hint):
    """(video_id, work folder) of the videos whose work/<video_id>/ already has every file in
    `needs`; the others are reported ("skipped, <hint>") and skipped."""
    for vid in list_videos(cfg, only):
        wd = work_dir(cfg, vid)
        if missing_files(wd, needs):
            print(f"{vid}: skipped, {hint}")
            continue
        yield vid, wd


def load_intrinsics(wd):
    """K (3x3, pixels) estimated in step 2."""
    return np.array(load_json(os.path.join(wd, "intrinsics.json"))["K"], dtype=np.float64)


def load_depth(wd):
    """(F, H, W) depth from step 2, memory-mapped (read only when accessed)."""
    return np.load(os.path.join(wd, "depth.npy"), mmap_mode="r")


def load_work_masks(wd):
    """Masks from step 1: {"hand": (F,H,W) bool, "object": (F,H,W) bool}."""
    return load_masks(os.path.join(wd, "masks.npz"))


# ---- masks: stored bit-packed to keep files small -------------------------------------
def save_masks(path, masks_by_name, shape_hw):
    """masks_by_name: {name: (F, H, W) bool}."""
    packed = {k: np.packbits(v, axis=-1) for k, v in masks_by_name.items()}
    np.savez_compressed(path, height=shape_hw[0], width=shape_hw[1], **packed)


def load_masks(path):
    d = np.load(path)
    W = int(d["width"])
    return {k: np.unpackbits(d[k], axis=-1, count=W).astype(bool)
            for k in d.files if k not in ("height", "width")}


def dilate(mask, px, ellipse=False):
    """Boolean mask dilated by px pixels (square kernel, or elliptic if ellipse)."""
    size = 2 * px + 1
    kernel = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)) if ellipse
              else np.ones((size, size), np.uint8))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)

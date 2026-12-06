"""Step 2 - camera intrinsics and metric depth for every frame with MoGe-3.

    python main/s2_geometry.py                 # every video in data/
    python main/s2_geometry.py --videos easy_01

The camera is fixed (README), so ONE intrinsic matrix is used per video:
  1. MoGe-3 predicts the field of view on a few frames -> median -> K (pixels).
  2. MoGe-3 predicts depth on every frame with that field of view imposed.
  3. Monocular depth flickers in scale from frame to frame. The background is static, so each
     frame is rescaled so that its background matches a reference background depth.

Needs work/<video_id>/masks.npz from step 1 (to know which pixels are background).
Outputs in work/<video_id>/:
  intrinsics.json   {"K": 3x3 pixels, "fov_x_deg": ...}
  depth.npy         (F, H, W) float16, meters, 0 where invalid
  depth_scale.npy   (F,) scale applied to each frame in step 3
"""
import json
import math
import os
import warnings

import numpy as np
import torch

import common


def load_frame(path, device):
    """RGB frame -> (3, H, W) tensor in [0, 1], MoGe's input format."""
    rgb = common.read_rgb(path)
    return torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)


def infer(model, images, gcfg, **kw):
    return model.infer(images, refine_steps=gcfg["refine_steps"], use_fp16=gcfg["use_fp16"], **kw)


@torch.inference_mode()
def estimate_fov(model, paths, n, gcfg, device):
    """Median horizontal FoV (degrees) over n frames spread across the video."""
    fovs = []
    for i in common.spread_indices(len(paths), n):
        out = infer(model, load_frame(paths[i], device), gcfg)
        fx_norm = float(out["intrinsics"][0, 0])            # normalized by image width
        fovs.append(math.degrees(2 * math.atan(0.5 / fx_norm)))
    return float(np.median(fovs)), fovs


def intrinsics_from_fov(fov_x_deg, H, W):
    fx = 0.5 * W / math.tan(math.radians(fov_x_deg) / 2)
    return np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=np.float64)


@torch.inference_mode()
def predict_depth(model, paths, fov_x, gcfg, device, hw):
    # in RAM (<0.5 GB per video), not a memmap: writing a memmap on Runpod's network volume
    # (/workspace) crashes with "Bus error"; the file is written once at the end with np.save
    depth = np.zeros((len(paths), *hw), np.float16)
    bs = gcfg["batch_size"]
    for s in range(0, len(paths), bs):
        batch = torch.stack([load_frame(p, device) for p in paths[s:s + bs]])
        out = infer(model, batch, gcfg, fov_x=fov_x)
        d = out["depth"].float()
        d = torch.where(out["mask"].bool() & torch.isfinite(d), d, torch.zeros_like(d))
        depth[s:s + len(batch)] = d.cpu().numpy().astype(np.float16)
    return depth


def stabilize_scale(depth, masks, gcfg):
    """Rescale every frame so that its static background agrees with a reference depth."""
    F = depth.shape[0]
    fg = masks["hand"] | masks["object"]

    def background(t):
        return ~common.dilate(fg[t], gcfg["bg_dilate_px"]) & (depth[t] > 0)

    # reference: per-pixel median over a few frames, background pixels only
    ref_idx = common.spread_indices(F, gcfg["num_ref_frames"])
    stack = np.stack([np.where(background(t), depth[t].astype(np.float32), np.nan) for t in ref_idx])
    with warnings.catch_warnings():          # pixels never visible as background -> NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(stack, axis=0)

    scales = np.ones(F, np.float32)
    for t in range(F):
        m = background(t) & np.isfinite(ref)
        if m.sum() > 500:
            scales[t] = np.median(ref[m] / depth[t][m].astype(np.float32))
    # one global factor is kept (the median frame keeps its own metric scale)
    scales /= np.median(scales)
    for t in range(F):
        depth[t] = (depth[t].astype(np.float32) * scales[t]).astype(np.float16)
    return scales


def main():
    args, cfg = common.setup_step(__doc__)
    gcfg = cfg["geometry"]
    device = torch.device("cuda")

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(gcfg["moge_model"]).to(device).eval()

    for vid, wd in common.ready_videos(cfg, args.videos, ["masks.npz"], "run step 1 (masks) first"):
        paths = common.frame_paths(cfg, vid)
        H, W = common.read_rgb(paths[0]).shape[:2]

        fov_x, fovs = estimate_fov(model, paths, gcfg["num_fov_frames"], gcfg, device)
        K = intrinsics_from_fov(fov_x, H, W)
        with open(os.path.join(wd, "intrinsics.json"), "w") as f:
            json.dump({"K": K.tolist(), "fov_x_deg": fov_x, "fov_samples": fovs}, f, indent=1)

        depth = predict_depth(model, paths, fov_x, gcfg, device, (H, W))
        scales = stabilize_scale(depth, common.load_work_masks(wd), gcfg)
        np.save(os.path.join(wd, "depth.npy"), depth)
        np.save(os.path.join(wd, "depth_scale.npy"), scales)
        print(f"{vid}: fov_x={fov_x:.1f} deg (spread {np.std(fovs):.1f}), fx={K[0, 0]:.0f}px, "
              f"depth scale correction in [{scales.min():.3f}, {scales.max():.3f}]")


if __name__ == "__main__":
    main()

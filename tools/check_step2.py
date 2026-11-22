"""Visual check of steps 1-2: masks over the frame + depth map, for a few frames.

    python tools/check_step2.py --video_id easy_01      # -> check_step2_easy_01.jpg
"""
import argparse
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "main")
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", required=True)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    cfg = common.load_config()
    wd = common.work_dir(cfg, args.video_id)
    paths = common.frame_paths(cfg, args.video_id)
    masks = common.load_masks(f"{wd}/masks.npz")
    depth = np.load(f"{wd}/depth.npy", mmap_mode="r")
    K = json.load(open(f"{wd}/intrinsics.json"))["K"]
    print("K =", np.round(K, 1).tolist())

    rows = []
    for t in np.linspace(0, len(paths) - 1, args.n).round().astype(int):
        img = cv2.imread(paths[t])
        over = img.copy()
        over[masks["hand"][t]] = (0.5 * over[masks["hand"][t]] + [127, 100, 0]).astype(np.uint8)
        over[masks["object"][t]] = (0.5 * over[masks["object"][t]] + [0, 127, 0]).astype(np.uint8)
        d = depth[t].astype(np.float32)
        valid = d > 0
        lo, hi = np.percentile(d[valid], [2, 98]) if valid.any() else (0, 1)
        dv = cv2.applyColorMap((np.clip((d - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8),
                               cv2.COLORMAP_TURBO)
        dv[~valid] = 0
        cv2.putText(over, f"t={t}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(dv, f"{lo:.2f}-{hi:.2f} m", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        rows.append(np.hstack([over, dv]))
    out = f"check_step2_{args.video_id}.jpg"
    cv2.imwrite(out, np.vstack(rows))
    print("wrote", out)


if __name__ == "__main__":
    main()

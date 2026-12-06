"""Visual check of steps 1-2: masks over the frame + depth map, for a few frames.

    python tools/check_step2.py --video_id easy_01      # -> check_step2_easy_01.jpg
"""
import cv2
import numpy as np

from check_utils import common, label, open_video, tint, video_parser


def depth_view(d):
    """(H,W) depth as colours (TURBO) between its 2nd and 98th percentiles; black where invalid."""
    valid = d > 0
    lo, hi = np.percentile(d[valid], [2, 98]) if valid.any() else (0, 1)
    dv = cv2.applyColorMap((np.clip((d - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8),
                           cv2.COLORMAP_TURBO)
    dv[~valid] = 0
    label(dv, f"{lo:.2f}-{hi:.2f} m", scale=1)
    return dv


def main():
    ap = video_parser(__doc__)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    cfg, wd, K, paths = open_video(args.video_id)
    masks = common.load_work_masks(wd)
    depth = common.load_depth(wd)
    print("K =", np.round(K, 1).tolist())

    rows = []
    for t in common.spread_indices(len(paths), args.n):
        over = cv2.imread(paths[t])
        tint(over, masks["hand"][t], (127, 100, 0))
        tint(over, masks["object"][t], (0, 127, 0))
        label(over, f"t={t}", scale=1)
        rows.append(np.hstack([over, depth_view(depth[t].astype(np.float32))]))
    out = f"check_step2_{args.video_id}.jpg"
    cv2.imwrite(out, np.vstack(rows))
    print("wrote", out)


if __name__ == "__main__":
    main()

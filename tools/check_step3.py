"""Visual check of step 3: MANO hand projected on the frames, and the hand depth over time.

    python tools/check_step3.py --video_id easy_01      # -> check_step3_easy_01.mp4 + _depth.png
Needs smplx and mano_models/MANO_RIGHT.pkl.
"""
import argparse
import json
import sys

import cv2
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import smplx
import torch

sys.path.insert(0, "main")
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", required=True)
    args = ap.parse_args()
    cfg = common.load_config()
    wd = common.work_dir(cfg, args.video_id)
    h = np.load(f"{wd}/hand.npz")
    K = np.array(json.load(open(f"{wd}/intrinsics.json"))["K"])
    paths = common.frame_paths(cfg, args.video_id)

    mano = smplx.MANO("mano_models", is_rhand=True, use_pca=False, flat_hand_mean=True)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    with torch.no_grad():
        out = mano(global_orient=f(h["pose"][:, :3]), hand_pose=f(h["pose"][:, 3:]),
                   betas=f(h["betas"])[None].expand(len(paths), -1), transl=f(h["transl"]))
    V, J = out.vertices.numpy(), out.joints.numpy()

    frames = []
    for t, p in enumerate(paths):
        img = cv2.imread(p)
        uv = (V[t, :, :2] / V[t, :, 2:]) * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
        for u, v in uv.astype(int):
            cv2.circle(img, (u, v), 1, (255, 200, 0), -1)
        if not h["valid"][t]:
            cv2.putText(img, "no hand mask", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(img, f"t={t}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        frames.append(img[:, :, ::-1])
    imageio.mimwrite(f"check_step3_{args.video_id}.mp4", frames, fps=30)

    plt.figure(figsize=(9, 3))
    plt.plot(J[:, 0, 2], label="wrist depth (m)")
    plt.xlabel("frame"); plt.ylabel("z (m)"); plt.legend(); plt.tight_layout()
    plt.savefig(f"check_step3_{args.video_id}_depth.png")
    print(f"wrote check_step3_{args.video_id}.mp4 and _depth.png | wrist depth "
          f"{J[:, 0, 2].min():.2f}-{J[:, 0, 2].max():.2f} m")


if __name__ == "__main__":
    main()

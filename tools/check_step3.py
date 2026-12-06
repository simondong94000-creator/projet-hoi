"""Visual check of step 3: MANO hand projected on the frames, and the hand depth over time.

    python tools/check_step3.py --video_id easy_01      # -> check_step3_easy_01.mp4 + _depth.png
Needs smplx and mano_models/MANO_RIGHT.pkl.
"""
import cv2
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from check_utils import RED, label, open_video, video_parser  # noqa: E402
import mano_utils  # noqa: E402
import mesh_utils  # noqa: E402


def main():
    args = video_parser(__doc__).parse_args()
    cfg, wd, K, paths = open_video(args.video_id)
    h = np.load(f"{wd}/hand.npz")
    V, J = mano_utils.mano_forward(mano_utils.load_mano(), h["pose"], h["betas"], h["transl"])

    frames = []
    for t, p in enumerate(paths):
        img = cv2.imread(p)
        for u, v in mesh_utils.project_points(V[t], K).astype(int):
            cv2.circle(img, (u, v), 1, (255, 200, 0), -1)
        if not h["valid"][t]:
            label(img, "no hand mask", y=60, bgr=RED)
        label(img, f"t={t}")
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

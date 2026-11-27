"""Visual check of step 4b: tracked object (green) vs SAM3 object mask (red outline), as a video.

    /root/venv/bin/python tools/check_step4b.py --video_id easy_01   # -> check_step4b_easy_01.mp4
"""
import argparse
import json
import sys

import cv2
import numpy as np
import trimesh

sys.path.insert(0, "main")
import common  # noqa: E402
import mesh_utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", required=True)
    args = ap.parse_args()
    cfg = common.load_config()
    wd = common.work_dir(cfg, args.video_id)
    pose = np.load(f"{wd}/object_pose.npz")
    K = np.array(json.load(open(f"{wd}/intrinsics.json"))["K"])
    mesh = trimesh.load(f"{wd}/object_mesh.ply", force="mesh")
    masks = common.load_masks(f"{wd}/masks.npz")
    paths = common.frame_paths(cfg, args.video_id)

    H, W = masks["object"].shape[1:]
    out = cv2.VideoWriter(f"check_step4b_{args.video_id}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for t, p in enumerate(paths):
        img = cv2.imread(p)
        V = mesh.vertices @ pose["R"][t].T + pose["T"][t]
        sil = mesh_utils.silhouette(V, mesh.faces, K, (H, W))
        img[sil] = (0.5 * img[sil] + [0, 127, 0]).astype(np.uint8)
        cnts, _ = cv2.findContours(masks["object"][t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (0, 0, 255), 2)
        txt = f"t={t} IoU {pose['iou'][t]:.2f}" + ("" if pose["visible"][t] else " (hidden: pose kept)")
        cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(img)
    out.release()
    print(f"wrote check_step4b_{args.video_id}.mp4 | IoU median {np.median(pose['iou']):.2f} | "
          f"frames with IoU < 0.5: {int((pose['iou'] < 0.5).sum())}")


if __name__ == "__main__":
    main()

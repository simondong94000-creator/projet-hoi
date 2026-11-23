"""Visual check of step 4a: SAM 3D mesh (green) vs SAM3 object mask (red outline) on the anchor frame.

    python tools/check_step4a.py --video_id easy_01        # -> check_step4a_easy_01.jpg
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
    info = json.load(open(f"{wd}/object_anchor.json"))
    K = np.array(json.load(open(f"{wd}/intrinsics.json"))["K"])
    t = info["frame"]
    mesh = trimesh.load(f"{wd}/object_mesh.ply", force="mesh")
    V = mesh.vertices @ np.array(info["R"]).T + np.array(info["t"])        # object -> camera
    img = cv2.imread(common.frame_paths(cfg, args.video_id)[t])
    mask = common.load_masks(f"{wd}/masks.npz")["object"][t]
    sil = mesh_utils.silhouette(V, mesh.faces, K, mask.shape)

    over = img.copy()
    over[sil] = (0.5 * over[sil] + [0, 127, 0]).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cnts, -1, (0, 0, 255), 2)
    cv2.putText(over, f"frame {t}  IoU {mesh_utils.iou(sil, mask):.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # the mesh alone from 3 directions (orthographic point plot), to judge its shape
    views = []
    for R in (np.eye(3), trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])[:3, :3],
              trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])[:3, :3]):
        P = mesh.vertices @ R.T
        canvas = np.full((240, 240, 3), 30, np.uint8)
        s = 200 / max(np.ptp(P[:, :2], 0).max(), 1e-6)
        uv = ((P[:, :2] - P[:, :2].mean(0)) * s + 120).astype(int)
        for u, v in uv:
            cv2.circle(canvas, (u, v), 1, (0, 255, 0), -1)
        views.append(canvas)
    strip = np.hstack(views)
    strip = cv2.resize(strip, (over.shape[1], int(strip.shape[0] * over.shape[1] / strip.shape[1])))
    cv2.imwrite(f"check_step4a_{args.video_id}.jpg", np.vstack([over, strip]))
    e = np.array(info["extents_m"]) * 100
    print(f"wrote check_step4a_{args.video_id}.jpg | {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} cm, "
          f"{info['faces']} faces, closed={info['watertight']}")


if __name__ == "__main__":
    main()

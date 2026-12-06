"""Visual check of step 4a: SAM 3D mesh (green) vs SAM3 object mask (red outline) on the anchor frame.

    python tools/check_step4a.py --video_id easy_01        # -> check_step4a_easy_01.jpg
"""
import cv2
import numpy as np
import trimesh

from check_utils import GREEN, common, label, open_video, outline, tint, video_parser
import mesh_utils


def point_views(vertices, size=240):
    """The mesh alone from 3 directions (orthographic point plot), to judge its shape."""
    views = []
    for R in (np.eye(3), trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])[:3, :3],
              trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])[:3, :3]):
        P = vertices @ R.T
        canvas = np.full((size, size, 3), 30, np.uint8)
        s = 200 / max(np.ptp(P[:, :2], 0).max(), 1e-6)
        uv = ((P[:, :2] - P[:, :2].mean(0)) * s + size // 2).astype(int)
        for u, v in uv:
            cv2.circle(canvas, (u, v), 1, (0, 255, 0), -1)
        views.append(canvas)
    return np.hstack(views)


def main():
    args = video_parser(__doc__).parse_args()
    cfg, wd, K, paths = open_video(args.video_id)
    info = common.load_json(f"{wd}/object_anchor.json")
    t = info["frame"]
    mesh = trimesh.load(f"{wd}/object_mesh.ply", force="mesh")
    V = mesh.vertices @ np.array(info["R"]).T + np.array(info["t"])        # object -> camera
    mask = common.load_work_masks(wd)["object"][t]
    sil = mesh_utils.silhouette(V, mesh.faces, K, mask.shape)

    over = cv2.imread(paths[t])
    tint(over, sil, GREEN)
    outline(over, mask)
    label(over, f"frame {t}  IoU {mesh_utils.iou(sil, mask):.2f}")

    strip = point_views(mesh.vertices)
    strip = cv2.resize(strip, (over.shape[1], int(strip.shape[0] * over.shape[1] / strip.shape[1])))
    cv2.imwrite(f"check_step4a_{args.video_id}.jpg", np.vstack([over, strip]))
    e = np.array(info["extents_m"]) * 100
    print(f"wrote check_step4a_{args.video_id}.jpg | {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} cm, "
          f"{info['faces']} faces, closed={info['watertight']}")


if __name__ == "__main__":
    main()

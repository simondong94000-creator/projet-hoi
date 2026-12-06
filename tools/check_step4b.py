"""Visual check of step 4b: tracked object (green) vs SAM3 object mask (red outline), as a video.

    /root/venv/bin/python tools/check_step4b.py --video_id easy_01   # -> check_step4b_easy_01.mp4
"""
import cv2
import numpy as np
import trimesh

from check_utils import GREEN, common, label, open_video, outline, tint, video_parser
import mesh_utils


def main():
    args = video_parser(__doc__).parse_args()
    cfg, wd, K, paths = open_video(args.video_id)
    pose = np.load(f"{wd}/object_pose.npz")
    mesh = trimesh.load(f"{wd}/object_mesh.ply", force="mesh")
    masks = common.load_work_masks(wd)

    H, W = masks["object"].shape[1:]
    out = cv2.VideoWriter(f"check_step4b_{args.video_id}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for t, p in enumerate(paths):
        img = cv2.imread(p)
        V = mesh.vertices @ pose["R"][t].T + pose["T"][t]
        tint(img, mesh_utils.silhouette(V, mesh.faces, K, (H, W)), GREEN)
        outline(img, masks["object"][t])
        label(img, f"t={t} IoU {pose['iou'][t]:.2f}" + ("" if pose["visible"][t] else " (hidden: pose kept)"))
        out.write(img)
    out.release()
    print(f"wrote check_step4b_{args.video_id}.mp4 | IoU median {np.median(pose['iou']):.2f} | "
          f"frames with IoU < 0.5: {int((pose['iou'] < 0.5).sum())}")


if __name__ == "__main__":
    main()

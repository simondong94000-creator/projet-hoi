"""Step 4a - metric object mesh with SAM 3D Objects, on one "anchor" frame per video.

    python main/s4a_object_mesh.py                 # every video with steps 1-2 done
    python main/s4a_object_mesh.py --videos easy_01

Runs in the SAM 3D Objects environment (see docs/setup_sam3d.md).

Per video:
  1. anchor frame: "sam3d_frame" in main/prompts.json if given (manual frame choice is allowed,
     README §4), otherwise the frame where the object mask is largest (least occluded);
  2. SAM 3D Objects on that image + object mask, WITH our MoGe point map, so that the predicted
     layout (rotation, translation, scale) is metric and in our camera frame;
  3. mesh moved into the camera frame of the anchor frame, cleaned (one closed surface,
     <= max_faces faces), centered at its area-weighted centroid;
  4. check: IoU between the mesh silhouette and the SAM3 mask on the anchor frame.

Outputs in work/<video_id>/:
  object_mesh.ply     mesh in the OBJECT frame (= camera axes at the anchor frame), centroid at 0
  object_anchor.json  {"frame", "R" (3x3, = identity), "t" (centroid in the camera), "iou", ...}
  object_raw.ply      SAM 3D mesh in the camera frame before cleaning (for inspection)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import trimesh

import common
import mesh_utils

# SAM 3D exports its glb "y-up": glb = local @ A  (postprocessing_utils.to_glb)
A_ZUP_TO_YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def pick_anchor(obj_masks, prompts):
    if "sam3d_frame" in prompts:
        return int(prompts["sam3d_frame"]), "manual"
    return int(obj_masks.reshape(len(obj_masks), -1).sum(1).argmax()), "largest object mask"


def mesh_to_camera(output, glb):
    """SAM 3D local mesh -> OpenCV camera frame (meters)."""
    from sam3d_objects.utils.visualization.scene_visualizer import SceneVisualizer

    V_glb = np.asarray(glb.vertices, dtype=np.float64)
    gs_xyz = output["gaussian"][0].get_xyz.detach().cpu().numpy()
    # undo the y-up rotation; check against the Gaussians, which live in the local frame
    cands = {"undo y-up": V_glb @ A_ZUP_TO_YUP.T, "as is": V_glb}
    from scipy.spatial import cKDTree
    kd = cKDTree(gs_xyz)
    errs = {k: float(np.median(kd.query(v)[0])) for k, v in cands.items()}
    best = min(errs, key=errs.get)
    V_local = torch.tensor(cands[best], dtype=torch.float32, device=output["rotation"].device)

    pc = SceneVisualizer.object_pointcloud(points_local=V_local[None], quat_l2c=output["rotation"],
                                           trans_l2c=output["translation"], scale_l2c=output["scale"])
    V_p3d = pc.points_list()[0].detach().cpu().numpy()
    return V_p3d * mesh_utils.CV_TO_P3D, best, errs     # p3d -> OpenCV (same flip both ways)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = common.load_config()
    ocfg = cfg["object"]
    common.seed_everything(cfg["seed"])
    all_prompts = common.load_prompts(cfg)

    sdir = os.path.join(common.ROOT, ocfg["sam3d_dir"])
    sys.path.insert(0, os.path.join(sdir, "notebook"))
    sys.path.insert(0, sdir)
    from inference import Inference
    model = Inference(os.path.join(sdir, ocfg["sam3d_config"]), compile=False)

    for vid in common.list_videos(cfg, args.videos):
        wd = common.work_dir(cfg, vid)
        if not os.path.exists(os.path.join(wd, "depth.npy")):
            print(f"{vid}: skipped, run steps 1-2 first")
            continue
        K = np.array(json.load(open(os.path.join(wd, "intrinsics.json")))["K"])
        obj_masks = common.load_masks(os.path.join(wd, "masks.npz"))["object"]
        t, how = pick_anchor(obj_masks, all_prompts.get(vid, {}))

        image = common.read_rgb(common.frame_paths(cfg, vid)[t])
        mask = obj_masks[t]
        depth = np.load(os.path.join(wd, "depth.npy"), mmap_mode="r")[t]
        pointmap = mesh_utils.depth_to_points(depth, K) * mesh_utils.CV_TO_P3D   # SAM 3D wants p3d axes
        output = model(image, mask, seed=ocfg["sam3d_seed"],
                       pointmap=torch.tensor(pointmap, dtype=torch.float32))

        glb = output["glb"]
        if isinstance(glb, trimesh.Scene):
            glb = glb.dump(concatenate=True)
        V_cam, frame_used, errs = mesh_to_camera(output, glb)
        raw = trimesh.Trimesh(V_cam, np.asarray(glb.faces), process=False)
        raw.export(os.path.join(wd, "object_raw.ply"))

        mesh = mesh_utils.clean_mesh(raw, ocfg["max_faces"], ocfg["remesh_resolution"])
        c = mesh.centroid.copy()                       # area-weighted surface centroid
        sil = mesh_utils.silhouette(mesh.vertices, mesh.faces, K, mask.shape)
        score = mesh_utils.iou(sil, mask)
        mesh.vertices -= c                              # object frame: camera axes, centroid at 0
        mesh.export(os.path.join(wd, "object_mesh.ply"))

        size = mesh.extents
        info = {"frame": t, "frame_choice": how, "R": np.eye(3).tolist(), "t": c.tolist(),
                "iou": float(score), "extents_m": size.tolist(), "faces": int(len(mesh.faces)),
                "watertight": bool(mesh.is_watertight), "glb_axes": frame_used, "glb_axes_err": errs}
        with open(os.path.join(wd, "object_anchor.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"{vid}: anchor frame {t} ({how}) | size {size[0]*100:.1f} x {size[1]*100:.1f} x "
              f"{size[2]*100:.1f} cm | {len(mesh.faces)} faces, closed={mesh.is_watertight} | "
              f"IoU with mask {score:.2f} | depth {c[2]:.2f} m | axes '{frame_used}'")


if __name__ == "__main__":
    main()

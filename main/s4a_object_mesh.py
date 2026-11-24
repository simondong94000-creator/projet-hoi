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


def mesh_candidates(output, glb):
    """Every plausible reading of SAM 3D's glb in our OpenCV camera frame.

    The exported glb may or may not be rotated "y-up", may or may not already contain the
    layout (rotation/translation/scale), and the layout lives in PyTorch3D camera axes. Rather
    than trusting one guess, build all combinations; the caller keeps the one whose silhouette
    matches the SAM3 mask.
    """
    from sam3d_objects.utils.visualization.scene_visualizer import SceneVisualizer

    V_glb = np.asarray(glb.vertices, dtype=np.float64)
    locals_ = {"undo y-up": V_glb @ A_ZUP_TO_YUP.T, "as is": V_glb, "y-up": V_glb @ A_ZUP_TO_YUP}
    dev = output["rotation"].device
    cands = {}
    for name, V in locals_.items():
        pc = SceneVisualizer.object_pointcloud(
            points_local=torch.tensor(V, dtype=torch.float32, device=dev)[None],
            quat_l2c=output["rotation"], trans_l2c=output["translation"], scale_l2c=output["scale"])
        P = pc.points_list()[0].detach().cpu().numpy().astype(np.float64)
        cands[f"{name} + layout, p3d->cv"] = P * mesh_utils.CV_TO_P3D
        cands[f"{name} + layout, no flip"] = P
        cands[f"{name}, already placed, p3d->cv"] = V * mesh_utils.CV_TO_P3D
        cands[f"{name}, already placed, no flip"] = V
    return cands


def pick_candidate(cands, faces, K, mask):
    scores = {}
    for name, V in cands.items():
        if np.median(V[:, 2]) <= 0:              # behind the camera
            scores[name] = 0.0
            continue
        scores[name] = float(mesh_utils.iou(mesh_utils.silhouette(V, faces, K, mask.shape), mask))
    best = max(scores, key=scores.get)
    return best, scores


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
        faces = np.asarray(glb.faces)
        cands = mesh_candidates(output, glb)
        frame_used, scores = pick_candidate(cands, faces, K, mask)
        raw = trimesh.Trimesh(cands[frame_used], faces, process=False)
        raw.export(os.path.join(wd, "object_raw.ply"))

        mesh = mesh_utils.clean_mesh(raw, ocfg["max_faces"], ocfg["remesh_resolution"])
        c = mesh.centroid.copy()                       # area-weighted surface centroid
        sil = mesh_utils.silhouette(mesh.vertices, mesh.faces, K, mask.shape)
        score = mesh_utils.iou(sil, mask)
        mesh.vertices -= c                              # object frame: camera axes, centroid at 0
        mesh.export(os.path.join(wd, "object_mesh.ply"))

        d_mask = depth[mask].astype(np.float32)
        moge_z = float(np.median(d_mask[d_mask > 0])) if (d_mask > 0).any() else float("nan")
        size = mesh.extents
        info = {"frame": t, "frame_choice": how, "R": np.eye(3).tolist(), "t": c.tolist(),
                "iou": float(score), "extents_m": size.tolist(), "faces": int(len(mesh.faces)),
                "watertight": bool(mesh.is_watertight), "glb_axes": frame_used, "candidate_iou": scores, "moge_depth_in_mask": moge_z}
        with open(os.path.join(wd, "object_anchor.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"{vid}: anchor frame {t} ({how}) | size {size[0]*100:.1f} x {size[1]*100:.1f} x "
              f"{size[2]*100:.1f} cm | {len(mesh.faces)} faces, closed={mesh.is_watertight} | "
              f"IoU with mask {score:.2f} | depth {c[2]:.2f} m (MoGe in mask {moge_z:.2f} m) | axes '{frame_used}'")
        if score < 0.5:
            print("   WARNING low IoU; candidate IoUs: "
                  + ", ".join(f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda x: -x[1])[:4]))


if __name__ == "__main__":
    main()
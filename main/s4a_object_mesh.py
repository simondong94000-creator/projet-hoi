"""Step 4a - metric object mesh with SAM 3D Objects, on one "anchor" frame per video.

    python main/s4a_object_mesh.py                 # every video with steps 1-2 done
    python main/s4a_object_mesh.py --videos easy_01

Runs in the SAM 3D Objects environment, created by main/setup_sam3d.sh.

Per video:
  1. anchor frame: "sam3d_frame" in main/prompts.json if given (manual frame choice is allowed,
     README §4), otherwise the frame where the object mask is largest (least occluded); with
     object.anchor_trials = N > 1, N frames are tried and the mesh whose silhouette best matches
     the SAM3 mask is kept;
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
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (set before torch)
import numpy as np
import torch
import trimesh

import common
import mesh_utils

# SAM 3D exports its glb "y-up": glb = local @ A  (postprocessing_utils.to_glb)
A_ZUP_TO_YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


# ---------------------------------------------------------------- anchor frame choice
def anchor_candidates(obj_masks, hand_masks, prompts, n, near_px=25, min_gap=15):
    """Up to n anchor frames to try, best first.

    The object must be fully visible, i.e. not touched by the hand. First frame: among frames
    where the object mask stays more than near_px pixels away from the hand mask, the one with the
    largest object mask (closest view); if the hand is always near the object, the largest mask.
    "sam3d_frame" in prompts.json overrides it (README §4) and is then used alone. Then: other
    unoccluded frames with large object masks, at least min_gap frames apart (different views of
    the object). The final anchor is the trial whose mesh silhouette best matches the SAM3 mask
    (no ground truth involved).
    """
    if "sam3d_frame" in prompts:
        return [(int(prompts["sam3d_frame"]), "manual")]
    area = obj_masks.reshape(len(obj_masks), -1).sum(1).astype(float)
    free = np.array([not (common.dilate(h, near_px) & o).any() for o, h in zip(obj_masks, hand_masks)])
    big = area > 0.5 * np.median(area[area > 0])
    if (free & big).any():
        out = [(int(np.where(free & big, area, -1).argmax()), "largest unoccluded object mask")]
    else:
        out = [(int(area.argmax()), "largest object mask (hand always close)")]
    if n <= 1:
        return out
    for pool, label in ((free & big, "unoccluded"), (big, "large mask")):
        for t in np.argsort(-np.where(pool, area, -1)):
            if len(out) >= n or not pool[t]:
                break
            if all(abs(int(t) - u) >= min_gap for u, _ in out):
                out.append((int(t), f"trial ({label})"))
    return out


# ---------------------------------------------------------------- SAM 3D Objects
def make_deterministic():
    """Ask torch for deterministic GPU kernels (SAM 3D otherwise gives a different mesh at each
    run, even with the same seed). warn_only: ops without a deterministic version still run."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_sam3d(ocfg):
    sdir = os.path.join(common.ROOT, ocfg["sam3d_dir"])
    sys.path.insert(0, os.path.join(sdir, "notebook"))
    sys.path.insert(0, sdir)
    from inference import Inference
    return Inference(os.path.join(sdir, ocfg["sam3d_config"]), compile=False)


def reconstruct(model, image, mask, depth, K, ocfg):
    """SAM 3D on one frame -> (clean mesh in the camera frame, raw mesh, axes, candidate IoUs, IoU)."""
    pointmap = mesh_utils.depth_to_points(depth, K) * mesh_utils.CV_TO_P3D   # SAM 3D wants p3d axes
    common.seed_everything(ocfg["sam3d_seed"])   # same random state for every call, whatever ran before
    output = model(image, mask, seed=ocfg["sam3d_seed"],
                   pointmap=torch.tensor(pointmap, dtype=torch.float32))
    glb = output["glb"]
    if isinstance(glb, trimesh.Scene):
        glb = glb.dump(concatenate=True)
    faces = np.asarray(glb.faces)
    cands = mesh_candidates(output, glb)
    frame_used, scores = pick_candidate(cands, faces, K, mask)
    raw = trimesh.Trimesh(cands[frame_used], faces, process=False)
    mesh = mesh_utils.clean_mesh(raw, ocfg["max_faces"], ocfg["remesh_resolution"])
    sil = mesh_utils.silhouette(mesh.vertices, mesh.faces, K, mask.shape)
    return mesh, raw, frame_used, scores, float(mesh_utils.iou(sil, mask))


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


# ---------------------------------------------------------------- one video
def fmt_cm(extents):
    return " x ".join(f"{x * 100:.1f}" for x in extents)


def process_video(model, vid, wd, frames, prompts, ocfg):
    K = common.load_intrinsics(wd)
    masks = common.load_work_masks(wd)
    obj_masks = masks["object"]
    depth_all = common.load_depth(wd)
    trials = anchor_candidates(obj_masks, masks["hand"], prompts, int(ocfg.get("anchor_trials", 1)))

    # reconstruct every candidate frame, keep the best mesh-vs-mask IoU
    best, tried = None, []
    for t, how in trials:
        mesh, raw, axes, scores, score = reconstruct(model, common.read_rgb(frames[t]), obj_masks[t],
                                                     np.asarray(depth_all[t]), K, ocfg)
        tried.append({"frame": t, "how": how, "iou": score,
                      "extents_cm": [round(x * 100, 1) for x in mesh.extents]})
        if len(trials) > 1:
            print(f"   {vid} trial frame {t} ({how}): IoU {score:.2f}, size {fmt_cm(mesh.extents)} cm")
        if best is None or score > best[-1]:
            best = (t, how, mesh, raw, axes, scores, score)
    t, how, mesh, raw, axes, scores, score = best

    raw.export(os.path.join(wd, "object_raw.ply"))
    c = mesh.centroid.copy()                       # area-weighted surface centroid
    mesh.vertices -= c                              # object frame: camera axes, centroid at 0
    mesh.export(os.path.join(wd, "object_mesh.ply"))

    d_mask = np.asarray(depth_all[t])[obj_masks[t]].astype(np.float32)
    moge_z = float(np.median(d_mask[d_mask > 0])) if (d_mask > 0).any() else float("nan")
    info = {"frame": t, "frame_choice": how, "R": np.eye(3).tolist(), "t": c.tolist(),
            "iou": float(score), "extents_m": mesh.extents.tolist(), "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight), "glb_axes": axes, "candidate_iou": scores,
            "moge_depth_in_mask": moge_z, "trials": tried}
    with open(os.path.join(wd, "object_anchor.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"{vid}: anchor frame {t} ({how}) | size {fmt_cm(mesh.extents)} cm | "
          f"{len(mesh.faces)} faces, closed={mesh.is_watertight} | "
          f"IoU with mask {score:.2f} | depth {c[2]:.2f} m (MoGe in mask {moge_z:.2f} m) | axes '{axes}'")
    if score < 0.5:
        print("   WARNING low IoU; candidate IoUs: "
              + ", ".join(f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda x: -x[1])[:4]))


def main():
    args, cfg = common.setup_step(__doc__)
    ocfg = cfg["object"]
    make_deterministic()
    all_prompts = common.load_prompts(cfg)
    model = load_sam3d(ocfg)

    needs = ["masks.npz", "intrinsics.json", "depth.npy"]
    for vid, wd in common.ready_videos(cfg, args.videos, needs, "run steps 1-2 first"):
        process_video(model, vid, wd, common.frame_paths(cfg, vid), all_prompts.get(vid, {}), ocfg)


if __name__ == "__main__":
    main()

"""Step 1 - hand and object masks for every frame with SAM3 (point prompts, README §4).

    python main/s1_masks.py                 # every video in data/
    python main/s1_masks.py --videos easy_01

Output: work/<video_id>/masks.npz with boolean arrays `hand` and `object` of shape (F, H, W).
"""
import argparse
import os

import numpy as np
import torch

import common

OBJ_IDS = {"hand": 1, "object": 2}


def build_tracker():
    from sam3.model_builder import build_sam3_video_model
    model = build_sam3_video_model()
    tracker = model.tracker
    tracker.backbone = model.detector.backbone   # as in sam3_for_sam2_video_task_example
    return tracker


@torch.inference_mode()
def segment_video(tracker, frames_dir, prompts, num_frames):
    state = tracker.init_state(video_path=frames_dir, offload_video_to_cpu=True)
    H, W = state["video_height"], state["video_width"]

    # 1) add every click (several frames and both targets are allowed)
    for p in prompts:
        pts = np.asarray(p["points"], dtype=np.float32)
        rel = torch.tensor(pts / np.array([W, H], dtype=np.float32))
        lab = torch.tensor(np.asarray(p["labels"], dtype=np.int32))
        tracker.add_new_points_or_box(state, frame_idx=p["frame"], obj_id=OBJ_IDS[p["target"]],
                                      points=rel, labels=lab, clear_old_points=False)

    # 2) propagate forward from the first prompted frame, then backward
    start = min(p["frame"] for p in prompts)
    masks = {name: np.zeros((num_frames, H, W), bool) for name in OBJ_IDS}
    for reverse in (False, True):
        for t, obj_ids, _, video_res_masks, _ in tracker.propagate_in_video(
                state, start_frame_idx=start, max_frame_num_to_track=num_frames,
                reverse=reverse, propagate_preflight=not reverse):
            m = (video_res_masks > 0.0).squeeze(1).cpu().numpy()      # (num_objs, H, W)
            for i, oid in enumerate(obj_ids):
                name = next(k for k, v in OBJ_IDS.items() if v == oid)
                masks[name][t] = m[i]
    tracker.clear_all_points_in_video(state)
    return masks, (H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = common.load_config()
    common.seed_everything(cfg["seed"])
    all_prompts = common.load_prompts(cfg)
    tracker = build_tracker()

    for vid in common.list_videos(cfg, args.videos):
        prompts = all_prompts.get(vid, {}).get("sam3", [])
        targets = {p["target"] for p in prompts}
        if targets != set(OBJ_IDS):
            print(f"{vid}: skipped, prompts.json needs clicks for both 'hand' and 'object'")
            continue
        F = len(common.frame_paths(cfg, vid))
        masks, hw = segment_video(tracker, common.frames_dir(cfg, vid), prompts, F)
        out = os.path.join(common.work_dir(cfg, vid), "masks.npz")
        common.save_masks(out, masks, hw)
        empty = {k: int((~v.any(axis=(1, 2))).sum()) for k, v in masks.items()}
        print(f"{vid}: {F} frames -> {out}   frames with empty mask: {empty}")


if __name__ == "__main__":
    main()

"""Run SAM 3D twice on the anchor frame of one video and compare the two meshes.

    /root/miniforge3/envs/sam3d-objects/bin/python tools/check_sam3d_determinism.py --video easy_01

Run it twice (two separate processes) and compare the printed fingerprints too.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import s4a_object_mesh as s4a          # sets CUBLAS_WORKSPACE_CONFIG before torch
import numpy as np
import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="easy_01")
    args = ap.parse_args()
    cfg = common.load_config()
    ocfg = cfg["object"]
    s4a.make_deterministic()
    sdir = os.path.join(common.ROOT, ocfg["sam3d_dir"])
    sys.path.insert(0, os.path.join(sdir, "notebook")); sys.path.insert(0, sdir)
    from inference import Inference
    model = Inference(os.path.join(sdir, ocfg["sam3d_config"]), compile=False)

    wd = common.work_dir(cfg, args.video)
    K = np.array(json.load(open(os.path.join(wd, "intrinsics.json")))["K"])
    masks = common.load_masks(os.path.join(wd, "masks.npz"))
    t = int(common.load_prompts(cfg)[args.video]["sam3d_frame"])
    image = common.read_rgb(common.frame_paths(cfg, args.video)[t])
    depth = np.asarray(np.load(os.path.join(wd, "depth.npy"), mmap_mode="r")[t])
    runs = []
    for i in range(2):
        mesh, raw, axes, _, iou = s4a.reconstruct(model, image, masks["object"][t], depth, K, ocfg)
        V = np.asarray(raw.vertices)
        runs.append(V)
        print(f"run {i}: raw vertices {len(V)}, extents {np.round(mesh.extents * 100, 2)} cm, IoU {iou:.3f}, "
              f"axes '{axes}', fingerprint {V.sum():.6f}")
    same = runs[0].shape == runs[1].shape and np.allclose(runs[0], runs[1], atol=1e-6)
    print("IDENTICAL within this process" if same else "DIFFERENT within this process")


if __name__ == "__main__":
    main()
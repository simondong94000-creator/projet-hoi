"""Step 3 - MANO hand trajectory with HaPTIC (feed-forward, video).

    python main/s3_hand.py                 # every video that has step-1/2 outputs
    python main/s3_hand.py --videos easy_01

Runs in the HaPTIC environment (Python 3.10, torch 2.1, pytorch3d), created by main/setup_pod.sh;
HaPTIC model and MANO file: see main/README.md.

What it does, per video:
  1. hand box per frame from the SAM3 hand mask (instead of HaPTIC's detector + ViTPose);
  2. HaPTIC on clips of 8 frames, with OUR camera K from MoGe (not HaPTIC's default focal);
  3. conversion to the course convention (smplx MANO, use_pca=False, flat_hand_mean=True):
     axis-angle pose (F,48), ONE betas vector, transl (F,3) in the camera frame, meters;
  4. optional: move the hand along the camera rays so that it agrees with the MoGe depth
     (same metric frame as the object later on).

Output: work/<video_id>/hand.npz  with pose (F,48), betas (10,), transl (F,3), valid (F,)
"""
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import common
import mesh_utils
from mano_utils import load_mano, mano_forward, move_along_rays, wrist_at_origin
from track_filter import interp_nan, moving_average


# ---------------------------------------------------------------- hand boxes from masks
def boxes_from_mask(hand_masks, min_px, smooth):
    F = len(hand_masks)
    box = np.full((F, 4), np.nan)
    valid = np.zeros(F, bool)
    for t, m in enumerate(hand_masks):
        ys, xs = np.nonzero(m)
        if len(xs) >= min_px:
            box[t] = [xs.min(), ys.min(), xs.max(), ys.max()]
            valid[t] = True
    if not valid.any():
        raise RuntimeError("the hand mask is empty in every frame")
    box = interp_nan(box)                   # fill frames without a hand by interpolation
    if smooth > 1:                          # light temporal smoothing of the box
        box = moving_average(box, smooth)
    center = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    wh = np.stack([box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]], 1)
    return center, wh, valid


def make_seq(video_id, fdir, F, K, center, wh, box_scale, valid):
    """Sequence dict in the format of HaPTIC's nnutils/det_utils.parse_det_seq (right hand)."""
    return {
        "seq": f"{video_id}_right",
        "img_dir": fdir,
        "imgname": [f"{t:06d}.jpg" for t in range(F)],
        "focal": np.tile(K[None, None], [F, 1, 1, 1]),           # (F,1,3,3) our intrinsics
        "center": center.astype(np.float32),
        "scale": (wh / 100 * box_scale).astype(np.float32),
        "is_right": np.ones(F, int),
        "valid": valid.astype(int),
        "hand_pose": np.zeros((F, 45)),
        "hand_tsl": np.zeros((F, 3)),
        "cTw": np.tile(np.eye(4)[None], [F, 1, 1]),
    }


# ---------------------------------------------------------------- HaPTIC inference
def load_haptic(hcfg, device):
    """HaPTIC model; moves into HaPTIC's folder, which uses paths relative to itself."""
    hdir = os.path.join(common.ROOT, hcfg["haptic_dir"])
    sys.path.insert(0, hdir)
    os.chdir(hdir)
    from demo import load_haptic_model
    import haptic.models.haptic  # noqa: F401  (imported explicitly before loading the model)
    from omegaconf import OmegaConf
    ckpt = os.path.join(hdir, hcfg["haptic_ckpt"])
    mcfg = OmegaConf.load(ckpt.split("/checkpoints")[0] + "/config.yaml")
    for key in ("MODEL_PATH", "MEAN_PARAMS"):
        p = mcfg.MANO.get(key)
        if p and not os.path.exists(p):
            sys.exit(f"HaPTIC needs {os.path.join(hdir, p)} (see main/README.md)")
    return load_haptic_model(ckpt, device)


@torch.no_grad()
def run_haptic(model, seq, F, device):
    """Same steps as infer_seq() in HaPTIC's demo.py, collected per frame."""
    from haptic.datasets.seq2clip import split_to_list_dl, split2list_index
    from haptic.utils.renderer import cam_crop_to_full_w_depth
    from demo import get_depth_by_weak2full, integrate_depth

    T = model.cfg.MODEL.NUM_FRAMES
    overlap = 1 if T > 1 else 0
    dl = split_to_list_dl(model.cfg, seq, T, overlap, box_mode="box_size_same", rescale_factor=2)
    index_list = split2list_index(F, T, overlap, True)

    out = {"rot": np.zeros((F, 16, 3, 3)), "betas": np.zeros((F, 10)), "cam": np.zeros((F, 3)),
           "verts0": np.zeros((F, 778, 3))}
    depth0 = 0
    for b, bs in enumerate(dl):
        bs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bs.items()}
        pred = model(bs)
        if b == 0:
            depth0 = get_depth_by_weak2full(pred["pred_cam"][0:1], bs["intr"][0, 0:1],
                                            bs["img_size"][0, 0:1], bs["box_center"][0, 0:1],
                                            bs["box_size"][0, 0:1])
        depth0, pred["pred_depth"] = integrate_depth(depth0, pred)
        W, H = bs["img_size"][0].split([1, 1], -1)
        cam = cam_crop_to_full_w_depth(pred["pred_cam"], bs["intr"][0], H.squeeze(-1), W.squeeze(-1),
                                       bs["box_center"][0].clone(), bs["box_size"][0],
                                       pred["pred_depth"].squeeze(1))
        mp = pred["pred_mano_params"]
        rot = torch.cat([mp["global_orient"].reshape(-1, 1, 3, 3), mp["hand_pose"].reshape(-1, 15, 3, 3)], 1)
        for j, t in enumerate(index_list[b]):
            if b > 0 and j < overlap:
                continue                     # first frame of a clip = last frame of the previous one
            out["rot"][t] = rot[j].cpu().numpy()
            out["betas"][t] = mp["betas"][j].cpu().numpy()
            out["cam"][t] = cam[j].cpu().numpy()
            out["verts0"][t] = pred["pred_vertices"][j].cpu().numpy()
    return out


# ---------------------------------------------------------------- course MANO convention
def to_course_convention(raw, mano):
    F = len(raw["rot"])
    pose = Rotation.from_matrix(raw["rot"].reshape(-1, 3, 3)).as_rotvec().reshape(F, 48)

    # check: our MANO (flat_hand_mean=True) must give the same mesh as HaPTIC's own MANO layer
    v_ours, j_frame = mano_forward(mano, pose, raw["betas"], np.zeros((F, 3)))
    conv_err = np.abs(v_ours - raw["verts0"]).max()

    # HaPTIC places the zero-translation mesh with a pure translation -> that is smplx `transl`
    transl = raw["cam"].copy()

    # one hand shape for the video; keep the root joint (wrist) where it was
    betas = raw["betas"].mean(0)
    transl = transl + j_frame[:, 0] - wrist_at_origin(mano, pose, betas)
    return pose, betas, transl, conv_err


# ---------------------------------------------------------------- agreement with MoGe depth
def depth_ratio(verts, depth, hand_masks, K, valid):
    """Per frame: median of (MoGe depth / hand vertex depth) on vertices that land in the hand mask."""
    F, H, W = depth.shape
    ratios = np.full(F, np.nan)
    for t in np.nonzero(valid)[0]:
        X = verts[t]
        u, v = np.round(mesh_utils.project_points(X, K)).astype(int).T
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (X[:, 2] > 0)
        u, v, z = u[ok], v[ok], X[ok, 2]
        d = depth[t][v, u].astype(np.float32)
        keep = hand_masks[t][v, u] & (d > 0)
        if keep.sum() > 30:
            ratios[t] = np.median(d[keep] / z[keep])
    return ratios


def main():
    args, cfg = common.setup_step(__doc__)
    hcfg = cfg["hand"]
    device = torch.device("cuda")
    model = load_haptic(hcfg, device)
    mano = load_mano(device=device)

    needs = ["masks.npz", "intrinsics.json", "depth.npy"]
    for vid, wd in common.ready_videos(cfg, args.videos, needs, "run steps 1-2 first"):
        F = len(common.frame_paths(cfg, vid))
        K = common.load_intrinsics(wd)
        hand_masks = common.load_work_masks(wd)["hand"]

        center, wh, valid = boxes_from_mask(hand_masks, hcfg["min_mask_px"], hcfg["box_smooth"])
        seq = make_seq(vid, common.frames_dir(cfg, vid), F, K, center, wh, hcfg["box_scale"], valid)
        raw = run_haptic(model, seq, F, device)
        pose, betas, transl, conv_err = to_course_convention(raw, mano)

        verts, _ = mano_forward(mano, pose, betas, transl)
        ratios = depth_ratio(verts, common.load_depth(wd), hand_masks, K, valid)
        s = float(np.nanmedian(ratios)) if np.isfinite(ratios).any() else 1.0
        transl_raw = transl.copy()
        if hcfg["align_to_depth"]:
            transl = move_along_rays(transl, wrist_at_origin(mano, pose, betas), s)

        np.savez(os.path.join(wd, "hand.npz"), pose=pose, betas=betas, transl=transl,
                 transl_haptic=transl_raw, valid=valid, depth_ratio=ratios)
        print(f"{vid}: hand found in {valid.mean() * 100:.0f}% of frames | "
              f"convention check {conv_err * 1000:.2f} mm (must be ~0) | "
              f"MoGe/HaPTIC depth ratio {s:.3f} (frame spread {np.nanstd(ratios):.3f})"
              + (" -> hand moved onto MoGe depth" if hcfg["align_to_depth"] else ""))


if __name__ == "__main__":
    main()

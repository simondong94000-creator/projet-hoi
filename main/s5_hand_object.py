"""Step 5 - hand-object joint optimisation: make the hand and the object physically consistent.

    python main/s5_hand_object.py                 # every video with steps 3 and 4b done
    python main/s5_hand_object.py --videos easy_01

Runs in /root/venv_haptic (torch + smplx for MANO). Output work/<video_id>/hand_object.npz
(pose, betas, transl, R, T), which the export (step 6) uses instead of hand.npz + object_pose.npz.

Why (README §6.4-6.5): Interaction is graded between OUR hand and OUR object, without alignment,
while Hand and Object are each graded after removing ONE constant translation per video. Steps 3
and 4b estimate the hand depth and the object depth independently, so the hand floats next to the
object or sinks into it. Here we move them, with as little effect as possible on the other scores:
  * c   : one constant 3D offset of the whole hand trajectory  -> free for the Hand score
  * a_t : per frame, the object slides along its camera ray     -> its 2D position is kept
Energy (same recipe as SMPLify-X, lecture 11: data/physics terms + priors):
  E = w_pen * penetration + w_contact * contact + w_lat * |c_xy|^2 + w_along * a_t^2 + w_smooth * accel^2
  * penetration: hand vertices inside the object, from a signed distance field (SDF) of the mesh
  * contact: in frames where the hand and object masks touch in 2D, the closest hand vertices
    must lie on the object surface (robust Geman-McClure, a wrong contact frame cannot pull far)
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import trimesh
from scipy.ndimage import distance_transform_edt

import common
from track_filter import clean_object_track, interp_nan

DEFAULTS = {
    "sdf_cells": 64,          # voxels along the longest side of the object
    "sdf_pad": 12,            # empty voxels around the object
    "contact_dilate_px": 7,   # 2D contact: dilated hand mask meets the object mask ...
    "contact_min_px": 40,     # ... on at least this many pixels
    "contact_k": 20,          # closest hand vertices that must touch
    "contact_sigma_cm": 3.0,  # Geman-McClure scale of the contact term
    "pen_margin_cm": 0.2,     # tolerated penetration
    "w_pen": 10.0, "w_contact": 1.0, "w_lat": 0.3, "w_depth": 0.005, "w_along": 0.05, "w_smooth": 5.0,
    "iters": 400, "lr": 0.005,
    "move_object": False,     # True: the object also slides along its ray per frame (costs Object score)
    "hand_depth": "constant", # "per_frame": hand depth follows MoGe in every frame (smoothed)
    "hand_depth_window": 15,  # frames of the running median + mean on the per-frame depth ratio
    "move_hand": False,       # True: the hand also slides along its ray per frame (a few mm-cm)
    "w_hand_along": 0.5, "w_hand_smooth": 5.0,
}


# ---------------------------------------------------------------- object signed distance field
class ObjectSDF:
    """Signed distance (m) to a closed mesh, < 0 inside, sampled on a voxel grid in the mesh frame.
    Outside the grid: distance to the grid box + border value, so the gradient never vanishes."""

    def __init__(self, mesh, cells, pad, device):
        pitch = float(mesh.extents.max()) / cells
        vox = mesh.voxelized(pitch).fill()
        occ = np.pad(vox.matrix, pad)
        outside = distance_transform_edt(~occ)
        inside = distance_transform_edt(occ)
        sdf = np.where(occ, -(inside - 0.5), outside - 0.5) * pitch
        origin = vox.transform[:3, 3] - pad * pitch            # centre of voxel (0, 0, 0)
        self.n = torch.tensor(occ.shape, dtype=torch.float32, device=device)
        self.vol = torch.tensor(sdf.transpose(2, 1, 0)[None, None], dtype=torch.float32, device=device)
        self.lo = torch.tensor(origin, dtype=torch.float32, device=device)
        self.hi = self.lo + (self.n - 1) * pitch
        self.pitch = pitch

    def __call__(self, p):                                      # p: (..., 3) in the mesh frame
        q = torch.minimum(torch.maximum(p, self.lo), self.hi)
        g = (q - self.lo) / (self.hi - self.lo) * 2 - 1         # (x, y, z) in [-1, 1]
        s = torch.nn.functional.grid_sample(self.vol, g.reshape(1, -1, 1, 1, 3), align_corners=True)
        return s.reshape(p.shape[:-1]) + torch.linalg.norm(p - q, dim=-1)


# ---------------------------------------------------------------- inputs
def per_frame_hand_transl(h, pose, mano_dir, window):
    """Hand depth from MoGe in every frame instead of one constant ratio for the video.

    hand.npz keeps HaPTIC's own translation and, per frame, the ratio MoGe depth / HaPTIC depth
    on the hand pixels. The ratio is smoothed in time (running median, then running mean), and the
    wrist is moved along its camera ray by it: the 2D position of the hand does not change."""
    from track_filter import running_nanmedian
    r = np.asarray(h["depth_ratio"], dtype=np.float64)
    if not np.isfinite(r).any():
        return np.asarray(h["transl"], dtype=np.float64)
    r = running_nanmedian(r, window)
    idx = np.arange(len(r)); ok = np.isfinite(r)
    r = np.interp(idx, idx[ok], r[ok])
    k = np.ones(window) / window
    r = np.convolve(np.pad(r, window // 2, mode="edge"), k, mode="valid")[:len(r)]
    t_raw = interp_nan(h["transl_haptic"])
    j0 = mano_vertices(pose, h["betas"], np.zeros_like(t_raw), mano_dir, joints=True)[:, 0]
    return r[:, None] * (j0 + t_raw) - j0


def mano_vertices(pose, betas, transl, mano_dir, joints=False):
    import smplx
    mano = smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True)
    pose = torch.as_tensor(pose, dtype=torch.float32)
    with torch.no_grad():
        out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:],
                   betas=torch.as_tensor(betas, dtype=torch.float32)[None].expand(len(pose), -1),
                   transl=torch.as_tensor(transl, dtype=torch.float32))
    return out.joints.numpy() if joints else out.vertices.numpy()


def contact_frames(hand_masks, obj_masks, dilate_px, min_px):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    c = np.zeros(len(hand_masks), bool)
    for t in range(len(hand_masks)):
        if hand_masks[t].any() and obj_masks[t].any():
            near = cv2.dilate(hand_masks[t].astype(np.uint8), kernel) > 0
            c[t] = (near & obj_masks[t]).sum() >= min_px
    return c


def gm(x, s):
    return x ** 2 / (x ** 2 + s ** 2)


# ---------------------------------------------------------------- optimisation
def interaction_stats(sdf, Vh, R, T, contact, k):
    """Per frame: deepest penetration and distance of the closest hand vertex (cm)."""
    with torch.no_grad():
        p = torch.einsum("fji,fvj->fvi", R, Vh - T[:, None])    # R^T (v - T): mesh frame
        s = sdf(p) * 100
        pen = (-s).clamp(min=0).amax(1)
        closest = s.topk(k, dim=1, largest=False).values.mean(1)
    c = torch.as_tensor(contact, device=s.device)
    touch = (closest.abs() < 1.0) & (pen < 0.5)
    return {"contact frames": int(c.sum()),
            "touching (<1 cm, no sinking)": f"{(touch & c).sum().item()}/{int(c.sum())}",
            "max penetration cm": round(pen.max().item(), 2),
            "frames sinking >0.5 cm": int((pen > 0.5).sum())}


def optimise(sdf, Vh, R, T, contact, p, device):
    """Returns the hand displacement per frame (F, 3) and the object translation (F, 3)."""
    F = len(T)
    c = torch.zeros(3, device=device, requires_grad=True)       # hand offset (m), whole video
    a = torch.zeros(F, device=device, requires_grad=bool(p["move_object"]))   # object slide (m)
    b = torch.zeros(F, device=device, requires_grad=bool(p["move_hand"]))     # hand slide (m)
    ray = T / torch.linalg.norm(T, dim=1, keepdim=True)
    hc = Vh.mean(1)
    hray = hc / torch.linalg.norm(hc, dim=1, keepdim=True)     # ray through the hand centre
    cmask = torch.as_tensor(contact, device=device)
    params = [c] + ([a] if p["move_object"] else []) + ([b] if p["move_hand"] else [])
    opt = torch.optim.Adam(params, lr=p["lr"])
    for _ in range(p["iters"]):
        opt.zero_grad()
        T2 = T + a[:, None] * ray
        dh = c + b[:, None] * hray                              # (F, 3)
        p_obj = torch.einsum("fji,fvj->fvi", R, Vh + dh[:, None] - T2[:, None])
        s = sdf(p_obj) * 100                                    # cm, < 0 inside
        closest = s.topk(p["contact_k"], dim=1, largest=False).values   # deepest / closest vertices
        e_pen = (-closest - p["pen_margin_cm"]).clamp(min=0).pow(2).mean(1).mean()
        e_con = gm(closest, p["contact_sigma_cm"]).mean(1)
        e_con = (e_con * cmask).sum() / cmask.sum().clamp(min=1)
        acc = (T2[2:] - 2 * T2[1:-1] + T2[:-2]) * 100
        acc_h = (b[2:] - 2 * b[1:-1] + b[:-2]) * 100
        loss = (p["w_pen"] * e_pen + p["w_contact"] * e_con
                + p["w_lat"] * (c[:2] * 100).pow(2).sum() + p["w_depth"] * (c[2] * 100).pow(2)
                + p["w_along"] * (a * 100).pow(2).mean()
                + p["w_smooth"] * acc.pow(2).sum(1).mean()
                + p["w_hand_along"] * (b * 100).pow(2).mean()
                + p["w_hand_smooth"] * acc_h.pow(2).mean())
        loss.backward()
        opt.step()
    with torch.no_grad():
        return c + b[:, None] * hray, T + a[:, None] * ray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = common.load_config()
    p = dict(DEFAULTS, **(cfg.get("hoi") or {}))
    common.seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mano_dir = os.path.join(common.ROOT, "mano_models")

    for vid in common.list_videos(cfg, args.videos):
        wd = common.work_dir(cfg, vid)
        need = ["hand.npz", "object_pose.npz", "object_mesh.ply", "masks.npz"]
        if not all(os.path.exists(os.path.join(wd, n)) for n in need):
            print(f"{vid}: skipped, run steps 1-5 first")
            continue
        h = np.load(os.path.join(wd, "hand.npz"))
        o = np.load(os.path.join(wd, "object_pose.npz"))
        masks = common.load_masks(os.path.join(wd, "masks.npz"))

        pose, h_transl = interp_nan(h["pose"]), interp_nan(h["transl"])
        if p["hand_depth"] == "per_frame" and "transl_haptic" in h.files:
            h_transl = per_frame_hand_transl(h, pose, mano_dir, int(p["hand_depth_window"]))
        R, T, st = clean_object_track(o["R"], o["T"], o["iou"], cfg.get("filter"))
        U, _, Vt = np.linalg.svd(R)                              # back onto SO(3) after interpolation
        D = np.ones((len(R), 3)); D[:, 2] = np.sign(np.linalg.det(U @ Vt))
        R = np.einsum("fij,fj,fjk->fik", U, D, Vt)

        mesh = trimesh.load(os.path.join(wd, "object_mesh.ply"), force="mesh")
        sdf = ObjectSDF(mesh, p["sdf_cells"], p["sdf_pad"], device)
        contact = contact_frames(masks["hand"], masks["object"], p["contact_dilate_px"], p["contact_min_px"])
        if "valid" in h.files:
            contact &= h["valid"].astype(bool)

        Vh = torch.tensor(mano_vertices(pose, h["betas"], h_transl, mano_dir), device=device)
        Rt = torch.tensor(R, dtype=torch.float32, device=device)
        Tt = torch.tensor(T, dtype=torch.float32, device=device)

        before = interaction_stats(sdf, Vh, Rt, Tt, contact, p["contact_k"])
        dh, T2 = optimise(sdf, Vh, Rt, Tt, contact, p, device)
        after = interaction_stats(sdf, Vh + dh[:, None], Rt, T2, contact, p["contact_k"])

        dh_np, T2_np = dh.cpu().numpy().astype(np.float64), T2.cpu().numpy().astype(np.float64)
        np.savez(os.path.join(wd, "hand_object.npz"), pose=pose, betas=h["betas"],
                 transl=h_transl + dh_np, R=R, T=T2_np)
        slide = np.linalg.norm(T2_np - T, axis=1) * 100
        hmove = np.linalg.norm(dh_np - np.median(dh_np, axis=0), axis=1) * 100
        print(f"{vid}: hand offset {np.round(np.median(dh_np, axis=0) * 100, 1)} cm "
              f"(per-frame change median {np.median(hmove):.1f}, max {hmove.max():.1f} cm) | "
              f"object slide median {np.median(slide):.1f} cm, max {slide.max():.1f} cm\n"
              f"   before: {before}\n   after:  {after}")


if __name__ == "__main__":
    main()
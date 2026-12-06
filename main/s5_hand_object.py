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
import os

import numpy as np
import torch
import trimesh
from scipy.ndimage import distance_transform_edt

import common
from mano_utils import load_mano, mano_forward, move_along_rays, wrist_at_origin
from track_filter import (clean_object_track, interp_nan, moving_average, project_to_rotation,
                          running_nanmedian)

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


def to_mesh_frame(R, X, T):
    """(F,V,3) camera-frame points -> mesh frame: R^T (X - T), frame by frame."""
    return torch.einsum("fji,fvj->fvi", R, X - T[:, None])


def closest(s, k):
    """The k smallest signed distances per frame (deepest / closest vertices)."""
    return s.topk(k, dim=1, largest=False).values


def geman_mcclure(x, s):
    """Geman-McClure robust loss (lecture 11). Deliberately not shared with step 4b: writing x ** 2
    (not x * x) fixes the rounding of the gradients, hence the result of the optimisation."""
    return x ** 2 / (x ** 2 + s ** 2)


# ---------------------------------------------------------------- inputs
def per_frame_hand_transl(h, pose, mano, window):
    """Hand depth from MoGe in every frame instead of one constant ratio for the video.

    hand.npz keeps HaPTIC's own translation and, per frame, the ratio MoGe depth / HaPTIC depth
    on the hand pixels. The ratio is smoothed in time (running median, then running mean), and the
    wrist is moved along its camera ray by it: the 2D position of the hand does not change."""
    r = np.asarray(h["depth_ratio"], dtype=np.float64)
    if not np.isfinite(r).any():
        return np.asarray(h["transl"], dtype=np.float64)
    r = moving_average(interp_nan(running_nanmedian(r, window)), window)
    t_raw = interp_nan(h["transl_haptic"])
    return move_along_rays(t_raw, wrist_at_origin(mano, pose, h["betas"]), r)


def contact_frames(hand_masks, obj_masks, dilate_px, min_px):
    c = np.zeros(len(hand_masks), bool)
    for t in range(len(hand_masks)):
        if hand_masks[t].any() and obj_masks[t].any():
            near = common.dilate(hand_masks[t], dilate_px, ellipse=True)
            c[t] = (near & obj_masks[t]).sum() >= min_px
    return c


# ---------------------------------------------------------------- optimisation
def interaction_stats(sdf, Vh, R, T, contact, k):
    """Per frame: deepest penetration and distance of the closest hand vertex (cm)."""
    with torch.no_grad():
        s = sdf(to_mesh_frame(R, Vh, T)) * 100
        pen = (-s).clamp(min=0).amax(1)
        near = closest(s, k).mean(1)
    c = torch.as_tensor(contact, device=s.device)
    touch = (near.abs() < 1.0) & (pen < 0.5)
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
        s = sdf(to_mesh_frame(R, Vh + dh[:, None], T2)) * 100   # cm, < 0 inside
        near = closest(s, p["contact_k"])                       # deepest / closest vertices
        e_pen = (-near - p["pen_margin_cm"]).clamp(min=0).pow(2).mean(1).mean()
        e_con = geman_mcclure(near, p["contact_sigma_cm"]).mean(1)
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
    args, cfg = common.setup_step(__doc__)
    p = dict(DEFAULTS, **(cfg.get("hoi") or {}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mano = load_mano()

    needs = ["hand.npz", "object_pose.npz", "object_mesh.ply", "masks.npz"]
    for vid, wd in common.ready_videos(cfg, args.videos, needs, "run steps 1-5 first"):
        h = np.load(os.path.join(wd, "hand.npz"))
        o = np.load(os.path.join(wd, "object_pose.npz"))
        masks = common.load_work_masks(wd)

        pose, h_transl = interp_nan(h["pose"]), interp_nan(h["transl"])
        if p["hand_depth"] == "per_frame" and "transl_haptic" in h.files:
            h_transl = per_frame_hand_transl(h, pose, mano, int(p["hand_depth_window"]))
        R, T, _ = clean_object_track(o["R"], o["T"], o["iou"], cfg.get("filter"))
        R = project_to_rotation(R)                               # back onto SO(3) after interpolation

        mesh = trimesh.load(os.path.join(wd, "object_mesh.ply"), force="mesh")
        sdf = ObjectSDF(mesh, p["sdf_cells"], p["sdf_pad"], device)
        contact = contact_frames(masks["hand"], masks["object"], p["contact_dilate_px"], p["contact_min_px"])
        if "valid" in h.files:
            contact &= h["valid"].astype(bool)

        Vh = torch.tensor(mano_forward(mano, pose, h["betas"], h_transl)[0], device=device)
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

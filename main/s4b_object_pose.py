"""Step 4b - 6D pose of the object in every frame, by render-and-compare optimisation.

    python main/s4b_object_pose.py                 # every video with step 4a done
    python main/s4b_object_pose.py --videos easy_01

Runs in /root/venv (torch, opencv, trimesh). No extra model: the object mesh from step 4a is
fitted to the observations of steps 1-2, frame after frame (lecture 13, "render and compare",
and the SMPLify recipe of lecture 11: data terms + prior, minimised by gradient descent).

Pose of frame t: X_cam = R_t X_obj + T_t (object frame from step 4a, R = I at the anchor frame).
Tracking starts at the anchor frame (pose known) and goes forward, then backward; each frame
starts from its neighbour's pose. Unknowns per frame: a rotation update w (axis-angle, 3 numbers,
Rodrigues formula) and the translation T.

Energy (surface points P of the mesh, projected with K):
  E_out    points must land inside the object mask OR the hand mask (the hand may hide the
           object, so those pixels are allowed): distance-transform of the forbidden area
  E_cover  every visible object pixel must have a projected point close to it (2D chamfer)
  E_depth  points facing the camera that land on visible object pixels must have the MoGe
           depth there (Geman-McClure robust loss, lecture 11)
  E_smooth small change w.r.t. the previous frame (temporal prior; it also decides the pose
           when the image cannot, e.g. symmetric objects or heavy occlusion)
If the object is (almost) not visible, the previous pose is kept.

Output: work/<video_id>/object_pose.npz  R (F,3,3), T (F,3), iou (F,), visible (F,)
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import trimesh

import common
import mesh_utils


# ---------------------------------------------------------------- geometry helpers
def rodrigues(w):
    """Axis-angle (3,) -> rotation matrix, differentiable (lecture 11)."""
    theta = torch.sqrt((w * w).sum() + 1e-12)
    n = w / theta
    zero = torch.zeros((), dtype=w.dtype, device=w.device)
    A = torch.stack([torch.stack([zero, -n[2], n[1]]),
                     torch.stack([n[2], zero, -n[0]]),
                     torch.stack([-n[1], n[0], zero])])
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + torch.sin(theta) * A + (1 - torch.cos(theta)) * (A @ A)


def project(X, K):
    z = X[:, 2].clamp(min=1e-4)
    return torch.stack([K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], 1)


def sample_image(img, uv, H, W):
    """Bilinear lookup of a (H,W) tensor at pixel coordinates uv (N,2), differentiable in uv."""
    g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], 1)
    out = torch.nn.functional.grid_sample(img[None, None], g[None, None], mode="bilinear",
                                          padding_mode="border", align_corners=True)
    return out[0, 0, 0]


def geman_mcclure(r, sigma):
    return r * r / (r * r + sigma * sigma)


# ---------------------------------------------------------------- one frame
class FrameData:
    def __init__(self, obj_mask, hand_mask, depth, tcfg, device, rng):
        H, W = obj_mask.shape
        self.H, self.W = H, W
        self.visible_px = int(obj_mask.sum())
        k = 2 * tcfg["allowed_dilate_px"] + 1
        allowed = cv2.dilate((obj_mask | hand_mask).astype(np.uint8), np.ones((k, k), np.uint8))
        dt_out = cv2.distanceTransform((1 - allowed).astype(np.uint8), cv2.DIST_L2, 3)
        self.dt_out = torch.tensor(dt_out, dtype=torch.float32, device=device)
        self.obj = torch.tensor(obj_mask, dtype=torch.float32, device=device)
        self.depth = torch.tensor(np.asarray(depth, np.float32), device=device)
        ys, xs = np.nonzero(obj_mask)
        if len(xs) > 400:
            idx = rng.choice(len(xs), 400, replace=False)
            xs, ys = xs[idx], ys[idx]
        self.obj_px = torch.tensor(np.stack([xs, ys], 1), dtype=torch.float32, device=device)


def energy(R, T, P, N, K, fd, tcfg):
    X = P @ R.T + T                                   # points in the camera frame
    uv = project(X, K)
    e_out = sample_image(fd.dt_out, uv, fd.H, fd.W).mean()

    e_cover = torch.cdist(fd.obj_px, uv).min(1).values.clamp(max=50).mean() if len(fd.obj_px) else 0.0

    facing = ((N @ R.T) * X).sum(1) < 0               # normal pointing to the camera
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= fd.W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= fd.H - 1)
    uv_i = uv.detach().round().long()
    uv_i[:, 0].clamp_(0, fd.W - 1)
    uv_i[:, 1].clamp_(0, fd.H - 1)
    on_obj = fd.obj[uv_i[:, 1], uv_i[:, 0]] > 0.5
    d = sample_image(fd.depth, uv, fd.H, fd.W)
    keep = facing & inside & on_obj & (d > 0)
    e_depth = geman_mcclure(X[keep, 2] - d[keep], tcfg["depth_sigma"]).mean() if keep.sum() > 10 else 0.0
    return e_out, e_cover, e_depth


def data_energy(R, T, P, N, K, fd, tcfg):
    with torch.no_grad():
        e_out, e_cover, e_depth = energy(R, T, P, N, K, fd, tcfg)
        return float(tcfg["w_out"] * e_out / 10 + tcfg["w_cover"] * e_cover / 10
                     + tcfg["w_depth"] * torch.as_tensor(e_depth))


def frame_iou(R, T, mesh, K, obj_mask, hand_mask):
    V = mesh.vertices @ R.cpu().numpy().T + T.cpu().numpy()
    sil = mesh_utils.silhouette(V, mesh.faces, K, obj_mask.shape)
    return mesh_utils.iou(sil & ~hand_mask, obj_mask)


def hypotheses(R, n_random, rng):
    """Rotations to restart from when tracking is lost: 180 deg flips about the object axes
    (flat or symmetric objects often flip) and random 45 deg perturbations."""
    out = []
    for ax in np.eye(3):
        out.append(rodrigues(torch.tensor(ax * np.pi, dtype=R.dtype, device=R.device)) @ R)
    for _ in range(n_random):
        a = rng.normal(size=3)
        a = a / np.linalg.norm(a) * np.radians(45)
        out.append(rodrigues(torch.tensor(a, dtype=R.dtype, device=R.device)) @ R)
    return out


def fit_frame(R_init, T_init, P, N, K, fd, tcfg):
    w = torch.zeros(3, device=P.device, requires_grad=True)
    T = T_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [w], "lr": tcfg["lr_rot"]},
                            {"params": [T], "lr": tcfg["lr_trans"]}])
    for _ in range(tcfg["iters"]):
        opt.zero_grad()
        R = rodrigues(w) @ R_init
        e_out, e_cover, e_depth = energy(R, T, P, N, K, fd, tcfg)
        loss = (tcfg["w_out"] * e_out / 10 + tcfg["w_cover"] * e_cover / 10
                + tcfg["w_depth"] * e_depth
                + tcfg["w_smooth_rot"] * (w * w).sum()
                + tcfg["w_smooth_trans"] * ((T - T_init) ** 2).sum())
        loss.backward()
        opt.step()
    with torch.no_grad():
        return rodrigues(w) @ R_init, T.detach()


# ---------------------------------------------------------------- one video
def track_video(mesh, anchor, K, masks, depth, tcfg, device, seed):
    F = len(masks["object"])
    rng = np.random.default_rng(seed)
    pts, fid = trimesh.sample.sample_surface(mesh, tcfg["num_points"], seed=seed)
    P = torch.tensor(pts, dtype=torch.float32, device=device)
    N = torch.tensor(mesh.face_normals[fid], dtype=torch.float32, device=device)
    Kt = torch.tensor(K, dtype=torch.float32, device=device)

    Rs = np.zeros((F, 3, 3), np.float32)
    Ts = np.zeros((F, 3), np.float32)
    visible = np.zeros(F, bool)
    relocalized = np.zeros(F, bool)
    a = anchor["frame"]
    R0 = torch.tensor(anchor["R"], dtype=torch.float32, device=device)
    T0 = torch.tensor(anchor["t"], dtype=torch.float32, device=device)
    # SAM 3D's pose at the anchor frame can be wrong by an in-plane turn or a flip (seen on the
    # paddle of easy_02: handle pointing the wrong way). Refine it first, from 24 starting
    # rotations (12 turns about the viewing axis x {as is, flipped}), keeping the best fit.
    fd = FrameData(masks["object"][a], masks["hand"][a], depth[a], tcfg, device, rng)
    view = (T0 / T0.norm()).cpu().numpy()
    best = None
    for k in range(12):
        Rz = rodrigues(torch.tensor(view * k * np.pi / 6, dtype=torch.float32, device=device))
        for flip in (None, 0, 1):
            Rh = Rz @ R0 if flip is None else Rz @ rodrigues(
                torch.tensor(np.eye(3)[flip] * np.pi, dtype=torch.float32, device=device)) @ R0
            Rc, Tc = fit_frame(Rh, T0, P, N, Kt, fd, tcfg)
            e = data_energy(Rc, Tc, P, N, Kt, fd, tcfg)
            if best is None or e < best[0]:
                best = (e, Rc, Tc)
    _, R0, T0 = best
    Rs[a], Ts[a] = R0.cpu().numpy(), T0.cpu().numpy()

    for order in (range(a, F), range(a, -1, -1)):         # forward, then backward
        R, T = R0, T0
        for t in order:
            fd = FrameData(masks["object"][t], masks["hand"][t], depth[t], tcfg, device, rng)
            visible[t] = fd.visible_px >= tcfg["min_visible_px"]
            if visible[t]:
                R_prev, T_prev = R, T
                R, T = fit_frame(R_prev, T_prev, P, N, Kt, fd, tcfg)
                # lost? (fast motion, flip): restart from several rotations, keep the best fit
                if frame_iou(R, T, mesh, K, masks["object"][t], masks["hand"][t]) < tcfg["relocalize_iou"]:
                    best = (data_energy(R, T, P, N, Kt, fd, tcfg), R, T)
                    for Rh in hypotheses(R_prev, tcfg["relocalize_random"], rng):
                        Rc, Tc = fit_frame(Rh, T_prev, P, N, Kt, fd, tcfg)
                        e = data_energy(Rc, Tc, P, N, Kt, fd, tcfg)
                        # clearly better only: for a symmetric object a flipped pose fits just as
                        # well, and switching to it would make the rotation jump for nothing
                        if e < 0.8 * best[0]:
                            best = (e, Rc, Tc)
                    _, R, T = best
                    relocalized[t] = True
            Rs[t], Ts[t] = R.cpu().numpy(), T.cpu().numpy()

    iou = np.zeros(F, np.float32)
    for t in range(F):
        V = mesh.vertices @ Rs[t].T + Ts[t]
        sil = mesh_utils.silhouette(V, mesh.faces, K, masks["object"][t].shape)
        # pixels hidden by the hand are not counted against the mesh
        iou[t] = mesh_utils.iou(sil & ~masks["hand"][t], masks["object"][t])
    return Rs, Ts, iou, visible, relocalized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = common.load_config()
    tcfg = cfg["track"]
    common.seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for vid in common.list_videos(cfg, args.videos):
        wd = common.work_dir(cfg, vid)
        if not os.path.exists(os.path.join(wd, "object_mesh.ply")):
            print(f"{vid}: skipped, run step 4a first")
            continue
        mesh = trimesh.load(os.path.join(wd, "object_mesh.ply"), force="mesh")
        anchor = json.load(open(os.path.join(wd, "object_anchor.json")))
        K = np.array(json.load(open(os.path.join(wd, "intrinsics.json")))["K"])
        masks = common.load_masks(os.path.join(wd, "masks.npz"))
        depth = np.load(os.path.join(wd, "depth.npy"), mmap_mode="r")

        Rs, Ts, iou, visible, reloc = track_video(mesh, anchor, K, masks, depth, tcfg, device, cfg["seed"])
        np.savez(os.path.join(wd, "object_pose.npz"), R=Rs, T=Ts, iou=iou, visible=visible, relocalized=reloc)
        steps = np.linalg.norm(np.diff(Ts, axis=0), axis=1) * 100
        print(f"{vid}: {len(Rs)} frames | object visible in {visible.mean() * 100:.0f}% | "
              f"IoU median {np.median(iou[visible]):.2f}, min {iou[visible].min():.2f} | "
              f"largest jump between frames {steps.max():.1f} cm | re-localised {int(reloc.sum())} frames")


if __name__ == "__main__":
    main()

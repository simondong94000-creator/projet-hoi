"""Step 6 - write the files to submit: results/<video_id>.json and results/<video_id>.glb (README §5),
check them like the grader does, and pack results/results.zip (README §6.2).
 
    python main/s6_export.py                 # every video with steps 3 and 4b done
    python main/s6_export.py --videos easy_01
 
Runs in /root/venv_haptic (it has smplx + chumpy for MANO_RIGHT.pkl).
 
Inputs from work/<video_id>/: intrinsics.json, hand.npz (step 3), object_mesh.ply (step 4a),
object_pose.npz (step 4b), and hand_object.npz (step 5) when it exists, which then replaces the
hand and object poses.
"""
import argparse
import json
import os
import zipfile
 
import numpy as np
import torch
import trimesh
 
import common
from track_filter import clean_object_track
 
VIDEOS = ["easy_01", "easy_02", "normal_01", "normal_02", "hard_01", "hard_02"]
 
 
# ---------------------------------------------------------------- helpers
def fill_missing(a):
    """Replace non-finite rows of a (F, ...) array by linear interpolation over time (README §5)."""
    a = np.array(a, dtype=np.float64)
    F = len(a)
    flat = a.reshape(F, -1)
    ok = np.isfinite(flat).all(1)
    if ok.all():
        return a
    if not ok.any():
        raise ValueError("no finite value at all")
    idx = np.arange(F)
    for k in range(flat.shape[1]):
        flat[:, k] = np.interp(idx, idx[ok], flat[ok, k])
    return flat.reshape(a.shape)
 
 
def project_to_rotation(R):
    """Nearest proper rotation matrix (SVD), to remove numerical drift."""
    U, _, Vt = np.linalg.svd(R)
    D = np.ones((len(R), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    return np.einsum("fij,fj,fjk->fik", U, D, Vt)
 
 
def rot6d_rows(R):
    return R[:, :2, :].reshape(len(R), 6)                      # README §5.1.2: first two ROWS
 
 
def decode_rot6d(rot6d):
    """Exactly the grader's decoding (README §5.1.2)."""
    a1, a2 = rot6d[:, :3], rot6d[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)
 
 
def mano_forward(pose, betas, transl, mano_dir):
    import smplx
    mano = smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True)
    pose = torch.as_tensor(pose, dtype=torch.float32)
    betas = torch.as_tensor(betas, dtype=torch.float32)
    transl = torch.as_tensor(transl, dtype=torch.float32)
    with torch.no_grad():
        out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:],
                   betas=betas[None].expand(len(pose), -1), transl=transl)
    return out.vertices.numpy(), out.joints.numpy()
 
 
# ---------------------------------------------------------------- one video
def export_video(vid, cfg, mano_dir):
    wd = common.work_dir(cfg, vid)
    F = len(common.frame_paths(cfg, vid))
    K = np.array(json.load(open(os.path.join(wd, "intrinsics.json")))["K"], dtype=np.float64)
 
    # hand and object poses: step 5 output if present, else steps 3 and 4b
    joint = os.path.join(wd, "hand_object.npz")
    if os.path.exists(joint):
        d = np.load(joint)
        pose, betas, h_transl, R, t = d["pose"], d["betas"], d["transl"], d["R"], d["T"]
        source = "step 5 (hand-object optimisation)"
    else:
        h = np.load(os.path.join(wd, "hand.npz"))
        o = np.load(os.path.join(wd, "object_pose.npz"))
        pose, betas, h_transl, R, t = h["pose"], h["betas"], h["transl"], o["R"], o["T"]
        R, t, st = clean_object_track(R, t, o["iou"], cfg.get("filter"))
        source = (f"steps 3 + 4b (filter: {st['lost']} lost frames interpolated, "
                  f"{st['depth_spikes']} depth spikes fixed, max jump {st['max_jump_cm']:.1f} cm)")
    assert len(pose) == F and len(R) == F, f"{vid}: {len(pose)} hand / {len(R)} object poses for {F} frames"
 
    pose, h_transl, t = fill_missing(pose), fill_missing(h_transl), fill_missing(t)
    R = project_to_rotation(fill_missing(R))
    betas = np.asarray(betas, dtype=np.float64).reshape(10)
 
    # object mesh: one closed surface, centroid at the origin, poses updated (README §5.2.1)
    mesh = trimesh.load(os.path.join(wd, "object_mesh.ply"), force="mesh")
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    c = mesh.centroid.copy()
    mesh.vertices -= c
    t = t + np.einsum("fij,j->fi", R, c)
 
    os.makedirs(cfg["results_dir"], exist_ok=True)
    glb_path = os.path.join(cfg["results_dir"], f"{vid}.glb")
    mesh.export(glb_path)
 
    vertices, joints = mano_forward(pose, betas, h_transl, mano_dir)
 
    r = lambda a: np.round(np.asarray(a, dtype=np.float64), 5).tolist()
    sub = {
        "format_version": "1.0", "video_id": vid, "num_frames": F,
        "intrinsics": r(K),
        "mano": {"pose": r(pose), "transl": r(h_transl), "betas": r(betas),
                 "vertices": r(vertices), "joints": r(joints)},
        "object": {"mesh": f"{vid}.glb", "rot6d": r(rot6d_rows(R)), "transl": r(t)},
    }
    json_path = os.path.join(cfg["results_dir"], f"{vid}.json")
    with open(json_path, "w") as f:
        json.dump(sub, f, separators=(",", ":"), allow_nan=False)
    return source
 
 
# ---------------------------------------------------------------- grader-like checks
def check_video(vid, cfg, mano_dir):
    """Re-read the saved files and apply the checks of README §5 and §6.3. Returns a list of problems."""
    errs = []
    jp = os.path.join(cfg["results_dir"], f"{vid}.json")
    gp = os.path.join(cfg["results_dir"], f"{vid}.glb")
    d = json.load(open(jp))
    F = len(common.frame_paths(cfg, vid))
    m, o = d["mano"], d["object"]
    shapes = {"intrinsics": (np.array(d["intrinsics"]).shape, (3, 3)),
              "mano.pose": (np.array(m["pose"]).shape, (F, 48)),
              "mano.transl": (np.array(m["transl"]).shape, (F, 3)),
              "mano.betas": (np.array(m["betas"]).shape, (10,)),
              "mano.vertices": (np.array(m["vertices"]).shape, (F, 778, 3)),
              "mano.joints": (np.array(m["joints"]).shape, (F, 16, 3)),
              "object.rot6d": (np.array(o["rot6d"]).shape, (F, 6)),
              "object.transl": (np.array(o["transl"]).shape, (F, 3))}
    for k, (got, want) in shapes.items():
        if got != want:
            errs.append(f"{k} has shape {got}, expected {want}")
    if d["num_frames"] != F or o["mesh"] != f"{vid}.glb":
        errs.append("num_frames or object.mesh field is wrong")
    if errs:
        return errs
 
    V, _ = mano_forward(np.array(m["pose"]), np.array(m["betas"]), np.array(m["transl"]), mano_dir)
    gap = np.abs(V - np.array(m["vertices"])).max()
    if gap > 1e-4:
        errs.append(f"MANO vertices do not match the parameters (max gap {gap:.2e} m)")
 
    mesh = trimesh.load(gp, force="mesh")
    if np.abs(mesh.centroid).max() >= 1e-3:
        errs.append(f"mesh not centered: centroid {mesh.centroid}")
    if len(mesh.faces) > 10000 or len(mesh.vertices) > 30000:
        errs.append(f"mesh too big: {len(mesh.faces)} faces, {len(mesh.vertices)} vertices")
    diag = float(np.linalg.norm(mesh.extents))
    if not 0.01 <= diag <= 1.0:
        errs.append(f"implausible mesh size: diagonal {diag:.3f} m")
    if not mesh.is_watertight or len(mesh.split(only_watertight=False)) != 1:
        errs.append("mesh is not one closed surface")
    if os.path.getsize(gp) > 50e6:
        errs.append("glb larger than 50 MB")
 
    # the object vertices must land in front of the camera, and the hand too
    R = decode_rot6d(np.array(o["rot6d"]))
    X = np.einsum("fij,vj->fvi", R, mesh.vertices) + np.array(o["transl"])[:, None]
    if (X[..., 2] <= 0).any() or (np.array(m["vertices"])[..., 2] <= 0).any():
        errs.append("some hand or object vertices are behind the camera")
    return errs
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    args = ap.parse_args()
    cfg = common.load_config()
    mano_dir = os.path.join(common.ROOT, "mano_models")
 
    vids = args.videos or VIDEOS
    ok_all = True
    for vid in vids:
        wd = common.work_dir(cfg, vid)
        need = ["intrinsics.json", "object_mesh.ply"]
        if not os.path.exists(os.path.join(wd, "hand_object.npz")):
            need += ["hand.npz", "object_pose.npz"]
        missing = [n for n in need if not os.path.exists(os.path.join(wd, n))]
        if missing:
            print(f"{vid}: NOT EXPORTED, missing {missing}")
            ok_all = False
            continue
        source = export_video(vid, cfg, mano_dir)
        errs = check_video(vid, cfg, mano_dir)
        ok_all &= not errs
        print(f"{vid}: {'OK' if not errs else 'PROBLEM'} (from {source})"
              + "".join(f"\n   - {e}" for e in errs))
 
    files = [f"{v}.{ext}" for v in VIDEOS for ext in ("json", "glb")]
    present = [f for f in files if os.path.exists(os.path.join(cfg["results_dir"], f))]
    zpath = os.path.join(cfg["results_dir"], "results.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in present:
            z.write(os.path.join(cfg["results_dir"], f), arcname=f)   # top level, no sub-folder
    print(f"\n{zpath}: {len(present)}/12 files"
          + ("" if len(present) == 12 and ok_all else "  <-- not ready to upload (see above)"))
 
 
if __name__ == "__main__":
    main()
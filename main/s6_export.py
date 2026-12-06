"""Step 6 - write the files to submit: results/<video_id>.json and results/<video_id>.glb (README §5),
check them like the grader does, and pack results/results.zip (README §6.2).

    python main/s6_export.py                 # every video with steps 3 and 4b done
    python main/s6_export.py --videos easy_01

Runs in /root/venv_haptic (it has smplx + chumpy for MANO_RIGHT.pkl).

Inputs from work/<video_id>/: intrinsics.json, hand.npz (step 3), object_mesh.ply (step 4a),
object_pose.npz (step 4b), and hand_object.npz (step 5) when it exists, which then replaces the
hand and object poses.
"""
import json
import os
import zipfile

import numpy as np
import trimesh

import common
from mano_utils import load_mano, mano_forward
from track_filter import clean_object_track, interp_nan, project_to_rotation

VIDEOS = ["easy_01", "easy_02", "normal_01", "normal_02", "hard_01", "hard_02"]


# ---------------------------------------------------------------- helpers
def result_paths(cfg, vid):
    """Paths of the submitted .json and .glb of a video."""
    return (os.path.join(cfg["results_dir"], f"{vid}.json"),
            os.path.join(cfg["results_dir"], f"{vid}.glb"))


def rot6d_rows(R):
    return R[:, :2, :].reshape(len(R), 6)                      # README §5.1.2: first two ROWS


def decode_rot6d(rot6d):
    """Exactly the grader's decoding (README §5.1.2)."""
    a1, a2 = rot6d[:, :3], rot6d[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


def load_poses(wd, cfg):
    """Hand and object poses: step 5 output if present, else steps 3 and 4b."""
    joint = os.path.join(wd, "hand_object.npz")
    if os.path.exists(joint):
        d = np.load(joint)
        return d["pose"], d["betas"], d["transl"], d["R"], d["T"], "step 5 (hand-object optimisation)"
    h = np.load(os.path.join(wd, "hand.npz"))
    o = np.load(os.path.join(wd, "object_pose.npz"))
    R, t, st = clean_object_track(o["R"], o["T"], o["iou"], cfg.get("filter"))
    source = (f"steps 3 + 4b (filter: {st['lost']} lost frames interpolated, "
              f"{st['depth_spikes']} depth spikes fixed, max jump {st['max_jump_cm']:.1f} cm)")
    return h["pose"], h["betas"], h["transl"], R, t, source


# ---------------------------------------------------------------- one video
def export_video(vid, cfg, mano):
    wd = common.work_dir(cfg, vid)
    F = len(common.frame_paths(cfg, vid))
    K = common.load_intrinsics(wd)
    pose, betas, h_transl, R, t, source = load_poses(wd, cfg)
    assert len(pose) == F and len(R) == F, f"{vid}: {len(pose)} hand / {len(R)} object poses for {F} frames"

    # missing frames (README §5): interpolated over time
    pose, h_transl, t = (interp_nan(x, strict=True) for x in (pose, h_transl, t))
    R = project_to_rotation(interp_nan(R, strict=True))
    betas = np.asarray(betas, dtype=np.float64).reshape(10)

    # object mesh: one closed surface, centroid at the origin, poses updated (README §5.2.1)
    mesh = trimesh.load(os.path.join(wd, "object_mesh.ply"), force="mesh")
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    c = mesh.centroid.copy()
    mesh.vertices -= c
    t = t + np.einsum("fij,j->fi", R, c)

    os.makedirs(cfg["results_dir"], exist_ok=True)
    json_path, glb_path = result_paths(cfg, vid)
    mesh.export(glb_path)

    vertices, joints = mano_forward(mano, pose, betas, h_transl)

    r = lambda a: np.round(np.asarray(a, dtype=np.float64), 5).tolist()
    sub = {
        "format_version": "1.0", "video_id": vid, "num_frames": F,
        "intrinsics": r(K),
        "mano": {"pose": r(pose), "transl": r(h_transl), "betas": r(betas),
                 "vertices": r(vertices), "joints": r(joints)},
        "object": {"mesh": f"{vid}.glb", "rot6d": r(rot6d_rows(R)), "transl": r(t)},
    }
    with open(json_path, "w") as f:
        json.dump(sub, f, separators=(",", ":"), allow_nan=False)
    return source


# ---------------------------------------------------------------- grader-like checks
def check_video(vid, cfg, mano):
    """Re-read the saved files and apply the checks of README §5 and §6.3. Returns a list of problems."""
    errs = []
    json_path, glb_path = result_paths(cfg, vid)
    d = common.load_json(json_path)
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

    V, _ = mano_forward(mano, np.array(m["pose"]), np.array(m["betas"]), np.array(m["transl"]))
    gap = np.abs(V - np.array(m["vertices"])).max()
    if gap > 1e-4:
        errs.append(f"MANO vertices do not match the parameters (max gap {gap:.2e} m)")

    mesh = trimesh.load(glb_path, force="mesh")
    if np.abs(mesh.centroid).max() >= 1e-3:
        errs.append(f"mesh not centered: centroid {mesh.centroid}")
    if len(mesh.faces) > 10000 or len(mesh.vertices) > 30000:
        errs.append(f"mesh too big: {len(mesh.faces)} faces, {len(mesh.vertices)} vertices")
    diag = float(np.linalg.norm(mesh.extents))
    if not 0.01 <= diag <= 1.0:
        errs.append(f"implausible mesh size: diagonal {diag:.3f} m")
    if not mesh.is_watertight or len(mesh.split(only_watertight=False)) != 1:
        errs.append("mesh is not one closed surface")
    if os.path.getsize(glb_path) > 50e6:
        errs.append("glb larger than 50 MB")

    # the object vertices must land in front of the camera, and the hand too
    R = decode_rot6d(np.array(o["rot6d"]))
    X = np.einsum("fij,vj->fvi", R, mesh.vertices) + np.array(o["transl"])[:, None]
    if (X[..., 2] <= 0).any() or (np.array(m["vertices"])[..., 2] <= 0).any():
        errs.append("some hand or object vertices are behind the camera")
    return errs


def main():
    args, cfg = common.setup_step(__doc__, seed=False)
    mano = load_mano()

    ok_all = True
    for vid in args.videos or VIDEOS:
        wd = common.work_dir(cfg, vid)
        need = ["intrinsics.json", "object_mesh.ply"]
        if not os.path.exists(os.path.join(wd, "hand_object.npz")):
            need += ["hand.npz", "object_pose.npz"]
        missing = common.missing_files(wd, need)
        if missing:
            print(f"{vid}: NOT EXPORTED, missing {missing}")
            ok_all = False
            continue
        source = export_video(vid, cfg, mano)
        errs = check_video(vid, cfg, mano)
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

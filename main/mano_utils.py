"""MANO with exactly the course settings (README §2): smplx, right hand, use_pca=False,
flat_hand_mean=True. Used by steps 3, 5 and 6 and by the tools (torch + smplx).

Convention: pose (F,48) axis-angle (3 for global_orient + 45 for the fingers), betas (10,) for the
whole video or (F,10), transl (F,3) in meters in the camera frame.
"""
import numpy as np
import torch

from common import MANO_DIR


def load_mano(mano_dir=MANO_DIR, device="cpu"):
    import smplx
    return smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True).to(device)


@torch.no_grad()
def mano_forward(mano, pose, betas, transl):
    """Returns the vertices (F,778,3) and joints (F,16,3), as numpy arrays."""
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=mano.shapedirs.device)
    pose, betas = f(pose), f(betas)
    if betas.ndim == 1:                      # one hand shape for the whole video
        betas = betas[None].expand(len(pose), -1)
    out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:], betas=betas, transl=f(transl))
    return out.vertices.cpu().numpy(), out.joints.cpu().numpy()


def wrist_at_origin(mano, pose, betas):
    """(F,3) position of the wrist (joint 0) when transl = 0."""
    _, joints = mano_forward(mano, pose, betas, np.zeros((len(pose), 3)))
    return joints[:, 0]


def move_along_rays(transl, wrist0, s):
    """Scale the wrist distance to the camera centre by s (a scalar, or one factor per frame): the
    hand slides along its ray and its 2D projection does not change.
    wrist0 = wrist_at_origin(...), so wrist0 + transl = wrist in the camera frame."""
    if np.ndim(s):
        s = np.asarray(s)[:, None]
    return s * (wrist0 + transl) - wrist0

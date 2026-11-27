"""Temporal clean-up of the object track from step 4b, used by the export (step 6).

Why: the silhouette barely changes when the object slides along the camera ray (depth ambiguity,
lecture 12), so a few frames jump 5-10 cm in depth while their IoU stays high. Two fixes:
  1. frames whose IoU is very low (tracker lost the object) are dropped and interpolated in time;
  2. the distance to the camera |T| is compared to its running median: a frame further than
     depth_tol from it is a spike, and its distance is replaced by the median. The direction of T
     (where the object is in the image) is kept, so the 2D alignment does not change.

Pure numpy, no torch: runs in any environment.
"""
import numpy as np

DEFAULTS = {"min_iou": 0.4, "median_window": 9, "depth_tol": 0.02}


def running_nanmedian(x, w):
    h = w // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        win = x[max(0, i - h): i + h + 1]
        if np.isfinite(win).any():
            out[i] = np.nanmedian(win)
    return out


def interp_nan(a):
    """Linear interpolation over time of the non-finite rows of a (F, ...) array."""
    a = np.array(a, dtype=np.float64)
    flat = a.reshape(len(a), -1)
    ok = np.isfinite(flat).all(1)
    if ok.all() or not ok.any():
        return a
    idx = np.arange(len(a))
    for k in range(flat.shape[1]):
        flat[:, k] = np.interp(idx, idx[ok], flat[ok, k])
    return flat.reshape(a.shape)


def clean_object_track(R, T, iou, cfg=None):
    """Returns R, T (same shapes) and a dict of statistics."""
    p = dict(DEFAULTS, **(cfg or {}))
    R = np.array(R, dtype=np.float64)
    T = np.array(T, dtype=np.float64)
    iou = np.asarray(iou, dtype=np.float64)

    # 1. lost frames -> interpolated (R element-wise; the export projects back onto SO(3))
    lost = np.isfinite(iou) & (iou < p["min_iou"])
    if lost.all():
        lost[:] = False
    R[lost] = np.nan
    T[lost] = np.nan
    R, T = interp_nan(R), interp_nan(T)

    # 2. depth spikes along the ray -> distance replaced by the running median
    d = np.linalg.norm(T, axis=1)
    med = running_nanmedian(d, p["median_window"])
    spike = np.abs(d - med) > p["depth_tol"]
    T[spike] *= (med[spike] / d[spike])[:, None]

    jump = np.linalg.norm(np.diff(T, axis=0), axis=1)
    stats = {"lost": int(lost.sum()), "depth_spikes": int(spike.sum()),
             "max_jump_cm": float(jump.max() * 100) if len(jump) else 0.0}
    return R, T, stats
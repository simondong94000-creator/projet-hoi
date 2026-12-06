"""Mesh helpers shared by the object steps (no model code here)."""
import cv2
import numpy as np
import trimesh

# OpenCV camera (x right, y down, z forward) <-> PyTorch3D camera (x left, y up, z forward)
CV_TO_P3D = np.array([-1.0, -1.0, 1.0])


# ---- camera --------------------------------------------------------------------------
def depth_to_points(depth, K):
    """(H,W) metric depth -> (H,W,3) OpenCV camera points, NaN where depth is invalid."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float32)
    pts = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    pts[z <= 0] = np.nan
    return pts


def project_points(X, K):
    """(N,3) camera-frame points -> (N,2) pixels. z is clamped to 1e-6 (no division by zero), so
    the caller must filter out points behind the camera."""
    return X[:, :2] / np.clip(X[:, 2:3], 1e-6, None) * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]


def silhouette(verts_cam, faces, K, hw):
    """Binary silhouette of a camera-frame mesh (filled projected triangles)."""
    H, W = hw
    uv = project_points(verts_cam, K)
    img = np.zeros((H, W), np.uint8)
    tri = np.round(uv[faces] * 8).astype(np.int32)          # sub-pixel precision (shift=3)
    ok = (verts_cam[faces, 2] > 0).all(1)
    for t in tri[ok]:                 # one call per triangle: fillPoly on a list would XOR overlaps
        cv2.fillConvexPoly(img, t, 1, shift=3)
    return img.astype(bool)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


# ---- mesh clean-up -------------------------------------------------------------------
def largest_component(mesh):
    parts = mesh.split(only_watertight=False)
    return max(parts, key=lambda m: m.area) if len(parts) > 1 else mesh


def voxel_remesh(mesh, resolution, close_iters=2):
    """Closed, single-component surface from any (possibly open) mesh.

    surface voxels -> dilate (closes small holes) -> fill the inside -> erode back
    -> marching cubes -> move the surface in by half a voxel (voxelization makes it fatter).
    """
    from scipy import ndimage
    from skimage import measure

    pitch = mesh.extents.max() / resolution
    vox = mesh.voxelized(pitch)
    pad = close_iters + 2
    occ = np.pad(vox.matrix, pad)
    k = ndimage.generate_binary_structure(3, 1)
    solid = ndimage.binary_dilation(occ, k, iterations=close_iters)
    solid = ndimage.binary_fill_holes(solid)
    solid = ndimage.binary_erosion(solid, k, iterations=close_iters) | occ
    v, f, _, _ = measure.marching_cubes(solid.astype(np.float32), 0.5)
    v = (v - pad) @ vox.transform[:3, :3].T + vox.transform[:3, 3]      # voxel index -> meters
    closed = largest_component(trimesh.Trimesh(v, f[:, ::-1], process=True))
    closed.fix_normals()
    closed.vertices -= closed.vertex_normals * (0.5 * pitch)
    return closed


def decimate(mesh, max_faces, agg=7):
    if len(mesh.faces) <= max_faces:
        return mesh
    import fast_simplification
    v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, agg=agg,
                                        target_reduction=1 - max_faces / len(mesh.faces))
    return trimesh.Trimesh(v, f, process=True)


def _ok(m, max_faces):
    return m.is_watertight and len(m.faces) <= max_faces and len(m.split(only_watertight=False)) == 1


def clean_mesh(mesh, max_faces, resolution):
    """One clean, closed surface with at most max_faces faces (README §5.2).

    1. decimate the mesh itself if it is already closed;
    2. otherwise (or if decimation broke it) close it by voxel remeshing, then decimate;
    3. last resort: remesh at a resolution coarse enough to need no decimation (always closed).
    """
    mesh = largest_component(trimesh.Trimesh(mesh.vertices, mesh.faces, process=True))
    sources = [mesh] if mesh.is_watertight else []
    sources.append(voxel_remesh(mesh, resolution))
    for src in sources:
        for agg in (7, 3, 1):
            out = decimate(src, max_faces, agg)
            if _ok(out, max_faces):
                out.fix_normals()
                return out
    res = resolution
    while res > 8:
        out = voxel_remesh(mesh, res)
        if _ok(out, max_faces):
            trimesh.smoothing.filter_taubin(out, iterations=10)   # soften the voxel steps
            out.fix_normals()
            return out
        res = int(res * 0.9)
    raise RuntimeError("could not build a closed mesh")

"""PointCLIP camera geometry for six-view zero-shot and ten-view few-shot classification."""
from functools import lru_cache
from math import cos, pi, sin

import jittor as jt
import numpy as np

from .rasterize import RESOLUTION, project_camera_points


SIX_CAMERA_TURNS = ((0, 0, 1), (1, 0, 1), (2, 0, 1), (3, 0, 1), (0, -1, 1), (0, 1, 1))


@lru_cache(maxsize=1)
def _reference_rotations():
    """Fixed calibrations: cast Euler angles to float32 before applying sin/cos, as in PCViews."""
    matrices = []
    for turns in SIX_CAMERA_TURNS:
        x, y, z = (np.asarray(turns, dtype=np.float64) * (pi / 2)).astype(np.float32)
        rx = np.array([[1, 0, 0], [0, cos(x), -sin(x)], [0, sin(x), cos(x)]], dtype=np.float32)
        ry = np.array([[cos(y), 0, sin(y)], [0, 1, 0], [-sin(y), 0, cos(y)]], dtype=np.float32)
        rz = np.array([[cos(z), -sin(z), 0], [sin(z), cos(z), 0], [0, 0, 1]], dtype=np.float32)
        matrices.append(rx @ ry @ rz)
    return np.stack(matrices)


def view_rotations(*, eager_trigonometry=False):
    """Six fixed cameras, in the same order as the author's PCViews."""
    # Each triple is (x, y, z) in quarter turns; R = Rx @ Ry @ Rz.
    if eager_trigonometry:
        # JIT trigonometry can discard tiny nonzero terms such as cos(float32(pi/2)).
        # Only the six constant 3x3 matrices originate on the CPU.
        return jt.array(_reference_rotations())
    angles = jt.array(SIX_CAMERA_TURNS).float32() * (pi / 2)
    x, y, z = [angles[:, axis] for axis in range(3)]
    c, s = jt.cos, jt.sin
    one, zero = jt.ones_like(x), jt.zeros_like(x)

    def matrices(entries):
        return jt.stack(entries, dim=1).reshape(6, 3, 3)

    rx = matrices([one, zero, zero, zero, c(x), -s(x), zero, s(x), c(x)])
    ry = matrices([c(y), zero, s(y), zero, one, zero, -s(y), zero, c(y)])
    rz = matrices([c(z), -s(z), zero, s(z), c(z), zero, zero, zero, one])
    return rx @ ry @ rz


def project_views(points, resolution=RESOLUTION, distance=1.6, *, eager_pixel_rounding=False):
    """Project float32 XYZ rows for each object; all its six views stay together."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("Expected points with shape [batch, points, 3]")
    batch, count, _ = points.shape
    rotations = view_rotations(eager_trigonometry=eager_pixel_rounding).permute(0, 2, 1)
    # A rank-3 batched matmul matches the author's CUDA path; keep object-major order.
    repeated = points.float32().unsqueeze(1).repeat(1, 6, 1, 1).reshape(-1, count, 3)
    camera = repeated @ rotations.repeat(batch, 1, 1)
    camera = camera + jt.array([0.0, 0.0, distance]).float32()
    return project_camera_points(camera, resolution, eager_pixel_rounding=eager_pixel_rounding)


def fewshot_rotations():
    # Use the exact camera order of upstream trainers/mv_utils_fs.py. Multiples
    # of pi/4 are first formed in double precision, as in its NumPy constants.
    eighth_turns = ((0, 0, 2), (2, 0, 2), (4, 0, 2), (6, 0, 2),
                    (5, -1, 2), (5, 1, 2), (7, -1, 2), (7, 1, 2),
                    (0, -2, 2), (0, 2, 2))
    angles = jt.array([[v * pi / 4 for v in xyz] for xyz in eighth_turns]).float32()
    x, y, z = [angles[:, axis] for axis in range(3)]
    c, s = jt.cos, jt.sin
    one, zero = jt.ones_like(x), jt.zeros_like(x)

    def matrices(entries):
        return jt.stack(entries, dim=1).reshape(10, 3, 3)

    rx = matrices([one, zero, zero, zero, c(x), -s(x), zero, s(x), c(x)])
    ry = matrices([c(y), zero, s(y), zero, one, zero, -s(y), zero, c(y)])
    rz = matrices([c(z), -s(z), zero, s(z), c(z), zero, zero, zero, one])
    return rx @ ry @ rz


def project_fewshot_views(points):
    """Project [B,N,3] points; the ten views of each object are consecutive."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("Expected points of shape [batch, points, 3]")
    batch, count, _ = points.shape
    rotations = fewshot_rotations().permute(0, 2, 1)
    repeated = points.float32().unsqueeze(1).repeat(1, 10, 1, 1).reshape(-1, count, 3)
    camera = repeated @ rotations.repeat(batch, 1, 1)
    camera = camera + jt.array([0.0, 0.0, 1.4]).float32()
    # PCViews explicitly sets size_x=size_y=1, just as the six-view renderer does.
    return project_camera_points(camera, resolution=224)

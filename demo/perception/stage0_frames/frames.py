"""Body, lidar, head-camera and odometry frames for Task B.

The body frame is x forward, y left, z up. Lidar points published in ``obs`` are
already in that orientation; only the mount translation is applied.

The head camera offset uses Isaac Lab's ``world`` convention: optical axis along
body +x and camera up along body +z. Depth is ``distance_to_image_plane``.
Unprojection therefore uses the ROS optical frame (x right, y down, z forward),
which is the frame implied by ``obs["image"]["head_intrinsics"]``.
"""

from __future__ import annotations

import numpy as np

from taskb_student.constants import CONTROL_DT, SPAWN_POSITION

# taskb_student/env_cfg.py: lidar init_state and head CameraCfg.OffsetCfg.
LIDAR_OFFSET_BASE = np.array([0.38, 0.0, 0.23], dtype=np.float64)
HEAD_CAMERA_OFFSET_BASE = np.array([0.4, 0.0, 0.12], dtype=np.float64)

# Columns are the ROS camera axes expressed in the body frame.
_BASE_FROM_CAMERA = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
_CAMERA_FROM_BASE = _BASE_FROM_CAMERA.T.copy()

HEAD_WIDTH = 640
HEAD_HEIGHT = 480
HEAD_FOCAL_LENGTH_MM = 15.0
HEAD_HORIZONTAL_APERTURE_MM = 20.955
DEPTH_MIN_M = 0.05
DEPTH_MAX_M = 50.0


def nominal_head_intrinsics(
    width: int = HEAD_WIDTH,
    height: int = HEAD_HEIGHT,
    focal_length_mm: float = HEAD_FOCAL_LENGTH_MM,
    horizontal_aperture_mm: float = HEAD_HORIZONTAL_APERTURE_MM,
) -> np.ndarray:
    """Pinhole K matching Isaac Lab's square-pixel camera model, in pixels."""
    focal_px = width * float(focal_length_mm) / float(horizontal_aperture_mm)
    matrix = np.eye(3, dtype=np.float64)
    matrix[0, 0] = focal_px
    matrix[1, 1] = focal_px
    matrix[0, 2] = width * 0.5
    matrix[1, 2] = height * 0.5
    return matrix


def quat_to_matrix(quaternion_wxyz) -> np.ndarray:
    """Rotation matrix of a ``wxyz`` quaternion. Maps body vectors into world."""
    quaternion = _vector(quaternion_wxyz, 4)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-8 or not np.isfinite(norm):
        raise ValueError("Orientation quaternion must be finite and non-zero.")
    rotation_w, x, y, z = quaternion / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * rotation_w),
                2.0 * (x * z + y * rotation_w),
            ],
            [
                2.0 * (x * y + z * rotation_w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * rotation_w),
            ],
            [
                2.0 * (x * z - y * rotation_w),
                2.0 * (y * z + x * rotation_w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def lidar_points_to_base(points, hit_mask=None, offset=None) -> np.ndarray:
    """Lidar-frame points to body frame. ``hit_mask`` drops misses before the shift."""
    cloud = _point_cloud(points)
    translation = LIDAR_OFFSET_BASE if offset is None else np.asarray(offset, dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Lidar offset must be a finite 3-vector.")
    if hit_mask is not None:
        mask = np.asarray(hit_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != cloud.shape[0]:
            raise ValueError(
                f"hit_mask length {mask.shape[0]} does not match {cloud.shape[0]} lidar points."
            )
        cloud = cloud[mask]
    finite = np.isfinite(cloud).all(axis=1)
    return cloud[finite] + translation


def squeeze_depth(depth) -> np.ndarray:
    """Depth as a finite-or-not ``(H, W)`` array, with batch and channel removed."""
    image = _to_numpy(depth).astype(np.float64, copy=False)
    image = np.squeeze(image)
    if image.ndim != 2:
        raise ValueError(f"Depth image must be HxW after squeezing the batch, got shape {image.shape}.")
    return image


def depth_to_camera_points(depth, intrinsics):
    """Back-project plane depth to the ROS optical frame.

    Returns ``(points, valid)`` with ``points`` shaped ``(H, W, 3)``. Invalid
    pixels stay in the array so pixel coordinates remain aligned, and ``valid``
    marks finite depths inside the camera clipping range.
    """
    image = squeeze_depth(depth)
    matrix = _intrinsics(intrinsics)
    height, width = image.shape
    focal_x, focal_y = matrix[0, 0], matrix[1, 1]
    principal_x, principal_y = matrix[0, 2], matrix[1, 2]
    if min(focal_x, focal_y) <= 0.0:
        raise ValueError("Intrinsics must have positive focal lengths.")
    columns, rows = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    depth_z = image
    optical = np.stack(
        (
            (columns - principal_x) * depth_z / focal_x,
            (rows - principal_y) * depth_z / focal_y,
            depth_z,
        ),
        axis=-1,
    )
    valid = np.isfinite(image) & (image >= DEPTH_MIN_M) & (image <= DEPTH_MAX_M)
    return optical, valid


def camera_points_to_base(points_camera, offset=None) -> np.ndarray:
    """ROS optical points to body frame."""
    return _apply_rigid(points_camera, _BASE_FROM_CAMERA, _translation(offset, HEAD_CAMERA_OFFSET_BASE))


def base_points_to_camera(points_base, offset=None) -> np.ndarray:
    """Body-frame points to the ROS optical frame."""
    translation = _translation(offset, HEAD_CAMERA_OFFSET_BASE)
    shifted = _point_rows(points_base) - translation
    return shifted @ _CAMERA_FROM_BASE.T


def project_base_points(points_base, intrinsics, offset=None):
    """Project body points to pixels and plane depth. Returns ``(u, v, depth_z)``."""
    matrix = _intrinsics(intrinsics)
    optical = base_points_to_camera(points_base, offset)
    depth_z = optical[:, 2]
    safe = np.where(np.abs(depth_z) > 1e-8, depth_z, np.nan)
    pixels_u = matrix[0, 0] * optical[:, 0] / safe + matrix[0, 2]
    pixels_v = matrix[1, 1] * optical[:, 1] / safe + matrix[1, 2]
    return pixels_u, pixels_v, depth_z


def base_to_world(points_base, position, quaternion_wxyz) -> np.ndarray:
    """Body points to the odometry world at one pose."""
    rotation = quat_to_matrix(quaternion_wxyz)
    origin = _vector(position, 3)
    return _point_rows(points_base) @ rotation.T + origin


def world_to_base(points_world, position, quaternion_wxyz) -> np.ndarray:
    """Odometry-world points into the body frame at one pose."""
    rotation = quat_to_matrix(quaternion_wxyz)
    origin = _vector(position, 3)
    return (_point_rows(points_world) - origin) @ rotation


class Odometer:
    """Integrate body linear velocity from the known spawn pose.

    Orientation comes from ``base_quat`` at every step. Position is not in the
    observation, so it is forward-integrated with ``CONTROL_DT``. ``update``
    returns the pose at the current observation, then advances one step.
    """

    def __init__(self, origin=SPAWN_POSITION):
        self.origin = np.asarray(origin, dtype=np.float64).copy()
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Odometry origin must be a finite 3-vector.")
        self.reset()

    def reset(self):
        self.position = self.origin.copy()
        self.orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._next_position = self.origin.copy()

    def update(self, proprio, dt: float = CONTROL_DT) -> np.ndarray:
        if dt <= 0.0 or not np.isfinite(dt):
            raise ValueError("Odometry dt must be a positive finite number of seconds.")
        self.position = self._next_position.copy()
        self.orientation = _vector(proprio["base_quat"], 4)
        velocity = _vector(proprio["base_lin_vel"], 3)
        self._next_position = self.position + quat_to_matrix(self.orientation) @ velocity * float(dt)
        return self.position.copy()

    def base_to_world(self, points_base) -> np.ndarray:
        return base_to_world(points_base, self.position, self.orientation)

    def world_to_base(self, points_world) -> np.ndarray:
        return world_to_base(points_world, self.position, self.orientation)


def _vector(value, size: int) -> np.ndarray:
    array = _to_numpy(value)
    if array.shape == (1, size):
        array = array[0]
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite {size}-vector, got shape {array.shape}.")
    return array.astype(np.float64, copy=False)


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _point_cloud(points) -> np.ndarray:
    cloud = _to_numpy(points)
    if cloud.shape == (3,):
        cloud = cloud.reshape(1, 3)
    elif cloud.ndim >= 2 and cloud.shape[-1] == 3:
        cloud = cloud.reshape(-1, 3)
    else:
        raise ValueError(f"Points must end with dimension 3, got shape {cloud.shape}.")
    return cloud.astype(np.float64, copy=False)


def _point_rows(points) -> np.ndarray:
    rows = _point_cloud(points)
    if not np.isfinite(rows).all():
        raise ValueError("Point coordinates must be finite.")
    return rows


def _translation(offset, default: np.ndarray) -> np.ndarray:
    if offset is None:
        return default
    vector = np.asarray(offset, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Camera offset must be a finite 3-vector.")
    return vector


def _apply_rigid(points, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return _point_rows(points) @ rotation.T + translation


def _intrinsics(intrinsics) -> np.ndarray:
    matrix = _to_numpy(intrinsics).astype(np.float64, copy=False)
    if matrix.shape == (1, 3, 3):
        matrix = matrix[0]
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"Intrinsics must be a finite 3x3 matrix, got shape {matrix.shape}.")
    return matrix

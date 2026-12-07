"""SOMA-30 skeleton topology, 6D/quaternion math, FK, T-pose rig offsets, and SOMA-77 projection.

All math is pure NumPy (no PyTorch, Warp, or SciPy runtime requirement) and matches the
NVlabs/motionbricks SOMA ONNX contract (mmm_v6_soma_fp32/fp16.onnx) and Kimodo SOMA-77.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

SOMA_30_FPS: float = 30.0
SOMA_30_NUM_JOINTS: int = 30
SOMA_30_ROOT_IDX: int = 0
SOMA_30_LEFT_LEG_IDX: int = 22
SOMA_30_RIGHT_LEG_IDX: int = 26

MODEL_BOUNDARY_FRAMES: int = 3
MODEL_POSES_PER_TOKEN: int = 4
MODEL_MIN_TOKEN_COUNT: int = 6
MODEL_MAX_TOKEN_COUNT: int = 16
MODEL_MIN_VALID_FRAMES: int = MODEL_MIN_TOKEN_COUNT * MODEL_POSES_PER_TOKEN - 2 * MODEL_BOUNDARY_FRAMES  # 18
MODEL_MAX_VALID_FRAMES: int = MODEL_MAX_TOKEN_COUNT * MODEL_POSES_PER_TOKEN - 2 * MODEL_BOUNDARY_FRAMES  # 58
MODEL_CONTEXT_SLOTS: int = 4
MODEL_TARGET_SLOTS: int = 4
MODEL_TOTAL_SLOTS: int = MODEL_CONTEXT_SLOTS + MODEL_TARGET_SLOTS  # 8
MODEL_FOOT_CONTACT_COUNT: int = 4

SOMA_30_FOOT_CONTACT_JOINTS: tuple[str, ...] = (
    "LeftFoot",
    "LeftToeBase",
    "RightFoot",
    "RightToeBase",
)

# Exact 30-joint list from NVlabs/motionbricks soma_n1.json & Kimodo SOMASkeleton30.
SOMA_30_JOINT_NAMES: list[str] = [
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumbEnd",
    "LeftHandMiddleEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumbEnd",
    "RightHandMiddleEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
]

SOMA_30_JOINT_PARENTS: list[int] = [
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6,
    3, 10, 11, 12, 13, 13,
    3, 16, 17, 18, 19, 19,
    0, 22, 23, 24,
    0, 26, 27, 28,
]

# Exact 77-joint Kimodo SOMASkeleton77 topology for seamless SOMA-77 -> SOMA-30 pose projection.
_SOMA_77_BONE_PARENTS: list[tuple[str, Optional[str]]] = [
    ("Hips", None),
    ("Spine1", "Hips"),
    ("Spine2", "Spine1"),
    ("Chest", "Spine2"),
    ("Neck1", "Chest"),
    ("Neck2", "Neck1"),
    ("Head", "Neck2"),
    ("HeadEnd", "Head"),
    ("Jaw", "Head"),
    ("LeftEye", "Head"),
    ("RightEye", "Head"),
    ("LeftShoulder", "Chest"),
    ("LeftArm", "LeftShoulder"),
    ("LeftForeArm", "LeftArm"),
    ("LeftHand", "LeftForeArm"),
    ("LeftHandThumb1", "LeftHand"),
    ("LeftHandThumb2", "LeftHandThumb1"),
    ("LeftHandThumb3", "LeftHandThumb2"),
    ("LeftHandThumbEnd", "LeftHandThumb3"),
    ("LeftHandIndex1", "LeftHand"),
    ("LeftHandIndex2", "LeftHandIndex1"),
    ("LeftHandIndex3", "LeftHandIndex2"),
    ("LeftHandIndex4", "LeftHandIndex3"),
    ("LeftHandIndexEnd", "LeftHandIndex4"),
    ("LeftHandMiddle1", "LeftHand"),
    ("LeftHandMiddle2", "LeftHandMiddle1"),
    ("LeftHandMiddle3", "LeftHandMiddle2"),
    ("LeftHandMiddle4", "LeftHandMiddle3"),
    ("LeftHandMiddleEnd", "LeftHandMiddle4"),
    ("LeftHandRing1", "LeftHand"),
    ("LeftHandRing2", "LeftHandRing1"),
    ("LeftHandRing3", "LeftHandRing2"),
    ("LeftHandRing4", "LeftHandRing3"),
    ("LeftHandRingEnd", "LeftHandRing4"),
    ("LeftHandPinky1", "LeftHand"),
    ("LeftHandPinky2", "LeftHandPinky1"),
    ("LeftHandPinky3", "LeftHandPinky2"),
    ("LeftHandPinky4", "LeftHandPinky3"),
    ("LeftHandPinkyEnd", "LeftHandPinky4"),
    ("RightShoulder", "Chest"),
    ("RightArm", "RightShoulder"),
    ("RightForeArm", "RightArm"),
    ("RightHand", "RightForeArm"),
    ("RightHandThumb1", "RightHand"),
    ("RightHandThumb2", "RightHandThumb1"),
    ("RightHandThumb3", "RightHandThumb2"),
    ("RightHandThumbEnd", "RightHandThumb3"),
    ("RightHandIndex1", "RightHand"),
    ("RightHandIndex2", "RightHandIndex1"),
    ("RightHandIndex3", "RightHandIndex2"),
    ("RightHandIndex4", "RightHandIndex3"),
    ("RightHandIndexEnd", "RightHandIndex4"),
    ("RightHandMiddle1", "RightHand"),
    ("RightHandMiddle2", "RightHandMiddle1"),
    ("RightHandMiddle3", "RightHandMiddle2"),
    ("RightHandMiddle4", "RightHandMiddle3"),
    ("RightHandMiddleEnd", "RightHandMiddle4"),
    ("RightHandRing1", "RightHand"),
    ("RightHandRing2", "RightHandRing1"),
    ("RightHandRing3", "RightHandRing2"),
    ("RightHandRing4", "RightHandRing3"),
    ("RightHandRingEnd", "RightHandRing4"),
    ("RightHandPinky1", "RightHand"),
    ("RightHandPinky2", "RightHandPinky1"),
    ("RightHandPinky3", "RightHandPinky2"),
    ("RightHandPinky4", "RightHandPinky3"),
    ("RightHandPinkyEnd", "RightHandPinky4"),
    ("LeftLeg", "Hips"),
    ("LeftShin", "LeftLeg"),
    ("LeftFoot", "LeftShin"),
    ("LeftToeBase", "LeftFoot"),
    ("LeftToeEnd", "LeftToeBase"),
    ("RightLeg", "Hips"),
    ("RightShin", "RightLeg"),
    ("RightFoot", "RightShin"),
    ("RightToeBase", "RightFoot"),
    ("RightToeEnd", "RightToeBase"),
]

SOMA_77_JOINT_NAMES: list[str] = [name for name, _ in _SOMA_77_BONE_PARENTS]
_SOMA_77_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(SOMA_77_JOINT_NAMES)}
SOMA_77_JOINT_PARENTS: list[int] = [
    -1 if parent is None else _SOMA_77_NAME_TO_IDX[parent]
    for _, parent in _SOMA_77_BONE_PARENTS
]
SOMA_77_TO_30_INDICES: list[int] = [_SOMA_77_NAME_TO_IDX[name] for name in SOMA_30_JOINT_NAMES]
# Kimodo SOMA-77 foot contacts: [L_heel, L_toe, L_toe_end, R_heel, R_toe, R_toe_end]
# MotionBricks SOMA-30 foot contacts: [LeftFoot, LeftToeBase, RightFoot, RightToeBase]
SOMA_77_FOOT_CONTACT_TO_30_INDICES: list[int] = [0, 1, 3, 4]

# Standard T-pose rest joint coordinates in meters (from nvidia/MotionBricks soma joints.npy).
# Right-handed, +Y up, +Z forward, Hips at origin.
DEFAULT_SOMA_30_REST_JOINTS: np.ndarray = np.array(
    [
        [+0.000000, +0.000000, +0.000000],  # 0  Hips
        [-0.000137, +0.050038, -0.000537],  # 1  Spine1
        [-0.000137, +0.121291, -0.000836],  # 2  Spine2
        [-0.000137, +0.196791, -0.008995],  # 3  Chest
        [-0.001954, +0.459904, -0.014529],  # 4  Neck1
        [-0.001954, +0.536998, +0.008497],  # 5  Neck2
        [-0.001954, +0.598287, +0.028034],  # 6  Head
        [-0.001928, +0.603043, +0.058984],  # 7  Jaw
        [+0.030110, +0.652089, +0.103903],  # 8  LeftEye
        [-0.034179, +0.651906, +0.103617],  # 9  RightEye
        [+0.016079, +0.429163, +0.042139],  # 10 LeftShoulder
        [+0.165278, +0.429163, -0.012884],  # 11 LeftArm
        [+0.452671, +0.429163, -0.012910],  # 12 LeftForeArm
        [+0.723611, +0.429163, -0.012884],  # 13 LeftHand
        [+0.846297, +0.396961, +0.035447],  # 14 LeftHandThumbEnd
        [+0.913730, +0.426034, -0.013224],  # 15 LeftHandMiddleEnd
        [-0.013938, +0.428594, +0.043146],  # 16 RightShoulder
        [-0.164310, +0.428594, -0.012310],  # 17 RightArm
        [-0.451677, +0.428594, -0.012336],  # 18 RightForeArm
        [-0.723013, +0.428594, -0.012310],  # 19 RightHand
        [-0.845655, +0.396480, +0.035731],  # 20 RightHandThumbEnd
        [-0.913019, +0.425528, -0.012625],  # 21 RightHandMiddleEnd
        [+0.100432, -0.084345, +0.025957],  # 22 LeftLeg
        [+0.100432, -0.516563, +0.017927],  # 23 LeftShin
        [+0.100432, -0.938114, -0.016888],  # 24 LeftFoot
        [+0.100432, -0.988708, +0.115427],  # 25 LeftToeBase
        [-0.100473, -0.082953, +0.026203],  # 26 RightLeg
        [-0.100473, -0.516575, +0.018148],  # 27 RightShin
        [-0.100473, -0.937749, -0.016636],  # 28 RightFoot
        [-0.100473, -0.988545, +0.116206],  # 29 RightToeBase
    ],
    dtype=np.float32,
)


def rest_local_offsets_from_joints(
    rest_joints: np.ndarray,
    parents: list[int] = SOMA_30_JOINT_PARENTS,
) -> np.ndarray:
    """Compute parent-relative bone offsets from rest joint positions (J, 3)."""
    joints = np.asarray(rest_joints, dtype=np.float32)
    if joints.shape != (len(parents), 3):
        raise ValueError(f"Expected rest_joints shape {(len(parents), 3)}, got {joints.shape}.")
    offsets = np.zeros_like(joints, dtype=np.float32)
    for j, p in enumerate(parents):
        if p >= 0:
            offsets[j] = joints[j] - joints[p]
    return offsets


DEFAULT_SOMA_30_LOCAL_OFFSETS: np.ndarray = rest_local_offsets_from_joints(DEFAULT_SOMA_30_REST_JOINTS)


def load_rest_local_offsets(joints_npy_path: Optional[Path] = None) -> np.ndarray:
    """Load SOMA-30 rest local offsets from joints.npy if available, else return defaults."""
    if joints_npy_path is not None and joints_npy_path.is_file():
        rest_joints = np.load(joints_npy_path)
        if rest_joints.shape == (SOMA_30_NUM_JOINTS, 3):
            return rest_local_offsets_from_joints(rest_joints)
    return DEFAULT_SOMA_30_LOCAL_OFFSETS.copy()


@dataclass(frozen=True)
class SomaRigOffsets:
    """T-pose conversion offsets from NVlabs/motionbricks soma_model_rig.npz."""

    capture_offsets: np.ndarray  # (30, 3, 3) float32
    standard_offsets: np.ndarray  # (30, 3, 3) float32
    is_identity: bool = False

    @classmethod
    def identity(cls) -> "SomaRigOffsets":
        eye = np.broadcast_to(np.eye(3, dtype=np.float32), (SOMA_30_NUM_JOINTS, 3, 3)).copy()
        return cls(capture_offsets=eye, standard_offsets=eye.copy(), is_identity=True)

    @classmethod
    def from_npz(cls, path: Optional[Path]) -> "SomaRigOffsets":
        if path is None or not path.is_file():
            return cls.identity()
        with np.load(path, allow_pickle=False) as data:
            cap = np.asarray(data["capture_offsets"], dtype=np.float32)
            std = np.asarray(data["standard_offsets"], dtype=np.float32)
        if cap.shape != (SOMA_30_NUM_JOINTS, 3, 3) or std.shape != (SOMA_30_NUM_JOINTS, 3, 3):
            raise ValueError(
                f"Invalid soma_model_rig.npz shapes: capture={cap.shape}, standard={std.shape}."
            )
        return cls(capture_offsets=cap, standard_offsets=std, is_identity=False)

    def capture_to_standard_global_mats(self, global_mats: np.ndarray) -> np.ndarray:
        """Convert global rotation matrices from BONES capture T-pose to standard T-pose.

        Matches BatchedSOMA: R_std = R_cap @ capture_offsets @ standard_offsets^T.
        """
        if self.is_identity:
            return np.asarray(global_mats, dtype=np.float32)
        cap_to_std = np.matmul(self.capture_offsets, np.swapaxes(self.standard_offsets, -1, -2))
        return np.matmul(np.asarray(global_mats, dtype=np.float32), cap_to_std).astype(np.float32)

    def standard_to_capture_global_mats(self, global_mats: np.ndarray) -> np.ndarray:
        """Convert global rotation matrices from standard T-pose to BONES capture T-pose.

        Exact inverse of capture_to_standard: R_cap = R_std @ standard_offsets @ capture_offsets^T.
        """
        if self.is_identity:
            return np.asarray(global_mats, dtype=np.float32)
        std_to_cap = np.matmul(self.standard_offsets, np.swapaxes(self.capture_offsets, -1, -2))
        return np.matmul(np.asarray(global_mats, dtype=np.float32), std_to_cap).astype(np.float32)


# ---------------------------------------------------------------------------
# 6D Rotation, Matrix, and Quaternion (XYZW) Math
# ---------------------------------------------------------------------------


def matrix_to_cont6d(rot_mats: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrices (..., 3, 3) to column-major 6D rotations (..., 6).

    Matches NVlabs/motionbricks tools/onnx/models/soma/rotations.py: concat(R[:, 0], R[:, 1]).
    """
    mats = np.asarray(rot_mats, dtype=np.float32)
    if mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation matrices, got {mats.shape}.")
    return np.concatenate([mats[..., :, 0], mats[..., :, 1]], axis=-1).astype(np.float32)


def cont6d_to_matrix(cont6d: np.ndarray) -> np.ndarray:
    """Convert column-major 6D rotations (..., 6) to 3x3 rotation matrices (..., 3, 3).

    Exact Gram-Schmidt matching NVlabs/motionbricks kernels.py & rotations.py:
        x = normalize(x_raw)
        z = normalize(cross(x, y_raw))
        y = cross(z, x)
        R = [x | y | z]
    """
    c6 = np.asarray(cont6d, dtype=np.float32)
    if c6.shape[-1] != 6:
        raise ValueError(f"Expected last dimension 6 for cont6d, got {c6.shape}.")
    x_raw = c6[..., 0:3]
    y_raw = c6[..., 3:6]

    x_norm = np.linalg.norm(x_raw, axis=-1, keepdims=True)
    x = x_raw / np.maximum(x_norm, 1e-8)

    z_raw = np.cross(x, y_raw, axis=-1)
    z_norm = np.linalg.norm(z_raw, axis=-1, keepdims=True)
    # Fallback for degenerate parallel x_raw / y_raw
    degenerate = z_norm < 1e-7
    if np.any(degenerate):
        fallback = np.zeros_like(x)
        fallback[..., 1] = 1.0
        alt = np.zeros_like(x)
        alt[..., 2] = 1.0
        use_alt = np.abs(x[..., 1:2]) > 0.9
        ref = np.where(use_alt, alt, fallback)
        z_fb = np.cross(x, ref, axis=-1)
        z_raw = np.where(degenerate, z_fb, z_raw)
        z_norm = np.linalg.norm(z_raw, axis=-1, keepdims=True)

    z = z_raw / np.maximum(z_norm, 1e-8)
    y = np.cross(z, x, axis=-1)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def rot_y_matrix(angle: float) -> np.ndarray:
    """Right-handed 3x3 rotation matrix around +Y by `angle` radians (0=+Z, +pi/2=+X)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float32,
    )


def matrix_to_quat_xyzw(rot_mats: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrices (..., 3, 3) to unit XYZW quaternions (..., 4)."""
    mats = np.asarray(rot_mats, dtype=np.float64)
    orig_shape = mats.shape[:-2]
    m = mats.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(n):
        tr = trace[i]
        r = m[i]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12)) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12)) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12)) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
        q[i] = (x, y, z, w)

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    return q.reshape(*orig_shape, 4).astype(np.float32)


def quat_xyzw_to_matrix(quats: np.ndarray) -> np.ndarray:
    """Convert XYZW quaternions (..., 4) to 3x3 rotation matrices (..., 3, 3)."""
    q = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    m = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m.astype(np.float32)


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of XYZW quaternions q1 * q2."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return (out / np.maximum(norms, 1e-8)).astype(np.float32)


def quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    """Conjugate / inverse of unit XYZW quaternion."""
    out = np.asarray(q, dtype=np.float32).copy()
    out[..., :3] *= -1.0
    return out


def quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, weight: float | np.ndarray) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between XYZW quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim < a.ndim:
        w = w[..., None]

    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    use_lerp = dot > 0.9995

    safe_sin = np.where(use_lerp, 1.0, sin_theta)
    s0 = np.where(use_lerp, 1.0 - w, np.sin((1.0 - w) * theta) / safe_sin)
    s1 = np.where(use_lerp, w, np.sin(w * theta) / safe_sin)
    res = s0 * a + s1 * b
    res = res / np.maximum(np.linalg.norm(res, axis=-1, keepdims=True), 1e-12)
    return res.astype(np.float32)


# ---------------------------------------------------------------------------
# Heading, Alignment, Kinematics, Boundary Trim, Endpoint Diff Correction
# ---------------------------------------------------------------------------


def compute_heading_from_hips(right_leg_pos: np.ndarray, left_leg_pos: np.ndarray) -> float:
    """Compute heading angle in radians from RightLeg & LeftLeg positions (Y-up, 0=+Z).

    Mirrors NVlabs/motionbricks kernels.py `_heading_from_hip_positions`:
        across = normalize((RightLeg.x - LeftLeg.x, 0, RightLeg.z - LeftLeg.z))
        forward = cross((0, 1, 0), across)
        heading = atan2(forward.x, forward.z)
    """
    r = np.asarray(right_leg_pos, dtype=np.float64)
    l = np.asarray(left_leg_pos, dtype=np.float64)
    across = np.array([r[0] - l[0], 0.0, r[2] - l[2]], dtype=np.float64)
    length = float(np.linalg.norm(across))
    if length <= 1e-6:
        return 0.0
    across /= length
    forward = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), across)
    return float(np.arctan2(forward[0], forward[2]))


def compute_guide_alignment(
    last_context_posed_joints: np.ndarray,
    heading_alignment: tuple[float, float] = (1.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid transform A = (p, R) aligning last context pose to `heading_alignment`.

    Returns:
        align_pos: (3,) float32 [hips.x, 0.0, hips.z] (keeps root Y height untouched)
        align_rot: (3, 3) float32 RotY(current_angle - desired_angle)
    """
    joints = np.asarray(last_context_posed_joints, dtype=np.float32)
    if joints.shape != (SOMA_30_NUM_JOINTS, 3):
        raise ValueError(f"Expected (30, 3) posed joints, got {joints.shape}.")
    hips = joints[SOMA_30_ROOT_IDX]
    current_angle = compute_heading_from_hips(
        joints[SOMA_30_RIGHT_LEG_IDX],
        joints[SOMA_30_LEFT_LEG_IDX],
    )
    hx, hz = float(heading_alignment[0]), float(heading_alignment[1])
    desired_angle = float(np.arctan2(hx, hz)) if (hx * hx + hz * hz) > 1e-12 else 0.0
    align_pos = np.array([hips[0], 0.0, hips[2]], dtype=np.float32)
    align_rot = rot_y_matrix(current_angle - desired_angle)
    return align_pos, align_rot


def local_to_global_rot_mats(
    local_rot_mats: np.ndarray,
    parents: list[int] = SOMA_30_JOINT_PARENTS,
) -> np.ndarray:
    """Compose local rotation matrices (..., J, 3, 3) into global rotation matrices."""
    local = np.asarray(local_rot_mats, dtype=np.float32)
    single = local.ndim == 3
    if single:
        local = local[None, ...]
    num_joints = len(parents)
    if local.shape[1:] != (num_joints, 3, 3):
        raise ValueError(f"Expected (T, {num_joints}, 3, 3), got {local.shape}.")
    global_mats = np.empty_like(local, dtype=np.float32)
    global_mats[:, 0] = local[:, 0]
    for j in range(1, num_joints):
        p = parents[j]
        global_mats[:, j] = np.matmul(global_mats[:, p], local[:, j])
    return global_mats[0] if single else global_mats


def global_to_local_rot_mats(
    global_rot_mats: np.ndarray,
    parents: list[int] = SOMA_30_JOINT_PARENTS,
) -> np.ndarray:
    """Convert global rotation matrices (..., J, 3, 3) into parent-relative local rotations."""
    glob = np.asarray(global_rot_mats, dtype=np.float32)
    single = glob.ndim == 3
    if single:
        glob = glob[None, ...]
    num_joints = len(parents)
    if glob.shape[1:] != (num_joints, 3, 3):
        raise ValueError(f"Expected (T, {num_joints}, 3, 3), got {glob.shape}.")
    local_mats = np.empty_like(glob, dtype=np.float32)
    local_mats[:, 0] = glob[:, 0]
    for j in range(1, num_joints):
        p = parents[j]
        parent_inv = np.swapaxes(glob[:, p], -1, -2)
        local_mats[:, j] = np.matmul(parent_inv, glob[:, j])
    return local_mats[0] if single else local_mats


def forward_kinematics(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    rest_local_offsets: Optional[np.ndarray] = None,
    parents: list[int] = SOMA_30_JOINT_PARENTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space posed_joints (T, J, 3) and global_rot_mats (T, J, 3, 3) via FK."""
    roots = np.asarray(root_positions, dtype=np.float32)
    locals_ = np.asarray(local_rot_mats, dtype=np.float32)
    single = roots.ndim == 1
    if single:
        roots = roots[None, :]
        locals_ = locals_[None, ...]

    num_frames = roots.shape[0]
    num_joints = len(parents)
    if roots.shape != (num_frames, 3):
        raise ValueError(f"Expected root_positions (T, 3), got {roots.shape}.")
    if locals_.shape != (num_frames, num_joints, 3, 3):
        raise ValueError(f"Expected local_rot_mats (T, {num_joints}, 3, 3), got {locals_.shape}.")

    offsets = DEFAULT_SOMA_30_LOCAL_OFFSETS if rest_local_offsets is None else np.asarray(rest_local_offsets, dtype=np.float32)
    if offsets.shape != (num_joints, 3):
        raise ValueError(f"Expected rest_local_offsets ({num_joints}, 3), got {offsets.shape}.")

    global_mats = np.empty((num_frames, num_joints, 3, 3), dtype=np.float32)
    posed_joints = np.empty((num_frames, num_joints, 3), dtype=np.float32)

    global_mats[:, 0] = locals_[:, 0]
    posed_joints[:, 0] = roots
    for j in range(1, num_joints):
        p = parents[j]
        global_mats[:, j] = np.matmul(global_mats[:, p], locals_[:, j])
        posed_joints[:, j] = posed_joints[:, p] + np.einsum("tij,j->ti", global_mats[:, p], offsets[j])

    if single:
        return posed_joints[0], global_mats[0]
    return posed_joints, global_mats


def trim_boundary_frames(
    pred_global_motion: np.ndarray,
    num_tokens: int,
    boundary_frames: int = MODEL_BOUNDARY_FRAMES,
) -> np.ndarray:
    """Slice valid interior frames from raw ONNX output [64, 366] after dropping boundary frames."""
    raw = np.asarray(pred_global_motion, dtype=np.float32)
    raw_count = min(int(num_tokens) * MODEL_POSES_PER_TOKEN, raw.shape[0])
    valid_count = max(0, raw_count - 2 * boundary_frames)
    return raw[boundary_frames : boundary_frames + valid_count]


def correct_generated_diff(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    start_root: np.ndarray,
    start_local_rots: np.ndarray,
    end_root: Optional[np.ndarray] = None,
    end_local_rots: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly fade start and optional end endpoint deltas across a generated brick.

    Exact NumPy port of NVlabs/motionbricks compute_endpoint_deltas_kernel +
    apply_endpoint_deltas_kernel + pose_utils.apply_root_endpoint_correction.
    """
    roots = np.asarray(root_positions, dtype=np.float32).copy()
    rots = np.asarray(local_rot_mats, dtype=np.float32).copy()
    num_frames = roots.shape[0]
    if num_frames < 2:
        return roots, rots

    s_root = np.asarray(start_root, dtype=np.float32)
    s_rots = np.asarray(start_local_rots, dtype=np.float32)

    quats = matrix_to_quat_xyzw(rots)  # (T, J, 4)
    start_q = matrix_to_quat_xyzw(s_rots)  # (J, 4)
    id_q = np.zeros_like(start_q)
    id_q[..., 3] = 1.0

    # Start deltas: move frame 0 onto last context pose
    start_pos_delta = s_root - roots[0]
    start_rot_delta = quat_mul_xyzw(quat_conj_xyzw(quats[0]), start_q)

    has_end_root = end_root is not None
    if has_end_root:
        e_root = np.asarray(end_root, dtype=np.float32)
        end_pos_delta = e_root - roots[-1]
    else:
        end_pos_delta = np.zeros(3, dtype=np.float32)

    has_end_rots = end_local_rots is not None
    if has_end_rots:
        e_rots = np.asarray(end_local_rots, dtype=np.float32)
        end_q = matrix_to_quat_xyzw(e_rots)
        end_rot_delta = quat_mul_xyzw(quat_conj_xyzw(quats[-1]), end_q)
    else:
        end_rot_delta = id_q

    weights = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    for t in range(num_frames):
        end_w = float(weights[t])
        start_w = 1.0 - end_w
        roots[t] = roots[t] + start_pos_delta * start_w + (end_pos_delta * end_w if has_end_root else 0.0)
        q_corr = quat_mul_xyzw(quats[t], quat_slerp_xyzw(id_q, start_rot_delta, start_w))
        if has_end_rots:
            q_corr = quat_mul_xyzw(q_corr, quat_slerp_xyzw(id_q, end_rot_delta, end_w))
        quats[t] = q_corr

    return roots.astype(np.float32), quat_xyzw_to_matrix(quats).astype(np.float32)


# ---------------------------------------------------------------------------
# SOMA-77 -> SOMA-30 Pose Projection & Canonical Pose Helpers
# ---------------------------------------------------------------------------


def _ensure_time_dim(arr: np.ndarray, expected_frame_ndim: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == expected_frame_ndim:
        return a[None, ...]
    if a.ndim == expected_frame_ndim + 1:
        return a
    raise ValueError(
        f"Unexpected array rank {a.ndim} (shape {a.shape}); expected {expected_frame_ndim} or {expected_frame_ndim + 1}."
    )


def project_soma77_to_soma30(
    motion: dict[str, np.ndarray],
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Project a Kimodo SOMA-77 motion/pose dict to canonical SOMA-30.

    Preserves exact global joint orientations for all 30 SOMA-30 joints and recomputes
    parent-relative local_rot_mats so intermediate finger chains collapse accurately.
    """
    if "global_rot_mats" in motion:
        glob77 = _ensure_time_dim(motion["global_rot_mats"], 3).astype(np.float32)
        if glob77.shape[1] != 77:
            raise ValueError(f"Expected 77 joints in global_rot_mats, got {glob77.shape[1]}.")
    elif "local_rot_mats" in motion:
        loc77 = _ensure_time_dim(motion["local_rot_mats"], 3).astype(np.float32)
        if loc77.shape[1] != 77:
            raise ValueError(f"Expected 77 joints in local_rot_mats, got {loc77.shape[1]}.")
        glob77 = local_to_global_rot_mats(loc77, SOMA_77_JOINT_PARENTS)
    else:
        raise ValueError("Pose .npz must contain 'local_rot_mats' or 'global_rot_mats'.")

    glob30 = glob77[:, SOMA_77_TO_30_INDICES, :, :].astype(np.float32)
    loc30 = global_to_local_rot_mats(glob30, SOMA_30_JOINT_PARENTS).astype(np.float32)

    if "root_positions" in motion:
        roots = _ensure_time_dim(motion["root_positions"], 1).astype(np.float32)
    elif "posed_joints" in motion:
        pj = _ensure_time_dim(motion["posed_joints"], 2).astype(np.float32)
        roots = pj[:, 0, :].astype(np.float32)
    else:
        raise ValueError("Pose .npz must contain 'root_positions' or 'posed_joints'.")

    if "posed_joints" in motion:
        pj77 = _ensure_time_dim(motion["posed_joints"], 2).astype(np.float32)
        if pj77.shape[1] == 77:
            posed30 = pj77[:, SOMA_77_TO_30_INDICES, :].astype(np.float32)
        elif pj77.shape[1] == SOMA_30_NUM_JOINTS:
            posed30 = pj77.astype(np.float32)
        else:
            posed30, glob30 = forward_kinematics(roots, loc30, rest_local_offsets)
    else:
        posed30, glob30 = forward_kinematics(roots, loc30, rest_local_offsets)

    out: dict[str, np.ndarray] = {
        "posed_joints": posed30.astype(np.float32),
        "root_positions": roots.astype(np.float32),
        "local_rot_mats": loc30.astype(np.float32),
        "global_rot_mats": glob30.astype(np.float32),
    }

    if "foot_contacts" in motion:
        fc = _ensure_time_dim(motion["foot_contacts"], 1)
        if fc.shape[1] == 6:
            fc30 = fc[:, SOMA_77_FOOT_CONTACT_TO_30_INDICES]
        elif fc.shape[1] == MODEL_FOOT_CONTACT_COUNT:
            fc30 = fc
        else:
            fc30 = np.zeros((roots.shape[0], MODEL_FOOT_CONTACT_COUNT), dtype=bool)
        out["foot_contacts"] = (fc30 > 0.5) if fc30.dtype != np.bool_ else fc30.astype(bool)
    else:
        out["foot_contacts"] = np.zeros((roots.shape[0], MODEL_FOOT_CONTACT_COUNT), dtype=bool)

    return out


def normalize_motion_npz(
    raw: dict[str, np.ndarray],
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Normalize either a SOMA-30 or Kimodo SOMA-77 .npz dict into canonical SOMA-30 arrays."""
    # Detect joint count from local_rot_mats, global_rot_mats, or posed_joints
    num_joints: Optional[int] = None
    for key, frame_ndim in (("local_rot_mats", 3), ("global_rot_mats", 3), ("posed_joints", 2)):
        if key in raw:
            arr = _ensure_time_dim(raw[key], frame_ndim)
            num_joints = int(arr.shape[1])
            break

    if num_joints is None:
        raise ValueError("Motion .npz must contain 'local_rot_mats', 'global_rot_mats', or 'posed_joints'.")

    if num_joints == 77:
        return project_soma77_to_soma30(raw, rest_local_offsets=rest_local_offsets)
    if num_joints != SOMA_30_NUM_JOINTS:
        raise ValueError(
            f"Unsupported skeleton joint count {num_joints}: expected 30 (SOMA-30) or 77 (Kimodo SOMA-77)."
        )

    if "local_rot_mats" in raw:
        loc30 = _ensure_time_dim(raw["local_rot_mats"], 3).astype(np.float32)
        glob30 = (
            _ensure_time_dim(raw["global_rot_mats"], 3).astype(np.float32)
            if "global_rot_mats" in raw
            else local_to_global_rot_mats(loc30, SOMA_30_JOINT_PARENTS)
        )
    elif "global_rot_mats" in raw:
        glob30 = _ensure_time_dim(raw["global_rot_mats"], 3).astype(np.float32)
        loc30 = global_to_local_rot_mats(glob30, SOMA_30_JOINT_PARENTS)
    else:
        raise ValueError("SOMA-30 .npz must contain 'local_rot_mats' or 'global_rot_mats'.")

    if "root_positions" in raw:
        roots = _ensure_time_dim(raw["root_positions"], 1).astype(np.float32)
    elif "posed_joints" in raw:
        pj = _ensure_time_dim(raw["posed_joints"], 2).astype(np.float32)
        roots = pj[:, 0, :].astype(np.float32)
    else:
        raise ValueError("SOMA-30 .npz must contain 'root_positions' or 'posed_joints'.")

    if "posed_joints" in raw:
        posed30 = _ensure_time_dim(raw["posed_joints"], 2).astype(np.float32)
    else:
        posed30, glob30 = forward_kinematics(roots, loc30, rest_local_offsets)

    if "foot_contacts" in raw:
        fc = _ensure_time_dim(raw["foot_contacts"], 1)
        if fc.shape[1] == 6:
            fc = fc[:, SOMA_77_FOOT_CONTACT_TO_30_INDICES]
        elif fc.shape[1] != MODEL_FOOT_CONTACT_COUNT:
            fc = np.zeros((roots.shape[0], MODEL_FOOT_CONTACT_COUNT), dtype=bool)
        fc_bool = (fc > 0.5) if fc.dtype != np.bool_ else fc.astype(bool)
    else:
        fc_bool = np.zeros((roots.shape[0], MODEL_FOOT_CONTACT_COUNT), dtype=bool)

    return {
        "posed_joints": posed30.astype(np.float32),
        "root_positions": roots.astype(np.float32),
        "local_rot_mats": loc30.astype(np.float32),
        "global_rot_mats": glob30.astype(np.float32),
        "foot_contacts": fc_bool,
    }


def extract_pose_frames(
    raw: dict[str, np.ndarray],
    frame: int = 0,
    frame_count: int = 1,
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Extract 1..4 consecutive canonical SOMA-30 pose frames (shape (K, ...)) from a 30- or 77-joint .npz.

    Clamps the end of the slice cleanly if `frame + frame_count` exceeds the clip length,
    and raises IndexError if the starting `frame` index is out of range.
    """
    if not 1 <= int(frame_count) <= MODEL_CONTEXT_SLOTS:
        raise ValueError(f"frame_count must be between 1 and {MODEL_CONTEXT_SLOTS}, got {frame_count}.")
    norm = normalize_motion_npz(raw, rest_local_offsets=rest_local_offsets)
    total_frames = int(norm["root_positions"].shape[0])
    if total_frames == 0:
        raise ValueError("Pose .npz contains zero frames.")
    idx = frame if frame >= 0 else total_frames + frame
    if idx < 0 or idx >= total_frames:
        raise IndexError(f"Frame index {frame} out of range for motion with {total_frames} frames.")
    end_idx = min(idx + int(frame_count), total_frames)
    return {k: v[idx:end_idx].copy() for k, v in norm.items()}


def extract_single_pose_frame(
    raw: dict[str, np.ndarray],
    frame: int = 0,
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Extract a single canonical SOMA-30 pose frame (shape (1, ...)) from a 30- or 77-joint .npz."""
    return extract_pose_frames(raw, frame=frame, frame_count=1, rest_local_offsets=rest_local_offsets)


def transform_pose_world(
    pose: dict[str, np.ndarray],
    position_xz: Optional[Sequence[float]] = None,
    yaw: Optional[float] = None,
    anchor_frame: int = 0,
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Rigidly place a canonical SOMA-30 pose or multi-frame pose slice in world space.

    Translates `root_positions` and `posed_joints` in XZ so `anchor_frame` lands at `position_xz`
    (preserving root Y and relative inter-frame motion), and rotates root orientation, global
    rotations, and relative joint/inter-frame positions around `+Y` by `yaw` radians CCW
    (preserving child local rotations).
    """
    norm = normalize_motion_npz(pose, rest_local_offsets=rest_local_offsets)
    num_frames = int(norm["root_positions"].shape[0])
    if num_frames == 0:
        raise ValueError("Cannot place an empty pose.")

    anchor_idx = anchor_frame if anchor_frame >= 0 else num_frames + anchor_frame
    if anchor_idx < 0 or anchor_idx >= num_frames:
        raise IndexError(f"anchor_frame {anchor_frame} out of range for {num_frames} frames.")

    roots = norm["root_positions"].copy()
    posed = norm["posed_joints"].copy()
    local_rots = norm["local_rot_mats"].copy()
    global_rots = norm["global_rot_mats"].copy()
    foot_contacts = norm["foot_contacts"].copy()

    anchor_root = roots[anchor_idx]
    anchor_xz = np.array([anchor_root[0], 0.0, anchor_root[2]], dtype=np.float32)

    if position_xz is not None:
        if len(position_xz) != 2:
            raise ValueError(f"position_xz must have 2 elements [x, z], got {len(position_xz)}.")
        target_xz = np.array([float(position_xz[0]), 0.0, float(position_xz[1])], dtype=np.float32)
    else:
        target_xz = anchor_xz.copy()

    if yaw is not None and abs(float(yaw)) > 1e-12:
        r_yaw = rot_y_matrix(float(yaw))
        rel_roots = roots - anchor_xz[None, :]
        rel_posed = posed - anchor_xz[None, None, :]
        roots = (target_xz[None, :] + np.einsum("ij,tj->ti", r_yaw, rel_roots)).astype(np.float32)
        posed = (target_xz[None, None, :] + np.einsum("ij,tkj->tki", r_yaw, rel_posed)).astype(np.float32)
        local_rots[:, 0] = np.einsum("ij,tjk->tik", r_yaw, local_rots[:, 0]).astype(np.float32)
        global_rots = np.einsum("ij,tkjl->tkil", r_yaw, global_rots).astype(np.float32)
    elif position_xz is not None:
        delta_xz = target_xz - anchor_xz
        roots = (roots + delta_xz[None, :]).astype(np.float32)
        posed = (posed + delta_xz[None, None, :]).astype(np.float32)

    return {
        "posed_joints": posed,
        "root_positions": roots,
        "local_rot_mats": local_rots,
        "global_rot_mats": global_rots,
        "foot_contacts": foot_contacts,
    }


def transform_pose_sequence_world(
    poses: Sequence[dict[str, np.ndarray]],
    position_xz: Optional[Sequence[float]] = None,
    yaw: Optional[float] = None,
    anchor_frame: int = 0,
    rest_local_offsets: Optional[np.ndarray] = None,
) -> list[dict[str, np.ndarray]]:
    """Apply `transform_pose_world` jointly across a sequence of 1-frame SOMA-30 poses."""
    if not poses:
        return []
    keys = ("posed_joints", "root_positions", "local_rot_mats", "global_rot_mats", "foot_contacts")
    normed = [normalize_motion_npz(p, rest_local_offsets=rest_local_offsets) for p in poses]
    combined = {k: np.concatenate([p[k] for p in normed], axis=0) for k in keys}
    placed = transform_pose_world(
        combined,
        position_xz=position_xz,
        yaw=yaw,
        anchor_frame=anchor_frame,
        rest_local_offsets=rest_local_offsets,
    )
    total = int(placed["root_positions"].shape[0])
    return [{k: placed[k][t : t + 1].copy() for k in keys} for t in range(total)]


def default_rest_pose(
    root_height: float = 0.99,
    rest_local_offsets: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Return a standing 1-frame SOMA-30 T-pose in standard T-pose rest frame."""
    roots = np.array([[0.0, float(root_height), 0.0]], dtype=np.float32)
    locals_ = np.broadcast_to(
        np.eye(3, dtype=np.float32),
        (1, SOMA_30_NUM_JOINTS, 3, 3),
    ).copy()
    posed, globals_ = forward_kinematics(roots, locals_, rest_local_offsets)
    return {
        "posed_joints": posed.astype(np.float32),
        "root_positions": roots.astype(np.float32),
        "local_rot_mats": locals_.astype(np.float32),
        "global_rot_mats": globals_.astype(np.float32),
        "foot_contacts": np.array([[True, True, True, True]], dtype=bool),
    }

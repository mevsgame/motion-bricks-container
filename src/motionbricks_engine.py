"""Pure-NumPy + ONNX Runtime inference engine for NVIDIA MotionBricks (SOMA-30).

Implements the exact 7-input / 2-output ONNX contract of mmm_v6_soma_{fp32,fp16}.onnx:
  Inputs:
    - global_root_values       [N, 8, 5]   float32
    - has_global_root_values   [N, 8]      int32
    - local_root_values        [N, 8, 4]   float32
    - has_local_root_values    [N, 8]      int32
    - local_poses              [N, 8, 267] float32
    - has_local_poses          [N, 8]      int32
    - allowed_pred_num_tokens  [N, 11]     int32
  Outputs:
    - pred_global_motions      [N, 64, 366] float32
    - pred_num_tokens          [N]          int32

Supports both single-brick (18-58 frames) and multi-brick chaining (up to 450 frames)
for `pose_inbetweening` (context -> target) and `pose_continuation` (context only).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from soma_skeleton import (
    DEFAULT_SOMA_30_LOCAL_OFFSETS,
    MODEL_BOUNDARY_FRAMES,
    MODEL_CONTEXT_SLOTS,
    MODEL_FOOT_CONTACT_COUNT,
    MODEL_MAX_TOKEN_COUNT,
    MODEL_MAX_VALID_FRAMES,
    MODEL_MIN_TOKEN_COUNT,
    MODEL_MIN_VALID_FRAMES,
    MODEL_POSES_PER_TOKEN,
    MODEL_TARGET_SLOTS,
    MODEL_TOTAL_SLOTS,
    SOMA_30_FPS,
    SOMA_30_JOINT_PARENTS,
    SOMA_30_LEFT_LEG_IDX,
    SOMA_30_NUM_JOINTS,
    SOMA_30_RIGHT_LEG_IDX,
    SomaRigOffsets,
    compute_guide_alignment,
    compute_heading_from_hips,
    cont6d_to_matrix,
    correct_generated_diff,
    default_rest_pose,
    forward_kinematics,
    global_to_local_rot_mats,
    load_rest_local_offsets,
    matrix_to_cont6d,
    matrix_to_quat_xyzw,
    normalize_motion_npz,
    quat_slerp_xyzw,
    quat_xyzw_to_matrix,
    transform_pose_sequence_world,
    transform_pose_world,
    trim_boundary_frames,
)

MAX_CHAINED_FRAMES: int = 450
DEFAULT_ALLOWED_TOKEN_COUNTS: tuple[int, ...] = tuple(range(8, 15))  # 8..14 tokens (26..50 frames)

AVAILABLE_MODELS: list[str] = [
    "motionbricks-soma-rp-v1",
    "motionbricks-soma-rp-v1-fp32",
    "motionbricks-soma-rp-v1-fp16",
]

# Limb chains for optional analytic 2-bone IK pinning: (root_joint, mid_joint, end_joint)
_IK_LIMB_CHAINS: dict[str, tuple[int, int, int]] = {
    "left_foot": (22, 23, 24),   # LeftLeg -> LeftShin -> LeftFoot
    "right_foot": (26, 27, 28),  # RightLeg -> RightShin -> RightFoot
    "left_hand": (11, 12, 13),   # LeftArm -> LeftForeArm -> LeftHand
    "right_hand": (17, 18, 19),  # RightArm -> RightForeArm -> RightHand
}
_IK_MASK_ORDER: tuple[str, ...] = ("left_foot", "right_foot", "left_hand", "right_hand")


class OnnxSessionLike(Protocol):
    """Minimal protocol satisfied by onnxruntime.InferenceSession and test mocks."""

    def run(self, output_names: Optional[Sequence[str]], input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        ...

    def get_providers(self) -> list[str]:
        ...


@dataclass(frozen=True)
class EngineHardwareInfo:
    device: str
    backend: str
    gpu: str
    providers: list[str]
    vram_allocated_mb: float = 0.0
    vram_total_mb: float = 0.0


@dataclass
class MotionWaypoint:
    """Target waypoint for multi-brick chaining in MotionBricksEngine.generate."""

    frame: Optional[int] = None
    poses: list[dict[str, np.ndarray]] = field(default_factory=list)
    position_xz: Optional[tuple[float, float]] = None
    yaw: Optional[float] = None
    condition_global_root: bool = True
    condition_local_root: bool = True
    condition_local_poses: bool = True
    ik_pin_mask: Any = None


def _detect_cuda_vram() -> tuple[float, float, str]:
    """Query NVIDIA GPU name/memory via nvidia-smi if available (no PyTorch needed)."""
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            line = out.splitlines()[0]
            name, used, total = [part.strip() for part in line.split(",")[:3]]
            return float(used), float(total), name
    except Exception:
        pass
    return 0.0, 0.0, "CUDA GPU"


def _select_ort_providers(requested_backend: str) -> tuple[list[Any], EngineHardwareInfo]:
    """Select ONNX Runtime execution providers with clean GPU -> CPU fallback."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    backend = requested_backend.lower()
    use_trt = (os.environ.get("MOTIONBRICKS_USE_TRT") or "0").lower() in ("1", "true", "yes")
    trt_cache = Path(os.environ.get("MOTIONBRICKS_TRT_CACHE_DIR") or "/data/trt_cache")
    ov_cache = Path(os.environ.get("MOTIONBRICKS_OV_CACHE_DIR") or "/data/ov_cache")

    providers: list[Any] = []
    if backend in ("cuda", "tensorrt"):
        if use_trt and "TensorrtExecutionProvider" in available:
            trt_cache.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(trt_cache),
                        "trt_fp16_enable": (os.environ.get("MOTIONBRICKS_PRECISION") or "fp32").lower() == "fp16",
                    },
                )
            )
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        used_mb, total_mb, gpu_name = _detect_cuda_vram()
        if "TensorrtExecutionProvider" in available and use_trt:
            hw = EngineHardwareInfo("cuda:0", "tensorrt", gpu_name, ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"], used_mb, total_mb)
        elif "CUDAExecutionProvider" in available:
            hw = EngineHardwareInfo("cuda:0", "cuda", gpu_name, ["CUDAExecutionProvider", "CPUExecutionProvider"], used_mb, total_mb)
        else:
            hw = EngineHardwareInfo("cpu", "cpu", "CPU", ["CPUExecutionProvider"])
        return providers, hw

    if backend in ("xpu", "openvino"):
        has_dri = Path("/dev/dri/renderD128").exists()
        if "OpenVINOExecutionProvider" in available and has_dri:
            ov_cache.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "OpenVINOExecutionProvider",
                    {
                        "device_type": "GPU",
                        "cache_dir": str(ov_cache),
                    },
                )
            )
            providers.append("CPUExecutionProvider")
            return providers, EngineHardwareInfo(
                device="xpu:0",
                backend="xpu",
                gpu="Intel XPU (OpenVINO GPU)",
                providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            )
        if "OpenVINOExecutionProvider" in available:
            ov_cache.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "OpenVINOExecutionProvider",
                    {
                        "device_type": "CPU",
                        "cache_dir": str(ov_cache),
                    },
                )
            )
            providers.append("CPUExecutionProvider")
            return providers, EngineHardwareInfo(
                device="cpu",
                backend="onnx",
                gpu="CPU (OpenVINO)",
                providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            )

    return ["CPUExecutionProvider"], EngineHardwareInfo(
        device="cpu",
        backend="cpu",
        gpu="CPU",
        providers=["CPUExecutionProvider"],
    )


_CANONICAL_POSE_KEYS: tuple[str, ...] = (
    "posed_joints",
    "root_positions",
    "local_rot_mats",
    "global_rot_mats",
    "foot_contacts",
)


def _expand_pose_frames(
    poses: Sequence[dict[str, np.ndarray]],
    rest_local_offsets: Optional[np.ndarray] = None,
) -> list[dict[str, np.ndarray]]:
    """Normalize and expand any K-frame pose dicts into sequential single-frame SOMA-30 dicts."""
    expanded: list[dict[str, np.ndarray]] = []
    for p in poses:
        norm = normalize_motion_npz(p, rest_local_offsets=rest_local_offsets)
        num_frames = int(norm["root_positions"].shape[0])
        for t in range(num_frames):
            expanded.append({k: norm[k][t : t + 1].copy() for k in _CANONICAL_POSE_KEYS})
    return expanded


def _parse_placement_dict(
    placement: Optional[dict[str, Any]],
    label: str = "placement",
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    """Extract validated (position_xz, yaw) from a placement dict."""
    if placement is None:
        return None, None
    if not isinstance(placement, dict):
        raise ValueError(f"{label} must be an object with optional 'position_xz' and 'yaw'.")

    pos_raw = placement.get("position_xz")
    pos_xz: Optional[tuple[float, float]] = None
    if pos_raw is not None:
        if (
            not isinstance(pos_raw, (list, tuple))
            or len(pos_raw) != 2
            or any(isinstance(v, bool) for v in pos_raw)
        ):
            raise ValueError(f"{label}.position_xz must be a 2-element [x, z] list of numbers.")
        x, z = float(pos_raw[0]), float(pos_raw[1])
        if not (math.isfinite(x) and math.isfinite(z)):
            raise ValueError(f"{label}.position_xz values must be finite numbers.")
        pos_xz = (x, z)

    yaw_raw = placement.get("yaw")
    yaw: Optional[float] = None
    if yaw_raw is not None:
        if isinstance(yaw_raw, bool):
            raise ValueError(f"{label}.yaw must be a number in radians.")
        yaw = float(yaw_raw)
        if not math.isfinite(yaw):
            raise ValueError(f"{label}.yaw must be a finite number.")

    return pos_xz, yaw


def _synthesize_placed_target(
    ref_pose: dict[str, np.ndarray],
    position_xz: Optional[tuple[float, float]],
    yaw: Optional[float],
    rest_local_offsets: np.ndarray,
) -> dict[str, np.ndarray]:
    """Synthesize a 1-frame placed target pose for root-only steering.

    When `yaw` is specified, starts from a neutral standing rest pose at `ref_pose`'s root height
    so the resulting target heading in `global_root_values` equals `yaw` radians CCW from +Z.
    When `yaw` is None, shifts `ref_pose` in XZ while preserving its heading and root height.
    """
    root_y = float(ref_pose["root_positions"][0, 1])
    if yaw is not None:
        base = default_rest_pose(root_height=root_y, rest_local_offsets=rest_local_offsets)
    else:
        base = {k: ref_pose[k][0:1].copy() for k in _CANONICAL_POSE_KEYS}
    return transform_pose_world(
        base,
        position_xz=position_xz,
        yaw=yaw,
        anchor_frame=0,
        rest_local_offsets=rest_local_offsets,
    )


def _pad_pose_sequence(poses: Sequence[dict[str, np.ndarray]], target_count: int = 4) -> dict[str, np.ndarray]:
    """Pad 1..4 single-frame SOMA-30 poses to exactly `target_count` frames by repeating the last."""
    if not poses:
        raise ValueError("Pose sequence must contain at least 1 pose.")
    frames = [normalize_motion_npz(p) for p in poses]
    # Take first frame from each supplied pose dict
    single_frames = [{k: v[0:1] for k, v in f.items()} for f in frames]
    while len(single_frames) < target_count:
        single_frames.append({k: v.copy() for k, v in single_frames[-1].items()})
    single_frames = single_frames[:target_count]
    return {
        k: np.concatenate([f[k] for f in single_frames], axis=0)
        for k in _CANONICAL_POSE_KEYS
    }


def _interpolate_pose(
    start_pose: dict[str, np.ndarray],
    end_pose: dict[str, np.ndarray],
    alpha: float,
    rest_local_offsets: np.ndarray,
) -> dict[str, np.ndarray]:
    """Interpolate a single waypoint SOMA-30 pose between start_pose (0) and end_pose (1)."""
    a = float(np.clip(alpha, 0.0, 1.0))
    s_root = start_pose["root_positions"][0]
    e_root = end_pose["root_positions"][0]
    root = ((1.0 - a) * s_root + a * e_root).astype(np.float32)

    s_q = matrix_to_quat_xyzw(start_pose["local_rot_mats"][0])
    e_q = matrix_to_quat_xyzw(end_pose["local_rot_mats"][0])
    q_mid = quat_slerp_xyzw(s_q, e_q, a)
    loc = quat_xyzw_to_matrix(q_mid).astype(np.float32)

    posed, glob = forward_kinematics(root, loc, rest_local_offsets)
    fc = start_pose["foot_contacts"][0] if a < 0.5 else end_pose["foot_contacts"][0]
    return {
        "posed_joints": posed[None, ...].astype(np.float32),
        "root_positions": root[None, ...].astype(np.float32),
        "local_rot_mats": loc[None, ...].astype(np.float32),
        "global_rot_mats": glob[None, ...].astype(np.float32),
        "foot_contacts": fc[None, ...].astype(bool),
    }


def _rodrigues_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 rotation matrix rotating by `angle` radians around unit `axis`."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-8 or abs(angle) < 1e-8:
        return np.eye(3, dtype=np.float32)
    u = ax / norm
    c = math.cos(angle)
    s = math.sin(angle)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    r = np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)
    return r.astype(np.float32)


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation mapping direction v_from onto v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float32)
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        return _rodrigues_matrix(axis, math.pi)
    axis = np.cross(a, b)
    angle = math.acos(dot)
    return _rodrigues_matrix(axis, angle)


def _apply_ik_pins(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    rest_local_offsets: np.ndarray,
    pin_limbs: Sequence[str],
    target_positions: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lightweight analytic 2-bone limb IK pin adjustment at endpoint frames."""
    if not pin_limbs or not target_positions:
        posed, glob = forward_kinematics(root_positions, local_rot_mats, rest_local_offsets)
        return posed, glob, local_rot_mats

    locals_out = local_rot_mats.copy()
    posed, glob = forward_kinematics(root_positions, locals_out, rest_local_offsets)
    num_frames = locals_out.shape[0]
    fade_len = min(6, num_frames)

    for limb in pin_limbs:
        if limb not in _IK_LIMB_CHAINS or limb not in target_positions:
            continue
        j_root, j_mid, j_end = _IK_LIMB_CHAINS[limb]
        p_root = SOMA_30_JOINT_PARENTS[j_root]
        goal = np.asarray(target_positions[limb], dtype=np.float32)

        for offset in range(fade_len):
            t = num_frames - 1 - offset
            blend = 1.0 - (offset / float(max(fade_len, 1)))
            pos_root = posed[t, j_root]
            pos_mid = posed[t, j_mid]
            pos_end = posed[t, j_end]
            desired_end = (1.0 - blend) * pos_end + blend * goal

            len_upper = float(np.linalg.norm(pos_mid - pos_root))
            len_lower = float(np.linalg.norm(pos_end - pos_mid))
            to_target = desired_end - pos_root
            dist = float(np.clip(np.linalg.norm(to_target), abs(len_upper - len_lower) + 1e-4, len_upper + len_lower - 1e-4))
            if dist < 1e-5 or len_upper < 1e-5 or len_lower < 1e-5:
                continue

            # Bend mid-joint to achieve target reach distance via law of cosines
            cur_v1 = pos_mid - pos_root
            cur_v2 = pos_end - pos_mid
            cur_cos = float(np.clip(np.dot(-cur_v1, cur_v2) / (len_upper * len_lower), -1.0, 1.0))
            des_cos = float(np.clip((len_upper**2 + len_lower**2 - dist**2) / (2.0 * len_upper * len_lower), -1.0, 1.0))
            bend_delta = math.acos(des_cos) - math.acos(cur_cos)
            bend_axis = np.cross(cur_v1, cur_v2)
            if float(np.linalg.norm(bend_axis)) > 1e-6:
                r_mid_delta = _rodrigues_matrix(bend_axis, bend_delta)
                # Apply in mid-joint local frame
                r_mid_world = glob[t, j_mid]
                r_mid_new_world = r_mid_delta @ r_mid_world
                locals_out[t, j_mid] = (glob[t, j_root].T @ r_mid_new_world).astype(np.float32)

                # Aim root-to-end vector onto desired target direction
                new_end_vec = cur_v1 + (r_mid_delta @ cur_v2)
                r_aim = _rotation_between_vectors(new_end_vec, to_target)
                r_root_new_world = r_aim @ glob[t, j_root]
                locals_out[t, j_root] = (glob[t, p_root].T @ r_root_new_world).astype(np.float32)

    posed, glob = forward_kinematics(root_positions, locals_out, rest_local_offsets)
    return posed, glob, locals_out


def _parse_ik_pin_mask(ik_pin_mask: Any) -> list[str]:
    """Accept bool list [L_foot, R_foot, L_hand, R_hand], int bitmask, dict, or limb name list."""
    if ik_pin_mask is None:
        return []
    if isinstance(ik_pin_mask, int):
        return [name for idx, name in enumerate(_IK_MASK_ORDER) if (ik_pin_mask >> idx) & 1]
    if isinstance(ik_pin_mask, dict):
        return [k for k, v in ik_pin_mask.items() if v and k in _IK_LIMB_CHAINS]
    if isinstance(ik_pin_mask, (list, tuple)):
        if len(ik_pin_mask) == 4 and all(isinstance(x, (bool, int)) for x in ik_pin_mask):
            return [name for name, flag in zip(_IK_MASK_ORDER, ik_pin_mask) if bool(flag)]
        return [str(x) for x in ik_pin_mask if str(x) in _IK_LIMB_CHAINS]
    raise ValueError(f"Unsupported ik_pin_mask value: {ik_pin_mask!r}")


class MotionBricksEngine:
    """Pure-NumPy + ONNX Runtime engine for MotionBricks SOMA-30 motion generation."""

    def __init__(
        self,
        session: OnnxSessionLike,
        model_id: str = "motionbricks-soma-rp-v1",
        rig_offsets: Optional[SomaRigOffsets] = None,
        rest_local_offsets: Optional[np.ndarray] = None,
        hardware: Optional[EngineHardwareInfo] = None,
        onnx_uses_capture_tpose: bool = True,
    ) -> None:
        self.session = session
        self.model_id = model_id
        self.rig_offsets = rig_offsets if rig_offsets is not None else SomaRigOffsets.identity()
        self.rest_local_offsets = (
            DEFAULT_SOMA_30_LOCAL_OFFSETS.copy()
            if rest_local_offsets is None
            else np.asarray(rest_local_offsets, dtype=np.float32)
        )
        self.hardware = hardware or EngineHardwareInfo(
            device="cpu",
            backend="onnx",
            gpu="CPU",
            providers=list(session.get_providers()),
        )
        self.onnx_uses_capture_tpose = onnx_uses_capture_tpose

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        precision: str = "fp32",
        backend: str = "cpu",
        model_id: Optional[str] = None,
        auto_download: bool = True,
    ) -> "MotionBricksEngine":
        import onnxruntime as ort
        from model_downloader import ensure_soma_models, resolve_model_paths

        prec = precision.lower()
        if prec not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported precision '{precision}'. Expected 'fp32' or 'fp16'.")

        if auto_download:
            paths = ensure_soma_models(model_dir=model_dir, precision=prec)
        else:
            paths = resolve_model_paths(model_dir=model_dir, precision=prec)
            if not paths["onnx"].is_file():
                raise FileNotFoundError(
                    f"ONNX model not found at {paths['onnx']}. Run download-models first."
                )

        providers, hw = _select_ort_providers(backend)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            session = ort.InferenceSession(
                str(paths["onnx"]),
                sess_options=sess_options,
                providers=providers,
            )
        except Exception as exc:
            # Graceful fallback to CPU if GPU/OpenVINO/TRT EP fails to initialize
            if providers != ["CPUExecutionProvider"]:
                print(
                    f"[motionbricks] Provider init failed ({exc}); falling back to CPUExecutionProvider.",
                    flush=True,
                )
                session = ort.InferenceSession(
                    str(paths["onnx"]),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                hw = EngineHardwareInfo("cpu", "cpu", "CPU", ["CPUExecutionProvider"])
            else:
                raise

        active_providers = list(session.get_providers())
        if "TensorrtExecutionProvider" in active_providers:
            hw = EngineHardwareInfo(hw.device, "tensorrt", hw.gpu, active_providers, hw.vram_allocated_mb, hw.vram_total_mb)
        elif "CUDAExecutionProvider" in active_providers:
            hw = EngineHardwareInfo("cuda:0", "cuda", hw.gpu, active_providers, hw.vram_allocated_mb, hw.vram_total_mb)
        elif "OpenVINOExecutionProvider" in active_providers and hw.device.startswith("xpu"):
            hw = EngineHardwareInfo("xpu:0", "xpu", hw.gpu, active_providers, 0.0, 0.0)
        else:
            hw = EngineHardwareInfo("cpu", "cpu", "CPU", active_providers, 0.0, 0.0)

        rig_offsets = SomaRigOffsets.from_npz(paths["rig_npz"])
        rest_offsets = load_rest_local_offsets(paths["joints_npy"])
        resolved_model = model_id or f"motionbricks-soma-rp-v1-{prec}"
        return cls(
            session=session,
            model_id=resolved_model,
            rig_offsets=rig_offsets,
            rest_local_offsets=rest_offsets,
            hardware=hw,
            onnx_uses_capture_tpose=not rig_offsets.is_identity,
        )

    def encode_onnx_inputs(
        self,
        context_poses: Sequence[dict[str, np.ndarray]],
        target_poses: Sequence[dict[str, np.ndarray]],
        heading_alignment: tuple[float, float] = (1.0, 0.0),
        allowed_token_counts: Sequence[int] = DEFAULT_ALLOWED_TOKEN_COUNTS,
        condition_global_root: bool = True,
        condition_local_root: bool = True,
        condition_local_poses: bool = True,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, np.ndarray], Optional[dict[str, np.ndarray]]]:
        """Encode context (1..4) and target (0..4) SOMA-30 poses into the 7 ONNX input tensors."""
        ctx_frames = _expand_pose_frames(context_poses, self.rest_local_offsets)
        tgt_frames = _expand_pose_frames(target_poses, self.rest_local_offsets)
        if not 1 <= len(ctx_frames) <= MODEL_CONTEXT_SLOTS:
            raise ValueError(f"Expected 1 to {MODEL_CONTEXT_SLOTS} context pose frames, got {len(ctx_frames)}.")
        if len(tgt_frames) > MODEL_TARGET_SLOTS:
            raise ValueError(f"Expected 0 to {MODEL_TARGET_SLOTS} target pose frames, got {len(tgt_frames)}.")

        ctx_padded = _pad_pose_sequence(ctx_frames, MODEL_CONTEXT_SLOTS)
        num_target = len(tgt_frames)
        if num_target > 0:
            tgt_padded = _pad_pose_sequence(tgt_frames, MODEL_TARGET_SLOTS)
        else:
            # Dummy copy of last context pose for finite math; masked out via has_* = 0
            last_ctx = {k: ctx_padded[k][3:4] for k in ctx_padded}
            tgt_padded = _pad_pose_sequence([last_ctx], MODEL_TARGET_SLOTS)

        world_posed = np.concatenate([ctx_padded["posed_joints"], tgt_padded["posed_joints"]], axis=0)  # (8, 30, 3)
        world_glob = np.concatenate([ctx_padded["global_rot_mats"], tgt_padded["global_rot_mats"]], axis=0)  # (8, 30, 3, 3)

        align_pos, align_rot = compute_guide_alignment(world_posed[MODEL_CONTEXT_SLOTS - 1], heading_alignment)
        align_rot_inv = align_rot.T  # (3, 3)

        # Align positions & global rotations into model space
        p_aligned = np.einsum("ij,ftj->fti", align_rot_inv, world_posed - align_pos[None, None, :]).astype(np.float32)
        r_aligned_std = np.einsum("ij,ftjk->ftik", align_rot_inv, world_glob).astype(np.float32)
        if self.onnx_uses_capture_tpose:
            r_aligned_in = self.rig_offsets.standard_to_capture_global_mats(r_aligned_std)
        else:
            r_aligned_in = r_aligned_std

        global_root_values = np.zeros((1, MODEL_TOTAL_SLOTS, 5), dtype=np.float32)
        local_root_values = np.zeros((1, MODEL_TOTAL_SLOTS, 4), dtype=np.float32)
        local_poses = np.zeros((1, MODEL_TOTAL_SLOTS, (SOMA_30_NUM_JOINTS - 1) * 3 + SOMA_30_NUM_JOINTS * 6), dtype=np.float32)

        final_frame = MODEL_TOTAL_SLOTS - 1
        for f in range(MODEL_TOTAL_SLOTS):
            next_f = f if f == (MODEL_CONTEXT_SLOTS - 1) else min(f + 1, final_frame)

            curr_hips = p_aligned[f, 0]
            next_hips = p_aligned[next_f, 0]

            curr_h = compute_heading_from_hips(p_aligned[f, SOMA_30_RIGHT_LEG_IDX], p_aligned[f, SOMA_30_LEFT_LEG_IDX])
            next_h = compute_heading_from_hips(p_aligned[next_f, SOMA_30_RIGHT_LEG_IDX], p_aligned[next_f, SOMA_30_LEFT_LEG_IDX])
            dh = float(np.arctan2(np.sin(next_h - curr_h), np.cos(next_h - curr_h)))

            global_root_values[0, f, 0] = curr_hips[0]
            global_root_values[0, f, 1] = curr_hips[1]
            global_root_values[0, f, 2] = curr_hips[2]
            global_root_values[0, f, 3] = float(np.cos(curr_h))
            global_root_values[0, f, 4] = float(np.sin(curr_h))

            local_root_values[0, f, 0] = dh * SOMA_30_FPS
            local_root_values[0, f, 1] = (next_hips[0] - curr_hips[0]) * SOMA_30_FPS
            local_root_values[0, f, 2] = (next_hips[2] - curr_hips[2]) * SOMA_30_FPS
            local_root_values[0, f, 3] = curr_hips[1]

            root_ground = np.array([curr_hips[0], 0.0, curr_hips[2]], dtype=np.float32)
            centered_children = p_aligned[f, 1:] - root_ground[None, :]  # (29, 3)
            local_poses[0, f, :87] = centered_children.reshape(87)
            local_poses[0, f, 87:267] = matrix_to_cont6d(r_aligned_in[f]).reshape(180)

        has_global_root_values = np.zeros((1, MODEL_TOTAL_SLOTS), dtype=np.int32)
        has_local_root_values = np.zeros((1, MODEL_TOTAL_SLOTS), dtype=np.int32)
        has_local_poses = np.zeros((1, MODEL_TOTAL_SLOTS), dtype=np.int32)
        for idx in range(MODEL_TOTAL_SLOTS):
            if idx < MODEL_CONTEXT_SLOTS:
                has_global_root_values[0, idx] = 1
                has_local_poses[0, idx] = 1
                has_local_root_values[0, idx] = 0 if idx == (MODEL_CONTEXT_SLOTS - 1) else 1
            elif idx < (MODEL_CONTEXT_SLOTS + num_target):
                has_global_root_values[0, idx] = 1 if condition_global_root else 0
                has_local_poses[0, idx] = 1 if condition_local_poses else 0
                if idx == (MODEL_CONTEXT_SLOTS + num_target - 1):
                    has_local_root_values[0, idx] = 0
                else:
                    has_local_root_values[0, idx] = 1 if condition_local_root else 0

        allowed_mask = np.zeros((1, MODEL_MAX_TOKEN_COUNT - MODEL_MIN_TOKEN_COUNT + 1), dtype=np.int32)
        for tc in allowed_token_counts:
            t_int = int(tc)
            if MODEL_MIN_TOKEN_COUNT <= t_int <= MODEL_MAX_TOKEN_COUNT:
                allowed_mask[0, t_int - MODEL_MIN_TOKEN_COUNT] = 1
        if int(allowed_mask.sum()) == 0:
            raise ValueError(
                f"allowed_token_counts must contain at least one integer in [{MODEL_MIN_TOKEN_COUNT}, {MODEL_MAX_TOKEN_COUNT}]."
            )

        feed = {
            "global_root_values": global_root_values,
            "has_global_root_values": has_global_root_values,
            "local_root_values": local_root_values,
            "has_local_root_values": has_local_root_values,
            "local_poses": local_poses,
            "has_local_poses": has_local_poses,
            "allowed_pred_num_tokens": allowed_mask,
        }
        last_ctx_pose = {k: ctx_padded[k][3:4] for k in ctx_padded}
        first_tgt_pose = {k: tgt_padded[k][0:1] for k in tgt_padded} if num_target > 0 else None
        return feed, align_pos, align_rot, last_ctx_pose, first_tgt_pose

    def decode_onnx_outputs(
        self,
        pred_global_motions: np.ndarray,
        pred_num_tokens: np.ndarray,
        align_pos: np.ndarray,
        align_rot: np.ndarray,
        last_context_pose: dict[str, np.ndarray],
        first_target_pose: Optional[dict[str, np.ndarray]] = None,
        post_processing: bool = True,
        target_frame_count: Optional[int] = None,
        ik_pin_limbs: Sequence[str] = (),
        condition_global_root: bool = True,
        condition_local_poses: bool = True,
    ) -> dict[str, np.ndarray]:
        """Decode ONNX [1, 64, 366] + [1] outputs into canonical SOMA-30 arrays."""
        num_tokens = int(np.asarray(pred_num_tokens).reshape(-1)[0])
        if num_tokens < MODEL_MIN_TOKEN_COUNT or num_tokens > MODEL_MAX_TOKEN_COUNT:
            num_tokens = int(np.clip(num_tokens, MODEL_MIN_TOKEN_COUNT, MODEL_MAX_TOKEN_COUNT))

        trimmed = trim_boundary_frames(pred_global_motions[0], num_tokens, MODEL_BOUNDARY_FRAMES)
        if trimmed.shape[0] == 0:
            raise RuntimeError("ONNX model returned zero valid frames after boundary trimming.")

        if target_frame_count is not None and 1 <= target_frame_count < trimmed.shape[0]:
            trimmed = trimmed[:target_frame_count]

        num_frames = trimmed.shape[0]
        pred_hips_aligned = trimmed[:, 0:3]  # (T, 3)
        # Layout: [0:5] global root, [5:92] 29 child positions, [92:272] 30 global 6D rots,
        # [272:362] 30 velocities, [362:366] 4 foot contacts
        pred_rot6d = trimmed[:, 92:272].reshape(num_frames, SOMA_30_NUM_JOINTS, 6)
        pred_glob_cap = cont6d_to_matrix(pred_rot6d)  # (T, 30, 3, 3)
        if self.onnx_uses_capture_tpose:
            pred_glob_std = self.rig_offsets.capture_to_standard_global_mats(pred_glob_cap)
        else:
            pred_glob_std = pred_glob_cap

        # Restore world space placement via alignment A = (align_pos, align_rot)
        root_positions = (
            align_pos[None, :] + np.einsum("ij,tj->ti", align_rot, pred_hips_aligned)
        ).astype(np.float32)

        local_rot_mats = global_to_local_rot_mats(pred_glob_std, SOMA_30_JOINT_PARENTS)
        local_rot_mats[:, 0] = np.einsum("ij,tjk->tik", align_rot, pred_glob_std[:, 0]).astype(np.float32)

        foot_contacts_raw = np.clip(trimmed[:, 362:366], 0.0, 1.0)
        foot_contacts = (foot_contacts_raw >= 0.5).astype(bool)

        if post_processing:
            end_root = (
                first_target_pose["root_positions"][0]
                if (first_target_pose is not None and condition_global_root)
                else None
            )
            end_local = (
                first_target_pose["local_rot_mats"][0]
                if (first_target_pose is not None and condition_local_poses)
                else None
            )
            root_positions, local_rot_mats = correct_generated_diff(
                root_positions=root_positions,
                local_rot_mats=local_rot_mats,
                start_root=last_context_pose["root_positions"][0],
                start_local_rots=last_context_pose["local_rot_mats"][0],
                end_root=end_root,
                end_local_rots=end_local,
            )

        if ik_pin_limbs and first_target_pose is not None:
            target_ee = {
                limb: first_target_pose["posed_joints"][0, _IK_LIMB_CHAINS[limb][2]]
                for limb in ik_pin_limbs
                if limb in _IK_LIMB_CHAINS
            }
            posed_joints, global_rot_mats, local_rot_mats = _apply_ik_pins(
                root_positions=root_positions,
                local_rot_mats=local_rot_mats,
                rest_local_offsets=self.rest_local_offsets,
                pin_limbs=ik_pin_limbs,
                target_positions=target_ee,
            )
        else:
            posed_joints, global_rot_mats = forward_kinematics(
                root_positions, local_rot_mats, self.rest_local_offsets
            )

        return {
            "posed_joints": posed_joints.astype(np.float32),
            "root_positions": root_positions.astype(np.float32),
            "local_rot_mats": local_rot_mats.astype(np.float32),
            "global_rot_mats": global_rot_mats.astype(np.float32),
            "foot_contacts": foot_contacts.astype(bool),
        }

    def run_single_brick(
        self,
        context_poses: Sequence[dict[str, np.ndarray]],
        target_poses: Sequence[dict[str, np.ndarray]],
        heading_alignment: tuple[float, float] = (1.0, 0.0),
        allowed_token_counts: Sequence[int] = DEFAULT_ALLOWED_TOKEN_COUNTS,
        post_processing: bool = True,
        target_frame_count: Optional[int] = None,
        ik_pin_limbs: Sequence[str] = (),
        condition_global_root: bool = True,
        condition_local_root: bool = True,
        condition_local_poses: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run one forward pass of the ONNX graph and decode into canonical SOMA-30 output."""
        feed, align_pos, align_rot, last_ctx, first_tgt = self.encode_onnx_inputs(
            context_poses=context_poses,
            target_poses=target_poses,
            heading_alignment=heading_alignment,
            allowed_token_counts=allowed_token_counts,
            condition_global_root=condition_global_root,
            condition_local_root=condition_local_root,
            condition_local_poses=condition_local_poses,
        )
        outputs = self.session.run(["pred_global_motions", "pred_num_tokens"], feed)
        pred_global_motions, pred_num_tokens = outputs[0], outputs[1]
        return self.decode_onnx_outputs(
            pred_global_motions=pred_global_motions,
            pred_num_tokens=pred_num_tokens,
            align_pos=align_pos,
            align_rot=align_rot,
            last_context_pose=last_ctx,
            first_target_pose=first_tgt,
            post_processing=post_processing,
            target_frame_count=target_frame_count,
            ik_pin_limbs=ik_pin_limbs,
            condition_global_root=condition_global_root,
            condition_local_poses=condition_local_poses,
        )

    @staticmethod
    def _token_count_for_frames(desired_frames: int) -> int:
        tokens = math.ceil((desired_frames + 2 * MODEL_BOUNDARY_FRAMES) / MODEL_POSES_PER_TOKEN)
        return int(np.clip(tokens, MODEL_MIN_TOKEN_COUNT, MODEL_MAX_TOKEN_COUNT))

    @staticmethod
    def _resolve_waypoint_frames(
        waypoints: Sequence[MotionWaypoint],
        num_frames: int,
        has_final_target: bool,
    ) -> list[tuple[int, MotionWaypoint]]:
        """Assign missing frames and validate sorted, unique waypoint frame indices in [1, num_frames]."""
        count = len(waypoints)
        frames: list[Optional[int]] = [wp.frame for wp in waypoints]

        # Fill any missing waypoint frames by linear interpolation between known neighbors
        if any(f is None for f in frames):
            # Build list of (index, frame) anchors; virtual left anchor (-1, 0), virtual right anchor
            right_idx = count if has_final_target else (count - 1)
            anchors: list[tuple[int, int]] = [(-1, 0)]
            for idx, f in enumerate(frames):
                if f is not None:
                    anchors.append((idx, int(f)))
            if frames[-1] is None:
                anchors.append((right_idx, num_frames))
            elif has_final_target:
                anchors.append((count, num_frames))

            for a_i in range(len(anchors) - 1):
                i0, f0 = anchors[a_i]
                i1, f1 = anchors[a_i + 1]
                gap = i1 - i0
                if gap <= 1:
                    continue
                for step in range(1, gap):
                    idx = i0 + step
                    if 0 <= idx < count and frames[idx] is None:
                        frames[idx] = int(round(f0 + (f1 - f0) * (step / float(gap))))
            if frames[-1] is None:
                frames[-1] = num_frames

        resolved: list[tuple[int, MotionWaypoint]] = []
        for idx, (f, wp) in enumerate(zip(frames, waypoints)):
            assert f is not None
            f_int = int(f)
            if not 1 <= f_int <= num_frames:
                raise ValueError(
                    f"Waypoint {idx} frame={f_int} is outside valid range [1, {num_frames}]."
                )
            resolved.append((f_int, wp))

        resolved.sort(key=lambda pair: pair[0])
        for i in range(1, len(resolved)):
            if resolved[i][0] == resolved[i - 1][0]:
                raise ValueError(f"Duplicate waypoint frame={resolved[i][0]}.")
        return resolved

    def _interpolate_span_intermediate_target(
        self,
        span_start_anchor: dict[str, np.ndarray],
        span_end_anchor: dict[str, np.ndarray],
        alpha: float,
        condition_local_poses: bool,
    ) -> dict[str, np.ndarray]:
        """Build an intermediate sub-brick target along a subdivided >58-frame span."""
        if condition_local_poses:
            return _interpolate_pose(span_start_anchor, span_end_anchor, alpha, self.rest_local_offsets)
        a = float(np.clip(alpha, 0.0, 1.0))
        s_root = span_start_anchor["root_positions"][0]
        e_root = span_end_anchor["root_positions"][0]
        mid_xz = (float((1.0 - a) * s_root[0] + a * e_root[0]), float((1.0 - a) * s_root[2] + a * e_root[2]))
        s_h = compute_heading_from_hips(
            span_start_anchor["posed_joints"][0, SOMA_30_RIGHT_LEG_IDX],
            span_start_anchor["posed_joints"][0, SOMA_30_LEFT_LEG_IDX],
        )
        e_h = compute_heading_from_hips(
            span_end_anchor["posed_joints"][0, SOMA_30_RIGHT_LEG_IDX],
            span_end_anchor["posed_joints"][0, SOMA_30_LEFT_LEG_IDX],
        )
        dh = float(np.arctan2(np.sin(e_h - s_h), np.cos(e_h - s_h)))
        mid_yaw = s_h + a * dh
        return _synthesize_placed_target(span_start_anchor, mid_xz, mid_yaw, self.rest_local_offsets)

    def _generate_with_waypoints(
        self,
        mode: str,
        norm_ctx: list[dict[str, np.ndarray]],
        norm_tgt: list[dict[str, np.ndarray]],
        waypoints: Sequence[MotionWaypoint],
        num_frames: int,
        post_processing: bool,
        heading_alignment: tuple[float, float],
        allowed_token_counts: Optional[Sequence[int]],
        early_trim: int,
        pin_limbs: list[str],
        condition_global_root: bool,
        condition_local_root: bool,
        condition_local_poses: bool,
    ) -> dict[str, np.ndarray]:
        """Split brick spans at explicit waypoint frames and auto-subdivide spans > 58 frames."""
        has_final_target = mode == "pose_inbetweening" and len(norm_tgt) > 0
        resolved_wps = self._resolve_waypoint_frames(waypoints, num_frames, has_final_target)

        # Build span list: each span describes a segment ending at end_frame
        spans: list[dict[str, Any]] = []
        prev_frame = 0
        for wp_frame, wp in resolved_wps:
            span_len = wp_frame - prev_frame
            if span_len <= 0:
                raise ValueError(f"Waypoint frame={wp_frame} must be strictly greater than {prev_frame}.")

            wp_poses = _expand_pose_frames(wp.poses, self.rest_local_offsets) if wp.poses else []
            if len(wp_poses) > MODEL_TARGET_SLOTS:
                raise ValueError(
                    f"Waypoint at frame={wp_frame} has {len(wp_poses)} pose frames; max is {MODEL_TARGET_SLOTS}."
                )
            if not wp_poses and wp.position_xz is None and wp.yaw is None:
                raise ValueError(
                    f"Waypoint at frame={wp_frame} must specify pose/poses, position_xz, or yaw."
                )
            if not wp_poses and wp.condition_local_poses:
                raise ValueError(
                    f"Waypoint at frame={wp_frame} without pose/poses requires condition_local_poses=False."
                )
            if wp_poses and (wp.position_xz is not None or wp.yaw is not None):
                wp_poses = transform_pose_sequence_world(
                    wp_poses,
                    position_xz=wp.position_xz,
                    yaw=wp.yaw,
                    anchor_frame=0,
                    rest_local_offsets=self.rest_local_offsets,
                )

            spans.append(
                {
                    "span_len": span_len,
                    "has_target": True,
                    "poses": wp_poses,
                    "position_xz": wp.position_xz,
                    "yaw": wp.yaw,
                    "condition_global_root": bool(wp.condition_global_root),
                    "condition_local_root": bool(wp.condition_local_root),
                    "condition_local_poses": bool(wp.condition_local_poses),
                    "ik_pin_limbs": _parse_ik_pin_mask(wp.ik_pin_mask),
                }
            )
            prev_frame = wp_frame

        if prev_frame < num_frames:
            spans.append(
                {
                    "span_len": num_frames - prev_frame,
                    "has_target": has_final_target,
                    "poses": norm_tgt if has_final_target else [],
                    "position_xz": None,
                    "yaw": None,
                    "condition_global_root": condition_global_root,
                    "condition_local_root": condition_local_root,
                    "condition_local_poses": condition_local_poses,
                    "ik_pin_limbs": pin_limbs if has_final_target else [],
                }
            )

        effective_max = max(MODEL_MIN_VALID_FRAMES, MODEL_MAX_VALID_FRAMES - early_trim)
        current_ctx = norm_ctx
        segments: list[dict[str, np.ndarray]] = []

        for s_idx, span in enumerate(spans):
            is_last_span = s_idx == (len(spans) - 1)
            span_len = int(span["span_len"])
            span_max = MODEL_MAX_VALID_FRAMES if is_last_span else effective_max

            if span_len <= span_max:
                sub_lengths = [span_len]
            else:
                sub_count = max(2, math.ceil(span_len / effective_max))
                base = span_len // sub_count
                rem = span_len % sub_count
                sub_lengths = [base + (1 if i < rem else 0) for i in range(sub_count)]

            span_start_anchor = {k: current_ctx[-1][k][0:1] for k in _CANONICAL_POSE_KEYS}
            if span["has_target"]:
                if span["poses"]:
                    resolved_span_targets = span["poses"]
                else:
                    resolved_span_targets = [
                        _synthesize_placed_target(
                            span_start_anchor,
                            span["position_xz"],
                            span["yaw"],
                            self.rest_local_offsets,
                        )
                    ]
                span_end_anchor = {k: resolved_span_targets[0][k][0:1] for k in _CANONICAL_POSE_KEYS}
            else:
                resolved_span_targets = []
                span_end_anchor = None

            sub_cum = 0
            for b_idx, desired_len in enumerate(sub_lengths):
                is_last_sub = b_idx == (len(sub_lengths) - 1)
                is_very_last = is_last_span and is_last_sub
                sub_cum += desired_len

                single_total_brick = len(spans) == 1 and len(sub_lengths) == 1
                gen_len = desired_len + (early_trim if not is_very_last else 0)
                gen_len = int(np.clip(gen_len, 2, MODEL_MAX_VALID_FRAMES))

                if single_total_brick and allowed_token_counts is not None:
                    tokens = [int(t) for t in allowed_token_counts]
                    trim_to: Optional[int] = None
                else:
                    tokens = [self._token_count_for_frames(max(gen_len, MODEL_MIN_VALID_FRAMES))]
                    trim_to = gen_len

                if not span["has_target"]:
                    brick_targets: list[dict[str, np.ndarray]] = []
                    b_cond_gr = True
                    b_cond_lr = True
                    b_cond_lp = True
                    b_ik: Sequence[str] = ()
                elif is_last_sub:
                    brick_targets = resolved_span_targets
                    b_cond_gr = span["condition_global_root"]
                    b_cond_lr = span["condition_local_root"]
                    b_cond_lp = span["condition_local_poses"]
                    b_ik = span["ik_pin_limbs"]
                else:
                    alpha = sub_cum / float(span_len)
                    mid_target = self._interpolate_span_intermediate_target(
                        span_start_anchor,
                        span_end_anchor,  # type: ignore[arg-type]
                        alpha,
                        span["condition_local_poses"],
                    )
                    brick_targets = [mid_target]
                    b_cond_gr = span["condition_global_root"]
                    b_cond_lr = False
                    b_cond_lp = span["condition_local_poses"]
                    b_ik = ()

                brick_out = self.run_single_brick(
                    context_poses=current_ctx,
                    target_poses=brick_targets,
                    heading_alignment=heading_alignment,
                    allowed_token_counts=tokens,
                    post_processing=post_processing,
                    target_frame_count=trim_to,
                    ik_pin_limbs=b_ik,
                    condition_global_root=b_cond_gr,
                    condition_local_root=b_cond_lr,
                    condition_local_poses=b_cond_lp,
                )

                kept_len = (
                    int(brick_out["root_positions"].shape[0])
                    if trim_to is None
                    else min(desired_len, int(brick_out["root_positions"].shape[0]))
                )
                kept = {k: v[:kept_len] for k, v in brick_out.items()}
                segments.append(kept)

                tail_start = max(0, kept_len - MODEL_CONTEXT_SLOTS)
                current_ctx = [
                    {k: kept[k][t : t + 1].copy() for k in kept}
                    for t in range(tail_start, kept_len)
                ]

        return {
            k: np.concatenate([seg[k] for seg in segments], axis=0)
            for k in _CANONICAL_POSE_KEYS
        }

    def generate(
        self,
        mode: str,
        context_poses: Sequence[dict[str, np.ndarray]],
        target_poses: Sequence[dict[str, np.ndarray]] = (),
        num_frames: int = 42,
        post_processing: bool = True,
        heading_alignment: tuple[float, float] = (1.0, 0.0),
        allowed_token_counts: Optional[Sequence[int]] = None,
        transition_early_by_frames: int = 0,
        ik_pin_mask: Any = None,
        num_bricks: Optional[int] = None,
        context_placement: Optional[dict[str, Any]] = None,
        target_placement: Optional[dict[str, Any]] = None,
        condition_global_root: bool = True,
        condition_local_root: bool = True,
        condition_local_poses: bool = True,
        waypoints: Optional[Sequence[MotionWaypoint]] = None,
    ) -> dict[str, np.ndarray]:
        """Generate single-brick or multi-brick chained SOMA-30 motion.

        Args:
            mode: "pose_inbetweening" (requires >=1 target pose, root-only target_placement, or waypoints)
                or "pose_continuation".
            context_poses: 1..4 SOMA-30 (or SOMA-77) pose dicts (multi-frame slices auto-expanded).
            target_poses: 1..4 target poses for inbetweening; empty for continuation or root-only steering.
            num_frames: Desired total frame count in [18, 450].
            post_processing: Apply endpoint diff correction (correct_generated_diff).
            heading_alignment: (hx, hz) model-space heading alignment vector (default (1, 0)).
            allowed_token_counts: Optional explicit token counts in [6..16] for single-brick runs.
            transition_early_by_frames: Trim tail frames before advancing to next brick in chains.
            ik_pin_mask: Optional limb IK pin specification (4-bool list, int mask, dict, or names).
            num_bricks: Optional explicit brick count override.
            context_placement: Optional {"position_xz": [x, z], "yaw": rad} applied with last context frame anchor.
            target_placement: Optional {"position_xz": [x, z], "yaw": rad} applied with first target frame anchor.
            condition_global_root: Wire target global root conditioning & end-root diff correction.
            condition_local_root: Wire target local root velocity conditioning.
            condition_local_poses: Wire target local pose conditioning & end-rotation diff correction.
            waypoints: Optional list of MotionWaypoint objects splitting brick spans at waypoint frames.
        """
        if mode not in ("pose_inbetweening", "pose_continuation"):
            raise ValueError(f"Unsupported mode '{mode}'.")
        if not MODEL_MIN_VALID_FRAMES <= num_frames <= MAX_CHAINED_FRAMES:
            raise ValueError(
                f"num_frames={num_frames} out of range [{MODEL_MIN_VALID_FRAMES}, {MAX_CHAINED_FRAMES}]."
            )

        early_trim = max(0, int(transition_early_by_frames))
        pin_limbs = _parse_ik_pin_mask(ik_pin_mask)
        cond_gr = bool(condition_global_root)
        cond_lr = bool(condition_local_root)
        cond_lp = bool(condition_local_poses)

        norm_ctx = _expand_pose_frames(context_poses, self.rest_local_offsets)
        if not 1 <= len(norm_ctx) <= MODEL_CONTEXT_SLOTS:
            raise ValueError(
                f"Expected 1 to {MODEL_CONTEXT_SLOTS} context pose frames, got {len(norm_ctx)}."
            )

        ctx_pos_xz, ctx_yaw = _parse_placement_dict(context_placement, "context_placement")
        if ctx_pos_xz is not None or ctx_yaw is not None:
            norm_ctx = transform_pose_sequence_world(
                norm_ctx,
                position_xz=ctx_pos_xz,
                yaw=ctx_yaw,
                anchor_frame=-1,
                rest_local_offsets=self.rest_local_offsets,
            )

        norm_tgt = _expand_pose_frames(target_poses, self.rest_local_offsets) if target_poses else []
        if len(norm_tgt) > MODEL_TARGET_SLOTS:
            raise ValueError(
                f"Expected 0 to {MODEL_TARGET_SLOTS} target pose frames, got {len(norm_tgt)}."
            )

        tgt_pos_xz, tgt_yaw = _parse_placement_dict(target_placement, "target_placement")
        has_tgt_placement = tgt_pos_xz is not None or tgt_yaw is not None
        if norm_tgt and has_tgt_placement:
            norm_tgt = transform_pose_sequence_world(
                norm_tgt,
                position_xz=tgt_pos_xz,
                yaw=tgt_yaw,
                anchor_frame=0,
                rest_local_offsets=self.rest_local_offsets,
            )
        elif not norm_tgt and mode == "pose_inbetweening" and has_tgt_placement and not cond_lp:
            # Root-only steering: synthesize a placed target frame from last context (or rest pose with yaw)
            synth = _synthesize_placed_target(norm_ctx[-1], tgt_pos_xz, tgt_yaw, self.rest_local_offsets)
            norm_tgt = [synth]

        has_waypoints = bool(waypoints)
        if mode == "pose_inbetweening" and len(norm_tgt) == 0 and not has_waypoints:
            raise ValueError(
                "mode='pose_inbetweening' requires at least one target pose "
                "(or target_placement with condition_local_poses=False, or options.waypoints)."
            )

        # Waypoint-driven multi-brick chaining path
        if has_waypoints:
            return self._generate_with_waypoints(
                mode=mode,
                norm_ctx=norm_ctx,
                norm_tgt=norm_tgt,
                waypoints=waypoints,  # type: ignore[arg-type]
                num_frames=num_frames,
                post_processing=post_processing,
                heading_alignment=heading_alignment,
                allowed_token_counts=allowed_token_counts,
                early_trim=early_trim,
                pin_limbs=pin_limbs,
                condition_global_root=cond_gr,
                condition_local_root=cond_lr,
                condition_local_poses=cond_lp,
            )

        # Single-brick fast path
        if (num_bricks is None or num_bricks <= 1) and num_frames <= MODEL_MAX_VALID_FRAMES:
            if allowed_token_counts is not None:
                tokens = [int(t) for t in allowed_token_counts]
                trim_to = None
            else:
                tokens = [self._token_count_for_frames(num_frames)]
                trim_to = num_frames
            return self.run_single_brick(
                context_poses=norm_ctx,
                target_poses=norm_tgt if mode == "pose_inbetweening" else (),
                heading_alignment=heading_alignment,
                allowed_token_counts=tokens,
                post_processing=post_processing,
                target_frame_count=trim_to,
                ik_pin_limbs=pin_limbs,
                condition_global_root=cond_gr,
                condition_local_root=cond_lr,
                condition_local_poses=cond_lp,
            )

        # Multi-brick chaining path (no explicit waypoints)
        effective_max = max(MODEL_MIN_VALID_FRAMES, MODEL_MAX_VALID_FRAMES - early_trim)
        if num_bricks is not None:
            brick_count = max(1, int(num_bricks))
            # Ensure per-brick frame count stays feasible
            min_needed = math.ceil(num_frames / effective_max)
            brick_count = max(brick_count, min_needed)
        else:
            brick_count = max(2, math.ceil(num_frames / effective_max))

        base_len = num_frames // brick_count
        remainder = num_frames % brick_count
        brick_lengths = [base_len + (1 if i < remainder else 0) for i in range(brick_count)]

        start_anchor = {k: norm_ctx[-1][k][0:1] for k in _CANONICAL_POSE_KEYS}
        end_anchor = {k: norm_tgt[0][k][0:1] for k in _CANONICAL_POSE_KEYS} if norm_tgt else None

        current_ctx = norm_ctx
        segments: list[dict[str, np.ndarray]] = []
        cum_frames = 0

        for b_idx, desired_len in enumerate(brick_lengths):
            is_last = b_idx == (brick_count - 1)
            cum_frames += desired_len
            # Request slightly longer raw brick if early_trim > 0 and not last, then advance early
            gen_len = desired_len + (early_trim if not is_last else 0)
            gen_len = int(np.clip(gen_len, 2, MODEL_MAX_VALID_FRAMES))
            tokens = (
                [int(t) for t in allowed_token_counts]
                if (allowed_token_counts is not None and brick_count == 1)
                else [self._token_count_for_frames(max(gen_len, MODEL_MIN_VALID_FRAMES))]
            )

            if mode == "pose_inbetweening":
                if is_last:
                    brick_targets = norm_tgt
                    b_cond_gr, b_cond_lr, b_cond_lp = cond_gr, cond_lr, cond_lp
                else:
                    alpha = cum_frames / float(num_frames)
                    waypoint = self._interpolate_span_intermediate_target(
                        start_anchor,
                        end_anchor,  # type: ignore[arg-type]
                        alpha,
                        cond_lp,
                    )
                    brick_targets = [waypoint]
                    b_cond_gr, b_cond_lr, b_cond_lp = cond_gr, False, cond_lp
            else:
                brick_targets = []
                b_cond_gr, b_cond_lr, b_cond_lp = True, True, True

            brick_out = self.run_single_brick(
                context_poses=current_ctx,
                target_poses=brick_targets,
                heading_alignment=heading_alignment,
                allowed_token_counts=tokens,
                post_processing=post_processing,
                target_frame_count=gen_len,
                ik_pin_limbs=pin_limbs if is_last else (),
                condition_global_root=b_cond_gr,
                condition_local_root=b_cond_lr,
                condition_local_poses=b_cond_lp,
            )

            # Slice kept portion for this brick
            kept_len = min(desired_len, brick_out["root_positions"].shape[0])
            kept = {k: v[:kept_len] for k, v in brick_out.items()}
            segments.append(kept)

            # Feed last up-to-4 frames of kept segment as context for the next brick
            tail_start = max(0, kept_len - MODEL_CONTEXT_SLOTS)
            current_ctx = [
                {k: kept[k][t : t + 1].copy() for k in kept}
                for t in range(tail_start, kept_len)
            ]

        return {
            k: np.concatenate([seg[k] for seg in segments], axis=0)
            for k in _CANONICAL_POSE_KEYS
        }

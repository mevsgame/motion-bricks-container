"""Comprehensive unit & contract tests for motion-bricks-container (motion-api/v1)."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Allow importing from src/
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ["MOTIONBRICKS_SKIP_LOAD"] = "1"

import api_server  # noqa: E402
from motionbricks_engine import EngineHardwareInfo, MotionBricksEngine  # noqa: E402
from soma_skeleton import (  # noqa: E402
    MODEL_BOUNDARY_FRAMES,
    MODEL_MIN_TOKEN_COUNT,
    SOMA_30_JOINT_NAMES,
    SOMA_30_JOINT_PARENTS,
    SOMA_30_NUM_JOINTS,
    SOMA_77_JOINT_NAMES,
    SOMA_77_JOINT_PARENTS,
    SOMA_77_TO_30_INDICES,
    SomaRigOffsets,
    compute_guide_alignment,
    compute_heading_from_hips,
    cont6d_to_matrix,
    correct_generated_diff,
    default_rest_pose,
    forward_kinematics,
    local_to_global_rot_mats,
    matrix_to_cont6d,
    matrix_to_quat_xyzw,
    project_soma77_to_soma30,
    quat_xyzw_to_matrix,
    rot_y_matrix,
    transform_pose_world,
    trim_boundary_frames,
)


# ---------------------------------------------------------------------------
# Realistic Mock ONNX Session (validates exact 7-input / 2-output contract)
# ---------------------------------------------------------------------------


class MockMotionBricksOnnxSession:
    """Validates exact ONNX tensor contract and synthesizes aligned SOMA motion features."""

    EXPECTED_INPUTS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
        "global_root_values": ((1, 8, 5), np.dtype(np.float32)),
        "has_global_root_values": ((1, 8), np.dtype(np.int32)),
        "local_root_values": ((1, 8, 4), np.dtype(np.float32)),
        "has_local_root_values": ((1, 8), np.dtype(np.int32)),
        "local_poses": ((1, 8, 267), np.dtype(np.float32)),
        "has_local_poses": ((1, 8), np.dtype(np.int32)),
        "allowed_pred_num_tokens": ((1, 11), np.dtype(np.int32)),
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def run(
        self,
        output_names: Optional[Sequence[str]],
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        assert set(input_feed.keys()) == set(self.EXPECTED_INPUTS.keys())
        for name, (expected_shape, expected_dtype) in self.EXPECTED_INPUTS.items():
            arr = input_feed[name]
            assert arr.shape == expected_shape, f"{name}: {arr.shape} != {expected_shape}"
            assert arr.dtype == expected_dtype, f"{name}: {arr.dtype} != {expected_dtype}"
            assert np.all(np.isfinite(arr)), f"{name} contains non-finite values"

        self.calls.append({k: v.copy() for k, v in input_feed.items()})

        allowed = input_feed["allowed_pred_num_tokens"][0]
        valid_indices = np.flatnonzero(allowed)
        assert len(valid_indices) > 0, "No allowed token count selected"
        # Pick the largest allowed token count deterministically
        chosen_tokens = int(MODEL_MIN_TOKEN_COUNT + valid_indices[-1])
        raw_frames = chosen_tokens * 4

        g_root = input_feed["global_root_values"][0]  # (8, 5)
        has_target_root = int(input_feed["has_global_root_values"][0, 4]) == 1
        has_target_pose = int(input_feed["has_local_poses"][0, 4]) == 1
        l_poses = input_feed["local_poses"][0]  # (8, 267)

        start_root = g_root[3, :3]
        start_rot6d = l_poses[3, 87:267].reshape(30, 6)
        start_child_pos = l_poses[3, :87]

        if has_target_root:
            end_root = g_root[4, :3]
        else:
            # Continuation / pose-only: smoothly walk forward along +X in aligned model space
            end_root = start_root + np.array([0.8, 0.0, 0.0], dtype=np.float32)

        if has_target_pose:
            end_rot6d = l_poses[4, 87:267].reshape(30, 6)
            end_child_pos = l_poses[4, :87]
        else:
            end_rot6d = start_rot6d.copy()
            end_child_pos = start_child_pos.copy()

        pred = np.zeros((1, 64, 366), dtype=np.float32)
        for f in range(raw_frames):
            # Normalized progress across interior frames [3 .. raw_frames-4]
            denom = max(raw_frames - 2 * MODEL_BOUNDARY_FRAMES - 1, 1)
            alpha = float(np.clip((f - MODEL_BOUNDARY_FRAMES) / denom, 0.0, 1.0))
            pos = (1.0 - alpha) * start_root + alpha * end_root
            # Slight small bias so endpoint diff correction has something real to correct
            bias = np.array([0.01, -0.005, 0.01], dtype=np.float32) * (1.0 - alpha)
            pred[0, f, 0:3] = pos + bias
            pred[0, f, 3] = 1.0
            pred[0, f, 4] = 0.0
            pred[0, f, 5:92] = (1.0 - alpha) * start_child_pos + alpha * end_child_pos

            # Blend 6D rotations smoothly (Gram-Schmidt re-orthonormalizes on decode)
            r6 = (1.0 - alpha) * start_rot6d + alpha * end_rot6d
            pred[0, f, 92:272] = r6.reshape(180)
            # Alternating foot contacts
            pred[0, f, 362:366] = np.array(
                [1.0, 1.0, 0.0, 0.0] if (f // 6) % 2 == 0 else [0.0, 0.0, 1.0, 1.0],
                dtype=np.float32,
            )

        pred_num_tokens = np.array([chosen_tokens], dtype=np.int32)
        return [pred, pred_num_tokens]


def _make_pose_npz_bytes(pose: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **pose)
    return buf.getvalue()


def _make_shifted_pose(
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    yaw_rad: float = 0.0,
    arm_angle: float = 0.0,
) -> dict[str, np.ndarray]:
    pose = default_rest_pose()
    root = pose["root_positions"].copy()
    root[0] += np.array([dx, dy, dz], dtype=np.float32)
    local_rots = pose["local_rot_mats"].copy()
    local_rots[0, 0] = rot_y_matrix(yaw_rad)
    if abs(arm_angle) > 1e-6:
        c, s = float(np.cos(arm_angle)), float(np.sin(arm_angle))
        local_rots[0, 11] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    posed, glob = forward_kinematics(root, local_rots)
    return {
        "posed_joints": posed,
        "root_positions": root,
        "local_rot_mats": local_rots,
        "global_rot_mats": glob,
        "foot_contacts": pose["foot_contacts"],
    }


def _make_soma77_npz_bytes() -> tuple[bytes, np.ndarray, np.ndarray]:
    """Build a synthetic 5-frame Kimodo SOMA-77 .npz with non-trivial finger chain rotations."""
    num_frames = 5
    roots = np.zeros((num_frames, 3), dtype=np.float32)
    roots[:, 1] = 0.98
    roots[:, 2] = np.linspace(0.0, 0.4, num_frames, dtype=np.float32)

    local_77 = np.broadcast_to(np.eye(3, dtype=np.float32), (num_frames, 77, 3, 3)).copy()
    # Root yaw + non-trivial finger chain on LeftHand -> LeftHandThumb1/2/3/End
    local_77[:, 0] = rot_y_matrix(0.35)
    for j_name, ang in (
        ("LeftHand", 0.2),
        ("LeftHandThumb1", 0.15),
        ("LeftHandThumb2", 0.25),
        ("LeftHandThumb3", -0.1),
        ("LeftHandThumbEnd", 0.05),
    ):
        idx = SOMA_77_JOINT_NAMES.index(j_name)
        local_77[:, idx] = rot_y_matrix(ang)

    global_77 = local_to_global_rot_mats(local_77, SOMA_77_JOINT_PARENTS)
    # Build synthetic 77-joint positions so SOMA-30 subset joints sit at distinct coordinates
    posed_77 = np.zeros((num_frames, 77, 3), dtype=np.float32)
    rest30 = default_rest_pose()["posed_joints"][0]
    for i30, i77 in enumerate(SOMA_77_TO_30_INDICES):
        posed_77[:, i77, :] = rest30[i30][None, :] + (roots - roots[0:1])

    # Kimodo 6-channel foot contacts: [L_heel, L_toe, L_toe_end, R_heel, R_toe, R_toe_end]
    foot_6 = np.array([[True, False, False, False, True, True]] * num_frames, dtype=bool)

    buf = io.BytesIO()
    np.savez(
        buf,
        posed_joints=posed_77,
        root_positions=roots,
        local_rot_mats=local_77,
        global_rot_mats=global_77,
        foot_contacts=foot_6,
    )
    return buf.getvalue(), global_77, posed_77


@pytest.fixture
def test_client(tmp_path: Path):
    mock_session = MockMotionBricksOnnxSession()
    engine = MotionBricksEngine(
        session=mock_session,
        model_id="motionbricks-soma-rp-v1-fp32",
        rig_offsets=SomaRigOffsets.identity(),
        hardware=EngineHardwareInfo(
            device="cpu",
            backend="onnx",
            gpu="Mock CPU",
            providers=["CPUExecutionProvider"],
        ),
        onnx_uses_capture_tpose=False,
    )
    api_server.configure_storage(tmp_path / "outputs")
    api_server.set_engine(engine)
    with TestClient(api_server.app) as client:
        yield client, mock_session, engine
    api_server.set_engine(None)


# ---------------------------------------------------------------------------
# 1. Skeleton, 6D Rotation, Alignment, Endpoint Correction & SOMA-77 Tests
# ---------------------------------------------------------------------------


def test_cont6d_roundtrip_and_column_major():
    rng = np.random.default_rng(12345)
    # Generate 64 random proper rotation matrices via QR decomposition
    mats = []
    for _ in range(64):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 2] *= -1.0
        mats.append(q.astype(np.float32))
    r_orig = np.stack(mats, axis=0)

    c6 = matrix_to_cont6d(r_orig)
    assert c6.shape == (64, 6)
    # Verify column-major first two columns
    np.testing.assert_allclose(c6[:, 0:3], r_orig[:, :, 0], atol=1e-6)
    np.testing.assert_allclose(c6[:, 3:6], r_orig[:, :, 1], atol=1e-6)

    r_rec = cont6d_to_matrix(c6)
    assert r_rec.shape == (64, 3, 3)
    np.testing.assert_allclose(r_rec, r_orig, atol=1e-5)
    # Check orthonormality and det=+1
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), (64, 3, 3))
    np.testing.assert_allclose(np.matmul(np.swapaxes(r_rec, -1, -2), r_rec), eye, atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(r_rec), np.ones(64, dtype=np.float32), atol=1e-5)


def test_quat_matrix_roundtrip():
    angles = np.linspace(-np.pi, np.pi, 19, dtype=np.float32)
    mats = np.stack([rot_y_matrix(float(a)) for a in angles], axis=0)
    quats = matrix_to_quat_xyzw(mats)
    rec = quat_xyzw_to_matrix(quats)
    np.testing.assert_allclose(rec, mats, atol=1e-5)


def test_heading_and_guide_alignment():
    # Exact symmetric hips along X -> facing +Z -> heading == 0 rad
    assert abs(compute_heading_from_hips(np.array([-0.1, 0.0, 0.0]), np.array([0.1, 0.0, 0.0]))) < 1e-6

    # Real SOMA scanned rest pose has ~0.24mm hip Z asymmetry (~0.0012 rad)
    rest = default_rest_pose()["posed_joints"][0]
    h0 = compute_heading_from_hips(rest[26], rest[22])
    assert abs(h0) < 0.01

    # Rotate character by +pi/2 around +Y -> heading shifts by exact +pi/2
    pose_x = _make_shifted_pose(dx=2.5, dy=0.1, dz=-1.3, yaw_rad=float(np.pi / 2.0))
    hx = compute_heading_from_hips(pose_x["posed_joints"][0, 26], pose_x["posed_joints"][0, 22])
    assert abs((hx - h0) - np.pi / 2.0) < 1e-5

    # Guide alignment to (1.0, 0.0) (+X) must keep root Y=0 offset and rotate aligned pose to exact +X
    align_pos, align_rot = compute_guide_alignment(pose_x["posed_joints"][0], (1.0, 0.0))
    assert align_pos[1] == 0.0
    np.testing.assert_allclose(align_pos[[0, 2]], pose_x["root_positions"][0, [0, 2]], atol=1e-5)

    aligned_joints = np.einsum("ij,tj->ti", align_rot.T, pose_x["posed_joints"][0] - align_pos[None, :])
    aligned_h = compute_heading_from_hips(aligned_joints[26], aligned_joints[22])
    assert abs(aligned_h - np.pi / 2.0) < 1e-5
    # Root XZ at origin, Y preserved
    np.testing.assert_allclose(aligned_joints[0, [0, 2]], [0.0, 0.0], atol=1e-5)
    assert abs(aligned_joints[0, 1] - pose_x["root_positions"][0, 1]) < 1e-5


def test_tpose_rig_offsets_roundtrip():
    rng = np.random.default_rng(7)
    cap = np.stack([rot_y_matrix(float(a)) for a in rng.uniform(-1, 1, 30)], axis=0)
    std = np.stack([rot_y_matrix(float(a)) for a in rng.uniform(-1, 1, 30)], axis=0)
    rig = SomaRigOffsets(capture_offsets=cap, standard_offsets=std, is_identity=False)

    sample_mats = np.stack([rot_y_matrix(float(a)) for a in rng.uniform(-2, 2, 30)], axis=0)[None, ...]
    as_cap = rig.standard_to_capture_global_mats(sample_mats)
    back_to_std = rig.capture_to_standard_global_mats(as_cap)
    np.testing.assert_allclose(back_to_std, sample_mats, atol=1e-5)


def test_trim_boundary_and_endpoint_diff_correction():
    raw = np.arange(64 * 366, dtype=np.float32).reshape(64, 366)
    assert trim_boundary_frames(raw, 6).shape == (18, 366)
    assert trim_boundary_frames(raw, 12).shape == (42, 366)
    assert trim_boundary_frames(raw, 16).shape == (58, 366)

    start = _make_shifted_pose(dx=0.0, dz=0.0, yaw_rad=0.1, arm_angle=0.2)
    end = _make_shifted_pose(dx=1.2, dz=0.5, yaw_rad=0.6, arm_angle=-0.3)

    # Create slightly perturbed linear trajectory
    T = 24
    roots = np.linspace(start["root_positions"][0], end["root_positions"][0], T).astype(np.float32) + 0.05
    rots = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 30, 3, 3)).copy()

    corr_roots, corr_rots = correct_generated_diff(
        roots,
        rots,
        start["root_positions"][0],
        start["local_rot_mats"][0],
        end["root_positions"][0],
        end["local_rot_mats"][0],
    )
    np.testing.assert_allclose(corr_roots[0], start["root_positions"][0], atol=1e-5)
    np.testing.assert_allclose(corr_roots[-1], end["root_positions"][0], atol=1e-5)
    np.testing.assert_allclose(corr_rots[0], start["local_rot_mats"][0], atol=1e-4)
    np.testing.assert_allclose(corr_rots[-1], end["local_rot_mats"][0], atol=1e-4)


def test_soma77_to_soma30_projection_preserves_finger_chain_globals():
    npz_bytes, global_77, _ = _make_soma77_npz_bytes()
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        raw77 = {k: np.asarray(npz[k]) for k in npz.files}

    proj = project_soma77_to_soma30(raw77)
    assert proj["posed_joints"].shape == (5, 30, 3)
    assert proj["local_rot_mats"].shape == (5, 30, 3, 3)
    assert proj["global_rot_mats"].shape == (5, 30, 3, 3)
    assert proj["foot_contacts"].shape == (5, 4)
    assert proj["foot_contacts"].dtype == np.bool_
    # Mapped from [T, F, F, F, T, T] via [0, 1, 3, 4] -> [T, F, F, T]
    np.testing.assert_array_equal(proj["foot_contacts"][0], [True, False, False, True])

    # Re-running FK on projected SOMA-30 local rotations must reproduce exact global rotations
    # of LeftHandThumbEnd (which collapsed LeftHandThumb1/2/3/End into one parent-relative rot).
    rebuilt_glob = local_to_global_rot_mats(proj["local_rot_mats"], SOMA_30_JOINT_PARENTS)
    thumb_30 = SOMA_30_JOINT_NAMES.index("LeftHandThumbEnd")
    thumb_77 = SOMA_77_JOINT_NAMES.index("LeftHandThumbEnd")
    np.testing.assert_allclose(rebuilt_glob[:, thumb_30], global_77[:, thumb_77], atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Engine Single-Brick & Multi-Brick Chaining Tests
# ---------------------------------------------------------------------------


def test_engine_single_brick_inbetweening_and_continuation():
    mock = MockMotionBricksOnnxSession()
    engine = MotionBricksEngine(session=mock, onnx_uses_capture_tpose=False)
    p_start = _make_shifted_pose(dx=0.0, dz=0.0, yaw_rad=0.0)
    p_end = _make_shifted_pose(dx=0.0, dz=1.2, yaw_rad=0.4, arm_angle=0.5)

    # Single-brick inbetweening (42 frames -> 12 tokens)
    out = engine.generate(
        mode="pose_inbetweening",
        context_poses=[p_start],
        target_poses=[p_end],
        num_frames=42,
        post_processing=True,
    )
    assert len(mock.calls) == 1
    call = mock.calls[0]
    np.testing.assert_array_equal(call["has_global_root_values"][0], [1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(call["has_local_poses"][0], [1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(call["has_local_root_values"][0], [1, 1, 1, 0, 0, 0, 0, 0])
    assert out["posed_joints"].shape == (42, 30, 3)
    assert out["root_positions"].shape == (42, 3)
    assert out["local_rot_mats"].shape == (42, 30, 3, 3)
    assert out["global_rot_mats"].shape == (42, 30, 3, 3)
    assert out["foot_contacts"].shape == (42, 4)
    assert out["foot_contacts"].dtype == np.bool_
    np.testing.assert_allclose(out["posed_joints"][:, 0], out["root_positions"], atol=1e-5)
    np.testing.assert_allclose(out["root_positions"][0], p_start["root_positions"][0], atol=1e-4)
    np.testing.assert_allclose(out["root_positions"][-1], p_end["root_positions"][0], atol=1e-4)

    # Single-brick continuation (no target poses)
    mock.calls.clear()
    cont = engine.generate(
        mode="pose_continuation",
        context_poses=[p_start, p_end],
        num_frames=30,
        post_processing=True,
    )
    assert len(mock.calls) == 1
    np.testing.assert_array_equal(mock.calls[0]["has_global_root_values"][0], [1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(mock.calls[0]["has_local_poses"][0], [1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(mock.calls[0]["has_local_root_values"][0], [1, 1, 1, 0, 0, 0, 0, 0])
    assert cont["posed_joints"].shape == (30, 30, 3)


def test_engine_multi_brick_chaining_inbetweening_and_continuation():
    mock = MockMotionBricksOnnxSession()
    engine = MotionBricksEngine(session=mock, onnx_uses_capture_tpose=False)
    p_start = _make_shifted_pose(dx=0.0, dz=0.0)
    p_end = _make_shifted_pose(dx=2.0, dz=3.0, yaw_rad=0.7)

    # 120 frames (> 58) must automatically chain >= 3 bricks
    chained = engine.generate(
        mode="pose_inbetweening",
        context_poses=[p_start],
        target_poses=[p_end],
        num_frames=120,
        post_processing=True,
        transition_early_by_frames=4,
        ik_pin_mask=[True, True, False, False],
    )
    assert len(mock.calls) >= 3
    assert chained["posed_joints"].shape == (120, 30, 3)
    assert chained["root_positions"].shape == (120, 3)
    assert chained["local_rot_mats"].shape == (120, 30, 3, 3)
    assert chained["global_rot_mats"].shape == (120, 30, 3, 3)
    assert chained["foot_contacts"].shape == (120, 4)
    np.testing.assert_allclose(chained["root_positions"][0], p_start["root_positions"][0], atol=1e-4)
    np.testing.assert_allclose(chained["root_positions"][-1], p_end["root_positions"][0], atol=1e-4)

    # Multi-brick continuation (100 frames)
    mock.calls.clear()
    cont = engine.generate(
        mode="pose_continuation",
        context_poses=[p_start],
        num_frames=100,
    )
    assert len(mock.calls) >= 2
    assert cont["posed_joints"].shape == (100, 30, 3)


# ---------------------------------------------------------------------------
# 3. motion-api/v1 HTTP Contract Tests
# ---------------------------------------------------------------------------


def test_health_and_skeleton_contract(test_client):
    client, _, _ = test_client

    resp = client.get("/health")
    assert resp.status_code == 200
    h = resp.json()
    assert h["status"] == "ready"
    assert h["api_version"] == "1.0"
    assert h["provider"] == "motion-bricks"
    assert h["fps"] == 30.0
    assert h["num_joints"] == 30
    caps = h["capabilities"]
    assert caps == {
        "modes": ["pose_inbetweening", "pose_continuation"],
        "default_mode": "pose_inbetweening",
        "formats": ["npz", "links", "json"],
        "supports_prompt": False,
        "supports_multi_prompt": False,
        "supports_seed": False,
        "supports_num_samples": False,
        "supports_steps": False,
        "supports_cfg": False,
        "supports_post_processing": True,
        "supports_poses": True,
        "supports_pose_sequence": True,
        "supports_constraints": False,
        "supports_bvh": False,
        "min_frames": 18,
        "max_frames": 450,
        "default_num_frames": 42,
        "default_steps": None,
        "extra_params": [
            "allowed_token_counts",
            "heading_alignment",
            "transition_early_by_frames",
            "ik_pin_mask",
            "num_bricks",
            "context_placement",
            "target_placement",
            "condition_global_root",
            "condition_local_root",
            "condition_local_poses",
            "waypoints",
        ],
    }

    sk = client.get("/skeleton").json()
    assert sk["skeleton_name"] == "soma_30"
    assert sk["fps"] == 30.0
    assert sk["num_joints"] == 30
    assert sk["root_idx"] == 0
    assert sk["joint_names"] == SOMA_30_JOINT_NAMES
    assert sk["joint_parents"] == SOMA_30_JOINT_PARENTS
    assert sk["coordinate_system"] == {
        "up_axis": "pos_y",
        "forward_axis": "pos_z",
        "handedness": "right",
        "units_to_metres": 1.0,
    }
    assert sk["constraint_types"] == []
    assert sk["end_effector_presets"] == {}


def test_poses_upload_soma77_and_generate_all_formats(test_client):
    client, _, _ = test_client

    # Upload Kimodo 77-joint pose directly as start_pose
    soma77_bytes, _, _ = _make_soma77_npz_bytes()
    up1 = client.post(
        "/poses/upload",
        data={"name": "kimodo_start", "frame": "0"},
        files={"file": ("kimodo_clip.npz", soma77_bytes, "application/octet-stream")},
    )
    assert up1.status_code == 200
    assert up1.json()["num_joints"] == 30
    assert up1.json()["source_num_joints"] == 77

    # Upload SOMA-30 end pose
    end_pose_bytes = _make_pose_npz_bytes(_make_shifted_pose(dx=0.3, dz=1.5, yaw_rad=0.5))
    up2 = client.post(
        "/poses/upload",
        data={"name": "soma30_end", "frame": "0"},
        files={"file": ("end.npz", end_pose_bytes, "application/octet-stream")},
    )
    assert up2.status_code == 200
    assert up2.json()["num_joints"] == 30
    assert up2.json()["source_num_joints"] == 30

    listed = client.get("/poses").json()
    pose_names = [p["name"] for p in listed["poses"]]
    assert "kimodo_start" in pose_names
    assert "soma30_end" in pose_names

    # 1. Default format == "npz" (single HTTP call, binary .npz, all headers present)
    gen_npz = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "kimodo_start",
            "end_pose": "soma30_end",
            "num_frames": 42,
        },
    )
    assert gen_npz.status_code == 200
    assert gen_npz.headers["content-type"] == "application/octet-stream"
    for hdr in (
        "x-generation-time-ms",
        "x-motion-provider",
        "x-motion-model",
        "x-motion-fps",
        "x-motion-num-frames",
        "x-motion-skeleton",
    ):
        assert hdr in gen_npz.headers
    assert gen_npz.headers["x-motion-provider"] == "motion-bricks"
    assert gen_npz.headers["x-motion-fps"] == "30.0"
    assert gen_npz.headers["x-motion-num-frames"] == "42"
    assert gen_npz.headers["x-motion-skeleton"] == "soma_30"

    with np.load(io.BytesIO(gen_npz.content), allow_pickle=False) as npz:
        assert set(npz.files) == {
            "posed_joints",
            "root_positions",
            "local_rot_mats",
            "global_rot_mats",
            "foot_contacts",
        }
        assert npz["posed_joints"].dtype == np.float32 and npz["posed_joints"].shape == (42, 30, 3)
        assert npz["root_positions"].dtype == np.float32 and npz["root_positions"].shape == (42, 3)
        assert npz["local_rot_mats"].dtype == np.float32 and npz["local_rot_mats"].shape == (42, 30, 3, 3)
        assert npz["global_rot_mats"].dtype == np.float32 and npz["global_rot_mats"].shape == (42, 30, 3, 3)
        assert npz["foot_contacts"].dtype == np.bool_ and npz["foot_contacts"].shape == (42, 4)

    # 2. format == "links" (saves .npz only, NO .bvh, all headers attached)
    gen_links = client.post(
        "/generate",
        json={
            "mode": "pose_continuation",
            "context_poses": ["kimodo_start", "soma30_end"],
            "duration": 3.0,  # 90 frames -> multi-brick
            "format": "links",
            "filename": "test_chain",
        },
    )
    assert gen_links.status_code == 200
    assert gen_links.headers["x-motion-num-frames"] == "90"
    assert "x-generation-time-ms" in gen_links.headers
    body = gen_links.json()
    assert body["provider"] == "motion-bricks"
    assert body["num_frames"] == 90
    assert body["local_npz"] == "test_chain.npz"
    assert body["bvh_url"] is None
    assert body["local_bvh"] is None

    # Verify /files and /files/{filename} + /poses extraction from saved output
    files_resp = client.get("/files").json()
    assert "test_chain.npz" in files_resp["files"]
    assert all(not f.endswith(".bvh") for f in files_resp["files"])
    dl = client.get("/files/test_chain.npz")
    assert dl.status_code == 200

    # Save pose from output file (negative frame index)
    save_pose = client.post(
        "/poses",
        json={"name": "chain_last", "file": "test_chain.npz", "frame": -1},
    )
    assert save_pose.status_code == 200
    assert save_pose.json()["num_joints"] == 30

    # 3. format == "json" (headers attached, valid quats & arrays)
    gen_json = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": {"file": "test_chain.npz", "frame": 0},
            "end_pose": "chain_last",
            "num_frames": 26,
            "format": "json",
            "options": {"heading_alignment": [0.0, 1.0]},
        },
    )
    assert gen_json.status_code == 200
    assert gen_json.headers["x-motion-num-frames"] == "26"
    assert "x-generation-time-ms" in gen_json.headers
    jb = gen_json.json()
    assert jb["provider"] == "motion-bricks"
    assert jb["num_frames"] == 26
    assert len(jb["joint_names"]) == 30
    assert len(jb["root_positions"]) == 26
    assert len(jb["posed_joints"]) == 26
    assert len(jb["local_rot_quats_xyzw"]) == 26
    assert len(jb["foot_contacts"]) == 26

    # Delete pose
    del_resp = client.delete("/poses/chain_last")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] == "chain_last"


@pytest.mark.parametrize(
    ("payload", "expected_feature"),
    [
        ({"prompt": "a person walks"}, "prompt"),
        ({"prompts": ["walk", "jump"]}, "prompts"),
        ({"constraints": [{"type": "root2d"}]}, "constraints"),
        ({"start_pose": "a", "end_pose": "b", "format": "bvh"}, "bvh"),
        ({"start_pose": "a", "end_pose": "b", "options": {"include_bvh": True}}, "bvh"),
        ({"start_pose": "a", "end_pose": "b", "seed": 42}, "seed"),
        ({"start_pose": "a", "end_pose": "b", "steps": 25}, "steps"),
        ({"start_pose": "a", "end_pose": "b", "diffusion_steps": 50}, "steps"),
        ({"start_pose": "a", "end_pose": "b", "cfg_weight": 2.0}, "cfg"),
        ({"start_pose": "a", "end_pose": "b", "cfg_scale": 5.0}, "cfg"),
        ({"start_pose": "a", "end_pose": "b", "cfg_scale": [2.0, 2.0]}, "cfg"),
        ({"start_pose": "a", "end_pose": "b", "num_samples": 2}, "num_samples"),
        ({"mode": "text_to_motion"}, "mode"),
    ],
)
def test_unsupported_features_return_400_with_feature_key(test_client, payload, expected_feature):
    client, _, _ = test_client
    resp = client.post("/generate", json=payload)
    assert resp.status_code == 400
    body = resp.json()
    assert "detail" in body
    assert body["unsupported_feature"] == expected_feature


def test_empty_optional_lists_treated_as_unset(test_client):
    client, _, _ = test_client
    pose_bytes = _make_pose_npz_bytes(_make_shifted_pose(dx=0.0, dz=0.0))
    assert client.post(
        "/poses/upload",
        data={"name": "empty_list_start", "frame": "0"},
        files={"file": ("start.npz", pose_bytes, "application/octet-stream")},
    ).status_code == 200
    assert client.post(
        "/poses/upload",
        data={"name": "empty_list_end", "frame": "0"},
        files={"file": ("end.npz", _make_pose_npz_bytes(_make_shifted_pose(dz=1.0)), "application/octet-stream")},
    ).status_code == 200

    resp = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "empty_list_start",
            "end_pose": "empty_list_end",
            "prompts": [],
            "durations": [],
            "constraints": [],
            "num_frames": 26,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-motion-num-frames"] == "26"


def test_loading_state_returns_503_and_path_traversal_blocked(test_client):
    client, _, engine = test_client

    # Path traversal blocked
    assert client.get("/files/..%2Fsecret.npz").status_code in (400, 404)

    # Loading state -> /health says loading, /generate returns 503
    api_server.set_engine(None)
    assert client.get("/health").json()["status"] == "loading"
    resp = client.post("/generate", json={"start_pose": "x", "end_pose": "y"})
    assert resp.status_code == 503
    api_server.set_engine(engine)


# ---------------------------------------------------------------------------
# 4. Multi-Frame Pose Slices, World Placement, Masks & Waypoints Tests
# ---------------------------------------------------------------------------


def _make_soma30_clip(num_frames: int = 8, arm_angle: float = 0.0) -> dict[str, np.ndarray]:
    """Build a smooth multi-frame SOMA-30 walking clip moving along +Z with slight Y bob."""
    frames = [
        _make_shifted_pose(
            dx=0.05 * t,
            dy=0.01 * float(np.sin(t)),
            dz=0.12 * t,
            yaw_rad=0.05 * t,
            arm_angle=arm_angle,
        )
        for t in range(num_frames)
    ]
    return {
        k: np.concatenate([f[k] for f in frames], axis=0)
        for k in ("posed_joints", "root_positions", "local_rot_mats", "global_rot_mats", "foot_contacts")
    }


def test_multiframe_pose_slice_upload_soma30_soma77_and_expansion(test_client):
    client, mock_session, _ = test_client

    # 1. Upload 4-frame SOMA-30 slice
    clip30 = _make_soma30_clip(num_frames=8)
    up30 = client.post(
        "/poses/upload",
        data={"name": "walk_ctx4", "frame": "2", "frame_count": "4"},
        files={"file": ("clip30.npz", _make_pose_npz_bytes(clip30), "application/octet-stream")},
    )
    assert up30.status_code == 200
    body30 = up30.json()
    assert body30["frame_count"] == 4
    assert body30["num_joints"] == 30
    assert body30["source_num_joints"] == 30

    # Verify saved .npz on disk has shape (4, 30, ...)
    saved30_path = api_server._STATE["poses_dir"] / "walk_ctx4.npz"
    with np.load(saved30_path, allow_pickle=False) as npz:
        assert npz["posed_joints"].shape == (4, 30, 3)
        assert npz["root_positions"].shape == (4, 3)
        np.testing.assert_allclose(npz["root_positions"], clip30["root_positions"][2:6], atol=1e-5)

    # 2. Upload 4-frame Kimodo SOMA-77 slice -> projected to (4, 30, ...)
    soma77_bytes, global_77, _ = _make_soma77_npz_bytes()
    up77 = client.post(
        "/poses/upload",
        data={"name": "kimodo_tgt4", "frame": "1", "frame_count": "4"},
        files={"file": ("kimodo.npz", soma77_bytes, "application/octet-stream")},
    )
    assert up77.status_code == 200
    assert up77.json()["frame_count"] == 4
    assert up77.json()["source_num_joints"] == 77
    saved77_path = api_server._STATE["poses_dir"] / "kimodo_tgt4.npz"
    with np.load(saved77_path, allow_pickle=False) as npz:
        assert npz["posed_joints"].shape == (4, 30, 3)
        assert npz["foot_contacts"].shape == (4, 4)
        rebuilt = local_to_global_rot_mats(npz["local_rot_mats"], SOMA_30_JOINT_PARENTS)
        thumb_30 = SOMA_30_JOINT_NAMES.index("LeftHandThumbEnd")
        thumb_77 = SOMA_77_JOINT_NAMES.index("LeftHandThumbEnd")
        np.testing.assert_allclose(rebuilt[:, thumb_30], global_77[1:5, thumb_77], atol=1e-5)

    # 3. Clean clamping when frame + frame_count exceeds clip length (5-frame SOMA-77, frame=3, count=4 -> 2 frames)
    up_clamp = client.post(
        "/poses/upload",
        data={"name": "clamped_slice", "frame": "3", "frame_count": "4"},
        files={"file": ("kimodo.npz", soma77_bytes, "application/octet-stream")},
    )
    assert up_clamp.status_code == 200
    assert up_clamp.json()["frame_count"] == 2

    # 4. Invalid frame_count (0 or 5) and out-of-range start frame return 400
    for bad_fc in ("0", "5"):
        bad = client.post(
            "/poses/upload",
            data={"name": "bad_fc", "frame": "0", "frame_count": bad_fc},
            files={"file": ("clip30.npz", _make_pose_npz_bytes(clip30), "application/octet-stream")},
        )
        assert bad.status_code == 400
    oob = client.post(
        "/poses/upload",
        data={"name": "oob_frame", "frame": "99", "frame_count": "2"},
        files={"file": ("clip30.npz", _make_pose_npz_bytes(clip30), "application/octet-stream")},
    )
    assert oob.status_code == 400

    # 5. Expanding 4-frame saved poses passed via start_pose & end_pose fills all 4 context & 4 target slots!
    mock_session.calls.clear()
    gen = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "walk_ctx4",
            "end_pose": "kimodo_tgt4",
            "num_frames": 30,
            "format": "links",
            "filename": "expanded_clip",
        },
    )
    assert gen.status_code == 200
    assert len(mock_session.calls) == 1
    feed = mock_session.calls[0]
    # All 4 context slots and all 4 target slots must be populated
    np.testing.assert_array_equal(feed["has_global_root_values"][0], [1, 1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(feed["has_local_poses"][0], [1, 1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(feed["has_local_root_values"][0], [1, 1, 1, 0, 1, 1, 1, 0])
    # Distinct context frames produce non-zero root linear velocities in slots 0..2
    assert float(np.linalg.norm(feed["local_root_values"][0, 0, 1:3])) > 0.5
    assert float(np.linalg.norm(feed["local_root_values"][0, 4, 1:3])) > 0.5

    # 6. POST /poses with frame_count=4 extracts multi-frame slice from output file
    save_multi = client.post(
        "/poses",
        json={"name": "out_slice4", "file": "expanded_clip.npz", "frame": 10, "frame_count": 4},
    )
    assert save_multi.status_code == 200
    assert save_multi.json()["frame_count"] == 4

    # 7. Exceeding 4 expanded frames (4 + 2 = 6) returns HTTP 400
    overflow = client.post(
        "/generate",
        json={
            "mode": "pose_continuation",
            "context_poses": ["walk_ctx4", "clamped_slice"],
            "num_frames": 24,
        },
    )
    assert overflow.status_code == 400


def test_transform_pose_world_math_and_placement_options(test_client):
    client, mock_session, _ = test_client

    # 1. Pure math verification on 4-frame clip with arm bend, initial offset, and motion
    clip = _make_soma30_clip(num_frames=4, arm_angle=0.45)
    orig_roots = clip["root_positions"].copy()
    orig_local_children = clip["local_rot_mats"][:, 1:].copy()
    orig_root_rots = clip["local_rot_mats"][:, 0].copy()
    orig_globals = clip["global_rot_mats"].copy()

    yaw = float(np.pi / 2.0)  # +90 deg CCW around +Y (+Z -> +X)
    target_xz = [4.0, -2.5]
    placed_ctx = transform_pose_world(clip, position_xz=target_xz, yaw=yaw, anchor_frame=-1)

    # Last frame (anchor_frame=-1) lands at exact target_xz; root Y preserved on EVERY frame
    np.testing.assert_allclose(placed_ctx["root_positions"][-1, [0, 2]], target_xz, atol=1e-5)
    np.testing.assert_allclose(placed_ctx["root_positions"][:, 1], orig_roots[:, 1], atol=1e-5)

    # Relative inter-frame displacement rotated rigidly by rot_y(yaw)
    r_yaw = rot_y_matrix(yaw)
    expected_disp = np.einsum("ij,tj->ti", r_yaw, np.diff(orig_roots, axis=0))
    actual_disp = np.diff(placed_ctx["root_positions"], axis=0)
    np.testing.assert_allclose(actual_disp, expected_disp, atol=1e-5)

    # Root local rot rotated by r_yaw; child local rots UNTOUCHED; global rots rotated by r_yaw
    np.testing.assert_allclose(
        placed_ctx["local_rot_mats"][:, 0],
        np.einsum("ij,tjk->tik", r_yaw, orig_root_rots),
        atol=1e-5,
    )
    np.testing.assert_allclose(placed_ctx["local_rot_mats"][:, 1:], orig_local_children, atol=1e-6)
    np.testing.assert_allclose(
        placed_ctx["global_rot_mats"],
        np.einsum("ij,tkjl->tkil", r_yaw, orig_globals),
        atol=1e-5,
    )
    # FK consistency check
    fk_posed, fk_glob = forward_kinematics(placed_ctx["root_positions"], placed_ctx["local_rot_mats"])
    np.testing.assert_allclose(placed_ctx["posed_joints"], fk_posed, atol=1e-4)
    np.testing.assert_allclose(placed_ctx["global_rot_mats"], fk_glob, atol=1e-5)

    # Target anchor_frame=0 lands FIRST frame at exact target_xz
    placed_tgt = transform_pose_world(clip, position_xz=[-1.0, 3.0], yaw=-0.6, anchor_frame=0)
    np.testing.assert_allclose(placed_tgt["root_positions"][0, [0, 2]], [-1.0, 3.0], atol=1e-5)
    np.testing.assert_allclose(placed_tgt["root_positions"][:, 1], orig_roots[:, 1], atol=1e-5)

    # 2. HTTP /generate with options.context_placement and options.target_placement
    assert client.post(
        "/poses/upload",
        data={"name": "place_ctx", "frame": "0", "frame_count": "4"},
        files={"file": ("clip.npz", _make_pose_npz_bytes(clip), "application/octet-stream")},
    ).status_code == 200
    assert client.post(
        "/poses/upload",
        data={"name": "place_tgt", "frame": "0", "frame_count": "1"},
        files={"file": ("tgt.npz", _make_pose_npz_bytes(_make_shifted_pose(arm_angle=-0.3)), "application/octet-stream")},
    ).status_code == 200

    mock_session.calls.clear()
    resp = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "place_ctx",
            "end_pose": "place_tgt",
            "num_frames": 30,
            "options": {
                "context_placement": {"position_xz": [1.5, -0.5], "yaw": 0.4},
                "target_placement": {"position_xz": [3.5, 2.0], "yaw": 1.2},
            },
        },
    )
    assert resp.status_code == 200
    with np.load(io.BytesIO(resp.content), allow_pickle=False) as npz:
        roots = npz["root_positions"]
        # Frame 0 anchored to last context frame placement (preserving last context frame's Y)
        np.testing.assert_allclose(roots[0, [0, 2]], [1.5, -0.5], atol=1e-4)
        assert abs(float(roots[0, 1]) - float(orig_roots[-1, 1])) < 1e-4
        # Frame -1 anchored to first target frame placement
        np.testing.assert_allclose(roots[-1, [0, 2]], [3.5, 2.0], atol=1e-4)


def test_conditioning_masks_root_only_steering_and_diff_gating(test_client):
    client, mock_session, _ = test_client

    # 1. Direct unit test of correct_generated_diff independent end_root / end_local_rots gating
    start = _make_shifted_pose(dx=0.0, dz=0.0, yaw_rad=0.0, arm_angle=0.6)
    end = _make_shifted_pose(dx=2.0, dz=1.0, yaw_rad=0.5, arm_angle=-0.5)
    T = 20
    raw_roots = np.linspace(start["root_positions"][0], np.array([0.5, 0.99, 0.2]), T).astype(np.float32)
    raw_rots = np.repeat(start["local_rot_mats"], T, axis=0)

    # End root ONLY (end_local_rots=None): end root snaps, end local rots remain untouched
    r_only_roots, r_only_rots = correct_generated_diff(
        raw_roots,
        raw_rots,
        start["root_positions"][0],
        start["local_rot_mats"][0],
        end_root=end["root_positions"][0],
        end_local_rots=None,
    )
    np.testing.assert_allclose(r_only_roots[-1], end["root_positions"][0], atol=1e-5)
    np.testing.assert_allclose(r_only_rots[-1], start["local_rot_mats"][0], atol=1e-4)

    # End rots ONLY (end_root=None): end rots snap, end root remains untouched
    p_only_roots, p_only_rots = correct_generated_diff(
        raw_roots,
        raw_rots,
        start["root_positions"][0],
        start["local_rot_mats"][0],
        end_root=None,
        end_local_rots=end["local_rot_mats"][0],
    )
    np.testing.assert_allclose(p_only_roots[-1], raw_roots[-1], atol=1e-5)
    np.testing.assert_allclose(p_only_rots[-1], end["local_rot_mats"][0], atol=1e-4)

    # 2. HTTP pose-only conditioning (condition_global_root=False, condition_local_root=False, condition_local_poses=True)
    ctx_pose = _make_shifted_pose(dx=0.0, dz=0.0, arm_angle=0.7)
    tgt_clip = _make_soma30_clip(num_frames=4, arm_angle=-0.6)
    # Shift target clip far away so we can tell whether root snapped to it
    tgt_far = transform_pose_world(tgt_clip, position_xz=[10.0, 10.0], anchor_frame=0)

    assert client.post(
        "/poses/upload",
        data={"name": "mask_ctx", "frame": "0"},
        files={"file": ("c.npz", _make_pose_npz_bytes(ctx_pose), "application/octet-stream")},
    ).status_code == 200
    assert client.post(
        "/poses/upload",
        data={"name": "mask_tgt4", "frame": "0", "frame_count": "4"},
        files={"file": ("t.npz", _make_pose_npz_bytes(tgt_far), "application/octet-stream")},
    ).status_code == 200

    mock_session.calls.clear()
    pose_only = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "mask_ctx",
            "end_pose": "mask_tgt4",
            "num_frames": 26,
            "post_processing": True,
            "options": {
                "condition_global_root": False,
                "condition_local_root": False,
                "condition_local_poses": True,
            },
        },
    )
    assert pose_only.status_code == 200
    feed = mock_session.calls[0]
    np.testing.assert_array_equal(feed["has_global_root_values"][0], [1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(feed["has_local_root_values"][0], [1, 1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(feed["has_local_poses"][0], [1, 1, 1, 1, 1, 1, 1, 1])
    with np.load(io.BytesIO(pose_only.content), allow_pickle=False) as npz:
        # Root must NOT be snapped to [10, 10] since condition_global_root=False
        assert float(np.linalg.norm(npz["root_positions"][-1, [0, 2]] - np.array([10.0, 10.0]))) > 5.0
        # Local arm rotation MUST match tgt_far[0] since condition_local_poses=True
        np.testing.assert_allclose(npz["local_rot_mats"][-1, 11], tgt_far["local_rot_mats"][0, 11], atol=1e-4)

    # 3. HTTP root-only steering (NO end_pose / target_poses; target_placement + condition_local_poses=False)
    mock_session.calls.clear()
    root_only = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "mask_ctx",
            "num_frames": 30,
            "post_processing": True,
            "options": {
                "target_placement": {"position_xz": [2.5, -1.5], "yaw": float(np.pi / 2.0)},
                "condition_global_root": True,
                "condition_local_poses": False,
            },
        },
    )
    assert root_only.status_code == 200
    rfeed = mock_session.calls[0]
    np.testing.assert_array_equal(rfeed["has_global_root_values"][0], [1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(rfeed["has_local_poses"][0], [1, 1, 1, 1, 0, 0, 0, 0])
    with np.load(io.BytesIO(root_only.content), allow_pickle=False) as npz:
        # End root lands at target_placement XZ and preserves context root Y
        np.testing.assert_allclose(npz["root_positions"][-1, [0, 2]], [2.5, -1.5], atol=1e-4)
        assert abs(float(npz["root_positions"][-1, 1]) - float(ctx_pose["root_positions"][0, 1])) < 1e-4
        # End arm local rotation was NOT snapped to identity neutral pose (kept ctx_pose's bent arm!)
        np.testing.assert_allclose(npz["local_rot_mats"][-1, 11], ctx_pose["local_rot_mats"][0, 11], atol=1e-4)

    # 4. Omitting end_pose with target_placement when condition_local_poses=True (default) must return 400
    bad_root = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "mask_ctx",
            "num_frames": 30,
            "options": {
                "target_placement": {"position_xz": [2.5, -1.5]},
            },
        },
    )
    assert bad_root.status_code == 400


def test_multibrick_waypoints_chaining_across_over_58_frames(test_client):
    client, mock_session, _ = test_client

    p_start = _make_shifted_pose(dx=0.0, dz=0.0, yaw_rad=0.0, arm_angle=0.2)
    p_mid = _make_shifted_pose(dx=0.0, dz=0.0, yaw_rad=0.0, arm_angle=0.9)
    p_end = _make_shifted_pose(dx=5.0, dz=0.0, yaw_rad=-0.4, arm_angle=-0.4)

    for name, pose in (("wp_start", p_start), ("wp_mid", p_mid), ("wp_end", p_end)):
        assert client.post(
            "/poses/upload",
            data={"name": name, "frame": "0"},
            files={"file": (f"{name}.npz", _make_pose_npz_bytes(pose), "application/octet-stream")},
        ).status_code == 200

    # 140 frames split as:
    #   Span 1: 0 -> 40 (len 40 <= 58 -> 1 brick): pose waypoint 'wp_mid' placed at [1.0, 2.0] with IK pins
    #   Span 2: 40 -> 110 (len 70 > 58 -> auto-subdivided into 2 bricks of 35 + 35): root-only waypoint at [3.5, 2.5]
    #   Span 3: 110 -> 140 (len 30 <= 58 -> 1 brick): final target 'wp_end' at [5.0, 0.0]
    mock_session.calls.clear()
    resp = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "wp_start",
            "end_pose": "wp_end",
            "num_frames": 140,
            "post_processing": True,
            "options": {
                "waypoints": [
                    {
                        "frame": 40,
                        "pose": "wp_mid",
                        "position_xz": [1.0, 2.0],
                        "yaw": 0.5,
                        "ik_pin_mask": [True, True, False, False],
                    },
                    {
                        "frame": 110,
                        "position_xz": [3.5, 2.5],
                        "yaw": -0.2,
                        "condition_local_poses": False,
                    },
                ],
            },
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-motion-num-frames"] == "140"
    # 1 brick (0..40) + 2 subdivided bricks (40..75, 75..110) + 1 brick (110..140) = 4 ONNX calls
    assert len(mock_session.calls) == 4
    # Brick 0 (wp1): full pose + global root conditioned
    assert int(mock_session.calls[0]["has_global_root_values"][0, 4]) == 1
    assert int(mock_session.calls[0]["has_local_poses"][0, 4]) == 1
    # Bricks 1 & 2 (span 2 subdivided for root-only wp2): global root conditioned, local poses masked out!
    assert int(mock_session.calls[1]["has_global_root_values"][0, 4]) == 1
    assert int(mock_session.calls[1]["has_local_poses"][0, 4]) == 0
    assert int(mock_session.calls[2]["has_global_root_values"][0, 4]) == 1
    assert int(mock_session.calls[2]["has_local_poses"][0, 4]) == 0
    # Brick 3 (final wp_end): full pose + global root conditioned
    assert int(mock_session.calls[3]["has_global_root_values"][0, 4]) == 1
    assert int(mock_session.calls[3]["has_local_poses"][0, 4]) == 1

    with np.load(io.BytesIO(resp.content), allow_pickle=False) as npz:
        roots = npz["root_positions"]
        locals_ = npz["local_rot_mats"]
        assert roots.shape == (140, 3)
        # Frame 0 matches start
        np.testing.assert_allclose(roots[0, [0, 2]], [0.0, 0.0], atol=1e-4)
        # Frame 39 (end of Span 1) lands at waypoint 1 placement [1.0, 2.0] with wp_mid's bent arm!
        np.testing.assert_allclose(roots[39, [0, 2]], [1.0, 2.0], atol=1e-4)
        np.testing.assert_allclose(locals_[39, 11], p_mid["local_rot_mats"][0, 11], atol=1e-4)
        # Frame 109 (end of Span 2) lands at waypoint 2 root placement [3.5, 2.5]!
        np.testing.assert_allclose(roots[109, [0, 2]], [3.5, 2.5], atol=1e-4)
        # Frame 139 (end of Span 3) lands at final target wp_end [5.0, 0.0]!
        np.testing.assert_allclose(roots[139, [0, 2]], [5.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(locals_[139, 11], p_end["local_rot_mats"][0, 11], atol=1e-4)

    # Waypoints-only inbetweening (no top-level end_pose, omitted frames auto-spaced)
    mock_session.calls.clear()
    resp_auto = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "wp_start",
            "num_frames": 90,
            "options": {
                "waypoints": [
                    {"position_xz": [1.5, 0.0]},
                    {"pose": "wp_end", "position_xz": [3.0, 1.0]},
                ],
            },
        },
    )
    assert resp_auto.status_code == 200
    assert resp_auto.headers["x-motion-num-frames"] == "90"
    assert len(mock_session.calls) == 2
    with np.load(io.BytesIO(resp_auto.content), allow_pickle=False) as npz:
        assert npz["root_positions"].shape == (90, 3)
        np.testing.assert_allclose(npz["root_positions"][44, [0, 2]], [1.5, 0.0], atol=1e-4)
        np.testing.assert_allclose(npz["root_positions"][89, [0, 2]], [3.0, 1.0], atol=1e-4)

    # Validation errors on malformed waypoints return 400
    dup = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "wp_start",
            "num_frames": 80,
            "options": {
                "waypoints": [
                    {"frame": 40, "position_xz": [1.0, 0.0]},
                    {"frame": 40, "position_xz": [2.0, 0.0]},
                ],
            },
        },
    )
    assert dup.status_code == 400

    empty_wp = client.post(
        "/generate",
        json={
            "mode": "pose_inbetweening",
            "start_pose": "wp_start",
            "num_frames": 80,
            "options": {"waypoints": [{"frame": 40}]},
        },
    )
    assert empty_wp.status_code == 400


def test_health_startup_heartbeat_and_motion_quant(test_client, monkeypatch):
    srv = api_server
    client, _, _ = test_client
    h_ready = client.get("/health").json()
    assert h_ready["status"] == "ready"
    assert h_ready["startup"]["stage"] == "ready"
    assert h_ready["quantization"] in ("fp32", "fp16")

    orig_engine = srv._STATE["engine"]
    try:
        srv._STATE["engine"] = None
        monkeypatch.setenv("MOTION_QUANT", "fp16")
        srv._set_startup("loading_model", "Downloading/loading MotionBricks...")
        h_load = client.get("/health").json()
        assert h_load["status"] == "loading"
        assert h_load["quantization"] == "fp16"
        assert h_load["startup"]["stage"] == "loading_model"

        srv._set_startup("error", "Startup failed: bad onnx", error="bad onnx")
        h_err = client.get("/health").json()
        assert h_err["status"] == "error"
        assert h_err["startup"]["error"] == "bad onnx"
    finally:
        srv._STATE["engine"] = orig_engine
        srv._set_startup("ready", "Ready")

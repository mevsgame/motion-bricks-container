"""FastAPI motion generation server for NVIDIA MotionBricks (motion-api/v1)."""

from __future__ import annotations

import io
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from motionbricks_engine import (
    AVAILABLE_MODELS,
    MAX_CHAINED_FRAMES,
    MotionBricksEngine,
)
from soma_skeleton import (
    MODEL_CONTEXT_SLOTS,
    MODEL_MIN_VALID_FRAMES,
    MODEL_TARGET_SLOTS,
    SOMA_30_FPS,
    SOMA_30_JOINT_NAMES,
    SOMA_30_JOINT_PARENTS,
    SOMA_30_NUM_JOINTS,
    SOMA_30_ROOT_IDX,
    extract_single_pose_frame,
    matrix_to_quat_xyzw,
)

PROVIDER_ID = "motion-bricks"
API_VERSION = "1.0"
SKELETON_NAME = "soma_30"
DEFAULT_MODEL_ID = "motionbricks-soma-rp-v1"
DEFAULT_NUM_FRAMES = 42

CAPABILITIES: dict[str, Any] = {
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
    "min_frames": MODEL_MIN_VALID_FRAMES,
    "max_frames": MAX_CHAINED_FRAMES,
    "default_num_frames": DEFAULT_NUM_FRAMES,
    "default_steps": None,
    "extra_params": [
        "allowed_token_counts",
        "heading_alignment",
        "transition_early_by_frames",
        "ik_pin_mask",
        "num_bricks",
    ],
}

COORDINATE_SYSTEM: dict[str, Any] = {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0,
}

POSE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_DEFAULT_OUTPUT_DIR = Path(os.environ.get("MOTIONBRICKS_OUTPUT_DIR") or "/data/outputs")

_STATE: dict[str, Any] = {
    "engine": None,
    "lock": threading.Lock(),
    "output_dir": _DEFAULT_OUTPUT_DIR,
    "poses_dir": _DEFAULT_OUTPUT_DIR / "poses",
}


def _ensure_dirs() -> tuple[Path, Path]:
    out_dir: Path = _STATE["output_dir"]
    poses_dir: Path = _STATE["poses_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    poses_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, poses_dir


def configure_storage(output_dir: Path) -> None:
    """Reconfigure output and poses directories (primarily for CLI/tests)."""
    _STATE["output_dir"] = Path(output_dir)
    _STATE["poses_dir"] = Path(output_dir) / "poses"
    _ensure_dirs()


def set_engine(engine: Optional[MotionBricksEngine]) -> None:
    """Inject or clear the active MotionBricksEngine instance."""
    _STATE["engine"] = engine


class UnsupportedFeatureError(Exception):
    """Raised when a caller requests a feature unsupported by MotionBricks."""

    def __init__(self, feature: str, detail: str) -> None:
        super().__init__(detail)
        self.feature = feature
        self.detail = detail


def _parse_model_and_precision() -> tuple[str, str]:
    model_env = os.environ.get("MOTIONBRICKS_MODEL", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    prec_env = os.environ.get("MOTIONBRICKS_PRECISION", "").strip().lower()
    if model_env.endswith("-fp16"):
        precision = prec_env or "fp16"
    elif model_env.endswith("-fp32"):
        precision = prec_env or "fp32"
    else:
        precision = prec_env or "fp32"
    if precision not in ("fp32", "fp16"):
        precision = "fp32"
    return model_env, precision


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_dirs()
    skip_load = os.environ.get("MOTIONBRICKS_SKIP_LOAD", "0").lower() in ("1", "true", "yes")
    if not skip_load and _STATE["engine"] is None:
        model_id, precision = _parse_model_and_precision()
        model_dir = Path(os.environ.get("MOTIONBRICKS_MODEL_DIR") or "/data/models")
        backend = os.environ.get("MOTIONBRICKS_BACKEND") or "cpu"
        auto_download = (os.environ.get("MOTIONBRICKS_AUTO_DOWNLOAD") or "1").lower() not in ("0", "false", "no")
        t0 = time.perf_counter()
        engine = MotionBricksEngine.from_model_dir(
            model_dir=model_dir,
            precision=precision,
            backend=backend,
            model_id=model_id,
            auto_download=auto_download,
        )
        _STATE["engine"] = engine
        print(
            f"[motion-bricks-api] Loaded {engine.model_id} on {engine.hardware.device} "
            f"({engine.hardware.backend}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    yield


app = FastAPI(
    title="MotionBricks Motion Generation API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(UnsupportedFeatureError)
async def _handle_unsupported_feature(_request: Request, exc: UnsupportedFeatureError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"detail": exc.detail, "unsupported_feature": exc.feature},
    )


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class PoseRef(BaseModel):
    file: str = Field(..., min_length=1, description="Filename of an existing .npz in /data/outputs.")
    frame: int = Field(0, description="Frame index to extract (supports negative indices like -1).")


PoseSpec = Union[str, PoseRef]


class SavePoseRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="Pose name (alphanumeric, _, -).")
    file: str = Field(..., min_length=1, description="Filename of an existing .npz in /data/outputs.")
    frame: int = Field(0, description="Frame index to extract (supports negative indices like -1).")


class GenerateRequest(BaseModel):
    mode: Optional[str] = Field(
        None,
        description="Generation mode: 'pose_inbetweening' (default) or 'pose_continuation'.",
    )
    prompt: Optional[str] = Field(None, description="Unsupported by MotionBricks (returns HTTP 400).")
    prompts: Optional[list[str]] = Field(None, description="Unsupported by MotionBricks (returns HTTP 400).")
    duration: Optional[float] = Field(None, gt=0.0, description="Desired duration in seconds (0.6 - 15.0).")
    durations: Optional[list[float]] = Field(None, description="Unsupported by MotionBricks (returns HTTP 400).")
    num_frames: Optional[Union[int, list[int]]] = Field(
        None,
        description="Desired frame count (18 - 450; default 42).",
    )
    num_samples: int = Field(1, description="Number of samples (MotionBricks supports 1 only).")
    seed: Optional[int] = Field(None, description="Unsupported by MotionBricks (deterministic argmax ONNX).")
    steps: Optional[int] = Field(None, description="Unsupported by MotionBricks (returns HTTP 400).")
    diffusion_steps: Optional[int] = Field(None, description="Legacy alias for steps (unsupported).")
    cfg_weight: Optional[Union[float, list[float]]] = Field(None, description="Unsupported by MotionBricks.")
    cfg_scale: Optional[Union[float, list[float]]] = Field(None, description="Alias for cfg_weight (unsupported).")
    post_processing: Optional[bool] = Field(
        None,
        description="Apply endpoint diff correction (default True).",
    )
    start_pose: Optional[PoseSpec] = Field(
        None,
        description="Single context pose (saved pose name or {file, frame}); fallback when context_poses is omitted.",
    )
    end_pose: Optional[PoseSpec] = Field(
        None,
        description="Single target pose (saved pose name or {file, frame}); fallback when target_poses is omitted.",
    )
    context_poses: Optional[list[PoseSpec]] = Field(
        None,
        description="1 to 4 context poses at 30 Hz (saved pose names or {file, frame}).",
    )
    target_poses: Optional[list[PoseSpec]] = Field(
        None,
        description="1 to 4 target poses at 30 Hz for pose_inbetweening (saved pose names or {file, frame}).",
    )
    constraints: Optional[list[dict[str, Any]]] = Field(
        None,
        description="Unsupported by MotionBricks (returns HTTP 400).",
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Provider-specific extras: allowed_token_counts, heading_alignment, "
            "transition_early_by_frames, ik_pin_mask, num_bricks."
        ),
    )
    format: str = Field(
        "npz",
        description="Response format: 'npz' (default), 'links', or 'json'. ('bvh' returns HTTP 400.)",
    )
    filename: Optional[str] = Field(None, description="Optional filename stem for saved outputs.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_pose_name(name: str) -> str:
    if not POSE_NAME_RE.match(name):
        raise HTTPException(
            status_code=400,
            detail="Invalid pose name. Use 1-64 characters matching [a-zA-Z0-9_-].",
        )
    return name


def _validate_safe_filename(filename: str) -> str:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return filename


def _validate_output_npz(filename: str) -> Path:
    _validate_safe_filename(filename)
    out_dir, _ = _ensure_dirs()
    target = (out_dir / filename).resolve()
    if target.parent != out_dir.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Output file not found: {filename}")
    if target.suffix != ".npz":
        raise HTTPException(status_code=400, detail="Pose extraction requires a .npz file.")
    return target


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read .npz file '{path.name}': {exc}") from exc


def _detect_raw_joint_count(raw: dict[str, np.ndarray]) -> Optional[int]:
    for key, frame_ndim in (("local_rot_mats", 3), ("global_rot_mats", 3), ("posed_joints", 2)):
        if key in raw:
            arr = np.asarray(raw[key])
            if arr.ndim == frame_ndim:
                return int(arr.shape[0])
            if arr.ndim == frame_ndim + 1:
                return int(arr.shape[1])
    return None


def _save_canonical_npz_bytes(motion: dict[str, np.ndarray]) -> bytes:
    """Serialize strictly numeric canonical SOMA-30 arrays to uncompressed .npz bytes."""
    buf = io.BytesIO()
    payload: dict[str, np.ndarray] = {
        "posed_joints": np.asarray(motion["posed_joints"], dtype=np.float32),
        "root_positions": np.asarray(motion["root_positions"], dtype=np.float32),
        "local_rot_mats": np.asarray(motion["local_rot_mats"], dtype=np.float32),
        "global_rot_mats": np.asarray(motion["global_rot_mats"], dtype=np.float32),
    }
    if "foot_contacts" in motion:
        payload["foot_contacts"] = np.asarray(motion["foot_contacts"], dtype=bool)
    np.savez(buf, **payload)
    return buf.getvalue()


def _save_canonical_npz_file(path: Path, motion: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_save_canonical_npz_bytes(motion))


def _resolve_pose_spec(spec: PoseSpec, rest_local_offsets: Optional[np.ndarray]) -> dict[str, np.ndarray]:
    _, poses_dir = _ensure_dirs()
    if isinstance(spec, str):
        valid_name = _validate_pose_name(spec)
        target = (poses_dir / f"{valid_name}.npz").resolve()
        if target.parent != poses_dir.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Saved pose not found: {valid_name}")
        raw = _load_npz_dict(target)
        frame_idx = 0
    else:
        target = _validate_output_npz(spec.file)
        raw = _load_npz_dict(target)
        frame_idx = spec.frame

    try:
        return extract_single_pose_frame(raw, frame=frame_idx, rest_local_offsets=rest_local_offsets)
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_num_frames(req: GenerateRequest) -> int:
    if req.duration is not None and req.num_frames is not None:
        raise HTTPException(status_code=400, detail="Specify at most one of 'duration' or 'num_frames'.")
    if isinstance(req.num_frames, list):
        raise UnsupportedFeatureError(
            "multi_prompt",
            "MotionBricks does not support per-prompt frame lists; provide a single integer num_frames.",
        )
    if req.num_frames is not None:
        frames = int(req.num_frames)
    elif req.duration is not None:
        frames = int(round(float(req.duration) * SOMA_30_FPS))
    else:
        frames = DEFAULT_NUM_FRAMES

    if not MODEL_MIN_VALID_FRAMES <= frames <= MAX_CHAINED_FRAMES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Requested num_frames={frames} is outside the supported range "
                f"[{MODEL_MIN_VALID_FRAMES}, {MAX_CHAINED_FRAMES}]."
            ),
        )
    return frames


def _validate_request_capabilities(req: GenerateRequest) -> str:
    if req.prompt is not None:
        raise UnsupportedFeatureError(
            "prompt",
            "MotionBricks is a pose-conditioned motion model and does not support text prompts.",
        )
    if req.prompts:
        raise UnsupportedFeatureError(
            "prompts",
            "MotionBricks is a pose-conditioned motion model and does not support text prompts.",
        )
    if req.durations:
        raise UnsupportedFeatureError(
            "durations",
            "MotionBricks does not support multi-prompt 'durations' lists.",
        )
    if req.constraints:
        raise UnsupportedFeatureError(
            "constraints",
            "MotionBricks does not support Kimodo trajectory/keyframe constraints; use context_poses/target_poses.",
        )
    if req.format == "bvh" or bool((req.options or {}).get("include_bvh", False)):
        raise UnsupportedFeatureError(
            "bvh",
            "MotionBricks does not export .bvh; request format='npz', 'links', or 'json'.",
        )
    if req.format not in CAPABILITIES["formats"]:
        raise UnsupportedFeatureError(
            "format",
            f"Unsupported format '{req.format}'. Supported formats: {CAPABILITIES['formats']}.",
        )
    if req.num_samples != 1:
        raise UnsupportedFeatureError(
            "num_samples",
            "MotionBricks ONNX inference is deterministic and supports num_samples=1 only.",
        )
    if req.seed is not None:
        raise UnsupportedFeatureError(
            "seed",
            "MotionBricks ONNX inference uses deterministic argmax token selection and does not accept a seed.",
        )
    if req.steps is not None or req.diffusion_steps is not None:
        raise UnsupportedFeatureError(
            "steps",
            "MotionBricks uses a fixed masked-token unmasking schedule baked into ONNX and does not accept steps.",
        )
    if req.cfg_weight is not None or req.cfg_scale is not None:
        raise UnsupportedFeatureError(
            "cfg",
            "MotionBricks does not use classifier-free guidance (cfg_weight/cfg_scale).",
        )

    mode = req.mode or CAPABILITIES["default_mode"]
    if mode not in CAPABILITIES["modes"]:
        raise UnsupportedFeatureError(
            "mode",
            f"Unsupported mode '{mode}'. Supported modes: {CAPABILITIES['modes']}.",
        )
    return mode


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    engine: Optional[MotionBricksEngine] = _STATE["engine"]
    if engine is None:
        model_id, _ = _parse_model_and_precision()
        backend = os.environ.get("MOTIONBRICKS_BACKEND") or "cpu"
        return {
            "status": "loading",
            "api_version": API_VERSION,
            "provider": PROVIDER_ID,
            "model": model_id,
            "available_models": AVAILABLE_MODELS,
            "device": "cpu",
            "backend": backend,
            "gpu": "loading",
            "fps": SOMA_30_FPS,
            "num_joints": SOMA_30_NUM_JOINTS,
            "vram_allocated_mb": 0.0,
            "vram_total_mb": 0.0,
            "capabilities": CAPABILITIES,
        }

    hw = engine.hardware
    return {
        "status": "ready",
        "api_version": API_VERSION,
        "provider": PROVIDER_ID,
        "model": engine.model_id,
        "available_models": AVAILABLE_MODELS,
        "device": hw.device,
        "backend": hw.backend,
        "gpu": hw.gpu,
        "fps": SOMA_30_FPS,
        "num_joints": SOMA_30_NUM_JOINTS,
        "vram_allocated_mb": round(float(hw.vram_allocated_mb), 1),
        "vram_total_mb": round(float(hw.vram_total_mb), 1),
        "capabilities": CAPABILITIES,
    }


@app.get("/skeleton")
def skeleton():
    return {
        "skeleton_name": SKELETON_NAME,
        "fps": SOMA_30_FPS,
        "num_joints": SOMA_30_NUM_JOINTS,
        "root_idx": SOMA_30_ROOT_IDX,
        "joint_names": SOMA_30_JOINT_NAMES,
        "joint_parents": SOMA_30_JOINT_PARENTS,
        "coordinate_system": COORDINATE_SYSTEM,
        "constraint_types": [],
        "end_effector_presets": {},
    }


@app.get("/files")
def list_files():
    out_dir, _ = _ensure_dirs()
    files = sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.suffix == ".npz")
    return {"output_dir": str(out_dir), "files": files}


@app.get("/files/{filename}")
def download_file(filename: str):
    _validate_safe_filename(filename)
    out_dir, _ = _ensure_dirs()
    target = (out_dir / filename).resolve()
    if target.parent != out_dir.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path=target, media_type="application/octet-stream", filename=target.name)


@app.get("/poses")
def list_poses():
    _, poses_dir = _ensure_dirs()
    poses = [
        {"name": p.stem, "file": p.name}
        for p in sorted(poses_dir.iterdir(), key=lambda path: path.stem)
        if p.is_file() and p.suffix == ".npz"
    ]
    return {"poses_dir": str(poses_dir), "poses": poses}


@app.post("/poses")
def save_pose(req: SavePoseRequest):
    valid_name = _validate_pose_name(req.name)
    source_path = _validate_output_npz(req.file)
    raw = _load_npz_dict(source_path)
    source_joints = _detect_raw_joint_count(raw)

    engine: Optional[MotionBricksEngine] = _STATE["engine"]
    rest_offsets = engine.rest_local_offsets if engine is not None else None
    try:
        single = extract_single_pose_frame(raw, frame=req.frame, rest_local_offsets=rest_offsets)
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _, poses_dir = _ensure_dirs()
    target = poses_dir / f"{valid_name}.npz"
    _save_canonical_npz_file(target, single)
    return {
        "name": valid_name,
        "file": target.name,
        "source_file": req.file,
        "frame": req.frame,
        "num_joints": SOMA_30_NUM_JOINTS,
        "source_num_joints": source_joints,
    }


@app.post("/poses/upload")
async def upload_pose(
    name: str = Form(...),
    file: UploadFile = File(...),
    frame: int = Form(0),
):
    valid_name = _validate_pose_name(name)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            raw = {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .npz file: {exc}") from exc

    source_joints = _detect_raw_joint_count(raw)
    engine: Optional[MotionBricksEngine] = _STATE["engine"]
    rest_offsets = engine.rest_local_offsets if engine is not None else None
    try:
        single = extract_single_pose_frame(raw, frame=frame, rest_local_offsets=rest_offsets)
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _, poses_dir = _ensure_dirs()
    target = poses_dir / f"{valid_name}.npz"
    _save_canonical_npz_file(target, single)
    return {
        "name": valid_name,
        "file": target.name,
        "frame": frame,
        "num_joints": SOMA_30_NUM_JOINTS,
        "source_num_joints": source_joints,
    }


@app.delete("/poses/{name}")
def delete_pose(name: str):
    valid_name = _validate_pose_name(name)
    _, poses_dir = _ensure_dirs()
    target = (poses_dir / f"{valid_name}.npz").resolve()
    if target.parent != poses_dir.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Saved pose not found: {valid_name}")
    target.unlink()
    return {"deleted": valid_name}


@app.post("/generate")
def generate(req: GenerateRequest, request: Request):
    # Check unsupported capabilities before readiness so contract errors are immediate & clear
    mode = _validate_request_capabilities(req)

    engine: Optional[MotionBricksEngine] = _STATE["engine"]
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    num_frames = _resolve_num_frames(req)

    # Resolve context_poses (falls back to [start_pose])
    ctx_specs: list[PoseSpec]
    if req.context_poses is not None and len(req.context_poses) > 0:
        ctx_specs = list(req.context_poses)
    elif req.start_pose is not None:
        ctx_specs = [req.start_pose]
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide 'context_poses' (1-4 poses) or 'start_pose' to condition MotionBricks.",
        )

    if len(ctx_specs) > MODEL_CONTEXT_SLOTS:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MODEL_CONTEXT_SLOTS} context_poses are supported, got {len(ctx_specs)}.",
        )

    # Resolve target_poses (falls back to [end_pose])
    tgt_specs: list[PoseSpec]
    if req.target_poses is not None and len(req.target_poses) > 0:
        tgt_specs = list(req.target_poses)
    elif req.end_pose is not None:
        tgt_specs = [req.end_pose]
    else:
        tgt_specs = []

    if mode == "pose_inbetweening" and len(tgt_specs) == 0:
        raise HTTPException(
            status_code=400,
            detail="mode='pose_inbetweening' requires 'target_poses' (1-4 poses) or 'end_pose'.",
        )
    if len(tgt_specs) > MODEL_TARGET_SLOTS:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MODEL_TARGET_SLOTS} target_poses are supported, got {len(tgt_specs)}.",
        )

    context_poses = [_resolve_pose_spec(s, engine.rest_local_offsets) for s in ctx_specs]
    target_poses = (
        [_resolve_pose_spec(s, engine.rest_local_offsets) for s in tgt_specs]
        if mode == "pose_inbetweening"
        else []
    )

    # Parse provider-specific options
    opts = req.options or {}
    heading_raw = opts.get("heading_alignment", (1.0, 0.0))
    if not isinstance(heading_raw, (list, tuple)) or len(heading_raw) != 2:
        raise HTTPException(status_code=400, detail="options.heading_alignment must be a 2-element [hx, hz] list.")
    heading_alignment = (float(heading_raw[0]), float(heading_raw[1]))

    allowed_tokens = opts.get("allowed_token_counts")
    if allowed_tokens is not None:
        if not isinstance(allowed_tokens, (list, tuple)) or len(allowed_tokens) == 0:
            raise HTTPException(status_code=400, detail="options.allowed_token_counts must be a non-empty list of ints.")
        allowed_tokens = [int(t) for t in allowed_tokens]

    transition_early = int(opts.get("transition_early_by_frames", 0))
    ik_pin_mask = opts.get("ik_pin_mask")
    num_bricks = opts.get("num_bricks")
    if num_bricks is not None:
        num_bricks = int(num_bricks)
        if num_bricks < 1 or num_bricks > 25:
            raise HTTPException(status_code=400, detail="options.num_bricks must be between 1 and 25.")

    post_processing = True if req.post_processing is None else bool(req.post_processing)

    with _STATE["lock"]:
        t0 = time.perf_counter()
        try:
            output = engine.generate(
                mode=mode,
                context_poses=context_poses,
                target_poses=target_poses,
                num_frames=num_frames,
                post_processing=post_processing,
                heading_alignment=heading_alignment,
                allowed_token_counts=allowed_tokens,
                transition_early_by_frames=transition_early,
                ik_pin_mask=ik_pin_mask,
                num_bricks=num_bricks,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    actual_frames = int(output["posed_joints"].shape[0])
    headers = {
        "X-Generation-Time-Ms": f"{elapsed_ms:.1f}",
        "X-Motion-Provider": PROVIDER_ID,
        "X-Motion-Model": engine.model_id,
        "X-Motion-Fps": f"{SOMA_30_FPS:.1f}",
        "X-Motion-Num-Frames": str(actual_frames),
        "X-Motion-Skeleton": SKELETON_NAME,
    }

    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", req.filename) if req.filename else ""
    if not stem:
        stem = f"motion_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    if req.format == "npz":
        payload_bytes = _save_canonical_npz_bytes(output)
        dl_headers = {**headers, "Content-Disposition": f'attachment; filename="{stem}.npz"'}
        return Response(content=payload_bytes, media_type="application/octet-stream", headers=dl_headers)

    if req.format == "links":
        out_dir, _ = _ensure_dirs()
        npz_name = f"{stem}.npz"
        _save_canonical_npz_file(out_dir / npz_name, output)
        base = str(request.base_url).rstrip("/")
        return JSONResponse(
            content={
                "id": stem,
                "provider": PROVIDER_ID,
                "model": engine.model_id,
                "fps": SOMA_30_FPS,
                "num_frames": actual_frames,
                "generation_time_ms": round(elapsed_ms, 1),
                "npz_url": f"{base}/files/{npz_name}",
                "local_npz": npz_name,
                "bvh_url": None,
                "local_bvh": None,
            },
            headers=headers,
        )

    # format == "json"
    quats_xyzw = matrix_to_quat_xyzw(output["local_rot_mats"])
    return JSONResponse(
        content={
            "id": stem,
            "provider": PROVIDER_ID,
            "model": engine.model_id,
            "fps": SOMA_30_FPS,
            "num_frames": actual_frames,
            "generation_time_ms": round(elapsed_ms, 1),
            "joint_names": SOMA_30_JOINT_NAMES,
            "joint_parents": SOMA_30_JOINT_PARENTS,
            "root_positions": np.round(output["root_positions"], 5).tolist(),
            "posed_joints": np.round(output["posed_joints"], 5).tolist(),
            "local_rot_quats_xyzw": np.round(quats_xyzw, 5).tolist(),
            "foot_contacts": output["foot_contacts"].tolist(),
        },
        headers=headers,
    )


if __name__ == "__main__":
    host = os.environ.get("MOTIONBRICKS_HOST") or "0.0.0.0"
    port = int(os.environ.get("MOTIONBRICKS_PORT") or "8002")
    uvicorn.run(app, host=host, port=port, log_level="info")

"""CLI entrypoint for offline MotionBricks SOMA-30 motion generation."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from model_downloader import DEFAULT_MODEL_DIR, DEFAULT_PRECISION, ensure_soma_models
from motionbricks_engine import MAX_CHAINED_FRAMES, MotionBricksEngine
from soma_skeleton import (
    MODEL_MIN_VALID_FRAMES,
    SOMA_30_FPS,
    default_rest_pose,
    extract_single_pose_frame,
)


def _load_pose_arg(spec: str, rest_offsets: np.ndarray) -> dict[str, np.ndarray]:
    """Parse 'path.npz' or 'path.npz:frame' into a single-frame SOMA-30 pose dict."""
    if ":" in spec and not Path(spec).exists():
        path_str, frame_str = spec.rsplit(":", 1)
        frame = int(frame_str)
    else:
        path_str, frame = spec, 0

    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Pose file not found: {path}")
    with np.load(path, allow_pickle=False) as npz:
        raw = {k: np.asarray(npz[k]) for k in npz.files}
    return extract_single_pose_frame(raw, frame=frame, rest_local_offsets=rest_offsets)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run NVIDIA MotionBricks (SOMA-30) pose-conditioned generation offline."
    )
    parser.add_argument(
        "--mode",
        choices=("pose_inbetweening", "pose_continuation"),
        default="pose_inbetweening",
        help="Generation mode (default: pose_inbetweening).",
    )
    parser.add_argument(
        "--context",
        nargs="+",
        help="1 to 4 context pose .npz files (optional ':frame' suffix, supports SOMA-30 & Kimodo SOMA-77).",
    )
    parser.add_argument(
        "--target",
        nargs="+",
        help="1 to 4 target pose .npz files for pose_inbetweening (optional ':frame' suffix).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=42,
        help=f"Desired output frame count ({MODEL_MIN_VALID_FRAMES}-{MAX_CHAINED_FRAMES}, default: 42).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds (overrides --num-frames at 30 FPS).",
    )
    parser.add_argument(
        "--no-post-processing",
        action="store_true",
        help="Disable endpoint diff correction.",
    )
    parser.add_argument(
        "--heading-alignment",
        type=float,
        nargs=2,
        default=(1.0, 0.0),
        metavar=("HX", "HZ"),
        help="Model-space heading alignment vector (default: 1.0 0.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("MOTIONBRICKS_OUTPUT_DIR") or "/data/outputs") / "motion_cli.npz",
        help="Output .npz path.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory holding downloaded ONNX models and rig assets.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default=DEFAULT_PRECISION if DEFAULT_PRECISION in ("fp32", "fp16") else "fp32",
        help="ONNX precision variant (default: fp32).",
    )
    parser.add_argument(
        "--backend",
        choices=("cuda", "xpu", "cpu"),
        default=os.environ.get("MOTIONBRICKS_BACKEND") or "cpu",
        help="Execution backend (default: $MOTIONBRICKS_BACKEND or cpu).",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download models/assets into --model-dir and exit.",
    )
    args = parser.parse_args(argv)

    if args.download_only:
        paths = ensure_soma_models(model_dir=args.model_dir, precision=args.precision)
        print(f"[motionbricks-cli] Models ready: {paths['onnx']}")
        return

    num_frames = int(round(args.duration * SOMA_30_FPS)) if args.duration is not None else args.num_frames
    engine = MotionBricksEngine.from_model_dir(
        model_dir=args.model_dir,
        precision=args.precision,
        backend=args.backend,
    )

    if args.context:
        context_poses = [_load_pose_arg(s, engine.rest_local_offsets) for s in args.context]
    else:
        print("[motionbricks-cli] No --context supplied; using default standing SOMA-30 rest pose.", flush=True)
        context_poses = [default_rest_pose(rest_local_offsets=engine.rest_local_offsets)]

    target_poses: list[dict[str, np.ndarray]] = []
    if args.mode == "pose_inbetweening":
        if args.target:
            target_poses = [_load_pose_arg(s, engine.rest_local_offsets) for s in args.target]
        else:
            # Shift default rest pose forward +1.0 m along +Z for quick smoke testing
            tgt = default_rest_pose(rest_local_offsets=engine.rest_local_offsets)
            tgt["root_positions"][:, 2] += 1.0
            tgt["posed_joints"][:, :, 2] += 1.0
            print("[motionbricks-cli] No --target supplied; using +1.0m +Z rest target pose.", flush=True)
            target_poses = [tgt]

    t0 = time.perf_counter()
    result = engine.generate(
        mode=args.mode,
        context_poses=context_poses,
        target_poses=target_poses,
        num_frames=num_frames,
        post_processing=not args.no_post_processing,
        heading_alignment=(args.heading_alignment[0], args.heading_alignment[1]),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **result)
    print(
        f"[motionbricks-cli] Generated {result['posed_joints'].shape[0]} frames "
        f"({args.mode}) in {elapsed_ms:.1f} ms -> {args.output}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])

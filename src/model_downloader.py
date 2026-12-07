"""Download MotionBricks ONNX models and SOMA skeleton assets into /data/models.

Licensing notice:
- Model weights (nvidia/MotionBricks on Hugging Face & pre-exported ONNX files in
  NVlabs/motionbricks) are governed by the NVIDIA Open Model License Agreement.
- Upstream sample motion clips (assets/motions/, NVIDIA Sample Data Evaluation License)
  are intentionally NOT downloaded by this script.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_MODEL_DIR = Path(os.environ.get("MOTIONBRICKS_MODEL_DIR") or "/data/models")
DEFAULT_PRECISION = (os.environ.get("MOTIONBRICKS_PRECISION") or "fp32").lower()

HF_REPO_ID = "nvidia/MotionBricks"
HF_SOMA_JOINTS_FILE = (
    "soma/soma-v6-nova-4n8g-ea43dd8-fp32-v1/"
    "vqvae-v6-soma-nova-4n8g-ea43dd8-fp32-v1/version_0/skeleton/joints.npy"
)

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/NVlabs/motionbricks/main"
GITHUB_MEDIA_BASE = "https://media.githubusercontent.com/media/NVlabs/motionbricks/main"

ONNX_FILENAMES: dict[str, str] = {
    "fp32": "mmm_v6_soma_fp32.onnx",
    "fp16": "mmm_v6_soma_fp16.onnx",
}

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(len(LFS_POINTER_PREFIX))
        return head.startswith(LFS_POINTER_PREFIX)
    except OSError:
        return False


def _download_url(url: str, dest: Path, min_bytes: int = 16, token: Optional[str] = None) -> Path:
    """Stream-download a URL atomically to `dest` and reject Git LFS pointer stubs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    headers = {"User-Agent": "motion-bricks-container/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    print(f"[downloader] Fetching {url} -> {dest}", flush=True)
    total_written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            content_len = resp.headers.get("Content-Length")
            expected = int(content_len) if content_len and content_len.isdigit() else None
            chunk_size = 4 * 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                total_written += len(chunk)
                if expected and expected > 10 * 1024 * 1024:
                    pct = 100.0 * total_written / expected
                    print(
                        f"\r[downloader]   {dest.name}: {total_written / (1024**2):.1f} / "
                        f"{expected / (1024**2):.1f} MiB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
            if expected and expected > 10 * 1024 * 1024:
                print("", flush=True)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    if _is_lfs_pointer(tmp):
        tmp.unlink()
        raise RuntimeError(
            f"Downloaded Git LFS pointer stub instead of binary payload from {url}."
        )
    if total_written < min_bytes:
        tmp.unlink()
        raise RuntimeError(
            f"Downloaded file {dest.name} is unexpectedly small ({total_written} bytes < {min_bytes})."
        )

    tmp.replace(dest)
    print(f"[downloader] Saved {dest} ({total_written / (1024**2):.2f} MiB)", flush=True)
    return dest


def resolve_model_paths(
    model_dir: Path = DEFAULT_MODEL_DIR,
    precision: str = DEFAULT_PRECISION,
) -> dict[str, Path]:
    """Return expected local paths for the SOMA ONNX model and auxiliary rig assets."""
    prec = precision.lower()
    if prec not in ONNX_FILENAMES:
        raise ValueError(f"Unsupported precision '{precision}'. Expected 'fp32' or 'fp16'.")
    soma_dir = Path(model_dir) / "soma"
    return {
        "soma_dir": soma_dir,
        "onnx": soma_dir / ONNX_FILENAMES[prec],
        "contract_json": soma_dir / "soma_n1.json",
        "rig_npz": soma_dir / "soma_model_rig.npz",
        "joints_npy": soma_dir / "joints.npy",
    }


def _file_ready(path: Path, min_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= min_bytes and not _is_lfs_pointer(path)


def ensure_soma_models(
    model_dir: Path = DEFAULT_MODEL_DIR,
    precision: str = DEFAULT_PRECISION,
    local_only: Optional[bool] = None,
    download_safetensors: bool = False,
) -> dict[str, Path]:
    """Ensure SOMA ONNX model, soma_model_rig.npz, soma_n1.json, and joints.npy exist locally.

    Respects `LOCAL_CACHE=true` to run fully offline after initial download.
    """
    if local_only is None:
        local_only = os.environ.get("LOCAL_CACHE", "false").lower() in ("1", "true", "yes")

    paths = resolve_model_paths(model_dir=model_dir, precision=precision)
    paths["soma_dir"].mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None

    onnx_name = ONNX_FILENAMES[precision.lower()]
    downloads: list[tuple[Path, str, int, Optional[str]]] = [
        (
            paths["onnx"],
            f"{GITHUB_MEDIA_BASE}/motionbricks/assets/onnx/soma/{onnx_name}",
            10 * 1024 * 1024,  # real ONNX models are ~380 MB (fp16) or ~758 MB (fp32)
            None,
        ),
        (
            paths["contract_json"],
            f"{GITHUB_RAW_BASE}/motionbricks/assets/onnx/soma/soma_n1.json",
            100,
            None,
        ),
        (
            paths["rig_npz"],
            f"{GITHUB_MEDIA_BASE}/tools/onnx/assets/soma_model_rig.npz",
            500,
            None,
        ),
        (
            paths["joints_npy"],
            f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{HF_SOMA_JOINTS_FILE}",
            256,
            hf_token,
        ),
    ]

    for dest, url, min_bytes, token in downloads:
        if _file_ready(dest, min_bytes):
            continue
        if local_only:
            raise FileNotFoundError(
                f"Required model asset missing in LOCAL_CACHE mode: {dest}. "
                "Run './motion-bricks-ctl download-models' first."
            )
        _download_url(url, dest, min_bytes=min_bytes, token=token)

    if download_safetensors and not local_only:
        from huggingface_hub import snapshot_download

        sf_dir = Path(model_dir) / "hf_safetensors"
        print(f"[downloader] Downloading {HF_REPO_ID} (soma/) SafeTensors into {sf_dir}", flush=True)
        snapshot_download(
            repo_id=HF_REPO_ID,
            allow_patterns=["soma/**"],
            local_dir=str(sf_dir),
            token=hf_token,
        )

    return paths


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download MotionBricks SOMA ONNX models and rig assets into /data/models."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Target directory for downloaded models (default: $MOTIONBRICKS_MODEL_DIR or /data/models).",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "all"),
        default=DEFAULT_PRECISION if DEFAULT_PRECISION in ("fp32", "fp16") else "fp32",
        help="ONNX precision variant to download (fp32 ~758 MB, fp16 ~380 MB, or all).",
    )
    parser.add_argument(
        "--with-safetensors",
        action="store_true",
        help="Also download raw FP32 SafeTensors checkpoints from nvidia/MotionBricks on Hugging Face.",
    )
    args = parser.parse_args(argv)

    precisions = ("fp32", "fp16") if args.precision == "all" else (args.precision,)
    for idx, prec in enumerate(precisions):
        paths = ensure_soma_models(
            model_dir=args.model_dir,
            precision=prec,
            local_only=False,
            download_safetensors=args.with_safetensors and idx == 0,
        )
        print(f"[downloader] Ready ({prec}): {paths['onnx']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

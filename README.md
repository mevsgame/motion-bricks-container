# motion-bricks-container

Containerized **NVIDIA MotionBricks** (`nvidia/MotionBricks` / `NVlabs/motionbricks`) real-time **pose-conditioned motion inbetweening & continuation** FastAPI server and CLI implementing the **`motion-api/v1`** wire contract.

- **Slim pure-NumPy + ONNX Runtime stack** — no PyTorch, Warp, Newton, `pyglet`, `imgui-bundle`, or `usd-core` bloat.
- **Cross-platform execution:**
  - **NVIDIA CUDA** via `Containerfile.cuda` (`onnxruntime-gpu`, optional TensorRT EP with persistent `/data/trt_cache`).
  - **Intel Arc / iGPU (XPU)** via `Containerfile.xpu` (`onnxruntime-openvino` on Arch Linux + `intel-compute-runtime`).
  - **CPU fallback** via `--profile cpu` or `MOTIONBRICKS_BACKEND=cpu` — works out of the box without any GPU.
- **Pose-conditioned, NOT text-to-motion:** fills smoothly between 1–4 context poses and 1–4 target poses (`pose_inbetweening`), supports rigid world placement (`context_placement` / `target_placement`), explicit conditioning masks & root-only steering (`condition_global_root` / `condition_local_root` / `condition_local_poses`), multi-brick waypoint chaining (`waypoints`), and open-ended motion continuation (`pose_continuation`) at **30 FPS** on **SOMA-30** (`18–58` frames per brick, automatically chained up to `450` frames).
- **Direct Kimodo interoperability & multi-frame pose slices:** `/poses` and `/poses/upload` accept both **SOMA-30** (30-joint) and **Kimodo SOMA-77** (77-joint) `.npz` files with optional `frame_count` (`1`–`4`), projecting SOMA-77 poses into canonical SOMA-30 automatically and expanding `K`-frame slices on generation.
- **No Hugging Face token required:** `nvidia/MotionBricks` is public (`gated: false`).

---

## 1. Quickstart: `./motion-bricks-ctl` (Linux — Podman or Docker)

`./motion-bricks-ctl` auto-detects `podman` / `docker` and `cuda` / `xpu` / `cpu`.

```bash
git clone https://github.com/mevsgame/motion-bricks-container.git
cd motion-bricks-container

# 1. Build the container image (auto-detects cuda/xpu/cpu, or pass an explicit target)
./motion-bricks-ctl build

# 2. One-time: download MotionBricks SOMA ONNX model (~758 MB fp32 or ~380 MB fp16) & rig files into ./data/models
./motion-bricks-ctl download-models
# Optional lighter FP16 variant:
# ./motion-bricks-ctl download-models --precision fp16

# 3. Start the FastAPI server on http://127.0.0.1:8002
./motion-bricks-ctl serve

# 4. Verify health & capabilities
./motion-bricks-ctl health
```

---

## 2. Quickstart: Docker Compose (`cuda`, `xpu`, or `cpu`)

```bash
mkdir -p data/huggingface data/models data/trt_cache data/ov_cache data/outputs/poses

# NVIDIA CUDA
docker compose --profile cuda build
docker compose --profile cuda run --rm --entrypoint /app/.venv/bin/python motion-bricks-cuda /app/model_downloader.py
docker compose --profile cuda up

# Intel Arc / XPU (Linux)
docker compose --profile xpu build
docker compose --profile xpu up

# CPU-only (any Linux/WSL2/macOS host)
docker compose --profile cpu build
docker compose --profile cpu up
```

To enable TensorRT Execution Provider caching on NVIDIA GPUs, set `MOTIONBRICKS_USE_TRT=1` (compiled plans are cached persistently in `./data/trt_cache` so startup only compiles once per GPU).

---

## 3. Using the Web API (`motion-api/v1`)

> **Full API Reference:** See **[API.md](API.md)** for complete schemas, headers, error payloads, canonical `.npz` array layout, and multi-brick chaining options.

Once running on `http://127.0.0.1:8002` (configurable via `MOTIONBRICKS_PORT`):

- **Swagger UI:** `http://127.0.0.1:8002/docs`
- **Health & Capabilities:** `GET http://127.0.0.1:8002/health`
- **Skeleton Metadata (`soma_30`):** `GET http://127.0.0.1:8002/skeleton`
- **Pose Store (SOMA-30 & Kimodo SOMA-77):** `GET /poses`, `POST /poses`, `POST /poses/upload`, `DELETE /poses/{name}`
- **Generate Motion:** `POST http://127.0.0.1:8002/generate`

### Example: Upload Kimodo SOMA-77 Poses & Inbetween

```bash
# 1. Upload start and end poses (accepts both 30-joint SOMA-30 and 77-joint Kimodo .npz!)
curl -s -X POST http://127.0.0.1:8002/poses/upload \
  -F "name=idle_start" -F "frame=0" -F "file=@kimodo_clip.npz"

curl -s -X POST http://127.0.0.1:8002/poses/upload \
  -F "name=walk_end" -F "frame=-1" -F "file=@kimodo_clip.npz"

# 2. Generate a 42-frame transition directly as canonical .npz (default format)
curl -s -X POST http://127.0.0.1:8002/generate \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "pose_inbetweening",
    "start_pose": "idle_start",
    "end_pose": "walk_end",
    "num_frames": 42,
    "post_processing": true
  }' \
  --output transition.npz

# 3. Multi-brick continuation (120 frames = 4.0s) returning download links
curl -s -X POST http://127.0.0.1:8002/generate \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "pose_continuation",
    "context_poses": ["idle_start", "walk_end"],
    "num_frames": 120,
    "format": "links"
  }'
```

---

## 4. Offline CLI Generation

```bash
./motion-bricks-ctl generate \
  --mode pose_inbetweening \
  --context /data/outputs/poses/idle_start.npz \
  --target /data/outputs/poses/walk_end.npz \
  --num-frames 42 \
  --output /data/outputs/cli_transition.npz
```

---

## 5. Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `MOTIONBRICKS_BACKEND` | auto (`cuda`/`xpu`/`cpu`) | Execution backend (`cuda`, `xpu`, `cpu`) |
| `MOTIONBRICKS_PORT` | `8002` | Host & server HTTP port |
| `MOTIONBRICKS_HOST` | `0.0.0.0` | Bind address inside container |
| `MOTIONBRICKS_MODEL` | `motionbricks-soma-rp-v1` | Active model ID (`motionbricks-soma-rp-v1`, `-fp32`, `-fp16`) |
| `MOTIONBRICKS_PRECISION` | `fp32` | ONNX precision (`fp32` ~758 MB or `fp16` ~380 MB) |
| `MOTIONBRICKS_USE_TRT` | `0` | Set to `1` on CUDA to enable TensorRT EP (cached in `/data/trt_cache`) |
| `MOTIONBRICKS_MODEL_DIR` | `/data/models` | Directory containing `soma/mmm_v6_soma_*.onnx`, `soma_model_rig.npz`, `joints.npy` |
| `MOTIONBRICKS_OUTPUT_DIR` | `/data/outputs` | Directory for saved `.npz` outputs and `poses/` |
| `MOTIONBRICKS_AUTO_DOWNLOAD` | `1` | Automatically fetch missing ONNX/rig files at server startup unless `0` |
| `LOCAL_CACHE` | `false` | Set `true` to disable all network fetches after initial download |

---

## 6. Licensing & Third-Party Notice

- **Container wrapper code (`motion-bricks-container`):** Licensed under **Apache-2.0** (see [LICENSE](LICENSE)).
- **NVIDIA MotionBricks model weights:** Downloaded at runtime from [`nvidia/MotionBricks`](https://huggingface.co/nvidia/MotionBricks) and [`NVlabs/motionbricks`](https://github.com/NVlabs/motionbricks); governed by the **NVIDIA Open Model License Agreement**.
- **Upstream evaluation sample clips NOT shipped:** Upstream `NVlabs/motionbricks` contains sample `.bvh`/`.csv` clips under `assets/motions/` governed by the **NVIDIA Sample Data Evaluation License** (evaluation/testing only). This container does **not** bundle, download, or redistribute those sample clips.

# MotionBricks Motion Generation API Reference (`motion-api/v1`)

Base URL (default): `http://127.0.0.1:8002`  
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8002/docs`

---

## Coordinate System & Skeleton Conventions

- **Skeleton:** `soma_30` (30 joints, root index `0` = `Hips`, bit-for-bit subset of Kimodo `soma_77`)
- **Up axis:** `pos_y` (`+Y` up, right-handed)
- **Forward axis:** `pos_z` (`+Z` forward at heading `0` rad)
- **Units:** `1.0` metres (`units_to_metres: 1.0`)
- **Frame rate:** `30.0` FPS
- **Rest frame:** Standard T-pose (matching Kimodo `.npz`; automatically converted to/from BONES capture T-pose around the ONNX boundary using `soma_model_rig.npz`)
- **Determinism:** Exported MotionBricks ONNX graphs use deterministic argmax token selection (no `seed`, `steps`, `cfg`, or text `prompt`).

---

## Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness, provider/model metadata, device/backend telemetry, and `capabilities` |
| `GET` | `/skeleton` | `soma_30` joint hierarchy, parent indices, and coordinate system |
| `GET` | `/files` | List generated `.npz` files in `/data/outputs` |
| `GET` | `/files/{filename}` | Download a generated `.npz` file |
| `GET` | `/poses` | List saved reference poses in `/data/outputs/poses` |
| `POST` | `/poses` | Extract a single frame from an output `.npz` and save it as a named SOMA-30 pose |
| `POST` | `/poses/upload` | Upload a SOMA-30 or Kimodo SOMA-77 `.npz` (multipart) and save a frame as a named SOMA-30 pose |
| `DELETE` | `/poses/{name}` | Delete a saved pose |
| `POST` | `/generate` | Generate SOMA-30 motion via `pose_inbetweening` or `pose_continuation` |

---

## `GET /health`

```json
{
  "status": "ready",
  "api_version": "1.0",
  "provider": "motion-bricks",
  "model": "motionbricks-soma-rp-v1",
  "available_models": [
    "motionbricks-soma-rp-v1",
    "motionbricks-soma-rp-v1-fp32",
    "motionbricks-soma-rp-v1-fp16"
  ],
  "device": "cuda:0",
  "backend": "cuda",
  "gpu": "NVIDIA GeForce RTX 4090",
  "fps": 30.0,
  "num_joints": 30,
  "vram_allocated_mb": 1024.0,
  "vram_total_mb": 24564.0,
  "capabilities": {
    "modes": ["pose_inbetweening", "pose_continuation"],
    "default_mode": "pose_inbetweening",
    "formats": ["npz", "links", "json"],
    "supports_prompt": false,
    "supports_multi_prompt": false,
    "supports_seed": false,
    "supports_num_samples": false,
    "supports_steps": false,
    "supports_cfg": false,
    "supports_post_processing": true,
    "supports_poses": true,
    "supports_pose_sequence": true,
    "supports_constraints": false,
    "supports_bvh": false,
    "min_frames": 18,
    "max_frames": 450,
    "default_num_frames": 42,
    "default_steps": null,
    "extra_params": [
      "allowed_token_counts",
      "heading_alignment",
      "transition_early_by_frames",
      "ik_pin_mask",
      "num_bricks"
    ]
  }
}
```

---

## `GET /skeleton`

```json
{
  "skeleton_name": "soma_30",
  "fps": 30.0,
  "num_joints": 30,
  "root_idx": 0,
  "joint_names": [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
    "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase"
  ],
  "joint_parents": [
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6,
    3, 10, 11, 12, 13, 13,
    3, 16, 17, 18, 19, 19,
    0, 22, 23, 24,
    0, 26, 27, 28
  ],
  "coordinate_system": {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0
  },
  "constraint_types": [],
  "end_effector_presets": {}
}
```

---

## Reference Poses (`/poses`)

Both **30-joint SOMA-30** and **77-joint Kimodo SOMA-77** `.npz` files are accepted. When a 77-joint `.npz` is uploaded or referenced, its global rotations and joint positions are projected onto the exact 30 SOMA-30 joints, local rotations are recomputed so intermediate finger chains collapse accurately, and 6-channel foot contacts are mapped to the 4 SOMA-30 foot channels.

### `POST /poses/upload` (multipart/form-data)

```bash
curl -s -X POST http://127.0.0.1:8002/poses/upload \
  -F "name=start_idle" \
  -F "frame=0" \
  -F "file=@kimodo_77joint_clip.npz"
```

Response:
```json
{
  "name": "start_idle",
  "file": "start_idle.npz",
  "frame": 0,
  "num_joints": 30,
  "source_num_joints": 77
}
```

### `POST /poses` (JSON)

Extract a frame from an existing file in `/data/outputs`:

```json
{
  "name": "end_walk",
  "file": "motion_1733580000_a1b2c3.npz",
  "frame": -1
}
```

---

## `POST /generate`

### Request Parameters

| Field | Type | Default | Description |
|---|---|---|---|
| `mode` | `string \| null` | `"pose_inbetweening"` | `"pose_inbetweening"` (context -> target) or `"pose_continuation"` (context only) |
| `start_pose` | `string \| {file, frame} \| null` | `null` | Single context pose; used if `context_poses` is omitted |
| `end_pose` | `string \| {file, frame} \| null` | `null` | Single target pose; used if `target_poses` is omitted |
| `context_poses` | `list[string \| {file, frame}] \| null` | `null` | 1 to 4 context poses at 30 Hz (overrides `start_pose`) |
| `target_poses` | `list[string \| {file, frame}] \| null` | `null` | 1 to 4 target poses at 30 Hz for `pose_inbetweening` (overrides `end_pose`) |
| `num_frames` | `int \| null` | `42` | Desired output length in frames (`18`–`450`). Lengths `> 58` automatically chain multiple bricks |
| `duration` | `float \| null` | `null` | Alternative to `num_frames`, converted at `30.0` FPS (`0.6`–`15.0` s) |
| `post_processing` | `bool \| null` | `true` | Apply smooth endpoint diff correction (`correct_generated_diff`) |
| `options` | `object` | `{}` | Provider-specific options (see below) |
| `format` | `"npz" \| "links" \| "json"` | `"npz"` | Response format (`"bvh"` returns HTTP `400`) |
| `filename` | `string \| null` | `null` | Optional output filename stem |

### Provider-Specific `options`

| Key | Type | Default | Description |
|---|---|---|---|
| `allowed_token_counts` | `list[int]` | auto | Explicit ONNX token counts in `[6..16]` (`18..58` valid frames) for single-brick runs |
| `heading_alignment` | `[float, float]` | `[1.0, 0.0]` | `[hx, hz]` desired model-space alignment direction for the last context pose |
| `transition_early_by_frames` | `int` | `0` | Trim tail frames before advancing to the next brick during multi-brick chaining |
| `ik_pin_mask` | `list[bool] \| int \| dict \| list[str]` | `null` | Optional limb pin mask (`[left_foot, right_foot, left_hand, right_hand]`) for endpoint IK stabilization |
| `num_bricks` | `int` | auto | Explicit brick count override (`1`–`25`) |

### Response Headers (All Successful Responses)

Every `200 OK` response from `POST /generate` (`npz`, `links`, and `json`) includes:

- `X-Generation-Time-Ms` — inference + post-processing wall time in milliseconds
- `X-Motion-Provider` — `motion-bricks`
- `X-Motion-Model` — active model identifier
- `X-Motion-Fps` — `30.0`
- `X-Motion-Num-Frames` — exact output frame count `T`
- `X-Motion-Skeleton` — `soma_30`

### Canonical `.npz` Array Schema

All `.npz` responses and saved files contain strictly numeric arrays (no string/object arrays):

| Key | Dtype | Shape | Description |
|---|---|---|---|
| `posed_joints` | `float32` | `(T, 30, 3)` | World-space joint positions in metres (Y-up, right-handed) |
| `root_positions` | `float32` | `(T, 3)` | Root (`Hips`) world positions in metres |
| `local_rot_mats` | `float32` | `(T, 30, 3, 3)` | Parent-relative 3×3 rotation matrices (standard T-pose rest frame) |
| `global_rot_mats` | `float32` | `(T, 30, 3, 3)` | World-space 3×3 rotation matrices (standard T-pose rest frame) |
| `foot_contacts` | `bool` | `(T, 4)` | Binary contacts `[LeftFoot, LeftToeBase, RightFoot, RightToeBase]` |

### Unsupported Feature Errors (`HTTP 400`)

Requests passing unsupported `motion-api/v1` features (`prompt`, `prompts`, `durations`, `constraints`, `format="bvh"`, `seed`, `steps`/`diffusion_steps`, `cfg_weight`/`cfg_scale`, `num_samples != 1`, or unknown `mode`) fail immediately with HTTP `400`:

```json
{
  "detail": "MotionBricks is a pose-conditioned motion model and does not support text prompts.",
  "unsupported_feature": "prompt"
}
```

When the model has not finished loading, `POST /generate` returns HTTP `503`.
